//! Moves bits between bytes through the carry flag.
//!
//! Packing and unpacking bit fields is written with masks, shifts and `or`. When every result
//! only shifts a few bits of one byte into the low end of another value, `rrca` or `rlca` can
//! bring the bits out one by one and `rl r` takes each one in. No mask, temporary or byte of
//! the intermediate values is needed.
//!
//! The pass tracks where each bit of a byte comes from, so the source form does not matter.

use super::*;
use crate::vmir::liveness::{VmirCfg, VmirLiveness};

/// Origin of one bit: always zero, or a bit of a byte that existed before.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Bit {
    Zero,
    Of(VReg, u32, u8),
}

/// Bits of a byte, least significant first.
type Byte = [Bit; 8];

/// Results fed from one byte; more would not fit next to the source and its pointer.
const MAX_RESULTS: usize = 4;

/// Leading copies that a run may leave alone.
const MAX_SKIPPED_COPIES: usize = 2;

/// Forward scan over straight-line bit operations.
struct Tracker {
    bytes: HashMap<VReg, Byte>,
    /// Number of definitions seen for each vreg.
    version: HashMap<VReg, u32>,
}

impl Tracker {
    fn byte(&self, v: VReg) -> Byte {
        self.bytes.get(&v).copied().unwrap_or_else(|| {
            let n = self.version.get(&v).copied().unwrap_or(0);
            std::array::from_fn(|i| Bit::Of(v, n, i as u8))
        })
    }

    /// Result of `inst` when it only rearranges bits.
    fn eval(&self, inst: &VmirInst) -> Option<(VReg, Byte)> {
        let shift = |b: Byte, by: i32| -> Byte {
            std::array::from_fn(|i| {
                usize::try_from(i as i32 - by)
                    .ok()
                    .and_then(|j| b.get(j).copied())
                    .unwrap_or(Bit::Zero)
            })
        };
        let rotate = |b: Byte, by: usize| -> Byte { std::array::from_fn(|i| b[(i + 8 - by) % 8]) };
        Some(match *inst {
            VmirInst::Mov8 { dst, src } => (dst, self.byte(src)),
            VmirInst::Const8 { dst, val: 0 } => (dst, [Bit::Zero; 8]),
            VmirInst::Alu8 {
                op,
                dst: Some(dst),
                lhs,
                rhs,
            } => {
                let a = self.byte(lhs);
                let out = match (op, rhs) {
                    (AluOp8::And, VOp8::Imm(k)) => {
                        std::array::from_fn(|i| if k >> i & 1 == 1 { a[i] } else { Bit::Zero })
                    }
                    (AluOp8::Add, VOp8::VReg(r)) if r == lhs => shift(a, 1),
                    (AluOp8::Or | AluOp8::Xor | AluOp8::Add, VOp8::VReg(r)) if r != lhs => {
                        let b = self.byte(r);
                        if (0..8).any(|i| a[i] != Bit::Zero && b[i] != Bit::Zero) {
                            return None;
                        }
                        std::array::from_fn(|i| if a[i] == Bit::Zero { b[i] } else { a[i] })
                    }
                    _ => return None,
                };
                (dst, out)
            }
            VmirInst::Shift8 { op, dst, src } => {
                let a = self.byte(src);
                let out = match op {
                    ShiftOp::Sla => shift(a, 1),
                    ShiftOp::Srl => shift(a, -1),
                    ShiftOp::Rlc => rotate(a, 1),
                    ShiftOp::Rrc => rotate(a, 7),
                    _ => return None,
                };
                (dst, out)
            }
            VmirInst::Rlca { dst, src } => (dst, rotate(self.byte(src), 1)),
            VmirInst::Rrca { dst, src } => (dst, rotate(self.byte(src), 7)),
            _ => return None,
        })
    }

    fn define(&mut self, v: VReg, byte: Option<Byte>) {
        *self.version.entry(v).or_default() += 1;
        match byte {
            Some(b) => {
                self.bytes.insert(v, b);
            }
            None => {
                self.bytes.remove(&v);
            }
        }
    }
}

/// `dst = base << bits.len() | bits`, with the bits of the shared source in insertion order.
struct Result8 {
    dst: VReg,
    base: Option<VReg>,
    bits: Vec<u8>,
}

/// Bytes and T-states of one instruction that the rewrite removes.
fn op_cost(func: &VmirFunction, inst: &VmirInst) -> (u32, u32) {
    let acc = |v: VReg| is_acc_class_opt(func.vregs[v.0 as usize].class);
    match *inst {
        // Other copies mostly coalesce.
        VmirInst::Mov8 { dst, src } if acc(dst) == acc(src) => (0, 0),
        VmirInst::Alu8 {
            rhs: VOp8::Imm(_), ..
        } => (2, 7),
        VmirInst::Shift8 { .. } => (2, 8),
        VmirInst::Const8 { .. } => (2, 7),
        _ => (1, 4),
    }
}

pub(super) fn route_bits_through_carry(func: &mut VmirFunction) {
    let candidate = |bb: &VmirBlock| {
        let routed = bb.insts.iter().filter(|i| {
            matches!(
                i,
                VmirInst::Alu8 {
                    op: AluOp8::Or | AluOp8::Xor | AluOp8::Add,
                    rhs: VOp8::VReg(_),
                    ..
                }
            )
        });
        routed.count() >= 2
    };
    if !func.blocks.iter().any(candidate) {
        return;
    }
    let vcfg = VmirCfg::build(func);
    let live = VmirLiveness::compute(func, &vcfg);
    let flags = FlagLiveness::build(func, &vcfg);
    for bi in 0..func.blocks.len() {
        if !candidate(&func.blocks[bi]) {
            continue;
        }
        // Maximal runs of bit operations.
        let insts = &func.blocks[bi].insts;
        let mut plan = None;
        let mut start = 0;
        let mut skipped = 0;
        while start < insts.len() {
            let mut t = Tracker {
                bytes: HashMap::new(),
                version: HashMap::new(),
            };
            let mut end = start;
            while let Some((dst, b)) = insts.get(end).and_then(|i| t.eval(i)) {
                t.define(dst, Some(b));
                end += 1;
            }
            if end > start + 3
                && flags.dead_after(func, &vcfg, bi, end - 1)
                && let Some(p) = plan_run(func, &live, bi, start..end, &t)
            {
                plan = Some((start..end, p));
                break;
            }
            // The copy may belong to the value computed before the run.
            if skipped < MAX_SKIPPED_COPIES && matches!(insts[start], VmirInst::Mov8 { .. }) {
                skipped += 1;
                start += 1;
            } else {
                skipped = 0;
                start = end + 1;
            }
        }
        if let Some((range, (src, results, left))) = plan {
            let seq = emit(func, src, &results, left);
            func.blocks[bi].insts.splice(range, seq);
        }
    }
}

/// Checks that everything the run leaves behind can be fed from one byte in one rotation order.
/// Returns the source byte, the results and whether the source rotates left.
fn plan_run(
    func: &VmirFunction,
    live: &VmirLiveness,
    bi: usize,
    run: std::ops::Range<usize>,
    t: &Tracker,
) -> Option<(VReg, Vec<Result8>, bool)> {
    let bb = &func.blocks[bi];
    let mut needed: Vec<VReg> = Vec::new();
    for &v in t.version.keys() {
        let mut read = live.live_out[bi].contains(v.0 as usize);
        bb.term.for_each_use(|u| read |= u == v);
        for inst in &bb.insts[run.end..] {
            inst.for_each_use(|u| read |= u == v);
            if read || inst_defines_vreg(inst, v) {
                break;
            }
        }
        if read {
            needed.push(v);
        }
    }
    needed.sort_unstable();
    if needed.is_empty() || needed.len() > MAX_RESULTS {
        return None;
    }
    let bytes: Vec<Byte> = needed.iter().map(|&v| t.byte(v)).collect();
    // The byte whose bits end up in the low end of every result.
    let Bit::Of(src, src_version @ 0, _) = bytes[0][0] else {
        return None;
    };
    let mut results = Vec::new();
    for (&dst, byte) in needed.iter().zip(&bytes) {
        let n = byte
            .iter()
            .take_while(|b| matches!(b, Bit::Of(v, n, _) if (*v, *n) == (src, src_version)))
            .count();
        let bits: Vec<u8> = byte[..n]
            .iter()
            .rev()
            .filter_map(|b| match b {
                Bit::Of(_, _, i) => Some(*i),
                Bit::Zero => None,
            })
            .collect();
        let base = match byte.get(n) {
            None => None,
            Some(Bit::Zero) => {
                if byte[n..].iter().any(|b| *b != Bit::Zero) {
                    return None;
                }
                None
            }
            Some(&Bit::Of(base, 0, 0)) => {
                let shifted = byte[n..]
                    .iter()
                    .enumerate()
                    .all(|(i, b)| *b == Bit::Of(base, 0, i as u8));
                if !shifted {
                    return None;
                }
                Some(base)
            }
            Some(_) => return None,
        };
        // Without a base the upper bits would need clearing first.
        if n == 0 || base.is_none() {
            return None;
        }
        results.push(Result8 { dst, base, bits });
    }
    // Each base may only be overwritten by its own result.
    for (k, r) in results.iter().enumerate() {
        let base = r.base?;
        let clash = base == src
            || results
                .iter()
                .enumerate()
                .any(|(j, o)| j != k && (o.base == Some(base) || o.dst == base));
        if clash || r.dst == src {
            return None;
        }
    }
    // The source may have been rotated already; the best copy to start from needs the fewest steps.
    let (bytes_old, t_old) = bb.insts[run.clone()]
        .iter()
        .map(|i| op_cost(func, i))
        .fold((0, 0), |a, c| (a.0 + c.0, a.1 + c.1));
    rotated_copies(bb, run.start, src)
        .into_iter()
        .filter(|&(from, _)| {
            from == src
                || results
                    .iter()
                    .all(|r| r.dst != from && r.base != Some(from))
        })
        .filter_map(|(from, by)| {
            let (left, rotations, count) = feed_order(&results, by)?;
            let cost = (1 + rotations + 2 * count, 4 + 4 * rotations + 8 * count);
            (cost.0 < bytes_old && cost.1 < t_old).then_some((cost, from, by, left))
        })
        .min_by_key(|c| c.0)
        .map(|(_, from, by, left)| {
            for r in &mut results {
                for b in &mut r.bits {
                    *b = (*b + by) % 8;
                }
            }
            (from, results, left)
        })
}

/// `src` and the values before `at` that hold it rotated left by some amount.
fn rotated_copies(bb: &VmirBlock, at: usize, src: VReg) -> Vec<(VReg, u8)> {
    /// How far above the run such a value may be computed.
    const MAX_REACH: usize = 12;
    let window = &bb.insts[at.saturating_sub(MAX_REACH)..at];
    let begin = window
        .iter()
        .rposition(|i| inst_defines_vreg(i, src))
        .map_or(0, |p| p + 1);
    let mut known = vec![(src, 0u8)];
    for inst in &window[begin..] {
        let held = |v: VReg| known.iter().find(|k| k.0 == v).map(|k| k.1);
        let new = match *inst {
            VmirInst::Mov8 { dst, src } => held(src).map(|by| (dst, by)),
            VmirInst::Rlca { dst, src } => held(src).map(|by| (dst, (by + 1) % 8)),
            VmirInst::Rrca { dst, src } => held(src).map(|by| (dst, (by + 7) % 8)),
            _ => None,
        };
        known.retain(|k| !inst_defines_vreg(inst, k.0));
        known.extend(new);
    }
    known
}

/// Direction, rotations and bits to move when the source is rotated left by `by`.
fn feed_order(results: &[Result8], by: u8) -> Option<(bool, u32, u32)> {
    let bits: Vec<Vec<u8>> = results
        .iter()
        .map(|r| r.bits.iter().map(|b| (b + by) % 8).collect())
        .collect();
    let left = bits.iter().all(|r| r.is_sorted_by(|a, b| a > b));
    let right = bits.iter().all(|r| r.is_sorted_by(|a, b| a < b));
    if !left && !right {
        return None;
    }
    let right = results.iter().all(|r| r.bits.is_sorted_by(|a, b| a < b));
    if !left && !right {
        return None;
    }
    let mut all = bits.concat();
    let count = all.len();
    all.sort_unstable();
    all.dedup();
    if all.len() != count {
        return None;
    }
    // A single bit per result moves either way; to the right needs no wrap around bit 7.
    let left = left && !right;
    let rotations = if left {
        8 - u32::from(all[0])
    } else {
        u32::from(all[count - 1]) + 1
    };
    Some((left, rotations, count as u32))
}

fn emit(func: &mut VmirFunction, src: VReg, results: &[Result8], left: bool) -> Vec<VmirInst> {
    let mut out = Vec::new();
    for r in results {
        if let Some(base) = r.base
            && base != r.dst
        {
            out.push(VmirInst::Mov8 {
                dst: r.dst,
                src: base,
            });
        }
    }
    let a = func.new_vreg(RegClass::Acc8);
    out.push(VmirInst::Mov8 { dst: a, src });
    let order: Vec<u8> = if left {
        (0..8).rev().collect()
    } else {
        (0..8).collect()
    };
    let mut left_over: usize = results.iter().map(|r| r.bits.len()).sum();
    for bit in order {
        if left_over == 0 {
            break;
        }
        out.push(if left {
            VmirInst::Rlca { dst: a, src: a }
        } else {
            VmirInst::Rrca { dst: a, src: a }
        });
        if let Some(r) = results.iter().find(|r| r.bits.contains(&bit)) {
            out.push(VmirInst::Shift8 {
                op: ShiftOp::Rl,
                dst: r.dst,
                src: r.dst,
            });
            left_over -= 1;
        }
    }
    out
}
