//! Continues from the pointers that `ldir` leaves behind.
//!
//! `ldir` ends with `HL` and `DE` advanced by the byte count. A row loop that adds its stride to
//! the row start has to keep both row pointers somewhere across the copy. Adding only the gap
//! between the rows to the final pointers keeps them in registers.

use super::*;
use crate::vmir::liveness::VmirCfg;

/// Blocks followed after the copy to find where a pointer advances.
const MAX_CHAIN: usize = 4;

/// What a 16-bit value is known to be.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Known {
    Const(u16),
    /// Zero-extended byte.
    Byte(VReg),
    Value(VReg),
}

struct Facts {
    defs: Vec<u32>,
    /// Copies and constants that are the only definition of their vreg.
    single: HashMap<VReg, VmirInst>,
    /// Block of the last definition of each vreg, if it is not a parameter.
    block: HashMap<VReg, usize>,
}

impl Facts {
    fn build(func: &VmirFunction) -> Self {
        let (_, defs) = compute_vreg_use_def_counts(func);
        let mut single = HashMap::new();
        let mut block = HashMap::new();
        for (bi, bb) in func.blocks.iter().enumerate() {
            for inst in &bb.insts {
                inst.for_each_def(|d| {
                    block.insert(d, bi);
                });
                if matches!(
                    inst,
                    VmirInst::Mov8 { .. }
                        | VmirInst::Mov16 { .. }
                        | VmirInst::Const8 { .. }
                        | VmirInst::Const16 { .. }
                        | VmirInst::PairJoin { .. }
                ) {
                    inst.for_each_def(|d| {
                        if defs[d.0 as usize] == 1 {
                            single.insert(d, inst.clone());
                        }
                    });
                }
            }
        }
        Self {
            defs,
            single,
            block,
        }
    }

    /// Follows copies of values that never change.
    fn origin(&self, mut v: VReg) -> VReg {
        for _ in 0..8 {
            match self.single.get(&v) {
                Some(VmirInst::Mov8 { src, .. } | VmirInst::Mov16 { src, .. })
                    if self.defs[src.0 as usize] == 1 =>
                {
                    v = *src;
                }
                _ => break,
            }
        }
        v
    }

    fn is_zero(&self, v: VReg) -> bool {
        matches!(
            self.single.get(&self.origin(v)),
            Some(VmirInst::Const8 { val: 0, .. })
        )
    }

    fn pair(&self, hi: VReg, lo: VReg) -> Option<Known> {
        let lo = self.origin(lo);
        (self.is_zero(hi) && self.defs[lo.0 as usize] == 1).then_some(match self.single.get(&lo) {
            Some(VmirInst::Const8 { val, .. }) => Known::Const(u16::from(*val)),
            _ => Known::Byte(lo),
        })
    }

    fn word(&self, v: VReg) -> Option<Known> {
        let v = self.origin(v);
        match self.single.get(&v) {
            Some(VmirInst::Const16 {
                val: SymExpr::Addr(k),
                ..
            }) => Some(Known::Const(*k)),
            Some(VmirInst::PairJoin { hi, lo, .. }) => {
                self.pair(*hi, *lo).or(Some(Known::Value(v)))
            }
            _ => (self.defs[v.0 as usize] == 1).then_some(Known::Value(v)),
        }
    }
}

/// How to get the advanced pointer from the final one.
enum Gap {
    Const(i32),
    /// `stride - count`, computed in the given block in front of the loop.
    Less(u8, VReg, usize),
}

struct Advance {
    /// Block and index of the sum, and of the copy it works on unless it works in place.
    add: (usize, usize),
    copy: Option<usize>,
    gap: Gap,
}

pub(super) fn continue_from_copy_ends(func: &mut VmirFunction) {
    let is_copy = |i: &VmirInst| {
        matches!(i, VmirInst::InlineAsm { template, defs, .. }
            if defs.is_empty() && template.trim().eq_ignore_ascii_case("ldir"))
    };
    let sites: Vec<(usize, usize)> = func
        .blocks
        .iter()
        .enumerate()
        .flat_map(|(bi, bb)| {
            let hits = bb.insts.iter().enumerate().filter(|(_, i)| is_copy(i));
            hits.map(move |(ii, _)| (bi, ii))
        })
        .collect();
    if sites.is_empty() {
        return;
    }
    let vcfg = VmirCfg::build(func);
    let flags = FlagLiveness::build(func, &vcfg);
    let facts = Facts::build(func);
    let mut gaps: HashMap<(u8, VReg, usize), VReg> = HashMap::new();
    // Later sites first, so the indices of earlier ones stay valid.
    for (bi, ii) in sites.into_iter().rev() {
        let VmirInst::InlineAsm { uses, .. } = &func.blocks[bi].insts[ii] else {
            continue;
        };
        let at = |r: PhysLoc| uses.iter().find(|(_, l)| *l == r).map(|(v, _)| *v);
        let count = match (
            at(PhysLoc::Reg16(PhysReg16::BC)),
            at(PhysLoc::Reg8(PhysReg8::B)),
            at(PhysLoc::Reg8(PhysReg8::C)),
        ) {
            (Some(bc), ..) => facts.word(bc),
            (None, Some(b), Some(c)) => facts.pair(b, c),
            _ => None,
        };
        let Some(count) = count else { continue };
        let ends =
            [PhysReg16::HL, PhysReg16::DE].map(|r| (PhysLoc::Reg16(r), at(PhysLoc::Reg16(r))));
        if ends[0].1 == ends[1].1 {
            continue;
        }
        let mut found: Vec<(PhysLoc, VReg, Advance)> = ends
            .into_iter()
            .filter_map(|(loc, p)| {
                let p = p?;
                Some((
                    loc,
                    p,
                    find_advance(func, &vcfg, &flags, &facts, (bi, ii), p, count)?,
                ))
            })
            .collect();
        found.sort_by_key(|(_, _, a)| std::cmp::Reverse(a.add));
        // `HL` is busy below the copy when both pointers go on.
        let both = found.len() == 2;
        for (loc, p, adv) in found {
            let end = func.new_vreg(RegClass::Any16);
            let in_de = both && loc == PhysLoc::Reg16(PhysReg16::DE);
            rewrite(func, &mut gaps, adv, p, end, in_de);
            if let VmirInst::InlineAsm { defs, .. } = &mut func.blocks[bi].insts[ii] {
                defs.push((end, loc));
            }
        }
    }
    let mut gaps: Vec<_> = gaps.into_iter().collect();
    gaps.sort_unstable();
    for ((stride, count, bi), gap) in gaps {
        let at = after_def(&func.blocks[bi], count);
        let seq = difference(func, stride, count, gap);
        func.blocks[bi].insts.splice(at..at, seq);
    }
}

/// Index after the last definition of `v` in `bb`, or the start of the block.
fn after_def(bb: &VmirBlock, v: VReg) -> usize {
    let def = bb.insts.iter().rposition(|i| inst_defines_vreg(i, v));
    def.map_or(0, |d| d + 1)
}

/// Finds `p = p + stride`, or a sum on a copy of `p`, as the first access to `p` after the copy.
fn find_advance(
    func: &VmirFunction,
    vcfg: &VmirCfg,
    flags: &FlagLiveness,
    facts: &Facts,
    (copy_bi, copy_ii): (usize, usize),
    p: VReg,
    count: Known,
) -> Option<Advance> {
    let (mut bi, mut from) = (copy_bi, copy_ii + 1);
    for _ in 0..MAX_CHAIN {
        let insts = &func.blocks[bi].insts;
        if let Some(ii) = insts[from..].iter().position(|i| inst_touches_vreg(i, p)) {
            let ii = ii + from;
            let (add, copy, by) = match insts[ii] {
                VmirInst::Add16 { dst, lhs, rhs } if dst == p && lhs == p => (ii, None, rhs),
                VmirInst::Mov16 { dst, src } if src == p => {
                    let ai = ii
                        + 1
                        + insts[ii + 1..]
                            .iter()
                            .position(|i| inst_touches_vreg(i, dst))?;
                    match insts[ai] {
                        VmirInst::Add16 { dst: d, lhs, rhs } if d == dst && lhs == dst => {
                            (ai, Some(ii), rhs)
                        }
                        _ => return None,
                    }
                }
                _ => return None,
            };
            let gap = match (facts.word(by)?, count) {
                (k, n) if k == n => Gap::Const(0),
                (Known::Const(k), Known::Const(n)) => {
                    Gap::Const(i32::from(k.wrapping_sub(n) as i16))
                }
                // Worth a subtraction only when a loop repeats the sum.
                (Known::Const(k @ 1..=255), Known::Byte(c)) => {
                    let mut b = copy_bi;
                    while vcfg.loop_depth[b] >= vcfg.loop_depth[copy_bi] {
                        b = vcfg.idom[b].filter(|&up| up != b)?;
                    }
                    let known = facts
                        .block
                        .get(&c)
                        .is_none_or(|&d| dominates_bb(vcfg, d, b));
                    let at = after_def(&func.blocks[b], c);
                    if !known || !flags.dead_before(func, vcfg, b, at) {
                        return None;
                    }
                    Gap::Less(k as u8, c, b)
                }
                _ => return None,
            };
            return Some(Advance {
                add: (bi, ii.max(add)),
                copy,
                gap,
            });
        }
        let [next] = vcfg.succs[bi][..] else {
            return None;
        };
        if vcfg.preds[next].len() != 1 {
            return None;
        }
        (bi, from) = (next, 0);
    }
    None
}

fn rewrite(
    func: &mut VmirFunction,
    gaps: &mut HashMap<(u8, VReg, usize), VReg>,
    adv: Advance,
    p: VReg,
    end: VReg,
    in_de: bool,
) {
    let add = |dst, rhs| {
        if !in_de {
            return VmirInst::Add16 { dst, lhs: dst, rhs };
        }
        let de = PhysLoc::Reg16(PhysReg16::DE);
        VmirInst::InlineAsm {
            template: "ex de, hl\nadd hl, bc\nex de, hl".into(),
            uses: vec![(dst, de), (rhs, PhysLoc::Reg16(PhysReg16::BC))],
            defs: vec![(dst, de)],
            clobbers: RegMask::NONE,
        }
    };
    let (bi, ai) = adv.add;
    let dst = match func.blocks[bi].insts[ai] {
        VmirInst::Add16 { dst, .. } => dst,
        _ => unreachable!("advance points at a sum"),
    };
    if let Some(ci) = adv.copy {
        func.blocks[bi].insts[ci] = VmirInst::Mov16 { dst, src: end };
    }
    let mut seq = Vec::new();
    if adv.copy.is_none() {
        seq.push(VmirInst::Mov16 { dst: p, src: end });
    }
    match adv.gap {
        Gap::Const(0) => {}
        Gap::Const(d) if d.abs() <= 3 => {
            for _ in 0..d.abs() {
                seq.push(if d > 0 {
                    VmirInst::Inc16 { dst, src: dst }
                } else {
                    VmirInst::Dec16 { dst, src: dst }
                });
            }
        }
        Gap::Const(d) => {
            let k = func.new_vreg(RegClass::BcDe16);
            seq.push(VmirInst::Const16 {
                dst: k,
                val: SymExpr::Addr(d as u16),
            });
            seq.push(add(dst, k));
        }
        Gap::Less(stride, count, b) => {
            let gap = *gaps
                .entry((stride, count, b))
                .or_insert_with(|| func.new_vreg(RegClass::BcDe16));
            seq.push(add(dst, gap));
        }
    }
    func.blocks[bi].insts.splice(ai..=ai, seq);
}

/// `gap = stride - count`.
fn difference(func: &mut VmirFunction, stride: u8, count: VReg, gap: VReg) -> [VmirInst; 7] {
    let a = func.new_vreg(RegClass::Acc8);
    let lo = func.new_vreg(RegClass::Any8);
    let borrow = func.new_vreg(RegClass::Acc8);
    let hi = func.new_vreg(RegClass::Any8);
    let sub = |op, v, rhs| VmirInst::Alu8 {
        op,
        dst: Some(v),
        lhs: v,
        rhs: VOp8::VReg(rhs),
    };
    [
        VmirInst::Const8 {
            dst: a,
            val: stride,
        },
        sub(AluOp8::Sub, a, count),
        VmirInst::Mov8 { dst: lo, src: a },
        VmirInst::Mov8 {
            dst: borrow,
            src: a,
        },
        sub(AluOp8::Sbc, borrow, borrow),
        VmirInst::Mov8 {
            dst: hi,
            src: borrow,
        },
        VmirInst::PairJoin { dst: gap, hi, lo },
    ]
}
