//! Tests several words for zero with one chain of `or` instructions.
//!
//! `(a | b | c | d) == 0` arrives as 16-bit operations, which keep separate results for the high
//! and the low bytes although only the union of all bits matters. The accumulator can collect
//! each byte as soon as it is loaded instead.

use super::*;

/// Bytes collected by one test.
const MAX_LEAVES: usize = 32;

/// Where the bytes of each word and byte of one block come from.
struct Defs<'a> {
    insts: &'a [VmirInst],
    at: HashMap<VReg, usize>,
    uses: &'a [u32],
    defs: &'a [u32],
}

impl Defs<'_> {
    fn once(&self, v: VReg) -> bool {
        self.defs[v.0 as usize] == 1
    }

    /// Collects the bytes that `v` is the union of, and the instructions that compute it.
    fn collect(&self, v: VReg, leaves: &mut Vec<VReg>, tree: &mut Vec<usize>) -> bool {
        let mut work = vec![v];
        while let Some(v) = work.pop() {
            if leaves.len() + work.len() > MAX_LEAVES || !self.once(v) {
                return false;
            }
            let Some(&ii) = self.at.get(&v) else {
                leaves.push(v);
                continue;
            };
            let single = self.uses[v.0 as usize] == 1;
            match self.insts[ii] {
                VmirInst::Mov8 { src, .. } if single && self.once(src) => {
                    tree.push(ii);
                    work.push(src);
                }
                VmirInst::Alu8 {
                    op: AluOp8::Or,
                    lhs,
                    rhs: VOp8::VReg(rhs),
                    ..
                } if single => {
                    tree.push(ii);
                    work.extend([rhs, lhs]);
                }
                VmirInst::PairSplit { hi, lo, src } if single => {
                    let joined = self.at.get(&src).map(|&k| (k, &self.insts[k]));
                    match joined {
                        Some((
                            k,
                            &VmirInst::PairJoin {
                                hi: from_hi,
                                lo: from_lo,
                                ..
                            },
                        )) if self.once(src)
                            && self.uses[src.0 as usize] == 1
                            && self.uses[hi.0 as usize] == 1
                            && self.uses[lo.0 as usize] == 1 =>
                        {
                            tree.extend([ii, k]);
                            work.push(if v == hi { from_hi } else { from_lo });
                        }
                        _ => leaves.push(v),
                    }
                }
                _ => leaves.push(v),
            }
        }
        true
    }
}

/// `true` when only the zeroness of the result of `insts[ii]` matters.
fn only_zeroness(
    func: &VmirFunction,
    bi: usize,
    ii: usize,
    dst: Option<VReg>,
    uses: &[u32],
) -> bool {
    let bb = &func.blocks[bi];
    let rest = &bb.insts[ii + 1..];
    let used = dst.map_or(0, |d| uses[d.0 as usize]);
    if used == 0 {
        return rest.is_empty()
            && matches!(
                bb.term,
                VmirTerm::CondJump {
                    cond: Cond::Z | Cond::NZ,
                    ..
                } | VmirTerm::Ret {
                    cond: Some(Cond::Z | Cond::NZ),
                    ..
                }
            );
    }
    // `cp 1; sbc a,a` turns zero into all ones.
    matches!(rest, [
        VmirInst::Alu8 { op: AluOp8::Cp, lhs: a, rhs: VOp8::Imm(1), .. },
        VmirInst::Alu8 { op: AluOp8::Sbc, lhs: b, rhs: VOp8::VReg(c), .. },
        ..
    ] if Some(*a) == dst && a == b && b == c && used == 3)
}

/// Rewrites every zero test of a union of words to a chain of byte operations.
pub(super) fn chain_zero_tests(func: &mut VmirFunction) {
    for bi in 0..func.blocks.len() {
        let (uses, defs) = compute_vreg_use_def_counts(func);
        if let Some(insts) = chain_in_block(func, bi, &uses, &defs) {
            let acc = func.new_vreg(RegClass::Acc8);
            func.blocks[bi].insts = insts
                .into_iter()
                .map(|mut inst| {
                    if let VmirInst::Mov8 { dst, .. } = &mut inst
                        && *dst == PLACEHOLDER
                    {
                        *dst = acc;
                    }
                    if let VmirInst::Alu8 { dst, lhs, .. } = &mut inst
                        && *lhs == PLACEHOLDER
                    {
                        *lhs = acc;
                        if *dst == Some(PLACEHOLDER) {
                            *dst = Some(acc);
                        }
                    }
                    inst
                })
                .collect();
        }
    }
}

const PLACEHOLDER: VReg = VReg(u32::MAX);

fn chain_in_block(
    func: &VmirFunction,
    bi: usize,
    uses: &[u32],
    defs: &[u32],
) -> Option<Vec<VmirInst>> {
    let insts = &func.blocks[bi].insts;
    if insts.iter().any(|i| matches!(i, VmirInst::VolatileBegin)) {
        return None;
    }
    let root = (0..insts.len()).rev().find(|&ii| {
        matches!(insts[ii], VmirInst::Alu8 { op: AluOp8::Or, dst, rhs: VOp8::VReg(r), lhs }
            if r != lhs && only_zeroness(func, bi, ii, dst, uses))
    })?;
    let VmirInst::Alu8 {
        dst,
        lhs,
        rhs: VOp8::VReg(rhs),
        ..
    } = insts[root]
    else {
        return None;
    };
    let mut at = HashMap::new();
    for (ii, inst) in insts[..root].iter().enumerate() {
        inst.for_each_def(|d| {
            at.insert(d, ii);
        });
    }
    let block = Defs {
        insts,
        at,
        uses,
        defs,
    };
    let (mut leaves, mut tree) = (Vec::new(), vec![root]);
    for v in [lhs, rhs] {
        if !block.collect(v, &mut leaves, &mut tree) {
            return None;
        }
    }
    if leaves.len() < 4 || leaves.iter().any(|l| uses[l.0 as usize] != 1) {
        return None;
    }
    let pos = |l: VReg| block.at.get(&l).copied();
    leaves.sort_by_key(|&l| pos(l));
    tree.sort_unstable();
    tree.dedup();
    // The accumulator is busy from the first byte to the test.
    let start = pos(leaves[0]).map_or(0, |p| p + 1);
    let free = insts[start..root].iter().enumerate().all(|(k, inst)| {
        tree.binary_search(&(start + k)).is_ok()
            || matches!(
                inst,
                VmirInst::LoadMem16 { .. }
                    | VmirInst::LoadInd16 { .. }
                    | VmirInst::PairSplit { .. }
                    | VmirInst::Const16 { .. }
                    | VmirInst::Mov16 { .. }
                    | VmirInst::Add16 { .. }
                    | VmirInst::Inc16 { .. }
                    | VmirInst::Dec16 { .. }
            )
    });
    if !free {
        return None;
    }
    let mut out = Vec::with_capacity(insts.len());
    let mut next = 0;
    let mut collect = |upto: Option<usize>, out: &mut Vec<VmirInst>| {
        while let Some(&leaf) = leaves.get(next)
            && pos(leaf) <= upto
        {
            let last = next + 1 == leaves.len();
            out.push(if next == 0 {
                VmirInst::Mov8 {
                    dst: PLACEHOLDER,
                    src: leaf,
                }
            } else {
                VmirInst::Alu8 {
                    op: AluOp8::Or,
                    dst: if last { dst } else { Some(PLACEHOLDER) },
                    lhs: PLACEHOLDER,
                    rhs: VOp8::VReg(leaf),
                }
            });
            next += 1;
        }
    };
    collect(None, &mut out);
    for (ii, inst) in insts.iter().enumerate() {
        if tree.binary_search(&ii).is_err() {
            out.push(inst.clone());
        }
        if ii < root {
            collect(Some(ii), &mut out);
        }
    }
    Some(out)
}
