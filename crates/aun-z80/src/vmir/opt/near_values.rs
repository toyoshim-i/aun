//! Derives a 16-bit value from a nearby one instead of adding it up again.
//!
//! `p + i` and `p + (i + 1)` are written as two sums, and a pointer's second and third field as
//! two separate offsets. Following sums as a set of terms plus a constant shows how close a new
//! value is to one that a register still holds.

use super::*;
use crate::vmir::liveness::{VmirCfg, VmirLiveness};

/// Instructions that a value may be kept for instead of being computed again.
const MAX_AGE: usize = 12;
/// `inc`/`dec` steps that replace an addition.
const MAX_STEPS: i32 = 2;
/// Terms per sum, which bounds the work per instruction.
const MAX_TERMS: usize = 4;

/// Sorted terms, each an unknown value, plus a constant.
type Sum = (Vec<u32>, i32);

#[derive(Clone, Default)]
struct Known {
    /// Sum in each register, and when it was computed.
    sums: Vec<(VReg, Sum, usize)>,
}

impl Known {
    fn get(&self, v: VReg) -> Option<&Sum> {
        self.sums.iter().find(|s| s.0 == v).map(|s| &s.1)
    }
}

struct Terms {
    next: u32,
    symbols: HashMap<String, u32>,
}

impl Terms {
    fn fresh(&mut self) -> u32 {
        self.next += 1;
        self.next
    }

    fn of_const(&mut self, val: &SymExpr) -> Sum {
        let (name, offset) = match val {
            SymExpr::Addr(a) => return (Vec::new(), i32::from(*a)),
            SymExpr::Sym(s) => (s, 0),
            SymExpr::SymOffset(s, o) => (s, i32::from(*o)),
        };
        let term = match self.symbols.get(name) {
            Some(&t) => t,
            None => {
                let t = self.fresh();
                self.symbols.insert(name.clone(), t);
                t
            }
        };
        (vec![term], offset)
    }

    /// Sum in `v`, which starts out as one unknown term.
    fn of(&mut self, known: &mut Known, v: VReg, now: usize) -> Sum {
        if let Some(s) = known.get(v) {
            return s.clone();
        }
        let s = (vec![self.fresh()], 0);
        known.sums.push((v, s.clone(), now));
        s
    }
}

/// Distance from `b` to `a` when they have the same terms.
fn distance(a: &Sum, b: &Sum) -> Option<i32> {
    (a.0 == b.0).then(|| i32::from((a.1 - b.1) as i16))
}

/// Replaces sums and steps by a copy of, and fewer steps from, a value computed shortly before
/// in the same block or in the only block that leads here.
pub(super) fn derive_from_near_values(func: &mut VmirFunction) {
    let vcfg = VmirCfg::build(func);
    let flags = FlagLiveness::build(func, &vcfg);
    let mut terms = Terms {
        next: 0,
        symbols: HashMap::new(),
    };
    let mut at_end: Vec<Option<(Known, usize)>> = vec![None; func.blocks.len()];
    let mut edits: Vec<(usize, usize, Vec<VmirInst>)> = Vec::new();
    for &bi in &vcfg.rpo {
        let (mut known, mut now) = match vcfg.preds[bi][..] {
            [p] if bi != 0 && p != bi => at_end[p].clone().unwrap_or_default(),
            _ => Default::default(),
        };
        for (ii, inst) in func.blocks[bi].insts.iter().enumerate() {
            now += 1;
            if matches!(
                inst,
                VmirInst::Call { .. } | VmirInst::CallInd { .. } | VmirInst::InlineAsm { .. }
            ) {
                known.sums.clear();
            }
            known.sums.retain(|s| now - s.2 <= MAX_AGE);
            // Stepping a pointer by a constant is left to the passes that see all its offsets.
            let mut sums_terms = false;
            let sum = match inst {
                VmirInst::Const16 { dst, val } => Some((*dst, terms.of_const(val))),
                VmirInst::Mov16 { dst, src } => Some((*dst, terms.of(&mut known, *src, now))),
                VmirInst::Inc16 { dst, src } | VmirInst::Dec16 { dst, src } => {
                    let step = if matches!(inst, VmirInst::Inc16 { .. }) {
                        1
                    } else {
                        -1
                    };
                    let (t, k) = terms.of(&mut known, *src, now);
                    Some((*dst, (t, k + step)))
                }
                VmirInst::Add16 { dst, lhs, rhs } => {
                    let (mut t, a) = terms.of(&mut known, *lhs, now);
                    let (u, b) = terms.of(&mut known, *rhs, now);
                    sums_terms = !t.is_empty() && !u.is_empty();
                    t.extend(u);
                    t.sort_unstable();
                    (t.len() <= MAX_TERMS).then_some((*dst, (t, a + b)))
                }
                _ => None,
            };
            let steps_allowed = match inst {
                VmirInst::Add16 { .. }
                    if sums_terms && flags.carry_dead_before(func, &vcfg, bi, ii + 1) =>
                {
                    MAX_STEPS
                }
                VmirInst::Inc16 { .. } | VmirInst::Dec16 { .. } => 0,
                _ => -1,
            };
            if let Some((dst, sum)) = &sum
                && !sum.0.is_empty()
                && let Some((from, d)) = known
                    .sums
                    .iter()
                    .filter(|s| s.0 != *dst)
                    .filter_map(|s| Some((s.0, distance(sum, &s.1)?)))
                    .filter(|&(_, d)| d.abs() <= steps_allowed)
                    .min_by_key(|&(v, d)| (d.abs(), std::cmp::Reverse(v.0)))
            {
                let (dst, src) = (*dst, *dst);
                let mut new = vec![VmirInst::Mov16 { dst, src: from }];
                new.extend((0..d.abs()).map(|_| {
                    if d > 0 {
                        VmirInst::Inc16 { dst, src }
                    } else {
                        VmirInst::Dec16 { dst, src }
                    }
                }));
                edits.push((bi, ii, new));
            }
            inst.for_each_def(|d| known.sums.retain(|s| s.0 != d));
            if let Some((dst, sum)) = sum {
                known.sums.push((dst, sum, now));
            }
        }
        func.blocks[bi]
            .term
            .for_each_def(|d| known.sums.retain(|s| s.0 != d));
        at_end[bi] = Some((known, now));
    }
    if edits.is_empty() {
        return;
    }
    for (bi, ii, new) in edits.into_iter().rev() {
        func.blocks[bi].insts.splice(ii..=ii, new);
    }
    drop_unread_words(func, &vcfg);
}

/// Drops the copies, constants and steps that led up to a replaced sum.
fn drop_unread_words(func: &mut VmirFunction, vcfg: &VmirCfg) {
    let live = VmirLiveness::compute(func, vcfg);
    for (bi, bb) in func.blocks.iter_mut().enumerate() {
        let mut read = live.live_out[bi].clone();
        bb.term.for_each_def(|v| {
            read.remove(v.0 as usize);
        });
        bb.term.for_each_use(|v| {
            read.insert(v.0 as usize);
        });
        let mut keep = vec![true; bb.insts.len()];
        for (ii, inst) in bb.insts.iter().enumerate().rev() {
            if let VmirInst::Mov16 { dst, .. }
            | VmirInst::Const16 { dst, .. }
            | VmirInst::Inc16 { dst, .. }
            | VmirInst::Dec16 { dst, .. } = inst
                && !read.contains(dst.0 as usize)
            {
                keep[ii] = false;
                continue;
            }
            inst.for_each_def(|v| {
                read.remove(v.0 as usize);
            });
            inst.for_each_use(|v| {
                read.insert(v.0 as usize);
            });
        }
        let mut keep = keep.into_iter();
        bb.insts.retain(|_| keep.next() != Some(false));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `x = &T[p + 100]; y = &T[p + k]`, both stored.
    fn sums(k: i16) -> VmirFunction {
        let mut f = VmirFunction::new(0, "t", "t");
        let [p, x, y, a, b] = std::array::from_fn(|_| f.new_vreg(RegClass::Any16));
        f.entry_params = vec![(p, PhysLoc::Reg16(PhysReg16::DE))];
        let constant = |dst, k| VmirInst::Const16 {
            dst,
            val: SymExpr::SymOffset("T".into(), k),
        };
        let sum = |dst, rhs| VmirInst::Add16 { dst, lhs: p, rhs };
        let store = |at, src| VmirInst::StoreMem16 {
            addr: SymExpr::Addr(at),
            src,
        };
        f.blocks = vec![VmirBlock {
            id: VBlockId(0),
            label: None,
            insts: vec![
                constant(a, 100),
                sum(x, a),
                store(0x9000, x),
                constant(b, k),
                sum(y, b),
                store(0x9002, y),
            ],
            term: VmirTerm::Ret {
                cond: None,
                vals: Vec::new(),
            },
        }];
        f
    }

    #[test]
    fn a_sum_close_to_an_earlier_one_steps_from_it() {
        for (k, adds, steps) in [(102, 1, 2), (99, 1, 1), (100, 1, 0), (110, 2, 0)] {
            let mut f = sums(k);
            derive_from_near_values(&mut f);
            let count =
                |p: fn(&VmirInst) -> bool| f.blocks[0].insts.iter().filter(|i| p(i)).count();
            let found = (
                count(|i| matches!(i, VmirInst::Add16 { .. })),
                count(|i| matches!(i, VmirInst::Inc16 { .. } | VmirInst::Dec16 { .. })),
            );
            assert_eq!(found, (adds, steps), "+{k}: {:?}", f.blocks[0]);
        }
    }
}
