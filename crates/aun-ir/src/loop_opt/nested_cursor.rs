//! Keeps a pointer that walks through a nested loop instead of computing it again per round.
//!
//! In `for row { for i in 0..4 { use(src[k]); k += 1 } .. }` the inner loop leaves its pointer at
//! `src + k`, which is where the next round starts. Once the pointer is set up in front of the
//! outer loop, neither the addition in every round nor `k` itself is needed.

use super::scev::{
    FnLoopFacts, ScevAddRec, SingleLatchLoop, analyze_slot_add_rec, collect_single_latch_loops,
    constant_trip_count, fits_int, match_top_tested_guard,
};
use super::{clone_pure_inst_remapped, find_loop_iv_init, remove_dead_pure_insts};
use crate::cfg::Cfg;
use crate::*;
use std::collections::{BTreeSet, HashMap};

/// Most pointers carried around outer loops per function.
const MAX_CURSORS: usize = 16;
/// Largest address computation moved in front of the outer loop.
const MAX_SETUP_INSTS: usize = 8;

pub(super) fn carry_nested_cursors(
    func: &mut IrFunction,
    globals: &[IrGlobal],
    is_release: bool,
    pointer_bytes: u16,
) -> bool {
    let mut changed = false;
    for _ in 0..MAX_CURSORS {
        let Some(c) = find_cursor(func, globals, is_release, pointer_bytes) else {
            break;
        };
        apply(func, &c);
        changed = true;
    }
    if changed {
        remove_dead_pure_insts(func);
    }
    changed
}

struct Cursor {
    ptr: SlotId,
    index: SlotId,
    /// Block that set up the pointer in every round.
    setup: usize,
    /// Block in front of the outer loop.
    preheader: usize,
    /// Block that steps the pointer and the index.
    latch: usize,
    /// Instructions of `setup` that compute the start address, in order.
    chain: Vec<usize>,
    start: ValueId,
    /// Value of the index in front of the outer loop, if known.
    first: Option<i64>,
}

fn apply(func: &mut IrFunction, c: &Cursor) {
    let is_store =
        |i: &IrInst, s: SlotId| matches!(i, IrInst::StoreLocal { slot, .. } if *slot == s);
    let mut remap: HashMap<ValueId, ValueId> = HashMap::new();
    let mut moved = Vec::with_capacity(c.chain.len() + 1);
    let next_val = &mut func.next_val;
    let mut known: HashMap<ValueId, i64> = HashMap::new();
    for &ii in &c.chain {
        let inst = &func.blocks[c.setup].insts[ii];
        let value = match inst {
            IrInst::ConstInt { val, .. } => Some(*val),
            IrInst::LoadLocal { slot, .. } if *slot == c.index => c.first,
            IrInst::Cast { val, .. } => known.get(val).copied(),
            IrInst::BinOp {
                op: IrBinOp::Mul | IrBinOp::Shl,
                lhs,
                ..
            } if known.get(lhs) == Some(&0) => Some(0),
            _ => None,
        };
        if let (Some(val), Some(v)) = (value, inst.dst()) {
            known.insert(v, val);
            if let IrInst::LoadLocal { ty, .. }
            | IrInst::BinOp { ty, .. }
            | IrInst::Cast { to_ty: ty, .. } = inst
            {
                remap.insert(v, *next_val);
                moved.push(IrInst::ConstInt {
                    dst: *next_val,
                    ty: ty.clone(),
                    val,
                });
                *next_val += 1;
                continue;
            }
        }
        if let IrInst::BinOp {
            dst,
            op: IrBinOp::Add,
            lhs,
            rhs,
            ..
        } = inst
            && let Some(other) = match (known.get(lhs), known.get(rhs)) {
                (_, Some(0)) => Some(lhs),
                (Some(0), _) => Some(rhs),
                _ => None,
            }
        {
            remap.insert(*dst, remap.get(other).copied().unwrap_or(*other));
            continue;
        }
        moved.push(clone_pure_inst_remapped(inst, &mut remap, &mut || {
            *next_val += 1;
            *next_val - 1
        }));
    }
    let insts = &mut func.blocks[c.setup].insts;
    let at = insts
        .iter()
        .position(|i| is_store(i, c.ptr))
        .expect("the pointer is set up here");
    let mut store = insts.remove(at);
    if let IrInst::StoreLocal { val, .. } = &mut store {
        *val = remap.get(&c.start).copied().unwrap_or(c.start);
    }
    moved.push(store);
    func.blocks[c.preheader].insts.extend(moved);
    func.blocks[c.latch].insts.retain(|i| !is_store(i, c.index));
}

fn find_cursor(
    func: &IrFunction,
    globals: &[IrGlobal],
    is_release: bool,
    pointer_bytes: u16,
) -> Option<Cursor> {
    let cfg = Cfg::build(func);
    let loops = collect_single_latch_loops(&cfg);
    if loops.len() < 2 {
        return None;
    }
    let facts = FnLoopFacts::collect(func);
    let escaped = func.escaped_locals();
    let private = |s: SlotId| !escaped.get(s as usize).copied().unwrap_or(true);
    // (block, instruction, value) of every store and (block, value) of every load.
    let mut stores: HashMap<SlotId, Vec<(usize, usize, ValueId)>> = HashMap::new();
    let mut loads: HashMap<SlotId, Vec<(usize, ValueId)>> = HashMap::new();
    for (bi, bb) in func.blocks.iter().enumerate() {
        for (ii, inst) in bb.insts.iter().enumerate() {
            match inst {
                IrInst::StoreLocal { slot, val, .. } => {
                    stores.entry(*slot).or_default().push((bi, ii, *val));
                }
                IrInst::LoadLocal { dst, slot, .. } => {
                    loads.entry(*slot).or_default().push((bi, *dst));
                }
                _ => {}
            }
        }
    }
    let rec = |lp: &SingleLatchLoop, slot: SlotId| {
        analyze_slot_add_rec(func, &cfg, lp, slot, &facts, is_release)
    };
    for (n, inner) in loops.iter().enumerate() {
        let Some(&setup) = inner.preheader.and_then(|p| facts.bb_idx.get(&p)) else {
            continue;
        };
        if !matches!(func.blocks[setup].term, Terminator::Goto(t) if t == inner.header) {
            continue;
        }
        // Innermost loops come first, so the next loop around is the nearest one.
        let Some(outer) = loops[n + 1..]
            .iter()
            .find(|o| o.body.contains(&func.blocks[setup].id) && inner.body.is_subset(&o.body))
        else {
            continue;
        };
        let Some(&preheader) = outer.preheader.and_then(|p| facts.bb_idx.get(&p)) else {
            continue;
        };
        if !matches!(func.blocks[preheader].term, Terminator::Goto(t) if t == outer.header) {
            continue;
        }
        let latch = facts.bb_idx[&inner.latch];
        for (ii, inst) in func.blocks[setup].insts.iter().enumerate() {
            let IrInst::StoreLocal { slot: ptr, val, .. } = *inst else {
                continue;
            };
            let in_latch = |(bi, _, _): &(usize, usize, ValueId)| *bi == latch;
            if !private(ptr) || stores[&ptr].len() != 2 || !stores[&ptr].iter().any(in_latch) {
                continue;
            }
            let mut setup_of = Setup {
                insts: &func.blocks[setup].insts[..ii],
                index: None,
                body: &outer.body,
                facts: &facts,
                stores: &stores,
                private: &private,
                func,
                pointer_bytes,
                globals,
                chain: Vec::new(),
                widened: false,
                len: None,
                offset: false,
            };
            let Some(scale) = setup_of.coefficient(val) else {
                continue;
            };
            let Some(index) = setup_of.index else {
                continue;
            };
            let widened = setup_of.widened;
            let len = setup_of
                .len
                .filter(|l| is_release && !setup_of.offset && l.1 == scale);
            let mut chain = setup_of.chain;
            chain.sort_unstable();
            chain.dedup();
            // Every change of the index in the loop is matched by one of the pointer.
            let in_outer: Vec<_> = stores[&index]
                .iter()
                .filter(|(bi, _, _)| outer.body.contains(&func.blocks[*bi].id))
                .collect();
            let [(step_bb, _, next)] = in_outer[..] else {
                continue;
            };
            if *step_bb != latch {
                continue;
            }
            let (Some(k), Some(p)) = (rec(inner, index), rec(inner, ptr)) else {
                continue;
            };
            if k.step.checked_mul(scale) != Some(p.step) || k.step <= 0 {
                continue;
            }
            // The index serves nothing else, so the loop sheds as much as it takes on.
            let only_steps = loads[&index].iter().all(|(bi, v)| {
                let uses = facts.val_uses.get(v).copied().unwrap_or(0);
                let feeds = (*bi == setup
                    && chain
                        .iter()
                        .any(|&c| func.blocks[setup].insts[c].dst() == Some(*v)))
                    || (*bi == latch && steps(func, latch, *v, *next));
                uses == 0 || (uses == 1 && feeds)
            });
            if !only_steps || facts.val_uses.get(next).copied() != Some(1) {
                continue;
            }
            let first =
                find_loop_iv_init(func, &cfg, func.blocks[preheader].id, index, &facts.consts);
            // A widened index must not wrap, as the pointer would run on.
            if widened {
                let trips = |lp: &SingleLatchLoop| -> Option<i64> {
                    let guard = match_top_tested_guard(func, lp, &facts.bb_idx)?;
                    let bound = *facts.consts.get(&guard.bound_val)?;
                    let slot = loads
                        .iter()
                        .find_map(|(s, l)| l.iter().any(|l| l.1 == guard.iv_val).then_some(*s))?;
                    let iv: ScevAddRec = rec(lp, slot)?;
                    (iv.ty == guard.ty).then_some(())?;
                    i64::try_from(constant_trip_count(&iv, guard.continue_op, bound)?).ok()
                };
                let counted = || {
                    let rounds = trips(inner)?.checked_mul(trips(outer)?)?;
                    rounds
                        .checked_mul(k.step)?
                        .checked_add(first.filter(|f| *f >= 0)?)
                };
                // Every step follows an access, whose index is below the length of the array.
                let indexed = || {
                    accesses_every_round(func, &cfg, inner, &facts, ptr)
                        .then_some(i64::from(len?.0) - 1 + k.step)
                };
                let fits = |end: Option<i64>| end.is_some_and(|e| fits_int(e, k.ty));
                if !fits(counted()) && !fits(indexed()) {
                    continue;
                }
            }
            return Some(Cursor {
                ptr,
                index,
                setup,
                preheader,
                latch,
                chain,
                start: val,
                first,
            });
        }
    }
    None
}

/// Whether each round of `lp` reads or writes through `ptr` before stepping it.
fn accesses_every_round(
    func: &IrFunction,
    cfg: &Cfg,
    lp: &SingleLatchLoop,
    facts: &FnLoopFacts,
    ptr: SlotId,
) -> bool {
    lp.body
        .iter()
        .filter(|b| cfg.dominates(**b, lp.latch))
        .any(|b| {
            let mut held = None;
            for inst in &func.blocks[facts.bb_idx[b]].insts {
                match inst {
                    IrInst::LoadLocal { dst, slot, .. } if *slot == ptr => held = Some(*dst),
                    IrInst::StoreLocal { slot, .. } if *slot == ptr => return false,
                    IrInst::LoadPtr { addr, .. } | IrInst::StorePtr { addr, .. }
                        if held == Some(*addr) =>
                    {
                        return true;
                    }
                    _ => {}
                }
            }
            false
        })
}

/// Whether `v` only feeds the addition that produces `next`.
fn steps(func: &IrFunction, bi: usize, v: ValueId, next: ValueId) -> bool {
    func.blocks[bi].insts.iter().any(|i| {
        matches!(i, IrInst::BinOp { dst, op: IrBinOp::Add, lhs, rhs, .. }
            if *dst == next && (*lhs == v || *rhs == v))
    })
}

/// Reads a start address as `base + index * scale` with an unchanging `base`.
struct Setup<'a, P: Fn(SlotId) -> bool> {
    insts: &'a [IrInst],
    index: Option<SlotId>,
    /// Blocks of the outer loop.
    body: &'a BTreeSet<BlockId>,
    facts: &'a FnLoopFacts,
    stores: &'a HashMap<SlotId, Vec<(usize, usize, ValueId)>>,
    private: &'a P,
    func: &'a IrFunction,
    pointer_bytes: u16,
    globals: &'a [IrGlobal],
    chain: Vec<usize>,
    widened: bool,
    /// Length and element size of the integer array that `base` addresses.
    len: Option<(u32, i64)>,
    /// A constant is added to the address.
    offset: bool,
}

impl<P: Fn(SlotId) -> bool> Setup<'_, P> {
    /// Factor of the index in `v`, collecting the instructions that compute it.
    fn coefficient(&mut self, v: ValueId) -> Option<i64> {
        if self.chain.len() >= MAX_SETUP_INSTS {
            return None;
        }
        let Some(at) = self.insts.iter().position(|i| i.dst() == Some(v)) else {
            // A value from outside the loop is at hand in front of it, too.
            let outside = self
                .facts
                .def_bb
                .get(&v)
                .is_some_and(|b| !self.body.contains(b));
            return outside.then_some(0);
        };
        let bits = |ty: &IrType| match ty {
            IrType::Int(it) => Some((it.bit_width() as u16, it.is_signed())),
            _ => None,
        };
        let len_of = |ty: &IrType| match ty {
            IrType::Array { elem, len } => match **elem {
                IrType::Int(it) => Some((*len, it.byte_size() as i64)),
                _ => None,
            },
            _ => None,
        };
        match &self.insts[at] {
            IrInst::LoadLocal {
                ty: IrType::Ref { inner, .. },
                ..
            } => self.len = len_of(inner),
            IrInst::AddrLocal { slot, .. } => {
                let local = self.func.locals.iter().find(|l| l.id == *slot);
                self.len = local.and_then(|l| len_of(&l.ty));
            }
            IrInst::AddrGlobal { global, .. } => {
                self.len = self
                    .globals
                    .get(*global as usize)
                    .and_then(|g| len_of(&g.ty));
            }
            IrInst::FieldAddr { .. } => self.offset = true,
            IrInst::BinOp {
                op: IrBinOp::Add,
                lhs,
                rhs,
                ..
            } => {
                let constant = |v| self.facts.consts.contains_key(v);
                self.offset |= constant(lhs) || constant(rhs);
            }
            _ => {}
        }
        let pointer_bits = self.pointer_bytes * 8;
        let scale = match &self.insts[at] {
            IrInst::ConstInt { .. } | IrInst::AddrGlobal { .. } | IrInst::AddrLocal { .. } => 0,
            IrInst::LoadLocal { slot, .. } if (self.private)(*slot) => {
                let changes = self.stores.get(slot).is_some_and(|s| {
                    s.iter()
                        .any(|(bi, _, _)| self.body.contains(&self.func.blocks[*bi].id))
                });
                if !changes {
                    0
                } else if self.index.is_none_or(|i| i == *slot) {
                    self.index = Some(*slot);
                    1
                } else {
                    return None;
                }
            }
            IrInst::FieldAddr { base, .. } => self.coefficient(*base)?,
            IrInst::Cast {
                val,
                from_ty,
                to_ty,
                ..
            } => {
                let ((from, signed), (to, _)) = (bits(from_ty)?, bits(to_ty)?);
                // Only the index itself is known not to wrap.
                let direct = self
                    .insts
                    .iter()
                    .any(|i| matches!(i, IrInst::LoadLocal { dst, .. } if dst == val));
                if signed || to != pointer_bits || from > to || (from < to && !direct) {
                    return None;
                }
                let scale = self.coefficient(*val)?;
                self.widened |= from < to && scale != 0;
                scale
            }
            IrInst::BinOp {
                op,
                mode,
                ty,
                lhs,
                rhs,
                ..
            } if *mode == ArithMode::Wrapping && bits(ty)?.0 == pointer_bits => match op {
                IrBinOp::Add => {
                    let l = self.coefficient(*lhs)?;
                    l.checked_add(self.coefficient(*rhs)?)?
                }
                IrBinOp::Mul | IrBinOp::Shl => {
                    let c = *self.facts.consts.get(rhs)?;
                    self.coefficient(*rhs)?;
                    let l = self.coefficient(*lhs)?;
                    if *op == IrBinOp::Mul {
                        l.checked_mul(c)?
                    } else {
                        l.checked_mul(1i64.checked_shl(u32::try_from(c).ok()?)?)?
                    }
                }
                _ => return None,
            },
            _ => return None,
        };
        self.chain.push(at);
        Some(scale)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const INDEX: SlotId = 1;
    const PTR: SlotId = 2;

    struct Build {
        func: IrFunction,
        insts: Vec<IrInst>,
    }

    impl Build {
        fn value(&mut self) -> ValueId {
            self.func.next_val += 1;
            self.func.next_val - 1
        }
        fn constant(&mut self, it: IntType, val: i64) -> ValueId {
            let dst = self.value();
            let ty = IrType::Int(it);
            self.insts.push(IrInst::ConstInt { dst, ty, val });
            dst
        }
        fn load(&mut self, slot: SlotId) -> ValueId {
            let dst = self.value();
            let ty = self.func.locals[slot as usize].ty.clone();
            self.insts.push(IrInst::LoadLocal { dst, slot, ty });
            dst
        }
        fn store(&mut self, slot: SlotId, val: ValueId) {
            let ty = self.func.locals[slot as usize].ty.clone();
            self.insts.push(IrInst::StoreLocal { slot, val, ty });
        }
        fn op(&mut self, op: IrBinOp, it: IntType, lhs: ValueId, rhs: ValueId) -> ValueId {
            let dst = self.value();
            self.insts.push(IrInst::BinOp {
                dst,
                op,
                mode: ArithMode::Wrapping,
                ty: IrType::Int(it),
                lhs,
                rhs,
                site_id: 0,
            });
            dst
        }
        fn step(&mut self, slot: SlotId, it: IntType) {
            let v = self.load(slot);
            let one = self.constant(it, 1);
            let next = self.op(IrBinOp::Add, it, v, one);
            self.store(slot, next);
        }
        fn end(&mut self, term: Terminator) {
            let id = self.func.blocks.len() as BlockId;
            let insts = std::mem::take(&mut self.insts);
            self.func.blocks.push(BasicBlock { id, insts, term });
        }
        /// Loop header `id` that runs its body while `slot < bound`.
        fn header(&mut self, slot: SlotId, bound: i64, then_bb: BlockId, else_bb: BlockId) {
            let v = self.load(slot);
            let n = self.constant(IntType::U8, bound);
            let cond = self.op(IrBinOp::Lt, IntType::U8, v, n);
            self.end(Terminator::Branch {
                cond,
                then_bb,
                else_bb,
            });
        }
    }

    /// `k = 0; for r in 0..rounds { p = base + k; for i in 0..4 { use(*p); p += 1; k += 1 } }`
    fn nest(rounds: i64, len: u32) -> IrFunction {
        let byte = IrType::Int(IntType::U8);
        let array = IrType::Array {
            elem: Box::new(byte.clone()),
            len,
        };
        let base = IrType::Ref {
            mutable: false,
            inner: Box::new(array),
        };
        let local = |id, ty: &IrType| LocalSlot::new(id, format!("l{id}"), ty.clone(), true);
        let mut b = Build {
            func: IrFunction {
                param_count: 1,
                locals: vec![
                    local(0, &base),
                    local(INDEX, &byte),
                    local(PTR, &IrType::Int(IntType::U16)),
                    local(3, &byte),
                    local(4, &byte),
                    local(5, &byte),
                ],
                ..IrFunction::default()
            },
            insts: Vec::new(),
        };
        let zero = b.constant(IntType::U8, 0);
        b.store(INDEX, zero);
        b.store(3, zero);
        b.end(Terminator::Goto(1));
        b.header(3, rounds, 2, 6);
        // Block 2 sets up the inner loop.
        let inner = b.constant(IntType::U8, 0);
        b.store(4, inner);
        let (start, k, wide) = (b.load(0), b.load(INDEX), b.value());
        b.insts.push(IrInst::Cast {
            dst: wide,
            val: k,
            from_ty: byte.clone(),
            to_ty: IrType::Int(IntType::U16),
        });
        let p = b.op(IrBinOp::Add, IntType::U16, start, wide);
        b.store(PTR, p);
        b.end(Terminator::Goto(3));
        b.header(4, 4, 4, 5);
        let (addr, dst) = (b.load(PTR), b.value());
        b.insts.push(IrInst::LoadPtr {
            dst,
            addr,
            ty: byte,
            volatile: false,
        });
        b.store(5, dst);
        b.step(INDEX, IntType::U8);
        b.step(PTR, IntType::U16);
        b.step(4, IntType::U8);
        b.end(Terminator::Goto(3));
        b.step(3, IntType::U8);
        b.end(Terminator::Goto(1));
        let result = b.load(5);
        b.end(Terminator::Return(Some(result)));
        b.func
    }

    fn stores(bb: &BasicBlock, s: SlotId) -> bool {
        bb.insts
            .iter()
            .any(|i| matches!(i, IrInst::StoreLocal { slot, .. } if *slot == s))
    }

    #[test]
    fn the_pointer_is_set_up_once_when_the_index_cannot_wrap() {
        // 63 rounds of 4 fit a byte, 64 wrap it, and an array of 200 bounds any count.
        for (rounds, len, moves) in [(63, 256, true), (64, 256, false), (200, 200, true)] {
            let mut f = nest(rounds, len);
            assert_eq!(
                carry_nested_cursors(&mut f, &[], true, 2),
                moves,
                "{rounds} {len}"
            );
            assert_eq!(stores(&f.blocks[0], PTR), moves, "{rounds} {len}");
            assert_eq!(stores(&f.blocks[2], PTR), !moves, "{rounds} {len}");
            assert_eq!(stores(&f.blocks[4], INDEX), !moves, "{rounds} {len}");
        }
        // A build that checks bounds has no use for the length argument.
        assert!(!carry_nested_cursors(&mut nest(200, 200), &[], false, 2));
    }
}
