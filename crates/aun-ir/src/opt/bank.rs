//! Coalescing and loop hoisting of `with bank(...)` regions in the same `bank_group` (#673, #687).
//!
//! 1. Same-block coalescing: `BankExit(G, R, E); <bank-transparent ops>; BankEnter(G, B, D)`
//!    switches directly to `B` without restoring `R` or pulsing `ei; di` (when `!E || D`).
//! 2. Loop-level hoisting: when a natural loop's body only uses banks of a single group `G`
//!    (with consistent restore banks and `di` discipline) and all instructions outside active
//!    bank regions are transparent to `G` (including loads/stores to locals or globals proven
//!    outside `G`'s address window), hoist `CriticalEnter` (`di`) to the preheader edge and
//!    `BankExit` to every loop exit edge (and early `Return` inside the loop).

use crate::cfg::Cfg;
use crate::{
    ArithMode, BankGroupDef, BlockId, IrBinOp, IrFunction, IrGlobal, IrInst, IrProgram, Terminator,
    ValueId,
};
use std::collections::{HashMap, HashSet};

struct BankTransparencyCtx<'a> {
    globals: &'a [IrGlobal],
    bank_groups: &'a [BankGroupDef],
    num_params: usize,
    escaped_locals: Vec<bool>,
    def_map: HashMap<ValueId, &'a IrInst>,
    slot_stores: HashMap<u32, Vec<ValueId>>,
}

impl<'a> BankTransparencyCtx<'a> {
    fn new(func: &'a IrFunction, globals: &'a [IrGlobal], bank_groups: &'a [BankGroupDef]) -> Self {
        let mut def_map = HashMap::new();
        let mut slot_stores: HashMap<u32, Vec<ValueId>> = HashMap::new();
        for bb in &func.blocks {
            for inst in &bb.insts {
                if let Some(d) = inst.dst() {
                    def_map.insert(d, inst);
                }
                if let IrInst::StoreLocal { slot, val, .. } = inst {
                    slot_stores.entry(*slot).or_default().push(*val);
                }
            }
        }
        Self {
            globals,
            bank_groups,
            num_params: func.param_count,
            escaped_locals: func.escaped_locals(),
            def_map,
            slot_stores,
        }
    }

    fn group_def(&self, group: &str) -> Option<&'a BankGroupDef> {
        self.bank_groups.iter().find(|bg| bg.name == group)
    }

    fn global_safe_outside_group(&self, global_id: u32, group: &str, is_store: bool) -> bool {
        let Some(g) = self.globals.get(global_id as usize) else {
            return false;
        };
        if g.volatile {
            return false;
        }
        let Some(bg) = self.group_def(group) else {
            return false;
        };
        if let Some(sp) = g.space.as_deref()
            && bg.banks.iter().any(|b| b.name == sp)
        {
            return false;
        }
        if let Some(addr) = g.fixed_addr
            && addr >= bg.start as u32
            && addr <= bg.end as u32
        {
            return false;
        }
        if is_store {
            // Do not move a bank switch across a write to a global referenced by the switch.
            let referenced = bg.switches.iter().any(|(_, ops)| {
                ops.iter().any(|op| {
                    op.val_expr.contains(&g.name)
                        || g.export_name
                            .as_deref()
                            .is_some_and(|ex| op.val_expr.contains(ex))
                })
            });
            if referenced {
                return false;
            }
        }
        true
    }

    fn ptr_proven_outside_group(
        &self,
        val: ValueId,
        group: &str,
        is_store: bool,
        visiting_vals: &mut HashSet<ValueId>,
        visiting_slots: &mut HashSet<u32>,
    ) -> bool {
        if !visiting_vals.insert(val) {
            return true;
        }
        let Some(inst) = self.def_map.get(&val).copied() else {
            return false;
        };
        let res = match inst {
            IrInst::AddrLocal { .. } => true,
            IrInst::AddrGlobal { global, .. } => {
                self.global_safe_outside_group(*global, group, is_store)
            }
            IrInst::IndexAddr { base, .. } | IrInst::FieldAddr { base, .. } => {
                self.ptr_proven_outside_group(*base, group, is_store, visiting_vals, visiting_slots)
            }
            IrInst::Cast { val: inner, .. } => self.ptr_proven_outside_group(
                *inner,
                group,
                is_store,
                visiting_vals,
                visiting_slots,
            ),
            IrInst::BinOp {
                op: IrBinOp::Add,
                lhs,
                rhs,
                ..
            } => {
                self.ptr_proven_outside_group(*lhs, group, is_store, visiting_vals, visiting_slots)
                    || self.ptr_proven_outside_group(
                        *rhs,
                        group,
                        is_store,
                        visiting_vals,
                        visiting_slots,
                    )
            }
            IrInst::BinOp {
                op: IrBinOp::Sub,
                lhs,
                ..
            } => {
                self.ptr_proven_outside_group(*lhs, group, is_store, visiting_vals, visiting_slots)
            }
            IrInst::LoadLocal { slot, .. } => {
                if (*slot as usize) < self.num_params
                    || self
                        .escaped_locals
                        .get(*slot as usize)
                        .copied()
                        .unwrap_or(true)
                {
                    return false;
                }
                if !visiting_slots.insert(*slot) {
                    return true;
                }
                let ok = self.slot_stores.get(slot).is_some_and(|stores| {
                    !stores.is_empty()
                        && stores.iter().all(|&sv| {
                            self.ptr_proven_outside_group(
                                sv,
                                group,
                                is_store,
                                visiting_vals,
                                visiting_slots,
                            )
                        })
                });
                visiting_slots.remove(slot);
                ok
            }
            IrInst::Phi { incoming, .. } => {
                !incoming.is_empty()
                    && incoming.iter().all(|&(_, iv)| {
                        self.ptr_proven_outside_group(
                            iv,
                            group,
                            is_store,
                            visiting_vals,
                            visiting_slots,
                        )
                    })
            }
            _ => false,
        };
        visiting_vals.remove(&val);
        res
    }

    /// Returns `true` when `inst` cannot touch `group`'s banked memory, cannot invoke
    /// calls/asm/I/O, and cannot trap, so it is safe to execute across a bank switch or `di`
    /// region for `group`.
    fn is_bank_transparent(&self, inst: &IrInst, group: &str) -> bool {
        match inst {
            IrInst::ConstInt { .. }
            | IrInst::ConstBool { .. }
            | IrInst::AddrLocal { .. }
            | IrInst::AddrGlobal { .. }
            | IrInst::AddrFn { .. }
            | IrInst::FieldAddr { .. }
            | IrInst::IndexAddr { .. }
            | IrInst::LoadLocal { .. }
            | IrInst::StoreLocal { .. }
            | IrInst::UnOp { .. }
            | IrInst::Cast { .. }
            | IrInst::Select { .. }
            | IrInst::Phi { .. } => true,
            IrInst::BinOp { op, mode, .. } => match op {
                IrBinOp::Eq
                | IrBinOp::Ne
                | IrBinOp::Lt
                | IrBinOp::Le
                | IrBinOp::Gt
                | IrBinOp::Ge
                | IrBinOp::BitAnd
                | IrBinOp::BitOr
                | IrBinOp::BitXor
                | IrBinOp::Shl
                | IrBinOp::Shr => true,
                IrBinOp::Div | IrBinOp::Rem => false,
                _ => matches!(mode, ArithMode::Wrapping | ArithMode::Saturating),
            },
            IrInst::LoadPtr {
                addr,
                volatile: false,
                ..
            } => {
                let mut vv = HashSet::new();
                let mut vs = HashSet::new();
                self.ptr_proven_outside_group(*addr, group, false, &mut vv, &mut vs)
            }
            IrInst::StorePtr {
                addr,
                volatile: false,
                ..
            } => {
                let mut vv = HashSet::new();
                let mut vs = HashSet::new();
                self.ptr_proven_outside_group(*addr, group, true, &mut vv, &mut vs)
            }
            _ => false,
        }
    }
}

/// Coalesces adjacent `BankExit` + `BankEnter` pairs on the same `bank_group` within a BB.
fn coalesce_bb_banks(
    func: &mut IrFunction,
    globals: &[IrGlobal],
    bank_groups: &[BankGroupDef],
) -> bool {
    let mut changed = false;
    loop {
        let mut to_remove: Vec<(usize, usize, usize, bool)> = Vec::new();
        {
            let ctx = BankTransparencyCtx::new(func, globals, bank_groups);
            for (bb_idx, bb) in func.blocks.iter().enumerate() {
                let mut i = 0usize;
                while i < bb.insts.len() {
                    let (exit_group, restore_ei) = match &bb.insts[i] {
                        IrInst::BankExit {
                            group, restore_ei, ..
                        } => (group.as_str(), *restore_ei),
                        _ => {
                            i += 1;
                            continue;
                        }
                    };
                    let mut j = i + 1;
                    while j < bb.insts.len() && ctx.is_bank_transparent(&bb.insts[j], exit_group) {
                        j += 1;
                    }
                    if j < bb.insts.len()
                        && let IrInst::BankEnter {
                            group: enter_group,
                            needs_di,
                            ..
                        } = &bb.insts[j]
                        && enter_group == exit_group
                        && (!restore_ei || *needs_di)
                    {
                        to_remove.push((bb_idx, i, j, restore_ei));
                        i = j + 1;
                        continue;
                    }
                    i += 1;
                }
            }
        }
        if to_remove.is_empty() {
            break;
        }
        for (bb_idx, exit_i, enter_j, restore_ei) in to_remove.into_iter().rev() {
            if restore_ei
                && let IrInst::BankEnter { needs_di, .. } = &mut func.blocks[bb_idx].insts[enter_j]
            {
                *needs_di = false;
            }
            func.blocks[bb_idx].insts.remove(exit_i);
        }
        changed = true;
    }
    changed
}

/// Hoists `needs_di` (`CriticalEnter`) to the preheader edge and `BankExit` to every loop exit
/// edge (including early exits and `Return`s) for natural loops whose body only uses banks of one
/// `bank_group` and whose non-banked instructions are transparent to that group (#673, #687).
fn hoist_loop_bank_exits(
    func: &mut IrFunction,
    globals: &[IrGlobal],
    bank_groups: &[BankGroupDef],
) -> bool {
    let mut changed = false;
    let mut processed_headers: HashSet<BlockId> = HashSet::new();

    loop {
        let cfg = Cfg::build(func);
        let mut loops = cfg.natural_loops().to_vec();
        if loops.is_empty() {
            break;
        }
        // Try outermost loops first so nested loops in the same bank group hoist once.
        loops.sort_by(|a, b| {
            b.body
                .len()
                .cmp(&a.body.len())
                .then(a.header.cmp(&b.header))
        });

        let mut did_one = false;
        for lp in loops {
            if !processed_headers.insert(lp.header) {
                continue;
            }
            let id_to_idx: HashMap<BlockId, usize> = func
                .blocks
                .iter()
                .enumerate()
                .map(|(i, b)| (b.id, i))
                .collect();
            let mut preds: HashMap<BlockId, Vec<BlockId>> = HashMap::new();
            for bb in &func.blocks {
                match bb.term {
                    Terminator::Goto(t) => preds.entry(t).or_default().push(bb.id),
                    Terminator::Branch {
                        then_bb, else_bb, ..
                    } => {
                        preds.entry(then_bb).or_default().push(bb.id);
                        if else_bb != then_bb {
                            preds.entry(else_bb).or_default().push(bb.id);
                        }
                    }
                    Terminator::Return(_) | Terminator::Unreachable => {}
                }
            }

            let hdr_preds = preds.get(&lp.header).map_or(&[][..], Vec::as_slice);
            let outside_preds: Vec<BlockId> = hdr_preds
                .iter()
                .copied()
                .filter(|p| !lp.body.contains(p))
                .collect();
            if outside_preds.len() != 1 {
                continue;
            }
            let pre_id = outside_preds[0];
            if !id_to_idx.contains_key(&pre_id) || !id_to_idx.contains_key(&lp.header) {
                continue;
            }
            // Reject loops with any external entry into a non-header block of `lp.body`.
            let has_secondary_entry = lp.body.iter().any(|&bid| {
                bid != lp.header
                    && preds
                        .get(&bid)
                        .is_some_and(|ps| ps.iter().any(|p| !lp.body.contains(p)))
            });
            if has_secondary_entry {
                continue;
            }

            // Inspect all blocks in `lp.body`:
            // - Must contain at least one `BankEnter` and at least one `BankExit`.
            // - All `BankEnter` / `BankExit` must share one `group`, one `restore_banks`, and
            //   one `restore_ei` (with `needs_di == true` on region-opening enters iff `restore_ei`).
            // - No `CriticalEnter` / `CriticalExit` anywhere in `lp.body`.
            // - Every instruction outside an active `BankEnter..BankExit` span must be
            //   transparent to `group`.
            let (group, restore_banks, restore_ei) = {
                let ctx = BankTransparencyCtx::new(func, globals, bank_groups);
                let mut found_group: Option<String> = None;
                let mut found_restore: Option<(Vec<String>, bool)> = None;
                let mut saw_enter = false;
                let mut saw_exit = false;
                let mut ok = true;

                for &bid in &lp.body {
                    let Some(&bidx) = id_to_idx.get(&bid) else {
                        ok = false;
                        break;
                    };
                    let mut in_bank = false;
                    for inst in &func.blocks[bidx].insts {
                        match inst {
                            IrInst::BankEnter {
                                group: g, needs_di, ..
                            } => {
                                saw_enter = true;
                                if let Some(ref fg) = found_group {
                                    if fg != g {
                                        ok = false;
                                        break;
                                    }
                                } else {
                                    found_group = Some(g.clone());
                                }
                                if let Some((_, rei)) = &found_restore
                                    && !in_bank
                                    && *needs_di != *rei
                                {
                                    ok = false;
                                    break;
                                }
                                in_bank = true;
                            }
                            IrInst::BankExit {
                                group: g,
                                restore_banks: rb,
                                restore_ei: rei,
                            } => {
                                saw_exit = true;
                                if let Some(ref fg) = found_group {
                                    if fg != g {
                                        ok = false;
                                        break;
                                    }
                                } else {
                                    found_group = Some(g.clone());
                                }
                                if let Some((ref frb, frei)) = found_restore {
                                    if frb != rb || frei != *rei {
                                        ok = false;
                                        break;
                                    }
                                } else {
                                    found_restore = Some((rb.clone(), *rei));
                                }
                                in_bank = false;
                            }
                            IrInst::CriticalEnter | IrInst::CriticalExit => {
                                ok = false;
                                break;
                            }
                            _ => {}
                        }
                    }
                    if !ok {
                        break;
                    }
                }
                if !ok || !saw_enter || !saw_exit {
                    continue;
                }
                let Some(group) = found_group else {
                    continue;
                };
                let Some((restore_banks, restore_ei)) = found_restore else {
                    continue;
                };

                // Second pass over `lp.body` now that `group` and `restore_ei` are known:
                // verify `needs_di` consistency and bank-transparency outside active bank regions.
                for &bid in &lp.body {
                    let bidx = id_to_idx[&bid];
                    let mut in_bank = false;
                    for inst in &func.blocks[bidx].insts {
                        match inst {
                            IrInst::BankEnter { needs_di, .. } => {
                                if !in_bank && *needs_di != restore_ei {
                                    ok = false;
                                    break;
                                }
                                if in_bank && *needs_di {
                                    ok = false;
                                    break;
                                }
                                in_bank = true;
                            }
                            IrInst::BankExit { .. } => {
                                in_bank = false;
                            }
                            _ => {
                                if !in_bank && !ctx.is_bank_transparent(inst, &group) {
                                    ok = false;
                                    break;
                                }
                            }
                        }
                    }
                    if !ok {
                        break;
                    }
                }
                if !ok {
                    continue;
                }
                (group, restore_banks, restore_ei)
            };

            // Collect all loop exit edges `(src_in_body, dst_outside)` and early `Return` blocks.
            let mut exit_edges: Vec<(BlockId, BlockId)> = Vec::new();
            let mut return_blocks: Vec<BlockId> = Vec::new();
            for &bid in &lp.body {
                let bidx = id_to_idx[&bid];
                match func.blocks[bidx].term {
                    Terminator::Goto(t) => {
                        if !lp.body.contains(&t) {
                            exit_edges.push((bid, t));
                        }
                    }
                    Terminator::Branch {
                        then_bb, else_bb, ..
                    } => {
                        if !lp.body.contains(&then_bb) {
                            exit_edges.push((bid, then_bb));
                        }
                        if else_bb != then_bb && !lp.body.contains(&else_bb) {
                            exit_edges.push((bid, else_bb));
                        }
                    }
                    Terminator::Return(_) => return_blocks.push(bid),
                    Terminator::Unreachable => {}
                }
            }
            if exit_edges.is_empty() && return_blocks.is_empty() {
                continue;
            }

            let mut next_bb_id = func.blocks.iter().map(|b| b.id).max().unwrap_or(0) + 1;

            // 1. Hoist `CriticalEnter` onto `pre_id -> lp.header` edge (if `restore_ei`).
            if restore_ei {
                let pre_idx = func.blocks.iter().position(|b| b.id == pre_id).unwrap();
                let hdr_idx = func.blocks.iter().position(|b| b.id == lp.header).unwrap();
                if matches!(func.blocks[pre_idx].term, Terminator::Goto(t) if t == lp.header) {
                    func.blocks[pre_idx].insts.push(IrInst::CriticalEnter);
                } else {
                    let pre_bank_id = next_bb_id;
                    next_bb_id += 1;
                    match &mut func.blocks[pre_idx].term {
                        Terminator::Branch {
                            then_bb, else_bb, ..
                        } => {
                            if *then_bb == lp.header {
                                *then_bb = pre_bank_id;
                            }
                            if *else_bb == lp.header {
                                *else_bb = pre_bank_id;
                            }
                        }
                        _ => continue,
                    }
                    for inst in &mut func.blocks[hdr_idx].insts {
                        if let IrInst::Phi { incoming, .. } = inst {
                            for (pred, _) in incoming {
                                if *pred == pre_id {
                                    *pred = pre_bank_id;
                                }
                            }
                        }
                    }
                    func.blocks.insert(
                        hdr_idx,
                        crate::BasicBlock {
                            id: pre_bank_id,
                            insts: vec![IrInst::CriticalEnter],
                            term: Terminator::Goto(lp.header),
                        },
                    );
                }
            }

            // 2. Strip `needs_di` from all `BankEnter`s and remove all `BankExit`s in `lp.body`.
            for bb in &mut func.blocks {
                if !lp.body.contains(&bb.id) {
                    continue;
                }
                for inst in &mut bb.insts {
                    if let IrInst::BankEnter { needs_di, .. } = inst {
                        *needs_di = false;
                    }
                }
                bb.insts.retain(|i| !matches!(i, IrInst::BankExit { .. }));
            }

            // 3. Emit `BankExit` on every exit edge and before every `Return` inside `lp.body`.
            let bank_exit_inst = IrInst::BankExit {
                group,
                restore_banks,
                restore_ei,
            };
            for rbid in return_blocks {
                if let Some(ridx) = func.blocks.iter().position(|b| b.id == rbid) {
                    func.blocks[ridx].insts.push(bank_exit_inst.clone());
                }
            }
            for (src_id, dst_id) in exit_edges {
                // Count current predecessors of `dst_id`.
                let mut dst_pred_count = 0usize;
                for bb in &func.blocks {
                    match bb.term {
                        Terminator::Goto(t) if t == dst_id => dst_pred_count += 1,
                        Terminator::Branch {
                            then_bb, else_bb, ..
                        } => {
                            if then_bb == dst_id {
                                dst_pred_count += 1;
                            }
                            if else_bb == dst_id && else_bb != then_bb {
                                dst_pred_count += 1;
                            }
                        }
                        _ => {}
                    }
                }
                let dst_idx = func.blocks.iter().position(|b| b.id == dst_id).unwrap();
                if dst_pred_count == 1 {
                    let insert_pos = func.blocks[dst_idx]
                        .insts
                        .iter()
                        .take_while(|i| matches!(i, IrInst::Phi { .. }))
                        .count();
                    func.blocks[dst_idx]
                        .insts
                        .insert(insert_pos, bank_exit_inst.clone());
                } else {
                    let post_bank_id = next_bb_id;
                    next_bb_id += 1;
                    let src_idx = func.blocks.iter().position(|b| b.id == src_id).unwrap();
                    match &mut func.blocks[src_idx].term {
                        Terminator::Goto(t) if *t == dst_id => *t = post_bank_id,
                        Terminator::Branch {
                            then_bb, else_bb, ..
                        } => {
                            if *then_bb == dst_id {
                                *then_bb = post_bank_id;
                            }
                            if *else_bb == dst_id {
                                *else_bb = post_bank_id;
                            }
                        }
                        _ => {}
                    }
                    for inst in &mut func.blocks[dst_idx].insts {
                        if let IrInst::Phi { incoming, .. } = inst {
                            for (pred, _) in incoming {
                                if *pred == src_id {
                                    *pred = post_bank_id;
                                }
                            }
                        }
                    }
                    func.blocks.insert(
                        dst_idx,
                        crate::BasicBlock {
                            id: post_bank_id,
                            insts: vec![bank_exit_inst.clone()],
                            term: Terminator::Goto(dst_id),
                        },
                    );
                }
            }

            changed = true;
            did_one = true;
            break;
        }
        if !did_one {
            break;
        }
    }

    changed
}

/// Coalesces adjacent `with bank(...)` regions of the same `bank_group` across the program (#673, #687).
pub fn coalesce_bank_regions(program: &mut IrProgram) -> bool {
    let mut changed = false;
    let globals = program.globals.clone();
    let bank_groups = program
        .target
        .as_ref()
        .map_or_else(Vec::new, |t| t.bank_groups.clone());
    for func in &mut program.functions {
        if func.blocks.is_empty() {
            continue;
        }
        let has_bank = func.blocks.iter().any(|bb| {
            bb.insts
                .iter()
                .any(|i| matches!(i, IrInst::BankEnter { .. } | IrInst::BankExit { .. }))
        });
        if !has_bank {
            continue;
        }
        changed |= coalesce_bb_banks(func, &globals, &bank_groups);
        changed |= hoist_loop_bank_exits(func, &globals, &bank_groups);
    }
    changed
}
