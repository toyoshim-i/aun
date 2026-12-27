//! Exit-hook synthesis for child `machine` fields and `pool.free()` elements.
//!
//! Each `StateDef::on_exit` stays the single entry point for exiting that state:
//! - Before `lower_functions`, states containing fields whose type recursively contains any
//!   `machine` with an `on_exit` hook have their `on_exit` wrapped to exit those fields in
//!   declaration order (innermost-out) and then invoke the state's own `on_exit`.
//! - During `lower_functions`, `pool.free()` on `Pool<T, N>` calls a cached `__aun_exit_*` helper
//!   for `T` (handling `machine` active-state chain + `shared_fields`, `struct` fields, and fixed
//!   arrays `[M; N]` in index order `0..len`) after `PoolElemAddr`'s debug trap check.

use super::*;
use std::collections::HashSet;

struct ExitFnBuilder {
    func: IrFunction,
    cur_bb: BlockId,
}

impl ExitFnBuilder {
    fn new(
        id: u32,
        name: String,
        elem_ty: IrType,
        owner_state: Option<(u32, u8)>,
        overlay_state: Option<(String, String)>,
    ) -> Self {
        let self_ty = IrType::Ref {
            mutable: true,
            inner: Box::new(elem_ty),
        };
        Self {
            func: IrFunction {
                id,
                name,
                is_pub: false,
                inline_hint: InlineHint::Auto,
                is_hot: false,
                branch_hints: Default::default(),
                unroll_hints: Default::default(),
                param_count: 1,
                locals: vec![LocalSlot {
                    id: 0,
                    name: "self".into(),
                    ty: self_ty,
                    mutable: false,
                }],
                ret_ty: IrType::Unit,
                is_test: false,
                expected_panic: None,
                is_reentrant: false,
                interrupt_source: None,
                isr_using: None,
                requires_banks: Vec::new(),
                requires_di: false,
                overlay_state,
                owner_state,
                mock_target: None,
                export_name: None,
                cycle_budget: None,
                loop_bounds: HashMap::new(),
                blocks: vec![BasicBlock::default()],
                next_val: 0,
            },
            cur_bb: 0,
        }
    }

    fn fresh_val(&mut self) -> ValueId {
        let id = self.func.next_val;
        self.func.next_val += 1;
        id
    }

    fn alloc_local(&mut self, name: &str, ty: IrType, mutable: bool) -> SlotId {
        let id = self.func.locals.len() as SlotId;
        self.func.locals.push(LocalSlot {
            id,
            name: name.into(),
            ty,
            mutable,
        });
        id
    }

    fn new_block(&mut self) -> BlockId {
        let id = self.func.blocks.len() as BlockId;
        self.func.blocks.push(BasicBlock {
            id,
            insts: Vec::new(),
            term: Terminator::Unreachable,
        });
        id
    }

    fn emit(&mut self, inst: IrInst) {
        self.func.blocks[self.cur_bb as usize].insts.push(inst);
    }

    fn set_term(&mut self, term: Terminator) {
        self.func.blocks[self.cur_bb as usize].term = term;
    }

    fn load_self(&mut self, self_ptr_ty: &IrType) -> ValueId {
        let dst = self.fresh_val();
        self.emit(IrInst::LoadLocal {
            dst,
            slot: 0,
            ty: self_ptr_ty.clone(),
        });
        dst
    }

    fn call_field_at(&mut self, self_ptr_ty: &IrType, offset: u16, func: u32) {
        let base = self.load_self(self_ptr_ty);
        let arg = if offset == 0 {
            base
        } else {
            let dst = self.fresh_val();
            self.emit(IrInst::FieldAddr {
                dst,
                base,
                byte_offset: offset,
            });
            dst
        };
        self.emit(IrInst::Call {
            dst: None,
            func,
            args: vec![arg],
            site_id: None,
        });
    }

    fn finish(self) -> IrFunction {
        self.func
    }
}

impl Checker {
    /// Wraps `StateDef::on_exit` across all machines when state-local fields contain child
    /// `machine` values with exit hooks. Must run after `collect_items` and before `lower_functions`.
    pub(super) fn synthesize_exit_hooks(&mut self) {
        let mut wrapped = vec![false; self.program.machines.len()];
        for mid in 0..self.program.machines.len() as u32 {
            self.ensure_machine_states_wrapped(mid, &mut wrapped);
        }
    }

    /// Ensures a reusable `__aun_exit_*` helper exists for any value of `ty` that recursively
    /// contains a `machine` with exit hooks (via `machine`, `struct`, or fixed arrays).
    pub(super) fn ensure_type_exit_fn(&mut self, ty: &IrType) -> Option<u32> {
        let mut wrapped = vec![true; self.program.machines.len()];
        self.ensure_type_exit_fn_with_wrapped(ty, &mut wrapped)
    }

    fn type_has_on_exit(&self, ty: &IrType) -> bool {
        let mut visiting = HashSet::new();
        self.type_has_on_exit_rec(ty, &mut visiting)
    }

    fn type_has_on_exit_rec(&self, ty: &IrType, visiting: &mut HashSet<IrType>) -> bool {
        if !visiting.insert(ty.clone()) {
            return false;
        }
        let has = match ty {
            IrType::Machine(mid) => {
                let mdef = &self.program.machines[*mid as usize];
                mdef.states.iter().any(|s| {
                    s.on_exit.is_some()
                        || s.fields
                            .iter()
                            .any(|(_, fty, _)| self.type_has_on_exit_rec(fty, visiting))
                }) || mdef
                    .shared_fields
                    .iter()
                    .any(|(_, fty, _)| self.type_has_on_exit_rec(fty, visiting))
            }
            IrType::Struct(sid) => {
                let sname = &self.program.structs[*sid as usize].name;
                let custom = format!("{sname}::on_exit");
                if self.fn_sigs.contains_key(&custom) {
                    true
                } else {
                    self.program.structs[*sid as usize]
                        .fields
                        .iter()
                        .any(|(_, fty, _)| self.type_has_on_exit_rec(fty, visiting))
                }
            }
            IrType::Array { elem, len } => *len > 0 && self.type_has_on_exit_rec(elem, visiting),
            _ => false,
        };
        visiting.remove(ty);
        has
    }

    fn ensure_machine_states_wrapped(&mut self, mid: u32, wrapped: &mut [bool]) {
        if wrapped[mid as usize] {
            return;
        }
        wrapped[mid as usize] = true;

        let payload_offset = self.program.machines[mid as usize].payload_offset;
        type StateExitInput = (
            u8,
            Vec<(IrType, u16)>,
            Option<u32>,
            Option<(String, String)>,
        );
        let state_inputs: Vec<StateExitInput> = {
            let mdef = &self.program.machines[mid as usize];
            mdef.states
                .iter()
                .map(|st| {
                    let fields = st
                        .fields
                        .iter()
                        .map(|(_, fty, rel_off)| (fty.clone(), *rel_off))
                        .collect();
                    let bnd_overlay = mdef.enclosing_boundary(st.id).and_then(|bsid| {
                        mdef.states[bsid as usize]
                            .overlay_slot
                            .clone()
                            .map(|sl| (sl, mdef.states[bsid as usize].name.clone()))
                    });
                    (st.id, fields, st.on_exit, bnd_overlay)
                })
                .collect()
        };

        let elem_ty = IrType::Machine(mid);
        let self_ptr_ty = IrType::Ref {
            mutable: true,
            inner: Box::new(elem_ty.clone()),
        };
        for (sid, fields, orig_on_exit, bnd_overlay) in state_inputs {
            let mut child_calls: Vec<(u32, u16)> = Vec::new();
            for (fty, rel_off) in fields {
                if let Some(child_fid) = self.ensure_type_exit_fn_with_wrapped(&fty, wrapped) {
                    child_calls.push((child_fid, payload_offset + rel_off));
                }
            }
            if child_calls.is_empty() {
                continue;
            }

            let fid = self.program.functions.len() as u32;
            let mut b = ExitFnBuilder::new(
                fid,
                format!("__aun_exit_state_{mid}_{sid}"),
                elem_ty.clone(),
                Some((mid, sid)),
                bnd_overlay,
            );
            if let Some(orig) = orig_on_exit {
                let orig_fn = &self.program.functions[orig as usize];
                b.func.requires_di = orig_fn.requires_di;
                b.func.requires_banks = orig_fn.requires_banks.clone();
            }
            for (child_fid, abs_off) in child_calls {
                b.call_field_at(&self_ptr_ty, abs_off, child_fid);
            }
            if let Some(orig) = orig_on_exit {
                b.call_field_at(&self_ptr_ty, 0, orig);
            }
            b.set_term(Terminator::Return(None));
            self.program.functions.push(b.finish());
            self.program.machines[mid as usize].states[sid as usize].on_exit = Some(fid);
        }
    }

    fn ensure_type_exit_fn_with_wrapped(
        &mut self,
        ty: &IrType,
        wrapped: &mut [bool],
    ) -> Option<u32> {
        if let Some(&cached) = self.type_exit_fns.get(ty) {
            return cached;
        }
        if !self.type_has_on_exit(ty) {
            self.type_exit_fns.insert(ty.clone(), None);
            return None;
        }

        let res = match ty {
            IrType::Machine(mid) => self.build_machine_exit_fn(*mid, wrapped),
            IrType::Struct(sid) => self.build_struct_exit_fn(*sid, wrapped),
            IrType::Array { elem, len } => self.build_array_exit_fn(ty, elem, *len, wrapped),
            _ => None,
        };
        self.type_exit_fns.insert(ty.clone(), res);
        res
    }

    fn build_machine_exit_fn(&mut self, mid: u32, wrapped: &mut [bool]) -> Option<u32> {
        self.ensure_machine_states_wrapped(mid, wrapped);

        type LeafHookChain = (u8, Vec<u32>);
        type FieldOffset = (IrType, u16);
        let (chains, shared_fields): (Vec<LeafHookChain>, Vec<FieldOffset>) = {
            let mdef = &self.program.machines[mid as usize];
            let chains = mdef
                .states
                .iter()
                .filter(|st| st.is_leaf)
                .filter_map(|leaf| {
                    let hooks: Vec<u32> = mdef
                        .ancestors(leaf.id)
                        .into_iter()
                        .rev()
                        .filter_map(|id| mdef.states[id as usize].on_exit)
                        .collect();
                    (!hooks.is_empty()).then_some((leaf.id, hooks))
                })
                .collect();
            let shared = mdef
                .shared_fields
                .iter()
                .map(|(_, fty, off)| (fty.clone(), *off))
                .collect();
            (chains, shared)
        };

        let mut shared_exits: Vec<(u32, u16)> = Vec::new();
        for (fty, off) in shared_fields {
            if let Some(fid) = self.ensure_type_exit_fn_with_wrapped(&fty, wrapped) {
                shared_exits.push((fid, off));
            }
        }
        if chains.is_empty() && shared_exits.is_empty() {
            return None;
        }

        let elem_ty = IrType::Machine(mid);
        let self_ptr_ty = IrType::Ref {
            mutable: true,
            inner: Box::new(elem_ty.clone()),
        };
        let fid = self.program.functions.len() as u32;
        let mut b = ExitFnBuilder::new(
            fid,
            format!("__aun_exit_machine_{mid}"),
            elem_ty,
            None,
            None,
        );

        if !chains.is_empty() {
            let u8_ty = IrType::Int(IntType::U8);
            let self_val = b.load_self(&self_ptr_ty);
            let tag = b.fresh_val();
            b.emit(IrInst::StateTag {
                dst: tag,
                machine_addr: self_val,
                machine_id: mid,
            });
            let tag_slot = b.alloc_local("__exit_tag", u8_ty.clone(), false);
            b.emit(IrInst::StoreLocal {
                slot: tag_slot,
                val: tag,
                ty: u8_ty.clone(),
            });

            let done = b.new_block();
            for (leaf, hooks) in chains {
                let current = b.fresh_val();
                b.emit(IrInst::LoadLocal {
                    dst: current,
                    slot: tag_slot,
                    ty: u8_ty.clone(),
                });
                let want = b.fresh_val();
                b.emit(IrInst::ConstInt {
                    dst: want,
                    ty: u8_ty.clone(),
                    val: i64::from(leaf),
                });
                let matches = b.fresh_val();
                b.emit(IrInst::BinOp {
                    dst: matches,
                    op: IrBinOp::Eq,
                    mode: ArithMode::Wrapping,
                    ty: u8_ty.clone(),
                    lhs: current,
                    rhs: want,
                    site_id: 0,
                });
                let run = b.new_block();
                let next = b.new_block();
                b.set_term(Terminator::Branch {
                    cond: matches,
                    then_bb: run,
                    else_bb: next,
                });
                b.cur_bb = run;
                for hook in hooks {
                    b.call_field_at(&self_ptr_ty, 0, hook);
                }
                b.set_term(Terminator::Goto(done));
                b.cur_bb = next;
            }
            b.set_term(Terminator::Goto(done));
            b.cur_bb = done;
        }

        for (sfid, soff) in shared_exits {
            b.call_field_at(&self_ptr_ty, soff, sfid);
        }
        b.set_term(Terminator::Return(None));
        self.program.functions.push(b.finish());
        Some(fid)
    }

    fn build_struct_exit_fn(&mut self, sid: u32, wrapped: &mut [bool]) -> Option<u32> {
        let sname = self.program.structs[sid as usize].name.clone();
        let custom = format!("{sname}::on_exit");
        if let Some(sig) = self.fn_sigs.get(&custom).cloned() {
            let expected_self = IrType::Ref {
                mutable: true,
                inner: Box::new(IrType::Struct(sid)),
            };
            if sig.params.len() == 1 && sig.params[0] == expected_self && sig.ret_ty == IrType::Unit
            {
                return Some(sig.id);
            }
        }
        let fields: Vec<(IrType, u16)> = self.program.structs[sid as usize]
            .fields
            .iter()
            .map(|(_, fty, off)| (fty.clone(), *off))
            .collect();
        let mut field_exits: Vec<(u32, u16)> = Vec::new();
        for (fty, off) in fields {
            if let Some(ffid) = self.ensure_type_exit_fn_with_wrapped(&fty, wrapped) {
                field_exits.push((ffid, off));
            }
        }
        if field_exits.is_empty() {
            return None;
        }

        let elem_ty = IrType::Struct(sid);
        let self_ptr_ty = IrType::Ref {
            mutable: true,
            inner: Box::new(elem_ty.clone()),
        };
        let fid = self.program.functions.len() as u32;
        let mut b =
            ExitFnBuilder::new(fid, format!("__aun_exit_struct_{sid}"), elem_ty, None, None);
        for (ffid, off) in field_exits {
            b.call_field_at(&self_ptr_ty, off, ffid);
        }
        b.set_term(Terminator::Return(None));
        self.program.functions.push(b.finish());
        Some(fid)
    }

    fn build_array_exit_fn(
        &mut self,
        arr_ty: &IrType,
        elem: &IrType,
        len: u32,
        wrapped: &mut [bool],
    ) -> Option<u32> {
        if len == 0 {
            return None;
        }
        let elem_fid = self.ensure_type_exit_fn_with_wrapped(elem, wrapped)?;
        let elem_size = self.program.type_size(elem);
        let self_ptr_ty = IrType::Ref {
            mutable: true,
            inner: Box::new(arr_ty.clone()),
        };
        let fid = self.program.functions.len() as u32;
        let mut b = ExitFnBuilder::new(
            fid,
            format!("__aun_exit_array_{fid}"),
            arr_ty.clone(),
            None,
            None,
        );

        if len == 1 {
            b.call_field_at(&self_ptr_ty, 0, elem_fid);
            b.set_term(Terminator::Return(None));
        } else {
            let u16_ty = IrType::Int(IntType::U16);
            let idx_slot = b.alloc_local("__exit_idx", u16_ty.clone(), true);
            let zero = b.fresh_val();
            b.emit(IrInst::ConstInt {
                dst: zero,
                ty: u16_ty.clone(),
                val: 0,
            });
            b.emit(IrInst::StoreLocal {
                slot: idx_slot,
                val: zero,
                ty: u16_ty.clone(),
            });

            let hdr = b.new_block();
            let body = b.new_block();
            let exit_bb = b.new_block();
            b.func.loop_bounds.insert(hdr, len);
            b.set_term(Terminator::Goto(hdr));

            b.cur_bb = hdr;
            let cur_idx = b.fresh_val();
            b.emit(IrInst::LoadLocal {
                dst: cur_idx,
                slot: idx_slot,
                ty: u16_ty.clone(),
            });
            let bound = b.fresh_val();
            b.emit(IrInst::ConstInt {
                dst: bound,
                ty: u16_ty.clone(),
                val: i64::from(len),
            });
            let cond = b.fresh_val();
            b.emit(IrInst::BinOp {
                dst: cond,
                op: IrBinOp::Lt,
                mode: ArithMode::Wrapping,
                ty: u16_ty.clone(),
                lhs: cur_idx,
                rhs: bound,
                site_id: 0,
            });
            b.set_term(Terminator::Branch {
                cond,
                then_bb: body,
                else_bb: exit_bb,
            });

            b.cur_bb = body;
            let idx_val = b.fresh_val();
            b.emit(IrInst::LoadLocal {
                dst: idx_val,
                slot: idx_slot,
                ty: u16_ty.clone(),
            });
            let base = b.load_self(&self_ptr_ty);
            let elem_ptr = b.fresh_val();
            b.emit(IrInst::IndexAddr {
                dst: elem_ptr,
                base,
                index: idx_val,
                elem_size,
                len,
                site_id: 0,
            });
            b.emit(IrInst::Call {
                dst: None,
                func: elem_fid,
                args: vec![elem_ptr],
                site_id: None,
            });
            let idx_prev = b.fresh_val();
            b.emit(IrInst::LoadLocal {
                dst: idx_prev,
                slot: idx_slot,
                ty: u16_ty.clone(),
            });
            let one = b.fresh_val();
            b.emit(IrInst::ConstInt {
                dst: one,
                ty: u16_ty.clone(),
                val: 1,
            });
            let next_idx = b.fresh_val();
            b.emit(IrInst::BinOp {
                dst: next_idx,
                op: IrBinOp::Add,
                mode: ArithMode::Wrapping,
                ty: u16_ty.clone(),
                lhs: idx_prev,
                rhs: one,
                site_id: 0,
            });
            b.emit(IrInst::StoreLocal {
                slot: idx_slot,
                val: next_idx,
                ty: u16_ty,
            });
            b.set_term(Terminator::Goto(hdr));

            b.cur_bb = exit_bb;
            b.set_term(Terminator::Return(None));
        }

        self.program.functions.push(b.finish());
        Some(fid)
    }
}
