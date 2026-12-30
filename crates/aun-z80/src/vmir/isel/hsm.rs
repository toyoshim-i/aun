//! HSM (`StateDispatch`, `StateTransition`) MIR -> VMIR instruction selection.
//!
//! Lowers Z80 state-machine method dispatch (both vtable and `#[dispatch(patchable)]` SMC,
//! including `self_dropped` register-arg specialization) and resident/boundary transitions
//! (transition bitmask checks, hierarchical `on_exit`/`on_enter` LCA chains, payload writes,
//! SMC patching, `#[zero_on_enter]` state buffers with non-zero field defaults, and overlay
//! staging/trampoline calls) directly into virtual-register [`VmirFunction`].

use super::*;
use crate::codegen::TrampolineKey;
use crate::codegen::runtime::{
    has_zero_state_buffers, smc_bind_label, smc_methods, smc_table_label, smc_uses_table_binder,
};

const R_A: PhysLoc = PhysLoc::Reg8(PhysReg8::A);
const R_E: PhysLoc = PhysLoc::Reg8(PhysReg8::E);
const R_BC: PhysLoc = PhysLoc::Reg16(PhysReg16::BC);
const R_DE: PhysLoc = PhysLoc::Reg16(PhysReg16::DE);
const R_HL: PhysLoc = PhysLoc::Reg16(PhysReg16::HL);

fn stage_sym(off: u16) -> Option<SymExpr> {
    if off == 0 {
        Some(SymExpr::Sym("__aun_vmir_stage".to_string()))
    } else {
        Some(SymExpr::SymOffset(
            "__aun_vmir_stage".to_string(),
            i16::try_from(off).ok()?,
        ))
    }
}

fn resolve_resident_state_method_target(
    program: &IrProgram,
    mdef: &MachineDef,
    st: &StateDef,
    method: &str,
) -> String {
    if let Some(&fid) = st.methods.get(method)
        && let Some(func) = program.functions.get(fid as usize)
    {
        return z80_sym(&func.name);
    }
    if let Some(&eid) = program
        .naked_state_methods
        .get(&(mdef.id, method.to_string()))
        .and_then(|mp| mp.get(&st.id))
        && let Some(ef) = program.externs.get(eid as usize)
    {
        return program
            .naked_bodies
            .get(&eid)
            .and_then(|b| b.export_name.clone())
            .unwrap_or_else(|| z80_sym(&ef.name));
    }
    "__aun_noop_ret".to_string()
}

fn named_callee_clobber(program: &IrProgram, fn_clobbers: &[RegMask], name: &str) -> RegMask {
    if let Some(pos) = program.functions.iter().position(|f| f.name == name) {
        return fn_clobbers
            .get(pos)
            .copied()
            .unwrap_or(RegMask::MAIN_CALLER_SAVED.union(RegMask::SHADOW_ALL));
    }
    if let Some(ef) = program.externs.iter().find(|e| e.name == name) {
        return crate::regalloc::extern_clobber_mask(ef);
    }
    RegMask::MAIN_CALLER_SAVED.union(RegMask::SHADOW_ALL)
}

impl<'a> IselCtx<'a> {
    fn hsm_const8(&mut self, cls: RegClass, val: u8, insts: &mut Vec<VmirInst>) -> VReg {
        let dst = self.vmir.new_vreg(cls);
        insts.push(VmirInst::Const8 { dst, val });
        dst
    }

    fn hsm_const16(&mut self, cls: RegClass, val: u16, insts: &mut Vec<VmirInst>) -> VReg {
        let dst = self.vmir.new_vreg(cls);
        insts.push(VmirInst::Const16 {
            dst,
            val: SymExpr::Addr(val),
        });
        dst
    }

    fn materialize_vreg_width(
        &mut self,
        vid: ValueId,
        expected: VRegWidth,
        insts: &mut Vec<VmirInst>,
    ) -> Option<VReg> {
        let v = self.materialize_vreg(vid, insts)?;
        (self.vmir.vregs[v.0 as usize].width == expected).then_some(v)
    }

    fn fn_clobber(&self, fid: u32) -> RegMask {
        self.fn_clobbers
            .get(fid as usize)
            .copied()
            .unwrap_or(RegMask::MAIN_CALLER_SAVED.union(RegMask::SHADOW_ALL))
    }

    fn boundary_transition_clobbers(
        &mut self,
        mdef: &MachineDef,
        from_state: Option<u8>,
        to_state: u8,
    ) -> RegMask {
        let mut mask = RegMask::MAIN_CALLER_SAVED;
        if let Some(from) = from_state {
            let lca = mdef.lca(from, to_state);
            for anc in mdef.ancestors(from) {
                let below_lca = lca.is_none_or(|l| anc != l && mdef.is_ancestor(l, anc));
                if below_lca
                    && let Some(exit_fn) = mdef.states.get(anc as usize).and_then(|s| s.on_exit)
                {
                    mask = mask.union(self.fn_clobber(exit_fn));
                }
            }
            for anc in mdef.ancestors(to_state) {
                let below_lca = lca.is_none_or(|l| anc != l && mdef.is_ancestor(l, anc));
                if below_lca
                    && let Some(enter_fn) = mdef.states.get(anc as usize).and_then(|s| s.on_enter)
                {
                    mask = mask.union(self.fn_clobber(enter_fn));
                }
            }
        } else {
            for st in &mdef.states {
                if let Some(exit_fn) = st.on_exit {
                    mask = mask.union(self.fn_clobber(exit_fn));
                }
            }
            for anc in mdef.ancestors(to_state) {
                if let Some(enter_fn) = mdef.states.get(anc as usize).and_then(|s| s.on_enter) {
                    mask = mask.union(self.fn_clobber(enter_fn));
                }
            }
        }
        let program = self.program;
        let fn_clobbers = self.fn_clobbers;
        let swap_mask = *self.swap_callee_clobbers_cache.get_or_insert_with(|| {
            let mut sm = RegMask::NONE;
            if let Some(target) = &program.target {
                if let Some(swap_name) = target.on_swap_fn.as_deref() {
                    sm = sm.union(named_callee_clobber(program, fn_clobbers, swap_name));
                } else {
                    for slot in &target.overlay_slots {
                        if let Some(load_name) = slot.load_fn.as_deref() {
                            sm = sm.union(named_callee_clobber(program, fn_clobbers, load_name));
                        }
                    }
                }
            }
            sm
        });
        mask.union(swap_mask)
    }

    fn addr_plus_const_binding(
        &mut self,
        addr: ValueId,
        off: u16,
        insts: &mut Vec<VmirInst>,
    ) -> Option<ValBinding> {
        if off == 0 {
            return self.vals.get(&addr).cloned();
        }
        if let Ok(delta) = i16::try_from(off) {
            match self.vals.get(&addr)?.clone() {
                ValBinding::GlobalAddr(gid, c) => {
                    if let Some(sum) = c.checked_add(delta) {
                        return Some(ValBinding::GlobalAddr(gid, sum));
                    }
                }
                ValBinding::FrameAddr(sid, c) => {
                    if let Some(sum) = c.checked_add(delta) {
                        return Some(ValBinding::FrameAddr(sid, sum));
                    }
                }
                ValBinding::Const16(abs) => {
                    return Some(ValBinding::Const16(abs.wrapping_add(off)));
                }
                ValBinding::IndexedPtr(ib, cur) => {
                    if let Ok(d8) = i8::try_from(off)
                        && let Some(sum) = cur.checked_add(d8)
                        && sum >= 0
                    {
                        return Some(ValBinding::IndexedPtr(ib, sum));
                    }
                    if let Ok(cur_u16) = u16::try_from(cur)
                        && let Some(total) = cur_u16.checked_add(off)
                    {
                        return Some(ValBinding::VReg(self.emit_ptr_add_const(ib, total, insts)));
                    }
                }
                _ => {}
            }
        }
        let base = self.materialize_vreg_width(addr, VRegWidth::W16, insts)?;
        if self.can_use_index && off <= 127 {
            Some(ValBinding::IndexedPtr(base, off as i8))
        } else {
            Some(ValBinding::VReg(self.emit_ptr_add_const(base, off, insts)))
        }
    }

    fn indexed_const_store_target(&self, binding: &ValBinding) -> Option<(VReg, i8)> {
        match *binding {
            ValBinding::IndexedPtr(base, disp) if disp <= 126 => Some((base, disp)),
            ValBinding::VReg(base)
                if matches!(
                    self.vmir.vregs[base.0 as usize].class,
                    RegClass::Index16 | RegClass::Fixed16(PhysReg16::IX | PhysReg16::IY)
                ) =>
            {
                Some((base, 0))
            }
            _ => None,
        }
    }

    fn materialize_addr_plus_const_hsm(
        &mut self,
        addr: ValueId,
        off: u16,
        insts: &mut Vec<VmirInst>,
    ) -> Option<VReg> {
        if off == 0 {
            return self.materialize_vreg_width(addr, VRegWidth::W16, insts);
        }
        match self.addr_plus_const_binding(addr, off, insts)? {
            ValBinding::VReg(v) => Some(v),
            ValBinding::Const16(w) => Some(self.hsm_const16(RegClass::Any16, w, insts)),
            ValBinding::GlobalAddr(gid, o) => {
                let dst = self.vmir.new_vreg(RegClass::Any16);
                let val = self.global_sym(gid, o);
                insts.push(VmirInst::Const16 { dst, val });
                Some(dst)
            }
            ValBinding::FrameAddr(slot, offset) => {
                let dst = self.vmir.new_vreg(RegClass::Any16);
                insts.push(VmirInst::FrameAddr { dst, slot, offset });
                Some(dst)
            }
            ValBinding::IndexedPtr(ib, d) => {
                let uoff = u16::try_from(d).ok()?;
                Some(self.emit_ptr_add_const(ib, uoff, insts))
            }
            _ => None,
        }
    }

    fn emit_load_state_tag(
        &mut self,
        machine_addr: ValueId,
        tag_off: u16,
        insts: &mut Vec<VmirInst>,
    ) -> Option<VReg> {
        let addr_binding = self.addr_plus_const_binding(machine_addr, tag_off, insts)?;
        self.emit_load_from_binding(addr_binding, VRegWidth::W8, false, insts)
    }

    fn emit_hook_call(
        &mut self,
        machine_addr: ValueId,
        hook_fid: u32,
        insts: &mut Vec<VmirInst>,
    ) -> Option<()> {
        let callee = self.program.functions.get(hook_fid as usize)?;
        let ma_v = self.materialize_vreg_width(machine_addr, VRegWidth::W16, insts)?;
        let clobbers = self
            .fn_clobber(hook_fid)
            .union(RegMask::A)
            .union(RegMask::HL);
        insts.push(VmirInst::Call {
            target: z80_sym(&callee.name),
            args: vec![(ma_v, R_HL)],
            rets: Vec::new(),
            clobbers,
            caller_save: RegMask::NONE,
        });
        Some(())
    }

    fn emit_vmir_zero_state_buffers(
        &mut self,
        machine_id: u32,
        enter_states: &[u8],
        insts: &mut Vec<VmirInst>,
    ) -> Option<()> {
        let program = self.program;
        for (gid, g) in program.globals.iter().enumerate() {
            if !g.zero_on_enter || g.in_rom || g.is_extern {
                continue;
            }
            let Some((mid, sid)) = g.owner_state else {
                continue;
            };
            if mid != machine_id || !enter_states.contains(&sid) {
                continue;
            }
            let sz = program.type_size(&g.ty);
            if sz == 0 {
                continue;
            }
            let gid_u32 = gid as u32;
            let sym0 = self.global_sym(gid_u32, 0);
            match sz {
                1 => {
                    let z = self.hsm_const8(RegClass::Acc8, 0, insts);
                    insts.push(VmirInst::StoreMem8 { addr: sym0, src: z });
                }
                2 => {
                    let z = self.hsm_const16(RegClass::Any16, 0, insts);
                    insts.push(VmirInst::StoreMem16 { addr: sym0, src: z });
                }
                n if self.use_memzero_helper && n >= 5 => {
                    let addr_v = self.vmir.new_vreg(RegClass::Any16);
                    insts.push(VmirInst::Const16 {
                        dst: addr_v,
                        val: sym0,
                    });
                    if n <= 256 {
                        let cnt = ((n - 1) & 0xFF) as u8;
                        let cnt_v = self.hsm_const8(RegClass::Any8, cnt, insts);
                        insts.push(VmirInst::Call {
                            target: "__aun_memzero8".to_string(),
                            args: vec![(addr_v, R_HL), (cnt_v, R_A)],
                            rets: Vec::new(),
                            clobbers: RegMask::MAIN_CALLER_SAVED,
                            caller_save: RegMask::NONE,
                        });
                    } else {
                        let cnt_v = self.hsm_const16(RegClass::Any16, n - 1, insts);
                        insts.push(VmirInst::Call {
                            target: "__aun_memzero".to_string(),
                            args: vec![(addr_v, R_HL), (cnt_v, R_BC)],
                            rets: Vec::new(),
                            clobbers: RegMask::MAIN_CALLER_SAVED,
                            caller_save: RegMask::NONE,
                        });
                    }
                }
                n => {
                    let z = self.hsm_const8(RegClass::Acc8, 0, insts);
                    insts.push(VmirInst::StoreMem8 {
                        addr: sym0.clone(),
                        src: z,
                    });
                    let addr0 = self.vmir.new_vreg(RegClass::Any16);
                    insts.push(VmirInst::Const16 {
                        dst: addr0,
                        val: sym0,
                    });
                    let addr1 = self.vmir.new_vreg(RegClass::Any16);
                    insts.push(VmirInst::Const16 {
                        dst: addr1,
                        val: self.global_sym(gid_u32, 1),
                    });
                    self.emit_ldir(addr0, addr1, n - 1, insts);
                }
            }
            // Apply any non-zero declared struct field defaults after zero-filling (#131).
            if g.init.len() == sz as usize && g.init.iter().any(|&b| b != 0) {
                let mut i = 0usize;
                while i < g.init.len() {
                    if g.init[i] == 0 {
                        i += 1;
                        continue;
                    }
                    let off = i16::try_from(i).ok()?;
                    if i + 1 < g.init.len() && g.init[i + 1] != 0 {
                        let w = u16::from_le_bytes([g.init[i], g.init[i + 1]]);
                        let v = self.hsm_const16(RegClass::Any16, w, insts);
                        insts.push(VmirInst::StoreMem16 {
                            addr: self.global_sym(gid_u32, off),
                            src: v,
                        });
                        i += 2;
                    } else {
                        let v = self.hsm_const8(RegClass::Acc8, g.init[i], insts);
                        insts.push(VmirInst::StoreMem8 {
                            addr: self.global_sym(gid_u32, off),
                            src: v,
                        });
                        i += 1;
                    }
                }
            }
        }
        Some(())
    }

    pub(super) fn lower_state_dispatch(
        &mut self,
        dst: Option<ValueId>,
        machine_addr: ValueId,
        machine_id: u32,
        method: &str,
        args: &[ValueId],
        insts: &mut Vec<VmirInst>,
    ) -> Option<()> {
        let program = self.program;
        let mdef = program.machines.get(machine_id as usize)?;
        let self_dropped = self
            .smc_self_dropped
            .contains(&(machine_id, method.to_string()));
        let impl_fids: Vec<u32> = mdef
            .states
            .iter()
            .filter_map(|st| st.methods.get(method).copied())
            .collect();
        let reg_p1 = self_dropped
            && args.len() >= 2
            && !impl_fids.is_empty()
            && impl_fids.iter().all(|&fid| {
                self.all_fns
                    .get(fid as usize)
                    .is_some_and(|fa| fa.uses_reg_param1)
            });
        let ram_start = if self_dropped {
            if reg_p1 { 2 } else { 1 }
        } else {
            0
        };

        // Store RAM-passed arguments once into the canonical shared Uchiguri parameter slot
        // (`uchiguri` binds all implementing state handlers for `(machine, method)` to identical
        // slot addresses for each RAM-passed parameter).
        for (idx, &arg_val) in args.iter().enumerate().skip(ram_start) {
            let slot_idx = if self_dropped { idx } else { idx + 1 };
            let Some((cid, sid, fty)) = impl_fids.iter().find_map(|&fid| {
                let callee = program.functions.get(fid as usize)?;
                let param_slot = callee.locals.get(slot_idx)?;
                Some((callee.id, param_slot.id, &param_slot.ty))
            }) else {
                continue;
            };
            let psz = program.type_size(fty);
            if psz == 0 {
                continue;
            }
            let sym = format!("__aun_vmir_p{cid}_{sid}");
            match psz {
                1 => {
                    let a = self.materialize_acc8(arg_val, insts)?;
                    insts.push(VmirInst::StoreMem8 {
                        addr: SymExpr::Sym(sym),
                        src: a,
                    });
                }
                2 => {
                    let v = self.materialize_vreg_width(arg_val, VRegWidth::W16, insts)?;
                    insts.push(VmirInst::StoreMem16 {
                        addr: SymExpr::Sym(sym),
                        src: v,
                    });
                }
                4 if is_scalar_32(program, fty) => {
                    let (lo, hi) = self.materialize_pair32(arg_val, insts)?;
                    insts.push(VmirInst::StoreMem16 {
                        addr: SymExpr::Sym(sym.clone()),
                        src: lo,
                    });
                    insts.push(VmirInst::StoreMem16 {
                        addr: SymExpr::SymOffset(sym, 2),
                        src: hi,
                    });
                }
                _ => return None,
            }
        }

        // Register-passed arguments.
        let mut v_args = Vec::with_capacity(2);
        if self_dropped {
            let first_callee = impl_fids
                .first()
                .and_then(|&fid| program.functions.get(fid as usize));
            if let Some(&a0) = args.first()
                && let Some(p0_local) = first_callee.and_then(|c| c.locals.first())
            {
                match program.type_size(&p0_local.ty) {
                    0 => {}
                    1 => {
                        let v = self.materialize_vreg_width(a0, VRegWidth::W8, insts)?;
                        v_args.push((v, R_A));
                    }
                    2 => {
                        let v = self.materialize_vreg_width(a0, VRegWidth::W16, insts)?;
                        v_args.push((v, R_HL));
                    }
                    4 if is_scalar_32(program, &p0_local.ty) && !reg_p1 => {
                        let (lo, hi) = self.materialize_pair32(a0, insts)?;
                        v_args.push((lo, R_DE));
                        v_args.push((hi, R_HL));
                    }
                    _ => return None,
                }
            }
            if reg_p1
                && let Some(&a1) = args.get(1)
                && let Some(p1_local) = first_callee.and_then(|c| c.locals.get(1))
            {
                match program.type_size(&p1_local.ty) {
                    0 => {}
                    1 => {
                        let v = self.materialize_vreg_width(a1, VRegWidth::W8, insts)?;
                        v_args.push((v, R_E));
                    }
                    2 => {
                        let v = self.materialize_vreg_width(a1, VRegWidth::W16, insts)?;
                        v_args.push((v, R_DE));
                    }
                    _ => return None,
                }
            }
        } else {
            let ma_v = self.materialize_vreg_width(machine_addr, VRegWidth::W16, insts)?;
            v_args.push((ma_v, R_HL));
        }

        // Return value binding.
        let mut v_rets = Vec::new();
        let mut dst_bind: Option<(ValueId, VRegWidth, VReg)> = None;
        let mut dst_bind32: Option<(ValueId, VReg, VReg)> = None;
        if let Some(d) = dst {
            let ret_ty = impl_fids
                .first()
                .and_then(|&fid| program.functions.get(fid as usize))
                .map(|f| &f.ret_ty);
            let ret_sz = ret_ty.map_or(2, |t| program.type_size(t));
            match ret_sz {
                1 => {
                    let rv = self.vmir.new_vreg(RegClass::Any8);
                    v_rets.push((rv, R_A));
                    dst_bind = Some((d, VRegWidth::W8, rv));
                }
                2 => {
                    let rv = self.vmir.new_vreg(RegClass::Any16);
                    v_rets.push((rv, R_HL));
                    dst_bind = Some((d, VRegWidth::W16, rv));
                }
                4 if ret_ty.is_none_or(|t| is_scalar_32(program, t)) => {
                    let r_lo = self.vmir.new_vreg(RegClass::Any16);
                    let r_hi = self.vmir.new_vreg(RegClass::Any16);
                    v_rets.push((r_lo, R_DE));
                    v_rets.push((r_hi, R_HL));
                    dst_bind32 = Some((d, r_lo, r_hi));
                }
                _ => return None,
            }
        }

        let mut clobbers = RegMask::MAIN_CALLER_SAVED;
        for &fid in &impl_fids {
            clobbers = clobbers.union(self.fn_clobber(fid));
        }
        if let Some(naked_map) = program
            .naked_state_methods
            .get(&(machine_id, method.to_string()))
        {
            for &eid in naked_map.values() {
                if let Some(ef) = program.externs.get(eid as usize) {
                    clobbers = clobbers.union(crate::regalloc::extern_clobber_mask(ef));
                }
            }
        }

        insts.push(VmirInst::Call {
            target: format!("{}_disp_{}", mdef.name, method),
            args: v_args,
            rets: v_rets,
            clobbers,
            caller_save: RegMask::NONE,
        });

        if let Some((d, rw, rv)) = dst_bind {
            self.val_width.insert(d, rw);
            self.vals.insert(d, ValBinding::VReg(rv));
        }
        if let Some((d, r_lo, r_hi)) = dst_bind32 {
            self.vals.insert(d, ValBinding::Pair32(r_lo, r_hi));
        }
        Some(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn lower_state_transition(
        &mut self,
        machine_addr: ValueId,
        machine_id: u32,
        from_state: Option<u8>,
        to_state: u8,
        field_vals: &[(u16, ValueId, IrType)],
        site_id: u16,
        insts: &mut Vec<VmirInst>,
    ) -> Option<()> {
        let program = self.program;
        let mdef = program.machines.get(machine_id as usize)?;
        mdef.states.get(to_state as usize)?;
        if let Some(from) = from_state {
            mdef.states.get(from as usize)?;
        }

        let has_boundaries = self
            .machine_has_boundaries
            .get(machine_id as usize)
            .copied()
            .unwrap_or(false);

        // Path A: Boundary machine — stage payload into `__aun_vmir_stage` and call trampoline.
        if has_boundaries {
            let mut copy_start = u16::MAX;
            let mut copy_end = 0u16;
            for &(rel_off, vid, ref fty) in field_vals {
                let fsz = program.type_size(fty);
                if fsz == 0 {
                    continue;
                }
                copy_start = copy_start.min(rel_off);
                copy_end = copy_end.max(rel_off.saturating_add(fsz));
                if !fty.is_scalar() {
                    let dst = self.vmir.new_vreg(RegClass::Any16);
                    insts.push(VmirInst::Const16 {
                        dst,
                        val: stage_sym(rel_off)?,
                    });
                    let src = self.materialize_vreg_width(vid, VRegWidth::W16, insts)?;
                    self.emit_copy_bytes(src, dst, fsz, insts);
                    continue;
                }
                match fsz {
                    1 => {
                        let src = self.materialize_acc8(vid, insts)?;
                        insts.push(VmirInst::StoreMem8 {
                            addr: stage_sym(rel_off)?,
                            src,
                        });
                    }
                    2 => {
                        let src = self.materialize_vreg_width(vid, VRegWidth::W16, insts)?;
                        insts.push(VmirInst::StoreMem16 {
                            addr: stage_sym(rel_off)?,
                            src,
                        });
                    }
                    4 => {
                        let (lo, hi) = self.materialize_pair32(vid, insts)?;
                        insts.push(VmirInst::StoreMem16 {
                            addr: stage_sym(rel_off)?,
                            src: lo,
                        });
                        insts.push(VmirInst::StoreMem16 {
                            addr: stage_sym(rel_off.checked_add(2)?)?,
                            src: hi,
                        });
                    }
                    _ => return None,
                }
            }
            if copy_end <= copy_start {
                copy_start = 0;
                copy_end = 0;
            }
            let key = TrampolineKey {
                machine_id,
                from_state,
                to_state,
                copy_start,
                copy_end,
            };
            let ma_v = self.materialize_vreg_width(machine_addr, VRegWidth::W16, insts)?;
            let mut args = vec![(ma_v, R_HL)];
            if from_state.is_none() && self.check_transitions {
                let site_v = self.hsm_const16(RegClass::Any16, site_id, insts);
                args.push((site_v, R_DE));
            }
            let clobbers = self.boundary_transition_clobbers(mdef, from_state, to_state);
            insts.push(VmirInst::Call {
                target: key.label(),
                args,
                rets: Vec::new(),
                clobbers,
                caller_save: RegMask::NONE,
            });
            return Some(());
        }

        // Path B: Resident machine.
        // 1. Dynamic transition verification when `from_state` is unknown (omitted in Release).
        if from_state.is_none() && self.check_transitions {
            if to_state >= 16 {
                return None;
            }
            let tag = self.emit_load_state_tag(machine_addr, mdef.tag_offset, insts)?;
            let a = self.emit_mov8_to(tag, RegClass::Acc8, insts);
            let doubled = self.emit_alu8_acc(AluOp8::Add, a, VOp8::VReg(a), insts);
            let lo = self.emit_mov8_to(doubled, RegClass::Gpr8, insts);
            let hi = self.hsm_const8(RegClass::Gpr8, 0, insts);
            let off16 = self.vmir.new_vreg(RegClass::BcDe16);
            insts.push(VmirInst::PairJoin { dst: off16, hi, lo });
            let tmask_base = self.vmir.new_vreg(RegClass::Hl16);
            insts.push(VmirInst::Const16 {
                dst: tmask_base,
                val: SymExpr::Sym(format!("{}_tmask", mdef.name)),
            });
            let entry_ptr = self.vmir.new_vreg(RegClass::Hl16);
            insts.push(VmirInst::Add16 {
                dst: entry_ptr,
                lhs: tmask_base,
                rhs: off16,
            });
            let byte_ptr = if to_state >= 8 {
                let next = self.vmir.new_vreg(RegClass::Hl16);
                insts.push(VmirInst::Inc16 {
                    dst: next,
                    src: entry_ptr,
                });
                next
            } else {
                entry_ptr
            };
            insts.push(VmirInst::Bit {
                bit: to_state & 7,
                target: VOp8::Ind {
                    base: byte_ptr,
                    disp: 0,
                },
            });
            let ok_bb = self.alloc_vbid();
            let fail_bb = self.alloc_vbid();
            self.split_cur_block(
                insts,
                VmirTerm::CondJump {
                    cond: Cond::NZ,
                    then_bb: ok_bb,
                    else_bb: fail_bb,
                },
                fail_bb,
            );
            self.emit_panic_call(PanicCode::InvalidTransition as u8, site_id, insts);
            self.split_cur_block(insts, VmirTerm::Unreachable, ok_bb);
        }

        // 2. Call current state's `on_exit` chain bottom-up strictly below LCA.
        if let Some(from) = from_state {
            let lca = mdef.lca(from, to_state);
            for anc in mdef.ancestors(from).into_iter().rev() {
                let below_lca = lca.is_none_or(|l| anc != l && mdef.is_ancestor(l, anc));
                if below_lca && let Some(exit_fn) = mdef.states.get(anc as usize)?.on_exit {
                    self.emit_hook_call(machine_addr, exit_fn, insts)?;
                }
            }
        } else if mdef.states.iter().any(|s| s.on_exit.is_some()) {
            if mdef.states.iter().all(|s| s.parent.is_none()) {
                let ma_v = self.materialize_vreg_width(machine_addr, VRegWidth::W16, insts)?;
                let mut clobbers = RegMask::MAIN_CALLER_SAVED;
                for st in &mdef.states {
                    if let Some(exit_fn) = st.on_exit {
                        clobbers = clobbers.union(self.fn_clobber(exit_fn));
                    }
                }
                insts.push(VmirInst::Call {
                    target: format!("{}_disp_on_exit", mdef.name),
                    args: vec![(ma_v, R_HL)],
                    rets: Vec::new(),
                    clobbers,
                    caller_save: RegMask::NONE,
                });
            } else {
                let leaf_exits: Vec<(u8, Vec<u32>)> = mdef
                    .states
                    .iter()
                    .filter(|s| s.is_leaf)
                    .filter_map(|st| {
                        let lca = mdef.lca(st.id, to_state);
                        let fns: Vec<u32> = mdef
                            .ancestors(st.id)
                            .into_iter()
                            .rev()
                            .filter(|&a| lca.is_none_or(|l| a != l && mdef.is_ancestor(l, a)))
                            .filter_map(|a| mdef.states.get(a as usize).and_then(|s| s.on_exit))
                            .collect();
                        (!fns.is_empty()).then_some((st.id, fns))
                    })
                    .collect();
                if !leaf_exits.is_empty() {
                    let tag = self.emit_load_state_tag(machine_addr, mdef.tag_offset, insts)?;
                    let exit_done = self.alloc_vbid();
                    let last_idx = leaf_exits.len() - 1;
                    for (idx, (sid, fns)) in leaf_exits.into_iter().enumerate() {
                        let hit_bb = self.alloc_vbid();
                        let next_bb = if idx == last_idx {
                            exit_done
                        } else {
                            self.alloc_vbid()
                        };
                        let a = self.emit_mov8_to(tag, RegClass::Acc8, insts);
                        insts.push(VmirInst::Alu8 {
                            op: AluOp8::Cp,
                            dst: None,
                            lhs: a,
                            rhs: VOp8::Imm(sid),
                        });
                        self.split_cur_block(
                            insts,
                            VmirTerm::CondJump {
                                cond: Cond::NZ,
                                then_bb: next_bb,
                                else_bb: hit_bb,
                            },
                            hit_bb,
                        );
                        for fid in fns {
                            self.emit_hook_call(machine_addr, fid, insts)?;
                        }
                        self.split_cur_block(insts, VmirTerm::Jump(exit_done), next_bb);
                    }
                }
            }
        }

        // Save old state tag before Step 4 overwrites it when dynamic hierarchical entry needs it.
        let need_old_state_for_enter = from_state.is_none()
            && mdef.states.iter().any(|s| {
                s.parent.is_some()
                    && (s.on_enter.is_some() || has_zero_state_buffers(program, machine_id, s.id))
            });
        let saved_old_tag = if need_old_state_for_enter {
            Some(self.emit_load_state_tag(machine_addr, mdef.tag_offset, insts)?)
        } else {
            None
        };

        // 3. Write pre-evaluated payload fields into overlaid RAM region.
        for &(rel_off, vid, ref fty) in field_vals {
            let fsz = program.type_size(fty);
            if fsz == 0 {
                continue;
            }
            let total_off = mdef.payload_offset.checked_add(rel_off)?;
            if !fty.is_scalar() {
                let dst_ptr =
                    self.materialize_addr_plus_const_hsm(machine_addr, total_off, insts)?;
                let src_ptr = self.materialize_vreg_width(vid, VRegWidth::W16, insts)?;
                self.emit_copy_bytes(src_ptr, dst_ptr, fsz, insts);
                continue;
            }
            let dst_binding = self.addr_plus_const_binding(machine_addr, total_off, insts)?;
            match fsz {
                1 => {
                    if let ValBinding::IndexedPtr(base, disp) = dst_binding
                        && let Some(&ValBinding::Const8(b)) = self.vals.get(&vid)
                    {
                        insts.push(VmirInst::StoreInd8 {
                            base,
                            disp,
                            src: VOp8::Imm(b),
                        });
                    } else {
                        let val = self.materialize_vreg_width(vid, VRegWidth::W8, insts)?;
                        self.emit_store_vreg_to_binding(dst_binding, val, VRegWidth::W8, insts)?;
                    }
                }
                2 => {
                    if let Some(&ValBinding::Const16(k)) = self.vals.get(&vid)
                        && let Some((base, disp)) = self.indexed_const_store_target(&dst_binding)
                    {
                        insts.push(VmirInst::StoreInd8 {
                            base,
                            disp,
                            src: VOp8::Imm(k as u8),
                        });
                        insts.push(VmirInst::StoreInd8 {
                            base,
                            disp: disp + 1,
                            src: VOp8::Imm((k >> 8) as u8),
                        });
                    } else {
                        let val = self.materialize_vreg_width(vid, VRegWidth::W16, insts)?;
                        self.emit_store_vreg_to_binding(dst_binding, val, VRegWidth::W16, insts)?;
                    }
                }
                4 => {
                    let pair = self.materialize_pair32(vid, insts)?;
                    self.emit_store_pair32_to_binding(dst_binding, pair, false, insts)?;
                }
                _ => return None,
            }
        }

        // 4. Write 2-byte new state tag (`to_state` low byte, `0` high byte).
        let tag_binding = self.addr_plus_const_binding(machine_addr, mdef.tag_offset, insts)?;
        if let Some((base, disp)) = self.indexed_const_store_target(&tag_binding) {
            insts.push(VmirInst::StoreInd8 {
                base,
                disp,
                src: VOp8::Imm(to_state),
            });
            insts.push(VmirInst::StoreInd8 {
                base,
                disp: disp + 1,
                src: VOp8::Imm(0),
            });
        } else {
            let tag_val = self.hsm_const16(RegClass::Any16, u16::from(to_state), insts);
            self.emit_store_vreg_to_binding(tag_binding, tag_val, VRegWidth::W16, insts)?;
        }

        // 5. If `#[dispatch(patchable)]`, patch direct `jp` targets in RAM for dispatched methods.
        if mdef.smc {
            let methods = smc_methods(program, mdef);
            if smc_uses_table_binder(mdef, methods.len(), false) {
                let tbl_v = self.vmir.new_vreg(RegClass::Any16);
                insts.push(VmirInst::Const16 {
                    dst: tbl_v,
                    val: SymExpr::Sym(smc_table_label(mdef, to_state)),
                });
                insts.push(VmirInst::Call {
                    target: smc_bind_label(mdef),
                    args: vec![(tbl_v, R_HL)],
                    rets: Vec::new(),
                    clobbers: RegMask::MAIN_CALLER_SAVED,
                    caller_save: RegMask::NONE,
                });
            } else {
                let st = mdef.states.get(to_state as usize)?;
                for method in methods {
                    let target = resolve_resident_state_method_target(program, mdef, st, &method);
                    let v = self.vmir.new_vreg(RegClass::Any16);
                    insts.push(VmirInst::Const16 {
                        dst: v,
                        val: SymExpr::Sym(target),
                    });
                    insts.push(VmirInst::StoreMem16 {
                        addr: SymExpr::SymOffset(format!("{}_disp_{}", mdef.name, method), 1),
                        src: v,
                    });
                }
            }
        }

        // 6. Zero `#[zero_on_enter]` state buffers and call `on_enter` chain top-down below LCA.
        if let Some(from) = from_state {
            let lca = mdef.lca(from, to_state);
            let enter_states: Vec<u8> = mdef
                .ancestors(to_state)
                .into_iter()
                .filter(|&anc| lca.is_none_or(|l| anc != l && mdef.is_ancestor(l, anc)))
                .collect();
            self.emit_vmir_zero_state_buffers(machine_id, &enter_states, insts)?;
            for anc in enter_states {
                if let Some(enter_fn) = mdef.states.get(anc as usize)?.on_enter {
                    self.emit_hook_call(machine_addr, enter_fn, insts)?;
                }
            }
        } else if let Some(old_tag) = saved_old_tag {
            let enter_done = self.alloc_vbid();
            let ancs = mdef.ancestors(to_state);
            let mut covered_all = false;
            for &anc in ancs.iter().rev() {
                let st_anc = mdef.states.get(anc as usize)?;
                let (lo, hi) = st_anc.leaf_range;
                let enter_states: Vec<u8> = ancs
                    .iter()
                    .copied()
                    .filter(|&a2| a2 != anc && mdef.is_ancestor(anc, a2))
                    .collect();
                if lo == 0 && hi == 255 {
                    self.emit_vmir_zero_state_buffers(machine_id, &enter_states, insts)?;
                    for a2 in enter_states {
                        if let Some(enter_fn) = mdef.states.get(a2 as usize)?.on_enter {
                            self.emit_hook_call(machine_addr, enter_fn, insts)?;
                        }
                    }
                    self.split_cur_block(insts, VmirTerm::Jump(enter_done), enter_done);
                    covered_all = true;
                    break;
                }
                let next_bb = self.alloc_vbid();
                if lo > 0 {
                    let after_lo = self.alloc_vbid();
                    let a = self.emit_mov8_to(old_tag, RegClass::Acc8, insts);
                    insts.push(VmirInst::Alu8 {
                        op: AluOp8::Cp,
                        dst: None,
                        lhs: a,
                        rhs: VOp8::Imm(lo),
                    });
                    self.split_cur_block(
                        insts,
                        VmirTerm::CondJump {
                            cond: Cond::C,
                            then_bb: next_bb,
                            else_bb: after_lo,
                        },
                        after_lo,
                    );
                }
                if hi < 255 {
                    let in_range = self.alloc_vbid();
                    let a = self.emit_mov8_to(old_tag, RegClass::Acc8, insts);
                    insts.push(VmirInst::Alu8 {
                        op: AluOp8::Cp,
                        dst: None,
                        lhs: a,
                        rhs: VOp8::Imm(hi + 1),
                    });
                    self.split_cur_block(
                        insts,
                        VmirTerm::CondJump {
                            cond: Cond::NC,
                            then_bb: next_bb,
                            else_bb: in_range,
                        },
                        in_range,
                    );
                }
                self.emit_vmir_zero_state_buffers(machine_id, &enter_states, insts)?;
                for a2 in enter_states {
                    if let Some(enter_fn) = mdef.states.get(a2 as usize)?.on_enter {
                        self.emit_hook_call(machine_addr, enter_fn, insts)?;
                    }
                }
                self.split_cur_block(insts, VmirTerm::Jump(enter_done), next_bb);
            }
            if !covered_all {
                self.emit_vmir_zero_state_buffers(machine_id, &ancs, insts)?;
                for &a2 in &ancs {
                    if let Some(enter_fn) = mdef.states.get(a2 as usize)?.on_enter {
                        self.emit_hook_call(machine_addr, enter_fn, insts)?;
                    }
                }
                self.split_cur_block(insts, VmirTerm::Jump(enter_done), enter_done);
            }
        } else {
            self.emit_vmir_zero_state_buffers(machine_id, &[to_state], insts)?;
            if let Some(enter_fn) = mdef.states.get(to_state as usize)?.on_enter {
                self.emit_hook_call(machine_addr, enter_fn, insts)?;
            }
        }

        Some(())
    }
}
