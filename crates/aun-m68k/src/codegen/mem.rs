//! Address calculation, pointer loads/stores, and bulk memory operations for Motorola 68000.

use super::{Codegen, fn_label, fn_needs_indirect_thunk, sz_suf};
use crate::layout::{GlobalLoc, LayoutM68k, type_size};
use aun_ir::{IntType, IrFnTarget, IrFunction, IrInst, IrProgram, IrType, SlotId, ValueId};
use std::collections::{HashMap, HashSet};
use std::fmt::Write;

/// Interprocedurally proven even-aligned (`addr & 1 == 0`) pointer and slice parameters (#1009).
#[derive(Debug, Default)]
pub(crate) struct ProgramEvenParams {
    pub(super) ptr_params: HashSet<(u32, SlotId)>,
    pub(super) slice_params: HashSet<(u32, SlotId)>,
}

/// Returns the explicit alignment (`>= 1`) guaranteed by `#[align(N)]` on `ty` (or element types).
fn explicit_type_align(program: &IrProgram, ty: &IrType) -> u16 {
    match ty {
        IrType::Struct(sid) => program
            .structs
            .get(*sid as usize)
            .map_or(1, |s| s.align.max(1)),
        IrType::Array { elem, .. } => explicit_type_align(program, elem),
        _ => 1,
    }
}

/// Collects scalar integer/bool constants plus 32-bit constant casts (e.g. MMIO pointers) in `f`.
pub(super) fn collect_m68k_fn_consts(
    program: &IrProgram,
    f: &IrFunction,
) -> HashMap<ValueId, (u64, u16)> {
    let mut consts = aun_ir::regalloc::collect_fn_consts(program, f, 4, &HashSet::new());
    for bb in &f.blocks {
        for inst in &bb.insts {
            if let IrInst::Cast {
                dst,
                val,
                from_ty,
                to_ty,
            } = inst
                && type_size(program, from_ty) == 4
                && type_size(program, to_ty) == 4
                && matches!(
                    to_ty,
                    IrType::Ref { .. }
                        | IrType::VolatileRef { .. }
                        | IrType::Int(IntType::U32 | IntType::I32)
                )
                && let Some(&(c, _)) = consts.get(val)
            {
                consts.insert(*dst, (c, 4));
            }
        }
    }
    consts
}

/// Computes the set of pointer and slice `ValueId`s in function `fid` statically guaranteed to
/// hold an even address (`addr & 1 == 0`) given known even parameters (`even_params`).
pub(super) fn compute_even_ptrs_for_fn(
    program: &IrProgram,
    layout: &LayoutM68k,
    fid: u32,
    fn_consts: &HashMap<ValueId, (u64, u16)>,
    even_params: &ProgramEvenParams,
) -> (HashSet<ValueId>, HashSet<ValueId>) {
    let f = &program.functions[fid as usize];
    let mut escaped_slots: HashSet<SlotId> = HashSet::new();
    let mut slot_stores: HashMap<SlotId, Vec<ValueId>> = HashMap::new();
    for bb in &f.blocks {
        for inst in &bb.insts {
            match inst {
                IrInst::AddrLocal { slot, .. } => {
                    escaped_slots.insert(*slot);
                }
                IrInst::StoreLocal { slot, val, .. } => {
                    slot_stores.entry(*slot).or_default().push(*val);
                }
                _ => {}
            }
        }
    }

    let mut even_ptrs: HashSet<ValueId> = HashSet::new();
    let mut even_slices: HashSet<ValueId> = HashSet::new();
    for _ in 0..8 {
        let mut changed = false;
        for bb in &f.blocks {
            for inst in &bb.insts {
                match inst {
                    IrInst::ConstInt { dst, val, .. } => {
                        if (*val & 1) == 0 && even_ptrs.insert(*dst) {
                            changed = true;
                        }
                    }
                    IrInst::Cast {
                        dst,
                        val,
                        to_ty: IrType::Ref { .. } | IrType::VolatileRef { .. },
                        ..
                    } => {
                        if even_ptrs.contains(val) && even_ptrs.insert(*dst) {
                            changed = true;
                        }
                    }
                    IrInst::AddrLocal { dst, slot } => {
                        if (layout.slot_addrs[fid as usize][*slot as usize] & 1) == 0
                            && even_ptrs.insert(*dst)
                        {
                            changed = true;
                        }
                    }
                    IrInst::AddrGlobal { dst, global } => {
                        let is_even = match layout.global_locs[&(*global as usize)] {
                            GlobalLoc::Ram(a) => (a & 1) == 0,
                            GlobalLoc::Data(off) | GlobalLoc::Bss(off) => (off & 1) == 0,
                            GlobalLoc::Rom(_) => true,
                        };
                        if is_even && even_ptrs.insert(*dst) {
                            changed = true;
                        }
                    }
                    IrInst::FieldAddr {
                        dst,
                        base,
                        byte_offset,
                    } => {
                        if even_ptrs.contains(base)
                            && (*byte_offset & 1) == 0
                            && even_ptrs.insert(*dst)
                        {
                            changed = true;
                        }
                    }
                    IrInst::IndexAddr {
                        dst,
                        base,
                        index,
                        elem_size,
                        ..
                    } => {
                        let stride_even = (*elem_size & 1) == 0
                            || fn_consts.get(index).is_some_and(|&(c, _)| (c & 1) == 0);
                        if even_ptrs.contains(base) && stride_even && even_ptrs.insert(*dst) {
                            changed = true;
                        }
                    }
                    IrInst::PoolElemAddr {
                        dst,
                        pool_addr,
                        elem_size,
                        ..
                    } => {
                        if even_ptrs.contains(pool_addr)
                            && (*elem_size & 1) == 0
                            && even_ptrs.insert(*dst)
                        {
                            changed = true;
                        }
                    }
                    IrInst::MakeSlice { dst, ptr, .. } => {
                        if even_ptrs.contains(ptr) && even_slices.insert(*dst) {
                            changed = true;
                        }
                    }
                    IrInst::SlicePtr { dst, slice, .. } => {
                        if even_slices.contains(slice) && even_ptrs.insert(*dst) {
                            changed = true;
                        }
                    }
                    IrInst::Phi { dst, incoming, .. } => {
                        if !incoming.is_empty()
                            && incoming.iter().all(|&(_, v)| even_ptrs.contains(&v))
                            && even_ptrs.insert(*dst)
                        {
                            changed = true;
                        }
                        if !incoming.is_empty()
                            && incoming.iter().all(|&(_, v)| even_slices.contains(&v))
                            && even_slices.insert(*dst)
                        {
                            changed = true;
                        }
                    }
                    IrInst::Select {
                        dst,
                        true_val,
                        false_val,
                        ..
                    } => {
                        if even_ptrs.contains(true_val)
                            && even_ptrs.contains(false_val)
                            && even_ptrs.insert(*dst)
                        {
                            changed = true;
                        }
                        if even_slices.contains(true_val)
                            && even_slices.contains(false_val)
                            && even_slices.insert(*dst)
                        {
                            changed = true;
                        }
                    }
                    IrInst::LoadLocal { dst, slot, .. } => {
                        if !escaped_slots.contains(slot) {
                            let stores = slot_stores.get(slot);
                            if (*slot as usize) < f.param_count {
                                if even_params.ptr_params.contains(&(fid, *slot))
                                    && stores.is_none_or(|vals| {
                                        vals.iter().all(|v| even_ptrs.contains(v))
                                    })
                                    && even_ptrs.insert(*dst)
                                {
                                    changed = true;
                                }
                                if even_params.slice_params.contains(&(fid, *slot))
                                    && stores.is_none_or(|vals| {
                                        vals.iter().all(|v| even_slices.contains(v))
                                    })
                                    && even_slices.insert(*dst)
                                {
                                    changed = true;
                                }
                            } else if let Some(vals) = stores
                                && !vals.is_empty()
                            {
                                if vals.iter().all(|v| even_ptrs.contains(v))
                                    && even_ptrs.insert(*dst)
                                {
                                    changed = true;
                                }
                                if vals.iter().all(|v| even_slices.contains(v))
                                    && even_slices.insert(*dst)
                                {
                                    changed = true;
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        if !changed {
            break;
        }
    }
    (even_ptrs, even_slices)
}

/// Runs a sound whole-program greatest fixed-point analysis proving which `&T` / `&mut T`
/// and `&[T]` / `&mut [T]` parameters are guaranteed even-aligned (`align >= 2`) across all
/// call sites (plus explicit `#[align(N)]` structs for externally callable functions) (#1009).
pub(super) fn compute_program_even_params(
    program: &IrProgram,
    layout: &LayoutM68k,
) -> ProgramEvenParams {
    let n_fns = program.functions.len();
    let has_main = program
        .functions
        .iter()
        .any(|f| f.name == "main" && !f.blocks.is_empty());

    let mut asm_tokens: HashSet<String> = HashSet::new();
    let mut record_asm = |tpl: &str| {
        for tok in tpl.split(|c: char| !c.is_ascii_alphanumeric() && c != '_') {
            if !tok.is_empty() {
                asm_tokens.insert(tok.to_string());
            }
        }
    };
    let mut has_callers = vec![false; n_fns];
    for f in &program.functions {
        for bb in &f.blocks {
            for inst in &bb.insts {
                match inst {
                    IrInst::Call { func: cid, .. } => {
                        if (*cid as usize) < n_fns {
                            has_callers[*cid as usize] = true;
                        }
                    }
                    IrInst::StateDispatch {
                        machine_id, method, ..
                    } => {
                        if let Some(mdef) = program.machines.get(*machine_id as usize) {
                            for st in &mdef.states {
                                if let Some(&cid) = st.methods.get(method)
                                    && (cid as usize) < n_fns
                                {
                                    has_callers[cid as usize] = true;
                                }
                            }
                        }
                    }
                    IrInst::StateTransition {
                        machine_id,
                        from_state,
                        to_state,
                        ..
                    } => {
                        if let Some(mdef) = program.machines.get(*machine_id as usize) {
                            if let Some(cid) =
                                mdef.states.get(*to_state as usize).and_then(|s| s.on_enter)
                                && (cid as usize) < n_fns
                            {
                                has_callers[cid as usize] = true;
                            }
                            if let Some(fs) = from_state
                                && let Some(cid) =
                                    mdef.states.get(*fs as usize).and_then(|s| s.on_exit)
                                && (cid as usize) < n_fns
                            {
                                has_callers[cid as usize] = true;
                            }
                        }
                    }
                    IrInst::InlineAsm(asm) => record_asm(&asm.template),
                    _ => {}
                }
            }
        }
    }
    for body in program.naked_bodies.values() {
        record_asm(&body.template);
    }

    let mut always_even_ptrs: HashSet<(u32, SlotId)> = HashSet::new();
    let mut always_even_slices: HashSet<(u32, SlotId)> = HashSet::new();
    let mut params = ProgramEvenParams::default();

    for (fi, f) in program.functions.iter().enumerate() {
        if f.blocks.is_empty() {
            continue;
        }
        let fid = fi as u32;
        let lbl = fn_label(program, fid);
        let externally_callable = f.export_name.is_some()
            || f.is_fixed_abi
            || f.name == "main"
            || program.entry_fn == Some(f.id)
            || f.interrupt_source.is_some()
            || layout.addr_taken_fns.contains(&fi)
            || (!has_main && f.is_pub)
            || asm_tokens.contains(&f.name)
            || asm_tokens.contains(&lbl);

        for slot in 0..f.param_count.min(f.locals.len()) {
            let sid = slot as SlotId;
            match &f.locals[slot].ty {
                IrType::Ref { inner, .. } | IrType::VolatileRef { inner, .. } => {
                    if explicit_type_align(program, inner) >= 2 {
                        always_even_ptrs.insert((fid, sid));
                        params.ptr_params.insert((fid, sid));
                    } else if !externally_callable && has_callers[fi] {
                        params.ptr_params.insert((fid, sid));
                    }
                }
                IrType::Slice { elem, .. } | IrType::ConstSlice(elem) => {
                    if explicit_type_align(program, elem) >= 2 {
                        always_even_slices.insert((fid, sid));
                        params.slice_params.insert((fid, sid));
                    } else if !externally_callable && has_callers[fi] {
                        params.slice_params.insert((fid, sid));
                    }
                }
                _ => {}
            }
        }
    }

    if params.ptr_params.len() == always_even_ptrs.len()
        && params.slice_params.len() == always_even_slices.len()
    {
        return params;
    }

    let fn_consts: Vec<HashMap<ValueId, (u64, u16)>> = program
        .functions
        .iter()
        .map(|f| {
            if f.blocks.is_empty() {
                HashMap::new()
            } else {
                collect_m68k_fn_consts(program, f)
            }
        })
        .collect();

    let mut converged = false;
    for _ in 0..16 {
        let per_fn: Vec<(HashSet<ValueId>, HashSet<ValueId>)> = program
            .functions
            .iter()
            .enumerate()
            .map(|(fi, f)| {
                if f.blocks.is_empty() {
                    (HashSet::new(), HashSet::new())
                } else {
                    compute_even_ptrs_for_fn(program, layout, fi as u32, &fn_consts[fi], &params)
                }
            })
            .collect();

        let mut changed = false;
        let mut check_arg = |cid: u32,
                             slot: SlotId,
                             arg: ValueId,
                             caller_ptrs: &HashSet<ValueId>,
                             caller_slices: &HashSet<ValueId>| {
            let key = (cid, slot);
            if params.ptr_params.contains(&key)
                && !always_even_ptrs.contains(&key)
                && !caller_ptrs.contains(&arg)
            {
                params.ptr_params.remove(&key);
                changed = true;
            }
            if params.slice_params.contains(&key)
                && !always_even_slices.contains(&key)
                && !caller_slices.contains(&arg)
            {
                params.slice_params.remove(&key);
                changed = true;
            }
        };

        for (fi, f) in program.functions.iter().enumerate() {
            if f.blocks.is_empty() {
                continue;
            }
            let (caller_ptrs, caller_slices) = &per_fn[fi];
            for bb in &f.blocks {
                for inst in &bb.insts {
                    match inst {
                        IrInst::Call {
                            func: cid, args, ..
                        } if (*cid as usize) < n_fns => {
                            for (pi, &arg) in args.iter().enumerate() {
                                check_arg(*cid, pi as SlotId, arg, caller_ptrs, caller_slices);
                            }
                        }
                        IrInst::StateDispatch {
                            machine_id,
                            method,
                            machine_addr,
                            args,
                            ..
                        } => {
                            if let Some(mdef) = program.machines.get(*machine_id as usize) {
                                for st in &mdef.states {
                                    if let Some(&cid) = st.methods.get(method)
                                        && (cid as usize) < n_fns
                                    {
                                        check_arg(
                                            cid,
                                            0,
                                            *machine_addr,
                                            caller_ptrs,
                                            caller_slices,
                                        );
                                        for (pi, &arg) in args.iter().enumerate() {
                                            check_arg(
                                                cid,
                                                (pi + 1) as SlotId,
                                                arg,
                                                caller_ptrs,
                                                caller_slices,
                                            );
                                        }
                                    }
                                }
                            }
                        }
                        IrInst::StateTransition {
                            machine_id,
                            from_state,
                            to_state,
                            machine_addr,
                            ..
                        } => {
                            if let Some(mdef) = program.machines.get(*machine_id as usize) {
                                if let Some(cid) =
                                    mdef.states.get(*to_state as usize).and_then(|s| s.on_enter)
                                    && (cid as usize) < n_fns
                                {
                                    check_arg(cid, 0, *machine_addr, caller_ptrs, caller_slices);
                                }
                                if let Some(fs) = from_state
                                    && let Some(cid) =
                                        mdef.states.get(*fs as usize).and_then(|s| s.on_exit)
                                    && (cid as usize) < n_fns
                                {
                                    check_arg(cid, 0, *machine_addr, caller_ptrs, caller_slices);
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
        if !changed {
            converged = true;
            break;
        }
    }

    if !converged {
        params.ptr_params.retain(|k| always_even_ptrs.contains(k));
        params
            .slice_params
            .retain(|k| always_even_slices.contains(k));
    }
    params
}

impl Codegen<'_> {
    /// Computes the set of pointer `ValueId`s in function `fid` statically guaranteed to hold
    /// an even address (`addr & 1 == 0`) so 16/32-bit loads, stores, and bulk copies can safely
    /// use word/longword 68000 accesses without risking Address Error traps.
    pub(super) fn compute_even_ptrs(&self, fid: u32) -> HashSet<ValueId> {
        compute_even_ptrs_for_fn(
            self.program,
            self.layout,
            fid,
            &self.fn_consts,
            self.even_params,
        )
        .0
    }

    pub(super) fn emit_remat_addr(
        &mut self,
        reg: &str,
        fid: u32,
        addr: super::regalloc::RematAddr,
    ) {
        let is_a = reg.starts_with('a') || reg.starts_with('A');
        match addr {
            super::regalloc::RematAddr::Global(global) => {
                match self.layout.global_locs[&(global as usize)] {
                    GlobalLoc::Ram(a) => {
                        if is_a {
                            let _ = writeln!(self.asm, "    movea.l #${a:08X}, {reg}");
                        } else {
                            self.emit_load_imm32(reg, a);
                        }
                    }
                    GlobalLoc::Data(off) => {
                        let imm = self.fmt_data_imm(off);
                        if is_a {
                            let _ = writeln!(self.asm, "    movea.l {imm}, {reg}");
                        } else {
                            let _ = writeln!(self.asm, "    move.l {imm}, {reg}");
                        }
                    }
                    GlobalLoc::Bss(off) => {
                        if let Some(disp) = self.bss_a5_disp(off) {
                            if is_a {
                                if disp == 0 {
                                    let _ = writeln!(self.asm, "    movea.l a5, {reg}");
                                } else {
                                    let _ = writeln!(self.asm, "    lea {disp}(a5), {reg}");
                                }
                            } else if disp == 0 {
                                let _ = writeln!(self.asm, "    move.l a5, {reg}");
                            } else {
                                let _ = writeln!(
                                    self.asm,
                                    "    lea {disp}(a5), a0\n    move.l a0, {reg}"
                                );
                            }
                        } else {
                            let imm = self.fmt_bss_imm(off);
                            if is_a {
                                let _ = writeln!(self.asm, "    movea.l {imm}, {reg}");
                            } else {
                                let _ = writeln!(self.asm, "    move.l {imm}, {reg}");
                            }
                        }
                    }
                    GlobalLoc::Rom(gid) => {
                        if is_a {
                            let _ = writeln!(self.asm, "    lea __aun_rom_g{gid}, {reg}");
                        } else {
                            let _ = writeln!(
                                self.asm,
                                "    lea __aun_rom_g{gid}, a0\n    move.l a0, {reg}"
                            );
                        }
                    }
                }
            }
            super::regalloc::RematAddr::Local(slot) => {
                let off = self.slot_addr(fid, slot);
                if let Some(disp) = self.bss_a5_disp(off) {
                    if is_a {
                        if disp == 0 {
                            let _ = writeln!(self.asm, "    movea.l a5, {reg}");
                        } else {
                            let _ = writeln!(self.asm, "    lea {disp}(a5), {reg}");
                        }
                    } else if disp == 0 {
                        let _ = writeln!(self.asm, "    move.l a5, {reg}");
                    } else {
                        let _ = writeln!(self.asm, "    lea {disp}(a5), a0\n    move.l a0, {reg}");
                    }
                } else {
                    let a_imm = self.fmt_bss_imm(off);
                    if is_a {
                        let _ = writeln!(self.asm, "    movea.l {a_imm}, {reg}");
                    } else {
                        let _ = writeln!(self.asm, "    move.l {a_imm}, {reg}");
                    }
                }
            }
        }
    }

    pub(super) fn emit_addr_global(&mut self, fid: u32, dst: ValueId, global: u32) {
        if self.dst_reg(dst).is_none() && self.fn_remat_addrs.contains_key(&dst) {
            return;
        }
        if let Some(dst_r) = self.dst_reg(dst) {
            match self.layout.global_locs[&(global as usize)] {
                GlobalLoc::Ram(a) => {
                    let _ = writeln!(self.asm, "    movea.l #${a:08X}, {dst_r}");
                }
                GlobalLoc::Data(off) => {
                    let imm = self.fmt_data_imm(off);
                    let _ = writeln!(self.asm, "    movea.l {imm}, {dst_r}");
                }
                GlobalLoc::Bss(off) => {
                    if let Some(disp) = self.bss_a5_disp(off) {
                        if disp == 0 {
                            let _ = writeln!(self.asm, "    movea.l a5, {dst_r}");
                        } else {
                            let _ = writeln!(self.asm, "    lea {disp}(a5), {dst_r}");
                        }
                    } else {
                        let imm = self.fmt_bss_imm(off);
                        let _ = writeln!(self.asm, "    movea.l {imm}, {dst_r}");
                    }
                }
                GlobalLoc::Rom(gid) => {
                    let _ = writeln!(self.asm, "    lea __aun_rom_g{gid}, {dst_r}");
                }
            }
            return;
        }
        let d_ea = self.fmt_bss_ea(self.val_addr(fid, dst));
        match self.layout.global_locs[&(global as usize)] {
            GlobalLoc::Ram(a) => {
                let _ = writeln!(self.asm, "    move.l #${a:08X}, {d_ea}");
            }
            GlobalLoc::Data(off) => {
                let imm = self.fmt_data_imm(off);
                let _ = writeln!(self.asm, "    move.l {imm}, {d_ea}");
            }
            GlobalLoc::Bss(off) => {
                if let Some(disp) = self.bss_a5_disp(off) {
                    if disp == 0 {
                        let _ = writeln!(self.asm, "    move.l a5, {d_ea}");
                    } else {
                        let _ = writeln!(self.asm, "    lea {disp}(a5), a0\n    move.l a0, {d_ea}");
                    }
                } else {
                    let imm = self.fmt_bss_imm(off);
                    let _ = writeln!(self.asm, "    move.l {imm}, {d_ea}");
                }
            }
            GlobalLoc::Rom(gid) => {
                let _ = writeln!(
                    self.asm,
                    "    lea __aun_rom_g{gid}, a0\n    move.l a0, {d_ea}"
                );
            }
        }
    }

    pub(super) fn emit_addr_fn(&mut self, fid: u32, dst: ValueId, target: &IrFnTarget) {
        let d_ea = self.fmt_bss_ea(self.val_addr(fid, dst));
        match target {
            IrFnTarget::Fn(target_fid) => {
                let lbl = fn_label(self.program, *target_fid);
                if fn_needs_indirect_thunk(self.program, self.layout, *target_fid) {
                    let _ = writeln!(self.asm, "    lea __ind_{lbl}, a0\n    move.l a0, {d_ea}");
                } else {
                    let _ = writeln!(self.asm, "    lea {lbl}, a0\n    move.l a0, {d_ea}");
                }
            }
            IrFnTarget::Extern(eid) => {
                let ef = &self.program.externs[*eid as usize];
                if let Some(fixed) = ef.fixed_addr {
                    let _ = writeln!(self.asm, "    move.l #${fixed:08X}, {d_ea}");
                } else {
                    let _ = writeln!(self.asm, "    lea {}, a0\n    move.l a0, {d_ea}", ef.name);
                }
            }
        }
    }

    pub(super) fn emit_field_addr(
        &mut self,
        fid: u32,
        dst: ValueId,
        base: ValueId,
        byte_offset: u16,
    ) {
        if self.cur_folded_fields.contains_key(&dst) {
            return;
        }
        if let Some(dst_r) = self.dst_reg(dst) {
            if let Some(base_a) = self.addr_in_areg(base) {
                if byte_offset == 0 {
                    if base_a != dst_r {
                        let _ = writeln!(self.asm, "    movea.l {base_a}, {dst_r}");
                    }
                } else if byte_offset <= 32767 {
                    let _ = writeln!(self.asm, "    lea {byte_offset}({base_a}), {dst_r}");
                } else {
                    if base_a != dst_r {
                        let _ = writeln!(self.asm, "    movea.l {base_a}, {dst_r}");
                    }
                    let _ = writeln!(self.asm, "    adda.l #${:08X}, {dst_r}", byte_offset as u32);
                }
            } else {
                self.emit_load_ptr(dst_r, fid, base);
                if byte_offset > 0 && byte_offset <= 32767 {
                    let _ = writeln!(self.asm, "    lea {byte_offset}({dst_r}), {dst_r}");
                } else if byte_offset > 32767 {
                    let _ = writeln!(self.asm, "    adda.l #${:08X}, {dst_r}", byte_offset as u32);
                }
            }
            return;
        }
        let d_ea = self.fmt_bss_ea(self.val_addr(fid, dst));
        if let Some(base_a) = self.addr_in_areg(base)
            && byte_offset <= 32767
        {
            if byte_offset == 0 {
                let _ = writeln!(self.asm, "    move.l {base_a}, {d_ea}");
            } else {
                let _ = writeln!(
                    self.asm,
                    "    lea {byte_offset}({base_a}), a0\n    move.l a0, {d_ea}"
                );
            }
            return;
        }
        self.emit_load_ptr("d0", fid, base);
        if byte_offset != 0 {
            let _ = writeln!(self.asm, "    addi.l #${:08X}, d0", byte_offset as u32);
        }
        let _ = writeln!(self.asm, "    move.l d0, {d_ea}");
    }

    pub(super) fn emit_index_addr(
        &mut self,
        fid: u32,
        dst: ValueId,
        base: ValueId,
        index: ValueId,
        elem_size: u16,
        len: u32,
    ) {
        if self.cur_folded_index_addrs.contains_key(&dst) {
            return;
        }
        let idx_sz = self.val_size(fid, index);
        let idx_signed = self.fn_val_signed.get(&index).copied().unwrap_or(false);
        let dst_r = self.dst_reg(dst);
        let target_a = dst_r.unwrap_or("a0");
        self.emit_load_ptr(target_a, fid, base);
        self.emit_load_val_reg("d0", fid, index, idx_sz, idx_signed);
        if self.opts.check_bounds && len > 0 {
            // Unsigned compare against `len` catches both negative signed indices
            // (sign-extended to >= 0x8000_0000) and indices >= len in one branch.
            let ok = self.fresh_lbl("idx_ok");
            let _ = writeln!(
                self.asm,
                "    cmpi.l #${len:08X}, d0\n    bcs {ok}\n    jmp __aun_halt\n{ok}:"
            );
        }
        if elem_size > 1 {
            if elem_size.is_power_of_two() {
                let sh = elem_size.trailing_zeros() as u8;
                if sh == 1 {
                    let _ = writeln!(self.asm, "    add.l d0, d0");
                } else {
                    self.emit_shift_reg_l("d0", "lsl", sh);
                }
            } else if idx_sz <= 2 && !idx_signed {
                let _ = writeln!(self.asm, "    mulu.w #${elem_size:04X}, d0");
            } else {
                // Exact 32-bit multiply by 16-bit element size:
                // (d0_lo * E) + ((d0_hi * E) << 16).
                let _ = writeln!(
                    self.asm,
                    "    move.l d0, d1\n    mulu.w #${elem_size:04X}, d0\n    swap d1\n    mulu.w #${elem_size:04X}, d1\n    swap d1\n    clr.w d1\n    add.l d1, d0"
                );
            }
        }
        let _ = writeln!(self.asm, "    adda.l d0, {target_a}");
        if dst_r.is_none() {
            let d_ea = self.fmt_bss_ea(self.val_addr(fid, dst));
            let _ = writeln!(self.asm, "    move.l a0, {d_ea}");
        }
    }

    /// Materializes a folded `FieldAddr` `(base, disp)` into `reg` (`An` or `Dn`) via `lea` (#1005).
    pub(super) fn emit_materialize_folded_field(
        &mut self,
        reg: &str,
        fid: u32,
        base: ValueId,
        disp: i16,
    ) {
        let base_reg = if let Some(ar) = self.addr_in_areg(base) {
            ar
        } else if let Some(&slot) = self.fn_imm_ref_slots.get(&base) {
            if let Some(&slot_r) = self.cur_slot_regs.get(&slot) {
                if slot_r.starts_with('a') {
                    slot_r
                } else {
                    let _ = writeln!(self.asm, "    movea.l {slot_r}, a0");
                    "a0"
                }
            } else {
                let ea = self.fmt_bss_ea(self.slot_addr(fid, slot));
                let _ = writeln!(self.asm, "    movea.l {ea}, a0");
                "a0"
            }
        } else {
            self.emit_load_ptr("a0", fid, base);
            "a0"
        };
        if reg.starts_with('a') || reg.starts_with('A') {
            if disp == 0 {
                if reg != base_reg {
                    let _ = writeln!(self.asm, "    movea.l {base_reg}, {reg}");
                }
            } else {
                let _ = writeln!(self.asm, "    lea {disp}({base_reg}), {reg}");
            }
        } else if disp == 0 {
            let _ = writeln!(self.asm, "    move.l {base_reg}, {reg}");
        } else {
            let _ = writeln!(
                self.asm,
                "    lea {disp}({base_reg}), a0\n    move.l a0, {reg}"
            );
        }
    }

    /// Resolves `addr` to `(base_areg, disp16)` using `scratch_a` if loading from memory.
    pub(super) fn resolve_ptr_base_disp_with(
        &mut self,
        fid: u32,
        addr: ValueId,
        scratch_a: &'static str,
    ) -> (&'static str, i16) {
        if let Some(&(base, disp)) = self.cur_folded_fields.get(&addr) {
            let base_reg = if let Some(ar) = self.addr_in_areg(base) {
                ar
            } else if let Some(&slot) = self.fn_imm_ref_slots.get(&base) {
                if let Some(&slot_r) = self.cur_slot_regs.get(&slot) {
                    if slot_r.starts_with('a') {
                        slot_r
                    } else {
                        let _ = writeln!(self.asm, "    movea.l {slot_r}, {scratch_a}");
                        scratch_a
                    }
                } else {
                    let ea = self.fmt_bss_ea(self.slot_addr(fid, slot));
                    let _ = writeln!(self.asm, "    movea.l {ea}, {scratch_a}");
                    scratch_a
                }
            } else {
                self.emit_load_ptr(scratch_a, fid, base);
                scratch_a
            };
            (base_reg, disp)
        } else if let Some(ar) = self.addr_in_areg(addr) {
            (ar, 0)
        } else {
            self.emit_load_ptr(scratch_a, fid, addr);
            (scratch_a, 0)
        }
    }

    /// Resolves `addr` to a 68000 effective-address operand string — supporting folded
    /// `IndexAddr` (`d8(An, Xn.w/l)`, #1002), folded `FieldAddr` (`d16(An)`, #993), pinned `An`
    /// (`(An)`), or freshly loaded `scratch_a` (`(a0)`/`(a1)`).
    pub(super) fn resolve_ptr_ea(
        &mut self,
        fid: u32,
        addr: ValueId,
        scratch_a: &'static str,
        scratch_d: &'static str,
    ) -> String {
        if let Some(&fia) = self.cur_folded_index_addrs.get(&addr) {
            let base_reg = if let Some(ar) = self.addr_in_areg(fia.base) {
                ar
            } else if let Some(&slot) = self.fn_imm_ref_slots.get(&fia.base) {
                if let Some(&slot_r) = self.cur_slot_regs.get(&slot) {
                    if slot_r.starts_with('a') {
                        slot_r
                    } else {
                        let _ = writeln!(self.asm, "    movea.l {slot_r}, {scratch_a}");
                        scratch_a
                    }
                } else {
                    let ea = self.fmt_bss_ea(self.slot_addr(fid, slot));
                    let _ = writeln!(self.asm, "    movea.l {ea}, {scratch_a}");
                    scratch_a
                }
            } else {
                self.emit_load_ptr(scratch_a, fid, fia.base);
                scratch_a
            };
            let idx_sz = self.val_size(fid, fia.index);
            let idx_signed = self.fn_val_signed.get(&fia.index).copied().unwrap_or(false);
            let (idx_reg, is_long) = if let Some(dr) = self.val_reg(fia.index)
                && !dr.starts_with('a')
            {
                if idx_sz == 4 {
                    (dr, true)
                } else if idx_sz == 2 && idx_signed {
                    (dr, false)
                } else if !idx_signed
                    && self
                        .zext_reg_bits
                        .get(&fia.index)
                        .is_some_and(|&zb| zb <= (idx_sz * 8) as u8)
                {
                    (dr, true)
                } else {
                    self.emit_load_val_reg(scratch_d, fid, fia.index, idx_sz, idx_signed);
                    (scratch_d, true)
                }
            } else {
                self.emit_load_val_reg(scratch_d, fid, fia.index, idx_sz, idx_signed);
                (scratch_d, true)
            };
            let suf = if is_long { "l" } else { "w" };
            return format!("{}({base_reg}, {idx_reg}.{suf})", fia.disp8);
        }
        let (ptr_reg, disp) = self.resolve_ptr_base_disp_with(fid, addr, scratch_a);
        Self::fmt_areg_disp(ptr_reg, disp)
    }

    /// Resolves `addr` to `(base_areg, disp16)` for `LoadPtr`/`StorePtr`, folding any
    /// `FieldAddr` displacement directly into 68000 `d16(An)` addressing (#993).
    pub(super) fn resolve_ptr_base_disp(&mut self, fid: u32, addr: ValueId) -> (&'static str, i16) {
        self.resolve_ptr_base_disp_with(fid, addr, "a0")
    }

    fn fmt_areg_disp(reg: &str, disp: i16) -> String {
        if disp == 0 {
            format!("({reg})")
        } else {
            format!("{disp}({reg})")
        }
    }

    /// Returns `true` if `a1` and `a2` statically refer to the exact same effective address.
    fn same_ptr_addr(&self, a1: ValueId, a2: ValueId) -> bool {
        if a1 == a2 {
            return true;
        }
        if let (Some(&f1), Some(&f2)) = (
            self.cur_folded_fields.get(&a1),
            self.cur_folded_fields.get(&a2),
        ) && f1 == f2
        {
            return true;
        }
        if let (Some(&i1), Some(&i2)) = (
            self.cur_folded_index_addrs.get(&a1),
            self.cur_folded_index_addrs.get(&a2),
        ) && i1 == i2
        {
            return true;
        }
        false
    }

    /// Returns `true` if `inst` emits zero assembly instructions (elided constant, folded
    /// `FieldAddr`/`IndexAddr`, zero-copy aliased `LoadLocal`, or rematerialized static address).
    pub(super) fn is_elided_inst(&self, inst: &IrInst) -> bool {
        match inst {
            IrInst::ConstInt { dst, .. }
            | IrInst::ConstBool { dst, .. }
            | IrInst::Cast { dst, .. } => self.elided_consts.contains(dst),
            IrInst::FieldAddr { dst, .. } => self.cur_folded_fields.contains_key(dst),
            IrInst::IndexAddr { dst, .. } => self.cur_folded_index_addrs.contains_key(dst),
            IrInst::LoadLocal { dst, .. } => self.zero_copy_load_vals.contains(dst),
            IrInst::AddrGlobal { dst, .. } | IrInst::AddrLocal { dst, .. } => {
                self.dst_reg(*dst).is_none() && self.fn_remat_addrs.contains_key(dst)
            }
            _ => false,
        }
    }

    fn next_non_elided(&self, insts: &[IrInst], mut idx: usize, limit: usize) -> Option<usize> {
        while idx < limit && self.is_elided_inst(&insts[idx]) {
            idx += 1;
        }
        (idx < limit).then_some(idx)
    }

    /// Fuses non-volatile memory read-modify-write patterns (`LoadPtr` + ALU/UnOp + `StorePtr`
    /// or non-register `LoadLocal` + ALU/UnOp + `StoreLocal`) into single 68000 memory RMW
    /// instructions (`addq`/`subq`/`addi`/`subi`/`andi`/`ori`/`eori`/`bset`/`bclr`/`bchg`/
    /// `add`/`sub`/`and`/`or`/`eor`/`not`/`neg`) (#1003). Returns number of instructions consumed.
    pub(super) fn try_emit_mem_rmw(
        &mut self,
        fid: u32,
        insts: &[IrInst],
        ii: usize,
        emit_end: usize,
        total_uses: &HashMap<ValueId, usize>,
        cross_bb_vals: &HashSet<ValueId>,
    ) -> usize {
        if ii + 2 >= emit_end {
            return 0;
        }
        // Check LoadPtr or non-register LoadLocal at `ii`.
        enum RmwTarget {
            Ptr(ValueId),
            Slot(SlotId),
        }
        let (v_ld, target, ty) = match &insts[ii] {
            IrInst::LoadPtr {
                dst,
                addr,
                ty,
                volatile: false,
            } => (*dst, RmwTarget::Ptr(*addr), ty),
            IrInst::LoadLocal { dst, slot, ty } if !self.cur_slot_regs.contains_key(slot) => {
                (*dst, RmwTarget::Slot(*slot), ty)
            }
            _ => return 0,
        };
        let sz = type_size(self.program, ty);
        if !matches!(sz, 1 | 2 | 4)
            || total_uses.get(&v_ld).copied().unwrap_or(0) != 1
            || cross_bb_vals.contains(&v_ld)
        {
            return 0;
        }
        if let RmwTarget::Ptr(a1) = target
            && sz > 1
            && !self.fn_even_ptrs.contains(&a1)
        {
            return 0;
        }

        // Skip any elided zero-cost instructions (e.g. `ConstInt`, folded `FieldAddr`)
        // between Load -> Op and Op -> Store.
        let Some(op_idx) = self.next_non_elided(insts, ii + 1, emit_end) else {
            return 0;
        };
        let Some(store_idx) = self.next_non_elided(insts, op_idx + 1, emit_end) else {
            return 0;
        };
        let op_dst = match &insts[op_idx] {
            IrInst::BinOp {
                dst,
                op:
                    aun_ir::IrBinOp::Add
                    | aun_ir::IrBinOp::Sub
                    | aun_ir::IrBinOp::BitAnd
                    | aun_ir::IrBinOp::BitOr
                    | aun_ir::IrBinOp::BitXor,
                ty: op_ty,
                ..
            } if op_ty == ty => *dst,
            IrInst::UnOp {
                dst,
                op: aun_ir::IrUnOp::Not | aun_ir::IrUnOp::Neg,
                val,
                ty: op_ty,
                ..
            } if *val == v_ld && op_ty == ty => *dst,
            _ => return 0,
        };
        if total_uses.get(&op_dst).copied().unwrap_or(0) != 1 || cross_bb_vals.contains(&op_dst) {
            return 0;
        }

        let store_matches = match (&target, &insts[store_idx]) {
            (
                RmwTarget::Ptr(a1),
                IrInst::StorePtr {
                    addr: a2,
                    val,
                    ty: st_ty,
                    volatile: false,
                },
            ) => *val == op_dst && st_ty == ty && self.same_ptr_addr(*a1, *a2),
            (
                RmwTarget::Slot(s1),
                IrInst::StoreLocal {
                    slot: s2,
                    val,
                    ty: st_ty,
                },
            ) => *val == op_dst && st_ty == ty && s1 == s2,
            _ => false,
        };
        if !store_matches {
            return 0;
        }

        let sf = sz_suf(sz);
        match &insts[op_idx] {
            IrInst::UnOp { op, .. } => {
                let mem_ea = match target {
                    RmwTarget::Ptr(a1) => self.resolve_ptr_ea(fid, a1, "a0", "d0"),
                    RmwTarget::Slot(s1) => self.fmt_bss_ea(self.slot_addr(fid, s1)),
                };
                match op {
                    aun_ir::IrUnOp::Not if matches!(ty, IrType::Bool) => {
                        let _ = writeln!(self.asm, "    bchg #0, {mem_ea}");
                    }
                    aun_ir::IrUnOp::Not => {
                        let _ = writeln!(self.asm, "    not.{sf} {mem_ea}");
                    }
                    aun_ir::IrUnOp::Neg => {
                        let _ = writeln!(self.asm, "    neg.{sf} {mem_ea}");
                    }
                }
                store_idx - ii + 1
            }
            IrInst::BinOp { op, lhs, rhs, .. } => {
                let is_comm = matches!(
                    op,
                    aun_ir::IrBinOp::Add
                        | aun_ir::IrBinOp::BitAnd
                        | aun_ir::IrBinOp::BitOr
                        | aun_ir::IrBinOp::BitXor
                );
                let other = if *lhs == v_ld && *rhs != v_ld {
                    *rhs
                } else if is_comm && *rhs == v_ld && *lhs != v_ld {
                    *lhs
                } else {
                    return 0;
                };
                if let Some(&(c, _)) = self.fn_consts.get(&other) {
                    let mem_ea = match target {
                        RmwTarget::Ptr(a1) => self.resolve_ptr_ea(fid, a1, "a0", "d0"),
                        RmwTarget::Slot(s1) => self.fmt_bss_ea(self.slot_addr(fid, s1)),
                    };
                    let mask = match sz {
                        1 => 0xFFu32,
                        2 => 0xFFFFu32,
                        _ => 0xFFFF_FFFFu32,
                    };
                    let c32 = (c as u32) & mask;
                    match op {
                        aun_ir::IrBinOp::Add if (1..=8).contains(&c32) => {
                            let _ = writeln!(self.asm, "    addq.{sf} #{c32}, {mem_ea}");
                        }
                        aun_ir::IrBinOp::Sub if (1..=8).contains(&c32) => {
                            let _ = writeln!(self.asm, "    subq.{sf} #{c32}, {mem_ea}");
                        }
                        aun_ir::IrBinOp::Add => {
                            let _ = writeln!(self.asm, "    addi.{sf} #${c32:08X}, {mem_ea}");
                        }
                        aun_ir::IrBinOp::Sub => {
                            let _ = writeln!(self.asm, "    subi.{sf} #${c32:08X}, {mem_ea}");
                        }
                        aun_ir::IrBinOp::BitOr if sz == 1 && c32.is_power_of_two() => {
                            let bit = c32.trailing_zeros();
                            let _ = writeln!(self.asm, "    bset #{bit}, {mem_ea}");
                        }
                        aun_ir::IrBinOp::BitOr => {
                            let _ = writeln!(self.asm, "    ori.{sf} #${c32:08X}, {mem_ea}");
                        }
                        aun_ir::IrBinOp::BitAnd if sz == 1 && ((!c32) & 0xFF).is_power_of_two() => {
                            let bit = ((!c32) & 0xFF).trailing_zeros();
                            let _ = writeln!(self.asm, "    bclr #{bit}, {mem_ea}");
                        }
                        aun_ir::IrBinOp::BitAnd => {
                            let _ = writeln!(self.asm, "    andi.{sf} #${c32:08X}, {mem_ea}");
                        }
                        aun_ir::IrBinOp::BitXor if sz == 1 && c32.is_power_of_two() => {
                            let bit = c32.trailing_zeros();
                            let _ = writeln!(self.asm, "    bchg #{bit}, {mem_ea}");
                        }
                        aun_ir::IrBinOp::BitXor => {
                            let _ = writeln!(self.asm, "    eori.{sf} #${c32:08X}, {mem_ea}");
                        }
                        _ => unreachable!(),
                    }
                    return store_idx - ii + 1;
                }
                if let Some(dr) = self.val_reg(other)
                    && !dr.starts_with('a')
                {
                    let mem_ea = match target {
                        RmwTarget::Ptr(a1) => self.resolve_ptr_ea(fid, a1, "a0", "d0"),
                        RmwTarget::Slot(s1) => self.fmt_bss_ea(self.slot_addr(fid, s1)),
                    };
                    let mn = match op {
                        aun_ir::IrBinOp::Add => "add",
                        aun_ir::IrBinOp::Sub => "sub",
                        aun_ir::IrBinOp::BitAnd => "and",
                        aun_ir::IrBinOp::BitOr => "or",
                        aun_ir::IrBinOp::BitXor => "eor",
                        _ => unreachable!(),
                    };
                    let _ = writeln!(self.asm, "    {mn}.{sf} {dr}, {mem_ea}");
                    return store_idx - ii + 1;
                }
                0
            }
            _ => 0,
        }
    }

    /// Fuses non-volatile single-use `LoadPtr`/`LoadLocal` immediately followed by
    /// `StorePtr`/`StoreLocal` into a single 68000 memory-to-memory `move.{b,w,l} ea1, ea2` (#1003).
    pub(super) fn try_emit_mem_to_mem(
        &mut self,
        fid: u32,
        insts: &[IrInst],
        ii: usize,
        emit_end: usize,
        total_uses: &HashMap<ValueId, usize>,
        cross_bb_vals: &HashSet<ValueId>,
    ) -> usize {
        let Some(store_idx) = self.next_non_elided(insts, ii + 1, emit_end) else {
            return 0;
        };
        match (&insts[ii], &insts[store_idx]) {
            (
                IrInst::LoadPtr {
                    dst: v_ld,
                    addr: src_addr,
                    ty,
                    volatile: false,
                },
                IrInst::StorePtr {
                    addr: dst_addr,
                    val,
                    ty: st_ty,
                    volatile: false,
                },
            ) => {
                let sz = type_size(self.program, ty);
                if *val == *v_ld
                    && st_ty == ty
                    && matches!(sz, 1 | 2 | 4)
                    && total_uses.get(v_ld).copied().unwrap_or(0) == 1
                    && !cross_bb_vals.contains(v_ld)
                    && (sz == 1
                        || (self.fn_even_ptrs.contains(src_addr)
                            && self.fn_even_ptrs.contains(dst_addr)))
                {
                    let src_ea = self.resolve_ptr_ea(fid, *src_addr, "a0", "d0");
                    let dst_ea = self.resolve_ptr_ea(fid, *dst_addr, "a1", "d1");
                    let sf = sz_suf(sz);
                    let _ = writeln!(self.asm, "    move.{sf} {src_ea}, {dst_ea}");
                    return store_idx - ii + 1;
                }
            }
            (
                IrInst::LoadLocal {
                    dst: v_ld,
                    slot,
                    ty,
                },
                IrInst::StorePtr {
                    addr: dst_addr,
                    val,
                    ty: st_ty,
                    volatile: false,
                },
            ) if !self.cur_slot_regs.contains_key(slot) => {
                let sz = type_size(self.program, ty);
                if *val == *v_ld
                    && st_ty == ty
                    && matches!(sz, 1 | 2 | 4)
                    && total_uses.get(v_ld).copied().unwrap_or(0) == 1
                    && !cross_bb_vals.contains(v_ld)
                    && (sz == 1
                        || ((self.slot_addr(fid, *slot) & 1) == 0
                            && self.fn_even_ptrs.contains(dst_addr)))
                {
                    let src_ea = self.fmt_bss_ea(self.slot_addr(fid, *slot));
                    let dst_ea = self.resolve_ptr_ea(fid, *dst_addr, "a0", "d0");
                    let sf = sz_suf(sz);
                    let _ = writeln!(self.asm, "    move.{sf} {src_ea}, {dst_ea}");
                    return store_idx - ii + 1;
                }
            }
            (
                IrInst::LoadPtr {
                    dst: v_ld,
                    addr: src_addr,
                    ty,
                    volatile: false,
                },
                IrInst::StoreLocal {
                    slot,
                    val,
                    ty: st_ty,
                },
            ) if !self.cur_slot_regs.contains_key(slot) => {
                let sz = type_size(self.program, ty);
                if *val == *v_ld
                    && st_ty == ty
                    && matches!(sz, 1 | 2 | 4)
                    && total_uses.get(v_ld).copied().unwrap_or(0) == 1
                    && !cross_bb_vals.contains(v_ld)
                    && (sz == 1
                        || (self.fn_even_ptrs.contains(src_addr)
                            && (self.slot_addr(fid, *slot) & 1) == 0))
                {
                    let src_ea = self.resolve_ptr_ea(fid, *src_addr, "a0", "d0");
                    let dst_ea = self.fmt_bss_ea(self.slot_addr(fid, *slot));
                    let sf = sz_suf(sz);
                    let _ = writeln!(self.asm, "    move.{sf} {src_ea}, {dst_ea}");
                    return store_idx - ii + 1;
                }
            }
            _ => {}
        }
        0
    }

    pub(super) fn emit_load_ptr_inst(
        &mut self,
        fid: u32,
        dst: ValueId,
        addr: ValueId,
        ty: &IrType,
        volatile: bool,
    ) {
        let sz = type_size(self.program, ty);
        let dst_r = self.dst_reg(dst);
        let even_ok = self.fn_even_ptrs.contains(&addr)
            && (dst_r.is_some() || (self.val_addr(fid, dst) & 1) == 0);
        if self.cur_folded_index_addrs.contains_key(&addr) {
            let mem_ea = self.resolve_ptr_ea(fid, addr, "a0", "d0");
            if let Some(r) = dst_r {
                if r.starts_with('a') {
                    let _ = writeln!(self.asm, "    movea.l {mem_ea}, {r}");
                } else {
                    let s = sz_suf(sz);
                    let _ = writeln!(self.asm, "    move.{s} {mem_ea}, {r}");
                }
            } else {
                let s = sz_suf(sz);
                let d_ea = self.fmt_bss_ea(self.val_addr(fid, dst));
                let _ = writeln!(self.asm, "    move.{s} {mem_ea}, {d_ea}");
            }
            return;
        }
        let (ptr_reg, disp) = self.resolve_ptr_base_disp(fid, addr);
        if sz == 1 || ((sz == 2 || sz == 4) && (volatile || even_ok)) {
            let mem_ea = Self::fmt_areg_disp(ptr_reg, disp);
            if let Some(r) = dst_r {
                if r.starts_with('a') {
                    let _ = writeln!(self.asm, "    movea.l {mem_ea}, {r}");
                } else {
                    let s = sz_suf(sz);
                    let _ = writeln!(self.asm, "    move.{s} {mem_ea}, {r}");
                }
            } else {
                let s = sz_suf(sz);
                let d_ea = self.fmt_bss_ea(self.val_addr(fid, dst));
                let _ = writeln!(self.asm, "    move.{s} {mem_ea}, {d_ea}");
            }
        } else {
            // Fall back to byte-by-byte copy when alignment is not proven even so
            // odd packed struct / machine fields never trigger a 68000 Address Error trap.
            // Copy through `a0` so live address registers (`a2`/`a3`/`a4`/`a6`) stay intact.
            if disp != 0 {
                let _ = writeln!(self.asm, "    lea {disp}({ptr_reg}), a0");
            } else if ptr_reg != "a0" {
                let _ = writeln!(self.asm, "    movea.l {ptr_reg}, a0");
            }
            let d_ea = self.fmt_bss_ea(self.val_addr(fid, dst));
            let _ = writeln!(self.asm, "    lea {d_ea}, a1");
            for _ in 0..sz {
                let _ = writeln!(self.asm, "    move.b (a0)+, (a1)+");
            }
        }
    }

    pub(super) fn emit_store_ptr_inst(
        &mut self,
        fid: u32,
        addr: ValueId,
        val: ValueId,
        ty: &IrType,
        volatile: bool,
    ) {
        let sz = type_size(self.program, ty);
        let is_const = self.fn_consts.contains_key(&val);
        let even_ok = self.fn_even_ptrs.contains(&addr)
            && (is_const || self.val_reg(val).is_some() || (self.val_addr(fid, val) & 1) == 0);
        if self.cur_folded_index_addrs.contains_key(&addr) {
            let s = sz_suf(sz);
            let mem_ea = self.resolve_ptr_ea(fid, addr, "a0", "d0");
            if !volatile && let Some(&(c, _)) = self.fn_consts.get(&val) {
                let masked = (c as u32)
                    & match sz {
                        1 => 0xFF,
                        2 => 0xFFFF,
                        _ => 0xFFFF_FFFF,
                    };
                if masked == 0 {
                    let _ = writeln!(self.asm, "    clr.{s} {mem_ea}");
                    return;
                }
            }
            let v_ea = self.val_ea(fid, val);
            let _ = writeln!(self.asm, "    move.{s} {v_ea}, {mem_ea}");
            return;
        }
        let (ptr_reg, disp) = self.resolve_ptr_base_disp(fid, addr);
        if sz == 1 || ((sz == 2 || sz == 4) && (volatile || even_ok)) {
            let s = sz_suf(sz);
            let mem_ea = Self::fmt_areg_disp(ptr_reg, disp);
            if !volatile && let Some(&(c, _)) = self.fn_consts.get(&val) {
                let masked = (c as u32)
                    & match sz {
                        1 => 0xFF,
                        2 => 0xFFFF,
                        _ => 0xFFFF_FFFF,
                    };
                if masked == 0 {
                    let _ = writeln!(self.asm, "    clr.{s} {mem_ea}");
                    return;
                }
            }
            let v_ea = self.val_ea(fid, val);
            let _ = writeln!(self.asm, "    move.{s} {v_ea}, {mem_ea}");
        } else {
            // Fall back to byte-by-byte copy when alignment is not proven even to avoid
            // 68000 odd-address word/long Address Error traps.
            if disp != 0 {
                let _ = writeln!(self.asm, "    lea {disp}({ptr_reg}), a0");
            } else if ptr_reg != "a0" {
                let _ = writeln!(self.asm, "    movea.l {ptr_reg}, a0");
            }
            let v_ea = self.fmt_bss_ea(self.val_addr(fid, val));
            let _ = writeln!(self.asm, "    lea {v_ea}, a1");
            for _ in 0..sz {
                let _ = writeln!(self.asm, "    move.b (a1)+, (a0)+");
            }
        }
    }

    pub(super) fn emit_mem_copy(
        &mut self,
        fid: u32,
        dst_addr: ValueId,
        src_addr: ValueId,
        len: u16,
    ) {
        if len == 0 {
            return;
        }
        self.emit_load_ptr("a0", fid, src_addr);
        self.emit_load_ptr("a1", fid, dst_addr);
        if len >= 2
            && self.fn_even_ptrs.contains(&src_addr)
            && self.fn_even_ptrs.contains(&dst_addr)
        {
            let longs = len / 4;
            if longs <= 4 {
                for _ in 0..longs {
                    let _ = writeln!(self.asm, "    move.l (a0)+, (a1)+");
                }
            } else {
                let lbl = self.fresh_lbl("mcpyl");
                let cnt = longs - 1;
                if cnt <= 127 {
                    let _ = writeln!(self.asm, "    moveq #{cnt}, d0");
                } else {
                    let _ = writeln!(self.asm, "    move.w #${cnt:04X}, d0");
                }
                let _ = writeln!(
                    self.asm,
                    "{lbl}:\n    move.l (a0)+, (a1)+\n    dbra d0, {lbl}"
                );
            }
            if (len & 2) != 0 {
                let _ = writeln!(self.asm, "    move.w (a0)+, (a1)+");
            }
            if (len & 1) != 0 {
                let _ = writeln!(self.asm, "    move.b (a0)+, (a1)+");
            }
            return;
        }
        if len <= 4 {
            for _ in 0..len {
                let _ = writeln!(self.asm, "    move.b (a0)+, (a1)+");
            }
        } else {
            let lbl = self.fresh_lbl("mcpy");
            let cnt = len - 1;
            if cnt <= 127 {
                let _ = writeln!(self.asm, "    moveq #{cnt}, d0");
            } else {
                let _ = writeln!(self.asm, "    move.w #${cnt:04X}, d0");
            }
            let _ = writeln!(
                self.asm,
                "{lbl}:\n    move.b (a0)+, (a1)+\n    dbra d0, {lbl}"
            );
        }
    }

    pub(super) fn emit_mem_set(&mut self, fid: u32, dst_addr: ValueId, val: ValueId, len: u16) {
        if len == 0 {
            return;
        }
        let const_byte = self.fn_consts.get(&val).map(|&(c, _)| (c & 0xFF) as u8);
        let is_zero = const_byte == Some(0);
        self.emit_load_ptr("a0", fid, dst_addr);
        if len >= 2
            && self.fn_even_ptrs.contains(&dst_addr)
            && (is_zero || const_byte.is_some() || len >= 8)
        {
            let longs = len / 4;
            if is_zero {
                if longs <= 4 {
                    for _ in 0..longs {
                        let _ = writeln!(self.asm, "    clr.l (a0)+");
                    }
                } else {
                    let lbl = self.fresh_lbl("msetl");
                    let cnt = longs - 1;
                    if cnt <= 127 {
                        let _ = writeln!(self.asm, "    moveq #{cnt}, d0");
                    } else {
                        let _ = writeln!(self.asm, "    move.w #${cnt:04X}, d0");
                    }
                    let _ = writeln!(self.asm, "{lbl}:\n    clr.l (a0)+\n    dbra d0, {lbl}");
                }
                if (len & 2) != 0 {
                    let _ = writeln!(self.asm, "    clr.w (a0)+");
                }
                if (len & 1) != 0 {
                    let _ = writeln!(self.asm, "    clr.b (a0)+");
                }
                return;
            }
            if let Some(b) = const_byte {
                let b32 = u32::from(b);
                let rep = b32 | (b32 << 8) | (b32 << 16) | (b32 << 24);
                self.emit_load_imm32("d1", rep);
            } else {
                let v_ea = self.val_ea(fid, val);
                let _ = writeln!(
                    self.asm,
                    "    move.b {v_ea}, d1\n    move.b d1, d2\n    lsl.w #8, d1\n    move.b d2, d1\n    move.w d1, d2\n    swap d1\n    move.w d2, d1"
                );
            }
            if longs <= 4 {
                for _ in 0..longs {
                    let _ = writeln!(self.asm, "    move.l d1, (a0)+");
                }
            } else {
                let lbl = self.fresh_lbl("msetl");
                let cnt = longs - 1;
                if cnt <= 127 {
                    let _ = writeln!(self.asm, "    moveq #{cnt}, d0");
                } else {
                    let _ = writeln!(self.asm, "    move.w #${cnt:04X}, d0");
                }
                let _ = writeln!(self.asm, "{lbl}:\n    move.l d1, (a0)+\n    dbra d0, {lbl}");
            }
            if (len & 2) != 0 {
                let _ = writeln!(self.asm, "    move.w d1, (a0)+");
            }
            if (len & 1) != 0 {
                let _ = writeln!(self.asm, "    move.b d1, (a0)+");
            }
            return;
        }
        if len <= 4 {
            if is_zero {
                for _ in 0..len {
                    let _ = writeln!(self.asm, "    clr.b (a0)+");
                }
            } else {
                let v_ea = self.val_ea(fid, val);
                let _ = writeln!(self.asm, "    move.b {v_ea}, d1");
                for _ in 0..len {
                    let _ = writeln!(self.asm, "    move.b d1, (a0)+");
                }
            }
        } else {
            let lbl = self.fresh_lbl("mset");
            let cnt = len - 1;
            if !is_zero {
                let v_ea = self.val_ea(fid, val);
                let _ = writeln!(self.asm, "    move.b {v_ea}, d1");
            }
            if cnt <= 127 {
                let _ = writeln!(self.asm, "    moveq #{cnt}, d0");
            } else {
                let _ = writeln!(self.asm, "    move.w #${cnt:04X}, d0");
            }
            if is_zero {
                let _ = writeln!(self.asm, "{lbl}:\n    clr.b (a0)+\n    dbra d0, {lbl}");
            } else {
                let _ = writeln!(self.asm, "{lbl}:\n    move.b d1, (a0)+\n    dbra d0, {lbl}");
            }
        }
    }

    pub(super) fn emit_mem_fill(
        &mut self,
        fid: u32,
        dst_addr: ValueId,
        elem_size: u16,
        count: u16,
    ) {
        if count <= 1 || elem_size == 0 {
            return;
        }
        let total = u32::from(elem_size) * (u32::from(count) - 1);
        let lbl = self.fresh_lbl("mfill");
        self.emit_load_ptr("a0", fid, dst_addr);
        let _ = writeln!(
            self.asm,
            "    movea.l a0, a1\n    adda.l #${:08X}, a1",
            u32::from(elem_size)
        );
        if total <= 65536 {
            let cnt = (total - 1) as u16;
            if cnt <= 127 {
                let _ = writeln!(self.asm, "    moveq #{cnt}, d0");
            } else {
                let _ = writeln!(self.asm, "    move.w #${cnt:04X}, d0");
            }
            let _ = writeln!(
                self.asm,
                "{lbl}:\n    move.b (a0)+, (a1)+\n    dbra d0, {lbl}"
            );
        } else {
            let _ = writeln!(
                self.asm,
                "    move.l #${total:08X}, d0\n{lbl}:\n    move.b (a0)+, (a1)+\n    subq.l #1, d0\n    bne {lbl}"
            );
        }
    }
}
