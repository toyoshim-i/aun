//! Address-independent MIR -> [`VmirFunction`] instruction selection (Phase 4.4.3d).
//!
//! Lowers eligible scalar/pointer/loop/call Aun MIR functions directly to virtual-register
//! [`VmirFunction`] without premature concrete RAM addresses:
//! - Non-escaping 1-byte and 2-byte `LocalSlot`s map directly to persistent [`VReg`]s with
//!   optional `home_slot`s, so values fitting in main + opt-in shadow registers consume **0 bytes**
//!   of *Uchiguri* RAM.
//! - Global addresses stay symbolic (`__aun_vmir_g{gid}`) and constant `FieldAddr`/`IndexAddr`
//!   offsets fold into direct `LoadMem8`/`StoreMem8`/`LoadMem16`/`StoreMem16`.
//! - `Cmp` + `Terminator::Branch` fuses into Z80 flag branches, and countdown `u8` loop latches
//!   fuse directly into `VmirTerm::Djnz`.
//! - Unsupported MIR constructs cleanly return `None` so callers fall back to legacy codegen.

use super::liveness::pack_live_frame_slots;
use super::regalloc::{RegAllocConfig, RegAllocStats};
use super::shadow_bank::{ShadowSwitchStats, allocate_and_switch};
use super::*;
use crate::analysis::{FnAnalysis, z80_sym};
use crate::regalloc::RegLoc;
use aun_ir::*;
use std::collections::{HashMap, HashSet};

/// A fully register-allocated, bank-switched VMIR function with post-regalloc *Uchiguri* frame
/// offsets and exact 16-bit WPO-IPRA clobber mask.
#[derive(Debug, Clone)]
pub struct VmirCompiledFn {
    pub vmir: VmirFunction,
    pub slot_offsets: HashMap<FrameSlotId, u16>,
    pub frame_bytes: u16,
    pub clobber_mask: RegMask,
}

/// Lowers `func` from MIR to VMIR, runs unified allocation + lazy shadow mode switching, and packs
/// surviving live frame slots. Returns `Ok(None)` if `func` uses constructs outside the VMIR subset.
#[allow(clippy::too_many_arguments)]
pub fn compile_mir_fn_via_vmir(
    program: &IrProgram,
    func: &IrFunction,
    fa: &FnAnalysis,
    all_fns: &[FnAnalysis],
    fn_clobbers: &[RegMask],
    cfg: &RegAllocConfig,
    check_bounds: bool,
    check_overflow: bool,
) -> Result<Option<(VmirCompiledFn, RegAllocStats, ShadowSwitchStats)>, String> {
    let can_use_index = cfg.has_index_regs && !(cfg.reserved_ix && cfg.reserved_iy);
    let Some(mut vmir) = lower_mir_to_vmir_with_index(
        program,
        func,
        fa,
        all_fns,
        fn_clobbers,
        check_bounds,
        check_overflow,
        can_use_index,
    ) else {
        return Ok(None);
    };
    let (alloc_stats, switch_stats) = allocate_and_switch(&mut vmir, cfg)?;
    let (slot_offsets, frame_bytes) = pack_live_frame_slots(&vmir);
    let clobber_mask = vmir.clobber_mask;
    Ok(Some((
        VmirCompiledFn {
            vmir,
            slot_offsets,
            frame_bytes,
            clobber_mask,
        },
        alloc_stats,
        switch_stats,
    )))
}

fn is_scalar_1_or_2(program: &IrProgram, ty: &IrType) -> Option<VRegWidth> {
    match ty {
        IrType::Bool | IrType::Int(IntType::U8 | IntType::I8) | IrType::Handle(_) => {
            Some(VRegWidth::W8)
        }
        IrType::Int(IntType::U16 | IntType::I16) | IrType::Ref { .. } => Some(VRegWidth::W16),
        IrType::Enum { .. } => match program.type_size(ty) {
            1 => Some(VRegWidth::W8),
            2 => Some(VRegWidth::W16),
            _ => None,
        },
        _ => None,
    }
}

fn is_signed_int(ty: &IrType) -> bool {
    matches!(ty, IrType::Int(IntType::I8 | IntType::I16))
}

/// Maps a function's WPO-ABI register parameter slot index to its incoming [`PhysLoc`].
fn abi_param_loc(
    program: &IrProgram,
    func: &IrFunction,
    fa: &FnAnalysis,
    param_idx: usize,
) -> Option<PhysLoc> {
    let sz = program.type_size(&func.locals[param_idx].ty);
    if param_idx == 0 {
        return match sz {
            1 => Some(PhysLoc::Reg8(PhysReg8::A)),
            2 => Some(PhysLoc::Reg16(PhysReg16::HL)),
            _ => None,
        };
    }
    if param_idx == 1 && fa.uses_reg_param1 {
        return match sz {
            1 => Some(PhysLoc::Reg8(PhysReg8::E)),
            2 => Some(PhysLoc::Reg16(PhysReg16::DE)),
            _ => None,
        };
    }
    if param_idx == 2 && fa.uses_reg_param2 {
        return match sz {
            1 => Some(PhysLoc::Reg8(PhysReg8::C)),
            2 => Some(PhysLoc::Reg16(PhysReg16::BC)),
            _ => None,
        };
    }
    for &(idx, reg) in &fa.extra_reg_params {
        if idx == param_idx && sz == 1 {
            return Some(match reg {
                RegLoc::B => PhysLoc::Reg8(PhysReg8::B),
                RegLoc::C => PhysLoc::Reg8(PhysReg8::C),
                RegLoc::D => PhysLoc::Reg8(PhysReg8::D),
                RegLoc::E => PhysLoc::Reg8(PhysReg8::E),
                _ => return None,
            });
        }
    }
    None
}

fn abi_ret_loc(program: &IrProgram, ret_ty: &IrType) -> Option<Option<PhysLoc>> {
    if matches!(ret_ty, IrType::Unit | IrType::Never) {
        return Some(None);
    }
    match is_scalar_1_or_2(program, ret_ty)? {
        VRegWidth::W8 => Some(Some(PhysLoc::Reg8(PhysReg8::A))),
        VRegWidth::W16 => Some(Some(PhysLoc::Reg16(PhysReg16::HL))),
    }
}

#[derive(Debug, Clone)]
enum ValBinding {
    VReg(VReg),
    Const8(u8),
    Const16(u16),
    GlobalAddr(u32, i16),
    FrameAddr(FrameSlotId, i16),
    /// Lazy `(ix+d)` / `(iy+d)` struct/array field address (materializes via `Inc16`/`Add16`
    /// if used as a plain pointer value, or folds into `LoadInd*`/`StoreInd*` if dereferenced).
    IndexedPtr(VReg, i8),
}

struct IselCtx<'a> {
    program: &'a IrProgram,
    func: &'a IrFunction,
    all_fns: &'a [FnAnalysis],
    fn_clobbers: &'a [RegMask],
    check_bounds: bool,
    check_overflow: bool,
    can_use_index: bool,
    vmir: VmirFunction,
    /// Non-escaping 1B/2B local slots mapped directly to persistent virtual registers.
    slot_vreg: HashMap<SlotId, VReg>,
    /// Slots written at most once (immutable locals / params) can be read directly without a copy.
    immutable_slots: HashSet<SlotId>,
    /// Escaped or >2B local slots backed by pinned abstract frame slots.
    slot_frame: HashMap<SlotId, FrameSlotId>,
    /// MIR `ValueId` -> current binding (materialized lazily when constant/address).
    vals: HashMap<ValueId, ValBinding>,
    /// MIR `ValueId` -> width (for quick checks).
    val_width: HashMap<ValueId, VRegWidth>,
    /// MIR `BlockId` -> `VBlockId`.
    bb_map: HashMap<BlockId, VBlockId>,
    /// Number of MIR uses per `ValueId` (for branch-compare & djnz fusion).
    use_counts: HashMap<ValueId, usize>,
    /// `ValueId`s whose `LoadLocal` can bind directly to the local's persistent `VReg` with
    /// zero copy because all transitive uses finish within the same block before any
    /// subsequent `StoreLocal` to that slot.
    direct_load_vals: HashSet<ValueId>,
    /// Memory-passed non-escaping parameters `(slot, pinned_frame_slot, vreg)` loaded at `bb0`.
    mem_param_slots: Vec<(SlotId, FrameSlotId, VReg)>,
}

/// Lowers `func` from MIR to an unallocated [`VmirFunction`], returning `None` if `func` uses
/// constructs outside the supported VMIR subset.
pub fn lower_mir_to_vmir(
    program: &IrProgram,
    func: &IrFunction,
    fa: &FnAnalysis,
    all_fns: &[FnAnalysis],
    fn_clobbers: &[RegMask],
    check_bounds: bool,
    check_overflow: bool,
) -> Option<VmirFunction> {
    lower_mir_to_vmir_with_index(
        program,
        func,
        fa,
        all_fns,
        fn_clobbers,
        check_bounds,
        check_overflow,
        true,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn lower_mir_to_vmir_with_index(
    program: &IrProgram,
    func: &IrFunction,
    fa: &FnAnalysis,
    all_fns: &[FnAnalysis],
    fn_clobbers: &[RegMask],
    check_bounds: bool,
    check_overflow: bool,
    can_use_index: bool,
) -> Option<VmirFunction> {
    if func.is_test
        || func.blocks.is_empty()
        || func.interrupt_source.is_some()
        || func.is_reentrant
        || func.is_fixed_abi
        || !func.fixed_abi_stack_params.is_empty()
        || fa.is_abs_i16_leaf
        || fa.ix_in_reg
        || fa.has_ix_static_fast_entry
        || func.name.starts_with("__aun_bcd_")
    {
        return None;
    }

    let ret_loc = abi_ret_loc(program, &func.ret_ty)?;
    let _ = ret_loc;

    let sym = z80_sym(&func.name);
    let mut vmir = VmirFunction::new(func.id, func.name.clone(), sym);

    // Count local slot stores and identify address-taken locals.
    let mut addr_taken: HashSet<SlotId> = HashSet::new();
    let mut store_counts: HashMap<SlotId, usize> = HashMap::new();
    let mut use_counts: HashMap<ValueId, usize> = HashMap::new();
    for bb in &func.blocks {
        for inst in &bb.insts {
            if let IrInst::AddrLocal { slot, .. } = inst {
                addr_taken.insert(*slot);
            }
            if let IrInst::StoreLocal { slot, .. } = inst {
                *store_counts.entry(*slot).or_insert(0) += 1;
            }
            inst.for_each_use(|v| {
                *use_counts.entry(v).or_insert(0) += 1;
            });
        }
        match bb.term {
            Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } => {
                *use_counts.entry(v).or_insert(0) += 1;
            }
            Terminator::Switch(_) => return None,
            _ => {}
        }
    }

    let mut slot_vreg = HashMap::new();
    let mut immutable_slots = HashSet::new();
    let mut slot_frame = HashMap::new();
    let mut mem_param_slots: Vec<(SlotId, FrameSlotId, VReg)> = Vec::new();

    for (idx, local) in func.locals.iter().enumerate() {
        let escaped = addr_taken.contains(&local.id);
        let is_param = idx < func.param_count;
        if is_param {
            let w = is_scalar_1_or_2(program, &local.ty)?;
            if let Some(loc) = abi_param_loc(program, func, fa, idx) {
                if escaped {
                    let fsid = vmir.new_frame_slot(
                        program.type_size(&local.ty).max(1),
                        FrameSlotKind::Local(local.id),
                        local.name.clone(),
                        true,
                    );
                    slot_frame.insert(local.id, fsid);
                    let pv = vmir.new_vreg(match w {
                        VRegWidth::W8 => RegClass::Any8,
                        VRegWidth::W16 => RegClass::Any16,
                    });
                    vmir.entry_params.push((pv, loc));
                    slot_vreg.insert(local.id, pv);
                } else {
                    let home = vmir.new_frame_slot(
                        program.type_size(&local.ty).max(1),
                        FrameSlotKind::Local(local.id),
                        local.name.clone(),
                        false,
                    );
                    let v = vmir.new_vreg(match w {
                        VRegWidth::W8 => RegClass::Any8,
                        VRegWidth::W16 => RegClass::Any16,
                    });
                    vmir.vregs[v.0 as usize].home_slot = Some(home);
                    vmir.entry_params.push((v, loc));
                    slot_vreg.insert(local.id, v);
                    if store_counts.get(&local.id).copied().unwrap_or(0) == 0 {
                        immutable_slots.insert(local.id);
                    }
                }
            } else {
                // Parameter passed via Uchiguri memory parameter slot (e.g. param 1+ of `pub fn`).
                // Pin its frame slot so `uchiguri` exports its exact address in `layout.slot_addrs`.
                let fsid = vmir.new_frame_slot(
                    program.type_size(&local.ty).max(1),
                    FrameSlotKind::Local(local.id),
                    local.name.clone(),
                    true,
                );
                if escaped {
                    slot_frame.insert(local.id, fsid);
                } else {
                    let v = vmir.new_vreg(match w {
                        VRegWidth::W8 => RegClass::Any8,
                        VRegWidth::W16 => RegClass::Any16,
                    });
                    vmir.vregs[v.0 as usize].home_slot = Some(fsid);
                    slot_vreg.insert(local.id, v);
                    mem_param_slots.push((local.id, fsid, v));
                    if store_counts.get(&local.id).copied().unwrap_or(0) == 0 {
                        immutable_slots.insert(local.id);
                    }
                }
            }
        } else if !escaped && let Some(w) = is_scalar_1_or_2(program, &local.ty) {
            let home = vmir.new_frame_slot(
                program.type_size(&local.ty).max(1),
                FrameSlotKind::Local(local.id),
                local.name.clone(),
                false,
            );
            let v = vmir.new_vreg(match w {
                VRegWidth::W8 => RegClass::Any8,
                VRegWidth::W16 => RegClass::Any16,
            });
            vmir.vregs[v.0 as usize].home_slot = Some(home);
            slot_vreg.insert(local.id, v);
            // Immutable if stored only once in entry block 0.
            let stores_in_entry = func.blocks[0]
                .insts
                .iter()
                .filter(|i| matches!(i, IrInst::StoreLocal { slot, .. } if *slot == local.id))
                .count();
            if store_counts.get(&local.id).copied().unwrap_or(0) == 1 && stores_in_entry == 1 {
                immutable_slots.insert(local.id);
            }
        } else {
            let sz = program.type_size(&local.ty).max(1);
            let fsid =
                vmir.new_frame_slot(sz, FrameSlotKind::Local(local.id), local.name.clone(), true);
            slot_frame.insert(local.id, fsid);
        }
    }

    let mut bb_map = HashMap::new();
    for (bi, bb) in func.blocks.iter().enumerate() {
        bb_map.insert(bb.id, VBlockId(bi as u32));
    }

    // Identify `LoadLocal` values whose transitive uses stay in the same block and finish
    // before any later `StoreLocal` to the same slot (enabling zero-copy direct VReg binding).
    let mut def_bb: HashMap<ValueId, usize> = HashMap::new();
    for (bi, bb) in func.blocks.iter().enumerate() {
        for inst in &bb.insts {
            if let Some(d) = inst.dst() {
                def_bb.insert(d, bi);
            }
        }
    }
    let mut used_outside_def_bb: HashSet<ValueId> = HashSet::new();
    for (bi, bb) in func.blocks.iter().enumerate() {
        for inst in &bb.insts {
            inst.for_each_use(|v| {
                if def_bb.get(&v).copied() != Some(bi) {
                    used_outside_def_bb.insert(v);
                }
            });
        }
        match bb.term {
            Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } => {
                if def_bb.get(&v).copied() != Some(bi) {
                    used_outside_def_bb.insert(v);
                }
            }
            _ => {}
        }
    }
    let mut direct_load_vals: HashSet<ValueId> = HashSet::new();
    for bb in &func.blocks {
        let mut last_use: HashMap<ValueId, usize> = HashMap::new();
        for (ii, inst) in bb.insts.iter().enumerate() {
            inst.for_each_use(|v| {
                last_use.insert(v, ii);
            });
        }
        match bb.term {
            Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } => {
                last_use.insert(v, bb.insts.len());
            }
            _ => {}
        }
        // Propagate transitive last-use back through lazy/zero-copy bindings (`FieldAddr`,
        // `IndexAddr`, same-width `Cast`) so a derived `IndexedPtr` never outlives a later store.
        let mut trans_outside = used_outside_def_bb.clone();
        for inst in bb.insts.iter().rev() {
            match inst {
                IrInst::FieldAddr { dst, base, .. }
                | IrInst::IndexAddr { dst, base, .. }
                | IrInst::Cast { dst, val: base, .. } => {
                    if trans_outside.contains(dst) {
                        trans_outside.insert(*base);
                    }
                    if let Some(&du) = last_use.get(dst) {
                        let entry = last_use.entry(*base).or_insert(du);
                        if du > *entry {
                            *entry = du;
                        }
                    }
                }
                _ => {}
            }
        }
        let mut slot_stores: HashMap<SlotId, Vec<usize>> = HashMap::new();
        for (ii, inst) in bb.insts.iter().enumerate() {
            if let IrInst::StoreLocal { slot, .. } = inst {
                slot_stores.entry(*slot).or_default().push(ii);
            }
        }
        for (ii, inst) in bb.insts.iter().enumerate() {
            if let IrInst::LoadLocal { dst, slot, .. } = inst
                && slot_vreg.contains_key(slot)
                && !slot_frame.contains_key(slot)
                && !trans_outside.contains(dst)
            {
                let lu = last_use.get(dst).copied().unwrap_or(ii);
                let overwritten_before_lu = slot_stores
                    .get(slot)
                    .is_some_and(|st| st.iter().any(|&si| si > ii && si < lu));
                if !overwritten_before_lu {
                    direct_load_vals.insert(*dst);
                }
            }
        }
    }

    let mut ctx = IselCtx {
        program,
        func,
        all_fns,
        fn_clobbers,
        check_bounds,
        check_overflow,
        can_use_index,
        vmir,
        slot_vreg,
        immutable_slots,
        slot_frame,
        vals: HashMap::new(),
        val_width: HashMap::new(),
        bb_map,
        use_counts,
        direct_load_vals,
        mem_param_slots,
    };

    ctx.lower_all_blocks()?;
    Some(ctx.vmir)
}

impl<'a> IselCtx<'a> {
    fn global_sym(&self, gid: u32, offset: i16) -> SymExpr {
        let g = &self.program.globals[gid as usize];
        let name = if g.in_rom || g.is_extern {
            g.name.clone()
        } else {
            format!("__aun_vmir_g{gid}")
        };
        if offset == 0 {
            SymExpr::Sym(name)
        } else {
            SymExpr::SymOffset(name, offset)
        }
    }

    fn materialize_vreg(&mut self, vid: ValueId, insts: &mut Vec<VmirInst>) -> Option<VReg> {
        let binding = self.vals.get(&vid)?.clone();
        match binding {
            ValBinding::VReg(v) => Some(v),
            ValBinding::Const8(b) => {
                let dst = self.vmir.new_vreg(RegClass::Any8);
                insts.push(VmirInst::Const8 { dst, val: b });
                Some(dst)
            }
            ValBinding::Const16(w) => {
                let dst = self.vmir.new_vreg(RegClass::Any16);
                insts.push(VmirInst::Const16 {
                    dst,
                    val: SymExpr::Addr(w),
                });
                Some(dst)
            }
            ValBinding::GlobalAddr(gid, off) => {
                let dst = self.vmir.new_vreg(RegClass::Any16);
                let sym = self.global_sym(gid, off);
                insts.push(VmirInst::Const16 { dst, val: sym });
                Some(dst)
            }
            ValBinding::FrameAddr(sid, off) => {
                let dst = self.vmir.new_vreg(RegClass::Any16);
                insts.push(VmirInst::FrameAddr {
                    dst,
                    slot: sid,
                    offset: off,
                });
                Some(dst)
            }
            ValBinding::IndexedPtr(base, disp) => {
                let off = u16::try_from(disp).ok()?;
                Some(self.emit_ptr_add_const(base, off, insts))
            }
        }
    }

    fn emit_ptr_add_const(&mut self, base: VReg, off: u16, insts: &mut Vec<VmirInst>) -> VReg {
        if off == 0 {
            return base;
        }
        if off <= 3 {
            let mut cur = base;
            for _ in 0..off {
                let next = self.vmir.new_vreg(RegClass::Any16);
                insts.push(VmirInst::Inc16 {
                    dst: next,
                    src: cur,
                });
                cur = next;
            }
            cur
        } else {
            let c = self.vmir.new_vreg(RegClass::BcDe16);
            insts.push(VmirInst::Const16 {
                dst: c,
                val: SymExpr::Addr(off),
            });
            let out = self.vmir.new_vreg(RegClass::Ptr16);
            insts.push(VmirInst::Add16 {
                dst: out,
                lhs: base,
                rhs: c,
            });
            out
        }
    }

    fn const_u8_in_bb(&self, bb: &BasicBlock, vid: ValueId) -> Option<u8> {
        if let Some(ValBinding::Const8(b)) = self.vals.get(&vid) {
            return Some(*b);
        }
        bb.insts.iter().find_map(|i| match i {
            IrInst::ConstInt {
                dst,
                ty: IrType::Int(IntType::U8 | IntType::I8),
                val,
            } if *dst == vid => Some(*val as u8),
            _ => None,
        })
    }

    fn materialize_acc8(&mut self, vid: ValueId, insts: &mut Vec<VmirInst>) -> Option<VReg> {
        let binding = self.vals.get(&vid)?.clone();
        match binding {
            ValBinding::Const8(b) => {
                let dst = self.vmir.new_vreg(RegClass::Acc8);
                insts.push(VmirInst::Const8 { dst, val: b });
                Some(dst)
            }
            ValBinding::VReg(v) => {
                let acc = self.vmir.new_vreg(RegClass::Acc8);
                insts.push(VmirInst::Mov8 { dst: acc, src: v });
                Some(acc)
            }
            _ => None,
        }
    }

    fn materialize_vop8(&mut self, vid: ValueId) -> Option<VOp8> {
        let binding = self.vals.get(&vid)?.clone();
        match binding {
            ValBinding::Const8(b) => Some(VOp8::Imm(b)),
            ValBinding::VReg(v) => Some(VOp8::VReg(v)),
            _ => None,
        }
    }

    fn lower_all_blocks(&mut self) -> Option<()> {
        // Initialize any escaped register entry parameters into their pinned frame slots and load
        // any Uchiguri memory-passed parameters into their persistent VRegs at bb0 start.
        let mut entry_prefix: Vec<VmirInst> = Vec::new();
        for local in self.func.locals.iter().take(self.func.param_count) {
            if let Some(&fsid) = self.slot_frame.get(&local.id)
                && let Some(&pv) = self.slot_vreg.get(&local.id)
            {
                match self.vmir.vregs[pv.0 as usize].width {
                    VRegWidth::W8 => {
                        let a = self.vmir.new_vreg(RegClass::Acc8);
                        entry_prefix.push(VmirInst::Mov8 { dst: a, src: pv });
                        entry_prefix.push(VmirInst::StoreFrame8 {
                            slot: fsid,
                            offset: 0,
                            src: a,
                        });
                    }
                    VRegWidth::W16 => {
                        entry_prefix.push(VmirInst::StoreFrame16 {
                            slot: fsid,
                            offset: 0,
                            src: pv,
                        });
                    }
                }
            }
        }
        let mem_params = std::mem::take(&mut self.mem_param_slots);
        for (_, fsid, v) in mem_params {
            match self.vmir.vregs[v.0 as usize].width {
                VRegWidth::W8 => {
                    let a = self.vmir.new_vreg(RegClass::Acc8);
                    entry_prefix.push(VmirInst::LoadFrame8 {
                        dst: a,
                        slot: fsid,
                        offset: 0,
                    });
                    entry_prefix.push(VmirInst::Mov8 { dst: v, src: a });
                }
                VRegWidth::W16 => {
                    entry_prefix.push(VmirInst::LoadFrame16 {
                        dst: v,
                        slot: fsid,
                        offset: 0,
                    });
                }
            }
        }

        // Visit reachable blocks in RPO order so dominating SSA ValueIds are always lowered
        // before their cross-block uses, while preserving block layout order (`blocks[0]` entry).
        let mir_cfg = aun_ir::cfg::Cfg::build(self.func);
        let n_blocks = self.func.blocks.len();
        let mut lowered: Vec<Option<VmirBlock>> = vec![None; n_blocks];

        for &bi in mir_cfg.rpo_indices() {
            let bb = &self.func.blocks[bi];
            let vbid = self.bb_map[&bb.id];
            let mut insts = if bi == 0 {
                std::mem::take(&mut entry_prefix)
            } else {
                Vec::new()
            };

            let fused_branch_cmp = self.detect_fused_branch_cmp(bb);
            let fused_djnz = self.detect_fused_djnz(bb);
            let skip_indices: HashSet<usize> = match &fused_djnz {
                Some(dj) => dj.skip_insts.iter().copied().collect(),
                None => match &fused_branch_cmp {
                    Some(fc) => {
                        let mut s = HashSet::new();
                        s.insert(fc.cmp_idx);
                        if let Some(ai) = fc.bit_and_idx {
                            s.insert(ai);
                        }
                        s
                    }
                    None => HashSet::new(),
                },
            };

            for (ii, inst) in bb.insts.iter().enumerate() {
                if skip_indices.contains(&ii) {
                    continue;
                }
                self.lower_inst(inst, &mut insts)?;
            }

            let term = if let Some(dj) = fused_djnz {
                let sv = self.slot_vreg[&dj.slot];
                VmirTerm::Djnz {
                    counter_in: sv,
                    counter_out: sv,
                    target: self.bb_map[&dj.target_bb],
                    fallthrough: self.bb_map[&dj.fallthrough_bb],
                }
            } else if let Some(fc) = fused_branch_cmp {
                if let Some((val, bit, cond)) = fc.bit_test {
                    let vx = self.materialize_vreg(val, &mut insts)?;
                    insts.push(VmirInst::Bit {
                        bit,
                        target: VOp8::VReg(vx),
                    });
                    VmirTerm::CondJump {
                        cond,
                        then_bb: self.bb_map[&fc.then_bb],
                        else_bb: self.bb_map[&fc.else_bb],
                    }
                } else {
                    self.emit_fused_branch_cmp(
                        &bb.insts[fc.cmp_idx],
                        fc.then_bb,
                        fc.else_bb,
                        &mut insts,
                    )?
                }
            } else {
                self.lower_terminator(&bb.term, &mut insts)?
            };

            lowered[bi] = Some(VmirBlock {
                id: vbid,
                label: None,
                insts,
                term,
            });
        }

        self.vmir.blocks = lowered.into_iter().flatten().collect();
        Some(())
    }

    fn detect_fused_branch_cmp(&self, bb: &BasicBlock) -> Option<FusedBranchCmp> {
        let Terminator::Branch {
            cond,
            then_bb,
            else_bb,
        } = bb.term
        else {
            return None;
        };
        if self.use_counts.get(&cond).copied().unwrap_or(0) != 1 {
            return None;
        }
        // Only fuse if the compare is the last non-const instruction before the terminator
        // (so no intervening instruction overwrites Z80 flags!).
        for (ii, inst) in bb.insts.iter().enumerate().rev() {
            match inst {
                IrInst::ConstInt { .. } | IrInst::ConstBool { .. } => continue,
                IrInst::BinOp {
                    dst,
                    op:
                        op @ (IrBinOp::Eq
                        | IrBinOp::Ne
                        | IrBinOp::Lt
                        | IrBinOp::Le
                        | IrBinOp::Gt
                        | IrBinOp::Ge),
                    ty,
                    lhs,
                    rhs,
                    ..
                } if *dst == cond => {
                    // Detect `(x & (1 << k)) != 0` / `== 0` (and unsigned `> 0` / `<= 0`) -> `bit k, r`.
                    let mut bit_and_idx = None;
                    let mut bit_test = None;
                    if matches!(ty, IrType::Int(IntType::U8 | IntType::I8)) {
                        let zero_test = match op {
                            IrBinOp::Ne if self.const_u8_in_bb(bb, *rhs) == Some(0) => {
                                Some((*lhs, Cond::NZ))
                            }
                            IrBinOp::Eq if self.const_u8_in_bb(bb, *rhs) == Some(0) => {
                                Some((*lhs, Cond::Z))
                            }
                            IrBinOp::Gt
                                if !is_signed_int(ty)
                                    && self.const_u8_in_bb(bb, *rhs) == Some(0) =>
                            {
                                Some((*lhs, Cond::NZ))
                            }
                            IrBinOp::Le
                                if !is_signed_int(ty)
                                    && self.const_u8_in_bb(bb, *rhs) == Some(0) =>
                            {
                                Some((*lhs, Cond::Z))
                            }
                            _ => None,
                        };
                        if let Some((and_v, bcond)) = zero_test
                            && self.use_counts.get(&and_v).copied().unwrap_or(0) == 1
                        {
                            for (ai, ainst) in bb.insts[..ii].iter().enumerate().rev() {
                                if let IrInst::BinOp {
                                    dst: ad,
                                    op: IrBinOp::BitAnd,
                                    ty: IrType::Int(IntType::U8 | IntType::I8),
                                    lhs: al,
                                    rhs: ar,
                                    ..
                                } = ainst
                                    && *ad == and_v
                                {
                                    let mask_hit = match (
                                        self.const_u8_in_bb(bb, *al),
                                        self.const_u8_in_bb(bb, *ar),
                                    ) {
                                        (_, Some(m)) if m.is_power_of_two() => {
                                            Some((*al, m.trailing_zeros() as u8))
                                        }
                                        (Some(m), _) if m.is_power_of_two() => {
                                            Some((*ar, m.trailing_zeros() as u8))
                                        }
                                        _ => None,
                                    };
                                    if let Some((xval, bit)) = mask_hit {
                                        bit_and_idx = Some(ai);
                                        bit_test = Some((xval, bit, bcond));
                                    }
                                    break;
                                }
                            }
                        }
                    }
                    return Some(FusedBranchCmp {
                        cmp_idx: ii,
                        bit_and_idx,
                        bit_test,
                        then_bb,
                        else_bb,
                    });
                }
                _ => return None,
            }
        }
        None
    }

    /// Detects the canonical `u8` countdown loop latch (`cnt = cnt - 1; branch(cnt != 0)`),
    /// returning the instructions to fuse directly into `VmirTerm::Djnz`.
    fn detect_fused_djnz(&self, bb: &BasicBlock) -> Option<FusedDjnz> {
        let Terminator::Branch {
            cond,
            then_bb,
            else_bb,
        } = bb.term
        else {
            return None;
        };
        if self.use_counts.get(&cond).copied().unwrap_or(0) != 1 {
            return None;
        }
        // Scan backward from end of block: Cmp -> StoreLocal -> BinOp(Sub 1 / Add -1) -> LoadLocal.
        let n = bb.insts.len();
        if n < 4 {
            return None;
        }
        let cmp_idx = n - 1;
        let IrInst::BinOp {
            dst: cmp_dst,
            op: cmp_op,
            ty: cmp_ty,
            lhs: cmp_lhs,
            rhs: cmp_rhs,
            ..
        } = &bb.insts[cmp_idx]
        else {
            return None;
        };
        if *cmp_dst != cond || !matches!(cmp_ty, IrType::Int(IntType::U8)) {
            return None;
        }
        let is_zero = |vid: ValueId| -> bool {
            matches!(self.vals.get(&vid), Some(ValBinding::Const8(0)))
                || bb
                    .insts
                    .iter()
                    .any(|i| matches!(i, IrInst::ConstInt { dst, val: 0, .. } if *dst == vid))
        };
        let (cmp_val, target_bb, fallthrough_bb) = match cmp_op {
            IrBinOp::Ne if is_zero(*cmp_rhs) => (*cmp_lhs, then_bb, else_bb),
            IrBinOp::Gt if is_zero(*cmp_rhs) => (*cmp_lhs, then_bb, else_bb),
            IrBinOp::Eq if is_zero(*cmp_rhs) => (*cmp_lhs, else_bb, then_bb),
            _ => return None,
        };
        // Accept either direct `dec_val` in `Cmp` OR an immediate reload `cmp_val = LoadLocal(slot)`
        // right after `StoreLocal(slot, dec_val)`.
        let mut search_end = cmp_idx;
        let mut reload_idx: Option<usize> = None;
        let mut expected_slot: Option<SlotId> = None;
        let mut dec_val = cmp_val;
        for ii in (0..cmp_idx).rev() {
            match &bb.insts[ii] {
                IrInst::ConstInt { .. } => continue,
                IrInst::LoadLocal { dst, slot, ty }
                    if *dst == cmp_val
                        && matches!(ty, IrType::Int(IntType::U8))
                        && self.use_counts.get(&cmp_val).copied().unwrap_or(0) == 1
                        && self.slot_vreg.contains_key(slot)
                        && !self.slot_frame.contains_key(slot) =>
                {
                    reload_idx = Some(ii);
                    expected_slot = Some(*slot);
                    search_end = ii;
                    break;
                }
                _ => break,
            }
        }
        // Find StoreLocal of `dec_val` right before `search_end` (skipping ConstInt).
        let mut store_idx = None;
        for ii in (0..search_end).rev() {
            match &bb.insts[ii] {
                IrInst::ConstInt { .. } => continue,
                IrInst::StoreLocal { slot, val, ty }
                    if matches!(ty, IrType::Int(IntType::U8))
                        && self.slot_vreg.contains_key(slot)
                        && !self.slot_frame.contains_key(slot)
                        && match expected_slot {
                            Some(es) => *slot == es,
                            None => *val == dec_val,
                        } =>
                {
                    dec_val = *val;
                    store_idx = Some((ii, *slot));
                    break;
                }
                _ => return None,
            }
        }
        let (store_idx, slot) = store_idx?;
        let expected_dec_uses = if reload_idx.is_some() { 1 } else { 2 };
        if self.use_counts.get(&dec_val).copied().unwrap_or(0) != expected_dec_uses {
            return None;
        }
        // Find Sub(load_val, 1) or Add(load_val, 255 / -1) right before `store_idx`.
        let mut dec_idx = None;
        let is_one = |vid: ValueId| -> bool {
            matches!(self.vals.get(&vid), Some(ValBinding::Const8(1)))
                || bb
                    .insts
                    .iter()
                    .any(|i| matches!(i, IrInst::ConstInt { dst, val: 1, .. } if *dst == vid))
        };
        let is_neg_one = |vid: ValueId| -> bool {
            matches!(self.vals.get(&vid), Some(ValBinding::Const8(255)))
                || bb.insts.iter().any(|i| {
                    matches!(i, IrInst::ConstInt { dst, val, .. } if *dst == vid && (*val == -1 || *val == 255))
                })
        };
        for ii in (0..store_idx).rev() {
            match &bb.insts[ii] {
                IrInst::ConstInt { .. } => continue,
                IrInst::BinOp {
                    dst,
                    op,
                    mode,
                    lhs,
                    rhs,
                    ..
                } if *dst == dec_val && (!self.check_overflow || *mode == ArithMode::Wrapping) => {
                    if (*op == IrBinOp::Sub && is_one(*rhs))
                        || (*op == IrBinOp::Add && is_neg_one(*rhs))
                    {
                        dec_idx = Some((ii, *lhs));
                    }
                    break;
                }
                _ => return None,
            }
        }
        let (dec_idx, load_val) = dec_idx?;
        if self.use_counts.get(&load_val).copied().unwrap_or(0) != 1 {
            return None;
        }
        let mut load_idx = None;
        for ii in (0..dec_idx).rev() {
            match &bb.insts[ii] {
                IrInst::ConstInt { .. } => continue,
                IrInst::LoadLocal { dst, slot: ls, .. } if *dst == load_val && *ls == slot => {
                    load_idx = Some(ii);
                    break;
                }
                _ => return None,
            }
        }
        let load_idx = load_idx?;
        let mut skip_insts = vec![load_idx, dec_idx, store_idx, cmp_idx];
        if let Some(ri) = reload_idx {
            skip_insts.push(ri);
        }
        Some(FusedDjnz {
            slot,
            target_bb,
            fallthrough_bb,
            skip_insts,
        })
    }

    fn emit_fused_branch_cmp(
        &mut self,
        cmp_inst: &IrInst,
        then_bb: BlockId,
        else_bb: BlockId,
        insts: &mut Vec<VmirInst>,
    ) -> Option<VmirTerm> {
        let IrInst::BinOp {
            op,
            ref ty,
            lhs,
            rhs,
            ..
        } = *cmp_inst
        else {
            return None;
        };
        let w = is_scalar_1_or_2(self.program, ty)?;
        let signed = is_signed_int(ty);
        if signed && w == VRegWidth::W16 && !matches!(op, IrBinOp::Eq | IrBinOp::Ne) {
            return None;
        }
        let v_then = self.bb_map[&then_bb];
        let v_else = self.bb_map[&else_bb];

        match w {
            VRegWidth::W8 => {
                // Fast signed zero-sign tests: `x < 0` / `x >= 0` -> `bit 7, r` (2B, 8T, no A!).
                if signed
                    && matches!(op, IrBinOp::Lt | IrBinOp::Ge)
                    && matches!(self.vals.get(&rhs), Some(ValBinding::Const8(0)))
                {
                    let vx = self.materialize_vreg(lhs, insts)?;
                    insts.push(VmirInst::Bit {
                        bit: 7,
                        target: VOp8::VReg(vx),
                    });
                    let cond = if op == IrBinOp::Lt { Cond::NZ } else { Cond::Z };
                    return Some(VmirTerm::CondJump {
                        cond,
                        then_bb: v_then,
                        else_bb: v_else,
                    });
                }
                // Signed 8-bit ordered comparison: `(a ^ 0x80) <u (b ^ 0x80)`.
                if signed && !matches!(op, IrBinOp::Eq | IrBinOp::Ne) {
                    let (a_val, b_val, cond) = match op {
                        IrBinOp::Lt => (lhs, rhs, Cond::C),
                        IrBinOp::Ge => (lhs, rhs, Cond::NC),
                        IrBinOp::Gt => (rhs, lhs, Cond::C),
                        IrBinOp::Le => (rhs, lhs, Cond::NC),
                        _ => unreachable!(),
                    };
                    let b_op = match self.vals.get(&b_val)?.clone() {
                        ValBinding::Const8(k) => VOp8::Imm(k ^ 0x80),
                        ValBinding::VReg(_) => {
                            let ba = self.materialize_acc8(b_val, insts)?;
                            let bx = self.vmir.new_vreg(RegClass::Acc8);
                            insts.push(VmirInst::Alu8 {
                                op: AluOp8::Xor,
                                dst: Some(bx),
                                lhs: ba,
                                rhs: VOp8::Imm(0x80),
                            });
                            let bg = self.vmir.new_vreg(RegClass::Gpr8);
                            insts.push(VmirInst::Mov8 { dst: bg, src: bx });
                            VOp8::VReg(bg)
                        }
                        _ => return None,
                    };
                    let aa = self.materialize_acc8(a_val, insts)?;
                    let ax = self.vmir.new_vreg(RegClass::Acc8);
                    insts.push(VmirInst::Alu8 {
                        op: AluOp8::Xor,
                        dst: Some(ax),
                        lhs: aa,
                        rhs: VOp8::Imm(0x80),
                    });
                    insts.push(VmirInst::Alu8 {
                        op: AluOp8::Cp,
                        dst: None,
                        lhs: ax,
                        rhs: b_op,
                    });
                    return Some(VmirTerm::CondJump {
                        cond,
                        then_bb: v_then,
                        else_bb: v_else,
                    });
                }
                // Fast zero-test: `x == 0`, `x != 0`, and unsigned `x > 0`, `x <= 0` -> `or a` (1B, 4T).
                if (matches!(op, IrBinOp::Eq | IrBinOp::Ne)
                    || (!signed && matches!(op, IrBinOp::Gt | IrBinOp::Le)))
                    && matches!(self.vals.get(&rhs), Some(ValBinding::Const8(0)))
                {
                    let a = self.materialize_acc8(lhs, insts)?;
                    insts.push(VmirInst::Alu8 {
                        op: AluOp8::Or,
                        dst: None,
                        lhs: a,
                        rhs: VOp8::VReg(a),
                    });
                    let cond = match op {
                        IrBinOp::Eq | IrBinOp::Le => Cond::Z,
                        IrBinOp::Ne | IrBinOp::Gt => Cond::NZ,
                        _ => unreachable!(),
                    };
                    return Some(VmirTerm::CondJump {
                        cond,
                        then_bb: v_then,
                        else_bb: v_else,
                    });
                }
                let (a_val, b_val, cond) = match op {
                    IrBinOp::Eq => (lhs, rhs, Cond::Z),
                    IrBinOp::Ne => (lhs, rhs, Cond::NZ),
                    IrBinOp::Lt => (lhs, rhs, Cond::C),
                    IrBinOp::Ge => (lhs, rhs, Cond::NC),
                    IrBinOp::Gt => (rhs, lhs, Cond::C),
                    IrBinOp::Le => (rhs, lhs, Cond::NC),
                    _ => return None,
                };
                let a = self.materialize_acc8(a_val, insts)?;
                let b = self.materialize_vop8(b_val)?;
                insts.push(VmirInst::Alu8 {
                    op: AluOp8::Cp,
                    dst: None,
                    lhs: a,
                    rhs: b,
                });
                Some(VmirTerm::CondJump {
                    cond,
                    then_bb: v_then,
                    else_bb: v_else,
                })
            }
            VRegWidth::W16 => {
                let (a_val, b_val, cond) = match op {
                    IrBinOp::Eq => (lhs, rhs, Cond::Z),
                    IrBinOp::Ne => (lhs, rhs, Cond::NZ),
                    IrBinOp::Lt => (lhs, rhs, Cond::C),
                    IrBinOp::Ge => (lhs, rhs, Cond::NC),
                    IrBinOp::Gt => (rhs, lhs, Cond::C),
                    IrBinOp::Le => (rhs, lhs, Cond::NC),
                    _ => return None,
                };
                let vl = self.materialize_vreg(a_val, insts)?;
                let vr = self.materialize_vreg(b_val, insts)?;
                let dst = self.vmir.new_vreg(RegClass::Hl16);
                insts.push(VmirInst::ClearCarry);
                insts.push(VmirInst::SbcHl {
                    dst,
                    lhs: vl,
                    rhs: vr,
                });
                Some(VmirTerm::CondJump {
                    cond,
                    then_bb: v_then,
                    else_bb: v_else,
                })
            }
        }
    }

    fn lower_inst(&mut self, inst: &IrInst, insts: &mut Vec<VmirInst>) -> Option<()> {
        match inst {
            IrInst::ConstInt { dst, ty, val } => {
                let w = is_scalar_1_or_2(self.program, ty)?;
                self.val_width.insert(*dst, w);
                match w {
                    VRegWidth::W8 => {
                        self.vals.insert(*dst, ValBinding::Const8(*val as u8));
                    }
                    VRegWidth::W16 => {
                        self.vals.insert(*dst, ValBinding::Const16(*val as u16));
                    }
                }
                Some(())
            }
            IrInst::ConstBool { dst, val } => {
                self.val_width.insert(*dst, VRegWidth::W8);
                self.vals.insert(*dst, ValBinding::Const8(u8::from(*val)));
                Some(())
            }
            IrInst::AddrLocal { dst, slot } => {
                let &sid = self.slot_frame.get(slot)?;
                self.val_width.insert(*dst, VRegWidth::W16);
                self.vals.insert(*dst, ValBinding::FrameAddr(sid, 0));
                Some(())
            }
            IrInst::AddrGlobal { dst, global } => {
                self.val_width.insert(*dst, VRegWidth::W16);
                self.vals.insert(*dst, ValBinding::GlobalAddr(*global, 0));
                Some(())
            }
            IrInst::LoadLocal { dst, slot, ty } => {
                let w = is_scalar_1_or_2(self.program, ty)?;
                self.val_width.insert(*dst, w);
                if let Some(&fsid) = self.slot_frame.get(slot) {
                    let v = match w {
                        VRegWidth::W8 => {
                            let a = self.vmir.new_vreg(RegClass::Acc8);
                            insts.push(VmirInst::LoadFrame8 {
                                dst: a,
                                slot: fsid,
                                offset: 0,
                            });
                            let out = self.vmir.new_vreg(RegClass::Any8);
                            insts.push(VmirInst::Mov8 { dst: out, src: a });
                            out
                        }
                        VRegWidth::W16 => {
                            let r = self.vmir.new_vreg(RegClass::Any16);
                            insts.push(VmirInst::LoadFrame16 {
                                dst: r,
                                slot: fsid,
                                offset: 0,
                            });
                            r
                        }
                    };
                    self.vals.insert(*dst, ValBinding::VReg(v));
                } else {
                    let sv = *self.slot_vreg.get(slot)?;
                    if self.immutable_slots.contains(slot) || self.direct_load_vals.contains(dst) {
                        self.vals.insert(*dst, ValBinding::VReg(sv));
                    } else {
                        let tmp = self.vmir.new_vreg(match w {
                            VRegWidth::W8 => RegClass::Any8,
                            VRegWidth::W16 => RegClass::Any16,
                        });
                        match w {
                            VRegWidth::W8 => insts.push(VmirInst::Mov8 { dst: tmp, src: sv }),
                            VRegWidth::W16 => insts.push(VmirInst::Mov16 { dst: tmp, src: sv }),
                        }
                        self.vals.insert(*dst, ValBinding::VReg(tmp));
                    }
                }
                Some(())
            }
            IrInst::StoreLocal { slot, val, ty } => {
                let w = is_scalar_1_or_2(self.program, ty)?;
                if let Some(&fsid) = self.slot_frame.get(slot) {
                    match w {
                        VRegWidth::W8 => {
                            let a = self.materialize_acc8(*val, insts)?;
                            insts.push(VmirInst::StoreFrame8 {
                                slot: fsid,
                                offset: 0,
                                src: a,
                            });
                        }
                        VRegWidth::W16 => {
                            let r = self.materialize_vreg(*val, insts)?;
                            insts.push(VmirInst::StoreFrame16 {
                                slot: fsid,
                                offset: 0,
                                src: r,
                            });
                        }
                    }
                } else {
                    let sv = *self.slot_vreg.get(slot)?;
                    match self.vals.get(val)?.clone() {
                        ValBinding::Const8(b) if w == VRegWidth::W8 => {
                            insts.push(VmirInst::Const8 { dst: sv, val: b });
                        }
                        ValBinding::Const16(c) if w == VRegWidth::W16 => {
                            insts.push(VmirInst::Const16 {
                                dst: sv,
                                val: SymExpr::Addr(c),
                            });
                        }
                        ValBinding::GlobalAddr(gid, off) if w == VRegWidth::W16 => {
                            let sym = self.global_sym(gid, off);
                            insts.push(VmirInst::Const16 { dst: sv, val: sym });
                        }
                        ValBinding::FrameAddr(sid, off) if w == VRegWidth::W16 => {
                            insts.push(VmirInst::FrameAddr {
                                dst: sv,
                                slot: sid,
                                offset: off,
                            });
                        }
                        _ => {
                            let v = self.materialize_vreg(*val, insts)?;
                            match w {
                                VRegWidth::W8 => insts.push(VmirInst::Mov8 { dst: sv, src: v }),
                                VRegWidth::W16 => insts.push(VmirInst::Mov16 { dst: sv, src: v }),
                            }
                        }
                    }
                }
                Some(())
            }
            IrInst::FieldAddr {
                dst,
                base,
                byte_offset,
            } => {
                self.val_width.insert(*dst, VRegWidth::W16);
                let delta = i16::try_from(*byte_offset).ok()?;
                match self.vals.get(base)?.clone() {
                    ValBinding::GlobalAddr(gid, off) => {
                        let sum = off.checked_add(delta)?;
                        self.vals.insert(*dst, ValBinding::GlobalAddr(gid, sum));
                        return Some(());
                    }
                    ValBinding::FrameAddr(sid, off) => {
                        let sum = off.checked_add(delta)?;
                        self.vals.insert(*dst, ValBinding::FrameAddr(sid, sum));
                        return Some(());
                    }
                    ValBinding::IndexedPtr(ib, off) => {
                        if let Ok(d8) = i8::try_from(*byte_offset)
                            && let Some(sum) = off.checked_add(d8)
                            && sum > 0
                        {
                            self.vals.insert(*dst, ValBinding::IndexedPtr(ib, sum));
                            return Some(());
                        }
                    }
                    _ => {}
                }
                let vb = self.materialize_vreg(*base, insts)?;
                if *byte_offset == 0 {
                    self.vals.insert(*dst, ValBinding::VReg(vb));
                } else if self.can_use_index && *byte_offset <= 127 {
                    self.vals
                        .insert(*dst, ValBinding::IndexedPtr(vb, *byte_offset as i8));
                } else {
                    let out = self.emit_ptr_add_const(vb, *byte_offset, insts);
                    self.vals.insert(*dst, ValBinding::VReg(out));
                }
                Some(())
            }
            IrInst::IndexAddr {
                dst,
                base,
                index,
                elem_size,
                len,
                ..
            } => {
                if self.check_bounds && *len > 0 {
                    return None;
                }
                self.val_width.insert(*dst, VRegWidth::W16);
                // Constant index folding into GlobalAddr / FrameAddr / IndexedPtr / Inc16!
                let const_idx = match self.vals.get(index) {
                    Some(ValBinding::Const8(b)) => Some(*b as u16),
                    Some(ValBinding::Const16(w)) => Some(*w),
                    _ => None,
                };
                if let Some(k) = const_idx
                    && let Some(byte_off) = k.checked_mul(*elem_size)
                    && let Ok(delta) = i16::try_from(byte_off)
                {
                    match self.vals.get(base)?.clone() {
                        ValBinding::GlobalAddr(gid, off) => {
                            let sum = off.checked_add(delta)?;
                            self.vals.insert(*dst, ValBinding::GlobalAddr(gid, sum));
                            return Some(());
                        }
                        ValBinding::FrameAddr(sid, off) => {
                            let sum = off.checked_add(delta)?;
                            self.vals.insert(*dst, ValBinding::FrameAddr(sid, sum));
                            return Some(());
                        }
                        ValBinding::IndexedPtr(ib, off) => {
                            if let Ok(d8) = i8::try_from(byte_off)
                                && let Some(sum) = off.checked_add(d8)
                                && sum > 0
                            {
                                self.vals.insert(*dst, ValBinding::IndexedPtr(ib, sum));
                                return Some(());
                            }
                        }
                        ValBinding::VReg(vb) => {
                            if byte_off == 0 {
                                self.vals.insert(*dst, ValBinding::VReg(vb));
                            } else if self.can_use_index && byte_off <= 127 {
                                self.vals
                                    .insert(*dst, ValBinding::IndexedPtr(vb, byte_off as i8));
                            } else {
                                let out = self.emit_ptr_add_const(vb, byte_off, insts);
                                self.vals.insert(*dst, ValBinding::VReg(out));
                            }
                            return Some(());
                        }
                        _ => {}
                    }
                }
                // Dynamic index: require power-of-2 elem_size (1, 2, 4, 8, 16).
                if *elem_size == 0 || !elem_size.is_power_of_two() || *elem_size > 16 {
                    return None;
                }
                let mut idx16 = match *self.val_width.get(index)? {
                    VRegWidth::W8 => {
                        let lo = self.materialize_vreg(*index, insts)?;
                        let hi = self.vmir.new_vreg(RegClass::Gpr8);
                        insts.push(VmirInst::Const8 { dst: hi, val: 0 });
                        let pair = self.vmir.new_vreg(RegClass::Gpr16);
                        insts.push(VmirInst::PairJoin { dst: pair, hi, lo });
                        pair
                    }
                    VRegWidth::W16 => self.materialize_vreg(*index, insts)?,
                };
                let shifts = elem_size.trailing_zeros();
                for _ in 0..shifts {
                    let next = self.vmir.new_vreg(RegClass::Hl16);
                    insts.push(VmirInst::Add16 {
                        dst: next,
                        lhs: idx16,
                        rhs: idx16,
                    });
                    idx16 = next;
                }
                let vb = self.materialize_vreg(*base, insts)?;
                let out = self.vmir.new_vreg(RegClass::Ptr16);
                insts.push(VmirInst::Add16 {
                    dst: out,
                    lhs: vb,
                    rhs: idx16,
                });
                self.vals.insert(*dst, ValBinding::VReg(out));
                Some(())
            }
            IrInst::LoadPtr {
                dst,
                addr,
                ty,
                volatile,
            } => {
                if *volatile {
                    return None;
                }
                let w = is_scalar_1_or_2(self.program, ty)?;
                self.val_width.insert(*dst, w);
                match self.vals.get(addr)?.clone() {
                    ValBinding::GlobalAddr(gid, off) => {
                        let sym = self.global_sym(gid, off);
                        let res = match w {
                            VRegWidth::W8 => {
                                let a = self.vmir.new_vreg(RegClass::Acc8);
                                insts.push(VmirInst::LoadMem8 { dst: a, addr: sym });
                                let out = self.vmir.new_vreg(RegClass::Any8);
                                insts.push(VmirInst::Mov8 { dst: out, src: a });
                                out
                            }
                            VRegWidth::W16 => {
                                let r = self.vmir.new_vreg(RegClass::Any16);
                                insts.push(VmirInst::LoadMem16 { dst: r, addr: sym });
                                r
                            }
                        };
                        self.vals.insert(*dst, ValBinding::VReg(res));
                        return Some(());
                    }
                    ValBinding::FrameAddr(sid, off) => {
                        let res = match w {
                            VRegWidth::W8 => {
                                let a = self.vmir.new_vreg(RegClass::Acc8);
                                insts.push(VmirInst::LoadFrame8 {
                                    dst: a,
                                    slot: sid,
                                    offset: off,
                                });
                                let out = self.vmir.new_vreg(RegClass::Any8);
                                insts.push(VmirInst::Mov8 { dst: out, src: a });
                                out
                            }
                            VRegWidth::W16 => {
                                let r = self.vmir.new_vreg(RegClass::Any16);
                                insts.push(VmirInst::LoadFrame16 {
                                    dst: r,
                                    slot: sid,
                                    offset: off,
                                });
                                r
                            }
                        };
                        self.vals.insert(*dst, ValBinding::VReg(res));
                        return Some(());
                    }
                    ValBinding::IndexedPtr(ib, disp) => match w {
                        VRegWidth::W8 => {
                            let res = self.vmir.new_vreg(RegClass::Any8);
                            insts.push(VmirInst::LoadInd8 {
                                dst: res,
                                base: ib,
                                disp,
                            });
                            self.vals.insert(*dst, ValBinding::VReg(res));
                            return Some(());
                        }
                        VRegWidth::W16 if disp <= 126 => {
                            let res = self.vmir.new_vreg(RegClass::Gpr16);
                            insts.push(VmirInst::LoadInd16 {
                                dst: res,
                                base: ib,
                                disp,
                            });
                            self.vals.insert(*dst, ValBinding::VReg(res));
                            return Some(());
                        }
                        _ => {}
                    },
                    _ => {}
                }
                let base = self.materialize_vreg(*addr, insts)?;
                match w {
                    VRegWidth::W8 => {
                        // Load through Acc8 so `base` stays `Any16` (`BC`/`DE`/`HL`/`BC'`/`DE'`/`HL'`
                        // all work as 1B stream pointers via `ld a, (bc)` / `ld a, (de)` / `ld a, (hl)`).
                        let a = self.vmir.new_vreg(RegClass::Acc8);
                        insts.push(VmirInst::LoadInd8 {
                            dst: a,
                            base,
                            disp: 0,
                        });
                        let res = self.vmir.new_vreg(RegClass::Any8);
                        insts.push(VmirInst::Mov8 { dst: res, src: a });
                        self.vals.insert(*dst, ValBinding::VReg(res));
                    }
                    VRegWidth::W16 => {
                        let lo = self.vmir.new_vreg(RegClass::Gpr8);
                        insts.push(VmirInst::LoadInd8 {
                            dst: lo,
                            base,
                            disp: 0,
                        });
                        let base1 = self.vmir.new_vreg(RegClass::Ptr16);
                        insts.push(VmirInst::Inc16 {
                            dst: base1,
                            src: base,
                        });
                        let hi = self.vmir.new_vreg(RegClass::Gpr8);
                        insts.push(VmirInst::LoadInd8 {
                            dst: hi,
                            base: base1,
                            disp: 0,
                        });
                        let res = self.vmir.new_vreg(RegClass::Gpr16);
                        insts.push(VmirInst::PairJoin { dst: res, hi, lo });
                        self.vals.insert(*dst, ValBinding::VReg(res));
                    }
                }
                Some(())
            }
            IrInst::StorePtr {
                addr,
                val,
                ty,
                volatile,
            } => {
                if *volatile {
                    return None;
                }
                let w = is_scalar_1_or_2(self.program, ty)?;
                match self.vals.get(addr)?.clone() {
                    ValBinding::GlobalAddr(gid, off) => {
                        let sym = self.global_sym(gid, off);
                        match w {
                            VRegWidth::W8 => {
                                let a = self.materialize_acc8(*val, insts)?;
                                insts.push(VmirInst::StoreMem8 { addr: sym, src: a });
                            }
                            VRegWidth::W16 => {
                                let r = self.materialize_vreg(*val, insts)?;
                                insts.push(VmirInst::StoreMem16 { addr: sym, src: r });
                            }
                        }
                        return Some(());
                    }
                    ValBinding::FrameAddr(sid, off) => {
                        match w {
                            VRegWidth::W8 => {
                                let a = self.materialize_acc8(*val, insts)?;
                                insts.push(VmirInst::StoreFrame8 {
                                    slot: sid,
                                    offset: off,
                                    src: a,
                                });
                            }
                            VRegWidth::W16 => {
                                let r = self.materialize_vreg(*val, insts)?;
                                insts.push(VmirInst::StoreFrame16 {
                                    slot: sid,
                                    offset: off,
                                    src: r,
                                });
                            }
                        }
                        return Some(());
                    }
                    ValBinding::IndexedPtr(ib, disp) => match w {
                        VRegWidth::W8 => {
                            let src = self.materialize_vop8(*val)?;
                            insts.push(VmirInst::StoreInd8 {
                                base: ib,
                                disp,
                                src,
                            });
                            return Some(());
                        }
                        VRegWidth::W16 if disp <= 126 => {
                            let v = self.materialize_vreg(*val, insts)?;
                            insts.push(VmirInst::StoreInd16 {
                                base: ib,
                                disp,
                                src: v,
                            });
                            return Some(());
                        }
                        _ => {}
                    },
                    _ => {}
                }
                let base = self.materialize_vreg(*addr, insts)?;
                match w {
                    VRegWidth::W8 => {
                        // Store non-immediate values through `Acc8` so `base` stays `Any16`
                        // (`ld (bc), a` / `ld (de), a` / `ld (hl), a` in main or shadow banks).
                        let src = match self.vals.get(val) {
                            Some(ValBinding::Const8(b)) => VOp8::Imm(*b),
                            _ => VOp8::VReg(self.materialize_acc8(*val, insts)?),
                        };
                        insts.push(VmirInst::StoreInd8 { base, disp: 0, src });
                    }
                    VRegWidth::W16 => {
                        let v = self.materialize_vreg(*val, insts)?;
                        let hi = self.vmir.new_vreg(RegClass::Gpr8);
                        let lo = self.vmir.new_vreg(RegClass::Gpr8);
                        insts.push(VmirInst::PairSplit { hi, lo, src: v });
                        insts.push(VmirInst::StoreInd8 {
                            base,
                            disp: 0,
                            src: VOp8::VReg(lo),
                        });
                        let base1 = self.vmir.new_vreg(RegClass::Ptr16);
                        insts.push(VmirInst::Inc16 {
                            dst: base1,
                            src: base,
                        });
                        insts.push(VmirInst::StoreInd8 {
                            base: base1,
                            disp: 0,
                            src: VOp8::VReg(hi),
                        });
                    }
                }
                Some(())
            }
            IrInst::BinOp {
                dst,
                op,
                mode,
                ty,
                lhs,
                rhs,
                ..
            } => self.lower_binop(*dst, *op, *mode, ty, *lhs, *rhs, insts),
            IrInst::UnOp {
                dst,
                op,
                mode,
                ty,
                val,
                ..
            } => self.lower_unop(*dst, *op, *mode, ty, *val, insts),
            IrInst::Cast {
                dst,
                val,
                from_ty,
                to_ty,
            } => {
                let fw = is_scalar_1_or_2(self.program, from_ty)?;
                let tw = is_scalar_1_or_2(self.program, to_ty)?;
                self.val_width.insert(*dst, tw);
                match (fw, tw) {
                    (VRegWidth::W8, VRegWidth::W8) | (VRegWidth::W16, VRegWidth::W16) => {
                        let b = self.vals.get(val)?.clone();
                        self.vals.insert(*dst, b);
                    }
                    (VRegWidth::W8, VRegWidth::W16) => {
                        if is_signed_int(from_ty) {
                            return None;
                        }
                        if let Some(ValBinding::Const8(b)) = self.vals.get(val) {
                            self.vals.insert(*dst, ValBinding::Const16(*b as u16));
                            return Some(());
                        }
                        let lo = self.materialize_vreg(*val, insts)?;
                        let hi = self.vmir.new_vreg(RegClass::Gpr8);
                        insts.push(VmirInst::Const8 { dst: hi, val: 0 });
                        let out = self.vmir.new_vreg(RegClass::Gpr16);
                        insts.push(VmirInst::PairJoin { dst: out, hi, lo });
                        self.vals.insert(*dst, ValBinding::VReg(out));
                    }
                    (VRegWidth::W16, VRegWidth::W8) => {
                        if let Some(ValBinding::Const16(w)) = self.vals.get(val) {
                            self.vals.insert(*dst, ValBinding::Const8(*w as u8));
                            return Some(());
                        }
                        let src = self.materialize_vreg(*val, insts)?;
                        let hi = self.vmir.new_vreg(RegClass::Gpr8);
                        let lo = self.vmir.new_vreg(RegClass::Gpr8);
                        insts.push(VmirInst::PairSplit { hi, lo, src });
                        self.vals.insert(*dst, ValBinding::VReg(lo));
                    }
                }
                Some(())
            }
            IrInst::Call {
                dst, func, args, ..
            } => {
                let callee = self.program.functions.get(*func as usize)?;
                let callee_fa = self.all_fns.get(*func as usize)?;
                if callee.is_fixed_abi
                    || !callee.fixed_abi_stack_params.is_empty()
                    || callee_fa.ix_in_reg
                    || callee_fa.has_ix_static_fast_entry
                {
                    return None;
                }
                let mut v_args = Vec::with_capacity(args.len());
                for (pi, &av) in args.iter().enumerate() {
                    let loc = abi_param_loc(self.program, callee, callee_fa, pi)?;
                    let vr = self.materialize_vreg(av, insts)?;
                    v_args.push((vr, loc));
                }
                let mut v_rets = Vec::new();
                if let Some(d) = *dst {
                    let ret_loc = abi_ret_loc(self.program, &callee.ret_ty)??;
                    let rw = is_scalar_1_or_2(self.program, &callee.ret_ty)?;
                    self.val_width.insert(d, rw);
                    let rv = self.vmir.new_vreg(match rw {
                        VRegWidth::W8 => RegClass::Any8,
                        VRegWidth::W16 => RegClass::Any16,
                    });
                    v_rets.push((rv, ret_loc));
                    self.vals.insert(d, ValBinding::VReg(rv));
                }
                let clob = self
                    .fn_clobbers
                    .get(*func as usize)
                    .copied()
                    .unwrap_or(RegMask::ALL);
                insts.push(VmirInst::Call {
                    target: z80_sym(&callee.name),
                    args: v_args,
                    rets: v_rets,
                    clobbers: clob,
                });
                Some(())
            }
            IrInst::PortIn { dst, port } => {
                let p = match self.vals.get(port)? {
                    ValBinding::Const8(b) => *b,
                    ValBinding::Const16(w) if *w <= 255 => *w as u8,
                    _ => return None,
                };
                self.val_width.insert(*dst, VRegWidth::W8);
                let a = self.vmir.new_vreg(RegClass::Acc8);
                insts.push(VmirInst::PortIn { port: p, dst: a });
                let out = self.vmir.new_vreg(RegClass::Any8);
                insts.push(VmirInst::Mov8 { dst: out, src: a });
                self.vals.insert(*dst, ValBinding::VReg(out));
                Some(())
            }
            IrInst::PortOut { port, val } => {
                let p = match self.vals.get(port)? {
                    ValBinding::Const8(b) => *b,
                    ValBinding::Const16(w) if *w <= 255 => *w as u8,
                    _ => return None,
                };
                let a = self.materialize_acc8(*val, insts)?;
                insts.push(VmirInst::PortOut { port: p, src: a });
                Some(())
            }
            _ => None,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn lower_binop(
        &mut self,
        dst: ValueId,
        op: IrBinOp,
        mode: ArithMode,
        ty: &IrType,
        lhs: ValueId,
        rhs: ValueId,
        insts: &mut Vec<VmirInst>,
    ) -> Option<()> {
        if self.check_overflow
            && matches!(
                op,
                IrBinOp::Add | IrBinOp::Sub | IrBinOp::Mul | IrBinOp::Shl
            )
            && mode != ArithMode::Wrapping
        {
            return None;
        }
        if matches!(
            op,
            IrBinOp::Eq | IrBinOp::Ne | IrBinOp::Lt | IrBinOp::Le | IrBinOp::Gt | IrBinOp::Ge
        ) {
            // Non-branch materialized comparison: emit small diamond returning 0 / 1 in u8.
            return self.lower_materialized_cmp(dst, op, ty, lhs, rhs, insts);
        }

        let w = is_scalar_1_or_2(self.program, ty)?;
        self.val_width.insert(dst, w);

        match w {
            VRegWidth::W8 => {
                // Canonicalize commutative ops:
                // 1. Move constant LHS to RHS so immediate folds into the ALU instruction.
                // 2. If neither operand is constant and RHS was just produced in `Acc8` by the
                //    preceding `Mov8 { dst: rhs, src: acc }`, swap so the value already in `A`
                //    stays in `A` as LHS (avoiding register ping-pong and extra bank switches).
                let is_comm = matches!(
                    op,
                    IrBinOp::Add
                        | IrBinOp::Mul
                        | IrBinOp::BitAnd
                        | IrBinOp::BitOr
                        | IrBinOp::BitXor
                );
                let (lhs, rhs) = if is_comm
                    && matches!(self.vals.get(&lhs), Some(ValBinding::Const8(_)))
                    && !matches!(self.vals.get(&rhs), Some(ValBinding::Const8(_)))
                {
                    (rhs, lhs)
                } else if is_comm
                    && !matches!(self.vals.get(&lhs), Some(ValBinding::Const8(_)))
                    && !matches!(self.vals.get(&rhs), Some(ValBinding::Const8(_)))
                    && let Some(&ValBinding::VReg(rv)) = self.vals.get(&rhs)
                    && matches!(
                        insts.last(),
                        Some(VmirInst::Mov8 { dst: md, src: ms })
                            if *md == rv && self.vmir.vregs[ms.0 as usize].class == RegClass::Acc8
                    )
                {
                    (rhs, lhs)
                } else {
                    (lhs, rhs)
                };
                // Fast +/- 1 -> Inc8/Dec8 (any 8-bit register, doesn't force A!).
                if matches!(op, IrBinOp::Add | IrBinOp::Sub)
                    && let Some(ValBinding::Const8(1)) = self.vals.get(&rhs)
                {
                    let vl = self.materialize_vreg(lhs, insts)?;
                    let out = self.vmir.new_vreg(RegClass::Any8);
                    if op == IrBinOp::Add {
                        insts.push(VmirInst::Inc8 { dst: out, src: vl });
                    } else {
                        insts.push(VmirInst::Dec8 { dst: out, src: vl });
                    }
                    self.vals.insert(dst, ValBinding::VReg(out));
                    return Some(());
                }
                // Single-bit Set (`x | (1 << k)`) / Res (`x & !(1 << k)`): any 8-bit reg, no A pressure!
                if op == IrBinOp::BitOr
                    && let Some(ValBinding::Const8(m)) = self.vals.get(&rhs).cloned()
                    && m.is_power_of_two()
                {
                    let vl = self.materialize_vreg(lhs, insts)?;
                    let out = self.vmir.new_vreg(RegClass::Any8);
                    insts.push(VmirInst::Set {
                        bit: m.trailing_zeros() as u8,
                        dst: out,
                        src: vl,
                    });
                    self.vals.insert(dst, ValBinding::VReg(out));
                    return Some(());
                }
                if op == IrBinOp::BitAnd
                    && let Some(ValBinding::Const8(m)) = self.vals.get(&rhs).cloned()
                    && (!m).is_power_of_two()
                {
                    let vl = self.materialize_vreg(lhs, insts)?;
                    let out = self.vmir.new_vreg(RegClass::Any8);
                    insts.push(VmirInst::Res {
                        bit: (!m).trailing_zeros() as u8,
                        dst: out,
                        src: vl,
                    });
                    self.vals.insert(dst, ValBinding::VReg(out));
                    return Some(());
                }
                // Power-of-2 8-bit Mul -> shift left (or 0 / identity).
                if op == IrBinOp::Mul
                    && let Some(ValBinding::Const8(k)) = self.vals.get(&rhs).cloned()
                {
                    if k == 0 {
                        self.vals.insert(dst, ValBinding::Const8(0));
                        return Some(());
                    }
                    if k == 1 {
                        let b = self.vals.get(&lhs)?.clone();
                        self.vals.insert(dst, b);
                        return Some(());
                    }
                    if k.is_power_of_two() {
                        let amt = k.trailing_zeros();
                        let mut cur = self.materialize_vreg(lhs, insts)?;
                        for _ in 0..amt {
                            let next = self.vmir.new_vreg(RegClass::Any8);
                            insts.push(VmirInst::Shift8 {
                                op: ShiftOp::Sla,
                                dst: next,
                                src: cur,
                            });
                            cur = next;
                        }
                        self.vals.insert(dst, ValBinding::VReg(cur));
                        return Some(());
                    }
                }
                match op {
                    IrBinOp::Add
                    | IrBinOp::Sub
                    | IrBinOp::BitAnd
                    | IrBinOp::BitOr
                    | IrBinOp::BitXor => {
                        let alu = match op {
                            IrBinOp::Add => AluOp8::Add,
                            IrBinOp::Sub => AluOp8::Sub,
                            IrBinOp::BitAnd => AluOp8::And,
                            IrBinOp::BitOr => AluOp8::Or,
                            IrBinOp::BitXor => AluOp8::Xor,
                            _ => unreachable!(),
                        };
                        let a = self.materialize_acc8(lhs, insts)?;
                        let r = self.materialize_vop8(rhs)?;
                        let a_out = self.vmir.new_vreg(RegClass::Acc8);
                        insts.push(VmirInst::Alu8 {
                            op: alu,
                            dst: Some(a_out),
                            lhs: a,
                            rhs: r,
                        });
                        // Decouple result into `Any8` so long-lived values can sit in any 8-bit
                        // main/shadow GPR while adjacent `Alu8` ops still coalesce cleanly in `A`.
                        let out = self.vmir.new_vreg(RegClass::Any8);
                        insts.push(VmirInst::Mov8 {
                            dst: out,
                            src: a_out,
                        });
                        self.vals.insert(dst, ValBinding::VReg(out));
                        Some(())
                    }
                    IrBinOp::Shl | IrBinOp::Shr => {
                        let Some(ValBinding::Const8(amt)) = self.vals.get(&rhs).cloned() else {
                            return None;
                        };
                        if amt > 7 {
                            return None;
                        }
                        let sop = match op {
                            IrBinOp::Shl => ShiftOp::Sla,
                            IrBinOp::Shr => {
                                if is_signed_int(ty) {
                                    ShiftOp::Sra
                                } else {
                                    ShiftOp::Srl
                                }
                            }
                            _ => unreachable!(),
                        };
                        let mut cur = self.materialize_vreg(lhs, insts)?;
                        for _ in 0..amt {
                            let next = self.vmir.new_vreg(RegClass::Any8);
                            insts.push(VmirInst::Shift8 {
                                op: sop,
                                dst: next,
                                src: cur,
                            });
                            cur = next;
                        }
                        self.vals.insert(dst, ValBinding::VReg(cur));
                        Some(())
                    }
                    _ => None,
                }
            }
            VRegWidth::W16 => {
                // Canonicalize commutative 16-bit Mul with constant LHS.
                let (lhs, rhs) = if op == IrBinOp::Mul
                    && matches!(self.vals.get(&lhs), Some(ValBinding::Const16(_)))
                    && !matches!(self.vals.get(&rhs), Some(ValBinding::Const16(_)))
                {
                    (rhs, lhs)
                } else {
                    (lhs, rhs)
                };
                if matches!(op, IrBinOp::Add | IrBinOp::Sub)
                    && let Some(ValBinding::Const16(k @ 1..=3)) = self.vals.get(&rhs).cloned()
                {
                    let mut cur = self.materialize_vreg(lhs, insts)?;
                    for _ in 0..k {
                        let next = self.vmir.new_vreg(RegClass::Any16);
                        if op == IrBinOp::Add {
                            insts.push(VmirInst::Inc16 {
                                dst: next,
                                src: cur,
                            });
                        } else {
                            insts.push(VmirInst::Dec16 {
                                dst: next,
                                src: cur,
                            });
                        }
                        cur = next;
                    }
                    self.vals.insert(dst, ValBinding::VReg(cur));
                    return Some(());
                }
                if op == IrBinOp::Mul
                    && let Some(ValBinding::Const16(k)) = self.vals.get(&rhs).cloned()
                {
                    if k == 0 {
                        self.vals.insert(dst, ValBinding::Const16(0));
                        return Some(());
                    }
                    if k == 1 {
                        let b = self.vals.get(&lhs)?.clone();
                        self.vals.insert(dst, b);
                        return Some(());
                    }
                    if k.is_power_of_two() && k.trailing_zeros() <= 4 {
                        let mut cur = self.materialize_vreg(lhs, insts)?;
                        for _ in 0..k.trailing_zeros() {
                            let next = self.vmir.new_vreg(RegClass::Hl16);
                            insts.push(VmirInst::Add16 {
                                dst: next,
                                lhs: cur,
                                rhs: cur,
                            });
                            cur = next;
                        }
                        self.vals.insert(dst, ValBinding::VReg(cur));
                        return Some(());
                    }
                }
                match op {
                    IrBinOp::Add => {
                        let vl = self.materialize_vreg(lhs, insts)?;
                        let vr = self.materialize_vreg(rhs, insts)?;
                        let out = self.vmir.new_vreg(RegClass::Ptr16);
                        insts.push(VmirInst::Add16 {
                            dst: out,
                            lhs: vl,
                            rhs: vr,
                        });
                        self.vals.insert(dst, ValBinding::VReg(out));
                        Some(())
                    }
                    IrBinOp::Sub => {
                        let vl = self.materialize_vreg(lhs, insts)?;
                        let vr = self.materialize_vreg(rhs, insts)?;
                        let out = self.vmir.new_vreg(RegClass::Hl16);
                        insts.push(VmirInst::ClearCarry);
                        insts.push(VmirInst::SbcHl {
                            dst: out,
                            lhs: vl,
                            rhs: vr,
                        });
                        self.vals.insert(dst, ValBinding::VReg(out));
                        Some(())
                    }
                    IrBinOp::BitAnd | IrBinOp::BitOr | IrBinOp::BitXor => {
                        let alu = match op {
                            IrBinOp::BitAnd => AluOp8::And,
                            IrBinOp::BitOr => AluOp8::Or,
                            IrBinOp::BitXor => AluOp8::Xor,
                            _ => unreachable!(),
                        };
                        let vl = self.materialize_vreg(lhs, insts)?;
                        let vr = self.materialize_vreg(rhs, insts)?;
                        let lh = self.vmir.new_vreg(RegClass::Gpr8);
                        let ll = self.vmir.new_vreg(RegClass::Gpr8);
                        insts.push(VmirInst::PairSplit {
                            hi: lh,
                            lo: ll,
                            src: vl,
                        });
                        let rh = self.vmir.new_vreg(RegClass::Gpr8);
                        let rl = self.vmir.new_vreg(RegClass::Gpr8);
                        insts.push(VmirInst::PairSplit {
                            hi: rh,
                            lo: rl,
                            src: vr,
                        });
                        let a_lo = self.vmir.new_vreg(RegClass::Acc8);
                        insts.push(VmirInst::Mov8 { dst: a_lo, src: ll });
                        let r_lo = self.vmir.new_vreg(RegClass::Acc8);
                        insts.push(VmirInst::Alu8 {
                            op: alu,
                            dst: Some(r_lo),
                            lhs: a_lo,
                            rhs: VOp8::VReg(rl),
                        });
                        let o_lo = self.vmir.new_vreg(RegClass::Gpr8);
                        insts.push(VmirInst::Mov8 {
                            dst: o_lo,
                            src: r_lo,
                        });
                        let a_hi = self.vmir.new_vreg(RegClass::Acc8);
                        insts.push(VmirInst::Mov8 { dst: a_hi, src: lh });
                        let r_hi = self.vmir.new_vreg(RegClass::Acc8);
                        insts.push(VmirInst::Alu8 {
                            op: alu,
                            dst: Some(r_hi),
                            lhs: a_hi,
                            rhs: VOp8::VReg(rh),
                        });
                        let o_hi = self.vmir.new_vreg(RegClass::Gpr8);
                        insts.push(VmirInst::Mov8 {
                            dst: o_hi,
                            src: r_hi,
                        });
                        let out = self.vmir.new_vreg(RegClass::Gpr16);
                        insts.push(VmirInst::PairJoin {
                            dst: out,
                            hi: o_hi,
                            lo: o_lo,
                        });
                        self.vals.insert(dst, ValBinding::VReg(out));
                        Some(())
                    }
                    IrBinOp::Shl => {
                        let amt = match self.vals.get(&rhs) {
                            Some(ValBinding::Const8(b)) => *b,
                            Some(ValBinding::Const16(w)) if *w <= 4 => *w as u8,
                            _ => return None,
                        };
                        if amt > 4 {
                            return None;
                        }
                        let mut cur = self.materialize_vreg(lhs, insts)?;
                        for _ in 0..amt {
                            let next = self.vmir.new_vreg(RegClass::Hl16);
                            insts.push(VmirInst::Add16 {
                                dst: next,
                                lhs: cur,
                                rhs: cur,
                            });
                            cur = next;
                        }
                        self.vals.insert(dst, ValBinding::VReg(cur));
                        Some(())
                    }
                    IrBinOp::Shr => {
                        let amt = match self.vals.get(&rhs) {
                            Some(ValBinding::Const8(b)) => *b,
                            Some(ValBinding::Const16(w)) if *w <= 4 => *w as u8,
                            _ => return None,
                        };
                        if amt > 4 {
                            return None;
                        }
                        if amt == 0 {
                            let b = self.vals.get(&lhs)?.clone();
                            self.vals.insert(dst, b);
                            return Some(());
                        }
                        let vl = self.materialize_vreg(lhs, insts)?;
                        let mut hi = self.vmir.new_vreg(RegClass::Gpr8);
                        let mut lo = self.vmir.new_vreg(RegClass::Gpr8);
                        insts.push(VmirInst::PairSplit { hi, lo, src: vl });
                        let hi_op = if is_signed_int(ty) {
                            ShiftOp::Sra
                        } else {
                            ShiftOp::Srl
                        };
                        for _ in 0..amt {
                            let nh = self.vmir.new_vreg(RegClass::Gpr8);
                            insts.push(VmirInst::Shift8 {
                                op: hi_op,
                                dst: nh,
                                src: hi,
                            });
                            let nl = self.vmir.new_vreg(RegClass::Gpr8);
                            insts.push(VmirInst::Shift8 {
                                op: ShiftOp::Rr,
                                dst: nl,
                                src: lo,
                            });
                            hi = nh;
                            lo = nl;
                        }
                        let out = self.vmir.new_vreg(RegClass::Gpr16);
                        insts.push(VmirInst::PairJoin { dst: out, hi, lo });
                        self.vals.insert(dst, ValBinding::VReg(out));
                        Some(())
                    }
                    _ => None,
                }
            }
        }
    }

    fn lower_materialized_cmp(
        &mut self,
        dst: ValueId,
        op: IrBinOp,
        ty: &IrType,
        lhs: ValueId,
        rhs: ValueId,
        insts: &mut Vec<VmirInst>,
    ) -> Option<()> {
        let w = is_scalar_1_or_2(self.program, ty)?;
        let signed = is_signed_int(ty);
        if signed && w != VRegWidth::W8 {
            return None;
        }
        // Only handle `<` / `>=` / `>` / `<=` branchlessly via `sbc a, a` (`C` flag)
        // to avoid splitting mid-block CFGs inside `lower_inst`.
        let (a_val, b_val, invert) = match op {
            IrBinOp::Lt => (lhs, rhs, false),
            IrBinOp::Ge => (lhs, rhs, true),
            IrBinOp::Gt => (rhs, lhs, false),
            IrBinOp::Le => (rhs, lhs, true),
            _ => return None,
        };
        self.val_width.insert(dst, VRegWidth::W8);
        match w {
            VRegWidth::W8 => {
                let (a, b) = if signed {
                    let b_op = match self.vals.get(&b_val)?.clone() {
                        ValBinding::Const8(k) => VOp8::Imm(k ^ 0x80),
                        ValBinding::VReg(_) => {
                            let ba = self.materialize_acc8(b_val, insts)?;
                            let bx = self.vmir.new_vreg(RegClass::Acc8);
                            insts.push(VmirInst::Alu8 {
                                op: AluOp8::Xor,
                                dst: Some(bx),
                                lhs: ba,
                                rhs: VOp8::Imm(0x80),
                            });
                            let bg = self.vmir.new_vreg(RegClass::Gpr8);
                            insts.push(VmirInst::Mov8 { dst: bg, src: bx });
                            VOp8::VReg(bg)
                        }
                        _ => return None,
                    };
                    let aa = self.materialize_acc8(a_val, insts)?;
                    let ax = self.vmir.new_vreg(RegClass::Acc8);
                    insts.push(VmirInst::Alu8 {
                        op: AluOp8::Xor,
                        dst: Some(ax),
                        lhs: aa,
                        rhs: VOp8::Imm(0x80),
                    });
                    (ax, b_op)
                } else {
                    let a = self.materialize_acc8(a_val, insts)?;
                    let b = self.materialize_vop8(b_val)?;
                    (a, b)
                };
                insts.push(VmirInst::Alu8 {
                    op: AluOp8::Cp,
                    dst: None,
                    lhs: a,
                    rhs: b,
                });
                let mask = self.vmir.new_vreg(RegClass::Acc8);
                insts.push(VmirInst::Alu8 {
                    op: AluOp8::Sbc,
                    dst: Some(mask),
                    lhs: a,
                    rhs: VOp8::VReg(a),
                });
                let mut bit = self.vmir.new_vreg(RegClass::Acc8);
                insts.push(VmirInst::Alu8 {
                    op: AluOp8::And,
                    dst: Some(bit),
                    lhs: mask,
                    rhs: VOp8::Imm(1),
                });
                if invert {
                    let inv = self.vmir.new_vreg(RegClass::Acc8);
                    insts.push(VmirInst::Alu8 {
                        op: AluOp8::Xor,
                        dst: Some(inv),
                        lhs: bit,
                        rhs: VOp8::Imm(1),
                    });
                    bit = inv;
                }
                let out = self.vmir.new_vreg(RegClass::Any8);
                insts.push(VmirInst::Mov8 { dst: out, src: bit });
                self.vals.insert(dst, ValBinding::VReg(out));
                Some(())
            }
            VRegWidth::W16 => None,
        }
    }

    fn lower_unop(
        &mut self,
        dst: ValueId,
        op: IrUnOp,
        mode: ArithMode,
        ty: &IrType,
        val: ValueId,
        insts: &mut Vec<VmirInst>,
    ) -> Option<()> {
        if self.check_overflow && op == IrUnOp::Neg && mode != ArithMode::Wrapping {
            return None;
        }
        let w = is_scalar_1_or_2(self.program, ty)?;
        self.val_width.insert(dst, w);
        match (w, op) {
            (VRegWidth::W8, IrUnOp::Neg) => {
                let a = self.materialize_acc8(val, insts)?;
                let a_out = self.vmir.new_vreg(RegClass::Acc8);
                insts.push(VmirInst::Neg { dst: a_out, src: a });
                let out = self.vmir.new_vreg(RegClass::Any8);
                insts.push(VmirInst::Mov8 {
                    dst: out,
                    src: a_out,
                });
                self.vals.insert(dst, ValBinding::VReg(out));
                Some(())
            }
            (VRegWidth::W8, IrUnOp::Not) => {
                let a = self.materialize_acc8(val, insts)?;
                let a_out = self.vmir.new_vreg(RegClass::Acc8);
                if *ty == IrType::Bool {
                    insts.push(VmirInst::Alu8 {
                        op: AluOp8::Xor,
                        dst: Some(a_out),
                        lhs: a,
                        rhs: VOp8::Imm(1),
                    });
                } else {
                    insts.push(VmirInst::Cpl { dst: a_out, src: a });
                }
                let out = self.vmir.new_vreg(RegClass::Any8);
                insts.push(VmirInst::Mov8 {
                    dst: out,
                    src: a_out,
                });
                self.vals.insert(dst, ValBinding::VReg(out));
                Some(())
            }
            _ => None,
        }
    }

    fn lower_terminator(
        &mut self,
        term: &Terminator,
        insts: &mut Vec<VmirInst>,
    ) -> Option<VmirTerm> {
        match *term {
            Terminator::Goto(target) => Some(VmirTerm::Jump(self.bb_map[&target])),
            Terminator::Branch {
                cond,
                then_bb,
                else_bb,
            } => {
                let a = self.materialize_acc8(cond, insts)?;
                insts.push(VmirInst::Alu8 {
                    op: AluOp8::Or,
                    dst: None,
                    lhs: a,
                    rhs: VOp8::VReg(a),
                });
                Some(VmirTerm::CondJump {
                    cond: Cond::NZ,
                    then_bb: self.bb_map[&then_bb],
                    else_bb: self.bb_map[&else_bb],
                })
            }
            Terminator::Return(val) => {
                let mut vals = Vec::new();
                if let Some(v) = val {
                    let loc = abi_ret_loc(self.program, &self.func.ret_ty)??;
                    let vr = self.materialize_vreg(v, insts)?;
                    vals.push((vr, loc));
                }
                Some(VmirTerm::Ret { cond: None, vals })
            }
            Terminator::Unreachable => Some(VmirTerm::Unreachable),
            Terminator::Switch(_) => None,
        }
    }
}

struct FusedBranchCmp {
    cmp_idx: usize,
    bit_and_idx: Option<usize>,
    bit_test: Option<(ValueId, u8, Cond)>,
    then_bb: BlockId,
    else_bb: BlockId,
}

struct FusedDjnz {
    slot: SlotId,
    target_bb: BlockId,
    fallthrough_bb: BlockId,
    skip_insts: Vec<usize>,
}
