//! Lowers an allocated, bank-switched [`VmirFunction`] + resolved *Uchiguri* frame addresses
//! into pure typed [`LirEmission`].

pub(super) mod analysis;
mod frame;
mod frame_base;

use self::analysis::{
    compute_block_entry_banks, compute_block_live_across_masks, compute_vmir_emit_order,
    vmir_call_uses_annot,
};
use self::frame::{
    emit_fixed_stack_prologue, emit_ix_fast_entry_wrapper, fn_must_preserve_iy,
    push_phys_loc_reg8s, push_regmask_reg8s, vmir_ret_live_annot,
};
use super::liveness::{VmirCfg, compute_phys_reg_liveness};
use super::*;
use crate::lir::{LirEmission, LirInst, LirItem, LirRegion, Op8};
use crate::vmir::flags::FlagLiveness;
use std::collections::{BTreeSet, HashMap, HashSet};

fn sym_with_offset(base: &SymExpr, delta: i16) -> SymExpr {
    if delta == 0 {
        return base.clone();
    }
    match base {
        SymExpr::Addr(a) => SymExpr::Addr(a.wrapping_add(delta as u16)),
        SymExpr::Sym(s) => SymExpr::SymOffset(s.clone(), delta),
        SymExpr::SymOffset(s, off) => {
            let sum = off.wrapping_add(delta);
            if sum == 0 {
                SymExpr::Sym(s.clone())
            } else {
                SymExpr::SymOffset(s.clone(), sum)
            }
        }
    }
}

fn reg8_of(func: &VmirFunction, v: VReg) -> Result<Reg8, String> {
    match func.allocated.get(&v) {
        Some(PhysLoc::Reg8(r)) => Ok(r.base_lir()),
        other => Err(format!(
            "{}: expected Reg8 for {:?}, found {:?}",
            func.name, v, other
        )),
    }
}

/// Main-bank pair that `push`/`pop` moves for a byte register.
fn pair_of_byte(r: Reg8) -> Reg16 {
    match r {
        Reg8::A => Reg16::AF,
        Reg8::B | Reg8::C => Reg16::BC,
        Reg8::D | Reg8::E => Reg16::DE,
        _ => Reg16::HL,
    }
}

/// Inner `SaveByte`/`RestoreByte` pairs that an adjacent outer one already covers because both
/// bytes sit in the same register pair.
fn shared_byte_saves(func: &VmirFunction, bb: &VmirBlock) -> Result<HashSet<usize>, String> {
    let mut shared = HashSet::new();
    let mut open: Vec<usize> = Vec::new();
    let mut closed: HashMap<usize, usize> = HashMap::new();
    for (ii, inst) in bb.insts.iter().enumerate() {
        match inst {
            VmirInst::SaveAcc(_) | VmirInst::SaveWord(_) | VmirInst::SaveByte(_) => open.push(ii),
            VmirInst::RestoreAcc(_) | VmirInst::RestoreWord(_) | VmirInst::RestoreByte(_) => {
                if let Some(at) = open.pop() {
                    closed.insert(at, ii);
                }
            }
            _ => {}
        }
    }
    for (&at, &end) in &closed {
        if let (Some(VmirInst::SaveByte(outer)), VmirInst::SaveByte(inner)) =
            (at.checked_sub(1).map(|p| &bb.insts[p]), &bb.insts[at])
            && closed.get(&(at - 1)) == Some(&(end + 1))
            && pair_of_byte(reg8_of(func, *outer)?) == pair_of_byte(reg8_of(func, *inner)?)
        {
            shared.extend([at, end]);
        }
    }
    Ok(shared)
}

fn reg16_of(func: &VmirFunction, v: VReg) -> Result<PhysReg16, String> {
    match func.allocated.get(&v) {
        Some(PhysLoc::Reg16(r)) => Ok(*r),
        other => Err(format!(
            "{}: expected Reg16 for {:?}, found {:?}",
            func.name, v, other
        )),
    }
}

fn op8_of(func: &VmirFunction, op: VOp8) -> Result<Op8, String> {
    match op {
        VOp8::VReg(v) => Ok(Op8::Reg(reg8_of(func, v)?)),
        VOp8::Imm(b) => Ok(Op8::Imm(b)),
        VOp8::GlobalLo { .. } | VOp8::GlobalHi { .. } => Err(format!(
            "{}: global address byte was not resolved before emission",
            func.name
        )),
        VOp8::Ind { base, disp } => match reg16_of(func, base)? {
            PhysReg16::HL | PhysReg16::HLAlt => {
                if disp != 0 {
                    return Err(format!("{}: (hl) with non-zero disp {disp}", func.name));
                }
                Ok(Op8::HlInd)
            }
            PhysReg16::IX => Ok(Op8::Indexed(IndexReg::IX, disp)),
            PhysReg16::IY => Ok(Op8::Indexed(IndexReg::IY, disp)),
            other => Err(format!(
                "{}: unsupported indirect base {:?} for VOp8::Ind",
                func.name, other
            )),
        },
    }
}

fn frame_expr(
    func: &VmirFunction,
    frame_addrs: &HashMap<FrameSlotId, SymExpr>,
    slot: FrameSlotId,
    offset: i16,
) -> Result<SymExpr, String> {
    let base = frame_addrs.get(&slot).ok_or_else(|| {
        format!(
            "{}: missing concrete RAM address for frame slot {:?}",
            func.name, slot
        )
    })?;
    Ok(sym_with_offset(base, offset))
}

fn emit_mov16(asm: &mut LirEmission, dst: PhysReg16, src: PhysReg16) {
    let d = dst.base_lir();
    let s = src.base_lir();
    if d == s {
        return;
    }
    if let (Some((dh, dl)), Some((sh, sl))) = (dst.halves(), src.halves()) {
        asm.emit_instruction(LirInst::Ld8 {
            dst: dh.base_lir(),
            src: Op8::Reg(sh.base_lir()),
        })
        .unwrap();
        asm.emit_instruction(LirInst::Ld8 {
            dst: dl.base_lir(),
            src: Op8::Reg(sl.base_lir()),
        })
        .unwrap();
    } else {
        asm.emit_instruction(LirInst::Push(s)).unwrap();
        asm.emit_instruction(LirInst::Pop(d)).unwrap();
    }
}

/// Overlay resolution context for Resident-to-overlay direct calls and function-address loads
/// emitted from VMIR functions (#1012).
pub struct VmirOverlayCtx<'a> {
    pub plan: &'a crate::overlay::OverlayPlan,
    pub resolved_overlay_syms: &'a HashMap<String, u16>,
    pub pass1_placeholders: bool,
}

/// Optional emission context for lowering a [`VmirCompiledFn`] into LIR (overlay resolution,
/// `#[interrupt]` frame saves, and shared constant-multiply helper tables).
#[derive(Default)]
pub(crate) struct VmirEmitCtx<'a> {
    pub overlay: Option<&'a VmirOverlayCtx<'a>>,
    pub isr_frame: Option<crate::codegen::func::IsrFramePlan>,
    pub shared_muls: Option<&'a BTreeSet<u16>>,
}

/// Resolves concrete global addresses and post-regalloc *Uchiguri* frame addresses for `compiled`
/// and lowers it into pure typed [`LirEmission`].
pub fn emit_vmir_compiled_fn(
    program: &aun_ir::IrProgram,
    compiled: &super::isel::VmirCompiledFn,
    layout: &crate::uchiguri::RamLayout,
    asm: &mut LirEmission,
) -> Result<(), String> {
    emit_vmir_compiled_fn_with_ctx(program, compiled, layout, &VmirEmitCtx::default(), asm)
}

/// Same as [`emit_vmir_compiled_fn`], additionally resolving Resident-to-overlay direct calls
/// and `AddrFn` symbol loads through `overlay` (#1012).
pub fn emit_vmir_compiled_fn_with_overlay(
    program: &aun_ir::IrProgram,
    compiled: &super::isel::VmirCompiledFn,
    layout: &crate::uchiguri::RamLayout,
    overlay: Option<&VmirOverlayCtx<'_>>,
    asm: &mut LirEmission,
) -> Result<(), String> {
    let ctx = VmirEmitCtx {
        overlay,
        ..Default::default()
    };
    emit_vmir_compiled_fn_with_ctx(program, compiled, layout, &ctx, asm)
}

/// Same as [`emit_vmir_compiled_fn`], accepting full overlay, ISR frame, and helper context.
pub(crate) fn emit_vmir_compiled_fn_with_ctx(
    program: &aun_ir::IrProgram,
    compiled: &super::isel::VmirCompiledFn,
    layout: &crate::uchiguri::RamLayout,
    ctx: &VmirEmitCtx<'_>,
    asm: &mut LirEmission,
) -> Result<(), String> {
    let mut resolved = compiled.vmir.clone();
    if let Some(ovl) = ctx.overlay
        && !ovl.plan.is_fn_in_overlay(resolved.func_id as usize)
    {
        let mut overlay_sym_placeholder: HashMap<String, u16> = HashMap::new();
        for (cidx, f) in program.functions.iter().enumerate() {
            if ovl.plan.is_fn_in_overlay(cidx) {
                let sym = crate::analysis::z80_sym(&f.name);
                let ph = 0xF001u16.wrapping_add(cidx as u16);
                overlay_sym_placeholder.insert(format!("{sym}__ix"), ph);
                overlay_sym_placeholder.insert(sym, ph);
            }
        }
        for (eidx, ef) in program.externs.iter().enumerate() {
            let in_overlay = ef.owner_state.is_some_and(|st| {
                ovl.plan
                    .blobs
                    .iter()
                    .any(|b| (b.machine_id, b.state_id) == st)
            });
            if in_overlay {
                let sym = program
                    .naked_bodies
                    .get(&(eidx as u32))
                    .and_then(|b| b.export_name.clone())
                    .unwrap_or_else(|| crate::analysis::z80_sym(&ef.name));
                overlay_sym_placeholder.insert(sym, 0xF801u16.wrapping_add(eidx as u16));
            }
        }
        if !overlay_sym_placeholder.is_empty() {
            let resolve_addr = |sym: &str| -> Option<u16> {
                let &ph = overlay_sym_placeholder.get(sym)?;
                if let Some(&addr) = ovl.resolved_overlay_syms.get(sym) {
                    Some(addr)
                } else if ovl.pass1_placeholders {
                    Some(ph)
                } else {
                    None
                }
            };
            for bb in &mut resolved.blocks {
                for inst in &mut bb.insts {
                    match inst {
                        VmirInst::Call { target, .. } => {
                            if let Some(addr) = resolve_addr(target.as_str()) {
                                *target = format!("0x{addr:04X}");
                            }
                        }
                        VmirInst::Const16 { val, .. } => {
                            if let SymExpr::Sym(sym) = val
                                && let Some(addr) = resolve_addr(sym.as_str())
                            {
                                *val = SymExpr::Addr(addr);
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
    }
    let ram_base = layout.ram_base;
    let ram_end = layout.ram_end;
    let uchiguri_addr_to_sym = |addr: u16| -> SymExpr {
        if addr >= ram_base && addr < ram_end {
            let delta = addr.wrapping_sub(ram_base);
            if delta == 0 {
                SymExpr::Sym("__aun_ram".into())
            } else if let Ok(d16) = i16::try_from(delta) {
                SymExpr::SymOffset("__aun_ram".into(), d16)
            } else {
                SymExpr::Addr(addr)
            }
        } else {
            SymExpr::Addr(addr)
        }
    };
    if let Some(stage_base) = layout.machine_stage_addr {
        resolved
            .resolve_stage_syms(|off| uchiguri_addr_to_sym(stage_base.wrapping_add(off as u16)));
    }
    resolved.resolve_global_bytes(|gid| layout.global_addrs.get(&gid).copied().unwrap_or(0));
    resolved.resolve_global_syms(|gid, off| {
        if let Some(g) = program.globals.get(gid as usize) {
            if g.in_rom || g.is_extern {
                return if off == 0 {
                    SymExpr::Sym(g.name.clone())
                } else {
                    SymExpr::SymOffset(g.name.clone(), off)
                };
            }
            let base = layout.global_addrs.get(&gid).copied().unwrap_or(0);
            let addr = base.wrapping_add(off as u16);
            if g.fixed_addr.is_none() && g.space.is_none() {
                uchiguri_addr_to_sym(addr)
            } else {
                SymExpr::Addr(addr)
            }
        } else {
            let base = layout.global_addrs.get(&gid).copied().unwrap_or(0);
            uchiguri_addr_to_sym(base.wrapping_add(off as u16))
        }
    });
    resolved.resolve_callee_param_syms(|cfid, csid| {
        let addr = layout
            .slot_addrs
            .get(&(cfid, csid))
            .copied()
            .unwrap_or(layout.ram_end);
        uchiguri_addr_to_sym(addr)
    });

    let locals_base = layout
        .fn_frames
        .iter()
        .find(|ff| ff.func_id == resolved.func_id)
        .map(|ff| ff.locals_base)
        .unwrap_or(layout.ram_end);
    let mut frame_addrs: HashMap<FrameSlotId, SymExpr> = HashMap::new();
    for (&sid, &rel_off) in &compiled.slot_offsets {
        // Respect authoritative Uchiguri `slot_addrs` for local slots (e.g. canonical shared
        // parameter slots for multi-state `StateDispatch` methods, #68) rather than assuming
        // every local lives at `locals_base + rel_off`.
        let addr = match compiled
            .vmir
            .frame_slots
            .get(sid.0 as usize)
            .map(|s| s.kind)
        {
            Some(FrameSlotKind::Local(lid)) => layout
                .slot_addrs
                .get(&(resolved.func_id, lid))
                .copied()
                .unwrap_or_else(|| locals_base.wrapping_add(rel_off)),
            _ => locals_base.wrapping_add(rel_off),
        };
        frame_addrs.insert(sid, uchiguri_addr_to_sym(addr));
    }
    frame_base::hoist_loop_index_frame_base(&mut resolved, &frame_addrs);
    lower_vmir_to_lir_full(
        Some(program),
        Some(layout),
        ctx,
        &resolved,
        &frame_addrs,
        asm,
    )
}

struct InstLowerCtx {
    live_across: RegMask,
    cur_af: RegBank,
    cur_gpr: RegBank,
    flags_dead: bool,
    szp_flags_dead: bool,
    pv_flags_dead: bool,
    call_has_stack_args: bool,
}

/// Lowers `func` into `asm` using concrete `frame_addrs` resolved after register allocation.
pub fn lower_vmir_to_lir(
    func: &VmirFunction,
    frame_addrs: &HashMap<FrameSlotId, SymExpr>,
    asm: &mut LirEmission,
) -> Result<(), String> {
    lower_vmir_to_lir_full(None, None, &VmirEmitCtx::default(), func, frame_addrs, asm)
}

#[cfg(test)]
fn lower_vmir_to_lir_with_program(
    program: Option<&aun_ir::IrProgram>,
    func: &VmirFunction,
    frame_addrs: &HashMap<FrameSlotId, SymExpr>,
    asm: &mut LirEmission,
) -> Result<(), String> {
    lower_vmir_to_lir_full(
        program,
        None,
        &VmirEmitCtx::default(),
        func,
        frame_addrs,
        asm,
    )
}

fn lower_vmir_to_lir_full(
    program: Option<&aun_ir::IrProgram>,
    layout: Option<&crate::uchiguri::RamLayout>,
    ctx: &VmirEmitCtx<'_>,
    func: &VmirFunction,
    frame_addrs: &HashMap<FrameSlotId, SymExpr>,
    asm: &mut LirEmission,
) -> Result<(), String> {
    if let Err(errs) = verify::verify_vmir(func, true) {
        return Err(format!(
            "VMIR verification failed before lowering `{}`:\n{}",
            func.name,
            errs.join("\n")
        ));
    }

    asm.emit_item(LirItem::Blank).unwrap();
    asm.emit_item(LirItem::Label(func.sym.clone())).unwrap();
    if let Some(plan) = ctx.isr_frame {
        plan.emit_prologue(asm);
    }
    if let (Some(prog), Some(lay), Some(sp)) = (program, layout, func.fixed_stack_prologue)
        && let Some(ir_fn) = prog.functions.get(func.func_id as usize)
    {
        emit_fixed_stack_prologue(prog, lay, ir_fn, sp, asm);
    }
    if let (Some(prog), Some(lay), Some(fe)) = (program, layout, func.ix_fast_entry.as_ref())
        && let Some(ir_fn) = prog.functions.get(func.func_id as usize)
    {
        emit_ix_fast_entry_wrapper(prog, lay, ir_fn, &func.sym, fe, ctx.shared_muls, asm);
    }
    if func.save_ix {
        asm.emit_instruction(LirInst::Push(Reg16::IX)).unwrap();
    }
    let emit_save_iy =
        func.save_iy && program.is_none_or(|prog| fn_must_preserve_iy(prog, func.func_id));
    if emit_save_iy {
        asm.emit_instruction(LirInst::Push(Reg16::IY)).unwrap();
    }

    // Track exact emitted byte offsets per block so backward `Djnz` never overflows Z80's
    // signed 8-bit displacement (`-128..=+127`); out-of-range latches fall back to
    // `dec b; jp nz, target` (which `relax_jp_to_jr` still folds back to `djnz` if in range).
    let mut counted_items = asm.lines().len();
    let mut cur_bytes = 0usize;
    let mut block_byte_start: HashMap<VBlockId, usize> = HashMap::new();
    let mut asm_uid = 0u32;

    // Order reachable blocks with loop-depth awareness (entry block 0 always first) so hot loops
    // stay contiguous and `CondJump`/`Djnz` fall straight into their continuation without double-jumps.
    let vcfg = VmirCfg::build(func);
    let flags = FlagLiveness::build(func, &vcfg);
    let emit_order = compute_vmir_emit_order(func, &vcfg);

    let has_hl_ind16 = func.blocks.iter().any(|bb| {
        bb.insts.iter().any(|inst| match inst {
            VmirInst::LoadInd16 { base, .. } | VmirInst::StoreInd16 { base, .. } => matches!(
                func.allocated.get(base),
                Some(PhysLoc::Reg16(PhysReg16::HL | PhysReg16::HLAlt))
            ),
            _ => false,
        })
    });
    let has_ix_const_add = func.blocks.iter().any(|bb| {
        bb.insts.windows(3).any(|w| {
            matches!(
                (&w[0], &w[1], &w[2]),
                (
                    VmirInst::Mov16 { dst: d, .. },
                    VmirInst::Const16 { dst: c, .. } | VmirInst::FrameAddr { dst: c, .. },
                    VmirInst::Add16 { rhs: c2, .. }
                ) if c2 == c
                    && matches!(
                        func.allocated.get(d),
                        Some(PhysLoc::Reg16(PhysReg16::IX | PhysReg16::IY))
                    )
            )
        })
    });
    let has_shift_to_acc = func.blocks.iter().any(|bb| {
        bb.insts.windows(2).any(|w| {
            matches!(
                (&w[0], &w[1]),
                (
                    VmirInst::Shift8 {
                        op: ShiftOp::Sla | ShiftOp::Rlc | ShiftOp::Rrc,
                        ..
                    },
                    VmirInst::Mov8 { dst: md, .. }
                ) if matches!(
                    func.allocated.get(md),
                    Some(PhysLoc::Reg8(PhysReg8::A | PhysReg8::AAlt))
                )
            )
        })
    });
    let phys_live_out: Vec<RegMask> = if has_hl_ind16 || has_ix_const_add || has_shift_to_acc {
        compute_phys_reg_liveness(func, &vcfg)
    } else {
        Vec::new()
    };
    let entry_banks = if has_hl_ind16 {
        compute_block_entry_banks(func, &vcfg)
    } else {
        Vec::new()
    };

    for (pos, &bi) in emit_order.iter().enumerate() {
        let bb = &func.blocks[bi];
        if pos > 0 {
            asm.emit_item(LirItem::Label(func.block_label(bb.id)))
                .unwrap();
        }
        for line in &asm.lines()[counted_items..] {
            cur_bytes += line.item.byte_len();
        }
        counted_items = asm.lines().len();
        block_byte_start.insert(bb.id, cur_bytes);

        let next_bb_id = emit_order.get(pos + 1).map(|&nbi| func.blocks[nbi].id);

        let bb_has_hl_ind16 = has_hl_ind16
            && bb.insts.iter().any(|inst| match inst {
                VmirInst::LoadInd16 { base, .. } | VmirInst::StoreInd16 { base, .. } => matches!(
                    func.allocated.get(base),
                    Some(PhysLoc::Reg16(PhysReg16::HL | PhysReg16::HLAlt))
                ),
                _ => false,
            });
        let bb_has_ix_const_add = has_ix_const_add
            && bb.insts.windows(3).any(|w| {
                matches!(
                    (&w[0], &w[1], &w[2]),
                    (
                        VmirInst::Mov16 { dst: d, .. },
                        VmirInst::Const16 { dst: c, .. } | VmirInst::FrameAddr { dst: c, .. },
                        VmirInst::Add16 { rhs: c2, .. }
                    ) if c2 == c
                        && matches!(
                            func.allocated.get(d),
                            Some(PhysLoc::Reg16(PhysReg16::IX | PhysReg16::IY))
                        )
                )
            });
        let bb_has_shift_to_acc = has_shift_to_acc
            && bb.insts.windows(2).any(|w| {
                matches!(
                    (&w[0], &w[1]),
                    (
                        VmirInst::Shift8 {
                            op: ShiftOp::Sla | ShiftOp::Rlc | ShiftOp::Rrc,
                            ..
                        },
                        VmirInst::Mov8 { dst: md, .. }
                    ) if matches!(
                        func.allocated.get(md),
                        Some(PhysLoc::Reg8(PhysReg8::A | PhysReg8::AAlt))
                    )
                )
            });
        let live_across_masks: Vec<RegMask> = if bb_has_hl_ind16 {
            compute_block_live_across_masks(func, bi, phys_live_out[bi])
        } else {
            Vec::new()
        };
        let live_after_inst: Vec<RegMask> = if bb_has_ix_const_add || bb_has_shift_to_acc {
            compute_bb_phys_live_after(func, bb, phys_live_out[bi])
        } else {
            Vec::new()
        };
        let (mut cur_af, mut cur_gpr) = if bb_has_hl_ind16 {
            entry_banks[bi]
        } else {
            (RegBank::Main, RegBank::Main)
        };
        let mut pending_stack_args: usize = 0;
        let shared_saves = shared_byte_saves(func, bb)?;

        let mut ii = 0usize;
        while ii < bb.insts.len() {
            if bb_has_ix_const_add
                && ii + 2 < bb.insts.len()
                && try_lower_commuted_idx_const_add(
                    func,
                    frame_addrs,
                    &bb.insts[ii..ii + 3],
                    live_after_inst[ii + 2],
                    asm,
                )?
            {
                ii += 3;
                continue;
            }
            if bb_has_shift_to_acc
                && ii + 1 < bb.insts.len()
                && !shared_saves.contains(&ii)
                && !shared_saves.contains(&(ii + 1))
                && try_lower_shift_to_acc(
                    func,
                    bi,
                    ii,
                    &bb.insts[ii..ii + 2],
                    live_after_inst[ii + 1],
                    &flags,
                    &vcfg,
                    asm,
                )?
            {
                ii += 2;
                continue;
            }
            let inst = &bb.insts[ii];
            if shared_saves.contains(&ii) {
                ii += 1;
                continue;
            }
            let flags_dead = match inst {
                VmirInst::Const8 { dst, val: 0 }
                | VmirInst::Set { dst, .. }
                | VmirInst::Res { dst, .. } => {
                    reg8_of(func, *dst).ok() == Some(Reg8::A)
                        && flags.dead_after(func, &vcfg, bi, ii)
                }
                _ => false,
            };
            let szp_flags_dead = match inst {
                VmirInst::Shift8 {
                    op: ShiftOp::Rrc | ShiftOp::Rlc,
                    dst,
                    ..
                } => {
                    reg8_of(func, *dst).ok() == Some(Reg8::A)
                        && flags.szp_dead_after(func, &vcfg, bi, ii)
                }
                _ => false,
            };
            let pv_flags_dead = match inst {
                VmirInst::Shift8 {
                    op: ShiftOp::Sla,
                    dst,
                    ..
                } => {
                    reg8_of(func, *dst).ok() == Some(Reg8::A)
                        && flags.pv_dead_after(func, &vcfg, bi, ii)
                }
                _ => false,
            };
            let call_has_stack_args =
                matches!(inst, VmirInst::Call { .. } | VmirInst::CallInd { .. })
                    && pending_stack_args > 0;
            let ictx = InstLowerCtx {
                live_across: live_across_masks.get(ii).copied().unwrap_or(RegMask::NONE),
                cur_af,
                cur_gpr,
                flags_dead,
                szp_flags_dead,
                pv_flags_dead,
                call_has_stack_args,
            };
            lower_inst(program, func, frame_addrs, inst, ictx, &mut asm_uid, asm)?;
            match inst {
                VmirInst::Push16(_) | VmirInst::PushByte8(_) => {
                    pending_stack_args += 1;
                }
                VmirInst::Pop16(_) => {
                    pending_stack_args = pending_stack_args.saturating_sub(1);
                }
                VmirInst::Call { .. } | VmirInst::CallInd { .. } => {
                    pending_stack_args = 0;
                }
                VmirInst::ExAf => {
                    cur_af = if cur_af == RegBank::Main {
                        RegBank::Alt
                    } else {
                        RegBank::Main
                    };
                }
                VmirInst::Exx => {
                    cur_gpr = if cur_gpr == RegBank::Main {
                        RegBank::Alt
                    } else {
                        RegBank::Main
                    };
                }
                _ => {}
            }
            ii += 1;
        }
        for line in &asm.lines()[counted_items..] {
            cur_bytes += line.item.byte_len();
        }
        counted_items = asm.lines().len();

        match &bb.term {
            VmirTerm::Jump(target) => {
                if next_bb_id != Some(*target) {
                    asm.emit_instruction(LirInst::Jp {
                        cond: None,
                        target: func.block_label(*target),
                    })
                    .unwrap();
                }
            }
            VmirTerm::CondJump {
                cond,
                then_bb,
                else_bb,
            } => {
                if next_bb_id == Some(*else_bb) {
                    asm.emit_instruction(LirInst::Jp {
                        cond: Some(*cond),
                        target: func.block_label(*then_bb),
                    })
                    .unwrap();
                } else if next_bb_id == Some(*then_bb) {
                    asm.emit_instruction(LirInst::Jp {
                        cond: Some(cond.inverted()),
                        target: func.block_label(*else_bb),
                    })
                    .unwrap();
                } else {
                    asm.emit_instruction(LirInst::Jp {
                        cond: Some(*cond),
                        target: func.block_label(*then_bb),
                    })
                    .unwrap();
                    asm.emit_instruction(LirInst::Jp {
                        cond: None,
                        target: func.block_label(*else_bb),
                    })
                    .unwrap();
                }
            }
            VmirTerm::Djnz {
                target,
                fallthrough,
                ..
            } => {
                let target_lbl = func.block_label(*target);
                // Only emit `djnz` directly for backward loop edges proven within Z80's signed
                // 8-bit displacement; forward or wide latches emit `dec b; jp nz, target` (which
                // `relax_jp_to_jr` still folds back to `djnz` whenever exact distance fits).
                let in_range = block_byte_start
                    .get(target)
                    .is_some_and(|&t_pos| cur_bytes.saturating_sub(t_pos) <= 115);
                if in_range {
                    asm.emit_instruction(LirInst::Djnz(target_lbl)).unwrap();
                } else {
                    asm.emit_instruction(LirInst::Dec8(Op8::Reg(Reg8::B)))
                        .unwrap();
                    asm.emit_instruction(LirInst::Jp {
                        cond: Some(Cond::NZ),
                        target: target_lbl,
                    })
                    .unwrap();
                }
                if next_bb_id != Some(*fallthrough) {
                    asm.emit_instruction(LirInst::Jp {
                        cond: None,
                        target: func.block_label(*fallthrough),
                    })
                    .unwrap();
                }
            }
            VmirTerm::Ret { cond, vals } => {
                if emit_save_iy {
                    asm.emit_instruction(LirInst::Pop(Reg16::IY)).unwrap();
                }
                if func.save_ix {
                    asm.emit_instruction(LirInst::Pop(Reg16::IX)).unwrap();
                }
                asm.emit_annotated(LirInst::Ret(*cond), None, vmir_ret_live_annot(func, vals))
                    .unwrap();
            }
            VmirTerm::Reti => {
                if let Some(plan) = ctx.isr_frame {
                    plan.emit_epilogue(asm);
                    asm.emit_instruction(LirInst::Ei).unwrap();
                }
                asm.emit_instruction(LirInst::Reti).unwrap();
            }
            VmirTerm::JpInd(v) => {
                let r = reg16_of(func, *v)?.base_lir();
                asm.emit_instruction(LirInst::JpInd(r)).unwrap();
            }
            VmirTerm::Unreachable => {
                asm.emit_instruction(LirInst::Halt).unwrap();
            }
        }
    }

    Ok(())
}

/// Computes exact physical `RegMask` live immediately after each instruction in `bb`.
fn compute_bb_phys_live_after(
    func: &VmirFunction,
    bb: &VmirBlock,
    live_out: RegMask,
) -> Vec<RegMask> {
    let mut after = vec![RegMask::NONE; bb.insts.len()];
    let (mut tr, mut tw) = (RegMask::NONE, RegMask::NONE);
    bb.term.for_each_use(|v| {
        if let Some(loc) = func.allocated.get(&v) {
            tr = tr.union(loc.mask());
        }
    });
    bb.term.for_each_def(|v| {
        if let Some(loc) = func.allocated.get(&v) {
            tw = tw.union(loc.mask());
        }
    });
    if let VmirTerm::Ret { vals, .. } = &bb.term {
        for &(_, loc) in vals {
            tr = tr.union(loc.mask());
        }
    }
    let mut live = RegMask(live_out.0 & !tw.0).union(tr);
    for (ii, inst) in bb.insts.iter().enumerate().rev() {
        after[ii] = live;
        let (mut r, mut w) = (RegMask::NONE, RegMask::NONE);
        inst.for_each_use(|v| {
            if let Some(loc) = func.allocated.get(&v) {
                r = r.union(loc.mask());
            }
        });
        inst.for_each_def(|v| {
            if let Some(loc) = func.allocated.get(&v) {
                w = w.union(loc.mask());
            }
        });
        match inst {
            VmirInst::Call {
                args,
                rets,
                clobbers,
                ..
            }
            | VmirInst::CallInd {
                args,
                rets,
                clobbers,
                ..
            } => {
                for &(_, loc) in args {
                    r = r.union(loc.mask());
                }
                for &(_, loc) in rets {
                    w = w.union(loc.mask());
                }
                w = w.union(*clobbers);
            }
            VmirInst::InlineAsm {
                uses,
                defs,
                clobbers,
                ..
            } => {
                for &(_, loc) in uses {
                    r = r.union(loc.mask());
                }
                for &(_, loc) in defs {
                    w = w.union(loc.mask());
                }
                w = w.union(*clobbers);
            }
            VmirInst::Ldi | VmirInst::Ldir => {
                let m = RegMask::HL.union(RegMask::DE).union(RegMask::BC);
                r = r.union(m);
                w = w.union(m);
            }
            VmirInst::ExDeHl => {
                let m = RegMask::DE.union(RegMask::HL);
                r = r.union(m);
                w = w.union(m);
            }
            _ => {}
        }
        live = RegMask(live.0 & !w.0).union(r);
    }
    after
}

/// Lowers `Shift8(Sla | Rlc | Rrc, r, s); Mov8(A, r)` into `ld a, s; add a, a` (or `rlca`/
/// `rrca`) when `r` is a non-`A` register dead after the copy and the discarded flags (`PV`/`H`
/// for `add a, a`, `SZP` for `rlca`/`rrca`) are dead, saving 1–2 bytes and 4–8 T-states.
#[allow(clippy::too_many_arguments)]
fn try_lower_shift_to_acc(
    func: &VmirFunction,
    bi: usize,
    ii: usize,
    win: &[VmirInst],
    live_after: RegMask,
    flags: &FlagLiveness,
    vcfg: &VmirCfg,
    asm: &mut LirEmission,
) -> Result<bool, String> {
    let (
        VmirInst::Shift8 {
            op,
            dst: sd,
            src: ss,
        },
        VmirInst::Mov8 { dst: md, src: ms },
    ) = (&win[0], &win[1])
    else {
        return Ok(false);
    };
    let (
        Some(&PhysLoc::Reg8(dr)),
        Some(&PhysLoc::Reg8(sr)),
        Some(&PhysLoc::Reg8(ar)),
        Some(&PhysLoc::Reg8(mr)),
    ) = (
        func.allocated.get(sd),
        func.allocated.get(ss),
        func.allocated.get(md),
        func.allocated.get(ms),
    )
    else {
        return Ok(false);
    };
    if !ar.is_af_bank() || dr.is_af_bank() || dr != mr || live_after.intersects(dr.mask()) {
        return Ok(false);
    }
    if sr.is_af_bank() && sr != ar {
        return Ok(false);
    }
    let acc_inst = match op {
        ShiftOp::Sla if flags.pv_dead_after(func, vcfg, bi, ii) => LirInst::Alu8 {
            op: AluOp8::Add,
            src: Op8::Reg(Reg8::A),
        },
        ShiftOp::Rlc if flags.szp_dead_after(func, vcfg, bi, ii) => LirInst::Rlca,
        ShiftOp::Rrc if flags.szp_dead_after(func, vcfg, bi, ii) => LirInst::Rrca,
        _ => return Ok(false),
    };
    if !sr.is_af_bank() {
        asm.emit_instruction(LirInst::Ld8 {
            dst: Reg8::A,
            src: Op8::Reg(sr.base_lir()),
        })
        .unwrap();
    }
    asm.emit_instruction(acc_inst).unwrap();
    Ok(true)
}

/// Commutes `Mov16(IX/IY, gpr); Const16/FrameAddr(c, sym); Add16(IX/IY, IX/IY, c)` into
/// `ld ix/iy, sym; [ex de, hl | ld c_hi, h; ld c_lo, l]; add ix/iy, rr` when `c`'s physical
/// register is dead after `Add16`, eliminating `push rr; pop ix/iy` stack traffic.
fn try_lower_commuted_idx_const_add(
    func: &VmirFunction,
    frame_addrs: &HashMap<FrameSlotId, SymExpr>,
    win: &[VmirInst],
    live_after: RegMask,
    asm: &mut LirEmission,
) -> Result<bool, String> {
    let (
        VmirInst::Mov16 { dst: d, src: s },
        const_inst,
        VmirInst::Add16 {
            dst: d2,
            lhs: d3,
            rhs: c2,
        },
    ) = (&win[0], &win[1], &win[2])
    else {
        return Ok(false);
    };
    let c = match const_inst {
        VmirInst::Const16 { dst, .. } | VmirInst::FrameAddr { dst, .. } => *dst,
        _ => return Ok(false),
    };
    if *c2 != c {
        return Ok(false);
    }
    let idx_r = reg16_of(func, *d)?;
    if !matches!(idx_r, PhysReg16::IX | PhysReg16::IY)
        || reg16_of(func, *d2)? != idx_r
        || reg16_of(func, *d3)? != idx_r
    {
        return Ok(false);
    }
    let c_reg = reg16_of(func, c)?;
    if !matches!(
        c_reg,
        PhysReg16::BC | PhysReg16::DE | PhysReg16::BCAlt | PhysReg16::DEAlt
    ) || live_after.intersects(c_reg.mask())
    {
        return Ok(false);
    }
    let s_reg = reg16_of(func, *s)?;
    if !s_reg.is_gpr_bank() || s_reg.bank() != c_reg.bank() {
        return Ok(false);
    }
    let sym_expr = match const_inst {
        VmirInst::Const16 { val, .. } => val.clone(),
        VmirInst::FrameAddr { slot, offset, .. } => frame_expr(func, frame_addrs, *slot, *offset)?,
        _ => unreachable!(),
    };
    let idx_lir = idx_r.base_lir();
    match s_reg {
        PhysReg16::BC | PhysReg16::DE | PhysReg16::BCAlt | PhysReg16::DEAlt => {
            asm.emit_instruction(LirInst::Ld16Imm {
                dst: idx_lir,
                val: sym_expr,
            })
            .unwrap();
            asm.emit_instruction(LirInst::Add16 {
                dst: idx_lir,
                src: s_reg.base_lir(),
            })
            .unwrap();
        }
        PhysReg16::HL | PhysReg16::HLAlt => {
            let c_lir = c_reg.base_lir();
            let clob_known = func.bank_switched || func.clobber_mask != RegMask::NONE;
            let can_ex_de_hl = c_lir == Reg16::DE
                && !live_after.intersects(s_reg.mask())
                && (!clob_known || func.clobber_mask.contains(s_reg.mask()));
            asm.emit_instruction(LirInst::Ld16Imm {
                dst: idx_lir,
                val: sym_expr,
            })
            .unwrap();
            if can_ex_de_hl {
                asm.emit_instruction(LirInst::ExDeHl).unwrap();
            } else {
                let (ch, cl) = c_reg.halves().unwrap();
                asm.emit_instruction(LirInst::Ld8 {
                    dst: ch.base_lir(),
                    src: Op8::Reg(Reg8::H),
                })
                .unwrap();
                asm.emit_instruction(LirInst::Ld8 {
                    dst: cl.base_lir(),
                    src: Op8::Reg(Reg8::L),
                })
                .unwrap();
            }
            asm.emit_instruction(LirInst::Add16 {
                dst: idx_lir,
                src: c_lir,
            })
            .unwrap();
        }
        PhysReg16::IX | PhysReg16::IY => return Ok(false),
    }
    Ok(true)
}

fn lower_inst(
    program: Option<&aun_ir::IrProgram>,
    func: &VmirFunction,
    frame_addrs: &HashMap<FrameSlotId, SymExpr>,
    inst: &VmirInst,
    ictx: InstLowerCtx,
    asm_uid: &mut u32,
    asm: &mut LirEmission,
) -> Result<(), String> {
    match inst {
        VmirInst::Mov8 { dst, src } => {
            let d = reg8_of(func, *dst)?;
            let s = reg8_of(func, *src)?;
            if d != s {
                asm.emit_instruction(LirInst::Ld8 {
                    dst: d,
                    src: Op8::Reg(s),
                })
                .unwrap();
            }
        }
        VmirInst::Mov16 { dst, src } => {
            emit_mov16(asm, reg16_of(func, *dst)?, reg16_of(func, *src)?);
        }
        VmirInst::Const8 { dst, val } => {
            let d = reg8_of(func, *dst)?;
            if *val == 0 && d == Reg8::A && ictx.flags_dead {
                asm.emit_instruction(LirInst::Alu8 {
                    op: AluOp8::Xor,
                    src: Op8::Reg(Reg8::A),
                })
                .unwrap();
            } else {
                asm.emit_instruction(LirInst::Ld8 {
                    dst: d,
                    src: Op8::Imm(*val),
                })
                .unwrap();
            }
        }
        VmirInst::ConstHi8 { dst, addr } => {
            let dst = reg8_of(func, *dst)?;
            asm.emit_instruction(match addr {
                SymExpr::Addr(a) => LirInst::Ld8 {
                    dst,
                    src: Op8::Imm((a >> 8) as u8),
                },
                sym => LirInst::Ld8SymHi {
                    dst,
                    sym: sym.clone(),
                },
            })
            .unwrap();
        }
        VmirInst::Const16 { dst, val } => {
            let d = reg16_of(func, *dst)?.base_lir();
            asm.emit_instruction(LirInst::Ld16Imm {
                dst: d,
                val: val.clone(),
            })
            .unwrap();
        }
        VmirInst::FrameAddr { dst, slot, offset } => {
            let d = reg16_of(func, *dst)?.base_lir();
            let expr = frame_expr(func, frame_addrs, *slot, *offset)?;
            asm.emit_instruction(LirInst::Ld16Imm { dst: d, val: expr })
                .unwrap();
        }
        VmirInst::LoadFrame8 { dst, slot, offset } => {
            let expr = frame_expr(func, frame_addrs, *slot, *offset)?;
            emit_load_mem8(func, asm, reg8_of(func, *dst)?, expr)?;
        }
        VmirInst::StoreFrame8 { slot, offset, src } => {
            let expr = frame_expr(func, frame_addrs, *slot, *offset)?;
            emit_store_mem8(func, asm, expr, reg8_of(func, *src)?)?;
        }
        VmirInst::LoadFrame16 { dst, slot, offset } => {
            let d = reg16_of(func, *dst)?.base_lir();
            let expr = frame_expr(func, frame_addrs, *slot, *offset)?;
            asm.emit_instruction(LirInst::Ld16Mem { dst: d, addr: expr })
                .unwrap();
        }
        VmirInst::StoreFrame16 { slot, offset, src } => {
            let s = reg16_of(func, *src)?.base_lir();
            let expr = frame_expr(func, frame_addrs, *slot, *offset)?;
            asm.emit_instruction(LirInst::St16Mem { addr: expr, src: s })
                .unwrap();
        }
        VmirInst::LoadMem8 { dst, addr } => {
            emit_load_mem8(func, asm, reg8_of(func, *dst)?, addr.clone())?;
        }
        VmirInst::StoreMem8 { addr, src } => {
            emit_store_mem8(func, asm, addr.clone(), reg8_of(func, *src)?)?;
        }
        VmirInst::LoadMem16 { dst, addr } => {
            let d = reg16_of(func, *dst)?.base_lir();
            asm.emit_instruction(LirInst::Ld16Mem {
                dst: d,
                addr: addr.clone(),
            })
            .unwrap();
        }
        VmirInst::StoreMem16 { addr, src } => {
            let s = reg16_of(func, *src)?.base_lir();
            asm.emit_instruction(LirInst::St16Mem {
                addr: addr.clone(),
                src: s,
            })
            .unwrap();
        }
        VmirInst::LoadInd8 { dst, base, disp } => {
            let d = reg8_of(func, *dst)?;
            let b = reg16_of(func, *base)?;
            match b {
                PhysReg16::HL | PhysReg16::HLAlt => {
                    asm.emit_instruction(LirInst::Ld8 {
                        dst: d,
                        src: Op8::HlInd,
                    })
                    .unwrap();
                }
                PhysReg16::BC | PhysReg16::BCAlt | PhysReg16::DE | PhysReg16::DEAlt
                    if d == Reg8::A && *disp == 0 =>
                {
                    asm.emit_instruction(LirInst::LdAInd16(b.base_lir()))
                        .unwrap();
                }
                PhysReg16::IX | PhysReg16::IY => {
                    asm.emit_instruction(LirInst::Ld8 {
                        dst: d,
                        src: Op8::Indexed(b.index_reg().unwrap(), *disp),
                    })
                    .unwrap();
                }
                other => {
                    return Err(format!(
                        "{}: illegal LoadInd8 dst={d:?} base={other:?} disp={disp}",
                        func.name
                    ));
                }
            }
        }
        VmirInst::StoreInd8 { base, disp, src } => {
            let b = reg16_of(func, *base)?;
            match b {
                PhysReg16::HL | PhysReg16::HLAlt => {
                    let s = op8_of(func, *src)?;
                    asm.emit_instruction(LirInst::StHlInd8 { src: s }).unwrap();
                }
                PhysReg16::BC | PhysReg16::BCAlt | PhysReg16::DE | PhysReg16::DEAlt
                    if *disp == 0
                        && matches!(src, VOp8::VReg(v) if reg8_of(func, *v).ok() == Some(Reg8::A)) =>
                {
                    asm.emit_instruction(LirInst::StInd16A(b.base_lir()))
                        .unwrap();
                }
                PhysReg16::IX | PhysReg16::IY => {
                    let s = op8_of(func, *src)?;
                    asm.emit_instruction(LirInst::LdInd8 {
                        reg: b.index_reg().unwrap(),
                        disp: *disp,
                        src: s,
                    })
                    .unwrap();
                }
                other => {
                    return Err(format!(
                        "{}: illegal StoreInd8 base={other:?} disp={disp}",
                        func.name
                    ));
                }
            }
        }
        VmirInst::LoadInd16 { dst, base, disp } => {
            let d = reg16_of(func, *dst)?;
            let b = reg16_of(func, *base)?;
            let Some((dh, dl)) = d.halves() else {
                return Err(format!("{}: LoadInd16 dst cannot be {d:?}", func.name));
            };
            if let Some(ir) = b.index_reg() {
                let d_hi = disp
                    .checked_add(1)
                    .ok_or_else(|| format!("{}: LoadInd16 disp overflow", func.name))?;
                asm.emit_instruction(LirInst::Ld8 {
                    dst: dl.base_lir(),
                    src: Op8::Indexed(ir, *disp),
                })
                .unwrap();
                asm.emit_instruction(LirInst::Ld8 {
                    dst: dh.base_lir(),
                    src: Op8::Indexed(ir, d_hi),
                })
                .unwrap();
            } else if matches!(b, PhysReg16::HL | PhysReg16::HLAlt) && *disp == 0 {
                if d != b {
                    asm.emit_instruction(LirInst::Ld8 {
                        dst: dl.base_lir(),
                        src: Op8::HlInd,
                    })
                    .unwrap();
                    asm.emit_instruction(LirInst::Inc16(Reg16::HL)).unwrap();
                    asm.emit_instruction(LirInst::Ld8 {
                        dst: dh.base_lir(),
                        src: Op8::HlInd,
                    })
                    .unwrap();
                    if ictx.live_across.intersects(b.mask()) {
                        asm.emit_instruction(LirInst::Dec16(Reg16::HL)).unwrap();
                    }
                } else {
                    // Self-load `hl = *(hl)`: use dead & clobber-legal `A` (or GPR), else wrap `push af`/`pop af`.
                    let clob_known = func.bank_switched || func.clobber_mask != RegMask::NONE;
                    let cur_a = if ictx.cur_af == RegBank::Main {
                        PhysReg8::A
                    } else {
                        PhysReg8::AAlt
                    };
                    let gpr_cands = if ictx.cur_gpr == RegBank::Main {
                        [PhysReg8::C, PhysReg8::B, PhysReg8::E, PhysReg8::D]
                    } else {
                        [
                            PhysReg8::CAlt,
                            PhysReg8::BAlt,
                            PhysReg8::EAlt,
                            PhysReg8::DAlt,
                        ]
                    };
                    let scratch = std::iter::once(cur_a).chain(gpr_cands).find(|r| {
                        !ictx.live_across.intersects(r.mask())
                            && (!clob_known || func.clobber_mask.contains(r.mask()))
                    });
                    if let Some(tmp) = scratch {
                        let r = tmp.base_lir();
                        asm.emit_instruction(LirInst::Ld8 {
                            dst: r,
                            src: Op8::HlInd,
                        })
                        .unwrap();
                        asm.emit_instruction(LirInst::Inc16(Reg16::HL)).unwrap();
                        asm.emit_instruction(LirInst::Ld8 {
                            dst: Reg8::H,
                            src: Op8::HlInd,
                        })
                        .unwrap();
                        asm.emit_instruction(LirInst::Ld8 {
                            dst: Reg8::L,
                            src: Op8::Reg(r),
                        })
                        .unwrap();
                    } else {
                        asm.emit_instruction(LirInst::Push(Reg16::AF)).unwrap();
                        asm.emit_instruction(LirInst::Ld8 {
                            dst: Reg8::A,
                            src: Op8::HlInd,
                        })
                        .unwrap();
                        asm.emit_instruction(LirInst::Inc16(Reg16::HL)).unwrap();
                        asm.emit_instruction(LirInst::Ld8 {
                            dst: Reg8::H,
                            src: Op8::HlInd,
                        })
                        .unwrap();
                        asm.emit_instruction(LirInst::Ld8 {
                            dst: Reg8::L,
                            src: Op8::Reg(Reg8::A),
                        })
                        .unwrap();
                        asm.emit_instruction(LirInst::Pop(Reg16::AF)).unwrap();
                    }
                }
            } else {
                return Err(format!(
                    "{}: LoadInd16 requires IX/IY (or HL/HL' with disp==0) base, got {b:?} disp={disp}",
                    func.name
                ));
            }
        }
        VmirInst::StoreInd16 { base, disp, src } => {
            let s = reg16_of(func, *src)?;
            let b = reg16_of(func, *base)?;
            let Some((sh, sl)) = s.halves() else {
                return Err(format!("{}: StoreInd16 src cannot be {s:?}", func.name));
            };
            if let Some(ir) = b.index_reg() {
                let d_hi = disp
                    .checked_add(1)
                    .ok_or_else(|| format!("{}: StoreInd16 disp overflow", func.name))?;
                asm.emit_instruction(LirInst::LdInd8 {
                    reg: ir,
                    disp: *disp,
                    src: Op8::Reg(sl.base_lir()),
                })
                .unwrap();
                asm.emit_instruction(LirInst::LdInd8 {
                    reg: ir,
                    disp: d_hi,
                    src: Op8::Reg(sh.base_lir()),
                })
                .unwrap();
            } else if matches!(b, PhysReg16::HL | PhysReg16::HLAlt) && *disp == 0 && s != b {
                asm.emit_instruction(LirInst::StHlInd8 {
                    src: Op8::Reg(sl.base_lir()),
                })
                .unwrap();
                asm.emit_instruction(LirInst::Inc16(Reg16::HL)).unwrap();
                asm.emit_instruction(LirInst::StHlInd8 {
                    src: Op8::Reg(sh.base_lir()),
                })
                .unwrap();
                if ictx.live_across.intersects(b.mask()) {
                    asm.emit_instruction(LirInst::Dec16(Reg16::HL)).unwrap();
                }
            } else {
                return Err(format!(
                    "{}: StoreInd16 requires IX/IY (or HL/HL' with disp==0 and src!=base), got base={b:?} src={s:?} disp={disp}",
                    func.name
                ));
            }
        }
        VmirInst::Alu8 { op, rhs, .. } => {
            let r = op8_of(func, *rhs)?;
            asm.emit_instruction(LirInst::Alu8 { op: *op, src: r })
                .unwrap();
        }
        VmirInst::Inc8 { dst, src } => {
            let d = reg8_of(func, *dst)?;
            let s = reg8_of(func, *src)?;
            if d != s {
                asm.emit_instruction(LirInst::Ld8 {
                    dst: d,
                    src: Op8::Reg(s),
                })
                .unwrap();
            }
            asm.emit_instruction(LirInst::Inc8(Op8::Reg(d))).unwrap();
        }
        VmirInst::Dec8 { dst, src } => {
            let d = reg8_of(func, *dst)?;
            let s = reg8_of(func, *src)?;
            if d != s {
                asm.emit_instruction(LirInst::Ld8 {
                    dst: d,
                    src: Op8::Reg(s),
                })
                .unwrap();
            }
            asm.emit_instruction(LirInst::Dec8(Op8::Reg(d))).unwrap();
        }
        VmirInst::Inc16 { dst, src } => {
            let d = reg16_of(func, *dst)?;
            let s = reg16_of(func, *src)?;
            emit_mov16(asm, d, s);
            asm.emit_instruction(LirInst::Inc16(d.base_lir())).unwrap();
        }
        VmirInst::Dec16 { dst, src } => {
            let d = reg16_of(func, *dst)?;
            let s = reg16_of(func, *src)?;
            emit_mov16(asm, d, s);
            asm.emit_instruction(LirInst::Dec16(d.base_lir())).unwrap();
        }
        VmirInst::Add16 { dst, lhs, rhs } => {
            let d = reg16_of(func, *dst)?;
            let l = reg16_of(func, *lhs)?;
            let r = reg16_of(func, *rhs)?;
            emit_mov16(asm, d, l);
            asm.emit_instruction(LirInst::Add16 {
                dst: d.base_lir(),
                src: r.base_lir(),
            })
            .unwrap();
        }
        VmirInst::AdcHl { dst, lhs, rhs } => {
            let d = reg16_of(func, *dst)?;
            let l = reg16_of(func, *lhs)?;
            let r = reg16_of(func, *rhs)?;
            emit_mov16(asm, d, l);
            asm.emit_instruction(LirInst::AdcHl { src: r.base_lir() })
                .unwrap();
        }
        VmirInst::SbcHl { dst, lhs, rhs } => {
            let d = reg16_of(func, *dst)?;
            let l = reg16_of(func, *lhs)?;
            let r = reg16_of(func, *rhs)?;
            emit_mov16(asm, d, l);
            asm.emit_instruction(LirInst::SbcHl { src: r.base_lir() })
                .unwrap();
        }
        VmirInst::Shift8 { op, dst, src } => {
            let d = reg8_of(func, *dst)?;
            let s = reg8_of(func, *src)?;
            if d != s {
                asm.emit_instruction(LirInst::Ld8 {
                    dst: d,
                    src: Op8::Reg(s),
                })
                .unwrap();
            }
            if d == Reg8::A && *op == ShiftOp::Sla && ictx.pv_flags_dead {
                asm.emit_instruction(LirInst::Alu8 {
                    op: AluOp8::Add,
                    src: Op8::Reg(Reg8::A),
                })
                .unwrap();
            } else if d == Reg8::A
                && matches!(op, ShiftOp::Rrc | ShiftOp::Rlc)
                && ictx.szp_flags_dead
            {
                asm.emit_instruction(if *op == ShiftOp::Rrc {
                    LirInst::Rrca
                } else {
                    LirInst::Rlca
                })
                .unwrap();
            } else {
                asm.emit_instruction(LirInst::Shift8 {
                    op: *op,
                    target: Op8::Reg(d),
                })
                .unwrap();
            }
        }
        VmirInst::Bit { bit, target } => {
            let t = op8_of(func, *target)?;
            asm.emit_instruction(LirInst::Bit {
                bit: *bit,
                target: t,
            })
            .unwrap();
        }
        VmirInst::Set { bit, dst, src } => {
            let d = reg8_of(func, *dst)?;
            let s = reg8_of(func, *src)?;
            if d != s {
                asm.emit_instruction(LirInst::Ld8 {
                    dst: d,
                    src: Op8::Reg(s),
                })
                .unwrap();
            }
            if d == Reg8::A && ictx.flags_dead {
                asm.emit_instruction(LirInst::Alu8 {
                    op: AluOp8::Or,
                    src: Op8::Imm(1u8 << *bit),
                })
                .unwrap();
            } else {
                asm.emit_instruction(LirInst::Set {
                    bit: *bit,
                    target: Op8::Reg(d),
                })
                .unwrap();
            }
        }
        VmirInst::Res { bit, dst, src } => {
            let d = reg8_of(func, *dst)?;
            let s = reg8_of(func, *src)?;
            if d != s {
                asm.emit_instruction(LirInst::Ld8 {
                    dst: d,
                    src: Op8::Reg(s),
                })
                .unwrap();
            }
            if d == Reg8::A && ictx.flags_dead {
                asm.emit_instruction(LirInst::Alu8 {
                    op: AluOp8::And,
                    src: Op8::Imm(!(1u8 << *bit)),
                })
                .unwrap();
            } else {
                asm.emit_instruction(LirInst::Res {
                    bit: *bit,
                    target: Op8::Reg(d),
                })
                .unwrap();
            }
        }
        VmirInst::RmwInd { op, base, disp } => {
            let target = op8_of(
                func,
                VOp8::Ind {
                    base: *base,
                    disp: *disp,
                },
            )?;
            asm.emit_instruction(match *op {
                MemRmw::Set(bit) => LirInst::Set { bit, target },
                MemRmw::Res(bit) => LirInst::Res { bit, target },
                MemRmw::Inc => LirInst::Inc8(target),
                MemRmw::Dec => LirInst::Dec8(target),
            })
            .unwrap();
        }
        VmirInst::Neg { .. } => asm.emit_instruction(LirInst::Neg).unwrap(),
        VmirInst::Cpl { .. } => asm.emit_instruction(LirInst::Cpl).unwrap(),
        VmirInst::Rlca { .. } => asm.emit_instruction(LirInst::Rlca).unwrap(),
        VmirInst::Rrca { .. } => asm.emit_instruction(LirInst::Rrca).unwrap(),
        VmirInst::Rla { .. } => asm.emit_instruction(LirInst::Rla).unwrap(),
        VmirInst::Rra { .. } => asm.emit_instruction(LirInst::Rra).unwrap(),
        VmirInst::PairSplit { hi, lo, src } => {
            let s = reg16_of(func, *src)?;
            let (sh, sl) = s
                .halves()
                .ok_or_else(|| format!("{}: PairSplit src cannot be {s:?}", func.name))?;
            emit_parallel_mov8_pair(
                func,
                asm,
                (reg8_of(func, *hi)?, reg8_of(func, *lo)?),
                (sh.base_lir(), sl.base_lir()),
            )?;
        }
        VmirInst::PairJoin { dst, hi, lo } => {
            let d = reg16_of(func, *dst)?;
            let (dh, dl) = d
                .halves()
                .ok_or_else(|| format!("{}: PairJoin dst cannot be {d:?}", func.name))?;
            emit_parallel_mov8_pair(
                func,
                asm,
                (dh.base_lir(), dl.base_lir()),
                (reg8_of(func, *hi)?, reg8_of(func, *lo)?),
            )?;
        }
        VmirInst::Call {
            target,
            args,
            caller_save,
            ..
        } => {
            if caller_save.contains(RegMask::BC) {
                asm.emit_instruction(LirInst::Push(Reg16::BC)).unwrap();
            }
            if caller_save.contains(RegMask::DE) {
                asm.emit_instruction(LirInst::Push(Reg16::DE)).unwrap();
            }
            let uses = vmir_call_uses_annot(args);
            asm.emit_annotated(
                LirInst::Call {
                    cond: None,
                    target: target.clone(),
                },
                Some(uses),
                None,
            )
            .unwrap();
            if ictx.call_has_stack_args
                && let Some(line) = asm.lines_mut().last_mut()
            {
                line.annotations.stack_args = true;
            }
            if caller_save.contains(RegMask::DE) {
                asm.emit_instruction(LirInst::Pop(Reg16::DE)).unwrap();
            }
            if caller_save.contains(RegMask::BC) {
                asm.emit_instruction(LirInst::Pop(Reg16::BC)).unwrap();
            }
        }
        VmirInst::CallInd { target, helper, .. } => {
            let r = reg16_of(func, *target)?;
            if helper.starts_with("__aun_jp_hl") && r != PhysReg16::HL {
                return Err(format!(
                    "{}: CallInd helper `{helper}` requires target in HL, got {r:?}",
                    func.name
                ));
            }
            if helper.starts_with("__aun_jp_iy") && r != PhysReg16::IY {
                return Err(format!(
                    "{}: CallInd helper `{helper}` requires target in IY, got {r:?}",
                    func.name
                ));
            }
            asm.emit_instruction(LirInst::Call {
                cond: None,
                target: helper.clone(),
            })
            .unwrap();
            if ictx.call_has_stack_args
                && let Some(line) = asm.lines_mut().last_mut()
            {
                line.annotations.stack_args = true;
            }
        }
        VmirInst::Push16(v) | VmirInst::SaveWord(v) => {
            let r = reg16_of(func, *v)?.base_lir();
            asm.emit_instruction(LirInst::Push(r)).unwrap();
        }
        VmirInst::SaveByte(v) => {
            let pair = pair_of_byte(reg8_of(func, *v)?);
            asm.emit_instruction(LirInst::Push(pair)).unwrap();
        }
        VmirInst::RestoreByte(v) => {
            let pair = pair_of_byte(reg8_of(func, *v)?);
            asm.emit_instruction(LirInst::Pop(pair)).unwrap();
        }
        VmirInst::PushByte8(v) => {
            let r = reg8_of(func, *v)?;
            if r != Reg8::A {
                return Err(format!("{}: PushByte8 requires A/A', got {r:?}", func.name));
            }
            asm.emit_instruction(LirInst::Push(Reg16::AF)).unwrap();
            asm.emit_instruction(LirInst::Inc16(Reg16::SP)).unwrap();
        }
        VmirInst::Pop16(v) | VmirInst::RestoreWord(v) => {
            let r = reg16_of(func, *v)?.base_lir();
            asm.emit_instruction(LirInst::Pop(r)).unwrap();
        }
        VmirInst::PushAf(_) | VmirInst::SaveAcc(_) => {
            asm.emit_instruction(LirInst::Push(Reg16::AF)).unwrap()
        }
        VmirInst::PopAf(_) | VmirInst::RestoreAcc(_) => {
            asm.emit_instruction(LirInst::Pop(Reg16::AF)).unwrap()
        }
        VmirInst::ClearCarry => asm
            .emit_instruction(LirInst::Alu8 {
                op: AluOp8::Or,
                src: Op8::Reg(Reg8::A),
            })
            .unwrap(),
        VmirInst::ExAf => asm.emit_instruction(LirInst::ExAf).unwrap(),
        VmirInst::Exx => asm.emit_instruction(LirInst::Exx).unwrap(),
        VmirInst::ExDeHl => asm.emit_instruction(LirInst::ExDeHl).unwrap(),
        VmirInst::Ldi => asm.emit_instruction(LirInst::Ldi).unwrap(),
        VmirInst::Ldir => asm.emit_instruction(LirInst::Ldir).unwrap(),
        VmirInst::Di => asm.emit_instruction(LirInst::Di).unwrap(),
        VmirInst::Ei => asm.emit_instruction(LirInst::Ei).unwrap(),
        VmirInst::Nop => asm.emit_instruction(LirInst::Nop).unwrap(),
        VmirInst::PortIn { port, .. } => asm.emit_instruction(LirInst::InAImm(*port)).unwrap(),
        VmirInst::PortOut { port, .. } => asm.emit_instruction(LirInst::OutImmA(*port)).unwrap(),
        VmirInst::PortInReg { port, dst } => {
            let p = reg8_of(func, *port)?;
            let d = reg8_of(func, *dst)?;
            if p != Reg8::C || d != Reg8::A {
                return Err(format!(
                    "{}: PortInReg requires port in C/C' and dst in A/A', got port={p:?} dst={d:?}",
                    func.name
                ));
            }
            asm.emit_instruction(LirInst::InAC).unwrap();
        }
        VmirInst::PortOutReg { port, src } => {
            let p = reg8_of(func, *port)?;
            let s = reg8_of(func, *src)?;
            if p != Reg8::C || s != Reg8::A {
                return Err(format!(
                    "{}: PortOutReg requires port in C/C' and src in A/A', got port={p:?} src={s:?}",
                    func.name
                ));
            }
            asm.emit_instruction(LirInst::OutCA).unwrap();
        }
        VmirInst::VolatileBegin => asm.emit_region(LirRegion::VolatileBegin).unwrap(),
        VmirInst::VolatileEnd => asm.emit_region(LirRegion::VolatileEnd).unwrap(),
        VmirInst::InlineAsm {
            template,
            uses,
            defs,
            clobbers,
        } => {
            if template == "ldir" {
                asm.emit_instruction(LirInst::Ldir).unwrap();
                return Ok(());
            }
            let uid = *asm_uid;
            *asm_uid += 1;
            let expanded = if let Some(prog) = program {
                crate::codegen::expand_asm_template_for_program(prog, &func.sym, uid, template)
            } else {
                let empty = aun_ir::IrProgram::default();
                crate::codegen::expand_asm_template_for_program(&empty, &func.sym, uid, template)
            };
            let mut asm_uses_vec = Vec::new();
            let mut asm_uses_ok = true;
            for &(_, loc) in uses {
                if !push_phys_loc_reg8s(loc, &mut asm_uses_vec) {
                    asm_uses_ok = false;
                    break;
                }
            }
            let asm_uses = asm_uses_ok.then_some(asm_uses_vec);
            let mut asm_clob_vec = Vec::new();
            for &(_, loc) in defs {
                push_phys_loc_reg8s(loc, &mut asm_clob_vec);
            }
            push_regmask_reg8s(*clobbers, &mut asm_clob_vec);
            asm.emit_asm_begin(asm_uses, Some(asm_clob_vec)).unwrap();
            if expanded.contains('\n') {
                for line in expanded.lines() {
                    let t = line.trim();
                    if t.is_empty() {
                        continue;
                    }
                    if t.ends_with(':') && !t.starts_with(';') {
                        asm.emit_inline_fmt(format_args!("{t}")).unwrap();
                    } else {
                        asm.emit_inline_fmt(format_args!("    {t}")).unwrap();
                    }
                }
            } else {
                for line in expanded.split(';') {
                    let t = line.trim();
                    if t.is_empty() {
                        continue;
                    }
                    if t.ends_with(':') && !t.starts_with(';') {
                        asm.emit_inline_fmt(format_args!("{t}")).unwrap();
                    } else {
                        asm.emit_inline_fmt(format_args!("    {t}")).unwrap();
                    }
                }
            }
            asm.emit_region(LirRegion::AsmEnd).unwrap();
        }
    }
    Ok(())
}

fn emit_load_mem8(
    func: &VmirFunction,
    asm: &mut LirEmission,
    dst: Reg8,
    addr: SymExpr,
) -> Result<(), String> {
    if dst != Reg8::A {
        return Err(format!(
            "{}: direct LoadMem8/LoadFrame8 requires A/A' (zero hidden clobbers), got {dst:?}",
            func.name
        ));
    }
    asm.emit_instruction(LirInst::LdMem8 { dst: Reg8::A, addr })
        .unwrap();
    Ok(())
}

fn emit_store_mem8(
    func: &VmirFunction,
    asm: &mut LirEmission,
    addr: SymExpr,
    src: Reg8,
) -> Result<(), String> {
    if src != Reg8::A {
        return Err(format!(
            "{}: direct StoreMem8/StoreFrame8 requires A/A' (zero hidden clobbers), got {src:?}",
            func.name
        ));
    }
    asm.emit_instruction(LirInst::StMem8 { addr, src: Reg8::A })
        .unwrap();
    Ok(())
}

fn emit_parallel_mov8_pair(
    func: &VmirFunction,
    asm: &mut LirEmission,
    (dh, dl): (Reg8, Reg8),
    (sh, sl): (Reg8, Reg8),
) -> Result<(), String> {
    if dh == sh && dl == sl {
        return Ok(());
    }
    if dh == sl && dl == sh {
        return Err(format!(
            "{}: illegal in-place cross-swap ({dh:?}, {dl:?}) <- ({sh:?}, {sl:?}) without scratch",
            func.name
        ));
    }
    if dh != sl {
        if dh != sh {
            asm.emit_instruction(LirInst::Ld8 {
                dst: dh,
                src: Op8::Reg(sh),
            })
            .unwrap();
        }
        if dl != sl {
            asm.emit_instruction(LirInst::Ld8 {
                dst: dl,
                src: Op8::Reg(sl),
            })
            .unwrap();
        }
    } else {
        if dl != sl {
            asm.emit_instruction(LirInst::Ld8 {
                dst: dl,
                src: Op8::Reg(sl),
            })
            .unwrap();
        }
        if dh != sh {
            asm.emit_instruction(LirInst::Ld8 {
                dst: dh,
                src: Op8::Reg(sh),
            })
            .unwrap();
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests;
