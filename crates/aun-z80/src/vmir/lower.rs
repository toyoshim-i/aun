//! Lowers an allocated, bank-switched [`VmirFunction`] + resolved *Uchiguri* frame addresses
//! into pure typed [`LirEmission`].

use super::*;
use crate::lir::{LirEmission, LirInst, LirItem, LirRegion, Op8};
use std::collections::{BTreeSet, HashMap};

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
/// emitted from VMIR functions (#1012), mirroring legacy `codegen/inst/call.rs`.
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
    lower_vmir_to_lir_full(
        Some(program),
        Some(layout),
        ctx,
        &resolved,
        &frame_addrs,
        asm,
    )
}

/// Orders reachable blocks in greedy fallthrough order (entry block `0` always first) to
/// minimize redundant unconditional jumps and keep branch/loop continuations adjacent.
fn compute_vmir_emit_order(func: &VmirFunction) -> Vec<usize> {
    let nb = func.blocks.len();
    if nb <= 1 {
        return (0..nb).collect();
    }
    let id_to_idx: HashMap<VBlockId, usize> = func
        .blocks
        .iter()
        .enumerate()
        .map(|(i, b)| (b.id, i))
        .collect();
    // Compute reachability from entry block 0 so orphaned empty trampolines/rets are dropped.
    let mut reachable = vec![false; nb];
    let mut stack = vec![0usize];
    reachable[0] = true;
    while let Some(u) = stack.pop() {
        func.blocks[u].term.for_each_succ(|succ| {
            if let Some(&v) = id_to_idx.get(&succ)
                && !reachable[v]
            {
                reachable[v] = true;
                stack.push(v);
            }
        });
    }

    let mut placed = vec![false; nb];
    let mut order = Vec::with_capacity(nb);
    let mut cur = Some(0usize);
    while let Some(bi) = cur {
        placed[bi] = true;
        order.push(bi);
        let preferred = match func.blocks[bi].term {
            VmirTerm::Jump(t) => [Some(t), None],
            VmirTerm::CondJump {
                then_bb, else_bb, ..
            } => [Some(else_bb), Some(then_bb)],
            VmirTerm::Djnz {
                fallthrough,
                target,
                ..
            } => [Some(fallthrough), Some(target)],
            VmirTerm::Ret { .. } | VmirTerm::Reti | VmirTerm::JpInd(_) | VmirTerm::Unreachable => {
                [None, None]
            }
        };
        cur = preferred
            .into_iter()
            .flatten()
            .filter_map(|id| id_to_idx.get(&id).copied())
            .find(|&ni| reachable[ni] && !placed[ni])
            .or_else(|| (0..nb).find(|&ni| reachable[ni] && !placed[ni]));
    }
    order
}

/// Lowers `func` into `asm` using concrete `frame_addrs` resolved after register allocation.
pub fn lower_vmir_to_lir(
    func: &VmirFunction,
    frame_addrs: &HashMap<FrameSlotId, SymExpr>,
    asm: &mut LirEmission,
) -> Result<(), String> {
    lower_vmir_to_lir_full(None, None, &VmirEmitCtx::default(), func, frame_addrs, asm)
}

fn uchiguri_sym_expr(layout: &crate::uchiguri::RamLayout, addr: u16) -> SymExpr {
    if addr >= layout.ram_base && addr < layout.ram_end {
        let delta = addr.wrapping_sub(layout.ram_base);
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
}

fn emit_fixed_stack_prologue(
    program: &aun_ir::IrProgram,
    layout: &crate::uchiguri::RamLayout,
    ir_fn: &aun_ir::IrFunction,
    sp: VmirFixedStackPrologue,
    asm: &mut LirEmission,
) {
    let stack_params = &ir_fn.fixed_abi_stack_params;
    if sp.spill_p0
        && ir_fn.param_count > 0
        && !stack_params.contains(&0)
        && let Some(&p0_addr) = layout.slot_addrs.get(&(ir_fn.id, ir_fn.locals[0].id))
    {
        let m0 = uchiguri_sym_expr(layout, p0_addr);
        match program.type_size(&ir_fn.locals[0].ty) {
            1 => asm
                .emit_instruction(LirInst::StMem8 {
                    addr: m0,
                    src: Reg8::A,
                })
                .unwrap(),
            2 => asm
                .emit_instruction(LirInst::St16Mem {
                    addr: m0,
                    src: Reg16::HL,
                })
                .unwrap(),
            4 => {
                let m2 = uchiguri_sym_expr(layout, p0_addr.wrapping_add(2));
                asm.emit_instruction(LirInst::St16Mem {
                    addr: m0,
                    src: Reg16::DE,
                })
                .unwrap();
                asm.emit_instruction(LirInst::St16Mem {
                    addr: m2,
                    src: Reg16::HL,
                })
                .unwrap();
            }
            _ => {}
        }
    }
    if sp.spill_p1
        && ir_fn.param_count > 1
        && !stack_params.contains(&1)
        && let Some(&p1_addr) = layout.slot_addrs.get(&(ir_fn.id, ir_fn.locals[1].id))
    {
        let m1 = uchiguri_sym_expr(layout, p1_addr);
        match program.type_size(&ir_fn.locals[1].ty) {
            1 => {
                asm.emit_instruction(LirInst::Ld8 {
                    dst: Reg8::A,
                    src: Op8::Reg(Reg8::E),
                })
                .unwrap();
                asm.emit_instruction(LirInst::StMem8 {
                    addr: m1,
                    src: Reg8::A,
                })
                .unwrap();
            }
            2 => asm
                .emit_instruction(LirInst::St16Mem {
                    addr: m1,
                    src: Reg16::DE,
                })
                .unwrap(),
            _ => {}
        }
    }
    asm.emit_instruction(LirInst::Pop(Reg16::HL)).unwrap();
    let mut si = 0usize;
    while si < stack_params.len() {
        let p_idx = stack_params[si];
        let p = &ir_fn.locals[p_idx];
        let sz = program.type_size(&p.ty);
        let addr = layout.slot_addrs.get(&(ir_fn.id, p.id)).copied();
        if sz == 4 {
            asm.emit_instruction(LirInst::Pop(Reg16::BC)).unwrap();
            if let Some(a) = addr {
                asm.emit_instruction(LirInst::St16Mem {
                    addr: uchiguri_sym_expr(layout, a),
                    src: Reg16::BC,
                })
                .unwrap();
            }
            asm.emit_instruction(LirInst::Pop(Reg16::BC)).unwrap();
            if let Some(a) = addr {
                asm.emit_instruction(LirInst::St16Mem {
                    addr: uchiguri_sym_expr(layout, a.wrapping_add(2)),
                    src: Reg16::BC,
                })
                .unwrap();
            }
            si += 1;
        } else if sz == 2 {
            asm.emit_instruction(LirInst::Pop(Reg16::BC)).unwrap();
            if let Some(a) = addr {
                asm.emit_instruction(LirInst::St16Mem {
                    addr: uchiguri_sym_expr(layout, a),
                    src: Reg16::BC,
                })
                .unwrap();
            }
            si += 1;
        } else if si + 1 < stack_params.len()
            && program.type_size(&ir_fn.locals[stack_params[si + 1]].ty) == 1
        {
            let next_p = &ir_fn.locals[stack_params[si + 1]];
            let next_addr = layout.slot_addrs.get(&(ir_fn.id, next_p.id)).copied();
            asm.emit_instruction(LirInst::Pop(Reg16::BC)).unwrap();
            if let Some(a0) = addr {
                asm.emit_instruction(LirInst::Ld8 {
                    dst: Reg8::A,
                    src: Op8::Reg(Reg8::C),
                })
                .unwrap();
                asm.emit_instruction(LirInst::StMem8 {
                    addr: uchiguri_sym_expr(layout, a0),
                    src: Reg8::A,
                })
                .unwrap();
            }
            if let Some(a1) = next_addr {
                asm.emit_instruction(LirInst::Ld8 {
                    dst: Reg8::A,
                    src: Op8::Reg(Reg8::B),
                })
                .unwrap();
                asm.emit_instruction(LirInst::StMem8 {
                    addr: uchiguri_sym_expr(layout, a1),
                    src: Reg8::A,
                })
                .unwrap();
            }
            si += 2;
        } else {
            asm.emit_instruction(LirInst::Pop(Reg16::BC)).unwrap();
            asm.emit_instruction(LirInst::Dec16(Reg16::SP)).unwrap();
            if let Some(a0) = addr {
                asm.emit_instruction(LirInst::Ld8 {
                    dst: Reg8::A,
                    src: Op8::Reg(Reg8::C),
                })
                .unwrap();
                asm.emit_instruction(LirInst::StMem8 {
                    addr: uchiguri_sym_expr(layout, a0),
                    src: Reg8::A,
                })
                .unwrap();
            }
            si += 1;
        }
    }
    asm.emit_instruction(LirInst::Push(Reg16::HL)).unwrap();
}

fn emit_ix_fast_entry_wrapper(
    program: &aun_ir::IrProgram,
    layout: &crate::uchiguri::RamLayout,
    ir_fn: &aun_ir::IrFunction,
    sym: &str,
    fe: &VmirIxFastEntry,
    shared_muls: Option<&BTreeSet<u16>>,
    asm: &mut LirEmission,
) {
    let idx_slot = fe.idx_slot;
    if fe.save_ix {
        asm.emit_instruction(LirInst::Push(Reg16::IX)).unwrap();
    }
    let p0_sz = if ir_fn.param_count > 0 {
        program.type_size(&ir_fn.locals[0].ty)
    } else {
        0
    };
    let preserve_p0 = ir_fn.param_count > 0 && (idx_slot != 0 || !fe.hoist_param_dead_in_body);
    let preserve_p1 =
        (fe.uses_reg_param1 && (idx_slot != 1 || !fe.hoist_param_dead_in_body)) || fe.extra_uses_d;
    let preserve_p2 =
        (fe.uses_reg_param2 && (idx_slot != 2 || !fe.hoist_param_dead_in_body)) || fe.extra_uses_b;
    if preserve_p0 {
        match p0_sz {
            1 => asm.emit_instruction(LirInst::Push(Reg16::AF)).unwrap(),
            2 => asm.emit_instruction(LirInst::Push(Reg16::HL)).unwrap(),
            4 => {
                asm.emit_instruction(LirInst::Push(Reg16::HL)).unwrap();
                asm.emit_instruction(LirInst::Push(Reg16::DE)).unwrap();
            }
            _ => {}
        }
    }
    if preserve_p1 {
        asm.emit_instruction(LirInst::Push(Reg16::DE)).unwrap();
    }
    if preserve_p2 {
        asm.emit_instruction(LirInst::Push(Reg16::BC)).unwrap();
    }

    let idx_size = program.type_size(&ir_fn.locals[idx_slot as usize].ty);
    let small_u8_mul = crate::codegen::runtime::is_small_u8_array_mul(fe.len as u16, fe.elem_size);
    let use_mul_a =
        idx_size == 1 && !small_u8_mul && shared_muls.is_some_and(|m| m.contains(&fe.elem_size));
    let load_idx_slot_a = |asm: &mut LirEmission| {
        let sa = layout.slot_addrs[&(ir_fn.id, idx_slot)];
        asm.emit_instruction(LirInst::LdMem8 {
            dst: Reg8::A,
            addr: uchiguri_sym_expr(layout, sa),
        })
        .unwrap();
    };
    if small_u8_mul {
        if idx_slot == 0 {
            let (dst, src) = if idx_size == 1 {
                (Reg8::L, Reg8::A)
            } else {
                (Reg8::A, Reg8::L)
            };
            asm.emit_instruction(LirInst::Ld8 {
                dst,
                src: Op8::Reg(src),
            })
            .unwrap();
        } else if idx_slot == 1 && fe.uses_reg_param1 {
            asm.emit_instruction(LirInst::Ld8 {
                dst: Reg8::A,
                src: Op8::Reg(Reg8::E),
            })
            .unwrap();
            asm.emit_instruction(LirInst::Ld8 {
                dst: Reg8::L,
                src: Op8::Reg(Reg8::A),
            })
            .unwrap();
        } else if idx_slot == 2 && fe.uses_reg_param2 {
            asm.emit_instruction(LirInst::Ld8 {
                dst: Reg8::A,
                src: Op8::Reg(Reg8::C),
            })
            .unwrap();
            asm.emit_instruction(LirInst::Ld8 {
                dst: Reg8::L,
                src: Op8::Reg(Reg8::A),
            })
            .unwrap();
        } else {
            load_idx_slot_a(asm);
            asm.emit_instruction(LirInst::Ld8 {
                dst: Reg8::L,
                src: Op8::Reg(Reg8::A),
            })
            .unwrap();
        }
        crate::codegen::runtime::emit_mul_u8_const(fe.elem_size, "l", asm);
    } else if use_mul_a {
        if idx_slot == 1 && fe.uses_reg_param1 {
            asm.emit_instruction(LirInst::Ld8 {
                dst: Reg8::A,
                src: Op8::Reg(Reg8::E),
            })
            .unwrap();
        } else if idx_slot == 2 && fe.uses_reg_param2 {
            asm.emit_instruction(LirInst::Ld8 {
                dst: Reg8::A,
                src: Op8::Reg(Reg8::C),
            })
            .unwrap();
        } else if idx_slot != 0 {
            load_idx_slot_a(asm);
        }
        asm.emit_instruction(LirInst::Call {
            cond: None,
            target: format!("__aun_mul_a_{}", fe.elem_size),
        })
        .unwrap();
    } else {
        if idx_size == 1 {
            if idx_slot == 0 {
                asm.emit_instruction(LirInst::Ld8 {
                    dst: Reg8::L,
                    src: Op8::Reg(Reg8::A),
                })
                .unwrap();
            } else if idx_slot == 1 && fe.uses_reg_param1 {
                asm.emit_instruction(LirInst::Ld8 {
                    dst: Reg8::L,
                    src: Op8::Reg(Reg8::E),
                })
                .unwrap();
            } else if idx_slot == 2 && fe.uses_reg_param2 {
                asm.emit_instruction(LirInst::Ld8 {
                    dst: Reg8::L,
                    src: Op8::Reg(Reg8::C),
                })
                .unwrap();
            } else {
                load_idx_slot_a(asm);
                asm.emit_instruction(LirInst::Ld8 {
                    dst: Reg8::L,
                    src: Op8::Reg(Reg8::A),
                })
                .unwrap();
            }
            asm.emit_instruction(LirInst::Ld8 {
                dst: Reg8::H,
                src: Op8::Imm(0),
            })
            .unwrap();
        } else if idx_slot == 1 && fe.uses_reg_param1 {
            asm.emit_instruction(LirInst::ExDeHl).unwrap();
        } else if idx_slot == 2 && fe.uses_reg_param2 {
            asm.emit_instruction(LirInst::Ld8 {
                dst: Reg8::H,
                src: Op8::Reg(Reg8::B),
            })
            .unwrap();
            asm.emit_instruction(LirInst::Ld8 {
                dst: Reg8::L,
                src: Op8::Reg(Reg8::C),
            })
            .unwrap();
        } else if idx_slot != 0 {
            let sa = layout.slot_addrs[&(ir_fn.id, idx_slot)];
            asm.emit_instruction(LirInst::Ld16Mem {
                dst: Reg16::HL,
                addr: uchiguri_sym_expr(layout, sa),
            })
            .unwrap();
        }
        if shared_muls.is_some_and(|m| m.contains(&fe.elem_size)) {
            asm.emit_instruction(LirInst::Call {
                cond: None,
                target: format!("__aun_mul_hl_{}", fe.elem_size),
            })
            .unwrap();
        } else {
            crate::codegen::runtime::emit_mul_hl_const(fe.elem_size, asm);
        }
    }

    let g = &program.globals[fe.global as usize];
    let base_sym = if g.in_rom || g.is_extern {
        if fe.base_offset == 0 {
            SymExpr::Sym(g.name.clone())
        } else {
            SymExpr::SymOffset(g.name.clone(), fe.base_offset as i16)
        }
    } else {
        let ga = layout.global_addrs[&fe.global].wrapping_add(fe.base_offset);
        if g.fixed_addr.is_none() && g.space.is_none() {
            uchiguri_sym_expr(layout, ga)
        } else {
            SymExpr::Addr(ga)
        }
    };
    asm.emit_instruction(LirInst::Ld16Imm {
        dst: Reg16::DE,
        val: base_sym,
    })
    .unwrap();
    asm.emit_instruction(LirInst::Add16 {
        dst: Reg16::HL,
        src: Reg16::DE,
    })
    .unwrap();
    asm.emit_instruction(LirInst::Push(Reg16::HL)).unwrap();
    asm.emit_instruction(LirInst::Pop(Reg16::IX)).unwrap();

    if preserve_p2 {
        asm.emit_instruction(LirInst::Pop(Reg16::BC)).unwrap();
    }
    if preserve_p1 {
        asm.emit_instruction(LirInst::Pop(Reg16::DE)).unwrap();
    }
    if preserve_p0 {
        match p0_sz {
            1 => asm.emit_instruction(LirInst::Pop(Reg16::AF)).unwrap(),
            2 => asm.emit_instruction(LirInst::Pop(Reg16::HL)).unwrap(),
            4 => {
                asm.emit_instruction(LirInst::Pop(Reg16::DE)).unwrap();
                asm.emit_instruction(LirInst::Pop(Reg16::HL)).unwrap();
            }
            _ => {}
        }
    }
    if fe.save_ix {
        asm.emit_instruction(LirInst::Call {
            cond: None,
            target: format!("{sym}__ix"),
        })
        .unwrap();
        asm.emit_instruction(LirInst::Pop(Reg16::IX)).unwrap();
        asm.emit_instruction(LirInst::Ret(None)).unwrap();
    }
    asm.emit_item(LirItem::Label(format!("{sym}__ix"))).unwrap();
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

    // Order reachable blocks greedily for fallthroughs (entry block 0 always first) so
    // `CondJump`/`Djnz` fall straight into their continuation or exit without double-jumps.
    let emit_order = compute_vmir_emit_order(func);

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

        for inst in &bb.insts {
            lower_inst(program, func, frame_addrs, inst, &mut asm_uid, asm)?;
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
            VmirTerm::Ret { cond, .. } => {
                if emit_save_iy {
                    asm.emit_instruction(LirInst::Pop(Reg16::IY)).unwrap();
                }
                if func.save_ix {
                    asm.emit_instruction(LirInst::Pop(Reg16::IX)).unwrap();
                }
                asm.emit_instruction(LirInst::Ret(*cond)).unwrap();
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
            VmirTerm::Unreachable => {}
        }
    }

    Ok(())
}

fn lower_inst(
    program: Option<&aun_ir::IrProgram>,
    func: &VmirFunction,
    frame_addrs: &HashMap<FrameSlotId, SymExpr>,
    inst: &VmirInst,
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
            asm.emit_instruction(LirInst::Ld8 {
                dst: d,
                src: Op8::Imm(*val),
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
            let Some(ir) = b.index_reg() else {
                return Err(format!(
                    "{}: LoadInd16 requires IX/IY base, got {b:?}",
                    func.name
                ));
            };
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
        }
        VmirInst::StoreInd16 { base, disp, src } => {
            let s = reg16_of(func, *src)?;
            let b = reg16_of(func, *base)?;
            let Some((sh, sl)) = s.halves() else {
                return Err(format!("{}: StoreInd16 src cannot be {s:?}", func.name));
            };
            let Some(ir) = b.index_reg() else {
                return Err(format!(
                    "{}: StoreInd16 requires IX/IY base, got {b:?}",
                    func.name
                ));
            };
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
            asm.emit_instruction(LirInst::Shift8 {
                op: *op,
                target: Op8::Reg(d),
            })
            .unwrap();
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
            asm.emit_instruction(LirInst::Set {
                bit: *bit,
                target: Op8::Reg(d),
            })
            .unwrap();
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
            asm.emit_instruction(LirInst::Res {
                bit: *bit,
                target: Op8::Reg(d),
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
        VmirInst::Call { target, .. } => {
            asm.emit_instruction(LirInst::Call {
                cond: None,
                target: target.clone(),
            })
            .unwrap();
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
        }
        VmirInst::Push16(v) => {
            let r = reg16_of(func, *v)?.base_lir();
            asm.emit_instruction(LirInst::Push(r)).unwrap();
        }
        VmirInst::PushByte8(v) => {
            let r = reg8_of(func, *v)?;
            if r != Reg8::A {
                return Err(format!("{}: PushByte8 requires A/A', got {r:?}", func.name));
            }
            asm.emit_instruction(LirInst::Push(Reg16::AF)).unwrap();
            asm.emit_instruction(LirInst::Inc16(Reg16::SP)).unwrap();
        }
        VmirInst::Pop16(v) => {
            let r = reg16_of(func, *v)?.base_lir();
            asm.emit_instruction(LirInst::Pop(r)).unwrap();
        }
        VmirInst::PushAf(_) => asm.emit_instruction(LirInst::Push(Reg16::AF)).unwrap(),
        VmirInst::PopAf(_) => asm.emit_instruction(LirInst::Pop(Reg16::AF)).unwrap(),
        VmirInst::ClearCarry => asm
            .emit_instruction(LirInst::Alu8 {
                op: AluOp8::And,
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

fn push_reg8_unique(out: &mut Vec<Reg8>, r: Reg8) {
    if !out.contains(&r) {
        out.push(r);
    }
}

fn push_phys_loc_reg8s(loc: PhysLoc, out: &mut Vec<Reg8>) -> bool {
    match loc {
        PhysLoc::Reg8(r) => {
            push_reg8_unique(out, r.base_lir());
            true
        }
        PhysLoc::Reg16(r) => {
            if let Some((hi, lo)) = r.halves() {
                push_reg8_unique(out, hi.base_lir());
                push_reg8_unique(out, lo.base_lir());
            }
            true
        }
        PhysLoc::Frame(_) => false,
    }
}

fn push_regmask_reg8s(mask: RegMask, out: &mut Vec<Reg8>) {
    for (bit, r) in [
        (RegMask::A, Reg8::A),
        (RegMask::B, Reg8::B),
        (RegMask::C, Reg8::C),
        (RegMask::D, Reg8::D),
        (RegMask::E, Reg8::E),
        (RegMask::H, Reg8::H),
        (RegMask::L, Reg8::L),
    ] {
        if mask.intersects(bit) {
            push_reg8_unique(out, r);
        }
    }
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

/// Conservative interprocedural check determining whether `func_id` must save/restore `IY`
/// across its body. Returns `false` only when `func_id` and all of its transitive callers are
/// private, non-ISR, non-address-taken, non-HSM-dispatched, non-reentrant, and provably hold
/// zero `>= 2`-byte values or locals live across any call site reaching `func_id`.
fn fn_must_preserve_iy(program: &aun_ir::IrProgram, func_id: u32) -> bool {
    use aun_ir::{IrFnTarget, IrInst};
    use std::collections::{HashSet, VecDeque};

    let n = program.functions.len();
    let Some(target_idx) = program.functions.iter().position(|f| f.id == func_id) else {
        return true;
    };

    let is_root_preserving = |idx: usize| -> bool {
        let f = &program.functions[idx];
        f.is_pub
            || f.export_name.is_some()
            || f.interrupt_source.is_some()
            || f.isr_entry.is_some()
            || f.is_test
            || f.is_reentrant
            || f.is_fixed_abi
            || program.pre_init_fn == Some(f.id)
    };

    if is_root_preserving(target_idx) {
        return true;
    }

    let mut addr_taken: HashSet<usize> = HashSet::new();
    let mut machine_methods: HashSet<usize> = HashSet::new();
    for mdef in &program.machines {
        let prefix = format!("{}::", mdef.name);
        for (i, f) in program.functions.iter().enumerate() {
            if f.name
                .strip_prefix(&prefix)
                .is_some_and(|rest| !rest.contains("::"))
            {
                machine_methods.insert(i);
            }
        }
        for st in &mdef.states {
            if let Some(fid) = st.on_enter
                && let Some(pos) = program.functions.iter().position(|f| f.id == fid)
            {
                machine_methods.insert(pos);
            }
            if let Some(fid) = st.on_exit
                && let Some(pos) = program.functions.iter().position(|f| f.id == fid)
            {
                machine_methods.insert(pos);
            }
            for &fid in st.methods.values() {
                if let Some(pos) = program.functions.iter().position(|f| f.id == fid) {
                    machine_methods.insert(pos);
                }
            }
        }
    }
    if let Some(target) = &program.target {
        for (i, f) in program.functions.iter().enumerate() {
            if target.on_swap_fn.as_deref() == Some(f.name.as_str())
                || target
                    .overlay_slots
                    .iter()
                    .any(|s| s.load_fn.as_deref() == Some(f.name.as_str()))
            {
                machine_methods.insert(i);
            }
        }
    }

    let id_to_idx: HashMap<u32, usize> = program
        .functions
        .iter()
        .enumerate()
        .map(|(i, f)| (f.id, i))
        .collect();
    let mut callers: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut inline_asm_templates: Vec<&str> = Vec::new();
    for (ci, f) in program.functions.iter().enumerate() {
        for bb in &f.blocks {
            for inst in &bb.insts {
                match inst {
                    IrInst::AddrFn {
                        target: IrFnTarget::Fn(fid),
                        ..
                    } => {
                        if let Some(&idx) = id_to_idx.get(fid) {
                            addr_taken.insert(idx);
                        }
                    }
                    IrInst::Call { func: cid, .. } => {
                        if let Some(&callee_idx) = id_to_idx.get(cid)
                            && !callers[callee_idx].contains(&ci)
                        {
                            callers[callee_idx].push(ci);
                        }
                    }
                    IrInst::InlineAsm(asm) => {
                        inline_asm_templates.push(asm.template.as_str());
                    }
                    _ => {}
                }
            }
        }
    }

    if addr_taken.contains(&target_idx) || machine_methods.contains(&target_idx) {
        return true;
    }

    let mut visited = vec![false; n];
    let mut wl = VecDeque::new();
    visited[target_idx] = true;
    wl.push_back(target_idx);

    while let Some(cur) = wl.pop_front() {
        let cur_fn = &program.functions[cur];
        let cur_sym = crate::analysis::z80_sym(&cur_fn.name);
        if inline_asm_templates
            .iter()
            .any(|tpl| tpl.contains(cur_sym.as_str()) || tpl.contains(cur_fn.name.as_str()))
        {
            return true;
        }
        for &caller_idx in &callers[cur] {
            if is_root_preserving(caller_idx)
                || addr_taken.contains(&caller_idx)
                || machine_methods.contains(&caller_idx)
            {
                return true;
            }
            if caller_may_hold_iy_across_call_to(program, &program.functions[caller_idx], cur_fn.id)
            {
                return true;
            }
            if !visited[caller_idx] {
                visited[caller_idx] = true;
                wl.push_back(caller_idx);
            }
        }
    }
    false
}

/// Returns `true` if `caller` could hold any `>= 2`-byte SSA value or local live (or execute
/// `IY`-sensitive `InlineAsm`) across any `Call` targeting `callee_id`.
fn caller_may_hold_iy_across_call_to(
    program: &aun_ir::IrProgram,
    caller: &aun_ir::IrFunction,
    callee_id: u32,
) -> bool {
    use aun_ir::{IrInst, IrType, Terminator};
    use std::collections::HashSet;

    if caller.blocks.is_empty() {
        return false;
    }

    // Identify wide (`>= 2`-byte) local slots and address-taken slots.
    let n_locals = caller.locals.len();
    let mut wide_local = vec![false; n_locals];
    for (i, l) in caller.locals.iter().enumerate() {
        if program.type_size(&l.ty) >= 2 {
            wide_local[i] = true;
        }
    }
    let mut addr_taken_local = vec![false; n_locals];
    let mut narrow_vals: HashSet<aun_ir::ValueId> = HashSet::new();

    for bb in &caller.blocks {
        for inst in &bb.insts {
            if let IrInst::InlineAsm(asm) = inst {
                let touches_iy =
                    |r: &str| matches!(r.to_ascii_lowercase().as_str(), "iy" | "iyh" | "iyl");
                let iy_free = asm.clobbers.as_deref().is_some_and(|cs| {
                    !cs.iter().any(|c| touches_iy(c))
                        && !asm.inputs.iter().any(|(r, _, _)| touches_iy(r))
                        && !asm.outputs.iter().any(|(r, _, _)| touches_iy(r))
                        && !asm.dst.iter().any(|(r, _, _)| touches_iy(r))
                });
                if !iy_free {
                    return true;
                }
            }
            if let IrInst::AddrLocal { slot, .. } = inst
                && (*slot as usize) < n_locals
            {
                addr_taken_local[*slot as usize] = true;
            }
            // Conservatively treat any SSA value as wide (`>= 2` bytes) unless proven <= 1 byte.
            let is_narrow = match inst {
                IrInst::ConstBool { .. }
                | IrInst::PortIn { .. }
                | IrInst::PortBitIn { .. }
                | IrInst::StateTag { .. }
                | IrInst::BcdCompare { .. }
                | IrInst::BcdByte { .. }
                | IrInst::BcdShiftByte { .. }
                | IrInst::BcdChain { .. }
                | IrInst::BcdChainConst { .. }
                | IrInst::PoolAlloc { .. }
                | IrInst::QueuePush { .. }
                | IrInst::QueueIsEmpty { .. }
                | IrInst::QueueLen { .. } => true,
                IrInst::ConstInt { ty, .. }
                | IrInst::LoadLocal { ty, .. }
                | IrInst::LoadPtr { ty, .. }
                | IrInst::UnOp { ty, .. }
                | IrInst::Select { ty, .. } => program.type_size(ty) <= 1,
                IrInst::BinOp { op, ty, .. } => {
                    matches!(
                        op,
                        aun_ir::IrBinOp::Eq
                            | aun_ir::IrBinOp::Ne
                            | aun_ir::IrBinOp::Lt
                            | aun_ir::IrBinOp::Le
                            | aun_ir::IrBinOp::Gt
                            | aun_ir::IrBinOp::Ge
                    ) || program.type_size(ty) <= 1
                }
                IrInst::Cast { to_ty, .. } => program.type_size(to_ty) <= 1,
                IrInst::FixedInt { base, .. } => program.type_size(&IrType::Int(*base)) <= 1,
                IrInst::BitCount { .. } => true,
                IrInst::Call { func: cid, .. } => program
                    .func(*cid)
                    .is_some_and(|cf| program.type_size(&cf.ret_ty) <= 1),
                IrInst::ExternCall { extern_fn, .. } => {
                    program.externs.get(*extern_fn as usize).is_some_and(|ef| {
                        ef.ret
                            .as_ref()
                            .is_none_or(|(ty, _)| program.type_size(ty) <= 1)
                    })
                }
                IrInst::CallIndirect { sig, .. } => sig
                    .and_then(|sid| program.fn_ptr_sigs.get(sid as usize))
                    .is_some_and(|s| {
                        s.ret
                            .as_ref()
                            .is_none_or(|(ty, _)| program.type_size(ty) <= 1)
                    }),
                IrInst::StateDispatch {
                    machine_id, method, ..
                } => program.machines.get(*machine_id as usize).is_some_and(|m| {
                    let mut saw_any = false;
                    let all_narrow = m.states.iter().all(|st| {
                        let Some(&fid) = st.methods.get(method) else {
                            return true;
                        };
                        saw_any = true;
                        program
                            .func(fid)
                            .is_some_and(|f| program.type_size(&f.ret_ty) <= 1)
                    });
                    saw_any && all_narrow
                }),
                _ => false,
            };
            if is_narrow && let Some(d) = inst.dst() {
                narrow_vals.insert(d);
            }
        }
    }

    let cfg = aun_ir::cfg::Cfg::build(caller);
    let nb = caller.blocks.len();
    let bb_id_to_idx: HashMap<aun_ir::BlockId, usize> = caller
        .blocks
        .iter()
        .enumerate()
        .map(|(i, b)| (b.id, i))
        .collect();
    let mut use_vals: Vec<HashSet<aun_ir::ValueId>> = vec![HashSet::new(); nb];
    let mut def_vals: Vec<HashSet<aun_ir::ValueId>> = vec![HashSet::new(); nb];
    let mut use_locs: Vec<HashSet<usize>> = vec![HashSet::new(); nb];
    let mut def_locs: Vec<HashSet<usize>> = vec![HashSet::new(); nb];

    for (bi, bb) in caller.blocks.iter().enumerate() {
        for inst in &bb.insts {
            inst.for_each_use(|v| {
                if !narrow_vals.contains(&v) && !def_vals[bi].contains(&v) {
                    use_vals[bi].insert(v);
                }
            });
            match inst {
                IrInst::LoadLocal { slot, .. } | IrInst::AddrLocal { slot, .. } => {
                    let si = *slot as usize;
                    if si < n_locals && wide_local[si] && !def_locs[bi].contains(&si) {
                        use_locs[bi].insert(si);
                    }
                }
                IrInst::StoreLocal { slot, .. } => {
                    let si = *slot as usize;
                    if si < n_locals && wide_local[si] && !addr_taken_local[si] {
                        def_locs[bi].insert(si);
                    }
                }
                _ => {}
            }
            if let Some(d) = inst.dst()
                && !narrow_vals.contains(&d)
            {
                def_vals[bi].insert(d);
            }
        }
        match &bb.term {
            Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } => {
                if !narrow_vals.contains(v) && !def_vals[bi].contains(v) {
                    use_vals[bi].insert(*v);
                }
            }
            Terminator::Switch(sw) => {
                if !narrow_vals.contains(&sw.discr) && !def_vals[bi].contains(&sw.discr) {
                    use_vals[bi].insert(sw.discr);
                }
            }
            _ => {}
        }
    }

    let mut live_in_v: Vec<HashSet<aun_ir::ValueId>> = vec![HashSet::new(); nb];
    let mut live_out_v: Vec<HashSet<aun_ir::ValueId>> = vec![HashSet::new(); nb];
    let mut live_in_l: Vec<HashSet<usize>> = vec![HashSet::new(); nb];
    let mut live_out_l: Vec<HashSet<usize>> = vec![HashSet::new(); nb];

    let max_iters = (cfg.rpo_indices().len() * 4).max(64);
    for _ in 0..max_iters {
        let mut changed = false;
        for &bi in cfg.rpo_indices().iter().rev() {
            for &succ_id in cfg.succs(caller.blocks[bi].id) {
                let Some(&si) = bb_id_to_idx.get(&succ_id) else {
                    continue;
                };
                for &v in &live_in_v[si] {
                    if live_out_v[bi].insert(v) {
                        changed = true;
                    }
                }
                for &l in &live_in_l[si] {
                    if live_out_l[bi].insert(l) {
                        changed = true;
                    }
                }
            }
            for &v in &use_vals[bi] {
                if live_in_v[bi].insert(v) {
                    changed = true;
                }
            }
            for &v in &live_out_v[bi] {
                if !def_vals[bi].contains(&v) && live_in_v[bi].insert(v) {
                    changed = true;
                }
            }
            for &l in &use_locs[bi] {
                if live_in_l[bi].insert(l) {
                    changed = true;
                }
            }
            for &l in &live_out_l[bi] {
                if !def_locs[bi].contains(&l) && live_in_l[bi].insert(l) {
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }

    // Walk each block containing a Call to `callee_id` backward to check exact liveness across it.
    for (bi, bb) in caller.blocks.iter().enumerate() {
        if !bb
            .insts
            .iter()
            .any(|i| matches!(i, IrInst::Call { func: cid, .. } if *cid == callee_id))
        {
            continue;
        }
        let mut lv = live_out_v[bi].clone();
        let mut ll = live_out_l[bi].clone();
        match &bb.term {
            Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } => {
                if !narrow_vals.contains(v) {
                    lv.insert(*v);
                }
            }
            Terminator::Switch(sw) => {
                if !narrow_vals.contains(&sw.discr) {
                    lv.insert(sw.discr);
                }
            }
            _ => {}
        }
        for inst in bb.insts.iter().rev() {
            if let Some(d) = inst.dst() {
                lv.remove(&d);
            }
            if let IrInst::Call { func: cid, .. } = inst
                && *cid == callee_id
                && (!lv.is_empty() || !ll.is_empty())
            {
                return true;
            }
            match inst {
                IrInst::StoreLocal { slot, .. } => {
                    let si = *slot as usize;
                    if si < n_locals && !addr_taken_local[si] {
                        ll.remove(&si);
                    }
                }
                IrInst::LoadLocal { slot, .. } | IrInst::AddrLocal { slot, .. } => {
                    let si = *slot as usize;
                    if si < n_locals && wide_local[si] {
                        ll.insert(si);
                    }
                }
                _ => {}
            }
            inst.for_each_use(|v| {
                if !narrow_vals.contains(&v) {
                    lv.insert(v);
                }
            });
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::uchiguri::RamLayout;
    use aun_ir::{IntType, IrGlobal, IrProgram, IrType};

    fn dummy_global(
        name: &str,
        in_rom: bool,
        fixed_addr: Option<u32>,
        space: Option<&str>,
    ) -> IrGlobal {
        IrGlobal {
            name: name.into(),
            ty: IrType::Int(IntType::U8),
            mutable: !in_rom,
            in_rom,
            init: Vec::new(),
            fixed_addr,
            volatile: false,
            space: space.map(str::to_string),
            owner_state: None,
            zero_on_enter: false,
            is_extern: false,
            align: 1,
            is_pub: false,
            export_name: None,
            soa: false,
            owned_by_irq: None,
            export_asm_layout: None,
        }
    }

    #[test]
    fn issue988_emit_vmir_keeps_fixed_space_and_high_globals_absolute() {
        let mut program = IrProgram::default();
        // g0: normal Uchiguri RAM global inside ram_base..ram_end (0x7010)
        program
            .globals
            .push(dummy_global("UCHI_G", false, None, None));
        // g1: fixed #[space(HighWorkRam)] global well above ram_end (0xEF00)
        program.globals.push(dummy_global(
            "HIGH_WORK_G",
            false,
            None,
            Some("HighWorkRam"),
        ));
        // g2: fixed-address MMIO global above ram_base + 0x8000 (0xF800 vs ram_base 0x7000)
        program
            .globals
            .push(dummy_global("HIGH_MMIO_G", false, Some(0xF800), None));
        // g3: ROM global
        program
            .globals
            .push(dummy_global("ROM_TBL", true, None, None));

        let mut vmir = VmirFunction::new(0, "test_fn", "test_fn");
        let v_a = vmir.new_vreg(RegClass::Acc8);
        let v_hl0 = vmir.new_vreg(RegClass::Hl16);
        let v_hl1 = vmir.new_vreg(RegClass::Hl16);
        let v_hl2 = vmir.new_vreg(RegClass::Hl16);
        vmir.allocated.insert(v_a, PhysLoc::Reg8(PhysReg8::A));
        vmir.allocated.insert(v_hl0, PhysLoc::Reg16(PhysReg16::HL));
        vmir.allocated.insert(v_hl1, PhysLoc::Reg16(PhysReg16::HL));
        vmir.allocated.insert(v_hl2, PhysLoc::Reg16(PhysReg16::HL));
        vmir.blocks.push(VmirBlock {
            id: VBlockId(0),
            label: None,
            insts: vec![
                VmirInst::LoadMem8 {
                    dst: v_a,
                    addr: SymExpr::SymOffset("__aun_vmir_g0".into(), 2),
                },
                VmirInst::LoadMem8 {
                    dst: v_a,
                    addr: SymExpr::SymOffset("__aun_vmir_g1".into(), 0x10),
                },
                VmirInst::Const16 {
                    dst: v_hl0,
                    val: SymExpr::Sym("__aun_vmir_g1".into()),
                },
                VmirInst::Const16 {
                    dst: v_hl1,
                    val: SymExpr::Sym("__aun_vmir_g2".into()),
                },
                VmirInst::Const16 {
                    dst: v_hl2,
                    val: SymExpr::SymOffset("__aun_vmir_g3".into(), 4),
                },
            ],
            term: VmirTerm::Ret {
                cond: None,
                vals: Vec::new(),
            },
        });

        let compiled = super::super::isel::VmirCompiledFn {
            vmir,
            slot_offsets: HashMap::new(),
            frame_bytes: 0,
            clobber_mask: crate::regalloc::RegMask(0),
        };
        let mut global_addrs = HashMap::new();
        global_addrs.insert(0, 0x7010);
        global_addrs.insert(1, 0xEF00);
        global_addrs.insert(2, 0xF800);
        let layout = RamLayout {
            ram_base: 0x7000,
            init_ram_end: 0x7000,
            overlay_base: 0x7020,
            ram_end: 0x7100,
            init_bytes: Vec::new(),
            global_addrs: std::sync::Arc::new(global_addrs),
            slot_addrs: HashMap::new(),
            fn_scratch_bases: HashMap::new(),
            fn_sb_scratch_ranges: HashMap::new(),
            fn_outer_ix_spill_addrs: HashMap::new(),
            fn_val_offsets: HashMap::new(),
            global_entries: Vec::new(),
            fn_frames: Vec::new(),
            machine_stage_addr: None,
            boundary_ram_regions: HashMap::new(),
        };

        let mut asm = LirEmission::new();
        emit_vmir_compiled_fn(&program, &compiled, &layout, &mut asm).expect("emit vmir");
        let text: String = asm
            .lines()
            .iter()
            .map(|l| l.render_zilog().into_owned())
            .collect::<Vec<_>>()
            .join("\n");
        // g0 (Uchiguri inside ram_base..ram_end): __aun_ram + 18 (0x7012 - 0x7000)
        assert!(
            text.contains("(__aun_ram + 18)"),
            "expected Uchiguri global relative to __aun_ram:\n{text}"
        );
        // g1 (HighWorkRam above ram_end) & g2 (fixed MMIO > ram_base + 0x8000): absolute addresses!
        assert!(
            text.contains("(0xEF10)") && text.contains("0xEF00") && text.contains("0xF800"),
            "expected fixed-space/MMIO globals as absolute addresses, never __aun_ram + delta:\n{text}"
        );
        assert!(
            !text.contains("__aun_ram + 32512") && !text.contains("__aun_ram - "),
            "must never emit __aun_ram offset for fixed-space or i16-wrapping globals:\n{text}"
        );
        // g3 (ROM): named symbol + offset
        assert!(
            text.contains("ROM_TBL + 4"),
            "expected ROM global as symbolic offset:\n{text}"
        );
    }

    #[test]
    fn vmir_lower_inline_asm_expands_templates_annotations_and_keeps_ldir_fast_path() {
        let mut program = IrProgram::default();
        program
            .globals
            .push(dummy_global("ROM_TBL", true, None, None));

        let mut vmir = VmirFunction::new(0, "asm_test", "asm_test");
        let v_a = vmir.new_vreg(RegClass::Fixed8(PhysReg8::A));
        let v_hl = vmir.new_vreg(RegClass::Fixed16(PhysReg16::HL));
        let v_de = vmir.new_vreg(RegClass::Fixed16(PhysReg16::DE));
        let v_bc = vmir.new_vreg(RegClass::Fixed16(PhysReg16::BC));
        vmir.allocated.insert(v_a, PhysLoc::Reg8(PhysReg8::A));
        vmir.allocated.insert(v_hl, PhysLoc::Reg16(PhysReg16::HL));
        vmir.allocated.insert(v_de, PhysLoc::Reg16(PhysReg16::DE));
        vmir.allocated.insert(v_bc, PhysLoc::Reg16(PhysReg16::BC));

        vmir.blocks.push(VmirBlock {
            id: VBlockId(0),
            label: None,
            insts: vec![
                VmirInst::InlineAsm {
                    template: "ldir".to_string(),
                    uses: vec![
                        (v_hl, PhysLoc::Reg16(PhysReg16::HL)),
                        (v_de, PhysLoc::Reg16(PhysReg16::DE)),
                        (v_bc, PhysLoc::Reg16(PhysReg16::BC)),
                    ],
                    defs: Vec::new(),
                    clobbers: RegMask::BC.union(RegMask::DE).union(RegMask::HL),
                },
                VmirInst::InlineAsm {
                    template: "1$:\n    ld hl, @aun_sym(ROM_TBL)\n    im 2\n    djnz 1$"
                        .to_string(),
                    uses: vec![(v_a, PhysLoc::Reg8(PhysReg8::A))],
                    defs: vec![(v_hl, PhysLoc::Reg16(PhysReg16::HL))],
                    clobbers: RegMask::B,
                },
                VmirInst::InlineAsm {
                    template: "1$:\n    nop\n    jr 1$".to_string(),
                    uses: Vec::new(),
                    defs: Vec::new(),
                    clobbers: RegMask::NONE,
                },
                VmirInst::InlineAsm {
                    template: "di; nop".to_string(),
                    uses: Vec::new(),
                    defs: Vec::new(),
                    clobbers: RegMask::NONE,
                },
            ],
            term: VmirTerm::Ret {
                cond: None,
                vals: Vec::new(),
            },
        });

        let mut asm = LirEmission::new();
        lower_vmir_to_lir_with_program(Some(&program), &vmir, &HashMap::new(), &mut asm)
            .expect("lower inline asm");

        // Built-in `ldir` emits bare LirInst::Ldir before the first AsmBegin.
        assert_eq!(asm.lines()[2].item, LirItem::Inst(LirInst::Ldir));
        assert!(!asm.lines()[2].inline_asm);

        let text = asm.into_text();
        assert!(
            text.contains("; @aun:asm_begin @uses=a @clobbers=h,l,b\n__aun_asm_asm_test_0_L1:\n    ld hl, ROM_TBL\n    im 2\n    djnz __aun_asm_asm_test_0_L1\n; @aun:asm_end"),
            "unexpected expanded multi-line inline asm:\n{text}"
        );
        assert!(
            text.contains("__aun_asm_asm_test_1_L1:\n    nop\n    jr __aun_asm_asm_test_1_L1"),
            "expected unique uid=1 label mangling:\n{text}"
        );
        assert!(
            text.contains("; @aun:asm_begin @uses=- @clobbers=-\n    di\n    nop\n; @aun:asm_end"),
            "expected single-line semicolon-split inline asm:\n{text}"
        );
    }

    #[test]
    fn vmir_lower_call_ind_validates_hl_and_iy_targets() {
        let mut vmir = VmirFunction::new(0, "ind_ok", "ind_ok");
        let v_hl = vmir.new_vreg(RegClass::Fixed16(PhysReg16::HL));
        let v_iy = vmir.new_vreg(RegClass::Fixed16(PhysReg16::IY));
        let v_de = vmir.new_vreg(RegClass::Fixed16(PhysReg16::DE));
        vmir.allocated.insert(v_hl, PhysLoc::Reg16(PhysReg16::HL));
        vmir.allocated.insert(v_iy, PhysLoc::Reg16(PhysReg16::IY));
        vmir.allocated.insert(v_de, PhysLoc::Reg16(PhysReg16::DE));
        vmir.blocks.push(VmirBlock {
            id: VBlockId(0),
            label: None,
            insts: vec![
                VmirInst::CallInd {
                    target: v_hl,
                    helper: "__aun_jp_hl".to_string(),
                    args: Vec::new(),
                    rets: Vec::new(),
                    clobbers: RegMask::MAIN_CALLER_SAVED,
                },
                VmirInst::CallInd {
                    target: v_iy,
                    helper: "__aun_jp_iy_sig0".to_string(),
                    args: Vec::new(),
                    rets: Vec::new(),
                    clobbers: RegMask::MAIN_CALLER_SAVED,
                },
            ],
            term: VmirTerm::Ret {
                cond: None,
                vals: Vec::new(),
            },
        });
        let mut asm = LirEmission::new();
        lower_vmir_to_lir(&vmir, &HashMap::new(), &mut asm).expect("CallInd HL and IY");
        let text = asm.into_text();
        assert!(text.contains("call __aun_jp_hl"), "{text}");
        assert!(text.contains("call __aun_jp_iy_sig0"), "{text}");

        vmir.blocks[0].insts = vec![VmirInst::CallInd {
            target: v_de,
            helper: "__aun_jp_hl".to_string(),
            args: Vec::new(),
            rets: Vec::new(),
            clobbers: RegMask::MAIN_CALLER_SAVED,
        }];
        let err = lower_vmir_to_lir(&vmir, &HashMap::new(), &mut LirEmission::new())
            .expect_err("must reject DE for __aun_jp_hl");
        assert!(err.contains("requires target in HL"), "{err}");

        vmir.blocks[0].insts = vec![VmirInst::CallInd {
            target: v_hl,
            helper: "__aun_jp_iy".to_string(),
            args: Vec::new(),
            rets: Vec::new(),
            clobbers: RegMask::MAIN_CALLER_SAVED,
        }];
        let err = lower_vmir_to_lir(&vmir, &HashMap::new(), &mut LirEmission::new())
            .expect_err("must reject HL for __aun_jp_iy");
        assert!(err.contains("requires target in IY"), "{err}");
    }

    #[test]
    fn interprocedural_must_preserve_iy_drops_only_when_provably_unobserved() {
        let src = r#"
            static mut BUF: [u8; 8] = [0u8; 8];
            #[inline(never)] fn private_leaf() { BUF[0u8] = 1u8; }
            #[inline(never)] fn live_caller_leaf() { BUF[1u8] = 2u8; }
            #[inline(never)] pub fn exported_leaf() { BUF[2u8] = 3u8; }
            #[inline(never)] fn indirect_leaf() { BUF[3u8] = 4u8; }
            #[inline(never)] fn call_with_live_u16(p: u16) -> u16 {
                live_caller_leaf();
                p +% 1u16
            }
            fn main() -> u8 {
                private_leaf();
                let _fp: fn() = indirect_leaf;
                let _ = call_with_live_u16(10u16);
                exported_leaf();
                0u8
            }
        "#;
        let mut prog = aun_front::compile_str(0, src).expect("front");
        // Mark `main` private (`#[entry]`-style bare-metal root) to test non-pub call chain.
        if let Some(m) = prog.functions.iter_mut().find(|f| f.name == "main") {
            m.is_pub = false;
        }
        let fid = |name: &str| prog.functions.iter().find(|f| f.name == name).unwrap().id;
        assert!(!fn_must_preserve_iy(&prog, fid("main")));
        assert!(!fn_must_preserve_iy(&prog, fid("private_leaf")));
        assert!(fn_must_preserve_iy(&prog, fid("live_caller_leaf")));
        assert!(fn_must_preserve_iy(&prog, fid("exported_leaf")));
        assert!(fn_must_preserve_iy(&prog, fid("indirect_leaf")));

        // Verify lower_vmir_to_lir_with_program drops push/pop iy for private_leaf,
        // while keeping them for exported_leaf and live_caller_leaf.
        let lower_save_iy = |name: &str| -> String {
            let mut vmir = VmirFunction::new(fid(name), name, name);
            vmir.save_iy = true;
            let v_iy = vmir.new_vreg(RegClass::Fixed16(PhysReg16::IY));
            vmir.allocated.insert(v_iy, PhysLoc::Reg16(PhysReg16::IY));
            vmir.blocks.push(VmirBlock {
                id: VBlockId(0),
                label: None,
                insts: vec![VmirInst::Const16 {
                    dst: v_iy,
                    val: SymExpr::Addr(0x1234),
                }],
                term: VmirTerm::Ret {
                    cond: None,
                    vals: Vec::new(),
                },
            });
            let mut asm = LirEmission::new();
            lower_vmir_to_lir_with_program(Some(&prog), &vmir, &HashMap::new(), &mut asm)
                .expect("lower ok");
            asm.into_text()
        };
        let priv_asm = lower_save_iy("private_leaf");
        assert!(
            !priv_asm.contains("push iy") && !priv_asm.contains("pop iy"),
            "{priv_asm}"
        );
        let exp_asm = lower_save_iy("exported_leaf");
        assert!(
            exp_asm.contains("push iy") && exp_asm.contains("pop iy"),
            "{exp_asm}"
        );
        let live_asm = lower_save_iy("live_caller_leaf");
        assert!(
            live_asm.contains("push iy") && live_asm.contains("pop iy"),
            "{live_asm}"
        );
    }
}
