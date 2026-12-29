//! Lowers an allocated, bank-switched [`VmirFunction`] + resolved *Uchiguri* frame addresses
//! into pure typed [`LirEmission`].

use super::*;
use crate::lir::{LirEmission, LirInst, LirItem, LirRegion, Op8};
use std::collections::HashMap;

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

/// Resolves concrete global addresses and post-regalloc *Uchiguri* frame addresses for `compiled`
/// and lowers it into pure typed [`LirEmission`].
pub fn emit_vmir_compiled_fn(
    program: &aun_ir::IrProgram,
    compiled: &super::isel::VmirCompiledFn,
    layout: &crate::uchiguri::RamLayout,
    asm: &mut LirEmission,
) -> Result<(), String> {
    let mut resolved = compiled.vmir.clone();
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
    lower_vmir_to_lir(&resolved, &frame_addrs, asm)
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
    if let Err(errs) = verify::verify_vmir(func, true) {
        return Err(format!(
            "VMIR verification failed before lowering `{}`:\n{}",
            func.name,
            errs.join("\n")
        ));
    }

    asm.emit_item(LirItem::Blank).unwrap();
    asm.emit_item(LirItem::Label(func.sym.clone())).unwrap();
    if func.save_ix {
        asm.emit_instruction(LirInst::Push(Reg16::IX)).unwrap();
    }
    if func.save_iy {
        asm.emit_instruction(LirInst::Push(Reg16::IY)).unwrap();
    }

    // Track exact emitted byte offsets per block so backward `Djnz` never overflows Z80's
    // signed 8-bit displacement (`-128..=+127`); out-of-range latches fall back to
    // `dec b; jp nz, target` (which `relax_jp_to_jr` still folds back to `djnz` if in range).
    let mut counted_items = asm.lines().len();
    let mut cur_bytes = 0usize;
    let mut block_byte_start: HashMap<VBlockId, usize> = HashMap::new();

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
            lower_inst(func, frame_addrs, inst, asm)?;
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
                if func.save_iy {
                    asm.emit_instruction(LirInst::Pop(Reg16::IY)).unwrap();
                }
                if func.save_ix {
                    asm.emit_instruction(LirInst::Pop(Reg16::IX)).unwrap();
                }
                asm.emit_instruction(LirInst::Ret(*cond)).unwrap();
            }
            VmirTerm::Reti => {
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
    func: &VmirFunction,
    frame_addrs: &HashMap<FrameSlotId, SymExpr>,
    inst: &VmirInst,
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
        VmirInst::CallInd { helper, .. } => {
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
        VmirInst::InlineAsm { template, .. } => {
            for line in template.lines() {
                let trimmed = line.trim();
                if !trimmed.is_empty() {
                    asm.emit_item(crate::lir::parse_line(trimmed)).unwrap();
                }
            }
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
            global_addrs,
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
}
