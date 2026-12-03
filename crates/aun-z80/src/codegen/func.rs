use super::inst::{eval_inst_possible_bits, type_possible_mask};
use super::runtime::emit_port_write_op;
use super::{BitPackAction, EmitCtx, EmitGlobalEnv, RuntimeNeeds, U8PackTerm, fmt_uchiguri_mem};
use crate::analysis::{count_val_uses, is_signed_ty, z80_sym};
use crate::lir::builder as b;
use crate::lir::{LirEmission, Reg8, Reg16};
use crate::regalloc::{RegLoc, RegMask};
use aun_ir::*;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};

pub(super) fn emit_function(
    env: &EmitGlobalEnv<'_>,
    func: &IrFunction,
    runtime_needs: &mut RuntimeNeeds,
    asm: &mut LirEmission,
) -> Result<(), String> {
    let program = env.program;
    let analysis = env.analysis;
    let layout = env.layout;
    let scratch_base = layout
        .fn_scratch_bases
        .get(&func.id)
        .copied()
        .unwrap_or(layout.ram_end);

    let fname = z80_sym(&func.name);
    asm.emit_item(crate::lir::LirItem::Blank).unwrap();
    asm.emit_item(crate::lir::LirItem::Label(format!("{}", fname)))
        .unwrap();
    // IPRA clobber set callers rely on (registers outside it must survive this function).
    let fn_clobber_mask = analysis
        .fn_clobbers
        .get(func.id as usize)
        .copied()
        .unwrap_or(crate::regalloc::RegMask::BC.union(crate::regalloc::RegMask::DE));

    if func.interrupt_source.is_some() {
        // Preserve IY even when only a transitive callee or runtime helper writes it.
        emit_inst!(asm, Push, b::r16(Reg16::AF)).unwrap();
        emit_inst!(asm, Push, b::r16(Reg16::BC)).unwrap();
        emit_inst!(asm, Push, b::r16(Reg16::DE)).unwrap();
        emit_inst!(asm, Push, b::r16(Reg16::HL)).unwrap();
        emit_inst!(asm, Push, b::r16(Reg16::IX)).unwrap();
        emit_inst!(asm, Push, b::r16(Reg16::IY)).unwrap();
    }

    let fa = &analysis.fns[func.id as usize];
    if fa.is_abs_i16_leaf {
        emit_inst!(asm, Bit, b::imm(7), b::r8(Reg8::H)).unwrap();
        emit_inst!(asm, Ret, b::arg("z")).unwrap();
        emit_inst!(asm, Xor, b::r8(Reg8::A)).unwrap();
        emit_inst!(asm, Sub, b::r8(Reg8::L)).unwrap();
        emit_inst!(asm, Ld, b::r8(Reg8::L), b::r8(Reg8::A)).unwrap();
        emit_inst!(asm, Sbc, b::r8(Reg8::A), b::r8(Reg8::A)).unwrap();
        emit_inst!(asm, Sub, b::r8(Reg8::H)).unwrap();
        emit_inst!(asm, Ld, b::r8(Reg8::H), b::r8(Reg8::A)).unwrap();
        emit_inst!(asm, Ret).unwrap();
        return Ok(());
    }
    if env.opts.release && !env.opts.check_overflow && !func.is_pub && func.interrupt_source.is_none()
    {
        if let Some(d_str) = func.name.strip_prefix("__aun_bcd_to_ascii_")
            && let Ok(digits) = d_str.parse::<u8>()
            && (1..=16).contains(&digits)
            && func.param_count == 3
            && fa.ix_param_slot.is_none()
        {
            let load_de_from = if fa.uses_reg_param1 {
                None
            } else {
                let p1_addr = layout.slot_addrs[&(func.id, func.locals[1].id)];
                Some(fmt_uchiguri_mem(layout.ram_base, p1_addr))
            };
            super::bcd::emit_bcd_to_ascii_fast(asm, &fname, digits, load_de_from);
            return Ok(());
        }
        if let Some(d_str) = func.name.strip_prefix("__aun_bcd_digit_count_")
            && let Ok(digits) = d_str.parse::<u8>()
            && (1..=16).contains(&digits)
            && func.param_count == 1
            && fa.ix_param_slot.is_none()
        {
            super::bcd::emit_bcd_digit_count_fast(asm, &fname, digits);
            return Ok(());
        }
    }
    let ix_param_slot = fa.ix_param_slot;
    let save_ix = fa.save_ix;
    let hoisted_static_ix = fa
        .ix_static_elem
        .as_ref()
        .is_some_and(|ise| ise.hoist_param.is_some() && (!env.opts.check_bounds || ise.len == 0));
    let use_fast_entry = fa.uses_ix_static_fast_entry(env.opts.check_bounds);
    let only_fast = fa.uses_ix_static_only_fast(env.opts.check_bounds);
    let body_save_ix = if use_fast_entry { false } else { save_ix };
    if ix_param_slot.is_none() && body_save_ix {
        emit_inst!(asm, Push, b::r16(Reg16::IX)).unwrap();
    }
    let mut fused_skip_insts: HashSet<(usize, usize)> = HashSet::new();

    // Pre-collect same-block fused `p = p + k` pointer step updates for `ix_local_slot` / `iy_stepped_slot`.
    let mut fused_ix_step: HashMap<ValueId, i16> = HashMap::new();
    for cslot in [fa.ix_local_slot, fa.iy_stepped_slot].into_iter().flatten() {
        for (bi, bb) in func.blocks.iter().enumerate() {
            let mut blk_consts: HashMap<ValueId, i64> = HashMap::new();
            let mut blk_ix_loads: HashSet<ValueId> = HashSet::new();
            let mut blk_steps: HashMap<ValueId, (usize, i16)> = HashMap::new();
            for (ii, inst) in bb.insts.iter().enumerate() {
                match inst {
                    IrInst::ConstInt { dst, val, .. } => {
                        blk_consts.insert(*dst, *val);
                    }
                    IrInst::LoadLocal { dst, slot, .. } if *slot == cslot => {
                        blk_ix_loads.insert(*dst);
                    }
                    IrInst::BinOp {
                        dst,
                        op: IrBinOp::Add,
                        ty,
                        lhs,
                        rhs,
                        ..
                    } if program.type_size(ty) == 2 && count_val_uses(func, *dst) == 1 => {
                        let step_k = if blk_ix_loads.contains(lhs)
                            && let Some(&k) = blk_consts.get(rhs)
                            && (-32768..=32767).contains(&k)
                        {
                            Some(k as i16)
                        } else if blk_ix_loads.contains(rhs)
                            && let Some(&k) = blk_consts.get(lhs)
                            && (-32768..=32767).contains(&k)
                        {
                            Some(k as i16)
                        } else {
                            None
                        };
                        if let Some(k) = step_k {
                            blk_steps.insert(*dst, (ii, k));
                        }
                    }
                    IrInst::StoreLocal { slot, val, .. } if *slot == cslot => {
                        if let Some(&(binop_ii, k)) = blk_steps.get(val) {
                            fused_skip_insts.insert((bi, binop_ii));
                            fused_ix_step.insert(*val, k);
                        }
                        blk_ix_loads.clear();
                        blk_steps.clear();
                    }
                    _ => {}
                }
            }
        }
    }

    // Function-wide constant integer map (captures LICM-hoisted constants for latch countdown matching).
    let mut fn_consts: HashMap<ValueId, i64> = HashMap::new();
    for bb in &func.blocks {
        for inst in &bb.insts {
            if let IrInst::ConstInt { dst, val, .. } = inst {
                fn_consts.insert(*dst, *val);
            }
        }
    }
    let countdown_branches: Vec<Option<(usize, SlotId, RegLoc, BlockId, BlockId)>> = func
        .blocks
        .iter()
        .map(|bb| {
            detect_countdown_latch(program, func, bb, &fn_consts).and_then(
                |(skip_from, slot, then_bb, else_bb)| {
                    let reg = fa.reg_alloc.slot_reg(slot)?;
                    Some((skip_from, slot, reg, then_bb, else_bb))
                },
            )
        })
        .collect();

    // Pre-collect same-block fused `r = r + k` step updates for register-allocated locals (`B`, `C`, `BC`).
    let mut fused_reg_step: HashMap<ValueId, i16> = HashMap::new();
    if !fa.reg_alloc.slot_regs.is_empty() {
        for (bi, bb) in func.blocks.iter().enumerate() {
            let limit_ii =
                countdown_branches[bi].map_or(bb.insts.len(), |(skip_from, _, _, _, _)| skip_from);
            let mut blk_consts: HashMap<ValueId, i64> = HashMap::new();
            let mut blk_reg_loads: HashMap<ValueId, (SlotId, RegLoc)> = HashMap::new();
            let mut blk_reg_steps: HashMap<ValueId, (SlotId, RegLoc, usize, i16)> = HashMap::new();
            let invalidate_reg_mask =
                |mask: crate::regalloc::RegMask,
                 loads: &mut HashMap<ValueId, (SlotId, RegLoc)>,
                 steps: &mut HashMap<ValueId, (SlotId, RegLoc, usize, i16)>| {
                    loads.retain(|_, (_, r)| !r.mask().intersects(mask));
                    steps.retain(|_, (_, r, _, _)| !r.mask().intersects(mask));
                };
            for (ii, inst) in bb.insts[..limit_ii].iter().enumerate() {
                if fused_skip_insts.contains(&(bi, ii)) {
                    continue;
                }
                match inst {
                    IrInst::ConstInt { dst, val, .. } => {
                        blk_consts.insert(*dst, *val);
                    }
                    IrInst::LoadLocal { dst, slot, .. } => {
                        if let Some(reg) = fa.reg_alloc.slot_reg(*slot) {
                            blk_reg_loads.insert(*dst, (*slot, reg));
                        }
                    }
                    IrInst::BinOp {
                        dst,
                        op: op @ (IrBinOp::Add | IrBinOp::Sub),
                        mode,
                        ty,
                        lhs,
                        rhs,
                        ..
                    } if *mode != ArithMode::Saturating && count_val_uses(func, *dst) == 1 => {
                        let sz = program.type_size(ty);
                        let matched = if let Some(&(slot, reg)) = blk_reg_loads.get(lhs)
                            && let Some(&k_raw) = blk_consts.get(rhs)
                        {
                            let k = if *op == IrBinOp::Sub { -k_raw } else { k_raw };
                            Some((slot, reg, k))
                        } else if *op == IrBinOp::Add
                            && let Some(&(slot, reg)) = blk_reg_loads.get(rhs)
                            && let Some(&k) = blk_consts.get(lhs)
                        {
                            Some((slot, reg, k))
                        } else {
                            None
                        };
                        if let Some((slot, reg, k)) = matched {
                            let ok = match reg {
                                RegLoc::BC | RegLoc::DE => sz == 2 && (-2..=2).contains(&k) && k != 0,
                                RegLoc::B | RegLoc::C | RegLoc::D | RegLoc::E => {
                                    sz == 1 && (-1..=1).contains(&k) && k != 0
                                }
                            };
                            if ok {
                                blk_reg_steps.insert(*dst, (slot, reg, ii, k as i16));
                            }
                        }
                        let ic =
                            crate::regalloc::inst_internal_clobber_mask(program, inst, &blk_consts);
                        if ic != crate::regalloc::RegMask::NONE {
                            invalidate_reg_mask(ic, &mut blk_reg_loads, &mut blk_reg_steps);
                        }
                    }
                    IrInst::StoreLocal { slot, val, .. } => {
                        if let Some(reg) = fa.reg_alloc.slot_reg(*slot) {
                            if let Some(&(s_slot, _, binop_ii, k)) = blk_reg_steps.get(val)
                                && s_slot == *slot
                            {
                                fused_skip_insts.insert((bi, binop_ii));
                                fused_reg_step.insert(*val, k);
                            }
                            invalidate_reg_mask(reg.mask(), &mut blk_reg_loads, &mut blk_reg_steps);
                        }
                    }
                    IrInst::Call { func: cid, .. } => {
                        let cm = analysis
                            .fn_clobbers
                            .get(*cid as usize)
                            .copied()
                            .unwrap_or(crate::regalloc::RegMask::BC);
                        invalidate_reg_mask(cm, &mut blk_reg_loads, &mut blk_reg_steps);
                    }
                    IrInst::CallIndirect { .. } => {
                        invalidate_reg_mask(
                            crate::regalloc::RegMask::BC,
                            &mut blk_reg_loads,
                            &mut blk_reg_steps,
                        );
                    }
                    IrInst::ExternCall { extern_fn, .. } => {
                        let em = crate::regalloc::extern_clobber_mask(
                            &program.externs[*extern_fn as usize],
                        );
                        invalidate_reg_mask(em, &mut blk_reg_loads, &mut blk_reg_steps);
                    }
                    other => {
                        let ic = crate::regalloc::inst_internal_clobber_mask(
                            program,
                            other,
                            &blk_consts,
                        );
                        if ic != crate::regalloc::RegMask::NONE {
                            invalidate_reg_mask(ic, &mut blk_reg_loads, &mut blk_reg_steps);
                        }
                    }
                }
            }
        }
    }

    // Pre-collect same-block unsigned `Cast(u8 -> u16)` whose sole consumer is `IndexAddr`.
    let mut fused_index_u8_cast: HashMap<ValueId, ValueId> = HashMap::new();
    for (bi, bb) in func.blocks.iter().enumerate() {
        let mut val_slot: HashMap<ValueId, SlotId> = HashMap::new();
        let mut const_u8: HashSet<ValueId> = HashSet::new();
        let mut cands: HashMap<ValueId, (usize, ValueId, Option<SlotId>)> = HashMap::new();
        for (ii, inst) in bb.insts.iter().enumerate() {
            if fused_skip_insts.contains(&(bi, ii)) {
                continue;
            }
            match inst {
                IrInst::ConstInt { dst, ty, .. } if program.type_size(ty) == 1 => {
                    const_u8.insert(*dst);
                }
                IrInst::LoadLocal { dst, slot, .. } => {
                    val_slot.insert(*dst, *slot);
                }
                IrInst::Cast {
                    dst,
                    val,
                    from_ty,
                    to_ty,
                } if !is_signed_ty(from_ty)
                    && program.type_size(from_ty) == 1
                    && program.type_size(to_ty) == 2
                    && (val_slot.contains_key(val) || const_u8.contains(val))
                    && count_val_uses(func, *dst) == 1 =>
                {
                    cands.insert(*dst, (ii, *val, val_slot.get(val).copied()));
                }
                IrInst::IndexAddr { index, .. } => {
                    if let Some((cast_ii, u8_src, _)) = cands.remove(index) {
                        fused_skip_insts.insert((bi, cast_ii));
                        fused_index_u8_cast.insert(*index, u8_src);
                    }
                }
                IrInst::StoreLocal { slot, .. } => {
                    cands.retain(|_, (_, _, s)| *s != Some(*slot));
                }
                IrInst::StorePtr { .. }
                | IrInst::MemSet { .. }
                | IrInst::MemCopy { .. }
                | IrInst::MemFill { .. }
                | IrInst::Call { .. }
                | IrInst::CallIndirect { .. }
                | IrInst::ExternCall { .. }
                | IrInst::StateDispatch { .. }
                | IrInst::StateTransition { .. }
                | IrInst::PoolAlloc { .. }
                | IrInst::PoolFree { .. }
                | IrInst::QueuePush { .. }
                | IrInst::QueuePop { .. }
                | IrInst::BankEnter { .. }
                | IrInst::BankExit { .. }
                | IrInst::CriticalEnter
                | IrInst::CriticalExit
                | IrInst::InlineAsm { .. } => {
                    cands.clear();
                }
                _ => {}
            }
        }
    }

    if use_fast_entry
        && !only_fast
        && let Some(ise) = fa.ix_static_elem.as_ref()
        && let Some(idx_slot) = ise.hoist_param
    {
        if save_ix {
            emit_inst!(asm, Push, b::r16(Reg16::IX)).unwrap();
        }
        let p0_sz = if func.param_count > 0 {
            program.type_size(&func.locals[0].ty)
        } else {
            0
        };
        let extra_uses_d = fa.extra_reg_params.iter().any(|&(_, r)| r == RegLoc::D);
        let extra_uses_b = fa.extra_reg_params.iter().any(|&(_, r)| r == RegLoc::B);
        let preserve_p0 = func.param_count > 0 && (idx_slot != 0 || !ise.hoist_param_dead_in_body);
        let preserve_p1 =
            (fa.uses_reg_param1 && (idx_slot != 1 || !ise.hoist_param_dead_in_body)) || extra_uses_d;
        let preserve_p2 =
            (fa.uses_reg_param2 && (idx_slot != 2 || !ise.hoist_param_dead_in_body)) || extra_uses_b;
        if preserve_p0 {
            match p0_sz {
                1 => {
                    emit_inst!(asm, Push, b::r16(Reg16::AF)).unwrap();
                }
                2 => {
                    emit_inst!(asm, Push, b::r16(Reg16::HL)).unwrap();
                }
                4 => {
                    emit_inst!(asm, Push, b::r16(Reg16::HL)).unwrap();
                    emit_inst!(asm, Push, b::r16(Reg16::DE)).unwrap();
                }
                _ => {}
            }
        }
        if preserve_p1 {
            emit_inst!(asm, Push, b::r16(Reg16::DE)).unwrap();
        }
        if preserve_p2 {
            emit_inst!(asm, Push, b::r16(Reg16::BC)).unwrap();
        }

        let idx_size = program.type_size(&func.locals[idx_slot as usize].ty);
        let small_u8_mul = super::runtime::is_small_u8_array_mul(ise.len, ise.elem_size);
        let use_mul_a = idx_size == 1 && !small_u8_mul && env.shared_muls.contains(&ise.elem_size);
        if small_u8_mul {
            if idx_slot == 0 {
                if idx_size == 1 {
                    emit_inst!(asm, Ld, b::r8(Reg8::L), b::r8(Reg8::A)).unwrap();
                } else {
                    emit_inst!(asm, Ld, b::r8(Reg8::A), b::r8(Reg8::L)).unwrap();
                }
            } else if idx_slot == 1 && fa.uses_reg_param1 {
                emit_inst!(asm, Ld, b::r8(Reg8::A), b::r8(Reg8::E)).unwrap();
                emit_inst!(asm, Ld, b::r8(Reg8::L), b::r8(Reg8::A)).unwrap();
            } else if idx_slot == 2 && fa.uses_reg_param2 {
                emit_inst!(asm, Ld, b::r8(Reg8::A), b::r8(Reg8::C)).unwrap();
                emit_inst!(asm, Ld, b::r8(Reg8::L), b::r8(Reg8::A)).unwrap();
            } else {
                let sa = layout.slot_addrs[&(func.id, idx_slot)];
                let sa_mem = fmt_uchiguri_mem(layout.ram_base, sa);
                emit_inst!(asm, Ld, b::r8(Reg8::A), b::arg(&sa_mem)).unwrap();
                emit_inst!(asm, Ld, b::r8(Reg8::L), b::r8(Reg8::A)).unwrap();
            }
            super::runtime::emit_mul_u8_const(ise.elem_size, "l", asm);
        } else if use_mul_a {
            if idx_slot == 0 {
                // `idx` is already in `A`.
            } else if idx_slot == 1 && fa.uses_reg_param1 {
                emit_inst!(asm, Ld, b::r8(Reg8::A), b::r8(Reg8::E)).unwrap();
            } else if idx_slot == 2 && fa.uses_reg_param2 {
                emit_inst!(asm, Ld, b::r8(Reg8::A), b::r8(Reg8::C)).unwrap();
            } else {
                let sa = layout.slot_addrs[&(func.id, idx_slot)];
                let sa_mem = fmt_uchiguri_mem(layout.ram_base, sa);
                emit_inst!(asm, Ld, b::r8(Reg8::A), b::arg(&sa_mem)).unwrap();
            }
            emit_inst!(
                asm,
                Call,
                b::symbol(format!("__aun_mul_a_{}", ise.elem_size))
            )
            .unwrap();
        } else {
            if idx_size == 1 {
                if idx_slot == 0 {
                    emit_inst!(asm, Ld, b::r8(Reg8::L), b::r8(Reg8::A)).unwrap();
                } else if idx_slot == 1 && fa.uses_reg_param1 {
                    emit_inst!(asm, Ld, b::r8(Reg8::L), b::r8(Reg8::E)).unwrap();
                } else if idx_slot == 2 && fa.uses_reg_param2 {
                    emit_inst!(asm, Ld, b::r8(Reg8::L), b::r8(Reg8::C)).unwrap();
                } else {
                    let sa = layout.slot_addrs[&(func.id, idx_slot)];
                    let sa_mem = fmt_uchiguri_mem(layout.ram_base, sa);
                    emit_inst!(asm, Ld, b::r8(Reg8::A), b::arg(&sa_mem)).unwrap();
                    emit_inst!(asm, Ld, b::r8(Reg8::L), b::r8(Reg8::A)).unwrap();
                }
                emit_inst!(asm, Ld, b::r8(Reg8::H), b::imm(0)).unwrap();
            } else if idx_slot == 0 {
                // `idx` is already in `HL`.
            } else if idx_slot == 1 && fa.uses_reg_param1 {
                emit_inst!(asm, Ex, b::r16(Reg16::DE), b::r16(Reg16::HL)).unwrap();
            } else if idx_slot == 2 && fa.uses_reg_param2 {
                emit_inst!(asm, Ld, b::r8(Reg8::H), b::r8(Reg8::B)).unwrap();
                emit_inst!(asm, Ld, b::r8(Reg8::L), b::r8(Reg8::C)).unwrap();
            } else {
                let sa = layout.slot_addrs[&(func.id, idx_slot)];
                let sa_mem = fmt_uchiguri_mem(layout.ram_base, sa);
                emit_inst!(asm, Ld, b::r16(Reg16::HL), b::arg(&sa_mem)).unwrap();
            }
            if env.shared_muls.contains(&ise.elem_size) {
                emit_inst!(
                    asm,
                    Call,
                    b::symbol(format!("__aun_mul_hl_{}", ise.elem_size))
                )
                .unwrap();
            } else {
                super::runtime::emit_mul_hl_const(ise.elem_size, asm);
            }
        }
        let g = &program.globals[ise.global as usize];
        if g.in_rom || g.is_extern {
            if ise.base_offset == 0 {
                emit_inst!(asm, Ld, b::r16(Reg16::DE), b::arg(&g.name)).unwrap();
            } else {
                emit_inst!(
                    asm,
                    Ld,
                    b::r16(Reg16::DE),
                    b::offset_arg(b::arg(&g.name), b::arg(&ise.base_offset), false)
                )
                .unwrap();
            }
        } else {
            let ga = layout.global_addrs[&ise.global].wrapping_add(ise.base_offset);
            let is_u = g.fixed_addr.is_none() && g.space.is_none();
            let imm = if is_u {
                super::fmt_uchiguri_imm(layout.ram_base, ga)
            } else {
                b::imm(ga)
            };
            emit_inst!(asm, Ld, b::r16(Reg16::DE), b::arg(&imm)).unwrap();
        }
        emit_inst!(asm, Add, b::r16(Reg16::HL), b::r16(Reg16::DE)).unwrap();
        emit_inst!(asm, Push, b::r16(Reg16::HL)).unwrap();
        emit_inst!(asm, Pop, b::r16(Reg16::IX)).unwrap();

        if preserve_p2 {
            emit_inst!(asm, Pop, b::r16(Reg16::BC)).unwrap();
        }
        if preserve_p1 {
            emit_inst!(asm, Pop, b::r16(Reg16::DE)).unwrap();
        }
        if preserve_p0 {
            match p0_sz {
                1 => {
                    emit_inst!(asm, Pop, b::r16(Reg16::AF)).unwrap();
                }
                2 => {
                    emit_inst!(asm, Pop, b::r16(Reg16::HL)).unwrap();
                }
                4 => {
                    emit_inst!(asm, Pop, b::r16(Reg16::DE)).unwrap();
                    emit_inst!(asm, Pop, b::r16(Reg16::HL)).unwrap();
                }
                _ => {}
            }
        }
        if save_ix {
            emit_inst!(asm, Call, b::symbol(format!("{}__ix", fname))).unwrap();
            emit_inst!(asm, Pop, b::r16(Reg16::IX)).unwrap();
            emit_inst!(asm, Ret).unwrap();
        }
        asm.emit_item(crate::lir::LirItem::Label(format!("{}__ix", fname)))
            .unwrap();
    }

    let fast_skip_slot = if use_fast_entry {
        fa.ix_static_elem
            .as_ref()
            .filter(|ise| ise.hoist_param_dead_in_body)
            .and_then(|ise| ise.hoist_param)
    } else {
        None
    };
    let p0_read = slot_is_read(func, 0);
    let p1_read = slot_is_read(func, 1);
    let save_iy = fa.uses_iy();
    let mut p0_unpacked = false;
    // Whether storing params 1 and 3.. leaves `A` alone.
    let rest_of_prologue_keeps_a = (!fa.uses_reg_param1
        || !p1_read
        || ix_param_slot == Some(1)
        || fa.reg_alloc.slot_reg(1).is_some()
        || fa.entry_direct_params.contains_key(&1)
        || program.type_size(&func.locals[1].ty) != 1)
        && fa.extra_reg_params.iter().all(|&(p, reg)| {
            !slot_is_read(func, p as SlotId)
                || fa.reg_alloc.slot_reg(p as SlotId) == Some(reg)
                || fa.entry_direct_params.contains_key(&(p as SlotId))
        });

    // Entry: 1st param passed in A/HL (or IX); 2nd in E/DE (or IX); 3rd in C/BC (when `uses_reg_param2`);
    // remaining params live in Uchiguri parameter slots. Unpack p2 first when needed so p0/p1 don't clobber `C`/`BC`.
    if fa.uses_reg_param2
        && fast_skip_slot != Some(2)
        && !fa.entry_direct_params.contains_key(&2)
    {
        let p2 = &func.locals[2];
        let p2_sz = program.type_size(&p2.ty);
        match fa.reg_alloc.slot_reg(2) {
            Some(RegLoc::C | RegLoc::BC) => {}
            Some(RegLoc::B) => {
                emit_inst!(asm, Ld, b::r8(Reg8::B), b::r8(Reg8::C)).unwrap();
            }
            Some(RegLoc::D) => {
                emit_inst!(asm, Ld, b::r8(Reg8::D), b::r8(Reg8::C)).unwrap();
            }
            Some(RegLoc::E) => {
                emit_inst!(asm, Ld, b::r8(Reg8::E), b::r8(Reg8::C)).unwrap();
            }
            Some(RegLoc::DE) => {
                emit_inst!(asm, Ld, b::r8(Reg8::D), b::r8(Reg8::B)).unwrap();
                emit_inst!(asm, Ld, b::r8(Reg8::E), b::r8(Reg8::C)).unwrap();
            }
            None => {
                let m2 = fmt_uchiguri_mem(layout.ram_base, layout.slot_addrs[&(func.id, p2.id)]);
                if p2_sz == 2 {
                    emit_inst!(asm, Ld, b::arg(&m2), b::r16(Reg16::BC)).unwrap();
                } else {
                    let p0_in_a = func.param_count > 0
                        && fast_skip_slot != Some(0)
                        && ix_param_slot != Some(0)
                        && program.type_size(&func.locals[0].ty) == 1;
                    if !p0_in_a {
                        emit_inst!(asm, Ld, b::r8(Reg8::A), b::r8(Reg8::C)).unwrap();
                        emit_inst!(asm, Ld, b::arg(&m2), b::r8(Reg8::A)).unwrap();
                    } else if fa.reg_alloc.slot_reg(0) != Some(RegLoc::C)
                        && !(p0_read_once_at_entry(func) && rest_of_prologue_keeps_a)
                    {
                        // Placing param 0 first leaves the `ld (slot), a` form, which the
                        // peephole can turn into a stack spill.
                        match fa.reg_alloc.slot_reg(0) {
                            Some(RegLoc::B) => {
                                emit_inst!(asm, Ld, b::r8(Reg8::B), b::r8(Reg8::A)).unwrap();
                            }
                            Some(RegLoc::D) => {
                                emit_inst!(asm, Ld, b::r8(Reg8::D), b::r8(Reg8::A)).unwrap();
                            }
                            Some(RegLoc::E) => {
                                emit_inst!(asm, Ld, b::r8(Reg8::E), b::r8(Reg8::A)).unwrap();
                            }
                            None => {
                                let m0 = fmt_uchiguri_mem(
                                    layout.ram_base,
                                    layout.slot_addrs[&(func.id, func.locals[0].id)],
                                );
                                emit_inst!(asm, Ld, b::arg(&m0), b::r8(Reg8::A)).unwrap();
                            }
                            _ => {}
                        }
                        p0_unpacked = true;
                        emit_inst!(asm, Ld, b::r8(Reg8::A), b::r8(Reg8::C)).unwrap();
                        emit_inst!(asm, Ld, b::arg(&m2), b::r8(Reg8::A)).unwrap();
                    } else {
                        // Keep param 0 in `A` for a register it moves to (directly or through
                        // an entry copy); `HL` is free when param 0 is one byte.
                        let i2 = super::fmt_uchiguri_imm(
                            layout.ram_base,
                            layout.slot_addrs[&(func.id, p2.id)],
                        );
                        emit_inst!(asm, Ld, b::r16(Reg16::HL), b::arg(&i2)).unwrap();
                        emit_inst!(asm, Ld, b::mem(b::r16(Reg16::HL)), b::r8(Reg8::C)).unwrap();
                    }
                }
            }
        }
    }
    if func.param_count > 0
        && fast_skip_slot != Some(0)
        && !p0_unpacked
        && !fa.entry_direct_params.contains_key(&0)
        && (p0_read || ix_param_slot == Some(0))
    {
        let p0 = &func.locals[0];
        let p0_addr = layout.slot_addrs[&(func.id, p0.id)];
        if ix_param_slot == Some(0) {
            if !fa.ix_in_reg {
                if save_ix {
                    emit_inst!(asm, Push, b::r16(Reg16::IX)).unwrap();
                }
                emit_inst!(asm, Push, b::r16(Reg16::HL)).unwrap();
                emit_inst!(asm, Pop, b::r16(Reg16::IX)).unwrap();
            }
        } else if let Some(reg) = fa.reg_alloc.slot_reg(0) {
            match reg {
                crate::regalloc::RegLoc::C => {
                    emit_inst!(asm, Ld, b::r8(Reg8::C), b::r8(Reg8::A)).unwrap();
                }
                crate::regalloc::RegLoc::B => {
                    emit_inst!(asm, Ld, b::r8(Reg8::B), b::r8(Reg8::A)).unwrap();
                }
                crate::regalloc::RegLoc::D => {
                    emit_inst!(asm, Ld, b::r8(Reg8::D), b::r8(Reg8::A)).unwrap();
                }
                crate::regalloc::RegLoc::E => {
                    emit_inst!(asm, Ld, b::r8(Reg8::E), b::r8(Reg8::A)).unwrap();
                }
                crate::regalloc::RegLoc::BC => {
                    emit_inst!(asm, Ld, b::r8(Reg8::B), b::r8(Reg8::H)).unwrap();
                    emit_inst!(asm, Ld, b::r8(Reg8::C), b::r8(Reg8::L)).unwrap();
                }
                crate::regalloc::RegLoc::DE => {
                    emit_inst!(asm, Ld, b::r8(Reg8::D), b::r8(Reg8::H)).unwrap();
                    emit_inst!(asm, Ld, b::r8(Reg8::E), b::r8(Reg8::L)).unwrap();
                }
            }
        } else {
            let m0 = fmt_uchiguri_mem(layout.ram_base, p0_addr);
            match program.type_size(&p0.ty) {
                1 => {
                    emit_inst!(asm, Ld, b::arg(&m0), b::r8(Reg8::A)).unwrap();
                }
                2 => {
                    emit_inst!(asm, Ld, b::arg(&m0), b::r16(Reg16::HL)).unwrap();
                }
                4 => {
                    let m2 = fmt_uchiguri_mem(layout.ram_base, p0_addr.wrapping_add(2));
                    emit_inst!(asm, Ld, b::arg(&m0), b::r16(Reg16::DE)).unwrap();
                    emit_inst!(asm, Ld, b::arg(&m2), b::r16(Reg16::HL)).unwrap();
                }
                _ => {}
            }
        }
    }
    if fa.uses_reg_param1
        && fast_skip_slot != Some(1)
        && !fa.entry_direct_params.contains_key(&1)
        && (p1_read || ix_param_slot == Some(1))
    {
        let p1 = &func.locals[1];
        let p1_addr = layout.slot_addrs[&(func.id, p1.id)];
        if ix_param_slot == Some(1) {
            if !fa.ix_in_reg {
                if save_ix {
                    emit_inst!(asm, Push, b::r16(Reg16::IX)).unwrap();
                }
                emit_inst!(asm, Push, b::r16(Reg16::DE)).unwrap();
                emit_inst!(asm, Pop, b::r16(Reg16::IX)).unwrap();
            }
        } else if let Some(reg) = fa.reg_alloc.slot_reg(1) {
            match reg {
                crate::regalloc::RegLoc::C => {
                    emit_inst!(asm, Ld, b::r8(Reg8::C), b::r8(Reg8::E)).unwrap();
                }
                crate::regalloc::RegLoc::B => {
                    emit_inst!(asm, Ld, b::r8(Reg8::B), b::r8(Reg8::E)).unwrap();
                }
                crate::regalloc::RegLoc::D => {
                    emit_inst!(asm, Ld, b::r8(Reg8::D), b::r8(Reg8::E)).unwrap();
                }
                crate::regalloc::RegLoc::E => {}
                crate::regalloc::RegLoc::BC => {
                    emit_inst!(asm, Ld, b::r8(Reg8::B), b::r8(Reg8::D)).unwrap();
                    emit_inst!(asm, Ld, b::r8(Reg8::C), b::r8(Reg8::E)).unwrap();
                }
                crate::regalloc::RegLoc::DE => {}
            }
        } else {
            let m1 = fmt_uchiguri_mem(layout.ram_base, p1_addr);
            match program.type_size(&p1.ty) {
                1 => {
                    emit_inst!(asm, Ld, b::r8(Reg8::A), b::r8(Reg8::E)).unwrap();
                    emit_inst!(asm, Ld, b::arg(&m1), b::r8(Reg8::A)).unwrap();
                }
                2 => {
                    emit_inst!(asm, Ld, b::arg(&m1), b::r16(Reg16::DE)).unwrap();
                }
                _ => {}
            }
        }
    }
    // Extra params arrive in `B` / `D`. Those not allocated there go to their slots now that
    // `A` has been consumed.
    for &(p, reg) in &fa.extra_reg_params {
        if slot_is_read(func, p as SlotId)
            && fa.reg_alloc.slot_reg(p as SlotId) != Some(reg)
            && !fa.entry_direct_params.contains_key(&(p as SlotId))
        {
            let local = &func.locals[p];
            let mem = fmt_uchiguri_mem(layout.ram_base, layout.slot_addrs[&(func.id, local.id)]);
            emit_inst!(asm, Ld, b::r8(Reg8::A), b::arg(&reg.reg8_name())).unwrap();
            emit_inst!(asm, Ld, b::arg(&mem), b::r8(Reg8::A)).unwrap();
        }
    }
    if save_iy {
        emit_inst!(asm, Push, b::r16(Reg16::IY)).unwrap();
    }

    if hoisted_static_ix
        && !use_fast_entry
        && let Some(ise) = fa.ix_static_elem.as_ref()
        && let Some(idx_slot) = ise.hoist_param
    {
        let idx_size = program.type_size(&func.locals[idx_slot as usize].ty);
        let small_u8_mul = super::runtime::is_small_u8_array_mul(ise.len, ise.elem_size);
        let use_mul_a = idx_size == 1 && !small_u8_mul && env.shared_muls.contains(&ise.elem_size);
        let reg_opt = fa.reg_alloc.slot_reg(idx_slot);
        if small_u8_mul {
            if idx_size == 1 {
                if let Some(r) = reg_opt {
                    let rname = r.reg8_name();
                    emit_inst!(asm, Ld, b::r8(Reg8::A), b::arg(&rname)).unwrap();
                    super::runtime::emit_mul_u8_const(ise.elem_size, rname, asm);
                } else {
                    let sa = layout.slot_addrs[&(func.id, idx_slot)];
                    let sa_mem = fmt_uchiguri_mem(layout.ram_base, sa);
                    emit_inst!(asm, Ld, b::r8(Reg8::A), b::arg(&sa_mem)).unwrap();
                    emit_inst!(asm, Ld, b::r8(Reg8::L), b::r8(Reg8::A)).unwrap();
                    super::runtime::emit_mul_u8_const(ise.elem_size, "l", asm);
                }
            } else if reg_opt == Some(RegLoc::BC) {
                emit_inst!(asm, Ld, b::r8(Reg8::A), b::r8(Reg8::C)).unwrap();
                super::runtime::emit_mul_u8_const(ise.elem_size, "c", asm);
            } else if reg_opt == Some(RegLoc::DE) {
                emit_inst!(asm, Ld, b::r8(Reg8::A), b::r8(Reg8::E)).unwrap();
                super::runtime::emit_mul_u8_const(ise.elem_size, "e", asm);
            } else {
                let sa = layout.slot_addrs[&(func.id, idx_slot)];
                let sa_mem = fmt_uchiguri_mem(layout.ram_base, sa);
                emit_inst!(asm, Ld, b::r8(Reg8::A), b::arg(&sa_mem)).unwrap();
                emit_inst!(asm, Ld, b::r8(Reg8::L), b::r8(Reg8::A)).unwrap();
                super::runtime::emit_mul_u8_const(ise.elem_size, "l", asm);
            }
        } else if use_mul_a {
            if let Some(r) = reg_opt {
                emit_inst!(asm, Ld, b::r8(Reg8::A), b::arg(&r.reg8_name())).unwrap();
            } else {
                let sa = layout.slot_addrs[&(func.id, idx_slot)];
                let sa_mem = fmt_uchiguri_mem(layout.ram_base, sa);
                emit_inst!(asm, Ld, b::r8(Reg8::A), b::arg(&sa_mem)).unwrap();
            }
            emit_inst!(
                asm,
                Call,
                b::symbol(format!("__aun_mul_a_{}", ise.elem_size))
            )
            .unwrap();
        } else {
            if idx_size == 1 {
                if let Some(r) = reg_opt {
                    emit_inst!(asm, Ld, b::r8(Reg8::L), b::arg(&r.reg8_name())).unwrap();
                } else {
                    let sa = layout.slot_addrs[&(func.id, idx_slot)];
                    let sa_mem = fmt_uchiguri_mem(layout.ram_base, sa);
                    emit_inst!(asm, Ld, b::r8(Reg8::A), b::arg(&sa_mem)).unwrap();
                    emit_inst!(asm, Ld, b::r8(Reg8::L), b::r8(Reg8::A)).unwrap();
                }
                emit_inst!(asm, Ld, b::r8(Reg8::H), b::imm(0)).unwrap();
            } else if reg_opt == Some(RegLoc::BC) {
                emit_inst!(asm, Ld, b::r8(Reg8::L), b::r8(Reg8::C)).unwrap();
                emit_inst!(asm, Ld, b::r8(Reg8::H), b::r8(Reg8::B)).unwrap();
            } else if reg_opt == Some(RegLoc::DE) {
                emit_inst!(asm, Ld, b::r8(Reg8::L), b::r8(Reg8::E)).unwrap();
                emit_inst!(asm, Ld, b::r8(Reg8::H), b::r8(Reg8::D)).unwrap();
            } else {
                let sa = layout.slot_addrs[&(func.id, idx_slot)];
                let sa_mem = fmt_uchiguri_mem(layout.ram_base, sa);
                emit_inst!(asm, Ld, b::r16(Reg16::HL), b::arg(&sa_mem)).unwrap();
            }
            if env.shared_muls.contains(&ise.elem_size) {
                emit_inst!(
                    asm,
                    Call,
                    b::symbol(format!("__aun_mul_hl_{}", ise.elem_size))
                )
                .unwrap();
            } else {
                super::runtime::emit_mul_hl_const(ise.elem_size, asm);
            }
        }
        let g = &program.globals[ise.global as usize];
        if g.in_rom || g.is_extern {
            if ise.base_offset == 0 {
                emit_inst!(asm, Ld, b::r16(Reg16::DE), b::arg(&g.name)).unwrap();
            } else {
                emit_inst!(
                    asm,
                    Ld,
                    b::r16(Reg16::DE),
                    b::offset_arg(b::arg(&g.name), b::arg(&ise.base_offset), false)
                )
                .unwrap();
            }
        } else {
            let ga = layout.global_addrs[&ise.global].wrapping_add(ise.base_offset);
            let is_u = g.fixed_addr.is_none() && g.space.is_none();
            let imm = if is_u {
                super::fmt_uchiguri_imm(layout.ram_base, ga)
            } else {
                b::imm(ga)
            };
            emit_inst!(asm, Ld, b::r16(Reg16::DE), b::arg(&imm)).unwrap();
        }
        emit_inst!(asm, Add, b::r16(Reg16::HL), b::r16(Reg16::DE)).unwrap();
        emit_inst!(asm, Push, b::r16(Reg16::HL)).unwrap();
        emit_inst!(asm, Pop, b::r16(Reg16::IX)).unwrap();
    }

    if hoisted_static_ix && let Some(ise) = fa.ix_static_elem.as_ref() {
        let mut dead_idx_vals: HashSet<ValueId> = HashSet::new();
        let all_uses_dead = |v: ValueId, dead_set: &HashSet<ValueId>| {
            let mut had_dead_use = false;
            for (bi, bb) in func.blocks.iter().enumerate() {
                for (ii, inst) in bb.insts.iter().enumerate() {
                    if !inst.uses_val(v) {
                        continue;
                    }
                    let ok = match inst {
                        IrInst::IndexAddr { dst, index, .. }
                            if ise.index_vals.contains(dst) && *index == v =>
                        {
                            had_dead_use = true;
                            true
                        }
                        IrInst::Cast { dst, val, .. } if dead_set.contains(dst) && *val == v => {
                            had_dead_use = true;
                            true
                        }
                        IrInst::Call {
                            func: cid, args, ..
                        } if use_fast_entry
                            && fa.ix_static_fast_calls.contains(&(bi, ii))
                            && analysis.fns.get(*cid as usize).is_some_and(|c_fa| {
                                c_fa.uses_ix_static_fast_entry(env.opts.check_bounds)
                                    && c_fa.ix_static_elem.as_ref().is_some_and(|c_ise| {
                                        c_ise.hoist_param_dead_in_body
                                            && c_ise.hoist_param.is_some_and(|k_hp| {
                                                args.get(k_hp as usize) == Some(&v)
                                                    && args.iter().enumerate().all(|(j, &av)| {
                                                        j == k_hp as usize || av != v
                                                    })
                                            })
                                    })
                            }) =>
                        {
                            had_dead_use = true;
                            true
                        }
                        _ => false,
                    };
                    if !ok {
                        return false;
                    }
                }
                if matches!(
                    bb.term,
                    Terminator::Return(Some(tv)) | Terminator::Branch { cond: tv, .. } if tv == v
                ) {
                    return false;
                }
            }
            had_dead_use
        };
        loop {
            let mut added = false;
            for (bi, bb) in func.blocks.iter().enumerate() {
                for (ii, inst) in bb.insts.iter().enumerate() {
                    if let IrInst::Cast { dst, .. } = inst
                        && !dead_idx_vals.contains(dst)
                        && all_uses_dead(*dst, &dead_idx_vals)
                    {
                        fused_skip_insts.insert((bi, ii));
                        dead_idx_vals.insert(*dst);
                        added = true;
                    }
                }
            }
            if !added {
                break;
            }
        }
        fused_index_u8_cast.retain(|k, _| !dead_idx_vals.contains(k));
        for (bi, bb) in func.blocks.iter().enumerate() {
            for (ii, inst) in bb.insts.iter().enumerate() {
                if let IrInst::LoadLocal { dst, .. } = inst
                    && !fused_index_u8_cast.values().any(|&u| u == *dst)
                    && all_uses_dead(*dst, &dead_idx_vals)
                {
                    fused_skip_insts.insert((bi, ii));
                }
            }
        }
    }

    let fused_cmp_dsts = &fa.fused_cmp_dsts;

    // Pre-collect same-block fused 16-bit `x ^ (x << 7|8)` and unsigned `x ^ (x >> 8..=15)`.
    let mut fused_xor_shift: HashMap<ValueId, (ValueId, IrBinOp, u8)> = HashMap::new();
    {
        let mut quick_consts: HashMap<ValueId, i64> = HashMap::new();
        for (bi, bb) in func.blocks.iter().enumerate() {
            // Map shift dst -> (inst_idx, src_val, src_slot_opt, op, k)
            let mut blk_shifts: HashMap<ValueId, (usize, ValueId, Option<SlotId>, IrBinOp, u8)> =
                HashMap::new();
            // Track which local slot each `LoadLocal` came from (invalidated on writes to that slot)
            let mut val_from_slot: HashMap<ValueId, SlotId> = HashMap::new();
            for (ii, inst) in bb.insts.iter().enumerate() {
                if fused_skip_insts.contains(&(bi, ii)) {
                    continue;
                }
                match inst {
                    IrInst::ConstInt { dst, val, .. } => {
                        quick_consts.insert(*dst, *val);
                    }
                    IrInst::LoadLocal { dst, slot, .. } => {
                        val_from_slot.insert(*dst, *slot);
                    }
                    IrInst::StoreLocal { slot, .. } => {
                        val_from_slot.retain(|_, s| *s != *slot);
                        blk_shifts.retain(|_, (_, _, s_opt, _, _)| *s_opt != Some(*slot));
                    }
                    IrInst::StorePtr { .. }
                    | IrInst::MemSet { .. }
                    | IrInst::MemCopy { .. }
                    | IrInst::MemFill { .. }
                    | IrInst::Call { .. }
                    | IrInst::CallIndirect { .. }
                    | IrInst::ExternCall { .. }
                    | IrInst::StateDispatch { .. }
                    | IrInst::StateTransition { .. }
                    | IrInst::PoolAlloc { .. }
                    | IrInst::PoolFree { .. }
                    | IrInst::QueuePush { .. }
                    | IrInst::QueuePop { .. }
                    | IrInst::BankEnter { .. }
                    | IrInst::BankExit { .. }
                    | IrInst::CriticalEnter
                    | IrInst::CriticalExit
                    | IrInst::InlineAsm { .. } => {
                        val_from_slot.clear();
                        blk_shifts.clear();
                    }
                    IrInst::BinOp {
                        dst,
                        op,
                        ty,
                        lhs,
                        rhs,
                        ..
                    } if program.type_size(ty) == 2 => {
                        if matches!(op, IrBinOp::Shl | IrBinOp::Shr)
                            && let Some(&k_raw) = quick_consts.get(rhs)
                            && count_val_uses(func, *dst) == 1
                        {
                            let k = k_raw.clamp(0, 16) as u8;
                            let supported = matches!(
                                (op, k, is_signed_ty(ty)),
                                (IrBinOp::Shl, 7 | 8, _) | (IrBinOp::Shr, 8..=15, false)
                            );
                            if supported {
                                let src_slot = val_from_slot.get(lhs).copied();
                                blk_shifts.insert(*dst, (ii, *lhs, src_slot, *op, k));
                            }
                        } else if *op == IrBinOp::BitXor {
                            let same_src = |sx: ValueId, s_slot: Option<SlotId>, other: ValueId| {
                                sx == other
                                    || (s_slot.is_some()
                                        && s_slot == val_from_slot.get(&other).copied())
                            };
                            let matched = if let Some(&(s_ii, sx, s_slot, sop, sk)) =
                                blk_shifts.get(rhs)
                                && same_src(sx, s_slot, *lhs)
                            {
                                Some((s_ii, *lhs, sop, sk))
                            } else if let Some(&(s_ii, sx, s_slot, sop, sk)) = blk_shifts.get(lhs)
                                && same_src(sx, s_slot, *rhs)
                            {
                                Some((s_ii, *rhs, sop, sk))
                            } else {
                                None
                            };
                            if let Some((s_ii, sx, sop, sk)) = matched {
                                fused_skip_insts.insert((bi, s_ii));
                                fused_xor_shift.insert(*dst, (sx, sop, sk));
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    // Pre-collect same-block fused `FixedInt(2, 6)` -> `Cast(2 -> 1, non-Bool)` (`add hl, hl; add hl, hl; ld a, h`),
    // and fused `BinOp(Shr, 2, const 8)` -> `Cast(2 -> 1, non-Bool)` high-byte extraction (`ld a, (src+1)`).
    let mut fused_q10_6_u8: HashMap<ValueId, ValueId> = HashMap::new();
    let mut fused_hi8_u8: HashMap<ValueId, ValueId> = HashMap::new();
    for (bi, bb) in func.blocks.iter().enumerate() {
        let mut blk_fx6: HashMap<ValueId, (usize, ValueId)> = HashMap::new();
        let mut blk_shr8: HashMap<ValueId, (usize, ValueId)> = HashMap::new();
        let mut blk_consts: HashMap<ValueId, i64> = HashMap::new();
        for (ii, inst) in bb.insts.iter().enumerate() {
            if fused_skip_insts.contains(&(bi, ii)) {
                continue;
            }
            match inst {
                IrInst::ConstInt { dst, val, .. } => {
                    blk_consts.insert(*dst, *val);
                }
                IrInst::FixedInt {
                    dst,
                    val,
                    base,
                    frac_bits: 6,
                } if base.byte_size() == 2 && count_val_uses(func, *dst) == 1 => {
                    blk_fx6.insert(*dst, (ii, *val));
                }
                IrInst::BinOp {
                    dst,
                    op: IrBinOp::Shr,
                    ty,
                    lhs,
                    rhs,
                    ..
                } if program.type_size(ty) == 2
                    && blk_consts.get(rhs) == Some(&8)
                    && count_val_uses(func, *dst) == 1 =>
                {
                    blk_shr8.insert(*dst, (ii, *lhs));
                }
                IrInst::Cast {
                    dst,
                    val,
                    from_ty,
                    to_ty,
                } if program.type_size(from_ty) == 2
                    && program.type_size(to_ty) == 1
                    && *to_ty != IrType::Bool =>
                {
                    // Require immediately adjacent instruction so `src_v`'s colored
                    // scratch slot cannot be overwritten by an intervening instruction.
                    if let Some(&(fx_ii, src_v)) = blk_fx6.get(val)
                        && ii == fx_ii + 1
                    {
                        fused_skip_insts.insert((bi, fx_ii));
                        fused_q10_6_u8.insert(*dst, src_v);
                    } else if let Some(&(sh_ii, src_v)) = blk_shr8.get(val)
                        && ii == sh_ii + 1
                    {
                        fused_skip_insts.insert((bi, sh_ii));
                        fused_hi8_u8.insert(*dst, src_v);
                    }
                }
                IrInst::StoreLocal { .. }
                | IrInst::StorePtr { .. }
                | IrInst::MemSet { .. }
                | IrInst::MemCopy { .. }
                | IrInst::MemFill { .. }
                | IrInst::Call { .. }
                | IrInst::CallIndirect { .. }
                | IrInst::ExternCall { .. }
                | IrInst::StateDispatch { .. }
                | IrInst::StateTransition { .. }
                | IrInst::PoolAlloc { .. }
                | IrInst::PoolFree { .. }
                | IrInst::QueuePush { .. }
                | IrInst::QueuePop { .. }
                | IrInst::BankEnter { .. }
                | IrInst::BankExit { .. }
                | IrInst::CriticalEnter
                | IrInst::CriticalExit
                | IrInst::InlineAsm { .. } => {
                    blk_fx6.clear();
                    blk_shr8.clear();
                }
                _ => {}
            }
        }
    }

    let val_offsets: &[u16] = layout
        .fn_val_offsets
        .get(&func.id)
        .map(Vec::as_slice)
        .unwrap_or(&[]);

    // Collect function-wide `u8` / `u16` range bounds on `u32` values before bit-width analysis.
    let mut u8_bound_vals: HashSet<ValueId> = HashSet::new();
    let mut u16_bound_vals: HashSet<ValueId> = HashSet::new();
    let mut i16_bound_vals: HashSet<ValueId> = HashSet::new();
    for bb in &func.blocks {
        for inst in &bb.insts {
            match inst {
                IrInst::ConstInt {
                    dst,
                    ty: IrType::Int(IntType::U32),
                    val,
                } => {
                    if (0..=255).contains(val) {
                        u8_bound_vals.insert(*dst);
                        u16_bound_vals.insert(*dst);
                    } else if (0..=65535).contains(val) {
                        u16_bound_vals.insert(*dst);
                    }
                }
                IrInst::Cast {
                    dst,
                    from_ty,
                    to_ty: IrType::Int(IntType::U32),
                    ..
                } if !is_signed_ty(from_ty) => match program.type_size(from_ty) {
                    1 => {
                        u8_bound_vals.insert(*dst);
                        u16_bound_vals.insert(*dst);
                    }
                    2 => {
                        u16_bound_vals.insert(*dst);
                    }
                    _ => {}
                },
                IrInst::ConstInt {
                    dst,
                    ty: IrType::Int(IntType::I32),
                    val,
                } if (-32768..=32767).contains(val) => {
                    i16_bound_vals.insert(*dst);
                }
                IrInst::Cast {
                    dst,
                    from_ty,
                    to_ty: IrType::Int(IntType::I32),
                    ..
                } => {
                    let sz = program.type_size(from_ty);
                    if sz == 1 || (sz == 2 && is_signed_ty(from_ty)) {
                        i16_bound_vals.insert(*dst);
                    }
                }
                _ => {}
            }
        }
    }

    let rpo_visit_order: Vec<usize> = if func.blocks.is_empty() {
        Vec::new()
    } else {
        let cfg = aun_ir::cfg::Cfg::build(func);
        let mut order: Vec<usize> = cfg.rpo_indices().to_vec();
        let mut seen_bi = vec![false; func.blocks.len()];
        for &bi in &order {
            if bi < seen_bi.len() {
                seen_bi[bi] = true;
            }
        }
        for (bi, &visited) in seen_bi.iter().enumerate() {
            if !visited {
                order.push(bi);
            }
        }
        order
    };

    let (fn_possible_bits, fn_slot_possible_bits, addr_taken_locals) =
        compute_fn_possible_bits(program, func, &rpo_visit_order, &fn_consts, &u8_bound_vals);

    // Pre-collect same-block `(u8 as u16) << k` / `((u8 as u16) & mask) << k`, `DE`-accumulated
    // `BitOr` chains, and fallback `u16 | ((u8 as u16) << k)` packs.
    let mut fused_u8_shl16: HashMap<ValueId, U8PackTerm> = HashMap::new();
    let mut fused_bitor_u8_term: HashMap<ValueId, (ValueId, U8PackTerm)> = HashMap::new();
    let mut bitpack_actions: HashMap<ValueId, BitPackAction> = HashMap::new();
    for (bi, bb) in func.blocks.iter().enumerate() {
        let limit_ii =
            countdown_branches[bi].map_or(bb.insts.len(), |(skip_from, _, _, _, _)| skip_from);
        collect_bb_bitpack_plans(
            program,
            func,
            fa,
            fa.ix_slot(),
            val_offsets,
            &fn_consts,
            fused_cmp_dsts,
            &countdown_branches,
            bi,
            bb,
            limit_ii,
            &mut fused_skip_insts,
            &mut fused_u8_shl16,
            &mut fused_bitor_u8_term,
            &mut bitpack_actions,
        );
    }

    // Pre-collect adjacent 16-bit and 32-bit unsigned `(Div, Rem)` / `(Rem, Div)` pairs for
    // `__aun_udivmod16` / `__aun_udivrem32` fusion (#151).
    let mut fused_divrem_partner: HashMap<ValueId, (IrBinOp, ValueId)> = HashMap::new();
    for (bi, bb) in func.blocks.iter().enumerate() {
        let mut ii = 0;
        while ii + 1 < bb.insts.len() {
            if !fused_skip_insts.contains(&(bi, ii))
                && !fused_skip_insts.contains(&(bi, ii + 1))
                && let (
                    IrInst::BinOp {
                        dst: d1,
                        op: op1 @ (IrBinOp::Div | IrBinOp::Rem),
                        mode: m1,
                        ty: ty1 @ (IrType::Int(IntType::U32) | IrType::Int(IntType::U16)),
                        lhs: l1,
                        rhs: r1,
                        ..
                    },
                    IrInst::BinOp {
                        dst: d2,
                        op: op2 @ (IrBinOp::Div | IrBinOp::Rem),
                        mode: m2,
                        ty: ty2,
                        lhs: l2,
                        rhs: r2,
                        ..
                    },
                ) = (&bb.insts[ii], &bb.insts[ii + 1])
                && op1 != op2
                && m1 == m2
                && ty1 == ty2
                && !is_signed_ty(ty1)
                && l1 == l2
                && r1 == r2
                && d1 != d2
                && count_val_uses(func, *d1) > 0
                && count_val_uses(func, *d2) > 0
            {
                fused_skip_insts.insert((bi, ii + 1));
                fused_divrem_partner.insert(*d1, (*op2, *d2));
                ii += 2;
                continue;
            }
            ii += 1;
        }
    }

    // Pre-collect same-block single-use widening Casts (`u16/u8 -> u32`, `i16/i8/u8 -> i32`)
    // consumed directly by a fused 16x16->32 (`__aun_mulu16_32` / `__aun_muls16_32`) or 16x8->32
    // multiply so we skip emitting the dead 32-bit zero/sign-extension before the multiply (#67-1).
    let mut fused_mul16_32_cast: HashMap<ValueId, (ValueId, u16)> = HashMap::new();
    for (bi, bb) in func.blocks.iter().enumerate() {
        for (mul_ii, inst) in bb.insts.iter().enumerate() {
            if fused_skip_insts.contains(&(bi, mul_ii)) {
                continue;
            }
            let IrInst::BinOp {
                op: IrBinOp::Mul,
                ty,
                lhs,
                rhs,
                ..
            } = inst
            else {
                continue;
            };
            if program.type_size(ty) != 4 {
                continue;
            }
            let signed = is_signed_ty(ty);
            let is_fused_mul = if !signed {
                (u16_bound_vals.contains(lhs) && u16_bound_vals.contains(rhs))
                    || (u16_bound_vals.contains(lhs) && u8_bound_vals.contains(rhs))
                    || (u16_bound_vals.contains(rhs) && u8_bound_vals.contains(lhs))
            } else {
                i16_bound_vals.contains(lhs) && i16_bound_vals.contains(rhs)
            };
            if !is_fused_mul {
                continue;
            }
            let mut operands = vec![*lhs];
            if rhs != lhs {
                operands.push(*rhs);
            }
            let expected_uses = if lhs == rhs { 2 } else { 1 };
            for op_val in operands {
                if count_val_uses(func, op_val) != expected_uses {
                    continue;
                }
                let Some(cast_ii) = bb.insts[..mul_ii].iter().position(|ci| {
                    matches!(
                        ci,
                        IrInst::Cast { dst, .. } if *dst == op_val
                    )
                }) else {
                    continue;
                };
                if fused_skip_insts.contains(&(bi, cast_ii)) {
                    continue;
                }
                let IrInst::Cast {
                    val: src, from_ty, ..
                } = &bb.insts[cast_ii]
                else {
                    continue;
                };
                let from_sz = program.type_size(from_ty);
                let ok_cast = if !signed {
                    !is_signed_ty(from_ty) && (from_sz == 1 || from_sz == 2)
                } else {
                    (from_sz == 2 && is_signed_ty(from_ty))
                        || (from_sz == 1 && is_signed_ty(from_ty))
                };
                if !ok_cast {
                    continue;
                }
                // Soundness guard: only pure/read-only instructions and no scratch-slot clobbers of `src`.
                let src_off = val_offsets.get(*src as usize).copied().unwrap_or(u16::MAX);
                let safe = bb.insts[cast_ii + 1..mul_ii].iter().all(|mid| {
                    let is_pure_or_read = matches!(
                        mid,
                        IrInst::ConstInt { .. }
                            | IrInst::ConstBool { .. }
                            | IrInst::AddrLocal { .. }
                            | IrInst::AddrGlobal { .. }
                            | IrInst::FieldAddr { .. }
                            | IrInst::IndexAddr { .. }
                            | IrInst::LoadLocal { .. }
                            | IrInst::LoadPtr { .. }
                            | IrInst::Cast { .. }
                            | IrInst::BinOp { .. }
                    );
                    if !is_pure_or_read {
                        return false;
                    }
                    if src_off != u16::MAX
                        && let Some(mdst) = mid.dst()
                        && let Some(&moff) = val_offsets.get(mdst as usize)
                        && moff != u16::MAX
                    {
                        let overlaps = moff < src_off.saturating_add(from_sz)
                            && src_off < moff.saturating_add(4);
                        if overlaps {
                            return false;
                        }
                    }
                    true
                });
                if safe {
                    fused_skip_insts.insert((bi, cast_ii));
                    fused_mul16_32_cast.insert(op_val, (*src, from_sz));
                }
            }
        }
    }

    // Pre-collect same-block 16-bit `(a | b | c | ...) == 0` / `!= 0` OR-chains so the
    // zero-check folds all leaf bytes directly into `A` (`ld a, (ix+0); or (ix+1); ...`)
    // instead of computing 16-bit bitwise ORs in `HL` (#67-3).
    let mut fused_bitor_zero_leaves: HashMap<ValueId, Vec<ValueId>> = HashMap::new();
    for (bi, bb) in func.blocks.iter().enumerate() {
        let mut bb_consts: HashMap<ValueId, i64> = HashMap::new();
        for inst in &bb.insts {
            if let IrInst::ConstInt { dst, val, .. } = inst {
                bb_consts.insert(*dst, *val);
            }
        }
        for (cmp_ii, inst) in bb.insts.iter().enumerate() {
            if fused_skip_insts.contains(&(bi, cmp_ii)) {
                continue;
            }
            let IrInst::BinOp {
                op, ty, lhs, rhs, ..
            } = inst
            else {
                continue;
            };
            if program.type_size(ty) != 2 {
                continue;
            }
            let signed = is_signed_ty(ty);
            let is_zero_eq_ne = matches!(op, IrBinOp::Eq | IrBinOp::Ne)
                || (!signed && matches!(op, IrBinOp::Le | IrBinOp::Gt));
            if !is_zero_eq_ne {
                continue;
            }
            let var_v = if bb_consts.get(rhs) == Some(&0) {
                *lhs
            } else if bb_consts.get(lhs) == Some(&0) && matches!(op, IrBinOp::Eq | IrBinOp::Ne) {
                *rhs
            } else {
                continue;
            };
            if count_val_uses(func, var_v) != 1 {
                continue;
            }
            // Recursively flatten single-use same-block 16-bit BitOr trees.
            let mut bitor_iis: Vec<usize> = Vec::new();
            let mut leaves: Vec<ValueId> = Vec::new();
            let mut stack: Vec<ValueId> = vec![var_v];
            let mut ok = true;
            while let Some(v) = stack.pop() {
                let bitor_pos = bb.insts[..cmp_ii].iter().position(|ci| {
                    matches!(
                        ci,
                        IrInst::BinOp {
                            dst,
                            op: IrBinOp::BitOr,
                            ty: bty,
                            ..
                        } if *dst == v && program.type_size(bty) == 2
                    )
                });
                if let Some(pos) = bitor_pos
                    && !fused_skip_insts.contains(&(bi, pos))
                    && count_val_uses(func, v) == 1
                {
                    if bitor_iis.contains(&pos) {
                        ok = false;
                        break;
                    }
                    bitor_iis.push(pos);
                    if let IrInst::BinOp {
                        lhs: bl, rhs: br, ..
                    } = &bb.insts[pos]
                    {
                        // Push rhs first so lhs is popped first (left-to-right order).
                        stack.push(*br);
                        stack.push(*bl);
                    }
                } else {
                    leaves.push(v);
                }
            }
            if !ok || bitor_iis.is_empty() || leaves.len() < 2 {
                continue;
            }
            let min_ii = *bitor_iis.iter().min().unwrap();
            let bitor_set: HashSet<usize> = bitor_iis.iter().copied().collect();
            let leaf_offs: Vec<u16> = leaves
                .iter()
                .filter_map(|&lv| {
                    val_offsets
                        .get(lv as usize)
                        .copied()
                        .filter(|&o| o != u16::MAX)
                })
                .collect();
            let safe = (min_ii + 1..cmp_ii).all(|mid_ii| {
                if bitor_set.contains(&mid_ii) || fused_skip_insts.contains(&(bi, mid_ii)) {
                    return true;
                }
                let mid = &bb.insts[mid_ii];
                let is_pure_or_read = matches!(
                    mid,
                    IrInst::ConstInt { .. }
                        | IrInst::ConstBool { .. }
                        | IrInst::AddrLocal { .. }
                        | IrInst::AddrGlobal { .. }
                        | IrInst::FieldAddr { .. }
                        | IrInst::IndexAddr { .. }
                        | IrInst::LoadLocal { .. }
                        | IrInst::LoadPtr { .. }
                        | IrInst::Cast { .. }
                        | IrInst::BinOp { .. }
                );
                if !is_pure_or_read {
                    return false;
                }
                if let Some(mdst) = mid.dst()
                    && let Some(&moff) = val_offsets.get(mdst as usize)
                    && moff != u16::MAX
                {
                    for &loff in &leaf_offs {
                        if moff < loff.saturating_add(2) && loff < moff.saturating_add(4) {
                            return false;
                        }
                    }
                }
                true
            });
            if safe {
                for pos in bitor_iis {
                    fused_skip_insts.insert((bi, pos));
                }
                fused_bitor_zero_leaves.insert(var_v, leaves);
            }
        }
    }

    // Pre-collect single-predecessor blocks where a signed 16-bit `(ix + d)` field is known >= 0.
    let mut nonneg_ix_blocks: HashMap<BlockId, i8> = HashMap::new();
    if ix_param_slot == Some(0) && !func.blocks.is_empty() {
        let mut pred_counts: HashMap<BlockId, usize> = HashMap::new();
        // Implicit function-entry predecessor edge into block 0
        *pred_counts.entry(func.blocks[0].id).or_insert(0) += 1;
        for bb in &func.blocks {
            match bb.term {
                Terminator::Goto(t) => *pred_counts.entry(t).or_insert(0) += 1,
                Terminator::Branch {
                    then_bb, else_bb, ..
                } => {
                    *pred_counts.entry(then_bb).or_insert(0) += 1;
                    *pred_counts.entry(else_bb).or_insert(0) += 1;
                }
                _ => {}
            }
        }
        let mut quick_consts: HashMap<ValueId, i64> = HashMap::new();
        let mut quick_p0_addrs: HashMap<ValueId, ()> = HashMap::new();
        let mut quick_ix: HashMap<ValueId, i8> = HashMap::new();
        for &bi in &rpo_visit_order {
            let bb = &func.blocks[bi];
            // Reset per-block loaded `(ix + d)` tracking so cross-block mutations cannot leak
            let mut quick_loaded_ix: HashMap<ValueId, i8> = HashMap::new();
            for inst in &bb.insts {
                match inst {
                    IrInst::ConstInt { dst, val, .. } => {
                        quick_consts.insert(*dst, *val);
                    }
                    IrInst::AddrLocal { dst, slot: 0 } => {
                        quick_p0_addrs.insert(*dst, ());
                    }
                    IrInst::LoadLocal { dst, slot: 0, .. } => {
                        quick_ix.insert(*dst, 0);
                    }
                    IrInst::LoadPtr { dst, addr, .. } if quick_p0_addrs.contains_key(addr) => {
                        quick_ix.insert(*dst, 0);
                    }
                    IrInst::FieldAddr {
                        dst,
                        base,
                        byte_offset,
                    } if quick_ix.contains_key(base) => {
                        if let Some(d) = (quick_ix[base] as i32)
                            .checked_add(*byte_offset as i32)
                            .filter(|&x| (-128..=125).contains(&x))
                        {
                            quick_ix.insert(*dst, d as i8);
                        }
                    }
                    IrInst::LoadPtr { dst, addr, ty, .. }
                        if program.type_size(ty) == 2 && quick_ix.contains_key(addr) =>
                    {
                        quick_loaded_ix.insert(*dst, quick_ix[addr]);
                    }
                    IrInst::StorePtr { .. }
                    | IrInst::MemSet { .. }
                    | IrInst::MemCopy { .. }
                    | IrInst::MemFill { .. }
                    | IrInst::Call { .. }
                    | IrInst::CallIndirect { .. }
                    | IrInst::ExternCall { .. }
                    | IrInst::StateDispatch { .. }
                    | IrInst::StateTransition { .. }
                    | IrInst::PoolAlloc { .. }
                    | IrInst::PoolFree { .. }
                    | IrInst::QueuePush { .. }
                    | IrInst::QueuePop { .. }
                    | IrInst::BankEnter { .. }
                    | IrInst::BankExit { .. }
                    | IrInst::CriticalEnter
                    | IrInst::CriticalExit
                    | IrInst::InlineAsm { .. } => {
                        quick_loaded_ix.clear();
                    }
                    _ => {}
                }
            }
            if let Terminator::Branch {
                cond,
                then_bb,
                else_bb,
            } = bb.term
                && let Some(IrInst::BinOp {
                    dst,
                    op,
                    ty,
                    lhs,
                    rhs,
                    ..
                }) = bb.insts.last()
                && *dst == cond
                && program.type_size(ty) == 2
                && is_signed_ty(ty)
                && quick_consts.get(rhs) == Some(&0)
                && let Some(&disp) = quick_loaded_ix.get(lhs)
            {
                let nn_bb = match op {
                    IrBinOp::Lt => Some(else_bb),
                    IrBinOp::Ge => Some(then_bb),
                    _ => None,
                };
                if let Some(target_bb) = nn_bb
                    && pred_counts.get(&target_bb).copied() == Some(1)
                    && fa
                        .ix_inner_region
                        .as_ref()
                        .filter(|r| !r.use_iy)
                        .is_none_or(|r| {
                            r.inner_bbs.contains(&bb.id) == r.inner_bbs.contains(&target_bb)
                        })
                {
                    nonneg_ix_blocks.insert(target_bb, disp);
                }
            }
        }
    }

    let escaped_mask = func.escaped_locals();
    let escaped_slot_ranges: Vec<(u16, u16)> = func
        .locals
        .iter()
        .enumerate()
        .filter_map(|(i, l)| {
            if escaped_mask.get(i).copied().unwrap_or(false)
                && fa.reg_alloc.slot_reg(l.id).is_none()
            {
                Some((
                    layout.slot_addrs[&(func.id, l.id)],
                    program.type_size(&l.ty).max(1),
                ))
            } else {
                None
            }
        })
        .collect();

    let mut ctx = EmitCtx {
        program,
        analysis,
        func,
        fa,
        layout,
        scratch_base,
        val_offsets,
        opts: env.opts.clone(),
        shared_muls: env.shared_muls,
        fused_skip_insts: &fused_skip_insts,
        fused_ix_step: &fused_ix_step,
        fused_reg_step: &fused_reg_step,
        fused_index_u8_cast: &fused_index_u8_cast,
        fused_xor_shift: &fused_xor_shift,
        fused_q10_6_u8: &fused_q10_6_u8,
        fused_hi8_u8: &fused_hi8_u8,
        fused_u8_shl16: &fused_u8_shl16,
        fused_bitor_u8_term: &fused_bitor_u8_term,
        bitpack_actions: &bitpack_actions,
        fused_divrem_partner: &fused_divrem_partner,
        fused_mul16_32_cast: &fused_mul16_32_cast,
        fused_bitor_zero_leaves: &fused_bitor_zero_leaves,
        u8_bound_vals: &u8_bound_vals,
        u16_bound_vals: &u16_bound_vals,
        i16_bound_vals: &i16_bound_vals,
        fn_possible_bits: &fn_possible_bits,
        fn_slot_possible_bits: &fn_slot_possible_bits,
        body_save_ix,
        addr_taken_locals: &addr_taken_locals,
        escaped_slot_ranges: &escaped_slot_ranges,
        block_nonneg_ix: None,
        nonneg_vals: BTreeSet::new(),
        const_vals: HashMap::new(),
        possible_bits: HashMap::new(),
        local_possible_bits: HashMap::new(),
        de_d_init: false,
        de_e_init: false,
        const_addrs: HashMap::new(),
        const_addr_srcs: HashMap::new(),
        const_addr_loads: HashMap::new(),
        entry_a_val: None,
        rom_addrs: HashMap::new(),
        val_aliases: HashMap::new(),
        val_from_local: HashMap::new(),
        const_slices: HashMap::new(),
        ix_addrs: HashMap::new(),
        inner_ix_addrs: HashMap::new(),
        outer_ix_addrs: HashMap::new(),
        ix_param_addr_vals: HashMap::new(),
        outer_ix_param_addr_vals: HashMap::new(),
        in_inner_ix_region: false,
        outer_ix_spill_addr: layout.fn_outer_ix_spill_addrs.get(&func.id).copied(),
        ix_val_loads: HashMap::new(),
        iy_addrs: HashMap::new(),
        iy_bb_ptr_target: None,
        aligned256_addrs: HashMap::new(),
        val_in_reg: HashMap::new(),
        shift_cse: HashMap::new(),
        index_cse: HashMap::new(),
        hl_ptr: None,
        hl_val: None,
        label_counter: 0,
        plan: env.plan,
        resolved_overlay_syms: env.resolved_overlay_syms,
        pass1_placeholders: env.pass1_placeholders,
        cur_bb_is_tail_return_none: false,
        cur_bb_in_loop: false,
        cur_bb_inst_len: 0,
        use_cmp_s16_helper: env.use_cmp_s16_helper
            && ((program.fn_opt_goal(func.id) == aun_ir::OptGoal::Size
                && func.cycle_budget.is_none())
                || !fa.is_loop_hot),
        use_memzero_helper: env.use_memzero_helper
            && program.fn_opt_goal(func.id) == aun_ir::OptGoal::Size
            && func.cycle_budget.is_none(),
        tail_jumped_trampoline: false,
        tail_cold_stubs: LirEmission::new(),
        runtime_needs,
        asm,
    };

    let bcl_by_hdr: HashMap<BlockId, &crate::analysis::ByteCopyLoop> =
        fa.byte_copy_loops.iter().map(|b| (b.hdr_bb, b)).collect();
    let bcl_skip_steps: HashSet<BlockId> = fa
        .byte_copy_loops
        .iter()
        .filter(|b| b.step_bb != b.hdr_bb)
        .map(|b| b.step_bb)
        .collect();
    let mut bcl_spill_tramps: Vec<(String, SlotId, BlockId)> = Vec::new();

    let scan_loops = detect_scan_loops(
        program,
        func,
        fa,
        &layout.slot_addrs,
        &countdown_branches,
        &fn_consts,
    );
    let mut scan_by_preheader: HashMap<usize, usize> = HashMap::new();
    let mut scan_by_header: HashMap<usize, usize> = HashMap::new();
    let mut scan_by_latch: HashMap<usize, usize> = HashMap::new();
    let mut scan_by_cold_end: HashMap<usize, usize> = HashMap::new();
    let mut scan_block_to_loop: HashMap<BlockId, usize> = HashMap::new();
    let mut scan_reenter_referenced: HashSet<usize> = HashSet::new();
    for (si, sl) in scan_loops.iter().enumerate() {
        scan_by_preheader.insert(sl.preheader_bi, si);
        scan_by_header.insert(sl.header_bi, si);
        scan_by_latch.insert(sl.latch_bi, si);
        for &cid in &sl.cold_region {
            scan_block_to_loop.insert(cid, si);
        }
    }

    let mut bb_order = compute_bb_order(func, &scan_loops);
    bb_order.retain(|&idx| !bcl_skip_steps.contains(&func.blocks[idx].id));
    // Find the last block in `bb_order` belonging to each scan loop's `cold_region` so `__scan_reenter`
    // is emitted right after it (allowing fall-through when it ends in `Goto(latch_id)`).
    for (si, sl) in scan_loops.iter().enumerate() {
        if sl.reenters_latch
            && let Some(last_pos) = bb_order
                .iter()
                .rposition(|&bi| sl.cold_region.contains(&func.blocks[bi].id))
        {
            scan_by_cold_end.insert(bb_order[last_pos], si);
        }
    }
    let loop_bbs: HashSet<BlockId> = aun_ir::cfg::Cfg::build(func)
        .natural_loops()
        .into_iter()
        .flat_map(|lp| lp.body.iter().copied())
        .collect();
    let inner_reg = fa.ix_inner_region.as_ref().filter(|r| !r.use_iy);
    let inner_bbs_ref = inner_reg.map(|r| &r.inner_bbs);
    let pure_exits_ref = inner_reg.map(|r| &r.pure_exit_bbs);
    let resolve_edge_target = |src_bi: usize, src_id: BlockId, target: BlockId| -> (String, bool) {
        if let Some(reg) = inner_reg {
            if reg.inner_bbs.contains(&src_id) && reg.mixed_exit_bbs.contains(&target) {
                return (format!("{fname}_ixpop_{target}"), true);
            }
            if reg.pre_bb_idx == src_bi {
                if matches!(reg.kind, crate::analysis::IxInnerKind::LocalSlot { .. })
                    && reg.pre_branch_skip_bb == Some(target)
                {
                    return (format!("{fname}_ixpop_{target}"), true);
                }
                if matches!(reg.kind, crate::analysis::IxInnerKind::StaticElem(_))
                    && reg.pre_branch_skip_bb.is_some()
                    && target == reg.header_id
                {
                    return (format!("{fname}_ixpush_{target}"), true);
                }
            }
        }
        (format!("{fname}_bb{target}"), false)
    };
    let mut bb_preds: HashMap<BlockId, Vec<BlockId>> = HashMap::new();
    for &bi in &bb_order {
        let src_id = func.blocks[bi].id;
        match func.blocks[bi].term {
            Terminator::Goto(t) => {
                let entry = bb_preds.entry(t).or_default();
                if !entry.contains(&src_id) {
                    entry.push(src_id);
                }
            }
            Terminator::Branch {
                then_bb, else_bb, ..
            } => {
                for t in [then_bb, else_bb] {
                    let entry = bb_preds.entry(t).or_default();
                    if !entry.contains(&src_id) {
                        entry.push(src_id);
                    }
                }
            }
            Terminator::Return(_) | Terminator::Unreachable => {}
        }
    }
    let mut bb_exit_hl_ptr: HashMap<BlockId, Option<(super::HlBase, i32)>> = HashMap::new();

    for (order_pos, &bb_idx) in bb_order.iter().enumerate() {
        let bb = &func.blocks[bb_idx];
        ctx.cur_bb_in_loop = loop_bbs.contains(&bb.id);
        ctx.asm
            .emit_item(crate::lir::LirItem::Label(format!("{}_bb{}", fname, bb.id)))
            .unwrap();
        if pure_exits_ref.is_some_and(|exits| exits.contains(&bb.id)) {
            emit_inst!(ctx.asm, Pop, b::r16(Reg16::IX)).unwrap();
        }
        let next_bb_id = bb_order.get(order_pos + 1).map(|&idx| func.blocks[idx].id);

        if let Some(&bcl) = bcl_by_hdr.get(&bb.id) {
            emit_inst!(ctx.asm, Ld, b::r8(Reg8::A), b::mem(b::r16(Reg16::HL))).unwrap();
            if let Some((sval, exit_on_eq)) = bcl.sentinel {
                if sval == 0 {
                    emit_inst!(ctx.asm, Or, b::r8(Reg8::A)).unwrap();
                } else {
                    emit_inst!(ctx.asm, Cp, b::arg(&sval)).unwrap();
                }
                let exit_s = bcl.exit_sentinel_bb.unwrap();
                let cc = if exit_on_eq { "z" } else { "nz" };
                if bcl.dst_live_out {
                    let spill_lbl = ctx.fresh_label("bcl_exit");
                    emit_inst!(ctx.asm, Jp, b::arg(&cc), b::arg(&spill_lbl)).unwrap();
                    bcl_spill_tramps.push((spill_lbl, bcl.dst_slot, exit_s));
                } else {
                    emit_inst!(
                        ctx.asm,
                        Jp,
                        b::arg(&cc),
                        b::symbol(format!("{}_bb{}", fname, exit_s))
                    )
                    .unwrap();
                }
            }
            emit_inst!(ctx.asm, Ld, b::mem(b::r16(Reg16::DE)), b::r8(Reg8::A)).unwrap();
            emit_inst!(ctx.asm, Inc, b::r16(Reg16::HL)).unwrap();
            let inc_e = bcl.inc_e_fixed || (bcl.inc_e_ram_global && !ctx.opts.relocatable_ram);
            if inc_e {
                emit_inst!(ctx.asm, Inc, b::r8(Reg8::E)).unwrap();
            } else {
                emit_inst!(ctx.asm, Inc, b::r16(Reg16::DE)).unwrap();
            }
            if bcl.is_u8_cnt {
                emit_inst!(
                    ctx.asm,
                    Djnz,
                    b::symbol(format!("{}_bb{}", fname, bcl.hdr_bb))
                )
                .unwrap();
            } else {
                emit_inst!(ctx.asm, Dec, b::r16(Reg16::BC)).unwrap();
                emit_inst!(ctx.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::B)).unwrap();
                emit_inst!(ctx.asm, Or, b::r8(Reg8::C)).unwrap();
                emit_inst!(
                    ctx.asm,
                    Jp,
                    b::symbol("nz".to_string()),
                    b::symbol(format!("{}_bb{}", fname, bcl.hdr_bb))
                )
                .unwrap();
            }
            if bcl.dst_live_out {
                let dst_mem =
                    fmt_uchiguri_mem(layout.ram_base, layout.slot_addrs[&(func.id, bcl.dst_slot)]);
                emit_inst!(ctx.asm, Ld, b::arg(&dst_mem), b::r16(Reg16::DE)).unwrap();
            }
            if next_bb_id != Some(bcl.exit_bound_bb) {
                emit_inst!(
                    ctx.asm,
                    Jp,
                    b::symbol(format!("{}_bb{}", fname, bcl.exit_bound_bb))
                )
                .unwrap();
            }
            bb_exit_hl_ptr.insert(bb.id, None);
            continue;
        }

        if let Some(&si) = scan_by_header.get(&bb_idx) {
            let sl = &scan_loops[si];
            ctx.reset_bb(None, bb.id);
            emit_inst!(ctx.asm, Ld, b::r8(Reg8::A), b::mem(b::r16(Reg16::HL))).unwrap();
            match sl.cmp_imm {
                None | Some(0) => {
                    emit_inst!(ctx.asm, Or, b::r8(Reg8::A)).unwrap();
                }
                Some(k) => {
                    emit_inst!(ctx.asm, Cp, b::arg(&k)).unwrap();
                }
            }
            let cold_entry = if sl.needs_cold_save {
                format!("__scan_cold_save_{fname}_{}", sl.header_id)
            } else {
                format!("{fname}_bb{}", sl.cold_id)
            };
            emit_inst!(ctx.asm, Jp, b::arg(&sl.jp_cc_to_cold), b::arg(&cold_entry)).unwrap();
            if next_bb_id != Some(sl.latch_id) {
                emit_inst!(
                    ctx.asm,
                    Jp,
                    b::symbol(format!("{}_bb{}", fname, sl.latch_id))
                )
                .unwrap();
            }
            bb_exit_hl_ptr.insert(bb.id, None);
            continue;
        }

        if let Some(&si) = scan_by_latch.get(&bb_idx) {
            let sl = &scan_loops[si];
            ctx.reset_bb(None, bb.id);
            emit_inst!(ctx.asm, Add, b::r16(Reg16::HL), b::r16(Reg16::DE)).unwrap();
            match sl.countdown_reg {
                RegLoc::B => {
                    emit_inst!(
                        ctx.asm,
                        Djnz,
                        b::symbol(format!("{}_bb{}", fname, sl.header_id))
                    )
                    .unwrap();
                }
                RegLoc::C => {
                    emit_inst!(ctx.asm, Dec, b::r8(Reg8::C)).unwrap();
                    emit_inst!(
                        ctx.asm,
                        Jp,
                        b::symbol("nz".to_string()),
                        b::symbol(format!("{}_bb{}", fname, sl.header_id))
                    )
                    .unwrap();
                }
                RegLoc::BC | RegLoc::DE | RegLoc::D | RegLoc::E => unreachable!(),
            }
            if next_bb_id != Some(sl.exit_id) {
                emit_inst!(
                    ctx.asm,
                    Jp,
                    b::symbol(format!("{}_bb{}", fname, sl.exit_id))
                )
                .unwrap();
            }
            if sl.needs_cold_save {
                ctx.asm
                    .emit_item(crate::lir::LirItem::Label(format!(
                        "__scan_cold_save_{}_{}",
                        fname, sl.header_id
                    )))
                    .unwrap();
                emit_scan_hl_sub_field_off(ctx.asm, sl.field_off);
                if sl.ptr_is_ix {
                    emit_inst!(ctx.asm, Push, b::r16(Reg16::HL)).unwrap();
                    emit_inst!(ctx.asm, Pop, b::r16(Reg16::IX)).unwrap();
                } else {
                    let mem = fmt_uchiguri_mem(layout.ram_base, sl.ptr_addr);
                    emit_inst!(ctx.asm, Ld, b::arg(&mem), b::r16(Reg16::HL)).unwrap();
                }
                if next_bb_id != Some(sl.cold_id) {
                    emit_inst!(
                        ctx.asm,
                        Jp,
                        b::symbol(format!("{}_bb{}", fname, sl.cold_id))
                    )
                    .unwrap();
                }
            }
            bb_exit_hl_ptr.insert(bb.id, None);
            continue;
        }

        // Detect countdown loop latch (`slot = slot - 1; slot != 0 -> branch then_bb / else_bb`)
        // where `slot` is allocated to `B`, `C`, or `BC` so we can lower directly to `djnz` / `dec r; jp nz` / `dec bc; ld a, b; or c; jp nz`.
        let countdown_branch = countdown_branches[bb_idx];

        // Detect fused Compare + Branch at the end of the basic block!
        let fused_cmp_branch = if countdown_branch.is_some() {
            None
        } else if let Terminator::Branch {
            cond,
            then_bb,
            else_bb,
        } = bb.term
            && !resolve_edge_target(bb_idx, bb.id, then_bb).1
            && !resolve_edge_target(bb_idx, bb.id, else_bb).1
            && let Some(IrInst::BinOp {
                dst,
                op,
                ty,
                lhs,
                rhs,
                ..
            }) = bb.insts.last()
            && *dst == cond
            && fused_cmp_dsts.contains(dst)
        {
            Some((*op, ty.clone(), *lhs, *rhs, then_bb, else_bb))
        } else {
            None
        };

        let inst_count = if let Some((skip_from, _, _, _, _)) = countdown_branch {
            skip_from
        } else if fused_cmp_branch.is_some() {
            bb.insts.len() - 1
        } else {
            bb.insts.len()
        };

        ctx.reset_bb(nonneg_ix_blocks.get(&bb.id).copied(), bb.id);
        if bb_idx != 0
            && let Some(preds) = bb_preds.get(&bb.id)
            && !preds.is_empty()
            && preds.iter().all(|p| bb_exit_hl_ptr.contains_key(p))
        {
            let first = bb_exit_hl_ptr[&preds[0]];
            if first.is_some() && preds[1..].iter().all(|p| bb_exit_hl_ptr[p] == first) {
                ctx.hl_ptr = first;
            }
        }
        ctx.iy_bb_ptr_target = fa.iy_bb_ptrs.get(&bb_idx).copied();
        let in_inner_ix_region = inner_bbs_ref.is_some_and(|inner| inner.contains(&bb.id));
        ctx.cur_bb_is_tail_return_none = matches!(bb.term, Terminator::Return(None))
            && func.interrupt_source.is_none()
            && !in_inner_ix_region
            && inst_count == bb.insts.len();
        ctx.cur_bb_inst_len = inst_count;

        let scan_skip_ii = scan_by_preheader
            .get(&bb_idx)
            .and_then(|&si| scan_loops[si].preheader_ix_init.map(|(ii, _)| ii));
        for (inst_idx, inst) in bb.insts[..inst_count].iter().enumerate() {
            if ctx.fused_skip_insts.contains(&(bb_idx, inst_idx))
                || scan_skip_ii == Some(inst_idx)
            {
                continue;
            }
            ctx.emit_inst(bb_idx, inst_idx, inst)?;
        }

        if let Some(&si) = scan_by_preheader.get(&bb_idx) {
            let sl = &scan_loops[si];
            if let Some((_, init_val)) = sl.preheader_ix_init {
                ctx.emit_load_hl_from(init_val);
                emit_scan_field_off_and_de(ctx.asm, sl);
            } else {
                emit_scan_load_hl_and_de(ctx.asm, layout.ram_base, sl);
            }
            if next_bb_id != Some(sl.header_id) {
                emit_inst!(
                    ctx.asm,
                    Jp,
                    b::symbol(format!("{}_bb{}", fname, sl.header_id))
                )
                .unwrap();
            }
            bb_exit_hl_ptr.insert(bb.id, None);
            continue;
        }

        if let Some((_, _, reg, then_bb, else_bb)) = countdown_branch {
            let (then_lbl, then_redir) = resolve_edge_target(bb_idx, bb.id, then_bb);
            let (else_lbl, else_redir) = resolve_edge_target(bb_idx, bb.id, else_bb);
            match reg {
                RegLoc::B
                    if !then_redir
                        && can_use_direct_djnz(program, func, &bb_order, order_pos, then_bb) =>
                {
                    emit_inst!(ctx.asm, Djnz, b::arg(&then_lbl)).unwrap();
                }
                RegLoc::B | RegLoc::C | RegLoc::D | RegLoc::E => {
                    let r_ch = reg.reg8_name();
                    emit_inst!(ctx.asm, Dec, b::arg(&r_ch)).unwrap();
                    emit_inst!(ctx.asm, Jp, b::symbol("nz".to_string()), b::arg(&then_lbl))
                        .unwrap();
                }
                RegLoc::BC => {
                    emit_inst!(ctx.asm, Dec, b::r16(Reg16::BC)).unwrap();
                    emit_inst!(ctx.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::B)).unwrap();
                    emit_inst!(ctx.asm, Or, b::r8(Reg8::C)).unwrap();
                    emit_inst!(ctx.asm, Jp, b::symbol("nz".to_string()), b::arg(&then_lbl))
                        .unwrap();
                }
                RegLoc::DE => {
                    emit_inst!(ctx.asm, Dec, b::r16(Reg16::DE)).unwrap();
                    emit_inst!(ctx.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::D)).unwrap();
                    emit_inst!(ctx.asm, Or, b::r8(Reg8::E)).unwrap();
                    emit_inst!(ctx.asm, Jp, b::symbol("nz".to_string()), b::arg(&then_lbl))
                        .unwrap();
                }
            }
            if else_redir || next_bb_id != Some(else_bb) {
                emit_inst!(ctx.asm, Jp, b::arg(&else_lbl)).unwrap();
            }
            if reg == RegLoc::BC && matches!(ctx.hl_ptr, Some((super::HlBase::BcReg, _))) {
                ctx.hl_ptr = None;
            }
            bb_exit_hl_ptr.insert(
                bb.id,
                if then_redir || else_redir {
                    None
                } else {
                    ctx.hl_ptr
                },
            );
            continue;
        }

        if let Some((op, ty, lhs, rhs, then_bb, else_bb)) = fused_cmp_branch {
            ctx.emit_fused_cmp_branch(&fname, op, &ty, lhs, rhs, (then_bb, else_bb, next_bb_id));
            bb_exit_hl_ptr.insert(bb.id, ctx.hl_ptr);
            continue;
        }
        let mut term_exit_hl = None;
        match &bb.term {
            Terminator::Return(Some(v)) => {
                let ret_sz = program.type_size(&func.ret_ty);
                match ret_sz {
                    1 => ctx.emit_load_a_from(*v),
                    2 => ctx.emit_load_hl_from(*v),
                    4 => ctx.emit_load_hlde_from(*v),
                    _ => {
                        debug_assert!(false, "unexpected non-unit return size {ret_sz}");
                    }
                }
                if save_iy {
                    emit_inst!(ctx.asm, Pop, b::r16(Reg16::IY)).unwrap();
                }
                if in_inner_ix_region {
                    emit_inst!(ctx.asm, Pop, b::r16(Reg16::IX)).unwrap();
                }
                if body_save_ix {
                    emit_inst!(ctx.asm, Pop, b::r16(Reg16::IX)).unwrap();
                }
                ctx.asm
                    .emit_annotated(
                        b::build(b::Opcode::Ret, vec![]),
                        None,
                        ret_live_annot(ret_sz, fn_clobber_mask),
                    )
                    .unwrap();
            }
            Terminator::Return(None) => {
                if let Some(src_name) = &func.interrupt_source {
                    // Emit interrupt controller rearm port writes, restore regs, EI + RETI
                    if let Some(target) = &program.target {
                        for ic in &target.interrupt_controllers {
                            if let Some(src) = ic.sources.iter().find(|s| &s.name == src_name) {
                                for op in &src.rearm {
                                    emit_port_write_op(op, ctx.asm);
                                }
                            }
                        }
                    }
                    emit_inst!(ctx.asm, Pop, b::r16(Reg16::IY)).unwrap();
                    emit_inst!(ctx.asm, Pop, b::r16(Reg16::IX)).unwrap();
                    emit_inst!(ctx.asm, Pop, b::r16(Reg16::HL)).unwrap();
                    emit_inst!(ctx.asm, Pop, b::r16(Reg16::DE)).unwrap();
                    emit_inst!(ctx.asm, Pop, b::r16(Reg16::BC)).unwrap();
                    emit_inst!(ctx.asm, Pop, b::r16(Reg16::AF)).unwrap();
                    emit_inst!(ctx.asm, Ei).unwrap();
                    emit_inst!(ctx.asm, Reti).unwrap();
                } else if !ctx.tail_jumped_trampoline {
                    if save_iy {
                        emit_inst!(ctx.asm, Pop, b::r16(Reg16::IY)).unwrap();
                    }
                    if in_inner_ix_region {
                        emit_inst!(ctx.asm, Pop, b::r16(Reg16::IX)).unwrap();
                    }
                    if body_save_ix {
                        emit_inst!(ctx.asm, Pop, b::r16(Reg16::IX)).unwrap();
                    }
                    ctx.asm
                        .emit_annotated(
                            b::build(b::Opcode::Ret, vec![]),
                            None,
                            ret_live_annot(0, fn_clobber_mask),
                        )
                        .unwrap();
                }
            }
            Terminator::Goto(target) => {
                if let Some(&bcl) = bcl_by_hdr.get(target) {
                    let src_mem = fmt_uchiguri_mem(
                        layout.ram_base,
                        layout.slot_addrs[&(func.id, bcl.src_slot)],
                    );
                    let dst_mem = fmt_uchiguri_mem(
                        layout.ram_base,
                        layout.slot_addrs[&(func.id, bcl.dst_slot)],
                    );
                    let cnt_mem = fmt_uchiguri_mem(
                        layout.ram_base,
                        layout.slot_addrs[&(func.id, bcl.cnt_slot)],
                    );
                    emit_inst!(ctx.asm, Ld, b::r16(Reg16::HL), b::arg(&src_mem)).unwrap();
                    emit_inst!(ctx.asm, Ld, b::r16(Reg16::DE), b::arg(&dst_mem)).unwrap();
                    if bcl.is_u8_cnt {
                        emit_inst!(ctx.asm, Ld, b::r8(Reg8::A), b::arg(&cnt_mem)).unwrap();
                        emit_inst!(ctx.asm, Ld, b::r8(Reg8::B), b::r8(Reg8::A)).unwrap();
                    } else {
                        emit_inst!(ctx.asm, Ld, b::r16(Reg16::BC), b::arg(&cnt_mem)).unwrap();
                    }
                }
                if let Some(&si) = scan_block_to_loop.get(&bb.id)
                    && *target == scan_loops[si].latch_id
                {
                    let is_cold_end = scan_by_cold_end.get(&bb_idx) == Some(&si);
                    if !is_cold_end {
                        scan_reenter_referenced.insert(si);
                        emit_inst!(
                            ctx.asm,
                            Jp,
                            b::symbol(format!(
                                "__scan_reenter_{}_{}",
                                fname, scan_loops[si].header_id
                            ))
                        )
                        .unwrap();
                    }
                } else {
                    if let Some(reg) = inner_reg
                        && matches!(reg.kind, crate::analysis::IxInnerKind::StaticElem(_))
                        && reg.pre_bb_idx == bb_idx
                        && reg.pre_branch_skip_bb.is_none()
                        && *target == reg.header_id
                    {
                        emit_inst!(ctx.asm, Push, b::r16(Reg16::IX)).unwrap();
                        if reg.spill_outer_ix
                            && let Some(sa) = ctx.outer_ix_spill_addr
                        {
                            let sa_mem = fmt_uchiguri_mem(layout.ram_base, sa);
                            emit_inst!(ctx.asm, Ld, b::arg(&sa_mem), b::r16(Reg16::IX)).unwrap();
                        }
                    }
                    let (t_lbl, redir) = resolve_edge_target(bb_idx, bb.id, *target);
                    if redir || next_bb_id != Some(*target) {
                        emit_inst!(ctx.asm, Jp, b::arg(&t_lbl)).unwrap();
                    }
                    if !bcl_by_hdr.contains_key(target) && !redir {
                        term_exit_hl = ctx.hl_ptr;
                    }
                }
            }
            Terminator::Branch {
                cond,
                then_bb,
                else_bb,
            } => {
                ctx.emit_load_a_from(*cond);
                emit_inst!(ctx.asm, Or, b::r8(Reg8::A)).unwrap();
                let (then_lbl, then_redir) = resolve_edge_target(bb_idx, bb.id, *then_bb);
                let (else_lbl, else_redir) = resolve_edge_target(bb_idx, bb.id, *else_bb);
                if !then_redir && next_bb_id == Some(*then_bb) {
                    emit_inst!(ctx.asm, Jp, b::symbol("z".to_string()), b::arg(&else_lbl)).unwrap();
                } else {
                    emit_inst!(ctx.asm, Jp, b::symbol("nz".to_string()), b::arg(&then_lbl))
                        .unwrap();
                    if else_redir || next_bb_id != Some(*else_bb) {
                        emit_inst!(ctx.asm, Jp, b::arg(&else_lbl)).unwrap();
                    }
                }
                if !then_redir && !else_redir {
                    term_exit_hl = ctx.hl_ptr;
                }
            }
            Terminator::Unreachable => {
                emit_inst!(ctx.asm, Halt).unwrap();
            }
        }
        bb_exit_hl_ptr.insert(bb.id, term_exit_hl);
        if let Some(&si) = scan_by_cold_end.get(&bb_idx) {
            let sl = &scan_loops[si];
            if scan_reenter_referenced.contains(&si) {
                ctx.asm
                    .emit_item(crate::lir::LirItem::Label(format!(
                        "__scan_reenter_{}_{}",
                        fname, sl.header_id
                    )))
                    .unwrap();
            }
            emit_scan_load_hl_and_de(ctx.asm, layout.ram_base, sl);
            emit_inst!(
                ctx.asm,
                Jp,
                b::symbol(format!("{}_bb{}", fname, sl.latch_id))
            )
            .unwrap();
        }
    }
    if !ctx.tail_cold_stubs.is_empty() {
        ctx.asm.append(&mut ctx.tail_cold_stubs);
    }
    if let Some(reg) = inner_reg {
        let mut pop_targets: BTreeSet<BlockId> = reg.mixed_exit_bbs.iter().copied().collect();
        if matches!(reg.kind, crate::analysis::IxInnerKind::LocalSlot { .. })
            && let Some(skip) = reg.pre_branch_skip_bb
        {
            pop_targets.insert(skip);
        }
        for eb in pop_targets {
            ctx.asm
                .emit_item(crate::lir::LirItem::Label(format!(
                    "{}_ixpop_{}",
                    fname, eb
                )))
                .unwrap();
            emit_inst!(ctx.asm, Pop, b::r16(Reg16::IX)).unwrap();
            emit_inst!(ctx.asm, Jp, b::symbol(format!("{}_bb{}", fname, eb))).unwrap();
        }
        if matches!(reg.kind, crate::analysis::IxInnerKind::StaticElem(_))
            && reg.pre_branch_skip_bb.is_some()
        {
            ctx.asm
                .emit_item(crate::lir::LirItem::Label(format!(
                    "{}_ixpush_{}",
                    fname, reg.header_id
                )))
                .unwrap();
            emit_inst!(ctx.asm, Push, b::r16(Reg16::IX)).unwrap();
            if reg.spill_outer_ix
                && let Some(sa) = ctx.outer_ix_spill_addr
            {
                let sa_mem = fmt_uchiguri_mem(layout.ram_base, sa);
                emit_inst!(ctx.asm, Ld, b::arg(&sa_mem), b::r16(Reg16::IX)).unwrap();
            }
            emit_inst!(
                ctx.asm,
                Jp,
                b::symbol(format!("{}_bb{}", fname, reg.header_id))
            )
            .unwrap();
        }
    }
    for (spill_lbl, dst_slot, exit_s) in bcl_spill_tramps {
        ctx.asm
            .emit_item(crate::lir::LirItem::Label(format!("{}", spill_lbl)))
            .unwrap();
        let dst_mem = fmt_uchiguri_mem(layout.ram_base, layout.slot_addrs[&(func.id, dst_slot)]);
        emit_inst!(ctx.asm, Ld, b::arg(&dst_mem), b::r16(Reg16::DE)).unwrap();
        emit_inst!(ctx.asm, Jp, b::symbol(format!("{}_bb{}", fname, exit_s))).unwrap();
    }
    Ok(())
}

struct ScanLoopInfo {
    preheader_bi: usize,
    header_bi: usize,
    header_id: BlockId,
    latch_bi: usize,
    latch_id: BlockId,
    exit_id: BlockId,
    cold_id: BlockId,
    cold_region: BTreeSet<BlockId>,
    ptr_addr: u16,
    ptr_is_ix: bool,
    preheader_ix_init: Option<(usize, ValueId)>,
    countdown_reg: RegLoc,
    field_off: u16,
    stride: i16,
    cmp_imm: Option<u8>,
    jp_cc_to_cold: &'static str,
    needs_cold_save: bool,
    reenters_latch: bool,
}

fn emit_scan_hl_sub_field_off(asm: &mut LirEmission, field_off: u16) {
    if field_off == 0 {
        return;
    }
    if field_off <= 4 {
        for _ in 0..field_off {
            emit_inst!(asm, Dec, b::r16(Reg16::HL)).unwrap();
        }
    } else {
        emit_inst!(asm, Or, b::r8(Reg8::A)).unwrap();
        emit_inst!(asm, Ld, b::r16(Reg16::DE), b::arg(&field_off)).unwrap();
        emit_inst!(asm, Sbc, b::r16(Reg16::HL), b::r16(Reg16::DE)).unwrap();
    }
}

fn emit_scan_field_off_and_de(asm: &mut LirEmission, sl: &ScanLoopInfo) {
    if sl.field_off > 0 && sl.field_off <= 3 {
        for _ in 0..sl.field_off {
            emit_inst!(asm, Inc, b::r16(Reg16::HL)).unwrap();
        }
    } else if sl.field_off > 3 {
        emit_inst!(asm, Ld, b::r16(Reg16::DE), b::arg(&sl.field_off)).unwrap();
        emit_inst!(asm, Add, b::r16(Reg16::HL), b::r16(Reg16::DE)).unwrap();
    }
    emit_inst!(asm, Ld, b::r16(Reg16::DE), b::arg(&(sl.stride as u16))).unwrap();
}

fn emit_scan_load_hl_and_de(asm: &mut LirEmission, ram_base: u16, sl: &ScanLoopInfo) {
    if sl.ptr_is_ix {
        emit_inst!(asm, Push, b::r16(Reg16::IX)).unwrap();
        emit_inst!(asm, Pop, b::r16(Reg16::HL)).unwrap();
    } else {
        let mem = fmt_uchiguri_mem(ram_base, sl.ptr_addr);
        emit_inst!(asm, Ld, b::r16(Reg16::HL), b::arg(&mem)).unwrap();
    }
    emit_scan_field_off_and_de(asm, sl);
}

fn detect_scan_loops(
    program: &IrProgram,
    func: &IrFunction,
    fa: &crate::analysis::FnAnalysis,
    slot_addrs: &HashMap<(u32, SlotId), u16>,
    countdown_branches: &[Option<(usize, SlotId, RegLoc, BlockId, BlockId)>],
    fn_consts: &HashMap<ValueId, i64>,
) -> Vec<ScanLoopInfo> {
    if fa.ix_inner_region.is_some() {
        return Vec::new();
    }
    let id_to_idx: HashMap<BlockId, usize> = func
        .blocks
        .iter()
        .enumerate()
        .map(|(i, b)| (b.id, i))
        .collect();
    let escaped = func.escaped_locals();
    let mut preds: HashMap<BlockId, Vec<BlockId>> = HashMap::new();
    let mut succs: HashMap<BlockId, Vec<BlockId>> = HashMap::new();
    for bb in &func.blocks {
        preds.entry(bb.id).or_default();
        let sv = succs.entry(bb.id).or_default();
        match bb.term {
            Terminator::Goto(t) => {
                sv.push(t);
                preds.entry(t).or_default().push(bb.id);
            }
            Terminator::Branch {
                then_bb, else_bb, ..
            } => {
                sv.push(then_bb);
                preds.entry(then_bb).or_default().push(bb.id);
                if else_bb != then_bb {
                    sv.push(else_bb);
                    preds.entry(else_bb).or_default().push(bb.id);
                }
            }
            _ => {}
        }
    }

    let mut result: Vec<ScanLoopInfo> = Vec::new();
    let mut used_blocks: HashSet<BlockId> = HashSet::new();

    for (latch_bi, latch_bb) in func.blocks.iter().enumerate() {
        let Some((
            skip_from,
            counter_slot,
            countdown_reg @ (RegLoc::B | RegLoc::C),
            header_id,
            exit_id,
        )) = countdown_branches[latch_bi]
        else {
            continue;
        };
        let latch_id = latch_bb.id;
        if header_id == latch_id || exit_id == header_id || exit_id == latch_id {
            continue;
        }
        let Some(&header_bi) = id_to_idx.get(&header_id) else {
            continue;
        };
        let Some(h_preds) = preds.get(&header_id) else {
            continue;
        };
        if h_preds.len() != 2 || !h_preds.contains(&latch_id) {
            continue;
        }
        let preheader_id = if h_preds[0] == latch_id {
            h_preds[1]
        } else {
            h_preds[0]
        };
        if preheader_id == header_id || preheader_id == latch_id {
            continue;
        }
        let Some(&preheader_bi) = id_to_idx.get(&preheader_id) else {
            continue;
        };
        if !matches!(func.blocks[preheader_bi].term, Terminator::Goto(t) if t == header_id) {
            continue;
        }

        // Match `latch_bb.insts[..skip_from]` as a single pointer step `ptr = ptr + stride`.
        let mut latch_non_const: Vec<usize> = Vec::new();
        let mut latch_const_ok = true;
        for (ii, inst) in latch_bb.insts[..skip_from].iter().enumerate() {
            if let IrInst::ConstInt { dst, .. } = inst {
                for (obi, obb) in func.blocks.iter().enumerate() {
                    if obi != latch_bi
                        && (obb.insts.iter().any(|i| i.uses_val(*dst))
                            || matches!(
                                obb.term,
                                Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } if v == *dst
                            ))
                    {
                        latch_const_ok = false;
                        break;
                    }
                }
            } else {
                latch_non_const.push(ii);
            }
        }
        if !latch_const_ok || latch_non_const.len() != 3 {
            continue;
        }
        let IrInst::LoadLocal {
            dst: lp0,
            slot: ptr_slot,
            ..
        } = latch_bb.insts[latch_non_const[0]]
        else {
            continue;
        };
        let IrInst::BinOp {
            dst: lp1,
            op: IrBinOp::Add,
            ty: step_ty,
            lhs: step_lhs,
            rhs: step_rhs,
            ..
        } = &latch_bb.insts[latch_non_const[1]]
        else {
            continue;
        };
        let IrInst::StoreLocal {
            slot: store_slot,
            val: store_val,
            ..
        } = latch_bb.insts[latch_non_const[2]]
        else {
            continue;
        };
        if store_slot != ptr_slot
            || store_val != *lp1
            || program.type_size(step_ty) != 2
            || count_val_uses(func, lp0) != 1
            || count_val_uses(func, *lp1) != 1
        {
            continue;
        }
        let stride_opt = if *step_lhs == lp0 {
            fn_consts.get(step_rhs).copied()
        } else if *step_rhs == lp0 {
            fn_consts.get(step_lhs).copied()
        } else {
            None
        };
        let Some(stride_i64) = stride_opt else {
            continue;
        };
        if !(-32768..=32767).contains(&stride_i64) || stride_i64 == 0 {
            continue;
        }
        let stride = stride_i64 as i16;

        let ps_idx = ptr_slot as usize;
        if (ps_idx < escaped.len() && escaped[ps_idx])
            || fa.reg_alloc.slot_reg(ptr_slot).is_some()
            || fa.ix_param_slot == Some(ptr_slot)
            || fa.iy_stepped_slot == Some(ptr_slot)
        {
            continue;
        }
        let ptr_is_ix = fa.ix_local_slot == Some(ptr_slot);
        let ptr_addr = if ptr_is_ix {
            0
        } else {
            let Some(&addr) = slot_addrs.get(&(func.id, ptr_slot)) else {
                continue;
            };
            addr
        };

        // Match `header_bi` as a single 1-byte field guard jumping either to `latch_id` or `cold_id`.
        let header_bb = &func.blocks[header_bi];
        if header_bb
            .insts
            .iter()
            .any(|i| matches!(i, IrInst::Phi { .. }))
        {
            continue;
        }
        let Terminator::Branch {
            cond: h_cond,
            then_bb: h_then,
            else_bb: h_else,
        } = header_bb.term
        else {
            continue;
        };
        let (skip_on_true, cold_id) = if h_then == latch_id && h_else != latch_id {
            (true, h_else)
        } else if h_else == latch_id && h_then != latch_id {
            (false, h_then)
        } else {
            continue;
        };
        if cold_id == header_id || cold_id == preheader_id || cold_id == exit_id {
            continue;
        }

        // Verify all header values are used strictly inside `header_bi` and match the 1-byte guard.
        let mut hdr_vals_ok = true;
        for inst in &header_bb.insts {
            if let Some(d) = inst.dst() {
                for (obi, obb) in func.blocks.iter().enumerate() {
                    if obi != header_bi
                        && (obb.insts.iter().any(|i| i.uses_val(d))
                            || matches!(
                                obb.term,
                                Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } if v == d
                            ))
                    {
                        hdr_vals_ok = false;
                        break;
                    }
                }
            }
            if !hdr_vals_ok {
                break;
            }
        }
        if !hdr_vals_ok {
            continue;
        }

        // Parse `header_bb.insts` strictly.
        let mut h_non_const: Vec<usize> = Vec::new();
        let mut h_consts: HashMap<ValueId, i64> = HashMap::new();
        for (ii, inst) in header_bb.insts.iter().enumerate() {
            match inst {
                IrInst::ConstInt { dst, val, .. } => {
                    h_consts.insert(*dst, *val);
                }
                IrInst::ConstBool { dst, val } => {
                    h_consts.insert(*dst, if *val { 1 } else { 0 });
                }
                _ => h_non_const.push(ii),
            }
        }
        if !matches!(h_non_const.len(), 2 | 3 | 4) {
            continue;
        }

        let IrInst::LoadLocal {
            dst: hv_ptr,
            slot: h_ptr_slot,
            ..
        } = header_bb.insts[h_non_const[0]]
        else {
            continue;
        };
        if h_ptr_slot != ptr_slot {
            continue;
        }
        let (expected_load_ptr, field_off, load_idx) = if matches!(
            h_non_const.get(1).map(|&i| &header_bb.insts[i]),
            Some(IrInst::FieldAddr { .. })
        ) {
            let IrInst::FieldAddr {
                dst: hv_fld,
                base,
                byte_offset,
                ..
            } = header_bb.insts[h_non_const[1]]
            else {
                unreachable!()
            };
            let off_u16 = u16::try_from(byte_offset).unwrap();
            if base != hv_ptr {
                continue;
            }
            (hv_fld, off_u16, 2usize)
        } else {
            (hv_ptr, 0u16, 1usize)
        };
        let Some(&load_inst_ii) = h_non_const.get(load_idx) else {
            continue;
        };
        let IrInst::LoadPtr {
            dst: hv_byte,
            addr: load_ptr,
            ty: byte_ty,
            volatile: false,
        } = &header_bb.insts[load_inst_ii]
        else {
            continue;
        };
        if *load_ptr != expected_load_ptr
            || program.type_size(byte_ty) != 1
            || !matches!(byte_ty, IrType::Int(_) | IrType::Bool)
        {
            continue;
        }
        let (cmp_imm, jp_cc_to_cold) = if let Some(&cmp_ii) = h_non_const.get(load_idx + 1) {
            if cmp_ii != *h_non_const.last().unwrap() {
                continue;
            }
            let IrInst::BinOp {
                dst: hv_cmp,
                op: cmp_op @ (IrBinOp::Eq | IrBinOp::Ne),
                ty: cmp_ty,
                lhs: cmp_lhs,
                rhs: cmp_rhs,
                ..
            } = &header_bb.insts[cmp_ii]
            else {
                continue;
            };
            if *hv_cmp != h_cond || program.type_size(cmp_ty) != 1 {
                continue;
            }
            let imm_opt = if *cmp_lhs == *hv_byte {
                h_consts
                    .get(cmp_rhs)
                    .or_else(|| fn_consts.get(cmp_rhs))
                    .copied()
            } else if *cmp_rhs == *hv_byte {
                h_consts
                    .get(cmp_lhs)
                    .or_else(|| fn_consts.get(cmp_lhs))
                    .copied()
            } else {
                None
            };
            let Some(imm_val) = imm_opt else {
                continue;
            };
            let imm_u8 = (imm_val & 0xFF) as u8;
            let jp_cc = match (cmp_op, skip_on_true) {
                (IrBinOp::Eq, true) | (IrBinOp::Ne, false) => "nz",
                (IrBinOp::Eq, false) | (IrBinOp::Ne, true) => "z",
                _ => unreachable!(),
            };
            (Some(imm_u8), jp_cc)
        } else {
            if *hv_byte != h_cond || *byte_ty != IrType::Bool {
                continue;
            }
            let jp_cc = if skip_on_true { "z" } else { "nz" };
            (None, jp_cc)
        };

        // Collect dominated `cold_region` starting at `cold_id` (all preds inside `{header_id} U cold_region`).
        if preds
            .get(&cold_id)
            .is_none_or(|ps| ps.as_slice() != [header_id])
        {
            continue;
        }
        let mut cold_region: BTreeSet<BlockId> = BTreeSet::new();
        cold_region.insert(cold_id);
        loop {
            let mut added = false;
            let cur: Vec<BlockId> = cold_region.iter().copied().collect();
            for b in cur {
                if let Some(sv) = succs.get(&b) {
                    for &s in sv {
                        if s == latch_id
                            || s == exit_id
                            || s == header_id
                            || s == preheader_id
                            || cold_region.contains(&s)
                        {
                            continue;
                        }
                        if preds.get(&s).is_some_and(|ps| {
                            !ps.is_empty()
                                && ps
                                    .iter()
                                    .all(|p| *p == header_id || cold_region.contains(p))
                        }) {
                            cold_region.insert(s);
                            added = true;
                        }
                    }
                }
            }
            if !added {
                break;
            }
        }

        // Verify `cold_region` invariants:
        // - no direct edge back to `header_id` or `preheader_id`
        // - no `Branch` targeting `latch_id` (edges to `latch_id` must be `Terminator::Goto(latch_id)`)
        // - no `Phi`s inside `cold_region`
        // - no `StoreLocal` to `counter_slot` or `ptr_slot` inside `cold_region`
        let mut cold_ok = true;
        let mut reenters_latch = false;
        let mut cold_reads_ptr = false;
        for &cid in &cold_region {
            let Some(&cbi) = id_to_idx.get(&cid) else {
                cold_ok = false;
                break;
            };
            let cbb = &func.blocks[cbi];
            match cbb.term {
                Terminator::Goto(t) => {
                    if t == header_id || t == preheader_id {
                        cold_ok = false;
                        break;
                    }
                    if t == latch_id {
                        reenters_latch = true;
                    }
                }
                Terminator::Branch {
                    then_bb, else_bb, ..
                } => {
                    if then_bb == header_id
                        || else_bb == header_id
                        || then_bb == preheader_id
                        || else_bb == preheader_id
                        || then_bb == latch_id
                        || else_bb == latch_id
                    {
                        cold_ok = false;
                        break;
                    }
                }
                _ => {}
            }
            for (cii, inst) in cbb.insts.iter().enumerate() {
                match inst {
                    IrInst::Phi { .. } => {
                        cold_ok = false;
                        break;
                    }
                    IrInst::StoreLocal { slot, .. }
                        if *slot == counter_slot || *slot == ptr_slot =>
                    {
                        cold_ok = false;
                        break;
                    }
                    IrInst::LoadLocal { slot, .. } if *slot == ptr_slot => {
                        cold_reads_ptr = true;
                    }
                    IrInst::Call { .. }
                        if ptr_is_ix && fa.ix_static_fast_calls.contains(&(cbi, cii)) =>
                    {
                        cold_reads_ptr = true;
                    }
                    _ => {}
                }
            }
            if !cold_ok {
                break;
            }
        }
        if !cold_ok {
            continue;
        }

        // Verify `ptr_slot` is not accessed outside `{preheader_id, header_id, latch_id} U cold_region`
        // (and not read in `preheader_id`).
        let mut ptr_outside_ok = true;
        for bb in &func.blocks {
            if bb.id == header_id || bb.id == latch_id || cold_region.contains(&bb.id) {
                continue;
            }
            for inst in &bb.insts {
                match inst {
                    IrInst::LoadLocal { slot, .. } | IrInst::AddrLocal { slot, .. }
                        if *slot == ptr_slot =>
                    {
                        ptr_outside_ok = false;
                        break;
                    }
                    IrInst::StoreLocal { slot, .. }
                        if *slot == ptr_slot && bb.id != preheader_id =>
                    {
                        ptr_outside_ok = false;
                        break;
                    }
                    _ => {}
                }
            }
            if !ptr_outside_ok {
                break;
            }
        }
        if !ptr_outside_ok {
            continue;
        }

        // Ensure disjointness with any previously matched scan loop.
        let mut touches = vec![preheader_id, header_id, latch_id];
        touches.extend(cold_region.iter().copied());
        if touches.iter().any(|b| used_blocks.contains(b)) {
            continue;
        }
        used_blocks.extend(touches);

        let preheader_ix_init = if ptr_is_ix {
            let pre_insts = &func.blocks[preheader_bi].insts;
            pre_insts.iter().enumerate().rev().find_map(|(ii, inst)| {
                let IrInst::StoreLocal { slot, val, .. } = inst else {
                    return None;
                };
                if *slot != ptr_slot {
                    return None;
                }
                // Safe to defer `emit_load_hl_from(val)` to the preheader end when nothing after
                // `ii` can clobber memory or the register holding `val`.
                let trailing_pure = pre_insts[ii + 1..].iter().all(|ti| {
                    matches!(ti, IrInst::ConstInt { .. } | IrInst::ConstBool { .. })
                        || matches!(ti, IrInst::StoreLocal { slot: s, .. } if *s == counter_slot)
                });
                trailing_pure.then_some((ii, *val))
            })
        } else {
            None
        };

        result.push(ScanLoopInfo {
            preheader_bi,
            header_bi,
            header_id,
            latch_bi,
            latch_id,
            exit_id,
            cold_id,
            cold_region,
            ptr_addr,
            ptr_is_ix,
            preheader_ix_init,
            countdown_reg,
            field_off,
            stride,
            cmp_imm,
            jp_cc_to_cold,
            needs_cold_save: ptr_is_ix || cold_reads_ptr || reenters_latch,
            reenters_latch,
        });
    }
    result
}

/// Computes a dominance-preserving greedy fallthrough basic-block emission order:
/// uses RPO to identify back-edges, then emits blocks in topological DFS trace order
/// preferring `else_bb` / `Goto` fallthrough to eliminate redundant unconditional jumps.
fn compute_bb_order(func: &IrFunction, scan_loops: &[ScanLoopInfo]) -> Vec<usize> {
    let n = func.blocks.len();
    if n <= 2 {
        return (0..n).collect();
    }
    let id_to_idx: HashMap<BlockId, usize> = func
        .blocks
        .iter()
        .enumerate()
        .map(|(i, b)| (b.id, i))
        .collect();
    let succs = |u: usize| -> Vec<usize> {
        let mut s = Vec::new();
        match func.blocks[u].term {
            Terminator::Goto(t) => {
                if let Some(&idx) = id_to_idx.get(&t) {
                    s.push(idx);
                }
            }
            Terminator::Branch {
                then_bb, else_bb, ..
            } => {
                if let Some(&idx) = id_to_idx.get(&then_bb) {
                    s.push(idx);
                }
                if let Some(&idx) = id_to_idx.get(&else_bb)
                    && !s.contains(&idx)
                {
                    s.push(idx);
                }
            }
            _ => {}
        }
        s
    };

    // 1. Compute RPO from entry block 0
    let mut visited = vec![false; n];
    let mut postorder = Vec::with_capacity(n);
    fn dfs_po(
        u: usize,
        succs: &impl Fn(usize) -> Vec<usize>,
        visited: &mut [bool],
        po: &mut Vec<usize>,
    ) {
        visited[u] = true;
        for v in succs(u) {
            if !visited[v] {
                dfs_po(v, succs, visited, po);
            }
        }
        po.push(u);
    }
    dfs_po(0, &succs, &mut visited, &mut postorder);
    postorder.reverse();
    let mut rpo_pos = vec![usize::MAX; n];
    for (pos, &u) in postorder.iter().enumerate() {
        rpo_pos[u] = pos;
    }

    // 2. Count forward (non-backedge) in-degree for reachable blocks
    let mut in_deg = vec![0usize; n];
    let mut fwd_succs: Vec<Vec<usize>> = vec![Vec::new(); n];
    for &u in &postorder {
        for v in succs(u) {
            if rpo_pos[u] < rpo_pos[v] {
                fwd_succs[u].push(v);
                in_deg[v] += 1;
            }
        }
    }

    // 3. Greedy stack-based topological trace: push `then_bb` first, `else_bb` last so
    //    `else_bb` is popped immediately for zero-jump fallthrough.
    //    For matched scan loops (`header -> latch -> cold_region -> exit`), emit `latch`
    //    immediately after `header` so `header` falls straight into `latch` and `djnz`
    //    only spans those two tiny blocks before `cold_region`.
    let scan_by_hdr: HashMap<usize, &ScanLoopInfo> =
        scan_loops.iter().map(|sl| (sl.header_bi, sl)).collect();
    let mut order = Vec::with_capacity(n);
    let mut emitted = vec![false; n];
    let mut ready: Vec<usize> = vec![0];
    while let Some(u) = ready.pop() {
        if emitted[u] {
            continue;
        }
        emitted[u] = true;
        order.push(u);
        if let Some(sl) = scan_by_hdr.get(&u)
            && !emitted[sl.latch_bi]
        {
            let latch_bi = sl.latch_bi;
            emitted[latch_bi] = true;
            order.push(latch_bi);
            // Push any newly ready forward succs from `latch` (i.e. `exit`) first,
            // then forward succs from `header` (`cold_id`) on top so `cold_region` emits
            // right between `latch` and `exit`.
            for &v in &fwd_succs[latch_bi] {
                in_deg[v] = in_deg[v].saturating_sub(1);
                if in_deg[v] == 0 && !emitted[v] {
                    ready.push(v);
                }
            }
            for &v in &fwd_succs[u] {
                in_deg[v] = in_deg[v].saturating_sub(1);
                if in_deg[v] == 0 && !emitted[v] {
                    ready.push(v);
                }
            }
            continue;
        }
        for &v in &fwd_succs[u] {
            in_deg[v] = in_deg[v].saturating_sub(1);
            if in_deg[v] == 0 && !emitted[v] {
                ready.push(v);
            }
        }
    }
    // Append any remaining blocks (unreachable or irreducible cycles) in original order
    for i in 0..n {
        if !emitted[i] {
            order.push(i);
        }
    }
    order
}

pub(crate) fn detect_countdown_latch(
    program: &IrProgram,
    func: &IrFunction,
    bb: &BasicBlock,
    fn_consts: &HashMap<ValueId, i64>,
) -> Option<(usize, SlotId, BlockId, BlockId)> {
    let Terminator::Branch {
        cond,
        then_bb,
        else_bb,
    } = bb.term
    else {
        return None;
    };

    // Walk backwards from end of `bb.insts`, ignoring ConstInt definitions,
    // expecting: [LoadLocal(slot) -> v_cur, BinOp(Sub, u8, v_cur, 1) -> v_dec,
    //             StoreLocal(slot, v_dec), BinOp(Ne, u8, v_dec, 0) -> cond].
    let mut non_const: Vec<usize> = Vec::with_capacity(4);
    for idx in (0..bb.insts.len()).rev() {
        if !matches!(bb.insts[idx], IrInst::ConstInt { .. }) {
            non_const.push(idx);
            if non_const.len() == 4 {
                break;
            }
        }
    }
    if non_const.len() < 4 {
        return None;
    }
    let idx_ne = non_const[0];
    let idx_store = non_const[1];
    let idx_sub = non_const[2];
    let idx_load = non_const[3];

    let IrInst::BinOp {
        dst: ne_dst,
        op: IrBinOp::Ne,
        ty: ne_ty,
        lhs: ne_lhs,
        rhs: ne_rhs,
        ..
    } = &bb.insts[idx_ne]
    else {
        return None;
    };
    let ne_sz = program.type_size(ne_ty);
    if *ne_dst != cond || !matches!(ne_sz, 1 | 2) || *ne_ty == IrType::Bool {
        return None;
    }
    let IrInst::StoreLocal {
        slot,
        val: store_val,
        ..
    } = &bb.insts[idx_store]
    else {
        return None;
    };
    let IrInst::BinOp {
        dst: sub_dst,
        op: IrBinOp::Sub,
        ty: sub_ty,
        lhs: sub_lhs,
        rhs: sub_rhs,
        ..
    } = &bb.insts[idx_sub]
    else {
        return None;
    };
    if program.type_size(sub_ty) != ne_sz || *sub_ty == IrType::Bool || *store_val != *sub_dst {
        return None;
    }
    let IrInst::LoadLocal {
        dst: load_dst,
        slot: load_slot,
        ..
    } = &bb.insts[idx_load]
    else {
        return None;
    };
    if *load_slot != *slot || *sub_lhs != *load_dst || fn_consts.get(sub_rhs) != Some(&1) {
        return None;
    }
    let ne_ok = (*ne_lhs == *sub_dst && fn_consts.get(ne_rhs) == Some(&0))
        || (*ne_rhs == *sub_dst && fn_consts.get(ne_lhs) == Some(&0));
    if !ne_ok {
        return None;
    }
    if count_val_uses(func, *load_dst) != 1
        || count_val_uses(func, *sub_dst) != 2
        || count_val_uses(func, *ne_dst) != 1
    {
        return None;
    }
    // Skip any trailing ConstInts immediately before `idx_load` that were only used by this latch.
    let mut skip_from = idx_load;
    for ii in idx_load..bb.insts.len() {
        if let IrInst::ConstInt { dst, .. } = bb.insts[ii]
            && count_val_uses(func, dst) > 1
        {
            return None;
        }
    }
    while skip_from > 0 {
        if let IrInst::ConstInt { dst, .. } = bb.insts[skip_from - 1]
            && count_val_uses(func, dst) == 1
            && (dst == *sub_rhs || dst == *ne_rhs)
        {
            skip_from -= 1;
        } else {
            break;
        }
    }
    Some((skip_from, *slot, then_bb, else_bb))
}

fn can_use_direct_djnz(
    program: &IrProgram,
    func: &IrFunction,
    bb_order: &[usize],
    cur_pos: usize,
    then_bb: BlockId,
) -> bool {
    let Some(then_pos) = bb_order[..=cur_pos]
        .iter()
        .position(|&bi| func.blocks[bi].id == then_bb)
    else {
        return false;
    };
    let mut total_insts = 0usize;
    for &bi in &bb_order[then_pos..=cur_pos] {
        let b = &func.blocks[bi];
        total_insts += b.insts.len() + 1;
        if total_insts > 16 {
            return false;
        }
        for inst in &b.insts {
            match inst {
                IrInst::Call { .. }
                | IrInst::CallIndirect { .. }
                | IrInst::ExternCall { .. }
                | IrInst::MemCopy { .. }
                | IrInst::MemFill { .. }
                | IrInst::MemSet { .. }
                | IrInst::PoolAlloc { .. }
                | IrInst::PoolFree { .. }
                | IrInst::QueuePush { .. }
                | IrInst::QueuePop { .. }
                | IrInst::QueueIsEmpty { .. }
                | IrInst::QueueLen { .. }
                | IrInst::StateDispatch { .. }
                | IrInst::StateTransition { .. }
                | IrInst::InlineAsm { .. } => return false,
                IrInst::BinOp {
                    op: IrBinOp::Mul | IrBinOp::MulFixedTrunc | IrBinOp::Div | IrBinOp::Rem,
                    ty,
                    ..
                } if program.type_size(ty) >= 4 => return false,
                _ => {}
            }
        }
    }
    true
}

fn compute_fn_possible_bits(
    program: &IrProgram,
    func: &IrFunction,
    visit_order: &[usize],
    fn_consts: &HashMap<ValueId, i64>,
    u8_bound_vals: &HashSet<ValueId>,
) -> (HashMap<ValueId, u16>, HashMap<SlotId, u16>, HashSet<SlotId>) {
    let mut addr_taken_locals: HashSet<SlotId> = HashSet::new();
    let mut slot_has_store: HashSet<SlotId> = HashSet::new();
    let mut defined_vals: HashSet<ValueId> = HashSet::new();
    for bb in &func.blocks {
        for inst in &bb.insts {
            if let Some(d) = inst.dst() {
                defined_vals.insert(d);
            }
            match inst {
                IrInst::AddrLocal { slot, .. } => {
                    addr_taken_locals.insert(*slot);
                }
                IrInst::StoreLocal { slot, .. } => {
                    slot_has_store.insert(*slot);
                }
                _ => {}
            }
        }
    }

    let mut val_bits: HashMap<ValueId, u16> = HashMap::new();
    let mut slot_bits: HashMap<SlotId, u16> = HashMap::new();

    for _ in 0..16 {
        let mut changed = false;
        for &bi in visit_order {
            let bb = &func.blocks[bi];
            for inst in &bb.insts {
                if let IrInst::StoreLocal { slot, val, ty } = inst {
                    if !addr_taken_locals.contains(slot)
                        && (*slot as usize) >= func.param_count
                        && let Some(mask) = type_possible_mask(program, ty)
                    {
                        let vb = val_bits.get(val).copied().unwrap_or_else(|| {
                            if defined_vals.contains(val) {
                                0
                            } else {
                                0xFFFF
                            }
                        }) & mask;
                        let entry = slot_bits.entry(*slot).or_insert(0);
                        let merged = *entry | vb;
                        if merged != *entry {
                            *entry = merged;
                            changed = true;
                        }
                    }
                    continue;
                }
                let Some(dst) = inst.dst() else {
                    continue;
                };
                let b = eval_inst_possible_bits(
                    program,
                    inst,
                    u8_bound_vals,
                    |v| fn_consts.get(&v).copied(),
                    |v| {
                        val_bits
                            .get(&v)
                            .copied()
                            .unwrap_or_else(|| if defined_vals.contains(&v) { 0 } else { 0xFFFF })
                    },
                    |slot, ty| {
                        let mask = type_possible_mask(program, ty)?;
                        if !addr_taken_locals.contains(&slot)
                            && (slot as usize) >= func.param_count
                            && slot_has_store.contains(&slot)
                        {
                            Some(slot_bits.get(&slot).copied().unwrap_or(0) & mask)
                        } else {
                            Some(mask)
                        }
                    },
                )
                .unwrap_or(0xFFFF);
                let prev = val_bits.get(&dst).copied();
                if prev != Some(b) {
                    val_bits.insert(dst, b);
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }

    (val_bits, slot_bits, addr_taken_locals)
}

#[allow(clippy::too_many_arguments)]
fn only_folded_consts_between(
    program: &IrProgram,
    func: &IrFunction,
    fused_cmp_dsts: &BTreeSet<ValueId>,
    bi: usize,
    bb: &BasicBlock,
    start_ii: usize,
    end_ii: usize,
    skip_set: &HashSet<(usize, usize)>,
) -> bool {
    ((start_ii + 1)..end_ii).all(|k| {
        skip_set.contains(&(bi, k))
            || matches!(
                bb.insts[k],
                IrInst::ConstInt { dst, .. }
                    if crate::analysis::is_const_always_folded(
                        program,
                        func,
                        dst,
                        fused_cmp_dsts,
                        skip_set,
                    )
            )
    })
}

#[allow(clippy::too_many_arguments)]
fn can_fuse_u8_term_across(
    program: &IrProgram,
    func: &IrFunction,
    fa: &crate::analysis::FnAnalysis,
    val_offsets: &[u16],
    fn_consts: &HashMap<ValueId, i64>,
    fused_cmp_dsts: &BTreeSet<ValueId>,
    bi: usize,
    bb: &BasicBlock,
    t_ii: usize,
    target_ii: usize,
    x_v: ValueId,
    skip_set: &HashSet<(usize, usize)>,
) -> bool {
    if only_folded_consts_between(
        program,
        func,
        fused_cmp_dsts,
        bi,
        bb,
        t_ii,
        target_ii,
        skip_set,
    ) {
        return true;
    }
    if fn_consts.contains_key(&x_v) {
        return true;
    }
    let Some(&xa) = val_offsets.get(x_v as usize) else {
        return false;
    };
    if xa == u16::MAX {
        return true;
    }
    let xsz = fa.val_sizes.get(&x_v).copied().unwrap_or(1).clamp(1, 4);
    for m_ii in (t_ii + 1)..target_ii {
        if skip_set.contains(&(bi, m_ii)) {
            continue;
        }
        let inst_m = &bb.insts[m_ii];
        if matches!(
            inst_m,
            IrInst::ConstInt { dst, .. } | IrInst::ConstBool { dst, .. }
                if crate::analysis::is_const_always_folded(
                    program,
                    func,
                    *dst,
                    fused_cmp_dsts,
                    skip_set,
                )
        ) {
            continue;
        }
        if matches!(
            inst_m,
            IrInst::StoreLocal { .. }
                | IrInst::StorePtr { .. }
                | IrInst::Call { .. }
                | IrInst::CallIndirect { .. }
                | IrInst::ExternCall { .. }
                | IrInst::MemSet { .. }
                | IrInst::MemCopy { .. }
                | IrInst::MemFill { .. }
                | IrInst::PoolAlloc { .. }
                | IrInst::PoolFree { .. }
                | IrInst::QueuePush { .. }
                | IrInst::QueuePop { .. }
                | IrInst::BankEnter { .. }
                | IrInst::BankExit { .. }
                | IrInst::CriticalEnter
                | IrInst::CriticalExit
                | IrInst::StateDispatch { .. }
                | IrInst::StateTransition { .. }
                | IrInst::InlineAsm { .. }
        ) {
            return false;
        }
        if crate::regalloc::inst_internal_clobber_mask(program, inst_m, fn_consts) != RegMask::NONE
        {
            return false;
        }
        if let Some(m_dst) = inst_m.dst()
            && !fa.direct_reg_dsts.contains_key(&m_dst)
            && !fused_cmp_dsts.contains(&m_dst)
            && let Some(&ma) = val_offsets.get(m_dst as usize)
            && ma != u16::MAX
        {
            let msz = fa.val_sizes.get(&m_dst).copied().unwrap_or(2).clamp(1, 4);
            if xa < ma.saturating_add(msz) && ma < xa.saturating_add(xsz) {
                return false;
            }
        }
    }
    true
}

#[allow(clippy::too_many_arguments)]
fn inst_preserves_de(
    program: &IrProgram,
    fa: &crate::analysis::FnAnalysis,
    fn_consts: &HashMap<ValueId, i64>,
    fused_cmp_dsts: &BTreeSet<ValueId>,
    known_ix_disp: &HashMap<ValueId, i8>,
    known_const_or_rom: &HashSet<ValueId>,
    inst: &IrInst,
) -> bool {
    match inst {
        IrInst::ConstInt { .. }
        | IrInst::ConstBool { .. }
        | IrInst::AddrLocal { .. }
        | IrInst::AddrGlobal { .. }
        | IrInst::AddrFn { .. } => true,
        IrInst::LoadLocal { ty, .. } => program.type_size(ty) <= 2,
        IrInst::StoreLocal { slot, ty, .. } => {
            program.type_size(ty) <= 2
                && fa.ix_local_slot != Some(*slot)
                && !fa.is_ix_alias_slot(*slot)
        }
        IrInst::FieldAddr {
            base, byte_offset, ..
        } => {
            *byte_offset <= 3
                || known_const_or_rom.contains(base)
                || known_ix_disp
                    .get(base)
                    .is_some_and(|&d| (-128..=125).contains(&(d as i32 + *byte_offset as i32)))
        }
        IrInst::LoadPtr { ty, .. } => program.type_size(ty) == 1,
        IrInst::Cast { from_ty, to_ty, .. } => {
            !matches!(from_ty, IrType::Fixed { .. })
                && !matches!(to_ty, IrType::Fixed { .. })
                && program.type_size(from_ty) <= 2
                && program.type_size(to_ty) <= 2
        }
        IrInst::UnOp { ty, .. } => program.type_size(ty) <= 2,
        IrInst::BinOp {
            dst,
            op,
            mode,
            ty,
            lhs,
            rhs,
            ..
        } => {
            if matches!(
                op,
                IrBinOp::Eq | IrBinOp::Ne | IrBinOp::Lt | IrBinOp::Le | IrBinOp::Gt | IrBinOp::Ge
            ) || *ty == IrType::Bool
                || matches!(ty, IrType::Fixed { .. })
                || fused_cmp_dsts.contains(dst)
            {
                return false;
            }
            match program.type_size(ty) {
                1 if *mode != ArithMode::Saturating => match op {
                    IrBinOp::Shl | IrBinOp::Shr => fn_consts.contains_key(rhs),
                    IrBinOp::Add
                    | IrBinOp::Sub
                    | IrBinOp::BitAnd
                    | IrBinOp::BitOr
                    | IrBinOp::BitXor => fn_consts.contains_key(rhs),
                    IrBinOp::Mul => fn_consts
                        .get(rhs)
                        .or_else(|| fn_consts.get(lhs))
                        .is_some_and(|&c| {
                            let k = (c & 0xFF) as u8;
                            matches!(k, 0 | 1 | 0xFF | 0x80) || k.is_power_of_two()
                        }),
                    _ => false,
                },
                2 => match op {
                    IrBinOp::Shl | IrBinOp::Shr => fn_consts.contains_key(rhs),
                    IrBinOp::Add | IrBinOp::Sub if *mode != ArithMode::Saturating => {
                        fn_consts.get(rhs).is_some_and(|&c| (0..=3).contains(&c))
                    }
                    IrBinOp::BitAnd | IrBinOp::BitOr | IrBinOp::BitXor => {
                        fn_consts.contains_key(lhs) || fn_consts.contains_key(rhs)
                    }
                    _ => false,
                },
                _ => false,
            }
        }
        _ => false,
    }
}

#[allow(clippy::too_many_arguments)]
fn collect_bb_bitpack_plans(
    program: &IrProgram,
    func: &IrFunction,
    fa: &crate::analysis::FnAnalysis,
    ix_slot: Option<SlotId>,
    val_offsets: &[u16],
    fn_consts: &HashMap<ValueId, i64>,
    fused_cmp_dsts: &BTreeSet<ValueId>,
    countdown_branches: &[Option<(usize, SlotId, RegLoc, BlockId, BlockId)>],
    bi: usize,
    bb: &BasicBlock,
    limit_ii: usize,
    fused_skip_insts: &mut HashSet<(usize, usize)>,
    fused_u8_shl16: &mut HashMap<ValueId, U8PackTerm>,
    fused_bitor_u8_term: &mut HashMap<ValueId, (ValueId, U8PackTerm)>,
    bitpack_actions: &mut HashMap<ValueId, BitPackAction>,
) {
    let _ = countdown_branches;
    let mut known_ix_disp: HashMap<ValueId, i8> = HashMap::new();
    let mut known_const_or_rom: HashSet<ValueId> = HashSet::new();
    let mut ix_param_addr_vals: HashMap<ValueId, i8> = HashMap::new();
    let mut def_ii_in_bb: HashMap<ValueId, usize> = HashMap::new();
    let mut u8_terms: HashMap<ValueId, (usize, U8PackTerm)> = HashMap::new();
    let mut bitor_nodes: HashMap<ValueId, (usize, ValueId, ValueId)> = HashMap::new();

    let in_inner = fa
        .ix_inner_region
        .as_ref()
        .is_some_and(|r| !r.use_iy && r.inner_bbs.contains(&bb.id));
    for (ii, inst) in bb.insts[..limit_ii].iter().enumerate() {
        if let Some(d) = inst.dst() {
            def_ii_in_bb.insert(d, ii);
        }
        match inst {
            IrInst::AddrLocal { dst, slot } => {
                if !in_inner && ix_slot == Some(*slot) {
                    ix_param_addr_vals.insert(*dst, 0);
                } else if !in_inner && let Some(disp) = fa.ix_alias_slot_disp(*slot) {
                    ix_param_addr_vals.insert(*dst, disp);
                } else {
                    known_const_or_rom.insert(*dst);
                }
            }
            IrInst::AddrGlobal { dst, .. } | IrInst::AddrFn { dst, .. } => {
                known_const_or_rom.insert(*dst);
            }
            IrInst::LoadLocal { dst, slot, .. } if !in_inner && ix_slot == Some(*slot) => {
                known_ix_disp.insert(*dst, 0);
            }
            IrInst::LoadLocal { dst, slot, .. }
                if !in_inner && fa.ix_alias_slot_disp(*slot).is_some() =>
            {
                if let Some(disp) = fa.ix_alias_slot_disp(*slot) {
                    known_ix_disp.insert(*dst, disp);
                }
            }
            IrInst::LoadPtr {
                dst,
                addr,
                volatile: false,
                ..
            } if ix_param_addr_vals.contains_key(addr) => {
                known_ix_disp.insert(*dst, ix_param_addr_vals[addr]);
            }
            IrInst::FieldAddr {
                dst,
                base,
                byte_offset,
            } => {
                if let Some(&d) = known_ix_disp.get(base)
                    && let Some(nd) = (d as i32)
                        .checked_add(*byte_offset as i32)
                        .filter(|&x| (-128..=125).contains(&x))
                {
                    known_ix_disp.insert(*dst, nd as i8);
                } else if known_const_or_rom.contains(base) {
                    known_const_or_rom.insert(*dst);
                }
            }
            IrInst::Cast {
                dst,
                val,
                from_ty,
                to_ty,
            } if program.type_size(from_ty) == 2 && program.type_size(to_ty) == 2 => {
                if known_const_or_rom.contains(val) {
                    known_const_or_rom.insert(*dst);
                }
            }
            _ => {}
        }

        if fused_skip_insts.contains(&(bi, ii)) {
            continue;
        }
        match inst {
            IrInst::Cast {
                dst,
                val,
                from_ty,
                to_ty,
            } if !is_signed_ty(from_ty)
                && !matches!(from_ty, IrType::Fixed { .. })
                && !matches!(to_ty, IrType::Fixed { .. })
                && program.type_size(from_ty) == 1
                && program.type_size(to_ty) == 2
                && *to_ty != IrType::Bool
                && count_val_uses(func, *dst) == 1
                && !fa.direct_reg_dsts.contains_key(dst) =>
            {
                u8_terms.insert(
                    *dst,
                    (
                        ii,
                        U8PackTerm {
                            x_v: *val,
                            k: 0,
                            mask8: 0xFF,
                        },
                    ),
                );
            }
            IrInst::BinOp {
                dst,
                op: IrBinOp::BitAnd,
                ty,
                lhs,
                rhs,
                ..
            } if program.type_size(ty) == 2 && !matches!(ty, IrType::Fixed { .. }) => {
                let matched = fn_consts
                    .get(rhs)
                    .map(|&m| (*lhs, m))
                    .or_else(|| fn_consts.get(lhs).map(|&m| (*rhs, m)));
                if let Some((side, m_raw)) = matched
                    && let Some(&(t_ii, term)) = u8_terms.get(&side)
                    && can_fuse_u8_term_across(
                        program,
                        func,
                        fa,
                        val_offsets,
                        fn_consts,
                        fused_cmp_dsts,
                        bi,
                        bb,
                        t_ii,
                        ii,
                        term.x_v,
                        fused_skip_insts,
                    )
                {
                    let m16 = m_raw as u16;
                    let new_mask8 = if term.k >= 16 {
                        0
                    } else {
                        term.mask8 & ((m16 >> term.k) as u8)
                    };
                    let new_term = U8PackTerm {
                        x_v: term.x_v,
                        k: term.k,
                        mask8: new_mask8,
                    };
                    fused_skip_insts.insert((bi, t_ii));
                    u8_terms.remove(&side);
                    fused_u8_shl16.remove(&side);
                    fused_u8_shl16.insert(*dst, new_term);
                    if count_val_uses(func, *dst) == 1 && !fa.direct_reg_dsts.contains_key(dst) {
                        u8_terms.insert(*dst, (ii, new_term));
                    }
                }
            }
            IrInst::BinOp {
                dst,
                op: IrBinOp::Shl,
                ty,
                lhs,
                rhs,
                ..
            } if program.type_size(ty) == 2 && !matches!(ty, IrType::Fixed { .. }) => {
                if let Some(&k_raw) = fn_consts.get(rhs)
                    && k_raw >= 0
                    && let Some(&(t_ii, term)) = u8_terms.get(lhs)
                    && can_fuse_u8_term_across(
                        program,
                        func,
                        fa,
                        val_offsets,
                        fn_consts,
                        fused_cmp_dsts,
                        bi,
                        bb,
                        t_ii,
                        ii,
                        term.x_v,
                        fused_skip_insts,
                    )
                {
                    let k_add = k_raw.clamp(0, 16) as u8;
                    let new_k = (term.k as u16 + k_add as u16).min(16) as u8;
                    let new_term = U8PackTerm {
                        x_v: term.x_v,
                        k: new_k,
                        mask8: term.mask8,
                    };
                    fused_skip_insts.insert((bi, t_ii));
                    u8_terms.remove(lhs);
                    fused_u8_shl16.remove(lhs);
                    fused_u8_shl16.insert(*dst, new_term);
                    if count_val_uses(func, *dst) == 1 && !fa.direct_reg_dsts.contains_key(dst) {
                        u8_terms.insert(*dst, (ii, new_term));
                    }
                }
            }
            IrInst::BinOp {
                dst,
                op: IrBinOp::BitOr,
                ty,
                lhs,
                rhs,
                ..
            } if program.type_size(ty) == 2
                && !matches!(ty, IrType::Fixed { .. })
                && *lhs != *rhs =>
            {
                bitor_nodes.insert(*dst, (ii, *lhs, *rhs));
            }
            _ => {}
        }
    }

    let mut used_in_de_chain = vec![false; limit_ii];
    let is_de_safe_span = |start_ii: usize,
                           end_ii: usize,
                           tree_bitors: &BTreeSet<usize>,
                           used: &[bool],
                           skip_set: &HashSet<(usize, usize)>|
     -> bool {
        if used[start_ii..=end_ii].iter().any(|&u| u) {
            return false;
        }
        ((start_ii + 1)..end_ii).all(|m_ii| {
            skip_set.contains(&(bi, m_ii))
                || tree_bitors.contains(&m_ii)
                || inst_preserves_de(
                    program,
                    fa,
                    fn_consts,
                    fused_cmp_dsts,
                    &known_ix_disp,
                    &known_const_or_rom,
                    &bb.insts[m_ii],
                )
        })
    };

    for root_ii in (0..limit_ii).rev() {
        let IrInst::BinOp {
            dst: root_dst,
            op: IrBinOp::BitOr,
            ..
        } = &bb.insts[root_ii]
        else {
            continue;
        };
        if !bitor_nodes.contains_key(root_dst)
            || used_in_de_chain[root_ii]
            || fused_skip_insts.contains(&(bi, root_ii))
            || count_val_uses(func, *root_dst) == 0
        {
            continue;
        }

        // Phase 1: expand maximal DE-safe `BitOr` subtree rooted at `root_ii`.
        let mut tree_bitors: BTreeSet<usize> = BTreeSet::new();
        tree_bitors.insert(root_ii);
        let mut queue: VecDeque<usize> = VecDeque::new();
        queue.push_back(root_ii);
        while let Some(b_ii) = queue.pop_front() {
            let IrInst::BinOp { lhs, rhs, .. } = &bb.insts[b_ii] else {
                continue;
            };
            for &op_v in &[lhs, rhs] {
                if let Some(&(child_ii, _, _)) = bitor_nodes.get(op_v)
                    && child_ii < b_ii
                    && !tree_bitors.contains(&child_ii)
                    && !fused_skip_insts.contains(&(bi, child_ii))
                    && count_val_uses(func, *op_v) == 1
                    && !fa.direct_reg_dsts.contains_key(op_v)
                    && is_de_safe_span(
                        child_ii,
                        root_ii,
                        &tree_bitors,
                        &used_in_de_chain,
                        fused_skip_insts,
                    )
                {
                    tree_bitors.insert(child_ii);
                    queue.push_back(child_ii);
                }
            }
        }

        // Phase 2: classify leaves of `tree_bitors`.
        let mut const_lo = 0u8;
        let mut const_hi = 0u8;
        let mut const_term_skips: Vec<(usize, ValueId)> = Vec::new();
        let mut tree_u8_terms: BTreeMap<usize, (ValueId, U8PackTerm)> = BTreeMap::new();
        let mut other16_leaves: Vec<(usize, ValueId)> = Vec::new();
        let mut span_start = *tree_bitors.iter().next().unwrap_or(&root_ii);

        for &b_ii in &tree_bitors {
            let IrInst::BinOp { lhs, rhs, .. } = &bb.insts[b_ii] else {
                continue;
            };
            for &op_v in &[lhs, rhs] {
                if let Some(&(child_ii, _, _)) = bitor_nodes.get(op_v)
                    && tree_bitors.contains(&child_ii)
                {
                    continue;
                }
                if let Some(&c) = fn_consts.get(op_v) {
                    let w = c as u16;
                    const_lo |= (w & 0xFF) as u8;
                    const_hi |= (w >> 8) as u8;
                } else if let Some(&(term_ii, term)) = u8_terms.get(op_v) {
                    if let Some(&xc) = fn_consts.get(&term.x_v) {
                        let w = if term.k >= 16 {
                            0
                        } else {
                            ((xc as u16) & (term.mask8 as u16)).wrapping_shl(term.k as u32)
                        };
                        const_lo |= (w & 0xFF) as u8;
                        const_hi |= (w >> 8) as u8;
                        const_term_skips.push((term_ii, *op_v));
                    } else if is_de_safe_span(
                        term_ii,
                        root_ii,
                        &tree_bitors,
                        &used_in_de_chain,
                        fused_skip_insts,
                    ) {
                        span_start = span_start.min(term_ii);
                        tree_u8_terms.insert(term_ii, (*op_v, term));
                    } else {
                        other16_leaves.push((b_ii, *op_v));
                    }
                } else {
                    other16_leaves.push((b_ii, *op_v));
                }
            }
        }

        let should_use_de =
            tree_bitors.len() >= 2 || (other16_leaves.is_empty() && !tree_u8_terms.is_empty());
        if !should_use_de {
            continue;
        }

        for i_used in &mut used_in_de_chain[span_start..=root_ii] {
            *i_used = true;
        }
        for (term_ii, term_dst) in const_term_skips {
            fused_skip_insts.insert((bi, term_ii));
            u8_terms.remove(&term_dst);
            fused_u8_shl16.remove(&term_dst);
        }
        for (term_dst, _) in tree_u8_terms.values() {
            u8_terms.remove(term_dst);
            fused_u8_shl16.remove(term_dst);
        }

        other16_leaves.sort_by_key(|&(b_ii, v)| (b_ii, v));
        let first_term_ii = tree_u8_terms.keys().next().copied();
        let mut pre_other: Option<ValueId> = None;
        if let Some(ft_ii) = first_term_ii
            && let Some(pos) = other16_leaves.iter().position(|&(_, ov)| {
                def_ii_in_bb
                    .get(&ov)
                    .copied()
                    .is_none_or(|d_ii| d_ii < ft_ii)
            })
        {
            pre_other = Some(other16_leaves.remove(pos).1);
        }

        let mut bitor_others: HashMap<usize, (ValueId, Option<ValueId>)> = HashMap::new();
        for (b_ii, ov) in other16_leaves {
            bitor_others
                .entry(b_ii)
                .and_modify(|e| e.1 = Some(ov))
                .or_insert((ov, None));
        }

        let (tail_other1, tail_other2) = match bitor_others.remove(&root_ii) {
            Some((v1, v2)) => (Some(v1), v2),
            None => (None, None),
        };

        // Mark internal BitOr nodes without `Other16` leaves as skipped first so we can check
        // whether the very last `U8Term` folds directly into `Finish` at `root_ii`.
        for &b_ii in &tree_bitors {
            if b_ii != root_ii && !bitor_others.contains_key(&b_ii) {
                fused_skip_insts.insert((bi, b_ii));
            }
        }

        let mut tail_u8: Option<U8PackTerm> = None;
        if tail_other1.is_none()
            && let Some(&last_term_ii) = tree_u8_terms.keys().next_back()
            && (pre_other.is_none() || tree_u8_terms.len() >= 2)
            && only_folded_consts_between(
                program,
                func,
                fused_cmp_dsts,
                bi,
                bb,
                last_term_ii,
                root_ii,
                fused_skip_insts,
            )
        {
            let (_, last_term) = tree_u8_terms.remove(&last_term_ii).unwrap();
            fused_skip_insts.insert((bi, last_term_ii));
            tail_u8 = Some(last_term);
        }

        for (idx, (_, (term_dst, term))) in tree_u8_terms.into_iter().enumerate() {
            bitpack_actions.insert(
                term_dst,
                BitPackAction::U8Term {
                    pre_other: if idx == 0 { pre_other.take() } else { None },
                    term,
                },
            );
        }
        for (b_ii, (v1, v2)) in bitor_others {
            if let Some(b_dst) = bb.insts[b_ii].dst() {
                bitpack_actions.insert(b_dst, BitPackAction::Other16 { val: v1, val2: v2 });
            }
        }
        bitpack_actions.insert(
            *root_dst,
            BitPackAction::Finish {
                tail_u8,
                tail_other1,
                tail_other2,
                const_lo,
                const_hi,
            },
        );
    }

    // Fallback for remaining single `BitOr(other, u8_term)` not covered by a `DE` chain.
    for (ii, inst) in bb.insts[..limit_ii].iter().enumerate() {
        if used_in_de_chain[ii] || fused_skip_insts.contains(&(bi, ii)) {
            continue;
        }
        if let IrInst::BinOp {
            dst,
            op: IrBinOp::BitOr,
            ty,
            lhs,
            rhs,
            ..
        } = inst
            && program.type_size(ty) == 2
            && !matches!(ty, IrType::Fixed { .. })
            && *lhs != *rhs
        {
            for &(side, other) in &[(*rhs, *lhs), (*lhs, *rhs)] {
                if let Some(&(term_ii, term)) = u8_terms.get(&side)
                    && can_fuse_u8_term_across(
                        program,
                        func,
                        fa,
                        val_offsets,
                        fn_consts,
                        fused_cmp_dsts,
                        bi,
                        bb,
                        term_ii,
                        ii,
                        term.x_v,
                        fused_skip_insts,
                    )
                {
                    fused_skip_insts.insert((bi, term_ii));
                    u8_terms.remove(&side);
                    fused_u8_shl16.remove(&side);
                    fused_bitor_u8_term.insert(*dst, (other, term));
                    break;
                }
            }
        }
    }
}

/// Live-out annotation for an internal function `ret`: the WPO-ABI return registers plus `B`/`C`,
/// which IPRA callers may keep live across the call, plus `D`/`E` when IPRA treats this function
/// as preserving them (callers then skip `push de`, so later passes must not clobber them either).
/// Consumed by peephole and LIR liveness analysis.
fn ret_live_annot(
    ret_sz: u16,
    clobbers: crate::regalloc::RegMask,
) -> Option<Vec<crate::lir::Reg8>> {
    use crate::regalloc::RegMask;
    let mut regs: Vec<&str> = vec!["b", "c"];
    match ret_sz {
        0 => {}
        1 => regs.push("a"),
        2 => regs.extend(["h", "l"]),
        _ => regs.extend(["d", "e", "h", "l"]),
    }
    if !clobbers.contains(RegMask::D) {
        regs.push("d");
    }
    if !clobbers.contains(RegMask::E) {
        regs.push("e");
    }
    regs.sort_unstable();
    regs.dedup();
    Some(
        regs.into_iter()
            .map(|r| crate::lir::Reg8::parse(r).unwrap())
            .collect(),
    )
}

/// Whether local slot `target` is ever read or address-taken in `func`.
fn slot_is_read(func: &IrFunction, target: SlotId) -> bool {
    func.blocks.iter().any(|bb| {
        bb.insts.iter().any(|i| {
            matches!(
                i,
                IrInst::LoadLocal { slot, .. } | IrInst::AddrLocal { slot, .. }
                    if *slot == target
            )
        })
    })
}

/// Whether param 0 is read exactly once, in the entry block, so it is still in `A` there
/// unless the prologue clobbers it.
fn p0_read_once_at_entry(func: &IrFunction) -> bool {
    let reads = |insts: &[IrInst]| {
        insts
            .iter()
            .filter(|i| {
                matches!(
                    i,
                    IrInst::LoadLocal { slot: 0, .. } | IrInst::AddrLocal { slot: 0, .. }
                )
            })
            .count()
    };
    let entry = func.blocks.first().map_or(0, |b| reads(&b.insts));
    entry == 1 && func.blocks.iter().map(|b| reads(&b.insts)).sum::<usize>() == 1
}
