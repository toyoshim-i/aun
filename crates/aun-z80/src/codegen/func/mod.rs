mod bit_rmw;
mod body;
mod clamp;
mod prepass;
mod rot1;

pub(crate) use prepass::detect_countdown_latch;
use prepass::*;

use super::{BitPackAction, EmitCtx, EmitGlobalEnv, RuntimeNeeds, U8PackTerm, fmt_uchiguri_mem};
use crate::analysis::{count_val_uses, is_signed_ty, z80_sym};
use crate::lir::builder as b;
use crate::lir::{LirEmission, LirInst, Reg8, Reg16};
use crate::regalloc::{RegLoc, RegMask};
use aun_ir::*;
use std::collections::{BTreeSet, HashMap, HashSet};

/// Resolved prologue/epilogue save plan for a Z80 `#[interrupt]` handler.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct IsrFramePlan {
    pub(crate) using_shadow: bool,
    pub(crate) save_ix: bool,
    pub(crate) save_iy: bool,
    pub(crate) save_shadow_af: bool,
    pub(crate) save_shadow_bc: bool,
    pub(crate) save_shadow_de: bool,
    pub(crate) save_shadow_hl: bool,
}

impl IsrFramePlan {
    pub(crate) fn compute(
        func: &IrFunction,
        fn_clobber_mask: RegMask,
        uses_ix_hint: bool,
        uses_iy_hint: bool,
        may_interrupt_shadow: bool,
    ) -> Result<Self, String> {
        if func.isr_using == Some(aun_ir::ISR_USING_SHADOW) {
            if fn_clobber_mask.intersects(RegMask::SHADOW_ALL) {
                return Err(format!(
                    "`#[interrupt(..., using(shadow))]` handler `{}` (or its callees) clobbers shadow registers, which hold the interrupted context's main registers; add explicit `clobbers(...)` on any `extern \"asm\"` or `asm!` that preserves shadow registers",
                    func.name
                ));
            }
            Ok(Self {
                using_shadow: true,
                save_ix: fn_clobber_mask.intersects(RegMask::IX) || uses_ix_hint,
                save_iy: fn_clobber_mask.intersects(RegMask::IY) || uses_iy_hint,
                ..Default::default()
            })
        } else {
            Ok(Self {
                using_shadow: false,
                save_ix: true,
                save_iy: true,
                save_shadow_af: may_interrupt_shadow
                    && fn_clobber_mask.intersects(RegMask::SHADOW_AF),
                save_shadow_bc: may_interrupt_shadow && fn_clobber_mask.intersects(RegMask::BC_ALT),
                save_shadow_de: may_interrupt_shadow && fn_clobber_mask.intersects(RegMask::DE_ALT),
                save_shadow_hl: may_interrupt_shadow && fn_clobber_mask.intersects(RegMask::HL_ALT),
            })
        }
    }

    pub(crate) fn emit_prologue(self, asm: &mut LirEmission) {
        if self.using_shadow {
            asm.emit_instruction(LirInst::ExAf).unwrap();
            asm.emit_instruction(LirInst::Exx).unwrap();
            if self.save_ix {
                emit_inst!(asm, Push, b::r16(Reg16::IX)).unwrap();
            }
            if self.save_iy {
                emit_inst!(asm, Push, b::r16(Reg16::IY)).unwrap();
            }
            return;
        }
        // Preserve main registers + IY (even when only a transitive callee or runtime helper writes it).
        emit_inst!(asm, Push, b::r16(Reg16::AF)).unwrap();
        emit_inst!(asm, Push, b::r16(Reg16::BC)).unwrap();
        emit_inst!(asm, Push, b::r16(Reg16::DE)).unwrap();
        emit_inst!(asm, Push, b::r16(Reg16::HL)).unwrap();
        emit_inst!(asm, Push, b::r16(Reg16::IX)).unwrap();
        emit_inst!(asm, Push, b::r16(Reg16::IY)).unwrap();
        if self.save_shadow_af {
            asm.emit_instruction(LirInst::ExAf).unwrap();
            emit_inst!(asm, Push, b::r16(Reg16::AF)).unwrap();
            asm.emit_instruction(LirInst::ExAf).unwrap();
        }
        if self.save_shadow_bc || self.save_shadow_de || self.save_shadow_hl {
            asm.emit_instruction(LirInst::Exx).unwrap();
            if self.save_shadow_bc {
                emit_inst!(asm, Push, b::r16(Reg16::BC)).unwrap();
            }
            if self.save_shadow_de {
                emit_inst!(asm, Push, b::r16(Reg16::DE)).unwrap();
            }
            if self.save_shadow_hl {
                emit_inst!(asm, Push, b::r16(Reg16::HL)).unwrap();
            }
            asm.emit_instruction(LirInst::Exx).unwrap();
        }
    }

    pub(crate) fn emit_epilogue(self, asm: &mut LirEmission) {
        if self.using_shadow {
            if self.save_iy {
                emit_inst!(asm, Pop, b::r16(Reg16::IY)).unwrap();
            }
            if self.save_ix {
                emit_inst!(asm, Pop, b::r16(Reg16::IX)).unwrap();
            }
            asm.emit_instruction(LirInst::Exx).unwrap();
            asm.emit_instruction(LirInst::ExAf).unwrap();
            return;
        }
        if self.save_shadow_bc || self.save_shadow_de || self.save_shadow_hl {
            asm.emit_instruction(LirInst::Exx).unwrap();
            if self.save_shadow_hl {
                emit_inst!(asm, Pop, b::r16(Reg16::HL)).unwrap();
            }
            if self.save_shadow_de {
                emit_inst!(asm, Pop, b::r16(Reg16::DE)).unwrap();
            }
            if self.save_shadow_bc {
                emit_inst!(asm, Pop, b::r16(Reg16::BC)).unwrap();
            }
            asm.emit_instruction(LirInst::Exx).unwrap();
        }
        if self.save_shadow_af {
            asm.emit_instruction(LirInst::ExAf).unwrap();
            emit_inst!(asm, Pop, b::r16(Reg16::AF)).unwrap();
            asm.emit_instruction(LirInst::ExAf).unwrap();
        }
        emit_inst!(asm, Pop, b::r16(Reg16::IY)).unwrap();
        emit_inst!(asm, Pop, b::r16(Reg16::IX)).unwrap();
        emit_inst!(asm, Pop, b::r16(Reg16::HL)).unwrap();
        emit_inst!(asm, Pop, b::r16(Reg16::DE)).unwrap();
        emit_inst!(asm, Pop, b::r16(Reg16::BC)).unwrap();
        emit_inst!(asm, Pop, b::r16(Reg16::AF)).unwrap();
    }
}

pub(super) fn emit_function(
    env: &EmitGlobalEnv<'_>,
    func: &IrFunction,
    runtime_needs: &mut RuntimeNeeds,
    asm: &mut LirEmission,
) -> Result<(), String> {
    let program = env.program;
    let analysis = env.analysis;
    let layout = env.layout;
    if let Some(compiled) = analysis.vmir_fns.get(&func.id) {
        runtime_needs.record_vmir_fn(&compiled.vmir);
        let isr_frame = if func.interrupt_source.is_some() {
            let features = crate::features::Z80FeatureSet::resolve(program, &env.opts)?;
            let fn_clobber_mask = analysis
                .fn_clobbers
                .get(func.id as usize)
                .copied()
                .unwrap_or(compiled.clobber_mask);
            Some(IsrFramePlan::compute(
                func,
                fn_clobber_mask,
                false,
                false,
                features.any_fn_allows_shadow(program),
            )?)
        } else {
            None
        };
        let ovl_ctx = crate::vmir::lower::VmirOverlayCtx {
            plan: env.plan,
            resolved_overlay_syms: env.resolved_overlay_syms,
            pass1_placeholders: env.pass1_placeholders,
        };
        let emit_ctx = crate::vmir::lower::VmirEmitCtx {
            overlay: Some(&ovl_ctx),
            isr_frame,
            shared_muls: Some(env.shared_muls),
        };
        return crate::vmir::lower::emit_vmir_compiled_fn_with_ctx(
            program, compiled, layout, &emit_ctx, asm,
        );
    }
    let scratch_base = layout
        .fn_scratch_bases
        .get(&func.id)
        .copied()
        .unwrap_or(layout.ram_end);

    let fname = z80_sym(&func.name);
    asm.emit_item(crate::lir::LirItem::Blank).unwrap();
    asm.emit_item(crate::lir::LirItem::Label(fname.to_string()))
        .unwrap();
    // IPRA clobber set callers rely on (registers outside it must survive this function).
    let fn_clobber_mask = analysis
        .fn_clobbers
        .get(func.id as usize)
        .copied()
        .unwrap_or(crate::regalloc::RegMask::BC.union(crate::regalloc::RegMask::DE));

    let fa = &analysis.fns[func.id as usize];
    let isr_frame = if func.interrupt_source.is_some() {
        let features = crate::features::Z80FeatureSet::resolve(program, &env.opts)?;
        let plan = IsrFramePlan::compute(
            func,
            fn_clobber_mask,
            fa.uses_ix(),
            fa.uses_iy(),
            features.any_fn_allows_shadow(program),
        )?;
        plan.emit_prologue(asm);
        plan
    } else {
        IsrFramePlan::default()
    };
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
    if env.opts.release
        && !env.opts.check_overflow
        && !func.is_pub
        && func.interrupt_source.is_none()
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
        if let Some((subtract, rest)) = func
            .name
            .strip_prefix("__aun_bcd_add_")
            .map(|r| (false, r))
            .or_else(|| func.name.strip_prefix("__aun_bcd_sub_").map(|r| (true, r)))
            && let Some((d_str, mode_str)) = rest.split_once('_')
            && let Ok(digits) = d_str.parse::<u8>()
            && (1..=16).contains(&digits)
            && matches!(mode_str, "sat" | "wrap" | "checked")
            && func.param_count == 4
            && fa.ix_param_slot.is_none()
            && func.locals[..3]
                .iter()
                .all(|l| l.ty == IrType::Int(IntType::U16))
        {
            let load_de_from = if fa.uses_reg_param1 {
                None
            } else {
                let p1_addr = layout.slot_addrs[&(func.id, func.locals[1].id)];
                Some(fmt_uchiguri_mem(layout.ram_base, p1_addr))
            };
            let load_bc_from = if fa.uses_reg_param2 {
                None
            } else {
                let p2_addr = layout.slot_addrs[&(func.id, func.locals[2].id)];
                Some(fmt_uchiguri_mem(layout.ram_base, p2_addr))
            };
            super::bcd::emit_bcd_add_sub_fast(
                asm,
                &fname,
                digits,
                subtract,
                mode_str == "sat",
                load_de_from,
                load_bc_from,
            );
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
    let has_fixed_stack_params = !func.fixed_abi_stack_params.is_empty();
    if has_fixed_stack_params {
        let stack_params = &func.fixed_abi_stack_params;
        // #699: Unpack any incoming register params (`0` in A/HL/DEHL, `1` in E/DE) into their
        // Uchiguri slots first so AF/BC/DE/HL are all free to pop the callee-cleanup stack args
        // without clobbering IX or IY.
        if func.param_count > 0
            && !stack_params.contains(&0)
            && slot_is_read(func, 0)
            && let Some(&p0_addr) = layout.slot_addrs.get(&(func.id, func.locals[0].id))
        {
            let m0 = fmt_uchiguri_mem(layout.ram_base, p0_addr);
            match program.type_size(&func.locals[0].ty) {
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
        if fa.uses_reg_param1
            && func.param_count > 1
            && !stack_params.contains(&1)
            && slot_is_read(func, 1)
            && let Some(&p1_addr) = layout.slot_addrs.get(&(func.id, func.locals[1].id))
        {
            let m1 = fmt_uchiguri_mem(layout.ram_base, p1_addr);
            match program.type_size(&func.locals[1].ty) {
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
        // Pop return address into HL, pop each stack arg (left-to-right, matching right-to-left
        // caller push) into its Uchiguri slot, then push the return address back.
        emit_inst!(asm, Pop, b::r16(Reg16::HL)).unwrap();
        let mut si = 0usize;
        while si < stack_params.len() {
            let p_idx = stack_params[si];
            let p = &func.locals[p_idx];
            let sz = program.type_size(&p.ty);
            let addr = layout.slot_addrs.get(&(func.id, p.id)).copied();
            if sz == 4 {
                emit_inst!(asm, Pop, b::r16(Reg16::BC)).unwrap();
                if let Some(a) = addr {
                    let m_lo = fmt_uchiguri_mem(layout.ram_base, a);
                    emit_inst!(asm, Ld, b::arg(&m_lo), b::r16(Reg16::BC)).unwrap();
                }
                emit_inst!(asm, Pop, b::r16(Reg16::BC)).unwrap();
                if let Some(a) = addr {
                    let m_hi = fmt_uchiguri_mem(layout.ram_base, a.wrapping_add(2));
                    emit_inst!(asm, Ld, b::arg(&m_hi), b::r16(Reg16::BC)).unwrap();
                }
                si += 1;
            } else if sz == 2 {
                emit_inst!(asm, Pop, b::r16(Reg16::BC)).unwrap();
                if let Some(a) = addr {
                    let m = fmt_uchiguri_mem(layout.ram_base, a);
                    emit_inst!(asm, Ld, b::arg(&m), b::r16(Reg16::BC)).unwrap();
                }
                si += 1;
            } else if si + 1 < stack_params.len()
                && program.type_size(&func.locals[stack_params[si + 1]].ty) == 1
            {
                let next_p = &func.locals[stack_params[si + 1]];
                let next_addr = layout.slot_addrs.get(&(func.id, next_p.id)).copied();
                emit_inst!(asm, Pop, b::r16(Reg16::BC)).unwrap();
                if let Some(a0) = addr {
                    let m0 = fmt_uchiguri_mem(layout.ram_base, a0);
                    emit_inst!(asm, Ld, b::r8(Reg8::A), b::r8(Reg8::C)).unwrap();
                    emit_inst!(asm, Ld, b::arg(&m0), b::r8(Reg8::A)).unwrap();
                }
                if let Some(a1) = next_addr {
                    let m1 = fmt_uchiguri_mem(layout.ram_base, a1);
                    emit_inst!(asm, Ld, b::r8(Reg8::A), b::r8(Reg8::B)).unwrap();
                    emit_inst!(asm, Ld, b::arg(&m1), b::r8(Reg8::A)).unwrap();
                }
                si += 2;
            } else {
                emit_inst!(asm, Pop, b::r16(Reg16::BC)).unwrap();
                emit_inst!(asm, Dec, b::r16(Reg16::SP)).unwrap();
                if let Some(a0) = addr {
                    let m0 = fmt_uchiguri_mem(layout.ram_base, a0);
                    emit_inst!(asm, Ld, b::r8(Reg8::A), b::r8(Reg8::C)).unwrap();
                    emit_inst!(asm, Ld, b::arg(&m0), b::r8(Reg8::A)).unwrap();
                }
                si += 1;
            }
        }
        emit_inst!(asm, Push, b::r16(Reg16::HL)).unwrap();
    }
    if ix_param_slot.is_none() && body_save_ix {
        emit_inst!(asm, Push, b::r16(Reg16::IX)).unwrap();
    }
    let mut fused_skip_insts: HashSet<(usize, usize)> = HashSet::new();

    // Pre-collect same-block fused `p = p + k` pointer step updates for `ix_local_slot` / `iy_stepped_slot`.
    let mut fused_ix_step: HashMap<ValueId, i16> = HashMap::new();
    for cslot in fa.ix_local_slots().chain(fa.iy_stepped_slots()) {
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
                        op: op @ (IrBinOp::Add | IrBinOp::Sub),
                        mode,
                        ty,
                        lhs,
                        rhs,
                        ..
                    } if *mode != ArithMode::Saturating
                        && program.type_size(ty) == 2
                        && count_val_uses(func, *dst) == 1 =>
                    {
                        let step_k = match op {
                            IrBinOp::Add => {
                                if blk_ix_loads.contains(lhs)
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
                                }
                            }
                            IrBinOp::Sub => {
                                if blk_ix_loads.contains(lhs)
                                    && let Some(&k) = blk_consts.get(rhs)
                                    && (-32767..=32768).contains(&k)
                                {
                                    Some((-k) as i16)
                                } else {
                                    None
                                }
                            }
                            _ => None,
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
    let countdown_branches: Vec<Option<body::CountdownBranch>> = func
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
                                RegLoc::BC | RegLoc::DE => {
                                    sz == 2 && (-2..=2).contains(&k) && k != 0
                                }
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
                | IrInst::InlineAsm(_) => {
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
        let preserve_p1 = (fa.uses_reg_param1 && (idx_slot != 1 || !ise.hoist_param_dead_in_body))
            || extra_uses_d;
        let preserve_p2 = (fa.uses_reg_param2 && (idx_slot != 2 || !ise.hoist_param_dead_in_body))
            || extra_uses_b;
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
    let iy_param_slot = fa.iy_param_slot;
    let save_iy = fa.uses_iy();
    let mut ix_saved = ix_param_slot.is_none() && body_save_ix;
    let mut iy_saved = false;
    let mut p0_unpacked = false;
    // Whether storing params 1 and 3.. leaves `A` alone.
    let rest_of_prologue_keeps_a = (!fa.uses_reg_param1
        || !p1_read
        || ix_param_slot == Some(1)
        || iy_param_slot == Some(1)
        || fa.reg_alloc.slot_reg(1).is_some()
        || fa.entry_direct_params.contains_key(&1)
        || program.type_size(&func.locals[1].ty) != 1)
        && fa.extra_reg_params.iter().all(|&(p, _)| {
            !slot_is_read(func, p as SlotId)
                || fa.reg_alloc.slot_reg(p as SlotId).is_some()
                || fa.entry_direct_params.contains_key(&(p as SlotId))
        });

    // Save `IX` (if needed) then `IY` and load `iy_param_slot` before unpacking other params so
    // stack order stays `push ix; push iy` (matching epilogue `pop iy; pop ix`) and no incoming
    // register (`HL`/`DE`/`BC`) is clobbered before being transferred to `IY` (#547).
    if let Some(iy_p) = iy_param_slot {
        if ix_param_slot.is_some() && !fa.ix_in_reg && save_ix && !ix_saved {
            emit_inst!(asm, Push, b::r16(Reg16::IX)).unwrap();
            ix_saved = true;
        }
        if save_iy {
            emit_inst!(asm, Push, b::r16(Reg16::IY)).unwrap();
            iy_saved = true;
        }
        if iy_p == 0 {
            emit_inst!(asm, Push, b::r16(Reg16::HL)).unwrap();
            emit_inst!(asm, Pop, b::r16(Reg16::IY)).unwrap();
        } else if iy_p == 1 && fa.uses_reg_param1 {
            emit_inst!(asm, Push, b::r16(Reg16::DE)).unwrap();
            emit_inst!(asm, Pop, b::r16(Reg16::IY)).unwrap();
        } else if iy_p == 2 && fa.uses_reg_param2 {
            emit_inst!(asm, Push, b::r16(Reg16::BC)).unwrap();
            emit_inst!(asm, Pop, b::r16(Reg16::IY)).unwrap();
        } else {
            let m_iy = fmt_uchiguri_mem(layout.ram_base, layout.slot_addrs[&(func.id, iy_p)]);
            emit_inst!(asm, Ld, b::r16(Reg16::IY), b::arg(&m_iy)).unwrap();
        }
    }

    // Entry: 1st param passed in A/HL (or IX); 2nd in E/DE (or IX); 3rd in C/BC (when `uses_reg_param2`);
    // remaining params live in Uchiguri parameter slots. Unpack p2 first when needed so p0/p1 don't clobber `C`/`BC`.
    if fa.uses_reg_param2
        && fast_skip_slot != Some(2)
        && iy_param_slot != Some(2)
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
                if let Some(&p2_addr) = layout.slot_addrs.get(&(func.id, p2.id)) {
                    let m2 = fmt_uchiguri_mem(layout.ram_base, p2_addr);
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
                                    if let Some(&p0_addr) =
                                        layout.slot_addrs.get(&(func.id, func.locals[0].id))
                                    {
                                        let m0 = fmt_uchiguri_mem(layout.ram_base, p0_addr);
                                        emit_inst!(asm, Ld, b::arg(&m0), b::r8(Reg8::A)).unwrap();
                                    }
                                }
                                _ => {}
                            }
                            p0_unpacked = true;
                            emit_inst!(asm, Ld, b::r8(Reg8::A), b::r8(Reg8::C)).unwrap();
                            emit_inst!(asm, Ld, b::arg(&m2), b::r8(Reg8::A)).unwrap();
                        } else {
                            // Keep param 0 in `A` for a register it moves to (directly or through
                            // an entry copy); `HL` is free when param 0 is one byte.
                            let i2 = super::fmt_uchiguri_imm(layout.ram_base, p2_addr);
                            emit_inst!(asm, Ld, b::r16(Reg16::HL), b::arg(&i2)).unwrap();
                            emit_inst!(asm, Ld, b::mem(b::r16(Reg16::HL)), b::r8(Reg8::C)).unwrap();
                        }
                    }
                }
            }
        }
    }
    let mut entry_hl_ptr: Option<(super::HlBase, i32)> = None;
    if func.param_count > 0
        && !has_fixed_stack_params
        && fast_skip_slot != Some(0)
        && iy_param_slot != Some(0)
        && !p0_unpacked
        && !fa.entry_direct_params.contains_key(&0)
        && (p0_read || ix_param_slot == Some(0))
    {
        let p0 = &func.locals[0];
        if ix_param_slot == Some(0) {
            if !fa.ix_in_reg {
                if save_ix && !ix_saved {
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
                    entry_hl_ptr = Some((super::HlBase::BcReg, 0));
                }
                crate::regalloc::RegLoc::DE => {
                    emit_inst!(asm, Ld, b::r8(Reg8::D), b::r8(Reg8::H)).unwrap();
                    emit_inst!(asm, Ld, b::r8(Reg8::E), b::r8(Reg8::L)).unwrap();
                }
            }
        } else if let Some(&p0_addr) = layout.slot_addrs.get(&(func.id, p0.id)) {
            let m0 = fmt_uchiguri_mem(layout.ram_base, p0_addr);
            match program.type_size(&p0.ty) {
                1 => {
                    emit_inst!(asm, Ld, b::arg(&m0), b::r8(Reg8::A)).unwrap();
                }
                2 => {
                    emit_inst!(asm, Ld, b::arg(&m0), b::r16(Reg16::HL)).unwrap();
                    entry_hl_ptr = Some((super::HlBase::RamPtr(p0_addr), 0));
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
        && !has_fixed_stack_params
        && fast_skip_slot != Some(1)
        && iy_param_slot != Some(1)
        && !fa.entry_direct_params.contains_key(&1)
        && (p1_read || ix_param_slot == Some(1))
    {
        let p1 = &func.locals[1];
        if ix_param_slot == Some(1) {
            if !fa.ix_in_reg {
                if save_ix && !ix_saved {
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
        } else if let Some(&p1_addr) = layout.slot_addrs.get(&(func.id, p1.id)) {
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
    // Extra params arrive in `B` / `D`. Those allocated to a different register are copied
    // directly (`ld dst, src`, preserving `A`); remaining ones spill to their RAM slots now
    // that `A` has been consumed.
    for &(p, reg) in &fa.extra_reg_params {
        if slot_is_read(func, p as SlotId)
            && fa.reg_alloc.slot_reg(p as SlotId) != Some(reg)
            && !fa.entry_direct_params.contains_key(&(p as SlotId))
        {
            if let Some(dst_reg) = fa.reg_alloc.slot_reg(p as SlotId) {
                emit_inst!(
                    asm,
                    Ld,
                    b::arg(&dst_reg.reg8_name()),
                    b::arg(&reg.reg8_name())
                )
                .unwrap();
            } else {
                let local = &func.locals[p];
                let mem =
                    fmt_uchiguri_mem(layout.ram_base, layout.slot_addrs[&(func.id, local.id)]);
                emit_inst!(asm, Ld, b::r8(Reg8::A), b::arg(&reg.reg8_name())).unwrap();
                emit_inst!(asm, Ld, b::arg(&mem), b::r8(Reg8::A)).unwrap();
            }
        }
    }
    if save_iy && !iy_saved {
        emit_inst!(asm, Push, b::r16(Reg16::IY)).unwrap();
    }
    if let Some((gid, base_off)) = fa.ix_static_base {
        let g = &program.globals[gid as usize];
        let gaddr = layout.global_addrs[&gid].wrapping_add(base_off);
        let is_u = g.fixed_addr.is_none() && g.space.is_none();
        let imm = if is_u {
            super::fmt_uchiguri_imm(layout.ram_base, gaddr)
        } else {
            b::imm(gaddr)
        };
        emit_inst!(asm, Ld, b::r16(Reg16::IX), b::arg(&imm)).unwrap();
    }

    if hoisted_static_ix
        && !use_fast_entry
        && let Some(ise) = fa.ix_static_elem.as_ref()
        && let Some(idx_slot) = ise.hoist_param
    {
        entry_hl_ptr = None;
        let preserve_de = (0..func.param_count as SlotId).any(|p| {
            slot_is_read(func, p)
                && fa
                    .reg_alloc
                    .slot_reg(p)
                    .is_some_and(|r| crate::regalloc::RegMask::DE.intersects(r.mask()))
        });
        if preserve_de {
            emit_inst!(asm, Push, b::r16(Reg16::DE)).unwrap();
        }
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
        if preserve_de {
            emit_inst!(asm, Pop, b::r16(Reg16::DE)).unwrap();
        }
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
                    | IrInst::InlineAsm(_) => {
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

    // Pre-collect same-block fused `FixedInt(2, 6)` / `BinOp(Shr, 2, const k)` -> `Cast(2 -> 1, non-Bool)`:
    // - `k in 5..=7`: `add hl, hl` x `(8 - k); ld a, h` (no high-byte sign extension or 16-bit spill, #558)
    // - `k == 8`: high-byte extraction (`ld a, (src+1)`)
    // - `k in 9..=11` or `15`: high-byte extraction + 8-bit shift (`sra`/`srl` or `add a,a; sbc a,a`)
    let mut fused_shr_u8: HashMap<ValueId, (ValueId, u8, bool)> = HashMap::new();
    let mut fused_hi8_u8: HashMap<ValueId, ValueId> = HashMap::new();
    // Pre-collect same-block widened u8 floor average `(((a as u16) +% (b as u16)) >> 1u16) as u8`
    // -> `add a, b; rra` (preserving the 9th bit in Carry, #762).
    let mut fused_u8_avg: HashMap<ValueId, (ValueId, ValueId)> = HashMap::new();
    let rot1_fusions =
        rot1::detect_rot1_fusions(func, fa, &fn_consts, fused_cmp_dsts, &mut fused_skip_insts);
    let fused_rot1_u8 = rot1_fusions.rot1_u8;
    let fused_rot1_carry_branch = rot1_fusions.carry_branch;
    for (bi, bb) in func.blocks.iter().enumerate() {
        let mut blk_shr_k: HashMap<ValueId, (usize, ValueId, u8, bool)> = HashMap::new();
        let mut blk_shr8: HashMap<ValueId, (usize, ValueId)> = HashMap::new();
        let mut blk_u8_to_u16: HashMap<ValueId, (usize, ValueId)> = HashMap::new();
        let mut blk_u16_add: HashMap<ValueId, (usize, usize, usize, ValueId, ValueId)> =
            HashMap::new();
        let mut blk_u16_shr1: HashMap<ValueId, (usize, usize, usize, usize, ValueId, ValueId)> =
            HashMap::new();
        for (ii, inst) in bb.insts.iter().enumerate() {
            if fused_skip_insts.contains(&(bi, ii)) {
                continue;
            }
            match inst {
                IrInst::Cast {
                    dst,
                    val,
                    from_ty: IrType::Int(IntType::U8),
                    to_ty: IrType::Int(IntType::U16),
                } => {
                    blk_u8_to_u16.insert(*dst, (ii, *val));
                }
                IrInst::BinOp {
                    dst,
                    op: IrBinOp::Add,
                    mode: ArithMode::Wrapping,
                    ty: IrType::Int(IntType::U16),
                    lhs,
                    rhs,
                    ..
                } if count_val_uses(func, *dst) == 1 => {
                    if let (Some(&(ia, a)), Some(&(ib, b))) =
                        (blk_u8_to_u16.get(lhs), blk_u8_to_u16.get(rhs))
                    {
                        let uses_ok = if lhs == rhs {
                            count_val_uses(func, *lhs) == 2
                        } else {
                            count_val_uses(func, *lhs) == 1 && count_val_uses(func, *rhs) == 1
                        };
                        if uses_ok {
                            blk_u16_add.insert(*dst, (ia, ib, ii, a, b));
                        }
                    }
                }
                IrInst::FixedInt {
                    dst,
                    val,
                    base,
                    frac_bits: 6,
                } if base.byte_size() == 2 && count_val_uses(func, *dst) == 1 => {
                    blk_shr_k.insert(*dst, (ii, *val, 6, false));
                }
                IrInst::BinOp {
                    dst,
                    op: IrBinOp::Shr,
                    ty,
                    lhs,
                    rhs,
                    ..
                } if program.type_size(ty) == 2
                    && !matches!(ty, IrType::Fixed { .. })
                    && count_val_uses(func, *dst) == 1 =>
                {
                    if let Some(&k) = fn_consts.get(rhs) {
                        if k == 1
                            && *ty == IrType::Int(IntType::U16)
                            && let Some(&(ia, ib, add_ii, a, b)) = blk_u16_add.get(lhs)
                        {
                            blk_u16_shr1.insert(*dst, (ia, ib, add_ii, ii, a, b));
                        } else if k == 8 {
                            blk_shr8.insert(*dst, (ii, *lhs));
                        } else if matches!(k, 4..=7 | 9..=11 | 15) {
                            blk_shr_k.insert(*dst, (ii, *lhs, k as u8, is_signed_ty(ty)));
                        }
                    }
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
                    if *from_ty == IrType::Int(IntType::U16)
                        && *to_ty == IrType::Int(IntType::U8)
                        && let Some(&(ia, ib, add_ii, sh_ii, a, b)) = blk_u16_shr1.get(val)
                        && {
                            let start = ia.min(ib);
                            bb.insts[start + 1..ii]
                                .iter()
                                .enumerate()
                                .all(|(off, mid)| {
                                    let mid_ii = start + 1 + off;
                                    mid_ii == ia
                                        || mid_ii == ib
                                        || mid_ii == add_ii
                                        || mid_ii == sh_ii
                                        || fused_skip_insts.contains(&(bi, mid_ii))
                                        || matches!(
                                            mid,
                                            IrInst::ConstInt { .. }
                                                | IrInst::ConstBool { .. }
                                                | IrInst::LoadLocal { .. }
                                        )
                                })
                        }
                    {
                        fused_skip_insts.insert((bi, ia));
                        fused_skip_insts.insert((bi, ib));
                        fused_skip_insts.insert((bi, add_ii));
                        fused_skip_insts.insert((bi, sh_ii));
                        fused_u8_avg.insert(*dst, (a, b));
                    } else if let Some(&(sh_ii, src_v, k, signed)) = blk_shr_k.get(val)
                        && only_folded_consts_between(
                            program,
                            func,
                            fused_cmp_dsts,
                            bi,
                            bb,
                            sh_ii,
                            ii,
                            &fused_skip_insts,
                        )
                    {
                        fused_skip_insts.insert((bi, sh_ii));
                        fused_shr_u8.insert(*dst, (src_v, k, signed));
                    } else if let Some(&(sh_ii, src_v)) = blk_shr8.get(val)
                        && only_folded_consts_between(
                            program,
                            func,
                            fused_cmp_dsts,
                            bi,
                            bb,
                            sh_ii,
                            ii,
                            &fused_skip_insts,
                        )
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
                | IrInst::InlineAsm(_) => {
                    blk_shr_k.clear();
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
    let mut fused_byte_pack: HashMap<ValueId, (ValueId, ValueId)> = HashMap::new();
    let mut bitpack_actions: HashMap<ValueId, BitPackAction> = HashMap::new();
    for (bi, bb) in func.blocks.iter().enumerate() {
        let limit_ii =
            countdown_branches[bi].map_or(bb.insts.len(), |(skip_from, _, _, _, _)| skip_from);
        collect_bb_bitpack_plans(
            program,
            func,
            fa,
            val_offsets,
            &fn_consts,
            fused_cmp_dsts,
            &addr_taken_locals,
            &countdown_branches,
            bi,
            bb,
            limit_ii,
            &mut fused_skip_insts,
            &mut fused_u8_shl16,
            &mut fused_bitor_u8_term,
            &mut fused_byte_pack,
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
                        ty: ty1 @ (IrType::Int(IntType::U32) | IrType::Int(IntType::U16)),
                        lhs: l1,
                        rhs: r1,
                        ..
                    },
                    IrInst::BinOp {
                        dst: d2,
                        op: op2 @ (IrBinOp::Div | IrBinOp::Rem),
                        ty: ty2,
                        lhs: l2,
                        rhs: r2,
                        ..
                    },
                ) = (&bb.insts[ii], &bb.insts[ii + 1])
                && op1 != op2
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

    // Pre-collect same-block signed 16-bit sign-difference comparisons:
    // `(d0 < 0) != (d1 < 0)` / `(d0 < 0) == (d1 < 0)` / `(d0 < 0) ^ (d1 < 0)` (and `>= 0` variants)
    // so codegen lowers them directly to `ld a, hi(d0); xor hi(d1); add a, a` (#548).
    let mut fused_sign_diff_cmp: HashMap<ValueId, (ValueId, ValueId, bool)> = HashMap::new();
    for (bi, bb) in func.blocks.iter().enumerate() {
        let mut blk_sign_tests: HashMap<ValueId, (usize, ValueId, bool)> = HashMap::new();
        for (ii, inst) in bb.insts.iter().enumerate() {
            if fused_skip_insts.contains(&(bi, ii)) {
                continue;
            }
            match inst {
                IrInst::BinOp {
                    dst,
                    op,
                    ty,
                    lhs,
                    rhs,
                    ..
                } if program.type_size(ty) == 2
                    && is_signed_ty(ty)
                    && count_val_uses(func, *dst) == 1 =>
                {
                    let sign_test = if fn_consts.get(rhs) == Some(&0) {
                        match op {
                            IrBinOp::Lt => Some((*lhs, true)),
                            IrBinOp::Ge => Some((*lhs, false)),
                            _ => None,
                        }
                    } else if fn_consts.get(lhs) == Some(&0) {
                        match op {
                            IrBinOp::Gt => Some((*rhs, true)),
                            IrBinOp::Le => Some((*rhs, false)),
                            _ => None,
                        }
                    } else {
                        None
                    };
                    if let Some((var_v, want_neg)) = sign_test {
                        blk_sign_tests.insert(*dst, (ii, var_v, want_neg));
                    }
                }
                IrInst::BinOp {
                    dst,
                    op: op @ (IrBinOp::Eq | IrBinOp::Ne | IrBinOp::BitXor),
                    ty: IrType::Bool,
                    lhs,
                    rhs,
                    ..
                } => {
                    if let (Some(&(ii0, d0, neg0)), Some(&(ii1, d1, neg1))) =
                        (blk_sign_tests.get(lhs), blk_sign_tests.get(rhs))
                        && ii0 != ii1
                    {
                        let min_ii = ii0.min(ii1);
                        let src_offs: Vec<u16> = [d0, d1]
                            .into_iter()
                            .filter_map(|v| {
                                val_offsets
                                    .get(v as usize)
                                    .copied()
                                    .filter(|&o| o != u16::MAX)
                            })
                            .collect();
                        let safe = (min_ii + 1..ii).all(|mid_ii| {
                            if mid_ii == ii0
                                || mid_ii == ii1
                                || fused_skip_insts.contains(&(bi, mid_ii))
                            {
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
                                for &soff in &src_offs {
                                    if moff < soff.saturating_add(2)
                                        && soff < moff.saturating_add(4)
                                    {
                                        return false;
                                    }
                                }
                            }
                            true
                        });
                        if safe {
                            let want_diff =
                                matches!(op, IrBinOp::Ne | IrBinOp::BitXor) ^ (neg0 != neg1);
                            fused_skip_insts.insert((bi, ii0));
                            fused_skip_insts.insert((bi, ii1));
                            fused_sign_diff_cmp.insert(*dst, (d0, d1, want_diff));
                        }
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
                | IrInst::InlineAsm(_) => {
                    blk_sign_tests.clear();
                }
                _ => {}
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
                    | IrInst::InlineAsm(_) => {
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
                layout
                    .slot_addrs
                    .get(&(func.id, l.id))
                    .map(|&addr| (addr, program.type_size(&l.ty).max(1)))
            } else {
                None
            }
        })
        .collect();

    let truthy_only_bools =
        super::binop::compute_truthy_only_bools(func, &analysis.truthy_only_params);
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
        shared_bank_helpers: env.shared_bank_helpers,
        last_folded_dyn_bank: None,
        fused_skip_insts: &fused_skip_insts,
        fused_ix_step: &fused_ix_step,
        fused_reg_step: &fused_reg_step,
        fused_index_u8_cast: &fused_index_u8_cast,
        fused_xor_shift: &fused_xor_shift,
        fused_shr_u8: &fused_shr_u8,
        fused_u8_avg: &fused_u8_avg,
        fused_rot1_u8: &fused_rot1_u8,
        fused_rot1_carry_branch: &fused_rot1_carry_branch,
        truthy_only_bools: &truthy_only_bools,
        fused_hi8_u8: &fused_hi8_u8,
        fused_u8_shl16: &fused_u8_shl16,
        fused_bitor_u8_term: &fused_bitor_u8_term,
        fused_byte_pack: &fused_byte_pack,
        bitpack_actions: &bitpack_actions,
        fused_divrem_partner: &fused_divrem_partner,
        fused_mul16_32_cast: &fused_mul16_32_cast,
        fused_bitor_zero_leaves: &fused_bitor_zero_leaves,
        fused_sign_diff_cmp: &fused_sign_diff_cmp,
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
        last_a_val: None,
        rom_addrs: HashMap::new(),
        val_aliases: HashMap::new(),
        val_from_local: HashMap::new(),
        const_slices: HashMap::new(),
        ix_addrs: HashMap::new(),
        inner_ix_addrs: HashMap::new(),
        outer_ix_addrs: HashMap::new(),
        ix_param_addr_vals: HashMap::new(),
        iy_param_addr_vals: HashMap::new(),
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
        fused_de_store: None,
        label_counter: 0,
        plan: env.plan,
        resolved_overlay_syms: env.resolved_overlay_syms,
        pass1_placeholders: env.pass1_placeholders,
        cur_bb_is_tail_return_none: false,
        cur_bb_in_loop: false,
        cur_bb_inst_len: 0,
        cmp_s16_helper_mode: if env.use_cmp_s16_helper {
            let (total_cmps, _) = super::binop::count_fn_general_signed_i16_cmps(program, func);
            super::binop::fn_cmp_s16_helper_mode(program, func, fa, env.plan, total_cmps)
        } else {
            super::binop::CmpS16HelperMode::Inline
        },
        use_memzero_helper: env.use_memzero_helper
            && program.fn_opt_goal(func.id) == aun_ir::OptGoal::Size
            && func.cycle_budget.is_none(),
        use_mul16_helper: env.use_mul16_helper
            && func.cycle_budget.is_none()
            && (program.fn_opt_goal(func.id) == aun_ir::OptGoal::Size || !fa.is_loop_hot),
        size_bitcount_mask: if program.fn_opt_goal(func.id) == aun_ir::OptGoal::Size
            && func.cycle_budget.is_none()
        {
            env.size_bitcount_mask
        } else {
            0
        },
        tail_jumped_trampoline: false,
        tail_cold_stubs: LirEmission::new(),
        runtime_needs,
        asm,
    };
    ctx.emit_function_body(body::FuncBodyEnv {
        fname: &fname,
        fn_clobber_mask,
        save_iy,
        isr_frame,
        nonneg_ix_blocks: &nonneg_ix_blocks,
        countdown_branches: &countdown_branches,
        fn_consts: &fn_consts,
        entry_hl_ptr: if use_fast_entry { None } else { entry_hl_ptr },
    })
}
