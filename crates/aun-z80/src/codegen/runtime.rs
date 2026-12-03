use crate::analysis::z80_sym;
use crate::lir::builder as b;
use crate::lir::{LirEmission, Reg8, Reg16};
use aun_ir::*;
use std::collections::HashMap;

pub(super) fn smc_methods(mdef: &MachineDef) -> Vec<String> {
    let mut methods: std::collections::BTreeSet<String> = std::collections::BTreeSet::new();
    for st in &mdef.states {
        for m in st.methods.keys() {
            methods.insert(m.clone());
        }
    }
    methods.into_iter().collect()
}

pub(super) fn smc_uses_table_binder(
    mdef: &MachineDef,
    method_count: usize,
    has_boundaries: bool,
) -> bool {
    mdef.smc && (method_count >= 2 || (has_boundaries && method_count >= 1))
}

pub(super) fn smc_table_label(mdef: &MachineDef, state_id: u8) -> String {
    format!("{}_smc_tbl_s{state_id}", mdef.name)
}

pub(super) fn smc_bind_label(mdef: &MachineDef) -> String {
    format!("__aun_smc_bind_{}", mdef.name)
}

pub(super) fn smc_table_owner_blob(
    program: &IrProgram,
    plan: &crate::overlay::OverlayPlan,
    machine_id: u32,
    state_id: u8,
) -> Option<usize> {
    plan.blobs_for_enter_chain(program, machine_id, None, state_id)
        .last()
        .copied()
}

pub(super) fn smc_target_states(
    program: &IrProgram,
    machine_id: u32,
) -> std::collections::BTreeSet<u8> {
    let mut out = std::collections::BTreeSet::new();
    for func in &program.functions {
        if func.is_test || func.blocks.is_empty() {
            continue;
        }
        for bb in &func.blocks {
            for inst in &bb.insts {
                if let IrInst::StateTransition {
                    machine_id: mid,
                    to_state,
                    ..
                } = inst
                    && *mid == machine_id
                {
                    out.insert(*to_state);
                }
            }
        }
    }
    out
}

pub(super) fn emit_smc_bind_helper(mdef: &MachineDef, method_count: usize, asm: &mut LirEmission) {
    let bind_lbl = smc_bind_label(mdef);
    asm.emit_item(crate::lir::LirItem::Blank).unwrap();
    asm.emit_item(crate::lir::LirItem::Label(format!("{}", bind_lbl)))
        .unwrap();
    emit_inst!(
        asm,
        Ld,
        b::r16(Reg16::DE),
        b::offset_arg(
            b::symbol(format!("{}_disp_base", mdef.name)),
            b::imm(1),
            false,
        )
    )
    .unwrap();
    emit_inst!(asm, Ld, b::r8(Reg8::B), b::arg(&method_count)).unwrap();
    asm.emit_item(crate::lir::LirItem::Label(format!("{}_lp", bind_lbl)))
        .unwrap();
    emit_inst!(asm, Ld, b::r8(Reg8::A), b::mem(b::r16(Reg16::HL))).unwrap();
    emit_inst!(asm, Ld, b::mem(b::r16(Reg16::DE)), b::r8(Reg8::A)).unwrap();
    emit_inst!(asm, Inc, b::r16(Reg16::HL)).unwrap();
    emit_inst!(asm, Inc, b::r16(Reg16::DE)).unwrap();
    emit_inst!(asm, Ld, b::r8(Reg8::A), b::mem(b::r16(Reg16::HL))).unwrap();
    emit_inst!(asm, Ld, b::mem(b::r16(Reg16::DE)), b::r8(Reg8::A)).unwrap();
    emit_inst!(asm, Inc, b::r16(Reg16::HL)).unwrap();
    emit_inst!(asm, Inc, b::r16(Reg16::DE)).unwrap();
    emit_inst!(asm, Inc, b::r16(Reg16::DE)).unwrap();
    emit_inst!(asm, Djnz, b::symbol(format!("{}_lp", bind_lbl))).unwrap();
    emit_inst!(asm, Ret).unwrap();
}

pub(super) fn emit_smc_state_table<F>(
    mdef: &MachineDef,
    state_id: u8,
    methods: &[String],
    resolve_fn: F,
    asm: &mut LirEmission,
) where
    F: Fn(u32) -> String,
{
    let tbl_lbl = smc_table_label(mdef, state_id);
    asm.emit_item(crate::lir::LirItem::Blank).unwrap();
    asm.emit_item(crate::lir::LirItem::Label(format!("{}", tbl_lbl)))
        .unwrap();
    let st = &mdef.states[state_id as usize];
    for method in methods {
        let target = st
            .methods
            .get(method)
            .map(|&fid| resolve_fn(fid))
            .unwrap_or_else(|| "__aun_noop_ret".to_string());
        asm.emit_item(crate::lir::LirItem::DataWords(vec![b::expr(b::arg(
            &(target),
        ))]))
        .unwrap();
    }
}

pub(super) fn emit_dispatch_stub<F>(
    program: &IrProgram,
    plan: &crate::overlay::OverlayPlan,
    resolved_overlay_syms: &HashMap<String, u16>,
    pass1_placeholders: bool,
    mdef: &MachineDef,
    method: &str,
    use_smc: bool,
    resolve_fn: F,
    asm: &mut LirEmission,
) where
    F: Fn(&StateDef) -> Option<u32>,
{
    let vtbl_lbl = format!("{}_vtbl_{method}", mdef.name);
    let disp_lbl = format!("{}_disp_{method}", mdef.name);

    if !use_smc {
        asm.emit_item(crate::lir::LirItem::Blank).unwrap();
        asm.emit_item(crate::lir::LirItem::Label(format!("{}", vtbl_lbl)))
            .unwrap();
        for st in &mdef.states {
            let target = resolve_fn(st)
                .map(|fid| {
                    super::resolve_fn_target(
                        program,
                        plan,
                        resolved_overlay_syms,
                        pass1_placeholders,
                        fid,
                    )
                })
                .unwrap_or_else(|| "__aun_noop_ret".to_string());
            asm.emit_item(crate::lir::LirItem::DataWords(vec![b::expr(b::arg(
                &(target),
            ))]))
            .unwrap();
        }
    }

    asm.emit_item(crate::lir::LirItem::Label(format!("{}", disp_lbl)))
        .unwrap();
    if use_smc {
        // Self-modifying direct JP (10T, 3B) — patched in RAM on every transition
        let init_target = resolve_fn(&mdef.states[mdef.initial_state as usize])
            .map(|fid| {
                super::resolve_fn_target(
                    program,
                    plan,
                    resolved_overlay_syms,
                    pass1_placeholders,
                    fid,
                )
            })
            .unwrap_or_else(|| "__aun_noop_ret".to_string());
        emit_inst!(asm, Jp, b::arg(&init_target)).unwrap();
    } else {
        // Table-driven dispatch preserving HL = self
        emit_inst!(asm, Push, b::r16(Reg16::HL)).unwrap();
        if mdef.tag_offset > 0 {
            emit_inst!(asm, Ld, b::r16(Reg16::DE), b::arg(&mdef.tag_offset)).unwrap();
            emit_inst!(asm, Add, b::r16(Reg16::HL), b::r16(Reg16::DE)).unwrap();
        }
        emit_inst!(asm, Ld, b::r8(Reg8::A), b::mem(b::r16(Reg16::HL))).unwrap();
        emit_inst!(asm, Add, b::r8(Reg8::A), b::r8(Reg8::A)).unwrap();
        emit_inst!(asm, Ld, b::r8(Reg8::E), b::r8(Reg8::A)).unwrap();
        emit_inst!(asm, Ld, b::r8(Reg8::D), b::imm(0)).unwrap();
        emit_inst!(asm, Ld, b::r16(Reg16::HL), b::arg(&vtbl_lbl)).unwrap();
        emit_inst!(asm, Add, b::r16(Reg16::HL), b::r16(Reg16::DE)).unwrap();
        emit_inst!(asm, Ld, b::r8(Reg8::E), b::mem(b::r16(Reg16::HL))).unwrap();
        emit_inst!(asm, Inc, b::r16(Reg16::HL)).unwrap();
        emit_inst!(asm, Ld, b::r8(Reg8::D), b::mem(b::r16(Reg16::HL))).unwrap();
        emit_inst!(asm, Pop, b::r16(Reg16::HL)).unwrap();
        emit_inst!(asm, Push, b::r16(Reg16::DE)).unwrap();
        emit_inst!(asm, Ret).unwrap();
    }
}

pub(super) fn emit_bank_switch(
    program: &IrProgram,
    group: &str,
    banks: &[String],
    asm: &mut LirEmission,
) {
    let Some(target) = &program.target else {
        return;
    };
    let Some(bg) = target.bank_groups.iter().find(|g| g.name == group) else {
        return;
    };
    let mut sorted_target = banks.to_vec();
    sorted_target.sort();
    if let Some((_, ops)) = bg.switches.iter().find(|(combo, _)| {
        let mut s = combo.clone();
        s.sort();
        s == sorted_target
    }) {
        for op in ops {
            emit_port_write_op(op, asm);
        }
    }
}

pub(super) fn emit_port_write_op(op: &PortWriteOp, asm: &mut LirEmission) {
    let expr = op.val_expr.trim();
    if let Some(hex) = expr.strip_prefix("0x").or_else(|| expr.strip_prefix("0X"))
        && let Ok(val) = u8::from_str_radix(hex, 16)
    {
        if val == 0 {
            emit_inst!(asm, Xor, b::r8(Reg8::A)).unwrap();
        } else {
            emit_inst!(asm, Ld, b::r8(Reg8::A), b::arg(&val)).unwrap();
        }
        emit_inst!(asm, Out, b::mem(b::arg(&op.port)), b::r8(Reg8::A)).unwrap();
    } else if let Ok(val) = expr.parse::<u8>() {
        if val == 0 {
            emit_inst!(asm, Xor, b::r8(Reg8::A)).unwrap();
        } else {
            emit_inst!(asm, Ld, b::r8(Reg8::A), b::arg(&val)).unwrap();
        }
        emit_inst!(asm, Out, b::mem(b::arg(&op.port)), b::r8(Reg8::A)).unwrap();
    } else if let Some((sym, mask)) = expr.split_once('|') {
        emit_inst!(asm, Ld, b::r8(Reg8::A), b::mem(b::arg(&sym))).unwrap();
        emit_inst!(asm, Or, b::arg(&mask)).unwrap();
        emit_inst!(asm, Out, b::mem(b::arg(&op.port)), b::r8(Reg8::A)).unwrap();
    } else if let Some((sym, mask)) = expr.split_once('&') {
        emit_inst!(asm, Ld, b::r8(Reg8::A), b::mem(b::arg(&sym))).unwrap();
        emit_inst!(asm, And, b::arg(&mask)).unwrap();
        emit_inst!(asm, Out, b::mem(b::arg(&op.port)), b::r8(Reg8::A)).unwrap();
    } else {
        emit_inst!(asm, Ld, b::r8(Reg8::A), b::mem(b::arg(&expr))).unwrap();
        emit_inst!(asm, Out, b::mem(b::arg(&op.port)), b::r8(Reg8::A)).unwrap();
    }
}

/// Returns `true` when `IndexAddr` on a fixed-length array (`len > 0`) with a non-power-of-two
/// `elem_size` has all valid byte offsets fitting in `u8` (`(len - 1) * elem_size <= 255`).
pub(super) fn is_small_u8_array_mul(len: u16, elem_size: u16) -> bool {
    len > 0
        && (2..=255).contains(&elem_size)
        && !elem_size.is_power_of_two()
        && ((len as u32) - 1) * (elem_size as u32) <= 255
}

/// Multiplies `A` (`0..=255`) by a compile-time constant `k` (`1..=255`) using `src_reg`
/// (which must already hold the same initial value as `A`, e.g., `"l"`, `"b"`, or `"c"`),
/// and stores the zero-extended 16-bit result into `HL` (`H = 0`, `L = A * k`).
///
/// Precondition: `(A as u16) * k <= 255` for all valid runtime inputs.
/// Clobbers `A, F, H, L`; preserves `B, C, D, E, IX, IY`.
pub(super) fn emit_mul_u8_const(k: u16, src_reg: &str, asm: &mut LirEmission) {
    debug_assert!((1..=255).contains(&k));
    debug_assert!(src_reg != "a" && src_reg != "h");
    if k == 1 {
        if src_reg != "l" {
            emit_inst!(asm, Ld, b::r8(Reg8::L), b::r8(Reg8::A)).unwrap();
        }
        emit_inst!(asm, Ld, b::r8(Reg8::H), b::imm(0)).unwrap();
        return;
    }
    let msb = 7 - (k as u8).leading_zeros();
    for bit in (0..msb).rev() {
        emit_inst!(asm, Add, b::r8(Reg8::A), b::r8(Reg8::A)).unwrap();
        if ((k >> bit) & 1) != 0 {
            emit_inst!(asm, Add, b::r8(Reg8::A), b::arg(&src_reg)).unwrap();
        }
    }
    emit_inst!(asm, Ld, b::r8(Reg8::L), b::r8(Reg8::A)).unwrap();
    emit_inst!(asm, Ld, b::r8(Reg8::H), b::imm(0)).unwrap();
}

/// Multiplies `HL` by a compile-time constant `k` in-place (clobbers `DE`).
pub(super) fn emit_mul_hl_const(k: u16, asm: &mut LirEmission) {
    match k {
        0 => {
            emit_inst!(asm, Ld, b::r16(Reg16::HL), b::imm(0)).unwrap();
        }
        1 => {}
        n if n.is_power_of_two() => {
            for _ in 0..n.trailing_zeros() {
                emit_inst!(asm, Add, b::r16(Reg16::HL), b::r16(Reg16::HL)).unwrap();
            }
        }
        n => {
            // Binary shift-and-add: DE = original HL, start from MSB
            emit_inst!(asm, Ld, b::r8(Reg8::D), b::r8(Reg8::H)).unwrap();
            emit_inst!(asm, Ld, b::r8(Reg8::E), b::r8(Reg8::L)).unwrap();
            let msb = 15 - n.leading_zeros();
            for bit in (0..msb).rev() {
                emit_inst!(asm, Add, b::r16(Reg16::HL), b::r16(Reg16::HL)).unwrap();
                if ((n >> bit) & 1) != 0 {
                    emit_inst!(asm, Add, b::r16(Reg16::HL), b::r16(Reg16::DE)).unwrap();
                }
            }
        }
    }
}

pub(super) fn emit_cmp_s16_helper(asm: &mut LirEmission) {
    // Compare signed i16 HL < DE -> Carry = 1 (7 bytes, preserves A).
    // `add hl, hl` moves bit 7 of H into C while leaving P/V intact from `sbc hl, de`.
    asm.emit_item(crate::lir::LirItem::Blank).unwrap();
    asm.emit_item(crate::lir::LirItem::Label("__aun_cmp_s16".to_string()))
        .unwrap();
    emit_inst!(asm, Or, b::r8(Reg8::A)).unwrap();
    emit_inst!(asm, Sbc, b::r16(Reg16::HL), b::r16(Reg16::DE)).unwrap();
    emit_inst!(asm, Add, b::r16(Reg16::HL), b::r16(Reg16::HL)).unwrap();
    emit_inst!(asm, Ret, b::symbol("po".to_string())).unwrap();
    emit_inst!(asm, Ccf).unwrap();
    emit_inst!(asm, Ret).unwrap();
}

/// Shared resident zero-fill helper for `OptGoal::Size` (#161):
/// - `__aun_memzero8`: `HL = dst`, `A = len - 1` (`len` in `2..=256`), 3 B prefix + shared tail.
/// - `__aun_memzero`: `HL = dst`, `BC = len - 1` (`len >= 2`), 8 B tail (`ldir; ret`).
/// Preserves `IX` and `IY`; clobbers `AF`, `BC`, `DE`, `HL`.
pub(super) fn emit_memzero_helper(asm: &mut LirEmission, include_8bit: bool) {
    asm.emit_item(crate::lir::LirItem::Blank).unwrap();
    if include_8bit {
        asm.emit_item(crate::lir::LirItem::Label("__aun_memzero8".to_string()))
            .unwrap();
        emit_inst!(asm, Ld, b::r8(Reg8::C), b::r8(Reg8::A)).unwrap();
        emit_inst!(asm, Ld, b::r8(Reg8::B), b::imm(0)).unwrap();
    }
    asm.emit_item(crate::lir::LirItem::Label("__aun_memzero".to_string()))
        .unwrap();
    emit_inst!(asm, Ld, b::mem(b::r16(Reg16::HL)), b::imm(0)).unwrap();
    emit_inst!(asm, Ld, b::r8(Reg8::D), b::r8(Reg8::H)).unwrap();
    emit_inst!(asm, Ld, b::r8(Reg8::E), b::r8(Reg8::L)).unwrap();
    emit_inst!(asm, Inc, b::r16(Reg16::DE)).unwrap();
    emit_inst!(asm, Ldir).unwrap();
    emit_inst!(asm, Ret).unwrap();
}

pub(super) fn ranges_overlap(a_start: u16, a_len: u16, b_start: u16, b_len: u16) -> bool {
    let a0 = a_start as u32;
    let a1 = a0 + a_len as u32;
    let b0 = b_start as u32;
    let b1 = b0 + b_len as u32;
    a0 < b1 && b0 < a1
}

/// Writes one assembly line per entry; entries ending in `:` are labels.
/// Emits `__aun_umulsat16` / `__aun_umulsat8`: unsigned saturating multiply, integer or fixed.
/// Entry: `DE` = lhs, `BC` = rhs (zero-extended for 8-bit), `A` = fraction bits (0 for integers).
/// Return: `HL` (16-bit) or `A` (8-bit) = `min((lhs * rhs) >> frac, MAX)`.
/// Clobbers `A, BC, DE, HL, F`. Requires `__aun_mulu16_32`.
pub(super) fn emit_umulsat_helper(asm: &mut LirEmission) {
    {
        asm.emit_item(crate::lir::LirItem::Blank).unwrap();
        asm.emit_item(crate::lir::LirItem::Label("__aun_umulsat16".to_string()))
            .unwrap();
        emit_inst!(asm, Call, b::symbol("__aun_umulsat_wide".to_string())).unwrap();
        emit_inst!(asm, Ld, b::r8(Reg8::A), b::r8(Reg8::H)).unwrap();
        emit_inst!(asm, Or, b::r8(Reg8::L)).unwrap();
        emit_inst!(asm, Ex, b::r16(Reg16::DE), b::r16(Reg16::HL)).unwrap();
        emit_inst!(asm, Ret, b::symbol("z".to_string())).unwrap();
        emit_inst!(asm, Ld, b::r16(Reg16::HL), b::imm(0xFFFF)).unwrap();
        emit_inst!(asm, Ret).unwrap();
        asm.emit_item(crate::lir::LirItem::Label("__aun_umulsat8".to_string()))
            .unwrap();
        emit_inst!(asm, Call, b::symbol("__aun_umulsat_wide".to_string())).unwrap();
        emit_inst!(asm, Ld, b::r8(Reg8::A), b::r8(Reg8::H)).unwrap();
        emit_inst!(asm, Or, b::r8(Reg8::L)).unwrap();
        emit_inst!(asm, Or, b::r8(Reg8::D)).unwrap();
        emit_inst!(asm, Ld, b::r8(Reg8::A), b::r8(Reg8::E)).unwrap();
        emit_inst!(asm, Ret, b::symbol("z".to_string())).unwrap();
        emit_inst!(asm, Ld, b::r8(Reg8::A), b::imm(0xFF)).unwrap();
        emit_inst!(asm, Ret).unwrap();
        asm.emit_item(crate::lir::LirItem::Label("__aun_umulsat_wide".to_string()))
            .unwrap();
        emit_inst!(asm, Push, b::r16(Reg16::AF)).unwrap();
        emit_inst!(asm, Call, b::symbol("__aun_mulu16_32".to_string())).unwrap();
        emit_inst!(asm, Pop, b::r16(Reg16::AF)).unwrap();
        emit_inst!(asm, Or, b::r8(Reg8::A)).unwrap();
        emit_inst!(asm, Ret, b::symbol("z".to_string())).unwrap();
        emit_inst!(asm, Ld, b::r8(Reg8::B), b::r8(Reg8::A)).unwrap();
        asm.emit_item(crate::lir::LirItem::Label(
            "__aun_umulsat_shr_lp".to_string(),
        ))
        .unwrap();
        emit_inst!(asm, Srl, b::r8(Reg8::H)).unwrap();
        emit_inst!(asm, Rr, b::r8(Reg8::L)).unwrap();
        emit_inst!(asm, Rr, b::r8(Reg8::D)).unwrap();
        emit_inst!(asm, Rr, b::r8(Reg8::E)).unwrap();
        emit_inst!(asm, Djnz, b::symbol("__aun_umulsat_shr_lp".to_string())).unwrap();
        emit_inst!(asm, Ret).unwrap();
    };
}

/// Emits `__aun_smulsat16` / `__aun_smulsat8`: signed saturating multiply, integer or fixed.
/// Entry: `DE` = lhs, `BC` = rhs (sign-extended for 8-bit), `A` = fraction bits (0 for integers).
/// Return: `HL` (16-bit) or `A` (8-bit) = `clamp((lhs * rhs) >> frac, MIN, MAX)`.
/// Clobbers `A, BC, DE, HL, F`. Requires `__aun_muls16_32`.
pub(super) fn emit_smulsat_helper(asm: &mut LirEmission) {
    {
        asm.emit_item(crate::lir::LirItem::Blank).unwrap();
        asm.emit_item(crate::lir::LirItem::Label("__aun_smulsat16".to_string()))
            .unwrap();
        emit_inst!(asm, Call, b::symbol("__aun_smulsat_wide".to_string())).unwrap();
        emit_inst!(asm, Ld, b::r8(Reg8::A), b::r8(Reg8::D)).unwrap();
        emit_inst!(asm, Add, b::r8(Reg8::A), b::r8(Reg8::A)).unwrap();
        emit_inst!(asm, Sbc, b::r8(Reg8::A), b::r8(Reg8::A)).unwrap();
        emit_inst!(asm, Cp, b::r8(Reg8::H)).unwrap();
        emit_inst!(
            asm,
            Jr,
            b::symbol("nz".to_string()),
            b::symbol("__aun_smulsat16_ovf".to_string())
        )
        .unwrap();
        emit_inst!(asm, Cp, b::r8(Reg8::L)).unwrap();
        emit_inst!(
            asm,
            Jr,
            b::symbol("nz".to_string()),
            b::symbol("__aun_smulsat16_ovf".to_string())
        )
        .unwrap();
        emit_inst!(asm, Ex, b::r16(Reg16::DE), b::r16(Reg16::HL)).unwrap();
        emit_inst!(asm, Ret).unwrap();
        asm.emit_item(crate::lir::LirItem::Label(
            "__aun_smulsat16_ovf".to_string(),
        ))
        .unwrap();
        emit_inst!(asm, Bit, b::imm(7), b::r8(Reg8::H)).unwrap();
        emit_inst!(asm, Ld, b::r16(Reg16::HL), b::imm(0x7FFF)).unwrap();
        emit_inst!(asm, Ret, b::symbol("z".to_string())).unwrap();
        emit_inst!(asm, Inc, b::r16(Reg16::HL)).unwrap();
        emit_inst!(asm, Ret).unwrap();
        asm.emit_item(crate::lir::LirItem::Label("__aun_smulsat8".to_string()))
            .unwrap();
        emit_inst!(asm, Call, b::symbol("__aun_smulsat_wide".to_string())).unwrap();
        emit_inst!(asm, Ld, b::r8(Reg8::A), b::r8(Reg8::E)).unwrap();
        emit_inst!(asm, Add, b::r8(Reg8::A), b::r8(Reg8::A)).unwrap();
        emit_inst!(asm, Sbc, b::r8(Reg8::A), b::r8(Reg8::A)).unwrap();
        emit_inst!(asm, Cp, b::r8(Reg8::D)).unwrap();
        emit_inst!(
            asm,
            Jr,
            b::symbol("nz".to_string()),
            b::symbol("__aun_smulsat8_ovf".to_string())
        )
        .unwrap();
        emit_inst!(asm, Cp, b::r8(Reg8::H)).unwrap();
        emit_inst!(
            asm,
            Jr,
            b::symbol("nz".to_string()),
            b::symbol("__aun_smulsat8_ovf".to_string())
        )
        .unwrap();
        emit_inst!(asm, Cp, b::r8(Reg8::L)).unwrap();
        emit_inst!(
            asm,
            Jr,
            b::symbol("nz".to_string()),
            b::symbol("__aun_smulsat8_ovf".to_string())
        )
        .unwrap();
        emit_inst!(asm, Ld, b::r8(Reg8::A), b::r8(Reg8::E)).unwrap();
        emit_inst!(asm, Ret).unwrap();
        asm.emit_item(crate::lir::LirItem::Label("__aun_smulsat8_ovf".to_string()))
            .unwrap();
        emit_inst!(asm, Bit, b::imm(7), b::r8(Reg8::H)).unwrap();
        emit_inst!(asm, Ld, b::r8(Reg8::A), b::imm(0x7F)).unwrap();
        emit_inst!(asm, Ret, b::symbol("z".to_string())).unwrap();
        emit_inst!(asm, Inc, b::r8(Reg8::A)).unwrap();
        emit_inst!(asm, Ret).unwrap();
        asm.emit_item(crate::lir::LirItem::Label("__aun_smulsat_wide".to_string()))
            .unwrap();
        emit_inst!(asm, Push, b::r16(Reg16::AF)).unwrap();
        emit_inst!(asm, Call, b::symbol("__aun_muls16_32".to_string())).unwrap();
        emit_inst!(asm, Pop, b::r16(Reg16::AF)).unwrap();
        emit_inst!(asm, Or, b::r8(Reg8::A)).unwrap();
        emit_inst!(asm, Ret, b::symbol("z".to_string())).unwrap();
        emit_inst!(asm, Ld, b::r8(Reg8::B), b::r8(Reg8::A)).unwrap();
        asm.emit_item(crate::lir::LirItem::Label(
            "__aun_smulsat_shr_lp".to_string(),
        ))
        .unwrap();
        emit_inst!(asm, Sra, b::r8(Reg8::H)).unwrap();
        emit_inst!(asm, Rr, b::r8(Reg8::L)).unwrap();
        emit_inst!(asm, Rr, b::r8(Reg8::D)).unwrap();
        emit_inst!(asm, Rr, b::r8(Reg8::E)).unwrap();
        emit_inst!(asm, Djnz, b::symbol("__aun_smulsat_shr_lp".to_string())).unwrap();
        emit_inst!(asm, Ret).unwrap();
    };
}

/// Emits `__aun_umulsat32`: 32x32->32 unsigned saturating multiply.
/// ABI matches `__aun_mul32`: `HLDE` = lhs, stacked rhs (destroyed, caller cleans),
/// result in `HLDE`. Clobbers `A, B, C, F`. Preserves `IX, IY`.
pub(super) fn emit_umulsat32_helper(asm: &mut LirEmission) {
    // MSB-first shift-add: the accumulator only grows, so any carry out of it saturates.
    {
        asm.emit_item(crate::lir::LirItem::Blank).unwrap();
        asm.emit_item(crate::lir::LirItem::Label("__aun_umulsat32".to_string()))
            .unwrap();
        emit_inst!(asm, Push, b::r16(Reg16::IY)).unwrap();
        emit_inst!(asm, Push, b::r16(Reg16::HL)).unwrap();
        emit_inst!(asm, Push, b::r16(Reg16::DE)).unwrap();
        emit_inst!(asm, Ld, b::r16(Reg16::IY), b::imm(0)).unwrap();
        emit_inst!(asm, Add, b::r16(Reg16::IY), b::r16(Reg16::SP)).unwrap();
        emit_inst!(asm, Ld, b::r16(Reg16::DE), b::imm(0)).unwrap();
        emit_inst!(asm, Ld, b::r8(Reg8::H), b::r8(Reg8::D)).unwrap();
        emit_inst!(asm, Ld, b::r8(Reg8::L), b::r8(Reg8::E)).unwrap();
        emit_inst!(asm, Ld, b::r8(Reg8::B), b::imm(32)).unwrap();
        asm.emit_item(crate::lir::LirItem::Label("__aun_umulsat32_lp".to_string()))
            .unwrap();
        emit_inst!(asm, Sla, b::r8(Reg8::E)).unwrap();
        emit_inst!(asm, Rl, b::r8(Reg8::D)).unwrap();
        emit_inst!(asm, Rl, b::r8(Reg8::L)).unwrap();
        emit_inst!(asm, Rl, b::r8(Reg8::H)).unwrap();
        emit_inst!(
            asm,
            Jr,
            b::r8(Reg8::C),
            b::symbol("__aun_umulsat32_ovf".to_string())
        )
        .unwrap();
        emit_inst!(
            asm,
            Sla,
            b::index_arg(crate::lir::IndexReg::IY, b::imm(8), false,)
        )
        .unwrap();
        emit_inst!(
            asm,
            Rl,
            b::index_arg(crate::lir::IndexReg::IY, b::imm(9), false,)
        )
        .unwrap();
        emit_inst!(
            asm,
            Rl,
            b::index_arg(crate::lir::IndexReg::IY, b::imm(10), false,)
        )
        .unwrap();
        emit_inst!(
            asm,
            Rl,
            b::index_arg(crate::lir::IndexReg::IY, b::imm(11), false,)
        )
        .unwrap();
        emit_inst!(
            asm,
            Jr,
            b::symbol("nc".to_string()),
            b::symbol("__aun_umulsat32_sk".to_string())
        )
        .unwrap();
        emit_inst!(asm, Push, b::r16(Reg16::HL)).unwrap();
        emit_inst!(
            asm,
            Ld,
            b::r8(Reg8::L),
            b::index_arg(crate::lir::IndexReg::IY, b::imm(0), false)
        )
        .unwrap();
        emit_inst!(
            asm,
            Ld,
            b::r8(Reg8::H),
            b::index_arg(crate::lir::IndexReg::IY, b::imm(1), false)
        )
        .unwrap();
        emit_inst!(asm, Add, b::r16(Reg16::HL), b::r16(Reg16::DE)).unwrap();
        emit_inst!(asm, Ex, b::r16(Reg16::DE), b::r16(Reg16::HL)).unwrap();
        emit_inst!(asm, Pop, b::r16(Reg16::HL)).unwrap();
        emit_inst!(asm, Ld, b::r8(Reg8::A), b::r8(Reg8::L)).unwrap();
        emit_inst!(
            asm,
            Adc,
            b::r8(Reg8::A),
            b::index_arg(crate::lir::IndexReg::IY, b::imm(2), false)
        )
        .unwrap();
        emit_inst!(asm, Ld, b::r8(Reg8::L), b::r8(Reg8::A)).unwrap();
        emit_inst!(asm, Ld, b::r8(Reg8::A), b::r8(Reg8::H)).unwrap();
        emit_inst!(
            asm,
            Adc,
            b::r8(Reg8::A),
            b::index_arg(crate::lir::IndexReg::IY, b::imm(3), false)
        )
        .unwrap();
        emit_inst!(asm, Ld, b::r8(Reg8::H), b::r8(Reg8::A)).unwrap();
        emit_inst!(
            asm,
            Jr,
            b::r8(Reg8::C),
            b::symbol("__aun_umulsat32_ovf".to_string())
        )
        .unwrap();
        asm.emit_item(crate::lir::LirItem::Label("__aun_umulsat32_sk".to_string()))
            .unwrap();
        emit_inst!(asm, Djnz, b::symbol("__aun_umulsat32_lp".to_string())).unwrap();
        emit_inst!(asm, Jr, b::symbol("__aun_umulsat32_done".to_string())).unwrap();
        asm.emit_item(crate::lir::LirItem::Label(
            "__aun_umulsat32_ovf".to_string(),
        ))
        .unwrap();
        emit_inst!(asm, Ld, b::r16(Reg16::HL), b::imm(0xFFFF)).unwrap();
        emit_inst!(asm, Ld, b::r8(Reg8::D), b::r8(Reg8::H)).unwrap();
        emit_inst!(asm, Ld, b::r8(Reg8::E), b::r8(Reg8::L)).unwrap();
        asm.emit_item(crate::lir::LirItem::Label(
            "__aun_umulsat32_done".to_string(),
        ))
        .unwrap();
        emit_inst!(asm, Pop, b::r16(Reg16::BC)).unwrap();
        emit_inst!(asm, Pop, b::r16(Reg16::BC)).unwrap();
        emit_inst!(asm, Pop, b::r16(Reg16::IY)).unwrap();
        emit_inst!(asm, Ret).unwrap();
    };
}

/// Emits `__aun_smulsat32`: 32x32->32 signed saturating multiply (same ABI as `__aun_mul32`).
/// Multiplies magnitudes with `__aun_umulsat32`, then clamps by the sign of the product.
/// Clobbers `A, B, C, F`. Preserves `IX, IY`.
pub(super) fn emit_smulsat32_helper(asm: &mut LirEmission) {
    {
        asm.emit_item(crate::lir::LirItem::Blank).unwrap();
        asm.emit_item(crate::lir::LirItem::Label("__aun_smulsat32".to_string()))
            .unwrap();
        emit_inst!(asm, Push, b::r16(Reg16::IY)).unwrap();
        emit_inst!(asm, Ld, b::r16(Reg16::IY), b::imm(0)).unwrap();
        emit_inst!(asm, Add, b::r16(Reg16::IY), b::r16(Reg16::SP)).unwrap();
        emit_inst!(asm, Ld, b::r8(Reg8::A), b::r8(Reg8::H)).unwrap();
        emit_inst!(
            asm,
            Xor,
            b::index_arg(crate::lir::IndexReg::IY, b::imm(7), false,)
        )
        .unwrap();
        emit_inst!(asm, Push, b::r16(Reg16::AF)).unwrap();
        emit_inst!(
            asm,
            Bit,
            b::imm(7),
            b::index_arg(crate::lir::IndexReg::IY, b::imm(7), false)
        )
        .unwrap();
        emit_inst!(
            asm,
            Jr,
            b::symbol("z".to_string()),
            b::symbol("__aun_smulsat32_rpos".to_string())
        )
        .unwrap();
        emit_inst!(asm, Xor, b::r8(Reg8::A)).unwrap();
        emit_inst!(
            asm,
            Sub,
            b::index_arg(crate::lir::IndexReg::IY, b::imm(4), false,)
        )
        .unwrap();
        emit_inst!(
            asm,
            Ld,
            b::index_arg(crate::lir::IndexReg::IY, b::imm(4), false),
            b::r8(Reg8::A)
        )
        .unwrap();
        emit_inst!(asm, Ld, b::r8(Reg8::A), b::imm(0)).unwrap();
        emit_inst!(
            asm,
            Sbc,
            b::r8(Reg8::A),
            b::index_arg(crate::lir::IndexReg::IY, b::imm(5), false)
        )
        .unwrap();
        emit_inst!(
            asm,
            Ld,
            b::index_arg(crate::lir::IndexReg::IY, b::imm(5), false),
            b::r8(Reg8::A)
        )
        .unwrap();
        emit_inst!(asm, Ld, b::r8(Reg8::A), b::imm(0)).unwrap();
        emit_inst!(
            asm,
            Sbc,
            b::r8(Reg8::A),
            b::index_arg(crate::lir::IndexReg::IY, b::imm(6), false)
        )
        .unwrap();
        emit_inst!(
            asm,
            Ld,
            b::index_arg(crate::lir::IndexReg::IY, b::imm(6), false),
            b::r8(Reg8::A)
        )
        .unwrap();
        emit_inst!(asm, Ld, b::r8(Reg8::A), b::imm(0)).unwrap();
        emit_inst!(
            asm,
            Sbc,
            b::r8(Reg8::A),
            b::index_arg(crate::lir::IndexReg::IY, b::imm(7), false)
        )
        .unwrap();
        emit_inst!(
            asm,
            Ld,
            b::index_arg(crate::lir::IndexReg::IY, b::imm(7), false),
            b::r8(Reg8::A)
        )
        .unwrap();
        asm.emit_item(crate::lir::LirItem::Label(
            "__aun_smulsat32_rpos".to_string(),
        ))
        .unwrap();
        emit_inst!(asm, Bit, b::imm(7), b::r8(Reg8::H)).unwrap();
        emit_inst!(
            asm,
            Call,
            b::symbol("nz".to_string()),
            b::symbol("__aun_smulsat32_neg".to_string())
        )
        .unwrap();
        emit_inst!(
            asm,
            Ld,
            b::r8(Reg8::C),
            b::index_arg(crate::lir::IndexReg::IY, b::imm(6), false)
        )
        .unwrap();
        emit_inst!(
            asm,
            Ld,
            b::r8(Reg8::B),
            b::index_arg(crate::lir::IndexReg::IY, b::imm(7), false)
        )
        .unwrap();
        emit_inst!(asm, Push, b::r16(Reg16::BC)).unwrap();
        emit_inst!(
            asm,
            Ld,
            b::r8(Reg8::C),
            b::index_arg(crate::lir::IndexReg::IY, b::imm(4), false)
        )
        .unwrap();
        emit_inst!(
            asm,
            Ld,
            b::r8(Reg8::B),
            b::index_arg(crate::lir::IndexReg::IY, b::imm(5), false)
        )
        .unwrap();
        emit_inst!(asm, Push, b::r16(Reg16::BC)).unwrap();
        emit_inst!(asm, Call, b::symbol("__aun_umulsat32".to_string())).unwrap();
        emit_inst!(asm, Pop, b::r16(Reg16::BC)).unwrap();
        emit_inst!(asm, Pop, b::r16(Reg16::BC)).unwrap();
        emit_inst!(asm, Pop, b::r16(Reg16::AF)).unwrap();
        emit_inst!(asm, Pop, b::r16(Reg16::IY)).unwrap();
        emit_inst!(asm, Or, b::r8(Reg8::A)).unwrap();
        emit_inst!(
            asm,
            Jp,
            b::symbol("m".to_string()),
            b::symbol("__aun_smulsat32_minus".to_string())
        )
        .unwrap();
        emit_inst!(asm, Bit, b::imm(7), b::r8(Reg8::H)).unwrap();
        emit_inst!(asm, Ret, b::symbol("z".to_string())).unwrap();
        emit_inst!(asm, Ld, b::r16(Reg16::HL), b::imm(0x7FFF)).unwrap();
        emit_inst!(asm, Ld, b::r16(Reg16::DE), b::imm(0xFFFF)).unwrap();
        emit_inst!(asm, Ret).unwrap();
        asm.emit_item(crate::lir::LirItem::Label(
            "__aun_smulsat32_minus".to_string(),
        ))
        .unwrap();
        emit_inst!(asm, Bit, b::imm(7), b::r8(Reg8::H)).unwrap();
        emit_inst!(
            asm,
            Jr,
            b::symbol("z".to_string()),
            b::symbol("__aun_smulsat32_neg".to_string())
        )
        .unwrap();
        emit_inst!(asm, Ld, b::r16(Reg16::HL), b::imm(0x8000)).unwrap();
        emit_inst!(asm, Ld, b::r16(Reg16::DE), b::imm(0)).unwrap();
        emit_inst!(asm, Ret).unwrap();
        asm.emit_item(crate::lir::LirItem::Label(
            "__aun_smulsat32_neg".to_string(),
        ))
        .unwrap();
        emit_inst!(asm, Xor, b::r8(Reg8::A)).unwrap();
        emit_inst!(asm, Sub, b::r8(Reg8::E)).unwrap();
        emit_inst!(asm, Ld, b::r8(Reg8::E), b::r8(Reg8::A)).unwrap();
        emit_inst!(asm, Ld, b::r8(Reg8::A), b::imm(0)).unwrap();
        emit_inst!(asm, Sbc, b::r8(Reg8::A), b::r8(Reg8::D)).unwrap();
        emit_inst!(asm, Ld, b::r8(Reg8::D), b::r8(Reg8::A)).unwrap();
        emit_inst!(asm, Ld, b::r8(Reg8::A), b::imm(0)).unwrap();
        emit_inst!(asm, Sbc, b::r8(Reg8::A), b::r8(Reg8::L)).unwrap();
        emit_inst!(asm, Ld, b::r8(Reg8::L), b::r8(Reg8::A)).unwrap();
        emit_inst!(asm, Ld, b::r8(Reg8::A), b::imm(0)).unwrap();
        emit_inst!(asm, Sbc, b::r8(Reg8::A), b::r8(Reg8::H)).unwrap();
        emit_inst!(asm, Ld, b::r8(Reg8::H), b::r8(Reg8::A)).unwrap();
        emit_inst!(asm, Ret).unwrap();
    };
}

/// Emits `__aun_mul32`: 32x32->32 wrapping multiply.
/// Entry: `HLDE` = lhs (`HL` hi16, `DE` lo16), `[sp+2..3]` = rhs_lo, `[sp+4..5]` = rhs_hi.
/// Return: `HLDE` = product (caller cleans stacked rhs). Clobbers `A, B, C, F`. Preserves `IX, IY`.
pub(super) fn emit_mul32_helper(asm: &mut LirEmission) {
    asm.emit_item(crate::lir::LirItem::Blank).unwrap();
    asm.emit_item(crate::lir::LirItem::Label("__aun_mul32".to_string()))
        .unwrap();
    emit_inst!(asm, Push, b::r16(Reg16::IY)).unwrap();
    emit_inst!(asm, Push, b::r16(Reg16::HL)).unwrap();
    emit_inst!(asm, Push, b::r16(Reg16::DE)).unwrap();
    emit_inst!(asm, Ld, b::r16(Reg16::IY), b::imm(0)).unwrap();
    emit_inst!(asm, Add, b::r16(Reg16::IY), b::r16(Reg16::SP)).unwrap();
    emit_inst!(asm, Ld, b::r16(Reg16::DE), b::imm(0)).unwrap();
    emit_inst!(asm, Ld, b::r8(Reg8::H), b::r8(Reg8::D)).unwrap();
    emit_inst!(asm, Ld, b::r8(Reg8::L), b::r8(Reg8::E)).unwrap();
    emit_inst!(asm, Ld, b::r8(Reg8::B), b::imm(32)).unwrap();
    asm.emit_item(crate::lir::LirItem::Label("__aun_mul32_lp".to_string()))
        .unwrap();
    emit_inst!(asm, Sla, b::r8(Reg8::E)).unwrap();
    emit_inst!(asm, Rl, b::r8(Reg8::D)).unwrap();
    emit_inst!(asm, Rl, b::r8(Reg8::L)).unwrap();
    emit_inst!(asm, Rl, b::r8(Reg8::H)).unwrap();
    emit_inst!(
        asm,
        Sla,
        b::index_arg(crate::lir::IndexReg::IY, b::imm(8), false,)
    )
    .unwrap();
    emit_inst!(
        asm,
        Rl,
        b::index_arg(crate::lir::IndexReg::IY, b::imm(9), false,)
    )
    .unwrap();
    emit_inst!(
        asm,
        Rl,
        b::index_arg(crate::lir::IndexReg::IY, b::imm(10), false,)
    )
    .unwrap();
    emit_inst!(
        asm,
        Rl,
        b::index_arg(crate::lir::IndexReg::IY, b::imm(11), false,)
    )
    .unwrap();
    emit_inst!(
        asm,
        Jr,
        b::symbol("nc".to_string()),
        b::symbol("__aun_mul32_sk".to_string())
    )
    .unwrap();
    emit_inst!(asm, Push, b::r16(Reg16::HL)).unwrap();
    emit_inst!(
        asm,
        Ld,
        b::r8(Reg8::L),
        b::index_arg(crate::lir::IndexReg::IY, b::imm(0), false)
    )
    .unwrap();
    emit_inst!(
        asm,
        Ld,
        b::r8(Reg8::H),
        b::index_arg(crate::lir::IndexReg::IY, b::imm(1), false)
    )
    .unwrap();
    emit_inst!(asm, Add, b::r16(Reg16::HL), b::r16(Reg16::DE)).unwrap();
    emit_inst!(asm, Ex, b::r16(Reg16::DE), b::r16(Reg16::HL)).unwrap();
    emit_inst!(asm, Pop, b::r16(Reg16::HL)).unwrap();
    emit_inst!(asm, Ld, b::r8(Reg8::A), b::r8(Reg8::L)).unwrap();
    emit_inst!(
        asm,
        Adc,
        b::r8(Reg8::A),
        b::index_arg(crate::lir::IndexReg::IY, b::imm(2), false)
    )
    .unwrap();
    emit_inst!(asm, Ld, b::r8(Reg8::L), b::r8(Reg8::A)).unwrap();
    emit_inst!(asm, Ld, b::r8(Reg8::A), b::r8(Reg8::H)).unwrap();
    emit_inst!(
        asm,
        Adc,
        b::r8(Reg8::A),
        b::index_arg(crate::lir::IndexReg::IY, b::imm(3), false)
    )
    .unwrap();
    emit_inst!(asm, Ld, b::r8(Reg8::H), b::r8(Reg8::A)).unwrap();
    asm.emit_item(crate::lir::LirItem::Label("__aun_mul32_sk".to_string()))
        .unwrap();
    emit_inst!(asm, Djnz, b::symbol("__aun_mul32_lp".to_string())).unwrap();
    emit_inst!(asm, Pop, b::r16(Reg16::BC)).unwrap();
    emit_inst!(asm, Pop, b::r16(Reg16::BC)).unwrap();
    emit_inst!(asm, Pop, b::r16(Reg16::IY)).unwrap();
    emit_inst!(asm, Ret).unwrap();
}

/// Emits `__aun_mulu16_32`: unsigned widening 16x16->32 multiply.
/// Entry: `DE` = multiplier (u16), `BC` = multiplicand (u16).
/// Return: `HLDE` = product (`HL` hi16, `DE` lo16). Clobbers `A, B, C, F`. Preserves `IX`.
pub(super) fn emit_mulu16_32_helper(asm: &mut LirEmission) {
    asm.emit_item(crate::lir::LirItem::Blank).unwrap();
    asm.emit_item(crate::lir::LirItem::Label("__aun_mulu16_32".to_string()))
        .unwrap();
    emit_inst!(asm, Ld, b::r8(Reg8::A), b::r8(Reg8::D)).unwrap();
    emit_inst!(asm, Or, b::r8(Reg8::A)).unwrap();
    emit_inst!(
        asm,
        Jr,
        b::symbol("z".to_string()),
        b::symbol("__aun_mulu16_32_de8".to_string())
    )
    .unwrap();
    emit_inst!(asm, Ld, b::r8(Reg8::A), b::r8(Reg8::B)).unwrap();
    emit_inst!(asm, Or, b::r8(Reg8::A)).unwrap();
    emit_inst!(
        asm,
        Jr,
        b::symbol("nz".to_string()),
        b::symbol("__aun_mulu16_32_16x16".to_string())
    )
    .unwrap();
    asm.emit_item(crate::lir::LirItem::Label(
        "__aun_mulu16_32_8x16".to_string(),
    ))
    .unwrap();
    emit_inst!(asm, Ld, b::r16(Reg16::HL), b::imm(0)).unwrap();
    emit_inst!(asm, Xor, b::r8(Reg8::A)).unwrap();
    emit_inst!(asm, Ld, b::r8(Reg8::B), b::imm(8)).unwrap();
    asm.emit_item(crate::lir::LirItem::Label(
        "__aun_mulu16_32_8lp".to_string(),
    ))
    .unwrap();
    emit_inst!(asm, Add, b::r16(Reg16::HL), b::r16(Reg16::HL)).unwrap();
    emit_inst!(asm, Rla).unwrap();
    emit_inst!(asm, Sla, b::r8(Reg8::C)).unwrap();
    emit_inst!(
        asm,
        Jr,
        b::symbol("nc".to_string()),
        b::symbol("__aun_mulu16_32_8sk".to_string())
    )
    .unwrap();
    emit_inst!(asm, Add, b::r16(Reg16::HL), b::r16(Reg16::DE)).unwrap();
    emit_inst!(asm, Adc, b::r8(Reg8::A), b::imm(0)).unwrap();
    asm.emit_item(crate::lir::LirItem::Label(
        "__aun_mulu16_32_8sk".to_string(),
    ))
    .unwrap();
    emit_inst!(asm, Djnz, b::symbol("__aun_mulu16_32_8lp".to_string())).unwrap();
    emit_inst!(asm, Ex, b::r16(Reg16::DE), b::r16(Reg16::HL)).unwrap();
    emit_inst!(asm, Ld, b::r8(Reg8::L), b::r8(Reg8::A)).unwrap();
    emit_inst!(asm, Ld, b::r8(Reg8::H), b::imm(0)).unwrap();
    emit_inst!(asm, Ret).unwrap();
    asm.emit_item(crate::lir::LirItem::Label(
        "__aun_mulu16_32_de8".to_string(),
    ))
    .unwrap();
    emit_inst!(asm, Ld, b::r8(Reg8::D), b::r8(Reg8::B)).unwrap();
    emit_inst!(asm, Ld, b::r8(Reg8::B), b::r8(Reg8::E)).unwrap();
    emit_inst!(asm, Ld, b::r8(Reg8::E), b::r8(Reg8::C)).unwrap();
    emit_inst!(asm, Ld, b::r8(Reg8::C), b::r8(Reg8::B)).unwrap();
    emit_inst!(asm, Jr, b::symbol("__aun_mulu16_32_8x16".to_string())).unwrap();
    asm.emit_item(crate::lir::LirItem::Label(
        "__aun_mulu16_32_16x16".to_string(),
    ))
    .unwrap();
    emit_inst!(asm, Ld, b::r16(Reg16::HL), b::imm(0)).unwrap();
    emit_inst!(asm, Ld, b::r8(Reg8::A), b::imm(16)).unwrap();
    asm.emit_item(crate::lir::LirItem::Label("__aun_mulu16_32_lp".to_string()))
        .unwrap();
    emit_inst!(asm, Add, b::r16(Reg16::HL), b::r16(Reg16::HL)).unwrap();
    emit_inst!(asm, Rl, b::r8(Reg8::E)).unwrap();
    emit_inst!(asm, Rl, b::r8(Reg8::D)).unwrap();
    emit_inst!(
        asm,
        Jr,
        b::symbol("nc".to_string()),
        b::symbol("__aun_mulu16_32_sk".to_string())
    )
    .unwrap();
    emit_inst!(asm, Add, b::r16(Reg16::HL), b::r16(Reg16::BC)).unwrap();
    emit_inst!(
        asm,
        Jr,
        b::symbol("nc".to_string()),
        b::symbol("__aun_mulu16_32_sk".to_string())
    )
    .unwrap();
    emit_inst!(asm, Inc, b::r16(Reg16::DE)).unwrap();
    asm.emit_item(crate::lir::LirItem::Label("__aun_mulu16_32_sk".to_string()))
        .unwrap();
    emit_inst!(asm, Dec, b::r8(Reg8::A)).unwrap();
    emit_inst!(
        asm,
        Jr,
        b::symbol("nz".to_string()),
        b::symbol("__aun_mulu16_32_lp".to_string())
    )
    .unwrap();
    emit_inst!(asm, Ex, b::r16(Reg16::DE), b::r16(Reg16::HL)).unwrap();
    emit_inst!(asm, Ret).unwrap();
}

/// Emits `__aun_muls16_32`: signed widening 16x16->32 multiply.
/// Entry: `DE` = lhs (i16), `BC` = rhs (i16).
/// Return: `HLDE` = product (`HL` hi16, `DE` lo16). Clobbers `A, B, C, F`. Preserves `IX`.
pub(super) fn emit_muls16_32_helper(asm: &mut LirEmission) {
    asm.emit_item(crate::lir::LirItem::Blank).unwrap();
    asm.emit_item(crate::lir::LirItem::Label("__aun_muls16_32".to_string()))
        .unwrap();
    emit_inst!(asm, Ld, b::r8(Reg8::A), b::r8(Reg8::D)).unwrap();
    emit_inst!(asm, Xor, b::r8(Reg8::B)).unwrap();
    emit_inst!(asm, Push, b::r16(Reg16::AF)).unwrap();
    emit_inst!(asm, Bit, b::imm(7), b::r8(Reg8::D)).unwrap();
    emit_inst!(
        asm,
        Jr,
        b::symbol("z".to_string()),
        b::symbol("__aun_muls16_32_pos1".to_string())
    )
    .unwrap();
    emit_inst!(asm, Xor, b::r8(Reg8::A)).unwrap();
    emit_inst!(asm, Sub, b::r8(Reg8::E)).unwrap();
    emit_inst!(asm, Ld, b::r8(Reg8::E), b::r8(Reg8::A)).unwrap();
    emit_inst!(asm, Sbc, b::r8(Reg8::A), b::r8(Reg8::A)).unwrap();
    emit_inst!(asm, Sub, b::r8(Reg8::D)).unwrap();
    emit_inst!(asm, Ld, b::r8(Reg8::D), b::r8(Reg8::A)).unwrap();
    asm.emit_item(crate::lir::LirItem::Label(
        "__aun_muls16_32_pos1".to_string(),
    ))
    .unwrap();
    emit_inst!(asm, Bit, b::imm(7), b::r8(Reg8::B)).unwrap();
    emit_inst!(
        asm,
        Jr,
        b::symbol("z".to_string()),
        b::symbol("__aun_muls16_32_pos2".to_string())
    )
    .unwrap();
    emit_inst!(asm, Xor, b::r8(Reg8::A)).unwrap();
    emit_inst!(asm, Sub, b::r8(Reg8::C)).unwrap();
    emit_inst!(asm, Ld, b::r8(Reg8::C), b::r8(Reg8::A)).unwrap();
    emit_inst!(asm, Sbc, b::r8(Reg8::A), b::r8(Reg8::A)).unwrap();
    emit_inst!(asm, Sub, b::r8(Reg8::B)).unwrap();
    emit_inst!(asm, Ld, b::r8(Reg8::B), b::r8(Reg8::A)).unwrap();
    asm.emit_item(crate::lir::LirItem::Label(
        "__aun_muls16_32_pos2".to_string(),
    ))
    .unwrap();
    emit_inst!(asm, Call, b::symbol("__aun_mulu16_32".to_string())).unwrap();
    emit_inst!(asm, Pop, b::r16(Reg16::AF)).unwrap();
    emit_inst!(asm, Rla).unwrap();
    emit_inst!(asm, Ret, b::symbol("nc".to_string())).unwrap();
    emit_inst!(asm, Xor, b::r8(Reg8::A)).unwrap();
    emit_inst!(asm, Sub, b::r8(Reg8::E)).unwrap();
    emit_inst!(asm, Ld, b::r8(Reg8::E), b::r8(Reg8::A)).unwrap();
    emit_inst!(asm, Ld, b::r8(Reg8::A), b::imm(0)).unwrap();
    emit_inst!(asm, Sbc, b::r8(Reg8::A), b::r8(Reg8::D)).unwrap();
    emit_inst!(asm, Ld, b::r8(Reg8::D), b::r8(Reg8::A)).unwrap();
    emit_inst!(asm, Ld, b::r8(Reg8::A), b::imm(0)).unwrap();
    emit_inst!(asm, Sbc, b::r8(Reg8::A), b::r8(Reg8::L)).unwrap();
    emit_inst!(asm, Ld, b::r8(Reg8::L), b::r8(Reg8::A)).unwrap();
    emit_inst!(asm, Ld, b::r8(Reg8::A), b::imm(0)).unwrap();
    emit_inst!(asm, Sbc, b::r8(Reg8::A), b::r8(Reg8::H)).unwrap();
    emit_inst!(asm, Ld, b::r8(Reg8::H), b::r8(Reg8::A)).unwrap();
    emit_inst!(asm, Ret).unwrap();
}

/// Emits `__aun_mulfix_u16` / `__aun_mulfix_s16`: bits 0..23 of a 16x16 product, which is
/// all that fixed-point multiplication with up to 8 fraction bits needs.
/// Entry: `HL` = lhs, `DE` = rhs.
/// Return: `HL` = bits 8..23 (exact Q8.8 result), `E` = bits 0..7.
/// Clobbers `A, B, C, D, F`. Preserves `IX`, `IY`.
///
/// The signed entry multiplies magnitudes, so small negative operands stay as cheap as
/// positive ones, and negates the 24-bit result, which keeps two's complement truncation
/// (rounding toward minus infinity). Fast paths handle 8x8 (`|a|, |b| < 1.0`), 8x16,
/// zero, raw 1, and 1.0 (`0x0100`); the 8-bit fraction loop is unrolled so `B` stays live
/// without saving `BC`, and the integer loop exits as soon as `srl a` clears `A`.
pub(super) fn emit_mulfix16_trunc_helper(asm: &mut LirEmission) {
    asm.emit_item(crate::lir::LirItem::Blank).unwrap();
    asm.emit_item(crate::lir::LirItem::Label(
        "__aun_mulfix_s16_trunc".to_string(),
    ))
    .unwrap();
    emit_inst!(asm, Ld, b::r8(Reg8::A), b::r8(Reg8::H)).unwrap();
    emit_inst!(asm, Or, b::r8(Reg8::D)).unwrap();
    emit_inst!(
        asm,
        Jp,
        b::symbol("p".to_string()),
        b::symbol("__aun_mulfix_u16".to_string())
    )
    .unwrap();
    emit_inst!(asm, Ld, b::r8(Reg8::A), b::r8(Reg8::H)).unwrap();
    emit_inst!(asm, Xor, b::r8(Reg8::D)).unwrap();
    emit_inst!(asm, Push, b::r16(Reg16::AF)).unwrap();
    emit_inst!(asm, Bit, b::imm(7), b::r8(Reg8::H)).unwrap();
    emit_inst!(
        asm,
        Jr,
        b::symbol("z".to_string()),
        b::symbol("__aun_mulfix_s16t_a".to_string())
    )
    .unwrap();
    emit_inst!(asm, Xor, b::r8(Reg8::A)).unwrap();
    emit_inst!(asm, Sub, b::r8(Reg8::L)).unwrap();
    emit_inst!(asm, Ld, b::r8(Reg8::L), b::r8(Reg8::A)).unwrap();
    emit_inst!(asm, Sbc, b::r8(Reg8::A), b::r8(Reg8::A)).unwrap();
    emit_inst!(asm, Sub, b::r8(Reg8::H)).unwrap();
    emit_inst!(asm, Ld, b::r8(Reg8::H), b::r8(Reg8::A)).unwrap();
    asm.emit_item(crate::lir::LirItem::Label(
        "__aun_mulfix_s16t_a".to_string(),
    ))
    .unwrap();
    emit_inst!(asm, Bit, b::imm(7), b::r8(Reg8::D)).unwrap();
    emit_inst!(
        asm,
        Jr,
        b::symbol("z".to_string()),
        b::symbol("__aun_mulfix_s16t_b".to_string())
    )
    .unwrap();
    emit_inst!(asm, Xor, b::r8(Reg8::A)).unwrap();
    emit_inst!(asm, Sub, b::r8(Reg8::E)).unwrap();
    emit_inst!(asm, Ld, b::r8(Reg8::E), b::r8(Reg8::A)).unwrap();
    emit_inst!(asm, Sbc, b::r8(Reg8::A), b::r8(Reg8::A)).unwrap();
    emit_inst!(asm, Sub, b::r8(Reg8::D)).unwrap();
    emit_inst!(asm, Ld, b::r8(Reg8::D), b::r8(Reg8::A)).unwrap();
    asm.emit_item(crate::lir::LirItem::Label(
        "__aun_mulfix_s16t_b".to_string(),
    ))
    .unwrap();
    emit_inst!(asm, Call, b::symbol("__aun_mulfix_u16".to_string())).unwrap();
    emit_inst!(asm, Pop, b::r16(Reg16::AF)).unwrap();
    emit_inst!(asm, Rla).unwrap();
    emit_inst!(asm, Ret, b::symbol("nc".to_string())).unwrap();
    // Negate 16-bit HL only (ignoring discarded fraction byte E) -> truncate magnitude toward zero.
    emit_inst!(asm, Xor, b::r8(Reg8::A)).unwrap();
    emit_inst!(asm, Sub, b::r8(Reg8::L)).unwrap();
    emit_inst!(asm, Ld, b::r8(Reg8::L), b::r8(Reg8::A)).unwrap();
    emit_inst!(asm, Sbc, b::r8(Reg8::A), b::r8(Reg8::A)).unwrap();
    emit_inst!(asm, Sub, b::r8(Reg8::H)).unwrap();
    emit_inst!(asm, Ld, b::r8(Reg8::H), b::r8(Reg8::A)).unwrap();
    emit_inst!(asm, Ret).unwrap();
}

pub(super) fn emit_mulfix16_helper(asm: &mut LirEmission) {
    {
        asm.emit_item(crate::lir::LirItem::Blank).unwrap();
        asm.emit_item(crate::lir::LirItem::Label("__aun_mulfix_s16".to_string()))
            .unwrap();
        emit_inst!(asm, Ld, b::r8(Reg8::A), b::r8(Reg8::H)).unwrap();
        emit_inst!(asm, Or, b::r8(Reg8::D)).unwrap();
        emit_inst!(
            asm,
            Jp,
            b::symbol("p".to_string()),
            b::symbol("__aun_mulfix_u16".to_string())
        )
        .unwrap();
        emit_inst!(asm, Ld, b::r8(Reg8::A), b::r8(Reg8::H)).unwrap();
        emit_inst!(asm, Xor, b::r8(Reg8::D)).unwrap();
        emit_inst!(asm, Push, b::r16(Reg16::AF)).unwrap();
        emit_inst!(asm, Bit, b::imm(7), b::r8(Reg8::H)).unwrap();
        emit_inst!(
            asm,
            Jr,
            b::symbol("z".to_string()),
            b::symbol("__aun_mulfix_s16_a".to_string())
        )
        .unwrap();
        emit_inst!(asm, Xor, b::r8(Reg8::A)).unwrap();
        emit_inst!(asm, Sub, b::r8(Reg8::L)).unwrap();
        emit_inst!(asm, Ld, b::r8(Reg8::L), b::r8(Reg8::A)).unwrap();
        emit_inst!(asm, Sbc, b::r8(Reg8::A), b::r8(Reg8::A)).unwrap();
        emit_inst!(asm, Sub, b::r8(Reg8::H)).unwrap();
        emit_inst!(asm, Ld, b::r8(Reg8::H), b::r8(Reg8::A)).unwrap();
        asm.emit_item(crate::lir::LirItem::Label("__aun_mulfix_s16_a".to_string()))
            .unwrap();
        emit_inst!(asm, Bit, b::imm(7), b::r8(Reg8::D)).unwrap();
        emit_inst!(
            asm,
            Jr,
            b::symbol("z".to_string()),
            b::symbol("__aun_mulfix_s16_b".to_string())
        )
        .unwrap();
        emit_inst!(asm, Xor, b::r8(Reg8::A)).unwrap();
        emit_inst!(asm, Sub, b::r8(Reg8::E)).unwrap();
        emit_inst!(asm, Ld, b::r8(Reg8::E), b::r8(Reg8::A)).unwrap();
        emit_inst!(asm, Sbc, b::r8(Reg8::A), b::r8(Reg8::A)).unwrap();
        emit_inst!(asm, Sub, b::r8(Reg8::D)).unwrap();
        emit_inst!(asm, Ld, b::r8(Reg8::D), b::r8(Reg8::A)).unwrap();
        asm.emit_item(crate::lir::LirItem::Label("__aun_mulfix_s16_b".to_string()))
            .unwrap();
        emit_inst!(asm, Call, b::symbol("__aun_mulfix_u16".to_string())).unwrap();
        emit_inst!(asm, Pop, b::r16(Reg16::AF)).unwrap();
        emit_inst!(asm, Rla).unwrap();
        emit_inst!(asm, Ret, b::symbol("nc".to_string())).unwrap();
        emit_inst!(asm, Xor, b::r8(Reg8::A)).unwrap();
        emit_inst!(asm, Sub, b::r8(Reg8::E)).unwrap();
        emit_inst!(asm, Ld, b::r8(Reg8::E), b::r8(Reg8::A)).unwrap();
        emit_inst!(asm, Ld, b::r8(Reg8::A), b::imm(0)).unwrap();
        emit_inst!(asm, Sbc, b::r8(Reg8::A), b::r8(Reg8::L)).unwrap();
        emit_inst!(asm, Ld, b::r8(Reg8::L), b::r8(Reg8::A)).unwrap();
        emit_inst!(asm, Ld, b::r8(Reg8::A), b::imm(0)).unwrap();
        emit_inst!(asm, Sbc, b::r8(Reg8::A), b::r8(Reg8::H)).unwrap();
        emit_inst!(asm, Ld, b::r8(Reg8::H), b::r8(Reg8::A)).unwrap();
        emit_inst!(asm, Ret).unwrap();
        asm.emit_item(crate::lir::LirItem::Label("__aun_mulfix_u16".to_string()))
            .unwrap();
        emit_inst!(asm, Ld, b::r8(Reg8::A), b::r8(Reg8::H)).unwrap();
        emit_inst!(asm, Or, b::r8(Reg8::D)).unwrap();
        emit_inst!(
            asm,
            Jp,
            b::symbol("z".to_string()),
            b::symbol("__aun_mulfix_8x8".to_string())
        )
        .unwrap();
        emit_inst!(asm, Ld, b::r8(Reg8::A), b::r8(Reg8::H)).unwrap();
        emit_inst!(asm, Or, b::r8(Reg8::A)).unwrap();
        emit_inst!(
            asm,
            Jr,
            b::symbol("z".to_string()),
            b::symbol("__aun_mulfix_hl8".to_string())
        )
        .unwrap();
        emit_inst!(asm, Ld, b::r8(Reg8::A), b::r8(Reg8::D)).unwrap();
        emit_inst!(asm, Or, b::r8(Reg8::A)).unwrap();
        emit_inst!(
            asm,
            Jr,
            b::symbol("z".to_string()),
            b::symbol("__aun_mulfix_de8".to_string())
        )
        .unwrap();
        emit_inst!(asm, Ld, b::r8(Reg8::A), b::r8(Reg8::E)).unwrap();
        emit_inst!(asm, Or, b::r8(Reg8::A)).unwrap();
        emit_inst!(
            asm,
            Jr,
            b::symbol("z".to_string()),
            b::symbol("__aun_mulfix_swap".to_string())
        )
        .unwrap();
        emit_inst!(asm, Ld, b::r8(Reg8::A), b::r8(Reg8::L)).unwrap();
        emit_inst!(asm, Or, b::r8(Reg8::A)).unwrap();
        emit_inst!(
            asm,
            Jr,
            b::symbol("z".to_string()),
            b::symbol("__aun_mulfix_int_only".to_string())
        )
        .unwrap();
        emit_inst!(asm, Ld, b::r8(Reg8::A), b::r8(Reg8::D)).unwrap();
        emit_inst!(asm, Cp, b::r8(Reg8::H)).unwrap();
        emit_inst!(
            asm,
            Jr,
            b::symbol("nc".to_string()),
            b::symbol("__aun_mulfix_16x16".to_string())
        )
        .unwrap();
        asm.emit_item(crate::lir::LirItem::Label("__aun_mulfix_swap".to_string()))
            .unwrap();
        emit_inst!(asm, Ex, b::r16(Reg16::DE), b::r16(Reg16::HL)).unwrap();
        emit_inst!(asm, Ld, b::r8(Reg8::A), b::r8(Reg8::L)).unwrap();
        emit_inst!(asm, Or, b::r8(Reg8::A)).unwrap();
        emit_inst!(
            asm,
            Jr,
            b::symbol("z".to_string()),
            b::symbol("__aun_mulfix_int_only".to_string())
        )
        .unwrap();
        asm.emit_item(crate::lir::LirItem::Label("__aun_mulfix_16x16".to_string()))
            .unwrap();
        emit_inst!(asm, Ld, b::r8(Reg8::B), b::r8(Reg8::H)).unwrap();
        emit_inst!(asm, Ld, b::r8(Reg8::A), b::r8(Reg8::L)).unwrap();
        emit_inst!(asm, Ld, b::r16(Reg16::HL), b::imm(0)).unwrap();
        emit_inst!(asm, Jr, b::symbol("__aun_mulfix_u8x16".to_string())).unwrap();
        asm.emit_item(crate::lir::LirItem::Label(
            "__aun_mulfix_int_only".to_string(),
        ))
        .unwrap();
        emit_inst!(asm, Ld, b::r8(Reg8::A), b::r8(Reg8::H)).unwrap();
        emit_inst!(asm, Dec, b::r8(Reg8::A)).unwrap();
        emit_inst!(
            asm,
            Jr,
            b::symbol("z".to_string()),
            b::symbol("__aun_mulfix_mul100".to_string())
        )
        .unwrap();
        emit_inst!(asm, Inc, b::r8(Reg8::A)).unwrap();
        emit_inst!(asm, Ld, b::r8(Reg8::C), b::imm(0)).unwrap();
        emit_inst!(asm, Ld, b::r16(Reg16::HL), b::imm(0)).unwrap();
        emit_inst!(asm, Jp, b::symbol("__aun_mulfix_ilp".to_string())).unwrap();
        asm.emit_item(crate::lir::LirItem::Label(
            "__aun_mulfix_mul100".to_string(),
        ))
        .unwrap();
        emit_inst!(asm, Ex, b::r16(Reg16::DE), b::r16(Reg16::HL)).unwrap();
        emit_inst!(asm, Ld, b::r8(Reg8::E), b::imm(0)).unwrap();
        emit_inst!(asm, Ret).unwrap();
        asm.emit_item(crate::lir::LirItem::Label("__aun_mulfix_raw1".to_string()))
            .unwrap();
        emit_inst!(asm, Ld, b::r8(Reg8::L), b::r8(Reg8::D)).unwrap();
        emit_inst!(asm, Ret).unwrap();
        asm.emit_item(crate::lir::LirItem::Label("__aun_mulfix_zero".to_string()))
            .unwrap();
        emit_inst!(asm, Ld, b::r8(Reg8::E), b::r8(Reg8::A)).unwrap();
        emit_inst!(asm, Ret).unwrap();
        asm.emit_item(crate::lir::LirItem::Label(
            "__aun_mulfix_zero_hl".to_string(),
        ))
        .unwrap();
        emit_inst!(asm, Ld, b::r8(Reg8::L), b::r8(Reg8::A)).unwrap();
        emit_inst!(asm, Ret).unwrap();
        asm.emit_item(crate::lir::LirItem::Label("__aun_mulfix_de8".to_string()))
            .unwrap();
        emit_inst!(asm, Ex, b::r16(Reg16::DE), b::r16(Reg16::HL)).unwrap();
        asm.emit_item(crate::lir::LirItem::Label("__aun_mulfix_hl8".to_string()))
            .unwrap();
        emit_inst!(asm, Ld, b::r8(Reg8::A), b::r8(Reg8::L)).unwrap();
        emit_inst!(asm, Or, b::r8(Reg8::A)).unwrap();
        emit_inst!(
            asm,
            Jr,
            b::symbol("z".to_string()),
            b::symbol("__aun_mulfix_zero".to_string())
        )
        .unwrap();
        emit_inst!(asm, Dec, b::r8(Reg8::A)).unwrap();
        emit_inst!(
            asm,
            Jr,
            b::symbol("z".to_string()),
            b::symbol("__aun_mulfix_raw1".to_string())
        )
        .unwrap();
        emit_inst!(asm, Inc, b::r8(Reg8::A)).unwrap();
        emit_inst!(asm, Inc, b::r8(Reg8::E)).unwrap();
        emit_inst!(asm, Dec, b::r8(Reg8::E)).unwrap();
        emit_inst!(
            asm,
            Jr,
            b::symbol("nz".to_string()),
            b::symbol("__aun_mulfix_hl8_go".to_string())
        )
        .unwrap();
        emit_inst!(asm, Ld, b::r8(Reg8::B), b::r8(Reg8::A)).unwrap();
        emit_inst!(asm, Ld, b::r8(Reg8::A), b::r8(Reg8::D)).unwrap();
        emit_inst!(asm, Dec, b::r8(Reg8::A)).unwrap();
        emit_inst!(asm, Ret, b::symbol("z".to_string())).unwrap();
        emit_inst!(asm, Ld, b::r8(Reg8::A), b::r8(Reg8::B)).unwrap();
        asm.emit_item(crate::lir::LirItem::Label(
            "__aun_mulfix_hl8_go".to_string(),
        ))
        .unwrap();
        emit_inst!(asm, Ld, b::r8(Reg8::B), b::imm(0)).unwrap();
        emit_inst!(asm, Ld, b::r8(Reg8::L), b::r8(Reg8::B)).unwrap();
        asm.emit_item(crate::lir::LirItem::Label("__aun_mulfix_u8x16".to_string()))
            .unwrap();
        emit_inst!(asm, Rra).unwrap();
        emit_inst!(
            asm,
            Jr,
            b::symbol("nc".to_string()),
            b::symbol("__aun_mulfix_f0".to_string())
        )
        .unwrap();
        emit_inst!(asm, Add, b::r16(Reg16::HL), b::r16(Reg16::DE)).unwrap();
        asm.emit_item(crate::lir::LirItem::Label("__aun_mulfix_f0".to_string()))
            .unwrap();
        emit_inst!(asm, Rr, b::r8(Reg8::H)).unwrap();
        emit_inst!(asm, Rr, b::r8(Reg8::L)).unwrap();
        emit_inst!(asm, Rra).unwrap();
        emit_inst!(
            asm,
            Jr,
            b::symbol("nc".to_string()),
            b::symbol("__aun_mulfix_f1".to_string())
        )
        .unwrap();
        emit_inst!(asm, Add, b::r16(Reg16::HL), b::r16(Reg16::DE)).unwrap();
        asm.emit_item(crate::lir::LirItem::Label("__aun_mulfix_f1".to_string()))
            .unwrap();
        emit_inst!(asm, Rr, b::r8(Reg8::H)).unwrap();
        emit_inst!(asm, Rr, b::r8(Reg8::L)).unwrap();
        emit_inst!(asm, Rra).unwrap();
        emit_inst!(
            asm,
            Jr,
            b::symbol("nc".to_string()),
            b::symbol("__aun_mulfix_f2".to_string())
        )
        .unwrap();
        emit_inst!(asm, Add, b::r16(Reg16::HL), b::r16(Reg16::DE)).unwrap();
        asm.emit_item(crate::lir::LirItem::Label("__aun_mulfix_f2".to_string()))
            .unwrap();
        emit_inst!(asm, Rr, b::r8(Reg8::H)).unwrap();
        emit_inst!(asm, Rr, b::r8(Reg8::L)).unwrap();
        emit_inst!(asm, Rra).unwrap();
        emit_inst!(
            asm,
            Jr,
            b::symbol("nc".to_string()),
            b::symbol("__aun_mulfix_f3".to_string())
        )
        .unwrap();
        emit_inst!(asm, Add, b::r16(Reg16::HL), b::r16(Reg16::DE)).unwrap();
        asm.emit_item(crate::lir::LirItem::Label("__aun_mulfix_f3".to_string()))
            .unwrap();
        emit_inst!(asm, Rr, b::r8(Reg8::H)).unwrap();
        emit_inst!(asm, Rr, b::r8(Reg8::L)).unwrap();
        emit_inst!(asm, Rra).unwrap();
        emit_inst!(
            asm,
            Jr,
            b::symbol("nc".to_string()),
            b::symbol("__aun_mulfix_f4".to_string())
        )
        .unwrap();
        emit_inst!(asm, Add, b::r16(Reg16::HL), b::r16(Reg16::DE)).unwrap();
        asm.emit_item(crate::lir::LirItem::Label("__aun_mulfix_f4".to_string()))
            .unwrap();
        emit_inst!(asm, Rr, b::r8(Reg8::H)).unwrap();
        emit_inst!(asm, Rr, b::r8(Reg8::L)).unwrap();
        emit_inst!(asm, Rra).unwrap();
        emit_inst!(
            asm,
            Jr,
            b::symbol("nc".to_string()),
            b::symbol("__aun_mulfix_f5".to_string())
        )
        .unwrap();
        emit_inst!(asm, Add, b::r16(Reg16::HL), b::r16(Reg16::DE)).unwrap();
        asm.emit_item(crate::lir::LirItem::Label("__aun_mulfix_f5".to_string()))
            .unwrap();
        emit_inst!(asm, Rr, b::r8(Reg8::H)).unwrap();
        emit_inst!(asm, Rr, b::r8(Reg8::L)).unwrap();
        emit_inst!(asm, Rra).unwrap();
        emit_inst!(
            asm,
            Jr,
            b::symbol("nc".to_string()),
            b::symbol("__aun_mulfix_f6".to_string())
        )
        .unwrap();
        emit_inst!(asm, Add, b::r16(Reg16::HL), b::r16(Reg16::DE)).unwrap();
        asm.emit_item(crate::lir::LirItem::Label("__aun_mulfix_f6".to_string()))
            .unwrap();
        emit_inst!(asm, Rr, b::r8(Reg8::H)).unwrap();
        emit_inst!(asm, Rr, b::r8(Reg8::L)).unwrap();
        emit_inst!(asm, Rra).unwrap();
        emit_inst!(
            asm,
            Jr,
            b::symbol("nc".to_string()),
            b::symbol("__aun_mulfix_f7".to_string())
        )
        .unwrap();
        emit_inst!(asm, Add, b::r16(Reg16::HL), b::r16(Reg16::DE)).unwrap();
        asm.emit_item(crate::lir::LirItem::Label("__aun_mulfix_f7".to_string()))
            .unwrap();
        emit_inst!(asm, Rr, b::r8(Reg8::H)).unwrap();
        emit_inst!(asm, Rr, b::r8(Reg8::L)).unwrap();
        emit_inst!(asm, Rra).unwrap();
        emit_inst!(asm, Ld, b::r8(Reg8::C), b::r8(Reg8::A)).unwrap();
        emit_inst!(asm, Ld, b::r8(Reg8::A), b::r8(Reg8::B)).unwrap();
        emit_inst!(asm, Or, b::r8(Reg8::A)).unwrap();
        emit_inst!(
            asm,
            Jr,
            b::symbol("nz".to_string()),
            b::symbol("__aun_mulfix_ilp".to_string())
        )
        .unwrap();
        emit_inst!(asm, Ld, b::r8(Reg8::E), b::r8(Reg8::C)).unwrap();
        emit_inst!(asm, Ret).unwrap();
        asm.emit_item(crate::lir::LirItem::Label("__aun_mulfix_ilp".to_string()))
            .unwrap();
        emit_inst!(asm, Srl, b::r8(Reg8::A)).unwrap();
        emit_inst!(
            asm,
            Jr,
            b::symbol("nc".to_string()),
            b::symbol("__aun_mulfix_isk".to_string())
        )
        .unwrap();
        emit_inst!(asm, Add, b::r16(Reg16::HL), b::r16(Reg16::DE)).unwrap();
        asm.emit_item(crate::lir::LirItem::Label("__aun_mulfix_isk".to_string()))
            .unwrap();
        emit_inst!(
            asm,
            Jr,
            b::symbol("z".to_string()),
            b::symbol("__aun_mulfix_done".to_string())
        )
        .unwrap();
        emit_inst!(asm, Sla, b::r8(Reg8::E)).unwrap();
        emit_inst!(asm, Rl, b::r8(Reg8::D)).unwrap();
        emit_inst!(asm, Jr, b::symbol("__aun_mulfix_ilp".to_string())).unwrap();
        asm.emit_item(crate::lir::LirItem::Label("__aun_mulfix_done".to_string()))
            .unwrap();
        emit_inst!(asm, Ld, b::r8(Reg8::E), b::r8(Reg8::C)).unwrap();
        emit_inst!(asm, Ret).unwrap();
        asm.emit_item(crate::lir::LirItem::Label("__aun_mulfix_8x8".to_string()))
            .unwrap();
        emit_inst!(asm, Ld, b::r8(Reg8::A), b::r8(Reg8::L)).unwrap();
        emit_inst!(asm, Or, b::r8(Reg8::A)).unwrap();
        emit_inst!(
            asm,
            Jr,
            b::symbol("z".to_string()),
            b::symbol("__aun_mulfix_zero".to_string())
        )
        .unwrap();
        emit_inst!(asm, Ld, b::r8(Reg8::A), b::r8(Reg8::E)).unwrap();
        emit_inst!(asm, Or, b::r8(Reg8::A)).unwrap();
        emit_inst!(
            asm,
            Jr,
            b::symbol("z".to_string()),
            b::symbol("__aun_mulfix_zero_hl".to_string())
        )
        .unwrap();
        emit_inst!(asm, Xor, b::r8(Reg8::A)).unwrap();
        emit_inst!(asm, Rr, b::r8(Reg8::L)).unwrap();
        emit_inst!(
            asm,
            Jr,
            b::symbol("nc".to_string()),
            b::symbol("__aun_mulfix_8x8_0".to_string())
        )
        .unwrap();
        emit_inst!(asm, Add, b::r8(Reg8::A), b::r8(Reg8::E)).unwrap();
        asm.emit_item(crate::lir::LirItem::Label("__aun_mulfix_8x8_0".to_string()))
            .unwrap();
        emit_inst!(asm, Rra).unwrap();
        emit_inst!(asm, Rr, b::r8(Reg8::L)).unwrap();
        emit_inst!(
            asm,
            Jr,
            b::symbol("nc".to_string()),
            b::symbol("__aun_mulfix_8x8_1".to_string())
        )
        .unwrap();
        emit_inst!(asm, Add, b::r8(Reg8::A), b::r8(Reg8::E)).unwrap();
        asm.emit_item(crate::lir::LirItem::Label("__aun_mulfix_8x8_1".to_string()))
            .unwrap();
        emit_inst!(asm, Rra).unwrap();
        emit_inst!(asm, Rr, b::r8(Reg8::L)).unwrap();
        emit_inst!(
            asm,
            Jr,
            b::symbol("nc".to_string()),
            b::symbol("__aun_mulfix_8x8_2".to_string())
        )
        .unwrap();
        emit_inst!(asm, Add, b::r8(Reg8::A), b::r8(Reg8::E)).unwrap();
        asm.emit_item(crate::lir::LirItem::Label("__aun_mulfix_8x8_2".to_string()))
            .unwrap();
        emit_inst!(asm, Rra).unwrap();
        emit_inst!(asm, Rr, b::r8(Reg8::L)).unwrap();
        emit_inst!(
            asm,
            Jr,
            b::symbol("nc".to_string()),
            b::symbol("__aun_mulfix_8x8_3".to_string())
        )
        .unwrap();
        emit_inst!(asm, Add, b::r8(Reg8::A), b::r8(Reg8::E)).unwrap();
        asm.emit_item(crate::lir::LirItem::Label("__aun_mulfix_8x8_3".to_string()))
            .unwrap();
        emit_inst!(asm, Rra).unwrap();
        emit_inst!(asm, Rr, b::r8(Reg8::L)).unwrap();
        emit_inst!(
            asm,
            Jr,
            b::symbol("nc".to_string()),
            b::symbol("__aun_mulfix_8x8_4".to_string())
        )
        .unwrap();
        emit_inst!(asm, Add, b::r8(Reg8::A), b::r8(Reg8::E)).unwrap();
        asm.emit_item(crate::lir::LirItem::Label("__aun_mulfix_8x8_4".to_string()))
            .unwrap();
        emit_inst!(asm, Rra).unwrap();
        emit_inst!(asm, Rr, b::r8(Reg8::L)).unwrap();
        emit_inst!(
            asm,
            Jr,
            b::symbol("nc".to_string()),
            b::symbol("__aun_mulfix_8x8_5".to_string())
        )
        .unwrap();
        emit_inst!(asm, Add, b::r8(Reg8::A), b::r8(Reg8::E)).unwrap();
        asm.emit_item(crate::lir::LirItem::Label("__aun_mulfix_8x8_5".to_string()))
            .unwrap();
        emit_inst!(asm, Rra).unwrap();
        emit_inst!(asm, Rr, b::r8(Reg8::L)).unwrap();
        emit_inst!(
            asm,
            Jr,
            b::symbol("nc".to_string()),
            b::symbol("__aun_mulfix_8x8_6".to_string())
        )
        .unwrap();
        emit_inst!(asm, Add, b::r8(Reg8::A), b::r8(Reg8::E)).unwrap();
        asm.emit_item(crate::lir::LirItem::Label("__aun_mulfix_8x8_6".to_string()))
            .unwrap();
        emit_inst!(asm, Rra).unwrap();
        emit_inst!(asm, Rr, b::r8(Reg8::L)).unwrap();
        emit_inst!(
            asm,
            Jr,
            b::symbol("nc".to_string()),
            b::symbol("__aun_mulfix_8x8_7".to_string())
        )
        .unwrap();
        emit_inst!(asm, Add, b::r8(Reg8::A), b::r8(Reg8::E)).unwrap();
        asm.emit_item(crate::lir::LirItem::Label("__aun_mulfix_8x8_7".to_string()))
            .unwrap();
        emit_inst!(asm, Rra).unwrap();
        emit_inst!(asm, Rr, b::r8(Reg8::L)).unwrap();
        emit_inst!(asm, Ld, b::r8(Reg8::E), b::r8(Reg8::L)).unwrap();
        emit_inst!(asm, Ld, b::r8(Reg8::L), b::r8(Reg8::A)).unwrap();
        emit_inst!(asm, Ret).unwrap();
        asm.emit_item(crate::lir::LirItem::Blank).unwrap();
    };
}

/// Emits `__aun_udiv32` and `__aun_urem32`: unsigned 32-bit div/rem.
/// Unsigned 32-bit shift-and-subtract division.
/// Entry: `HLDE` = dividend, `[sp+2..5]` = divisor (le).
/// Return: `HLDE` = quotient (`__aun_udiv32` / `__aun_udivrem32`) or remainder (`__aun_urem32`).
/// For `__aun_udivrem32`, `[sp+2..5]` (the stacked divisor frame) is overwritten with remainder.
/// Clobbers `A, B, C, F`. Preserves `IX, IY`.
pub(super) fn emit_udiv32_helper(asm: &mut LirEmission) {
    asm.emit_item(crate::lir::LirItem::Blank).unwrap();
    asm.emit_item(crate::lir::LirItem::Label("__aun_udiv32".to_string()))
        .unwrap();
    emit_inst!(asm, Xor, b::r8(Reg8::A)).unwrap();
    emit_inst!(asm, Jr, b::symbol("__aun_udivmod32".to_string())).unwrap();
    asm.emit_item(crate::lir::LirItem::Label("__aun_urem32".to_string()))
        .unwrap();
    emit_inst!(asm, Ld, b::r8(Reg8::A), b::imm(1)).unwrap();
    emit_inst!(asm, Jr, b::symbol("__aun_udivmod32".to_string())).unwrap();
    asm.emit_item(crate::lir::LirItem::Label("__aun_udivrem32".to_string()))
        .unwrap();
    emit_inst!(asm, Ld, b::r8(Reg8::A), b::imm(2)).unwrap();
    asm.emit_item(crate::lir::LirItem::Label("__aun_udivmod32".to_string()))
        .unwrap();
    emit_inst!(asm, Push, b::r16(Reg16::IY)).unwrap();
    emit_inst!(asm, Ld, b::r16(Reg16::BC), b::imm(0)).unwrap();
    emit_inst!(asm, Push, b::r16(Reg16::BC)).unwrap();
    emit_inst!(asm, Push, b::r16(Reg16::BC)).unwrap();
    emit_inst!(asm, Ld, b::r16(Reg16::IY), b::imm(0)).unwrap();
    emit_inst!(asm, Add, b::r16(Reg16::IY), b::r16(Reg16::SP)).unwrap();
    emit_inst!(asm, Ld, b::r8(Reg8::C), b::r8(Reg8::A)).unwrap();
    emit_inst!(asm, Ld, b::r8(Reg8::B), b::imm(32)).unwrap();
    asm.emit_item(crate::lir::LirItem::Label("__aun_udiv32_lp".to_string()))
        .unwrap();
    emit_inst!(asm, Sla, b::r8(Reg8::E)).unwrap();
    emit_inst!(asm, Rl, b::r8(Reg8::D)).unwrap();
    emit_inst!(asm, Rl, b::r8(Reg8::L)).unwrap();
    emit_inst!(asm, Rl, b::r8(Reg8::H)).unwrap();
    emit_inst!(
        asm,
        Rl,
        b::index_arg(crate::lir::IndexReg::IY, b::imm(0), false,)
    )
    .unwrap();
    emit_inst!(
        asm,
        Rl,
        b::index_arg(crate::lir::IndexReg::IY, b::imm(1), false,)
    )
    .unwrap();
    emit_inst!(
        asm,
        Rl,
        b::index_arg(crate::lir::IndexReg::IY, b::imm(2), false,)
    )
    .unwrap();
    emit_inst!(
        asm,
        Rl,
        b::index_arg(crate::lir::IndexReg::IY, b::imm(3), false,)
    )
    .unwrap();
    emit_inst!(
        asm,
        Jr,
        b::r8(Reg8::C),
        b::symbol("__aun_udiv32_do_sub".to_string())
    )
    .unwrap();
    emit_inst!(
        asm,
        Ld,
        b::r8(Reg8::A),
        b::index_arg(crate::lir::IndexReg::IY, b::imm(3), false)
    )
    .unwrap();
    emit_inst!(
        asm,
        Cp,
        b::index_arg(crate::lir::IndexReg::IY, b::imm(11), false,)
    )
    .unwrap();
    emit_inst!(
        asm,
        Jr,
        b::r8(Reg8::C),
        b::symbol("__aun_udiv32_no_sub".to_string())
    )
    .unwrap();
    emit_inst!(
        asm,
        Jr,
        b::symbol("nz".to_string()),
        b::symbol("__aun_udiv32_do_sub".to_string())
    )
    .unwrap();
    emit_inst!(
        asm,
        Ld,
        b::r8(Reg8::A),
        b::index_arg(crate::lir::IndexReg::IY, b::imm(2), false)
    )
    .unwrap();
    emit_inst!(
        asm,
        Cp,
        b::index_arg(crate::lir::IndexReg::IY, b::imm(10), false,)
    )
    .unwrap();
    emit_inst!(
        asm,
        Jr,
        b::r8(Reg8::C),
        b::symbol("__aun_udiv32_no_sub".to_string())
    )
    .unwrap();
    emit_inst!(
        asm,
        Jr,
        b::symbol("nz".to_string()),
        b::symbol("__aun_udiv32_do_sub".to_string())
    )
    .unwrap();
    emit_inst!(
        asm,
        Ld,
        b::r8(Reg8::A),
        b::index_arg(crate::lir::IndexReg::IY, b::imm(1), false)
    )
    .unwrap();
    emit_inst!(
        asm,
        Cp,
        b::index_arg(crate::lir::IndexReg::IY, b::imm(9), false,)
    )
    .unwrap();
    emit_inst!(
        asm,
        Jr,
        b::r8(Reg8::C),
        b::symbol("__aun_udiv32_no_sub".to_string())
    )
    .unwrap();
    emit_inst!(
        asm,
        Jr,
        b::symbol("nz".to_string()),
        b::symbol("__aun_udiv32_do_sub".to_string())
    )
    .unwrap();
    emit_inst!(
        asm,
        Ld,
        b::r8(Reg8::A),
        b::index_arg(crate::lir::IndexReg::IY, b::imm(0), false)
    )
    .unwrap();
    emit_inst!(
        asm,
        Cp,
        b::index_arg(crate::lir::IndexReg::IY, b::imm(8), false,)
    )
    .unwrap();
    emit_inst!(
        asm,
        Jr,
        b::r8(Reg8::C),
        b::symbol("__aun_udiv32_no_sub".to_string())
    )
    .unwrap();
    asm.emit_item(crate::lir::LirItem::Label(
        "__aun_udiv32_do_sub".to_string(),
    ))
    .unwrap();
    emit_inst!(
        asm,
        Ld,
        b::r8(Reg8::A),
        b::index_arg(crate::lir::IndexReg::IY, b::imm(0), false)
    )
    .unwrap();
    emit_inst!(
        asm,
        Sub,
        b::index_arg(crate::lir::IndexReg::IY, b::imm(8), false,)
    )
    .unwrap();
    emit_inst!(
        asm,
        Ld,
        b::index_arg(crate::lir::IndexReg::IY, b::imm(0), false),
        b::r8(Reg8::A)
    )
    .unwrap();
    emit_inst!(
        asm,
        Ld,
        b::r8(Reg8::A),
        b::index_arg(crate::lir::IndexReg::IY, b::imm(1), false)
    )
    .unwrap();
    emit_inst!(
        asm,
        Sbc,
        b::r8(Reg8::A),
        b::index_arg(crate::lir::IndexReg::IY, b::imm(9), false)
    )
    .unwrap();
    emit_inst!(
        asm,
        Ld,
        b::index_arg(crate::lir::IndexReg::IY, b::imm(1), false),
        b::r8(Reg8::A)
    )
    .unwrap();
    emit_inst!(
        asm,
        Ld,
        b::r8(Reg8::A),
        b::index_arg(crate::lir::IndexReg::IY, b::imm(2), false)
    )
    .unwrap();
    emit_inst!(
        asm,
        Sbc,
        b::r8(Reg8::A),
        b::index_arg(crate::lir::IndexReg::IY, b::imm(10), false)
    )
    .unwrap();
    emit_inst!(
        asm,
        Ld,
        b::index_arg(crate::lir::IndexReg::IY, b::imm(2), false),
        b::r8(Reg8::A)
    )
    .unwrap();
    emit_inst!(
        asm,
        Ld,
        b::r8(Reg8::A),
        b::index_arg(crate::lir::IndexReg::IY, b::imm(3), false)
    )
    .unwrap();
    emit_inst!(
        asm,
        Sbc,
        b::r8(Reg8::A),
        b::index_arg(crate::lir::IndexReg::IY, b::imm(11), false)
    )
    .unwrap();
    emit_inst!(
        asm,
        Ld,
        b::index_arg(crate::lir::IndexReg::IY, b::imm(3), false),
        b::r8(Reg8::A)
    )
    .unwrap();
    emit_inst!(asm, Inc, b::r8(Reg8::E)).unwrap();
    asm.emit_item(crate::lir::LirItem::Label(
        "__aun_udiv32_no_sub".to_string(),
    ))
    .unwrap();
    emit_inst!(asm, Djnz, b::symbol("__aun_udiv32_lp".to_string())).unwrap();
    emit_inst!(asm, Bit, b::imm(0), b::r8(Reg8::C)).unwrap();
    emit_inst!(
        asm,
        Jr,
        b::symbol("nz".to_string()),
        b::symbol("__aun_udiv32_want_rem".to_string())
    )
    .unwrap();
    emit_inst!(asm, Bit, b::imm(1), b::r8(Reg8::C)).unwrap();
    emit_inst!(
        asm,
        Jr,
        b::symbol("z".to_string()),
        b::symbol("__aun_udiv32_done".to_string())
    )
    .unwrap();
    emit_inst!(
        asm,
        Ld,
        b::r8(Reg8::A),
        b::index_arg(crate::lir::IndexReg::IY, b::imm(0), false)
    )
    .unwrap();
    emit_inst!(
        asm,
        Ld,
        b::index_arg(crate::lir::IndexReg::IY, b::imm(8), false),
        b::r8(Reg8::A)
    )
    .unwrap();
    emit_inst!(
        asm,
        Ld,
        b::r8(Reg8::A),
        b::index_arg(crate::lir::IndexReg::IY, b::imm(1), false)
    )
    .unwrap();
    emit_inst!(
        asm,
        Ld,
        b::index_arg(crate::lir::IndexReg::IY, b::imm(9), false),
        b::r8(Reg8::A)
    )
    .unwrap();
    emit_inst!(
        asm,
        Ld,
        b::r8(Reg8::A),
        b::index_arg(crate::lir::IndexReg::IY, b::imm(2), false)
    )
    .unwrap();
    emit_inst!(
        asm,
        Ld,
        b::index_arg(crate::lir::IndexReg::IY, b::imm(10), false),
        b::r8(Reg8::A)
    )
    .unwrap();
    emit_inst!(
        asm,
        Ld,
        b::r8(Reg8::A),
        b::index_arg(crate::lir::IndexReg::IY, b::imm(3), false)
    )
    .unwrap();
    emit_inst!(
        asm,
        Ld,
        b::index_arg(crate::lir::IndexReg::IY, b::imm(11), false),
        b::r8(Reg8::A)
    )
    .unwrap();
    emit_inst!(asm, Jr, b::symbol("__aun_udiv32_done".to_string())).unwrap();
    asm.emit_item(crate::lir::LirItem::Label(
        "__aun_udiv32_want_rem".to_string(),
    ))
    .unwrap();
    emit_inst!(
        asm,
        Ld,
        b::r8(Reg8::E),
        b::index_arg(crate::lir::IndexReg::IY, b::imm(0), false)
    )
    .unwrap();
    emit_inst!(
        asm,
        Ld,
        b::r8(Reg8::D),
        b::index_arg(crate::lir::IndexReg::IY, b::imm(1), false)
    )
    .unwrap();
    emit_inst!(
        asm,
        Ld,
        b::r8(Reg8::L),
        b::index_arg(crate::lir::IndexReg::IY, b::imm(2), false)
    )
    .unwrap();
    emit_inst!(
        asm,
        Ld,
        b::r8(Reg8::H),
        b::index_arg(crate::lir::IndexReg::IY, b::imm(3), false)
    )
    .unwrap();
    asm.emit_item(crate::lir::LirItem::Label("__aun_udiv32_done".to_string()))
        .unwrap();
    emit_inst!(asm, Pop, b::r16(Reg16::BC)).unwrap();
    emit_inst!(asm, Pop, b::r16(Reg16::BC)).unwrap();
    emit_inst!(asm, Pop, b::r16(Reg16::IY)).unwrap();
    emit_inst!(asm, Ret).unwrap();
}

/// Emits `__aun_sdiv32` and `__aun_srem32` wrapping `__aun_udiv32`/`__aun_urem32`.
/// Truncates toward zero; remainder carries dividend sign.
/// Clobbers `A, B, C, F`. Preserves `IX, IY`.
pub(super) fn emit_sdiv32_helper(asm: &mut LirEmission) {
    asm.emit_item(crate::lir::LirItem::Blank).unwrap();
    asm.emit_item(crate::lir::LirItem::Label("__aun_sdiv32".to_string()))
        .unwrap();
    emit_inst!(asm, Ld, b::r8(Reg8::C), b::imm(0)).unwrap();
    emit_inst!(asm, Jr, b::symbol("__aun_sdivmod32".to_string())).unwrap();
    asm.emit_item(crate::lir::LirItem::Label("__aun_srem32".to_string()))
        .unwrap();
    emit_inst!(asm, Ld, b::r8(Reg8::C), b::imm(1)).unwrap();
    asm.emit_item(crate::lir::LirItem::Label("__aun_sdivmod32".to_string()))
        .unwrap();
    emit_inst!(asm, Push, b::r16(Reg16::IY)).unwrap();
    emit_inst!(asm, Ld, b::r16(Reg16::IY), b::imm(0)).unwrap();
    emit_inst!(asm, Add, b::r16(Reg16::IY), b::r16(Reg16::SP)).unwrap();
    emit_inst!(asm, Bit, b::imm(7), b::r8(Reg8::H)).unwrap();
    emit_inst!(
        asm,
        Jr,
        b::symbol("z".to_string()),
        b::symbol("__aun_sdiv_lhs_ok".to_string())
    )
    .unwrap();
    emit_inst!(asm, Set, b::imm(1), b::r8(Reg8::C)).unwrap();
    emit_inst!(asm, Set, b::imm(2), b::r8(Reg8::C)).unwrap();
    emit_inst!(asm, Call, b::symbol("__aun_neg_hlde".to_string())).unwrap();
    asm.emit_item(crate::lir::LirItem::Label("__aun_sdiv_lhs_ok".to_string()))
        .unwrap();
    emit_inst!(
        asm,
        Ld,
        b::r8(Reg8::A),
        b::index_arg(crate::lir::IndexReg::IY, b::imm(7), false)
    )
    .unwrap();
    emit_inst!(asm, Bit, b::imm(7), b::r8(Reg8::A)).unwrap();
    emit_inst!(
        asm,
        Jr,
        b::symbol("z".to_string()),
        b::symbol("__aun_sdiv_rhs_ok".to_string())
    )
    .unwrap();
    emit_inst!(asm, Ld, b::r8(Reg8::A), b::r8(Reg8::C)).unwrap();
    emit_inst!(asm, Xor, b::imm(4)).unwrap();
    emit_inst!(asm, Ld, b::r8(Reg8::C), b::r8(Reg8::A)).unwrap();
    emit_inst!(asm, Xor, b::r8(Reg8::A)).unwrap();
    emit_inst!(
        asm,
        Sub,
        b::index_arg(crate::lir::IndexReg::IY, b::imm(4), false,)
    )
    .unwrap();
    emit_inst!(
        asm,
        Ld,
        b::index_arg(crate::lir::IndexReg::IY, b::imm(4), false),
        b::r8(Reg8::A)
    )
    .unwrap();
    emit_inst!(asm, Ld, b::r8(Reg8::A), b::imm(0)).unwrap();
    emit_inst!(
        asm,
        Sbc,
        b::r8(Reg8::A),
        b::index_arg(crate::lir::IndexReg::IY, b::imm(5), false)
    )
    .unwrap();
    emit_inst!(
        asm,
        Ld,
        b::index_arg(crate::lir::IndexReg::IY, b::imm(5), false),
        b::r8(Reg8::A)
    )
    .unwrap();
    emit_inst!(asm, Ld, b::r8(Reg8::A), b::imm(0)).unwrap();
    emit_inst!(
        asm,
        Sbc,
        b::r8(Reg8::A),
        b::index_arg(crate::lir::IndexReg::IY, b::imm(6), false)
    )
    .unwrap();
    emit_inst!(
        asm,
        Ld,
        b::index_arg(crate::lir::IndexReg::IY, b::imm(6), false),
        b::r8(Reg8::A)
    )
    .unwrap();
    emit_inst!(asm, Ld, b::r8(Reg8::A), b::imm(0)).unwrap();
    emit_inst!(
        asm,
        Sbc,
        b::r8(Reg8::A),
        b::index_arg(crate::lir::IndexReg::IY, b::imm(7), false)
    )
    .unwrap();
    emit_inst!(
        asm,
        Ld,
        b::index_arg(crate::lir::IndexReg::IY, b::imm(7), false),
        b::r8(Reg8::A)
    )
    .unwrap();
    asm.emit_item(crate::lir::LirItem::Label("__aun_sdiv_rhs_ok".to_string()))
        .unwrap();
    emit_inst!(asm, Push, b::r16(Reg16::BC)).unwrap();
    emit_inst!(asm, Ld, b::r8(Reg8::A), b::r8(Reg8::C)).unwrap();
    emit_inst!(
        asm,
        Ld,
        b::r8(Reg8::C),
        b::index_arg(crate::lir::IndexReg::IY, b::imm(6), false)
    )
    .unwrap();
    emit_inst!(
        asm,
        Ld,
        b::r8(Reg8::B),
        b::index_arg(crate::lir::IndexReg::IY, b::imm(7), false)
    )
    .unwrap();
    emit_inst!(asm, Push, b::r16(Reg16::BC)).unwrap();
    emit_inst!(
        asm,
        Ld,
        b::r8(Reg8::C),
        b::index_arg(crate::lir::IndexReg::IY, b::imm(4), false)
    )
    .unwrap();
    emit_inst!(
        asm,
        Ld,
        b::r8(Reg8::B),
        b::index_arg(crate::lir::IndexReg::IY, b::imm(5), false)
    )
    .unwrap();
    emit_inst!(asm, Push, b::r16(Reg16::BC)).unwrap();
    emit_inst!(asm, Bit, b::imm(0), b::r8(Reg8::A)).unwrap();
    emit_inst!(
        asm,
        Jr,
        b::symbol("nz".to_string()),
        b::symbol("__aun_sdiv_call_rem".to_string())
    )
    .unwrap();
    emit_inst!(asm, Call, b::symbol("__aun_udiv32".to_string())).unwrap();
    emit_inst!(asm, Jr, b::symbol("__aun_sdiv_after_call".to_string())).unwrap();
    asm.emit_item(crate::lir::LirItem::Label(
        "__aun_sdiv_call_rem".to_string(),
    ))
    .unwrap();
    emit_inst!(asm, Call, b::symbol("__aun_urem32".to_string())).unwrap();
    asm.emit_item(crate::lir::LirItem::Label(
        "__aun_sdiv_after_call".to_string(),
    ))
    .unwrap();
    emit_inst!(asm, Pop, b::r16(Reg16::BC)).unwrap();
    emit_inst!(asm, Pop, b::r16(Reg16::BC)).unwrap();
    emit_inst!(asm, Pop, b::r16(Reg16::BC)).unwrap();
    emit_inst!(asm, Pop, b::r16(Reg16::IY)).unwrap();
    emit_inst!(asm, Bit, b::imm(0), b::r8(Reg8::C)).unwrap();
    emit_inst!(
        asm,
        Jr,
        b::symbol("nz".to_string()),
        b::symbol("__aun_sdiv_chk_rem".to_string())
    )
    .unwrap();
    emit_inst!(asm, Bit, b::imm(2), b::r8(Reg8::C)).unwrap();
    emit_inst!(asm, Ret, b::symbol("z".to_string())).unwrap();
    emit_inst!(asm, Jr, b::symbol("__aun_neg_hlde".to_string())).unwrap();
    asm.emit_item(crate::lir::LirItem::Label("__aun_sdiv_chk_rem".to_string()))
        .unwrap();
    emit_inst!(asm, Bit, b::imm(1), b::r8(Reg8::C)).unwrap();
    emit_inst!(asm, Ret, b::symbol("z".to_string())).unwrap();
    asm.emit_item(crate::lir::LirItem::Label("__aun_neg_hlde".to_string()))
        .unwrap();
    emit_inst!(asm, Xor, b::r8(Reg8::A)).unwrap();
    emit_inst!(asm, Sub, b::r8(Reg8::E)).unwrap();
    emit_inst!(asm, Ld, b::r8(Reg8::E), b::r8(Reg8::A)).unwrap();
    emit_inst!(asm, Ld, b::r8(Reg8::A), b::imm(0)).unwrap();
    emit_inst!(asm, Sbc, b::r8(Reg8::A), b::r8(Reg8::D)).unwrap();
    emit_inst!(asm, Ld, b::r8(Reg8::D), b::r8(Reg8::A)).unwrap();
    emit_inst!(asm, Ld, b::r8(Reg8::A), b::imm(0)).unwrap();
    emit_inst!(asm, Sbc, b::r8(Reg8::A), b::r8(Reg8::L)).unwrap();
    emit_inst!(asm, Ld, b::r8(Reg8::L), b::r8(Reg8::A)).unwrap();
    emit_inst!(asm, Ld, b::r8(Reg8::A), b::imm(0)).unwrap();
    emit_inst!(asm, Sbc, b::r8(Reg8::A), b::r8(Reg8::H)).unwrap();
    emit_inst!(asm, Ld, b::r8(Reg8::H), b::r8(Reg8::A)).unwrap();
    emit_inst!(asm, Ret).unwrap();
}

/// Emits `__aun_udiv16` and `__aun_urem16`: unsigned 16-bit div/rem.
/// Entry: `HL` = dividend, `DE` = divisor.
/// Return: `HL` = quotient (`__aun_udiv16`) or remainder (`__aun_urem16`).
/// Clobbers `A, B, C, D, E, H, L, F`. Preserves `IX, IY`.
pub(super) fn emit_udiv16_helper(asm: &mut LirEmission) {
    asm.emit_item(crate::lir::LirItem::Blank).unwrap();
    asm.emit_item(crate::lir::LirItem::Label("__aun_udiv16".to_string()))
        .unwrap();
    emit_inst!(asm, Call, b::symbol("__aun_udivmod16".to_string())).unwrap();
    emit_inst!(asm, Ld, b::r8(Reg8::H), b::r8(Reg8::B)).unwrap();
    emit_inst!(asm, Ld, b::r8(Reg8::L), b::r8(Reg8::C)).unwrap();
    emit_inst!(asm, Ret).unwrap();
    asm.emit_item(crate::lir::LirItem::Label("__aun_urem16".to_string()))
        .unwrap();
    asm.emit_item(crate::lir::LirItem::Label("__aun_udivmod16".to_string()))
        .unwrap();
    emit_inst!(asm, Ld, b::r8(Reg8::B), b::r8(Reg8::H)).unwrap();
    emit_inst!(asm, Ld, b::r8(Reg8::C), b::r8(Reg8::L)).unwrap();
    emit_inst!(asm, Ld, b::r16(Reg16::HL), b::imm(0)).unwrap();
    emit_inst!(asm, Ld, b::r8(Reg8::A), b::imm(16)).unwrap();
    asm.emit_item(crate::lir::LirItem::Label("__aun_udiv16_lp".to_string()))
        .unwrap();
    emit_inst!(asm, Sla, b::r8(Reg8::C)).unwrap();
    emit_inst!(asm, Rl, b::r8(Reg8::B)).unwrap();
    emit_inst!(asm, Adc, b::r16(Reg16::HL), b::r16(Reg16::HL)).unwrap();
    emit_inst!(asm, Or, b::r8(Reg8::A)).unwrap();
    emit_inst!(asm, Sbc, b::r16(Reg16::HL), b::r16(Reg16::DE)).unwrap();
    emit_inst!(
        asm,
        Jr,
        b::symbol("nc".to_string()),
        b::symbol("__aun_udiv16_set".to_string())
    )
    .unwrap();
    emit_inst!(asm, Add, b::r16(Reg16::HL), b::r16(Reg16::DE)).unwrap();
    emit_inst!(asm, Jr, b::symbol("__aun_udiv16_next".to_string())).unwrap();
    asm.emit_item(crate::lir::LirItem::Label("__aun_udiv16_set".to_string()))
        .unwrap();
    emit_inst!(asm, Inc, b::r8(Reg8::C)).unwrap();
    asm.emit_item(crate::lir::LirItem::Label("__aun_udiv16_next".to_string()))
        .unwrap();
    emit_inst!(asm, Dec, b::r8(Reg8::A)).unwrap();
    emit_inst!(
        asm,
        Jr,
        b::symbol("nz".to_string()),
        b::symbol("__aun_udiv16_lp".to_string())
    )
    .unwrap();
    emit_inst!(asm, Ret).unwrap();
}

/// Emits `__aun_sdiv16` and `__aun_srem16` wrapping `__aun_udivmod16`.
/// Entry: `HL` = dividend, `DE` = divisor.
/// Return: `HL` = signed quotient (`__aun_sdiv16`) or remainder (`__aun_srem16`, dividend sign).
/// Clobbers `A, B, C, D, E, H, L, F`. Preserves `IX, IY`.
pub(super) fn emit_sdiv16_helper(asm: &mut LirEmission) {
    asm.emit_item(crate::lir::LirItem::Blank).unwrap();
    asm.emit_item(crate::lir::LirItem::Label("__aun_sdiv16".to_string()))
        .unwrap();
    emit_inst!(asm, Ld, b::r8(Reg8::A), b::r8(Reg8::H)).unwrap();
    emit_inst!(asm, Xor, b::r8(Reg8::D)).unwrap();
    emit_inst!(asm, Push, b::r16(Reg16::AF)).unwrap();
    emit_inst!(asm, Call, b::symbol("__aun_sdivmod16_abs".to_string())).unwrap();
    emit_inst!(asm, Ld, b::r8(Reg8::H), b::r8(Reg8::B)).unwrap();
    emit_inst!(asm, Ld, b::r8(Reg8::L), b::r8(Reg8::C)).unwrap();
    emit_inst!(asm, Pop, b::r16(Reg16::AF)).unwrap();
    emit_inst!(asm, Bit, b::imm(7), b::r8(Reg8::A)).unwrap();
    emit_inst!(asm, Ret, b::symbol("z".to_string())).unwrap();
    emit_inst!(asm, Jr, b::symbol("__aun_neg_hl".to_string())).unwrap();
    asm.emit_item(crate::lir::LirItem::Label("__aun_srem16".to_string()))
        .unwrap();
    emit_inst!(asm, Ld, b::r8(Reg8::A), b::r8(Reg8::H)).unwrap();
    emit_inst!(asm, Push, b::r16(Reg16::AF)).unwrap();
    emit_inst!(asm, Call, b::symbol("__aun_sdivmod16_abs".to_string())).unwrap();
    emit_inst!(asm, Pop, b::r16(Reg16::AF)).unwrap();
    emit_inst!(asm, Bit, b::imm(7), b::r8(Reg8::A)).unwrap();
    emit_inst!(asm, Ret, b::symbol("z".to_string())).unwrap();
    emit_inst!(asm, Jr, b::symbol("__aun_neg_hl".to_string())).unwrap();
    asm.emit_item(crate::lir::LirItem::Label(
        "__aun_sdivmod16_abs".to_string(),
    ))
    .unwrap();
    emit_inst!(asm, Bit, b::imm(7), b::r8(Reg8::H)).unwrap();
    emit_inst!(
        asm,
        Jr,
        b::symbol("z".to_string()),
        b::symbol("__aun_sdiv16_lhs_ok".to_string())
    )
    .unwrap();
    emit_inst!(asm, Call, b::symbol("__aun_neg_hl".to_string())).unwrap();
    asm.emit_item(crate::lir::LirItem::Label(
        "__aun_sdiv16_lhs_ok".to_string(),
    ))
    .unwrap();
    emit_inst!(asm, Bit, b::imm(7), b::r8(Reg8::D)).unwrap();
    emit_inst!(
        asm,
        Jr,
        b::symbol("z".to_string()),
        b::symbol("__aun_sdiv16_rhs_ok".to_string())
    )
    .unwrap();
    emit_inst!(asm, Ex, b::r16(Reg16::DE), b::r16(Reg16::HL)).unwrap();
    emit_inst!(asm, Call, b::symbol("__aun_neg_hl".to_string())).unwrap();
    emit_inst!(asm, Ex, b::r16(Reg16::DE), b::r16(Reg16::HL)).unwrap();
    asm.emit_item(crate::lir::LirItem::Label(
        "__aun_sdiv16_rhs_ok".to_string(),
    ))
    .unwrap();
    emit_inst!(asm, Jp, b::symbol("__aun_udivmod16".to_string())).unwrap();
    asm.emit_item(crate::lir::LirItem::Label("__aun_neg_hl".to_string()))
        .unwrap();
    emit_inst!(asm, Xor, b::r8(Reg8::A)).unwrap();
    emit_inst!(asm, Sub, b::r8(Reg8::L)).unwrap();
    emit_inst!(asm, Ld, b::r8(Reg8::L), b::r8(Reg8::A)).unwrap();
    emit_inst!(asm, Sbc, b::r8(Reg8::A), b::r8(Reg8::A)).unwrap();
    emit_inst!(asm, Sub, b::r8(Reg8::H)).unwrap();
    emit_inst!(asm, Ld, b::r8(Reg8::H), b::r8(Reg8::A)).unwrap();
    emit_inst!(asm, Ret).unwrap();
}

/// Emits `__aun_udiv8` and `__aun_urem8`: unsigned 8-bit div/rem.
/// Entry: `A` = dividend, `E` = divisor.
/// Return: `A` = quotient (`__aun_udiv8`) or remainder (`__aun_urem8`).
/// Clobbers `A, B, D, E, F`. Preserves `BC`'s `C` (clobbers `B`), `HL, IX, IY`.
pub(super) fn emit_udiv8_helper(asm: &mut LirEmission) {
    asm.emit_item(crate::lir::LirItem::Blank).unwrap();
    asm.emit_item(crate::lir::LirItem::Label("__aun_udiv8".to_string()))
        .unwrap();
    emit_inst!(asm, Call, b::symbol("__aun_udivmod8".to_string())).unwrap();
    emit_inst!(asm, Ld, b::r8(Reg8::A), b::r8(Reg8::D)).unwrap();
    emit_inst!(asm, Ret).unwrap();
    asm.emit_item(crate::lir::LirItem::Label("__aun_urem8".to_string()))
        .unwrap();
    asm.emit_item(crate::lir::LirItem::Label("__aun_udivmod8".to_string()))
        .unwrap();
    emit_inst!(asm, Ld, b::r8(Reg8::D), b::r8(Reg8::A)).unwrap();
    emit_inst!(asm, Xor, b::r8(Reg8::A)).unwrap();
    emit_inst!(asm, Ld, b::r8(Reg8::B), b::imm(8)).unwrap();
    asm.emit_item(crate::lir::LirItem::Label("__aun_udiv8_lp".to_string()))
        .unwrap();
    emit_inst!(asm, Sla, b::r8(Reg8::D)).unwrap();
    emit_inst!(asm, Rla).unwrap();
    emit_inst!(asm, Cp, b::r8(Reg8::E)).unwrap();
    emit_inst!(
        asm,
        Jr,
        b::r8(Reg8::C),
        b::symbol("__aun_udiv8_next".to_string())
    )
    .unwrap();
    emit_inst!(asm, Sub, b::r8(Reg8::E)).unwrap();
    emit_inst!(asm, Inc, b::r8(Reg8::D)).unwrap();
    asm.emit_item(crate::lir::LirItem::Label("__aun_udiv8_next".to_string()))
        .unwrap();
    emit_inst!(asm, Djnz, b::symbol("__aun_udiv8_lp".to_string())).unwrap();
    emit_inst!(asm, Ret).unwrap();
}

/// Emits `__aun_sdiv8` and `__aun_srem8` wrapping `__aun_udivmod8`.
/// Entry: `A` = dividend, `E` = divisor.
/// Return: `A` = signed quotient (`__aun_sdiv8`) or remainder (`__aun_srem8`, dividend sign).
/// Clobbers `A, B, C, D, E, F`. Preserves `HL, IX, IY`.
pub(super) fn emit_sdiv8_helper(asm: &mut LirEmission) {
    asm.emit_item(crate::lir::LirItem::Blank).unwrap();
    asm.emit_item(crate::lir::LirItem::Label("__aun_sdiv8".to_string()))
        .unwrap();
    emit_inst!(asm, Ld, b::r8(Reg8::C), b::r8(Reg8::A)).unwrap();
    emit_inst!(asm, Xor, b::r8(Reg8::E)).unwrap();
    emit_inst!(asm, Push, b::r16(Reg16::AF)).unwrap();
    emit_inst!(asm, Ld, b::r8(Reg8::A), b::r8(Reg8::C)).unwrap();
    emit_inst!(asm, Call, b::symbol("__aun_sdivmod8_abs".to_string())).unwrap();
    emit_inst!(asm, Ld, b::r8(Reg8::A), b::r8(Reg8::D)).unwrap();
    emit_inst!(asm, Pop, b::r16(Reg16::BC)).unwrap();
    emit_inst!(asm, Bit, b::imm(7), b::r8(Reg8::B)).unwrap();
    emit_inst!(asm, Ret, b::symbol("z".to_string())).unwrap();
    emit_inst!(asm, Neg).unwrap();
    emit_inst!(asm, Ret).unwrap();
    asm.emit_item(crate::lir::LirItem::Label("__aun_srem8".to_string()))
        .unwrap();
    emit_inst!(asm, Push, b::r16(Reg16::AF)).unwrap();
    emit_inst!(asm, Call, b::symbol("__aun_sdivmod8_abs".to_string())).unwrap();
    emit_inst!(asm, Pop, b::r16(Reg16::BC)).unwrap();
    emit_inst!(asm, Bit, b::imm(7), b::r8(Reg8::B)).unwrap();
    emit_inst!(asm, Ret, b::symbol("z".to_string())).unwrap();
    emit_inst!(asm, Neg).unwrap();
    emit_inst!(asm, Ret).unwrap();
    asm.emit_item(crate::lir::LirItem::Label("__aun_sdivmod8_abs".to_string()))
        .unwrap();
    emit_inst!(asm, Bit, b::imm(7), b::r8(Reg8::A)).unwrap();
    emit_inst!(
        asm,
        Jr,
        b::symbol("z".to_string()),
        b::symbol("__aun_sdiv8_lhs_ok".to_string())
    )
    .unwrap();
    emit_inst!(asm, Neg).unwrap();
    asm.emit_item(crate::lir::LirItem::Label("__aun_sdiv8_lhs_ok".to_string()))
        .unwrap();
    emit_inst!(asm, Bit, b::imm(7), b::r8(Reg8::E)).unwrap();
    emit_inst!(
        asm,
        Jr,
        b::symbol("z".to_string()),
        b::symbol("__aun_sdiv8_rhs_ok".to_string())
    )
    .unwrap();
    emit_inst!(asm, Ld, b::r8(Reg8::C), b::r8(Reg8::A)).unwrap();
    emit_inst!(asm, Ld, b::r8(Reg8::A), b::r8(Reg8::E)).unwrap();
    emit_inst!(asm, Neg).unwrap();
    emit_inst!(asm, Ld, b::r8(Reg8::E), b::r8(Reg8::A)).unwrap();
    emit_inst!(asm, Ld, b::r8(Reg8::A), b::r8(Reg8::C)).unwrap();
    asm.emit_item(crate::lir::LirItem::Label("__aun_sdiv8_rhs_ok".to_string()))
        .unwrap();
    emit_inst!(asm, Jp, b::symbol("__aun_udivmod8".to_string())).unwrap();
}

/// Emits `__aun_mul8`: unsigned/wrapping 8x8->8 multiply.
/// Entry: `A` = lhs, `E` = rhs.
/// Return: `A` = low 8 bits of product. Clobbers `B, D, E, F`. Preserves `C, HL, IX, IY`.
pub(super) fn emit_mul8_helper(asm: &mut LirEmission) {
    asm.emit_item(crate::lir::LirItem::Blank).unwrap();
    asm.emit_item(crate::lir::LirItem::Label("__aun_mul8".to_string()))
        .unwrap();
    emit_inst!(asm, Ld, b::r8(Reg8::D), b::r8(Reg8::A)).unwrap();
    emit_inst!(asm, Xor, b::r8(Reg8::A)).unwrap();
    emit_inst!(asm, Ld, b::r8(Reg8::B), b::imm(8)).unwrap();
    asm.emit_item(crate::lir::LirItem::Label("__aun_mul8_lp".to_string()))
        .unwrap();
    emit_inst!(asm, Srl, b::r8(Reg8::D)).unwrap();
    emit_inst!(
        asm,
        Jr,
        b::symbol("nc".to_string()),
        b::symbol("__aun_mul8_skip".to_string())
    )
    .unwrap();
    emit_inst!(asm, Add, b::r8(Reg8::A), b::r8(Reg8::E)).unwrap();
    asm.emit_item(crate::lir::LirItem::Label("__aun_mul8_skip".to_string()))
        .unwrap();
    emit_inst!(asm, Sla, b::r8(Reg8::E)).unwrap();
    emit_inst!(asm, Djnz, b::symbol("__aun_mul8_lp".to_string())).unwrap();
    emit_inst!(asm, Ret).unwrap();
}

/// Emits `__aun_udivrem32_8`: register-only unsigned `u32 / u8` div/rem (`divisor` in `1..=255`).
/// Entry: `HLDE` = 32-bit unsigned dividend, `C` = non-zero 8-bit unsigned divisor.
/// Return: `HLDE` = 32-bit quotient, `A` = 8-bit remainder.
/// Clobbers `B, F`. Preserves `C, IX, IY` (0 stack, 0 RAM, 0 `IY`).
pub(super) fn emit_udiv32_8_helper(asm: &mut LirEmission) {
    asm.emit_item(crate::lir::LirItem::Blank).unwrap();
    asm.emit_item(crate::lir::LirItem::Label("__aun_udivrem32_8".to_string()))
        .unwrap();
    emit_inst!(asm, Xor, b::r8(Reg8::A)).unwrap();
    emit_inst!(asm, Ld, b::r8(Reg8::B), b::imm(32)).unwrap();
    asm.emit_item(crate::lir::LirItem::Label(
        "__aun_udivrem32_8_lp".to_string(),
    ))
    .unwrap();
    emit_inst!(asm, Sla, b::r8(Reg8::E)).unwrap();
    emit_inst!(asm, Rl, b::r8(Reg8::D)).unwrap();
    emit_inst!(asm, Rl, b::r8(Reg8::L)).unwrap();
    emit_inst!(asm, Rl, b::r8(Reg8::H)).unwrap();
    emit_inst!(asm, Rla).unwrap();
    emit_inst!(
        asm,
        Jr,
        b::r8(Reg8::C),
        b::symbol("__aun_udivrem32_8_sub".to_string())
    )
    .unwrap();
    emit_inst!(asm, Cp, b::r8(Reg8::C)).unwrap();
    emit_inst!(
        asm,
        Jr,
        b::r8(Reg8::C),
        b::symbol("__aun_udivrem32_8_next".to_string())
    )
    .unwrap();
    asm.emit_item(crate::lir::LirItem::Label(
        "__aun_udivrem32_8_sub".to_string(),
    ))
    .unwrap();
    emit_inst!(asm, Sub, b::r8(Reg8::C)).unwrap();
    emit_inst!(asm, Inc, b::r8(Reg8::E)).unwrap();
    asm.emit_item(crate::lir::LirItem::Label(
        "__aun_udivrem32_8_next".to_string(),
    ))
    .unwrap();
    emit_inst!(asm, Djnz, b::symbol("__aun_udivrem32_8_lp".to_string())).unwrap();
    emit_inst!(asm, Ret).unwrap();
}

/// Returns `true` if `state_id` owns any mutable non-ROM `#[zero_on_enter]` buffer.
pub(super) fn has_zero_state_buffers(program: &IrProgram, machine_id: u32, state_id: u8) -> bool {
    program.globals.iter().any(|g| {
        g.owner_state == Some((machine_id, state_id))
            && g.zero_on_enter
            && !g.in_rom
            && !g.is_extern
            && program.type_size(&g.ty) > 0
    })
}

/// Emits Z80 zero-initialization sequences for any `#[zero_on_enter]` state buffers
/// belonging to states in `enter_states`. Clobbers `A`, `HL`, `DE`, `BC` when returning `true`.
pub(super) fn emit_zero_state_buffers(
    asm: &mut LirEmission,
    program: &IrProgram,
    layout: &crate::uchiguri::RamLayout,
    machine_id: u32,
    enter_states: &[u8],
    use_memzero_helper: bool,
    runtime_needs: Option<&mut super::RuntimeNeeds>,
) -> bool {
    let mut emitted = false;
    let mut needs = runtime_needs;
    for entry in &layout.global_entries {
        if entry.size == 0 {
            continue;
        }
        let Some(g) = program.globals.get(entry.global_id as usize) else {
            continue;
        };
        if !g.zero_on_enter || g.in_rom || g.is_extern {
            continue;
        }
        let Some((mid, sid)) = g.owner_state else {
            continue;
        };
        if mid != machine_id || !enter_states.contains(&sid) {
            continue;
        }
        let (addr_expr, addr_next) = if g.fixed_addr.is_none() && g.space.is_none() {
            (
                super::fmt_uchiguri_imm(layout.ram_base, entry.addr),
                super::fmt_uchiguri_imm(layout.ram_base, entry.addr.wrapping_add(1)),
            )
        } else {
            (b::imm(entry.addr), b::imm(entry.addr.wrapping_add(1)))
        };
        match entry.size {
            1 => {
                emit_inst!(asm, Xor, b::r8(Reg8::A)).unwrap();
                emit_inst!(asm, Ld, b::mem(b::arg(&addr_expr)), b::r8(Reg8::A)).unwrap();
            }
            2 => {
                emit_inst!(asm, Ld, b::r16(Reg16::HL), b::imm(0)).unwrap();
                emit_inst!(asm, Ld, b::mem(b::arg(&addr_expr)), b::r16(Reg16::HL)).unwrap();
            }
            n if use_memzero_helper && n >= 5 => {
                emit_inst!(asm, Ld, b::r16(Reg16::HL), b::arg(&addr_expr)).unwrap();
                if n <= 256 {
                    if let Some(rn) = needs.as_deref_mut() {
                        rn.memzero8 = true;
                    }
                    let cnt = ((n - 1) & 0xFF) as u8;
                    emit_inst!(asm, Ld, b::r8(Reg8::A), b::arg(&cnt)).unwrap();
                    emit_inst!(asm, Call, b::symbol("__aun_memzero8".to_string())).unwrap();
                } else {
                    if let Some(rn) = needs.as_deref_mut() {
                        rn.memzero = true;
                    }
                    emit_inst!(asm, Ld, b::r16(Reg16::BC), b::arg(&(n - 1))).unwrap();
                    emit_inst!(asm, Call, b::symbol("__aun_memzero".to_string())).unwrap();
                }
            }
            n => {
                emit_inst!(asm, Ld, b::r16(Reg16::HL), b::arg(&addr_expr)).unwrap();
                emit_inst!(asm, Ld, b::mem(b::r16(Reg16::HL)), b::imm(0)).unwrap();
                emit_inst!(asm, Ld, b::r16(Reg16::DE), b::arg(&addr_next)).unwrap();
                emit_inst!(asm, Ld, b::r16(Reg16::BC), b::arg(&(n - 1))).unwrap();
                emit_inst!(asm, Ldir).unwrap();
            }
        }
        // Apply any non-zero declared struct field defaults after zero-filling (#131).
        if g.init.len() == entry.size as usize && g.init.iter().any(|&b| b != 0) {
            let is_u = g.fixed_addr.is_none() && g.space.is_none();
            let fmt_mem = |off: u16| {
                let a = entry.addr.wrapping_add(off);
                if is_u {
                    super::fmt_uchiguri_mem(layout.ram_base, a)
                } else {
                    b::mem(b::imm(a))
                }
            };
            let mut i = 0usize;
            while i < g.init.len() {
                if g.init[i] == 0 {
                    i += 1;
                    continue;
                }
                if i + 1 < g.init.len() && g.init[i + 1] != 0 {
                    let w = u16::from_le_bytes([g.init[i], g.init[i + 1]]);
                    let m = fmt_mem(i as u16);
                    emit_inst!(asm, Ld, b::r16(Reg16::HL), b::arg(&w)).unwrap();
                    emit_inst!(asm, Ld, b::arg(&m), b::r16(Reg16::HL)).unwrap();
                    i += 2;
                } else {
                    let m = fmt_mem(i as u16);
                    emit_inst!(asm, Ld, b::r8(Reg8::A), b::arg(&g.init[i])).unwrap();
                    emit_inst!(asm, Ld, b::arg(&m), b::r8(Reg8::A)).unwrap();
                    i += 1;
                }
            }
        }
        emitted = true;
    }
    emitted
}

/// Emits Resident ROM `LoadOp` tables (`__aun_swap_m{mid}_t{to}`) and deduplicated
/// overlay/HSM transition trampolines (`__aun_tr_...`) so cross-overlay and nested
/// transitions execute safely from Resident code without self-overwriting.
#[allow(clippy::too_many_arguments)]
pub(super) fn emit_swap_tables_and_trampolines(
    program: &IrProgram,
    layout: &crate::uchiguri::RamLayout,
    opts: &crate::CompileOptions,
    plan: &crate::overlay::OverlayPlan,
    resolved_overlay_syms: &HashMap<String, u16>,
    resolved_blob_spans: &[(u16, u16)],
    pass1_placeholders: bool,
    trampolines: &std::collections::BTreeSet<super::TrampolineKey>,
    panic_stub: &mut bool,
    asm: &mut LirEmission,
) {
    let swap_fn_sym: Option<String> = program
        .target
        .as_ref()
        .and_then(|t| t.on_swap_fn.as_ref())
        .map(|n| z80_sym(n));

    // 1. Emit per-(machine, target_leaf) ROM LoadOp tables
    if swap_fn_sym.is_some() {
        let mut emitted_tables: std::collections::BTreeSet<(u32, u8)> =
            std::collections::BTreeSet::new();
        for key in trampolines {
            if !emitted_tables.insert((key.machine_id, key.to_state)) {
                continue;
            }
            let all_blobs = plan.blobs_for_enter_chain(program, key.machine_id, None, key.to_state);
            if all_blobs.is_empty() {
                continue;
            }
            asm.emit_item(crate::lir::LirItem::Blank).unwrap();
            asm.emit_item(crate::lir::LirItem::Label(format!(
                "__aun_swap_m{}_t{}",
                key.machine_id, key.to_state
            )))
            .unwrap();
            for &bi in &all_blobs {
                let spec = &plan.blobs[bi];
                let (dst, size) = resolved_blob_spans.get(bi).copied().unwrap_or((0, 0));
                asm.emit_item(crate::lir::LirItem::DataBytes(vec![
                    b::number(b::arg(&spec.blob_id)) as u8,
                    b::number(b::arg(&spec.space_id)) as u8,
                ]))
                .unwrap();
                asm.emit_item(crate::lir::LirItem::DataWords(vec![
                    b::expr(b::arg(&dst)),
                    b::expr(b::arg(&size)),
                ]))
                .unwrap();
            }
        }
    }

    let emit_swap_slice = |asm: &mut LirEmission, mid: u32, to_state: u8, lca: Option<u8>| {
        let enter_blobs = plan.blobs_for_enter_chain(program, mid, lca, to_state);
        if enter_blobs.is_empty() {
            return;
        }
        if let Some(ref ssym) = swap_fn_sym {
            let all_blobs = plan.blobs_for_enter_chain(program, mid, None, to_state);
            let skip = all_blobs.len().saturating_sub(enter_blobs.len());
            let count = enter_blobs.len();
            let tbl_lbl = format!("__aun_swap_m{mid}_t{to_state}");
            if skip == 0 {
                emit_inst!(asm, Ld, b::r16(Reg16::DE), b::arg(&tbl_lbl)).unwrap();
            } else {
                emit_inst!(
                    asm,
                    Ld,
                    b::r16(Reg16::DE),
                    b::offset_arg(b::arg(&tbl_lbl), b::arg(&(skip * 6)), false)
                )
                .unwrap();
            }
            emit_inst!(asm, Ld, b::r16(Reg16::HL), b::arg(&count)).unwrap();
            emit_inst!(asm, Call, b::arg(&ssym)).unwrap();
        } else {
            for &bi in &enter_blobs {
                let spec = &plan.blobs[bi];
                if let Some(ref load_fn) = spec.load_fn {
                    let has_load_sym = program
                        .functions
                        .iter()
                        .any(|f| !f.is_test && &f.name == load_fn)
                        || program.externs.iter().any(|e| &e.name == load_fn);
                    if has_load_sym {
                        let arg_val = if spec.slot_name.is_some() {
                            spec.state_id
                        } else {
                            spec.blob_id
                        };
                        emit_inst!(asm, Ld, b::r8(Reg8::A), b::arg(&arg_val)).unwrap();
                        emit_inst!(asm, Call, b::arg(&load_fn)).unwrap();
                    }
                }
            }
        }
    };

    let emit_copy_tag_smc = |asm: &mut LirEmission,
                             mdef: &MachineDef,
                             key: super::TrampolineKey| {
        if key.copy_end > key.copy_start
            && let Some(stage_base) = layout.machine_stage_addr
        {
            let copy_len = key.copy_end - key.copy_start;
            let src_addr = stage_base.wrapping_add(key.copy_start);
            let dst_off = mdef.payload_offset.wrapping_add(key.copy_start);
            emit_inst!(asm, Pop, b::r16(Reg16::HL)).unwrap();
            emit_inst!(asm, Push, b::r16(Reg16::HL)).unwrap();
            if dst_off > 0 {
                emit_inst!(asm, Ld, b::r16(Reg16::DE), b::arg(&dst_off)).unwrap();
                emit_inst!(asm, Add, b::r16(Reg16::HL), b::r16(Reg16::DE)).unwrap();
            }
            emit_inst!(asm, Ex, b::r16(Reg16::DE), b::r16(Reg16::HL)).unwrap();
            emit_inst!(
                asm,
                Ld,
                b::r16(Reg16::HL),
                b::arg(&(super::fmt_uchiguri_imm(layout.ram_base, src_addr)))
            )
            .unwrap();
            if copy_len == 1 {
                emit_inst!(asm, Ld, b::r8(Reg8::A), b::mem(b::r16(Reg16::HL))).unwrap();
                emit_inst!(asm, Ld, b::mem(b::r16(Reg16::DE)), b::r8(Reg8::A)).unwrap();
            } else {
                emit_inst!(asm, Ld, b::r16(Reg16::BC), b::arg(&copy_len)).unwrap();
                emit_inst!(asm, Ldir).unwrap();
            }
        }

        emit_inst!(asm, Pop, b::r16(Reg16::HL)).unwrap();
        emit_inst!(asm, Push, b::r16(Reg16::HL)).unwrap();
        if mdef.tag_offset > 0 {
            emit_inst!(asm, Ld, b::r16(Reg16::DE), b::arg(&mdef.tag_offset)).unwrap();
            emit_inst!(asm, Add, b::r16(Reg16::HL), b::r16(Reg16::DE)).unwrap();
        }
        emit_inst!(asm, Ld, b::mem(b::r16(Reg16::HL)), b::arg(&key.to_state)).unwrap();
        emit_inst!(asm, Inc, b::r16(Reg16::HL)).unwrap();
        emit_inst!(asm, Ld, b::mem(b::r16(Reg16::HL)), b::imm(0)).unwrap();

        if mdef.smc {
            let methods = smc_methods(mdef);
            let has_boundaries = plan.machine_has_boundaries[key.machine_id as usize];
            if smc_uses_table_binder(mdef, methods.len(), has_boundaries) {
                let tbl_sym = smc_table_label(mdef, key.to_state);
                let tbl_ref = if smc_table_owner_blob(program, plan, key.machine_id, key.to_state)
                    .is_some()
                {
                    if pass1_placeholders {
                        format!("0x{:04X}", 0xE001u16.wrapping_add(key.to_state as u16))
                    } else if let Some(&addr) = resolved_overlay_syms.get(&tbl_sym) {
                        format!("0x{addr:04X}")
                    } else {
                        tbl_sym
                    }
                } else {
                    tbl_sym
                };
                emit_inst!(asm, Ld, b::r16(Reg16::HL), b::arg(&tbl_ref)).unwrap();
                emit_inst!(asm, Call, b::arg(&smc_bind_label(mdef))).unwrap();
            } else {
                for method in methods {
                    let target = mdef.states[key.to_state as usize]
                        .methods
                        .get(&method)
                        .map(|&fid| {
                            super::resolve_fn_target(
                                program,
                                plan,
                                resolved_overlay_syms,
                                pass1_placeholders,
                                fid,
                            )
                        })
                        .unwrap_or_else(|| "__aun_noop_ret".to_string());
                    emit_inst!(asm, Ld, b::r16(Reg16::HL), b::arg(&target)).unwrap();
                    emit_inst!(
                        asm,
                        Ld,
                        b::mem(b::symbol(format!("{}_disp_{}+1", mdef.name, method))),
                        b::r16(Reg16::HL)
                    )
                    .unwrap();
                }
            }
        }
    };

    let emit_enter_chain = |asm: &mut LirEmission, fns: &[u32]| {
        if fns.is_empty() {
            emit_inst!(asm, Ret).unwrap();
            return;
        }
        for (i, &fid) in fns.iter().enumerate() {
            let tgt = super::resolve_fn_target(
                program,
                plan,
                resolved_overlay_syms,
                pass1_placeholders,
                fid,
            );
            if i + 1 < fns.len() {
                emit_inst!(asm, Push, b::r16(Reg16::HL)).unwrap();
                emit_inst!(asm, Call, b::arg(&tgt)).unwrap();
                emit_inst!(asm, Pop, b::r16(Reg16::HL)).unwrap();
            } else {
                emit_inst!(asm, Jp, b::arg(&tgt)).unwrap();
            }
        }
    };

    // 2. Emit each deduplicated Resident transition trampoline
    for &key in trampolines {
        let lbl = key.label();
        let mdef = &program.machines[key.machine_id as usize];
        asm.emit_item(crate::lir::LirItem::Blank).unwrap();
        asm.emit_item(crate::lir::LirItem::Label(format!("{}", lbl)))
            .unwrap();

        if let Some(from) = key.from_state {
            emit_inst!(asm, Push, b::r16(Reg16::HL)).unwrap();
            let lca = mdef.lca(from, key.to_state);
            for anc in mdef.ancestors(from).into_iter().rev() {
                let below_lca = lca.is_none_or(|l| anc != l && mdef.is_ancestor(l, anc));
                if below_lca && let Some(exit_fn) = mdef.states[anc as usize].on_exit {
                    let tgt = super::resolve_fn_target(
                        program,
                        plan,
                        resolved_overlay_syms,
                        pass1_placeholders,
                        exit_fn,
                    );
                    emit_inst!(asm, Pop, b::r16(Reg16::HL)).unwrap();
                    emit_inst!(asm, Push, b::r16(Reg16::HL)).unwrap();
                    emit_inst!(asm, Call, b::arg(&tgt)).unwrap();
                }
            }

            emit_swap_slice(asm, key.machine_id, key.to_state, lca);
            emit_copy_tag_smc(asm, mdef, key);
            let enter_states: Vec<u8> = mdef
                .ancestors(key.to_state)
                .into_iter()
                .filter(|&a| lca.is_none_or(|l| a != l && mdef.is_ancestor(l, a)))
                .collect();
            emit_zero_state_buffers(asm, program, layout, key.machine_id, &enter_states, false, None);
            emit_inst!(asm, Pop, b::r16(Reg16::HL)).unwrap();

            let enter_fns: Vec<u32> = enter_states
                .iter()
                .filter_map(|&a| mdef.states[a as usize].on_enter)
                .collect();
            emit_enter_chain(asm, &enter_fns);
            continue;
        }

        // Dynamic `from_state == None`: HL = maddr, DE = site_id (if check_transitions)
        let has_hierarchy = mdef.states.iter().any(|s| s.parent.is_some());
        let exit_cases: Vec<(u8, Vec<u32>)> =
            if has_hierarchy && mdef.states.iter().any(|s| s.on_exit.is_some()) {
                let mut cases = Vec::new();
                for st in mdef.states.iter().filter(|s| s.is_leaf) {
                    let lca = mdef.lca(st.id, key.to_state);
                    let fns: Vec<u32> = mdef
                        .ancestors(st.id)
                        .into_iter()
                        .rev()
                        .filter(|&a| lca.is_none_or(|l| a != l && mdef.is_ancestor(l, a)))
                        .filter_map(|a| mdef.states[a as usize].on_exit)
                        .collect();
                    if !fns.is_empty() {
                        cases.push((st.id, fns));
                    }
                }
                cases
            } else {
                Vec::new()
            };
        let has_flat_exit = !has_hierarchy && mdef.states.iter().any(|s| s.on_exit.is_some());
        let has_exit_call = has_flat_exit || !exit_cases.is_empty();

        let all_blobs = plan.blobs_for_enter_chain(program, key.machine_id, None, key.to_state);
        let ancs = mdef.ancestors(key.to_state);
        let any_enter = ancs
            .iter()
            .any(|&a| mdef.states[a as usize].on_enter.is_some());
        let any_zero = ancs
            .iter()
            .any(|&a| has_zero_state_buffers(program, key.machine_id, a));
        let need_old_state_for_swap = !all_blobs.is_empty();
        let need_old_state_for_enter = has_hierarchy && (any_enter || any_zero);
        let need_old_state_saved = need_old_state_for_swap || need_old_state_for_enter;
        let need_read_tag =
            opts.check_transitions || !exit_cases.is_empty() || need_old_state_saved;

        if !need_read_tag {
            emit_inst!(asm, Push, b::r16(Reg16::HL)).unwrap();
        } else if mdef.tag_offset == 0 && !opts.check_transitions {
            emit_inst!(asm, Ld, b::r8(Reg8::A), b::mem(b::r16(Reg16::HL))).unwrap();
            if need_old_state_saved {
                emit_inst!(asm, Push, b::r16(Reg16::AF)).unwrap();
            }
            emit_inst!(asm, Push, b::r16(Reg16::HL)).unwrap();
        } else {
            emit_inst!(asm, Push, b::r16(Reg16::HL)).unwrap();
            if mdef.tag_offset > 0 {
                emit_inst!(asm, Ld, b::r16(Reg16::BC), b::arg(&mdef.tag_offset)).unwrap();
                emit_inst!(asm, Add, b::r16(Reg16::HL), b::r16(Reg16::BC)).unwrap();
            }
            emit_inst!(asm, Ld, b::r8(Reg8::A), b::mem(b::r16(Reg16::HL))).unwrap();

            if opts.check_transitions {
                *panic_stub = true;
                emit_inst!(asm, Push, b::r16(Reg16::AF)).unwrap();
                emit_inst!(asm, Add, b::r8(Reg8::A), b::r8(Reg8::A)).unwrap();
                emit_inst!(asm, Ld, b::r8(Reg8::C), b::r8(Reg8::A)).unwrap();
                emit_inst!(asm, Ld, b::r8(Reg8::B), b::imm(0)).unwrap();
                emit_inst!(
                    asm,
                    Ld,
                    b::r16(Reg16::HL),
                    b::symbol(format!("{}_tmask", mdef.name))
                )
                .unwrap();
                emit_inst!(asm, Add, b::r16(Reg16::HL), b::r16(Reg16::BC)).unwrap();
                let bit = key.to_state;
                if bit < 8 {
                    emit_inst!(asm, Ld, b::r8(Reg8::A), b::mem(b::r16(Reg16::HL))).unwrap();
                    emit_inst!(asm, Bit, b::arg(&bit), b::r8(Reg8::A)).unwrap();
                } else {
                    emit_inst!(asm, Inc, b::r16(Reg16::HL)).unwrap();
                    emit_inst!(asm, Ld, b::r8(Reg8::A), b::mem(b::r16(Reg16::HL))).unwrap();
                    emit_inst!(asm, Bit, b::arg(&(bit - 8)), b::r8(Reg8::A)).unwrap();
                }
                emit_inst!(
                    asm,
                    Jr,
                    b::symbol("nz".to_string()),
                    b::symbol(format!("{}_ok", lbl))
                )
                .unwrap();
                emit_inst!(asm, Pop, b::r16(Reg16::AF)).unwrap();
                emit_inst!(asm, Pop, b::r16(Reg16::HL)).unwrap();
                emit_inst!(asm, Ex, b::r16(Reg16::DE), b::r16(Reg16::HL)).unwrap();
                emit_inst!(
                    asm,
                    Ld,
                    b::r8(Reg8::A),
                    b::arg(&(PanicCode::InvalidTransition as u8))
                )
                .unwrap();
                emit_inst!(asm, Call, b::symbol("__aun_panic".to_string())).unwrap();
                asm.emit_item(crate::lir::LirItem::Label(format!("{}_ok", lbl)))
                    .unwrap();
                emit_inst!(asm, Pop, b::r16(Reg16::AF)).unwrap();
            }

            if need_old_state_saved {
                // Keep Stack as [ret_pc, old_state, maddr] with A = old_state
                emit_inst!(asm, Pop, b::r16(Reg16::BC)).unwrap();
                emit_inst!(asm, Push, b::r16(Reg16::AF)).unwrap();
                emit_inst!(asm, Push, b::r16(Reg16::BC)).unwrap();
            }
        }

        // Dynamic bottom-up on_exit
        if has_flat_exit {
            emit_inst!(asm, Pop, b::r16(Reg16::HL)).unwrap();
            emit_inst!(asm, Push, b::r16(Reg16::HL)).unwrap();
            emit_inst!(asm, Call, b::symbol(format!("{}_disp_on_exit", mdef.name))).unwrap();
        } else if !exit_cases.is_empty() {
            for (ci, (sid, fns)) in exit_cases.iter().enumerate() {
                emit_inst!(asm, Cp, b::arg(&sid)).unwrap();
                emit_inst!(
                    asm,
                    Jr,
                    b::symbol("nz".to_string()),
                    b::symbol(format!("{}_ex_nx{}", lbl, ci))
                )
                .unwrap();
                for &fid in fns {
                    let tgt = super::resolve_fn_target(
                        program,
                        plan,
                        resolved_overlay_syms,
                        pass1_placeholders,
                        fid,
                    );
                    emit_inst!(asm, Pop, b::r16(Reg16::HL)).unwrap();
                    emit_inst!(asm, Push, b::r16(Reg16::HL)).unwrap();
                    emit_inst!(asm, Call, b::arg(&tgt)).unwrap();
                }
                emit_inst!(asm, Jp, b::symbol(format!("{}_ex_done", lbl))).unwrap();
                asm.emit_item(crate::lir::LirItem::Label(format!("{}_ex_nx{}", lbl, ci)))
                    .unwrap();
            }
            asm.emit_item(crate::lir::LirItem::Label(format!("{}_ex_done", lbl)))
                .unwrap();
        }

        // Dynamic overlay swap suffix strictly below runtime enclosing-boundary LCA
        if !all_blobs.is_empty() {
            if has_exit_call {
                emit_inst!(asm, Pop, b::r16(Reg16::DE)).unwrap();
                emit_inst!(asm, Pop, b::r16(Reg16::AF)).unwrap();
                emit_inst!(asm, Push, b::r16(Reg16::AF)).unwrap();
                emit_inst!(asm, Push, b::r16(Reg16::DE)).unwrap();
            }
            for (rev_k, &bi) in all_blobs.iter().enumerate().rev() {
                let b_state = plan.blobs[bi].state_id;
                let st_b = &mdef.states[b_state as usize];
                let (lo, hi) = st_b.leaf_range;
                if lo > 0 {
                    emit_inst!(asm, Cp, b::arg(&lo)).unwrap();
                    emit_inst!(
                        asm,
                        Jr,
                        b::r8(Reg8::C),
                        b::symbol(format!("{}_sw_nx{}", lbl, rev_k))
                    )
                    .unwrap();
                }
                if hi < 255 {
                    emit_inst!(asm, Cp, b::arg(&(hi + 1))).unwrap();
                    emit_inst!(
                        asm,
                        Jr,
                        b::symbol("nc".to_string()),
                        b::symbol(format!("{}_sw_nx{}", lbl, rev_k))
                    )
                    .unwrap();
                }
                emit_swap_slice(asm, key.machine_id, key.to_state, Some(b_state));
                emit_inst!(asm, Jp, b::symbol(format!("{}_sw_done", lbl))).unwrap();
                asm.emit_item(crate::lir::LirItem::Label(format!(
                    "{}_sw_nx{}",
                    lbl, rev_k
                )))
                .unwrap();
            }
            emit_swap_slice(asm, key.machine_id, key.to_state, None);
            asm.emit_item(crate::lir::LirItem::Label(format!("{}_sw_done", lbl)))
                .unwrap();
        }

        // Staged copy, tag write, SMC patch
        emit_copy_tag_smc(asm, mdef, key);

        // Pop maddr into HL (and old_state into A when saved — stack clean!)
        emit_inst!(asm, Pop, b::r16(Reg16::HL)).unwrap();
        if need_old_state_saved {
            emit_inst!(asm, Pop, b::r16(Reg16::AF)).unwrap();
        }

        // Dynamic top-down on_enter strictly below runtime LCA
        if !any_enter && !any_zero {
            emit_inst!(asm, Ret).unwrap();
        } else if mdef.states.iter().all(|s| s.parent.is_none()) {
            let enter_fns: Vec<u32> = ancs
                .iter()
                .filter_map(|&a| mdef.states[a as usize].on_enter)
                .collect();
            if any_zero {
                if !enter_fns.is_empty() {
                    emit_inst!(asm, Push, b::r16(Reg16::HL)).unwrap();
                }
                emit_zero_state_buffers(asm, program, layout, key.machine_id, &ancs, false, None);
                if !enter_fns.is_empty() {
                    emit_inst!(asm, Pop, b::r16(Reg16::HL)).unwrap();
                }
            }
            emit_enter_chain(asm, &enter_fns);
        } else {
            for (ci, &anc) in ancs.iter().enumerate().rev() {
                let st_anc = &mdef.states[anc as usize];
                let (lo, hi) = st_anc.leaf_range;
                if lo > 0 {
                    emit_inst!(asm, Cp, b::arg(&lo)).unwrap();
                    emit_inst!(
                        asm,
                        Jr,
                        b::r8(Reg8::C),
                        b::symbol(format!("{}_en_nx{}", lbl, ci))
                    )
                    .unwrap();
                }
                if hi < 255 {
                    emit_inst!(asm, Cp, b::arg(&(hi + 1))).unwrap();
                    emit_inst!(
                        asm,
                        Jr,
                        b::symbol("nc".to_string()),
                        b::symbol(format!("{}_en_nx{}", lbl, ci))
                    )
                    .unwrap();
                }
                let enter_states: Vec<u8> = ancs
                    .iter()
                    .copied()
                    .filter(|&a| a != anc && mdef.is_ancestor(anc, a))
                    .collect();
                let enter_fns: Vec<u32> = enter_states
                    .iter()
                    .filter_map(|&a| mdef.states[a as usize].on_enter)
                    .collect();
                if enter_states
                    .iter()
                    .any(|&a| has_zero_state_buffers(program, key.machine_id, a))
                {
                    if !enter_fns.is_empty() {
                        emit_inst!(asm, Push, b::r16(Reg16::HL)).unwrap();
                    }
                    emit_zero_state_buffers(asm, program, layout, key.machine_id, &enter_states, false, None);
                    if !enter_fns.is_empty() {
                        emit_inst!(asm, Pop, b::r16(Reg16::HL)).unwrap();
                    }
                }
                emit_enter_chain(asm, &enter_fns);
                asm.emit_item(crate::lir::LirItem::Label(format!("{}_en_nx{}", lbl, ci)))
                    .unwrap();
            }
            let enter_fns: Vec<u32> = ancs
                .iter()
                .filter_map(|&a| mdef.states[a as usize].on_enter)
                .collect();
            if any_zero {
                if !enter_fns.is_empty() {
                    emit_inst!(asm, Push, b::r16(Reg16::HL)).unwrap();
                }
                emit_zero_state_buffers(asm, program, layout, key.machine_id, &ancs, false, None);
                if !enter_fns.is_empty() {
                    emit_inst!(asm, Pop, b::r16(Reg16::HL)).unwrap();
                }
            }
            emit_enter_chain(asm, &enter_fns);
        }
    }
}
