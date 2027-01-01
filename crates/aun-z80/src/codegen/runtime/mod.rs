mod bitcount;
mod div;
mod mul;
mod smc_swap;

pub(super) use bitcount::*;
pub(crate) use bitcount::{bitcount_helper_info, count_size_bitcount_mask};
pub(super) use div::*;
pub(super) use mul::*;
pub(super) use smc_swap::*;
pub(crate) use smc_swap::{
    has_zero_state_buffers, owned_smc_table_states, plan_bank_helpers, smc_bind_label, smc_methods,
    smc_table_label, smc_uses_table_binder,
};

use crate::lir::builder as b;
use crate::lir::{LirEmission, Reg8, Reg16};

/// Returns `true` when `IndexAddr` on a fixed-length array (`len > 0`) with a non-power-of-two
/// `elem_size` has all valid byte offsets fitting in `u8` (`(len - 1) * elem_size <= 255`).
pub(crate) fn is_small_u8_array_mul(len: u16, elem_size: u16) -> bool {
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
pub(crate) fn emit_mul_u8_const(k: u16, src_reg: &str, asm: &mut LirEmission) {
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

/// Emits the shared `__aun_mul_a_<k>` / `__aun_mul_hl_<k>` entry points.
pub(crate) fn emit_const_mul_helper(k: u16, asm: &mut LirEmission) {
    asm.emit_item(crate::lir::LirItem::Blank).unwrap();
    asm.emit_item(crate::lir::LirItem::Label(format!("__aun_mul_a_{k}")))
        .unwrap();
    emit_inst!(asm, Ld, b::r8(Reg8::L), b::r8(Reg8::A)).unwrap();
    emit_inst!(asm, Ld, b::r8(Reg8::H), b::imm(0)).unwrap();
    asm.emit_item(crate::lir::LirItem::Label(format!("__aun_mul_hl_{k}")))
        .unwrap();
    emit_mul_hl_const(k, asm);
    emit_inst!(asm, Ret).unwrap();
}

/// Multiplies `HL` by a compile-time constant `k` in-place (clobbers `DE`).
pub(crate) fn emit_mul_hl_const(k: u16, asm: &mut LirEmission) {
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
///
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

/// Alias the same trampoline for each stacked signature. The final LIR
/// retains its cleanup contract without any additional machine instructions.
pub(super) fn emit_indirect_jump(asm: &mut LirEmission, program: &aun_ir::IrProgram, reg: Reg16) {
    use crate::lir::LirItem;
    let base = format!("__aun_jp_{}", reg.as_str());
    asm.emit_item(LirItem::Blank).unwrap();
    for (id, sig) in program.fn_ptr_sigs.iter().enumerate() {
        if sig
            .params
            .iter()
            .any(|(_, r)| r.eq_ignore_ascii_case("stack"))
        {
            asm.emit_item(LirItem::Label(format!("{base}_sig{id}")))
                .unwrap();
        }
    }
    asm.emit_item(LirItem::Label(base)).unwrap();
    emit_inst!(asm, Jp, b::mem(b::r16(reg))).unwrap();
}

/// Emits all requested arithmetic, BCD, and bit-counting runtime helpers not already present
/// in `already_emitted` (shared across resident, overlay-blob, and legacy-overlay codegen).
pub(in crate::codegen) fn emit_arith_helpers(
    asm: &mut LirEmission,
    needs: &crate::codegen::RuntimeNeeds,
    size_goal: bool,
    force_mul16: bool,
    force_bitcount_mask: u8,
    already_emitted: impl Fn(&str) -> bool,
) {
    if needs.mul8 && !already_emitted("__aun_mul8") {
        emit_mul8_helper(asm);
    }
    if (needs.mul16 || force_mul16) && !already_emitted("__aun_mul16") {
        emit_mul16_helper(asm);
    }
    if (needs.mul16x8 || force_mul16) && !already_emitted("__aun_mul16x8") {
        emit_mul16x8_helper(asm);
    }
    if needs.mul32 && !already_emitted("__aun_mul32") {
        emit_mul32_helper(asm);
    }
    if (needs.mulu16_32 || needs.muls16_32) && !already_emitted("__aun_mulu16_32") {
        emit_mulu16_32_helper(asm);
    }
    if needs.muls16_32 && !already_emitted("__aun_muls16_32") {
        emit_muls16_32_helper(asm);
    }
    emit_mulfix16_helpers(asm, needs, &already_emitted);
    crate::codegen::bcd::emit_bcd_from_int_helpers(
        asm,
        &needs.bcd_from_int,
        &already_emitted,
        size_goal,
    );
    if needs.umulsat && !already_emitted("__aun_umulsat16") {
        emit_umulsat_helper(asm);
    }
    if needs.smulsat && !already_emitted("__aun_smulsat16") {
        emit_smulsat_helper(asm);
    }
    if (needs.umulsat32 || needs.smulsat32) && !already_emitted("__aun_umulsat32") {
        emit_umulsat32_helper(asm);
    }
    if needs.smulsat32 && !already_emitted("__aun_smulsat32") {
        emit_smulsat32_helper(asm);
    }
    if needs.udiv32_8 && !already_emitted("__aun_udivrem32_8") {
        emit_udiv32_8_helper(asm);
    }
    if (needs.udiv32 || needs.sdiv32) && !already_emitted("__aun_udiv32") {
        emit_udiv32_helper(asm);
    }
    if needs.sdiv32 && !already_emitted("__aun_sdiv32") {
        emit_sdiv32_helper(asm);
    }
    if (needs.udiv16 || needs.sdiv16) && !already_emitted("__aun_udiv16") {
        emit_udiv16_helper(asm);
    }
    if needs.sdiv16 && !already_emitted("__aun_sdiv16") {
        emit_sdiv16_helper(asm);
    }
    if (needs.udiv8 || needs.sdiv8) && !already_emitted("__aun_udiv8") {
        emit_udiv8_helper(asm);
    }
    if needs.sdiv8 && !already_emitted("__aun_sdiv8") {
        emit_sdiv8_helper(asm);
    }
    emit_bitcount_helpers(asm, needs.bitcount | force_bitcount_mask, already_emitted);
}
