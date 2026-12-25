use crate::lir::builder as b;
use crate::lir::{LirEmission, Reg8, Reg16};

/// Writes one assembly line per entry; entries ending in `:` are labels.
/// Emits `__aun_umulsat16` / `__aun_umulsat8`: unsigned saturating multiply, integer or fixed.
/// Entry: `DE` = lhs, `BC` = rhs (zero-extended for 8-bit), `A` = fraction bits (0 for integers).
/// Return: `HL` (16-bit) or `A` (8-bit) = `min((lhs * rhs) >> frac, MAX)`.
/// Clobbers `A, BC, DE, HL, F`. Requires `__aun_mulu16_32`.
pub(in crate::codegen) fn emit_umulsat_helper(asm: &mut LirEmission) {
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
pub(in crate::codegen) fn emit_smulsat_helper(asm: &mut LirEmission) {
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
pub(in crate::codegen) fn emit_umulsat32_helper(asm: &mut LirEmission) {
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
pub(in crate::codegen) fn emit_smulsat32_helper(asm: &mut LirEmission) {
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
pub(in crate::codegen) fn emit_mul32_helper(asm: &mut LirEmission) {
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

/// Emits `__aun_mul16`: wrapping 16x16->16 multiply (`DE * HL -> HL`).
/// Entry: `DE` = multiplicand, `HL` = multiplier.
/// Return: `HL` = low 16-bit product. Clobbers `A, B, C, F`. Preserves `DE, IX, IY`.
pub(in crate::codegen) fn emit_mul16_helper(asm: &mut LirEmission) {
    asm.emit_item(crate::lir::LirItem::Blank).unwrap();
    asm.emit_item(crate::lir::LirItem::Label("__aun_mul16".to_string()))
        .unwrap();
    emit_inst!(asm, Ld, b::r8(Reg8::B), b::r8(Reg8::H)).unwrap();
    emit_inst!(asm, Ld, b::r8(Reg8::C), b::r8(Reg8::L)).unwrap();
    emit_inst!(asm, Ld, b::r16(Reg16::HL), b::imm(0)).unwrap();
    emit_inst!(asm, Ld, b::r8(Reg8::A), b::imm(16)).unwrap();
    asm.emit_item(crate::lir::LirItem::Label("__aun_mul16_lp".to_string()))
        .unwrap();
    emit_inst!(asm, Add, b::r16(Reg16::HL), b::r16(Reg16::HL)).unwrap();
    emit_inst!(asm, Sla, b::r8(Reg8::C)).unwrap();
    emit_inst!(asm, Rl, b::r8(Reg8::B)).unwrap();
    emit_inst!(
        asm,
        Jr,
        b::symbol("nc".to_string()),
        b::symbol("__aun_mul16_sk".to_string())
    )
    .unwrap();
    emit_inst!(asm, Add, b::r16(Reg16::HL), b::r16(Reg16::DE)).unwrap();
    asm.emit_item(crate::lir::LirItem::Label("__aun_mul16_sk".to_string()))
        .unwrap();
    emit_inst!(asm, Dec, b::r8(Reg8::A)).unwrap();
    emit_inst!(
        asm,
        Jr,
        b::symbol("nz".to_string()),
        b::symbol("__aun_mul16_lp".to_string())
    )
    .unwrap();
    emit_inst!(asm, Ret).unwrap();
}

/// Emits `__aun_mul16x8`: wrapping 16x8->16 multiply (`DE * A -> HL`) in 8 DJNZ iterations (#933).
/// Entry: `DE` = 16-bit multiplicand, `A` = 8-bit multiplier.
/// Return: `HL` = low 16-bit product. Clobbers `A, B, F`. Preserves `C, DE, IX, IY`.
pub(in crate::codegen) fn emit_mul16x8_helper(asm: &mut LirEmission) {
    asm.emit_item(crate::lir::LirItem::Blank).unwrap();
    asm.emit_item(crate::lir::LirItem::Label("__aun_mul16x8".to_string()))
        .unwrap();
    emit_inst!(asm, Ld, b::r16(Reg16::HL), b::imm(0)).unwrap();
    emit_inst!(asm, Ld, b::r8(Reg8::B), b::imm(8)).unwrap();
    asm.emit_item(crate::lir::LirItem::Label("__aun_mul16x8_lp".to_string()))
        .unwrap();
    emit_inst!(asm, Add, b::r16(Reg16::HL), b::r16(Reg16::HL)).unwrap();
    emit_inst!(asm, Add, b::r8(Reg8::A), b::r8(Reg8::A)).unwrap();
    emit_inst!(
        asm,
        Jr,
        b::symbol("nc".to_string()),
        b::symbol("__aun_mul16x8_sk".to_string())
    )
    .unwrap();
    emit_inst!(asm, Add, b::r16(Reg16::HL), b::r16(Reg16::DE)).unwrap();
    asm.emit_item(crate::lir::LirItem::Label("__aun_mul16x8_sk".to_string()))
        .unwrap();
    emit_inst!(asm, Djnz, b::symbol("__aun_mul16x8_lp".to_string())).unwrap();
    emit_inst!(asm, Ret).unwrap();
}

/// Emits `__aun_mulu16_32`: unsigned widening 16x16->32 multiply.
/// Entry: `DE` = multiplier (u16), `BC` = multiplicand (u16).
/// Return: `HLDE` = product (`HL` hi16, `DE` lo16). Clobbers `A, B, C, F`. Preserves `IX`.
pub(in crate::codegen) fn emit_mulu16_32_helper(asm: &mut LirEmission) {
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
pub(in crate::codegen) fn emit_muls16_32_helper(asm: &mut LirEmission) {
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
pub(in crate::codegen) fn emit_mulfix16_trunc_helper(asm: &mut LirEmission) {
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

pub(in crate::codegen) fn emit_mulfix16_helpers(
    asm: &mut LirEmission,
    needs: &crate::codegen::RuntimeNeeds,
    already_defined: impl Fn(&str) -> bool,
) {
    if needs.mulfix16 && !already_defined("__aun_mulfix_s16") {
        emit_mulfix16_s16_helper(asm);
    }
    if (needs.mulfix16_u16 || needs.mulfix16 || needs.mulfix16_trunc)
        && !already_defined("__aun_mulfix_u16")
    {
        emit_mulfix16_u16_helper(asm);
    }
    if needs.mulfix16_trunc && !already_defined("__aun_mulfix_s16_trunc") {
        emit_mulfix16_trunc_helper(asm);
    }
}

fn emit_mulfix16_s16_helper(asm: &mut LirEmission) {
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
    }
}

fn emit_mulfix16_u16_helper(asm: &mut LirEmission) {
    {
        asm.emit_item(crate::lir::LirItem::Blank).unwrap();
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
