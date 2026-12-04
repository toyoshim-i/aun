use crate::lir::builder as b;
use crate::lir::{LirEmission, Reg8, Reg16};

/// Emits `__aun_udiv32` and `__aun_urem32`: unsigned 32-bit div/rem.
/// Unsigned 32-bit shift-and-subtract division.
/// Entry: `HLDE` = dividend, `[sp+2..5]` = divisor (le).
/// Return: `HLDE` = quotient (`__aun_udiv32` / `__aun_udivrem32`) or remainder (`__aun_urem32`).
/// For `__aun_udivrem32`, `[sp+2..5]` (the stacked divisor frame) is overwritten with remainder.
/// Clobbers `A, B, C, F`. Preserves `IX, IY`.
pub(in crate::codegen) fn emit_udiv32_helper(asm: &mut LirEmission) {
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
pub(in crate::codegen) fn emit_sdiv32_helper(asm: &mut LirEmission) {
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
pub(in crate::codegen) fn emit_udiv16_helper(asm: &mut LirEmission) {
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
pub(in crate::codegen) fn emit_sdiv16_helper(asm: &mut LirEmission) {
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
pub(in crate::codegen) fn emit_udiv8_helper(asm: &mut LirEmission) {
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
pub(in crate::codegen) fn emit_sdiv8_helper(asm: &mut LirEmission) {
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
pub(in crate::codegen) fn emit_mul8_helper(asm: &mut LirEmission) {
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
pub(in crate::codegen) fn emit_udiv32_8_helper(asm: &mut LirEmission) {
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
