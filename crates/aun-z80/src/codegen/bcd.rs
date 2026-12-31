//! Instruction selection for canonical packed decimal operations.
use super::*;
use crate::lir::builder as b;

pub(super) fn bcd_from_int_helper_name(int: IntType, digits: u8) -> String {
    let ty = match int {
        IntType::U8 => "u8",
        IntType::I8 => "i8",
        IntType::U16 => "u16",
        IntType::I16 => "i16",
        IntType::U32 => "u32",
        IntType::I32 => "i32",
    };
    format!("__aun_bcd_from_{digits}_{ty}")
}

pub(super) fn parse_bcd_from_int_sym(sym: &str) -> Option<(aun_ir::IntType, u8)> {
    let rest = sym.strip_prefix("__aun_bcd_from_")?;
    let (digits_str, ty_str) = rest.split_once('_')?;
    let digits = digits_str.parse::<u8>().ok()?;
    let int = match ty_str {
        "u8" => IntType::U8,
        "i8" => IntType::I8,
        "u16" => IntType::U16,
        "i16" => IntType::I16,
        "u32" => IntType::U32,
        "i32" => IntType::I32,
        _ => return None,
    };
    Some((int, digits))
}

fn bcd_write_byte_to(asm: &mut LirEmission, reg: b::Arg, index: u8, bytes: u8, digits: u8) {
    if digits % 2 == 1 && index + 1 == bytes {
        emit_inst!(asm, Ld, b::r8(Reg8::A), b::arg(&reg)).unwrap();
        emit_inst!(asm, And, b::imm(0x0F)).unwrap();
        emit_inst!(asm, Ld, b::mem(b::r16(Reg16::HL)), b::r8(Reg8::A)).unwrap();
    } else {
        emit_inst!(asm, Ld, b::mem(b::r16(Reg16::HL)), b::arg(&reg)).unwrap();
    }
    if index + 1 < bytes {
        emit_inst!(asm, Inc, b::r16(Reg16::HL)).unwrap();
    }
}

/// Emits a shared `__aun_bcd_from_<digits>_<ty>` runtime helper.
///
/// Calling convention:
/// - 32-bit (`u32`/`i32`): caller pushes `out` pointer, passes `HL` = hi16, `DE` = lo16,
///   calls helper, then pops `out`.
/// - 8/16-bit (`u8`/`i8`/`u16`/`i16`): caller passes `DE` = `out` pointer, `HL` = value
///   (zero-extended for 8-bit), calls helper.
///
/// Preserves `IX` and `IY`; clobbers `AF`, `BC`, `DE`, `HL`.
pub(super) fn emit_bcd_from_int_helper(asm: &mut LirEmission, int: IntType, digits: u8) {
    let name = bcd_from_int_helper_name(int, digits);
    let bytes = digits.div_ceil(2);
    let active = bytes.min(match int.byte_size() {
        1 => 2,
        2 => 3,
        _ => 5,
    });
    asm.emit_item(crate::lir::LirItem::Label(name.clone()))
        .unwrap();
    if int.byte_size() == 4 {
        emit_inst!(asm, Ld, b::r8(Reg8::A), b::imm(0)).unwrap();
        if int.is_signed() {
            let pos = format!("{name}_pos");
            emit_inst!(asm, Bit, b::imm(7), b::r8(Reg8::H)).unwrap();
            emit_inst!(asm, Jr, b::symbol("z".to_string()), b::arg(&pos)).unwrap();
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
            emit_inst!(asm, Ld, b::r8(Reg8::A), b::imm(1)).unwrap();
            asm.emit_item(crate::lir::LirItem::Label(pos)).unwrap();
        }
        // Stack frame: [ix+0..1] saved IX, [ix+2..3] sign AF, [ix+4..5] lo16,
        // [ix+6..7] hi16, [ix+8..9] return addr, [ix+10..11] out pointer.
        emit_inst!(asm, Push, b::r16(Reg16::HL)).unwrap();
        emit_inst!(asm, Push, b::r16(Reg16::DE)).unwrap();
        emit_inst!(asm, Push, b::r16(Reg16::AF)).unwrap();
        emit_inst!(asm, Push, b::r16(Reg16::IX)).unwrap();
        emit_inst!(asm, Ld, b::r16(Reg16::IX), b::imm(0)).unwrap();
        emit_inst!(asm, Add, b::r16(Reg16::IX), b::r16(Reg16::SP)).unwrap();
        emit_inst!(asm, Ld, b::r16(Reg16::HL), b::imm(0)).unwrap();
        emit_inst!(asm, Ld, b::r16(Reg16::DE), b::imm(0)).unwrap();
        emit_inst!(asm, Ld, b::r8(Reg8::C), b::imm(0)).unwrap();

        // Skip leading zero bytes while the decimal accumulator is still 0.
        let done_loops = format!("{name}_dn");
        for offset in [7u8, 6, 5, 4] {
            let lbl = format!("{name}_b{offset}");
            emit_inst!(
                asm,
                Ld,
                b::r8(Reg8::A),
                b::index_arg(crate::lir::IndexReg::IX, b::imm(u16::from(offset)), false)
            )
            .unwrap();
            emit_inst!(asm, Or, b::r8(Reg8::A)).unwrap();
            if offset > 4 {
                emit_inst!(asm, Jr, b::symbol("nz".to_string()), b::arg(&lbl)).unwrap();
            } else {
                emit_inst!(asm, Jr, b::symbol("z".to_string()), b::arg(&done_loops)).unwrap();
                emit_inst!(asm, Jr, b::arg(&lbl)).unwrap();
            }
        }
        for offset in [7u8, 6, 5, 4] {
            let entry = format!("{name}_b{offset}");
            let lp = format!("{name}_lp{offset}");
            asm.emit_item(crate::lir::LirItem::Label(entry)).unwrap();
            emit_inst!(asm, Ld, b::r8(Reg8::B), b::imm(8)).unwrap();
            asm.emit_item(crate::lir::LirItem::Label(lp.clone()))
                .unwrap();
            emit_inst!(
                asm,
                Sla,
                b::index_arg(crate::lir::IndexReg::IX, b::imm(u16::from(offset)), false)
            )
            .unwrap();
            for reg in ["l", "h", "e", "d", "c"].iter().take(usize::from(active)) {
                emit_inst!(asm, Ld, b::r8(Reg8::A), b::arg(&reg)).unwrap();
                emit_inst!(asm, Adc, b::r8(Reg8::A), b::r8(Reg8::A)).unwrap();
                emit_inst!(asm, Daa).unwrap();
                emit_inst!(asm, Ld, b::arg(&reg), b::r8(Reg8::A)).unwrap();
            }
            emit_inst!(asm, Djnz, b::arg(&lp)).unwrap();
        }
        asm.emit_item(crate::lir::LirItem::Label(done_loops))
            .unwrap();
        emit_inst!(asm, Push, b::r16(Reg16::BC)).unwrap();
        emit_inst!(asm, Push, b::r16(Reg16::DE)).unwrap();
        emit_inst!(asm, Push, b::r16(Reg16::HL)).unwrap();
        emit_inst!(
            asm,
            Ld,
            b::r8(Reg8::L),
            b::index_arg(crate::lir::IndexReg::IX, b::imm(10), false)
        )
        .unwrap();
        emit_inst!(
            asm,
            Ld,
            b::r8(Reg8::H),
            b::index_arg(crate::lir::IndexReg::IX, b::imm(11), false)
        )
        .unwrap();
        let mut index = 0;
        for (pair, regs) in [
            ("de", &["e", "d"][..]),
            ("de", &["e", "d"][..]),
            ("bc", &["c"][..]),
        ] {
            emit_inst!(asm, Pop, b::arg(&pair)).unwrap();
            for reg in regs {
                if index < bytes {
                    bcd_write_byte_to(asm, b::arg(reg), index, bytes, digits);
                }
                index += 1;
            }
        }
        while index < bytes {
            bcd_write_byte_to(asm, b::imm(0), index, bytes, digits);
            index += 1;
        }
        if int.is_signed() {
            emit_inst!(
                asm,
                Ld,
                b::r8(Reg8::B),
                b::index_arg(crate::lir::IndexReg::IX, b::imm(3), false)
            )
            .unwrap();
            emit_inst!(
                asm,
                Ld,
                b::r8(Reg8::L),
                b::index_arg(crate::lir::IndexReg::IX, b::imm(10), false)
            )
            .unwrap();
            emit_inst!(
                asm,
                Ld,
                b::r8(Reg8::H),
                b::index_arg(crate::lir::IndexReg::IX, b::imm(11), false)
            )
            .unwrap();
        }
        emit_inst!(asm, Pop, b::r16(Reg16::IX)).unwrap();
        emit_inst!(asm, Pop, b::r16(Reg16::AF)).unwrap();
        emit_inst!(asm, Pop, b::r16(Reg16::AF)).unwrap();
        emit_inst!(asm, Pop, b::r16(Reg16::AF)).unwrap();
    } else {
        emit_inst!(asm, Push, b::r16(Reg16::DE)).unwrap();
        if int.is_signed() {
            emit_inst!(asm, Push, b::r16(Reg16::DE)).unwrap();
            let pos = format!("{name}_pos");
            emit_inst!(asm, Ld, b::r8(Reg8::A), b::imm(0)).unwrap();
            emit_inst!(
                asm,
                Bit,
                b::imm(7),
                b::arg(&(if int.byte_size() == 1 { "l" } else { "h" }))
            )
            .unwrap();
            emit_inst!(asm, Jr, b::symbol("z".to_string()), b::arg(&pos)).unwrap();
            if int.byte_size() == 1 {
                emit_inst!(asm, Ld, b::r8(Reg8::A), b::r8(Reg8::L)).unwrap();
                emit_inst!(asm, Neg).unwrap();
                emit_inst!(asm, Ld, b::r8(Reg8::L), b::r8(Reg8::A)).unwrap();
            } else {
                emit_inst!(asm, Xor, b::r8(Reg8::A)).unwrap();
                emit_inst!(asm, Sub, b::r8(Reg8::L)).unwrap();
                emit_inst!(asm, Ld, b::r8(Reg8::L), b::r8(Reg8::A)).unwrap();
                emit_inst!(asm, Ld, b::r8(Reg8::A), b::imm(0)).unwrap();
                emit_inst!(asm, Sbc, b::r8(Reg8::A), b::r8(Reg8::H)).unwrap();
                emit_inst!(asm, Ld, b::r8(Reg8::H), b::r8(Reg8::A)).unwrap();
            }
            emit_inst!(asm, Ld, b::r8(Reg8::A), b::imm(1)).unwrap();
            asm.emit_item(crate::lir::LirItem::Label(pos)).unwrap();
            emit_inst!(asm, Push, b::r16(Reg16::AF)).unwrap();
        }
        emit_inst!(asm, Ld, b::r16(Reg16::DE), b::imm(0)).unwrap();
        let lp = format!("{name}_lp");
        if int.byte_size() == 1 {
            emit_inst!(asm, Ld, b::r8(Reg8::H), b::r8(Reg8::L)).unwrap();
            emit_inst!(asm, Ld, b::r8(Reg8::L), b::imm(0)).unwrap();
            emit_inst!(asm, Ld, b::r16(Reg16::BC), b::imm(8 * 256)).unwrap();
        } else {
            let full16 = format!("{name}_16");
            emit_inst!(asm, Ld, b::r8(Reg8::A), b::r8(Reg8::H)).unwrap();
            emit_inst!(asm, Or, b::r8(Reg8::A)).unwrap();
            emit_inst!(asm, Jr, b::symbol("nz".to_string()), b::arg(&full16)).unwrap();
            emit_inst!(asm, Ld, b::r8(Reg8::H), b::r8(Reg8::L)).unwrap();
            emit_inst!(asm, Ld, b::r8(Reg8::L), b::imm(0)).unwrap();
            emit_inst!(asm, Ld, b::r16(Reg16::BC), b::imm(8 * 256)).unwrap();
            emit_inst!(asm, Jr, b::arg(&lp)).unwrap();
            asm.emit_item(crate::lir::LirItem::Label(full16)).unwrap();
            emit_inst!(asm, Ld, b::r16(Reg16::BC), b::imm(16 * 256)).unwrap();
        }
        asm.emit_item(crate::lir::LirItem::Label(lp.clone()))
            .unwrap();
        emit_inst!(asm, Add, b::r16(Reg16::HL), b::r16(Reg16::HL)).unwrap();
        for reg in ["e", "d", "c"].iter().take(usize::from(active)) {
            emit_inst!(asm, Ld, b::r8(Reg8::A), b::arg(&reg)).unwrap();
            emit_inst!(asm, Adc, b::r8(Reg8::A), b::r8(Reg8::A)).unwrap();
            emit_inst!(asm, Daa).unwrap();
            emit_inst!(asm, Ld, b::arg(&reg), b::r8(Reg8::A)).unwrap();
        }
        emit_inst!(asm, Djnz, b::arg(&lp)).unwrap();
        if int.is_signed() {
            emit_inst!(asm, Pop, b::r16(Reg16::AF)).unwrap();
            emit_inst!(asm, Ld, b::r8(Reg8::B), b::r8(Reg8::A)).unwrap();
        }
        emit_inst!(asm, Pop, b::r16(Reg16::HL)).unwrap();
        for index in 0..bytes {
            bcd_write_byte_to(
                asm,
                if index < active {
                    b::arg(["e", "d", "c"][usize::from(index)])
                } else {
                    b::imm(0)
                },
                index,
                bytes,
                digits,
            );
        }
        if int.is_signed() {
            emit_inst!(asm, Pop, b::r16(Reg16::HL)).unwrap();
        }
    }
    if int.is_signed() {
        let done = format!("{name}_done");
        emit_inst!(asm, Ld, b::r8(Reg8::A), b::r8(Reg8::B)).unwrap();
        emit_inst!(asm, Or, b::r8(Reg8::A)).unwrap();
        emit_inst!(asm, Jr, b::symbol("z".to_string()), b::arg(&done)).unwrap();
        for index in 0..bytes {
            emit_inst!(asm, Ld, b::r8(Reg8::A), b::imm(0)).unwrap();
            emit_inst!(asm, Sbc, b::r8(Reg8::A), b::mem(b::r16(Reg16::HL))).unwrap();
            emit_inst!(asm, Daa).unwrap();
            if digits % 2 == 1 && index + 1 == bytes {
                emit_inst!(asm, And, b::imm(0x0F)).unwrap();
            }
            emit_inst!(asm, Ld, b::mem(b::r16(Reg16::HL)), b::r8(Reg8::A)).unwrap();
            if index + 1 < bytes {
                emit_inst!(asm, Inc, b::r16(Reg16::HL)).unwrap();
            }
        }
        asm.emit_item(crate::lir::LirItem::Label(done)).unwrap();
    }
    emit_inst!(asm, Ret).unwrap();
}

/// Emits all needed `__aun_bcd_from_<digits>_<ty>` runtime helpers for a blob.
///
/// Shares unsigned helper bodies across widths for the same `digits` (#587):
/// - `u8` shares the identical `HL = zero-extended value, DE = out` ABI with `u16` (0-byte
///   fallthrough label when `u16` is emitted in the same blob, or 3-byte `jp` when `u16` is
///   already visible in Resident).
/// - Under `share_with_u32` (`OptGoal::Size`), `u8`/`u16` share `__aun_bcd_from_<digits>_u32`
///   via a single 10-byte zero-extension thunk instead of duplicating the full double-dabble loop.
pub(super) fn emit_bcd_from_int_helpers<F>(
    asm: &mut LirEmission,
    needed: &std::collections::BTreeSet<(IntType, u8)>,
    is_visible: F,
    share_with_u32: bool,
) where
    F: Fn(&str) -> bool,
{
    let digits_set: std::collections::BTreeSet<u8> = needed.iter().map(|&(_, d)| d).collect();
    for digits in digits_set {
        let u8_name = bcd_from_int_helper_name(IntType::U8, digits);
        let u16_name = bcd_from_int_helper_name(IntType::U16, digits);
        let u32_name = bcd_from_int_helper_name(IntType::U32, digits);

        let u8_vis = is_visible(&u8_name);
        let u16_vis = is_visible(&u16_name);
        let u32_vis = is_visible(&u32_name);

        let need_u8 = needed.contains(&(IntType::U8, digits)) && !u8_vis;
        let need_u16 = needed.contains(&(IntType::U16, digits)) && !u16_vis;
        let need_u32 = needed.contains(&(IntType::U32, digits)) && !u32_vis;

        let has_u32 = need_u32 || u32_vis;
        let has_u16 = need_u16 || u16_vis;

        if need_u8 && u16_vis {
            asm.emit_item(crate::lir::LirItem::Label(u8_name)).unwrap();
            emit_inst!(asm, Jp, b::symbol(u16_name)).unwrap();
        } else if share_with_u32 && has_u32 && (need_u8 || need_u16) {
            if need_u8 {
                asm.emit_item(crate::lir::LirItem::Label(u8_name)).unwrap();
            }
            if need_u16 {
                asm.emit_item(crate::lir::LirItem::Label(u16_name)).unwrap();
            }
            emit_inst!(asm, Ex, b::r16(Reg16::DE), b::r16(Reg16::HL)).unwrap();
            emit_inst!(asm, Push, b::r16(Reg16::HL)).unwrap();
            emit_inst!(asm, Ld, b::r16(Reg16::HL), b::imm(0)).unwrap();
            emit_inst!(asm, Call, b::symbol(u32_name)).unwrap();
            emit_inst!(asm, Pop, b::r16(Reg16::HL)).unwrap();
            emit_inst!(asm, Ret).unwrap();
        } else {
            if need_u8 {
                if has_u16 {
                    asm.emit_item(crate::lir::LirItem::Label(u8_name)).unwrap();
                } else {
                    emit_bcd_from_int_helper(asm, IntType::U8, digits);
                }
            }
            if need_u16 {
                emit_bcd_from_int_helper(asm, IntType::U16, digits);
            }
        }
        if need_u32 {
            emit_bcd_from_int_helper(asm, IntType::U32, digits);
        }
        for int in [IntType::I8, IntType::I16, IntType::I32] {
            if needed.contains(&(int, digits)) {
                let name = bcd_from_int_helper_name(int, digits);
                if !is_visible(&name) {
                    emit_bcd_from_int_helper(asm, int, digits);
                }
            }
        }
    }
}

impl EmitCtx<'_> {
    /// Leaves `lhs + rhs + carry` (or `lhs - rhs - carry`) in `A` and its carry in the flag.
    /// Clobbers `DE` and `HL`; the caller drops their tracking.
    pub(super) fn emit_byte_with_carry(
        &mut self,
        lhs: ValueId,
        rhs: ValueId,
        carry: ValueId,
        subtract: bool,
    ) {
        self.emit_load_a_from(lhs);
        emit_inst!(self.asm, Push, b::r16(Reg16::AF)).unwrap();
        self.emit_load_a_from(rhs);
        emit_inst!(self.asm, Push, b::r16(Reg16::AF)).unwrap();
        self.emit_load_a_from(carry);
        emit_inst!(self.asm, Rra).unwrap();
        emit_inst!(self.asm, Pop, b::r16(Reg16::HL)).unwrap();
        emit_inst!(self.asm, Pop, b::r16(Reg16::DE)).unwrap();
        emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::D)).unwrap();
        let op = if subtract {
            b::Opcode::Sbc
        } else {
            b::Opcode::Adc
        };
        self.asm
            .emit_instruction(b::build(op, vec![b::r8(Reg8::A), b::r8(Reg8::H)]))
            .unwrap();
    }

    pub(super) fn emit_bcd_from_int(
        &mut self,
        out: ValueId,
        val: ValueId,
        int: IntType,
        digits: u8,
    ) {
        self.runtime_needs.bcd_from_int.insert((int, digits));
        let helper = bcd_from_int_helper_name(int, digits);
        self.emit_load_hl_from(out);
        emit_inst!(self.asm, Push, b::r16(Reg16::HL)).unwrap();
        self.clear_hl_tracking();
        if int.byte_size() == 4 {
            self.emit_load_word32(val, true, "hl", false);
            self.emit_load_word32(val, false, "de", false);
            emit_inst!(self.asm, Call, b::symbol(helper)).unwrap();
            emit_inst!(self.asm, Pop, b::r16(Reg16::HL)).unwrap();
        } else {
            if int.byte_size() == 1 {
                self.emit_load_a_from(val);
                emit_inst!(self.asm, Ld, b::r8(Reg8::L), b::r8(Reg8::A)).unwrap();
                emit_inst!(self.asm, Ld, b::r8(Reg8::H), b::imm(0)).unwrap();
            } else {
                self.emit_load_hl_from(val);
            }
            emit_inst!(self.asm, Pop, b::r16(Reg16::DE)).unwrap();
            emit_inst!(self.asm, Call, b::symbol(helper)).unwrap();
        }
        self.clear_hl_tracking();
        self.val_in_reg
            .retain(|_, r| !RegMask::BC.union(RegMask::DE).intersects(r.mask()));
    }
}

/// Returns `true` when `func` is a private BCD helper lowered directly by a hand-written Z80
/// fast emitter (`codegen/bcd.rs`) in release/no-overflow mode.
pub(crate) fn is_bcd_fast_fn(
    opts: &crate::CompileOptions,
    func: &IrFunction,
    fa: &crate::analysis::FnAnalysis,
) -> bool {
    if !opts.release
        || opts.check_overflow
        || func.is_pub
        || func.interrupt_source.is_some()
        || fa.ix_param_slot.is_some()
    {
        return false;
    }
    if let Some(d_str) = func.name.strip_prefix("__aun_bcd_to_ascii_")
        && let Ok(digits) = d_str.parse::<u8>()
        && (1..=16).contains(&digits)
        && func.param_count == 3
    {
        return true;
    }
    if let Some(d_str) = func.name.strip_prefix("__aun_bcd_digit_count_")
        && let Ok(digits) = d_str.parse::<u8>()
        && (1..=16).contains(&digits)
        && func.param_count == 1
    {
        return true;
    }
    if let Some(rest) = func
        .name
        .strip_prefix("__aun_bcd_add_")
        .or_else(|| func.name.strip_prefix("__aun_bcd_sub_"))
        && let Some((d_str, mode_str)) = rest.split_once('_')
        && let Ok(digits) = d_str.parse::<u8>()
        && (1..=16).contains(&digits)
        && matches!(mode_str, "sat" | "wrap" | "checked")
        && func.param_count == 4
        && func.locals[..3]
            .iter()
            .all(|l| l.ty == IrType::Int(IntType::U16))
    {
        return true;
    }
    false
}

/// Emits the fast hand-written Z80 BCD helper if [`is_bcd_fast_fn`] matches `func`.
pub(super) fn try_emit_bcd_fast_fn(
    opts: &crate::CompileOptions,
    func: &IrFunction,
    fa: &crate::analysis::FnAnalysis,
    layout: &crate::uchiguri::RamLayout,
    asm: &mut LirEmission,
) -> bool {
    if !is_bcd_fast_fn(opts, func, fa) {
        return false;
    }
    let fname = crate::analysis::z80_sym(&func.name);
    asm.emit_item(crate::lir::LirItem::Blank).unwrap();
    asm.emit_item(crate::lir::LirItem::Label(fname.to_string()))
        .unwrap();
    if let Some(d_str) = func.name.strip_prefix("__aun_bcd_to_ascii_")
        && let Ok(digits) = d_str.parse::<u8>()
    {
        let load_de_from = if fa.uses_reg_param1 {
            None
        } else {
            let p1_addr = layout.slot_addrs[&(func.id, func.locals[1].id)];
            Some(super::fmt_uchiguri_mem(layout.ram_base, p1_addr))
        };
        emit_bcd_to_ascii_fast(asm, &fname, digits, load_de_from);
        return true;
    }
    if let Some(d_str) = func.name.strip_prefix("__aun_bcd_digit_count_")
        && let Ok(digits) = d_str.parse::<u8>()
    {
        emit_bcd_digit_count_fast(asm, &fname, digits);
        return true;
    }
    if let Some((subtract, rest)) = func
        .name
        .strip_prefix("__aun_bcd_add_")
        .map(|r| (false, r))
        .or_else(|| func.name.strip_prefix("__aun_bcd_sub_").map(|r| (true, r)))
        && let Some((d_str, mode_str)) = rest.split_once('_')
        && let Ok(digits) = d_str.parse::<u8>()
    {
        let load_de_from = if fa.uses_reg_param1 {
            None
        } else {
            let p1_addr = layout.slot_addrs[&(func.id, func.locals[1].id)];
            Some(super::fmt_uchiguri_mem(layout.ram_base, p1_addr))
        };
        let load_bc_from = if fa.uses_reg_param2 {
            None
        } else {
            let p2_addr = layout.slot_addrs[&(func.id, func.locals[2].id)];
            Some(super::fmt_uchiguri_mem(layout.ram_base, p2_addr))
        };
        emit_bcd_add_sub_fast(
            asm,
            &fname,
            digits,
            subtract,
            mode_str == "sat",
            load_de_from,
            load_bc_from,
        );
        return true;
    }
    false
}

/// Fast register-only Z80 implementation of `__aun_bcd_to_ascii_<digits>` (release mode).
/// Entry: `HL` = packed BCD LSB pointer, `DE` = ASCII output buffer (MSD first).
/// Clobbers: `AF`, `BC`, `DE`, `HL`. Preserves: `IX`, `IY`.
pub(super) fn emit_bcd_to_ascii_fast(
    asm: &mut LirEmission,
    fname: &str,
    digits: u8,
    load_de_from: Option<b::Arg>,
) {
    if let Some(m1) = load_de_from {
        emit_inst!(asm, Ld, b::r16(Reg16::DE), b::arg(&m1)).unwrap();
    }
    let bytes = digits.div_ceil(2);
    if bytes > 1 {
        let off = u16::from(bytes - 1);
        if off <= 3 {
            for _ in 0..off {
                emit_inst!(asm, Inc, b::r16(Reg16::HL)).unwrap();
            }
        } else {
            emit_inst!(asm, Ld, b::r16(Reg16::BC), b::imm(off)).unwrap();
            emit_inst!(asm, Add, b::r16(Reg16::HL), b::r16(Reg16::BC)).unwrap();
        }
    }
    if digits % 2 == 1 {
        emit_inst!(asm, Ld, b::r8(Reg8::A), b::mem(b::r16(Reg16::HL))).unwrap();
        emit_inst!(asm, And, b::imm(0x0F)).unwrap();
        emit_inst!(asm, Or, b::imm(0x30)).unwrap();
        emit_inst!(asm, Ld, b::mem(b::r16(Reg16::DE)), b::r8(Reg8::A)).unwrap();
        if digits > 1 {
            emit_inst!(asm, Inc, b::r16(Reg16::DE)).unwrap();
            emit_inst!(asm, Dec, b::r16(Reg16::HL)).unwrap();
        }
    }
    let full_bytes = digits / 2;
    if full_bytes > 0 {
        let lp = format!("{fname}_lp");
        if full_bytes > 1 {
            emit_inst!(asm, Ld, b::r8(Reg8::B), b::imm(u16::from(full_bytes))).unwrap();
            asm.emit_item(crate::lir::LirItem::Label(lp.clone()))
                .unwrap();
        }
        emit_inst!(asm, Ld, b::r8(Reg8::A), b::mem(b::r16(Reg16::HL))).unwrap();
        emit_inst!(asm, Ld, b::r8(Reg8::C), b::r8(Reg8::A)).unwrap();
        for _ in 0..4 {
            emit_inst!(asm, Rrca).unwrap();
        }
        emit_inst!(asm, And, b::imm(0x0F)).unwrap();
        emit_inst!(asm, Or, b::imm(0x30)).unwrap();
        emit_inst!(asm, Ld, b::mem(b::r16(Reg16::DE)), b::r8(Reg8::A)).unwrap();
        emit_inst!(asm, Inc, b::r16(Reg16::DE)).unwrap();
        emit_inst!(asm, Ld, b::r8(Reg8::A), b::r8(Reg8::C)).unwrap();
        emit_inst!(asm, And, b::imm(0x0F)).unwrap();
        emit_inst!(asm, Or, b::imm(0x30)).unwrap();
        emit_inst!(asm, Ld, b::mem(b::r16(Reg16::DE)), b::r8(Reg8::A)).unwrap();
        if full_bytes > 1 {
            emit_inst!(asm, Inc, b::r16(Reg16::DE)).unwrap();
            emit_inst!(asm, Dec, b::r16(Reg16::HL)).unwrap();
            emit_inst!(asm, Djnz, b::arg(&lp)).unwrap();
        }
    }
    emit_inst!(asm, Ret).unwrap();
}

/// Fast register-only Z80 implementation of `__aun_bcd_digit_count_<digits>` (release mode).
/// Entry: `HL` = packed BCD LSB pointer. Returns significant digit count `1..=digits` in `A`.
/// Clobbers: `AF`, `BC`, `HL`. Preserves: `DE`, `IX`, `IY`.
pub(super) fn emit_bcd_digit_count_fast(asm: &mut LirEmission, fname: &str, digits: u8) {
    let bytes = digits.div_ceil(2);
    if bytes > 1 {
        let off = u16::from(bytes - 1);
        if off <= 3 {
            for _ in 0..off {
                emit_inst!(asm, Inc, b::r16(Reg16::HL)).unwrap();
            }
        } else {
            emit_inst!(asm, Ld, b::r16(Reg16::BC), b::imm(off)).unwrap();
            emit_inst!(asm, Add, b::r16(Reg16::HL), b::r16(Reg16::BC)).unwrap();
        }
    }
    let lp = format!("{fname}_lp");
    let found = format!("{fname}_fd");
    emit_inst!(asm, Ld, b::r8(Reg8::B), b::imm(u16::from(bytes))).unwrap();
    asm.emit_item(crate::lir::LirItem::Label(lp.clone()))
        .unwrap();
    emit_inst!(asm, Ld, b::r8(Reg8::A), b::mem(b::r16(Reg16::HL))).unwrap();
    emit_inst!(asm, Or, b::r8(Reg8::A)).unwrap();
    emit_inst!(asm, Jr, b::symbol("nz".to_string()), b::arg(&found)).unwrap();
    emit_inst!(asm, Dec, b::r16(Reg16::HL)).unwrap();
    emit_inst!(asm, Djnz, b::arg(&lp)).unwrap();
    emit_inst!(asm, Ld, b::r8(Reg8::A), b::imm(1)).unwrap();
    emit_inst!(asm, Ret).unwrap();
    asm.emit_item(crate::lir::LirItem::Label(found)).unwrap();
    emit_inst!(asm, Ld, b::r8(Reg8::C), b::r8(Reg8::A)).unwrap();
    emit_inst!(asm, Ld, b::r8(Reg8::A), b::r8(Reg8::B)).unwrap();
    emit_inst!(asm, Add, b::r8(Reg8::A), b::r8(Reg8::A)).unwrap();
    emit_inst!(asm, Ld, b::r8(Reg8::B), b::r8(Reg8::A)).unwrap();
    emit_inst!(asm, Ld, b::r8(Reg8::A), b::r8(Reg8::C)).unwrap();
    emit_inst!(asm, Cp, b::imm(0x10)).unwrap();
    emit_inst!(asm, Ld, b::r8(Reg8::A), b::r8(Reg8::B)).unwrap();
    emit_inst!(asm, Ret, b::symbol("nc".to_string())).unwrap();
    emit_inst!(asm, Dec, b::r8(Reg8::A)).unwrap();
    emit_inst!(asm, Ret).unwrap();
}

/// Fast register-only Z80 implementation of `__aun_bcd_{add,sub}_<digits>_{sat,wrap,checked}`
/// in release mode (`!check_overflow`) (#247).
/// Entry: `HL` = `out`, `DE` = `lhs` (or loaded from `load_de_from`), `BC` = `rhs` (or `load_bc_from`).
/// Clobbers: `AF`, `BC`, `DE`, `HL`. Preserves: `IX`, `IY`. Zero RAM / zero stack usage.
#[allow(clippy::too_many_arguments)]
pub(super) fn emit_bcd_add_sub_fast(
    asm: &mut LirEmission,
    fname: &str,
    digits: u8,
    subtract: bool,
    saturating: bool,
    load_de_from: Option<b::Arg>,
    load_bc_from: Option<b::Arg>,
) {
    if let Some(m1) = load_de_from {
        emit_inst!(asm, Ld, b::r16(Reg16::DE), b::arg(&m1)).unwrap();
    }
    if let Some(m2) = load_bc_from {
        emit_inst!(asm, Ld, b::r16(Reg16::BC), b::arg(&m2)).unwrap();
    }
    // Entry: HL = out, DE = lhs, BC = rhs.
    // `ex de, hl` -> DE = out, HL = lhs, BC = rhs.
    emit_inst!(asm, Ex, b::r16(Reg16::DE), b::r16(Reg16::HL)).unwrap();
    if subtract {
        // Need BC = lhs, HL = rhs for `ld a, (bc); sbc a, (hl)`.
        emit_inst!(asm, Ld, b::r8(Reg8::A), b::r8(Reg8::H)).unwrap();
        emit_inst!(asm, Ld, b::r8(Reg8::H), b::r8(Reg8::B)).unwrap();
        emit_inst!(asm, Ld, b::r8(Reg8::B), b::r8(Reg8::A)).unwrap();
        emit_inst!(asm, Ld, b::r8(Reg8::A), b::r8(Reg8::L)).unwrap();
        emit_inst!(asm, Ld, b::r8(Reg8::L), b::r8(Reg8::C)).unwrap();
        emit_inst!(asm, Ld, b::r8(Reg8::C), b::r8(Reg8::A)).unwrap();
    }
    emit_inst!(asm, Or, b::r8(Reg8::A)).unwrap();
    let bytes = digits.div_ceil(2);
    let odd = digits % 2 == 1;
    let sat_lbl = format!("{fname}_sat");
    let sat_lp = format!("{fname}_slp");

    for i in 0..bytes {
        emit_inst!(asm, Ld, b::r8(Reg8::A), b::mem(b::r16(Reg16::BC))).unwrap();
        asm.emit_instruction(b::build(
            if subtract {
                b::Opcode::Sbc
            } else {
                b::Opcode::Adc
            },
            vec![b::r8(Reg8::A), b::mem(b::r16(Reg16::HL))],
        ))
        .unwrap();
        emit_inst!(asm, Daa).unwrap();
        if i + 1 == bytes && odd {
            if saturating {
                emit_inst!(asm, Jr, b::symbol("c".to_string()), b::arg(&sat_lbl)).unwrap();
                emit_inst!(asm, Cp, b::imm(0x10)).unwrap();
                emit_inst!(asm, Jr, b::symbol("nc".to_string()), b::arg(&sat_lbl)).unwrap();
                emit_inst!(asm, Ld, b::mem(b::r16(Reg16::DE)), b::r8(Reg8::A)).unwrap();
                emit_inst!(asm, Ret).unwrap();
            } else {
                emit_inst!(asm, And, b::imm(0x0F)).unwrap();
                emit_inst!(asm, Ld, b::mem(b::r16(Reg16::DE)), b::r8(Reg8::A)).unwrap();
                emit_inst!(asm, Ret).unwrap();
            }
        } else {
            emit_inst!(asm, Ld, b::mem(b::r16(Reg16::DE)), b::r8(Reg8::A)).unwrap();
            if i + 1 < bytes {
                emit_inst!(asm, Inc, b::r16(Reg16::BC)).unwrap();
                emit_inst!(asm, Inc, b::r16(Reg16::HL)).unwrap();
                emit_inst!(asm, Inc, b::r16(Reg16::DE)).unwrap();
            }
        }
    }

    if !saturating {
        if !odd {
            emit_inst!(asm, Ret).unwrap();
        }
        return;
    }

    if odd {
        asm.emit_item(crate::lir::LirItem::Label(sat_lbl)).unwrap();
        if subtract {
            emit_inst!(asm, Xor, b::r8(Reg8::A)).unwrap();
            emit_bcd_fill_backwards(asm, bytes, &sat_lp);
        } else {
            emit_inst!(asm, Ld, b::r8(Reg8::A), b::imm(0x09)).unwrap();
            emit_inst!(asm, Ld, b::mem(b::r16(Reg16::DE)), b::r8(Reg8::A)).unwrap();
            if bytes > 1 {
                emit_inst!(asm, Dec, b::r16(Reg16::DE)).unwrap();
                emit_inst!(asm, Ld, b::r8(Reg8::A), b::imm(0x99)).unwrap();
                emit_bcd_fill_backwards(asm, bytes - 1, &sat_lp);
            }
        }
        emit_inst!(asm, Ret).unwrap();
    } else {
        // Even digits: carry flag from final `daa` is preserved across `ld (de), a`.
        emit_inst!(asm, Ret, b::symbol("nc".to_string())).unwrap();
        if subtract {
            emit_inst!(asm, Xor, b::r8(Reg8::A)).unwrap();
        } else {
            emit_inst!(asm, Ld, b::r8(Reg8::A), b::imm(0x99)).unwrap();
        }
        emit_bcd_fill_backwards(asm, bytes, &sat_lp);
        emit_inst!(asm, Ret).unwrap();
    }
}

fn emit_bcd_fill_backwards(asm: &mut LirEmission, count: u8, lp_label: &str) {
    match count {
        0 => {}
        1 => {
            emit_inst!(asm, Ld, b::mem(b::r16(Reg16::DE)), b::r8(Reg8::A)).unwrap();
        }
        2 => {
            emit_inst!(asm, Ld, b::mem(b::r16(Reg16::DE)), b::r8(Reg8::A)).unwrap();
            emit_inst!(asm, Dec, b::r16(Reg16::DE)).unwrap();
            emit_inst!(asm, Ld, b::mem(b::r16(Reg16::DE)), b::r8(Reg8::A)).unwrap();
        }
        n => {
            emit_inst!(asm, Ld, b::r8(Reg8::B), b::imm(u16::from(n))).unwrap();
            asm.emit_item(crate::lir::LirItem::Label(lp_label.to_string()))
                .unwrap();
            emit_inst!(asm, Ld, b::mem(b::r16(Reg16::DE)), b::r8(Reg8::A)).unwrap();
            emit_inst!(asm, Dec, b::r16(Reg16::DE)).unwrap();
            emit_inst!(asm, Djnz, b::arg(lp_label)).unwrap();
        }
    }
}

impl EmitCtx<'_> {
    fn is_in_global_addr(&self, addr: u16) -> bool {
        self.layout.global_addrs.iter().any(|(&gid, &ga)| {
            let gsz = self
                .program
                .globals
                .get(gid as usize)
                .map(|g| self.program.type_size(&g.ty))
                .unwrap_or(1)
                .max(1);
            addr >= ga && addr < ga.saturating_add(gsz)
        })
    }

    pub(super) fn emit_bcd_compare(
        &mut self,
        dst: ValueId,
        lhs: ValueId,
        rhs: ValueId,
        digits: u8,
        op: IrBinOp,
    ) {
        let n = digits.div_ceil(2);
        let top_off = u16::from(n.saturating_sub(1));
        if let (Some(&(la, lu)), Some(&(ra, ru))) =
            (self.const_addrs.get(&lhs), self.const_addrs.get(&rhs))
        {
            // Keep local Uchiguri base symbols visible to LIR dead-store elimination by
            // folding `+ top_off` into the immediate only for globals / global fields
            // (or `top_off == 0`) (#306).
            let l_fold = top_off == 0 || !lu || self.is_in_global_addr(la);
            let r_fold = top_off == 0 || !ru || self.is_in_global_addr(ra);
            let l_imm = self.fmt_addr_imm(if l_fold { la.wrapping_add(top_off) } else { la }, lu);
            let r_imm = self.fmt_addr_imm(if r_fold { ra.wrapping_add(top_off) } else { ra }, ru);
            emit_inst!(self.asm, Ld, b::r16(Reg16::HL), b::arg(&l_imm)).unwrap();
            emit_inst!(self.asm, Ld, b::r16(Reg16::DE), b::arg(&r_imm)).unwrap();
            if !l_fold || !r_fold {
                if top_off <= 3 {
                    if !l_fold {
                        for _ in 0..top_off {
                            emit_inst!(self.asm, Inc, b::r16(Reg16::HL)).unwrap();
                        }
                    }
                    if !r_fold {
                        for _ in 0..top_off {
                            emit_inst!(self.asm, Inc, b::r16(Reg16::DE)).unwrap();
                        }
                    }
                } else {
                    emit_inst!(self.asm, Ld, b::r16(Reg16::BC), b::arg(&(n - 1))).unwrap();
                    if !l_fold {
                        emit_inst!(self.asm, Add, b::r16(Reg16::HL), b::r16(Reg16::BC)).unwrap();
                    }
                    if !r_fold {
                        emit_inst!(self.asm, Ex, b::r16(Reg16::DE), b::r16(Reg16::HL)).unwrap();
                        emit_inst!(self.asm, Add, b::r16(Reg16::HL), b::r16(Reg16::BC)).unwrap();
                        emit_inst!(self.asm, Ex, b::r16(Reg16::DE), b::r16(Reg16::HL)).unwrap();
                    }
                }
            }
        } else if let Some(&(la, lu)) = self.const_addrs.get(&lhs) {
            let l_fold = top_off == 0 || !lu || self.is_in_global_addr(la);
            let l_imm = self.fmt_addr_imm(if l_fold { la.wrapping_add(top_off) } else { la }, lu);
            self.emit_load_hl_from(rhs);
            if n > 1 {
                if top_off <= 3 {
                    for _ in 0..top_off {
                        emit_inst!(self.asm, Inc, b::r16(Reg16::HL)).unwrap();
                    }
                } else {
                    emit_inst!(self.asm, Ld, b::r16(Reg16::BC), b::arg(&top_off)).unwrap();
                    emit_inst!(self.asm, Add, b::r16(Reg16::HL), b::r16(Reg16::BC)).unwrap();
                }
            }
            emit_inst!(self.asm, Ex, b::r16(Reg16::DE), b::r16(Reg16::HL)).unwrap();
            emit_inst!(self.asm, Ld, b::r16(Reg16::HL), b::arg(&l_imm)).unwrap();
            if !l_fold {
                if top_off <= 3 {
                    for _ in 0..top_off {
                        emit_inst!(self.asm, Inc, b::r16(Reg16::HL)).unwrap();
                    }
                } else {
                    emit_inst!(self.asm, Ld, b::r16(Reg16::BC), b::arg(&top_off)).unwrap();
                    emit_inst!(self.asm, Add, b::r16(Reg16::HL), b::r16(Reg16::BC)).unwrap();
                }
            }
        } else if let Some(&(ra, ru)) = self.const_addrs.get(&rhs) {
            let r_fold = top_off == 0 || !ru || self.is_in_global_addr(ra);
            let r_imm = self.fmt_addr_imm(if r_fold { ra.wrapping_add(top_off) } else { ra }, ru);
            self.emit_load_hl_from(lhs);
            if n > 1 {
                if top_off <= 3 {
                    for _ in 0..top_off {
                        emit_inst!(self.asm, Inc, b::r16(Reg16::HL)).unwrap();
                    }
                } else {
                    emit_inst!(self.asm, Ld, b::r16(Reg16::BC), b::arg(&top_off)).unwrap();
                    emit_inst!(self.asm, Add, b::r16(Reg16::HL), b::r16(Reg16::BC)).unwrap();
                }
            }
            emit_inst!(self.asm, Ld, b::r16(Reg16::DE), b::arg(&r_imm)).unwrap();
            if !r_fold {
                if top_off <= 3 {
                    for _ in 0..top_off {
                        emit_inst!(self.asm, Inc, b::r16(Reg16::DE)).unwrap();
                    }
                } else {
                    emit_inst!(self.asm, Ld, b::r16(Reg16::BC), b::arg(&top_off)).unwrap();
                    emit_inst!(self.asm, Ex, b::r16(Reg16::DE), b::r16(Reg16::HL)).unwrap();
                    emit_inst!(self.asm, Add, b::r16(Reg16::HL), b::r16(Reg16::BC)).unwrap();
                    emit_inst!(self.asm, Ex, b::r16(Reg16::DE), b::r16(Reg16::HL)).unwrap();
                }
            }
        } else {
            self.emit_load_hl_from(lhs);
            emit_inst!(self.asm, Push, b::r16(Reg16::HL)).unwrap();
            self.clear_hl_tracking();
            self.emit_load_hl_from(rhs);
            emit_inst!(self.asm, Ex, b::r16(Reg16::DE), b::r16(Reg16::HL)).unwrap();
            emit_inst!(self.asm, Pop, b::r16(Reg16::HL)).unwrap();
            if n > 1 {
                emit_inst!(self.asm, Ld, b::r16(Reg16::BC), b::arg(&(n - 1))).unwrap();
                emit_inst!(self.asm, Add, b::r16(Reg16::HL), b::r16(Reg16::BC)).unwrap();
                emit_inst!(self.asm, Ex, b::r16(Reg16::DE), b::r16(Reg16::HL)).unwrap();
                emit_inst!(self.asm, Add, b::r16(Reg16::HL), b::r16(Reg16::BC)).unwrap();
                emit_inst!(self.asm, Ex, b::r16(Reg16::DE), b::r16(Reg16::HL)).unwrap();
            }
        }
        let diff = self.fresh_label("bcd_cmp_diff");
        let done = self.fresh_label("bcd_cmp_done");
        if n >= 3 {
            let lp = self.fresh_label("bcd_cmp_lp");
            emit_inst!(self.asm, Ld, b::r8(Reg8::B), b::arg(&n)).unwrap();
            self.asm
                .emit_item(crate::lir::LirItem::Label(lp.to_string()))
                .unwrap();
            emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::mem(b::r16(Reg16::DE))).unwrap();
            emit_inst!(self.asm, Cp, b::mem(b::r16(Reg16::HL))).unwrap();
            emit_inst!(self.asm, Jr, b::symbol("nz".to_string()), b::arg(&diff)).unwrap();
            emit_inst!(self.asm, Dec, b::r16(Reg16::HL)).unwrap();
            emit_inst!(self.asm, Dec, b::r16(Reg16::DE)).unwrap();
            emit_inst!(self.asm, Djnz, b::arg(&lp)).unwrap();
        } else {
            for i in 0..n {
                emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::mem(b::r16(Reg16::DE))).unwrap();
                emit_inst!(self.asm, Cp, b::mem(b::r16(Reg16::HL))).unwrap();
                emit_inst!(self.asm, Jr, b::symbol("nz".to_string()), b::arg(&diff)).unwrap();
                if i + 1 < n {
                    emit_inst!(self.asm, Dec, b::r16(Reg16::HL)).unwrap();
                    emit_inst!(self.asm, Dec, b::r16(Reg16::DE)).unwrap();
                }
            }
        }
        if matches!(op, IrBinOp::Eq | IrBinOp::Le | IrBinOp::Ge) {
            emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::imm(1)).unwrap();
        } else {
            emit_inst!(self.asm, Xor, b::r8(Reg8::A)).unwrap();
        }
        emit_inst!(self.asm, Jr, b::arg(&done)).unwrap();
        self.asm
            .emit_item(crate::lir::LirItem::Label(diff.to_string()))
            .unwrap();
        match op {
            IrBinOp::Eq => {
                emit_inst!(self.asm, Xor, b::r8(Reg8::A)).unwrap();
            }
            IrBinOp::Ne => {
                emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::imm(1)).unwrap();
            }
            _ => {
                emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::imm(0)).unwrap();
                emit_inst!(self.asm, Adc, b::r8(Reg8::A), b::imm(0)).unwrap();
                if matches!(op, IrBinOp::Lt | IrBinOp::Le) {
                    emit_inst!(self.asm, Xor, b::imm(1)).unwrap();
                }
            }
        }
        self.asm
            .emit_item(crate::lir::LirItem::Label(done.to_string()))
            .unwrap();
        self.clear_hl_tracking();
        self.val_in_reg
            .retain(|_, r| !RegMask::BC.union(RegMask::DE).intersects(r.mask()));
        self.emit_store_dst_a(dst);
    }
    pub(super) fn emit_bcd_right(&mut self, out: ValueId, val: ValueId, digits: u8, amount: u8) {
        let n = digits.div_ceil(2);
        if amount >= digits {
            self.emit_load_hl_from(out);
            emit_inst!(self.asm, Xor, b::r8(Reg8::A)).unwrap();
            for i in 0..n {
                emit_inst!(self.asm, Ld, b::mem(b::r16(Reg16::HL)), b::r8(Reg8::A)).unwrap();
                if i + 1 < n {
                    emit_inst!(self.asm, Inc, b::r16(Reg16::HL)).unwrap();
                }
            }
        } else {
            let offset = amount / 2;
            let same_addr = out == val
                || (self.const_addrs.contains_key(&out)
                    && self.const_addrs.get(&out) == self.const_addrs.get(&val));
            if same_addr && offset == 0 {
                // In-place shift by 0 or 1 nibble: no copy needed.
                if amount % 2 == 1 {
                    let top_off = u16::from(n.saturating_sub(1));
                    if let Some(&(oa, ou)) = self.const_addrs.get(&out) {
                        let o_fold = top_off == 0 || !ou || self.is_in_global_addr(oa);
                        let o_imm = self
                            .fmt_addr_imm(if o_fold { oa.wrapping_add(top_off) } else { oa }, ou);
                        emit_inst!(self.asm, Ld, b::r16(Reg16::HL), b::arg(&o_imm)).unwrap();
                        if !o_fold {
                            for _ in 0..top_off {
                                emit_inst!(self.asm, Inc, b::r16(Reg16::HL)).unwrap();
                            }
                        }
                    } else {
                        self.emit_load_hl_from(out);
                        for _ in 0..top_off {
                            emit_inst!(self.asm, Inc, b::r16(Reg16::HL)).unwrap();
                        }
                    }
                    emit_inst!(self.asm, Xor, b::r8(Reg8::A)).unwrap();
                    for i in 0..n {
                        emit_inst!(self.asm, Rrd).unwrap();
                        if i + 1 < n {
                            emit_inst!(self.asm, Dec, b::r16(Reg16::HL)).unwrap();
                        }
                    }
                }
            } else {
                if let (Some(&(va, vu)), Some(&(oa, ou))) =
                    (self.const_addrs.get(&val), self.const_addrs.get(&out))
                {
                    let v_fold = offset == 0 || !vu || self.is_in_global_addr(va);
                    let v_imm = self.fmt_addr_imm(
                        if v_fold {
                            va.wrapping_add(u16::from(offset))
                        } else {
                            va
                        },
                        vu,
                    );
                    let o_imm = self.fmt_addr_imm(oa, ou);
                    emit_inst!(self.asm, Ld, b::r16(Reg16::HL), b::arg(&v_imm)).unwrap();
                    if !v_fold {
                        for _ in 0..offset {
                            emit_inst!(self.asm, Inc, b::r16(Reg16::HL)).unwrap();
                        }
                    }
                    emit_inst!(self.asm, Ld, b::r16(Reg16::DE), b::arg(&o_imm)).unwrap();
                } else {
                    self.emit_load_hl_from(val);
                    emit_inst!(self.asm, Push, b::r16(Reg16::HL)).unwrap();
                    self.clear_hl_tracking();
                    self.emit_load_hl_from(out);
                    emit_inst!(self.asm, Ex, b::r16(Reg16::DE), b::r16(Reg16::HL)).unwrap();
                    emit_inst!(self.asm, Pop, b::r16(Reg16::HL)).unwrap();
                    for _ in 0..offset {
                        emit_inst!(self.asm, Inc, b::r16(Reg16::HL)).unwrap();
                    }
                }
                let copy = n - offset;
                if copy == 1 {
                    emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::mem(b::r16(Reg16::HL))).unwrap();
                    emit_inst!(self.asm, Ld, b::mem(b::r16(Reg16::DE)), b::r8(Reg8::A)).unwrap();
                    emit_inst!(self.asm, Inc, b::r16(Reg16::DE)).unwrap();
                } else {
                    emit_inst!(self.asm, Ld, b::r16(Reg16::BC), b::arg(&copy)).unwrap();
                    emit_inst!(self.asm, Ldir).unwrap();
                }
                emit_inst!(self.asm, Ex, b::r16(Reg16::DE), b::r16(Reg16::HL)).unwrap();
                emit_inst!(self.asm, Xor, b::r8(Reg8::A)).unwrap();
                for _ in 0..offset {
                    emit_inst!(self.asm, Ld, b::mem(b::r16(Reg16::HL)), b::r8(Reg8::A)).unwrap();
                    emit_inst!(self.asm, Inc, b::r16(Reg16::HL)).unwrap();
                }
                if amount % 2 == 1 {
                    emit_inst!(self.asm, Dec, b::r16(Reg16::HL)).unwrap();
                    for i in 0..n {
                        emit_inst!(self.asm, Rrd).unwrap();
                        if i + 1 < n {
                            emit_inst!(self.asm, Dec, b::r16(Reg16::HL)).unwrap();
                        }
                    }
                }
            }
        }
        self.clear_hl_tracking();
        self.val_in_reg
            .retain(|_, r| !RegMask::BC.union(RegMask::DE).intersects(r.mask()));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_bcd_from_int_sym_roundtrips_and_rejects_non_helpers() {
        for int in [
            IntType::U8,
            IntType::I8,
            IntType::U16,
            IntType::I16,
            IntType::U32,
            IntType::I32,
        ] {
            for digits in [1u8, 4, 10] {
                let sym = bcd_from_int_helper_name(int, digits);
                assert_eq!(parse_bcd_from_int_sym(&sym), Some((int, digits)));
            }
        }
        assert_eq!(parse_bcd_from_int_sym("__aun_bcd_from_10_u32_lp"), None);
        assert_eq!(parse_bcd_from_int_sym("__aun_bcd_to_ascii_4"), None);
        assert_eq!(parse_bcd_from_int_sym("__aun_bcd_from_bad_u8"), None);
        assert_eq!(parse_bcd_from_int_sym("__aun_bcd_from_4_u64"), None);
    }
}
