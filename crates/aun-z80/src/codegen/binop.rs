use super::runtime::emit_mul_hl_const;
use super::{BitPackAction, EmitCtx, U8PackTerm};
use crate::analysis::is_signed_ty;
use crate::lir::builder as b;
use crate::lir::{LirEmission, Reg8, Reg16};
use crate::regalloc::RegLoc;
use aun_ir::*;

fn invert_cc(cc: &'static str) -> &'static str {
    match cc {
        "z" => "nz",
        "nz" => "z",
        "c" => "nc",
        "nc" => "c",
        _ => unreachable!(),
    }
}

/// Emits constant left shift of `A` by `k in 0..=8` (clobbers `F`; preserves `BC, DE, HL, IX`).
fn emit_shift_a_left_const(asm: &mut LirEmission, k: u8) {
    emit_shift_a_left_const_for_bits(asm, k, 0x00FF);
}

/// Emits constant left shift of `A` by `k in 0..=8`, omitting the `and` mask after `rrca`
/// when `eff_x_bits` proves all bits shifted past bit 7 are already zero.
fn emit_shift_a_left_const_for_bits(asm: &mut LirEmission, k: u8, eff_x_bits: u16) {
    match k {
        0 => {}
        1..=4 => {
            for _ in 0..k {
                emit_inst!(asm, Add, b::r8(Reg8::A), b::r8(Reg8::A)).unwrap();
            }
        }
        5..=7 => {
            for _ in 0..(8 - k) {
                emit_inst!(asm, Rrca).unwrap();
            }
            if (eff_x_bits & !(0xFFu16 >> k)) != 0 {
                emit_inst!(asm, And, b::arg(&(0xFFu8 << k))).unwrap();
            }
        }
        8.. => {
            emit_inst!(asm, Xor, b::r8(Reg8::A)).unwrap();
        }
    }
}

fn emit_finish_byte_into_reg(
    asm: &mut LirEmission,
    reg_dst: &str,
    reg_src: &str,
    init: bool,
    c: u8,
) {
    match (init, c) {
        (false, 0) => {
            emit_inst!(asm, Ld, b::arg(&reg_dst), b::imm(0)).unwrap();
        }
        (false, _) | (true, 0xFF) => {
            emit_inst!(asm, Ld, b::arg(&reg_dst), b::arg(&c)).unwrap();
        }
        (true, 0) => {
            emit_inst!(asm, Ld, b::arg(&reg_dst), b::arg(&reg_src)).unwrap();
        }
        (true, _) => {
            emit_inst!(asm, Ld, b::r8(Reg8::A), b::arg(&reg_src)).unwrap();
            emit_inst!(asm, Or, b::arg(&c)).unwrap();
            emit_inst!(asm, Ld, b::arg(&reg_dst), b::r8(Reg8::A)).unwrap();
        }
    }
}

fn emit_apply_const_to_hl_byte(asm: &mut LirEmission, reg: &str, c: u8) {
    match c {
        0 => {}
        0xFF => {
            emit_inst!(asm, Ld, b::arg(&reg), b::imm(0xFF)).unwrap();
        }
        _ => {
            emit_inst!(asm, Ld, b::r8(Reg8::A), b::arg(&reg)).unwrap();
            emit_inst!(asm, Or, b::arg(&c)).unwrap();
            emit_inst!(asm, Ld, b::arg(&reg), b::r8(Reg8::A)).unwrap();
        }
    }
}

/// Computes `(A as u16) << k` (`k in 1..=7`) into `HL`, optionally ORing with `DE` (`HL = DE | (A << k)`).
fn emit_u8_shl16_from_a(asm: &mut LirEmission, k: u8, or_into_de: bool) {
    match k {
        1..=4 => {
            emit_inst!(asm, Ld, b::r8(Reg8::L), b::r8(Reg8::A)).unwrap();
            emit_inst!(asm, Ld, b::r8(Reg8::H), b::imm(0)).unwrap();
            for _ in 0..k {
                emit_inst!(asm, Add, b::r16(Reg16::HL), b::r16(Reg16::HL)).unwrap();
            }
            if or_into_de {
                emit_inst!(asm, Ld, b::r8(Reg8::A), b::r8(Reg8::L)).unwrap();
                emit_inst!(asm, Or, b::r8(Reg8::E)).unwrap();
                emit_inst!(asm, Ld, b::r8(Reg8::L), b::r8(Reg8::A)).unwrap();
                emit_inst!(asm, Ld, b::r8(Reg8::A), b::r8(Reg8::H)).unwrap();
                emit_inst!(asm, Or, b::r8(Reg8::D)).unwrap();
                emit_inst!(asm, Ld, b::r8(Reg8::H), b::r8(Reg8::A)).unwrap();
            }
        }
        5 | 6 => {
            for _ in 0..(8 - k) {
                emit_inst!(asm, Rrca).unwrap();
            }
            emit_inst!(asm, Ld, b::r8(Reg8::L), b::r8(Reg8::A)).unwrap();
            emit_inst!(asm, And, b::arg(&((1u8 << k) - 1))).unwrap();
            emit_inst!(asm, Ld, b::r8(Reg8::H), b::r8(Reg8::A)).unwrap();
            emit_inst!(asm, Ld, b::r8(Reg8::A), b::r8(Reg8::L)).unwrap();
            emit_inst!(asm, And, b::arg(&(0xFFu8 << k))).unwrap();
            if or_into_de {
                emit_inst!(asm, Or, b::r8(Reg8::E)).unwrap();
                emit_inst!(asm, Ld, b::r8(Reg8::L), b::r8(Reg8::A)).unwrap();
                emit_inst!(asm, Ld, b::r8(Reg8::A), b::r8(Reg8::H)).unwrap();
                emit_inst!(asm, Or, b::r8(Reg8::D)).unwrap();
                emit_inst!(asm, Ld, b::r8(Reg8::H), b::r8(Reg8::A)).unwrap();
            } else {
                emit_inst!(asm, Ld, b::r8(Reg8::L), b::r8(Reg8::A)).unwrap();
            }
        }
        7 => {
            emit_inst!(asm, Srl, b::r8(Reg8::A)).unwrap();
            emit_inst!(asm, Ld, b::r8(Reg8::H), b::r8(Reg8::A)).unwrap();
            emit_inst!(asm, Ld, b::r8(Reg8::A), b::imm(0)).unwrap();
            emit_inst!(asm, Rra).unwrap();
            if or_into_de {
                emit_inst!(asm, Or, b::r8(Reg8::E)).unwrap();
                emit_inst!(asm, Ld, b::r8(Reg8::L), b::r8(Reg8::A)).unwrap();
                emit_inst!(asm, Ld, b::r8(Reg8::A), b::r8(Reg8::H)).unwrap();
                emit_inst!(asm, Or, b::r8(Reg8::D)).unwrap();
                emit_inst!(asm, Ld, b::r8(Reg8::H), b::r8(Reg8::A)).unwrap();
            } else {
                emit_inst!(asm, Ld, b::r8(Reg8::L), b::r8(Reg8::A)).unwrap();
            }
        }
        _ => unreachable!(),
    }
}

/// Emits unrolled constant shift on `HL` for `k in 0..=16` (clobbers `A, F`; preserves `BC, DE, IX`).
pub(super) fn emit_shift16_hl_const(asm: &mut LirEmission, op: IrBinOp, signed: bool, k: u8) {
    match (op, k) {
        (_, 0) => {}
        (IrBinOp::Shl, 16..) => {
            emit_inst!(asm, Ld, b::r16(Reg16::HL), b::imm(0)).unwrap();
        }
        (IrBinOp::Shl, 1..=6) => {
            for _ in 0..k {
                emit_inst!(asm, Add, b::r16(Reg16::HL), b::r16(Reg16::HL)).unwrap();
            }
        }
        (IrBinOp::Shl, 7) => {
            // (HL << 7): H = (H<<7)|(L>>1), L = (L<<7)
            emit_inst!(asm, Ld, b::r8(Reg8::A), b::r8(Reg8::H)).unwrap();
            emit_inst!(asm, Rra).unwrap();
            emit_inst!(asm, Ld, b::r8(Reg8::A), b::r8(Reg8::L)).unwrap();
            emit_inst!(asm, Rra).unwrap();
            emit_inst!(asm, Ld, b::r8(Reg8::H), b::r8(Reg8::A)).unwrap();
            emit_inst!(asm, Ld, b::r8(Reg8::A), b::imm(0)).unwrap();
            emit_inst!(asm, Rra).unwrap();
            emit_inst!(asm, Ld, b::r8(Reg8::L), b::r8(Reg8::A)).unwrap();
        }
        (IrBinOp::Shl, 8) => {
            emit_inst!(asm, Ld, b::r8(Reg8::H), b::r8(Reg8::L)).unwrap();
            emit_inst!(asm, Ld, b::r8(Reg8::L), b::imm(0)).unwrap();
        }
        (IrBinOp::Shl, 9..=15) => {
            emit_inst!(asm, Ld, b::r8(Reg8::H), b::r8(Reg8::L)).unwrap();
            emit_inst!(asm, Ld, b::r8(Reg8::L), b::imm(0)).unwrap();
            for _ in 0..(k - 8) {
                emit_inst!(asm, Sla, b::r8(Reg8::H)).unwrap();
            }
        }
        (IrBinOp::Shr, 1..=3) => {
            for _ in 0..k {
                if signed {
                    emit_inst!(asm, Sra, b::r8(Reg8::H)).unwrap();
                } else {
                    emit_inst!(asm, Srl, b::r8(Reg8::H)).unwrap();
                }
                emit_inst!(asm, Rr, b::r8(Reg8::L)).unwrap();
            }
        }
        (IrBinOp::Shr, 4..=6) => {
            let n = 8 - k;
            if signed {
                emit_inst!(asm, Ld, b::r8(Reg8::A), b::r8(Reg8::H)).unwrap();
                emit_inst!(asm, Add, b::r8(Reg8::A), b::r8(Reg8::A)).unwrap();
                emit_inst!(asm, Sbc, b::r8(Reg8::A), b::r8(Reg8::A)).unwrap();
            } else {
                emit_inst!(asm, Xor, b::r8(Reg8::A)).unwrap();
            }
            for _ in 0..n {
                emit_inst!(asm, Add, b::r16(Reg16::HL), b::r16(Reg16::HL)).unwrap();
                emit_inst!(asm, Rla).unwrap();
            }
            emit_inst!(asm, Ld, b::r8(Reg8::L), b::r8(Reg8::H)).unwrap();
            emit_inst!(asm, Ld, b::r8(Reg8::H), b::r8(Reg8::A)).unwrap();
        }
        (IrBinOp::Shr, 7) => {
            emit_inst!(asm, Add, b::r16(Reg16::HL), b::r16(Reg16::HL)).unwrap();
            emit_inst!(asm, Ld, b::r8(Reg8::L), b::r8(Reg8::H)).unwrap();
            if signed {
                emit_inst!(asm, Sbc, b::r8(Reg8::A), b::r8(Reg8::A)).unwrap();
            } else {
                emit_inst!(asm, Ld, b::r8(Reg8::A), b::imm(0)).unwrap();
                emit_inst!(asm, Rla).unwrap();
            }
            emit_inst!(asm, Ld, b::r8(Reg8::H), b::r8(Reg8::A)).unwrap();
        }
        (IrBinOp::Shr, 8..=14) => {
            emit_inst!(asm, Ld, b::r8(Reg8::L), b::r8(Reg8::H)).unwrap();
            if signed {
                emit_inst!(asm, Ld, b::r8(Reg8::A), b::r8(Reg8::H)).unwrap();
                emit_inst!(asm, Add, b::r8(Reg8::A), b::r8(Reg8::A)).unwrap();
                emit_inst!(asm, Sbc, b::r8(Reg8::A), b::r8(Reg8::A)).unwrap();
                emit_inst!(asm, Ld, b::r8(Reg8::H), b::r8(Reg8::A)).unwrap();
                for _ in 0..(k - 8) {
                    emit_inst!(asm, Sra, b::r8(Reg8::L)).unwrap();
                }
            } else {
                emit_inst!(asm, Ld, b::r8(Reg8::H), b::imm(0)).unwrap();
                for _ in 0..(k - 8) {
                    emit_inst!(asm, Srl, b::r8(Reg8::L)).unwrap();
                }
            }
        }
        (IrBinOp::Shr, 15) if !signed => {
            emit_inst!(asm, Add, b::r16(Reg16::HL), b::r16(Reg16::HL)).unwrap();
            emit_inst!(asm, Ld, b::r8(Reg8::A), b::imm(0)).unwrap();
            emit_inst!(asm, Rla).unwrap();
            emit_inst!(asm, Ld, b::r8(Reg8::L), b::r8(Reg8::A)).unwrap();
            emit_inst!(asm, Ld, b::r8(Reg8::H), b::imm(0)).unwrap();
        }
        (IrBinOp::Shr, 16..) if !signed => {
            emit_inst!(asm, Ld, b::r16(Reg16::HL), b::imm(0)).unwrap();
        }
        (IrBinOp::Shr, 15..) => {
            emit_inst!(asm, Ld, b::r8(Reg8::A), b::r8(Reg8::H)).unwrap();
            emit_inst!(asm, Add, b::r8(Reg8::A), b::r8(Reg8::A)).unwrap();
            emit_inst!(asm, Sbc, b::r8(Reg8::A), b::r8(Reg8::A)).unwrap();
            emit_inst!(asm, Ld, b::r8(Reg8::L), b::r8(Reg8::A)).unwrap();
            emit_inst!(asm, Ld, b::r8(Reg8::H), b::r8(Reg8::A)).unwrap();
        }
        _ => unreachable!(),
    }
}

impl<'a> EmitCtx<'a> {
    fn emit_load_hi_byte_a_from(&mut self, v: ValueId) {
        if let Some(&c) = self.const_vals.get(&v) {
            let b = ((c as u16) >> 8) as u8;
            if b == 0 {
                emit_inst!(self.asm, Xor, b::r8(Reg8::A)).unwrap();
            } else {
                emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::arg(&b)).unwrap();
            }
        } else if self.val_in_reg.get(&v) == Some(&RegLoc::BC) {
            emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::B)).unwrap();
        } else if self.val_in_reg.get(&v) == Some(&RegLoc::DE) {
            emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::D)).unwrap();
        } else if let Some(&(disp, _)) = self.ix_val_loads.get(&v) {
            emit_inst!(
                self.asm,
                Ld,
                b::r8(Reg8::A),
                b::index_arg(crate::lir::IndexReg::IX, b::arg(&(disp + 1)), false)
            )
            .unwrap();
        } else {
            let hi_mem = self.fmt_val_addr_mem(v, 1);
            emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::arg(&hi_mem)).unwrap();
        }
    }

    fn emit_load_masked_u8_term_into_a(&mut self, term: U8PackTerm) -> u16 {
        let orig_bits = self.possible_bits(term.x_v) & 0x00FF;
        let eff_bits = orig_bits & (term.mask8 as u16);
        if eff_bits == 0 || term.k >= 16 {
            emit_inst!(self.asm, Xor, b::r8(Reg8::A)).unwrap();
            return 0;
        }
        if let Some(&c) = self.const_vals.get(&term.x_v) {
            let b = ((c as u16) & (term.mask8 as u16)) as u8;
            if b == 0 {
                emit_inst!(self.asm, Xor, b::r8(Reg8::A)).unwrap();
            } else {
                emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::arg(&b)).unwrap();
            }
            return eff_bits;
        }
        self.emit_load_a_from(term.x_v);
        if (orig_bits & !(term.mask8 as u16)) != 0 {
            if term.mask8 == 0 {
                emit_inst!(self.asm, Xor, b::r8(Reg8::A)).unwrap();
            } else {
                emit_inst!(self.asm, And, b::arg(&term.mask8)).unwrap();
            }
        }
        eff_bits
    }

    fn emit_u8_pack_term_into_hl(&mut self, term: U8PackTerm) {
        let eff_bits = self.possible_bits(term.x_v) & 0x00FF & (term.mask8 as u16);
        let term_bits = if term.k >= 16 {
            0
        } else {
            eff_bits.wrapping_shl(term.k as u32)
        };
        if term_bits == 0 {
            emit_inst!(self.asm, Ld, b::r16(Reg16::HL), b::imm(0)).unwrap();
        } else if (term_bits & 0xFF00) == 0 {
            let eff = self.emit_load_masked_u8_term_into_a(term);
            emit_shift_a_left_const_for_bits(self.asm, term.k, eff);
            emit_inst!(self.asm, Ld, b::r8(Reg8::L), b::r8(Reg8::A)).unwrap();
            emit_inst!(self.asm, Ld, b::r8(Reg8::H), b::imm(0)).unwrap();
        } else if (term_bits & 0x00FF) == 0 {
            let eff = self.emit_load_masked_u8_term_into_a(term);
            emit_shift_a_left_const_for_bits(self.asm, term.k - 8, eff);
            emit_inst!(self.asm, Ld, b::r8(Reg8::H), b::r8(Reg8::A)).unwrap();
            emit_inst!(self.asm, Ld, b::r8(Reg8::L), b::imm(0)).unwrap();
        } else {
            let _eff = self.emit_load_masked_u8_term_into_a(term);
            emit_u8_shl16_from_a(self.asm, term.k, false);
        }
    }

    fn emit_load_u8_term_direct_reg(&mut self, reg_dst: &str, term: U8PackTerm) -> bool {
        let orig_bits = self.possible_bits(term.x_v) & 0x00FF;
        if (orig_bits & !(term.mask8 as u16)) != 0 || self.const_vals.contains_key(&term.x_v) {
            return false;
        }
        if let Some(&reg) = self.val_in_reg.get(&term.x_v) {
            emit_inst!(self.asm, Ld, b::arg(&reg_dst), b::arg(&reg.reg8_name())).unwrap();
            true
        } else if let Some(&(disp, _)) = self.ix_val_loads.get(&term.x_v) {
            emit_inst!(
                self.asm,
                Ld,
                b::arg(&reg_dst),
                b::index_arg(crate::lir::IndexReg::IX, b::arg(&disp), false)
            )
            .unwrap();
            true
        } else {
            false
        }
    }

    fn emit_u8_term_into_de(&mut self, term: U8PackTerm) {
        let x_bits = self.possible_bits(term.x_v) & 0x00FF & (term.mask8 as u16);
        let term_bits = if term.k >= 16 {
            0
        } else {
            x_bits.wrapping_shl(term.k as u32)
        };
        if term_bits == 0 {
            return;
        }
        if (term_bits & 0xFF00) == 0 {
            if !self.de_e_init && term.k == 0 && self.emit_load_u8_term_direct_reg("e", term) {
                self.de_e_init = true;
                return;
            }
            let eff = self.emit_load_masked_u8_term_into_a(term);
            emit_shift_a_left_const_for_bits(self.asm, term.k, eff);
            if self.de_e_init {
                emit_inst!(self.asm, Or, b::r8(Reg8::E)).unwrap();
            }
            emit_inst!(self.asm, Ld, b::r8(Reg8::E), b::r8(Reg8::A)).unwrap();
            self.de_e_init = true;
        } else if (term_bits & 0x00FF) == 0 {
            if !self.de_d_init && term.k == 8 && self.emit_load_u8_term_direct_reg("d", term) {
                self.de_d_init = true;
                return;
            }
            let eff = self.emit_load_masked_u8_term_into_a(term);
            emit_shift_a_left_const_for_bits(self.asm, term.k - 8, eff);
            if self.de_d_init {
                emit_inst!(self.asm, Or, b::r8(Reg8::D)).unwrap();
            }
            emit_inst!(self.asm, Ld, b::r8(Reg8::D), b::r8(Reg8::A)).unwrap();
            self.de_d_init = true;
        } else {
            let _eff = self.emit_load_masked_u8_term_into_a(term);
            match (self.de_d_init, self.de_e_init) {
                (false, false) => {
                    emit_u8_shl16_from_a(self.asm, term.k, false);
                    emit_inst!(self.asm, Ex, b::r16(Reg16::DE), b::r16(Reg16::HL)).unwrap();
                }
                (true, true) => {
                    emit_u8_shl16_from_a(self.asm, term.k, true);
                    emit_inst!(self.asm, Ex, b::r16(Reg16::DE), b::r16(Reg16::HL)).unwrap();
                }
                (false, true) => {
                    emit_u8_shl16_from_a(self.asm, term.k, false);
                    emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::L)).unwrap();
                    emit_inst!(self.asm, Or, b::r8(Reg8::E)).unwrap();
                    emit_inst!(self.asm, Ld, b::r8(Reg8::E), b::r8(Reg8::A)).unwrap();
                    emit_inst!(self.asm, Ld, b::r8(Reg8::D), b::r8(Reg8::H)).unwrap();
                }
                (true, false) => {
                    emit_u8_shl16_from_a(self.asm, term.k, false);
                    emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::H)).unwrap();
                    emit_inst!(self.asm, Or, b::r8(Reg8::D)).unwrap();
                    emit_inst!(self.asm, Ld, b::r8(Reg8::D), b::r8(Reg8::A)).unwrap();
                    emit_inst!(self.asm, Ld, b::r8(Reg8::E), b::r8(Reg8::L)).unwrap();
                }
            }
            self.de_d_init = true;
            self.de_e_init = true;
        }
    }

    fn emit_other16_into_de(&mut self, val: ValueId) {
        let bits = self.possible_bits(val);
        if bits == 0 {
            return;
        }
        let non_addr = !self.const_addrs.contains_key(&val) && !self.rom_addrs.contains_key(&val);
        if (bits & 0xFF00) == 0 && non_addr {
            self.emit_load_a_from(val);
            if self.de_e_init {
                emit_inst!(self.asm, Or, b::r8(Reg8::E)).unwrap();
            }
            emit_inst!(self.asm, Ld, b::r8(Reg8::E), b::r8(Reg8::A)).unwrap();
            self.de_e_init = true;
        } else if (bits & 0x00FF) == 0
            && non_addr
            && self.ix_val_loads.get(&val).is_none_or(|&(d, _)| d <= 126)
        {
            self.emit_load_hi_byte_a_from(val);
            if self.de_d_init {
                emit_inst!(self.asm, Or, b::r8(Reg8::D)).unwrap();
            }
            emit_inst!(self.asm, Ld, b::r8(Reg8::D), b::r8(Reg8::A)).unwrap();
            self.de_d_init = true;
        } else if !self.de_d_init && !self.de_e_init {
            self.emit_load_de_from(val);
            self.de_d_init = true;
            self.de_e_init = true;
        } else {
            self.emit_load_hl_from(val);
            if self.de_e_init {
                emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::L)).unwrap();
                emit_inst!(self.asm, Or, b::r8(Reg8::E)).unwrap();
                emit_inst!(self.asm, Ld, b::r8(Reg8::E), b::r8(Reg8::A)).unwrap();
            } else {
                emit_inst!(self.asm, Ld, b::r8(Reg8::E), b::r8(Reg8::L)).unwrap();
            }
            if self.de_d_init {
                emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::H)).unwrap();
                emit_inst!(self.asm, Or, b::r8(Reg8::D)).unwrap();
                emit_inst!(self.asm, Ld, b::r8(Reg8::D), b::r8(Reg8::A)).unwrap();
            } else {
                emit_inst!(self.asm, Ld, b::r8(Reg8::D), b::r8(Reg8::H)).unwrap();
            }
            self.de_d_init = true;
            self.de_e_init = true;
        }
    }

    pub(super) fn emit_bitpack_action(&mut self, dst: ValueId, action: BitPackAction) {
        match action {
            BitPackAction::U8Term { pre_other, term } => {
                if let Some(other) = pre_other {
                    self.emit_other16_into_de(other);
                }
                self.emit_u8_term_into_de(term);
            }
            BitPackAction::Other16 { val, val2 } => {
                self.emit_other16_into_de(val);
                if let Some(v2) = val2 {
                    self.emit_other16_into_de(v2);
                }
            }
            BitPackAction::Finish {
                tail_u8,
                tail_other1,
                tail_other2,
                const_lo,
                const_hi,
            } => {
                if let Some(term) = tail_u8 {
                    let x_bits = self.possible_bits(term.x_v) & 0x00FF & (term.mask8 as u16);
                    let term_bits = if term.k >= 16 {
                        0
                    } else {
                        x_bits.wrapping_shl(term.k as u32)
                    };
                    if term_bits != 0 && (term_bits & 0xFF00) == 0 {
                        if !self.de_e_init
                            && const_lo == 0
                            && term.k == 0
                            && self.emit_load_u8_term_direct_reg("l", term)
                        {
                            // L loaded directly
                        } else {
                            let eff = self.emit_load_masked_u8_term_into_a(term);
                            emit_shift_a_left_const_for_bits(self.asm, term.k, eff);
                            if self.de_e_init {
                                emit_inst!(self.asm, Or, b::r8(Reg8::E)).unwrap();
                            }
                            if const_lo == 0xFF {
                                emit_inst!(self.asm, Ld, b::r8(Reg8::L), b::imm(0xFF)).unwrap();
                            } else {
                                if const_lo != 0 {
                                    emit_inst!(self.asm, Or, b::arg(&const_lo)).unwrap();
                                }
                                emit_inst!(self.asm, Ld, b::r8(Reg8::L), b::r8(Reg8::A)).unwrap();
                            }
                        }
                        emit_finish_byte_into_reg(self.asm, "h", "d", self.de_d_init, const_hi);
                        self.de_d_init = false;
                        self.de_e_init = false;
                        self.emit_store_dst_hl(dst);
                        return;
                    }
                    if term_bits != 0 && (term_bits & 0x00FF) == 0 {
                        if !self.de_d_init
                            && const_hi == 0
                            && term.k == 8
                            && self.emit_load_u8_term_direct_reg("h", term)
                        {
                            // H loaded directly
                        } else {
                            let eff = self.emit_load_masked_u8_term_into_a(term);
                            emit_shift_a_left_const_for_bits(self.asm, term.k - 8, eff);
                            if self.de_d_init {
                                emit_inst!(self.asm, Or, b::r8(Reg8::D)).unwrap();
                            }
                            if const_hi == 0xFF {
                                emit_inst!(self.asm, Ld, b::r8(Reg8::H), b::imm(0xFF)).unwrap();
                            } else {
                                if const_hi != 0 {
                                    emit_inst!(self.asm, Or, b::arg(&const_hi)).unwrap();
                                }
                                emit_inst!(self.asm, Ld, b::r8(Reg8::H), b::r8(Reg8::A)).unwrap();
                            }
                        }
                        emit_finish_byte_into_reg(self.asm, "l", "e", self.de_e_init, const_lo);
                        self.de_d_init = false;
                        self.de_e_init = false;
                        self.emit_store_dst_hl(dst);
                        return;
                    }
                    if term_bits != 0 {
                        let _eff = self.emit_load_masked_u8_term_into_a(term);
                        match (self.de_d_init, self.de_e_init) {
                            (false, false) => emit_u8_shl16_from_a(self.asm, term.k, false),
                            (true, true) => emit_u8_shl16_from_a(self.asm, term.k, true),
                            (false, true) => {
                                emit_inst!(self.asm, Ld, b::r8(Reg8::D), b::imm(0)).unwrap();
                                emit_u8_shl16_from_a(self.asm, term.k, true);
                            }
                            (true, false) => {
                                emit_inst!(self.asm, Ld, b::r8(Reg8::E), b::imm(0)).unwrap();
                                emit_u8_shl16_from_a(self.asm, term.k, true);
                            }
                        }
                        emit_apply_const_to_hl_byte(self.asm, "l", const_lo);
                        emit_apply_const_to_hl_byte(self.asm, "h", const_hi);
                        self.de_d_init = false;
                        self.de_e_init = false;
                        self.emit_store_dst_hl(dst);
                        return;
                    }
                } else if let Some(other1) = tail_other1 {
                    if tail_other2.is_none()
                        && !self.de_d_init
                        && !self.de_e_init
                        && const_lo == 0
                        && const_hi == 0
                    {
                        self.emit_load_hl_from(other1);
                        self.de_d_init = false;
                        self.de_e_init = false;
                        self.emit_store_dst_hl(dst);
                        return;
                    }
                    self.emit_other16_into_de(other1);
                    if let Some(other2) = tail_other2 {
                        self.emit_other16_into_de(other2);
                    }
                }

                if self.de_d_init && self.de_e_init && const_lo == 0 && const_hi == 0 {
                    emit_inst!(self.asm, Ex, b::r16(Reg16::DE), b::r16(Reg16::HL)).unwrap();
                } else if !self.de_d_init && !self.de_e_init {
                    let w = ((const_hi as u16) << 8) | (const_lo as u16);
                    emit_inst!(self.asm, Ld, b::r16(Reg16::HL), b::arg(&w)).unwrap();
                } else {
                    emit_finish_byte_into_reg(self.asm, "l", "e", self.de_e_init, const_lo);
                    emit_finish_byte_into_reg(self.asm, "h", "d", self.de_d_init, const_hi);
                }
                self.de_d_init = false;
                self.de_e_init = false;
                self.emit_store_dst_hl(dst);
            }
        }
    }

    fn emit_signed_lt_branch(
        &mut self,
        fname: &str,
        want_lt: bool,
        then_bb: BlockId,
        else_bb: BlockId,
        next_bb_id: Option<BlockId>,
    ) {
        let ovf_lbl = self.fresh_label("cmp_ovf");
        if next_bb_id == Some(then_bb) {
            let no_ovf_false = if want_lt { "p" } else { "m" };
            let ovf_false = if want_lt { "m" } else { "p" };
            emit_inst!(self.asm, Jp, b::symbol("pe".to_string()), b::arg(&ovf_lbl)).unwrap();
            emit_inst!(
                self.asm,
                Jp,
                b::arg(&no_ovf_false),
                b::symbol(format!("{}_bb{}", fname, else_bb))
            )
            .unwrap();
            self.tail_cold_stubs
                .emit_item(crate::lir::LirItem::Label(format!("{}", ovf_lbl)))
                .unwrap();
            emit_inst!(
                self.tail_cold_stubs,
                Jp,
                b::arg(&ovf_false),
                b::symbol(format!("{}_bb{}", fname, else_bb))
            )
            .unwrap();
            emit_inst!(
                self.tail_cold_stubs,
                Jp,
                b::symbol(format!("{}_bb{}", fname, then_bb))
            )
            .unwrap();
        } else {
            let no_ovf_true = if want_lt { "m" } else { "p" };
            let ovf_true = if want_lt { "p" } else { "m" };
            emit_inst!(self.asm, Jp, b::symbol("pe".to_string()), b::arg(&ovf_lbl)).unwrap();
            emit_inst!(
                self.asm,
                Jp,
                b::arg(&no_ovf_true),
                b::symbol(format!("{}_bb{}", fname, then_bb))
            )
            .unwrap();
            if next_bb_id != Some(else_bb) {
                emit_inst!(self.asm, Jp, b::symbol(format!("{}_bb{}", fname, else_bb))).unwrap();
            }
            self.tail_cold_stubs
                .emit_item(crate::lir::LirItem::Label(format!("{}", ovf_lbl)))
                .unwrap();
            emit_inst!(
                self.tail_cold_stubs,
                Jp,
                b::arg(&ovf_true),
                b::symbol(format!("{}_bb{}", fname, then_bb))
            )
            .unwrap();
            emit_inst!(
                self.tail_cold_stubs,
                Jp,
                b::symbol(format!("{}_bb{}", fname, else_bb))
            )
            .unwrap();
        }
    }

    fn emit_signed_lt_bool(&mut self, want_lt: bool, dst: ValueId) {
        let ovf_lbl = self.fresh_label("cmp_ovf");
        let false_lbl = self.fresh_label("cmp_f");
        let done_lbl = self.fresh_label("cmp");
        let no_ovf_true = if want_lt { "m" } else { "p" };
        let ovf_true = if want_lt { "p" } else { "m" };
        emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::imm(1)).unwrap();
        emit_inst!(self.asm, Jp, b::symbol("pe".to_string()), b::arg(&ovf_lbl)).unwrap();
        emit_inst!(self.asm, Jp, b::arg(&no_ovf_true), b::arg(&done_lbl)).unwrap();
        self.asm
            .emit_item(crate::lir::LirItem::Label(format!("{}", false_lbl)))
            .unwrap();
        emit_inst!(self.asm, Xor, b::r8(Reg8::A)).unwrap();
        self.asm
            .emit_item(crate::lir::LirItem::Label(format!("{}", done_lbl)))
            .unwrap();
        self.emit_store_dst_a(dst);

        self.tail_cold_stubs
            .emit_item(crate::lir::LirItem::Label(format!("{}", ovf_lbl)))
            .unwrap();
        emit_inst!(
            self.tail_cold_stubs,
            Jp,
            b::arg(&ovf_true),
            b::arg(&done_lbl)
        )
        .unwrap();
        emit_inst!(self.tail_cold_stubs, Jp, b::arg(&false_lbl)).unwrap();
    }

    /// Matches signed `i16` ordered comparisons reducible to an exact signed high-byte `H`
    /// comparison against `h_k` (`want_lt`: `H < h_k`, otherwise `H >= h_k`):
    /// - `x < K` / `x >= K` when `(K & 0x00FF) == 0` (`h_k = (K >> 8) as i8`)
    /// - `x <= M` / `x > M` when `M < i16::MAX` and `((M + 1) & 0x00FF) == 0` (`h_k = ((M + 1) >> 8) as i8`)
    fn match_signed_i16_high_byte_cmp(
        &self,
        op: IrBinOp,
        lhs: ValueId,
        rhs: ValueId,
    ) -> Option<(ValueId, bool, i8)> {
        let (norm_op, var_v, c_raw) =
            if self.const_vals.contains_key(&lhs) && !self.const_vals.contains_key(&rhs) {
                let flipped = match op {
                    IrBinOp::Eq => IrBinOp::Eq,
                    IrBinOp::Ne => IrBinOp::Ne,
                    IrBinOp::Lt => IrBinOp::Gt,
                    IrBinOp::Le => IrBinOp::Ge,
                    IrBinOp::Gt => IrBinOp::Lt,
                    IrBinOp::Ge => IrBinOp::Le,
                    _ => return None,
                };
                (flipped, rhs, *self.const_vals.get(&lhs)?)
            } else {
                (op, lhs, *self.const_vals.get(&rhs)?)
            };
        if self.const_addrs.contains_key(&var_v) || self.rom_addrs.contains_key(&var_v) {
            return None;
        }
        let c_i16 = c_raw as i16;
        match norm_op {
            IrBinOp::Lt | IrBinOp::Ge if (c_i16 as u16) & 0x00FF == 0 => {
                Some((var_v, norm_op == IrBinOp::Lt, (c_i16 >> 8) as i8))
            }
            IrBinOp::Le | IrBinOp::Gt if c_i16 < i16::MAX && ((c_i16 + 1) as u16) & 0x00FF == 0 => {
                Some((var_v, norm_op == IrBinOp::Le, ((c_i16 + 1) >> 8) as i8))
            }
            _ => None,
        }
    }

    fn emit_signed_i16_high_byte_xor_cp(&mut self, var_v: ValueId, h_k: i8) {
        if let Some(&cv) = self.const_vals.get(&var_v) {
            let hb = (((cv as i16) >> 8) as u8) ^ 0x80;
            emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::arg(&hb)).unwrap();
        } else {
            if self.val_in_reg.get(&var_v) == Some(&RegLoc::BC) {
                emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::B)).unwrap();
            } else if self.val_in_reg.get(&var_v) == Some(&RegLoc::DE) {
                emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::D)).unwrap();
            } else if let Some(&(disp, _)) = self.ix_val_loads.get(&var_v)
                && let Some(hi_d) = disp.checked_add(1)
            {
                emit_inst!(
                    self.asm,
                    Ld,
                    b::r8(Reg8::A),
                    b::index_arg(crate::lir::IndexReg::IX, b::arg(&hi_d), false)
                )
                .unwrap();
            } else {
                let hi_mem = self.fmt_val_addr_mem(var_v, 1);
                emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::arg(&hi_mem)).unwrap();
            }
            emit_inst!(self.asm, Xor, b::imm(0x80)).unwrap();
        }
        let cb = (h_k as u8) ^ 0x80;
        emit_inst!(self.asm, Cp, b::arg(&cb)).unwrap();
    }

    fn emit_bool_from_cc(&mut self, cc: &str, dst: ValueId) {
        match cc {
            "c" => {
                emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::imm(0)).unwrap();
                emit_inst!(self.asm, Rla).unwrap();
            }
            "nc" => {
                emit_inst!(self.asm, Ccf).unwrap();
                emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::imm(0)).unwrap();
                emit_inst!(self.asm, Rla).unwrap();
            }
            _ => {
                let done = self.fresh_label("cmp");
                emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::imm(1)).unwrap();
                emit_inst!(self.asm, Jr, b::arg(&cc), b::arg(&done)).unwrap();
                emit_inst!(self.asm, Xor, b::r8(Reg8::A)).unwrap();
                self.asm
                    .emit_item(crate::lir::LirItem::Label(format!("{}", done)))
                    .unwrap();
            }
        }
        self.emit_store_dst_a(dst);
    }

    /// Sets Z flag iff 16-bit `var_v == 0`, folding fused `(a | b | c | ...) == 0`
    /// chains directly into an 8-bit `A` OR-chain (`ld a, (ix+d); or (ix+d+1); ...`).
    fn emit_or_zero_16_var(&mut self, var_v: ValueId) {
        if let Some(leaves) = self.fused_bitor_zero_leaves.get(&var_v) {
            let mut first = true;
            for &leaf in leaves {
                if let Some(&c) = self.const_vals.get(&leaf) {
                    let w = c as u16;
                    let lo = (w & 0xFF) as u8;
                    let hi = (w >> 8) as u8;
                    let combined = lo | hi;
                    if first {
                        if combined == 0 {
                            emit_inst!(self.asm, Xor, b::r8(Reg8::A)).unwrap();
                        } else {
                            emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::arg(&combined)).unwrap();
                            emit_inst!(self.asm, Or, b::r8(Reg8::A)).unwrap();
                        }
                        first = false;
                    } else if combined != 0 {
                        emit_inst!(self.asm, Or, b::arg(&combined)).unwrap();
                    }
                } else if let Some(&(disp, _)) = self.ix_val_loads.get(&leaf)
                    && disp <= 126
                {
                    if first {
                        emit_inst!(
                            self.asm,
                            Ld,
                            b::r8(Reg8::A),
                            b::index_arg(crate::lir::IndexReg::IX, b::arg(&disp), false)
                        )
                        .unwrap();
                        emit_inst!(
                            self.asm,
                            Or,
                            b::index_arg(crate::lir::IndexReg::IX, b::arg(&(disp + 1)), false,)
                        )
                        .unwrap();
                        first = false;
                    } else {
                        emit_inst!(
                            self.asm,
                            Or,
                            b::index_arg(crate::lir::IndexReg::IX, b::arg(&disp), false,)
                        )
                        .unwrap();
                        emit_inst!(
                            self.asm,
                            Or,
                            b::index_arg(crate::lir::IndexReg::IX, b::arg(&(disp + 1)), false,)
                        )
                        .unwrap();
                    }
                } else if self.val_in_reg.get(&leaf) == Some(&RegLoc::BC) {
                    if first {
                        emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::B)).unwrap();
                        emit_inst!(self.asm, Or, b::r8(Reg8::C)).unwrap();
                        first = false;
                    } else {
                        emit_inst!(self.asm, Or, b::r8(Reg8::B)).unwrap();
                        emit_inst!(self.asm, Or, b::r8(Reg8::C)).unwrap();
                    }
                } else if self.val_in_reg.get(&leaf) == Some(&RegLoc::DE) {
                    if first {
                        emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::D)).unwrap();
                        emit_inst!(self.asm, Or, b::r8(Reg8::E)).unwrap();
                        first = false;
                    } else {
                        emit_inst!(self.asm, Or, b::r8(Reg8::D)).unwrap();
                        emit_inst!(self.asm, Or, b::r8(Reg8::E)).unwrap();
                    }
                } else {
                    // Load into HL without disturbing A (direct 16-bit load).
                    let va = self.fmt_val_mem(leaf);
                    emit_inst!(self.asm, Ld, b::r16(Reg16::HL), b::arg(&va)).unwrap();
                    self.hl_ptr = None;
                    self.hl_val = None;
                    if first {
                        emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::H)).unwrap();
                        emit_inst!(self.asm, Or, b::r8(Reg8::L)).unwrap();
                        first = false;
                    } else {
                        emit_inst!(self.asm, Or, b::r8(Reg8::H)).unwrap();
                        emit_inst!(self.asm, Or, b::r8(Reg8::L)).unwrap();
                    }
                }
            }
            return;
        }
        if self.val_in_reg.get(&var_v) == Some(&RegLoc::BC) {
            emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::B)).unwrap();
            emit_inst!(self.asm, Or, b::r8(Reg8::C)).unwrap();
        } else if self.val_in_reg.get(&var_v) == Some(&RegLoc::DE) {
            emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::D)).unwrap();
            emit_inst!(self.asm, Or, b::r8(Reg8::E)).unwrap();
        } else if let Some(&(disp, _)) = self.ix_val_loads.get(&var_v)
            && disp <= 126
        {
            emit_inst!(
                self.asm,
                Ld,
                b::r8(Reg8::A),
                b::index_arg(crate::lir::IndexReg::IX, b::arg(&disp), false)
            )
            .unwrap();
            emit_inst!(
                self.asm,
                Or,
                b::index_arg(crate::lir::IndexReg::IX, b::arg(&(disp + 1)), false,)
            )
            .unwrap();
        } else {
            self.emit_load_hl_from(var_v);
            emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::H)).unwrap();
            emit_inst!(self.asm, Or, b::r8(Reg8::L)).unwrap();
        }
    }

    fn emit_load_16_into_bc(&mut self, v: ValueId) {
        if let Some(&c) = self.const_vals.get(&v) {
            emit_inst!(self.asm, Ld, b::r16(Reg16::BC), b::arg(&(c as u16))).unwrap();
        } else if self.val_in_reg.get(&v) == Some(&RegLoc::BC) {
            // already in BC
        } else if self.val_in_reg.get(&v) == Some(&RegLoc::DE) {
            emit_inst!(self.asm, Ld, b::r8(Reg8::B), b::r8(Reg8::D)).unwrap();
            emit_inst!(self.asm, Ld, b::r8(Reg8::C), b::r8(Reg8::E)).unwrap();
        } else if let Some(&(disp, _)) = self.ix_val_loads.get(&v) {
            emit_inst!(
                self.asm,
                Ld,
                b::r8(Reg8::C),
                b::index_arg(crate::lir::IndexReg::IX, b::arg(&disp), false)
            )
            .unwrap();
            emit_inst!(
                self.asm,
                Ld,
                b::r8(Reg8::B),
                b::index_arg(crate::lir::IndexReg::IX, b::arg(&(disp + 1)), false)
            )
            .unwrap();
        } else {
            let va = self.fmt_val_mem(v);
            emit_inst!(self.asm, Ld, b::r16(Reg16::BC), b::arg(&va)).unwrap();
        }
    }

    fn emit_load_mul16_32_operands(&mut self, lhs: ValueId, rhs: ValueId, signed: bool) {
        let lhs_fused = self.fused_mul16_32_cast.get(&lhs).copied();
        let rhs_fused = self.fused_mul16_32_cast.get(&rhs).copied();

        let load_one = |this: &mut Self, v: ValueId, fused: Option<(ValueId, u16)>, reg: &str| {
            if let Some((src, from_sz)) = fused {
                if from_sz == 1 {
                    this.emit_load_a_from(src);
                    let (lo, hi) = if reg == "de" { ("e", "d") } else { ("c", "b") };
                    emit_inst!(this.asm, Ld, b::arg(&lo), b::r8(Reg8::A)).unwrap();
                    if signed {
                        emit_inst!(this.asm, Add, b::r8(Reg8::A), b::r8(Reg8::A)).unwrap();
                        emit_inst!(this.asm, Sbc, b::r8(Reg8::A), b::r8(Reg8::A)).unwrap();
                        emit_inst!(this.asm, Ld, b::arg(&hi), b::r8(Reg8::A)).unwrap();
                    } else {
                        emit_inst!(this.asm, Ld, b::arg(&hi), b::imm(0)).unwrap();
                    }
                } else if reg == "de" {
                    this.emit_load_de_from(src);
                } else {
                    this.emit_load_16_into_bc(src);
                }
            } else {
                this.emit_load_word32(v, false, reg, false);
            }
        };

        // Load `de` first so if `lhs` is in `BC`, `ld d, b; ld e, c` reads `BC` before `rhs` overwrites it.
        load_one(self, lhs, lhs_fused, "de");
        load_one(self, rhs, rhs_fused, "bc");
    }

    pub(super) fn emit_load_word32(&mut self, v: ValueId, hi: bool, reg: &str, flip_msb: bool) {
        if let Some(&c) = self.const_vals.get(&v) {
            let u = c as u32;
            let mut w = if hi { (u >> 16) as u16 } else { u as u16 };
            if hi && flip_msb {
                w ^= 0x8000;
            }
            emit_inst!(self.asm, Ld, b::arg(&reg), b::arg(&w)).unwrap();
        } else if let Some(&(disp, _)) = self.ix_val_loads.get(&v) {
            debug_assert!(super::index_disp_fits(disp, if hi { 4 } else { 2 }));
            let d0 = if hi { disp + 2 } else { disp };
            let (lo_r, hi_r) = if reg == "hl" { ("l", "h") } else { ("e", "d") };
            emit_inst!(
                self.asm,
                Ld,
                b::arg(&lo_r),
                b::index_arg(crate::lir::IndexReg::IX, b::arg(&d0), false)
            )
            .unwrap();
            emit_inst!(
                self.asm,
                Ld,
                b::arg(&hi_r),
                b::index_arg(crate::lir::IndexReg::IX, b::arg(&(d0 + 1)), false)
            )
            .unwrap();
            if hi && flip_msb {
                emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::arg(&hi_r)).unwrap();
                emit_inst!(self.asm, Xor, b::imm(0x80)).unwrap();
                emit_inst!(self.asm, Ld, b::arg(&hi_r), b::r8(Reg8::A)).unwrap();
            }
        } else {
            let addr = self.fmt_val_addr_mem(v, if hi { 2 } else { 0 });
            emit_inst!(self.asm, Ld, b::arg(&reg), b::arg(&addr)).unwrap();
            if hi && flip_msb {
                let hi_r = if reg == "hl" { "h" } else { "d" };
                emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::arg(&hi_r)).unwrap();
                emit_inst!(self.asm, Xor, b::imm(0x80)).unwrap();
                emit_inst!(self.asm, Ld, b::arg(&hi_r), b::r8(Reg8::A)).unwrap();
            }
        }
    }

    fn emit_cmp32_flags(&mut self, a_val: ValueId, b_val: ValueId, signed: bool, ordered: bool) {
        if !ordered {
            if let (Some(&ca), Some(&cb)) =
                (self.const_vals.get(&a_val), self.const_vals.get(&b_val))
            {
                if (ca as u32) == (cb as u32) {
                    emit_inst!(self.asm, Xor, b::r8(Reg8::A)).unwrap();
                } else {
                    emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::imm(1)).unwrap();
                    emit_inst!(self.asm, Or, b::r8(Reg8::A)).unwrap();
                }
                return;
            }
            let (var_a, var_b) =
                if self.const_vals.contains_key(&a_val) && !self.const_vals.contains_key(&b_val) {
                    (b_val, a_val)
                } else {
                    (a_val, b_val)
                };
            let const_b = self.const_vals.get(&var_b).map(|&c| c as u32);
            let ne_lbl = self.fresh_label("cmp32_ne");
            self.emit_load_word32(var_a, false, "hl", false);
            if const_b.is_some_and(|u| (u & 0xFFFF) == 0) {
                emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::H)).unwrap();
                emit_inst!(self.asm, Or, b::r8(Reg8::L)).unwrap();
            } else {
                self.emit_load_word32(var_b, false, "de", false);
                emit_inst!(self.asm, Or, b::r8(Reg8::A)).unwrap();
                emit_inst!(self.asm, Sbc, b::r16(Reg16::HL), b::r16(Reg16::DE)).unwrap();
            }
            emit_inst!(self.asm, Jr, b::symbol("nz".to_string()), b::arg(&ne_lbl)).unwrap();
            self.emit_load_word32(var_a, true, "hl", false);
            if const_b.is_some_and(|u| (u >> 16) == 0) {
                emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::H)).unwrap();
                emit_inst!(self.asm, Or, b::r8(Reg8::L)).unwrap();
            } else {
                self.emit_load_word32(var_b, true, "de", false);
                emit_inst!(self.asm, Or, b::r8(Reg8::A)).unwrap();
                emit_inst!(self.asm, Sbc, b::r16(Reg16::HL), b::r16(Reg16::DE)).unwrap();
            }
            self.asm
                .emit_item(crate::lir::LirItem::Label(format!("{}", ne_lbl)))
                .unwrap();
            return;
        }
        self.emit_load_word32(a_val, false, "hl", false);
        self.emit_load_word32(b_val, false, "de", false);
        emit_inst!(self.asm, Or, b::r8(Reg8::A)).unwrap();
        emit_inst!(self.asm, Sbc, b::r16(Reg16::HL), b::r16(Reg16::DE)).unwrap();
        if signed {
            emit_inst!(self.asm, Push, b::r16(Reg16::AF)).unwrap();
            self.emit_load_word32(a_val, true, "hl", true);
            self.emit_load_word32(b_val, true, "de", true);
            emit_inst!(self.asm, Pop, b::r16(Reg16::AF)).unwrap();
        } else {
            self.emit_load_word32(a_val, true, "hl", false);
            self.emit_load_word32(b_val, true, "de", false);
        }
        emit_inst!(self.asm, Sbc, b::r16(Reg16::HL), b::r16(Reg16::DE)).unwrap();
    }

    pub(super) fn emit_fused_cmp_branch(
        &mut self,
        fname: &str,
        op: IrBinOp,
        ty: &IrType,
        lhs: ValueId,
        rhs: ValueId,
        branch: (BlockId, BlockId, Option<BlockId>),
    ) {
        let (then_bb, else_bb, next_bb_id) = branch;
        let signed = is_signed_ty(ty);
        let sz = self.program.type_size(ty);

        let emit_branch_cc = |cc: &'static str, asm: &mut LirEmission| {
            if next_bb_id == Some(then_bb) {
                emit_inst!(
                    asm,
                    Jp,
                    b::arg(&invert_cc(cc)),
                    b::symbol(format!("{}_bb{}", fname, else_bb))
                )
                .unwrap();
            } else {
                emit_inst!(
                    asm,
                    Jp,
                    b::arg(&cc),
                    b::symbol(format!("{}_bb{}", fname, then_bb))
                )
                .unwrap();
                if next_bb_id != Some(else_bb) {
                    emit_inst!(asm, Jp, b::symbol(format!("{}_bb{}", fname, else_bb))).unwrap();
                }
            }
        };

        // Fast idiom 1: signed 16-bit comparisons against `0` (`bit 7, h` / `ld a, h; or l`)
        if sz == 2 && signed {
            let zero_cmp = if self.const_vals.get(&rhs) == Some(&0) {
                Some((lhs, op))
            } else if self.const_vals.get(&lhs) == Some(&0) {
                let flipped = match op {
                    IrBinOp::Eq => IrBinOp::Eq,
                    IrBinOp::Ne => IrBinOp::Ne,
                    IrBinOp::Lt => IrBinOp::Gt,
                    IrBinOp::Le => IrBinOp::Ge,
                    IrBinOp::Gt => IrBinOp::Lt,
                    IrBinOp::Ge => IrBinOp::Le,
                    _ => unreachable!(),
                };
                Some((rhs, flipped))
            } else {
                None
            };
            if let Some((var_v, norm_op)) = zero_cmp {
                match norm_op {
                    IrBinOp::Lt | IrBinOp::Ge => {
                        self.emit_load_hl_from(var_v);
                        emit_inst!(self.asm, Bit, b::imm(7), b::r8(Reg8::H)).unwrap();
                        let cc = if norm_op == IrBinOp::Lt { "nz" } else { "z" };
                        emit_branch_cc(cc, self.asm);
                        return;
                    }
                    IrBinOp::Gt | IrBinOp::Le => {
                        let (true_bb, false_bb) = if norm_op == IrBinOp::Gt {
                            (then_bb, else_bb)
                        } else {
                            (else_bb, then_bb)
                        };
                        self.emit_load_hl_from(var_v);
                        emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::H)).unwrap();
                        emit_inst!(self.asm, Or, b::r8(Reg8::L)).unwrap();
                        emit_inst!(
                            self.asm,
                            Jp,
                            b::symbol("z".to_string()),
                            b::symbol(format!("{}_bb{}", fname, false_bb))
                        )
                        .unwrap();
                        emit_inst!(self.asm, Bit, b::imm(7), b::r8(Reg8::H)).unwrap();
                        if next_bb_id == Some(true_bb) {
                            emit_inst!(
                                self.asm,
                                Jp,
                                b::symbol("nz".to_string()),
                                b::symbol(format!("{}_bb{}", fname, false_bb))
                            )
                            .unwrap();
                        } else {
                            emit_inst!(
                                self.asm,
                                Jp,
                                b::symbol("z".to_string()),
                                b::symbol(format!("{}_bb{}", fname, true_bb))
                            )
                            .unwrap();
                            if next_bb_id != Some(false_bb) {
                                emit_inst!(
                                    self.asm,
                                    Jp,
                                    b::symbol(format!("{}_bb{}", fname, false_bb))
                                )
                                .unwrap();
                            }
                        }
                        return;
                    }
                    _ => {}
                }
            }
            if let Some((var_v, want_lt, h_k)) = self.match_signed_i16_high_byte_cmp(op, lhs, rhs) {
                if h_k == 0 {
                    if self.val_in_reg.get(&var_v) == Some(&RegLoc::BC) {
                        emit_inst!(self.asm, Bit, b::imm(7), b::r8(Reg8::B)).unwrap();
                    } else if self.val_in_reg.get(&var_v) == Some(&RegLoc::DE) {
                        emit_inst!(self.asm, Bit, b::imm(7), b::r8(Reg8::D)).unwrap();
                    } else if let Some(&(disp, _)) = self.ix_val_loads.get(&var_v)
                        && let Some(hi_d) = disp.checked_add(1)
                    {
                        emit_inst!(
                            self.asm,
                            Bit,
                            b::imm(7),
                            b::index_arg(crate::lir::IndexReg::IX, b::arg(&hi_d), false)
                        )
                        .unwrap();
                    } else {
                        self.emit_load_hl_from(var_v);
                        emit_inst!(self.asm, Bit, b::imm(7), b::r8(Reg8::H)).unwrap();
                    }
                    emit_branch_cc(if want_lt { "nz" } else { "z" }, self.asm);
                } else {
                    self.emit_signed_i16_high_byte_xor_cp(var_v, h_k);
                    emit_branch_cc(if want_lt { "c" } else { "nc" }, self.asm);
                }
                return;
            }
        }

        // Fast idiom 2: 16-bit compact unsigned/equality constant compares
        if sz == 2 {
            let (norm_op, var_v, const_opt) =
                if self.const_vals.contains_key(&lhs) && !self.const_vals.contains_key(&rhs) {
                    let flipped = match op {
                        IrBinOp::Eq => IrBinOp::Eq,
                        IrBinOp::Ne => IrBinOp::Ne,
                        IrBinOp::Lt => IrBinOp::Gt,
                        IrBinOp::Le => IrBinOp::Ge,
                        IrBinOp::Gt => IrBinOp::Lt,
                        IrBinOp::Ge => IrBinOp::Le,
                        _ => unreachable!(),
                    };
                    (flipped, rhs, self.const_vals.get(&lhs).copied())
                } else {
                    (op, lhs, self.const_vals.get(&rhs).copied())
                };
            if let Some(c_raw) = const_opt {
                match (norm_op, c_raw, signed) {
                    (IrBinOp::Eq, 0, _) | (IrBinOp::Lt, 1, false) | (IrBinOp::Le, 0, false) => {
                        self.emit_or_zero_16_var(var_v);
                        emit_branch_cc("z", self.asm);
                        return;
                    }
                    (IrBinOp::Ne, 0, _) | (IrBinOp::Ge, 1, false) | (IrBinOp::Gt, 0, false) => {
                        self.emit_or_zero_16_var(var_v);
                        emit_branch_cc("nz", self.asm);
                        return;
                    }
                    (IrBinOp::Eq | IrBinOp::Ne, 1, _) => {
                        self.emit_load_hl_from(var_v);
                        self.clear_hl_tracking();
                        emit_inst!(self.asm, Dec, b::r16(Reg16::HL)).unwrap();
                        emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::H)).unwrap();
                        emit_inst!(self.asm, Or, b::r8(Reg8::L)).unwrap();
                        let cc = if norm_op == IrBinOp::Eq { "z" } else { "nz" };
                        emit_branch_cc(cc, self.asm);
                        return;
                    }
                    (IrBinOp::Lt, 256, false) | (IrBinOp::Le, 255, false) => {
                        self.emit_load_hl_from(var_v);
                        emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::H)).unwrap();
                        emit_inst!(self.asm, Or, b::r8(Reg8::A)).unwrap();
                        emit_branch_cc("z", self.asm);
                        return;
                    }
                    (IrBinOp::Ge, 256, false) | (IrBinOp::Gt, 255, false) => {
                        self.emit_load_hl_from(var_v);
                        emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::H)).unwrap();
                        emit_inst!(self.asm, Or, b::r8(Reg8::A)).unwrap();
                        emit_branch_cc("nz", self.asm);
                        return;
                    }
                    // #96 Phase 2 (`OptGoal::Speed` only): split 16-bit small-constant unsigned
                    // comparisons (e.g., `wait > 1`) into a high-byte `or a; jp nz` fast path
                    // before checking the low byte with `cp thresh`.
                    (IrBinOp::Gt, 1..=254, false)
                    | (IrBinOp::Ge, 2..=255, false)
                    | (IrBinOp::Le, 1..=254, false)
                    | (IrBinOp::Lt, 2..=255, false)
                        if self.program.fn_opt_goal(self.func.id) == aun_ir::OptGoal::Speed =>
                    {
                        let (thresh, hi_nz_is_true, lo_cc) = match norm_op {
                            IrBinOp::Gt => ((c_raw + 1) as u8, true, "nc"),
                            IrBinOp::Ge => (c_raw as u8, true, "nc"),
                            IrBinOp::Le => ((c_raw + 1) as u8, false, "c"),
                            IrBinOp::Lt => (c_raw as u8, false, "c"),
                            _ => unreachable!(),
                        };
                        let hi_nz_target = if hi_nz_is_true { then_bb } else { else_bb };
                        if self.val_in_reg.get(&var_v) == Some(&RegLoc::BC) {
                            emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::B)).unwrap();
                            emit_inst!(self.asm, Or, b::r8(Reg8::A)).unwrap();
                            emit_inst!(
                                self.asm,
                                Jp,
                                b::symbol("nz".to_string()),
                                b::symbol(format!("{}_bb{}", fname, hi_nz_target))
                            )
                            .unwrap();
                            emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::C)).unwrap();
                        } else if self.val_in_reg.get(&var_v) == Some(&RegLoc::DE) {
                            emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::D)).unwrap();
                            emit_inst!(self.asm, Or, b::r8(Reg8::A)).unwrap();
                            emit_inst!(
                                self.asm,
                                Jp,
                                b::symbol("nz".to_string()),
                                b::symbol(format!("{}_bb{}", fname, hi_nz_target))
                            )
                            .unwrap();
                            emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::E)).unwrap();
                        } else if let Some(&(disp, _)) = self.ix_val_loads.get(&var_v)
                            && let Some(hi_d) = disp.checked_add(1)
                        {
                            emit_inst!(
                                self.asm,
                                Ld,
                                b::r8(Reg8::A),
                                b::index_arg(crate::lir::IndexReg::IX, b::arg(&hi_d), false)
                            )
                            .unwrap();
                            emit_inst!(self.asm, Or, b::r8(Reg8::A)).unwrap();
                            emit_inst!(
                                self.asm,
                                Jp,
                                b::symbol("nz".to_string()),
                                b::symbol(format!("{}_bb{}", fname, hi_nz_target))
                            )
                            .unwrap();
                            emit_inst!(
                                self.asm,
                                Ld,
                                b::r8(Reg8::A),
                                b::index_arg(crate::lir::IndexReg::IX, b::arg(&disp), false)
                            )
                            .unwrap();
                        } else {
                            self.emit_load_hl_from(var_v);
                            emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::H)).unwrap();
                            emit_inst!(self.asm, Or, b::r8(Reg8::A)).unwrap();
                            emit_inst!(
                                self.asm,
                                Jp,
                                b::symbol("nz".to_string()),
                                b::symbol(format!("{}_bb{}", fname, hi_nz_target))
                            )
                            .unwrap();
                            emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::L)).unwrap();
                        }
                        emit_inst!(self.asm, Cp, b::imm(u16::from(thresh))).unwrap();
                        emit_branch_cc(lo_cc, self.asm);
                        return;
                    }
                    _ => {}
                }
            }
            if let Some((var_v, want_lt, h_k)) = self.match_signed_i16_high_byte_cmp(op, lhs, rhs) {
                if h_k == 0 {
                    if self.val_in_reg.get(&var_v) == Some(&RegLoc::BC) {
                        emit_inst!(self.asm, Bit, b::imm(7), b::r8(Reg8::B)).unwrap();
                    } else if self.val_in_reg.get(&var_v) == Some(&RegLoc::DE) {
                        emit_inst!(self.asm, Bit, b::imm(7), b::r8(Reg8::D)).unwrap();
                    } else if let Some(&(disp, _)) = self.ix_val_loads.get(&var_v)
                        && let Some(hi_d) = disp.checked_add(1)
                    {
                        emit_inst!(
                            self.asm,
                            Bit,
                            b::imm(7),
                            b::index_arg(crate::lir::IndexReg::IX, b::arg(&hi_d), false)
                        )
                        .unwrap();
                    } else {
                        self.emit_load_hl_from(var_v);
                        emit_inst!(self.asm, Bit, b::imm(7), b::r8(Reg8::H)).unwrap();
                    }
                    emit_branch_cc(if want_lt { "nz" } else { "z" }, self.asm);
                } else {
                    self.emit_signed_i16_high_byte_xor_cp(var_v, h_k);
                    emit_branch_cc(if want_lt { "c" } else { "nc" }, self.asm);
                }
                return;
            }
        }

        // Fast idiom 2b: 32-bit `x == 0` / `x != 0`, or unsigned `x > 0` / `x <= 0`
        if sz == 4 {
            let zero_target = if self.const_vals.get(&rhs) == Some(&0)
                && (matches!(op, IrBinOp::Eq | IrBinOp::Ne)
                    || (!signed && matches!(op, IrBinOp::Gt | IrBinOp::Le)))
            {
                Some((
                    lhs,
                    match op {
                        IrBinOp::Eq | IrBinOp::Le => "z",
                        IrBinOp::Ne | IrBinOp::Gt => "nz",
                        _ => unreachable!(),
                    },
                ))
            } else if self.const_vals.get(&lhs) == Some(&0)
                && (matches!(op, IrBinOp::Eq | IrBinOp::Ne)
                    || (!signed && matches!(op, IrBinOp::Lt | IrBinOp::Ge)))
            {
                Some((
                    rhs,
                    match op {
                        IrBinOp::Eq | IrBinOp::Ge => "z",
                        IrBinOp::Ne | IrBinOp::Lt => "nz",
                        _ => unreachable!(),
                    },
                ))
            } else {
                None
            };
            if let Some((var_v, cc)) = zero_target {
                self.emit_load_hlde_from(var_v);
                emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::E)).unwrap();
                emit_inst!(self.asm, Or, b::r8(Reg8::D)).unwrap();
                emit_inst!(self.asm, Or, b::r8(Reg8::L)).unwrap();
                emit_inst!(self.asm, Or, b::r8(Reg8::H)).unwrap();
                emit_branch_cc(cc, self.asm);
                return;
            }
        }

        // Fast idiom 3: 8-bit `x == 0` / `x != 0`, or unsigned `x > 0` / `x <= 0` -> `or a`!
        if sz == 1
            && self.const_vals.get(&rhs) == Some(&0)
            && (matches!(op, IrBinOp::Eq | IrBinOp::Ne)
                || (!signed && matches!(op, IrBinOp::Gt | IrBinOp::Le)))
        {
            self.emit_load_a_from(lhs);
            emit_inst!(self.asm, Or, b::r8(Reg8::A)).unwrap();
            let cc = match op {
                IrBinOp::Eq | IrBinOp::Le => "z",
                IrBinOp::Ne | IrBinOp::Gt => "nz",
                _ => unreachable!(),
            };
            emit_branch_cc(cc, self.asm);
            return;
        }

        // Fast idiom 3b: unsigned 8-bit `x > C` / `x <= C` (C < 255) -> `cp (C+1); nc/c`!
        if sz == 1
            && !signed
            && matches!(op, IrBinOp::Gt | IrBinOp::Le)
            && let Some(&c_raw) = self.const_vals.get(&rhs)
            && (0..255).contains(&c_raw)
        {
            self.emit_load_a_from(lhs);
            emit_inst!(self.asm, Cp, b::arg(&((c_raw + 1) as u8))).unwrap();
            let cc = if op == IrBinOp::Gt { "nc" } else { "c" };
            emit_branch_cc(cc, self.asm);
            return;
        }

        // Fast idiom 3c: signed 8-bit `x < 0` / `x >= 0` -> `bit 7, a`, and `x > 0` / `x <= 0` -> `dec a; cp 0x7F`!
        if sz == 1 && signed && self.const_vals.get(&rhs) == Some(&0) {
            self.emit_load_a_from(lhs);
            match op {
                IrBinOp::Lt | IrBinOp::Ge => {
                    emit_inst!(self.asm, Bit, b::imm(7), b::r8(Reg8::A)).unwrap();
                    let cc = if op == IrBinOp::Lt { "nz" } else { "z" };
                    emit_branch_cc(cc, self.asm);
                    return;
                }
                IrBinOp::Gt | IrBinOp::Le => {
                    emit_inst!(self.asm, Dec, b::r8(Reg8::A)).unwrap();
                    emit_inst!(self.asm, Cp, b::imm(0x7F)).unwrap();
                    let cc = if op == IrBinOp::Gt { "c" } else { "nc" };
                    emit_branch_cc(cc, self.asm);
                    return;
                }
                _ => {}
            }
        }

        let (a_val, b_val, cc) = match op {
            IrBinOp::Eq => (lhs, rhs, "z"),
            IrBinOp::Ne => (lhs, rhs, "nz"),
            IrBinOp::Lt => (lhs, rhs, "c"),
            IrBinOp::Ge => (lhs, rhs, "nc"),
            IrBinOp::Le => (rhs, lhs, "nc"),
            IrBinOp::Gt => (rhs, lhs, "c"),
            _ => unreachable!(),
        };
        let ordered = !matches!(op, IrBinOp::Eq | IrBinOp::Ne);

        match sz {
            1 => {
                if !signed || !ordered {
                    if let Some(&c) = self.const_vals.get(&b_val) {
                        self.emit_load_a_from(a_val);
                        emit_inst!(self.asm, Cp, b::arg(&((c & 0xFF) as u8))).unwrap();
                    } else if let Some(&reg) = self.val_in_reg.get(&b_val)
                        && reg.byte_size() == 1
                    {
                        self.emit_load_a_from(a_val);
                        emit_inst!(self.asm, Cp, b::arg(&reg.reg8_name())).unwrap();
                    } else if let Some(&(disp, _)) = self.ix_val_loads.get(&b_val) {
                        self.emit_load_a_from(a_val);
                        emit_inst!(
                            self.asm,
                            Cp,
                            b::index_arg(crate::lir::IndexReg::IX, b::arg(&disp), false,)
                        )
                        .unwrap();
                    } else {
                        self.emit_load_a_from(b_val);
                        emit_inst!(self.asm, Ld, b::r8(Reg8::D), b::r8(Reg8::A)).unwrap();
                        self.emit_load_a_from(a_val);
                        emit_inst!(self.asm, Cp, b::r8(Reg8::D)).unwrap();
                    }
                } else if let Some(&c) = self.const_vals.get(&b_val) {
                    let cb = (c as u8) ^ 0x80;
                    if let Some(&ca) = self.const_vals.get(&a_val) {
                        emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::arg(&((ca as u8) ^ 0x80)))
                            .unwrap();
                    } else {
                        self.emit_load_a_from(a_val);
                        emit_inst!(self.asm, Xor, b::imm(0x80)).unwrap();
                    }
                    emit_inst!(self.asm, Cp, b::arg(&cb)).unwrap();
                } else {
                    self.emit_load_a_from(b_val);
                    emit_inst!(self.asm, Xor, b::imm(0x80)).unwrap();
                    emit_inst!(self.asm, Ld, b::r8(Reg8::D), b::r8(Reg8::A)).unwrap();
                    if let Some(&ca) = self.const_vals.get(&a_val) {
                        emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::arg(&((ca as u8) ^ 0x80)))
                            .unwrap();
                    } else {
                        self.emit_load_a_from(a_val);
                        emit_inst!(self.asm, Xor, b::imm(0x80)).unwrap();
                    }
                    emit_inst!(self.asm, Cp, b::r8(Reg8::D)).unwrap();
                }
                emit_branch_cc(cc, self.asm);
            }
            2 => {
                if signed && ordered {
                    let (sa, sb, want_lt) = match op {
                        IrBinOp::Lt => (lhs, rhs, true),
                        IrBinOp::Ge => (lhs, rhs, false),
                        IrBinOp::Gt => (rhs, lhs, true),
                        IrBinOp::Le => (rhs, lhs, false),
                        _ => unreachable!(),
                    };
                    self.emit_load_hl_from(sa);
                    self.emit_load_de_from(sb);
                    self.clear_hl_tracking();
                    if self.use_cmp_s16_helper
                        && ((self.program.fn_opt_goal(self.func.id) == aun_ir::OptGoal::Size
                            && self.func.cycle_budget.is_none())
                            || !self.cur_bb_in_loop)
                    {
                        self.runtime_needs.cmp_s16 = true;
                        emit_inst!(self.asm, Call, b::symbol("__aun_cmp_s16".to_string())).unwrap();
                        let cc = if want_lt { "c" } else { "nc" };
                        emit_branch_cc(cc, self.asm);
                    } else {
                        emit_inst!(self.asm, Or, b::r8(Reg8::A)).unwrap();
                        emit_inst!(self.asm, Sbc, b::r16(Reg16::HL), b::r16(Reg16::DE)).unwrap();
                        self.emit_signed_lt_branch(fname, want_lt, then_bb, else_bb, next_bb_id);
                    }
                } else {
                    self.emit_load_hl_from(a_val);
                    self.emit_load_de_from(b_val);
                    self.clear_hl_tracking();
                    emit_inst!(self.asm, Or, b::r8(Reg8::A)).unwrap();
                    emit_inst!(self.asm, Sbc, b::r16(Reg16::HL), b::r16(Reg16::DE)).unwrap();
                    emit_branch_cc(cc, self.asm);
                }
            }
            4 => {
                self.clear_hl_tracking();
                self.emit_cmp32_flags(a_val, b_val, signed, ordered);
                emit_branch_cc(cc, self.asm);
            }
            _ => {}
        }
    }

    /// Loads the operands into `DE` / `BC` (extending 8-bit values) and calls the saturating
    /// multiply helper for `size`, which leaves the result in `A` (1 byte) or `HL` (2 bytes).
    fn emit_saturating_mul(
        &mut self,
        dst: ValueId,
        signed: bool,
        frac_bits: u8,
        size: u16,
        lhs: ValueId,
        rhs: ValueId,
    ) {
        let extend = |asm: &mut LirEmission, lo: &str, hi: &str| {
            emit_inst!(asm, Ld, b::arg(&lo), b::r8(Reg8::A)).unwrap();
            if signed {
                emit_inst!(asm, Add, b::r8(Reg8::A), b::r8(Reg8::A)).unwrap();
                emit_inst!(asm, Sbc, b::r8(Reg8::A), b::r8(Reg8::A)).unwrap();
                emit_inst!(asm, Ld, b::arg(&hi), b::r8(Reg8::A)).unwrap();
            } else {
                emit_inst!(asm, Ld, b::arg(&hi), b::imm(0)).unwrap();
            }
        };
        // `lhs` waits on the stack while `rhs` loads, since `rhs` may live in `D` / `E`.
        if size == 1 {
            self.emit_load_a_from(lhs);
            extend(self.asm, "l", "h");
        } else {
            self.emit_load_hl_from(lhs);
        }
        emit_inst!(self.asm, Push, b::r16(Reg16::HL)).unwrap();
        if size == 1 {
            self.emit_load_a_from(rhs);
            extend(self.asm, "c", "b");
        } else {
            self.emit_load_hl_from(rhs);
            emit_inst!(self.asm, Ld, b::r8(Reg8::B), b::r8(Reg8::H)).unwrap();
            emit_inst!(self.asm, Ld, b::r8(Reg8::C), b::r8(Reg8::L)).unwrap();
        }
        emit_inst!(self.asm, Pop, b::r16(Reg16::DE)).unwrap();
        if frac_bits == 0 {
            emit_inst!(self.asm, Xor, b::r8(Reg8::A)).unwrap();
        } else {
            emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::arg(&frac_bits)).unwrap();
        }
        self.runtime_needs.mulu16_32 = true;
        let prefix = if signed {
            self.runtime_needs.muls16_32 = true;
            self.runtime_needs.smulsat = true;
            "__aun_smulsat"
        } else {
            self.runtime_needs.umulsat = true;
            "__aun_umulsat"
        };
        emit_inst!(self.asm, Call, b::symbol(format!("{}{}", prefix, size * 8))).unwrap();
        self.val_in_reg
            .retain(|_, &mut vr| !crate::regalloc::RegMask::BC.intersects(vr.mask()));
        if size == 1 {
            self.emit_store_dst_a(dst);
        } else {
            self.emit_store_dst_hl(dst);
        }
    }

    /// Clamps a 32-bit saturating add/sub from the flags of the high-word `adc`/`sbc`. On entry
    /// the wrapped low word is stored and the high word is in `HL`; the caller stores `HL`.
    fn emit_clamp32(&mut self, op: IrBinOp, signed: bool, da_mem: &b::Arg) {
        let ok = self.fresh_label("sat");
        if !signed {
            let limit = if op == IrBinOp::Add {
                "0xFFFF"
            } else {
                "0x0000"
            };
            emit_inst!(self.asm, Jr, b::symbol("nc".to_string()), b::arg(&ok)).unwrap();
            emit_inst!(self.asm, Ld, b::r16(Reg16::HL), b::arg(&limit)).unwrap();
            emit_inst!(self.asm, Ld, b::arg(&da_mem), b::r16(Reg16::HL)).unwrap();
        } else {
            // A negative wrapped result means the true value overflowed upwards.
            let max = self.fresh_label("sat");
            emit_inst!(self.asm, Jp, b::symbol("po".to_string()), b::arg(&ok)).unwrap();
            emit_inst!(self.asm, Jp, b::symbol("m".to_string()), b::arg(&max)).unwrap();
            emit_inst!(self.asm, Ld, b::r16(Reg16::HL), b::imm(0x0000)).unwrap();
            emit_inst!(self.asm, Ld, b::arg(&da_mem), b::r16(Reg16::HL)).unwrap();
            emit_inst!(self.asm, Ld, b::r16(Reg16::HL), b::imm(0x8000)).unwrap();
            emit_inst!(self.asm, Jr, b::arg(&ok)).unwrap();
            self.asm
                .emit_item(crate::lir::LirItem::Label(format!("{}", max)))
                .unwrap();
            emit_inst!(self.asm, Ld, b::r16(Reg16::HL), b::imm(0xFFFF)).unwrap();
            emit_inst!(self.asm, Ld, b::arg(&da_mem), b::r16(Reg16::HL)).unwrap();
            emit_inst!(self.asm, Ld, b::r16(Reg16::HL), b::imm(0x7FFF)).unwrap();
        }
        self.asm
            .emit_item(crate::lir::LirItem::Label(format!("{}", ok)))
            .unwrap();
    }

    pub(super) fn emit_binop(
        &mut self,
        dst: ValueId,
        op: IrBinOp,
        mode: ArithMode,
        ty: &IrType,
        lhs: ValueId,
        rhs: ValueId,
    ) {
        let signed = is_signed_ty(ty);
        let frac_bits = match ty {
            IrType::Fixed { frac_bits, .. } => *frac_bits,
            _ => 0,
        };

        // Debug arithmetic guards are lowered into MIR before register allocation.
        // 8/16-bit saturating `*|` (integer and fixed-point) goes through the clamping helpers.
        if op == IrBinOp::Mul && mode == ArithMode::Saturating && self.program.type_size(ty) <= 2 {
            let size = self.program.type_size(ty);
            self.emit_saturating_mul(dst, signed, frac_bits, size, lhs, rhs);
            return;
        }

        // Handle comparisons first (result is always 1-byte Bool in A)
        let is_cmp = matches!(
            op,
            IrBinOp::Eq | IrBinOp::Ne | IrBinOp::Lt | IrBinOp::Le | IrBinOp::Gt | IrBinOp::Ge
        );
        if is_cmp {
            let done = self.fresh_label("cmp");
            let sz = self.program.type_size(ty);
            // Fast idioms for comparisons against 0 / constants (0 scratch spills!)
            if sz == 1
                && self.const_vals.get(&rhs) == Some(&0)
                && (matches!(op, IrBinOp::Eq | IrBinOp::Ne)
                    || (!signed && matches!(op, IrBinOp::Gt | IrBinOp::Le)))
            {
                self.emit_load_a_from(lhs);
                emit_inst!(self.asm, Or, b::r8(Reg8::A)).unwrap();
                let cc = match op {
                    IrBinOp::Eq | IrBinOp::Le => "z",
                    IrBinOp::Ne | IrBinOp::Gt => "nz",
                    _ => unreachable!(),
                };
                emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::imm(1)).unwrap();
                emit_inst!(self.asm, Jr, b::arg(&cc), b::arg(&done)).unwrap();
                emit_inst!(self.asm, Xor, b::r8(Reg8::A)).unwrap();
                self.asm
                    .emit_item(crate::lir::LirItem::Label(format!("{}", done)))
                    .unwrap();
                self.emit_store_dst_a(dst);
                return;
            }
            if sz == 2 && signed {
                let zero_cmp = if self.const_vals.get(&rhs) == Some(&0) {
                    Some((lhs, op))
                } else if self.const_vals.get(&lhs) == Some(&0) {
                    let flipped = match op {
                        IrBinOp::Eq => IrBinOp::Eq,
                        IrBinOp::Ne => IrBinOp::Ne,
                        IrBinOp::Lt => IrBinOp::Gt,
                        IrBinOp::Le => IrBinOp::Ge,
                        IrBinOp::Gt => IrBinOp::Lt,
                        IrBinOp::Ge => IrBinOp::Le,
                        _ => unreachable!(),
                    };
                    Some((rhs, flipped))
                } else {
                    None
                };
                if let Some((var_v, norm_op)) = zero_cmp {
                    match norm_op {
                        IrBinOp::Lt | IrBinOp::Ge => {
                            self.emit_load_hl_from(var_v);
                            emit_inst!(self.asm, Add, b::r16(Reg16::HL), b::r16(Reg16::HL))
                                .unwrap();
                            if norm_op == IrBinOp::Ge {
                                emit_inst!(self.asm, Ccf).unwrap();
                            }
                            emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::imm(0)).unwrap();
                            emit_inst!(self.asm, Rla).unwrap();
                            self.emit_store_dst_a(dst);
                            return;
                        }
                        IrBinOp::Gt => {
                            self.emit_load_hl_from(var_v);
                            emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::H)).unwrap();
                            emit_inst!(self.asm, Or, b::r8(Reg8::L)).unwrap();
                            emit_inst!(self.asm, Jr, b::symbol("z".to_string()), b::arg(&done))
                                .unwrap();
                            emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::imm(1)).unwrap();
                            emit_inst!(self.asm, Bit, b::imm(7), b::r8(Reg8::H)).unwrap();
                            emit_inst!(self.asm, Jr, b::symbol("z".to_string()), b::arg(&done))
                                .unwrap();
                            emit_inst!(self.asm, Xor, b::r8(Reg8::A)).unwrap();
                            self.asm
                                .emit_item(crate::lir::LirItem::Label(format!("{}", done)))
                                .unwrap();
                            self.emit_store_dst_a(dst);
                            return;
                        }
                        IrBinOp::Le => {
                            self.emit_load_hl_from(var_v);
                            emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::H)).unwrap();
                            emit_inst!(self.asm, Or, b::r8(Reg8::L)).unwrap();
                            emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::imm(1)).unwrap();
                            emit_inst!(self.asm, Jr, b::symbol("z".to_string()), b::arg(&done))
                                .unwrap();
                            emit_inst!(self.asm, Bit, b::imm(7), b::r8(Reg8::H)).unwrap();
                            emit_inst!(self.asm, Jr, b::symbol("nz".to_string()), b::arg(&done))
                                .unwrap();
                            emit_inst!(self.asm, Xor, b::r8(Reg8::A)).unwrap();
                            self.asm
                                .emit_item(crate::lir::LirItem::Label(format!("{}", done)))
                                .unwrap();
                            self.emit_store_dst_a(dst);
                            return;
                        }
                        _ => {}
                    }
                }
                if let Some((var_v, want_lt, h_k)) =
                    self.match_signed_i16_high_byte_cmp(op, lhs, rhs)
                {
                    if h_k == 0 {
                        self.emit_load_hl_from(var_v);
                        emit_inst!(self.asm, Add, b::r16(Reg16::HL), b::r16(Reg16::HL)).unwrap();
                        if !want_lt {
                            emit_inst!(self.asm, Ccf).unwrap();
                        }
                        emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::imm(0)).unwrap();
                        emit_inst!(self.asm, Rla).unwrap();
                        self.emit_store_dst_a(dst);
                    } else {
                        self.emit_signed_i16_high_byte_xor_cp(var_v, h_k);
                        self.emit_bool_from_cc(if want_lt { "c" } else { "nc" }, dst);
                    }
                    return;
                }
            }
            if sz == 2
                && self.const_vals.get(&rhs) == Some(&0)
                && (matches!(op, IrBinOp::Eq | IrBinOp::Ne)
                    || (!signed && matches!(op, IrBinOp::Gt | IrBinOp::Le)))
            {
                self.emit_or_zero_16_var(lhs);
                let cc = match op {
                    IrBinOp::Eq | IrBinOp::Le => "z",
                    IrBinOp::Ne | IrBinOp::Gt => "nz",
                    _ => unreachable!(),
                };
                emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::imm(1)).unwrap();
                emit_inst!(self.asm, Jr, b::arg(&cc), b::arg(&done)).unwrap();
                emit_inst!(self.asm, Xor, b::r8(Reg8::A)).unwrap();
                self.asm
                    .emit_item(crate::lir::LirItem::Label(format!("{}", done)))
                    .unwrap();
                self.emit_store_dst_a(dst);
                return;
            }
            if sz == 4 {
                let zero_target = if self.const_vals.get(&rhs) == Some(&0)
                    && (matches!(op, IrBinOp::Eq | IrBinOp::Ne)
                        || (!signed && matches!(op, IrBinOp::Gt | IrBinOp::Le)))
                {
                    Some((
                        lhs,
                        match op {
                            IrBinOp::Eq | IrBinOp::Le => "z",
                            IrBinOp::Ne | IrBinOp::Gt => "nz",
                            _ => unreachable!(),
                        },
                    ))
                } else if self.const_vals.get(&lhs) == Some(&0)
                    && (matches!(op, IrBinOp::Eq | IrBinOp::Ne)
                        || (!signed && matches!(op, IrBinOp::Lt | IrBinOp::Ge)))
                {
                    Some((
                        rhs,
                        match op {
                            IrBinOp::Eq | IrBinOp::Ge => "z",
                            IrBinOp::Ne | IrBinOp::Lt => "nz",
                            _ => unreachable!(),
                        },
                    ))
                } else {
                    None
                };
                if let Some((var_v, cc)) = zero_target {
                    self.emit_load_hlde_from(var_v);
                    emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::E)).unwrap();
                    emit_inst!(self.asm, Or, b::r8(Reg8::D)).unwrap();
                    emit_inst!(self.asm, Or, b::r8(Reg8::L)).unwrap();
                    emit_inst!(self.asm, Or, b::r8(Reg8::H)).unwrap();
                    emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::imm(1)).unwrap();
                    emit_inst!(self.asm, Jr, b::arg(&cc), b::arg(&done)).unwrap();
                    emit_inst!(self.asm, Xor, b::r8(Reg8::A)).unwrap();
                    self.asm
                        .emit_item(crate::lir::LirItem::Label(format!("{}", done)))
                        .unwrap();
                    self.emit_store_dst_a(dst);
                    return;
                }
            }
            if sz == 1
                && !signed
                && matches!(op, IrBinOp::Gt | IrBinOp::Le)
                && let Some(&c_raw) = self.const_vals.get(&rhs)
                && (0..255).contains(&c_raw)
            {
                self.emit_load_a_from(lhs);
                emit_inst!(self.asm, Cp, b::arg(&((c_raw + 1) as u8))).unwrap();
                let cc = if op == IrBinOp::Gt { "nc" } else { "c" };
                emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::imm(1)).unwrap();
                emit_inst!(self.asm, Jr, b::arg(&cc), b::arg(&done)).unwrap();
                emit_inst!(self.asm, Xor, b::r8(Reg8::A)).unwrap();
                self.asm
                    .emit_item(crate::lir::LirItem::Label(format!("{}", done)))
                    .unwrap();
                self.emit_store_dst_a(dst);
                return;
            }

            let (a_val, b_val, cc) = match op {
                IrBinOp::Eq => (lhs, rhs, "z"),
                IrBinOp::Ne => (lhs, rhs, "nz"),
                IrBinOp::Lt => (lhs, rhs, "c"),
                IrBinOp::Ge => (lhs, rhs, "nc"),
                IrBinOp::Le => (rhs, lhs, "nc"),
                IrBinOp::Gt => (rhs, lhs, "c"),
                _ => unreachable!(),
            };
            let ordered = !matches!(op, IrBinOp::Eq | IrBinOp::Ne);
            match sz {
                1 => {
                    if !signed || !ordered {
                        if let Some(&c) = self.const_vals.get(&b_val) {
                            self.emit_load_a_from(a_val);
                            emit_inst!(self.asm, Cp, b::arg(&((c & 0xFF) as u8))).unwrap();
                        } else if let Some(&reg) = self.val_in_reg.get(&b_val)
                            && reg.byte_size() == 1
                        {
                            self.emit_load_a_from(a_val);
                            emit_inst!(self.asm, Cp, b::arg(&reg.reg8_name())).unwrap();
                        } else if let Some(&(disp, _)) = self.ix_val_loads.get(&b_val) {
                            self.emit_load_a_from(a_val);
                            emit_inst!(
                                self.asm,
                                Cp,
                                b::index_arg(crate::lir::IndexReg::IX, b::arg(&disp), false,)
                            )
                            .unwrap();
                        } else {
                            self.emit_load_a_from(b_val);
                            emit_inst!(self.asm, Ld, b::r8(Reg8::D), b::r8(Reg8::A)).unwrap();
                            self.emit_load_a_from(a_val);
                            emit_inst!(self.asm, Cp, b::r8(Reg8::D)).unwrap();
                        }
                    } else if let Some(&c) = self.const_vals.get(&b_val) {
                        let cb = (c as u8) ^ 0x80;
                        if let Some(&ca) = self.const_vals.get(&a_val) {
                            emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::arg(&((ca as u8) ^ 0x80)))
                                .unwrap();
                        } else {
                            self.emit_load_a_from(a_val);
                            emit_inst!(self.asm, Xor, b::imm(0x80)).unwrap();
                        }
                        emit_inst!(self.asm, Cp, b::arg(&cb)).unwrap();
                    } else {
                        self.emit_load_a_from(b_val);
                        emit_inst!(self.asm, Xor, b::imm(0x80)).unwrap();
                        emit_inst!(self.asm, Ld, b::r8(Reg8::D), b::r8(Reg8::A)).unwrap();
                        if let Some(&ca) = self.const_vals.get(&a_val) {
                            emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::arg(&((ca as u8) ^ 0x80)))
                                .unwrap();
                        } else {
                            self.emit_load_a_from(a_val);
                            emit_inst!(self.asm, Xor, b::imm(0x80)).unwrap();
                        }
                        emit_inst!(self.asm, Cp, b::r8(Reg8::D)).unwrap();
                    }
                    self.emit_bool_from_cc(cc, dst);
                }
                2 => {
                    if signed && ordered {
                        let (sa, sb, want_lt) = match op {
                            IrBinOp::Lt => (lhs, rhs, true),
                            IrBinOp::Ge => (lhs, rhs, false),
                            IrBinOp::Gt => (rhs, lhs, true),
                            IrBinOp::Le => (rhs, lhs, false),
                            _ => unreachable!(),
                        };
                        self.emit_load_hl_from(sa);
                        self.emit_load_de_from(sb);
                        if self.use_cmp_s16_helper
                        && ((self.program.fn_opt_goal(self.func.id) == aun_ir::OptGoal::Size
                            && self.func.cycle_budget.is_none())
                            || !self.cur_bb_in_loop)
                    {
                            self.runtime_needs.cmp_s16 = true;
                            emit_inst!(self.asm, Call, b::symbol("__aun_cmp_s16".to_string()))
                                .unwrap();
                            let cc = if want_lt { "c" } else { "nc" };
                            self.emit_bool_from_cc(cc, dst);
                        } else {
                            emit_inst!(self.asm, Or, b::r8(Reg8::A)).unwrap();
                            emit_inst!(self.asm, Sbc, b::r16(Reg16::HL), b::r16(Reg16::DE))
                                .unwrap();
                            self.emit_signed_lt_bool(want_lt, dst);
                        }
                    } else {
                        self.emit_load_hl_from(a_val);
                        self.emit_load_de_from(b_val);
                        emit_inst!(self.asm, Or, b::r8(Reg8::A)).unwrap();
                        emit_inst!(self.asm, Sbc, b::r16(Reg16::HL), b::r16(Reg16::DE)).unwrap();
                        self.emit_bool_from_cc(cc, dst);
                    }
                }
                4 => {
                    self.emit_cmp32_flags(a_val, b_val, signed, ordered);
                    self.emit_bool_from_cc(cc, dst);
                }
                _ => {}
            }
            return;
        }

        match self.program.type_size(ty) {
            1 => {
                if matches!(op, IrBinOp::Shl | IrBinOp::Shr) {
                    if let Some(&k_raw) = self.const_vals.get(&rhs) {
                        let k = k_raw.clamp(0, 8) as u8;
                        if let Some(&cl) = self.const_vals.get(&lhs) {
                            emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::arg(&((cl & 0xFF) as u8)))
                                .unwrap();
                        } else {
                            self.emit_load_a_from(lhs);
                        }
                        match (op, k) {
                            (_, 0) => {}
                            (IrBinOp::Shl, 8) => {
                                emit_inst!(self.asm, Xor, b::r8(Reg8::A)).unwrap();
                            }
                            (IrBinOp::Shr, 8) if !signed => {
                                emit_inst!(self.asm, Xor, b::r8(Reg8::A)).unwrap();
                            }
                            (IrBinOp::Shr, 8) => {
                                emit_inst!(self.asm, Add, b::r8(Reg8::A), b::r8(Reg8::A)).unwrap();
                                emit_inst!(self.asm, Sbc, b::r8(Reg8::A), b::r8(Reg8::A)).unwrap();
                            }
                            (IrBinOp::Shl, 1..=7) => emit_shift_a_left_const(self.asm, k),
                            (IrBinOp::Shr, 1..=3) => {
                                for _ in 0..k {
                                    if signed {
                                        emit_inst!(self.asm, Sra, b::r8(Reg8::A)).unwrap();
                                    } else {
                                        emit_inst!(self.asm, Srl, b::r8(Reg8::A)).unwrap();
                                    }
                                }
                            }
                            (IrBinOp::Shr, 4..=7) if !signed => {
                                for _ in 0..(8 - k) {
                                    emit_inst!(self.asm, Rlca).unwrap();
                                }
                                emit_inst!(self.asm, And, b::arg(&(0xFFu8 >> k))).unwrap();
                            }
                            _ => {
                                let loop_lbl = self.fresh_label("sh_lp");
                                emit_inst!(self.asm, Ld, b::r8(Reg8::B), b::arg(&k)).unwrap();
                                self.asm
                                    .emit_item(crate::lir::LirItem::Label(format!("{}", loop_lbl)))
                                    .unwrap();
                                match op {
                                    IrBinOp::Shl => {
                                        emit_inst!(self.asm, Add, b::r8(Reg8::A), b::r8(Reg8::A))
                                            .unwrap();
                                    }
                                    IrBinOp::Shr if signed => (|| -> std::fmt::Result {
                                        emit_inst!(self.asm, Sra, b::r8(Reg8::A))?;
                                        Ok(())
                                    })(
                                    )
                                    .unwrap(),
                                    IrBinOp::Shr => {
                                        emit_inst!(self.asm, Srl, b::r8(Reg8::A)).unwrap();
                                    }
                                    _ => unreachable!(),
                                }
                                emit_inst!(self.asm, Djnz, b::arg(&loop_lbl)).unwrap();
                            }
                        }
                        self.emit_store_dst_a(dst);
                        return;
                    }
                    if self.const_vals.get(&lhs).is_some_and(|&c| (c & 0xFF) == 0) {
                        emit_inst!(self.asm, Xor, b::r8(Reg8::A)).unwrap();
                        self.emit_store_dst_a(dst);
                        return;
                    }
                    let loop_lbl = self.fresh_label("sh_lp");
                    let done_lbl = self.fresh_label("sh_dn");
                    if self.val_in_reg.get(&lhs) == Some(&RegLoc::B) {
                        self.emit_load_a_from(rhs);
                        emit_inst!(self.asm, Or, b::r8(Reg8::A)).unwrap();
                        emit_inst!(self.asm, Ld, b::r8(Reg8::E), b::r8(Reg8::A)).unwrap();
                        emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::B)).unwrap();
                        emit_inst!(self.asm, Ld, b::r8(Reg8::B), b::r8(Reg8::E)).unwrap();
                    } else {
                        self.emit_load_a_from(rhs);
                        emit_inst!(self.asm, Or, b::r8(Reg8::A)).unwrap();
                        emit_inst!(self.asm, Ld, b::r8(Reg8::B), b::r8(Reg8::A)).unwrap();
                        self.emit_load_a_from(lhs);
                    }
                    emit_inst!(self.asm, Jr, b::symbol("z".to_string()), b::arg(&done_lbl))
                        .unwrap();
                    self.asm
                        .emit_item(crate::lir::LirItem::Label(format!("{}", loop_lbl)))
                        .unwrap();
                    match op {
                        IrBinOp::Shl => {
                            emit_inst!(self.asm, Add, b::r8(Reg8::A), b::r8(Reg8::A)).unwrap();
                        }
                        IrBinOp::Shr if signed => {
                            emit_inst!(self.asm, Sra, b::r8(Reg8::A)).unwrap();
                        }
                        IrBinOp::Shr => {
                            emit_inst!(self.asm, Srl, b::r8(Reg8::A)).unwrap();
                        }
                        _ => unreachable!(),
                    }
                    emit_inst!(self.asm, Djnz, b::arg(&loop_lbl)).unwrap();
                    self.asm
                        .emit_item(crate::lir::LirItem::Label(format!("{}", done_lbl)))
                        .unwrap();
                    self.emit_store_dst_a(dst);
                    return;
                }
                // Fast 8-bit `C - x` (including `0 - x` -> `neg`) (non-saturating)
                if mode != ArithMode::Saturating
                    && op == IrBinOp::Sub
                    && let Some(&cl_raw) = self.const_vals.get(&lhs)
                {
                    let cl = (cl_raw & 0xFF) as u8;
                    if let Some(&cr) = self.const_vals.get(&rhs) {
                        let b = cl.wrapping_sub((cr & 0xFF) as u8);
                        if b == 0 {
                            emit_inst!(self.asm, Xor, b::r8(Reg8::A)).unwrap();
                        } else {
                            emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::arg(&b)).unwrap();
                        }
                    } else if cl == 0 {
                        self.emit_load_a_from(rhs);
                        emit_inst!(self.asm, Neg).unwrap();
                    } else {
                        self.emit_load_a_from(rhs);
                        emit_inst!(self.asm, Ld, b::r8(Reg8::D), b::r8(Reg8::A)).unwrap();
                        emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::arg(&cl)).unwrap();
                        emit_inst!(self.asm, Sub, b::r8(Reg8::D)).unwrap();
                    }
                    self.emit_store_dst_a(dst);
                    return;
                }
                // Fast 8-bit saturating Add / Sub with constant, B/C register, or `(ix + d)` RHS (#67-2)
                if mode == ArithMode::Saturating && matches!(op, IrBinOp::Add | IrBinOp::Sub) {
                    // For commutative unsigned/signed saturating Add, normalize constant to RHS.
                    let (s_lhs, s_rhs) = if op == IrBinOp::Add
                        && self.const_vals.contains_key(&lhs)
                        && !self.const_vals.contains_key(&rhs)
                    {
                        (rhs, lhs)
                    } else {
                        (lhs, rhs)
                    };
                    let direct_rhs: Option<b::Arg> =
                        if let Some(&c_raw) = self.const_vals.get(&s_rhs) {
                            let c = (c_raw & 0xFF) as u8;
                            if c == 0 {
                                self.emit_load_a_from(s_lhs);
                                self.emit_store_dst_a(dst);
                                return;
                            }
                            Some(b::imm(c.into()))
                        } else if let Some(&reg) = self.val_in_reg.get(&s_rhs)
                            && reg.byte_size() == 1
                        {
                            Some(b::arg(reg.reg8_name()))
                        } else if let Some(&(disp, _)) = self.ix_val_loads.get(&s_rhs) {
                            Some(b::index(crate::lir::IndexReg::IX, i16::from(disp)))
                        } else {
                            None
                        };
                    // Unsigned ±1 needs no branch: the carry of the step folds it back.
                    if !signed && self.const_vals.get(&s_rhs).is_some_and(|&c| c & 0xFF == 1) {
                        self.emit_load_a_from(s_lhs);
                        if op == IrBinOp::Add {
                            emit_inst!(self.asm, Add, b::r8(Reg8::A), b::imm(0x01)).unwrap();
                            emit_inst!(self.asm, Sbc, b::r8(Reg8::A), b::imm(0x00)).unwrap();
                        } else {
                            emit_inst!(self.asm, Sub, b::imm(0x01)).unwrap();
                            emit_inst!(self.asm, Adc, b::r8(Reg8::A), b::imm(0x00)).unwrap();
                        }
                        self.emit_store_dst_a(dst);
                        return;
                    }
                    if let Some(rhs_op) = direct_rhs {
                        self.emit_load_a_from(s_lhs);
                        let lbl = self.fresh_label("sat");
                        match op {
                            IrBinOp::Add => {
                                emit_inst!(self.asm, Add, b::r8(Reg8::A), b::arg(&rhs_op)).unwrap();
                            }
                            IrBinOp::Sub => {
                                emit_inst!(self.asm, Sub, b::arg(&rhs_op)).unwrap();
                            }
                            _ => unreachable!(),
                        }
                        if !signed {
                            emit_inst!(self.asm, Jr, b::symbol("nc".to_string()), b::arg(&lbl))
                                .unwrap();
                            if op == IrBinOp::Add {
                                emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::imm(0xFF)).unwrap();
                            } else {
                                emit_inst!(self.asm, Xor, b::r8(Reg8::A)).unwrap();
                            }
                        } else {
                            emit_inst!(self.asm, Jp, b::symbol("po".to_string()), b::arg(&lbl))
                                .unwrap();
                            emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::imm(0x7F)).unwrap();
                            emit_inst!(self.asm, Jp, b::symbol("m".to_string()), b::arg(&lbl))
                                .unwrap();
                            emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::imm(0x80)).unwrap();
                        }
                        self.asm
                            .emit_item(crate::lir::LirItem::Label(format!("{}", lbl)))
                            .unwrap();
                        self.emit_store_dst_a(dst);
                        return;
                    }
                }
                // Fast 8-bit immediate arithmetic/bitwise when `rhs` is a constant (non-saturating)
                if mode != ArithMode::Saturating
                    && let Some(&c_raw) = self.const_vals.get(&rhs)
                    && matches!(
                        op,
                        IrBinOp::Add
                            | IrBinOp::Sub
                            | IrBinOp::BitAnd
                            | IrBinOp::BitOr
                            | IrBinOp::BitXor
                    )
                {
                    let c = (c_raw & 0xFF) as u8;
                    self.emit_load_a_from(lhs);
                    match (op, c) {
                        (IrBinOp::Add, 0)
                        | (IrBinOp::Sub, 0)
                        | (IrBinOp::BitOr, 0)
                        | (IrBinOp::BitXor, 0) => {}
                        (IrBinOp::Add, 1) => {
                            emit_inst!(self.asm, Inc, b::r8(Reg8::A)).unwrap();
                        }
                        (IrBinOp::Add, 2) => {
                            emit_inst!(self.asm, Inc, b::r8(Reg8::A)).unwrap();
                            emit_inst!(self.asm, Inc, b::r8(Reg8::A)).unwrap();
                        }
                        (IrBinOp::Add, _) => {
                            emit_inst!(self.asm, Add, b::r8(Reg8::A), b::arg(&c)).unwrap();
                        }
                        (IrBinOp::Sub, 1) => {
                            emit_inst!(self.asm, Dec, b::r8(Reg8::A)).unwrap();
                        }
                        (IrBinOp::Sub, 2) => {
                            emit_inst!(self.asm, Dec, b::r8(Reg8::A)).unwrap();
                            emit_inst!(self.asm, Dec, b::r8(Reg8::A)).unwrap();
                        }
                        (IrBinOp::Sub, _) => {
                            emit_inst!(self.asm, Sub, b::arg(&c)).unwrap();
                        }
                        (IrBinOp::BitAnd, 0) => {
                            emit_inst!(self.asm, Xor, b::r8(Reg8::A)).unwrap();
                        }
                        (IrBinOp::BitAnd, 0xFF) => {}
                        (IrBinOp::BitAnd, _) => {
                            emit_inst!(self.asm, And, b::arg(&c)).unwrap();
                        }
                        (IrBinOp::BitOr, 0xFF) => {
                            emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::imm(0xFF)).unwrap();
                        }
                        (IrBinOp::BitOr, _) => {
                            emit_inst!(self.asm, Or, b::arg(&c)).unwrap();
                        }
                        (IrBinOp::BitXor, 0xFF) => {
                            emit_inst!(self.asm, Cpl).unwrap();
                        }
                        (IrBinOp::BitXor, _) => {
                            emit_inst!(self.asm, Xor, b::arg(&c)).unwrap();
                        }
                        _ => unreachable!(),
                    }
                    self.emit_store_dst_a(dst);
                    return;
                }
                // Direct `B`/`C` or `(ix + d)` RHS for 8-bit non-saturating ALU ops (0 scratch!)
                if mode != ArithMode::Saturating
                    && matches!(
                        op,
                        IrBinOp::Add
                            | IrBinOp::Sub
                            | IrBinOp::BitAnd
                            | IrBinOp::BitOr
                            | IrBinOp::BitXor
                    )
                {
                    if let Some(&reg) = self.val_in_reg.get(&rhs)
                        && reg.byte_size() == 1
                    {
                        let r = reg.reg8_name();
                        self.emit_load_a_from(lhs);
                        match op {
                            IrBinOp::Add => {
                                emit_inst!(self.asm, Add, b::r8(Reg8::A), b::arg(&r)).unwrap();
                            }
                            IrBinOp::Sub => {
                                emit_inst!(self.asm, Sub, b::arg(&r)).unwrap();
                            }
                            IrBinOp::BitAnd => {
                                emit_inst!(self.asm, And, b::arg(&r)).unwrap();
                            }
                            IrBinOp::BitOr => {
                                emit_inst!(self.asm, Or, b::arg(&r)).unwrap();
                            }
                            IrBinOp::BitXor => {
                                emit_inst!(self.asm, Xor, b::arg(&r)).unwrap();
                            }
                            _ => unreachable!(),
                        }
                        self.emit_store_dst_a(dst);
                        return;
                    }
                    if let Some(&(rdisp, _)) = self.ix_val_loads.get(&rhs) {
                        self.emit_load_a_from(lhs);
                        match op {
                            IrBinOp::Add => {
                                emit_inst!(
                                    self.asm,
                                    Add,
                                    b::r8(Reg8::A),
                                    b::index_arg(crate::lir::IndexReg::IX, b::arg(&rdisp), false,)
                                )
                                .unwrap();
                            }
                            IrBinOp::Sub => {
                                emit_inst!(
                                    self.asm,
                                    Sub,
                                    b::index_arg(crate::lir::IndexReg::IX, b::arg(&rdisp), false,)
                                )
                                .unwrap();
                            }
                            IrBinOp::BitAnd => {
                                emit_inst!(
                                    self.asm,
                                    And,
                                    b::index_arg(crate::lir::IndexReg::IX, b::arg(&rdisp), false,)
                                )
                                .unwrap();
                            }
                            IrBinOp::BitOr => {
                                emit_inst!(
                                    self.asm,
                                    Or,
                                    b::index_arg(crate::lir::IndexReg::IX, b::arg(&rdisp), false,)
                                )
                                .unwrap();
                            }
                            IrBinOp::BitXor => {
                                emit_inst!(
                                    self.asm,
                                    Xor,
                                    b::index_arg(crate::lir::IndexReg::IX, b::arg(&rdisp), false,)
                                )
                                .unwrap();
                            }
                            _ => unreachable!(),
                        }
                        self.emit_store_dst_a(dst);
                        return;
                    }
                }
                // Fixed-point 8-bit Mul / Div require intermediate widening by `frac_bits`
                if frac_bits > 0 && matches!(op, IrBinOp::Mul | IrBinOp::MulFixedTrunc | IrBinOp::Div) {
                    if matches!(op, IrBinOp::Mul | IrBinOp::MulFixedTrunc) {
                        if let (Some(&cl), Some(&cr)) =
                            (self.const_vals.get(&lhs), self.const_vals.get(&rhs))
                        {
                            let raw = if signed {
                                ((cl as i8 as i32) * (cr as i8 as i32)) >> frac_bits
                            } else {
                                (((cl as u8 as u32) * (cr as u8 as u32)) >> frac_bits) as i32
                            };
                            let b = raw as u8;
                            if b == 0 {
                                emit_inst!(self.asm, Xor, b::r8(Reg8::A)).unwrap();
                            } else {
                                emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::arg(&b)).unwrap();
                            }
                            self.emit_store_dst_a(dst);
                            return;
                        }
                        let pow2_side = self
                            .const_vals
                            .get(&rhs)
                            .filter(|&&c| {
                                c == 0
                                    || if signed {
                                        let v = c as i8;
                                        v > 0 && (v as u8).is_power_of_two()
                                    } else {
                                        (c as u8).is_power_of_two()
                                    }
                            })
                            .map(|&c| (lhs, c))
                            .or_else(|| {
                                self.const_vals
                                    .get(&lhs)
                                    .filter(|&&c| {
                                        c == 0
                                            || if signed {
                                                let v = c as i8;
                                                v > 0 && (v as u8).is_power_of_two()
                                            } else {
                                                (c as u8).is_power_of_two()
                                            }
                                    })
                                    .map(|&c| (rhs, c))
                            });
                        if let Some((x_val, c)) = pow2_side {
                            if c == 0 {
                                emit_inst!(self.asm, Xor, b::r8(Reg8::A)).unwrap();
                            } else {
                                let p = (c as u8).trailing_zeros() as u8;
                                self.emit_load_a_from(x_val);
                                if p < frac_bits {
                                    for _ in 0..(frac_bits - p) {
                                        if signed {
                                            emit_inst!(self.asm, Sra, b::r8(Reg8::A)).unwrap();
                                        } else {
                                            emit_inst!(self.asm, Srl, b::r8(Reg8::A)).unwrap();
                                        }
                                    }
                                } else if p > frac_bits {
                                    emit_shift_a_left_const(self.asm, p - frac_bits);
                                }
                            }
                            self.emit_store_dst_a(dst);
                            return;
                        }
                        self.emit_load_a_from(rhs);
                        emit_inst!(self.asm, Ld, b::r8(Reg8::L), b::r8(Reg8::A)).unwrap();
                        if signed {
                            emit_inst!(self.asm, Add, b::r8(Reg8::A), b::r8(Reg8::A)).unwrap();
                            emit_inst!(self.asm, Sbc, b::r8(Reg8::A), b::r8(Reg8::A)).unwrap();
                            emit_inst!(self.asm, Ld, b::r8(Reg8::H), b::r8(Reg8::A)).unwrap();
                        } else {
                            emit_inst!(self.asm, Ld, b::r8(Reg8::H), b::imm(0)).unwrap();
                        }
                        emit_inst!(self.asm, Push, b::r16(Reg16::HL)).unwrap();
                        self.emit_load_a_from(lhs);
                        emit_inst!(self.asm, Ld, b::r8(Reg8::E), b::r8(Reg8::A)).unwrap();
                        if signed {
                            emit_inst!(self.asm, Add, b::r8(Reg8::A), b::r8(Reg8::A)).unwrap();
                            emit_inst!(self.asm, Sbc, b::r8(Reg8::A), b::r8(Reg8::A)).unwrap();
                            emit_inst!(self.asm, Ld, b::r8(Reg8::D), b::r8(Reg8::A)).unwrap();
                        } else {
                            emit_inst!(self.asm, Ld, b::r8(Reg8::D), b::imm(0)).unwrap();
                        }
                        emit_inst!(self.asm, Pop, b::r16(Reg16::BC)).unwrap();
                        if signed {
                            self.runtime_needs.muls16_32 = true;
                            self.runtime_needs.mulu16_32 = true;
                            emit_inst!(self.asm, Call, b::symbol("__aun_muls16_32".to_string()))
                                .unwrap();
                        } else {
                            self.runtime_needs.mulu16_32 = true;
                            emit_inst!(self.asm, Call, b::symbol("__aun_mulu16_32".to_string()))
                                .unwrap();
                        }
                        emit_inst!(self.asm, Ex, b::r16(Reg16::DE), b::r16(Reg16::HL)).unwrap();
                        emit_shift16_hl_const(self.asm, IrBinOp::Shr, signed, frac_bits);
                        emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::L)).unwrap();
                        self.val_in_reg.retain(|_, &mut vr| {
                            !crate::regalloc::RegMask::BC.intersects(vr.mask())
                        });
                        self.emit_store_dst_a(dst);
                        return;
                    } else {
                        // 8-bit Fixed Div: ((lhs << frac_bits) / rhs) via 16-bit signed/unsigned div.
                        self.emit_load_a_from(rhs);
                        emit_inst!(self.asm, Ld, b::r8(Reg8::L), b::r8(Reg8::A)).unwrap();
                        if signed {
                            emit_inst!(self.asm, Add, b::r8(Reg8::A), b::r8(Reg8::A)).unwrap();
                            emit_inst!(self.asm, Sbc, b::r8(Reg8::A), b::r8(Reg8::A)).unwrap();
                            emit_inst!(self.asm, Ld, b::r8(Reg8::H), b::r8(Reg8::A)).unwrap();
                        } else {
                            emit_inst!(self.asm, Ld, b::r8(Reg8::H), b::imm(0)).unwrap();
                        }
                        emit_inst!(self.asm, Push, b::r16(Reg16::HL)).unwrap();
                        self.emit_load_a_from(lhs);
                        emit_inst!(self.asm, Ld, b::r8(Reg8::L), b::r8(Reg8::A)).unwrap();
                        if signed {
                            emit_inst!(self.asm, Add, b::r8(Reg8::A), b::r8(Reg8::A)).unwrap();
                            emit_inst!(self.asm, Sbc, b::r8(Reg8::A), b::r8(Reg8::A)).unwrap();
                            emit_inst!(self.asm, Ld, b::r8(Reg8::H), b::r8(Reg8::A)).unwrap();
                        } else {
                            emit_inst!(self.asm, Ld, b::r8(Reg8::H), b::imm(0)).unwrap();
                        }
                        emit_shift16_hl_const(self.asm, IrBinOp::Shl, false, frac_bits);
                        emit_inst!(self.asm, Pop, b::r16(Reg16::DE)).unwrap();
                        let helper = if signed {
                            self.runtime_needs.sdiv16 = true;
                            "__aun_sdiv16"
                        } else {
                            self.runtime_needs.udiv16 = true;
                            "__aun_udiv16"
                        };
                        emit_inst!(self.asm, Call, b::arg(&helper)).unwrap();
                        emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::L)).unwrap();
                        self.val_in_reg.retain(|_, &mut vr| {
                            !crate::regalloc::RegMask::BC.intersects(vr.mask())
                        });
                        self.emit_store_dst_a(dst);
                        return;
                    }
                }
                // Fast 8-bit constant multiply via inline shift-add (0 B clobber!)
                if op == IrBinOp::Mul
                    && let Some((x_val, c_raw)) = self
                        .const_vals
                        .get(&rhs)
                        .map(|&c| (lhs, c))
                        .or_else(|| self.const_vals.get(&lhs).map(|&c| (rhs, c)))
                {
                    let k = (c_raw & 0xFF) as u8;
                    match k {
                        0 => {
                            emit_inst!(self.asm, Xor, b::r8(Reg8::A)).unwrap();
                        }
                        1 => self.emit_load_a_from(x_val),
                        0xFF => {
                            self.emit_load_a_from(x_val);
                            emit_inst!(self.asm, Neg).unwrap();
                        }
                        0x80 => {
                            self.emit_load_a_from(x_val);
                            emit_inst!(self.asm, Rrca).unwrap();
                            emit_inst!(self.asm, And, b::imm(0x80)).unwrap();
                        }
                        _ if k.is_power_of_two() => {
                            self.emit_load_a_from(x_val);
                            for _ in 0..k.trailing_zeros() {
                                emit_inst!(self.asm, Add, b::r8(Reg8::A), b::r8(Reg8::A)).unwrap();
                            }
                        }
                        _ => {
                            self.emit_load_a_from(x_val);
                            emit_inst!(self.asm, Ld, b::r8(Reg8::D), b::r8(Reg8::A)).unwrap();
                            let top_bit = 7 - k.leading_zeros() as usize;
                            for bit in (0..top_bit).rev() {
                                emit_inst!(self.asm, Add, b::r8(Reg8::A), b::r8(Reg8::A)).unwrap();
                                if (k & (1u8 << bit)) != 0 {
                                    emit_inst!(self.asm, Add, b::r8(Reg8::A), b::r8(Reg8::D))
                                        .unwrap();
                                }
                            }
                        }
                    }
                    self.emit_store_dst_a(dst);
                    return;
                }
                let rhs_reg = if matches!(op, IrBinOp::Mul | IrBinOp::Div | IrBinOp::Rem) {
                    "e"
                } else {
                    "d"
                };
                self.emit_load_a_from(rhs);
                emit_inst!(self.asm, Ld, b::arg(&rhs_reg), b::r8(Reg8::A)).unwrap();
                self.emit_load_a_from(lhs);
                match (op, mode) {
                    (IrBinOp::Add, ArithMode::Saturating) if !signed => {
                        let lbl = self.fresh_label("sat");
                        emit_inst!(self.asm, Add, b::r8(Reg8::A), b::r8(Reg8::D)).unwrap();
                        emit_inst!(self.asm, Jr, b::symbol("nc".to_string()), b::arg(&lbl))
                            .unwrap();
                        emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::imm(0xFF)).unwrap();
                        self.asm
                            .emit_item(crate::lir::LirItem::Label(format!("{}", lbl)))
                            .unwrap();
                    }
                    (IrBinOp::Sub, ArithMode::Saturating) if !signed => {
                        let lbl = self.fresh_label("sat");
                        emit_inst!(self.asm, Sub, b::r8(Reg8::D)).unwrap();
                        emit_inst!(self.asm, Jr, b::symbol("nc".to_string()), b::arg(&lbl))
                            .unwrap();
                        emit_inst!(self.asm, Xor, b::r8(Reg8::A)).unwrap();
                        self.asm
                            .emit_item(crate::lir::LirItem::Label(format!("{}", lbl)))
                            .unwrap();
                    }
                    (IrBinOp::Add, ArithMode::Saturating) => {
                        let lbl = self.fresh_label("sat");
                        emit_inst!(self.asm, Add, b::r8(Reg8::A), b::r8(Reg8::D)).unwrap();
                        emit_inst!(self.asm, Jp, b::symbol("po".to_string()), b::arg(&lbl))
                            .unwrap();
                        emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::imm(0x7F)).unwrap();
                        emit_inst!(self.asm, Jp, b::symbol("m".to_string()), b::arg(&lbl)).unwrap();
                        emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::imm(0x80)).unwrap();
                        self.asm
                            .emit_item(crate::lir::LirItem::Label(format!("{}", lbl)))
                            .unwrap();
                    }
                    (IrBinOp::Sub, ArithMode::Saturating) => {
                        let lbl = self.fresh_label("sat");
                        emit_inst!(self.asm, Sub, b::r8(Reg8::D)).unwrap();
                        emit_inst!(self.asm, Jp, b::symbol("po".to_string()), b::arg(&lbl))
                            .unwrap();
                        emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::imm(0x7F)).unwrap();
                        emit_inst!(self.asm, Jp, b::symbol("m".to_string()), b::arg(&lbl)).unwrap();
                        emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::imm(0x80)).unwrap();
                        self.asm
                            .emit_item(crate::lir::LirItem::Label(format!("{}", lbl)))
                            .unwrap();
                    }
                    (IrBinOp::Add, _) => {
                        emit_inst!(self.asm, Add, b::r8(Reg8::A), b::r8(Reg8::D)).unwrap();
                    }
                    (IrBinOp::Sub, _) => {
                        emit_inst!(self.asm, Sub, b::r8(Reg8::D)).unwrap();
                    }
                    (IrBinOp::BitAnd, _) => {
                        emit_inst!(self.asm, And, b::r8(Reg8::D)).unwrap();
                    }
                    (IrBinOp::BitOr, _) => {
                        emit_inst!(self.asm, Or, b::r8(Reg8::D)).unwrap();
                    }
                    (IrBinOp::BitXor, _) => {
                        emit_inst!(self.asm, Xor, b::r8(Reg8::D)).unwrap();
                    }
                    (IrBinOp::Mul, _) => {
                        self.runtime_needs.mul8 = true;
                        emit_inst!(self.asm, Call, b::symbol("__aun_mul8".to_string())).unwrap();
                        self.val_in_reg.retain(|_, &mut vr| {
                            !crate::regalloc::RegMask::B.intersects(vr.mask())
                        });
                    }
                    (IrBinOp::Div, _) => {
                        let helper = if signed {
                            self.runtime_needs.sdiv8 = true;
                            "__aun_sdiv8"
                        } else {
                            self.runtime_needs.udiv8 = true;
                            "__aun_udiv8"
                        };
                        emit_inst!(self.asm, Call, b::arg(&helper)).unwrap();
                        self.val_in_reg.retain(|_, &mut vr| {
                            !crate::regalloc::RegMask::BC.intersects(vr.mask())
                        });
                    }
                    (IrBinOp::Rem, _) => {
                        let helper = if signed {
                            self.runtime_needs.sdiv8 = true;
                            "__aun_srem8"
                        } else {
                            self.runtime_needs.udiv8 = true;
                            "__aun_urem8"
                        };
                        emit_inst!(self.asm, Call, b::arg(&helper)).unwrap();
                        self.val_in_reg.retain(|_, &mut vr| {
                            !crate::regalloc::RegMask::BC.intersects(vr.mask())
                        });
                    }
                    other => unreachable!("unhandled 1-byte binop {other:?}"),
                }
                self.emit_store_dst_a(dst);
            }
            2 => {
                // Fused 16-bit `x ^ (x << k)` / `x ^ (x >> k)` idioms (e.g. xorshift16)
                if op == IrBinOp::BitXor
                    && let Some(&(src_v, sop, k)) = self.fused_xor_shift.get(&dst)
                {
                    if let Some(&c) = self.const_vals.get(&src_v) {
                        emit_inst!(self.asm, Ld, b::r16(Reg16::HL), b::arg(&(c as u16))).unwrap();
                    } else {
                        self.emit_load_hl_from(src_v);
                    }
                    match (sop, k) {
                        (IrBinOp::Shl, 7) => {
                            emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::H)).unwrap();
                            emit_inst!(self.asm, Rra).unwrap();
                            emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::L)).unwrap();
                            emit_inst!(self.asm, Rra).unwrap();
                            emit_inst!(self.asm, Ld, b::r8(Reg8::D), b::r8(Reg8::A)).unwrap();
                            emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::imm(0)).unwrap();
                            emit_inst!(self.asm, Rra).unwrap();
                            emit_inst!(self.asm, Xor, b::r8(Reg8::L)).unwrap();
                            emit_inst!(self.asm, Ld, b::r8(Reg8::L), b::r8(Reg8::A)).unwrap();
                            emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::H)).unwrap();
                            emit_inst!(self.asm, Xor, b::r8(Reg8::D)).unwrap();
                            emit_inst!(self.asm, Ld, b::r8(Reg8::H), b::r8(Reg8::A)).unwrap();
                        }
                        (IrBinOp::Shl, 8) => {
                            emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::H)).unwrap();
                            emit_inst!(self.asm, Xor, b::r8(Reg8::L)).unwrap();
                            emit_inst!(self.asm, Ld, b::r8(Reg8::H), b::r8(Reg8::A)).unwrap();
                        }
                        (IrBinOp::Shr, 8..=15) => {
                            emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::H)).unwrap();
                            for _ in 0..(k - 8) {
                                emit_inst!(self.asm, Srl, b::r8(Reg8::A)).unwrap();
                            }
                            emit_inst!(self.asm, Xor, b::r8(Reg8::L)).unwrap();
                            emit_inst!(self.asm, Ld, b::r8(Reg8::L), b::r8(Reg8::A)).unwrap();
                        }
                        _ => unreachable!(),
                    }
                    self.emit_store_dst_hl(dst);
                    return;
                }
                // DE-accumulated `u16` bit-pack `BitOr` chains
                if let Some(action) = self.bitpack_actions.get(&dst).cloned() {
                    self.emit_bitpack_action(dst, action);
                    return;
                }
                // Fused 16-bit `acc | ((u8 as u16) << k)` / `acc | (u8 as u16)` bit-pack chains
                if op == IrBinOp::BitOr
                    && let Some(&(acc_v, term)) = self.fused_bitor_u8_term.get(&dst)
                {
                    let x_bits = self.possible_bits(term.x_v) & 0x00FF & (term.mask8 as u16);
                    let term_bits = if term.k >= 16 {
                        0
                    } else {
                        x_bits.wrapping_shl(term.k as u32)
                    };
                    if term_bits == 0 {
                        self.emit_load_hl_from(acc_v);
                    } else if (term_bits & 0xFF00) == 0 {
                        self.emit_load_hl_from(acc_v);
                        let eff = self.emit_load_masked_u8_term_into_a(term);
                        emit_shift_a_left_const_for_bits(self.asm, term.k, eff);
                        emit_inst!(self.asm, Or, b::r8(Reg8::L)).unwrap();
                        emit_inst!(self.asm, Ld, b::r8(Reg8::L), b::r8(Reg8::A)).unwrap();
                    } else if (term_bits & 0x00FF) == 0 {
                        self.emit_load_hl_from(acc_v);
                        let eff = self.emit_load_masked_u8_term_into_a(term);
                        emit_shift_a_left_const_for_bits(self.asm, term.k - 8, eff);
                        emit_inst!(self.asm, Or, b::r8(Reg8::H)).unwrap();
                        emit_inst!(self.asm, Ld, b::r8(Reg8::H), b::r8(Reg8::A)).unwrap();
                    } else {
                        self.emit_load_hl_from(acc_v);
                        emit_inst!(self.asm, Ex, b::r16(Reg16::DE), b::r16(Reg16::HL)).unwrap();
                        let _eff = self.emit_load_masked_u8_term_into_a(term);
                        emit_u8_shl16_from_a(self.asm, term.k, true);
                    }
                    self.emit_store_dst_hl(dst);
                    return;
                }
                // Fixed-point 16-bit Mul / Div: widen intermediate by `frac_bits`
                if frac_bits > 0 && matches!(op, IrBinOp::Mul | IrBinOp::MulFixedTrunc | IrBinOp::Div) {
                    if matches!(op, IrBinOp::Mul | IrBinOp::MulFixedTrunc) {
                        if let (Some(&cl), Some(&cr)) =
                            (self.const_vals.get(&lhs), self.const_vals.get(&rhs))
                        {
                            let raw = if signed {
                                let p = (cl as i16 as i64) * (cr as i16 as i64);
                                if op == IrBinOp::MulFixedTrunc && p < 0 {
                                    -((-p) >> frac_bits)
                                } else {
                                    p >> frac_bits
                                }
                            } else {
                                (((cl as u16 as u64) * (cr as u16 as u64)) >> frac_bits) as i64
                            };
                            emit_inst!(self.asm, Ld, b::r16(Reg16::HL), b::arg(&(raw as u16)))
                                .unwrap();
                            self.emit_store_dst_hl(dst);
                            return;
                        }
                        if op == IrBinOp::Mul || !signed {
                        let pow2_side = self
                            .const_vals
                            .get(&rhs)
                            .filter(|&&c| {
                                c == 0
                                    || if signed {
                                        let v = c as i16;
                                        v > 0 && (v as u16).is_power_of_two()
                                    } else {
                                        (c as u16).is_power_of_two()
                                    }
                            })
                            .map(|&c| (lhs, c))
                            .or_else(|| {
                                self.const_vals
                                    .get(&lhs)
                                    .filter(|&&c| {
                                        c == 0
                                            || if signed {
                                                let v = c as i16;
                                                v > 0 && (v as u16).is_power_of_two()
                                            } else {
                                                (c as u16).is_power_of_two()
                                            }
                                    })
                                    .map(|&c| (rhs, c))
                            });
                        if let Some((x_val, c)) = pow2_side {
                            if c == 0 {
                                emit_inst!(self.asm, Ld, b::r16(Reg16::HL), b::imm(0)).unwrap();
                            } else {
                                let p = (c as u16).trailing_zeros() as u8;
                                self.emit_load_hl_from(x_val);
                                if p < frac_bits {
                                    emit_shift16_hl_const(
                                        self.asm,
                                        IrBinOp::Shr,
                                        signed,
                                        frac_bits - p,
                                    );
                                } else if p > frac_bits {
                                    emit_shift16_hl_const(
                                        self.asm,
                                        IrBinOp::Shl,
                                        signed,
                                        p - frac_bits,
                                    );
                                }
                            }
                            self.emit_store_dst_hl(dst);
                            return;
                        }
                        // Fast inline 24-bit shift/add for negative powers of two and two-term
                        // power-of-two fixed-point constants (e.g. -0.5, -1.0, 0.75, 0.875, 1.5).
                        // Preserves exact floor rounding (`>> frac_bits`) across all 65536 inputs.
                        let const_side = self
                            .const_vals
                            .get(&rhs)
                            .map(|&c| (lhs, c))
                            .or_else(|| self.const_vals.get(&lhs).map(|&c| (rhs, c)));
                        if let Some((x_val, c)) = const_side {
                            let (neg, mag) = if signed {
                                let v = c as i16;
                                (v < 0, v.unsigned_abs())
                            } else {
                                (false, c as u16)
                            };
                            if mag > 0 {
                                let tz = mag.trailing_zeros() as u8;
                                let odd = mag >> tz;
                                let shift_r = (frac_bits as i16) - (tz as i16);
                                let shift_ok = (-3..=3).contains(&shift_r) || shift_r == 8;
                                if odd == 1 && neg && shift_ok {
                                    // Negative power of two: `-(x << sh)` or `(-sext24(x)) >> shift_r`.
                                    self.emit_load_hl_from(x_val);
                                    if shift_r <= 0 {
                                        let sh = (-shift_r) as u8;
                                        if sh > 0 {
                                            emit_shift16_hl_const(self.asm, IrBinOp::Shl, true, sh);
                                        }
                                        emit_inst!(self.asm, Xor, b::r8(Reg8::A)).unwrap();
                                        emit_inst!(self.asm, Sub, b::r8(Reg8::L)).unwrap();
                                        emit_inst!(self.asm, Ld, b::r8(Reg8::L), b::r8(Reg8::A))
                                            .unwrap();
                                        emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::imm(0))
                                            .unwrap();
                                        emit_inst!(self.asm, Sbc, b::r8(Reg8::A), b::r8(Reg8::H))
                                            .unwrap();
                                        emit_inst!(self.asm, Ld, b::r8(Reg8::H), b::r8(Reg8::A))
                                            .unwrap();
                                    } else {
                                        emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::H))
                                            .unwrap();
                                        emit_inst!(self.asm, Rla).unwrap();
                                        emit_inst!(self.asm, Sbc, b::r8(Reg8::A), b::r8(Reg8::A))
                                            .unwrap();
                                        emit_inst!(self.asm, Ld, b::r8(Reg8::D), b::r8(Reg8::A))
                                            .unwrap();
                                        emit_inst!(self.asm, Xor, b::r8(Reg8::A)).unwrap();
                                        emit_inst!(self.asm, Sub, b::r8(Reg8::L)).unwrap();
                                        emit_inst!(self.asm, Ld, b::r8(Reg8::L), b::r8(Reg8::A))
                                            .unwrap();
                                        emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::imm(0))
                                            .unwrap();
                                        emit_inst!(self.asm, Sbc, b::r8(Reg8::A), b::r8(Reg8::H))
                                            .unwrap();
                                        emit_inst!(self.asm, Ld, b::r8(Reg8::H), b::r8(Reg8::A))
                                            .unwrap();
                                        emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::imm(0))
                                            .unwrap();
                                        emit_inst!(self.asm, Sbc, b::r8(Reg8::A), b::r8(Reg8::D))
                                            .unwrap();
                                        if shift_r == 8 {
                                            emit_inst!(
                                                self.asm,
                                                Ld,
                                                b::r8(Reg8::L),
                                                b::r8(Reg8::H)
                                            )
                                            .unwrap();
                                            emit_inst!(
                                                self.asm,
                                                Ld,
                                                b::r8(Reg8::H),
                                                b::r8(Reg8::A)
                                            )
                                            .unwrap();
                                        } else {
                                            for _ in 0..shift_r {
                                                (|| -> std::fmt::Result {
                                                    emit_inst!(self.asm, Sra, b::r8(Reg8::A))?;
                                                    Ok(())
                                                })(
                                                )
                                                .unwrap();
                                                (|| -> std::fmt::Result {
                                                    emit_inst!(self.asm, Rr, b::r8(Reg8::H))?;
                                                    Ok(())
                                                })(
                                                )
                                                .unwrap();
                                                (|| -> std::fmt::Result {
                                                    emit_inst!(self.asm, Rr, b::r8(Reg8::L))?;
                                                    Ok(())
                                                })(
                                                )
                                                .unwrap();
                                            }
                                        }
                                    }
                                    self.emit_store_dst_hl(dst);
                                    return;
                                }
                                let two_term = if odd > 1 && (odd - 1).is_power_of_two() {
                                    let k = (odd - 1).trailing_zeros() as u8;
                                    (1..=3).contains(&k).then_some((k, false))
                                } else if odd > 1 && (odd + 1).is_power_of_two() {
                                    let k = (odd + 1).trailing_zeros() as u8;
                                    (1..=3).contains(&k).then_some((k, true))
                                } else {
                                    None
                                };
                                if let Some((k, is_sub)) = two_term
                                    && shift_ok
                                {
                                    self.emit_load_hl_from(x_val);
                                    emit_inst!(self.asm, Ld, b::r8(Reg8::D), b::r8(Reg8::H))
                                        .unwrap();
                                    emit_inst!(self.asm, Ld, b::r8(Reg8::E), b::r8(Reg8::L))
                                        .unwrap();
                                    if shift_r <= 0 {
                                        // Pure left-shift / integer scaling: low 16 bits do not
                                        // depend on bits 16..23.
                                        for _ in 0..k {
                                            emit_inst!(
                                                self.asm,
                                                Add,
                                                b::r16(Reg16::HL),
                                                b::r16(Reg16::HL)
                                            )
                                            .unwrap();
                                        }
                                        if is_sub {
                                            emit_inst!(self.asm, Or, b::r8(Reg8::A)).unwrap();
                                            emit_inst!(
                                                self.asm,
                                                Sbc,
                                                b::r16(Reg16::HL),
                                                b::r16(Reg16::DE)
                                            )
                                            .unwrap();
                                        } else {
                                            emit_inst!(
                                                self.asm,
                                                Add,
                                                b::r16(Reg16::HL),
                                                b::r16(Reg16::DE)
                                            )
                                            .unwrap();
                                        }
                                        if neg {
                                            emit_inst!(self.asm, Xor, b::r8(Reg8::A)).unwrap();
                                            emit_inst!(self.asm, Sub, b::r8(Reg8::L)).unwrap();
                                            emit_inst!(
                                                self.asm,
                                                Ld,
                                                b::r8(Reg8::L),
                                                b::r8(Reg8::A)
                                            )
                                            .unwrap();
                                            emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::imm(0))
                                                .unwrap();
                                            emit_inst!(
                                                self.asm,
                                                Sbc,
                                                b::r8(Reg8::A),
                                                b::r8(Reg8::H)
                                            )
                                            .unwrap();
                                            emit_inst!(
                                                self.asm,
                                                Ld,
                                                b::r8(Reg8::H),
                                                b::r8(Reg8::A)
                                            )
                                            .unwrap();
                                        }
                                        if shift_r < 0 {
                                            emit_shift16_hl_const(
                                                self.asm,
                                                IrBinOp::Shl,
                                                signed,
                                                (-shift_r) as u8,
                                            );
                                        }
                                    } else {
                                        if signed {
                                            emit_inst!(
                                                self.asm,
                                                Ld,
                                                b::r8(Reg8::A),
                                                b::r8(Reg8::H)
                                            )
                                            .unwrap();
                                            emit_inst!(self.asm, Rla).unwrap();
                                            emit_inst!(
                                                self.asm,
                                                Sbc,
                                                b::r8(Reg8::A),
                                                b::r8(Reg8::A)
                                            )
                                            .unwrap();
                                            emit_inst!(
                                                self.asm,
                                                Ld,
                                                b::r8(Reg8::C),
                                                b::r8(Reg8::A)
                                            )
                                            .unwrap();
                                        } else {
                                            emit_inst!(self.asm, Xor, b::r8(Reg8::A)).unwrap();
                                            emit_inst!(
                                                self.asm,
                                                Ld,
                                                b::r8(Reg8::C),
                                                b::r8(Reg8::A)
                                            )
                                            .unwrap();
                                        }
                                        for _ in 0..k {
                                            emit_inst!(
                                                self.asm,
                                                Add,
                                                b::r16(Reg16::HL),
                                                b::r16(Reg16::HL)
                                            )
                                            .unwrap();
                                            emit_inst!(self.asm, Rla).unwrap();
                                        }
                                        if is_sub {
                                            emit_inst!(self.asm, Or, b::r8(Reg8::A)).unwrap();
                                            emit_inst!(
                                                self.asm,
                                                Sbc,
                                                b::r16(Reg16::HL),
                                                b::r16(Reg16::DE)
                                            )
                                            .unwrap();
                                            emit_inst!(
                                                self.asm,
                                                Sbc,
                                                b::r8(Reg8::A),
                                                b::r8(Reg8::C)
                                            )
                                            .unwrap();
                                        } else {
                                            emit_inst!(
                                                self.asm,
                                                Add,
                                                b::r16(Reg16::HL),
                                                b::r16(Reg16::DE)
                                            )
                                            .unwrap();
                                            emit_inst!(
                                                self.asm,
                                                Adc,
                                                b::r8(Reg8::A),
                                                b::r8(Reg8::C)
                                            )
                                            .unwrap();
                                        }
                                        if neg {
                                            emit_inst!(
                                                self.asm,
                                                Ld,
                                                b::r8(Reg8::C),
                                                b::r8(Reg8::A)
                                            )
                                            .unwrap();
                                            emit_inst!(self.asm, Xor, b::r8(Reg8::A)).unwrap();
                                            emit_inst!(self.asm, Sub, b::r8(Reg8::L)).unwrap();
                                            emit_inst!(
                                                self.asm,
                                                Ld,
                                                b::r8(Reg8::L),
                                                b::r8(Reg8::A)
                                            )
                                            .unwrap();
                                            emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::imm(0))
                                                .unwrap();
                                            emit_inst!(
                                                self.asm,
                                                Sbc,
                                                b::r8(Reg8::A),
                                                b::r8(Reg8::H)
                                            )
                                            .unwrap();
                                            emit_inst!(
                                                self.asm,
                                                Ld,
                                                b::r8(Reg8::H),
                                                b::r8(Reg8::A)
                                            )
                                            .unwrap();
                                            emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::imm(0))
                                                .unwrap();
                                            emit_inst!(
                                                self.asm,
                                                Sbc,
                                                b::r8(Reg8::A),
                                                b::r8(Reg8::C)
                                            )
                                            .unwrap();
                                        }
                                        if shift_r == 8 {
                                            emit_inst!(
                                                self.asm,
                                                Ld,
                                                b::r8(Reg8::L),
                                                b::r8(Reg8::H)
                                            )
                                            .unwrap();
                                            emit_inst!(
                                                self.asm,
                                                Ld,
                                                b::r8(Reg8::H),
                                                b::r8(Reg8::A)
                                            )
                                            .unwrap();
                                        } else {
                                            let sr = if signed {
                                                b::build(b::Opcode::Sra, vec![b::r8(Reg8::A)])
                                            } else {
                                                b::build(b::Opcode::Srl, vec![b::r8(Reg8::A)])
                                            };
                                            for _ in 0..shift_r {
                                                (|| -> std::fmt::Result {
                                                    self.asm.emit_instruction((sr).clone())?;
                                                    Ok(())
                                                })(
                                                )
                                                .unwrap();
                                                (|| -> std::fmt::Result {
                                                    emit_inst!(self.asm, Rr, b::r8(Reg8::H))?;
                                                    Ok(())
                                                })(
                                                )
                                                .unwrap();
                                                (|| -> std::fmt::Result {
                                                    emit_inst!(self.asm, Rr, b::r8(Reg8::L))?;
                                                    Ok(())
                                                })(
                                                )
                                                .unwrap();
                                            }
                                        }
                                    }
                                    self.emit_store_dst_hl(dst);
                                    return;
                                }
                            }
                        }
                        }
                        if frac_bits <= 8 {
                            // Dedicated 24-bit fixed-point multiply: `HL` = lhs, `DE` = rhs
                            // (commutative), returns `HL` = bits 8..23 (exact Q8.8 result),
                            // `E` = bits 0..7.
                            if self.hl_val == Some(lhs) {
                                self.emit_load_de_from(rhs);
                            } else if self.hl_val == Some(rhs) {
                                self.emit_load_de_from(lhs);
                            } else {
                                self.emit_load_hl_from(lhs);
                                self.emit_load_de_from(rhs);
                            }
                            self.runtime_needs.mulfix16 = true;
                            if op == IrBinOp::MulFixedTrunc && signed && frac_bits == 8 {
                                self.runtime_needs.mulfix16_trunc = true;
                                emit_inst!(
                                    self.asm,
                                    Call,
                                    b::symbol("__aun_mulfix_s16_trunc".to_string())
                                )
                                .unwrap();
                            } else {
                                let suffix = if signed { "s16" } else { "u16" };
                                emit_inst!(
                                    self.asm,
                                    Call,
                                    b::symbol(format!("__aun_mulfix_{}", suffix))
                                )
                                .unwrap();
                                if frac_bits < 8 {
                                    for _ in 0..(8 - frac_bits) {
                                        emit_inst!(self.asm, Sla, b::r8(Reg8::E)).unwrap();
                                        emit_inst!(self.asm, Rl, b::r8(Reg8::L)).unwrap();
                                        emit_inst!(self.asm, Rl, b::r8(Reg8::H)).unwrap();
                                    }
                                    if op == IrBinOp::MulFixedTrunc && signed {
                                        let done_lbl = self.fresh_label("mulfix_trunc_done");
                                        emit_inst!(self.asm, Bit, b::imm(7), b::r8(Reg8::H))
                                            .unwrap();
                                        emit_inst!(
                                            self.asm,
                                            Jr,
                                            b::symbol("z".to_string()),
                                            b::arg(&done_lbl)
                                        )
                                        .unwrap();
                                        emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::E))
                                            .unwrap();
                                        emit_inst!(self.asm, Or, b::r8(Reg8::A)).unwrap();
                                        emit_inst!(
                                            self.asm,
                                            Jr,
                                            b::symbol("z".to_string()),
                                            b::arg(&done_lbl)
                                        )
                                        .unwrap();
                                        emit_inst!(self.asm, Inc, b::r16(Reg16::HL)).unwrap();
                                        self.asm
                                            .emit_item(crate::lir::LirItem::Label(done_lbl))
                                            .unwrap();
                                    }
                                }
                            }
                        } else {
                            self.emit_load_hl_from(rhs);
                            emit_inst!(self.asm, Push, b::r16(Reg16::HL)).unwrap();
                            self.emit_load_de_from(lhs);
                            emit_inst!(self.asm, Pop, b::r16(Reg16::BC)).unwrap();
                            if signed {
                                self.runtime_needs.muls16_32 = true;
                                self.runtime_needs.mulu16_32 = true;
                                emit_inst!(
                                    self.asm,
                                    Call,
                                    b::symbol("__aun_muls16_32".to_string())
                                )
                                .unwrap();
                            } else {
                                self.runtime_needs.mulu16_32 = true;
                                emit_inst!(
                                    self.asm,
                                    Call,
                                    b::symbol("__aun_mulu16_32".to_string())
                                )
                                .unwrap();
                            }
                            if frac_bits < 16 {
                                for _ in 0..(frac_bits - 8) {
                                    if signed {
                                        emit_inst!(self.asm, Sra, b::r8(Reg8::H)).unwrap();
                                    } else {
                                        emit_inst!(self.asm, Srl, b::r8(Reg8::H)).unwrap();
                                    }
                                    emit_inst!(self.asm, Rr, b::r8(Reg8::L)).unwrap();
                                    emit_inst!(self.asm, Rr, b::r8(Reg8::D)).unwrap();
                                }
                                emit_inst!(self.asm, Ld, b::r8(Reg8::H), b::r8(Reg8::L)).unwrap();
                                emit_inst!(self.asm, Ld, b::r8(Reg8::L), b::r8(Reg8::D)).unwrap();
                            }
                        }
                        self.val_in_reg.retain(|_, &mut vr| {
                            !crate::regalloc::RegMask::BC.intersects(vr.mask())
                        });
                        self.emit_store_dst_hl(dst);
                        return;
                    } else {
                        // 16-bit Fixed Div: ((lhs << frac_bits) / rhs) via 32-bit signed/unsigned div.
                        self.emit_load_de_from(rhs);
                        if signed {
                            emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::D)).unwrap();
                            emit_inst!(self.asm, Add, b::r8(Reg8::A), b::r8(Reg8::A)).unwrap();
                            emit_inst!(self.asm, Sbc, b::r8(Reg8::A), b::r8(Reg8::A)).unwrap();
                            emit_inst!(self.asm, Ld, b::r8(Reg8::H), b::r8(Reg8::A)).unwrap();
                            emit_inst!(self.asm, Ld, b::r8(Reg8::L), b::r8(Reg8::A)).unwrap();
                        } else {
                            emit_inst!(self.asm, Ld, b::r16(Reg16::HL), b::imm(0)).unwrap();
                        }
                        emit_inst!(self.asm, Push, b::r16(Reg16::HL)).unwrap();
                        emit_inst!(self.asm, Push, b::r16(Reg16::DE)).unwrap();
                        self.emit_load_de_from(lhs);
                        if signed {
                            emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::D)).unwrap();
                            emit_inst!(self.asm, Add, b::r8(Reg8::A), b::r8(Reg8::A)).unwrap();
                            emit_inst!(self.asm, Sbc, b::r8(Reg8::A), b::r8(Reg8::A)).unwrap();
                            emit_inst!(self.asm, Ld, b::r8(Reg8::H), b::r8(Reg8::A)).unwrap();
                            emit_inst!(self.asm, Ld, b::r8(Reg8::L), b::r8(Reg8::A)).unwrap();
                        } else {
                            emit_inst!(self.asm, Ld, b::r16(Reg16::HL), b::imm(0)).unwrap();
                        }
                        if frac_bits == 8 {
                            emit_inst!(self.asm, Ld, b::r8(Reg8::H), b::r8(Reg8::L)).unwrap();
                            emit_inst!(self.asm, Ld, b::r8(Reg8::L), b::r8(Reg8::D)).unwrap();
                            emit_inst!(self.asm, Ld, b::r8(Reg8::D), b::r8(Reg8::E)).unwrap();
                            emit_inst!(self.asm, Ld, b::r8(Reg8::E), b::imm(0)).unwrap();
                        } else if frac_bits < 8 {
                            let lp = self.fresh_label("fdiv_sh");
                            emit_inst!(self.asm, Ld, b::r8(Reg8::B), b::arg(&frac_bits)).unwrap();
                            self.asm
                                .emit_item(crate::lir::LirItem::Label(format!("{}", lp)))
                                .unwrap();
                            emit_inst!(self.asm, Sla, b::r8(Reg8::E)).unwrap();
                            emit_inst!(self.asm, Rl, b::r8(Reg8::D)).unwrap();
                            emit_inst!(self.asm, Rl, b::r8(Reg8::L)).unwrap();
                            emit_inst!(self.asm, Rl, b::r8(Reg8::H)).unwrap();
                            emit_inst!(self.asm, Djnz, b::arg(&lp)).unwrap();
                        } else {
                            emit_inst!(self.asm, Ld, b::r8(Reg8::H), b::r8(Reg8::L)).unwrap();
                            emit_inst!(self.asm, Ld, b::r8(Reg8::L), b::r8(Reg8::D)).unwrap();
                            emit_inst!(self.asm, Ld, b::r8(Reg8::D), b::r8(Reg8::E)).unwrap();
                            emit_inst!(self.asm, Ld, b::r8(Reg8::E), b::imm(0)).unwrap();
                            let rem_sh = frac_bits - 8;
                            if rem_sh > 0 {
                                let lp = self.fresh_label("fdiv_sh");
                                emit_inst!(self.asm, Ld, b::r8(Reg8::B), b::arg(&rem_sh)).unwrap();
                                self.asm
                                    .emit_item(crate::lir::LirItem::Label(format!("{}", lp)))
                                    .unwrap();
                                emit_inst!(self.asm, Sla, b::r8(Reg8::D)).unwrap();
                                emit_inst!(self.asm, Rl, b::r8(Reg8::L)).unwrap();
                                emit_inst!(self.asm, Rl, b::r8(Reg8::H)).unwrap();
                                emit_inst!(self.asm, Djnz, b::arg(&lp)).unwrap();
                            }
                        }
                        let helper = if signed {
                            self.runtime_needs.sdiv32 = true;
                            self.runtime_needs.udiv32 = true;
                            "__aun_sdiv32"
                        } else {
                            self.runtime_needs.udiv32 = true;
                            "__aun_udiv32"
                        };
                        emit_inst!(self.asm, Call, b::arg(&helper)).unwrap();
                        emit_inst!(self.asm, Pop, b::r16(Reg16::BC)).unwrap();
                        emit_inst!(self.asm, Pop, b::r16(Reg16::BC)).unwrap();
                        emit_inst!(self.asm, Ex, b::r16(Reg16::DE), b::r16(Reg16::HL)).unwrap();
                        self.val_in_reg.retain(|_, &mut vr| {
                            !crate::regalloc::RegMask::BC.intersects(vr.mask())
                        });
                        self.emit_store_dst_hl(dst);
                        return;
                    }
                }
                // 16-bit multiplication: constant shift-and-add or general 16x16 loop
                if op == IrBinOp::Mul {
                    if let Some(&c) = self.const_vals.get(&rhs) {
                        if let Some(&cl) = self.const_vals.get(&lhs) {
                            emit_inst!(
                                self.asm,
                                Ld,
                                b::r16(Reg16::HL),
                                b::arg(&((cl as u16).wrapping_mul(c as u16)))
                            )
                            .unwrap();
                        } else {
                            self.emit_load_hl_from(lhs);
                            emit_mul_hl_const(c as u16, self.asm);
                        }
                    } else if let Some(&c) = self.const_vals.get(&lhs) {
                        self.emit_load_hl_from(rhs);
                        emit_mul_hl_const(c as u16, self.asm);
                    } else {
                        let lp = self.fresh_label("mul16_lp");
                        let sk = self.fresh_label("mul16_sk");
                        self.emit_load_de_from(lhs);
                        self.emit_load_hl_from(rhs);
                        emit_inst!(self.asm, Ld, b::r8(Reg8::B), b::r8(Reg8::H)).unwrap();
                        emit_inst!(self.asm, Ld, b::r8(Reg8::C), b::r8(Reg8::L)).unwrap();
                        emit_inst!(self.asm, Ld, b::r16(Reg16::HL), b::imm(0)).unwrap();
                        emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::imm(16)).unwrap();
                        self.asm
                            .emit_item(crate::lir::LirItem::Label(format!("{}", lp)))
                            .unwrap();
                        emit_inst!(self.asm, Add, b::r16(Reg16::HL), b::r16(Reg16::HL)).unwrap();
                        emit_inst!(self.asm, Sla, b::r8(Reg8::C)).unwrap();
                        emit_inst!(self.asm, Rl, b::r8(Reg8::B)).unwrap();
                        emit_inst!(self.asm, Jr, b::symbol("nc".to_string()), b::arg(&sk)).unwrap();
                        emit_inst!(self.asm, Add, b::r16(Reg16::HL), b::r16(Reg16::DE)).unwrap();
                        self.asm
                            .emit_item(crate::lir::LirItem::Label(format!("{}", sk)))
                            .unwrap();
                        emit_inst!(self.asm, Dec, b::r8(Reg8::A)).unwrap();
                        emit_inst!(self.asm, Jr, b::symbol("nz".to_string()), b::arg(&lp)).unwrap();
                    }
                    self.emit_store_dst_hl(dst);
                    return;
                }
                // Compact 16-bit negation: `0 - x` (6 bytes, no DE clobber)
                if op == IrBinOp::Sub
                    && mode != ArithMode::Saturating
                    && self.const_vals.get(&lhs) == Some(&0)
                {
                    if let Some(&c) = self.const_vals.get(&rhs) {
                        emit_inst!(
                            self.asm,
                            Ld,
                            b::r16(Reg16::HL),
                            b::arg(&((0u16).wrapping_sub(c as u16)))
                        )
                        .unwrap();
                    } else {
                        self.emit_load_hl_from(rhs);
                        emit_inst!(self.asm, Xor, b::r8(Reg8::A)).unwrap();
                        emit_inst!(self.asm, Sub, b::r8(Reg8::L)).unwrap();
                        emit_inst!(self.asm, Ld, b::r8(Reg8::L), b::r8(Reg8::A)).unwrap();
                        emit_inst!(self.asm, Sbc, b::r8(Reg8::A), b::r8(Reg8::A)).unwrap();
                        emit_inst!(self.asm, Sub, b::r8(Reg8::H)).unwrap();
                        emit_inst!(self.asm, Ld, b::r8(Reg8::H), b::r8(Reg8::A)).unwrap();
                    }
                    self.emit_store_dst_hl(dst);
                    return;
                }
                if matches!(op, IrBinOp::Shl | IrBinOp::BitAnd)
                    && let Some(&term) = self.fused_u8_shl16.get(&dst)
                {
                    self.emit_u8_pack_term_into_hl(term);
                    self.emit_store_dst_hl(dst);
                    return;
                }
                if matches!(op, IrBinOp::Shl | IrBinOp::Shr) {
                    let is_shl = op == IrBinOp::Shl;
                    if let Some(&k_raw) = self.const_vals.get(&rhs) {
                        let orig_k = k_raw.clamp(0, 16) as u8;
                        let can_cse = !self.const_addr_loads.contains_key(&lhs)
                            && !self.const_vals.contains_key(&lhs)
                            && !self.ix_val_loads.contains_key(&lhs);
                        let la_opt = if can_cse {
                            self.val_aliases
                                .get(&lhs)
                                .copied()
                                .or_else(|| self.try_val_addr(lhs))
                        } else {
                            None
                        };
                        let (used_cse, src_addr, k) = if let Some(la) = la_opt
                            && let Some(&(prev_k, prev_da)) =
                                self.shift_cse.get(&(la, is_shl, signed))
                            && prev_k < orig_k
                            && orig_k <= 7
                        {
                            (true, prev_da, orig_k - prev_k)
                        } else {
                            (false, 0, orig_k)
                        };
                        if used_cse {
                            let src_mem = self.fmt_ram_mem(src_addr);
                            emit_inst!(self.asm, Ld, b::r16(Reg16::HL), b::arg(&src_mem)).unwrap();
                        } else {
                            self.emit_load_hl_from(lhs);
                        }
                        emit_shift16_hl_const(self.asm, op, signed, k);
                        self.emit_store_dst_hl(dst);
                        if let Some(la) = la_opt
                            && orig_k > 0
                            && orig_k < 8
                            && !self.fa.direct_reg_dsts.contains_key(&dst)
                            && let Some(da) = self.try_val_addr(dst)
                        {
                            self.shift_cse.insert((la, is_shl, signed), (orig_k, da));
                        }
                        return;
                    }
                    self.emit_load_hl_from(lhs);
                    let loop_lbl = self.fresh_label("sh16_lp");
                    let done_lbl = self.fresh_label("sh16_dn");
                    self.emit_load_a_from(rhs);
                    emit_inst!(self.asm, Or, b::r8(Reg8::A)).unwrap();
                    emit_inst!(self.asm, Jr, b::symbol("z".to_string()), b::arg(&done_lbl))
                        .unwrap();
                    emit_inst!(self.asm, Ld, b::r8(Reg8::B), b::r8(Reg8::A)).unwrap();
                    self.asm
                        .emit_item(crate::lir::LirItem::Label(format!("{}", loop_lbl)))
                        .unwrap();
                    match op {
                        IrBinOp::Shl => {
                            emit_inst!(self.asm, Add, b::r16(Reg16::HL), b::r16(Reg16::HL))
                                .unwrap();
                        }
                        IrBinOp::Shr if signed => {
                            emit_inst!(self.asm, Sra, b::r8(Reg8::H)).unwrap();
                            emit_inst!(self.asm, Rr, b::r8(Reg8::L)).unwrap();
                        }
                        IrBinOp::Shr => {
                            emit_inst!(self.asm, Srl, b::r8(Reg8::H)).unwrap();
                            emit_inst!(self.asm, Rr, b::r8(Reg8::L)).unwrap();
                        }
                        _ => unreachable!(),
                    }
                    emit_inst!(self.asm, Djnz, b::arg(&loop_lbl)).unwrap();
                    self.asm
                        .emit_item(crate::lir::LirItem::Label(format!("{}", done_lbl)))
                        .unwrap();
                    self.emit_store_dst_hl(dst);
                    return;
                }
                // Fold `(iy + d) + const` into `iy_addrs` with updated displacement.
                if op == IrBinOp::Add
                    && mode != ArithMode::Saturating
                    && let Some((base_v, c_raw)) = self
                        .const_vals
                        .get(&rhs)
                        .map(|&c| (lhs, c))
                        .or_else(|| self.const_vals.get(&lhs).map(|&c| (rhs, c)))
                    && let Some(&disp) = self.iy_addrs.get(&base_v)
                    && let Some(new_disp) = (disp as i32)
                        .checked_add(c_raw as i32)
                        .filter(|&d| (0..=125).contains(&d))
                {
                    self.iy_addrs.insert(dst, new_disp as i8);
                    return;
                }
                // Compact 16-bit add/sub by small constant 0..=3 using `inc hl` / `dec hl`
                if matches!(op, IrBinOp::Add | IrBinOp::Sub)
                    && mode != ArithMode::Saturating
                    && let Some(&c_raw) = self.const_vals.get(&rhs)
                    && (0..=3).contains(&c_raw)
                {
                    if let Some(&cl) = self.const_vals.get(&lhs) {
                        let res = if op == IrBinOp::Add {
                            (cl as u16).wrapping_add(c_raw as u16)
                        } else {
                            (cl as u16).wrapping_sub(c_raw as u16)
                        };
                        emit_inst!(self.asm, Ld, b::r16(Reg16::HL), b::arg(&res)).unwrap();
                    } else {
                        self.emit_load_hl_from(lhs);
                        let inst = if op == IrBinOp::Add {
                            b::build(b::Opcode::Inc, vec![b::r16(Reg16::HL)])
                        } else {
                            b::build(b::Opcode::Dec, vec![b::r16(Reg16::HL)])
                        };
                        for _ in 0..c_raw {
                            self.asm.emit_instruction((inst).clone()).unwrap();
                        }
                    }
                    self.emit_store_dst_hl(dst);
                    return;
                }
                // Compact 16-bit bitwise ops with constant mask (avoids `ld de, imm` + redundant high/low byte ops)
                if matches!(op, IrBinOp::BitAnd | IrBinOp::BitOr | IrBinOp::BitXor)
                    && let Some((var_v, c_raw)) = self
                        .const_vals
                        .get(&rhs)
                        .map(|&c| (lhs, c))
                        .or_else(|| self.const_vals.get(&lhs).map(|&c| (rhs, c)))
                {
                    let w = c_raw as u16;
                    let lo = (w & 0xFF) as u8;
                    let hi = (w >> 8) as u8;
                    if let Some(&cl) = self.const_vals.get(&var_v) {
                        let lw = cl as u16;
                        let res = match op {
                            IrBinOp::BitAnd => lw & w,
                            IrBinOp::BitOr => lw | w,
                            IrBinOp::BitXor => lw ^ w,
                            _ => unreachable!(),
                        };
                        emit_inst!(self.asm, Ld, b::r16(Reg16::HL), b::arg(&res)).unwrap();
                    } else {
                        self.emit_load_hl_from(var_v);
                        match op {
                            IrBinOp::BitAnd => {
                                match lo {
                                    0x00 => {
                                        emit_inst!(self.asm, Ld, b::r8(Reg8::L), b::imm(0))
                                            .unwrap();
                                    }
                                    0xFF => {}
                                    _ => {
                                        emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::L))
                                            .unwrap();
                                        emit_inst!(self.asm, And, b::arg(&lo)).unwrap();
                                        emit_inst!(self.asm, Ld, b::r8(Reg8::L), b::r8(Reg8::A))
                                            .unwrap();
                                    }
                                }
                                match hi {
                                    0x00 => {
                                        emit_inst!(self.asm, Ld, b::r8(Reg8::H), b::imm(0))
                                            .unwrap();
                                    }
                                    0xFF => {}
                                    _ => {
                                        emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::H))
                                            .unwrap();
                                        emit_inst!(self.asm, And, b::arg(&hi)).unwrap();
                                        emit_inst!(self.asm, Ld, b::r8(Reg8::H), b::r8(Reg8::A))
                                            .unwrap();
                                    }
                                }
                            }
                            IrBinOp::BitOr => {
                                match lo {
                                    0x00 => {}
                                    0xFF => {
                                        emit_inst!(self.asm, Ld, b::r8(Reg8::L), b::imm(0xFF))
                                            .unwrap();
                                    }
                                    _ => {
                                        emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::L))
                                            .unwrap();
                                        emit_inst!(self.asm, Or, b::arg(&lo)).unwrap();
                                        emit_inst!(self.asm, Ld, b::r8(Reg8::L), b::r8(Reg8::A))
                                            .unwrap();
                                    }
                                }
                                match hi {
                                    0x00 => {}
                                    0xFF => {
                                        emit_inst!(self.asm, Ld, b::r8(Reg8::H), b::imm(0xFF))
                                            .unwrap();
                                    }
                                    _ => {
                                        emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::H))
                                            .unwrap();
                                        emit_inst!(self.asm, Or, b::arg(&hi)).unwrap();
                                        emit_inst!(self.asm, Ld, b::r8(Reg8::H), b::r8(Reg8::A))
                                            .unwrap();
                                    }
                                }
                            }
                            IrBinOp::BitXor => {
                                if lo != 0x00 {
                                    emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::L))
                                        .unwrap();
                                    if lo == 0xFF {
                                        emit_inst!(self.asm, Cpl).unwrap();
                                    } else {
                                        emit_inst!(self.asm, Xor, b::arg(&lo)).unwrap();
                                    }
                                    emit_inst!(self.asm, Ld, b::r8(Reg8::L), b::r8(Reg8::A))
                                        .unwrap();
                                }
                                if hi != 0x00 {
                                    emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::H))
                                        .unwrap();
                                    if hi == 0xFF {
                                        emit_inst!(self.asm, Cpl).unwrap();
                                    } else {
                                        emit_inst!(self.asm, Xor, b::arg(&hi)).unwrap();
                                    }
                                    emit_inst!(self.asm, Ld, b::r8(Reg8::H), b::r8(Reg8::A))
                                        .unwrap();
                                }
                            }
                            _ => unreachable!(),
                        }
                    }
                    self.emit_store_dst_hl(dst);
                    return;
                }
                if op == IrBinOp::Add
                    && mode != ArithMode::Saturating
                    && self.val_in_reg.get(&rhs) == Some(&RegLoc::BC)
                {
                    self.emit_load_hl_from(lhs);
                    emit_inst!(self.asm, Add, b::r16(Reg16::HL), b::r16(Reg16::BC)).unwrap();
                    self.emit_store_dst_hl(dst);
                    return;
                }
                if op == IrBinOp::Add
                    && mode != ArithMode::Saturating
                    && self.val_in_reg.get(&lhs) == Some(&RegLoc::BC)
                {
                    self.emit_load_hl_from(rhs);
                    emit_inst!(self.asm, Add, b::r16(Reg16::HL), b::r16(Reg16::BC)).unwrap();
                    self.emit_store_dst_hl(dst);
                    return;
                }
                if op == IrBinOp::BitOr {
                    let l_bits = self.possible_bits(lhs);
                    let r_bits = self.possible_bits(rhs);
                    if l_bits == 0 {
                        self.emit_load_hl_from(rhs);
                        self.emit_store_dst_hl(dst);
                        return;
                    }
                    if r_bits == 0 {
                        self.emit_load_hl_from(lhs);
                        self.emit_store_dst_hl(dst);
                        return;
                    }
                    let half_opt = if (r_bits & 0x00FF) == 0 {
                        Some((lhs, rhs, true))
                    } else if (r_bits & 0xFF00) == 0 {
                        Some((lhs, rhs, false))
                    } else if (l_bits & 0x00FF) == 0 {
                        Some((rhs, lhs, true))
                    } else if (l_bits & 0xFF00) == 0 {
                        Some((rhs, lhs, false))
                    } else {
                        None
                    };
                    if let Some((hl_op, byte_op, is_lo_zero)) = half_opt
                        && !self.const_addrs.contains_key(&byte_op)
                        && !self.rom_addrs.contains_key(&byte_op)
                    {
                        if is_lo_zero {
                            let ix_ok = self
                                .ix_val_loads
                                .get(&byte_op)
                                .is_none_or(|&(disp, _)| disp <= 126);
                            if ix_ok {
                                self.emit_load_hl_from(hl_op);
                                self.emit_load_hi_byte_a_from(byte_op);
                                emit_inst!(self.asm, Or, b::r8(Reg8::H)).unwrap();
                                emit_inst!(self.asm, Ld, b::r8(Reg8::H), b::r8(Reg8::A)).unwrap();
                                self.emit_store_dst_hl(dst);
                                return;
                            }
                        } else {
                            self.emit_load_hl_from(hl_op);
                            self.emit_load_a_from(byte_op);
                            emit_inst!(self.asm, Or, b::r8(Reg8::L)).unwrap();
                            emit_inst!(self.asm, Ld, b::r8(Reg8::L), b::r8(Reg8::A)).unwrap();
                            self.emit_store_dst_hl(dst);
                            return;
                        }
                    }
                }
                // TODO(#79): for both widths the result is still stored when the value was
                // already saturated. Skipping that store has to keep volatile accesses intact.
                // Unsigned 16-bit ±1 only has to test for the one value that saturates.
                if mode == ArithMode::Saturating
                    && !signed
                    && matches!(op, IrBinOp::Add | IrBinOp::Sub)
                {
                    let is_one = |v| self.const_vals.get(v).is_some_and(|&c| c & 0xFFFF == 1);
                    let stepped = if is_one(&rhs) {
                        Some(lhs)
                    } else if op == IrBinOp::Add && is_one(&lhs) {
                        Some(rhs)
                    } else {
                        None
                    };
                    if let Some(value) = stepped {
                        self.emit_load_hl_from(value);
                        let lbl = self.fresh_label("sat16");
                        if op == IrBinOp::Add {
                            emit_inst!(self.asm, Inc, b::r16(Reg16::HL)).unwrap();
                            emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::H)).unwrap();
                            emit_inst!(self.asm, Or, b::r8(Reg8::L)).unwrap();
                            emit_inst!(self.asm, Jr, b::symbol("nz".to_string()), b::arg(&lbl))
                                .unwrap();
                        } else {
                            emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::H)).unwrap();
                            emit_inst!(self.asm, Or, b::r8(Reg8::L)).unwrap();
                            emit_inst!(self.asm, Jr, b::symbol("z".to_string()), b::arg(&lbl))
                                .unwrap();
                        }
                        emit_inst!(self.asm, Dec, b::r16(Reg16::HL)).unwrap();
                        self.asm
                            .emit_item(crate::lir::LirItem::Label(format!("{}", lbl)))
                            .unwrap();
                        self.emit_store_dst_hl(dst);
                        return;
                    }
                }
                self.emit_load_hl_from(lhs);
                self.emit_load_de_from(rhs);
                match (op, mode) {
                    (IrBinOp::Add, ArithMode::Saturating) if !signed => {
                        let lbl = self.fresh_label("sat16");
                        emit_inst!(self.asm, Add, b::r16(Reg16::HL), b::r16(Reg16::DE)).unwrap();
                        emit_inst!(self.asm, Jr, b::symbol("nc".to_string()), b::arg(&lbl))
                            .unwrap();
                        emit_inst!(self.asm, Ld, b::r16(Reg16::HL), b::imm(0xFFFF)).unwrap();
                        self.asm
                            .emit_item(crate::lir::LirItem::Label(format!("{}", lbl)))
                            .unwrap();
                    }
                    (IrBinOp::Sub, ArithMode::Saturating) if !signed => {
                        let lbl = self.fresh_label("sat16");
                        emit_inst!(self.asm, Or, b::r8(Reg8::A)).unwrap();
                        emit_inst!(self.asm, Sbc, b::r16(Reg16::HL), b::r16(Reg16::DE)).unwrap();
                        emit_inst!(self.asm, Jr, b::symbol("nc".to_string()), b::arg(&lbl))
                            .unwrap();
                        emit_inst!(self.asm, Ld, b::r16(Reg16::HL), b::imm(0x0000)).unwrap();
                        self.asm
                            .emit_item(crate::lir::LirItem::Label(format!("{}", lbl)))
                            .unwrap();
                    }
                    (IrBinOp::Add, ArithMode::Saturating) => {
                        let lbl = self.fresh_label("sat16");
                        emit_inst!(self.asm, Or, b::r8(Reg8::A)).unwrap();
                        emit_inst!(self.asm, Adc, b::r16(Reg16::HL), b::r16(Reg16::DE)).unwrap();
                        emit_inst!(self.asm, Jp, b::symbol("po".to_string()), b::arg(&lbl))
                            .unwrap();
                        emit_inst!(self.asm, Ld, b::r16(Reg16::HL), b::imm(0x7FFF)).unwrap();
                        emit_inst!(self.asm, Jp, b::symbol("m".to_string()), b::arg(&lbl)).unwrap();
                        emit_inst!(self.asm, Ld, b::r16(Reg16::HL), b::imm(0x8000)).unwrap();
                        self.asm
                            .emit_item(crate::lir::LirItem::Label(format!("{}", lbl)))
                            .unwrap();
                    }
                    (IrBinOp::Sub, ArithMode::Saturating) => {
                        let lbl = self.fresh_label("sat16");
                        emit_inst!(self.asm, Or, b::r8(Reg8::A)).unwrap();
                        emit_inst!(self.asm, Sbc, b::r16(Reg16::HL), b::r16(Reg16::DE)).unwrap();
                        emit_inst!(self.asm, Jp, b::symbol("po".to_string()), b::arg(&lbl))
                            .unwrap();
                        emit_inst!(self.asm, Ld, b::r16(Reg16::HL), b::imm(0x7FFF)).unwrap();
                        emit_inst!(self.asm, Jp, b::symbol("m".to_string()), b::arg(&lbl)).unwrap();
                        emit_inst!(self.asm, Ld, b::r16(Reg16::HL), b::imm(0x8000)).unwrap();
                        self.asm
                            .emit_item(crate::lir::LirItem::Label(format!("{}", lbl)))
                            .unwrap();
                    }
                    (IrBinOp::Add, _) => {
                        emit_inst!(self.asm, Add, b::r16(Reg16::HL), b::r16(Reg16::DE)).unwrap();
                    }
                    (IrBinOp::Sub, _) => {
                        emit_inst!(self.asm, Or, b::r8(Reg8::A)).unwrap();
                        emit_inst!(self.asm, Sbc, b::r16(Reg16::HL), b::r16(Reg16::DE)).unwrap();
                    }
                    (IrBinOp::BitAnd, _) => {
                        emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::L)).unwrap();
                        emit_inst!(self.asm, And, b::r8(Reg8::E)).unwrap();
                        emit_inst!(self.asm, Ld, b::r8(Reg8::L), b::r8(Reg8::A)).unwrap();
                        emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::H)).unwrap();
                        emit_inst!(self.asm, And, b::r8(Reg8::D)).unwrap();
                        emit_inst!(self.asm, Ld, b::r8(Reg8::H), b::r8(Reg8::A)).unwrap();
                    }
                    (IrBinOp::BitOr, _) => {
                        emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::L)).unwrap();
                        emit_inst!(self.asm, Or, b::r8(Reg8::E)).unwrap();
                        emit_inst!(self.asm, Ld, b::r8(Reg8::L), b::r8(Reg8::A)).unwrap();
                        emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::H)).unwrap();
                        emit_inst!(self.asm, Or, b::r8(Reg8::D)).unwrap();
                        emit_inst!(self.asm, Ld, b::r8(Reg8::H), b::r8(Reg8::A)).unwrap();
                    }
                    (IrBinOp::BitXor, _) => {
                        emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::L)).unwrap();
                        emit_inst!(self.asm, Xor, b::r8(Reg8::E)).unwrap();
                        emit_inst!(self.asm, Ld, b::r8(Reg8::L), b::r8(Reg8::A)).unwrap();
                        emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::H)).unwrap();
                        emit_inst!(self.asm, Xor, b::r8(Reg8::D)).unwrap();
                        emit_inst!(self.asm, Ld, b::r8(Reg8::H), b::r8(Reg8::A)).unwrap();
                    }
                    (op @ (IrBinOp::Div | IrBinOp::Rem), _)
                        if !signed && self.fused_divrem_partner.contains_key(&dst) =>
                    {
                        let (_, partner_dst) = self.fused_divrem_partner[&dst];
                        let (quot_dst, rem_dst) = if op == IrBinOp::Div {
                            (dst, partner_dst)
                        } else {
                            (partner_dst, dst)
                        };
                        self.runtime_needs.udiv16 = true;
                        emit_inst!(
                            self.asm,
                            Call,
                            b::symbol("__aun_udivmod16".to_string())
                        )
                        .unwrap();
                        self.val_in_reg.retain(|_, &mut vr| {
                            !crate::regalloc::RegMask::BC.intersects(vr.mask())
                        });
                        // `__aun_udivmod16` returns `BC` = quotient, `HL` = remainder.
                        let rem_uses_bc = matches!(
                            self.fa.direct_reg_dsts.get(&rem_dst),
                            Some(RegLoc::BC | RegLoc::B | RegLoc::C)
                        );
                        if rem_uses_bc {
                            emit_inst!(self.asm, Push, b::r16(Reg16::HL)).unwrap();
                            emit_inst!(self.asm, Ld, b::r8(Reg8::H), b::r8(Reg8::B)).unwrap();
                            emit_inst!(self.asm, Ld, b::r8(Reg8::L), b::r8(Reg8::C)).unwrap();
                            self.emit_store_dst_hl(quot_dst);
                            emit_inst!(self.asm, Pop, b::r16(Reg16::HL)).unwrap();
                            self.emit_store_dst_hl(rem_dst);
                        } else {
                            self.emit_store_dst_hl(rem_dst);
                            emit_inst!(self.asm, Ld, b::r8(Reg8::H), b::r8(Reg8::B)).unwrap();
                            emit_inst!(self.asm, Ld, b::r8(Reg8::L), b::r8(Reg8::C)).unwrap();
                            self.emit_store_dst_hl(quot_dst);
                        }
                        return;
                    }
                    (IrBinOp::Div, _) => {
                        let helper = if signed {
                            self.runtime_needs.sdiv16 = true;
                            "__aun_sdiv16"
                        } else {
                            self.runtime_needs.udiv16 = true;
                            "__aun_udiv16"
                        };
                        emit_inst!(self.asm, Call, b::arg(&helper)).unwrap();
                        self.val_in_reg.retain(|_, &mut vr| {
                            !crate::regalloc::RegMask::BC.intersects(vr.mask())
                        });
                    }
                    (IrBinOp::Rem, _) => {
                        let helper = if signed {
                            self.runtime_needs.sdiv16 = true;
                            "__aun_srem16"
                        } else {
                            self.runtime_needs.udiv16 = true;
                            "__aun_urem16"
                        };
                        emit_inst!(self.asm, Call, b::arg(&helper)).unwrap();
                        self.val_in_reg.retain(|_, &mut vr| {
                            !crate::regalloc::RegMask::BC.intersects(vr.mask())
                        });
                    }
                    other => unreachable!("unhandled 2-byte binop {other:?}"),
                }
                self.emit_store_dst_hl(dst);
            }
            4 => {
                // Nonzero-fraction fixed32 Mul/Div are rejected before optimization;
                // these helpers operate on integer raw values only.
                let da = self.val_addr(dst);
                let da_mem = self.fmt_ram_mem(da);
                let da2_mem = self.fmt_ram_mem(da.wrapping_add(2));
                match op {
                    IrBinOp::Add => {
                        self.emit_load_word32(lhs, false, "hl", false);
                        self.emit_load_word32(rhs, false, "de", false);
                        emit_inst!(self.asm, Add, b::r16(Reg16::HL), b::r16(Reg16::DE)).unwrap();
                        emit_inst!(self.asm, Ld, b::arg(&da_mem), b::r16(Reg16::HL)).unwrap();
                        self.emit_load_word32(lhs, true, "hl", false);
                        if mode != ArithMode::Saturating
                            && self
                                .const_vals
                                .get(&rhs)
                                .is_some_and(|&c| ((c as u32) >> 16) == 0)
                        {
                            let lbl = self.fresh_label("adc0");
                            emit_inst!(self.asm, Jr, b::symbol("nc".to_string()), b::arg(&lbl))
                                .unwrap();
                            emit_inst!(self.asm, Inc, b::r16(Reg16::HL)).unwrap();
                            self.asm
                                .emit_item(crate::lir::LirItem::Label(format!("{}", lbl)))
                                .unwrap();
                        } else {
                            self.emit_load_word32(rhs, true, "de", false);
                            emit_inst!(self.asm, Adc, b::r16(Reg16::HL), b::r16(Reg16::DE))
                                .unwrap();
                        }
                        if mode == ArithMode::Saturating {
                            self.emit_clamp32(op, signed, &da_mem);
                        }
                        emit_inst!(self.asm, Ld, b::arg(&da2_mem), b::r16(Reg16::HL)).unwrap();
                    }
                    IrBinOp::Sub => {
                        self.emit_load_word32(lhs, false, "hl", false);
                        self.emit_load_word32(rhs, false, "de", false);
                        emit_inst!(self.asm, Or, b::r8(Reg8::A)).unwrap();
                        emit_inst!(self.asm, Sbc, b::r16(Reg16::HL), b::r16(Reg16::DE)).unwrap();
                        emit_inst!(self.asm, Ld, b::arg(&da_mem), b::r16(Reg16::HL)).unwrap();
                        self.emit_load_word32(lhs, true, "hl", false);
                        if mode != ArithMode::Saturating
                            && self
                                .const_vals
                                .get(&rhs)
                                .is_some_and(|&c| ((c as u32) >> 16) == 0)
                        {
                            let lbl = self.fresh_label("sbc0");
                            emit_inst!(self.asm, Jr, b::symbol("nc".to_string()), b::arg(&lbl))
                                .unwrap();
                            emit_inst!(self.asm, Dec, b::r16(Reg16::HL)).unwrap();
                            self.asm
                                .emit_item(crate::lir::LirItem::Label(format!("{}", lbl)))
                                .unwrap();
                        } else {
                            self.emit_load_word32(rhs, true, "de", false);
                            emit_inst!(self.asm, Sbc, b::r16(Reg16::HL), b::r16(Reg16::DE))
                                .unwrap();
                        }
                        if mode == ArithMode::Saturating {
                            self.emit_clamp32(op, signed, &da_mem);
                        }
                        emit_inst!(self.asm, Ld, b::arg(&da2_mem), b::r16(Reg16::HL)).unwrap();
                    }
                    IrBinOp::BitAnd | IrBinOp::BitOr | IrBinOp::BitXor => {
                        let op_mnem = match op {
                            IrBinOp::BitAnd => b::Opcode::And,
                            IrBinOp::BitOr => b::Opcode::Or,
                            IrBinOp::BitXor => b::Opcode::Xor,
                            _ => unreachable!(),
                        };
                        for (hi, off) in [(false, 0u16), (true, 2u16)] {
                            self.emit_load_word32(lhs, hi, "hl", false);
                            self.emit_load_word32(rhs, hi, "de", false);
                            emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::L)).unwrap();
                            self.asm
                                .emit_instruction(b::build(op_mnem, vec![b::r8(Reg8::E)]))
                                .unwrap();
                            emit_inst!(self.asm, Ld, b::r8(Reg8::L), b::r8(Reg8::A)).unwrap();
                            emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::H)).unwrap();
                            self.asm
                                .emit_instruction(b::build(op_mnem, vec![b::r8(Reg8::D)]))
                                .unwrap();
                            emit_inst!(self.asm, Ld, b::r8(Reg8::H), b::r8(Reg8::A)).unwrap();
                            let d_off_mem = self.fmt_ram_mem(da.wrapping_add(off));
                            emit_inst!(self.asm, Ld, b::arg(&d_off_mem), b::r16(Reg16::HL))
                                .unwrap();
                        }
                    }
                    IrBinOp::Shl | IrBinOp::Shr => {
                        if let Some(&k_raw) = self.const_vals.get(&rhs) {
                            let k = k_raw.max(0);
                            if k == 0 {
                                if let Some(&c) = self.const_vals.get(&lhs) {
                                    self.emit_const32_to(da, true, c);
                                } else {
                                    self.emit_copy32_from_val(lhs, da, true);
                                }
                            } else if k >= 32 || (op == IrBinOp::Shr && signed && k >= 31) {
                                if op == IrBinOp::Shr && signed {
                                    self.emit_load_word32(lhs, true, "hl", false);
                                    emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::H))
                                        .unwrap();
                                    emit_inst!(self.asm, Add, b::r8(Reg8::A), b::r8(Reg8::A))
                                        .unwrap();
                                    emit_inst!(self.asm, Sbc, b::r8(Reg8::A), b::r8(Reg8::A))
                                        .unwrap();
                                    emit_inst!(self.asm, Ld, b::r8(Reg8::E), b::r8(Reg8::A))
                                        .unwrap();
                                    emit_inst!(self.asm, Ld, b::r8(Reg8::D), b::r8(Reg8::A))
                                        .unwrap();
                                    emit_inst!(self.asm, Ld, b::r8(Reg8::L), b::r8(Reg8::A))
                                        .unwrap();
                                    emit_inst!(self.asm, Ld, b::r8(Reg8::H), b::r8(Reg8::A))
                                        .unwrap();
                                    self.emit_store_hlde_to(da, true);
                                } else {
                                    self.emit_const32_to(da, true, 0);
                                }
                            } else if op == IrBinOp::Shl && (24..=31).contains(&k) {
                                self.emit_load_word32(lhs, false, "hl", false);
                                if k == 24 {
                                    emit_inst!(self.asm, Ld, b::r8(Reg8::H), b::r8(Reg8::L))
                                        .unwrap();
                                } else {
                                    emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::L))
                                        .unwrap();
                                    for _ in 0..(k - 24) {
                                        emit_inst!(self.asm, Add, b::r8(Reg8::A), b::r8(Reg8::A))
                                            .unwrap();
                                    }
                                    emit_inst!(self.asm, Ld, b::r8(Reg8::H), b::r8(Reg8::A))
                                        .unwrap();
                                }
                                emit_inst!(self.asm, Ld, b::r8(Reg8::L), b::imm(0)).unwrap();
                                emit_inst!(self.asm, Ld, b::r16(Reg16::DE), b::imm(0)).unwrap();
                                self.emit_store_hlde_to(da, true);
                            } else if op == IrBinOp::Shr && (24..=31).contains(&k) {
                                self.emit_load_word32(lhs, true, "hl", false);
                                for _ in 0..(k - 24) {
                                    if signed {
                                        emit_inst!(self.asm, Sra, b::r8(Reg8::H)).unwrap();
                                    } else {
                                        emit_inst!(self.asm, Srl, b::r8(Reg8::H)).unwrap();
                                    }
                                }
                                emit_inst!(self.asm, Ld, b::r8(Reg8::E), b::r8(Reg8::H)).unwrap();
                                if signed {
                                    emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::H))
                                        .unwrap();
                                    emit_inst!(self.asm, Add, b::r8(Reg8::A), b::r8(Reg8::A))
                                        .unwrap();
                                    emit_inst!(self.asm, Sbc, b::r8(Reg8::A), b::r8(Reg8::A))
                                        .unwrap();
                                    emit_inst!(self.asm, Ld, b::r8(Reg8::D), b::r8(Reg8::A))
                                        .unwrap();
                                    emit_inst!(self.asm, Ld, b::r8(Reg8::L), b::r8(Reg8::A))
                                        .unwrap();
                                    emit_inst!(self.asm, Ld, b::r8(Reg8::H), b::r8(Reg8::A))
                                        .unwrap();
                                } else {
                                    emit_inst!(self.asm, Ld, b::r8(Reg8::D), b::imm(0)).unwrap();
                                    emit_inst!(self.asm, Ld, b::r16(Reg16::HL), b::imm(0)).unwrap();
                                }
                                self.emit_store_hlde_to(da, true);
                            } else if k == 16 {
                                if op == IrBinOp::Shl {
                                    emit_inst!(self.asm, Ld, b::r16(Reg16::HL), b::imm(0)).unwrap();
                                    emit_inst!(self.asm, Ld, b::arg(&da_mem), b::r16(Reg16::HL))
                                        .unwrap();
                                    self.emit_load_word32(lhs, false, "hl", false);
                                    emit_inst!(self.asm, Ld, b::arg(&da2_mem), b::r16(Reg16::HL))
                                        .unwrap();
                                } else {
                                    self.emit_load_word32(lhs, true, "de", false);
                                    emit_inst!(self.asm, Ld, b::arg(&da_mem), b::r16(Reg16::DE))
                                        .unwrap();
                                    if signed {
                                        emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::D))
                                            .unwrap();
                                        emit_inst!(self.asm, Add, b::r8(Reg8::A), b::r8(Reg8::A))
                                            .unwrap();
                                        emit_inst!(self.asm, Sbc, b::r8(Reg8::A), b::r8(Reg8::A))
                                            .unwrap();
                                        emit_inst!(self.asm, Ld, b::r8(Reg8::L), b::r8(Reg8::A))
                                            .unwrap();
                                        emit_inst!(self.asm, Ld, b::r8(Reg8::H), b::r8(Reg8::A))
                                            .unwrap();
                                    } else {
                                        emit_inst!(self.asm, Ld, b::r16(Reg16::HL), b::imm(0))
                                            .unwrap();
                                    }
                                    emit_inst!(self.asm, Ld, b::arg(&da2_mem), b::r16(Reg16::HL))
                                        .unwrap();
                                }
                            } else if (17..=23).contains(&k) {
                                if op == IrBinOp::Shl {
                                    emit_inst!(self.asm, Ld, b::r16(Reg16::HL), b::imm(0)).unwrap();
                                    emit_inst!(self.asm, Ld, b::arg(&da_mem), b::r16(Reg16::HL))
                                        .unwrap();
                                    self.emit_load_word32(lhs, false, "hl", false);
                                    emit_shift16_hl_const(
                                        self.asm,
                                        IrBinOp::Shl,
                                        false,
                                        (k - 16) as u8,
                                    );
                                    emit_inst!(self.asm, Ld, b::arg(&da2_mem), b::r16(Reg16::HL))
                                        .unwrap();
                                } else {
                                    self.emit_load_word32(lhs, true, "hl", false);
                                    emit_shift16_hl_const(
                                        self.asm,
                                        IrBinOp::Shr,
                                        signed,
                                        (k - 16) as u8,
                                    );
                                    emit_inst!(self.asm, Ld, b::arg(&da_mem), b::r16(Reg16::HL))
                                        .unwrap();
                                    if signed {
                                        emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::H))
                                            .unwrap();
                                        emit_inst!(self.asm, Add, b::r8(Reg8::A), b::r8(Reg8::A))
                                            .unwrap();
                                        emit_inst!(self.asm, Sbc, b::r8(Reg8::A), b::r8(Reg8::A))
                                            .unwrap();
                                        emit_inst!(self.asm, Ld, b::r8(Reg8::L), b::r8(Reg8::A))
                                            .unwrap();
                                        emit_inst!(self.asm, Ld, b::r8(Reg8::H), b::r8(Reg8::A))
                                            .unwrap();
                                    } else {
                                        emit_inst!(self.asm, Ld, b::r16(Reg16::HL), b::imm(0))
                                            .unwrap();
                                    }
                                    emit_inst!(self.asm, Ld, b::arg(&da2_mem), b::r16(Reg16::HL))
                                        .unwrap();
                                }
                            } else if k == 8 {
                                self.emit_load_hlde_from(lhs);
                                if op == IrBinOp::Shl {
                                    emit_inst!(self.asm, Ld, b::r8(Reg8::H), b::r8(Reg8::L))
                                        .unwrap();
                                    emit_inst!(self.asm, Ld, b::r8(Reg8::L), b::r8(Reg8::D))
                                        .unwrap();
                                    emit_inst!(self.asm, Ld, b::r8(Reg8::D), b::r8(Reg8::E))
                                        .unwrap();
                                    emit_inst!(self.asm, Ld, b::r8(Reg8::E), b::imm(0)).unwrap();
                                } else {
                                    emit_inst!(self.asm, Ld, b::r8(Reg8::E), b::r8(Reg8::D))
                                        .unwrap();
                                    emit_inst!(self.asm, Ld, b::r8(Reg8::D), b::r8(Reg8::L))
                                        .unwrap();
                                    emit_inst!(self.asm, Ld, b::r8(Reg8::L), b::r8(Reg8::H))
                                        .unwrap();
                                    if signed {
                                        emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::H))
                                            .unwrap();
                                        emit_inst!(self.asm, Add, b::r8(Reg8::A), b::r8(Reg8::A))
                                            .unwrap();
                                        emit_inst!(self.asm, Sbc, b::r8(Reg8::A), b::r8(Reg8::A))
                                            .unwrap();
                                        emit_inst!(self.asm, Ld, b::r8(Reg8::H), b::r8(Reg8::A))
                                            .unwrap();
                                    } else {
                                        emit_inst!(self.asm, Ld, b::r8(Reg8::H), b::imm(0))
                                            .unwrap();
                                    }
                                }
                                self.emit_store_hlde_to(da, true);
                            } else if op == IrBinOp::Shl && (9..=11).contains(&k) {
                                self.emit_load_hlde_from(lhs);
                                emit_inst!(self.asm, Ld, b::r8(Reg8::H), b::r8(Reg8::L)).unwrap();
                                emit_inst!(self.asm, Ld, b::r8(Reg8::L), b::r8(Reg8::D)).unwrap();
                                emit_inst!(self.asm, Ld, b::r8(Reg8::D), b::r8(Reg8::E)).unwrap();
                                emit_inst!(self.asm, Ld, b::r8(Reg8::E), b::imm(0)).unwrap();
                                for _ in 0..(k - 8) {
                                    emit_inst!(self.asm, Sla, b::r8(Reg8::D)).unwrap();
                                    emit_inst!(self.asm, Adc, b::r16(Reg16::HL), b::r16(Reg16::HL))
                                        .unwrap();
                                }
                                self.emit_store_hlde_to(da, true);
                            } else if op == IrBinOp::Shl && (12..=15).contains(&k) {
                                let lp = self.fresh_label("sh32_lp");
                                self.emit_load_hlde_from(lhs);
                                emit_inst!(self.asm, Ld, b::r8(Reg8::H), b::r8(Reg8::L)).unwrap();
                                emit_inst!(self.asm, Ld, b::r8(Reg8::L), b::r8(Reg8::D)).unwrap();
                                emit_inst!(self.asm, Ld, b::r8(Reg8::D), b::r8(Reg8::E)).unwrap();
                                emit_inst!(self.asm, Ld, b::r8(Reg8::E), b::imm(0)).unwrap();
                                emit_inst!(self.asm, Ld, b::r8(Reg8::B), b::arg(&(k - 8))).unwrap();
                                self.asm
                                    .emit_item(crate::lir::LirItem::Label(format!("{}", lp)))
                                    .unwrap();
                                emit_inst!(self.asm, Sla, b::r8(Reg8::D)).unwrap();
                                emit_inst!(self.asm, Adc, b::r16(Reg16::HL), b::r16(Reg16::HL))
                                    .unwrap();
                                emit_inst!(self.asm, Djnz, b::arg(&lp)).unwrap();
                                self.val_in_reg.retain(|_, &mut vr| {
                                    !crate::regalloc::RegMask::B.intersects(vr.mask())
                                });
                                self.emit_store_hlde_to(da, true);
                            } else if op == IrBinOp::Shr && (9..=10).contains(&k) {
                                self.emit_load_hlde_from(lhs);
                                emit_inst!(self.asm, Ld, b::r8(Reg8::E), b::r8(Reg8::D)).unwrap();
                                emit_inst!(self.asm, Ld, b::r8(Reg8::D), b::r8(Reg8::L)).unwrap();
                                emit_inst!(self.asm, Ld, b::r8(Reg8::L), b::r8(Reg8::H)).unwrap();
                                for _ in 0..(k - 8) {
                                    if signed {
                                        emit_inst!(self.asm, Sra, b::r8(Reg8::L)).unwrap();
                                    } else {
                                        emit_inst!(self.asm, Srl, b::r8(Reg8::L)).unwrap();
                                    }
                                    emit_inst!(self.asm, Rr, b::r8(Reg8::D)).unwrap();
                                    emit_inst!(self.asm, Rr, b::r8(Reg8::E)).unwrap();
                                }
                                if signed {
                                    emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::L))
                                        .unwrap();
                                    emit_inst!(self.asm, Add, b::r8(Reg8::A), b::r8(Reg8::A))
                                        .unwrap();
                                    emit_inst!(self.asm, Sbc, b::r8(Reg8::A), b::r8(Reg8::A))
                                        .unwrap();
                                    emit_inst!(self.asm, Ld, b::r8(Reg8::H), b::r8(Reg8::A))
                                        .unwrap();
                                } else {
                                    emit_inst!(self.asm, Ld, b::r8(Reg8::H), b::imm(0)).unwrap();
                                }
                                self.emit_store_hlde_to(da, true);
                            } else if op == IrBinOp::Shr && (11..=15).contains(&k) {
                                let lp = self.fresh_label("sh32_lp");
                                self.emit_load_hlde_from(lhs);
                                emit_inst!(self.asm, Ld, b::r8(Reg8::E), b::r8(Reg8::D)).unwrap();
                                emit_inst!(self.asm, Ld, b::r8(Reg8::D), b::r8(Reg8::L)).unwrap();
                                emit_inst!(self.asm, Ld, b::r8(Reg8::L), b::r8(Reg8::H)).unwrap();
                                emit_inst!(self.asm, Ld, b::r8(Reg8::B), b::arg(&(k - 8))).unwrap();
                                self.asm
                                    .emit_item(crate::lir::LirItem::Label(format!("{}", lp)))
                                    .unwrap();
                                if signed {
                                    emit_inst!(self.asm, Sra, b::r8(Reg8::L)).unwrap();
                                } else {
                                    emit_inst!(self.asm, Srl, b::r8(Reg8::L)).unwrap();
                                }
                                emit_inst!(self.asm, Rr, b::r8(Reg8::D)).unwrap();
                                emit_inst!(self.asm, Rr, b::r8(Reg8::E)).unwrap();
                                emit_inst!(self.asm, Djnz, b::arg(&lp)).unwrap();
                                if signed {
                                    emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::L))
                                        .unwrap();
                                    emit_inst!(self.asm, Add, b::r8(Reg8::A), b::r8(Reg8::A))
                                        .unwrap();
                                    emit_inst!(self.asm, Sbc, b::r8(Reg8::A), b::r8(Reg8::A))
                                        .unwrap();
                                    emit_inst!(self.asm, Ld, b::r8(Reg8::H), b::r8(Reg8::A))
                                        .unwrap();
                                } else {
                                    emit_inst!(self.asm, Ld, b::r8(Reg8::H), b::imm(0)).unwrap();
                                }
                                self.val_in_reg.retain(|_, &mut vr| {
                                    !crate::regalloc::RegMask::B.intersects(vr.mask())
                                });
                                self.emit_store_hlde_to(da, true);
                            } else if (op == IrBinOp::Shl && k <= 3)
                                || (op == IrBinOp::Shr && k <= 2)
                            {
                                self.emit_load_hlde_from(lhs);
                                for _ in 0..k {
                                    if op == IrBinOp::Shl {
                                        emit_inst!(self.asm, Sla, b::r8(Reg8::E)).unwrap();
                                        emit_inst!(self.asm, Rl, b::r8(Reg8::D)).unwrap();
                                        emit_inst!(
                                            self.asm,
                                            Adc,
                                            b::r16(Reg16::HL),
                                            b::r16(Reg16::HL)
                                        )
                                        .unwrap();
                                    } else {
                                        if signed {
                                            emit_inst!(self.asm, Sra, b::r8(Reg8::H)).unwrap();
                                        } else {
                                            emit_inst!(self.asm, Srl, b::r8(Reg8::H)).unwrap();
                                        }
                                        emit_inst!(self.asm, Rr, b::r8(Reg8::L)).unwrap();
                                        emit_inst!(self.asm, Rr, b::r8(Reg8::D)).unwrap();
                                        emit_inst!(self.asm, Rr, b::r8(Reg8::E)).unwrap();
                                    }
                                }
                                self.emit_store_hlde_to(da, true);
                            } else {
                                let lp = self.fresh_label("sh32_lp");
                                self.emit_load_hlde_from(lhs);
                                emit_inst!(self.asm, Ld, b::r8(Reg8::B), b::arg(&k)).unwrap();
                                self.asm
                                    .emit_item(crate::lir::LirItem::Label(format!("{}", lp)))
                                    .unwrap();
                                if op == IrBinOp::Shl {
                                    emit_inst!(self.asm, Sla, b::r8(Reg8::E)).unwrap();
                                    emit_inst!(self.asm, Rl, b::r8(Reg8::D)).unwrap();
                                    emit_inst!(self.asm, Adc, b::r16(Reg16::HL), b::r16(Reg16::HL))
                                        .unwrap();
                                } else {
                                    if signed {
                                        emit_inst!(self.asm, Sra, b::r8(Reg8::H)).unwrap();
                                    } else {
                                        emit_inst!(self.asm, Srl, b::r8(Reg8::H)).unwrap();
                                    }
                                    emit_inst!(self.asm, Rr, b::r8(Reg8::L)).unwrap();
                                    emit_inst!(self.asm, Rr, b::r8(Reg8::D)).unwrap();
                                    emit_inst!(self.asm, Rr, b::r8(Reg8::E)).unwrap();
                                }
                                emit_inst!(self.asm, Djnz, b::arg(&lp)).unwrap();
                                self.val_in_reg.retain(|_, &mut vr| {
                                    !crate::regalloc::RegMask::B.intersects(vr.mask())
                                });
                                self.emit_store_hlde_to(da, true);
                            }
                        } else {
                            let lp = self.fresh_label("sh32_lp");
                            let dn = self.fresh_label("sh32_dn");
                            self.emit_load_hlde_from(lhs);
                            self.emit_load_a_from(rhs);
                            emit_inst!(self.asm, Or, b::r8(Reg8::A)).unwrap();
                            emit_inst!(self.asm, Jr, b::symbol("z".to_string()), b::arg(&dn))
                                .unwrap();
                            emit_inst!(self.asm, Ld, b::r8(Reg8::B), b::r8(Reg8::A)).unwrap();
                            self.asm
                                .emit_item(crate::lir::LirItem::Label(format!("{}", lp)))
                                .unwrap();
                            if op == IrBinOp::Shl {
                                emit_inst!(self.asm, Sla, b::r8(Reg8::E)).unwrap();
                                emit_inst!(self.asm, Rl, b::r8(Reg8::D)).unwrap();
                                emit_inst!(self.asm, Adc, b::r16(Reg16::HL), b::r16(Reg16::HL))
                                    .unwrap();
                            } else {
                                if signed {
                                    emit_inst!(self.asm, Sra, b::r8(Reg8::H)).unwrap();
                                } else {
                                    emit_inst!(self.asm, Srl, b::r8(Reg8::H)).unwrap();
                                }
                                emit_inst!(self.asm, Rr, b::r8(Reg8::L)).unwrap();
                                emit_inst!(self.asm, Rr, b::r8(Reg8::D)).unwrap();
                                emit_inst!(self.asm, Rr, b::r8(Reg8::E)).unwrap();
                            }
                            emit_inst!(self.asm, Djnz, b::arg(&lp)).unwrap();
                            self.asm
                                .emit_item(crate::lir::LirItem::Label(format!("{}", dn)))
                                .unwrap();
                            self.emit_store_hlde_to(da, true);
                        }
                    }
                    IrBinOp::Mul
                        if (self.u16_bound_vals.contains(&lhs)
                            && self.u8_bound_vals.contains(&rhs))
                            || (self.u16_bound_vals.contains(&rhs)
                                && self.u8_bound_vals.contains(&lhs)) =>
                    {
                        let (op16, op8) = if self.u16_bound_vals.contains(&lhs)
                            && self.u8_bound_vals.contains(&rhs)
                        {
                            (lhs, rhs)
                        } else {
                            (rhs, lhs)
                        };
                        let op16_src = self.fused_mul16_32_cast.get(&op16).copied();
                        let op8_src = self.fused_mul16_32_cast.get(&op8).copied();
                        if let Some((src, from_sz)) = op16_src {
                            if from_sz == 1 {
                                self.emit_load_a_from(src);
                                emit_inst!(self.asm, Ld, b::r8(Reg8::E), b::r8(Reg8::A)).unwrap();
                                emit_inst!(self.asm, Ld, b::r8(Reg8::D), b::imm(0)).unwrap();
                            } else {
                                self.emit_load_de_from(src);
                            }
                        } else if let Some(&c) = self.const_vals.get(&op16) {
                            emit_inst!(
                                self.asm,
                                Ld,
                                b::r16(Reg16::DE),
                                b::arg(&((c as u32 & 0xFFFF) as u16))
                            )
                            .unwrap();
                        } else {
                            self.emit_load_de_from(op16);
                        }
                        if let Some((src, _)) = op8_src {
                            self.emit_load_a_from(src);
                        } else if let Some(&c) = self.const_vals.get(&op8) {
                            emit_inst!(
                                self.asm,
                                Ld,
                                b::r8(Reg8::A),
                                b::arg(&((c as u32 & 0xFF) as u8))
                            )
                            .unwrap();
                        } else {
                            self.emit_load_a_from(op8);
                        }
                        let lp = self.fresh_label("m16x8_lp");
                        let sk = self.fresh_label("m16x8_sk");
                        emit_inst!(self.asm, Ld, b::r8(Reg8::C), b::r8(Reg8::A)).unwrap();
                        emit_inst!(self.asm, Ld, b::r16(Reg16::HL), b::imm(0)).unwrap();
                        emit_inst!(self.asm, Xor, b::r8(Reg8::A)).unwrap();
                        emit_inst!(self.asm, Ld, b::r8(Reg8::B), b::imm(8)).unwrap();
                        self.asm
                            .emit_item(crate::lir::LirItem::Label(format!("{}", lp)))
                            .unwrap();
                        emit_inst!(self.asm, Add, b::r16(Reg16::HL), b::r16(Reg16::HL)).unwrap();
                        emit_inst!(self.asm, Rla).unwrap();
                        emit_inst!(self.asm, Sla, b::r8(Reg8::C)).unwrap();
                        emit_inst!(self.asm, Jr, b::symbol("nc".to_string()), b::arg(&sk)).unwrap();
                        emit_inst!(self.asm, Add, b::r16(Reg16::HL), b::r16(Reg16::DE)).unwrap();
                        emit_inst!(self.asm, Adc, b::r8(Reg8::A), b::imm(0)).unwrap();
                        self.asm
                            .emit_item(crate::lir::LirItem::Label(format!("{}", sk)))
                            .unwrap();
                        emit_inst!(self.asm, Djnz, b::arg(&lp)).unwrap();
                        emit_inst!(self.asm, Ex, b::r16(Reg16::DE), b::r16(Reg16::HL)).unwrap();
                        emit_inst!(self.asm, Ld, b::r8(Reg8::L), b::r8(Reg8::A)).unwrap();
                        emit_inst!(self.asm, Ld, b::r8(Reg8::H), b::imm(0)).unwrap();
                        self.val_in_reg.retain(|_, &mut vr| {
                            !crate::regalloc::RegMask::BC.intersects(vr.mask())
                        });
                        self.emit_store_hlde_to(da, true);
                    }
                    IrBinOp::Mul
                        if !signed
                            && self.u16_bound_vals.contains(&lhs)
                            && self.u16_bound_vals.contains(&rhs) =>
                    {
                        self.emit_load_mul16_32_operands(lhs, rhs, false);
                        self.runtime_needs.mulu16_32 = true;
                        emit_inst!(self.asm, Call, b::symbol("__aun_mulu16_32".to_string()))
                            .unwrap();
                        self.val_in_reg.retain(|_, &mut vr| {
                            !crate::regalloc::RegMask::BC.intersects(vr.mask())
                        });
                        self.emit_store_hlde_to(da, true);
                    }
                    IrBinOp::Mul
                        if signed
                            && self.i16_bound_vals.contains(&lhs)
                            && self.i16_bound_vals.contains(&rhs) =>
                    {
                        self.emit_load_mul16_32_operands(lhs, rhs, true);
                        self.runtime_needs.mulu16_32 = true;
                        self.runtime_needs.muls16_32 = true;
                        emit_inst!(self.asm, Call, b::symbol("__aun_muls16_32".to_string()))
                            .unwrap();
                        self.val_in_reg.retain(|_, &mut vr| {
                            !crate::regalloc::RegMask::BC.intersects(vr.mask())
                        });
                        self.emit_store_hlde_to(da, true);
                    }
                    op @ (IrBinOp::Div | IrBinOp::Rem)
                        if !signed
                            && (self
                                .const_vals
                                .get(&rhs)
                                .is_some_and(|&c| (1..=255).contains(&c))
                                || (self.u8_bound_vals.contains(&rhs)
                                    && !self.const_vals.contains_key(&rhs))) =>
                    {
                        if let Some(&c) = self.const_vals.get(&rhs) {
                            emit_inst!(self.asm, Ld, b::r8(Reg8::C), b::arg(&((c & 0xFF) as u8)))
                                .unwrap();
                        } else {
                            let rhs_m = self.fmt_val_addr_mem(rhs, 0);
                            emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::arg(&rhs_m)).unwrap();
                            emit_inst!(self.asm, Ld, b::r8(Reg8::C), b::r8(Reg8::A)).unwrap();
                        }
                        self.emit_load_hlde_from(lhs);
                        self.runtime_needs.udiv32_8 = true;
                        emit_inst!(self.asm, Call, b::symbol("__aun_udivrem32_8".to_string()))
                            .unwrap();
                        let emit_store_rem32 = |this: &mut EmitCtx<'_>, addr: u16| {
                            let r0 = this.fmt_ram_mem(addr);
                            let r2 = this.fmt_ram_mem(addr.wrapping_add(2));
                            emit_inst!(this.asm, Ld, b::r8(Reg8::L), b::r8(Reg8::A)).unwrap();
                            emit_inst!(this.asm, Ld, b::r8(Reg8::H), b::imm(0)).unwrap();
                            emit_inst!(this.asm, Ld, b::arg(&r0), b::r16(Reg16::HL)).unwrap();
                            emit_inst!(this.asm, Ld, b::r8(Reg8::L), b::r8(Reg8::H)).unwrap();
                            emit_inst!(this.asm, Ld, b::arg(&r2), b::r16(Reg16::HL)).unwrap();
                        };
                        if let Some(&(_, partner_dst)) = self.fused_divrem_partner.get(&dst) {
                            let partner_addr = self.val_loc(partner_dst);
                            let (quot_addr, rem_addr) = if op == IrBinOp::Div {
                                (da, partner_addr)
                            } else {
                                (partner_addr, da)
                            };
                            self.emit_store_hlde_to(quot_addr, true);
                            emit_store_rem32(self, rem_addr);
                        } else if op == IrBinOp::Div {
                            self.emit_store_hlde_to(da, true);
                        } else {
                            emit_store_rem32(self, da);
                        }
                        self.val_in_reg.retain(|_, &mut vr| {
                            !crate::regalloc::RegMask::BC.intersects(vr.mask())
                        });
                    }
                    op @ (IrBinOp::Div | IrBinOp::Rem)
                        if !signed && self.fused_divrem_partner.contains_key(&dst) =>
                    {
                        let (_, partner_dst) = self.fused_divrem_partner[&dst];
                        self.emit_load_hlde_from(rhs);
                        emit_inst!(self.asm, Push, b::r16(Reg16::HL)).unwrap();
                        emit_inst!(self.asm, Push, b::r16(Reg16::DE)).unwrap();
                        self.emit_load_hlde_from(lhs);
                        self.runtime_needs.udiv32 = true;
                        emit_inst!(self.asm, Call, b::symbol("__aun_udivrem32".to_string()))
                            .unwrap();
                        let partner_addr = self.val_loc(partner_dst);
                        let (quot_addr, rem_addr) = if op == IrBinOp::Div {
                            (da, partner_addr)
                        } else {
                            (partner_addr, da)
                        };
                        self.emit_store_hlde_to(quot_addr, true);
                        emit_inst!(self.asm, Pop, b::r16(Reg16::DE)).unwrap();
                        emit_inst!(self.asm, Pop, b::r16(Reg16::HL)).unwrap();
                        self.emit_store_hlde_to(rem_addr, true);
                        self.val_in_reg.retain(|_, &mut vr| {
                            !crate::regalloc::RegMask::BC.intersects(vr.mask())
                        });
                    }
                    IrBinOp::Mul | IrBinOp::Div | IrBinOp::Rem => {
                        self.emit_load_hlde_from(rhs);
                        emit_inst!(self.asm, Push, b::r16(Reg16::HL)).unwrap();
                        emit_inst!(self.asm, Push, b::r16(Reg16::DE)).unwrap();
                        self.emit_load_hlde_from(lhs);
                        let helper = match (op, signed) {
                            (IrBinOp::Mul, false) if mode == ArithMode::Saturating => {
                                self.runtime_needs.umulsat32 = true;
                                "__aun_umulsat32"
                            }
                            (IrBinOp::Mul, true) if mode == ArithMode::Saturating => {
                                self.runtime_needs.smulsat32 = true;
                                "__aun_smulsat32"
                            }
                            (IrBinOp::Mul, _) => {
                                self.runtime_needs.mul32 = true;
                                "__aun_mul32"
                            }
                            (IrBinOp::Div, false) => {
                                self.runtime_needs.udiv32 = true;
                                "__aun_udiv32"
                            }
                            (IrBinOp::Rem, false) => {
                                self.runtime_needs.udiv32 = true;
                                "__aun_urem32"
                            }
                            (IrBinOp::Div, true) => {
                                self.runtime_needs.sdiv32 = true;
                                "__aun_sdiv32"
                            }
                            (IrBinOp::Rem, true) => {
                                self.runtime_needs.sdiv32 = true;
                                "__aun_srem32"
                            }
                            _ => unreachable!(),
                        };
                        emit_inst!(self.asm, Call, b::arg(&helper)).unwrap();
                        emit_inst!(self.asm, Pop, b::r16(Reg16::BC)).unwrap();
                        emit_inst!(self.asm, Pop, b::r16(Reg16::BC)).unwrap();
                        self.val_in_reg.retain(|_, &mut vr| {
                            !crate::regalloc::RegMask::BC.intersects(vr.mask())
                        });
                        self.emit_store_hlde_to(da, true);
                    }
                    other => unreachable!("unhandled 4-byte binop {other:?}"),
                }
            }
            _ => {}
        }
    }
}
