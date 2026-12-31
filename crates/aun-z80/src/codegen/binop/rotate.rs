//! Constant rotates: `rlca`/`rrca` for bytes, carry-linked steps in `HL` for words.

use super::*;

impl EmitCtx<'_> {
    pub(super) fn emit_rotl8_const(&mut self, dst: ValueId, src: ValueId, count: i64) {
        self.emit_load_a_from(src);
        let count = count.rem_euclid(8);
        for _ in 0..count.min(8 - count) {
            if count > 4 {
                emit_inst!(self.asm, Rrca).unwrap();
            } else {
                emit_inst!(self.asm, Rlca).unwrap();
            }
        }
        self.emit_store_dst_a(dst);
    }

    pub(super) fn emit_rotl16_const(&mut self, dst: ValueId, src: ValueId, count: i64) {
        let (bytes, bits) = aun_ir::rotate::split_count(2, count.rem_euclid(16) as u32);
        self.emit_load_hl_from(src);
        if bytes == 1 {
            emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::H)).unwrap();
            emit_inst!(self.asm, Ld, b::r8(Reg8::H), b::r8(Reg8::L)).unwrap();
            emit_inst!(self.asm, Ld, b::r8(Reg8::L), b::r8(Reg8::A)).unwrap();
        }
        for _ in 0..bits.unsigned_abs() {
            if bits > 0 {
                emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::H)).unwrap();
                emit_inst!(self.asm, Rlca).unwrap();
                emit_inst!(self.asm, Adc, b::r16(Reg16::HL), b::r16(Reg16::HL)).unwrap();
            } else {
                emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::L)).unwrap();
                emit_inst!(self.asm, Rrca).unwrap();
                emit_inst!(self.asm, Rr, b::r8(Reg8::H)).unwrap();
                emit_inst!(self.asm, Rr, b::r8(Reg8::L)).unwrap();
            }
        }
        self.clear_hl_tracking();
        self.emit_store_dst_hl(dst);
    }
}
