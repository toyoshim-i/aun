//! Lowering of [`aun_ir::IrInst::AddCarry`] with `addc`/`subb`.

use super::*;
use aun_ir::add_carry::Step;

impl Codegen<'_> {
    /// Emits both halves of one step. Slot loads and stores keep the carry flag.
    pub(super) fn emit_add_carry(&mut self, fid: u32, s: &Step, consts: &HashMap<ValueId, i64>) {
        if let Some(c) = s.carry_in {
            self.emit_load_operand_byte_a(fid, c, 0, consts);
            self.asm.push_str("    rrc a\n");
        } else {
            self.asm.push_str("    clr c\n");
        }
        let op = if s.subtract { "subb" } else { "addc" };
        for i in 0..s.ty.byte_size() {
            let rhs = if let Some(&c) = consts.get(&s.rhs) {
                format!("#0x{:02X}", (c >> (i * 8)) as u8)
            } else {
                self.emit_load_region_byte_rn(self.val_loc(fid, s.rhs), i, R2);
                format!("r{R2}")
            };
            self.emit_load_operand_byte_a(fid, s.lhs, i, consts);
            writeln!(self.asm, "    {op} a, {rhs}").unwrap();
            if let Some(d) = s.sum {
                self.emit_store_region_byte_a(self.val_loc(fid, d), i);
            }
        }
        if let Some(c) = s.carry_out {
            self.asm.push_str("    clr a\n    rlc a\n");
            self.emit_store_region_byte_a(self.val_loc(fid, c), 0);
        }
    }

    fn emit_load_operand_byte_a(
        &mut self,
        fid: u32,
        v: ValueId,
        i: u16,
        consts: &HashMap<ValueId, i64>,
    ) {
        if let Some(&c) = consts.get(&v) {
            writeln!(self.asm, "    mov a, #0x{:02X}", (c >> (i * 8)) as u8).unwrap();
        } else {
            self.emit_load_region_byte_a(self.val_loc(fid, v), i);
        }
    }
}
