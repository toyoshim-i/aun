//! Lowering of [`aun_ir::IrInst::AddCarry`] with `adc`/`sbc`.

use super::*;
use aun_ir::add_carry::Step;

impl Codegen<'_> {
    /// Emits both halves of one step. The CPU's carry is clear after a borrow, so a `sbc` step
    /// inverts the `u1` borrow on the way in and out.
    pub(super) fn emit_add_carry(&mut self, fid: u32, s: &Step) {
        match (s.carry_in, s.subtract) {
            (Some(c), false) => {
                let c = self.operand_byte(fid, c, 0);
                let _ = writeln!(self.asm, "    mov a, {c}\n    lsr a");
            }
            (Some(c), true) => {
                let c = self.operand_byte(fid, c, 0);
                let _ = writeln!(self.asm, "    mov a, #$00\n    cmp a, {c}");
            }
            (None, false) => self.asm.push_str("    clrc\n"),
            (None, true) => self.asm.push_str("    setc\n"),
        }
        let op = if s.subtract { "sbc" } else { "adc" };
        let sum = s.sum.map(|v| self.val_addr(fid, v));
        for i in 0..s.ty.byte_size() {
            let l = self.operand_byte(fid, s.lhs, i);
            let r = self.operand_byte(fid, s.rhs, i);
            let _ = writeln!(self.asm, "    mov a, {l}\n    {op} a, {r}");
            if let Some(d) = sum {
                let _ = writeln!(self.asm, "    mov {}, a", addr_fmt(d + i));
            }
        }
        if let Some(c) = s.carry_out {
            self.asm.push_str("    mov a, #$00\n    rol a\n");
            if s.subtract {
                self.asm.push_str("    eor a, #$01\n");
            }
            let _ = writeln!(self.asm, "    mov {}, a", addr_fmt(self.val_addr(fid, c)));
        }
    }

    fn operand_byte(&self, fid: u32, v: ValueId, i: u16) -> String {
        let konst = self.fn_consts.get(&v).map(|&(c, _)| c);
        Self::rhs_op(self.val_addr(fid, v), konst, i)
    }
}
