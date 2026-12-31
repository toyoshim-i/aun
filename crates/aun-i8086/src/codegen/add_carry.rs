//! Lowering of [`aun_ir::IrInst::AddCarry`] with `adc`/`sbb`.

use super::*;
use aun_ir::add_carry::Step;

impl Codegen<'_> {
    /// Emits both halves of one step. `mov` keeps the flags, so the carry survives the stores.
    pub(super) fn emit_add_carry(&mut self, fid: u32, s: &Step) {
        if let Some(c) = s.carry_in {
            let c = self.val_addr(fid, c);
            let _ = writeln!(self.asm, "    mov al, [0x{c:04X}]\n    shr al, 1");
        }
        let (first, next) = if s.subtract {
            ("sub", "sbb")
        } else {
            ("add", "adc")
        };
        let (l, r) = (self.val_addr(fid, s.lhs), self.val_addr(fid, s.rhs));
        let konst = self.fn_consts.get(&s.rhs).map(|&(c, _)| c);
        let sum = s.sum.map(|v| self.val_addr(fid, v));
        let sz = s.ty.byte_size();
        let acc = if sz == 1 { "al" } else { "ax" };
        for off in (0..sz).step_by(2) {
            let op = if off == 0 && s.carry_in.is_none() {
                first
            } else {
                next
            };
            let rhs = match konst {
                Some(c) if sz == 1 => format!("0x{:02X}", c as u8),
                Some(c) => format!("0x{:04X}", (c >> (off * 8)) as u16),
                None => format!("[0x{:04X}]", r.wrapping_add(off)),
            };
            let _ = writeln!(
                self.asm,
                "    mov {acc}, [0x{:04X}]\n    {op} {acc}, {rhs}",
                l.wrapping_add(off)
            );
            if let Some(d) = sum {
                let _ = writeln!(self.asm, "    mov [0x{:04X}], {acc}", d.wrapping_add(off));
            }
        }
        if let Some(c) = s.carry_out {
            let c = self.val_addr(fid, c);
            let _ = writeln!(
                self.asm,
                "    mov al, 0x00\n    adc al, 0x00\n    mov [0x{c:04X}], al"
            );
        }
    }
}
