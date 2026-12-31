//! Lowering of [`aun_ir::IrInst::AddCarry`] with `addx`/`subx`.

use super::*;
use aun_ir::add_carry::Step;

impl Codegen<'_> {
    /// Emits both halves of one step. The carry travels in `X`, which `move` and `moveq` keep.
    pub(super) fn emit_add_carry(&mut self, fid: u32, s: &Step) {
        let sz = s.ty.byte_size();
        let sf = sz_suf(sz);
        let op = if s.subtract { "sub" } else { "add" };
        let (l, r) = (self.val_ea(fid, s.lhs), self.val_ea(fid, s.rhs));
        if let Some(c) = s.carry_in {
            let c = self.val_ea(fid, c);
            let _ = writeln!(self.asm, "    move.b {c}, d0\n    lsr.b #1, d0");
            let _ = writeln!(
                self.asm,
                "    move.{sf} {l}, d0\n    move.{sf} {r}, d1\n    {op}x.{sf} d1, d0"
            );
        } else {
            let _ = writeln!(
                self.asm,
                "    move.{sf} {l}, d0\n    move.{sf} {r}, d1\n    {op}.{sf} d1, d0"
            );
        }
        if s.carry_out.is_some() {
            self.asm.push_str("    moveq #0, d1\n    addx.b d1, d1\n");
        }
        if let Some(d) = s.sum {
            self.emit_store_val_from_reg("d0", fid, d, sz);
        }
        if let Some(c) = s.carry_out {
            self.emit_store_val_from_reg("d1", fid, c, 1);
        }
    }
}
