//! Lowering of [`aun_ir::IrInst::AddCarry`] with `adcs`/`sbcs`.

use super::*;
use aun_ir::add_carry::Step;

impl Codegen<'_> {
    /// Emits both halves of one `u32` step. The flag is clear after a borrow, so a `sbcs` step
    /// inverts the `u1` borrow on the way in and out. Loads and stores keep the flags.
    pub(super) fn emit_add_carry(&mut self, fid: u32, s: &Step) {
        if s.sum.is_some() && s.carry_out.is_some() {
            // The skipped `Carry` counted as a use of each operand too.
            for v in [Some(s.lhs), Some(s.rhs), s.carry_in].into_iter().flatten() {
                if let Some(rem) = self.reg.local_rem.get_mut(&v) {
                    *rem = rem.saturating_sub(1);
                }
            }
        }
        if let Some(c) = s.carry_in {
            let cr = self.read_val_reg("r0", fid, c, 1, false);
            if s.subtract {
                let _ = writeln!(self.asm, "    rsbs r0, {cr}, #0");
            } else {
                let _ = writeln!(self.asm, "    cmp {cr}, #1");
            }
        }
        let op = match (s.subtract, s.carry_in.is_some()) {
            (false, false) => "adds",
            (false, true) => "adcs",
            (true, false) => "subs",
            (true, true) => "sbcs",
        };
        let l = self.read_val_reg("r0", fid, s.lhs, 4, false);
        let r = self.read_val_reg("r1", fid, s.rhs, 4, false);
        if let Some(d) = s.sum {
            let dst_t = self.alloc_dst_reg(d, 4, "r0");
            let _ = writeln!(self.asm, "    {op} {}, {l}, {r}", dst_t.reg);
            self.commit_dst_reg(dst_t, fid, d, 4, ValExt::Full);
        } else {
            let _ = writeln!(self.asm, "    {op} r0, {l}, {r}");
        }
        if let Some(c) = s.carry_out {
            let (set, clear) = if s.subtract {
                ("lo", "hs")
            } else {
                ("hs", "lo")
            };
            let dst_t = self.alloc_dst_reg(c, 1, "r0");
            let d = dst_t.reg;
            let _ = writeln!(
                self.asm,
                "    ite {set}\n    mov{set} {d}, #1\n    mov{clear} {d}, #0"
            );
            self.commit_dst_reg(dst_t, fid, c, 1, ValExt::ZeroExt8);
        }
    }
}
