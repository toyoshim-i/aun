//! Lowering of [`IrBinOp::RotL`] with `rol`, `ror` and `swap`.

use super::*;

impl Codegen<'_> {
    pub(super) fn emit_rotl(
        &mut self,
        fid: u32,
        dst: ValueId,
        lhs: ValueId,
        rhs: ValueId,
        sz: u16,
    ) {
        let sf = sz_suf(sz);
        let l_ea = self.val_ea(fid, lhs);
        let d_ea = self.dst_ea(fid, dst);
        let count = self.fn_consts.get(&rhs).map(|&(n, _)| n);
        let work = match self.dst_reg(dst) {
            Some(r) if count.is_some() && !r.starts_with('a') => r,
            _ => "d0",
        };
        if l_ea != work {
            let _ = writeln!(self.asm, "    move.{sf} {l_ea}, {work}");
        }
        if let Some(n) = count {
            let width = i32::from(sz) * 8;
            let mut n = (n % width as u64) as i32;
            if (9..24).contains(&n) && sz == 4 {
                let _ = writeln!(self.asm, "    swap {work}");
                n -= 16;
            } else if n > width / 2 {
                n -= width;
            }
            // Immediate counts reach eight, which is now enough in either direction.
            if n != 0 {
                let mn = if n > 0 { "rol" } else { "ror" };
                let _ = writeln!(self.asm, "    {mn}.{sf} #{}, {work}", n.unsigned_abs());
            }
        } else {
            let r_sz = self.val_size(fid, rhs);
            self.emit_load_val_reg("d1", fid, rhs, r_sz, false);
            let _ = writeln!(self.asm, "    rol.{sf} d1, {work}");
        }
        if d_ea != work {
            let _ = writeln!(self.asm, "    move.{sf} {work}, {d_ea}");
        }
    }
}
