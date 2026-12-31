//! Lowering of [`IrBinOp::RotL`] with `xcn` and single-bit `rol`/`ror` steps.

use super::*;

/// Longest run of one-bit steps emitted without a loop.
const MAX_INLINE_STEPS: u32 = 4;

impl Codegen<'_> {
    pub(super) fn emit_rotl(
        &mut self,
        d: u16,
        l: u16,
        count: ValueId,
        fid: u32,
        sz: u16,
    ) -> Result<(), String> {
        let Some(&(n, _)) = self.fn_consts.get(&count) else {
            self.emit_copy_bytes(d, l, sz);
            let lp = self.fresh_lbl("rot");
            let done = self.fresh_lbl("rot_d");
            let _ = writeln!(
                self.asm,
                "    mov a, {}\n    and a, #${:02X}\n    beq {done}\n    mov x, a\n{lp}:",
                addr_fmt(self.val_addr(fid, count)),
                sz * 8 - 1
            );
            self.emit_rot_step(d, sz, true);
            let _ = writeln!(self.asm, "    dec x\n    bne {lp}\n{done}:");
            return Ok(());
        };
        if sz == 1 {
            self.emit_rotl_u8(d, l, (n % 8) as u8);
            return Ok(());
        }
        let (mut bytes, mut bits) = aun_ir::rotate::split_count(sz, n as u32);
        if sz > 2 && bytes != 0 && d.abs_diff(l) < sz {
            // Overlapping storage has no room to permute four bytes.
            bytes = 0;
            let n = (n % 32) as i8;
            bits = if n > 16 { n - 32 } else { n };
        }
        self.emit_copy_rotated(d, l, sz, bytes);
        let steps = u32::from(bits.unsigned_abs());
        if steps <= MAX_INLINE_STEPS {
            for _ in 0..steps {
                self.emit_rot_step(d, sz, bits > 0);
            }
        } else {
            let lp = self.fresh_lbl("rot");
            let _ = writeln!(self.asm, "    mov x, #${steps:02X}\n{lp}:");
            self.emit_rot_step(d, sz, bits > 0);
            let _ = writeln!(self.asm, "    dec x\n    bne {lp}");
        }
        Ok(())
    }

    /// Copies `sz` bytes from `l` to `d`, moving each one `bytes` places up, cyclically.
    fn emit_copy_rotated(&mut self, d: u16, l: u16, sz: u16, bytes: u16) {
        if bytes == 0 {
            self.emit_copy_bytes(d, l, sz);
        } else if sz == 2 && d.abs_diff(l) < sz {
            let _ = writeln!(
                self.asm,
                "    mov a, {}\n    push a\n    mov a, {}\n    mov {}, a\n    pop a\n    mov {}, a",
                addr_fmt(l),
                addr_fmt(l + 1),
                addr_fmt(d),
                addr_fmt(d + 1)
            );
        } else {
            for i in 0..sz {
                self.emit_copy_bytes(d + (i + bytes) % sz, l + i, 1);
            }
        }
    }

    /// Rotates `sz` bytes at `d` by one bit; the carry closes the ring.
    fn emit_rot_step(&mut self, d: u16, sz: u16, left: bool) {
        if left {
            let _ = writeln!(self.asm, "    mov a, {}\n    asl a", addr_fmt(d + sz - 1));
            for i in 0..sz {
                let _ = writeln!(self.asm, "    rol {}", addr_fmt(d + i));
            }
        } else {
            let _ = writeln!(self.asm, "    mov a, {}\n    lsr a", addr_fmt(d));
            for i in (0..sz).rev() {
                let _ = writeln!(self.asm, "    ror {}", addr_fmt(d + i));
            }
        }
    }

    fn emit_rotl_u8(&mut self, d: u16, l: u16, n: u8) {
        let src = addr_fmt(l);
        let _ = writeln!(self.asm, "    mov a, {src}");
        if n == 7 {
            let _ = writeln!(self.asm, "    lsr a\n    mov a, {src}\n    ror a");
        } else {
            if n >= 4 {
                // Exchanging the nibbles is a rotate by four.
                let _ = writeln!(self.asm, "    xcn a");
            }
            for _ in 0..n % 4 {
                let _ = writeln!(self.asm, "    cmp a, #$80\n    rol a");
            }
        }
        let _ = writeln!(self.asm, "    mov {}, a", addr_fmt(d));
    }
}
