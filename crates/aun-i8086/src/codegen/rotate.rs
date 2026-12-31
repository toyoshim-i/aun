//! Lowering of [`IrBinOp::RotL`] with `rol`/`ror` and, for `u32`, `rcl`/`rcr` steps.

use super::*;

/// Longest run of 32-bit one-bit steps emitted without a loop.
const MAX_INLINE_STEPS: u32 = 3;

impl Codegen<'_> {
    pub(super) fn emit_rotl(&mut self, d: u16, l: u16, r: u16, count: Option<u64>, sz: u16) {
        if sz == 4 {
            self.emit_rotl_u32(d, l, r, count);
            return;
        }
        let acc = if sz == 1 { "al" } else { "ax" };
        let width = sz * 8;
        let _ = writeln!(self.asm, "    mov {acc}, [0x{l:04X}]");
        match count.map(|n| (n % u64::from(width)) as u16) {
            Some(0) => {}
            Some(1) => {
                let _ = writeln!(self.asm, "    rol {acc}, 1");
            }
            Some(n) if n == width - 1 => {
                let _ = writeln!(self.asm, "    ror {acc}, 1");
            }
            Some(8) => {
                let _ = writeln!(self.asm, "    mov bl, al\n    mov al, ah\n    mov ah, bl");
            }
            Some(n) => {
                // Each bit costs four cycles, so take the shorter way round.
                let (mn, n) = if n > width / 2 {
                    ("ror", width - n)
                } else {
                    ("rol", n)
                };
                let _ = writeln!(self.asm, "    mov cl, 0x{n:02X}\n    {mn} {acc}, cl");
            }
            None => {
                let _ = writeln!(
                    self.asm,
                    "    mov cl, [0x{r:04X}]\n    and cl, 0x{:02X}\n    rol {acc}, cl",
                    width - 1
                );
            }
        }
        let _ = writeln!(self.asm, "    mov [0x{d:04X}], {acc}");
    }

    fn emit_rotl_u32(&mut self, d: u16, l: u16, r: u16, count: Option<u64>) {
        let (l_hi, d_hi) = (l.wrapping_add(2), d.wrapping_add(2));
        if let Some(n) = count {
            let n = (n % 32) as i32;
            // Rotating by 16 exchanges the words; at most eight steps remain either way.
            let swap = (8..24).contains(&n);
            let bits = match n {
                0..8 => n,
                8..24 => n - 16,
                _ => n - 32,
            };
            let (lo, hi) = if swap { ("dx", "ax") } else { ("ax", "dx") };
            let _ = writeln!(
                self.asm,
                "    mov {lo}, [0x{l:04X}]\n    mov {hi}, [0x{l_hi:04X}]"
            );
            let steps = bits.unsigned_abs();
            if steps <= MAX_INLINE_STEPS {
                for _ in 0..steps {
                    self.emit_rot32_step(bits > 0);
                }
            } else {
                let lp = self.fresh_lbl("rot32_lp");
                let _ = writeln!(self.asm, "    mov cl, 0x{steps:02X}\n{lp}:");
                self.emit_rot32_step(bits > 0);
                let _ = writeln!(self.asm, "    dec cl\n    jnz {lp}");
            }
        } else {
            let lp = self.fresh_lbl("rot32_lp");
            let done = self.fresh_lbl("rot32_done");
            let _ = writeln!(
                self.asm,
                "    mov ax, [0x{l:04X}]\n    mov dx, [0x{l_hi:04X}]\n    mov cl, [0x{r:04X}]\n    and cl, 0x1F\n    je {done}\n{lp}:"
            );
            self.emit_rot32_step(true);
            let _ = writeln!(self.asm, "    dec cl\n    jnz {lp}\n{done}:");
        }
        let _ = writeln!(
            self.asm,
            "    mov [0x{d:04X}], ax\n    mov [0x{d_hi:04X}], dx"
        );
    }

    /// Rotates `dx:ax` by one bit; a copy of the leaving half primes the carry.
    fn emit_rot32_step(&mut self, left: bool) {
        self.asm.push_str(if left {
            "    mov bx, dx\n    shl bx, 1\n    rcl ax, 1\n    rcl dx, 1\n"
        } else {
            "    mov bx, ax\n    shr bx, 1\n    rcr dx, 1\n    rcr ax, 1\n"
        });
    }
}
