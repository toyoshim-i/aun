//! Lowering of [`IrBinOp::RotL`] with `rl`, `rr`, `swap` and carry-linked `rlc`/`rrc` steps.

use super::*;

/// Longest run of multi-byte one-bit steps emitted without a loop.
const MAX_INLINE_STEPS: u8 = 1;

impl Codegen<'_> {
    pub(super) fn emit_rotl(
        &mut self,
        dst: SlotRegion,
        src: SlotRegion,
        count_loc: SlotRegion,
        count: Option<i64>,
        sz: u16,
    ) {
        let Some(n) = count else {
            self.emit_load_region_n_to_regs(src, sz, R2);
            self.emit_load_region_byte_a(count_loc, 0);
            let done = self.fresh_lbl("rot_dn");
            writeln!(
                self.asm,
                "    anl a, #0x{:02X}\n    jz {done}\n    mov r{R6}, a",
                sz * 8 - 1
            )
            .unwrap();
            self.emit_rot_loop(sz, true);
            writeln!(self.asm, "{done}:").unwrap();
            self.emit_store_region_n_from_regs(dst, sz, R2);
            return;
        };
        let (bytes, bits) = aun_ir::rotate::split_count(sz, n as u32);
        if sz == 1 {
            self.emit_load_region_byte_a(src, 0);
            self.emit_acc_rotate(bits);
            self.emit_store_region_byte_a(dst, 0);
            return;
        }
        for i in 0..sz {
            self.emit_load_region_byte_rn(src, (i + sz - bytes) % sz, R2 + i as u8);
        }
        let steps = bits.unsigned_abs();
        if steps <= MAX_INLINE_STEPS {
            for _ in 0..steps {
                self.emit_rot_step(sz, bits > 0);
            }
        } else {
            writeln!(self.asm, "    mov r{R6}, #0x{steps:02X}").unwrap();
            self.emit_rot_loop(sz, bits > 0);
        }
        self.emit_store_region_n_from_regs(dst, sz, R2);
    }

    fn emit_acc_rotate(&mut self, bits: i8) {
        let ops: &[&str] = match bits {
            0 => &[],
            1 => &["rl"],
            2 => &["rl", "rl"],
            3 => &["swap", "rr"],
            4 | -4 => &["swap"],
            -3 => &["swap", "rl"],
            -2 => &["rr", "rr"],
            _ => &["rr"],
        };
        for op in ops {
            writeln!(self.asm, "    {op} a").unwrap();
        }
    }

    /// Repeats a one-bit step `r6` times.
    fn emit_rot_loop(&mut self, sz: u16, left: bool) {
        let lp = self.fresh_lbl("rot_lp");
        writeln!(self.asm, "{lp}:").unwrap();
        self.emit_rot_step(sz, left);
        writeln!(self.asm, "    djnz r{R6}, {lp}").unwrap();
    }

    /// Rotates the bytes in `r2..` by one bit; the carry closes the ring.
    fn emit_rot_step(&mut self, sz: u16, left: bool) {
        let sz = sz as u8;
        // The first step only copies the leaving bit into the carry.
        let (first, op) = if left { (sz - 1, "rlc") } else { (0, "rrc") };
        writeln!(self.asm, "    mov a, r{}\n    {op} a", R2 + first).unwrap();
        for i in 0..sz {
            let r = R2 + if left { i } else { sz - 1 - i };
            writeln!(self.asm, "    mov a, r{r}\n    {op} a\n    mov r{r}, a").unwrap();
        }
    }
}
