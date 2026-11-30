//! Instruction selection for canonical packed decimal operations.
use super::*;

impl EmitCtx<'_> {
    fn bcd_write_byte(&mut self, reg: &str, index: u8, bytes: u8, digits: u8) {
        if digits % 2 == 1 && index + 1 == bytes {
            writeln!(self.asm, "    ld a, {reg}\n    and 0x0F\n    ld (hl), a").unwrap();
        } else {
            writeln!(self.asm, "    ld (hl), {reg}").unwrap();
        }
        if index + 1 < bytes {
            writeln!(self.asm, "    inc hl").unwrap();
        }
    }

    pub(super) fn emit_bcd_from_int(
        &mut self,
        out: ValueId,
        val: ValueId,
        int: IntType,
        digits: u8,
    ) {
        let bytes = digits.div_ceil(2);
        let active = bytes.min(match int.byte_size() {
            1 => 2,
            2 => 3,
            _ => 5,
        });
        self.emit_load_hl_from(out);
        writeln!(self.asm, "    push hl").unwrap();
        self.clear_hl_tracking();
        if int.byte_size() == 4 {
            self.emit_load_word32(val, true, "hl", false);
            self.emit_load_word32(val, false, "de", false);
            writeln!(self.asm, "    ld a, 0").unwrap();
            if int.is_signed() {
                let pos = self.fresh_label("bcd_from_positive");
                writeln!(self.asm,"    bit 7, h\n    jr z, {pos}\n    xor a\n    sub e\n    ld e, a\n    ld a, 0\n    sbc a, d\n    ld d, a\n    ld a, 0\n    sbc a, l\n    ld l, a\n    ld a, 0\n    sbc a, h\n    ld h, a\n    ld a, 1\n{pos}:").unwrap();
            }
            // Stack frame: saved IX, sign AF, low input word, high input word, out.
            // Only the currently consumed input byte is shifted, eight times.
            writeln!(self.asm,"    push hl\n    push de\n    push af\n    push ix\n    ld ix, 0\n    add ix, sp\n    ld hl, 0\n    ld de, 0\n    ld c, 0").unwrap();
            for offset in [7, 6, 5, 4] {
                let lp = self.fresh_label("bcd_from_bits");
                writeln!(self.asm, "    ld b, 8\n{lp}:\n    sla (ix + {offset})").unwrap();
                for reg in ["l", "h", "e", "d", "c"].iter().take(usize::from(active)) {
                    writeln!(
                        self.asm,
                        "    ld a, {reg}\n    adc a, a\n    daa\n    ld {reg}, a"
                    )
                    .unwrap();
                }
                writeln!(self.asm, "    djnz {lp}").unwrap();
            }
            // Spill the accumulator once to recover an ordinary output pointer.
            writeln!(
                self.asm,
                "    push bc\n    push de\n    push hl\n    ld l, (ix + 8)\n    ld h, (ix + 9)"
            )
            .unwrap();
            let mut index = 0;
            for (pair, regs) in [
                ("de", &["e", "d"][..]),
                ("de", &["e", "d"][..]),
                ("bc", &["c"][..]),
            ] {
                writeln!(self.asm, "    pop {pair}").unwrap();
                for reg in regs {
                    if index < bytes {
                        self.bcd_write_byte(reg, index, bytes, digits);
                    }
                    index += 1;
                }
            }
            while index < bytes {
                self.bcd_write_byte("0", index, bytes, digits);
                index += 1;
            }
            writeln!(
                self.asm,
                "    ld b, (ix + 3)\n    pop ix\n    pop af\n    pop af\n    pop af\n    pop hl"
            )
            .unwrap();
        } else {
            if int.is_signed() {
                writeln!(self.asm, "    push hl").unwrap();
            }
            if int.byte_size() == 1 {
                self.emit_load_a_from(val);
                writeln!(self.asm, "    ld l, a\n    ld h, 0").unwrap();
            } else {
                self.emit_load_hl_from(val);
            }
            if int.is_signed() {
                let pos = self.fresh_label("bcd_from_positive");
                writeln!(
                    self.asm,
                    "    ld a, 0\n    bit 7, {}\n    jr z, {pos}",
                    if int.byte_size() == 1 { "l" } else { "h" }
                )
                .unwrap();
                if int.byte_size() == 1 {
                    writeln!(self.asm, "    ld a, l\n    neg\n    ld l, a").unwrap();
                } else {
                    writeln!(
                        self.asm,
                        "    xor a\n    sub l\n    ld l, a\n    ld a, 0\n    sbc a, h\n    ld h, a"
                    )
                    .unwrap();
                }
                writeln!(self.asm, "    ld a, 1\n{pos}:\n    push af").unwrap();
            }
            if int.byte_size() == 1 {
                writeln!(self.asm, "    ld h, l\n    ld l, 0").unwrap();
            }
            let lp = self.fresh_label("bcd_from_bits");
            writeln!(
                self.asm,
                "    ld de, 0\n    ld bc, 0x{:04X}\n{lp}:\n    add hl, hl",
                int.bit_width() as u16 * 256
            )
            .unwrap();
            for reg in ["e", "d", "c"].iter().take(usize::from(active)) {
                writeln!(
                    self.asm,
                    "    ld a, {reg}\n    adc a, a\n    daa\n    ld {reg}, a"
                )
                .unwrap();
            }
            writeln!(self.asm, "    djnz {lp}").unwrap();
            if int.is_signed() {
                writeln!(self.asm, "    pop af\n    ld b, a").unwrap();
            }
            writeln!(self.asm, "    pop hl").unwrap();
            for index in 0..bytes {
                self.bcd_write_byte(
                    if index < active {
                        ["e", "d", "c"][usize::from(index)]
                    } else {
                        "0"
                    },
                    index,
                    bytes,
                    digits,
                );
            }
            if int.is_signed() {
                writeln!(self.asm, "    pop hl").unwrap();
            }
        }
        if int.is_signed() {
            let done = self.fresh_label("bcd_from_done");
            writeln!(self.asm, "    ld a, b\n    or a\n    jr z, {done}").unwrap();
            for index in 0..bytes {
                writeln!(self.asm, "    ld a, 0\n    sbc a, (hl)\n    daa").unwrap();
                if digits % 2 == 1 && index + 1 == bytes {
                    writeln!(self.asm, "    and 0x0F").unwrap();
                }
                writeln!(self.asm, "    ld (hl), a").unwrap();
                if index + 1 < bytes {
                    writeln!(self.asm, "    inc hl").unwrap();
                }
            }
            writeln!(self.asm, "{done}:").unwrap();
        }
        self.clear_hl_tracking();
        self.val_in_reg
            .retain(|_, r| !RegMask::BC.union(RegMask::DE).intersects(r.mask()));
    }
}

impl EmitCtx<'_> {
    pub(super) fn emit_bcd_compare(
        &mut self,
        dst: ValueId,
        lhs: ValueId,
        rhs: ValueId,
        digits: u8,
        op: IrBinOp,
    ) {
        self.emit_load_hl_from(lhs);
        writeln!(self.asm, "    push hl").unwrap();
        self.clear_hl_tracking();
        self.emit_load_hl_from(rhs);
        writeln!(self.asm, "    ex de, hl\n    pop hl").unwrap();
        let n = digits.div_ceil(2);
        if n > 1 {
            writeln!(
                self.asm,
                "    ld bc, {}\n    add hl, bc\n    ex de, hl\n    add hl, bc\n    ex de, hl",
                n - 1
            )
            .unwrap();
        }
        let diff = self.fresh_label("bcd_cmp_diff");
        let done = self.fresh_label("bcd_cmp_done");
        for i in 0..n {
            writeln!(self.asm, "    ld a, (de)\n    cp (hl)\n    jr nz, {diff}").unwrap();
            if i + 1 < n {
                writeln!(self.asm, "    dec hl\n    dec de").unwrap();
            }
        }
        writeln!(
            self.asm,
            "    ld a, {}\n    jr {done}\n{diff}:",
            u8::from(matches!(op, IrBinOp::Eq | IrBinOp::Le | IrBinOp::Ge))
        )
        .unwrap();
        match op {
            IrBinOp::Eq => writeln!(self.asm, "    xor a").unwrap(),
            IrBinOp::Ne => writeln!(self.asm, "    ld a, 1").unwrap(),
            _ => {
                writeln!(self.asm, "    ld a, 0\n    adc a, 0").unwrap();
                if matches!(op, IrBinOp::Lt | IrBinOp::Le) {
                    writeln!(self.asm, "    xor 1").unwrap();
                }
            }
        }
        writeln!(self.asm, "{done}:").unwrap();
        self.clear_hl_tracking();
        self.val_in_reg
            .retain(|_, r| !RegMask::BC.union(RegMask::DE).intersects(r.mask()));
        self.emit_store_dst_a(dst);
    }
    pub(super) fn emit_bcd_right(&mut self, out: ValueId, val: ValueId, digits: u8, amount: u8) {
        let n = digits.div_ceil(2);
        if amount >= digits {
            self.emit_load_hl_from(out);
            writeln!(self.asm, "    xor a").unwrap();
            for i in 0..n {
                writeln!(self.asm, "    ld (hl), a").unwrap();
                if i + 1 < n {
                    writeln!(self.asm, "    inc hl").unwrap();
                }
            }
        } else {
            self.emit_load_hl_from(val);
            writeln!(self.asm, "    push hl").unwrap();
            self.clear_hl_tracking();
            self.emit_load_hl_from(out);
            writeln!(self.asm, "    ex de, hl\n    pop hl").unwrap();
            let offset = amount / 2;
            for _ in 0..offset {
                writeln!(self.asm, "    inc hl").unwrap();
            }
            let copy = n - offset;
            if copy == 1 {
                writeln!(self.asm, "    ld a, (hl)\n    ld (de), a\n    inc de").unwrap();
            } else {
                writeln!(self.asm, "    ld bc, {copy}\n    ldir").unwrap();
            }
            writeln!(self.asm, "    ex de, hl\n    xor a").unwrap();
            for _ in 0..offset {
                writeln!(self.asm, "    ld (hl), a\n    inc hl").unwrap();
            }
            if amount % 2 == 1 {
                writeln!(self.asm, "    dec hl").unwrap();
                for i in 0..n {
                    writeln!(self.asm, "    rrd").unwrap();
                    if i + 1 < n {
                        writeln!(self.asm, "    dec hl").unwrap();
                    }
                }
            }
        }
        self.clear_hl_tracking();
        self.val_in_reg
            .retain(|_, r| !RegMask::BC.union(RegMask::DE).intersects(r.mask()));
    }
}
