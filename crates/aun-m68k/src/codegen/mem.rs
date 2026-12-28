//! Address calculation, pointer loads/stores, and bulk memory operations for Motorola 68000.

use super::{Codegen, fn_label, fn_needs_indirect_thunk, sz_suf};
use crate::layout::{GlobalLoc, type_size};
use aun_ir::{IrFnTarget, IrType, ValueId};
use std::fmt::Write;

impl Codegen<'_> {
    pub(super) fn emit_addr_global(&mut self, fid: u32, dst: ValueId, global: u32) {
        let d_ea = self.fmt_bss_ea(self.val_addr(fid, dst));
        match self.layout.global_locs[&(global as usize)] {
            GlobalLoc::Ram(a) => {
                let _ = writeln!(self.asm, "    move.l #${a:08X}, {d_ea}");
            }
            GlobalLoc::Data(off) => {
                let imm = self.fmt_data_imm(off);
                let _ = writeln!(self.asm, "    move.l {imm}, {d_ea}");
            }
            GlobalLoc::Bss(off) => {
                let imm = self.fmt_bss_imm(off);
                let _ = writeln!(self.asm, "    move.l {imm}, {d_ea}");
            }
            GlobalLoc::Rom(gid) => {
                let _ = writeln!(
                    self.asm,
                    "    lea __aun_rom_g{gid}, a0\n    move.l a0, {d_ea}"
                );
            }
        }
    }

    pub(super) fn emit_addr_fn(&mut self, fid: u32, dst: ValueId, target: &IrFnTarget) {
        let d_ea = self.fmt_bss_ea(self.val_addr(fid, dst));
        match target {
            IrFnTarget::Fn(target_fid) => {
                let lbl = fn_label(self.program, *target_fid);
                if fn_needs_indirect_thunk(self.program, self.layout, *target_fid) {
                    let _ = writeln!(self.asm, "    lea __ind_{lbl}, a0\n    move.l a0, {d_ea}");
                } else {
                    let _ = writeln!(self.asm, "    lea {lbl}, a0\n    move.l a0, {d_ea}");
                }
            }
            IrFnTarget::Extern(eid) => {
                let ef = &self.program.externs[*eid as usize];
                if let Some(fixed) = ef.fixed_addr {
                    let _ = writeln!(self.asm, "    move.l #${fixed:08X}, {d_ea}");
                } else {
                    let _ = writeln!(self.asm, "    lea {}, a0\n    move.l a0, {d_ea}", ef.name);
                }
            }
        }
    }

    pub(super) fn emit_field_addr(
        &mut self,
        fid: u32,
        dst: ValueId,
        base: ValueId,
        byte_offset: u16,
    ) {
        let d_ea = self.fmt_bss_ea(self.val_addr(fid, dst));
        self.emit_load_ptr("d0", fid, base);
        if byte_offset != 0 {
            let _ = writeln!(self.asm, "    addi.l #${:08X}, d0", byte_offset as u32);
        }
        let _ = writeln!(self.asm, "    move.l d0, {d_ea}");
    }

    pub(super) fn emit_index_addr(
        &mut self,
        fid: u32,
        dst: ValueId,
        base: ValueId,
        index: ValueId,
        elem_size: u16,
        len: u32,
    ) {
        let idx_a = self.val_addr(fid, index);
        let idx_sz = self.val_size(fid, index);
        let idx_signed = self.fn_val_signed.get(&index).copied().unwrap_or(false);
        let d_ea = self.fmt_bss_ea(self.val_addr(fid, dst));
        self.emit_load_ptr("a0", fid, base);
        self.emit_load_reg("d0", idx_a, idx_sz, idx_signed);
        if self.opts.check_bounds && len > 0 {
            // Unsigned compare against `len` catches both negative signed indices
            // (sign-extended to >= 0x8000_0000) and indices >= len in one branch.
            let ok = self.fresh_lbl("idx_ok");
            let _ = writeln!(
                self.asm,
                "    cmpi.l #${len:08X}, d0\n    bcs {ok}\n    jmp __aun_halt\n{ok}:"
            );
        }
        if elem_size > 1 {
            if elem_size.is_power_of_two() {
                let sh = elem_size.trailing_zeros() as u8;
                if sh == 1 {
                    let _ = writeln!(self.asm, "    add.l d0, d0");
                } else {
                    self.emit_shift_reg_l("d0", "lsl", sh);
                }
            } else if idx_sz <= 2 && !idx_signed {
                let _ = writeln!(self.asm, "    mulu.w #${elem_size:04X}, d0");
            } else {
                // Exact 32-bit multiply by 16-bit element size:
                // (d0_lo * E) + ((d0_hi * E) << 16).
                let _ = writeln!(
                    self.asm,
                    "    move.l d0, d1\n    mulu.w #${elem_size:04X}, d0\n    swap d1\n    mulu.w #${elem_size:04X}, d1\n    swap d1\n    clr.w d1\n    add.l d1, d0"
                );
            }
        }
        let _ = writeln!(self.asm, "    adda.l d0, a0\n    move.l a0, {d_ea}");
    }

    pub(super) fn emit_load_ptr_inst(
        &mut self,
        fid: u32,
        dst: ValueId,
        addr: ValueId,
        ty: &IrType,
        volatile: bool,
    ) {
        let sz = type_size(self.program, ty);
        let d_ea = self.fmt_bss_ea(self.val_addr(fid, dst));
        self.emit_load_ptr("a0", fid, addr);
        if sz == 1 || (volatile && (sz == 2 || sz == 4)) {
            let s = sz_suf(sz);
            let _ = writeln!(self.asm, "    move.{s} (a0), {d_ea}");
        } else {
            // Use byte-by-byte copy for non-volatile multi-byte loads so odd-aligned
            // packed struct / machine fields never trigger a 68000 Address Error trap.
            let _ = writeln!(self.asm, "    lea {d_ea}, a1");
            for _ in 0..sz {
                let _ = writeln!(self.asm, "    move.b (a0)+, (a1)+");
            }
        }
    }

    pub(super) fn emit_store_ptr_inst(
        &mut self,
        fid: u32,
        addr: ValueId,
        val: ValueId,
        ty: &IrType,
        volatile: bool,
    ) {
        let sz = type_size(self.program, ty);
        let v_ea = self.fmt_bss_ea(self.val_addr(fid, val));
        self.emit_load_ptr("a0", fid, addr);
        if sz == 1 || (volatile && (sz == 2 || sz == 4)) {
            let s = sz_suf(sz);
            let _ = writeln!(self.asm, "    move.{s} {v_ea}, (a0)");
        } else {
            // Use byte-by-byte copy for non-volatile multi-byte stores to avoid
            // 68000 odd-address word/long Address Error traps.
            let _ = writeln!(self.asm, "    lea {v_ea}, a1");
            for _ in 0..sz {
                let _ = writeln!(self.asm, "    move.b (a1)+, (a0)+");
            }
        }
    }

    pub(super) fn emit_mem_copy(
        &mut self,
        fid: u32,
        dst_addr: ValueId,
        src_addr: ValueId,
        len: u16,
    ) {
        if len == 0 {
            return;
        }
        self.emit_load_ptr("a0", fid, src_addr);
        self.emit_load_ptr("a1", fid, dst_addr);
        if len <= 4 {
            for _ in 0..len {
                let _ = writeln!(self.asm, "    move.b (a0)+, (a1)+");
            }
        } else {
            let lbl = self.fresh_lbl("mcpy");
            let cnt = len - 1;
            if cnt <= 127 {
                let _ = writeln!(self.asm, "    moveq #{cnt}, d0");
            } else {
                let _ = writeln!(self.asm, "    move.w #${cnt:04X}, d0");
            }
            let _ = writeln!(
                self.asm,
                "{lbl}:\n    move.b (a0)+, (a1)+\n    dbra d0, {lbl}"
            );
        }
    }

    pub(super) fn emit_mem_set(&mut self, fid: u32, dst_addr: ValueId, val: ValueId, len: u16) {
        if len == 0 {
            return;
        }
        let is_zero = self
            .fn_consts
            .get(&val)
            .is_some_and(|&(c, _)| (c & 0xFF) == 0);
        self.emit_load_ptr("a0", fid, dst_addr);
        if len <= 4 {
            if is_zero {
                for _ in 0..len {
                    let _ = writeln!(self.asm, "    clr.b (a0)+");
                }
            } else {
                let v_ea = self.fmt_bss_ea(self.val_addr(fid, val));
                let _ = writeln!(self.asm, "    move.b {v_ea}, d1");
                for _ in 0..len {
                    let _ = writeln!(self.asm, "    move.b d1, (a0)+");
                }
            }
        } else {
            let lbl = self.fresh_lbl("mset");
            let cnt = len - 1;
            if !is_zero {
                let v_ea = self.fmt_bss_ea(self.val_addr(fid, val));
                let _ = writeln!(self.asm, "    move.b {v_ea}, d1");
            }
            if cnt <= 127 {
                let _ = writeln!(self.asm, "    moveq #{cnt}, d0");
            } else {
                let _ = writeln!(self.asm, "    move.w #${cnt:04X}, d0");
            }
            if is_zero {
                let _ = writeln!(self.asm, "{lbl}:\n    clr.b (a0)+\n    dbra d0, {lbl}");
            } else {
                let _ = writeln!(self.asm, "{lbl}:\n    move.b d1, (a0)+\n    dbra d0, {lbl}");
            }
        }
    }

    pub(super) fn emit_mem_fill(
        &mut self,
        fid: u32,
        dst_addr: ValueId,
        elem_size: u16,
        count: u16,
    ) {
        if count <= 1 || elem_size == 0 {
            return;
        }
        let total = u32::from(elem_size) * (u32::from(count) - 1);
        let lbl = self.fresh_lbl("mfill");
        self.emit_load_ptr("a0", fid, dst_addr);
        let _ = writeln!(
            self.asm,
            "    movea.l a0, a1\n    adda.l #${:08X}, a1",
            u32::from(elem_size)
        );
        if total <= 65536 {
            let cnt = (total - 1) as u16;
            if cnt <= 127 {
                let _ = writeln!(self.asm, "    moveq #{cnt}, d0");
            } else {
                let _ = writeln!(self.asm, "    move.w #${cnt:04X}, d0");
            }
            let _ = writeln!(
                self.asm,
                "{lbl}:\n    move.b (a0)+, (a1)+\n    dbra d0, {lbl}"
            );
        } else {
            let _ = writeln!(
                self.asm,
                "    move.l #${total:08X}, d0\n{lbl}:\n    move.b (a0)+, (a1)+\n    subq.l #1, d0\n    bne {lbl}"
            );
        }
    }
}
