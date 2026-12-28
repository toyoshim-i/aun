//! Address calculation, pointer loads/stores, and bulk memory operations for Motorola 68000.

use super::{Codegen, fn_label, fn_needs_indirect_thunk, sz_suf};
use crate::layout::{GlobalLoc, type_size};
use aun_ir::{IrFnTarget, IrInst, IrType, SlotId, ValueId};
use std::collections::{HashMap, HashSet};
use std::fmt::Write;

impl Codegen<'_> {
    /// Computes the set of pointer `ValueId`s in function `fid` statically guaranteed to hold
    /// an even address (`addr & 1 == 0`) so 16/32-bit loads, stores, and bulk copies can safely
    /// use word/longword 68000 accesses without risking Address Error traps.
    pub(super) fn compute_even_ptrs(&self, fid: u32) -> HashSet<ValueId> {
        let f = &self.program.functions[fid as usize];
        let mut escaped_slots: HashSet<SlotId> = HashSet::new();
        let mut slot_stores: HashMap<SlotId, Vec<ValueId>> = HashMap::new();
        for bb in &f.blocks {
            for inst in &bb.insts {
                match inst {
                    IrInst::AddrLocal { slot, .. } => {
                        escaped_slots.insert(*slot);
                    }
                    IrInst::StoreLocal { slot, val, .. } => {
                        slot_stores.entry(*slot).or_default().push(*val);
                    }
                    _ => {}
                }
            }
        }

        let mut even_ptrs: HashSet<ValueId> = HashSet::new();
        let mut even_slices: HashSet<ValueId> = HashSet::new();
        for _ in 0..8 {
            let mut changed = false;
            for bb in &f.blocks {
                for inst in &bb.insts {
                    match inst {
                        IrInst::AddrLocal { dst, slot } => {
                            if (self.slot_addr(fid, *slot) & 1) == 0 && even_ptrs.insert(*dst) {
                                changed = true;
                            }
                        }
                        IrInst::AddrGlobal { dst, global } => {
                            let is_even = match self.layout.global_locs[&(*global as usize)] {
                                GlobalLoc::Ram(a) => (a & 1) == 0,
                                GlobalLoc::Data(off) | GlobalLoc::Bss(off) => (off & 1) == 0,
                                GlobalLoc::Rom(_) => true,
                            };
                            if is_even && even_ptrs.insert(*dst) {
                                changed = true;
                            }
                        }
                        IrInst::FieldAddr {
                            dst,
                            base,
                            byte_offset,
                        } => {
                            if even_ptrs.contains(base)
                                && (*byte_offset & 1) == 0
                                && even_ptrs.insert(*dst)
                            {
                                changed = true;
                            }
                        }
                        IrInst::IndexAddr {
                            dst,
                            base,
                            index,
                            elem_size,
                            ..
                        } => {
                            let stride_even = (*elem_size & 1) == 0
                                || self
                                    .fn_consts
                                    .get(index)
                                    .is_some_and(|&(c, _)| (c & 1) == 0);
                            if even_ptrs.contains(base) && stride_even && even_ptrs.insert(*dst) {
                                changed = true;
                            }
                        }
                        IrInst::PoolElemAddr {
                            dst,
                            pool_addr,
                            elem_size,
                            ..
                        } => {
                            if even_ptrs.contains(pool_addr)
                                && (*elem_size & 1) == 0
                                && even_ptrs.insert(*dst)
                            {
                                changed = true;
                            }
                        }
                        IrInst::MakeSlice { dst, ptr, .. } => {
                            if even_ptrs.contains(ptr) && even_slices.insert(*dst) {
                                changed = true;
                            }
                        }
                        IrInst::SlicePtr { dst, slice, .. } => {
                            if even_slices.contains(slice) && even_ptrs.insert(*dst) {
                                changed = true;
                            }
                        }
                        IrInst::Phi { dst, incoming, .. } => {
                            if !incoming.is_empty()
                                && incoming.iter().all(|&(_, v)| even_ptrs.contains(&v))
                                && even_ptrs.insert(*dst)
                            {
                                changed = true;
                            }
                        }
                        IrInst::Select {
                            dst,
                            true_val,
                            false_val,
                            ..
                        } => {
                            if even_ptrs.contains(true_val)
                                && even_ptrs.contains(false_val)
                                && even_ptrs.insert(*dst)
                            {
                                changed = true;
                            }
                        }
                        IrInst::LoadLocal { dst, slot, .. } => {
                            if (*slot as usize) >= f.param_count
                                && !escaped_slots.contains(slot)
                                && let Some(vals) = slot_stores.get(slot)
                                && !vals.is_empty()
                                && vals.iter().all(|v| even_ptrs.contains(v))
                                && even_ptrs.insert(*dst)
                            {
                                changed = true;
                            }
                        }
                        _ => {}
                    }
                }
            }
            if !changed {
                break;
            }
        }
        even_ptrs
    }

    pub(super) fn emit_addr_global(&mut self, fid: u32, dst: ValueId, global: u32) {
        if let Some(dst_r) = self.dst_reg(dst) {
            match self.layout.global_locs[&(global as usize)] {
                GlobalLoc::Ram(a) => {
                    let _ = writeln!(self.asm, "    movea.l #${a:08X}, {dst_r}");
                }
                GlobalLoc::Data(off) => {
                    let imm = self.fmt_data_imm(off);
                    let _ = writeln!(self.asm, "    movea.l {imm}, {dst_r}");
                }
                GlobalLoc::Bss(off) => {
                    if let Some(disp) = self.bss_a5_disp(off) {
                        if disp == 0 {
                            let _ = writeln!(self.asm, "    movea.l a5, {dst_r}");
                        } else {
                            let _ = writeln!(self.asm, "    lea {disp}(a5), {dst_r}");
                        }
                    } else {
                        let imm = self.fmt_bss_imm(off);
                        let _ = writeln!(self.asm, "    movea.l {imm}, {dst_r}");
                    }
                }
                GlobalLoc::Rom(gid) => {
                    let _ = writeln!(self.asm, "    lea __aun_rom_g{gid}, {dst_r}");
                }
            }
            return;
        }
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
                if let Some(disp) = self.bss_a5_disp(off) {
                    if disp == 0 {
                        let _ = writeln!(self.asm, "    move.l a5, {d_ea}");
                    } else {
                        let _ = writeln!(self.asm, "    lea {disp}(a5), a0\n    move.l a0, {d_ea}");
                    }
                } else {
                    let imm = self.fmt_bss_imm(off);
                    let _ = writeln!(self.asm, "    move.l {imm}, {d_ea}");
                }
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
        if self.cur_folded_fields.contains_key(&dst) {
            return;
        }
        if let Some(dst_r) = self.dst_reg(dst) {
            if let Some(base_a) = self.addr_in_areg(base) {
                if byte_offset == 0 {
                    if base_a != dst_r {
                        let _ = writeln!(self.asm, "    movea.l {base_a}, {dst_r}");
                    }
                } else if byte_offset <= 32767 {
                    let _ = writeln!(self.asm, "    lea {byte_offset}({base_a}), {dst_r}");
                } else {
                    if base_a != dst_r {
                        let _ = writeln!(self.asm, "    movea.l {base_a}, {dst_r}");
                    }
                    let _ = writeln!(self.asm, "    adda.l #${:08X}, {dst_r}", byte_offset as u32);
                }
            } else {
                self.emit_load_ptr(dst_r, fid, base);
                if byte_offset > 0 && byte_offset <= 32767 {
                    let _ = writeln!(self.asm, "    lea {byte_offset}({dst_r}), {dst_r}");
                } else if byte_offset > 32767 {
                    let _ = writeln!(self.asm, "    adda.l #${:08X}, {dst_r}", byte_offset as u32);
                }
            }
            return;
        }
        let d_ea = self.fmt_bss_ea(self.val_addr(fid, dst));
        if let Some(base_a) = self.addr_in_areg(base)
            && byte_offset <= 32767
        {
            if byte_offset == 0 {
                let _ = writeln!(self.asm, "    move.l {base_a}, {d_ea}");
            } else {
                let _ = writeln!(
                    self.asm,
                    "    lea {byte_offset}({base_a}), a0\n    move.l a0, {d_ea}"
                );
            }
            return;
        }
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
        let idx_sz = self.val_size(fid, index);
        let idx_signed = self.fn_val_signed.get(&index).copied().unwrap_or(false);
        let dst_r = self.dst_reg(dst);
        let target_a = dst_r.unwrap_or("a0");
        self.emit_load_ptr(target_a, fid, base);
        self.emit_load_val_reg("d0", fid, index, idx_sz, idx_signed);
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
        let _ = writeln!(self.asm, "    adda.l d0, {target_a}");
        if dst_r.is_none() {
            let d_ea = self.fmt_bss_ea(self.val_addr(fid, dst));
            let _ = writeln!(self.asm, "    move.l a0, {d_ea}");
        }
    }

    /// Resolves `addr` to `(base_areg, disp16)` for `LoadPtr`/`StorePtr`, folding any
    /// `FieldAddr` displacement directly into 68000 `d16(An)` addressing (#993).
    fn resolve_ptr_base_disp(&mut self, fid: u32, addr: ValueId) -> (&'static str, i16) {
        if let Some(&(base, disp)) = self.cur_folded_fields.get(&addr) {
            let base_reg = if let Some(ar) = self.addr_in_areg(base) {
                ar
            } else if let Some(&slot) = self.fn_imm_ref_slots.get(&base) {
                if let Some(&slot_r) = self.cur_slot_regs.get(&slot) {
                    if slot_r.starts_with('a') {
                        slot_r
                    } else {
                        let _ = writeln!(self.asm, "    movea.l {slot_r}, a0");
                        "a0"
                    }
                } else {
                    let ea = self.fmt_bss_ea(self.slot_addr(fid, slot));
                    let _ = writeln!(self.asm, "    movea.l {ea}, a0");
                    "a0"
                }
            } else {
                self.emit_load_ptr("a0", fid, base);
                "a0"
            };
            (base_reg, disp)
        } else if let Some(ar) = self.addr_in_areg(addr) {
            (ar, 0)
        } else {
            self.emit_load_ptr("a0", fid, addr);
            ("a0", 0)
        }
    }

    fn fmt_areg_disp(reg: &str, disp: i16) -> String {
        if disp == 0 {
            format!("({reg})")
        } else {
            format!("{disp}({reg})")
        }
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
        let dst_r = self.dst_reg(dst);
        let even_ok = self.fn_even_ptrs.contains(&addr)
            && (dst_r.is_some() || (self.val_addr(fid, dst) & 1) == 0);
        let (ptr_reg, disp) = self.resolve_ptr_base_disp(fid, addr);
        if sz == 1 || ((sz == 2 || sz == 4) && (volatile || even_ok)) {
            let mem_ea = Self::fmt_areg_disp(ptr_reg, disp);
            if let Some(r) = dst_r {
                if r.starts_with('a') {
                    let _ = writeln!(self.asm, "    movea.l {mem_ea}, {r}");
                } else {
                    let s = sz_suf(sz);
                    let _ = writeln!(self.asm, "    move.{s} {mem_ea}, {r}");
                }
            } else {
                let s = sz_suf(sz);
                let d_ea = self.fmt_bss_ea(self.val_addr(fid, dst));
                let _ = writeln!(self.asm, "    move.{s} {mem_ea}, {d_ea}");
            }
        } else {
            // Fall back to byte-by-byte copy when alignment is not proven even so
            // odd packed struct / machine fields never trigger a 68000 Address Error trap.
            // Copy through `a0` so live address registers (`a2`/`a3`/`a4`/`a6`) stay intact.
            if disp != 0 {
                let _ = writeln!(self.asm, "    lea {disp}({ptr_reg}), a0");
            } else if ptr_reg != "a0" {
                let _ = writeln!(self.asm, "    movea.l {ptr_reg}, a0");
            }
            let d_ea = self.fmt_bss_ea(self.val_addr(fid, dst));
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
        let is_const = self.fn_consts.contains_key(&val);
        let even_ok = self.fn_even_ptrs.contains(&addr)
            && (is_const || self.val_reg(val).is_some() || (self.val_addr(fid, val) & 1) == 0);
        let (ptr_reg, disp) = self.resolve_ptr_base_disp(fid, addr);
        if sz == 1 || ((sz == 2 || sz == 4) && (volatile || even_ok)) {
            let s = sz_suf(sz);
            let mem_ea = Self::fmt_areg_disp(ptr_reg, disp);
            if !volatile && let Some(&(c, _)) = self.fn_consts.get(&val) {
                let masked = (c as u32)
                    & match sz {
                        1 => 0xFF,
                        2 => 0xFFFF,
                        _ => 0xFFFF_FFFF,
                    };
                if masked == 0 {
                    let _ = writeln!(self.asm, "    clr.{s} {mem_ea}");
                    return;
                }
            }
            let v_ea = self.val_ea(fid, val);
            let _ = writeln!(self.asm, "    move.{s} {v_ea}, {mem_ea}");
        } else {
            // Fall back to byte-by-byte copy when alignment is not proven even to avoid
            // 68000 odd-address word/long Address Error traps.
            if disp != 0 {
                let _ = writeln!(self.asm, "    lea {disp}({ptr_reg}), a0");
            } else if ptr_reg != "a0" {
                let _ = writeln!(self.asm, "    movea.l {ptr_reg}, a0");
            }
            let v_ea = self.fmt_bss_ea(self.val_addr(fid, val));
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
        if len >= 2
            && self.fn_even_ptrs.contains(&src_addr)
            && self.fn_even_ptrs.contains(&dst_addr)
        {
            let longs = len / 4;
            if longs <= 4 {
                for _ in 0..longs {
                    let _ = writeln!(self.asm, "    move.l (a0)+, (a1)+");
                }
            } else {
                let lbl = self.fresh_lbl("mcpyl");
                let cnt = longs - 1;
                if cnt <= 127 {
                    let _ = writeln!(self.asm, "    moveq #{cnt}, d0");
                } else {
                    let _ = writeln!(self.asm, "    move.w #${cnt:04X}, d0");
                }
                let _ = writeln!(
                    self.asm,
                    "{lbl}:\n    move.l (a0)+, (a1)+\n    dbra d0, {lbl}"
                );
            }
            if (len & 2) != 0 {
                let _ = writeln!(self.asm, "    move.w (a0)+, (a1)+");
            }
            if (len & 1) != 0 {
                let _ = writeln!(self.asm, "    move.b (a0)+, (a1)+");
            }
            return;
        }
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
        let const_byte = self.fn_consts.get(&val).map(|&(c, _)| (c & 0xFF) as u8);
        let is_zero = const_byte == Some(0);
        self.emit_load_ptr("a0", fid, dst_addr);
        if len >= 2
            && self.fn_even_ptrs.contains(&dst_addr)
            && (is_zero || const_byte.is_some() || len >= 8)
        {
            let longs = len / 4;
            if is_zero {
                if longs <= 4 {
                    for _ in 0..longs {
                        let _ = writeln!(self.asm, "    clr.l (a0)+");
                    }
                } else {
                    let lbl = self.fresh_lbl("msetl");
                    let cnt = longs - 1;
                    if cnt <= 127 {
                        let _ = writeln!(self.asm, "    moveq #{cnt}, d0");
                    } else {
                        let _ = writeln!(self.asm, "    move.w #${cnt:04X}, d0");
                    }
                    let _ = writeln!(self.asm, "{lbl}:\n    clr.l (a0)+\n    dbra d0, {lbl}");
                }
                if (len & 2) != 0 {
                    let _ = writeln!(self.asm, "    clr.w (a0)+");
                }
                if (len & 1) != 0 {
                    let _ = writeln!(self.asm, "    clr.b (a0)+");
                }
                return;
            }
            if let Some(b) = const_byte {
                let b32 = u32::from(b);
                let rep = b32 | (b32 << 8) | (b32 << 16) | (b32 << 24);
                self.emit_load_imm32("d1", rep);
            } else {
                let v_ea = self.val_ea(fid, val);
                let _ = writeln!(
                    self.asm,
                    "    move.b {v_ea}, d1\n    move.b d1, d2\n    lsl.w #8, d1\n    move.b d2, d1\n    move.w d1, d2\n    swap d1\n    move.w d2, d1"
                );
            }
            if longs <= 4 {
                for _ in 0..longs {
                    let _ = writeln!(self.asm, "    move.l d1, (a0)+");
                }
            } else {
                let lbl = self.fresh_lbl("msetl");
                let cnt = longs - 1;
                if cnt <= 127 {
                    let _ = writeln!(self.asm, "    moveq #{cnt}, d0");
                } else {
                    let _ = writeln!(self.asm, "    move.w #${cnt:04X}, d0");
                }
                let _ = writeln!(self.asm, "{lbl}:\n    move.l d1, (a0)+\n    dbra d0, {lbl}");
            }
            if (len & 2) != 0 {
                let _ = writeln!(self.asm, "    move.w d1, (a0)+");
            }
            if (len & 1) != 0 {
                let _ = writeln!(self.asm, "    move.b d1, (a0)+");
            }
            return;
        }
        if len <= 4 {
            if is_zero {
                for _ in 0..len {
                    let _ = writeln!(self.asm, "    clr.b (a0)+");
                }
            } else {
                let v_ea = self.val_ea(fid, val);
                let _ = writeln!(self.asm, "    move.b {v_ea}, d1");
                for _ in 0..len {
                    let _ = writeln!(self.asm, "    move.b d1, (a0)+");
                }
            }
        } else {
            let lbl = self.fresh_lbl("mset");
            let cnt = len - 1;
            if !is_zero {
                let v_ea = self.val_ea(fid, val);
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
