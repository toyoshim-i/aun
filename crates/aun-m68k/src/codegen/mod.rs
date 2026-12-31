//! Motorola 68000 (`m68k`) code generator lowering `aun-ir` to big-endian 68000 assembly
//! and linking via `aun-m68k::asm` + `aun-link`.

mod add_carry;
mod arith;
mod bit_mask;
mod index_fold;
mod inline_labels;
mod jump_table;
mod mem;
mod pointer_slots;
mod regalloc;
mod rotate;
mod runtime;
mod shrink_wrap;
mod static_addr;

use crate::asm::assemble_m68k;
use crate::layout::{GlobalLoc, LayoutM68k, compute_layout, type_size};
use crate::{CompileOptions, M68kOutput};
use aun_ir::codegen_util::is_signed_ty;
use aun_ir::*;
use std::fmt::Write;

pub(super) fn sanitize_sym(name: &str) -> String {
    name.replace("::", "__")
}

pub(super) fn fn_label(program: &IrProgram, fid: u32) -> String {
    let f = &program.functions[fid as usize];
    if f.name == "main" {
        "main".to_string()
    } else if let Some(ref exp) = f.export_name {
        exp.clone()
    } else {
        format!("__fn_{}", sanitize_sym(&f.name))
    }
}

pub(super) fn sz_suf(sz: u16) -> &'static str {
    match sz {
        1 => "b",
        2 => "w",
        _ => "l",
    }
}

#[derive(Debug, Clone, Copy)]
pub(super) enum IndirectArgLoc {
    Reg(&'static str),
    Stack { off: u32, size: u16 },
}

pub(super) fn assign_indirect_param_locs(
    program: &IrProgram,
    param_tys: &[IrType],
) -> (Vec<IndirectArgLoc>, u32) {
    const ARG_REGS: [&str; 3] = ["d0", "d1", "d2"];
    let mut locs = Vec::with_capacity(param_tys.len());
    let mut next_reg = 0usize;
    let mut stack_off = 0u32;
    for pty in param_tys {
        let sz = type_size(program, pty);
        if matches!(sz, 1 | 2 | 4) && next_reg < ARG_REGS.len() {
            locs.push(IndirectArgLoc::Reg(ARG_REGS[next_reg]));
            next_reg += 1;
        } else {
            let padded = u32::from(sz.max(2)).div_ceil(2) * 2;
            locs.push(IndirectArgLoc::Stack {
                off: stack_off,
                size: sz,
            });
            stack_off += padded;
        }
    }
    (locs, stack_off)
}

pub(super) fn fn_needs_indirect_thunk(program: &IrProgram, layout: &LayoutM68k, fid: u32) -> bool {
    let f = &program.functions[fid as usize];
    if f.param_count == 0
        || !layout.addr_taken_fns.contains(&(fid as usize))
        || layout.rte_isrs.contains(&(fid as usize))
        || f.interrupt_source.is_some()
    {
        return false;
    }
    let param_tys: Vec<IrType> = (0..f.param_count).map(|i| f.locals[i].ty.clone()).collect();
    let (_, stack_bytes) = assign_indirect_param_locs(program, &param_tys);
    stack_bytes > 0
}

pub(super) type PhiCopyMap = aun_ir::codegen_util::PhiCopyMap;

#[derive(Debug, Default, Clone, Copy)]
pub(super) struct RuntimeNeeds {
    pub(super) mul32: bool,
    pub(super) udiv32: bool,
    pub(super) sdiv32: bool,
    pub(super) mulhi_u32: bool,
    pub(super) mulhi_s32: bool,
}

impl RuntimeNeeds {
    pub(super) fn merge(&mut self, other: Self) {
        self.mul32 |= other.mul32;
        self.udiv32 |= other.udiv32;
        self.sdiv32 |= other.sdiv32;
        self.mulhi_u32 |= other.mulhi_u32;
        self.mulhi_s32 |= other.mulhi_s32;
    }
}

pub(super) struct Codegen<'a> {
    pub(super) program: &'a IrProgram,
    pub(super) layout: &'a LayoutM68k,
    pub(super) even_params: &'a mem::ProgramEvenParams,
    pub(super) opts: &'a CompileOptions,
    pub(super) asm: String,
    pub(super) fn_jump_tables: String,
    fn_tables: Vec<jump_table::JumpTable>,
    pub(super) lbl_counter: u32,
    pub(super) lbl_scope: Option<u32>,
    carry_steps: aun_ir::add_carry::Steps,
    pub(super) fn_consts: std::collections::HashMap<ValueId, (u64, u16)>,
    pub(super) elided_consts: std::collections::HashSet<ValueId>,
    pub(super) fn_val_signed: std::collections::HashMap<ValueId, bool>,
    pub(super) fn_even_ptrs: std::collections::HashSet<ValueId>,
    pub(super) fn_bit_numbers: std::collections::HashSet<ValueId>,
    pub(super) fn_val_regs: std::collections::HashMap<ValueId, &'static str>,
    pub(super) fn_remat_addrs: std::collections::HashMap<ValueId, regalloc::RematAddr>,
    pub(super) zext_reg_bits: std::collections::HashMap<ValueId, u8>,
    pub(super) zero_copy_load_vals: std::collections::HashSet<ValueId>,
    pub(super) fn_imm_ref_slots: std::collections::HashMap<ValueId, SlotId>,
    pub(super) cur_folded_fields: std::collections::HashMap<ValueId, (ValueId, i16)>,
    pub(super) cur_folded_index_addrs:
        std::collections::HashMap<ValueId, index_fold::FoldedIndexAddr>,
    pub(super) bb_val_regs: std::collections::HashMap<ValueId, &'static str>,
    pub(super) bb_dst_regs: std::collections::HashMap<ValueId, &'static str>,
    pub(super) runtime_needs: RuntimeNeeds,
    pub(super) cur_slot_regs: std::collections::HashMap<SlotId, &'static str>,
    pub(super) cur_saved_regs: Vec<&'static str>,
}

impl<'a> Codegen<'a> {
    fn new(
        program: &'a aun_ir::pipeline::PreparedIr,
        layout: &'a LayoutM68k,
        even_params: &'a mem::ProgramEvenParams,
        opts: &'a CompileOptions,
    ) -> Self {
        Self::new_raw(program.as_program(), layout, even_params, opts, None)
    }

    fn new_raw(
        program: &'a IrProgram,
        layout: &'a LayoutM68k,
        even_params: &'a mem::ProgramEvenParams,
        opts: &'a CompileOptions,
        lbl_scope: Option<u32>,
    ) -> Self {
        Self {
            program,
            layout,
            even_params,
            opts,
            asm: String::new(),
            fn_jump_tables: String::new(),
            fn_tables: Vec::new(),
            lbl_counter: 0,
            lbl_scope,
            carry_steps: Default::default(),
            fn_consts: std::collections::HashMap::new(),
            elided_consts: std::collections::HashSet::new(),
            fn_val_signed: std::collections::HashMap::new(),
            fn_even_ptrs: std::collections::HashSet::new(),
            fn_bit_numbers: std::collections::HashSet::new(),
            fn_val_regs: std::collections::HashMap::new(),
            fn_remat_addrs: std::collections::HashMap::new(),
            zext_reg_bits: std::collections::HashMap::new(),
            zero_copy_load_vals: std::collections::HashSet::new(),
            fn_imm_ref_slots: std::collections::HashMap::new(),
            cur_folded_fields: std::collections::HashMap::new(),
            cur_folded_index_addrs: std::collections::HashMap::new(),
            bb_val_regs: std::collections::HashMap::new(),
            bb_dst_regs: std::collections::HashMap::new(),
            runtime_needs: RuntimeNeeds::default(),
            cur_slot_regs: std::collections::HashMap::new(),
            cur_saved_regs: Vec::new(),
        }
    }

    pub(super) fn fresh_lbl(&mut self, prefix: &str) -> String {
        let id = self.lbl_counter;
        self.lbl_counter += 1;
        match self.lbl_scope {
            Some(fid) => format!("__{prefix}_f{fid}_{id}"),
            None => format!("__{prefix}_{id}"),
        }
    }

    pub(super) fn val_addr(&self, fid: u32, v: ValueId) -> u32 {
        debug_assert!(
            !self.elided_consts.contains(&v),
            "aun-m68k: attempted to read RAM slot of elided constant v{v} in fn {fid}"
        );
        debug_assert!(
            !self.cur_folded_fields.contains_key(&v),
            "aun-m68k: attempted to read RAM slot of folded FieldAddr v{v} in fn {fid}"
        );
        self.layout.val_addrs[&(fid, v)]
    }

    pub(super) fn val_size(&self, fid: u32, v: ValueId) -> u16 {
        self.layout.val_sizes.get(&(fid, v)).copied().unwrap_or(1)
    }

    pub(super) fn slot_addr(&self, fid: u32, slot: SlotId) -> u32 {
        self.layout.slot_addrs[fid as usize][slot as usize]
    }

    pub(super) fn fmt_bss_ea(&self, off: u32) -> String {
        if let Some(disp) = self.bss_a5_disp(off) {
            if disp == 0 {
                "(a5)".to_string()
            } else {
                format!("{disp}(a5)")
            }
        } else if self.layout.x68k_exec {
            if off == 0 {
                "__aun_bss_base".to_string()
            } else {
                format!("__aun_bss_base+${off:08X}")
            }
        } else {
            format!("${off:08X}.L")
        }
    }

    pub(super) fn val_reg(&self, v: ValueId) -> Option<&'static str> {
        self.fn_val_regs
            .get(&v)
            .or_else(|| self.bb_val_regs.get(&v))
            .copied()
    }

    pub(super) fn dst_reg(&self, v: ValueId) -> Option<&'static str> {
        self.fn_val_regs
            .get(&v)
            .or_else(|| self.bb_dst_regs.get(&v))
            .copied()
    }

    pub(super) fn val_ea(&self, fid: u32, v: ValueId) -> String {
        if let Some(&(c, _)) = self.fn_consts.get(&v) {
            format!("#${:08X}", c as u32)
        } else if let Some(r) = self.val_reg(v) {
            r.to_string()
        } else {
            self.fmt_bss_ea(self.val_addr(fid, v))
        }
    }

    pub(super) fn dst_ea(&self, fid: u32, dst: ValueId) -> String {
        if let Some(r) = self.dst_reg(dst) {
            r.to_string()
        } else {
            self.fmt_bss_ea(self.val_addr(fid, dst))
        }
    }

    pub(super) fn addr_in_areg(&self, v: ValueId) -> Option<&'static str> {
        self.val_reg(v).filter(|r| r.starts_with('a'))
    }

    pub(super) fn emit_store_val_from_reg(&mut self, reg: &str, fid: u32, dst: ValueId, sz: u16) {
        if let Some(dst_r) = self.dst_reg(dst) {
            if dst_r.starts_with('a') {
                if reg != dst_r {
                    let _ = writeln!(self.asm, "    movea.l {reg}, {dst_r}");
                }
            } else if reg != dst_r {
                let sf = sz_suf(sz);
                let _ = writeln!(self.asm, "    move.{sf} {reg}, {dst_r}");
            }
        } else {
            let d_addr = self.val_addr(fid, dst);
            self.emit_store_reg(reg, d_addr, sz);
        }
    }

    pub(super) fn emit_copy_val_to_dst(&mut self, fid: u32, dst: ValueId, src_v: ValueId, n: u16) {
        if let Some(dst_r) = self.dst_reg(dst) {
            self.emit_load_val_reg(dst_r, fid, src_v, n, false);
        } else {
            let d_addr = self.val_addr(fid, dst);
            self.emit_copy_val_to_addr(d_addr, fid, src_v, n);
        }
    }

    pub(super) fn emit_load_val_reg(
        &mut self,
        reg: &str,
        fid: u32,
        v: ValueId,
        sz: u16,
        signed: bool,
    ) {
        if let Some(&(c, _)) = self.fn_consts.get(&v) {
            let v32 = match (sz, signed) {
                (1, true) => i32::from(c as u8 as i8) as u32,
                (1, false) => (c & 0xFF) as u32,
                (2, true) => i32::from(c as u16 as i16) as u32,
                (2, false) => (c & 0xFFFF) as u32,
                _ => c as u32,
            };
            if reg.starts_with('a') || reg.starts_with('A') {
                let _ = writeln!(self.asm, "    movea.l #${v32:08X}, {reg}");
            } else {
                self.emit_load_imm32(reg, v32);
            }
            return;
        }
        if let Some(src_r) = self.val_reg(v) {
            if reg.starts_with('a') || reg.starts_with('A') {
                if reg != src_r {
                    if sz == 2 {
                        let _ = writeln!(self.asm, "    movea.w {src_r}, {reg}");
                    } else {
                        let _ = writeln!(self.asm, "    movea.l {src_r}, {reg}");
                    }
                }
                return;
            }
            let zext_ok = !signed
                && self
                    .zext_reg_bits
                    .get(&v)
                    .is_some_and(|&zb| zb <= (sz * 8) as u8);
            match sz {
                1 => {
                    if signed {
                        if reg != src_r {
                            let _ = writeln!(self.asm, "    move.b {src_r}, {reg}");
                        }
                        let _ = writeln!(self.asm, "    ext.w {reg}\n    ext.l {reg}");
                    } else if zext_ok {
                        if reg != src_r {
                            let _ = writeln!(self.asm, "    move.l {src_r}, {reg}");
                        }
                    } else if reg != src_r {
                        let _ =
                            writeln!(self.asm, "    moveq #0, {reg}\n    move.b {src_r}, {reg}");
                    } else {
                        let _ = writeln!(self.asm, "    andi.l #$000000FF, {reg}");
                    }
                }
                2 => {
                    if signed {
                        if reg != src_r {
                            let _ = writeln!(self.asm, "    move.w {src_r}, {reg}");
                        }
                        let _ = writeln!(self.asm, "    ext.l {reg}");
                    } else if zext_ok {
                        if reg != src_r {
                            let _ = writeln!(self.asm, "    move.l {src_r}, {reg}");
                        }
                    } else if reg != src_r {
                        let _ =
                            writeln!(self.asm, "    moveq #0, {reg}\n    move.w {src_r}, {reg}");
                    } else {
                        let _ = writeln!(self.asm, "    andi.l #$0000FFFF, {reg}");
                    }
                }
                _ => {
                    if reg != src_r {
                        let _ = writeln!(self.asm, "    move.l {src_r}, {reg}");
                    }
                }
            }
            return;
        }
        if let Some(&ra) = self.fn_remat_addrs.get(&v) {
            self.emit_remat_addr(reg, fid, ra);
            return;
        }
        if let Some(&(base, disp)) = self.cur_folded_fields.get(&v) {
            self.emit_materialize_folded_field(reg, fid, base, disp);
            return;
        }
        let v_sz = self.val_size(fid, v);
        let be_off = u32::from(v_sz.saturating_sub(sz));
        let addr = self.val_addr(fid, v) + be_off;
        self.emit_load_reg(reg, addr, sz, signed);
    }

    pub(super) fn emit_copy_val_to_addr(&mut self, dst: u32, fid: u32, src_v: ValueId, n: u16) {
        if n == 0 {
            return;
        }
        if let Some(&(c, _)) = self.fn_consts.get(&src_v)
            && matches!(n, 1 | 2 | 4)
        {
            let masked = (c as u32)
                & match n {
                    1 => 0xFF,
                    2 => 0xFFFF,
                    _ => 0xFFFF_FFFF,
                };
            if n == 1 || (dst & 1) == 0 {
                let s = sz_suf(n);
                let d_ea = self.fmt_bss_ea(dst);
                if masked == 0 {
                    let _ = writeln!(self.asm, "    clr.{s} {d_ea}");
                } else {
                    let _ = writeln!(self.asm, "    move.{s} #${masked:08X}, {d_ea}");
                }
            } else {
                // Big-endian byte stores for odd-aligned 2/4-byte destinations.
                let be = masked.to_be_bytes();
                let start = 4 - usize::from(n);
                for (i, &b) in be[start..].iter().enumerate() {
                    let d_ea = self.fmt_bss_ea(dst + i as u32);
                    if b == 0 {
                        let _ = writeln!(self.asm, "    clr.b {d_ea}");
                    } else {
                        let _ = writeln!(self.asm, "    move.b #${b:02X}, {d_ea}");
                    }
                }
            }
            return;
        }
        if let Some(src_r) = self.val_reg(src_v) {
            self.emit_store_reg(src_r, dst, n);
            return;
        }
        if let Some(&ra) = self.fn_remat_addrs.get(&src_v) {
            self.emit_remat_addr("a0", fid, ra);
            self.emit_store_reg("a0", dst, n);
            return;
        }
        if let Some(&(base, disp)) = self.cur_folded_fields.get(&src_v) {
            self.emit_materialize_folded_field("a0", fid, base, disp);
            self.emit_store_reg("a0", dst, n);
            return;
        }
        let src = self.val_addr(fid, src_v);
        self.emit_copy_bytes(dst, src, n);
    }

    pub(super) fn fmt_bss_imm(&self, off: u32) -> String {
        if self.layout.x68k_exec {
            if off == 0 {
                "#__aun_bss_base".to_string()
            } else {
                format!("#__aun_bss_base+${off:08X}")
            }
        } else {
            format!("#${off:08X}")
        }
    }

    pub(super) fn emit_copy_bytes(&mut self, dst: u32, src: u32, n: u16) {
        if dst == src || n == 0 {
            return;
        }
        // Only widen disjoint frame copies. Preserve forward byte order on overlap.
        let wide = dst.abs_diff(src) >= u32::from(n);
        let mut i = 0;
        while i < u32::from(n) {
            let left = u32::from(n) - i;
            let width = if wide && ((src + i) | (dst + i)) & 1 == 0 && left >= 2 {
                if left >= 4 { 4 } else { 2 }
            } else {
                1
            };
            let s_ea = self.fmt_bss_ea(src + i);
            let d_ea = self.fmt_bss_ea(dst + i);
            let _ = writeln!(self.asm, "    move.{} {s_ea}, {d_ea}", sz_suf(width));
            i += u32::from(width);
        }
    }

    pub(super) fn emit_load_reg(&mut self, reg: &str, addr: u32, sz: u16, signed: bool) {
        let ea = self.fmt_bss_ea(addr);
        if reg.starts_with('a') || reg.starts_with('A') {
            if sz == 2 {
                let _ = writeln!(self.asm, "    movea.w {ea}, {reg}");
            } else {
                let _ = writeln!(self.asm, "    movea.l {ea}, {reg}");
            }
            return;
        }
        match sz {
            1 => {
                if signed {
                    let _ = writeln!(
                        self.asm,
                        "    move.b {ea}, {reg}\n    ext.w {reg}\n    ext.l {reg}"
                    );
                } else {
                    let _ = writeln!(self.asm, "    moveq #0, {reg}\n    move.b {ea}, {reg}");
                }
            }
            2 => {
                if signed {
                    let _ = writeln!(self.asm, "    move.w {ea}, {reg}\n    ext.l {reg}");
                } else {
                    let _ = writeln!(self.asm, "    moveq #0, {reg}\n    move.w {ea}, {reg}");
                }
            }
            _ => {
                let _ = writeln!(self.asm, "    move.l {ea}, {reg}");
            }
        }
    }

    pub(super) fn emit_store_reg(&mut self, reg: &str, addr: u32, sz: u16) {
        let s = sz_suf(sz);
        let ea = self.fmt_bss_ea(addr);
        let _ = writeln!(self.asm, "    move.{s} {reg}, {ea}");
    }

    pub(super) fn emit_load_ptr(&mut self, reg: &str, fid: u32, v: ValueId) {
        if let Some(&(c, _)) = self.fn_consts.get(&v) {
            let v32 = c as u32;
            if reg.starts_with('a') {
                let _ = writeln!(self.asm, "    movea.l #${v32:08X}, {reg}");
            } else {
                self.emit_load_imm32(reg, v32);
            }
            return;
        }
        if let Some(src_r) = self.val_reg(v) {
            if self.val_size(fid, v) == 2 {
                let hi = self.layout.ram_start & 0xFFFF_0000;
                let _ = writeln!(
                    self.asm,
                    "    move.l #${hi:08X}, d0\n    move.w {src_r}, d0"
                );
                if reg != "d0" {
                    let _ = writeln!(self.asm, "    movea.l d0, {reg}");
                }
            } else if reg.starts_with('a') {
                if reg != src_r {
                    let _ = writeln!(self.asm, "    movea.l {src_r}, {reg}");
                }
            } else if reg != src_r {
                let _ = writeln!(self.asm, "    move.l {src_r}, {reg}");
            }
            return;
        }
        if let Some(&ra) = self.fn_remat_addrs.get(&v) {
            self.emit_remat_addr(reg, fid, ra);
            return;
        }
        if let Some(&(base, disp)) = self.cur_folded_fields.get(&v) {
            self.emit_materialize_folded_field(reg, fid, base, disp);
            return;
        }
        let p = self.val_addr(fid, v);
        let p_ea = self.fmt_bss_ea(p);
        if self.val_size(fid, v) == 2 {
            let hi = self.layout.ram_start & 0xFFFF_0000;
            let _ = writeln!(self.asm, "    move.l #${hi:08X}, d0\n    move.w {p_ea}, d0");
            if reg != "d0" {
                let _ = writeln!(self.asm, "    movea.l d0, {reg}");
            }
        } else if reg.starts_with('a') {
            let _ = writeln!(self.asm, "    movea.l {p_ea}, {reg}");
        } else {
            let _ = writeln!(self.asm, "    move.l {p_ea}, {reg}");
        }
    }

    pub(super) fn emit_load_imm32(&mut self, dn: &str, val: u32) {
        let s = val as i32;
        if (-128..=127).contains(&s) {
            let _ = writeln!(self.asm, "    moveq #{s}, {dn}");
        } else {
            let _ = writeln!(self.asm, "    move.l #${val:08X}, {dn}");
        }
    }

    pub(super) fn emit_scale_u16_d0(&mut self, elem_size: u16) {
        if elem_size <= 1 {
            return;
        }
        if elem_size.is_power_of_two() {
            let sh = elem_size.trailing_zeros() as u8;
            if sh == 1 {
                let _ = writeln!(self.asm, "    add.l d0, d0");
            } else {
                self.emit_shift_reg_l("d0", "lsl", sh);
            }
        } else {
            let _ = writeln!(self.asm, "    mulu.w #${elem_size:04X}, d0");
        }
    }

    pub(super) fn emit_copy_ptr_to_ptr(
        &mut self,
        src_reg: &str,
        dst_reg: &str,
        len: u16,
        cnt_reg: &str,
    ) {
        if len == 0 {
            return;
        }
        if len <= 8 {
            for _ in 0..len {
                let _ = writeln!(self.asm, "    move.b ({src_reg})+, ({dst_reg})+");
            }
        } else {
            let lbl = self.fresh_lbl("cpb");
            let _ = writeln!(
                self.asm,
                "    move.w #${:04X}, {cnt_reg}\n{lbl}:\n    move.b ({src_reg})+, ({dst_reg})+\n    dbra {cnt_reg}, {lbl}",
                len - 1
            );
        }
    }

    fn emit_program(&mut self) -> Result<(), String> {
        if self.layout.x68k_exec {
            return self.emit_x68k_program();
        }
        let _ = writeln!(self.asm, "; Generated by Aun Motorola 68000 (m68k) backend");

        // 68000 vector table at $000000..=$0000FF (64 longwords).
        let _ = writeln!(self.asm, "    .org $000000");
        let _ = writeln!(self.asm, "    .long ${:08X}", self.layout.stack_top);
        let _ = writeln!(self.asm, "    .long __aun_start");
        for _ in 2..25 {
            let _ = writeln!(self.asm, "    .long __aun_exc_default");
        }
        for lvl in 1..=7 {
            let _ = writeln!(self.asm, "    .long __aun_irq{lvl}");
        }
        for _ in 32..64 {
            let _ = writeln!(self.asm, "    .long __aun_exc_default");
        }

        // Start code at >= $000200 so $000000..$0001FF holds vectors (+ optional SEGA header).
        let start_org = self.layout.code_origin.max(0x0000_0200);
        let _ = writeln!(self.asm, "    .org ${start_org:06X}");
        let _ = writeln!(self.asm, "__aun_start:");
        let _ = writeln!(self.asm, "    ori.w #$0700, sr");
        let _ = writeln!(self.asm, "    movea.l #${:08X}, sp", self.layout.stack_top);

        // Zero user Work RAM (ram_start..ram_used_end).
        if self.layout.ram_used_end > self.layout.ram_start {
            let ram_len = self.layout.ram_used_end - self.layout.ram_start;
            let lbl = self.fresh_lbl("ramclr");
            let _ = writeln!(self.asm, "    lea ${:08X}.L, a0", self.layout.ram_start);
            if ram_len <= 65536 {
                let cnt = (ram_len - 1) as u16;
                if cnt <= 127 {
                    let _ = writeln!(self.asm, "    moveq #{cnt}, d0");
                } else {
                    let _ = writeln!(self.asm, "    move.w #${cnt:04X}, d0");
                }
                let _ = writeln!(self.asm, "{lbl}:\n    clr.b (a0)+\n    dbra d0, {lbl}");
            } else {
                let _ = writeln!(self.asm, "    move.l #${ram_len:08X}, d0");
                let _ = writeln!(
                    self.asm,
                    "{lbl}:\n    clr.b (a0)+\n    subq.l #1, d0\n    bne {lbl}"
                );
            }
        }

        // Copy non-zero static initializers from ROM.
        for (idx, init) in self.layout.ram_inits.iter().enumerate() {
            let lbl = format!("__aun_init_{idx}");
            let copy_lbl = self.fresh_lbl("initcp");
            let len = init.bytes.len() as u32;
            let _ = writeln!(self.asm, "    lea {lbl}, a0");
            let _ = writeln!(self.asm, "    lea ${:08X}.L, a1", init.addr);
            if len <= 65536 {
                let cnt = (len - 1) as u16;
                if cnt <= 127 {
                    let _ = writeln!(self.asm, "    moveq #{cnt}, d0");
                } else {
                    let _ = writeln!(self.asm, "    move.w #${cnt:04X}, d0");
                }
                let _ = writeln!(
                    self.asm,
                    "{copy_lbl}:\n    move.b (a0)+, (a1)+\n    dbra d0, {copy_lbl}"
                );
            } else {
                let _ = writeln!(self.asm, "    move.l #${len:08X}, d0");
                let _ = writeln!(
                    self.asm,
                    "{copy_lbl}:\n    move.b (a0)+, (a1)+\n    subq.l #1, d0\n    bne {copy_lbl}"
                );
            }
        }

        self.emit_load_a5_base();
        if self.program.functions.iter().any(|f| f.name == "main") {
            let _ = writeln!(self.asm, "    jsr main");
        }
        let _ = writeln!(self.asm, "__aun_halt:");
        let _ = writeln!(self.asm, "    bra __aun_halt");

        // Emit all functions in parallel, preserving canonical function order.
        let fids: Vec<u32> = (0..self.program.functions.len())
            .filter(|&fid| !self.program.functions[fid].blocks.is_empty())
            .map(|fid| fid as u32)
            .collect();
        let _t_cg =
            aun_ir::timings::phase_detail("m68k::codegen", || format!("{} fns", fids.len()));
        let program = self.program;
        let layout = self.layout;
        let even_params = self.even_params;
        let opts = self.opts;
        let parts: Vec<Result<(String, RuntimeNeeds), String>> =
            aun_ir::parallel::par_map_indexed(&fids, |_, &fid| {
                let mut local = Codegen::new_raw(program, layout, even_params, opts, Some(fid));
                local.emit_function(fid)?;
                Ok((local.asm, local.runtime_needs))
            });
        for part in parts {
            let (code, needs) = part?;
            self.asm.push_str(&code);
            self.runtime_needs.merge(needs);
        }
        self.emit_runtime_helpers();

        // Default exception + Level 1..7 autovector IRQ wrappers.
        let _ = writeln!(self.asm, "__aun_exc_default:\n    rte");
        for lvl in 1..=7 {
            let label = format!("__aun_irq{lvl}");
            let _ = writeln!(self.asm, "{label}:");
            if let Some(fid) = self.layout.irq_levels[lvl - 1] {
                let target = fn_label(self.program, fid as u32);
                let _ = writeln!(self.asm, "    movem.l d0-d7/a0-a6, -(sp)");
                self.emit_load_a5_base();
                let _ = writeln!(self.asm, "    jsr {target}");
                let _ = writeln!(self.asm, "    movem.l (sp)+, d0-d7/a0-a6");
            }
            let _ = writeln!(self.asm, "    rte");
        }

        // Emit ROM constant tables (even-aligned, big-endian).
        for (idx, g) in self.program.globals.iter().enumerate() {
            if matches!(self.layout.global_locs.get(&idx), Some(GlobalLoc::Rom(_))) {
                let _ = writeln!(self.asm, "    .align 2");
                let _ = writeln!(self.asm, "__aun_rom_g{idx}:");
                let bytes = self
                    .layout
                    .rom_inits
                    .get(&idx)
                    .map(Vec::as_slice)
                    .unwrap_or(&g.init);
                self.emit_byte_table(bytes);
            }
        }
        for (idx, init) in self.layout.ram_inits.iter().enumerate() {
            let _ = writeln!(self.asm, "    .align 2");
            let _ = writeln!(self.asm, "__aun_init_{idx}:");
            self.emit_byte_table(&init.bytes);
        }

        Ok(())
    }

    fn emit_x68k_program(&mut self) -> Result<(), String> {
        let _ = writeln!(
            self.asm,
            "; Generated by Aun Motorola 68000 (m68k) backend — Sharp X68000 / Human68k .X"
        );
        let _ = writeln!(self.asm, "__aun_start:");
        // Zero .bss explicitly using a5/d0 so a0..a4 (Human68k MCB/cmdline/env/base) stay intact
        // and execution is deterministic even under minimal loaders/emulators.
        if self.layout.bss_size > 0 {
            let bss_longs = self.layout.bss_size / 4;
            let clr_lbl = self.fresh_lbl("bssclr");
            let _ = writeln!(self.asm, "    lea __aun_bss_base, a5");
            if bss_longs <= 65536 {
                let cnt = (bss_longs - 1) as u16;
                if cnt <= 127 {
                    let _ = writeln!(self.asm, "    moveq #{cnt}, d0");
                } else {
                    let _ = writeln!(self.asm, "    move.w #${cnt:04X}, d0");
                }
                let _ = writeln!(
                    self.asm,
                    "{clr_lbl}:\n    clr.l (a5)+\n    dbra d0, {clr_lbl}"
                );
            } else {
                let _ = writeln!(self.asm, "    move.l #${bss_longs:08X}, d0");
                let _ = writeln!(
                    self.asm,
                    "{clr_lbl}:\n    clr.l (a5)+\n    subq.l #1, d0\n    bne {clr_lbl}"
                );
            }
        }

        self.emit_load_a5_base();
        if let Some(main_f) = self.program.functions.iter().find(|f| f.name == "main") {
            let _ = writeln!(self.asm, "    bsr main");
            let ret_sz = type_size(self.program, &main_f.ret_ty);
            if matches!(ret_sz, 1 | 2 | 4) {
                // Human68k DOS _EXIT2 ($FF4C) exits with 16-bit status code on stack.
                let _ = writeln!(self.asm, "    move.w d0, -(sp)");
                let _ = writeln!(self.asm, "    .word $FF4C");
            } else {
                // Human68k DOS _EXIT ($FF00) exits cleanly with status 0.
                let _ = writeln!(self.asm, "    .word $FF00");
            }
        } else {
            let _ = writeln!(self.asm, "    .word $FF00");
        }
        // Panic / assert failure exits cleanly to Human68k with non-zero status code 1.
        let _ = writeln!(self.asm, "__aun_halt:");
        let _ = writeln!(self.asm, "    move.w #$0001, -(sp)");
        let _ = writeln!(self.asm, "    .word $FF4C");

        let fids: Vec<u32> = (0..self.program.functions.len())
            .filter(|&fid| !self.program.functions[fid].blocks.is_empty())
            .map(|fid| fid as u32)
            .collect();
        let _t_cg =
            aun_ir::timings::phase_detail("m68k::codegen", || format!("{} fns", fids.len()));
        let program = self.program;
        let layout = self.layout;
        let even_params = self.even_params;
        let opts = self.opts;
        let parts: Vec<Result<(String, RuntimeNeeds), String>> =
            aun_ir::parallel::par_map_indexed(&fids, |_, &fid| {
                let mut local = Codegen::new_raw(program, layout, even_params, opts, Some(fid));
                local.emit_function(fid)?;
                Ok((local.asm, local.runtime_needs))
            });
        for part in parts {
            let (code, needs) = part?;
            self.asm.push_str(&code);
            self.runtime_needs.merge(needs);
        }
        self.emit_runtime_helpers();

        // Emit ROM constant tables inside `.text` (even-aligned, big-endian).
        for (idx, g) in self.program.globals.iter().enumerate() {
            if matches!(self.layout.global_locs.get(&idx), Some(GlobalLoc::Rom(_))) {
                let _ = writeln!(self.asm, "    .align 2");
                let _ = writeln!(self.asm, "__aun_rom_g{idx}:");
                let bytes = self
                    .layout
                    .rom_inits
                    .get(&idx)
                    .map(Vec::as_slice)
                    .unwrap_or(&g.init);
                self.emit_byte_table(bytes);
            }
        }
        let _ = writeln!(self.asm, "    .align 2");
        let _ = writeln!(self.asm, "__aun_text_end:");
        let _ = writeln!(self.asm, "__aun_data_base:");
        if !self.layout.data_bytes.is_empty() {
            self.emit_byte_table(&self.layout.data_bytes);
        }
        let _ = writeln!(self.asm, "    .align 2");
        let _ = writeln!(self.asm, "__aun_data_end:");
        // `.bss` starts immediately after `.data` in memory; Human68k allocates `bss_size`
        // bytes here without storing zero bytes in the `.X` file.
        let _ = writeln!(self.asm, "__aun_bss_base:");
        Ok(())
    }

    fn emit_byte_table(&mut self, bytes: &[u8]) {
        if bytes.is_empty() {
            let _ = writeln!(self.asm, "    .byte $00");
            return;
        }
        for chunk in bytes.chunks(16) {
            let _ = write!(self.asm, "    .byte ");
            for (i, b) in chunk.iter().enumerate() {
                if i > 0 {
                    let _ = write!(self.asm, ", ");
                }
                let _ = write!(self.asm, "${b:02X}");
            }
            let _ = writeln!(self.asm);
        }
    }

    fn emit_function(&mut self, fid: u32) -> Result<(), String> {
        let f = &self.program.functions[fid as usize];
        let lbl = fn_label(self.program, fid);
        let param_tys: Vec<IrType> = (0..f.param_count).map(|i| f.locals[i].ty.clone()).collect();
        let (param_locs, _) = assign_indirect_param_locs(self.program, &param_tys);
        let _ = writeln!(self.asm, "    .align 2");
        if fn_needs_indirect_thunk(self.program, self.layout, fid) {
            let _ = writeln!(self.asm, "__ind_{lbl}:");
            // Register-passed args (`d0..d2`) are already in place for `{lbl}`; only copy
            // stack-passed arguments from 4+off(sp) (above the 4-byte JSR return PC) into their
            // Uchiguri slots. Preserve `d0` around large (>16B) dbra-loop copies.
            let has_d0_param = param_locs
                .iter()
                .any(|l| matches!(l, IndirectArgLoc::Reg("d0")));
            let needs_d0_save = has_d0_param
                && param_locs
                    .iter()
                    .any(|l| matches!(l, IndirectArgLoc::Stack { size, .. } if *size > 16));
            if needs_d0_save {
                let _ = writeln!(self.asm, "    move.l d0, -(sp)");
            }
            let sp_bias = if needs_d0_save { 8 } else { 4 };
            for (i, loc) in param_locs.iter().enumerate() {
                if let IndirectArgLoc::Stack { off, size } = *loc
                    && size > 0
                {
                    let slot_a = self.slot_addr(fid, i as SlotId);
                    let sp_off = sp_bias + off;
                    let dst_ea = self.fmt_bss_ea(slot_a);
                    if sp_off <= 32767 {
                        let _ = writeln!(self.asm, "    lea {sp_off}(sp), a0");
                    } else {
                        let _ = writeln!(
                            self.asm,
                            "    movea.l sp, a0\n    adda.l #${sp_off:08X}, a0"
                        );
                    }
                    let _ = writeln!(self.asm, "    lea {dst_ea}, a1");
                    self.emit_copy_ptr_to_ptr("a0", "a1", size, "d0");
                }
            }
            if needs_d0_save {
                let _ = writeln!(self.asm, "    move.l (sp)+, d0");
            }
        }
        let fn_start = self.asm.len();
        let _ = writeln!(self.asm, "{lbl}:");
        let (frame, size) = self.layout.fn_frames[fid as usize];
        let range = (size > 0)
            .then(|| {
                Some((
                    self.bss_a5_disp(frame)?,
                    self.bss_a5_disp(frame + size - 1)?,
                ))
            })
            .flatten();
        let _ = writeln!(self.asm, "{}", crate::peephole::frame_marker(range));

        // Prepare function-wide analyses (constants, even pointers, uses, FieldAddr chains)
        // before cross-block register allocation so callee-saved `a6`/`a4` can pin hot base
        // pointers (e.g. `&mut self`) and exclude those slots from `d3..d7` (#993).
        let phi_copies: PhiCopyMap = aun_ir::codegen_util::collect_phi_copies(self.program, f);
        self.carry_steps = aun_ir::add_carry::Steps::collect(f);
        self.fn_consts = mem::collect_m68k_fn_consts(self.program, f);
        self.fn_bit_numbers = bit_mask::bit_numbers(f, &self.fn_consts);
        self.elided_consts.clear();
        self.fn_val_regs.clear();
        self.fn_remat_addrs.clear();
        self.zext_reg_bits.clear();
        self.zero_copy_load_vals.clear();
        self.fn_imm_ref_slots.clear();
        self.cur_folded_fields.clear();
        self.cur_folded_index_addrs.clear();
        self.fn_even_ptrs = self.compute_even_ptrs(fid);
        self.fn_val_signed.clear();
        for bb in &f.blocks {
            for inst in &bb.insts {
                match inst {
                    IrInst::ConstInt { dst, ty, .. }
                    | IrInst::LoadLocal { dst, ty, .. }
                    | IrInst::LoadPtr { dst, ty, .. }
                    | IrInst::BinOp { dst, ty, .. }
                    | IrInst::UnOp { dst, ty, .. }
                    | IrInst::Phi { dst, ty, .. }
                    | IrInst::Select { dst, ty, .. } => {
                        self.fn_val_signed.insert(*dst, is_signed_ty(ty));
                    }
                    IrInst::Cast { dst, to_ty, .. } => {
                        self.fn_val_signed.insert(*dst, is_signed_ty(to_ty));
                    }
                    IrInst::FixedInt { dst, base, .. } => {
                        self.fn_val_signed.insert(*dst, base.is_signed());
                    }
                    IrInst::Call {
                        dst: Some(dst),
                        func,
                        ..
                    } => {
                        let rty = &self.program.functions[*func as usize].ret_ty;
                        self.fn_val_signed.insert(*dst, is_signed_ty(rty));
                    }
                    IrInst::ExternCall {
                        dst: Some(dst),
                        extern_fn,
                        ..
                    } => {
                        if let Some((rty, _)) = &self.program.externs[*extern_fn as usize].ret {
                            self.fn_val_signed.insert(*dst, is_signed_ty(rty));
                        }
                    }
                    IrInst::CallIndirect {
                        dst: Some(dst),
                        sig: Some(sid),
                        ..
                    } => {
                        if let Some((rty, _)) = &self.program.fn_ptr_sigs[*sid as usize].ret {
                            self.fn_val_signed.insert(*dst, is_signed_ty(rty));
                        }
                    }
                    _ => {}
                }
            }
        }
        let mut use_summary = aun_ir::regalloc::intra::collect_fn_use_summary(f, true);
        let mut const_needs_ram: std::collections::HashSet<ValueId> =
            std::collections::HashSet::new();
        for bb in &f.blocks {
            for inst in &bb.insts {
                match inst {
                    IrInst::QueuePush { val, elem_ty, .. } if elem_ty.is_scalar() => {
                        use_summary.must_be_in_ram.insert(*val);
                        const_needs_ram.insert(*val);
                    }
                    IrInst::CallIndirect {
                        sig: Some(sid),
                        args,
                        ..
                    } => {
                        let sd = &self.program.fn_ptr_sigs[*sid as usize];
                        if sd.params.iter().all(|(_, r)| r.is_empty()) {
                            let param_tys: Vec<IrType> =
                                args.iter().map(|(_, ty)| ty.clone()).collect();
                            let (locs, _) = assign_indirect_param_locs(self.program, &param_tys);
                            for (i, loc) in locs.iter().enumerate() {
                                if matches!(loc, IndirectArgLoc::Stack { .. }) {
                                    use_summary.must_be_in_ram.insert(args[i].0);
                                    const_needs_ram.insert(args[i].0);
                                }
                            }
                        }
                    }
                    IrInst::StorePtr {
                        addr,
                        val,
                        ty,
                        volatile,
                        ..
                    } => {
                        let sz = type_size(self.program, ty);
                        let is_const = self.fn_consts.contains_key(val);
                        let even_ok = self.fn_even_ptrs.contains(addr)
                            && (is_const || (self.val_addr(fid, *val) & 1) == 0);
                        if !(matches!(sz, 1 | 2) || (sz == 4 && (*volatile || even_ok))) {
                            use_summary.must_be_in_ram.insert(*val);
                            const_needs_ram.insert(*val);
                        }
                    }
                    IrInst::StateTransition { field_vals, .. } => {
                        for &(_, fv, ref fty) in field_vals {
                            if type_size(self.program, fty) > 1 {
                                use_summary.must_be_in_ram.insert(fv);
                                const_needs_ram.insert(fv);
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        // Elide materializing scalar ConstInt/ConstBool into .bss slots whenever every consumer
        // lowers the constant directly as a 68000 immediate operand (#991).
        for &v in self.fn_consts.keys() {
            if !const_needs_ram.contains(&v) {
                self.elided_consts.insert(v);
            }
        }

        // Allocate cross-block pointer registers (`a6`/`a4`) and scalar local slots (`d3..d7`).
        // Shared 32-bit multiply/divide runtime helpers preserve d3-d7/a0-a6; only inline 32-bit
        // fixed-point mul/div reserves d3-d5.
        let is_rte_isr = self.layout.rte_isrs.contains(&(fid as usize));
        let mut has_fixed32 = false;
        let mut blocked_regs: std::collections::HashSet<&'static str> =
            std::collections::HashSet::new();
        const ALL_CALLEE_SAVED: [&str; 7] = ["d3", "d4", "d5", "d6", "d7", "a4", "a6"];
        // ABI operands can overwrite a register before the asm template runs.
        // Keep their block locations even when the emitted call hides the write.
        let mut abi_touches = std::collections::HashMap::new();
        for (bi, bb) in f.blocks.iter().enumerate() {
            let mut record = |name: &str| {
                if let Some(r) = ALL_CALLEE_SAVED
                    .into_iter()
                    .find(|r| r.eq_ignore_ascii_case(name.trim()))
                {
                    abi_touches
                        .entry(r)
                        .or_insert_with(std::collections::HashSet::new)
                        .insert(bi);
                }
            };
            for inst in &bb.insts {
                match inst {
                    IrInst::BinOp { op, ty, .. } => {
                        let sz = type_size(self.program, ty);
                        let has_frac =
                            matches!(ty, IrType::Fixed { frac_bits, .. } if *frac_bits > 0);
                        if sz == 4
                            && has_frac
                            && matches!(op, IrBinOp::Mul | IrBinOp::MulFixedTrunc | IrBinOp::Div)
                        {
                            has_fixed32 = true;
                        }
                    }
                    IrInst::InlineAsm(asm) => {
                        for (r, _, _) in &asm.inputs {
                            record(r);
                        }
                        for (r, _, _) in &asm.outputs {
                            record(r);
                        }
                        if let Some((r, _, _)) = &asm.dst {
                            record(r);
                        }
                        if let Some(cs) = &asm.clobbers {
                            for r in cs {
                                record(r);
                            }
                        } else {
                            for r in ALL_CALLEE_SAVED {
                                record(r);
                            }
                        }
                        let lower_tmpl = asm.template.to_ascii_lowercase();
                        for r in ALL_CALLEE_SAVED {
                            if lower_tmpl.contains(r) {
                                blocked_regs.insert(r);
                            }
                        }
                    }
                    IrInst::ExternCall { extern_fn, .. } => {
                        let ef = &self.program.externs[*extern_fn as usize];
                        for (_, _, r) in &ef.params {
                            record(r);
                        }
                        if let Some((_, r)) = &ef.ret {
                            record(r);
                        }
                        if let Some(cs) = &ef.clobbers {
                            for r in cs {
                                record(r);
                            }
                        } else {
                            for r in ALL_CALLEE_SAVED {
                                record(r);
                            }
                        }
                    }
                    IrInst::CallIndirect { sig, .. } => {
                        if let Some(sid) = sig
                            && let Some(cs) = &self.program.fn_ptr_sigs[*sid as usize].clobbers
                        {
                            let sd = &self.program.fn_ptr_sigs[*sid as usize];
                            let mut used_aregs: Vec<String> = Vec::new();
                            for (_, r) in &sd.params {
                                record(r);
                                if !r.is_empty() {
                                    used_aregs.push(r.to_ascii_lowercase());
                                }
                            }
                            if let Some((_, r)) = &sd.ret {
                                record(r);
                            }
                            if let Some(call_r) = ["a2", "a3", "a0", "a1", "a4", "a6"]
                                .into_iter()
                                .find(|&r| !used_aregs.iter().any(|u| u == r))
                            {
                                record(call_r);
                            }
                            for r in cs {
                                record(r);
                            }
                        } else {
                            for r in ALL_CALLEE_SAVED {
                                record(r);
                            }
                        }
                    }
                    _ => {}
                }
            }
        }

        if !is_rte_isr
            && f.blocks.len() == 1
            && matches!(f.blocks[0].insts.last(), Some(IrInst::InlineAsm(_)))
        {
            let saved: Vec<_> = ALL_CALLEE_SAVED
                .into_iter()
                .filter(|r| abi_touches.contains_key(r))
                .collect();
            if self.try_forward_asm(fid, &param_locs, &saved) {
                return Ok(());
            }
        }
        blocked_regs.extend(abi_touches.keys().copied());
        let mut field_chains = regalloc::collect_field_chains(f);
        let caller_areg_pool: [&'static str; 2] = ["a3", "a2"];
        let mut areg_pool: Vec<&'static str> = vec!["a6", "a4"];
        areg_pool.retain(|r| !blocked_regs.contains(r));
        let areg_plan = regalloc::plan_cross_block_aregs(
            self.program,
            f,
            &caller_areg_pool,
            &areg_pool,
            &field_chains,
            &use_summary.must_be_in_ram,
            &self.fn_even_ptrs,
            |v| self.val_size(fid, v),
        );
        let excluded_d_slots: std::collections::HashSet<SlotId> =
            areg_plan.slot_aregs.keys().copied().collect();

        let mut pool: Vec<&'static str> = vec!["d6", "d7"];
        if !has_fixed32 {
            pool.push("d5");
            pool.push("d4");
            pool.push("d3");
        }
        pool.retain(|r| !blocked_regs.contains(r));
        let callee_d_count = pool.len() as u8;
        // Append caller-saved `d2` after callee-saved `d3..d7` so `aun-ir::regalloc` prefers
        // zero-save `d2` for call/clobber-free cross-block slots (#1010).
        let mut d_pool = pool.clone();
        d_pool.push("d2");
        let program_ref = self.program;
        let d2_extra_clobber = |inst: &IrInst| {
            regalloc::inst_clobbers_d2(program_ref, inst)
                || regalloc::inst_forbids_d2_input(program_ref, inst)
        };
        let alloc = aun_ir::regalloc::allocate_cross_block_regs_with_caller_saved_excluding_slots(
            self.program,
            f,
            &std::collections::HashMap::new(),
            4,
            callee_d_count,
            1,
            &excluded_d_slots,
            &d2_extra_clobber,
        );
        self.cur_slot_regs.clear();
        self.cur_saved_regs.clear();
        let mut used_idx: Vec<u8> = alloc.slot_regs.values().copied().collect();
        used_idx.sort_unstable();
        used_idx.dedup();
        for (&sid, &idx) in &alloc.slot_regs {
            self.cur_slot_regs.insert(sid, d_pool[idx as usize]);
        }
        for (&sid, &areg) in &areg_plan.slot_aregs {
            self.cur_slot_regs.insert(sid, areg);
        }

        let late_slot_reads =
            regalloc::plan_late_slot_reads(self.program, f, &mut field_chains, &self.cur_slot_regs);

        let is_external_abi = f.export_name.is_some() || f.is_fixed_abi || f.name == "main";
        let mut zext_param_bits: std::collections::HashMap<SlotId, u8> =
            std::collections::HashMap::new();
        if !is_external_abi {
            for (i, loc) in param_locs.iter().enumerate() {
                if matches!(loc, IndirectArgLoc::Reg(_)) {
                    let pty = &f.locals[i].ty;
                    let sz = type_size(self.program, pty);
                    if (sz == 1 || sz == 2) && !is_signed_ty(pty) {
                        zext_param_bits.insert(i as SlotId, (sz * 8) as u8);
                    }
                }
            }
        }

        let used_slot_dregs: std::collections::HashSet<&'static str> =
            used_idx.iter().map(|&idx| d_pool[idx as usize]).collect();
        let slot_uses_caller_d2 = used_slot_dregs.contains("d2");
        let free_dregs: Vec<&'static str> = pool
            .iter()
            .copied()
            .filter(|r| !used_slot_dregs.contains(r))
            .collect();
        let dreg_plan = regalloc::plan_cross_block_dregs(
            self.program,
            f,
            !slot_uses_caller_d2,
            &free_dregs,
            &self.cur_slot_regs,
            &zext_param_bits,
            &areg_plan.val_aregs,
            &field_chains,
            &self.elided_consts,
            &use_summary.phi_vals,
            &use_summary.must_be_in_ram,
            &self.fn_even_ptrs,
            |v| self.val_size(fid, v),
        );

        if !is_rte_isr {
            self.cur_saved_regs.extend(
                ALL_CALLEE_SAVED
                    .into_iter()
                    .filter(|r| abi_touches.contains_key(r)),
            );
            for idx in used_idx {
                if idx < callee_d_count {
                    self.cur_saved_regs.push(pool[idx as usize]);
                }
            }
            for &r in &dreg_plan.used_dregs {
                self.cur_saved_regs.push(r);
            }
            for &r in &areg_plan.used_aregs {
                self.cur_saved_regs.push(r);
            }
        }
        let caller_areg_live_bbs = areg_plan.caller_areg_live_bbs;
        let mut caller_d2_live_bbs = dreg_plan.caller_d2_live_bbs;
        let mut dreg_vals = late_slot_reads;
        dreg_vals.extend(&dreg_plan.val_dregs);
        let block_dregs = regalloc::compute_block_dreg_usage(
            f,
            &phi_copies,
            &d_pool,
            &self.cur_slot_regs,
            &dreg_vals,
            &self.cur_saved_regs,
            is_rte_isr,
        );
        if slot_uses_caller_d2 {
            caller_d2_live_bbs.extend(&block_dregs.caller_d2_bbs);
        }
        self.fn_val_regs = areg_plan.val_aregs;
        self.fn_val_regs.extend(dreg_plan.val_dregs);
        self.zero_copy_load_vals = areg_plan.zero_copy_load_vals;
        self.zero_copy_load_vals
            .extend(dreg_plan.zero_copy_load_vals);
        self.zext_reg_bits = dreg_plan.zext_load_bits;
        self.fn_imm_ref_slots = field_chains.imm_ref_slots.clone();
        self.fn_remat_addrs = regalloc::compute_fn_remat_addrs(
            f,
            &self.fn_val_regs,
            &use_summary.phi_vals,
            &use_summary.must_be_in_ram,
        );

        let a5_init_asm = if is_rte_isr {
            let saved = std::mem::take(&mut self.asm);
            self.emit_load_a5_base();
            std::mem::replace(&mut self.asm, saved)
        } else {
            String::new()
        };

        // Pre-render entry parameter reception in reverse order (`d2`, `d1`, `d0`) so moving
        // `d0`/`d1` into caller-saved `d2` never clobbers an unread 3rd parameter in `d2` (#1010).
        let entry_param_asm = {
            let saved = std::mem::take(&mut self.asm);
            for (i, loc) in param_locs.iter().enumerate().rev() {
                let sid = i as SlotId;
                let sz = type_size(self.program, &f.locals[i].ty);
                match *loc {
                    IndirectArgLoc::Reg(arg_r) => {
                        if let Some(&slot_r) = self.cur_slot_regs.get(&sid) {
                            if slot_r == arg_r {
                                // Already in the assigned register (`d2` -> `d2`).
                            } else if slot_r.starts_with('a') {
                                let _ = writeln!(self.asm, "    movea.l {arg_r}, {slot_r}");
                            } else if sz == 4 || zext_param_bits.contains_key(&sid) {
                                // Internal ABI callers already 32-bit zero-extended unsigned 1/2B args (#997/#998).
                                let _ = writeln!(self.asm, "    move.l {arg_r}, {slot_r}");
                            } else {
                                let sf = sz_suf(sz);
                                let _ = writeln!(self.asm, "    move.{sf} {arg_r}, {slot_r}");
                            }
                        } else {
                            let addr = self.slot_addr(fid, sid);
                            self.emit_store_reg(arg_r, addr, sz);
                        }
                    }
                    IndirectArgLoc::Stack { .. } => {
                        if let Some(&slot_r) = self.cur_slot_regs.get(&sid) {
                            let ea = self.fmt_bss_ea(self.slot_addr(fid, sid));
                            if slot_r.starts_with('a') {
                                let _ = writeln!(self.asm, "    movea.l {ea}, {slot_r}");
                            } else {
                                let sf = sz_suf(sz);
                                let _ = writeln!(self.asm, "    move.{sf} {ea}, {slot_r}");
                            }
                        }
                    }
                }
            }
            std::mem::replace(&mut self.asm, saved)
        };

        let fn_folded_fields = regalloc::compute_fn_folded_fields(
            f,
            &field_chains,
            &self.fn_val_regs,
            &use_summary.phi_vals,
            &use_summary.must_be_in_ram,
        );
        let total_uses = &use_summary.total_uses;
        let cross_bb_vals = &use_summary.cross_block_vals;
        let addr_needed_vals = &use_summary.must_be_in_ram;
        let escaped_locals = f.escaped_locals();
        let id_to_idx: std::collections::HashMap<BlockId, usize> = f
            .blocks
            .iter()
            .enumerate()
            .map(|(i, b)| (b.id, i))
            .collect();

        self.fn_jump_tables.clear();
        let emit_order = aun_ir::cfg::compute_bb_emit_order(f);
        let mut emitted_blocks: Vec<shrink_wrap::EmittedBlock> =
            Vec::with_capacity(emit_order.len());
        let mut busy_caller_regs: Vec<&'static str> = Vec::with_capacity(3);
        for (pos, &bi) in emit_order.iter().enumerate() {
            let bb = &f.blocks[bi];
            let next_bb = emit_order.get(pos + 1).map(|&nbi| f.blocks[nbi].id);
            busy_caller_regs.clear();
            for (&ar, bbs) in &caller_areg_live_bbs {
                if bbs.contains(&bi) {
                    busy_caller_regs.push(ar);
                }
            }
            if caller_d2_live_bbs.contains(&bi) {
                busy_caller_regs.push("d2");
            }
            let fused_bit = arith::detect_fused_bit_branch(
                self.program,
                bb,
                total_uses,
                &self.fn_consts,
                &self.elided_consts,
            );
            let fused_cmp = if fused_bit.is_none() {
                arith::detect_fused_cmp_branch(
                    self.program,
                    bb,
                    total_uses,
                    cross_bb_vals,
                    addr_needed_vals,
                    &self.elided_consts,
                    &self.fn_even_ptrs,
                )
            } else {
                None
            };
            let bool_addr = match (&bb.term, bb.insts.last()) {
                (
                    Terminator::Branch { cond, .. },
                    Some(IrInst::LoadPtr {
                        dst,
                        addr,
                        ty: IrType::Bool,
                        volatile: false,
                    }),
                ) if cond == dst && total_uses.get(dst) == Some(&1) => Some(*addr),
                _ => None,
            };
            let tail_call = if !is_rte_isr
                && fused_bit.is_none()
                && fused_cmp.is_none()
                && let Terminator::Return(ret_opt) = &bb.term
                && let Some(IrInst::Call {
                    dst: call_dst,
                    func: callee_fid,
                    args,
                    ..
                }) = bb.insts.last()
                && *callee_fid != fid
                && match (ret_opt, call_dst) {
                    (None, _) => true,
                    (Some(rv), Some(dv)) if rv == dv => {
                        type_size(
                            self.program,
                            &self.program.functions[*callee_fid as usize].ret_ty,
                        ) == type_size(self.program, &f.ret_ty)
                    }
                    _ => false,
                } {
                Some((*callee_fid, args.as_slice()))
            } else {
                None
            };
            let emit_end = if let Some(fb) = fused_bit {
                bb.insts.len() - fb.absorbed
            } else if let Some(fc) = fused_cmp {
                bb.insts.len() - fc.absorbed
            } else if tail_call.is_some() || bool_addr.is_some() {
                bb.insts.len() - 1
            } else {
                bb.insts.len()
            };
            let (bb_index_cands, idx_absorbed_fields) = index_fold::compute_bb_folded_index_cands(
                self.program,
                bb,
                emit_end,
                self.opts.check_bounds,
                &field_chains,
                &self.fn_val_regs,
                &use_summary.phi_vals,
                addr_needed_vals,
                cross_bb_vals,
                &self.fn_even_ptrs,
            );
            let bb_folded_cands = regalloc::compute_bb_folded_candidates(
                f,
                bi,
                &field_chains,
                &fn_folded_fields,
                &use_summary.phi_vals,
                addr_needed_vals,
                cross_bb_vals,
            );
            self.bb_val_regs.clear();
            self.bb_dst_regs = regalloc::plan_bb_regs(
                self.program,
                bb,
                emit_end,
                total_uses,
                &use_summary.phi_vals,
                addr_needed_vals,
                &self.elided_consts,
                &self.fn_val_regs,
                &fn_folded_fields,
                &bb_folded_cands,
                &bb_index_cands,
                &self.cur_slot_regs,
                &busy_caller_regs,
                &block_dregs.free_saved[bi],
                &self.fn_even_ptrs,
                |v| self.val_size(fid, v),
            );
            if !is_rte_isr {
                for r in &block_dregs.free_saved[bi] {
                    if !self.cur_saved_regs.contains(r)
                        && self.bb_dst_regs.values().any(|used| used == r)
                    {
                        self.cur_saved_regs.push(r);
                    }
                }
            }
            // Direct references need no temporary address register.
            for inst in &bb.insts {
                if let IrInst::AddrGlobal { dst, global } = inst
                    && self.global_a5_disp(*global).is_some()
                    && self.fn_remat_addrs.contains_key(dst)
                    && total_uses.get(dst) == Some(&1)
                {
                    self.bb_dst_regs.remove(dst);
                }
            }
            let program = self.program;
            let slot_addrs = &self.layout.slot_addrs[fid as usize];
            let slot_range = |slot: SlotId| {
                let start = slot_addrs[slot as usize];
                let size = type_size(program, &f.locals[slot as usize].ty);
                (start, start + u32::from(size.max(1)))
            };
            self.cur_folded_fields = regalloc::finalize_bb_folded_fields(
                bb,
                emit_end,
                &fn_folded_fields,
                &bb_folded_cands,
                &field_chains,
                &self.fn_val_regs,
                &self.fn_remat_addrs,
                &self.bb_dst_regs,
                &self.elided_consts,
                &self.cur_slot_regs,
                slot_range,
                |v| self.layout.val_addrs[&(fid, v)],
                |v| self.val_size(fid, v),
            );
            self.cur_folded_index_addrs = index_fold::finalize_bb_folded_index_addrs(
                self.program,
                bb,
                &bb_index_cands,
                &field_chains,
                &self.fn_val_regs,
                &self.fn_remat_addrs,
                &self.cur_folded_fields,
                &self.bb_dst_regs,
                &self.elided_consts,
                &self.cur_slot_regs,
                slot_range,
                |v| self.layout.val_addrs[&(fid, v)],
                |v| self.val_size(fid, v),
            );
            // Only absorb a block-local `FieldAddr` into `cur_folded_fields` if every `IndexAddr`
            // consuming it survived lifetime verification in `cur_folded_index_addrs`.
            if !idx_absorbed_fields.is_empty()
                && self.cur_folded_index_addrs.len() == bb_index_cands.len()
            {
                for (fv, pair) in idx_absorbed_fields {
                    self.cur_folded_fields.entry(fv).or_insert(pair);
                }
            }
            let folded_reads = self.folded_operand_reads(bb, cross_bb_vals);
            let div_rem_plan = self.plan_bb_div_rem(
                fid,
                bb,
                emit_end,
                total_uses,
                cross_bb_vals,
                addr_needed_vals,
                &escaped_locals,
            );
            let saved_fn_asm = std::mem::take(&mut self.asm);
            let jt_start = self.fn_jump_tables.len();
            let mut ii = 0usize;
            while ii < emit_end {
                if div_rem_plan.skip_insts.contains(&ii) {
                    ii += 1;
                    continue;
                }
                if let Some(&fused_dr) = div_rem_plan.fused_at.get(&ii) {
                    self.emit_fused_div_rem(fid, fused_dr);
                    ii += 1;
                    continue;
                }
                let inst = &bb.insts[ii];
                // Skip zero-copy LoadLocal whose immutable Ref slot already lives in `a6`/`a4`.
                if let IrInst::LoadLocal { dst, .. } = inst
                    && self.zero_copy_load_vals.contains(dst)
                {
                    ii += 1;
                    continue;
                }
                // Fuse non-volatile memory RMW (`LoadPtr` + ALU/UnOp + `StorePtr`) and
                // direct memory-to-memory `move` (#1003), then direct memory-source ALU/mul/div/cmp (#1011).
                let rmw_n =
                    self.try_emit_mem_rmw(fid, &bb.insts, ii, emit_end, total_uses, cross_bb_vals);
                if rmw_n > 0 {
                    ii += rmw_n;
                    continue;
                }
                let m2m_n = self.try_emit_mem_to_mem(
                    fid,
                    &bb.insts,
                    ii,
                    emit_end,
                    total_uses,
                    cross_bb_vals,
                );
                if m2m_n > 0 {
                    ii += m2m_n;
                    continue;
                }
                let ld_bin_n = self.try_emit_load_into_binop(
                    fid,
                    &bb.insts,
                    ii,
                    emit_end,
                    total_uses,
                    cross_bb_vals,
                    addr_needed_vals,
                    &div_rem_plan.claimed,
                );
                if ld_bin_n > 0 {
                    ii += ld_bin_n;
                    continue;
                }
                // Zero-copy LoadLocal aliasing when the slot already lives in a callee-saved reg
                // (do not alias to a Dn slot reg if plan_bb_regs promoted this pointer to An).
                if let IrInst::LoadLocal { dst, slot, ty } = inst
                    && let Some(&fn_r) = self.cur_slot_regs.get(slot)
                    && (fn_r.starts_with('a')
                        || !self
                            .bb_dst_regs
                            .get(dst)
                            .is_some_and(|r| r.starts_with('a')))
                    && matches!(type_size(self.program, ty), 1 | 2 | 4)
                    && !cross_bb_vals.contains(dst)
                    && !self.fn_val_regs.contains_key(dst)
                    && !addr_needed_vals.contains(dst)
                    && aun_ir::regalloc::can_alias_load_local_to_fn_reg(
                        bb,
                        ii,
                        *dst,
                        *slot,
                        fn_r,
                        &self.cur_slot_regs,
                        &self.bb_val_regs,
                    )
                    && folded_reads.get(dst).is_none_or(|&last| {
                        last != usize::MAX
                            && !bb.insts[ii + 1..last]
                                .iter()
                                .any(|later| self.inst_changes_reg(later, fn_r))
                    })
                {
                    self.bb_val_regs.insert(*dst, fn_r);
                    ii += 1;
                    continue;
                }
                // Direct StoreLocal fusion into a callee-saved slot register when the producer's
                // sole use is the immediately following StoreLocal.
                let mut inst_len = 1;
                if ii + 1 < emit_end
                    && let IrInst::StoreLocal {
                        slot: dst_slot,
                        val: st_val,
                        ty: st_ty,
                    } = &bb.insts[ii + 1]
                    && let Some(&dst_reg) = self.cur_slot_regs.get(dst_slot)
                    && matches!(type_size(self.program, st_ty), 1 | 2 | 4)
                    && inst.dst() == Some(*st_val)
                    && total_uses.get(st_val).copied().unwrap_or(0) == 1
                    && !cross_bb_vals.contains(st_val)
                {
                    if self.try_emit_inst_to_reg(fid, inst, dst_reg)? {
                        self.bb_val_regs.retain(|_, &mut r| r != dst_reg);
                        ii += 2;
                        continue;
                    }
                    if dst_reg.starts_with('d')
                        && !addr_needed_vals.contains(st_val)
                        && regalloc::can_def_in_d2(self.program, &self.fn_even_ptrs, inst)
                    {
                        self.bb_dst_regs.insert(*st_val, dst_reg);
                        inst_len = 2;
                    }
                }
                self.emit_inst(fid, inst)?;
                if regalloc::inst_clobbers_a_scratch(inst) {
                    self.bb_val_regs
                        .retain(|_, &mut r| !regalloc::SCRATCH_AREGS.contains(&r));
                }
                if regalloc::inst_clobbers_d2(self.program, inst) {
                    self.bb_val_regs.retain(|_, &mut r| r != "d2");
                }
                if let Some(dst) = inst.dst()
                    && let Some(&dst_r) = self.bb_dst_regs.get(&dst)
                {
                    self.bb_val_regs.retain(|_, &mut r| r != dst_r);
                    self.bb_val_regs.insert(dst, dst_r);
                }
                ii += inst_len;
            }
            let body_asm = std::mem::take(&mut self.asm);
            let term = if let Some((callee_fid, args)) = tail_call {
                self.emit_tail_call_args(fid, callee_fid, args);
                shrink_wrap::EmittedTerm::TailCall {
                    args_asm: std::mem::take(&mut self.asm),
                    target_lbl: fn_label(self.program, callee_fid),
                }
            } else {
                self.build_emitted_term(
                    fid,
                    &lbl,
                    bb.id,
                    next_bb,
                    &bb.term,
                    &id_to_idx,
                    &phi_copies,
                    fused_cmp,
                    fused_bit,
                    bool_addr,
                )
            };
            self.asm = saved_fn_asm;
            let jt_asm = self.fn_jump_tables[jt_start..].to_string();
            emitted_blocks.push(shrink_wrap::EmittedBlock {
                bi,
                bb_id: bb.id,
                body_asm,
                term,
                jt_asm,
            });
            self.bb_val_regs.clear();
            self.bb_dst_regs.clear();
            self.cur_folded_index_addrs.clear();
        }
        let mut out_asm = std::mem::take(&mut self.asm);
        let saved_regs = self.cur_saved_regs.clone();
        shrink_wrap::stitch_function(
            &mut out_asm,
            f,
            &lbl,
            is_rte_isr,
            &a5_init_asm,
            &saved_regs,
            abi_touches,
            &entry_param_asm,
            &emitted_blocks,
            |prefix| self.fresh_lbl(prefix),
        );
        self.asm = out_asm;
        if !self.fn_jump_tables.is_empty() {
            self.asm.push_str(&self.fn_jump_tables);
            self.fn_jump_tables.clear();
            self.widen_jump_tables(fn_start);
        }
        Ok(())
    }

    fn emit_phi_moves(&mut self, fid: u32, from: BlockId, to: BlockId, phi_copies: &PhiCopyMap) {
        if let Some(moves) = phi_copies.get(&(from, to)) {
            for &(d_vid, s_vid, sz) in moves {
                let d_addr = self.val_addr(fid, d_vid);
                if self.fn_consts.contains_key(&s_vid) {
                    self.emit_copy_val_to_addr(d_addr, fid, s_vid, sz);
                } else if let Some(src_r) = self.val_reg(s_vid) {
                    self.emit_store_reg(src_r, d_addr, sz);
                } else {
                    let s_addr = self.val_addr(fid, s_vid);
                    self.emit_copy_bytes(d_addr, s_addr, sz);
                }
            }
        }
    }

    fn capture_phi_moves(
        &mut self,
        fid: u32,
        from: BlockId,
        to: BlockId,
        phi_copies: &PhiCopyMap,
    ) -> String {
        let saved = std::mem::take(&mut self.asm);
        self.emit_phi_moves(fid, from, to, phi_copies);
        std::mem::replace(&mut self.asm, saved)
    }

    #[allow(clippy::too_many_arguments)]
    fn build_emitted_term(
        &mut self,
        fid: u32,
        fn_lbl: &str,
        bb_id: BlockId,
        next_bb: Option<BlockId>,
        term: &Terminator,
        id_to_idx: &std::collections::HashMap<BlockId, usize>,
        phi_copies: &PhiCopyMap,
        fused_cmp: Option<arith::FusedCmpBranch>,
        fused_bit: Option<arith::FusedBitBranch>,
        bool_addr: Option<ValueId>,
    ) -> shrink_wrap::EmittedTerm {
        match term {
            Terminator::Goto(target) => {
                let phi_asm = self.capture_phi_moves(fid, bb_id, *target, phi_copies);
                shrink_wrap::EmittedTerm::Goto {
                    target_bi: id_to_idx[target],
                    target_id: *target,
                    phi_asm,
                }
            }
            Terminator::Branch {
                cond,
                then_bb,
                else_bb,
            } => {
                if fused_bit.is_none()
                    && fused_cmp.is_none()
                    && let Some(&(c, _)) = self.fn_consts.get(cond)
                {
                    let taken = if c != 0 { *then_bb } else { *else_bb };
                    let phi_asm = self.capture_phi_moves(fid, bb_id, taken, phi_copies);
                    return shrink_wrap::EmittedTerm::Goto {
                        target_bi: id_to_idx[&taken],
                        target_id: taken,
                        phi_asm,
                    };
                }
                let saved = std::mem::take(&mut self.asm);
                let (br_true, br_false) = if let Some(fb) = fused_bit {
                    self.emit_fused_bit_branch(fid, fb)
                } else if let Some(fc) = fused_cmp {
                    self.emit_fused_cmp_branch(fid, fc)
                } else {
                    let c_ea = if let Some(addr) = bool_addr {
                        self.resolve_ptr_ea(fid, addr, "a0", "d0")
                    } else {
                        self.val_ea(fid, *cond)
                    };
                    let _ = writeln!(self.asm, "    tst.b {c_ea}");
                    ("bne", "beq")
                };
                let cmp_asm = std::mem::replace(&mut self.asm, saved);
                let then_phi_asm = self.capture_phi_moves(fid, bb_id, *then_bb, phi_copies);
                let else_phi_asm = self.capture_phi_moves(fid, bb_id, *else_bb, phi_copies);
                shrink_wrap::EmittedTerm::Branch {
                    cmp_asm,
                    br_true,
                    br_false,
                    then_bi: id_to_idx[then_bb],
                    then_id: *then_bb,
                    then_phi_asm,
                    else_bi: id_to_idx[else_bb],
                    else_id: *else_bb,
                    else_phi_asm,
                }
            }
            Terminator::Return(val_opt) => {
                let saved = std::mem::take(&mut self.asm);
                if let Some(v) = val_opt {
                    let ret_ty = &self.program.functions[fid as usize].ret_ty;
                    let ret_sz = type_size(self.program, ret_ty);
                    if ret_sz == 1 || ret_sz == 2 || ret_sz == 4 {
                        self.emit_load_val_reg("d0", fid, *v, ret_sz, false);
                    } else if ret_sz > 0 {
                        let src = self.val_addr(fid, *v);
                        self.emit_copy_bytes(self.layout.ret_buf_addr, src, ret_sz);
                    }
                }
                let ret_val_asm = std::mem::replace(&mut self.asm, saved);
                shrink_wrap::EmittedTerm::Return {
                    ret_val_asm,
                    is_rte_isr: self.layout.rte_isrs.contains(&(fid as usize)),
                }
            }
            Terminator::Unreachable => shrink_wrap::EmittedTerm::Unreachable {
                is_rte_isr: self.layout.rte_isrs.contains(&(fid as usize)),
            },
            Terminator::Switch(sw) => {
                let saved = std::mem::take(&mut self.asm);
                self.emit_switch(fid, fn_lbl, bb_id, next_bb, sw, phi_copies);
                let raw_asm = std::mem::replace(&mut self.asm, saved);
                shrink_wrap::EmittedTerm::Switch { raw_asm }
            }
        }
    }

    fn emit_switch(
        &mut self,
        fid: u32,
        fn_lbl: &str,
        bb_id: BlockId,
        next_bb: Option<BlockId>,
        sw: &SwitchTerm,
        phi_copies: &PhiCopyMap,
    ) {
        let mut target_lbls: std::collections::HashMap<BlockId, String> =
            std::collections::HashMap::new();
        let mut resolve_target = |this: &mut Self, tgt: BlockId| -> String {
            if let Some(existing) = target_lbls.get(&tgt) {
                return existing.clone();
            }
            let lbl = if let Some(moves) = phi_copies.get(&(bb_id, tgt))
                && !moves.is_empty()
            {
                let tramp = this.fresh_lbl("swphi");
                let _ = writeln!(this.fn_jump_tables, "    .align 2");
                let _ = writeln!(this.fn_jump_tables, "{tramp}:");
                let saved_asm = std::mem::take(&mut this.asm);
                this.emit_phi_moves(fid, bb_id, tgt, phi_copies);
                let _ = writeln!(this.asm, "    bra {fn_lbl}_bb{tgt}");
                let body = std::mem::replace(&mut this.asm, saved_asm);
                this.fn_jump_tables.push_str(&body);
                tramp
            } else {
                format!("{fn_lbl}_bb{tgt}")
            };
            target_lbls.insert(tgt, lbl.clone());
            lbl
        };

        let discr_sz = self.val_size(fid, sw.discr);
        let discr_ea = self.val_ea(fid, sw.discr);
        let default_lbl = resolve_target(self, sw.default_bb);

        let all_u8 = !sw.cases.is_empty()
            && discr_sz == 1
            && sw.cases.iter().all(|&(v, _)| (0..=255).contains(&v));
        if all_u8 {
            let min_v = sw.cases.iter().map(|&(v, _)| v as u8).min().unwrap();
            let max_v = sw.cases.iter().map(|&(v, _)| v as u8).max().unwrap();
            let span = (max_v as usize - min_v as usize) + 1;
            if sw.cases.len() >= 4 && sw.cases.len() * 2 >= span {
                // One default entry (2 bytes, 4 if widened) costs no more than a
                // subtract and branch or a compare and branch at a byte boundary.
                let min_v = if min_v == 1 { 0 } else { min_v };
                let max_v = if max_v == 254 { 255 } else { max_v };
                let mut tbl_targets = vec![sw.default_bb; usize::from(max_v - min_v) + 1];
                for &(v, tgt) in &sw.cases {
                    tbl_targets[(v as u8 - min_v) as usize] = tgt;
                }
                let tbl_lbl = self.fresh_lbl("swtbl");
                if let Some(dr) = self.val_reg(sw.discr)
                    && !dr.starts_with('a')
                    && self.zext_reg_bits.get(&sw.discr).is_some_and(|&zb| zb <= 8)
                {
                    if dr != "d0" {
                        let _ = writeln!(self.asm, "    move.l {dr}, d0");
                    }
                } else {
                    let _ = writeln!(self.asm, "    moveq #0, d0");
                    let _ = writeln!(self.asm, "    move.b {discr_ea}, d0");
                }
                if min_v > 0 {
                    if min_v <= 8 {
                        let _ = writeln!(self.asm, "    subq.w #{min_v}, d0");
                    } else {
                        let _ = writeln!(self.asm, "    subi.w #${:04X}, d0", u16::from(min_v));
                    }
                    // With an upper bound, unsigned BHI also catches underflow.
                    if max_v == 255 {
                        let _ = writeln!(self.asm, "    bcs {default_lbl}");
                    }
                }
                if max_v < 255 {
                    let max_off = u16::from(max_v - min_v);
                    let _ = writeln!(self.asm, "    cmpi.w #${max_off:04X}, d0");
                    let _ = writeln!(self.asm, "    bhi {default_lbl}");
                }
                let targets = tbl_targets
                    .into_iter()
                    .map(|tgt| resolve_target(self, tgt))
                    .collect();
                self.emit_jump_table(tbl_lbl, targets);
                return;
            }
        }

        // Portable fallback for sparse or non-u8 Switch terminators.
        let csf = sz_suf(discr_sz);
        let _ = writeln!(self.asm, "    move.{csf} {discr_ea}, d0");
        for &(val, tgt) in &sw.cases {
            let t_lbl = resolve_target(self, tgt);
            let _ = writeln!(self.asm, "    cmpi.{csf} #${:08X}, d0", val as u32);
            let _ = writeln!(self.asm, "    beq {t_lbl}");
        }
        let default_has_phi = phi_copies
            .get(&(bb_id, sw.default_bb))
            .is_some_and(|v| !v.is_empty());
        if default_has_phi || next_bb != Some(sw.default_bb) {
            let _ = writeln!(self.asm, "    bra {default_lbl}");
        }
    }

    fn emit_inst(&mut self, fid: u32, inst: &IrInst) -> Result<(), String> {
        match inst {
            IrInst::AddCarry { dst, .. } => {
                if let Some(step) = self.carry_steps.at(*dst) {
                    self.emit_add_carry(fid, &step);
                }
            }
            IrInst::BitCount {
                op: aun_ir::BitCountOp::Ctz,
                dst,
                val,
                src_ty,
                non_zero,
            } => self.emit_ctz(fid, *dst, *val, src_ty.byte_size(), *non_zero),
            IrInst::Phi { .. } => {}
            IrInst::ConstInt { dst, ty, val } => {
                if self.elided_consts.contains(dst) {
                    return Ok(());
                }
                if let Some(dst_r) = self.dst_reg(*dst) {
                    let _ = self.try_emit_inst_to_reg(fid, inst, dst_r)?;
                    let sz = type_size(self.program, ty);
                    if sz < 4 && !dst_r.starts_with('a') {
                        self.zext_reg_bits.insert(*dst, (sz * 8) as u8);
                    }
                } else {
                    let sz = type_size(self.program, ty);
                    let d_ea = self.fmt_bss_ea(self.val_addr(fid, *dst));
                    let s = sz_suf(sz);
                    let masked = (*val as u32)
                        & match sz {
                            1 => 0xFF,
                            2 => 0xFFFF,
                            _ => 0xFFFF_FFFF,
                        };
                    if masked == 0 {
                        let _ = writeln!(self.asm, "    clr.{s} {d_ea}");
                    } else {
                        let _ = writeln!(self.asm, "    move.{s} #${masked:08X}, {d_ea}");
                    }
                }
            }
            IrInst::ConstBool { dst, val } => {
                if self.elided_consts.contains(dst) {
                    return Ok(());
                }
                if let Some(dst_r) = self.dst_reg(*dst) {
                    let _ = self.try_emit_inst_to_reg(fid, inst, dst_r)?;
                    if !dst_r.starts_with('a') {
                        self.zext_reg_bits.insert(*dst, 1);
                    }
                } else {
                    let d_ea = self.fmt_bss_ea(self.val_addr(fid, *dst));
                    if *val {
                        let _ = writeln!(self.asm, "    move.b #$01, {d_ea}");
                    } else {
                        let _ = writeln!(self.asm, "    clr.b {d_ea}");
                    }
                }
            }
            IrInst::FixedInt {
                dst,
                val,
                base,
                frac_bits,
            } => self.emit_fixed_int(fid, *dst, *val, *base, *frac_bits),
            IrInst::LoadLocal { dst, slot, ty } => {
                if self.zero_copy_load_vals.contains(dst) {
                    return Ok(());
                }
                let sz = type_size(self.program, ty);
                if let Some(dst_r) = self.dst_reg(*dst) {
                    if let Some(&src_r) = self.cur_slot_regs.get(slot) {
                        if dst_r.starts_with('a') {
                            if src_r != dst_r {
                                let _ = writeln!(self.asm, "    movea.l {src_r}, {dst_r}");
                            }
                        } else if src_r != dst_r {
                            let s = sz_suf(sz);
                            let _ = writeln!(self.asm, "    move.{s} {src_r}, {dst_r}");
                        }
                    } else {
                        let s_ea = self.fmt_bss_ea(self.slot_addr(fid, *slot));
                        if dst_r.starts_with('a') {
                            let _ = writeln!(self.asm, "    movea.l {s_ea}, {dst_r}");
                        } else {
                            let s = sz_suf(sz);
                            let _ = writeln!(self.asm, "    move.{s} {s_ea}, {dst_r}");
                        }
                    }
                } else {
                    let d = self.val_addr(fid, *dst);
                    if let Some(&r) = self.cur_slot_regs.get(slot) {
                        self.emit_store_reg(r, d, sz);
                    } else {
                        let s = self.slot_addr(fid, *slot);
                        self.emit_copy_bytes(d, s, sz);
                    }
                }
            }
            IrInst::StoreLocal { slot, val, ty } => {
                let sz = type_size(self.program, ty);
                if let Some(&r) = self.cur_slot_regs.get(slot) {
                    if r.starts_with('a') || sz == 4 {
                        self.emit_load_val_reg(r, fid, *val, sz, false);
                    } else if let Some(&(c, _)) = self.fn_consts.get(val) {
                        let masked = (c as u32) & if sz == 1 { 0xFF } else { 0xFFFF };
                        if masked <= 127 {
                            let _ = writeln!(self.asm, "    moveq #{masked}, {r}");
                        } else {
                            let s = sz_suf(sz);
                            let _ = writeln!(self.asm, "    move.{s} #${masked:08X}, {r}");
                        }
                    } else if let Some(src_r) = self.val_reg(*val) {
                        if src_r != r {
                            let s = sz_suf(sz);
                            let _ = writeln!(self.asm, "    move.{s} {src_r}, {r}");
                        }
                    } else {
                        let s = sz_suf(sz);
                        let v_ea = self.fmt_bss_ea(self.val_addr(fid, *val));
                        let _ = writeln!(self.asm, "    move.{s} {v_ea}, {r}");
                    }
                    self.bb_val_regs.retain(|_, &mut reg| reg != r);
                } else {
                    let d = self.slot_addr(fid, *slot);
                    self.emit_copy_val_to_addr(d, fid, *val, sz);
                }
            }
            IrInst::AddrLocal { dst, slot } => {
                self.emit_static_addr(fid, *dst, regalloc::RematAddr::Local(*slot));
            }
            IrInst::AddrGlobal { dst, global } => {
                self.emit_static_addr(fid, *dst, regalloc::RematAddr::Global(*global));
            }
            IrInst::AddrFn { dst, target } => self.emit_addr_fn(fid, *dst, target),
            IrInst::FieldAddr {
                dst,
                base,
                byte_offset,
            } => self.emit_field_addr(fid, *dst, *base, *byte_offset),
            IrInst::IndexAddr {
                dst,
                base,
                index,
                elem_size,
                len,
                ..
            } => self.emit_index_addr(fid, *dst, *base, *index, *elem_size, *len),
            IrInst::MakeSlice { dst, ptr, len, .. } => {
                let d = self.val_addr(fid, *dst);
                let p_ea = self.val_ea(fid, *ptr);
                let l_ea = self.val_ea(fid, *len);
                let d_ea = self.fmt_bss_ea(d);
                let d4_ea = self.fmt_bss_ea(d + 4);
                let _ = writeln!(self.asm, "    move.l {p_ea}, {d_ea}");
                let _ = writeln!(self.asm, "    move.w {l_ea}, {d4_ea}");
            }
            IrInst::SlicePtr { dst, slice, .. } => {
                let s_ea = self.fmt_bss_ea(self.val_addr(fid, *slice));
                if let Some(dst_r) = self.dst_reg(*dst) {
                    let _ = writeln!(self.asm, "    movea.l {s_ea}, {dst_r}");
                } else {
                    let d_ea = self.fmt_bss_ea(self.val_addr(fid, *dst));
                    let _ = writeln!(self.asm, "    move.l {s_ea}, {d_ea}");
                }
            }
            IrInst::SliceLen { dst, slice, .. } => {
                let d_ea = self.dst_ea(fid, *dst);
                let s4_ea = self.fmt_bss_ea(self.val_addr(fid, *slice) + 4);
                let _ = writeln!(self.asm, "    move.w {s4_ea}, {d_ea}");
            }
            IrInst::LoadPtr {
                dst,
                addr,
                ty,
                volatile,
                ..
            } => self.emit_load_ptr_inst(fid, *dst, *addr, ty, *volatile),
            IrInst::StorePtr {
                addr,
                val,
                ty,
                volatile,
                ..
            } => self.emit_store_ptr_inst(fid, *addr, *val, ty, *volatile),
            IrInst::MemCopy {
                dst_addr,
                src_addr,
                len,
            } => self.emit_mem_copy(fid, *dst_addr, *src_addr, *len),
            IrInst::MemSet { dst_addr, val, len } => self.emit_mem_set(fid, *dst_addr, *val, *len),
            IrInst::MemFill {
                dst_addr,
                elem_size,
                count,
            } => self.emit_mem_fill(fid, *dst_addr, *elem_size, *count),
            IrInst::BinOp {
                dst,
                op,
                lhs,
                rhs,
                ty,
                ..
            } => self.emit_binop(fid, *dst, *op, *lhs, *rhs, ty)?,
            IrInst::UnOp {
                dst, op, val, ty, ..
            } => self.emit_unop(fid, *dst, *op, *val, ty),
            IrInst::Cast {
                dst,
                val,
                from_ty,
                to_ty,
                ..
            } => self.emit_cast(fid, *dst, *val, from_ty, to_ty),
            IrInst::Call {
                dst, func, args, ..
            } => self.emit_call(fid, *dst, *func, args),
            IrInst::CallIndirect {
                dst,
                addr,
                sig,
                args,
            } => self.emit_call_indirect(fid, *dst, *addr, *sig, args)?,
            IrInst::ExternCall {
                dst,
                extern_fn,
                args,
            } => self.emit_extern_call(fid, *dst, *extern_fn, args)?,
            IrInst::StateTag {
                dst,
                machine_addr,
                machine_id,
            } => self.emit_state_tag(fid, *dst, *machine_addr, *machine_id),
            IrInst::StateTransition {
                machine_id,
                machine_addr,
                to_state,
                ..
            } => self.emit_state_transition(fid, *machine_id, *machine_addr, *to_state),
            IrInst::StateDispatch {
                dst,
                machine_id,
                method,
                machine_addr,
                args,
            } => self.emit_state_dispatch(fid, *dst, *machine_id, method, *machine_addr, args),
            IrInst::CriticalEnter => self.emit_critical_enter(),
            IrInst::CriticalExit => self.emit_critical_exit(),
            IrInst::InlineAsm(asm) => self.emit_inline_asm(fid, asm),
            IrInst::PoolAlloc {
                dst,
                pool_addr,
                init_addr,
                elem_size,
                capacity,
            } => self.emit_pool_alloc(fid, *dst, *pool_addr, *init_addr, *elem_size, *capacity),
            IrInst::PoolFree {
                pool_addr,
                handle,
                elem_size,
                capacity,
                ..
            } => self.emit_pool_free(fid, *pool_addr, *handle, *elem_size, *capacity),
            IrInst::PoolElemAddr {
                dst,
                pool_addr,
                handle,
                elem_size,
                capacity,
                ..
            } => self.emit_pool_elem_addr(fid, *dst, *pool_addr, *handle, *elem_size, *capacity),
            IrInst::QueuePush {
                dst,
                queue_addr,
                val,
                elem_ty,
                capacity,
            } => self.emit_queue_push(fid, *dst, *queue_addr, *val, elem_ty, *capacity),
            IrInst::QueuePop {
                dst,
                queue_addr,
                out_addr,
                elem_size,
                capacity,
            } => self.emit_queue_pop(fid, *dst, *queue_addr, *out_addr, *elem_size, *capacity),
            IrInst::QueueIsEmpty {
                dst,
                queue_addr,
                elem_size,
                capacity,
            } => self.emit_queue_is_empty(fid, *dst, *queue_addr, *elem_size, *capacity),
            IrInst::QueueLen {
                dst,
                queue_addr,
                elem_size,
                capacity,
            } => self.emit_queue_len(fid, *dst, *queue_addr, *elem_size, *capacity),
            IrInst::DelayCycles { cycles } => self.emit_delay_cycles(*cycles),
            IrInst::Assert { cond, .. } | IrInst::Check { cond, .. } => {
                if let Some(&(c, _)) = self.fn_consts.get(cond) {
                    if c == 0 {
                        let _ = writeln!(self.asm, "    jmp __aun_halt");
                    }
                } else {
                    let c_ea = self.val_ea(fid, *cond);
                    let ok = self.fresh_lbl("assert_ok");
                    let _ = writeln!(
                        self.asm,
                        "    tst.b {c_ea}\n    bne {ok}\n    jmp __aun_halt\n{ok}:"
                    );
                }
            }
            IrInst::Panic { .. } => {
                let _ = writeln!(self.asm, "    jmp __aun_halt");
            }
            other => {
                return Err(format!(
                    "aun-m68k: unsupported IR instruction `{other:?}` in `{}`",
                    self.program.functions[fid as usize].name
                ));
            }
        }
        Ok(())
    }

    /// Attempts to emit `inst` writing its scalar result directly into callee-saved register
    /// `dst_reg` (eliminating the RAM store + reload of an immediately following `StoreLocal`).
    fn try_emit_inst_to_reg(
        &mut self,
        fid: u32,
        inst: &IrInst,
        dst_reg: &'static str,
    ) -> Result<bool, String> {
        match inst {
            IrInst::ConstInt { ty, val, .. } => {
                let sz = type_size(self.program, ty);
                let masked = (*val as u32)
                    & match sz {
                        1 => 0xFF,
                        2 => 0xFFFF,
                        _ => 0xFFFF_FFFF,
                    };
                self.emit_load_imm32(dst_reg, masked);
                Ok(true)
            }
            IrInst::ConstBool { val, .. } => {
                let v = u8::from(*val);
                let _ = writeln!(self.asm, "    moveq #{v}, {dst_reg}");
                Ok(true)
            }
            IrInst::BinOp {
                op, lhs, rhs, ty, ..
            } if matches!(
                op,
                IrBinOp::Add | IrBinOp::Sub | IrBinOp::BitAnd | IrBinOp::BitOr | IrBinOp::BitXor
            ) =>
            {
                self.emit_alu_binop_to_reg(fid, None, dst_reg, *op, *lhs, *rhs, ty);
                Ok(true)
            }
            _ => Ok(false),
        }
    }
}

fn prepare_m68k_mir(program: &IrProgram, opts: &CompileOptions) -> aun_ir::pipeline::PreparedIr {
    let prep = aun_ir::pipeline::PrepareOptions::from_checks(
        opts.release,
        opts.check_overflow,
        opts.check_bounds,
        opts.check_transitions,
        opts.check_bank,
        opts.check_asserts,
        opts.check_range,
    );
    let config = TargetArch::M68k.opt_profile().opt_config;
    let costs = crate::cost_model::M68kCostModel(aun_ir::DefaultCostModel::from_config(&config));
    aun_ir::pipeline::prepare_with_cost_model_and_hook(
        program,
        TargetArch::M68k,
        &prep,
        &costs,
        |_| {},
    )
}

pub fn compile(program: &IrProgram, opts: CompileOptions) -> Result<M68kOutput, String> {
    let mut prog = prepare_m68k_mir(program, &opts);
    inline_labels::scope_copies(prog.as_program_mut());
    let layout = compute_layout(&prog, opts.code_origin, opts.x68k_exec)?;
    let even_params = mem::compute_program_even_params(&prog, &layout);
    let mut cg = Codegen::new(&prog, &layout, &even_params, &opts);
    cg.emit_program()?;
    let asm = crate::peephole::optimize_asm(&cg.asm);
    let assembled = assemble_m68k(
        &asm,
        layout.code_origin,
        layout.code_end,
        opts.md_header.as_ref(),
    )?;
    let x68k_x = if opts.x68k_exec {
        let entry_addr = assembled
            .symbols
            .get("__aun_start")
            .copied()
            .ok_or_else(|| "aun-m68k: missing `__aun_start` symbol for .X output".to_string())?;
        let text_end = assembled
            .symbols
            .get("__aun_text_end")
            .copied()
            .ok_or_else(|| "aun-m68k: missing `__aun_text_end` symbol for .X output".to_string())?
            as usize;
        let data_end = assembled
            .symbols
            .get("__aun_data_end")
            .copied()
            .ok_or_else(|| "aun-m68k: missing `__aun_data_end` symbol for .X output".to_string())?
            as usize;
        let mut img = assembled.bin.clone();
        if img.len() < data_end {
            img.resize(data_end, 0);
        }
        Some(aun_link::to_x68k_x(&aun_link::X68kExecInput {
            base_addr: 0,
            entry_addr,
            text: &img[..text_end],
            data: &img[text_end..data_end],
            bss_size: layout.bss_size,
            reloc_offsets: &assembled.relocs,
        })?)
    } else {
        None
    };
    let ram_bytes = if layout.x68k_exec {
        layout.data_bytes.len() as u32 + layout.bss_size
    } else {
        layout.ram_used_end.saturating_sub(layout.ram_start)
    };
    Ok(M68kOutput {
        variant: layout.variant,
        resident_bin: assembled.bin,
        elf_bytes: assembled.elf_bytes,
        md_rom: assembled.md_rom,
        x68k_x,
        asm_listing: asm,
        symbols: assembled.symbols,
        ram_bytes,
        max_stack_bytes: layout.max_stack_bytes,
        warnings: assembled.warnings,
    })
}
