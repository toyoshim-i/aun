use super::*;
use crate::layout::{PtrSpace, SlotRegion};
use aun_ir::*;
use std::fmt::Write;

impl<'a> Codegen<'a> {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn emit_inst(
        &mut self,
        func: &IrFunction,
        is_isr: bool,
        inst: &IrInst,
        const_vals: &HashMap<ValueId, i64>,
        const_mem_needed: &std::collections::HashSet<ValueId>,
        addr_mem_needed: &std::collections::HashSet<ValueId>,
        slice_mem_needed: &std::collections::HashSet<ValueId>,
        const_global: &HashMap<ValueId, u32>,
        local_ptr_slot: &HashMap<ValueId, SlotId>,
        const_field_addr: &HashMap<ValueId, u16>,
        u32_zext_vals: &std::collections::HashSet<ValueId>,
        const_slices: &HashMap<ValueId, (ValueId, ValueId)>,
        direct_call_loads: &HashMap<ValueId, SlotId>,
    ) -> Result<(), String> {
        let fid = func.id;
        match inst {
            IrInst::ConstInt { dst, ty, val } => {
                if !const_mem_needed.contains(dst) {
                    return Ok(());
                }
                let sz = self.program.type_size(ty);
                let loc = self.val_loc(fid, *dst);
                let mut u = *val as u64;
                for i in 0..sz {
                    self.emit_store_region_imm_byte(loc, i, (u & 0xFF) as u8);
                    u >>= 8;
                }
            }
            IrInst::ConstBool { dst, val } => {
                if !const_mem_needed.contains(dst) {
                    return Ok(());
                }
                let loc = self.val_loc(fid, *dst);
                self.emit_store_region_imm_byte(loc, 0, u8::from(*val));
            }
            IrInst::LoadLocal { dst, slot, ty } => {
                if direct_call_loads.contains_key(dst) {
                    return Ok(());
                }
                let sz = self.program.type_size(ty);
                let src = self.slot_loc(fid, *slot);
                let dloc = self.val_loc(fid, *dst);
                self.emit_copy_region(dloc, src, sz);
                let sp = self.slot_ptr_space(fid, *slot);
                let st = self.layout.slot_ptr_tags.get(&(fid, *slot)).copied();
                self.copy_val_ptr_tag(fid, *dst, sp, st);
            }
            IrInst::StoreLocal { slot, val, ty } => {
                let sz = self.program.type_size(ty);
                let dloc = self.slot_loc(fid, *slot);
                if let Some(&c) = const_vals.get(val) {
                    let mut u = c as u64;
                    for i in 0..sz {
                        self.emit_store_region_imm_byte(dloc, i, (u & 0xFF) as u8);
                        u >>= 8;
                    }
                } else {
                    let src = self.val_loc(fid, *val);
                    self.emit_copy_region(dloc, src, sz);
                }
                let sp = self.val_ptr_space(fid, *val);
                let vt = self.layout.val_ptr_tags.get(&(fid, *val)).copied();
                self.copy_slot_ptr_tag(fid, *slot, sp, vt);
            }
            IrInst::AddrLocal { dst, slot } => {
                if !addr_mem_needed.contains(dst) {
                    return Ok(());
                }
                let dloc = self.val_loc(fid, *dst);
                let (addr, sp) = match self.slot_loc(fid, *slot) {
                    SlotRegion::Data(a) => (a as u16, PtrSpace::Data),
                    SlotRegion::IData(a) => (a as u16, PtrSpace::IData),
                    SlotRegion::XData(a) => (a, PtrSpace::XData),
                };
                self.emit_store_region_imm_byte(dloc, 0, (addr & 0xFF) as u8);
                self.emit_store_region_imm_byte(dloc, 1, (addr >> 8) as u8);
                self.copy_val_ptr_tag(fid, *dst, sp, None);
            }
            IrInst::AddrGlobal { dst, global } => {
                if !addr_mem_needed.contains(dst) {
                    return Ok(());
                }
                let dloc = self.val_loc(fid, *dst);
                let ga = self.layout.global(*global);
                if let Some(ref lbl) = ga.rom_label {
                    writeln!(self.asm, "    mov a, #lo({lbl})").unwrap();
                    self.emit_store_region_byte_a(dloc, 0);
                    writeln!(self.asm, "    mov a, #hi({lbl})").unwrap();
                    self.emit_store_region_byte_a(dloc, 1);
                } else {
                    self.emit_store_region_imm_byte(dloc, 0, (ga.addr & 0xFF) as u8);
                    self.emit_store_region_imm_byte(dloc, 1, (ga.addr >> 8) as u8);
                }
                self.copy_val_ptr_tag(fid, *dst, ga.space, None);
            }
            IrInst::AddrFn { dst, target } => {
                let dloc = self.val_loc(fid, *dst);
                let lbl = match target {
                    IrFnTarget::Fn(id) => fn_label(self.program, *id),
                    IrFnTarget::Extern(id) => {
                        format!("_{}", self.program.externs[*id as usize].name)
                    }
                };
                writeln!(self.asm, "    mov a, #lo({lbl})").unwrap();
                self.emit_store_region_byte_a(dloc, 0);
                writeln!(self.asm, "    mov a, #hi({lbl})").unwrap();
                self.emit_store_region_byte_a(dloc, 1);
                self.copy_val_ptr_tag(fid, *dst, PtrSpace::Code, None);
            }
            IrInst::FieldAddr {
                dst,
                base,
                byte_offset,
            } => {
                if const_field_addr.contains_key(dst) && !addr_mem_needed.contains(dst) {
                    return Ok(());
                }
                let dloc = self.val_loc(fid, *dst);
                let const_base = const_global
                    .get(base)
                    .and_then(|&gid| {
                        let ga = self.layout.global(gid);
                        ga.rom_label.is_none().then_some(ga.addr)
                    })
                    .or_else(|| {
                        local_ptr_slot
                            .get(base)
                            .map(|&s| match self.slot_loc(fid, s) {
                                SlotRegion::Data(a) | SlotRegion::IData(a) => a as u16,
                                SlotRegion::XData(a) => a,
                            })
                    })
                    .or_else(|| const_field_addr.get(base).copied());
                if let Some(base_addr) = const_base {
                    let eff = base_addr.wrapping_add(*byte_offset);
                    self.emit_store_region_imm_u64(dloc, eff as u64, 2);
                } else {
                    let bloc = self.val_loc(fid, *base);
                    if *byte_offset == 0 {
                        self.emit_copy_region(dloc, bloc, 2);
                    } else if let (SlotRegion::Data(ba), SlotRegion::Data(da)) = (bloc, dloc)
                        && da != ba.wrapping_add(1)
                    {
                        writeln!(self.asm, "    mov a, 0x{ba:02X}").unwrap();
                        writeln!(
                            self.asm,
                            "    add a, #0x{:02X}",
                            (*byte_offset & 0xFF) as u8
                        )
                        .unwrap();
                        writeln!(self.asm, "    mov 0x{da:02X}, a").unwrap();
                        writeln!(self.asm, "    mov a, 0x{:02X}", ba.wrapping_add(1)).unwrap();
                        writeln!(self.asm, "    addc a, #0x{:02X}", (*byte_offset >> 8) as u8)
                            .unwrap();
                        writeln!(self.asm, "    mov 0x{:02X}, a", da.wrapping_add(1)).unwrap();
                    } else {
                        self.emit_load_region_u16(bloc, R2, R3);
                        self.emit_add_r2r3_const(*byte_offset);
                        self.emit_store_region_u16(dloc, R2, R3);
                    }
                }
                let bsp = self.val_ptr_space(fid, *base);
                let bt = self.layout.val_ptr_tags.get(&(fid, *base)).copied();
                self.copy_val_ptr_tag(fid, *dst, bsp, bt);
            }
            IrInst::IndexAddr {
                dst,
                base,
                index,
                elem_size,
                len,
                ..
            } => {
                let iloc = self.val_loc(fid, *index);
                let isz = self.val_size_or(fid, *index, 1);
                let const_base = const_global
                    .get(base)
                    .and_then(|&gid| {
                        let ga = self.layout.global(gid);
                        ga.rom_label.is_none().then_some(ga.addr)
                    })
                    .or_else(|| {
                        local_ptr_slot
                            .get(base)
                            .map(|&s| match self.slot_loc(fid, s) {
                                SlotRegion::Data(a) | SlotRegion::IData(a) => a as u16,
                                SlotRegion::XData(a) => a,
                            })
                    })
                    .or_else(|| const_field_addr.get(base).copied());
                let dloc = self.val_loc(fid, *dst);
                if const_base.is_none()
                    && *elem_size == 1
                    && !(self.opts.check_bounds && *len > 0)
                    && let (SlotRegion::Data(ba), SlotRegion::Data(ia), SlotRegion::Data(da)) =
                        (self.val_loc(fid, *base), iloc, dloc)
                    && da != ba.wrapping_add(1)
                    && (isz == 1 || da != ia.wrapping_add(1))
                {
                    writeln!(self.asm, "    mov a, 0x{ba:02X}").unwrap();
                    writeln!(self.asm, "    add a, 0x{ia:02X}").unwrap();
                    writeln!(self.asm, "    mov 0x{da:02X}, a").unwrap();
                    writeln!(self.asm, "    mov a, 0x{:02X}", ba.wrapping_add(1)).unwrap();
                    if isz >= 2 {
                        writeln!(self.asm, "    addc a, 0x{:02X}", ia.wrapping_add(1)).unwrap();
                    } else {
                        writeln!(self.asm, "    addc a, #0x00").unwrap();
                    }
                    writeln!(self.asm, "    mov 0x{:02X}, a", da.wrapping_add(1)).unwrap();
                } else if let Some(base_addr) = const_base
                    && *elem_size == 1
                    && isz == 1
                    && !(self.opts.check_bounds && *len > 0)
                {
                    self.emit_load_region_byte_a(iloc, 0);
                    writeln!(self.asm, "    add a, #0x{:02X}", (base_addr & 0xFF) as u8).unwrap();
                    writeln!(self.asm, "    mov r2, a").unwrap();
                    writeln!(self.asm, "    clr a").unwrap();
                    writeln!(self.asm, "    addc a, #0x{:02X}", (base_addr >> 8) as u8).unwrap();
                    writeln!(self.asm, "    mov r3, a").unwrap();
                    self.emit_store_region_u16(dloc, R2, R3);
                } else {
                    self.emit_load_region_byte_rn(iloc, 0, R2);
                    if isz >= 2 {
                        self.emit_load_region_byte_rn(iloc, 1, R3);
                    } else {
                        writeln!(self.asm, "    mov r3, #0x00").unwrap();
                    }
                    if self.opts.check_bounds && *len > 0 {
                        let ok = self.fresh_lbl("bnd_ok");
                        self.emit_cmp_u16_r2r3_const(*len as u16);
                        writeln!(self.asm, "    jc {ok}").unwrap();
                        writeln!(self.asm, "    sjmp $").unwrap();
                        writeln!(self.asm, "{ok}:").unwrap();
                    }
                    if *elem_size != 1 {
                        self.emit_mul_r2r3_const(*elem_size);
                    }
                    if let Some(base_addr) = const_base {
                        self.emit_add_r2r3_const(base_addr);
                    } else {
                        let bloc = self.val_loc(fid, *base);
                        self.emit_load_region_u16(bloc, R4, R5);
                        writeln!(self.asm, "    mov a, r2").unwrap();
                        writeln!(self.asm, "    add a, r4").unwrap();
                        writeln!(self.asm, "    mov r2, a").unwrap();
                        writeln!(self.asm, "    mov a, r3").unwrap();
                        writeln!(self.asm, "    addc a, r5").unwrap();
                        writeln!(self.asm, "    mov r3, a").unwrap();
                    }
                    self.emit_store_region_u16(dloc, R2, R3);
                }
                let bsp = self.val_ptr_space(fid, *base);
                let bt = self.layout.val_ptr_tags.get(&(fid, *base)).copied();
                self.copy_val_ptr_tag(fid, *dst, bsp, bt);
            }
            IrInst::LoadPtr {
                dst,
                addr,
                ty,
                volatile,
            } => {
                let sz = self.program.type_size(ty);
                let dloc = self.val_loc(fid, *dst);
                if let Some(&gid) = const_global.get(addr) {
                    let ga = self.layout.global(gid);
                    match ga.space {
                        PtrSpace::Data | PtrSpace::XData if ga.rom_label.is_none() => {
                            let src_reg = if ga.space == PtrSpace::Data {
                                SlotRegion::Data(ga.addr as u8)
                            } else {
                                SlotRegion::XData(ga.addr)
                            };
                            if *volatile && ga.space == PtrSpace::XData && sz == 1 {
                                writeln!(self.asm, "    mov dptr, #0x{:04X}", ga.addr).unwrap();
                                writeln!(self.asm, "    movx a, @dptr ; volatile").unwrap();
                                self.emit_store_region_byte_a(dloc, 0);
                            } else {
                                self.emit_copy_region(dloc, src_reg, sz);
                            }
                            if sz == 2 {
                                let sp_d = self.val_ptr_space(fid, *dst);
                                self.copy_val_ptr_tag(fid, *dst, sp_d, None);
                            }
                            return Ok(());
                        }
                        _ => {}
                    }
                }
                if let Some(&src_slot) = local_ptr_slot.get(addr) {
                    let sreg = self.slot_loc(fid, src_slot);
                    self.emit_copy_region(dloc, sreg, sz);
                    let sp_s = self.slot_ptr_space(fid, src_slot);
                    let st_s = self.layout.slot_ptr_tags.get(&(fid, src_slot)).copied();
                    self.copy_val_ptr_tag(fid, *dst, sp_s, st_s);
                    return Ok(());
                }
                let aloc = self.val_loc(fid, *addr);
                let sp = self.val_ptr_space(fid, *addr);
                let tl = self.layout.val_ptr_tags.get(&(fid, *addr)).copied();
                if sp == PtrSpace::XData
                    && tl.is_none()
                    && sz == 1
                    && let SlotRegion::Data(da) = aloc
                {
                    writeln!(self.asm, "    mov dpl, 0x{da:02X}").unwrap();
                    writeln!(self.asm, "    mov dph, 0x{:02X}", da.wrapping_add(1)).unwrap();
                    if *volatile {
                        writeln!(self.asm, "    movx a, @dptr ; volatile").unwrap();
                    } else {
                        writeln!(self.asm, "    movx a, @dptr").unwrap();
                    }
                    self.emit_store_region_byte_a(dloc, 0);
                } else {
                    self.emit_load_region_u16(aloc, R2, R3);
                    self.emit_load_from_ptr(sp, tl, dloc, sz, *volatile);
                }
                if let Some(&src_slot) = local_ptr_slot.get(addr) {
                    let sp_s = self.slot_ptr_space(fid, src_slot);
                    let st_s = self.layout.slot_ptr_tags.get(&(fid, src_slot)).copied();
                    self.copy_val_ptr_tag(fid, *dst, sp_s, st_s);
                } else if self.program.type_size(ty) == 2 {
                    let sp_d = self.val_ptr_space(fid, *dst);
                    self.copy_val_ptr_tag(fid, *dst, sp_d, None);
                }
            }
            IrInst::StorePtr {
                addr,
                val,
                ty,
                volatile: _,
            } => {
                let sz = self.program.type_size(ty);
                let vloc = if const_vals.contains_key(val) {
                    self.layout
                        .val_locs
                        .get(&(fid, *val))
                        .copied()
                        .unwrap_or(SlotRegion::Data(0))
                } else {
                    self.val_loc(fid, *val)
                };
                if let Some(&dst_slot) = local_ptr_slot.get(addr) {
                    let sp_v = self.val_ptr_space(fid, *val);
                    let vt = self.layout.val_ptr_tags.get(&(fid, *val)).copied();
                    self.copy_slot_ptr_tag(fid, dst_slot, sp_v, vt);
                }
                if let Some(&gid) = const_global.get(addr) {
                    let ga = self.layout.global(gid);
                    match ga.space {
                        PtrSpace::Data | PtrSpace::XData if ga.rom_label.is_none() => {
                            let dst_reg = if ga.space == PtrSpace::Data {
                                SlotRegion::Data(ga.addr as u8)
                            } else {
                                SlotRegion::XData(ga.addr)
                            };
                            if let Some(&c) = const_vals.get(val) {
                                for b in 0..sz {
                                    self.emit_store_region_imm_byte(
                                        dst_reg,
                                        b,
                                        ((c as u64) >> (b * 8)) as u8,
                                    );
                                }
                            } else {
                                self.emit_copy_region(dst_reg, vloc, sz);
                            }
                            return Ok(());
                        }
                        _ => {}
                    }
                }
                if let Some(&dst_slot) = local_ptr_slot.get(addr) {
                    let dst_reg = self.slot_loc(fid, dst_slot);
                    if let Some(&c) = const_vals.get(val) {
                        for b in 0..sz {
                            self.emit_store_region_imm_byte(
                                dst_reg,
                                b,
                                ((c as u64) >> (b * 8)) as u8,
                            );
                        }
                    } else {
                        self.emit_copy_region(dst_reg, vloc, sz);
                    }
                    return Ok(());
                }
                let aloc = self.val_loc(fid, *addr);
                let sp = self.val_ptr_space(fid, *addr);
                let tl = self.layout.val_ptr_tags.get(&(fid, *addr)).copied();
                if sp == PtrSpace::XData
                    && tl.is_none()
                    && sz == 1
                    && let SlotRegion::Data(da) = aloc
                    && (const_vals.contains_key(val) || !matches!(vloc, SlotRegion::XData(_)))
                {
                    writeln!(self.asm, "    mov dpl, 0x{da:02X}").unwrap();
                    writeln!(self.asm, "    mov dph, 0x{:02X}", da.wrapping_add(1)).unwrap();
                    if let Some(&c) = const_vals.get(val) {
                        let b = c as u8;
                        if b == 0 {
                            writeln!(self.asm, "    clr a").unwrap();
                        } else {
                            writeln!(self.asm, "    mov a, #0x{b:02X}").unwrap();
                        }
                    } else {
                        self.emit_load_region_byte_a(vloc, 0);
                    }
                    writeln!(self.asm, "    movx @dptr, a").unwrap();
                } else {
                    self.emit_load_region_u16(aloc, R2, R3);
                    if sz <= 4
                        && let Some(&c) = const_vals.get(val)
                    {
                        self.emit_store_imm_to_ptr(sp, tl, c as u64, sz);
                    } else {
                        self.emit_store_to_ptr(sp, tl, vloc, sz);
                    }
                }
            }
            IrInst::MakeSlice { dst, ptr, len, .. } => {
                if const_slices.contains_key(dst) && !slice_mem_needed.contains(dst) {
                    return Ok(());
                }
                let dloc = self.val_loc(fid, *dst);
                let ploc = self.val_loc(fid, *ptr);
                let lloc = self.val_loc(fid, *len);
                self.emit_copy_region(dloc, ploc, 2);
                self.emit_load_region_u16(lloc, R2, R3);
                self.emit_store_region_byte_rn(dloc, 2, R2);
                self.emit_store_region_byte_rn(dloc, 3, R3);
                let sp = self.val_ptr_space(fid, *ptr);
                let pt = self.layout.val_ptr_tags.get(&(fid, *ptr)).copied();
                self.copy_val_ptr_tag(fid, *dst, sp, pt);
            }
            IrInst::SlicePtr { dst, slice, .. } => {
                let dloc = self.val_loc(fid, *dst);
                let sloc = self.val_loc(fid, *slice);
                self.emit_copy_region(dloc, sloc, 2);
                let sp = self.val_ptr_space(fid, *slice);
                let st = self.layout.val_ptr_tags.get(&(fid, *slice)).copied();
                self.copy_val_ptr_tag(fid, *dst, sp, st);
            }
            IrInst::SliceLen { dst, slice } => {
                let dloc = self.val_loc(fid, *dst);
                let sloc = self.val_loc(fid, *slice);
                self.emit_load_region_byte_a(sloc, 2);
                self.emit_store_region_byte_a(dloc, 0);
                self.emit_load_region_byte_a(sloc, 3);
                self.emit_store_region_byte_a(dloc, 1);
            }
            IrInst::MemSet { dst_addr, val, len } => {
                if *len == 0 {
                    return Ok(());
                }
                let aloc = self.val_loc(fid, *dst_addr);
                let vloc = self.val_loc(fid, *val);
                let sp = self.val_ptr_space(fid, *dst_addr);
                self.emit_load_region_u16(aloc, R2, R3);
                self.emit_load_region_byte_rn(vloc, 0, R4);
                match sp {
                    PtrSpace::Data | PtrSpace::IData if *len <= 256 => {
                        let lp = self.fresh_lbl("mset_d");
                        writeln!(self.asm, "    mov a, r2").unwrap();
                        writeln!(self.asm, "    mov r0, a").unwrap();
                        writeln!(self.asm, "    mov r7, #0x{:02X}", *len as u8).unwrap();
                        writeln!(self.asm, "{lp}:").unwrap();
                        writeln!(self.asm, "    mov a, r4").unwrap();
                        writeln!(self.asm, "    mov @r0, a").unwrap();
                        writeln!(self.asm, "    inc r0").unwrap();
                        writeln!(self.asm, "    djnz r7, {lp}").unwrap();
                    }
                    _ => {
                        self.used_helpers.insert("__aun_memset_x");
                        writeln!(self.asm, "    mov r6, #0x{:02X}", (*len & 0xFF) as u8).unwrap();
                        writeln!(self.asm, "    mov r7, #0x{:02X}", (*len >> 8) as u8).unwrap();
                        writeln!(self.asm, "    lcall __aun_memset_x").unwrap();
                    }
                }
            }
            IrInst::MemCopy {
                dst_addr,
                src_addr,
                len,
            } => {
                if *len == 0 {
                    return Ok(());
                }
                let sloc = self.val_loc(fid, *src_addr);
                let dloc = self.val_loc(fid, *dst_addr);
                let ssp = self.val_ptr_space(fid, *src_addr);
                let dsp = self.val_ptr_space(fid, *dst_addr);
                self.emit_load_region_u16(sloc, R2, R3);
                self.emit_load_region_u16(dloc, R4, R5);
                self.emit_space_memcpy(ssp, dsp, *len);
            }
            IrInst::MemFill {
                dst_addr,
                elem_size,
                count,
            } => {
                if *count <= 1 || *elem_size == 0 {
                    return Ok(());
                }
                let total_tail = elem_size * (*count - 1);
                let dloc = self.val_loc(fid, *dst_addr);
                let dsp = self.val_ptr_space(fid, *dst_addr);
                self.emit_load_region_u16(dloc, R2, R3);
                writeln!(self.asm, "    mov a, r2").unwrap();
                writeln!(self.asm, "    add a, #0x{:02X}", (*elem_size & 0xFF) as u8).unwrap();
                writeln!(self.asm, "    mov r4, a").unwrap();
                writeln!(self.asm, "    mov a, r3").unwrap();
                writeln!(self.asm, "    addc a, #0x{:02X}", (*elem_size >> 8) as u8).unwrap();
                writeln!(self.asm, "    mov r5, a").unwrap();
                match dsp {
                    PtrSpace::Data | PtrSpace::IData => {
                        let lp = self.fresh_lbl("mfill_d");
                        writeln!(self.asm, "    mov a, r2").unwrap();
                        writeln!(self.asm, "    mov r0, a").unwrap();
                        writeln!(self.asm, "    mov a, r4").unwrap();
                        writeln!(self.asm, "    mov r1, a").unwrap();
                        writeln!(self.asm, "    mov r7, #0x{:02X}", total_tail as u8).unwrap();
                        writeln!(self.asm, "{lp}:").unwrap();
                        writeln!(self.asm, "    mov a, @r0").unwrap();
                        writeln!(self.asm, "    mov @r1, a").unwrap();
                        writeln!(self.asm, "    inc r0").unwrap();
                        writeln!(self.asm, "    inc r1").unwrap();
                        writeln!(self.asm, "    djnz r7, {lp}").unwrap();
                    }
                    _ => {
                        self.used_helpers.insert("__aun_memcpy_xx");
                        writeln!(self.asm, "    mov r6, #0x{:02X}", (total_tail & 0xFF) as u8)
                            .unwrap();
                        writeln!(self.asm, "    mov r7, #0x{:02X}", (total_tail >> 8) as u8)
                            .unwrap();
                        writeln!(self.asm, "    lcall __aun_memcpy_xx").unwrap();
                    }
                }
            }
            IrInst::UnOp {
                dst, op, ty, val, ..
            } => {
                let sz = self.program.type_size(ty);
                let vloc = if const_vals.contains_key(val) {
                    self.layout
                        .val_locs
                        .get(&(fid, *val))
                        .copied()
                        .unwrap_or(SlotRegion::Data(0))
                } else {
                    self.val_loc(fid, *val)
                };
                let dloc = self.val_loc(fid, *dst);
                match op {
                    IrUnOp::Not if *ty == IrType::Bool => {
                        self.emit_load_region_byte_a(vloc, 0);
                        writeln!(self.asm, "    xrl a, #0x01").unwrap();
                        self.emit_store_region_byte_a(dloc, 0);
                    }
                    IrUnOp::Not => {
                        for i in 0..sz {
                            self.emit_load_region_byte_a(vloc, i);
                            writeln!(self.asm, "    cpl a").unwrap();
                            self.emit_store_region_byte_a(dloc, i);
                        }
                    }
                    IrUnOp::Neg => {
                        writeln!(self.asm, "    setb c").unwrap();
                        for i in 0..sz {
                            self.emit_load_region_byte_a(vloc, i);
                            writeln!(self.asm, "    cpl a").unwrap();
                            writeln!(self.asm, "    addc a, #0x00").unwrap();
                            self.emit_store_region_byte_a(dloc, i);
                        }
                    }
                }
            }
            IrInst::Cast {
                dst,
                val,
                from_ty,
                to_ty,
            } => {
                let fsz = self.program.type_size(from_ty);
                let tsz = self.program.type_size(to_ty);
                let vloc = self.val_loc(fid, *val);
                let dloc = self.val_loc(fid, *dst);
                let fixed_shift: i8 = match (from_ty, to_ty) {
                    (IrType::Int(_), IrType::Fixed { frac_bits, .. }) => *frac_bits as i8,
                    (IrType::Fixed { frac_bits, .. }, IrType::Int(_)) => -(*frac_bits as i8),
                    (IrType::Fixed { frac_bits: f1, .. }, IrType::Fixed { frac_bits: f2, .. }) => {
                        (*f2 as i8) - (*f1 as i8)
                    }
                    _ => 0,
                };
                if *to_ty == IrType::Bool {
                    writeln!(self.asm, "    mov r7, #0x00").unwrap();
                    for i in 0..fsz {
                        self.emit_load_region_byte_a(vloc, i);
                        writeln!(self.asm, "    orl a, r7").unwrap();
                        writeln!(self.asm, "    mov r7, a").unwrap();
                    }
                    writeln!(self.asm, "    mov a, r7").unwrap();
                    let nz = self.fresh_lbl("cbool");
                    writeln!(self.asm, "    jz {nz}").unwrap();
                    writeln!(self.asm, "    mov a, #0x01").unwrap();
                    writeln!(self.asm, "{nz}:").unwrap();
                    self.emit_store_region_byte_a(dloc, 0);
                } else if fixed_shift < 0 {
                    let amount = (-fixed_shift) as u8;
                    self.emit_shift_const_into(
                        (vloc, fsz),
                        (dloc, tsz),
                        IrBinOp::Shr,
                        is_signed_ty(from_ty),
                        amount,
                    );
                } else {
                    let copy_bytes = fsz.min(tsz);
                    self.emit_copy_region(dloc, vloc, copy_bytes);
                    if tsz > fsz {
                        if is_signed_ty(from_ty) {
                            let pos = self.fresh_lbl("sext_p");
                            let dn = self.fresh_lbl("sext_d");
                            self.emit_load_region_byte_a(vloc, fsz - 1);
                            writeln!(self.asm, "    jnb ACC.7, {pos}").unwrap();
                            writeln!(self.asm, "    mov a, #0xFF").unwrap();
                            writeln!(self.asm, "    sjmp {dn}").unwrap();
                            writeln!(self.asm, "{pos}:").unwrap();
                            writeln!(self.asm, "    clr a").unwrap();
                            writeln!(self.asm, "{dn}:").unwrap();
                            for i in fsz..tsz {
                                self.emit_store_region_byte_a(dloc, i);
                            }
                        } else {
                            for i in fsz..tsz {
                                self.emit_store_region_imm_byte(dloc, i, 0);
                            }
                        }
                    }
                    if fixed_shift > 0 {
                        self.emit_shift_const(
                            dloc,
                            dloc,
                            tsz,
                            IrBinOp::Shl,
                            is_signed_ty(to_ty),
                            fixed_shift as u8,
                        );
                    }
                }
                if fsz == 2 && tsz == 2 {
                    let sp = self.val_ptr_space(fid, *val);
                    let vt = self.layout.val_ptr_tags.get(&(fid, *val)).copied();
                    self.copy_val_ptr_tag(fid, *dst, sp, vt);
                }
            }
            IrInst::FixedInt {
                dst,
                val,
                base,
                frac_bits,
            } => {
                let sz = base.byte_size();
                let vloc = self.val_loc(fid, *val);
                let dloc = self.val_loc(fid, *dst);
                self.emit_shift_const(vloc, dloc, sz, IrBinOp::Shr, base.is_signed(), *frac_bits);
            }
            IrInst::BinOp {
                dst,
                op,
                mode,
                ty,
                lhs,
                rhs,
                ..
            } => {
                self.emit_binop(
                    fid,
                    *dst,
                    *op,
                    *mode,
                    ty,
                    *lhs,
                    *rhs,
                    const_vals,
                    u32_zext_vals,
                )?;
            }
            IrInst::CriticalEnter => {
                let dis = self
                    .program
                    .target
                    .as_ref()
                    .and_then(|t| t.interrupt_controllers.first())
                    .map(|ic| ic.disable_asm.as_str())
                    .unwrap_or("clr EA");
                if !is_isr {
                    writeln!(self.asm, "    {dis}").unwrap();
                }
            }
            IrInst::CriticalExit => {
                let en = self
                    .program
                    .target
                    .as_ref()
                    .and_then(|t| t.interrupt_controllers.first())
                    .map(|ic| ic.enable_asm.as_str())
                    .unwrap_or("setb EA");
                if !is_isr {
                    writeln!(self.asm, "    {en}").unwrap();
                }
            }
            IrInst::InlineAsm(asm) => {
                let InlineAsmInst {
                    template,
                    inputs,
                    outputs,
                    dst,
                    ..
                } = asm.as_ref();
                let reg_sfrs = |reg: &str| -> Result<&'static [&'static str], String> {
                    match reg.to_ascii_lowercase().as_str() {
                        "a" | "acc" => Ok(&["acc"]),
                        "b" => Ok(&["b"]),
                        "r0" => Ok(&["0x00"]),
                        "r1" => Ok(&["0x01"]),
                        "r2" => Ok(&["0x02"]),
                        "r3" => Ok(&["0x03"]),
                        "r4" => Ok(&["0x04"]),
                        "r5" => Ok(&["0x05"]),
                        "r6" => Ok(&["0x06"]),
                        "r7" => Ok(&["0x07"]),
                        "dptr" => Ok(&["dpl", "dph"]),
                        _ => Err(format!("aun-mcs51: unsupported InlineAsm register `{reg}`")),
                    }
                };
                // Stage all inputs via the 8051 stack so XData/IData loads cannot clobber
                // previously loaded input registers (dptr, r0, a).
                let mut input_sfrs: Vec<&'static [&'static str]> = Vec::with_capacity(inputs.len());
                for (reg, val, ty) in inputs {
                    let sfrs = reg_sfrs(reg)?;
                    let sz = self.program.type_size(ty);
                    if let Some(&c) = const_vals.get(val) {
                        let u = c as u64;
                        for i in 0..sfrs.len() {
                            let b = ((u >> (i * 8)) & 0xFF) as u8;
                            if b == 0 {
                                writeln!(self.asm, "    clr a").unwrap();
                            } else {
                                writeln!(self.asm, "    mov a, #0x{b:02X}").unwrap();
                            }
                            writeln!(self.asm, "    push acc").unwrap();
                        }
                    } else {
                        let vloc = self.val_loc(fid, *val);
                        for i in 0..sfrs.len() {
                            if (i as u16) < sz {
                                self.emit_load_region_byte_a(vloc, i as u16);
                            } else {
                                writeln!(self.asm, "    clr a").unwrap();
                            }
                            writeln!(self.asm, "    push acc").unwrap();
                        }
                    }
                    input_sfrs.push(sfrs);
                }
                for sfrs in input_sfrs.into_iter().rev() {
                    for &sfr in sfrs.iter().rev() {
                        writeln!(self.asm, "    pop {sfr}").unwrap();
                    }
                }

                for l in template.lines() {
                    let t = l.trim();
                    if !t.is_empty() {
                        writeln!(self.asm, "    {t}").unwrap();
                    }
                }

                // Stage all output registers on the stack before storing so stores cannot
                // clobber remaining output registers. Push bytes in reverse order so popping
                // yields byte 0, 1, ... in forward order.
                let dst_sfrs = if let Some((reg, _, _)) = dst {
                    let sfrs = reg_sfrs(reg)?;
                    for &sfr in sfrs.iter().rev() {
                        writeln!(self.asm, "    push {sfr}").unwrap();
                    }
                    Some(sfrs)
                } else {
                    None
                };
                let mut out_sfrs: Vec<&'static [&'static str]> = Vec::with_capacity(outputs.len());
                for (reg, _, _) in outputs {
                    let sfrs = reg_sfrs(reg)?;
                    for &sfr in sfrs.iter().rev() {
                        writeln!(self.asm, "    push {sfr}").unwrap();
                    }
                    out_sfrs.push(sfrs);
                }
                for ((_, addr, ty), sfrs) in outputs.iter().zip(out_sfrs.into_iter()).rev() {
                    let sz = self.program.type_size(ty);
                    let direct_dst = if let Some(&dst_slot) = local_ptr_slot.get(addr) {
                        Some(self.slot_loc(fid, dst_slot))
                    } else if let Some(&gid) = const_global.get(addr) {
                        let ga = self.layout.global(gid);
                        match ga.space {
                            PtrSpace::Data if ga.rom_label.is_none() => {
                                Some(SlotRegion::Data(ga.addr as u8))
                            }
                            PtrSpace::XData if ga.rom_label.is_none() => {
                                Some(SlotRegion::XData(ga.addr))
                            }
                            _ => None,
                        }
                    } else {
                        None
                    };
                    if let Some(dreg) = direct_dst {
                        for i in 0..sfrs.len() {
                            writeln!(self.asm, "    pop acc").unwrap();
                            if (i as u16) < sz {
                                self.emit_store_region_byte_a(dreg, i as u16);
                            }
                        }
                    } else {
                        let aloc = self.val_loc(fid, *addr);
                        let sp = self.val_ptr_space(fid, *addr);
                        let tl = self.layout.val_ptr_tags.get(&(fid, *addr)).copied();
                        if tl.is_none() && matches!(sp, PtrSpace::Data | PtrSpace::IData) {
                            self.emit_load_region_byte_rn(aloc, 0, 0);
                            for i in 0..sfrs.len() {
                                writeln!(self.asm, "    pop acc").unwrap();
                                if (i as u16) < sz {
                                    writeln!(self.asm, "    mov @r0, a").unwrap();
                                    if (i as u16) + 1 < sz {
                                        writeln!(self.asm, "    inc r0").unwrap();
                                    }
                                }
                            }
                        } else if tl.is_none() && sp == PtrSpace::XData {
                            self.emit_load_region_u16(aloc, 2, 3);
                            writeln!(self.asm, "    mov dpl, r2").unwrap();
                            writeln!(self.asm, "    mov dph, r3").unwrap();
                            for i in 0..sfrs.len() {
                                writeln!(self.asm, "    pop acc").unwrap();
                                if (i as u16) < sz {
                                    writeln!(self.asm, "    movx @dptr, a").unwrap();
                                    if (i as u16) + 1 < sz {
                                        writeln!(self.asm, "    inc dptr").unwrap();
                                    }
                                }
                            }
                        } else {
                            return Err(
                                "aun-mcs51: InlineAsm memory output to generic/ROM pointer is not supported"
                                    .to_string(),
                            );
                        }
                    }
                }
                if let (Some((_, dval, ty)), Some(sfrs)) = (dst, dst_sfrs) {
                    let dloc = self.val_loc(fid, *dval);
                    let sz = self.program.type_size(ty);
                    for i in 0..sfrs.len() {
                        writeln!(self.asm, "    pop acc").unwrap();
                        if (i as u16) < sz {
                            self.emit_store_region_byte_a(dloc, i as u16);
                        }
                    }
                }
            }
            IrInst::Call {
                dst,
                func: cid,
                args,
                ..
            } => {
                let callee = &self.program.functions[*cid as usize];
                let slot_raw_addr = |r: SlotRegion| -> u16 {
                    match r {
                        SlotRegion::Data(a) | SlotRegion::IData(a) => a as u16,
                        SlotRegion::XData(a) => a,
                    }
                };
                if callee.is_reentrant {
                    for (i, &av) in args.iter().enumerate() {
                        let sz = self.program.type_size(&callee.locals[i].ty);
                        if let Some(&c) = const_vals.get(&av) {
                            let mut u = c as u64;
                            for _ in 0..sz {
                                let b = (u & 0xFF) as u8;
                                if b == 0 {
                                    writeln!(self.asm, "    clr a").unwrap();
                                } else {
                                    writeln!(self.asm, "    mov a, #0x{b:02X}").unwrap();
                                }
                                writeln!(self.asm, "    push acc").unwrap();
                                u >>= 8;
                            }
                        } else if sz == 2
                            && let Some(&gid) = const_global.get(&av)
                        {
                            let ga = self.layout.global(gid);
                            if let Some(ref lbl) = ga.rom_label {
                                writeln!(self.asm, "    mov a, #lo({lbl})").unwrap();
                                writeln!(self.asm, "    push acc").unwrap();
                                writeln!(self.asm, "    mov a, #hi({lbl})").unwrap();
                                writeln!(self.asm, "    push acc").unwrap();
                            } else {
                                self.emit_push_imm_u16(ga.addr);
                            }
                        } else if sz == 2
                            && let Some(&lslot) = local_ptr_slot.get(&av)
                        {
                            self.emit_push_imm_u16(slot_raw_addr(self.slot_loc(fid, lslot)));
                        } else if sz == 4
                            && let Some(&(ptr_v, len_v)) = const_slices.get(&av)
                        {
                            if let Some(&gid) = const_global.get(&ptr_v) {
                                let ga = self.layout.global(gid);
                                if let Some(ref lbl) = ga.rom_label {
                                    writeln!(self.asm, "    mov a, #lo({lbl})").unwrap();
                                    writeln!(self.asm, "    push acc").unwrap();
                                    writeln!(self.asm, "    mov a, #hi({lbl})").unwrap();
                                    writeln!(self.asm, "    push acc").unwrap();
                                } else {
                                    self.emit_push_imm_u16(ga.addr);
                                }
                            } else {
                                let addr =
                                    slot_raw_addr(self.slot_loc(fid, local_ptr_slot[&ptr_v]));
                                self.emit_push_imm_u16(addr);
                            }
                            self.emit_push_imm_u16(const_vals[&len_v] as u16);
                        } else if let Some(&src_slot) = direct_call_loads.get(&av) {
                            let src = self.slot_loc(fid, src_slot);
                            for b in 0..sz {
                                self.emit_load_region_byte_a(src, b);
                                writeln!(self.asm, "    push acc").unwrap();
                            }
                        } else {
                            let src = self.val_loc(fid, av);
                            for b in 0..sz {
                                self.emit_load_region_byte_a(src, b);
                                writeln!(self.asm, "    push acc").unwrap();
                            }
                        }
                        if self.layout.slot_ptr_tags.contains_key(&(*cid, i as SlotId)) {
                            if let Some(&src_slot) = direct_call_loads.get(&av) {
                                if let Some(&st) = self.layout.slot_ptr_tags.get(&(fid, src_slot)) {
                                    self.emit_load_region_byte_a(st, 0);
                                } else {
                                    let sp = self.slot_ptr_space(fid, src_slot);
                                    writeln!(self.asm, "    mov a, #0x{:02X}", sp.tag_id())
                                        .unwrap();
                                }
                            } else if let Some(&vt) = self.layout.val_ptr_tags.get(&(fid, av)) {
                                self.emit_load_region_byte_a(vt, 0);
                            } else {
                                let sp = self.val_ptr_space(fid, av);
                                writeln!(self.asm, "    mov a, #0x{:02X}", sp.tag_id()).unwrap();
                            }
                            writeln!(self.asm, "    push acc").unwrap();
                        }
                    }
                } else {
                    for (i, &av) in args.iter().enumerate() {
                        let sz = self.program.type_size(&callee.locals[i].ty);
                        let ploc = self.slot_loc(*cid, i as SlotId);
                        if let Some(&c) = const_vals.get(&av) {
                            self.emit_store_region_imm_u64(ploc, c as u64, sz);
                        } else if sz == 2
                            && let Some(&gid) = const_global.get(&av)
                        {
                            let ga = self.layout.global(gid);
                            if let Some(ref lbl) = ga.rom_label {
                                self.emit_store_region_sym_u16(ploc, lbl);
                            } else {
                                self.emit_store_region_imm_u64(ploc, ga.addr as u64, 2);
                            }
                        } else if sz == 2
                            && let Some(&lslot) = local_ptr_slot.get(&av)
                        {
                            let addr = slot_raw_addr(self.slot_loc(fid, lslot));
                            self.emit_store_region_imm_u64(ploc, addr as u64, 2);
                        } else if sz == 4
                            && let Some(&(ptr_v, len_v)) = const_slices.get(&av)
                        {
                            let len = const_vals[&len_v] as u16;
                            if let Some(&gid) = const_global.get(&ptr_v) {
                                let ga = self.layout.global(gid);
                                if let Some(ref lbl) = ga.rom_label {
                                    self.emit_store_region_sym_slice(ploc, lbl, len);
                                } else {
                                    let packed = (ga.addr as u64) | ((len as u64) << 16);
                                    self.emit_store_region_imm_u64(ploc, packed, 4);
                                }
                            } else {
                                let addr =
                                    slot_raw_addr(self.slot_loc(fid, local_ptr_slot[&ptr_v]));
                                let packed = (addr as u64) | ((len as u64) << 16);
                                self.emit_store_region_imm_u64(ploc, packed, 4);
                            }
                        } else if let Some(&src_slot) = direct_call_loads.get(&av) {
                            let src = self.slot_loc(fid, src_slot);
                            self.emit_copy_region(ploc, src, sz);
                        } else {
                            let src = self.val_loc(fid, av);
                            self.emit_copy_region(ploc, src, sz);
                        }
                        if let Some(&src_slot) = direct_call_loads.get(&av) {
                            let sp = self.slot_ptr_space(fid, src_slot);
                            let st = self.layout.slot_ptr_tags.get(&(fid, src_slot)).copied();
                            self.copy_slot_ptr_tag(*cid, i as SlotId, sp, st);
                        } else {
                            let sp = self.val_ptr_space(fid, av);
                            let vt = self.layout.val_ptr_tags.get(&(fid, av)).copied();
                            self.copy_slot_ptr_tag(*cid, i as SlotId, sp, vt);
                        }
                    }
                }
                writeln!(self.asm, "    lcall {}", fn_label(self.program, *cid)).unwrap();
                if let Some(d) = dst {
                    let sz = self.program.type_size(&callee.ret_ty);
                    let dloc = self.val_loc(fid, *d);
                    if sz == 1 {
                        self.emit_store_region_byte_a(dloc, 0);
                    } else if sz > 1 && sz <= 4 {
                        self.emit_store_region_n_from_regs(dloc, sz, 2);
                    }
                }
            }
            IrInst::ExternCall {
                dst,
                extern_fn,
                args,
            } => {
                let ef = &self.program.externs[*extern_fn as usize];
                let arg_specs: Vec<(ValueId, u16, String)> = args
                    .iter()
                    .enumerate()
                    .map(|(i, &av)| {
                        (
                            av,
                            self.program.type_size(&ef.params[i].1),
                            ef.params[i].2.to_ascii_lowercase(),
                        )
                    })
                    .collect();
                self.emit_extern_args(fid, &arg_specs);
                writeln!(self.asm, "    lcall _{}", ef.name).unwrap();
                if let Some(d) = dst
                    && let Some((ref rty, ref rreg)) = ef.ret
                {
                    let sz = self.program.type_size(rty);
                    self.emit_extern_ret(fid, *d, sz, rreg);
                }
            }
            IrInst::CallIndirect {
                dst,
                addr,
                args,
                sig,
            } => {
                let ret_lbl = self.fresh_lbl("icall_ret");
                let aloc = self.val_loc(fid, *addr);
                // Push return address (lo then hi) and target address (lo then hi).
                // Executing `ret` after loading args pops target into PC with all registers intact;
                // callee's `ret` pops `ret_lbl` into PC.
                writeln!(self.asm, "    mov a, #lo({ret_lbl})").unwrap();
                writeln!(self.asm, "    push acc").unwrap();
                writeln!(self.asm, "    mov a, #hi({ret_lbl})").unwrap();
                writeln!(self.asm, "    push acc").unwrap();
                self.emit_load_region_byte_a(aloc, 0);
                writeln!(self.asm, "    push acc").unwrap();
                self.emit_load_region_byte_a(aloc, 1);
                writeln!(self.asm, "    push acc").unwrap();

                let arg_specs: Vec<(ValueId, u16, String)> = if let Some(sig_id) = sig {
                    let fsig = &self.program.fn_ptr_sigs[*sig_id as usize];
                    args.iter()
                        .zip(fsig.params.iter())
                        .map(|(&(av, _), (pty, reg))| {
                            (av, self.program.type_size(pty), reg.to_ascii_lowercase())
                        })
                        .collect()
                } else {
                    // Legacy `call_u16(addr, args...)` default register assignment.
                    let mut next_r1 = 7u8;
                    let mut next_r2 = 2u8;
                    args.iter()
                        .enumerate()
                        .map(|(idx, (av, aty))| {
                            let sz = self.program.type_size(aty);
                            let reg = match (idx, sz) {
                                (0, 1) => "a".to_string(),
                                (0, 2) => "dptr".to_string(),
                                (0, 4) => "r2r3r4r5".to_string(),
                                (_, 1) => {
                                    let r = format!("r{next_r1}");
                                    next_r1 = next_r1.saturating_sub(1);
                                    r
                                }
                                (_, 2) => {
                                    let r = format!("r{}r{}", next_r2, next_r2 + 1);
                                    next_r2 = (next_r2 + 2).min(6);
                                    r
                                }
                                _ => "r2r3r4r5".to_string(),
                            };
                            (*av, sz, reg)
                        })
                        .collect()
                };

                self.emit_extern_args(fid, &arg_specs);
                writeln!(self.asm, "    ret").unwrap();
                writeln!(self.asm, "{ret_lbl}:").unwrap();

                if let Some(d) = dst
                    && let Some(sig_id) = sig
                    && let Some((ref rty, ref rreg)) =
                        self.program.fn_ptr_sigs[*sig_id as usize].ret
                {
                    let sz = self.program.type_size(rty);
                    self.emit_extern_ret(fid, *d, sz, rreg);
                }
            }
            IrInst::StateTag {
                dst,
                machine_addr,
                machine_id,
            } => {
                let mdef = &self.program.machines[*machine_id as usize];
                let aloc = self.val_loc(fid, *machine_addr);
                let dloc = self.val_loc(fid, *dst);
                let sp = self.val_ptr_space(fid, *machine_addr);
                let tl = self.layout.val_ptr_tags.get(&(fid, *machine_addr)).copied();
                self.emit_load_region_u16(aloc, R2, R3);
                self.emit_add_r2r3_const(mdef.tag_offset);
                self.emit_load_from_ptr(sp, tl, dloc, 1, false);
            }
            IrInst::StateTransition {
                machine_addr,
                machine_id,
                from_state,
                to_state,
                field_vals,
                ..
            } => {
                let mdef = &self.program.machines[*machine_id as usize];
                let target_leaf = mdef.resolve_to_leaf(*to_state);
                let sp = self.val_ptr_space(fid, *machine_addr);
                let tl = self.layout.val_ptr_tags.get(&(fid, *machine_addr)).copied();
                let aloc = self.val_loc(fid, *machine_addr);

                // 1. Evaluate transition payload args first, copy into temporary machine buffer region?
                // Even simpler: copy `field_vals` AFTER saving/reading `from_state` and calling `on_exit`,
                // wait: payload fields belong to the NEW state, so hold in `R2..` or temp? Since `field_vals`
                // are already evaluated as `ValueId`s in `val_locs`, calling `on_exit` (different Uchiguri
                // frame when sibling? Wait: caller & `on_exit` are ancestor/callee, so their Uchiguri frames
                // NEVER overlap!! That means `val_locs` of caller's `field_vals` are 100% preserved across `lcall on_exit`!!).

                // 2. Call `on_exit` hooks (bottom-up up to LCA)
                if let Some(from) = from_state {
                    let lca = mdef.lca(*from, target_leaf);
                    let mut ancs = mdef.ancestors(*from);
                    ancs.reverse();
                    for anc in ancs {
                        if lca.is_some_and(|l| anc == l || !mdef.is_ancestor(l, anc)) {
                            continue;
                        }
                        if let Some(ex) = mdef.states[anc as usize].on_exit {
                            let ploc = self.slot_loc(ex, 0);
                            self.emit_copy_region(ploc, aloc, 2);
                            self.copy_slot_ptr_tag(ex, 0, sp, tl);
                            writeln!(self.asm, "    lcall {}", fn_label(self.program, ex)).unwrap();
                        }
                    }
                } else {
                    // Runtime tag dispatch for `on_exit` (leaf state IDs, bottom-up strictly below LCA)
                    let leaf_chains: Vec<(u8, Vec<u32>)> = mdef
                        .states
                        .iter()
                        .filter(|st| st.is_leaf)
                        .filter_map(|st| {
                            let lca = mdef.lca(st.id, target_leaf);
                            let mut ancs = mdef.ancestors(st.id);
                            ancs.reverse();
                            let hooks: Vec<u32> = ancs
                                .into_iter()
                                .filter(|&anc| {
                                    lca.is_none_or(|l| anc != l && mdef.is_ancestor(l, anc))
                                })
                                .filter_map(|anc| mdef.states[anc as usize].on_exit)
                                .collect();
                            (!hooks.is_empty()).then_some((st.id, hooks))
                        })
                        .collect();
                    if !leaf_chains.is_empty() {
                        let ex_done = self.fresh_lbl("ex_done");
                        for (leaf_id, hooks) in leaf_chains {
                            let skip = self.fresh_lbl("ex_skip");
                            self.emit_load_region_u16(aloc, R2, R3);
                            self.emit_add_r2r3_const(mdef.tag_offset);
                            self.emit_read_u8_from_ptr_to_a(sp, tl);
                            writeln!(self.asm, "    cjne a, #0x{leaf_id:02X}, {skip}").unwrap();
                            for ex in hooks {
                                let ploc = self.slot_loc(ex, 0);
                                self.emit_copy_region(ploc, aloc, 2);
                                self.copy_slot_ptr_tag(ex, 0, sp, tl);
                                writeln!(self.asm, "    lcall {}", fn_label(self.program, ex))
                                    .unwrap();
                            }
                            writeln!(self.asm, "    ljmp {ex_done}").unwrap();
                            writeln!(self.asm, "{skip}:").unwrap();
                        }
                        writeln!(self.asm, "{ex_done}:").unwrap();
                    }
                }

                // 3. Write new tag (`target_leaf`) & payload fields
                self.emit_load_region_u16(aloc, R2, R3);
                self.emit_add_r2r3_const(mdef.tag_offset);
                // Store 2-byte tag (leaf_id, 0) via R4/R5 or scratch byte
                self.emit_store_const_to_ptr_u16(sp, tl, target_leaf as u16);

                for &(rel_off, fv, ref fty) in field_vals {
                    let fsz = self.program.type_size(fty);
                    let fvloc = self.val_loc(fid, fv);
                    if fty.is_scalar() {
                        self.emit_load_region_u16(aloc, R2, R3);
                        self.emit_add_r2r3_const(mdef.payload_offset + rel_off);
                        self.emit_store_to_ptr(sp, tl, fvloc, fsz);
                    } else if fsz > 0 {
                        let ssp = self.val_ptr_space(fid, fv);
                        let stl = self.layout.val_ptr_tags.get(&(fid, fv)).copied();
                        self.emit_load_region_u16(aloc, R2, R3);
                        self.emit_add_r2r3_const(mdef.payload_offset + rel_off);
                        writeln!(self.asm, "    mov a, r2").unwrap();
                        writeln!(self.asm, "    mov r4, a").unwrap();
                        writeln!(self.asm, "    mov a, r3").unwrap();
                        writeln!(self.asm, "    mov r5, a").unwrap();
                        self.emit_load_region_u16(fvloc, R2, R3);
                        self.emit_copy_ptr_bytes(ssp, stl, sp, tl, fsz);
                    }
                }

                // 4. Call `on_enter` hooks (top-down from LCA)
                let ancs = mdef.ancestors(target_leaf);
                for anc in ancs {
                    let below = from_state.is_none_or(|from| {
                        let lca = mdef.lca(from, target_leaf);
                        lca.is_none_or(|l| anc != l && mdef.is_ancestor(l, anc))
                    });
                    if below && let Some(en) = mdef.states[anc as usize].on_enter {
                        let ploc = self.slot_loc(en, 0);
                        self.emit_copy_region(ploc, aloc, 2);
                        self.copy_slot_ptr_tag(en, 0, sp, tl);
                        writeln!(self.asm, "    lcall {}", fn_label(self.program, en)).unwrap();
                    }
                }
            }
            IrInst::StateDispatch {
                dst,
                machine_addr,
                machine_id,
                method,
                args,
            } => {
                let mdef = &self.program.machines[*machine_id as usize];
                let aloc = self.val_loc(fid, *machine_addr);
                let sp = self.val_ptr_space(fid, *machine_addr);
                let tl = self.layout.val_ptr_tags.get(&(fid, *machine_addr)).copied();
                self.emit_load_region_u16(aloc, R2, R3);
                self.emit_add_r2r3_const(mdef.tag_offset);
                // Put tag into R6 via temporary Data write? Better: use LoadFromPtr into direct R6 (addr 0x06? No! Read 1B into temp or direct movx/mov).
                self.emit_read_u8_from_ptr_to_a(sp, tl);
                writeln!(self.asm, "    mov b, a").unwrap();
                let done = self.fresh_lbl("disp_dn");
                for st in &mdef.states {
                    if let Some(&cid) = st.methods.get(method) {
                        let skip = self.fresh_lbl("disp_sk");
                        writeln!(self.asm, "    mov a, b").unwrap();
                        writeln!(self.asm, "    cjne a, #0x{:02X}, {skip}", st.id).unwrap();
                        let callee = &self.program.functions[cid as usize];
                        let p0 = self.slot_loc(cid, 0);
                        self.emit_copy_region(p0, aloc, 2);
                        self.copy_slot_ptr_tag(cid, 0, sp, tl);
                        for (ai, &av) in args.iter().enumerate() {
                            let sz = self.program.type_size(&callee.locals[ai + 1].ty);
                            let src = self.val_loc(fid, av);
                            let dst_s = self.slot_loc(cid, (ai + 1) as SlotId);
                            self.emit_copy_region(dst_s, src, sz);
                            let asp = self.val_ptr_space(fid, av);
                            let at = self.layout.val_ptr_tags.get(&(fid, av)).copied();
                            self.copy_slot_ptr_tag(cid, (ai + 1) as SlotId, asp, at);
                        }
                        writeln!(self.asm, "    lcall {}", fn_label(self.program, cid)).unwrap();
                        if let Some(d) = dst {
                            let sz = self.program.type_size(&callee.ret_ty);
                            let dloc = self.val_loc(fid, *d);
                            if sz == 1 {
                                self.emit_store_region_byte_a(dloc, 0);
                            } else if sz > 1 && sz <= 4 {
                                self.emit_store_region_n_from_regs(dloc, sz, 2);
                            }
                        }
                        writeln!(self.asm, "    ljmp {done}").unwrap();
                        writeln!(self.asm, "{skip}:").unwrap();
                    }
                }
                writeln!(self.asm, "{done}:").unwrap();
            }
            IrInst::PoolAlloc {
                dst,
                pool_addr,
                init_addr,
                elem_size,
                capacity,
            } => {
                let ploc = self.val_loc(fid, *pool_addr);
                let iloc = self.val_loc(fid, *init_addr);
                let dloc = self.val_loc(fid, *dst);
                let psp = self.val_ptr_space(fid, *pool_addr);
                let isp = self.val_ptr_space(fid, *init_addr);
                let elem_bytes = elem_size * capacity;

                let full_lbl = self.fresh_lbl("palloc_full");
                let done_lbl = self.fresh_lbl("palloc_dn");

                // Linear scan slots 0..capacity
                for i in 0..*capacity {
                    let next_lbl = self.fresh_lbl("palloc_nxt");
                    let bm_off = elem_bytes + (i >> 3);
                    let mask = 1u8 << (i & 7);
                    self.emit_load_region_u16(ploc, R2, R3);
                    self.emit_add_r2r3_const(bm_off);
                    self.emit_read_u8_from_ptr_to_a(psp, None);
                    writeln!(self.asm, "    anl a, #0x{mask:02X}").unwrap();
                    writeln!(self.asm, "    jnz {next_lbl}").unwrap();
                    // Found free slot `i`: set bit and copy `elem_size` from `init_addr`
                    self.emit_load_region_u16(ploc, R2, R3);
                    self.emit_add_r2r3_const(bm_off);
                    self.emit_read_u8_from_ptr_to_a(psp, None);
                    writeln!(self.asm, "    orl a, #0x{mask:02X}").unwrap();
                    self.emit_write_a_to_ptr(psp, None);

                    self.emit_load_region_u16(iloc, R2, R3);
                    self.emit_load_region_u16(ploc, R4, R5);
                    if i * elem_size != 0 {
                        let off = i * elem_size;
                        writeln!(self.asm, "    mov a, r4").unwrap();
                        writeln!(self.asm, "    add a, #0x{:02X}", (off & 0xFF) as u8).unwrap();
                        writeln!(self.asm, "    mov r4, a").unwrap();
                        writeln!(self.asm, "    mov a, r5").unwrap();
                        writeln!(self.asm, "    addc a, #0x{:02X}", (off >> 8) as u8).unwrap();
                        writeln!(self.asm, "    mov r5, a").unwrap();
                    }
                    self.emit_space_memcpy(isp, psp, *elem_size);
                    self.emit_store_region_imm_byte(dloc, 0, i as u8);
                    writeln!(self.asm, "    ljmp {done_lbl}").unwrap();
                    writeln!(self.asm, "{next_lbl}:").unwrap();
                }
                writeln!(self.asm, "{full_lbl}:").unwrap();
                self.emit_store_region_imm_byte(dloc, 0, 0xFF);
                writeln!(self.asm, "{done_lbl}:").unwrap();
            }
            IrInst::PoolFree {
                pool_addr,
                handle,
                elem_size,
                capacity,
                ..
            } => {
                let ploc = self.val_loc(fid, *pool_addr);
                let hloc = self.val_loc(fid, *handle);
                let psp = self.val_ptr_space(fid, *pool_addr);
                let elem_bytes = elem_size * capacity;
                for i in 0..*capacity {
                    let skip = self.fresh_lbl("pfree_sk");
                    self.emit_load_region_byte_a(hloc, 0);
                    writeln!(self.asm, "    cjne a, #0x{:02X}, {skip}", i as u8).unwrap();
                    let bm_off = elem_bytes + (i >> 3);
                    let clear_mask = !(1u8 << (i & 7));
                    self.emit_load_region_u16(ploc, R2, R3);
                    self.emit_add_r2r3_const(bm_off);
                    self.emit_read_u8_from_ptr_to_a(psp, None);
                    writeln!(self.asm, "    anl a, #0x{clear_mask:02X}").unwrap();
                    self.emit_write_a_to_ptr(psp, None);
                    writeln!(self.asm, "{skip}:").unwrap();
                }
            }
            IrInst::PoolElemAddr {
                dst,
                pool_addr,
                handle,
                elem_size,
                capacity: _,
                ..
            } => {
                let ploc = self.val_loc(fid, *pool_addr);
                let hloc = self.val_loc(fid, *handle);
                let dloc = self.val_loc(fid, *dst);
                let psp = self.val_ptr_space(fid, *pool_addr);
                self.emit_load_region_byte_rn(hloc, 0, R2);
                writeln!(self.asm, "    mov r3, #0x00").unwrap();
                if *elem_size != 1 {
                    self.emit_mul_r2r3_const(*elem_size);
                }
                self.emit_load_region_u16(ploc, R4, R5);
                writeln!(self.asm, "    mov a, r2").unwrap();
                writeln!(self.asm, "    add a, r4").unwrap();
                writeln!(self.asm, "    mov r2, a").unwrap();
                writeln!(self.asm, "    mov a, r3").unwrap();
                writeln!(self.asm, "    addc a, r5").unwrap();
                writeln!(self.asm, "    mov r3, a").unwrap();
                self.emit_store_region_u16(dloc, R2, R3);
                let ptl = self.layout.val_ptr_tags.get(&(fid, *pool_addr)).copied();
                self.copy_val_ptr_tag(fid, *dst, psp, ptl);
            }
            IrInst::QueueIsEmpty {
                dst,
                queue_addr,
                elem_size,
                capacity,
            } => {
                let qloc = self.val_loc(fid, *queue_addr);
                let dloc = self.val_loc(fid, *dst);
                let qsp = self.val_ptr_space(fid, *queue_addr);
                let head_off = elem_size * capacity;
                self.emit_load_region_u16(qloc, R2, R3);
                self.emit_add_r2r3_const(head_off);
                self.emit_read_u8_from_ptr_to_a(qsp, None);
                writeln!(self.asm, "    mov b, a").unwrap();
                self.emit_load_region_u16(qloc, R2, R3);
                self.emit_add_r2r3_const(head_off + 1);
                self.emit_read_u8_from_ptr_to_a(qsp, None);
                writeln!(self.asm, "    xrl a, b").unwrap();
                let ne = self.fresh_lbl("qemp_nz");
                let dn = self.fresh_lbl("qemp_dn");
                writeln!(self.asm, "    jnz {ne}").unwrap();
                writeln!(self.asm, "    mov a, #0x01").unwrap();
                writeln!(self.asm, "    sjmp {dn}").unwrap();
                writeln!(self.asm, "{ne}:").unwrap();
                writeln!(self.asm, "    clr a").unwrap();
                writeln!(self.asm, "{dn}:").unwrap();
                self.emit_store_region_byte_a(dloc, 0);
            }
            IrInst::QueueLen {
                dst,
                queue_addr,
                elem_size,
                capacity,
            } => {
                let qloc = self.val_loc(fid, *queue_addr);
                let dloc = self.val_loc(fid, *dst);
                let qsp = self.val_ptr_space(fid, *queue_addr);
                let head_off = elem_size * capacity;
                let mask = (*capacity as u8).wrapping_sub(1);
                self.emit_load_region_u16(qloc, R2, R3);
                self.emit_add_r2r3_const(head_off);
                self.emit_read_u8_from_ptr_to_a(qsp, None);
                writeln!(self.asm, "    mov b, a").unwrap();
                self.emit_load_region_u16(qloc, R2, R3);
                self.emit_add_r2r3_const(head_off + 1);
                self.emit_read_u8_from_ptr_to_a(qsp, None);
                writeln!(self.asm, "    clr c").unwrap();
                writeln!(self.asm, "    subb a, b").unwrap();
                writeln!(self.asm, "    anl a, #0x{mask:02X}").unwrap();
                self.emit_store_region_byte_a(dloc, 0);
            }
            IrInst::QueuePush {
                dst,
                queue_addr,
                val,
                elem_ty,
                capacity,
            } => {
                let esz = self.program.type_size(elem_ty);
                let qloc = self.val_loc(fid, *queue_addr);
                let vloc = self.val_loc(fid, *val);
                let dloc = self.val_loc(fid, *dst);
                let qsp = self.val_ptr_space(fid, *queue_addr);
                let is_xdata_opt = match qsp {
                    PtrSpace::XData => Some(true),
                    PtrSpace::Data | PtrSpace::IData => Some(false),
                    _ => None,
                };
                if let Some(is_xdata) = is_xdata_opt
                    && self.outlined_qpush.contains(&(is_xdata, esz, *capacity))
                {
                    if is_xdata {
                        self.emit_load_region_u16(qloc, R2, R3);
                    } else {
                        self.emit_load_region_byte_rn(qloc, 0, R2);
                    }
                    self.emit_load_region_n_to_regs(vloc, esz, R4);
                    let tag = if is_xdata { 'x' } else { 'i' };
                    writeln!(self.asm, "    lcall __aun_qpush_{tag}_{esz}_{capacity}").unwrap();
                    self.emit_store_region_byte_a(dloc, 0);
                } else {
                    let head_off = esz * capacity;
                    let mask = (*capacity as u8).wrapping_sub(1);
                    let full_lbl = self.fresh_lbl("qpush_full");
                    let done_lbl = self.fresh_lbl("qpush_dn");

                    // Read head into R4, tail into R5
                    self.emit_load_region_u16(qloc, R2, R3);
                    self.emit_add_r2r3_const(head_off);
                    self.emit_read_u8_from_ptr_to_a(qsp, None);
                    writeln!(self.asm, "    mov r4, a").unwrap();
                    self.emit_load_region_u16(qloc, R2, R3);
                    self.emit_add_r2r3_const(head_off + 1);
                    self.emit_read_u8_from_ptr_to_a(qsp, None);
                    writeln!(self.asm, "    mov r5, a").unwrap();
                    // next_tail = (tail + 1) & mask -> R6
                    writeln!(self.asm, "    inc a").unwrap();
                    writeln!(self.asm, "    anl a, #0x{mask:02X}").unwrap();
                    writeln!(self.asm, "    mov r6, a").unwrap();
                    writeln!(self.asm, "    xrl a, r4").unwrap();
                    writeln!(self.asm, "    jz {full_lbl}").unwrap();

                    // slot_addr = queue + tail * esz -> R2:R3 (protect R6!)
                    writeln!(self.asm, "    mov a, r6").unwrap();
                    writeln!(self.asm, "    push acc").unwrap();
                    writeln!(self.asm, "    mov a, r5").unwrap();
                    writeln!(self.asm, "    mov r2, a").unwrap();
                    writeln!(self.asm, "    mov r3, #0x00").unwrap();
                    if esz != 1 {
                        self.emit_mul_r2r3_const(esz);
                    }
                    self.emit_load_region_u16(qloc, R4, R5);
                    writeln!(self.asm, "    mov a, r2").unwrap();
                    writeln!(self.asm, "    add a, r4").unwrap();
                    writeln!(self.asm, "    mov r2, a").unwrap();
                    writeln!(self.asm, "    mov a, r3").unwrap();
                    writeln!(self.asm, "    addc a, r5").unwrap();
                    writeln!(self.asm, "    mov r3, a").unwrap();
                    self.emit_store_to_ptr(qsp, None, vloc, esz);

                    // Write tail = next_tail
                    self.emit_load_region_u16(qloc, R2, R3);
                    self.emit_add_r2r3_const(head_off + 1);
                    writeln!(self.asm, "    pop acc").unwrap();
                    self.emit_write_a_to_ptr(qsp, None);
                    self.emit_store_region_imm_byte(dloc, 0, 1);
                    writeln!(self.asm, "    ljmp {done_lbl}").unwrap();
                    writeln!(self.asm, "{full_lbl}:").unwrap();
                    self.emit_store_region_imm_byte(dloc, 0, 0);
                    writeln!(self.asm, "{done_lbl}:").unwrap();
                }
            }
            IrInst::QueuePop {
                dst,
                queue_addr,
                out_addr,
                elem_size,
                capacity,
            } => {
                let qloc = self.val_loc(fid, *queue_addr);
                let oloc = self.val_loc(fid, *out_addr);
                let dloc = self.val_loc(fid, *dst);
                let qsp = self.val_ptr_space(fid, *queue_addr);
                let osp = self.val_ptr_space(fid, *out_addr);
                if qsp == PtrSpace::XData
                    && osp == PtrSpace::XData
                    && self.outlined_qpop.contains(&(*elem_size, *capacity))
                {
                    self.emit_load_region_u16(qloc, R2, R3);
                    self.emit_load_region_u16(oloc, R4, R5);
                    writeln!(self.asm, "    lcall __aun_qpop_xx_{elem_size}_{capacity}").unwrap();
                    self.emit_store_region_byte_a(dloc, 0);
                } else {
                    let head_off = elem_size * capacity;
                    let mask = (*capacity as u8).wrapping_sub(1);
                    let emp_lbl = self.fresh_lbl("qpop_emp");
                    let dn_lbl = self.fresh_lbl("qpop_dn");

                    self.emit_load_region_u16(qloc, R2, R3);
                    self.emit_add_r2r3_const(head_off);
                    self.emit_read_u8_from_ptr_to_a(qsp, None);
                    writeln!(self.asm, "    mov r4, a").unwrap();
                    self.emit_load_region_u16(qloc, R2, R3);
                    self.emit_add_r2r3_const(head_off + 1);
                    self.emit_read_u8_from_ptr_to_a(qsp, None);
                    writeln!(self.asm, "    xrl a, r4").unwrap();
                    writeln!(self.asm, "    jz {emp_lbl}").unwrap();

                    // Copy element at head (`r4`) to `*out_addr`
                    writeln!(self.asm, "    mov a, r4").unwrap();
                    writeln!(self.asm, "    push acc").unwrap();
                    writeln!(self.asm, "    mov r2, a").unwrap();
                    writeln!(self.asm, "    mov r3, #0x00").unwrap();
                    if *elem_size != 1 {
                        self.emit_mul_r2r3_const(*elem_size);
                    }
                    self.emit_load_region_u16(qloc, R4, R5);
                    writeln!(self.asm, "    mov a, r2").unwrap();
                    writeln!(self.asm, "    add a, r4").unwrap();
                    writeln!(self.asm, "    mov r2, a").unwrap();
                    writeln!(self.asm, "    mov a, r3").unwrap();
                    writeln!(self.asm, "    addc a, r5").unwrap();
                    writeln!(self.asm, "    mov r3, a").unwrap();
                    self.emit_load_region_u16(oloc, R4, R5);
                    self.emit_space_memcpy(qsp, osp, *elem_size);
                    // Advance head
                    self.emit_load_region_u16(qloc, R2, R3);
                    self.emit_add_r2r3_const(head_off);
                    writeln!(self.asm, "    pop acc").unwrap();
                    writeln!(self.asm, "    inc a").unwrap();
                    writeln!(self.asm, "    anl a, #0x{mask:02X}").unwrap();
                    self.emit_write_a_to_ptr(qsp, None);
                    self.emit_store_region_imm_byte(dloc, 0, 1);
                    writeln!(self.asm, "    ljmp {dn_lbl}").unwrap();
                    writeln!(self.asm, "{emp_lbl}:").unwrap();
                    self.emit_store_region_imm_byte(dloc, 0, 0);
                    writeln!(self.asm, "{dn_lbl}:").unwrap();
                }
            }
            IrInst::Check { cond, .. } => {
                let cloc = self.val_loc(fid, *cond);
                let ok = self.fresh_lbl("bcd_check_ok");
                self.emit_load_region_byte_a(cloc, 0);
                writeln!(self.asm, "    jnz {ok}\n    sjmp $\n{ok}:").unwrap();
            }
            IrInst::Assert { cond, kind, .. } => {
                let keep = match kind {
                    aun_ir::AssertKind::User => self.opts.check_asserts,
                    aun_ir::AssertKind::Range => self.opts.check_range,
                    aun_ir::AssertKind::Bounds => self.opts.check_bounds,
                };
                if keep {
                    let cloc = self.val_loc(fid, *cond);
                    let ok = self.fresh_lbl("assert_ok");
                    self.emit_load_region_byte_a(cloc, 0);
                    writeln!(self.asm, "    jnz {ok}").unwrap();
                    writeln!(self.asm, "    sjmp $").unwrap();
                    writeln!(self.asm, "{ok}:").unwrap();
                }
            }
            IrInst::PortIn { dst, port } => {
                let sfr_addr = const_vals.get(port).copied().ok_or_else(|| {
                    "on MCS-51, `io_in` SFR address must be a compile-time constant".to_string()
                })?;
                if !(0x80..=0xFF).contains(&sfr_addr) {
                    return Err(format!(
                        "on MCS-51, `io_in` SFR address must be in 0x80..=0xFF (got 0x{sfr_addr:02X})"
                    ));
                }
                let dloc = self.val_loc(fid, *dst);
                writeln!(self.asm, "    mov a, 0x{:02X}", sfr_addr as u8).unwrap();
                self.emit_store_region_byte_a(dloc, 0);
            }
            IrInst::PortOut { port, val } => {
                let sfr_addr = const_vals.get(port).copied().ok_or_else(|| {
                    "on MCS-51, `io_out` SFR address must be a compile-time constant".to_string()
                })?;
                if !(0x80..=0xFF).contains(&sfr_addr) {
                    return Err(format!(
                        "on MCS-51, `io_out` SFR address must be in 0x80..=0xFF (got 0x{sfr_addr:02X})"
                    ));
                }
                if let Some(&c) = const_vals.get(val) {
                    writeln!(
                        self.asm,
                        "    mov 0x{:02X}, #0x{:02X}",
                        sfr_addr as u8, c as u8
                    )
                    .unwrap();
                } else {
                    let vloc = self.val_loc(fid, *val);
                    self.emit_load_region_byte_a(vloc, 0);
                    writeln!(self.asm, "    mov 0x{:02X}, a", sfr_addr as u8).unwrap();
                }
            }
            IrInst::PortBitIn { dst, port, bit } => {
                let sfr_addr = const_vals.get(port).copied().ok_or_else(|| {
                    "on MCS-51, `io_bit_in` SFR address must be a compile-time constant".to_string()
                })?;
                let bit_idx = const_vals.get(bit).copied().ok_or_else(|| {
                    "on MCS-51, `io_bit_in` bit index must be a compile-time constant".to_string()
                })?;
                if !(0x80..=0xFF).contains(&sfr_addr)
                    || sfr_addr % 8 != 0
                    || !(0..=7).contains(&bit_idx)
                {
                    return Err(format!(
                        "on MCS-51, invalid bit-addressable SFR (0x{sfr_addr:02X}, bit {bit_idx})"
                    ));
                }
                let bit_addr = (sfr_addr + bit_idx) as u8;
                let dloc = self.val_loc(fid, *dst);
                writeln!(self.asm, "    mov c, 0x{bit_addr:02X}").unwrap();
                writeln!(self.asm, "    clr a").unwrap();
                writeln!(self.asm, "    rlc a").unwrap();
                self.emit_store_region_byte_a(dloc, 0);
            }
            IrInst::PortBitOut { port, bit, val } => {
                let sfr_addr = const_vals.get(port).copied().ok_or_else(|| {
                    "on MCS-51, `io_bit_out` SFR address must be a compile-time constant"
                        .to_string()
                })?;
                let bit_idx = const_vals.get(bit).copied().ok_or_else(|| {
                    "on MCS-51, `io_bit_out` bit index must be a compile-time constant".to_string()
                })?;
                if !(0x80..=0xFF).contains(&sfr_addr)
                    || sfr_addr % 8 != 0
                    || !(0..=7).contains(&bit_idx)
                {
                    return Err(format!(
                        "on MCS-51, invalid bit-addressable SFR (0x{sfr_addr:02X}, bit {bit_idx})"
                    ));
                }
                let bit_addr = (sfr_addr + bit_idx) as u8;
                if let Some(&c) = const_vals.get(val) {
                    if c != 0 {
                        writeln!(self.asm, "    setb 0x{bit_addr:02X}").unwrap();
                    } else {
                        writeln!(self.asm, "    clr 0x{bit_addr:02X}").unwrap();
                    }
                } else {
                    let s0 = self.fresh_lbl("bit_clr");
                    let s1 = self.fresh_lbl("bit_dn");
                    let vloc = self.val_loc(fid, *val);
                    self.emit_load_region_byte_a(vloc, 0);
                    writeln!(self.asm, "    jz {s0}").unwrap();
                    writeln!(self.asm, "    setb 0x{bit_addr:02X}").unwrap();
                    writeln!(self.asm, "    sjmp {s1}").unwrap();
                    writeln!(self.asm, "{s0}:").unwrap();
                    writeln!(self.asm, "    clr 0x{bit_addr:02X}").unwrap();
                    writeln!(self.asm, "{s1}:").unwrap();
                }
            }
            IrInst::Panic { .. } => {
                writeln!(self.asm, "    sjmp $").unwrap();
            }
            IrInst::BankEnter { .. } | IrInst::BankExit { .. } | IrInst::Phi { .. } => {}
            other => {
                return Err(format!("unsupported IR instruction on MCS-51: {other:?}"));
            }
        }
        Ok(())
    }

    /// Safely loads `extern "asm"` / `CallIndirect` arguments into their ABI registers
    /// without clobbering earlier registers (`A`, `DPTR`, `R0..R7`, `B`).
    fn emit_extern_args(&mut self, fid: u32, specs: &[(ValueId, u16, String)]) {
        // Each byte assignment is `(src_region, byte_off, target_reg_name)`.
        // Phase 1: load `r0..r7` and `b` directly (only clobbers `A` and `DPTR`).
        // Phase 2: stage `dpl`, `dph`, `acc` through stack (or direct if single `acc`).
        let mut reg_moves: Vec<(SlotRegion, u16, &'static str)> = Vec::new();
        let mut deferred: Vec<(SlotRegion, u16, &'static str)> = Vec::new();

        let mut push_target = |src: SlotRegion, off: u16, dst: &'static str| {
            // Defer `acc`, `dpl`, `dph`, `r0`, and `r1` because loading `IData`/`XData`
            // arguments may clobber `acc`, `dptr`, and `r0`.
            if matches!(dst, "acc" | "dpl" | "dph" | "r0" | "r1") {
                deferred.push((src, off, dst));
            } else {
                reg_moves.push((src, off, dst));
            }
        };

        for (av, sz, reg) in specs {
            let src = self.val_loc(fid, *av);
            match *sz {
                1 => {
                    let dst = match reg.as_str() {
                        "a" | "acc" => "acc",
                        "b" => "b",
                        "dpl" => "dpl",
                        "dph" => "dph",
                        "r0" => "r0",
                        "r1" => "r1",
                        "r2" => "r2",
                        "r3" => "r3",
                        "r4" => "r4",
                        "r5" => "r5",
                        "r6" => "r6",
                        "r7" => "r7",
                        _ => "dpl",
                    };
                    push_target(src, 0, dst);
                }
                2 => {
                    let (lo, hi) = match reg.as_str() {
                        "dptr" | "dpl_dph" | "dph_dpl" => ("dpl", "dph"),
                        "r0r1" | "r1r0" => ("r0", "r1"),
                        "r2r3" | "r3r2" => ("r2", "r3"),
                        "r4r5" | "r5r4" => ("r4", "r5"),
                        "r6r7" | "r7r6" => ("r6", "r7"),
                        _ => ("r2", "r3"),
                    };
                    push_target(src, 0, lo);
                    push_target(src, 1, hi);
                }
                4 => {
                    let bytes: [&'static str; 4] = match reg.as_str() {
                        "dpl_dph_b_a" | "sdcc" | "dptr_b_a" => ["dpl", "dph", "b", "acc"],
                        "r4r5r6r7" | "r4..r7" | "r4" => ["r4", "r5", "r6", "r7"],
                        _ => ["r2", "r3", "r4", "r5"],
                    };
                    for (off, dst) in bytes.into_iter().enumerate() {
                        push_target(src, off as u16, dst);
                    }
                }
                _ => {}
            }
        }

        for (src, off, dst) in reg_moves {
            self.emit_load_region_byte_a(src, off);
            writeln!(self.asm, "    mov {dst}, a").unwrap();
        }

        if deferred.len() == 1 && deferred[0].2 == "acc" {
            let (src, off, _) = deferred[0];
            self.emit_load_region_byte_a(src, off);
        } else if !deferred.is_empty() {
            // Ensure `"acc"` (if present) is pushed first so it is popped last, allowing
            // `"r0"`/`"r1"` to safely use `pop acc; mov r0/r1, a` in any register bank.
            deferred.sort_by_key(|&(_, _, dst)| if dst == "acc" { 0u8 } else { 1u8 });
            for &(src, off, _) in &deferred {
                self.emit_load_region_byte_a(src, off);
                writeln!(self.asm, "    push acc").unwrap();
            }
            for &(_, _, dst) in deferred.iter().rev() {
                if matches!(dst, "r0" | "r1") {
                    writeln!(self.asm, "    pop acc").unwrap();
                    writeln!(self.asm, "    mov {dst}, a").unwrap();
                } else {
                    writeln!(self.asm, "    pop {dst}").unwrap();
                }
            }
        }
    }

    /// Space-aware byte copy from `r2:r3` (`ssp`) to `r4:r5` (`dsp`) of `len` bytes.
    fn emit_space_memcpy(&mut self, ssp: PtrSpace, dsp: PtrSpace, len: u16) {
        if len == 0 {
            return;
        }
        match (ssp, dsp) {
            (PtrSpace::Data | PtrSpace::IData, PtrSpace::Data | PtrSpace::IData) if len <= 256 => {
                let lp = self.fresh_lbl("mcpy_dd");
                writeln!(self.asm, "    mov a, r2").unwrap();
                writeln!(self.asm, "    mov r0, a").unwrap();
                writeln!(self.asm, "    mov a, r4").unwrap();
                writeln!(self.asm, "    mov r1, a").unwrap();
                writeln!(self.asm, "    mov r7, #0x{:02X}", len as u8).unwrap();
                writeln!(self.asm, "{lp}:").unwrap();
                writeln!(self.asm, "    mov a, @r0").unwrap();
                writeln!(self.asm, "    mov @r1, a").unwrap();
                writeln!(self.asm, "    inc r0").unwrap();
                writeln!(self.asm, "    inc r1").unwrap();
                writeln!(self.asm, "    djnz r7, {lp}").unwrap();
            }
            (PtrSpace::Data | PtrSpace::IData, PtrSpace::XData) if len <= 256 => {
                let lp = self.fresh_lbl("mcpy_dx");
                writeln!(self.asm, "    mov a, r2").unwrap();
                writeln!(self.asm, "    mov r0, a").unwrap();
                writeln!(self.asm, "    mov dpl, r4").unwrap();
                writeln!(self.asm, "    mov dph, r5").unwrap();
                writeln!(self.asm, "    mov r7, #0x{:02X}", len as u8).unwrap();
                writeln!(self.asm, "{lp}:").unwrap();
                writeln!(self.asm, "    mov a, @r0").unwrap();
                writeln!(self.asm, "    movx @dptr, a").unwrap();
                writeln!(self.asm, "    inc r0").unwrap();
                writeln!(self.asm, "    inc dptr").unwrap();
                writeln!(self.asm, "    djnz r7, {lp}").unwrap();
            }
            (PtrSpace::XData, PtrSpace::Data | PtrSpace::IData) if len <= 256 => {
                let lp = self.fresh_lbl("mcpy_xd");
                writeln!(self.asm, "    mov dpl, r2").unwrap();
                writeln!(self.asm, "    mov dph, r3").unwrap();
                writeln!(self.asm, "    mov a, r4").unwrap();
                writeln!(self.asm, "    mov r0, a").unwrap();
                writeln!(self.asm, "    mov r7, #0x{:02X}", len as u8).unwrap();
                writeln!(self.asm, "{lp}:").unwrap();
                writeln!(self.asm, "    movx a, @dptr").unwrap();
                writeln!(self.asm, "    mov @r0, a").unwrap();
                writeln!(self.asm, "    inc dptr").unwrap();
                writeln!(self.asm, "    inc r0").unwrap();
                writeln!(self.asm, "    djnz r7, {lp}").unwrap();
            }
            (PtrSpace::Code, PtrSpace::Data | PtrSpace::IData) if len <= 256 => {
                let lp = self.fresh_lbl("mcpy_cd");
                writeln!(self.asm, "    mov dpl, r2").unwrap();
                writeln!(self.asm, "    mov dph, r3").unwrap();
                writeln!(self.asm, "    mov a, r4").unwrap();
                writeln!(self.asm, "    mov r0, a").unwrap();
                writeln!(self.asm, "    mov r7, #0x{:02X}", len as u8).unwrap();
                writeln!(self.asm, "{lp}:").unwrap();
                writeln!(self.asm, "    clr a").unwrap();
                writeln!(self.asm, "    movc a, @a+dptr").unwrap();
                writeln!(self.asm, "    mov @r0, a").unwrap();
                writeln!(self.asm, "    inc dptr").unwrap();
                writeln!(self.asm, "    inc r0").unwrap();
                writeln!(self.asm, "    djnz r7, {lp}").unwrap();
            }
            (PtrSpace::Code, PtrSpace::XData) => {
                self.used_helpers.insert("__aun_memcpy_cx");
                writeln!(self.asm, "    mov r6, #0x{:02X}", (len & 0xFF) as u8).unwrap();
                writeln!(self.asm, "    mov r7, #0x{:02X}", (len >> 8) as u8).unwrap();
                writeln!(self.asm, "    lcall __aun_memcpy_cx").unwrap();
            }
            _ => {
                self.used_helpers.insert("__aun_memcpy_xx");
                writeln!(self.asm, "    mov r6, #0x{:02X}", (len & 0xFF) as u8).unwrap();
                writeln!(self.asm, "    mov r7, #0x{:02X}", (len >> 8) as u8).unwrap();
                writeln!(self.asm, "    lcall __aun_memcpy_xx").unwrap();
            }
        }
    }

    fn emit_extern_ret(&mut self, fid: u32, dst: ValueId, sz: u16, rreg: &str) {
        let dloc = self.val_loc(fid, dst);
        let reg = rreg.to_ascii_lowercase();
        match sz {
            1 => {
                match reg.as_str() {
                    "a" | "acc" => {}
                    "b" => writeln!(self.asm, "    mov a, b").unwrap(),
                    "dpl" => writeln!(self.asm, "    mov a, dpl").unwrap(),
                    "dph" => writeln!(self.asm, "    mov a, dph").unwrap(),
                    "r0" | "r1" | "r2" | "r3" | "r4" | "r5" | "r6" | "r7" => {
                        writeln!(self.asm, "    mov a, {reg}").unwrap();
                    }
                    _ => {}
                }
                self.emit_store_region_byte_a(dloc, 0);
            }
            2 => match reg.as_str() {
                "dptr" | "dpl_dph" | "dph_dpl" => {
                    writeln!(self.asm, "    mov r2, dpl").unwrap();
                    writeln!(self.asm, "    mov r3, dph").unwrap();
                    self.emit_store_region_u16(dloc, R2, R3);
                }
                "r0r1" | "r1r0" => {
                    // Copy out of r0/r1 first so `IData` destination stores (which clobber r0)
                    // do not overwrite the return value.
                    writeln!(self.asm, "    mov a, r0").unwrap();
                    writeln!(self.asm, "    mov r2, a").unwrap();
                    writeln!(self.asm, "    mov a, r1").unwrap();
                    writeln!(self.asm, "    mov r3, a").unwrap();
                    self.emit_store_region_u16(dloc, R2, R3);
                }
                "r4r5" | "r5r4" => self.emit_store_region_u16(dloc, R4, R5),
                "r6r7" | "r7r6" => self.emit_store_region_u16(dloc, R6, R7),
                _ => self.emit_store_region_u16(dloc, R2, R3),
            },
            4 => match reg.as_str() {
                "dpl_dph_b_a" | "sdcc" | "dptr_b_a" => {
                    writeln!(self.asm, "    mov r5, a").unwrap();
                    writeln!(self.asm, "    mov r4, b").unwrap();
                    writeln!(self.asm, "    mov r3, dph").unwrap();
                    writeln!(self.asm, "    mov r2, dpl").unwrap();
                    self.emit_store_region_n_from_regs(dloc, 4, R2);
                }
                "r4r5r6r7" | "r4..r7" | "r4" => {
                    self.emit_store_region_n_from_regs(dloc, 4, R4);
                }
                _ => {
                    self.emit_store_region_n_from_regs(dloc, 4, R2);
                }
            },
            _ => {}
        }
    }
}
