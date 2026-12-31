//! Call lowering, HSM dispatch/transitions, Pool/Queue primitives, inline asm, and timing delays
//! for Motorola 68000.

use super::{Codegen, IndirectArgLoc, assign_indirect_param_locs, fn_label, sz_suf};
use crate::layout::type_size;
use aun_ir::codegen_util::is_signed_ty;
use aun_ir::{InlineAsmInst, IrType, SlotId, ValueId};
use std::fmt::Write;

fn clobbers_a5(
    clobbers: Option<&[String]>,
    regs: impl IntoIterator<Item = String>,
    template: Option<&str>,
) -> bool {
    if match clobbers {
        None => true,
        Some(cs) => cs.iter().any(|r| r.trim().eq_ignore_ascii_case("a5")),
    } {
        return true;
    }
    if regs
        .into_iter()
        .any(|r| r.trim().eq_ignore_ascii_case("a5"))
    {
        return true;
    }
    if let Some(t) = template
        && t.to_ascii_lowercase().contains("a5")
    {
        return true;
    }
    false
}

impl Codegen<'_> {
    /// Emits argument setup for a direct tail call (`bra {target}`), leaving callee-saved
    /// register restoration and `bra {target}` to `shrink_wrap::stitch_function` (#1004, #1010).
    pub(super) fn emit_tail_call_args(&mut self, fid: u32, func: u32, args: &[ValueId]) {
        let callee = &self.program.functions[func as usize];
        let param_tys: Vec<IrType> = (0..args.len())
            .map(|i| callee.locals[i].ty.clone())
            .collect();
        let (locs, _) = assign_indirect_param_locs(self.program, &param_tys);
        for (i, loc) in locs.iter().enumerate() {
            if matches!(loc, IndirectArgLoc::Stack { .. }) {
                let p_sz = type_size(self.program, &param_tys[i]);
                let p_addr = self.slot_addr(func, i as SlotId);
                self.emit_copy_val_to_addr(p_addr, fid, args[i], p_sz);
            }
        }
        for (i, loc) in locs.iter().enumerate() {
            if let IndirectArgLoc::Reg(reg) = *loc {
                let p_sz = type_size(self.program, &param_tys[i]);
                self.emit_load_val_reg(reg, fid, args[i], p_sz, is_signed_ty(&param_tys[i]));
            }
        }
    }

    pub(super) fn emit_call(
        &mut self,
        fid: u32,
        dst: Option<ValueId>,
        func: u32,
        args: &[ValueId],
    ) {
        let callee = &self.program.functions[func as usize];
        let param_tys: Vec<IrType> = (0..args.len())
            .map(|i| callee.locals[i].ty.clone())
            .collect();
        let (locs, _) = assign_indirect_param_locs(self.program, &param_tys);
        // Pass 1: copy memory-passed arguments (>3 scalars / aggregates) into Uchiguri slots.
        for (i, loc) in locs.iter().enumerate() {
            if matches!(loc, IndirectArgLoc::Stack { .. }) {
                let p_sz = type_size(self.program, &param_tys[i]);
                let p_addr = self.slot_addr(func, i as SlotId);
                self.emit_copy_val_to_addr(p_addr, fid, args[i], p_sz);
            }
        }
        // Pass 2: load register-passed arguments in ascending order (`d0`, `d1`, `d2` last so
        // any live caller-saved `d2` operand is read before `d2` is overwritten).
        for (i, loc) in locs.iter().enumerate() {
            if let IndirectArgLoc::Reg(reg) = *loc {
                let p_sz = type_size(self.program, &param_tys[i]);
                self.emit_load_val_reg(reg, fid, args[i], p_sz, is_signed_ty(&param_tys[i]));
            }
        }
        let target = fn_label(self.program, func);
        let _ = writeln!(self.asm, "    bsr {target}");
        if let Some(d_vid) = dst {
            let ret_sz = type_size(self.program, &callee.ret_ty);
            if ret_sz == 1 || ret_sz == 2 || ret_sz == 4 {
                if (ret_sz == 1 || ret_sz == 2)
                    && let Some(dst_r) = self.dst_reg(d_vid)
                    && !dst_r.starts_with('a')
                {
                    // Callee's Return always 32-bit zero-extends 1/2B scalar returns in `d0`;
                    // copying all 32 bits preserves zero-extension at identical 4-cycle cost (#997).
                    if dst_r != "d0" {
                        let _ = writeln!(self.asm, "    move.l d0, {dst_r}");
                    }
                    self.zext_reg_bits.insert(d_vid, (ret_sz * 8) as u8);
                } else {
                    self.emit_store_val_from_reg("d0", fid, d_vid, ret_sz);
                }
            } else if ret_sz > 0 {
                let d_addr = self.val_addr(fid, d_vid);
                self.emit_copy_bytes(d_addr, self.layout.ret_buf_addr, ret_sz);
            }
        }
    }

    pub(super) fn emit_call_indirect(
        &mut self,
        fid: u32,
        dst: Option<ValueId>,
        addr: ValueId,
        sig: Option<u32>,
        args: &[(ValueId, IrType)],
    ) -> Result<(), String> {
        let sig_def = sig.map(|sid| self.program.fn_ptr_sigs[sid as usize].clone());
        let is_aun_fn_ptr = sig_def
            .as_ref()
            .is_some_and(|sd| sd.params.iter().all(|(_, r)| r.is_empty()));
        if is_aun_fn_ptr && !args.is_empty() {
            let sd = sig_def.as_ref().unwrap();
            let param_tys: Vec<IrType> = args.iter().map(|(_, ty)| ty.clone()).collect();
            let (locs, total_stack) = assign_indirect_param_locs(self.program, &param_tys);
            if total_stack > 0 {
                let _ = writeln!(self.asm, "    suba.l #${total_stack:08X}, sp");
                for (i, loc) in locs.iter().enumerate() {
                    if let IndirectArgLoc::Stack { off, size } = *loc
                        && size > 0
                    {
                        let (arg_v, _) = args[i];
                        let a_ea = self.fmt_bss_ea(self.val_addr(fid, arg_v));
                        let _ = writeln!(self.asm, "    lea {a_ea}, a0");
                        if off == 0 {
                            let _ = writeln!(self.asm, "    movea.l sp, a1");
                        } else if off <= 32767 {
                            let _ = writeln!(self.asm, "    lea {off}(sp), a1");
                        } else {
                            let _ = writeln!(
                                self.asm,
                                "    movea.l sp, a1\n    adda.l #${off:08X}, a1"
                            );
                        }
                        self.emit_copy_ptr_to_ptr("a0", "a1", size, "d0");
                    }
                }
            }
            // Load target address into `a0` before loading `d0..d2` so an `addr` in `d2` is
            // read before `d2` is overwritten by the 3rd argument.
            self.emit_load_ptr("a0", fid, addr);
            for (i, loc) in locs.iter().enumerate() {
                if let IndirectArgLoc::Reg(reg) = *loc {
                    let (arg_v, _) = args[i];
                    let pty = &param_tys[i];
                    let sz = type_size(self.program, pty);
                    self.emit_load_val_reg(reg, fid, arg_v, sz, is_signed_ty(pty));
                }
            }
            let _ = writeln!(self.asm, "    jsr (a0)");
            if total_stack > 0 {
                let _ = writeln!(self.asm, "    adda.l #${total_stack:08X}, sp");
            }
            if let Some(d_vid) = dst
                && let Some((rty, _)) = &sd.ret
            {
                let d_addr = self.val_addr(fid, d_vid);
                let ret_sz = type_size(self.program, rty);
                if matches!(ret_sz, 1 | 2 | 4) {
                    self.emit_store_reg("d0", d_addr, ret_sz);
                } else if ret_sz > 0 {
                    self.emit_copy_bytes(d_addr, self.layout.ret_buf_addr, ret_sz);
                }
            }
            return Ok(());
        }

        let mut used_aregs: Vec<String> = Vec::new();
        if let Some(ref sd) = sig_def {
            for (_, reg) in &sd.params {
                if !reg.is_empty() {
                    used_aregs.push(reg.to_ascii_lowercase());
                }
            }
        }
        // Keep `a5` reserved for biased `.bss`/RAM base addressing and prefer caller-saved
        // address registers before callee-saved `a4`/`a6`.
        let call_reg = ["a2", "a3", "a0", "a1", "a4", "a6"]
            .into_iter()
            .find(|&r| !used_aregs.iter().any(|u| u == r))
            .ok_or_else(|| "aun-m68k: no free address register for indirect call".to_string())?;
        self.emit_load_ptr(call_reg, fid, addr);
        let mut deferred_a5: Option<(ValueId, IrType)> = None;
        for (i, &(arg_v, _)) in args.iter().enumerate() {
            let Some(ref sd) = sig_def else {
                return Err(
                    "aun-m68k: untyped indirect call with arguments is not supported".to_string(),
                );
            };
            let (pty, preg) = &sd.params[i];
            if preg.is_empty() {
                return Err(format!(
                    "aun-m68k: mixed bound/unbound parameter {i} in indirect call is not supported"
                ));
            }
            let r = preg.to_ascii_lowercase();
            if r == "a5" {
                deferred_a5 = Some((arg_v, pty.clone()));
            } else {
                let sz = type_size(self.program, pty);
                self.emit_load_val_reg(&r, fid, arg_v, sz, is_signed_ty(pty));
            }
        }
        if let Some((arg_v, pty)) = deferred_a5 {
            let sz = type_size(self.program, &pty);
            self.emit_load_val_reg("a5", fid, arg_v, sz, is_signed_ty(&pty));
        }
        let _ = writeln!(self.asm, "    jsr ({call_reg})");
        let touched_regs: Vec<String> = sig_def
            .as_ref()
            .map(|sd| {
                sd.params
                    .iter()
                    .map(|(_, r)| r.clone())
                    .chain(sd.ret.iter().map(|(_, r)| r.clone()))
                    .collect()
            })
            .unwrap_or_default();
        let need_reload_a5 = !is_aun_fn_ptr
            && clobbers_a5(
                sig_def.as_ref().and_then(|sd| sd.clobbers.as_deref()),
                touched_regs,
                None,
            );
        let ret_is_a5 = sig_def
            .as_ref()
            .and_then(|sd| sd.ret.as_ref())
            .is_some_and(|(_, r)| r.trim().eq_ignore_ascii_case("a5"));
        if need_reload_a5 {
            if dst.is_some() && ret_is_a5 {
                let _ = writeln!(self.asm, "    move.l a5, d0");
            }
            self.emit_load_a5_base();
        }
        if let Some(d_vid) = dst
            && let Some(ref sd) = sig_def
            && let Some((rty, rreg)) = &sd.ret
        {
            let d_addr = self.val_addr(fid, d_vid);
            let ret_sz = type_size(self.program, rty);
            if rreg.is_empty() && !matches!(ret_sz, 1 | 2 | 4) {
                if ret_sz > 0 {
                    self.emit_copy_bytes(d_addr, self.layout.ret_buf_addr, ret_sz);
                }
            } else {
                let r = if rreg.is_empty() || (need_reload_a5 && ret_is_a5) {
                    "d0".to_string()
                } else {
                    rreg.to_ascii_lowercase()
                };
                self.emit_store_reg(&r, d_addr, ret_sz);
            }
        }
        Ok(())
    }

    pub(super) fn emit_extern_call(
        &mut self,
        fid: u32,
        dst: Option<ValueId>,
        extern_fn: u32,
        args: &[ValueId],
    ) -> Result<(), String> {
        let ef = self.program.externs[extern_fn as usize].clone();
        let mut deferred_a5: Option<(ValueId, IrType)> = None;
        for (i, &arg) in args.iter().enumerate() {
            let (_, pty, preg) = &ef.params[i];
            if preg.is_empty() {
                return Err(format!(
                    "aun-m68k: extern `{}` parameter {i} requires a register binding",
                    ef.name
                ));
            }
            let r = preg.to_ascii_lowercase();
            if r == "a5" {
                deferred_a5 = Some((arg, pty.clone()));
            } else {
                let sz = type_size(self.program, pty);
                self.emit_load_val_reg(&r, fid, arg, sz, is_signed_ty(pty));
            }
        }
        if let Some((arg, pty)) = deferred_a5 {
            let sz = type_size(self.program, &pty);
            self.emit_load_val_reg("a5", fid, arg, sz, is_signed_ty(&pty));
        }
        if let Some(fixed) = ef.fixed_addr {
            let _ = writeln!(self.asm, "    jsr ${fixed:08X}.L");
        } else {
            let _ = writeln!(self.asm, "    jsr {}", ef.name);
        }
        let touched_regs: Vec<String> = ef
            .params
            .iter()
            .map(|(_, _, r)| r.clone())
            .chain(ef.ret.iter().map(|(_, r)| r.clone()))
            .collect();
        let need_reload_a5 = clobbers_a5(ef.clobbers.as_deref(), touched_regs, None);
        let ret_is_a5 = ef
            .ret
            .as_ref()
            .is_some_and(|(_, r)| r.trim().eq_ignore_ascii_case("a5"));
        if need_reload_a5 {
            if dst.is_some() && ret_is_a5 {
                let _ = writeln!(self.asm, "    move.l a5, d0");
            }
            self.emit_load_a5_base();
        }
        if let Some(d_vid) = dst
            && let Some((rty, rreg)) = &ef.ret
        {
            let r = if rreg.is_empty() || (need_reload_a5 && ret_is_a5) {
                "d0".to_string()
            } else {
                rreg.to_ascii_lowercase()
            };
            let d_addr = self.val_addr(fid, d_vid);
            let ret_sz = type_size(self.program, rty);
            self.emit_store_reg(&r, d_addr, ret_sz);
        }
        Ok(())
    }

    pub(super) fn emit_state_tag(
        &mut self,
        fid: u32,
        dst: ValueId,
        machine_addr: ValueId,
        machine_id: u32,
    ) {
        let tag_off = self.program.machines[machine_id as usize].tag_offset as u32;
        let d_ea = self.dst_ea(fid, dst);
        if let Some(ar) = self.addr_in_areg(machine_addr)
            && tag_off <= 32767
        {
            if tag_off == 0 {
                let _ = writeln!(self.asm, "    move.b ({ar}), {d_ea}");
            } else {
                let _ = writeln!(self.asm, "    move.b {tag_off}({ar}), {d_ea}");
            }
            return;
        }
        let p_ea = self.val_ea(fid, machine_addr);
        let _ = writeln!(self.asm, "    movea.l {p_ea}, a0");
        if tag_off != 0 {
            let _ = writeln!(self.asm, "    adda.l #${tag_off:08X}, a0");
        }
        let _ = writeln!(self.asm, "    move.b (a0), {d_ea}");
    }

    /// Stores the new state tag. Hooks and payload stores were expanded by
    /// `aun_ir::transition`.
    pub(super) fn emit_state_transition(
        &mut self,
        fid: u32,
        machine_id: u32,
        machine_addr: ValueId,
        to_state: u8,
    ) {
        let tag_off = self.program.machines[machine_id as usize].tag_offset;
        let p_ea = self.val_ea(fid, machine_addr);
        let _ = writeln!(self.asm, "    movea.l {p_ea}, a0");
        if tag_off == 0 {
            let _ = writeln!(self.asm, "    move.b #${to_state:02X}, (a0)");
        } else if tag_off <= 0x7FFF {
            let _ = writeln!(self.asm, "    move.b #${to_state:02X}, {tag_off}(a0)");
        } else {
            let _ = writeln!(
                self.asm,
                "    adda.l #${tag_off:08X}, a0\n    move.b #${to_state:02X}, (a0)"
            );
        }
    }

    pub(super) fn emit_state_dispatch(
        &mut self,
        fid: u32,
        dst: Option<ValueId>,
        machine_id: u32,
        method: &str,
        machine_addr: ValueId,
        args: &[ValueId],
    ) {
        let m = &self.program.machines[machine_id as usize];
        let handlers: Vec<(u8, u32)> = m
            .states
            .iter()
            .filter_map(|st| st.methods.get(method).map(|&cid| (st.id, cid)))
            .collect();
        if handlers.is_empty() {
            return;
        }
        let tag_off = m.tag_offset as u32;
        let p_ea = self.val_ea(fid, machine_addr);
        let done_lbl = self.fresh_lbl("sdisp_done");
        let _ = writeln!(self.asm, "    movea.l {p_ea}, a0");
        if tag_off != 0 {
            let _ = writeln!(self.asm, "    adda.l #${tag_off:08X}, a0");
        }

        let min_id = handlers.iter().map(|&(id, _)| id).min().unwrap();
        let max_id = handlers.iter().map(|&(id, _)| id).max().unwrap();
        let span = (max_id as usize - min_id as usize) + 1;
        if handlers.len() >= 4 && handlers.len() * 2 >= span {
            let mut tbl_callees: Vec<Option<u32>> = vec![None; span];
            for &(id, cid) in &handlers {
                tbl_callees[(id - min_id) as usize] = Some(cid);
            }
            let tbl_lbl = self.fresh_lbl("sdtbl");
            let _ = writeln!(self.asm, "    moveq #0, d0\n    move.b (a0), d0");
            if min_id > 0 {
                let _ = writeln!(
                    self.asm,
                    "    subi.w #${:04X}, d0\n    bcs {done_lbl}",
                    u16::from(min_id)
                );
            }
            if max_id < 255 {
                let max_off = u16::from(max_id - min_id);
                let _ = writeln!(
                    self.asm,
                    "    cmpi.w #${max_off:04X}, d0\n    bhi {done_lbl}"
                );
            }
            // Emit deduplicated per-callee dispatch trampolines + jump table.
            let mut callee_tramps: std::collections::HashMap<u32, String> =
                std::collections::HashMap::new();
            let mut entry_lbls: Vec<String> = Vec::with_capacity(span);
            for cid_opt in tbl_callees {
                let Some(callee_id) = cid_opt else {
                    entry_lbls.push(done_lbl.clone());
                    continue;
                };
                if let Some(existing) = callee_tramps.get(&callee_id) {
                    entry_lbls.push(existing.clone());
                    continue;
                }
                let tramp = self.fresh_lbl("sdarm");
                let saved_asm = std::mem::take(&mut self.asm);
                let _ = writeln!(self.asm, "    .align 2\n{tramp}:");
                self.emit_state_dispatch_call(fid, dst, callee_id, &p_ea, args);
                let _ = writeln!(self.asm, "    bra {done_lbl}");
                let body = std::mem::replace(&mut self.asm, saved_asm);
                self.fn_jump_tables.push_str(&body);
                callee_tramps.insert(callee_id, tramp.clone());
                entry_lbls.push(tramp);
            }
            self.emit_jump_table(tbl_lbl, entry_lbls);
            let _ = writeln!(self.asm, "{done_lbl}:");
            return;
        }

        let _ = writeln!(self.asm, "    move.b (a0), d0");
        for &(st_id, callee_id) in &handlers {
            let next_lbl = self.fresh_lbl("sdisp_next");
            let _ = writeln!(self.asm, "    cmpi.b #${st_id:02X}, d0\n    bne {next_lbl}");
            self.emit_state_dispatch_call(fid, dst, callee_id, &p_ea, args);
            let _ = writeln!(self.asm, "    bra {done_lbl}\n{next_lbl}:");
        }
        let _ = writeln!(self.asm, "{done_lbl}:");
    }

    fn emit_state_dispatch_call(
        &mut self,
        fid: u32,
        dst: Option<ValueId>,
        callee_id: u32,
        p_ea: &str,
        args: &[ValueId],
    ) {
        let callee = &self.program.functions[callee_id as usize];
        let param_tys: Vec<IrType> = (0..=args.len())
            .map(|i| callee.locals[i].ty.clone())
            .collect();
        let (locs, _) = assign_indirect_param_locs(self.program, &param_tys);
        // Pass 1: copy memory-passed method arguments into Uchiguri slots.
        for (i, &arg) in args.iter().enumerate() {
            if matches!(locs[i + 1], IndirectArgLoc::Stack { .. }) {
                let p_sz = type_size(self.program, &param_tys[i + 1]);
                let p_addr = self.slot_addr(callee_id, (i + 1) as SlotId);
                self.emit_copy_val_to_addr(p_addr, fid, arg, p_sz);
            }
        }
        // Pass 2: param 0 (`&mut Machine`) goes in `d0`, followed by `d1`/`d2` scalar args.
        let _ = writeln!(self.asm, "    move.l {p_ea}, d0");
        for (i, &arg) in args.iter().enumerate() {
            if let IndirectArgLoc::Reg(reg) = locs[i + 1] {
                let p_sz = type_size(self.program, &param_tys[i + 1]);
                self.emit_load_val_reg(reg, fid, arg, p_sz, is_signed_ty(&param_tys[i + 1]));
            }
        }
        let target = fn_label(self.program, callee_id);
        let _ = writeln!(self.asm, "    bsr {target}");
        if let Some(d_vid) = dst {
            let ret_sz = type_size(self.program, &callee.ret_ty);
            if ret_sz == 1 || ret_sz == 2 || ret_sz == 4 {
                if (ret_sz == 1 || ret_sz == 2)
                    && let Some(dst_r) = self.dst_reg(d_vid)
                    && !dst_r.starts_with('a')
                {
                    // Callee's Return always 32-bit zero-extends 1/2B scalar returns in `d0`;
                    // copying all 32 bits preserves zero-extension at identical 4-cycle cost (#997).
                    if dst_r != "d0" {
                        let _ = writeln!(self.asm, "    move.l d0, {dst_r}");
                    }
                    self.zext_reg_bits.insert(d_vid, (ret_sz * 8) as u8);
                } else {
                    self.emit_store_val_from_reg("d0", fid, d_vid, ret_sz);
                }
            } else if ret_sz > 0 {
                let d_addr = self.val_addr(fid, d_vid);
                self.emit_copy_bytes(d_addr, self.layout.ret_buf_addr, ret_sz);
            }
        }
    }

    pub(super) fn emit_critical_enter(&mut self) {
        let custom = self.program.target.as_ref().and_then(|t| {
            t.interrupt_controllers
                .iter()
                .map(|ic| ic.disable_asm.as_str())
                .find(|s| !s.is_empty())
        });
        if let Some(tmpl) = custom {
            for line in tmpl.lines() {
                let t = line.trim();
                if !t.is_empty() {
                    let _ = writeln!(self.asm, "    {t}");
                }
            }
        } else {
            let _ = writeln!(self.asm, "    ori.w #$0700, sr");
        }
    }

    pub(super) fn emit_critical_exit(&mut self) {
        let custom = self.program.target.as_ref().and_then(|t| {
            t.interrupt_controllers
                .iter()
                .map(|ic| ic.enable_asm.as_str())
                .find(|s| !s.is_empty())
        });
        if let Some(tmpl) = custom {
            for line in tmpl.lines() {
                let t = line.trim();
                if !t.is_empty() {
                    let _ = writeln!(self.asm, "    {t}");
                }
            }
        } else {
            let _ = writeln!(self.asm, "    andi.w #$F8FF, sr");
        }
    }

    /// A straight-through wrapper has no live MIR temporaries across the asm.
    /// Forward full-width register arguments and read extra parameters directly
    /// from their incoming slots. Reject permutations requiring parallel moves.
    pub(super) fn try_forward_asm(
        &mut self,
        fid: u32,
        locs: &[IndirectArgLoc],
        saved: &[&'static str],
    ) -> bool {
        use aun_ir::{IrInst, Terminator};
        let f = &self.program.functions[fid as usize];
        let [bb] = f.blocks.as_slice() else {
            return false;
        };
        let [loads @ .., IrInst::InlineAsm(asm)] = bb.insts.as_slice() else {
            return false;
        };
        if loads.is_empty() || loads.len() != asm.inputs.len() || !asm.outputs.is_empty() {
            return false;
        }
        match (&bb.term, &asm.dst) {
            (Terminator::Return(None), None) => {}
            (Terminator::Return(Some(v)), Some((reg, dst, ty)))
                if v == dst
                    && reg.eq_ignore_ascii_case("d0")
                    && type_size(self.program, ty) == 4 => {}
            _ => return false,
        }
        let mut params = std::collections::HashMap::new();
        for inst in loads {
            let IrInst::LoadLocal { dst, slot, ty } = inst else {
                return false;
            };
            if *slot as usize >= locs.len() || type_size(self.program, ty) != 4 {
                return false;
            }
            params.insert(*dst, *slot);
        }
        let mut incoming = Vec::new();
        let mut used = std::collections::HashSet::new();
        for (reg, v, ty) in &asm.inputs {
            let Some(&slot) = params.get(v) else {
                return false;
            };
            let r = reg.to_ascii_lowercase();
            if type_size(self.program, ty) != 4
                || !matches!(r.as_bytes(), [b'd', b'0'..=b'7'])
                || !used.insert(r.clone())
            {
                return false;
            }
            match locs[slot as usize] {
                IndirectArgLoc::Reg(src) if src == r => {}
                IndirectArgLoc::Stack { size: 4, .. } => incoming.push((slot, r)),
                _ => return false,
            }
        }
        super::shrink_wrap::emit_save_regs(&mut self.asm, saved);
        let _ = writeln!(self.asm, "{}_bb{}:", fn_label(self.program, fid), bb.id);
        for (slot, r) in incoming {
            let ea = self.fmt_bss_ea(self.slot_addr(fid, slot));
            let _ = writeln!(self.asm, "    move.l {ea}, {r}");
        }
        let mut body = asm.clone();
        body.inputs.clear();
        body.dst = None;
        self.emit_inline_asm(fid, &body);
        super::shrink_wrap::emit_restore_regs(&mut self.asm, saved);
        let _ = writeln!(self.asm, "    rts");
        true
    }

    pub(super) fn emit_inline_asm(&mut self, fid: u32, asm: &InlineAsmInst) {
        let InlineAsmInst {
            template,
            inputs,
            outputs,
            dst,
            clobbers,
            ..
        } = asm;
        // Load all non-`a5` inputs first while `a5` still holds the `.bss`/RAM base pointer,
        // then load any `a5` input last.
        let mut deferred_a5: Option<(ValueId, IrType)> = None;
        for (reg, val, ty) in inputs {
            let r = reg.to_ascii_lowercase();
            if r == "a5" {
                deferred_a5 = Some((*val, ty.clone()));
            } else {
                let sz = type_size(self.program, ty);
                self.emit_load_val_reg(&r, fid, *val, sz, is_signed_ty(ty));
            }
        }
        if let Some((val, ty)) = deferred_a5 {
            let sz = type_size(self.program, &ty);
            self.emit_load_val_reg("a5", fid, val, sz, is_signed_ty(&ty));
        }
        let expanded = self.expand_asm_template(template);
        for line in expanded.lines() {
            let t = line.trim();
            if !t.is_empty() {
                if t.ends_with(':') {
                    let _ = writeln!(self.asm, "{t}");
                } else {
                    let _ = writeln!(self.asm, "    {t}");
                }
            }
        }
        let touched_regs: Vec<String> = inputs
            .iter()
            .map(|(r, _, _)| r.clone())
            .chain(outputs.iter().map(|(r, _, _)| r.clone()))
            .chain(dst.iter().map(|(r, _, _)| r.clone()))
            .collect();
        let need_reload_a5 = clobbers_a5(clobbers.as_deref(), touched_regs, Some(template));
        // Push output registers BEFORE reloading `a5` or storing `dst` (which may clobber `d0`/`a5`).
        if !outputs.is_empty() {
            for (reg, _, _) in outputs.iter().rev() {
                let r = reg.to_ascii_lowercase();
                let _ = writeln!(self.asm, "    move.l {r}, -(sp)");
            }
        }
        let dst_is_a5 = dst
            .as_ref()
            .is_some_and(|(r, _, _)| r.trim().eq_ignore_ascii_case("a5"));
        if need_reload_a5 {
            if dst_is_a5 {
                let _ = writeln!(self.asm, "    move.l a5, d0");
            }
            self.emit_load_a5_base();
        }
        if let Some((reg, out_v, ty)) = dst {
            let r = if need_reload_a5 && dst_is_a5 {
                "d0".to_string()
            } else {
                reg.to_ascii_lowercase()
            };
            let sz = type_size(self.program, ty);
            self.emit_store_val_from_reg(&r, fid, *out_v, sz);
        }
        if !outputs.is_empty() {
            for (_, addr_v, ty) in outputs {
                let sz = type_size(self.program, ty);
                let sf = sz_suf(sz);
                let _ = writeln!(self.asm, "    move.l (sp)+, d0");
                self.emit_load_ptr("a0", fid, *addr_v);
                let _ = writeln!(self.asm, "    move.{sf} d0, (a0)");
            }
        }
    }

    pub(super) fn emit_pool_alloc(
        &mut self,
        fid: u32,
        dst: ValueId,
        pool_addr: ValueId,
        init_addr: ValueId,
        elem_size: u16,
        capacity: u16,
    ) {
        let d_ea = self.fmt_bss_ea(self.val_addr(fid, dst));
        if capacity == 0 {
            let _ = writeln!(self.asm, "    move.b #$FF, {d_ea}");
            return;
        }
        let bitmap_off = u32::from(elem_size) * u32::from(capacity);
        let scan_lbl = self.fresh_lbl("palloc_lp");
        let found_lbl = self.fresh_lbl("palloc_ok");
        let full_lbl = self.fresh_lbl("palloc_full");
        let done_lbl = self.fresh_lbl("palloc_dn");
        self.emit_load_ptr("a0", fid, pool_addr);
        if bitmap_off != 0 {
            let _ = writeln!(self.asm, "    adda.l #${bitmap_off:08X}, a0");
        }
        let _ = writeln!(
            self.asm,
            "    moveq #0, d0\n{scan_lbl}:\n    cmpi.w #${capacity:04X}, d0\n    bcc {full_lbl}\n    move.l d0, d1\n    lsr.w #3, d1\n    lea (a0, d1.w), a1\n    move.l d0, d1\n    andi.w #$0007, d1\n    moveq #1, d2\n    lsl.b d1, d2\n    move.b (a1), d1\n    and.b d2, d1\n    beq {found_lbl}\n    addq.w #1, d0\n    bra {scan_lbl}\n{found_lbl}:\n    move.b (a1), d1\n    or.b d2, d1\n    move.b d1, (a1)\n    move.b d0, {d_ea}"
        );
        if elem_size > 0 {
            self.emit_scale_u16_d0(elem_size);
            self.emit_load_ptr("a1", fid, pool_addr);
            let _ = writeln!(self.asm, "    adda.l d0, a1");
            self.emit_load_ptr("a0", fid, init_addr);
            self.emit_copy_ptr_to_ptr("a0", "a1", elem_size, "d0");
        }
        let _ = writeln!(
            self.asm,
            "    bra {done_lbl}\n{full_lbl}:\n    move.b #$FF, {d_ea}\n{done_lbl}:"
        );
    }

    pub(super) fn emit_pool_free(
        &mut self,
        fid: u32,
        pool_addr: ValueId,
        handle: ValueId,
        elem_size: u16,
        capacity: u16,
    ) {
        let bitmap_off = u32::from(elem_size) * u32::from(capacity);
        let h_sz = self.val_size(fid, handle);
        let done_lbl = self.fresh_lbl("pfree_dn");
        self.emit_load_val_reg("d0", fid, handle, h_sz, false);
        if self.opts.check_bounds {
            let ok_rng = self.fresh_lbl("pfree_rng");
            let _ = writeln!(
                self.asm,
                "    cmpi.w #${capacity:04X}, d0\n    bcs {ok_rng}\n    jmp __aun_halt\n{ok_rng}:"
            );
        } else {
            let _ = writeln!(
                self.asm,
                "    cmpi.w #${capacity:04X}, d0\n    bcc {done_lbl}"
            );
        }
        self.emit_load_ptr("a0", fid, pool_addr);
        if bitmap_off != 0 {
            let _ = writeln!(self.asm, "    adda.l #${bitmap_off:08X}, a0");
        }
        let _ = writeln!(
            self.asm,
            "    move.l d0, d1\n    lsr.w #3, d1\n    lea (a0, d1.w), a1\n    andi.w #$0007, d0\n    moveq #1, d2\n    lsl.b d0, d2\n    move.b (a1), d1"
        );
        if self.opts.check_bounds {
            let live_ok = self.fresh_lbl("pfree_live");
            let _ = writeln!(
                self.asm,
                "    move.b d1, d0\n    and.b d2, d0\n    bne {live_ok}\n    jmp __aun_halt\n{live_ok}:"
            );
        }
        let _ = writeln!(
            self.asm,
            "    not.b d2\n    and.b d2, d1\n    move.b d1, (a1)\n{done_lbl}:"
        );
    }

    pub(super) fn emit_pool_elem_addr(
        &mut self,
        fid: u32,
        dst: ValueId,
        pool_addr: ValueId,
        handle: ValueId,
        elem_size: u16,
        capacity: u16,
    ) {
        let bitmap_off = u32::from(elem_size) * u32::from(capacity);
        let h_sz = self.val_size(fid, handle);
        let d_ea = self.fmt_bss_ea(self.val_addr(fid, dst));
        self.emit_load_val_reg("d0", fid, handle, h_sz, false);
        self.emit_load_ptr("a0", fid, pool_addr);
        if self.opts.check_bounds {
            let ok_rng = self.fresh_lbl("pelem_rng");
            let ok_live = self.fresh_lbl("pelem_live");
            let _ = writeln!(
                self.asm,
                "    cmpi.w #${capacity:04X}, d0\n    bcs {ok_rng}\n    jmp __aun_halt\n{ok_rng}:\n    movea.l a0, a1"
            );
            if bitmap_off != 0 {
                let _ = writeln!(self.asm, "    adda.l #${bitmap_off:08X}, a1");
            }
            let _ = writeln!(
                self.asm,
                "    move.l d0, d1\n    lsr.w #3, d1\n    move.b (a1, d1.w), d2\n    move.l d0, d1\n    andi.w #$0007, d1\n    lsr.b d1, d2\n    andi.b #$01, d2\n    bne {ok_live}\n    jmp __aun_halt\n{ok_live}:"
            );
        }
        self.emit_scale_u16_d0(elem_size);
        let _ = writeln!(self.asm, "    adda.l d0, a0\n    move.l a0, {d_ea}");
    }

    pub(super) fn emit_queue_push(
        &mut self,
        fid: u32,
        dst: ValueId,
        queue_addr: ValueId,
        val: ValueId,
        elem_ty: &IrType,
        capacity: u16,
    ) {
        let esz = type_size(self.program, elem_ty);
        let head_off = u32::from(esz) * u32::from(capacity);
        let mask = (capacity as u8).wrapping_sub(1);
        let d_ea = self.fmt_bss_ea(self.val_addr(fid, dst));
        let full_lbl = self.fresh_lbl("qpush_full");
        let done_lbl = self.fresh_lbl("qpush_dn");
        self.emit_load_ptr("a0", fid, queue_addr);
        let _ = writeln!(self.asm, "    movea.l a0, a1");
        if head_off != 0 {
            let _ = writeln!(self.asm, "    adda.l #${head_off:08X}, a1");
        }
        let _ = writeln!(
            self.asm,
            "    moveq #0, d0\n    move.b 1(a1), d0\n    move.b d0, d1\n    addq.b #1, d1\n    andi.b #${mask:02X}, d1\n    cmp.b (a1), d1\n    beq {full_lbl}"
        );
        if esz > 0 {
            self.emit_scale_u16_d0(esz);
            let _ = writeln!(self.asm, "    adda.l d0, a0");
            if elem_ty.is_scalar() {
                let v_ea = self.fmt_bss_ea(self.val_addr(fid, val));
                let _ = writeln!(self.asm, "    lea {v_ea}, a1");
            } else {
                self.emit_load_ptr("a1", fid, val);
            }
            self.emit_copy_ptr_to_ptr("a1", "a0", esz, "d2");
            // Reload head/tail pointer and commit `tail` after element bytes are written.
            self.emit_load_ptr("a1", fid, queue_addr);
            if head_off != 0 {
                let _ = writeln!(self.asm, "    adda.l #${head_off:08X}, a1");
            }
        }
        let _ = writeln!(
            self.asm,
            "    move.b d1, 1(a1)\n    move.b #$01, {d_ea}\n    bra {done_lbl}\n{full_lbl}:\n    clr.b {d_ea}\n{done_lbl}:"
        );
    }

    pub(super) fn emit_queue_pop(
        &mut self,
        fid: u32,
        dst: ValueId,
        queue_addr: ValueId,
        out_addr: ValueId,
        elem_size: u16,
        capacity: u16,
    ) {
        let head_off = u32::from(elem_size) * u32::from(capacity);
        let mask = (capacity as u8).wrapping_sub(1);
        let d_ea = self.fmt_bss_ea(self.val_addr(fid, dst));
        let empty_lbl = self.fresh_lbl("qpop_empty");
        let done_lbl = self.fresh_lbl("qpop_dn");
        self.emit_load_ptr("a0", fid, queue_addr);
        let _ = writeln!(self.asm, "    movea.l a0, a1");
        if head_off != 0 {
            let _ = writeln!(self.asm, "    adda.l #${head_off:08X}, a1");
        }
        let _ = writeln!(
            self.asm,
            "    moveq #0, d0\n    move.b (a1), d0\n    cmp.b 1(a1), d0\n    beq {empty_lbl}\n    move.b d0, d1\n    addq.b #1, d1\n    andi.b #${mask:02X}, d1"
        );
        if elem_size > 0 {
            self.emit_scale_u16_d0(elem_size);
            let _ = writeln!(self.asm, "    adda.l d0, a0");
            self.emit_load_ptr("a1", fid, out_addr);
            self.emit_copy_ptr_to_ptr("a0", "a1", elem_size, "d2");
            // Reload head/tail pointer and commit `head` after element bytes are read.
            self.emit_load_ptr("a1", fid, queue_addr);
            if head_off != 0 {
                let _ = writeln!(self.asm, "    adda.l #${head_off:08X}, a1");
            }
        }
        let _ = writeln!(
            self.asm,
            "    move.b d1, (a1)\n    move.b #$01, {d_ea}\n    bra {done_lbl}\n{empty_lbl}:\n    clr.b {d_ea}\n{done_lbl}:"
        );
    }

    pub(super) fn emit_queue_is_empty(
        &mut self,
        fid: u32,
        dst: ValueId,
        queue_addr: ValueId,
        elem_size: u16,
        capacity: u16,
    ) {
        let head_off = u32::from(elem_size) * u32::from(capacity);
        let d_ea = self.dst_ea(fid, dst);
        self.emit_load_ptr("a0", fid, queue_addr);
        if head_off != 0 {
            let _ = writeln!(self.asm, "    adda.l #${head_off:08X}, a0");
        }
        let _ = writeln!(
            self.asm,
            "    move.b (a0), d0\n    cmp.b 1(a0), d0\n    seq d0\n    neg.b d0\n    move.b d0, {d_ea}"
        );
    }

    pub(super) fn emit_queue_len(
        &mut self,
        fid: u32,
        dst: ValueId,
        queue_addr: ValueId,
        elem_size: u16,
        capacity: u16,
    ) {
        let head_off = u32::from(elem_size) * u32::from(capacity);
        let mask = (capacity as u8).wrapping_sub(1);
        let d_ea = self.dst_ea(fid, dst);
        self.emit_load_ptr("a0", fid, queue_addr);
        if head_off != 0 {
            let _ = writeln!(self.asm, "    adda.l #${head_off:08X}, a0");
        }
        let _ = writeln!(
            self.asm,
            "    move.b 1(a0), d0\n    sub.b (a0), d0\n    andi.b #${mask:02X}, d0\n    move.b d0, {d_ea}"
        );
    }

    pub(super) fn emit_delay_cycles(&mut self, cycles: u32) {
        if cycles == 0 {
            return;
        }
        if cycles <= 28 {
            for _ in 0..cycles.div_ceil(4) {
                let _ = writeln!(self.asm, "    nop");
            }
        } else if cycles <= 655_372 {
            // move.w #k, d0 (8T) + k*10T + 14T = 22 + 10*k cycles.
            let k = (cycles - 22) / 10;
            let rem = cycles - (22 + 10 * k);
            let lbl = self.fresh_lbl("dly");
            let _ = writeln!(
                self.asm,
                "    move.w #${:04X}, d0\n{lbl}:\n    dbra d0, {lbl}",
                k as u16
            );
            for _ in 0..rem.div_ceil(4) {
                let _ = writeln!(self.asm, "    nop");
            }
        } else {
            // move.l #count, d0 (12T) + count * (subq.l #1 (8T) + bne.w (10T))
            let count = (cycles - 12).div_ceil(18).max(1);
            let lbl = self.fresh_lbl("dly32");
            self.emit_load_imm32("d0", count);
            let _ = writeln!(self.asm, "{lbl}:\n    subq.l #1, d0\n    bne {lbl}");
        }
    }

    fn resolve_asm_sym(&self, name: &str) -> String {
        for (idx, g) in self.program.globals.iter().enumerate() {
            if g.name == name {
                return match self.layout.global_locs[&idx] {
                    crate::layout::GlobalLoc::Rom(gid) => format!("__aun_rom_g{gid}"),
                    crate::layout::GlobalLoc::Ram(a) => format!("${a:08X}"),
                    crate::layout::GlobalLoc::Data(0) => "__aun_data_base".to_string(),
                    crate::layout::GlobalLoc::Data(off) => format!("__aun_data_base+${off:08X}"),
                    crate::layout::GlobalLoc::Bss(0) => "__aun_bss_base".to_string(),
                    crate::layout::GlobalLoc::Bss(off) => format!("__aun_bss_base+${off:08X}"),
                };
            }
        }
        for (fid, f) in self.program.functions.iter().enumerate() {
            if f.name == name {
                return fn_label(self.program, fid as u32);
            }
        }
        for ef in &self.program.externs {
            if ef.name == name {
                return ef
                    .fixed_addr
                    .map_or_else(|| ef.name.clone(), |a| format!("${a:08X}"));
            }
        }
        name.to_string()
    }

    pub(super) fn expand_asm_template(&self, template: &str) -> String {
        let mut out = String::with_capacity(template.len());
        let mut rest = template;
        while let Some(pos) = rest.find("@aun_sym(") {
            out.push_str(&rest[..pos]);
            let after = &rest[pos + "@aun_sym(".len()..];
            if let Some(end) = after.find(')') {
                let sym = after[..end].trim();
                out.push_str(&self.resolve_asm_sym(sym));
                rest = &after[end + 1..];
            } else {
                out.push_str("@aun_sym(");
                rest = after;
            }
        }
        out.push_str(rest);
        out
    }

    /// Place the optional .X header before startup and all executable
    /// naked bodies alongside the ordinary functions in stable ID order.
    pub(super) fn emit_naked_bodies(&mut self, header: bool) {
        let mut ids: Vec<u32> = self.program.naked_bodies.keys().copied().collect();
        ids.sort_unstable();
        for eid in ids {
            let ef = &self.program.externs[eid as usize];
            if (self.layout.x68k_exec && ef.name == "__aun_x68k_header") != header {
                continue;
            }
            let _ = writeln!(self.asm, "    .align 2\n{}:", ef.name);
            let body = &self.program.naked_bodies[&eid];
            let expanded = self.expand_asm_template(&body.template);
            for t in expanded.lines().map(str::trim).filter(|t| !t.is_empty()) {
                let indent = if t.ends_with(':') { "" } else { "    " };
                let _ = writeln!(self.asm, "{indent}{t}");
            }
            if header {
                self.asm.push_str("    .align 2\n");
            }
        }
    }

    pub(super) fn render_entry_a5_init(
        &mut self,
        fid: u32,
        mode: &super::shrink_wrap::EntryMode,
    ) -> String {
        if !mode.is_ext() {
            return String::new();
        }
        let f = &self.program.functions[fid as usize];
        let saved = std::mem::take(&mut self.asm);
        if f.is_fixed_abi
            && f.ret_reg
                .as_deref()
                .is_some_and(|r| r.eq_ignore_ascii_case("a5"))
            && f.param_regs
                .iter()
                .any(|p| p.as_deref().is_some_and(|r| r.eq_ignore_ascii_case("a5")))
        {
            let _ = writeln!(self.asm, "    move.l a5, d0");
        }
        self.emit_load_a5_base();
        std::mem::replace(&mut self.asm, saved)
    }

    pub(super) fn emit_fixed_abi_entry_params(&mut self, fid: u32, ret_reg: Option<&str>) {
        let f = &self.program.functions[fid as usize];
        let saved = super::shrink_wrap::entry_save_regs(ret_reg);
        let store_param = |cg: &mut Self, i: usize, src_ea: &str, sz: u16| {
            let sid = i as SlotId;
            if let Some(&slot_r) = cg.cur_slot_regs.get(&sid) {
                if slot_r.starts_with('a') {
                    let _ = writeln!(cg.asm, "    movea.l {src_ea}, {slot_r}");
                } else {
                    let sf = sz_suf(sz);
                    let _ = writeln!(cg.asm, "    move.{sf} {src_ea}, {slot_r}");
                }
            } else {
                let dst_ea = cg.fmt_bss_ea(cg.slot_addr(fid, sid));
                let sf = sz_suf(sz);
                let _ = writeln!(cg.asm, "    move.{sf} {src_ea}, {dst_ea}");
            }
        };
        // 1. Copy any parameter whose input register is excluded from `movem.l` (i.e. matches
        //    `ret_reg`) first while it still holds the caller's live value.
        for (i, reg_opt) in f.param_regs.iter().enumerate() {
            let Some(reg) = reg_opt.as_deref() else {
                continue;
            };
            if saved.iter().any(|&s| s.eq_ignore_ascii_case(reg)) {
                continue;
            }
            let sz = super::type_size(self.program, &f.locals[i].ty);
            let src_reg = if reg.eq_ignore_ascii_case("a5") {
                "d0"
            } else {
                reg
            };
            store_param(self, i, src_reg, sz);
        }
        // 2. Load all remaining parameters from their `movem.l` stack slots (big-endian 32-bit
        //    slots ordered `d0..d7, a0..a6`), guaranteeing zero register collisions even for `in a5`.
        for (i, reg_opt) in f.param_regs.iter().enumerate() {
            let Some(reg) = reg_opt.as_deref() else {
                continue;
            };
            let Some(pos) = saved.iter().position(|&s| s.eq_ignore_ascii_case(reg)) else {
                continue;
            };
            let sz = super::type_size(self.program, &f.locals[i].ty);
            let sub_off = match sz {
                1 => 3usize,
                2 => 2usize,
                _ => 0usize,
            };
            let sp_off = pos * 4 + sub_off;
            let src_ea = if sp_off == 0 {
                "(sp)".to_string()
            } else {
                format!("{sp_off}(sp)")
            };
            store_param(self, i, &src_ea, sz);
        }
    }

    /// Emits shared on-demand 32-bit arithmetic runtime helpers referenced by any function.
    /// Every helper preserves callee-saved registers `d3-d7/a0-a6`.
    pub(super) fn emit_runtime_helpers(&mut self) {
        self.emit_naked_bodies(false);
        if self.runtime_needs.mul32 {
            // __aun_mul32: d0 = (d0 * d1) as u32; clobbers d0-d2, preserves d3-d7/a0-a6.
            let _ = writeln!(
                self.asm,
                "    .align 2\n__aun_mul32:\n    movem.l d3-d4, -(sp)\n    move.l d0, d2\n    move.l d1, d3\n    move.l d0, d4\n    mulu.w d1, d0\n    swap d2\n    mulu.w d1, d2\n    swap d3\n    mulu.w d4, d3\n    add.w d3, d2\n    swap d2\n    clr.w d2\n    add.l d2, d0\n    movem.l (sp)+, d3-d4\n    rts"
            );
        }
        if self.runtime_needs.udiv32 {
            // __aun_udiv32: unsigned d0 / d1 -> d0 = quot, d2 = rem; preserves d3-d7/a0-a6.
            let _ = writeln!(
                self.asm,
                "    .align 2\n__aun_udiv32:\n    move.l d3, -(sp)\n    clr.l d2\n    moveq #31, d3\n__ud32_lp:\n    tst.l d2\n    bmi __ud32_ge\n    lsl.l #1, d2\n    tst.l d0\n    bge __ud32_nm\n    addq.l #1, d2\n__ud32_nm:\n    lsl.l #1, d0\n    cmp.l d1, d2\n    bcs __ud32_ns\n    sub.l d1, d2\n    addq.l #1, d0\n    bra __ud32_ns\n__ud32_ge:\n    lsl.l #1, d2\n    tst.l d0\n    bge __ud32_nm2\n    addq.l #1, d2\n__ud32_nm2:\n    lsl.l #1, d0\n    sub.l d1, d2\n    addq.l #1, d0\n__ud32_ns:\n    dbra d3, __ud32_lp\n    move.l (sp)+, d3\n    rts"
            );
        }
        if self.runtime_needs.sdiv32 {
            // __aun_sdiv32: signed d0 / d1 -> d0 = quot, d2 = rem; preserves d3-d7/a0-a6.
            let _ = writeln!(
                self.asm,
                "    .align 2\n__aun_sdiv32:\n    movem.l d3-d5, -(sp)\n    move.l d0, d4\n    move.l d0, d5\n    eor.l d1, d5\n    tst.l d0\n    bge __sd32_p0\n    neg.l d0\n__sd32_p0:\n    tst.l d1\n    bge __sd32_p1\n    neg.l d1\n__sd32_p1:\n    clr.l d2\n    moveq #31, d3\n__sd32_lp:\n    tst.l d2\n    bmi __sd32_ge\n    lsl.l #1, d2\n    tst.l d0\n    bge __sd32_nm\n    addq.l #1, d2\n__sd32_nm:\n    lsl.l #1, d0\n    cmp.l d1, d2\n    bcs __sd32_ns\n    sub.l d1, d2\n    addq.l #1, d0\n    bra __sd32_ns\n__sd32_ge:\n    lsl.l #1, d2\n    tst.l d0\n    bge __sd32_nm2\n    addq.l #1, d2\n__sd32_nm2:\n    lsl.l #1, d0\n    sub.l d1, d2\n    addq.l #1, d0\n__sd32_ns:\n    dbra d3, __sd32_lp\n    tst.l d5\n    bge __sd32_qp\n    neg.l d0\n__sd32_qp:\n    tst.l d4\n    bge __sd32_rp\n    neg.l d2\n__sd32_rp:\n    movem.l (sp)+, d3-d5\n    rts"
            );
        }
        if self.runtime_needs.mulhi_u32 || self.runtime_needs.mulhi_s32 {
            // __aun_mulhi_u32: unsigned (d0 * d1) >> 32 -> d0 = hi, d2 = lo; preserves d3-d7/a0-a6.
            let _ = writeln!(
                self.asm,
                "    .align 2\n__aun_mulhi_u32:\n    movem.l d3-d5, -(sp)\n    move.l d0, d3\n    move.l d0, d4\n    move.l d1, d2\n    mulu.w d1, d0\n    swap d3\n    move.l d3, d5\n    mulu.w d1, d3\n    swap d2\n    mulu.w d2, d4\n    mulu.w d5, d2\n    move.l d3, d5\n    clr.w d5\n    swap d5\n    add.l d5, d2\n    swap d3\n    clr.w d3\n    add.l d3, d0\n    bcc __mhu_c1\n    addq.l #1, d2\n__mhu_c1:\n    move.l d4, d5\n    clr.w d5\n    swap d5\n    add.l d5, d2\n    swap d4\n    clr.w d4\n    add.l d4, d0\n    bcc __mhu_c2\n    addq.l #1, d2\n__mhu_c2:\n    move.l d0, d3\n    move.l d2, d0\n    move.l d3, d2\n    movem.l (sp)+, d3-d5\n    rts"
            );
        }
        if self.runtime_needs.mulhi_s32 {
            // __aun_mulhi_s32: signed (d0 * d1) >> 32 -> d0 = hi; preserves d3-d7/a0-a6.
            let _ = writeln!(
                self.asm,
                "    .align 2\n__aun_mulhi_s32:\n    movem.l d3-d4, -(sp)\n    move.l d0, d3\n    move.l d1, d4\n    bsr __aun_mulhi_u32\n    tst.l d3\n    bge __mhs_p0\n    sub.l d4, d0\n__mhs_p0:\n    tst.l d4\n    bge __mhs_p1\n    sub.l d3, d0\n__mhs_p1:\n    movem.l (sp)+, d3-d4\n    rts"
            );
        }
    }
}

impl Codegen<'_> {
    pub(super) fn render_params(
        &mut self,
        fid: u32,
        param_locs: &[IndirectArgLoc],
        zext_param_bits: &std::collections::HashMap<SlotId, u8>,
        ret_reg: Option<&str>,
    ) -> String {
        let f = &self.program.functions[fid as usize];
        // Pre-render entry parameter reception in reverse order (`d2`, `d1`, `d0`) so moving
        // `d0`/`d1` into caller-saved `d2` never clobbers an unread 3rd parameter in `d2` (#1010).
        if f.is_fixed_abi && !f.param_regs.is_empty() {
            let saved = std::mem::take(&mut self.asm);
            self.emit_fixed_abi_entry_params(fid, ret_reg);
            std::mem::replace(&mut self.asm, saved)
        } else {
            let saved = std::mem::take(&mut self.asm);
            // A stack argument may itself be allocated to d2. Consume all
            // incoming registers before loading any frame-backed arguments.
            let params = param_locs.iter().enumerate().rev();
            for (i, loc) in params
                .clone()
                .filter(|(_, l)| matches!(l, IndirectArgLoc::Reg(_)))
                .chain(params.filter(|(_, l)| matches!(l, IndirectArgLoc::Stack { .. })))
            {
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
        }
    }
}
