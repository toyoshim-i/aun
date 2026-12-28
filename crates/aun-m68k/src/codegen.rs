//! Motorola 68000 (`m68k`) code generator lowering `aun-ir` to big-endian 68000 assembly
//! and linking via `aun-m68k::asm` + `aun-link`.

use crate::asm::assemble_m68k;
use crate::layout::{GlobalLoc, LayoutM68k, compute_layout, type_size};
use crate::{CompileOptions, M68kOutput};
use aun_ir::*;
use std::fmt::Write;

fn sanitize_sym(name: &str) -> String {
    name.replace("::", "__")
}

fn fn_label(program: &IrProgram, fid: u32) -> String {
    let f = &program.functions[fid as usize];
    if f.name == "main" {
        "main".to_string()
    } else if let Some(ref exp) = f.export_name {
        exp.clone()
    } else {
        format!("__fn_{}", sanitize_sym(&f.name))
    }
}

use aun_ir::codegen_util::is_signed_ty;

fn sz_suf(sz: u16) -> &'static str {
    match sz {
        1 => "b",
        2 => "w",
        _ => "l",
    }
}

#[derive(Debug, Clone, Copy)]
enum IndirectArgLoc {
    Reg(&'static str),
    Stack { off: u32, size: u16 },
}

fn assign_indirect_param_locs(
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

fn fn_needs_indirect_thunk(program: &IrProgram, layout: &LayoutM68k, fid: u32) -> bool {
    let f = &program.functions[fid as usize];
    f.param_count > 0
        && layout.addr_taken_fns.contains(&(fid as usize))
        && !layout.rte_isrs.contains(&(fid as usize))
        && f.interrupt_source.is_none()
}

type PhiCopyMap = std::collections::HashMap<(BlockId, BlockId), Vec<(u32, u32, u16)>>;

struct Codegen<'a> {
    program: &'a IrProgram,
    layout: &'a LayoutM68k,
    opts: &'a CompileOptions,
    asm: String,
    fn_jump_tables: String,
    lbl_counter: u32,
    lbl_scope: Option<u32>,
    fn_consts: std::collections::HashMap<ValueId, (u64, u16)>,
    fn_val_signed: std::collections::HashMap<ValueId, bool>,
    cur_slot_regs: std::collections::HashMap<SlotId, &'static str>,
    cur_saved_regs: Vec<&'static str>,
}

impl<'a> Codegen<'a> {
    fn new(
        program: &'a aun_ir::pipeline::PreparedIr,
        layout: &'a LayoutM68k,
        opts: &'a CompileOptions,
    ) -> Self {
        Self::new_raw(program.as_program(), layout, opts, None)
    }

    fn new_raw(
        program: &'a IrProgram,
        layout: &'a LayoutM68k,
        opts: &'a CompileOptions,
        lbl_scope: Option<u32>,
    ) -> Self {
        Self {
            program,
            layout,
            opts,
            asm: String::new(),
            fn_jump_tables: String::new(),
            lbl_counter: 0,
            lbl_scope,
            fn_consts: std::collections::HashMap::new(),
            fn_val_signed: std::collections::HashMap::new(),
            cur_slot_regs: std::collections::HashMap::new(),
            cur_saved_regs: Vec::new(),
        }
    }

    fn fresh_lbl(&mut self, prefix: &str) -> String {
        let id = self.lbl_counter;
        self.lbl_counter += 1;
        match self.lbl_scope {
            Some(fid) => format!("__{prefix}_f{fid}_{id}"),
            None => format!("__{prefix}_{id}"),
        }
    }

    fn val_addr(&self, fid: u32, v: ValueId) -> u32 {
        self.layout.val_addrs[&(fid, v)]
    }

    fn val_size(&self, fid: u32, v: ValueId) -> u16 {
        self.layout.val_sizes.get(&(fid, v)).copied().unwrap_or(1)
    }

    fn slot_addr(&self, fid: u32, slot: SlotId) -> u32 {
        self.layout.slot_addrs[fid as usize][slot as usize]
    }

    fn fmt_bss_ea(&self, off: u32) -> String {
        if self.layout.x68k_exec {
            if off == 0 {
                "__aun_bss_base".to_string()
            } else {
                format!("__aun_bss_base+${off:08X}")
            }
        } else {
            format!("${off:08X}.L")
        }
    }

    fn fmt_bss_imm(&self, off: u32) -> String {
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

    fn fmt_data_imm(&self, off: u32) -> String {
        if off == 0 {
            "#__aun_data_base".to_string()
        } else {
            format!("#__aun_data_base+${off:08X}")
        }
    }

    fn emit_copy_bytes(&mut self, dst: u32, src: u32, n: u16) {
        if dst == src || n == 0 {
            return;
        }
        if (n == 1 || n == 2 || n == 4) && (n == 1 || (dst & 1 == 0 && src & 1 == 0)) {
            let s = sz_suf(n);
            let s_ea = self.fmt_bss_ea(src);
            let d_ea = self.fmt_bss_ea(dst);
            let _ = writeln!(self.asm, "    move.{s} {s_ea}, {d_ea}");
            return;
        }
        for i in 0..n as u32 {
            let s_ea = self.fmt_bss_ea(src + i);
            let d_ea = self.fmt_bss_ea(dst + i);
            let _ = writeln!(self.asm, "    move.b {s_ea}, {d_ea}");
        }
    }

    fn emit_load_reg(&mut self, reg: &str, addr: u32, sz: u16, signed: bool) {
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
                    let _ = writeln!(self.asm, "    clr.l {reg}\n    move.b {ea}, {reg}");
                }
            }
            2 => {
                if signed {
                    let _ = writeln!(self.asm, "    move.w {ea}, {reg}\n    ext.l {reg}");
                } else {
                    let _ = writeln!(self.asm, "    clr.l {reg}\n    move.w {ea}, {reg}");
                }
            }
            _ => {
                let _ = writeln!(self.asm, "    move.l {ea}, {reg}");
            }
        }
    }

    fn emit_store_reg(&mut self, reg: &str, addr: u32, sz: u16) {
        let s = sz_suf(sz);
        let ea = self.fmt_bss_ea(addr);
        let _ = writeln!(self.asm, "    move.{s} {reg}, {ea}");
    }

    fn emit_load_ptr(&mut self, reg: &str, fid: u32, v: ValueId) {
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
            let _ = writeln!(self.asm, "    move.l #${ram_len:08X}, d0");
            let _ = writeln!(self.asm, "{lbl}:");
            let _ = writeln!(self.asm, "    clr.b (a0)+");
            let _ = writeln!(self.asm, "    subq.l #1, d0");
            let _ = writeln!(self.asm, "    bne.w {lbl}");
        }

        // Copy non-zero static initializers from ROM.
        for (idx, init) in self.layout.ram_inits.iter().enumerate() {
            let lbl = format!("__aun_init_{idx}");
            let copy_lbl = self.fresh_lbl("initcp");
            let len = init.bytes.len() as u32;
            let _ = writeln!(self.asm, "    lea {lbl}, a0");
            let _ = writeln!(self.asm, "    lea ${:08X}.L, a1", init.addr);
            let _ = writeln!(self.asm, "    move.l #${len:08X}, d0");
            let _ = writeln!(self.asm, "{copy_lbl}:");
            let _ = writeln!(self.asm, "    move.b (a0)+, (a1)+");
            let _ = writeln!(self.asm, "    subq.l #1, d0");
            let _ = writeln!(self.asm, "    bne.w {copy_lbl}");
        }

        if self.program.functions.iter().any(|f| f.name == "main") {
            let _ = writeln!(self.asm, "    jsr main");
        }
        let _ = writeln!(self.asm, "__aun_halt:");
        let _ = writeln!(self.asm, "    bra.w __aun_halt");

        // Emit all functions in parallel, preserving canonical function order.
        let fids: Vec<u32> = (0..self.program.functions.len())
            .filter(|&fid| !self.program.functions[fid].blocks.is_empty())
            .map(|fid| fid as u32)
            .collect();
        let _t_cg =
            aun_ir::timings::phase_detail("m68k::codegen", || format!("{} fns", fids.len()));
        let program = self.program;
        let layout = self.layout;
        let opts = self.opts;
        let parts: Vec<Result<String, String>> =
            aun_ir::parallel::par_map_indexed(&fids, |_, &fid| {
                let mut local = Codegen::new_raw(program, layout, opts, Some(fid));
                local.emit_function(fid)?;
                Ok(local.asm)
            });
        for part in parts {
            self.asm.push_str(&part?);
        }

        // Default exception + Level 1..7 autovector IRQ wrappers.
        let _ = writeln!(self.asm, "__aun_exc_default:\n    rte");
        for lvl in 1..=7 {
            let label = format!("__aun_irq{lvl}");
            let _ = writeln!(self.asm, "{label}:");
            if let Some(fid) = self.layout.irq_levels[lvl - 1] {
                let target = fn_label(self.program, fid as u32);
                let _ = writeln!(self.asm, "    movem.l d0-d7/a0-a6, -(sp)");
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
            let _ = writeln!(self.asm, "    move.l #${bss_longs:08X}, d0");
            let _ = writeln!(self.asm, "{clr_lbl}:");
            let _ = writeln!(self.asm, "    clr.l (a5)+");
            let _ = writeln!(self.asm, "    subq.l #1, d0");
            let _ = writeln!(self.asm, "    bne.w {clr_lbl}");
        }

        if let Some(main_f) = self.program.functions.iter().find(|f| f.name == "main") {
            let _ = writeln!(self.asm, "    jsr main");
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
        let opts = self.opts;
        let parts: Vec<Result<String, String>> =
            aun_ir::parallel::par_map_indexed(&fids, |_, &fid| {
                let mut local = Codegen::new_raw(program, layout, opts, Some(fid));
                local.emit_function(fid)?;
                Ok(local.asm)
            });
        for part in parts {
            self.asm.push_str(&part?);
        }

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
        let _ = writeln!(self.asm, "    .align 2");
        if fn_needs_indirect_thunk(self.program, self.layout, fid) {
            let param_tys: Vec<IrType> =
                (0..f.param_count).map(|i| f.locals[i].ty.clone()).collect();
            let (locs, _) = assign_indirect_param_locs(self.program, &param_tys);
            let _ = writeln!(self.asm, "__ind_{lbl}:");
            // Save register-passed arguments into their Uchiguri slots before touching a0/a1/d0.
            for (i, loc) in locs.iter().enumerate() {
                if let IndirectArgLoc::Reg(reg) = *loc {
                    let sz = type_size(self.program, &param_tys[i]);
                    let slot_a = self.slot_addr(fid, i as SlotId);
                    self.emit_store_reg(reg, slot_a, sz);
                }
            }
            // Copy stack-passed arguments from 4+off(sp) (above the 4-byte JSR return PC).
            for (i, loc) in locs.iter().enumerate() {
                if let IndirectArgLoc::Stack { off, size } = *loc
                    && size > 0
                {
                    let slot_a = self.slot_addr(fid, i as SlotId);
                    let sp_off = 4 + off;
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
        }
        let _ = writeln!(self.asm, "{lbl}:");

        // Allocate cross-block scalar local slots into callee-saved M68k data registers.
        let is_rte_isr = self.layout.rte_isrs.contains(&(fid as usize));
        let mut has_mul32 = false;
        let mut has_div32 = false;
        let mut has_dispatch = false;
        let mut blocked_regs: std::collections::HashSet<&'static str> =
            std::collections::HashSet::new();
        let block_reg_name =
            |set: &mut std::collections::HashSet<&'static str>, name: &str| match name
                .trim()
                .to_ascii_lowercase()
                .as_str()
            {
                "d3" => {
                    set.insert("d3");
                }
                "d4" => {
                    set.insert("d4");
                }
                "d5" => {
                    set.insert("d5");
                }
                "d6" => {
                    set.insert("d6");
                }
                "d7" => {
                    set.insert("d7");
                }
                _ => {}
            };
        for bb in &f.blocks {
            for inst in &bb.insts {
                match inst {
                    IrInst::BinOp { op, ty, .. } => {
                        let sz = type_size(self.program, ty);
                        let has_frac =
                            matches!(ty, IrType::Fixed { frac_bits, .. } if *frac_bits > 0);
                        match op {
                            IrBinOp::Mul | IrBinOp::MulFixedTrunc if sz == 4 && has_frac => {
                                has_div32 = true;
                            }
                            IrBinOp::Mul | IrBinOp::MulFixedTrunc if sz == 4 => {
                                has_mul32 = true;
                            }
                            IrBinOp::Div if sz == 4 || has_frac => {
                                has_div32 = true;
                            }
                            IrBinOp::Rem if sz == 4 => {
                                has_div32 = true;
                            }
                            _ => {}
                        }
                    }
                    IrInst::StateDispatch { .. } => has_dispatch = true,
                    IrInst::InlineAsm(asm) => {
                        for (r, _, _) in &asm.inputs {
                            block_reg_name(&mut blocked_regs, r);
                        }
                        for (r, _, _) in &asm.outputs {
                            block_reg_name(&mut blocked_regs, r);
                        }
                        if let Some((r, _, _)) = &asm.dst {
                            block_reg_name(&mut blocked_regs, r);
                        }
                        if let Some(cs) = &asm.clobbers {
                            for r in cs {
                                block_reg_name(&mut blocked_regs, r);
                            }
                        } else {
                            for r in ["d3", "d4", "d5", "d6", "d7"] {
                                blocked_regs.insert(r);
                            }
                        }
                        let lower_tmpl = asm.template.to_ascii_lowercase();
                        for r in ["d3", "d4", "d5", "d6", "d7"] {
                            if lower_tmpl.contains(r) {
                                blocked_regs.insert(r);
                            }
                        }
                    }
                    IrInst::ExternCall { extern_fn, .. } => {
                        let ef = &self.program.externs[*extern_fn as usize];
                        if let Some(cs) = &ef.clobbers {
                            for r in cs {
                                block_reg_name(&mut blocked_regs, r);
                            }
                        } else {
                            for r in ["d3", "d4", "d5", "d6", "d7"] {
                                blocked_regs.insert(r);
                            }
                        }
                    }
                    IrInst::CallIndirect { sig, .. } => {
                        if let Some(sid) = sig
                            && let Some(cs) = &self.program.fn_ptr_sigs[*sid as usize].clobbers
                        {
                            for r in cs {
                                block_reg_name(&mut blocked_regs, r);
                            }
                        } else {
                            for r in ["d3", "d4", "d5", "d6", "d7"] {
                                blocked_regs.insert(r);
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        let mut pool: Vec<&'static str> = vec!["d6"];
        if !has_div32 {
            pool.push("d5");
        }
        if !has_mul32 && !has_div32 {
            pool.push("d4");
            pool.push("d3");
        }
        if !has_dispatch {
            pool.push("d7");
        }
        pool.retain(|r| !blocked_regs.contains(r));
        let alloc = aun_ir::regalloc::allocate_cross_block_regs(
            self.program,
            f,
            &std::collections::HashMap::new(),
            4,
            pool.len() as u8,
        );
        self.cur_slot_regs.clear();
        self.cur_saved_regs.clear();
        let mut used_idx: Vec<u8> = alloc.slot_regs.values().copied().collect();
        used_idx.sort_unstable();
        used_idx.dedup();
        if is_rte_isr {
            let _ = writeln!(self.asm, "    movem.l d0-d7/a0-a6, -(sp)");
        } else {
            for idx in used_idx {
                let r = pool[idx as usize];
                self.cur_saved_regs.push(r);
                let _ = writeln!(self.asm, "    move.l {r}, -(sp)");
            }
        }
        for (&sid, &idx) in &alloc.slot_regs {
            self.cur_slot_regs.insert(sid, pool[idx as usize]);
        }
        for i in 0..f.param_count {
            let sid = i as SlotId;
            if let Some(&r) = self.cur_slot_regs.get(&sid) {
                let sz = type_size(self.program, &f.locals[i].ty);
                let addr = self.slot_addr(fid, sid);
                self.emit_load_reg(r, addr, sz, false);
            }
        }

        let phi_copies: PhiCopyMap =
            aun_ir::codegen_util::collect_phi_copies_mapped(self.program, f, |v| {
                self.val_addr(fid, v)
            });

        self.fn_consts = aun_ir::regalloc::collect_fn_consts(
            self.program,
            f,
            4,
            &std::collections::HashSet::new(),
        );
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
        let mut total_uses: std::collections::HashMap<ValueId, usize> =
            std::collections::HashMap::new();
        for bb in &f.blocks {
            for inst in &bb.insts {
                inst.for_each_use(|v| *total_uses.entry(v).or_default() += 1);
            }
            bb.term
                .for_each_use(|v| *total_uses.entry(v).or_default() += 1);
        }

        self.fn_jump_tables.clear();
        let emit_order = aun_ir::cfg::compute_bb_emit_order(f);
        for (pos, &bi) in emit_order.iter().enumerate() {
            let bb = &f.blocks[bi];
            let next_bb = emit_order.get(pos + 1).map(|&nbi| f.blocks[nbi].id);
            let fused_cmp = aun_ir::regalloc::detect_fused_cmp_branch(bb, &total_uses);
            let emit_end = if fused_cmp.is_some() {
                bb.insts.len() - 1
            } else {
                bb.insts.len()
            };
            let _ = writeln!(self.asm, "{lbl}_bb{}:", bb.id);
            for inst in &bb.insts[..emit_end] {
                self.emit_inst(fid, inst)?;
            }
            self.emit_term(fid, &lbl, bb.id, next_bb, &bb.term, &phi_copies, fused_cmp);
        }
        if !self.fn_jump_tables.is_empty() {
            self.asm.push_str(&self.fn_jump_tables);
            self.fn_jump_tables.clear();
        }
        Ok(())
    }

    fn emit_phi_moves(&mut self, from: BlockId, to: BlockId, phi_copies: &PhiCopyMap) {
        if let Some(moves) = phi_copies.get(&(from, to)) {
            for &(d, s, sz) in moves {
                self.emit_copy_bytes(d, s, sz);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_term(
        &mut self,
        fid: u32,
        fn_lbl: &str,
        bb_id: BlockId,
        next_bb: Option<BlockId>,
        term: &Terminator,
        phi_copies: &PhiCopyMap,
        fused_cmp: Option<(IrBinOp, &IrType, ValueId, ValueId)>,
    ) {
        match term {
            Terminator::Goto(target) => {
                self.emit_phi_moves(bb_id, *target, phi_copies);
                if next_bb != Some(*target) {
                    let _ = writeln!(self.asm, "    bra.w {fn_lbl}_bb{target}");
                }
            }
            Terminator::Branch {
                cond,
                then_bb,
                else_bb,
            } => {
                let has_then_phi = phi_copies
                    .get(&(bb_id, *then_bb))
                    .is_some_and(|v| !v.is_empty());
                let has_else_phi = phi_copies
                    .get(&(bb_id, *else_bb))
                    .is_some_and(|v| !v.is_empty());
                let (br_true, br_false) = if let Some((op, ty, lhs, rhs)) = fused_cmp {
                    let signed = is_signed_ty(ty);
                    let l_sz = self.val_size(fid, lhs);
                    let csf = sz_suf(l_sz);
                    let l_ea = self.fmt_bss_ea(self.val_addr(fid, lhs));
                    let _ = writeln!(self.asm, "    move.{csf} {l_ea}, d0");
                    if let Some(&(rc, _)) = self.fn_consts.get(&rhs) {
                        let _ = writeln!(self.asm, "    cmpi.{csf} #${:08X}, d0", rc as u32);
                    } else {
                        let r_ea = self.fmt_bss_ea(self.val_addr(fid, rhs));
                        let _ = writeln!(self.asm, "    cmp.{csf} {r_ea}, d0");
                    }
                    match (op, signed) {
                        (IrBinOp::Eq, _) => ("beq.w", "bne.w"),
                        (IrBinOp::Ne, _) => ("bne.w", "beq.w"),
                        (IrBinOp::Lt, false) => ("bcs.w", "bcc.w"),
                        (IrBinOp::Le, false) => ("bls.w", "bhi.w"),
                        (IrBinOp::Gt, false) => ("bhi.w", "bls.w"),
                        (IrBinOp::Ge, false) => ("bcc.w", "bcs.w"),
                        (IrBinOp::Lt, true) => ("blt.w", "bge.w"),
                        (IrBinOp::Le, true) => ("ble.w", "bgt.w"),
                        (IrBinOp::Gt, true) => ("bgt.w", "ble.w"),
                        (IrBinOp::Ge, true) => ("bge.w", "blt.w"),
                        _ => unreachable!(),
                    }
                } else {
                    let c_ea = self.fmt_bss_ea(self.val_addr(fid, *cond));
                    let _ = writeln!(self.asm, "    tst.b {c_ea}");
                    ("bne.w", "beq.w")
                };
                if !has_then_phi && !has_else_phi {
                    if next_bb == Some(*then_bb) {
                        let _ = writeln!(self.asm, "    {br_false} {fn_lbl}_bb{else_bb}");
                    } else if next_bb == Some(*else_bb) {
                        let _ = writeln!(self.asm, "    {br_true} {fn_lbl}_bb{then_bb}");
                    } else {
                        let _ = writeln!(self.asm, "    {br_false} {fn_lbl}_bb{else_bb}");
                        let _ = writeln!(self.asm, "    bra.w {fn_lbl}_bb{then_bb}");
                    }
                } else {
                    let else_lbl = self.fresh_lbl("br");
                    let _ = writeln!(self.asm, "    {br_false} {else_lbl}");
                    self.emit_phi_moves(bb_id, *then_bb, phi_copies);
                    let _ = writeln!(self.asm, "    bra.w {fn_lbl}_bb{then_bb}");
                    let _ = writeln!(self.asm, "{else_lbl}:");
                    self.emit_phi_moves(bb_id, *else_bb, phi_copies);
                    if next_bb != Some(*else_bb) {
                        let _ = writeln!(self.asm, "    bra.w {fn_lbl}_bb{else_bb}");
                    }
                }
            }
            Terminator::Return(val_opt) => {
                if let Some(v) = val_opt {
                    let ret_ty = &self.program.functions[fid as usize].ret_ty;
                    let ret_sz = type_size(self.program, ret_ty);
                    let src = self.val_addr(fid, *v);
                    if ret_sz == 1 || ret_sz == 2 || ret_sz == 4 {
                        self.emit_load_reg("d0", src, ret_sz, false);
                    } else if ret_sz > 0 {
                        self.emit_copy_bytes(self.layout.ret_buf_addr, src, ret_sz);
                    }
                }
                if self.layout.rte_isrs.contains(&(fid as usize)) {
                    let _ = writeln!(self.asm, "    movem.l (sp)+, d0-d7/a0-a6");
                    let _ = writeln!(self.asm, "    rte");
                } else {
                    for &r in self.cur_saved_regs.iter().rev() {
                        let _ = writeln!(self.asm, "    move.l (sp)+, {r}");
                    }
                    let _ = writeln!(self.asm, "    rts");
                }
            }
            Terminator::Unreachable => {
                if self.layout.rte_isrs.contains(&(fid as usize)) {
                    let _ = writeln!(self.asm, "    movem.l (sp)+, d0-d7/a0-a6");
                    let _ = writeln!(self.asm, "    rte");
                } else {
                    for &r in self.cur_saved_regs.iter().rev() {
                        let _ = writeln!(self.asm, "    move.l (sp)+, {r}");
                    }
                    let _ = writeln!(self.asm, "    rts");
                }
            }
            Terminator::Switch(sw) => {
                self.emit_switch(fid, fn_lbl, bb_id, next_bb, sw, phi_copies);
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
        // Resolve each distinct target block to either its direct block label or a
        // per-edge Phi trampoline emitted in `fn_jump_tables` when Phi copies exist.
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
                this.emit_phi_moves(bb_id, tgt, phi_copies);
                let _ = writeln!(this.asm, "    bra.w {fn_lbl}_bb{tgt}");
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
        let discr_ea = self.fmt_bss_ea(self.val_addr(fid, sw.discr));
        let default_lbl = resolve_target(self, sw.default_bb);

        let all_u8 = !sw.cases.is_empty()
            && discr_sz == 1
            && sw.cases.iter().all(|&(v, _)| (0..=255).contains(&v));
        if all_u8 {
            let min_v = sw.cases.iter().map(|&(v, _)| v as u8).min().unwrap();
            let max_v = sw.cases.iter().map(|&(v, _)| v as u8).max().unwrap();
            let span = (max_v as usize - min_v as usize) + 1;
            if sw.cases.len() >= 4 && sw.cases.len() * 2 >= span {
                // O(1) 32-bit absolute jump table (automatically relocated in Human68k `.X`
                // and free of ±32 KiB displacement limits).
                let mut tbl_targets = vec![sw.default_bb; span];
                for &(v, tgt) in &sw.cases {
                    tbl_targets[(v as u8 - min_v) as usize] = tgt;
                }
                let tbl_lbl = self.fresh_lbl("swtbl");
                let _ = writeln!(self.asm, "    moveq #0, d0");
                let _ = writeln!(self.asm, "    move.b {discr_ea}, d0");
                if min_v > 0 {
                    let _ = writeln!(self.asm, "    subi.w #${:04X}, d0", u16::from(min_v));
                    let _ = writeln!(self.asm, "    bcs.w {default_lbl}");
                }
                if max_v < 255 {
                    let max_off = u16::from(max_v - min_v);
                    let _ = writeln!(self.asm, "    cmpi.w #${max_off:04X}, d0");
                    let _ = writeln!(self.asm, "    bhi.w {default_lbl}");
                }
                let _ = writeln!(self.asm, "    add.w d0, d0");
                let _ = writeln!(self.asm, "    add.w d0, d0");
                let _ = writeln!(self.asm, "    lea {tbl_lbl}, a0");
                let _ = writeln!(self.asm, "    movea.l (a0, d0.w), a0");
                let _ = writeln!(self.asm, "    jmp (a0)");

                let _ = writeln!(self.fn_jump_tables, "    .align 2");
                let _ = writeln!(self.fn_jump_tables, "{tbl_lbl}:");
                for tgt in tbl_targets {
                    let t_lbl = resolve_target(self, tgt);
                    let _ = writeln!(self.fn_jump_tables, "    .long {t_lbl}");
                }
                return;
            }
        }

        // Portable fallback for sparse or non-u8 Switch terminators.
        let csf = sz_suf(discr_sz);
        let _ = writeln!(self.asm, "    move.{csf} {discr_ea}, d0");
        for &(val, tgt) in &sw.cases {
            let t_lbl = resolve_target(self, tgt);
            let _ = writeln!(self.asm, "    cmpi.{csf} #${:08X}, d0", val as u32);
            let _ = writeln!(self.asm, "    beq.w {t_lbl}");
        }
        let default_has_phi = phi_copies
            .get(&(bb_id, sw.default_bb))
            .is_some_and(|v| !v.is_empty());
        if default_has_phi || next_bb != Some(sw.default_bb) {
            let _ = writeln!(self.asm, "    bra.w {default_lbl}");
        }
    }

    fn emit_inst(&mut self, fid: u32, inst: &IrInst) -> Result<(), String> {
        match inst {
            IrInst::Phi { .. } => {}
            IrInst::ConstInt { dst, ty, val } => {
                let sz = type_size(self.program, ty);
                let d_ea = self.fmt_bss_ea(self.val_addr(fid, *dst));
                let s = sz_suf(sz);
                let masked = (*val as u32)
                    & match sz {
                        1 => 0xFF,
                        2 => 0xFFFF,
                        _ => 0xFFFF_FFFF,
                    };
                let _ = writeln!(self.asm, "    move.{s} #${masked:08X}, {d_ea}");
            }
            IrInst::ConstBool { dst, val } => {
                let d_ea = self.fmt_bss_ea(self.val_addr(fid, *dst));
                let v = u8::from(*val);
                let _ = writeln!(self.asm, "    move.b #${v:02X}, {d_ea}");
            }
            IrInst::FixedInt {
                dst,
                val,
                base,
                frac_bits,
            } => {
                let sz = base.byte_size();
                let d = self.val_addr(fid, *dst);
                let v = self.val_addr(fid, *val);
                let v_sz = self.val_size(fid, *val);
                self.emit_load_reg("d0", v, v_sz, base.is_signed());
                if *frac_bits > 0 {
                    let mn = if base.is_signed() { "asr" } else { "lsr" };
                    self.emit_shift_reg_l("d0", mn, *frac_bits);
                }
                self.emit_store_reg("d0", d, sz);
            }
            IrInst::LoadLocal { dst, slot, ty } => {
                let sz = type_size(self.program, ty);
                let d = self.val_addr(fid, *dst);
                if let Some(&r) = self.cur_slot_regs.get(slot) {
                    self.emit_store_reg(r, d, sz);
                } else {
                    let s = self.slot_addr(fid, *slot);
                    self.emit_copy_bytes(d, s, sz);
                }
            }
            IrInst::StoreLocal { slot, val, ty } => {
                let sz = type_size(self.program, ty);
                let s = self.val_addr(fid, *val);
                if let Some(&r) = self.cur_slot_regs.get(slot) {
                    self.emit_load_reg(r, s, sz, false);
                } else {
                    let d = self.slot_addr(fid, *slot);
                    self.emit_copy_bytes(d, s, sz);
                }
            }
            IrInst::AddrLocal { dst, slot } => {
                let a_imm = self.fmt_bss_imm(self.slot_addr(fid, *slot));
                let d_ea = self.fmt_bss_ea(self.val_addr(fid, *dst));
                let _ = writeln!(self.asm, "    move.l {a_imm}, {d_ea}");
            }
            IrInst::AddrGlobal { dst, global } => {
                let d_ea = self.fmt_bss_ea(self.val_addr(fid, *dst));
                match self.layout.global_locs[&(*global as usize)] {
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
            IrInst::AddrFn { dst, target } => {
                let d_ea = self.fmt_bss_ea(self.val_addr(fid, *dst));
                match target {
                    IrFnTarget::Fn(target_fid) => {
                        let lbl = fn_label(self.program, *target_fid);
                        if fn_needs_indirect_thunk(self.program, self.layout, *target_fid) {
                            let _ = writeln!(
                                self.asm,
                                "    lea __ind_{lbl}, a0\n    move.l a0, {d_ea}"
                            );
                        } else {
                            let _ = writeln!(self.asm, "    lea {lbl}, a0\n    move.l a0, {d_ea}");
                        }
                    }
                    IrFnTarget::Extern(eid) => {
                        let ef = &self.program.externs[*eid as usize];
                        if let Some(fixed) = ef.fixed_addr {
                            let _ = writeln!(self.asm, "    move.l #${fixed:08X}, {d_ea}");
                        } else {
                            let _ = writeln!(
                                self.asm,
                                "    lea {}, a0\n    move.l a0, {d_ea}",
                                ef.name
                            );
                        }
                    }
                }
            }
            IrInst::FieldAddr {
                dst,
                base,
                byte_offset,
            } => {
                let d_ea = self.fmt_bss_ea(self.val_addr(fid, *dst));
                self.emit_load_ptr("d0", fid, *base);
                if *byte_offset != 0 {
                    let _ = writeln!(self.asm, "    addi.l #${:08X}, d0", *byte_offset as u32);
                }
                let _ = writeln!(self.asm, "    move.l d0, {d_ea}");
            }
            IrInst::IndexAddr {
                dst,
                base,
                index,
                elem_size,
                len,
                ..
            } => {
                let idx_a = self.val_addr(fid, *index);
                let idx_sz = self.val_size(fid, *index);
                let idx_signed = self.fn_val_signed.get(index).copied().unwrap_or(false);
                let d_ea = self.fmt_bss_ea(self.val_addr(fid, *dst));
                self.emit_load_ptr("a0", fid, *base);
                self.emit_load_reg("d0", idx_a, idx_sz, idx_signed);
                if self.opts.check_bounds && *len > 0 {
                    // Unsigned compare against `len` catches both negative signed indices
                    // (sign-extended to >= 0x8000_0000) and indices >= len in one branch.
                    let ok = self.fresh_lbl("idx_ok");
                    let _ = writeln!(
                        self.asm,
                        "    cmpi.l #${:08X}, d0\n    bcs.w {ok}\n    jmp __aun_halt\n{ok}:",
                        *len
                    );
                }
                if *elem_size > 1 {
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
            IrInst::MakeSlice { dst, ptr, len, .. } => {
                let d = self.val_addr(fid, *dst);
                let p_ea = self.fmt_bss_ea(self.val_addr(fid, *ptr));
                let l_ea = self.fmt_bss_ea(self.val_addr(fid, *len));
                let d_ea = self.fmt_bss_ea(d);
                let d4_ea = self.fmt_bss_ea(d + 4);
                let _ = writeln!(self.asm, "    move.l {p_ea}, {d_ea}");
                let _ = writeln!(self.asm, "    move.w {l_ea}, {d4_ea}");
            }
            IrInst::SlicePtr { dst, slice, .. } => {
                let d_ea = self.fmt_bss_ea(self.val_addr(fid, *dst));
                let s_ea = self.fmt_bss_ea(self.val_addr(fid, *slice));
                let _ = writeln!(self.asm, "    move.l {s_ea}, {d_ea}");
            }
            IrInst::SliceLen { dst, slice, .. } => {
                let d_ea = self.fmt_bss_ea(self.val_addr(fid, *dst));
                let s4_ea = self.fmt_bss_ea(self.val_addr(fid, *slice) + 4);
                let _ = writeln!(self.asm, "    move.w {s4_ea}, {d_ea}");
            }
            IrInst::LoadPtr {
                dst,
                addr,
                ty,
                volatile,
                ..
            } => {
                let sz = type_size(self.program, ty);
                let d_ea = self.fmt_bss_ea(self.val_addr(fid, *dst));
                self.emit_load_ptr("a0", fid, *addr);
                if sz == 1 || (*volatile && (sz == 2 || sz == 4)) {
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
            IrInst::StorePtr {
                addr,
                val,
                ty,
                volatile,
                ..
            } => {
                let sz = type_size(self.program, ty);
                let v_ea = self.fmt_bss_ea(self.val_addr(fid, *val));
                self.emit_load_ptr("a0", fid, *addr);
                if sz == 1 || (*volatile && (sz == 2 || sz == 4)) {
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
            IrInst::MemCopy {
                dst_addr,
                src_addr,
                len,
            } => {
                if *len > 0 {
                    let lbl = self.fresh_lbl("mcpy");
                    self.emit_load_ptr("a0", fid, *src_addr);
                    self.emit_load_ptr("a1", fid, *dst_addr);
                    let _ = writeln!(
                        self.asm,
                        "    move.l #${:08X}, d0\n{lbl}:\n    move.b (a0)+, (a1)+\n    subq.l #1, d0\n    bne.w {lbl}",
                        *len as u32
                    );
                }
            }
            IrInst::MemSet { dst_addr, val, len } => {
                if *len > 0 {
                    let v_ea = self.fmt_bss_ea(self.val_addr(fid, *val));
                    let lbl = self.fresh_lbl("mset");
                    self.emit_load_ptr("a0", fid, *dst_addr);
                    let _ = writeln!(
                        self.asm,
                        "    move.b {v_ea}, d1\n    move.l #${:08X}, d0\n{lbl}:\n    move.b d1, (a0)+\n    subq.l #1, d0\n    bne.w {lbl}",
                        *len as u32
                    );
                }
            }
            IrInst::MemFill {
                dst_addr,
                elem_size,
                count,
            } => {
                if *count > 1 && *elem_size > 0 {
                    let total = (*elem_size as u32) * (*count as u32 - 1);
                    let lbl = self.fresh_lbl("mfill");
                    self.emit_load_ptr("a0", fid, *dst_addr);
                    let _ = writeln!(
                        self.asm,
                        "    movea.l a0, a1\n    adda.l #${:08X}, a1\n    move.l #${total:08X}, d0\n{lbl}:\n    move.b (a0)+, (a1)+\n    subq.l #1, d0\n    bne.w {lbl}",
                        *elem_size as u32
                    );
                }
            }
            IrInst::BinOp {
                dst,
                op,
                lhs,
                rhs,
                ty,
                ..
            } => {
                self.emit_binop(fid, *dst, *op, *lhs, *rhs, ty)?;
            }
            IrInst::UnOp {
                dst, op, val, ty, ..
            } => {
                let sz = type_size(self.program, ty);
                let s_ea = self.fmt_bss_ea(self.val_addr(fid, *val));
                let d_ea = self.fmt_bss_ea(self.val_addr(fid, *dst));
                let sf = sz_suf(sz);
                match op {
                    IrUnOp::Not => {
                        if matches!(ty, IrType::Bool) {
                            let _ = writeln!(
                                self.asm,
                                "    move.b {s_ea}, d0\n    eori.b #$01, d0\n    move.b d0, {d_ea}"
                            );
                        } else {
                            let _ = writeln!(
                                self.asm,
                                "    move.{sf} {s_ea}, d0\n    not.{sf} d0\n    move.{sf} d0, {d_ea}"
                            );
                        }
                    }
                    IrUnOp::Neg => {
                        let _ = writeln!(
                            self.asm,
                            "    move.{sf} {s_ea}, d0\n    neg.{sf} d0\n    move.{sf} d0, {d_ea}"
                        );
                    }
                }
            }
            IrInst::Cast {
                dst,
                val,
                from_ty,
                to_ty,
                ..
            } => {
                let from_sz = type_size(self.program, from_ty);
                let to_sz = type_size(self.program, to_ty);
                let s = self.val_addr(fid, *val);
                let d = self.val_addr(fid, *dst);
                match (from_ty, to_ty) {
                    (IrType::Int(_), IrType::Fixed { frac_bits, .. }) => {
                        self.emit_load_reg("d0", s, from_sz, is_signed_ty(from_ty));
                        if *frac_bits > 0 {
                            self.emit_shift_reg_l("d0", "lsl", *frac_bits);
                        }
                        self.emit_store_reg("d0", d, to_sz);
                    }
                    (IrType::Fixed { base, frac_bits }, IrType::Int(_)) => {
                        self.emit_load_reg("d0", s, from_sz, base.is_signed());
                        if *frac_bits > 0 {
                            let mn = if base.is_signed() { "asr" } else { "lsr" };
                            self.emit_shift_reg_l("d0", mn, *frac_bits);
                        }
                        self.emit_store_reg("d0", d, to_sz);
                    }
                    (
                        IrType::Fixed {
                            base: b1,
                            frac_bits: f1,
                        },
                        IrType::Fixed { frac_bits: f2, .. },
                    ) => {
                        self.emit_load_reg("d0", s, from_sz, b1.is_signed());
                        if f2 > f1 {
                            self.emit_shift_reg_l("d0", "lsl", f2 - f1);
                        } else if f1 > f2 {
                            let mn = if b1.is_signed() { "asr" } else { "lsr" };
                            self.emit_shift_reg_l("d0", mn, f1 - f2);
                        }
                        self.emit_store_reg("d0", d, to_sz);
                    }
                    (IrType::Bool, IrType::Bool) => {
                        self.emit_copy_bytes(d, s, 1);
                    }
                    (_, IrType::Bool) => {
                        let s_ea = self.fmt_bss_ea(s);
                        let d_ea = self.fmt_bss_ea(d);
                        let sf = sz_suf(from_sz);
                        let z_lbl = self.fresh_lbl("bcast_z");
                        let done_lbl = self.fresh_lbl("bcast_d");
                        let _ = writeln!(
                            self.asm,
                            "    tst.{sf} {s_ea}\n    beq.w {z_lbl}\n    move.b #$01, {d_ea}\n    bra.w {done_lbl}\n{z_lbl}:\n    clr.b {d_ea}\n{done_lbl}:"
                        );
                    }
                    _ => {
                        self.emit_load_reg("d0", s, from_sz, is_signed_ty(from_ty));
                        self.emit_store_reg("d0", d, to_sz);
                    }
                }
            }
            IrInst::Call {
                dst, func, args, ..
            } => {
                let callee = &self.program.functions[*func as usize];
                for (i, &arg) in args.iter().enumerate() {
                    let p_sz = type_size(self.program, &callee.locals[i].ty);
                    let a_addr = self.val_addr(fid, arg);
                    let p_addr = self.slot_addr(*func, i as SlotId);
                    self.emit_copy_bytes(p_addr, a_addr, p_sz);
                }
                let target = fn_label(self.program, *func);
                let _ = writeln!(self.asm, "    jsr {target}");
                if let Some(d_vid) = dst {
                    let ret_sz = type_size(self.program, &callee.ret_ty);
                    let d_addr = self.val_addr(fid, *d_vid);
                    if ret_sz == 1 || ret_sz == 2 || ret_sz == 4 {
                        self.emit_store_reg("d0", d_addr, ret_sz);
                    } else if ret_sz > 0 {
                        self.emit_copy_bytes(d_addr, self.layout.ret_buf_addr, ret_sz);
                    }
                }
            }
            IrInst::CallIndirect {
                dst,
                addr,
                sig,
                args,
            } => {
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
                    for (i, loc) in locs.iter().enumerate() {
                        if let IndirectArgLoc::Reg(reg) = *loc {
                            let (arg_v, _) = args[i];
                            let pty = &param_tys[i];
                            let sz = type_size(self.program, pty);
                            let a_addr = self.val_addr(fid, arg_v);
                            self.emit_load_reg(reg, a_addr, sz, is_signed_ty(pty));
                        }
                    }
                    self.emit_load_ptr("a0", fid, *addr);
                    let _ = writeln!(self.asm, "    jsr (a0)");
                    if total_stack > 0 {
                        let _ = writeln!(self.asm, "    adda.l #${total_stack:08X}, sp");
                    }
                    if let Some(d_vid) = dst
                        && let Some((rty, _)) = &sd.ret
                    {
                        let d_addr = self.val_addr(fid, *d_vid);
                        let ret_sz = type_size(self.program, rty);
                        if matches!(ret_sz, 1 | 2 | 4) {
                            self.emit_store_reg("d0", d_addr, ret_sz);
                        } else if ret_sz > 0 {
                            self.emit_copy_bytes(d_addr, self.layout.ret_buf_addr, ret_sz);
                        }
                    }
                } else {
                    let mut used_aregs: Vec<String> = Vec::new();
                    if let Some(ref sd) = sig_def {
                        for (_, reg) in &sd.params {
                            if !reg.is_empty() {
                                used_aregs.push(reg.to_ascii_lowercase());
                            }
                        }
                    }
                    let call_reg = ["a6", "a5", "a4", "a3", "a2", "a1", "a0"]
                        .into_iter()
                        .find(|&r| !used_aregs.iter().any(|u| u == r))
                        .ok_or_else(|| {
                            "aun-m68k: no free address register for indirect call".to_string()
                        })?;
                    self.emit_load_ptr(call_reg, fid, *addr);
                    for (i, &(arg_v, _)) in args.iter().enumerate() {
                        let Some(ref sd) = sig_def else {
                            return Err(
                                "aun-m68k: untyped indirect call with arguments is not supported"
                                    .to_string(),
                            );
                        };
                        let (pty, preg) = &sd.params[i];
                        if preg.is_empty() {
                            return Err(format!(
                                "aun-m68k: mixed bound/unbound parameter {i} in indirect call is not supported"
                            ));
                        }
                        let r = preg.to_ascii_lowercase();
                        let a_addr = self.val_addr(fid, arg_v);
                        let sz = type_size(self.program, pty);
                        self.emit_load_reg(&r, a_addr, sz, is_signed_ty(pty));
                    }
                    let _ = writeln!(self.asm, "    jsr ({call_reg})");
                    if let Some(d_vid) = dst
                        && let Some(ref sd) = sig_def
                        && let Some((rty, rreg)) = &sd.ret
                    {
                        let d_addr = self.val_addr(fid, *d_vid);
                        let ret_sz = type_size(self.program, rty);
                        if rreg.is_empty() && !matches!(ret_sz, 1 | 2 | 4) {
                            if ret_sz > 0 {
                                self.emit_copy_bytes(d_addr, self.layout.ret_buf_addr, ret_sz);
                            }
                        } else {
                            let r = if rreg.is_empty() {
                                "d0".to_string()
                            } else {
                                rreg.to_ascii_lowercase()
                            };
                            self.emit_store_reg(&r, d_addr, ret_sz);
                        }
                    }
                }
            }
            IrInst::ExternCall {
                dst,
                extern_fn,
                args,
            } => {
                let ef = self.program.externs[*extern_fn as usize].clone();
                for (i, &arg) in args.iter().enumerate() {
                    let (_, pty, preg) = &ef.params[i];
                    if preg.is_empty() {
                        return Err(format!(
                            "aun-m68k: extern `{}` parameter {i} requires a register binding",
                            ef.name
                        ));
                    }
                    let r = preg.to_ascii_lowercase();
                    let a_addr = self.val_addr(fid, arg);
                    let sz = type_size(self.program, pty);
                    self.emit_load_reg(&r, a_addr, sz, is_signed_ty(pty));
                }
                if let Some(fixed) = ef.fixed_addr {
                    let _ = writeln!(self.asm, "    jsr ${fixed:08X}.L");
                } else {
                    let _ = writeln!(self.asm, "    jsr {}", ef.name);
                }
                if let Some(d_vid) = dst
                    && let Some((rty, rreg)) = &ef.ret
                {
                    let r = if rreg.is_empty() {
                        "d0".to_string()
                    } else {
                        rreg.to_ascii_lowercase()
                    };
                    let d_addr = self.val_addr(fid, *d_vid);
                    let ret_sz = type_size(self.program, rty);
                    self.emit_store_reg(&r, d_addr, ret_sz);
                }
            }
            IrInst::StateTag {
                dst,
                machine_addr,
                machine_id,
            } => {
                let tag_off = self.program.machines[*machine_id as usize].tag_offset as u32;
                let p_ea = self.fmt_bss_ea(self.val_addr(fid, *machine_addr));
                let d_ea = self.fmt_bss_ea(self.val_addr(fid, *dst));
                let _ = writeln!(self.asm, "    movea.l {p_ea}, a0");
                if tag_off != 0 {
                    let _ = writeln!(self.asm, "    adda.l #${tag_off:08X}, a0");
                }
                let _ = writeln!(self.asm, "    move.b (a0), {d_ea}");
            }
            IrInst::StateTransition {
                machine_id,
                machine_addr,
                to_state,
                field_vals,
                ..
            } => {
                let m = &self.program.machines[*machine_id as usize];
                let tag_off = m.tag_offset as u32;
                let payload_off = m.payload_offset;
                let p_ea = self.fmt_bss_ea(self.val_addr(fid, *machine_addr));
                let _ = writeln!(self.asm, "    movea.l {p_ea}, a0");
                if tag_off != 0 {
                    let _ = writeln!(self.asm, "    adda.l #${tag_off:08X}, a0");
                }
                let _ = writeln!(self.asm, "    move.b #${to_state:02X}, (a0)");
                for &(off, fv, ref fty) in field_vals {
                    let fsz = type_size(self.program, fty);
                    let fva_ea = self.fmt_bss_ea(self.val_addr(fid, fv));
                    let total_off = (payload_off + off) as u32;
                    let _ = writeln!(
                        self.asm,
                        "    movea.l {p_ea}, a0\n    adda.l #${total_off:08X}, a0"
                    );
                    if fsz == 1 {
                        let _ = writeln!(self.asm, "    move.b {fva_ea}, (a0)");
                    } else {
                        // Byte-by-byte copy avoids 68000 Address Error traps when payload_off+off is odd.
                        let _ = writeln!(self.asm, "    lea {fva_ea}, a1");
                        for _ in 0..fsz {
                            let _ = writeln!(self.asm, "    move.b (a1)+, (a0)+");
                        }
                    }
                }
            }
            IrInst::StateDispatch {
                dst,
                machine_id,
                method,
                machine_addr,
                args,
            } => {
                let m = &self.program.machines[*machine_id as usize];
                let tag_off = m.tag_offset as u32;
                let p_ea = self.fmt_bss_ea(self.val_addr(fid, *machine_addr));
                let done_lbl = self.fresh_lbl("sdisp_done");
                let _ = writeln!(self.asm, "    movea.l {p_ea}, a0");
                if tag_off != 0 {
                    let _ = writeln!(self.asm, "    adda.l #${tag_off:08X}, a0");
                }
                let _ = writeln!(self.asm, "    move.b (a0), d7");
                for st in &m.states {
                    if let Some(&callee_id) = st.methods.get(method) {
                        let next_lbl = self.fresh_lbl("sdisp_next");
                        let _ = writeln!(
                            self.asm,
                            "    cmpi.b #${:02X}, d7\n    bne.w {next_lbl}",
                            st.id
                        );
                        let callee = &self.program.functions[callee_id as usize];
                        let self_dst_ea = self.fmt_bss_ea(self.slot_addr(callee_id, 0));
                        let _ = writeln!(self.asm, "    move.l {p_ea}, {self_dst_ea}");
                        for (i, &arg) in args.iter().enumerate() {
                            let p_sz = type_size(self.program, &callee.locals[i + 1].ty);
                            let a_addr = self.val_addr(fid, arg);
                            let p_addr = self.slot_addr(callee_id, (i + 1) as SlotId);
                            self.emit_copy_bytes(p_addr, a_addr, p_sz);
                        }
                        let target = fn_label(self.program, callee_id);
                        let _ = writeln!(self.asm, "    jsr {target}");
                        if let Some(d_vid) = dst {
                            let ret_sz = type_size(self.program, &callee.ret_ty);
                            let d_addr = self.val_addr(fid, *d_vid);
                            if ret_sz == 1 || ret_sz == 2 || ret_sz == 4 {
                                self.emit_store_reg("d0", d_addr, ret_sz);
                            } else if ret_sz > 0 {
                                self.emit_copy_bytes(d_addr, self.layout.ret_buf_addr, ret_sz);
                            }
                        }
                        let _ = writeln!(self.asm, "    bra.w {done_lbl}\n{next_lbl}:");
                    }
                }
                let _ = writeln!(self.asm, "{done_lbl}:");
            }
            IrInst::CriticalEnter => {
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
            IrInst::CriticalExit => {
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
            IrInst::InlineAsm(asm) => {
                let InlineAsmInst {
                    template,
                    inputs,
                    outputs,
                    dst,
                    ..
                } = asm.as_ref();
                // Each M68k `emit_load_reg` only modifies its own target register, so loading
                // multiple inputs in sequence is free of cross-register clobbers.
                for (reg, val, ty) in inputs {
                    let r = reg.to_ascii_lowercase();
                    let sz = type_size(self.program, ty);
                    let addr = self.val_addr(fid, *val);
                    self.emit_load_reg(&r, addr, sz, is_signed_ty(ty));
                }
                for line in template.lines() {
                    let t = line.trim();
                    if !t.is_empty() {
                        let _ = writeln!(self.asm, "    {t}");
                    }
                }
                if let Some((reg, out_v, ty)) = dst {
                    let r = reg.to_ascii_lowercase();
                    let sz = type_size(self.program, ty);
                    let d = self.val_addr(fid, *out_v);
                    self.emit_store_reg(&r, d, sz);
                }
                if !outputs.is_empty() {
                    // Push all output registers (4 bytes each to keep SP even-aligned) before
                    // clobbering d0/a0 to materialize each lvalue pointer and store.
                    for (reg, _, _) in outputs.iter().rev() {
                        let r = reg.to_ascii_lowercase();
                        let _ = writeln!(self.asm, "    move.l {r}, -(sp)");
                    }
                    for (_, addr_v, ty) in outputs {
                        let sz = type_size(self.program, ty);
                        let sf = sz_suf(sz);
                        let _ = writeln!(self.asm, "    move.l (sp)+, d0");
                        self.emit_load_ptr("a0", fid, *addr_v);
                        let _ = writeln!(self.asm, "    move.{sf} d0, (a0)");
                    }
                }
            }
            IrInst::PoolAlloc {
                dst,
                pool_addr,
                init_addr,
                elem_size,
                capacity,
            } => {
                let d_ea = self.fmt_bss_ea(self.val_addr(fid, *dst));
                if *capacity == 0 {
                    let _ = writeln!(self.asm, "    move.b #$FF, {d_ea}");
                } else {
                    let bitmap_off = u32::from(*elem_size) * u32::from(*capacity);
                    let scan_lbl = self.fresh_lbl("palloc_lp");
                    let found_lbl = self.fresh_lbl("palloc_ok");
                    let full_lbl = self.fresh_lbl("palloc_full");
                    let done_lbl = self.fresh_lbl("palloc_dn");
                    self.emit_load_ptr("a0", fid, *pool_addr);
                    if bitmap_off != 0 {
                        let _ = writeln!(self.asm, "    adda.l #${bitmap_off:08X}, a0");
                    }
                    let _ = writeln!(
                        self.asm,
                        "    moveq #0, d0\n{scan_lbl}:\n    cmpi.w #${:04X}, d0\n    bcc.w {full_lbl}\n    move.l d0, d1\n    lsr.w #3, d1\n    lea (a0, d1.w), a1\n    move.l d0, d1\n    andi.w #$0007, d1\n    moveq #1, d2\n    lsl.b d1, d2\n    move.b (a1), d1\n    and.b d2, d1\n    beq.w {found_lbl}\n    addq.w #1, d0\n    bra.w {scan_lbl}\n{found_lbl}:\n    move.b (a1), d1\n    or.b d2, d1\n    move.b d1, (a1)\n    move.b d0, {d_ea}",
                        *capacity
                    );
                    if *elem_size > 0 {
                        self.emit_scale_u16_d0(*elem_size);
                        self.emit_load_ptr("a1", fid, *pool_addr);
                        let _ = writeln!(self.asm, "    adda.l d0, a1");
                        self.emit_load_ptr("a0", fid, *init_addr);
                        self.emit_copy_ptr_to_ptr("a0", "a1", *elem_size, "d0");
                    }
                    let _ = writeln!(
                        self.asm,
                        "    bra.w {done_lbl}\n{full_lbl}:\n    move.b #$FF, {d_ea}\n{done_lbl}:"
                    );
                }
            }
            IrInst::PoolFree {
                pool_addr,
                handle,
                elem_size,
                capacity,
                ..
            } => {
                let bitmap_off = u32::from(*elem_size) * u32::from(*capacity);
                let h_addr = self.val_addr(fid, *handle);
                let h_sz = self.val_size(fid, *handle);
                let done_lbl = self.fresh_lbl("pfree_dn");
                self.emit_load_reg("d0", h_addr, h_sz, false);
                if self.opts.check_bounds {
                    let ok_rng = self.fresh_lbl("pfree_rng");
                    let _ = writeln!(
                        self.asm,
                        "    cmpi.w #${:04X}, d0\n    bcs.w {ok_rng}\n    jmp __aun_halt\n{ok_rng}:",
                        *capacity
                    );
                } else {
                    let _ = writeln!(
                        self.asm,
                        "    cmpi.w #${:04X}, d0\n    bcc.w {done_lbl}",
                        *capacity
                    );
                }
                self.emit_load_ptr("a0", fid, *pool_addr);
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
                        "    move.b d1, d0\n    and.b d2, d0\n    bne.w {live_ok}\n    jmp __aun_halt\n{live_ok}:"
                    );
                }
                let _ = writeln!(
                    self.asm,
                    "    not.b d2\n    and.b d2, d1\n    move.b d1, (a1)\n{done_lbl}:"
                );
            }
            IrInst::PoolElemAddr {
                dst,
                pool_addr,
                handle,
                elem_size,
                capacity,
                ..
            } => {
                let bitmap_off = u32::from(*elem_size) * u32::from(*capacity);
                let h_addr = self.val_addr(fid, *handle);
                let h_sz = self.val_size(fid, *handle);
                let d_ea = self.fmt_bss_ea(self.val_addr(fid, *dst));
                self.emit_load_reg("d0", h_addr, h_sz, false);
                self.emit_load_ptr("a0", fid, *pool_addr);
                if self.opts.check_bounds {
                    let ok_rng = self.fresh_lbl("pelem_rng");
                    let ok_live = self.fresh_lbl("pelem_live");
                    let _ = writeln!(
                        self.asm,
                        "    cmpi.w #${:04X}, d0\n    bcs.w {ok_rng}\n    jmp __aun_halt\n{ok_rng}:\n    movea.l a0, a1",
                        *capacity
                    );
                    if bitmap_off != 0 {
                        let _ = writeln!(self.asm, "    adda.l #${bitmap_off:08X}, a1");
                    }
                    let _ = writeln!(
                        self.asm,
                        "    move.l d0, d1\n    lsr.w #3, d1\n    move.b (a1, d1.w), d2\n    move.l d0, d1\n    andi.w #$0007, d1\n    lsr.b d1, d2\n    andi.b #$01, d2\n    bne.w {ok_live}\n    jmp __aun_halt\n{ok_live}:"
                    );
                }
                self.emit_scale_u16_d0(*elem_size);
                let _ = writeln!(self.asm, "    adda.l d0, a0\n    move.l a0, {d_ea}");
            }
            IrInst::QueuePush {
                dst,
                queue_addr,
                val,
                elem_ty,
                capacity,
            } => {
                let esz = type_size(self.program, elem_ty);
                let head_off = u32::from(esz) * u32::from(*capacity);
                let mask = (*capacity as u8).wrapping_sub(1);
                let d_ea = self.fmt_bss_ea(self.val_addr(fid, *dst));
                let full_lbl = self.fresh_lbl("qpush_full");
                let done_lbl = self.fresh_lbl("qpush_dn");
                self.emit_load_ptr("a0", fid, *queue_addr);
                let _ = writeln!(self.asm, "    movea.l a0, a1");
                if head_off != 0 {
                    let _ = writeln!(self.asm, "    adda.l #${head_off:08X}, a1");
                }
                let _ = writeln!(
                    self.asm,
                    "    moveq #0, d0\n    move.b 1(a1), d0\n    move.b d0, d1\n    addq.b #1, d1\n    andi.b #${mask:02X}, d1\n    cmp.b (a1), d1\n    beq.w {full_lbl}"
                );
                if esz > 0 {
                    self.emit_scale_u16_d0(esz);
                    let _ = writeln!(self.asm, "    adda.l d0, a0");
                    if elem_ty.is_scalar() {
                        let v_ea = self.fmt_bss_ea(self.val_addr(fid, *val));
                        let _ = writeln!(self.asm, "    lea {v_ea}, a1");
                    } else {
                        self.emit_load_ptr("a1", fid, *val);
                    }
                    self.emit_copy_ptr_to_ptr("a1", "a0", esz, "d2");
                    // Reload head/tail pointer and commit `tail` after element bytes are written.
                    self.emit_load_ptr("a1", fid, *queue_addr);
                    if head_off != 0 {
                        let _ = writeln!(self.asm, "    adda.l #${head_off:08X}, a1");
                    }
                }
                let _ = writeln!(
                    self.asm,
                    "    move.b d1, 1(a1)\n    move.b #$01, {d_ea}\n    bra.w {done_lbl}\n{full_lbl}:\n    clr.b {d_ea}\n{done_lbl}:"
                );
            }
            IrInst::QueuePop {
                dst,
                queue_addr,
                out_addr,
                elem_size,
                capacity,
            } => {
                let head_off = u32::from(*elem_size) * u32::from(*capacity);
                let mask = (*capacity as u8).wrapping_sub(1);
                let d_ea = self.fmt_bss_ea(self.val_addr(fid, *dst));
                let empty_lbl = self.fresh_lbl("qpop_empty");
                let done_lbl = self.fresh_lbl("qpop_dn");
                self.emit_load_ptr("a0", fid, *queue_addr);
                let _ = writeln!(self.asm, "    movea.l a0, a1");
                if head_off != 0 {
                    let _ = writeln!(self.asm, "    adda.l #${head_off:08X}, a1");
                }
                let _ = writeln!(
                    self.asm,
                    "    moveq #0, d0\n    move.b (a1), d0\n    cmp.b 1(a1), d0\n    beq.w {empty_lbl}\n    move.b d0, d1\n    addq.b #1, d1\n    andi.b #${mask:02X}, d1"
                );
                if *elem_size > 0 {
                    self.emit_scale_u16_d0(*elem_size);
                    let _ = writeln!(self.asm, "    adda.l d0, a0");
                    self.emit_load_ptr("a1", fid, *out_addr);
                    self.emit_copy_ptr_to_ptr("a0", "a1", *elem_size, "d2");
                    // Reload head/tail pointer and commit `head` after element bytes are read.
                    self.emit_load_ptr("a1", fid, *queue_addr);
                    if head_off != 0 {
                        let _ = writeln!(self.asm, "    adda.l #${head_off:08X}, a1");
                    }
                }
                let _ = writeln!(
                    self.asm,
                    "    move.b d1, (a1)\n    move.b #$01, {d_ea}\n    bra.w {done_lbl}\n{empty_lbl}:\n    clr.b {d_ea}\n{done_lbl}:"
                );
            }
            IrInst::QueueIsEmpty {
                dst,
                queue_addr,
                elem_size,
                capacity,
            } => {
                let head_off = u32::from(*elem_size) * u32::from(*capacity);
                let d_ea = self.fmt_bss_ea(self.val_addr(fid, *dst));
                let eq_lbl = self.fresh_lbl("qemp_eq");
                let done_lbl = self.fresh_lbl("qemp_dn");
                self.emit_load_ptr("a0", fid, *queue_addr);
                if head_off != 0 {
                    let _ = writeln!(self.asm, "    adda.l #${head_off:08X}, a0");
                }
                let _ = writeln!(
                    self.asm,
                    "    move.b (a0), d0\n    cmp.b 1(a0), d0\n    beq.w {eq_lbl}\n    clr.b {d_ea}\n    bra.w {done_lbl}\n{eq_lbl}:\n    move.b #$01, {d_ea}\n{done_lbl}:"
                );
            }
            IrInst::QueueLen {
                dst,
                queue_addr,
                elem_size,
                capacity,
            } => {
                let head_off = u32::from(*elem_size) * u32::from(*capacity);
                let mask = (*capacity as u8).wrapping_sub(1);
                let d_ea = self.fmt_bss_ea(self.val_addr(fid, *dst));
                self.emit_load_ptr("a0", fid, *queue_addr);
                if head_off != 0 {
                    let _ = writeln!(self.asm, "    adda.l #${head_off:08X}, a0");
                }
                let _ = writeln!(
                    self.asm,
                    "    move.b 1(a0), d0\n    sub.b (a0), d0\n    andi.b #${mask:02X}, d0\n    move.b d0, {d_ea}"
                );
            }
            IrInst::DelayCycles { cycles } => {
                let c = *cycles;
                if c == 0 {
                    // Nothing to emit.
                } else if c <= 28 {
                    for _ in 0..c.div_ceil(4) {
                        let _ = writeln!(self.asm, "    nop");
                    }
                } else if c <= 655_372 {
                    // move.w #k, d0 (8T) + k*10T + 14T = 22 + 10*k cycles.
                    let k = (c - 22) / 10;
                    let rem = c - (22 + 10 * k);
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
                    let count = (c - 12).div_ceil(18).max(1);
                    let lbl = self.fresh_lbl("dly32");
                    let _ = writeln!(
                        self.asm,
                        "    move.l #${count:08X}, d0\n{lbl}:\n    subq.l #1, d0\n    bne.w {lbl}"
                    );
                }
            }
            IrInst::Assert { cond, .. } | IrInst::Check { cond, .. } => {
                let c_ea = self.fmt_bss_ea(self.val_addr(fid, *cond));
                let ok = self.fresh_lbl("assert_ok");
                let _ = writeln!(
                    self.asm,
                    "    tst.b {c_ea}\n    bne.w {ok}\n    jmp __aun_halt\n{ok}:"
                );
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

    fn emit_binop(
        &mut self,
        fid: u32,
        dst: ValueId,
        op: IrBinOp,
        lhs: ValueId,
        rhs: ValueId,
        ty: &IrType,
    ) -> Result<(), String> {
        let sz = type_size(self.program, ty);
        let l = self.val_addr(fid, lhs);
        let r = self.val_addr(fid, rhs);
        let d = self.val_addr(fid, dst);
        let l_ea = self.fmt_bss_ea(l);
        let r_ea = self.fmt_bss_ea(r);
        let d_ea = self.fmt_bss_ea(d);
        let signed = is_signed_ty(ty);
        let sf = sz_suf(sz);

        match op {
            IrBinOp::Add | IrBinOp::Sub | IrBinOp::BitAnd | IrBinOp::BitOr => {
                let _ = writeln!(self.asm, "    move.{sf} {l_ea}, d0");
                if let Some(&(rc, _)) = self.fn_consts.get(&rhs) {
                    let rc32 = rc as u32;
                    match op {
                        IrBinOp::Add if (1..=8).contains(&rc32) => {
                            let _ = writeln!(self.asm, "    addq.{sf} #{rc32}, d0");
                        }
                        IrBinOp::Sub if (1..=8).contains(&rc32) => {
                            let _ = writeln!(self.asm, "    subq.{sf} #{rc32}, d0");
                        }
                        IrBinOp::Add => {
                            let _ = writeln!(self.asm, "    addi.{sf} #${rc32:08X}, d0");
                        }
                        IrBinOp::Sub => {
                            let _ = writeln!(self.asm, "    subi.{sf} #${rc32:08X}, d0");
                        }
                        IrBinOp::BitAnd => {
                            let _ = writeln!(self.asm, "    andi.{sf} #${rc32:08X}, d0");
                        }
                        _ => {
                            let _ = writeln!(self.asm, "    ori.{sf} #${rc32:08X}, d0");
                        }
                    }
                } else {
                    let mn = match op {
                        IrBinOp::Add => "add",
                        IrBinOp::Sub => "sub",
                        IrBinOp::BitAnd => "and",
                        _ => "or",
                    };
                    let _ = writeln!(self.asm, "    {mn}.{sf} {r_ea}, d0");
                }
                let _ = writeln!(self.asm, "    move.{sf} d0, {d_ea}");
            }
            IrBinOp::BitXor => {
                let _ = writeln!(self.asm, "    move.{sf} {l_ea}, d0");
                if let Some(&(rc, _)) = self.fn_consts.get(&rhs) {
                    let _ = writeln!(self.asm, "    eori.{sf} #${:08X}, d0", rc as u32);
                } else {
                    let _ = writeln!(self.asm, "    move.{sf} {r_ea}, d1\n    eor.{sf} d1, d0");
                }
                let _ = writeln!(self.asm, "    move.{sf} d0, {d_ea}");
            }
            IrBinOp::Shl | IrBinOp::Shr => {
                let mn = if op == IrBinOp::Shl {
                    "lsl"
                } else if signed {
                    "asr"
                } else {
                    "lsr"
                };
                let _ = writeln!(self.asm, "    move.{sf} {l_ea}, d0");
                if let Some(&(rc, _)) = self.fn_consts.get(&rhs)
                    && rc < (sz as u64) * 8
                    && (1..=8).contains(&rc)
                {
                    let _ = writeln!(self.asm, "    {mn}.{sf} #{rc}, d0");
                } else {
                    let r_sz = self.val_size(fid, rhs);
                    self.emit_load_reg("d1", r, r_sz, false);
                    let _ = writeln!(self.asm, "    {mn}.{sf} d1, d0");
                }
                let _ = writeln!(self.asm, "    move.{sf} d0, {d_ea}");
            }
            IrBinOp::Mul | IrBinOp::MulFixedTrunc => {
                let frac_bits = match ty {
                    IrType::Fixed { frac_bits, .. } => *frac_bits,
                    _ => 0,
                };
                self.emit_load_reg("d0", l, sz, signed);
                self.emit_load_reg("d1", r, sz, signed);
                if frac_bits > 0 && sz == 4 {
                    self.emit_fixed_mul32(frac_bits, signed, op == IrBinOp::MulFixedTrunc);
                } else if sz == 4 {
                    // Full 32x32->32 wrapping multiply:
                    // (A_lo*B_lo) + (((A_hi*B_lo) + (A_lo*B_hi)) << 16)
                    let _ = writeln!(
                        self.asm,
                        "    move.l d0, d2\n    move.l d1, d3\n    move.l d0, d4\n    mulu.w d1, d0\n    swap d2\n    mulu.w d1, d2\n    swap d3\n    mulu.w d4, d3\n    add.w d3, d2\n    swap d2\n    clr.w d2\n    add.l d2, d0"
                    );
                } else {
                    let mn = if signed { "muls.w" } else { "mulu.w" };
                    let _ = writeln!(self.asm, "    {mn} d1, d0");
                    if frac_bits > 0 {
                        if signed && op == IrBinOp::MulFixedTrunc {
                            let pos_lbl = self.fresh_lbl("fmul_pos");
                            let bias = (1u32 << frac_bits) - 1;
                            let _ = writeln!(
                                self.asm,
                                "    tst.l d0\n    bge.w {pos_lbl}\n    addi.l #${bias:08X}, d0\n{pos_lbl}:"
                            );
                        }
                        let smn = if signed { "asr" } else { "lsr" };
                        self.emit_shift_reg_l("d0", smn, frac_bits);
                    }
                }
                self.emit_store_reg("d0", d, sz);
            }
            IrBinOp::Div | IrBinOp::Rem => {
                let frac_bits = match ty {
                    IrType::Fixed { frac_bits, .. } => *frac_bits,
                    _ => 0,
                };
                self.emit_load_reg("d0", l, sz, signed);
                self.emit_load_reg("d1", r, sz, signed);
                if op == IrBinOp::Div && frac_bits > 0 && sz == 4 {
                    self.emit_fixed_div32(frac_bits, signed);
                } else if sz == 4 || (op == IrBinOp::Div && frac_bits > 0) {
                    if op == IrBinOp::Div && frac_bits > 0 {
                        self.emit_shift_reg_l("d0", "lsl", frac_bits);
                    }
                    self.emit_div32_inline(signed, op == IrBinOp::Rem);
                } else {
                    let mn = if signed { "divs.w" } else { "divu.w" };
                    let _ = writeln!(self.asm, "    {mn} d1, d0");
                    if op == IrBinOp::Rem {
                        let _ = writeln!(self.asm, "    swap d0");
                    }
                }
                self.emit_store_reg("d0", d, sz);
            }
            IrBinOp::Eq | IrBinOp::Ne | IrBinOp::Lt | IrBinOp::Le | IrBinOp::Gt | IrBinOp::Ge => {
                let l_sz = self.val_size(fid, lhs);
                let csf = sz_suf(l_sz);
                let br = match (op, signed) {
                    (IrBinOp::Eq, _) => "beq.w",
                    (IrBinOp::Ne, _) => "bne.w",
                    (IrBinOp::Lt, false) => "bcs.w",
                    (IrBinOp::Le, false) => "bls.w",
                    (IrBinOp::Gt, false) => "bhi.w",
                    (IrBinOp::Ge, false) => "bcc.w",
                    (IrBinOp::Lt, true) => "blt.w",
                    (IrBinOp::Le, true) => "ble.w",
                    (IrBinOp::Gt, true) => "bgt.w",
                    (IrBinOp::Ge, true) => "bge.w",
                    _ => unreachable!(),
                };
                let t_lbl = self.fresh_lbl("cmp_t");
                let d_lbl = self.fresh_lbl("cmp_d");
                let _ = writeln!(
                    self.asm,
                    "    move.{csf} {l_ea}, d0\n    cmp.{csf} {r_ea}, d0\n    {br} {t_lbl}\n    clr.b {d_ea}\n    bra.w {d_lbl}\n{t_lbl}:\n    move.b #$01, {d_ea}\n{d_lbl}:"
                );
            }
        }
        Ok(())
    }

    fn emit_scale_u16_d0(&mut self, elem_size: u16) {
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

    fn emit_copy_ptr_to_ptr(&mut self, src_reg: &str, dst_reg: &str, len: u16, cnt_reg: &str) {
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

    fn emit_shift_reg_l(&mut self, reg: &str, mn: &str, bits: u8) {
        if bits >= 32 {
            if mn == "asr" {
                let _ = writeln!(
                    self.asm,
                    "    asr.l #8, {reg}\n    asr.l #8, {reg}\n    asr.l #8, {reg}\n    asr.l #7, {reg}"
                );
            } else {
                let _ = writeln!(self.asm, "    clr.l {reg}");
            }
            return;
        }
        let mut rem = bits;
        while rem > 0 {
            let step = rem.min(8);
            let _ = writeln!(self.asm, "    {mn}.l #{step}, {reg}");
            rem -= step;
        }
    }

    /// Full 32/32 software restoring division (`d0 / d1` -> `d0`, or remainder if `is_rem`).
    /// Uses `d0..d5`; safe for all 32-bit signed and unsigned dividends/divisors including
    /// divisors >= 0x8000_0000.
    fn emit_div32_inline(&mut self, signed: bool, is_rem: bool) {
        let loop_lbl = self.fresh_lbl("div32_lp");
        let ge_lbl = self.fresh_lbl("div32_ge");
        let no_msb_lbl = self.fresh_lbl("div32_nomsb");
        let no_msb2_lbl = self.fresh_lbl("div32_nomsb2");
        let skip_sub_lbl = self.fresh_lbl("div32_nosub");
        if signed {
            let d0_pos = self.fresh_lbl("div32_p0");
            let d1_pos = self.fresh_lbl("div32_p1");
            let _ = writeln!(
                self.asm,
                "    move.l d0, d4\n    move.l d0, d5\n    eor.l d1, d5\n    tst.l d0\n    bge.w {d0_pos}\n    neg.l d0\n{d0_pos}:\n    tst.l d1\n    bge.w {d1_pos}\n    neg.l d1\n{d1_pos}:"
            );
        }
        let _ = writeln!(
            self.asm,
            "    clr.l d2\n    move.l #$00000020, d3\n{loop_lbl}:\n    tst.l d2\n    bmi.w {ge_lbl}\n    lsl.l #1, d2\n    tst.l d0\n    bge.w {no_msb_lbl}\n    addq.l #1, d2\n{no_msb_lbl}:\n    lsl.l #1, d0\n    cmp.l d1, d2\n    bcs.w {skip_sub_lbl}\n    sub.l d1, d2\n    addq.l #1, d0\n    bra.w {skip_sub_lbl}\n{ge_lbl}:\n    lsl.l #1, d2\n    tst.l d0\n    bge.w {no_msb2_lbl}\n    addq.l #1, d2\n{no_msb2_lbl}:\n    lsl.l #1, d0\n    sub.l d1, d2\n    addq.l #1, d0\n{skip_sub_lbl}:\n    subq.l #1, d3\n    bne.w {loop_lbl}"
        );
        if is_rem {
            let _ = writeln!(self.asm, "    move.l d2, d0");
            if signed {
                let rem_pos = self.fresh_lbl("div32_rpos");
                let _ = writeln!(
                    self.asm,
                    "    tst.l d4\n    bge.w {rem_pos}\n    neg.l d0\n{rem_pos}:"
                );
            }
        } else if signed {
            let q_pos = self.fresh_lbl("div32_qpos");
            let _ = writeln!(
                self.asm,
                "    tst.l d5\n    bge.w {q_pos}\n    neg.l d0\n{q_pos}:"
            );
        }
    }

    /// 32x32 -> 64-bit product shifted right by `frac_bits` (`1..=31`) for 32-bit `Fixed`.
    /// Inputs: `d0 = a`, `d1 = b`; output: `d0`. Uses `d0..d5` and `a0`.
    fn emit_fixed_mul32(&mut self, frac_bits: u8, signed: bool, trunc_toward_zero: bool) {
        let fb = frac_bits.clamp(1, 31);
        if signed {
            let p0 = self.fresh_lbl("fm32_p0");
            let p1 = self.fresh_lbl("fm32_p1");
            let _ = writeln!(
                self.asm,
                "    move.l d0, d5\n    eor.l d1, d5\n    movea.l d5, a0\n    tst.l d0\n    bge.w {p0}\n    neg.l d0\n{p0}:\n    tst.l d1\n    bge.w {p1}\n    neg.l d1\n{p1}:"
            );
        }
        // Unsigned 32x32 -> 64-bit product in (HI = d2, LO = d0).
        let c1 = self.fresh_lbl("fm32_c1");
        let c2 = self.fresh_lbl("fm32_c2");
        let _ = writeln!(
            self.asm,
            "    move.l d0, d3\n    move.l d0, d4\n    move.l d1, d2\n    mulu.w d1, d0\n    swap d3\n    move.l d3, d5\n    mulu.w d1, d3\n    swap d2\n    mulu.w d2, d4\n    mulu.w d5, d2\n    move.l d3, d5\n    clr.w d5\n    swap d5\n    add.l d5, d2\n    swap d3\n    clr.w d3\n    add.l d3, d0\n    bcc.w {c1}\n    addq.l #1, d2\n{c1}:\n    move.l d4, d5\n    clr.w d5\n    swap d5\n    add.l d5, d2\n    swap d4\n    clr.w d4\n    add.l d4, d0\n    bcc.w {c2}\n    addq.l #1, d2\n{c2}:"
        );
        if signed && !trunc_toward_zero {
            // Preserve discarded low `fb` bits so negative floor shift rounds toward -inf.
            let mask = (1u32 << fb) - 1;
            let _ = writeln!(self.asm, "    move.l d0, d5\n    andi.l #${mask:08X}, d5");
        }
        if fb == 16 {
            let _ = writeln!(
                self.asm,
                "    clr.w d0\n    swap d0\n    swap d2\n    clr.w d2\n    or.l d2, d0"
            );
        } else {
            self.emit_shift_reg_l("d0", "lsr", fb);
            self.emit_shift_reg_l("d2", "lsl", 32 - fb);
            let _ = writeln!(self.asm, "    or.l d2, d0");
        }
        if signed {
            let pos = self.fresh_lbl("fm32_pos");
            let _ = writeln!(self.asm, "    move.l a0, d3\n    tst.l d3\n    bge.w {pos}");
            if !trunc_toward_zero {
                let nornd = self.fresh_lbl("fm32_nr");
                let _ = writeln!(
                    self.asm,
                    "    tst.l d5\n    beq.w {nornd}\n    addq.l #1, d0\n{nornd}:"
                );
            }
            let _ = writeln!(self.asm, "    neg.l d0\n{pos}:");
        }
    }

    /// Computes `((a << frac_bits) / b)` for 32-bit `Fixed` via `(32 + frac_bits)`-step
    /// restoring division. Inputs: `d0 = a`, `d1 = b`; output: `d0`. Uses `d0..d5`.
    fn emit_fixed_div32(&mut self, frac_bits: u8, signed: bool) {
        let fb = frac_bits.clamp(1, 31);
        if signed {
            let p0 = self.fresh_lbl("fd32_p0");
            let p1 = self.fresh_lbl("fd32_p1");
            let _ = writeln!(
                self.asm,
                "    move.l d0, d5\n    eor.l d1, d5\n    tst.l d0\n    bge.w {p0}\n    neg.l d0\n{p0}:\n    tst.l d1\n    bge.w {p1}\n    neg.l d1\n{p1}:"
            );
        }
        let lp1 = self.fresh_lbl("fd32_lp1");
        let ge1 = self.fresh_lbl("fd32_ge1");
        let nm1 = self.fresh_lbl("fd32_nm1");
        let nm1b = self.fresh_lbl("fd32_nm1b");
        let ns1 = self.fresh_lbl("fd32_ns1");
        let lp2 = self.fresh_lbl("fd32_lp2");
        let ge2 = self.fresh_lbl("fd32_ge2");
        let ns2 = self.fresh_lbl("fd32_ns2");
        let _ = writeln!(
            self.asm,
            "    clr.l d2\n    clr.l d4\n    move.l #$00000020, d3\n{lp1}:\n    lsl.l #1, d4\n    tst.l d2\n    bmi.w {ge1}\n    lsl.l #1, d2\n    tst.l d0\n    bge.w {nm1}\n    addq.l #1, d2\n{nm1}:\n    lsl.l #1, d0\n    cmp.l d1, d2\n    bcs.w {ns1}\n    sub.l d1, d2\n    addq.l #1, d4\n    bra.w {ns1}\n{ge1}:\n    lsl.l #1, d2\n    tst.l d0\n    bge.w {nm1b}\n    addq.l #1, d2\n{nm1b}:\n    lsl.l #1, d0\n    sub.l d1, d2\n    addq.l #1, d4\n{ns1}:\n    subq.l #1, d3\n    bne.w {lp1}\n    move.l #${:08X}, d3\n{lp2}:\n    lsl.l #1, d4\n    tst.l d2\n    bmi.w {ge2}\n    lsl.l #1, d2\n    cmp.l d1, d2\n    bcs.w {ns2}\n    sub.l d1, d2\n    addq.l #1, d4\n    bra.w {ns2}\n{ge2}:\n    lsl.l #1, d2\n    sub.l d1, d2\n    addq.l #1, d4\n{ns2}:\n    subq.l #1, d3\n    bne.w {lp2}\n    move.l d4, d0",
            u32::from(fb)
        );
        if signed {
            let qp = self.fresh_lbl("fd32_qp");
            let _ = writeln!(
                self.asm,
                "    tst.l d5\n    bge.w {qp}\n    neg.l d0\n{qp}:"
            );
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
    aun_ir::pipeline::prepare(program, TargetArch::M68k, &prep)
}

pub fn compile(program: &IrProgram, opts: CompileOptions) -> Result<M68kOutput, String> {
    let prog = prepare_m68k_mir(program, &opts);
    let layout = compute_layout(&prog, opts.code_origin, opts.x68k_exec)?;
    let mut cg = Codegen::new(&prog, &layout, &opts);
    cg.emit_program()?;
    let assembled = assemble_m68k(
        &cg.asm,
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
        asm_listing: cg.asm,
        symbols: assembled.symbols,
        ram_bytes,
        max_stack_bytes: layout.max_stack_bytes,
        warnings: assembled.warnings,
    })
}
