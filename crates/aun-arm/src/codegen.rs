//! ARM Cortex-M33 (ARMv8-M Thumb-2) MIR -> assembly code generator for RP2350 / Pico 2.
//!
//! Uses `r9` as the permanent *Uchiguri* state-frame base register (`[r9, #imm12]`),
//! `r0..r3, r12` as scratch registers, single-instruction `bl` for same-space calls,
//! `movw`/`movt`/`blx r12` for cross-space XIP ↔ SRAM calls, and emits an RP2350
//! vector table + PICOBIN `IMAGE_DEF` block.

use crate::asm::assemble_arm;
use crate::layout::{CodeSpace, GlobalLoc, LayoutArm, compute_layout, type_size};
use aun_ir::{BlockId, IrBinOp, IrInst, IrProgram, IrType, IrUnOp, SlotId, Terminator, ValueId};
use std::collections::HashMap;
use std::fmt::Write as _;

mod binop;
mod frame;
pub(crate) mod inline_asm;
mod le16;
mod options;
mod reg;
mod reg_loop;
mod sat;
use frame::MemLoc;
pub use options::{ArmOutput, CompileOptions};
use reg::*;

fn fn_label(program: &IrProgram, fid: u32) -> String {
    let name = &program.functions[fid as usize].name;
    let clean = name.replace("::", "__");
    format!("__{clean}_{fid}")
}

fn is_signed_ty(ty: &IrType) -> bool {
    match ty {
        IrType::Int(i) | IrType::Enum { repr: i, .. } | IrType::Fixed { base: i, .. } => {
            i.is_signed()
        }
        _ => false,
    }
}

type PhiCopyMap = HashMap<(BlockId, BlockId), Vec<(ValueId, ValueId, u16)>>;

struct Codegen<'a> {
    program: &'a IrProgram,
    layout: &'a LayoutArm,
    asm: String,
    lbl_counter: u32,
    needs_div_fixed_u32: bool,
    needs_div_fixed_s32: bool,
    reg: BlockRegState,
    /// Function-wide callee-saved register per promoted `LocalSlot` (#270).
    fn_slot_regs: HashMap<SlotId, &'static str>,
    /// Function-wide callee-saved register per promoted cross-block SSA `ValueId` (#270).
    fn_val_regs: HashMap<ValueId, &'static str>,
    /// Function-wide scalar integer/bool constants (`dst -> (masked_u32, sz)`) folded on demand (#276).
    fn_consts: HashMap<ValueId, (u32, u16)>,
    /// Intra-block `r12` global base address cache for nearby `AddrGlobal(Ram)` sharing (#275).
    r12_global_base: Option<u32>,
    /// True when `r12` is allocated to a cross-block value in a call-free small-frame fn (#289).
    r12_reserved_for_cb: bool,
    /// RAM `AddrGlobal` addresses outside `r9` range in the current basic block (#275).
    bb_ram_global_addrs: Vec<u32>,
    /// SSA values in the current function proven to fit in signed 16-bit (`-32768..=32767`) (#298).
    fn_proven_i16: std::collections::HashSet<ValueId>,
    /// Function-wide known upper-bit extension facts for cross-block values (#316).
    fn_val_ext: HashMap<ValueId, ValExt>,
    /// Active temporary SP adjustment (bytes) for outgoing stack args or `asm!` temp pushes (#533).
    sp_temp_delta: u32,
}

impl<'a> Codegen<'a> {
    fn new(program: &'a aun_ir::pipeline::PreparedIr, layout: &'a LayoutArm) -> Self {
        Self {
            program: program.as_program(),
            layout,
            asm: String::new(),
            lbl_counter: 0,
            needs_div_fixed_u32: false,
            needs_div_fixed_s32: false,
            reg: BlockRegState::default(),
            fn_slot_regs: HashMap::new(),
            fn_val_regs: HashMap::new(),
            fn_consts: HashMap::new(),
            r12_global_base: None,
            r12_reserved_for_cb: false,
            bb_ram_global_addrs: Vec::new(),
            fn_proven_i16: std::collections::HashSet::new(),
            fn_val_ext: HashMap::new(),
            sp_temp_delta: 0,
        }
    }

    fn fresh_lbl(&mut self, prefix: &str) -> String {
        let id = self.lbl_counter;
        self.lbl_counter += 1;
        format!("__{prefix}_{id}")
    }

    fn val_size(&self, fid: u32, v: ValueId) -> u16 {
        self.layout.val_sizes.get(&(fid, v)).copied().unwrap_or(1)
    }

    fn emit_mov32(&mut self, reg: &str, val: u32) {
        if val <= 255 && matches!(reg, "r0" | "r1" | "r2" | "r3" | "r4" | "r5" | "r6" | "r7") {
            let _ = writeln!(self.asm, "    movs {reg}, #{val}");
            return;
        }
        let lo = val & 0xFFFF;
        let hi = (val >> 16) & 0xFFFF;
        let _ = writeln!(self.asm, "    movw {reg}, #0x{lo:04X}");
        if hi != 0 {
            let _ = writeln!(self.asm, "    movt {reg}, #0x{hi:04X}");
        }
    }

    /// Number of leading scalar parameters passed in `r0..r3` for internal ARM32 calls (#266).
    fn reg_param_count(&self, fid: u32) -> usize {
        crate::layout::reg_param_count(self.program, fid)
    }

    fn emit_mov_sym(&mut self, reg: &str, sym: &str) {
        let _ = writeln!(self.asm, "    movw {reg}, #:lower16:{sym}");
        let _ = writeln!(self.asm, "    movt {reg}, #:upper16:{sym}");
    }

    fn frame_offset(&self, addr: u32) -> Option<u32> {
        let base = self.layout.frame_base;
        if addr >= base && addr - base <= 4095 {
            Some(addr - base)
        } else {
            None
        }
    }

    fn emit_ext_into(&mut self, dst_reg: &str, src_reg: &str, sz: u16, signed: bool) {
        let mn = match (sz, signed) {
            (1, true) => Some("sxtb"),
            (1, false) => Some("uxtb"),
            (2, true) => Some("sxth"),
            (2, false) => Some("uxth"),
            _ => None,
        };
        if let Some(mn) = mn {
            if is_low_arm_reg(dst_reg) && is_low_arm_reg(src_reg) {
                let _ = writeln!(self.asm, "    {mn} {dst_reg}, {src_reg}");
            } else {
                if dst_reg != src_reg {
                    let _ = writeln!(self.asm, "    mov {dst_reg}, {src_reg}");
                }
                let _ = writeln!(self.asm, "    {mn} {dst_reg}, {dst_reg}");
            }
        } else if dst_reg != src_reg {
            let _ = writeln!(self.asm, "    mov {dst_reg}, {src_reg}");
        }
    }

    fn const_val_ext(&self, v: ValueId, sz: u16, signed: bool) -> Option<u32> {
        let &(raw, _) = self.fn_consts.get(&v)?;
        Some(match (sz, signed) {
            (1, true) => (raw as u8 as i8 as i32) as u32,
            (1, false) => raw & 0xFF,
            (2, true) => (raw as u16 as i16 as i32) as u32,
            (2, false) => raw & 0xFFFF,
            _ => raw,
        })
    }

    fn alloc_dst_reg(&mut self, dst: ValueId, sz: u16, fallback: &'static str) -> DstTarget {
        self.reg.flush_pending_frees();
        if let Some(&r) = self.fn_val_regs.get(&dst) {
            return DstTarget {
                reg: r,
                reg_idx: None,
                needs_ram: false,
            };
        }
        if let Some(&r) = self.reg.direct_slot_regs.get(&dst) {
            return DstTarget {
                reg: r,
                reg_idx: None,
                needs_ram: false,
            };
        }
        if matches!(sz, 1 | 2 | 4) {
            if self.reg.local_rem.contains_key(&dst) {
                if let Some(reg_idx) = self.reg.alloc_reg_for_dst(dst) {
                    self.reg.fn_used_mask |= 1 << reg_idx;
                    return DstTarget {
                        reg: ARM_REG_POOL[reg_idx as usize],
                        reg_idx: Some(reg_idx),
                        needs_ram: false,
                    };
                }
                if let Some(victim_idx) = self.reg.pick_belady_victim(dst) {
                    let cur_fid = self.reg.cur_fid;
                    self.evict_reg_if_live(cur_fid, victim_idx as usize, None);
                    self.reg.fn_used_mask |= 1 << victim_idx;
                    return DstTarget {
                        reg: ARM_REG_POOL[victim_idx as usize],
                        reg_idx: Some(victim_idx),
                        needs_ram: false,
                    };
                }
            } else if self.reg.bb_uses.get(&dst).copied().unwrap_or(0) > 0
                && let Some(reg_idx) = self.reg.alloc_reg_for_dst(dst)
            {
                self.reg.fn_used_mask |= 1 << reg_idx;
                return DstTarget {
                    reg: ARM_REG_POOL[reg_idx as usize],
                    reg_idx: Some(reg_idx),
                    needs_ram: true,
                };
            }
        }
        if self.reg.r0_r1_intra_avail {
            let cur_fid = self.reg.cur_fid;
            if fallback == "r0" {
                self.evict_reg_if_live(cur_fid, ARM_R0_IDX, None);
            } else if fallback == "r1" {
                self.evict_reg_if_live(cur_fid, ARM_R1_IDX, None);
            }
        }
        DstTarget {
            reg: fallback,
            reg_idx: None,
            needs_ram: true,
        }
    }

    fn commit_dst_reg(&mut self, target: DstTarget, fid: u32, dst: ValueId, sz: u16, ext: ValExt) {
        if let Some(&r) = self.reg.direct_slot_regs.get(&dst) {
            self.reg.alias_to_fn_reg.insert(dst, r);
        }
        if target.needs_ram {
            let loc = self.val_loc(fid, dst);
            self.emit_store_reg(target.reg, loc, sz);
        }
        if let Some(reg_idx) = target.reg_idx {
            if let Some(prev) = self.reg.reg_owner[reg_idx as usize]
                && prev != dst
            {
                debug_assert!(
                    false,
                    "commit_dst_reg overwriting live reg_owner[{reg_idx}]={prev:?} with {dst:?}"
                );
                self.reg.val_to_reg.remove(&prev);
            }
            self.reg.reg_owner[reg_idx as usize] = Some(dst);
            self.reg.val_to_reg.insert(
                dst,
                CachedVal {
                    reg_idx,
                    sz,
                    in_ram: target.needs_ram,
                    ext,
                },
            );
        }
    }

    fn emit_store_val(&mut self, src_reg: &str, fid: u32, dst: ValueId, sz: u16) {
        self.emit_store_val_ext(src_reg, fid, dst, sz, ValExt::Unknown);
    }

    fn emit_store_val_ext(&mut self, src_reg: &str, fid: u32, dst: ValueId, sz: u16, ext: ValExt) {
        self.reg.flush_pending_frees();
        if let Some(&r) = self.fn_val_regs.get(&dst) {
            if r != src_reg {
                let _ = writeln!(self.asm, "    mov {r}, {src_reg}");
            }
            return;
        }
        if matches!(sz, 1 | 2 | 4)
            && self.reg.local_rem.contains_key(&dst)
            && let Some(reg_idx) = self.reg.alloc_reg()
        {
            self.reg.fn_used_mask |= 1 << reg_idx;
            let reg = ARM_REG_POOL[reg_idx as usize];
            if reg != src_reg {
                let _ = writeln!(self.asm, "    mov {reg}, {src_reg}");
            }
            self.reg.reg_owner[reg_idx as usize] = Some(dst);
            self.reg.val_to_reg.insert(
                dst,
                CachedVal {
                    reg_idx,
                    sz,
                    in_ram: false,
                    ext,
                },
            );
            return;
        }
        let loc = self.val_loc(fid, dst);
        self.emit_store_reg(src_reg, loc, sz);
        // Read-through cache for cross-block values that are also read later in this same block.
        if matches!(sz, 1 | 2 | 4)
            && self.reg.bb_uses.get(&dst).copied().unwrap_or(0) > 0
            && let Some(reg_idx) = self.reg.alloc_reg()
        {
            self.reg.fn_used_mask |= 1 << reg_idx;
            let reg = ARM_REG_POOL[reg_idx as usize];
            if reg != src_reg {
                let _ = writeln!(self.asm, "    mov {reg}, {src_reg}");
            }
            self.reg.reg_owner[reg_idx as usize] = Some(dst);
            self.reg.val_to_reg.insert(
                dst,
                CachedVal {
                    reg_idx,
                    sz,
                    in_ram: true,
                    ext,
                },
            );
        }
    }

    fn emit_call_fn(&mut self, caller_space: CodeSpace, target_fid: u32) {
        self.r12_global_base = None;
        let callee_space = self.layout.fn_code_space[target_fid as usize];
        let target = fn_label(self.program, target_fid);
        if caller_space == callee_space {
            let _ = writeln!(self.asm, "    bl {target}");
        } else {
            // Cross-space XIP <-> SRAM call (256 MiB apart > +/-16 MiB BL range).
            self.emit_mov_sym("r12", &target);
            let _ = writeln!(self.asm, "    orr r12, r12, #1");
            let _ = writeln!(self.asm, "    blx r12");
        }
    }

    fn emit_call_xip_helper(&mut self, caller_space: CodeSpace, helper: &str) {
        self.r12_global_base = None;
        if caller_space == CodeSpace::Xip {
            let _ = writeln!(self.asm, "    bl {helper}");
        } else {
            self.emit_mov_sym("r12", helper);
            let _ = writeln!(self.asm, "    orr r12, r12, #1");
            let _ = writeln!(self.asm, "    blx r12");
        }
    }

    fn emit_halt_branch(&mut self, caller_space: CodeSpace) {
        if caller_space == CodeSpace::Sram {
            let _ = writeln!(self.asm, "    b __aun_sram_halt");
        } else {
            let _ = writeln!(self.asm, "    b __aun_halt");
        }
    }

    fn emit_program(&mut self) -> Result<(), String> {
        let has_sram_code = self
            .layout
            .fn_code_space
            .iter()
            .enumerate()
            .any(|(i, &sp)| {
                sp == CodeSpace::Sram
                    && !self.program.functions[i].is_test
                    && !self.program.functions[i].blocks.is_empty()
            });

        let _ = writeln!(
            self.asm,
            "// Generated by aun-arm (Cortex-M33 / ARMv8-M Thumb-2)"
        );
        let _ = writeln!(self.asm, ".org 0x{:08X}", self.layout.xip_origin);

        // ARMv8-M vector table: 16 core vectors + 52 RP2350 NVIC IRQ slots = 68 words (272 bytes).
        let _ = writeln!(self.asm, "__aun_vectors:");
        let _ = writeln!(self.asm, "    .word 0x{:08X}", self.layout.stack_top);
        let _ = writeln!(self.asm, "    .word __aun_start | 1");
        for vec_idx in 2u32..68 {
            let vec_off = vec_idx * 4;
            if let Some(&fid) = self.layout.irq_vectors.get(&vec_off) {
                let lbl = fn_label(self.program, fid as u32);
                let _ = writeln!(self.asm, "    .word {lbl} | 1");
            } else if vec_idx < 16 {
                let _ = writeln!(self.asm, "    .word __aun_halt | 1");
            } else {
                let _ = writeln!(self.asm, "    .word __aun_default_isr | 1");
            }
        }

        // RP2350 PICOBIN IMAGE_DEF block (within first 4 KiB of Flash so BootROM recognizes
        // the image as a valid Secure ARM Cortex-M33 executable).
        let _ = writeln!(self.asm, "\n.align 4");
        let _ = writeln!(self.asm, "__aun_picobin_image_def:");
        let _ = writeln!(self.asm, "    .word 0xFFFFDED3");
        let _ = writeln!(self.asm, "    .word 0x10210142");
        let _ = writeln!(self.asm, "    .word 0x000001FF");
        let _ = writeln!(self.asm, "    .word 0x00000000");
        let _ = writeln!(self.asm, "    .word 0xAB123579");

        // Startup entry (__aun_start): copy SRAM code + RAM global inits, load r9 = frame_base,
        // call main, then halt.
        let _ = writeln!(self.asm, "\n.align 4");
        let _ = writeln!(self.asm, "__aun_start:");
        if has_sram_code {
            let copy_lp = self.fresh_lbl("sram_code_cp");
            let copy_dn = self.fresh_lbl("sram_code_dn");
            self.emit_mov_sym("r0", "__aun_sram_code_lma");
            self.emit_mov_sym("r1", "__aun_sram_code_vma");
            self.emit_mov_sym("r2", "__aun_sram_code_end");
            let _ = writeln!(self.asm, "{copy_lp}:");
            let _ = writeln!(self.asm, "    cmp r1, r2");
            let _ = writeln!(self.asm, "    bhs {copy_dn}");
            let _ = writeln!(self.asm, "    ldr r3, [r0, #0]");
            let _ = writeln!(self.asm, "    str r3, [r1, #0]");
            let _ = writeln!(self.asm, "    add r0, r0, #4");
            let _ = writeln!(self.asm, "    add r1, r1, #4");
            let _ = writeln!(self.asm, "    b {copy_lp}");
            let _ = writeln!(self.asm, "{copy_dn}:");
            let _ = writeln!(self.asm, "    dsb");
            let _ = writeln!(self.asm, "    isb");
        }

        // Zero-fill `.bss` (all allocated non-fixed RAM globals) before copying non-zero inits.
        if self.layout.ram_bss_end > self.layout.ram_start {
            let bss_lp = self.fresh_lbl("bss_zero_lp");
            let bss_dn = self.fresh_lbl("bss_zero_dn");
            self.emit_mov32("r0", self.layout.ram_start);
            self.emit_mov32("r1", self.layout.ram_bss_end);
            self.emit_mov32("r2", 0);
            let _ = writeln!(self.asm, "{bss_lp}:");
            let _ = writeln!(self.asm, "    cmp r0, r1");
            let _ = writeln!(self.asm, "    bhs {bss_dn}");
            let _ = writeln!(self.asm, "    strb r2, [r0, #0]");
            let _ = writeln!(self.asm, "    add r0, r0, #1");
            let _ = writeln!(self.asm, "    b {bss_lp}");
            let _ = writeln!(self.asm, "{bss_dn}:");
        }

        // Copy non-zero RAM global initializers from Flash to SRAM.
        for (idx, (ram_addr, bytes)) in self.layout.ram_inits.clone().iter().enumerate() {
            let lp = self.fresh_lbl("ram_init_lp");
            let dn = self.fresh_lbl("ram_init_dn");
            self.emit_mov_sym("r0", &format!("__aun_init_{idx}"));
            self.emit_mov32("r1", *ram_addr);
            self.emit_mov32("r2", bytes.len() as u32);
            let _ = writeln!(self.asm, "{lp}:");
            let _ = writeln!(self.asm, "    cmp r2, #0");
            let _ = writeln!(self.asm, "    beq {dn}");
            let _ = writeln!(self.asm, "    ldrb r3, [r0, #0]");
            let _ = writeln!(self.asm, "    strb r3, [r1, #0]");
            let _ = writeln!(self.asm, "    add r0, r0, #1");
            let _ = writeln!(self.asm, "    add r1, r1, #1");
            let _ = writeln!(self.asm, "    sub r2, r2, #1");
            let _ = writeln!(self.asm, "    b {lp}");
            let _ = writeln!(self.asm, "{dn}:");
        }

        // Pin `r9` to the Uchiguri static state-frame base address.
        self.emit_mov32("r9", self.layout.frame_base);

        let entry_id = self
            .program
            .entry_fn
            .filter(|&id| {
                self.program
                    .functions
                    .get(id as usize)
                    .is_some_and(|f| !f.blocks.is_empty())
            })
            .or_else(|| {
                self.program
                    .functions
                    .iter()
                    .find(|f| f.name == "main" && !f.is_test && !f.blocks.is_empty())
                    .map(|f| f.id)
            });
        if let Some(eid) = entry_id {
            self.emit_call_fn(CodeSpace::Xip, eid);
        }

        let _ = writeln!(self.asm, "__aun_halt:");
        let _ = writeln!(self.asm, "    b __aun_halt");
        let _ = writeln!(self.asm, "__aun_default_isr:");
        let _ = writeln!(self.asm, "    bx lr");

        // Emit XIP Flash functions.
        for (idx, f) in self.program.functions.iter().enumerate() {
            if f.is_test || f.blocks.is_empty() || self.layout.fn_code_space[idx] != CodeSpace::Xip
            {
                continue;
            }
            self.emit_function(idx as u32)?;
        }

        // Emit SRAM-resident hot / ISR functions (VMA = SramCode, LMA = XipFlash).
        if has_sram_code {
            let sram_vma = self
                .layout
                .sram_code_range
                .map(|(s, _)| s)
                .unwrap_or(0x2000_0000);
            let _ = writeln!(self.asm, "\n.sram_code 0x{sram_vma:08X}");
            let _ = writeln!(self.asm, "__aun_sram_halt:");
            let _ = writeln!(self.asm, "    b __aun_sram_halt");
            for (idx, f) in self.program.functions.iter().enumerate() {
                if f.is_test
                    || f.blocks.is_empty()
                    || self.layout.fn_code_space[idx] != CodeSpace::Sram
                {
                    continue;
                }
                self.emit_function(idx as u32)?;
            }
            let _ = writeln!(self.asm, ".end_sram_code");
        }

        // Emit ROM const globals and RAM initializer tables in XIP Flash.
        let _ = writeln!(self.asm, "\n.align 4");
        for (idx, g) in self.program.globals.iter().enumerate() {
            if matches!(self.layout.global_locs.get(&idx), Some(GlobalLoc::Rom(_))) {
                let _ = writeln!(self.asm, ".align 4");
                let _ = writeln!(self.asm, "__aun_rom_g{idx}:");
                let sz = type_size(self.program, &g.ty).max(1) as usize;
                let mut raw = vec![0u8; sz];
                let n = g.init.len().min(sz);
                raw[..n].copy_from_slice(&g.init[..n]);
                self.emit_byte_table(&raw);
            }
        }
        if self.needs_div_fixed_s32 {
            self.needs_div_fixed_u32 = true;
            // Signed 64-by-32 fixed-point division: ((r0 as i64) << r2) / (r1 as i64) -> r0
            let _ = writeln!(
                self.asm,
                "\n.align 2\n\
                __aun_div_fixed_s32:\n\
                    push {{r6, lr}}\n\
                    eor r6, r0, r1\n\
                    cmp r0, #0\n\
                    bge __aun_div_s32_p0\n\
                    rsb r0, r0, #0\n\
                __aun_div_s32_p0:\n\
                    cmp r1, #0\n\
                    bge __aun_div_s32_p1\n\
                    rsb r1, r1, #0\n\
                __aun_div_s32_p1:\n\
                    bl __aun_div_fixed_u32\n\
                    cmp r6, #0\n\
                    bge __aun_div_s32_dn\n\
                    rsb r0, r0, #0\n\
                __aun_div_s32_dn:\n\
                    pop {{r6, pc}}"
            );
        }
        if self.needs_div_fixed_u32 {
            // Unsigned 64-by-32 fixed-point division: ((r0 as u64) << r2) / (r1 as u64) -> r0
            let _ = writeln!(
                self.asm,
                "\n.align 2\n\
                __aun_div_fixed_u32:\n\
                    push {{r4, r5, r6, lr}}\n\
                    movw r6, #32\n\
                    sub r6, r6, r2\n\
                    lsr r3, r0, r6\n\
                    lsl r0, r0, r2\n\
                    movw r4, #0\n\
                    movw r5, #64\n\
                __aun_div_u32_lp:\n\
                    lsr r6, r4, #31\n\
                    lsl r4, r4, #1\n\
                    lsr r2, r3, #31\n\
                    orr r4, r4, r2\n\
                    lsl r3, r3, #1\n\
                    lsr r2, r0, #31\n\
                    orr r3, r3, r2\n\
                    lsl r0, r0, #1\n\
                    cmp r6, #0\n\
                    bne __aun_div_u32_sub\n\
                    cmp r4, r1\n\
                    blo __aun_div_u32_ns\n\
                __aun_div_u32_sub:\n\
                    sub r4, r4, r1\n\
                    add r0, r0, #1\n\
                __aun_div_u32_ns:\n\
                    sub r5, r5, #1\n\
                    cmp r5, #0\n\
                    bne __aun_div_u32_lp\n\
                    pop {{r4, r5, r6, pc}}"
            );
        }

        for (idx, (_, bytes)) in self.layout.ram_inits.clone().iter().enumerate() {
            let _ = writeln!(self.asm, ".align 4");
            let _ = writeln!(self.asm, "__aun_init_{idx}:");
            self.emit_byte_table(bytes);
        }

        Ok(())
    }

    fn emit_byte_table(&mut self, bytes: &[u8]) {
        for chunk in bytes.chunks(16) {
            let _ = write!(self.asm, "    .byte ");
            for (i, b) in chunk.iter().enumerate() {
                if i > 0 {
                    let _ = write!(self.asm, ", ");
                }
                let _ = write!(self.asm, "0x{b:02X}");
            }
            let _ = writeln!(self.asm);
        }
    }

    fn emit_function(&mut self, fid: u32) -> Result<(), String> {
        let func = &self.program.functions[fid as usize];
        let is_isr = self.program.is_isr_root(func);
        let label = fn_label(self.program, fid);

        let mut phi_copies: PhiCopyMap = HashMap::new();
        let mut phi_vals: std::collections::HashSet<ValueId> = std::collections::HashSet::new();
        let mut total_uses: HashMap<ValueId, usize> = HashMap::new();
        let mut must_be_in_ram: std::collections::HashSet<ValueId> =
            std::collections::HashSet::new();

        let mut asm_clob_mask: u8 = 0;
        self.fn_proven_i16 = Self::compute_proven_i16(func);

        for blk in &func.blocks {
            for inst in &blk.insts {
                if let IrInst::Phi { dst, ty, incoming } = inst {
                    let sz = type_size(self.program, ty);
                    phi_vals.insert(*dst);
                    for &(pred, val) in incoming {
                        phi_vals.insert(val);
                        *total_uses.entry(val).or_default() += 1;
                        phi_copies
                            .entry((pred, blk.id))
                            .or_default()
                            .push((*dst, val, sz));
                    }
                    continue;
                }
                match inst {
                    IrInst::StateTransition {
                        machine_addr,
                        field_vals,
                        ..
                    } => {
                        must_be_in_ram.insert(*machine_addr);
                        for &(_, fv, _) in field_vals {
                            must_be_in_ram.insert(fv);
                        }
                    }
                    IrInst::StateDispatch {
                        dst,
                        machine_addr,
                        args,
                        ..
                    } => {
                        if let Some(d) = dst {
                            must_be_in_ram.insert(*d);
                        }
                        must_be_in_ram.insert(*machine_addr);
                        for &arg in args {
                            must_be_in_ram.insert(arg);
                        }
                    }
                    IrInst::InlineAsm {
                        inputs,
                        outputs,
                        dst,
                        clobbers,
                        ..
                    } => {
                        // Inputs can be read directly from callee-saved `fn_val_regs` (since
                        // `asm_clob_mask` excludes all asm-touched regs from `fn_val_regs`, #299).
                        // Only output address values stay in RAM so they survive the asm block.
                        for &(_, v, _) in outputs {
                            must_be_in_ram.insert(v);
                        }
                        if let Some(cs) = clobbers {
                            for r in inputs
                                .iter()
                                .map(|(r, _, _)| r.as_str())
                                .chain(outputs.iter().map(|(r, _, _)| r.as_str()))
                                .chain(dst.iter().map(|(r, _, _)| r.as_str()))
                                .chain(cs.iter().map(String::as_str))
                            {
                                if let Some(idx) = ARM_REG_POOL[..ARM_CALLEE_SAVED_COUNT]
                                    .iter()
                                    .position(|&p| p == r)
                                {
                                    asm_clob_mask |= 1 << idx;
                                }
                            }
                        } else {
                            asm_clob_mask = 0x7F;
                        }
                    }
                    _ => {}
                }
                inst.for_each_use(|v| *total_uses.entry(v).or_default() += 1);
            }
            match blk.term {
                Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } => {
                    *total_uses.entry(v).or_default() += 1;
                }
                Terminator::Return(None) | Terminator::Goto(_) | Terminator::Unreachable => {}
            }
        }

        // Emit body into a temporary buffer so we only push/pop pool registers actually used.
        let saved_asm = std::mem::take(&mut self.asm);
        self.reg.pool_len = if is_isr { 4 } else { ARM_CALLEE_SAVED_COUNT };
        self.reg.cb_pool_mask = 0;
        self.reg.fn_used_mask = 0;

        // Cross-block regalloc into callee-saved `r4..r8, r10..r11` (#270, #278),
        // plus caller-saved `r12` when the function is call-free, has no `r12`-clobbering asm,
        // and all Uchiguri frame slots fit within 12-bit `[r9, #0..4095]` (#289).
        let mut avail_cb_indices: Vec<usize> = (0..self.reg.pool_len)
            .filter(|&i| (asm_clob_mask & (1 << i)) == 0)
            .collect();
        let has_calls_or_r12_clobber = func.blocks.iter().any(|blk| {
            blk.insts.iter().any(|inst| match inst {
                IrInst::Call { .. }
                | IrInst::CallIndirect { .. }
                | IrInst::ExternCall { .. }
                | IrInst::StateTransition { .. }
                | IrInst::StateDispatch { .. } => true,
                IrInst::BinOp {
                    op: IrBinOp::Div,
                    ty: IrType::Fixed { base, frac_bits },
                    ..
                } if *frac_bits > 0 && base.byte_size() == 4 => true,
                IrInst::InlineAsm {
                    inputs,
                    outputs,
                    dst,
                    clobbers,
                    ..
                } => clobbers.as_ref().is_none_or(|cs| {
                    cs.iter()
                        .map(String::as_str)
                        .chain(inputs.iter().map(|(r, _, _)| r.as_str()))
                        .chain(outputs.iter().map(|(r, _, _)| r.as_str()))
                        .chain(dst.iter().map(|(r, _, _)| r.as_str()))
                        .any(|r| r == "r12")
                }),
                _ => false,
            })
        });
        let all_frame_in_r9 = if let Some(sp_sz) = self.layout.fn_sp_frame_size[fid as usize] {
            sp_sz <= 4095
        } else {
            self.layout
                .val_addrs
                .iter()
                .filter(|&(&(f, _), _)| f == fid)
                .all(|(_, &a)| self.frame_offset(a).is_some())
                && self.layout.slot_addrs[fid as usize]
                    .iter()
                    .all(|&a| self.frame_offset(a).is_some())
        };
        if !is_isr && !has_calls_or_r12_clobber && all_frame_in_r9 {
            avail_cb_indices.push(ARM_R12_IDX);
        }
        let max_cb_regs = avail_cb_indices.len() as u8;
        let mut fn_val_sizes: HashMap<ValueId, u16> = HashMap::new();
        for (&(v_fid, vid), &sz) in &self.layout.val_sizes {
            if v_fid == fid && !must_be_in_ram.contains(&vid) {
                fn_val_sizes.insert(vid, sz);
            }
        }
        let cb_alloc = aun_ir::regalloc::allocate_cross_block_regs(
            self.program,
            func,
            &fn_val_sizes,
            4,
            max_cb_regs,
        );
        self.r12_reserved_for_cb = false;
        self.fn_slot_regs.clear();
        for (sid, c) in cb_alloc.slot_regs {
            let pool_idx = avail_cb_indices[c as usize];
            if pool_idx == ARM_R12_IDX {
                self.r12_reserved_for_cb = true;
            }
            self.reg.cb_pool_mask |= 1 << pool_idx;
            self.reg.fn_used_mask |= 1 << pool_idx;
            self.fn_slot_regs.insert(sid, ARM_REG_POOL[pool_idx]);
        }
        self.fn_val_regs.clear();
        for (vid, c) in cb_alloc.val_regs {
            if !must_be_in_ram.contains(&vid) {
                let pool_idx = avail_cb_indices[c as usize];
                if pool_idx == ARM_R12_IDX {
                    self.r12_reserved_for_cb = true;
                }
                self.reg.cb_pool_mask |= 1 << pool_idx;
                self.reg.fn_used_mask |= 1 << pool_idx;
                self.fn_val_regs.insert(vid, ARM_REG_POOL[pool_idx]);
            }
        }
        self.fn_consts.clear();
        let mut fn_val_global: HashMap<ValueId, u32> = HashMap::new();
        for blk in &func.blocks {
            for inst in &blk.insts {
                match inst {
                    IrInst::AddrGlobal { dst, global } => {
                        fn_val_global.insert(*dst, *global);
                    }
                    IrInst::ConstInt { dst, val, ty } if !must_be_in_ram.contains(dst) => {
                        let sz = type_size(self.program, ty);
                        if matches!(sz, 1 | 2 | 4) {
                            let masked = (*val as u32)
                                & match sz {
                                    1 => 0xFF,
                                    2 => 0xFFFF,
                                    _ => 0xFFFF_FFFF,
                                };
                            self.fn_consts.insert(*dst, (masked, sz));
                        }
                    }
                    IrInst::ConstBool { dst, val } if !must_be_in_ram.contains(dst) => {
                        self.fn_consts.insert(*dst, (u32::from(*val), 1));
                    }
                    _ => {}
                }
            }
        }

        self.fn_val_ext = self.compute_fn_val_ext(func);
        let (mut bb_cb_live_masks, bb_activate_at) =
            self.compute_bb_cb_live_masks(func, &phi_copies);
        let fn_deferred_off_addrs =
            self.compute_fn_deferred_off_addrs(func, &must_be_in_ram, &mut bb_cb_live_masks);

        let emit_order = aun_ir::cfg::compute_bb_emit_order(func);
        for (pos, &bi) in emit_order.iter().enumerate() {
            let blk = &func.blocks[bi];
            let next_bb = emit_order.get(pos + 1).map(|&nbi| func.blocks[nbi].id);
            self.reg.reset_block();
            self.reg.cur_fid = fid;
            let bb_act = &bb_activate_at[bi];
            self.reg.set_bb_cb_masks(bb_cb_live_masks[bi], bb_act);
            self.r12_global_base = None;
            self.bb_ram_global_addrs.clear();
            if (self.reg.bb_cb_any_mask & (1 << ARM_R12_IDX)) == 0 {
                for inst in &blk.insts {
                    if let IrInst::AddrGlobal { global, .. } = inst
                        && let GlobalLoc::Ram(a) = self.layout.global_locs[&(*global as usize)]
                        && self.frame_offset(a).is_none()
                    {
                        self.bb_ram_global_addrs.push(a);
                    }
                }
                self.reg.r12_intra_avail = all_frame_in_r9 && self.bb_ram_global_addrs.len() < 2;
            }
            for (inst_i, inst) in blk.insts.iter().enumerate() {
                if matches!(inst, IrInst::Phi { .. }) {
                    continue;
                }
                inst.for_each_use(|v| {
                    *self.reg.bb_uses.entry(v).or_default() += 1;
                    self.reg.val_use_pos.entry(v).or_default().push(inst_i);
                });
            }
            let term_pos = blk.insts.len();
            match blk.term {
                Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } => {
                    *self.reg.bb_uses.entry(v).or_default() += 1;
                    self.reg.val_use_pos.entry(v).or_default().push(term_pos);
                }
                Terminator::Goto(target) => {
                    if let Some(copies) = phi_copies.get(&(blk.id, target)) {
                        for &(_, src_v, _) in copies {
                            *self.reg.bb_uses.entry(src_v).or_default() += 1;
                            self.reg
                                .val_use_pos
                                .entry(src_v)
                                .or_default()
                                .push(term_pos);
                        }
                    }
                }
                Terminator::Return(None) | Terminator::Unreachable => {}
            }
            for inst in &blk.insts {
                if matches!(inst, IrInst::Phi { .. }) {
                    continue;
                }
                if let Some(dst) = inst.dst() {
                    let sz = self.val_size(fid, dst);
                    let bb_u = self.reg.bb_uses.get(&dst).copied().unwrap_or(0);
                    let tot_u = total_uses.get(&dst).copied().unwrap_or(0);
                    if matches!(sz, 1 | 2 | 4)
                        && bb_u > 0
                        && bb_u == tot_u
                        && !phi_vals.contains(&dst)
                        && !must_be_in_ram.contains(&dst)
                    {
                        self.reg.local_rem.insert(dst, bb_u);
                    }
                }
            }

            // Fuse trailing comparison BinOp directly into `Terminator::Branch` (#265).
            let fused_cmp = aun_ir::regalloc::detect_fused_cmp_branch(blk, &total_uses);
            let emit_end = if fused_cmp.is_some() {
                blk.insts.len() - 1
            } else {
                blk.insts.len()
            };

            let blk_lbl = format!("{label}__bb{}", blk.id);
            let _ = writeln!(self.asm, "{blk_lbl}:");
            let mut deferred_off_addrs =
                self.compute_deferred_off_addrs(fid, &blk.insts[..emit_end], &total_uses);
            for (&dst_v, &(base_v, _)) in &deferred_off_addrs {
                if let Some(&tot_d) = total_uses.get(&dst_v)
                    && tot_d > 1
                    && let Some(rem) = self.reg.local_rem.get_mut(&base_v)
                {
                    *rem += tot_d - 1;
                }
                if let Some(dst_uses) = self.reg.val_use_pos.get(&dst_v).cloned() {
                    let base_uses = self.reg.val_use_pos.entry(base_v).or_default();
                    base_uses.extend(dst_uses);
                    base_uses.sort_unstable();
                }
            }
            for (&k, &v) in &fn_deferred_off_addrs {
                deferred_off_addrs.entry(k).or_insert(v);
            }
            let (sat_skip, sat_emit) = self.detect_sat_clamps(&blk.insts[..emit_end], &total_uses);
            let (le16_skip, le16_emit) = le16::detect_le16_loads(
                self.program,
                self.layout,
                fid,
                &blk.insts[..emit_end],
                &total_uses,
                &self.fn_consts,
                &self.fn_val_regs,
            );
            let mut shared_ptr_plan = self.compute_shared_ptr_clusters(
                fid,
                &blk.insts[..emit_end],
                &total_uses,
                &fn_val_global,
                &le16_skip,
                &le16_emit,
            );
            let mut active_clusters: HashMap<u32, (u8, usize)> = HashMap::new();
            let deferred_index_addrs = self.compute_deferred_index_addrs(
                fid,
                &blk.insts[..emit_end],
                &total_uses,
                &deferred_off_addrs,
            );
            // #610: Account for every deferred `IndexAddr` consumer in both `local_rem`
            // (so a base/index register is not freed after the first fused load/store and
            // reloaded from an unwritten scratch slot on the second) and `val_use_pos`.
            for (&dst_v, &(base_v, idx_v, _)) in &deferred_index_addrs {
                if let Some(&tot_d) = total_uses.get(&dst_v)
                    && tot_d > 1
                {
                    if let Some(rem) = self.reg.local_rem.get_mut(&base_v) {
                        *rem += tot_d - 1;
                    }
                    if let Some(rem) = self.reg.local_rem.get_mut(&idx_v) {
                        *rem += tot_d - 1;
                    }
                }
                if let Some(dst_uses) = self.reg.val_use_pos.get(&dst_v).cloned() {
                    for op_v in [base_v, idx_v] {
                        let uses = self.reg.val_use_pos.entry(op_v).or_default();
                        uses.extend(dst_uses.iter().copied());
                        uses.sort_unstable();
                    }
                }
            }
            let deferred_rsb_shifts =
                self.compute_deferred_rsb_shifts(fid, &blk.insts[..emit_end], &total_uses);
            let deferred_rhs_shifts = self.compute_deferred_rhs_shifts(
                fid,
                &blk.insts[..emit_end],
                &total_uses,
                &deferred_rsb_shifts,
            );
            for (&dst_v, &(lhs_v, _, _)) in
                deferred_rsb_shifts.iter().chain(deferred_rhs_shifts.iter())
            {
                if let Some(dst_uses) = self.reg.val_use_pos.get(&dst_v).cloned() {
                    let uses = self.reg.val_use_pos.entry(lhs_v).or_default();
                    uses.extend(dst_uses);
                    uses.sort_unstable();
                }
            }

            let (sel_cmp_skip, fused_sel_cmps) = self.init_bb_loop_reg_opts(
                func,
                blk,
                emit_end,
                fid,
                bb_cb_live_masks[bi],
                all_frame_in_r9,
                &total_uses,
                &phi_copies,
                &le16_skip,
                &sat_skip,
                &mut shared_ptr_plan,
                &deferred_off_addrs,
                &deferred_rsb_shifts,
                &deferred_rhs_shifts,
                &deferred_index_addrs,
                &sat_emit,
                &le16_emit,
            );

            let mut ii = 0usize;
            let mut act_cursor = 0usize;
            let mut prev_act_mask = 0u16;
            while ii < emit_end {
                if prev_act_mask != 0 {
                    for p in 0..10u8 {
                        if (prev_act_mask & (1u16 << p)) != 0 {
                            self.reg.free_reg(p);
                        }
                    }
                    prev_act_mask = 0;
                }
                self.reg.begin_inst(ii);
                while act_cursor < bb_act.len() && bb_act[act_cursor].0 <= ii {
                    let mask = bb_act[act_cursor].1;
                    act_cursor += 1;
                    debug_assert_eq!(self.reg.cluster_pin_mask & mask, 0);
                    self.reg.cb_pool_mask |= mask;
                    prev_act_mask |= mask;
                    for p in 0..10u8 {
                        if (mask & (1u16 << p)) != 0
                            && let Some(v) = self.reg.reg_owner[p as usize]
                            && self.reg.next_use_after(v, ii) != usize::MAX
                        {
                            self.evict_reg_if_live(fid, p as usize, None);
                        }
                    }
                }
                if le16_skip.contains(&ii)
                    || sat_skip.contains(&ii)
                    || sel_cmp_skip.contains(&ii)
                    || shared_ptr_plan.skip_insts.contains(&ii)
                {
                    ii += 1;
                    continue;
                }
                if self.try_emit_fused_select(fid, &blk.insts[ii], fused_sel_cmps.get(&ii)) {
                    ii += 1;
                    continue;
                }
                if let Some(&sc) = sat_emit.get(&ii) {
                    self.emit_sat_clamp(fid, sc);
                    ii += 1;
                    continue;
                }
                if let Some(&le) = le16_emit.get(&ii) {
                    if let Some(&(cid, disp)) = shared_ptr_plan.le16_ops.get(&ii)
                        && self.emit_shared_ptr_le16(
                            fid,
                            le,
                            cid,
                            disp,
                            &shared_ptr_plan,
                            &mut active_clusters,
                        )
                    {
                        ii += 1;
                        continue;
                    }
                    if let Some(off) = le.byte_offset {
                        let b_sz = self.val_size(fid, le.base);
                        let base_r = self.read_val_reg("r1", fid, le.base, b_sz, false);
                        let dst_t = self.alloc_dst_reg(le.dst, le.dst_sz, "r0");
                        let dr = dst_t.reg;
                        let mn = if le.signed { "ldrsh" } else { "ldrh" };
                        let _ = writeln!(self.asm, "    {mn} {dr}, [{base_r}, #{off}]");
                        let ext = if le.signed {
                            ValExt::SignExt16
                        } else {
                            ValExt::ZeroExt16
                        };
                        self.commit_dst_reg(dst_t, fid, le.dst, le.dst_sz, ext);
                        ii += 1;
                        continue;
                    }
                    let b_sz = self.val_size(fid, le.base);
                    let idx_sz = self.val_size(fid, le.index);
                    let base_r = self.read_val_reg("r1", fid, le.base, b_sz, false);
                    let idx_scr = self.pick_unpinned_scratch(&[base_r]);
                    let idx_r = self.read_val_reg(idx_scr, fid, le.index, idx_sz, false);
                    let dst_t = self.alloc_dst_reg(le.dst, le.dst_sz, "r0");
                    let dr = dst_t.reg;
                    let mn = if le.signed { "ldrsh" } else { "ldrh" };
                    let _ = writeln!(self.asm, "    {mn} {dr}, [{base_r}, {idx_r}]");
                    let ext = if le.signed {
                        ValExt::Full
                    } else {
                        ValExt::ZeroExt16
                    };
                    self.commit_dst_reg(dst_t, fid, le.dst, le.dst_sz, ext);
                    ii += 1;
                    continue;
                }
                if let Some(&(cid, disp)) = shared_ptr_plan.mem_ops.get(&ii)
                    && self.emit_shared_ptr_mem_op(
                        fid,
                        &blk.insts[ii],
                        cid,
                        disp,
                        &shared_ptr_plan,
                        &mut active_clusters,
                    )
                {
                    ii += 1;
                    continue;
                }
                // Zero-instruction alias when loading a callee-saved promoted `LocalSlot`
                // into a block-local SSA value, provided no intervening instruction clobbers
                // `fn_r` (via any slot or cross-block SSA value sharing `fn_r`) before `dst`'s
                // last use (#270, #272).
                if let IrInst::LoadLocal { dst, slot, ty } = &blk.insts[ii]
                    && let Some(&fn_r) = self.fn_slot_regs.get(slot)
                    && matches!(type_size(self.program, ty), 1 | 2 | 4)
                    && self.reg.local_rem.contains_key(dst)
                    && !self.fn_val_regs.contains_key(dst)
                    && aun_ir::regalloc::can_alias_load_local_to_fn_reg(
                        blk,
                        ii,
                        *dst,
                        *slot,
                        fn_r,
                        &self.fn_slot_regs,
                        &self.fn_val_regs,
                    )
                {
                    self.reg.alias_to_fn_reg.insert(*dst, fn_r);
                    ii += 1;
                    continue;
                }
                // Zero-instruction alias for same-width identity `Cast` (e.g. `i32 as u32`)
                // whose sole use is the immediately following instruction (#276).
                if ii + 1 < emit_end
                    && let IrInst::Cast {
                        dst,
                        val,
                        from_ty,
                        to_ty,
                    } = &blk.insts[ii]
                    && !matches!(from_ty, IrType::Fixed { .. })
                    && !matches!(to_ty, IrType::Fixed { .. })
                    && type_size(self.program, from_ty) == type_size(self.program, to_ty)
                    && matches!(type_size(self.program, to_ty), 1 | 2 | 4)
                    && total_uses.get(dst).copied().unwrap_or(0) == 1
                    && !self.fn_val_regs.contains_key(dst)
                    && blk.insts[ii + 1].uses_val(*dst)
                    && let Some(&fn_r) = self
                        .reg
                        .alias_to_fn_reg
                        .get(val)
                        .or_else(|| self.fn_val_regs.get(val))
                {
                    self.reg.alias_to_fn_reg.insert(*dst, fn_r);
                    ii += 1;
                    continue;
                }
                // Emit BB-wide fused `IndexAddr` + `LoadPtr`/`StorePtr` (#266, #279).
                match &blk.insts[ii] {
                    inst if inst.dst().is_some_and(|d| {
                        deferred_off_addrs.contains_key(&d)
                            || deferred_rsb_shifts.contains_key(&d)
                            || deferred_rhs_shifts.contains_key(&d)
                    }) =>
                    {
                        ii += 1;
                        continue;
                    }
                    IrInst::BinOp {
                        dst,
                        op:
                            op @ (IrBinOp::Add
                            | IrBinOp::Sub
                            | IrBinOp::BitAnd
                            | IrBinOp::BitOr
                            | IrBinOp::BitXor),
                        lhs,
                        rhs,
                        ..
                    } if deferred_rhs_shifts.contains_key(rhs)
                        || (*op != IrBinOp::Sub && deferred_rhs_shifts.contains_key(lhs)) =>
                    {
                        let (plain_v, sh_v) = if deferred_rhs_shifts.contains_key(rhs) {
                            (*lhs, *rhs)
                        } else {
                            (*rhs, *lhs)
                        };
                        let (src_x, sh_mn, k) = deferred_rhs_shifts[&sh_v];
                        let mn = match op {
                            IrBinOp::Add => "add",
                            IrBinOp::Sub => "sub",
                            IrBinOp::BitAnd => "and",
                            IrBinOp::BitOr => "orr",
                            _ => "eor",
                        };
                        let pr = self.read_val_reg("r0", fid, plain_v, 4, true);
                        let xr = self.read_val_reg("r1", fid, src_x, 4, true);
                        let dst_t = self.alloc_dst_reg(*dst, 4, "r0");
                        let dr = dst_t.reg;
                        let _ = writeln!(self.asm, "    {mn} {dr}, {pr}, {xr}, {sh_mn} #{k}");
                        self.commit_dst_reg(dst_t, fid, *dst, 4, ValExt::Full);
                        ii += 1;
                        continue;
                    }
                    IrInst::BinOp {
                        dst,
                        op: IrBinOp::Sub,
                        lhs,
                        rhs,
                        ..
                    } if deferred_rsb_shifts.contains_key(lhs) => {
                        let (src_x, sh_mn, k) = deferred_rsb_shifts[lhs];
                        let yr = self.read_val_reg("r0", fid, *rhs, 4, true);
                        let xr = self.read_val_reg("r1", fid, src_x, 4, true);
                        let dst_t = self.alloc_dst_reg(*dst, 4, "r0");
                        let dr = dst_t.reg;
                        let _ = writeln!(self.asm, "    rsb {dr}, {yr}, {xr}, {sh_mn} #{k}");
                        self.commit_dst_reg(dst_t, fid, *dst, 4, ValExt::Full);
                        ii += 1;
                        continue;
                    }
                    IrInst::LoadPtr { dst, addr, ty, .. }
                        if deferred_off_addrs.contains_key(addr) =>
                    {
                        let (base, off) = deferred_off_addrs[addr];
                        let sz = type_size(self.program, ty);
                        let signed = is_signed_ty(ty);
                        let base_r = self.read_val_reg("r1", fid, base, 4, false);
                        let dst_t = self.alloc_dst_reg(*dst, sz, "r0");
                        let dr = dst_t.reg;
                        let mn = match (sz, signed) {
                            (1, true) => "ldrsb",
                            (1, false) => "ldrb",
                            (2, true) => "ldrsh",
                            (2, false) => "ldrh",
                            _ => "ldr",
                        };
                        let _ = writeln!(self.asm, "    {mn} {dr}, [{base_r}, #{off}]");
                        self.commit_dst_reg(dst_t, fid, *dst, sz, ValExt::from_load(sz, signed));
                        ii += 1;
                        continue;
                    }
                    IrInst::StorePtr { addr, val, ty, .. }
                        if deferred_off_addrs.contains_key(addr) =>
                    {
                        let (base, off) = deferred_off_addrs[addr];
                        let sz = type_size(self.program, ty);
                        let base_r = self.read_val_reg("r1", fid, base, 4, false);
                        let val_r = self.read_val_reg_raw("r0", fid, *val, sz);
                        let mn = match sz {
                            1 => "strb",
                            2 => "strh",
                            _ => "str",
                        };
                        let _ = writeln!(self.asm, "    {mn} {val_r}, [{base_r}, #{off}]");
                        ii += 1;
                        continue;
                    }
                    IrInst::IndexAddr { dst, .. } if deferred_index_addrs.contains_key(dst) => {
                        ii += 1;
                        continue;
                    }
                    IrInst::LoadPtr { dst, addr, ty, .. }
                        if deferred_index_addrs.contains_key(addr) =>
                    {
                        let (base, index, shift) = deferred_index_addrs[addr];
                        let sz = type_size(self.program, ty);
                        let signed = is_signed_ty(ty);
                        let b_sz = self.val_size(fid, base);
                        let idx_sz = self.val_size(fid, index);
                        let base_r = self.read_val_reg("r1", fid, base, b_sz, false);
                        let idx_r = self.read_val_reg("r0", fid, index, idx_sz, false);
                        let dst_t = self.alloc_dst_reg(*dst, sz, "r0");
                        let dr = dst_t.reg;
                        let mn = match (sz, signed) {
                            (1, true) => "ldrsb",
                            (1, false) => "ldrb",
                            (2, true) => "ldrsh",
                            (2, false) => "ldrh",
                            _ => "ldr",
                        };
                        if shift == 0 {
                            let _ = writeln!(self.asm, "    {mn} {dr}, [{base_r}, {idx_r}]");
                        } else {
                            let _ = writeln!(
                                self.asm,
                                "    {mn} {dr}, [{base_r}, {idx_r}, lsl #{shift}]"
                            );
                        }
                        self.commit_dst_reg(dst_t, fid, *dst, sz, ValExt::from_load(sz, signed));
                        ii += 1;
                        continue;
                    }
                    IrInst::StorePtr { addr, val, ty, .. }
                        if deferred_index_addrs.contains_key(addr) =>
                    {
                        let (base, index, shift) = deferred_index_addrs[addr];
                        let sz = type_size(self.program, ty);
                        let b_sz = self.val_size(fid, base);
                        let idx_sz = self.val_size(fid, index);
                        let val_r = self.read_val_reg_raw("r0", fid, *val, sz);
                        let base_r = self.read_val_reg("r1", fid, base, b_sz, false);
                        let idx_scratch = self.pick_unpinned_scratch(&[val_r, base_r]);
                        let idx_r = self.read_val_reg(idx_scratch, fid, index, idx_sz, false);
                        let mn = match sz {
                            1 => "strb",
                            2 => "strh",
                            _ => "str",
                        };
                        if shift == 0 {
                            let _ = writeln!(self.asm, "    {mn} {val_r}, [{base_r}, {idx_r}]");
                        } else {
                            let _ = writeln!(
                                self.asm,
                                "    {mn} {val_r}, [{base_r}, {idx_r}, lsl #{shift}]"
                            );
                        }
                        ii += 1;
                        continue;
                    }
                    _ => {}
                }
                self.emit_inst(fid, &blk.insts[ii])?;
                ii += 1;
            }
            for &(_, mask) in &bb_act[act_cursor..] {
                self.reg.cb_pool_mask |= mask;
            }
            self.flush_r0_r1_before_term(fid);
            self.emit_term(
                fid,
                blk.id,
                blk.insts.len(),
                next_bb,
                &label,
                &blk.term,
                &phi_copies,
                fused_cmp,
            );
        }

        let body = std::mem::replace(&mut self.asm, saved_asm);
        let _ = writeln!(self.asm, "\n.align 2");
        let sp_frame = self.layout.fn_sp_frame_size[fid as usize];
        let (lo, hi) = if sp_frame.is_some() {
            (0, 0)
        } else {
            let (mut lo, mut hi) = (u32::MAX, 0u32);
            for (&(f, vid), &addr) in &self.layout.val_addrs {
                if f == fid
                    && let Some(off) = self.frame_offset(addr)
                {
                    let sz = u32::from(self.layout.val_sizes.get(&(f, vid)).copied().unwrap_or(4));
                    lo = lo.min(off);
                    hi = hi.max(off.saturating_add(sz));
                }
            }
            if lo <= hi { (lo, hi) } else { (0, 0) }
        };
        let rt = if func.ret_ty == IrType::Unit {
            " [ret: none]"
        } else if self.program.type_size(&func.ret_ty) <= 4 {
            " [ret: r0]"
        } else {
            ""
        };
        let _ = writeln!(self.asm, "// fn {}{rt} [r9_vals: {lo}..{hi}]", func.name);
        let _ = writeln!(self.asm, "{label}:");
        if is_isr {
            // Hardware already stacked r0-r3, r12, lr, pc, xpsr; preserve r4-r7, r9, lr (EXC_RETURN),
            // plus any high callee-saved registers (`r8`, `r10`, `r11`) clobbered by inline asm (#536),
            // and ensure `r9` holds the Uchiguri state-frame base.
            let mut push_regs: Vec<&str> = vec!["r4", "r5", "r6", "r7"];
            if (self.reg.fn_used_mask & (1 << 4)) != 0 {
                push_regs.push("r8");
            }
            push_regs.push("r9");
            if (self.reg.fn_used_mask & (1 << 5)) != 0 {
                push_regs.push("r10");
            }
            if (self.reg.fn_used_mask & (1 << 6)) != 0 {
                push_regs.push("r11");
            }
            let mut pop_regs = push_regs.clone();
            push_regs.push("lr");
            pop_regs.push("pc");
            let push_str = push_regs.join(", ");
            let pop_str = pop_regs.join(", ");
            let _ = writeln!(self.asm, "    push {{{push_str}}}");
            self.emit_mov32("r9", self.layout.frame_base);
            let epilogue = format!("    pop {{{pop_str}}}");
            self.asm
                .push_str(&body.replace("    __AUN_FN_RET__", &epilogue));
        } else {
            let mut push_regs: Vec<&str> = Vec::new();
            for (i, &r) in ARM_REG_POOL[..ARM_CALLEE_SAVED_COUNT].iter().enumerate() {
                if (self.reg.fn_used_mask & (1 << i)) != 0 {
                    push_regs.push(r);
                }
            }
            let mut pop_regs = push_regs.clone();
            push_regs.push("lr");
            pop_regs.push("pc");
            let push_str = push_regs.join(", ");
            let pop_str = pop_regs.join(", ");
            let _ = writeln!(self.asm, "    push {{{push_str}}}");
            let sp_frame_sz = sp_frame.unwrap_or(0);
            if sp_frame_sz > 0 {
                self.emit_sp_sub(sp_frame_sz);
            }
            // Initialize scalar parameters into their promoted callee-saved registers or local slots.
            let reg_params = self.reg_param_count(fid);
            const ARG_REGS: [&str; 4] = ["r0", "r1", "r2", "r3"];
            for (i, &areg) in ARG_REGS.iter().enumerate().take(reg_params) {
                let sid = i as SlotId;
                let ty = &func.locals[i].ty;
                let p_sz = type_size(self.program, ty);
                if let Some(&r) = self.fn_slot_regs.get(&sid) {
                    let mn = if matches!(ty, IrType::Int(_) | IrType::Bool) {
                        match (p_sz, is_signed_ty(ty)) {
                            (1, false) => "uxtb",
                            (1, true) => "sxtb",
                            (2, false) => "uxth",
                            (2, true) => "sxth",
                            _ => "mov",
                        }
                    } else {
                        "mov"
                    };
                    let _ = writeln!(self.asm, "    {mn} {r}, {areg}");
                } else {
                    let p_loc = self.slot_loc(fid, sid);
                    self.emit_store_reg(areg, p_loc, p_sz);
                }
            }
            if sp_frame.is_some() {
                let pushed_bytes = (push_regs.len() as u32) * 4;
                let (_, stack_args) = crate::layout::reentrant_stack_args(self.program, fid);
                for (i, arg_off, p_sz) in stack_args {
                    let sid = i as SlotId;
                    let incoming = MemLoc::Sp(sp_frame_sz + pushed_bytes + arg_off);
                    if let Some(&r) = self.fn_slot_regs.get(&sid) {
                        self.emit_load_reg(r, incoming, p_sz, is_signed_ty(&func.locals[i].ty));
                    } else {
                        let p_loc = self.slot_loc(fid, sid);
                        self.emit_copy_bytes(p_loc, incoming, p_sz);
                    }
                }
            } else {
                for i in reg_params..func.param_count {
                    let sid = i as SlotId;
                    if let Some(&r) = self.fn_slot_regs.get(&sid) {
                        let p_sz = type_size(self.program, &func.locals[i].ty);
                        let p_loc = self.slot_loc(fid, sid);
                        self.emit_load_reg(r, p_loc, p_sz, is_signed_ty(&func.locals[i].ty));
                    }
                }
            }
            let epilogue = self.format_fn_epilogue(sp_frame_sz, &pop_str);
            self.asm
                .push_str(&body.replace("    __AUN_FN_RET__", &epilogue));
        }
        Ok(())
    }

    fn emit_phi_edge(&mut self, fid: u32, pred: BlockId, succ: BlockId, phi_copies: &PhiCopyMap) {
        let Some(copies) = phi_copies.get(&(pred, succ)) else {
            return;
        };
        // Parallel copy lowering (#270):
        // 1. Write all `* -> RAM` destinations first.
        // 2. Execute `Reg -> Reg` copies as a parallel move (breaking cycles via `r0`).
        // 3. Load all `RAM -> Reg` destinations last.
        let mut reg_to_reg: Vec<(&'static str, &'static str)> = Vec::new();
        let mut ram_to_reg: Vec<(&'static str, MemLoc, u16)> = Vec::new();
        let mut const_to_reg: Vec<(&'static str, u32)> = Vec::new();
        for &(dst_v, src_v, sz) in copies {
            let dst_reg = self.fn_val_regs.get(&dst_v).copied();
            if let Some(&(c, _)) = self.fn_consts.get(&src_v) {
                match dst_reg {
                    None => {
                        let d_loc = self.val_loc(fid, dst_v);
                        self.emit_mov32("r0", c);
                        self.emit_store_reg("r0", d_loc, sz);
                    }
                    Some(dr) => const_to_reg.push((dr, c)),
                }
                continue;
            }
            let src_reg = self
                .reg
                .val_to_reg
                .get(&src_v)
                .map(|c| ARM_REG_POOL[c.reg_idx as usize])
                .or_else(|| self.reg.alias_to_fn_reg.get(&src_v).copied())
                .or_else(|| self.fn_val_regs.get(&src_v).copied());
            match (dst_reg, src_reg) {
                (None, None) => {
                    let d_loc = self.val_loc(fid, dst_v);
                    let s_loc = self.val_loc(fid, src_v);
                    self.emit_copy_bytes(d_loc, s_loc, sz);
                }
                (None, Some(sr)) => {
                    let d_loc = self.val_loc(fid, dst_v);
                    self.emit_store_reg(sr, d_loc, sz);
                }
                (Some(dr), Some(sr)) => {
                    if dr != sr {
                        reg_to_reg.push((dr, sr));
                    }
                }
                (Some(dr), None) => {
                    let s_loc = self.val_loc(fid, src_v);
                    ram_to_reg.push((dr, s_loc, sz));
                }
            }
        }
        while !reg_to_reg.is_empty() {
            if let Some(pos) = reg_to_reg
                .iter()
                .position(|&(dr, _)| !reg_to_reg.iter().any(|&(_, sr)| sr == dr))
            {
                let (dr, sr) = reg_to_reg.swap_remove(pos);
                let _ = writeln!(self.asm, "    mov {dr}, {sr}");
            } else {
                let (_, sr) = reg_to_reg[0];
                let _ = writeln!(self.asm, "    mov r0, {sr}");
                for entry in &mut reg_to_reg {
                    if entry.1 == sr {
                        entry.1 = "r0";
                    }
                }
            }
        }
        for (dr, s_addr, sz) in ram_to_reg {
            self.emit_load_reg(dr, s_addr, sz, false);
        }
        for (dr, c) in const_to_reg {
            self.emit_mov32(dr, c);
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[allow(clippy::too_many_arguments)]
    fn emit_term(
        &mut self,
        fid: u32,
        cur_bb: BlockId,
        term_pos: usize,
        next_bb: Option<BlockId>,
        fn_lbl: &str,
        term: &Terminator,
        phi_copies: &PhiCopyMap,
        fused_cmp: Option<(IrBinOp, &IrType, ValueId, ValueId)>,
    ) {
        self.reg.begin_inst(term_pos);
        match term {
            Terminator::Goto(target) => {
                self.emit_phi_edge(fid, cur_bb, *target, phi_copies);
                if next_bb != Some(*target) {
                    let _ = writeln!(self.asm, "    b {fn_lbl}__bb{target}");
                }
            }
            Terminator::Branch {
                cond,
                then_bb,
                else_bb,
            } => {
                let (br_true, br_false) = if let Some((op, ty, lhs, rhs)) = fused_cmp {
                    let signed = is_signed_ty(ty);
                    let l_sz = self.val_size(fid, lhs);
                    let eff_op = if let Some(rc) = self
                        .const_val_ext(rhs, l_sz, signed)
                        .filter(|&c| crate::asm::encode_thumb_mod_imm(c).is_some())
                    {
                        let lr = self.read_val_reg("r0", fid, lhs, l_sz, signed);
                        let _ = writeln!(self.asm, "    cmp {lr}, #{rc}");
                        op
                    } else if let Some(lc) = self
                        .const_val_ext(lhs, l_sz, signed)
                        .filter(|&c| crate::asm::encode_thumb_mod_imm(c).is_some())
                    {
                        let rr = self.read_val_reg("r0", fid, rhs, l_sz, signed);
                        let _ = writeln!(self.asm, "    cmp {rr}, #{lc}");
                        match op {
                            IrBinOp::Lt => IrBinOp::Gt,
                            IrBinOp::Le => IrBinOp::Ge,
                            IrBinOp::Gt => IrBinOp::Lt,
                            IrBinOp::Ge => IrBinOp::Le,
                            other => other,
                        }
                    } else {
                        let lr = self.read_val_reg("r0", fid, lhs, l_sz, signed);
                        let rr = self.read_val_reg("r1", fid, rhs, l_sz, signed);
                        let _ = writeln!(self.asm, "    cmp {lr}, {rr}");
                        op
                    };
                    match (eff_op, signed) {
                        (IrBinOp::Eq, _) => ("beq", "bne"),
                        (IrBinOp::Ne, _) => ("bne", "beq"),
                        (IrBinOp::Lt, false) => ("blo", "bhs"),
                        (IrBinOp::Le, false) => ("bls", "bhi"),
                        (IrBinOp::Gt, false) => ("bhi", "bls"),
                        (IrBinOp::Ge, false) => ("bhs", "blo"),
                        (IrBinOp::Lt, true) => ("blt", "bge"),
                        (IrBinOp::Le, true) => ("ble", "bgt"),
                        (IrBinOp::Gt, true) => ("bgt", "ble"),
                        (IrBinOp::Ge, true) => ("bge", "blt"),
                        _ => unreachable!(),
                    }
                } else {
                    let cr = self.read_val_reg("r0", fid, *cond, 1, false);
                    let _ = writeln!(self.asm, "    cmp {cr}, #0");
                    ("bne", "beq")
                };
                let has_then_phi = phi_copies
                    .get(&(cur_bb, *then_bb))
                    .is_some_and(|v| !v.is_empty());
                let has_else_phi = phi_copies
                    .get(&(cur_bb, *else_bb))
                    .is_some_and(|v| !v.is_empty());

                if !has_then_phi && !has_else_phi {
                    if next_bb == Some(*then_bb) {
                        let _ = writeln!(self.asm, "    {br_false} {fn_lbl}__bb{else_bb}");
                    } else if next_bb == Some(*else_bb) {
                        let _ = writeln!(self.asm, "    {br_true} {fn_lbl}__bb{then_bb}");
                    } else if *then_bb == cur_bb && *else_bb != cur_bb {
                        // Tight self-loop (#339): keep the hot back-edge as a single conditional
                        // branch (`bne __bb5; b __bb4`) instead of branching on exit and falling
                        // through to an unconditional back-edge (`beq __bb4; b __bb5`).
                        let _ = writeln!(self.asm, "    {br_true} {fn_lbl}__bb{then_bb}");
                        let _ = writeln!(self.asm, "    b {fn_lbl}__bb{else_bb}");
                    } else {
                        let _ = writeln!(self.asm, "    {br_false} {fn_lbl}__bb{else_bb}");
                        let _ = writeln!(self.asm, "    b {fn_lbl}__bb{then_bb}");
                    }
                } else if !has_else_phi {
                    let _ = writeln!(self.asm, "    {br_false} {fn_lbl}__bb{else_bb}");
                    self.emit_phi_edge(fid, cur_bb, *then_bb, phi_copies);
                    if next_bb != Some(*then_bb) {
                        let _ = writeln!(self.asm, "    b {fn_lbl}__bb{then_bb}");
                    }
                } else if !has_then_phi && next_bb == Some(*else_bb) {
                    let _ = writeln!(self.asm, "    {br_true} {fn_lbl}__bb{then_bb}");
                    self.emit_phi_edge(fid, cur_bb, *else_bb, phi_copies);
                } else {
                    let else_tramp = self.fresh_lbl("br_else");
                    let _ = writeln!(self.asm, "    {br_false} {else_tramp}");
                    self.emit_phi_edge(fid, cur_bb, *then_bb, phi_copies);
                    let _ = writeln!(self.asm, "    b {fn_lbl}__bb{then_bb}");
                    let _ = writeln!(self.asm, "{else_tramp}:");
                    self.emit_phi_edge(fid, cur_bb, *else_bb, phi_copies);
                    if next_bb != Some(*else_bb) {
                        let _ = writeln!(self.asm, "    b {fn_lbl}__bb{else_bb}");
                    }
                }
            }
            Terminator::Return(val) => {
                if let Some(v) = val {
                    let sz = self.val_size(fid, *v);
                    if sz == 1 || sz == 2 || sz == 4 {
                        self.emit_load_val("r0", fid, *v, sz, false);
                    } else if sz > 0 {
                        let loc = self.val_loc(fid, *v);
                        let ret_buf = MemLoc::Abs(self.layout.fn_ret_buf[fid as usize]);
                        self.emit_copy_bytes(ret_buf, loc, sz);
                    }
                }
                let _ = writeln!(self.asm, "    __AUN_FN_RET__");
            }
            Terminator::Unreachable => {
                let caller_space = self.layout.fn_code_space[fid as usize];
                self.emit_halt_branch(caller_space);
            }
        }
    }

    fn emit_inst(&mut self, fid: u32, inst: &IrInst) -> Result<(), String> {
        let caller_space = self.layout.fn_code_space[fid as usize];
        match inst {
            IrInst::Phi { .. } => {}
            IrInst::ConstInt { dst, val, ty } => {
                if self.fn_consts.contains_key(dst) {
                    return Ok(());
                }
                let sz = type_size(self.program, ty);
                let masked = (*val as u32)
                    & match sz {
                        1 => 0xFF,
                        2 => 0xFFFF,
                        _ => 0xFFFF_FFFF,
                    };
                let dst_t = self.alloc_dst_reg(*dst, sz, "r0");
                self.emit_mov32(dst_t.reg, masked);
                self.commit_dst_reg(dst_t, fid, *dst, sz, ValExt::from_const_u32(masked, sz));
            }
            IrInst::ConstBool { dst, val } => {
                if self.fn_consts.contains_key(dst) {
                    return Ok(());
                }
                let dst_t = self.alloc_dst_reg(*dst, 1, "r0");
                self.emit_mov32(dst_t.reg, u32::from(*val));
                self.commit_dst_reg(dst_t, fid, *dst, 1, ValExt::ZeroExt8);
            }
            IrInst::FixedInt {
                dst,
                val,
                base,
                frac_bits,
            } => {
                let sz = base.byte_size();
                let v_sz = self.val_size(fid, *val);
                let vr = self.read_val_reg("r0", fid, *val, v_sz, base.is_signed());
                let dst_t = self.alloc_dst_reg(*dst, sz, "r0");
                let dr = dst_t.reg;
                if *frac_bits > 0 {
                    let _ = writeln!(self.asm, "    lsl {dr}, {vr}, #{frac_bits}");
                } else if dr != vr {
                    let _ = writeln!(self.asm, "    mov {dr}, {vr}");
                }
                let ext = if sz >= 4 {
                    ValExt::Full
                } else {
                    ValExt::Unknown
                };
                self.commit_dst_reg(dst_t, fid, *dst, sz, ext);
            }
            IrInst::LoadLocal { dst, slot, ty } => {
                let sz = type_size(self.program, ty);
                if matches!(sz, 1 | 2 | 4)
                    && let Some(&fn_r) = self.fn_slot_regs.get(slot)
                {
                    let dst_t = self.alloc_dst_reg(*dst, sz, fn_r);
                    let dr = dst_t.reg;
                    if dr != fn_r {
                        let _ = writeln!(self.asm, "    mov {dr}, {fn_r}");
                    }
                    let ext = if sz >= 4 {
                        ValExt::Full
                    } else {
                        ValExt::Unknown
                    };
                    self.commit_dst_reg(dst_t, fid, *dst, sz, ext);
                    return Ok(());
                }
                let s = self.slot_loc(fid, *slot);
                if matches!(sz, 1 | 2 | 4) {
                    let signed = is_signed_ty(ty);
                    let dst_t = self.alloc_dst_reg(*dst, sz, "r0");
                    self.emit_load_reg(dst_t.reg, s, sz, signed);
                    self.commit_dst_reg(dst_t, fid, *dst, sz, ValExt::from_load(sz, signed));
                } else {
                    let d = self.val_loc(fid, *dst);
                    self.emit_copy_bytes(d, s, sz);
                }
            }
            IrInst::StoreLocal { slot, val, ty } => {
                let sz = type_size(self.program, ty);
                if matches!(sz, 1 | 2 | 4)
                    && let Some(&fn_r) = self.fn_slot_regs.get(slot)
                {
                    let vr = self.read_val_reg_raw("r0", fid, *val, sz);
                    if vr != fn_r {
                        let _ = writeln!(self.asm, "    mov {fn_r}, {vr}");
                    }
                    return Ok(());
                }
                let d = self.slot_loc(fid, *slot);
                if matches!(sz, 1 | 2 | 4) {
                    let vr = self.read_val_reg_raw("r0", fid, *val, sz);
                    self.emit_store_reg(vr, d, sz);
                } else {
                    let s = self.val_loc(fid, *val);
                    self.emit_copy_bytes(d, s, sz);
                }
            }
            IrInst::AddrLocal { dst, slot } => {
                let loc = self.slot_loc(fid, *slot);
                let dst_t = self.alloc_dst_reg(*dst, 4, "r0");
                self.emit_addr_loc(dst_t.reg, loc);
                self.commit_dst_reg(dst_t, fid, *dst, 4, ValExt::Full);
            }
            IrInst::AddrGlobal { dst, global } => {
                let dst_t = self.alloc_dst_reg(*dst, 4, "r0");
                let dr = dst_t.reg;
                match self.layout.global_locs[&(*global as usize)] {
                    GlobalLoc::Ram(a) => {
                        if let Some(off) = self.frame_offset(a) {
                            if off == 0 {
                                let _ = writeln!(self.asm, "    mov {dr}, r9");
                            } else {
                                let _ = writeln!(self.asm, "    add {dr}, r9, #{off}");
                            }
                        } else if let Some(base) = self.r12_global_base
                            && a.abs_diff(base) <= 4095
                        {
                            if a == base {
                                let _ = writeln!(self.asm, "    mov {dr}, r12");
                            } else if a > base {
                                let _ = writeln!(self.asm, "    add {dr}, r12, #{}", a - base);
                            } else {
                                let _ = writeln!(self.asm, "    sub {dr}, r12, #{}", base - a);
                            }
                        } else {
                            self.emit_mov32(dr, a);
                            let nearby = self
                                .bb_ram_global_addrs
                                .iter()
                                .filter(|&&b| a.abs_diff(b) <= 4095)
                                .count();
                            if nearby >= 2 {
                                let _ = writeln!(self.asm, "    mov r12, {dr}");
                                self.r12_global_base = Some(a);
                            }
                        }
                    }
                    GlobalLoc::Rom(gid) => self.emit_mov_sym(dr, &format!("__aun_rom_g{gid}")),
                }
                self.commit_dst_reg(dst_t, fid, *dst, 4, ValExt::Full);
            }
            IrInst::AddrFn { dst, target } => {
                let dst_t = self.alloc_dst_reg(*dst, 4, "r0");
                let dr = dst_t.reg;
                match target {
                    aun_ir::IrFnTarget::Fn(target_fid) => {
                        let sym = fn_label(self.program, *target_fid);
                        let _ = writeln!(self.asm, "    movw {dr}, #:lower16:{sym} | 1");
                        let _ = writeln!(self.asm, "    movt {dr}, #:upper16:{sym}");
                    }
                    aun_ir::IrFnTarget::Extern(eid) => {
                        let ext = &self.program.externs[*eid as usize];
                        if let Some(addr) = ext.fixed_addr {
                            self.emit_mov32(dr, addr | 1);
                        } else {
                            let _ = writeln!(self.asm, "    movw {dr}, #:lower16:{} | 1", ext.name);
                            let _ = writeln!(self.asm, "    movt {dr}, #:upper16:{}", ext.name);
                        }
                    }
                }
                self.commit_dst_reg(dst_t, fid, *dst, 4, ValExt::Full);
            }
            IrInst::FieldAddr {
                dst,
                base,
                byte_offset,
            } => {
                let b_sz = self.val_size(fid, *base);
                let base_r = self.read_val_reg("r0", fid, *base, b_sz, false);
                let dst_t = self.alloc_dst_reg(*dst, 4, "r0");
                let dr = dst_t.reg;
                if *byte_offset == 0 {
                    if dr != base_r {
                        let _ = writeln!(self.asm, "    mov {dr}, {base_r}");
                    }
                } else if *byte_offset <= 4095 {
                    let _ = writeln!(self.asm, "    add {dr}, {base_r}, #{byte_offset}");
                } else {
                    self.emit_mov32("r1", *byte_offset as u32);
                    let _ = writeln!(self.asm, "    add {dr}, {base_r}, r1");
                }
                self.commit_dst_reg(dst_t, fid, *dst, 4, ValExt::Full);
            }
            IrInst::IndexAddr {
                dst,
                base,
                index,
                elem_size,
                ..
            } => {
                let b_sz = self.val_size(fid, *base);
                let idx_sz = self.val_size(fid, *index);
                let base_r = self.read_val_reg("r0", fid, *base, b_sz, false);
                let idx_r = self.read_val_reg("r1", fid, *index, idx_sz, false);
                let dst_t = self.alloc_dst_reg(*dst, 4, "r0");
                let dr = dst_t.reg;
                if *elem_size == 1 {
                    let _ = writeln!(self.asm, "    add {dr}, {base_r}, {idx_r}");
                } else if elem_size.is_power_of_two() && *elem_size <= 16 {
                    let sh = elem_size.trailing_zeros();
                    let _ = writeln!(self.asm, "    lsl r1, {idx_r}, #{sh}");
                    let _ = writeln!(self.asm, "    add {dr}, {base_r}, r1");
                } else {
                    self.emit_mov32("r2", *elem_size as u32);
                    let _ = writeln!(self.asm, "    mul r1, {idx_r}, r2");
                    let _ = writeln!(self.asm, "    add {dr}, {base_r}, r1");
                }
                self.commit_dst_reg(dst_t, fid, *dst, 4, ValExt::Full);
            }
            IrInst::Select {
                dst,
                ty,
                cond,
                true_val,
                false_val,
            } => self.emit_select(fid, *dst, ty, *cond, *true_val, *false_val),
            IrInst::MakeSlice { dst, ptr, len, .. } => {
                let d = self.val_loc(fid, *dst);
                let l_sz = self.val_size(fid, *len);
                let pr = self.read_val_reg("r0", fid, *ptr, 4, false);
                self.emit_store_reg(pr, d, 4);
                let lr = self.read_val_reg("r0", fid, *len, l_sz, false);
                self.emit_store_reg(lr, d.offset(4), 4);
            }
            IrInst::SlicePtr { dst, slice, .. } => {
                let s = self.val_loc(fid, *slice);
                let dst_t = self.alloc_dst_reg(*dst, 4, "r0");
                self.emit_load_reg(dst_t.reg, s, 4, false);
                self.commit_dst_reg(dst_t, fid, *dst, 4, ValExt::Full);
            }
            IrInst::SliceLen { dst, slice, .. } => {
                let s = self.val_loc(fid, *slice);
                let d_sz = self.val_size(fid, *dst);
                let dst_t = self.alloc_dst_reg(*dst, d_sz, "r0");
                self.emit_load_reg(dst_t.reg, s.offset(4), d_sz, false);
                self.commit_dst_reg(dst_t, fid, *dst, d_sz, ValExt::from_load(d_sz, false));
            }
            IrInst::LoadPtr { dst, addr, ty, .. } => {
                // Cortex-M33 supports hardware unaligned LDR/LDRH, so 1/2/4B loads are direct.
                let sz = type_size(self.program, ty);
                let signed = is_signed_ty(ty);
                if sz == 1 || sz == 2 || sz == 4 {
                    let addr_r = self.read_val_reg("r1", fid, *addr, 4, false);
                    let dst_t = self.alloc_dst_reg(*dst, sz, "r0");
                    let dr = dst_t.reg;
                    let mn = match (sz, signed) {
                        (1, true) => "ldrsb",
                        (1, false) => "ldrb",
                        (2, true) => "ldrsh",
                        (2, false) => "ldrh",
                        _ => "ldr",
                    };
                    let _ = writeln!(self.asm, "    {mn} {dr}, [{addr_r}, #0]");
                    self.commit_dst_reg(dst_t, fid, *dst, sz, ValExt::from_load(sz, signed));
                } else {
                    self.flush_caller_saved_regs(fid);
                    self.emit_load_val("r1", fid, *addr, 4, false);
                    let d = self.val_loc(fid, *dst);
                    let lp = self.fresh_lbl("ldp_lp");
                    let dn = self.fresh_lbl("ldp_dn");
                    self.emit_addr_loc("r2", d);
                    self.emit_mov32("r3", sz as u32);
                    let _ = writeln!(self.asm, "{lp}:");
                    let _ = writeln!(self.asm, "    cmp r3, #0\n    beq {dn}");
                    let _ = writeln!(self.asm, "    ldrb r0, [r1, #0]\n    strb r0, [r2, #0]");
                    let _ = writeln!(
                        self.asm,
                        "    add r1, r1, #1\n    add r2, r2, #1\n    sub r3, r3, #1\n    b {lp}\n{dn}:"
                    );
                }
            }
            IrInst::StorePtr { addr, val, ty, .. } => {
                let sz = type_size(self.program, ty);
                if sz == 1 || sz == 2 || sz == 4 {
                    let addr_r = self.read_val_reg("r1", fid, *addr, 4, false);
                    let val_r = self.read_val_reg_raw("r0", fid, *val, sz);
                    let mn = match sz {
                        1 => "strb",
                        2 => "strh",
                        _ => "str",
                    };
                    let _ = writeln!(self.asm, "    {mn} {val_r}, [{addr_r}, #0]");
                } else {
                    self.flush_caller_saved_regs(fid);
                    self.emit_load_val("r1", fid, *addr, 4, false);
                    let v = self.val_loc(fid, *val);
                    let lp = self.fresh_lbl("stp_lp");
                    let dn = self.fresh_lbl("stp_dn");
                    self.emit_addr_loc("r2", v);
                    self.emit_mov32("r3", sz as u32);
                    let _ = writeln!(self.asm, "{lp}:");
                    let _ = writeln!(self.asm, "    cmp r3, #0\n    beq {dn}");
                    let _ = writeln!(self.asm, "    ldrb r0, [r2, #0]\n    strb r0, [r1, #0]");
                    let _ = writeln!(
                        self.asm,
                        "    add r1, r1, #1\n    add r2, r2, #1\n    sub r3, r3, #1\n    b {lp}\n{dn}:"
                    );
                }
            }
            IrInst::MemCopy {
                dst_addr,
                src_addr,
                len,
            } => {
                self.flush_caller_saved_regs(fid);
                self.r12_global_base = None;
                if *len > 0 {
                    let words = (*len as u32) / 4;
                    let rem = (*len as u32) % 4;
                    self.emit_load_val("r1", fid, *src_addr, 4, false);
                    self.emit_load_val("r2", fid, *dst_addr, 4, false);
                    if words > 4 {
                        let lp = self.fresh_lbl("mcpy_lp");
                        self.emit_mov32("r3", words);
                        let _ = writeln!(
                            self.asm,
                            "{lp}:\n    ldr r0, [r1], #4\n    str r0, [r2], #4\n    subs r3, r3, #1\n    bne {lp}"
                        );
                        for b in 0..rem {
                            let _ = writeln!(
                                self.asm,
                                "    ldrb r0, [r1, #{b}]\n    strb r0, [r2, #{b}]"
                            );
                        }
                    } else {
                        for w in 0..words {
                            let off = w * 4;
                            let _ = writeln!(
                                self.asm,
                                "    ldr r0, [r1, #{off}]\n    str r0, [r2, #{off}]"
                            );
                        }
                        for b in 0..rem {
                            let off = words * 4 + b;
                            let _ = writeln!(
                                self.asm,
                                "    ldrb r0, [r1, #{off}]\n    strb r0, [r2, #{off}]"
                            );
                        }
                    }
                }
            }
            IrInst::MemSet { dst_addr, val, len } => {
                self.flush_caller_saved_regs(fid);
                self.r12_global_base = None;
                if *len > 0 {
                    let words = (*len as u32) / 4;
                    let rem = (*len as u32) % 4;
                    self.emit_load_val("r1", fid, *dst_addr, 4, false);
                    if words > 0 {
                        if let Some(c) = self.const_val_ext(*val, 1, false) {
                            self.emit_mov32("r0", (c & 0xFF) * 0x0101_0101);
                        } else {
                            self.emit_load_val("r0", fid, *val, 1, false);
                            self.emit_mov32("r2", 0x0101_0101);
                            let _ = writeln!(self.asm, "    mul r0, r0, r2");
                        }
                    } else {
                        self.emit_load_val("r0", fid, *val, 1, false);
                    }
                    if words > 4 {
                        let lp = self.fresh_lbl("mset_lp");
                        self.emit_mov32("r3", words);
                        let _ = writeln!(
                            self.asm,
                            "{lp}:\n    str r0, [r1], #4\n    subs r3, r3, #1\n    bne {lp}"
                        );
                        for b in 0..rem {
                            let _ = writeln!(self.asm, "    strb r0, [r1, #{b}]");
                        }
                    } else {
                        for w in 0..words {
                            let off = w * 4;
                            let _ = writeln!(self.asm, "    str r0, [r1, #{off}]");
                        }
                        for b in 0..rem {
                            let off = words * 4 + b;
                            let _ = writeln!(self.asm, "    strb r0, [r1, #{off}]");
                        }
                    }
                }
            }
            IrInst::MemFill {
                dst_addr,
                elem_size,
                count,
            } => {
                self.flush_caller_saved_regs(fid);
                if *count > 1 && *elem_size > 0 {
                    let total = (*elem_size as u32) * (*count as u32 - 1);
                    let lp = self.fresh_lbl("mfill_lp");
                    let dn = self.fresh_lbl("mfill_dn");
                    self.emit_load_val("r1", fid, *dst_addr, 4, false);
                    self.emit_mov32("r2", *elem_size as u32);
                    let _ = writeln!(self.asm, "    add r2, r1, r2");
                    self.emit_mov32("r3", total);
                    let _ = writeln!(self.asm, "{lp}:");
                    let _ = writeln!(self.asm, "    cmp r3, #0\n    beq {dn}");
                    let _ = writeln!(self.asm, "    ldrb r0, [r1, #0]\n    strb r0, [r2, #0]");
                    let _ = writeln!(
                        self.asm,
                        "    add r1, r1, #1\n    add r2, r2, #1\n    sub r3, r3, #1\n    b {lp}\n{dn}:"
                    );
                }
            }
            IrInst::UnOp {
                dst, op, ty, val, ..
            } => {
                let sz = type_size(self.program, ty);
                let vr = self.read_val_reg("r0", fid, *val, sz, is_signed_ty(ty));
                let dst_t = self.alloc_dst_reg(*dst, sz, "r0");
                let dr = dst_t.reg;
                let ext = match op {
                    IrUnOp::Not => {
                        if matches!(ty, IrType::Bool) {
                            let _ = writeln!(self.asm, "    eor {dr}, {vr}, #1");
                            ValExt::ZeroExt8
                        } else {
                            let _ = writeln!(self.asm, "    mvn {dr}, {vr}");
                            if sz >= 4 {
                                ValExt::Full
                            } else {
                                ValExt::Unknown
                            }
                        }
                    }
                    IrUnOp::Neg => {
                        let _ = writeln!(self.asm, "    rsb {dr}, {vr}, #0");
                        if sz >= 4 {
                            ValExt::Full
                        } else {
                            ValExt::Unknown
                        }
                    }
                };
                self.commit_dst_reg(dst_t, fid, *dst, sz, ext);
            }
            IrInst::Cast {
                dst,
                val,
                from_ty,
                to_ty,
            } => {
                let fsz = type_size(self.program, from_ty);
                let tsz = type_size(self.program, to_ty);
                if fsz == tsz
                    && !matches!(to_ty, IrType::Bool)
                    && self.try_alias_identity_cast(*dst, *val, tsz)
                {
                    return Ok(());
                }
                let signed_from = is_signed_ty(from_ty);
                let src_r = self.read_val_reg("r0", fid, *val, fsz, signed_from);
                let ext = if tsz >= fsz {
                    ValExt::from_load(fsz, signed_from)
                } else {
                    ValExt::Unknown
                };
                self.emit_store_val_ext(src_r, fid, *dst, tsz, ext);
            }
            IrInst::BinOp {
                dst,
                op,
                ty,
                lhs,
                rhs,
                ..
            } => {
                self.emit_binop(fid, *dst, *op, ty, *lhs, *rhs);
            }
            IrInst::Call { dst, func, args } => {
                self.flush_caller_saved_regs(fid);
                let callee = &self.program.functions[*func as usize];
                let reg_n = self.reg_param_count(*func).min(args.len());
                let is_reentrant_callee = self.layout.fn_sp_frame_size[*func as usize].is_some();
                let (stack_args_size, stack_args) = if is_reentrant_callee {
                    crate::layout::reentrant_stack_args(self.program, *func)
                } else {
                    (0, Vec::new())
                };
                if stack_args_size > 0 {
                    self.emit_sp_sub(stack_args_size);
                    self.sp_temp_delta += stack_args_size;
                    for (i, arg_off, p_sz) in stack_args {
                        if let Some(&arg) = args.get(i) {
                            let dst_loc = MemLoc::SpRaw(arg_off);
                            if matches!(p_sz, 1 | 2 | 4) {
                                let ar = self.read_val_reg("r0", fid, arg, p_sz, false);
                                self.emit_store_reg(ar, dst_loc, p_sz);
                            } else {
                                let a_loc = self.val_loc(fid, arg);
                                self.emit_copy_bytes(dst_loc, a_loc, p_sz);
                            }
                        }
                    }
                } else if !is_reentrant_callee {
                    // Copy overflow / non-scalar args to callee static RAM slots while r0-r3 are free.
                    for (i, &arg) in args.iter().enumerate().skip(reg_n) {
                        let p_sz = type_size(self.program, &callee.locals[i].ty);
                        let p_loc = self.slot_loc(*func, i as SlotId);
                        if matches!(p_sz, 1 | 2 | 4) {
                            let ar = self.read_val_reg("r0", fid, arg, p_sz, false);
                            self.emit_store_reg(ar, p_loc, p_sz);
                        } else {
                            let a_loc = self.val_loc(fid, arg);
                            self.emit_copy_bytes(p_loc, a_loc, p_sz);
                        }
                    }
                }
                // Pass leading scalar args directly in r0..r3 (#266).
                const ARG_REGS: [&str; 4] = ["r0", "r1", "r2", "r3"];
                for (i, &arg) in args.iter().enumerate().take(reg_n) {
                    let p_sz = type_size(self.program, &callee.locals[i].ty);
                    self.emit_load_val(ARG_REGS[i], fid, arg, p_sz, false);
                }
                self.emit_call_fn(caller_space, *func);
                if stack_args_size > 0 {
                    self.emit_sp_add(stack_args_size);
                    self.sp_temp_delta -= stack_args_size;
                }
                if let Some(d_vid) = dst {
                    let ret_sz = type_size(self.program, &callee.ret_ty);
                    if ret_sz == 1 || ret_sz == 2 || ret_sz == 4 {
                        self.emit_store_val("r0", fid, *d_vid, ret_sz);
                    } else if ret_sz > 0 {
                        let d_loc = self.val_loc(fid, *d_vid);
                        let ret_buf = MemLoc::Abs(self.layout.fn_ret_buf[*func as usize]);
                        self.emit_copy_bytes(d_loc, ret_buf, ret_sz);
                    }
                }
            }
            IrInst::StateTag {
                dst,
                machine_addr,
                machine_id,
            } => {
                let tag_off = self.program.machines[*machine_id as usize].tag_offset;
                let mr = self.read_val_reg("r1", fid, *machine_addr, 4, false);
                let dst_t = self.alloc_dst_reg(*dst, 1, "r0");
                let dr = dst_t.reg;
                let _ = writeln!(self.asm, "    ldrb {dr}, [{mr}, #{tag_off}]");
                self.commit_dst_reg(dst_t, fid, *dst, 1, ValExt::ZeroExt8);
            }
            IrInst::StateTransition {
                machine_id,
                machine_addr,
                to_state,
                field_vals,
                ..
            } => {
                self.r12_global_base = None;
                self.flush_regs_to_ram(fid);
                let m = &self.program.machines[*machine_id as usize];
                let tag_off = m.tag_offset;
                let payload_off = m.payload_offset;
                let p = self.val_loc(fid, *machine_addr);

                // Invoke `on_exit` hook for the current state (if any state defines one).
                let exit_hooks: Vec<(u8, u32)> = m
                    .states
                    .iter()
                    .filter_map(|st| st.on_exit.map(|fn_id| (st.id, fn_id)))
                    .collect();
                if !exit_hooks.is_empty() {
                    let exit_done = self.fresh_lbl("st_exit_done");
                    for (st_id, exit_fn) in exit_hooks {
                        let next_lbl = self.fresh_lbl("st_exit_next");
                        self.emit_load_reg("r1", p, 4, false);
                        let _ = writeln!(self.asm, "    ldrb r0, [r1, #{tag_off}]");
                        let _ = writeln!(self.asm, "    cmp r0, #{st_id}");
                        let _ = writeln!(self.asm, "    bne {next_lbl}");
                        if self.reg_param_count(exit_fn) >= 1 {
                            self.emit_load_reg("r0", p, 4, false);
                        } else {
                            let self_dst = self.slot_loc(exit_fn, 0);
                            self.emit_copy_bytes(self_dst, p, 4);
                        }
                        self.emit_call_fn(caller_space, exit_fn);
                        let _ = writeln!(self.asm, "    b {exit_done}\n{next_lbl}:");
                    }
                    let _ = writeln!(self.asm, "{exit_done}:");
                }

                // Write new state tag and payload fields.
                self.emit_load_reg("r1", p, 4, false);
                self.emit_mov32("r0", *to_state as u32);
                let _ = writeln!(self.asm, "    strb r0, [r1, #{tag_off}]");
                for &(off, fv, ref fty) in field_vals {
                    let fsz = type_size(self.program, fty);
                    let fva = self.val_loc(fid, fv);
                    let total_off = (payload_off + off) as u32;
                    self.emit_load_reg("r1", p, 4, false);
                    if total_off != 0 {
                        if total_off <= 4095 {
                            let _ = writeln!(self.asm, "    add r1, r1, #{total_off}");
                        } else {
                            self.emit_mov32("r2", total_off);
                            let _ = writeln!(self.asm, "    add r1, r1, r2");
                        }
                    }
                    if fsz == 1 || fsz == 2 || fsz == 4 {
                        self.emit_load_reg("r0", fva, fsz, false);
                        let mn = match fsz {
                            1 => "strb",
                            2 => "strh",
                            _ => "str",
                        };
                        let _ = writeln!(self.asm, "    {mn} r0, [r1, #0]");
                    } else {
                        for i in 0..fsz as u32 {
                            self.emit_load_reg("r0", fva.offset(i), 1, false);
                            let _ = writeln!(self.asm, "    strb r0, [r1, #0]");
                            if i + 1 < fsz as u32 {
                                let _ = writeln!(self.asm, "    add r1, r1, #1");
                            }
                        }
                    }
                }

                // Invoke `on_enter` hook for the target state (if defined).
                if let Some(enter_fn) = self.program.machines[*machine_id as usize]
                    .states
                    .get(*to_state as usize)
                    .and_then(|st| st.on_enter)
                {
                    if self.reg_param_count(enter_fn) >= 1 {
                        self.emit_load_reg("r0", p, 4, false);
                    } else {
                        let self_dst = self.slot_loc(enter_fn, 0);
                        self.emit_copy_bytes(self_dst, p, 4);
                    }
                    self.emit_call_fn(caller_space, enter_fn);
                }
            }
            IrInst::StateDispatch {
                dst,
                machine_id,
                method,
                machine_addr,
                args,
            } => {
                self.r12_global_base = None;
                self.flush_regs_to_ram(fid);
                let m = &self.program.machines[*machine_id as usize];
                let tag_off = m.tag_offset;
                let p = self.val_loc(fid, *machine_addr);
                let done_lbl = self.fresh_lbl("sdisp_done");
                for st in &m.states {
                    if let Some(&callee_id) = st.methods.get(method) {
                        let next_lbl = self.fresh_lbl("sdisp_next");
                        self.emit_load_reg("r1", p, 4, false);
                        let _ = writeln!(self.asm, "    ldrb r0, [r1, #{tag_off}]");
                        let _ = writeln!(self.asm, "    cmp r0, #{}", st.id);
                        let _ = writeln!(self.asm, "    bne {next_lbl}");
                        let callee = &self.program.functions[callee_id as usize];
                        let reg_n = self.reg_param_count(callee_id).min(1 + args.len());
                        let is_reentrant_callee =
                            self.layout.fn_sp_frame_size[callee_id as usize].is_some();
                        let (stack_args_size, stack_args) = if is_reentrant_callee {
                            crate::layout::reentrant_stack_args(self.program, callee_id)
                        } else {
                            (0, Vec::new())
                        };
                        if stack_args_size > 0 {
                            self.emit_sp_sub(stack_args_size);
                            self.sp_temp_delta += stack_args_size;
                            for (param_idx, arg_off, p_sz) in stack_args {
                                let dst_loc = MemLoc::SpRaw(arg_off);
                                if param_idx == 0 {
                                    self.emit_copy_bytes(dst_loc, p, 4);
                                } else if let Some(&arg) = args.get(param_idx - 1) {
                                    let a_loc = self.val_loc(fid, arg);
                                    self.emit_copy_bytes(dst_loc, a_loc, p_sz);
                                }
                            }
                        } else if !is_reentrant_callee {
                            if reg_n == 0 {
                                let self_dst = self.slot_loc(callee_id, 0);
                                self.emit_copy_bytes(self_dst, p, 4);
                            }
                            for (i, &arg) in args.iter().enumerate() {
                                let param_idx = i + 1;
                                if param_idx >= reg_n {
                                    let p_sz =
                                        type_size(self.program, &callee.locals[param_idx].ty);
                                    let a_loc = self.val_loc(fid, arg);
                                    let p_loc = self.slot_loc(callee_id, param_idx as SlotId);
                                    self.emit_copy_bytes(p_loc, a_loc, p_sz);
                                }
                            }
                        }
                        const ARG_REGS: [&str; 4] = ["r0", "r1", "r2", "r3"];
                        if reg_n >= 1 {
                            self.emit_load_reg("r0", p, 4, false);
                        }
                        for (i, &arg) in args.iter().enumerate() {
                            let param_idx = i + 1;
                            if param_idx < reg_n {
                                let p_sz = type_size(self.program, &callee.locals[param_idx].ty);
                                let a_loc = self.val_loc(fid, arg);
                                self.emit_load_reg(ARG_REGS[param_idx], a_loc, p_sz, false);
                            }
                        }
                        self.emit_call_fn(caller_space, callee_id);
                        if stack_args_size > 0 {
                            self.emit_sp_add(stack_args_size);
                            self.sp_temp_delta -= stack_args_size;
                        }
                        if let Some(d_vid) = dst {
                            let ret_sz = type_size(self.program, &callee.ret_ty);
                            let d_loc = self.val_loc(fid, *d_vid);
                            if ret_sz == 1 || ret_sz == 2 || ret_sz == 4 {
                                self.emit_store_reg("r0", d_loc, ret_sz);
                            } else if ret_sz > 0 {
                                let ret_buf =
                                    MemLoc::Abs(self.layout.fn_ret_buf[callee_id as usize]);
                                self.emit_copy_bytes(d_loc, ret_buf, ret_sz);
                            }
                        }
                        let _ = writeln!(self.asm, "    b {done_lbl}\n{next_lbl}:");
                    }
                }
                let _ = writeln!(self.asm, "{done_lbl}:");
            }
            IrInst::CriticalEnter => {
                let _ = writeln!(self.asm, "    cpsid i");
            }
            IrInst::CriticalExit => {
                let _ = writeln!(self.asm, "    cpsie i");
            }
            IrInst::InlineAsm {
                template,
                inputs,
                outputs,
                dst,
                clobbers,
            } => {
                self.emit_inline_asm(fid, template, inputs, outputs, dst, clobbers);
            }
            IrInst::Assert { cond, .. } | IrInst::Check { cond, .. } => {
                let ok = self.fresh_lbl("assert_ok");
                self.emit_load_val("r0", fid, *cond, 1, false);
                let _ = writeln!(self.asm, "    cmp r0, #0");
                let _ = writeln!(self.asm, "    bne {ok}");
                self.emit_halt_branch(caller_space);
                let _ = writeln!(self.asm, "{ok}:");
            }
            IrInst::Panic { .. } => {
                self.emit_halt_branch(caller_space);
            }
            other => {
                return Err(format!("ARM backend: unsupported IR instruction {other:?}"));
            }
        }
        Ok(())
    }
}

pub fn compile_arm(program: &IrProgram, opts: CompileOptions) -> Result<ArmOutput, String> {
    let mut prog = reg::prepare_arm_mir(program, &opts);
    sat::collapse_arm_sat_clamps(prog.as_program_mut());
    let mut layout = compute_layout(&prog)?;
    if opts.release
        && aun_ir::cluster_osr::osr_adjacent_static_clusters(
            prog.as_program_mut(),
            &layout.ram_global_addrs(),
            4095,
            aun_ir::IntType::U32,
        )
    {
        layout = compute_layout(&prog)?;
    }
    let mut cg = Codegen::new(&prog, &layout);
    cg.emit_program()?;
    let asm_listing = crate::peephole::peephole_arm(&cg.asm);

    let uf2_cfg = if opts.emit_uf2 {
        Some(opts.uf2_config.unwrap_or(aun_link::Uf2Config::RP2350_ARM_S))
    } else {
        None
    };
    let assembled = assemble_arm(
        &asm_listing,
        layout.xip_origin,
        layout.xip_end,
        layout.sram_code_range.map(|(_, e)| e),
        uf2_cfg,
    )?;

    Ok(ArmOutput {
        variant: layout.variant,
        resident_bin: assembled.bin,
        uf2_bytes: assembled.uf2,
        elf_bytes: assembled.elf_bytes,
        asm_listing,
        symbols: assembled.symbols,
        xip_used_bytes: assembled.xip_bytes,
        sram_code_bytes: assembled.sram_code_bytes,
        sram_data_bytes: layout.ram_used_end.saturating_sub(layout.ram_start),
        max_stack_bytes: layout.max_stack_bytes,
    })
}
