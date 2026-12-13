//! ARM lowering of `asm!` blocks: operand loads, register flushes and outputs.

use super::*;
use aun_ir::{IrFunction, IrInst};

type AsmOperand = (String, ValueId, IrType);

fn callee_saved_pool_idx(reg: &str) -> Option<usize> {
    match reg {
        "r4" => Some(0),
        "r5" => Some(1),
        "r6" => Some(2),
        "r7" => Some(3),
        "r8" => Some(4),
        "r10" | "sl" => Some(5),
        "r11" | "fp" => Some(6),
        _ => None,
    }
}

fn arm_gpr_num(tok: &str) -> Option<u8> {
    match tok {
        "sl" => Some(10),
        "fp" => Some(11),
        _ => tok
            .strip_prefix('r')
            .and_then(|n| n.parse::<u8>().ok())
            .filter(|&n| n <= 12),
    }
}

/// Scans an inline `asm!` template (ignoring `//`, `;`, `@` comments) for callee-saved
/// register tokens (`r4..r8`, `r10`/`sl`, `r11`/`fp`, including `rA-rB` register ranges).
pub(crate) fn template_callee_saved_mask(template: &str) -> u8 {
    let mut mask = 0u8;
    for raw_line in template.lines() {
        let code = raw_line
            .split("//")
            .next()
            .unwrap_or("")
            .split([';', '@'])
            .next()
            .unwrap_or("");
        for chunk in code.split(|c: char| !c.is_ascii_alphanumeric() && c != '_' && c != '-') {
            if let Some((a, b)) = chunk.split_once('-')
                && let (Some(lo), Some(hi)) = (arm_gpr_num(a), arm_gpr_num(b))
                && lo <= hi
            {
                for r in lo..=hi {
                    if let Some(idx) = callee_saved_pool_idx(&format!("r{r}")) {
                        mask |= 1 << idx;
                    }
                }
                continue;
            }
            for tok in chunk.split('-') {
                if let Some(idx) = callee_saved_pool_idx(tok) {
                    mask |= 1 << idx;
                }
            }
        }
    }
    mask
}

/// Callee-saved pool mask (`r4..r8, r10, r11` -> bits 0..7) touched by an `InlineAsm` instruction.
pub(crate) fn inline_asm_saved_mask(
    template: &str,
    inputs: &[AsmOperand],
    outputs: &[AsmOperand],
    dst: &Option<AsmOperand>,
    clobbers: &Option<Vec<String>>,
) -> u8 {
    let mut mask = 0u8;
    for r in inputs
        .iter()
        .map(|(r, _, _)| r.as_str())
        .chain(outputs.iter().map(|(r, _, _)| r.as_str()))
        .chain(dst.iter().map(|(r, _, _)| r.as_str()))
        .chain(
            clobbers
                .as_deref()
                .unwrap_or(&[])
                .iter()
                .map(String::as_str),
        )
    {
        if let Some(idx) = callee_saved_pool_idx(r) {
            mask |= 1 << idx;
        }
    }
    if clobbers.is_none() {
        mask |= template_callee_saved_mask(template);
    }
    mask
}

/// Number of extra high callee-saved registers (`r8`, `r10`, `r11`) an ISR prologue must
/// preserve due to inline `asm!` clobbers (#536).
pub(crate) fn isr_extra_high_saved_count(func: &IrFunction) -> u32 {
    let mut high_mask = 0u8;
    for bb in &func.blocks {
        for inst in &bb.insts {
            if let IrInst::InlineAsm {
                template,
                inputs,
                outputs,
                dst,
                clobbers,
                ..
            } = inst
            {
                high_mask |= inline_asm_saved_mask(template, inputs, outputs, dst, clobbers) & 0x70;
            }
        }
    }
    high_mask.count_ones()
}

impl Codegen<'_> {
    pub(super) fn emit_inline_asm(
        &mut self,
        fid: u32,
        template: &str,
        inputs: &[AsmOperand],
        outputs: &[AsmOperand],
        dst: &Option<AsmOperand>,
        clobbers: &Option<Vec<String>>,
    ) {
        self.r12_global_base = None;
        // Only flush caller-saved scratch regs + any callee-saved pool regs explicitly
        // clobbered by THIS `asm!` block (or all if `clobbers` is omitted) (#299).
        // #503: with an explicit clobber list, `r3`/`r2` keep their cached values unless
        // the block names them; `r12` is still flushed (input loads may use it as scratch).
        let names_reg = |name: &str| {
            clobbers.as_ref().is_none_or(|cs| {
                inputs
                    .iter()
                    .map(|(r, _, _)| r.as_str())
                    .chain(outputs.iter().map(|(r, _, _)| r.as_str()))
                    .chain(dst.iter().map(|(r, _, _)| r.as_str()))
                    .chain(cs.iter().map(String::as_str))
                    .any(|r| r == name)
            })
        };
        let (flush_r3, flush_r2) = (names_reg("r3"), names_reg("r2"));
        self.reg.flush_pending_frees();
        if flush_r3 {
            self.evict_reg_if_live(fid, ARM_R3_IDX, None);
        }
        if flush_r2 {
            self.evict_reg_if_live(fid, ARM_R2_IDX, None);
        }
        if self.reg.r12_intra_avail {
            self.evict_reg_if_live(fid, ARM_R12_IDX, None);
        }
        let mut local_clob_mask: u8 = 0;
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
                    local_clob_mask |= 1 << idx;
                }
            }
        } else {
            local_clob_mask = 0x7F;
        }
        for idx in 0..ARM_CALLEE_SAVED_COUNT {
            if (local_clob_mask & (1 << idx)) != 0 {
                self.evict_reg_if_live(fid, idx, None);
            }
        }
        // Ensure any callee-saved pool register touched by inline asm is saved in prologue (#536).
        self.reg.fn_used_mask |= u16::from(inline_asm_saved_mask(
            template, inputs, outputs, dst, clobbers,
        ));
        // Load inputs (load `r12` last since `emit_load_reg` uses `r12` as scratch for large offsets).
        for (reg, val, ty) in inputs.iter().filter(|(r, _, _)| r != "r12") {
            let sz = type_size(self.program, ty);
            self.emit_load_val(reg, fid, *val, sz, is_signed_ty(ty));
        }
        for (reg, val, ty) in inputs.iter().filter(|(r, _, _)| r == "r12") {
            let sz = type_size(self.program, ty);
            self.emit_load_val(reg, fid, *val, sz, is_signed_ty(ty));
        }
        for line in template.lines() {
            let t = line.trim();
            if !t.is_empty() {
                let _ = writeln!(self.asm, "    {t}");
            }
        }
        if let Some((reg, dst_v, ty)) = dst {
            let sz = type_size(self.program, ty);
            self.emit_inline_asm_dst(reg, fid, *dst_v, sz);
        }
        // Store outputs without clobbering any output register.
        if outputs.len() == 1 && outputs[0].0 != "r1" && outputs[0].0 != "r12" {
            let (ref reg, addr_val, ref ty) = outputs[0];
            let sz = type_size(self.program, ty);
            let addr_loc = self.val_loc(fid, addr_val);
            self.emit_load_reg("r1", addr_loc, 4, false);
            let mn = match sz {
                1 => "strb",
                2 => "strh",
                _ => "str",
            };
            let _ = writeln!(self.asm, "    {mn} {reg}, [r1, #0]");
        } else if !outputs.is_empty() {
            for (reg, _, _) in outputs {
                let _ = writeln!(self.asm, "    push {{{reg}}}");
                self.sp_temp_delta += 4;
            }
            for (_, addr_val, ty) in outputs.iter().rev() {
                let sz = type_size(self.program, ty);
                let addr_loc = self.val_loc(fid, *addr_val);
                let _ = writeln!(self.asm, "    pop {{r0}}");
                self.sp_temp_delta -= 4;
                self.emit_load_reg("r1", addr_loc, 4, false);
                let mn = match sz {
                    1 => "strb",
                    2 => "strh",
                    _ => "str",
                };
                let _ = writeln!(self.asm, "    {mn} r0, [r1, #0]");
            }
        }
    }
}
