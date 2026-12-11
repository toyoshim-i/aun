//! `asm!` lowering: operand register assignment (#508), template emission, and output stores.

use super::*;

impl CodegenPi32v2<'_> {
    pub(super) fn emit_inline_asm(
        &mut self,
        fid: u32,
        template: &str,
        inputs: &[(String, ValueId, IrType)],
        outputs: &[(String, ValueId, IrType)],
        dst: &Option<(String, ValueId, IrType)>,
        clobbers: &Option<Vec<String>>,
    ) -> Result<(), String> {
        // #508: register-class operands (`%N`) get a register here. An input uses the
        // value's home register when it needs no extension; anything else (and every
        // output) takes a scratch register that no other operand or clobber names.
        let mut taken: u32 = 0;
        let mark = |taken: &mut u32, r: &str| {
            for part in r.split('_') {
                if let Ok(rn) = parse_pi32v2_reg(part) {
                    *taken |= 1 << rn;
                }
            }
        };
        for c in clobbers.iter().flatten() {
            mark(&mut taken, c);
        }
        for r in inputs
            .iter()
            .map(|(r, _, _)| r)
            .chain(outputs.iter().map(|(r, _, _)| r))
            .chain(dst.iter().map(|(r, _, _)| r))
        {
            mark(&mut taken, r);
        }
        let mut class_regs: Vec<(String, u8)> = Vec::new();
        let mut resolved_inputs: Vec<(u8, ValueId, &IrType, bool)> = Vec::new();
        let pick_scratch = |taken: &mut u32, allow_r14: bool| -> Result<u8, String> {
            let cands: &[u8] = if allow_r14 {
                &[0, 1, 2, 3, 14]
            } else {
                &[0, 1, 2, 3]
            };
            let r = cands
                .iter()
                .copied()
                .find(|&r| *taken & (1 << r) == 0)
                .ok_or_else(|| {
                    "pi32v2 asm!: no free scratch register for a register-class operand".to_string()
                })?;
            *taken |= 1 << r;
            Ok(r)
        };
        for (reg, vid, ty) in inputs {
            if !reg.starts_with('%') {
                resolved_inputs.push((parse_pi32v2_reg(reg)?, *vid, ty, false));
                continue;
            }
            // The same value read twice shares one register.
            if let Some(&(rn, ..)) = resolved_inputs.iter().find(|&&(r, v, t, _)| {
                v == *vid && t == ty && class_regs.iter().any(|&(_, cr)| cr == r)
            }) {
                class_regs.push((reg.clone(), rn));
                resolved_inputs.push((rn, *vid, ty, true));
                continue;
            }
            let sz = type_size(self.program, ty);
            let home = self.cur_val_regs.get(vid).copied().filter(|&h| {
                (sz == 4 || self.cur_val_ext.get(vid).copied() == Some((sz, is_signed_ty(ty))))
                    && taken & (1 << h) == 0
            });
            let (rn, in_place) = match home {
                Some(h) => {
                    taken |= 1 << h;
                    (h, true)
                }
                None => (pick_scratch(&mut taken, true)?, false),
            };
            class_regs.push((reg.clone(), rn));
            resolved_inputs.push((rn, *vid, ty, in_place));
        }
        let dst_reg = match dst {
            Some((reg, d_vid, _)) if reg.starts_with('%') => {
                let home = self
                    .cur_val_regs
                    .get(d_vid)
                    .copied()
                    .filter(|&h| h != 14 && taken & (1 << h) == 0);
                let rn = match home {
                    Some(h) => {
                        taken |= 1 << h;
                        h
                    }
                    None => pick_scratch(&mut taken, false)?,
                };
                class_regs.push((reg.clone(), rn));
                Some(rn)
            }
            Some((reg, _, _)) => Some(parse_pi32v2_reg(reg)?),
            None => None,
        };
        let mut output_regs: Vec<u8> = Vec::with_capacity(outputs.len());
        for (reg, _, _) in outputs {
            let rn = if reg.starts_with('%') {
                let rn = pick_scratch(&mut taken, false)?;
                class_regs.push((reg.clone(), rn));
                rn
            } else {
                parse_pi32v2_reg(reg)?
            };
            output_regs.push(rn);
        }

        // Load non-r14 inputs first, then r14 last so large-offset `emit_load_state`
        // scratch `r14` cannot clobber an already-loaded `r14` input.
        let mut r14_input: Option<(ValueId, &IrType)> = None;
        for &(rnum, vid, ty, in_place) in &resolved_inputs {
            if in_place {
                continue;
            }
            if rnum == 14 {
                r14_input = Some((vid, ty));
            } else {
                let sz = type_size(self.program, ty);
                self.emit_load_val(rnum, fid, vid, sz, is_signed_ty(ty));
            }
        }
        if let Some((vid, ty)) = r14_input {
            let sz = type_size(self.program, ty);
            self.emit_load_val(14, fid, vid, sz, is_signed_ty(ty));
        }
        for line in template.lines() {
            let mut t = line.trim().to_string();
            for (name, rn) in &class_regs {
                t = t.replace(&format!("{{{name}}}"), &format!("r{rn}"));
            }
            if !t.is_empty() {
                let _ = writeln!(self.asm, "\t{t}");
            }
        }
        if let (Some((_, d_vid, ty)), Some(rnum)) = (dst, dst_reg) {
            let sz = type_size(self.program, ty);
            if rnum == 14 {
                // Avoid r14 scratch clobber inside `emit_store_val` for large offsets.
                let _ = writeln!(self.asm, "\tr0 = r14");
                self.emit_store_val(0, fid, *d_vid, sz);
            } else {
                self.emit_store_val(rnum, fid, *d_vid, sz);
            }
        }
        if outputs.len() == 1 {
            let (_, addr, ty) = &outputs[0];
            let rnum = output_regs[0];
            let sz = type_size(self.program, ty);
            let src_reg = if rnum == 14 {
                let _ = writeln!(self.asm, "\tr0 = r14");
                0
            } else {
                rnum
            };
            let addr_reg = if src_reg == 1 { 2 } else { 1 };
            self.emit_load_val(addr_reg, fid, *addr, 4, false);
            self.emit_store_mem(src_reg, addr_reg, 0, sz, 14);
        } else if outputs.len() > 1 {
            // Stage multiple output registers on stack so loading addresses into r1/r14
            // cannot clobber unread output registers.
            let n = outputs.len() as u32;
            let bytes = n * 4;
            let _ = writeln!(self.asm, "\tsp += -{bytes}");
            for (i, &rnum) in output_regs.iter().enumerate() {
                let sp_off = (i as u32) * 4;
                let _ = writeln!(self.asm, "\t[sp+{sp_off}] = r{rnum}");
            }
            for (i, (_, addr, ty)) in outputs.iter().enumerate() {
                let sz = type_size(self.program, ty);
                let sp_off = (i as u32) * 4;
                self.emit_load_val(1, fid, *addr, 4, false);
                let _ = writeln!(self.asm, "\tr0 = [sp+{sp_off}]");
                self.emit_store_mem(0, 1, 0, sz, 14);
            }
            let _ = writeln!(self.asm, "\tsp += {bytes}");
        }
        Ok(())
    }
}
