//! Cycle-safe parallel Phi edge copy lowering for `pi32v2` (#537).
//!
//! Emits direct register-to-register and frame-to-register copies in topological order without
//! staging every multi-Phi edge through Uchiguri `[r15+off]` slots. Only genuine register
//! cycles use a temporary register (`r0` / `r14`).

use crate::codegen::{CodegenPi32v2, PhiCopyMap};
use aun_ir::{BlockId, ValueId};
use std::fmt::Write;

impl CodegenPi32v2<'_> {
    pub(crate) fn emit_phi_copies_for_edge(
        &mut self,
        fid: u32,
        from: BlockId,
        to: BlockId,
        phi_copies: &PhiCopyMap,
    ) {
        let Some(copies) = phi_copies.get(&(from, to)) else {
            return;
        };
        if copies.is_empty() {
            return;
        }

        // Helper: returns the register currently holding `src` if it lives in `cur_val_regs`
        // or aliases a loop-hoisted parameter slot in `cur_slot_regs` (#539).
        let src_reg_of = |this: &Self, src: ValueId, sz: u16| -> Option<u8> {
            this.cur_val_regs.get(&src).copied().or_else(|| {
                this.cur_slot_aliases
                    .get(&src)
                    .filter(|&&(_, a_sz, _)| sz <= a_sz)
                    .and_then(|&(slot, _, _)| this.cur_slot_regs.get(&slot).copied())
            })
        };

        // Partition into scalar (1/2/4-byte) and aggregate copies.
        // Aggregate copies never touch callee-saved GPRs and are independent of scalar reg cycles
        // unless their frame slots overlap (each SSA ValueId has its own distinct slot in Uchiguri).
        let mut scalar: Vec<(ValueId, ValueId, u16)> = Vec::new();
        for &(dst, src, sz) in copies {
            if matches!(sz, 1 | 2 | 4) {
                let d_reg = self.cur_val_regs.get(&dst).copied();
                let s_reg = src_reg_of(self, src, sz);
                // Drop pure register self-copies (`rX = rX`) immediately.
                if d_reg.is_some() && d_reg == s_reg {
                    continue;
                }
                scalar.push((dst, src, sz));
            } else if sz > 0 {
                let d_off = self.val_off(fid, dst);
                let s_off = self.val_off(fid, src);
                self.emit_copy_state(d_off, s_off, sz);
            }
        }
        if scalar.is_empty() {
            return;
        }

        // 1. Frame-destination scalar copies: if any frame-backed dst slot is also read as a
        //    frame-backed src slot by another copy on the same edge (slot reuse), fall back to
        //    staging only for conflicting frame-to-frame edges.
        let mut frame_dsts: Vec<(ValueId, ValueId, u16)> = Vec::new();
        let mut reg_dsts: Vec<(u8, ValueId, ValueId, u16)> = Vec::new();
        for &(dst, src, sz) in &scalar {
            if let Some(&dreg) = self.cur_val_regs.get(&dst) {
                reg_dsts.push((dreg, dst, src, sz));
            } else {
                frame_dsts.push((dst, src, sz));
            }
        }

        // Emit frame-destination copies first (they only clobber scratch r0/r14, never callee regs),
        // checking whether any frame dst offset aliases a frame src offset in `scalar`.
        if !frame_dsts.is_empty() {
            let mut src_offs: Vec<u32> = Vec::new();
            for &(_, src, _) in &scalar {
                if !self.cur_val_regs.contains_key(&src) && !self.cur_consts.contains_key(&src) {
                    src_offs.push(self.val_off(fid, src));
                }
            }
            let has_frame_hazard = frame_dsts.iter().any(|&(dst, _, _)| {
                let doff = self.val_off(fid, dst);
                src_offs.contains(&doff)
            });
            if has_frame_hazard {
                // Conservative cycle-safe fallback via Uchiguri staging (rare).
                for &(dst, src, sz) in &scalar {
                    let d_off = self.val_off(fid, dst);
                    self.emit_load_val(0, fid, src, sz, false);
                    self.emit_store_state(0, d_off, sz);
                }
                for &(dreg, dst, _, sz) in &reg_dsts {
                    let d_off = self.val_off(fid, dst);
                    self.emit_load_state(dreg, d_off, sz, false);
                }
                return;
            }
            for &(dst, src, sz) in &frame_dsts {
                let d_off = self.val_off(fid, dst);
                let sr = self.load_val_or_reg(0, fid, src, sz, false);
                self.emit_store_state(sr, d_off, sz);
            }
        }

        // 2. Register-destination scalar copies: parallel-copy resolution in topological order.
        //    Track remaining `(dst_reg, src_reg_opt, src_val, sz)`.
        #[derive(Clone, Copy)]
        struct RegCopy {
            dreg: u8,
            sreg: Option<u8>,
            src: ValueId,
            sz: u16,
        }
        let mut pending: Vec<RegCopy> = reg_dsts
            .into_iter()
            .map(|(dreg, _dst, src, sz)| RegCopy {
                dreg,
                sreg: src_reg_of(self, src, sz),
                src,
                sz,
            })
            .collect();

        while !pending.is_empty() {
            // Find any copy whose `dreg` is not currently needed as `sreg` by another pending copy.
            if let Some(pos) = pending
                .iter()
                .position(|c| !pending.iter().any(|o| o.sreg == Some(c.dreg)))
            {
                let c = pending.remove(pos);
                if let Some(sr) = c.sreg {
                    if c.dreg != sr {
                        let _ = writeln!(self.asm, "\tr{} = r{sr}", c.dreg);
                    }
                } else {
                    self.emit_load_val(c.dreg, fid, c.src, c.sz, false);
                }
                continue;
            }

            // Every remaining copy is part of a pure register cycle (`rA <- rB <- ... <- rA`).
            // Break the cycle by moving one source into scratch `r0` (or `r1` if `r0` is in use).
            let scratch = [0u8, 1, 2, 14]
                .into_iter()
                .find(|&r| !pending.iter().any(|c| c.dreg == r || c.sreg == Some(r)))
                .unwrap_or(0);
            let victim = pending[0];
            let saved_reg = victim.sreg.expect("cycle must involve reg src");
            let _ = writeln!(self.asm, "\tr{scratch} = r{saved_reg}");
            for c in &mut pending {
                if c.sreg == Some(saved_reg) {
                    c.sreg = Some(scratch);
                }
            }
        }
    }
}
