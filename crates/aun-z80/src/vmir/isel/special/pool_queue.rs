//! `Pool*` (`PoolAlloc`, `PoolFree`, `PoolElemAddr`) and `Queue*` (`QueuePush`, `QueuePop`,
//! `QueueIsEmpty`, `QueueLen`) lowering for MIR -> VMIR instruction selection.

use super::super::*;
use super::{push_alu_flags, push_store_ind8};

enum QueueSlot {
    Binding(ValBinding),
    Ptr(VReg),
}

struct QueueMeta {
    hd: VReg,
    tl: VReg,
    hd_slot: QueueSlot,
    tl_slot: QueueSlot,
}

fn pool_bm_off(elem_size: u16, capacity: u16) -> Option<u16> {
    (1..=255).contains(&capacity).then_some(())?;
    elem_size.checked_mul(capacity)
}

impl<'a> IselCtx<'a> {
    /// Computes `(bm_ptr: Ptr16, mask: Gpr8)` for slot `handle_v` in `Pool<T, capacity>`,
    /// labeling the `1 << (handle & 7)` shift loop with `sl_tag` for WCET recognition.
    fn emit_pool_bitmap_addr_and_mask(
        &mut self,
        pool_addr: ValueId,
        bm_off: u16,
        handle_v: VReg,
        capacity: u16,
        sl_tag: &str,
        insts: &mut Vec<VmirInst>,
    ) -> Option<(VReg, VReg)> {
        let bm_ptr_before = if capacity > 8 {
            let byte_off = self.emit_const_shr8(handle_v, 3, false, insts);
            let off16 = self.emit_ext8_to_16(byte_off, false, insts);
            let lhs = self.sp_mov16(RegClass::Ptr16, off16, insts);
            let bm_base = self.materialize_addr_plus_const(pool_addr, bm_off, insts)?;
            let rhs = self.sp_mov16(RegClass::BcDe16, bm_base, insts);
            Some(self.sp_add16(RegClass::Ptr16, lhs, rhs, insts))
        } else {
            None
        };

        let bit_a0 = self.emit_mov8_to(handle_v, RegClass::Acc8, insts);
        let bit_a = if capacity <= 8 {
            bit_a0
        } else {
            self.emit_alu8_acc(AluOp8::And, bit_a0, VOp8::Imm(7), insts)
        };
        let mask = self.sp_const8(RegClass::Gpr8, 1, insts);
        let cnt_b = self.emit_mov8_to(bit_a, RegClass::B8, insts);
        push_alu_flags(insts, AluOp8::Or, bit_a, VOp8::VReg(bit_a));
        let (sl_bb, sd_bb) = (self.alloc_vbid(), self.alloc_vbid());
        self.sp_branch(insts, Cond::Z, sd_bb, sl_bb, sl_bb);
        insts.push(VmirInst::Shift8 {
            op: ShiftOp::Sla,
            dst: mask,
            src: mask,
        });
        let sl_label = Some(format!("{}_{sl_tag}_{}", self.vmir.sym, sl_bb.0));
        let term = VmirTerm::Djnz {
            counter_in: cnt_b,
            counter_out: cnt_b,
            target: sl_bb,
            fallthrough: sd_bb,
        };
        self.split_cur_block_labeled(insts, sl_label, term, sd_bb);
        let bm_ptr = match bm_ptr_before {
            Some(p) => p,
            None => {
                // For 1-byte bitmaps (`capacity <= 8`), load `bm_ptr` after the shift loop so HL
                // stays free across the loop.
                let bm_base = self.materialize_addr_plus_const(pool_addr, bm_off, insts)?;
                self.sp_mov16(RegClass::Ptr16, bm_base, insts)
            }
        };
        Some((bm_ptr, mask))
    }

    fn sp_cmp_imm8(&mut self, v: VReg, imm: u8, insts: &mut Vec<VmirInst>) {
        let a = self.emit_mov8_to(v, RegClass::Acc8, insts);
        push_alu_flags(insts, AluOp8::Cp, a, VOp8::Imm(imm));
    }

    fn sp_test_mask_ind8(&mut self, bm_ptr: VReg, mask: VReg, insts: &mut Vec<VmirInst>) {
        let a = self.emit_mov8_to(mask, RegClass::Acc8, insts);
        let _ = self.emit_alu8_acc(
            AluOp8::And,
            a,
            VOp8::Ind {
                base: bm_ptr,
                disp: 0,
            },
            insts,
        );
    }

    fn emit_scaled_slot_ptr(
        &mut self,
        base_addr: ValueId,
        slot_idx8: VReg,
        elem_size: u16,
        capacity: u16,
        insts: &mut Vec<VmirInst>,
    ) -> Option<VReg> {
        let max_idx = (capacity > 0).then(|| u32::from(capacity - 1));
        let off16 = if self.use_small_u8_scale(elem_size, max_idx) {
            let off8 = self.emit_mul_u8_const(slot_idx8, elem_size as u8, insts);
            let hi = self.sp_const8(RegClass::Gpr8, 0, insts);
            self.sp_pair_join(hi, off8, insts)
        } else {
            let idx16 = self.emit_ext8_to_16(slot_idx8, false, insts);
            if elem_size == 1 {
                idx16
            } else {
                self.emit_scale_index_non_pow2(idx16, elem_size, insts)?
            }
        };
        let lhs = self.sp_mov16(RegClass::Ptr16, off16, insts);
        let rhs = self.materialize_vreg_in_class(base_addr, RegClass::BcDe16, insts)?;
        Some(self.sp_add16(RegClass::Ptr16, lhs, rhs, insts))
    }

    pub(in crate::vmir::isel) fn lower_pool_alloc(
        &mut self,
        dst: ValueId,
        pool_addr: ValueId,
        init_addr: ValueId,
        elem_size: u16,
        capacity: u16,
        insts: &mut Vec<VmirInst>,
    ) -> Option<()> {
        let bm_off = pool_bm_off(elem_size, capacity)?;
        let res = self.vmir.new_vreg(RegClass::Any8);
        let [scan_bb, next_bb, found_bb, full_bb, done_bb] =
            std::array::from_fn(|_| self.alloc_vbid());
        let scan_lbl = Some(format!(
            "{}_palloc_scan_max{capacity}_{}",
            self.vmir.sym, scan_bb.0
        ));

        let (bm_ptr, mask, idx_found) = if capacity <= 8 {
            // Compact 1-byte bitmap scan: `rrca; jr nc, found; sla mask; djnz scan` (32T/iter,
            // 7B loop, no live `bm_byte` or `idx` counter inside the loop).
            let bm_raw = self.materialize_addr_plus_const(pool_addr, bm_off, insts)?;
            let bm_ptr = self.sp_mov16(RegClass::Ptr16, bm_raw, insts);
            let bits = self.sp_load_ind8(RegClass::Acc8, bm_ptr, insts);
            let mask = self.sp_const8(RegClass::Gpr8, 1, insts);
            let cnt = self.sp_const8(RegClass::B8, capacity as u8, insts);

            self.split_cur_block(insts, VmirTerm::Jump(scan_bb), scan_bb);
            insts.push(VmirInst::Rrca {
                dst: bits,
                src: bits,
            });
            let term = VmirTerm::CondJump {
                cond: Cond::NC,
                then_bb: found_bb,
                else_bb: next_bb,
            };
            self.split_cur_block_labeled(insts, scan_lbl, term, next_bb);
            insts.push(VmirInst::Shift8 {
                op: ShiftOp::Sla,
                dst: mask,
                src: mask,
            });
            let djnz = VmirTerm::Djnz {
                counter_in: cnt,
                counter_out: cnt,
                target: scan_bb,
                fallthrough: full_bb,
            };
            self.split_cur_block(insts, djnz, found_bb);
            // `found_bb`: mark alive bit via direct `or (hl)`, then recover `idx = capacity - cnt`.
            let a_m = self.emit_mov8_to(mask, RegClass::Acc8, insts);
            let a_set = self.emit_alu8_acc(
                AluOp8::Or,
                a_m,
                VOp8::Ind {
                    base: bm_ptr,
                    disp: 0,
                },
                insts,
            );
            push_store_ind8(insts, bm_ptr, VOp8::VReg(a_set));
            let a_cap = self.sp_const8(RegClass::Acc8, capacity as u8, insts);
            let a_idx = self.emit_alu8_acc(AluOp8::Sub, a_cap, VOp8::VReg(cnt), insts);
            let idx_v = self.emit_mov8_to(a_idx, RegClass::Any8, insts);
            (bm_ptr, mask, idx_v)
        } else {
            let idx = self.sp_const8(RegClass::Gpr8, 0, insts);
            let bit_bb = self.alloc_vbid();
            self.split_cur_block(insts, VmirTerm::Jump(scan_bb), scan_bb);
            self.sp_cmp_imm8(idx, capacity as u8, insts);
            let term = VmirTerm::CondJump {
                cond: Cond::C,
                then_bb: bit_bb,
                else_bb: full_bb,
            };
            self.split_cur_block_labeled(insts, scan_lbl, term, bit_bb);

            let (bm_ptr, mask) = self.emit_pool_bitmap_addr_and_mask(
                pool_addr,
                bm_off,
                idx,
                capacity,
                "palloc_sl",
                insts,
            )?;
            self.sp_test_mask_ind8(bm_ptr, mask, insts);
            self.sp_branch(insts, Cond::Z, found_bb, next_bb, next_bb);
            insts.push(VmirInst::Inc8 { dst: idx, src: idx });
            self.split_cur_block(insts, VmirTerm::Jump(scan_bb), found_bb);
            let a_m = self.emit_mov8_to(mask, RegClass::Acc8, insts);
            let a_set = self.emit_alu8_acc(
                AluOp8::Or,
                a_m,
                VOp8::Ind {
                    base: bm_ptr,
                    disp: 0,
                },
                insts,
            );
            push_store_ind8(insts, bm_ptr, VOp8::VReg(a_set));
            (bm_ptr, mask, idx)
        };
        let _ = (bm_ptr, mask);

        if elem_size > 0 {
            let elem_ptr =
                self.emit_scaled_slot_ptr(pool_addr, idx_found, elem_size, capacity, insts)?;
            // Move handle into `res` before `emit_copy_bytes` so `res` can live in `A` across `ldi`/`ldir`.
            insts.push(VmirInst::Mov8 {
                dst: res,
                src: idx_found,
            });
            let init_v = self.materialize_vreg(init_addr, insts)?;
            self.emit_copy_bytes(init_v, elem_ptr, elem_size, insts);
        } else {
            insts.push(VmirInst::Mov8 {
                dst: res,
                src: idx_found,
            });
        }
        self.split_cur_block(insts, VmirTerm::Jump(done_bb), full_bb);
        insts.push(VmirInst::Const8 {
            dst: res,
            val: 0xFF,
        });
        self.split_cur_block(insts, VmirTerm::Jump(done_bb), done_bb);
        self.sp_bind(dst, VRegWidth::W8, res);
        Some(())
    }

    pub(in crate::vmir::isel) fn lower_pool_free(
        &mut self,
        pool_addr: ValueId,
        handle: ValueId,
        elem_size: u16,
        capacity: u16,
        site_id: u16,
        insts: &mut Vec<VmirInst>,
    ) -> Option<()> {
        let bm_off = pool_bm_off(elem_size, capacity)?;
        if let Some(&ValBinding::Const8(h)) = self.vals.get(&handle) {
            if u16::from(h) < capacity {
                let byte_off = u16::from(h >> 3);
                let mask_imm = 1u8 << (h & 7);
                let bm_raw = self.materialize_addr_plus_const(
                    pool_addr,
                    bm_off.checked_add(byte_off)?,
                    insts,
                )?;
                let bm_ptr = self.sp_mov16(RegClass::Ptr16, bm_raw, insts);
                if self.check_bounds {
                    let a_chk = self.sp_const8(RegClass::Acc8, mask_imm, insts);
                    let _ = self.emit_alu8_acc(
                        AluOp8::And,
                        a_chk,
                        VOp8::Ind {
                            base: bm_ptr,
                            disp: 0,
                        },
                        insts,
                    );
                    self.sp_panic_unless(Cond::NZ, PanicCode::InvalidHandle as u8, site_id, insts);
                }
                let a_inv = self.sp_const8(RegClass::Acc8, !mask_imm, insts);
                let cleared = self.emit_alu8_acc(
                    AluOp8::And,
                    a_inv,
                    VOp8::Ind {
                        base: bm_ptr,
                        disp: 0,
                    },
                    insts,
                );
                push_store_ind8(insts, bm_ptr, VOp8::VReg(cleared));
                return Some(());
            } else if self.check_bounds {
                self.emit_panic_call(PanicCode::InvalidHandle as u8, site_id, insts);
                return Some(());
            }
        }
        let h_v = self.materialize_vreg(handle, insts)?;
        if self.check_bounds {
            self.sp_cmp_imm8(h_v, capacity as u8, insts);
            self.sp_panic_unless(Cond::C, PanicCode::InvalidHandle as u8, site_id, insts);
        }
        let (bm_ptr, mask) = self
            .emit_pool_bitmap_addr_and_mask(pool_addr, bm_off, h_v, capacity, "pfree_sl", insts)?;
        if self.check_bounds {
            self.sp_test_mask_ind8(bm_ptr, mask, insts);
            self.sp_panic_unless(Cond::NZ, PanicCode::InvalidHandle as u8, site_id, insts);
        }
        // Clear alive bit directly with `cpl; and (hl); ld (hl), a` (no extra bitmap byte copy).
        let am = self.emit_mov8_to(mask, RegClass::Acc8, insts);
        let inv = self.vmir.new_vreg(RegClass::Acc8);
        insts.push(VmirInst::Cpl { dst: inv, src: am });
        let cleared = self.emit_alu8_acc(
            AluOp8::And,
            inv,
            VOp8::Ind {
                base: bm_ptr,
                disp: 0,
            },
            insts,
        );
        push_store_ind8(insts, bm_ptr, VOp8::VReg(cleared));
        Some(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(in crate::vmir::isel) fn lower_pool_elem_addr(
        &mut self,
        dst: ValueId,
        pool_addr: ValueId,
        handle: ValueId,
        elem_size: u16,
        capacity: u16,
        site_id: u16,
        insts: &mut Vec<VmirInst>,
    ) -> Option<()> {
        let bm_off = pool_bm_off(elem_size, capacity)?;
        let h_v = self.materialize_vreg(handle, insts)?;
        if self.check_bounds {
            self.sp_cmp_imm8(h_v, capacity as u8, insts);
            self.sp_panic_unless(Cond::C, PanicCode::InvalidHandle as u8, site_id, insts);
            let (bm_ptr, mask) = self.emit_pool_bitmap_addr_and_mask(
                pool_addr, bm_off, h_v, capacity, "pget_sl", insts,
            )?;
            self.sp_test_mask_ind8(bm_ptr, mask, insts);
            self.sp_panic_unless(Cond::NZ, PanicCode::InvalidHandle as u8, site_id, insts);
        }
        self.val_width.insert(dst, VRegWidth::W16);
        if elem_size == 0 {
            let b = self.vals.get(&pool_addr)?.clone();
            self.vals.insert(dst, b);
            return Some(());
        }
        let out = self.emit_scaled_slot_ptr(pool_addr, h_v, elem_size, capacity, insts)?;
        self.vals.insert(dst, ValBinding::VReg(out));
        Some(())
    }

    fn load_queue_meta(
        &mut self,
        queue_addr: ValueId,
        elem_size: u16,
        capacity: u16,
        insts: &mut Vec<VmirInst>,
    ) -> Option<(QueueMeta, u8)> {
        if capacity == 0 || !capacity.is_power_of_two() || capacity > 256 {
            return None;
        }
        let hd_off = elem_size.checked_mul(capacity)?;
        let tl_off = hd_off.checked_add(1)?;
        let mask = (capacity - 1) as u8;
        if let (Some(hb), Some(tb)) = (
            self.binding_plus_const(queue_addr, hd_off),
            self.binding_plus_const(queue_addr, tl_off),
        ) {
            let hd = self.emit_load_from_binding(hb.clone(), VRegWidth::W8, false, insts)?;
            let tl = self.emit_load_from_binding(tb.clone(), VRegWidth::W8, false, insts)?;
            return Some((
                QueueMeta {
                    hd,
                    tl,
                    hd_slot: QueueSlot::Binding(hb),
                    tl_slot: QueueSlot::Binding(tb),
                },
                mask,
            ));
        }
        let hp_raw = self.materialize_addr_plus_const(queue_addr, hd_off, insts)?;
        let hd_ptr = self.sp_mov16(RegClass::Ptr16, hp_raw, insts);
        let hd = self.sp_load_ind8(RegClass::Gpr8, hd_ptr, insts);
        let tl_ptr = self.sp_inc16(RegClass::Ptr16, hd_ptr, insts);
        let tl = self.sp_load_ind8(RegClass::Gpr8, tl_ptr, insts);
        Some((
            QueueMeta {
                hd,
                tl,
                hd_slot: QueueSlot::Ptr(hd_ptr),
                tl_slot: QueueSlot::Ptr(tl_ptr),
            },
            mask,
        ))
    }

    fn emit_queue_advance(&mut self, idx: VReg, mask: u8, insts: &mut Vec<VmirInst>) -> VReg {
        let inc = self.vmir.new_vreg(RegClass::Any8);
        insts.push(VmirInst::Inc8 { dst: inc, src: idx });
        if mask == 0xFF {
            return inc;
        }
        let a0 = self.emit_mov8_to(inc, RegClass::Acc8, insts);
        let a1 = self.emit_alu8_acc(AluOp8::And, a0, VOp8::Imm(mask), insts);
        self.emit_mov8_to(a1, RegClass::Any8, insts)
    }

    /// Commits `head`/`tail` after element access (SPSC ordering), sets `res = 1`, joins `done_bb`.
    fn finish_queue_op(
        &mut self,
        dst: ValueId,
        slot: QueueSlot,
        next_idx: VReg,
        res: VReg,
        done_bb: VBlockId,
        insts: &mut Vec<VmirInst>,
    ) -> Option<()> {
        match slot {
            QueueSlot::Binding(b) => {
                self.emit_store_vreg_to_binding(b, next_idx, VRegWidth::W8, insts)?;
            }
            QueueSlot::Ptr(p) => self.emit_store_vreg_ind(p, next_idx, VRegWidth::W8, insts),
        }
        insts.push(VmirInst::Const8 { dst: res, val: 1 });
        self.split_cur_block(insts, VmirTerm::Jump(done_bb), done_bb);
        self.sp_bind(dst, VRegWidth::W8, res);
        Some(())
    }

    /// Emits `cp lhs, rhs; jr nz, ok; res = 0; jr done; ok:` and switches into `ok`.
    fn emit_queue_guard_ne(
        &mut self,
        lhs: VReg,
        rhs: VReg,
        insts: &mut Vec<VmirInst>,
    ) -> (VReg, VBlockId) {
        let a_cmp = self.emit_mov8_to(lhs, RegClass::Acc8, insts);
        push_alu_flags(insts, AluOp8::Cp, a_cmp, VOp8::VReg(rhs));
        let res = self.vmir.new_vreg(RegClass::Any8);
        let [ok_bb, fail_bb, done_bb] = std::array::from_fn(|_| self.alloc_vbid());
        self.sp_branch(insts, Cond::NZ, ok_bb, fail_bb, fail_bb);
        insts.push(VmirInst::Const8 { dst: res, val: 0 });
        self.split_cur_block(insts, VmirTerm::Jump(done_bb), ok_bb);
        (res, done_bb)
    }

    pub(in crate::vmir::isel) fn lower_queue_push(
        &mut self,
        dst: ValueId,
        queue_addr: ValueId,
        val: ValueId,
        elem_ty: &IrType,
        capacity: u16,
        insts: &mut Vec<VmirInst>,
    ) -> Option<()> {
        let elem_size = self.program.type_size(elem_ty);
        if elem_size > 0 && !self.vals.contains_key(&val) {
            return None;
        }
        let (qm, mask) = self.load_queue_meta(queue_addr, elem_size, capacity, insts)?;
        let next_tl = self.emit_queue_advance(qm.tl, mask, insts);
        let (res, done_bb) = self.emit_queue_guard_ne(next_tl, qm.hd, insts);

        if elem_size > 0 {
            let slot_ptr =
                self.emit_scaled_slot_ptr(queue_addr, qm.tl, elem_size, capacity, insts)?;
            if is_scalar_32(self.program, elem_ty) {
                let pair = self.materialize_pair32(val, insts)?;
                self.emit_store_pair32_ind(slot_ptr, pair, false, insts);
            } else if elem_ty.is_scalar() && elem_size == 1 {
                // `slot_ptr` is `Ptr16`, so any 8-bit register or immediate stores directly.
                let src = self.materialize_vop8(val)?;
                push_store_ind8(insts, slot_ptr, src);
            } else if elem_ty.is_scalar() && elem_size == 2 {
                let v16 = self.materialize_vreg(val, insts)?;
                self.emit_store_vreg_ind(slot_ptr, v16, VRegWidth::W16, insts);
            } else {
                let src_ptr = self.materialize_vreg(val, insts)?;
                self.emit_copy_bytes(src_ptr, slot_ptr, elem_size, insts);
            }
        }
        self.finish_queue_op(dst, qm.tl_slot, next_tl, res, done_bb, insts)
    }

    pub(in crate::vmir::isel) fn lower_queue_pop(
        &mut self,
        dst: ValueId,
        queue_addr: ValueId,
        out_addr: ValueId,
        elem_size: u16,
        capacity: u16,
        insts: &mut Vec<VmirInst>,
    ) -> Option<()> {
        if elem_size > 0 && !self.vals.contains_key(&out_addr) {
            return None;
        }
        let (qm, mask) = self.load_queue_meta(queue_addr, elem_size, capacity, insts)?;
        let (res, done_bb) = self.emit_queue_guard_ne(qm.hd, qm.tl, insts);

        let next_hd = self.emit_queue_advance(qm.hd, mask, insts);
        if elem_size > 0 {
            let slot_ptr =
                self.emit_scaled_slot_ptr(queue_addr, qm.hd, elem_size, capacity, insts)?;
            match elem_size {
                1 | 2 => {
                    let (v, w) = if elem_size == 1 {
                        (
                            self.sp_load_ind8(RegClass::Any8, slot_ptr, insts),
                            VRegWidth::W8,
                        )
                    } else {
                        let v16 = self.vmir.new_vreg(RegClass::Gpr16);
                        insts.push(VmirInst::LoadInd16 {
                            dst: v16,
                            base: slot_ptr,
                            disp: 0,
                        });
                        (v16, VRegWidth::W16)
                    };
                    let out_b = self.vals.get(&out_addr)?.clone();
                    self.emit_store_vreg_to_binding(out_b, v, w, insts)?;
                }
                sz => {
                    let out_ptr = self.materialize_vreg(out_addr, insts)?;
                    self.emit_copy_bytes(slot_ptr, out_ptr, sz, insts);
                }
            }
        }
        self.finish_queue_op(dst, qm.hd_slot, next_hd, res, done_bb, insts)
    }

    pub(in crate::vmir::isel) fn lower_queue_is_empty(
        &mut self,
        dst: ValueId,
        queue_addr: ValueId,
        elem_size: u16,
        capacity: u16,
        insts: &mut Vec<VmirInst>,
    ) -> Option<()> {
        let (qm, _) = self.load_queue_meta(queue_addr, elem_size, capacity, insts)?;
        let a0 = self.emit_mov8_to(qm.hd, RegClass::Acc8, insts);
        let diff = self.emit_alu8_acc(AluOp8::Xor, a0, VOp8::VReg(qm.tl), insts);
        push_alu_flags(insts, AluOp8::Cp, diff, VOp8::Imm(1));
        let mask = self.emit_alu8_acc(AluOp8::Sbc, diff, VOp8::VReg(diff), insts);
        let bit = self.emit_alu8_acc(AluOp8::And, mask, VOp8::Imm(1), insts);
        let out = self.emit_mov8_to(bit, RegClass::Any8, insts);
        self.sp_bind(dst, VRegWidth::W8, out);
        Some(())
    }

    pub(in crate::vmir::isel) fn lower_queue_len(
        &mut self,
        dst: ValueId,
        queue_addr: ValueId,
        elem_size: u16,
        capacity: u16,
        insts: &mut Vec<VmirInst>,
    ) -> Option<()> {
        let (qm, mask) = self.load_queue_meta(queue_addr, elem_size, capacity, insts)?;
        let a0 = self.emit_mov8_to(qm.tl, RegClass::Acc8, insts);
        let diff = self.emit_alu8_acc(AluOp8::Sub, a0, VOp8::VReg(qm.hd), insts);
        let res_a = if mask == 0xFF {
            diff
        } else {
            self.emit_alu8_acc(AluOp8::And, diff, VOp8::Imm(mask), insts)
        };
        let out = self.emit_mov8_to(res_a, RegClass::Any8, insts);
        self.sp_bind(dst, VRegWidth::W8, out);
        Some(())
    }
}
