//! Scalar, local, memory, cast, call, and I/O instruction lowering for MIR -> VMIR.

use super::*;

impl<'a> IselCtx<'a> {
    pub(super) fn lower_inst(&mut self, inst: &IrInst, insts: &mut Vec<VmirInst>) -> Option<()> {
        match inst {
            IrInst::ConstInt { dst, ty, val } => {
                if is_scalar_32(self.program, ty) {
                    self.vals.insert(*dst, ValBinding::Const32(*val as u32));
                    return Some(());
                }
                let w = is_scalar_1_or_2(self.program, ty)?;
                self.val_width.insert(*dst, w);
                match w {
                    VRegWidth::W8 => {
                        self.vals.insert(*dst, ValBinding::Const8(*val as u8));
                    }
                    VRegWidth::W16 => {
                        self.vals.insert(*dst, ValBinding::Const16(*val as u16));
                    }
                }
                Some(())
            }
            IrInst::ConstBool { dst, val } => {
                self.val_width.insert(*dst, VRegWidth::W8);
                self.vals.insert(*dst, ValBinding::Const8(u8::from(*val)));
                Some(())
            }
            IrInst::AddrLocal { dst, slot } => {
                let &sid = self.slot_frame.get(slot)?;
                self.val_width.insert(*dst, VRegWidth::W16);
                self.vals.insert(*dst, ValBinding::FrameAddr(sid, 0));
                Some(())
            }
            IrInst::AddrGlobal { dst, global } => {
                self.val_width.insert(*dst, VRegWidth::W16);
                self.vals.insert(*dst, ValBinding::GlobalAddr(*global, 0));
                Some(())
            }
            IrInst::LoadLocal { dst, slot, ty } => {
                if is_scalar_32(self.program, ty) {
                    return self.lower_load_local_32(*dst, *slot, insts);
                }
                let w = is_scalar_1_or_2(self.program, ty)?;
                self.val_width.insert(*dst, w);
                if let Some(&fsid) = self.slot_frame.get(slot) {
                    let v = match w {
                        VRegWidth::W8 => {
                            let a = self.vmir.new_vreg(RegClass::Acc8);
                            insts.push(VmirInst::LoadFrame8 {
                                dst: a,
                                slot: fsid,
                                offset: 0,
                            });
                            let out = self.vmir.new_vreg(RegClass::Any8);
                            insts.push(VmirInst::Mov8 { dst: out, src: a });
                            out
                        }
                        VRegWidth::W16 => {
                            let r = self.vmir.new_vreg(RegClass::Any16);
                            insts.push(VmirInst::LoadFrame16 {
                                dst: r,
                                slot: fsid,
                                offset: 0,
                            });
                            r
                        }
                    };
                    self.vals.insert(*dst, ValBinding::VReg(v));
                } else {
                    let sv = *self.slot_vreg.get(slot)?;
                    if self.immutable_slots.contains(slot) || self.direct_load_vals.contains(dst) {
                        self.vals.insert(*dst, ValBinding::VReg(sv));
                    } else {
                        let tmp = self.vmir.new_vreg(match w {
                            VRegWidth::W8 => RegClass::Any8,
                            VRegWidth::W16 => RegClass::Any16,
                        });
                        match w {
                            VRegWidth::W8 => insts.push(VmirInst::Mov8 { dst: tmp, src: sv }),
                            VRegWidth::W16 => insts.push(VmirInst::Mov16 { dst: tmp, src: sv }),
                        }
                        self.vals.insert(*dst, ValBinding::VReg(tmp));
                    }
                }
                Some(())
            }
            IrInst::StoreLocal { slot, val, ty } => {
                if is_scalar_32(self.program, ty) {
                    return self.lower_store_local_32(*slot, *val, insts);
                }
                let w = is_scalar_1_or_2(self.program, ty)?;
                if let Some(&fsid) = self.slot_frame.get(slot) {
                    match w {
                        VRegWidth::W8 => {
                            let a = self.materialize_acc8(*val, insts)?;
                            insts.push(VmirInst::StoreFrame8 {
                                slot: fsid,
                                offset: 0,
                                src: a,
                            });
                        }
                        VRegWidth::W16 => {
                            let r = self.materialize_vreg(*val, insts)?;
                            insts.push(VmirInst::StoreFrame16 {
                                slot: fsid,
                                offset: 0,
                                src: r,
                            });
                        }
                    }
                } else {
                    let sv = *self.slot_vreg.get(slot)?;
                    self.emit_assign_val_to_vreg(sv, *val, w, insts)?;
                }
                Some(())
            }
            IrInst::FieldAddr {
                dst,
                base,
                byte_offset,
            } => {
                self.val_width.insert(*dst, VRegWidth::W16);
                let delta = i16::try_from(*byte_offset).ok()?;
                match self.vals.get(base)?.clone() {
                    ValBinding::GlobalAddr(gid, off) => {
                        let sum = off.checked_add(delta)?;
                        self.vals.insert(*dst, ValBinding::GlobalAddr(gid, sum));
                        return Some(());
                    }
                    ValBinding::FrameAddr(sid, off) => {
                        let sum = off.checked_add(delta)?;
                        self.vals.insert(*dst, ValBinding::FrameAddr(sid, sum));
                        return Some(());
                    }
                    ValBinding::IndexedPtr(ib, off) => {
                        if let Ok(d8) = i8::try_from(*byte_offset)
                            && let Some(sum) = off.checked_add(d8)
                            && sum > 0
                        {
                            self.vals.insert(*dst, ValBinding::IndexedPtr(ib, sum));
                            return Some(());
                        }
                    }
                    _ => {}
                }
                let vb = self.materialize_vreg(*base, insts)?;
                if *byte_offset == 0 {
                    self.vals.insert(*dst, ValBinding::VReg(vb));
                } else if self.can_use_index && *byte_offset <= 127 {
                    self.vals
                        .insert(*dst, ValBinding::IndexedPtr(vb, *byte_offset as i8));
                } else {
                    let out = self.emit_ptr_add_const(vb, *byte_offset, insts);
                    self.vals.insert(*dst, ValBinding::VReg(out));
                }
                Some(())
            }
            IrInst::IndexAddr {
                dst,
                base,
                index,
                elem_size,
                len,
                site_id,
            } => {
                if self.ix_hoisted_index_vals.contains(dst)
                    && let Some(ix_v) = self.ix_entry_vreg
                {
                    self.val_width.insert(*dst, VRegWidth::W16);
                    self.vals.insert(*dst, ValBinding::VReg(ix_v));
                    return Some(());
                }
                if self.check_bounds && *len > 0 {
                    self.emit_index_bounds_check(*index, *len, *site_id, insts)?;
                }
                self.val_width.insert(*dst, VRegWidth::W16);
                // Constant index folding into GlobalAddr / FrameAddr / IndexedPtr / Inc16!
                let const_idx = match self.vals.get(index) {
                    Some(ValBinding::Const8(b)) => Some(*b as u16),
                    Some(ValBinding::Const16(w)) => Some(*w),
                    Some(ValBinding::Const32(c)) => u16::try_from(*c).ok(),
                    _ => None,
                };
                if let Some(k) = const_idx
                    && let Some(byte_off) = k.checked_mul(*elem_size)
                    && let Ok(delta) = i16::try_from(byte_off)
                {
                    match self.vals.get(base)?.clone() {
                        ValBinding::GlobalAddr(gid, off) => {
                            let sum = off.checked_add(delta)?;
                            self.vals.insert(*dst, ValBinding::GlobalAddr(gid, sum));
                            return Some(());
                        }
                        ValBinding::FrameAddr(sid, off) => {
                            let sum = off.checked_add(delta)?;
                            self.vals.insert(*dst, ValBinding::FrameAddr(sid, sum));
                            return Some(());
                        }
                        ValBinding::IndexedPtr(ib, off) => {
                            if let Ok(d8) = i8::try_from(byte_off)
                                && let Some(sum) = off.checked_add(d8)
                                && sum > 0
                            {
                                self.vals.insert(*dst, ValBinding::IndexedPtr(ib, sum));
                                return Some(());
                            }
                        }
                        ValBinding::VReg(vb) => {
                            if byte_off == 0 {
                                self.vals.insert(*dst, ValBinding::VReg(vb));
                            } else if self.can_use_index && byte_off <= 127 {
                                self.vals
                                    .insert(*dst, ValBinding::IndexedPtr(vb, byte_off as i8));
                            } else {
                                let out = self.emit_ptr_add_const(vb, byte_off, insts);
                                self.vals.insert(*dst, ValBinding::VReg(out));
                            }
                            return Some(());
                        }
                        _ => {}
                    }
                }
                if *elem_size == 0 {
                    return None;
                }
                let mut idx16 = if self.is_bound_32(*index) {
                    self.materialize_pair32(*index, insts)?.0
                } else {
                    match *self.val_width.get(index)? {
                        VRegWidth::W8 => {
                            let lo = self.materialize_vreg(*index, insts)?;
                            let hi = self.vmir.new_vreg(RegClass::Gpr8);
                            insts.push(VmirInst::Const8 { dst: hi, val: 0 });
                            let pair = self.vmir.new_vreg(RegClass::Gpr16);
                            insts.push(VmirInst::PairJoin { dst: pair, hi, lo });
                            pair
                        }
                        VRegWidth::W16 => self.materialize_vreg(*index, insts)?,
                    }
                };
                if *elem_size > 1 {
                    if elem_size.is_power_of_two() && *elem_size <= 16 {
                        let shifts = elem_size.trailing_zeros();
                        let tmp = self.vmir.new_vreg(RegClass::Hl16);
                        insts.push(VmirInst::Mov16 {
                            dst: tmp,
                            src: idx16,
                        });
                        idx16 = tmp;
                        for _ in 0..shifts {
                            let next = self.vmir.new_vreg(RegClass::Hl16);
                            insts.push(VmirInst::Add16 {
                                dst: next,
                                lhs: idx16,
                                rhs: idx16,
                            });
                            idx16 = next;
                        }
                    } else {
                        idx16 = self.emit_scale_index_non_pow2(idx16, *elem_size, insts)?;
                    }
                }
                let vb = self.materialize_vreg(*base, insts)?;
                let out = self.vmir.new_vreg(RegClass::Ptr16);
                insts.push(VmirInst::Mov16 { dst: out, src: vb });
                let r_idx = self.vmir.new_vreg(RegClass::BcDe16);
                insts.push(VmirInst::Mov16 {
                    dst: r_idx,
                    src: idx16,
                });
                insts.push(VmirInst::Add16 {
                    dst: out,
                    lhs: out,
                    rhs: r_idx,
                });
                self.vals.insert(*dst, ValBinding::VReg(out));
                Some(())
            }
            IrInst::LoadPtr {
                dst,
                addr,
                ty,
                volatile,
            } => {
                if is_scalar_32(self.program, ty) {
                    return self.lower_load_ptr_32(*dst, *addr, *volatile, insts);
                }
                let w = is_scalar_1_or_2(self.program, ty)?;
                self.val_width.insert(*dst, w);
                let binding = self.vals.get(addr)?.clone();
                let res = self.emit_load_from_binding(binding, w, *volatile, insts)?;
                self.vals.insert(*dst, ValBinding::VReg(res));
                Some(())
            }
            IrInst::StorePtr {
                addr,
                val,
                ty,
                volatile,
            } => {
                if is_scalar_32(self.program, ty) {
                    return self.lower_store_ptr_32(*addr, *val, *volatile, insts);
                }
                self.lower_store_ptr(*addr, *val, ty, *volatile, insts)
            }
            IrInst::MakeSlice { dst, ptr, len, .. } => {
                self.lower_make_slice(*dst, *ptr, *len, insts)
            }
            IrInst::SlicePtr { dst, slice, .. } => self.lower_slice_ptr(*dst, *slice, insts),
            IrInst::SliceLen { dst, slice } => self.lower_slice_len(*dst, *slice, insts),
            IrInst::BinOp {
                dst,
                op,
                mode,
                ty,
                lhs,
                rhs,
                ..
            } => self.lower_binop(*dst, *op, *mode, ty, *lhs, *rhs, insts),
            IrInst::UnOp {
                dst,
                op,
                mode,
                ty,
                val,
                ..
            } => self.lower_unop(*dst, *op, *mode, ty, *val, insts),
            IrInst::Cast {
                dst,
                val,
                from_ty,
                to_ty,
            } => self.lower_cast(*dst, *val, from_ty, to_ty, insts),
            IrInst::FixedInt {
                dst,
                val,
                base,
                frac_bits,
            } => self.lower_fixed_int(*dst, *val, *base, *frac_bits, insts),
            IrInst::Select {
                dst,
                ty,
                cond,
                true_val,
                false_val,
            } => self.lower_select(*dst, ty, *cond, *true_val, *false_val, insts),
            IrInst::BitCount {
                dst,
                op,
                src_ty,
                val,
                non_zero,
            } => self.lower_bitcount(*dst, *op, *src_ty, *val, *non_zero, insts),
            IrInst::Call {
                dst, func, args, ..
            } => self.lower_call(*dst, *func, args, insts),
            IrInst::ExternCall {
                dst,
                extern_fn,
                args,
            } => {
                let ef = self.program.externs.get(*extern_fn as usize)?;
                if args.len() != ef.params.len() {
                    return None;
                }
                let mut v_args = Vec::with_capacity(args.len() + 1);
                for (i, &av) in args.iter().enumerate() {
                    let (_, ref pty, ref preg) = ef.params[i];
                    if is_scalar_32(self.program, pty) {
                        let (lo_loc, hi_loc) = parse_z80_pair32_locs(preg)?;
                        let (lo, hi) = self.materialize_pair32(av, insts)?;
                        v_args.push((lo, lo_loc));
                        v_args.push((hi, hi_loc));
                    } else {
                        let pw = is_scalar_1_or_2(self.program, pty)?;
                        let loc = parse_z80_phys_loc(preg, pw)?;
                        let vr = self.materialize_vreg(av, insts)?;
                        v_args.push((vr, loc));
                    }
                }
                let mut v_rets = Vec::new();
                if let Some(d) = *dst {
                    let (rty, rreg) = ef.ret.as_ref()?;
                    if is_scalar_32(self.program, rty) {
                        let (lo_loc, hi_loc) = parse_z80_pair32_locs(rreg)?;
                        let r_lo = self.vmir.new_vreg(RegClass::Any16);
                        let r_hi = self.vmir.new_vreg(RegClass::Any16);
                        v_rets.push((r_lo, lo_loc));
                        v_rets.push((r_hi, hi_loc));
                        self.vals.insert(d, ValBinding::Pair32(r_lo, r_hi));
                    } else {
                        let rw = is_scalar_1_or_2(self.program, rty)?;
                        let rloc = parse_z80_phys_loc(rreg, rw)?;
                        self.val_width.insert(d, rw);
                        let rv = self.vmir.new_vreg(match rw {
                            VRegWidth::W8 => RegClass::Any8,
                            VRegWidth::W16 => RegClass::Any16,
                        });
                        v_rets.push((rv, rloc));
                        self.vals.insert(d, ValBinding::VReg(rv));
                    }
                }
                let target = if let Some(addr) = ef.fixed_addr {
                    format!("0x{:04X}", addr as u16)
                } else {
                    ef.name.clone()
                };
                let clob = crate::regalloc::extern_clobber_mask(ef);
                insts.push(VmirInst::Call {
                    target,
                    args: v_args,
                    rets: v_rets,
                    clobbers: clob,
                });
                Some(())
            }
            IrInst::MemCopy {
                dst_addr,
                src_addr,
                len,
            } => {
                if *len == 0 {
                    return Some(());
                }
                let src = self.materialize_vreg(*src_addr, insts)?;
                let dst = self.materialize_vreg(*dst_addr, insts)?;
                if *len == 1 {
                    let tmp = self.vmir.new_vreg(RegClass::Acc8);
                    insts.push(VmirInst::LoadInd8 {
                        dst: tmp,
                        base: src,
                        disp: 0,
                    });
                    insts.push(VmirInst::StoreInd8 {
                        base: dst,
                        disp: 0,
                        src: VOp8::VReg(tmp),
                    });
                    return Some(());
                }
                self.emit_ldir(src, dst, *len, insts);
                Some(())
            }
            IrInst::MemSet { dst_addr, val, len } => {
                if *len == 0 {
                    return Some(());
                }
                let vop = self.materialize_vop8(*val)?;
                if *len == 1 {
                    let dst = self.materialize_vreg(*dst_addr, insts)?;
                    insts.push(VmirInst::StoreInd8 {
                        base: dst,
                        disp: 0,
                        src: vop,
                    });
                    return Some(());
                }
                // Short constant fills (2..16B): compact `djnz` loop (smaller & faster than `ldir`).
                if *len < 16 {
                    let ptr = self.vmir.new_vreg(RegClass::Ptr16);
                    self.emit_assign_val_to_vreg(ptr, *dst_addr, VRegWidth::W16, insts)?;
                    let cnt = self.vmir.new_vreg(RegClass::B8);
                    insts.push(VmirInst::Const8 {
                        dst: cnt,
                        val: *len as u8,
                    });
                    let lp_bb = self.alloc_vbid();
                    let done_bb = self.alloc_vbid();
                    self.split_cur_block(insts, VmirTerm::Jump(lp_bb), lp_bb);
                    insts.push(VmirInst::StoreInd8 {
                        base: ptr,
                        disp: 0,
                        src: vop,
                    });
                    insts.push(VmirInst::Inc16 { dst: ptr, src: ptr });
                    self.split_cur_block(
                        insts,
                        VmirTerm::Djnz {
                            counter_in: cnt,
                            counter_out: cnt,
                            target: lp_bb,
                            fallthrough: done_bb,
                        },
                        done_bb,
                    );
                    return Some(());
                }
                let dst = self.materialize_vreg(*dst_addr, insts)?;
                insts.push(VmirInst::StoreInd8 {
                    base: dst,
                    disp: 0,
                    src: vop,
                });
                let dst1 = self.emit_ptr_add_const(dst, 1, insts);
                self.emit_ldir(dst, dst1, *len - 1, insts);
                Some(())
            }
            IrInst::MemFill {
                dst_addr,
                elem_size,
                count,
            } => {
                if *count <= 1 || *elem_size == 0 {
                    return Some(());
                }
                let copy_bytes = (*count - 1).checked_mul(*elem_size)?;
                let dst = self.materialize_vreg(*dst_addr, insts)?;
                let dst_next = self.emit_ptr_add_const(dst, *elem_size, insts);
                self.emit_ldir(dst, dst_next, copy_bytes, insts);
                Some(())
            }
            IrInst::InlineAsm(asm) => self.lower_inline_asm(asm, insts),
            IrInst::CriticalEnter => self.lower_critical_enter_or_exit(true, insts),
            IrInst::CriticalExit => self.lower_critical_enter_or_exit(false, insts),
            IrInst::DelayCycles { cycles } => self.lower_delay_cycles(*cycles, insts),
            IrInst::Panic { code, site_id } => self.lower_panic(*code, *site_id, insts),
            IrInst::Assert {
                cond,
                site_id,
                kind,
            } => {
                let keep = match kind {
                    AssertKind::User => self.check_asserts,
                    AssertKind::Range => self.check_range,
                    AssertKind::Bounds => self.check_bounds,
                };
                if !keep {
                    return Some(());
                }
                self.lower_assert(*cond, *site_id, insts)
            }
            IrInst::Check {
                cond,
                site,
                code,
                kind,
            } => self.lower_check(*cond, *site, *code, *kind, insts),
            IrInst::AddrFn { dst, target } => self.lower_addr_fn(*dst, *target, insts),
            IrInst::CallIndirect {
                dst,
                addr,
                args,
                sig,
            } => self.lower_call_indirect(*dst, *addr, args, *sig, insts),
            IrInst::BcdCompare {
                dst,
                lhs,
                rhs,
                digits,
                op,
            } => self.lower_bcd_compare(*dst, *lhs, *rhs, *digits, *op, insts),
            IrInst::BcdRight {
                out,
                val,
                digits,
                amount,
            } => self.lower_bcd_right(*out, *val, *digits, *amount, insts),
            IrInst::BcdFromInt {
                out,
                val,
                int,
                digits,
            } => self.lower_bcd_from_int(*out, *val, *int, *digits, insts),
            IrInst::BcdChain {
                dst,
                out,
                lhs,
                rhs,
                digits,
                subtract,
            } => self.lower_bcd_chain(*dst, *out, *lhs, *rhs, *digits, *subtract, insts),
            IrInst::BcdChainConst {
                dst,
                out,
                lhs,
                imm0,
                digits,
                subtract,
                in_place,
            } => self.lower_bcd_chain_const(
                *dst, *out, *lhs, *imm0, *digits, *subtract, *in_place, insts,
            ),
            IrInst::BcdByte {
                dst,
                lhs,
                rhs,
                carry,
                subtract,
            } => self.lower_bcd_byte(*dst, *lhs, *rhs, *carry, *subtract, insts),
            IrInst::BcdShiftByte {
                dst,
                addr,
                carry,
                left,
            } => self.lower_bcd_shift_byte(*dst, *addr, *carry, *left, insts),
            IrInst::PoolAlloc {
                dst,
                pool_addr,
                init_addr,
                elem_size,
                capacity,
            } => self.lower_pool_alloc(*dst, *pool_addr, *init_addr, *elem_size, *capacity, insts),
            IrInst::PoolFree {
                pool_addr,
                handle,
                elem_size,
                capacity,
                site_id,
            } => self.lower_pool_free(*pool_addr, *handle, *elem_size, *capacity, *site_id, insts),
            IrInst::PoolElemAddr {
                dst,
                pool_addr,
                handle,
                elem_size,
                capacity,
                site_id,
            } => self.lower_pool_elem_addr(
                *dst, *pool_addr, *handle, *elem_size, *capacity, *site_id, insts,
            ),
            IrInst::QueuePush {
                dst,
                queue_addr,
                val,
                elem_ty,
                capacity,
            } => self.lower_queue_push(*dst, *queue_addr, *val, elem_ty, *capacity, insts),
            IrInst::QueuePop {
                dst,
                queue_addr,
                out_addr,
                elem_size,
                capacity,
            } => self.lower_queue_pop(*dst, *queue_addr, *out_addr, *elem_size, *capacity, insts),
            IrInst::QueueIsEmpty {
                dst,
                queue_addr,
                elem_size,
                capacity,
            } => self.lower_queue_is_empty(*dst, *queue_addr, *elem_size, *capacity, insts),
            IrInst::QueueLen {
                dst,
                queue_addr,
                elem_size,
                capacity,
            } => self.lower_queue_len(*dst, *queue_addr, *elem_size, *capacity, insts),
            IrInst::BankEnter {
                group,
                banks,
                needs_di,
            } => {
                if *needs_di {
                    insts.push(VmirInst::Di);
                }
                self.lower_bank_switch(group, banks, insts)?;
                Some(())
            }
            IrInst::BankExit {
                group,
                restore_banks,
                restore_ei,
            } => {
                self.lower_bank_switch(group, restore_banks, insts)?;
                if *restore_ei {
                    insts.push(VmirInst::Ei);
                }
                Some(())
            }
            IrInst::StateTag {
                dst,
                machine_addr,
                machine_id,
            } => self.lower_state_tag(*dst, *machine_addr, *machine_id, insts),
            IrInst::PortIn { dst, port } => {
                self.val_width.insert(*dst, VRegWidth::W8);
                let a = self.vmir.new_vreg(RegClass::Acc8);
                match self.vals.get(port)? {
                    ValBinding::Const8(b) => {
                        insts.push(VmirInst::PortIn { port: *b, dst: a });
                    }
                    ValBinding::Const16(w) if *w <= 255 => {
                        insts.push(VmirInst::PortIn {
                            port: *w as u8,
                            dst: a,
                        });
                    }
                    _ => {
                        let c = self.materialize_port_c(*port, insts)?;
                        insts.push(VmirInst::PortInReg { port: c, dst: a });
                    }
                }
                let out = self.vmir.new_vreg(RegClass::Any8);
                insts.push(VmirInst::Mov8 { dst: out, src: a });
                self.vals.insert(*dst, ValBinding::VReg(out));
                Some(())
            }
            IrInst::PortOut { port, val } => {
                match self.vals.get(port)? {
                    ValBinding::Const8(b) => {
                        let p = *b;
                        let a = self.materialize_acc8(*val, insts)?;
                        insts.push(VmirInst::PortOut { port: p, src: a });
                    }
                    ValBinding::Const16(w) if *w <= 255 => {
                        let p = *w as u8;
                        let a = self.materialize_acc8(*val, insts)?;
                        insts.push(VmirInst::PortOut { port: p, src: a });
                    }
                    _ => {
                        let c = self.materialize_port_c(*port, insts)?;
                        let a = self.materialize_acc8(*val, insts)?;
                        insts.push(VmirInst::PortOutReg { port: c, src: a });
                    }
                }
                Some(())
            }
            IrInst::StateDispatch {
                dst,
                machine_addr,
                machine_id,
                method,
                args,
            } => self.lower_state_dispatch(*dst, *machine_addr, *machine_id, method, args, insts),
            IrInst::StateTransition {
                machine_addr,
                machine_id,
                from_state,
                to_state,
                field_vals,
                site_id,
            } => self.lower_state_transition(
                *machine_addr,
                *machine_id,
                *from_state,
                *to_state,
                field_vals,
                *site_id,
                insts,
            ),
            _ => None,
        }
    }

    fn lower_call(
        &mut self,
        dst: Option<ValueId>,
        func: u32,
        args: &[ValueId],
        insts: &mut Vec<VmirInst>,
    ) -> Option<()> {
        let callee = self.program.functions.get(func as usize)?;
        let callee_fa = self.all_fns.get(func as usize)?;

        let mut ix_fast_arg: Option<VReg> = None;
        let mut skip_idx: Option<usize> = None;
        if callee_fa.uses_ix_static_only_fast(self.check_bounds) {
            let ix_res = self
                .program
                .target
                .as_ref()
                .is_some_and(|t| t.reserved_regs.iter().any(|r| r.eq_ignore_ascii_case("ix")));
            if !self.can_use_index || ix_res {
                return None;
            }
            let callee_ise = callee_fa.ix_static_elem.as_ref()?;
            let idx_slot = callee_ise.hoist_param?;
            let idx_pi = idx_slot as usize;
            let idx_arg_val = *args.get(idx_pi)?;
            skip_idx = callee_ise.hoist_param_dead_in_body.then_some(idx_pi);

            let reused = self.ix_entry_vreg.filter(|_| {
                self.fa.ix_static_elem.as_ref().is_some_and(|my_ise| {
                    my_ise.global == callee_ise.global
                        && my_ise.base_offset == callee_ise.base_offset
                        && my_ise.elem_size == callee_ise.elem_size
                        && my_ise.hoist_param.is_some_and(|my_hp| {
                            my_ise.hoist_param_vals.contains(&idx_arg_val)
                                || self.slot_vreg.get(&my_hp).copied().is_some_and(|sv| {
                                    matches!(
                                        self.vals.get(&idx_arg_val),
                                        Some(ValBinding::VReg(v)) if *v == sv
                                    )
                                })
                        })
                })
            });
            let ix_v = if let Some(my_ix) = reused {
                my_ix
            } else {
                self.emit_ix_static_elem_addr(callee_ise, idx_arg_val, insts)?
            };
            ix_fast_arg = Some(ix_v);
        }

        // Write Uchiguri RAM-passed parameters before pushing stack args (uses A/HL without SP).
        for (pi, &av) in args.iter().enumerate() {
            if skip_idx == Some(pi) || callee.fixed_abi_stack_params.contains(&pi) {
                continue;
            }
            let p_local = callee.locals.get(pi)?;
            if is_scalar_32(self.program, &p_local.ty) {
                if pi == 0 {
                    continue;
                }
                let (lo, hi) = self.materialize_pair32(av, insts)?;
                let sym = format!("__aun_vmir_p{}_{}", callee.id, p_local.id);
                insts.push(VmirInst::StoreMem16 {
                    addr: SymExpr::Sym(sym.clone()),
                    src: lo,
                });
                insts.push(VmirInst::StoreMem16 {
                    addr: SymExpr::SymOffset(sym, 2),
                    src: hi,
                });
            } else if abi_param_loc(self.program, callee, callee_fa, pi).is_none() {
                let pw = is_scalar_1_or_2(self.program, &p_local.ty)?;
                let addr = SymExpr::Sym(format!("__aun_vmir_p{}_{}", callee.id, p_local.id));
                match pw {
                    VRegWidth::W8 => {
                        let a = self.materialize_acc8(av, insts)?;
                        insts.push(VmirInst::StoreMem8 { addr, src: a });
                    }
                    VRegWidth::W16 => {
                        let vr = self.materialize_vreg(av, insts)?;
                        insts.push(VmirInst::StoreMem16 { addr, src: vr });
                    }
                }
            }
        }

        // Push `fixed_abi_stack_params` (`in stack`) right-to-left before register arg setup.
        for &p_idx in callee.fixed_abi_stack_params.iter().rev() {
            let av = *args.get(p_idx)?;
            let p_local = callee.locals.get(p_idx)?;
            if is_scalar_32(self.program, &p_local.ty) {
                let (lo, hi) = self.materialize_pair32(av, insts)?;
                insts.push(VmirInst::Push16(hi));
                insts.push(VmirInst::Push16(lo));
            } else {
                match is_scalar_1_or_2(self.program, &p_local.ty)? {
                    VRegWidth::W8 => {
                        let a = self.materialize_acc8(av, insts)?;
                        insts.push(VmirInst::PushByte8(a));
                    }
                    VRegWidth::W16 => {
                        let v = self.materialize_vreg(av, insts)?;
                        insts.push(VmirInst::Push16(v));
                    }
                }
            }
        }

        let mut v_args = Vec::with_capacity(args.len() + 2);
        if let Some(ix_v) = ix_fast_arg {
            v_args.push((ix_v, PhysLoc::Reg16(PhysReg16::IX)));
        }
        for (pi, &av) in args.iter().enumerate() {
            if skip_idx == Some(pi) || callee.fixed_abi_stack_params.contains(&pi) {
                continue;
            }
            let p_local = callee.locals.get(pi)?;
            if is_scalar_32(self.program, &p_local.ty) {
                if pi == 0 {
                    let (lo, hi) = self.materialize_pair32(av, insts)?;
                    v_args.push((lo, PhysLoc::Reg16(PhysReg16::DE)));
                    v_args.push((hi, PhysLoc::Reg16(PhysReg16::HL)));
                }
            } else if let Some(loc) = abi_param_loc(self.program, callee, callee_fa, pi) {
                let vr = self.materialize_vreg(av, insts)?;
                v_args.push((vr, loc));
            }
        }

        let mut v_rets = Vec::new();
        if let Some(d) = dst {
            if is_scalar_32(self.program, &callee.ret_ty) {
                let r_lo = self.vmir.new_vreg(RegClass::Any16);
                let r_hi = self.vmir.new_vreg(RegClass::Any16);
                v_rets.push((r_lo, PhysLoc::Reg16(PhysReg16::DE)));
                v_rets.push((r_hi, PhysLoc::Reg16(PhysReg16::HL)));
                self.vals.insert(d, ValBinding::Pair32(r_lo, r_hi));
            } else {
                let ret_loc = abi_ret_loc(self.program, &callee.ret_ty)??;
                let rw = is_scalar_1_or_2(self.program, &callee.ret_ty)?;
                self.val_width.insert(d, rw);
                let rv = self.vmir.new_vreg(match rw {
                    VRegWidth::W8 => RegClass::Any8,
                    VRegWidth::W16 => RegClass::Any16,
                });
                v_rets.push((rv, ret_loc));
                self.vals.insert(d, ValBinding::VReg(rv));
            }
        }
        let clob = self
            .fn_clobbers
            .get(func as usize)
            .copied()
            .unwrap_or(RegMask::ALL);
        insts.push(VmirInst::Call {
            target: z80_sym(&callee.name),
            args: v_args,
            rets: v_rets,
            clobbers: clob,
        });
        Some(())
    }

    fn emit_ix_static_elem_addr(
        &mut self,
        callee_ise: &crate::analysis::IxStaticElem,
        idx_val: ValueId,
        insts: &mut Vec<VmirInst>,
    ) -> Option<VReg> {
        let const_idx = match self.vals.get(&idx_val) {
            Some(ValBinding::Const8(b)) => Some(u16::from(*b)),
            Some(ValBinding::Const16(w)) => Some(*w),
            Some(ValBinding::Const32(c)) => u16::try_from(*c).ok(),
            _ => None,
        };
        if let Some(k) = const_idx
            && let Some(byte_off) = k.checked_mul(callee_ise.elem_size)
            && let Some(total_off) = callee_ise.base_offset.checked_add(byte_off)
            && let Ok(off16) = i16::try_from(total_off)
        {
            let dst = self.vmir.new_vreg(RegClass::Ptr16);
            insts.push(VmirInst::Const16 {
                dst,
                val: self.global_sym(callee_ise.global, off16),
            });
            return Some(dst);
        }
        if callee_ise.elem_size == 0 {
            let dst = self.vmir.new_vreg(RegClass::Ptr16);
            insts.push(VmirInst::Const16 {
                dst,
                val: self.global_sym(callee_ise.global, callee_ise.base_offset as i16),
            });
            return Some(dst);
        }
        let idx16 = if self.is_bound_32(idx_val) {
            self.materialize_pair32(idx_val, insts)?.0
        } else {
            match *self.val_width.get(&idx_val)? {
                VRegWidth::W8 => {
                    let lo = self.materialize_vreg(idx_val, insts)?;
                    self.emit_ext8_to_16(lo, false, insts)
                }
                VRegWidth::W16 => self.materialize_vreg(idx_val, insts)?,
            }
        };
        let scaled = if callee_ise.elem_size == 1 {
            idx16
        } else {
            self.emit_scale_index_non_pow2(idx16, callee_ise.elem_size, insts)?
        };
        let out = self.vmir.new_vreg(RegClass::Ptr16);
        insts.push(VmirInst::Const16 {
            dst: out,
            val: self.global_sym(callee_ise.global, callee_ise.base_offset as i16),
        });
        let rhs = self.vmir.new_vreg(RegClass::BcDe16);
        insts.push(VmirInst::Mov16 {
            dst: rhs,
            src: scaled,
        });
        insts.push(VmirInst::Add16 {
            dst: out,
            lhs: out,
            rhs,
        });
        Some(out)
    }

    pub(super) fn emit_ldir(
        &mut self,
        src: VReg,
        dst: VReg,
        count: u16,
        insts: &mut Vec<VmirInst>,
    ) {
        let cnt = self.vmir.new_vreg(RegClass::Any16);
        insts.push(VmirInst::Const16 {
            dst: cnt,
            val: SymExpr::Addr(count),
        });
        insts.push(VmirInst::InlineAsm {
            template: "ldir".to_string(),
            uses: vec![
                (src, PhysLoc::Reg16(PhysReg16::HL)),
                (dst, PhysLoc::Reg16(PhysReg16::DE)),
                (cnt, PhysLoc::Reg16(PhysReg16::BC)),
            ],
            defs: Vec::new(),
            clobbers: RegMask::BC.union(RegMask::DE).union(RegMask::HL),
        });
    }

    pub(super) fn emit_mov8_to(
        &mut self,
        src: VReg,
        cls: RegClass,
        insts: &mut Vec<VmirInst>,
    ) -> VReg {
        let dst = self.vmir.new_vreg(cls);
        insts.push(VmirInst::Mov8 { dst, src });
        dst
    }

    pub(super) fn emit_alu8_acc(
        &mut self,
        op: AluOp8,
        lhs: VReg,
        rhs: VOp8,
        insts: &mut Vec<VmirInst>,
    ) -> VReg {
        let dst = self.vmir.new_vreg(RegClass::Acc8);
        insts.push(VmirInst::Alu8 {
            op,
            dst: Some(dst),
            lhs,
            rhs,
        });
        dst
    }

    pub(super) fn emit_load_from_binding(
        &mut self,
        binding: ValBinding,
        w: VRegWidth,
        volatile: bool,
        insts: &mut Vec<VmirInst>,
    ) -> Option<VReg> {
        match binding {
            ValBinding::GlobalAddr(gid, off) => {
                let sym = self.global_sym(gid, off);
                Some(self.emit_load_mem_sym(sym, w, volatile, insts))
            }
            ValBinding::Const16(abs_addr) => {
                Some(self.emit_load_mem_sym(SymExpr::Addr(abs_addr), w, volatile, insts))
            }
            ValBinding::FrameAddr(sid, off) => Some(match w {
                VRegWidth::W8 => {
                    let a = self.vmir.new_vreg(RegClass::Acc8);
                    emit_volatile(insts, volatile, |i| {
                        i.push(VmirInst::LoadFrame8 {
                            dst: a,
                            slot: sid,
                            offset: off,
                        });
                    });
                    self.emit_mov8_to(a, RegClass::Any8, insts)
                }
                VRegWidth::W16 => {
                    let r = self.vmir.new_vreg(RegClass::Any16);
                    emit_volatile(insts, volatile, |i| {
                        i.push(VmirInst::LoadFrame16 {
                            dst: r,
                            slot: sid,
                            offset: off,
                        });
                    });
                    r
                }
            }),
            ValBinding::IndexedPtr(ib, disp) => match w {
                VRegWidth::W8 => {
                    let res = self.vmir.new_vreg(RegClass::Any8);
                    emit_volatile(insts, volatile, |i| {
                        i.push(VmirInst::LoadInd8 {
                            dst: res,
                            base: ib,
                            disp,
                        });
                    });
                    Some(res)
                }
                VRegWidth::W16 if disp <= 126 => {
                    let res = self.vmir.new_vreg(RegClass::Gpr16);
                    emit_volatile(insts, volatile, |i| {
                        i.push(VmirInst::LoadInd16 {
                            dst: res,
                            base: ib,
                            disp,
                        });
                    });
                    Some(res)
                }
                _ => {
                    let off = u16::try_from(disp).ok()?;
                    let base = self.emit_ptr_add_const(ib, off, insts);
                    Some(self.emit_load_ind_vreg(base, w, volatile, insts))
                }
            },
            ValBinding::FnAddr(fid) => {
                let sym = z80_sym(&self.program.functions.get(fid as usize)?.name);
                Some(self.emit_load_mem_sym(SymExpr::Sym(sym), w, volatile, insts))
            }
            ValBinding::VReg(base) => Some(self.emit_load_ind_vreg(base, w, volatile, insts)),
            ValBinding::Const8(_)
            | ValBinding::Pair32(_, _)
            | ValBinding::Const32(_)
            | ValBinding::ConstSlice(_, _) => None,
        }
    }

    fn emit_load_ind_vreg(
        &mut self,
        base: VReg,
        w: VRegWidth,
        volatile: bool,
        insts: &mut Vec<VmirInst>,
    ) -> VReg {
        match w {
            VRegWidth::W8 => {
                // Load through Acc8 so `base` stays `Any16` (`BC`/`DE`/`HL`/`BC'`/`DE'`/`HL'`
                // all work as 1B stream pointers via `ld a, (bc)` / `ld a, (de)` / `ld a, (hl)`).
                let a = self.vmir.new_vreg(RegClass::Acc8);
                emit_volatile(insts, volatile, |i| {
                    i.push(VmirInst::LoadInd8 {
                        dst: a,
                        base,
                        disp: 0,
                    });
                });
                self.emit_mov8_to(a, RegClass::Any8, insts)
            }
            VRegWidth::W16 => {
                let lo = self.vmir.new_vreg(RegClass::Gpr8);
                let base1 = self.vmir.new_vreg(RegClass::Ptr16);
                let hi = self.vmir.new_vreg(RegClass::Gpr8);
                emit_volatile(insts, volatile, |i| {
                    i.push(VmirInst::LoadInd8 {
                        dst: lo,
                        base,
                        disp: 0,
                    });
                    i.push(VmirInst::Inc16 {
                        dst: base1,
                        src: base,
                    });
                    i.push(VmirInst::LoadInd8 {
                        dst: hi,
                        base: base1,
                        disp: 0,
                    });
                });
                let res = self.vmir.new_vreg(RegClass::Gpr16);
                insts.push(VmirInst::PairJoin { dst: res, hi, lo });
                res
            }
        }
    }

    fn lower_store_ptr(
        &mut self,
        addr: ValueId,
        val: ValueId,
        ty: &IrType,
        volatile: bool,
        insts: &mut Vec<VmirInst>,
    ) -> Option<()> {
        let w = is_scalar_1_or_2(self.program, ty)?;
        match self.vals.get(&addr)?.clone() {
            ValBinding::GlobalAddr(gid, off) => {
                let sym = self.global_sym(gid, off);
                return self.emit_store_mem_sym(sym, val, w, volatile, insts);
            }
            ValBinding::Const16(abs_addr) => {
                return self.emit_store_mem_sym(SymExpr::Addr(abs_addr), val, w, volatile, insts);
            }
            ValBinding::FrameAddr(sid, off) => {
                match w {
                    VRegWidth::W8 => {
                        let a = self.materialize_acc8(val, insts)?;
                        emit_volatile(insts, volatile, |i| {
                            i.push(VmirInst::StoreFrame8 {
                                slot: sid,
                                offset: off,
                                src: a,
                            });
                        });
                    }
                    VRegWidth::W16 => {
                        let r = self.materialize_vreg(val, insts)?;
                        emit_volatile(insts, volatile, |i| {
                            i.push(VmirInst::StoreFrame16 {
                                slot: sid,
                                offset: off,
                                src: r,
                            });
                        });
                    }
                }
                return Some(());
            }
            ValBinding::IndexedPtr(ib, disp) => match w {
                VRegWidth::W8 => {
                    let src = self.materialize_vop8(val)?;
                    emit_volatile(insts, volatile, |i| {
                        i.push(VmirInst::StoreInd8 {
                            base: ib,
                            disp,
                            src,
                        });
                    });
                    return Some(());
                }
                VRegWidth::W16 if disp <= 126 => {
                    let v = self.materialize_vreg(val, insts)?;
                    emit_volatile(insts, volatile, |i| {
                        i.push(VmirInst::StoreInd16 {
                            base: ib,
                            disp,
                            src: v,
                        });
                    });
                    return Some(());
                }
                _ => {}
            },
            _ => {}
        }
        let base = self.materialize_vreg(addr, insts)?;
        match w {
            VRegWidth::W8 => {
                // Store non-immediate values through `Acc8` so `base` stays `Any16`
                // (`ld (bc), a` / `ld (de), a` / `ld (hl), a` in main or shadow banks).
                let src = match self.vals.get(&val) {
                    Some(ValBinding::Const8(b)) => VOp8::Imm(*b),
                    _ => VOp8::VReg(self.materialize_acc8(val, insts)?),
                };
                emit_volatile(insts, volatile, |i| {
                    i.push(VmirInst::StoreInd8 { base, disp: 0, src });
                });
            }
            VRegWidth::W16 => {
                let v = self.materialize_vreg(val, insts)?;
                let (hi, lo) = self.emit_pair_split(v, insts);
                let base1 = self.vmir.new_vreg(RegClass::Ptr16);
                emit_volatile(insts, volatile, |i| {
                    i.push(VmirInst::StoreInd8 {
                        base,
                        disp: 0,
                        src: VOp8::VReg(lo),
                    });
                    i.push(VmirInst::Inc16 {
                        dst: base1,
                        src: base,
                    });
                    i.push(VmirInst::StoreInd8 {
                        base: base1,
                        disp: 0,
                        src: VOp8::VReg(hi),
                    });
                });
            }
        }
        Some(())
    }

    fn emit_assign_val_to_vreg(
        &mut self,
        dst: VReg,
        val: ValueId,
        w: VRegWidth,
        insts: &mut Vec<VmirInst>,
    ) -> Option<()> {
        match self.vals.get(&val)?.clone() {
            ValBinding::Const8(b) if w == VRegWidth::W8 => {
                insts.push(VmirInst::Const8 { dst, val: b });
            }
            ValBinding::Const16(c) if w == VRegWidth::W16 => {
                insts.push(VmirInst::Const16 {
                    dst,
                    val: SymExpr::Addr(c),
                });
            }
            ValBinding::GlobalAddr(gid, off) if w == VRegWidth::W16 => {
                let sym = self.global_sym(gid, off);
                insts.push(VmirInst::Const16 { dst, val: sym });
            }
            ValBinding::FrameAddr(sid, off) if w == VRegWidth::W16 => {
                insts.push(VmirInst::FrameAddr {
                    dst,
                    slot: sid,
                    offset: off,
                });
            }
            _ => {
                let v = self.materialize_vreg(val, insts)?;
                match w {
                    VRegWidth::W8 => insts.push(VmirInst::Mov8 { dst, src: v }),
                    VRegWidth::W16 => insts.push(VmirInst::Mov16 { dst, src: v }),
                }
            }
        }
        Some(())
    }

    fn emit_load_mem_sym(
        &mut self,
        addr: SymExpr,
        w: VRegWidth,
        volatile: bool,
        insts: &mut Vec<VmirInst>,
    ) -> VReg {
        match w {
            VRegWidth::W8 => {
                let a = self.vmir.new_vreg(RegClass::Acc8);
                emit_volatile(insts, volatile, |i| {
                    i.push(VmirInst::LoadMem8 { dst: a, addr });
                });
                self.emit_mov8_to(a, RegClass::Any8, insts)
            }
            VRegWidth::W16 => {
                let r = self.vmir.new_vreg(RegClass::Any16);
                emit_volatile(insts, volatile, |i| {
                    i.push(VmirInst::LoadMem16 { dst: r, addr });
                });
                r
            }
        }
    }

    fn emit_store_mem_sym(
        &mut self,
        addr: SymExpr,
        val: ValueId,
        w: VRegWidth,
        volatile: bool,
        insts: &mut Vec<VmirInst>,
    ) -> Option<()> {
        match w {
            VRegWidth::W8 => {
                let a = self.materialize_acc8(val, insts)?;
                emit_volatile(insts, volatile, |i| {
                    i.push(VmirInst::StoreMem8 { addr, src: a });
                });
            }
            VRegWidth::W16 => {
                let r = self.materialize_vreg(val, insts)?;
                emit_volatile(insts, volatile, |i| {
                    i.push(VmirInst::StoreMem16 { addr, src: r });
                });
            }
        }
        Some(())
    }

    pub(super) fn emit_ext8_to_16(
        &mut self,
        val: VReg,
        signed: bool,
        insts: &mut Vec<VmirInst>,
    ) -> VReg {
        let (hi, lo) = if signed {
            let lo = self.emit_mov8_to(val, RegClass::Gpr8, insts);
            let a_sign = self.emit_sign_mask_acc8(val, insts);
            let hi = self.emit_mov8_to(a_sign, RegClass::Gpr8, insts);
            (hi, lo)
        } else {
            let hi = self.vmir.new_vreg(RegClass::Gpr8);
            insts.push(VmirInst::Const8 { dst: hi, val: 0 });
            (hi, val)
        };
        let out = self.vmir.new_vreg(RegClass::Gpr16);
        insts.push(VmirInst::PairJoin { dst: out, hi, lo });
        out
    }

    pub(super) fn emit_const_shl8_pub(
        &mut self,
        src: VReg,
        k: u8,
        insts: &mut Vec<VmirInst>,
    ) -> VReg {
        self.emit_const_shl8(src, k, insts)
    }

    pub(super) fn emit_const_shr16_pub(
        &mut self,
        src: VReg,
        k: u8,
        signed: bool,
        insts: &mut Vec<VmirInst>,
    ) -> VReg {
        self.emit_const_shr16(src, k, signed, insts)
    }

    fn emit_const_shl8(&mut self, src: VReg, k: u8, insts: &mut Vec<VmirInst>) -> VReg {
        match k {
            0 => src,
            1..=4 => {
                let mut cur = self.emit_mov8_to(src, RegClass::Acc8, insts);
                for _ in 0..k {
                    cur = self.emit_alu8_acc(AluOp8::Add, cur, VOp8::VReg(cur), insts);
                }
                self.emit_mov8_to(cur, RegClass::Any8, insts)
            }
            5..=7 => {
                let mut cur = self.emit_mov8_to(src, RegClass::Acc8, insts);
                for _ in 0..(8 - k) {
                    let next = self.vmir.new_vreg(RegClass::Acc8);
                    insts.push(VmirInst::Rrca {
                        dst: next,
                        src: cur,
                    });
                    cur = next;
                }
                let masked = self.emit_alu8_acc(AluOp8::And, cur, VOp8::Imm(0xFFu8 << k), insts);
                self.emit_mov8_to(masked, RegClass::Any8, insts)
            }
            _ => {
                let z = self.vmir.new_vreg(RegClass::Any8);
                insts.push(VmirInst::Const8 { dst: z, val: 0 });
                z
            }
        }
    }

    pub(super) fn emit_const_shr8(
        &mut self,
        src: VReg,
        k: u8,
        signed: bool,
        insts: &mut Vec<VmirInst>,
    ) -> VReg {
        if k == 0 {
            return src;
        }
        if k >= 8 || (signed && k == 7) {
            if !signed {
                let z = self.vmir.new_vreg(RegClass::Any8);
                insts.push(VmirInst::Const8 { dst: z, val: 0 });
                return z;
            }
            let a_sign = self.emit_sign_mask_acc8(src, insts);
            return self.emit_mov8_to(a_sign, RegClass::Any8, insts);
        }
        if !signed && k >= 5 {
            let mut cur = self.emit_mov8_to(src, RegClass::Acc8, insts);
            for _ in 0..(8 - k) {
                let next = self.vmir.new_vreg(RegClass::Acc8);
                insts.push(VmirInst::Rlca {
                    dst: next,
                    src: cur,
                });
                cur = next;
            }
            let masked = self.emit_alu8_acc(AluOp8::And, cur, VOp8::Imm(0xFFu8 >> k), insts);
            return self.emit_mov8_to(masked, RegClass::Any8, insts);
        }
        let op = if signed { ShiftOp::Sra } else { ShiftOp::Srl };
        let mut cur = self.emit_mov8_to(src, RegClass::Any8, insts);
        for _ in 0..k {
            let next = self.vmir.new_vreg(RegClass::Any8);
            insts.push(VmirInst::Shift8 {
                op,
                dst: next,
                src: cur,
            });
            cur = next;
        }
        cur
    }

    pub(super) fn emit_const_shl16(&mut self, src: VReg, k: u8, insts: &mut Vec<VmirInst>) -> VReg {
        match k {
            0 => src,
            1..=7 => {
                let mut cur = self.vmir.new_vreg(RegClass::Hl16);
                insts.push(VmirInst::Mov16 { dst: cur, src });
                for _ in 0..k {
                    let next = self.vmir.new_vreg(RegClass::Hl16);
                    insts.push(VmirInst::Add16 {
                        dst: next,
                        lhs: cur,
                        rhs: cur,
                    });
                    cur = next;
                }
                cur
            }
            8..=15 => {
                let (_, lo_old) = self.emit_pair_split(src, insts);
                let new_hi = self.emit_const_shl8(lo_old, k - 8, insts);
                let zero = self.vmir.new_vreg(RegClass::Gpr8);
                insts.push(VmirInst::Const8 { dst: zero, val: 0 });
                let out = self.vmir.new_vreg(RegClass::Gpr16);
                insts.push(VmirInst::PairJoin {
                    dst: out,
                    hi: new_hi,
                    lo: zero,
                });
                out
            }
            _ => {
                let z = self.vmir.new_vreg(RegClass::Any16);
                insts.push(VmirInst::Const16 {
                    dst: z,
                    val: SymExpr::Addr(0),
                });
                z
            }
        }
    }

    fn emit_const_shr16(
        &mut self,
        src: VReg,
        k: u8,
        signed: bool,
        insts: &mut Vec<VmirInst>,
    ) -> VReg {
        if k == 0 {
            return src;
        }
        if k >= 16 && !signed {
            let z = self.vmir.new_vreg(RegClass::Any16);
            insts.push(VmirInst::Const16 {
                dst: z,
                val: SymExpr::Addr(0),
            });
            return z;
        }
        let (mut hi, mut lo) = self.emit_pair_split(src, insts);
        if signed && k >= 15 {
            let sign = self.emit_const_shr8(hi, 8, true, insts);
            let out = self.vmir.new_vreg(RegClass::Gpr16);
            insts.push(VmirInst::PairJoin {
                dst: out,
                hi: sign,
                lo: sign,
            });
            return out;
        }
        if k >= 8 {
            let shifted = self.emit_const_shr8(hi, k - 8, signed, insts);
            return self.emit_ext8_to_16(shifted, signed, insts);
        }
        let hi_op = if signed { ShiftOp::Sra } else { ShiftOp::Srl };
        if k <= 3 {
            for _ in 0..k {
                let next_hi = self.vmir.new_vreg(RegClass::Gpr8);
                insts.push(VmirInst::Shift8 {
                    op: hi_op,
                    dst: next_hi,
                    src: hi,
                });
                let next_lo = self.vmir.new_vreg(RegClass::Gpr8);
                insts.push(VmirInst::Shift8 {
                    op: ShiftOp::Rr,
                    dst: next_lo,
                    src: lo,
                });
                hi = next_hi;
                lo = next_lo;
            }
        } else {
            let cnt = self.vmir.new_vreg(RegClass::B8);
            insts.push(VmirInst::Const8 { dst: cnt, val: k });
            let lp_bb = self.alloc_vbid();
            let done_bb = self.alloc_vbid();
            self.split_cur_block(insts, VmirTerm::Jump(lp_bb), lp_bb);
            insts.push(VmirInst::Shift8 {
                op: hi_op,
                dst: hi,
                src: hi,
            });
            insts.push(VmirInst::Shift8 {
                op: ShiftOp::Rr,
                dst: lo,
                src: lo,
            });
            self.split_cur_block(
                insts,
                VmirTerm::Djnz {
                    counter_in: cnt,
                    counter_out: cnt,
                    target: lp_bb,
                    fallthrough: done_bb,
                },
                done_bb,
            );
        }
        let out = self.vmir.new_vreg(RegClass::Gpr16);
        insts.push(VmirInst::PairJoin { dst: out, hi, lo });
        out
    }

    fn lower_cast(
        &mut self,
        dst: ValueId,
        val: ValueId,
        from_ty: &IrType,
        to_ty: &IrType,
        insts: &mut Vec<VmirInst>,
    ) -> Option<()> {
        if is_scalar_32(self.program, from_ty) || is_scalar_32(self.program, to_ty) {
            return self.lower_cast_32(dst, val, from_ty, to_ty, insts);
        }
        let fw = is_scalar_1_or_2(self.program, from_ty)?;
        let tw = is_scalar_1_or_2(self.program, to_ty)?;
        self.val_width.insert(dst, tw);

        if *to_ty == IrType::Bool && *from_ty != IrType::Bool {
            match self.vals.get(&val)? {
                ValBinding::Const8(b) => {
                    self.vals.insert(dst, ValBinding::Const8(u8::from(*b != 0)));
                    return Some(());
                }
                ValBinding::Const16(w) => {
                    self.vals.insert(dst, ValBinding::Const8(u8::from(*w != 0)));
                    return Some(());
                }
                _ => {}
            }
            let a = match fw {
                VRegWidth::W8 => self.materialize_acc8(val, insts)?,
                VRegWidth::W16 => {
                    let src = self.materialize_vreg(val, insts)?;
                    let (hi, lo) = self.emit_pair_split(src, insts);
                    let a0 = self.emit_mov8_to(lo, RegClass::Acc8, insts);
                    self.emit_alu8_acc(AluOp8::Or, a0, VOp8::VReg(hi), insts)
                }
            };
            // Branchless Z80 `a != 0 ? 1 : 0`: `neg` sets C=(a!=0); `sbc a, a` -> 0xFF/0; `and 1`.
            let a1 = self.vmir.new_vreg(RegClass::Acc8);
            insts.push(VmirInst::Neg { dst: a1, src: a });
            let a2 = self.emit_alu8_acc(AluOp8::Sbc, a1, VOp8::VReg(a1), insts);
            let a3 = self.emit_alu8_acc(AluOp8::And, a2, VOp8::Imm(1), insts);
            let out = self.emit_mov8_to(a3, RegClass::Any8, insts);
            self.vals.insert(dst, ValBinding::VReg(out));
            return Some(());
        }

        let fixed_shift: i16 = match (from_ty, to_ty) {
            (IrType::Int(_), IrType::Fixed { frac_bits, .. }) => i16::from(*frac_bits),
            (IrType::Fixed { frac_bits, .. }, IrType::Int(_)) => -i16::from(*frac_bits),
            (IrType::Fixed { frac_bits: f1, .. }, IrType::Fixed { frac_bits: f2, .. }) => {
                i16::from(*f2) - i16::from(*f1)
            }
            _ => 0,
        };
        let from_signed = is_signed_scalar(from_ty);

        if fixed_shift > 0 {
            let k = fixed_shift as u8;
            let const_v = match self.vals.get(&val) {
                Some(ValBinding::Const8(b)) => Some(eval_const_ext8_to_16(*b, from_signed)),
                Some(ValBinding::Const16(w)) => Some(*w),
                _ => None,
            };
            if let Some(cv) = const_v {
                let b = match tw {
                    VRegWidth::W8 => ValBinding::Const8(if k >= 8 {
                        0
                    } else {
                        (cv as u8).wrapping_shl(u32::from(k))
                    }),
                    VRegWidth::W16 => ValBinding::Const16(if k >= 16 {
                        0
                    } else {
                        cv.wrapping_shl(u32::from(k))
                    }),
                };
                self.vals.insert(dst, b);
                return Some(());
            }
            match tw {
                VRegWidth::W8 if k >= 8 => {
                    self.vals.insert(dst, ValBinding::Const8(0));
                }
                VRegWidth::W8 => {
                    let v8 = match fw {
                        VRegWidth::W8 => self.materialize_vreg(val, insts)?,
                        VRegWidth::W16 => {
                            let src = self.materialize_vreg(val, insts)?;
                            self.emit_pair_split(src, insts).1
                        }
                    };
                    let res = self.emit_const_shl8(v8, k, insts);
                    self.vals.insert(dst, ValBinding::VReg(res));
                }
                VRegWidth::W16 if k >= 16 => {
                    self.vals.insert(dst, ValBinding::Const16(0));
                }
                VRegWidth::W16 if fw == VRegWidth::W8 && k == 8 => {
                    let hi = self.materialize_vreg(val, insts)?;
                    let lo = self.vmir.new_vreg(RegClass::Gpr8);
                    insts.push(VmirInst::Const8 { dst: lo, val: 0 });
                    let out = self.vmir.new_vreg(RegClass::Gpr16);
                    insts.push(VmirInst::PairJoin { dst: out, hi, lo });
                    self.vals.insert(dst, ValBinding::VReg(out));
                }
                VRegWidth::W16 => {
                    let v16 = match fw {
                        VRegWidth::W8 => {
                            let v8 = self.materialize_vreg(val, insts)?;
                            self.emit_ext8_to_16(v8, from_signed, insts)
                        }
                        VRegWidth::W16 => self.materialize_vreg(val, insts)?,
                    };
                    let res = self.emit_const_shl16(v16, k, insts);
                    self.vals.insert(dst, ValBinding::VReg(res));
                }
            }
            return Some(());
        }

        if fixed_shift < 0 {
            let k = (-fixed_shift) as u8;
            match self.vals.get(&val) {
                Some(ValBinding::Const8(b)) if fw == VRegWidth::W8 => {
                    let s8 = eval_const_shr8(*b, k, from_signed);
                    let binding = match tw {
                        VRegWidth::W8 => ValBinding::Const8(s8),
                        VRegWidth::W16 => {
                            ValBinding::Const16(eval_const_ext8_to_16(s8, from_signed))
                        }
                    };
                    self.vals.insert(dst, binding);
                    return Some(());
                }
                Some(ValBinding::Const16(w)) if fw == VRegWidth::W16 => {
                    let s16 = eval_const_shr16(*w, k, from_signed);
                    let binding = match tw {
                        VRegWidth::W8 => ValBinding::Const8(s16 as u8),
                        VRegWidth::W16 => ValBinding::Const16(s16),
                    };
                    self.vals.insert(dst, binding);
                    return Some(());
                }
                _ => {}
            }
            match fw {
                VRegWidth::W8 => {
                    let v8 = self.materialize_vreg(val, insts)?;
                    let shifted = self.emit_const_shr8(v8, k, from_signed, insts);
                    let out = match tw {
                        VRegWidth::W8 => shifted,
                        VRegWidth::W16 => self.emit_ext8_to_16(shifted, from_signed, insts),
                    };
                    self.vals.insert(dst, ValBinding::VReg(out));
                }
                VRegWidth::W16 if tw == VRegWidth::W8 && k >= 8 => {
                    if k >= 16 && !from_signed {
                        self.vals.insert(dst, ValBinding::Const8(0));
                    } else {
                        let src = self.materialize_vreg(val, insts)?;
                        let hi = self.emit_pair_split(src, insts).0;
                        let out = self.emit_const_shr8(hi, k - 8, from_signed, insts);
                        self.vals.insert(dst, ValBinding::VReg(out));
                    }
                }
                VRegWidth::W16 => {
                    let src = self.materialize_vreg(val, insts)?;
                    let shifted = self.emit_const_shr16(src, k, from_signed, insts);
                    let out = match tw {
                        VRegWidth::W16 => shifted,
                        VRegWidth::W8 => self.emit_pair_split(shifted, insts).1,
                    };
                    self.vals.insert(dst, ValBinding::VReg(out));
                }
            }
            return Some(());
        }

        match (fw, tw) {
            (VRegWidth::W8, VRegWidth::W8) | (VRegWidth::W16, VRegWidth::W16) => {
                let b = self.vals.get(&val)?.clone();
                self.vals.insert(dst, b);
            }
            (VRegWidth::W8, VRegWidth::W16) => {
                if let Some(ValBinding::Const8(b)) = self.vals.get(&val) {
                    self.vals.insert(
                        dst,
                        ValBinding::Const16(eval_const_ext8_to_16(*b, from_signed)),
                    );
                    return Some(());
                }
                let v8 = self.materialize_vreg(val, insts)?;
                let out = self.emit_ext8_to_16(v8, from_signed, insts);
                self.vals.insert(dst, ValBinding::VReg(out));
            }
            (VRegWidth::W16, VRegWidth::W8) => {
                if let Some(ValBinding::Const16(w)) = self.vals.get(&val) {
                    self.vals.insert(dst, ValBinding::Const8(*w as u8));
                    return Some(());
                }
                let src = self.materialize_vreg(val, insts)?;
                let lo = self.emit_pair_split(src, insts).1;
                self.vals.insert(dst, ValBinding::VReg(lo));
            }
        }
        Some(())
    }

    fn lower_fixed_int(
        &mut self,
        dst: ValueId,
        val: ValueId,
        base: IntType,
        frac_bits: u8,
        insts: &mut Vec<VmirInst>,
    ) -> Option<()> {
        let w = match base {
            IntType::U8 | IntType::I8 => VRegWidth::W8,
            IntType::U16 | IntType::I16 => VRegWidth::W16,
            IntType::U32 | IntType::I32 => {
                return self.lower_fixed_int_32(dst, val, base.is_signed(), frac_bits, insts);
            }
        };
        let signed = base.is_signed();
        self.val_width.insert(dst, w);
        match (w, self.vals.get(&val)) {
            (VRegWidth::W8, Some(ValBinding::Const8(b))) => {
                let r = eval_const_shr8(*b, frac_bits, signed);
                self.vals.insert(dst, ValBinding::Const8(r));
                return Some(());
            }
            (VRegWidth::W16, Some(ValBinding::Const16(c))) => {
                let r = eval_const_shr16(*c, frac_bits, signed);
                self.vals.insert(dst, ValBinding::Const16(r));
                return Some(());
            }
            _ => {}
        }
        if frac_bits == 0 {
            let out = self.vmir.new_vreg(match w {
                VRegWidth::W8 => RegClass::Any8,
                VRegWidth::W16 => RegClass::Any16,
            });
            self.emit_assign_val_to_vreg(out, val, w, insts)?;
            self.vals.insert(dst, ValBinding::VReg(out));
            return Some(());
        }
        let src = self.materialize_vreg(val, insts)?;
        let out = match w {
            VRegWidth::W8 => self.emit_const_shr8(src, frac_bits, signed, insts),
            VRegWidth::W16 => self.emit_const_shr16(src, frac_bits, signed, insts),
        };
        self.vals.insert(dst, ValBinding::VReg(out));
        Some(())
    }

    fn lower_select(
        &mut self,
        dst: ValueId,
        ty: &IrType,
        cond: ValueId,
        true_val: ValueId,
        false_val: ValueId,
        insts: &mut Vec<VmirInst>,
    ) -> Option<()> {
        if is_scalar_32(self.program, ty) {
            return self.lower_select_32(dst, cond, true_val, false_val, insts);
        }
        let w = is_scalar_1_or_2(self.program, ty)?;
        self.val_width.insert(dst, w);
        if !self.vals.contains_key(&true_val) || !self.vals.contains_key(&false_val) {
            return None;
        }
        let const_choice = match self.vals.get(&cond) {
            Some(ValBinding::Const8(c)) => Some(if *c != 0 { true_val } else { false_val }),
            _ if true_val == false_val => Some(true_val),
            _ => None,
        };
        if let Some(chosen) = const_choice {
            match self.vals.get(&chosen)?.clone() {
                b @ (ValBinding::Const8(_)
                | ValBinding::Const16(_)
                | ValBinding::GlobalAddr(_, _)
                | ValBinding::FrameAddr(_, _)) => {
                    self.vals.insert(dst, b);
                }
                _ => {
                    let out = self.vmir.new_vreg(match w {
                        VRegWidth::W8 => RegClass::Any8,
                        VRegWidth::W16 => RegClass::Any16,
                    });
                    self.emit_assign_val_to_vreg(out, chosen, w, insts)?;
                    self.vals.insert(dst, ValBinding::VReg(out));
                }
            }
            return Some(());
        }

        let a = self.materialize_acc8(cond, insts)?;
        insts.push(VmirInst::Alu8 {
            op: AluOp8::Or,
            dst: None,
            lhs: a,
            rhs: VOp8::VReg(a),
        });
        let out = self.vmir.new_vreg(match w {
            VRegWidth::W8 => RegClass::Any8,
            VRegWidth::W16 => RegClass::Any16,
        });
        let true_bb = self.alloc_vbid();
        let false_bb = self.alloc_vbid();
        let done_bb = self.alloc_vbid();
        self.split_cur_block(
            insts,
            VmirTerm::CondJump {
                cond: Cond::NZ,
                then_bb: true_bb,
                else_bb: false_bb,
            },
            true_bb,
        );
        self.emit_assign_val_to_vreg(out, true_val, w, insts)?;
        self.split_cur_block(insts, VmirTerm::Jump(done_bb), false_bb);
        self.emit_assign_val_to_vreg(out, false_val, w, insts)?;
        self.split_cur_block(insts, VmirTerm::Jump(done_bb), done_bb);
        self.vals.insert(dst, ValBinding::VReg(out));
        Some(())
    }

    fn lower_bitcount(
        &mut self,
        dst: ValueId,
        op: BitCountOp,
        src_ty: IntType,
        val: ValueId,
        non_zero: bool,
        insts: &mut Vec<VmirInst>,
    ) -> Option<()> {
        let (helper_bit, sym) = crate::codegen::bitcount_helper_info(op, src_ty, non_zero)?;
        self.val_width.insert(dst, VRegWidth::W8);
        match (src_ty, self.vals.get(&val)) {
            (IntType::U8, Some(ValBinding::Const8(b))) => {
                let r = aun_ir::bitcount::eval_bitcount(op, src_ty, i64::from(*b));
                self.vals.insert(dst, ValBinding::Const8(r));
                return Some(());
            }
            (IntType::U16, Some(ValBinding::Const16(w))) => {
                let r = aun_ir::bitcount::eval_bitcount(op, src_ty, i64::from(*w));
                self.vals.insert(dst, ValBinding::Const8(r));
                return Some(());
            }
            _ => {}
        }
        // Under OptGoal::Size (unbudgeted), outline to shared `__aun_{ctz,clz}*` helpers when
        // multiple sites save ROM bytes (#963); otherwise emit the compact inline `rrca`/`rlca`
        // loop (omitting the zero guard when VRP proves `non_zero`).
        let outline = self.program.fn_opt_goal(self.func.id) == OptGoal::Size
            && self.func.cycle_budget.is_none()
            && (crate::codegen::count_size_bitcount_mask(self.program) & helper_bit) != 0;
        if outline {
            let (arg_loc, clobbers) = match src_ty {
                IntType::U8 => (PhysLoc::Reg8(PhysReg8::A), RegMask::A.union(RegMask::L)),
                IntType::U16 => (PhysLoc::Reg16(PhysReg16::HL), RegMask::A.union(RegMask::HL)),
                _ => return None,
            };
            let src = self.materialize_vreg(val, insts)?;
            let out = self.vmir.new_vreg(RegClass::Any8);
            insts.push(VmirInst::Call {
                target: sym.to_string(),
                args: vec![(src, arg_loc)],
                rets: vec![(out, PhysLoc::Reg8(PhysReg8::A))],
                clobbers,
            });
            self.vals.insert(dst, ValBinding::VReg(out));
            return Some(());
        }

        let cnt = self.vmir.new_vreg(RegClass::Gpr8);
        let a = self.vmir.new_vreg(RegClass::Acc8);
        let lp_bb = self.alloc_vbid();
        let done_bb = self.alloc_vbid();
        match src_ty.byte_size() {
            1 => {
                self.emit_assign_val_to_vreg(a, val, VRegWidth::W8, insts)?;
                if !non_zero {
                    let nz_bb = self.alloc_vbid();
                    insts.push(VmirInst::Const8 { dst: cnt, val: 8 });
                    insts.push(VmirInst::Alu8 {
                        op: AluOp8::Or,
                        dst: None,
                        lhs: a,
                        rhs: VOp8::VReg(a),
                    });
                    self.split_cur_block(
                        insts,
                        VmirTerm::CondJump {
                            cond: Cond::Z,
                            then_bb: done_bb,
                            else_bb: nz_bb,
                        },
                        nz_bb,
                    );
                }
                insts.push(VmirInst::Const8 {
                    dst: cnt,
                    val: 0xFF,
                });
                self.split_cur_block(insts, VmirTerm::Jump(lp_bb), lp_bb);
            }
            2 => {
                let src16 = self.materialize_vreg(val, insts)?;
                let (hi, lo) = self.emit_pair_split(src16, insts);
                let (first, second) = if op == BitCountOp::Ctz {
                    (lo, hi)
                } else {
                    (hi, lo)
                };
                let first_nz_bb = self.alloc_vbid();
                let check_second_bb = self.alloc_vbid();
                insts.push(VmirInst::Mov8 { dst: a, src: first });
                insts.push(VmirInst::Alu8 {
                    op: AluOp8::Or,
                    dst: None,
                    lhs: a,
                    rhs: VOp8::VReg(a),
                });
                self.split_cur_block(
                    insts,
                    VmirTerm::CondJump {
                        cond: Cond::NZ,
                        then_bb: first_nz_bb,
                        else_bb: check_second_bb,
                    },
                    first_nz_bb,
                );
                insts.push(VmirInst::Const8 {
                    dst: cnt,
                    val: 0xFF,
                });
                self.split_cur_block(insts, VmirTerm::Jump(lp_bb), check_second_bb);
                insts.push(VmirInst::Mov8 {
                    dst: a,
                    src: second,
                });
                if !non_zero {
                    let second_nz_bb = self.alloc_vbid();
                    insts.push(VmirInst::Const8 { dst: cnt, val: 16 });
                    insts.push(VmirInst::Alu8 {
                        op: AluOp8::Or,
                        dst: None,
                        lhs: a,
                        rhs: VOp8::VReg(a),
                    });
                    self.split_cur_block(
                        insts,
                        VmirTerm::CondJump {
                            cond: Cond::Z,
                            then_bb: done_bb,
                            else_bb: second_nz_bb,
                        },
                        second_nz_bb,
                    );
                }
                insts.push(VmirInst::Const8 { dst: cnt, val: 7 });
                self.split_cur_block(insts, VmirTerm::Jump(lp_bb), lp_bb);
            }
            _ => return None,
        }
        insts.push(VmirInst::Inc8 { dst: cnt, src: cnt });
        if op == BitCountOp::Ctz {
            insts.push(VmirInst::Rrca { dst: a, src: a });
        } else {
            insts.push(VmirInst::Rlca { dst: a, src: a });
        }
        self.split_cur_block(
            insts,
            VmirTerm::CondJump {
                cond: Cond::NC,
                then_bb: lp_bb,
                else_bb: done_bb,
            },
            done_bb,
        );
        self.vals.insert(dst, ValBinding::VReg(cnt));
        Some(())
    }

    fn lower_bank_switch(
        &mut self,
        group: &str,
        banks: &[String],
        insts: &mut Vec<VmirInst>,
    ) -> Option<()> {
        let Some(target) = &self.program.target else {
            return Some(());
        };
        let Some(bg) = target.bank_groups.iter().find(|g| g.name == group) else {
            return Some(());
        };
        let mut sorted_target = banks.to_vec();
        sorted_target.sort();
        if let Some((_, ops)) = bg.switches.iter().find(|(combo, _)| {
            let mut s = combo.clone();
            s.sort();
            s == sorted_target
        }) {
            for op in ops {
                self.lower_port_write_op(op, insts)?;
            }
        }
        Some(())
    }

    pub(super) fn lower_port_write_op(
        &mut self,
        op: &PortWriteOp,
        insts: &mut Vec<VmirInst>,
    ) -> Option<()> {
        let expr = op.val_expr.trim();
        if let Some(val) = parse_hex_or_dec_u16(expr).and_then(|v| u8::try_from(v).ok()) {
            let a = self.vmir.new_vreg(RegClass::Acc8);
            insts.push(VmirInst::Const8 { dst: a, val });
            insts.push(VmirInst::PortOut {
                port: op.port,
                src: a,
            });
            return Some(());
        }
        let (sym, mask_op) = if let Some((s, m)) = expr.split_once('|') {
            let mask = parse_hex_or_dec_u16(m).and_then(|v| u8::try_from(v).ok())?;
            (s.trim(), Some((AluOp8::Or, mask)))
        } else if let Some((s, m)) = expr.split_once('&') {
            let mask = parse_hex_or_dec_u16(m).and_then(|v| u8::try_from(v).ok())?;
            (s.trim(), Some((AluOp8::And, mask)))
        } else {
            (expr, None)
        };
        let addr = if let Some((gid, _)) = self.program.globals.iter().enumerate().find(|(_, g)| {
            g.name == sym || (!g.in_rom && !g.is_extern && g.export_name.as_deref() == Some(sym))
        }) {
            self.global_sym(gid as u32, 0)
        } else if let Some(abs) = parse_hex_or_dec_u16(sym) {
            SymExpr::Addr(abs)
        } else {
            return None;
        };
        let a0 = self.vmir.new_vreg(RegClass::Acc8);
        insts.push(VmirInst::LoadMem8 { dst: a0, addr });
        let a_out = match mask_op {
            Some((alu_op, mask)) => self.emit_alu8_acc(alu_op, a0, VOp8::Imm(mask), insts),
            None => a0,
        };
        insts.push(VmirInst::PortOut {
            port: op.port,
            src: a_out,
        });
        Some(())
    }

    fn lower_state_tag(
        &mut self,
        dst: ValueId,
        machine_addr: ValueId,
        machine_id: u32,
        insts: &mut Vec<VmirInst>,
    ) -> Option<()> {
        let tag_off = self.program.machines.get(machine_id as usize)?.tag_offset;
        let delta = i16::try_from(tag_off).ok()?;
        self.val_width.insert(dst, VRegWidth::W8);
        let addr_binding = match self.vals.get(&machine_addr)?.clone() {
            ValBinding::GlobalAddr(gid, off) => {
                ValBinding::GlobalAddr(gid, off.checked_add(delta)?)
            }
            ValBinding::Const16(abs) => ValBinding::Const16(abs.checked_add(tag_off)?),
            ValBinding::FrameAddr(sid, off) => ValBinding::FrameAddr(sid, off.checked_add(delta)?),
            ValBinding::IndexedPtr(ib, off)
                if i8::try_from(tag_off)
                    .ok()
                    .and_then(|d8| off.checked_add(d8))
                    .is_some_and(|sum| sum >= 0) =>
            {
                ValBinding::IndexedPtr(ib, off + tag_off as i8)
            }
            _ => {
                let base = self.materialize_vreg(machine_addr, insts)?;
                ValBinding::VReg(self.emit_ptr_add_const(base, tag_off, insts))
            }
        };
        let res = self.emit_load_from_binding(addr_binding, VRegWidth::W8, false, insts)?;
        self.vals.insert(dst, ValBinding::VReg(res));
        Some(())
    }

    fn materialize_port_c(&mut self, port: ValueId, insts: &mut Vec<VmirInst>) -> Option<VReg> {
        let lo = match *self.val_width.get(&port)? {
            VRegWidth::W8 => self.materialize_vreg(port, insts)?,
            VRegWidth::W16 => {
                let p16 = self.materialize_vreg(port, insts)?;
                self.emit_pair_split(p16, insts).1
            }
        };
        Some(self.emit_mov8_to(lo, RegClass::Fixed8(PhysReg8::C), insts))
    }
}

fn emit_volatile(insts: &mut Vec<VmirInst>, volatile: bool, f: impl FnOnce(&mut Vec<VmirInst>)) {
    if volatile {
        insts.push(VmirInst::VolatileBegin);
    }
    f(insts);
    if volatile {
        insts.push(VmirInst::VolatileEnd);
    }
}

fn is_signed_scalar(ty: &IrType) -> bool {
    is_signed_int(ty) || matches!(ty, IrType::Enum { repr, .. } if repr.is_signed())
}

fn eval_const_ext8_to_16(b: u8, signed: bool) -> u16 {
    if signed {
        i16::from(b as i8) as u16
    } else {
        u16::from(b)
    }
}

fn eval_const_shr8(b: u8, k: u8, signed: bool) -> u8 {
    if signed {
        let s = b as i8;
        if k >= 8 {
            if s < 0 { 0xFF } else { 0 }
        } else {
            (s >> k) as u8
        }
    } else if k >= 8 {
        0
    } else {
        b >> k
    }
}

fn eval_const_shr16(w: u16, k: u8, signed: bool) -> u16 {
    if signed {
        let s = w as i16;
        if k >= 16 {
            if s < 0 { 0xFFFF } else { 0 }
        } else {
            (s >> k) as u16
        }
    } else if k >= 16 {
        0
    } else {
        w >> k
    }
}

fn parse_hex_or_dec_u16(s: &str) -> Option<u16> {
    let s = s.trim();
    if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
        u16::from_str_radix(hex, 16).ok()
    } else {
        s.parse().ok()
    }
}

pub(super) fn parse_z80_phys_loc(reg: &str, w: VRegWidth) -> Option<PhysLoc> {
    let r = reg.trim().to_ascii_lowercase();
    match (w, r.as_str()) {
        (VRegWidth::W8, "a") => Some(PhysLoc::Reg8(PhysReg8::A)),
        (VRegWidth::W8, "b") => Some(PhysLoc::Reg8(PhysReg8::B)),
        (VRegWidth::W8, "c") => Some(PhysLoc::Reg8(PhysReg8::C)),
        (VRegWidth::W8, "d") => Some(PhysLoc::Reg8(PhysReg8::D)),
        (VRegWidth::W8, "e") => Some(PhysLoc::Reg8(PhysReg8::E)),
        (VRegWidth::W8, "h") => Some(PhysLoc::Reg8(PhysReg8::H)),
        (VRegWidth::W8, "l") => Some(PhysLoc::Reg8(PhysReg8::L)),
        (VRegWidth::W16, "bc") => Some(PhysLoc::Reg16(PhysReg16::BC)),
        (VRegWidth::W16, "de") => Some(PhysLoc::Reg16(PhysReg16::DE)),
        (VRegWidth::W16, "hl") => Some(PhysLoc::Reg16(PhysReg16::HL)),
        (VRegWidth::W16, "ix") => Some(PhysLoc::Reg16(PhysReg16::IX)),
        (VRegWidth::W16, "iy") => Some(PhysLoc::Reg16(PhysReg16::IY)),
        _ => None,
    }
}
