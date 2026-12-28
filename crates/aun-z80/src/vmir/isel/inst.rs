//! Scalar, local, memory, cast, call, and I/O instruction lowering for MIR -> VMIR.

use super::*;

impl<'a> IselCtx<'a> {
    pub(super) fn lower_inst(&mut self, inst: &IrInst, insts: &mut Vec<VmirInst>) -> Option<()> {
        match inst {
            IrInst::ConstInt { dst, ty, val } => {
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
                    match self.vals.get(val)?.clone() {
                        ValBinding::Const8(b) if w == VRegWidth::W8 => {
                            insts.push(VmirInst::Const8 { dst: sv, val: b });
                        }
                        ValBinding::Const16(c) if w == VRegWidth::W16 => {
                            insts.push(VmirInst::Const16 {
                                dst: sv,
                                val: SymExpr::Addr(c),
                            });
                        }
                        ValBinding::GlobalAddr(gid, off) if w == VRegWidth::W16 => {
                            let sym = self.global_sym(gid, off);
                            insts.push(VmirInst::Const16 { dst: sv, val: sym });
                        }
                        ValBinding::FrameAddr(sid, off) if w == VRegWidth::W16 => {
                            insts.push(VmirInst::FrameAddr {
                                dst: sv,
                                slot: sid,
                                offset: off,
                            });
                        }
                        _ => {
                            let v = self.materialize_vreg(*val, insts)?;
                            match w {
                                VRegWidth::W8 => insts.push(VmirInst::Mov8 { dst: sv, src: v }),
                                VRegWidth::W16 => insts.push(VmirInst::Mov16 { dst: sv, src: v }),
                            }
                        }
                    }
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
                ..
            } => {
                if self.check_bounds && *len > 0 {
                    return None;
                }
                self.val_width.insert(*dst, VRegWidth::W16);
                // Constant index folding into GlobalAddr / FrameAddr / IndexedPtr / Inc16!
                let const_idx = match self.vals.get(index) {
                    Some(ValBinding::Const8(b)) => Some(*b as u16),
                    Some(ValBinding::Const16(w)) => Some(*w),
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
                // Dynamic index: require power-of-2 elem_size (1, 2, 4, 8, 16).
                if *elem_size == 0 || !elem_size.is_power_of_two() || *elem_size > 16 {
                    return None;
                }
                let mut idx16 = match *self.val_width.get(index)? {
                    VRegWidth::W8 => {
                        let lo = self.materialize_vreg(*index, insts)?;
                        let hi = self.vmir.new_vreg(RegClass::Gpr8);
                        insts.push(VmirInst::Const8 { dst: hi, val: 0 });
                        let pair = self.vmir.new_vreg(RegClass::Gpr16);
                        insts.push(VmirInst::PairJoin { dst: pair, hi, lo });
                        pair
                    }
                    VRegWidth::W16 => self.materialize_vreg(*index, insts)?,
                };
                let shifts = elem_size.trailing_zeros();
                if shifts > 0 {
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
                if *volatile {
                    return None;
                }
                let w = is_scalar_1_or_2(self.program, ty)?;
                self.val_width.insert(*dst, w);
                match self.vals.get(addr)?.clone() {
                    ValBinding::GlobalAddr(gid, off) => {
                        let sym = self.global_sym(gid, off);
                        let res = match w {
                            VRegWidth::W8 => {
                                let a = self.vmir.new_vreg(RegClass::Acc8);
                                insts.push(VmirInst::LoadMem8 { dst: a, addr: sym });
                                let out = self.vmir.new_vreg(RegClass::Any8);
                                insts.push(VmirInst::Mov8 { dst: out, src: a });
                                out
                            }
                            VRegWidth::W16 => {
                                let r = self.vmir.new_vreg(RegClass::Any16);
                                insts.push(VmirInst::LoadMem16 { dst: r, addr: sym });
                                r
                            }
                        };
                        self.vals.insert(*dst, ValBinding::VReg(res));
                        return Some(());
                    }
                    ValBinding::FrameAddr(sid, off) => {
                        let res = match w {
                            VRegWidth::W8 => {
                                let a = self.vmir.new_vreg(RegClass::Acc8);
                                insts.push(VmirInst::LoadFrame8 {
                                    dst: a,
                                    slot: sid,
                                    offset: off,
                                });
                                let out = self.vmir.new_vreg(RegClass::Any8);
                                insts.push(VmirInst::Mov8 { dst: out, src: a });
                                out
                            }
                            VRegWidth::W16 => {
                                let r = self.vmir.new_vreg(RegClass::Any16);
                                insts.push(VmirInst::LoadFrame16 {
                                    dst: r,
                                    slot: sid,
                                    offset: off,
                                });
                                r
                            }
                        };
                        self.vals.insert(*dst, ValBinding::VReg(res));
                        return Some(());
                    }
                    ValBinding::IndexedPtr(ib, disp) => match w {
                        VRegWidth::W8 => {
                            let res = self.vmir.new_vreg(RegClass::Any8);
                            insts.push(VmirInst::LoadInd8 {
                                dst: res,
                                base: ib,
                                disp,
                            });
                            self.vals.insert(*dst, ValBinding::VReg(res));
                            return Some(());
                        }
                        VRegWidth::W16 if disp <= 126 => {
                            let res = self.vmir.new_vreg(RegClass::Gpr16);
                            insts.push(VmirInst::LoadInd16 {
                                dst: res,
                                base: ib,
                                disp,
                            });
                            self.vals.insert(*dst, ValBinding::VReg(res));
                            return Some(());
                        }
                        _ => {}
                    },
                    _ => {}
                }
                let base = self.materialize_vreg(*addr, insts)?;
                match w {
                    VRegWidth::W8 => {
                        // Load through Acc8 so `base` stays `Any16` (`BC`/`DE`/`HL`/`BC'`/`DE'`/`HL'`
                        // all work as 1B stream pointers via `ld a, (bc)` / `ld a, (de)` / `ld a, (hl)`).
                        let a = self.vmir.new_vreg(RegClass::Acc8);
                        insts.push(VmirInst::LoadInd8 {
                            dst: a,
                            base,
                            disp: 0,
                        });
                        let res = self.vmir.new_vreg(RegClass::Any8);
                        insts.push(VmirInst::Mov8 { dst: res, src: a });
                        self.vals.insert(*dst, ValBinding::VReg(res));
                    }
                    VRegWidth::W16 => {
                        let lo = self.vmir.new_vreg(RegClass::Gpr8);
                        insts.push(VmirInst::LoadInd8 {
                            dst: lo,
                            base,
                            disp: 0,
                        });
                        let base1 = self.vmir.new_vreg(RegClass::Ptr16);
                        insts.push(VmirInst::Inc16 {
                            dst: base1,
                            src: base,
                        });
                        let hi = self.vmir.new_vreg(RegClass::Gpr8);
                        insts.push(VmirInst::LoadInd8 {
                            dst: hi,
                            base: base1,
                            disp: 0,
                        });
                        let res = self.vmir.new_vreg(RegClass::Gpr16);
                        insts.push(VmirInst::PairJoin { dst: res, hi, lo });
                        self.vals.insert(*dst, ValBinding::VReg(res));
                    }
                }
                Some(())
            }
            IrInst::StorePtr {
                addr,
                val,
                ty,
                volatile,
            } => {
                if *volatile {
                    return None;
                }
                let w = is_scalar_1_or_2(self.program, ty)?;
                match self.vals.get(addr)?.clone() {
                    ValBinding::GlobalAddr(gid, off) => {
                        let sym = self.global_sym(gid, off);
                        match w {
                            VRegWidth::W8 => {
                                let a = self.materialize_acc8(*val, insts)?;
                                insts.push(VmirInst::StoreMem8 { addr: sym, src: a });
                            }
                            VRegWidth::W16 => {
                                let r = self.materialize_vreg(*val, insts)?;
                                insts.push(VmirInst::StoreMem16 { addr: sym, src: r });
                            }
                        }
                        return Some(());
                    }
                    ValBinding::FrameAddr(sid, off) => {
                        match w {
                            VRegWidth::W8 => {
                                let a = self.materialize_acc8(*val, insts)?;
                                insts.push(VmirInst::StoreFrame8 {
                                    slot: sid,
                                    offset: off,
                                    src: a,
                                });
                            }
                            VRegWidth::W16 => {
                                let r = self.materialize_vreg(*val, insts)?;
                                insts.push(VmirInst::StoreFrame16 {
                                    slot: sid,
                                    offset: off,
                                    src: r,
                                });
                            }
                        }
                        return Some(());
                    }
                    ValBinding::IndexedPtr(ib, disp) => match w {
                        VRegWidth::W8 => {
                            let src = self.materialize_vop8(*val)?;
                            insts.push(VmirInst::StoreInd8 {
                                base: ib,
                                disp,
                                src,
                            });
                            return Some(());
                        }
                        VRegWidth::W16 if disp <= 126 => {
                            let v = self.materialize_vreg(*val, insts)?;
                            insts.push(VmirInst::StoreInd16 {
                                base: ib,
                                disp,
                                src: v,
                            });
                            return Some(());
                        }
                        _ => {}
                    },
                    _ => {}
                }
                let base = self.materialize_vreg(*addr, insts)?;
                match w {
                    VRegWidth::W8 => {
                        // Store non-immediate values through `Acc8` so `base` stays `Any16`
                        // (`ld (bc), a` / `ld (de), a` / `ld (hl), a` in main or shadow banks).
                        let src = match self.vals.get(val) {
                            Some(ValBinding::Const8(b)) => VOp8::Imm(*b),
                            _ => VOp8::VReg(self.materialize_acc8(*val, insts)?),
                        };
                        insts.push(VmirInst::StoreInd8 { base, disp: 0, src });
                    }
                    VRegWidth::W16 => {
                        let v = self.materialize_vreg(*val, insts)?;
                        let hi = self.vmir.new_vreg(RegClass::Gpr8);
                        let lo = self.vmir.new_vreg(RegClass::Gpr8);
                        insts.push(VmirInst::PairSplit { hi, lo, src: v });
                        insts.push(VmirInst::StoreInd8 {
                            base,
                            disp: 0,
                            src: VOp8::VReg(lo),
                        });
                        let base1 = self.vmir.new_vreg(RegClass::Ptr16);
                        insts.push(VmirInst::Inc16 {
                            dst: base1,
                            src: base,
                        });
                        insts.push(VmirInst::StoreInd8 {
                            base: base1,
                            disp: 0,
                            src: VOp8::VReg(hi),
                        });
                    }
                }
                Some(())
            }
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
            } => {
                let fw = is_scalar_1_or_2(self.program, from_ty)?;
                let tw = is_scalar_1_or_2(self.program, to_ty)?;
                self.val_width.insert(*dst, tw);
                match (fw, tw) {
                    (VRegWidth::W8, VRegWidth::W8) | (VRegWidth::W16, VRegWidth::W16) => {
                        let b = self.vals.get(val)?.clone();
                        self.vals.insert(*dst, b);
                    }
                    (VRegWidth::W8, VRegWidth::W16) => {
                        if is_signed_int(from_ty) {
                            return None;
                        }
                        if let Some(ValBinding::Const8(b)) = self.vals.get(val) {
                            self.vals.insert(*dst, ValBinding::Const16(*b as u16));
                            return Some(());
                        }
                        let lo = self.materialize_vreg(*val, insts)?;
                        let hi = self.vmir.new_vreg(RegClass::Gpr8);
                        insts.push(VmirInst::Const8 { dst: hi, val: 0 });
                        let out = self.vmir.new_vreg(RegClass::Gpr16);
                        insts.push(VmirInst::PairJoin { dst: out, hi, lo });
                        self.vals.insert(*dst, ValBinding::VReg(out));
                    }
                    (VRegWidth::W16, VRegWidth::W8) => {
                        if let Some(ValBinding::Const16(w)) = self.vals.get(val) {
                            self.vals.insert(*dst, ValBinding::Const8(*w as u8));
                            return Some(());
                        }
                        let src = self.materialize_vreg(*val, insts)?;
                        let hi = self.vmir.new_vreg(RegClass::Gpr8);
                        let lo = self.vmir.new_vreg(RegClass::Gpr8);
                        insts.push(VmirInst::PairSplit { hi, lo, src });
                        self.vals.insert(*dst, ValBinding::VReg(lo));
                    }
                }
                Some(())
            }
            IrInst::Call {
                dst, func, args, ..
            } => {
                let callee = self.program.functions.get(*func as usize)?;
                let callee_fa = self.all_fns.get(*func as usize)?;
                if callee.is_fixed_abi
                    || !callee.fixed_abi_stack_params.is_empty()
                    || callee_fa.uses_ix_static_only_fast(self.check_bounds)
                {
                    return None;
                }
                let mut v_args = Vec::with_capacity(args.len());
                for (pi, &av) in args.iter().enumerate() {
                    if let Some(loc) = abi_param_loc(self.program, callee, callee_fa, pi) {
                        let vr = self.materialize_vreg(av, insts)?;
                        v_args.push((vr, loc));
                    } else {
                        // Memory-passed parameter written directly to callee's Uchiguri param slot.
                        let p_local = callee.locals.get(pi)?;
                        let pw = is_scalar_1_or_2(self.program, &p_local.ty)?;
                        let addr =
                            SymExpr::Sym(format!("__aun_vmir_p{}_{}", callee.id, p_local.id));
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
                let mut v_rets = Vec::new();
                if let Some(d) = *dst {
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
                let clob = self
                    .fn_clobbers
                    .get(*func as usize)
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
            IrInst::ExternCall {
                dst,
                extern_fn,
                args,
            } => {
                let ef = self.program.externs.get(*extern_fn as usize)?;
                if args.len() != ef.params.len() {
                    return None;
                }
                let mut v_args = Vec::with_capacity(args.len());
                for (i, &av) in args.iter().enumerate() {
                    let (_, ref pty, ref preg) = ef.params[i];
                    let pw = is_scalar_1_or_2(self.program, pty)?;
                    let loc = parse_z80_phys_loc(preg, pw)?;
                    let vr = self.materialize_vreg(av, insts)?;
                    v_args.push((vr, loc));
                }
                let mut v_rets = Vec::new();
                if let Some(d) = *dst {
                    let (rty, rreg) = ef.ret.as_ref()?;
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
                if *len == 1 {
                    let src = self.materialize_vreg(*src_addr, insts)?;
                    let dst = self.materialize_vreg(*dst_addr, insts)?;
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
                let src = self.materialize_vreg(*src_addr, insts)?;
                let dst = self.materialize_vreg(*dst_addr, insts)?;
                let cnt = self.vmir.new_vreg(RegClass::Any16);
                insts.push(VmirInst::Const16 {
                    dst: cnt,
                    val: SymExpr::Addr(*len),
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
                Some(())
            }
            IrInst::MemSet { dst_addr, val, len } => {
                if *len == 0 {
                    return Some(());
                }
                // Short constant fills (2..16B) are smaller and faster as a `djnz` loop in
                // legacy codegen than 13B `ldir` setup; only emit `ldir` for len >= 16.
                if *len >= 2 && *len < 16 {
                    return None;
                }
                let dst = self.materialize_vreg(*dst_addr, insts)?;
                let vop = self.materialize_vop8(*val)?;
                insts.push(VmirInst::StoreInd8 {
                    base: dst,
                    disp: 0,
                    src: vop,
                });
                if *len >= 2 {
                    let dst1 = self.emit_ptr_add_const(dst, 1, insts);
                    let cnt = self.vmir.new_vreg(RegClass::Any16);
                    insts.push(VmirInst::Const16 {
                        dst: cnt,
                        val: SymExpr::Addr(*len - 1),
                    });
                    insts.push(VmirInst::InlineAsm {
                        template: "ldir".to_string(),
                        uses: vec![
                            (dst, PhysLoc::Reg16(PhysReg16::HL)),
                            (dst1, PhysLoc::Reg16(PhysReg16::DE)),
                            (cnt, PhysLoc::Reg16(PhysReg16::BC)),
                        ],
                        defs: Vec::new(),
                        clobbers: RegMask::BC.union(RegMask::DE).union(RegMask::HL),
                    });
                }
                Some(())
            }
            IrInst::InlineAsm(asm) => {
                if !asm.outputs.is_empty() {
                    return None;
                }
                // Keep branch/label-bearing inline asm on legacy codegen.
                if asm.template.contains(':') {
                    return None;
                }
                let mut uses = Vec::with_capacity(asm.inputs.len());
                for (reg, val, ty) in &asm.inputs {
                    let w = is_scalar_1_or_2(self.program, ty)?;
                    let loc = parse_z80_phys_loc(reg, w)?;
                    let vr = self.materialize_vreg(*val, insts)?;
                    uses.push((vr, loc));
                }
                let mut defs = Vec::new();
                if let Some((reg, out_v, ty)) = &asm.dst {
                    let w = is_scalar_1_or_2(self.program, ty)?;
                    let loc = parse_z80_phys_loc(reg, w)?;
                    self.val_width.insert(*out_v, w);
                    let rv = self.vmir.new_vreg(match w {
                        VRegWidth::W8 => RegClass::Any8,
                        VRegWidth::W16 => RegClass::Any16,
                    });
                    defs.push((rv, loc));
                    self.vals.insert(*out_v, ValBinding::VReg(rv));
                }
                let clobbers = crate::regalloc::inline_asm_clobber_mask(
                    &asm.template,
                    &asm.inputs,
                    &asm.outputs,
                    &asm.dst,
                    &asm.clobbers,
                );
                insts.push(VmirInst::InlineAsm {
                    template: asm.template.clone(),
                    uses,
                    defs,
                    clobbers,
                });
                Some(())
            }
            IrInst::CriticalEnter => {
                let has_custom = self.program.target.as_ref().is_some_and(|t| {
                    t.interrupt_controllers
                        .iter()
                        .any(|ic| !ic.disable_asm.is_empty())
                });
                if has_custom {
                    return None;
                }
                insts.push(VmirInst::Di);
                Some(())
            }
            IrInst::CriticalExit => {
                let has_custom = self.program.target.as_ref().is_some_and(|t| {
                    t.interrupt_controllers
                        .iter()
                        .any(|ic| !ic.enable_asm.is_empty())
                });
                if has_custom {
                    return None;
                }
                insts.push(VmirInst::Ei);
                Some(())
            }
            IrInst::PortIn { dst, port } => {
                let p = match self.vals.get(port)? {
                    ValBinding::Const8(b) => *b,
                    ValBinding::Const16(w) if *w <= 255 => *w as u8,
                    _ => return None,
                };
                self.val_width.insert(*dst, VRegWidth::W8);
                let a = self.vmir.new_vreg(RegClass::Acc8);
                insts.push(VmirInst::PortIn { port: p, dst: a });
                let out = self.vmir.new_vreg(RegClass::Any8);
                insts.push(VmirInst::Mov8 { dst: out, src: a });
                self.vals.insert(*dst, ValBinding::VReg(out));
                Some(())
            }
            IrInst::PortOut { port, val } => {
                let p = match self.vals.get(port)? {
                    ValBinding::Const8(b) => *b,
                    ValBinding::Const16(w) if *w <= 255 => *w as u8,
                    _ => return None,
                };
                let a = self.materialize_acc8(*val, insts)?;
                insts.push(VmirInst::PortOut { port: p, src: a });
                Some(())
            }
            _ => None,
        }
    }
}

fn parse_z80_phys_loc(reg: &str, w: VRegWidth) -> Option<PhysLoc> {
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
