//! 32-bit scalar (`u32`, `i32`, `Fixed<u32|i32, _>`, 4-byte `Enum`) and 4-byte slice
//! (`Slice`, `ConstSlice`) MIR -> VMIR instruction selection.
//!
//! Represents every 4-byte value as a pair of 16-bit virtual registers `(lo16, hi16)` (for slices,
//! `lo16` = data pointer, `hi16` = element count) matching Z80's `HLDE` ABI (`HL` = `hi16`,
//! `DE` = `lo16`). Keeping `VRegWidth = {W8, W16}` lets 32-bit values participate directly in
//! unified main + shadow register allocation with zero changes to `vmir/regalloc` or `lower`.

use super::*;

const R_A: PhysLoc = PhysLoc::Reg8(PhysReg8::A);
const R_C: PhysLoc = PhysLoc::Reg8(PhysReg8::C);
const R_BC: PhysLoc = PhysLoc::Reg16(PhysReg16::BC);
const R_DE: PhysLoc = PhysLoc::Reg16(PhysReg16::DE);
const R_HL: PhysLoc = PhysLoc::Reg16(PhysReg16::HL);

pub(super) fn is_scalar_32(program: &IrProgram, ty: &IrType) -> bool {
    matches!(
        ty,
        IrType::Int(IntType::U32 | IntType::I32)
            | IrType::Fixed {
                base: IntType::U32 | IntType::I32,
                ..
            }
            | IrType::Slice { .. }
            | IrType::ConstSlice(_)
    ) || matches!(ty, IrType::Enum { .. } if program.type_size(ty) == 4)
}

/// Parses a Z80 4-byte register pair ABI name (`"hlde"` or `"dehl"`) into `(lo16_loc, hi16_loc)`.
pub(super) fn parse_z80_pair32_locs(reg: &str) -> Option<(PhysLoc, PhysLoc)> {
    match reg.trim().to_ascii_lowercase().as_str() {
        "hlde" => Some((R_DE, R_HL)),
        "dehl" => Some((R_HL, R_DE)),
        _ => None,
    }
}

fn eval_const_ext_to_32(val: u16, from_w: VRegWidth, signed: bool) -> u32 {
    match (from_w, signed) {
        (VRegWidth::W8, false) => u32::from(val as u8),
        (VRegWidth::W8, true) => i32::from(val as i8) as u32,
        (VRegWidth::W16, false) => u32::from(val),
        (VRegWidth::W16, true) => i32::from(val as i16) as u32,
    }
}

fn eval_const_shr32(val: u32, k: u8, signed: bool) -> u32 {
    if k >= 32 {
        if signed && (val as i32) < 0 {
            u32::MAX
        } else {
            0
        }
    } else if signed {
        ((val as i32) >> k) as u32
    } else {
        val >> k
    }
}

fn eval_const_shl32(val: u32, k: u8) -> u32 {
    if k >= 32 {
        0
    } else {
        val.wrapping_shl(u32::from(k))
    }
}

fn eval_const_binop32(op: IrBinOp, mode: ArithMode, signed: bool, a: u32, b: u32) -> Option<u32> {
    let sat = mode == ArithMode::Saturating;
    match op {
        IrBinOp::Add => Some(if sat {
            if signed {
                (a as i32).saturating_add(b as i32) as u32
            } else {
                a.saturating_add(b)
            }
        } else {
            a.wrapping_add(b)
        }),
        IrBinOp::Sub => Some(if sat {
            if signed {
                (a as i32).saturating_sub(b as i32) as u32
            } else {
                a.saturating_sub(b)
            }
        } else {
            a.wrapping_sub(b)
        }),
        IrBinOp::Mul => Some(if sat {
            if signed {
                (a as i32).saturating_mul(b as i32) as u32
            } else {
                a.saturating_mul(b)
            }
        } else {
            a.wrapping_mul(b)
        }),
        IrBinOp::Div => {
            if b == 0 {
                return None;
            }
            Some(if signed {
                (a as i32).wrapping_div(b as i32) as u32
            } else {
                a / b
            })
        }
        IrBinOp::Rem => {
            if b == 0 {
                return None;
            }
            Some(if signed {
                (a as i32).wrapping_rem(b as i32) as u32
            } else {
                a % b
            })
        }
        IrBinOp::BitAnd => Some(a & b),
        IrBinOp::BitOr => Some(a | b),
        IrBinOp::BitXor => Some(a ^ b),
        IrBinOp::Shl => Some(eval_const_shl32(a, (b & 0xFF) as u8)),
        IrBinOp::Shr => Some(eval_const_shr32(a, (b & 0xFF) as u8, signed)),
        _ => None,
    }
}

fn eval_const_cmp32(op: IrBinOp, signed: bool, a: u32, b: u32) -> Option<bool> {
    Some(if signed {
        let (sa, sb) = (a as i32, b as i32);
        match op {
            IrBinOp::Eq => sa == sb,
            IrBinOp::Ne => sa != sb,
            IrBinOp::Lt => sa < sb,
            IrBinOp::Le => sa <= sb,
            IrBinOp::Gt => sa > sb,
            IrBinOp::Ge => sa >= sb,
            _ => return None,
        }
    } else {
        match op {
            IrBinOp::Eq => a == b,
            IrBinOp::Ne => a != b,
            IrBinOp::Lt => a < b,
            IrBinOp::Le => a <= b,
            IrBinOp::Gt => a > b,
            IrBinOp::Ge => a >= b,
            _ => return None,
        }
    })
}

impl<'a> IselCtx<'a> {
    // -------------------------------------------------------------------------
    // Helpers: Materialization, Assignment, and Extension
    // -------------------------------------------------------------------------

    pub(super) fn w32_const16(
        &mut self,
        cls: RegClass,
        val: u16,
        insts: &mut Vec<VmirInst>,
    ) -> VReg {
        let dst = self.vmir.new_vreg(cls);
        insts.push(VmirInst::Const16 {
            dst,
            val: SymExpr::Addr(val),
        });
        dst
    }

    fn w32_mov16(&mut self, cls: RegClass, src: VReg, insts: &mut Vec<VmirInst>) -> VReg {
        let dst = self.vmir.new_vreg(cls);
        insts.push(VmirInst::Mov16 { dst, src });
        dst
    }

    fn w32_pair_join(&mut self, hi: VReg, lo: VReg, insts: &mut Vec<VmirInst>) -> VReg {
        let dst = self.vmir.new_vreg(RegClass::Gpr16);
        insts.push(VmirInst::PairJoin { dst, hi, lo });
        dst
    }

    fn w32_const_u32(&self, vid: ValueId) -> Option<u32> {
        match self.vals.get(&vid) {
            Some(ValBinding::Const32(c)) => Some(*c),
            _ => None,
        }
    }

    /// Returns `true` if `vid` is bound to a 32-bit value (scalar or slice).
    pub(super) fn is_bound_32(&self, vid: ValueId) -> bool {
        matches!(
            self.vals.get(&vid),
            Some(ValBinding::Pair32(_, _) | ValBinding::Const32(_) | ValBinding::ConstSlice(_, _))
        )
    }

    /// Materializes a 4-byte value into `(lo16, hi16)` virtual registers.
    pub(super) fn materialize_pair32(
        &mut self,
        vid: ValueId,
        insts: &mut Vec<VmirInst>,
    ) -> Option<(VReg, VReg)> {
        match self.vals.get(&vid)?.clone() {
            ValBinding::Pair32(lo, hi) => Some((lo, hi)),
            ValBinding::Const32(c) => {
                let lo = self.w32_const16(RegClass::Any16, c as u16, insts);
                let hi = self.w32_const16(RegClass::Any16, (c >> 16) as u16, insts);
                Some((lo, hi))
            }
            ValBinding::ConstSlice(ptr, len) => {
                let lo = self.materialize_const_slice_ptr(ptr, insts);
                let hi = self.w32_const16(RegClass::Any16, len, insts);
                Some((lo, hi))
            }
            _ => None,
        }
    }

    fn materialize_const_slice_ptr(
        &mut self,
        ptr: ConstSlicePtr,
        insts: &mut Vec<VmirInst>,
    ) -> VReg {
        let dst = self.vmir.new_vreg(RegClass::Any16);
        match ptr {
            ConstSlicePtr::Global(gid, off) => {
                let val = self.global_sym(gid, off);
                insts.push(VmirInst::Const16 { dst, val });
            }
            ConstSlicePtr::Addr(abs) => {
                insts.push(VmirInst::Const16 {
                    dst,
                    val: SymExpr::Addr(abs),
                });
            }
            ConstSlicePtr::Frame(slot, offset) => {
                insts.push(VmirInst::FrameAddr { dst, slot, offset });
            }
        }
        dst
    }

    pub(super) fn emit_assign_val_to_pair32(
        &mut self,
        dst_lo: VReg,
        dst_hi: VReg,
        val: ValueId,
        insts: &mut Vec<VmirInst>,
    ) -> Option<()> {
        match self.vals.get(&val)?.clone() {
            ValBinding::Const32(c) => {
                insts.push(VmirInst::Const16 {
                    dst: dst_lo,
                    val: SymExpr::Addr(c as u16),
                });
                insts.push(VmirInst::Const16 {
                    dst: dst_hi,
                    val: SymExpr::Addr((c >> 16) as u16),
                });
            }
            ValBinding::ConstSlice(ptr, len) => {
                match ptr {
                    ConstSlicePtr::Global(gid, off) => {
                        let val = self.global_sym(gid, off);
                        insts.push(VmirInst::Const16 { dst: dst_lo, val });
                    }
                    ConstSlicePtr::Addr(abs) => {
                        insts.push(VmirInst::Const16 {
                            dst: dst_lo,
                            val: SymExpr::Addr(abs),
                        });
                    }
                    ConstSlicePtr::Frame(slot, offset) => {
                        insts.push(VmirInst::FrameAddr {
                            dst: dst_lo,
                            slot,
                            offset,
                        });
                    }
                }
                insts.push(VmirInst::Const16 {
                    dst: dst_hi,
                    val: SymExpr::Addr(len),
                });
            }
            ValBinding::Pair32(src_lo, src_hi) => {
                if src_lo == dst_hi && src_hi == dst_lo {
                    let tmp = self.w32_mov16(RegClass::Any16, dst_lo, insts);
                    insts.push(VmirInst::Mov16 {
                        dst: dst_lo,
                        src: src_lo,
                    });
                    insts.push(VmirInst::Mov16 {
                        dst: dst_hi,
                        src: tmp,
                    });
                } else if src_hi == dst_lo {
                    insts.push(VmirInst::Mov16 {
                        dst: dst_hi,
                        src: src_hi,
                    });
                    if dst_lo != src_lo {
                        insts.push(VmirInst::Mov16 {
                            dst: dst_lo,
                            src: src_lo,
                        });
                    }
                } else {
                    if dst_lo != src_lo {
                        insts.push(VmirInst::Mov16 {
                            dst: dst_lo,
                            src: src_lo,
                        });
                    }
                    if dst_hi != src_hi {
                        insts.push(VmirInst::Mov16 {
                            dst: dst_hi,
                            src: src_hi,
                        });
                    }
                }
            }
            _ => return None,
        }
        Some(())
    }

    fn sign_word16_from_byte(&mut self, byte: VReg, insts: &mut Vec<VmirInst>) -> VReg {
        let sign_a = self.emit_sign_mask_acc8(byte, insts);
        let sign_g = self.emit_mov8_to(sign_a, RegClass::Gpr8, insts);
        self.w32_pair_join(sign_g, sign_g, insts)
    }

    fn emit_ext16_to_32(
        &mut self,
        v16: VReg,
        signed: bool,
        insts: &mut Vec<VmirInst>,
    ) -> (VReg, VReg) {
        let hi = if signed {
            let msb = self.emit_pair_split(v16, insts).0;
            self.sign_word16_from_byte(msb, insts)
        } else {
            self.w32_const16(RegClass::Any16, 0, insts)
        };
        (v16, hi)
    }

    fn emit_ext8_to_32(
        &mut self,
        v8: VReg,
        signed: bool,
        insts: &mut Vec<VmirInst>,
    ) -> (VReg, VReg) {
        if signed {
            let lo_b = self.emit_mov8_to(v8, RegClass::Gpr8, insts);
            let sign_a = self.emit_sign_mask_acc8(v8, insts);
            let sign_g = self.emit_mov8_to(sign_a, RegClass::Gpr8, insts);
            let lo = self.w32_pair_join(sign_g, lo_b, insts);
            let hi = self.w32_pair_join(sign_g, sign_g, insts);
            (lo, hi)
        } else {
            let lo = self.emit_ext8_to_16(v8, false, insts);
            let hi = self.w32_const16(RegClass::Any16, 0, insts);
            (lo, hi)
        }
    }

    /// Biases a 16-bit high word by XORing bit 15 (`0x8000`) for unsigned comparison of signed values.
    fn bias_hi16(&mut self, hi: VReg, insts: &mut Vec<VmirInst>) -> VReg {
        let (h, l) = self.emit_pair_split(hi, insts);
        let a0 = self.emit_mov8_to(h, RegClass::Acc8, insts);
        let a1 = self.emit_alu8_acc(AluOp8::Xor, a0, VOp8::Imm(0x80), insts);
        let h2 = self.emit_mov8_to(a1, RegClass::Gpr8, insts);
        self.w32_pair_join(h2, l, insts)
    }

    fn materialize_biased_pair32(
        &mut self,
        vid: ValueId,
        signed: bool,
        insts: &mut Vec<VmirInst>,
    ) -> Option<(VReg, VReg)> {
        if let Some(c) = self.w32_const_u32(vid) {
            let lo = self.w32_const16(RegClass::Any16, c as u16, insts);
            let hi_val = ((c >> 16) as u16) ^ if signed { 0x8000 } else { 0 };
            let hi = self.w32_const16(RegClass::Any16, hi_val, insts);
            return Some((lo, hi));
        }
        let (lo, hi) = self.materialize_pair32(vid, insts)?;
        let hi_b = if signed {
            self.bias_hi16(hi, insts)
        } else {
            hi
        };
        Some((lo, hi_b))
    }

    fn emit_or_all4_acc8(&mut self, lo: VReg, hi: VReg, insts: &mut Vec<VmirInst>) -> VReg {
        let (lo_h, lo_l) = self.emit_pair_split(lo, insts);
        let (hi_h, hi_l) = self.emit_pair_split(hi, insts);
        let a0 = self.emit_mov8_to(lo_l, RegClass::Acc8, insts);
        let a1 = self.emit_alu8_acc(AluOp8::Or, a0, VOp8::VReg(lo_h), insts);
        let a2 = self.emit_alu8_acc(AluOp8::Or, a1, VOp8::VReg(hi_l), insts);
        self.emit_alu8_acc(AluOp8::Or, a2, VOp8::VReg(hi_h), insts)
    }

    // -------------------------------------------------------------------------
    // Local & Memory Load/Store (4-byte)
    // -------------------------------------------------------------------------

    pub(super) fn lower_load_local_32(
        &mut self,
        dst: ValueId,
        slot: SlotId,
        insts: &mut Vec<VmirInst>,
    ) -> Option<()> {
        if let Some(&fsid) = self.slot_frame.get(&slot) {
            let lo = self.vmir.new_vreg(RegClass::Any16);
            let hi = self.vmir.new_vreg(RegClass::Any16);
            insts.push(VmirInst::LoadFrame16 {
                dst: lo,
                slot: fsid,
                offset: 0,
            });
            insts.push(VmirInst::LoadFrame16 {
                dst: hi,
                slot: fsid,
                offset: 2,
            });
            self.vals.insert(dst, ValBinding::Pair32(lo, hi));
        } else {
            let &(sv_lo, sv_hi) = self.slot_vreg32.get(&slot)?;
            if self.immutable_slots.contains(&slot) || self.direct_load_vals.contains(&dst) {
                self.vals.insert(dst, ValBinding::Pair32(sv_lo, sv_hi));
            } else {
                let lo = self.w32_mov16(RegClass::Any16, sv_lo, insts);
                let hi = self.w32_mov16(RegClass::Any16, sv_hi, insts);
                self.vals.insert(dst, ValBinding::Pair32(lo, hi));
            }
        }
        Some(())
    }

    pub(super) fn lower_store_local_32(
        &mut self,
        slot: SlotId,
        val: ValueId,
        insts: &mut Vec<VmirInst>,
    ) -> Option<()> {
        if let Some(&fsid) = self.slot_frame.get(&slot) {
            let (lo, hi) = self.materialize_pair32(val, insts)?;
            insts.push(VmirInst::StoreFrame16 {
                slot: fsid,
                offset: 0,
                src: lo,
            });
            insts.push(VmirInst::StoreFrame16 {
                slot: fsid,
                offset: 2,
                src: hi,
            });
        } else {
            let &(sv_lo, sv_hi) = self.slot_vreg32.get(&slot)?;
            self.emit_assign_val_to_pair32(sv_lo, sv_hi, val, insts)?;
        }
        Some(())
    }

    pub(super) fn lower_load_ptr_32(
        &mut self,
        dst: ValueId,
        addr: ValueId,
        volatile: bool,
        insts: &mut Vec<VmirInst>,
    ) -> Option<()> {
        let binding = self.vals.get(&addr)?.clone();
        let (lo, hi) = self.emit_load_pair32_from_binding(binding, volatile, insts)?;
        self.vals.insert(dst, ValBinding::Pair32(lo, hi));
        Some(())
    }

    pub(super) fn emit_load_pair32_from_binding(
        &mut self,
        binding: ValBinding,
        volatile: bool,
        insts: &mut Vec<VmirInst>,
    ) -> Option<(VReg, VReg)> {
        match binding {
            ValBinding::GlobalAddr(gid, off) => {
                let off2 = off.checked_add(2)?;
                let sym0 = self.global_sym(gid, off);
                let sym2 = self.global_sym(gid, off2);
                let lo = self.vmir.new_vreg(RegClass::Any16);
                let hi = self.vmir.new_vreg(RegClass::Any16);
                if volatile {
                    insts.push(VmirInst::VolatileBegin);
                }
                insts.push(VmirInst::LoadMem16 {
                    dst: lo,
                    addr: sym0,
                });
                insts.push(VmirInst::LoadMem16 {
                    dst: hi,
                    addr: sym2,
                });
                if volatile {
                    insts.push(VmirInst::VolatileEnd);
                }
                Some((lo, hi))
            }
            ValBinding::Const16(abs) => {
                let lo = self.vmir.new_vreg(RegClass::Any16);
                let hi = self.vmir.new_vreg(RegClass::Any16);
                if volatile {
                    insts.push(VmirInst::VolatileBegin);
                }
                insts.push(VmirInst::LoadMem16 {
                    dst: lo,
                    addr: SymExpr::Addr(abs),
                });
                insts.push(VmirInst::LoadMem16 {
                    dst: hi,
                    addr: SymExpr::Addr(abs.wrapping_add(2)),
                });
                if volatile {
                    insts.push(VmirInst::VolatileEnd);
                }
                Some((lo, hi))
            }
            ValBinding::FrameAddr(slot, offset) => {
                let offset2 = offset.checked_add(2)?;
                let lo = self.vmir.new_vreg(RegClass::Any16);
                let hi = self.vmir.new_vreg(RegClass::Any16);
                if volatile {
                    insts.push(VmirInst::VolatileBegin);
                }
                insts.push(VmirInst::LoadFrame16 {
                    dst: lo,
                    slot,
                    offset,
                });
                insts.push(VmirInst::LoadFrame16 {
                    dst: hi,
                    slot,
                    offset: offset2,
                });
                if volatile {
                    insts.push(VmirInst::VolatileEnd);
                }
                Some((lo, hi))
            }
            ValBinding::IndexedPtr(base, disp) if disp <= 124 => {
                let lo = self.vmir.new_vreg(RegClass::Gpr16);
                let hi = self.vmir.new_vreg(RegClass::Gpr16);
                if volatile {
                    insts.push(VmirInst::VolatileBegin);
                }
                insts.push(VmirInst::LoadInd16 {
                    dst: lo,
                    base,
                    disp,
                });
                insts.push(VmirInst::LoadInd16 {
                    dst: hi,
                    base,
                    disp: disp + 2,
                });
                if volatile {
                    insts.push(VmirInst::VolatileEnd);
                }
                Some((lo, hi))
            }
            ValBinding::IndexedPtr(base, disp) => {
                let off = u16::try_from(disp).ok()?;
                let ptr = self.emit_ptr_add_const(base, off, insts);
                Some(self.emit_load_pair32_ind(ptr, volatile, insts))
            }
            ValBinding::VReg(base) => Some(self.emit_load_pair32_ind(base, volatile, insts)),
            _ => None,
        }
    }

    fn emit_load_pair32_ind(
        &mut self,
        base: VReg,
        volatile: bool,
        insts: &mut Vec<VmirInst>,
    ) -> (VReg, VReg) {
        let p0 = self.w32_mov16(RegClass::Ptr16, base, insts);
        let b0 = self.vmir.new_vreg(RegClass::Gpr8);
        let p1 = self.vmir.new_vreg(RegClass::Ptr16);
        let b1 = self.vmir.new_vreg(RegClass::Gpr8);
        let p2 = self.vmir.new_vreg(RegClass::Ptr16);
        let b2 = self.vmir.new_vreg(RegClass::Gpr8);
        let p3 = self.vmir.new_vreg(RegClass::Ptr16);
        let b3 = self.vmir.new_vreg(RegClass::Gpr8);
        if volatile {
            insts.push(VmirInst::VolatileBegin);
        }
        insts.push(VmirInst::LoadInd8 {
            dst: b0,
            base: p0,
            disp: 0,
        });
        insts.push(VmirInst::Inc16 { dst: p1, src: p0 });
        insts.push(VmirInst::LoadInd8 {
            dst: b1,
            base: p1,
            disp: 0,
        });
        insts.push(VmirInst::Inc16 { dst: p2, src: p1 });
        insts.push(VmirInst::LoadInd8 {
            dst: b2,
            base: p2,
            disp: 0,
        });
        insts.push(VmirInst::Inc16 { dst: p3, src: p2 });
        insts.push(VmirInst::LoadInd8 {
            dst: b3,
            base: p3,
            disp: 0,
        });
        if volatile {
            insts.push(VmirInst::VolatileEnd);
        }
        let lo = self.w32_pair_join(b1, b0, insts);
        let hi = self.w32_pair_join(b3, b2, insts);
        (lo, hi)
    }

    pub(super) fn lower_store_ptr_32(
        &mut self,
        addr: ValueId,
        val: ValueId,
        volatile: bool,
        insts: &mut Vec<VmirInst>,
    ) -> Option<()> {
        let binding = self.vals.get(&addr)?.clone();
        let pair = self.materialize_pair32(val, insts)?;
        self.emit_store_pair32_to_binding(binding, pair, volatile, insts)
    }

    pub(super) fn emit_store_pair32_to_binding(
        &mut self,
        binding: ValBinding,
        (lo, hi): (VReg, VReg),
        volatile: bool,
        insts: &mut Vec<VmirInst>,
    ) -> Option<()> {
        match binding {
            ValBinding::GlobalAddr(gid, off) => {
                let off2 = off.checked_add(2)?;
                let sym0 = self.global_sym(gid, off);
                let sym2 = self.global_sym(gid, off2);
                if volatile {
                    insts.push(VmirInst::VolatileBegin);
                }
                insts.push(VmirInst::StoreMem16 {
                    addr: sym0,
                    src: lo,
                });
                insts.push(VmirInst::StoreMem16 {
                    addr: sym2,
                    src: hi,
                });
                if volatile {
                    insts.push(VmirInst::VolatileEnd);
                }
                Some(())
            }
            ValBinding::Const16(abs) => {
                if volatile {
                    insts.push(VmirInst::VolatileBegin);
                }
                insts.push(VmirInst::StoreMem16 {
                    addr: SymExpr::Addr(abs),
                    src: lo,
                });
                insts.push(VmirInst::StoreMem16 {
                    addr: SymExpr::Addr(abs.wrapping_add(2)),
                    src: hi,
                });
                if volatile {
                    insts.push(VmirInst::VolatileEnd);
                }
                Some(())
            }
            ValBinding::FrameAddr(slot, offset) => {
                let offset2 = offset.checked_add(2)?;
                if volatile {
                    insts.push(VmirInst::VolatileBegin);
                }
                insts.push(VmirInst::StoreFrame16 {
                    slot,
                    offset,
                    src: lo,
                });
                insts.push(VmirInst::StoreFrame16 {
                    slot,
                    offset: offset2,
                    src: hi,
                });
                if volatile {
                    insts.push(VmirInst::VolatileEnd);
                }
                Some(())
            }
            ValBinding::IndexedPtr(base, disp) if disp <= 124 => {
                if volatile {
                    insts.push(VmirInst::VolatileBegin);
                }
                insts.push(VmirInst::StoreInd16 {
                    base,
                    disp,
                    src: lo,
                });
                insts.push(VmirInst::StoreInd16 {
                    base,
                    disp: disp + 2,
                    src: hi,
                });
                if volatile {
                    insts.push(VmirInst::VolatileEnd);
                }
                Some(())
            }
            ValBinding::IndexedPtr(base, disp) => {
                let off = u16::try_from(disp).ok()?;
                let ptr = self.emit_ptr_add_const(base, off, insts);
                self.emit_store_pair32_ind(ptr, (lo, hi), volatile, insts);
                Some(())
            }
            ValBinding::VReg(base) => {
                self.emit_store_pair32_ind(base, (lo, hi), volatile, insts);
                Some(())
            }
            _ => None,
        }
    }

    pub(super) fn emit_store_pair32_ind(
        &mut self,
        base: VReg,
        (lo, hi): (VReg, VReg),
        volatile: bool,
        insts: &mut Vec<VmirInst>,
    ) {
        let (b1, b0) = self.emit_pair_split(lo, insts);
        let (b3, b2) = self.emit_pair_split(hi, insts);
        let p0 = self.w32_mov16(RegClass::Ptr16, base, insts);
        let p1 = self.vmir.new_vreg(RegClass::Ptr16);
        let p2 = self.vmir.new_vreg(RegClass::Ptr16);
        let p3 = self.vmir.new_vreg(RegClass::Ptr16);
        if volatile {
            insts.push(VmirInst::VolatileBegin);
        }
        insts.push(VmirInst::StoreInd8 {
            base: p0,
            disp: 0,
            src: VOp8::VReg(b0),
        });
        insts.push(VmirInst::Inc16 { dst: p1, src: p0 });
        insts.push(VmirInst::StoreInd8 {
            base: p1,
            disp: 0,
            src: VOp8::VReg(b1),
        });
        insts.push(VmirInst::Inc16 { dst: p2, src: p1 });
        insts.push(VmirInst::StoreInd8 {
            base: p2,
            disp: 0,
            src: VOp8::VReg(b2),
        });
        insts.push(VmirInst::Inc16 { dst: p3, src: p2 });
        insts.push(VmirInst::StoreInd8 {
            base: p3,
            disp: 0,
            src: VOp8::VReg(b3),
        });
        if volatile {
            insts.push(VmirInst::VolatileEnd);
        }
    }

    // -------------------------------------------------------------------------
    // Slices: MakeSlice / SlicePtr / SliceLen
    // -------------------------------------------------------------------------

    pub(super) fn lower_make_slice(
        &mut self,
        dst: ValueId,
        ptr: ValueId,
        len: ValueId,
        insts: &mut Vec<VmirInst>,
    ) -> Option<()> {
        if let Some(ValBinding::Const16(l)) = self.vals.get(&len).cloned() {
            let const_ptr = match self.vals.get(&ptr) {
                Some(&ValBinding::GlobalAddr(g, o)) => Some(ConstSlicePtr::Global(g, o)),
                Some(&ValBinding::Const16(a)) => Some(ConstSlicePtr::Addr(a)),
                Some(&ValBinding::FrameAddr(s, o)) => Some(ConstSlicePtr::Frame(s, o)),
                _ => None,
            };
            if let Some(cp) = const_ptr {
                self.vals.insert(dst, ValBinding::ConstSlice(cp, l));
                return Some(());
            }
        }
        let ptr_v = self.materialize_vreg(ptr, insts)?;
        let len_v = self.materialize_vreg(len, insts)?;
        self.vals.insert(dst, ValBinding::Pair32(ptr_v, len_v));
        Some(())
    }

    pub(super) fn lower_slice_ptr(
        &mut self,
        dst: ValueId,
        slice: ValueId,
        insts: &mut Vec<VmirInst>,
    ) -> Option<()> {
        self.val_width.insert(dst, VRegWidth::W16);
        match self.vals.get(&slice)?.clone() {
            ValBinding::ConstSlice(ConstSlicePtr::Global(g, o), _) => {
                self.vals.insert(dst, ValBinding::GlobalAddr(g, o));
            }
            ValBinding::ConstSlice(ConstSlicePtr::Addr(a), _) => {
                self.vals.insert(dst, ValBinding::Const16(a));
            }
            ValBinding::ConstSlice(ConstSlicePtr::Frame(s, o), _) => {
                self.vals.insert(dst, ValBinding::FrameAddr(s, o));
            }
            ValBinding::Pair32(lo, _) => {
                self.vals.insert(dst, ValBinding::VReg(lo));
            }
            ValBinding::Const32(c) => {
                self.vals.insert(dst, ValBinding::Const16(c as u16));
            }
            _ => {
                let (lo, _) = self.materialize_pair32(slice, insts)?;
                self.vals.insert(dst, ValBinding::VReg(lo));
            }
        }
        Some(())
    }

    pub(super) fn lower_slice_len(
        &mut self,
        dst: ValueId,
        slice: ValueId,
        insts: &mut Vec<VmirInst>,
    ) -> Option<()> {
        self.val_width.insert(dst, VRegWidth::W16);
        match self.vals.get(&slice)?.clone() {
            ValBinding::ConstSlice(_, len) => {
                self.vals.insert(dst, ValBinding::Const16(len));
            }
            ValBinding::Pair32(_, hi) => {
                self.vals.insert(dst, ValBinding::VReg(hi));
            }
            ValBinding::Const32(c) => {
                self.vals.insert(dst, ValBinding::Const16((c >> 16) as u16));
            }
            _ => {
                let (_, hi) = self.materialize_pair32(slice, insts)?;
                self.vals.insert(dst, ValBinding::VReg(hi));
            }
        }
        Some(())
    }

    // -------------------------------------------------------------------------
    // 32-bit Unary Ops (Not / Neg / Saturating Neg)
    // -------------------------------------------------------------------------

    pub(super) fn lower_unop_32(
        &mut self,
        dst: ValueId,
        op: IrUnOp,
        mode: ArithMode,
        ty: &IrType,
        val: ValueId,
        insts: &mut Vec<VmirInst>,
    ) -> Option<()> {
        let signed = is_signed_int(ty);
        match op {
            IrUnOp::Not => {
                if let Some(c) = self.w32_const_u32(val) {
                    self.vals.insert(dst, ValBinding::Const32(!c));
                    return Some(());
                }
                let (lo, hi) = self.materialize_pair32(val, insts)?;
                let cpl_word = |this: &mut Self, w: VReg, insts: &mut Vec<VmirInst>| {
                    let (h, l) = this.emit_pair_split(w, insts);
                    let al0 = this.emit_mov8_to(l, RegClass::Acc8, insts);
                    let al1 = this.vmir.new_vreg(RegClass::Acc8);
                    insts.push(VmirInst::Cpl { dst: al1, src: al0 });
                    let l2 = this.emit_mov8_to(al1, RegClass::Gpr8, insts);
                    let ah0 = this.emit_mov8_to(h, RegClass::Acc8, insts);
                    let ah1 = this.vmir.new_vreg(RegClass::Acc8);
                    insts.push(VmirInst::Cpl { dst: ah1, src: ah0 });
                    let h2 = this.emit_mov8_to(ah1, RegClass::Gpr8, insts);
                    this.w32_pair_join(h2, l2, insts)
                };
                let out_lo = cpl_word(self, lo, insts);
                let out_hi = cpl_word(self, hi, insts);
                self.vals.insert(dst, ValBinding::Pair32(out_lo, out_hi));
                Some(())
            }
            IrUnOp::Neg => {
                if mode == ArithMode::Saturating && !signed {
                    self.vals.insert(dst, ValBinding::Const32(0));
                    return Some(());
                }
                if let Some(c) = self.w32_const_u32(val) {
                    let res = if mode == ArithMode::Saturating && c == 0x8000_0000 {
                        0x7FFF_FFFF
                    } else {
                        c.wrapping_neg()
                    };
                    self.vals.insert(dst, ValBinding::Const32(res));
                    return Some(());
                }
                // `0 - src` via two `sbc hl, rr`: preserves carry cleanly across the pair and
                // sets exact `P/V` overflow iff `src == 0x8000_0000` (`i32::MIN`).
                let (lo, hi) = self.materialize_pair32(val, insts)?;
                let src_lo = self.w32_mov16(RegClass::BcDe16, lo, insts);
                let src_hi = self.w32_mov16(RegClass::BcDe16, hi, insts);
                let hl_lo = self.w32_const16(RegClass::Hl16, 0, insts);
                insts.push(VmirInst::ClearCarry);
                insts.push(VmirInst::SbcHl {
                    dst: hl_lo,
                    lhs: hl_lo,
                    rhs: src_lo,
                });
                let out_lo = self.w32_mov16(RegClass::Any16, hl_lo, insts);
                let hl_hi = self.w32_const16(RegClass::Hl16, 0, insts);
                insts.push(VmirInst::SbcHl {
                    dst: hl_hi,
                    lhs: hl_hi,
                    rhs: src_hi,
                });
                if mode == ArithMode::Saturating {
                    let (ovf_bb, done_bb) = (self.alloc_vbid(), self.alloc_vbid());
                    self.split_cur_block(
                        insts,
                        VmirTerm::CondJump {
                            cond: Cond::PO,
                            then_bb: done_bb,
                            else_bb: ovf_bb,
                        },
                        ovf_bb,
                    );
                    insts.push(VmirInst::Const16 {
                        dst: out_lo,
                        val: SymExpr::Addr(0xFFFF),
                    });
                    insts.push(VmirInst::Const16 {
                        dst: hl_hi,
                        val: SymExpr::Addr(0x7FFF),
                    });
                    self.split_cur_block(insts, VmirTerm::Jump(done_bb), done_bb);
                }
                let out_hi = self.w32_mov16(RegClass::Any16, hl_hi, insts);
                self.vals.insert(dst, ValBinding::Pair32(out_lo, out_hi));
                Some(())
            }
        }
    }

    // -------------------------------------------------------------------------
    // 32-bit Binary Ops (Add, Sub, Bitwise, Shifts, Mul/Div/Rem)
    // -------------------------------------------------------------------------

    #[allow(clippy::too_many_arguments)]
    pub(super) fn lower_binop_32(
        &mut self,
        dst: ValueId,
        op: IrBinOp,
        mode: ArithMode,
        ty: &IrType,
        lhs: ValueId,
        rhs: ValueId,
        insts: &mut Vec<VmirInst>,
    ) -> Option<()> {
        let frac_bits = match ty {
            IrType::Fixed { frac_bits, .. } => *frac_bits,
            _ => 0,
        };
        if frac_bits > 0 && matches!(op, IrBinOp::Mul | IrBinOp::MulFixedTrunc | IrBinOp::Div) {
            return None;
        }
        let signed = is_signed_int(ty);

        if let (Some(ca), Some(cb)) = (self.w32_const_u32(lhs), self.w32_const_u32(rhs))
            && let Some(res) = eval_const_binop32(op, mode, signed, ca, cb)
        {
            self.vals.insert(dst, ValBinding::Const32(res));
            return Some(());
        }
        if matches!(op, IrBinOp::Shl | IrBinOp::Shr)
            && let Some(ca) = self.w32_const_u32(lhs)
            && let Some(k) = self.const_shift_amt32(rhs)
        {
            let res = if op == IrBinOp::Shl {
                eval_const_shl32(ca, k)
            } else {
                eval_const_shr32(ca, k, signed)
            };
            self.vals.insert(dst, ValBinding::Const32(res));
            return Some(());
        }

        match op {
            IrBinOp::Add | IrBinOp::Sub => {
                self.lower_add_sub_32(dst, op, mode, signed, lhs, rhs, insts)
            }
            IrBinOp::BitAnd | IrBinOp::BitOr | IrBinOp::BitXor => {
                self.lower_bitwise_32(dst, op, lhs, rhs, insts)
            }
            IrBinOp::Shl | IrBinOp::Shr => self.lower_shift_32(dst, op, signed, lhs, rhs, insts),
            IrBinOp::Mul | IrBinOp::Div | IrBinOp::Rem => {
                self.lower_mul_div_rem_32(dst, op, mode, signed, lhs, rhs, insts)
            }
            _ => None,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn lower_add_sub_32(
        &mut self,
        dst: ValueId,
        op: IrBinOp,
        mode: ArithMode,
        signed: bool,
        lhs: ValueId,
        rhs: ValueId,
        insts: &mut Vec<VmirInst>,
    ) -> Option<()> {
        let (l_lo, l_hi) = self.materialize_pair32(lhs, insts)?;
        let (r_lo, r_hi) = self.materialize_pair32(rhs, insts)?;

        // Prepare all operands BEFORE the carry-producing low-word op so only carry-preserving
        // 16-bit moves/spills appear between the low-word op and high-word `AdcHl`/`SbcHl`.
        let hl_lo = self.w32_mov16(RegClass::Hl16, l_lo, insts);
        let de_lo = if op == IrBinOp::Add && l_lo == r_lo {
            hl_lo
        } else {
            self.w32_mov16(RegClass::BcDe16, r_lo, insts)
        };
        let l_hi_saved = self.w32_mov16(RegClass::Any16, l_hi, insts);
        let de_hi = self.w32_mov16(RegClass::BcDe16, r_hi, insts);

        if op == IrBinOp::Add {
            insts.push(VmirInst::Add16 {
                dst: hl_lo,
                lhs: hl_lo,
                rhs: de_lo,
            });
        } else {
            insts.push(VmirInst::ClearCarry);
            insts.push(VmirInst::SbcHl {
                dst: hl_lo,
                lhs: hl_lo,
                rhs: de_lo,
            });
        }
        let out_lo = self.w32_mov16(RegClass::Any16, hl_lo, insts);
        let hl_hi = self.w32_mov16(RegClass::Hl16, l_hi_saved, insts);
        insts.push(if op == IrBinOp::Add {
            VmirInst::AdcHl {
                dst: hl_hi,
                lhs: hl_hi,
                rhs: de_hi,
            }
        } else {
            VmirInst::SbcHl {
                dst: hl_hi,
                lhs: hl_hi,
                rhs: de_hi,
            }
        });

        if mode == ArithMode::Saturating {
            if !signed {
                let limit = if op == IrBinOp::Add { 0xFFFF } else { 0x0000 };
                let (sat_bb, done_bb) = (self.alloc_vbid(), self.alloc_vbid());
                self.split_cur_block(
                    insts,
                    VmirTerm::CondJump {
                        cond: Cond::NC,
                        then_bb: done_bb,
                        else_bb: sat_bb,
                    },
                    sat_bb,
                );
                insts.push(VmirInst::Const16 {
                    dst: out_lo,
                    val: SymExpr::Addr(limit),
                });
                insts.push(VmirInst::Const16 {
                    dst: hl_hi,
                    val: SymExpr::Addr(limit),
                });
                self.split_cur_block(insts, VmirTerm::Jump(done_bb), done_bb);
            } else {
                let [ovf_bb, pos_bb, neg_bb, done_bb] = std::array::from_fn(|_| self.alloc_vbid());
                self.split_cur_block(
                    insts,
                    VmirTerm::CondJump {
                        cond: Cond::PO,
                        then_bb: done_bb,
                        else_bb: ovf_bb,
                    },
                    ovf_bb,
                );
                let msb = self.emit_pair_split(hl_hi, insts).0;
                insts.push(VmirInst::Bit {
                    bit: 7,
                    target: VOp8::VReg(msb),
                });
                self.split_cur_block(
                    insts,
                    VmirTerm::CondJump {
                        cond: Cond::NZ,
                        then_bb: pos_bb,
                        else_bb: neg_bb,
                    },
                    pos_bb,
                );
                // Wrapped negative => positive overflow => clamp to i32::MAX (0x7FFF_FFFF).
                insts.push(VmirInst::Const16 {
                    dst: out_lo,
                    val: SymExpr::Addr(0xFFFF),
                });
                insts.push(VmirInst::Const16 {
                    dst: hl_hi,
                    val: SymExpr::Addr(0x7FFF),
                });
                self.split_cur_block(insts, VmirTerm::Jump(done_bb), neg_bb);
                // Wrapped non-negative => negative overflow => clamp to i32::MIN (0x8000_0000).
                insts.push(VmirInst::Const16 {
                    dst: out_lo,
                    val: SymExpr::Addr(0x0000),
                });
                insts.push(VmirInst::Const16 {
                    dst: hl_hi,
                    val: SymExpr::Addr(0x8000),
                });
                self.split_cur_block(insts, VmirTerm::Jump(done_bb), done_bb);
            }
        }
        let out_hi = self.w32_mov16(RegClass::Any16, hl_hi, insts);
        self.vals.insert(dst, ValBinding::Pair32(out_lo, out_hi));
        Some(())
    }

    fn lower_bitwise_32(
        &mut self,
        dst: ValueId,
        op: IrBinOp,
        lhs: ValueId,
        rhs: ValueId,
        insts: &mut Vec<VmirInst>,
    ) -> Option<()> {
        let alu = match op {
            IrBinOp::BitAnd => AluOp8::And,
            IrBinOp::BitOr => AluOp8::Or,
            IrBinOp::BitXor => AluOp8::Xor,
            _ => return None,
        };
        let (var_id, const_rhs) = match (self.w32_const_u32(lhs), self.w32_const_u32(rhs)) {
            (Some(c), None) => (rhs, Some(c)),
            (None, Some(c)) => (lhs, Some(c)),
            _ => (lhs, None),
        };
        if let Some(c) = const_rhs {
            let (lo, hi) = self.materialize_pair32(var_id, insts)?;
            let apply_byte =
                |this: &mut Self, b: VReg, k: u8, insts: &mut Vec<VmirInst>| match (op, k) {
                    (IrBinOp::BitAnd, 0xFF) | (IrBinOp::BitOr | IrBinOp::BitXor, 0) => b,
                    (IrBinOp::BitAnd, 0) => {
                        let z = this.vmir.new_vreg(RegClass::Gpr8);
                        insts.push(VmirInst::Const8 { dst: z, val: 0 });
                        z
                    }
                    (IrBinOp::BitOr, 0xFF) => {
                        let f = this.vmir.new_vreg(RegClass::Gpr8);
                        insts.push(VmirInst::Const8 { dst: f, val: 0xFF });
                        f
                    }
                    _ => {
                        let a0 = this.emit_mov8_to(b, RegClass::Acc8, insts);
                        let a1 = this.emit_alu8_acc(alu, a0, VOp8::Imm(k), insts);
                        this.emit_mov8_to(a1, RegClass::Gpr8, insts)
                    }
                };
            let apply_word =
                |this: &mut Self, w: VReg, k16: u16, insts: &mut Vec<VmirInst>| match (op, k16) {
                    (IrBinOp::BitAnd, 0xFFFF) | (IrBinOp::BitOr | IrBinOp::BitXor, 0) => w,
                    (IrBinOp::BitAnd, 0) => this.w32_const16(RegClass::Any16, 0, insts),
                    (IrBinOp::BitOr, 0xFFFF) => this.w32_const16(RegClass::Any16, 0xFFFF, insts),
                    _ => {
                        let (h, l) = this.emit_pair_split(w, insts);
                        let nl = apply_byte(this, l, k16 as u8, insts);
                        let nh = apply_byte(this, h, (k16 >> 8) as u8, insts);
                        this.w32_pair_join(nh, nl, insts)
                    }
                };
            let out_lo = apply_word(self, lo, c as u16, insts);
            let out_hi = apply_word(self, hi, (c >> 16) as u16, insts);
            self.vals.insert(dst, ValBinding::Pair32(out_lo, out_hi));
            return Some(());
        }

        let (l_lo, l_hi) = self.materialize_pair32(lhs, insts)?;
        let (r_lo, r_hi) = self.materialize_pair32(rhs, insts)?;
        let apply_word = |this: &mut Self, lw: VReg, rw: VReg, insts: &mut Vec<VmirInst>| {
            let (lh, ll) = this.emit_pair_split(lw, insts);
            let (rh, rl) = this.emit_pair_split(rw, insts);
            let al0 = this.emit_mov8_to(ll, RegClass::Acc8, insts);
            let al1 = this.emit_alu8_acc(alu, al0, VOp8::VReg(rl), insts);
            let nl = this.emit_mov8_to(al1, RegClass::Gpr8, insts);
            let ah0 = this.emit_mov8_to(lh, RegClass::Acc8, insts);
            let ah1 = this.emit_alu8_acc(alu, ah0, VOp8::VReg(rh), insts);
            let nh = this.emit_mov8_to(ah1, RegClass::Gpr8, insts);
            this.w32_pair_join(nh, nl, insts)
        };
        let out_lo = apply_word(self, l_lo, r_lo, insts);
        let out_hi = apply_word(self, l_hi, r_hi, insts);
        self.vals.insert(dst, ValBinding::Pair32(out_lo, out_hi));
        Some(())
    }

    fn const_shift_amt32(&self, rhs: ValueId) -> Option<u8> {
        match self.vals.get(&rhs) {
            Some(ValBinding::Const8(b)) => Some(*b),
            Some(ValBinding::Const16(w)) => Some((*w).min(32) as u8),
            Some(ValBinding::Const32(c)) => Some((*c).min(32) as u8),
            _ => None,
        }
    }

    fn materialize_shift_amt8(&mut self, rhs: ValueId, insts: &mut Vec<VmirInst>) -> Option<VReg> {
        match self.vals.get(&rhs)?.clone() {
            ValBinding::Const8(b) => {
                let a = self.vmir.new_vreg(RegClass::Acc8);
                insts.push(VmirInst::Const8 { dst: a, val: b });
                Some(a)
            }
            ValBinding::Const16(w) => {
                let a = self.vmir.new_vreg(RegClass::Acc8);
                insts.push(VmirInst::Const8 {
                    dst: a,
                    val: w as u8,
                });
                Some(a)
            }
            ValBinding::Const32(c) => {
                let a = self.vmir.new_vreg(RegClass::Acc8);
                insts.push(VmirInst::Const8 {
                    dst: a,
                    val: c as u8,
                });
                Some(a)
            }
            ValBinding::VReg(v) => match self.vmir.vregs[v.0 as usize].width {
                VRegWidth::W8 => Some(self.emit_mov8_to(v, RegClass::Acc8, insts)),
                VRegWidth::W16 => {
                    let lo = self.emit_pair_split(v, insts).1;
                    Some(self.emit_mov8_to(lo, RegClass::Acc8, insts))
                }
            },
            ValBinding::Pair32(lo, _) => {
                let b0 = self.emit_pair_split(lo, insts).1;
                Some(self.emit_mov8_to(b0, RegClass::Acc8, insts))
            }
            _ => None,
        }
    }

    fn emit_shift4_bytes_step(
        op: IrBinOp,
        signed: bool,
        b0: VReg,
        b1: VReg,
        b2: VReg,
        b3: VReg,
        insts: &mut Vec<VmirInst>,
    ) {
        if op == IrBinOp::Shl {
            insts.push(VmirInst::Shift8 {
                op: ShiftOp::Sla,
                dst: b0,
                src: b0,
            });
            insts.push(VmirInst::Shift8 {
                op: ShiftOp::Rl,
                dst: b1,
                src: b1,
            });
            insts.push(VmirInst::Shift8 {
                op: ShiftOp::Rl,
                dst: b2,
                src: b2,
            });
            insts.push(VmirInst::Shift8 {
                op: ShiftOp::Rl,
                dst: b3,
                src: b3,
            });
        } else {
            let hi_op = if signed { ShiftOp::Sra } else { ShiftOp::Srl };
            insts.push(VmirInst::Shift8 {
                op: hi_op,
                dst: b3,
                src: b3,
            });
            insts.push(VmirInst::Shift8 {
                op: ShiftOp::Rr,
                dst: b2,
                src: b2,
            });
            insts.push(VmirInst::Shift8 {
                op: ShiftOp::Rr,
                dst: b1,
                src: b1,
            });
            insts.push(VmirInst::Shift8 {
                op: ShiftOp::Rr,
                dst: b0,
                src: b0,
            });
        }
    }

    pub(super) fn emit_const_shl32(
        &mut self,
        (lo, hi): (VReg, VReg),
        k: u8,
        insts: &mut Vec<VmirInst>,
    ) -> (VReg, VReg) {
        match k {
            0 => (lo, hi),
            32.. => (
                self.w32_const16(RegClass::Any16, 0, insts),
                self.w32_const16(RegClass::Any16, 0, insts),
            ),
            24..=31 => {
                let b0 = self.emit_pair_split(lo, insts).1;
                let top = if k == 24 {
                    b0
                } else {
                    self.emit_const_shl8_pub(b0, k - 24, insts)
                };
                let z8 = self.vmir.new_vreg(RegClass::Gpr8);
                insts.push(VmirInst::Const8 { dst: z8, val: 0 });
                let out_lo = self.w32_const16(RegClass::Any16, 0, insts);
                let out_hi = self.w32_pair_join(top, z8, insts);
                (out_lo, out_hi)
            }
            16 => (self.w32_const16(RegClass::Any16, 0, insts), lo),
            17..=23 => {
                let out_lo = self.w32_const16(RegClass::Any16, 0, insts);
                let out_hi = self.emit_const_shl16(lo, k - 16, insts);
                (out_lo, out_hi)
            }
            8..=15 => {
                let (b1, b0) = self.emit_pair_split(lo, insts);
                let (_, b2) = self.emit_pair_split(hi, insts);
                // Shift by 8 bytes first: (0, b0, b1, b2)
                let rem = k - 8;
                let (n1, n2, n3) = if rem == 0 {
                    (b0, b1, b2)
                } else {
                    let s1 = self.emit_mov8_to(b0, RegClass::Gpr8, insts);
                    let s2 = self.emit_mov8_to(b1, RegClass::Gpr8, insts);
                    let s3 = self.emit_mov8_to(b2, RegClass::Gpr8, insts);
                    if rem <= 2 {
                        for _ in 0..rem {
                            insts.push(VmirInst::Shift8 {
                                op: ShiftOp::Sla,
                                dst: s1,
                                src: s1,
                            });
                            insts.push(VmirInst::Shift8 {
                                op: ShiftOp::Rl,
                                dst: s2,
                                src: s2,
                            });
                            insts.push(VmirInst::Shift8 {
                                op: ShiftOp::Rl,
                                dst: s3,
                                src: s3,
                            });
                        }
                    } else {
                        let cnt = self.vmir.new_vreg(RegClass::B8);
                        insts.push(VmirInst::Const8 { dst: cnt, val: rem });
                        let (lp_bb, done_bb) = (self.alloc_vbid(), self.alloc_vbid());
                        self.split_cur_block(insts, VmirTerm::Jump(lp_bb), lp_bb);
                        insts.push(VmirInst::Shift8 {
                            op: ShiftOp::Sla,
                            dst: s1,
                            src: s1,
                        });
                        insts.push(VmirInst::Shift8 {
                            op: ShiftOp::Rl,
                            dst: s2,
                            src: s2,
                        });
                        insts.push(VmirInst::Shift8 {
                            op: ShiftOp::Rl,
                            dst: s3,
                            src: s3,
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
                    (s1, s2, s3)
                };
                let z8 = self.vmir.new_vreg(RegClass::Gpr8);
                insts.push(VmirInst::Const8 { dst: z8, val: 0 });
                let out_lo = self.w32_pair_join(n1, z8, insts);
                let out_hi = self.w32_pair_join(n3, n2, insts);
                (out_lo, out_hi)
            }
            1..=7 => {
                let (b1, b0) = self.emit_pair_split(lo, insts);
                let (b3, b2) = self.emit_pair_split(hi, insts);
                if k <= 2 {
                    for _ in 0..k {
                        Self::emit_shift4_bytes_step(IrBinOp::Shl, false, b0, b1, b2, b3, insts);
                    }
                } else {
                    let cnt = self.vmir.new_vreg(RegClass::B8);
                    insts.push(VmirInst::Const8 { dst: cnt, val: k });
                    let (lp_bb, done_bb) = (self.alloc_vbid(), self.alloc_vbid());
                    self.split_cur_block(insts, VmirTerm::Jump(lp_bb), lp_bb);
                    Self::emit_shift4_bytes_step(IrBinOp::Shl, false, b0, b1, b2, b3, insts);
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
                let out_lo = self.w32_pair_join(b1, b0, insts);
                let out_hi = self.w32_pair_join(b3, b2, insts);
                (out_lo, out_hi)
            }
        }
    }

    pub(super) fn emit_const_shr32(
        &mut self,
        (lo, hi): (VReg, VReg),
        k: u8,
        signed: bool,
        insts: &mut Vec<VmirInst>,
    ) -> (VReg, VReg) {
        if k == 0 {
            return (lo, hi);
        }
        if k >= 32 || (signed && k == 31) {
            if !signed {
                return (
                    self.w32_const16(RegClass::Any16, 0, insts),
                    self.w32_const16(RegClass::Any16, 0, insts),
                );
            }
            let msb = self.emit_pair_split(hi, insts).0;
            let sw = self.sign_word16_from_byte(msb, insts);
            return (sw, sw);
        }
        match k {
            24..=31 => {
                let b3 = self.emit_pair_split(hi, insts).0;
                let shifted = self.emit_const_shr8(b3, k - 24, signed, insts);
                self.emit_ext8_to_32(shifted, signed, insts)
            }
            16 => self.emit_ext16_to_32(hi, signed, insts),
            17..=23 => {
                let shifted = self.emit_const_shr16_pub(hi, k - 16, signed, insts);
                self.emit_ext16_to_32(shifted, signed, insts)
            }
            8..=15 => {
                let (b1, _) = self.emit_pair_split(lo, insts);
                let (b3, b2) = self.emit_pair_split(hi, insts);
                // Shift by 8 bytes first: (b1, b2, b3, sign_or_0)
                let rem = k - 8;
                let (n0, n1, n2) = if rem == 0 {
                    (b1, b2, b3)
                } else {
                    let hi_op = if signed { ShiftOp::Sra } else { ShiftOp::Srl };
                    let s0 = self.emit_mov8_to(b1, RegClass::Gpr8, insts);
                    let s1 = self.emit_mov8_to(b2, RegClass::Gpr8, insts);
                    let s2 = self.emit_mov8_to(b3, RegClass::Gpr8, insts);
                    if rem <= 2 {
                        for _ in 0..rem {
                            insts.push(VmirInst::Shift8 {
                                op: hi_op,
                                dst: s2,
                                src: s2,
                            });
                            insts.push(VmirInst::Shift8 {
                                op: ShiftOp::Rr,
                                dst: s1,
                                src: s1,
                            });
                            insts.push(VmirInst::Shift8 {
                                op: ShiftOp::Rr,
                                dst: s0,
                                src: s0,
                            });
                        }
                    } else {
                        let cnt = self.vmir.new_vreg(RegClass::B8);
                        insts.push(VmirInst::Const8 { dst: cnt, val: rem });
                        let (lp_bb, done_bb) = (self.alloc_vbid(), self.alloc_vbid());
                        self.split_cur_block(insts, VmirTerm::Jump(lp_bb), lp_bb);
                        insts.push(VmirInst::Shift8 {
                            op: hi_op,
                            dst: s2,
                            src: s2,
                        });
                        insts.push(VmirInst::Shift8 {
                            op: ShiftOp::Rr,
                            dst: s1,
                            src: s1,
                        });
                        insts.push(VmirInst::Shift8 {
                            op: ShiftOp::Rr,
                            dst: s0,
                            src: s0,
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
                    (s0, s1, s2)
                };
                let n3 = if signed {
                    let sa = self.emit_sign_mask_acc8(n2, insts);
                    self.emit_mov8_to(sa, RegClass::Gpr8, insts)
                } else {
                    let z = self.vmir.new_vreg(RegClass::Gpr8);
                    insts.push(VmirInst::Const8 { dst: z, val: 0 });
                    z
                };
                let out_lo = self.w32_pair_join(n1, n0, insts);
                let out_hi = self.w32_pair_join(n3, n2, insts);
                (out_lo, out_hi)
            }
            1..=7 => {
                let (b1, b0) = self.emit_pair_split(lo, insts);
                let (b3, b2) = self.emit_pair_split(hi, insts);
                if k <= 2 {
                    for _ in 0..k {
                        Self::emit_shift4_bytes_step(IrBinOp::Shr, signed, b0, b1, b2, b3, insts);
                    }
                } else {
                    let cnt = self.vmir.new_vreg(RegClass::B8);
                    insts.push(VmirInst::Const8 { dst: cnt, val: k });
                    let (lp_bb, done_bb) = (self.alloc_vbid(), self.alloc_vbid());
                    self.split_cur_block(insts, VmirTerm::Jump(lp_bb), lp_bb);
                    Self::emit_shift4_bytes_step(IrBinOp::Shr, signed, b0, b1, b2, b3, insts);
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
                let out_lo = self.w32_pair_join(b1, b0, insts);
                let out_hi = self.w32_pair_join(b3, b2, insts);
                (out_lo, out_hi)
            }
            _ => unreachable!(),
        }
    }

    fn lower_shift_32(
        &mut self,
        dst: ValueId,
        op: IrBinOp,
        signed: bool,
        lhs: ValueId,
        rhs: ValueId,
        insts: &mut Vec<VmirInst>,
    ) -> Option<()> {
        let pair = self.materialize_pair32(lhs, insts)?;
        if let Some(k) = self.const_shift_amt32(rhs) {
            let (out_lo, out_hi) = if op == IrBinOp::Shl {
                self.emit_const_shl32(pair, k, insts)
            } else {
                self.emit_const_shr32(pair, k, signed, insts)
            };
            self.vals.insert(dst, ValBinding::Pair32(out_lo, out_hi));
            return Some(());
        }

        // Runtime 32-bit shift: skip loop when count == 0, else iterate `djnz` on 4 bytes.
        let (b1, b0) = self.emit_pair_split(pair.0, insts);
        let (b3, b2) = self.emit_pair_split(pair.1, insts);
        let a_cnt = self.materialize_shift_amt8(rhs, insts)?;
        let cnt = self.emit_mov8_to(a_cnt, RegClass::B8, insts);
        insts.push(VmirInst::Alu8 {
            op: AluOp8::Or,
            dst: None,
            lhs: a_cnt,
            rhs: VOp8::VReg(a_cnt),
        });
        let (lp_bb, done_bb) = (self.alloc_vbid(), self.alloc_vbid());
        self.split_cur_block(
            insts,
            VmirTerm::CondJump {
                cond: Cond::Z,
                then_bb: done_bb,
                else_bb: lp_bb,
            },
            lp_bb,
        );
        Self::emit_shift4_bytes_step(op, signed, b0, b1, b2, b3, insts);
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
        let out_lo = self.w32_pair_join(b1, b0, insts);
        let out_hi = self.w32_pair_join(b3, b2, insts);
        self.vals.insert(dst, ValBinding::Pair32(out_lo, out_hi));
        Some(())
    }

    #[allow(clippy::too_many_arguments)]
    fn lower_mul_div_rem_32(
        &mut self,
        dst: ValueId,
        op: IrBinOp,
        mode: ArithMode,
        signed: bool,
        lhs: ValueId,
        rhs: ValueId,
        insts: &mut Vec<VmirInst>,
    ) -> Option<()> {
        let sat = mode == ArithMode::Saturating;

        // Wrapping Mul by constant power-of-2 -> shift left.
        if op == IrBinOp::Mul && !sat {
            let pow2_side = match (self.w32_const_u32(lhs), self.w32_const_u32(rhs)) {
                (_, Some(0)) | (Some(0), _) => {
                    self.vals.insert(dst, ValBinding::Const32(0));
                    return Some(());
                }
                (_, Some(k)) if k.is_power_of_two() => Some((lhs, k.trailing_zeros() as u8)),
                (Some(k), _) if k.is_power_of_two() => Some((rhs, k.trailing_zeros() as u8)),
                _ => None,
            };
            if let Some((v, sh)) = pow2_side {
                let pair = self.materialize_pair32(v, insts)?;
                let (out_lo, out_hi) = self.emit_const_shl32(pair, sh, insts);
                self.vals.insert(dst, ValBinding::Pair32(out_lo, out_hi));
                return Some(());
            }
            // Fast 16x16 -> 32 multiply when both operands are proven 16-bit bounded.
            let both_u16 = !signed && self.is_u16_bounded_32(lhs) && self.is_u16_bounded_32(rhs);
            let both_i16 = signed && self.is_i16_bounded_32(lhs) && self.is_i16_bounded_32(rhs);
            if both_u16 || both_i16 {
                let (l_lo, _) = self.materialize_pair32(lhs, insts)?;
                let (r_lo, _) = self.materialize_pair32(rhs, insts)?;
                let out_lo = self.vmir.new_vreg(RegClass::Any16);
                let out_hi = self.vmir.new_vreg(RegClass::Any16);
                insts.push(VmirInst::Call {
                    target: if both_i16 {
                        "__aun_muls16_32"
                    } else {
                        "__aun_mulu16_32"
                    }
                    .to_string(),
                    args: vec![(l_lo, R_DE), (r_lo, R_BC)],
                    rets: vec![(out_hi, R_HL), (out_lo, R_DE)],
                    clobbers: RegMask::MAIN_CALLER_SAVED,
                });
                self.vals.insert(dst, ValBinding::Pair32(out_lo, out_hi));
                return Some(());
            }
        }

        // Fast unsigned Div/Rem by constant power-of-2 or 8-bit divisor (1..=255).
        if matches!(op, IrBinOp::Div | IrBinOp::Rem)
            && !signed
            && let Some(k) = self.w32_const_u32(rhs)
        {
            if k == 1 {
                if op == IrBinOp::Div {
                    let b = self.vals.get(&lhs)?.clone();
                    self.vals.insert(dst, b);
                } else {
                    self.vals.insert(dst, ValBinding::Const32(0));
                }
                return Some(());
            }
            if k.is_power_of_two() {
                if op == IrBinOp::Div {
                    let pair = self.materialize_pair32(lhs, insts)?;
                    let (out_lo, out_hi) =
                        self.emit_const_shr32(pair, k.trailing_zeros() as u8, false, insts);
                    self.vals.insert(dst, ValBinding::Pair32(out_lo, out_hi));
                    return Some(());
                }
                let mask_val = k - 1;
                let (lo, hi) = self.materialize_pair32(lhs, insts)?;
                let apply_mask16 =
                    |this: &mut Self, w: VReg, m: u16, insts: &mut Vec<VmirInst>| match m {
                        0 => this.w32_const16(RegClass::Any16, 0, insts),
                        0xFFFF => w,
                        _ => {
                            let (h, l) = this.emit_pair_split(w, insts);
                            let nl = if (m as u8) == 0xFF {
                                l
                            } else if (m as u8) == 0 {
                                let z = this.vmir.new_vreg(RegClass::Gpr8);
                                insts.push(VmirInst::Const8 { dst: z, val: 0 });
                                z
                            } else {
                                let a0 = this.emit_mov8_to(l, RegClass::Acc8, insts);
                                let a1 =
                                    this.emit_alu8_acc(AluOp8::And, a0, VOp8::Imm(m as u8), insts);
                                this.emit_mov8_to(a1, RegClass::Gpr8, insts)
                            };
                            let mh = (m >> 8) as u8;
                            let nh = if mh == 0xFF {
                                h
                            } else if mh == 0 {
                                let z = this.vmir.new_vreg(RegClass::Gpr8);
                                insts.push(VmirInst::Const8 { dst: z, val: 0 });
                                z
                            } else {
                                let a0 = this.emit_mov8_to(h, RegClass::Acc8, insts);
                                let a1 = this.emit_alu8_acc(AluOp8::And, a0, VOp8::Imm(mh), insts);
                                this.emit_mov8_to(a1, RegClass::Gpr8, insts)
                            };
                            this.w32_pair_join(nh, nl, insts)
                        }
                    };
                let out_lo = apply_mask16(self, lo, mask_val as u16, insts);
                let out_hi = apply_mask16(self, hi, (mask_val >> 16) as u16, insts);
                self.vals.insert(dst, ValBinding::Pair32(out_lo, out_hi));
                return Some(());
            }
            if (1..=255).contains(&k) {
                let (l_lo, l_hi) = self.materialize_pair32(lhs, insts)?;
                let div_c = self.vmir.new_vreg(RegClass::Any8);
                insts.push(VmirInst::Const8 {
                    dst: div_c,
                    val: k as u8,
                });
                let quot_lo = self.vmir.new_vreg(RegClass::Any16);
                let quot_hi = self.vmir.new_vreg(RegClass::Any16);
                let rem_a = self.vmir.new_vreg(RegClass::Any8);
                let rets = if op == IrBinOp::Div {
                    vec![(quot_hi, R_HL), (quot_lo, R_DE)]
                } else {
                    vec![(rem_a, R_A)]
                };
                insts.push(VmirInst::Call {
                    target: "__aun_udivrem32_8".to_string(),
                    args: vec![(l_hi, R_HL), (l_lo, R_DE), (div_c, R_C)],
                    rets,
                    clobbers: RegMask::A
                        .union(RegMask::B)
                        .union(RegMask::DE)
                        .union(RegMask::HL),
                });
                if op == IrBinOp::Div {
                    self.vals.insert(dst, ValBinding::Pair32(quot_lo, quot_hi));
                } else {
                    let (r_lo, r_hi) = self.emit_ext8_to_32(rem_a, false, insts);
                    self.vals.insert(dst, ValBinding::Pair32(r_lo, r_hi));
                }
                return Some(());
            }
        }

        // General 32-bit helper call: push rhs_hi, push rhs_lo, pass lhs in HLDE, pop 2 words.
        let helper = match (op, signed, sat) {
            (IrBinOp::Mul, false, true) => "__aun_umulsat32",
            (IrBinOp::Mul, true, true) => "__aun_smulsat32",
            (IrBinOp::Mul, _, false) => "__aun_mul32",
            (IrBinOp::Div, false, _) => "__aun_udiv32",
            (IrBinOp::Rem, false, _) => "__aun_urem32",
            (IrBinOp::Div, true, _) => "__aun_sdiv32",
            (IrBinOp::Rem, true, _) => "__aun_srem32",
            _ => return None,
        };
        let (r_lo, r_hi) = self.materialize_pair32(rhs, insts)?;
        let (l_lo, l_hi) = self.materialize_pair32(lhs, insts)?;
        insts.push(VmirInst::Push16(r_hi));
        insts.push(VmirInst::Push16(r_lo));
        let out_lo = self.vmir.new_vreg(RegClass::Any16);
        let out_hi = self.vmir.new_vreg(RegClass::Any16);
        insts.push(VmirInst::Call {
            target: helper.to_string(),
            args: vec![(l_hi, R_HL), (l_lo, R_DE)],
            rets: vec![(out_hi, R_HL), (out_lo, R_DE)],
            clobbers: RegMask::MAIN_CALLER_SAVED,
        });
        // Pop stacked rhs into BC (disjoint from returned HLDE).
        let trash1 = self.vmir.new_vreg(RegClass::Fixed16(PhysReg16::BC));
        let trash2 = self.vmir.new_vreg(RegClass::Fixed16(PhysReg16::BC));
        insts.push(VmirInst::Pop16(trash1));
        insts.push(VmirInst::Pop16(trash2));
        self.vals.insert(dst, ValBinding::Pair32(out_lo, out_hi));
        Some(())
    }

    fn is_u16_bounded_32(&self, vid: ValueId) -> bool {
        self.u16_bounded32.contains(&vid) || self.w32_const_u32(vid).is_some_and(|c| c <= 0xFFFF)
    }

    fn is_i16_bounded_32(&self, vid: ValueId) -> bool {
        self.i16_bounded32.contains(&vid)
            || self
                .w32_const_u32(vid)
                .is_some_and(|c| i16::try_from(c as i32).is_ok())
    }

    // -------------------------------------------------------------------------
    // 32-bit Comparisons (Fused Branch & Materialized Bool) & Switch
    // -------------------------------------------------------------------------

    #[allow(clippy::too_many_arguments)]
    pub(super) fn emit_fused_branch_cmp_32(
        &mut self,
        op: IrBinOp,
        signed: bool,
        lhs: ValueId,
        rhs: ValueId,
        v_then: VBlockId,
        v_else: VBlockId,
        insts: &mut Vec<VmirInst>,
    ) -> Option<VmirTerm> {
        if let (Some(ca), Some(cb)) = (self.w32_const_u32(lhs), self.w32_const_u32(rhs))
            && let Some(res) = eval_const_cmp32(op, signed, ca, cb)
        {
            return Some(VmirTerm::Jump(if res { v_then } else { v_else }));
        }

        // Fast zero-test for Eq/Ne (and unsigned > 0 / <= 0).
        let zero_pair = match op {
            IrBinOp::Eq if self.w32_const_u32(rhs) == Some(0) => Some((lhs, Cond::Z)),
            IrBinOp::Ne if self.w32_const_u32(rhs) == Some(0) => Some((lhs, Cond::NZ)),
            IrBinOp::Eq if self.w32_const_u32(lhs) == Some(0) => Some((rhs, Cond::Z)),
            IrBinOp::Ne if self.w32_const_u32(lhs) == Some(0) => Some((rhs, Cond::NZ)),
            IrBinOp::Gt if !signed && self.w32_const_u32(rhs) == Some(0) => Some((lhs, Cond::NZ)),
            IrBinOp::Le if !signed && self.w32_const_u32(rhs) == Some(0) => Some((lhs, Cond::Z)),
            _ => None,
        };
        if let Some((v, cond)) = zero_pair {
            let (lo, hi) = self.materialize_pair32(v, insts)?;
            let _ = self.emit_or_all4_acc8(lo, hi, insts);
            return Some(VmirTerm::CondJump {
                cond,
                then_bb: v_then,
                else_bb: v_else,
            });
        }

        // Fast signed `< 0` / `>= 0` test via `bit 7, msb`.
        if signed && matches!(op, IrBinOp::Lt | IrBinOp::Ge) && self.w32_const_u32(rhs) == Some(0) {
            let (_, hi) = self.materialize_pair32(lhs, insts)?;
            let msb = self.emit_pair_split(hi, insts).0;
            insts.push(VmirInst::Bit {
                bit: 7,
                target: VOp8::VReg(msb),
            });
            return Some(VmirTerm::CondJump {
                cond: if op == IrBinOp::Lt { Cond::NZ } else { Cond::Z },
                then_bb: v_then,
                else_bb: v_else,
            });
        }

        if matches!(op, IrBinOp::Eq | IrBinOp::Ne) {
            let (eq_bb, ne_bb) = if op == IrBinOp::Eq {
                (v_then, v_else)
            } else {
                (v_else, v_then)
            };
            let (l_lo, l_hi) = self.materialize_pair32(lhs, insts)?;
            let (r_lo, r_hi) = self.materialize_pair32(rhs, insts)?;
            let check_hi_bb = self.alloc_vbid();
            let hl_lo = self.w32_mov16(RegClass::Hl16, l_lo, insts);
            let de_lo = self.w32_mov16(RegClass::BcDe16, r_lo, insts);
            let diff_lo = self.vmir.new_vreg(RegClass::Hl16);
            insts.push(VmirInst::ClearCarry);
            insts.push(VmirInst::SbcHl {
                dst: diff_lo,
                lhs: hl_lo,
                rhs: de_lo,
            });
            self.split_cur_block(
                insts,
                VmirTerm::CondJump {
                    cond: Cond::NZ,
                    then_bb: ne_bb,
                    else_bb: check_hi_bb,
                },
                check_hi_bb,
            );
            let hl_hi = self.w32_mov16(RegClass::Hl16, l_hi, insts);
            let de_hi = self.w32_mov16(RegClass::BcDe16, r_hi, insts);
            let diff_hi = self.vmir.new_vreg(RegClass::Hl16);
            insts.push(VmirInst::ClearCarry);
            insts.push(VmirInst::SbcHl {
                dst: diff_hi,
                lhs: hl_hi,
                rhs: de_hi,
            });
            return Some(VmirTerm::CondJump {
                cond: Cond::Z,
                then_bb: eq_bb,
                else_bb: ne_bb,
            });
        }

        // Ordered 32-bit comparison: pre-bias signed high words BEFORE low-word `sbc hl, de`
        // so carry flows directly into high-word `sbc hl, de` with zero `push af`/`pop af`.
        let (a_id, b_id, want_lt) = match op {
            IrBinOp::Lt => (lhs, rhs, true),
            IrBinOp::Ge => (lhs, rhs, false),
            IrBinOp::Gt => (rhs, lhs, true),
            IrBinOp::Le => (rhs, lhs, false),
            _ => return None,
        };
        let (a_lo, a_hi) = self.materialize_biased_pair32(a_id, signed, insts)?;
        let (b_lo, b_hi) = self.materialize_biased_pair32(b_id, signed, insts)?;
        let hl_lo = self.w32_mov16(RegClass::Hl16, a_lo, insts);
        let de_lo = self.w32_mov16(RegClass::BcDe16, b_lo, insts);
        let de_hi = self.w32_mov16(RegClass::BcDe16, b_hi, insts);
        let diff_lo = self.vmir.new_vreg(RegClass::Hl16);
        insts.push(VmirInst::ClearCarry);
        insts.push(VmirInst::SbcHl {
            dst: diff_lo,
            lhs: hl_lo,
            rhs: de_lo,
        });
        let hl_hi = self.w32_mov16(RegClass::Hl16, a_hi, insts);
        let diff_hi = self.vmir.new_vreg(RegClass::Hl16);
        insts.push(VmirInst::SbcHl {
            dst: diff_hi,
            lhs: hl_hi,
            rhs: de_hi,
        });
        Some(VmirTerm::CondJump {
            cond: if want_lt { Cond::C } else { Cond::NC },
            then_bb: v_then,
            else_bb: v_else,
        })
    }

    pub(super) fn lower_materialized_cmp_32(
        &mut self,
        dst: ValueId,
        op: IrBinOp,
        signed: bool,
        lhs: ValueId,
        rhs: ValueId,
        insts: &mut Vec<VmirInst>,
    ) -> Option<()> {
        self.val_width.insert(dst, VRegWidth::W8);
        if let (Some(ca), Some(cb)) = (self.w32_const_u32(lhs), self.w32_const_u32(rhs))
            && let Some(res) = eval_const_cmp32(op, signed, ca, cb)
        {
            self.vals.insert(dst, ValBinding::Const8(u8::from(res)));
            return Some(());
        }

        // Branchless ordered comparison: pre-materialize `acc` BEFORE `ClearCarry` so `shadow_bank`
        // aligns `AF` bank before `SbcHl` sets `C`.
        if matches!(op, IrBinOp::Lt | IrBinOp::Le | IrBinOp::Gt | IrBinOp::Ge) {
            let (a_id, b_id, want_lt) = match op {
                IrBinOp::Lt => (lhs, rhs, true),
                IrBinOp::Ge => (lhs, rhs, false),
                IrBinOp::Gt => (rhs, lhs, true),
                IrBinOp::Le => (rhs, lhs, false),
                _ => unreachable!(),
            };
            let (a_lo, a_hi) = self.materialize_biased_pair32(a_id, signed, insts)?;
            let (b_lo, b_hi) = self.materialize_biased_pair32(b_id, signed, insts)?;
            let hl_lo = self.w32_mov16(RegClass::Hl16, a_lo, insts);
            let de_lo = self.w32_mov16(RegClass::BcDe16, b_lo, insts);
            let de_hi = self.w32_mov16(RegClass::BcDe16, b_hi, insts);
            let dummy = self.vmir.new_vreg(RegClass::Acc8);
            insts.push(VmirInst::Const8 { dst: dummy, val: 0 });
            let diff_lo = self.vmir.new_vreg(RegClass::Hl16);
            insts.push(VmirInst::ClearCarry);
            insts.push(VmirInst::SbcHl {
                dst: diff_lo,
                lhs: hl_lo,
                rhs: de_lo,
            });
            let hl_hi = self.w32_mov16(RegClass::Hl16, a_hi, insts);
            let diff_hi = self.vmir.new_vreg(RegClass::Hl16);
            insts.push(VmirInst::SbcHl {
                dst: diff_hi,
                lhs: hl_hi,
                rhs: de_hi,
            });
            let mask = self.emit_alu8_acc(AluOp8::Sbc, dummy, VOp8::VReg(dummy), insts);
            let bit = self.emit_alu8_acc(AluOp8::And, mask, VOp8::Imm(1), insts);
            let res_a = if want_lt {
                bit
            } else {
                self.emit_alu8_acc(AluOp8::Xor, bit, VOp8::Imm(1), insts)
            };
            let out = self.emit_mov8_to(res_a, RegClass::Any8, insts);
            self.vals.insert(dst, ValBinding::VReg(out));
            return Some(());
        }

        // Eq / Ne: short-circuit via fused branch into `res = 1` / `res = 0`.
        let [t_bb, f_bb, done_bb] = std::array::from_fn(|_| self.alloc_vbid());
        let term = self.emit_fused_branch_cmp_32(op, signed, lhs, rhs, t_bb, f_bb, insts)?;
        let out = self.vmir.new_vreg(RegClass::Any8);
        self.split_cur_block(insts, term, t_bb);
        insts.push(VmirInst::Const8 { dst: out, val: 1 });
        self.split_cur_block(insts, VmirTerm::Jump(done_bb), f_bb);
        insts.push(VmirInst::Const8 { dst: out, val: 0 });
        self.split_cur_block(insts, VmirTerm::Jump(done_bb), done_bb);
        self.vals.insert(dst, ValBinding::VReg(out));
        Some(())
    }

    pub(super) fn lower_switch_32(
        &mut self,
        sw: &SwitchTerm,
        insts: &mut Vec<VmirInst>,
    ) -> Option<VmirTerm> {
        let default_vbb = self.bb_map[&sw.default_bb];
        let (d_lo, d_hi) = self.materialize_pair32(sw.discr, insts)?;
        let n = sw.cases.len();
        let mut next_ids = Vec::with_capacity(n);
        for i in 0..n {
            next_ids.push(if i + 1 < n {
                self.alloc_vbid()
            } else {
                default_vbb
            });
        }
        let mut first_term = None;
        for (i, &(val, tgt)) in sw.cases.iter().enumerate() {
            let tgt_vbb = self.bb_map[&tgt];
            let else_vbb = next_ids[i];
            let hi_vbb = self.alloc_vbid();
            let u = val as u32;
            let mut lo_insts = Vec::new();
            let hl_lo = self.w32_mov16(RegClass::Hl16, d_lo, &mut lo_insts);
            let k_lo = self.w32_const16(RegClass::BcDe16, u as u16, &mut lo_insts);
            let diff_lo = self.vmir.new_vreg(RegClass::Hl16);
            lo_insts.push(VmirInst::ClearCarry);
            lo_insts.push(VmirInst::SbcHl {
                dst: diff_lo,
                lhs: hl_lo,
                rhs: k_lo,
            });
            let lo_term = VmirTerm::CondJump {
                cond: Cond::Z,
                then_bb: hi_vbb,
                else_bb: else_vbb,
            };
            let mut hi_insts = Vec::new();
            let hl_hi = self.w32_mov16(RegClass::Hl16, d_hi, &mut hi_insts);
            let k_hi = self.w32_const16(RegClass::BcDe16, (u >> 16) as u16, &mut hi_insts);
            let diff_hi = self.vmir.new_vreg(RegClass::Hl16);
            hi_insts.push(VmirInst::ClearCarry);
            hi_insts.push(VmirInst::SbcHl {
                dst: diff_hi,
                lhs: hl_hi,
                rhs: k_hi,
            });
            let hi_term = VmirTerm::CondJump {
                cond: Cond::Z,
                then_bb: tgt_vbb,
                else_bb: else_vbb,
            };
            if i == 0 {
                insts.extend(lo_insts);
                first_term = Some(lo_term);
            } else {
                self.extra_blocks.push(VmirBlock {
                    id: next_ids[i - 1],
                    label: None,
                    insts: lo_insts,
                    term: lo_term,
                });
            }
            self.extra_blocks.push(VmirBlock {
                id: hi_vbb,
                label: None,
                insts: hi_insts,
                term: hi_term,
            });
        }
        first_term
    }

    // -------------------------------------------------------------------------
    // 32-bit Cast, FixedInt, and Select
    // -------------------------------------------------------------------------

    pub(super) fn lower_cast_32(
        &mut self,
        dst: ValueId,
        val: ValueId,
        from_ty: &IrType,
        to_ty: &IrType,
        insts: &mut Vec<VmirInst>,
    ) -> Option<()> {
        let from_32 = is_scalar_32(self.program, from_ty);
        let to_32 = is_scalar_32(self.program, to_ty);
        let fw = if from_32 {
            None
        } else {
            Some(is_scalar_1_or_2(self.program, from_ty)?)
        };
        let tw = if to_32 {
            None
        } else {
            Some(is_scalar_1_or_2(self.program, to_ty)?)
        };
        if let Some(w) = tw {
            self.val_width.insert(dst, w);
        }

        // 4-byte -> Bool.
        if *to_ty == IrType::Bool {
            if let Some(c) = self.w32_const_u32(val) {
                self.vals.insert(dst, ValBinding::Const8(u8::from(c != 0)));
                return Some(());
            }
            let (lo, hi) = self.materialize_pair32(val, insts)?;
            let a = self.emit_or_all4_acc8(lo, hi, insts);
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
        let from_signed = is_signed_int(from_ty)
            || matches!(from_ty, IrType::Enum { repr, .. } if repr.is_signed());

        // Constant fold whenever input is constant.
        let const_in: Option<u32> =
            if from_32 {
                self.w32_const_u32(val)
            } else {
                match (fw, self.vals.get(&val)) {
                    (Some(VRegWidth::W8), Some(ValBinding::Const8(b))) => Some(
                        eval_const_ext_to_32(u16::from(*b), VRegWidth::W8, from_signed),
                    ),
                    (Some(VRegWidth::W16), Some(ValBinding::Const16(w))) => {
                        Some(eval_const_ext_to_32(*w, VRegWidth::W16, from_signed))
                    }
                    _ => None,
                }
            };
        if let Some(c) = const_in {
            let shifted = if fixed_shift > 0 {
                eval_const_shl32(c, fixed_shift as u8)
            } else if fixed_shift < 0 {
                eval_const_shr32(c, (-fixed_shift) as u8, from_signed)
            } else {
                c
            };
            match tw {
                None => {
                    self.vals.insert(dst, ValBinding::Const32(shifted));
                }
                Some(VRegWidth::W16) => {
                    self.vals.insert(dst, ValBinding::Const16(shifted as u16));
                }
                Some(VRegWidth::W8) => {
                    self.vals.insert(dst, ValBinding::Const8(shifted as u8));
                }
            }
            return Some(());
        }

        if fixed_shift > 0 {
            let k = fixed_shift as u8;
            // Extend to 32-bit, then shift left by k, then narrow if needed.
            let pair = if from_32 {
                self.materialize_pair32(val, insts)?
            } else {
                let v = self.materialize_vreg(val, insts)?;
                match fw? {
                    VRegWidth::W8 => self.emit_ext8_to_32(v, from_signed, insts),
                    VRegWidth::W16 => self.emit_ext16_to_32(v, from_signed, insts),
                }
            };
            let (out_lo, out_hi) = self.emit_const_shl32(pair, k, insts);
            self.bind_narrow_or_32(dst, (out_lo, out_hi), tw, insts);
            return Some(());
        }

        if fixed_shift < 0 {
            let k = (-fixed_shift) as u8;
            if from_32 {
                let pair = self.materialize_pair32(val, insts)?;
                let (out_lo, out_hi) = self.emit_const_shr32(pair, k, from_signed, insts);
                self.bind_narrow_or_32(dst, (out_lo, out_hi), tw, insts);
            } else {
                let v = self.materialize_vreg(val, insts)?;
                let pair = match fw? {
                    VRegWidth::W8 => {
                        let s8 = self.emit_const_shr8(v, k, from_signed, insts);
                        self.emit_ext8_to_32(s8, from_signed, insts)
                    }
                    VRegWidth::W16 => {
                        let s16 = self.emit_const_shr16_pub(v, k, from_signed, insts);
                        self.emit_ext16_to_32(s16, from_signed, insts)
                    }
                };
                self.bind_narrow_or_32(dst, pair, tw, insts);
            }
            return Some(());
        }

        // Plain integer / enum / slice width conversion (`fixed_shift == 0`).
        match (fw, tw) {
            (None, None) => {
                let b = self.vals.get(&val)?.clone();
                self.vals.insert(dst, b);
            }
            (None, Some(VRegWidth::W16)) => {
                let (lo, _) = self.materialize_pair32(val, insts)?;
                self.vals.insert(dst, ValBinding::VReg(lo));
            }
            (None, Some(VRegWidth::W8)) => {
                let (lo, _) = self.materialize_pair32(val, insts)?;
                let b0 = self.emit_pair_split(lo, insts).1;
                self.vals.insert(dst, ValBinding::VReg(b0));
            }
            (Some(VRegWidth::W8), None) => {
                let v8 = self.materialize_vreg(val, insts)?;
                let (lo, hi) = self.emit_ext8_to_32(v8, from_signed, insts);
                self.vals.insert(dst, ValBinding::Pair32(lo, hi));
                if from_signed {
                    self.i16_bounded32.insert(dst);
                } else {
                    self.u16_bounded32.insert(dst);
                    self.i16_bounded32.insert(dst);
                }
            }
            (Some(VRegWidth::W16), None) => {
                let v16 = self.materialize_vreg(val, insts)?;
                let (lo, hi) = self.emit_ext16_to_32(v16, from_signed, insts);
                self.vals.insert(dst, ValBinding::Pair32(lo, hi));
                if from_signed {
                    self.i16_bounded32.insert(dst);
                } else {
                    self.u16_bounded32.insert(dst);
                }
            }
            _ => return None,
        }
        Some(())
    }

    fn bind_narrow_or_32(
        &mut self,
        dst: ValueId,
        (lo, hi): (VReg, VReg),
        tw: Option<VRegWidth>,
        insts: &mut Vec<VmirInst>,
    ) {
        match tw {
            None => {
                self.vals.insert(dst, ValBinding::Pair32(lo, hi));
            }
            Some(VRegWidth::W16) => {
                self.vals.insert(dst, ValBinding::VReg(lo));
            }
            Some(VRegWidth::W8) => {
                let b0 = self.emit_pair_split(lo, insts).1;
                self.vals.insert(dst, ValBinding::VReg(b0));
            }
        }
    }

    pub(super) fn lower_fixed_int_32(
        &mut self,
        dst: ValueId,
        val: ValueId,
        signed: bool,
        frac_bits: u8,
        insts: &mut Vec<VmirInst>,
    ) -> Option<()> {
        if let Some(c) = self.w32_const_u32(val) {
            self.vals.insert(
                dst,
                ValBinding::Const32(eval_const_shr32(c, frac_bits, signed)),
            );
            return Some(());
        }
        if frac_bits == 0 {
            let b = self.vals.get(&val)?.clone();
            self.vals.insert(dst, b);
            return Some(());
        }
        let pair = self.materialize_pair32(val, insts)?;
        let (out_lo, out_hi) = self.emit_const_shr32(pair, frac_bits, signed, insts);
        self.vals.insert(dst, ValBinding::Pair32(out_lo, out_hi));
        Some(())
    }

    pub(super) fn lower_select_32(
        &mut self,
        dst: ValueId,
        cond: ValueId,
        true_val: ValueId,
        false_val: ValueId,
        insts: &mut Vec<VmirInst>,
    ) -> Option<()> {
        if !self.vals.contains_key(&true_val) || !self.vals.contains_key(&false_val) {
            return None;
        }
        let const_choice = match self.vals.get(&cond) {
            Some(ValBinding::Const8(c)) => Some(if *c != 0 { true_val } else { false_val }),
            _ if true_val == false_val => Some(true_val),
            _ => None,
        };
        if let Some(chosen) = const_choice {
            let b = self.vals.get(&chosen)?.clone();
            self.vals.insert(dst, b);
            return Some(());
        }
        let a = self.materialize_acc8(cond, insts)?;
        insts.push(VmirInst::Alu8 {
            op: AluOp8::Or,
            dst: None,
            lhs: a,
            rhs: VOp8::VReg(a),
        });
        let out_lo = self.vmir.new_vreg(RegClass::Any16);
        let out_hi = self.vmir.new_vreg(RegClass::Any16);
        let [true_bb, false_bb, done_bb] = std::array::from_fn(|_| self.alloc_vbid());
        self.split_cur_block(
            insts,
            VmirTerm::CondJump {
                cond: Cond::NZ,
                then_bb: true_bb,
                else_bb: false_bb,
            },
            true_bb,
        );
        self.emit_assign_val_to_pair32(out_lo, out_hi, true_val, insts)?;
        self.split_cur_block(insts, VmirTerm::Jump(done_bb), false_bb);
        self.emit_assign_val_to_pair32(out_lo, out_hi, false_val, insts)?;
        self.split_cur_block(insts, VmirTerm::Jump(done_bb), done_bb);
        self.vals.insert(dst, ValBinding::Pair32(out_lo, out_hi));
        Some(())
    }
}
