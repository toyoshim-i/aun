//! 32-bit scalar (`u32`, `i32`, `Fixed<u32|i32, _>`, 4-byte `Enum`) and 4-byte slice
//! (`Slice`, `ConstSlice`) MIR -> VMIR instruction selection.
//!
//! Represents every 4-byte value as a pair of 16-bit virtual registers `(lo16, hi16)` (for slices,
//! `lo16` = data pointer, `hi16` = element count) matching Z80's `HLDE` ABI (`HL` = `hi16`,
//! `DE` = `lo16`). Keeping `VRegWidth = {W8, W16}` lets 32-bit values participate directly in
//! unified main + shadow register allocation with zero changes to `vmir/regalloc` or `lower`.

use super::*;
mod arith;

use arith::{eval_const_shl32, eval_const_shr32};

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
            ValBinding::VReg(v8) if self.vmir.vregs[v8.0 as usize].width == VRegWidth::W8 => {
                Some(self.emit_ext8_to_32(v8, false, insts))
            }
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
        if self.can_use_index
            && matches!(
                self.vmir.vregs[base.0 as usize].class,
                RegClass::Index16
                    | RegClass::Ptr16
                    | RegClass::Fixed16(PhysReg16::IX | PhysReg16::IY)
            )
        {
            let lo = self.vmir.new_vreg(RegClass::Gpr16);
            let hi = self.vmir.new_vreg(RegClass::Gpr16);
            if volatile {
                insts.push(VmirInst::VolatileBegin);
            }
            insts.push(VmirInst::LoadInd16 {
                dst: lo,
                base,
                disp: 0,
            });
            insts.push(VmirInst::LoadInd16 {
                dst: hi,
                base,
                disp: 2,
            });
            if volatile {
                insts.push(VmirInst::VolatileEnd);
            }
            return (lo, hi);
        }
        let p0 = self.w32_mov16(RegClass::Hl16, base, insts);
        let b0 = self.vmir.new_vreg(RegClass::Gpr8);
        let p1 = self.vmir.new_vreg(RegClass::Hl16);
        let b1 = self.vmir.new_vreg(RegClass::Gpr8);
        let p2 = self.vmir.new_vreg(RegClass::Hl16);
        let b2 = self.vmir.new_vreg(RegClass::Gpr8);
        let p3 = self.vmir.new_vreg(RegClass::Hl16);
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
        if self.can_use_index
            && matches!(
                self.vmir.vregs[base.0 as usize].class,
                RegClass::Index16
                    | RegClass::Ptr16
                    | RegClass::Fixed16(PhysReg16::IX | PhysReg16::IY)
            )
        {
            if volatile {
                insts.push(VmirInst::VolatileBegin);
            }
            insts.push(VmirInst::StoreInd16 {
                base,
                disp: 0,
                src: lo,
            });
            insts.push(VmirInst::StoreInd16 {
                base,
                disp: 2,
                src: hi,
            });
            if volatile {
                insts.push(VmirInst::VolatileEnd);
            }
            return;
        }
        let (b1, b0) = self.emit_pair_split(lo, insts);
        let (b3, b2) = self.emit_pair_split(hi, insts);
        let p0 = self.w32_mov16(RegClass::Hl16, base, insts);
        let p1 = self.vmir.new_vreg(RegClass::Hl16);
        let p2 = self.vmir.new_vreg(RegClass::Hl16);
        let p3 = self.vmir.new_vreg(RegClass::Hl16);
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
                if let Some(&ValBinding::VReg(v8)) = self.vals.get(&val)
                    && self.vmir.vregs[v8.0 as usize].width == VRegWidth::W8
                {
                    self.vals.insert(dst, ValBinding::VReg(v8));
                } else {
                    let (lo, _) = self.materialize_pair32(val, insts)?;
                    let b0 = self.emit_pair_split(lo, insts).1;
                    self.vals.insert(dst, ValBinding::VReg(b0));
                }
            }
            (Some(VRegWidth::W8), None) => {
                let v8 = self.materialize_vreg(val, insts)?;
                let (lo, hi) = self.emit_ext8_to_32(v8, from_signed, insts);
                self.vals.insert(dst, ValBinding::Pair32(lo, hi));
                if from_signed {
                    self.i16_bounded32.insert(dst);
                } else {
                    self.u8_bounded32.insert(dst);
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
