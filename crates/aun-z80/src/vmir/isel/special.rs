//! Lowering for special non-32-bit, non-HSM MIR instructions:
//! - Panic / Assert / Check / IndexAddr bounds & non-power-of-two scaling
//! - `DelayCycles` & custom `CriticalEnter` / `CriticalExit`
//! - `AddrFn` & `CallIndirect` (1B/2B/4B register + `in stack` signatures + `call_u16`)
//! - Full `InlineAsm` (including labels and 1B/2B memory `outputs`)
//! - Hardware BCD (`BcdCompare`, `BcdRight`, `BcdFromInt`, `BcdChain`, `BcdChainConst`,
//!   `BcdByte`, `BcdShiftByte`)
//! - `Pool*` (`PoolAlloc`, `PoolFree`, `PoolElemAddr`) & `Queue*` (`QueuePush`, `QueuePop`,
//!   `QueueIsEmpty`, `QueueLen`)

use super::*;

const R_A: PhysLoc = PhysLoc::Reg8(PhysReg8::A);
const R_D: PhysLoc = PhysLoc::Reg8(PhysReg8::D);
const R_E: PhysLoc = PhysLoc::Reg8(PhysReg8::E);
const R_BC: PhysLoc = PhysLoc::Reg16(PhysReg16::BC);
const R_DE: PhysLoc = PhysLoc::Reg16(PhysReg16::DE);
const R_HL: PhysLoc = PhysLoc::Reg16(PhysReg16::HL);
const CLOB_AHL: RegMask = RegMask::A.union(RegMask::HL);
const CLOB_ADEHL: RegMask = CLOB_AHL.union(RegMask::DE);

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

fn push_asm(
    insts: &mut Vec<VmirInst>,
    template: impl Into<String>,
    uses: &[(VReg, PhysLoc)],
    defs: &[(VReg, PhysLoc)],
    clobbers: RegMask,
) {
    insts.push(VmirInst::InlineAsm {
        template: template.into(),
        uses: uses.to_vec(),
        defs: defs.to_vec(),
        clobbers,
    });
}

fn push_alu_flags(insts: &mut Vec<VmirInst>, op: AluOp8, lhs: VReg, rhs: VOp8) {
    insts.push(VmirInst::Alu8 {
        op,
        dst: None,
        lhs,
        rhs,
    });
}

fn push_store_ind8(insts: &mut Vec<VmirInst>, base: VReg, src: VOp8) {
    insts.push(VmirInst::StoreInd8 { base, disp: 0, src });
}

/// Appends Z80 inline-asm testing odd-digit BCD carry + high-nibble overflow, masking the
/// final packed byte to `0x0F`, storing via `store`, and leaving `0`/`1` overflow in `A`.
fn push_bcd_odd_overflow(lines: &mut Vec<String>, hi: &str, lo: &str, store: &str, lbl: &str) {
    lines.push(format!(
        "ld {lo}, a\nld a, 0\nadc a, 0\nld {hi}, a\nld a, {lo}\nand 0xF0\nor {hi}\n\
         ld {hi}, 0\njr z, {lbl}\ninc {hi}\n{lbl}:\nld a, {lo}\nand 0x0F\n{store}\nld a, {hi}"
    ));
}

fn push_repeated_asm(lines: &mut Vec<String>, body: &str, step: &str, count: u8) {
    for i in 0..count {
        lines.push(body.to_string());
        if i + 1 < count {
            lines.push(step.to_string());
        }
    }
}

fn direct_bindings_non_overlapping(a: &ValBinding, b: &ValBinding, len: u16) -> bool {
    match (a, b) {
        (ValBinding::GlobalAddr(g1, o1), ValBinding::GlobalAddr(g2, o2)) => {
            g1 != g2 || (i32::from(*o1) - i32::from(*o2)).unsigned_abs() >= u32::from(len)
        }
        (ValBinding::FrameAddr(s1, o1), ValBinding::FrameAddr(s2, o2)) => {
            s1 != s2 || (i32::from(*o1) - i32::from(*o2)).unsigned_abs() >= u32::from(len)
        }
        (ValBinding::Const16(a1), ValBinding::Const16(a2)) => {
            (i32::from(*a1) - i32::from(*a2)).unsigned_abs() >= u32::from(len)
        }
        (ValBinding::GlobalAddr(..), ValBinding::FrameAddr(..))
        | (ValBinding::FrameAddr(..), ValBinding::GlobalAddr(..)) => true,
        _ => false,
    }
}

fn pool_bm_off(elem_size: u16, capacity: u16) -> Option<u16> {
    (1..=255).contains(&capacity).then_some(())?;
    elem_size.checked_mul(capacity)
}

impl<'a> IselCtx<'a> {
    pub(super) fn sp_mov16(&mut self, cls: RegClass, src: VReg, insts: &mut Vec<VmirInst>) -> VReg {
        let dst = self.vmir.new_vreg(cls);
        insts.push(VmirInst::Mov16 { dst, src });
        dst
    }

    pub(super) fn sp_const8(&mut self, cls: RegClass, val: u8, insts: &mut Vec<VmirInst>) -> VReg {
        let dst = self.vmir.new_vreg(cls);
        insts.push(VmirInst::Const8 { dst, val });
        dst
    }

    pub(super) fn sp_const16(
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

    fn sp_load_ind8(&mut self, cls: RegClass, base: VReg, insts: &mut Vec<VmirInst>) -> VReg {
        let dst = self.vmir.new_vreg(cls);
        insts.push(VmirInst::LoadInd8 { dst, base, disp: 0 });
        dst
    }

    fn sp_inc16(&mut self, cls: RegClass, src: VReg, insts: &mut Vec<VmirInst>) -> VReg {
        let dst = self.vmir.new_vreg(cls);
        insts.push(VmirInst::Inc16 { dst, src });
        dst
    }

    pub(super) fn sp_add16(
        &mut self,
        cls: RegClass,
        lhs: VReg,
        rhs: VReg,
        insts: &mut Vec<VmirInst>,
    ) -> VReg {
        let dst = self.vmir.new_vreg(cls);
        insts.push(VmirInst::Add16 { dst, lhs, rhs });
        dst
    }

    pub(super) fn sp_pair_join(&mut self, hi: VReg, lo: VReg, insts: &mut Vec<VmirInst>) -> VReg {
        let dst = self.vmir.new_vreg(RegClass::Gpr16);
        insts.push(VmirInst::PairJoin { dst, hi, lo });
        dst
    }

    fn sp_vreg_for_width(&mut self, w: VRegWidth) -> VReg {
        self.vmir.new_vreg(match w {
            VRegWidth::W8 => RegClass::Any8,
            VRegWidth::W16 => RegClass::Any16,
        })
    }

    fn sp_bind(&mut self, dst: ValueId, w: VRegWidth, v: VReg) {
        self.val_width.insert(dst, w);
        self.vals.insert(dst, ValBinding::VReg(v));
    }

    fn sp_asm_def(
        &mut self,
        dst: ValueId,
        loc: PhysLoc,
        tpl: impl Into<String>,
        uses: &[(VReg, PhysLoc)],
        clobbers: RegMask,
        insts: &mut Vec<VmirInst>,
    ) -> Option<()> {
        let w = loc.width()?;
        let res = self.sp_vreg_for_width(w);
        push_asm(insts, tpl, uses, &[(res, loc)], clobbers);
        self.sp_bind(dst, w, res);
        Some(())
    }

    fn parse_asm_phys_loc(&self, reg: &str, ty: &IrType) -> Option<(VRegWidth, PhysLoc)> {
        let w = is_scalar_1_or_2(self.program, ty)?;
        let loc = inst::parse_z80_phys_loc(reg, w)?;
        if matches!(loc, PhysLoc::Reg16(PhysReg16::IX | PhysReg16::IY)) && !self.can_use_index {
            return None;
        }
        Some((w, loc))
    }

    fn sp_branch(
        &mut self,
        insts: &mut Vec<VmirInst>,
        cond: Cond,
        then_bb: VBlockId,
        else_bb: VBlockId,
        next_bb: VBlockId,
    ) {
        let term = VmirTerm::CondJump {
            cond,
            then_bb,
            else_bb,
        };
        self.split_cur_block(insts, term, next_bb);
    }

    fn emit_panic_call_vreg(&mut self, code: u8, site_v: VReg, insts: &mut Vec<VmirInst>) {
        let code_v = self.sp_const8(RegClass::Any8, code, insts);
        insts.push(VmirInst::Call {
            target: "__aun_panic".to_string(),
            args: vec![(code_v, R_A), (site_v, R_HL)],
            rets: Vec::new(),
            clobbers: RegMask::MAIN_CALLER_SAVED,
            caller_save: RegMask::NONE,
        });
    }

    /// Splits right after a flag-setting op: jumps to `ok_bb` if `ok_cond` holds, else traps.
    fn sp_panic_unless(
        &mut self,
        ok_cond: Cond,
        code: u8,
        site_id: u16,
        insts: &mut Vec<VmirInst>,
    ) {
        let (ok_bb, fail_bb) = (self.alloc_vbid(), self.alloc_vbid());
        self.sp_branch(insts, ok_cond, ok_bb, fail_bb, fail_bb);
        self.emit_panic_call(code, site_id, insts);
        self.split_cur_block(insts, VmirTerm::Unreachable, ok_bb);
    }

    pub(super) fn binding_plus_const(&self, addr: ValueId, off: u16) -> Option<ValBinding> {
        let binding = self.vals.get(&addr)?.clone();
        if off == 0 {
            return Some(binding);
        }
        let delta = i16::try_from(off).ok();
        match binding {
            ValBinding::GlobalAddr(g, c) => Some(ValBinding::GlobalAddr(g, c.checked_add(delta?)?)),
            ValBinding::FrameAddr(s, c) => Some(ValBinding::FrameAddr(s, c.checked_add(delta?)?)),
            ValBinding::Const16(a) => Some(ValBinding::Const16(a.wrapping_add(off))),
            ValBinding::IndexedPtr(ib, cur) => {
                let sum = cur.checked_add(i8::try_from(off).ok()?)?;
                (sum >= 0).then_some(ValBinding::IndexedPtr(ib, sum))
            }
            _ => None,
        }
    }

    fn materialize_addr_plus_const(
        &mut self,
        addr: ValueId,
        off: u16,
        insts: &mut Vec<VmirInst>,
    ) -> Option<VReg> {
        if off == 0 {
            return self.materialize_vreg(addr, insts);
        }
        if let Some(folded) = self.binding_plus_const(addr, off) {
            return match folded {
                ValBinding::Const16(w) => Some(self.sp_const16(RegClass::Any16, w, insts)),
                ValBinding::GlobalAddr(gid, o) => {
                    let dst = self.vmir.new_vreg(RegClass::Any16);
                    let val = self.global_sym(gid, o);
                    insts.push(VmirInst::Const16 { dst, val });
                    Some(dst)
                }
                ValBinding::FrameAddr(slot, offset) => {
                    let dst = self.vmir.new_vreg(RegClass::Any16);
                    insts.push(VmirInst::FrameAddr { dst, slot, offset });
                    Some(dst)
                }
                ValBinding::IndexedPtr(ib, d) => {
                    Some(self.emit_ptr_add_const(ib, u16::try_from(d).ok()?, insts))
                }
                _ => None,
            };
        }
        let base = self.materialize_vreg(addr, insts)?;
        Some(self.emit_ptr_add_const(base, off, insts))
    }

    pub(super) fn emit_store_vreg_to_binding(
        &mut self,
        binding: ValBinding,
        val: VReg,
        w: VRegWidth,
        insts: &mut Vec<VmirInst>,
    ) -> Option<()> {
        match binding {
            ValBinding::GlobalAddr(_, _) | ValBinding::Const16(_) => {
                let addr = match binding {
                    ValBinding::GlobalAddr(gid, off) => self.global_sym(gid, off),
                    ValBinding::Const16(abs) => SymExpr::Addr(abs),
                    _ => unreachable!(),
                };
                match w {
                    VRegWidth::W8 => {
                        let src = self.emit_mov8_to(val, RegClass::Acc8, insts);
                        insts.push(VmirInst::StoreMem8 { addr, src });
                    }
                    VRegWidth::W16 => insts.push(VmirInst::StoreMem16 { addr, src: val }),
                }
            }
            ValBinding::FrameAddr(slot, offset) => match w {
                VRegWidth::W8 => {
                    let src = self.emit_mov8_to(val, RegClass::Acc8, insts);
                    insts.push(VmirInst::StoreFrame8 { slot, offset, src });
                }
                VRegWidth::W16 => insts.push(VmirInst::StoreFrame16 {
                    slot,
                    offset,
                    src: val,
                }),
            },
            ValBinding::IndexedPtr(base, disp) => match w {
                VRegWidth::W8 => insts.push(VmirInst::StoreInd8 {
                    base,
                    disp,
                    src: VOp8::VReg(val),
                }),
                VRegWidth::W16 if disp <= 126 => insts.push(VmirInst::StoreInd16 {
                    base,
                    disp,
                    src: val,
                }),
                VRegWidth::W16 => {
                    let ptr = self.emit_ptr_add_const(base, u16::try_from(disp).ok()?, insts);
                    self.emit_store_vreg_ind(ptr, val, VRegWidth::W16, insts);
                }
            },
            ValBinding::VReg(base) => self.emit_store_vreg_ind(base, val, w, insts),
            _ => return None,
        }
        Some(())
    }

    fn emit_store_vreg_ind(
        &mut self,
        base: VReg,
        val: VReg,
        w: VRegWidth,
        insts: &mut Vec<VmirInst>,
    ) {
        match w {
            VRegWidth::W8 => {
                let src = if inst::is_ptr_reg_class(self.vmir.vregs[base.0 as usize].class) {
                    VOp8::VReg(val)
                } else {
                    VOp8::VReg(self.emit_mov8_to(val, RegClass::Acc8, insts))
                };
                push_store_ind8(insts, base, src);
            }
            VRegWidth::W16 => {
                insts.push(VmirInst::StoreInd16 {
                    base,
                    disp: 0,
                    src: val,
                });
            }
        }
    }

    pub(super) fn emit_copy_bytes(
        &mut self,
        src: VReg,
        dst: VReg,
        size: u16,
        insts: &mut Vec<VmirInst>,
    ) {
        if size == 0 {
            return;
        }
        if size == 1 {
            let tmp = self.sp_load_ind8(RegClass::Acc8, src, insts);
            push_store_ind8(insts, dst, VOp8::VReg(tmp));
            return;
        }
        let fn_hot = self.func.is_hot || self.func.unroll_hints.values().any(|&p| p > 0);
        // `ldi; ldi` (4B, 32T) beats `ld bc, 2; ldir` (5B, 47T) in both size and speed;
        // 3..=6B unrolls in speed mode (up to 16B in `#[hot]` functions), staying compact in `-Os`.
        let unroll_limit = if fn_hot {
            16
        } else if self.is_size_mode() {
            2
        } else {
            6
        };
        if size <= unroll_limit {
            let template = std::iter::repeat_n("ldi", size as usize)
                .collect::<Vec<_>>()
                .join("\n");
            push_asm(
                insts,
                template,
                &[(src, R_HL), (dst, R_DE)],
                &[],
                RegMask::BC.union(RegMask::DE).union(RegMask::HL),
            );
        } else {
            self.emit_ldir(src, dst, size, insts);
        }
    }

    pub(super) fn lower_mem_copy(
        &mut self,
        dst_addr: ValueId,
        src_addr: ValueId,
        len: u16,
        insts: &mut Vec<VmirInst>,
    ) -> Option<()> {
        if len == 0 || self.same_val_addr(src_addr, dst_addr) {
            return Some(());
        }
        if len == 1 {
            let src_b = self.vals.get(&src_addr)?.clone();
            let dst_b = self.vals.get(&dst_addr)?.clone();
            let byte = self.emit_load_from_binding(src_b, VRegWidth::W8, false, insts)?;
            return self.emit_store_vreg_to_binding(dst_b, byte, VRegWidth::W8, insts);
        }
        let allow_direct_static = len == 2 || ((3..=6).contains(&len) && !self.is_size_mode());
        if allow_direct_static
            && let (Some(sb), Some(db)) = (self.vals.get(&src_addr), self.vals.get(&dst_addr))
            && direct_bindings_non_overlapping(sb, db, len)
            && self.binding_plus_const(src_addr, len - 1).is_some()
            && self.binding_plus_const(dst_addr, len - 1).is_some()
        {
            let mut off = 0u16;
            while off + 2 <= len {
                let s_off = self.binding_plus_const(src_addr, off)?;
                let d_off = self.binding_plus_const(dst_addr, off)?;
                let w16 = self.emit_load_from_binding(s_off, VRegWidth::W16, false, insts)?;
                self.emit_store_vreg_to_binding(d_off, w16, VRegWidth::W16, insts)?;
                off += 2;
            }
            if off < len {
                let s_off = self.binding_plus_const(src_addr, off)?;
                let d_off = self.binding_plus_const(dst_addr, off)?;
                let b8 = self.emit_load_from_binding(s_off, VRegWidth::W8, false, insts)?;
                self.emit_store_vreg_to_binding(d_off, b8, VRegWidth::W8, insts)?;
            }
            return Some(());
        }
        let src = self.materialize_vreg(src_addr, insts)?;
        let dst = self.materialize_vreg(dst_addr, insts)?;
        self.emit_copy_bytes(src, dst, len, insts);
        Some(())
    }

    // -------------------------------------------------------------------------
    // 1. Panic / Assert / Check & IndexAddr Bounds + Non-Pow2 Scaling
    // -------------------------------------------------------------------------

    pub(super) fn emit_panic_call(&mut self, code: u8, site_id: u16, insts: &mut Vec<VmirInst>) {
        let site_v = self.sp_const16(RegClass::Any16, site_id, insts);
        self.emit_panic_call_vreg(code, site_v, insts);
    }

    pub(super) fn lower_panic(
        &mut self,
        code: PanicCode,
        site_id: u16,
        insts: &mut Vec<VmirInst>,
    ) -> Option<()> {
        self.emit_panic_call(code as u8, site_id, insts);
        Some(())
    }

    pub(super) fn lower_assert(
        &mut self,
        cond: ValueId,
        site_id: u16,
        insts: &mut Vec<VmirInst>,
    ) -> Option<()> {
        if let Some(&ValBinding::Const8(b)) = self.vals.get(&cond) {
            if b == 0 {
                self.emit_panic_call(PanicCode::AssertionFailed as u8, site_id, insts);
            }
            return Some(());
        }
        let a = self.materialize_acc8(cond, insts)?;
        push_alu_flags(insts, AluOp8::Or, a, VOp8::VReg(a));
        self.sp_panic_unless(Cond::NZ, PanicCode::AssertionFailed as u8, site_id, insts);
        Some(())
    }

    pub(super) fn lower_check(
        &mut self,
        cond: ValueId,
        site: ValueId,
        code: PanicCode,
        kind: Option<CheckKind>,
        insts: &mut Vec<VmirInst>,
    ) -> Option<()> {
        let enabled = match kind {
            None => true,
            Some(CheckKind::Overflow) => self.check_overflow,
            Some(CheckKind::Bounds) => self.check_bounds,
            Some(CheckKind::Bank) => self.check_bank,
            Some(CheckKind::Transition) => self.check_transitions,
        };
        if !enabled {
            return Some(());
        }
        if self.val_width.get(&site) != Some(&VRegWidth::W16) {
            return None;
        }
        if let Some(&ValBinding::Const8(b)) = self.vals.get(&cond) {
            if b == 0 {
                let site_v = self.materialize_vreg(site, insts)?;
                self.emit_panic_call_vreg(code as u8, site_v, insts);
            }
            return Some(());
        }
        let a = self.materialize_acc8(cond, insts)?;
        push_alu_flags(insts, AluOp8::Or, a, VOp8::VReg(a));
        let (ok_bb, fail_bb) = (self.alloc_vbid(), self.alloc_vbid());
        self.sp_branch(insts, Cond::NZ, ok_bb, fail_bb, fail_bb);
        let site_v = self.materialize_vreg(site, insts)?;
        self.emit_panic_call_vreg(code as u8, site_v, insts);
        self.split_cur_block(insts, VmirTerm::Unreachable, ok_bb);
        Some(())
    }

    pub(super) fn emit_index_bounds_check(
        &mut self,
        index: ValueId,
        len: u32,
        site_id: u16,
        insts: &mut Vec<VmirInst>,
    ) -> Option<()> {
        if len == 0 {
            return Some(());
        }
        if self.is_bound_32(index) {
            if let Some(ValBinding::Const32(k)) = self.vals.get(&index).cloned() {
                if k >= len {
                    self.emit_panic_call(PanicCode::Bounds as u8, site_id, insts);
                }
                return Some(());
            }
            let (lo, hi) = self.materialize_pair32(index, insts)?;
            let hl_lo = self.sp_mov16(RegClass::Hl16, lo, insts);
            let len_lo = self.sp_const16(RegClass::BcDe16, len as u16, insts);
            let len_hi = self.sp_const16(RegClass::BcDe16, (len >> 16) as u16, insts);
            let diff_lo = self.vmir.new_vreg(RegClass::Hl16);
            insts.push(VmirInst::ClearCarry);
            insts.push(VmirInst::SbcHl {
                dst: diff_lo,
                lhs: hl_lo,
                rhs: len_lo,
            });
            let hl_hi = self.sp_mov16(RegClass::Hl16, hi, insts);
            let diff_hi = self.vmir.new_vreg(RegClass::Hl16);
            insts.push(VmirInst::SbcHl {
                dst: diff_hi,
                lhs: hl_hi,
                rhs: len_hi,
            });
            self.sp_panic_unless(Cond::C, PanicCode::Bounds as u8, site_id, insts);
            return Some(());
        }
        let w = *self.val_width.get(&index)?;
        let const_val = match (w, self.vals.get(&index)) {
            (VRegWidth::W8, Some(&ValBinding::Const8(b))) => Some(u32::from(b)),
            (VRegWidth::W16, Some(&ValBinding::Const16(v))) => Some(u32::from(v)),
            _ => None,
        };
        if let Some(k) = const_val {
            if k >= len {
                self.emit_panic_call(PanicCode::Bounds as u8, site_id, insts);
            }
            return Some(());
        }
        match w {
            VRegWidth::W8 if len < 256 => {
                let a = self.materialize_acc8(index, insts)?;
                push_alu_flags(insts, AluOp8::Cp, a, VOp8::Imm(len as u8));
                self.sp_panic_unless(Cond::C, PanicCode::Bounds as u8, site_id, insts);
            }
            VRegWidth::W16 if len < 65536 => {
                let idx_v = self.materialize_vreg(index, insts)?;
                let hl = self.sp_mov16(RegClass::Hl16, idx_v, insts);
                let len_v = self.sp_const16(RegClass::BcDe16, len as u16, insts);
                let diff = self.vmir.new_vreg(RegClass::Hl16);
                insts.push(VmirInst::ClearCarry);
                insts.push(VmirInst::SbcHl {
                    dst: diff,
                    lhs: hl,
                    rhs: len_v,
                });
                self.sp_panic_unless(Cond::C, PanicCode::Bounds as u8, site_id, insts);
            }
            _ => {}
        }
        Some(())
    }

    fn materialize_index_lo8(
        &mut self,
        index: ValueId,
        is_u8_idx: bool,
        insts: &mut Vec<VmirInst>,
    ) -> Option<VReg> {
        if is_u8_idx {
            self.materialize_vreg(index, insts)
        } else if self.is_bound_32(index) {
            let lo16 = self.materialize_pair32(index, insts)?.0;
            Some(self.emit_pair_split(lo16, insts).1)
        } else {
            let v16 = self.materialize_vreg(index, insts)?;
            Some(self.emit_pair_split(v16, insts).1)
        }
    }

    fn emit_mul_u8_const(&mut self, val: VReg, k: u8, insts: &mut Vec<VmirInst>) -> VReg {
        match k {
            0 => self.sp_const8(RegClass::Any8, 0, insts),
            1 => val,
            _ if k.is_power_of_two() => {
                self.emit_const_shl8_pub(val, k.trailing_zeros() as u8, insts)
            }
            _ => {
                let d = self.emit_mov8_to(val, RegClass::Gpr8, insts);
                let mut a = self.emit_mov8_to(d, RegClass::Acc8, insts);
                let msb = 7 - k.leading_zeros() as usize;
                for bit in (0..msb).rev() {
                    a = self.emit_alu8_acc(AluOp8::Add, a, VOp8::VReg(a), insts);
                    if (k & (1u8 << bit)) != 0 {
                        a = self.emit_alu8_acc(AluOp8::Add, a, VOp8::VReg(d), insts);
                    }
                }
                a
            }
        }
    }

    /// Tight $O(1)$-bounded upper bound on a non-negative index value (from fixed array `len`,
    /// local ranged-type `local_range`, or masking/unsigned-shift in the current MIR block).
    fn index_max_bound(&self, index: ValueId, len: u32) -> Option<u32> {
        let mut bound = len.checked_sub(1);
        let cur_bi = self.cur_mir_bb_idx;
        if let Some(bb) = self.func.blocks.get(cur_bi) {
            let find_def = |vid: ValueId| {
                bb.insts
                    .iter()
                    .rev()
                    .take(32)
                    .find(|i| i.dst() == Some(vid))
            };
            let mut cur = index;
            for _ in 0..2 {
                let Some(inst) = find_def(cur) else { break };
                match inst {
                    IrInst::LoadLocal { slot, .. } => {
                        if let Some((lo, hi)) = self.func.local_range(*slot)
                            && lo >= 0
                            && let Ok(h) = u32::try_from(hi)
                        {
                            bound = Some(bound.map_or(h, |b| b.min(h)));
                        }
                        break;
                    }
                    IrInst::Cast {
                        val,
                        from_ty,
                        to_ty,
                        ..
                    } if !is_signed_int(from_ty)
                        && !matches!(from_ty, IrType::Fixed { .. })
                        && !matches!(to_ty, IrType::Fixed { .. }) =>
                    {
                        if is_scalar_1_or_2(self.program, from_ty) == Some(VRegWidth::W8) {
                            bound = Some(bound.map_or(255, |b| b.min(255)));
                        }
                        cur = *val;
                    }
                    IrInst::BinOp {
                        op: IrBinOp::BitAnd,
                        lhs,
                        rhs,
                        ..
                    } => {
                        for &opv in &[lhs, rhs] {
                            let c = match self.vals.get(opv) {
                                Some(ValBinding::Const8(m)) => Some(u32::from(*m)),
                                Some(ValBinding::Const16(m)) => Some(u32::from(*m)),
                                _ => None,
                            };
                            if let Some(m) = c {
                                bound = Some(bound.map_or(m, |b| b.min(m)));
                            }
                        }
                        break;
                    }
                    _ => break,
                }
            }
        }
        bound
    }

    fn use_small_u8_scale(&self, elem_size: u16, max_idx: Option<u32>) -> bool {
        elem_size > 1
            && max_idx
                .and_then(|m| m.checked_mul(u32::from(elem_size)))
                .is_some_and(|off| off <= 255)
            && (!elem_size.is_power_of_two()
                || elem_size >= 32
                || (!self.is_size_mode() && elem_size >= 4))
    }

    pub(super) fn materialize_port_c(
        &mut self,
        port: ValueId,
        insts: &mut Vec<VmirInst>,
    ) -> Option<VReg> {
        if let Some((prev_vbid, prev_len, prev_port, prev_c)) = self.last_port_c
            && prev_vbid == self.cur_vbid
            && prev_len <= insts.len()
            && !insts[prev_len..].iter().any(|i| {
                matches!(
                    i,
                    VmirInst::Call { .. }
                        | VmirInst::CallInd { .. }
                        | VmirInst::InlineAsm { .. }
                        | VmirInst::Ldir
                )
            })
            && let Some(delta) = self.port_val_delta(port, prev_port)
        {
            return match delta {
                0 => Some(prev_c),
                1 => {
                    let c = self.vmir.new_vreg(RegClass::Fixed8(PhysReg8::C));
                    insts.push(VmirInst::Inc8 {
                        dst: c,
                        src: prev_c,
                    });
                    Some(c)
                }
                -1 => {
                    let c = self.vmir.new_vreg(RegClass::Fixed8(PhysReg8::C));
                    insts.push(VmirInst::Dec8 {
                        dst: c,
                        src: prev_c,
                    });
                    Some(c)
                }
                _ => None,
            };
        }
        let lo = match *self.val_width.get(&port)? {
            VRegWidth::W8 => self.materialize_vreg(port, insts)?,
            VRegWidth::W16 => {
                let p16 = self.materialize_vreg(port, insts)?;
                self.emit_pair_split(p16, insts).1
            }
        };
        Some(self.emit_mov8_to(lo, RegClass::Fixed8(PhysReg8::C), insts))
    }

    fn find_mir_val_def(&self, v: ValueId) -> Option<(usize, usize, &IrInst)> {
        for (bi, b) in self.func.blocks.iter().enumerate() {
            for (ii, inst) in b.insts.iter().enumerate() {
                if inst.dst() == Some(v) {
                    return Some((bi, ii, inst));
                }
            }
        }
        None
    }

    fn peel_port_val(&self, mut v: ValueId) -> ValueId {
        for _ in 0..8 {
            match self.find_mir_val_def(v) {
                Some((_, _, IrInst::LoadLocal { slot, .. })) => {
                    let mut stores = self
                        .func
                        .blocks
                        .iter()
                        .flat_map(|b| b.insts.iter())
                        .filter_map(|i| match *i {
                            IrInst::StoreLocal { slot: s, val, .. } if s == *slot => Some(val),
                            _ => None,
                        });
                    if let (Some(sole), None) = (stores.next(), stores.next()) {
                        v = sole;
                    } else {
                        break;
                    }
                }
                _ => break,
            }
        }
        v
    }

    fn port_local_unmodified_between(
        &self,
        slot: u32,
        start_bb: usize,
        start_idx: usize,
        end_bb: usize,
        end_idx: usize,
    ) -> bool {
        if start_bb == end_bb {
            return start_idx < end_idx
                && !self.func.blocks[start_bb].insts[start_idx + 1..end_idx]
                    .iter()
                    .any(|i| matches!(i, IrInst::StoreLocal { slot: s, .. } if *s == slot));
        }
        if self.func.blocks[start_bb].insts[start_idx + 1..]
            .iter()
            .any(|i| matches!(i, IrInst::StoreLocal { slot: s, .. } if *s == slot))
            || self.func.blocks[end_bb].insts[..end_idx]
                .iter()
                .any(|i| matches!(i, IrInst::StoreLocal { slot: s, .. } if *s == slot))
        {
            return false;
        }
        let n = self.func.blocks.len();
        let mir_bb_idx: HashMap<BlockId, usize> = self
            .func
            .blocks
            .iter()
            .enumerate()
            .map(|(bi, blk)| (blk.id, bi))
            .collect();
        let mut preds: Vec<Vec<usize>> = vec![Vec::new(); n];
        for (bi, blk) in self.func.blocks.iter().enumerate() {
            blk.term.for_each_succ(|bid| {
                if let Some(&pos) = mir_bb_idx.get(&bid) {
                    preds[pos].push(bi);
                }
            });
        }
        let mut can_reach_end = vec![false; n];
        let mut bstack = vec![end_bb];
        can_reach_end[end_bb] = true;
        while let Some(b) = bstack.pop() {
            for &p in &preds[b] {
                if p != start_bb && !can_reach_end[p] {
                    can_reach_end[p] = true;
                    bstack.push(p);
                }
            }
        }
        let mut visited = vec![false; n];
        let mut fstack: Vec<usize> = Vec::new();
        let push_succs = |bb_i: usize, stack: &mut Vec<usize>, visited: &mut [bool]| {
            self.func.blocks[bb_i].term.for_each_succ(|bid| {
                if let Some(&pos) = mir_bb_idx.get(&bid)
                    && pos != start_bb
                    && can_reach_end[pos]
                    && !visited[pos]
                {
                    visited[pos] = true;
                    stack.push(pos);
                }
            });
        };
        push_succs(start_bb, &mut fstack, &mut visited);
        while let Some(b) = fstack.pop() {
            if b == end_bb {
                continue;
            }
            if self.func.blocks[b]
                .insts
                .iter()
                .any(|i| matches!(i, IrInst::StoreLocal { slot: s, .. } if *s == slot))
            {
                return false;
            }
            push_succs(b, &mut fstack, &mut visited);
        }
        true
    }

    fn same_port_base(&self, a: ValueId, b: ValueId) -> bool {
        if a == b {
            return true;
        }
        if let (
            Some((a_bb, a_idx, IrInst::LoadLocal { slot: sa, .. })),
            Some((b_bb, b_idx, IrInst::LoadLocal { slot: sb, .. })),
        ) = (self.find_mir_val_def(a), self.find_mir_val_def(b))
            && sa == sb
            && self.port_local_unmodified_between(*sa, a_bb, a_idx, b_bb, b_idx)
        {
            return true;
        }
        false
    }

    /// Returns `Some(delta)` in `{-1, 0, +1}` if `target == prev + delta (mod 256)` (#936).
    fn port_val_delta(&self, target: ValueId, prev: ValueId) -> Option<i8> {
        let t = self.peel_port_val(target);
        let p = self.peel_port_val(prev);
        if self.same_port_base(t, p) {
            return Some(0);
        }
        let check_add_const = |v: ValueId, base: ValueId| -> Option<i8> {
            let (_, _, def) = self.find_mir_val_def(v)?;
            let IrInst::BinOp { op, lhs, rhs, .. } = *def else {
                return None;
            };
            let lhs_p = self.peel_port_val(lhs);
            let rhs_p = self.peel_port_val(rhs);
            let const_of = |cid: ValueId| -> Option<i64> {
                match self.vals.get(&cid) {
                    Some(ValBinding::Const8(b)) => Some(i64::from(*b)),
                    Some(ValBinding::Const16(w)) => Some(i64::from(*w)),
                    _ => self.find_mir_val_def(cid).and_then(|(_, _, i)| match *i {
                        IrInst::ConstInt { val, .. } => Some(val),
                        _ => None,
                    }),
                }
            };
            match op {
                IrBinOp::Add => {
                    let c = if self.same_port_base(lhs_p, base) {
                        const_of(rhs)?
                    } else if self.same_port_base(rhs_p, base) {
                        const_of(lhs)?
                    } else {
                        return None;
                    };
                    match (c & 0xFF) as u8 {
                        1 => Some(1),
                        0xFF => Some(-1),
                        _ => None,
                    }
                }
                IrBinOp::Sub if self.same_port_base(lhs_p, base) => {
                    let c = const_of(rhs)?;
                    match (c & 0xFF) as u8 {
                        1 => Some(-1),
                        0xFF => Some(1),
                        _ => None,
                    }
                }
                _ => None,
            }
        };
        if let Some(d) = check_add_const(t, p) {
            return Some(d);
        }
        check_add_const(p, t).map(|d| -d)
    }

    pub(super) fn emit_scale_index_val(
        &mut self,
        index: ValueId,
        elem_size: u16,
        len: u32,
        insts: &mut Vec<VmirInst>,
    ) -> Option<VReg> {
        let is_u8_idx =
            !self.is_bound_32(index) && self.val_width.get(&index) == Some(&VRegWidth::W8);
        let max_idx = self.index_max_bound(index, len);
        if self.use_small_u8_scale(elem_size, max_idx) {
            let idx8 = self.materialize_index_lo8(index, is_u8_idx, insts)?;
            let off8 = self.emit_mul_u8_const(idx8, elem_size as u8, insts);
            let hi = self.sp_const8(RegClass::Gpr8, 0, insts);
            return Some(self.sp_pair_join(hi, off8, insts));
        }
        let idx16 = if self.is_bound_32(index) {
            self.materialize_pair32(index, insts)?.0
        } else {
            match *self.val_width.get(&index)? {
                VRegWidth::W8 => {
                    let lo = self.materialize_vreg(index, insts)?;
                    let hi = self.sp_const8(RegClass::Gpr8, 0, insts);
                    self.sp_pair_join(hi, lo, insts)
                }
                VRegWidth::W16 => self.materialize_vreg(index, insts)?,
            }
        };
        if elem_size == 1 {
            Some(idx16)
        } else {
            self.emit_scale_index_non_pow2(idx16, elem_size, insts)
        }
    }

    pub(super) fn emit_ix_static_elem_addr_from_vreg(
        &mut self,
        ise: &crate::analysis::IxStaticElem,
        idx_v: VReg,
        insts: &mut Vec<VmirInst>,
    ) -> Option<VReg> {
        if ise.elem_size == 0 {
            let dst = self.vmir.new_vreg(RegClass::Ptr16);
            insts.push(VmirInst::Const16 {
                dst,
                val: self.global_sym(ise.global, ise.base_offset as i16),
            });
            return Some(dst);
        }
        let max_idx = u32::from(ise.len).checked_sub(1);
        let scaled = if self.use_small_u8_scale(ise.elem_size, max_idx) {
            let idx8 = match self.vmir.vregs[idx_v.0 as usize].width {
                VRegWidth::W8 => idx_v,
                VRegWidth::W16 => self.emit_pair_split(idx_v, insts).1,
            };
            let off8 = self.emit_mul_u8_const(idx8, ise.elem_size as u8, insts);
            let hi = self.sp_const8(RegClass::Gpr8, 0, insts);
            self.sp_pair_join(hi, off8, insts)
        } else {
            let idx16 = match self.vmir.vregs[idx_v.0 as usize].width {
                VRegWidth::W8 => {
                    let hi = self.sp_const8(RegClass::Gpr8, 0, insts);
                    self.sp_pair_join(hi, idx_v, insts)
                }
                VRegWidth::W16 => idx_v,
            };
            if ise.elem_size == 1 {
                idx16
            } else {
                self.emit_scale_index_non_pow2(idx16, ise.elem_size, insts)?
            }
        };
        let out = self.sp_mov16(RegClass::Ptr16, scaled, insts);
        let rhs = self.vmir.new_vreg(RegClass::BcDe16);
        insts.push(VmirInst::Const16 {
            dst: rhs,
            val: self.global_sym(ise.global, ise.base_offset as i16),
        });
        insts.push(VmirInst::Add16 {
            dst: out,
            lhs: out,
            rhs,
        });
        Some(out)
    }

    fn try_emit_page_aligned_index(
        &mut self,
        base: ValueId,
        index: ValueId,
        is_u8_idx: bool,
        elem_size: u16,
        max_off: u8,
        insts: &mut Vec<VmirInst>,
    ) -> Option<Option<VReg>> {
        let fixed_addr = match self.vals.get(&base)? {
            ValBinding::Const16(abs) => Some(*abs),
            ValBinding::GlobalAddr(gid, off) => {
                let g = self.program.globals.get(*gid as usize)?;
                if !g.in_rom && !g.is_extern && *off >= 0 {
                    g.fixed_addr
                        .or_else(|| {
                            g.owner_state
                                .is_none()
                                .then(|| self.static_global_addrs?.get(gid).map(|&a| u32::from(a)))
                                .flatten()
                        })
                        .and_then(|fa| fa.checked_add(*off as u32))
                        .and_then(|a| u16::try_from(a).ok())
                } else {
                    None
                }
            }
            _ => None,
        };
        if let Some(abs) = fixed_addr {
            let hi_byte = (abs >> 8) as u8;
            let lo_base = (abs & 0xFF) as u8;
            if u16::from(lo_base) + u16::from(max_off) <= 255 {
                let idx8 = self.materialize_index_lo8(index, is_u8_idx, insts)?;
                let mut off8 = if elem_size > 1 {
                    self.emit_mul_u8_const(idx8, elem_size as u8, insts)
                } else {
                    idx8
                };
                if lo_base != 0 {
                    let a0 = self.emit_mov8_to(off8, RegClass::Acc8, insts);
                    off8 = self.emit_alu8_acc(AluOp8::Add, a0, VOp8::Imm(lo_base), insts);
                }
                let hi = self.sp_const8(RegClass::Gpr8, hi_byte, insts);
                return Some(Some(self.sp_pair_join(hi, off8, insts)));
            }
            // Cross-page 1-byte static global indexing: `add a, lo; ld l, a; adc a, hi; sub l;
            // ld h, a` is 5T faster than `ld h,0; ld l,idx; ld de,addr; add hl,de` and avoids
            // consuming `BC`/`DE` inside tight loops (#951).
            if elem_size == 1 && is_u8_idx && lo_base != 0 {
                let idx8 = self.materialize_index_lo8(index, true, insts)?;
                let a0 = self.emit_mov8_to(idx8, RegClass::Acc8, insts);
                let lo_a = self.emit_alu8_acc(AluOp8::Add, a0, VOp8::Imm(lo_base), insts);
                let lo_r = self.emit_mov8_to(lo_a, RegClass::Gpr8, insts);
                let sum_a = self.emit_alu8_acc(AluOp8::Adc, lo_a, VOp8::Imm(hi_byte), insts);
                let hi_a = self.emit_alu8_acc(AluOp8::Sub, sum_a, VOp8::VReg(lo_r), insts);
                let hi_r = self.emit_mov8_to(hi_a, RegClass::Gpr8, insts);
                let dst = self.vmir.new_vreg(RegClass::Hl16);
                insts.push(VmirInst::PairJoin {
                    dst,
                    hi: hi_r,
                    lo: lo_r,
                });
                return Some(Some(dst));
            }
            return Some(None);
        }
        if let ValBinding::GlobalAddr(gid, off) = *self.vals.get(&base)? {
            let g = self.program.globals.get(gid as usize)?;
            let guaranteed_aligned = !g.is_extern
                && (g.in_rom
                    || (g.fixed_addr.is_none() && g.space.is_some() && g.owner_state.is_none()))
                && g.align >= 256
                && g.align.is_multiple_of(256);
            if guaranteed_aligned && off >= 0 && (off & 0xFF) == 0 {
                let idx8 = self.materialize_index_lo8(index, is_u8_idx, insts)?;
                let off8 = if elem_size > 1 {
                    self.emit_mul_u8_const(idx8, elem_size as u8, insts)
                } else {
                    idx8
                };
                let base16 = self.vmir.new_vreg(RegClass::Gpr16);
                insts.push(VmirInst::Const16 {
                    dst: base16,
                    val: self.global_sym(gid, off),
                });
                let (hi, _) = self.emit_pair_split(base16, insts);
                return Some(Some(self.sp_pair_join(hi, off8, insts)));
            }
        }
        Some(None)
    }

    pub(super) fn emit_dynamic_index_addr(
        &mut self,
        base: ValueId,
        index: ValueId,
        elem_size: u16,
        len: u32,
        insts: &mut Vec<VmirInst>,
    ) -> Option<VReg> {
        let is_u8_idx =
            !self.is_bound_32(index) && self.val_width.get(&index) == Some(&VRegWidth::W8);
        let max_idx = self.index_max_bound(index, len);
        let max_off_u8: Option<u8> = if let Some(m) = max_idx {
            m.checked_mul(u32::from(elem_size))
                .and_then(|off| u8::try_from(off).ok())
        } else if is_u8_idx && elem_size == 1 {
            Some(255)
        } else {
            None
        };
        if let Some(max_off) = max_off_u8
            && let Some(out) =
                self.try_emit_page_aligned_index(base, index, is_u8_idx, elem_size, max_off, insts)?
        {
            return Some(out);
        }
        let idx16 = self.emit_scale_index_val(index, elem_size, len, insts)?;
        // Keep variable scaled index in `lhs` (`Ptr16`/`HL`) and base in `rhs` (`BcDe16`).
        let out = self.sp_mov16(RegClass::Ptr16, idx16, insts);
        let r_base = self.materialize_vreg_in_class(base, RegClass::BcDe16, insts)?;
        insts.push(VmirInst::Add16 {
            dst: out,
            lhs: out,
            rhs: r_base,
        });
        Some(out)
    }

    pub(super) fn emit_scale_index_non_pow2(
        &mut self,
        idx16: VReg,
        elem_size: u16,
        insts: &mut Vec<VmirInst>,
    ) -> Option<VReg> {
        if elem_size == 0 {
            return Some(self.sp_const16(RegClass::Any16, 0, insts));
        }
        if elem_size.is_power_of_two() {
            return Some(self.emit_const_shl16(idx16, elem_size.trailing_zeros() as u8, insts));
        }

        let msb = 15 - elem_size.leading_zeros() as usize;
        let ops_count = msb + (elem_size.count_ones() as usize).saturating_sub(1);
        let size_mode = self.program.fn_opt_goal(self.func.id) == OptGoal::Size
            && self.func.cycle_budget.is_none();
        if !size_mode || ops_count <= 7 {
            let de = self.sp_mov16(RegClass::BcDe16, idx16, insts);
            let mut hl = self.sp_mov16(RegClass::Hl16, de, insts);
            for bit in (0..msb).rev() {
                hl = self.sp_add16(RegClass::Hl16, hl, hl, insts);
                if (elem_size & (1u16 << bit)) != 0 {
                    hl = self.sp_add16(RegClass::Hl16, hl, de, insts);
                }
            }
            return Some(hl);
        }

        let k_v = self.sp_const16(RegClass::Any16, elem_size, insts);
        let out = self.vmir.new_vreg(RegClass::Any16);
        insts.push(VmirInst::Call {
            target: "__aun_mul16".to_string(),
            args: vec![(idx16, R_HL), (k_v, R_DE)],
            rets: vec![(out, R_HL)],
            clobbers: RegMask::A.union(RegMask::BC).union(RegMask::HL),
            caller_save: RegMask::NONE,
        });
        Some(out)
    }

    // -------------------------------------------------------------------------
    // 2. DelayCycles & Custom CriticalEnter / CriticalExit
    // -------------------------------------------------------------------------

    pub(super) fn lower_delay_cycles(
        &mut self,
        cycles: u32,
        insts: &mut Vec<VmirInst>,
    ) -> Option<()> {
        let mut rem = cycles;
        if rem == 0 {
            return Some(());
        }
        let mut lines = Vec::new();
        let mut lbl = 0u32;
        while rem >= 36 {
            let k = ((rem - 23).div_ceil(13)).min(255) as u8;
            lbl += 1;
            lines.push(format!("push bc\nld b, {k}\n{lbl}$:\ndjnz {lbl}$\npop bc"));
            rem = rem.saturating_sub(13u32 * u32::from(k) + 23);
        }
        lines.extend(std::iter::repeat_n("nop".into(), rem.div_ceil(4) as usize));
        push_asm(insts, lines.join("\n"), &[], &[], RegMask::NONE);
        Some(())
    }

    pub(super) fn lower_critical_enter_or_exit(
        &mut self,
        is_enter: bool,
        insts: &mut Vec<VmirInst>,
    ) -> Option<()> {
        let def = if is_enter { "di" } else { "ei" };
        let raw = self
            .program
            .target
            .as_ref()
            .and_then(|t| t.interrupt_controllers.first())
            .map_or(def, |c| {
                if is_enter {
                    &c.disable_asm
                } else {
                    &c.enable_asm
                }
            })
            .trim();
        if raw.eq_ignore_ascii_case("di") {
            insts.push(VmirInst::Di);
        } else if raw.eq_ignore_ascii_case("ei") {
            insts.push(VmirInst::Ei);
        } else if !raw.is_empty() {
            let sep = if raw.contains('\n') { '\n' } else { ';' };
            let tpl: Vec<_> = raw
                .split(sep)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .collect();
            if !tpl.is_empty() {
                push_asm(insts, tpl.join("\n"), &[], &[], RegMask::NONE);
            }
        }
        Some(())
    }

    // -------------------------------------------------------------------------
    // 3. AddrFn & CallIndirect
    // -------------------------------------------------------------------------

    pub(super) fn lower_addr_fn(
        &mut self,
        dst: ValueId,
        target: IrFnTarget,
        insts: &mut Vec<VmirInst>,
    ) -> Option<()> {
        self.val_width.insert(dst, VRegWidth::W16);
        match target {
            IrFnTarget::Fn(fid) => {
                self.program.functions.get(fid as usize)?;
                self.vals.insert(dst, ValBinding::FnAddr(fid));
            }
            IrFnTarget::Extern(eid) => {
                let ef = self.program.externs.get(eid as usize)?;
                if let Some(addr) = ef.fixed_addr {
                    self.vals.insert(dst, ValBinding::Const16(addr as u16));
                } else {
                    let v = self.vmir.new_vreg(RegClass::Any16);
                    insts.push(VmirInst::Const16 {
                        dst: v,
                        val: SymExpr::Sym(ef.name.clone()),
                    });
                    self.vals.insert(dst, ValBinding::VReg(v));
                }
            }
        }
        Some(())
    }

    pub(super) fn lower_call_indirect(
        &mut self,
        dst: Option<ValueId>,
        addr: ValueId,
        args: &[(ValueId, IrType)],
        sig: Option<u32>,
        insts: &mut Vec<VmirInst>,
    ) -> Option<()> {
        let direct_target = match self.vals.get(&addr) {
            Some(ValBinding::FnAddr(fid)) => {
                Some(z80_sym(&self.program.functions.get(*fid as usize)?.name))
            }
            Some(ValBinding::Const16(k)) => Some(format!("0x{k:04X}")),
            _ => None,
        };

        let mut v_args = Vec::with_capacity(args.len() + 1);
        let mut v_rets = Vec::new();
        let mut dst_bind: Option<(ValueId, VRegWidth, VReg)> = None;
        let mut dst_bind32: Option<(ValueId, VReg, VReg)> = None;
        let mut has_stack_args = false;
        let clobbers = if let Some(sig_id) = sig {
            let fsig = self.program.fn_ptr_sigs.get(sig_id as usize)?.clone();
            if args.len() != fsig.params.len() {
                return None;
            }
            let stack_args: Vec<(ValueId, &IrType)> = args
                .iter()
                .zip(&fsig.params)
                .filter_map(|((av, _), (pty, reg))| {
                    reg.eq_ignore_ascii_case("stack").then_some((*av, pty))
                })
                .collect();
            has_stack_args = !stack_args.is_empty();
            for (av, pty) in stack_args.into_iter().rev() {
                if is_scalar_32(self.program, pty) {
                    let (lo, hi) = self.materialize_pair32(av, insts)?;
                    insts.push(VmirInst::Push16(hi));
                    insts.push(VmirInst::Push16(lo));
                } else {
                    match is_scalar_1_or_2(self.program, pty)? {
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
            for ((av, _), (pty, reg)) in args.iter().zip(&fsig.params) {
                if reg.eq_ignore_ascii_case("stack") {
                    continue;
                }
                if is_scalar_32(self.program, pty) {
                    let (lo_loc, hi_loc) = parse_z80_pair32_locs(reg)?;
                    let (lo, hi) = self.materialize_pair32(*av, insts)?;
                    v_args.push((lo, lo_loc));
                    v_args.push((hi, hi_loc));
                } else {
                    let loc = self.parse_asm_phys_loc(reg, pty)?.1;
                    v_args.push((self.materialize_vreg(*av, insts)?, loc));
                }
            }
            match &fsig.ret {
                Some((rty, rreg)) if !matches!(rty, IrType::Unit | IrType::Never) => {
                    if is_scalar_32(self.program, rty) {
                        let (lo_loc, hi_loc) = parse_z80_pair32_locs(rreg)?;
                        if let Some(d) = dst {
                            let r_lo = self.vmir.new_vreg(RegClass::Any16);
                            let r_hi = self.vmir.new_vreg(RegClass::Any16);
                            v_rets.push((r_lo, lo_loc));
                            v_rets.push((r_hi, hi_loc));
                            dst_bind32 = Some((d, r_lo, r_hi));
                        }
                    } else {
                        let (rw, rloc) = self.parse_asm_phys_loc(rreg, rty)?;
                        if let Some(d) = dst {
                            let rv = self.sp_vreg_for_width(rw);
                            v_rets.push((rv, rloc));
                            dst_bind = Some((d, rw, rv));
                        }
                    }
                }
                _ if dst.is_some() => return None,
                _ => {}
            }
            crate::regalloc::fn_ptr_clobber_mask(&fsig)
        } else {
            if dst.is_some() || args.len() > 2 {
                return None;
            }
            for (i, (av, ty)) in args.iter().enumerate() {
                if i == 0 && is_scalar_32(self.program, ty) {
                    if args.len() > 1 {
                        return None;
                    }
                    let (lo, hi) = self.materialize_pair32(*av, insts)?;
                    v_args.push((lo, R_DE));
                    v_args.push((hi, R_HL));
                    continue;
                }
                let loc = match (i, is_scalar_1_or_2(self.program, ty)?) {
                    (0, VRegWidth::W8) => R_A,
                    (0, VRegWidth::W16) => R_HL,
                    (1, VRegWidth::W8) => R_E,
                    (1, VRegWidth::W16) => R_DE,
                    _ => return None,
                };
                v_args.push((self.materialize_vreg(*av, insts)?, loc));
            }
            RegMask::MAIN_CALLER_SAVED
        };

        if let Some(target) = direct_target {
            insts.push(VmirInst::Call {
                target,
                args: v_args,
                rets: v_rets,
                clobbers,
                caller_save: RegMask::NONE,
            });
        } else {
            let uses_mask = |m: RegMask| v_args.iter().any(|&(_, l)| l.mask().intersects(m));
            let (helper_base, tgt_cls, extra) = if !uses_mask(RegMask::HL) {
                (
                    "__aun_jp_hl",
                    RegClass::Fixed16(PhysReg16::HL),
                    RegMask::NONE,
                )
            } else {
                let iy_res =
                    self.program.target.as_ref().is_some_and(|t| {
                        t.reserved_regs.iter().any(|r| r.eq_ignore_ascii_case("iy"))
                    });
                if !self.can_use_index || iy_res || uses_mask(RegMask::IY) {
                    return None;
                }
                ("__aun_jp_iy", RegClass::Fixed16(PhysReg16::IY), RegMask::IY)
            };
            let helper = if has_stack_args && let Some(sig_id) = sig {
                format!("{helper_base}_sig{sig_id}")
            } else {
                helper_base.to_string()
            };
            let addr_v = self.materialize_vreg(addr, insts)?;
            let target = self.sp_mov16(tgt_cls, addr_v, insts);
            insts.push(VmirInst::CallInd {
                target,
                helper,
                args: v_args,
                rets: v_rets,
                clobbers: clobbers.union(extra),
            });
        }
        if let Some((d, rw, rv)) = dst_bind {
            self.sp_bind(d, rw, rv);
        }
        if let Some((d, r_lo, r_hi)) = dst_bind32 {
            self.vals.insert(d, ValBinding::Pair32(r_lo, r_hi));
        }
        Some(())
    }

    // -------------------------------------------------------------------------
    // 4. Full InlineAsm (including labels and 1B/2B/4B memory outputs)
    // -------------------------------------------------------------------------

    pub(super) fn lower_inline_asm(
        &mut self,
        asm: &InlineAsmInst,
        insts: &mut Vec<VmirInst>,
    ) -> Option<()> {
        let mut uses = Vec::with_capacity(asm.inputs.len() + 1);
        for (reg, val, ty) in &asm.inputs {
            if is_scalar_32(self.program, ty) {
                let (lo_loc, hi_loc) = parse_z80_pair32_locs(reg)?;
                let (lo, hi) = self.materialize_pair32(*val, insts)?;
                uses.push((lo, lo_loc));
                uses.push((hi, hi_loc));
            } else {
                let loc = self.parse_asm_phys_loc(reg, ty)?.1;
                uses.push((self.materialize_vreg(*val, insts)?, loc));
            }
        }
        let mut defs = Vec::with_capacity(usize::from(asm.dst.is_some()) + asm.outputs.len() + 1);
        let mut dst_bind: Option<(ValueId, VRegWidth, VReg)> = None;
        let mut dst_bind32: Option<(ValueId, VReg, VReg)> = None;
        if let Some((reg, out_v, ty)) = &asm.dst {
            if is_scalar_32(self.program, ty) {
                let (lo_loc, hi_loc) = parse_z80_pair32_locs(reg)?;
                let r_lo = self.vmir.new_vreg(RegClass::Any16);
                let r_hi = self.vmir.new_vreg(RegClass::Any16);
                defs.push((r_lo, lo_loc));
                defs.push((r_hi, hi_loc));
                dst_bind32 = Some((*out_v, r_lo, r_hi));
            } else {
                let (w, loc) = self.parse_asm_phys_loc(reg, ty)?;
                let rv = self.sp_vreg_for_width(w);
                defs.push((rv, loc));
                dst_bind = Some((*out_v, w, rv));
            }
        }
        let mut out_stores = Vec::with_capacity(asm.outputs.len());
        let mut out_stores32 = Vec::new();
        for (reg, addr_val, ty) in &asm.outputs {
            let binding = self.vals.get(addr_val)?.clone();
            if is_scalar_32(self.program, ty) {
                let (lo_loc, hi_loc) = parse_z80_pair32_locs(reg)?;
                let r_lo = self.vmir.new_vreg(RegClass::Any16);
                let r_hi = self.vmir.new_vreg(RegClass::Any16);
                defs.push((r_lo, lo_loc));
                defs.push((r_hi, hi_loc));
                out_stores32.push((binding, (r_lo, r_hi)));
            } else {
                let (w, loc) = self.parse_asm_phys_loc(reg, ty)?;
                let rv = self.sp_vreg_for_width(w);
                defs.push((rv, loc));
                out_stores.push((binding, rv, w));
            }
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
        if let Some((out_v, w, rv)) = dst_bind {
            self.sp_bind(out_v, w, rv);
        }
        if let Some((out_v, r_lo, r_hi)) = dst_bind32 {
            self.vals.insert(out_v, ValBinding::Pair32(r_lo, r_hi));
        }
        for (binding, rv, w) in out_stores {
            self.emit_store_vreg_to_binding(binding, rv, w, insts)?;
        }
        for (binding, pair) in out_stores32 {
            self.emit_store_pair32_to_binding(binding, pair, false, insts)?;
        }
        Some(())
    }

    // -------------------------------------------------------------------------
    // 5. Hardware BCD (all 7 IrInst::Bcd* variants)
    // -------------------------------------------------------------------------

    pub(super) fn same_val_addr(&self, a: ValueId, b: ValueId) -> bool {
        a == b
            || match (self.vals.get(&a), self.vals.get(&b)) {
                (Some(ValBinding::GlobalAddr(g1, o1)), Some(ValBinding::GlobalAddr(g2, o2))) => {
                    g1 == g2 && o1 == o2
                }
                (Some(ValBinding::FrameAddr(s1, o1)), Some(ValBinding::FrameAddr(s2, o2))) => {
                    s1 == s2 && o1 == o2
                }
                (Some(ValBinding::Const16(a1)), Some(ValBinding::Const16(a2))) => a1 == a2,
                _ => false,
            }
    }

    pub(super) fn lower_bcd_compare(
        &mut self,
        dst: ValueId,
        lhs: ValueId,
        rhs: ValueId,
        digits: u8,
        op: IrBinOp,
        insts: &mut Vec<VmirInst>,
    ) -> Option<()> {
        let (eq_inst, diff_seq) = match op {
            IrBinOp::Eq => ("ld a, 1", "xor a"),
            IrBinOp::Ne => ("xor a", "ld a, 1"),
            IrBinOp::Gt => ("xor a", "ld a, 0\nadc a, 0"),
            IrBinOp::Ge => ("ld a, 1", "ld a, 0\nadc a, 0"),
            IrBinOp::Lt => ("xor a", "ld a, 0\nadc a, 0\nxor 1"),
            IrBinOp::Le => ("ld a, 1", "ld a, 0\nadc a, 0\nxor 1"),
            _ => return None,
        };
        let n = digits.div_ceil(2);
        if n == 0 {
            return None;
        }
        let top_off = u16::from(n - 1);
        let lhs_top = self.materialize_addr_plus_const(lhs, top_off, insts)?;
        let rhs_top = self.materialize_addr_plus_const(rhs, top_off, insts)?;

        let mut lines = Vec::new();
        if n >= 3 {
            lines.push(format!(
                "ld b, {n}\n3$:\nld a, (de)\ncp (hl)\njr nz, 1$\ndec hl\ndec de\ndjnz 3$"
            ));
        } else {
            push_repeated_asm(
                &mut lines,
                "ld a, (de)\ncp (hl)\njr nz, 1$",
                "dec hl\ndec de",
                n,
            );
        }
        lines.push(format!("{eq_inst}\njr 2$\n1$:\n{diff_seq}\n2$:"));

        let clobbers = match n {
            0..=1 => RegMask::A,
            2 => CLOB_ADEHL,
            _ => CLOB_ADEHL.union(RegMask::B),
        };
        self.sp_asm_def(
            dst,
            R_A,
            lines.join("\n"),
            &[(lhs_top, R_HL), (rhs_top, R_DE)],
            clobbers,
            insts,
        )
    }

    pub(super) fn lower_bcd_right(
        &mut self,
        out: ValueId,
        val: ValueId,
        digits: u8,
        amount: u8,
        insts: &mut Vec<VmirInst>,
    ) -> Option<()> {
        let n = digits.div_ceil(2);
        if n == 0 {
            return Some(());
        }
        let hl_clob = if n > 1 { CLOB_AHL } else { RegMask::A };
        if amount >= digits {
            let out_v = self.materialize_vreg(out, insts)?;
            let mut lines = vec!["xor a".to_string()];
            push_repeated_asm(&mut lines, "ld (hl), a", "inc hl", n);
            push_asm(insts, lines.join("\n"), &[(out_v, R_HL)], &[], hl_clob);
            return Some(());
        }

        let offset = amount / 2;
        if self.same_val_addr(out, val) && offset == 0 {
            if amount % 2 == 1 {
                let top_v = self.materialize_addr_plus_const(out, u16::from(n - 1), insts)?;
                let mut lines = vec!["xor a".to_string()];
                push_repeated_asm(&mut lines, "rrd", "dec hl", n);
                push_asm(insts, lines.join("\n"), &[(top_v, R_HL)], &[], hl_clob);
            }
            return Some(());
        }

        let src_v = self.materialize_addr_plus_const(val, u16::from(offset), insts)?;
        let dst_v = self.materialize_vreg(out, insts)?;
        let copy = n - offset;
        let mut lines = vec![if copy == 1 {
            "ld a, (hl)\nld (de), a\ninc de\nex de, hl\nxor a".to_string()
        } else {
            format!("ld bc, {copy}\nldir\nex de, hl\nxor a")
        }];
        lines.extend(std::iter::repeat_n(
            "ld (hl), a\ninc hl".into(),
            offset as usize,
        ));
        if amount % 2 == 1 {
            lines.push("dec hl".into());
            push_repeated_asm(&mut lines, "rrd", "dec hl", n);
        }
        let clobbers = if copy > 1 {
            CLOB_ADEHL.union(RegMask::BC)
        } else {
            CLOB_ADEHL
        };
        push_asm(
            insts,
            lines.join("\n"),
            &[(src_v, R_HL), (dst_v, R_DE)],
            &[],
            clobbers,
        );
        Some(())
    }

    pub(super) fn lower_bcd_from_int(
        &mut self,
        out: ValueId,
        val: ValueId,
        int: IntType,
        digits: u8,
        insts: &mut Vec<VmirInst>,
    ) -> Option<()> {
        let ty = match int {
            IntType::U8 => "u8",
            IntType::I8 => "i8",
            IntType::U16 => "u16",
            IntType::I16 => "i16",
            IntType::U32 => "u32",
            IntType::I32 => "i32",
        };
        let out_v = self.materialize_vreg(out, insts)?;
        if int.byte_size() == 4 {
            let (lo, hi) = self.materialize_pair32(val, insts)?;
            insts.push(VmirInst::Push16(out_v));
            insts.push(VmirInst::Call {
                target: format!("__aun_bcd_from_{digits}_{ty}"),
                args: vec![(hi, R_HL), (lo, R_DE)],
                rets: Vec::new(),
                clobbers: RegMask::MAIN_CALLER_SAVED,
                caller_save: RegMask::NONE,
            });
            let trash = self.vmir.new_vreg(RegClass::Fixed16(PhysReg16::BC));
            insts.push(VmirInst::Pop16(trash));
            return Some(());
        }
        let raw_v = self.materialize_vreg(val, insts)?;
        let val_hl = if int.byte_size() == 1 {
            self.emit_ext8_to_16(raw_v, false, insts)
        } else {
            raw_v
        };
        insts.push(VmirInst::Call {
            target: format!("__aun_bcd_from_{digits}_{ty}"),
            args: vec![(out_v, R_DE), (val_hl, R_HL)],
            rets: Vec::new(),
            clobbers: RegMask::MAIN_CALLER_SAVED,
            caller_save: RegMask::NONE,
        });
        Some(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn lower_bcd_chain(
        &mut self,
        dst: ValueId,
        out: ValueId,
        lhs: ValueId,
        rhs: ValueId,
        digits: u8,
        subtract: bool,
        insts: &mut Vec<VmirInst>,
    ) -> Option<()> {
        let bytes = digits.div_ceil(2);
        if bytes == 0 {
            return None;
        }
        let lhs_v = self.materialize_vreg(lhs, insts)?;
        let rhs_v = self.materialize_vreg(rhs, insts)?;
        let out_v = self.materialize_vreg(out, insts)?;

        let op_hl = if subtract {
            "sbc a, (hl)"
        } else {
            "adc a, (hl)"
        };
        let is_odd = digits % 2 == 1;
        let mut lines = vec!["or a".to_string()];
        for i in 0..bytes {
            lines.push(format!("ld a, (bc)\n{op_hl}\ndaa"));
            if i + 1 == bytes && is_odd {
                push_bcd_odd_overflow(&mut lines, "h", "l", "ld (de), a", "1$");
            } else if i + 1 < bytes {
                lines.push("ld (de), a\ninc bc\ninc hl\ninc de".into());
            } else {
                lines.push("ld (de), a".into());
            }
        }
        if !is_odd {
            lines.push("ld a, 0\nadc a, 0".into());
        }

        self.sp_asm_def(
            dst,
            R_A,
            lines.join("\n"),
            &[(lhs_v, R_BC), (rhs_v, R_HL), (out_v, R_DE)],
            RegMask::MAIN_CALLER_SAVED,
            insts,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn lower_bcd_chain_const(
        &mut self,
        dst: Option<ValueId>,
        out: ValueId,
        lhs: ValueId,
        imm0: u8,
        digits: u8,
        subtract: bool,
        in_place: bool,
        insts: &mut Vec<VmirInst>,
    ) -> Option<()> {
        let bytes = digits.div_ceil(2);
        if bytes == 0 {
            return None;
        }
        let is_odd = digits % 2 == 1;
        let early_exit = in_place && bytes > 1 && dst.is_none();

        let mut clobbers = RegMask::A;
        let uses = if in_place {
            if bytes > 1 {
                clobbers = CLOB_AHL;
            }
            vec![(self.materialize_vreg(out, insts)?, R_HL)]
        } else {
            if bytes > 1 {
                clobbers = CLOB_ADEHL;
            }
            vec![
                (self.materialize_vreg(lhs, insts)?, R_HL),
                (self.materialize_vreg(out, insts)?, R_DE),
            ]
        };

        let store_dst = if in_place { "ld (hl), a" } else { "ld (de), a" };
        let mut lines = Vec::new();
        for i in 0..bytes {
            if i > 0 {
                lines.push(if in_place { "inc hl" } else { "inc hl\ninc de" }.into());
            }
            let alu = match (i == 0, subtract) {
                (true, true) => format!("sub {imm0}"),
                (true, false) => format!("add a, {imm0}"),
                (false, true) => "sbc a, 0".into(),
                (false, false) => "adc a, 0".into(),
            };
            lines.push(format!("ld a, (hl)\n{alu}\ndaa"));
            if i + 1 == bytes && is_odd {
                if dst.is_some() {
                    clobbers = clobbers.union(RegMask::BC);
                    push_bcd_odd_overflow(&mut lines, "b", "c", store_dst, "2$");
                } else {
                    lines.push(format!("and 0x0F\n{store_dst}"));
                }
            } else {
                lines.push(store_dst.into());
            }
            if early_exit && i + 1 < bytes {
                lines.push("jr nc, 1$".into());
            }
        }
        if early_exit {
            lines.push("1$:".into());
        }
        if dst.is_some() && !is_odd {
            lines.push("ld a, 0\nadc a, 0".into());
        }

        let res = dst.map(|d| (d, self.vmir.new_vreg(RegClass::Any8)));
        let defs = res.map(|(_, rv)| (rv, R_A)).into_iter().collect();
        insts.push(VmirInst::InlineAsm {
            template: lines.join("\n"),
            uses,
            defs,
            clobbers,
        });
        if let Some((d, rv)) = res {
            self.sp_bind(d, VRegWidth::W8, rv);
        }
        Some(())
    }

    pub(super) fn lower_bcd_byte(
        &mut self,
        dst: ValueId,
        lhs: ValueId,
        rhs: ValueId,
        carry: ValueId,
        subtract: bool,
        insts: &mut Vec<VmirInst>,
    ) -> Option<()> {
        let lhs_v = self.materialize_vreg(lhs, insts)?;
        let rhs_v = self.materialize_vreg(rhs, insts)?;
        let carry_v = self.materialize_vreg(carry, insts)?;
        let op = if subtract { "sbc a, e" } else { "adc a, e" };
        let tpl = format!("rra\nld a, d\n{op}\ndaa\nld l, a\nld a, 0\nadc a, 0\nld h, a");
        self.sp_asm_def(
            dst,
            R_HL,
            tpl,
            &[(lhs_v, R_D), (rhs_v, R_E), (carry_v, R_A)],
            CLOB_AHL,
            insts,
        )
    }

    pub(super) fn lower_bcd_shift_byte(
        &mut self,
        dst: ValueId,
        addr: ValueId,
        carry: ValueId,
        left: bool,
        insts: &mut Vec<VmirInst>,
    ) -> Option<()> {
        let addr_v = self.materialize_vreg(addr, insts)?;
        let carry_v = self.materialize_vreg(carry, insts)?;
        let op = if left { "rld" } else { "rrd" };
        self.sp_asm_def(
            dst,
            R_A,
            op,
            &[(addr_v, R_HL), (carry_v, R_A)],
            RegMask::A,
            insts,
        )
    }

    // -------------------------------------------------------------------------
    // 6. Pool* & Queue*
    // -------------------------------------------------------------------------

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

    pub(super) fn lower_pool_alloc(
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

    pub(super) fn lower_pool_free(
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
    pub(super) fn lower_pool_elem_addr(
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

    pub(super) fn lower_queue_push(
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

    pub(super) fn lower_queue_pop(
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

    pub(super) fn lower_queue_is_empty(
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

    pub(super) fn lower_queue_len(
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
