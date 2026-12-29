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

fn pool_bm_off(elem_size: u16, capacity: u16) -> Option<u16> {
    (1..=255).contains(&capacity).then_some(())?;
    elem_size.checked_mul(capacity)
}

impl<'a> IselCtx<'a> {
    fn sp_mov16(&mut self, cls: RegClass, src: VReg, insts: &mut Vec<VmirInst>) -> VReg {
        let dst = self.vmir.new_vreg(cls);
        insts.push(VmirInst::Mov16 { dst, src });
        dst
    }

    fn sp_const8(&mut self, cls: RegClass, val: u8, insts: &mut Vec<VmirInst>) -> VReg {
        let dst = self.vmir.new_vreg(cls);
        insts.push(VmirInst::Const8 { dst, val });
        dst
    }

    fn sp_const16(&mut self, cls: RegClass, val: u16, insts: &mut Vec<VmirInst>) -> VReg {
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

    fn sp_add16(&mut self, cls: RegClass, lhs: VReg, rhs: VReg, insts: &mut Vec<VmirInst>) -> VReg {
        let dst = self.vmir.new_vreg(cls);
        insts.push(VmirInst::Add16 { dst, lhs, rhs });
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

    /// Flushes the current block with an optional explicit label and switches to `next_vbid`.
    fn split_cur_block_labeled(
        &mut self,
        insts: &mut Vec<VmirInst>,
        label: Option<String>,
        term: VmirTerm,
        next_vbid: VBlockId,
    ) {
        let blk = VmirBlock {
            id: self.cur_vbid,
            label,
            insts: std::mem::take(insts),
            term,
        };
        if self.cur_first_block.is_none() {
            self.cur_first_block = Some(blk);
        } else {
            self.extra_blocks.push(blk);
        }
        self.cur_vbid = next_vbid;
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

    fn binding_plus_const(&self, addr: ValueId, off: u16) -> Option<ValBinding> {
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
                let a = self.emit_mov8_to(val, RegClass::Acc8, insts);
                push_store_ind8(insts, base, VOp8::VReg(a));
            }
            VRegWidth::W16 => {
                let (hi, lo) = self.emit_pair_split(val, insts);
                let ptr = self.sp_mov16(RegClass::Ptr16, base, insts);
                push_store_ind8(insts, ptr, VOp8::VReg(lo));
                let ptr1 = self.sp_inc16(RegClass::Ptr16, ptr, insts);
                push_store_ind8(insts, ptr1, VOp8::VReg(hi));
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
        if size == 1 {
            let tmp = self.sp_load_ind8(RegClass::Acc8, src, insts);
            push_store_ind8(insts, dst, VOp8::VReg(tmp));
        } else if size > 1 {
            self.emit_ldir(src, dst, size, insts);
        }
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

    fn same_val_addr(&self, a: ValueId, b: ValueId) -> bool {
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
        let bm_base = self.materialize_addr_plus_const(pool_addr, bm_off, insts)?;
        let mut bm_ptr = self.sp_mov16(RegClass::Ptr16, bm_base, insts);
        if capacity > 8 {
            let byte_off = self.emit_const_shr8(handle_v, 3, false, insts);
            let off16 = self.emit_ext8_to_16(byte_off, false, insts);
            bm_ptr = self.sp_add16(RegClass::Ptr16, bm_ptr, off16, insts);
        }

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
        Some((bm_ptr, mask))
    }

    fn sp_cmp_imm8(&mut self, v: VReg, imm: u8, insts: &mut Vec<VmirInst>) {
        let a = self.emit_mov8_to(v, RegClass::Acc8, insts);
        push_alu_flags(insts, AluOp8::Cp, a, VOp8::Imm(imm));
    }

    fn sp_test_mask8(&mut self, byte: VReg, mask: VReg, insts: &mut Vec<VmirInst>) {
        let a = self.emit_mov8_to(byte, RegClass::Acc8, insts);
        let _ = self.emit_alu8_acc(AluOp8::And, a, VOp8::VReg(mask), insts);
    }

    fn emit_scaled_slot_ptr(
        &mut self,
        base_addr: ValueId,
        slot_idx8: VReg,
        elem_size: u16,
        insts: &mut Vec<VmirInst>,
    ) -> Option<VReg> {
        let idx16 = self.emit_ext8_to_16(slot_idx8, false, insts);
        let off16 = self.emit_scale_index_non_pow2(idx16, elem_size, insts)?;
        let base_v = self.materialize_vreg(base_addr, insts)?;
        let lhs = self.sp_mov16(RegClass::Ptr16, base_v, insts);
        let rhs = self.sp_mov16(RegClass::BcDe16, off16, insts);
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
        let idx = self.sp_const8(RegClass::Gpr8, 0, insts);
        let [scan_bb, next_bb, found_bb, full_bb, done_bb] =
            std::array::from_fn(|_| self.alloc_vbid());
        let scan_lbl = Some(format!(
            "{}_palloc_scan_max{capacity}_{}",
            self.vmir.sym, scan_bb.0
        ));

        let (bm_ptr, bm_byte, mask) = if capacity <= 8 {
            let bm_raw = self.materialize_addr_plus_const(pool_addr, bm_off, insts)?;
            let bm_ptr = self.sp_mov16(RegClass::Ptr16, bm_raw, insts);
            let bm_byte = self.sp_load_ind8(RegClass::Gpr8, bm_ptr, insts);
            let mask = self.sp_const8(RegClass::Gpr8, 1, insts);

            self.split_cur_block(insts, VmirTerm::Jump(scan_bb), scan_bb);
            self.sp_test_mask8(bm_byte, mask, insts);
            let term = VmirTerm::CondJump {
                cond: Cond::Z,
                then_bb: found_bb,
                else_bb: next_bb,
            };
            self.split_cur_block_labeled(insts, scan_lbl, term, next_bb);
            insts.push(VmirInst::Shift8 {
                op: ShiftOp::Sla,
                dst: mask,
                src: mask,
            });
            insts.push(VmirInst::Inc8 { dst: idx, src: idx });
            self.sp_cmp_imm8(idx, capacity as u8, insts);
            self.sp_branch(insts, Cond::C, scan_bb, full_bb, found_bb);
            (bm_ptr, bm_byte, mask)
        } else {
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
            let bm_byte = self.sp_load_ind8(RegClass::Gpr8, bm_ptr, insts);
            self.sp_test_mask8(bm_byte, mask, insts);
            self.sp_branch(insts, Cond::Z, found_bb, next_bb, next_bb);
            insts.push(VmirInst::Inc8 { dst: idx, src: idx });
            self.split_cur_block(insts, VmirTerm::Jump(scan_bb), found_bb);
            (bm_ptr, bm_byte, mask)
        };

        // `found_bb`: mark alive bit, initialize element storage, return `idx`.
        let a_cur = self.emit_mov8_to(bm_byte, RegClass::Acc8, insts);
        let a_set = self.emit_alu8_acc(AluOp8::Or, a_cur, VOp8::VReg(mask), insts);
        push_store_ind8(insts, bm_ptr, VOp8::VReg(a_set));
        if elem_size > 0 {
            let elem_ptr = self.emit_scaled_slot_ptr(pool_addr, idx, elem_size, insts)?;
            let init_v = self.materialize_vreg(init_addr, insts)?;
            self.emit_copy_bytes(init_v, elem_ptr, elem_size, insts);
        }
        insts.push(VmirInst::Mov8 { dst: res, src: idx });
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
        let h_v = self.materialize_vreg(handle, insts)?;
        if self.check_bounds {
            self.sp_cmp_imm8(h_v, capacity as u8, insts);
            self.sp_panic_unless(Cond::C, PanicCode::InvalidHandle as u8, site_id, insts);
        }
        let (bm_ptr, mask) = self
            .emit_pool_bitmap_addr_and_mask(pool_addr, bm_off, h_v, capacity, "pfree_sl", insts)?;
        let bm_byte = self.sp_load_ind8(RegClass::Gpr8, bm_ptr, insts);
        if self.check_bounds {
            self.sp_test_mask8(bm_byte, mask, insts);
            self.sp_panic_unless(Cond::NZ, PanicCode::InvalidHandle as u8, site_id, insts);
        }
        let am = self.emit_mov8_to(mask, RegClass::Acc8, insts);
        let inv = self.vmir.new_vreg(RegClass::Acc8);
        insts.push(VmirInst::Cpl { dst: inv, src: am });
        let cleared = self.emit_alu8_acc(AluOp8::And, inv, VOp8::VReg(bm_byte), insts);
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
            let bm_byte = self.sp_load_ind8(RegClass::Gpr8, bm_ptr, insts);
            self.sp_test_mask8(bm_byte, mask, insts);
            self.sp_panic_unless(Cond::NZ, PanicCode::InvalidHandle as u8, site_id, insts);
        }
        self.val_width.insert(dst, VRegWidth::W16);
        if elem_size == 0 {
            let b = self.vals.get(&pool_addr)?.clone();
            self.vals.insert(dst, b);
            return Some(());
        }
        let out = self.emit_scaled_slot_ptr(pool_addr, h_v, elem_size, insts)?;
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
            let slot_ptr = self.emit_scaled_slot_ptr(queue_addr, qm.tl, elem_size, insts)?;
            if is_scalar_32(self.program, elem_ty) {
                let pair = self.materialize_pair32(val, insts)?;
                self.emit_store_pair32_ind(slot_ptr, pair, false, insts);
            } else if elem_ty.is_scalar() && elem_size == 1 {
                let src = match self.vals.get(&val) {
                    Some(ValBinding::Const8(b)) => VOp8::Imm(*b),
                    _ => VOp8::VReg(self.materialize_acc8(val, insts)?),
                };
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
            let slot_ptr = self.emit_scaled_slot_ptr(queue_addr, qm.hd, elem_size, insts)?;
            match elem_size {
                1 | 2 => {
                    let (v, w) = if elem_size == 1 {
                        (
                            self.sp_load_ind8(RegClass::Acc8, slot_ptr, insts),
                            VRegWidth::W8,
                        )
                    } else {
                        let lo = self.sp_load_ind8(RegClass::Gpr8, slot_ptr, insts);
                        let ptr1 = self.sp_inc16(RegClass::Ptr16, slot_ptr, insts);
                        let hi = self.sp_load_ind8(RegClass::Gpr8, ptr1, insts);
                        let v16 = self.vmir.new_vreg(RegClass::Gpr16);
                        insts.push(VmirInst::PairJoin { dst: v16, hi, lo });
                        (v16, VRegWidth::W16)
                    };
                    let out_b = self.vals.get(&out_addr)?.clone();
                    self.emit_store_vreg_to_binding(out_b, v, w, insts)?;
                }
                sz => {
                    let out_ptr = self.materialize_vreg(out_addr, insts)?;
                    self.emit_ldir(slot_ptr, out_ptr, sz, insts);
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
