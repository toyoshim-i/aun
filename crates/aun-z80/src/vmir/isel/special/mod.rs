//! Lowering for special non-32-bit, non-HSM MIR instructions:
//! - Panic / Assert / Check / IndexAddr bounds, 2-element select & non-power-of-two scaling
//! - `MemCopy` (including `#[hot]`/`#[unroll]` 8x `ldi` slides), `MemSet` (including `-Os`
//!   shared `__aun_memzero8`), and single-bit runtime-`bool` RMW (`RmwInd`)
//! - `DelayCycles` & custom `CriticalEnter` / `CriticalExit`
//! - `AddrFn` & `CallIndirect` (1B/2B/4B register + `in stack` signatures + `call_u16`)
//! - Full `InlineAsm` (including labels and 1B/2B memory `outputs`)
//! - Hardware BCD (in submodule [`bcd`])
//! - `Pool*` & `Queue*` container ops (in submodule [`pool_queue`])

mod bcd;
mod carry;
pub(super) use carry::reuse_carry;
mod pool_queue;
mod rotate;

use super::*;

const R_A: PhysLoc = PhysLoc::Reg8(PhysReg8::A);
const R_D: PhysLoc = PhysLoc::Reg8(PhysReg8::D);
const R_E: PhysLoc = PhysLoc::Reg8(PhysReg8::E);
const R_BC: PhysLoc = PhysLoc::Reg16(PhysReg16::BC);
const R_DE: PhysLoc = PhysLoc::Reg16(PhysReg16::DE);
const R_HL: PhysLoc = PhysLoc::Reg16(PhysReg16::HL);
const CLOB_AHL: RegMask = RegMask::A.union(RegMask::HL);
const CLOB_ADEHL: RegMask = CLOB_AHL.union(RegMask::DE);

enum BoolBitRmwTarget {
    StaticSym(SymExpr),
    StaticFrame(FrameSlotId, i16),
    Ind(VReg, i8),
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

fn is_mir_mem_or_effect_barrier(inst: &IrInst) -> bool {
    matches!(
        inst,
        IrInst::StorePtr { .. }
            | IrInst::Call { .. }
            | IrInst::CallIndirect { .. }
            | IrInst::ExternCall { .. }
            | IrInst::InlineAsm(_)
            | IrInst::MemCopy { .. }
            | IrInst::MemSet { .. }
            | IrInst::MemFill { .. }
            | IrInst::StateTransition { .. }
            | IrInst::StateDispatch { .. }
            | IrInst::PoolAlloc { .. }
            | IrInst::PoolFree { .. }
            | IrInst::QueuePush { .. }
            | IrInst::QueuePop { .. }
            | IrInst::BankEnter { .. }
            | IrInst::BankExit { .. }
            | IrInst::CriticalEnter
            | IrInst::CriticalExit
            | IrInst::PortOut { .. }
            | IrInst::PortBitOut { .. }
            | IrInst::DelayCycles { .. }
    )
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

    pub(super) fn parse_asm_phys_loc(
        &self,
        reg: &str,
        ty: &IrType,
    ) -> Option<(VRegWidth, PhysLoc)> {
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
        // 3..=6B unrolls in speed mode (up to 16B in `#[hot]`/`#[unroll]` functions), staying
        // compact in `-Os`, while `size > 16` under `#[hot]`/`#[unroll]` emits an 8x `ldi` slide.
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
        } else if fn_hot {
            // 8x unrolled `ldi` slide (#881): `(size % 8) × ldi` + `1$: 8× ldi; jp pe, 1$`,
            // leaving `A` unchanged.
            let cnt = self.sp_const16(RegClass::Any16, size, insts);
            let mut lines: Vec<&str> = Vec::with_capacity((size % 8) as usize + 10);
            lines.extend(std::iter::repeat_n("ldi", (size % 8) as usize));
            lines.push("1$:");
            lines.extend(std::iter::repeat_n("ldi", 8));
            lines.push("jp pe, 1$");
            push_asm(
                insts,
                lines.join("\n"),
                &[(src, R_HL), (dst, R_DE), (cnt, R_BC)],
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

    pub(super) fn lower_mem_set(
        &mut self,
        dst_addr: ValueId,
        val: ValueId,
        len: u16,
        insts: &mut Vec<VmirInst>,
    ) -> Option<()> {
        if len == 0 {
            return Some(());
        }
        let vop = self.materialize_vop8(val)?;
        if len == 1 {
            let dst = self.materialize_vreg(dst_addr, insts)?;
            insts.push(VmirInst::StoreInd8 {
                base: dst,
                disp: 0,
                src: vop,
            });
            return Some(());
        }
        // OptGoal::Size shared zero-fill helper (#161): `__aun_memzero8` (`HL=dst, A=len-1`,
        // `len in 4..=256`) or `__aun_memzero` (`HL=dst, BC=len-1`, `len > 256`).
        if self.use_memzero_helper && matches!(vop, VOp8::Imm(0)) && len >= 4 {
            let dst = self.materialize_vreg(dst_addr, insts)?;
            if len <= 256 {
                let cnt_v = self.sp_const8(RegClass::Any8, (len - 1) as u8, insts);
                insts.push(VmirInst::Call {
                    target: "__aun_memzero8".to_string(),
                    args: vec![(dst, R_HL), (cnt_v, R_A)],
                    rets: Vec::new(),
                    clobbers: RegMask::MAIN_CALLER_SAVED,
                    caller_save: RegMask::NONE,
                });
            } else {
                let cnt_v = self.sp_const16(RegClass::Any16, len - 1, insts);
                insts.push(VmirInst::Call {
                    target: "__aun_memzero".to_string(),
                    args: vec![(dst, R_HL), (cnt_v, R_BC)],
                    rets: Vec::new(),
                    clobbers: RegMask::MAIN_CALLER_SAVED,
                    caller_save: RegMask::NONE,
                });
            }
            return Some(());
        }
        // Short constant fills (2..16B): compact `djnz` loop (smaller & faster than `ldir`).
        if len < 16 {
            let ptr = self.vmir.new_vreg(RegClass::Ptr16);
            self.emit_assign_val_to_vreg(ptr, dst_addr, VRegWidth::W16, insts)?;
            let cnt = self.vmir.new_vreg(RegClass::B8);
            insts.push(VmirInst::Const8 {
                dst: cnt,
                val: len as u8,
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
        let dst = self.materialize_vreg(dst_addr, insts)?;
        insts.push(VmirInst::StoreInd8 {
            base: dst,
            disp: 0,
            src: vop,
        });
        let dst1 = self.emit_ptr_add_const(dst, 1, insts);
        self.emit_ldir(dst, dst1, len - 1, insts);
        Some(())
    }

    fn vreg_is_bit_rmw_ptr(&self, v: VReg) -> bool {
        inst::is_ptr_reg_class(self.vmir.vregs[v.0 as usize].class)
            || self.vmir.entry_params.iter().any(|&(ev, loc)| {
                ev == v
                    && matches!(
                        loc,
                        PhysLoc::Reg16(
                            PhysReg16::HL | PhysReg16::HLAlt | PhysReg16::IX | PhysReg16::IY
                        )
                    )
            })
    }

    /// Lowers single-bit runtime-bool RMW `*addr = (*addr & !(1 << k)) | ((bool_v as u8) << k)`
    /// (or `((v & 1) << k)`) directly to `RmwInd` (#962):
    /// `res k, (ptr); or a; jr z, done; set k, (ptr); done:`
    /// for static (`k in 0..=7`) or indexed/pointer (`k >= 2`) targets.
    pub(super) fn try_lower_bool_bit_rmw(
        &mut self,
        st_addr: ValueId,
        mrg_v: ValueId,
        ty: &IrType,
        insts: &mut Vec<VmirInst>,
    ) -> Option<bool> {
        if self.program.type_size(ty) != 1 || self.use_counts.get(&mrg_v).copied() != Some(1) {
            return Some(false);
        }
        let mir_insts = &self.func.blocks[self.cur_mir_bb_idx].insts;
        let st_idx = self.cur_mir_inst_idx;
        let find_def_before = |vid: ValueId, limit: usize| -> Option<usize> {
            (0..limit).rev().find(|&i| mir_insts[i].dst() == Some(vid))
        };
        let const_u8_of = |vid: ValueId| -> Option<u8> {
            match self.vals.get(&vid) {
                Some(ValBinding::Const8(b)) => Some(*b),
                Some(ValBinding::Const16(w)) => Some(*w as u8),
                _ => None,
            }
        };

        let Some(or_idx) = find_def_before(mrg_v, st_idx) else {
            return Some(false);
        };
        let IrInst::BinOp {
            op: IrBinOp::BitOr,
            ty: IrType::Int(IntType::U8),
            lhs: or_lhs,
            rhs: or_rhs,
            ..
        } = mir_insts[or_idx]
        else {
            return Some(false);
        };

        let mut matched: Option<(ValueId, u8, BoolBitRmwTarget, ValueId, Vec<ValueId>)> = None;
        for &(cand_clr, cand_pack) in &[(or_lhs, or_rhs), (or_rhs, or_lhs)] {
            if self.use_counts.get(&cand_clr).copied() != Some(1) {
                continue;
            }
            let Some(and_idx) = find_def_before(cand_clr, or_idx) else {
                continue;
            };
            let IrInst::BinOp {
                op: IrBinOp::BitAnd,
                ty: IrType::Int(IntType::U8),
                lhs: a_lhs,
                rhs: a_rhs,
                ..
            } = mir_insts[and_idx]
            else {
                continue;
            };
            let Some((cur_v, clear_mask)) = const_u8_of(a_rhs)
                .map(|c| (a_lhs, c))
                .or_else(|| const_u8_of(a_lhs).map(|c| (a_rhs, c)))
            else {
                continue;
            };
            if (!clear_mask).count_ones() != 1 || self.use_counts.get(&cur_v).copied() != Some(1) {
                continue;
            }
            let bit = (!clear_mask).trailing_zeros() as u8;
            let Some(ld_idx) = find_def_before(cur_v, and_idx) else {
                continue;
            };
            let IrInst::LoadPtr {
                addr: ld_addr,
                ty: ref ld_ty,
                volatile: false,
                ..
            } = mir_insts[ld_idx]
            else {
                continue;
            };
            if self.program.type_size(ld_ty) != 1 {
                continue;
            }
            if mir_insts[ld_idx + 1..st_idx]
                .iter()
                .any(is_mir_mem_or_effect_barrier)
            {
                continue;
            }

            let target = match (self.vals.get(&ld_addr), self.vals.get(&st_addr)) {
                (Some(ValBinding::GlobalAddr(g1, o1)), Some(ValBinding::GlobalAddr(g2, o2)))
                    if g1 == g2 && o1 == o2 && !self.program.globals[*g1 as usize].in_rom =>
                {
                    BoolBitRmwTarget::StaticSym(self.global_sym(*g1, *o1))
                }
                (Some(ValBinding::Const16(a1)), Some(ValBinding::Const16(a2))) if a1 == a2 => {
                    BoolBitRmwTarget::StaticSym(SymExpr::Addr(*a1))
                }
                (Some(ValBinding::FrameAddr(s1, o1)), Some(ValBinding::FrameAddr(s2, o2)))
                    if s1 == s2 && o1 == o2 =>
                {
                    BoolBitRmwTarget::StaticFrame(*s1, *o1)
                }
                (Some(ValBinding::IndexedPtr(b1, d1)), Some(ValBinding::IndexedPtr(b2, d2)))
                    if b1 == b2 && d1 == d2 && bit >= 2 =>
                {
                    BoolBitRmwTarget::Ind(*b1, *d1)
                }
                (Some(ValBinding::VReg(b1)), Some(ValBinding::VReg(b2)))
                    if b1 == b2 && bit >= 2 && self.vreg_is_bit_rmw_ptr(*b1) =>
                {
                    BoolBitRmwTarget::Ind(*b1, 0)
                }
                _ => continue,
            };

            let match_bool_src =
                |vid: ValueId, limit: usize| -> Option<(ValueId, Option<ValueId>)> {
                    let idx = find_def_before(vid, limit)?;
                    match mir_insts[idx] {
                        IrInst::Cast {
                            val: bv,
                            from_ty: IrType::Bool,
                            to_ty: IrType::Int(IntType::U8),
                            ..
                        } => Some((
                            bv,
                            (self.use_counts.get(&vid).copied() == Some(1)).then_some(vid),
                        )),
                        IrInst::BinOp {
                            op: IrBinOp::BitAnd,
                            ty: IrType::Int(IntType::U8),
                            lhs,
                            rhs,
                            ..
                        } if const_u8_of(lhs) == Some(1) || const_u8_of(rhs) == Some(1) => {
                            Some((vid, None))
                        }
                        _ => None,
                    }
                };

            let mut dead_mir_vals = vec![mrg_v, cand_clr, cur_v];
            let bool_v = if bit == 0 {
                let Some((bv, dead_cast)) = match_bool_src(cand_pack, or_idx) else {
                    continue;
                };
                if let Some(dc) = dead_cast {
                    dead_mir_vals.push(dc);
                }
                bv
            } else {
                if self.use_counts.get(&cand_pack).copied() != Some(1) {
                    continue;
                }
                let Some(shl_idx) = find_def_before(cand_pack, or_idx) else {
                    continue;
                };
                let IrInst::BinOp {
                    op: IrBinOp::Shl,
                    ty: IrType::Int(IntType::U8),
                    lhs: s_lhs,
                    rhs: s_rhs,
                    ..
                } = mir_insts[shl_idx]
                else {
                    continue;
                };
                if const_u8_of(s_rhs) != Some(bit) {
                    continue;
                }
                let Some((bv, dead_cast)) = match_bool_src(s_lhs, shl_idx) else {
                    continue;
                };
                dead_mir_vals.push(cand_pack);
                if let Some(dc) = dead_cast {
                    dead_mir_vals.push(dc);
                }
                bv
            };

            if const_u8_of(bool_v).is_some()
                || !matches!(self.vals.get(&bool_v), Some(ValBinding::VReg(_)))
            {
                continue;
            }
            matched = Some((bool_v, bit, target, cur_v, dead_mir_vals));
            break;
        }

        let Some((bool_v, bit, target, cur_v, dead_mir_vals)) = matched else {
            return Some(false);
        };
        let Some(&ValBinding::VReg(cur_vr)) = self.vals.get(&cur_v) else {
            return Some(false);
        };
        if !matches!(self.vals.get(&mrg_v), Some(ValBinding::VReg(_))) {
            return Some(false);
        }

        // Dry-run backward dead-instruction cleanup on the current VMIR block before committing:
        // preserve every VReg reachable from any live MIR value, local slot, or kept instruction.
        let mut needed: HashSet<VReg> = HashSet::new();
        for (&vid, binding) in &self.vals {
            if dead_mir_vals.contains(&vid) {
                continue;
            }
            match *binding {
                ValBinding::VReg(v) | ValBinding::IndexedPtr(v, _) => {
                    needed.insert(v);
                }
                ValBinding::Pair32(lo, hi) => {
                    needed.insert(lo);
                    needed.insert(hi);
                }
                _ => {}
            }
        }
        for &v in self.slot_vreg.values() {
            needed.insert(v);
        }
        for &(lo, hi) in self.slot_vreg32.values() {
            needed.insert(lo);
            needed.insert(hi);
        }
        if let Some(ix) = self.ix_entry_vreg {
            needed.insert(ix);
        }

        let mut drop_inst = vec![false; insts.len()];
        let mut flags_needed = false;
        let mut cur_chain = cur_vr;
        let mut dropped_load = false;
        for ii in (0..insts.len()).rev() {
            if matches!(insts[ii], VmirInst::VolatileBegin | VmirInst::VolatileEnd) {
                break;
            }
            let removable = match insts[ii] {
                VmirInst::Mov8 { dst, .. }
                | VmirInst::Const8 { dst, .. }
                | VmirInst::LoadMem8 { dst, .. }
                | VmirInst::LoadFrame8 { dst, .. }
                | VmirInst::LoadInd8 { dst, .. }
                | VmirInst::Set { dst, .. }
                | VmirInst::Res { dst, .. } => Some((dst, false)),
                VmirInst::Alu8 { dst: Some(dst), .. }
                | VmirInst::Rrca { dst, .. }
                | VmirInst::Rlca { dst, .. }
                | VmirInst::Shift8 { dst, .. } => Some((dst, true)),
                _ => None,
            };
            if let Some((d, writes_flags)) = removable
                && !needed.contains(&d)
                && (!writes_flags || !flags_needed)
            {
                drop_inst[ii] = true;
                match insts[ii] {
                    VmirInst::Mov8 { dst, src } if dst == cur_chain => {
                        cur_chain = src;
                    }
                    VmirInst::LoadMem8 { dst, .. }
                    | VmirInst::LoadFrame8 { dst, .. }
                    | VmirInst::LoadInd8 { dst, .. }
                        if dst == cur_chain =>
                    {
                        dropped_load = true;
                    }
                    _ => {}
                }
                continue;
            }
            insts[ii].for_each_use(|u| {
                needed.insert(u);
            });
            if super::super::shadow_bank::inst_reads_flags(&insts[ii]) {
                flags_needed = true;
            } else if matches!(
                insts[ii],
                VmirInst::Alu8 {
                    op: AluOp8::Add
                        | AluOp8::Sub
                        | AluOp8::And
                        | AluOp8::Or
                        | AluOp8::Xor
                        | AluOp8::Cp,
                    ..
                } | VmirInst::Call { .. }
                    | VmirInst::CallInd { .. }
            ) {
                flags_needed = false;
            }
        }
        if !dropped_load {
            return Some(false);
        }

        let mut k = 0usize;
        insts.retain(|_| {
            let keep = !drop_inst[k];
            k += 1;
            keep
        });

        let (base, disp) = match target {
            BoolBitRmwTarget::StaticSym(sym) => {
                let b = self.vmir.new_vreg(RegClass::Ptr16);
                insts.push(VmirInst::Const16 { dst: b, val: sym });
                (b, 0)
            }
            BoolBitRmwTarget::StaticFrame(slot, offset) => {
                let b = self.vmir.new_vreg(RegClass::Ptr16);
                insts.push(VmirInst::FrameAddr {
                    dst: b,
                    slot,
                    offset,
                });
                (b, 0)
            }
            BoolBitRmwTarget::Ind(b, d) => (b, d),
        };
        insts.push(VmirInst::RmwInd {
            op: MemRmw::Res(bit),
            base,
            disp,
        });
        let a = self.materialize_acc8(bool_v, insts)?;
        push_alu_flags(insts, AluOp8::Or, a, VOp8::VReg(a));
        let (set_bb, done_bb) = (self.alloc_vbid(), self.alloc_vbid());
        self.sp_branch(insts, Cond::Z, done_bb, set_bb, set_bb);
        insts.push(VmirInst::RmwInd {
            op: MemRmw::Set(bit),
            base,
            disp,
        });
        self.split_cur_block(insts, VmirTerm::Jump(done_bb), done_bb);
        Some(true)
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
        if self.use_small_u8_scale(ise.elem_size, max_idx)
            && let Some(max_off) = max_idx
                .and_then(|m| m.checked_mul(u32::from(ise.elem_size)))
                .and_then(|off| u8::try_from(off).ok())
            && let Some(g) = self.program.globals.get(ise.global as usize)
            && !g.in_rom
            && !g.is_extern
        {
            if let Some(abs) = g
                .fixed_addr
                .or_else(|| {
                    g.owner_state
                        .is_none()
                        .then(|| {
                            self.static_global_addrs?
                                .get(&ise.global)
                                .map(|&a| u32::from(a))
                        })
                        .flatten()
                })
                .and_then(|fa| fa.checked_add(u32::from(ise.base_offset)))
                .and_then(|a| u16::try_from(a).ok())
            {
                let hi_byte = (abs >> 8) as u8;
                let lo_base = (abs & 0xFF) as u8;
                if u16::from(lo_base) + u16::from(max_off) <= 255 {
                    let idx8 = match self.vmir.vregs[idx_v.0 as usize].width {
                        VRegWidth::W8 => idx_v,
                        VRegWidth::W16 => self.emit_pair_split(idx_v, insts).1,
                    };
                    let mut off8 = self.emit_mul_u8_const(idx8, ise.elem_size as u8, insts);
                    if lo_base != 0 {
                        let a0 = self.emit_mov8_to(off8, RegClass::Acc8, insts);
                        off8 = self.emit_alu8_acc(AluOp8::Add, a0, VOp8::Imm(lo_base), insts);
                    }
                    let hi = self.sp_const8(RegClass::Gpr8, hi_byte, insts);
                    return Some(self.sp_pair_join(hi, off8, insts));
                }
            } else if self.globals_placed_at_emission
                && let Ok(off) = i16::try_from(ise.base_offset)
            {
                let idx8 = match self.vmir.vregs[idx_v.0 as usize].width {
                    VRegWidth::W8 => idx_v,
                    VRegWidth::W16 => self.emit_pair_split(idx_v, insts).1,
                };
                let off8 = self.emit_mul_u8_const(idx8, ise.elem_size as u8, insts);
                let gid = ise.global;
                let a0 = self.emit_mov8_to(off8, RegClass::Acc8, insts);
                let lo_a = self.emit_alu8_acc(
                    AluOp8::Add,
                    a0,
                    VOp8::GlobalLo {
                        gid,
                        off,
                        max: max_off,
                    },
                    insts,
                );
                let lo = self.emit_mov8_to(lo_a, RegClass::Gpr8, insts);
                let sum = self.emit_alu8_acc(
                    AluOp8::Adc,
                    lo_a,
                    VOp8::GlobalHi {
                        gid,
                        off,
                        max: max_off,
                    },
                    insts,
                );
                let hi_a = self.emit_alu8_acc(AluOp8::Sub, sum, VOp8::VReg(lo), insts);
                let hi = self.emit_mov8_to(hi_a, RegClass::Gpr8, insts);
                return Some(self.sp_pair_join(hi, lo, insts));
            }
        }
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
            // State-scoped globals are placed after code generation. Add the address bytewise:
            // emission drops the carry when the object turns out to fit in one page, and even the
            // full form needs no second register pair.
            if self.globals_placed_at_emission && !g.in_rom && !g.is_extern {
                let idx8 = self.materialize_index_lo8(index, is_u8_idx, insts)?;
                let off8 = if elem_size > 1 {
                    self.emit_mul_u8_const(idx8, elem_size as u8, insts)
                } else {
                    idx8
                };
                let max = max_off;
                let a0 = self.emit_mov8_to(off8, RegClass::Acc8, insts);
                let lo_a =
                    self.emit_alu8_acc(AluOp8::Add, a0, VOp8::GlobalLo { gid, off, max }, insts);
                let lo = self.emit_mov8_to(lo_a, RegClass::Gpr8, insts);
                let sum =
                    self.emit_alu8_acc(AluOp8::Adc, lo_a, VOp8::GlobalHi { gid, off, max }, insts);
                let hi_a = self.emit_alu8_acc(AluOp8::Sub, sum, VOp8::VReg(lo), insts);
                let hi = self.emit_mov8_to(hi_a, RegClass::Gpr8, insts);
                return Some(Some(self.sp_pair_join(hi, lo, insts)));
            }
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
                let hi = self.vmir.new_vreg(RegClass::Gpr8);
                insts.push(VmirInst::ConstHi8 {
                    dst: hi,
                    addr: self.global_sym(gid, off),
                });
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
        } else if !self.is_bound_32(index) {
            u32::from(self.possible_bits(index))
                .checked_mul(u32::from(elem_size))
                .and_then(|off| u8::try_from(off).ok())
        } else {
            None
        };
        if let Some(max_off) = max_off_u8
            && let Some(out) =
                self.try_emit_page_aligned_index(base, index, is_u8_idx, elem_size, max_off, insts)?
        {
            return Some(out);
        }
        // #583: When the index is proven in `0..=1` and `elem_size >= 3`, select `base` vs
        // `base + elem_size` directly instead of multiplying by `elem_size`.
        let idx_is_01 =
            max_idx == Some(1) || (!self.is_bound_32(index) && self.possible_bits(index) <= 1);
        if elem_size >= 3 && idx_is_01 {
            let static_base = match self.vals.get(&base) {
                Some(ValBinding::GlobalAddr(gid, off)) => i16::try_from(elem_size)
                    .ok()
                    .and_then(|d| off.checked_add(d))
                    .map(|off1| (self.global_sym(*gid, *off), self.global_sym(*gid, off1))),
                Some(ValBinding::Const16(a)) => {
                    Some((SymExpr::Addr(*a), SymExpr::Addr(a.wrapping_add(elem_size))))
                }
                _ => None,
            };
            let static_frame = match self.vals.get(&base) {
                Some(ValBinding::FrameAddr(slot, off)) => i16::try_from(elem_size)
                    .ok()
                    .and_then(|d| off.checked_add(d))
                    .map(|off1| (*slot, *off, off1)),
                _ => None,
            };
            if let Some((sym0, sym1)) = static_base {
                let idx8 = self.materialize_index_lo8(index, is_u8_idx, insts)?;
                let a = self.emit_mov8_to(idx8, RegClass::Acc8, insts);
                let out = self.vmir.new_vreg(RegClass::Any16);
                insts.push(VmirInst::Const16 {
                    dst: out,
                    val: sym0,
                });
                push_alu_flags(insts, AluOp8::Or, a, VOp8::VReg(a));
                let (one_bb, done_bb) = (self.alloc_vbid(), self.alloc_vbid());
                self.sp_branch(insts, Cond::Z, done_bb, one_bb, one_bb);
                insts.push(VmirInst::Const16 {
                    dst: out,
                    val: sym1,
                });
                self.split_cur_block(insts, VmirTerm::Jump(done_bb), done_bb);
                return Some(out);
            }
            if let Some((slot, off0, off1)) = static_frame {
                let idx8 = self.materialize_index_lo8(index, is_u8_idx, insts)?;
                let a = self.emit_mov8_to(idx8, RegClass::Acc8, insts);
                let out = self.vmir.new_vreg(RegClass::Any16);
                insts.push(VmirInst::FrameAddr {
                    dst: out,
                    slot,
                    offset: off0,
                });
                push_alu_flags(insts, AluOp8::Or, a, VOp8::VReg(a));
                let (one_bb, done_bb) = (self.alloc_vbid(), self.alloc_vbid());
                self.sp_branch(insts, Cond::Z, done_bb, one_bb, one_bb);
                insts.push(VmirInst::FrameAddr {
                    dst: out,
                    slot,
                    offset: off1,
                });
                self.split_cur_block(insts, VmirTerm::Jump(done_bb), done_bb);
                return Some(out);
            }
            if !elem_size.is_power_of_two() {
                let base_v = self.materialize_vreg(base, insts)?;
                let idx8 = self.materialize_index_lo8(index, is_u8_idx, insts)?;
                let a = self.emit_mov8_to(idx8, RegClass::Acc8, insts);
                let out = self.sp_mov16(RegClass::Ptr16, base_v, insts);
                push_alu_flags(insts, AluOp8::Or, a, VOp8::VReg(a));
                let (one_bb, done_bb) = (self.alloc_vbid(), self.alloc_vbid());
                self.sp_branch(insts, Cond::Z, done_bb, one_bb, one_bb);
                if elem_size <= 3 {
                    for _ in 0..elem_size {
                        insts.push(VmirInst::Inc16 { dst: out, src: out });
                    }
                } else {
                    let step = self.sp_const16(RegClass::BcDe16, elem_size, insts);
                    insts.push(VmirInst::Add16 {
                        dst: out,
                        lhs: out,
                        rhs: step,
                    });
                }
                self.split_cur_block(insts, VmirTerm::Jump(done_bb), done_bb);
                return Some(out);
            }
        }
        // `(p + off) + zext(i * size)` adds the offset in `A` while the byte sum cannot wrap.
        if let Some(max_off) = max_off_u8
            && let Some(&ValBinding::IndexedPtr(vb, off)) = self.vals.get(&base)
            && off > 0
            && max_off.checked_add(off as u8).is_some()
            && elem_size.is_power_of_two()
        {
            let idx8 = self.materialize_index_lo8(index, is_u8_idx, insts)?;
            let scaled = self.emit_mul_u8_const(idx8, elem_size as u8, insts);
            let a = self.emit_mov8_to(scaled, RegClass::Acc8, insts);
            let sum = self.emit_alu8_acc(AluOp8::Add, a, VOp8::Imm(off as u8), insts);
            let lo = self.emit_mov8_to(sum, RegClass::Any8, insts);
            let hi = self.sp_const8(RegClass::Any8, 0, insts);
            let idx16 = self.vmir.new_vreg(RegClass::Gpr16);
            insts.push(VmirInst::PairJoin { dst: idx16, hi, lo });
            let out = self.sp_mov16(RegClass::Ptr16, idx16, insts);
            let rhs = self.sp_mov16(RegClass::BcDe16, vb, insts);
            insts.push(VmirInst::Add16 {
                dst: out,
                lhs: out,
                rhs,
            });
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

        let out = self.vmir.new_vreg(RegClass::Any16);
        if self.shared_muls.contains(&elem_size) {
            insts.push(VmirInst::Call {
                target: format!("__aun_mul_hl_{elem_size}"),
                args: vec![(idx16, R_HL)],
                rets: vec![(out, R_HL)],
                clobbers: RegMask::HL.union(RegMask::DE),
                caller_save: RegMask::NONE,
            });
            return Some(out);
        }
        let k_v = self.sp_const16(RegClass::Any16, elem_size, insts);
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
}
