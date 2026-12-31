//! Arithmetic, shift, cast, comparison, and fixed-point lowering for Motorola 68000.

use super::{Codegen, regalloc, sz_suf};
use crate::layout::type_size;
use aun_ir::codegen_util::is_signed_ty;
use aun_ir::{
    BasicBlock, IntType, IrBinOp, IrInst, IrProgram, IrType, IrUnOp, SlotId, Terminator, ValueId,
};
use std::collections::{HashMap, HashSet};
use std::fmt::Write;

/// Bit instructions on memory always operate on a single byte, while
/// register operands use all 32 bits.
pub(super) fn single_bit_update(op: IrBinOp, c: u32, sz: u16) -> Option<(&'static str, u32)> {
    let mask = u32::MAX >> (32 - sz * 8);
    let (mn, bits) = match op {
        IrBinOp::BitOr => ("bset", c),
        IrBinOp::BitAnd => ("bclr", !c),
        IrBinOp::BitXor => ("bchg", c),
        _ => return None,
    };
    let bits = bits & mask;
    bits.is_power_of_two().then(|| (mn, bits.trailing_zeros()))
}

fn emit_logic_imm(out: &mut String, op: IrBinOp, c: u32, sz: u16, acc: &str) {
    if sz == 4
        && let Some((mn, bit)) = single_bit_update(op, c, sz)
    {
        let _ = writeln!(out, "    {mn} #{bit}, {acc}");
    } else {
        let mn = match op {
            IrBinOp::BitOr => "ori",
            IrBinOp::BitAnd => "andi",
            IrBinOp::BitXor => "eori",
            _ => unreachable!(),
        };
        let _ = writeln!(out, "    {mn}.{} #${c:08X}, {acc}", sz_suf(sz));
    }
}

/// Flips a relational comparison operator when commuting `(lhs, rhs) -> (rhs, lhs)`.
fn flip_cmp_op(op: IrBinOp) -> IrBinOp {
    match op {
        IrBinOp::Lt => IrBinOp::Gt,
        IrBinOp::Le => IrBinOp::Ge,
        IrBinOp::Gt => IrBinOp::Lt,
        IrBinOp::Ge => IrBinOp::Le,
        other => other,
    }
}

/// Fused comparison (optionally folding a preceding single-use non-volatile `LoadPtr` as direct
/// memory `<ea>`) feeding `Terminator::Branch` (#1011).
#[derive(Debug, Clone, Copy)]
pub(super) struct FusedCmpBranch {
    pub(super) absorbed: usize,
    pub(super) op: IrBinOp,
    pub(super) signed: bool,
    pub(super) lhs: ValueId,
    pub(super) rhs: ValueId,
    /// If `Some((v_ld, addr, sz))`, `v_ld` (either `lhs` or `rhs`) is an absorbed `LoadPtr`.
    pub(super) folded_load: Option<(ValueId, ValueId, u16)>,
}

pub(super) fn detect_fused_cmp_branch(
    program: &IrProgram,
    bb: &BasicBlock,
    total_uses: &HashMap<ValueId, usize>,
    cross_bb_vals: &HashSet<ValueId>,
    addr_needed_vals: &HashSet<ValueId>,
    elided_consts: &HashSet<ValueId>,
    even_ptrs: &HashSet<ValueId>,
) -> Option<FusedCmpBranch> {
    let (op, ty, lhs, rhs) = aun_ir::regalloc::detect_fused_cmp_branch(bb, total_uses)?;
    let n = bb.insts.len();
    let cmp_idx = n - 1;
    let signed = is_signed_ty(ty);
    let is_elided_const = |inst: &IrInst| {
        matches!(
            inst,
            IrInst::ConstInt { dst, .. } | IrInst::ConstBool { dst, .. }
                if elided_consts.contains(dst)
        )
    };
    let mut prev = cmp_idx;
    let mut folded_load = None;
    let mut first_absorbed = cmp_idx;
    while prev > 0 {
        prev -= 1;
        if is_elided_const(&bb.insts[prev]) {
            continue;
        }
        if let IrInst::LoadPtr {
            dst: ld_dst,
            addr,
            ty: ld_ty,
            volatile: false,
        } = &bb.insts[prev]
            && ((*ld_dst == lhs) ^ (*ld_dst == rhs))
            && total_uses.get(ld_dst).copied().unwrap_or(0) == 1
            && !cross_bb_vals.contains(ld_dst)
            && !addr_needed_vals.contains(ld_dst)
        {
            let sz = type_size(program, ld_ty);
            if matches!(sz, 1 | 2 | 4) && (sz == 1 || even_ptrs.contains(addr)) {
                first_absorbed = prev;
                folded_load = Some((*ld_dst, *addr, sz));
            }
        }
        break;
    }
    Some(FusedCmpBranch {
        absorbed: n - first_absorbed,
        op,
        signed,
        lhs,
        rhs,
        folded_load,
    })
}

/// Destination of one half (quotient or remainder) of a fused 68000 `divu.w`/`divs.w` (#1011).
#[derive(Debug, Clone, Copy)]
pub(super) enum DivRemTarget {
    Val(ValueId),
    Slot(SlotId),
}

/// Single fused 68000 `divu.w`/`divs.w` emitting both quotient and remainder (#1011).
#[derive(Debug, Clone, Copy)]
pub(super) struct FusedDivRem {
    pub(super) lhs: ValueId,
    pub(super) lhs_sz: u16,
    pub(super) rhs: ValueId,
    pub(super) rhs_sz: u16,
    pub(super) signed: bool,
    pub(super) q_target: DivRemTarget,
    pub(super) q_sz: u16,
    pub(super) r_target: DivRemTarget,
    pub(super) r_sz: u16,
}

/// Per-block `Div`+`Rem` CSE plan mapping the first instruction index to a `FusedDivRem`
/// and listing absorbed partner/store/dead-cast indices to skip during emission (#1011).
#[derive(Debug, Default)]
pub(super) struct DivRemPlan {
    pub(super) fused_at: HashMap<usize, FusedDivRem>,
    pub(super) skip_insts: HashSet<usize>,
    /// Indices participating in any fused pair (so `try_emit_load_into_binop` does not steal them).
    pub(super) claimed: HashSet<usize>,
}

#[derive(Debug, Clone, Copy)]
enum TargetStorage {
    Reg(&'static str),
    Bss(u32, u16),
}

impl TargetStorage {
    fn overlaps(self, other: Self) -> bool {
        match (self, other) {
            (Self::Reg(a), Self::Reg(b)) => a == b,
            (Self::Bss(a, asz), Self::Bss(b, bsz)) => {
                a < b + u32::from(bsz) && b < a + u32::from(asz)
            }
            _ => false,
        }
    }
}

fn div_uses_hw_word(
    fn_consts: &HashMap<ValueId, (u64, u16)>,
    rhs: ValueId,
    sz: u16,
    signed: bool,
) -> bool {
    if !matches!(sz, 1 | 2) {
        return false;
    }
    let Some(&(rc, _)) = fn_consts.get(&rhs) else {
        return true;
    };
    if !signed {
        let d = match sz {
            1 => (rc & 0xFF) as u32,
            _ => (rc & 0xFFFF) as u32,
        };
        d > 1 && !d.is_power_of_two()
    } else {
        let d: i32 = match sz {
            1 => i32::from(rc as u8 as i8),
            _ => i32::from(rc as u16 as i16),
        };
        if d == 0 || d == 1 || d == -1 || d == i32::MIN {
            return false;
        }
        !d.unsigned_abs().is_power_of_two()
    }
}

fn const_word_val(
    fn_consts: &HashMap<ValueId, (u64, u16)>,
    v: ValueId,
    sz: u16,
    signed: bool,
) -> Option<i32> {
    let &(rc, _) = fn_consts.get(&v)?;
    Some(match (sz, signed) {
        (1, false) => (rc & 0xFF) as i32,
        (1, true) => i32::from(rc as u8 as i8),
        (2, false) => (rc & 0xFFFF) as i32,
        (2, true) => i32::from(rc as u16 as i16),
        _ => return None,
    })
}

fn value_proven_u8_in_bb(
    program: &IrProgram,
    bb: &BasicBlock,
    upto: usize,
    fn_consts: &HashMap<ValueId, (u64, u16)>,
    v: ValueId,
) -> bool {
    for inst in bb.insts.iter().take(upto) {
        if inst.dst() != Some(v) {
            continue;
        }
        return match inst {
            IrInst::ConstInt { val, .. } => (*val & 0xFFFF) <= 0xFF,
            IrInst::Cast { from_ty, .. } => {
                type_size(program, from_ty) == 1 && !is_signed_ty(from_ty)
            }
            IrInst::BinOp {
                op: IrBinOp::BitAnd,
                lhs,
                rhs,
                ..
            } => {
                fn_consts
                    .get(lhs)
                    .is_some_and(|&(c, _)| (c & 0xFFFF) <= 0xFF)
                    || fn_consts
                        .get(rhs)
                        .is_some_and(|&(c, _)| (c & 0xFFFF) <= 0xFF)
            }
            IrInst::BinOp {
                op: IrBinOp::Shr,
                rhs,
                ty,
                ..
            } => {
                !is_signed_ty(ty)
                    && type_size(program, ty) == 2
                    && fn_consts.get(rhs).is_some_and(|&(c, _)| c >= 8)
            }
            IrInst::BinOp {
                op: IrBinOp::Rem,
                rhs,
                ty,
                ..
            } => {
                !is_signed_ty(ty)
                    && fn_consts
                        .get(rhs)
                        .is_some_and(|&(c, _)| (1..=256).contains(&(c & 0xFFFF)))
            }
            _ => false,
        };
    }
    false
}

fn value_proven_i8_in_bb(program: &IrProgram, bb: &BasicBlock, upto: usize, v: ValueId) -> bool {
    for inst in bb.insts.iter().take(upto) {
        if inst.dst() == Some(v) {
            return matches!(
                inst,
                IrInst::Cast { from_ty, .. }
                    if type_size(program, from_ty) == 1 && is_signed_ty(from_ty)
            );
        }
    }
    false
}

fn inst_safe_to_hoist_div_rem_across(inst: &IrInst, check_bounds: bool) -> bool {
    match inst {
        IrInst::Call { .. }
        | IrInst::CallIndirect { .. }
        | IrInst::ExternCall { .. }
        | IrInst::StateDispatch { .. }
        | IrInst::StateTransition { .. }
        | IrInst::InlineAsm(_)
        | IrInst::Assert { .. }
        | IrInst::Check { .. }
        | IrInst::Panic { .. }
        | IrInst::PoolAlloc { .. }
        | IrInst::PoolFree { .. }
        | IrInst::PoolElemAddr { .. }
        | IrInst::QueuePush { .. }
        | IrInst::QueuePop { .. }
        | IrInst::MemCopy { .. }
        | IrInst::MemSet { .. }
        | IrInst::MemFill { .. }
        | IrInst::DelayCycles { .. }
        | IrInst::CriticalEnter
        | IrInst::CriticalExit => false,
        IrInst::IndexAddr { len, .. } => !(check_bounds && *len > 0),
        IrInst::BinOp {
            op: IrBinOp::Div | IrBinOp::Rem,
            ..
        } => false,
        _ => true,
    }
}

/// Fused single-bit test feeding `Terminator::Branch` lowered directly to `tst.{b,w,l}` + `bmi`/`bpl`
/// (sign bit) or `btst #k, <ea>` + `bne`/`beq` (#1001).
#[derive(Debug, Clone, Copy)]
pub(super) struct FusedBitBranch {
    /// Trailing instructions in `bb` absorbed (starting from the earliest absorbed instruction).
    pub(super) absorbed: usize,
    pub(super) val: ValueId,
    pub(super) load_addr: Option<ValueId>,
    pub(super) sz: u16,
    pub(super) bit: u8,
    pub(super) branch_if_set: bool,
}

pub(super) fn detect_fused_bit_branch(
    program: &IrProgram,
    bb: &BasicBlock,
    total_uses: &HashMap<ValueId, usize>,
    fn_consts: &HashMap<ValueId, (u64, u16)>,
    elided_consts: &HashSet<ValueId>,
) -> Option<FusedBitBranch> {
    let Terminator::Branch { cond, .. } = bb.term else {
        return None;
    };
    if total_uses.get(&cond).copied().unwrap_or(0) != 1 || bb.insts.len() < 2 {
        return None;
    }
    let is_elided_const = |inst: &IrInst| matches!(inst, IrInst::ConstInt { dst, .. } | IrInst::ConstBool { dst, .. } if elided_consts.contains(dst));
    let prev_non_const = |mut idx: usize| -> Option<usize> {
        while idx > 0 {
            idx -= 1;
            if !is_elided_const(&bb.insts[idx]) {
                return Some(idx);
            }
        }
        None
    };

    let n = bb.insts.len();
    let cmp_idx = prev_non_const(n)?;
    let IrInst::BinOp {
        dst: cmp_dst,
        op: cmp_op @ (IrBinOp::Eq | IrBinOp::Ne),
        lhs: cmp_lhs,
        rhs: cmp_rhs,
        ty: cmp_ty,
        ..
    } = &bb.insts[cmp_idx]
    else {
        return None;
    };
    if *cmp_dst != cond {
        return None;
    }
    let sz = type_size(program, cmp_ty);
    if !matches!(sz, 1 | 2 | 4) {
        return None;
    }
    let and_idx = prev_non_const(cmp_idx)?;
    let IrInst::BinOp {
        dst: and_dst,
        op: IrBinOp::BitAnd,
        lhs: a_lhs,
        rhs: a_rhs,
        ty: a_ty,
        ..
    } = &bb.insts[and_idx]
    else {
        return None;
    };
    if total_uses.get(and_dst).copied().unwrap_or(0) != 1 || type_size(program, a_ty) != sz {
        return None;
    }
    let cmp_c = if *cmp_lhs == *and_dst {
        fn_consts.get(cmp_rhs).map(|&(c, _)| c)?
    } else if *cmp_rhs == *and_dst {
        fn_consts.get(cmp_lhs).map(|&(c, _)| c)?
    } else {
        return None;
    };
    let (val, raw_mask) = if let Some(&(m, _)) = fn_consts.get(a_rhs) {
        (*a_lhs, m)
    } else if let Some(&(m, _)) = fn_consts.get(a_lhs) {
        (*a_rhs, m)
    } else {
        return None;
    };
    let width_mask = match sz {
        1 => 0xFFu32,
        2 => 0xFFFFu32,
        _ => 0xFFFF_FFFFu32,
    };
    let mask = (raw_mask as u32) & width_mask;
    if !mask.is_power_of_two() {
        return None;
    }
    let bit = mask.trailing_zeros() as u8;
    let cmp_v = (cmp_c as u32) & width_mask;
    let branch_if_set = if cmp_v == 0 {
        *cmp_op == IrBinOp::Ne
    } else if cmp_v == mask {
        *cmp_op == IrBinOp::Eq
    } else {
        return None;
    };

    let mut first_absorbed = and_idx;
    let mut load_addr = None;
    if sz == 1
        && total_uses.get(&val).copied().unwrap_or(0) == 1
        && let Some(ld_idx) = prev_non_const(and_idx)
        && let IrInst::LoadPtr {
            dst: ld_dst,
            addr,
            ty: ld_ty,
            // Memory BTST and TST.B perform exactly one byte read at this point.
            ..
        } = &bb.insts[ld_idx]
        && *ld_dst == val
        && type_size(program, ld_ty) == 1
    {
        first_absorbed = ld_idx;
        load_addr = Some(*addr);
    }

    Some(FusedBitBranch {
        absorbed: n - first_absorbed,
        val,
        load_addr,
        sz,
        bit,
        branch_if_set,
    })
}

impl Codegen<'_> {
    /// Returns `true` if `addr` (or its folded `FieldAddr` / `IndexAddr` operands) resides in
    /// register `reg`.
    fn ptr_addr_uses_reg(&self, addr: ValueId, reg: &str) -> bool {
        if let Some(&fia) = self.cur_folded_index_addrs.get(&addr) {
            if self.val_reg(fia.base) == Some(reg) || self.val_reg(fia.index) == Some(reg) {
                return true;
            }
            if let Some(&slot) = self.fn_imm_ref_slots.get(&fia.base)
                && self.cur_slot_regs.get(&slot).copied() == Some(reg)
            {
                return true;
            }
            return false;
        }
        if let Some(&(base, _)) = self.cur_folded_fields.get(&addr) {
            if self.val_reg(base) == Some(reg) {
                return true;
            }
            if let Some(&slot) = self.fn_imm_ref_slots.get(&base)
                && self.cur_slot_regs.get(&slot).copied() == Some(reg)
            {
                return true;
            }
            return false;
        }
        self.val_reg(addr) == Some(reg)
    }

    /// Formats a direct 68000 word `<ea>` for `mulu.w`/`muls.w`/`divu.w`/`divs.w` (immediate,
    /// `dN`, or even `d16(a5)`), falling back to loading `rhs` into `d1` when widening or
    /// unaligned `.bss` access is required (#1011).
    fn resolve_word_mul_div_rhs(
        &mut self,
        fid: u32,
        rhs: ValueId,
        sz: u16,
        signed: bool,
    ) -> String {
        if let Some(&(rc, _)) = self.fn_consts.get(&rhs) {
            let imm16 = match (sz, signed) {
                (1, false) => (rc & 0xFF) as u16,
                (1, true) => (rc as u8 as i8 as i16) as u16,
                _ => (rc & 0xFFFF) as u16,
            };
            if !signed && imm16 <= 255 {
                return format!("#{imm16}");
            }
            return format!("#${imm16:04X}");
        }
        if let Some(rr) = self.val_reg(rhs)
            && !rr.starts_with('a')
            && rr != "d0"
        {
            if sz == 2 || (!signed && self.zext_reg_bits.get(&rhs).is_some_and(|&zb| zb <= 8)) {
                return rr.to_string();
            }
        } else if sz == 2
            && self.val_reg(rhs).is_none()
            && !self.fn_remat_addrs.contains_key(&rhs)
            && !self.cur_folded_fields.contains_key(&rhs)
            && (self.val_addr(fid, rhs) & 1) == 0
        {
            return self.fmt_bss_ea(self.val_addr(fid, rhs));
        }
        self.emit_load_val_reg("d1", fid, rhs, sz, signed);
        "d1".to_string()
    }

    /// Loads the 16-bit lhs of `mulu.w`/`muls.w` into `d0` without redundant upper-word
    /// zero/sign-extension since 68000 `MULU.W`/`MULS.W` reads only `d0.w` (#1011).
    fn emit_load_word_mul_lhs(&mut self, fid: u32, lhs: ValueId, signed: bool) {
        if self.fn_consts.contains_key(&lhs)
            || self.fn_remat_addrs.contains_key(&lhs)
            || self.cur_folded_fields.contains_key(&lhs)
        {
            self.emit_load_val_reg("d0", fid, lhs, 2, signed);
            return;
        }
        if let Some(lr) = self.val_reg(lhs) {
            if lr != "d0" {
                let _ = writeln!(self.asm, "    move.w {lr}, d0");
            }
            return;
        }
        if (self.val_addr(fid, lhs) & 1) == 0 {
            let l_ea = self.fmt_bss_ea(self.val_addr(fid, lhs));
            let _ = writeln!(self.asm, "    move.w {l_ea}, d0");
            return;
        }
        self.emit_load_val_reg("d0", fid, lhs, 2, signed);
    }

    /// Emits a fused comparison branch (handling folded `LoadPtr` memory `<ea>`, `(const, var)`
    /// commuting, and `(mem, dN)` register-dest commuting) (#1011). Returns `(br_true, br_false)`.
    pub(super) fn emit_fused_cmp_branch(
        &mut self,
        fid: u32,
        fc: FusedCmpBranch,
    ) -> (&'static str, &'static str) {
        let mut op = fc.op;
        let signed = fc.signed;
        if let Some((v_ld, addr, sz)) = fc.folded_load {
            let csf = sz_suf(sz);
            let other = if fc.lhs == v_ld { fc.rhs } else { fc.lhs };
            if let Some(&(c, _)) = self.fn_consts.get(&other) {
                if fc.rhs == v_ld {
                    op = flip_cmp_op(op);
                }
                let mem_ea = self.resolve_ptr_ea(fid, addr, "a0", "d0");
                let c_masked = (c as u32)
                    & match sz {
                        1 => 0xFF,
                        2 => 0xFFFF,
                        _ => 0xFFFF_FFFF,
                    };
                if c_masked == 0 {
                    let _ = writeln!(self.asm, "    tst.{csf} {mem_ea}");
                } else {
                    let _ = writeln!(self.asm, "    cmpi.{csf} #${c_masked:08X}, {mem_ea}");
                }
            } else {
                // `cmp.{csf} <mem_ea>, dN` computes `dN - mem_ea`, so orient `other op v_ld`.
                if fc.lhs == v_ld {
                    op = flip_cmp_op(op);
                }
                let l_reg = if let Some(r) = self.val_reg(other)
                    && !r.starts_with('a')
                {
                    r
                } else {
                    let o_ea = self.val_ea(fid, other);
                    let _ = writeln!(self.asm, "    move.{csf} {o_ea}, d0");
                    "d0"
                };
                let mem_ea = self.resolve_ptr_ea(fid, addr, "a0", "d1");
                let _ = writeln!(self.asm, "    cmp.{csf} {mem_ea}, {l_reg}");
            }
        } else {
            let (mut lhs, mut rhs) = (fc.lhs, fc.rhs);
            if !self.fn_consts.contains_key(&rhs)
                && (self.fn_consts.contains_key(&lhs)
                    || (self.val_reg(lhs).is_none_or(|r| r.starts_with('a'))
                        && self.val_reg(rhs).is_some_and(|r| !r.starts_with('a'))))
            {
                std::mem::swap(&mut lhs, &mut rhs);
                op = flip_cmp_op(op);
            }
            let l_sz = self.val_size(fid, lhs);
            let csf = sz_suf(l_sz);
            let l_areg = self
                .addr_in_areg(lhs)
                .filter(|_| l_sz == 4 && !self.fn_consts.contains_key(&rhs));
            let l_reg = if let Some(r) = self.val_reg(lhs)
                && !r.starts_with('a')
            {
                r
            } else if let Some(r) = l_areg {
                r
            } else {
                let l_ea = self.val_ea(fid, lhs);
                let _ = writeln!(self.asm, "    move.{csf} {l_ea}, d0");
                "d0"
            };
            if l_areg.is_some() {
                let r_ea = self.val_ea(fid, rhs);
                let _ = writeln!(self.asm, "    cmpa.l {r_ea}, {l_reg}");
            } else if let Some(&(rc, _)) = self.fn_consts.get(&rhs) {
                let rc_masked = (rc as u32)
                    & match l_sz {
                        1 => 0xFF,
                        2 => 0xFFFF,
                        _ => 0xFFFF_FFFF,
                    };
                if rc_masked == 0 {
                    let _ = writeln!(self.asm, "    tst.{csf} {l_reg}");
                } else {
                    let _ = writeln!(self.asm, "    cmpi.{csf} #${rc_masked:08X}, {l_reg}");
                }
            } else {
                let r_ea = self.val_ea(fid, rhs);
                let _ = writeln!(self.asm, "    cmp.{csf} {r_ea}, {l_reg}");
            }
        }
        match (op, signed) {
            (IrBinOp::Eq, _) => ("beq", "bne"),
            (IrBinOp::Ne, _) => ("bne", "beq"),
            (IrBinOp::Lt, false) => ("bcs", "bcc"),
            (IrBinOp::Le, false) => ("bls", "bhi"),
            (IrBinOp::Gt, false) => ("bhi", "bls"),
            (IrBinOp::Ge, false) => ("bcc", "bcs"),
            (IrBinOp::Lt, true) => ("blt", "bge"),
            (IrBinOp::Le, true) => ("ble", "bgt"),
            (IrBinOp::Gt, true) => ("bgt", "ble"),
            (IrBinOp::Ge, true) => ("bge", "blt"),
            _ => unreachable!(),
        }
    }

    /// Scans `bb.insts[0..emit_end]` once to fuse same-block `(Div, Rem)` / `(Rem, Div)` pairs
    /// on 1/2-byte non-Fixed integers (including VRP-narrowed `u8`/`u16` pairs where the wide
    /// dividend is proven `<= 255`) into a single 68000 `divu.w`/`divs.w` + `swap d0` (#1011).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn plan_bb_div_rem(
        &self,
        fid: u32,
        bb: &BasicBlock,
        emit_end: usize,
        total_uses: &HashMap<ValueId, usize>,
        cross_bb_vals: &HashSet<ValueId>,
        addr_needed_vals: &HashSet<ValueId>,
        escaped_locals: &[bool],
    ) -> DivRemPlan {
        let mut plan = DivRemPlan::default();
        let insts = &bb.insts[..emit_end];
        let mut div_rem_idxs: Vec<usize> = Vec::new();
        let mut def_pos: HashMap<ValueId, usize> = HashMap::new();
        let mut cast_info: HashMap<ValueId, (usize, ValueId, u16, u16)> = HashMap::new();
        let mut load_slot_of: HashMap<ValueId, SlotId> = HashMap::new();

        for (idx, inst) in insts.iter().enumerate() {
            if let Some(d) = inst.dst() {
                def_pos.insert(d, idx);
            }
            match inst {
                IrInst::Cast {
                    dst,
                    val,
                    from_ty,
                    to_ty,
                } => {
                    let fsz = type_size(self.program, from_ty);
                    let tsz = type_size(self.program, to_ty);
                    cast_info.insert(*dst, (idx, *val, fsz, tsz));
                }
                IrInst::LoadLocal { dst, slot, .. } => {
                    load_slot_of.insert(*dst, *slot);
                }
                IrInst::BinOp {
                    op: IrBinOp::Div | IrBinOp::Rem,
                    rhs,
                    ty,
                    ..
                } => {
                    let sz = type_size(self.program, ty);
                    let has_frac = matches!(ty, IrType::Fixed { frac_bits, .. } if *frac_bits > 0);
                    if !has_frac && div_uses_hw_word(&self.fn_consts, *rhs, sz, is_signed_ty(ty)) {
                        div_rem_idxs.push(idx);
                    }
                }
                _ => {}
            }
        }
        if div_rem_idxs.len() < 2 {
            return plan;
        }

        let next_non_elided = |mut idx: usize| -> Option<usize> {
            while idx < emit_end && self.is_elided_inst(&insts[idx]) {
                idx += 1;
            }
            (idx < emit_end).then_some(idx)
        };

        let storage_of = |target: DivRemTarget, sz: u16| -> TargetStorage {
            match target {
                DivRemTarget::Slot(s) => {
                    if let Some(&r) = self.cur_slot_regs.get(&s) {
                        TargetStorage::Reg(r)
                    } else {
                        TargetStorage::Bss(self.slot_addr(fid, s), sz)
                    }
                }
                DivRemTarget::Val(v) => {
                    if let Some(r) = self.dst_reg(v) {
                        TargetStorage::Reg(r)
                    } else {
                        TargetStorage::Bss(self.val_addr(fid, v), sz)
                    }
                }
            }
        };

        let try_store_slot = |op_idx: usize, dst: ValueId, sz: u16| -> Option<(usize, SlotId)> {
            let st_idx = next_non_elided(op_idx + 1)?;
            if let IrInst::StoreLocal { slot, val, ty } = &insts[st_idx]
                && *val == dst
                && type_size(self.program, ty) == sz
                && total_uses.get(&dst).copied().unwrap_or(0) == 1
                && !cross_bb_vals.contains(&dst)
                && !escaped_locals.get(*slot as usize).copied().unwrap_or(true)
                && !self
                    .cur_slot_regs
                    .get(slot)
                    .is_some_and(|r| r.starts_with('a'))
            {
                Some((st_idx, *slot))
            } else {
                None
            }
        };

        let inst_conflicts_with = |inst: &IrInst,
                                   target: DivRemTarget,
                                   st: TargetStorage|
         -> bool {
            if let DivRemTarget::Slot(s2) = target {
                match inst {
                    IrInst::LoadLocal { slot, .. } | IrInst::StoreLocal { slot, .. }
                        if *slot == s2 =>
                    {
                        return true;
                    }
                    IrInst::StorePtr { .. } => return true,
                    _ => {}
                }
                let mut reads_s2 = false;
                inst.for_each_use(|u| {
                    if load_slot_of.get(&u) == Some(&s2) {
                        reads_s2 = true;
                    }
                });
                if reads_s2 {
                    return true;
                }
            }
            match st {
                TargetStorage::Reg(r2) => {
                    if r2 == "d2" && regalloc::inst_clobbers_d2(self.program, inst) {
                        return true;
                    }
                    if let Some(d) = inst.dst()
                        && self.dst_reg(d) == Some(r2)
                    {
                        return true;
                    }
                    match inst {
                        IrInst::LoadLocal { slot, .. } | IrInst::StoreLocal { slot, .. }
                            if self.cur_slot_regs.get(slot).copied() == Some(r2) =>
                        {
                            return true;
                        }
                        _ => {}
                    }
                    let mut uses_r2 = false;
                    inst.for_each_use(|u| {
                        if self.fn_val_regs.get(&u).copied() == Some(r2)
                            || self.bb_dst_regs.get(&u).copied() == Some(r2)
                            || load_slot_of
                                .get(&u)
                                .and_then(|s| self.cur_slot_regs.get(s))
                                .copied()
                                == Some(r2)
                        {
                            uses_r2 = true;
                        }
                    });
                    uses_r2
                }
                TargetStorage::Bss(_, _) => {
                    if let Some(d) = inst.dst()
                        && self.dst_reg(d).is_none()
                        && !self.is_elided_inst(inst)
                        && !self.elided_consts.contains(&d)
                        && !self.cur_folded_fields.contains_key(&d)
                        && !self.fn_remat_addrs.contains_key(&d)
                    {
                        let ds = TargetStorage::Bss(self.val_addr(fid, d), self.val_size(fid, d));
                        if ds.overlaps(st) {
                            return true;
                        }
                    }
                    match inst {
                        IrInst::LoadLocal { slot, ty, .. }
                        | IrInst::StoreLocal { slot, ty, .. }
                            if !self.cur_slot_regs.contains_key(slot) =>
                        {
                            let ss = TargetStorage::Bss(
                                self.slot_addr(fid, *slot),
                                type_size(self.program, ty),
                            );
                            if ss.overlaps(st) {
                                return true;
                            }
                        }
                        _ => {}
                    }
                    let mut uses_overlap = false;
                    inst.for_each_use(|u| {
                        if !self.fn_consts.contains_key(&u)
                            && !self.fn_val_regs.contains_key(&u)
                            && !self.bb_dst_regs.contains_key(&u)
                            && !self.fn_remat_addrs.contains_key(&u)
                            && !self.cur_folded_fields.contains_key(&u)
                        {
                            let us =
                                TargetStorage::Bss(self.val_addr(fid, u), self.val_size(fid, u));
                            if us.overlaps(st) {
                                uses_overlap = true;
                            }
                        }
                    });
                    uses_overlap
                }
            }
        };

        for a_pos in 0..div_rem_idxs.len() {
            let i = div_rem_idxs[a_pos];
            if plan.claimed.contains(&i) {
                continue;
            }
            let IrInst::BinOp {
                dst: d1,
                op: op1,
                lhs: lhs1,
                rhs: rhs1,
                ty: ty1,
                ..
            } = &insts[i]
            else {
                continue;
            };
            let sz1 = type_size(self.program, ty1);
            let signed = is_signed_ty(ty1);

            for &j in &div_rem_idxs[a_pos + 1..] {
                if plan.claimed.contains(&j) {
                    continue;
                }
                let IrInst::BinOp {
                    dst: d2,
                    op: op2,
                    lhs: lhs2,
                    rhs: rhs2,
                    ty: ty2,
                    ..
                } = &insts[j]
                else {
                    continue;
                };
                if op1 == op2 || is_signed_ty(ty2) != signed {
                    continue;
                }
                let sz2 = type_size(self.program, ty2);

                // Match dividends (exact or VRP-narrowed u8/u16 or i8/i16 cast).
                let mut dead_cast: Option<usize> = None;
                let (chosen_lhs, chosen_lhs_sz) = if sz1 == sz2 && lhs1 == lhs2 {
                    (*lhs1, sz1)
                } else if sz1 == sz2
                    && let Some(&(_, s1, f1, t1)) = cast_info.get(lhs1)
                    && let Some(&(c2_idx, s2, f2, t2)) = cast_info.get(lhs2)
                    && s1 == s2
                    && f1 == f2
                    && t1 == t2
                {
                    if total_uses.get(lhs2).copied().unwrap_or(0) == 1
                        && !cross_bb_vals.contains(lhs2)
                        && !addr_needed_vals.contains(lhs2)
                    {
                        dead_cast = Some(c2_idx);
                    }
                    (*lhs1, sz1)
                } else if sz1 == 1
                    && sz2 == 2
                    && let Some(&(c_idx, src, 2, 1)) = cast_info.get(lhs1)
                    && src == *lhs2
                    && ((!signed
                        && value_proven_u8_in_bb(self.program, bb, i, &self.fn_consts, *lhs2))
                        || (signed && value_proven_i8_in_bb(self.program, bb, i, *lhs2)))
                {
                    if total_uses.get(lhs1).copied().unwrap_or(0) == 1
                        && !cross_bb_vals.contains(lhs1)
                        && !addr_needed_vals.contains(lhs1)
                    {
                        dead_cast = Some(c_idx);
                    }
                    (*lhs2, 2)
                } else if sz1 == 2
                    && sz2 == 1
                    && let Some(&(c_idx, src, 2, 1)) = cast_info.get(lhs2)
                    && src == *lhs1
                    && ((!signed
                        && value_proven_u8_in_bb(self.program, bb, i, &self.fn_consts, *lhs1))
                        || (signed && value_proven_i8_in_bb(self.program, bb, i, *lhs1)))
                {
                    if total_uses.get(lhs2).copied().unwrap_or(0) == 1
                        && !cross_bb_vals.contains(lhs2)
                        && !addr_needed_vals.contains(lhs2)
                    {
                        dead_cast = Some(c_idx);
                    }
                    (*lhs1, 2)
                } else {
                    continue;
                };

                // Match divisors (exact or equal integer constant across widths).
                let (chosen_rhs, chosen_rhs_sz) = if sz1 == sz2 && rhs1 == rhs2 {
                    (*rhs1, sz1)
                } else if let (Some(c1), Some(c2)) = (
                    const_word_val(&self.fn_consts, *rhs1, sz1, signed),
                    const_word_val(&self.fn_consts, *rhs2, sz2, signed),
                ) && c1 == c2
                {
                    if sz2 >= sz1 {
                        (*rhs2, sz2)
                    } else {
                        (*rhs1, sz1)
                    }
                } else {
                    continue;
                };

                // Both chosen operands must already be defined before `i`.
                if def_pos.get(&chosen_lhs).is_some_and(|&dp| dp >= i)
                    || def_pos.get(&chosen_rhs).is_some_and(|&dp| dp >= i)
                {
                    continue;
                }

                // Optionally fuse immediately following `StoreLocal`s for `d1` and `d2`.
                let st1_opt = try_store_slot(i, *d1, sz1).filter(|&(si, _)| si < j);
                let target1 =
                    st1_opt.map_or(DivRemTarget::Val(*d1), |(_, s)| DivRemTarget::Slot(s));
                let storage1 = storage_of(target1, sz1);

                let st2_cand = try_store_slot(j, *d2, sz2);
                let check_intervening = |t2: DivRemTarget, st2: TargetStorage| -> bool {
                    if storage1.overlaps(st2) {
                        return false;
                    }
                    for (k, k_inst) in insts.iter().enumerate().take(j).skip(i + 1) {
                        if Some(k) == st1_opt.map(|(si, _)| si)
                            || Some(k) == dead_cast
                            || self.is_elided_inst(k_inst)
                        {
                            continue;
                        }
                        if !inst_safe_to_hoist_div_rem_across(k_inst, self.opts.check_bounds) {
                            return false;
                        }
                        if inst_conflicts_with(k_inst, t2, st2) {
                            return false;
                        }
                    }
                    // Also forbid `j`'s own fused StoreLocal slot from being read at `j`? No,
                    // `j` is absorbed (its operands are `chosen_lhs`/`chosen_rhs` read at `i`).
                    true
                };

                let (st2_opt, target2) = if let Some((st2_idx, s2)) = st2_cand
                    && check_intervening(
                        DivRemTarget::Slot(s2),
                        storage_of(DivRemTarget::Slot(s2), sz2),
                    ) {
                    (Some((st2_idx, s2)), DivRemTarget::Slot(s2))
                } else {
                    let t2 = DivRemTarget::Val(*d2);
                    if !check_intervening(t2, storage_of(t2, sz2)) {
                        continue;
                    }
                    (None, t2)
                };

                let (q_target, q_sz, r_target, r_sz) = if *op1 == IrBinOp::Div {
                    (target1, sz1, target2, sz2)
                } else {
                    (target2, sz2, target1, sz1)
                };

                plan.fused_at.insert(
                    i,
                    FusedDivRem {
                        lhs: chosen_lhs,
                        lhs_sz: chosen_lhs_sz,
                        rhs: chosen_rhs,
                        rhs_sz: chosen_rhs_sz,
                        signed,
                        q_target,
                        q_sz,
                        r_target,
                        r_sz,
                    },
                );
                plan.claimed.insert(i);
                plan.claimed.insert(j);
                plan.skip_insts.insert(j);
                if let Some((si, _)) = st1_opt {
                    plan.skip_insts.insert(si);
                    plan.claimed.insert(si);
                }
                if let Some((si, _)) = st2_opt {
                    plan.skip_insts.insert(si);
                    plan.claimed.insert(si);
                }
                if let Some(ci) = dead_cast {
                    plan.skip_insts.insert(ci);
                    plan.claimed.insert(ci);
                }
                break;
            }
        }
        plan
    }

    /// Emits a fused 68000 `divu.w`/`divs.w` computing both quotient (low word of `d0`) and
    /// remainder (`swap d0` -> low word of `d0`) (#1011).
    pub(super) fn emit_fused_div_rem(&mut self, fid: u32, fused: FusedDivRem) {
        self.emit_load_val_reg("d0", fid, fused.lhs, fused.lhs_sz, fused.signed);
        let rhs_ea = self.resolve_word_mul_div_rhs(fid, fused.rhs, fused.rhs_sz, fused.signed);
        let mn = if fused.signed { "divs.w" } else { "divu.w" };
        let _ = writeln!(self.asm, "    {mn} {rhs_ea}, d0");
        self.emit_div_rem_store(fid, fused.q_target, fused.q_sz);
        let _ = writeln!(self.asm, "    swap d0");
        self.emit_div_rem_store(fid, fused.r_target, fused.r_sz);
    }

    fn emit_div_rem_store(&mut self, fid: u32, target: DivRemTarget, sz: u16) {
        match target {
            DivRemTarget::Slot(slot) => {
                if let Some(&r) = self.cur_slot_regs.get(&slot) {
                    let sf = sz_suf(sz);
                    let _ = writeln!(self.asm, "    move.{sf} d0, {r}");
                    self.bb_val_regs.retain(|_, &mut reg| reg != r);
                } else {
                    self.emit_store_reg("d0", self.slot_addr(fid, slot), sz);
                }
            }
            DivRemTarget::Val(dst) => {
                self.emit_store_val_from_reg("d0", fid, dst, sz);
                if let Some(&dst_r) = self.bb_dst_regs.get(&dst) {
                    self.bb_val_regs.retain(|_, &mut r| r != dst_r);
                    self.bb_val_regs.insert(dst, dst_r);
                }
            }
        }
    }

    /// Fuses a single-use non-volatile `LoadPtr` directly as a 68000 memory-source `<ea>` into
    /// an immediately following ALU (`Add`/`Sub`/`BitAnd`/`BitOr`/`BitXor`), 16-bit `Mul`/`Div`/
    /// `Rem`, or `Eq..Ge` comparison (plus optional `StoreLocal` into a slot register) (#1011).
    /// Returns number of instructions consumed (`0` if not applicable).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_emit_load_into_binop(
        &mut self,
        fid: u32,
        insts: &[IrInst],
        ii: usize,
        emit_end: usize,
        total_uses: &HashMap<ValueId, usize>,
        cross_bb_vals: &HashSet<ValueId>,
        addr_needed_vals: &HashSet<ValueId>,
        div_rem_claimed: &HashSet<usize>,
    ) -> usize {
        let IrInst::LoadPtr {
            dst: v_ld,
            addr,
            ty: ld_ty,
            volatile: false,
        } = &insts[ii]
        else {
            return 0;
        };
        let sz = type_size(self.program, ld_ty);
        if !matches!(sz, 1 | 2 | 4)
            || (sz > 1 && !self.fn_even_ptrs.contains(addr))
            || total_uses.get(v_ld).copied().unwrap_or(0) != 1
            || cross_bb_vals.contains(v_ld)
            || addr_needed_vals.contains(v_ld)
        {
            return 0;
        }
        let mut op_idx = ii + 1;
        while op_idx < emit_end && self.is_elided_inst(&insts[op_idx]) {
            op_idx += 1;
        }
        if op_idx >= emit_end || div_rem_claimed.contains(&op_idx) {
            return 0;
        }
        let IrInst::BinOp {
            dst: op_dst,
            op,
            lhs,
            rhs,
            ty: op_ty,
            ..
        } = &insts[op_idx]
        else {
            return 0;
        };
        if (*lhs == *v_ld) == (*rhs == *v_ld) {
            return 0;
        }
        let sf = sz_suf(sz);

        // 1. ALU ops (`Add`, `Sub`, `BitAnd`, `BitOr`, `BitXor` with const).
        if matches!(
            op,
            IrBinOp::Add | IrBinOp::Sub | IrBinOp::BitAnd | IrBinOp::BitOr | IrBinOp::BitXor
        ) && op_ty == ld_ty
        {
            let other = if *lhs == *v_ld { *rhs } else { *lhs };
            // Check optional immediately following `StoreLocal` into a callee-saved slot `dN`.
            let mut st_idx_opt = None;
            let mut st_slot_reg = None;
            let mut next_after_op = op_idx + 1;
            while next_after_op < emit_end && self.is_elided_inst(&insts[next_after_op]) {
                next_after_op += 1;
            }
            if next_after_op < emit_end
                && let IrInst::StoreLocal {
                    slot,
                    val,
                    ty: st_ty,
                } = &insts[next_after_op]
                && *val == *op_dst
                && type_size(self.program, st_ty) == sz
                && total_uses.get(op_dst).copied().unwrap_or(0) == 1
                && !cross_bb_vals.contains(op_dst)
                && let Some(&sr) = self.cur_slot_regs.get(slot)
                && !sr.starts_with('a')
            {
                st_idx_opt = Some(next_after_op);
                st_slot_reg = Some(sr);
            }
            let target_reg =
                st_slot_reg.or_else(|| self.dst_reg(*op_dst).filter(|r| !r.starts_with('a')));

            if let Some(&(rc, _)) = self.fn_consts.get(&other) {
                if *op == IrBinOp::Sub && *rhs == *v_ld {
                    return 0;
                }
                let mem_ea = self.resolve_ptr_ea(fid, *addr, "a0", "d1");
                let acc = target_reg.unwrap_or("d0");
                let _ = writeln!(self.asm, "    move.{sf} {mem_ea}, {acc}");
                let rc32 = rc as u32;
                match op {
                    IrBinOp::Add if (1..=8).contains(&rc32) => {
                        let _ = writeln!(self.asm, "    addq.{sf} #{rc32}, {acc}");
                    }
                    IrBinOp::Sub if (1..=8).contains(&rc32) => {
                        let _ = writeln!(self.asm, "    subq.{sf} #{rc32}, {acc}");
                    }
                    IrBinOp::Add => {
                        let _ = writeln!(self.asm, "    addi.{sf} #${rc32:08X}, {acc}");
                    }
                    IrBinOp::Sub => {
                        let _ = writeln!(self.asm, "    subi.{sf} #${rc32:08X}, {acc}");
                    }
                    IrBinOp::BitAnd => {
                        emit_logic_imm(&mut self.asm, IrBinOp::BitAnd, rc32, sz, acc);
                    }
                    IrBinOp::BitOr => {
                        emit_logic_imm(&mut self.asm, IrBinOp::BitOr, rc32, sz, acc);
                    }
                    IrBinOp::BitXor => {
                        emit_logic_imm(&mut self.asm, IrBinOp::BitXor, rc32, sz, acc);
                    }
                    _ => unreachable!(),
                }
                if target_reg.is_none() {
                    let d_ea = self.dst_ea(fid, *op_dst);
                    let _ = writeln!(self.asm, "    move.{sf} d0, {d_ea}");
                }
                if let Some(sr) = st_slot_reg {
                    self.bb_val_regs.retain(|_, &mut r| r != sr);
                    return st_idx_opt.unwrap() - ii + 1;
                }
                if let Some(&dst_r) = self.bb_dst_regs.get(op_dst) {
                    self.bb_val_regs.retain(|_, &mut r| r != dst_r);
                    self.bb_val_regs.insert(*op_dst, dst_r);
                }
                return op_idx - ii + 1;
            }

            // Non-constant `other`: 68000 supports `add`/`sub`/`and`/`or <ea>, dN` (not `eor`).
            if *op == IrBinOp::BitXor
                || (*op == IrBinOp::Sub && *lhs == *v_ld)
                || self.fn_remat_addrs.contains_key(&other)
                || self.cur_folded_fields.contains_key(&other)
                || self.val_reg(other).is_some_and(|r| r.starts_with('a'))
            {
                return 0;
            }
            let acc = match target_reg {
                Some(tr)
                    if self.val_reg(other) == Some(tr) || !self.ptr_addr_uses_reg(*addr, tr) =>
                {
                    tr
                }
                _ => "d0",
            };
            if self.val_reg(other) != Some(acc) {
                let o_ea = self.val_ea(fid, other);
                let _ = writeln!(self.asm, "    move.{sf} {o_ea}, {acc}");
            }
            let mem_ea = self.resolve_ptr_ea(fid, *addr, "a0", "d1");
            let mn = match op {
                IrBinOp::Add => "add",
                IrBinOp::Sub => "sub",
                IrBinOp::BitAnd => "and",
                _ => "or",
            };
            let _ = writeln!(self.asm, "    {mn}.{sf} {mem_ea}, {acc}");
            if let Some(tr) = target_reg {
                if acc != tr {
                    let _ = writeln!(self.asm, "    move.{sf} {acc}, {tr}");
                }
            } else {
                let d_ea = self.dst_ea(fid, *op_dst);
                let _ = writeln!(self.asm, "    move.{sf} {acc}, {d_ea}");
            }
            if let Some(sr) = st_slot_reg {
                self.bb_val_regs.retain(|_, &mut r| r != sr);
                return st_idx_opt.unwrap() - ii + 1;
            }
            if let Some(&dst_r) = self.bb_dst_regs.get(op_dst) {
                self.bb_val_regs.retain(|_, &mut r| r != dst_r);
                self.bb_val_regs.insert(*op_dst, dst_r);
            }
            return op_idx - ii + 1;
        }

        // 2. 16-bit non-Fixed `Mul`/`Div`/`Rem` with memory-source `<ea>` divisor/multiplier.
        if sz == 2
            && op_ty == ld_ty
            && !matches!(op_ty, IrType::Fixed { frac_bits, .. } if *frac_bits > 0)
            && matches!(
                op,
                IrBinOp::Mul | IrBinOp::MulFixedTrunc | IrBinOp::Div | IrBinOp::Rem
            )
            && (*rhs == *v_ld || matches!(op, IrBinOp::Mul | IrBinOp::MulFixedTrunc))
        {
            let other = if *lhs == *v_ld { *rhs } else { *lhs };
            let signed = is_signed_ty(op_ty);
            if matches!(op, IrBinOp::Mul | IrBinOp::MulFixedTrunc) {
                self.emit_load_word_mul_lhs(fid, other, signed);
            } else {
                self.emit_load_val_reg("d0", fid, other, 2, signed);
            }
            let mem_ea = self.resolve_ptr_ea(fid, *addr, "a0", "d1");
            let mn = match (op, signed) {
                (IrBinOp::Mul | IrBinOp::MulFixedTrunc, true) => "muls.w",
                (IrBinOp::Mul | IrBinOp::MulFixedTrunc, false) => "mulu.w",
                (_, true) => "divs.w",
                (_, false) => "divu.w",
            };
            let _ = writeln!(self.asm, "    {mn} {mem_ea}, d0");
            if *op == IrBinOp::Rem {
                let _ = writeln!(self.asm, "    swap d0");
            }
            self.emit_store_val_from_reg("d0", fid, *op_dst, 2);
            if let Some(&dst_r) = self.bb_dst_regs.get(op_dst) {
                self.bb_val_regs.retain(|_, &mut r| r != dst_r);
                self.bb_val_regs.insert(*op_dst, dst_r);
            }
            return op_idx - ii + 1;
        }

        // 3. Value-producing `Eq..Ge` (`Scc`) directly testing/comparing `<mem_ea>`.
        if matches!(
            op,
            IrBinOp::Eq | IrBinOp::Ne | IrBinOp::Lt | IrBinOp::Le | IrBinOp::Gt | IrBinOp::Ge
        ) {
            let signed = is_signed_ty(op_ty);
            let mut cmp_op = *op;
            let other = if *lhs == *v_ld { *rhs } else { *lhs };
            if let Some(&(c, _)) = self.fn_consts.get(&other) {
                if *rhs == *v_ld {
                    cmp_op = flip_cmp_op(cmp_op);
                }
                let mem_ea = self.resolve_ptr_ea(fid, *addr, "a0", "d0");
                let c_masked = (c as u32)
                    & match sz {
                        1 => 0xFF,
                        2 => 0xFFFF,
                        _ => 0xFFFF_FFFF,
                    };
                if c_masked == 0 {
                    let _ = writeln!(self.asm, "    tst.{sf} {mem_ea}");
                } else {
                    let _ = writeln!(self.asm, "    cmpi.{sf} #${c_masked:08X}, {mem_ea}");
                }
            } else {
                if *lhs == *v_ld {
                    cmp_op = flip_cmp_op(cmp_op);
                }
                let l_reg = if let Some(r) = self.val_reg(other)
                    && !r.starts_with('a')
                {
                    r
                } else {
                    let o_ea = self.val_ea(fid, other);
                    let _ = writeln!(self.asm, "    move.{sf} {o_ea}, d0");
                    "d0"
                };
                let mem_ea = self.resolve_ptr_ea(fid, *addr, "a0", "d1");
                let _ = writeln!(self.asm, "    cmp.{sf} {mem_ea}, {l_reg}");
            }
            let scc = match (cmp_op, signed) {
                (IrBinOp::Eq, _) => "seq",
                (IrBinOp::Ne, _) => "sne",
                (IrBinOp::Lt, false) => "scs",
                (IrBinOp::Le, false) => "sls",
                (IrBinOp::Gt, false) => "shi",
                (IrBinOp::Ge, false) => "scc",
                (IrBinOp::Lt, true) => "slt",
                (IrBinOp::Le, true) => "sle",
                (IrBinOp::Gt, true) => "sgt",
                (IrBinOp::Ge, true) => "sge",
                _ => unreachable!(),
            };
            let d_ea = self.dst_ea(fid, *op_dst);
            let _ = writeln!(
                self.asm,
                "    {scc} d0\n    neg.b d0\n    move.b d0, {d_ea}"
            );
            if let Some(&dst_r) = self.bb_dst_regs.get(op_dst) {
                self.bb_val_regs.retain(|_, &mut r| r != dst_r);
                self.bb_val_regs.insert(*op_dst, dst_r);
            }
            return op_idx - ii + 1;
        }

        0
    }

    /// Emits a single-bit branch test (`tst.{b,w,l}` + `bmi`/`bpl` for sign bit, or `btst #k, ea`
    /// + `bne`/`beq` for other single bits) (#1001). Returns `(br_true, br_false)`.
    pub(super) fn emit_fused_bit_branch(
        &mut self,
        fid: u32,
        fb: FusedBitBranch,
    ) -> (&'static str, &'static str) {
        let is_sign = (fb.sz == 1 && fb.bit == 7)
            || (fb.sz == 2 && fb.bit == 15)
            || (fb.sz == 4 && fb.bit == 31);
        if let Some(addr) = fb.load_addr {
            let mem_ea = self.resolve_ptr_ea(fid, addr, "a0", "d0");
            if is_sign {
                let _ = writeln!(self.asm, "    tst.b {mem_ea}");
                return if fb.branch_if_set {
                    ("bmi", "bpl")
                } else {
                    ("bpl", "bmi")
                };
            }
            let _ = writeln!(self.asm, "    btst #{}, {mem_ea}", fb.bit);
            return if fb.branch_if_set {
                ("bne", "beq")
            } else {
                ("beq", "bne")
            };
        }

        let sf = sz_suf(fb.sz);
        if is_sign {
            let can_direct_tst = !self.fn_consts.contains_key(&fb.val)
                && !self.val_reg(fb.val).is_some_and(|r| r.starts_with('a'))
                && !self.cur_folded_fields.contains_key(&fb.val)
                && !self.fn_remat_addrs.contains_key(&fb.val);
            if can_direct_tst {
                let ea = self.val_ea(fid, fb.val);
                let _ = writeln!(self.asm, "    tst.{sf} {ea}");
            } else {
                self.emit_load_val_reg("d0", fid, fb.val, fb.sz, false);
                let _ = writeln!(self.asm, "    tst.{sf} d0");
            }
            return if fb.branch_if_set {
                ("bmi", "bpl")
            } else {
                ("bpl", "bmi")
            };
        }

        if let Some(dr) = self.val_reg(fb.val)
            && !dr.starts_with('a')
        {
            let _ = writeln!(self.asm, "    btst #{}, {dr}", fb.bit);
        } else if !self.fn_consts.contains_key(&fb.val)
            && self.val_reg(fb.val).is_none()
            && !self.cur_folded_fields.contains_key(&fb.val)
            && !self.fn_remat_addrs.contains_key(&fb.val)
        {
            // Memory `btst #k, ea` tests a single byte (bits 0..7); compute the exact big-endian
            // byte address for 1/2/4-byte `.bss` slots.
            let byte_off = u32::from(fb.sz) - 1 - u32::from(fb.bit / 8);
            let sub_bit = fb.bit & 7;
            let ea = self.fmt_bss_ea(self.val_addr(fid, fb.val) + byte_off);
            let _ = writeln!(self.asm, "    btst #{sub_bit}, {ea}");
        } else {
            self.emit_load_val_reg("d0", fid, fb.val, fb.sz, false);
            let _ = writeln!(self.asm, "    btst #{}, d0", fb.bit);
        }
        if fb.branch_if_set {
            ("bne", "beq")
        } else {
            ("beq", "bne")
        }
    }
    pub(super) fn emit_fixed_int(
        &mut self,
        fid: u32,
        dst: ValueId,
        val: ValueId,
        base: IntType,
        frac_bits: u8,
    ) {
        let sz = base.byte_size();
        let v_sz = self.val_size(fid, val);
        self.emit_load_val_reg("d0", fid, val, v_sz, base.is_signed());
        if frac_bits > 0 {
            let mn = if base.is_signed() { "asr" } else { "lsr" };
            self.emit_shift_reg_l("d0", mn, frac_bits);
        }
        self.emit_store_val_from_reg("d0", fid, dst, sz);
    }

    pub(super) fn emit_unop(
        &mut self,
        fid: u32,
        dst: ValueId,
        op: IrUnOp,
        val: ValueId,
        ty: &IrType,
    ) {
        let sz = type_size(self.program, ty);
        let s_ea = self.val_ea(fid, val);
        let d_ea = self.dst_ea(fid, dst);
        let sf = sz_suf(sz);
        match op {
            IrUnOp::Not => {
                if matches!(ty, IrType::Bool) {
                    let _ = writeln!(
                        self.asm,
                        "    move.b {s_ea}, d0\n    eori.b #$01, d0\n    move.b d0, {d_ea}"
                    );
                } else {
                    let _ = writeln!(
                        self.asm,
                        "    move.{sf} {s_ea}, d0\n    not.{sf} d0\n    move.{sf} d0, {d_ea}"
                    );
                }
            }
            IrUnOp::Neg => {
                let _ = writeln!(
                    self.asm,
                    "    move.{sf} {s_ea}, d0\n    neg.{sf} d0\n    move.{sf} d0, {d_ea}"
                );
            }
        }
    }

    pub(super) fn emit_cast(
        &mut self,
        fid: u32,
        dst: ValueId,
        val: ValueId,
        from_ty: &IrType,
        to_ty: &IrType,
    ) {
        if self.elided_consts.contains(&dst) {
            return;
        }
        let from_sz = type_size(self.program, from_ty);
        let to_sz = type_size(self.program, to_ty);
        match (from_ty, to_ty) {
            (IrType::Int(_), IrType::Fixed { frac_bits, .. }) => {
                self.emit_load_val_reg("d0", fid, val, from_sz, is_signed_ty(from_ty));
                if *frac_bits > 0 {
                    self.emit_shift_reg_l("d0", "lsl", *frac_bits);
                }
                self.emit_store_val_from_reg("d0", fid, dst, to_sz);
            }
            (IrType::Fixed { base, frac_bits }, IrType::Int(_)) => {
                self.emit_load_val_reg("d0", fid, val, from_sz, base.is_signed());
                if *frac_bits > 0 {
                    let mn = if base.is_signed() { "asr" } else { "lsr" };
                    self.emit_shift_reg_l("d0", mn, *frac_bits);
                }
                self.emit_store_val_from_reg("d0", fid, dst, to_sz);
            }
            (
                IrType::Fixed {
                    base: b1,
                    frac_bits: f1,
                },
                IrType::Fixed { frac_bits: f2, .. },
            ) => {
                self.emit_load_val_reg("d0", fid, val, from_sz, b1.is_signed());
                if f2 > f1 {
                    self.emit_shift_reg_l("d0", "lsl", f2 - f1);
                } else if f1 > f2 {
                    let mn = if b1.is_signed() { "asr" } else { "lsr" };
                    self.emit_shift_reg_l("d0", mn, f1 - f2);
                }
                self.emit_store_val_from_reg("d0", fid, dst, to_sz);
            }
            (IrType::Bool, IrType::Bool) => {
                self.emit_copy_val_to_dst(fid, dst, val, 1);
            }
            (_, IrType::Bool) => {
                if let Some(&(c, _)) = self.fn_consts.get(&val) {
                    let b = u8::from(c != 0);
                    if let Some(dst_r) = self.dst_reg(dst) {
                        let _ = writeln!(self.asm, "    moveq #{b}, {dst_r}");
                    } else {
                        let d_ea = self.fmt_bss_ea(self.val_addr(fid, dst));
                        if b == 0 {
                            let _ = writeln!(self.asm, "    clr.b {d_ea}");
                        } else {
                            let _ = writeln!(self.asm, "    move.b #$01, {d_ea}");
                        }
                    }
                } else {
                    let s_ea = self.val_ea(fid, val);
                    let d_ea = self.dst_ea(fid, dst);
                    let sf = sz_suf(from_sz);
                    let _ = writeln!(
                        self.asm,
                        "    tst.{sf} {s_ea}\n    sne d0\n    neg.b d0\n    move.b d0, {d_ea}"
                    );
                }
            }
            _ => {
                let from_signed = is_signed_ty(from_ty);
                if let Some(dst_r) = self.dst_reg(dst) {
                    if dst_r.starts_with('a') {
                        self.emit_load_val_reg(dst_r, fid, val, from_sz, from_signed);
                    } else if from_sz >= to_sz {
                        // Truncating or same-width cast directly into `dst_r` (#997/#998).
                        if let Some(src_r) = self.val_reg(val) {
                            if src_r != dst_r {
                                let sf = if src_r.starts_with('a') && to_sz == 1 {
                                    "w" // 68000 forbids `move.b An, Dn`.
                                } else {
                                    sz_suf(to_sz)
                                };
                                let _ = writeln!(self.asm, "    move.{sf} {src_r}, {dst_r}");
                            }
                        } else if let Some(&(c, _)) = self.fn_consts.get(&val) {
                            let masked = (c as u32)
                                & match to_sz {
                                    1 => 0xFF,
                                    2 => 0xFFFF,
                                    _ => 0xFFFF_FFFF,
                                };
                            self.emit_load_imm32(dst_r, masked);
                            if to_sz < 4 {
                                self.zext_reg_bits.insert(dst, (to_sz * 8) as u8);
                            }
                        } else if self.fn_remat_addrs.contains_key(&val)
                            || self.cur_folded_fields.contains_key(&val)
                        {
                            self.emit_load_val_reg(dst_r, fid, val, from_sz, from_signed);
                        } else {
                            // Big-endian spill slot: low `to_sz` bytes sit at byte offset
                            // `from_sz - to_sz` (+1 for u16->u8, +3 for u32->u8, +2 for u32->u16)
                            // (#1007).
                            let sf = sz_suf(to_sz);
                            let be_off = u32::from(from_sz - to_sz);
                            let v_ea = self.fmt_bss_ea(self.val_addr(fid, val) + be_off);
                            let _ = writeln!(self.asm, "    move.{sf} {v_ea}, {dst_r}");
                        }
                    } else {
                        // Widening cast directly into `dst_r` without bouncing through `d0` (#997).
                        self.emit_load_val_reg(dst_r, fid, val, from_sz, from_signed);
                        if !from_signed {
                            self.zext_reg_bits.insert(dst, (from_sz * 8) as u8);
                        }
                    }
                } else if from_sz >= to_sz
                    && matches!(to_sz, 1 | 2 | 4)
                    && !self.fn_consts.contains_key(&val)
                    && !self.fn_remat_addrs.contains_key(&val)
                    && !self.cur_folded_fields.contains_key(&val)
                {
                    let d_addr = self.val_addr(fid, dst);
                    if let Some(src_r) = self.val_reg(val)
                        && !(src_r.starts_with('a') && to_sz == 1)
                        && (to_sz == 1 || (d_addr & 1) == 0)
                    {
                        self.emit_store_reg(src_r, d_addr, to_sz);
                    } else if self.val_reg(val).is_none()
                        && (to_sz == 1
                            || ((self.val_addr(fid, val) + u32::from(from_sz - to_sz)) & 1 == 0
                                && (d_addr & 1) == 0))
                    {
                        let sf = sz_suf(to_sz);
                        let s_ea =
                            self.fmt_bss_ea(self.val_addr(fid, val) + u32::from(from_sz - to_sz));
                        let d_ea = self.fmt_bss_ea(d_addr);
                        let _ = writeln!(self.asm, "    move.{sf} {s_ea}, {d_ea}");
                    } else {
                        self.emit_load_val_reg("d0", fid, val, from_sz, from_signed);
                        self.emit_store_val_from_reg("d0", fid, dst, to_sz);
                    }
                } else {
                    self.emit_load_val_reg("d0", fid, val, from_sz, from_signed);
                    self.emit_store_val_from_reg("d0", fid, dst, to_sz);
                }
            }
        }
    }

    /// Emits `Add`/`Sub`/`BitAnd`/`BitOr`/`BitXor` writing directly into `dst_reg`
    /// (in-place on `dst_reg` when `lhs` already resides in `dst_reg`).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn emit_alu_binop_to_reg(
        &mut self,
        fid: u32,
        dst_val: Option<ValueId>,
        dst_reg: &'static str,
        op: IrBinOp,
        lhs: ValueId,
        rhs: ValueId,
        ty: &IrType,
    ) {
        let sz = type_size(self.program, ty);
        let sf = sz_suf(sz);
        let is_comm = matches!(
            op,
            IrBinOp::Add | IrBinOp::BitAnd | IrBinOp::BitOr | IrBinOp::BitXor
        );
        let (lhs, rhs) = if is_comm
            && ((self.val_reg(rhs) == Some(dst_reg) && self.val_reg(lhs) != Some(dst_reg))
                || (self.fn_consts.contains_key(&lhs) && !self.fn_consts.contains_key(&rhs)))
        {
            (rhs, lhs)
        } else {
            (lhs, rhs)
        };
        let l_reg = self.val_reg(lhs);
        let r_reg = self.val_reg(rhs);
        let l_ea = self.val_ea(fid, lhs);
        let r_ea = self.val_ea(fid, rhs);
        let preserve_zext_mask = op == IrBinOp::BitAnd
            && sz < 4
            && self.fn_consts.contains_key(&rhs)
            && l_reg.is_some_and(|r| !r.starts_with('a'))
            && self
                .zext_reg_bits
                .get(&lhs)
                .is_some_and(|&zb| zb <= (sz * 8) as u8);

        let to_areg = dst_reg.starts_with('a');
        if to_areg && sz == 4 && matches!(op, IrBinOp::Add | IrBinOp::Sub) {
            if l_reg != Some(dst_reg) && r_reg == Some(dst_reg) {
                // `lhs - dst_reg`: the difference is not an address.
                let _ = writeln!(
                    self.asm,
                    "    move.l {l_ea}, d0\n    sub.l {dst_reg}, d0\n    movea.l d0, {dst_reg}"
                );
                return;
            }
            self.emit_load_val_reg(dst_reg, fid, lhs, sz, false);
            let mn = if op == IrBinOp::Add { "add" } else { "sub" };
            match self.fn_consts.get(&rhs).map(|&(c, _)| c as u32) {
                Some(0) => {}
                Some(c @ 1..=8) => {
                    let _ = writeln!(self.asm, "    {mn}q.l #{c}, {dst_reg}");
                }
                Some(c @ 9..=0x7FFF) => {
                    let sign = if op == IrBinOp::Add { "" } else { "-" };
                    let _ = writeln!(self.asm, "    lea {sign}{c}({dst_reg}), {dst_reg}");
                }
                _ => {
                    let _ = writeln!(self.asm, "    {mn}a.l {r_ea}, {dst_reg}");
                }
            }
            return;
        }

        let acc = if !to_areg && (l_reg == Some(dst_reg) || r_reg != Some(dst_reg)) {
            if l_reg != Some(dst_reg) {
                if self.fn_consts.contains_key(&lhs) {
                    self.emit_load_val_reg(dst_reg, fid, lhs, sz, false);
                } else if preserve_zext_mask {
                    let _ = writeln!(self.asm, "    move.l {l_ea}, {dst_reg}");
                } else {
                    let _ = writeln!(self.asm, "    move.{sf} {l_ea}, {dst_reg}");
                }
            }
            dst_reg
        } else {
            let _ = writeln!(self.asm, "    move.{sf} {l_ea}, d0");
            "d0"
        };

        if let Some(&(rc, _)) = self.fn_consts.get(&rhs) {
            let rc32 = rc as u32;
            match op {
                IrBinOp::Add if (1..=8).contains(&rc32) => {
                    let _ = writeln!(self.asm, "    addq.{sf} #{rc32}, {acc}");
                }
                IrBinOp::Sub if (1..=8).contains(&rc32) => {
                    let _ = writeln!(self.asm, "    subq.{sf} #{rc32}, {acc}");
                }
                IrBinOp::Add => {
                    let _ = writeln!(self.asm, "    addi.{sf} #${rc32:08X}, {acc}");
                }
                IrBinOp::Sub => {
                    let _ = writeln!(self.asm, "    subi.{sf} #${rc32:08X}, {acc}");
                }
                IrBinOp::BitAnd => {
                    emit_logic_imm(&mut self.asm, IrBinOp::BitAnd, rc32, sz, acc);
                    if preserve_zext_mask
                        && acc == dst_reg
                        && let Some(dv) = dst_val
                    {
                        let width_mask = if sz == 1 { 0xFFu32 } else { 0xFFFFu32 };
                        let eff = rc32 & width_mask;
                        let bits = (32 - eff.leading_zeros()) as u8;
                        self.zext_reg_bits.insert(dv, bits.max(1));
                    }
                }
                IrBinOp::BitOr => {
                    emit_logic_imm(&mut self.asm, IrBinOp::BitOr, rc32, sz, acc);
                }
                IrBinOp::BitXor => {
                    emit_logic_imm(&mut self.asm, IrBinOp::BitXor, rc32, sz, acc);
                }
                _ => unreachable!(),
            }
        } else if op == IrBinOp::BitXor {
            if let Some(rr) = r_reg {
                let _ = writeln!(self.asm, "    eor.{sf} {rr}, {acc}");
            } else {
                let _ = writeln!(self.asm, "    move.{sf} {r_ea}, d1\n    eor.{sf} d1, {acc}");
            }
        } else {
            let mn = match op {
                IrBinOp::Add => "add",
                IrBinOp::Sub => "sub",
                IrBinOp::BitAnd => "and",
                _ => "or",
            };
            let _ = writeln!(self.asm, "    {mn}.{sf} {r_ea}, {acc}");
        }

        if acc != dst_reg {
            let mv = if to_areg { "movea" } else { "move" };
            let _ = writeln!(self.asm, "    {mv}.{sf} {acc}, {dst_reg}");
        }
    }

    /// Skip zero halfwords and bytes, then scan at most eight bits in registers.
    pub(super) fn emit_ctz(
        &mut self,
        fid: u32,
        dst: ValueId,
        val: ValueId,
        size: u16,
        non_zero: bool,
    ) {
        self.emit_load_val_reg("d0", fid, val, size, false);
        let done = self.fresh_lbl("ctz_done");
        let scan = self.fresh_lbl("ctz_scan");
        if !non_zero {
            let _ = writeln!(
                self.asm,
                "    moveq #{}, d1\n    tst.{} d0\n    beq {done}",
                size * 8,
                sz_suf(size)
            );
        }
        let _ = writeln!(self.asm, "    moveq #0, d1");
        if size == 4 {
            let byte = self.fresh_lbl("ctz_byte");
            let _ = writeln!(
                self.asm,
                "    tst.w d0\n    bne {byte}\n    swap d0\n    moveq #16, d1\n{byte}:"
            );
        }
        if size >= 2 {
            let _ = writeln!(
                self.asm,
                "    tst.b d0\n    bne {scan}\n    lsr.w #8, d0\n    addq.b #8, d1"
            );
        }
        let _ = writeln!(
            self.asm,
            "{scan}:\n    lsr.b #1, d0\n    bcs {done}\n    addq.b #1, d1\n    bra {scan}\n{done}:"
        );
        self.emit_store_val_from_reg("d1", fid, dst, 1);
    }

    pub(super) fn emit_binop(
        &mut self,
        fid: u32,
        dst: ValueId,
        op: IrBinOp,
        lhs: ValueId,
        rhs: ValueId,
        ty: &IrType,
    ) -> Result<(), String> {
        if matches!(
            op,
            IrBinOp::Add | IrBinOp::Sub | IrBinOp::BitAnd | IrBinOp::BitOr | IrBinOp::BitXor
        ) && let Some(dst_r) = self.dst_reg(dst)
        {
            self.emit_alu_binop_to_reg(fid, Some(dst), dst_r, op, lhs, rhs, ty);
            return Ok(());
        }
        let sz = type_size(self.program, ty);
        let is_comm = matches!(
            op,
            IrBinOp::Add
                | IrBinOp::BitAnd
                | IrBinOp::BitOr
                | IrBinOp::BitXor
                | IrBinOp::Mul
                | IrBinOp::MulFixedTrunc
        );
        let (lhs, rhs) =
            if is_comm && self.fn_consts.contains_key(&lhs) && !self.fn_consts.contains_key(&rhs) {
                (rhs, lhs)
            } else {
                (lhs, rhs)
            };
        let l_ea = self.val_ea(fid, lhs);
        let r_ea = self.val_ea(fid, rhs);
        let d_ea = self.dst_ea(fid, dst);
        let signed = is_signed_ty(ty);
        let sf = sz_suf(sz);

        match op {
            IrBinOp::Add | IrBinOp::Sub | IrBinOp::BitAnd | IrBinOp::BitOr => {
                let _ = writeln!(self.asm, "    move.{sf} {l_ea}, d0");
                if let Some(&(rc, _)) = self.fn_consts.get(&rhs) {
                    let rc32 = rc as u32;
                    match op {
                        IrBinOp::Add if (1..=8).contains(&rc32) => {
                            let _ = writeln!(self.asm, "    addq.{sf} #{rc32}, d0");
                        }
                        IrBinOp::Sub if (1..=8).contains(&rc32) => {
                            let _ = writeln!(self.asm, "    subq.{sf} #{rc32}, d0");
                        }
                        IrBinOp::Add => {
                            let _ = writeln!(self.asm, "    addi.{sf} #${rc32:08X}, d0");
                        }
                        IrBinOp::Sub => {
                            let _ = writeln!(self.asm, "    subi.{sf} #${rc32:08X}, d0");
                        }
                        IrBinOp::BitAnd => {
                            emit_logic_imm(&mut self.asm, IrBinOp::BitAnd, rc32, sz, "d0");
                        }
                        _ => {
                            emit_logic_imm(&mut self.asm, IrBinOp::BitOr, rc32, sz, "d0");
                        }
                    }
                } else {
                    let mn = match op {
                        IrBinOp::Add => "add",
                        IrBinOp::Sub => "sub",
                        IrBinOp::BitAnd => "and",
                        _ => "or",
                    };
                    let _ = writeln!(self.asm, "    {mn}.{sf} {r_ea}, d0");
                }
                let _ = writeln!(self.asm, "    move.{sf} d0, {d_ea}");
            }
            IrBinOp::BitXor => {
                let _ = writeln!(self.asm, "    move.{sf} {l_ea}, d0");
                if let Some(&(rc, _)) = self.fn_consts.get(&rhs) {
                    emit_logic_imm(&mut self.asm, IrBinOp::BitXor, rc as u32, sz, "d0");
                } else if let Some(rr) = self.val_reg(rhs) {
                    let _ = writeln!(self.asm, "    eor.{sf} {rr}, d0");
                } else {
                    let _ = writeln!(self.asm, "    move.{sf} {r_ea}, d1\n    eor.{sf} d1, d0");
                }
                let _ = writeln!(self.asm, "    move.{sf} d0, {d_ea}");
            }
            IrBinOp::RotL => self.emit_rotl(fid, dst, lhs, rhs, sz),
            IrBinOp::Shl | IrBinOp::Shr => {
                let mn = if op == IrBinOp::Shl {
                    "lsl"
                } else if signed {
                    "asr"
                } else {
                    "lsr"
                };
                if let Some(&(rc, _)) = self.fn_consts.get(&rhs)
                    && rc < u64::from(sz) * 8
                {
                    let sh = rc as u8;
                    if sh == 0 {
                        self.emit_copy_val_to_dst(fid, dst, lhs, sz);
                    } else if sz == 4 && sh == 16 {
                        let _ = writeln!(self.asm, "    move.l {l_ea}, d0");
                        if op == IrBinOp::Shl {
                            let _ = writeln!(self.asm, "    swap d0\n    clr.w d0");
                        } else if signed {
                            let _ = writeln!(self.asm, "    swap d0\n    ext.l d0");
                        } else {
                            let _ = writeln!(self.asm, "    clr.w d0\n    swap d0");
                        }
                        let _ = writeln!(self.asm, "    move.l d0, {d_ea}");
                    } else if sh <= 8 {
                        if let Some(dst_r) = self.dst_reg(dst)
                            && !dst_r.starts_with('a')
                        {
                            if l_ea != dst_r {
                                let _ = writeln!(self.asm, "    move.{sf} {l_ea}, {dst_r}");
                            }
                            let _ = writeln!(self.asm, "    {mn}.{sf} #{sh}, {dst_r}");
                        } else {
                            let _ = writeln!(
                                self.asm,
                                "    move.{sf} {l_ea}, d0\n    {mn}.{sf} #{sh}, d0\n    move.{sf} d0, {d_ea}"
                            );
                        }
                    } else if sh <= 16 {
                        let rem = sh - 8;
                        if let Some(dst_r) = self.dst_reg(dst)
                            && !dst_r.starts_with('a')
                        {
                            if l_ea != dst_r {
                                let _ = writeln!(self.asm, "    move.{sf} {l_ea}, {dst_r}");
                            }
                            let _ = writeln!(
                                self.asm,
                                "    {mn}.{sf} #8, {dst_r}\n    {mn}.{sf} #{rem}, {dst_r}"
                            );
                        } else {
                            let _ = writeln!(
                                self.asm,
                                "    move.{sf} {l_ea}, d0\n    {mn}.{sf} #8, d0\n    {mn}.{sf} #{rem}, d0\n    move.{sf} d0, {d_ea}"
                            );
                        }
                    } else {
                        let _ = writeln!(
                            self.asm,
                            "    move.{sf} {l_ea}, d0\n    moveq #{sh}, d1\n    {mn}.{sf} d1, d0\n    move.{sf} d0, {d_ea}"
                        );
                    }
                } else if op == IrBinOp::Shl && self.try_emit_bit_mask(fid, lhs, rhs) {
                    let _ = writeln!(self.asm, "    move.{sf} d0, {d_ea}");
                } else {
                    let _ = writeln!(self.asm, "    move.{sf} {l_ea}, d0");
                    let r_sz = self.val_size(fid, rhs);
                    self.emit_load_val_reg("d1", fid, rhs, r_sz, false);
                    let _ = writeln!(self.asm, "    {mn}.{sf} d1, d0\n    move.{sf} d0, {d_ea}");
                }
            }
            IrBinOp::Mul | IrBinOp::MulFixedTrunc => {
                let frac_bits = match ty {
                    IrType::Fixed { frac_bits, .. } => *frac_bits,
                    _ => 0,
                };
                if frac_bits > 0 && sz == 4 {
                    self.emit_load_val_reg("d0", fid, lhs, sz, signed);
                    self.emit_load_val_reg("d1", fid, rhs, sz, signed);
                    self.emit_fixed_mul32(frac_bits, signed, op == IrBinOp::MulFixedTrunc);
                } else if sz == 4
                    && let Some(&(c, _)) = self.fn_consts.get(&rhs)
                    && let factor = c as u32
                    && (factor.is_power_of_two()
                        || (factor.count_ones() == 2
                            && factor.trailing_zeros() <= 8
                            && (factor >> factor.trailing_zeros()).ilog2() <= 8))
                {
                    // For (2^k + 1) * 2^j, each immediate shift fits the
                    // 68000's 1..=8 encoding. At most four two-byte ops
                    // replace loading the multiplier and an absolute JSR.
                    self.emit_load_val_reg("d0", fid, lhs, sz, signed);
                    let j = factor.trailing_zeros();
                    let k = (factor >> j).ilog2();
                    if k != 0 {
                        let _ = writeln!(
                            self.asm,
                            "    move.l d0, d1\n    lsl.l #{k}, d0\n    add.l d1, d0"
                        );
                    }
                    self.emit_shift_reg_l("d0", "lsl", j as u8);
                } else if sz == 4 {
                    self.emit_load_val_reg("d0", fid, lhs, sz, signed);
                    self.emit_load_val_reg("d1", fid, rhs, sz, signed);
                    self.runtime_needs.mul32 = true;
                    let _ = writeln!(self.asm, "    jsr __aun_mul32");
                } else {
                    if sz == 2 {
                        self.emit_load_word_mul_lhs(fid, lhs, signed);
                    } else {
                        self.emit_load_val_reg("d0", fid, lhs, sz, signed);
                    }
                    let rhs_ea = self.resolve_word_mul_div_rhs(fid, rhs, sz, signed);
                    let mn = if signed { "muls.w" } else { "mulu.w" };
                    let _ = writeln!(self.asm, "    {mn} {rhs_ea}, d0");
                    if frac_bits > 0 {
                        if signed && op == IrBinOp::MulFixedTrunc {
                            let pos_lbl = self.fresh_lbl("fmul_pos");
                            let bias = (1u32 << frac_bits) - 1;
                            let _ = writeln!(
                                self.asm,
                                "    tst.l d0\n    bge {pos_lbl}\n    addi.l #${bias:08X}, d0\n{pos_lbl}:"
                            );
                        }
                        let smn = if signed { "asr" } else { "lsr" };
                        self.emit_shift_reg_l("d0", smn, frac_bits);
                    }
                }
                self.emit_store_val_from_reg("d0", fid, dst, sz);
            }
            IrBinOp::Div | IrBinOp::Rem => {
                let frac_bits = match ty {
                    IrType::Fixed { frac_bits, .. } => *frac_bits,
                    _ => 0,
                };
                if frac_bits == 0
                    && let Some(&(rc, _)) = self.fn_consts.get(&rhs)
                    && self.try_emit_const_div_rem(
                        op == IrBinOp::Rem,
                        sz,
                        signed,
                        fid,
                        lhs,
                        dst,
                        rc,
                    )
                {
                    return Ok(());
                }
                self.emit_load_val_reg("d0", fid, lhs, sz, signed);
                if op == IrBinOp::Div && frac_bits > 0 && sz == 4 {
                    self.emit_load_val_reg("d1", fid, rhs, sz, signed);
                    self.emit_fixed_div32(frac_bits, signed);
                } else if sz == 4 || (op == IrBinOp::Div && frac_bits > 0) {
                    self.emit_load_val_reg("d1", fid, rhs, sz, signed);
                    if op == IrBinOp::Div && frac_bits > 0 {
                        self.emit_shift_reg_l("d0", "lsl", frac_bits);
                    }
                    if signed {
                        self.runtime_needs.sdiv32 = true;
                        let _ = writeln!(self.asm, "    jsr __aun_sdiv32");
                    } else {
                        self.runtime_needs.udiv32 = true;
                        let _ = writeln!(self.asm, "    jsr __aun_udiv32");
                    }
                    if op == IrBinOp::Rem {
                        let _ = writeln!(self.asm, "    move.l d2, d0");
                    }
                } else {
                    let rhs_ea = self.resolve_word_mul_div_rhs(fid, rhs, sz, signed);
                    let mn = if signed { "divs.w" } else { "divu.w" };
                    let _ = writeln!(self.asm, "    {mn} {rhs_ea}, d0");
                    if op == IrBinOp::Rem {
                        let _ = writeln!(self.asm, "    swap d0");
                    }
                }
                self.emit_store_val_from_reg("d0", fid, dst, sz);
            }
            IrBinOp::Eq | IrBinOp::Ne | IrBinOp::Lt | IrBinOp::Le | IrBinOp::Gt | IrBinOp::Ge => {
                let (mut lhs, mut rhs, mut cmp_op) = (lhs, rhs, op);
                if !self.fn_consts.contains_key(&rhs)
                    && (self.fn_consts.contains_key(&lhs)
                        || (self.val_reg(lhs).is_none_or(|r| r.starts_with('a'))
                            && self.val_reg(rhs).is_some_and(|r| !r.starts_with('a'))))
                {
                    std::mem::swap(&mut lhs, &mut rhs);
                    cmp_op = flip_cmp_op(cmp_op);
                }
                let l_sz = self.val_size(fid, lhs);
                let csf = sz_suf(l_sz);
                let scc = match (cmp_op, signed) {
                    (IrBinOp::Eq, _) => "seq",
                    (IrBinOp::Ne, _) => "sne",
                    (IrBinOp::Lt, false) => "scs",
                    (IrBinOp::Le, false) => "sls",
                    (IrBinOp::Gt, false) => "shi",
                    (IrBinOp::Ge, false) => "scc",
                    (IrBinOp::Lt, true) => "slt",
                    (IrBinOp::Le, true) => "sle",
                    (IrBinOp::Gt, true) => "sgt",
                    (IrBinOp::Ge, true) => "sge",
                    _ => unreachable!(),
                };
                let l_reg = if let Some(lr) = self.val_reg(lhs)
                    && !lr.starts_with('a')
                {
                    lr
                } else {
                    let le = self.val_ea(fid, lhs);
                    let _ = writeln!(self.asm, "    move.{csf} {le}, d0");
                    "d0"
                };
                if let Some(&(rc, _)) = self.fn_consts.get(&rhs) {
                    let rc_masked = (rc as u32)
                        & match l_sz {
                            1 => 0xFF,
                            2 => 0xFFFF,
                            _ => 0xFFFF_FFFF,
                        };
                    if rc_masked == 0 {
                        let _ = writeln!(self.asm, "    tst.{csf} {l_reg}");
                    } else {
                        let _ = writeln!(self.asm, "    cmpi.{csf} #${rc_masked:08X}, {l_reg}");
                    }
                } else {
                    let re = self.val_ea(fid, rhs);
                    let _ = writeln!(self.asm, "    cmp.{csf} {re}, {l_reg}");
                }
                let _ = writeln!(
                    self.asm,
                    "    {scc} d0\n    neg.b d0\n    move.b d0, {d_ea}"
                );
            }
        }
        Ok(())
    }

    /// Emits strength-reduced constant integer division/remainder (identity, power-of-2
    /// shift/mask, or Granlund-Montgomery 32-bit magic multiplication via `aun_ir::const_div`).
    #[allow(clippy::too_many_arguments)]
    fn try_emit_const_div_rem(
        &mut self,
        is_rem: bool,
        sz: u16,
        signed: bool,
        fid: u32,
        lhs: ValueId,
        dst: ValueId,
        rc: u64,
    ) -> bool {
        let sf = sz_suf(sz);
        let l_ea = self.val_ea(fid, lhs);
        let d_ea = self.dst_ea(fid, dst);

        if !signed {
            let d = match sz {
                1 => (rc & 0xFF) as u32,
                2 => (rc & 0xFFFF) as u32,
                _ => rc as u32,
            };
            if d == 0 {
                return false;
            }
            if d == 1 {
                if is_rem {
                    let _ = writeln!(self.asm, "    clr.{sf} {d_ea}");
                } else {
                    self.emit_copy_val_to_dst(fid, dst, lhs, sz);
                }
                return true;
            }
            if d.is_power_of_two() {
                if is_rem {
                    let mask = d - 1;
                    let _ = writeln!(
                        self.asm,
                        "    move.{sf} {l_ea}, d0\n    andi.{sf} #${mask:08X}, d0\n    move.{sf} d0, {d_ea}"
                    );
                } else {
                    let sh = d.trailing_zeros() as u8;
                    let _ = writeln!(self.asm, "    move.{sf} {l_ea}, d0");
                    self.emit_const_shift_d0(sf, "lsr", sh, sz);
                    let _ = writeln!(self.asm, "    move.{sf} d0, {d_ea}");
                }
                return true;
            }
            if sz == 4 {
                let (magic, add, shift) = aun_ir::const_div::magic_u32(d);
                let _ = writeln!(self.asm, "    move.l {l_ea}, d0");
                if add || is_rem {
                    let _ = writeln!(self.asm, "    movea.l d0, a0");
                }
                self.emit_load_imm32("d1", magic);
                self.runtime_needs.mulhi_u32 = true;
                let _ = writeln!(self.asm, "    jsr __aun_mulhi_u32");
                if !add {
                    if shift > 0 {
                        self.emit_shift_reg_l("d0", "lsr", shift as u8);
                    }
                } else {
                    let _ = writeln!(
                        self.asm,
                        "    move.l a0, d1\n    sub.l d0, d1\n    lsr.l #1, d1\n    add.l d1, d0"
                    );
                    if shift > 1 {
                        self.emit_shift_reg_l("d0", "lsr", (shift - 1) as u8);
                    }
                }
                if is_rem {
                    self.emit_load_imm32("d1", d);
                    self.runtime_needs.mul32 = true;
                    let _ = writeln!(
                        self.asm,
                        "    jsr __aun_mul32\n    move.l a0, d1\n    sub.l d0, d1\n    move.l d1, {d_ea}"
                    );
                } else {
                    let _ = writeln!(self.asm, "    move.l d0, {d_ea}");
                }
                return true;
            }
            return false;
        }

        // Signed constant divisor
        let d: i32 = match sz {
            1 => i32::from(rc as u8 as i8),
            2 => i32::from(rc as u16 as i16),
            _ => rc as u32 as i32,
        };
        if d == 0 || d == i32::MIN {
            return false;
        }
        if d == 1 {
            if is_rem {
                let _ = writeln!(self.asm, "    clr.{sf} {d_ea}");
            } else {
                self.emit_copy_val_to_dst(fid, dst, lhs, sz);
            }
            return true;
        }
        if d == -1 {
            if is_rem {
                let _ = writeln!(self.asm, "    clr.{sf} {d_ea}");
            } else {
                let _ = writeln!(
                    self.asm,
                    "    move.{sf} {l_ea}, d0\n    neg.{sf} d0\n    move.{sf} d0, {d_ea}"
                );
            }
            return true;
        }
        let abs_d = d.unsigned_abs();
        if abs_d.is_power_of_two() {
            let sh = abs_d.trailing_zeros() as u8;
            let bias = abs_d - 1;
            let pos_lbl = self.fresh_lbl("sdivp2_p");
            let _ = writeln!(self.asm, "    move.{sf} {l_ea}, d0");
            if is_rem {
                let _ = writeln!(self.asm, "    move.{sf} d0, d1");
            }
            let _ = writeln!(
                self.asm,
                "    tst.{sf} d0\n    bge {pos_lbl}\n    addi.{sf} #${bias:08X}, d0\n{pos_lbl}:"
            );
            self.emit_const_shift_d0(sf, "asr", sh, sz);
            if is_rem {
                self.emit_const_shift_d0(sf, "lsl", sh, sz);
                let _ = writeln!(self.asm, "    sub.{sf} d0, d1\n    move.{sf} d1, {d_ea}");
            } else {
                if d < 0 {
                    let _ = writeln!(self.asm, "    neg.{sf} d0");
                }
                let _ = writeln!(self.asm, "    move.{sf} d0, {d_ea}");
            }
            return true;
        }
        if sz == 4 {
            let (magic, shift) = aun_ir::const_div::magic_i32(d);
            let need_n = (d > 0 && magic < 0) || (d < 0 && magic > 0) || is_rem;
            let _ = writeln!(self.asm, "    move.l {l_ea}, d0");
            if need_n {
                let _ = writeln!(self.asm, "    movea.l d0, a0");
            }
            self.emit_load_imm32("d1", magic as u32);
            self.runtime_needs.mulhi_s32 = true;
            self.runtime_needs.mulhi_u32 = true;
            let _ = writeln!(self.asm, "    jsr __aun_mulhi_s32");
            if d > 0 && magic < 0 {
                let _ = writeln!(self.asm, "    move.l a0, d1\n    add.l d1, d0");
            } else if d < 0 && magic > 0 {
                let _ = writeln!(self.asm, "    move.l a0, d1\n    sub.l d1, d0");
            }
            if shift > 0 {
                self.emit_shift_reg_l("d0", "asr", shift as u8);
            }
            let qpos = self.fresh_lbl("sdivm_p");
            let _ = writeln!(
                self.asm,
                "    tst.l d0\n    bge {qpos}\n    addq.l #1, d0\n{qpos}:"
            );
            if is_rem {
                self.emit_load_imm32("d1", d as u32);
                self.runtime_needs.mul32 = true;
                let _ = writeln!(
                    self.asm,
                    "    jsr __aun_mul32\n    move.l a0, d1\n    sub.l d0, d1\n    move.l d1, {d_ea}"
                );
            } else {
                let _ = writeln!(self.asm, "    move.l d0, {d_ea}");
            }
            return true;
        }
        false
    }

    fn emit_const_shift_d0(&mut self, sf: &str, mn: &str, sh: u8, sz: u16) {
        if sh == 0 {
            return;
        }
        if sz == 4 && sh == 16 {
            self.emit_shift_reg_l("d0", mn, 16);
        } else if sh <= 8 {
            let _ = writeln!(self.asm, "    {mn}.{sf} #{sh}, d0");
        } else if sh <= 16 {
            let rem = sh - 8;
            let _ = writeln!(self.asm, "    {mn}.{sf} #8, d0\n    {mn}.{sf} #{rem}, d0");
        } else {
            let _ = writeln!(self.asm, "    moveq #{sh}, d2\n    {mn}.{sf} d2, d0");
        }
    }

    pub(super) fn emit_shift_reg_l(&mut self, reg: &str, mn: &str, bits: u8) {
        if bits == 0 {
            return;
        }
        if bits == 16 {
            match mn {
                "lsl" => {
                    let _ = writeln!(self.asm, "    swap {reg}\n    clr.w {reg}");
                }
                "asr" => {
                    let _ = writeln!(self.asm, "    swap {reg}\n    ext.l {reg}");
                }
                _ => {
                    let _ = writeln!(self.asm, "    clr.w {reg}\n    swap {reg}");
                }
            }
            return;
        }
        if bits >= 32 {
            if mn == "asr" {
                let _ = writeln!(
                    self.asm,
                    "    swap {reg}\n    ext.l {reg}\n    asr.l #8, {reg}\n    asr.l #7, {reg}"
                );
            } else {
                let _ = writeln!(self.asm, "    moveq #0, {reg}");
            }
            return;
        }
        let mut rem = bits;
        while rem > 0 {
            let step = rem.min(8);
            let _ = writeln!(self.asm, "    {mn}.l #{step}, {reg}");
            rem -= step;
        }
    }

    /// 32x32 -> 64-bit product shifted right by `frac_bits` (`1..=31`) for 32-bit `Fixed`.
    /// Inputs: `d0 = a`, `d1 = b`; output: `d0`. Uses `d0..d5` and `a0`.
    pub(super) fn emit_fixed_mul32(
        &mut self,
        frac_bits: u8,
        signed: bool,
        trunc_toward_zero: bool,
    ) {
        let fb = frac_bits.clamp(1, 31);
        if signed {
            let p0 = self.fresh_lbl("fm32_p0");
            let p1 = self.fresh_lbl("fm32_p1");
            let _ = writeln!(
                self.asm,
                "    move.l d0, d5\n    eor.l d1, d5\n    movea.l d5, a0\n    tst.l d0\n    bge {p0}\n    neg.l d0\n{p0}:\n    tst.l d1\n    bge {p1}\n    neg.l d1\n{p1}:"
            );
        }
        // Unsigned 32x32 -> 64-bit product in (HI = d2, LO = d0).
        let c1 = self.fresh_lbl("fm32_c1");
        let c2 = self.fresh_lbl("fm32_c2");
        let _ = writeln!(
            self.asm,
            "    move.l d0, d3\n    move.l d0, d4\n    move.l d1, d2\n    mulu.w d1, d0\n    swap d3\n    move.l d3, d5\n    mulu.w d1, d3\n    swap d2\n    mulu.w d2, d4\n    mulu.w d5, d2\n    move.l d3, d5\n    clr.w d5\n    swap d5\n    add.l d5, d2\n    swap d3\n    clr.w d3\n    add.l d3, d0\n    bcc {c1}\n    addq.l #1, d2\n{c1}:\n    move.l d4, d5\n    clr.w d5\n    swap d5\n    add.l d5, d2\n    swap d4\n    clr.w d4\n    add.l d4, d0\n    bcc {c2}\n    addq.l #1, d2\n{c2}:"
        );
        if signed && !trunc_toward_zero {
            // Preserve discarded low `fb` bits so negative floor shift rounds toward -inf.
            let mask = (1u32 << fb) - 1;
            let _ = writeln!(self.asm, "    move.l d0, d5\n    andi.l #${mask:08X}, d5");
        }
        if fb == 16 {
            let _ = writeln!(
                self.asm,
                "    clr.w d0\n    swap d0\n    swap d2\n    clr.w d2\n    or.l d2, d0"
            );
        } else {
            self.emit_shift_reg_l("d0", "lsr", fb);
            self.emit_shift_reg_l("d2", "lsl", 32 - fb);
            let _ = writeln!(self.asm, "    or.l d2, d0");
        }
        if signed {
            let pos = self.fresh_lbl("fm32_pos");
            let _ = writeln!(self.asm, "    move.l a0, d3\n    tst.l d3\n    bge {pos}");
            if !trunc_toward_zero {
                let nornd = self.fresh_lbl("fm32_nr");
                let _ = writeln!(
                    self.asm,
                    "    tst.l d5\n    beq {nornd}\n    addq.l #1, d0\n{nornd}:"
                );
            }
            let _ = writeln!(self.asm, "    neg.l d0\n{pos}:");
        }
    }

    /// Computes `((a << frac_bits) / b)` for 32-bit `Fixed` via `(32 + frac_bits)`-step
    /// restoring division. Inputs: `d0 = a`, `d1 = b`; output: `d0`. Uses `d0..d5`.
    pub(super) fn emit_fixed_div32(&mut self, frac_bits: u8, signed: bool) {
        let fb = frac_bits.clamp(1, 31);
        if signed {
            let p0 = self.fresh_lbl("fd32_p0");
            let p1 = self.fresh_lbl("fd32_p1");
            let _ = writeln!(
                self.asm,
                "    move.l d0, d5\n    eor.l d1, d5\n    tst.l d0\n    bge {p0}\n    neg.l d0\n{p0}:\n    tst.l d1\n    bge {p1}\n    neg.l d1\n{p1}:"
            );
        }
        let lp1 = self.fresh_lbl("fd32_lp1");
        let ge1 = self.fresh_lbl("fd32_ge1");
        let nm1 = self.fresh_lbl("fd32_nm1");
        let nm1b = self.fresh_lbl("fd32_nm1b");
        let ns1 = self.fresh_lbl("fd32_ns1");
        let lp2 = self.fresh_lbl("fd32_lp2");
        let ge2 = self.fresh_lbl("fd32_ge2");
        let ns2 = self.fresh_lbl("fd32_ns2");
        let fb_m1 = u32::from(fb) - 1;
        let _ = writeln!(
            self.asm,
            "    moveq #0, d2\n    moveq #0, d4\n    moveq #31, d3\n{lp1}:\n    lsl.l #1, d4\n    tst.l d2\n    bmi {ge1}\n    lsl.l #1, d2\n    tst.l d0\n    bge {nm1}\n    addq.l #1, d2\n{nm1}:\n    lsl.l #1, d0\n    cmp.l d1, d2\n    bcs {ns1}\n    sub.l d1, d2\n    addq.l #1, d4\n    bra {ns1}\n{ge1}:\n    lsl.l #1, d2\n    tst.l d0\n    bge {nm1b}\n    addq.l #1, d2\n{nm1b}:\n    lsl.l #1, d0\n    sub.l d1, d2\n    addq.l #1, d4\n{ns1}:\n    dbra d3, {lp1}\n    moveq #{fb_m1}, d3\n{lp2}:\n    lsl.l #1, d4\n    tst.l d2\n    bmi {ge2}\n    lsl.l #1, d2\n    cmp.l d1, d2\n    bcs {ns2}\n    sub.l d1, d2\n    addq.l #1, d4\n    bra {ns2}\n{ge2}:\n    lsl.l #1, d2\n    sub.l d1, d2\n    addq.l #1, d4\n{ns2}:\n    dbra d3, {lp2}\n    move.l d4, d0"
        );
        if signed {
            let qp = self.fresh_lbl("fd32_qp");
            let _ = writeln!(self.asm, "    tst.l d5\n    bge {qp}\n    neg.l d0\n{qp}:");
        }
    }
}
