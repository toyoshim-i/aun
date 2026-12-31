mod cmp_and_u8;
pub(in crate::codegen) use cmp_and_u8::compute_truthy_only_bools;
pub(crate) use cmp_and_u8::shrink_truthy_only_slots;
mod rotate;
mod wide;

use super::runtime::emit_mul_hl_const;
use super::{BitPackAction, EmitCtx, U8PackTerm, index_disp_fits};
use crate::analysis::{FnAnalysis, ProgramAnalysis, is_signed_ty};
use crate::lir::builder as b;
use crate::lir::{LirEmission, Reg8, Reg16};
use crate::overlay::{OverlayOwner, OverlayPlan};
use crate::regalloc::RegLoc;
use aun_ir::*;
use std::collections::{HashMap, HashSet};

/// Policy for lowering general signed 16-bit ordered comparisons in a function (#546).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CmpS16HelperMode {
    /// Keep inline `sbc hl, de` / branchless `lo == 0` comparisons everywhere.
    Inline,
    /// Use `__aun_cmp_s16` outside natural loops; keep natural-loop blocks inline.
    ColdBlocksOnly,
    /// Use `__aun_cmp_s16` in all blocks (including natural loops).
    AllBlocks,
}

impl CmpS16HelperMode {
    pub(super) fn uses_helper(self, in_loop: bool) -> bool {
        match self {
            Self::Inline => false,
            Self::ColdBlocksOnly => !in_loop,
            Self::AllBlocks => true,
        }
    }
}

/// Counts `(total_general_cmps, non_loop_general_cmps)` in `f` that are NOT handled by the
/// 1-byte high-byte-only fast path (`match_signed_i16_high_byte_cmp`).
pub(super) fn count_fn_general_signed_i16_cmps(
    program: &IrProgram,
    f: &IrFunction,
) -> (usize, usize) {
    let cfg = aun_ir::cfg::Cfg::build(f);
    let mut loop_bbs: HashSet<BlockId> = HashSet::new();
    for lp in cfg.natural_loops() {
        loop_bbs.extend(lp.body.iter().copied());
    }
    let mut consts: HashMap<ValueId, i64> = HashMap::new();
    for bb in &f.blocks {
        for inst in &bb.insts {
            if let IrInst::ConstInt { dst, val, .. } = inst {
                consts.insert(*dst, *val);
            }
        }
    }
    let mut total = 0usize;
    let mut non_loop = 0usize;
    for bb in &f.blocks {
        let in_loop = loop_bbs.contains(&bb.id);
        for inst in &bb.insts {
            let IrInst::BinOp {
                op, ty, lhs, rhs, ..
            } = inst
            else {
                continue;
            };
            if !matches!(op, IrBinOp::Lt | IrBinOp::Le | IrBinOp::Gt | IrBinOp::Ge)
                || program.type_size(ty) != 2
                || !is_signed_ty(ty)
            {
                continue;
            }
            let is_hi_aligned = if let Some(&c) = consts.get(rhs) {
                let c16 = c as i16;
                match op {
                    IrBinOp::Lt | IrBinOp::Ge => {
                        (c16 as u16) & 0x00FF == 0
                            || (c16 > i16::MIN
                                && (c16 - 1) != 0
                                && ((c16 - 1) as u16) & 0x00FF == 0)
                    }
                    IrBinOp::Le | IrBinOp::Gt => {
                        (c16 != 0 && (c16 as u16) & 0x00FF == 0)
                            || (c16 < i16::MAX && ((c16 + 1) as u16) & 0x00FF == 0)
                    }
                    _ => false,
                }
            } else if let Some(&c) = consts.get(lhs) {
                let c16 = c as i16;
                match op {
                    IrBinOp::Gt | IrBinOp::Le => {
                        (c16 as u16) & 0x00FF == 0
                            || (c16 > i16::MIN
                                && (c16 - 1) != 0
                                && ((c16 - 1) as u16) & 0x00FF == 0)
                    }
                    IrBinOp::Ge | IrBinOp::Lt => {
                        (c16 != 0 && (c16 as u16) & 0x00FF == 0)
                            || (c16 < i16::MAX && ((c16 + 1) as u16) & 0x00FF == 0)
                    }
                    _ => false,
                }
            } else {
                false
            };
            if !is_hi_aligned {
                total += 1;
                if !in_loop {
                    non_loop += 1;
                }
            }
        }
    }
    (total, non_loop)
}

/// Decides whether `func` should call `__aun_cmp_s16` or expand inline (#154, #546):
/// - `#[hot]` and `#[cycle_budget]` functions always expand inline.
/// - `OptGoal::Size` functions use `__aun_cmp_s16` in all blocks.
/// - Under `OptGoal::Speed`:
///   - Functions with `>= 10` general s16 compares use `__aun_cmp_s16` everywhere to avoid
///     100–150+ B of inline `_cmp_ovf_` bloat in large physics/collision routines.
///   - Non-loop-hot functions, overlay functions, and functions with `>= 6` general s16 compares
///     use `__aun_cmp_s16` outside natural loops while keeping tight inner loops inline.
///   - Small loop-hot resident helpers (`<= 5` compares) keep inline expansion.
pub(super) fn fn_cmp_s16_helper_mode(
    program: &IrProgram,
    func: &IrFunction,
    fa: &FnAnalysis,
    plan: &OverlayPlan,
    total_cmps: usize,
) -> CmpS16HelperMode {
    if func.cycle_budget.is_some() || func.is_hot {
        return CmpS16HelperMode::Inline;
    }
    if program.fn_opt_goal(func.id) == aun_ir::OptGoal::Size {
        return CmpS16HelperMode::AllBlocks;
    }
    let is_overlay = plan.fn_owner.get(func.id as usize) != Some(&OverlayOwner::Resident)
        || func.overlay_state.is_some()
        || func.owner_state.is_some();
    if total_cmps >= 10 {
        CmpS16HelperMode::AllBlocks
    } else if !fa.is_loop_hot || is_overlay || total_cmps >= 6 {
        CmpS16HelperMode::ColdBlocksOnly
    } else {
        CmpS16HelperMode::Inline
    }
}

pub(super) fn count_cold_signed_i16_cmps(
    program: &IrProgram,
    analysis: &ProgramAnalysis,
    plan: &OverlayPlan,
) -> usize {
    let mut count = 0usize;
    for (fi, f) in program.functions.iter().enumerate() {
        if f.is_test || f.blocks.is_empty() {
            continue;
        }
        let Some(fa) = analysis.fns.get(fi) else {
            continue;
        };
        let (total, non_loop) = count_fn_general_signed_i16_cmps(program, f);
        if total == 0 {
            continue;
        }
        match fn_cmp_s16_helper_mode(program, f, fa, plan, total) {
            CmpS16HelperMode::Inline => {}
            CmpS16HelperMode::ColdBlocksOnly => count += non_loop,
            CmpS16HelperMode::AllBlocks => count += total,
        }
    }
    count
}

fn invert_cc(cc: &'static str) -> &'static str {
    match cc {
        "z" => "nz",
        "nz" => "z",
        "c" => "nc",
        "nc" => "c",
        _ => unreachable!(),
    }
}

/// Emits constant left shift of `A` by `k in 0..=8` (clobbers `F`; preserves `BC, DE, HL, IX`).
fn emit_shift_a_left_const(asm: &mut LirEmission, k: u8) {
    emit_shift_a_left_const_for_bits(asm, k, 0x00FF);
}

/// Emits constant left shift of `A` by `k in 0..=8`, omitting the `and` mask after `rrca`
/// when `eff_x_bits` proves all bits shifted past bit 7 are already zero.
fn emit_shift_a_left_const_for_bits(asm: &mut LirEmission, k: u8, eff_x_bits: u16) {
    match k {
        0 => {}
        1..=4 => {
            for _ in 0..k {
                emit_inst!(asm, Add, b::r8(Reg8::A), b::r8(Reg8::A)).unwrap();
            }
        }
        5..=7 => {
            for _ in 0..(8 - k) {
                emit_inst!(asm, Rrca).unwrap();
            }
            if (eff_x_bits & !(0xFFu16 >> k)) != 0 {
                emit_inst!(asm, And, b::arg(&(0xFFu8 << k))).unwrap();
            }
        }
        8.. => {
            emit_inst!(asm, Xor, b::r8(Reg8::A)).unwrap();
        }
    }
}

fn emit_finish_byte_into_reg(
    asm: &mut LirEmission,
    reg_dst: &str,
    reg_src: &str,
    init: bool,
    c: u8,
) {
    match (init, c) {
        (false, 0) => {
            emit_inst!(asm, Ld, b::arg(&reg_dst), b::imm(0)).unwrap();
        }
        (false, _) | (true, 0xFF) => {
            emit_inst!(asm, Ld, b::arg(&reg_dst), b::arg(&c)).unwrap();
        }
        (true, 0) => {
            emit_inst!(asm, Ld, b::arg(&reg_dst), b::arg(&reg_src)).unwrap();
        }
        (true, _) => {
            emit_inst!(asm, Ld, b::r8(Reg8::A), b::arg(&reg_src)).unwrap();
            emit_inst!(asm, Or, b::arg(&c)).unwrap();
            emit_inst!(asm, Ld, b::arg(&reg_dst), b::r8(Reg8::A)).unwrap();
        }
    }
}

fn emit_apply_const_to_hl_byte(asm: &mut LirEmission, reg: &str, c: u8) {
    match c {
        0 => {}
        0xFF => {
            emit_inst!(asm, Ld, b::arg(&reg), b::imm(0xFF)).unwrap();
        }
        _ => {
            emit_inst!(asm, Ld, b::r8(Reg8::A), b::arg(&reg)).unwrap();
            emit_inst!(asm, Or, b::arg(&c)).unwrap();
            emit_inst!(asm, Ld, b::arg(&reg), b::r8(Reg8::A)).unwrap();
        }
    }
}

/// Computes `(A as u16) << k` (`k in 1..=7`) into `HL`, optionally ORing with `DE` (`HL = DE | (A << k)`).
fn emit_u8_shl16_from_a(asm: &mut LirEmission, k: u8, or_into_de: bool) {
    match k {
        1..=4 => {
            emit_inst!(asm, Ld, b::r8(Reg8::L), b::r8(Reg8::A)).unwrap();
            emit_inst!(asm, Ld, b::r8(Reg8::H), b::imm(0)).unwrap();
            for _ in 0..k {
                emit_inst!(asm, Add, b::r16(Reg16::HL), b::r16(Reg16::HL)).unwrap();
            }
            if or_into_de {
                emit_inst!(asm, Ld, b::r8(Reg8::A), b::r8(Reg8::L)).unwrap();
                emit_inst!(asm, Or, b::r8(Reg8::E)).unwrap();
                emit_inst!(asm, Ld, b::r8(Reg8::L), b::r8(Reg8::A)).unwrap();
                emit_inst!(asm, Ld, b::r8(Reg8::A), b::r8(Reg8::H)).unwrap();
                emit_inst!(asm, Or, b::r8(Reg8::D)).unwrap();
                emit_inst!(asm, Ld, b::r8(Reg8::H), b::r8(Reg8::A)).unwrap();
            }
        }
        5 | 6 => {
            for _ in 0..(8 - k) {
                emit_inst!(asm, Rrca).unwrap();
            }
            emit_inst!(asm, Ld, b::r8(Reg8::L), b::r8(Reg8::A)).unwrap();
            emit_inst!(asm, And, b::arg(&((1u8 << k) - 1))).unwrap();
            emit_inst!(asm, Ld, b::r8(Reg8::H), b::r8(Reg8::A)).unwrap();
            emit_inst!(asm, Ld, b::r8(Reg8::A), b::r8(Reg8::L)).unwrap();
            emit_inst!(asm, And, b::arg(&(0xFFu8 << k))).unwrap();
            if or_into_de {
                emit_inst!(asm, Or, b::r8(Reg8::E)).unwrap();
                emit_inst!(asm, Ld, b::r8(Reg8::L), b::r8(Reg8::A)).unwrap();
                emit_inst!(asm, Ld, b::r8(Reg8::A), b::r8(Reg8::H)).unwrap();
                emit_inst!(asm, Or, b::r8(Reg8::D)).unwrap();
                emit_inst!(asm, Ld, b::r8(Reg8::H), b::r8(Reg8::A)).unwrap();
            } else {
                emit_inst!(asm, Ld, b::r8(Reg8::L), b::r8(Reg8::A)).unwrap();
            }
        }
        7 => {
            emit_inst!(asm, Srl, b::r8(Reg8::A)).unwrap();
            emit_inst!(asm, Ld, b::r8(Reg8::H), b::r8(Reg8::A)).unwrap();
            emit_inst!(asm, Ld, b::r8(Reg8::A), b::imm(0)).unwrap();
            emit_inst!(asm, Rra).unwrap();
            if or_into_de {
                emit_inst!(asm, Or, b::r8(Reg8::E)).unwrap();
                emit_inst!(asm, Ld, b::r8(Reg8::L), b::r8(Reg8::A)).unwrap();
                emit_inst!(asm, Ld, b::r8(Reg8::A), b::r8(Reg8::H)).unwrap();
                emit_inst!(asm, Or, b::r8(Reg8::D)).unwrap();
                emit_inst!(asm, Ld, b::r8(Reg8::H), b::r8(Reg8::A)).unwrap();
            } else {
                emit_inst!(asm, Ld, b::r8(Reg8::L), b::r8(Reg8::A)).unwrap();
            }
        }
        _ => unreachable!(),
    }
}

/// Emits unrolled constant shift on `HL` for `k in 0..=16` (clobbers `A, F`; preserves `BC, DE, IX`).
pub(super) fn emit_shift16_hl_const(asm: &mut LirEmission, op: IrBinOp, signed: bool, k: u8) {
    match (op, k) {
        (_, 0) => {}
        (IrBinOp::Shl, 16..) => {
            emit_inst!(asm, Ld, b::r16(Reg16::HL), b::imm(0)).unwrap();
        }
        (IrBinOp::Shl, 1..=6) => {
            for _ in 0..k {
                emit_inst!(asm, Add, b::r16(Reg16::HL), b::r16(Reg16::HL)).unwrap();
            }
        }
        (IrBinOp::Shl, 7) => {
            // (HL << 7): H = (H<<7)|(L>>1), L = (L<<7)
            emit_inst!(asm, Ld, b::r8(Reg8::A), b::r8(Reg8::H)).unwrap();
            emit_inst!(asm, Rra).unwrap();
            emit_inst!(asm, Ld, b::r8(Reg8::A), b::r8(Reg8::L)).unwrap();
            emit_inst!(asm, Rra).unwrap();
            emit_inst!(asm, Ld, b::r8(Reg8::H), b::r8(Reg8::A)).unwrap();
            emit_inst!(asm, Ld, b::r8(Reg8::A), b::imm(0)).unwrap();
            emit_inst!(asm, Rra).unwrap();
            emit_inst!(asm, Ld, b::r8(Reg8::L), b::r8(Reg8::A)).unwrap();
        }
        (IrBinOp::Shl, 8) => {
            emit_inst!(asm, Ld, b::r8(Reg8::H), b::r8(Reg8::L)).unwrap();
            emit_inst!(asm, Ld, b::r8(Reg8::L), b::imm(0)).unwrap();
        }
        (IrBinOp::Shl, 9..=15) => {
            emit_inst!(asm, Ld, b::r8(Reg8::H), b::r8(Reg8::L)).unwrap();
            emit_inst!(asm, Ld, b::r8(Reg8::L), b::imm(0)).unwrap();
            for _ in 0..(k - 8) {
                emit_inst!(asm, Sla, b::r8(Reg8::H)).unwrap();
            }
        }
        (IrBinOp::Shr, 1..=3) => {
            for _ in 0..k {
                if signed {
                    emit_inst!(asm, Sra, b::r8(Reg8::H)).unwrap();
                } else {
                    emit_inst!(asm, Srl, b::r8(Reg8::H)).unwrap();
                }
                emit_inst!(asm, Rr, b::r8(Reg8::L)).unwrap();
            }
        }
        (IrBinOp::Shr, 4..=6) => {
            let n = 8 - k;
            if signed {
                emit_inst!(asm, Ld, b::r8(Reg8::A), b::r8(Reg8::H)).unwrap();
                emit_inst!(asm, Add, b::r8(Reg8::A), b::r8(Reg8::A)).unwrap();
                emit_inst!(asm, Sbc, b::r8(Reg8::A), b::r8(Reg8::A)).unwrap();
            } else {
                emit_inst!(asm, Xor, b::r8(Reg8::A)).unwrap();
            }
            for _ in 0..n {
                emit_inst!(asm, Add, b::r16(Reg16::HL), b::r16(Reg16::HL)).unwrap();
                emit_inst!(asm, Rla).unwrap();
            }
            emit_inst!(asm, Ld, b::r8(Reg8::L), b::r8(Reg8::H)).unwrap();
            emit_inst!(asm, Ld, b::r8(Reg8::H), b::r8(Reg8::A)).unwrap();
        }
        (IrBinOp::Shr, 7) => {
            emit_inst!(asm, Add, b::r16(Reg16::HL), b::r16(Reg16::HL)).unwrap();
            emit_inst!(asm, Ld, b::r8(Reg8::L), b::r8(Reg8::H)).unwrap();
            if signed {
                emit_inst!(asm, Sbc, b::r8(Reg8::A), b::r8(Reg8::A)).unwrap();
            } else {
                emit_inst!(asm, Ld, b::r8(Reg8::A), b::imm(0)).unwrap();
                emit_inst!(asm, Rla).unwrap();
            }
            emit_inst!(asm, Ld, b::r8(Reg8::H), b::r8(Reg8::A)).unwrap();
        }
        (IrBinOp::Shr, 8..=14) if !signed => {
            if k >= 12 {
                // #888: Rotate high byte left `(16 - k)` times and mask instead of
                // `k - 8` (= 4..=6) `srl l` instructions. For `>> 14` narrowed to `u8`,
                // dead `ld l, a; ld h, 0` folds away to `ld a, h; rlca; rlca; and 0x03`
                // (19 T, 4 B vs 66 T, 15 B).
                let rot = 16 - k;
                let mask = (1u16 << rot) - 1;
                emit_inst!(asm, Ld, b::r8(Reg8::A), b::r8(Reg8::H)).unwrap();
                for _ in 0..rot {
                    emit_inst!(asm, Rlca).unwrap();
                }
                emit_inst!(asm, And, b::imm(mask)).unwrap();
                emit_inst!(asm, Ld, b::r8(Reg8::L), b::r8(Reg8::A)).unwrap();
                emit_inst!(asm, Ld, b::r8(Reg8::H), b::imm(0)).unwrap();
            } else {
                emit_inst!(asm, Ld, b::r8(Reg8::L), b::r8(Reg8::H)).unwrap();
                emit_inst!(asm, Ld, b::r8(Reg8::H), b::imm(0)).unwrap();
                for _ in 0..(k - 8) {
                    emit_inst!(asm, Srl, b::r8(Reg8::L)).unwrap();
                }
            }
        }
        (IrBinOp::Shr, 15) if !signed => {
            // #888: `ld a, h; rlca; and 0x01` (15 T, 3 B when narrowed to u8).
            emit_inst!(asm, Ld, b::r8(Reg8::A), b::r8(Reg8::H)).unwrap();
            emit_inst!(asm, Rlca).unwrap();
            emit_inst!(asm, And, b::imm(1)).unwrap();
            emit_inst!(asm, Ld, b::r8(Reg8::L), b::r8(Reg8::A)).unwrap();
            emit_inst!(asm, Ld, b::r8(Reg8::H), b::imm(0)).unwrap();
        }
        (IrBinOp::Shr, 8..=14) => {
            emit_inst!(asm, Ld, b::r8(Reg8::L), b::r8(Reg8::H)).unwrap();
            emit_inst!(asm, Ld, b::r8(Reg8::A), b::r8(Reg8::H)).unwrap();
            emit_inst!(asm, Add, b::r8(Reg8::A), b::r8(Reg8::A)).unwrap();
            emit_inst!(asm, Sbc, b::r8(Reg8::A), b::r8(Reg8::A)).unwrap();
            emit_inst!(asm, Ld, b::r8(Reg8::H), b::r8(Reg8::A)).unwrap();
            for _ in 0..(k - 8) {
                emit_inst!(asm, Sra, b::r8(Reg8::L)).unwrap();
            }
        }
        (IrBinOp::Shr, 16..) if !signed => {
            emit_inst!(asm, Ld, b::r16(Reg16::HL), b::imm(0)).unwrap();
        }
        (IrBinOp::Shr, 15..) => {
            emit_inst!(asm, Ld, b::r8(Reg8::A), b::r8(Reg8::H)).unwrap();
            emit_inst!(asm, Add, b::r8(Reg8::A), b::r8(Reg8::A)).unwrap();
            emit_inst!(asm, Sbc, b::r8(Reg8::A), b::r8(Reg8::A)).unwrap();
            emit_inst!(asm, Ld, b::r8(Reg8::L), b::r8(Reg8::A)).unwrap();
            emit_inst!(asm, Ld, b::r8(Reg8::H), b::r8(Reg8::A)).unwrap();
        }
        _ => unreachable!(),
    }
}

impl<'a> EmitCtx<'a> {
    pub(in crate::codegen) fn emit_load_hi_byte_a_from(&mut self, v: ValueId) {
        if self.hl_val == Some(v) {
            emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::H)).unwrap();
        } else if let Some(&c) = self.const_vals.get(&v) {
            let b = ((c as u16) >> 8) as u8;
            if b == 0 {
                emit_inst!(self.asm, Xor, b::r8(Reg8::A)).unwrap();
            } else {
                emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::arg(&b)).unwrap();
            }
        } else if self.val_in_reg.get(&v) == Some(&RegLoc::BC) {
            emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::B)).unwrap();
        } else if self.val_in_reg.get(&v) == Some(&RegLoc::DE) {
            emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::D)).unwrap();
        } else if let Some(&(disp, _)) = self.ix_val_loads.get(&v) {
            emit_inst!(
                self.asm,
                Ld,
                b::r8(Reg8::A),
                b::index_arg(crate::lir::IndexReg::IX, b::arg(&(disp + 1)), false)
            )
            .unwrap();
        } else {
            let hi_mem = self.fmt_val_addr_mem(v, 1);
            emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::arg(&hi_mem)).unwrap();
        }
    }

    fn emit_load_masked_u8_term_into_a(&mut self, term: U8PackTerm) -> u16 {
        let orig_bits = self.possible_bits(term.x_v) & 0x00FF;
        let eff_bits = orig_bits & (term.mask8 as u16);
        if eff_bits == 0 || term.k >= 16 {
            emit_inst!(self.asm, Xor, b::r8(Reg8::A)).unwrap();
            return 0;
        }
        if let Some(&c) = self.const_vals.get(&term.x_v) {
            let b = ((c as u16) & (term.mask8 as u16)) as u8;
            if b == 0 {
                emit_inst!(self.asm, Xor, b::r8(Reg8::A)).unwrap();
            } else {
                emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::arg(&b)).unwrap();
            }
            return eff_bits;
        }
        self.emit_load_a_from(term.x_v);
        if (orig_bits & !(term.mask8 as u16)) != 0 {
            if term.mask8 == 0 {
                emit_inst!(self.asm, Xor, b::r8(Reg8::A)).unwrap();
            } else {
                emit_inst!(self.asm, And, b::arg(&term.mask8)).unwrap();
            }
        }
        eff_bits
    }

    fn emit_u8_pack_term_into_hl(&mut self, term: U8PackTerm) {
        let eff_bits = self.possible_bits(term.x_v) & 0x00FF & (term.mask8 as u16);
        let term_bits = if term.k >= 16 {
            0
        } else {
            eff_bits.wrapping_shl(term.k as u32)
        };
        if term_bits == 0 {
            emit_inst!(self.asm, Ld, b::r16(Reg16::HL), b::imm(0)).unwrap();
        } else if (term_bits & 0xFF00) == 0 {
            let eff = self.emit_load_masked_u8_term_into_a(term);
            emit_shift_a_left_const_for_bits(self.asm, term.k, eff);
            emit_inst!(self.asm, Ld, b::r8(Reg8::L), b::r8(Reg8::A)).unwrap();
            emit_inst!(self.asm, Ld, b::r8(Reg8::H), b::imm(0)).unwrap();
        } else if (term_bits & 0x00FF) == 0 {
            let eff = self.emit_load_masked_u8_term_into_a(term);
            emit_shift_a_left_const_for_bits(self.asm, term.k - 8, eff);
            emit_inst!(self.asm, Ld, b::r8(Reg8::H), b::r8(Reg8::A)).unwrap();
            emit_inst!(self.asm, Ld, b::r8(Reg8::L), b::imm(0)).unwrap();
        } else {
            let _eff = self.emit_load_masked_u8_term_into_a(term);
            emit_u8_shl16_from_a(self.asm, term.k, false);
        }
    }

    fn emit_load_u8_term_direct_reg(&mut self, reg_dst: &str, term: U8PackTerm) -> bool {
        let orig_bits = self.possible_bits(term.x_v) & 0x00FF;
        if (orig_bits & !(term.mask8 as u16)) != 0 || self.const_vals.contains_key(&term.x_v) {
            return false;
        }
        if let Some(&reg) = self.val_in_reg.get(&term.x_v) {
            emit_inst!(self.asm, Ld, b::arg(&reg_dst), b::arg(&reg.reg8_name())).unwrap();
            true
        } else if let Some(&(disp, _)) = self.ix_val_loads.get(&term.x_v) {
            emit_inst!(
                self.asm,
                Ld,
                b::arg(&reg_dst),
                b::index_arg(crate::lir::IndexReg::IX, b::arg(&disp), false)
            )
            .unwrap();
            true
        } else {
            false
        }
    }

    fn emit_u8_term_into_de(&mut self, term: U8PackTerm) {
        let x_bits = self.possible_bits(term.x_v) & 0x00FF & (term.mask8 as u16);
        let term_bits = if term.k >= 16 {
            0
        } else {
            x_bits.wrapping_shl(term.k as u32)
        };
        if term_bits == 0 {
            return;
        }
        if (term_bits & 0xFF00) == 0 {
            if !self.de_e_init && term.k == 0 && self.emit_load_u8_term_direct_reg("e", term) {
                self.de_e_init = true;
                return;
            }
            let eff = self.emit_load_masked_u8_term_into_a(term);
            emit_shift_a_left_const_for_bits(self.asm, term.k, eff);
            if self.de_e_init {
                emit_inst!(self.asm, Or, b::r8(Reg8::E)).unwrap();
            }
            emit_inst!(self.asm, Ld, b::r8(Reg8::E), b::r8(Reg8::A)).unwrap();
            self.de_e_init = true;
        } else if (term_bits & 0x00FF) == 0 {
            if !self.de_d_init && term.k == 8 && self.emit_load_u8_term_direct_reg("d", term) {
                self.de_d_init = true;
                return;
            }
            let eff = self.emit_load_masked_u8_term_into_a(term);
            emit_shift_a_left_const_for_bits(self.asm, term.k - 8, eff);
            if self.de_d_init {
                emit_inst!(self.asm, Or, b::r8(Reg8::D)).unwrap();
            }
            emit_inst!(self.asm, Ld, b::r8(Reg8::D), b::r8(Reg8::A)).unwrap();
            self.de_d_init = true;
        } else {
            let _eff = self.emit_load_masked_u8_term_into_a(term);
            match (self.de_d_init, self.de_e_init) {
                (false, false) => {
                    emit_u8_shl16_from_a(self.asm, term.k, false);
                    emit_inst!(self.asm, Ex, b::r16(Reg16::DE), b::r16(Reg16::HL)).unwrap();
                }
                (true, true) => {
                    emit_u8_shl16_from_a(self.asm, term.k, true);
                    emit_inst!(self.asm, Ex, b::r16(Reg16::DE), b::r16(Reg16::HL)).unwrap();
                }
                (false, true) => {
                    emit_u8_shl16_from_a(self.asm, term.k, false);
                    emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::L)).unwrap();
                    emit_inst!(self.asm, Or, b::r8(Reg8::E)).unwrap();
                    emit_inst!(self.asm, Ld, b::r8(Reg8::E), b::r8(Reg8::A)).unwrap();
                    emit_inst!(self.asm, Ld, b::r8(Reg8::D), b::r8(Reg8::H)).unwrap();
                }
                (true, false) => {
                    emit_u8_shl16_from_a(self.asm, term.k, false);
                    emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::H)).unwrap();
                    emit_inst!(self.asm, Or, b::r8(Reg8::D)).unwrap();
                    emit_inst!(self.asm, Ld, b::r8(Reg8::D), b::r8(Reg8::A)).unwrap();
                    emit_inst!(self.asm, Ld, b::r8(Reg8::E), b::r8(Reg8::L)).unwrap();
                }
            }
            self.de_d_init = true;
            self.de_e_init = true;
        }
    }

    fn emit_other16_into_de(&mut self, val: ValueId) {
        let bits = self.possible_bits(val);
        if bits == 0 {
            return;
        }
        let non_addr = !self.const_addrs.contains_key(&val) && !self.rom_addrs.contains_key(&val);
        if (bits & 0xFF00) == 0 && non_addr {
            self.emit_load_a_from(val);
            if self.de_e_init {
                emit_inst!(self.asm, Or, b::r8(Reg8::E)).unwrap();
            }
            emit_inst!(self.asm, Ld, b::r8(Reg8::E), b::r8(Reg8::A)).unwrap();
            self.de_e_init = true;
        } else if (bits & 0x00FF) == 0
            && non_addr
            && self.ix_val_loads.get(&val).is_none_or(|&(d, _)| d <= 126)
        {
            self.emit_load_hi_byte_a_from(val);
            if self.de_d_init {
                emit_inst!(self.asm, Or, b::r8(Reg8::D)).unwrap();
            }
            emit_inst!(self.asm, Ld, b::r8(Reg8::D), b::r8(Reg8::A)).unwrap();
            self.de_d_init = true;
        } else if !self.de_d_init && !self.de_e_init {
            self.emit_load_de_from(val);
            self.de_d_init = true;
            self.de_e_init = true;
        } else {
            self.emit_load_hl_from(val);
            if self.de_e_init {
                emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::L)).unwrap();
                emit_inst!(self.asm, Or, b::r8(Reg8::E)).unwrap();
                emit_inst!(self.asm, Ld, b::r8(Reg8::E), b::r8(Reg8::A)).unwrap();
            } else {
                emit_inst!(self.asm, Ld, b::r8(Reg8::E), b::r8(Reg8::L)).unwrap();
            }
            if self.de_d_init {
                emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::H)).unwrap();
                emit_inst!(self.asm, Or, b::r8(Reg8::D)).unwrap();
                emit_inst!(self.asm, Ld, b::r8(Reg8::D), b::r8(Reg8::A)).unwrap();
            } else {
                emit_inst!(self.asm, Ld, b::r8(Reg8::D), b::r8(Reg8::H)).unwrap();
            }
            self.de_d_init = true;
            self.de_e_init = true;
        }
    }

    pub(super) fn emit_bitpack_action(&mut self, dst: ValueId, action: BitPackAction) {
        let clobber_de_tracking = |ctx: &mut Self| {
            ctx.val_in_reg
                .retain(|_, &mut vr| !vr.mask().intersects(crate::regalloc::RegMask::DE));
            ctx.index_cse.retain(|(_, ik, _), _| match *ik {
                super::IndexKey::Reg(rk) => !rk.mask().intersects(crate::regalloc::RegMask::DE),
                super::IndexKey::Mem(..) | super::IndexKey::Const(_) => true,
            });
        };
        match action {
            BitPackAction::U8Term { pre_other, term } => {
                if let Some(other) = pre_other {
                    self.emit_other16_into_de(other);
                    clobber_de_tracking(self);
                }
                self.emit_u8_term_into_de(term);
                clobber_de_tracking(self);
            }
            BitPackAction::Other16 { val, val2 } => {
                self.emit_other16_into_de(val);
                clobber_de_tracking(self);
                if let Some(v2) = val2 {
                    self.emit_other16_into_de(v2);
                    clobber_de_tracking(self);
                }
            }
            BitPackAction::Finish {
                tail_u8,
                tail_other1,
                tail_other2,
                const_lo,
                const_hi,
            } => {
                if let Some(term) = tail_u8 {
                    let x_bits = self.possible_bits(term.x_v) & 0x00FF & (term.mask8 as u16);
                    let term_bits = if term.k >= 16 {
                        0
                    } else {
                        x_bits.wrapping_shl(term.k as u32)
                    };
                    if term_bits != 0 && (term_bits & 0xFF00) == 0 {
                        if !self.de_e_init
                            && const_lo == 0
                            && term.k == 0
                            && self.emit_load_u8_term_direct_reg("l", term)
                        {
                            // L loaded directly
                        } else {
                            let eff = self.emit_load_masked_u8_term_into_a(term);
                            emit_shift_a_left_const_for_bits(self.asm, term.k, eff);
                            if self.de_e_init {
                                emit_inst!(self.asm, Or, b::r8(Reg8::E)).unwrap();
                            }
                            if const_lo == 0xFF {
                                emit_inst!(self.asm, Ld, b::r8(Reg8::L), b::imm(0xFF)).unwrap();
                            } else {
                                if const_lo != 0 {
                                    emit_inst!(self.asm, Or, b::arg(&const_lo)).unwrap();
                                }
                                emit_inst!(self.asm, Ld, b::r8(Reg8::L), b::r8(Reg8::A)).unwrap();
                            }
                        }
                        emit_finish_byte_into_reg(self.asm, "h", "d", self.de_d_init, const_hi);
                        self.de_d_init = false;
                        self.de_e_init = false;
                        self.emit_store_dst_hl(dst);
                        return;
                    }
                    if term_bits != 0 && (term_bits & 0x00FF) == 0 {
                        if !self.de_d_init
                            && const_hi == 0
                            && term.k == 8
                            && self.emit_load_u8_term_direct_reg("h", term)
                        {
                            // H loaded directly
                        } else {
                            let eff = self.emit_load_masked_u8_term_into_a(term);
                            emit_shift_a_left_const_for_bits(self.asm, term.k - 8, eff);
                            if self.de_d_init {
                                emit_inst!(self.asm, Or, b::r8(Reg8::D)).unwrap();
                            }
                            if const_hi == 0xFF {
                                emit_inst!(self.asm, Ld, b::r8(Reg8::H), b::imm(0xFF)).unwrap();
                            } else {
                                if const_hi != 0 {
                                    emit_inst!(self.asm, Or, b::arg(&const_hi)).unwrap();
                                }
                                emit_inst!(self.asm, Ld, b::r8(Reg8::H), b::r8(Reg8::A)).unwrap();
                            }
                        }
                        emit_finish_byte_into_reg(self.asm, "l", "e", self.de_e_init, const_lo);
                        self.de_d_init = false;
                        self.de_e_init = false;
                        self.emit_store_dst_hl(dst);
                        return;
                    }
                    if term_bits != 0 {
                        let _eff = self.emit_load_masked_u8_term_into_a(term);
                        match (self.de_d_init, self.de_e_init) {
                            (false, false) => emit_u8_shl16_from_a(self.asm, term.k, false),
                            (true, true) => emit_u8_shl16_from_a(self.asm, term.k, true),
                            (false, true) => {
                                emit_inst!(self.asm, Ld, b::r8(Reg8::D), b::imm(0)).unwrap();
                                emit_u8_shl16_from_a(self.asm, term.k, true);
                            }
                            (true, false) => {
                                emit_inst!(self.asm, Ld, b::r8(Reg8::E), b::imm(0)).unwrap();
                                emit_u8_shl16_from_a(self.asm, term.k, true);
                            }
                        }
                        emit_apply_const_to_hl_byte(self.asm, "l", const_lo);
                        emit_apply_const_to_hl_byte(self.asm, "h", const_hi);
                        self.de_d_init = false;
                        self.de_e_init = false;
                        self.emit_store_dst_hl(dst);
                        return;
                    }
                } else if let Some(other1) = tail_other1 {
                    if tail_other2.is_none()
                        && !self.de_d_init
                        && !self.de_e_init
                        && const_lo == 0
                        && const_hi == 0
                    {
                        self.emit_load_hl_from(other1);
                        self.de_d_init = false;
                        self.de_e_init = false;
                        self.emit_store_dst_hl(dst);
                        return;
                    }
                    self.emit_other16_into_de(other1);
                    if let Some(other2) = tail_other2 {
                        self.emit_other16_into_de(other2);
                    }
                }

                if self.de_d_init && self.de_e_init && const_lo == 0 && const_hi == 0 {
                    emit_inst!(self.asm, Ex, b::r16(Reg16::DE), b::r16(Reg16::HL)).unwrap();
                } else if !self.de_d_init && !self.de_e_init {
                    let w = ((const_hi as u16) << 8) | (const_lo as u16);
                    emit_inst!(self.asm, Ld, b::r16(Reg16::HL), b::arg(&w)).unwrap();
                } else {
                    emit_finish_byte_into_reg(self.asm, "l", "e", self.de_e_init, const_lo);
                    emit_finish_byte_into_reg(self.asm, "h", "d", self.de_d_init, const_hi);
                }
                self.de_d_init = false;
                self.de_e_init = false;
                self.emit_store_dst_hl(dst);
            }
        }
    }

    fn emit_signed_lt_branch(
        &mut self,
        fname: &str,
        want_lt: bool,
        then_bb: BlockId,
        else_bb: BlockId,
        next_bb_id: Option<BlockId>,
    ) {
        let ovf_lbl = self.fresh_label("cmp_ovf");
        if next_bb_id == Some(then_bb) {
            let no_ovf_false = if want_lt { "p" } else { "m" };
            let ovf_false = if want_lt { "m" } else { "p" };
            emit_inst!(self.asm, Jp, b::symbol("pe".to_string()), b::arg(&ovf_lbl)).unwrap();
            emit_inst!(
                self.asm,
                Jp,
                b::arg(&no_ovf_false),
                b::symbol(format!("{}_bb{}", fname, else_bb))
            )
            .unwrap();
            self.tail_cold_stubs
                .emit_item(crate::lir::LirItem::Label(ovf_lbl.to_string()))
                .unwrap();
            emit_inst!(
                self.tail_cold_stubs,
                Jp,
                b::arg(&ovf_false),
                b::symbol(format!("{}_bb{}", fname, else_bb))
            )
            .unwrap();
            emit_inst!(
                self.tail_cold_stubs,
                Jp,
                b::symbol(format!("{}_bb{}", fname, then_bb))
            )
            .unwrap();
        } else {
            let no_ovf_true = if want_lt { "m" } else { "p" };
            let ovf_true = if want_lt { "p" } else { "m" };
            emit_inst!(self.asm, Jp, b::symbol("pe".to_string()), b::arg(&ovf_lbl)).unwrap();
            emit_inst!(
                self.asm,
                Jp,
                b::arg(&no_ovf_true),
                b::symbol(format!("{}_bb{}", fname, then_bb))
            )
            .unwrap();
            if next_bb_id != Some(else_bb) {
                emit_inst!(self.asm, Jp, b::symbol(format!("{}_bb{}", fname, else_bb))).unwrap();
            }
            self.tail_cold_stubs
                .emit_item(crate::lir::LirItem::Label(ovf_lbl.to_string()))
                .unwrap();
            emit_inst!(
                self.tail_cold_stubs,
                Jp,
                b::arg(&ovf_true),
                b::symbol(format!("{}_bb{}", fname, then_bb))
            )
            .unwrap();
            emit_inst!(
                self.tail_cold_stubs,
                Jp,
                b::symbol(format!("{}_bb{}", fname, else_bb))
            )
            .unwrap();
        }
    }

    fn emit_signed_lt_bool(&mut self, want_lt: bool, dst: ValueId) {
        let ovf_lbl = self.fresh_label("cmp_ovf");
        let false_lbl = self.fresh_label("cmp_f");
        let done_lbl = self.fresh_label("cmp");
        let no_ovf_true = if want_lt { "m" } else { "p" };
        let ovf_true = if want_lt { "p" } else { "m" };
        emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::imm(1)).unwrap();
        emit_inst!(self.asm, Jp, b::symbol("pe".to_string()), b::arg(&ovf_lbl)).unwrap();
        emit_inst!(self.asm, Jp, b::arg(&no_ovf_true), b::arg(&done_lbl)).unwrap();
        self.asm
            .emit_item(crate::lir::LirItem::Label(false_lbl.to_string()))
            .unwrap();
        emit_inst!(self.asm, Xor, b::r8(Reg8::A)).unwrap();
        self.asm
            .emit_item(crate::lir::LirItem::Label(done_lbl.to_string()))
            .unwrap();
        self.emit_store_dst_a(dst);

        self.tail_cold_stubs
            .emit_item(crate::lir::LirItem::Label(ovf_lbl.to_string()))
            .unwrap();
        emit_inst!(
            self.tail_cold_stubs,
            Jp,
            b::arg(&ovf_true),
            b::arg(&done_lbl)
        )
        .unwrap();
        emit_inst!(self.tail_cold_stubs, Jp, b::arg(&false_lbl)).unwrap();
    }

    /// Matches signed `i16` ordered comparisons reducible to an exact signed high-byte `H`
    /// comparison against `h_k` (`want_lt`: `H < h_k`, otherwise `H >= h_k`):
    /// - `x < K` / `x >= K` when `(K & 0x00FF) == 0` (`h_k = (K >> 8) as i8`)
    /// - `x <= M` / `x > M` when `M < i16::MAX` and `((M + 1) & 0x00FF) == 0` (`h_k = ((M + 1) >> 8) as i8`)
    fn match_unsigned_u16_high_byte_cmp(
        &self,
        op: IrBinOp,
        lhs: ValueId,
        rhs: ValueId,
    ) -> Option<(ValueId, bool, u8)> {
        let (norm_op, var_v, c_raw) =
            if self.const_vals.contains_key(&lhs) && !self.const_vals.contains_key(&rhs) {
                let flipped = match op {
                    IrBinOp::Eq => IrBinOp::Eq,
                    IrBinOp::Ne => IrBinOp::Ne,
                    IrBinOp::Lt => IrBinOp::Gt,
                    IrBinOp::Le => IrBinOp::Ge,
                    IrBinOp::Gt => IrBinOp::Lt,
                    IrBinOp::Ge => IrBinOp::Le,
                    _ => return None,
                };
                (flipped, rhs, *self.const_vals.get(&lhs)?)
            } else {
                (op, lhs, *self.const_vals.get(&rhs)?)
            };
        if self.const_addrs.contains_key(&var_v) || self.rom_addrs.contains_key(&var_v) {
            return None;
        }
        let c_u16 = u16::try_from(c_raw).ok()?;
        match norm_op {
            IrBinOp::Lt | IrBinOp::Ge if c_u16 & 0x00FF == 0 && c_u16 != 0 => {
                Some((var_v, norm_op == IrBinOp::Lt, (c_u16 >> 8) as u8))
            }
            IrBinOp::Le | IrBinOp::Gt if c_u16 & 0x00FF == 0x00FF && c_u16 != 0xFFFF => {
                Some((var_v, norm_op == IrBinOp::Le, ((c_u16 >> 8) + 1) as u8))
            }
            _ => None,
        }
    }

    /// Matches unsigned 32-bit comparisons whose boundary lies on a 65536-element boundary,
    /// so the result depends solely on the high 16-bit word (#407):
    /// - `x <= 0xFFFF` / `x < 0x10000` -> `hi == 0` (`want_lt = true, hi_k = 1`)
    /// - `x > 0xFFFF` / `x >= 0x10000` -> `hi != 0` (`want_lt = false, hi_k = 1`)
    /// - general `x < (K << 16)` / `x <= ((K << 16) - 1)` -> `hi < K`
    pub(super) fn match_unsigned_u32_high_word_cmp(
        &self,
        op: IrBinOp,
        lhs: ValueId,
        rhs: ValueId,
    ) -> Option<(ValueId, bool, u16)> {
        let (norm_op, var_v, c_raw) =
            if self.const_vals.contains_key(&lhs) && !self.const_vals.contains_key(&rhs) {
                let flipped = match op {
                    IrBinOp::Eq => IrBinOp::Eq,
                    IrBinOp::Ne => IrBinOp::Ne,
                    IrBinOp::Lt => IrBinOp::Gt,
                    IrBinOp::Le => IrBinOp::Ge,
                    IrBinOp::Gt => IrBinOp::Lt,
                    IrBinOp::Ge => IrBinOp::Le,
                    _ => return None,
                };
                (flipped, rhs, *self.const_vals.get(&lhs)?)
            } else {
                (op, lhs, *self.const_vals.get(&rhs)?)
            };
        let c_u32 = u32::try_from(c_raw).ok()?;
        match norm_op {
            IrBinOp::Lt | IrBinOp::Ge if c_u32 & 0xFFFF == 0 && c_u32 != 0 => {
                Some((var_v, norm_op == IrBinOp::Lt, (c_u32 >> 16) as u16))
            }
            IrBinOp::Le | IrBinOp::Gt if c_u32 & 0xFFFF == 0xFFFF && c_u32 != 0xFFFF_FFFF => {
                Some((var_v, norm_op == IrBinOp::Le, ((c_u32 >> 16) + 1) as u16))
            }
            _ => None,
        }
    }

    fn emit_load_high_byte_to_a(&mut self, var_v: ValueId) {
        if let Some(&cv) = self.const_vals.get(&var_v) {
            let hb = ((cv as u16) >> 8) as u8;
            emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::arg(&hb)).unwrap();
        } else if self.hl_val == Some(var_v) {
            emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::H)).unwrap();
        } else if self.val_in_reg.get(&var_v) == Some(&RegLoc::BC) {
            emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::B)).unwrap();
        } else if self.val_in_reg.get(&var_v) == Some(&RegLoc::DE) {
            emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::D)).unwrap();
        } else if let Some(&(disp, _)) = self.ix_val_loads.get(&var_v)
            && let Some(hi_d) = disp.checked_add(1)
        {
            emit_inst!(
                self.asm,
                Ld,
                b::r8(Reg8::A),
                b::index_arg(crate::lir::IndexReg::IX, b::arg(&hi_d), false)
            )
            .unwrap();
        } else {
            self.emit_load_hl_from(var_v);
            emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::H)).unwrap();
        }
    }

    fn match_signed_i16_high_byte_cmp(
        &self,
        op: IrBinOp,
        lhs: ValueId,
        rhs: ValueId,
    ) -> Option<(ValueId, bool, i8)> {
        let (norm_op, var_v, c_raw) =
            if self.const_vals.contains_key(&lhs) && !self.const_vals.contains_key(&rhs) {
                let flipped = match op {
                    IrBinOp::Eq => IrBinOp::Eq,
                    IrBinOp::Ne => IrBinOp::Ne,
                    IrBinOp::Lt => IrBinOp::Gt,
                    IrBinOp::Le => IrBinOp::Ge,
                    IrBinOp::Gt => IrBinOp::Lt,
                    IrBinOp::Ge => IrBinOp::Le,
                    _ => return None,
                };
                (flipped, rhs, *self.const_vals.get(&lhs)?)
            } else {
                (op, lhs, *self.const_vals.get(&rhs)?)
            };
        if self.const_addrs.contains_key(&var_v) || self.rom_addrs.contains_key(&var_v) {
            return None;
        }
        let c_i16 = c_raw as i16;
        match norm_op {
            IrBinOp::Lt | IrBinOp::Ge if (c_i16 as u16) & 0x00FF == 0 => {
                Some((var_v, norm_op == IrBinOp::Lt, (c_i16 >> 8) as i8))
            }
            IrBinOp::Le | IrBinOp::Gt if c_i16 < i16::MAX && ((c_i16 + 1) as u16) & 0x00FF == 0 => {
                Some((var_v, norm_op == IrBinOp::Le, ((c_i16 + 1) >> 8) as i8))
            }
            _ => None,
        }
    }

    fn emit_signed_i16_high_byte_xor_cp(&mut self, var_v: ValueId, h_k: i8) {
        if let Some(&cv) = self.const_vals.get(&var_v) {
            let hb = (((cv as i16) >> 8) as u8) ^ 0x80;
            emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::arg(&hb)).unwrap();
        } else {
            if self.val_in_reg.get(&var_v) == Some(&RegLoc::BC) {
                emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::B)).unwrap();
            } else if self.val_in_reg.get(&var_v) == Some(&RegLoc::DE) {
                emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::D)).unwrap();
            } else if let Some(&(disp, _)) = self.ix_val_loads.get(&var_v)
                && let Some(hi_d) = disp.checked_add(1)
            {
                emit_inst!(
                    self.asm,
                    Ld,
                    b::r8(Reg8::A),
                    b::index_arg(crate::lir::IndexReg::IX, b::arg(&hi_d), false)
                )
                .unwrap();
            } else {
                let hi_mem = self.fmt_val_addr_mem(var_v, 1);
                emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::arg(&hi_mem)).unwrap();
            }
            emit_inst!(self.asm, Xor, b::imm(0x80)).unwrap();
        }
        let cb = (h_k as u8) ^ 0x80;
        emit_inst!(self.asm, Cp, b::arg(&cb)).unwrap();
    }

    /// Matches signed 16-bit constant comparisons whose boundary sits immediately above a
    /// `lo == 0x00` non-zero multiple of 256 (`x > C` / `x <= C` with `C = h_k << 8`, `h_k != 0`,
    /// or `x >= C + 1` / `x < C + 1`), returning `(var_v, want_gt, h_k)` (#546).
    ///
    /// Unlike `match_signed_i16_high_byte_cmp`, these require checking `lo != 0` when `hi == h_k`,
    /// so we lower them to a 9-byte branchless byte-level sequence (`CF = (var_v > (h_k << 8))`)
    /// instead of a 15-byte inline `sbc hl, de; jp pe, _cmp_ovf_` sequence with overflow stub.
    pub(super) fn match_signed_i16_lo0_gt_cmp(
        &self,
        op: IrBinOp,
        lhs: ValueId,
        rhs: ValueId,
    ) -> Option<(ValueId, bool, i8)> {
        let (norm_op, var_v, c_raw) =
            if self.const_vals.contains_key(&lhs) && !self.const_vals.contains_key(&rhs) {
                let flipped = match op {
                    IrBinOp::Lt => IrBinOp::Gt,
                    IrBinOp::Le => IrBinOp::Ge,
                    IrBinOp::Gt => IrBinOp::Lt,
                    IrBinOp::Ge => IrBinOp::Le,
                    _ => return None,
                };
                (flipped, rhs, *self.const_vals.get(&lhs)?)
            } else if self.const_vals.contains_key(&rhs) && !self.const_vals.contains_key(&lhs) {
                (op, lhs, *self.const_vals.get(&rhs)?)
            } else {
                return None;
            };
        if self.const_addrs.contains_key(&var_v) || self.rom_addrs.contains_key(&var_v) {
            return None;
        }
        let c_i16 = c_raw as i16;
        match norm_op {
            IrBinOp::Gt | IrBinOp::Le if c_i16 != 0 && (c_i16 as u16) & 0x00FF == 0 => {
                Some((var_v, norm_op == IrBinOp::Gt, (c_i16 >> 8) as i8))
            }
            IrBinOp::Ge | IrBinOp::Lt
                if c_i16 > i16::MIN && (c_i16 - 1) != 0 && ((c_i16 - 1) as u16) & 0x00FF == 0 =>
            {
                Some((var_v, norm_op == IrBinOp::Ge, ((c_i16 - 1) >> 8) as i8))
            }
            _ => None,
        }
    }

    /// Computes unsigned borrow `CF = ((h_k << 8) < var_v)` (exact for all `i16` values) in 9 B
    /// without touching `BC`, `DE`, `IX`, or `IY` (#546):
    /// `H = hi ^ 0x80; CF1 = (0 - lo != 0); CF = ((h_k ^ 0x80) - H - CF1 < 0)`.
    pub(super) fn emit_signed_i16_lo0_gt_flags(&mut self, var_v: ValueId, h_k: i8) {
        let cb = (h_k as u8) ^ 0x80;
        if self.val_in_reg.get(&var_v) == Some(&RegLoc::BC) {
            emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::B)).unwrap();
            emit_inst!(self.asm, Xor, b::imm(0x80)).unwrap();
            emit_inst!(self.asm, Ld, b::r8(Reg8::H), b::r8(Reg8::A)).unwrap();
            emit_inst!(self.asm, Xor, b::r8(Reg8::A)).unwrap();
            emit_inst!(self.asm, Sub, b::r8(Reg8::C)).unwrap();
        } else if self.val_in_reg.get(&var_v) == Some(&RegLoc::DE) {
            emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::D)).unwrap();
            emit_inst!(self.asm, Xor, b::imm(0x80)).unwrap();
            emit_inst!(self.asm, Ld, b::r8(Reg8::H), b::r8(Reg8::A)).unwrap();
            emit_inst!(self.asm, Xor, b::r8(Reg8::A)).unwrap();
            emit_inst!(self.asm, Sub, b::r8(Reg8::E)).unwrap();
        } else if let Some(&(disp, _)) = self.ix_val_loads.get(&var_v)
            && index_disp_fits(disp, 2)
        {
            emit_inst!(
                self.asm,
                Ld,
                b::r8(Reg8::A),
                b::index_arg(crate::lir::IndexReg::IX, b::arg(&(disp + 1)), false)
            )
            .unwrap();
            emit_inst!(self.asm, Xor, b::imm(0x80)).unwrap();
            emit_inst!(self.asm, Ld, b::r8(Reg8::H), b::r8(Reg8::A)).unwrap();
            emit_inst!(self.asm, Xor, b::r8(Reg8::A)).unwrap();
            emit_inst!(
                self.asm,
                Sub,
                b::index_arg(crate::lir::IndexReg::IX, b::arg(&disp), false)
            )
            .unwrap();
        } else {
            self.emit_load_hl_from(var_v);
            emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::H)).unwrap();
            emit_inst!(self.asm, Xor, b::imm(0x80)).unwrap();
            emit_inst!(self.asm, Ld, b::r8(Reg8::H), b::r8(Reg8::A)).unwrap();
            emit_inst!(self.asm, Xor, b::r8(Reg8::A)).unwrap();
            emit_inst!(self.asm, Sub, b::r8(Reg8::L)).unwrap();
        }
        emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::arg(&cb)).unwrap();
        emit_inst!(self.asm, Sbc, b::r8(Reg8::A), b::r8(Reg8::H)).unwrap();
        self.clear_hl_tracking();
    }

    /// Lowers `A == 0` (`want_zero = true`) or `A != 0` (`want_zero = false`) into a branchless
    /// 5-byte `0/1` boolean in `A` and stores it to `dst` (#548).
    /// When `want_zero == false` and `dst` is only consumed by truthiness tests (`Branch` /
    /// branch-only `bool` local slots, #572), keeps `A`'s raw truthiness (`0` vs non-zero)
    /// and skips `add a, 0xFF; ld a, 0x00; rla` (-5 B, -18 T).
    pub(super) fn emit_a_zero_bool(&mut self, want_zero: bool, dst: ValueId) {
        if !want_zero && self.truthy_only_bools.contains(&dst) {
            self.emit_store_dst_a(dst);
            return;
        }
        if want_zero {
            emit_inst!(self.asm, Cp, b::imm(1)).unwrap();
        } else {
            emit_inst!(self.asm, Add, b::r8(Reg8::A), b::imm(0xFF)).unwrap();
        }
        emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::imm(0)).unwrap();
        emit_inst!(self.asm, Rla).unwrap();
        self.emit_store_dst_a(dst);
    }

    /// Loads the low byte of a 16-bit value into `A` without touching `HL` when possible (#572).
    pub(super) fn emit_load_lo_byte_a_from(&mut self, var_v: ValueId) {
        if let Some(&cv) = self.const_vals.get(&var_v) {
            let lb = (cv & 0xFF) as u8;
            if lb == 0 {
                emit_inst!(self.asm, Xor, b::r8(Reg8::A)).unwrap();
            } else {
                emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::arg(&lb)).unwrap();
            }
        } else if self.hl_val == Some(var_v) {
            emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::L)).unwrap();
        } else if self.val_in_reg.get(&var_v) == Some(&RegLoc::BC) {
            emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::C)).unwrap();
        } else if self.val_in_reg.get(&var_v) == Some(&RegLoc::DE) {
            emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::E)).unwrap();
        } else if let Some(&(disp, _)) = self.ix_val_loads.get(&var_v) {
            emit_inst!(
                self.asm,
                Ld,
                b::r8(Reg8::A),
                b::index_arg(crate::lir::IndexReg::IX, b::arg(&disp), false)
            )
            .unwrap();
        } else {
            let lo_mem = self.fmt_val_addr_mem(var_v, 0);
            emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::arg(&lo_mem)).unwrap();
        }
    }

    fn emit_load_i16_hi_byte_to_a(&mut self, var_v: ValueId) {
        if let Some(&cv) = self.const_vals.get(&var_v) {
            let hb = ((cv as u16) >> 8) as u8;
            emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::arg(&hb)).unwrap();
        } else if self.hl_val == Some(var_v) {
            emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::H)).unwrap();
        } else if self.val_in_reg.get(&var_v) == Some(&RegLoc::BC) {
            emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::B)).unwrap();
        } else if self.val_in_reg.get(&var_v) == Some(&RegLoc::DE) {
            emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::D)).unwrap();
        } else if let Some(&(disp, _)) = self.ix_val_loads.get(&var_v)
            && let Some(hi_d) = disp.checked_add(1)
        {
            emit_inst!(
                self.asm,
                Ld,
                b::r8(Reg8::A),
                b::index_arg(crate::lir::IndexReg::IX, b::arg(&hi_d), false)
            )
            .unwrap();
        } else if !self.const_addrs.contains_key(&var_v)
            && !self.rom_addrs.contains_key(&var_v)
            && !self.ix_addrs.contains_key(&var_v)
            && !self.iy_addrs.contains_key(&var_v)
            && !self.outer_ix_addrs.contains_key(&var_v)
        {
            let hi_mem = self.fmt_val_addr_mem(var_v, 1);
            emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::arg(&hi_mem)).unwrap();
        } else {
            self.emit_load_hl_from(var_v);
            emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::H)).unwrap();
        }
    }

    /// Sets `CF = 1` iff signed 16-bit `d0` and `d1` have opposite signs (`(hi(d0) ^ hi(d1)) & 0x80 != 0`) (#548).
    pub(super) fn emit_signed_i16_sign_diff_flags(&mut self, d0: ValueId, d1: ValueId) {
        let is_direct_xor = |v: ValueId| {
            self.const_vals.contains_key(&v)
                || matches!(self.val_in_reg.get(&v), Some(RegLoc::BC | RegLoc::DE))
                || self
                    .ix_val_loads
                    .get(&v)
                    .is_some_and(|&(d, _)| d.checked_add(1).is_some())
        };
        let (a_v, b_v) = if !is_direct_xor(d1) && is_direct_xor(d0) {
            (d1, d0)
        } else {
            (d0, d1)
        };
        if let Some(&cv) = self.const_vals.get(&b_v) {
            let hb = ((cv as u16) >> 8) as u8;
            self.emit_load_i16_hi_byte_to_a(a_v);
            if (hb & 0x80) != 0 {
                emit_inst!(self.asm, Xor, b::imm(0x80)).unwrap();
            }
        } else if self.val_in_reg.get(&b_v) == Some(&RegLoc::BC) {
            self.emit_load_i16_hi_byte_to_a(a_v);
            emit_inst!(self.asm, Xor, b::r8(Reg8::B)).unwrap();
        } else if self.val_in_reg.get(&b_v) == Some(&RegLoc::DE) {
            self.emit_load_i16_hi_byte_to_a(a_v);
            emit_inst!(self.asm, Xor, b::r8(Reg8::D)).unwrap();
        } else if let Some(&(disp, _)) = self.ix_val_loads.get(&b_v)
            && let Some(hi_d) = disp.checked_add(1)
        {
            self.emit_load_i16_hi_byte_to_a(a_v);
            emit_inst!(
                self.asm,
                Xor,
                b::index_arg(crate::lir::IndexReg::IX, b::arg(&hi_d), false)
            )
            .unwrap();
        } else {
            self.emit_load_i16_hi_byte_to_a(b_v);
            emit_inst!(self.asm, Ld, b::r8(Reg8::D), b::r8(Reg8::A)).unwrap();
            self.emit_load_i16_hi_byte_to_a(a_v);
            emit_inst!(self.asm, Xor, b::r8(Reg8::D)).unwrap();
        }
        emit_inst!(self.asm, Add, b::r8(Reg8::A), b::r8(Reg8::A)).unwrap();
    }

    fn emit_bool_from_cc(&mut self, cc: &str, dst: ValueId) {
        match cc {
            "c" => {
                emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::imm(0)).unwrap();
                emit_inst!(self.asm, Rla).unwrap();
            }
            "nc" => {
                emit_inst!(self.asm, Ccf).unwrap();
                emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::imm(0)).unwrap();
                emit_inst!(self.asm, Rla).unwrap();
            }
            _ => {
                let done = self.fresh_label("cmp");
                emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::imm(1)).unwrap();
                emit_inst!(self.asm, Jr, b::arg(&cc), b::arg(&done)).unwrap();
                emit_inst!(self.asm, Xor, b::r8(Reg8::A)).unwrap();
                self.asm
                    .emit_item(crate::lir::LirItem::Label(done.to_string()))
                    .unwrap();
            }
        }
        self.emit_store_dst_a(dst);
    }

    /// Sets Z flag iff 16-bit `var_v == 0`, folding fused `(a | b | c | ...) == 0`
    /// chains directly into an 8-bit `A` OR-chain (`ld a, (ix+d); or (ix+d+1); ...`).
    fn emit_or_zero_16_var(&mut self, var_v: ValueId) {
        if let Some(leaves) = self.fused_bitor_zero_leaves.get(&var_v) {
            let mut first = true;
            for &leaf in leaves {
                if let Some(&c) = self.const_vals.get(&leaf) {
                    let w = c as u16;
                    let lo = (w & 0xFF) as u8;
                    let hi = (w >> 8) as u8;
                    let combined = lo | hi;
                    if first {
                        if combined == 0 {
                            emit_inst!(self.asm, Xor, b::r8(Reg8::A)).unwrap();
                        } else {
                            emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::arg(&combined)).unwrap();
                            emit_inst!(self.asm, Or, b::r8(Reg8::A)).unwrap();
                        }
                        first = false;
                    } else if combined != 0 {
                        emit_inst!(self.asm, Or, b::arg(&combined)).unwrap();
                    }
                } else if let Some(&(disp, _)) = self.ix_val_loads.get(&leaf)
                    && disp <= 126
                {
                    if first {
                        emit_inst!(
                            self.asm,
                            Ld,
                            b::r8(Reg8::A),
                            b::index_arg(crate::lir::IndexReg::IX, b::arg(&disp), false)
                        )
                        .unwrap();
                        emit_inst!(
                            self.asm,
                            Or,
                            b::index_arg(crate::lir::IndexReg::IX, b::arg(&(disp + 1)), false,)
                        )
                        .unwrap();
                        first = false;
                    } else {
                        emit_inst!(
                            self.asm,
                            Or,
                            b::index_arg(crate::lir::IndexReg::IX, b::arg(&disp), false,)
                        )
                        .unwrap();
                        emit_inst!(
                            self.asm,
                            Or,
                            b::index_arg(crate::lir::IndexReg::IX, b::arg(&(disp + 1)), false,)
                        )
                        .unwrap();
                    }
                } else if self.val_in_reg.get(&leaf) == Some(&RegLoc::BC) {
                    if first {
                        emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::B)).unwrap();
                        emit_inst!(self.asm, Or, b::r8(Reg8::C)).unwrap();
                        first = false;
                    } else {
                        emit_inst!(self.asm, Or, b::r8(Reg8::B)).unwrap();
                        emit_inst!(self.asm, Or, b::r8(Reg8::C)).unwrap();
                    }
                } else if self.val_in_reg.get(&leaf) == Some(&RegLoc::DE) {
                    if first {
                        emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::D)).unwrap();
                        emit_inst!(self.asm, Or, b::r8(Reg8::E)).unwrap();
                        first = false;
                    } else {
                        emit_inst!(self.asm, Or, b::r8(Reg8::D)).unwrap();
                        emit_inst!(self.asm, Or, b::r8(Reg8::E)).unwrap();
                    }
                } else {
                    // Load into HL without disturbing A (direct 16-bit load).
                    let va = self.fmt_val_mem(leaf);
                    emit_inst!(self.asm, Ld, b::r16(Reg16::HL), b::arg(&va)).unwrap();
                    self.hl_ptr = None;
                    self.hl_val = None;
                    if first {
                        emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::H)).unwrap();
                        emit_inst!(self.asm, Or, b::r8(Reg8::L)).unwrap();
                        first = false;
                    } else {
                        emit_inst!(self.asm, Or, b::r8(Reg8::H)).unwrap();
                        emit_inst!(self.asm, Or, b::r8(Reg8::L)).unwrap();
                    }
                }
            }
            return;
        }
        if self.val_in_reg.get(&var_v) == Some(&RegLoc::BC) {
            emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::B)).unwrap();
            emit_inst!(self.asm, Or, b::r8(Reg8::C)).unwrap();
        } else if self.val_in_reg.get(&var_v) == Some(&RegLoc::DE) {
            emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::D)).unwrap();
            emit_inst!(self.asm, Or, b::r8(Reg8::E)).unwrap();
        } else if let Some(&(disp, _)) = self.ix_val_loads.get(&var_v)
            && disp <= 126
        {
            emit_inst!(
                self.asm,
                Ld,
                b::r8(Reg8::A),
                b::index_arg(crate::lir::IndexReg::IX, b::arg(&disp), false)
            )
            .unwrap();
            emit_inst!(
                self.asm,
                Or,
                b::index_arg(crate::lir::IndexReg::IX, b::arg(&(disp + 1)), false,)
            )
            .unwrap();
        } else {
            self.emit_load_hl_from(var_v);
            emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::H)).unwrap();
            emit_inst!(self.asm, Or, b::r8(Reg8::L)).unwrap();
        }
    }

    fn emit_load_16_into_bc(&mut self, v: ValueId) {
        if let Some(&c) = self.const_vals.get(&v) {
            emit_inst!(self.asm, Ld, b::r16(Reg16::BC), b::arg(&(c as u16))).unwrap();
        } else if self.val_in_reg.get(&v) == Some(&RegLoc::BC) {
            // already in BC
        } else if self.val_in_reg.get(&v) == Some(&RegLoc::DE) {
            emit_inst!(self.asm, Ld, b::r8(Reg8::B), b::r8(Reg8::D)).unwrap();
            emit_inst!(self.asm, Ld, b::r8(Reg8::C), b::r8(Reg8::E)).unwrap();
        } else if let Some(&(disp, _)) = self.ix_val_loads.get(&v) {
            emit_inst!(
                self.asm,
                Ld,
                b::r8(Reg8::C),
                b::index_arg(crate::lir::IndexReg::IX, b::arg(&disp), false)
            )
            .unwrap();
            emit_inst!(
                self.asm,
                Ld,
                b::r8(Reg8::B),
                b::index_arg(crate::lir::IndexReg::IX, b::arg(&(disp + 1)), false)
            )
            .unwrap();
        } else {
            let va = self.fmt_val_mem(v);
            emit_inst!(self.asm, Ld, b::r16(Reg16::BC), b::arg(&va)).unwrap();
        }
    }

    fn emit_load_mul16_32_operands(&mut self, lhs: ValueId, rhs: ValueId, signed: bool) {
        let lhs_fused = self.fused_mul16_32_cast.get(&lhs).copied();
        let rhs_fused = self.fused_mul16_32_cast.get(&rhs).copied();

        let load_one = |this: &mut Self, v: ValueId, fused: Option<(ValueId, u16)>, reg: &str| {
            if let Some((src, from_sz)) = fused {
                if from_sz == 1 {
                    this.emit_load_a_from(src);
                    let (lo, hi) = if reg == "de" { ("e", "d") } else { ("c", "b") };
                    emit_inst!(this.asm, Ld, b::arg(&lo), b::r8(Reg8::A)).unwrap();
                    if signed {
                        emit_inst!(this.asm, Add, b::r8(Reg8::A), b::r8(Reg8::A)).unwrap();
                        emit_inst!(this.asm, Sbc, b::r8(Reg8::A), b::r8(Reg8::A)).unwrap();
                        emit_inst!(this.asm, Ld, b::arg(&hi), b::r8(Reg8::A)).unwrap();
                    } else {
                        emit_inst!(this.asm, Ld, b::arg(&hi), b::imm(0)).unwrap();
                    }
                } else if reg == "de" {
                    this.emit_load_de_from(src);
                } else {
                    this.emit_load_16_into_bc(src);
                }
            } else {
                this.emit_load_word32(v, false, reg, false);
            }
        };

        // Load `de` first so if `lhs` is in `BC`, `ld d, b; ld e, c` reads `BC` before `rhs` overwrites it.
        load_one(self, lhs, lhs_fused, "de");
        load_one(self, rhs, rhs_fused, "bc");
    }

    pub(super) fn emit_load_word32(&mut self, v: ValueId, hi: bool, reg: &str, flip_msb: bool) {
        if let Some(&c) = self.const_vals.get(&v) {
            let u = c as u32;
            let mut w = if hi { (u >> 16) as u16 } else { u as u16 };
            if hi && flip_msb {
                w ^= 0x8000;
            }
            emit_inst!(self.asm, Ld, b::arg(&reg), b::arg(&w)).unwrap();
        } else if let Some(&(disp, _)) = self.ix_val_loads.get(&v) {
            debug_assert!(super::index_disp_fits(disp, if hi { 4 } else { 2 }));
            let d0 = if hi { disp + 2 } else { disp };
            let (lo_r, hi_r) = if reg == "hl" { ("l", "h") } else { ("e", "d") };
            emit_inst!(
                self.asm,
                Ld,
                b::arg(&lo_r),
                b::index_arg(crate::lir::IndexReg::IX, b::arg(&d0), false)
            )
            .unwrap();
            emit_inst!(
                self.asm,
                Ld,
                b::arg(&hi_r),
                b::index_arg(crate::lir::IndexReg::IX, b::arg(&(d0 + 1)), false)
            )
            .unwrap();
            if hi && flip_msb {
                emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::arg(&hi_r)).unwrap();
                emit_inst!(self.asm, Xor, b::imm(0x80)).unwrap();
                emit_inst!(self.asm, Ld, b::arg(&hi_r), b::r8(Reg8::A)).unwrap();
            }
        } else {
            let addr = self.fmt_val_addr_mem(v, if hi { 2 } else { 0 });
            emit_inst!(self.asm, Ld, b::arg(&reg), b::arg(&addr)).unwrap();
            if hi && flip_msb {
                let hi_r = if reg == "hl" { "h" } else { "d" };
                emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::arg(&hi_r)).unwrap();
                emit_inst!(self.asm, Xor, b::imm(0x80)).unwrap();
                emit_inst!(self.asm, Ld, b::arg(&hi_r), b::r8(Reg8::A)).unwrap();
            }
        }
    }

    fn emit_cmp32_flags(&mut self, a_val: ValueId, b_val: ValueId, signed: bool, ordered: bool) {
        if !ordered {
            if let (Some(&ca), Some(&cb)) =
                (self.const_vals.get(&a_val), self.const_vals.get(&b_val))
            {
                if (ca as u32) == (cb as u32) {
                    emit_inst!(self.asm, Xor, b::r8(Reg8::A)).unwrap();
                } else {
                    emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::imm(1)).unwrap();
                    emit_inst!(self.asm, Or, b::r8(Reg8::A)).unwrap();
                }
                return;
            }
            let (var_a, var_b) =
                if self.const_vals.contains_key(&a_val) && !self.const_vals.contains_key(&b_val) {
                    (b_val, a_val)
                } else {
                    (a_val, b_val)
                };
            let const_b = self.const_vals.get(&var_b).map(|&c| c as u32);
            let ne_lbl = self.fresh_label("cmp32_ne");
            self.emit_load_word32(var_a, false, "hl", false);
            if const_b.is_some_and(|u| (u & 0xFFFF) == 0) {
                emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::H)).unwrap();
                emit_inst!(self.asm, Or, b::r8(Reg8::L)).unwrap();
            } else {
                self.emit_load_word32(var_b, false, "de", false);
                emit_inst!(self.asm, Or, b::r8(Reg8::A)).unwrap();
                emit_inst!(self.asm, Sbc, b::r16(Reg16::HL), b::r16(Reg16::DE)).unwrap();
            }
            emit_inst!(self.asm, Jr, b::symbol("nz".to_string()), b::arg(&ne_lbl)).unwrap();
            self.emit_load_word32(var_a, true, "hl", false);
            if const_b.is_some_and(|u| (u >> 16) == 0) {
                emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::H)).unwrap();
                emit_inst!(self.asm, Or, b::r8(Reg8::L)).unwrap();
            } else {
                self.emit_load_word32(var_b, true, "de", false);
                emit_inst!(self.asm, Or, b::r8(Reg8::A)).unwrap();
                emit_inst!(self.asm, Sbc, b::r16(Reg16::HL), b::r16(Reg16::DE)).unwrap();
            }
            self.asm
                .emit_item(crate::lir::LirItem::Label(ne_lbl.to_string()))
                .unwrap();
            return;
        }
        self.emit_load_word32(a_val, false, "hl", false);
        self.emit_load_word32(b_val, false, "de", false);
        emit_inst!(self.asm, Or, b::r8(Reg8::A)).unwrap();
        emit_inst!(self.asm, Sbc, b::r16(Reg16::HL), b::r16(Reg16::DE)).unwrap();
        if signed {
            emit_inst!(self.asm, Push, b::r16(Reg16::AF)).unwrap();
            self.emit_load_word32(a_val, true, "hl", true);
            self.emit_load_word32(b_val, true, "de", true);
            emit_inst!(self.asm, Pop, b::r16(Reg16::AF)).unwrap();
        } else {
            self.emit_load_word32(a_val, true, "hl", false);
            self.emit_load_word32(b_val, true, "de", false);
        }
        emit_inst!(self.asm, Sbc, b::r16(Reg16::HL), b::r16(Reg16::DE)).unwrap();
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn emit_fused_cmp_branch(
        &mut self,
        fname: &str,
        dst: ValueId,
        op: IrBinOp,
        ty: &IrType,
        lhs: ValueId,
        rhs: ValueId,
        branch: (BlockId, BlockId, Option<BlockId>),
    ) {
        let (then_bb, else_bb, next_bb_id) = branch;
        let signed = is_signed_ty(ty);
        let sz = self.program.type_size(ty);
        self.last_a_val = None;

        let emit_branch_cc = |cc: &'static str, asm: &mut LirEmission| {
            if next_bb_id == Some(then_bb) {
                emit_inst!(
                    asm,
                    Jp,
                    b::arg(&invert_cc(cc)),
                    b::symbol(format!("{}_bb{}", fname, else_bb))
                )
                .unwrap();
            } else {
                emit_inst!(
                    asm,
                    Jp,
                    b::arg(&cc),
                    b::symbol(format!("{}_bb{}", fname, then_bb))
                )
                .unwrap();
                if next_bb_id != Some(else_bb) {
                    emit_inst!(asm, Jp, b::symbol(format!("{}_bb{}", fname, else_bb))).unwrap();
                }
            }
        };

        // Fast idiom 0: fused signed 16-bit sign-difference branch `(d0 < 0) != (d1 < 0)` (#548).
        if let Some(&(d0, d1, want_diff)) = self.fused_sign_diff_cmp.get(&dst) {
            self.emit_signed_i16_sign_diff_flags(d0, d1);
            emit_branch_cc(if want_diff { "c" } else { "nc" }, self.asm);
            return;
        }
        // Fast idiom 0b: carry-wrap branch immediately after fused `rrca`/`rlca` (#827).
        if let Some(&want_c) = self.fused_rot1_carry_branch.get(&dst) {
            emit_branch_cc(if want_c { "c" } else { "nc" }, self.asm);
            return;
        }

        // Fast idiom 1: signed 16-bit comparisons against `0` (`bit 7, h` / `ld a, h; or l`)
        if sz == 2 && signed {
            let zero_cmp = if self.const_vals.get(&rhs) == Some(&0) {
                Some((lhs, op))
            } else if self.const_vals.get(&lhs) == Some(&0) {
                let flipped = match op {
                    IrBinOp::Eq => IrBinOp::Eq,
                    IrBinOp::Ne => IrBinOp::Ne,
                    IrBinOp::Lt => IrBinOp::Gt,
                    IrBinOp::Le => IrBinOp::Ge,
                    IrBinOp::Gt => IrBinOp::Lt,
                    IrBinOp::Ge => IrBinOp::Le,
                    _ => unreachable!(),
                };
                Some((rhs, flipped))
            } else {
                None
            };
            if let Some((var_v, norm_op)) = zero_cmp {
                match norm_op {
                    IrBinOp::Lt | IrBinOp::Ge => {
                        self.emit_load_hl_from(var_v);
                        emit_inst!(self.asm, Bit, b::imm(7), b::r8(Reg8::H)).unwrap();
                        let cc = if norm_op == IrBinOp::Lt { "nz" } else { "z" };
                        emit_branch_cc(cc, self.asm);
                        return;
                    }
                    IrBinOp::Gt | IrBinOp::Le => {
                        let (true_bb, false_bb) = if norm_op == IrBinOp::Gt {
                            (then_bb, else_bb)
                        } else {
                            (else_bb, then_bb)
                        };
                        self.emit_load_hl_from(var_v);
                        emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::H)).unwrap();
                        emit_inst!(self.asm, Or, b::r8(Reg8::L)).unwrap();
                        emit_inst!(
                            self.asm,
                            Jp,
                            b::symbol("z".to_string()),
                            b::symbol(format!("{}_bb{}", fname, false_bb))
                        )
                        .unwrap();
                        emit_inst!(self.asm, Bit, b::imm(7), b::r8(Reg8::H)).unwrap();
                        if next_bb_id == Some(true_bb) {
                            emit_inst!(
                                self.asm,
                                Jp,
                                b::symbol("nz".to_string()),
                                b::symbol(format!("{}_bb{}", fname, false_bb))
                            )
                            .unwrap();
                        } else {
                            emit_inst!(
                                self.asm,
                                Jp,
                                b::symbol("z".to_string()),
                                b::symbol(format!("{}_bb{}", fname, true_bb))
                            )
                            .unwrap();
                            if next_bb_id != Some(false_bb) {
                                emit_inst!(
                                    self.asm,
                                    Jp,
                                    b::symbol(format!("{}_bb{}", fname, false_bb))
                                )
                                .unwrap();
                            }
                        }
                        return;
                    }
                    _ => {}
                }
            }
            if let Some((var_v, want_lt, h_k)) = self.match_signed_i16_high_byte_cmp(op, lhs, rhs) {
                if h_k == 0 {
                    if self.val_in_reg.get(&var_v) == Some(&RegLoc::BC) {
                        emit_inst!(self.asm, Bit, b::imm(7), b::r8(Reg8::B)).unwrap();
                    } else if self.val_in_reg.get(&var_v) == Some(&RegLoc::DE) {
                        emit_inst!(self.asm, Bit, b::imm(7), b::r8(Reg8::D)).unwrap();
                    } else if let Some(&(disp, _)) = self.ix_val_loads.get(&var_v)
                        && let Some(hi_d) = disp.checked_add(1)
                    {
                        emit_inst!(
                            self.asm,
                            Bit,
                            b::imm(7),
                            b::index_arg(crate::lir::IndexReg::IX, b::arg(&hi_d), false)
                        )
                        .unwrap();
                    } else {
                        self.emit_load_hl_from(var_v);
                        emit_inst!(self.asm, Bit, b::imm(7), b::r8(Reg8::H)).unwrap();
                    }
                    emit_branch_cc(if want_lt { "nz" } else { "z" }, self.asm);
                } else {
                    self.emit_signed_i16_high_byte_xor_cp(var_v, h_k);
                    emit_branch_cc(if want_lt { "c" } else { "nc" }, self.asm);
                }
                return;
            }
        }

        // Fast idiom 2: 16-bit compact unsigned/equality constant compares
        if sz == 2 {
            let (norm_op, var_v, const_opt) =
                if self.const_vals.contains_key(&lhs) && !self.const_vals.contains_key(&rhs) {
                    let flipped = match op {
                        IrBinOp::Eq => IrBinOp::Eq,
                        IrBinOp::Ne => IrBinOp::Ne,
                        IrBinOp::Lt => IrBinOp::Gt,
                        IrBinOp::Le => IrBinOp::Ge,
                        IrBinOp::Gt => IrBinOp::Lt,
                        IrBinOp::Ge => IrBinOp::Le,
                        _ => unreachable!(),
                    };
                    (flipped, rhs, self.const_vals.get(&lhs).copied())
                } else {
                    (op, lhs, self.const_vals.get(&rhs).copied())
                };
            if let Some(c_raw) = const_opt {
                match (norm_op, c_raw, signed) {
                    (IrBinOp::Eq, 0, _) | (IrBinOp::Lt, 1, false) | (IrBinOp::Le, 0, false) => {
                        self.emit_or_zero_16_var(var_v);
                        emit_branch_cc("z", self.asm);
                        return;
                    }
                    (IrBinOp::Ne, 0, _) | (IrBinOp::Ge, 1, false) | (IrBinOp::Gt, 0, false) => {
                        self.emit_or_zero_16_var(var_v);
                        emit_branch_cc("nz", self.asm);
                        return;
                    }
                    (IrBinOp::Eq | IrBinOp::Ne, 1, _) => {
                        self.emit_load_hl_from(var_v);
                        self.clear_hl_tracking();
                        emit_inst!(self.asm, Dec, b::r16(Reg16::HL)).unwrap();
                        emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::H)).unwrap();
                        emit_inst!(self.asm, Or, b::r8(Reg8::L)).unwrap();
                        let cc = if norm_op == IrBinOp::Eq { "z" } else { "nz" };
                        emit_branch_cc(cc, self.asm);
                        return;
                    }
                    _ => {}
                }
            }
            if !signed
                && let Some((var_v, want_lt, hi_k)) =
                    self.match_unsigned_u16_high_byte_cmp(op, lhs, rhs)
            {
                self.emit_load_high_byte_to_a(var_v);
                if hi_k == 1 {
                    emit_inst!(self.asm, Or, b::r8(Reg8::A)).unwrap();
                    emit_branch_cc(if want_lt { "z" } else { "nz" }, self.asm);
                } else {
                    emit_inst!(self.asm, Cp, b::arg(&hi_k)).unwrap();
                    emit_branch_cc(if want_lt { "c" } else { "nc" }, self.asm);
                }
                return;
            }
            if let Some(c_raw) = const_opt {
                match (norm_op, c_raw, signed) {
                    // #96 Phase 2 + #935: split 16-bit small-constant unsigned comparisons
                    // (`1 <= K <= 255`) into a non-destructive high-byte `or a; jp nz` fast path
                    // before checking the low byte with `cp thresh`.
                    // - In `OptGoal::Speed`: always profitable (20T fast path / 31T slow path).
                    // - In `OptGoal::Size`: profitable when `var_v` is reused in a successor
                    //   (preserving `HL` avoids a 6B/32T spill+reload around `sbc hl, de`), or
                    //   for `Le`/`Gt` (7B vs 7B for `ex de, hl; ld hl, K; or a; sbc hl, de`).
                    // #895: When `var_v` is reused in a successor and comes from `(ix + disp)`,
                    // load it into `HL` once instead of byte-loading `(ix + d+1)/(ix + d)` so
                    // `HL` stays live across the branch.
                    (IrBinOp::Gt, 1..=254, false)
                    | (IrBinOp::Ge, 2..=255, false)
                    | (IrBinOp::Le, 1..=254, false)
                    | (IrBinOp::Lt, 2..=255, false) => {
                        let in_pair =
                            matches!(self.val_in_reg.get(&var_v), Some(RegLoc::BC | RegLoc::DE));
                        let reused_in_succ = if in_pair {
                            false
                        } else {
                            let ix_disp = self.ix_val_loads.get(&var_v).map(|&(d, _)| d);
                            let var_load_addr = self
                                .func
                                .blocks
                                .iter()
                                .flat_map(|b| b.insts.iter())
                                .find_map(|i| match *i {
                                    IrInst::LoadPtr { dst, addr, .. } if dst == var_v => Some(addr),
                                    _ => None,
                                });
                            // #935: Also detect reuse via a local spill slot (`StoreLocal` of
                            // `var_v`, or `var_v` itself loaded via `LoadLocal`, followed by
                            // `LoadLocal` of the same slot in a successor block).
                            let mut var_slots: Vec<u32> = Vec::new();
                            for b in &self.func.blocks {
                                for i in &b.insts {
                                    match *i {
                                        IrInst::StoreLocal { slot, val, .. } if val == var_v => {
                                            if !var_slots.contains(&slot) {
                                                var_slots.push(slot);
                                            }
                                        }
                                        IrInst::LoadLocal { dst, slot, .. } if dst == var_v => {
                                            if !var_slots.contains(&slot) {
                                                var_slots.push(slot);
                                            }
                                        }
                                        _ => {}
                                    }
                                }
                            }
                            [then_bb, else_bb].into_iter().any(|bid| {
                                let target_bb = self
                                    .func
                                    .blocks
                                    .iter()
                                    .find(|b| b.id == bid)
                                    .and_then(|bb| {
                                        if bb.insts.is_empty()
                                            && let Terminator::Goto(next_id) = bb.term
                                        {
                                            self.func.blocks.iter().find(|b| b.id == next_id)
                                        } else {
                                            Some(bb)
                                        }
                                    });
                                target_bb.is_some_and(|bb| {
                                    bb.insts.iter().any(|inst| {
                                        let mut uses_var = false;
                                        inst.for_each_use(|u| {
                                            if u == var_v {
                                                uses_var = true;
                                            }
                                        });
                                        if uses_var {
                                            return true;
                                        }
                                        if let IrInst::LoadLocal { slot, .. } = *inst
                                            && var_slots.contains(&slot)
                                        {
                                            return true;
                                        }
                                        if let IrInst::LoadPtr { addr, .. } = *inst {
                                            if var_load_addr == Some(addr) {
                                                return true;
                                            }
                                            if let Some(d) = ix_disp
                                                && d >= 0
                                                && bb.insts.iter().any(|fi| {
                                                    matches!(
                                                        *fi,
                                                        IrInst::FieldAddr {
                                                            dst,
                                                            byte_offset,
                                                            ..
                                                        } if dst == addr && byte_offset == d as u16
                                                    )
                                                })
                                            {
                                                return true;
                                            }
                                        }
                                        false
                                    })
                                })
                            })
                        };
                        let is_speed = self.func.is_hot
                            || self.program.fn_opt_goal(self.func.id) == aun_ir::OptGoal::Speed;
                        let worth_splitting = is_speed
                            || in_pair
                            || reused_in_succ
                            || matches!(norm_op, IrBinOp::Le | IrBinOp::Gt);
                        if worth_splitting {
                            let (thresh, hi_nz_is_true, lo_cc) = match norm_op {
                                IrBinOp::Gt => ((c_raw + 1) as u8, true, "nc"),
                                IrBinOp::Ge => (c_raw as u8, true, "nc"),
                                IrBinOp::Le => ((c_raw + 1) as u8, false, "c"),
                                IrBinOp::Lt => (c_raw as u8, false, "c"),
                                _ => unreachable!(),
                            };
                            let hi_nz_target = if hi_nz_is_true { then_bb } else { else_bb };
                            if self.val_in_reg.get(&var_v) == Some(&RegLoc::BC) {
                                emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::B)).unwrap();
                                emit_inst!(self.asm, Or, b::r8(Reg8::A)).unwrap();
                                emit_inst!(
                                    self.asm,
                                    Jp,
                                    b::symbol("nz".to_string()),
                                    b::symbol(format!("{}_bb{}", fname, hi_nz_target))
                                )
                                .unwrap();
                                emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::C)).unwrap();
                            } else if self.val_in_reg.get(&var_v) == Some(&RegLoc::DE) {
                                emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::D)).unwrap();
                                emit_inst!(self.asm, Or, b::r8(Reg8::A)).unwrap();
                                emit_inst!(
                                    self.asm,
                                    Jp,
                                    b::symbol("nz".to_string()),
                                    b::symbol(format!("{}_bb{}", fname, hi_nz_target))
                                )
                                .unwrap();
                                emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::E)).unwrap();
                            } else if !reused_in_succ
                                && let Some(&(disp, _)) = self.ix_val_loads.get(&var_v)
                                && let Some(hi_d) = disp.checked_add(1)
                            {
                                emit_inst!(
                                    self.asm,
                                    Ld,
                                    b::r8(Reg8::A),
                                    b::index_arg(crate::lir::IndexReg::IX, b::arg(&hi_d), false)
                                )
                                .unwrap();
                                emit_inst!(self.asm, Or, b::r8(Reg8::A)).unwrap();
                                emit_inst!(
                                    self.asm,
                                    Jp,
                                    b::symbol("nz".to_string()),
                                    b::symbol(format!("{}_bb{}", fname, hi_nz_target))
                                )
                                .unwrap();
                                emit_inst!(
                                    self.asm,
                                    Ld,
                                    b::r8(Reg8::A),
                                    b::index_arg(crate::lir::IndexReg::IX, b::arg(&disp), false)
                                )
                                .unwrap();
                            } else {
                                self.emit_load_hl_from(var_v);
                                emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::H)).unwrap();
                                emit_inst!(self.asm, Or, b::r8(Reg8::A)).unwrap();
                                emit_inst!(
                                    self.asm,
                                    Jp,
                                    b::symbol("nz".to_string()),
                                    b::symbol(format!("{}_bb{}", fname, hi_nz_target))
                                )
                                .unwrap();
                                emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::L)).unwrap();
                            }
                            emit_inst!(self.asm, Cp, b::imm(u16::from(thresh))).unwrap();
                            emit_branch_cc(lo_cc, self.asm);
                            return;
                        }
                    }
                    _ => {}
                }
            }
            if let Some((var_v, want_lt, h_k)) = self.match_signed_i16_high_byte_cmp(op, lhs, rhs) {
                if h_k == 0 {
                    if self.val_in_reg.get(&var_v) == Some(&RegLoc::BC) {
                        emit_inst!(self.asm, Bit, b::imm(7), b::r8(Reg8::B)).unwrap();
                    } else if self.val_in_reg.get(&var_v) == Some(&RegLoc::DE) {
                        emit_inst!(self.asm, Bit, b::imm(7), b::r8(Reg8::D)).unwrap();
                    } else if let Some(&(disp, _)) = self.ix_val_loads.get(&var_v)
                        && let Some(hi_d) = disp.checked_add(1)
                    {
                        emit_inst!(
                            self.asm,
                            Bit,
                            b::imm(7),
                            b::index_arg(crate::lir::IndexReg::IX, b::arg(&hi_d), false)
                        )
                        .unwrap();
                    } else {
                        self.emit_load_hl_from(var_v);
                        emit_inst!(self.asm, Bit, b::imm(7), b::r8(Reg8::H)).unwrap();
                    }
                    emit_branch_cc(if want_lt { "nz" } else { "z" }, self.asm);
                } else {
                    self.emit_signed_i16_high_byte_xor_cp(var_v, h_k);
                    emit_branch_cc(if want_lt { "c" } else { "nc" }, self.asm);
                }
                return;
            }
        }

        // Fast idiom 2b: 32-bit `x == 0` / `x != 0`, or unsigned `x > 0` / `x <= 0`,
        // and unsigned 32-bit high-word boundary compares like `x <= 0xFFFF` -> `hi == 0` (#407).
        if sz == 4 {
            if !signed
                && let Some((var_v, want_lt, hi_k)) =
                    self.match_unsigned_u32_high_word_cmp(op, lhs, rhs)
            {
                self.emit_load_word32(var_v, true, "hl", false);
                if hi_k == 1 {
                    emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::H)).unwrap();
                    emit_inst!(self.asm, Or, b::r8(Reg8::L)).unwrap();
                    emit_branch_cc(if want_lt { "z" } else { "nz" }, self.asm);
                } else {
                    emit_inst!(self.asm, Ld, b::r16(Reg16::DE), b::arg(&hi_k)).unwrap();
                    emit_inst!(self.asm, Or, b::r8(Reg8::A)).unwrap();
                    emit_inst!(self.asm, Sbc, b::r16(Reg16::HL), b::r16(Reg16::DE)).unwrap();
                    emit_branch_cc(if want_lt { "c" } else { "nc" }, self.asm);
                }
                return;
            }
            let zero_target = if self.const_vals.get(&rhs) == Some(&0)
                && (matches!(op, IrBinOp::Eq | IrBinOp::Ne)
                    || (!signed && matches!(op, IrBinOp::Gt | IrBinOp::Le)))
            {
                Some((
                    lhs,
                    match op {
                        IrBinOp::Eq | IrBinOp::Le => "z",
                        IrBinOp::Ne | IrBinOp::Gt => "nz",
                        _ => unreachable!(),
                    },
                ))
            } else if self.const_vals.get(&lhs) == Some(&0)
                && (matches!(op, IrBinOp::Eq | IrBinOp::Ne)
                    || (!signed && matches!(op, IrBinOp::Lt | IrBinOp::Ge)))
            {
                Some((
                    rhs,
                    match op {
                        IrBinOp::Eq | IrBinOp::Ge => "z",
                        IrBinOp::Ne | IrBinOp::Lt => "nz",
                        _ => unreachable!(),
                    },
                ))
            } else {
                None
            };
            if let Some((var_v, cc)) = zero_target {
                self.emit_load_hlde_from(var_v);
                emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::E)).unwrap();
                emit_inst!(self.asm, Or, b::r8(Reg8::D)).unwrap();
                emit_inst!(self.asm, Or, b::r8(Reg8::L)).unwrap();
                emit_inst!(self.asm, Or, b::r8(Reg8::H)).unwrap();
                emit_branch_cc(cc, self.asm);
                return;
            }
        }

        // Fast idiom 3: 8-bit `x == 0` / `x != 0`, or unsigned `x > 0` / `x <= 0` -> `or a`!
        if sz == 1
            && self.const_vals.get(&rhs) == Some(&0)
            && (matches!(op, IrBinOp::Eq | IrBinOp::Ne)
                || (!signed && matches!(op, IrBinOp::Gt | IrBinOp::Le)))
        {
            self.emit_load_a_from(lhs);
            emit_inst!(self.asm, Or, b::r8(Reg8::A)).unwrap();
            let cc = match op {
                IrBinOp::Eq | IrBinOp::Le => "z",
                IrBinOp::Ne | IrBinOp::Gt => "nz",
                _ => unreachable!(),
            };
            emit_branch_cc(cc, self.asm);
            return;
        }

        // Fast idiom 3b: unsigned 8-bit `x > C` / `x <= C` (C < 255) -> `cp (C+1); nc/c`!
        if sz == 1
            && !signed
            && matches!(op, IrBinOp::Gt | IrBinOp::Le)
            && let Some(&c_raw) = self.const_vals.get(&rhs)
            && (0..255).contains(&c_raw)
        {
            self.emit_load_a_from(lhs);
            emit_inst!(self.asm, Cp, b::arg(&((c_raw + 1) as u8))).unwrap();
            let cc = if op == IrBinOp::Gt { "nc" } else { "c" };
            emit_branch_cc(cc, self.asm);
            return;
        }

        // Fast idiom 3c: signed 8-bit `x < 0` / `x >= 0` -> `bit 7, a`, and `x > 0` / `x <= 0` -> `dec a; cp 0x7F`!
        if sz == 1 && signed && self.const_vals.get(&rhs) == Some(&0) {
            self.emit_load_a_from(lhs);
            match op {
                IrBinOp::Lt | IrBinOp::Ge => {
                    emit_inst!(self.asm, Bit, b::imm(7), b::r8(Reg8::A)).unwrap();
                    let cc = if op == IrBinOp::Lt { "nz" } else { "z" };
                    emit_branch_cc(cc, self.asm);
                    return;
                }
                IrBinOp::Gt | IrBinOp::Le => {
                    emit_inst!(self.asm, Dec, b::r8(Reg8::A)).unwrap();
                    emit_inst!(self.asm, Cp, b::imm(0x7F)).unwrap();
                    let cc = if op == IrBinOp::Gt { "c" } else { "nc" };
                    emit_branch_cc(cc, self.asm);
                    return;
                }
                _ => {}
            }
        }

        let (a_val, b_val, cc) = match op {
            IrBinOp::Eq => (lhs, rhs, "z"),
            IrBinOp::Ne => (lhs, rhs, "nz"),
            IrBinOp::Lt => (lhs, rhs, "c"),
            IrBinOp::Ge => (lhs, rhs, "nc"),
            IrBinOp::Le => (rhs, lhs, "nc"),
            IrBinOp::Gt => (rhs, lhs, "c"),
            _ => unreachable!(),
        };
        let ordered = !matches!(op, IrBinOp::Eq | IrBinOp::Ne);
        // #860: For commutative 8-bit `==`/`!=`, swap operands when `a_val` is cheap
        // (const/reg8/IX) and `b_val` is in memory, avoiding `ld d, a; ld a, r; cp d`.
        let is_cheap_u8_rhs = |v: ValueId| -> bool {
            self.const_vals.contains_key(&v)
                || self.val_in_reg.get(&v).is_some_and(|r| r.byte_size() == 1)
                || self.ix_val_loads.contains_key(&v)
        };
        let (a_val, b_val) =
            if sz == 1 && !ordered && !is_cheap_u8_rhs(b_val) && is_cheap_u8_rhs(a_val) {
                (b_val, a_val)
            } else {
                (a_val, b_val)
            };

        match sz {
            1 => {
                if !signed || !ordered {
                    if let Some(&c) = self.const_vals.get(&b_val) {
                        self.emit_load_a_from(a_val);
                        emit_inst!(self.asm, Cp, b::arg(&((c & 0xFF) as u8))).unwrap();
                    } else if let Some(&reg) = self.val_in_reg.get(&b_val)
                        && reg.byte_size() == 1
                    {
                        self.emit_load_a_from(a_val);
                        emit_inst!(self.asm, Cp, b::arg(&reg.reg8_name())).unwrap();
                    } else if let Some(&(disp, _)) = self.ix_val_loads.get(&b_val) {
                        self.emit_load_a_from(a_val);
                        emit_inst!(
                            self.asm,
                            Cp,
                            b::index_arg(crate::lir::IndexReg::IX, b::arg(&disp), false,)
                        )
                        .unwrap();
                    } else if !self.cur_bb_in_loop
                        && self.entry_a_val != Some(b_val)
                        && self.lookup_const_addr_load(b_val).is_some()
                        && let b::Arg::Mem(b_imm) = self.fmt_val_mem(b_val)
                    {
                        self.clear_hl_tracking();
                        emit_inst!(self.asm, Ld, b::r16(Reg16::HL), b::Arg::Imm(b_imm)).unwrap();
                        self.emit_load_a_from(a_val);
                        emit_inst!(self.asm, Cp, b::mem(b::r16(Reg16::HL))).unwrap();
                    } else {
                        self.emit_load_a_from(b_val);
                        emit_inst!(self.asm, Ld, b::r8(Reg8::D), b::r8(Reg8::A)).unwrap();
                        self.emit_load_a_from(a_val);
                        emit_inst!(self.asm, Cp, b::r8(Reg8::D)).unwrap();
                    }
                    self.last_a_val = Some(a_val);
                } else if let Some(&c) = self.const_vals.get(&b_val) {
                    let cb = (c as u8) ^ 0x80;
                    if let Some(&ca) = self.const_vals.get(&a_val) {
                        emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::arg(&((ca as u8) ^ 0x80)))
                            .unwrap();
                    } else {
                        self.emit_load_a_from(a_val);
                        emit_inst!(self.asm, Xor, b::imm(0x80)).unwrap();
                    }
                    emit_inst!(self.asm, Cp, b::arg(&cb)).unwrap();
                    self.last_a_val = None;
                } else {
                    self.emit_load_a_from(b_val);
                    emit_inst!(self.asm, Xor, b::imm(0x80)).unwrap();
                    emit_inst!(self.asm, Ld, b::r8(Reg8::D), b::r8(Reg8::A)).unwrap();
                    if let Some(&ca) = self.const_vals.get(&a_val) {
                        emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::arg(&((ca as u8) ^ 0x80)))
                            .unwrap();
                    } else {
                        self.emit_load_a_from(a_val);
                        emit_inst!(self.asm, Xor, b::imm(0x80)).unwrap();
                    }
                    emit_inst!(self.asm, Cp, b::r8(Reg8::D)).unwrap();
                    self.last_a_val = None;
                }
                emit_branch_cc(cc, self.asm);
            }
            2 => {
                if signed && ordered {
                    if let Some((var_v, want_gt, h_k)) =
                        self.match_signed_i16_lo0_gt_cmp(op, lhs, rhs)
                    {
                        self.emit_signed_i16_lo0_gt_flags(var_v, h_k);
                        emit_branch_cc(if want_gt { "c" } else { "nc" }, self.asm);
                        return;
                    }
                    let use_helper = self.cmp_s16_helper_mode.uses_helper(self.cur_bb_in_loop);
                    let (sa, sb, want_lt) = match op {
                        IrBinOp::Lt => (lhs, rhs, true),
                        IrBinOp::Ge => (lhs, rhs, false),
                        IrBinOp::Gt => (rhs, lhs, true),
                        IrBinOp::Le => (rhs, lhs, false),
                        _ => unreachable!(),
                    };
                    self.emit_load_hl_from(sa);
                    self.emit_load_de_from(sb);
                    self.clear_hl_tracking();
                    if use_helper {
                        self.runtime_needs.cmp_s16 = true;
                        emit_inst!(self.asm, Call, b::symbol("__aun_cmp_s16".to_string())).unwrap();
                        let cc = if want_lt { "c" } else { "nc" };
                        emit_branch_cc(cc, self.asm);
                    } else {
                        emit_inst!(self.asm, Or, b::r8(Reg8::A)).unwrap();
                        emit_inst!(self.asm, Sbc, b::r16(Reg16::HL), b::r16(Reg16::DE)).unwrap();
                        self.emit_signed_lt_branch(fname, want_lt, then_bb, else_bb, next_bb_id);
                    }
                } else {
                    self.emit_load_hl_from(a_val);
                    self.emit_load_de_from(b_val);
                    self.clear_hl_tracking();
                    emit_inst!(self.asm, Or, b::r8(Reg8::A)).unwrap();
                    emit_inst!(self.asm, Sbc, b::r16(Reg16::HL), b::r16(Reg16::DE)).unwrap();
                    emit_branch_cc(cc, self.asm);
                }
            }
            4 => {
                self.clear_hl_tracking();
                self.emit_cmp32_flags(a_val, b_val, signed, ordered);
                emit_branch_cc(cc, self.asm);
            }
            _ => {}
        }
    }

    /// Loads the operands into `DE` / `BC` (extending 8-bit values) and calls the saturating
    /// multiply helper for `size`, which leaves the result in `A` (1 byte) or `HL` (2 bytes).
    fn emit_saturating_mul(
        &mut self,
        dst: ValueId,
        signed: bool,
        frac_bits: u8,
        size: u16,
        lhs: ValueId,
        rhs: ValueId,
    ) {
        let extend = |asm: &mut LirEmission, lo: &str, hi: &str| {
            emit_inst!(asm, Ld, b::arg(&lo), b::r8(Reg8::A)).unwrap();
            if signed {
                emit_inst!(asm, Add, b::r8(Reg8::A), b::r8(Reg8::A)).unwrap();
                emit_inst!(asm, Sbc, b::r8(Reg8::A), b::r8(Reg8::A)).unwrap();
                emit_inst!(asm, Ld, b::arg(&hi), b::r8(Reg8::A)).unwrap();
            } else {
                emit_inst!(asm, Ld, b::arg(&hi), b::imm(0)).unwrap();
            }
        };
        // `lhs` waits on the stack while `rhs` loads, since `rhs` may live in `D` / `E`.
        if size == 1 {
            self.emit_load_a_from(lhs);
            extend(self.asm, "l", "h");
        } else {
            self.emit_load_hl_from(lhs);
        }
        emit_inst!(self.asm, Push, b::r16(Reg16::HL)).unwrap();
        if size == 1 {
            self.emit_load_a_from(rhs);
            extend(self.asm, "c", "b");
        } else {
            self.emit_load_hl_from(rhs);
            emit_inst!(self.asm, Ld, b::r8(Reg8::B), b::r8(Reg8::H)).unwrap();
            emit_inst!(self.asm, Ld, b::r8(Reg8::C), b::r8(Reg8::L)).unwrap();
        }
        emit_inst!(self.asm, Pop, b::r16(Reg16::DE)).unwrap();
        if frac_bits == 0 {
            emit_inst!(self.asm, Xor, b::r8(Reg8::A)).unwrap();
        } else {
            emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::arg(&frac_bits)).unwrap();
        }
        self.runtime_needs.mulu16_32 = true;
        let prefix = if signed {
            self.runtime_needs.muls16_32 = true;
            self.runtime_needs.smulsat = true;
            "__aun_smulsat"
        } else {
            self.runtime_needs.umulsat = true;
            "__aun_umulsat"
        };
        emit_inst!(self.asm, Call, b::symbol(format!("{}{}", prefix, size * 8))).unwrap();
        self.val_in_reg
            .retain(|_, &mut vr| !crate::regalloc::RegMask::BC.intersects(vr.mask()));
        if size == 1 {
            self.emit_store_dst_a(dst);
        } else {
            self.emit_store_dst_hl(dst);
        }
    }

    /// Clamps a 32-bit saturating add/sub from the flags of the high-word `adc`/`sbc`. On entry
    /// the wrapped low word is stored and the high word is in `HL`; the caller stores `HL`.
    fn emit_clamp32(&mut self, op: IrBinOp, signed: bool, da_mem: &b::Arg) {
        let ok = self.fresh_label("sat");
        if !signed {
            let limit = if op == IrBinOp::Add {
                "0xFFFF"
            } else {
                "0x0000"
            };
            emit_inst!(self.asm, Jr, b::symbol("nc".to_string()), b::arg(&ok)).unwrap();
            emit_inst!(self.asm, Ld, b::r16(Reg16::HL), b::arg(&limit)).unwrap();
            emit_inst!(self.asm, Ld, b::arg(&da_mem), b::r16(Reg16::HL)).unwrap();
        } else {
            // A negative wrapped result means the true value overflowed upwards.
            let max = self.fresh_label("sat");
            emit_inst!(self.asm, Jp, b::symbol("po".to_string()), b::arg(&ok)).unwrap();
            emit_inst!(self.asm, Jp, b::symbol("m".to_string()), b::arg(&max)).unwrap();
            emit_inst!(self.asm, Ld, b::r16(Reg16::HL), b::imm(0x0000)).unwrap();
            emit_inst!(self.asm, Ld, b::arg(&da_mem), b::r16(Reg16::HL)).unwrap();
            emit_inst!(self.asm, Ld, b::r16(Reg16::HL), b::imm(0x8000)).unwrap();
            emit_inst!(self.asm, Jr, b::arg(&ok)).unwrap();
            self.asm
                .emit_item(crate::lir::LirItem::Label(max.to_string()))
                .unwrap();
            emit_inst!(self.asm, Ld, b::r16(Reg16::HL), b::imm(0xFFFF)).unwrap();
            emit_inst!(self.asm, Ld, b::arg(&da_mem), b::r16(Reg16::HL)).unwrap();
            emit_inst!(self.asm, Ld, b::r16(Reg16::HL), b::imm(0x7FFF)).unwrap();
        }
        self.asm
            .emit_item(crate::lir::LirItem::Label(ok.to_string()))
            .unwrap();
    }
}
