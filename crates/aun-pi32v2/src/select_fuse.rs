//! Fused `Cmp` + `Select` lowering for `pi32v2` (#438, #446, #447):
//! - Signed 32-bit `Cmp + Select` -> `rD = smin(rD, rS)` / `rD = smax(rD, rS)`
//! - Saturating `x as| i16` (`Cmp(i32) + Cast(i32 -> i16) + Select(i16)`, 1-bound or 2-bound) ->
//!   `rD = smin/smax(...)` with zero branches and zero `[r15]` spills
//! - General 1-use `Cmp + Select` -> 0-branch predicated `if/ifs (rL op rR) { rD = rT }`

use crate::codegen::{CodegenPi32v2, is_signed_ty};
use crate::layout::type_size;
use aun_ir::{BasicBlock, IrBinOp, IrInst, IrType, ValueId};
use std::collections::{HashMap, HashSet};
use std::fmt::Write;

pub(crate) struct SelectFusionPlan {
    pub(crate) deferred_cmps: HashMap<ValueId, (IrBinOp, IrType, ValueId, ValueId)>,
    pub(crate) cast_i32_to_i16: HashMap<ValueId, (usize, ValueId)>,
    pub(crate) skip: HashSet<usize>,
}

impl SelectFusionPlan {
    pub(crate) fn analyze(
        cg: &CodegenPi32v2<'_>,
        bb: &BasicBlock,
        emit_end: usize,
        le16_skip: &HashSet<usize>,
        le16_emit_keys: &HashSet<usize>,
        total_uses: &HashMap<ValueId, usize>,
    ) -> Self {
        let mut select_conds: HashSet<ValueId> = HashSet::new();
        let mut select_arms: HashSet<ValueId> = HashSet::new();
        for inst in &bb.insts[..emit_end] {
            if let IrInst::Select {
                cond,
                true_val,
                false_val,
                ..
            } = inst
            {
                select_conds.insert(*cond);
                select_arms.insert(*true_val);
                select_arms.insert(*false_val);
            }
        }
        let mut deferred_cmps: HashMap<ValueId, (IrBinOp, IrType, ValueId, ValueId)> =
            HashMap::new();
        let mut skip: HashSet<usize> = HashSet::new();
        let mut cast_i32_to_i16: HashMap<ValueId, (usize, ValueId)> = HashMap::new();

        for (idx, inst) in bb.insts[..emit_end].iter().enumerate() {
            if le16_skip.contains(&idx) || le16_emit_keys.contains(&idx) {
                continue;
            }
            if let IrInst::BinOp {
                dst,
                op,
                ty,
                lhs,
                rhs,
                ..
            } = inst
                && matches!(
                    op,
                    IrBinOp::Eq
                        | IrBinOp::Ne
                        | IrBinOp::Lt
                        | IrBinOp::Le
                        | IrBinOp::Gt
                        | IrBinOp::Ge
                )
                && total_uses.get(dst).copied().unwrap_or(0) == 1
                && select_conds.contains(dst)
                && type_size(cg.program, ty) <= 4
            {
                deferred_cmps.insert(*dst, (*op, ty.clone(), *lhs, *rhs));
                skip.insert(idx);
            } else if let IrInst::Cast {
                dst,
                val,
                from_ty,
                to_ty,
            } = inst
                && total_uses.get(dst).copied().unwrap_or(0) == 1
                && select_arms.contains(dst)
                && is_signed_ty(from_ty)
                && type_size(cg.program, from_ty) == 4
                && is_signed_ty(to_ty)
                && type_size(cg.program, to_ty) == 2
            {
                cast_i32_to_i16.insert(*dst, (idx, *val));
            }
        }

        // Only skip a 1-use `Cast(i32 -> i16)` if its consuming `Select` fuses via `smin`/`smax`.
        for inst in &bb.insts[..emit_end] {
            if let IrInst::Select {
                cond,
                true_val,
                false_val,
                ty: sel_ty,
                ..
            } = inst
                && is_signed_ty(sel_ty)
                && type_size(cg.program, sel_ty) == 2
                && let Some(&(cmp_op, ref cmp_ty, lhs, rhs)) = deferred_cmps.get(cond)
                && matches!(
                    cmp_op,
                    IrBinOp::Lt | IrBinOp::Le | IrBinOp::Gt | IrBinOp::Ge
                )
                && is_signed_ty(cmp_ty)
                && type_size(cg.program, cmp_ty) == 4
                && let Some((c_idx, c_pair)) = cast_i32_to_i16
                    .get(true_val)
                    .map(|&(idx, v)| (idx, (*true_val, v)))
                    .or_else(|| {
                        cast_i32_to_i16
                            .get(false_val)
                            .map(|&(idx, v)| (idx, (*false_val, v)))
                    })
                && ((cg.vals_match_s32(*true_val, lhs, Some(c_pair))
                    && cg.vals_match_s32(*false_val, rhs, Some(c_pair)))
                    || (cg.vals_match_s32(*true_val, rhs, Some(c_pair))
                        && cg.vals_match_s32(*false_val, lhs, Some(c_pair))))
            {
                skip.insert(c_idx);
            }
        }

        Self {
            deferred_cmps,
            cast_i32_to_i16,
            skip,
        }
    }
}

impl CodegenPi32v2<'_> {
    pub(crate) fn vals_match_s32(
        &self,
        a: ValueId,
        b: ValueId,
        cast: Option<(ValueId, ValueId)>,
    ) -> bool {
        if a == b || cast == Some((a, b)) {
            return true;
        }
        if let (Some(&(va, sza)), Some(&(vb, szb))) =
            (self.cur_consts.get(&a), self.cur_consts.get(&b))
        {
            let sext = |v: u64, sz: u16| -> i32 {
                match sz {
                    1 => (v as u8 as i8) as i32,
                    2 => (v as u16 as i16) as i32,
                    _ => v as i32,
                }
            };
            return sext(va, sza) == sext(vb, szb);
        }
        false
    }

    fn cmp_op_tokens(op: IrBinOp, signed: bool) -> (&'static str, &'static str, &'static str) {
        let kw = if signed && matches!(op, IrBinOp::Lt | IrBinOp::Le | IrBinOp::Gt | IrBinOp::Ge) {
            "ifs"
        } else {
            "if"
        };
        let (pos, inv) = match op {
            IrBinOp::Eq => ("==", "!="),
            IrBinOp::Ne => ("!=", "=="),
            IrBinOp::Lt => ("<", ">="),
            IrBinOp::Le => ("<=", ">"),
            IrBinOp::Gt => (">", "<="),
            IrBinOp::Ge => (">=", "<"),
            _ => unreachable!(),
        };
        (kw, pos, inv)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn emit_fused_cmp_select(
        &mut self,
        fid: u32,
        bb: &BasicBlock,
        ii: usize,
        emit_end: usize,
        sel: (ValueId, ValueId, ValueId, &IrType),
        cmp: (IrBinOp, &IrType, ValueId, ValueId),
        plan: &SelectFusionPlan,
        total_uses: &HashMap<ValueId, usize>,
    ) -> usize {
        let (sel_dst, true_val, false_val, sel_ty) = sel;
        let (cmp_op, cmp_ty, lhs, rhs) = cmp;
        let sel_sz = type_size(self.program, sel_ty);
        let sel_signed = is_signed_ty(sel_ty);
        let cmp_sz = type_size(self.program, cmp_ty);
        let cmp_signed = is_signed_ty(cmp_ty);

        let cast_pair = plan
            .cast_i32_to_i16
            .get(&true_val)
            .map(|&(_, v)| (true_val, v))
            .or_else(|| {
                plan.cast_i32_to_i16
                    .get(&false_val)
                    .map(|&(_, v)| (false_val, v))
            });

        // 1. `smin` / `smax` fusion (#438, #446): signed 32-bit clamp or `x as| i16`.
        if matches!(
            cmp_op,
            IrBinOp::Lt | IrBinOp::Le | IrBinOp::Gt | IrBinOp::Ge
        ) && cmp_signed
            && cmp_sz == 4
            && sel_signed
            && (sel_sz == 4 || (sel_sz == 2 && cast_pair.is_some()))
            && ((self.vals_match_s32(true_val, lhs, cast_pair)
                && self.vals_match_s32(false_val, rhs, cast_pair))
                || (self.vals_match_s32(true_val, rhs, cast_pair)
                    && self.vals_match_s32(false_val, lhs, cast_pair)))
        {
            let is_min = matches!(
                (cmp_op, self.vals_match_s32(true_val, lhs, cast_pair)),
                (IrBinOp::Lt | IrBinOp::Le, true) | (IrBinOp::Gt | IrBinOp::Ge, false)
            );
            let mn = if is_min { "smin" } else { "smax" };

            // Check for 2-bound `x as| i16` clamp (`s1 = smin/smax(x, hi/lo); s2 = smax/smin(x, lo/hi)`).
            if sel_sz == 2
                && let Some((_, x_i32)) = cast_pair
                && total_uses.get(&sel_dst).copied().unwrap_or(0) == 1
                && let Some((ii2, sel_dst2, is_min2, bound2)) =
                    self.find_paired_i16_clamp(bb, ii + 1, emit_end, sel_dst, x_i32, is_min, plan)
            {
                let dr = self.dst_reg_or(sel_dst2, 0);
                let lr = self.load_val_or_reg(0, fid, lhs, 4, true);
                let rr = self.load_val_or_reg(1, fid, rhs, 4, true);
                if dr == rr && dr != lr {
                    let _ = writeln!(self.asm, "\tr{dr} = {mn}(r{dr}, r{lr})");
                } else {
                    if dr != lr {
                        let _ = writeln!(self.asm, "\tr{dr} = r{lr}");
                    }
                    let _ = writeln!(self.asm, "\tr{dr} = {mn}(r{dr}, r{rr})");
                }
                let mn2 = if is_min2 { "smin" } else { "smax" };
                let b2_scratch = if dr == 1 { 0 } else { 1 };
                let b2r = self.load_val_or_reg(b2_scratch, fid, bound2, 4, true);
                let _ = writeln!(self.asm, "\tr{dr} = {mn2}(r{dr}, r{b2r})");
                self.finish_dst(dr, fid, sel_dst2, 2);
                return ii2 + 1;
            }

            let dr = self.dst_reg_or(sel_dst, 0);
            let lr = self.load_val_or_reg(0, fid, lhs, 4, true);
            let rr = self.load_val_or_reg(1, fid, rhs, 4, true);
            if dr == rr && dr != lr {
                let _ = writeln!(self.asm, "\tr{dr} = {mn}(r{dr}, r{lr})");
            } else {
                if dr != lr {
                    let _ = writeln!(self.asm, "\tr{dr} = r{lr}");
                }
                let _ = writeln!(self.asm, "\tr{dr} = {mn}(r{dr}, r{rr})");
            }
            if sel_sz == 2 {
                // Single-bound `i16` clamp still needs 16-bit sign-extended truncation.
                let _ = writeln!(self.asm, "\tr{dr} = r{dr}.l (s)");
            }
            self.finish_dst(dr, fid, sel_dst, sel_sz);
            return ii + 1;
        }

        // 2. General 0-branch predicated `Cmp + Select` (#447): `if/ifs (rL op rR) { rD = rT }`.
        let (kw, pos_op, inv_op) = Self::cmp_op_tokens(cmp_op, cmp_signed);
        let dr = self.dst_reg_or(sel_dst, 0);
        let lr = self.load_val_or_reg(0, fid, lhs, cmp_sz, cmp_signed);
        let rr = self.load_val_or_reg(1, fid, rhs, cmp_sz, cmp_signed);
        let t_scratch = [2u8, 0, 1]
            .into_iter()
            .find(|&r| r != lr && r != rr)
            .unwrap_or(2);
        let tr = self.load_val_or_reg(t_scratch, fid, true_val, sel_sz, sel_signed);
        let f_scratch = [0u8, 1, 2, 14]
            .into_iter()
            .find(|&r| r != lr && r != rr && r != tr)
            .unwrap_or(14);
        let fr = self.load_val_or_reg(f_scratch, fid, false_val, sel_sz, sel_signed);

        if dr != lr && dr != rr && dr != tr {
            if dr != fr {
                let _ = writeln!(self.asm, "\tr{dr} = r{fr}");
            }
            let _ = writeln!(self.asm, "\t{kw} (r{lr} {pos_op} r{rr}) {{");
            let _ = writeln!(self.asm, "\t\tr{dr} = r{tr}");
            let _ = writeln!(self.asm, "\t}}");
        } else if dr != lr && dr != rr && dr != fr {
            if dr != tr {
                let _ = writeln!(self.asm, "\tr{dr} = r{tr}");
            }
            let _ = writeln!(self.asm, "\t{kw} (r{lr} {inv_op} r{rr}) {{");
            let _ = writeln!(self.asm, "\t\tr{dr} = r{fr}");
            let _ = writeln!(self.asm, "\t}}");
        } else {
            if fr != 14 {
                let _ = writeln!(self.asm, "\tr14 = r{fr}");
            }
            let _ = writeln!(self.asm, "\t{kw} (r{lr} {pos_op} r{rr}) {{");
            let _ = writeln!(self.asm, "\t\tr14 = r{tr}");
            let _ = writeln!(self.asm, "\t}}");
            let _ = writeln!(self.asm, "\tr{dr} = r14");
        }
        self.finish_dst(dr, fid, sel_dst, sel_sz);
        ii + 1
    }

    #[allow(clippy::too_many_arguments)]
    fn find_paired_i16_clamp(
        &self,
        bb: &BasicBlock,
        start: usize,
        emit_end: usize,
        sel1_dst: ValueId,
        x_i32: ValueId,
        is_min1: bool,
        plan: &SelectFusionPlan,
    ) -> Option<(usize, ValueId, bool, ValueId)> {
        let mut k = start;
        while k < emit_end {
            if plan.skip.contains(&k) || matches!(bb.insts[k], IrInst::ConstInt { .. }) {
                k += 1;
                continue;
            }
            let IrInst::Select {
                dst: sel2_dst,
                cond: cond2,
                true_val: tv2,
                false_val: fv2,
                ty: sel2_ty,
            } = &bb.insts[k]
            else {
                return None;
            };
            if !is_signed_ty(sel2_ty) || type_size(self.program, sel2_ty) != 2 {
                return None;
            }
            let &(op2, ref ty2, lhs2, rhs2) = plan.deferred_cmps.get(cond2)?;
            if !matches!(op2, IrBinOp::Lt | IrBinOp::Le | IrBinOp::Gt | IrBinOp::Ge)
                || !is_signed_ty(ty2)
                || type_size(self.program, ty2) != 4
            {
                return None;
            }
            // One side of `cmp2` must be `x_i32`, the other side is `bound2` (must fit in `i16`).
            let (x_on_lhs, bound2) = if lhs2 == x_i32 {
                (true, rhs2)
            } else if rhs2 == x_i32 {
                (false, lhs2)
            } else {
                return None;
            };
            let &(b2_raw, b2_sz) = self.cur_consts.get(&bound2)?;
            let b2_val = if b2_sz == 2 {
                (b2_raw as u16 as i16) as i32
            } else {
                b2_raw as i32
            };
            if !(i32::from(i16::MIN)..=i32::from(i16::MAX)).contains(&b2_val) {
                return None;
            }
            let pair = Some((sel1_dst, x_i32));
            let matched = (self.vals_match_s32(*tv2, lhs2, pair)
                && self.vals_match_s32(*fv2, rhs2, pair))
                || (self.vals_match_s32(*tv2, rhs2, pair) && self.vals_match_s32(*fv2, lhs2, pair));
            if !matched {
                return None;
            }
            let x_is_true = if x_on_lhs {
                *tv2 == sel1_dst
            } else {
                *fv2 == sel1_dst
            };
            let is_min2 = matches!(
                (op2, x_on_lhs, x_is_true),
                (IrBinOp::Lt | IrBinOp::Le, true, true)
                    | (IrBinOp::Gt | IrBinOp::Ge, true, false)
                    | (IrBinOp::Gt | IrBinOp::Ge, false, true)
                    | (IrBinOp::Lt | IrBinOp::Le, false, false)
            );
            if is_min2 == is_min1 {
                return None;
            }
            return Some((k, *sel2_dst, is_min2, bound2));
        }
        None
    }
}
