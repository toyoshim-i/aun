//! Target-independent MIR lowering for `ArithMode::Saturating` arithmetic (`+|`, `-|`, `*|`,
//! saturating unary `-`).
//!
//! Backends without native saturating codegen set `TargetOptProfile::has_native_saturating = false`,
//! causing [`crate::pipeline::prepare`] to lower saturating ops into explicit wrapping arithmetic +
//! clamping branches before MIR optimization.

use crate::*;
use std::collections::HashMap;

struct SatLower<'a> {
    f: &'a mut IrFunction,
    bb: BlockId,
    site: u16,
}

impl SatLower<'_> {
    fn value(&mut self) -> ValueId {
        let v = self.f.next_val;
        self.f.next_val += 1;
        v
    }

    fn alloc_slot(&mut self, ty: IrType) -> SlotId {
        let id = self.f.locals.len() as SlotId;
        self.f.locals.push(LocalSlot {
            id,
            name: format!("__sat_tmp_{id}"),
            ty,
            mutable: true,
        });
        id
    }

    fn emit(&mut self, inst: IrInst) {
        self.f.blocks[self.bb as usize].insts.push(inst);
    }

    fn int(&mut self, it: IntType, val: i64) -> ValueId {
        let dst = self.value();
        self.emit(IrInst::ConstInt {
            dst,
            ty: IrType::Int(it),
            val,
        });
        dst
    }

    fn bin(&mut self, it: IntType, op: IrBinOp, lhs: ValueId, rhs: ValueId) -> ValueId {
        let dst = self.value();
        self.emit(IrInst::BinOp {
            dst,
            op,
            mode: ArithMode::Wrapping,
            ty: IrType::Int(it),
            lhs,
            rhs,
            site_id: self.site,
        });
        dst
    }

    fn cast_ty(&mut self, val: ValueId, from_ty: IrType, to_ty: IrType) -> ValueId {
        if from_ty == to_ty {
            return val;
        }
        let dst = self.value();
        self.emit(IrInst::Cast {
            dst,
            val,
            from_ty,
            to_ty,
        });
        dst
    }

    fn cast_int(&mut self, val: ValueId, from: IntType, to: IntType) -> ValueId {
        self.cast_ty(val, IrType::Int(from), IrType::Int(to))
    }

    fn raw_of(&mut self, val: ValueId, ty: &IrType, it: IntType) -> ValueId {
        if matches!(ty, IrType::Fixed { .. }) {
            let dst = self.value();
            self.emit(IrInst::FixedInt {
                dst,
                val,
                base: it,
                frac_bits: 0,
            });
            dst
        } else {
            val
        }
    }

    /// Emits `if cond { then_val } else { else_val }` storing into a fresh local slot
    /// and loading into `final_dst` with type `result_ty`.
    fn select_into(
        &mut self,
        cond: ValueId,
        then_val: ValueId,
        else_val: ValueId,
        val_ty: IrType,
        final_dst: ValueId,
        result_ty: IrType,
    ) {
        let slot = self.alloc_slot(result_ty.clone());
        let then_bb = self.f.blocks.len() as BlockId;
        self.f.blocks.push(BasicBlock {
            id: then_bb,
            insts: vec![],
            term: Terminator::Unreachable,
        });
        let else_bb = self.f.blocks.len() as BlockId;
        self.f.blocks.push(BasicBlock {
            id: else_bb,
            insts: vec![],
            term: Terminator::Unreachable,
        });
        let join_bb = self.f.blocks.len() as BlockId;
        self.f.blocks.push(BasicBlock {
            id: join_bb,
            insts: vec![],
            term: Terminator::Unreachable,
        });

        self.f.blocks[self.bb as usize].term = Terminator::Branch {
            cond,
            then_bb,
            else_bb,
        };

        self.bb = then_bb;
        let tv = self.cast_ty(then_val, val_ty.clone(), result_ty.clone());
        self.emit(IrInst::StoreLocal {
            slot,
            val: tv,
            ty: result_ty.clone(),
        });
        self.f.blocks[self.bb as usize].term = Terminator::Goto(join_bb);

        self.bb = else_bb;
        let ev = self.cast_ty(else_val, val_ty, result_ty.clone());
        self.emit(IrInst::StoreLocal {
            slot,
            val: ev,
            ty: result_ty.clone(),
        });
        self.f.blocks[self.bb as usize].term = Terminator::Goto(join_bb);

        self.bb = join_bb;
        self.emit(IrInst::LoadLocal {
            dst: final_dst,
            slot,
            ty: result_ty,
        });
    }

    /// Selects `if cond { then_val } else { else_val }` into a fresh SSA `ValueId` of type `it`.
    fn select_int(
        &mut self,
        cond: ValueId,
        then_val: ValueId,
        else_val: ValueId,
        it: IntType,
    ) -> ValueId {
        let dst = self.value();
        let ty = IrType::Int(it);
        self.select_into(cond, then_val, else_val, ty.clone(), dst, ty);
        dst
    }

    fn clamp_wide(&mut self, wide_val: ValueId, wide: IntType, narrow: IntType) -> ValueId {
        let lo = self.int(wide, narrow.min_i64());
        let hi = self.int(wide, narrow.max_i64());
        let too_lo = self.bin(wide, IrBinOp::Lt, wide_val, lo);
        let c1 = self.select_int(too_lo, lo, wide_val, wide);
        let too_hi = self.bin(wide, IrBinOp::Gt, c1, hi);
        let c2 = self.select_int(too_hi, hi, c1, wide);
        self.cast_int(c2, wide, narrow)
    }

    fn lower_sat_add_sub(
        &mut self,
        dst: ValueId,
        op: IrBinOp,
        ty: IrType,
        it: IntType,
        lhs: ValueId,
        rhs: ValueId,
    ) {
        let a = self.raw_of(lhs, &ty, it);
        let b = self.raw_of(rhs, &ty, it);
        let r = self.bin(it, op, a, b);
        if it.is_signed() {
            let x = self.bin(
                it,
                IrBinOp::BitXor,
                a,
                if op == IrBinOp::Add { r } else { b },
            );
            let y = self.bin(
                it,
                IrBinOp::BitXor,
                if op == IrBinOp::Add { b } else { a },
                r,
            );
            let signs = self.bin(it, IrBinOp::BitAnd, x, y);
            let zero = self.int(it, 0);
            let ovf = self.bin(it, IrBinOp::Lt, signs, zero);
            let a_neg = self.bin(it, IrBinOp::Lt, a, zero);
            let min_v = self.int(it, it.min_i64());
            let max_v = self.int(it, it.max_i64());
            let sat_val = self.select_int(a_neg, min_v, max_v, it);
            self.select_into(ovf, sat_val, r, IrType::Int(it), dst, ty);
        } else if op == IrBinOp::Add {
            let ovf = self.bin(it, IrBinOp::Lt, r, a);
            let max_v = self.int(it, it.max_i64());
            self.select_into(ovf, max_v, r, IrType::Int(it), dst, ty);
        } else {
            let udf = self.bin(it, IrBinOp::Lt, a, b);
            let zero = self.int(it, 0);
            self.select_into(udf, zero, r, IrType::Int(it), dst, ty);
        }
    }

    fn lower_sat_mul(
        &mut self,
        dst: ValueId,
        ty: IrType,
        it: IntType,
        frac: u8,
        lhs: ValueId,
        rhs: ValueId,
    ) {
        let a = self.raw_of(lhs, &ty, it);
        let b = self.raw_of(rhs, &ty, it);
        if it.byte_size() <= 2 {
            let wide = match (it.byte_size(), it.is_signed()) {
                (1, false) => IntType::U16,
                (1, true) => IntType::I16,
                (2, false) => IntType::U32,
                (2, true) => IntType::I32,
                _ => unreachable!(),
            };
            let wa = self.cast_int(a, it, wide);
            let wb = self.cast_int(b, it, wide);
            let mut prod = self.bin(wide, IrBinOp::Mul, wa, wb);
            if frac != 0 {
                let sh = self.int(wide, i64::from(frac));
                prod = self.bin(wide, IrBinOp::Shr, prod, sh);
            }
            let clamped = self.clamp_wide(prod, wide, it);
            let converted = self.cast_ty(clamped, IrType::Int(it), ty.clone());
            // Copy into `dst` by wrapping cast or zero-add if `converted != dst`.
            if converted != dst {
                let slot = self.alloc_slot(ty.clone());
                self.emit(IrInst::StoreLocal {
                    slot,
                    val: converted,
                    ty: ty.clone(),
                });
                self.emit(IrInst::LoadLocal { dst, slot, ty });
            }
            return;
        }

        // 32-bit saturating integer multiply (overflow check via `limit / b`).
        let ut = IntType::U32;
        let zero = self.int(ut, 0);
        let one = self.int(ut, 1);
        let (ua, ub, limit, neg_result) = if it.is_signed() {
            let shift = self.int(it, 31);
            let sa = self.bin(it, IrBinOp::Shr, a, shift);
            let sb = self.bin(it, IrBinOp::Shr, b, shift);
            let ax = self.bin(it, IrBinOp::BitXor, a, sa);
            let bx = self.bin(it, IrBinOp::BitXor, b, sb);
            let am = self.bin(it, IrBinOp::Sub, ax, sa);
            let bm = self.bin(it, IrBinOp::Sub, bx, sb);
            let sign = self.bin(it, IrBinOp::BitXor, sa, sb);
            let sign_u = self.cast_int(sign, it, ut);
            let negative = self.bin(ut, IrBinOp::BitAnd, sign_u, one);
            let max_v = self.int(ut, it.max_i64());
            let limit = self.bin(ut, IrBinOp::Add, max_v, negative);
            let is_neg = self.bin(ut, IrBinOp::Ne, negative, zero);
            (
                self.cast_int(am, it, ut),
                self.cast_int(bm, it, ut),
                limit,
                Some(is_neg),
            )
        } else {
            (a, b, self.int(ut, it.max_i64()), None)
        };
        let is_zero = self.bin(ut, IrBinOp::Eq, ub, zero);
        let z = self.cast_ty(is_zero, IrType::Bool, IrType::Int(ut));
        let divisor = self.bin(ut, IrBinOp::BitOr, ub, z);
        let max_a = self.bin(ut, IrBinOp::Div, limit, divisor);
        let too_big = self.bin(ut, IrBinOp::Gt, ua, max_a);
        let not_zero = self.value();
        self.emit(IrInst::UnOp {
            dst: not_zero,
            op: IrUnOp::Not,
            mode: ArithMode::Wrapping,
            ty: IrType::Bool,
            val: is_zero,
            site_id: self.site,
        });
        let ovf = self.value();
        self.emit(IrInst::BinOp {
            dst: ovf,
            op: IrBinOp::BitAnd,
            mode: ArithMode::Wrapping,
            ty: IrType::Bool,
            lhs: too_big,
            rhs: not_zero,
            site_id: self.site,
        });
        let prod = self.bin(it, IrBinOp::Mul, a, b);
        let sat_val = if let Some(is_neg) = neg_result {
            let min_v = self.int(it, it.min_i64());
            let max_v = self.int(it, it.max_i64());
            self.select_int(is_neg, min_v, max_v, it)
        } else {
            self.int(it, it.max_i64())
        };
        self.select_into(ovf, sat_val, prod, IrType::Int(it), dst, ty);
    }

    fn lower(&mut self, inst: IrInst) {
        match inst.clone() {
            IrInst::BinOp {
                dst,
                op: op @ (IrBinOp::Add | IrBinOp::Sub | IrBinOp::Mul),
                mode: ArithMode::Saturating,
                ty,
                lhs,
                rhs,
                site_id,
            } => {
                self.site = site_id;
                let (it, frac) = match ty {
                    IrType::Int(it) => (it, 0),
                    IrType::Fixed { base, frac_bits } => (base, frac_bits),
                    _ => {
                        self.emit(inst);
                        return;
                    }
                };
                match op {
                    IrBinOp::Add | IrBinOp::Sub => {
                        self.lower_sat_add_sub(dst, op, ty, it, lhs, rhs);
                    }
                    IrBinOp::Mul => {
                        self.lower_sat_mul(dst, ty, it, frac, lhs, rhs);
                    }
                    _ => unreachable!(),
                }
            }
            IrInst::UnOp {
                dst,
                op: IrUnOp::Neg,
                mode: ArithMode::Saturating,
                ty,
                val,
                site_id,
            } => {
                self.site = site_id;
                let it = match ty {
                    IrType::Int(it) => it,
                    IrType::Fixed { base, .. } => base,
                    _ => {
                        self.emit(inst);
                        return;
                    }
                };
                let raw = self.raw_of(val, &ty, it);
                if it.is_signed() {
                    let min_v = self.int(it, it.min_i64());
                    let max_v = self.int(it, it.max_i64());
                    let is_min = self.bin(it, IrBinOp::Eq, raw, min_v);
                    let zero = self.int(it, 0);
                    let neg = self.bin(it, IrBinOp::Sub, zero, raw);
                    self.select_into(is_min, max_v, neg, IrType::Int(it), dst, ty);
                } else {
                    let zero = self.int(it, 0);
                    let zero_ty = self.cast_ty(zero, IrType::Int(it), ty.clone());
                    let slot = self.alloc_slot(ty.clone());
                    self.emit(IrInst::StoreLocal {
                        slot,
                        val: zero_ty,
                        ty: ty.clone(),
                    });
                    self.emit(IrInst::LoadLocal { dst, slot, ty });
                }
            }
            _ => self.emit(inst),
        }
    }
}

/// Lowers all `ArithMode::Saturating` operations in `program` into wrapping MIR arithmetic
/// and explicit clamping branches.
pub fn lower_saturating_ops(program: &mut IrProgram) {
    for f in &mut program.functions {
        if f.is_test || f.blocks.is_empty() {
            continue;
        }
        let has_sat = f.blocks.iter().any(|bb| {
            bb.insts.iter().any(|inst| {
                matches!(
                    inst,
                    IrInst::BinOp {
                        op: IrBinOp::Add | IrBinOp::Sub | IrBinOp::Mul,
                        mode: ArithMode::Saturating,
                        ..
                    } | IrInst::UnOp {
                        op: IrUnOp::Neg,
                        mode: ArithMode::Saturating,
                        ..
                    }
                )
            })
        });
        if !has_sat {
            continue;
        }
        let ids: HashMap<BlockId, BlockId> = f
            .blocks
            .iter()
            .enumerate()
            .map(|(i, b)| (b.id, i as BlockId))
            .collect();
        for bb in &mut f.blocks {
            bb.id = ids[&bb.id];
            match &mut bb.term {
                Terminator::Goto(target) => *target = ids[target],
                Terminator::Branch {
                    then_bb, else_bb, ..
                } => {
                    *then_bb = ids[then_bb];
                    *else_bb = ids[else_bb];
                }
                _ => {}
            }
            for inst in &mut bb.insts {
                if let IrInst::Phi { incoming, .. } = inst {
                    for (pred, _) in incoming {
                        if let Some(&id) = ids.get(pred) {
                            *pred = id;
                        }
                    }
                }
            }
        }
        f.loop_bounds = std::mem::take(&mut f.loop_bounds)
            .into_iter()
            .filter_map(|(id, bound)| ids.get(&id).map(|&i| (i, bound)))
            .collect();
        f.unroll_hints = std::mem::take(&mut f.unroll_hints)
            .into_iter()
            .filter_map(|(id, pct)| ids.get(&id).map(|&i| (i, pct)))
            .collect();

        let original = f.blocks.clone();
        for bb in &mut f.blocks {
            bb.insts.clear();
            bb.term = Terminator::Unreachable;
        }
        let mut exits = vec![0; original.len()];
        for bb in original {
            let mut s = SatLower {
                f,
                bb: bb.id,
                site: 0,
            };
            for inst in bb.insts {
                s.lower(inst);
            }
            s.f.blocks[s.bb as usize].term = bb.term;
            exits[bb.id as usize] = s.bb;
        }
        for bb in &mut f.blocks {
            for inst in &mut bb.insts {
                if let IrInst::Phi { incoming, .. } = inst {
                    for (pred, _) in incoming {
                        *pred = exits[*pred as usize];
                    }
                }
            }
        }
    }
}
