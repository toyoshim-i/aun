//! [`IrInst::AddCarry`]: constant evaluation and portable lowering for backends without native
//! add-with-carry selection.

use crate::*;
use std::collections::HashMap;

/// Exact result half of `lhs + rhs + carry` (or `lhs - rhs - carry`) on unsigned `ty` operands.
pub fn eval(part: CarryPart, ty: IntType, lhs: i64, rhs: i64, carry: bool, subtract: bool) -> i64 {
    let mask = (1i64 << ty.bit_width()) - 1;
    let (lhs, rhs, carry) = (lhs & mask, rhs & mask, i64::from(carry));
    let exact = if subtract {
        lhs - rhs - carry
    } else {
        lhs + rhs + carry
    };
    match part {
        CarryPart::Sum => exact & mask,
        CarryPart::Carry => i64::from(exact < 0 || exact > mask),
    }
}

struct Builder<'a> {
    insts: Vec<IrInst>,
    next: &'a mut ValueId,
}

impl Builder<'_> {
    fn fresh(&mut self) -> ValueId {
        let v = *self.next;
        *self.next += 1;
        v
    }

    fn int(&mut self, it: IntType, val: i64) -> ValueId {
        let dst = self.fresh();
        self.insts.push(IrInst::ConstInt {
            dst,
            ty: IrType::Int(it),
            val,
        });
        dst
    }

    fn bin_ty(&mut self, op: IrBinOp, ty: IrType, lhs: ValueId, rhs: ValueId) -> ValueId {
        let dst = self.fresh();
        self.insts.push(IrInst::BinOp {
            dst,
            op,
            mode: ArithMode::Wrapping,
            ty,
            lhs,
            rhs,
            site_id: 0,
        });
        dst
    }

    fn bin(&mut self, op: IrBinOp, it: IntType, lhs: ValueId, rhs: ValueId) -> ValueId {
        self.bin_ty(op, IrType::Int(it), lhs, rhs)
    }

    fn cast(&mut self, val: ValueId, from_ty: IrType, to_ty: IrType) -> ValueId {
        if from_ty == to_ty {
            return val;
        }
        let dst = self.fresh();
        self.insts.push(IrInst::Cast {
            dst,
            val,
            from_ty,
            to_ty,
        });
        dst
    }
}

/// Lowers every [`IrInst::AddCarry`] to wrapping arithmetic and comparisons.
///
/// `wide_registers` marks targets with 32-bit registers: there an 8- or 16-bit sum is computed
/// exactly in `u32`. Elsewhere, and for `u32`, the carry comes from comparing a wrapped partial
/// sum with its operand, which never needs a wider type.
pub fn lower_portable(program: &mut IrProgram, wide_registers: bool) {
    for f in &mut program.functions {
        let mut false_vals = std::collections::HashSet::new();
        let mut found = false;
        for inst in f.blocks.iter().flat_map(|b| &b.insts) {
            match inst {
                IrInst::ConstBool { dst, val: false } => {
                    false_vals.insert(*dst);
                }
                IrInst::AddCarry { .. } => found = true,
                _ => {}
            }
        }
        if !found {
            continue;
        }
        let mut next = f.next_val;
        let mut remap = HashMap::new();
        for bb in &mut f.blocks {
            if !bb
                .insts
                .iter()
                .any(|i| matches!(i, IrInst::AddCarry { .. }))
            {
                continue;
            }
            let old = std::mem::take(&mut bb.insts);
            let mut b = Builder {
                insts: Vec::with_capacity(old.len() + 8),
                next: &mut next,
            };
            // `(sum, carry)` of the operands already lowered in this block.
            let mut done: HashMap<_, (ValueId, ValueId)> = HashMap::new();
            for inst in old {
                let IrInst::AddCarry {
                    dst,
                    part,
                    ty,
                    lhs,
                    rhs,
                    carry,
                    subtract,
                } = inst
                else {
                    b.insts.push(inst);
                    continue;
                };
                let (sum, out) =
                    *done
                        .entry((ty, lhs, rhs, carry, subtract))
                        .or_insert_with(|| {
                            let carry = (!false_vals.contains(&carry)).then_some(carry);
                            if wide_registers && ty.byte_size() < 4 {
                                exact_in_u32(&mut b, ty, lhs, rhs, carry, subtract)
                            } else {
                                by_comparison(&mut b, ty, lhs, rhs, carry, subtract)
                            }
                        });
                remap.insert(
                    dst,
                    match part {
                        CarryPart::Sum => sum,
                        CarryPart::Carry => out,
                    },
                );
            }
            bb.insts = b.insts;
        }
        f.next_val = next;
        crate::opt::apply_val_remap(f, &remap);
    }
}

fn exact_in_u32(
    b: &mut Builder<'_>,
    ty: IntType,
    lhs: ValueId,
    rhs: ValueId,
    carry: Option<ValueId>,
    subtract: bool,
) -> (ValueId, ValueId) {
    let wide = IrType::Int(IntType::U32);
    let op = if subtract { IrBinOp::Sub } else { IrBinOp::Add };
    let l = b.cast(lhs, IrType::Int(ty), wide.clone());
    let r = b.cast(rhs, IrType::Int(ty), wide.clone());
    let mut total = b.bin(op, IntType::U32, l, r);
    if let Some(c) = carry {
        let c = b.cast(c, IrType::Bool, wide.clone());
        total = b.bin(op, IntType::U32, total, c);
    }
    let sum = b.cast(total, wide, IrType::Int(ty));
    // A borrow wraps to a value near 2^32, so one comparison covers both directions.
    let max = b.int(IntType::U32, ty.max_i64());
    (sum, b.bin(IrBinOp::Gt, IntType::U32, total, max))
}

fn by_comparison(
    b: &mut Builder<'_>,
    ty: IntType,
    lhs: ValueId,
    rhs: ValueId,
    carry: Option<ValueId>,
    subtract: bool,
) -> (ValueId, ValueId) {
    let op = if subtract { IrBinOp::Sub } else { IrBinOp::Add };
    let partial = b.bin(op, ty, lhs, rhs);
    let first = if lhs == rhs && !subtract {
        // Doubling carries out exactly the top bit.
        let top = b.int(ty, 1 << (ty.bit_width() - 1));
        b.bin(IrBinOp::Ge, ty, lhs, top)
    } else if subtract {
        b.bin(IrBinOp::Lt, ty, lhs, rhs)
    } else {
        b.bin(IrBinOp::Lt, ty, partial, lhs)
    };
    let Some(carry) = carry else {
        return (partial, first);
    };
    let c = b.cast(carry, IrType::Bool, IrType::Int(ty));
    let sum = b.bin(op, ty, partial, c);
    if lhs == rhs && !subtract {
        // `2 * lhs` is even, so the incoming carry cannot wrap it.
        return (sum, first);
    }
    let second = if subtract {
        b.bin(IrBinOp::Lt, ty, partial, c)
    } else {
        b.bin(IrBinOp::Lt, ty, sum, c)
    };
    // At most one of the two steps wraps.
    (sum, b.bin_ty(IrBinOp::BitOr, IrType::Bool, first, second))
}
