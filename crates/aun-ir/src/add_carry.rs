//! [`IrInst::AddCarry`]: constant evaluation and portable lowering for backends without native
//! add-with-carry selection.

use crate::*;
use std::collections::{HashMap, HashSet};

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

/// The [`IrInst::AddCarry`] steps a backend selects itself.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NativeAddCarry {
    /// Operand sizes in bytes.
    pub widths: &'static [u16],
    /// Whether that includes steps without a carry-in. If not, their carry-out is a comparison.
    pub without_carry_in: bool,
}

impl NativeAddCarry {
    pub const NONE: Self = Self {
        widths: &[],
        without_carry_in: false,
    };

    fn selects(self, ty: IntType, has_carry_in: bool) -> bool {
        self.widths.contains(&ty.byte_size()) && (has_carry_in || self.without_carry_in)
    }
}

/// One add-with-carry operation as a backend emits it: both halves of the result at once.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Step {
    pub ty: IntType,
    pub lhs: ValueId,
    pub rhs: ValueId,
    /// `None` when the incoming carry is known to be clear.
    pub carry_in: Option<ValueId>,
    pub subtract: bool,
    pub sum: Option<ValueId>,
    pub carry_out: Option<ValueId>,
}

/// The steps of a function after [`settle_native`], for per-instruction code generation.
#[derive(Clone, Debug, Default)]
pub struct Steps {
    by_first_half: HashMap<ValueId, Step>,
}

impl Steps {
    pub fn collect(func: &IrFunction) -> Self {
        let clear = false_values(func);
        let mut by_first_half = HashMap::new();
        for bb in &func.blocks {
            let mut open: Option<(ValueId, StepKey)> = None;
            for inst in &bb.insts {
                let (Some((key, part)), Some(dst)) = (step_key(inst), inst.dst()) else {
                    open = None;
                    continue;
                };
                if let (CarryPart::Carry, Some((first, k))) = (part, open)
                    && k == key
                    && let Some(step) = by_first_half.get_mut(&first)
                {
                    let step: &mut Step = step;
                    step.carry_out = Some(dst);
                    open = None;
                    continue;
                }
                let (ty, lhs, rhs, carry, subtract) = key;
                let is_sum = part == CarryPart::Sum;
                by_first_half.insert(
                    dst,
                    Step {
                        ty,
                        lhs,
                        rhs,
                        carry_in: (!clear.contains(&carry)).then_some(carry),
                        subtract,
                        sum: is_sum.then_some(dst),
                        carry_out: (!is_sum).then_some(dst),
                    },
                );
                open = is_sum.then_some((dst, key));
            }
        }
        Self { by_first_half }
    }

    /// The step to emit at the instruction defining `dst`; `None` for a `Carry` that belongs to
    /// the `Sum` before it.
    pub fn at(&self, dst: ValueId) -> Option<Step> {
        self.by_first_half.get(&dst).copied()
    }
}

fn false_values(f: &IrFunction) -> HashSet<ValueId> {
    let insts = f.blocks.iter().flat_map(|b| &b.insts);
    insts
        .filter_map(|inst| match inst {
            IrInst::ConstBool { dst, val: false } => Some(*dst),
            _ => None,
        })
        .collect()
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

/// Lowers [`IrInst::AddCarry`] to wrapping arithmetic and comparisons.
///
/// The steps `native` selects stay for [`settle_native`] and the backend. The others gain nothing
/// from an add-with-carry instruction, and lowering them here lets the rest of the pipeline
/// simplify them.
///
/// `wide_registers` marks targets with 32-bit registers: there an 8- or 16-bit sum is computed
/// exactly in `u32`. Elsewhere, and for `u32`, the carry comes from comparing a wrapped partial
/// sum with its operand, which never needs a wider type.
pub fn lower_portable(program: &mut IrProgram, wide_registers: bool, native: NativeAddCarry) {
    for f in &mut program.functions {
        lower_fn(f, wide_registers, |key, has_carry| {
            native.selects(key.0, has_carry)
        });
    }
}

/// Late counterpart of [`lower_portable`] for targets with native steps. Puts the `Carry` of each
/// step right after its `Sum`, where a backend computes both at once, and lowers the steps whose
/// carry-out turned out to be unused, or that `native` no longer selects because the carry-in
/// became a constant. Returns `true` if `func` changed.
pub fn settle_native(func: &mut IrFunction, native: NativeAddCarry) -> bool {
    let steps = |f: &IrFunction| {
        let insts = f.blocks.iter().flat_map(|b| &b.insts);
        insts.filter_map(step_key).collect::<Vec<_>>()
    };
    if steps(func).is_empty() {
        return false;
    }
    crate::opt::dce(func);
    for bb in &mut func.blocks {
        let mut first: HashMap<_, usize> = HashMap::new();
        let mut out: Vec<Vec<IrInst>> = Vec::with_capacity(bb.insts.len());
        for inst in std::mem::take(&mut bb.insts) {
            let Some((key, part)) = step_key(&inst) else {
                out.push(vec![inst]);
                continue;
            };
            // Both halves have the same operands, so the later one may move up to the earlier.
            if let Some(&at) = first.get(&key)
                && out[at].len() == 1
            {
                let before = usize::from(part == CarryPart::Carry);
                out[at].insert(before, inst);
            } else {
                first.insert(key, out.len());
                out.push(vec![inst]);
            }
        }
        bb.insts = out.into_iter().flatten().collect();
    }
    let with_carry: HashSet<StepKey> = steps(func)
        .into_iter()
        .filter_map(|(key, part)| (part == CarryPart::Carry).then_some(key))
        .collect();
    lower_fn(func, false, |key, has_carry| {
        native.selects(key.0, has_carry) && with_carry.contains(key)
    });
    // Lowering computes both halves, whichever was used.
    for _ in 0..4 {
        if !crate::opt::dce(func) {
            break;
        }
    }
    true
}

type StepKey = (IntType, ValueId, ValueId, ValueId, bool);

fn step_key(inst: &IrInst) -> Option<(StepKey, CarryPart)> {
    match *inst {
        IrInst::AddCarry {
            part,
            ty,
            lhs,
            rhs,
            carry,
            subtract,
            ..
        } => Some(((ty, lhs, rhs, carry, subtract), part)),
        _ => None,
    }
}

fn lower_fn(f: &mut IrFunction, wide_registers: bool, keep: impl Fn(&StepKey, bool) -> bool) {
    let mut insts = f.blocks.iter().flat_map(|b| &b.insts);
    if !insts.any(|i| step_key(i).is_some()) {
        return;
    }
    let false_vals = false_values(f);
    let mut next = f.next_val;
    let mut remap = HashMap::new();
    for bb in &mut f.blocks {
        if !bb.insts.iter().any(|i| step_key(i).is_some()) {
            continue;
        }
        let old = std::mem::take(&mut bb.insts);
        let mut b = Builder {
            insts: Vec::with_capacity(old.len() + 8),
            next: &mut next,
        };
        // `(sum, carry)` of the operands already lowered in this block.
        let mut done: HashMap<StepKey, (ValueId, ValueId)> = HashMap::new();
        for inst in old {
            let step = step_key(&inst).filter(|(k, _)| !keep(k, !false_vals.contains(&k.3)));
            let (Some((key, part)), Some(dst)) = (step, inst.dst()) else {
                b.insts.push(inst);
                continue;
            };
            let (sum, out) = *done.entry(key).or_insert_with(|| {
                let (ty, lhs, rhs, carry, subtract) = key;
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

#[cfg(test)]
mod tests {
    use super::*;

    const U8_CHAIN: NativeAddCarry = NativeAddCarry {
        widths: &[1],
        without_carry_in: false,
    };

    /// `x + y + (c != 0)` with both halves apart, returning the halves listed in `used`.
    fn step_fn(used: &[ValueId]) -> IrFunction {
        let u8_ty = IrType::Int(IntType::U8);
        let load = |dst, slot, ty: &IrType| IrInst::LoadLocal {
            dst,
            slot,
            ty: ty.clone(),
        };
        let half = |dst, part| IrInst::AddCarry {
            dst,
            part,
            ty: IntType::U8,
            lhs: 0,
            rhs: 1,
            carry: 2,
            subtract: false,
        };
        let mut insts = vec![
            load(0, 0, &u8_ty),
            load(1, 1, &u8_ty),
            load(2, 2, &IrType::Bool),
            half(3, CarryPart::Carry),
            load(4, 0, &u8_ty),
            half(5, CarryPart::Sum),
        ];
        for &val in used {
            let (slot, ty) = if val == 3 {
                (2, IrType::Bool)
            } else {
                (0, u8_ty.clone())
            };
            insts.push(IrInst::StoreLocal { slot, val, ty });
        }
        IrFunction {
            param_count: 3,
            locals: vec![
                LocalSlot::new(0, "x".into(), u8_ty.clone(), false),
                LocalSlot::new(1, "y".into(), u8_ty.clone(), false),
                LocalSlot::new(2, "c".into(), IrType::Bool, false),
            ],
            ret_ty: IrType::Unit,
            blocks: vec![BasicBlock {
                id: 0,
                insts,
                term: Terminator::Return(None),
            }],
            next_val: 6,
            ..Default::default()
        }
    }

    fn halves(f: &IrFunction) -> Vec<(usize, CarryPart)> {
        let insts = f.blocks[0].insts.iter().enumerate();
        insts
            .filter_map(|(i, inst)| Some((i, step_key(inst)?.1)))
            .collect()
    }

    #[test]
    fn settle_puts_the_carry_after_its_sum() {
        let mut f = step_fn(&[3, 5]);
        assert!(settle_native(&mut f, U8_CHAIN));
        let h = halves(&f);
        assert_eq!(h.len(), 2, "{:?}", f.blocks[0].insts);
        assert_eq!((h[0].1, h[1].1), (CarryPart::Sum, CarryPart::Carry));
        assert_eq!(h[0].0 + 1, h[1].0);
        let steps = Steps::collect(&f);
        let step = steps.at(5).expect("emitted at the sum");
        assert_eq!((step.sum, step.carry_out), (Some(5), Some(3)));
        assert_eq!(step.carry_in, Some(2));
        assert_eq!(steps.at(3), None);
    }

    #[test]
    fn settle_lowers_a_step_without_a_used_carry() {
        let mut f = step_fn(&[5]);
        assert!(settle_native(&mut f, U8_CHAIN));
        assert!(halves(&f).is_empty());
        let compares = |i: &&IrInst| {
            matches!(
                i,
                IrInst::BinOp {
                    op: IrBinOp::Lt,
                    ..
                }
            )
        };
        assert_eq!(f.blocks[0].insts.iter().filter(compares).count(), 0);
    }
}
