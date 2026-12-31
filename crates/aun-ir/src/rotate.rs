//! Late formation of [`IrBinOp::RotL`] from the shift-and-merge idiom.
//!
//! Until this pass runs, a rotate is an ordinary `(x << a) | (x >> b)` with `a + b` equal to the
//! bit width, so every other MIR pass sees plain shifts. Rotate operators and hand-written
//! rotates therefore take the same path.

use crate::*;
use std::collections::{HashMap, HashSet};

/// Operand sizes, in bytes, for which a backend lowers [`IrBinOp::RotL`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NativeRotateSupport {
    /// Sizes with a constant count in `1..bit_width`.
    pub constant: &'static [u16],
    /// Sizes with a run-time count.
    pub variable: &'static [u16],
}

impl NativeRotateSupport {
    pub const NONE: Self = Self {
        constant: &[],
        variable: &[],
    };
}

/// `val` rotated left by `count` modulo the width of the unsigned type `ty`.
pub fn eval_rotl(ty: IntType, val: i64, count: i64) -> i64 {
    let width = i64::from(ty.bit_width());
    let mask = (1i64 << width) - 1;
    let (val, n) = (val & mask, count.rem_euclid(width));
    ((val << n) | (val >> (width - n))) & mask
}

/// Splits a left rotate of `bytes` bytes by `count` bits into a left rotate by whole bytes and
/// the remaining one-bit steps (negative: to the right), at most four.
pub fn split_count(bytes: u16, count: u32) -> (u16, i8) {
    let count = count % (u32::from(bytes) * 8);
    let whole = (count + 4) / 8;
    let bits = count as i8 - whole as i8 * 8;
    ((whole as u16) % bytes, bits)
}

/// Replaces rotate idioms the target supports. Returns `true` if `func` changed.
pub fn form_rotates(func: &mut IrFunction, support: NativeRotateSupport) -> bool {
    if support == NativeRotateSupport::NONE {
        return false;
    }
    let mut uses: HashMap<ValueId, usize> = HashMap::new();
    let mut consts: HashMap<ValueId, i64> = HashMap::new();
    let mut binops: HashMap<ValueId, (IrBinOp, ValueId, ValueId)> = HashMap::new();
    for bb in &func.blocks {
        for inst in &bb.insts {
            inst.for_each_use(|v| *uses.entry(v).or_default() += 1);
            match inst {
                IrInst::ConstInt { dst, val, .. } => {
                    consts.insert(*dst, *val);
                }
                IrInst::BinOp {
                    dst,
                    op,
                    mode,
                    ty: IrType::Int(_),
                    lhs,
                    rhs,
                    ..
                } if *mode != ArithMode::Saturating => {
                    binops.insert(*dst, (*op, *lhs, *rhs));
                }
                IrInst::UnOp {
                    dst,
                    op: IrUnOp::Neg,
                    val,
                    ..
                } => {
                    binops.insert(*dst, (IrBinOp::Sub, ValueId::MAX, *val));
                }
                _ => {}
            }
        }
        match bb.term {
            Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } => {
                *uses.entry(v).or_default() += 1;
            }
            _ => {}
        }
    }

    // `amount` is `And(inner, width - 1)`.
    let masked = |amount: ValueId, width: i64| -> Option<ValueId> {
        let &(IrBinOp::BitAnd, l, r) = binops.get(&amount)? else {
            return None;
        };
        let is_mask = |v| consts.get(&v) == Some(&(width - 1));
        if is_mask(r) {
            Some(l)
        } else {
            is_mask(l).then_some(r)
        }
    };
    // `v` is `n` negated modulo `width`.
    let negates = |v: ValueId, n: ValueId, width: i64| {
        matches!(binops.get(&v), Some(&(IrBinOp::Sub, z, m))
            if m == n && (z == ValueId::MAX || consts.get(&z).is_some_and(|c| c % width == 0)))
    };

    let complementary = |up: ValueId, down: ValueId, width: i64| {
        masked(up, width)
            .zip(masked(down, width))
            .is_some_and(|(a, b)| negates(a, b, width) || negates(b, a, width))
    };

    let mut next = func.next_val;
    let mut replaced: HashSet<ValueId> = HashSet::new();
    for bb in &mut func.blocks {
        let loads = same_slot_loads(bb);
        let same = |a: ValueId, b: ValueId| {
            a == b || matches!((loads.get(&a), loads.get(&b)), (Some(x), Some(y)) if x == y)
        };
        let mut out: Vec<IrInst> = Vec::with_capacity(bb.insts.len());
        for mut inst in std::mem::take(&mut bb.insts) {
            if let IrInst::BinOp {
                op,
                mode,
                ty: IrType::Int(it),
                lhs,
                rhs,
                ..
            } = &mut inst
                && matches!(op, IrBinOp::BitOr | IrBinOp::BitXor | IrBinOp::Add)
                && !it.is_signed()
                && [&*lhs, &*rhs].iter().all(|v| uses.get(v) == Some(&1))
            {
                let width = i64::from(it.bit_width());
                let left = |v: ValueId| match *binops.get(&v)? {
                    (IrBinOp::Shl, x, n) => Some((x, x, Some(n))),
                    (IrBinOp::Add, x, y) => Some((x, y, None)),
                    _ => None,
                };
                let right = |v: ValueId| match *binops.get(&v)? {
                    (IrBinOp::Shr, x, n) => Some((x, n)),
                    _ => None,
                };
                let parts = left(*lhs)
                    .zip(right(*rhs))
                    .or_else(|| left(*rhs).zip(right(*lhs)));
                if let Some(((x, x2, up), (y, down))) = parts
                    && same(x, y)
                    && same(x2, y)
                {
                    let up_const = up.map_or(Some(1), |n| consts.get(&n).copied());
                    let size = it.byte_size();
                    let count = match (up_const, consts.get(&down)) {
                        (Some(a), Some(&b))
                            if (1..width).contains(&a)
                                && a + b == width
                                && support.constant.contains(&size) =>
                        {
                            // A byte is enough, and narrow backends see it as an immediate.
                            let dst = next;
                            next += 1;
                            out.push(IrInst::ConstInt {
                                dst,
                                ty: IrType::Int(IntType::U8),
                                val: a,
                            });
                            Some(dst)
                        }
                        // Only `|` keeps `x` for a count of zero, when both halves equal `x`.
                        (None, None)
                            if *op == IrBinOp::BitOr && support.variable.contains(&size) =>
                        {
                            up.filter(|&up| complementary(up, down, width))
                        }
                        _ => None,
                    };
                    if let Some(count) = count {
                        replaced.extend([*lhs, *rhs]);
                        *op = IrBinOp::RotL;
                        *mode = ArithMode::Wrapping;
                        *lhs = y;
                        *rhs = count;
                    }
                }
            }
            out.push(inst);
        }
        bb.insts = out;
    }
    func.next_val = next;
    if replaced.is_empty() {
        return false;
    }
    // Shifts, then the counts and masks only they used, up to `(0 - n) & mask` deep.
    for _ in 0..4 {
        if !crate::opt::dce(func) {
            break;
        }
    }
    true
}

/// Loads of one local that read the same stored value, keyed by `(slot, version)`.
fn same_slot_loads(bb: &BasicBlock) -> HashMap<ValueId, (SlotId, usize)> {
    let mut version = 0;
    let mut loads = HashMap::new();
    for inst in &bb.insts {
        match inst {
            IrInst::LoadLocal { dst, slot, .. } => {
                loads.insert(*dst, (*slot, version));
            }
            IrInst::ConstInt { .. }
            | IrInst::ConstBool { .. }
            | IrInst::BinOp { .. }
            | IrInst::UnOp { .. }
            | IrInst::Cast { .. }
            | IrInst::LoadPtr { .. } => {}
            _ => version += 1,
        }
    }
    loads
}

/// Group single-use logical shifts forming a one-bit funnel shift before
/// register allocation. Both inputs must remain live until the combined
/// instruction. The original operations remain a valid portable fallback.
pub fn schedule_funnel_shifts(f: &mut IrFunction) {
    let mut uses = HashMap::new();
    for b in &f.blocks {
        let mut count = |v| *uses.entry(v).or_insert(0usize) += 1;
        for x in &b.insts {
            x.for_each_use(&mut count);
        }
        b.term.for_each_use(count);
    }
    for b in &mut f.blocks {
        let mut defs = HashMap::new();
        let mut groups = HashMap::new();
        let mut skip = HashSet::new();
        for (i, x) in b.insts.iter().enumerate() {
            if let Some(d) = x.dst() {
                defs.insert(d, i);
            }
            let IrInst::BinOp {
                op: IrBinOp::BitOr,
                ty: IrType::Int(IntType::U8),
                lhs,
                rhs,
                ..
            } = *x
            else {
                continue;
            };
            let shift = |v, kind, n| {
                let j = *defs.get(&v)?;
                let IrInst::BinOp {
                    op,
                    mode: ArithMode::Wrapping,
                    ty: IrType::Int(IntType::U8),
                    lhs,
                    rhs,
                    ..
                } = b.insts[j]
                else {
                    return None;
                };
                (op == kind
                    && uses.get(&v) == Some(&1)
                    && matches!(b.insts[*defs.get(&rhs)?],IrInst::ConstInt{val,..} if val==n))
                .then_some((j, lhs))
            };
            for (a, c) in [(lhs, rhs), (rhs, lhs)] {
                if let Some((r, _)) = shift(a, IrBinOp::Shr, 1)
                    && let Some((l, input)) = shift(c, IrBinOp::Shl, 7)
                {
                    let mut left = b.insts[l].clone();
                    // Only bit zero reaches the result.
                    if let Some(&k) = defs.get(&input)
                        && let IrInst::BinOp {
                            op: IrBinOp::BitAnd,
                            lhs: raw,
                            rhs: mask,
                            ..
                        } = b.insts[k]
                        && uses.get(&input) == Some(&1)
                        && defs
                            .get(&mask)
                            .is_some_and(|&m| matches!(b.insts[m], IrInst::ConstInt { val: 1, .. }))
                        && let IrInst::BinOp { lhs, .. } = &mut left
                    {
                        *lhs = raw;
                        skip.insert(k);
                    }
                    groups.insert(i, [b.insts[r].clone(), left]);
                    skip.extend([r, l]);
                }
            }
        }
        if groups.is_empty() {
            continue;
        }
        // Place the outgoing bit beside its shift if defined later.
        // Only move a pure extraction whose operands are already available.
        let mut pending = HashMap::new();
        let mut outgoing = HashMap::new();
        for (i, x) in b.insts.iter().enumerate() {
            if let Some([IrInst::BinOp { lhs, rhs, .. }, _]) = groups.get(&i) {
                pending.insert((*lhs, *rhs), i);
            }
            if let IrInst::BinOp {
                op: IrBinOp::BitAnd,
                ty: IrType::Int(IntType::U8),
                lhs,
                rhs,
                ..
            } = *x
                && !skip.contains(&i)
                && let Some(group) = pending.remove(&(lhs, rhs))
            {
                outgoing.insert(group, x.clone());
                skip.insert(i);
            }
        }
        let old = std::mem::take(&mut b.insts);
        for (i, x) in old.into_iter().enumerate() {
            if let Some(pair) = groups.remove(&i) {
                b.insts.extend(pair);
            }
            if !skip.contains(&i) {
                b.insts.push(x);
                if let Some(bit) = outgoing.remove(&i) {
                    b.insts.push(bit);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rotate_fn(
        it: IntType,
        tail: impl Fn(&dyn Fn(ValueId, i64) -> IrInst) -> Vec<IrInst>,
    ) -> IrFunction {
        let ty = IrType::Int(it);
        let konst = |dst, val| IrInst::ConstInt {
            dst,
            ty: ty.clone(),
            val,
        };
        let load = |dst, slot| IrInst::LoadLocal {
            dst,
            slot,
            ty: ty.clone(),
        };
        let mut insts = vec![load(0, 0), load(1, 1)];
        insts.extend(tail(&konst));
        IrFunction {
            param_count: 2,
            locals: vec![
                LocalSlot::new(0, "x".into(), ty.clone(), false),
                LocalSlot::new(1, "n".into(), ty.clone(), false),
            ],
            ret_ty: ty.clone(),
            blocks: vec![BasicBlock {
                id: 0,
                insts,
                term: Terminator::Return(Some(9)),
            }],
            next_val: 10,
            ..Default::default()
        }
    }

    fn bin(it: IntType, dst: ValueId, op: IrBinOp, lhs: ValueId, rhs: ValueId) -> IrInst {
        IrInst::BinOp {
            dst,
            op,
            mode: ArithMode::Wrapping,
            ty: IrType::Int(it),
            lhs,
            rhs,
            site_id: 0,
        }
    }

    const BYTES: NativeRotateSupport = NativeRotateSupport {
        constant: &[1],
        variable: &[1],
    };

    fn is_rotated(f: &IrFunction) -> bool {
        crate::verify::verify_function(&IrProgram::default(), f).expect("valid MIR");
        f.blocks[0].insts.iter().any(|i| {
            matches!(
                i,
                IrInst::BinOp {
                    dst: 9,
                    op: IrBinOp::RotL,
                    ..
                }
            )
        })
    }

    #[test]
    fn forms_constant_rotates_only_for_complementary_counts_and_supported_types() {
        let shifts = |it, up, down| {
            rotate_fn(it, |k| {
                vec![
                    k(2, up),
                    k(3, down),
                    bin(it, 4, IrBinOp::Shl, 0, 2),
                    bin(it, 5, IrBinOp::Shr, 0, 3),
                    bin(it, 9, IrBinOp::BitOr, 5, 4),
                ]
            })
        };
        let u8t = IntType::U8;
        for (it, up, down, expect) in [
            (u8t, 3, 5, true),
            (u8t, 3, 4, false),
            (IntType::I8, 3, 5, false),
            (IntType::U16, 3, 13, false),
        ] {
            let mut f = shifts(it, up, down);
            assert_eq!(form_rotates(&mut f, BYTES), expect, "{it:?} {up} {down}");
            assert_eq!(is_rotated(&f), expect);
        }
        // `x + x` is a shift by one, unless it saturates.
        for mode in [ArithMode::Wrapping, ArithMode::Saturating] {
            let mut double = bin(u8t, 4, IrBinOp::Add, 0, 0);
            if let IrInst::BinOp { mode: m, .. } = &mut double {
                *m = mode;
            }
            let mut f = rotate_fn(u8t, |k| {
                vec![
                    k(3, 7),
                    double.clone(),
                    bin(u8t, 5, IrBinOp::Shr, 0, 3),
                    bin(u8t, 9, IrBinOp::BitOr, 4, 5),
                ]
            });
            assert_eq!(form_rotates(&mut f, BYTES), mode == ArithMode::Wrapping);
            assert_eq!(is_rotated(&f), mode == ArithMode::Wrapping);
        }
    }

    #[test]
    fn forms_variable_rotates_only_from_masked_complementary_counts() {
        let u8t = IntType::U8;
        let make = |op, zero| {
            rotate_fn(u8t, |k| {
                vec![
                    k(2, 7),
                    k(3, zero),
                    bin(u8t, 4, IrBinOp::Sub, 3, 1),
                    bin(u8t, 5, IrBinOp::BitAnd, 4, 2),
                    bin(u8t, 6, IrBinOp::BitAnd, 1, 2),
                    bin(u8t, 7, IrBinOp::Shl, 0, 6),
                    bin(u8t, 8, IrBinOp::Shr, 0, 5),
                    bin(u8t, 9, op, 7, 8),
                ]
            })
        };
        for (op, zero, expect) in [
            (IrBinOp::BitOr, 0, true),
            (IrBinOp::BitOr, 8, true),
            (IrBinOp::BitOr, 4, false),
            // For a count of zero this is `x ^ x`.
            (IrBinOp::BitXor, 0, false),
        ] {
            let mut f = make(op, zero);
            assert_eq!(form_rotates(&mut f, BYTES), expect, "{op:?} {zero}");
            assert_eq!(is_rotated(&f), expect);
        }
    }

    #[test]
    fn splits_counts_into_bytes_and_few_steps() {
        for (bytes, ty) in [(1, IntType::U8), (2, IntType::U16), (4, IntType::U32)] {
            for count in 0..u32::from(bytes) * 8 {
                let (whole, bits) = split_count(bytes, count);
                assert!(whole < bytes && (-4..=4).contains(&bits));
                let val = 0x9234_5679 & ((1 << (bytes * 8)) - 1);
                assert_eq!(
                    eval_rotl(ty, val, i64::from(whole) * 8 + i64::from(bits)),
                    eval_rotl(ty, val, i64::from(count))
                );
            }
        }
    }

    #[test]
    fn evaluates_rotation_modulo_the_width() {
        assert_eq!(eval_rotl(IntType::U8, 0x81, 1), 0x03);
        assert_eq!(eval_rotl(IntType::U8, 0x81, 8), 0x81);
        assert_eq!(eval_rotl(IntType::U16, 0x8001, 17), 0x0003);
        assert_eq!(eval_rotl(IntType::U32, 0x8000_0001, 31), 0xC000_0000);
    }
}
