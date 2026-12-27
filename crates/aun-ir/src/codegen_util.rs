//! Shared target-independent backend codegen utilities (`aun-ir::codegen_util`).
//!
//! Centralizes common helpers previously duplicated across 32/64-bit and 16-bit backends:
//! - [`PhiCopyMap`] and [`collect_phi_copies`] for parallel Phi-edge copy lowering
//! - [`is_signed_ty`] scalar signedness query
//! - [`ValExt`] known upper-bit extension tracking for sub-word values in wide registers
//! - [`MinMaxKind`], [`classify_select_min_max`], [`BoundDir`], [`parse_int_cmp_bound`], and
//!   [`const_matches_int_bound`] for algebraic `Min`/`Max`/`Clamp` recognition

use crate::{BlockId, IntType, IrBinOp, IrFunction, IrInst, IrProgram, IrType, ValueId};
use std::collections::HashMap;

/// Generic edge-indexed Phi copies `(dst, src, byte_size)` keyed by `(pred_bb, succ_bb)`.
pub type MappedPhiCopyMap<T> = HashMap<(BlockId, BlockId), Vec<(T, T, u16)>>;

/// Edge-indexed Phi copies `(dst_val, incoming_val, byte_size)` keyed by `(pred_bb, succ_bb)`.
pub type PhiCopyMap = MappedPhiCopyMap<ValueId>;

/// Collects all Phi incoming edges of `func` into a [`PhiCopyMap`], computing each Phi's
/// byte width using `program.type_size`.
pub fn collect_phi_copies(program: &IrProgram, func: &IrFunction) -> PhiCopyMap {
    collect_phi_copies_mapped(program, func, |v| v)
}

/// Collects all Phi incoming edges of `func`, mapping each [`ValueId`] through `map_val`
/// (e.g. to resolved static RAM addresses for address-addressed backends like `m68k`/`i8086`).
pub fn collect_phi_copies_mapped<T>(
    program: &IrProgram,
    func: &IrFunction,
    mut map_val: impl FnMut(ValueId) -> T,
) -> MappedPhiCopyMap<T>
where
    T: Copy,
{
    let mut map: MappedPhiCopyMap<T> = HashMap::new();
    for bb in &func.blocks {
        for inst in &bb.insts {
            if let IrInst::Phi { dst, ty, incoming } = inst {
                let d = map_val(*dst);
                let sz = program.type_size(ty);
                for &(pred_bb, val) in incoming {
                    let s = map_val(val);
                    map.entry((pred_bb, bb.id)).or_default().push((d, s, sz));
                }
            }
        }
    }
    map
}

/// Returns `true` if `ty` is a signed integer, signed enum representation, or signed fixed-point type.
pub fn is_signed_ty(ty: &IrType) -> bool {
    match ty {
        IrType::Int(i) | IrType::Enum { repr: i, .. } | IrType::Fixed { base: i, .. } => {
            i.is_signed()
        }
        _ => false,
    }
}

/// Known upper-bit extension state of a sub-word scalar held in a 32/64-bit register.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ValExt {
    Unknown,
    ZeroExt8,
    SignExt8,
    ZeroExt16,
    SignExt16,
    Full,
}

impl ValExt {
    pub const fn from_load(sz: u16, signed: bool) -> Self {
        match (sz, signed) {
            (1, false) => Self::ZeroExt8,
            (1, true) => Self::SignExt8,
            (2, false) => Self::ZeroExt16,
            (2, true) => Self::SignExt16,
            _ => Self::Full,
        }
    }

    pub const fn from_const_u32(v: u32, sz: u16) -> Self {
        match sz {
            1 => Self::ZeroExt8,
            2 => Self::ZeroExt16,
            _ => {
                if v <= 0xFF {
                    Self::ZeroExt8
                } else if v <= 0xFFFF {
                    Self::ZeroExt16
                } else {
                    Self::Full
                }
            }
        }
    }

    pub const fn satisfies(self, sz: u16, signed: bool) -> bool {
        match (sz, signed) {
            (1, false) => matches!(self, Self::ZeroExt8),
            (1, true) => matches!(self, Self::SignExt8),
            (2, false) => matches!(self, Self::ZeroExt16 | Self::ZeroExt8),
            (2, true) => matches!(self, Self::SignExt16 | Self::SignExt8 | Self::ZeroExt8),
            _ => true,
        }
    }
}

/// Algebraic `Min`/`Max` kind recognized from a `Cmp + Select` pair.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MinMaxKind {
    Min,
    Max,
}

/// Classifies `Select(lhs cmp_op rhs, true_val, false_val)` where `(true_val, false_val)` equals
/// `(lhs, rhs)` (`true_matches_lhs == true`) or `(rhs, lhs)` (`true_matches_lhs == false`).
pub const fn classify_select_min_max(
    cmp_op: IrBinOp,
    true_matches_lhs: bool,
) -> Option<MinMaxKind> {
    match (cmp_op, true_matches_lhs) {
        (IrBinOp::Lt | IrBinOp::Le, true) | (IrBinOp::Gt | IrBinOp::Ge, false) => {
            Some(MinMaxKind::Min)
        }
        (IrBinOp::Gt | IrBinOp::Ge, true) | (IrBinOp::Lt | IrBinOp::Le, false) => {
            Some(MinMaxKind::Max)
        }
        _ => None,
    }
}

/// Normalized one-sided integer comparison bound for clamp recognition.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BoundDir {
    /// Condition holds when `x < bound`.
    Lt(i32),
    /// Condition holds when `x > bound`.
    Gt(i32),
}

impl BoundDir {
    /// Returns the logically negated bound direction, if representable without `i32` overflow.
    pub const fn invert(self) -> Option<Self> {
        match self {
            Self::Lt(b) => match b.checked_sub(1) {
                Some(v) => Some(Self::Gt(v)),
                None => None,
            },
            Self::Gt(b) => match b.checked_add(1) {
                Some(v) => Some(Self::Lt(v)),
                None => None,
            },
        }
    }
}

/// Checks whether raw constant integer `raw` (interpreted as `to_it`) equals `bound`.
pub const fn const_matches_int_bound(raw: i64, bound: i32, to_it: IntType) -> bool {
    let b = bound as i64;
    match to_it {
        IntType::I8 => (raw as i8 as i64) == b,
        IntType::U8 => (raw as u8 as i64) == b,
        IntType::I16 => (raw as i16 as i64) == b,
        IntType::U16 => (raw as u16 as i64) == b,
        IntType::I32 => (raw as i32 as i64) == b,
        IntType::U32 => (raw as u32 as i64) == b,
    }
}

/// Extracts `(x, cmp_int_ty, BoundDir, cmp_inst_idx)` from a comparison `BinOp` defining `cond`
/// against a known constant in `consts`.
pub fn parse_int_cmp_bound(
    insts: &[IrInst],
    cond: ValueId,
    consts: &HashMap<ValueId, (i64, IntType)>,
    allow_u32_pos: bool,
) -> Option<(ValueId, IntType, BoundDir, usize)> {
    let (idx, inst) = insts
        .iter()
        .enumerate()
        .find(|(_, i)| i.dst() == Some(cond))?;
    let IrInst::BinOp {
        op,
        ty: IrType::Int(it),
        lhs,
        rhs,
        ..
    } = *inst
    else {
        return None;
    };
    if matches!(it, IntType::U32) && !allow_u32_pos {
        return None;
    }
    let to_i32 = |c: i64| -> Option<i32> {
        match it {
            IntType::I8 => Some(i32::from(c as i8)),
            IntType::I16 => Some(i32::from(c as i16)),
            IntType::I32 => Some(c as i32),
            IntType::U8 => Some(i32::from(c as u8)),
            IntType::U16 => Some(i32::from(c as u16)),
            IntType::U32 => {
                if (0..=i64::from(i32::MAX)).contains(&c) {
                    Some(c as i32)
                } else {
                    None
                }
            }
        }
    };
    let (x, eff_op, k) = if let Some(&(c, ct)) = consts.get(&rhs)
        && (ct == it || (it == IntType::U32 && ct == IntType::I32))
    {
        (lhs, op, to_i32(c)?)
    } else if let Some(&(c, ct)) = consts.get(&lhs)
        && (ct == it || (it == IntType::U32 && ct == IntType::I32))
    {
        let swapped = match op {
            IrBinOp::Lt => IrBinOp::Gt,
            IrBinOp::Le => IrBinOp::Ge,
            IrBinOp::Gt => IrBinOp::Lt,
            IrBinOp::Ge => IrBinOp::Le,
            _ => return None,
        };
        (rhs, swapped, to_i32(c)?)
    } else {
        return None;
    };
    let dir = match eff_op {
        IrBinOp::Lt => BoundDir::Lt(k),
        IrBinOp::Le => BoundDir::Lt(k.checked_add(1)?),
        IrBinOp::Gt => BoundDir::Gt(k),
        IrBinOp::Ge => BoundDir::Gt(k.checked_sub(1)?),
        _ => return None,
    };
    Some((x, it, dir, idx))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn val_ext_and_min_max_classification_work() {
        assert!(ValExt::ZeroExt8.satisfies(1, false));
        assert!(!ValExt::ZeroExt8.satisfies(1, true));
        assert!(ValExt::ZeroExt8.satisfies(2, true));
        assert!(ValExt::from_const_u32(200, 4).satisfies(1, false));
        assert_eq!(
            classify_select_min_max(IrBinOp::Lt, true),
            Some(MinMaxKind::Min)
        );
        assert_eq!(
            classify_select_min_max(IrBinOp::Lt, false),
            Some(MinMaxKind::Max)
        );
        assert_eq!(
            classify_select_min_max(IrBinOp::Ge, true),
            Some(MinMaxKind::Max)
        );
        assert_eq!(BoundDir::Lt(10).invert(), Some(BoundDir::Gt(9)));
        assert_eq!(BoundDir::Gt(-5).invert(), Some(BoundDir::Lt(-4)));
    }
}
