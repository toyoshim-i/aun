//! Fixed frontend integer range inference for `T in a..=b` annotations (Phase 3-1).
//!
//! Deliberately separate from `aun-ir`'s VRP optimizer so that which assignments
//! type-check is fixed by the language specification, independent of optimizer changes.

use crate::ast::BinOp;
use aun_ir::{ArithMode, IntType};

/// Closed integer interval `[min, max]` in `i64`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IntRange {
    pub min: i64,
    pub max: i64,
}

impl IntRange {
    pub const fn new(min: i64, max: i64) -> Self {
        Self { min, max }
    }

    pub const fn singleton(v: i64) -> Self {
        Self { min: v, max: v }
    }

    pub const fn full(it: IntType) -> Self {
        match it {
            IntType::U8 => Self::new(0, u8::MAX as i64),
            IntType::I8 => Self::new(i8::MIN as i64, i8::MAX as i64),
            IntType::U16 => Self::new(0, u16::MAX as i64),
            IntType::I16 => Self::new(i16::MIN as i64, i16::MAX as i64),
            IntType::U32 => Self::new(0, u32::MAX as i64),
            IntType::I32 => Self::new(i32::MIN as i64, i32::MAX as i64),
        }
    }

    /// Returns `true` if every value in `other` is contained within `self`.
    pub const fn contains(self, other: IntRange) -> bool {
        self.min <= other.min && other.max <= self.max
    }

    /// Returns the intersection of two intervals, or `None` if disjoint.
    pub fn intersect(self, other: IntRange) -> Option<IntRange> {
        let lo = self.min.max(other.min);
        let hi = self.max.min(other.max);
        (lo <= hi).then_some(Self::new(lo, hi))
    }

    /// Returns the hull (union) of two intervals.
    pub fn union(self, other: IntRange) -> Self {
        Self::new(self.min.min(other.min), self.max.max(other.max))
    }

    /// Clamps `self` into `bounds`.
    pub fn clamp_to(self, bounds: IntRange) -> Self {
        Self::new(
            self.min.clamp(bounds.min, bounds.max),
            self.max.clamp(bounds.min, bounds.max),
        )
    }

    /// Width of the closed interval `max - min + 1` in `u128`.
    pub const fn width(self) -> u128 {
        (self.max as i128 - self.min as i128 + 1) as u128
    }

    /// Fixed frontend range inference for binary operations on integer type `it`.
    pub fn eval_binop(
        op: BinOp,
        mode: ArithMode,
        it: IntType,
        a: IntRange,
        b: IntRange,
    ) -> IntRange {
        let full = Self::full(it);
        match op {
            BinOp::Add => {
                let lo = (a.min as i128) + (b.min as i128);
                let hi = (a.max as i128) + (b.max as i128);
                match mode {
                    ArithMode::Saturating => Self::new(
                        lo.clamp(full.min as i128, full.max as i128) as i64,
                        hi.clamp(full.min as i128, full.max as i128) as i64,
                    ),
                    ArithMode::Checked | ArithMode::Wrapping => {
                        if lo >= full.min as i128 && hi <= full.max as i128 {
                            Self::new(lo as i64, hi as i64)
                        } else {
                            full
                        }
                    }
                }
            }
            BinOp::Sub => {
                let lo = (a.min as i128) - (b.max as i128);
                let hi = (a.max as i128) - (b.min as i128);
                match mode {
                    ArithMode::Saturating => Self::new(
                        lo.clamp(full.min as i128, full.max as i128) as i64,
                        hi.clamp(full.min as i128, full.max as i128) as i64,
                    ),
                    ArithMode::Checked | ArithMode::Wrapping => {
                        if lo >= full.min as i128 && hi <= full.max as i128 {
                            Self::new(lo as i64, hi as i64)
                        } else {
                            full
                        }
                    }
                }
            }
            BinOp::Mul => {
                let corners = [
                    (a.min as i128) * (b.min as i128),
                    (a.min as i128) * (b.max as i128),
                    (a.max as i128) * (b.min as i128),
                    (a.max as i128) * (b.max as i128),
                ];
                let lo = *corners.iter().min().unwrap();
                let hi = *corners.iter().max().unwrap();
                match mode {
                    ArithMode::Saturating => Self::new(
                        lo.clamp(full.min as i128, full.max as i128) as i64,
                        hi.clamp(full.min as i128, full.max as i128) as i64,
                    ),
                    ArithMode::Checked | ArithMode::Wrapping => {
                        if lo >= full.min as i128 && hi <= full.max as i128 {
                            Self::new(lo as i64, hi as i64)
                        } else {
                            full
                        }
                    }
                }
            }
            BinOp::BitAnd => {
                if b.min == b.max && b.min >= 0 {
                    let mask = b.min;
                    let hi = if a.min >= 0 { a.max.min(mask) } else { mask };
                    Self::new(0, hi).clamp_to(full)
                } else if a.min == a.max && a.min >= 0 {
                    let mask = a.min;
                    let hi = if b.min >= 0 { b.max.min(mask) } else { mask };
                    Self::new(0, hi).clamp_to(full)
                } else if a.min >= 0 && b.min >= 0 {
                    Self::new(0, a.max.min(b.max)).clamp_to(full)
                } else {
                    full
                }
            }
            BinOp::Shr => {
                let bits = it.bit_width() as i64;
                if b.min == b.max && (0..bits).contains(&b.min) {
                    let sh = b.min as u32;
                    Self::new(a.min >> sh, a.max >> sh).clamp_to(full)
                } else {
                    full
                }
            }
            BinOp::Rem => {
                if b.min == b.max && b.min > 0 {
                    let k = b.min;
                    if a.min >= 0 {
                        Self::new(0, a.max.min(k - 1)).clamp_to(full)
                    } else {
                        Self::new(-(k - 1), k - 1).clamp_to(full)
                    }
                } else {
                    full
                }
            }
            BinOp::Div => {
                if b.min == b.max && b.min > 0 {
                    Self::new(a.min / b.min, a.max / b.min).clamp_to(full)
                } else {
                    full
                }
            }
            _ => full,
        }
    }

    /// Refines `cur` along a constant comparison `var <op> c` (`then_branch` vs `else_branch`).
    pub fn refine_cmp(cur: IntRange, op: BinOp, c: i64, is_then: bool) -> Option<IntRange> {
        let eff_op = if is_then {
            op
        } else {
            match op {
                BinOp::Lt => BinOp::Ge,
                BinOp::Le => BinOp::Gt,
                BinOp::Gt => BinOp::Le,
                BinOp::Ge => BinOp::Lt,
                BinOp::Eq => BinOp::Ne,
                BinOp::Ne => BinOp::Eq,
                _ => return Some(cur),
            }
        };
        let refined = match eff_op {
            BinOp::Lt => IntRange::new(cur.min, cur.max.min(c.saturating_sub(1))),
            BinOp::Le => IntRange::new(cur.min, cur.max.min(c)),
            BinOp::Gt => IntRange::new(cur.min.max(c.saturating_add(1)), cur.max),
            BinOp::Ge => IntRange::new(cur.min.max(c), cur.max),
            BinOp::Eq => IntRange::new(c, c),
            BinOp::Ne => {
                if cur.min == c {
                    IntRange::new(c.saturating_add(1), cur.max)
                } else if cur.max == c {
                    IntRange::new(cur.min, c.saturating_sub(1))
                } else {
                    cur
                }
            }
            _ => cur,
        };
        cur.intersect(refined)
    }
}
