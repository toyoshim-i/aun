//! Cost model for the 68000: like the default model for wide targets, except that 32-bit
//! multiplication and division call runtime helpers.

use aun_ir::cost_model::{DefaultCostModel, TargetCostModel};
use aun_ir::{IntType, IrBinOp, IrFunction, IrInst, IrType, OptGoal, Terminator, ValueId};
use std::collections::{HashMap, HashSet};

pub(crate) struct M68kCostModel(pub(crate) DefaultCostModel);

/// Whether `inst` calls a 32-bit arithmetic helper. A constant divisor or factor counts as
/// inline code, since most of them become shifts, additions or a multiplication by a
/// reciprocal.
fn calls_wide_helper(inst: &IrInst, is_const: impl Fn(&ValueId) -> bool) -> bool {
    let IrInst::BinOp {
        op, ty, lhs, rhs, ..
    } = inst
    else {
        return false;
    };
    let wide = match ty {
        IrType::Int(it) | IrType::Fixed { base: it, .. } => {
            matches!(it, IntType::U32 | IntType::I32)
        }
        _ => false,
    };
    wide && match op {
        IrBinOp::Mul | IrBinOp::MulFixedTrunc => !is_const(lhs) && !is_const(rhs),
        IrBinOp::Div | IrBinOp::Rem => !is_const(rhs),
        _ => false,
    }
}

impl TargetCostModel for M68kCostModel {
    fn inst_bytes(
        &self,
        callee: &IrFunction,
        inst: &IrInst,
        const_ints: &HashMap<ValueId, i64>,
    ) -> usize {
        if calls_wide_helper(inst, |v| const_ints.contains_key(v)) {
            // Two operand moves, `jsr` and a move of the result.
            return 12;
        }
        self.0.inst_bytes(callee, inst, const_ints)
    }

    fn term_bytes(&self, term: &Terminator) -> usize {
        self.0.term_bytes(term)
    }

    fn call_site_bytes(&self, callee: &IrFunction) -> usize {
        self.0.call_site_bytes(callee)
    }

    fn direct_static_mem_bytes(&self, ty: &IrType, is_store: bool) -> Option<usize> {
        self.0.direct_static_mem_bytes(ty, is_store)
    }

    fn max_tiny_leaf_bytes(
        &self,
        callee: &IrFunction,
        caller_in_overlay: bool,
        goal: OptGoal,
    ) -> Option<usize> {
        self.0.max_tiny_leaf_bytes(callee, caller_in_overlay, goal)
    }

    fn max_overlay_hot_small_leaf_bytes(
        &self,
        callee: &IrFunction,
        same_placement: bool,
        goal: OptGoal,
    ) -> Option<usize> {
        self.0
            .max_overlay_hot_small_leaf_bytes(callee, same_placement, goal)
    }

    fn allow_overlay_pub_tiny_leaf(
        &self,
        callee: &IrFunction,
        same_placement: bool,
        goal: OptGoal,
    ) -> bool {
        self.0
            .allow_overlay_pub_tiny_leaf(callee, same_placement, goal)
    }

    fn max_size_neutral_bytes(&self, call_count: usize) -> usize {
        self.0.max_size_neutral_bytes(call_count)
    }

    fn is_runtime_call_inst(&self, inst: &IrInst, consts: &HashSet<ValueId>) -> bool {
        calls_wide_helper(inst, |v| consts.contains(v)) || self.0.is_runtime_call_inst(inst, consts)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use aun_ir::ArithMode;

    #[test]
    fn only_wide_multiplication_and_division_of_variables_call_helpers() {
        let bin = |op, it| IrInst::BinOp {
            site_id: 0,
            dst: 3,
            op,
            mode: ArithMode::Wrapping,
            lhs: 1,
            rhs: 2,
            ty: IrType::Int(it),
        };
        let none = HashSet::new();
        let rhs_const = HashSet::from([2]);
        let cfg = aun_ir::TargetArch::M68k.opt_profile().opt_config;
        let model = M68kCostModel(DefaultCostModel::from_config(&cfg));
        for op in [IrBinOp::Mul, IrBinOp::Div, IrBinOp::Rem] {
            assert!(model.is_runtime_call_inst(&bin(op, IntType::U32), &none));
            assert!(!model.is_runtime_call_inst(&bin(op, IntType::I32), &rhs_const));
            assert!(!model.is_runtime_call_inst(&bin(op, IntType::U16), &none));
        }
        assert!(!model.is_runtime_call_inst(&bin(IrBinOp::Add, IntType::U32), &none));
    }
}
