//! Target-customizable machine-code cost model for MIR optimization passes (#553).
//!
//! Middle-end passes (such as the function inliner) query [`TargetCostModel`] instead of
//! hardcoding ISA-specific instruction byte weights inside `aun-ir`. Backends that do not
//! specialize a cost model inherit [`DefaultCostModel`], while backends such as Z80, SPC700,
//! 6502, or ARM can supply accurate per-instruction byte estimates and size thresholds.

use crate::opt::OptConfig;
use crate::{
    ArithMode, IntType, IrBinOp, IrFunction, IrInst, IrType, OptGoal, Terminator, ValueId,
};
use std::collections::{HashMap, HashSet};

/// Counts non-empty, non-comment, non-label assembly instructions in an `asm!` template.
pub fn inline_asm_inst_count(template: &str) -> usize {
    let mut count = 0usize;
    let lines: Vec<&str> = if template.contains('\n') {
        template.lines().collect()
    } else {
        template.split(';').collect()
    };
    for raw in lines {
        let code = if template.contains('\n') {
            raw.split(';')
                .next()
                .unwrap_or("")
                .split("//")
                .next()
                .unwrap_or("")
        } else {
            raw.split("//").next().unwrap_or("")
        };
        let t = code.trim();
        if t.is_empty() || t.ends_with(':') {
            continue;
        }
        count += 1;
    }
    count
}

/// Target-customizable cost model queried by target-independent MIR passes.
pub trait TargetCostModel: Sync {
    /// Estimated encoded code size (in bytes) of a single MIR instruction inside `callee`.
    fn inst_bytes(
        &self,
        callee: &IrFunction,
        inst: &IrInst,
        const_ints: &HashMap<ValueId, i64>,
    ) -> usize;

    /// Estimated encoded code size (in bytes) of a block terminator.
    fn term_bytes(&self, term: &Terminator) -> usize {
        match term {
            Terminator::Branch { .. } => 5,
            Terminator::Goto(_) => 2,
            Terminator::Return(_) | Terminator::Unreachable => 0,
        }
    }

    /// Estimated call-site overhead (in bytes) for calling `callee` (e.g. `call` + arg setup).
    fn call_site_bytes(&self, callee: &IrFunction) -> usize {
        3 + callee.param_count.saturating_mul(2)
    }

    /// Estimated encoded code size (in bytes) of a direct static scalar `LoadPtr`/`StorePtr`
    /// whose address is a compile-time constant (`AddrGlobal` + optional `FieldAddr` /
    /// constant `IndexAddr` chain). Returns `Some(bytes)` when the target folds the entire
    /// address chain into the load/store instruction itself (e.g. Z80 `ld a,(nn)` /
    /// `ld hl,(nn)` = 3 B), or `None` to fall back to per-instruction `inst_bytes`.
    fn direct_static_mem_bytes(&self, _ty: &IrType, _is_store: bool) -> Option<usize> {
        None
    }

    /// Estimated encoded code size (in bytes) of `callee`'s body (excluding its trailing `ret`).
    fn fn_body_bytes(&self, callee: &IrFunction) -> usize {
        let mut const_ints: HashMap<ValueId, i64> = HashMap::new();
        for b in &callee.blocks {
            for inst in &b.insts {
                if let IrInst::ConstInt { dst, val, .. } = inst {
                    const_ints.insert(*dst, *val);
                }
            }
        }
        // Identify compile-time constant static address chains (`AddrGlobal` -> `FieldAddr*` /
        // constant `IndexAddr*`) that targets with absolute addressing fold directly into scalar
        // `LoadPtr`/`StorePtr` instructions without materializing intermediate address values.
        let mut const_static_addrs: HashSet<ValueId> = HashSet::new();
        loop {
            let mut added = false;
            for b in &callee.blocks {
                for inst in &b.insts {
                    let candidate = match inst {
                        IrInst::AddrGlobal { dst, .. } => Some(*dst),
                        IrInst::FieldAddr { dst, base, .. }
                            if const_static_addrs.contains(base) =>
                        {
                            Some(*dst)
                        }
                        IrInst::IndexAddr {
                            dst, base, index, ..
                        } if const_static_addrs.contains(base)
                            && const_ints.contains_key(index) =>
                        {
                            Some(*dst)
                        }
                        _ => None,
                    };
                    if let Some(d) = candidate
                        && const_static_addrs.insert(d)
                    {
                        added = true;
                    }
                }
            }
            if !added {
                break;
            }
        }

        let mut folded_addrs = const_static_addrs.clone();
        if !folded_addrs.is_empty() {
            for b in &callee.blocks {
                match b.term {
                    Terminator::Branch { cond, .. } | Terminator::Return(Some(cond)) => {
                        folded_addrs.remove(&cond);
                    }
                    Terminator::Goto(_) | Terminator::Return(None) | Terminator::Unreachable => {}
                }
            }
            loop {
                let mut removed = false;
                for b in &callee.blocks {
                    for inst in &b.insts {
                        inst.for_each_use(|u| {
                            if !folded_addrs.contains(&u) {
                                return;
                            }
                            let folded_use = match inst {
                                IrInst::FieldAddr { dst, base, .. } => {
                                    *base == u && folded_addrs.contains(dst)
                                }
                                IrInst::IndexAddr {
                                    dst, base, index, ..
                                } => *base == u && *index != u && folded_addrs.contains(dst),
                                IrInst::LoadPtr { addr, ty, .. } => {
                                    *addr == u && self.direct_static_mem_bytes(ty, false).is_some()
                                }
                                IrInst::StorePtr { addr, val, ty, .. } => {
                                    *addr == u
                                        && *val != u
                                        && self.direct_static_mem_bytes(ty, true).is_some()
                                }
                                _ => false,
                            };
                            if !folded_use && folded_addrs.remove(&u) {
                                removed = true;
                            }
                        });
                    }
                }
                if !removed {
                    break;
                }
            }
        }

        let mut bytes = 0usize;
        for b in &callee.blocks {
            for inst in &b.insts {
                if inst.dst().is_some_and(|d| folded_addrs.contains(&d)) {
                    continue;
                }
                let inst_b = match inst {
                    IrInst::LoadPtr { addr, ty, .. } if const_static_addrs.contains(addr) => self
                        .direct_static_mem_bytes(ty, false)
                        .unwrap_or_else(|| self.inst_bytes(callee, inst, &const_ints)),
                    IrInst::StorePtr { addr, ty, .. } if const_static_addrs.contains(addr) => self
                        .direct_static_mem_bytes(ty, true)
                        .unwrap_or_else(|| self.inst_bytes(callee, inst, &const_ints)),
                    _ => self.inst_bytes(callee, inst, &const_ints),
                };
                bytes = bytes.saturating_add(inst_b);
            }
            bytes = bytes.saturating_add(self.term_bytes(&b.term));
        }
        bytes
    }

    /// Maximum estimated body byte size for `is_tiny_leaf` inlining.
    ///
    /// Returns `Some(max_bytes)` when `is_tiny_leaf` should be gated on encoded byte size
    /// (for instance under `OptGoal::Size` or across `Resident -> Overlay` boundaries so
    /// small-MIR-count ops like `MemSet`/`MemCopy` are not duplicated as large inline loops),
    /// or `None` to rely on the MIR instruction count threshold alone.
    fn max_tiny_leaf_bytes(
        &self,
        callee: &IrFunction,
        caller_in_overlay: bool,
        goal: OptGoal,
    ) -> Option<usize> {
        if goal == OptGoal::Size || caller_in_overlay {
            Some(self.call_site_bytes(callee).saturating_add(4))
        } else {
            None
        }
    }

    /// Maximum estimated body byte size for `is_hot_small_leaf` inlining when the caller
    /// resides in a code overlay.
    ///
    /// Returns `Some(max_bytes)` when the target permits small `#[hot]` / `asm!` / wide-target
    /// leaf helpers to inline into an overlay caller (subject to `callee_body_bytes <= max_bytes`),
    /// or `None` to forbid `is_hot_small_leaf` inside overlays (tight 8-bit overlay budgets).
    fn max_overlay_hot_small_leaf_bytes(
        &self,
        _callee: &IrFunction,
        _same_placement: bool,
        _goal: OptGoal,
    ) -> Option<usize> {
        None
    }

    /// Returns `true` when `pub fn` tiny leaves (already gated by `max_tiny_leaf_bytes`) may
    /// inline into an overlay caller.
    fn allow_overlay_pub_tiny_leaf(
        &self,
        _callee: &IrFunction,
        _same_placement: bool,
        _goal: OptGoal,
    ) -> bool {
        false
    }

    /// Maximum estimated body byte size for `is_size_neutral_small` inlining under
    /// `OptGoal::Size` for a private leaf helper with `call_count` call sites.
    fn max_size_neutral_bytes(&self, call_count: usize) -> usize {
        match call_count {
            2 => 10,
            3 => 7,
            _ => 0,
        }
    }

    /// Returns `true` when `inst` lowers to an out-of-line runtime helper call (clobbering
    /// caller-saved registers and emitting call setup), so the inliner treats the containing
    /// function as non-leaf and charges extra instruction weight.
    fn is_runtime_call_inst(&self, inst: &IrInst, consts: &HashSet<ValueId>) -> bool {
        matches!(
            inst,
            IrInst::BcdFromInt { .. } | IrInst::BcdChain { .. } | IrInst::BcdChainConst { .. }
        ) && consts.len() < usize::MAX
    }
}

/// Target-independent default [`TargetCostModel`] parameterized by pointer size and native
/// wide arithmetic capability.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DefaultCostModel {
    pub ptr_bytes: usize,
    pub native_wide_arith: bool,
}

impl DefaultCostModel {
    pub const fn from_config(cfg: &OptConfig) -> Self {
        Self {
            ptr_bytes: cfg.data_layout.pointer_bytes as usize,
            native_wide_arith: cfg.inline_policy.max_tiny_leaf_insts >= 10,
        }
    }

    fn ty_bytes(&self, ty: &IrType) -> usize {
        match ty {
            IrType::Int(it) => it.byte_size() as usize,
            IrType::Fixed { base, .. } => base.byte_size() as usize,
            IrType::Bool | IrType::Enum { .. } => 1,
            IrType::Ref { .. }
            | IrType::VolatileRef { .. }
            | IrType::FnPtr(_)
            | IrType::Handle(_) => self.ptr_bytes,
            _ => 4,
        }
    }
}

impl TargetCostModel for DefaultCostModel {
    fn inst_bytes(
        &self,
        callee: &IrFunction,
        inst: &IrInst,
        const_ints: &HashMap<ValueId, i64>,
    ) -> usize {
        match inst {
            IrInst::ConstInt { .. } | IrInst::ConstBool { .. } | IrInst::Phi { .. } => 0,
            IrInst::LoadLocal { slot, .. } if (*slot as usize) < callee.param_count => 0,
            IrInst::LoadLocal { ty, .. } | IrInst::StoreLocal { ty, .. } => {
                if self.native_wide_arith {
                    4
                } else if self.ty_bytes(ty) <= 1 {
                    2
                } else {
                    3
                }
            }
            IrInst::BinOp {
                op, mode, ty, rhs, ..
            } => {
                let w = self.ty_bytes(ty);
                let is_signed = matches!(
                    ty,
                    IrType::Int(IntType::I8 | IntType::I16 | IntType::I32)
                        | IrType::Fixed {
                            base: IntType::I8 | IntType::I16 | IntType::I32,
                            ..
                        }
                );
                let sat_extra = if matches!(mode, ArithMode::Saturating) {
                    if w <= 1 { 4 } else { 8 }
                } else {
                    0
                };
                if self.native_wide_arith {
                    let base = match op {
                        IrBinOp::Div | IrBinOp::Rem => 8,
                        _ => 4,
                    };
                    return base + sat_extra;
                }
                match op {
                    IrBinOp::Shl | IrBinOp::Shr => {
                        let shift_amt = const_ints
                            .get(rhs)
                            .copied()
                            .filter(|&v| (0..=16).contains(&v))
                            .map(|v| v as usize);
                        if w <= 1 {
                            shift_amt.map_or(8, |k| k * 2)
                        } else if w == 2 {
                            shift_amt.map_or(12, |k| k * 4)
                        } else {
                            16
                        }
                    }
                    IrBinOp::Eq
                    | IrBinOp::Ne
                    | IrBinOp::Lt
                    | IrBinOp::Le
                    | IrBinOp::Gt
                    | IrBinOp::Ge => {
                        if w <= 1 {
                            if is_signed { 6 } else { 3 }
                        } else if w == 2 {
                            if is_signed { 10 } else { 6 }
                        } else {
                            14
                        }
                    }
                    IrBinOp::Mul | IrBinOp::MulFixedTrunc | IrBinOp::Div | IrBinOp::Rem => 10,
                    IrBinOp::Add
                    | IrBinOp::Sub
                    | IrBinOp::BitAnd
                    | IrBinOp::BitOr
                    | IrBinOp::BitXor => {
                        let base = if w <= 1 {
                            2
                        } else if w == 2 {
                            if matches!(op, IrBinOp::Sub) { 5 } else { 4 }
                        } else {
                            10
                        };
                        base + sat_extra
                    }
                }
            }
            IrInst::UnOp { ty, .. } => {
                if self.native_wide_arith {
                    4
                } else {
                    let w = self.ty_bytes(ty);
                    if w <= 1 {
                        2
                    } else if w == 2 {
                        5
                    } else {
                        10
                    }
                }
            }
            IrInst::Cast { to_ty, .. } => {
                if self.native_wide_arith || self.ty_bytes(to_ty) > 1 {
                    4
                } else {
                    2
                }
            }
            IrInst::LoadPtr { ty, .. } | IrInst::StorePtr { ty, .. } => {
                if self.native_wide_arith {
                    4
                } else {
                    let w = self.ty_bytes(ty);
                    if w <= 1 {
                        3
                    } else if w == 2 {
                        6
                    } else {
                        12
                    }
                }
            }
            IrInst::AddrGlobal { .. }
            | IrInst::AddrLocal { .. }
            | IrInst::AddrFn { .. }
            | IrInst::FieldAddr { .. }
            | IrInst::IndexAddr { .. } => 4,
            IrInst::MemCopy { len, .. } | IrInst::MemSet { len, .. } => {
                if *len <= 2 {
                    6
                } else if self.native_wide_arith {
                    16
                } else {
                    13
                }
            }
            IrInst::MemFill {
                elem_size, count, ..
            } => {
                if elem_size.saturating_mul(*count) <= 2 {
                    6
                } else if self.native_wide_arith {
                    16
                } else {
                    13
                }
            }
            IrInst::InlineAsm {
                template,
                inputs,
                outputs,
                dst,
                ..
            } => {
                inline_asm_inst_count(template) * 2
                    + (inputs.len() + outputs.len() + usize::from(dst.is_some())) * 2
            }
            _ => 10,
        }
    }

    fn direct_static_mem_bytes(&self, ty: &IrType, _is_store: bool) -> Option<usize> {
        if self.native_wide_arith {
            return None;
        }
        match self.ty_bytes(ty) {
            1 => Some(3),
            2 => Some(6),
            _ => None,
        }
    }

    fn call_site_bytes(&self, callee: &IrFunction) -> usize {
        let call_op = if self.native_wide_arith { 4 } else { 3 };
        call_op + callee.param_count.saturating_mul(2)
    }

    fn max_overlay_hot_small_leaf_bytes(
        &self,
        callee: &IrFunction,
        same_placement: bool,
        goal: OptGoal,
    ) -> Option<usize> {
        if self.native_wide_arith && goal == OptGoal::Speed {
            if same_placement {
                Some(usize::MAX)
            } else {
                Some(self.call_site_bytes(callee).saturating_add(32))
            }
        } else {
            None
        }
    }

    fn allow_overlay_pub_tiny_leaf(
        &self,
        _callee: &IrFunction,
        same_placement: bool,
        goal: OptGoal,
    ) -> bool {
        self.native_wide_arith && (goal == OptGoal::Speed || same_placement)
    }

    fn is_runtime_call_inst(&self, inst: &IrInst, consts: &HashSet<ValueId>) -> bool {
        match inst {
            IrInst::BinOp {
                op: IrBinOp::Mul | IrBinOp::MulFixedTrunc,
                ty,
                lhs,
                rhs,
                ..
            } if !self.native_wide_arith => {
                let wide_or_fixed = matches!(
                    ty,
                    IrType::Fixed { .. }
                        | IrType::Int(IntType::U16 | IntType::I16 | IntType::U32 | IntType::I32)
                );
                wide_or_fixed && !consts.contains(lhs) && !consts.contains(rhs)
            }
            IrInst::BinOp {
                op: IrBinOp::Div | IrBinOp::Rem,
                ty,
                rhs,
                ..
            } if !self.native_wide_arith => {
                let wide_or_fixed = matches!(
                    ty,
                    IrType::Fixed { .. }
                        | IrType::Int(IntType::U16 | IntType::I16 | IntType::U32 | IntType::I32)
                );
                wide_or_fixed && !consts.contains(rhs)
            }
            IrInst::BcdFromInt { .. } | IrInst::BcdChain { .. } | IrInst::BcdChainConst { .. } => {
                true
            }
            _ => false,
        }
    }
}
