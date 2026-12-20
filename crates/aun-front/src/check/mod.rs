//! Type checker, Second-Class Reference borrow checker, and AST-to-IR lowering.

use crate::ast::*;
use crate::diag::Diagnostic;
use aun_ir::*;
use std::collections::HashMap;

mod bcd;
mod div64;
mod erase;
mod exit_hooks;
mod expr;
mod items;
mod matching;
mod range;
mod stmt;
#[cfg(test)]
mod tests;

pub(super) use range::IntRange;

#[derive(Debug, Clone)]
pub(super) struct BitFieldInfo {
    pub name: String,
    pub ty: IrType,
    pub declared_range: Option<IntRange>,
    pub value_range: Option<IntRange>,
    pub byte_offset: u16,
    pub bit_offset: u8,
    pub bit_width: u8,
}

#[derive(Debug, Clone)]
pub(super) struct FnSig {
    pub(super) id: u32,
    pub(super) is_extern: bool,
    pub(super) is_unsafe: bool,
    pub(super) params: Vec<IrType>,
    pub(super) param_ranges: Vec<Option<IntRange>>,
    pub(super) ret_ty: IrType,
    pub(super) ret_range: Option<IntRange>,
}

#[derive(Debug, Clone)]
struct VarInfo {
    pub(super) slot: SlotId,
    pub(super) ty: IrType,
    pub(super) mutable: bool,
}

/// Place path used for second-class alias/borrow checking in call arguments.
#[derive(Debug, Clone, PartialEq, Eq)]
struct BorrowPlace {
    pub(super) root: String,
    pub(super) fields: Vec<String>,
    pub(super) mutable: bool,
}

impl BorrowPlace {
    /// Returns true if `self` and `other` overlap and at least one is mutable.
    pub(super) fn conflicts_with(&self, other: &BorrowPlace) -> bool {
        if !(self.mutable || other.mutable) {
            return false;
        }
        if self.root != other.root {
            return false;
        }
        // Prefix overlap: e.g. `s` overlaps `s.x`, `s.x` overlaps `s.x`,
        // but `s.x` and `s.y` are disjoint!
        let min_len = self.fields.len().min(other.fields.len());
        self.fields[..min_len] == other.fields[..min_len]
    }
}

#[derive(Debug, Clone)]
pub(super) struct SoaPoolInfo {
    pub struct_id: u32,
    pub capacity: u16,
    pub fields: Vec<(String, u32, IrType, u16)>,
}

pub struct Checker {
    pub(super) program: IrProgram,
    pub(super) diagnostics: Vec<Diagnostic>,
    pub(super) struct_ids: HashMap<String, u32>,
    pub(super) struct_field_ranges: HashMap<(u32, String), IntRange>,
    pub(super) struct_field_elem_ranges: HashMap<(u32, String), IntRange>,
    pub(super) machine_shared_field_ranges: HashMap<(u32, String), IntRange>,
    pub(super) machine_shared_field_elem_ranges: HashMap<(u32, String), IntRange>,
    pub(super) machine_state_field_ranges: HashMap<(u32, u8, String), IntRange>,
    pub(super) machine_state_field_elem_ranges: HashMap<(u32, u8, String), IntRange>,
    pub(super) global_elem_ranges: HashMap<u32, IntRange>,
    /// Declared constant default expressions for struct fields (`struct S { a: u8 = 1u8 }`).
    pub(super) struct_field_defaults: Vec<(u32, String, IrType, Option<IntRange>, Expr, Span)>,
    /// Evaluated constant default bytes for struct fields with explicit initializers.
    pub(super) struct_field_default_bytes: HashMap<(u32, String), Vec<u8>>,
    pub(super) bit_structs: HashMap<u32, Vec<BitFieldInfo>>,
    pub(super) type_aliases: HashMap<String, (IrType, Option<IntRange>)>,
    pub(super) type_alias_elem_ranges: HashMap<String, IntRange>,
    pub(super) fn_param_ranges: HashMap<u32, Vec<Option<IntRange>>>,
    pub(super) fn_param_elem_ranges: HashMap<u32, Vec<Option<IntRange>>>,
    pub(super) fn_ret_ranges: HashMap<u32, IntRange>,
    pub(super) machine_ids: HashMap<String, u32>,
    pub(super) enums: HashMap<String, (IntType, HashMap<String, i64>)>,
    pub(super) consts: HashMap<String, (IrType, i64)>,
    pub(super) const_decl_types: HashMap<String, IrType>,
    /// Struct / array `const` items by name, so other constant aggregates can refer to them.
    pub(super) aggregate_consts: HashMap<String, (IrType, Expr)>,
    /// Aggregate consts currently being evaluated, to reject reference cycles.
    pub(super) aggregate_const_stack: Vec<String>,
    pub(super) global_ids: HashMap<String, (u32, IrType, bool)>,
    pub(super) state_globals: HashMap<(u32, u8, String), (u32, IrType, bool)>,
    pub(super) pending_state_statics: HashMap<u32, Vec<(u8, StaticDecl)>>,
    pub(super) str_globals: HashMap<Vec<u8>, u32>,
    pub(super) bcd_lit_globals: HashMap<(u8, Vec<u8>), u32>,
    pub(super) fn_sigs: HashMap<String, FnSig>,
    /// For functions lowered with a hidden trailing `&mut T` sret out-parameter:
    /// maps `IrFunction.id -> (sret_slot, original_aggregate_ret_ty)`.
    pub(super) fn_sret: HashMap<u32, (SlotId, IrType)>,
    pub(super) top_fn_ids: Vec<u32>,
    pub(super) current_self_machine: Option<u32>,
    pub(super) current_self_type: Option<(String, IrType)>,
    pub(super) queue_spsc_accesses: Vec<(usize, u32, bool, Span)>,
    pub(super) type_exit_fns: HashMap<IrType, Option<u32>>,
    /// Custom `extern "asm"` multiply hooks bound via `#[fixed_mul(T)]` (#114).
    pub(super) fixed_mul_hooks: HashMap<(IntType, u8), u32>,
    /// Metadata for `#[layout(soa)]` `Pool<Struct, N>` globals (#103).
    pub(super) soa_pools: HashMap<u32, SoaPoolInfo>,
    /// Hidden recursion-depth counter globals for `#[reentrant(max_depth = N)]` functions:
    /// `fn_id -> (global_id, max_depth)` (#130).
    pub(super) reentrant_depth_globals: HashMap<u32, (u32, u16)>,
    /// `#[naked]` asm-bodied functions registered as `IrExternFn`:
    /// `sig_name -> (extern_id, is_exported, export_name)` (#177).
    pub(super) naked_fn_extern_ids: HashMap<String, (u32, bool, Option<String>)>,
    /// Cached synthesized helper IDs for `udiv_u64_u32` / `sdiv_i64_i32` intrinsics (#522).
    pub(super) udiv_u64_u32_fn: Option<u32>,
    pub(super) sdiv_i64_i32_fn: Option<u32>,
}

impl Checker {
    fn check_static_targets(&mut self, ty: &IrType, expr: &Expr) {
        match (ty, &expr.kind) {
            (IrType::FnPtr(id), ExprKind::Ident(name)) => {
                if let Some(sig) = self.fn_sigs.get(name) {
                    self.record_stack_check(sig.clone(), *id);
                }
            }
            (IrType::Struct(id), ExprKind::StructLit { fields, .. }) => {
                for (field, value) in fields {
                    if let Some((_, ty, _)) = self.program.structs[*id as usize]
                        .fields
                        .iter()
                        .find(|(n, _, _)| n == field)
                        .cloned()
                    {
                        self.check_static_targets(&ty, value);
                    }
                }
            }
            (IrType::Array { elem, .. }, ExprKind::ArrayLit(values)) => {
                for v in values {
                    self.check_static_targets(elem, v);
                }
            }
            (IrType::Array { elem, .. }, ExprKind::ArrayRepeat { val, .. }) => {
                self.check_static_targets(elem, val)
            }
            _ => {}
        }
    }

    fn record_stack_check(&mut self, sig: FnSig, id: u32) {
        let Some(bytes) = self.program.fn_ptr_sigs[id as usize].stack_bytes else {
            return;
        };
        let name = if sig.is_extern {
            self.program
                .naked_bodies
                .get(&sig.id)
                .and_then(|b| b.export_name.clone())
                .unwrap_or_else(|| self.program.externs[sig.id as usize].name.clone())
        } else {
            self.program.functions[sig.id as usize].name.clone()
        };
        self.program.fn_stack_checks.insert((name, bytes));
    }

    pub fn check_and_lower(file: &File) -> Result<IrProgram, Vec<Diagnostic>> {
        let mut checker = Self {
            program: IrProgram::default(),
            diagnostics: Vec::new(),
            struct_ids: HashMap::new(),
            struct_field_ranges: HashMap::new(),
            struct_field_elem_ranges: HashMap::new(),
            machine_shared_field_ranges: HashMap::new(),
            machine_shared_field_elem_ranges: HashMap::new(),
            machine_state_field_ranges: HashMap::new(),
            machine_state_field_elem_ranges: HashMap::new(),
            global_elem_ranges: HashMap::new(),
            struct_field_defaults: Vec::new(),
            struct_field_default_bytes: HashMap::new(),
            bit_structs: HashMap::new(),
            type_aliases: HashMap::new(),
            type_alias_elem_ranges: HashMap::new(),
            fn_param_ranges: HashMap::new(),
            fn_param_elem_ranges: HashMap::new(),
            fn_ret_ranges: HashMap::new(),
            machine_ids: HashMap::new(),
            enums: HashMap::new(),
            consts: HashMap::new(),
            const_decl_types: HashMap::new(),
            aggregate_consts: HashMap::new(),
            aggregate_const_stack: Vec::new(),
            global_ids: HashMap::new(),
            state_globals: HashMap::new(),
            pending_state_statics: HashMap::new(),
            str_globals: HashMap::new(),
            bcd_lit_globals: HashMap::new(),
            fn_sigs: HashMap::new(),
            fn_sret: HashMap::new(),
            top_fn_ids: Vec::new(),
            current_self_machine: None,
            current_self_type: None,
            queue_spsc_accesses: Vec::new(),
            type_exit_fns: HashMap::new(),
            fixed_mul_hooks: HashMap::new(),
            soa_pools: HashMap::new(),
            reentrant_depth_globals: HashMap::new(),
            naked_fn_extern_ids: HashMap::new(),
            udiv_u64_u32_fn: None,
            sdiv_i64_i32_fn: None,
        };
        checker.collect_items(file);
        // Static initializers do not go through expression lowering.
        for item in &file.items {
            if let Item::Static(st) = item
                && let Some((_, ty, _)) = checker.global_ids.get(&st.name).cloned()
                && let Some(expr) = &st.init
            {
                checker.check_static_targets(&ty, expr);
            }
        }
        checker.synthesize_exit_hooks();
        checker.lower_functions(file);
        checker.check_queue_spsc_safety();
        let has_errors = checker
            .diagnostics
            .iter()
            .any(|d| d.severity == crate::diag::Severity::Error);
        if !has_errors {
            erase::erase_enums(&mut checker.program);
            Ok(checker.program)
        } else {
            Err(checker.diagnostics)
        }
    }

    pub(super) fn error(&mut self, msg: impl Into<String>, span: Span) {
        self.diagnostics.push(Diagnostic::error(msg, span));
    }

    pub(super) fn resolve_self_name<'a>(&'a self, name: &'a str) -> &'a str {
        if name == "Self" {
            if let Some((ref self_name, _)) = self.current_self_type {
                return self_name.as_str();
            }
            if let Some(mid) = self.current_self_machine {
                return self.program.machines[mid as usize].name.as_str();
            }
        }
        name
    }

    pub(super) fn resolve_impl_target(
        &mut self,
        target: &str,
        span: Span,
    ) -> Option<(String, IrType)> {
        if let Some(&sid) = self.struct_ids.get(target) {
            Some((target.to_string(), IrType::Struct(sid)))
        } else if let Some(&(repr, _)) = self.enums.get(target) {
            Some((
                target.to_string(),
                IrType::Enum {
                    name: target.to_string(),
                    repr,
                },
            ))
        } else {
            self.error(
                format!("`impl` target `{target}` must be a struct, enum, or machine"),
                span,
            );
            None
        }
    }
}

#[derive(Debug, Clone)]
enum ScopeUnwindKind {
    Bank {
        group: String,
        prev_banks: Vec<String>,
        restore_ei: bool,
    },
    Critical,
}

#[derive(Debug, Clone)]
struct ScopeUnwindEntry {
    pub(super) kind: ScopeUnwindKind,
    pub(super) loop_depth: usize,
}

struct FnLowerer<'a> {
    pub(super) checker: &'a mut Checker,
    pub(super) fn_idx: usize,
    pub(super) cur_bb: BlockId,
    pub(super) scopes: Vec<HashMap<String, VarInfo>>,
    pub(super) loop_stack: Vec<(BlockId, BlockId)>, // (continue_bb, break_bb)
    /// `(machine_id, narrowed_state_id, is_lifecycle_hook)` when inside a `machine` method.
    pub(super) machine_ctx: Option<(u32, Option<u8>, bool)>,
    /// Current active banks per `bank_group` name.
    pub(super) active_banks: HashMap<String, Vec<String>>,
    /// Active `with bank(...)` and `critical { ... }` scopes for LIFO unwinding on early return/break/continue/goto.
    pub(super) scope_unwind_stack: Vec<ScopeUnwindEntry>,
    /// Whether interrupts are statically known to be disabled (`di`).
    pub(super) irq_disabled: bool,
    /// Interrupt source name when lowering an `#[interrupt(src)]` handler.
    pub(super) current_isr_source: Option<String>,
    /// Hidden trailing `&mut T` sret parameter `(slot, original_ret_ty)` if the current function returns an aggregate.
    pub(super) sret: Option<(SlotId, IrType)>,
    pub(super) match_views: HashMap<SlotId, (u32, u8)>,
    pub(super) match_ctx: Option<(u32, u8, SlotId, bool)>,
    /// Declared integer range per local/parameter slot (`T in a..=b`).
    pub(super) local_ranges: HashMap<SlotId, IntRange>,
    /// Declared leaf integer element range for local/param arrays & slices (#559).
    pub(super) local_elem_ranges: HashMap<SlotId, IntRange>,
    /// Statically inferred integer range per SSA `ValueId`.
    pub(super) val_ranges: HashMap<ValueId, IntRange>,
    /// Branch-narrowed integer ranges for local slots inside `if` branches.
    pub(super) narrowed_locals: HashMap<SlotId, IntRange>,
    /// Expected target range from enclosing `let`/assign/`return`/call for `as| _`, `as% _`, `as! _`.
    pub(super) expected_range: Option<IntRange>,
    /// Nesting depth of `unsafe { ... }` blocks (or `1` inside an `unsafe fn`).
    pub(super) unsafe_depth: usize,
    /// True when `#[fixed_rounding(trunc)]` is active for this function (#114).
    pub(super) fixed_rounding_trunc: bool,
    /// Active `for elem in &pool` / `&mut pool` bindings for `#[layout(soa)]` pools:
    /// `var_name -> (pool_gid, handle_slot, is_mut)` (#103).
    pub(super) soa_elem_vars: HashMap<String, (u32, SlotId, bool)>,
    /// Active recursion depth counter for `#[reentrant(max_depth = N)]` functions:
    /// `(depth_global_id, max_depth, entered_bool_slot)` (#130).
    /// `entered_bool_slot == None` means the function passed its entry guard so all
    /// subsequent returns unconditionally decrement the global depth counter.
    pub(super) rdepth_active: Option<(u32, u16, Option<SlotId>)>,
    /// Local `Cursor` / `CursorMut` split scalar slots:
    /// `ptr_slot -> (rem_slot, is_cursor_mut)` (#189).
    pub(super) cursor_locals: HashMap<SlotId, (SlotId, bool)>,
}

impl<'a> FnLowerer<'a> {
    pub(super) fn new(
        checker: &'a mut Checker,
        fn_idx: usize,
        machine_ctx: Option<(u32, Option<u8>, bool)>,
    ) -> Self {
        let fid = checker.program.functions[fn_idx].id;
        let sret = checker.fn_sret.get(&fid).cloned();
        let mut root_scope = HashMap::new();
        for slot in &checker.program.functions[fn_idx].locals {
            if sret.as_ref().is_some_and(|(sid, _)| *sid == slot.id) {
                continue;
            }
            root_scope.insert(
                slot.name.clone(),
                VarInfo {
                    slot: slot.id,
                    ty: slot.ty.clone(),
                    mutable: slot.mutable,
                },
            );
        }
        let mut local_ranges = HashMap::new();
        if let Some(pranges) = checker.fn_param_ranges.get(&fid).cloned() {
            for (i, r_opt) in pranges.into_iter().enumerate() {
                if let Some(r) = r_opt
                    && let Some(slot) = checker.program.functions[fn_idx].locals.get(i)
                {
                    local_ranges.insert(slot.id, r);
                    checker
                        .program
                        .local_ranges
                        .insert((fid, slot.id), (r.min, r.max));
                }
            }
        }
        let mut local_elem_ranges = HashMap::new();
        if let Some(pranges) = checker.fn_param_elem_ranges.get(&fid).cloned() {
            for (i, r_opt) in pranges.into_iter().enumerate() {
                if let Some(r) = r_opt
                    && let Some(slot) = checker.program.functions[fn_idx].locals.get(i)
                {
                    local_elem_ranges.insert(slot.id, r);
                }
            }
        }
        let mut active_banks = HashMap::new();
        let func = &checker.program.functions[fn_idx];
        if let Some(target) = &checker.program.target {
            for bg in &target.bank_groups {
                active_banks.insert(bg.name.clone(), bg.default_banks.clone());
            }
            // #822: Apply `#[requires(bank(...))]` to the function body's initial `active_banks`,
            // grouping required banks by their `bank_group` and replacing `bg.default_banks` for
            // each referenced group (matching `with bank(...)` entry semantics).
            let mut req_by_group: HashMap<String, Vec<String>> = HashMap::new();
            for req_bank in &func.requires_banks {
                for bg in &target.bank_groups {
                    if bg.banks.iter().any(|b| b.name == *req_bank) {
                        let entry = req_by_group.entry(bg.name.clone()).or_default();
                        if !entry.iter().any(|b| b == req_bank) {
                            entry.push(req_bank.clone());
                        }
                        break;
                    }
                }
            }
            for (group_name, banks) in req_by_group {
                active_banks.insert(group_name, banks);
            }
        }
        let irq_disabled = checker.program.is_isr_root(func) || func.requires_di;
        let current_isr_source = func.interrupt_source.clone();
        Self {
            checker,
            match_views: HashMap::new(),
            match_ctx: None,
            fn_idx,
            cur_bb: 0,
            scopes: vec![root_scope],
            loop_stack: Vec::new(),
            machine_ctx,
            active_banks,
            scope_unwind_stack: Vec::new(),
            irq_disabled,
            current_isr_source,
            sret,
            local_ranges,
            local_elem_ranges,
            val_ranges: HashMap::new(),
            narrowed_locals: HashMap::new(),
            expected_range: None,
            unsafe_depth: 0,
            fixed_rounding_trunc: false,
            soa_elem_vars: HashMap::new(),
            rdepth_active: None,
            cursor_locals: HashMap::new(),
        }
    }

    pub(super) fn slot_range(&self, slot: SlotId, ty: &IrType) -> Option<IntRange> {
        let it = match *ty {
            IrType::Int(it) | IrType::Fixed { base: it, .. } => it,
            _ => return None,
        };
        let base = self
            .local_ranges
            .get(&slot)
            .copied()
            .unwrap_or_else(|| IntRange::full(it));
        if let Some(&narrow) = self.narrowed_locals.get(&slot) {
            base.intersect(narrow).or(Some(base))
        } else {
            Some(base)
        }
    }

    pub(super) fn val_range(&self, v: ValueId, ty: &IrType) -> Option<IntRange> {
        let it = match *ty {
            IrType::Int(it) | IrType::Fixed { base: it, .. } => it,
            _ => return None,
        };
        Some(
            self.val_ranges
                .get(&v)
                .copied()
                .unwrap_or_else(|| IntRange::full(it)),
        )
    }

    pub(super) fn check_range_assign(
        &mut self,
        val: ValueId,
        target_ty: &IrType,
        target_range: Option<IntRange>,
        span: Span,
    ) {
        let Some(req) = target_range else {
            return;
        };
        let Some(actual) = self.val_range(val, target_ty) else {
            return;
        };
        if !req.contains(actual) {
            self.checker.error(
                format!(
                    "value range {}..={} is not proven within required range {}..={} (use `as|`, `as%`, or `as!` for explicit conversion)",
                    actual.min, actual.max, req.min, req.max
                ),
                span,
            );
        }
    }

    /// Emits `IrInst::Assert` checks for `val in range.min..=range.max` (skipped when already
    /// implied by `it`'s full range or `known_range`). Traps in debug/test; VRP assumption in release.
    pub(super) fn emit_range_assert(
        &mut self,
        val: ValueId,
        it: IntType,
        range: IntRange,
        known: Option<IntRange>,
        span: Span,
    ) {
        let full = IntRange::full(it);
        let cur = known.unwrap_or(full);
        let ty = IrType::Int(it);
        let site_id = self.checker.program.intern_site(span);
        if cur.min < range.min {
            let c = self.fresh_val();
            self.emit(IrInst::ConstInt {
                dst: c,
                ty: ty.clone(),
                val: range.min,
            });
            let cond = self.fresh_val();
            self.emit(IrInst::BinOp {
                dst: cond,
                op: IrBinOp::Ge,
                mode: ArithMode::Wrapping,
                ty: ty.clone(),
                lhs: val,
                rhs: c,
                site_id,
            });
            self.emit(IrInst::Assert {
                cond,
                site_id,
                kind: AssertKind::Range,
            });
        }
        if cur.max > range.max {
            let c = self.fresh_val();
            self.emit(IrInst::ConstInt {
                dst: c,
                ty: ty.clone(),
                val: range.max,
            });
            let cond = self.fresh_val();
            self.emit(IrInst::BinOp {
                dst: cond,
                op: IrBinOp::Le,
                mode: ArithMode::Wrapping,
                ty,
                lhs: val,
                rhs: c,
                site_id,
            });
            self.emit(IrInst::Assert {
                cond,
                site_id,
                kind: AssertKind::Range,
            });
        }
    }

    /// Emits callee-entry range assertions for all ranged integer parameters.
    pub(super) fn emit_param_range_asserts(&mut self, span: Span) {
        let params: Vec<(SlotId, IrType, IntType, IntRange)> = self
            .func()
            .locals
            .iter()
            .take(self.func().param_count)
            .filter_map(|loc| {
                let it = match loc.ty {
                    IrType::Int(it) | IrType::Fixed { base: it, .. } => it,
                    _ => return None,
                };
                let &r = self.local_ranges.get(&loc.id)?;
                Some((loc.id, loc.ty.clone(), it, r))
            })
            .collect();
        for (slot, ty, it, range) in params {
            let v = self.fresh_val();
            self.emit(IrInst::LoadLocal { dst: v, slot, ty });
            self.emit_range_assert(v, it, range, None, span);
        }
    }

    pub(super) fn logical_ret_ty(&self) -> IrType {
        if let Some((_, ref agg_ty)) = self.sret {
            agg_ty.clone()
        } else {
            self.func().ret_ty.clone()
        }
    }

    /// Emits `BankExit` / `CriticalExit` in LIFO order for all active scopes with `loop_depth >= min_loop_depth`.
    pub(super) fn unwind_bank_scopes(&mut self, min_loop_depth: usize) {
        let exits: Vec<ScopeUnwindEntry> = self
            .scope_unwind_stack
            .iter()
            .rev()
            .take_while(|e| e.loop_depth >= min_loop_depth)
            .cloned()
            .collect();
        for entry in exits {
            match entry.kind {
                ScopeUnwindKind::Bank {
                    group,
                    prev_banks,
                    restore_ei,
                } => self.emit(IrInst::BankExit {
                    group,
                    restore_banks: prev_banks,
                    restore_ei,
                }),
                ScopeUnwindKind::Critical => self.emit(IrInst::CriticalExit),
            }
        }
    }

    pub(super) fn check_global_irq_ownership(&mut self, gid: u32, name: &str, span: Span) {
        let Some(owner) = self.checker.program.globals[gid as usize]
            .owned_by_irq
            .clone()
        else {
            return;
        };
        if self.current_isr_source.as_deref() == Some(owner.as_str()) {
            return;
        }
        if !self.irq_disabled {
            self.checker.error(
                format!(
                    "interrupt safety violation: accessing `{name}` (`#[owned_by({owner})]`) outside `#[interrupt({owner})]` requires `critical {{ ... }}` or `di`"
                ),
                span,
            );
        }
    }

    pub(super) fn check_bank_mapped(&mut self, bank_name: &str, context: &str, span: Span) {
        let Some(target) = self.checker.program.target.clone() else {
            return;
        };
        for bg in &target.bank_groups {
            if bg.banks.iter().any(|b| b.name == bank_name) {
                let mapped = self
                    .active_banks
                    .get(&bg.name)
                    .is_some_and(|list| list.iter().any(|b| b == bank_name));
                if !mapped {
                    let cur = self.active_banks.get(&bg.name).cloned().unwrap_or_default();
                    self.checker.error(
                        format!(
                            "bank conflict: {context} requires bank `{bank_name}`, but `{}` currently has `{}` mapped",
                            bg.name,
                            cur.join(" + ")
                        ),
                        span,
                    );
                }
                return;
            }
        }
    }

    pub(super) fn func(&self) -> &IrFunction {
        &self.checker.program.functions[self.fn_idx]
    }

    pub(super) fn func_mut(&mut self) -> &mut IrFunction {
        &mut self.checker.program.functions[self.fn_idx]
    }

    pub(super) fn fresh_val(&mut self) -> ValueId {
        let f = self.func_mut();
        let v = f.next_val;
        f.next_val += 1;
        v
    }

    pub(super) fn new_block(&mut self) -> BlockId {
        let f = self.func_mut();
        let id = f.blocks.len() as BlockId;
        f.blocks.push(BasicBlock {
            id,
            insts: Vec::new(),
            term: Terminator::Unreachable,
        });
        id
    }

    pub(super) fn emit(&mut self, inst: IrInst) {
        let bb = self.cur_bb as usize;
        self.func_mut().blocks[bb].insts.push(inst);
    }

    pub(super) fn set_term(&mut self, term: Terminator) {
        let bb = self.cur_bb as usize;
        if matches!(self.func().blocks[bb].term, Terminator::Unreachable) {
            self.func_mut().blocks[bb].term = term;
        }
    }

    pub(super) fn is_terminated(&self) -> bool {
        !matches!(
            self.func().blocks[self.cur_bb as usize].term,
            Terminator::Unreachable
        )
    }

    pub(super) fn lookup_var(&self, name: &str) -> Option<VarInfo> {
        for scope in self.scopes.iter().rev() {
            if let Some(v) = scope.get(name) {
                return Some(v.clone());
            }
        }
        None
    }

    pub(super) fn alloc_local_slot(&mut self, name: String, ty: IrType, mutable: bool) -> SlotId {
        let f = self.func_mut();
        let id = f.locals.len() as SlotId;
        f.locals.push(LocalSlot {
            id,
            name,
            ty,
            mutable,
        });
        id
    }

    pub(super) fn bind_local(&mut self, name: String, slot: SlotId, ty: IrType, mutable: bool) {
        self.scopes
            .last_mut()
            .unwrap()
            .insert(name, VarInfo { slot, ty, mutable });
    }

    pub(super) fn alloc_local(&mut self, name: String, ty: IrType, mutable: bool) -> SlotId {
        let id = self.alloc_local_slot(name.clone(), ty.clone(), mutable);
        self.bind_local(name, id, ty, mutable);
        id
    }
}
