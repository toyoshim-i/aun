//! Type checker, Second-Class Reference borrow checker, and AST-to-IR lowering.

use crate::ast::*;
use crate::diag::Diagnostic;
use aun_ir::*;
use std::collections::HashMap;

mod bcd;
mod borrow;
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
mod weak;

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
    pub(super) def_id: Option<crate::semantic::DefId>,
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
    encoding: TextEncoding,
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
    pub(super) struct_aligns: HashMap<u32, u16>,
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
    pub(super) state_fns: HashMap<(u32, u8, String), String>,
    pub(super) pending_state_fns: HashMap<u32, Vec<(u8, FnDecl)>>,
    pub(super) pending_state_consts: HashMap<u32, Vec<(u8, ConstDecl)>>,
    pub(super) pending_state_extern_asms: HashMap<u32, Vec<(u8, ExternAsmBlock)>>,
    pub(super) str_globals: HashMap<Vec<u8>, u32>,
    pub(super) bcd_lit_globals: HashMap<(u8, Vec<u8>), u32>,
    pub(super) fn_sigs: HashMap<String, FnSig>,
    /// For functions lowered with a hidden trailing `&mut T` sret out-parameter:
    /// maps `IrFunction.id -> (sret_slot, original_aggregate_ret_ty)`.
    pub(super) fn_sret: HashMap<u32, (SlotId, IrType)>,
    /// For Level-1 reference-returning functions (`&self -> &R`, `&mut T -> &mut [R]`, etc.):
    /// maps `IrFunction.id -> (input_ref_param_index, input_ref_param_name, ret_is_mutable)`.
    pub(super) fn_ref_return_param: HashMap<u32, (usize, String, bool)>,
    /// Struct names with an `#[iterable]` impl block supporting scalar-state `for` loops.
    pub(super) iterable_structs: std::collections::HashSet<String>,
    pub(super) top_fn_ids: Vec<u32>,
    empty_hooks: std::collections::HashSet<u32>,
    pub(super) current_self_machine: Option<u32>,
    pub(super) current_self_type: Option<(String, IrType)>,
    pub(super) queue_spsc_accesses: Vec<(usize, u32, bool, Span)>,
    pub(super) type_exit_fns: HashMap<IrType, Option<u32>>,
    /// Custom `extern "asm"` multiply hooks bound via `#[fixed_mul(T)]` (#114).
    pub(super) fixed_mul_hooks: HashMap<(IntType, u8), u32>,
    /// Metadata for `#[layout(soa)]` `Pool<Struct, N>` globals (#103).
    pub(super) soa_pools: HashMap<u32, SoaPoolInfo>,
    /// Metadata for `#[layout(soa)]` `[Struct; N]` array globals.
    pub(super) soa_arrays: HashMap<u32, SoaPoolInfo>,
    /// Hidden recursion-depth counter globals for `#[reentrant(max_depth = N)]` functions:
    /// `fn_id -> (global_id, max_depth)` (#130).
    pub(super) reentrant_depth_globals: HashMap<u32, (u32, u16)>,
    /// `#[naked]` asm-bodied functions registered as `IrExternFn`:
    /// `sig_name -> (extern_id, is_exported, export_name)` (#177).
    pub(super) naked_fn_extern_ids: HashMap<String, (u32, bool, Option<String>)>,
    /// Cached synthesized helper IDs for `udiv_u64_u32` / `sdiv_i64_i32` intrinsics (#522).
    pub(super) udiv_u64_u32_fn: Option<u32>,
    pub(super) sdiv_i64_i32_fn: Option<u32>,
    /// Hidden 1-byte active-bank ID globals for bank groups used with polymorphic
    /// `#[requires(bank(A | B | ...))]` functions: `group_name -> (global_id, bank_names)` (#826).
    pub(super) dyn_bank_globals: HashMap<String, (u32, Vec<String>)>,
    /// Synthesized outlined dynamic bank-switch helper `__aun_bank_switch_<group>(id: u8)` per
    /// `bank_group`: `group_name -> (fn_id, group_bank_names)` (#833).
    pub(super) dyn_bank_switch_fns: HashMap<String, (u32, Vec<String>)>,
    /// Explicitly exported ABI symbols (`#[export]` / `#[export("alias")]`) for collision checks.
    pub(super) exported_symbols: HashMap<String, Span>,
    /// Compiler-checked semantic model populated alongside checking and lowering.
    pub(crate) semantic: crate::semantic::SemanticModel,
}

impl Checker {
    fn encode_text(&mut self, literal: &TextLiteral, span: Span) -> Option<Vec<u8>> {
        let encoding = literal.encoding.unwrap_or(self.encoding);
        let mut bytes = Vec::new();
        for part in &literal.parts {
            match part {
                TextPart::Byte(b) => bytes.push(*b),
                TextPart::Text(s) if encoding == TextEncoding::Utf8 => {
                    bytes.extend_from_slice(s.as_bytes())
                }
                TextPart::Text(s) => {
                    let (encoded, _, errors) = encoding_rs::SHIFT_JIS.encode(s);
                    if errors {
                        self.error("string cannot be represented in sjis", span);
                        return None;
                    }
                    bytes.extend_from_slice(&encoded);
                }
            }
        }
        Some(bytes)
    }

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

    /// Synthesizes a 1-byte `__aun_dyn_bank_<group>` global for each `bank_group` referenced
    /// by a polymorphic `#[requires(bank(A | B | ...))]` function so nested temporary bank
    /// switches inside polymorphic helpers can restore the caller's active bank (#826).
    fn prepare_dynamic_bank_globals(&mut self) {
        let Some(target) = self.program.target.clone() else {
            return;
        };
        let mut needed_groups: Vec<String> = Vec::new();
        for f in &self.program.functions {
            for req in &f.requires_banks {
                if !req.contains('|') {
                    continue;
                }
                let first = req.split('|').next().map(str::trim).unwrap_or("");
                if let Some(bg) = target
                    .bank_groups
                    .iter()
                    .find(|bg| bg.banks.iter().any(|b| b.name == first))
                    && !needed_groups.contains(&bg.name)
                {
                    needed_groups.push(bg.name.clone());
                }
            }
        }
        for gname in needed_groups {
            let Some(bg) = target.bank_groups.iter().find(|b| b.name == gname) else {
                continue;
            };
            let bank_names: Vec<String> = bg.banks.iter().map(|b| b.name.clone()).collect();
            let gid = self.program.globals.len() as u32;
            let init_idx = bg
                .default_banks
                .first()
                .and_then(|d| bank_names.iter().position(|n| n == d))
                .unwrap_or(0) as u8;
            self.program.globals.push(IrGlobal {
                name: format!("__aun_dyn_bank_{gname}"),
                ty: IrType::Int(IntType::U8),
                is_pub: false,
                mutable: true,
                in_rom: false,
                volatile: false,
                fixed_addr: None,
                is_extern: false,
                align: 1,
                soa: false,
                space: None,
                owner_state: None,
                owned_by_irq: None,
                export_name: None,
                zero_on_enter: false,
                export_asm_layout: None,
                init: vec![init_idx],
            });
            self.dyn_bank_globals.insert(gname, (gid, bank_names));
        }
    }

    /// Lazily synthesizes a single `#[inline(never)]` helper `__aun_bank_switch_<group>(id: u8)`
    /// that switches `group` to the bank at group-local index `id` (and updates
    /// `__aun_dyn_bank_<group>` when present) so dynamic bank call sites emit a compact call
    /// instead of repeating the switch dispatch inline (#833).
    pub(super) fn ensure_dyn_bank_switch_fn(&mut self, group: &str) -> Option<(u32, Vec<String>)> {
        if let Some(existing) = self.dyn_bank_switch_fns.get(group) {
            return Some(existing.clone());
        }
        let target = self.program.target.clone()?;
        let bg = target.bank_groups.iter().find(|b| b.name == group)?;
        let bank_names: Vec<String> = bg.banks.iter().map(|b| b.name.clone()).collect();
        let switchable: Vec<(usize, String)> = bank_names
            .iter()
            .enumerate()
            .filter(|(_, name)| {
                bg.switches
                    .iter()
                    .any(|(combo, _)| combo.len() == 1 && combo[0] == **name)
            })
            .map(|(i, n)| (i, n.clone()))
            .collect();
        if switchable.is_empty() {
            return None;
        }
        let fid = self.program.functions.len() as u32;
        let mut func = IrFunction {
            id: fid,
            name: format!("__aun_bank_switch_{group}"),
            is_pub: false,
            inline_hint: InlineHint::Never,
            is_hot: false,
            branch_hints: Default::default(),
            unroll_hints: Default::default(),
            param_count: 1,
            locals: vec![LocalSlot::new(
                0,
                "id".to_string(),
                IrType::Int(IntType::U8),
                false,
            )],
            ret_ty: IrType::Unit,
            is_test: false,
            expected_panic: None,
            is_reentrant: false,
            interrupt_source: None,
            isr_using: None,
            allow_regs: Vec::new(),
            requires_banks: Vec::new(),
            requires_di: false,
            overlay_state: None,
            owner_state: None,
            mock_target: None,
            export_name: None,
            cycle_budget: None,
            loop_bounds: HashMap::new(),
            blocks: vec![BasicBlock::default()],
            next_val: 0,
            ..Default::default()
        };
        let alloc_val = |f: &mut IrFunction| -> ValueId {
            let v = f.next_val;
            f.next_val += 1;
            v
        };
        let new_bb = |f: &mut IrFunction| -> BlockId {
            let id = f.blocks.len() as BlockId;
            f.blocks.push(BasicBlock {
                id,
                insts: Vec::new(),
                term: Terminator::Unreachable,
            });
            id
        };
        let id_val = alloc_val(&mut func);
        func.blocks[0].insts.push(IrInst::LoadLocal {
            dst: id_val,
            slot: 0,
            ty: IrType::Int(IntType::U8),
        });
        if let Some(&(gid, _)) = self.dyn_bank_globals.get(group) {
            let g_addr = alloc_val(&mut func);
            func.blocks[0].insts.push(IrInst::AddrGlobal {
                dst: g_addr,
                global: gid,
            });
            func.blocks[0].insts.push(IrInst::StorePtr {
                addr: g_addr,
                val: id_val,
                ty: IrType::Int(IntType::U8),
                volatile: false,
            });
        }
        let mut cur_bb: BlockId = 0;
        for (idx, (pos, bname)) in switchable.iter().enumerate() {
            let is_last = idx + 1 == switchable.len();
            if is_last {
                func.blocks[cur_bb as usize].insts.push(IrInst::BankEnter {
                    group: group.to_string(),
                    banks: vec![bname.clone()],
                    needs_di: false,
                });
                func.blocks[cur_bb as usize].term = Terminator::Return(None);
            } else {
                let c_v = alloc_val(&mut func);
                let cond = alloc_val(&mut func);
                let arm_bb = new_bb(&mut func);
                let next_bb = new_bb(&mut func);
                func.blocks[cur_bb as usize].insts.push(IrInst::ConstInt {
                    dst: c_v,
                    ty: IrType::Int(IntType::U8),
                    val: *pos as i64,
                });
                func.blocks[cur_bb as usize].insts.push(IrInst::BinOp {
                    dst: cond,
                    op: IrBinOp::Eq,
                    mode: ArithMode::Checked,
                    ty: IrType::Int(IntType::U8),
                    lhs: id_val,
                    rhs: c_v,
                    site_id: 0,
                });
                func.blocks[cur_bb as usize].term = Terminator::Branch {
                    cond,
                    then_bb: arm_bb,
                    else_bb: next_bb,
                };
                func.blocks[arm_bb as usize].insts.push(IrInst::BankEnter {
                    group: group.to_string(),
                    banks: vec![bname.clone()],
                    needs_di: false,
                });
                func.blocks[arm_bb as usize].term = Terminator::Return(None);
                cur_bb = next_bb;
            }
        }
        self.program.functions.push(func);
        self.dyn_bank_switch_fns
            .insert(group.to_string(), (fid, bank_names.clone()));
        Some((fid, bank_names))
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
        let (program, _semantic, diagnostics) = Self::check_and_lower_with_semantic(file);
        match program {
            Some(p) => Ok(p),
            None => Err(diagnostics),
        }
    }

    /// Type-check, borrow-check, and lower `file`, always returning the accumulated
    /// [`crate::semantic::SemanticModel`] and diagnostics even when errors prevent
    /// emitting a complete `IrProgram`.
    pub fn check_and_lower_with_semantic(
        file: &File,
    ) -> (
        Option<IrProgram>,
        crate::semantic::SemanticModel,
        Vec<Diagnostic>,
    ) {
        let (resolved, hooks) = match weak::prepare(file) {
            Ok(v) => v,
            Err(diags) => return (None, crate::semantic::SemanticModel::default(), diags),
        };
        let file = resolved.as_ref();
        let mut checker = Self {
            encoding: TextEncoding::default(),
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
            struct_aligns: HashMap::new(),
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
            state_fns: HashMap::new(),
            pending_state_fns: HashMap::new(),
            pending_state_consts: HashMap::new(),
            pending_state_extern_asms: HashMap::new(),
            str_globals: HashMap::new(),
            bcd_lit_globals: HashMap::new(),
            fn_sigs: HashMap::new(),
            fn_sret: HashMap::new(),
            fn_ref_return_param: HashMap::new(),
            iterable_structs: std::collections::HashSet::new(),
            top_fn_ids: Vec::new(),
            empty_hooks: Default::default(),
            current_self_machine: None,
            current_self_type: None,
            queue_spsc_accesses: Vec::new(),
            type_exit_fns: HashMap::new(),
            fixed_mul_hooks: HashMap::new(),
            soa_pools: HashMap::new(),
            soa_arrays: HashMap::new(),
            reentrant_depth_globals: HashMap::new(),
            naked_fn_extern_ids: HashMap::new(),
            udiv_u64_u32_fn: None,
            sdiv_i64_i32_fn: None,
            dyn_bank_globals: HashMap::new(),
            dyn_bank_switch_fns: HashMap::new(),
            exported_symbols: HashMap::new(),
            semantic: crate::semantic::SemanticModel::default(),
        };
        checker.collect_items(file);
        checker.bind_hooks(hooks);
        checker.prepare_dynamic_bank_globals();
        let mut semantic = std::mem::take(&mut checker.semantic);
        semantic.collect_item_defs(file, &checker);
        checker.semantic = semantic;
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
            if let Err(errors) = aun_ir::state_exit::end_left_states(&mut checker.program) {
                for e in errors {
                    let span = checker.program.sites[usize::from(e.site_id)];
                    checker.error(e.message, span);
                }
                return (None, checker.semantic, checker.diagnostics);
            }
            (Some(checker.program), checker.semantic, checker.diagnostics)
        } else {
            (None, checker.semantic, checker.diagnostics)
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

/// Active dynamic bank state: `(candidate_banks, Some((slot, idx_is_group_id)) | None)` (#826).
type DynBankState = (Vec<String>, Option<(SlotId, bool)>);

#[derive(Debug, Clone)]
enum ScopeUnwindKind {
    Bank {
        group: String,
        prev_banks: Vec<String>,
        /// When restoring back into a dynamically selected bank (`for plane in [...]` or
        /// `#[requires(bank(A | B | ...))]`), carries the previous dynamic bank state (#826).
        prev_dyn: Option<DynBankState>,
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
    /// Active dynamic bank loops: `var_name -> (group_name, bank_list, idx_slot, req_di)` (#826).
    pub(super) dynamic_bank_vars: HashMap<String, (String, Vec<String>, SlotId, bool)>,
    /// Active dynamic bank selections per `bank_group` (#826).
    pub(super) active_dynamic_banks: HashMap<String, DynBankState>,
    /// Active `with bank(...)` and `critical { ... }` scopes for LIFO unwinding on early return/break/continue/transit.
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
    /// The `transit` expressions that end the function being lowered.
    pub(super) ending_transits: Vec<Span>,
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
    /// Borrow-place provenance for local reference bindings (`let r = &mut a;`) used to
    /// enforce AD-3 exclusivity across aliases in call arguments.
    pub(super) ref_aliases: HashMap<SlotId, Vec<BorrowPlace>>,
    /// Currently live local reference borrows `(var_name, slot, borrowed_places)` used to
    /// reject conflicting mutations or reborrows while a local reference is still in use (AD-3).
    pub(super) active_ref_borrows: Vec<(String, SlotId, Vec<BorrowPlace>)>,
    /// Stack of enclosing loop bodies so active borrows referenced across loop back-edges stay
    /// live for the entire loop body.
    pub(super) loop_body_stack: Vec<Vec<Stmt>>,
    /// Stack of enclosing AST block spans for recording lexical local variable scopes.
    pub(super) block_span_stack: Vec<Span>,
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
                    def_id: None,
                },
            );
        }
        let mut local_ranges = HashMap::new();
        if let Some(pranges) = checker.fn_param_ranges.get(&fid).cloned() {
            for (i, r_opt) in pranges.into_iter().enumerate() {
                if let Some(r) = r_opt
                    && let Some(slot) = checker.program.functions[fn_idx].locals.get_mut(i)
                {
                    local_ranges.insert(slot.id, r);
                    slot.range = Some((r.min, r.max));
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
        let mut active_dynamic_banks = HashMap::new();
        let func = &checker.program.functions[fn_idx];
        if let Some(target) = &checker.program.target {
            for bg in &target.bank_groups {
                active_banks.insert(bg.name.clone(), bg.default_banks.clone());
            }
            // #822 / #826: Apply `#[requires(bank(...))]` to the function body's initial
            // `active_banks` (supporting polymorphic `A | B | C` disjunctions).
            let mut req_by_group: HashMap<String, Vec<String>> = HashMap::new();
            for req_bank in &func.requires_banks {
                if req_bank.contains('|') {
                    let alts: Vec<String> = req_bank
                        .split('|')
                        .map(|s| s.trim().to_string())
                        .filter(|s| !s.is_empty())
                        .collect();
                    if let Some(first) = alts.first()
                        && let Some(bg) = target
                            .bank_groups
                            .iter()
                            .find(|bg| bg.banks.iter().any(|b| b.name == *first))
                    {
                        req_by_group.insert(bg.name.clone(), vec![req_bank.clone()]);
                        active_dynamic_banks.insert(bg.name.clone(), (alts, None));
                    }
                    continue;
                }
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
        let current_isr_source = func
            .interrupt_source
            .as_deref()
            .filter(|s| !s.is_empty())
            .map(str::to_string);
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
            dynamic_bank_vars: HashMap::new(),
            active_dynamic_banks,
            scope_unwind_stack: Vec::new(),
            irq_disabled,
            current_isr_source,
            sret,
            local_ranges,
            local_elem_ranges,
            val_ranges: HashMap::new(),
            narrowed_locals: HashMap::new(),
            ending_transits: Vec::new(),
            expected_range: None,
            unsafe_depth: 0,
            fixed_rounding_trunc: false,
            soa_elem_vars: HashMap::new(),
            rdepth_active: None,
            cursor_locals: HashMap::new(),
            ref_aliases: HashMap::new(),
            active_ref_borrows: Vec::new(),
            loop_body_stack: Vec::new(),
            block_span_stack: Vec::new(),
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
                    prev_dyn,
                    restore_ei,
                } => {
                    if let Some((alts, slot_opt)) = prev_dyn {
                        self.emit_restore_dynamic_bank(&group, &alts, slot_opt, restore_ei);
                    } else {
                        self.emit(IrInst::BankExit {
                            group: group.clone(),
                            restore_banks: prev_banks.clone(),
                            restore_ei,
                        });
                        if let Some(first) = prev_banks.first() {
                            self.emit_store_dyn_bank_global(&group, first);
                        }
                    }
                }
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

    /// Writes the bank's group-local index into `__aun_dyn_bank_<group>` when that group has
    /// polymorphic `#[requires(bank(A | B | ...))]` functions (#826).
    pub(super) fn emit_store_dyn_bank_global(&mut self, group: &str, bank_name: &str) {
        let Some((gid, bank_names)) = self.checker.dyn_bank_globals.get(group).cloned() else {
            return;
        };
        let Some(pos) = bank_names.iter().position(|b| b == bank_name) else {
            return;
        };
        let g_addr = self.fresh_val();
        self.emit(IrInst::AddrGlobal {
            dst: g_addr,
            global: gid,
        });
        let val = self.fresh_val();
        self.emit(IrInst::ConstInt {
            dst: val,
            ty: IrType::Int(IntType::U8),
            val: pos as i64,
        });
        self.emit(IrInst::StorePtr {
            addr: g_addr,
            val,
            ty: IrType::Int(IntType::U8),
            volatile: false,
        });
    }

    /// Emits a small `u8` switch dispatching `BankEnter` across `alts` according to `idx_val`
    /// (`0..alts.len()` when `idx_is_group_id == false`, or group-local bank indices when `true`).
    pub(super) fn emit_dynamic_bank_dispatch(
        &mut self,
        group: &str,
        alts: &[String],
        idx_val: ValueId,
        idx_is_group_id: bool,
        restore_ei: bool,
    ) {
        if alts.is_empty() {
            return;
        }
        // #833: Prefer calling the shared outlined `__aun_bank_switch_<group>(id: u8)` helper
        // whenever `idx_val` is already a group-local bank ID or `alts` maps contiguously to
        // group-local bank IDs (e.g. `[VramB, VramR, VramG]` -> `1, 2, 3`).
        if let Some((switch_fid, group_bank_names)) = self.checker.ensure_dyn_bank_switch_fn(group)
        {
            let call_arg = if idx_is_group_id {
                Some(idx_val)
            } else {
                let positions: Option<Vec<usize>> = alts
                    .iter()
                    .map(|a| group_bank_names.iter().position(|b| b == a))
                    .collect();
                if let Some(pos) = positions
                    && !pos.is_empty()
                    && pos.iter().enumerate().all(|(k, &p)| p == pos[0] + k)
                {
                    if pos[0] == 0 {
                        Some(idx_val)
                    } else {
                        let off = self.fresh_val();
                        self.emit(IrInst::ConstInt {
                            dst: off,
                            ty: IrType::Int(IntType::U8),
                            val: pos[0] as i64,
                        });
                        let gid_v = self.fresh_val();
                        self.emit(IrInst::BinOp {
                            dst: gid_v,
                            op: IrBinOp::Add,
                            mode: ArithMode::Wrapping,
                            ty: IrType::Int(IntType::U8),
                            lhs: idx_val,
                            rhs: off,
                            site_id: 0,
                        });
                        Some(gid_v)
                    }
                } else {
                    None
                }
            };
            if let Some(arg) = call_arg {
                self.emit(IrInst::Call {
                    dst: None,
                    func: switch_fid,
                    args: vec![arg],
                    site_id: None,
                });
                if restore_ei {
                    self.emit(IrInst::CriticalExit);
                }
                return;
            }
        }
        let group_bank_names: Vec<String> = self
            .checker
            .dyn_bank_globals
            .get(group)
            .map(|(_, names)| names.clone())
            .unwrap_or_default();
        let done_bb = self.new_block();
        for (i, bank_name) in alts.iter().enumerate() {
            let is_last = i + 1 == alts.len();
            if is_last {
                self.emit(IrInst::BankEnter {
                    group: group.to_string(),
                    banks: vec![bank_name.clone()],
                    needs_di: false,
                });
                self.emit_store_dyn_bank_global(group, bank_name);
                if restore_ei {
                    self.emit(IrInst::CriticalExit);
                }
                self.set_term(Terminator::Goto(done_bb));
            } else {
                let match_val = if idx_is_group_id {
                    group_bank_names
                        .iter()
                        .position(|b| b == bank_name)
                        .unwrap_or(i) as i64
                } else {
                    i as i64
                };
                let c_v = self.fresh_val();
                self.emit(IrInst::ConstInt {
                    dst: c_v,
                    ty: IrType::Int(IntType::U8),
                    val: match_val,
                });
                let cond = self.fresh_val();
                self.emit(IrInst::BinOp {
                    dst: cond,
                    op: IrBinOp::Eq,
                    mode: ArithMode::Checked,
                    ty: IrType::Int(IntType::U8),
                    lhs: idx_val,
                    rhs: c_v,
                    site_id: 0,
                });
                let arm_bb = self.new_block();
                let next_bb = self.new_block();
                self.set_term(Terminator::Branch {
                    cond,
                    then_bb: arm_bb,
                    else_bb: next_bb,
                });
                self.cur_bb = arm_bb;
                self.emit(IrInst::BankEnter {
                    group: group.to_string(),
                    banks: vec![bank_name.clone()],
                    needs_di: false,
                });
                self.emit_store_dyn_bank_global(group, bank_name);
                if restore_ei {
                    self.emit(IrInst::CriticalExit);
                }
                self.set_term(Terminator::Goto(done_bb));
                self.cur_bb = next_bb;
            }
        }
        self.cur_bb = done_bb;
    }

    /// Restores a previously active dynamic bank (either from a local `for plane in [...]` /
    /// saved slot or from the hidden `__aun_dyn_bank_<group>` global) (#826).
    pub(super) fn emit_restore_dynamic_bank(
        &mut self,
        group: &str,
        alts: &[String],
        slot_opt: Option<(SlotId, bool)>,
        restore_ei: bool,
    ) {
        if let Some((slot, idx_is_group_id)) = slot_opt {
            let idx_val = self.fresh_val();
            self.emit(IrInst::LoadLocal {
                dst: idx_val,
                slot,
                ty: IrType::Int(IntType::U8),
            });
            self.emit_dynamic_bank_dispatch(group, alts, idx_val, idx_is_group_id, restore_ei);
        } else if let Some((gid, _)) = self.checker.dyn_bank_globals.get(group) {
            let gid = *gid;
            let g_addr = self.fresh_val();
            self.emit(IrInst::AddrGlobal {
                dst: g_addr,
                global: gid,
            });
            let idx_val = self.fresh_val();
            self.emit(IrInst::LoadPtr {
                dst: idx_val,
                addr: g_addr,
                ty: IrType::Int(IntType::U8),
                volatile: false,
            });
            self.emit_dynamic_bank_dispatch(group, alts, idx_val, true, restore_ei);
        }
    }

    pub(super) fn check_bank_mapped(&mut self, bank_name: &str, context: &str, span: Span) {
        let Some(target) = self.checker.program.target.clone() else {
            return;
        };
        let req_alts: Vec<&str> = bank_name
            .split('|')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .collect();
        let Some(&first_req) = req_alts.first() else {
            return;
        };
        for bg in &target.bank_groups {
            if bg.banks.iter().any(|b| b.name == first_req) {
                let cur = self.active_banks.get(&bg.name).cloned().unwrap_or_default();
                let mapped = if let Some((dyn_alts, _)) = self.active_dynamic_banks.get(&bg.name) {
                    // Every bank in the active dynamic set must satisfy one of `req_alts`.
                    !dyn_alts.is_empty()
                        && dyn_alts
                            .iter()
                            .all(|da| req_alts.iter().any(|ra| *ra == da))
                } else {
                    req_alts
                        .iter()
                        .any(|ra| cur.iter().any(|active| active == ra))
                };
                if !mapped {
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

    pub(super) fn emit_call(&mut self, mut inst: IrInst, callee_id: u32, span: Span) {
        // Argument expressions have already been evaluated and checked. Avoid
        // introducing parameter slots for an empty default during inlining.
        if matches!(inst, IrInst::Call { dst: None, .. })
            && self.checker.empty_hooks.contains(&callee_id)
        {
            return;
        }
        if self
            .checker
            .program
            .func(callee_id)
            .is_some_and(|f| f.track_caller)
            && let IrInst::Call { site_id, .. } = &mut inst
        {
            *site_id = Some(self.checker.program.intern_site(span));
        }
        self.emit(inst);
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
        f.locals.push(LocalSlot::new(id, name, ty, mutable));
        id
    }

    pub(super) fn bind_local(&mut self, name: String, slot: SlotId, ty: IrType, mutable: bool) {
        self.scopes.last_mut().unwrap().insert(
            name,
            VarInfo {
                slot,
                ty,
                mutable,
                def_id: None,
            },
        );
    }

    pub(super) fn alloc_local(&mut self, name: String, ty: IrType, mutable: bool) -> SlotId {
        let id = self.alloc_local_slot(name.clone(), ty.clone(), mutable);
        self.bind_local(name, id, ty, mutable);
        id
    }

    pub(super) fn register_fn_params(&mut self, f: &FnDecl) {
        let body_span = f.body.span;
        for p in &f.params {
            let Some(ty) = self.scopes[0].get(&p.name).map(|v| v.ty.clone()) else {
                continue;
            };
            let ty_str = crate::semantic::format_ir_type(&self.checker.program, &ty);
            let def_id = self.checker.semantic.add_def(
                p.name.clone(),
                p.name.clone(),
                crate::semantic::DefKind::Param,
                ty_str.clone(),
                format!("{}: {ty_str}", p.name),
                Some("Parameter".to_string()),
                p.span,
            );
            if let Some(did) = def_id {
                if let Some(v) = self.scopes[0].get_mut(&p.name) {
                    v.def_id = Some(did);
                }
                self.checker.semantic.record_local_scope(
                    body_span,
                    body_span.start,
                    did,
                    p.name.clone(),
                    ty_str,
                    false,
                );
            }
        }
    }

    pub(super) fn bind_local_semantic(
        &mut self,
        name: String,
        slot: SlotId,
        ty: IrType,
        mutable: bool,
        span: Span,
        is_inferred_let: bool,
    ) {
        let ty_str = crate::semantic::format_ir_type(&self.checker.program, &ty);
        if is_inferred_let {
            self.checker
                .semantic
                .record_let_inferred_type(span, &ty, &self.checker.program);
        }
        let mut_kw = if mutable { "mut " } else { "" };
        let def_id = self.checker.semantic.add_def(
            name.clone(),
            name.clone(),
            crate::semantic::DefKind::Local { mutable },
            ty_str.clone(),
            format!("let {mut_kw}{name}: {ty_str}"),
            None,
            span,
        );
        if let Some(did) = def_id
            && let Some(&scope_span) = self.block_span_stack.last()
        {
            self.checker.semantic.record_local_scope(
                scope_span,
                span.start,
                did,
                name.clone(),
                ty_str,
                mutable,
            );
        }
        self.scopes.last_mut().unwrap().insert(
            name,
            VarInfo {
                slot,
                ty,
                mutable,
                def_id,
            },
        );
    }

    pub(super) fn alloc_local_semantic(
        &mut self,
        name: String,
        ty: IrType,
        mutable: bool,
        span: Span,
        is_inferred_let: bool,
    ) -> SlotId {
        let id = self.alloc_local_slot(name.clone(), ty.clone(), mutable);
        self.bind_local_semantic(name, id, ty, mutable, span, is_inferred_let);
        id
    }

    pub(super) fn record_var_ref(&mut self, span: Span, v: &VarInfo) {
        if let Some(did) = v.def_id {
            self.checker
                .semantic
                .record_ref(span, did, crate::semantic::RefSpanKind::Exact);
        }
    }

    pub(super) fn record_global_ref(&mut self, span: Span, gid: u32) {
        if let Some(&did) = self.checker.semantic.global_defs.get(&gid) {
            self.checker
                .semantic
                .record_ref(span, did, crate::semantic::RefSpanKind::Exact);
        }
    }

    pub(super) fn record_const_ref(&mut self, span: Span, name: &str) {
        if let Some(&did) = self.checker.semantic.const_defs.get(name) {
            self.checker
                .semantic
                .record_ref(span, did, crate::semantic::RefSpanKind::Exact);
        }
    }

    pub(super) fn record_sig_ref(
        &mut self,
        span: Span,
        sig: &FnSig,
        span_kind: crate::semantic::RefSpanKind,
    ) {
        let did = if sig.is_extern {
            self.checker.semantic.extern_defs.get(&sig.id).copied()
        } else {
            self.checker.semantic.fn_defs.get(&sig.id).copied()
        };
        if let Some(did) = did {
            self.checker.semantic.record_ref(span, did, span_kind);
        }
    }

    pub(super) fn record_field_ref(
        &mut self,
        base_span: Span,
        expr_span: Span,
        base_ty: &IrType,
        field: &str,
        state_id: Option<u8>,
    ) {
        let tail = Span::new(expr_span.file_id, base_span.end, expr_span.end);
        let target = match base_ty {
            IrType::Struct(sid) => self
                .checker
                .semantic
                .struct_field_defs
                .get(&(*sid, field.to_string()))
                .copied(),
            IrType::Machine(mid) => state_id
                .and_then(|st| {
                    self.checker
                        .semantic
                        .machine_state_field_defs
                        .get(&(*mid, st, field.to_string()))
                        .copied()
                })
                .or_else(|| {
                    self.checker
                        .semantic
                        .machine_field_defs
                        .get(&(*mid, field.to_string()))
                        .copied()
                }),
            _ => None,
        };
        if let Some(did) = target {
            self.checker
                .semantic
                .record_ref(tail, did, crate::semantic::RefSpanKind::MemberTail);
        }
    }

    pub(super) fn record_struct_lit_refs(
        &mut self,
        sid: u32,
        lit_span: Span,
        fields: &[(String, Expr)],
    ) {
        if let Some(&sdef) = self.checker.semantic.struct_defs.get(&sid) {
            self.checker.semantic.record_ref(
                lit_span,
                sdef,
                crate::semantic::RefSpanKind::StructLitName,
            );
        }
        for (fname, fexpr) in fields {
            if let Some(&fdef) = self
                .checker
                .semantic
                .struct_field_defs
                .get(&(sid, fname.clone()))
            {
                let prefix = Span::new(lit_span.file_id, lit_span.start, fexpr.span.start);
                self.checker.semantic.record_ref(
                    prefix,
                    fdef,
                    crate::semantic::RefSpanKind::StructLitField,
                );
            }
        }
    }

    pub(super) fn record_enum_path_refs(
        &mut self,
        expr_span: Span,
        enum_name: &str,
        variant: &str,
    ) {
        if let Some(&edef) = self.checker.semantic.enum_defs.get(enum_name) {
            self.checker.semantic.record_ref(
                expr_span,
                edef,
                crate::semantic::RefSpanKind::PathHead,
            );
        }
        if let Some(&vdef) = self
            .checker
            .semantic
            .enum_variant_defs
            .get(&(enum_name.to_string(), variant.to_string()))
        {
            self.checker.semantic.record_ref(
                expr_span,
                vdef,
                crate::semantic::RefSpanKind::PathTail,
            );
        }
    }
}
