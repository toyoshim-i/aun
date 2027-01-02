//! Phase 1 Z80 code generator lowering `aun-ir` + *Uchiguri* static RAM layout to Z80 assembly.
use crate::lir::builder as b;

// Construct instructions directly; strings are reserved for symbol names and
// explicit inline assembly, never reparsed generated instructions.
macro_rules! emit_inst {
    ($out:expr, $op:ident $(, $arg:expr)* $(,)?) => {
        $out.emit_instruction(b::build(b::Opcode::$op, vec![$($arg),*]))
    };
}

pub(crate) mod bcd;
pub(crate) mod func;
mod inline_asm;
pub(crate) use inline_asm::expand_asm_template_for_program;
mod par_emit;
pub(crate) mod runtime;
pub(crate) use runtime::{bitcount_helper_info, count_size_bitcount_mask, owned_smc_table_states};

use crate::CompileOptions;
use crate::analysis::ProgramAnalysis;
pub use crate::analysis::z80_sym;
use crate::lir::{LirEmission, Reg8, Reg16};
use crate::overlay::{ExternalAsm, LoadOpSpec, OverlayPlan};
use crate::uchiguri::RamLayout;
use aun_ir::*;
use std::collections::{BTreeSet, HashMap, HashSet};

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub(crate) struct TrampolineKey {
    pub machine_id: u32,
    pub from_state: Option<u8>,
    pub to_state: u8,
    pub copy_start: u16,
    pub copy_end: u16,
}

impl TrampolineKey {
    pub(crate) fn label(self) -> String {
        match self.from_state {
            Some(f) => format!(
                "__aun_tr_m{}_f{}_t{}_{}_{}",
                self.machine_id, f, self.to_state, self.copy_start, self.copy_end
            ),
            None => format!(
                "__aun_tr_m{}_dyn_t{}_{}_{}",
                self.machine_id, self.to_state, self.copy_start, self.copy_end
            ),
        }
    }
}

/// Resolves a function call/jump target symbol or concrete overlay address.
/// During Pass 1 (before overlays are linked), emits deterministic non-zero `0xF001 + fid`
/// placeholders so Resident instructions keep fixed width across Pass 1 -> Pass 3.
pub(super) fn resolve_fn_target(
    program: &IrProgram,
    plan: &OverlayPlan,
    resolved_overlay_syms: &HashMap<String, u16>,
    pass1_placeholders: bool,
    fid: u32,
) -> String {
    let sym = z80_sym(&program.functions[fid as usize].name);
    if !plan.is_fn_in_overlay(fid as usize) {
        return sym;
    }
    if let Some(&addr) = resolved_overlay_syms.get(&sym) {
        return format!("0x{addr:04X}");
    }
    if pass1_placeholders {
        return format!("0x{:04X}", 0xF001u16.wrapping_add(fid as u16));
    }
    sym
}

pub(super) fn resolve_extern_target(
    program: &IrProgram,
    plan: &OverlayPlan,
    resolved_overlay_syms: &HashMap<String, u16>,
    pass1_placeholders: bool,
    eid: u32,
) -> String {
    let ef = &program.externs[eid as usize];
    let sym = program
        .naked_bodies
        .get(&eid)
        .and_then(|b| b.export_name.clone())
        .unwrap_or_else(|| z80_sym(&ef.name));
    let in_overlay = ef
        .owner_state
        .is_some_and(|st| plan.blobs.iter().any(|b| (b.machine_id, b.state_id) == st));
    if !in_overlay {
        return sym;
    }
    if let Some(&addr) = resolved_overlay_syms.get(&sym) {
        return format!("0x{addr:04X}");
    }
    if pass1_placeholders {
        return format!("0x{:04X}", 0xF801u16.wrapping_add(eid as u16));
    }
    sym
}

pub(super) fn resolve_state_method_target(
    program: &IrProgram,
    plan: &OverlayPlan,
    resolved_overlay_syms: &HashMap<String, u16>,
    pass1_placeholders: bool,
    mdef: &MachineDef,
    st: &StateDef,
    method: &str,
) -> String {
    if let Some(&fid) = st.methods.get(method) {
        return resolve_fn_target(
            program,
            plan,
            resolved_overlay_syms,
            pass1_placeholders,
            fid,
        );
    }
    if let Some(&eid) = program
        .naked_state_methods
        .get(&(mdef.id, method.to_string()))
        .and_then(|mp| mp.get(&st.id))
    {
        return resolve_extern_target(
            program,
            plan,
            resolved_overlay_syms,
            pass1_placeholders,
            eid,
        );
    }
    "__aun_noop_ret".to_string()
}

/// Tracks optional runtime helpers referenced during Z80 codegen so unused helpers
/// add 0 bytes to emitted programs.
#[derive(Default)]
pub(super) struct RuntimeNeeds {
    pub panic_stub: bool,
    pub jp_iy: bool,
    pub jp_hl: bool,
    pub cmp_s16: bool,
    pub memzero: bool,
    pub memzero8: bool,
    pub mul8: bool,
    pub mul16: bool,
    pub mul16x8: bool,
    pub mul32: bool,
    pub mulu16_32: bool,
    pub muls16_32: bool,
    pub mulfix16_u16: bool,
    pub mulfix16: bool,
    pub mulfix16_trunc: bool,
    pub umulsat: bool,
    pub smulsat: bool,
    pub umulsat32: bool,
    pub smulsat32: bool,
    pub udiv32_8: bool,
    pub udiv32: bool,
    pub sdiv32: bool,
    pub udiv16: bool,
    pub sdiv16: bool,
    pub udiv8: bool,
    pub sdiv8: bool,
    pub bitcount: u8,
    pub bcd_from_int: BTreeSet<(aun_ir::IntType, u8)>,
    pub trampolines: BTreeSet<TrampolineKey>,
    /// Factors whose `__aun_mul_hl_<k>` helper VMIR code calls.
    pub const_muls: BTreeSet<u16>,
}

impl RuntimeNeeds {
    /// Scans an allocated VMIR function's direct and indirect calls and marks every
    /// referenced Z80 runtime helper so resident/overlay codegen emits it.
    pub(super) fn record_vmir_fn(&mut self, vmir: &crate::vmir::VmirFunction) {
        use crate::vmir::VmirInst;
        for bb in &vmir.blocks {
            for inst in &bb.insts {
                let sym = match inst {
                    VmirInst::Call { target, .. } => target.as_str(),
                    VmirInst::CallInd { helper, .. } => helper.as_str(),
                    _ => continue,
                };
                if let Some(k) = sym.strip_prefix("__aun_mul_hl_") {
                    self.const_muls.extend(k.parse::<u16>());
                    continue;
                }
                match sym {
                    "__aun_mul8" => self.mul8 = true,
                    "__aun_mul16" => self.mul16 = true,
                    "__aun_mul16x8" => self.mul16x8 = true,
                    "__aun_mul32" => self.mul32 = true,
                    "__aun_udiv8" | "__aun_urem8" | "__aun_udivmod8" => self.udiv8 = true,
                    "__aun_sdiv8" | "__aun_srem8" => self.sdiv8 = true,
                    "__aun_udiv16" | "__aun_urem16" | "__aun_udivmod16" => self.udiv16 = true,
                    "__aun_sdiv16" | "__aun_srem16" => self.sdiv16 = true,
                    "__aun_udivrem32_8" => self.udiv32_8 = true,
                    "__aun_udiv32" | "__aun_urem32" | "__aun_udivrem32" | "__aun_udivmod32" => {
                        self.udiv32 = true;
                    }
                    "__aun_sdiv32" | "__aun_srem32" | "__aun_sdivmod32" => {
                        self.sdiv32 = true;
                        self.udiv32 = true;
                    }
                    "__aun_mulu16_32" => self.mulu16_32 = true,
                    "__aun_muls16_32" => {
                        self.muls16_32 = true;
                        self.mulu16_32 = true;
                    }
                    "__aun_mulfix_u16" => self.mulfix16_u16 = true,
                    "__aun_mulfix_s16" => self.mulfix16 = true,
                    "__aun_mulfix_s16_trunc" => self.mulfix16_trunc = true,
                    "__aun_umulsat8" | "__aun_umulsat16" | "__aun_umulsat_wide" => {
                        self.umulsat = true;
                        self.mulu16_32 = true;
                    }
                    "__aun_smulsat8" | "__aun_smulsat16" | "__aun_smulsat_wide" => {
                        self.smulsat = true;
                        self.muls16_32 = true;
                        self.mulu16_32 = true;
                    }
                    "__aun_umulsat32" => self.umulsat32 = true,
                    "__aun_smulsat32" => {
                        self.smulsat32 = true;
                        self.umulsat32 = true;
                    }
                    "__aun_cmp_s16" => self.cmp_s16 = true,
                    "__aun_ctz8" => self.bitcount |= runtime::BITCOUNT_CTZ8,
                    "__aun_ctz8_nz" => self.bitcount |= runtime::BITCOUNT_CTZ8_NZ,
                    "__aun_clz8" => self.bitcount |= runtime::BITCOUNT_CLZ8,
                    "__aun_clz8_nz" => self.bitcount |= runtime::BITCOUNT_CLZ8_NZ,
                    "__aun_ctz16" => self.bitcount |= runtime::BITCOUNT_CTZ16,
                    "__aun_ctz16_nz" => self.bitcount |= runtime::BITCOUNT_CTZ16_NZ,
                    "__aun_clz16" => self.bitcount |= runtime::BITCOUNT_CLZ16,
                    "__aun_clz16_nz" => self.bitcount |= runtime::BITCOUNT_CLZ16_NZ,
                    "__aun_memzero8" => self.memzero8 = true,
                    "__aun_memzero" => self.memzero = true,
                    "__aun_panic" => self.panic_stub = true,
                    s if s.starts_with("__aun_jp_hl") => self.jp_hl = true,
                    s if s.starts_with("__aun_jp_iy") => self.jp_iy = true,
                    s => {
                        if let Some(pair) = bcd::parse_bcd_from_int_sym(s) {
                            self.bcd_from_int.insert(pair);
                        }
                    }
                }
            }
        }
    }
}

/// Shared read-only program environment for emitting all functions into Z80 assembly.
pub(super) struct EmitGlobalEnv<'a> {
    pub program: &'a IrProgram,
    pub analysis: &'a ProgramAnalysis,
    pub layout: &'a RamLayout,
    pub opts: CompileOptions,
    pub shared_muls: &'a BTreeSet<u16>,
    pub plan: &'a OverlayPlan,
    pub resolved_overlay_syms: &'a HashMap<String, u16>,
    pub pass1_placeholders: bool,
}

fn count_size_mul16_sites(program: &IrProgram, analysis: &ProgramAnalysis) -> usize {
    let mut sites = 0usize;
    for (fi, f) in program.functions.iter().enumerate() {
        let size_goal =
            program.fn_opt_goal(f.id) == aun_ir::OptGoal::Size && f.cycle_budget.is_none();
        if f.is_test
            || f.blocks.is_empty()
            || f.cycle_budget.is_some()
            || (!size_goal && analysis.fns.get(fi).is_some_and(|fa| fa.is_loop_hot))
        {
            continue;
        }
        let consts: HashSet<ValueId> = f
            .blocks
            .iter()
            .flat_map(|b| b.insts.iter())
            .filter_map(|inst| match inst {
                IrInst::ConstInt { dst, .. } => Some(*dst),
                _ => None,
            })
            .collect();
        for b in &f.blocks {
            for inst in &b.insts {
                if let IrInst::BinOp {
                    op: IrBinOp::Mul,
                    mode,
                    ty: IrType::Int(IntType::U16 | IntType::I16),
                    lhs,
                    rhs,
                    ..
                } = inst
                    && *mode != ArithMode::Saturating
                    && !consts.contains(lhs)
                    && !consts.contains(rhs)
                {
                    sites += 1;
                }
            }
        }
    }
    sites
}

fn count_size_memzero_sites(program: &IrProgram, layout: &RamLayout) -> (usize, usize) {
    let mut sites_8 = 0usize;
    let mut sites_16 = 0usize;
    for f in &program.functions {
        if f.is_test
            || f.blocks.is_empty()
            || program.fn_opt_goal(f.id) != aun_ir::OptGoal::Size
            || f.cycle_budget.is_some()
        {
            continue;
        }
        let mut zero_vals: HashSet<ValueId> = HashSet::new();
        for b in &f.blocks {
            for inst in &b.insts {
                if let IrInst::ConstInt { dst, val: 0, .. } = inst {
                    zero_vals.insert(*dst);
                }
            }
        }
        for b in &f.blocks {
            for inst in &b.insts {
                if let IrInst::MemSet { val, len, .. } = inst
                    && *len >= 12
                    && zero_vals.contains(val)
                {
                    if *len <= 256 {
                        sites_8 += 1;
                    } else {
                        sites_16 += 1;
                    }
                }
            }
        }
    }
    if program.opt_goal == aun_ir::OptGoal::Size {
        for entry in &layout.global_entries {
            if entry.size < 5 {
                continue;
            }
            if let Some(g) = program.globals.get(entry.global_id as usize)
                && g.zero_on_enter
                && !g.in_rom
                && !g.is_extern
                && g.owner_state.is_some()
            {
                if entry.size <= 256 {
                    sites_8 += 1;
                } else {
                    sites_16 += 1;
                }
            }
        }
    }
    (sites_8, sites_16)
}

pub(crate) fn fmt_uchiguri_imm(ram_base: u16, addr: u16) -> b::Arg {
    if addr >= ram_base {
        b::offset(b::symbol("__aun_ram"), i32::from(addr - ram_base))
    } else {
        b::arg(&addr)
    }
}
pub(crate) fn fmt_uchiguri_mem(ram_base: u16, addr: u16) -> b::Arg {
    b::mem(fmt_uchiguri_imm(ram_base, addr))
}

/// Emits typed instructions and metadata directly; text APIs are listing adapters.
pub fn emit_z80_lir_with_analysis(
    program: &IrProgram,
    analysis: &ProgramAnalysis,
    layout: &RamLayout,
    opts: CompileOptions,
) -> Result<LirEmission, String> {
    let plan = crate::overlay::partition_program(program, &[])?;
    let empty_syms = HashMap::new();
    emit_z80_lir_with_overlays(
        program,
        analysis,
        layout,
        opts,
        &plan,
        &empty_syms,
        &[],
        true,
    )
}

/// Emits typed instructions and metadata directly; text APIs are listing adapters.
#[allow(clippy::too_many_arguments)]
pub fn emit_z80_lir_with_overlays(
    program: &IrProgram,
    analysis: &ProgramAnalysis,
    layout: &RamLayout,
    opts: CompileOptions,
    plan: &OverlayPlan,
    resolved_overlay_syms: &HashMap<String, u16>,
    resolved_blob_spans: &[(u16, u16)],
    pass1_placeholders: bool,
) -> Result<LirEmission, String> {
    let mut asm = LirEmission::new();
    let mode = if opts.release { "release" } else { "debug" };
    asm.emit_item(crate::lir::LirItem::Comment(format!(
        "; Generated by aun-z80 ({})",
        mode
    )))
    .unwrap();
    asm.emit_item(crate::lir::LirItem::Org(b::number(b::arg(
        &(opts.code_origin),
    ))))
    .unwrap();
    asm.emit_item(crate::lir::LirItem::Comment(format!(
        "; Uchiguri RAM: 0x{:04X}..0x{:04X} ({} bytes)",
        layout.ram_base,
        layout.ram_end,
        layout.ram_end.saturating_sub(layout.ram_base)
    )))
    .unwrap();
    asm.emit_item(crate::lir::LirItem::Equ(
        "__aun_ram".to_string(),
        b::number(b::arg(&layout.ram_base)),
    ))
    .unwrap();
    for g in &layout.global_entries {
        asm.emit_item(crate::lir::LirItem::Equ(
            g.name.to_string(),
            b::number(b::arg(&g.addr)),
        ))
        .unwrap();
    }

    let mut runtime_needs = RuntimeNeeds::default();
    let mut needs_noop_ret = false;

    let helpers = SharedHelpers::compute(program, analysis, layout, plan, &opts);
    let env = EmitGlobalEnv {
        program,
        analysis,
        layout,
        opts: opts.clone(),
        shared_muls: &helpers.shared_muls,
        plan,
        resolved_overlay_syms,
        pass1_placeholders,
    };

    if let Some(entry_fid) = program.entry_fn {
        let Some(entry_func) = program.functions.iter().find(|f| f.id == entry_fid) else {
            return Err(format!("pinned entry function id {entry_fid} not found"));
        };
        if entry_func.is_test || entry_func.blocks.is_empty() {
            return Err(format!(
                "pinned entry function `{}` cannot be placed at code_origin (empty or test function)",
                entry_func.name
            ));
        }
        if plan.is_fn_in_overlay(entry_func.id as usize) {
            return Err(format!(
                "pinned entry function `{}` is placed in an overlay and cannot be pinned at code_origin",
                entry_func.name
            ));
        }
        func::emit_function(&env, entry_func, &mut runtime_needs, &mut asm)?;
    }

    let res_funcs: Vec<&aun_ir::IrFunction> = program
        .functions
        .iter()
        .filter(|func| {
            !(func.is_test
                || plan.is_fn_in_overlay(func.id as usize)
                || func.blocks.is_empty()
                || program.entry_fn == Some(func.id))
        })
        .collect();
    par_emit::emit_functions_parallel(&env, &res_funcs, &mut runtime_needs, &mut asm)?;

    // Emit only tiny SMC forwarding-stub `#[naked]` methods into LIR so
    // `collapse_smc_forwarding_stubs` can fold them; all other `#[naked]` bodies
    // are appended as opaque raw assembly after LIR optimization (#295).
    let overlay_owner_states: HashSet<(u32, u8)> = plan
        .blobs
        .iter()
        .map(|b| (b.machine_id, b.state_id))
        .collect();
    let mut sorted_naked: Vec<(u32, &aun_ir::NakedAsmBody)> = program
        .naked_bodies
        .iter()
        .map(|(&id, b)| (id, b))
        .collect();
    sorted_naked.sort_by_key(|(id, _)| *id);
    for (eid, body) in sorted_naked {
        let ef = &program.externs[eid as usize];
        let in_overlay = ef
            .owner_state
            .is_some_and(|st| overlay_owner_states.contains(&st));
        if !in_overlay && is_inline_smc_naked_stub(program, eid, body) {
            emit_naked_asm_body(&mut asm, program, ef, body);
        }
    }

    if runtime_needs.jp_iy {
        runtime::emit_indirect_jump(&mut asm, program, Reg16::IY);
    }
    if runtime_needs.jp_hl {
        runtime::emit_indirect_jump(&mut asm, program, Reg16::HL);
    }
    if runtime_needs.cmp_s16 || (helpers.use_cmp_s16_helper && !plan.blobs.is_empty()) {
        runtime::emit_cmp_s16_helper(&mut asm);
    }
    let need_memzero8 = runtime_needs.memzero8
        || (helpers.use_memzero_helper && helpers.memzero8_sites > 0 && !plan.blobs.is_empty());
    let need_memzero = runtime_needs.memzero
        || (helpers.use_memzero_helper && helpers.memzero16_sites > 0 && !plan.blobs.is_empty());
    if need_memzero8 {
        runtime::emit_memzero_helper(&mut asm, true);
    } else if need_memzero {
        runtime::emit_memzero_helper(&mut asm, false);
    }
    runtime::emit_arith_helpers(
        &mut asm,
        &runtime_needs,
        program.opt_goal == aun_ir::OptGoal::Size,
        helpers.use_mul16_helper && !plan.blobs.is_empty(),
        if !plan.blobs.is_empty() {
            helpers.size_bitcount_mask
        } else {
            0
        },
        |_| false,
    );

    // Emit shared `__aun_mul_a_<k>` / `__aun_mul_hl_<k>` helpers (clobbers HL, DE; preserves A/BC/IX)
    for &k in helpers.shared_muls.union(&runtime_needs.const_muls) {
        runtime::emit_const_mul_helper(k, &mut asm);
    }
    runtime::emit_shared_bank_helpers(program, layout, &helpers.shared_bank_helpers, &mut asm)?;

    // Emit state machine dispatch tables, SMC stubs, and transition bitmasks
    for mdef in &program.machines {
        let has_on_exit = mdef.states.iter().any(|s| s.on_exit.is_some());
        let methods: Vec<String> = runtime::smc_methods(program, mdef);
        // Transition bitmask table (omitted in Release when transition checks are disabled!)
        if opts.check_transitions {
            asm.emit_item(crate::lir::LirItem::Blank).unwrap();
            asm.emit_item(crate::lir::LirItem::Label(format!("{}_tmask", mdef.name)))
                .unwrap();
            for &mask in &mdef.transitions {
                asm.emit_item(crate::lir::LirItem::DataWords(vec![b::expr(b::arg(
                    &((mask & 0xFFFF) as u16),
                ))]))
                .unwrap();
            }
        }
        if has_on_exit {
            needs_noop_ret = true;
            runtime::emit_dispatch_stub(
                mdef,
                "on_exit",
                false,
                |st| {
                    st.on_exit
                        .map(|fid| {
                            resolve_fn_target(
                                program,
                                plan,
                                resolved_overlay_syms,
                                pass1_placeholders,
                                fid,
                            )
                        })
                        .unwrap_or_else(|| "__aun_noop_ret".to_string())
                },
                &mut asm,
            );
        }
        let has_boundaries = plan
            .machine_has_boundaries
            .get(mdef.id as usize)
            .copied()
            .unwrap_or(false);
        let use_smc_binder = runtime::smc_uses_table_binder(mdef, methods.len(), has_boundaries);
        if use_smc_binder {
            asm.emit_item(crate::lir::LirItem::Blank).unwrap();
            asm.emit_item(crate::lir::LirItem::Label(format!(
                "{}_disp_base",
                mdef.name
            )))
            .unwrap();
        }
        for method in &methods {
            needs_noop_ret = true;
            runtime::emit_dispatch_stub(
                mdef,
                method,
                mdef.smc,
                |st| {
                    resolve_state_method_target(
                        program,
                        plan,
                        resolved_overlay_syms,
                        pass1_placeholders,
                        mdef,
                        st,
                        method,
                    )
                },
                &mut asm,
            );
        }
        if use_smc_binder {
            runtime::emit_smc_bind_helper(mdef, methods.len(), &mut asm);
            for to_state in runtime::smc_target_states(program, mdef.id) {
                if runtime::smc_table_owner_blob(program, plan, mdef.id, to_state).is_none() {
                    runtime::emit_smc_state_table(
                        mdef,
                        to_state,
                        &methods,
                        |st, method| {
                            resolve_state_method_target(
                                program,
                                plan,
                                resolved_overlay_syms,
                                pass1_placeholders,
                                mdef,
                                st,
                                method,
                            )
                        },
                        &mut asm,
                    );
                }
            }
        }
    }

    if needs_noop_ret {
        asm.emit_item(crate::lir::LirItem::Blank).unwrap();
        asm.emit_item(crate::lir::LirItem::Label("__aun_noop_ret".to_string()))
            .unwrap();
        emit_inst!(asm, Ret).unwrap();
    }

    // Ensure Resident emits swap trampolines referenced by ANY function (including overlays)
    for func in &program.functions {
        if func.is_test || func.blocks.is_empty() {
            continue;
        }
        for bb in &func.blocks {
            for inst in &bb.insts {
                if let IrInst::StateTransition {
                    machine_id,
                    from_state,
                    to_state,
                    field_vals,
                    ..
                } = inst
                    && plan.machine_has_boundaries[*machine_id as usize]
                {
                    let mut cs = u16::MAX;
                    let mut ce = 0u16;
                    for (rel_off, _, fty) in field_vals {
                        let fsz = program.type_size(fty);
                        if fsz > 0 {
                            cs = cs.min(*rel_off);
                            ce = ce.max(rel_off.saturating_add(fsz));
                        }
                    }
                    if ce <= cs {
                        cs = 0;
                        ce = 0;
                    }
                    runtime_needs.trampolines.insert(TrampolineKey {
                        machine_id: *machine_id,
                        from_state: *from_state,
                        to_state: *to_state,
                        copy_start: cs,
                        copy_end: ce,
                    });
                }
            }
        }
    }

    if !runtime_needs.trampolines.is_empty() {
        runtime::emit_swap_tables_and_trampolines(
            program,
            layout,
            &opts,
            plan,
            resolved_overlay_syms,
            resolved_blob_spans,
            pass1_placeholders,
            &runtime_needs.trampolines,
            &mut runtime_needs.panic_stub,
            &mut asm,
        );
    }

    // Emit ROM constant tables (`const TABLE: [T; N] = [...]`) owned by Resident code
    let referenced_rom_gids: HashSet<usize> = program
        .functions
        .iter()
        .filter(|f| !f.is_test && !f.blocks.is_empty())
        .flat_map(|f| f.blocks.iter())
        .flat_map(|bb| bb.insts.iter())
        .filter_map(|inst| match inst {
            IrInst::AddrGlobal { global, .. } => Some(*global as usize),
            _ => None,
        })
        .collect();
    // Collect pairs of resident `#[align(256)]` ROM tables (<= 256 B) referenced in the same
    // function so adjacent pairs can be emitted back-to-back on consecutive 256-byte pages,
    // allowing paired lookups (`LO[y]` then `HI[y]`) to step with a single `inc h` (#825).
    let mut fn_rom_refs: Vec<HashSet<usize>> = Vec::new();
    for f in program
        .functions
        .iter()
        .filter(|f| !f.is_test && !f.blocks.is_empty())
    {
        let mut refs = HashSet::new();
        for bb in &f.blocks {
            for inst in &bb.insts {
                if let IrInst::AddrGlobal { global, .. } = inst {
                    refs.insert(*global as usize);
                }
            }
        }
        if refs.len() >= 2 {
            fn_rom_refs.push(refs);
        }
    }
    let resident_rom_gids: Vec<usize> = program
        .globals
        .iter()
        .enumerate()
        .filter(|(gid, g)| plan.is_resident_rom_emitted(g, *gid, referenced_rom_gids.contains(gid)))
        .map(|(gid, _)| gid)
        .collect();
    let mut skip_next_bndry = false;
    for (pos, &gid) in resident_rom_gids.iter().enumerate() {
        let g = &program.globals[gid];
        if !skip_next_bndry {
            asm.emit_item(crate::lir::LirItem::Blank).unwrap();
            if g.align > 1 {
                asm.emit_item(crate::lir::LirItem::Bndry(g.align)).unwrap();
            }
        }
        skip_next_bndry = false;
        asm.emit_item(crate::lir::LirItem::Label(g.name.to_string()))
            .unwrap();
        for chunk in g.init.chunks(16) {
            asm.emit_item(crate::lir::LirItem::DataBytes(chunk.to_vec()))
                .unwrap();
        }
        if g.align >= 256
            && g.align.is_multiple_of(256)
            && g.init.len() <= 256
            && let Some(&next_gid) = resident_rom_gids.get(pos + 1)
        {
            let next_g = &program.globals[next_gid];
            if next_g.align >= 256
                && next_g.align.is_multiple_of(256)
                && next_g.init.len() <= 256
                && fn_rom_refs
                    .iter()
                    .any(|refs| refs.contains(&gid) && refs.contains(&next_gid))
            {
                let mut pad = 256 - g.init.len();
                while pad > 0 {
                    let take = pad.min(16);
                    asm.emit_item(crate::lir::LirItem::DataBytes(vec![0u8; take]))
                        .unwrap();
                    pad -= take;
                }
                skip_next_bndry = true;
            }
        }
    }

    let user_defined_panic = program
        .functions
        .iter()
        .any(|f| !f.is_test && f.name == "__aun_panic")
        || program.externs.iter().any(|e| e.name == "__aun_panic");
    if runtime_needs.panic_stub && !user_defined_panic {
        asm.emit_item(crate::lir::LirItem::Blank).unwrap();
        asm.emit_item(crate::lir::LirItem::Label("__aun_panic".to_string()))
            .unwrap();
        emit_inst!(asm, Di).unwrap();
        emit_inst!(asm, Halt).unwrap();
    }

    Ok(asm)
}

/// Emits Aun-generated Z80 assembly for a single HSM/overlay blob (`LoadOpSpec`) linked
/// at `origin` against `visible_syms` (`resident_symbols ∪ ancestor_blob_symbols`).
/// External `.s` blocks owned by the blob should be appended via `append_overlay_external_asms`
/// after running peephole and LIR optimization passes on the Aun-generated assembly.
/// Emits address-independent overlay blob LIR (fixed RAM equates + functions + ROM globals + SMC tables),
/// omitting link `origin` and external `visible_syms` equates so synthesis can be cached across probe & emit.
pub fn emit_overlay_blob_body_z80_lir(
    program: &IrProgram,
    analysis: &ProgramAnalysis,
    layout: &RamLayout,
    opts: CompileOptions,
    plan: &OverlayPlan,
    blob: &LoadOpSpec,
    available_runtime_helpers: &BTreeSet<String>,
) -> Result<LirEmission, String> {
    let blob_layout_owned;
    let layout = if let Some(&(b_base, _)) = layout
        .boundary_ram_regions
        .get(&(blob.machine_id, blob.state_id))
        && b_base < layout.ram_base
    {
        blob_layout_owned = RamLayout {
            ram_base: b_base,
            ..layout.clone()
        };
        &blob_layout_owned
    } else {
        layout
    };
    let mut asm = LirEmission::new();
    asm.emit_item(crate::lir::LirItem::Equ(
        "__aun_ram".to_string(),
        b::number(b::arg(&layout.ram_base)),
    ))
    .unwrap();
    for g in &layout.global_entries {
        asm.emit_item(crate::lir::LirItem::Equ(
            g.name.to_string(),
            b::number(b::arg(&g.addr)),
        ))
        .unwrap();
    }
    let is_primary_blob = plan.is_primary_blob(blob.blob_id as usize);

    let mut runtime_needs = RuntimeNeeds::default();
    let empty_muls = BTreeSet::new();
    let empty_resolved: HashMap<String, u16> = HashMap::new();
    let env = EmitGlobalEnv {
        program,
        analysis,
        layout,
        opts: opts.clone(),
        shared_muls: &empty_muls,
        plan,
        resolved_overlay_syms: &empty_resolved,
        pass1_placeholders: false,
    };
    let blob_funcs: Vec<&aun_ir::IrFunction> = blob
        .fn_ids
        .iter()
        .map(|&fid| &program.functions[fid])
        .filter(|func| !func.is_test && !func.blocks.is_empty())
        .collect();
    par_emit::emit_functions_parallel(&env, &blob_funcs, &mut runtime_needs, &mut asm)?;
    if is_primary_blob {
        let mut blob_naked: Vec<(u32, &aun_ir::NakedAsmBody)> = program
            .naked_bodies
            .iter()
            .filter(|&(&eid, body)| {
                program.externs[eid as usize].owner_state == Some((blob.machine_id, blob.state_id))
                    && is_inline_smc_naked_stub(program, eid, body)
            })
            .map(|(&id, b)| (id, b))
            .collect();
        blob_naked.sort_by_key(|(id, _)| *id);
        for (eid, body) in blob_naked {
            emit_naked_asm_body(&mut asm, program, &program.externs[eid as usize], body);
        }
    }

    for &gid in &blob.rom_global_ids {
        let g = &program.globals[gid];
        asm.emit_item(crate::lir::LirItem::Blank).unwrap();
        if g.align > 1 {
            asm.emit_item(crate::lir::LirItem::Bndry(g.align)).unwrap();
        }
        if let Some(alias) = crate::global_export_alias(g, opts.symbol_prefix.as_deref()) {
            asm.emit_item(crate::lir::LirItem::Label(alias.to_string()))
                .unwrap();
            asm.emit_item(crate::lir::LirItem::Label(g.name.to_string()))
                .unwrap();
        } else {
            asm.emit_item(crate::lir::LirItem::Label(g.name.to_string()))
                .unwrap();
        }
        for chunk in g.init.chunks(16) {
            asm.emit_item(crate::lir::LirItem::DataBytes(chunk.to_vec()))
                .unwrap();
        }
    }

    // Emit overlay-owned #[dispatch(patchable)] per-state handler tables into their innermost overlay blob.
    if let Some(mdef) = program.machines.get(blob.machine_id as usize) {
        let methods = runtime::smc_methods(program, mdef);
        let has_boundaries = plan
            .machine_has_boundaries
            .get(blob.machine_id as usize)
            .copied()
            .unwrap_or(false);
        if runtime::smc_uses_table_binder(mdef, methods.len(), has_boundaries) {
            for to_state in runtime::smc_target_states(program, blob.machine_id) {
                if runtime::smc_table_owner_blob(program, plan, blob.machine_id, to_state)
                    == Some(blob.blob_id as usize)
                {
                    runtime::emit_smc_state_table(
                        mdef,
                        to_state,
                        &methods,
                        |st, method| {
                            resolve_state_method_target(
                                program,
                                plan,
                                &empty_resolved,
                                false,
                                mdef,
                                st,
                                method,
                            )
                        },
                        &mut asm,
                    );
                }
            }
        }
    }

    emit_overlay_runtime_helpers(&mut asm, program, &runtime_needs, |name| {
        available_runtime_helpers.contains(name)
    });
    if runtime_needs.panic_stub && !available_runtime_helpers.contains("__aun_panic") {
        asm.emit_item(crate::lir::LirItem::Blank).unwrap();
        asm.emit_item(crate::lir::LirItem::Label("__aun_panic".to_string()))
            .unwrap();
        emit_inst!(asm, Di).unwrap();
        emit_inst!(asm, Halt).unwrap();
    }

    Ok(asm)
}

/// Appends external `.s` modules owned by `blob` after peephole/LIR passes have finished
/// optimizing the Aun-generated portion of the overlay assembly.
pub fn append_overlay_external_asms(
    asm: &mut String,
    blob: &LoadOpSpec,
    external_asms: &[ExternalAsm],
) {
    for &ext_idx in &blob.ext_asm_indices {
        if let Some(ext) = external_asms.get(ext_idx) {
            asm.push_str(&format!(
                "\n        ; external asm `{}`\n        .area _CODE\n; @aun:ext_begin {}\n",
                ext.name, ext_idx
            ));
            asm.push_str(&ext.source);
            if !asm.ends_with('\n') {
                asm.push('\n');
            }
            asm.push_str("; @aun:ext_end\n");
        }
    }
}

fn emit_overlay_runtime_helpers(
    asm: &mut LirEmission,
    program: &IrProgram,
    runtime_needs: &RuntimeNeeds,
    already_emitted: impl Fn(&str) -> bool,
) {
    if runtime_needs.jp_iy && !already_emitted("__aun_jp_iy") {
        runtime::emit_indirect_jump(asm, program, Reg16::IY);
    }
    if runtime_needs.jp_hl && !already_emitted("__aun_jp_hl") {
        runtime::emit_indirect_jump(asm, program, Reg16::HL);
    }
    if runtime_needs.cmp_s16 && !already_emitted("__aun_cmp_s16") {
        runtime::emit_cmp_s16_helper(asm);
    }
    if runtime_needs.memzero8 && !already_emitted("__aun_memzero8") {
        runtime::emit_memzero_helper(asm, true);
    } else if runtime_needs.memzero && !already_emitted("__aun_memzero") {
        runtime::emit_memzero_helper(asm, false);
    }
    runtime::emit_arith_helpers(
        asm,
        runtime_needs,
        program.opt_goal == aun_ir::OptGoal::Size,
        false,
        0,
        &already_emitted,
    );
    for &k in &runtime_needs.const_muls {
        if !already_emitted(&format!("__aun_mul_hl_{k}")) {
            runtime::emit_const_mul_helper(k, asm);
        }
    }
}

/// Returns `true` only for tiny non-public `#[naked]` SMC state-method stubs (`<= 4` lines)
/// that `collapse_smc_forwarding_stubs` may fold into a direct table target. All other
/// `#[naked]` bodies bypass the LIR optimization pipeline as opaque raw assembly (#295).
fn is_inline_smc_naked_stub(program: &IrProgram, eid: u32, body: &aun_ir::NakedAsmBody) -> bool {
    if body.is_pub || body.export_name.is_some() || body.template.lines().count() > 4 {
        return false;
    }
    program
        .naked_state_methods
        .iter()
        .any(|((mid, _), st_map)| {
            program.machines.get(*mid as usize).is_some_and(|m| m.smc)
                && st_map.values().any(|&v| v == eid)
        })
}

pub(crate) fn format_naked_asm_body_text(
    out: &mut String,
    program: &IrProgram,
    ef: &aun_ir::IrExternFn,
    body: &aun_ir::NakedAsmBody,
) {
    let sym = body
        .export_name
        .clone()
        .unwrap_or_else(|| z80_sym(&ef.name));
    out.push('\n');
    out.push_str(&sym);
    out.push_str(":\n");
    let expanded = expand_asm_template_for_program(program, &sym, 0, &body.template);
    if expanded.contains('\n') {
        for line in expanded.lines() {
            let t = line.trim();
            if t.is_empty() {
                continue;
            }
            if t.ends_with(':') && !t.starts_with(';') {
                out.push_str(t);
                out.push('\n');
            } else {
                out.push_str("    ");
                out.push_str(t);
                out.push('\n');
            }
        }
    } else {
        for line in expanded.split(';') {
            let t = line.trim();
            if !t.is_empty() {
                out.push_str("    ");
                out.push_str(t);
                out.push('\n');
            }
        }
    }
}

pub(crate) fn is_inline_smc_naked_stub_pub(
    program: &IrProgram,
    eid: u32,
    body: &aun_ir::NakedAsmBody,
) -> bool {
    is_inline_smc_naked_stub(program, eid, body)
}

/// Appends opaque raw assembly for all primary-blob `#[naked]` functions belonging to `blob`
/// after LIR optimization passes (#295).
pub(crate) fn append_overlay_naked_asms(
    out: &mut String,
    program: &IrProgram,
    plan: &OverlayPlan,
    blob: &LoadOpSpec,
) {
    if !plan.is_primary_blob(blob.blob_id as usize) {
        return;
    }
    let mut blob_naked: Vec<(u32, &aun_ir::NakedAsmBody)> = program
        .naked_bodies
        .iter()
        .filter(|&(&eid, body)| {
            program.externs[eid as usize].owner_state == Some((blob.machine_id, blob.state_id))
                && !is_inline_smc_naked_stub(program, eid, body)
        })
        .map(|(&id, b)| (id, b))
        .collect();
    blob_naked.sort_by_key(|(id, _)| *id);
    for (eid, body) in blob_naked {
        format_naked_asm_body_text(out, program, &program.externs[eid as usize], body);
    }
}

/// Appends opaque raw assembly for all resident `#[naked]` functions after LIR optimization (#295).
pub(crate) fn append_resident_naked_asms(
    out: &mut String,
    program: &IrProgram,
    plan: &OverlayPlan,
) {
    let overlay_owner_states: HashSet<(u32, u8)> = plan
        .blobs
        .iter()
        .map(|b| (b.machine_id, b.state_id))
        .collect();
    let mut sorted_naked: Vec<(u32, &aun_ir::NakedAsmBody)> = program
        .naked_bodies
        .iter()
        .filter(|&(&eid, body)| {
            let ef = &program.externs[eid as usize];
            let in_overlay = ef
                .owner_state
                .is_some_and(|st| overlay_owner_states.contains(&st));
            !in_overlay && !is_inline_smc_naked_stub(program, eid, body)
        })
        .map(|(&id, b)| (id, b))
        .collect();
    sorted_naked.sort_by_key(|(id, _)| *id);
    if sorted_naked.is_empty() {
        return;
    }
    out.push_str("\n        .area _CODE\n");
    for (eid, body) in sorted_naked {
        format_naked_asm_body_text(out, program, &program.externs[eid as usize], body);
    }
}

/// Appends opaque `#[naked]` `LirItem`s after peephole optimization for sdasz80 output (#295).
pub(crate) fn append_resident_naked_lir_items(
    items: &mut Vec<crate::lir::LirItem>,
    program: &IrProgram,
) {
    let mut sorted_naked: Vec<(u32, &aun_ir::NakedAsmBody)> = program
        .naked_bodies
        .iter()
        .filter(|&(&eid, body)| !is_inline_smc_naked_stub(program, eid, body))
        .map(|(&id, b)| (id, b))
        .collect();
    sorted_naked.sort_by_key(|(id, _)| *id);
    if sorted_naked.is_empty() {
        return;
    }
    let mut tmp = LirEmission::new();
    for (eid, body) in sorted_naked {
        emit_naked_asm_body(&mut tmp, program, &program.externs[eid as usize], body);
    }
    items.extend(tmp.into_lines().into_iter().map(|l| l.item));
}

/// Which shared runtime helpers the resident code provides, from counting their uses in the program.
pub(crate) struct SharedHelpers {
    pub(crate) shared_muls: BTreeSet<u16>,
    pub(crate) shared_bank_helpers: HashMap<runtime::BankHelperKey, runtime::SharedBankHelper>,
    pub(crate) use_cmp_s16_helper: bool,
    pub(crate) use_memzero_helper: bool,
    pub(crate) use_mul16_helper: bool,
    pub(crate) size_bitcount_mask: u8,
    memzero8_sites: usize,
    memzero16_sites: usize,
}

impl SharedHelpers {
    pub(crate) fn compute(
        program: &IrProgram,
        analysis: &ProgramAnalysis,
        layout: &RamLayout,
        plan: &OverlayPlan,
        opts: &CompileOptions,
    ) -> Self {
        let mut mul_counts: HashMap<u16, usize> = HashMap::new();
        for f in &program.functions {
            if f.is_test || plan.is_fn_in_overlay(f.id as usize) {
                continue;
            }
            for bb in &f.blocks {
                for inst in &bb.insts {
                    match inst {
                        IrInst::IndexAddr { elem_size, len, .. }
                            if *elem_size >= 5
                                && !elem_size.is_power_of_two()
                                && !runtime::is_small_u8_array_mul(*len as u16, *elem_size) =>
                        {
                            *mul_counts.entry(*elem_size).or_default() += 1;
                        }
                        IrInst::PoolElemAddr { elem_size, .. }
                            if *elem_size >= 5 && !elem_size.is_power_of_two() =>
                        {
                            *mul_counts.entry(*elem_size).or_default() += 1;
                        }
                        _ => {}
                    }
                }
            }
        }
        let shared_muls: BTreeSet<u16> = mul_counts
            .into_iter()
            .filter(|&(_, cnt)| cnt >= 2)
            .map(|(k, _)| k)
            .collect();
        let shared_bank_helpers = runtime::collect_shared_bank_helpers(program, opts.code_origin);
        let use_cmp_s16_helper =
            crate::vmir::isel::program_uses_cmp_s16_helper(program, &analysis.fns);
        let (memzero8_sites, memzero16_sites) = count_size_memzero_sites(program, layout);
        let use_memzero_helper = memzero8_sites + memzero16_sites >= 2;
        let use_mul16_helper = count_size_mul16_sites(program, analysis) >= 2;
        let size_bitcount_mask = runtime::count_size_bitcount_mask(program);
        Self {
            shared_muls,
            shared_bank_helpers,
            use_cmp_s16_helper,
            use_memzero_helper,
            use_mul16_helper,
            size_bitcount_mask,
            memzero8_sites,
            memzero16_sites,
        }
    }
}

fn emit_naked_asm_body(
    asm: &mut LirEmission,
    program: &IrProgram,
    ef: &aun_ir::IrExternFn,
    body: &aun_ir::NakedAsmBody,
) {
    let sym = body
        .export_name
        .clone()
        .unwrap_or_else(|| z80_sym(&ef.name));
    asm.emit_item(crate::lir::LirItem::Blank).unwrap();
    asm.emit_item(crate::lir::LirItem::Label(sym.clone()))
        .unwrap();
    let expanded = expand_asm_template_for_program(program, &sym, 0, &body.template);
    asm.emit_region(crate::lir::LirRegion::AsmBegin).unwrap();
    if expanded.contains('\n') {
        for line in expanded.lines() {
            let t = line.trim();
            if t.is_empty() {
                continue;
            }
            if t.ends_with(':') && !t.starts_with(';') {
                asm.emit_inline_fmt(format_args!("{t}")).unwrap();
            } else {
                asm.emit_inline_fmt(format_args!("    {t}")).unwrap();
            }
        }
    } else {
        for line in expanded.split(';') {
            let t = line.trim();
            if !t.is_empty() {
                asm.emit_inline_fmt(format_args!("    {t}")).unwrap();
            }
        }
    }
    asm.emit_region(crate::lir::LirRegion::AsmEnd).unwrap();
}

#[cfg(test)]
mod tests {
    #[test]
    fn disp_125_4byte_ix_falls_back_to_hl() {
        let src = r#"
            struct Arr125 {
                pad: u8,
                arr: [u32; 32],
            }
            struct Big124 {
                pad: [u8; 124],
                v: u32,
            }
            #[inline(never)]
            pub fn bump125(s: &mut Arr125, x: u32) -> u32 {
                s.arr[31u16] = s.arr[31u16] +% x;
                s.pad = s.pad +% 1u8;
                s.arr[0u16] = s.arr[0u16] +% 1u32;
                s.arr[31u16]
            }
            #[inline(never)]
            pub fn bump124(s: &mut Big124, x: u32) -> u32 {
                s.v = s.v +% x;
                s.pad[0u16] = s.pad[0u16] +% 1u8;
                s.pad[1u16] = s.pad[1u16] +% 1u8;
                s.v
            }
            pub fn main() {}
        "#;
        let prog = aun_front::compile_str(0, src).expect("front");
        crate::tests::assert_code_size(&prog, 143);
        for opts in [
            crate::CompileOptions::debug(),
            crate::CompileOptions::release(),
        ] {
            let out = crate::compile_z80_with_options(&prog, &[], opts).expect("z80");
            assert!(
                !out.asm_listing.contains("-128"),
                "unexpected wrapping displacement -128:\n{}",
                out.asm_listing
            );
            let f125 = out
                .asm_listing
                .split("bump125:")
                .nth(1)
                .unwrap()
                .split("\n\n")
                .next()
                .unwrap();
            assert!(
                f125.contains("0x007D") && !f125.contains("(ix + 125)"),
                "bump125 should fall back to HL + 0x007D without (ix + 125):\n{f125}"
            );
        }
    }
}
