//! Top-level Z80 compilation, overlay partitioning, assembly, and linking pipeline.

use crate::*;
use aun_ir::IrProgram;
use std::collections::{HashMap, HashSet};

fn align_up_usize(val: usize, align: u16) -> usize {
    if align <= 1 {
        val
    } else {
        val.div_ceil(align as usize) * align as usize
    }
}

/// Compiles an `IrProgram` (and optional external SDASZ80 `.s` sources) into Z80 machine code.
pub fn compile_z80(program: &IrProgram) -> Result<LinkOutput, String> {
    compile_z80_with_options(program, &[], CompileOptions::debug())
}

pub fn compile_z80_with_asm(
    program: &IrProgram,
    external_asm_sources: &[&str],
    code_origin: u16,
    ram_base: u16,
) -> Result<LinkOutput, String> {
    compile_z80_with_options(
        program,
        external_asm_sources,
        CompileOptions {
            code_origin,
            ram_base,
            ..CompileOptions::debug()
        },
    )
}

pub fn collect_asm_layout_equates(
    program: &IrProgram,
    layout: &uchiguri::RamLayout,
    symbol_prefix: Option<&str>,
    include_uchiguri_addrs: bool,
) -> Vec<(String, u16)> {
    let mut seen: HashSet<String> = HashSet::new();
    let mut out: Vec<(String, u16)> = Vec::new();
    let mut push_unique = |name: String, val: u16| {
        if seen.insert(name.clone()) {
            out.push((name, val));
        }
    };

    for (gid, g) in program.globals.iter().enumerate() {
        let Some(ref custom_pfx) = g.export_asm_layout else {
            continue;
        };
        let short_name = if let Some(ref exp) = g.export_name {
            exp.clone()
        } else if g.owner_state.is_some() {
            g.name.rsplit("__").next().unwrap_or(&g.name).to_string()
        } else {
            g.name.clone()
        };
        let addr_opt = layout
            .global_entries
            .iter()
            .find(|e| e.global_id == gid as u32)
            .map(|e| e.addr)
            .or(g.fixed_addr.map(|a| a as u16));
        if let Some(addr) = addr_opt
            && (include_uchiguri_addrs || g.fixed_addr.is_some() || g.space.is_some())
        {
            push_unique(short_name.clone(), addr);
            if g.export_name.is_none()
                && let Some(pfx) = symbol_prefix
                && !pfx.is_empty()
                && !short_name.starts_with(pfx)
            {
                push_unique(format!("{pfx}{short_name}"), addr);
            }
        }
        push_unique(
            format!("{}_SIZE", short_name.to_ascii_uppercase()),
            program.type_size(&g.ty),
        );
        let struct_id = match &g.ty {
            aun_ir::IrType::Struct(sid) => Some(*sid),
            aun_ir::IrType::Array { elem, .. } => match elem.as_ref() {
                aun_ir::IrType::Struct(sid) => Some(*sid),
                _ => None,
            },
            _ => None,
        };
        if let Some(sid) = struct_id
            && let Some(sdef) = program.structs.get(sid as usize)
        {
            let type_pfx = if !custom_pfx.is_empty() {
                custom_pfx.to_ascii_uppercase()
            } else {
                sdef.name.to_ascii_uppercase()
            };
            push_unique(format!("{type_pfx}_SIZE"), sdef.size);
            for (fname, _fty, foff) in &sdef.fields {
                push_unique(
                    format!("{type_pfx}_OFF_{}", fname.to_ascii_uppercase()),
                    *foff,
                );
            }
        }
    }

    for sdef in &program.structs {
        let Some(ref custom_pfx) = sdef.export_asm_layout else {
            continue;
        };
        let short_name = sdef.name.rsplit("__").next().unwrap_or(&sdef.name);
        let type_pfx = if !custom_pfx.is_empty() {
            custom_pfx.to_ascii_uppercase()
        } else {
            to_upper_snake_case(short_name)
        };
        push_unique(format!("{type_pfx}_SIZE"), sdef.size);
        for (fname, _fty, foff) in &sdef.fields {
            push_unique(
                format!("{type_pfx}_OFF_{}", fname.to_ascii_uppercase()),
                *foff,
            );
        }
    }

    for edef in &program.enums {
        let Some(ref custom_pfx) = edef.export_asm_layout else {
            continue;
        };
        let short_name = edef.name.rsplit("__").next().unwrap_or(&edef.name);
        let enum_pfx = if !custom_pfx.is_empty() {
            custom_pfx.to_ascii_uppercase()
        } else {
            to_upper_snake_case(short_name)
        };
        for (vname, val) in &edef.variants {
            push_unique(
                format!("{enum_pfx}_{}", to_upper_snake_case(vname)),
                *val as u16,
            );
        }
    }
    out
}

fn to_upper_snake_case(s: &str) -> String {
    let chars: Vec<char> = s.chars().collect();
    let mut out = String::with_capacity(s.len() + 4);
    for (i, &c) in chars.iter().enumerate() {
        if c == '_' {
            if !out.ends_with('_') {
                out.push('_');
            }
            continue;
        }
        let is_upper = c.is_ascii_uppercase();
        if is_upper && i > 0 {
            let prev = chars[i - 1];
            let next_is_lower = chars.get(i + 1).is_some_and(|n| n.is_ascii_lowercase());
            if prev != '_' && (prev.is_ascii_lowercase() || prev.is_ascii_digit() || next_is_lower)
            {
                out.push('_');
            }
        }
        out.push(c.to_ascii_uppercase());
    }
    out
}

/// Returns the Z80 backend's MIR optimization policy supplied to `aun-ir`.
pub const fn z80_opt_config() -> aun_ir::opt::OptConfig {
    aun_ir::opt::OptConfig::z80()
}

/// Shared Z80 MIR preparation pipeline (`--format bin`, `--format sdasz80`, layout equates):
/// validates fixed32, runs target-independent MIR opt with `Z80CostModel`, `loop_opt`, and verifies.
fn prepare_z80_mir<'a>(
    program: &IrProgram,
    opts: &CompileOptions,
    external_asms: &'a [ExternalAsm],
    is_whole_program_bin: bool,
) -> Result<(aun_ir::pipeline::PreparedIr, HashSet<&'a str>), String> {
    validate_fixed32_arithmetic(program)?;
    crate::features::Z80FeatureSet::resolve(program, opts)?;
    let is_release = !opts.check_bounds && !opts.check_transitions && !opts.check_overflow;
    let mut prep = aun_ir::pipeline::PrepareOptions::from_checks(
        is_release,
        opts.check_overflow,
        opts.check_bounds,
        opts.check_transitions,
        opts.check_bank,
        opts.check_asserts,
        opts.check_range,
    );
    let mut ext_idents = HashSet::new();
    if !is_whole_program_bin {
        for (gid, g) in program.globals.iter().enumerate() {
            if g.export_asm_layout.is_some() {
                prep.excluded_private_globals.push(gid as u32);
            }
        }
    }
    if !external_asms.is_empty() {
        for ext in external_asms {
            ext_idents.extend(aun_ir::finite::asm_identifiers(&ext.source));
        }
        let pfx = opts.symbol_prefix.as_deref();
        for f in &program.functions {
            let z80_name = analysis::z80_sym(&f.name);
            let alias = fn_export_alias(f, pfx);
            let c_alias = (f.is_pub && pfx.is_none() && !z80_name.starts_with('_'))
                .then(|| format!("_{z80_name}"));
            if ext_idents.contains(f.name.as_str())
                || ext_idents.contains(z80_name.as_str())
                || alias.as_deref().is_some_and(|a| ext_idents.contains(a))
                || c_alias.as_deref().is_some_and(|a| ext_idents.contains(a))
            {
                prep.excluded_private_fns.push(f.id);
            }
        }
        if ext_idents.contains("__aun_ram") {
            prep.prove_private_globals = false;
        } else {
            for (gid, g) in program.globals.iter().enumerate() {
                if aun_ir::finite::global_referenced_by_asm_idents(program, g, &ext_idents, pfx) {
                    prep.excluded_private_globals.push(gid as u32);
                }
            }
        }
    }
    let excluded_for_hook = prep.excluded_private_fns.clone();
    let mut prepared = aun_ir::pipeline::prepare_with_cost_model_and_hook(
        program,
        aun_ir::TargetArch::Z80,
        &prep,
        &crate::cost_model::Z80CostModel,
        |prog| {
            crate::loop_opt::optimize_z80_specific_mir(prog, is_release);
            if is_whole_program_bin
                && analysis::internalize_whole_program_pub_fns(prog, &excluded_for_hook)
            {
                let mut scfg = aun_ir::opt::OptConfig::for_target(prog.target.as_ref());
                scfg.excluded_private_fns = excluded_for_hook.clone();
                aun_ir::slice_params::split_slice_params(prog, &scfg);
            }
        },
    );
    if is_release {
        crate::loop_opt::lower_volatile_copies(prepared.as_program_mut());
    }
    Ok((prepared, ext_idents))
}

/// Computes `#[export_asm_layout]` equates for a relocatable `--format sdasz80` build.
pub fn collect_sdasz80_layout_equates(
    program: &IrProgram,
    opts: &CompileOptions,
) -> Result<Vec<(String, u16)>, String> {
    let (opt_prog, _) = prepare_z80_mir(program, opts, &[], false)?;
    let analysis = analysis::ProgramAnalysis::analyze(&opt_prog);
    let layout = uchiguri::allocate_uchiguri_with_analysis(&opt_prog, &analysis, opts.ram_base)?;
    Ok(collect_asm_layout_equates(
        &opt_prog,
        &layout,
        opts.symbol_prefix.as_deref(),
        false,
    ))
}

use crate::pipeline_overlay;
use crate::validate_fixed32_arithmetic;
use mem_report::overlay_overflow_message;

/// Compiles an `IrProgram` into relocatable SDASZ80 `.s` assembly for linking with `sdasz80`/`sdldz80`.
pub fn compile_z80_sdasz80(
    module_name: &str,
    program: &IrProgram,
    mut opts: CompileOptions,
) -> Result<(String, u16, stack_depth::StackAnalysis), String> {
    opts.relocatable_ram = true;
    let (opt_prog, _) = prepare_z80_mir(program, &opts, &[], false)?;
    let program = &opt_prog;
    let analysis = analysis::ProgramAnalysis::analyze(program);
    let layout = uchiguri::allocate_uchiguri_with_analysis(program, &analysis, opts.ram_base)?;
    let raw_asm = codegen::emit_z80_lir_with_analysis(program, &analysis, &layout, opts.clone())?;
    let fn_private_ranges = build_fn_private_ranges(program, &analysis, &layout);
    let fn_sb_ranges = build_fn_sb_ranges(&analysis, &layout);
    let no_bc_fns = analysis.no_bc_fns(program);
    let opt_asm = peephole::optimize_lir_full_with_goal(
        raw_asm,
        &fn_private_ranges,
        &fn_sb_ranges,
        &no_bc_fns,
        Some(&analysis.remat_info(program, &layout)),
        program.opt_goal == aun_ir::OptGoal::Size,
    );
    let res_protected = pipeline_overlay::external_smc_table_syms(program, &opt_asm);
    let opt_asm = peephole::collapse_smc_forwarding_stubs(opt_asm, program, &res_protected);
    let opt_asm = peephole::fold_identical_isr_clones(opt_asm, program, &layout, &HashSet::new());
    let di_leaf_fns = peephole::build_di_leaf_fns(program, &analysis, &opts);
    let opt_asm = peephole::promote_di_leaf_spills_to_exx(
        opt_asm,
        &di_leaf_fns,
        &fn_private_ranges,
        &fn_sb_ranges,
    );
    let opt_asm = peephole::expand_hot_ldir_to_ldi8(opt_asm, program, &analysis);
    let mut items = sdasz80::prepare_sdasz80_emission(opt_asm, program);
    let mut stack_items = items.clone();
    stack_depth::append_naked_stack_items(&mut stack_items, program, 0);
    codegen::append_resident_naked_lir_items(&mut items, program);
    let mut stack_analysis = sdasz80::analyze_stack(
        &stack_items,
        program,
        &layout,
        opts.symbol_prefix.as_deref(),
        &opts.stack_contract,
    );
    stack_analysis.check_fn_targets(program, None)?;
    if let Some(stack) = program.target.as_ref().and_then(|t| t.stacks.first()) {
        let budget = (stack.end as u16)
            .saturating_sub(stack.start as u16)
            .saturating_add(1);
        if stack_analysis.known_stack_bytes > budget {
            return Err(format!(
                "static stack depth {} bytes exceeds stack `{}` budget ({} bytes)",
                stack_analysis.known_stack_bytes, stack.name, budget
            ));
        }
    }
    let wcet_res = wcet::compute_relocatable_wcet(program, &items);
    wcet::verify_cycle_budgets(program, &wcet_res)?;
    let (sdas, ram_bytes) = sdasz80::emit_sdasz80_lir_with_size(
        module_name,
        &items,
        program,
        &layout,
        opts.symbol_prefix.as_deref(),
    );
    Ok((sdas, ram_bytes, stack_analysis))
}

use peephole::{build_fn_private_ranges, build_fn_sb_ranges};

pub fn compile_z80_with_options(
    program: &IrProgram,
    external_asm_sources: &[&str],
    opts: CompileOptions,
) -> Result<LinkOutput, String> {
    let ext_asms: Vec<ExternalAsm> = external_asm_sources
        .iter()
        .enumerate()
        .map(|(i, src)| ExternalAsm {
            name: format!("ext_{i}.s"),
            source: (*src).to_string(),
            owner_state: None,
            is_startup: false,
        })
        .collect();
    compile_z80_with_external_asms(program, &ext_asms, opts)
}

/// Compiles `program` with optional state-owned external `.s` modules, running
/// Call-graph LCA *Uchiguri* overlay partitioning and top-down multi-pass linking.
struct PipelineEnv<'a> {
    program: &'a IrProgram,
    external_asms: &'a [ExternalAsm],
    opts: &'a CompileOptions,
    analysis: analysis::ProgramAnalysis,
    implicit_global_externs: HashSet<String>,
    fn_aliases: HashMap<String, String>,
    rom_global_aliases: HashMap<String, String>,
    has_resident_main: bool,
    forbidden_calls: HashSet<String>,
    no_bc_fns: HashSet<String>,
    fn_sym_names: HashSet<String>,
    rom_sym_names: HashSet<String>,
    ext_idents: &'a HashSet<&'a str>,
    ovl_align: u16,
}

fn effective_fn_alias_for(
    f: &aun_ir::IrFunction,
    pfx: Option<&str>,
    ext_idents: &HashSet<&str>,
    implicit_global_externs: &HashSet<String>,
) -> Option<String> {
    if let Some(alias) = fn_export_alias(f, pfx) {
        return Some(alias);
    }
    if f.is_pub && pfx.is_none() {
        let sym = analysis::z80_sym(&f.name);
        if !sym.starts_with('_') {
            let c_alias = format!("_{sym}");
            if ext_idents.contains(c_alias.as_str()) && !implicit_global_externs.contains(&c_alias)
            {
                return Some(c_alias);
            }
        }
    }
    None
}

type ResidentAsmOut = (
    asm::AssemblyInput,
    asm::AsmOutput,
    Vec<String>,
    Vec<lir::LirItem>,
);

impl<'a> PipelineEnv<'a> {
    fn new(
        program: &'a IrProgram,
        external_asms: &'a [ExternalAsm],
        opts: &'a CompileOptions,
        ext_idents: &'a HashSet<&'a str>,
        plan: &overlay::OverlayPlan,
        ovl_align: u16,
    ) -> Self {
        let analysis = analysis::ProgramAnalysis::analyze(program);
        let mut implicit_global_externs: HashSet<String> = HashSet::new();
        for ext in &program.externs {
            implicit_global_externs.insert(ext.name.clone());
        }
        for g in &program.globals {
            if g.is_extern {
                implicit_global_externs.insert(g.name.clone());
            }
        }
        let pfx = opts.symbol_prefix.as_deref();
        let mut fn_aliases: HashMap<String, String> = HashMap::new();
        for f in &program.functions {
            if !f.is_test
                && !f.blocks.is_empty()
                && !plan.is_fn_in_overlay(f.id as usize)
                && let Some(alias) =
                    effective_fn_alias_for(f, pfx, ext_idents, &implicit_global_externs)
            {
                fn_aliases.insert(analysis::z80_sym(&f.name), alias);
            }
        }
        let mut rom_global_aliases: HashMap<String, String> = HashMap::new();
        for (gid, g) in program.globals.iter().enumerate() {
            if g.in_rom
                && !g.is_extern
                && plan.rom_global_owner.get(gid) == Some(&overlay::OverlayOwner::Resident)
                && let Some(alias) = global_export_alias(g, pfx)
            {
                rom_global_aliases.insert(g.name.clone(), alias);
            }
        }
        let has_resident_main = program.functions.iter().any(|f| {
            !f.is_test
                && !f.blocks.is_empty()
                && f.name == "main"
                && !plan.is_fn_in_overlay(f.id as usize)
        });
        let forbidden_calls = outliner::collect_stack_cleanup_extern_syms(program);
        let no_bc_fns = analysis.no_bc_fns(program);
        let fn_sym_names = program
            .functions
            .iter()
            .filter(|f| !f.is_test && !f.blocks.is_empty())
            .map(|f| analysis::z80_sym(&f.name))
            .collect();
        let rom_sym_names = program
            .globals
            .iter()
            .filter(|g| g.in_rom && !g.is_extern)
            .map(|g| g.name.clone())
            .collect();

        Self {
            program,
            external_asms,
            opts,
            analysis,
            implicit_global_externs,
            fn_aliases,
            rom_global_aliases,
            has_resident_main,
            forbidden_calls,
            no_bc_fns,
            fn_sym_names,
            rom_sym_names,
            ext_idents,
            ovl_align,
        }
    }

    fn effective_fn_alias(&self, f: &aun_ir::IrFunction) -> Option<String> {
        effective_fn_alias_for(
            f,
            self.opts.symbol_prefix.as_deref(),
            self.ext_idents,
            &self.implicit_global_externs,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn assemble_resident(
        &self,
        cur_plan: &overlay::OverlayPlan,
        cur_layout: &uchiguri::RamLayout,
        cur_opts: &CompileOptions,
        private_ranges: &HashMap<String, Vec<(u16, u16)>>,
        sb_ranges: &HashMap<String, (u16, u16)>,
        resolved_syms: &HashMap<String, u16>,
        resolved_spans: &[(u16, u16)],
        pass1: bool,
        skip_outliner: bool,
    ) -> Result<ResidentAsmOut, String> {
        let mut ram_global_aliases: Vec<(String, u16)> = Vec::new();
        for entry in &cur_layout.global_entries {
            if let Some(g) = self.program.globals.get(entry.global_id as usize)
                && !g.in_rom
                && let Some(alias) = global_export_alias(g, cur_opts.symbol_prefix.as_deref())
            {
                ram_global_aliases.push((alias, entry.addr));
            }
        }
        let raw_asm = codegen::emit_z80_lir_with_overlays(
            self.program,
            &self.analysis,
            cur_layout,
            cur_opts.clone(),
            cur_plan,
            resolved_syms,
            resolved_spans,
            pass1,
        )?;
        let opt_asm = peephole::optimize_lir_full_with_goal(
            raw_asm,
            private_ranges,
            sb_ranges,
            &self.no_bc_fns,
            Some(&self.analysis.remat_info(self.program, cur_layout)),
            self.program.opt_goal == aun_ir::OptGoal::Size,
        );
        let res_protected = pipeline_overlay::external_smc_table_syms(self.program, &opt_asm);
        let opt_asm =
            peephole::collapse_smc_forwarding_stubs(opt_asm, self.program, &res_protected);
        let opt_asm =
            peephole::fold_identical_isr_clones(opt_asm, self.program, cur_layout, &HashSet::new());
        let di_leaf_fns = peephole::build_di_leaf_fns(self.program, &self.analysis, cur_opts);
        let opt_asm = peephole::promote_di_leaf_spills_to_exx(
            opt_asm,
            &di_leaf_fns,
            private_ranges,
            sb_ranges,
        );
        let opt_asm = peephole::expand_hot_ldir_to_ldi8(opt_asm, self.program, &self.analysis);
        let (mut lir_items, mut lir_annots) = superopt::emission_parts(opt_asm);
        jumptable::compress_jump_tables_with_annots(
            self.program,
            &mut lir_items,
            "__aun_jt_",
            false,
            Some(&mut lir_annots),
        );
        if !skip_outliner {
            outliner::outline_lir_for_program(
                self.program,
                &mut lir_items,
                &self.forbidden_calls,
                "__aun_out_",
                Some(&mut lir_annots),
            );
            superopt::optimize_lir(&mut lir_items, &mut lir_annots);
            lir::relax_jp_to_jr(&mut lir_items);
        }

        let mut aliased_items = Vec::with_capacity(
            lir_items.len() + self.fn_aliases.len() + self.rom_global_aliases.len(),
        );
        for item in lir_items {
            if let lir::LirItem::Label(ref lbl) = item
                && let Some(alias) = self
                    .fn_aliases
                    .get(lbl)
                    .or_else(|| self.rom_global_aliases.get(lbl))
            {
                aliased_items.push(lir::LirItem::Label(alias.clone()));
            }
            aliased_items.push(item);
        }

        let mut assembly = asm::AssemblyInput::new();
        let mut resident_startups: Vec<(usize, &ExternalAsm)> = Vec::new();
        let mut resident_others: Vec<(usize, &ExternalAsm)> = Vec::new();
        for (ei, ext) in self.external_asms.iter().enumerate() {
            if cur_plan.ext_asm_owner.get(ei) == Some(&overlay::OverlayOwner::Resident) {
                if ext.is_startup || overlay::contains_header_area(&ext.source) {
                    resident_startups.push((ei, ext));
                } else {
                    resident_others.push((ei, ext));
                }
            }
        }
        let mut body_items = Vec::with_capacity(aliased_items.len());
        {
            let mut emitted_init_end = false;
            let mut emitted_equs: HashSet<String> = HashSet::new();
            for item in aliased_items {
                match item {
                    lir::LirItem::Org(addr) => {
                        if resident_startups.is_empty() {
                            assembly.push_item(lir::LirItem::Org(addr));
                        }
                    }
                    lir::LirItem::Equ(name, addr) => {
                        emitted_equs.insert(name.clone());
                        let is_ram = name == "__aun_ram";
                        assembly.push_item(lir::LirItem::Equ(name, addr));
                        if is_ram && !emitted_init_end {
                            emitted_equs.insert("__aun_init_ram_end".to_string());
                            assembly.push_item(lir::LirItem::Equ(
                                "__aun_init_ram_end".into(),
                                cur_layout.init_ram_end,
                            ));
                            emitted_init_end = true;
                        }
                    }
                    other => body_items.push(other),
                }
            }
            if !emitted_init_end {
                emitted_equs.insert("__aun_init_ram_end".to_string());
                assembly.push_item(lir::LirItem::Equ(
                    "__aun_init_ram_end".into(),
                    cur_layout.init_ram_end,
                ));
            }
            for (alias, addr) in &ram_global_aliases {
                if emitted_equs.insert(alias.clone()) {
                    assembly.push_item(lir::LirItem::Equ(alias.clone(), *addr));
                }
            }
            for (name, val) in collect_asm_layout_equates(
                self.program,
                cur_layout,
                cur_opts.symbol_prefix.as_deref(),
                true,
            ) {
                if emitted_equs.insert(name.clone()) {
                    assembly.push_item(lir::LirItem::Equ(name, val));
                }
            }
        }
        let mut startup = asm::AssemblyInput::new();
        let mut startup_stub_bytes: u16 = 0;
        if resident_startups.is_empty() {
            if cur_opts.no_startup {
                if !cur_layout.init_bytes.is_empty() {
                    return Err(
                        "startup = \"none\" cannot initialize non-zero static mut globals (zero-initialize or initialize at runtime)"
                            .to_string(),
                    );
                }
            } else if self.has_resident_main {
                let (stub, sz) = asm::build_default_startup_stub(self.program);
                startup.append(&stub);
                startup_stub_bytes = sz;
            }
        } else {
            for (ei, ext) in &resident_startups {
                let mut text = format!("\n; @aun:ext_begin {ei}\n{}", ext.source);
                if !text.ends_with('\n') {
                    text.push('\n');
                }
                text.push_str("; @aun:ext_end\n");
                startup.push_external_text(&text);
            }
        }
        let im2_plan = asm::build_im2_vector_table(
            self.program,
            cur_opts.code_origin,
            cur_opts.ram_base,
            cur_opts.symbol_prefix.as_deref(),
            startup_stub_bytes,
            cur_opts.no_startup,
        )?;
        let im2_setup = im2_plan.as_ref().map(|p| p.setup);
        if let Some(plan) = &im2_plan {
            if !plan.body_items.is_empty() {
                body_items.extend_from_slice(&plan.body_items);
            }
            if resident_startups.is_empty() && !plan.startup_items.is_empty() {
                startup.push_items(&plan.startup_items);
            }
        }
        let bss_mode = if !resident_others.is_empty() {
            asm::BssInitMode::DynamicCheck
        } else {
            match cur_layout.ram_end.saturating_sub(cur_layout.init_ram_end) {
                0 => asm::BssInitMode::None,
                1 => asm::BssInitMode::OneByte,
                _ => asm::BssInitMode::MultiBytes,
            }
        };
        assembly.append(&startup);
        let packed = if cur_opts.no_startup && resident_startups.is_empty() {
            packer::PackOutcome::default()
        } else {
            packer::pack_resident_sections_with_im2(
                cur_opts.code_origin,
                &startup,
                &body_items,
                &cur_layout.init_bytes,
                &resident_others,
                bss_mode,
                im2_setup,
            )
        };
        if let Some(tail) = packed.listing {
            assembly.append(&tail);
        } else {
            if !resident_startups.is_empty() {
                assembly.push_code_area();
            }
            assembly.push_items(&body_items);
            if !(cur_opts.no_startup && resident_startups.is_empty()) {
                assembly.append(&asm::startup_initializer_with_im2(
                    !cur_layout.init_bytes.is_empty(),
                    bss_mode,
                    im2_setup,
                ));
                if !cur_layout.init_bytes.is_empty() {
                    assembly.append(&asm::initializer_rom(&cur_layout.init_bytes));
                }
            }
            for (ei, ext) in &resident_others {
                let mut text = format!(
                    "\n        .area _CODE\n; @aun:ext_begin {ei}\n{}",
                    ext.source
                );
                if !text.ends_with('\n') {
                    text.push('\n');
                }
                text.push_str("; @aun:ext_end\n");
                assembly.push_external_text(&text);
            }
        }
        let mut resident_naked_text = String::new();
        codegen::append_resident_naked_asms(&mut resident_naked_text, self.program, cur_plan);
        if !resident_naked_text.is_empty() {
            assembly.push_external_text(&resident_naked_text);
        }
        let assembled = asm::assemble_input(
            &assembly,
            cur_opts.code_origin,
            cur_layout.ram_end,
            &self.implicit_global_externs,
        )?;
        let final_lir = assembly.generated_items().to_vec();
        Ok((assembly, assembled, packed.warnings, final_lir))
    }

    fn resolve_auto_ram_base(&self, plan: &overlay::OverlayPlan) -> Result<u16, String> {
        let primary_space = self.program.target.as_ref().and_then(|t| t.spaces.first());
        let (sp_start, sp_end) = primary_space
            .map(|s| (s.start as u16, s.end as u16))
            .unwrap_or((0x0000, 0xFFFF));
        let mut ram_ceiling: u32 = (sp_end as u32) + 1;
        if let Some(target) = &self.program.target {
            for st in &target.stacks {
                if (st.start as u16) >= sp_start && (st.start as u16) <= sp_end {
                    ram_ceiling = ram_ceiling.min(st.start);
                }
            }
            for bg in &target.bank_groups {
                if bg.start > sp_start && bg.start <= sp_end && bg.end >= sp_end {
                    ram_ceiling = ram_ceiling.min(bg.start as u32);
                }
            }
        }
        let max_global_align: u16 = self
            .program
            .globals
            .iter()
            .filter(|g| !g.in_rom && !g.is_extern && g.fixed_addr.is_none() && g.space.is_none())
            .map(|g| g.align.max(1))
            .max()
            .unwrap_or(1);
        let align_down = |addr: u16| -> u16 {
            let a = max_global_align.max(1);
            addr & !(a - 1)
        };
        let probe_base = (align_up_usize(sp_start as usize, max_global_align)
            .min(ram_ceiling.saturating_sub(1) as usize)
            .min(0xFFFF)) as u16;
        let probe_layout = uchiguri::allocate_uchiguri_with_overlay_plan(
            self.program,
            &self.analysis,
            probe_base,
            Some(plan),
        )?;
        let probe_priv = build_fn_private_ranges(self.program, &self.analysis, &probe_layout);
        let probe_sb = build_fn_sb_ranges(&self.analysis, &probe_layout);
        let probe_opts = CompileOptions {
            ram_base: probe_base,
            ..self.opts.clone()
        };
        let empty_syms = HashMap::new();
        let (_, probe_assembled, _, _) = self.assemble_resident(
            plan,
            &probe_layout,
            &probe_opts,
            &probe_priv,
            &probe_sb,
            &empty_syms,
            &[],
            true,
            true,
        )?;
        let ext_ram_bytes = probe_assembled.ram_end.saturating_sub(probe_layout.ram_end) as u32;
        let uchiguri_bytes = probe_layout.ram_end.saturating_sub(probe_layout.ram_base) as u32;
        let total_ram = uchiguri_bytes + ext_ram_bytes;
        if total_ram > ram_ceiling || ram_ceiling - total_ram < sp_start as u32 {
            return Err(format!(
                "auto ram_base placement failed: RAM ({total_ram} bytes) does not fit in 0x{sp_start:04X}..0x{:04X}",
                ram_ceiling.saturating_sub(1)
            ));
        }
        let mut candidate = align_down(ram_ceiling.saturating_sub(total_ram).min(0xFFFF) as u16);
        if total_ram > 0 {
            for _ in 0..3 {
                if (candidate as u32) < (sp_start as u32) {
                    return Err(format!(
                        "auto ram_base placement failed: RAM exceeds lower space bound 0x{sp_start:04X}"
                    ));
                }
                let cand_layout = uchiguri::allocate_uchiguri_with_overlay_plan(
                    self.program,
                    &self.analysis,
                    candidate,
                    Some(plan),
                )?;
                let cand_end_excl = (cand_layout.ram_end as u32) + ext_ram_bytes;
                if cand_end_excl <= ram_ceiling {
                    break;
                }
                let overshoot = (cand_end_excl - ram_ceiling) as u16;
                candidate = align_down(candidate.saturating_sub(overshoot.max(1)));
            }
        }
        Ok(candidate)
    }
}

pub fn compile_z80_with_external_asms(
    program: &IrProgram,
    external_asms: &[ExternalAsm],
    mut opts: CompileOptions,
) -> Result<LinkOutput, String> {
    if opts.overlay_load_align != 0 && !opts.overlay_load_align.is_power_of_two() {
        return Err(format!(
            "invalid overlay_load_align `{}` (must be a power of two)",
            opts.overlay_load_align
        ));
    }
    let ovl_align = opts.overlay_load_align.max(1);
    let (opt_prog, ext_idents) = prepare_z80_mir(program, &opts, external_asms, true)?;
    let program = &opt_prog;

    let mut plan = overlay::partition_program(program, external_asms)?;
    if opts.auto_ram_base {
        let probe_env =
            PipelineEnv::new(program, external_asms, &opts, &ext_idents, &plan, ovl_align);
        opts.ram_base = probe_env.resolve_auto_ram_base(&plan)?;
    }
    let env = PipelineEnv::new(program, external_asms, &opts, &ext_idents, &plan, ovl_align);
    let layout = uchiguri::allocate_uchiguri_with_overlay_plan(
        program,
        &env.analysis,
        opts.ram_base,
        Some(&plan),
    )?;
    let fn_private_ranges = build_fn_private_ranges(program, &env.analysis, &layout);
    let fn_sb_ranges = build_fn_sb_ranges(&env.analysis, &layout);

    // Pass 1: assemble Resident (emitting unique placeholders for unresolved overlay calls)
    let empty_syms = HashMap::new();
    let (mut full_asm, mut assembled, mut layout_warnings, mut resident_lir) = env
        .assemble_resident(
            &plan,
            &layout,
            &opts,
            &fn_private_ranges,
            &fn_sb_ranges,
            &empty_syms,
            &[],
            true,
            false,
        )?;
    let OverlayLinkResult {
        overlays,
        blob_lir,
        blob_inputs,
        overlay_report_entries,
    } = if !plan.blobs.is_empty() {
        link_overlays(
            &env,
            &mut plan,
            &layout,
            &fn_private_ranges,
            &fn_sb_ranges,
            &mut full_asm,
            &mut assembled,
            &mut layout_warnings,
            &mut resident_lir,
        )?
    } else {
        OverlayLinkResult::default()
    };

    let fn_tstates = pipeline_overlay::compute_resident_fn_tstates(program, &plan, &assembled);
    let mut stack_analysis = pipeline_overlay::analyze_program_stack(
        program,
        external_asms,
        &plan,
        &overlays,
        &opts,
        resident_lir,
        blob_lir,
        &mut layout_warnings,
    );
    stack_analysis.check_fn_targets(program, Some(&mut layout_warnings))?;
    let max_stack_bytes = stack_analysis.max_stack_bytes;
    let mut fn_frames = layout.fn_frames.clone();
    for frame in &mut fn_frames {
        frame.stack_depth = stack_analysis
            .function_bounds
            .get(&analysis::z80_sym(&frame.name))
            .copied();
    }
    let ram_top = mem_report::build_ram_top(&layout.global_entries, 8);
    let stack_budget = program
        .target
        .as_ref()
        .and_then(|t| t.stacks.first())
        .map(|s| {
            (
                s.name.clone(),
                (s.end as u16)
                    .saturating_sub(s.start as u16)
                    .saturating_add(1),
            )
        });

    let wcet_res = wcet::compute_wcet_from_inputs(
        program,
        &full_asm,
        &assembled.symbols,
        &overlays,
        &blob_inputs,
    );
    wcet::verify_cycle_budgets(program, &wcet_res)?;

    let mut budget_errors: Vec<String> = Vec::new();
    let (final_ram_end, ram_bytes) = verify_memory_budgets(
        program,
        &layout,
        &assembled,
        &stack_analysis,
        &overlay_report_entries,
        ovl_align,
        &opts,
        max_stack_bytes,
        &ram_top,
        &mut budget_errors,
    )?;

    let resident_all = mem_report::compute_region_top_symbols(
        assembled.origin,
        assembled.bytes.len(),
        &assembled.code_symbols,
        &env.fn_sym_names,
        &env.rom_sym_names,
        &assembled.alignment_pads,
        usize::MAX,
    );
    let resident_top: Vec<SymbolSizeEntry> = resident_all.iter().take(10).cloned().collect();
    let res_sizes: HashMap<String, usize> = resident_all
        .iter()
        .map(|e| (e.name.clone(), e.bytes))
        .collect();
    let lca_promoted_resident =
        mem_report::build_lca_promoted_resident(program, &plan, &res_sizes, 10);
    let opt_goal_candidates =
        mem_report::build_opt_goal_candidates(program, &resident_all, &overlay_report_entries);
    let memory_report = MemoryReport {
        code_origin: assembled.origin,
        resident_bytes: assembled.bytes.len(),
        resident_top,
        resident_all,
        lca_promoted_resident,
        overlays: overlay_report_entries,
        opt_goal_candidates,
        ram_base: layout.ram_base,
        ram_bytes: ram_bytes as usize,
        ram_top,
        max_stack_bytes,
        stack_analysis: stack_analysis.clone(),
        stack_budget,
        budget_errors,
        layout_warnings,
    };

    pipeline_overlay::verify_pinned_entry(program, external_asms, &assembled)?;

    let mut linked_img = aun_link::LinkedImage::new(aun_link::Arch::Z80);
    linked_img.entry = Some(assembled.origin as u32);
    linked_img.sections.push(aun_link::PlacedSection {
        name: ".text".to_string(),
        kind: aun_link::SectionKind::ProgBits,
        space: Some("MainRam".to_string()),
        bank: None,
        overlay: None,
        vma: assembled.origin as u32,
        lma: assembled.origin as u32,
        align: 1,
        data: assembled.bytes.clone(),
        nobits_size: 0,
    });
    for ovl in &overlays {
        linked_img.sections.push(aun_link::PlacedSection {
            name: format!(".ovl.{}", ovl.state_name),
            kind: aun_link::SectionKind::ProgBits,
            space: Some(ovl.space_name.clone()),
            bank: None,
            overlay: Some(ovl.state_name.clone()),
            vma: ovl.origin as u32,
            lma: ovl.origin as u32,
            align: 1,
            data: ovl.bin.clone(),
            nobits_size: 0,
        });
    }
    for (name, &addr) in &assembled.symbols {
        linked_img.symbols.insert(name.clone(), addr as u32);
    }
    let elf_bytes = aun_link::write_exec_elf(&linked_img);

    Ok(LinkOutput {
        resident_bin: assembled.bytes,
        elf_bytes,
        overlays,
        asm_listing: full_asm.listing().to_string(),
        symbols: assembled.symbols,
        code_origin: assembled.origin,
        ram_base: layout.ram_base,
        overlay_base: layout.overlay_base,
        ram_end: final_ram_end,
        ram_bytes,
        max_stack_bytes,
        stack_analysis,
        total_tstates: assembled.total_tstates,
        fn_tstates,
        fn_wcet_tstates: wcet_res.fn_wcet_tstates,
        globals: layout.global_entries.clone(),
        fn_frames,
        asm_layout_equates: collect_asm_layout_equates(
            program,
            &layout,
            opts.symbol_prefix.as_deref(),
            true,
        ),
        memory_report,
    })
}

#[derive(Default)]
struct OverlayLinkResult {
    overlays: Vec<OverlayOutput>,
    blob_lir: HashMap<usize, Vec<lir::LirItem>>,
    blob_inputs: HashMap<usize, asm::AssemblyInput>,
    overlay_report_entries: Vec<OverlayBudgetEntry>,
}

#[allow(clippy::too_many_arguments)]
fn link_overlays(
    env: &PipelineEnv<'_>,
    plan: &mut overlay::OverlayPlan,
    layout: &uchiguri::RamLayout,
    fn_private_ranges: &HashMap<String, Vec<(u16, u16)>>,
    fn_sb_ranges: &HashMap<String, (u16, u16)>,
    full_asm: &mut asm::AssemblyInput,
    assembled: &mut asm::AsmOutput,
    layout_warnings: &mut Vec<String>,
    resident_lir: &mut Vec<lir::LirItem>,
) -> Result<OverlayLinkResult, String> {
    let program = env.program;
    let external_asms = env.external_asms;
    let opts = env.opts;
    let analysis = &env.analysis;
    let implicit_global_externs = &env.implicit_global_externs;
    let effective_fn_alias = |f: &aun_ir::IrFunction| env.effective_fn_alias(f);
    let forbidden_calls = &env.forbidden_calls;
    let no_bc_fns = &env.no_bc_fns;
    let fn_sym_names = &env.fn_sym_names;
    let rom_sym_names = &env.rom_sym_names;
    let ovl_align = env.ovl_align;
    let build_resident = |cur_plan: &overlay::OverlayPlan,
                          resolved_syms: &HashMap<String, u16>,
                          resolved_spans: &[(u16, u16)],
                          pass1: bool|
     -> Result<ResidentAsmOut, String> {
        env.assemble_resident(
            cur_plan,
            layout,
            opts,
            fn_private_ranges,
            fn_sb_ranges,
            resolved_syms,
            resolved_spans,
            pass1,
            false,
        )
    };
    let mut overlays = Vec::new();
    let mut blob_lir: HashMap<usize, Vec<lir::LirItem>> = HashMap::new();
    let mut blob_inputs: HashMap<usize, asm::AssemblyInput> = HashMap::new();
    let mut overlay_report_entries: Vec<OverlayBudgetEntry> = Vec::new();

    {
        let is_internal_lir_sym =
            |name: &str| name.starts_with("__aun_out_") || name.starts_with("__aun_jt_");
        // A function with a separate static-`IX` entry also exports `{sym}__ix`, which callers
        // in a sibling blob of the same state may call before that blob is assembled.
        let has_ix_entry_label = |fid: usize| {
            let fa = &analysis.fns[fid];
            fa.uses_ix_static_fast_entry(opts.check_bounds)
                && !fa.uses_ix_static_only_fast(opts.check_bounds)
        };
        let primary_space_name = program
            .target
            .as_ref()
            .and_then(|t| t.spaces.first().map(|s| s.name.clone()))
            .unwrap_or_else(|| "MainRam".to_string());
        // High-water mark of globals in `space_name` that may be simultaneously live with
        // state `(mid, sid)`: excludes mutually exclusive sibling/cousin states of the same
        // machine, while keeping top-level globals, other (orthogonal) machines' state buffers,
        // and ancestor/self/descendant state buffers of `(mid, sid)` (#152).
        let space_global_hwm_for_state = |space_name: &str, mid: u32, sid: u8| -> Option<u16> {
            let mdef = &program.machines[mid as usize];
            let sid_ancestors = mdef.ancestors(sid);
            let mut hwm: Option<u16> = None;
            for g in &layout.global_entries {
                if g.space.as_deref() != Some(space_name) {
                    continue;
                }
                let live_together = match program.globals[g.global_id as usize].owner_state {
                    None => true,
                    Some((gm, _)) if gm != mid => true,
                    Some((_, gs)) => {
                        sid_ancestors.contains(&gs) || mdef.ancestors(gs).contains(&sid)
                    }
                };
                if !live_together {
                    continue;
                }
                let end = g.addr.wrapping_add(g.size);
                hwm = Some(hwm.map_or(end, |cur| cur.max(end)));
            }
            hwm
        };

        let space_bounds = |space_name: &str| -> (u16, u16) {
            if let Some(target) = &program.target {
                if let Some(sp) = target.spaces.iter().find(|s| s.name == space_name) {
                    return (sp.start as u16, sp.end as u16);
                }
                for bg in &target.bank_groups {
                    if let Some(bk) = bg.banks.iter().find(|b| b.name == space_name) {
                        return (bk.start, bk.end);
                    }
                }
            }
            (0x0000, 0xFFFF)
        };

        let mut res_end = assembled.origin.wrapping_add(assembled.bytes.len() as u16);

        // Automatic bank-safe bin-packing for multi-space `#[swap_boundary(Space1, Space2, ...)]` states (#69, #132).
        // Preserve the unpruned plan so we can re-run spilling if Resident grows between Pass 1 and
        // final layout (or if probe-vs-real size deltas cause a primary blob to overflow).
        let has_multi_space = plan.state_blob_indices.values().any(|v| v.len() >= 2);
        let base_plan = if has_multi_space {
            Some(plan.clone())
        } else {
            None
        };
        type BlobSig = (u32, u8, String, Vec<usize>, Vec<usize>);
        let plan_assignment_sig = |p: &overlay::OverlayPlan| -> Vec<BlobSig> {
            p.blobs
                .iter()
                .map(|b| {
                    (
                        b.machine_id,
                        b.state_id,
                        b.space_name.clone(),
                        b.fn_ids.clone(),
                        b.rom_global_ids.clone(),
                    )
                })
                .collect()
        };

        let calc_space_window = |space_name: &str,
                                 mid: u32,
                                 sid: u8,
                                 origin_hint: Option<(u16, u16)>,
                                 anc_end: Option<u16>,
                                 cur_res_end: u16|
         -> (u16, u16) {
            if let Some((s, e)) = origin_hint {
                return (s, e);
            }
            let (sp_start, sp_end) = space_bounds(space_name);
            let origin = if let Some(ae) = anc_end {
                ae
            } else if space_name == primary_space_name {
                cur_res_end
            } else {
                sp_start.max(space_global_hwm_for_state(space_name, mid, sid).unwrap_or(sp_start))
            };
            let mut budget_end = sp_end;
            let ram_floor = if space_name == primary_space_name {
                layout
                    .boundary_ram_regions
                    .get(&(mid, sid))
                    .map(|&(b_base, _)| b_base)
                    .unwrap_or(layout.ram_base)
            } else {
                layout.ram_base
            };
            if ram_floor >= origin && ram_floor <= sp_end {
                budget_end = budget_end.min(ram_floor.saturating_sub(1));
            }
            if let Some(target) = &program.target {
                for st in &target.stacks {
                    if (st.start as u16) >= origin && (st.start as u16) <= sp_end {
                        budget_end = budget_end.min((st.start as u16).saturating_sub(1));
                    }
                }
                for bg in &target.bank_groups {
                    let is_bank_of_bg = bg.banks.iter().any(|b| b.name == space_name);
                    if !is_bank_of_bg && bg.start >= origin && bg.start <= sp_end {
                        budget_end = budget_end.min(bg.start.saturating_sub(1));
                    }
                }
            }
            (origin, budget_end)
        };

        let collect_ext_asm_syms = |ext_idx: usize| -> Vec<String> {
            let mut syms = Vec::new();
            if let Some(ext) = external_asms.get(ext_idx) {
                for raw in ext.source.lines() {
                    let code = raw.split(';').next().unwrap_or("").trim();
                    if code.is_empty() {
                        continue;
                    }
                    let lower = code.to_ascii_lowercase();
                    if let Some(rest) = lower
                        .strip_prefix(".globl")
                        .or_else(|| lower.strip_prefix(".global"))
                        && rest.starts_with(char::is_whitespace)
                    {
                        let orig = &code[code.len() - rest.len()..];
                        for s in orig.split(',') {
                            let s = s.trim();
                            if !s.is_empty() {
                                syms.push(s.to_string());
                            }
                        }
                        continue;
                    }
                    if let Some(colon) = code.find(':') {
                        let lbl = code[..colon].trim();
                        if !lbl.is_empty()
                            && !lbl.ends_with('$')
                            && lbl.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
                            && !lbl.as_bytes()[0].is_ascii_digit()
                        {
                            syms.push(lbl.to_string());
                        }
                    }
                }
            }
            syms
        };

        let remat_info = analysis.remat_info(program, layout);
        let blob_synth_cache =
            aun_ir::blob_synth::BlobSynthCache::with_disk_dir(opts.disk_cache_dir.clone());
        let ovl_compile_env = pipeline_overlay::OverlayCompileEnv {
            program,
            analysis,
            layout,
            opts,
            fn_private_ranges,
            fn_sb_ranges,
            no_bc_fns,
            forbidden_calls,
            external_asms,
            implicit_global_externs,
            remat_info: &remat_info,
            synth_cache: &blob_synth_cache,
        };

        let probe_blob = |cur_plan: &overlay::OverlayPlan,
                          bi: usize,
                          origin: u16,
                          res_syms: &HashMap<String, u16>,
                          res_outliners: &[outliner::ExternalOutliner]|
         -> Result<(usize, HashMap<String, u16>), String> {
            let blob = &cur_plan.blobs[bi];
            let vis = pipeline_overlay::build_probe_visible_syms(
                program,
                cur_plan,
                bi,
                res_syms,
                res_outliners,
                is_internal_lir_sym,
                has_ix_entry_label,
                &effective_fn_alias,
                collect_ext_asm_syms,
            );
            let compiled = pipeline_overlay::compile_overlay_blob(
                &ovl_compile_env,
                cur_plan,
                blob,
                origin,
                &vis,
                res_outliners,
                &effective_fn_alias,
                "z80::probe_blob",
                false,
            )?;
            Ok((
                compiled.assembled.bytes.len(),
                compiled.assembled.code_symbols,
            ))
        };

        type MultiSpaceSpillResult = (
            overlay::OverlayPlan,
            HashMap<(u32, u8), usize>,
            HashMap<(u32, u8), String>,
            HashMap<(u32, u8), Vec<mem_report::OverlaySpillDecision>>,
        );
        let run_multi_space_spill = |cur_res_end: u16,
                                     cur_res_syms: &HashMap<String, u16>,
                                     cur_res_outliners: &[outliner::ExternalOutliner],
                                     extra_margins: &HashMap<(u32, u8), usize>|
         -> Result<MultiSpaceSpillResult, String> {
            let mut cur_plan = base_plan
                .as_ref()
                .expect("run_multi_space_spill requires base_plan")
                .clone();
            let mut probe_spans: Vec<(u16, u16)> = vec![(0, 0); cur_plan.blobs.len()];
            let mut probed_primary_sizes: HashMap<(u32, u8), usize> = HashMap::new();
            let mut skipped_spill_notes: HashMap<(u32, u8), String> = HashMap::new();
            let mut spill_decisions_map: HashMap<(u32, u8), Vec<mem_report::OverlaySpillDecision>> =
                HashMap::new();
            let multi_states: Vec<(u32, u8)> = {
                let mut keys: Vec<(u32, u8)> = Vec::new();
                for blob in &cur_plan.blobs {
                    let k = (blob.machine_id, blob.state_id);
                    if !keys.contains(&k) {
                        keys.push(k);
                    }
                }
                keys
            };

            let primary_bis: Vec<usize> = multi_states
                .iter()
                .map(|&(mid, sid)| cur_plan.blobs_for_state(mid, sid)[0])
                .collect();
            pipeline_overlay::prewarm_overlay_blobs(
                &ovl_compile_env,
                &cur_plan,
                &primary_bis,
                cur_res_syms,
                cur_res_outliners,
                &effective_fn_alias,
            )?;

            for (mid, sid) in multi_states {
                let state_blobs: Vec<usize> = cur_plan.blobs_for_state(mid, sid).to_vec();
                let primary_bi = state_blobs[0];
                let mdef = &program.machines[mid as usize];
                let anc_end_for = |sp_name: &str| -> Option<u16> {
                    mdef.ancestors(sid)
                        .into_iter()
                        .rev()
                        .skip(1)
                        .flat_map(|aid| cur_plan.blobs_for_state(mid, aid).iter().copied())
                        .find(|&abi| cur_plan.blobs[abi].space_name == sp_name)
                        .map(|abi| {
                            let (ao, al) = probe_spans[abi];
                            // #830: pack child overlay directly after parent payload (on_swap loads
                            // ancestors top-down, so child overwrites any trailing parent sector pad).
                            ao.wrapping_add(al)
                        })
                };
                let (p_orig, p_end) = calc_space_window(
                    &cur_plan.blobs[primary_bi].space_name,
                    mid,
                    sid,
                    cur_plan.blobs[primary_bi].origin_hint,
                    anc_end_for(&cur_plan.blobs[primary_bi].space_name),
                    cur_res_end,
                );
                let p_budget = if p_orig > p_end {
                    0
                } else {
                    p_end.saturating_sub(p_orig) as usize + 1
                };
                let unreserved_max_p_raw = if ovl_align <= 1 {
                    p_budget
                } else {
                    let a = ovl_align as usize;
                    (p_budget / a) * a
                };
                let effective_p_budget = p_budget.saturating_sub(opts.overlay_main_reserve);
                let base_max_p_raw = if ovl_align <= 1 {
                    effective_p_budget
                } else {
                    let a = ovl_align as usize;
                    (effective_p_budget / a) * a
                };
                let margin = extra_margins.get(&(mid, sid)).copied().unwrap_or(0);
                let max_p_raw = base_max_p_raw.saturating_sub(margin);

                let (mut cur_p_size, p_syms) = probe_blob(
                    &cur_plan,
                    primary_bi,
                    p_orig,
                    cur_res_syms,
                    cur_res_outliners,
                )?;

                if state_blobs.len() >= 2 && (p_orig > p_end || cur_p_size > max_p_raw) {
                    let sym_sizes = mem_report::compute_symbol_size_map(
                        p_orig,
                        cur_p_size,
                        &p_syms,
                        fn_sym_names,
                        rom_sym_names,
                        &[],
                    );
                    #[derive(Clone, Copy)]
                    enum SpillItem {
                        Fn(usize),
                        Rom(usize),
                    }
                    let mut cands: Vec<(SpillItem, usize)> = Vec::new();
                    for &fid in &cur_plan.blobs[primary_bi].fn_ids {
                        if overlay::is_fn_spillable_to_secondary_space(program, fid) {
                            let sz = sym_sizes
                                .get(&analysis::z80_sym(&program.functions[fid].name))
                                .copied()
                                .unwrap_or(0);
                            if sz > 0 {
                                cands.push((SpillItem::Fn(fid), sz));
                            }
                        }
                    }
                    for &gid in &cur_plan.blobs[primary_bi].rom_global_ids {
                        if overlay::is_rom_spillable_to_secondary_space(program, gid) {
                            let sz = sym_sizes
                                .get(&program.globals[gid].name)
                                .copied()
                                .unwrap_or(0);
                            if sz > 0 {
                                cands.push((SpillItem::Rom(gid), sz));
                            }
                        }
                    }
                    cands.sort_by(|a, b| b.1.cmp(&a.1));

                    let mut sec_budgets: Vec<(usize, u16, usize, usize)> = Vec::new();
                    for &sbi in &state_blobs[1..] {
                        let (so, se) = calc_space_window(
                            &cur_plan.blobs[sbi].space_name,
                            mid,
                            sid,
                            cur_plan.blobs[sbi].origin_hint,
                            anc_end_for(&cur_plan.blobs[sbi].space_name),
                            cur_res_end,
                        );
                        let sb = if so > se {
                            0
                        } else {
                            se.saturating_sub(so) as usize + 1
                        };
                        sec_budgets.push((sbi, so, 0usize, sb));
                    }

                    let mut est_p = cur_p_size;
                    let mut cand_used = vec![false; cands.len()];
                    let move_item = |plan: &mut overlay::OverlayPlan,
                                     from_bi: usize,
                                     to_bi: usize,
                                     item: SpillItem| {
                        match item {
                            SpillItem::Fn(fid) => {
                                plan.blobs[from_bi].fn_ids.retain(|&x| x != fid);
                                plan.blobs[to_bi].fn_ids.push(fid);
                            }
                            SpillItem::Rom(gid) => {
                                plan.blobs[from_bi].rom_global_ids.retain(|&x| x != gid);
                                plan.blobs[to_bi].rom_global_ids.push(gid);
                            }
                        }
                    };

                    // Pick a candidate for `overflow`: prefer the smallest unused candidate with
                    // `sz >= overflow` (best-fit) so small overflows do not overspill secondary
                    // spaces; fall back to the largest unused candidate with `sz < overflow`.
                    // Every tentative move is verified with `probe_blob` on the secondary blob
                    // (accounting for per-blob SMC tables, outliner helpers, and jump tables)
                    // and rolled back if the real aligned secondary size exceeds its budget.
                    // Share the failed-probe budget across the initial and
                    // refinement passes. Successful placements remain unlimited.
                    let mut failures = 0;
                    let mut skipped_note: Option<String> = None;
                    let mut state_decisions: Vec<mem_report::OverlaySpillDecision> = Vec::new();
                    let p_space_label = cur_plan.blobs[primary_bi]
                        .slot_name
                        .clone()
                        .unwrap_or_else(|| cur_plan.blobs[primary_bi].space_name.clone());
                    let mut try_spill_one = |plan: &mut overlay::OverlayPlan,
                                             sec_budgets: &mut Vec<(usize, u16, usize, usize)>,
                                             cand_used: &mut [bool],
                                             cur_est: usize,
                                             overflow: usize|
                     -> Result<Option<usize>, String> {
                        let sec_avail: usize = sec_budgets
                            .iter()
                            .map(|&(_, _, used, lim)| lim.saturating_sub(used))
                            .sum();
                        if !opts.max_pack_effort
                            && !opts.allow_budget_overflow
                            && overflow > sec_avail
                        {
                            let secs: Vec<(&str, usize)> = sec_budgets
                                .iter()
                                .map(|&(sbi, _, used, lim)| {
                                    (
                                        plan.blobs[sbi].space_name.as_str(),
                                        lim.saturating_sub(used),
                                    )
                                })
                                .collect();
                            skipped_note =
                                Some(mem_report::format_skipped_spill_note(&secs, overflow));
                            return Ok(None);
                        }
                        // `cands` is sorted descending by size:
                        // 1) indices with `sz >= overflow` in ascending size order (reverse scan)
                        // 2) indices with `sz < overflow` in descending size order (forward scan)
                        let mut order: Vec<usize> = Vec::with_capacity(cands.len());
                        for (ci, &(_, sz)) in cands.iter().enumerate().rev() {
                            if !cand_used[ci] && sz >= overflow {
                                order.push(ci);
                            }
                        }
                        for (ci, &(_, sz)) in cands.iter().enumerate() {
                            if !cand_used[ci] && sz < overflow {
                                order.push(ci);
                            }
                        }
                        for ci in order {
                            let (item, sz) = cands[ci];
                            for slot in sec_budgets.iter_mut() {
                                let (sbi, so, used, lim) = *slot;
                                if align_up_usize(used + sz, ovl_align) > lim {
                                    continue;
                                }
                                if !opts.max_pack_effort && failures >= 2 {
                                    return Ok(None);
                                }
                                move_item(plan, primary_bi, sbi, item);
                                let (actual_sec_size, _) =
                                    probe_blob(plan, sbi, so, cur_res_syms, cur_res_outliners)?;
                                if align_up_usize(actual_sec_size, ovl_align) <= lim {
                                    slot.2 = actual_sec_size;
                                    cand_used[ci] = true;
                                    let (kind, symbol) = match item {
                                        SpillItem::Fn(fid) => {
                                            ("fn", analysis::z80_sym(&program.functions[fid].name))
                                        }
                                        SpillItem::Rom(gid) => {
                                            ("rodata", program.globals[gid].name.clone())
                                        }
                                    };
                                    let dst_space = plan.blobs[sbi]
                                        .slot_name
                                        .clone()
                                        .unwrap_or_else(|| plan.blobs[sbi].space_name.clone());
                                    let reason = if p_orig > p_end {
                                        "primary window exhausted".to_string()
                                    } else if cur_est > unreserved_max_p_raw {
                                        format!(
                                            "primary overflow (needed {} B)",
                                            cur_est.saturating_sub(unreserved_max_p_raw)
                                        )
                                    } else {
                                        format!(
                                            "main reserve {} B (needed {} B)",
                                            opts.overlay_main_reserve, overflow
                                        )
                                    };
                                    state_decisions.push(mem_report::OverlaySpillDecision {
                                        symbol,
                                        kind,
                                        bytes: sz,
                                        source: p_space_label.clone(),
                                        destination: dst_space,
                                        reason,
                                    });
                                    return Ok(Some(sz));
                                }
                                // Real assembled secondary blob (including SMC tables / outliner glue)
                                // exceeded `lim`: roll back and try the next secondary space / candidate.
                                failures += 1;
                                move_item(plan, sbi, primary_bi, item);
                            }
                        }
                        Ok(None)
                    };

                    // Initial spill pass until estimated primary fits within `max_p_raw`.
                    while est_p > max_p_raw || p_orig > p_end {
                        let overflow = if p_orig > p_end {
                            est_p
                        } else {
                            est_p.saturating_sub(max_p_raw)
                        };
                        let Some(moved_sz) = try_spill_one(
                            &mut cur_plan,
                            &mut sec_budgets,
                            &mut cand_used,
                            est_p,
                            overflow,
                        )?
                        else {
                            break;
                        };
                        est_p = est_p.saturating_sub(moved_sz);
                        if est_p == 0 {
                            break;
                        }
                    }

                    // Refine using exact re-probed primary size (accounts for LIR/outliner delta).
                    let refine_limit = cands.len().clamp(4, 16);
                    for _ in 0..refine_limit {
                        let (new_p_size, _) = probe_blob(
                            &cur_plan,
                            primary_bi,
                            p_orig,
                            cur_res_syms,
                            cur_res_outliners,
                        )?;
                        cur_p_size = new_p_size;
                        if p_orig <= p_end && cur_p_size <= max_p_raw {
                            break;
                        }
                        let overflow = if p_orig > p_end {
                            cur_p_size
                        } else {
                            cur_p_size.saturating_sub(max_p_raw)
                        };
                        if try_spill_one(
                            &mut cur_plan,
                            &mut sec_budgets,
                            &mut cand_used,
                            cur_p_size,
                            overflow,
                        )?
                        .is_none()
                        {
                            break;
                        }
                    }

                    for &(sbi, so, used, _) in &sec_budgets {
                        if used > 0 {
                            probe_spans[sbi] = (so, used as u16);
                        }
                    }
                    if let Some(note) = skipped_note {
                        skipped_spill_notes.insert((mid, sid), note);
                    }
                    if !state_decisions.is_empty() {
                        spill_decisions_map.insert((mid, sid), state_decisions);
                    }
                }
                probe_spans[primary_bi] = (p_orig, cur_p_size as u16);
                probed_primary_sizes.insert((mid, sid), cur_p_size);
            }

            cur_plan.prune_empty_secondary_blobs();
            Ok((
                cur_plan,
                probed_primary_sizes,
                skipped_spill_notes,
                spill_decisions_map,
            ))
        };

        let mut extra_margins: HashMap<(u32, u8), usize> = HashMap::new();
        let mut last_spill_res_end: Option<u16> = None;
        let mut last_probed_primary_sizes: HashMap<(u32, u8), usize> = HashMap::new();
        let mut skipped_spill_notes: HashMap<(u32, u8), String> = HashMap::new();
        let mut spill_decisions_map: HashMap<(u32, u8), Vec<mem_report::OverlaySpillDecision>> =
            HashMap::new();
        let mut res_outliners =
            outliner::extract_outliner_catalog(resident_lir, "__aun_out_", forbidden_calls);
        if has_multi_space {
            let (spilled_plan, probed_sizes, skipped_notes, decisions) =
                run_multi_space_spill(res_end, &assembled.symbols, &res_outliners, &extra_margins)?;
            *plan = spilled_plan;
            last_spill_res_end = Some(res_end);
            last_probed_primary_sizes = probed_sizes;
            skipped_spill_notes = skipped_notes;
            spill_decisions_map = decisions;
        }

        let max_iters = 4;
        let max_spill_retries = if opts.max_pack_effort { 4 } else { 1 };
        let mut spill_retries = 0usize;
        let mut iter = 0usize;
        let mut has_multi_space_state = plan.state_blob_indices.values().any(|v| v.len() > 1);
        let mut prev_blob_syms: Vec<HashMap<String, u16>> = vec![HashMap::new(); plan.blobs.len()];
        let mut prev_outliner_addrs: Vec<HashMap<String, u16>> =
            vec![HashMap::new(); plan.blobs.len()];
        while iter < max_iters {
            let mut resolved_overlay_syms: HashMap<String, u16> = HashMap::new();
            let mut resolved_blob_spans: Vec<(u16, u16)> = vec![(0, 0); plan.blobs.len()];
            let mut blob_syms: Vec<HashMap<String, u16>> = vec![HashMap::new(); plan.blobs.len()];
            let mut blob_outliners: Vec<Vec<outliner::ExternalOutliner>> =
                vec![Vec::new(); plan.blobs.len()];
            let mut blob_outliner_addrs: Vec<HashMap<String, u16>> =
                vec![HashMap::new(); plan.blobs.len()];
            let mut pass_overlays_slots: Vec<Option<OverlayOutput>> = vec![None; plan.blobs.len()];
            let mut pass_report_entries: Vec<Option<OverlayBudgetEntry>> =
                vec![None; plan.blobs.len()];
            let mut respill_triggered = false;

            let waves = pipeline_overlay::partition_overlay_waves(program, plan);
            for wave in &waves {
                let wave_span_ref = &resolved_blob_spans;
                let wave_blob_syms_ref = &blob_syms;
                let wave_prev_syms_ref = &prev_blob_syms;
                let wave_res_syms_ref = &assembled.symbols;
                let wave_res_outliners_ref = &res_outliners;
                let wave_blob_outliners_ref = &blob_outliners;
                let wave_blob_outliner_addrs_ref = &blob_outliner_addrs;
                let wave_plan_ref = &*plan;

                let group_results = aun_ir::parallel::par_map_indexed(wave, |_, state_bis| {
                    let mut local_syms: HashMap<usize, HashMap<String, u16>> = HashMap::new();
                    let mut local_outliners: HashMap<usize, Vec<outliner::ExternalOutliner>> =
                        HashMap::new();
                    let mut local_outliner_addrs: HashMap<usize, HashMap<String, u16>> =
                        HashMap::new();
                    let mut out = Vec::with_capacity(state_bis.len());
                    for &bi in state_bis {
                        let blob = &wave_plan_ref.blobs[bi];
                        let mdef = &program.machines[blob.machine_id as usize];
                        let (sp_start, sp_end) = space_bounds(&blob.space_name);

                        let (origin, budget_end) = if let Some((s, e)) = blob.origin_hint {
                            (s, e)
                        } else {
                            let anc_same_space = mdef
                                .ancestors(blob.state_id)
                                .into_iter()
                                .rev()
                                .skip(1)
                                .flat_map(|aid| {
                                    wave_plan_ref
                                        .blobs_for_state(blob.machine_id, aid)
                                        .iter()
                                        .copied()
                                })
                                .find(|&abi| {
                                    wave_plan_ref.blobs[abi].space_name == blob.space_name
                                });
                            let origin = if let Some(abi) = anc_same_space {
                                let (ao, al) = wave_span_ref[abi];
                                // #830: pack child overlay directly after parent payload.
                                ao.wrapping_add(al)
                            } else if blob.space_name == primary_space_name {
                                res_end
                            } else {
                                sp_start.max(
                                    space_global_hwm_for_state(
                                        &blob.space_name,
                                        blob.machine_id,
                                        blob.state_id,
                                    )
                                    .unwrap_or(sp_start),
                                )
                            };

                            let mut budget_end = sp_end;
                            let ram_floor = if blob.space_name == primary_space_name {
                                layout
                                    .boundary_ram_regions
                                    .get(&(blob.machine_id, blob.state_id))
                                    .map(|&(b_base, _)| b_base)
                                    .unwrap_or(layout.ram_base)
                            } else {
                                layout.ram_base
                            };
                            if ram_floor >= origin && ram_floor <= sp_end {
                                budget_end = budget_end.min(ram_floor.saturating_sub(1));
                            }
                            if let Some(target) = &program.target {
                                for st in &target.stacks {
                                    if (st.start as u16) >= origin && (st.start as u16) <= sp_end {
                                        budget_end =
                                            budget_end.min((st.start as u16).saturating_sub(1));
                                    }
                                }
                                for bg in &target.bank_groups {
                                    let is_bank_of_bg =
                                        bg.banks.iter().any(|b| b.name == blob.space_name);
                                    if !is_bank_of_bg && bg.start >= origin && bg.start <= sp_end {
                                        budget_end = budget_end.min(bg.start.saturating_sub(1));
                                    }
                                }
                            }
                            (origin, budget_end)
                        };

                        // Build visible_syms = resident_symbols U all ancestor boundary blob symbols,
                        // excluding compiler-internal LIR labels (`__aun_out_*`, `__aun_jt_*`) while
                        // preserving `__aun_jtbl_dispatch` so overlays can share a single dispatcher.
                        let mut visible_syms: HashMap<String, u16> = wave_res_syms_ref
                            .iter()
                            .filter(|(k, _)| !is_internal_lir_sym(k))
                            .map(|(k, &v)| (k.clone(), v))
                            .collect();
                        let mut inherited_names: HashSet<String> = HashSet::new();
                        for aid in mdef.ancestors(blob.state_id) {
                            for &abi in wave_plan_ref.blobs_for_state(blob.machine_id, aid) {
                                if abi == bi {
                                    continue;
                                }
                                let src_map = if let Some(m) = local_syms.get(&abi) {
                                    m
                                } else if !wave_blob_syms_ref[abi].is_empty() {
                                    &wave_blob_syms_ref[abi]
                                } else {
                                    &wave_prev_syms_ref[abi]
                                };
                                if !src_map.is_empty() {
                                    for (k, &v) in src_map {
                                        if !is_internal_lir_sym(k) {
                                            visible_syms.insert(k.clone(), v);
                                            inherited_names.insert(k.clone());
                                        }
                                    }
                                } else if aid == blob.state_id {
                                    // First iteration forward reference to co-resident sibling segment:
                                    // inject 0xBEEF placeholders (resolved to concrete addresses on iter >= 1).
                                    for &fid in &wave_plan_ref.blobs[abi].fn_ids {
                                        let f = &program.functions[fid];
                                        let sym = analysis::z80_sym(&f.name);
                                        if has_ix_entry_label(fid) {
                                            let ix_sym = format!("{sym}__ix");
                                            visible_syms.insert(ix_sym.clone(), 0xBEEF);
                                            inherited_names.insert(ix_sym);
                                        }
                                        visible_syms.insert(sym.clone(), 0xBEEF);
                                        inherited_names.insert(sym);
                                        if let Some(alias) = effective_fn_alias(f) {
                                            visible_syms.insert(alias.clone(), 0xBEEF);
                                            inherited_names.insert(alias);
                                        }
                                    }
                                    for &gid in &wave_plan_ref.blobs[abi].rom_global_ids {
                                        let gname = program.globals[gid].name.clone();
                                        visible_syms.insert(gname.clone(), 0xBEEF);
                                        inherited_names.insert(gname);
                                    }
                                    for &ext_idx in &wave_plan_ref.blobs[abi].ext_asm_indices {
                                        for sym in collect_ext_asm_syms(ext_idx) {
                                            visible_syms.insert(sym.clone(), 0xBEEF);
                                            inherited_names.insert(sym);
                                        }
                                    }
                                }
                            }
                        }
                        pipeline_overlay::inject_descendant_narrowed_state_syms(
                            program,
                            wave_plan_ref,
                            bi,
                            &local_syms,
                            wave_blob_syms_ref,
                            wave_prev_syms_ref,
                            has_ix_entry_label,
                            &effective_fn_alias,
                            &mut visible_syms,
                            &mut inherited_names,
                        );

                        let external_outliners =
                            pipeline_overlay::collect_external_outliners_for_blob(
                                program,
                                wave_plan_ref,
                                bi,
                                wave_res_outliners_ref,
                                wave_res_syms_ref,
                                &local_outliners,
                                &local_outliner_addrs,
                                wave_blob_outliners_ref,
                                wave_blob_outliner_addrs_ref,
                                &mut visible_syms,
                                &mut inherited_names,
                            );

                        let compiled = pipeline_overlay::compile_overlay_blob(
                            &ovl_compile_env,
                            wave_plan_ref,
                            blob,
                            origin,
                            &visible_syms,
                            &external_outliners,
                            &effective_fn_alias,
                            "z80::overlay_blob",
                            true,
                        )?;

                        let out_prefix = format!("__aun_out_ovl{}_", blob.blob_id);
                        let own_outliners = outliner::extract_outliner_catalog(
                            compiled.input.generated_items(),
                            &out_prefix,
                            forbidden_calls,
                        );
                        let own_outliner_addrs = pipeline_overlay::extract_own_outliner_addrs(
                            &compiled.assembled.symbols,
                            &out_prefix,
                        );
                        if state_bis.len() > 1 {
                            local_outliners.insert(bi, own_outliners.clone());
                            local_outliner_addrs.insert(bi, own_outliner_addrs.clone());
                            let mut own = HashMap::new();
                            for (k, &v) in &compiled.assembled.symbols {
                                if !wave_res_syms_ref.contains_key(k)
                                    && !inherited_names.contains(k)
                                    && !is_internal_lir_sym(k)
                                {
                                    own.insert(k.clone(), v);
                                }
                            }
                            for &fid in &blob.fn_ids {
                                let sym = analysis::z80_sym(&program.functions[fid].name);
                                if let Some(&addr) = compiled.assembled.symbols.get(&sym) {
                                    own.insert(sym, addr);
                                }
                            }
                            local_syms.insert(bi, own);
                        }

                        out.push((
                            bi,
                            origin,
                            budget_end,
                            inherited_names,
                            compiled,
                            own_outliners,
                            own_outliner_addrs,
                        ));
                    }
                    Ok::<_, String>(out)
                });

                let mut wave_items = Vec::new();
                for res in group_results {
                    wave_items.extend(res?);
                }
                wave_items.sort_by_key(|(bi, ..)| *bi);

                for (
                    bi,
                    origin,
                    budget_end,
                    inherited_names,
                    compiled,
                    own_outliners,
                    own_outliner_addrs,
                ) in wave_items
                {
                    blob_outliners[bi] = own_outliners;
                    blob_outliner_addrs[bi] = own_outliner_addrs;
                    let blob = &plan.blobs[bi];
                    let mdef = &program.machines[blob.machine_id as usize];
                    let ovl_input = compiled.input;
                    let ovl_asm = compiled.asm_listing;
                    let ovl_assembled = compiled.assembled;
                    blob_lir.insert(bi, ovl_input.generated_items().to_vec());
                    blob_inputs.insert(bi, ovl_input);

                    let size = ovl_assembled.bytes.len();
                    let aligned_size = align_up_usize(size, ovl_align);
                    let max_ovl_size = budget_end.saturating_sub(origin) as usize + 1;
                    let is_overflow = origin > budget_end || aligned_size > max_ovl_size;
                    let is_primary =
                        plan.primary_blob_idx(blob.machine_id, blob.state_id) == Some(bi);
                    let free_after_round = if origin > budget_end {
                        0
                    } else {
                        max_ovl_size.saturating_sub(aligned_size)
                    };
                    let reserve_shortfall =
                        if is_primary && !is_overflow && opts.overlay_main_reserve > 0 {
                            opts.overlay_main_reserve.saturating_sub(free_after_round)
                        } else {
                            0
                        };
                    let ovl_all_syms = mem_report::compute_region_top_symbols(
                        origin,
                        size,
                        &ovl_assembled.code_symbols,
                        fn_sym_names,
                        rom_sym_names,
                        &ovl_assembled.alignment_pads,
                        usize::MAX,
                    );
                    let ovl_top_syms: Vec<SymbolSizeEntry> =
                        ovl_all_syms.iter().take(5).cloned().collect();
                    if is_overflow || reserve_shortfall > 0 {
                        // If this is the primary blob of a multi-space state, Resident growth (or a
                        // probe-vs-final size delta) may have shrunk the primary window since the last
                        // spill pass. Re-run multi-space spilling with the current Resident window
                        // before reporting overflow or reserve shortfall (#132, #766).
                        if has_multi_space
                            && spill_retries < max_spill_retries
                            && base_plan.as_ref().is_some_and(|bp| {
                                bp.blobs_for_state(blob.machine_id, blob.state_id).len() >= 2
                            })
                            && is_primary
                        {
                            let state_key = (blob.machine_id, blob.state_id);
                            let mut next_margins = extra_margins.clone();
                            if last_spill_res_end == Some(res_end) {
                                let eff_budget =
                                    max_ovl_size.saturating_sub(opts.overlay_main_reserve);
                                let base_max_p_raw = if origin > budget_end {
                                    0
                                } else if ovl_align <= 1 {
                                    eff_budget
                                } else {
                                    let a = ovl_align as usize;
                                    (eff_budget / a) * a
                                };
                                let probed = last_probed_primary_sizes
                                    .get(&state_key)
                                    .copied()
                                    .unwrap_or(size);
                                let target_raw = base_max_p_raw.min(probed.saturating_sub(1));
                                let needed_margin =
                                    base_max_p_raw.saturating_sub(target_raw).max(1);
                                let entry = next_margins.entry(state_key).or_insert(0);
                                *entry = (*entry).max(needed_margin);
                            }
                            let (new_plan, new_probed_sizes, new_skipped_notes, new_decisions) =
                                run_multi_space_spill(
                                    res_end,
                                    &assembled.symbols,
                                    &res_outliners,
                                    &next_margins,
                                )?;
                            if plan_assignment_sig(&new_plan) != plan_assignment_sig(plan) {
                                *plan = new_plan;
                                extra_margins = next_margins;
                                last_spill_res_end = Some(res_end);
                                last_probed_primary_sizes = new_probed_sizes;
                                skipped_spill_notes = new_skipped_notes;
                                spill_decisions_map = new_decisions;
                                has_multi_space_state =
                                    plan.state_blob_indices.values().any(|v| v.len() > 1);
                                prev_blob_syms = vec![HashMap::new(); plan.blobs.len()];
                                blob_lir.clear();
                                blob_inputs.clear();
                                overlay_report_entries.clear();
                                spill_retries += 1;
                                iter = 0;
                                respill_triggered = true;
                                break;
                            }
                        }
                    }
                    if is_overflow {
                        let mut base_err = overlay_overflow_message(
                            &blob.state_name,
                            blob.slot_name.as_deref().unwrap_or(&blob.space_name),
                            origin,
                            (size, aligned_size, ovl_align.into()),
                            (max_ovl_size, budget_end),
                        );
                        if let Some(note) =
                            skipped_spill_notes.get(&(blob.machine_id, blob.state_id))
                        {
                            base_err.push_str("\nnote: ");
                            base_err.push_str(note);
                        }
                        if has_multi_space && !opts.max_pack_effort {
                            base_err.push_str("\nnote: try rebuilding with --pack-effort=max for exhaustive multi-space packing");
                        }
                        if !opts.allow_budget_overflow {
                            let res_top = mem_report::compute_region_top_symbols(
                                assembled.origin,
                                assembled.bytes.len(),
                                &assembled.code_symbols,
                                fn_sym_names,
                                rom_sym_names,
                                &assembled.alignment_pads,
                                5,
                            );
                            let res_sizes = mem_report::compute_symbol_size_map(
                                assembled.origin,
                                assembled.bytes.len(),
                                &assembled.code_symbols,
                                fn_sym_names,
                                rom_sym_names,
                                &assembled.alignment_pads,
                            );
                            let lca_promoted = mem_report::build_lca_promoted_resident(
                                program, plan, &res_sizes, 3,
                            );
                            let parent_info = blob.parent_state_id.and_then(|pid| {
                                let pbi = plan.primary_blob_idx(blob.machine_id, pid)?;
                                let (_, psize) = resolved_blob_spans[pbi];
                                Some((mdef.states[pid as usize].name.as_str(), psize as usize))
                            });
                            let sp_span = program
                                .target
                                .as_ref()
                                .and_then(|t| t.spaces.iter().find(|s| s.name == blob.space_name))
                                .map(|s| (s.start as u16, s.end as u16));
                            let summary = mem_report::format_overlay_overflow_summary(
                                blob.slot_name.as_deref().unwrap_or(&blob.space_name),
                                sp_span,
                                assembled.bytes.len(),
                                &res_top,
                                parent_info,
                                &blob.state_name,
                                size,
                                &ovl_top_syms,
                                &lca_promoted,
                            );
                            return Err(format!("{base_err}\n{summary}"));
                        }
                    } else if reserve_shortfall > 0 && !opts.allow_budget_overflow {
                        return Err(mem_report::format_overlay_reserve_error(
                            &blob.state_name,
                            blob.slot_name.as_deref().unwrap_or(&blob.space_name),
                            size,
                            aligned_size,
                            ovl_align as usize,
                            max_ovl_size,
                            opts.overlay_main_reserve,
                        ));
                    }
                    let ovl_budget_entry = OverlayBudgetEntry {
                        state_name: format!("{}::{}", mdef.name, blob.state_name),
                        parent_state: blob.parent_state_id.map(|pid| {
                            format!("{}::{}", mdef.name, mdef.states[pid as usize].name)
                        }),
                        space_name: blob
                            .slot_name
                            .clone()
                            .unwrap_or_else(|| blob.space_name.clone()),
                        origin,
                        size,
                        aligned_size,
                        load_align: ovl_align as usize,
                        budget: max_ovl_size,
                        limit: budget_end,
                        overflow: is_overflow,
                        reserve_shortfall,
                        spill_decisions: if is_primary {
                            spill_decisions_map
                                .get(&(blob.machine_id, blob.state_id))
                                .cloned()
                                .unwrap_or_default()
                        } else {
                            Vec::new()
                        },
                        top_symbols: ovl_top_syms,
                        all_symbols: ovl_all_syms,
                    };
                    pass_report_entries[bi] = Some(ovl_budget_entry);

                    resolved_blob_spans[bi] = (origin, size as u16);
                    let mut own_syms = HashMap::new();
                    for (k, &v) in &ovl_assembled.symbols {
                        if !assembled.symbols.contains_key(k)
                            && !inherited_names.contains(k)
                            && !is_internal_lir_sym(k)
                        {
                            own_syms.insert(k.clone(), v);
                            if k.contains("_smc_tbl_s") {
                                resolved_overlay_syms.insert(k.clone(), v);
                            }
                        }
                    }
                    for &fid in &blob.fn_ids {
                        let f = &program.functions[fid];
                        let sym = analysis::z80_sym(&f.name);
                        if let Some(&addr) = ovl_assembled.symbols.get(&sym) {
                            resolved_overlay_syms.insert(sym.clone(), addr);
                            own_syms.insert(sym, addr);
                        }
                    }
                    blob_syms[bi] = own_syms.clone();

                    let parent_state = blob
                        .parent_state_id
                        .map(|pid| format!("{}::{}", mdef.name, mdef.states[pid as usize].name));
                    let asm_files: Vec<String> = blob
                        .ext_asm_indices
                        .iter()
                        .filter_map(|&ei| external_asms.get(ei).map(|e| e.name.clone()))
                        .collect();
                    pass_overlays_slots[bi] = Some(OverlayOutput {
                        id: blob.blob_id,
                        slot_name: blob
                            .slot_name
                            .clone()
                            .unwrap_or_else(|| blob.space_name.clone()),
                        state_name: blob.state_name.clone(),
                        parent_state,
                        space_name: blob.space_name.clone(),
                        space_id: blob.space_id,
                        origin,
                        budget_end,
                        bin: ovl_assembled.bytes,
                        aligned_size,
                        asm_listing: ovl_asm,
                        asm_files,
                        symbols: own_syms,
                    });
                }

                if respill_triggered {
                    break;
                }
            }

            if respill_triggered {
                continue;
            }

            overlay_report_entries = pass_report_entries
                .into_iter()
                .map(|e| e.expect("every overlay blob produces a report entry"))
                .collect();
            let pass_overlays: Vec<OverlayOutput> = pass_overlays_slots
                .into_iter()
                .map(|o| o.expect("every overlay blob produces an output"))
                .collect();

            let syms_converged =
                blob_syms == prev_blob_syms && blob_outliner_addrs == prev_outliner_addrs;
            prev_blob_syms = blob_syms;
            prev_outliner_addrs = blob_outliner_addrs;

            // Pass 3: re-assemble Resident with concrete overlay addresses & LoadOp (dst, size)
            let (new_full_asm, new_assembled, new_layout_warnings, new_lir) =
                build_resident(plan, &resolved_overlay_syms, &resolved_blob_spans, false)?;
            res_outliners =
                outliner::extract_outliner_catalog(&new_lir, "__aun_out_", forbidden_calls);
            *resident_lir = new_lir;
            let new_res_end = new_assembled
                .origin
                .wrapping_add(new_assembled.bytes.len() as u16);
            let res_syms_converged = new_assembled.symbols == assembled.symbols;
            *full_asm = new_full_asm;
            *assembled = new_assembled;
            *layout_warnings = new_layout_warnings;
            overlays = pass_overlays;
            if new_res_end == res_end
                && res_syms_converged
                && (!has_multi_space_state || syms_converged)
            {
                break;
            }
            res_end = new_res_end;
            iter += 1;
        }
        let (cache_hits, cache_misses) = blob_synth_cache.stats();
        let disk_hits = blob_synth_cache.disk_hits();
        aun_ir::timings::note(|| {
            format!(
                "z80::blob_synth_cache hits={cache_hits} disk_hits={disk_hits} misses={cache_misses}"
            )
        });
    }

    Ok(OverlayLinkResult {
        overlays,
        blob_lir,
        blob_inputs,
        overlay_report_entries,
    })
}

#[allow(clippy::too_many_arguments)]
fn verify_memory_budgets(
    program: &IrProgram,
    layout: &uchiguri::RamLayout,
    assembled: &asm::AsmOutput,
    stack_analysis: &stack_depth::StackAnalysis,
    overlay_report_entries: &[OverlayBudgetEntry],
    ovl_align: u16,
    opts: &CompileOptions,
    max_stack_bytes: Option<u16>,
    ram_top: &[SymbolSizeEntry],
    budget_errors: &mut Vec<String>,
) -> Result<(u16, u16), String> {
    if opts.allow_budget_overflow {
        for oe in overlay_report_entries {
            if oe.overflow {
                budget_errors.push(overlay_overflow_message(
                    &oe.state_name,
                    &oe.space_name,
                    oe.origin,
                    (oe.size, oe.aligned_size, ovl_align.into()),
                    (oe.budget, oe.limit),
                ));
            } else if oe.reserve_shortfall > 0 {
                budget_errors.push(mem_report::format_overlay_reserve_error(
                    &oe.state_name,
                    &oe.space_name,
                    oe.size,
                    oe.aligned_size,
                    oe.load_align,
                    oe.budget,
                    opts.overlay_main_reserve,
                ));
            }
        }
    }

    if let Some(target) = &program.target
        && let Some(stack) = target.stacks.first()
    {
        let budget = (stack.end as u16)
            .saturating_sub(stack.start as u16)
            .saturating_add(1);
        if stack_analysis.known_stack_bytes > budget {
            let msg = format!(
                "static stack depth {} bytes exceeds stack `{}` budget ({} bytes)",
                stack_analysis.known_stack_bytes, stack.name, budget
            );
            if opts.allow_budget_overflow {
                budget_errors.push(msg);
            } else {
                return Err(msg);
            }
        }
    }

    let final_ram_end = assembled.ram_end.max(layout.ram_end);
    let ram_bytes = final_ram_end.saturating_sub(layout.ram_base);
    let ram_end_excl: u32 = (layout.ram_base as u32) + (ram_bytes as u32);
    if let Some(target) = &program.target {
        if ram_bytes > 0 {
            for st in &target.stacks {
                if (layout.ram_base as u32) <= st.end && ram_end_excl > st.start {
                    let msg = format!(
                        "RAM 0x{:04X}..0x{:04X} ({} bytes) overlaps stack `{}` (0x{:04X}..0x{:04X})",
                        layout.ram_base,
                        (ram_end_excl - 1) as u16,
                        ram_bytes,
                        st.name,
                        st.start,
                        st.end
                    );
                    if opts.allow_budget_overflow {
                        budget_errors.push(msg);
                    } else {
                        let summary = mem_report::format_ram_overflow_summary(
                            ram_bytes,
                            ram_top,
                            max_stack_bytes,
                        );
                        return Err(format!("{msg}\n{summary}"));
                    }
                }
            }
            if let Some(sp) = target
                .spaces
                .iter()
                .find(|s| (s.start as u16) <= layout.ram_base && layout.ram_base <= (s.end as u16))
                && ram_end_excl > sp.end + 1
            {
                let msg = format!(
                    "RAM 0x{:04X}..0x{:04X} ({} bytes) exceeds space `{}` upper bound 0x{:04X}",
                    layout.ram_base,
                    (ram_end_excl - 1) as u16,
                    ram_bytes,
                    sp.name,
                    sp.end
                );
                if opts.allow_budget_overflow {
                    budget_errors.push(msg);
                } else {
                    let summary = mem_report::format_ram_overflow_summary(
                        ram_bytes,
                        ram_top,
                        max_stack_bytes,
                    );
                    return Err(format!("{msg}\n{summary}"));
                }
            }
        }
        if !assembled.bytes.is_empty() {
            let res_end_excl = (assembled.origin as u32) + (assembled.bytes.len() as u32);
            if let Some(sp) = target.spaces.iter().find(|s| {
                (s.start as u16) <= assembled.origin && assembled.origin <= (s.end as u16)
            }) {
                if ram_bytes > 0
                    && (layout.ram_base >= (sp.start as u16) && layout.ram_base <= (sp.end as u16))
                    && (assembled.origin as u32) < ram_end_excl
                    && res_end_excl > (layout.ram_base as u32)
                {
                    let msg = format!(
                        "resident code 0x{:04X}..0x{:04X} ({} bytes) overlaps RAM starting at 0x{:04X}",
                        assembled.origin,
                        (res_end_excl - 1) as u16,
                        assembled.bytes.len(),
                        layout.ram_base
                    );
                    if opts.allow_budget_overflow {
                        budget_errors.push(msg);
                    } else {
                        return Err(msg);
                    }
                }
                for st in &target.stacks {
                    if (st.start >= sp.start && st.end <= sp.end)
                        && (assembled.origin as u32) <= st.end
                        && res_end_excl > st.start
                    {
                        let msg = format!(
                            "resident code 0x{:04X}..0x{:04X} ({} bytes) overlaps stack `{}` (0x{:04X}..0x{:04X})",
                            assembled.origin,
                            (res_end_excl - 1) as u16,
                            assembled.bytes.len(),
                            st.name,
                            st.start,
                            st.end
                        );
                        if opts.allow_budget_overflow {
                            budget_errors.push(msg);
                        } else {
                            return Err(msg);
                        }
                    }
                }
                if res_end_excl > sp.end + 1 {
                    let msg = format!(
                        "resident code 0x{:04X}..0x{:04X} ({} bytes) exceeds space `{}` upper bound 0x{:04X}",
                        assembled.origin,
                        (res_end_excl - 1) as u16,
                        assembled.bytes.len(),
                        sp.name,
                        sp.end
                    );
                    if opts.allow_budget_overflow {
                        budget_errors.push(msg);
                    } else {
                        return Err(msg);
                    }
                }
            }
        }
    }

    Ok((final_ram_end, ram_bytes))
}
