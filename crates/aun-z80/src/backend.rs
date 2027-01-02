//! [`TargetBackend`] implementation, symbol/manifest formatting, and inspect reporting for `aun-z80`.

use crate::{
    CompileOptions, ExternalAsm, LinkOutput, OverlayOutput, collect_sdasz80_layout_equates,
    compile_z80_sdasz80, compile_z80_with_external_asms, compile_z80_with_options,
    format_memory_report_full,
};
use aun_ir::backend::{
    BuildArtifacts, BuildOptions, EmittedFile, InspectOptions, InspectReport, OutputFormat,
    RamBaseSetting, TargetBackend, format_layout_inc, json_escape, offset_to_line_col,
};
use aun_ir::{IrProgram, TargetArch};
use std::collections::HashSet;
use std::fmt::Write as _;

pub struct Z80Backend;

impl Z80Backend {
    fn to_compile_options(opts: &BuildOptions) -> CompileOptions {
        let mut z80 = if opts.release {
            CompileOptions::release()
        } else {
            CompileOptions::debug()
        };
        z80.check_bounds = opts.checks.bounds;
        z80.check_transitions = opts.checks.transitions;
        z80.check_overflow = opts.checks.overflow;
        z80.check_bank = opts.checks.bank;
        z80.check_asserts = opts.checks.asserts;
        z80.check_range = opts.checks.range;
        if let Some(addr) = opts.code_origin {
            z80.code_origin = addr;
        }
        match opts.ram_base {
            Some(RamBaseSetting::Fixed(addr)) => {
                z80.ram_base = addr;
                z80.auto_ram_base = false;
            }
            Some(RamBaseSetting::Auto) => z80.auto_ram_base = true,
            None => {}
        }
        if let Some(align) = opts.overlay_load_align {
            z80.overlay_load_align = align;
        }
        if let Some(reserve) = opts.overlay_main_reserve {
            z80.overlay_main_reserve = reserve;
        }
        if let Some(max_effort) = opts.max_pack_effort {
            z80.max_pack_effort = max_effort;
        }
        z80.symbol_prefix = opts.symbol_prefix.clone();
        z80.no_startup = opts.no_startup;
        z80.no_shadow_regs = opts.no_shadow_regs;
        z80.vmir_only = opts.vmir_only;
        z80.stack_contract = opts.stack_contract.clone();
        z80.allow_budget_overflow = opts.memory_report;
        z80.disk_cache_dir = opts.disk_cache_dir.clone();
        z80
    }
}

impl TargetBackend for Z80Backend {
    fn arch(&self) -> TargetArch {
        TargetArch::Z80
    }

    fn build(
        &self,
        program: &mut IrProgram,
        opts: &BuildOptions,
    ) -> Result<BuildArtifacts, String> {
        let fmt = self.spec().validate_build_options(opts)?;
        let z80_opts = Self::to_compile_options(opts);
        let stem = &opts.stem;

        if fmt == OutputFormat::Sdasz80 {
            let (sdas, ram_bytes, max_stack) =
                compile_z80_sdasz80(stem, program, z80_opts.clone())?;
            let warnings = max_stack
                .unknowns
                .iter()
                .map(|u| {
                    format!(
                        "warning: stack upper bound unresolved for {}: {}",
                        u.symbol, u.reason
                    )
                })
                .collect();
            let mut files = vec![EmittedFile::new(
                format!("{stem}.s"),
                sdas.into_bytes(),
                Some("asm"),
            )];
            if let Ok(eqs) = collect_sdasz80_layout_equates(program, &z80_opts)
                && !eqs.is_empty()
            {
                files.push(EmittedFile::new(
                    format!("{stem}.layout.inc"),
                    format_layout_inc(&eqs).into_bytes(),
                    Some("inc"),
                ));
            }
            return Ok(BuildArtifacts {
                files,
                summary: format!(
                    "aun build (sdasz80): RAM {ram_bytes} bytes, max stack {max_stack} bytes"
                ),
                warnings,
                ..Default::default()
            });
        }

        let ext_asms: Vec<ExternalAsm> = opts
            .external_asms
            .iter()
            .map(|e| ExternalAsm {
                name: e.name.clone(),
                source: e.source.clone(),
                owner_state: e.owner_state.clone(),
                is_startup: e.is_startup,
            })
            .collect();

        let mut ext_referenced_syms: HashSet<String> = HashSet::new();
        for ext in &ext_asms {
            for raw in ext.source.lines() {
                let code = raw.split(';').next().unwrap_or("");
                for tok in code.split(|c: char| !(c.is_ascii_alphanumeric() || c == '_')) {
                    if !tok.is_empty() && !tok.as_bytes()[0].is_ascii_digit() {
                        ext_referenced_syms.insert(tok.to_string());
                    }
                }
            }
        }
        let eliminated = aun_ir::opt::eliminate_dead_whole_program_bin(
            program,
            &ext_referenced_syms,
            z80_opts.symbol_prefix.as_deref(),
        );
        let mut warnings = Vec::new();
        for item in &eliminated {
            if item.est_bytes > 0 {
                warnings.push(format!(
                    "warning[W001]: unused {} `{}` ({} bytes, eliminated at link time)",
                    item.kind, item.name, item.est_bytes
                ));
            } else {
                warnings.push(format!(
                    "warning[W001]: unused {} `{}` (eliminated at link time)",
                    item.kind, item.name
                ));
            }
        }

        let out = compile_z80_with_external_asms(program, &ext_asms, z80_opts)?;
        for w in &out.memory_report.layout_warnings {
            warnings.push(format!("warning: {w}"));
        }
        let report = if opts.memory_report {
            Some(format_memory_report_full(
                &out.memory_report,
                opts.memory_report_full,
            ))
        } else {
            None
        };
        if opts.memory_report && !out.memory_report.budget_errors.is_empty() {
            return Ok(BuildArtifacts {
                files: Vec::new(),
                summary: String::new(),
                warnings,
                report,
                budget_errors: out.memory_report.budget_errors,
            });
        }

        let src_path = opts.source_path.as_deref().unwrap_or(stem);
        let src_text = opts.source_text.as_deref().unwrap_or("");
        let sym_content = format_sym_file(src_path, src_text, program, &out);
        let manifest_content = format_manifest_json(src_path, src_text, program, &out);

        let bin_len = out.resident_bin.len();
        let total_tstates = out.total_tstates;
        let ram_bytes = out.ram_bytes;
        let stack_analysis = out.stack_analysis.to_string();
        let overlay_count = out.overlays.len();

        let mut files = vec![
            EmittedFile::new(format!("{stem}.bin"), out.resident_bin, Some("bin")),
            EmittedFile::new(format!("{stem}.elf"), out.elf_bytes, None),
            EmittedFile::new(
                format!("{stem}.asm"),
                out.asm_listing.into_bytes(),
                Some("asm"),
            ),
            EmittedFile::new(format!("{stem}.sym"), sym_content.into_bytes(), Some("sym")),
            EmittedFile::new(
                format!("{stem}.manifest.json"),
                manifest_content.into_bytes(),
                Some("manifest"),
            ),
        ];
        for ovl in &out.overlays {
            let ovl_stem = overlay_file_stem(ovl, &out.overlays);
            files.push(EmittedFile::new(
                format!("{ovl_stem}.bin"),
                ovl.bin.clone(),
                None,
            ));
            files.push(EmittedFile::new(
                format!("{ovl_stem}.asm"),
                ovl.asm_listing.as_bytes().to_vec(),
                None,
            ));
        }
        if !out.asm_layout_equates.is_empty() {
            files.push(EmittedFile::new(
                format!("{stem}.layout.inc"),
                format_layout_inc(&out.asm_layout_equates).into_bytes(),
                Some("inc"),
            ));
        }

        Ok(BuildArtifacts {
            files,
            summary: format!(
                "aun build: {bin_len} bytes ({total_tstates} T-states, RAM {ram_bytes} bytes, max stack {stack_analysis} bytes, {overlay_count} overlay(s))"
            ),
            warnings,
            report,
            budget_errors: Vec::new(),
        })
    }

    fn inspect(&self, program: &IrProgram, opts: &InspectOptions) -> Result<InspectReport, String> {
        self.spec().validate_inspect_options(opts)?;
        let z80_opts = if opts.release {
            CompileOptions::release()
        } else {
            CompileOptions::debug()
        };
        let out = compile_z80_with_options(program, &[], z80_opts)?;
        let mut text = String::new();
        if let Some(ref target_fn) = opts.tstates_fn {
            let ts_opt = out.fn_tstates.get(target_fn).copied();
            let wcet_opt = out.fn_wcet_tstates.get(target_fn).copied();
            if ts_opt.is_none() && wcet_opt.is_none() {
                return Err(format!(
                    "function `{target_fn}` not found in `{}`",
                    opts.source_path
                ));
            }
            let addr = out
                .symbols
                .get(target_fn)
                .or_else(|| out.symbols.get(&target_fn.replace("::", "__")))
                .copied()
                .unwrap_or(0);
            match (ts_opt, wcet_opt) {
                (Some(ts), Some(wcet)) => {
                    let _ = writeln!(
                        text,
                        "{target_fn} @ 0x{addr:04X}: {ts} T-states static span sum (WCET: {wcet} T-states)"
                    );
                }
                (Some(ts), None) => {
                    let _ = writeln!(
                        text,
                        "{target_fn} @ 0x{addr:04X}: {ts} T-states static span sum (WCET: unbounded)"
                    );
                }
                (None, Some(wcet)) => {
                    let _ = writeln!(text, "{target_fn} @ 0x{addr:04X}: WCET {wcet} T-states");
                }
                (None, None) => unreachable!(),
            }
            if let Some(frame) = out.fn_frames.iter().find(|f| f.name == *target_fn) {
                let _ = writeln!(
                    text,
                    "  locals:  0x{:04X}..0x{:04X} ({} bytes)",
                    frame.locals_base,
                    frame.locals_base.wrapping_add(frame.locals_size),
                    frame.locals_size
                );
                let _ = writeln!(
                    text,
                    "  scratch: 0x{:04X}..0x{:04X} ({} bytes)",
                    frame.scratch_base,
                    frame.scratch_base.wrapping_add(frame.scratch_size),
                    frame.scratch_size
                );
                let _ = writeln!(
                    text,
                    "  stack:   {} bytes",
                    crate::stack_depth::format_bound(frame.stack_depth)
                );
            }
            return Ok(InspectReport { text });
        }

        let _ = writeln!(text, "=== Aun Inspect: {} ===", opts.source_path);
        let _ = writeln!(
            text,
            "Binary:      {} bytes @ 0x{:04X}",
            out.resident_bin.len(),
            out.code_origin
        );
        let _ = writeln!(text, "Max Stack:   {} bytes", out.stack_analysis);
        if out.max_stack_bytes.is_none() {
            for unknown in &out.stack_analysis.unknowns {
                if let Some(&local_b) = out
                    .stack_analysis
                    .function_local_bounds
                    .get(&unknown.symbol)
                {
                    let _ = writeln!(
                        text,
                        "  unresolved {} (local max: {} B): {}",
                        unknown.symbol, local_b, unknown.reason
                    );
                } else {
                    let _ = writeln!(text, "  unresolved {}: {}", unknown.symbol, unknown.reason);
                }
            }
        }
        for r in &out.stack_analysis.enforced_recursions {
            let _ = writeln!(
                text,
                "  enforced recursion {}: max_depth = {}, {} B/frame -> {} B (proven)",
                r.symbol, r.max_depth, r.per_frame_bytes, r.total_bytes
            );
        }
        for ((symbol, sp), bytes) in &out.stack_analysis.switch_roots {
            let _ = writeln!(text, "  fresh stack {symbol} at SP=0x{sp:04X}: {bytes} B");
        }
        for a in &out.stack_analysis.assumptions {
            let _ = writeln!(text, "  assumption {}: {}", a.symbol, a.detail);
        }
        let _ = writeln!(text, "Total T:     {} T-states", out.total_tstates);

        let _ = writeln!(
            text,
            "\nUchiguri RAM Map (0x{:04X}..0x{:04X}, {} bytes):",
            out.ram_base, out.ram_end, out.ram_bytes
        );
        if out.globals.is_empty() {
            let _ = writeln!(text, "  (no globals)");
        } else {
            for g in &out.globals {
                let _ = writeln!(
                    text,
                    "  global {:<20} 0x{:04X}..0x{:04X} ({} bytes)",
                    g.name,
                    g.addr,
                    g.addr.wrapping_add(g.size),
                    g.size
                );
            }
        }
        for f in &out.fn_frames {
            let frame_end = f.scratch_base.wrapping_add(f.scratch_size);
            let _ = writeln!(
                text,
                "  fn     {:<20} 0x{:04X}..0x{:04X} (locals {}B, scratch {}B, stack {}B)",
                f.name,
                f.locals_base,
                frame_end,
                f.locals_size,
                f.scratch_size,
                crate::stack_depth::format_bound(f.stack_depth)
            );
        }

        let _ = writeln!(text, "\nSymbols:");
        let mut syms: Vec<(&String, &u16)> = out.symbols.iter().collect();
        syms.sort_by(|a, b| a.1.cmp(b.1).then_with(|| a.0.cmp(b.0)));
        for (name, addr) in syms {
            let _ = writeln!(text, "  0x{addr:04X}  {name}");
        }

        let _ = writeln!(text, "\nT-State Summary:");
        let mut fn_ts: Vec<(&String, &u32)> = out.fn_tstates.iter().collect();
        fn_ts.sort_by(|a, b| a.0.cmp(b.0));
        for (name, ts) in &fn_ts {
            if let Some(wcet) = out.fn_wcet_tstates.get(*name) {
                let _ = writeln!(text, "  {:<24} {:>6} T  (WCET {:>6} T)", name, ts, wcet);
            } else {
                let _ = writeln!(text, "  {:<24} {:>6} T  (WCET unbounded)", name, ts);
            }
        }
        let mut extra_wcet: Vec<(&String, &u32)> = out
            .fn_wcet_tstates
            .iter()
            .filter(|(k, _)| !out.fn_tstates.contains_key(*k))
            .collect();
        extra_wcet.sort_by(|a, b| a.0.cmp(b.0));
        for (name, wcet) in extra_wcet {
            let _ = writeln!(text, "  {:<24} {:>6}    (WCET {:>6} T)", name, "-", wcet);
        }
        let _ = writeln!(text, "  {:<24} {:>6} T", "TOTAL", out.total_tstates);

        Ok(InspectReport { text })
    }
}

pub fn overlay_file_stem(ovl: &OverlayOutput, all: &[OverlayOutput]) -> String {
    let san = ovl.state_name.replace("::", "__").to_ascii_lowercase();
    let is_first = all
        .iter()
        .find(|o| o.state_name == ovl.state_name)
        .is_some_and(|first| first.id == ovl.id);
    if is_first {
        format!("ovl_{san}")
    } else {
        let sp_san = ovl.space_name.to_ascii_lowercase();
        format!("ovl_{san}_{sp_san}")
    }
}

fn stack_json(value: Option<u16>) -> String {
    value.map_or_else(|| "null".into(), |n| n.to_string())
}

pub fn format_sym_file(path: &str, src: &str, program: &IrProgram, out: &LinkOutput) -> String {
    let mut buf = String::new();
    let _ = writeln!(buf, "; Aun symbol table for {path}");
    let _ = writeln!(buf, "; Code symbols");
    let mut syms: Vec<(&String, &u16)> = out.symbols.iter().collect();
    syms.sort_by(|a, b| a.1.cmp(b.1).then_with(|| a.0.cmp(b.0)));
    for (name, addr) in syms {
        let _ = writeln!(buf, "0x{addr:04X} {name}");
    }

    if !out.globals.is_empty() {
        let _ = writeln!(buf, "\n; Globals (RAM)");
        for g in &out.globals {
            let _ = writeln!(buf, "0x{:04X} {} ; {} bytes", g.addr, g.name, g.size);
        }
    }

    if !program.sites.is_empty() {
        let _ = writeln!(buf, "\n; Panic sites");
        for (idx, span) in program.sites.iter().enumerate() {
            let (line, col) = offset_to_line_col(src, span.start);
            let _ = writeln!(
                buf,
                "site {idx} {path}:{line}:{col} span={}..{}",
                span.start, span.end
            );
        }
    }

    buf
}

pub fn format_manifest_json(
    path: &str,
    src: &str,
    program: &IrProgram,
    out: &LinkOutput,
) -> String {
    let mut buf = String::new();
    let _ = writeln!(buf, "{{");
    let _ = writeln!(buf, "  \"source\": \"{}\",", json_escape(path));
    let _ = writeln!(buf, "  \"code_origin\": \"0x{:04X}\",", out.code_origin);
    let _ = writeln!(buf, "  \"binary_size\": {},", out.resident_bin.len());
    let _ = writeln!(
        buf,
        "  \"max_stack_bytes\": {},",
        stack_json(out.max_stack_bytes)
    );
    let _ = writeln!(buf, "  \"total_tstates\": {},", out.total_tstates);

    let mut res_sym_sizes: Vec<(&str, usize)> = out
        .memory_report
        .resident_all
        .iter()
        .map(|e| (e.name.as_str(), e.bytes))
        .collect();
    res_sym_sizes.sort_by_key(|&(n, _)| n);
    let _ = writeln!(buf, "  \"resident_symbol_sizes\": {{");
    for (i, (name, bytes)) in res_sym_sizes.iter().enumerate() {
        let comma = if i + 1 == res_sym_sizes.len() {
            ""
        } else {
            ","
        };
        let _ = writeln!(buf, "    \"{}\": {bytes}{comma}", json_escape(name));
    }
    let _ = writeln!(buf, "  }},");

    let _ = writeln!(
        buf,
        "  \"known_stack_bytes\": {},",
        out.stack_analysis.known_stack_bytes
    );
    let _ = writeln!(buf, "  \"stack_function_bounds\": {{");
    for (i, (symbol, bytes)) in out.stack_analysis.function_bounds.iter().enumerate() {
        let comma = if i + 1 == out.stack_analysis.function_bounds.len() {
            ""
        } else {
            ","
        };
        let _ = writeln!(buf, "    \"{}\": {}{comma}", json_escape(symbol), bytes);
    }
    let _ = writeln!(buf, "  }},");
    let _ = writeln!(buf, "  \"stack_function_local_bounds\": {{");
    for (i, (symbol, bytes)) in out.stack_analysis.function_local_bounds.iter().enumerate() {
        let comma = if i + 1 == out.stack_analysis.function_local_bounds.len() {
            ""
        } else {
            ","
        };
        let _ = writeln!(buf, "    \"{}\": {}{comma}", json_escape(symbol), bytes);
    }
    let _ = writeln!(buf, "  }},");
    let _ = writeln!(buf, "  \"stack_enforced_recursions\": [");
    for (i, r) in out.stack_analysis.enforced_recursions.iter().enumerate() {
        let comma = if i + 1 == out.stack_analysis.enforced_recursions.len() {
            ""
        } else {
            ","
        };
        let _ = writeln!(
            buf,
            "    {{ \"symbol\": \"{}\", \"max_depth\": {}, \"per_frame_bytes\": {}, \"total_bytes\": {} }}{comma}",
            json_escape(&r.symbol),
            r.max_depth,
            r.per_frame_bytes,
            r.total_bytes
        );
    }
    let _ = writeln!(buf, "  ],");
    let _ = writeln!(buf, "  \"stack_unknowns\": [");
    for (i, unknown) in out.stack_analysis.unknowns.iter().enumerate() {
        let comma = if i + 1 == out.stack_analysis.unknowns.len() {
            ""
        } else {
            ","
        };
        let _ = writeln!(
            buf,
            "    {{ \"symbol\": \"{}\", \"reason\": \"{}\" }}{comma}",
            json_escape(&unknown.symbol),
            json_escape(&unknown.reason)
        );
    }
    let _ = writeln!(buf, "  ],");
    let _ = writeln!(buf, "  \"stack_verified_targets\": [");
    for (i, (sym, limit)) in out.stack_analysis.verified_targets.iter().enumerate() {
        let comma = if i + 1 == out.stack_analysis.verified_targets.len() {
            ""
        } else {
            ","
        };
        let _ = writeln!(
            buf,
            "    {{ \"sym\": \"{}\", \"limit\": {limit} }}{comma}",
            json_escape(sym)
        );
    }
    let _ = writeln!(buf, "  ],");
    let _ = writeln!(buf, "  \"stack_roots\": [");
    for (i, ((sym, sp), bytes)) in out.stack_analysis.switch_roots.iter().enumerate() {
        let comma = if i + 1 == out.stack_analysis.switch_roots.len() {
            ""
        } else {
            ","
        };
        let _ = writeln!(
            buf,
            "    {{ \"sym\": \"{}\", \"sp\": {sp}, \"bytes\": {bytes} }}{comma}",
            json_escape(sym)
        );
    }
    let _ = writeln!(buf, "  ],");
    let _ = writeln!(buf, "  \"stack_assumptions\": [");
    for (i, assumption) in out.stack_analysis.assumptions.iter().enumerate() {
        let comma = if i + 1 == out.stack_analysis.assumptions.len() {
            ""
        } else {
            ","
        };
        let _ = writeln!(
            buf,
            "    {{ \"symbol\": \"{}\", \"detail\": \"{}\" }}{comma}",
            json_escape(&assumption.symbol),
            json_escape(&assumption.detail)
        );
    }
    let _ = writeln!(buf, "  ],");

    let _ = writeln!(buf, "  \"uchiguri_ram\": {{");
    let _ = writeln!(buf, "    \"base\": \"0x{:04X}\",", out.ram_base);
    let _ = writeln!(buf, "    \"overlay_base\": \"0x{:04X}\",", out.overlay_base);
    let _ = writeln!(buf, "    \"end\": \"0x{:04X}\",", out.ram_end);
    let _ = writeln!(buf, "    \"bytes\": {},", out.ram_bytes);

    let _ = writeln!(buf, "    \"globals\": [");
    for (i, g) in out.globals.iter().enumerate() {
        let comma = if i + 1 < out.globals.len() { "," } else { "" };
        let _ = writeln!(
            buf,
            "      {{ \"name\": \"{}\", \"addr\": \"0x{:04X}\", \"size\": {} }}{comma}",
            json_escape(&g.name),
            g.addr,
            g.size
        );
    }
    let _ = writeln!(buf, "    ],");

    let _ = writeln!(buf, "    \"functions\": [");
    for (i, f) in out.fn_frames.iter().enumerate() {
        let comma = if i + 1 < out.fn_frames.len() { "," } else { "" };
        let _ = writeln!(
            buf,
            "      {{ \"name\": \"{}\", \"locals_base\": \"0x{:04X}\", \"locals_size\": {}, \"scratch_base\": \"0x{:04X}\", \"scratch_size\": {}, \"stack_depth\": {} }}{comma}",
            json_escape(&f.name),
            f.locals_base,
            f.locals_size,
            f.scratch_base,
            f.scratch_size,
            stack_json(f.stack_depth)
        );
    }
    let _ = writeln!(buf, "    ]");
    let _ = writeln!(buf, "  }},");

    let mut fn_ts: Vec<(&String, &u32)> = out.fn_tstates.iter().collect();
    fn_ts.sort_by(|a, b| a.0.cmp(b.0));
    let _ = writeln!(buf, "  \"function_tstates\": {{");
    for (i, (name, ts)) in fn_ts.iter().enumerate() {
        let comma = if i + 1 < fn_ts.len() { "," } else { "" };
        let _ = writeln!(buf, "    \"{}\": {ts}{comma}", json_escape(name));
    }
    let _ = writeln!(buf, "  }},");

    let _ = writeln!(buf, "  \"panic_sites\": [");
    for (i, span) in program.sites.iter().enumerate() {
        let (line, col) = offset_to_line_col(src, span.start);
        let comma = if i + 1 < program.sites.len() { "," } else { "" };
        let _ = writeln!(
            buf,
            "    {{ \"site_id\": {i}, \"file\": \"{}\", \"line\": {line}, \"col\": {col}, \"start\": {}, \"end\": {} }}{comma}",
            json_escape(path),
            span.start,
            span.end
        );
    }
    let _ = writeln!(buf, "  ],");

    let mut space_items = Vec::new();
    if let Some(ref td) = program.target {
        for (idx, (sp_name, sp_start, sp_end, is_bank)) in
            td.all_space_names().into_iter().enumerate()
        {
            let kind = if is_bank {
                "bank".to_string()
            } else {
                td.spaces
                    .iter()
                    .find(|s| s.name == sp_name)
                    .map(|s| format!("{:?}", s.kind).to_ascii_lowercase())
                    .unwrap_or_else(|| "flat".to_string())
            };
            space_items.push(format!(
                "    {{ \"id\": {idx}, \"name\": \"{}\", \"kind\": \"{kind}\", \"start\": \"0x{sp_start:04X}\", \"end\": \"0x{sp_end:04X}\" }}",
                json_escape(&sp_name)
            ));
        }
    }
    let _ = writeln!(buf, "  \"spaces\": [");
    if !space_items.is_empty() {
        let _ = writeln!(buf, "{}", space_items.join(",\n"));
    }
    let _ = writeln!(buf, "  ],");

    let mut blob_items = Vec::new();
    for ovl in &out.overlays {
        let file = format!("{}.bin", overlay_file_stem(ovl, &out.overlays));
        let parent_json = match &ovl.parent_state {
            Some(p) => format!("\"{}\"", json_escape(p)),
            None => "null".to_string(),
        };
        let asm_list: Vec<String> = ovl
            .asm_files
            .iter()
            .map(|f| format!("\"{}\"", json_escape(f)))
            .collect();
        let aligned_end: u32 = (ovl.origin as u32) + (ovl.aligned_size as u32);
        let mut sym_pairs: Vec<(&str, usize)> = out
            .memory_report
            .overlays
            .get(ovl.id as usize)
            .map(|entry| {
                entry
                    .all_symbols
                    .iter()
                    .map(|e| (e.name.as_str(), e.bytes))
                    .collect()
            })
            .unwrap_or_default();
        sym_pairs.sort_by_key(|&(n, _)| n);
        let sym_sizes_json: Vec<String> = sym_pairs
            .iter()
            .map(|(n, b)| format!("\"{}\": {b}", json_escape(n)))
            .collect();
        blob_items.push(format!(
            "    {{ \"id\": {}, \"state\": \"{}\", \"parent_state\": {parent_json}, \"slot\": \"{}\", \"space\": \"{}\", \"space_id\": {}, \"origin\": \"0x{:04X}\", \"size\": {}, \"aligned_size\": {}, \"aligned_end\": \"0x{:04X}\", \"budget_end\": \"0x{:04X}\", \"file\": \"{}\", \"asm_files\": [{}], \"symbol_sizes\": {{ {} }} }}",
            ovl.id,
            json_escape(&ovl.state_name),
            json_escape(&ovl.slot_name),
            json_escape(&ovl.space_name),
            ovl.space_id,
            ovl.origin,
            ovl.bin.len(),
            ovl.aligned_size,
            aligned_end,
            ovl.budget_end,
            json_escape(&file),
            asm_list.join(", "),
            sym_sizes_json.join(", ")
        ));
    }
    let _ = writeln!(buf, "  \"blobs\": [");
    if !blob_items.is_empty() {
        let _ = writeln!(buf, "{}", blob_items.join(",\n"));
    }
    let _ = writeln!(buf, "  ],");

    let mut state_items = Vec::new();
    for mdef in &program.machines {
        for st in &mdef.states {
            let parent_json = match st.parent {
                Some(p) => p.to_string(),
                None => "null".to_string(),
            };
            let space_json = match &st.code_space {
                Some(sp) => format!("\"{}\"", json_escape(sp)),
                None => "null".to_string(),
            };
            let blob_ids: Vec<String> = out
                .overlays
                .iter()
                .filter(|o| o.state_name == st.name)
                .map(|o| o.id.to_string())
                .collect();
            let blob_json = blob_ids
                .first()
                .cloned()
                .unwrap_or_else(|| "null".to_string());
            state_items.push(format!(
                "    {{ \"machine\": \"{}\", \"id\": {}, \"name\": \"{}\", \"parent\": {parent_json}, \"is_leaf\": {}, \"swap_boundary\": {}, \"space\": {space_json}, \"blob_id\": {blob_json}, \"blob_ids\": [{}] }}",
                json_escape(&mdef.name),
                st.id,
                json_escape(&st.name),
                st.is_leaf,
                st.swap_boundary || st.overlay_slot.is_some(),
                blob_ids.join(", ")
            ));
        }
    }
    let _ = writeln!(buf, "  \"states\": [");
    if !state_items.is_empty() {
        let _ = writeln!(buf, "{}", state_items.join(",\n"));
    }
    let _ = writeln!(buf, "  ],");

    let mut buf_items = Vec::new();
    for g in &out.globals {
        if let Some(ref owner) = g.owner_state {
            let sp_json = match &g.space {
                Some(sp) => format!("\"{}\"", json_escape(sp)),
                None => "null".to_string(),
            };
            buf_items.push(format!(
                "    {{ \"name\": \"{}\", \"owner_state\": \"{}\", \"space\": {sp_json}, \"addr\": \"0x{:04X}\", \"size\": {} }}",
                json_escape(&g.name),
                json_escape(owner),
                g.addr,
                g.size
            ));
        }
    }
    let _ = writeln!(buf, "  \"state_buffers\": [");
    if !buf_items.is_empty() {
        let _ = writeln!(buf, "{}", buf_items.join(",\n"));
    }
    let _ = writeln!(buf, "  ]");
    let _ = writeln!(buf, "}}");
    buf
}
