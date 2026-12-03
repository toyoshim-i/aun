use crate::asm_loader::load_external_asm;
use crate::config::{
    AsmInput, OptTomlConfig, RamBaseConfig, apply_opt_config, collect_asm_arg,
    collect_asm_with_owner, parse_aun_toml, parse_opt_goal_str, parse_overlay_align,
    parse_ram_base_config, parse_u16_addr,
};
use crate::diag::{MessageFormat, compile_files_with_fmt, parse_message_format};
use crate::docs;
use crate::output::{
    format_layout_inc, format_manifest_json, format_sym_file, overlay_file_stem,
};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

pub(crate) fn cmd_build(args: &[String]) -> ExitCode {
    let mut out_dir = PathBuf::from("target/aun");
    let mut source_paths: Vec<String> = Vec::new();
    let mut asm_paths: Vec<AsmInput> = Vec::new();
    let mut asm_include_dirs: Vec<PathBuf> = Vec::new();
    let mut code_origin_override: Option<u16> = None;
    let mut ram_base_override: Option<RamBaseConfig> = None;
    let mut overlay_align_override: Option<u16> = None;
    let mut cli_symbol_prefix: Option<String> = None;
    let mut toml_symbol_prefix: Option<String> = None;
    let mut cli_entry_fn: Option<String> = None;
    let mut toml_entry_fn: Option<String> = None;
    let mut cli_opt_goal: Option<aun_ir::OptGoal> = None;
    let mut msg_format = MessageFormat::Human;
    let mut toml_opt_cfg = OptTomlConfig::default();
    let mut toml_stack_contract = aun_z80::stack_depth::StackContract::default();
    let mut release = false;
    let mut explicit_checks: Option<String> = None;
    let mut sdasz80_format = false;
    let mut memory_report = false;
    let mut memory_report_full = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--message-format" => {
                let Some(v) = args.get(i + 1) else {
                    eprintln!("error: `--message-format` requires `human`, `short`, or `json`");
                    return ExitCode::FAILURE;
                };
                match parse_message_format(v) {
                    Ok(f) => msg_format = f,
                    Err(e) => {
                        eprintln!("error: {e}");
                        return ExitCode::FAILURE;
                    }
                }
                i += 2;
            }
            a if a.starts_with("--message-format=") => {
                match parse_message_format(&a["--message-format=".len()..]) {
                    Ok(f) => msg_format = f,
                    Err(e) => {
                        eprintln!("error: {e}");
                        return ExitCode::FAILURE;
                    }
                }
                i += 1;
            }
            "-o" | "--out-dir" => {
                let Some(dir) = args.get(i + 1) else {
                    eprintln!("error: `{}` requires a directory argument", args[i]);
                    return ExitCode::FAILURE;
                };
                out_dir = PathBuf::from(dir);
                i += 2;
            }
            a if a.starts_with("--out-dir=") => {
                out_dir = PathBuf::from(&a["--out-dir=".len()..]);
                i += 1;
            }
            a if a.starts_with("-o=") => {
                out_dir = PathBuf::from(&a["-o=".len()..]);
                i += 1;
            }
            "-I" => {
                let Some(dir) = args.get(i + 1) else {
                    eprintln!("error: `-I` requires a directory argument");
                    return ExitCode::FAILURE;
                };
                asm_include_dirs.push(PathBuf::from(dir));
                i += 2;
            }
            a if a.starts_with("-I=") => {
                let dir = &a["-I=".len()..];
                if dir.is_empty() {
                    eprintln!("error: `-I=` requires a directory argument");
                    return ExitCode::FAILURE;
                }
                asm_include_dirs.push(PathBuf::from(dir));
                i += 1;
            }
            a if a.starts_with("-I") => {
                asm_include_dirs.push(PathBuf::from(&a[2..]));
                i += 1;
            }
            "--asm" => {
                let Some(asm_arg) = args.get(i + 1) else {
                    eprintln!("error: `--asm` requires a `.s` file or directory path");
                    return ExitCode::FAILURE;
                };
                if let Err(e) = collect_asm_arg(asm_arg, &mut asm_paths) {
                    eprintln!("error: {e}");
                    return ExitCode::FAILURE;
                }
                i += 2;
            }
            a if a.starts_with("--asm=") => {
                if let Err(e) = collect_asm_arg(&a["--asm=".len()..], &mut asm_paths) {
                    eprintln!("error: {e}");
                    return ExitCode::FAILURE;
                }
                i += 1;
            }
            "--startup-asm" => {
                let Some(asm_arg) = args.get(i + 1) else {
                    eprintln!("error: `--startup-asm` requires a `.s` file or directory path");
                    return ExitCode::FAILURE;
                };
                if let Err(e) = collect_asm_with_owner(Path::new(asm_arg), None, true, &mut asm_paths) {
                    eprintln!("error: {e}");
                    return ExitCode::FAILURE;
                }
                i += 2;
            }
            a if a.starts_with("--startup-asm=") => {
                if let Err(e) = collect_asm_with_owner(
                    Path::new(&a["--startup-asm=".len()..]),
                    None,
                    true,
                    &mut asm_paths,
                ) {
                    eprintln!("error: {e}");
                    return ExitCode::FAILURE;
                }
                i += 1;
            }
            "--code-origin" => {
                let Some(v) = args.get(i + 1) else {
                    eprintln!("error: `--code-origin` requires an address");
                    return ExitCode::FAILURE;
                };
                let Some(addr) = parse_u16_addr(v) else {
                    eprintln!("error: invalid `--code-origin` address `{v}`");
                    return ExitCode::FAILURE;
                };
                code_origin_override = Some(addr);
                i += 2;
            }
            a if a.starts_with("--code-origin=") => {
                let v = &a["--code-origin=".len()..];
                let Some(addr) = parse_u16_addr(v) else {
                    eprintln!("error: invalid `--code-origin` address `{v}`");
                    return ExitCode::FAILURE;
                };
                code_origin_override = Some(addr);
                i += 1;
            }
            "--ram-base" => {
                let Some(v) = args.get(i + 1) else {
                    eprintln!("error: `--ram-base` requires an address or `auto`");
                    return ExitCode::FAILURE;
                };
                let Some(cfg) = parse_ram_base_config(v) else {
                    eprintln!("error: invalid `--ram-base` value `{v}` (expected address or `auto`)");
                    return ExitCode::FAILURE;
                };
                ram_base_override = Some(cfg);
                i += 2;
            }
            a if a.starts_with("--ram-base=") => {
                let v = &a["--ram-base=".len()..];
                let Some(cfg) = parse_ram_base_config(v) else {
                    eprintln!("error: invalid `--ram-base` value `{v}` (expected address or `auto`)");
                    return ExitCode::FAILURE;
                };
                ram_base_override = Some(cfg);
                i += 1;
            }
            "--overlay-load-align" => {
                let Some(v) = args.get(i + 1) else {
                    eprintln!("error: `--overlay-load-align` requires a byte alignment");
                    return ExitCode::FAILURE;
                };
                let Some(align) = parse_overlay_align(v) else {
                    eprintln!("error: invalid `--overlay-load-align` `{v}` (expected power-of-two byte size)");
                    return ExitCode::FAILURE;
                };
                overlay_align_override = Some(align);
                i += 2;
            }
            a if a.starts_with("--overlay-load-align=") => {
                let v = &a["--overlay-load-align=".len()..];
                let Some(align) = parse_overlay_align(v) else {
                    eprintln!("error: invalid `--overlay-load-align` `{v}` (expected power-of-two byte size)");
                    return ExitCode::FAILURE;
                };
                overlay_align_override = Some(align);
                i += 1;
            }
            "--symbol-prefix" => {
                let Some(pfx) = args.get(i + 1) else {
                    eprintln!("error: `--symbol-prefix` requires a prefix string");
                    return ExitCode::FAILURE;
                };
                cli_symbol_prefix = Some(pfx.clone());
                i += 2;
            }
            a if a.starts_with("--symbol-prefix=") => {
                cli_symbol_prefix = Some(a["--symbol-prefix=".len()..].to_string());
                i += 1;
            }
            "--entry-fn" => {
                let Some(name) = args.get(i + 1) else {
                    eprintln!("error: `--entry-fn` requires a function name");
                    return ExitCode::FAILURE;
                };
                cli_entry_fn = Some(name.clone());
                i += 2;
            }
            a if a.starts_with("--entry-fn=") => {
                cli_entry_fn = Some(a["--entry-fn=".len()..].to_string());
                i += 1;
            }
            "--release" => {
                release = true;
                i += 1;
            }
            "--opt" => {
                let Some(v) = args.get(i + 1) else {
                    eprintln!("error: `--opt` requires `speed` or `size`");
                    return ExitCode::FAILURE;
                };
                match parse_opt_goal_str(v) {
                    Ok(g) => cli_opt_goal = Some(g),
                    Err(e) => {
                        eprintln!("error: {e}");
                        return ExitCode::FAILURE;
                    }
                }
                i += 2;
            }
            a if a.starts_with("--opt=") => {
                match parse_opt_goal_str(&a["--opt=".len()..]) {
                    Ok(g) => cli_opt_goal = Some(g),
                    Err(e) => {
                        eprintln!("error: {e}");
                        return ExitCode::FAILURE;
                    }
                }
                i += 1;
            }
            "--format" => {
                let Some(fmt) = args.get(i + 1) else {
                    eprintln!("error: `--format` requires a format name (`bin` or `sdasz80`)");
                    return ExitCode::FAILURE;
                };
                match fmt.as_str() {
                    "sdasz80" => sdasz80_format = true,
                    "bin" => sdasz80_format = false,
                    other => {
                        eprintln!("error: unknown format `{other}` (expected `bin` or `sdasz80`)");
                        return ExitCode::FAILURE;
                    }
                }
                i += 2;
            }
            a if a.starts_with("--format=") => {
                match &a["--format=".len()..] {
                    "sdasz80" => sdasz80_format = true,
                    "bin" => sdasz80_format = false,
                    other => {
                        eprintln!("error: unknown format `{other}` (expected `bin` or `sdasz80`)");
                        return ExitCode::FAILURE;
                    }
                }
                i += 1;
            }
            "--memory-report" => {
                memory_report = true;
                i += 1;
            }
            "--memory-report=full" => {
                memory_report = true;
                memory_report_full = true;
                i += 1;
            }
            a if a.starts_with("--checks=") => {
                explicit_checks = Some(a["--checks=".len()..].to_string());
                i += 1;
            }
            a if a.starts_with('-') => {
                eprintln!("error: unknown option `{a}` for `aun build`");
                return ExitCode::FAILURE;
            }
            file => {
                let p = Path::new(file);
                match p.extension().and_then(|e| e.to_str()).map(|s| s.to_ascii_lowercase()).as_deref() {
                    Some("s" | "asm") => asm_paths.push(AsmInput {
                        path: file.to_string(),
                        owner_state: None,
                        is_startup: false,
                    }),
                    Some("toml") => {
                        if let Err(e) = parse_aun_toml(
                            p,
                            &mut source_paths,
                            None,
                            &mut asm_paths,
                            &mut asm_include_dirs,
                            &mut code_origin_override,
                            &mut ram_base_override,
                            &mut overlay_align_override,
                            &mut toml_symbol_prefix,
                            &mut toml_entry_fn,
                            &mut toml_opt_cfg,
                            &mut toml_stack_contract,
                        ) {
                            eprintln!("error: {e}");
                            return ExitCode::FAILURE;
                        }
                    }
                    _ => source_paths.push(file.to_string()),
                }
                i += 1;
            }
        }
    }

    let mut opts = if release {
        aun_z80::CompileOptions::release()
    } else {
        aun_z80::CompileOptions::debug()
    };
    if let Some(addr) = code_origin_override {
        opts.code_origin = addr;
    }
    match ram_base_override {
        Some(RamBaseConfig::Fixed(addr)) => {
            opts.ram_base = addr;
            opts.auto_ram_base = false;
        }
        Some(RamBaseConfig::Auto) => {
            opts.auto_ram_base = true;
        }
        None => {}
    }
    if let Some(align) = overlay_align_override {
        opts.overlay_load_align = align;
    }
    opts.symbol_prefix = cli_symbol_prefix
        .or(toml_symbol_prefix)
        .filter(|s| !s.is_empty());
    opts.stack_contract = toml_stack_contract;
    if let Some(list) = explicit_checks {
        opts.check_bounds = false;
        opts.check_transitions = false;
        opts.check_overflow = false;
        opts.check_bank = false;
        opts.check_asserts = false;
        opts.check_range = false;
        for item in list.split(',') {
            match item.trim() {
                "bounds" => opts.check_bounds = true,
                "transition" => opts.check_transitions = true,
                "overflow" => opts.check_overflow = true,
                "bank" => opts.check_bank = true,
                "assert" => opts.check_asserts = true,
                "range" => opts.check_range = true,
                "all" => {
                    opts.check_bounds = true;
                    opts.check_transitions = true;
                    opts.check_overflow = true;
                    opts.check_bank = true;
                    opts.check_asserts = true;
                    opts.check_range = true;
                }
                "none" | "" => {}
                other => {
                    eprintln!("error: unknown check category `{other}`");
                    return ExitCode::FAILURE;
                }
            }
        }
    }

    if source_paths.is_empty() {
        eprintln!("error: `aun build` requires at least one `.aun` source file");
        return ExitCode::FAILURE;
    }

    if sdasz80_format && !asm_paths.is_empty() {
        eprintln!("error: external .s inputs are only supported with --format bin (for --format sdasz80, link .rel files with sdldz80)");
        return ExitCode::FAILURE;
    }

    let path = source_paths[0].clone();
    let Ok((src, mut program)) = compile_files_with_fmt(&source_paths, msg_format) else {
        return ExitCode::FAILURE;
    };
    match apply_opt_config(&mut program, &toml_opt_cfg, cli_opt_goal) {
        Ok(Some(warn)) => eprintln!("{warn}"),
        Ok(None) => {}
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    }
    if let Some(entry_name) = cli_entry_fn.or(toml_entry_fn).filter(|s| !s.is_empty()) {
        let Some(target_fn) = program.functions.iter().find(|f| {
            !f.is_test
                && (f.name == entry_name || f.export_name.as_deref() == Some(entry_name.as_str()))
        }) else {
            eprintln!("error: entry_fn `{entry_name}` not found in program");
            return ExitCode::FAILURE;
        };
        if let Some(prev_id) = program.entry_fn
            && prev_id != target_fn.id
        {
            let prev_name = program
                .functions
                .get(prev_id as usize)
                .map(|f| f.name.as_str())
                .unwrap_or("<unknown>");
            eprintln!(
                "error: conflicting entry point: `#[entry]` on `{prev_name}` vs `entry_fn = \"{entry_name}\"`"
            );
            return ExitCode::FAILURE;
        }
        program.entry_fn = Some(target_fn.id);
    }

    let stem = Path::new(&path)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("out");

    let target_arch = match program.target.as_ref().map(|t| t.resolved_arch()) {
        Some(Ok(arch)) => arch,
        Some(Err(err)) => {
            docs::print_backend_error(&err);
            return ExitCode::FAILURE;
        }
        None => aun_ir::TargetArch::Z80,
    };
    if target_arch == aun_ir::TargetArch::Mcs51 {
        let mut mcs_opts = if release {
            aun_mcs51::CompileOptions::release()
        } else {
            aun_mcs51::CompileOptions::debug()
        };
        mcs_opts.check_bounds = opts.check_bounds;
        mcs_opts.check_transitions = opts.check_transitions;
        mcs_opts.check_overflow = opts.check_overflow;
        mcs_opts.check_bank = opts.check_bank;
        mcs_opts.check_asserts = opts.check_asserts;
        mcs_opts.check_range = opts.check_range;
        if let Some(addr) = code_origin_override {
            mcs_opts.code_origin = addr;
        }
        let out = match aun_mcs51::compile_mcs51(&program, mcs_opts) {
            Ok(o) => o,
            Err(err) => {
                docs::print_backend_error(&err);
                return ExitCode::FAILURE;
            }
        };
        if let Err(e) = fs::create_dir_all(&out_dir) {
            eprintln!(
                "error: failed to create output directory `{}`: {e}",
                out_dir.display()
            );
            return ExitCode::FAILURE;
        }
        let bin_path = out_dir.join(format!("{stem}.bin"));
        let ihx_path = out_dir.join(format!("{stem}.ihx"));
        let asm_path = out_dir.join(format!("{stem}.asm"));
        let sym_path = out_dir.join(format!("{stem}.sym"));
        let mut sym_txt = String::new();
        let mut syms: Vec<(&String, &u16)> = out.symbols.iter().collect();
        syms.sort_by(|a, b| a.1.cmp(b.1).then_with(|| a.0.cmp(b.0)));
        for (name, addr) in syms {
            sym_txt.push_str(&format!("{addr:04X} {name}\n"));
        }
        for (file_path, bytes) in [
            (&bin_path, out.resident_bin.as_slice()),
            (&ihx_path, out.intel_hex.as_bytes()),
            (&asm_path, out.asm_listing.as_bytes()),
            (&sym_path, sym_txt.as_bytes()),
        ] {
            if let Err(e) = fs::write(file_path, bytes) {
                eprintln!("error: failed to write `{}`: {e}", file_path.display());
                return ExitCode::FAILURE;
            }
        }
        println!(
            "aun build (mcs51): {} bytes (Data {} B, XData {} B, max stack {} B, SP=0x{:02X})",
            out.resident_bin.len(),
            out.data_bytes,
            out.xdata_bytes,
            out.idata_stack_bytes,
            out.sp_init
        );
        println!("  ihx: {}", ihx_path.display());
        println!("  bin: {}", bin_path.display());
        println!("  asm: {}", asm_path.display());
        println!("  sym: {}", sym_path.display());
        return ExitCode::SUCCESS;
    }

    if sdasz80_format {
        let (sdas, ram_bytes, max_stack) =
            match aun_z80::compile_z80_sdasz80(stem, &program, opts.clone()) {
                Ok(res) => res,
                Err(err) => {
                    docs::print_backend_error(&err);
                    return ExitCode::FAILURE;
                }
            };
        for unknown in &max_stack.unknowns {
            eprintln!("warning: stack upper bound unresolved for {}: {}",unknown.symbol,unknown.reason);
        }
        if let Err(e) = fs::create_dir_all(&out_dir) {
            eprintln!(
                "error: failed to create output directory `{}`: {e}",
                out_dir.display()
            );
            return ExitCode::FAILURE;
        }
        let s_path = out_dir.join(format!("{stem}.s"));
        if let Err(e) = fs::write(&s_path, sdas.as_bytes()) {
            eprintln!("error: failed to write `{}`: {e}", s_path.display());
            return ExitCode::FAILURE;
        }
        let inc_path = match aun_z80::collect_sdasz80_layout_equates(&program, &opts) {
            Ok(eqs) if !eqs.is_empty() => {
                let p = out_dir.join(format!("{stem}.layout.inc"));
                if let Err(e) = fs::write(&p, format_layout_inc(&eqs).as_bytes()) {
                    eprintln!("error: failed to write `{}`: {e}", p.display());
                    return ExitCode::FAILURE;
                }
                Some(p)
            }
            _ => None,
        };
        println!(
            "aun build (sdasz80): RAM {ram_bytes} bytes, max stack {max_stack} bytes\n  asm:      {}",
            s_path.display()
        );
        if let Some(p) = inc_path {
            println!("  inc:      {}", p.display());
        }
        return ExitCode::SUCCESS;
    }

    let mut ext_asms = Vec::with_capacity(asm_paths.len());
    for spec in &asm_paths {
        match load_external_asm(Path::new(&spec.path), &asm_include_dirs) {
            Ok(txt) => ext_asms.push(aun_z80::ExternalAsm {
                name: Path::new(&spec.path)
                    .file_name()
                    .map(|n| n.to_string_lossy().into_owned())
                    .unwrap_or_else(|| spec.path.clone()),
                source: txt,
                owner_state: spec.owner_state.clone(),
                is_startup: spec.is_startup,
            }),
            Err(err) => {
                eprintln!("error: {err}");
                return ExitCode::FAILURE;
            }
        }
    }

    let mut ext_referenced_syms: std::collections::HashSet<String> =
        std::collections::HashSet::new();
    for ext in &ext_asms {
        for raw in ext.source.lines() {
            let code = raw.split(';').next().unwrap_or("");
            for tok in code.split(|c: char| !(c.is_ascii_alphanumeric() || c == '_')) {
                if !tok.is_empty()
                    && !tok.as_bytes()[0].is_ascii_digit()
                {
                    ext_referenced_syms.insert(tok.to_string());
                }
            }
        }
    }
    let eliminated = aun_ir::opt::eliminate_dead_whole_program_bin(
        &mut program,
        &ext_referenced_syms,
        opts.symbol_prefix.as_deref(),
    );
    for item in &eliminated {
        if item.est_bytes > 0 {
            eprintln!(
                "warning[W001]: unused {} `{}` ({} bytes, eliminated at link time)",
                item.kind, item.name, item.est_bytes
            );
        } else {
            eprintln!(
                "warning[W001]: unused {} `{}` (eliminated at link time)",
                item.kind, item.name
            );
        }
    }

    opts.allow_budget_overflow = memory_report;
    let out = match aun_z80::compile_z80_with_external_asms(&program, &ext_asms, opts) {
        Ok(o) => o,
        Err(err) => {
            docs::print_backend_error(&err);
            return ExitCode::FAILURE;
        }
    };
    for warning in &out.memory_report.layout_warnings {
        eprintln!("warning: {warning}");
    }
    if memory_report {
        print!(
            "{}",
            aun_z80::format_memory_report_full(&out.memory_report, memory_report_full)
        );
        if !out.memory_report.budget_errors.is_empty() {
            for err in &out.memory_report.budget_errors {
                docs::print_backend_error(err);
            }
            return ExitCode::FAILURE;
        }
    }

    if let Err(e) = fs::create_dir_all(&out_dir) {
        eprintln!(
            "error: failed to create output directory `{}`: {e}",
            out_dir.display()
        );
        return ExitCode::FAILURE;
    }

    let bin_path = out_dir.join(format!("{stem}.bin"));
    let asm_path = out_dir.join(format!("{stem}.asm"));
    let sym_path = out_dir.join(format!("{stem}.sym"));
    let manifest_path = out_dir.join(format!("{stem}.manifest.json"));

    let sym_content = format_sym_file(&path, &src, &program, &out);
    let manifest_content = format_manifest_json(&path, &src, &program, &out);

    for (file_path, bytes) in [
        (&bin_path, out.resident_bin.as_slice()),
        (&asm_path, out.asm_listing.as_bytes()),
        (&sym_path, sym_content.as_bytes()),
        (&manifest_path, manifest_content.as_bytes()),
    ] {
        if let Err(e) = fs::write(file_path, bytes) {
            eprintln!("error: failed to write `{}`: {e}", file_path.display());
            return ExitCode::FAILURE;
        }
    }
    for ovl in &out.overlays {
        let stem = overlay_file_stem(ovl, &out.overlays);
        let ovl_bin = out_dir.join(format!("{stem}.bin"));
        let ovl_asm = out_dir.join(format!("{stem}.asm"));
        if let Err(e) = fs::write(&ovl_bin, &ovl.bin) {
            eprintln!("error: failed to write `{}`: {e}", ovl_bin.display());
            return ExitCode::FAILURE;
        }
        if let Err(e) = fs::write(&ovl_asm, ovl.asm_listing.as_bytes()) {
            eprintln!("error: failed to write `{}`: {e}", ovl_asm.display());
            return ExitCode::FAILURE;
        }
    }
    let inc_path = if !out.asm_layout_equates.is_empty() {
        let p = out_dir.join(format!("{stem}.layout.inc"));
        if let Err(e) = fs::write(&p, format_layout_inc(&out.asm_layout_equates).as_bytes()) {
            eprintln!("error: failed to write `{}`: {e}", p.display());
            return ExitCode::FAILURE;
        }
        Some(p)
    } else {
        None
    };

    println!(
        "aun build: {} bytes ({} T-states, RAM {} bytes, max stack {} bytes, {} overlay(s))",
        out.resident_bin.len(),
        out.total_tstates,
        out.ram_bytes,
        out.stack_analysis,
        out.overlays.len()
    );
    println!("  bin:      {}", bin_path.display());
    println!("  asm:      {}", asm_path.display());
    println!("  sym:      {}", sym_path.display());
    println!("  manifest: {}", manifest_path.display());
    if let Some(p) = inc_path {
        println!("  inc:      {}", p.display());
    }
    ExitCode::SUCCESS
}

