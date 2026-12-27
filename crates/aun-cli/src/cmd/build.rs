use crate::asm_loader::load_external_asm;
use crate::config::{
    AsmInput, OptTomlConfig, RamBaseConfig, apply_opt_config, collect_asm_arg,
    collect_asm_with_owner, parse_aun_toml, parse_opt_goal_str, parse_overlay_align,
    parse_ram_base_config, parse_u16_addr,
};
use crate::diag::{MessageFormat, compile_files_with_fmt, parse_message_format};
use crate::docs;
use crate::output::{format_layout_inc, format_manifest_json, format_sym_file, overlay_file_stem};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum OutputFormat {
    Bin,
    Sdasz80,
    Md,
    Com,
    DarwinS,
    ElfS,
    Wasm,
    WasmObj,
}

struct BuildArgs {
    out_dir: PathBuf,
    source_paths: Vec<String>,
    asm_paths: Vec<AsmInput>,
    asm_include_dirs: Vec<PathBuf>,
    code_origin_override: Option<u16>,
    cli_opt_goal: Option<aun_ir::OptGoal>,
    toml_opt_cfg: OptTomlConfig,
    entry_fn: Option<String>,
    msg_format: MessageFormat,
    release: bool,
    output_format: OutputFormat,
    context_mode: bool,
    sram_section: Option<String>,
    memory_report: bool,
    memory_report_full: bool,
    no_cache: bool,
    cache_dir: Option<PathBuf>,
    cluster_opt: Option<aun_ir::cluster::ClusterOptMode>,
    opts: aun_z80::CompileOptions,
}

fn next_flag_val<'a>(args: &'a [String], i: &mut usize, desc: &str) -> Result<&'a str, String> {
    let val = args
        .get(*i + 1)
        .ok_or_else(|| format!("`{}` requires {desc}", args[*i]))?;
    *i += 2;
    Ok(val.as_str())
}

fn apply_checks_list(opts: &mut aun_z80::CompileOptions, list: &str) -> Result<(), String> {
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
            other => return Err(format!("unknown check category `{other}`")),
        }
    }
    Ok(())
}

fn parse_format_value(fmt: &str) -> Result<OutputFormat, String> {
    match fmt {
        "sdasz80" => Ok(OutputFormat::Sdasz80),
        "bin" => Ok(OutputFormat::Bin),
        "md" | "megadrive" | "genesis" => Ok(OutputFormat::Md),
        "com" | "dos" => Ok(OutputFormat::Com),
        "darwin-s" | "macos-s" => Ok(OutputFormat::DarwinS),
        "elf-s" | "linux-s" => Ok(OutputFormat::ElfS),
        "wasm" => Ok(OutputFormat::Wasm),
        "wasm-o" | "wasm-obj" => Ok(OutputFormat::WasmObj),
        other => Err(format!(
            "unknown format `{other}` (expected `bin`, `sdasz80`, `md`, `com`, `darwin-s`, `elf-s`, `wasm`, or `wasm-o`)"
        )),
    }
}

fn parse_build_args(args: &[String]) -> Result<BuildArgs, String> {
    let mut out_dir = PathBuf::from("target/aun");
    let mut source_paths: Vec<String> = Vec::new();
    let mut asm_paths: Vec<AsmInput> = Vec::new();
    let mut asm_include_dirs: Vec<PathBuf> = Vec::new();
    let mut code_origin_override: Option<u16> = None;
    let mut ram_base_override: Option<RamBaseConfig> = None;
    let mut overlay_align_override: Option<u16> = None;
    let mut cli_overlay_main_reserve: Option<usize> = None;
    let mut toml_overlay_main_reserve: Option<usize> = None;
    let mut cli_symbol_prefix: Option<String> = None;
    let mut toml_symbol_prefix: Option<String> = None;
    let mut cli_entry_fn: Option<String> = None;
    let mut toml_entry_fn: Option<String> = None;
    let mut cli_no_startup: Option<bool> = None;
    let mut toml_no_startup: Option<bool> = None;
    let mut cli_opt_goal: Option<aun_ir::OptGoal> = None;
    let mut msg_format = MessageFormat::Human;
    let mut toml_opt_cfg = OptTomlConfig::default();
    let mut toml_stack_contract = aun_z80::stack_depth::StackContract::default();
    let mut max_pack_effort = false;
    let mut release = false;
    let mut explicit_checks: Option<String> = None;
    let mut output_format = OutputFormat::Bin;
    let mut context_mode = false;
    let mut sram_section: Option<String> = None;
    let mut memory_report = false;
    let mut memory_report_full = false;
    let mut no_cache = false;
    let mut cache_dir: Option<PathBuf> = None;
    let mut cluster_opt: Option<aun_ir::cluster::ClusterOptMode> = None;

    let mut i = 0;
    while i < args.len() {
        let arg = args[i].as_str();
        match arg {
            "--message-format" => {
                msg_format = parse_message_format(next_flag_val(
                    args,
                    &mut i,
                    "`human`, `short`, or `json`",
                )?)?;
            }
            a if a.starts_with("--message-format=") => {
                msg_format = parse_message_format(&a["--message-format=".len()..])?;
                i += 1;
            }
            "-o" | "--out-dir" => {
                out_dir = PathBuf::from(next_flag_val(args, &mut i, "a directory argument")?);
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
                asm_include_dirs.push(PathBuf::from(next_flag_val(
                    args,
                    &mut i,
                    "a directory argument",
                )?));
            }
            a if a.starts_with("-I=") => {
                let dir = &a["-I=".len()..];
                if dir.is_empty() {
                    return Err("`-I=` requires a directory argument".to_string());
                }
                asm_include_dirs.push(PathBuf::from(dir));
                i += 1;
            }
            a if a.starts_with("-I") => {
                asm_include_dirs.push(PathBuf::from(&a[2..]));
                i += 1;
            }
            "--asm" => {
                collect_asm_arg(
                    next_flag_val(args, &mut i, "a `.s` file or directory path")?,
                    &mut asm_paths,
                )?;
            }
            a if a.starts_with("--asm=") => {
                collect_asm_arg(&a["--asm=".len()..], &mut asm_paths)?;
                i += 1;
            }
            "--startup-asm" => {
                let p = next_flag_val(args, &mut i, "a `.s` file or directory path")?;
                collect_asm_with_owner(Path::new(p), None, true, &mut asm_paths)?;
            }
            a if a.starts_with("--startup-asm=") => {
                collect_asm_with_owner(
                    Path::new(&a["--startup-asm=".len()..]),
                    None,
                    true,
                    &mut asm_paths,
                )?;
                i += 1;
            }
            "--code-origin" => {
                let v = next_flag_val(args, &mut i, "an address")?;
                code_origin_override = Some(
                    parse_u16_addr(v)
                        .ok_or_else(|| format!("invalid `--code-origin` address `{v}`"))?,
                );
            }
            a if a.starts_with("--code-origin=") => {
                let v = &a["--code-origin=".len()..];
                code_origin_override = Some(
                    parse_u16_addr(v)
                        .ok_or_else(|| format!("invalid `--code-origin` address `{v}`"))?,
                );
                i += 1;
            }
            "--ram-base" => {
                let v = next_flag_val(args, &mut i, "an address or `auto`")?;
                ram_base_override = Some(parse_ram_base_config(v).ok_or_else(|| {
                    format!("invalid `--ram-base` value `{v}` (expected address or `auto`)")
                })?);
            }
            a if a.starts_with("--ram-base=") => {
                let v = &a["--ram-base=".len()..];
                ram_base_override = Some(parse_ram_base_config(v).ok_or_else(|| {
                    format!("invalid `--ram-base` value `{v}` (expected address or `auto`)")
                })?);
                i += 1;
            }
            "--overlay-load-align" => {
                let v = next_flag_val(args, &mut i, "a byte alignment")?;
                overlay_align_override = Some(parse_overlay_align(v).ok_or_else(|| {
                    format!(
                        "invalid `--overlay-load-align` `{v}` (expected power-of-two byte size)"
                    )
                })?);
            }
            a if a.starts_with("--overlay-load-align=") => {
                let v = &a["--overlay-load-align=".len()..];
                overlay_align_override = Some(parse_overlay_align(v).ok_or_else(|| {
                    format!(
                        "invalid `--overlay-load-align` `{v}` (expected power-of-two byte size)"
                    )
                })?);
                i += 1;
            }
            "--symbol-prefix" => {
                cli_symbol_prefix =
                    Some(next_flag_val(args, &mut i, "a prefix string")?.to_string());
            }
            a if a.starts_with("--symbol-prefix=") => {
                cli_symbol_prefix = Some(a["--symbol-prefix=".len()..].to_string());
                i += 1;
            }
            "--entry-fn" => {
                cli_entry_fn = Some(next_flag_val(args, &mut i, "a function name")?.to_string());
            }
            a if a.starts_with("--entry-fn=") => {
                cli_entry_fn = Some(a["--entry-fn=".len()..].to_string());
                i += 1;
            }
            "--no-startup" => {
                cli_no_startup = Some(true);
                i += 1;
            }
            "--pack-effort=max" | "--pack-effort=fast" => {
                max_pack_effort = arg == "--pack-effort=max";
                i += 1;
            }
            "--overlay-main-reserve" => {
                let raw = next_flag_val(args, &mut i, "a byte count")?;
                let parsed = parse_u16_addr(raw).map(usize::from).ok_or_else(|| {
                    format!("invalid `--overlay-main-reserve` value `{raw}` (expected byte count)")
                })?;
                cli_overlay_main_reserve = Some(parsed);
            }
            a if a.starts_with("--overlay-main-reserve=") => {
                let raw = &a["--overlay-main-reserve=".len()..];
                let parsed = parse_u16_addr(raw).map(usize::from).ok_or_else(|| {
                    format!("invalid `--overlay-main-reserve` value `{raw}` (expected byte count)")
                })?;
                cli_overlay_main_reserve = Some(parsed);
                i += 1;
            }
            "--release" => {
                release = true;
                i += 1;
            }
            "--opt" => {
                cli_opt_goal = Some(parse_opt_goal_str(next_flag_val(
                    args,
                    &mut i,
                    "`speed` or `size`",
                )?)?);
            }
            a if a.starts_with("--opt=") => {
                cli_opt_goal = Some(parse_opt_goal_str(&a["--opt=".len()..])?);
                i += 1;
            }
            "--format" => {
                output_format = parse_format_value(next_flag_val(
                    args,
                    &mut i,
                    "a format name (`bin`, `sdasz80`, or `md`)",
                )?)?;
            }
            a if a.starts_with("--format=") => {
                output_format = parse_format_value(&a["--format=".len()..])?;
                i += 1;
            }
            "--context" => {
                context_mode = true;
                i += 1;
            }
            "--sram-section" => {
                sram_section = Some(
                    next_flag_val(args, &mut i, "an ELF section name (e.g. `.app_ram`)")?
                        .to_string(),
                );
            }
            a if a.starts_with("--sram-section=") => {
                let sec = &a["--sram-section=".len()..];
                if sec.is_empty() {
                    return Err("`--sram-section=` requires a section name".to_string());
                }
                sram_section = Some(sec.to_string());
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
            "--timings" => {
                aun_ir::timings::enable();
                i += 1;
            }
            "--no-cache" => {
                no_cache = true;
                i += 1;
            }
            "--cache-dir" => {
                cache_dir = Some(PathBuf::from(next_flag_val(
                    args,
                    &mut i,
                    "a directory argument",
                )?));
            }
            a if a.starts_with("--cache-dir=") => {
                let dir = &a["--cache-dir=".len()..];
                if dir.is_empty() {
                    return Err("`--cache-dir=` requires a directory argument".to_string());
                }
                cache_dir = Some(PathBuf::from(dir));
                i += 1;
            }
            "--jobs" | "-j" => {
                i += 1;
                let Some(val) = args.get(i) else {
                    return Err("`--jobs` requires `auto`, `0`, or a positive integer".to_string());
                };
                let n = aun_ir::parallel::parse_jobs_spec(val)?;
                aun_ir::parallel::set_jobs(n);
                i += 1;
            }
            a if a.starts_with("--jobs=") => {
                let val = &a["--jobs=".len()..];
                let n = aun_ir::parallel::parse_jobs_spec(val)?;
                aun_ir::parallel::set_jobs(n);
                i += 1;
            }
            a if a.starts_with("-j") && a.len() > 2 => {
                let val = &a[2..];
                let n = aun_ir::parallel::parse_jobs_spec(val)?;
                aun_ir::parallel::set_jobs(n);
                i += 1;
            }
            "--cluster-opt" => {
                let val = next_flag_val(args, &mut i, "`auto`, `on`, or `off`")?;
                cluster_opt = Some(aun_ir::cluster::parse_cluster_opt_mode(val)?);
            }
            a if a.starts_with("--cluster-opt=") => {
                let val = &a["--cluster-opt=".len()..];
                cluster_opt = Some(aun_ir::cluster::parse_cluster_opt_mode(val)?);
                i += 1;
            }
            a if a.starts_with("--checks=") => {
                explicit_checks = Some(a["--checks=".len()..].to_string());
                i += 1;
            }
            a if a.starts_with('-') => {
                return Err(format!("unknown option `{a}` for `aun build`"));
            }
            file => {
                let p = Path::new(file);
                match p
                    .extension()
                    .and_then(|e| e.to_str())
                    .map(|s| s.to_ascii_lowercase())
                    .as_deref()
                {
                    Some("s" | "asm") => asm_paths.push(AsmInput {
                        path: file.to_string(),
                        owner_state: None,
                        is_startup: false,
                    }),
                    Some("toml") => {
                        parse_aun_toml(
                            p,
                            &mut source_paths,
                            None,
                            &mut asm_paths,
                            &mut asm_include_dirs,
                            &mut code_origin_override,
                            &mut ram_base_override,
                            &mut overlay_align_override,
                            &mut toml_overlay_main_reserve,
                            &mut toml_symbol_prefix,
                            &mut toml_entry_fn,
                            &mut toml_no_startup,
                            &mut toml_opt_cfg,
                            &mut toml_stack_contract,
                        )?;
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
    opts.max_pack_effort = max_pack_effort;
    if let Some(addr) = code_origin_override {
        opts.code_origin = addr;
    }
    match ram_base_override {
        Some(RamBaseConfig::Fixed(addr)) => {
            opts.ram_base = addr;
            opts.auto_ram_base = false;
        }
        Some(RamBaseConfig::Auto) => opts.auto_ram_base = true,
        None => {}
    }
    if let Some(align) = overlay_align_override {
        opts.overlay_load_align = align;
    }
    if let Some(reserve) = cli_overlay_main_reserve.or(toml_overlay_main_reserve) {
        opts.overlay_main_reserve = reserve;
    }
    opts.symbol_prefix = cli_symbol_prefix
        .or(toml_symbol_prefix)
        .filter(|s| !s.is_empty());
    opts.no_startup = cli_no_startup.or(toml_no_startup).unwrap_or(false);
    opts.stack_contract = toml_stack_contract;
    if let Some(list) = explicit_checks {
        apply_checks_list(&mut opts, &list)?;
    }

    if source_paths.is_empty() {
        return Err("`aun build` requires at least one `.aun` source file".to_string());
    }
    if output_format == OutputFormat::Sdasz80 && !asm_paths.is_empty() {
        return Err(
            "external .s inputs are only supported with --format bin (for --format sdasz80, link .rel files with sdldz80)".to_string(),
        );
    }

    Ok(BuildArgs {
        out_dir,
        source_paths,
        asm_paths,
        asm_include_dirs,
        code_origin_override,
        cli_opt_goal,
        toml_opt_cfg,
        entry_fn: cli_entry_fn.or(toml_entry_fn).filter(|s| !s.is_empty()),
        msg_format,
        release,
        output_format,
        context_mode,
        sram_section,
        memory_report,
        memory_report_full,
        no_cache,
        cache_dir,
        cluster_opt,
        opts,
    })
}

fn resolve_entry_fn(program: &mut aun_ir::IrProgram, entry_name: &str) -> Result<(), String> {
    let target_fn = program
        .functions
        .iter()
        .find(|f| {
            !f.is_test && (f.name == entry_name || f.export_name.as_deref() == Some(entry_name))
        })
        .ok_or_else(|| format!("entry_fn `{entry_name}` not found in program"))?;
    if let Some(prev_id) = program.entry_fn
        && prev_id != target_fn.id
    {
        let prev_name = program
            .functions
            .get(prev_id as usize)
            .map(|f| f.name.as_str())
            .unwrap_or("<unknown>");
        return Err(format!(
            "conflicting entry point: `#[entry]` on `{prev_name}` vs `entry_fn = \"{entry_name}\"`"
        ));
    }
    program.entry_fn = Some(target_fn.id);
    Ok(())
}

fn ensure_out_dir(out_dir: &Path) -> Result<(), String> {
    fs::create_dir_all(out_dir).map_err(|e| {
        format!(
            "failed to create output directory `{}`: {e}",
            out_dir.display()
        )
    })
}

fn write_output_file(path: &Path, bytes: &[u8]) -> Result<(), String> {
    fs::write(path, bytes).map_err(|e| format!("failed to write `{}`: {e}", path.display()))
}

fn build_mcs51(
    program: &aun_ir::IrProgram,
    opts: &aun_z80::CompileOptions,
    release: bool,
    code_origin_override: Option<u16>,
    out_dir: &Path,
    stem: &str,
) -> ExitCode {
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
    let out = match aun_mcs51::compile_mcs51(program, mcs_opts) {
        Ok(o) => o,
        Err(err) => {
            docs::print_backend_error(&err);
            return ExitCode::FAILURE;
        }
    };
    if let Err(e) = ensure_out_dir(out_dir) {
        eprintln!("error: {e}");
        return ExitCode::FAILURE;
    }
    let bin_path = out_dir.join(format!("{stem}.bin"));
    let ihx_path = out_dir.join(format!("{stem}.ihx"));
    let elf_path = out_dir.join(format!("{stem}.elf"));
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
        (&elf_path, out.elf_bytes.as_slice()),
        (&asm_path, out.asm_listing.as_bytes()),
        (&sym_path, sym_txt.as_bytes()),
    ] {
        if let Err(e) = write_output_file(file_path, bytes) {
            eprintln!("error: {e}");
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
    println!("  elf: {}", elf_path.display());
    println!("  asm: {}", asm_path.display());
    println!("  sym: {}", sym_path.display());
    ExitCode::SUCCESS
}

fn build_mos6502(
    program: &aun_ir::IrProgram,
    opts: &aun_z80::CompileOptions,
    release: bool,
    code_origin_override: Option<u16>,
    out_dir: &Path,
    stem: &str,
) -> ExitCode {
    let mut m65_opts = if release {
        aun_6502::CompileOptions::release()
    } else {
        aun_6502::CompileOptions::debug()
    };
    m65_opts.check_bounds = opts.check_bounds;
    m65_opts.check_transitions = opts.check_transitions;
    m65_opts.check_overflow = opts.check_overflow;
    m65_opts.check_bank = opts.check_bank;
    m65_opts.check_asserts = opts.check_asserts;
    m65_opts.check_range = opts.check_range;
    if let Some(addr) = code_origin_override {
        m65_opts.code_origin = addr;
    }
    // Emit `.nes` for `mos6502(rp2a03)` or `.pce` for `mos6502(huc6280)`.
    match program.target.as_ref().and_then(|t| t.resolved_cpu().ok()) {
        Some(aun_ir::TargetCpu::Mos6502(aun_ir::Mos6502Variant::Rp2a03)) => {
            m65_opts.nes_header = Some(aun_link::NesHeaderConfig::nrom_32k(0));
        }
        Some(aun_ir::TargetCpu::Mos6502(aun_ir::Mos6502Variant::HuC6280)) => {
            m65_opts.pce_header = Some(aun_link::PceHeaderConfig::default());
        }
        _ => {}
    }
    let out = match aun_6502::compile_mos6502(program, m65_opts) {
        Ok(o) => o,
        Err(err) => {
            docs::print_backend_error(&err);
            return ExitCode::FAILURE;
        }
    };
    if let Err(e) = ensure_out_dir(out_dir) {
        eprintln!("error: {e}");
        return ExitCode::FAILURE;
    }
    let bin_path = out_dir.join(format!("{stem}.bin"));
    let elf_path = out_dir.join(format!("{stem}.elf"));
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
        (&elf_path, out.elf_bytes.as_slice()),
        (&asm_path, out.asm_listing.as_bytes()),
        (&sym_path, sym_txt.as_bytes()),
    ] {
        if let Err(e) = write_output_file(file_path, bytes) {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    }
    let nes_path = if let Some(ref nes) = out.nes_rom {
        let p = out_dir.join(format!("{stem}.nes"));
        if let Err(e) = write_output_file(&p, nes) {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
        Some(p)
    } else {
        None
    };
    let pce_path = if let Some(ref pce) = out.pce_rom {
        let p = out_dir.join(format!("{stem}.pce"));
        if let Err(e) = write_output_file(&p, pce) {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
        Some(p)
    } else {
        None
    };
    println!(
        "aun build (mos6502/{:?}): {} bytes (ZP {} B, RAM {} B, max stack {} B)",
        out.variant,
        out.resident_bin.len(),
        out.zp_bytes,
        out.ram_bytes,
        out.max_stack_bytes
    );
    if let Some(p) = nes_path {
        println!("  nes: {}", p.display());
    }
    if let Some(p) = pce_path {
        println!("  pce: {}", p.display());
    }
    println!("  bin: {}", bin_path.display());
    println!("  elf: {}", elf_path.display());
    println!("  asm: {}", asm_path.display());
    println!("  sym: {}", sym_path.display());
    ExitCode::SUCCESS
}

fn build_wdc65816(
    program: &aun_ir::IrProgram,
    opts: &aun_z80::CompileOptions,
    release: bool,
    code_origin_override: Option<u16>,
    out_dir: &Path,
    stem: &str,
) -> ExitCode {
    let mut s_opts = if release {
        aun_65816::CompileOptions::release()
    } else {
        aun_65816::CompileOptions::debug()
    };
    s_opts.check_bounds = opts.check_bounds;
    s_opts.check_transitions = opts.check_transitions;
    s_opts.check_overflow = opts.check_overflow;
    s_opts.check_bank = opts.check_bank;
    s_opts.check_asserts = opts.check_asserts;
    s_opts.check_range = opts.check_range;
    if let Some(addr) = code_origin_override {
        s_opts.code_origin = addr;
    }
    if matches!(
        program.target.as_ref().and_then(|t| t.resolved_cpu().ok()),
        Some(aun_ir::TargetCpu::Wdc65816(
            aun_ir::Wdc65816Variant::Ricoh5a22
        ))
    ) {
        s_opts.sfc_header = Some(aun_link::SfcHeaderConfig::lorom_32k(
            stem.to_ascii_uppercase(),
        ));
    }
    let out = match aun_65816::compile_wdc65816(program, s_opts) {
        Ok(o) => o,
        Err(err) => {
            docs::print_backend_error(&err);
            return ExitCode::FAILURE;
        }
    };
    if let Err(e) = ensure_out_dir(out_dir) {
        eprintln!("error: {e}");
        return ExitCode::FAILURE;
    }
    let bin_path = out_dir.join(format!("{stem}.bin"));
    let elf_path = out_dir.join(format!("{stem}.elf"));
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
        (&elf_path, out.elf_bytes.as_slice()),
        (&asm_path, out.asm_listing.as_bytes()),
        (&sym_path, sym_txt.as_bytes()),
    ] {
        if let Err(e) = write_output_file(file_path, bytes) {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    }
    let sfc_path = if let Some(ref sfc) = out.sfc_rom {
        let p = out_dir.join(format!("{stem}.sfc"));
        if let Err(e) = write_output_file(&p, sfc) {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
        Some(p)
    } else {
        None
    };
    println!(
        "aun build (wdc65816/{:?}): {} bytes (DP {} B, WRAM {} B, max stack {} B)",
        out.variant,
        out.resident_bin.len(),
        out.dp_bytes,
        out.ram_bytes,
        out.max_stack_bytes
    );
    if let Some(p) = sfc_path {
        println!("  sfc: {}", p.display());
    }
    println!("  bin: {}", bin_path.display());
    println!("  elf: {}", elf_path.display());
    println!("  asm: {}", asm_path.display());
    println!("  sym: {}", sym_path.display());
    ExitCode::SUCCESS
}

fn build_spc700(
    program: &aun_ir::IrProgram,
    opts: &aun_z80::CompileOptions,
    release: bool,
    code_origin_override: Option<u16>,
    out_dir: &Path,
    stem: &str,
) -> ExitCode {
    let mut spc_opts = if release {
        aun_spc700::CompileOptions::release()
    } else {
        aun_spc700::CompileOptions::debug()
    };
    spc_opts.check_bounds = opts.check_bounds;
    spc_opts.check_transitions = opts.check_transitions;
    spc_opts.check_overflow = opts.check_overflow;
    spc_opts.check_bank = opts.check_bank;
    spc_opts.check_asserts = opts.check_asserts;
    spc_opts.check_range = opts.check_range;
    if let Some(addr) = code_origin_override {
        spc_opts.code_origin = addr;
    }
    spc_opts.spc_header = Some(aun_link::SpcHeaderConfig::new(
        stem.to_ascii_uppercase(),
        spc_opts.code_origin,
    ));
    let out = match aun_spc700::compile_spc700(program, spc_opts) {
        Ok(o) => o,
        Err(err) => {
            docs::print_backend_error(&err);
            return ExitCode::FAILURE;
        }
    };
    if let Err(e) = ensure_out_dir(out_dir) {
        eprintln!("error: {e}");
        return ExitCode::FAILURE;
    }
    let bin_path = out_dir.join(format!("{stem}.bin"));
    let elf_path = out_dir.join(format!("{stem}.elf"));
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
        (&elf_path, out.elf_bytes.as_slice()),
        (&asm_path, out.asm_listing.as_bytes()),
        (&sym_path, sym_txt.as_bytes()),
    ] {
        if let Err(e) = write_output_file(file_path, bytes) {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    }
    let spc_path = if let Some(ref spc) = out.spc_file {
        let p = out_dir.join(format!("{stem}.spc"));
        if let Err(e) = write_output_file(&p, spc) {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
        Some(p)
    } else {
        None
    };
    println!(
        "aun build (spc700): {} bytes (DP {} B, ARAM {} B, max stack {} B)",
        out.resident_bin.len(),
        out.dp_bytes,
        out.aram_bytes,
        out.max_stack_bytes
    );
    if let Some(p) = spc_path {
        println!("  spc: {}", p.display());
    }
    println!("  bin: {}", bin_path.display());
    println!("  elf: {}", elf_path.display());
    println!("  asm: {}", asm_path.display());
    println!("  sym: {}", sym_path.display());
    ExitCode::SUCCESS
}

fn build_arm(
    program: &aun_ir::IrProgram,
    opts: &aun_z80::CompileOptions,
    release: bool,
    out_dir: &Path,
    stem: &str,
) -> ExitCode {
    let mut arm_opts = if release {
        aun_arm::CompileOptions::release()
    } else {
        aun_arm::CompileOptions::debug()
    };
    arm_opts.check_bounds = opts.check_bounds;
    arm_opts.check_transitions = opts.check_transitions;
    arm_opts.check_overflow = opts.check_overflow;
    arm_opts.check_bank = opts.check_bank;
    arm_opts.check_asserts = opts.check_asserts;
    arm_opts.check_range = opts.check_range;
    let out = match aun_arm::compile_arm(program, arm_opts) {
        Ok(o) => o,
        Err(err) => {
            docs::print_backend_error(&err);
            return ExitCode::FAILURE;
        }
    };
    if let Err(e) = ensure_out_dir(out_dir) {
        eprintln!("error: {e}");
        return ExitCode::FAILURE;
    }
    let bin_path = out_dir.join(format!("{stem}.bin"));
    let uf2_path = out_dir.join(format!("{stem}.uf2"));
    let elf_path = out_dir.join(format!("{stem}.elf"));
    let asm_path = out_dir.join(format!("{stem}.asm"));
    let sym_path = out_dir.join(format!("{stem}.sym"));
    let mut sym_txt = String::new();
    let mut syms: Vec<(&String, &u32)> = out.symbols.iter().collect();
    syms.sort_by(|a, b| a.1.cmp(b.1).then_with(|| a.0.cmp(b.0)));
    for (name, addr) in syms {
        sym_txt.push_str(&format!("{addr:08X} {name}\n"));
    }
    if let Err(e) = write_output_file(&bin_path, &out.resident_bin) {
        eprintln!("error: {e}");
        return ExitCode::FAILURE;
    }
    for (name, bytes) in &out.overlay_images {
        if let Err(e) =
            write_output_file(&out_dir.join(format!("{stem}.overlay.{name}.bin")), bytes)
        {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    }
    if let Some(ref uf2) = out.uf2_bytes
        && let Err(e) = write_output_file(&uf2_path, uf2)
    {
        eprintln!("error: {e}");
        return ExitCode::FAILURE;
    }
    if let Err(e) = write_output_file(&elf_path, &out.elf_bytes) {
        eprintln!("error: {e}");
        return ExitCode::FAILURE;
    }
    if let Err(e) = write_output_file(&asm_path, out.asm_listing.as_bytes()) {
        eprintln!("error: {e}");
        return ExitCode::FAILURE;
    }
    if let Err(e) = write_output_file(&sym_path, sym_txt.as_bytes()) {
        eprintln!("error: {e}");
        return ExitCode::FAILURE;
    }
    println!(
        "built arm({:?}): {} ({} B XIP, {} B SRAM code, {} B SRAM data, {} B max stack)",
        out.variant,
        uf2_path.display(),
        out.xip_used_bytes,
        out.sram_code_bytes,
        out.sram_data_bytes,
        out.max_stack_bytes,
    );
    ExitCode::SUCCESS
}

fn build_aarch64(
    program: &aun_ir::IrProgram,
    opts: &aun_z80::CompileOptions,
    release: bool,
    output_format: OutputFormat,
    context_mode: bool,
    out_dir: &Path,
    stem: &str,
) -> ExitCode {
    let dialect = match output_format {
        OutputFormat::ElfS => aun_aarch64::AsmDialect::Elf,
        OutputFormat::DarwinS | OutputFormat::Bin => aun_aarch64::AsmDialect::Darwin,
        other => {
            eprintln!(
                "error: unsupported `--format {:?}` for `aarch64` (expected `darwin-s` or `elf-s`)",
                other
            );
            return ExitCode::FAILURE;
        }
    };
    let state_model = if context_mode {
        aun_aarch64::StateModel::Context
    } else {
        aun_aarch64::StateModel::StaticBss
    };
    let a64_opts = aun_aarch64::CompileOptions {
        release,
        dialect,
        state_model,
        module_name: stem.to_string(),
        check_overflow: opts.check_overflow,
        check_bounds: opts.check_bounds,
        check_transitions: opts.check_transitions,
        check_bank: opts.check_bank,
        check_asserts: opts.check_asserts,
        check_range: opts.check_range,
    };
    let out = match aun_aarch64::compile_aarch64(program, a64_opts) {
        Ok(o) => o,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    };
    if let Err(e) = ensure_out_dir(out_dir) {
        eprintln!("error: {e}");
        return ExitCode::FAILURE;
    }
    let asm_path = out_dir.join(format!("{stem}.s"));
    let hdr_path = out_dir.join(format!("{stem}.h"));
    if let Err(e) = write_output_file(&asm_path, out.asm_listing.as_bytes()) {
        eprintln!("error: {e}");
        return ExitCode::FAILURE;
    }
    if let Err(e) = write_output_file(&hdr_path, out.c_header.as_bytes()) {
        eprintln!("error: {e}");
        return ExitCode::FAILURE;
    }
    println!(
        "built aarch64({:?}, {:?}, {:?}): {}, {} ({} B state, {} B max stack)",
        out.variant,
        out.dialect,
        out.state_model,
        asm_path.display(),
        hdr_path.display(),
        out.state_size_bytes,
        out.max_stack_bytes,
    );
    ExitCode::SUCCESS
}

#[allow(clippy::too_many_arguments)]
fn build_pi32v2(
    program: &aun_ir::IrProgram,
    opts: &aun_z80::CompileOptions,
    release: bool,
    output_format: OutputFormat,
    context_mode: bool,
    sram_section: Option<&str>,
    out_dir: &Path,
    stem: &str,
) -> ExitCode {
    match output_format {
        OutputFormat::ElfS | OutputFormat::Bin => {}
        other => {
            eprintln!(
                "error: unsupported `--format {:?}` for `pi32v2` (omit `--format` or pass `elf-s`)",
                other
            );
            return ExitCode::FAILURE;
        }
    }
    let state_model = if context_mode {
        aun_pi32v2::StateModel::Context
    } else {
        aun_pi32v2::StateModel::StaticBss
    };
    let pi_opts = aun_pi32v2::CompileOptions {
        release,
        state_model,
        module_name: stem.to_string(),
        sram_section: sram_section.map(str::to_string),
        check_overflow: opts.check_overflow,
        check_bounds: opts.check_bounds,
        check_transitions: opts.check_transitions,
        check_bank: opts.check_bank,
        check_asserts: opts.check_asserts,
        check_range: opts.check_range,
    };
    let out = match aun_pi32v2::compile_pi32v2(program, pi_opts) {
        Ok(o) => o,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    };
    if let Err(e) = ensure_out_dir(out_dir) {
        eprintln!("error: {e}");
        return ExitCode::FAILURE;
    }
    let asm_path = out_dir.join(format!("{stem}.s"));
    let hdr_path = out_dir.join(format!("{stem}.h"));
    if let Err(e) = write_output_file(&asm_path, out.asm_listing.as_bytes()) {
        eprintln!("error: {e}");
        return ExitCode::FAILURE;
    }
    if let Err(e) = write_output_file(&hdr_path, out.c_header.as_bytes()) {
        eprintln!("error: {e}");
        return ExitCode::FAILURE;
    }
    println!(
        "built pi32v2({:?}, {:?}): {}, {} ({} B state, {} B max stack)",
        out.variant,
        out.state_model,
        asm_path.display(),
        hdr_path.display(),
        out.state_size_bytes,
        out.max_stack_bytes,
    );
    ExitCode::SUCCESS
}

fn build_wasm(
    program: &aun_ir::IrProgram,
    opts: &aun_z80::CompileOptions,
    release: bool,
    output_format: OutputFormat,
    context_mode: bool,
    out_dir: &Path,
    stem: &str,
) -> ExitCode {
    let fmt = match output_format {
        OutputFormat::Bin | OutputFormat::Wasm => aun_wasm::WasmOutputFormat::Standalone,
        OutputFormat::WasmObj => aun_wasm::WasmOutputFormat::RelocatableObj,
        other => {
            eprintln!(
                "error: unsupported `--format {:?}` for `wasm32` (expected `wasm` or `wasm-o`)",
                other
            );
            return ExitCode::FAILURE;
        }
    };
    let state_model = if context_mode {
        aun_wasm::StateModel::Context
    } else {
        aun_wasm::StateModel::StaticBss
    };
    let wasm_opts = aun_wasm::CompileOptions {
        release,
        state_model,
        format: fmt,
        module_stem: stem.to_string(),
        check_overflow: opts.check_overflow,
        check_bounds: opts.check_bounds,
        check_transitions: opts.check_transitions,
        check_bank: opts.check_bank,
        check_asserts: opts.check_asserts,
        check_range: opts.check_range,
    };
    let out = match aun_wasm::compile_wasm(program, wasm_opts) {
        Ok(o) => o,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    };
    if let Err(e) = ensure_out_dir(out_dir) {
        eprintln!("error: {e}");
        return ExitCode::FAILURE;
    }
    let hdr_path = out_dir.join(format!("{stem}.h"));
    if let Err(e) = write_output_file(&hdr_path, out.c_header.as_bytes()) {
        eprintln!("error: {e}");
        return ExitCode::FAILURE;
    }
    match fmt {
        aun_wasm::WasmOutputFormat::Standalone => {
            let wasm_path = out_dir.join(format!("{stem}.wasm"));
            let wat_path = out_dir.join(format!("{stem}.wat"));
            let dts_path = out_dir.join(format!("{stem}.d.ts"));
            for (p, data) in [
                (&wasm_path, out.wasm_bytes.as_slice()),
                (&wat_path, out.wat_text.as_bytes()),
                (&dts_path, out.dts_text.as_bytes()),
            ] {
                if let Err(e) = write_output_file(p, data) {
                    eprintln!("error: {e}");
                    return ExitCode::FAILURE;
                }
            }
            println!(
                "built wasm32({:?}, {:?}): {} ({} B), {}, {}, {} ({} B state, {} pages)",
                out.variant,
                out.state_model,
                wasm_path.display(),
                out.wasm_bytes.len(),
                wat_path.display(),
                dts_path.display(),
                hdr_path.display(),
                out.state_bytes,
                out.initial_pages,
            );
        }
        aun_wasm::WasmOutputFormat::RelocatableObj => {
            let obj_path = out_dir.join(format!("{stem}.o"));
            let rs_path = out_dir.join(format!("{stem}.rs"));
            for (p, data) in [
                (&obj_path, out.wasm_bytes.as_slice()),
                (&rs_path, out.rust_ffi.as_bytes()),
            ] {
                if let Err(e) = write_output_file(p, data) {
                    eprintln!("error: {e}");
                    return ExitCode::FAILURE;
                }
            }
            println!(
                "built wasm32({:?}, {:?}, relocatable): {} ({} B), {}, {} ({} B state)",
                out.variant,
                out.state_model,
                obj_path.display(),
                out.wasm_bytes.len(),
                rs_path.display(),
                hdr_path.display(),
                out.state_bytes,
            );
        }
    }
    ExitCode::SUCCESS
}

fn build_m68k(
    program: &aun_ir::IrProgram,
    opts: &aun_z80::CompileOptions,
    release: bool,
    code_origin_override: Option<u32>,
    output_format: OutputFormat,
    out_dir: &Path,
    stem: &str,
) -> ExitCode {
    let mut m68_opts = if release {
        aun_m68k::CompileOptions::release()
    } else {
        aun_m68k::CompileOptions::debug()
    };
    m68_opts.check_bounds = opts.check_bounds;
    m68_opts.check_transitions = opts.check_transitions;
    m68_opts.check_overflow = opts.check_overflow;
    m68_opts.check_bank = opts.check_bank;
    m68_opts.check_asserts = opts.check_asserts;
    m68_opts.check_range = opts.check_range;
    if let Some(addr) = code_origin_override {
        m68_opts.code_origin = addr;
    }
    if output_format == OutputFormat::Md {
        m68_opts.md_header = Some(aun_link::MdHeaderConfig::new(stem.to_ascii_uppercase()));
    }
    let out = match aun_m68k::compile_m68k(program, m68_opts) {
        Ok(o) => o,
        Err(err) => {
            docs::print_backend_error(&err);
            return ExitCode::FAILURE;
        }
    };
    if let Err(e) = ensure_out_dir(out_dir) {
        eprintln!("error: {e}");
        return ExitCode::FAILURE;
    }
    let bin_path = out_dir.join(format!("{stem}.bin"));
    let elf_path = out_dir.join(format!("{stem}.elf"));
    let asm_path = out_dir.join(format!("{stem}.asm"));
    let sym_path = out_dir.join(format!("{stem}.sym"));
    let mut sym_txt = String::new();
    let mut syms: Vec<(&String, &u32)> = out.symbols.iter().collect();
    syms.sort_by(|a, b| a.1.cmp(b.1).then_with(|| a.0.cmp(b.0)));
    for (name, addr) in syms {
        sym_txt.push_str(&format!("{addr:06X} {name}\n"));
    }
    for (file_path, bytes) in [
        (&bin_path, out.resident_bin.as_slice()),
        (&elf_path, out.elf_bytes.as_slice()),
        (&asm_path, out.asm_listing.as_bytes()),
        (&sym_path, sym_txt.as_bytes()),
    ] {
        if let Err(e) = write_output_file(file_path, bytes) {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    }
    let md_path = if let Some(ref md) = out.md_rom {
        let p = out_dir.join(format!("{stem}.md"));
        if let Err(e) = write_output_file(&p, md) {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
        Some(p)
    } else {
        None
    };
    println!(
        "aun build (m68k/{:?}): {} bytes (RAM {} B, max stack {} B)",
        out.variant,
        out.resident_bin.len(),
        out.ram_bytes,
        out.max_stack_bytes
    );
    if let Some(p) = md_path {
        println!("  md:  {}", p.display());
    }
    println!("  bin: {}", bin_path.display());
    println!("  elf: {}", elf_path.display());
    println!("  asm: {}", asm_path.display());
    println!("  sym: {}", sym_path.display());
    ExitCode::SUCCESS
}

fn build_i8086(
    program: &aun_ir::IrProgram,
    opts: &aun_z80::CompileOptions,
    release: bool,
    code_origin_override: Option<u16>,
    output_format: OutputFormat,
    out_dir: &Path,
    stem: &str,
) -> ExitCode {
    let mut x86_opts = if release {
        aun_i8086::CompileOptions::release()
    } else {
        aun_i8086::CompileOptions::debug()
    };
    x86_opts.check_bounds = opts.check_bounds;
    x86_opts.check_transitions = opts.check_transitions;
    x86_opts.check_overflow = opts.check_overflow;
    x86_opts.check_bank = opts.check_bank;
    x86_opts.check_asserts = opts.check_asserts;
    x86_opts.check_range = opts.check_range;
    if let Some(addr) = code_origin_override {
        x86_opts.code_origin = addr;
    }
    if output_format == OutputFormat::Com {
        x86_opts.emit_dos_com = true;
    }
    let out = match aun_i8086::compile_i8086(program, x86_opts) {
        Ok(o) => o,
        Err(err) => {
            docs::print_backend_error(&err);
            return ExitCode::FAILURE;
        }
    };
    if let Err(e) = ensure_out_dir(out_dir) {
        eprintln!("error: {e}");
        return ExitCode::FAILURE;
    }
    let bin_path = out_dir.join(format!("{stem}.bin"));
    let elf_path = out_dir.join(format!("{stem}.elf"));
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
        (&elf_path, out.elf_bytes.as_slice()),
        (&asm_path, out.asm_listing.as_bytes()),
        (&sym_path, sym_txt.as_bytes()),
    ] {
        if let Err(e) = write_output_file(file_path, bytes) {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    }
    let com_path = if let Some(ref com) = out.dos_com {
        let p = out_dir.join(format!("{stem}.com"));
        if let Err(e) = write_output_file(&p, com) {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
        Some(p)
    } else {
        None
    };
    println!(
        "aun build (i8086/{:?}): {} bytes (RAM {} B, max stack {} B)",
        out.variant,
        out.resident_bin.len(),
        out.ram_bytes,
        out.max_stack_bytes
    );
    if let Some(p) = com_path {
        println!("  com: {}", p.display());
    }
    println!("  bin: {}", bin_path.display());
    println!("  elf: {}", elf_path.display());
    println!("  asm: {}", asm_path.display());
    println!("  sym: {}", sym_path.display());
    ExitCode::SUCCESS
}

fn build_sdasz80(
    program: &aun_ir::IrProgram,
    opts: &aun_z80::CompileOptions,
    out_dir: &Path,
    stem: &str,
) -> ExitCode {
    let (sdas, ram_bytes, max_stack) =
        match aun_z80::compile_z80_sdasz80(stem, program, opts.clone()) {
            Ok(res) => res,
            Err(err) => {
                docs::print_backend_error(&err);
                return ExitCode::FAILURE;
            }
        };
    for unknown in &max_stack.unknowns {
        eprintln!(
            "warning: stack upper bound unresolved for {}: {}",
            unknown.symbol, unknown.reason
        );
    }
    if let Err(e) = ensure_out_dir(out_dir) {
        eprintln!("error: {e}");
        return ExitCode::FAILURE;
    }
    let s_path = out_dir.join(format!("{stem}.s"));
    if let Err(e) = write_output_file(&s_path, sdas.as_bytes()) {
        eprintln!("error: {e}");
        return ExitCode::FAILURE;
    }
    let inc_path = match aun_z80::collect_sdasz80_layout_equates(program, opts) {
        Ok(eqs) if !eqs.is_empty() => {
            let p = out_dir.join(format!("{stem}.layout.inc"));
            if let Err(e) = write_output_file(&p, format_layout_inc(&eqs).as_bytes()) {
                eprintln!("error: {e}");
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
    ExitCode::SUCCESS
}

fn load_and_prune_external_asms(
    program: &mut aun_ir::IrProgram,
    asm_paths: &[AsmInput],
    asm_include_dirs: &[PathBuf],
    symbol_prefix: Option<&str>,
) -> Result<Vec<aun_z80::ExternalAsm>, String> {
    let mut ext_asms = Vec::with_capacity(asm_paths.len());
    for spec in asm_paths {
        let txt = load_external_asm(Path::new(&spec.path), asm_include_dirs)?;
        ext_asms.push(aun_z80::ExternalAsm {
            name: Path::new(&spec.path)
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_else(|| spec.path.clone()),
            source: txt,
            owner_state: spec.owner_state.clone(),
            is_startup: spec.is_startup,
        });
    }

    let mut ext_referenced_syms: std::collections::HashSet<String> =
        std::collections::HashSet::new();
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
    let eliminated =
        aun_ir::opt::eliminate_dead_whole_program_bin(program, &ext_referenced_syms, symbol_prefix);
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
    Ok(ext_asms)
}

fn build_z80_bin(
    src: &str,
    path: &str,
    program: &mut aun_ir::IrProgram,
    parsed: &BuildArgs,
    mut opts: aun_z80::CompileOptions,
    out_dir: &Path,
    stem: &str,
) -> ExitCode {
    let ext_asms = match load_and_prune_external_asms(
        program,
        &parsed.asm_paths,
        &parsed.asm_include_dirs,
        opts.symbol_prefix.as_deref(),
    ) {
        Ok(asms) => asms,
        Err(err) => {
            eprintln!("error: {err}");
            return ExitCode::FAILURE;
        }
    };

    opts.allow_budget_overflow = parsed.memory_report;
    let out = match aun_z80::compile_z80_with_external_asms(program, &ext_asms, opts) {
        Ok(o) => o,
        Err(err) => {
            docs::print_backend_error(&err);
            return ExitCode::FAILURE;
        }
    };
    for warning in &out.memory_report.layout_warnings {
        eprintln!("warning: {warning}");
    }
    if parsed.memory_report {
        print!(
            "{}",
            aun_z80::format_memory_report_full(&out.memory_report, parsed.memory_report_full)
        );
        if !out.memory_report.budget_errors.is_empty() {
            for err in &out.memory_report.budget_errors {
                docs::print_backend_error(err);
            }
            return ExitCode::FAILURE;
        }
    }

    if let Err(e) = ensure_out_dir(out_dir) {
        eprintln!("error: {e}");
        return ExitCode::FAILURE;
    }

    let bin_path = out_dir.join(format!("{stem}.bin"));
    let elf_path = out_dir.join(format!("{stem}.elf"));
    let asm_path = out_dir.join(format!("{stem}.asm"));
    let sym_path = out_dir.join(format!("{stem}.sym"));
    let manifest_path = out_dir.join(format!("{stem}.manifest.json"));

    let sym_content = format_sym_file(path, src, program, &out);
    let manifest_content = format_manifest_json(path, src, program, &out);

    for (file_path, bytes) in [
        (&bin_path, out.resident_bin.as_slice()),
        (&elf_path, out.elf_bytes.as_slice()),
        (&asm_path, out.asm_listing.as_bytes()),
        (&sym_path, sym_content.as_bytes()),
        (&manifest_path, manifest_content.as_bytes()),
    ] {
        if let Err(e) = write_output_file(file_path, bytes) {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    }
    for ovl in &out.overlays {
        let ovl_stem = overlay_file_stem(ovl, &out.overlays);
        let ovl_bin = out_dir.join(format!("{ovl_stem}.bin"));
        let ovl_asm = out_dir.join(format!("{ovl_stem}.asm"));
        if let Err(e) = write_output_file(&ovl_bin, &ovl.bin)
            .and_then(|()| write_output_file(&ovl_asm, ovl.asm_listing.as_bytes()))
        {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    }
    let has_inc = if !out.asm_layout_equates.is_empty() {
        let p = out_dir.join(format!("{stem}.layout.inc"));
        if let Err(e) = write_output_file(&p, format_layout_inc(&out.asm_layout_equates).as_bytes())
        {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
        true
    } else {
        false
    };

    println!(
        "aun build: {} bytes ({} T-states, RAM {} bytes, max stack {} bytes, {} overlay(s))",
        out.resident_bin.len(),
        out.total_tstates,
        out.ram_bytes,
        out.stack_analysis,
        out.overlays.len()
    );
    println!(
        "  bin:      {}",
        parsed.out_dir.join(format!("{stem}.bin")).display()
    );
    println!(
        "  asm:      {}",
        parsed.out_dir.join(format!("{stem}.asm")).display()
    );
    println!(
        "  sym:      {}",
        parsed.out_dir.join(format!("{stem}.sym")).display()
    );
    println!(
        "  manifest: {}",
        parsed
            .out_dir
            .join(format!("{stem}.manifest.json"))
            .display()
    );
    if has_inc {
        println!(
            "  inc:      {}",
            parsed.out_dir.join(format!("{stem}.layout.inc")).display()
        );
    }
    ExitCode::SUCCESS
}

fn compute_level1_build_key(
    src: &str,
    path: &str,
    stem: &str,
    target_arch: aun_ir::TargetArch,
    program: &aun_ir::IrProgram,
    parsed: &BuildArgs,
) -> Option<String> {
    let mut h = aun_ir::disk_cache::Sha256::new();
    h.update_str("aun-build-cache-v1");
    h.update_str(aun_ir::disk_cache::compiler_fingerprint());
    h.update_str(stem);
    h.update_str(path);
    h.update_str(src);
    h.update_str(&format!("{target_arch:?}"));
    h.update_bool(parsed.release);
    h.update_str(&format!("{:?}", parsed.output_format));
    h.update_bool(parsed.code_origin_override.is_some());
    if let Some(v) = parsed.code_origin_override {
        h.update_u16(v);
    }
    h.update_str(parsed.entry_fn.as_deref().unwrap_or(""));
    h.update_bool(parsed.context_mode);
    h.update_str(parsed.sram_section.as_deref().unwrap_or(""));
    let effective_cluster_opt = parsed
        .cluster_opt
        .unwrap_or_else(aun_ir::cluster::active_cluster_opt_mode);
    h.update_str(&format!("{effective_cluster_opt:?}"));

    // CompileOptions
    let o = &parsed.opts;
    h.update_bool(o.release);
    h.update_bool(o.check_bounds);
    h.update_bool(o.check_transitions);
    h.update_bool(o.check_overflow);
    h.update_bool(o.check_bank);
    h.update_bool(o.check_asserts);
    h.update_bool(o.check_range);
    h.update_u16(o.code_origin);
    h.update_u16(o.ram_base);
    h.update_bool(o.auto_ram_base);
    h.update_bool(o.max_pack_effort);
    h.update_u16(o.overlay_load_align);
    h.update_u64(o.overlay_main_reserve as u64);
    h.update_bool(o.relocatable_ram);
    h.update_str(o.symbol_prefix.as_deref().unwrap_or(""));
    h.update_bool(o.allow_budget_overflow);
    h.update_bool(o.no_startup);
    h.update_u64(o.stack_contract.noreturn_switches.len() as u64);
    for s in &o.stack_contract.noreturn_switches {
        h.update_str(s);
    }
    h.update_u64(o.stack_contract.extern_bytes.len() as u64);
    for (k, v) in &o.stack_contract.extern_bytes {
        h.update_str(k);
        h.update_u16(*v);
    }
    h.update_u64(o.stack_contract.indirect_max_bytes.len() as u64);
    for (k, v) in &o.stack_contract.indirect_max_bytes {
        h.update_str(k);
        h.update_u16(*v);
    }
    h.update_u64(o.stack_contract.indirect_targets.len() as u64);
    for (k, targets) in &o.stack_contract.indirect_targets {
        h.update_str(k);
        h.update_u64(targets.len() as u64);
        for t in targets {
            h.update_str(t);
        }
    }

    // Opt goals
    h.update_str(&format!("{:?}", program.opt_goal));
    let mut fn_goals: Vec<(u32, aun_ir::OptGoal)> = program
        .functions
        .iter()
        .filter_map(|f| f.opt_goal.map(|g| (f.id, g)))
        .collect();
    fn_goals.sort_unstable_by_key(|(k, _)| *k);
    h.update_u64(fn_goals.len() as u64);
    for (fn_id, goal) in fn_goals {
        h.update_u32(fn_id);
        h.update_str(&format!("{goal:?}"));
    }

    // All compiled .aun source files
    h.update_u64(program.source_files.len() as u64);
    for sf in &program.source_files {
        h.update_str(sf);
        let bytes = fs::read(sf).ok()?;
        h.update_len_prefixed(&bytes);
    }

    // Global initializers (captures include_bytes! / include_str! assets)
    h.update_u64(program.globals.len() as u64);
    for g in &program.globals {
        h.update_str(&g.name);
        h.update_bool(g.in_rom);
        h.update_len_prefixed(&g.init);
    }

    // External assembly inputs (expanded with -I include resolution)
    h.update_u64(parsed.asm_paths.len() as u64);
    for spec in &parsed.asm_paths {
        h.update_str(&spec.path);
        h.update_str(spec.owner_state.as_deref().unwrap_or(""));
        h.update_bool(spec.is_startup);
        let expanded = load_external_asm(Path::new(&spec.path), &parsed.asm_include_dirs).ok()?;
        h.update_str(&expanded);
    }

    Some(h.finalize_hex())
}

pub(crate) fn cmd_build(args: &[String]) -> ExitCode {
    let parsed = match parse_build_args(args) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    };

    let path = parsed.source_paths[0].clone();
    let front_t = aun_ir::timings::phase("front");
    let Ok((src, mut program)) = compile_files_with_fmt(&parsed.source_paths, parsed.msg_format)
    else {
        return ExitCode::FAILURE;
    };
    drop(front_t);
    match apply_opt_config(&mut program, &parsed.toml_opt_cfg, parsed.cli_opt_goal) {
        Ok(Some(warn)) => eprintln!("{warn}"),
        Ok(None) => {}
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    }
    if let Some(entry_name) = &parsed.entry_fn
        && let Err(e) = resolve_entry_fn(&mut program, entry_name)
    {
        eprintln!("error: {e}");
        return ExitCode::FAILURE;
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

    let active_cache_dir = if parsed.no_cache || parsed.memory_report || parsed.memory_report_full {
        None
    } else {
        parsed
            .cache_dir
            .clone()
            .or_else(aun_ir::disk_cache::default_cache_dir)
    };
    let build_cache_key = active_cache_dir
        .as_ref()
        .and_then(|_| compute_level1_build_key(&src, &path, stem, target_arch, &program, &parsed));

    if let (Some(cache_dir), Some(key)) = (&active_cache_dir, &build_cache_key)
        && let Ok(Some(file_count)) =
            aun_ir::disk_cache::restore_build_entry(cache_dir, key, &parsed.out_dir)
    {
        aun_ir::timings::note(|| {
            format!(
                "build_cache: HIT ({}, {file_count} files)",
                &key[..key.len().min(12)]
            )
        });
        println!(
            "aun build: cached ({file_count} files restored to {})",
            parsed.out_dir.display()
        );
        return ExitCode::SUCCESS;
    }

    let stage_dir = active_cache_dir
        .as_ref()
        .zip(build_cache_key.as_ref())
        .and_then(|(cache_dir, _)| aun_ir::disk_cache::create_staging_dir(cache_dir).ok());
    let effective_out_dir: &Path = stage_dir.as_deref().unwrap_or(parsed.out_dir.as_path());

    let fn_cache_dir = if parsed.no_cache {
        None
    } else {
        parsed
            .cache_dir
            .clone()
            .or_else(aun_ir::disk_cache::default_cache_dir)
    };
    let effective_cluster_opt = parsed
        .cluster_opt
        .unwrap_or_else(aun_ir::cluster::active_cluster_opt_mode);
    let exit_code = aun_ir::cluster::with_cluster_opt_mode(effective_cluster_opt, || {
        aun_ir::disk_cache::with_active_cache_dir(fn_cache_dir, || match target_arch {
            aun_ir::TargetArch::Mcs51 => build_mcs51(
                &program,
                &parsed.opts,
                parsed.release,
                parsed.code_origin_override,
                effective_out_dir,
                stem,
            ),
            aun_ir::TargetArch::Mos6502 => build_mos6502(
                &program,
                &parsed.opts,
                parsed.release,
                parsed.code_origin_override,
                effective_out_dir,
                stem,
            ),
            aun_ir::TargetArch::Wdc65816 => build_wdc65816(
                &program,
                &parsed.opts,
                parsed.release,
                parsed.code_origin_override,
                effective_out_dir,
                stem,
            ),
            aun_ir::TargetArch::Spc700 => build_spc700(
                &program,
                &parsed.opts,
                parsed.release,
                parsed.code_origin_override,
                effective_out_dir,
                stem,
            ),
            aun_ir::TargetArch::M68k => build_m68k(
                &program,
                &parsed.opts,
                parsed.release,
                parsed.code_origin_override.map(u32::from),
                parsed.output_format,
                effective_out_dir,
                stem,
            ),
            aun_ir::TargetArch::I8086 => build_i8086(
                &program,
                &parsed.opts,
                parsed.release,
                parsed.code_origin_override,
                parsed.output_format,
                effective_out_dir,
                stem,
            ),
            aun_ir::TargetArch::Arm => build_arm(
                &program,
                &parsed.opts,
                parsed.release,
                effective_out_dir,
                stem,
            ),
            aun_ir::TargetArch::Aarch64 => build_aarch64(
                &program,
                &parsed.opts,
                parsed.release,
                parsed.output_format,
                parsed.context_mode,
                effective_out_dir,
                stem,
            ),
            aun_ir::TargetArch::Pi32v2 => build_pi32v2(
                &program,
                &parsed.opts,
                parsed.release,
                parsed.output_format,
                parsed.context_mode,
                parsed.sram_section.as_deref(),
                effective_out_dir,
                stem,
            ),
            aun_ir::TargetArch::Wasm32 => build_wasm(
                &program,
                &parsed.opts,
                parsed.release,
                parsed.output_format,
                parsed.context_mode,
                effective_out_dir,
                stem,
            ),
            aun_ir::TargetArch::Z80 => {
                if parsed.output_format == OutputFormat::Sdasz80 {
                    build_sdasz80(&program, &parsed.opts, effective_out_dir, stem)
                } else {
                    let mut z80_opts = parsed.opts.clone();
                    z80_opts.disk_cache_dir = if parsed.no_cache {
                        None
                    } else {
                        parsed
                            .cache_dir
                            .clone()
                            .or_else(aun_ir::disk_cache::default_cache_dir)
                    };
                    build_z80_bin(
                        &src,
                        &path,
                        &mut program,
                        &parsed,
                        z80_opts,
                        effective_out_dir,
                        stem,
                    )
                }
            }
        })
    });

    if let Some(stage) = stage_dir {
        if exit_code == ExitCode::SUCCESS
            && let (Some(cache_dir), Some(key)) = (&active_cache_dir, &build_cache_key)
        {
            if let Err(e) =
                aun_ir::disk_cache::store_build_entry(cache_dir, key, &stage, &parsed.out_dir)
            {
                let _ = fs::remove_dir_all(&stage);
                eprintln!("error: failed to finalize build cache entry: {e}");
                return ExitCode::FAILURE;
            }
            aun_ir::timings::note(|| format!("build_cache: STORE ({})", &key[..key.len().min(12)]));
        } else {
            let _ = fs::remove_dir_all(&stage);
        }
    }

    exit_code
}
