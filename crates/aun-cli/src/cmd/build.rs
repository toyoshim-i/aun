use crate::asm_loader::load_external_asm;
use crate::cmd::backend_for;
use crate::config::{
    AsmInput, OptTomlConfig, apply_opt_config, collect_asm_arg, collect_asm_with_owner,
    parse_aun_toml, parse_opt_goal_str, parse_overlay_align, parse_ram_base_config, parse_u16_addr,
};
use crate::diag::{MessageFormat, compile_files_with_fmt, parse_message_format};
use crate::docs;
use aun_ir::backend::{
    BuildOptions, CheckOptions, ExternalAsmSource, OutputFormat, RamBaseSetting, StackContract,
};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

struct BuildArgs {
    out_dir: PathBuf,
    source_paths: Vec<String>,
    asm_paths: Vec<AsmInput>,
    asm_include_dirs: Vec<PathBuf>,
    cli_opt_goal: Option<aun_ir::OptGoal>,
    toml_opt_cfg: OptTomlConfig,
    entry_fn: Option<String>,
    msg_format: MessageFormat,
    no_cache: bool,
    cache_dir: Option<PathBuf>,
    cluster_opt: Option<aun_ir::cluster::ClusterOptMode>,
    opts: BuildOptions,
}

/// Sources and front-end settings of a project given as `.aun` files and/or `aun.toml`.
pub(crate) struct ProjectInputs {
    pub(crate) source_paths: Vec<String>,
    pub(crate) opt_cfg: OptTomlConfig,
    pub(crate) entry_fn: Option<String>,
}

/// Loads positional project inputs exactly as `aun build` does.
pub(crate) fn parse_project_inputs(files: &[String]) -> Result<ProjectInputs, String> {
    let parsed = parse_build_args(files)?;
    Ok(ProjectInputs {
        source_paths: parsed.source_paths,
        opt_cfg: parsed.toml_opt_cfg,
        entry_fn: parsed.entry_fn,
    })
}

fn next_flag_val<'a>(args: &'a [String], i: &mut usize, desc: &str) -> Result<&'a str, String> {
    let val = args
        .get(*i + 1)
        .ok_or_else(|| format!("`{}` requires {desc}", args[*i]))?;
    *i += 2;
    Ok(val.as_str())
}

fn parse_build_args(args: &[String]) -> Result<BuildArgs, String> {
    let mut out_dir = PathBuf::from("target/aun");
    let mut source_paths: Vec<String> = Vec::new();
    let mut asm_paths: Vec<AsmInput> = Vec::new();
    let mut asm_include_dirs: Vec<PathBuf> = Vec::new();
    let mut code_origin_override: Option<u16> = None;
    let mut ram_base_override: Option<RamBaseSetting> = None;
    let mut overlay_align_override: Option<u16> = None;
    let mut cli_overlay_main_reserve: Option<usize> = None;
    let mut toml_overlay_main_reserve: Option<usize> = None;
    let mut cli_symbol_prefix: Option<String> = None;
    let mut toml_symbol_prefix: Option<String> = None;
    let mut cli_entry_fn: Option<String> = None;
    let mut toml_entry_fn: Option<String> = None;
    let mut cli_no_startup: Option<bool> = None;
    let mut toml_no_startup: Option<bool> = None;
    let mut cli_no_shadow_regs: Option<bool> = None;
    let mut vmir_only = false;
    let mut toml_no_shadow_regs: Option<bool> = None;
    let mut cli_opt_goal: Option<aun_ir::OptGoal> = None;
    let mut msg_format = MessageFormat::Human;
    let mut toml_opt_cfg = OptTomlConfig::default();
    let mut toml_stack_contract = StackContract::default();
    let mut max_pack_effort: Option<bool> = None;
    let mut release = false;
    let mut explicit_checks: Option<String> = None;
    let mut output_format: Option<OutputFormat> = None;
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
            "--vmir-only" => {
                vmir_only = true;
                i += 1;
            }
            "--no-shadow-regs" => {
                cli_no_shadow_regs = Some(true);
                i += 1;
            }
            "--pack-effort=max" | "--pack-effort=fast" => {
                max_pack_effort = Some(arg == "--pack-effort=max");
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
                output_format = Some(OutputFormat::parse(next_flag_val(
                    args,
                    &mut i,
                    "a format name (`bin`, `sdasz80`, `md`, `x`, `com`, `darwin-s`, `elf-s`, `wasm`, or `wasm-o`)",
                )?)?);
            }
            a if a.starts_with("--format=") => {
                output_format = Some(OutputFormat::parse(&a["--format=".len()..])?);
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
                            &mut toml_no_shadow_regs,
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

    if source_paths.is_empty() {
        return Err("at least one `.aun` source file is required".to_string());
    }

    let mut checks = CheckOptions::for_release(release);
    if let Some(list) = explicit_checks {
        checks.apply_list(&list)?;
    }

    let opts = BuildOptions {
        release,
        checks,
        output_format,
        stem: String::new(),
        display_out_dir: Some(out_dir.clone()),
        source_path: None,
        source_text: None,
        code_origin: code_origin_override,
        ram_base: ram_base_override,
        external_asms: Vec::new(),
        has_asm_include_dirs: !asm_include_dirs.is_empty(),
        overlay_load_align: overlay_align_override,
        overlay_main_reserve: cli_overlay_main_reserve.or(toml_overlay_main_reserve),
        max_pack_effort,
        symbol_prefix: cli_symbol_prefix
            .or(toml_symbol_prefix)
            .filter(|s| !s.is_empty()),
        no_startup: cli_no_startup.or(toml_no_startup).unwrap_or(false),
        no_shadow_regs: cli_no_shadow_regs.or(toml_no_shadow_regs).unwrap_or(false),
        vmir_only,
        stack_contract: toml_stack_contract,
        memory_report,
        memory_report_full,
        context_mode,
        sram_section,
        disk_cache_dir: None,
    };

    Ok(BuildArgs {
        out_dir,
        source_paths,
        asm_paths,
        asm_include_dirs,
        cli_opt_goal,
        toml_opt_cfg,
        entry_fn: cli_entry_fn.or(toml_entry_fn).filter(|s| !s.is_empty()),
        msg_format,
        no_cache,
        cache_dir,
        cluster_opt,
        opts,
    })
}

pub(crate) fn resolve_entry_fn(
    program: &mut aun_ir::IrProgram,
    entry_name: &str,
) -> Result<(), String> {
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

fn load_external_asm_sources(
    asm_paths: &[AsmInput],
    asm_include_dirs: &[PathBuf],
) -> Result<Vec<ExternalAsmSource>, String> {
    let mut out = Vec::with_capacity(asm_paths.len());
    for spec in asm_paths {
        let txt = load_external_asm(Path::new(&spec.path), asm_include_dirs)?;
        out.push(ExternalAsmSource {
            name: Path::new(&spec.path)
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_else(|| spec.path.clone()),
            source: txt,
            owner_state: spec.owner_state.clone(),
            is_startup: spec.is_startup,
        });
    }
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn compute_level1_build_key(
    src: &str,
    path: &str,
    stem: &str,
    target_arch: aun_ir::TargetArch,
    effective_format: OutputFormat,
    program: &aun_ir::IrProgram,
    parsed: &BuildArgs,
    opts: &BuildOptions,
) -> Option<String> {
    let mut h = aun_ir::disk_cache::Sha256::new();
    h.update_str("aun-build-cache-v2");
    h.update_str(aun_ir::disk_cache::compiler_fingerprint());
    h.update_str(stem);
    h.update_str(path);
    h.update_str(src);
    h.update_str(&format!("{target_arch:?}"));
    h.update_str(effective_format.as_str());
    h.update_str(parsed.entry_fn.as_deref().unwrap_or(""));
    let effective_cluster_opt = parsed
        .cluster_opt
        .unwrap_or_else(aun_ir::cluster::active_cluster_opt_mode);
    h.update_str(&format!("{effective_cluster_opt:?}"));

    // BuildOptions
    h.update_bool(opts.release);
    h.update_bool(opts.checks.bounds);
    h.update_bool(opts.checks.transitions);
    h.update_bool(opts.checks.overflow);
    h.update_bool(opts.checks.bank);
    h.update_bool(opts.checks.asserts);
    h.update_bool(opts.checks.range);
    h.update_bool(opts.code_origin.is_some());
    if let Some(v) = opts.code_origin {
        h.update_u16(v);
    }
    match opts.ram_base {
        None => h.update(&[0]),
        Some(RamBaseSetting::Auto) => h.update(&[1]),
        Some(RamBaseSetting::Fixed(addr)) => {
            h.update(&[2]);
            h.update_u16(addr);
        }
    }
    h.update_bool(opts.overlay_load_align.is_some());
    if let Some(v) = opts.overlay_load_align {
        h.update_u16(v);
    }
    h.update_bool(opts.overlay_main_reserve.is_some());
    if let Some(v) = opts.overlay_main_reserve {
        h.update_u64(v as u64);
    }
    match opts.max_pack_effort {
        None => h.update(&[0]),
        Some(false) => h.update(&[1]),
        Some(true) => h.update(&[2]),
    }
    h.update_str(opts.symbol_prefix.as_deref().unwrap_or(""));
    h.update_bool(opts.no_startup);
    h.update_bool(opts.no_shadow_regs);
    h.update_bool(opts.vmir_only);
    h.update_bool(opts.context_mode);
    h.update_str(opts.sram_section.as_deref().unwrap_or(""));
    h.update_u64(opts.stack_contract.noreturn_switches.len() as u64);
    for s in &opts.stack_contract.noreturn_switches {
        h.update_str(s);
    }
    h.update_u64(opts.stack_contract.extern_bytes.len() as u64);
    for (k, v) in &opts.stack_contract.extern_bytes {
        h.update_str(k);
        h.update_u16(*v);
    }
    h.update_u64(opts.stack_contract.indirect_max_bytes.len() as u64);
    for (k, v) in &opts.stack_contract.indirect_max_bytes {
        h.update_str(k);
        h.update_u16(*v);
    }
    h.update_u64(opts.stack_contract.indirect_targets.len() as u64);
    for (k, targets) in &opts.stack_contract.indirect_targets {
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

    // Pre-expanded external assembly inputs
    h.update_u64(opts.external_asms.len() as u64);
    for ext in &opts.external_asms {
        h.update_str(&ext.name);
        h.update_str(ext.owner_state.as_deref().unwrap_or(""));
        h.update_bool(ext.is_startup);
        h.update_str(&ext.source);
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

    let backend = backend_for(target_arch);
    let mut build_opts = parsed.opts.clone();
    build_opts.stem = stem.to_string();
    build_opts.source_path = Some(path.clone());
    build_opts.source_text = Some(src.clone());

    if !parsed.asm_paths.is_empty() && !backend.spec().supports_external_asm {
        eprintln!(
            "error: external `.s` assembly inputs (`--asm` / `--startup-asm` / `-I`) are only supported for target `z80` (current target: `{}`)",
            target_arch.canonical_name()
        );
        return ExitCode::FAILURE;
    }
    let effective_format = match backend.spec().validate_build_options(&build_opts) {
        Ok(fmt) => fmt,
        Err(err) => {
            eprintln!("error: {err}");
            return ExitCode::FAILURE;
        }
    };
    if effective_format == OutputFormat::Sdasz80 && !parsed.asm_paths.is_empty() {
        eprintln!(
            "error: external .s inputs are only supported with --format bin (for --format sdasz80, link .rel files with sdldz80)"
        );
        return ExitCode::FAILURE;
    }
    if !parsed.asm_paths.is_empty() {
        match load_external_asm_sources(&parsed.asm_paths, &parsed.asm_include_dirs) {
            Ok(asms) => build_opts.external_asms = asms,
            Err(err) => {
                eprintln!("error: {err}");
                return ExitCode::FAILURE;
            }
        }
    }

    let active_cache_dir =
        if parsed.no_cache || build_opts.memory_report || build_opts.memory_report_full {
            None
        } else {
            parsed
                .cache_dir
                .clone()
                .or_else(aun_ir::disk_cache::default_cache_dir)
        };
    let build_cache_key = active_cache_dir.as_ref().and_then(|_| {
        compute_level1_build_key(
            &src,
            &path,
            stem,
            target_arch,
            effective_format,
            &program,
            &parsed,
            &build_opts,
        )
    });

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
    build_opts.disk_cache_dir = fn_cache_dir.clone();

    let effective_cluster_opt = parsed
        .cluster_opt
        .unwrap_or_else(aun_ir::cluster::active_cluster_opt_mode);
    let build_res = aun_ir::cluster::with_cluster_opt_mode(effective_cluster_opt, || {
        aun_ir::disk_cache::with_active_cache_dir(fn_cache_dir, || {
            backend.build(&mut program, &build_opts)
        })
    });

    let exit_code = match build_res {
        Ok(artifacts) => {
            for warning in &artifacts.warnings {
                eprintln!("{warning}");
            }
            if let Some(ref report) = artifacts.report {
                print!("{report}");
            }
            if !artifacts.budget_errors.is_empty() {
                for err in &artifacts.budget_errors {
                    docs::print_backend_error(err);
                }
                ExitCode::FAILURE
            } else if let Err(e) = ensure_out_dir(effective_out_dir) {
                eprintln!("error: {e}");
                ExitCode::FAILURE
            } else {
                let mut write_err = None;
                for file in &artifacts.files {
                    let file_path = effective_out_dir.join(&file.filename);
                    if let Err(e) = write_output_file(&file_path, &file.contents) {
                        write_err = Some(e);
                        break;
                    }
                }
                if let Some(e) = write_err {
                    eprintln!("error: {e}");
                    ExitCode::FAILURE
                } else {
                    println!("{}", artifacts.summary);
                    let max_label_len = artifacts
                        .files
                        .iter()
                        .filter_map(|f| f.display_label.as_deref().map(str::len))
                        .max()
                        .unwrap_or(0);
                    for file in &artifacts.files {
                        if let Some(ref label) = file.display_label {
                            let label_col = format!("{label}:");
                            let display_path = parsed.out_dir.join(&file.filename);
                            println!(
                                "  {label_col:<width$} {}",
                                display_path.display(),
                                width = max_label_len + 1
                            );
                        }
                    }
                    ExitCode::SUCCESS
                }
            }
        }
        Err(err) => {
            docs::print_backend_error(&err);
            ExitCode::FAILURE
        }
    };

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
