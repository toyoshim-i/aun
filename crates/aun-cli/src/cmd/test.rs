use crate::config::{OptTomlConfig, parse_aun_toml};
use crate::diag::{MessageFormat, compile_files_for_test_with_fmt, parse_message_format};
use aun_interp::{Interpreter, TestOutcome};
use std::path::Path;
use std::process::ExitCode;

pub(crate) fn cmd_test(args: &[String]) -> ExitCode {
    let mut source_paths: Vec<String> = Vec::new();
    let mut test_sources: Vec<String> = Vec::new();
    let mut strict_externs = false;
    let mut msg_format = MessageFormat::Human;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--strict-externs" => {
                strict_externs = true;
                i += 1;
            }
            "--trace" => {
                i += 1;
            }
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
            a if a.starts_with('-') => {
                eprintln!("error: unknown option `{a}` for `aun test`");
                return ExitCode::FAILURE;
            }
            file => {
                let p = Path::new(file);
                if p.extension()
                    .and_then(|e| e.to_str())
                    .is_some_and(|e| e.eq_ignore_ascii_case("toml"))
                {
                    let mut ignored_asm = Vec::new();
                    let mut ignored_inc_dirs = Vec::new();
                    let mut ignored_origin = None;
                    let mut ignored_ram = None;
                    let mut ignored_ovl_align = None;
                    let mut ignored_ovl_reserve = None;
                    let mut ignored_prefix = None;
                    let mut ignored_entry_fn = None;
                    let mut ignored_no_startup = None;
                    let mut ignored_no_shadow_regs = None;
                    let mut ignored_opt = OptTomlConfig::default();
                    let mut ignored_stack = aun_ir::backend::StackContract::default();
                    if let Err(e) = parse_aun_toml(
                        p,
                        &mut source_paths,
                        Some(&mut test_sources),
                        &mut ignored_asm,
                        &mut ignored_inc_dirs,
                        &mut ignored_origin,
                        &mut ignored_ram,
                        &mut ignored_ovl_align,
                        &mut ignored_ovl_reserve,
                        &mut ignored_prefix,
                        &mut ignored_entry_fn,
                        &mut ignored_no_startup,
                        &mut ignored_no_shadow_regs,
                        &mut ignored_opt,
                        &mut ignored_stack,
                    ) {
                        eprintln!("error: {e}");
                        return ExitCode::FAILURE;
                    }
                } else {
                    source_paths.push(file.to_string());
                }
                i += 1;
            }
        }
    }

    for ts in test_sources {
        if !source_paths.contains(&ts) {
            source_paths.push(ts);
        }
    }

    if source_paths.is_empty() {
        eprintln!("error: `aun test` requires at least one `.aun` source file or `aun.toml`");
        return ExitCode::FAILURE;
    }

    let Ok((_, program)) = compile_files_for_test_with_fmt(&source_paths, msg_format) else {
        return ExitCode::FAILURE;
    };
    let mut interp = Interpreter::new();
    interp.strict_externs = strict_externs;
    let results = interp.run_tests(&program);
    let mut failed = 0usize;
    for (name, outcome) in &results {
        match outcome {
            TestOutcome::Passed => println!("test {name} ... ok"),
            TestOutcome::Failed(msg) => {
                println!("test {name} ... FAILED ({msg})");
                failed += 1;
            }
        }
    }
    println!(
        "\ntest result: {}. {} passed; {} failed",
        if failed == 0 { "ok" } else { "FAILED" },
        results.len() - failed,
        failed
    );
    if !interp.observed_max_recursion_depth.is_empty() {
        println!("\nobserved recursion depth (test profile only, not a static proof):");
        for (fname, depth) in &interp.observed_max_recursion_depth {
            if let Some(f) = program.functions.iter().find(|f| f.name == *fname)
                && let Some(budget) = f.reentrant_budget
            {
                println!(
                    "  {fname}: max depth {depth} (declared max_depth = {}, {})",
                    budget.max_depth,
                    if budget.enforced {
                        "enforced"
                    } else {
                        "unenforced"
                    }
                );
            } else {
                println!("  {fname}: max depth {depth}");
            }
        }
    }
    if failed == 0 {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}
