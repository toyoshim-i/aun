use crate::config::parse_opt_goal_str;
use crate::diag::{MessageFormat, compile_file_with_fmt, parse_message_format};
use crate::docs;
use crate::output::stack_text;
use std::process::ExitCode;

pub(crate) fn cmd_inspect(args: &[String]) -> ExitCode {
    let mut tstates_fn: Option<String> = None;
    let mut source_path: Option<String> = None;
    let mut opts = aun_z80::CompileOptions::debug();
    let mut cli_opt_goal: Option<aun_ir::OptGoal> = None;
    let mut msg_format = MessageFormat::Human;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--tstates" => {
                let Some(fn_name) = args.get(i + 1) else {
                    eprintln!("error: `--tstates` requires a function name");
                    return ExitCode::FAILURE;
                };
                tstates_fn = Some(fn_name.clone());
                i += 2;
            }
            a if a.starts_with("--tstates=") => {
                tstates_fn = Some(a["--tstates=".len()..].to_string());
                i += 1;
            }
            "--release" => {
                opts = aun_z80::CompileOptions::release();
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
                eprintln!("error: unknown option `{a}` for `aun inspect`");
                return ExitCode::FAILURE;
            }
            file => {
                source_path = Some(file.to_string());
                i += 1;
            }
        }
    }

    let Some(path) = source_path else {
        eprintln!("error: `aun inspect` requires a `.aun` source file");
        return ExitCode::FAILURE;
    };

    let Ok((_, mut program)) = compile_file_with_fmt(&path, msg_format) else {
        return ExitCode::FAILURE;
    };
    if let Some(g) = cli_opt_goal {
        program.opt_goal = g;
    }

    let target_arch = match program.target.as_ref().map(|t| t.resolved_arch()) {
        Some(Ok(arch)) => arch,
        Some(Err(err)) => {
            docs::print_backend_error(&err);
            return ExitCode::FAILURE;
        }
        None => aun_ir::TargetArch::Z80,
    };
    if target_arch == aun_ir::TargetArch::Wasm32 {
        let w_opts = if opts.release {
            aun_wasm::CompileOptions::release()
        } else {
            aun_wasm::CompileOptions::debug()
        };
        let out = match aun_wasm::compile_wasm(&program, w_opts) {
            Ok(o) => o,
            Err(err) => {
                docs::print_backend_error(&err);
                return ExitCode::FAILURE;
            }
        };
        println!(
            "Target: wasm32 ({:?}, {:?})\n  Wasm:      {} bytes\n  RoData:    {} bytes\n  State RAM: {} bytes ({} pages)",
            out.variant,
            out.state_model,
            out.wasm_bytes.len(),
            out.rodata_bytes,
            out.state_bytes,
            out.initial_pages,
        );
        return ExitCode::SUCCESS;
    }
    if target_arch == aun_ir::TargetArch::Pi32v2 {
        let p_opts = if opts.release {
            aun_pi32v2::CompileOptions::release()
        } else {
            aun_pi32v2::CompileOptions::debug()
        };
        let out = match aun_pi32v2::compile_pi32v2(&program, p_opts) {
            Ok(o) => o,
            Err(err) => {
                docs::print_backend_error(&err);
                return ExitCode::FAILURE;
            }
        };
        println!(
            "Target: pi32v2 ({:?}, {:?})\n  State RAM: {} bytes\n  MaxStack:  {} bytes",
            out.variant, out.state_model, out.state_size_bytes, out.max_stack_bytes,
        );
        return ExitCode::SUCCESS;
    }
    if target_arch == aun_ir::TargetArch::Arm {
        let arm_opts = if opts.release {
            aun_arm::CompileOptions::release()
        } else {
            aun_arm::CompileOptions::debug()
        };
        let out = match aun_arm::compile_arm(&program, arm_opts) {
            Ok(o) => o,
            Err(err) => {
                docs::print_backend_error(&err);
                return ExitCode::FAILURE;
            }
        };
        println!(
            "Target: arm ({:?})\n  XIP code:  {} bytes\n  SRAM code: {} bytes\n  SRAM data: {} bytes\n  MaxStack:  {} bytes",
            out.variant,
            out.xip_used_bytes,
            out.sram_code_bytes,
            out.sram_data_bytes,
            out.max_stack_bytes,
        );
        return ExitCode::SUCCESS;
    }
    if target_arch == aun_ir::TargetArch::Aarch64 {
        let a64_opts = if opts.release {
            aun_aarch64::CompileOptions::release()
        } else {
            aun_aarch64::CompileOptions::debug()
        };
        let out = match aun_aarch64::compile_aarch64(&program, a64_opts) {
            Ok(o) => o,
            Err(err) => {
                docs::print_backend_error(&err);
                return ExitCode::FAILURE;
            }
        };
        println!(
            "Target: aarch64 ({:?}, {:?})\n  State RAM: {} bytes\n  MaxStack:  {} bytes",
            out.variant, out.state_model, out.state_size_bytes, out.max_stack_bytes,
        );
        return ExitCode::SUCCESS;
    }
    if target_arch == aun_ir::TargetArch::I8086 {
        let x86_opts = if opts.release {
            aun_i8086::CompileOptions::release()
        } else {
            aun_i8086::CompileOptions::debug()
        };
        let out = match aun_i8086::compile_i8086(&program, x86_opts) {
            Ok(o) => o,
            Err(err) => {
                docs::print_backend_error(&err);
                return ExitCode::FAILURE;
            }
        };
        println!(
            "Target: i8086 ({:?})\n  Code size: {} bytes\n  RAM:       {} bytes\n  MaxStack:  {} bytes",
            out.variant,
            out.resident_bin.len(),
            out.ram_bytes,
            out.max_stack_bytes,
        );
        return ExitCode::SUCCESS;
    }
    if target_arch == aun_ir::TargetArch::M68k {
        let m68_opts = if opts.release {
            aun_m68k::CompileOptions::release()
        } else {
            aun_m68k::CompileOptions::debug()
        };
        let out = match aun_m68k::compile_m68k(&program, m68_opts) {
            Ok(o) => o,
            Err(err) => {
                docs::print_backend_error(&err);
                return ExitCode::FAILURE;
            }
        };
        println!(
            "Target: m68k ({:?})\n  Code size: {} bytes\n  RAM:       {} bytes\n  MaxStack:  {} bytes",
            out.variant,
            out.resident_bin.len(),
            out.ram_bytes,
            out.max_stack_bytes,
        );
        return ExitCode::SUCCESS;
    }
    if target_arch == aun_ir::TargetArch::Spc700 {
        let spc_opts = if opts.release {
            aun_spc700::CompileOptions::release()
        } else {
            aun_spc700::CompileOptions::debug()
        };
        let out = match aun_spc700::compile_spc700(&program, spc_opts) {
            Ok(o) => o,
            Err(err) => {
                docs::print_backend_error(&err);
                return ExitCode::FAILURE;
            }
        };
        println!(
            "Target: spc700 ({:?})\n  Code size: {} bytes\n  DirectPg:  {} bytes\n  ARAM:      {} bytes\n  MaxStack:  {} bytes",
            out.variant,
            out.resident_bin.len(),
            out.dp_bytes,
            out.aram_bytes,
            out.max_stack_bytes
        );
        return ExitCode::SUCCESS;
    }
    if target_arch == aun_ir::TargetArch::Wdc65816 {
        let s_opts = if opts.release {
            aun_65816::CompileOptions::release()
        } else {
            aun_65816::CompileOptions::debug()
        };
        let out = match aun_65816::compile_wdc65816(&program, s_opts) {
            Ok(o) => o,
            Err(err) => {
                docs::print_backend_error(&err);
                return ExitCode::FAILURE;
            }
        };
        println!(
            "Target: wdc65816 ({:?})\n  ROM size: {} bytes\n  DirectPg: {} bytes\n  WRAM:     {} bytes\n  MaxStack: {} bytes",
            out.variant,
            out.resident_bin.len(),
            out.dp_bytes,
            out.ram_bytes,
            out.max_stack_bytes
        );
        return ExitCode::SUCCESS;
    }
    if target_arch == aun_ir::TargetArch::Mos6502 {
        let m65_opts = if opts.release {
            aun_6502::CompileOptions::release()
        } else {
            aun_6502::CompileOptions::debug()
        };
        let out = match aun_6502::compile_mos6502(&program, m65_opts) {
            Ok(o) => o,
            Err(err) => {
                docs::print_backend_error(&err);
                return ExitCode::FAILURE;
            }
        };
        println!(
            "Target: mos6502 ({:?})\n  PRG size: {} bytes\n  ZeroPage: {} bytes\n  RAM:      {} bytes\n  MaxStack: {} bytes",
            out.variant,
            out.resident_bin.len(),
            out.zp_bytes,
            out.ram_bytes,
            out.max_stack_bytes
        );
        return ExitCode::SUCCESS;
    }
    if target_arch == aun_ir::TargetArch::Mcs51 {
        let mcs_opts = if opts.release {
            aun_mcs51::CompileOptions::release()
        } else {
            aun_mcs51::CompileOptions::debug()
        };
        let out = match aun_mcs51::compile_mcs51(&program, mcs_opts) {
            Ok(o) => o,
            Err(err) => {
                docs::print_backend_error(&err);
                return ExitCode::FAILURE;
            }
        };
        if let Some(target_fn) = tstates_fn {
            let cyc_opt = out.fn_cycles.get(&target_fn).copied();
            let wcet_opt = out.fn_wcet_cycles.get(&target_fn).copied();
            if cyc_opt.is_none() && wcet_opt.is_none() {
                eprintln!("error: function `{target_fn}` not found in `{path}`");
                return ExitCode::FAILURE;
            }
            let addr = out
                .symbols
                .get(&target_fn)
                .or_else(|| {
                    out.symbols
                        .get(&format!("__fn_{}", target_fn.replace("::", "__")))
                })
                .copied()
                .unwrap_or(0);
            match (cyc_opt, wcet_opt) {
                (Some(c), Some(w)) => {
                    println!(
                        "{target_fn} @ 0x{addr:04X}: {c} 1T-cycles static span sum (WCET: {w} 1T-cycles)"
                    );
                }
                (Some(c), None) => {
                    println!(
                        "{target_fn} @ 0x{addr:04X}: {c} 1T-cycles static span sum (WCET: unbounded)"
                    );
                }
                (None, Some(w)) => {
                    println!("{target_fn} @ 0x{addr:04X}: WCET {w} 1T-cycles");
                }
                (None, None) => unreachable!(),
            }
            return ExitCode::SUCCESS;
        }
        println!("=== Aun Inspect (MCS-51 / CH559): {path} ===");
        println!("Code ROM:    {} bytes", out.resident_bin.len());
        println!(
            "Data RAM:    {} bytes (SP init @ 0x{:02X})",
            out.data_bytes, out.sp_init
        );
        println!("IData Stack: {} bytes max", out.idata_stack_bytes);
        println!("XData RAM:   {} bytes", out.xdata_bytes);
        if !out.fn_cycles.is_empty() {
            println!("\nFunctions (1T E8051 cycles):");
            let mut fns: Vec<(&String, &u32)> = out.fn_cycles.iter().collect();
            fns.sort_by(|a, b| a.0.cmp(b.0));
            for (name, cyc) in fns {
                match out.fn_wcet_cycles.get(name) {
                    Some(w) => println!("  {name:<24} {cyc} cycles (WCET: {w})"),
                    None => println!("  {name:<24} {cyc} cycles (WCET: unbounded)"),
                }
            }
        }
        println!("\nSymbols:");
        let mut syms: Vec<(&String, &u16)> = out.symbols.iter().collect();
        syms.sort_by(|a, b| a.1.cmp(b.1).then_with(|| a.0.cmp(b.0)));
        for (name, addr) in syms {
            println!("  0x{addr:04X}  {name}");
        }
        return ExitCode::SUCCESS;
    }

    let out = match aun_z80::compile_z80_with_options(&program, &[], opts) {
        Ok(o) => o,
        Err(err) => {
            eprintln!("error: {err}");
            return ExitCode::FAILURE;
        }
    };

    if let Some(target_fn) = tstates_fn {
        let ts_opt = out.fn_tstates.get(&target_fn).copied();
        let wcet_opt = out.fn_wcet_tstates.get(&target_fn).copied();
        if ts_opt.is_none() && wcet_opt.is_none() {
            eprintln!("error: function `{target_fn}` not found in `{path}`");
            return ExitCode::FAILURE;
        }
        let addr = out
            .symbols
            .get(&target_fn)
            .or_else(|| out.symbols.get(&target_fn.replace("::", "__")))
            .copied()
            .unwrap_or(0);
        match (ts_opt, wcet_opt) {
            (Some(ts), Some(wcet)) => {
                println!(
                    "{target_fn} @ 0x{addr:04X}: {ts} T-states static span sum (WCET: {wcet} T-states)"
                );
            }
            (Some(ts), None) => {
                println!(
                    "{target_fn} @ 0x{addr:04X}: {ts} T-states static span sum (WCET: unbounded)"
                );
            }
            (None, Some(wcet)) => {
                println!("{target_fn} @ 0x{addr:04X}: WCET {wcet} T-states");
            }
            (None, None) => unreachable!(),
        }
        if let Some(frame) = out.fn_frames.iter().find(|f| f.name == target_fn) {
            println!(
                "  locals:  0x{:04X}..0x{:04X} ({} bytes)",
                frame.locals_base,
                frame.locals_base.wrapping_add(frame.locals_size),
                frame.locals_size
            );
            println!(
                "  scratch: 0x{:04X}..0x{:04X} ({} bytes)",
                frame.scratch_base,
                frame.scratch_base.wrapping_add(frame.scratch_size),
                frame.scratch_size
            );
            println!("  stack:   {} bytes", stack_text(frame.stack_depth));
        }
        return ExitCode::SUCCESS;
    }

    println!("=== Aun Inspect: {path} ===");
    println!(
        "Binary:      {} bytes @ 0x{:04X}",
        out.resident_bin.len(),
        out.code_origin
    );
    println!("Max Stack:   {} bytes", out.stack_analysis);
    if out.max_stack_bytes.is_none() {
        for unknown in &out.stack_analysis.unknowns {
            if let Some(&local_b) = out
                .stack_analysis
                .function_local_bounds
                .get(&unknown.symbol)
            {
                println!(
                    "  unresolved {} (local max: {} B): {}",
                    unknown.symbol, local_b, unknown.reason
                );
            } else {
                println!("  unresolved {}: {}", unknown.symbol, unknown.reason);
            }
        }
    }
    if !out.stack_analysis.enforced_recursions.is_empty() {
        for r in &out.stack_analysis.enforced_recursions {
            println!(
                "  enforced recursion {}: max_depth = {}, {} B/frame -> {} B (proven)",
                r.symbol, r.max_depth, r.per_frame_bytes, r.total_bytes
            );
        }
    }
    for ((symbol, sp), bytes) in &out.stack_analysis.switch_roots {
        println!("  fresh stack {symbol} at SP=0x{sp:04X}: {bytes} B");
    }
    if !out.stack_analysis.assumptions.is_empty() {
        for a in &out.stack_analysis.assumptions {
            println!("  assumption {}: {}", a.symbol, a.detail);
        }
    }
    println!("Total T:     {} T-states", out.total_tstates);

    println!(
        "\nUchiguri RAM Map (0x{:04X}..0x{:04X}, {} bytes):",
        out.ram_base, out.ram_end, out.ram_bytes
    );
    if out.globals.is_empty() {
        println!("  (no globals)");
    } else {
        for g in &out.globals {
            println!(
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
        println!(
            "  fn     {:<20} 0x{:04X}..0x{:04X} (locals {}B, scratch {}B, stack {}B)",
            f.name,
            f.locals_base,
            frame_end,
            f.locals_size,
            f.scratch_size,
            stack_text(f.stack_depth)
        );
    }

    println!("\nSymbols:");
    let mut syms: Vec<(&String, &u16)> = out.symbols.iter().collect();
    syms.sort_by(|a, b| a.1.cmp(b.1).then_with(|| a.0.cmp(b.0)));
    for (name, addr) in syms {
        println!("  0x{addr:04X}  {name}");
    }

    println!("\nT-State Summary:");
    let mut fn_ts: Vec<(&String, &u32)> = out.fn_tstates.iter().collect();
    fn_ts.sort_by(|a, b| a.0.cmp(b.0));
    for (name, ts) in &fn_ts {
        if let Some(wcet) = out.fn_wcet_tstates.get(*name) {
            println!("  {:<24} {:>6} T  (WCET {:>6} T)", name, ts, wcet);
        } else {
            println!("  {:<24} {:>6} T  (WCET unbounded)", name, ts);
        }
    }
    let mut extra_wcet: Vec<(&String, &u32)> = out
        .fn_wcet_tstates
        .iter()
        .filter(|(k, _)| !out.fn_tstates.contains_key(*k))
        .collect();
    extra_wcet.sort_by(|a, b| a.0.cmp(b.0));
    for (name, wcet) in extra_wcet {
        println!("  {:<24} {:>6}    (WCET {:>6} T)", name, "-", wcet);
    }
    println!("  {:<24} {:>6} T", "TOTAL", out.total_tstates);

    ExitCode::SUCCESS
}
