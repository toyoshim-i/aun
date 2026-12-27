use crate::cmd::backend_for;
use crate::config::parse_opt_goal_str;
use crate::diag::{MessageFormat, compile_file_with_fmt, parse_message_format};
use crate::docs;
use aun_ir::backend::InspectOptions;
use std::process::ExitCode;

pub(crate) fn cmd_inspect(args: &[String]) -> ExitCode {
    let mut tstates_fn: Option<String> = None;
    let mut source_path: Option<String> = None;
    let mut release = false;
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

    let backend = backend_for(target_arch);
    let inspect_opts = InspectOptions {
        release,
        source_path: path,
        tstates_fn,
    };
    match backend.inspect(&program, &inspect_opts) {
        Ok(report) => {
            print!("{}", report.text);
            ExitCode::SUCCESS
        }
        Err(err) => {
            docs::print_backend_error(&err);
            ExitCode::FAILURE
        }
    }
}
