pub mod build;
pub mod cache;
pub mod inspect;
pub mod test;

use crate::docs;
use agent_man::RenderMode;
use aun_ir::TargetArch;
use aun_ir::backend::TargetBackend;
use std::process::ExitCode;

/// Exhaustive dispatch table mapping each [`TargetArch`] to its [`TargetBackend`] implementation.
pub(crate) fn backend_for(arch: TargetArch) -> &'static dyn TargetBackend {
    match arch {
        TargetArch::Z80 => &aun_z80::Z80Backend,
        TargetArch::Mcs51 => &aun_mcs51::Mcs51Backend,
        TargetArch::Mos6502 => &aun_6502::Mos6502Backend,
        TargetArch::Wdc65816 => &aun_65816::Wdc65816Backend,
        TargetArch::Spc700 => &aun_spc700::Spc700Backend,
        TargetArch::M68k => &aun_m68k::M68kBackend,
        TargetArch::I8086 => &aun_i8086::I8086Backend,
        TargetArch::Arm => &aun_arm::ArmBackend,
        TargetArch::Aarch64 => &aun_aarch64::Aarch64Backend,
        TargetArch::Pi32v2 => &aun_pi32v2::Pi32v2Backend,
        TargetArch::Wasm32 => &aun_wasm::WasmBackend,
    }
}

pub(crate) fn cmd_guide(args: &[String]) -> ExitCode {
    let mode = docs::detect_render_mode(args);
    let mut topic: Option<&str> = None;
    for arg in args {
        if matches!(arg.as_str(), "--agent" | "--terminal" | "--json") {
            continue;
        }
        if arg.starts_with('-') {
            eprintln!("error: unknown option `{arg}` for `aun guide`");
            return ExitCode::FAILURE;
        }
        if topic.is_none() {
            topic = Some(arg.as_str());
        }
    }
    let engine = docs::create_doc_engine();
    match engine.guide(topic, mode) {
        Ok(text) => {
            print!("{text}");
            ExitCode::SUCCESS
        }
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::FAILURE
        }
    }
}

pub(crate) fn cmd_explain(args: &[String]) -> ExitCode {
    let mode = docs::detect_render_mode(args);
    let mut code: Option<&str> = None;
    for arg in args {
        if matches!(arg.as_str(), "--agent" | "--terminal" | "--json") {
            continue;
        }
        if arg.starts_with('-') {
            eprintln!("error: unknown option `{arg}` for `aun explain`");
            return ExitCode::FAILURE;
        }
        if code.is_none() {
            code = Some(arg.as_str());
        }
    }
    let engine = docs::create_doc_engine();
    let Some(query) = code else {
        match engine.guide(None, mode) {
            Ok(text) => {
                print!("{text}");
                if mode != RenderMode::Json {
                    println!(
                        "\nRun `aun explain <code>` (e.g. `aun explain E009`) or `aun guide <topic>` for details."
                    );
                }
                return ExitCode::SUCCESS;
            }
            Err(err) => {
                eprintln!("error: {err}");
                return ExitCode::FAILURE;
            }
        }
    };
    match engine.explain(query, mode) {
        Ok(text) => {
            print!("{text}");
            ExitCode::SUCCESS
        }
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::FAILURE
        }
    }
}
