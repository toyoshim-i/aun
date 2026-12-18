pub mod build;
pub mod cache;
pub mod inspect;
pub mod test;

use crate::docs;
use agent_man::RenderMode;
use std::process::ExitCode;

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
