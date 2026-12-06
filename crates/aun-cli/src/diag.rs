use crate::docs;
use agent_man::RenderMode;
use aun_front::CompileError;
use aun_ir::IrProgram;
use std::path::Path;
use std::process::ExitCode;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) enum MessageFormat {
    #[default]
    Human,
    Short,
    Json,
}

pub(crate) fn parse_message_format(raw: &str) -> Result<MessageFormat, String> {
    match raw.trim() {
        "human" => Ok(MessageFormat::Human),
        "short" => Ok(MessageFormat::Short),
        "json" => Ok(MessageFormat::Json),
        other => Err(format!(
            "invalid `--message-format` value `{other}` (expected `human`, `short`, or `json`)"
        )),
    }
}

pub(crate) fn print_diagnostics(err: CompileError, fmt: MessageFormat) {
    let engine = if fmt == MessageFormat::Human {
        Some(docs::create_doc_engine())
    } else {
        None
    };
    for d in err.diagnostics {
        match fmt {
            MessageFormat::Human => {
                eprintln!("{}", d.render_pretty(&err.source_map));
                if let Some(ref eng) = engine
                    && let Some(hint) = docs::diagnostic_hint(eng, &d.message, RenderMode::Agent)
                {
                    eprintln!("  {hint}");
                }
            }
            MessageFormat::Short => {
                eprintln!("{}", d.render_short(&err.source_map));
            }
            MessageFormat::Json => {
                eprintln!("{}", d.render_json(&err.source_map));
            }
        }
    }
}

#[cfg(test)]
pub(crate) fn compile_file(path: &str) -> Result<(String, IrProgram), ExitCode> {
    compile_file_with_fmt(path, MessageFormat::Human)
}

pub(crate) fn compile_file_with_fmt(
    path: &str,
    fmt: MessageFormat,
) -> Result<(String, IrProgram), ExitCode> {
    match aun_front::compile_file_with_map(Path::new(path)) {
        Ok(res) => Ok(res),
        Err(err) => {
            print_diagnostics(err, fmt);
            Err(ExitCode::FAILURE)
        }
    }
}

#[cfg(test)]
pub(crate) fn compile_files(paths: &[String]) -> Result<(String, IrProgram), ExitCode> {
    compile_files_with_fmt(paths, MessageFormat::Human)
}

pub(crate) fn compile_files_with_fmt(
    paths: &[String],
    fmt: MessageFormat,
) -> Result<(String, IrProgram), ExitCode> {
    let path_refs: Vec<&Path> = paths.iter().map(Path::new).collect();
    match aun_front::compile_files_with_map(&path_refs) {
        Ok(res) => Ok(res),
        Err(err) => {
            print_diagnostics(err, fmt);
            Err(ExitCode::FAILURE)
        }
    }
}

pub(crate) fn compile_files_for_test_with_fmt(
    paths: &[String],
    fmt: MessageFormat,
) -> Result<(String, IrProgram), ExitCode> {
    let path_refs: Vec<&Path> = paths.iter().map(Path::new).collect();
    match aun_front::compile_files_for_test_with_map(&path_refs) {
        Ok(res) => Ok(res),
        Err(err) => {
            print_diagnostics(err, fmt);
            Err(ExitCode::FAILURE)
        }
    }
}

/// Converts a byte offset in `src` to 1-based `(line, col)`.
pub(crate) fn offset_to_line_col(src: &str, byte_offset: u32) -> (usize, usize) {
    let clamped = (byte_offset as usize).min(src.len());
    let prefix = &src[..clamped];
    let line = prefix.bytes().filter(|&b| b == b'\n').count() + 1;
    let col = prefix
        .rfind('\n')
        .map(|nl| clamped - nl)
        .unwrap_or(clamped + 1);
    (line, col)
}
