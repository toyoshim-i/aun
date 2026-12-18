//! `aun` command-line driver (`aun build`, `aun test`, `aun inspect`, `aun guide`, `aun explain`, `aun mcp`, `aun lsp`).

mod asm_loader;
mod cmd;
mod config;
mod diag;
mod docs;
mod output;

#[cfg(test)]
mod tests;

use std::env;
use std::process::ExitCode;

fn print_usage() {
    eprintln!(
        "aun {} — Aun language compiler and Z80 toolchain\n\n\
         Usage:\n  \
           aun build [-o <dir>] [--release] [--checks=<list>] [--format bin|sdasz80|md|com|darwin-s|elf-s] [--context] [--message-format human|short|json] [--asm <file.s|dir>] [--startup-asm <file.s>] [-I <dir>] [--code-origin <addr>] [--ram-base <addr|auto>] [--overlay-load-align <bytes>] [--pack-effort=fast|max] [--symbol-prefix <prefix>] [--no-cache] [--cache-dir <dir>] <file.aun|file.s|aun.toml> ...\n  \
           aun cache [status|clean] [--cache-dir <dir>]         (inspect or clear the disk cache)\n  \
           aun test [--strict-externs] [--trace] [--message-format human|short|json] <file.aun|aun.toml> ...\n  \
           aun inspect [--release] [--tstates <fn>] [--message-format human|short|json] <file.aun>\n  \
           aun guide [topic] [--agent|--terminal|--json]       (list or read built-in guides)\n  \
           aun explain [code] [--agent|--terminal|--json]      (list or explain diagnostic rules, e.g. E001..E009)\n  \
           aun mcp\n  \
           aun lsp\n  \
           aun --version",
        env!("CARGO_PKG_VERSION")
    );
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("--version" | "-V") => {
            println!("aun {}", env!("CARGO_PKG_VERSION"));
            ExitCode::SUCCESS
        }
        Some("--help" | "-h") | None => {
            print_usage();
            ExitCode::SUCCESS
        }
        Some("build") => cmd::build::cmd_build(&args[1..]),
        Some("cache") => cmd::cache::cmd_cache(&args[1..]),
        Some("test") => cmd::test::cmd_test(&args[1..]),
        Some("inspect") => cmd::inspect::cmd_inspect(&args[1..]),
        Some("guide") => cmd::cmd_guide(&args[1..]),
        Some("explain") => cmd::cmd_explain(&args[1..]),
        Some("mcp") => {
            if let Err(err) = docs::create_doc_engine().serve_stdio() {
                eprintln!("error: MCP server failed: {err}");
                ExitCode::FAILURE
            } else {
                ExitCode::SUCCESS
            }
        }
        Some("lsp") => {
            if let Err(err) = aun_lsp::run_stdio(Box::new(docs::LspDocProvider::new())) {
                eprintln!("error: LSP server failed: {err}");
                ExitCode::FAILURE
            } else {
                ExitCode::SUCCESS
            }
        }
        Some(other) => {
            eprintln!("error: unknown subcommand `{other}`");
            print_usage();
            ExitCode::FAILURE
        }
    }
}
