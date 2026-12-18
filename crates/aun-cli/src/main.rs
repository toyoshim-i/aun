//! `aun` command-line driver (`aun build`, `aun test`, `aun inspect`, `aun guide`, `aun explain`, `aun mcp`, `aun lsp`).

mod asm_loader;
mod cmd;
mod config;
mod diag;
mod docs;
mod help;
mod output;

#[cfg(test)]
mod tests;

use std::env;
use std::process::ExitCode;

fn has_help_flag(args: &[String]) -> bool {
    args.iter().any(|a| a == "--help" || a == "-h")
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("--version" | "-V") => {
            println!("aun {}", env!("CARGO_PKG_VERSION"));
            ExitCode::SUCCESS
        }
        Some("--help" | "-h") | None => {
            println!("{}", help::usage_text());
            ExitCode::SUCCESS
        }
        Some("help") => match args.get(1).map(String::as_str) {
            None | Some("--help" | "-h") => {
                println!("{}", help::usage_text());
                ExitCode::SUCCESS
            }
            Some(cmd) => {
                if let Some(text) = help::command_help(cmd) {
                    println!("{text}");
                    ExitCode::SUCCESS
                } else {
                    eprintln!("error: unknown subcommand `{cmd}`");
                    eprintln!("{}", help::usage_text());
                    ExitCode::FAILURE
                }
            }
        },
        Some(
            cmd @ ("build" | "cache" | "test" | "inspect" | "guide" | "explain" | "mcp" | "lsp"),
        ) if has_help_flag(&args[1..]) => {
            if let Some(text) = help::command_help(cmd) {
                println!("{text}");
            }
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
            eprintln!("{}", help::usage_text());
            ExitCode::FAILURE
        }
    }
}
