//! Top-level and per-subcommand CLI help text (`aun --help`, `aun help <cmd>`, `aun <cmd> --help`).

pub fn usage_text() -> String {
    format!(
        "aun {} — Aun language compiler and embedded toolchain\n\n\
         Usage:\n  \
           aun build [options] <file.aun|file.s|aun.toml> ...   Compile and link a program\n  \
           aun cache [status|clean] [--cache-dir <dir>]         Inspect or clear the disk cache\n  \
           aun test [options] <file.aun|aun.toml> ...           Run #[test] functions in the interpreter\n  \
           aun inspect [options] <file.aun|aun.toml> ...        Inspect lowered IR, symbols, or T-states\n  \
           aun guide [topic] [--agent|--terminal|--json]        List or read built-in guides\n  \
           aun explain [code] [--agent|--terminal|--json]       List or explain diagnostic rules (E001..E009)\n  \
           aun help [command]                                   Show general or per-command help\n  \
           aun mcp                                              Start the documentation MCP server\n  \
           aun lsp                                              Start the language server (LSP)\n  \
           aun --version                                        Print compiler version\n\n\
         Common `aun build` options:\n  \
           -o, --out-dir <dir>         Output directory\n  \
           --release                   Optimize and strip debug checks\n  \
           --opt <size|speed>          Optimization goal override\n  \
           --jobs, -j <N|auto>         Worker threads for parallel compilation\n  \
           --timings                   Print per-phase compilation timings\n  \
           --memory-report[=full]      Print ROM/RAM memory breakdown (z80, mcs51)\n  \
           --no-cache                  Bypass the disk cache\n\n\
         Run `aun <command> --help` or `aun help <command>` for all options of a subcommand.",
        env!("CARGO_PKG_VERSION")
    )
}

pub fn command_help(cmd: &str) -> Option<&'static str> {
    match cmd {
        "build" => Some(
            "Usage: aun build [options] <file.aun|file.s|aun.toml> ...\n\n\
             Compile and link Aun sources (and optional external assembly) for the declared target.\n\n\
             Options:\n  \
               -o, --out-dir <dir>              Write outputs into <dir>\n  \
               --release                        Enable release optimizations and strip debug checks\n  \
               --opt <size|speed>               Set default optimization goal (overrides aun.toml)\n  \
               --checks=<list>                  Override runtime checks (e.g. none, all, bounds,overflow)\n  \
               --format <fmt>                   Output format: bin, sdasz80, md, x, com, darwin-s, elf-s, wasm, wasm-o\n  \
               --asm <file.s|dir>               Link external assembly file(s) or directory\n  \
               --startup-asm <file.s>           Link startup assembly placed at code origin\n  \
               -I <dir>                         Add include search directory\n  \
               --code-origin <addr>             Override binary code origin address\n  \
               --ram-base <addr|auto>           Override RAM base address (or auto)\n  \
               --overlay-load-align <bytes>     Align overlay load addresses to <bytes>\n  \
               --overlay-main-reserve <bytes>   Reserve at least <bytes> free in primary overlay after rounding\n  \
               --pack-effort=<fast|max>         Overlay/code packing search effort\n  \
               --symbol-prefix <prefix>         Prefix exported symbols with <prefix>\n  \
               --entry-fn <name>                Pin entry function <name> at code origin\n  \
               --no-startup                     Omit default Z80 startup stub so entry sits at code origin\n  \
               --no-shadow-regs                 Default Z80 allocation to main bank only (allow_regs / using(shadow) still override)\n  \
               --vmir-only                      Temporary: compile every Z80 function with VMIR, without direct codegen\n  \
               --sram-section <name>            Override ARM SRAM code section name\n  \
               --context                        Emit LLM/debug context summary alongside build outputs\n  \
               --memory-report                  Print ROM/RAM breakdown for z80 and mcs51 (works even on E006)\n  \
               --memory-report=full             Include every symbol in the memory report\n  \
               --timings                        Print per-phase compilation timing breakdown\n  \
               -j, --jobs <N|auto>              Parallel worker count (default: auto)\n  \
               --cluster-opt=<auto|on|off>      Cluster-local MIR optimization mode (default: auto)\n  \
               --no-cache                       Disable reading/writing the disk build cache\n  \
               --cache-dir <dir>                Override disk cache directory\n  \
               --message-format <fmt>           Diagnostic format: human, short, json\n  \
               -h, --help                       Show this help message",
        ),
        "cache" => Some(
            "Usage: aun cache [status|clean] [--cache-dir <dir>]\n\n\
             Inspect or clear the content-addressed disk build cache.\n\n\
             Subcommands:\n  \
               status                           Show cache path, entry counts, and disk usage (default)\n  \
               clean                            Delete all cached build artifacts\n\n\
             Options:\n  \
               --cache-dir <dir>                Override disk cache directory\n  \
               -h, --help                       Show this help message",
        ),
        "test" => Some(
            "Usage: aun test [options] <file.aun|aun.toml> ...\n\n\
             Run `#[test]` functions using the built-in Aun IR interpreter.\n\n\
             Options:\n  \
               --strict-externs                 Fail if an unmocked extern function is called\n  \
               --trace                          Print interpreter execution trace\n  \
               --message-format <fmt>           Diagnostic format: human, short, json\n  \
               -h, --help                       Show this help message",
        ),
        "inspect" => Some(
            "Usage: aun inspect [options] <file.aun|aun.toml> ...\n\n\
             Inspect lowered IR, symbol layout, or Z80 T-state estimates for a project.\n\n\
             Options:\n  \
               --release                        Run release optimization passes before inspecting\n  \
               --opt <size|speed>               Set optimization goal override\n  \
               --tstates <fn>                   Print Z80 T-state breakdown for function <fn>\n  \
               --message-format <fmt>           Diagnostic format: human, short, json\n  \
               -h, --help                       Show this help message",
        ),
        "guide" => Some(
            "Usage: aun guide [topic] [--agent|--terminal|--json]\n\n\
             List built-in documentation topics or display a specific guide.\n\n\
             Options:\n  \
               --agent                          Render compact agent-friendly output\n  \
               --terminal                       Render terminal-formatted output\n  \
               --json                           Render structured JSON output\n  \
               -h, --help                       Show this help message",
        ),
        "explain" => Some(
            "Usage: aun explain [code] [--agent|--terminal|--json]\n\n\
             List diagnostic rule codes or explain a specific rule (e.g. E001..E009).\n\n\
             Options:\n  \
               --agent                          Render compact agent-friendly output\n  \
               --terminal                       Render terminal-formatted output\n  \
               --json                           Render structured JSON output\n  \
               -h, --help                       Show this help message",
        ),
        "mcp" => Some(
            "Usage: aun mcp\n\n\
             Start the built-in Aun documentation MCP server over stdio.",
        ),
        "lsp" => Some(
            "Usage: aun lsp\n\n\
             Start the Aun Language Server Protocol (LSP) server over stdio.",
        ),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn issue740_usage_and_per_command_help_cover_all_options() {
        let usage = usage_text();
        for needle in [
            "aun help [command]",
            "--timings",
            "--jobs",
            "--memory-report",
            "--opt",
            "aun <command> --help",
        ] {
            assert!(usage.contains(needle), "usage missing `{needle}`:\n{usage}");
        }

        let build = command_help("build").expect("build help");
        for flag in [
            "-o, --out-dir",
            "--release",
            "--opt",
            "--checks=",
            "--format",
            "--asm",
            "--startup-asm",
            "-I",
            "--code-origin",
            "--ram-base",
            "--overlay-load-align",
            "--pack-effort=",
            "--symbol-prefix",
            "--entry-fn",
            "--no-startup",
            "--no-shadow-regs",
            "--vmir-only",
            "--sram-section",
            "--context",
            "--memory-report",
            "--memory-report=full",
            "--timings",
            "-j, --jobs",
            "--no-cache",
            "--cache-dir",
            "--message-format",
        ] {
            assert!(
                build.contains(flag),
                "build help missing `{flag}`:\n{build}"
            );
        }

        for cmd in [
            "build", "cache", "test", "inspect", "guide", "explain", "mcp", "lsp",
        ] {
            assert!(command_help(cmd).is_some(), "missing help for `{cmd}`");
        }
        assert!(command_help("nonexistent").is_none());
    }
}
