//! `aun cache` subcommand (`status`, `clean`).

use std::path::PathBuf;
use std::process::ExitCode;

fn format_bytes(bytes: u64) -> String {
    const KIB: f64 = 1024.0;
    const MIB: f64 = 1024.0 * 1024.0;
    const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
    let b = bytes as f64;
    if b >= GIB {
        format!("{:.2} GiB", b / GIB)
    } else if b >= MIB {
        format!("{:.2} MiB", b / MIB)
    } else if b >= KIB {
        format!("{:.1} KiB", b / KIB)
    } else {
        format!("{bytes} B")
    }
}

fn print_cache_usage() {
    eprintln!(
        "Usage:\n  \
         aun cache [status] [--cache-dir <dir>]   Show disk cache directory, entry counts, and size\n  \
         aun cache clean [--cache-dir <dir>]      Remove all cached build and blob entries\n\n\
         Environment:\n  \
         AUN_CACHE_DIR=<path>   Override default cache directory\n  \
         AUN_CACHE_DIR=off      Disable disk caching"
    );
}

pub(crate) fn cmd_cache(args: &[String]) -> ExitCode {
    let mut action: Option<&str> = None;
    let mut cache_dir_override: Option<PathBuf> = None;

    let mut i = 0;
    while i < args.len() {
        let arg = args[i].as_str();
        match arg {
            "-h" | "--help" => {
                print_cache_usage();
                return ExitCode::SUCCESS;
            }
            "--cache-dir" => {
                let Some(val) = args.get(i + 1) else {
                    eprintln!("error: `--cache-dir` requires a directory argument");
                    return ExitCode::FAILURE;
                };
                cache_dir_override = Some(PathBuf::from(val));
                i += 2;
            }
            a if a.starts_with("--cache-dir=") => {
                let val = &a["--cache-dir=".len()..];
                if val.is_empty() {
                    eprintln!("error: `--cache-dir=` requires a directory argument");
                    return ExitCode::FAILURE;
                }
                cache_dir_override = Some(PathBuf::from(val));
                i += 1;
            }
            "status" | "clean" => {
                if action.is_some() {
                    eprintln!("error: unexpected argument `{arg}` for `aun cache`");
                    return ExitCode::FAILURE;
                }
                action = Some(arg);
                i += 1;
            }
            other => {
                eprintln!("error: unknown argument `{other}` for `aun cache`");
                print_cache_usage();
                return ExitCode::FAILURE;
            }
        }
    }

    let action = action.unwrap_or("status");
    let Some(dir) = cache_dir_override.or_else(aun_ir::disk_cache::default_cache_dir) else {
        println!("aun cache: disabled (AUN_CACHE_DIR=off)");
        return ExitCode::SUCCESS;
    };

    match action {
        "status" => {
            let stats = aun_ir::disk_cache::cache_stats(&dir);
            let fp = aun_ir::disk_cache::compiler_fingerprint();
            let fp_short = &fp[..fp.len().min(16)];
            println!("aun cache status:");
            println!("  dir:         {}", stats.dir.display());
            println!("  compiler:    {fp_short}");
            println!("  builds (L1): {} entries", stats.build_entries);
            println!("  blobs  (L2): {} entries", stats.blob_entries);
            println!("  fns    (L2): {} entries", stats.fn_entries);
            println!("  total:       {}", format_bytes(stats.total_bytes));
            ExitCode::SUCCESS
        }
        "clean" => match aun_ir::disk_cache::cache_clean(&dir) {
            Ok(removed) => {
                println!(
                    "aun cache clean: removed {} build entries, {} blob entries, and {} fn entries ({}) from {}",
                    removed.build_entries,
                    removed.blob_entries,
                    removed.fn_entries,
                    format_bytes(removed.total_bytes),
                    removed.dir.display()
                );
                ExitCode::SUCCESS
            }
            Err(e) => {
                eprintln!("error: failed to clean cache `{}`: {e}", dir.display());
                ExitCode::FAILURE
            }
        },
        _ => unreachable!(),
    }
}
