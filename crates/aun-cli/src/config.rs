use aun_ir::IrProgram;
use std::fs;
use std::path::{Path, PathBuf};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum RamBaseConfig {
    Fixed(u16),
    Auto,
}

pub(crate) fn parse_ram_base_config(raw: &str) -> Option<RamBaseConfig> {
    let s = raw.trim().trim_matches('"').trim_matches('\'');
    if s.eq_ignore_ascii_case("auto") {
        Some(RamBaseConfig::Auto)
    } else {
        parse_u16_addr(s).map(RamBaseConfig::Fixed)
    }
}

pub(crate) fn parse_overlay_align(raw: &str) -> Option<u16> {
    let s = raw.trim().trim_matches('"').trim_matches('\'');
    let v = parse_u16_addr(s)?;
    (v >= 1 && v.is_power_of_two()).then_some(v)
}

#[derive(Clone)]
pub(crate) struct AsmInput {
    pub(crate) path: String,
    pub(crate) owner_state: Option<String>,
    pub(crate) is_startup: bool,
}

pub(crate) fn parse_u16_addr(raw: &str) -> Option<u16> {
    let s = raw.trim().trim_matches('"');
    if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
        u16::from_str_radix(hex, 16).ok()
    } else {
        s.parse::<u16>().ok()
    }
}

pub(crate) fn collect_asm_arg(raw: &str, asm_specs: &mut Vec<AsmInput>) -> Result<(), String> {
    if let Some((state, path_str)) = raw.split_once('=')
        && !state.trim().is_empty()
        && !path_str.trim().is_empty()
    {
        return collect_asm_with_owner(
            Path::new(path_str.trim()),
            Some(state.trim().to_string()),
            false,
            asm_specs,
        );
    }
    collect_asm_with_owner(Path::new(raw), None, false, asm_specs)
}

pub(crate) fn collect_asm_with_owner(
    path: &Path,
    owner_state: Option<String>,
    is_startup: bool,
    asm_specs: &mut Vec<AsmInput>,
) -> Result<(), String> {
    if path.is_dir() {
        let mut files = Vec::new();
        let entries = fs::read_dir(path)
            .map_err(|e| format!("failed to read asm directory `{}`: {e}", path.display()))?;
        for entry in entries {
            let entry = entry.map_err(|e| format!("failed to read directory entry: {e}"))?;
            let p = entry.path();
            if p.is_file()
                && p.extension()
                    .and_then(|e| e.to_str())
                    .is_some_and(|e| matches!(e.to_ascii_lowercase().as_str(), "s" | "asm"))
            {
                files.push(p);
            }
        }
        files.sort();
        for p in files {
            asm_specs.push(AsmInput {
                path: p.to_string_lossy().into_owned(),
                owner_state: owner_state.clone(),
                is_startup,
            });
        }
    } else {
        asm_specs.push(AsmInput {
            path: path.to_string_lossy().into_owned(),
            owner_state,
            is_startup,
        });
    }
    Ok(())
}

pub(crate) fn strip_toml_comment(line: &str) -> &str {
    let mut in_quotes = false;
    let mut escaped = false;
    for (idx, ch) in line.char_indices() {
        if escaped {
            escaped = false;
            continue;
        }
        match ch {
            '\\' if in_quotes => escaped = true,
            '"' => in_quotes = !in_quotes,
            '#' if !in_quotes => return line[..idx].trim(),
            _ => {}
        }
    }
    line.trim()
}

pub(crate) fn extract_toml_string_list(rhs: &str) -> Vec<String> {
    let inner = rhs.trim().trim_start_matches('[').trim_end_matches(']');
    let mut out = Vec::new();
    let mut chars = inner.chars();
    while let Some(ch) = chars.next() {
        if ch == '"' {
            let mut s = String::new();
            let mut esc = false;
            for c in chars.by_ref() {
                if esc {
                    s.push(c);
                    esc = false;
                } else if c == '\\' {
                    esc = true;
                } else if c == '"' {
                    break;
                } else {
                    s.push(c);
                }
            }
            if !s.is_empty() {
                out.push(s);
            }
        }
    }
    out
}

pub(crate) fn extract_toml_string(rhs: &str) -> Option<String> {
    let t = rhs.trim();
    let quote = if t.starts_with('"') && t.ends_with('"') && t.len() >= 2 {
        '"'
    } else if t.starts_with('\'') && t.ends_with('\'') && t.len() >= 2 {
        '\''
    } else {
        return None;
    };
    let inner = &t[1..t.len() - 1];
    let mut out = String::with_capacity(inner.len());
    let mut esc = false;
    for ch in inner.chars() {
        if esc {
            out.push(ch);
            esc = false;
        } else if quote == '"' && ch == '\\' {
            esc = true;
        } else {
            out.push(ch);
        }
    }
    Some(out)
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum TomlSection {
    Root,
    OverlayAsm,
    Test,
    Opt,
    StackExterns,
    StackSwitch,
    StackIndirect,
    Other,
}

#[derive(Default, Debug, Clone)]
pub(crate) struct OptTomlConfig {
    pub(crate) goal: Option<aun_ir::OptGoal>,
    pub(crate) size: Option<Vec<PathBuf>>,
    pub(crate) speed: Option<Vec<PathBuf>>,
}

pub(crate) fn parse_opt_goal_str(raw: &str) -> Result<aun_ir::OptGoal, String> {
    match raw.trim() {
        "speed" => Ok(aun_ir::OptGoal::Speed),
        "size" => Ok(aun_ir::OptGoal::Size),
        other => Err(format!(
            "invalid optimization goal `{other}` (expected `speed` or `size`)"
        )),
    }
}

pub(crate) fn apply_opt_config(
    program: &mut IrProgram,
    toml_opt: &OptTomlConfig,
    cli_opt: Option<aun_ir::OptGoal>,
) -> Result<Option<String>, String> {
    let default_goal = toml_opt.goal.unwrap_or(aun_ir::OptGoal::Speed);
    if toml_opt.size.is_some() && toml_opt.speed.is_some() {
        return Err(
            "`[opt] size` and `[opt] speed` are mutually exclusive in `aun.toml`".to_string(),
        );
    }
    if default_goal == aun_ir::OptGoal::Speed && toml_opt.speed.is_some() {
        return Err(
            "`[opt] speed = [...]` is redundant when `[opt] goal` is `speed` (the default); list `size = [...]` exceptions instead".to_string(),
        );
    }
    if default_goal == aun_ir::OptGoal::Size && toml_opt.size.is_some() {
        return Err(
            "`[opt] size = [...]` is redundant when `[opt] goal` is `size`; list `speed = [...]` exceptions instead".to_string(),
        );
    }

    if let Some(forced) = cli_opt {
        program.opt_goal = forced;
        for f in &mut program.functions {
            f.opt_goal = None;
        }
        let warning = if toml_opt.size.is_some() || toml_opt.speed.is_some() {
            Some(format!(
                "warning: `--opt={}` forces the whole build and ignores per-file `[opt]` lists in `aun.toml`",
                match forced {
                    aun_ir::OptGoal::Speed => "speed",
                    aun_ir::OptGoal::Size => "size",
                }
            ))
        } else {
            None
        };
        return Ok(warning);
    }

    program.opt_goal = default_goal;
    for f in &mut program.functions {
        f.opt_goal = None;
    }

    let (override_goal, list) = match (&toml_opt.size, &toml_opt.speed) {
        (Some(paths), None) => (aun_ir::OptGoal::Size, paths),
        (None, Some(paths)) => (aun_ir::OptGoal::Speed, paths),
        _ => return Ok(None),
    };

    let built_canon: Vec<PathBuf> = program
        .source_files
        .iter()
        .map(|p| fs::canonicalize(p).unwrap_or_else(|_| PathBuf::from(p)))
        .collect();

    let mut override_file_ids: std::collections::HashSet<u16> = std::collections::HashSet::new();
    for entry in list {
        if !entry.is_file() {
            return Err(format!(
                "`[opt]` lists `{}` which does not exist",
                entry.display()
            ));
        }
        let canon = fs::canonicalize(entry).unwrap_or_else(|_| entry.clone());
        let mut matched = false;
        for (fid, built) in built_canon.iter().enumerate() {
            if *built == canon {
                override_file_ids.insert(fid as u16);
                matched = true;
            }
        }
        if !matched {
            return Err(format!(
                "`[opt]` lists `{}` which is not part of this build",
                entry.display()
            ));
        }
    }

    for f in &mut program.functions {
        if let Some(file_id) = f.source_file
            && override_file_ids.contains(&file_id)
        {
            f.opt_goal = Some(override_goal);
        }
    }
    Ok(None)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn parse_aun_toml(
    manifest_path: &Path,
    source_paths: &mut Vec<String>,
    mut test_sources: Option<&mut Vec<String>>,
    asm_paths: &mut Vec<AsmInput>,
    asm_include_dirs: &mut Vec<PathBuf>,
    code_origin: &mut Option<u16>,
    ram_base: &mut Option<RamBaseConfig>,
    overlay_load_align: &mut Option<u16>,
    overlay_main_reserve: &mut Option<usize>,
    symbol_prefix: &mut Option<String>,
    entry_fn: &mut Option<String>,
    no_startup: &mut Option<bool>,
    opt_cfg: &mut OptTomlConfig,
    stack_contract: &mut aun_z80::stack_depth::StackContract,
) -> Result<(), String> {
    let text = fs::read_to_string(manifest_path)
        .map_err(|e| format!("failed to read `{}`: {e}", manifest_path.display()))?;
    let base_dir = manifest_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));

    // Join multi-line `[ ... ]` key-value assignments into logical lines
    let mut statements = Vec::new();
    let mut pending = String::new();
    let mut bracket_depth = 0usize;
    for raw in text.lines() {
        let stripped = strip_toml_comment(raw);
        if stripped.is_empty() {
            continue;
        }
        if !pending.is_empty() {
            pending.push(' ');
        }
        pending.push_str(stripped);
        for ch in stripped.chars() {
            match ch {
                '[' => bracket_depth += 1,
                ']' => bracket_depth = bracket_depth.saturating_sub(1),
                _ => {}
            }
        }
        if bracket_depth == 0 {
            statements.push(std::mem::take(&mut pending));
        }
    }
    if !pending.is_empty() {
        statements.push(pending);
    }

    let mut section = TomlSection::Root;
    for stmt in statements {
        let trimmed = stmt.trim();
        if trimmed.starts_with('[') && trimmed.ends_with(']') && !trimmed.contains('=') {
            section = match trimmed {
                "[overlay_asm]" => TomlSection::OverlayAsm,
                "[test]" => TomlSection::Test,
                "[opt]" => TomlSection::Opt,
                "[stack.switch]" => TomlSection::StackSwitch,
                "[stack.externs]" => TomlSection::StackExterns,
                "[stack.indirect]" => TomlSection::StackIndirect,
                _ => TomlSection::Other,
            };
            continue;
        }
        let Some((lhs, rhs)) = trimmed.split_once('=') else {
            continue;
        };
        let key = lhs.trim().trim_matches('"').trim_matches('\'');
        let val = rhs.trim();
        match section {
            TomlSection::OverlayAsm => {
                for rel in extract_toml_string_list(val) {
                    collect_asm_with_owner(
                        &base_dir.join(rel),
                        Some(key.to_string()),
                        false,
                        asm_paths,
                    )?;
                }
            }
            TomlSection::Test => {
                if key == "sources"
                    && let Some(ts) = test_sources.as_deref_mut()
                {
                    for rel in extract_toml_string_list(val) {
                        ts.push(base_dir.join(rel).to_string_lossy().into_owned());
                    }
                }
            }
            TomlSection::Opt => match key {
                "goal" => {
                    let s = extract_toml_string(val).ok_or_else(|| {
                        format!(
                            "invalid `[opt] goal` value `{val}` in `{}`",
                            manifest_path.display()
                        )
                    })?;
                    opt_cfg.goal = Some(parse_opt_goal_str(&s)?);
                }
                "size" => {
                    let list = opt_cfg.size.get_or_insert_with(Vec::new);
                    for rel in extract_toml_string_list(val) {
                        list.push(base_dir.join(rel));
                    }
                }
                "speed" => {
                    let list = opt_cfg.speed.get_or_insert_with(Vec::new);
                    for rel in extract_toml_string_list(val) {
                        list.push(base_dir.join(rel));
                    }
                }
                other => {
                    return Err(format!(
                        "unknown key `{other}` in `[opt]` section of `{}`",
                        manifest_path.display()
                    ));
                }
            },
            TomlSection::StackSwitch => {
                if !matches!(val, "\"noreturn\"" | "'noreturn'") {
                    return Err(format!("expected \"noreturn\" for {key} in [stack.switch]"));
                }
                stack_contract.noreturn_switches.insert(key.to_string());
            }
            TomlSection::StackExterns => {
                let bytes = parse_u16_addr(val).ok_or_else(|| {
                    format!(
                        "invalid `[stack.externs]` byte bound `{val}` for `{key}` in `{}`",
                        manifest_path.display()
                    )
                })?;
                stack_contract.extern_bytes.insert(key.to_string(), bytes);
            }
            TomlSection::StackIndirect => {
                if val.starts_with('[') {
                    let targets = extract_toml_string_list(val);
                    if targets.is_empty() {
                        return Err(format!(
                            "empty `[stack.indirect]` target list for `{key}` in `{}`",
                            manifest_path.display()
                        ));
                    }
                    stack_contract
                        .indirect_targets
                        .insert(key.to_string(), targets);
                } else {
                    let bytes = parse_u16_addr(val).ok_or_else(|| {
                        format!(
                            "invalid `[stack.indirect]` bound `{val}` for `{key}` in `{}` (expected integer bytes or string array)",
                            manifest_path.display()
                        )
                    })?;
                    stack_contract
                        .indirect_max_bytes
                        .insert(key.to_string(), bytes);
                }
            }
            TomlSection::Other => {}
            TomlSection::Root => match key {
                "entry" => {
                    if let Some(rel) = extract_toml_string_list(val).into_iter().next() {
                        source_paths.push(base_dir.join(rel).to_string_lossy().into_owned());
                    }
                }
                "sources" => {
                    for rel in extract_toml_string_list(val) {
                        source_paths.push(base_dir.join(rel).to_string_lossy().into_owned());
                    }
                }
                "test_sources" => {
                    if let Some(ts) = test_sources.as_deref_mut() {
                        for rel in extract_toml_string_list(val) {
                            ts.push(base_dir.join(rel).to_string_lossy().into_owned());
                        }
                    }
                }
                "asm_sources" => {
                    for rel in extract_toml_string_list(val) {
                        collect_asm_with_owner(&base_dir.join(rel), None, false, asm_paths)?;
                    }
                }
                "startup_asm" | "crt0" => {
                    for rel in extract_toml_string_list(val) {
                        collect_asm_with_owner(&base_dir.join(rel), None, true, asm_paths)?;
                    }
                }
                "asm_include_dirs" => {
                    for rel in extract_toml_string_list(val) {
                        asm_include_dirs.push(base_dir.join(rel));
                    }
                }
                "code_origin" => {
                    let parsed = parse_u16_addr(val).ok_or_else(|| {
                        format!(
                            "invalid `code_origin` in `{}`: `{val}`",
                            manifest_path.display()
                        )
                    })?;
                    *code_origin = Some(parsed);
                }
                "ram_base" => {
                    let parsed = parse_ram_base_config(val).ok_or_else(|| {
                        format!(
                            "invalid `ram_base` in `{}`: `{val}` (expected address or \"auto\")",
                            manifest_path.display()
                        )
                    })?;
                    *ram_base = Some(parsed);
                }
                "overlay_load_align" | "load_align" | "sector_size" => {
                    let parsed = parse_overlay_align(val).ok_or_else(|| {
                        format!(
                            "invalid `{key}` in `{}`: `{val}` (expected power-of-two byte size)",
                            manifest_path.display()
                        )
                    })?;
                    *overlay_load_align = Some(parsed);
                }
                "overlay_main_reserve" => {
                    let parsed = parse_u16_addr(val).map(usize::from).ok_or_else(|| {
                        format!(
                            "invalid `overlay_main_reserve` in `{}`: `{val}` (expected byte count)",
                            manifest_path.display()
                        )
                    })?;
                    *overlay_main_reserve = Some(parsed);
                }
                "symbol_prefix" => {
                    let parsed = extract_toml_string(val).ok_or_else(|| {
                        format!(
                            "invalid `symbol_prefix` in `{}`: `{val}`",
                            manifest_path.display()
                        )
                    })?;
                    *symbol_prefix = Some(parsed);
                }
                "entry_fn" => {
                    let parsed = extract_toml_string(val).ok_or_else(|| {
                        format!(
                            "invalid `entry_fn` in `{}`: `{val}`",
                            manifest_path.display()
                        )
                    })?;
                    *entry_fn = Some(parsed);
                }
                "startup" => {
                    let parsed = extract_toml_string(val).ok_or_else(|| {
                        format!(
                            "invalid `startup` in `{}`: `{val}` (expected \"default\" or \"none\")",
                            manifest_path.display()
                        )
                    })?;
                    match parsed.as_str() {
                        "none" => *no_startup = Some(true),
                        "default" => *no_startup = Some(false),
                        _ => {
                            return Err(format!(
                                "invalid `startup` in `{}`: `{parsed}` (expected \"default\" or \"none\")",
                                manifest_path.display()
                            ));
                        }
                    }
                }
                _ => {}
            },
        }
    }
    Ok(())
}
