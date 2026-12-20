//! Built-in Z80 assembler with SDASZ80 (`.s`) compatibility and T-state accounting.

mod input;
pub(crate) mod typed;
use crate::lir::{Cond, LirInst};
use input::InputLine;
pub(crate) use input::{
    AssemblyInput, BssInitMode, build_default_startup_stub, build_im2_vector_table,
    initializer_rom, startup_initializer_size, startup_initializer_with_im2,
};

use std::collections::{HashMap, HashSet};

#[derive(Debug, Clone)]
pub struct AsmOutput {
    pub bytes: Vec<u8>,
    pub origin: u16,
    pub symbols: HashMap<String, u16>,
    /// Public labels defined in code/ROM sections (excluding `.equ` constants and
    /// `.area _DATA`/`_BSS` RAM labels) for accurate code-region size attribution (#544).
    pub code_symbols: HashMap<String, u16>,
    pub total_tstates: u32,
    /// `(pc, tstates)` for every assembled instruction in address order.
    pub inst_tstates: Vec<(u16, u8)>,
    /// `(start_pc, pad_bytes)` for every non-zero `.align`/`.bndry` padding emitted in code.
    pub alignment_pads: Vec<(u16, u16)>,
    pub ram_end: u16,
}

#[derive(Debug, Clone)]
pub(crate) enum ParsedLine {
    ExtScope(Option<usize>),
    Globl(Vec<String>),
    Area(bool /* is_data */),
    Org {
        expr: String,
        line_no: usize,
    },
    Equ {
        name: String,
        expr: String,
        line_no: usize,
        is_global: bool,
    },
    Label {
        name: String,
        is_global: bool,
    },
    LocalLabel(String),
    Db {
        items: Vec<String>,
        line_no: usize,
    },
    Dw {
        items: Vec<String>,
        line_no: usize,
    },
    Ds {
        expr: String,
        line_no: usize,
    },
    Align {
        expr: String,
        line_no: usize,
    },
    Inst {
        mnemonic: String,
        operands: Vec<String>,
        line_no: usize,
    },
    TypedInst {
        inst: LirInst,
        line_no: usize,
    },
}

fn private_sym_key(ext_file: usize, name: &str) -> String {
    format!("__aun_ext{ext_file}::{name}")
}

fn ext_root_scope(ext_file: Option<usize>) -> String {
    match ext_file {
        Some(id) => format!("__aun_ext{id}::__root"),
        None => "__root".to_string(),
    }
}

/// Assembles Z80 assembly (standard Zilog or SDASZ80 `.s` syntax) into machine code,
/// with safe intra-function `JP` -> `JR` branch relaxation.
pub fn assemble_z80(src: &str, default_origin: u16) -> Result<AsmOutput, String> {
    assemble_z80_with_ram(src, default_origin, 0xC000)
}

type DeferredEqu = (String, String, String, Option<usize>, u16, usize);

fn resolve_deferred_equs(
    deferred: &mut Vec<DeferredEqu>,
    eval_syms: &mut HashMap<String, i32>,
    fail_on_unresolved: bool,
) -> Result<(), String> {
    let mut pending = std::mem::take(deferred);
    let max_rounds = pending.len().saturating_add(1);
    for _ in 0..max_rounds {
        if pending.is_empty() {
            break;
        }
        let mut next = Vec::new();
        let mut progressed = false;
        for entry in pending {
            let (name, expr, scope, ext_file, cur_pc, line_no) = entry;
            match eval_expr_in(&expr, eval_syms, &scope, ext_file, cur_pc) {
                Ok(v) => {
                    eval_syms.insert(name, v);
                    progressed = true;
                }
                Err(err) => {
                    if fail_on_unresolved && !progressed && next.is_empty() {
                        // Keep collecting so we only fail after a full stuck round
                    }
                    next.push((name, expr, scope, ext_file, cur_pc, line_no));
                    let _ = err;
                }
            }
        }
        pending = next;
        if !progressed {
            break;
        }
    }
    if fail_on_unresolved {
        if let Some((_, expr, scope, ext_file, cur_pc, line_no)) = pending.into_iter().next() {
            eval_expr_in(&expr, eval_syms, &scope, ext_file, cur_pc)
                .map_err(|e| format!("line {line_no}: {e}"))?;
        }
    } else {
        *deferred = pending;
    }
    Ok(())
}

fn eval_ds_count(
    expr: &str,
    eval_syms: &HashMap<String, i32>,
    scope: &str,
    ext_file: Option<usize>,
    cur_pc: u16,
) -> Result<u16, String> {
    let n = eval_expr_in(expr, eval_syms, scope, ext_file, cur_pc)?;
    if n < 0 {
        return Err(format!("negative .ds count `{n}`"));
    }
    u16::try_from(n).map_err(|_| format!(".ds count `{n}` out of range"))
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CodeProfile {
    /// Exact `_CODE` bytes emitted before the first `_CODE` `.align`/`.bndry`
    /// (or total `_CODE` bytes if none).
    pub prefix_bytes: usize,
    /// First `_CODE` `.align`/`.bndry` alignment (> 1), if any.
    pub first_align: Option<usize>,
    /// True if the snippet uses `.org` (not safely relocatable).
    pub has_org: bool,
}

/// Statically measures `_CODE` byte length and leading `.align`/`.bndry`
/// requirement of an assembly snippet starting at `start_pc`.
///
/// Returns `None` if parsing fails or a `.ds`/`.align` count depends on an
/// external symbol that cannot be evaluated locally.
pub fn measure_code_profile(src: &str, start_pc: u16) -> Option<CodeProfile> {
    let lines = parse_lines(src).ok()?;
    let mut pc = start_pc;
    let mut ram_pc = 0u16;
    let mut in_data_area = false;
    let mut eval_syms: HashMap<String, i32> = HashMap::new();
    let mut current_scope = String::new();
    let mut first_align: Option<usize> = None;
    let mut prefix_bytes = 0usize;
    let mut has_org = false;

    for line in &lines {
        match line {
            ParsedLine::ExtScope(_) | ParsedLine::Globl(_) => {}
            ParsedLine::Area(is_data) => {
                in_data_area = *is_data;
            }
            ParsedLine::Org { .. } => {
                has_org = true;
            }
            ParsedLine::Equ { name, expr, .. } => {
                let cur_pc = if in_data_area { ram_pc } else { pc };
                if let Ok(val) = eval_expr_in(expr, &eval_syms, &current_scope, None, cur_pc) {
                    eval_syms.insert(name.clone(), val);
                }
            }
            ParsedLine::Label { name, .. } => {
                current_scope = name.clone();
                let addr = if in_data_area { ram_pc } else { pc };
                eval_syms.insert(name.clone(), addr as i32);
            }
            ParsedLine::LocalLabel(num) => {
                let addr = if in_data_area { ram_pc } else { pc };
                eval_syms.insert(format!("{current_scope}::{num}"), addr as i32);
            }
            ParsedLine::Db { items, .. } => {
                let sz = items.len() as u16;
                if in_data_area {
                    ram_pc = ram_pc.wrapping_add(sz);
                } else {
                    if first_align.is_none() {
                        prefix_bytes += sz as usize;
                    }
                    pc = pc.wrapping_add(sz);
                }
            }
            ParsedLine::Dw { items, .. } => {
                let sz = (items.len() * 2) as u16;
                if in_data_area {
                    ram_pc = ram_pc.wrapping_add(sz);
                } else {
                    if first_align.is_none() {
                        prefix_bytes += sz as usize;
                    }
                    pc = pc.wrapping_add(sz);
                }
            }
            ParsedLine::Ds { expr, .. } => {
                let cur_pc = if in_data_area { ram_pc } else { pc };
                let n = eval_ds_count(expr, &eval_syms, &current_scope, None, cur_pc).ok()?;
                if in_data_area {
                    ram_pc = ram_pc.wrapping_add(n);
                } else {
                    if first_align.is_none() {
                        prefix_bytes += n as usize;
                    }
                    pc = pc.wrapping_add(n);
                }
            }
            ParsedLine::Align { expr, .. } => {
                let cur_pc = if in_data_area { ram_pc } else { pc };
                let align_val =
                    eval_expr_in(expr, &eval_syms, &current_scope, None, cur_pc).ok()?;
                if align_val <= 0 {
                    return None;
                }
                let align = align_val as usize;
                let pad = compute_align_pad(expr, &eval_syms, &current_scope, None, cur_pc).ok()?;
                if in_data_area {
                    ram_pc = ram_pc.wrapping_add(pad);
                } else {
                    if first_align.is_none() && align > 1 {
                        first_align = Some(align);
                    }
                    pc = pc.wrapping_add(pad);
                }
            }
            ParsedLine::TypedInst { inst, .. } => {
                let size = inst.byte_len() as u16;
                if in_data_area {
                    ram_pc = ram_pc.wrapping_add(size)
                } else {
                    if first_align.is_none() {
                        prefix_bytes += usize::from(size)
                    }
                    pc = pc.wrapping_add(size);
                }
            }
            ParsedLine::Inst {
                mnemonic, operands, ..
            } => {
                let (sz, _) = encode_inst(
                    mnemonic,
                    operands,
                    pc,
                    &eval_syms,
                    &current_scope,
                    None,
                    false,
                )
                .ok()?;
                if in_data_area {
                    ram_pc = ram_pc.wrapping_add(sz.len() as u16);
                } else {
                    if first_align.is_none() {
                        prefix_bytes += sz.len();
                    }
                    pc = pc.wrapping_add(sz.len() as u16);
                }
            }
        }
    }

    Some(CodeProfile {
        prefix_bytes,
        first_align,
        has_org,
    })
}

/// Computes the exact `_CODE` PC after assembling `src` starting at `start_pc`.
///
/// `.org` moves the PC of its area, as in the assembler itself, so a startup that places
/// absolute headers or vector tables still has a known end.
///
/// Returns `None` if parsing fails, or a `.org`/`.ds`/`.align` expression cannot be
/// evaluated statically.
pub fn measure_code_advance(src: &str, start_pc: u16) -> Option<u16> {
    let lines = parse_lines(src).ok()?;
    measure_parsed_advance(&lines, start_pc)
}

pub(crate) fn measure_input_advance(input: &AssemblyInput, start_pc: u16) -> Option<u16> {
    measure_parsed_advance(&input.parse().ok()?, start_pc)
}
fn measure_parsed_advance(lines: &[ParsedLine], start_pc: u16) -> Option<u16> {
    let mut pc = start_pc;
    let mut ram_pc = 0u16;
    let mut in_data_area = false;
    let mut eval_syms: HashMap<String, i32> = HashMap::new();
    let mut current_scope = String::new();

    for line in lines {
        match line {
            ParsedLine::ExtScope(_) | ParsedLine::Globl(_) => {}
            ParsedLine::Area(is_data) => {
                in_data_area = *is_data;
            }
            ParsedLine::Org { expr, .. } => {
                let cur_pc = if in_data_area { ram_pc } else { pc };
                let addr =
                    eval_expr_in(expr, &eval_syms, &current_scope, None, cur_pc).ok()? as u16;
                if in_data_area {
                    ram_pc = addr;
                } else {
                    pc = addr;
                }
            }
            ParsedLine::Equ { name, expr, .. } => {
                let cur_pc = if in_data_area { ram_pc } else { pc };
                if let Ok(val) = eval_expr_in(expr, &eval_syms, &current_scope, None, cur_pc) {
                    eval_syms.insert(name.clone(), val);
                }
            }
            ParsedLine::Label { name, .. } => {
                current_scope = name.clone();
                let addr = if in_data_area { ram_pc } else { pc };
                eval_syms.insert(name.clone(), addr as i32);
            }
            ParsedLine::LocalLabel(num) => {
                let addr = if in_data_area { ram_pc } else { pc };
                eval_syms.insert(format!("{current_scope}::{num}"), addr as i32);
            }
            ParsedLine::Db { items, .. } => {
                let sz = items.len() as u16;
                if in_data_area {
                    ram_pc = ram_pc.wrapping_add(sz);
                } else {
                    pc = pc.wrapping_add(sz);
                }
            }
            ParsedLine::Dw { items, .. } => {
                let sz = (items.len() * 2) as u16;
                if in_data_area {
                    ram_pc = ram_pc.wrapping_add(sz);
                } else {
                    pc = pc.wrapping_add(sz);
                }
            }
            ParsedLine::Ds { expr, .. } => {
                let cur_pc = if in_data_area { ram_pc } else { pc };
                let n = eval_ds_count(expr, &eval_syms, &current_scope, None, cur_pc).ok()?;
                if in_data_area {
                    ram_pc = ram_pc.wrapping_add(n);
                } else {
                    pc = pc.wrapping_add(n);
                }
            }
            ParsedLine::Align { expr, .. } => {
                let cur_pc = if in_data_area { ram_pc } else { pc };
                let pad = compute_align_pad(expr, &eval_syms, &current_scope, None, cur_pc).ok()?;
                if in_data_area {
                    ram_pc = ram_pc.wrapping_add(pad);
                } else {
                    pc = pc.wrapping_add(pad);
                }
            }
            ParsedLine::TypedInst { inst, .. } => {
                let size = inst.byte_len() as u16;
                if in_data_area {
                    ram_pc = ram_pc.wrapping_add(size)
                } else {
                    pc = pc.wrapping_add(size)
                }
            }
            ParsedLine::Inst {
                mnemonic, operands, ..
            } => {
                let (sz, _) = encode_inst(
                    mnemonic,
                    operands,
                    pc,
                    &eval_syms,
                    &current_scope,
                    None,
                    false,
                )
                .ok()?;
                if in_data_area {
                    ram_pc = ram_pc.wrapping_add(sz.len() as u16);
                } else {
                    pc = pc.wrapping_add(sz.len() as u16);
                }
            }
        }
    }

    Some(pc)
}

fn compute_align_pad(
    expr: &str,
    eval_syms: &HashMap<String, i32>,
    scope: &str,
    ext_file: Option<usize>,
    cur_pc: u16,
) -> Result<u16, String> {
    let n = eval_expr_in(expr, eval_syms, scope, ext_file, cur_pc)?;
    if n <= 0 {
        return Err(format!("alignment `{n}` must be positive"));
    }
    let align = n as u32;
    let rem = (cur_pc as u32) % align;
    let pad = if rem == 0 { 0 } else { align - rem };
    u16::try_from(pad).map_err(|_| format!("alignment padding `{pad}` out of range"))
}

/// Assembles Z80 assembly (including SDASZ80 `.area _DATA` RAM allocations starting at
/// `initial_ram_pc`) into machine code, returning the ROM binary and final `ram_end`.
pub fn assemble_z80_with_ram(
    src: &str,
    default_origin: u16,
    initial_ram_pc: u16,
) -> Result<AsmOutput, String> {
    let empty = HashSet::new();
    assemble_z80_with_ram_and_externs(src, default_origin, initial_ram_pc, &empty)
}

/// Same as `assemble_z80_with_ram`, additionally allowing un-exported single-colon labels
/// matching `implicit_global_externs` (Aun `extern "asm"` declarations) to remain global
/// when uniquely defined and not shadowed by an explicit `::` / `.globl` export.
pub fn assemble_z80_with_ram_and_externs(
    src: &str,
    default_origin: u16,
    initial_ram_pc: u16,
    implicit_global_externs: &HashSet<String>,
) -> Result<AsmOutput, String> {
    assemble_parsed(
        parse_lines(src)?,
        default_origin,
        initial_ram_pc,
        implicit_global_externs,
    )
}

pub(crate) fn assemble_input(
    input: &AssemblyInput,
    default_origin: u16,
    initial_ram_pc: u16,
    implicit_global_externs: &HashSet<String>,
) -> Result<AsmOutput, String> {
    assemble_parsed(
        input.parse()?,
        default_origin,
        initial_ram_pc,
        implicit_global_externs,
    )
}

fn assemble_parsed(
    mut lines: Vec<ParsedLine>,
    default_origin: u16,
    initial_ram_pc: u16,
    implicit_global_externs: &HashSet<String>,
) -> Result<AsmOutput, String> {
    let mut eval_syms: HashMap<String, i32>;

    // Pre-scan external file `.globl` exports so single-colon `label:` and `NAME = expr`
    // definitions inside external `.s` files stay private unless exported.
    let mut file_globls: HashMap<usize, HashSet<String>> = HashMap::new();
    let mut ext_def_counts: HashMap<String, usize> = HashMap::new();
    {
        let mut scan_ext: Option<usize> = None;
        for item in &lines {
            match item {
                ParsedLine::ExtScope(f) => scan_ext = *f,
                ParsedLine::Globl(syms) => {
                    if let Some(fid) = scan_ext {
                        let entry = file_globls.entry(fid).or_default();
                        for s in syms {
                            entry.insert(s.clone());
                        }
                    }
                }
                ParsedLine::Label { name, .. } | ParsedLine::Equ { name, .. } => {
                    if scan_ext.is_some() {
                        *ext_def_counts.entry(name.clone()).or_default() += 1;
                    }
                }
                _ => {}
            }
        }
    }
    let mut explicit_global_defs: HashSet<String> = HashSet::new();
    {
        let mut scan_ext: Option<usize> = None;
        for item in &lines {
            match item {
                ParsedLine::ExtScope(f) => scan_ext = *f,
                ParsedLine::Label { name, is_global }
                | ParsedLine::Equ {
                    name, is_global, ..
                } => {
                    if let Some(fid) = scan_ext {
                        if *is_global || file_globls.get(&fid).is_some_and(|g| g.contains(name)) {
                            explicit_global_defs.insert(name.clone());
                        }
                    } else {
                        explicit_global_defs.insert(name.clone());
                    }
                }
                _ => {}
            }
        }
    }
    let resolve_def_key = |name: &str, is_global: bool, cur_ext: Option<usize>| -> (String, bool) {
        let Some(fid) = cur_ext else {
            return (name.to_string(), true);
        };
        let is_exported = is_global
            || file_globls.get(&fid).is_some_and(|g| g.contains(name))
            || (implicit_global_externs.contains(name)
                && !explicit_global_defs.contains(name)
                && ext_def_counts.get(name).copied().unwrap_or(0) == 1);
        if is_exported {
            (name.to_string(), true)
        } else {
            (private_sym_key(fid, name), false)
        }
    };

    // Iterative Pass 1 + JP -> JR branch relaxation for intra-function basic-block labels.
    // Never relaxes `jp` targeting external/function symbols (preserves #[dispatch(patchable)] 3-byte `jp` stubs!).
    let mut origin;
    loop {
        eval_syms = HashMap::new();
        let mut user_syms: HashSet<String> = HashSet::new();
        let mut deferred_equs: Vec<(String, String, String, Option<usize>, u16, usize)> =
            Vec::new();
        let mut pc: u16 = default_origin;
        let mut ram_pc: u16 = initial_ram_pc;
        let mut in_data_area = false;
        let mut emitted_any = false;
        origin = default_origin;
        let mut cur_ext_file: Option<usize> = None;
        let mut current_scope = ext_root_scope(None);

        for item in &lines {
            match item {
                ParsedLine::ExtScope(fid) => {
                    cur_ext_file = *fid;
                    current_scope = ext_root_scope(*fid);
                }
                ParsedLine::Globl(_) => {}
                ParsedLine::Area(is_data) => {
                    in_data_area = *is_data;
                }
                ParsedLine::Org { expr, line_no } => {
                    let cur_pc = if in_data_area { ram_pc } else { pc };
                    let addr = eval_expr_in(expr, &eval_syms, &current_scope, cur_ext_file, cur_pc)
                        .map_err(|e| format!("line {line_no}: {e}"))?
                        as u16;
                    if in_data_area {
                        ram_pc = addr;
                    } else {
                        if !emitted_any {
                            origin = addr;
                        }
                        pc = addr;
                    }
                }
                ParsedLine::Equ {
                    name,
                    expr,
                    line_no,
                    is_global,
                } => {
                    let (sym_key, is_pub_sym) = resolve_def_key(name, *is_global, cur_ext_file);
                    if is_pub_sym {
                        user_syms.insert(name.clone());
                    }
                    let cur_pc = if in_data_area { ram_pc } else { pc };
                    match eval_expr_in(expr, &eval_syms, &current_scope, cur_ext_file, cur_pc) {
                        Ok(val) => {
                            eval_syms.insert(sym_key, val);
                        }
                        Err(_) => {
                            deferred_equs.push((
                                sym_key,
                                expr.clone(),
                                current_scope.clone(),
                                cur_ext_file,
                                cur_pc,
                                *line_no,
                            ));
                        }
                    }
                }
                ParsedLine::Label { name, is_global } => {
                    let (sym_key, is_pub_sym) = resolve_def_key(name, *is_global, cur_ext_file);
                    if is_pub_sym {
                        user_syms.insert(name.clone());
                    }
                    current_scope = sym_key.clone();
                    let addr = if in_data_area { ram_pc } else { pc };
                    eval_syms.insert(sym_key, addr as i32);
                }
                ParsedLine::LocalLabel(num) => {
                    let addr = if in_data_area { ram_pc } else { pc };
                    eval_syms.insert(format!("{current_scope}::{num}"), addr as i32);
                }
                ParsedLine::Db { items, .. } => {
                    if in_data_area {
                        ram_pc = ram_pc.wrapping_add(items.len() as u16);
                    } else {
                        if !items.is_empty() {
                            emitted_any = true;
                        }
                        pc = pc.wrapping_add(items.len() as u16);
                    }
                }
                ParsedLine::Dw { items, .. } => {
                    let sz = (items.len() * 2) as u16;
                    if in_data_area {
                        ram_pc = ram_pc.wrapping_add(sz);
                    } else {
                        if sz > 0 {
                            emitted_any = true;
                        }
                        pc = pc.wrapping_add(sz);
                    }
                }
                ParsedLine::Ds { expr, line_no } => {
                    let cur_pc = if in_data_area { ram_pc } else { pc };
                    let n = eval_ds_count(expr, &eval_syms, &current_scope, cur_ext_file, cur_pc)
                        .map_err(|e| format!("line {line_no}: {e}"))?;
                    if in_data_area {
                        ram_pc = ram_pc.wrapping_add(n);
                    } else {
                        if n > 0 {
                            emitted_any = true;
                        }
                        pc = pc.wrapping_add(n);
                    }
                }
                ParsedLine::Align { expr, line_no } => {
                    let cur_pc = if in_data_area { ram_pc } else { pc };
                    let pad =
                        compute_align_pad(expr, &eval_syms, &current_scope, cur_ext_file, cur_pc)
                            .map_err(|e| format!("line {line_no}: {e}"))?;
                    if in_data_area {
                        ram_pc = ram_pc.wrapping_add(pad);
                    } else {
                        if pad > 0 {
                            emitted_any = true;
                        }
                        pc = pc.wrapping_add(pad);
                    }
                }
                ParsedLine::TypedInst { inst, .. } => {
                    let size = inst.byte_len() as u16;
                    if in_data_area {
                        ram_pc = ram_pc.wrapping_add(size)
                    } else {
                        emitted_any = true;
                        pc = pc.wrapping_add(size)
                    }
                }
                ParsedLine::Inst {
                    mnemonic,
                    operands,
                    line_no,
                } => {
                    let (sz, _) = encode_inst(
                        mnemonic,
                        operands,
                        pc,
                        &eval_syms,
                        &current_scope,
                        cur_ext_file,
                        false,
                    )
                    .map_err(|e| format!("line {line_no}: {e}"))?;
                    if in_data_area {
                        ram_pc = ram_pc.wrapping_add(sz.len() as u16);
                    } else {
                        emitted_any = true;
                        pc = pc.wrapping_add(sz.len() as u16);
                    }
                }
            }
        }

        resolve_deferred_equs(&mut deferred_equs, &mut eval_syms, false)?;

        // Synthesize SDASZ80-compatible RAM/INITIALIZER/BSS bounds symbols when not explicitly defined by user `.s`
        let ram_start = eval_syms
            .get("__aun_ram")
            .map(|&v| v as u16)
            .unwrap_or(initial_ram_pc);
        let init_ram_end = eval_syms
            .get("__aun_init_ram_end")
            .map(|&v| (v as u16).max(ram_start))
            .unwrap_or(ram_start);
        let init_len = init_ram_end.saturating_sub(ram_start);
        let init_rom_addr = eval_syms.get("__aun_init_rom").copied().unwrap_or(0);
        let ram_end = ram_pc;
        let ram_size = ram_end.saturating_sub(ram_start);
        let data_size = ram_end.saturating_sub(init_ram_end);
        for (sym, val) in [
            ("__aun_ram_end", ram_end as i32),
            ("__aun_ram_size", ram_size as i32),
            ("s__INITIALIZED", ram_start as i32),
            ("s__INITIALIZER", init_rom_addr),
            ("l__INITIALIZER", init_len as i32),
            ("s__DATA", init_ram_end as i32),
            ("l__DATA", data_size as i32),
            ("s__BSS", init_ram_end as i32),
            ("l__BSS", data_size as i32),
        ] {
            if !user_syms.contains(sym) {
                eval_syms.entry(sym.to_string()).or_insert(val);
            }
        }

        resolve_deferred_equs(&mut deferred_equs, &mut eval_syms, true)?;

        // Try relaxing eligible `jp [nz|z|nc|c,] <bb_label>` -> `jr`
        let mut relaxed_any = false;
        let mut pc2: u16 = origin;
        let mut ram_pc2: u16 = initial_ram_pc;
        let mut in_data2 = false;
        let mut cur_ext2: Option<usize> = None;
        let mut scope2 = ext_root_scope(None);
        for item in &mut lines {
            match item {
                ParsedLine::ExtScope(fid) => {
                    cur_ext2 = *fid;
                    scope2 = ext_root_scope(*fid);
                }
                ParsedLine::Globl(_) => {}
                ParsedLine::Area(is_data) => in_data2 = *is_data,
                ParsedLine::Org { expr, .. } => {
                    let cur_pc = if in_data2 { ram_pc2 } else { pc2 };
                    let addr = eval_expr_in(expr, &eval_syms, &scope2, cur_ext2, cur_pc)? as u16;
                    if in_data2 {
                        ram_pc2 = addr;
                    } else {
                        pc2 = addr;
                    }
                }
                ParsedLine::Equ { .. } => {}
                ParsedLine::Label { name, is_global } => {
                    let (sym_key, _) = resolve_def_key(name, *is_global, cur_ext2);
                    scope2 = sym_key;
                }
                ParsedLine::LocalLabel(_) => {}
                ParsedLine::Db { items, .. } => {
                    if in_data2 {
                        ram_pc2 = ram_pc2.wrapping_add(items.len() as u16);
                    } else {
                        pc2 = pc2.wrapping_add(items.len() as u16);
                    }
                }
                ParsedLine::Dw { items, .. } => {
                    let sz = (items.len() * 2) as u16;
                    if in_data2 {
                        ram_pc2 = ram_pc2.wrapping_add(sz);
                    } else {
                        pc2 = pc2.wrapping_add(sz);
                    }
                }
                ParsedLine::Ds { expr, .. } => {
                    let cur_pc = if in_data2 { ram_pc2 } else { pc2 };
                    let n = eval_ds_count(expr, &eval_syms, &scope2, cur_ext2, cur_pc)?;
                    if in_data2 {
                        ram_pc2 = ram_pc2.wrapping_add(n);
                    } else {
                        pc2 = pc2.wrapping_add(n);
                    }
                }
                ParsedLine::Align { expr, .. } => {
                    let cur_pc = if in_data2 { ram_pc2 } else { pc2 };
                    let pad = compute_align_pad(expr, &eval_syms, &scope2, cur_ext2, cur_pc)?;
                    if in_data2 {
                        ram_pc2 = ram_pc2.wrapping_add(pad);
                    } else {
                        pc2 = pc2.wrapping_add(pad);
                    }
                }
                ParsedLine::TypedInst { inst, .. } => {
                    let old_len = inst.byte_len() as u16;
                    if !in_data2
                        && let LirInst::Jp { cond, target } = inst
                        && matches!(cond, None | Some(Cond::NZ | Cond::Z | Cond::NC | Cond::C))
                        && !scope2.contains("_disp_")
                        && !scope2.starts_with("ovl_")
                        && target.rsplit_once("_bb").is_some_and(|(_, d)| {
                            !d.is_empty() && d.bytes().all(|b| b.is_ascii_digit())
                        })
                        && let Some(&addr) = eval_syms.get(target)
                    {
                        let rel = addr - (i32::from(pc2) + 2);
                        if (-120..=120).contains(&rel) {
                            *inst = LirInst::Jr {
                                cond: *cond,
                                target: target.clone(),
                            };
                            relaxed_any = true;
                        }
                    }
                    if in_data2 {
                        ram_pc2 = ram_pc2.wrapping_add(old_len)
                    } else {
                        pc2 = pc2.wrapping_add(old_len)
                    }
                }
                ParsedLine::Inst {
                    mnemonic, operands, ..
                } => {
                    let old_len = encode_inst(
                        mnemonic, operands, pc2, &eval_syms, &scope2, cur_ext2, false,
                    )
                    .map(|(b, _)| b.len() as u16)
                    .unwrap_or(0);
                    if !in_data2 && mnemonic == "jp" {
                        let target_opt =
                            if operands.len() == 1 && !operands[0].eq_ignore_ascii_case("(hl)") {
                                Some(operands[0].as_str())
                            } else if operands.len() == 2
                                && matches!(
                                    operands[0].to_ascii_lowercase().as_str(),
                                    "nz" | "z" | "nc" | "c"
                                )
                            {
                                Some(operands[1].as_str())
                            } else {
                                None
                            };
                        if let Some(target) = target_opt
                            && !scope2.contains("_disp_")
                            && !scope2.starts_with("ovl_")
                            && target.rsplit_once("_bb").is_some_and(|(_, d)| {
                                !d.is_empty() && d.bytes().all(|b| b.is_ascii_digit())
                            })
                            && let Some(&taddr) = eval_syms.get(target)
                        {
                            let rel = taddr - (pc2 as i32 + 2);
                            if (-120..=120).contains(&rel) {
                                *mnemonic = "jr".to_string();
                                relaxed_any = true;
                            }
                        }
                    }
                    if in_data2 {
                        ram_pc2 = ram_pc2.wrapping_add(old_len);
                    } else {
                        pc2 = pc2.wrapping_add(old_len);
                    }
                }
            }
        }
        if !relaxed_any {
            break;
        }
    }

    // Pass 2: emit bytes and count T-states
    let mut bytes = Vec::new();
    let mut code_symbols: HashMap<String, u16> = HashMap::new();
    let mut total_tstates = 0u32;
    let mut inst_tstates = Vec::new();
    let mut alignment_pads = Vec::new();
    let mut pc = origin;
    let mut ram_pc = initial_ram_pc;
    let mut in_data_area = false;
    let mut cur_ext_file: Option<usize> = None;
    let mut current_scope = ext_root_scope(None);

    for item in &lines {
        match item {
            ParsedLine::ExtScope(fid) => {
                cur_ext_file = *fid;
                current_scope = ext_root_scope(*fid);
            }
            ParsedLine::Globl(_) => {}
            ParsedLine::Area(is_data) => in_data_area = *is_data,
            ParsedLine::Org { expr, line_no } => {
                let cur_pc = if in_data_area { ram_pc } else { pc };
                let addr = eval_expr_in(expr, &eval_syms, &current_scope, cur_ext_file, cur_pc)
                    .map_err(|e| format!("line {line_no}: {e}"))? as u16;
                if in_data_area {
                    ram_pc = addr;
                } else {
                    if addr > pc && !bytes.is_empty() {
                        bytes.resize(bytes.len() + (addr - pc) as usize, 0);
                    }
                    pc = addr;
                }
            }
            ParsedLine::Equ { .. } => {}
            ParsedLine::Label { name, is_global } => {
                let (sym_key, _) = resolve_def_key(name, *is_global, cur_ext_file);
                if !in_data_area && !sym_key.starts_with("__aun_ext") {
                    code_symbols.insert(sym_key.clone(), pc);
                }
                current_scope = sym_key;
            }
            ParsedLine::LocalLabel(_) => {}
            ParsedLine::Db { items, line_no } => {
                if in_data_area {
                    ram_pc = ram_pc.wrapping_add(items.len() as u16);
                } else {
                    for expr in items {
                        let v = eval_expr_in(expr, &eval_syms, &current_scope, cur_ext_file, pc)
                            .map_err(|e| format!("line {line_no}: {e}"))?;
                        bytes.push((v & 0xFF) as u8);
                        pc = pc.wrapping_add(1);
                    }
                }
            }
            ParsedLine::Dw { items, line_no } => {
                if in_data_area {
                    ram_pc = ram_pc.wrapping_add((items.len() * 2) as u16);
                } else {
                    for expr in items {
                        let v = eval_expr_in(expr, &eval_syms, &current_scope, cur_ext_file, pc)
                            .map_err(|e| format!("line {line_no}: {e}"))?
                            as u16;
                        bytes.extend_from_slice(&v.to_le_bytes());
                        pc = pc.wrapping_add(2);
                    }
                }
            }
            ParsedLine::Ds { expr, line_no } => {
                let cur_pc = if in_data_area { ram_pc } else { pc };
                let n = eval_ds_count(expr, &eval_syms, &current_scope, cur_ext_file, cur_pc)
                    .map_err(|e| format!("line {line_no}: {e}"))?;
                if in_data_area {
                    ram_pc = ram_pc.wrapping_add(n);
                } else {
                    bytes.resize(bytes.len() + n as usize, 0);
                    pc = pc.wrapping_add(n);
                }
            }
            ParsedLine::Align { expr, line_no } => {
                let cur_pc = if in_data_area { ram_pc } else { pc };
                let pad = compute_align_pad(expr, &eval_syms, &current_scope, cur_ext_file, cur_pc)
                    .map_err(|e| format!("line {line_no}: {e}"))?;
                if in_data_area {
                    ram_pc = ram_pc.wrapping_add(pad);
                } else {
                    if pad > 0 {
                        alignment_pads.push((pc, pad));
                    }
                    bytes.resize(bytes.len() + pad as usize, 0);
                    pc = pc.wrapping_add(pad);
                }
            }
            ParsedLine::TypedInst { inst, line_no } => {
                let (enc, ts) =
                    typed::encode_lir(inst, pc, &eval_syms, &current_scope, cur_ext_file, true)
                        .map_err(|e| format!("line {line_no}: {e}"))?;
                if in_data_area {
                    ram_pc = ram_pc.wrapping_add(enc.len() as u16)
                } else {
                    inst_tstates.push((pc, ts));
                    pc = pc.wrapping_add(enc.len() as u16);
                    total_tstates += u32::from(ts);
                    bytes.extend(enc);
                }
            }
            ParsedLine::Inst {
                mnemonic,
                operands,
                line_no,
            } => {
                let (enc, ts) = encode_inst(
                    mnemonic,
                    operands,
                    pc,
                    &eval_syms,
                    &current_scope,
                    cur_ext_file,
                    true,
                )
                .map_err(|e| format!("line {line_no}: {e}"))?;
                if in_data_area {
                    ram_pc = ram_pc.wrapping_add(enc.len() as u16);
                } else {
                    inst_tstates.push((pc, ts));
                    pc = pc.wrapping_add(enc.len() as u16);
                    total_tstates += ts as u32;
                    bytes.extend_from_slice(&enc);
                }
            }
        }
    }

    let symbols: HashMap<String, u16> = eval_syms
        .into_iter()
        .filter(|(k, _)| !k.starts_with("__aun_ext"))
        .map(|(k, v)| (k, v as u16))
        .collect();

    Ok(AsmOutput {
        bytes,
        origin,
        symbols,
        code_symbols,
        total_tstates,
        inst_tstates,
        alignment_pads,
        ram_end: ram_pc,
    })
}

fn strip_asm_comment(raw: &str) -> &str {
    let bytes = raw.as_bytes();
    let mut in_quotes = false;
    let mut escaped = false;
    let mut i = 0;
    while i < bytes.len() {
        let b = bytes[i];
        if escaped {
            escaped = false;
            i += 1;
            continue;
        }
        if in_quotes {
            if b == b'\\' {
                escaped = true;
            } else if b == b'"' {
                in_quotes = false;
            }
            i += 1;
            continue;
        }
        match b {
            b'"' => in_quotes = true,
            b'\'' => {
                let prev_is_ident =
                    i > 0 && (bytes[i - 1].is_ascii_alphanumeric() || bytes[i - 1] == b'_');
                if !prev_is_ident {
                    let mut j = i + 1;
                    let mut esc = false;
                    while j < bytes.len() {
                        if esc {
                            esc = false;
                        } else if bytes[j] == b'\\' {
                            esc = true;
                        } else if bytes[j] == b'\'' {
                            i = j;
                            break;
                        }
                        j += 1;
                    }
                }
            }
            b';' => return raw[..i].trim(),
            _ => {}
        }
        i += 1;
    }
    raw.trim()
}

fn parse_ascii_bytes(tail: &str, nul_term: bool) -> Result<Vec<String>, String> {
    let t = tail.trim();
    let Some(rest) = t.strip_prefix('"') else {
        return Err(format!("expected quoted string literal, found `{tail}`"));
    };
    let mut bytes = Vec::new();
    let mut chars = rest.chars();
    let mut closed = false;
    while let Some(c) = chars.next() {
        match c {
            '"' => {
                closed = true;
                break;
            }
            '\\' => {
                let Some(esc) = chars.next() else {
                    return Err("unterminated escape in string literal".to_string());
                };
                let b = match esc {
                    'n' => b'\n',
                    'r' => b'\r',
                    't' => b'\t',
                    '0' => 0,
                    '\\' => b'\\',
                    '"' => b'"',
                    '\'' => b'\'',
                    other => other as u8,
                };
                bytes.push(b.to_string());
            }
            other => {
                let mut buf = [0u8; 4];
                for &b in other.encode_utf8(&mut buf).as_bytes() {
                    bytes.push(b.to_string());
                }
            }
        }
    }
    if !closed {
        return Err("unterminated string literal".to_string());
    }
    if nul_term {
        bytes.push("0".to_string());
    }
    Ok(bytes)
}

pub(crate) fn parse_lines(src: &str) -> Result<Vec<ParsedLine>, String> {
    parse_inputs(
        src.lines()
            .enumerate()
            .map(|(i, s)| (i + 1, InputLine::Text(s.into()))),
    )
}

fn parse_inputs(
    inputs: impl IntoIterator<Item = (usize, InputLine)>,
) -> Result<Vec<ParsedLine>, String> {
    let mut out = Vec::new();
    let mut defined_syms: HashSet<String> = HashSet::new();
    let mut file_defined_syms: HashMap<usize, HashSet<String>> = HashMap::new();
    let mut cur_ext_file: Option<usize> = None;
    let mut cond_stack: Vec<(bool /* active */, bool /* parent_active */)> = Vec::new();

    for (line_no, input) in inputs {
        let raw_line = match input {
            InputLine::Parsed(line) => {
                if cond_stack.last().is_some_and(|&(active, _)| !active) {
                    continue;
                }
                if let ParsedLine::Label { name, .. } | ParsedLine::Equ { name, .. } = &line {
                    defined_syms.insert(name.clone());
                }
                out.push(line);
                continue;
            }
            InputLine::Text(text) => text,
        };
        let raw_line = raw_line.as_str();
        let raw_trimmed = raw_line.trim();
        if let Some(rest) = raw_trimmed.strip_prefix("; @aun:ext_begin ") {
            if let Ok(fid) = rest.trim().parse::<usize>() {
                cur_ext_file = Some(fid);
                out.push(ParsedLine::ExtScope(Some(fid)));
                continue;
            }
        } else if raw_trimmed == "; @aun:ext_end" {
            cur_ext_file = None;
            out.push(ParsedLine::ExtScope(None));
            continue;
        }
        let line = strip_asm_comment(raw_line);
        if line.is_empty() {
            continue;
        }

        let cur_active = cond_stack.last().map(|&(a, _)| a).unwrap_or(true);
        {
            let mut parts = line.splitn(2, |c: char| c.is_whitespace());
            let head = parts.next().unwrap();
            let tail = parts.next().unwrap_or("").trim();
            let is_def = |sym: &str| -> bool {
                !sym.is_empty()
                    && (defined_syms.contains(sym)
                        || cur_ext_file.is_some_and(|fid| {
                            file_defined_syms.get(&fid).is_some_and(|s| s.contains(sym))
                        }))
            };
            match head.to_ascii_lowercase().as_str() {
                ".ifdef" => {
                    let sym = tail.split_whitespace().next().unwrap_or("");
                    let cond = is_def(sym);
                    cond_stack.push((cur_active && cond, cur_active));
                    continue;
                }
                ".ifndef" => {
                    let sym = tail.split_whitespace().next().unwrap_or("");
                    let cond = !sym.is_empty() && !is_def(sym);
                    cond_stack.push((cur_active && cond, cur_active));
                    continue;
                }
                ".else" => {
                    let Some((active, parent_active)) = cond_stack.last_mut() else {
                        return Err(format!("line {line_no}: unmatched `.else`"));
                    };
                    *active = *parent_active && !*active;
                    continue;
                }
                ".endif" => {
                    if cond_stack.pop().is_none() {
                        return Err(format!("line {line_no}: unmatched `.endif`"));
                    }
                    continue;
                }
                _ => {}
            }
        }
        if !cur_active {
            continue;
        }

        // Handle `NAME == expr` (global), `NAME = expr` (file-local in external `.s`), or `NAME .equ expr` / `NAME equ expr`
        if let Some((lhs, rhs)) = line.split_once("==")
            && !lhs.trim().is_empty()
            && !lhs.trim().contains(' ')
            && !lhs.trim().starts_with('.')
            && !lhs.trim().contains('=')
            && !rhs.trim().is_empty()
        {
            let name = lhs.trim().to_string();
            defined_syms.insert(name.clone());
            out.push(ParsedLine::Equ {
                name,
                expr: rhs.trim().to_string(),
                line_no,
                is_global: true,
            });
            continue;
        }
        if let Some((lhs, rhs)) = line.split_once('=')
            && !lhs.trim().contains(' ')
            && !lhs.trim().starts_with('.')
            && !rhs.trim().is_empty()
        {
            let name = lhs.trim().to_string();
            let is_global = cur_ext_file.is_none();
            if is_global {
                defined_syms.insert(name.clone());
            } else if let Some(fid) = cur_ext_file {
                file_defined_syms
                    .entry(fid)
                    .or_default()
                    .insert(name.clone());
            }
            out.push(ParsedLine::Equ {
                name,
                expr: rhs.trim().to_string(),
                line_no,
                is_global,
            });
            continue;
        }
        {
            let mut p1 = line.splitn(2, |c: char| c.is_whitespace());
            let first = p1.next().unwrap_or("");
            let after_first = p1.next().unwrap_or("").trim_start();
            let mut p2 = after_first.splitn(2, |c: char| c.is_whitespace());
            let second = p2.next().unwrap_or("");
            let rhs = p2.next().unwrap_or("").trim();
            if !first.is_empty()
                && !first.starts_with('.')
                && (second.eq_ignore_ascii_case(".equ") || second.eq_ignore_ascii_case("equ"))
                && !rhs.is_empty()
            {
                let name = first.to_string();
                let is_global = cur_ext_file.is_none();
                if is_global {
                    defined_syms.insert(name.clone());
                } else if let Some(fid) = cur_ext_file {
                    file_defined_syms
                        .entry(fid)
                        .or_default()
                        .insert(name.clone());
                }
                out.push(ParsedLine::Equ {
                    name,
                    expr: rhs.to_string(),
                    line_no,
                    is_global,
                });
                continue;
            }
        }

        // Handle label prefix `foo:`, `foo::`, or `1$:`
        let mut rest = line;
        while let Some(colon) = rest.find(':') {
            let before = rest[..colon].trim();
            if before.is_empty()
                || before.contains(' ')
                || before.contains(',')
                || before.contains('"')
                || before.starts_with('.')
            {
                break;
            }
            let after_colon = &rest[colon + 1..];
            let is_double_colon = after_colon.starts_with(':');
            if before.ends_with('$') {
                out.push(ParsedLine::LocalLabel(before.to_string()));
            } else {
                out.push(ParsedLine::Label {
                    name: before.to_string(),
                    is_global: is_double_colon || cur_ext_file.is_none(),
                });
            }
            rest = after_colon.trim_start_matches(':').trim();
        }
        if rest.is_empty() {
            continue;
        }

        let mut parts = rest.splitn(2, |c: char| c.is_whitespace());
        let head = parts.next().unwrap();
        let tail = parts.next().unwrap_or("").trim();
        let head_lower = head.to_ascii_lowercase();

        match head_lower.as_str() {
            ".area" => {
                let area_name = tail
                    .split(|c: char| c.is_whitespace() || c == '(')
                    .next()
                    .unwrap_or("")
                    .to_ascii_lowercase();
                let is_data = matches!(
                    area_name.as_str(),
                    "_data" | "_bss" | "_initialized" | "_dabs"
                );
                out.push(ParsedLine::Area(is_data));
            }
            ".globl" => {
                let syms: Vec<String> = tail
                    .split([',', ' ', '\t'])
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(str::to_string)
                    .collect();
                if !syms.is_empty() {
                    out.push(ParsedLine::Globl(syms));
                }
            }
            ".module" | ".local" | ".optsdcc" => {
                // Recognized SDASZ80 metadata directives (handled at link layer)
            }
            ".org" | "org" => {
                if tail.is_empty() {
                    return Err(format!("line {line_no}: missing .org address"));
                }
                out.push(ParsedLine::Org {
                    expr: tail.to_string(),
                    line_no,
                });
            }
            ".db" | ".byte" | "db" | "defb" => {
                let items = split_operands(tail);
                out.push(ParsedLine::Db { items, line_no });
            }
            ".ascii" => {
                let items =
                    parse_ascii_bytes(tail, false).map_err(|e| format!("line {line_no}: {e}"))?;
                out.push(ParsedLine::Db { items, line_no });
            }
            ".asciz" | ".ascis" => {
                let items =
                    parse_ascii_bytes(tail, true).map_err(|e| format!("line {line_no}: {e}"))?;
                out.push(ParsedLine::Db { items, line_no });
            }
            ".dw" | ".word" | "dw" | "defw" => {
                let items = split_operands(tail);
                out.push(ParsedLine::Dw { items, line_no });
            }
            ".ds" | ".blkb" | "ds" => {
                if tail.is_empty() {
                    return Err(format!("line {line_no}: missing .ds count"));
                }
                out.push(ParsedLine::Ds {
                    expr: tail.to_string(),
                    line_no,
                });
            }
            ".align" | ".bndry" => {
                if tail.is_empty() {
                    return Err(format!("line {line_no}: missing {head} boundary"));
                }
                out.push(ParsedLine::Align {
                    expr: tail.to_string(),
                    line_no,
                });
            }
            _ => {
                let operands = if tail.is_empty() {
                    Vec::new()
                } else {
                    split_operands(tail)
                };
                out.push(ParsedLine::Inst {
                    mnemonic: head_lower,
                    operands,
                    line_no,
                });
            }
        }
    }
    if !cond_stack.is_empty() {
        return Err("unclosed `.ifdef`/`.ifndef` conditional block".to_string());
    }
    Ok(out)
}

fn split_operands(s: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut paren_depth = 0usize;
    let mut in_double_quote = false;
    let mut escaped = false;
    let chars: Vec<char> = s.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        let ch = chars[i];
        if escaped {
            cur.push(ch);
            escaped = false;
            i += 1;
            continue;
        }
        if in_double_quote {
            cur.push(ch);
            if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                in_double_quote = false;
            }
            i += 1;
            continue;
        }
        match ch {
            '"' => {
                in_double_quote = true;
                cur.push(ch);
            }
            '\'' => {
                let prev_is_ident =
                    i > 0 && (chars[i - 1].is_ascii_alphanumeric() || chars[i - 1] == '_');
                if !prev_is_ident {
                    let mut j = i + 1;
                    let mut esc = false;
                    let mut found_close = None;
                    while j < chars.len() {
                        if esc {
                            esc = false;
                        } else if chars[j] == '\\' {
                            esc = true;
                        } else if chars[j] == '\'' {
                            found_close = Some(j);
                            break;
                        }
                        j += 1;
                    }
                    if let Some(end) = found_close {
                        for &c in &chars[i..=end] {
                            cur.push(c);
                        }
                        i = end + 1;
                        continue;
                    }
                }
                cur.push(ch);
            }
            '(' => {
                paren_depth += 1;
                cur.push(ch);
            }
            ')' => {
                paren_depth = paren_depth.saturating_sub(1);
                cur.push(ch);
            }
            ',' if paren_depth == 0 => {
                out.push(cur.trim().to_string());
                cur.clear();
            }
            _ => cur.push(ch),
        }
        i += 1;
    }
    if !cur.trim().is_empty() {
        out.push(cur.trim().to_string());
    }
    out
}

pub(crate) fn parse_const_num(s: &str) -> Option<i32> {
    let s = s.trim().trim_start_matches('#');
    if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
        i32::from_str_radix(hex, 16).ok()
    } else if let Some(hex) = s.strip_prefix('$') {
        i32::from_str_radix(hex, 16).ok()
    } else if let Some(bin) = s.strip_prefix("0b").or_else(|| s.strip_prefix("0B")) {
        i32::from_str_radix(bin, 2).ok()
    } else {
        s.parse::<i32>().ok()
    }
}

struct ExprParser<'a> {
    src: &'a str,
    bytes: &'a [u8],
    pos: usize,
    symbols: &'a HashMap<String, i32>,
    scope: &'a str,
    ext_file: Option<usize>,
    pc: u16,
}

impl<'a> ExprParser<'a> {
    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_whitespace() {
            self.pos += 1;
        }
    }

    fn peek(&mut self) -> Option<u8> {
        self.skip_ws();
        self.bytes.get(self.pos).copied()
    }

    fn eat_str(&mut self, tok: &str) -> bool {
        self.skip_ws();
        if self.src[self.pos..].starts_with(tok) {
            self.pos += tok.len();
            true
        } else {
            false
        }
    }

    fn parse_expr(&mut self) -> Result<i32, String> {
        self.parse_bitor()
    }

    fn parse_bitor(&mut self) -> Result<i32, String> {
        let mut lhs = self.parse_bitxor()?;
        while self.eat_str("|") {
            let rhs = self.parse_bitxor()?;
            lhs |= rhs;
        }
        Ok(lhs)
    }

    fn parse_bitxor(&mut self) -> Result<i32, String> {
        let mut lhs = self.parse_bitand()?;
        while self.eat_str("^") {
            let rhs = self.parse_bitand()?;
            lhs ^= rhs;
        }
        Ok(lhs)
    }

    fn parse_bitand(&mut self) -> Result<i32, String> {
        let mut lhs = self.parse_shift()?;
        while self.eat_str("&") {
            let rhs = self.parse_shift()?;
            lhs &= rhs;
        }
        Ok(lhs)
    }

    fn parse_shift(&mut self) -> Result<i32, String> {
        let mut lhs = self.parse_add()?;
        loop {
            if self.eat_str("<<") {
                let rhs = self.parse_add()?;
                if rhs < 0 {
                    return Err(format!("negative shift count `{rhs}`"));
                }
                lhs = if rhs >= 32 {
                    0
                } else {
                    lhs.wrapping_shl(rhs as u32)
                };
            } else if self.eat_str(">>") {
                let rhs = self.parse_add()?;
                if rhs < 0 {
                    return Err(format!("negative shift count `{rhs}`"));
                }
                lhs = if rhs >= 32 {
                    if lhs < 0 { -1 } else { 0 }
                } else {
                    lhs.wrapping_shr(rhs as u32)
                };
            } else {
                break;
            }
        }
        Ok(lhs)
    }

    fn parse_add(&mut self) -> Result<i32, String> {
        let mut lhs = self.parse_mul()?;
        loop {
            if self.eat_str("+") {
                let rhs = self.parse_mul()?;
                lhs = lhs.wrapping_add(rhs);
            } else if self.eat_str("-") {
                let rhs = self.parse_mul()?;
                lhs = lhs.wrapping_sub(rhs);
            } else {
                break;
            }
        }
        Ok(lhs)
    }

    fn parse_mul(&mut self) -> Result<i32, String> {
        let mut lhs = self.parse_unary()?;
        loop {
            if self.eat_str("*") {
                let rhs = self.parse_unary()?;
                lhs = lhs.wrapping_mul(rhs);
            } else if self.eat_str("/") {
                let rhs = self.parse_unary()?;
                if rhs == 0 {
                    return Err("division by zero in expression".to_string());
                }
                lhs = lhs.wrapping_div(rhs);
            } else if self.eat_str("%") {
                let rhs = self.parse_unary()?;
                if rhs == 0 {
                    return Err("modulo by zero in expression".to_string());
                }
                lhs = lhs.wrapping_rem(rhs);
            } else {
                break;
            }
        }
        Ok(lhs)
    }

    fn parse_unary(&mut self) -> Result<i32, String> {
        self.skip_ws();
        if self.src[self.pos..].starts_with("<<") || self.src[self.pos..].starts_with(">>") {
            return self.parse_primary();
        }
        match self.peek() {
            Some(b'-') => {
                self.pos += 1;
                Ok(self.parse_unary()?.wrapping_neg())
            }
            Some(b'+') => {
                self.pos += 1;
                self.parse_unary()
            }
            Some(b'~') => {
                self.pos += 1;
                Ok(!self.parse_unary()?)
            }
            Some(b'<') => {
                self.pos += 1;
                Ok(self.parse_unary()? & 0xFF)
            }
            Some(b'>') => {
                self.pos += 1;
                Ok((self.parse_unary()? >> 8) & 0xFF)
            }
            _ => self.parse_primary(),
        }
    }

    fn parse_primary(&mut self) -> Result<i32, String> {
        let Some(b) = self.peek() else {
            return Err(format!("unexpected end of expression `{}`", self.src));
        };
        match b {
            b'(' => {
                self.pos += 1;
                let v = self.parse_expr()?;
                if !self.eat_str(")") {
                    return Err(format!("unclosed `(` in expression `{}`", self.src));
                }
                Ok(v)
            }
            b'\'' => self.parse_char_literal(),
            b'$' => {
                self.pos += 1;
                let start = self.pos;
                while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_hexdigit() {
                    self.pos += 1;
                }
                if self.pos == start {
                    return Err(format!("invalid `$` hex literal in `{}`", self.src));
                }
                parse_radix_i32(&self.src[start..self.pos], 16)
            }
            b'.' => {
                let next_is_ident = self
                    .bytes
                    .get(self.pos + 1)
                    .is_some_and(|c| c.is_ascii_alphanumeric() || *c == b'_' || *c == b'$');
                if next_is_ident {
                    return Err(format!(
                        "unexpected `.` prefix in expression `{}`",
                        &self.src[self.pos..]
                    ));
                }
                self.pos += 1;
                Ok(self.pc as i32)
            }
            b'0'..=b'9' => {
                let start = self.pos;
                while self.pos < self.bytes.len()
                    && (self.bytes[self.pos].is_ascii_alphanumeric()
                        || self.bytes[self.pos] == b'_'
                        || self.bytes[self.pos] == b'$')
                {
                    self.pos += 1;
                }
                let tok = &self.src[start..self.pos];
                if tok.ends_with('$') {
                    let key = format!("{}::{tok}", self.scope);
                    return self
                        .symbols
                        .get(&key)
                        .copied()
                        .ok_or_else(|| format!("undefined local label `{tok}`"));
                }
                parse_number_token(tok)
            }
            c if c.is_ascii_alphabetic() || c == b'_' => {
                let start = self.pos;
                while self.pos < self.bytes.len()
                    && (self.bytes[self.pos].is_ascii_alphanumeric()
                        || self.bytes[self.pos] == b'_'
                        || self.bytes[self.pos] == b'$')
                {
                    self.pos += 1;
                }
                let ident = &self.src[start..self.pos];
                if let Some(fid) = self.ext_file
                    && let Some(&val) = self.symbols.get(&private_sym_key(fid, ident))
                {
                    return Ok(val);
                }
                self.symbols
                    .get(ident)
                    .copied()
                    .ok_or_else(|| format!("undefined symbol `{ident}`"))
            }
            _ => Err(format!(
                "unexpected token `{}` in expression `{}`",
                &self.src[self.pos..],
                self.src
            )),
        }
    }

    fn parse_char_literal(&mut self) -> Result<i32, String> {
        self.pos += 1; // skip opening `'`
        let rest = &self.src[self.pos..];
        let mut chars = rest.char_indices();
        let Some((_, ch)) = chars.next() else {
            return Err(format!("unterminated character literal in `{}`", self.src));
        };
        let val = if ch == '\\' {
            let Some((_, esc)) = chars.next() else {
                return Err(format!("unterminated character escape in `{}`", self.src));
            };
            match esc {
                'n' => b'\n' as i32,
                'r' => b'\r' as i32,
                't' => b'\t' as i32,
                '0' => 0,
                '\\' => b'\\' as i32,
                '\'' => b'\'' as i32,
                '"' => b'"' as i32,
                other => other as i32,
            }
        } else {
            ch as i32
        };
        let Some((close_off, '\'')) = chars.next() else {
            return Err(format!("unterminated character literal in `{}`", self.src));
        };
        self.pos += close_off + 1;
        Ok(val)
    }
}

fn parse_radix_i32(digits: &str, radix: u32) -> Result<i32, String> {
    if digits.is_empty() {
        return Err("empty numeric literal".to_string());
    }
    if let Ok(v) = u32::from_str_radix(digits, radix) {
        return Ok(v as i32);
    }
    Err(format!("invalid base-{radix} integer `{digits}`"))
}

fn parse_number_token(tok: &str) -> Result<i32, String> {
    if let Some(hex) = tok.strip_prefix("0x").or_else(|| tok.strip_prefix("0X")) {
        return parse_radix_i32(hex, 16);
    }
    if let Some(bin) = tok.strip_prefix("0b").or_else(|| tok.strip_prefix("0B")) {
        return parse_radix_i32(bin, 2);
    }
    if let Some(hex) = tok.strip_suffix('h').or_else(|| tok.strip_suffix('H'))
        && !hex.is_empty()
        && hex.bytes().all(|b| b.is_ascii_hexdigit())
    {
        return parse_radix_i32(hex, 16);
    }
    tok.parse::<i64>()
        .ok()
        .and_then(|v| {
            if (i32::MIN as i64..=u32::MAX as i64).contains(&v) {
                Some(v as i32)
            } else {
                None
            }
        })
        .ok_or_else(|| format!("invalid integer literal `{tok}`"))
}

fn eval_expr_in(
    raw: &str,
    symbols: &HashMap<String, i32>,
    scope: &str,
    ext_file: Option<usize>,
    pc: u16,
) -> Result<i32, String> {
    let trimmed = raw.trim();
    let s = trimmed.strip_prefix('#').unwrap_or(trimmed).trim();
    let mut parser = ExprParser {
        src: s,
        bytes: s.as_bytes(),
        pos: 0,
        symbols,
        scope,
        ext_file,
        pc,
    };
    let val = parser.parse_expr()?;
    parser.skip_ws();
    if parser.pos != parser.bytes.len() {
        return Err(format!(
            "unexpected trailing token `{}` in expression `{raw}`",
            &parser.src[parser.pos..]
        ));
    }
    Ok(val)
}

mod encode;
pub(crate) use encode::encode_inst;
use encode::eval_or_zero;

#[cfg(test)]
mod tests;
