//! Relocatable SDASZ80 `.s` emitter for linking Aun modules into existing SDCC / `sdldz80` builds.

use crate::analysis::z80_sym;
use crate::lir::{LirInst, LirItem, SymExpr, parse_zilog_to_lir, relax_jp_to_jr};
use crate::uchiguri::RamLayout;
use aun_ir::IrProgram;
use std::collections::{HashMap, HashSet};
use std::fmt::Write;

/// Translates optimized Aun Zilog assembly into relocatable SDASZ80 `.s` syntax.
pub fn emit_sdasz80(
    module_name: &str,
    zilog_asm: &str,
    program: &IrProgram,
    layout: &RamLayout,
) -> String {
    emit_sdasz80_with_metrics(module_name, zilog_asm, program, layout).0
}

/// Same as `emit_sdasz80`, also returning final stack analysis and trimmed RAM bytes.
pub fn emit_sdasz80_with_metrics(
    module_name: &str,
    zilog_asm: &str,
    program: &IrProgram,
    layout: &RamLayout,
) -> (String, crate::stack_depth::StackAnalysis, u16) {
    emit_sdasz80_with_options(module_name, zilog_asm, program, layout, None)
}

/// Same as `emit_sdasz80_with_metrics`, honoring an explicit `symbol_prefix` override.
pub fn emit_sdasz80_with_options(
    module_name: &str,
    zilog_asm: &str,
    program: &IrProgram,
    layout: &RamLayout,
    symbol_prefix: Option<&str>,
) -> (String, crate::stack_depth::StackAnalysis, u16) {
    let items = prepare_sdasz80_lir(zilog_asm, program);
    let stack = analyze_stack(
        &items,
        program,
        layout,
        symbol_prefix,
        &crate::stack_depth::StackContract::default(),
    );
    let (asm, used_ram_bytes) =
        emit_sdasz80_lir_with_size(module_name, &items, program, layout, symbol_prefix);
    (asm, stack, used_ram_bytes)
}

/// Shared final lowering used by emission and budget verification.
pub(crate) fn prepare_sdasz80_lir(zilog_asm: &str, program: &IrProgram) -> Vec<LirItem> {
    let items = parse_zilog_to_lir(zilog_asm);
    let annots = crate::superopt::parse_annotations(zilog_asm);
    prepare_items(items, annots, program)
}

pub(crate) fn prepare_sdasz80_emission(
    stream: crate::lir::LirEmission,
    program: &IrProgram,
) -> Vec<LirItem> {
    let (items, annots) = crate::superopt::emission_parts(stream);
    prepare_items(items, annots, program)
}

fn prepare_items(
    mut items: Vec<LirItem>,
    mut annots: Vec<crate::superopt::Annot>,
    program: &IrProgram,
) -> Vec<LirItem> {
    crate::jumptable::compress_jump_tables_with_annots(
        program,
        &mut items,
        "__aun_jt_",
        false,
        Some(&mut annots),
    );
    let forbidden_calls = crate::outliner::collect_stack_cleanup_extern_syms(program);
    crate::outliner::outline_lir_for_program(
        program,
        &mut items,
        &forbidden_calls,
        "__aun_out_",
        Some(&mut annots),
    );
    crate::superopt::optimize_lir(&mut items, &mut annots);
    relax_jp_to_jr(&mut items);
    items
}

/// Analyze exactly the C entry wrappers and lowered instructions emitted below.
pub(crate) fn analyze_stack(
    items: &[LirItem],
    program: &IrProgram,
    layout: &RamLayout,
    prefix: Option<&str>,
    contract: &crate::stack_depth::StackContract,
) -> crate::stack_depth::StackAnalysis {
    let mut final_items = Vec::new();
    let mut entries = Vec::new();
    for (name, _, code) in pub_trampolines(program, layout, prefix) {
        final_items.push(LirItem::Label(name.clone()));
        final_items.extend(code.into_iter().map(LirItem::Inst));
        entries.push(name);
    }
    final_items.extend_from_slice(items);
    crate::stack_depth::analyze_program_with_contract(&final_items, program, &entries, contract)
}

/// Emits relocatable SDASZ80 `.s` assembly directly from relaxed typed `LirItem`s:
/// - Places live Uchiguri RAM (globals, locals, scratch) in `.area _DATA` under `__aun_ram`
///   (trimming unused trailing bytes eliminated by register promotion/peephole)
///   and rewrites fixed RAM addresses inside `[ram_base, ram_end)` to `(__aun_ram + off)`.
/// - Emits `.area _CODE`, `.globl` for externs and `pub fn`s (with C-compatible `_name::`
///   entry aliases, plus a 1-instruction `ex de, hl` trampoline for 16-bit `sdcccall(1)` returns).
/// - Renders operands cleanly via `LirInst::format_sdasz80`.
pub fn emit_sdasz80_lir(
    module_name: &str,
    items: &[LirItem],
    program: &IrProgram,
    layout: &RamLayout,
) -> String {
    emit_sdasz80_lir_with_size(module_name, items, program, layout, None).0
}

fn collect_pub_trampoline_stack_slots(
    program: &IrProgram,
    layout: &RamLayout,
    fid: u32,
    param_count: usize,
    ram_base: u16,
    ram_end: u16,
) -> Option<Vec<(u16, u16)>> {
    let func = &program.functions[fid as usize];
    if !func.fixed_abi_stack_params.is_empty() {
        return None;
    }
    let stack_start = if param_count >= 2 {
        let p0_sz = program.type_size(&func.locals[0].ty);
        let p1_sz = program.type_size(&func.locals[1].ty);
        if matches!(p0_sz, 1 | 2) && matches!(p1_sz, 1 | 2) && !(p0_sz == 2 && p1_sz == 1) {
            2
        } else {
            1
        }
    } else {
        1
    };
    if param_count <= stack_start {
        return None;
    }
    let mut stack_slots: Vec<(u16, u16)> = Vec::new();
    for p_idx in stack_start..param_count {
        if let Some(&p_addr) = layout.slot_addrs.get(&(fid, p_idx as u32))
            && p_addr >= ram_base
            && p_addr < ram_end
        {
            let sz = program.type_size(&func.locals[p_idx].ty);
            if matches!(sz, 1 | 2 | 4) {
                stack_slots.push((p_addr - ram_base, sz));
            } else {
                return None;
            }
        } else {
            return None;
        }
    }
    if stack_slots.is_empty() {
        None
    } else {
        Some(stack_slots)
    }
}

type PubFnEntry<'a> = (&'a String, &'a (u32, u16, usize, String));

fn compute_used_ram_bytes(
    items: &[LirItem],
    program: &IrProgram,
    layout: &RamLayout,
    sorted_pubs: &[PubFnEntry<'_>],
) -> u16 {
    let data_base = layout.init_ram_end;
    let ram_end = layout.ram_end;
    let ram_bytes = ram_end.saturating_sub(data_base);
    if ram_bytes == 0 {
        return 0;
    }

    let mut used = 0u16;
    // Keep exported relocatable `_DATA` globals live even if only external units reference them (#159).
    for ge in &layout.global_entries {
        if let Some(g) = program.globals.get(ge.global_id as usize)
            && !g.is_extern
            && !g.in_rom
            && g.fixed_addr.is_none()
            && g.space.is_none()
            && (g.is_pub || g.export_asm_layout.is_some() || g.export_name.is_some())
            && ge.addr >= data_base
            && ge.addr < ram_end
        {
            used = used.max((ge.addr - data_base).saturating_add(ge.size));
        }
    }
    let record_ptr_addr = |addr: u16, used: &mut u16| {
        if addr < data_base || addr >= ram_end {
            return;
        }
        for g in &layout.global_entries {
            if addr >= g.addr && addr < g.addr.saturating_add(g.size) {
                *used = (*used).max((g.addr - data_base).saturating_add(g.size));
                return;
            }
        }
        for f in &layout.fn_frames {
            if addr >= f.locals_base && addr < f.locals_base.saturating_add(f.locals_size) {
                *used = (*used).max((f.locals_base - data_base).saturating_add(f.locals_size));
                return;
            }
        }
        *used = ram_bytes;
    };

    for &(_name, &(fid, _ret_sz, param_count, _)) in sorted_pubs {
        if let Some(slots) = collect_pub_trampoline_stack_slots(
            program,
            layout,
            fid,
            param_count,
            data_base,
            ram_end,
        ) {
            for (off, sz) in slots {
                used = used.max(off.saturating_add(sz));
            }
        }
    }

    let aun_ram_offset = |expr: &SymExpr| -> Option<u16> {
        match expr {
            SymExpr::Sym(s) if s == "__aun_ram" => Some(0),
            SymExpr::SymOffset(s, off) if s == "__aun_ram" && *off >= 0 => u16::try_from(*off).ok(),
            _ => None,
        }
    };

    for item in items {
        match item {
            LirItem::Inst(inst) => match inst {
                LirInst::LdMem8 { addr, .. } | LirInst::StMem8 { addr, .. } => {
                    if let Some(off) = aun_ram_offset(addr) {
                        used = used.max(off.saturating_add(1));
                    }
                }
                LirInst::Ld16Mem { addr, .. } | LirInst::St16Mem { addr, .. } => {
                    if let Some(off) = aun_ram_offset(addr) {
                        used = used.max(off.saturating_add(2));
                    }
                }
                LirInst::Ld16Imm { val, .. } | LirInst::Ld8SymHi { sym: val, .. } => {
                    if let Some(off) = aun_ram_offset(val) {
                        record_ptr_addr(data_base.saturating_add(off), &mut used);
                    }
                }
                _ => {}
            },
            LirItem::DataWords(words) => {
                for w in words {
                    if let Some(off) = aun_ram_offset(w) {
                        record_ptr_addr(data_base.saturating_add(off), &mut used);
                    }
                }
            }
            _ => {}
        }
    }

    used.min(ram_bytes)
}

fn rewrite_sym_expr_for_init(expr: &mut SymExpr, init_len: u16) {
    if init_len == 0 {
        return;
    }
    let off = match expr {
        SymExpr::Sym(s) if s == "__aun_ram" => Some(0u16),
        SymExpr::SymOffset(s, o) if s == "__aun_ram" && *o >= 0 => u16::try_from(*o).ok(),
        _ => None,
    };
    if let Some(off) = off {
        if off < init_len {
            *expr = if off == 0 {
                SymExpr::Sym("__aun_init".to_string())
            } else {
                SymExpr::SymOffset("__aun_init".to_string(), off as i16)
            };
        } else {
            let new_off = off - init_len;
            *expr = if new_off == 0 {
                SymExpr::Sym("__aun_ram".to_string())
            } else {
                SymExpr::SymOffset("__aun_ram".to_string(), new_off as i16)
            };
        }
    }
}

fn rewrite_items_for_init(items: &[LirItem], init_len: u16) -> Vec<LirItem> {
    if init_len == 0 {
        return items.to_vec();
    }
    let mut out = items.to_vec();
    for item in &mut out {
        match item {
            LirItem::Inst(inst) => match inst {
                LirInst::LdMem8 { addr, .. }
                | LirInst::StMem8 { addr, .. }
                | LirInst::Ld16Mem { addr, .. }
                | LirInst::St16Mem { addr, .. } => rewrite_sym_expr_for_init(addr, init_len),
                LirInst::Ld16Imm { val, .. } | LirInst::Ld8SymHi { sym: val, .. } => {
                    rewrite_sym_expr_for_init(val, init_len)
                }
                _ => {}
            },
            LirItem::DataWords(words) => {
                for w in words {
                    rewrite_sym_expr_for_init(w, init_len);
                }
            }
            _ => {}
        }
    }
    out
}

/// `pub fn`s exported to C: internal symbol -> `(fid, return size, param count, C symbol)`.
fn c_exports(
    program: &IrProgram,
    symbol_prefix: Option<&str>,
) -> HashMap<String, (u32, u16, usize, String)> {
    let pfx = symbol_prefix.unwrap_or("_");
    let mut pub_fns = HashMap::new();
    for f in &program.functions {
        if !f.is_test && (f.is_pub || f.export_name.is_some()) && f.overlay_state.is_none() {
            let sym = z80_sym(&f.name);
            let c_sym = if let Some(ref exp) = f.export_name {
                exp.clone()
            } else if sym.starts_with(pfx) {
                sym.clone()
            } else {
                format!("{pfx}{sym}")
            };
            pub_fns.insert(
                sym,
                (f.id, program.type_size(&f.ret_ty), f.param_count, c_sym),
            );
        }
    }
    pub_fns
}

/// C entries that adapt SDCC `--sdcccall 1` to the internal ABI, as `(C symbol, internal
/// symbol, code)`: they move stacked arguments into *Uchiguri* slots for `pub fn`s with more
/// than the register parameters, and return 16-bit values in `DE` instead of `HL`. Other
/// `pub fn`s are entered directly at their internal label. The code is returned as LIR so the
/// stack analysis sees exactly what is emitted.
pub(crate) fn pub_trampolines(
    program: &IrProgram,
    layout: &RamLayout,
    symbol_prefix: Option<&str>,
) -> Vec<(String, String, Vec<LirInst>)> {
    use crate::lir::{Op8, Reg8, Reg16, SymExpr};
    let data_base = layout.init_ram_end;
    let ram_end = layout.ram_end;
    let ram = |off: u16| SymExpr::SymOffset("__aun_ram".to_string(), off as i16);
    let mut pubs: Vec<_> = c_exports(program, symbol_prefix).into_iter().collect();
    pubs.sort_by(|a, b| a.0.cmp(&b.0));
    let mut out = Vec::new();
    for (name, (fid, ret_sz, param_count, c_sym)) in pubs {
        if c_sym == name {
            continue;
        }
        let call_and_return = |code: &mut Vec<LirInst>| {
            code.push(LirInst::Call {
                cond: None,
                target: name.clone(),
            });
            code.push(LirInst::ExDeHl);
            code.push(LirInst::Ret(None));
        };
        let mut code = Vec::new();
        if let Some(stack_slots) = collect_pub_trampoline_stack_slots(
            program,
            layout,
            fid,
            param_count,
            data_base,
            ram_end,
        ) {
            code.push(LirInst::Pop(Reg16::IY));
            let mut si = 0usize;
            while si < stack_slots.len() {
                let (off, sz) = stack_slots[si];
                if sz == 4 {
                    code.push(LirInst::Pop(Reg16::BC));
                    code.push(LirInst::St16Mem {
                        addr: ram(off),
                        src: Reg16::BC,
                    });
                    code.push(LirInst::Pop(Reg16::BC));
                    code.push(LirInst::St16Mem {
                        addr: ram(off + 2),
                        src: Reg16::BC,
                    });
                    si += 1;
                } else if sz == 2
                    || (si + 1 < stack_slots.len()
                        && stack_slots[si + 1].1 == 1
                        && stack_slots[si + 1].0 == off + 1)
                {
                    // A word, or two adjacent 1-byte slots popped and stored together.
                    code.push(LirInst::Pop(Reg16::BC));
                    code.push(LirInst::St16Mem {
                        addr: ram(off),
                        src: Reg16::BC,
                    });
                    si += if sz == 2 { 1 } else { 2 };
                } else {
                    // Single 1-byte stack arg: pop 2 bytes, restore 1 byte on SP, preserve A.
                    code.push(LirInst::Pop(Reg16::BC));
                    code.push(LirInst::Dec16(Reg16::SP));
                    code.push(LirInst::Push(Reg16::AF));
                    code.push(LirInst::Ld8 {
                        dst: Reg8::A,
                        src: Op8::Reg(Reg8::C),
                    });
                    code.push(LirInst::StMem8 {
                        addr: ram(off),
                        src: Reg8::A,
                    });
                    code.push(LirInst::Pop(Reg16::AF));
                    si += 1;
                }
            }
            code.push(LirInst::Push(Reg16::IY));
            if ret_sz == 2 {
                call_and_return(&mut code);
            } else {
                code.push(LirInst::Jp {
                    cond: None,
                    target: name.clone(),
                });
            }
        } else if ret_sz == 2 {
            call_and_return(&mut code);
        } else {
            continue;
        }
        out.push((c_sym, name, code));
    }
    out
}

pub(crate) fn emit_sdasz80_lir_with_size(
    module_name: &str,
    items: &[LirItem],
    program: &IrProgram,
    layout: &RamLayout,
    symbol_prefix: Option<&str>,
) -> (String, u16) {
    let mut out = String::new();
    let ram_base = layout.ram_base;
    let init_len = layout.init_ram_end.saturating_sub(ram_base);
    let ram_end = layout.ram_end;
    let rewritten_items = rewrite_items_for_init(items, init_len);
    let items = &rewritten_items;

    let pub_fns = c_exports(program, symbol_prefix);

    writeln!(out, "; Generated by aun-z80 (--format sdasz80)").unwrap();
    writeln!(out, "        .module {module_name}").unwrap();
    writeln!(out, "        .optsdcc -mz80 sdcccall(1)").unwrap();

    // External symbols (and exported `pub #[naked]` functions)
    let mut emitted_globl: HashSet<String> = HashSet::new();
    for (eid, ext) in program.externs.iter().enumerate() {
        if let Some(naked) = program.naked_bodies.get(&(eid as u32)) {
            if naked.is_pub || naked.export_name.is_some() {
                let sym = naked
                    .export_name
                    .clone()
                    .unwrap_or_else(|| z80_sym(&ext.name));
                if emitted_globl.insert(sym.clone()) {
                    writeln!(out, "        .globl  {sym}").unwrap();
                }
            }
            continue;
        }
        if ext.fixed_addr.is_none() && emitted_globl.insert(ext.name.clone()) {
            writeln!(out, "        .globl  {}", ext.name).unwrap();
        }
    }
    for g in &program.globals {
        if g.is_extern && emitted_globl.insert(g.name.clone()) {
            writeln!(out, "        .globl  {}", g.name).unwrap();
        }
    }
    // Public C-compatible exports
    let mut sorted_pubs: Vec<PubFnEntry<'_>> = pub_fns.iter().collect();
    sorted_pubs.sort_by_key(|(k, _)| k.as_str());
    for (_, (_, _, _, c_sym)) in &sorted_pubs {
        if emitted_globl.insert(c_sym.clone()) {
            writeln!(out, "        .globl  {c_sym}").unwrap();
        }
    }

    // Exported Aun-placed statics & ROM tables (pub static / pub const / #[export_asm_layout] / #[export]) (#159)
    let mut exported_global_defs: Vec<(String, String)> = Vec::new();
    let mut exported_global_syms: HashSet<String> = HashSet::new();
    let mut pub_rom_globals: HashMap<String, Option<String>> = HashMap::new();
    for g in &program.globals {
        if g.is_extern
            || !g.in_rom
            || !(g.is_pub || g.export_asm_layout.is_some() || g.export_name.is_some())
        {
            continue;
        }
        if emitted_globl.insert(g.name.clone()) {
            writeln!(out, "        .globl  {}", g.name).unwrap();
        }
        let alias = crate::global_export_alias(g, symbol_prefix);
        if let Some(ref a) = alias
            && emitted_globl.insert(a.clone())
        {
            writeln!(out, "        .globl  {a}").unwrap();
        }
        pub_rom_globals.insert(g.name.clone(), alias);
    }
    for entry in &layout.global_entries {
        let Some(g) = program.globals.get(entry.global_id as usize) else {
            continue;
        };
        if g.is_extern
            || g.in_rom
            || !(g.is_pub || g.export_asm_layout.is_some() || g.export_name.is_some())
        {
            continue;
        }
        let rhs = if g.fixed_addr.is_some() || g.space.is_some() {
            format!("0x{:04X}", entry.addr)
        } else if entry.addr < layout.init_ram_end {
            format!(
                "__aun_init + 0x{:04X}",
                entry.addr.saturating_sub(layout.ram_base)
            )
        } else {
            format!(
                "__aun_ram + 0x{:04X}",
                entry.addr.saturating_sub(layout.init_ram_end)
            )
        };
        if emitted_globl.insert(g.name.clone()) {
            writeln!(out, "        .globl  {}", g.name).unwrap();
        }
        if exported_global_syms.insert(g.name.clone()) {
            exported_global_defs.push((g.name.clone(), rhs.clone()));
        }
        if let Some(alias) = crate::global_export_alias(g, symbol_prefix) {
            if emitted_globl.insert(alias.clone()) {
                writeln!(out, "        .globl  {alias}").unwrap();
            }
            if exported_global_syms.insert(alias.clone()) {
                exported_global_defs.push((alias, rhs));
            }
        }
    }

    // Non-zero initialized `static mut` globals in `_INITIALIZED` / `_INITIALIZER`
    if init_len > 0 {
        writeln!(out, "\n        .area _INITIALIZED").unwrap();
        writeln!(out, "__aun_init:").unwrap();
        writeln!(out, "        .ds {init_len}").unwrap();
        writeln!(out, "\n        .area _INITIALIZER").unwrap();
        for chunk in layout.init_bytes.chunks(16) {
            let strs: Vec<String> = chunk.iter().map(|b| format!("0x{b:02X}")).collect();
            writeln!(out, "        .db {}", strs.join(", ")).unwrap();
        }
    }

    // Relocatable Uchiguri RAM block in `_DATA` (trimmed to live referenced tail)
    let used_data_bytes = compute_used_ram_bytes(items, program, layout, &sorted_pubs);
    let used_ram_bytes = init_len.saturating_add(used_data_bytes);
    if used_data_bytes > 0 {
        writeln!(out, "\n        .area _DATA").unwrap();
        writeln!(out, "__aun_ram:").unwrap();
        writeln!(out, "        .ds {used_data_bytes}").unwrap();
    }

    if !exported_global_defs.is_empty() {
        writeln!(out, "\n; Exported global statics").unwrap();
        for (name, rhs) in &exported_global_defs {
            writeln!(out, "{name} == {rhs}").unwrap();
        }
    }

    let layout_equates = crate::collect_asm_layout_equates(program, layout, symbol_prefix, false);
    let filtered_equates: Vec<&(String, u16)> = layout_equates
        .iter()
        .filter(|(name, _)| !exported_global_syms.contains(name))
        .collect();
    if !filtered_equates.is_empty() {
        writeln!(out, "\n; Exported ASM layout equates").unwrap();
        for (name, val) in filtered_equates {
            writeln!(out, "{name} = 0x{val:04X}").unwrap();
        }
    }

    writeln!(out, "\n        .area _CODE").unwrap();

    // C-compatible `_name::` entries for `pub fn`s whose internal ABI differs.
    let trampolines = pub_trampolines(program, layout, symbol_prefix);
    let trampoline_fns: HashSet<String> = trampolines
        .iter()
        .map(|(_, target, _)| target.clone())
        .collect();
    for (c_sym, _, insts) in &trampolines {
        writeln!(out, "{c_sym}::").unwrap();
        for inst in insts {
            writeln!(out, "        {}", inst.format_sdasz80(ram_base, ram_end)).unwrap();
        }
    }

    for item in items {
        match item {
            LirItem::Blank => out.push('\n'),
            LirItem::Comment(c) => writeln!(out, "{c}").unwrap(),
            LirItem::Region(region) => writeln!(out, "{}", region.as_comment()).unwrap(),
            LirItem::Org(_) | LirItem::Equ(_, _) => {}
            LirItem::Bndry(n) => writeln!(out, "        .bndry {n}").unwrap(),
            LirItem::DataBytes(bytes) => {
                let strs: Vec<String> = bytes.iter().map(|b| format!("0x{b:02X}")).collect();
                writeln!(out, "        .db {}", strs.join(", ")).unwrap();
            }
            LirItem::DataWords(words) => {
                let strs: Vec<String> = words.iter().map(|w| w.format_zilog()).collect();
                writeln!(out, "        .dw {}", strs.join(", ")).unwrap();
            }
            LirItem::Label(lbl) => {
                if let Some((_, _, _, c_sym)) = pub_fns.get(lbl)
                    && !trampoline_fns.contains(lbl)
                    && c_sym != lbl
                {
                    writeln!(out, "{c_sym}::").unwrap();
                }
                if let Some(opt_alias) = pub_rom_globals.get(lbl) {
                    if let Some(alias) = opt_alias
                        && alias != lbl
                    {
                        writeln!(out, "{alias}::").unwrap();
                    }
                    writeln!(out, "{lbl}::").unwrap();
                } else {
                    writeln!(out, "{lbl}:").unwrap();
                }
            }
            LirItem::Inst(inst) => {
                writeln!(out, "        {}", inst.format_sdasz80(ram_base, ram_end)).unwrap();
            }
        }
    }

    (out, used_ram_bytes)
}

#[cfg(test)]
mod stack_order_tests {
    #[test]
    fn panic_at_module_end_does_not_fall_through_to_c_entry_wrappers() {
        let source = "const TABLE: [u8; 2] = [1u8, 2u8]; pub fn run(index: u8) -> u16 { TABLE[index as u16] as u16 }";
        let program = aun_front::compile_str(0, source).unwrap();
        let (text, _, stack) =
            crate::compile_z80_sdasz80("stack_order", &program, crate::CompileOptions::debug())
                .unwrap();
        assert!(text.find("_run::").unwrap() < text.find("\nrun:").unwrap());
        assert!(stack.max_stack_bytes.is_some(), "{:?}", stack.unknowns);
    }
}
