//! Inline-argument call stubs (threaded calls) for repeated constant-argument calls
//! under `--opt=size` (#341).
//!
//! When a non-`#[hot]` callee (whose entry does not read `HL`) is called repeatedly with
//! all-constant arguments in `{DE, BC, A, B, C, D, E}`, each call site's `ld r, imm` setup
//! is replaced with a compact threaded call followed by inline `.dw`/`.db` argument bytes:
//! ```z80
//!     call __aun_out_ia_0
//!     .dw __aun_str_92
//!     .db 0x01, 0x07
//! ```
//! and a single shared stub pops the return address into `HL`, loads the registers via
//! `ld r, (hl); inc hl`, pushes the advanced return address, and tail-jumps (`jp callee`).

use std::collections::{BTreeMap, HashMap, HashSet};

use crate::lir::{AluOp8, LirInst, LirItem, LirRegion, Op8, Reg8, Reg16, SymExpr};

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
enum ArgReg {
    De,
    Bc,
    A,
    B,
    C,
    D,
    E,
}

impl ArgReg {
    fn data_bytes(self) -> usize {
        match self {
            Self::De | Self::Bc => 2,
            Self::A | Self::B | Self::C | Self::D | Self::E => 1,
        }
    }

    fn overlaps(self, other: Self) -> bool {
        if self == other {
            return true;
        }
        matches!(
            (self, other),
            (Self::De, Self::D | Self::E)
                | (Self::D | Self::E, Self::De)
                | (Self::Bc, Self::B | Self::C)
                | (Self::B | Self::C, Self::Bc)
        )
    }
}

#[derive(Debug, Clone)]
enum ArgVal {
    U8(u8),
    Word(SymExpr),
}

struct CallSite {
    start_idx: usize,
    call_idx: usize,
    orig_setup_bytes: usize,
    args: Vec<(ArgReg, ArgVal)>,
}

fn parse_const_arg_inst(inst: &LirInst) -> Option<(ArgReg, ArgVal, usize)> {
    match inst {
        LirInst::Ld8 {
            dst,
            src: Op8::Imm(v),
        } => {
            let r = match dst {
                Reg8::A => ArgReg::A,
                Reg8::B => ArgReg::B,
                Reg8::C => ArgReg::C,
                Reg8::D => ArgReg::D,
                Reg8::E => ArgReg::E,
                _ => return None,
            };
            Some((r, ArgVal::U8(*v), 2))
        }
        LirInst::Alu8 {
            op: AluOp8::Xor,
            src: Op8::Reg(Reg8::A),
        } => Some((ArgReg::A, ArgVal::U8(0), 1)),
        LirInst::Ld16Imm { dst, val } => {
            let r = match dst {
                Reg16::DE => ArgReg::De,
                Reg16::BC => ArgReg::Bc,
                _ => return None,
            };
            Some((r, ArgVal::Word(val.clone()), 3))
        }
        _ => None,
    }
}

fn op8_reads_hl(op: &Op8, h_written: bool, l_written: bool) -> bool {
    matches!(op, Op8::HlInd)
        || (matches!(op, Op8::Reg(Reg8::H)) && !h_written)
        || (matches!(op, Op8::Reg(Reg8::L)) && !l_written)
}

/// Conservatively verifies that `callee`'s entry overwrites `HL` before reading `H`, `L`,
/// `HL`, or `(HL)` (or does not take `HL` as an incoming parameter).
fn is_hl_dead_at_label(
    items: &[LirItem],
    label_idx: usize,
    label_pos: &HashMap<String, usize>,
) -> bool {
    let mut visited = HashSet::new();
    is_hl_dead_from(
        items,
        label_idx + 1,
        label_pos,
        false,
        false,
        0,
        &mut visited,
    )
}

fn is_hl_dead_from(
    items: &[LirItem],
    start_idx: usize,
    label_pos: &HashMap<String, usize>,
    mut h_written: bool,
    mut l_written: bool,
    depth: u8,
    visited: &mut HashSet<usize>,
) -> bool {
    if depth > 4 {
        return false;
    }
    let mut steps = 0usize;
    let mut idx = start_idx;
    while idx < items.len() {
        if !visited.insert(idx) {
            return true;
        }
        let item = &items[idx];
        let LirItem::Inst(inst) = item else {
            if matches!(
                item,
                LirItem::DataBytes(_)
                    | LirItem::DataWords(_)
                    | LirItem::Org(_)
                    | LirItem::Bndry(_)
                    | LirItem::Equ(_, _)
                    | LirItem::Region(LirRegion::AsmBegin | LirRegion::AsmEnd)
            ) {
                return false;
            }
            // Labels and non-asm directives/comments are fallthrough no-ops (#347).
            idx += 1;
            continue;
        };
        if matches!(inst, LirInst::Exx | LirInst::ExAf) || inst.effects().is_reg_opaque() {
            return false;
        }
        steps += 1;
        if steps > 32 {
            return false;
        }
        match inst {
            LirInst::Ld16Imm { dst: Reg16::HL, .. }
            | LirInst::Ld16Mem { dst: Reg16::HL, .. }
            | LirInst::Pop(Reg16::HL) => return true,
            LirInst::Ld8 { dst, src } => {
                if op8_reads_hl(src, h_written, l_written) {
                    return false;
                }
                match dst {
                    Reg8::H => h_written = true,
                    Reg8::L => l_written = true,
                    _ => {}
                }
                if h_written && l_written {
                    return true;
                }
            }
            LirInst::Ld16Imm { .. }
            | LirInst::Ld16Mem {
                dst: Reg16::BC | Reg16::DE | Reg16::IX | Reg16::IY,
                ..
            }
            | LirInst::St16Mem {
                src: Reg16::BC | Reg16::DE | Reg16::IX | Reg16::IY,
                ..
            }
            | LirInst::LdMem8 { .. }
            | LirInst::StMem8 { .. }
            | LirInst::LdAInd16(Reg16::BC | Reg16::DE)
            | LirInst::StInd16A(Reg16::BC | Reg16::DE)
            | LirInst::Push(Reg16::AF | Reg16::BC | Reg16::DE | Reg16::IX | Reg16::IY)
            | LirInst::Pop(Reg16::AF | Reg16::BC | Reg16::DE | Reg16::IX | Reg16::IY)
            | LirInst::Inc16(Reg16::BC | Reg16::DE | Reg16::IX | Reg16::IY)
            | LirInst::Dec16(Reg16::BC | Reg16::DE | Reg16::IX | Reg16::IY)
            | LirInst::Neg
            | LirInst::Cpl
            | LirInst::Daa
            | LirInst::Rla
            | LirInst::Rra
            | LirInst::Rlca
            | LirInst::Rrca
            | LirInst::Ccf
            | LirInst::Scf
            | LirInst::Nop => {}
            LirInst::Add16 {
                dst: Reg16::IX | Reg16::IY,
                src,
            } if !matches!(src, Reg16::HL) => {}
            LirInst::LdInd8 { src, .. } | LirInst::Alu8 { src, .. } => {
                if op8_reads_hl(src, h_written, l_written) {
                    return false;
                }
            }
            LirInst::Inc8(op)
            | LirInst::Dec8(op)
            | LirInst::Shift8 { target: op, .. }
            | LirInst::Bit { target: op, .. }
            | LirInst::Set { target: op, .. }
            | LirInst::Res { target: op, .. } => {
                if op8_reads_hl(op, h_written, l_written) {
                    return false;
                }
            }
            LirInst::Jr { cond: None, target } | LirInst::Jp { cond: None, target } => {
                return label_pos.get(target).is_some_and(|&ti| {
                    is_hl_dead_from(
                        items,
                        ti + 1,
                        label_pos,
                        h_written,
                        l_written,
                        depth + 1,
                        visited,
                    )
                });
            }
            LirInst::Jr {
                cond: Some(_),
                target,
            }
            | LirInst::Jp {
                cond: Some(_),
                target,
            } => {
                return is_hl_dead_from(
                    items,
                    idx + 1,
                    label_pos,
                    h_written,
                    l_written,
                    depth + 1,
                    visited,
                ) && label_pos.get(target).is_some_and(|&ti| {
                    is_hl_dead_from(
                        items,
                        ti + 1,
                        label_pos,
                        h_written,
                        l_written,
                        depth + 1,
                        visited,
                    )
                });
            }
            _ => return false,
        }
        idx += 1;
    }
    false
}

/// Canonicalizes `(B, C)` -> `BC` and `(D, E)` -> `DE` so call sites that load `bc`/`de`
/// via two 8-bit `ld`s share the same stub signature as sites using `ld bc/de, imm16` (#347).
fn canonicalize_arg_pairs(args: &mut Vec<(ArgReg, ArgVal)>) {
    for (hi_r, lo_r, pair_r) in [
        (ArgReg::B, ArgReg::C, ArgReg::Bc),
        (ArgReg::D, ArgReg::E, ArgReg::De),
    ] {
        let hi_pos = args.iter().position(|(r, _)| *r == hi_r);
        let lo_pos = args.iter().position(|(r, _)| *r == lo_r);
        if let (Some(hp), Some(lp)) = (hi_pos, lo_pos)
            && let (ArgVal::U8(hi), ArgVal::U8(lo)) = (&args[hp].1, &args[lp].1)
        {
            let word = (u16::from(*hi) << 8) | u16::from(*lo);
            let (first, second) = if hp > lp { (hp, lp) } else { (lp, hp) };
            args.remove(first);
            args.remove(second);
            args.push((
                pair_r,
                ArgVal::Word(SymExpr::parse(&format!("0x{word:04X}"))),
            ));
        }
    }
}

/// Emits shared inline-argument call stubs for repeated constant-argument calls under
/// `--opt=size` (#341). Returns the number of stubs created.
pub(super) fn outline_inline_arg_calls(
    items: &mut Vec<LirItem>,
    forbidden_calls: &HashSet<String>,
    hot_fns: &HashSet<String>,
    helper_prefix: &str,
    mut annots: Option<&mut Vec<crate::superopt::Annot>>,
) -> usize {
    let hot = super::analyze_hotness(items);
    let item_main_bank = super::compute_item_main_bank(items);
    let mut label_pos: HashMap<String, usize> = HashMap::new();
    let mut scan_asm_depth = 0usize;
    for (idx, it) in items.iter().enumerate() {
        match it {
            LirItem::Region(LirRegion::AsmBegin) => scan_asm_depth += 1,
            LirItem::Region(LirRegion::AsmEnd) => {
                scan_asm_depth = scan_asm_depth.saturating_sub(1);
            }
            LirItem::Label(name) if scan_asm_depth == 0 => {
                label_pos.insert(name.clone(), idx);
            }
            _ => {}
        }
    }

    // Precompute which local callees have dead `HL` on entry.
    let mut hl_dead_callees: HashSet<String> = HashSet::new();
    for (name, &pos) in &label_pos {
        if !name.starts_with("__aun_")
            && !hot_fns.contains(name)
            && !forbidden_calls.contains(name)
            && item_main_bank.get(pos).copied().unwrap_or(false)
            && is_hl_dead_at_label(items, pos, &label_pos)
        {
            hl_dead_callees.insert(name.clone());
        }
    }
    if hl_dead_callees.is_empty() {
        return 0;
    }

    // Collect candidate constant-argument call sites grouped by `(callee, canonical_sig)`.
    let mut groups: BTreeMap<(String, Vec<ArgReg>), Vec<CallSite>> = BTreeMap::new();
    let mut asm_depth = 0usize;
    for idx in 0..items.len() {
        match &items[idx] {
            LirItem::Region(LirRegion::AsmBegin) => {
                asm_depth += 1;
                continue;
            }
            LirItem::Region(LirRegion::AsmEnd) => {
                asm_depth = asm_depth.saturating_sub(1);
                continue;
            }
            _ => {}
        }
        if asm_depth > 0 {
            continue;
        }
        let LirItem::Inst(LirInst::Call {
            cond: None,
            target: callee,
        }) = &items[idx]
        else {
            continue;
        };
        if !hl_dead_callees.contains(callee) {
            continue;
        }
        if !item_main_bank.get(idx).copied().unwrap_or(false) {
            continue;
        }
        if hot.in_loop.get(idx).copied().unwrap_or(false)
            || hot
                .item_fn
                .get(idx)
                .and_then(|&o| o)
                .and_then(|fi| hot.fn_names.get(fi))
                .is_some_and(|fn_name| super::is_protected_fn_label(fn_name, hot_fns))
        {
            continue;
        }

        // Scan backward up to 5 contiguous constant-argument loads into {DE, BC, A, B, C, D, E}.
        let mut args: Vec<(ArgReg, ArgVal)> = Vec::new();
        let mut orig_setup_bytes = 0usize;
        let mut start_idx = idx;
        let mut k = idx;
        while k > 0 && args.len() < 5 {
            k -= 1;
            if hot.in_loop.get(k).copied().unwrap_or(false)
                || !item_main_bank.get(k).copied().unwrap_or(false)
            {
                break;
            }
            let LirItem::Inst(inst) = &items[k] else {
                break;
            };
            if matches!(inst, LirInst::Exx | LirInst::ExAf) || inst.effects().is_reg_opaque() {
                break;
            }
            let Some((reg, val, sz)) = parse_const_arg_inst(inst) else {
                break;
            };
            if args.iter().any(|(r, _)| r.overlaps(reg)) {
                break;
            }
            args.push((reg, val));
            orig_setup_bytes += sz;
            start_idx = k;
        }
        if args.len() < 2 {
            continue;
        }
        canonicalize_arg_pairs(&mut args);
        args.sort_by_key(|(r, _)| *r);
        let data_bytes: usize = args.iter().map(|(r, _)| r.data_bytes()).sum();
        if orig_setup_bytes <= data_bytes {
            continue;
        }
        let sig: Vec<ArgReg> = args.iter().map(|(r, _)| *r).collect();
        groups
            .entry((callee.clone(), sig))
            .or_default()
            .push(CallSite {
                start_idx,
                call_idx: idx,
                orig_setup_bytes,
                args,
            });
    }

    type SiteReplacement = (usize, String, Vec<(ArgReg, ArgVal)>);
    // Filter profitable groups and build non-overlapping site replacements.
    let mut chosen_stubs: Vec<(String, String, Vec<ArgReg>)> = Vec::new();
    let mut replacements: HashMap<usize, SiteReplacement> = HashMap::new();
    let mut used_indices: HashSet<usize> = HashSet::new();

    for ((callee, sig), sites) in groups {
        let data_bytes: usize = sig.iter().map(|r| r.data_bytes()).sum();
        // Stub: `pop hl` (1) + `ld r,(hl); inc hl` (2 * data_bytes) + `push hl` (1) + `jp callee` (3).
        let stub_bytes = 5 + 2 * data_bytes;
        let valid_sites: Vec<CallSite> = sites
            .into_iter()
            .filter(|s| !(s.start_idx..=s.call_idx).any(|p| used_indices.contains(&p)))
            .collect();
        if valid_sites.len() < 4 {
            continue;
        }
        let total_saved: usize = valid_sites
            .iter()
            .map(|s| s.orig_setup_bytes.saturating_sub(data_bytes))
            .sum();
        if total_saved < stub_bytes + 2 {
            continue;
        }

        let stub_lbl = format!("{helper_prefix}ia_{}", chosen_stubs.len());
        chosen_stubs.push((stub_lbl.clone(), callee, sig));
        for s in valid_sites {
            for p in s.start_idx..=s.call_idx {
                used_indices.insert(p);
            }
            replacements.insert(s.start_idx, (s.call_idx, stub_lbl.clone(), s.args));
        }
    }

    if chosen_stubs.is_empty() {
        return 0;
    }

    // Rewrite `items` (and `annots` in lockstep).
    let old_items = std::mem::take(items);
    let old_annots = annots.as_deref_mut().map(std::mem::take);
    let mut new_annots = old_annots.as_ref().map(|a| Vec::with_capacity(a.len()));

    let mut i = 0usize;
    while i < old_items.len() {
        if let Some((end_idx, stub_lbl, args)) = replacements.remove(&i) {
            items.push(LirItem::Inst(LirInst::Call {
                cond: None,
                target: stub_lbl,
            }));
            if let Some(na) = new_annots.as_mut() {
                na.push(crate::superopt::Annot::default());
            }
            // Emit inline argument payload in exact canonical `sig` order.
            let mut pending_bytes: Vec<u8> = Vec::new();
            for (_, val) in args {
                match val {
                    ArgVal::U8(b) => pending_bytes.push(b),
                    ArgVal::Word(expr) => {
                        if !pending_bytes.is_empty() {
                            items.push(LirItem::DataBytes(std::mem::take(&mut pending_bytes)));
                            if let Some(na) = new_annots.as_mut() {
                                na.push(crate::superopt::Annot::default());
                            }
                        }
                        items.push(LirItem::DataWords(vec![expr]));
                        if let Some(na) = new_annots.as_mut() {
                            na.push(crate::superopt::Annot::default());
                        }
                    }
                }
            }
            if !pending_bytes.is_empty() {
                items.push(LirItem::DataBytes(pending_bytes));
                if let Some(na) = new_annots.as_mut() {
                    na.push(crate::superopt::Annot::default());
                }
            }
            i = end_idx + 1;
        } else {
            items.push(old_items[i].clone());
            if let (Some(na), Some(oa)) = (new_annots.as_mut(), old_annots.as_ref()) {
                na.push(oa.get(i).cloned().unwrap_or_default());
            }
            i += 1;
        }
    }

    // Append shared stubs at the end of the code region.
    let stub_count = chosen_stubs.len();
    for (stub_lbl, callee, sig) in chosen_stubs {
        items.push(LirItem::Label(stub_lbl));
        items.push(LirItem::Inst(LirInst::Pop(Reg16::HL)));
        for r in sig {
            match r {
                ArgReg::De => {
                    items.push(LirItem::Inst(LirInst::Ld8 {
                        dst: Reg8::E,
                        src: Op8::HlInd,
                    }));
                    items.push(LirItem::Inst(LirInst::Inc16(Reg16::HL)));
                    items.push(LirItem::Inst(LirInst::Ld8 {
                        dst: Reg8::D,
                        src: Op8::HlInd,
                    }));
                    items.push(LirItem::Inst(LirInst::Inc16(Reg16::HL)));
                }
                ArgReg::Bc => {
                    items.push(LirItem::Inst(LirInst::Ld8 {
                        dst: Reg8::C,
                        src: Op8::HlInd,
                    }));
                    items.push(LirItem::Inst(LirInst::Inc16(Reg16::HL)));
                    items.push(LirItem::Inst(LirInst::Ld8 {
                        dst: Reg8::B,
                        src: Op8::HlInd,
                    }));
                    items.push(LirItem::Inst(LirInst::Inc16(Reg16::HL)));
                }
                ArgReg::A | ArgReg::B | ArgReg::C | ArgReg::D | ArgReg::E => {
                    let dst = match r {
                        ArgReg::A => Reg8::A,
                        ArgReg::B => Reg8::B,
                        ArgReg::C => Reg8::C,
                        ArgReg::D => Reg8::D,
                        ArgReg::E => Reg8::E,
                        _ => unreachable!(),
                    };
                    items.push(LirItem::Inst(LirInst::Ld8 {
                        dst,
                        src: Op8::HlInd,
                    }));
                    items.push(LirItem::Inst(LirInst::Inc16(Reg16::HL)));
                }
            }
        }
        items.push(LirItem::Inst(LirInst::Push(Reg16::HL)));
        items.push(LirItem::Inst(LirInst::Jp {
            cond: None,
            target: callee,
        }));
    }

    if let (Some(a), Some(mut na)) = (annots, new_annots) {
        na.resize(items.len(), crate::superopt::Annot::default());
        *a = na;
    }
    stub_count
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn issue341_outlines_repeated_constant_arg_calls_into_inline_arg_stub() {
        let mut items: Vec<LirItem> = vec![LirItem::Label("tvram_update".into())];
        for i in 0..8u8 {
            items.push(LirItem::Inst(LirInst::Ld16Imm {
                dst: Reg16::DE,
                val: SymExpr::Sym(format!("__aun_str_{i}")),
            }));
            items.push(LirItem::Inst(LirInst::Ld8 {
                dst: Reg8::A,
                src: Op8::Imm(i),
            }));
            items.push(LirItem::Inst(LirInst::Ld8 {
                dst: Reg8::C,
                src: Op8::Imm(i + 1),
            }));
            items.push(LirItem::Inst(LirInst::Call {
                cond: None,
                target: "put_str".into(),
            }));
        }
        items.push(LirItem::Inst(LirInst::Ret(None)));
        items.push(LirItem::Label("put_str".into()));
        items.push(LirItem::Inst(LirInst::Ld16Imm {
            dst: Reg16::HL,
            val: SymExpr::parse("0xC000"),
        }));
        items.push(LirItem::Inst(LirInst::Ret(None)));

        let before_bytes: usize = items.iter().map(LirItem::byte_len).sum();
        let stubs = outline_inline_arg_calls(
            &mut items,
            &HashSet::new(),
            &HashSet::new(),
            "__aun_out_",
            None,
        );
        let after_bytes: usize = items.iter().map(LirItem::byte_len).sum();
        assert_eq!(stubs, 1, "expected 1 inline-arg stub for put_str");
        assert!(
            after_bytes < before_bytes,
            "expected strict code size reduction: before={before_bytes}, after={after_bytes}"
        );
        assert!(items.iter().any(|it| matches!(
            it,
            LirItem::Inst(LirInst::Call {
                cond: None,
                target
            }) if target == "__aun_out_ia_0"
        )));
        assert!(items.iter().any(|it| matches!(it, LirItem::DataWords(_))));
        assert!(items.iter().any(|it| matches!(it, LirItem::DataBytes(_))));
    }

    #[test]
    fn issue347_outlines_tvram_flush_with_st16mem_prologue_and_mixed_bc_loads() {
        let mut items: Vec<LirItem> = vec![LirItem::Label("tvram_update".into())];
        for i in 0..8u8 {
            items.push(LirItem::Inst(LirInst::Ld8 {
                dst: Reg8::E,
                src: Op8::Imm(0x07),
            }));
            items.push(LirItem::Inst(LirInst::Ld8 {
                dst: Reg8::A,
                src: Op8::Imm(i),
            }));
            if i % 2 == 0 {
                items.push(LirItem::Inst(LirInst::Ld16Imm {
                    dst: Reg16::BC,
                    val: SymExpr::parse(&format!("0x{:04X}", 0x1020 + u16::from(i))),
                }));
            } else {
                items.push(LirItem::Inst(LirInst::Ld8 {
                    dst: Reg8::B,
                    src: Op8::Imm(0x10),
                }));
                items.push(LirItem::Inst(LirInst::Ld8 {
                    dst: Reg8::C,
                    src: Op8::Imm(0x20 + i),
                }));
            }
            items.push(LirItem::Inst(LirInst::Call {
                cond: None,
                target: "tvram_flush".into(),
            }));
        }
        items.push(LirItem::Inst(LirInst::Ret(None)));
        // tvram_flush spills `bc` via St16Mem before initializing HL.
        items.push(LirItem::Label("tvram_flush".into()));
        items.push(LirItem::Inst(LirInst::StMem8 {
            addr: SymExpr::parse("__aun_ram + 100"),
            src: Reg8::A,
        }));
        items.push(LirItem::Inst(LirInst::St16Mem {
            addr: SymExpr::parse("__aun_ram + 101"),
            src: Reg16::BC,
        }));
        items.push(LirItem::Inst(LirInst::Ld16Imm {
            dst: Reg16::HL,
            val: SymExpr::parse("0xF300"),
        }));
        items.push(LirItem::Inst(LirInst::Ret(None)));

        let before_bytes: usize = items.iter().map(LirItem::byte_len).sum();
        let stubs = outline_inline_arg_calls(
            &mut items,
            &HashSet::new(),
            &HashSet::new(),
            "__aun_out_",
            None,
        );
        let after_bytes: usize = items.iter().map(LirItem::byte_len).sum();
        assert_eq!(
            stubs, 1,
            "issue #347: expected 1 inline-arg stub for tvram_flush"
        );
        assert!(
            after_bytes < before_bytes,
            "issue #347: expected code size reduction: before={before_bytes}, after={after_bytes}"
        );
    }
}
