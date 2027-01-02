//! Typed MCS-51 Low-Level IR (LIR), peephole optimizer, and fixed-point branch/call relaxer.

mod dse;

use std::collections::{HashMap, HashSet};
use std::fmt::Write;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Mcs51Item {
    Org(u16),
    Label(String),
    Db(Vec<String>),
    Dw(Vec<String>),
    Ds(usize),
    Inst(Mcs51Inst),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CondKind {
    Jz,
    Jnz,
    Jc,
    Jnc,
}

impl CondKind {
    pub fn invert(self) -> Self {
        match self {
            Self::Jz => Self::Jnz,
            Self::Jnz => Self::Jz,
            Self::Jc => Self::Jnc,
            Self::Jnc => Self::Jc,
        }
    }

    pub fn mnem(self) -> &'static str {
        match self {
            Self::Jz => "jz",
            Self::Jnz => "jnz",
            Self::Jc => "jc",
            Self::Jnc => "jnc",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Mcs51Inst {
    MovDptrImm(String),
    MovADirect(u8),
    MovDirectA(u8),
    MovAImm(u8),
    MovARn(u8),
    MovRnA(u8),
    MovRnDirect(u8, u8),
    MovDirectRn(u8, u8),
    MovDirectImm(u8, u8),
    MovDirectDirect(u8, u8),
    MovRnImm(u8, String),
    MovxADptr,
    MovxDptrA,
    MovxDptr1IncA,
    ClrA,
    IncDptr,
    Ljmp(String),
    Sjmp(String),
    Ajmp(String),
    Lcall(String),
    Acall(String),
    CondJump(CondKind, String),
    BitJump {
        bit: String,
        set: bool,
        target: String,
    },
    DjnzDirect {
        direct: u8,
        target: String,
    },
    DjnzReg {
        reg: u8,
        target: String,
    },
    Ret,
    Reti,
    Raw {
        mnem: String,
        ops: Vec<String>,
    },
}

fn parse_u8_hex_or_dec(s: &str) -> Option<u8> {
    parse_u16_hex_or_dec(s)?.try_into().ok()
}

fn parse_u16_hex_or_dec(s: &str) -> Option<u16> {
    let t = s.trim();
    if let Some(hex) = t.strip_prefix("0x").or_else(|| t.strip_prefix("0X")) {
        u16::from_str_radix(hex, 16).ok()
    } else if let Some(hex) = t.strip_prefix('$') {
        u16::from_str_radix(hex, 16).ok()
    } else {
        t.parse::<u16>().ok()
    }
}

fn parse_imm_u8(s: &str) -> Option<u8> {
    let rest = s.trim().strip_prefix('#')?;
    parse_u8_hex_or_dec(rest)
}

fn parse_rn(s: &str) -> Option<u8> {
    match s.trim().to_ascii_lowercase().as_str() {
        "r0" => Some(0),
        "r1" => Some(1),
        "r2" => Some(2),
        "r3" => Some(3),
        "r4" => Some(4),
        "r5" => Some(5),
        "r6" => Some(6),
        "r7" => Some(7),
        _ => None,
    }
}

fn strip_comment(line: &str) -> &str {
    line.split(';').next().unwrap_or("")
}

fn split_ops(s: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut depth = 0usize;
    for ch in s.chars() {
        match ch {
            '(' => {
                depth += 1;
                cur.push(ch);
            }
            ')' => {
                depth = depth.saturating_sub(1);
                cur.push(ch);
            }
            ',' if depth == 0 => {
                out.push(cur.trim().to_string());
                cur.clear();
            }
            _ => cur.push(ch),
        }
    }
    if !cur.trim().is_empty() {
        out.push(cur.trim().to_string());
    }
    out
}

/// Parses MCS-51 assembly text into a typed LIR stream.
pub fn parse_lir(asm: &str) -> Vec<Mcs51Item> {
    let mut items = Vec::new();
    for raw in asm.lines() {
        let is_volatile = raw.contains("; volatile");
        let mut line = strip_comment(raw).trim();
        if line.is_empty() {
            continue;
        }
        while let Some(idx) = line.find(':') {
            let before = line[..idx].trim();
            if before.is_empty() || before.contains(char::is_whitespace) || before.starts_with('.')
            {
                break;
            }
            items.push(Mcs51Item::Label(before.to_string()));
            line = line[idx + 1..].trim();
            if line.is_empty() {
                break;
            }
        }
        if line.is_empty() {
            continue;
        }
        if let Some(rest) = line
            .strip_prefix(".org")
            .or_else(|| line.strip_prefix(".ORG"))
        {
            let t = rest.trim();
            let v = if let Some(hex) = t.strip_prefix("0x").or_else(|| t.strip_prefix("0X")) {
                u16::from_str_radix(hex, 16).unwrap_or(0)
            } else {
                t.parse::<u16>().unwrap_or(0)
            };
            items.push(Mcs51Item::Org(v));
            continue;
        }
        if let Some(rest) = line
            .strip_prefix(".db")
            .or_else(|| line.strip_prefix(".byte"))
        {
            items.push(Mcs51Item::Db(split_ops(rest)));
            continue;
        }
        if let Some(rest) = line
            .strip_prefix(".dw")
            .or_else(|| line.strip_prefix(".word"))
        {
            items.push(Mcs51Item::Dw(split_ops(rest)));
            continue;
        }
        if let Some(rest) = line.strip_prefix(".ds") {
            let n = rest.trim().parse::<usize>().unwrap_or(0);
            items.push(Mcs51Item::Ds(n));
            continue;
        }
        let mut parts = line.splitn(2, char::is_whitespace);
        let mnem = parts.next().unwrap_or("").trim().to_ascii_lowercase();
        let rest = parts.next().unwrap_or("").trim();
        let ops = if rest.is_empty() {
            Vec::new()
        } else {
            split_ops(rest)
        };
        let inst = match parse_inst(&mnem, ops) {
            Mcs51Inst::MovxADptr if is_volatile => Mcs51Inst::Raw {
                mnem: "movx".to_string(),
                ops: vec!["a".to_string(), "@dptr".to_string()],
            },
            other => other,
        };
        items.push(Mcs51Item::Inst(inst));
    }
    items
}

fn parse_inst(mnem: &str, ops: Vec<String>) -> Mcs51Inst {
    let op_lo = |i: usize| {
        ops.get(i)
            .map(|s| s.to_ascii_lowercase())
            .unwrap_or_default()
    };
    match (mnem, ops.len()) {
        ("ret", 0) => Mcs51Inst::Ret,
        ("reti", 0) => Mcs51Inst::Reti,
        ("clr", 1) if op_lo(0) == "a" => Mcs51Inst::ClrA,
        ("inc", 1) if op_lo(0) == "dptr" => Mcs51Inst::IncDptr,
        ("ljmp", 1) => Mcs51Inst::Ljmp(ops[0].clone()),
        ("sjmp", 1) => Mcs51Inst::Sjmp(ops[0].clone()),
        ("ajmp", 1) => Mcs51Inst::Ajmp(ops[0].clone()),
        ("lcall", 1) => Mcs51Inst::Lcall(ops[0].clone()),
        ("acall", 1) => Mcs51Inst::Acall(ops[0].clone()),
        ("jz", 1) => Mcs51Inst::CondJump(CondKind::Jz, ops[0].clone()),
        ("jnz", 1) => Mcs51Inst::CondJump(CondKind::Jnz, ops[0].clone()),
        ("jc", 1) => Mcs51Inst::CondJump(CondKind::Jc, ops[0].clone()),
        ("jnc", 1) => Mcs51Inst::CondJump(CondKind::Jnc, ops[0].clone()),
        ("jb", 2) => Mcs51Inst::BitJump {
            bit: ops[0].clone(),
            set: true,
            target: ops[1].clone(),
        },
        ("jnb", 2) => Mcs51Inst::BitJump {
            bit: ops[0].clone(),
            set: false,
            target: ops[1].clone(),
        },
        ("djnz", 2) => {
            if let Some(rn) = parse_rn(&ops[0]) {
                Mcs51Inst::DjnzReg {
                    reg: rn,
                    target: ops[1].clone(),
                }
            } else if let Some(d) = parse_u8_hex_or_dec(&ops[0]) {
                Mcs51Inst::DjnzDirect {
                    direct: d,
                    target: ops[1].clone(),
                }
            } else {
                Mcs51Inst::Raw {
                    mnem: mnem.to_string(),
                    ops,
                }
            }
        }
        ("movx", 2) => {
            let d = op_lo(0).replace(' ', "");
            let s = op_lo(1).replace(' ', "");
            match (d.as_str(), s.as_str()) {
                ("a", "@dptr") => Mcs51Inst::MovxADptr,
                ("@dptr", "a") => Mcs51Inst::MovxDptrA,
                ("@dptr1++", "a") => Mcs51Inst::MovxDptr1IncA,
                _ => Mcs51Inst::Raw {
                    mnem: mnem.to_string(),
                    ops,
                },
            }
        }
        ("mov", 2) => {
            let d = op_lo(0);
            let s = op_lo(1);
            if d == "dptr"
                && let Some(expr) = ops[1].trim().strip_prefix('#')
            {
                return Mcs51Inst::MovDptrImm(expr.trim().to_string());
            }
            if d == "a" {
                if let Some(imm) = parse_imm_u8(&ops[1]) {
                    return Mcs51Inst::MovAImm(imm);
                }
                if let Some(rn) = parse_rn(&ops[1]) {
                    return Mcs51Inst::MovARn(rn);
                }
                if let Some(da) = parse_u8_hex_or_dec(&ops[1]) {
                    return Mcs51Inst::MovADirect(da);
                }
            } else if let Some(rn) = parse_rn(&ops[0]) {
                if s == "a" {
                    return Mcs51Inst::MovRnA(rn);
                }
                if let Some(expr) = ops[1].trim().strip_prefix('#') {
                    return Mcs51Inst::MovRnImm(rn, expr.trim().to_string());
                }
                if let Some(da) = parse_u8_hex_or_dec(&ops[1]) {
                    return Mcs51Inst::MovRnDirect(rn, da);
                }
            } else if let Some(da) = parse_u8_hex_or_dec(&ops[0]) {
                if s == "a" {
                    return Mcs51Inst::MovDirectA(da);
                }
                if let Some(rn) = parse_rn(&ops[1]) {
                    return Mcs51Inst::MovDirectRn(da, rn);
                }
                if let Some(imm) = parse_imm_u8(&ops[1]) {
                    return Mcs51Inst::MovDirectImm(da, imm);
                }
                if let Some(sa) = parse_u8_hex_or_dec(&ops[1]) {
                    return Mcs51Inst::MovDirectDirect(da, sa);
                }
            }
            Mcs51Inst::Raw {
                mnem: mnem.to_string(),
                ops,
            }
        }
        _ => Mcs51Inst::Raw {
            mnem: mnem.to_string(),
            ops,
        },
    }
}

/// Exact encoded byte size of a single LIR instruction (matching `asm.rs`).
pub fn inst_byte_size(inst: &Mcs51Inst) -> u16 {
    match inst {
        Mcs51Inst::MovDptrImm(_)
        | Mcs51Inst::MovDirectImm(_, _)
        | Mcs51Inst::MovDirectDirect(_, _)
        | Mcs51Inst::Ljmp(_)
        | Mcs51Inst::Lcall(_)
        | Mcs51Inst::BitJump { .. }
        | Mcs51Inst::DjnzDirect { .. } => 3,
        Mcs51Inst::MovADirect(_)
        | Mcs51Inst::MovDirectA(_)
        | Mcs51Inst::MovAImm(_)
        | Mcs51Inst::MovRnDirect(_, _)
        | Mcs51Inst::MovDirectRn(_, _)
        | Mcs51Inst::MovRnImm(_, _)
        | Mcs51Inst::Sjmp(_)
        | Mcs51Inst::Ajmp(_)
        | Mcs51Inst::Acall(_)
        | Mcs51Inst::CondJump(_, _)
        | Mcs51Inst::DjnzReg { .. } => 2,
        Mcs51Inst::MovARn(_)
        | Mcs51Inst::MovRnA(_)
        | Mcs51Inst::MovxADptr
        | Mcs51Inst::MovxDptrA
        | Mcs51Inst::MovxDptr1IncA
        | Mcs51Inst::ClrA
        | Mcs51Inst::IncDptr
        | Mcs51Inst::Ret
        | Mcs51Inst::Reti => 1,
        Mcs51Inst::Raw { mnem, ops } => raw_inst_byte_size(mnem, ops),
    }
}

fn raw_inst_byte_size(mnem: &str, ops: &[String]) -> u16 {
    let op_up = |i: usize| {
        ops.get(i)
            .map(|s| s.trim().to_ascii_uppercase())
            .unwrap_or_default()
    };
    let is_reg = |s: &str| parse_rn(s).is_some();
    let is_ind = |s: &str| matches!(s.trim().to_ascii_uppercase().as_str(), "@R0" | "@R1");
    match mnem {
        "nop" | "ret" | "reti" | "mul" | "div" | "da" | "rr" | "rrc" | "rl" | "rlc" | "swap"
        | "jmp" | "movc" | "movx" => 1,
        "inc" | "dec" => {
            let o = op_up(0);
            if o == "A" || o == "DPTR" || is_ind(&o) || is_reg(&o) {
                1
            } else {
                2
            }
        }
        "clr" | "cpl" | "setb" => {
            let o = op_up(0);
            if o == "A" || o == "C" { 1 } else { 2 }
        }
        "push" | "pop" | "ajmp" | "acall" | "sjmp" | "jz" | "jnz" | "jc" | "jnc" => 2,
        "ljmp" | "lcall" | "jb" | "jnb" | "jbc" | "cjne" => 3,
        "djnz" => {
            if is_reg(&ops[0]) {
                2
            } else {
                3
            }
        }
        "add" | "addc" | "subb" | "xch" => {
            if is_ind(&ops[1]) || is_reg(&ops[1]) {
                1
            } else {
                2
            }
        }
        "orl" | "anl" | "xrl" => {
            let d = op_up(0);
            if d == "C" {
                2
            } else if d == "A" {
                if is_ind(&ops[1]) || is_reg(&ops[1]) {
                    1
                } else {
                    2
                }
            } else if op_up(1) == "A" {
                2
            } else {
                3
            }
        }
        "mov" => {
            let d = op_up(0);
            let s = op_up(1);
            if d == "DPTR" {
                3
            } else if d == "C" || s == "C" {
                2
            } else if d == "A" {
                if is_ind(&s) || is_reg(&s) { 1 } else { 2 }
            } else if is_ind(&d) || is_reg(&d) {
                if s == "A" { 1 } else { 2 }
            } else if s == "A" || is_ind(&s) || is_reg(&s) {
                2
            } else {
                3
            }
        }
        _ => 3,
    }
}

#[derive(Clone, PartialEq, Eq)]
enum AState {
    Imm(u8),
    Direct(u8),
    Reg(u8),
}

fn is_internal_bb_label(l: &str) -> bool {
    l.starts_with('.')
        || (l.starts_with("__") && !l.starts_with("__aun_"))
        || l.ends_with("_isr_exit")
        || l.rsplit_once("_bb")
            .is_some_and(|(_, tail)| !tail.is_empty() && tail.bytes().all(|b| b.is_ascii_digit()))
}

/// Runs basic-block peephole optimizations per function chunk in parallel via
/// `aun_ir::lir_opt::run_parallel_fn_peephole`, preserving canonical order and determinism.
pub fn peephole_optimize(items: &mut Vec<Mcs51Item>) {
    peephole_optimize_with_frames(items, &HashMap::new(), &HashSet::new());
}

/// Like [`peephole_optimize`], additionally eliminating dead stores to each function's
/// non-escaped private direct IRAM (`0x08..0x7F`) frame slots (#1065).
pub fn peephole_optimize_with_frames(
    items: &mut Vec<Mcs51Item>,
    private_iram: &HashMap<String, u128>,
    known_fn_labels: &HashSet<String>,
) {
    if items.is_empty() {
        return;
    }
    let mut units: Vec<aun_ir::lir_opt::FnUnit<Mcs51Item>> = Vec::new();
    let mut unit_masks: Vec<u128> = Vec::new();
    let mut cur: Vec<Mcs51Item> = Vec::new();
    let mut cur_mask: u128 = 0;
    let mut prev_ret = false;
    let flush = |cur: &mut Vec<Mcs51Item>,
                 cur_mask: &mut u128,
                 units: &mut Vec<aun_ir::lir_opt::FnUnit<Mcs51Item>>,
                 unit_masks: &mut Vec<u128>| {
        if cur.is_empty() {
            return;
        }
        let has_code = cur.iter().any(|i| matches!(i, Mcs51Item::Inst(_)));
        units.push(if has_code {
            aun_ir::lir_opt::FnUnit::code(std::mem::take(cur))
        } else {
            aun_ir::lir_opt::FnUnit::non_code(std::mem::take(cur))
        });
        unit_masks.push(std::mem::take(cur_mask));
    };
    for item in items.drain(..) {
        let starts_new_fn = match &item {
            Mcs51Item::Label(l) => {
                known_fn_labels.contains(l) || (prev_ret && !is_internal_bb_label(l))
            }
            Mcs51Item::Org(_) | Mcs51Item::Db(_) | Mcs51Item::Dw(_) | Mcs51Item::Ds(_) => {
                cur_mask != 0
            }
            _ => false,
        };
        if starts_new_fn {
            flush(&mut cur, &mut cur_mask, &mut units, &mut unit_masks);
        }
        if cur.is_empty()
            && let Mcs51Item::Label(l) = &item
        {
            cur_mask = private_iram.get(l).copied().unwrap_or(0);
        }
        prev_ret = matches!(&item, Mcs51Item::Inst(Mcs51Inst::Ret | Mcs51Inst::Reti));
        cur.push(item);
    }
    flush(&mut cur, &mut cur_mask, &mut units, &mut unit_masks);

    // Pair each chunk's private IRAM mask deterministically by tagging non-zero masks.
    let masks_by_first_label: HashMap<String, u128> = units
        .iter()
        .zip(unit_masks.iter())
        .filter_map(|(u, &m)| {
            if m == 0 {
                return None;
            }
            match u.items.first() {
                Some(Mcs51Item::Label(l)) => Some((l.clone(), m)),
                _ => None,
            }
        })
        .collect();

    *items = aun_ir::lir_opt::run_parallel_fn_peephole("mcs51::peephole", units, |mut chunk| {
        let mask = match chunk.first() {
            Some(Mcs51Item::Label(l)) => masks_by_first_label.get(l).copied().unwrap_or(0),
            _ => 0,
        };
        peephole_optimize_chunk(&mut chunk, mask, known_fn_labels);
        chunk
    });
}

fn peephole_optimize_chunk(
    items: &mut Vec<Mcs51Item>,
    private_mask: u128,
    known_fn_labels: &HashSet<String>,
) {
    for _round in 0..4 {
        let before_len = items.len();
        let mut changed = false;

        // Precompute per-label branch reference counts and unsafe/entry labels so Pass A can
        // soundly carry `known_a` across `cjne` and conditional-branch edges into labels whose
        // predecessors all arrive before the label with the exact same `AState` (#956).
        let mut branch_ref_count: HashMap<String, usize> = HashMap::new();
        let mut unsafe_labels: HashSet<String> = HashSet::new();
        for (idx, item) in items.iter().enumerate() {
            match item {
                Mcs51Item::Label(l) => {
                    if idx == 0 || !is_internal_bb_label(l) {
                        unsafe_labels.insert(l.clone());
                    }
                }
                Mcs51Item::Inst(inst) => match inst {
                    Mcs51Inst::Ljmp(t)
                    | Mcs51Inst::Sjmp(t)
                    | Mcs51Inst::Ajmp(t)
                    | Mcs51Inst::CondJump(_, t)
                    | Mcs51Inst::BitJump { target: t, .. }
                    | Mcs51Inst::DjnzDirect { target: t, .. }
                    | Mcs51Inst::DjnzReg { target: t, .. } => {
                        *branch_ref_count.entry(t.clone()).or_insert(0) += 1;
                    }
                    Mcs51Inst::Lcall(t) | Mcs51Inst::Acall(t) => {
                        unsafe_labels.insert(t.clone());
                    }
                    Mcs51Inst::MovDptrImm(expr) => {
                        unsafe_labels.insert(expr.trim().to_string());
                    }
                    Mcs51Inst::Raw { mnem, ops } => {
                        if mnem == "cjne" && ops.len() == 3 {
                            *branch_ref_count
                                .entry(ops[2].trim().to_string())
                                .or_insert(0) += 1;
                        } else {
                            for op in ops {
                                let t = op.trim();
                                if !t.is_empty() && !t.starts_with('#') {
                                    unsafe_labels.insert(t.to_string());
                                }
                            }
                        }
                    }
                    _ => {}
                },
                Mcs51Item::Db(_) | Mcs51Item::Dw(_) | Mcs51Item::Ds(_) | Mcs51Item::Org(_) => {}
            }
        }
        // `(seen_edge_count, agreed_a_state)` for each label reached by already-visited edges.
        let mut incoming_a: HashMap<String, (usize, Option<AState>)> = HashMap::new();
        let record_edge_a = |map: &mut HashMap<String, (usize, Option<AState>)>,
                             target: &str,
                             state: &Option<AState>| {
            match map.get_mut(target) {
                Some((cnt, cur)) => {
                    *cnt += 1;
                    if cur != state {
                        *cur = None;
                    }
                }
                None => {
                    map.insert(target.to_string(), (1, state.clone()));
                }
            }
        };

        // Pass A: forward value tracking (`A`, `DPTR`, `R0`) + jump-to-next elimination.
        let mut out = Vec::with_capacity(items.len());
        let mut known_dptr: Option<String> = None;
        let mut known_a: Option<AState> = None;
        let mut known_r0: Option<u8> = None;
        let mut a_matches_dptr = false;
        let mut a_matches_r0 = false;
        let mut dptr_auto_inc = false;
        let mut in_jtab = false;
        let mut can_fallthrough = false;

        for idx in 0..items.len() {
            let item = &items[idx];
            match item {
                Mcs51Item::Org(_) => {
                    known_dptr = None;
                    known_a = None;
                    known_r0 = None;
                    a_matches_dptr = false;
                    a_matches_r0 = false;
                    dptr_auto_inc = false;
                    in_jtab = false;
                    can_fallthrough = false;
                    out.push(item.clone());
                }
                Mcs51Item::Label(l) => {
                    let expected = branch_ref_count.get(l).copied().unwrap_or(0)
                        + usize::from(can_fallthrough);
                    if can_fallthrough {
                        record_edge_a(&mut incoming_a, l, &known_a);
                    }
                    known_dptr = None;
                    known_a = if !unsafe_labels.contains(l) && expected > 0 {
                        incoming_a
                            .get(l)
                            .filter(|(cnt, _)| *cnt == expected)
                            .and_then(|(_, st)| st.clone())
                    } else {
                        None
                    };
                    known_r0 = None;
                    a_matches_dptr = false;
                    a_matches_r0 = false;
                    dptr_auto_inc = false;
                    in_jtab = l.starts_with("__jtab_")
                        && !l.starts_with("__jtab_chk_")
                        && !l.starts_with("__jtab_def_");
                    can_fallthrough = true;
                    out.push(item.clone());
                }
                Mcs51Item::Db(_) | Mcs51Item::Dw(_) | Mcs51Item::Ds(_) => {
                    in_jtab = false;
                    can_fallthrough = false;
                    out.push(item.clone());
                }
                Mcs51Item::Inst(inst) => {
                    if !matches!(inst, Mcs51Inst::Ljmp(_)) {
                        in_jtab = false;
                    }
                    // Eliminate unconditional jump to immediately following label (never inside jump tables).
                    if !in_jtab
                        && let Mcs51Inst::Ljmp(t) | Mcs51Inst::Sjmp(t) | Mcs51Inst::Ajmp(t) = inst
                        && matches!(items.get(idx + 1), Some(Mcs51Item::Label(l)) if l == t)
                    {
                        record_edge_a(&mut incoming_a, t, &known_a);
                        can_fallthrough = false;
                        changed = true;
                        continue;
                    }
                    can_fallthrough = true;

                    match inst {
                        Mcs51Inst::MovDptrImm(expr) => {
                            if !dptr_auto_inc && known_dptr.as_deref() == Some(expr.as_str()) {
                                changed = true;
                                continue;
                            }
                            let adjacent = !dptr_auto_inc
                                && known_dptr
                                    .as_deref()
                                    .and_then(parse_u16_hex_or_dec)
                                    .is_some_and(|old| {
                                        Some(old.wrapping_add(1)) == parse_u16_hex_or_dec(expr)
                                    });
                            known_dptr = Some(expr.clone());
                            a_matches_dptr = false;
                            if adjacent {
                                out.push(Mcs51Item::Inst(Mcs51Inst::IncDptr));
                                changed = true;
                            } else {
                                out.push(item.clone());
                            }
                        }
                        Mcs51Inst::MovAImm(0) => {
                            if known_a == Some(AState::Imm(0)) {
                                changed = true;
                                continue;
                            }
                            known_a = Some(AState::Imm(0));
                            a_matches_dptr = false;
                            a_matches_r0 = false;
                            out.push(Mcs51Item::Inst(Mcs51Inst::ClrA));
                            changed = true;
                        }
                        Mcs51Inst::ClrA => {
                            if known_a == Some(AState::Imm(0)) {
                                changed = true;
                                continue;
                            }
                            known_a = Some(AState::Imm(0));
                            a_matches_dptr = false;
                            a_matches_r0 = false;
                            out.push(item.clone());
                        }
                        Mcs51Inst::MovAImm(imm) => {
                            if known_a == Some(AState::Imm(*imm)) {
                                changed = true;
                                continue;
                            }
                            known_a = Some(AState::Imm(*imm));
                            a_matches_dptr = false;
                            a_matches_r0 = false;
                            out.push(item.clone());
                        }
                        Mcs51Inst::MovADirect(da) => {
                            if *da < 0x80 && known_a == Some(AState::Direct(*da)) {
                                changed = true;
                                continue;
                            }
                            known_a = if *da < 0x80 {
                                Some(AState::Direct(*da))
                            } else {
                                None
                            };
                            a_matches_dptr = false;
                            a_matches_r0 = false;
                            out.push(item.clone());
                        }
                        Mcs51Inst::MovDirectA(da) => {
                            // Preserve `known_a` if it's an immediate, else record Direct(*da).
                            if *da < 0x80 {
                                known_a = Some(AState::Direct(*da));
                            } else if matches!(*da, 0x82 | 0x83 | 0xA2) {
                                known_dptr = None;
                                a_matches_dptr = false;
                            }
                            if *da < 0x20 || *da == 0xD0 {
                                known_r0 = None;
                                a_matches_r0 = false;
                            } else if *da < 0x80 && (known_r0.is_none() || known_r0 == Some(*da)) {
                                a_matches_r0 = false;
                            }
                            out.push(item.clone());
                        }
                        Mcs51Inst::MovARn(rn) => {
                            if known_a == Some(AState::Reg(*rn)) {
                                changed = true;
                                continue;
                            }
                            known_a = Some(AState::Reg(*rn));
                            a_matches_dptr = false;
                            a_matches_r0 = false;
                            out.push(item.clone());
                        }
                        Mcs51Inst::MovRnA(rn) => {
                            known_a = Some(AState::Reg(*rn));
                            if *rn == 0 {
                                known_r0 = None;
                                a_matches_r0 = false;
                            }
                            out.push(item.clone());
                        }
                        Mcs51Inst::MovRnDirect(rn, _) => {
                            if known_a == Some(AState::Reg(*rn)) {
                                known_a = None;
                            }
                            if *rn == 0 {
                                known_r0 = None;
                                a_matches_r0 = false;
                            }
                            out.push(item.clone());
                        }
                        Mcs51Inst::MovRnImm(rn, expr) => {
                            if *rn == 0 {
                                if let Some(target) = parse_u8_hex_or_dec(expr) {
                                    if known_r0 == Some(target) {
                                        changed = true;
                                        continue;
                                    }
                                    if let Some(prev) = known_r0 {
                                        if prev.wrapping_add(1) == target {
                                            known_r0 = Some(target);
                                            a_matches_r0 = false;
                                            if known_a == Some(AState::Reg(0)) {
                                                known_a = None;
                                            }
                                            out.push(Mcs51Item::Inst(Mcs51Inst::Raw {
                                                mnem: "inc".to_string(),
                                                ops: vec!["r0".to_string()],
                                            }));
                                            changed = true;
                                            continue;
                                        }
                                        if prev.wrapping_sub(1) == target {
                                            known_r0 = Some(target);
                                            a_matches_r0 = false;
                                            if known_a == Some(AState::Reg(0)) {
                                                known_a = None;
                                            }
                                            out.push(Mcs51Item::Inst(Mcs51Inst::Raw {
                                                mnem: "dec".to_string(),
                                                ops: vec!["r0".to_string()],
                                            }));
                                            changed = true;
                                            continue;
                                        }
                                    }
                                    known_r0 = Some(target);
                                    a_matches_r0 = false;
                                } else {
                                    known_r0 = None;
                                    a_matches_r0 = false;
                                }
                            }
                            if known_a == Some(AState::Reg(*rn)) {
                                known_a = None;
                            }
                            out.push(item.clone());
                        }
                        Mcs51Inst::MovDirectRn(da, _)
                        | Mcs51Inst::MovDirectImm(da, _)
                        | Mcs51Inst::MovDirectDirect(da, _) => {
                            if known_a == Some(AState::Direct(*da)) {
                                known_a = None;
                            }
                            if matches!(*da, 0x82 | 0x83 | 0xA2) {
                                known_dptr = None;
                                a_matches_dptr = false;
                            }
                            if *da < 0x20 || *da == 0xD0 {
                                known_r0 = None;
                                a_matches_r0 = false;
                            } else if *da < 0x80 && (known_r0.is_none() || known_r0 == Some(*da)) {
                                a_matches_r0 = false;
                            }
                            out.push(item.clone());
                        }
                        Mcs51Inst::MovxADptr => {
                            if !dptr_auto_inc && a_matches_dptr {
                                changed = true;
                                continue;
                            }
                            known_a = None;
                            a_matches_r0 = false;
                            if dptr_auto_inc {
                                known_dptr = None;
                                a_matches_dptr = false;
                            } else {
                                a_matches_dptr = true;
                            }
                            out.push(item.clone());
                        }
                        Mcs51Inst::MovxDptrA => {
                            if dptr_auto_inc {
                                known_dptr = None;
                                a_matches_dptr = false;
                            } else {
                                a_matches_dptr = true;
                            }
                            out.push(item.clone());
                        }
                        Mcs51Inst::MovxDptr1IncA => {
                            a_matches_dptr = false;
                            out.push(item.clone());
                        }
                        Mcs51Inst::IncDptr => {
                            known_dptr = None;
                            a_matches_dptr = false;
                            out.push(item.clone());
                        }
                        Mcs51Inst::Ljmp(t) | Mcs51Inst::Sjmp(t) | Mcs51Inst::Ajmp(t) => {
                            record_edge_a(&mut incoming_a, t, &known_a);
                            known_dptr = None;
                            known_a = None;
                            known_r0 = None;
                            a_matches_dptr = false;
                            a_matches_r0 = false;
                            dptr_auto_inc = false;
                            can_fallthrough = false;
                            out.push(item.clone());
                        }
                        Mcs51Inst::Lcall(_) | Mcs51Inst::Acall(_) => {
                            known_dptr = None;
                            known_a = None;
                            known_r0 = None;
                            a_matches_dptr = false;
                            a_matches_r0 = false;
                            dptr_auto_inc = false;
                            out.push(item.clone());
                        }
                        Mcs51Inst::Ret | Mcs51Inst::Reti => {
                            known_dptr = None;
                            known_a = None;
                            known_r0 = None;
                            a_matches_dptr = false;
                            a_matches_r0 = false;
                            dptr_auto_inc = false;
                            can_fallthrough = false;
                            out.push(item.clone());
                        }
                        Mcs51Inst::CondJump(_, t) => {
                            record_edge_a(&mut incoming_a, t, &known_a);
                            out.push(item.clone());
                        }
                        Mcs51Inst::BitJump { target, .. } => {
                            record_edge_a(&mut incoming_a, target, &known_a);
                            out.push(item.clone());
                        }
                        Mcs51Inst::DjnzDirect { direct, target } => {
                            if known_a == Some(AState::Direct(*direct)) {
                                known_a = None;
                            }
                            if *direct < 0x20 {
                                known_r0 = None;
                                a_matches_r0 = false;
                            } else if *direct < 0x80
                                && (known_r0.is_none() || known_r0 == Some(*direct))
                            {
                                a_matches_r0 = false;
                            }
                            record_edge_a(&mut incoming_a, target, &known_a);
                            out.push(item.clone());
                        }
                        Mcs51Inst::DjnzReg { reg, target } => {
                            if known_a == Some(AState::Reg(*reg)) {
                                known_a = None;
                            }
                            if *reg == 0 {
                                known_r0 = None;
                                a_matches_r0 = false;
                            }
                            record_edge_a(&mut incoming_a, target, &known_a);
                            out.push(item.clone());
                        }
                        Mcs51Inst::Raw { mnem, ops } => {
                            if mnem == "cjne" && ops.len() == 3 {
                                // `cjne` only modifies CY; `A` is preserved on both taken and fallthrough (#956).
                                record_edge_a(&mut incoming_a, ops[2].trim(), &known_a);
                                out.push(item.clone());
                                continue;
                            }
                            if mnem == "jmp" {
                                can_fallthrough = false;
                            }
                            // Handle `@r0` store/reload and `inc r0` / `dec r0` (#223).
                            if mnem == "mov"
                                && ops.len() == 2
                                && ops[0].eq_ignore_ascii_case("a")
                                && ops[1].eq_ignore_ascii_case("@r0")
                            {
                                if a_matches_r0 {
                                    changed = true;
                                    continue;
                                }
                                known_a = None;
                                a_matches_dptr = false;
                                a_matches_r0 = true;
                                out.push(item.clone());
                                continue;
                            }
                            if mnem == "mov"
                                && ops.len() == 2
                                && ops[0].eq_ignore_ascii_case("@r0")
                                && ops[1].eq_ignore_ascii_case("a")
                            {
                                a_matches_r0 = true;
                                out.push(item.clone());
                                continue;
                            }
                            if mnem == "inc" && ops.len() == 1 && ops[0].eq_ignore_ascii_case("r0")
                            {
                                known_r0 = known_r0.map(|v| v.wrapping_add(1));
                                a_matches_r0 = false;
                                if known_a == Some(AState::Reg(0)) {
                                    known_a = None;
                                }
                                out.push(item.clone());
                                continue;
                            }
                            if mnem == "dec" && ops.len() == 1 && ops[0].eq_ignore_ascii_case("r0")
                            {
                                known_r0 = known_r0.map(|v| v.wrapping_sub(1));
                                a_matches_r0 = false;
                                if known_a == Some(AState::Reg(0)) {
                                    known_a = None;
                                }
                                out.push(item.clone());
                                continue;
                            }
                            // Conservatively invalidate `A`, `DPTR`, and `R0` if touched.
                            if ops.iter().any(|o| {
                                let u = o.to_ascii_uppercase();
                                u.contains("XBUS_AUX") || u == "0XA2"
                            }) {
                                dptr_auto_inc = true;
                                known_dptr = None;
                                a_matches_dptr = false;
                            }
                            if ops.iter().any(|o| {
                                let u = o.to_ascii_uppercase();
                                matches!(u.as_str(), "DPL" | "DPH" | "DPTR")
                            }) {
                                known_dptr = None;
                                a_matches_dptr = false;
                            }
                            if ops.first().is_some_and(|o| {
                                let u = o.trim().to_ascii_uppercase();
                                u == "R0" || u == "PSW" || u == "0XD0" || u == "@R0" || u == "@R1"
                            }) || matches!(mnem.as_str(), "pop" | "xch" | "xchd" | "jmp")
                            {
                                if ops
                                    .first()
                                    .is_some_and(|o| o.trim().eq_ignore_ascii_case("@r0"))
                                {
                                    a_matches_r0 = false;
                                } else {
                                    known_r0 = None;
                                    a_matches_r0 = false;
                                }
                            }
                            if matches!(
                                mnem.as_str(),
                                "add"
                                    | "addc"
                                    | "subb"
                                    | "anl"
                                    | "orl"
                                    | "xrl"
                                    | "rl"
                                    | "rlc"
                                    | "rr"
                                    | "rrc"
                                    | "cpl"
                                    | "clr"
                                    | "setb"
                                    | "swap"
                                    | "inc"
                                    | "dec"
                                    | "mul"
                                    | "div"
                                    | "da"
                                    | "xch"
                                    | "xchd"
                                    | "movc"
                                    | "movx"
                                    | "mov"
                                    | "pop"
                            ) {
                                known_a = None;
                                a_matches_dptr = false;
                                a_matches_r0 = false;
                            }
                            out.push(item.clone());
                        }
                    }
                }
            }
        }
        *items = out;

        // Pass B: collapse `mov a, 0xS; mov 0xD, a` into `mov 0xD, 0xS` when `A` is immediately dead,
        // and eliminate consecutive dead IRAM stores (`mov 0xD, ...; mov 0xD, ...`).
        let mut out2 = Vec::with_capacity(items.len());
        let mut i = 0;
        while i < items.len() {
            if let (
                Some(Mcs51Item::Inst(Mcs51Inst::MovADirect(sa))),
                Some(Mcs51Item::Inst(Mcs51Inst::MovDirectA(da))),
            ) = (items.get(i), items.get(i + 1))
                && *sa < 0x80
                && *da < 0x80
                && items.get(i + 2).is_some_and(overwrites_a_unconditionally)
            {
                if sa != da {
                    out2.push(Mcs51Item::Inst(Mcs51Inst::MovDirectDirect(*da, *sa)));
                }
                i += 2;
                changed = true;
                continue;
            }
            // Redundant store-then-immediate-reload to the same Rn (`mov 0xD, rN; mov rN, 0xD`).
            if let (
                Some(Mcs51Item::Inst(Mcs51Inst::MovDirectRn(d1, r1))),
                Some(Mcs51Item::Inst(Mcs51Inst::MovRnDirect(r2, d2))),
            ) = (items.get(i), items.get(i + 1))
                && *d1 < 0x80
                && d1 == d2
                && r1 == r2
            {
                out2.push(items[i].clone());
                i += 2;
                changed = true;
                continue;
            }
            // Redundant 16-bit store-then-immediate-reload (`mov 0xD0, rA; mov 0xD1, rB; mov rA, 0xD0; mov rB, 0xD1`).
            if let (
                Some(Mcs51Item::Inst(Mcs51Inst::MovDirectRn(d0, ra))),
                Some(Mcs51Item::Inst(Mcs51Inst::MovDirectRn(d1, rb))),
                Some(Mcs51Item::Inst(Mcs51Inst::MovRnDirect(ra2, d02))),
                Some(Mcs51Item::Inst(Mcs51Inst::MovRnDirect(rb2, d12))),
            ) = (
                items.get(i),
                items.get(i + 1),
                items.get(i + 2),
                items.get(i + 3),
            ) && *d0 < 0x80
                && *d1 < 0x80
                && d0 != d1
                && ra != rb
                && d0 == d02
                && d1 == d12
                && ra == ra2
                && rb == rb2
            {
                out2.push(items[i].clone());
                out2.push(items[i + 1].clone());
                i += 4;
                changed = true;
                continue;
            }
            // Dead consecutive store to the same non-SFR IRAM byte.
            if let (Some(Mcs51Item::Inst(i1)), Some(Mcs51Item::Inst(i2))) =
                (items.get(i), items.get(i + 1))
                && let (Some(d1), Some(d2)) = (pure_iram_store_dst(i1), pure_iram_store_dst(i2))
                && d1 == d2
                && !inst_reads_direct(i2, d1)
            {
                i += 1;
                changed = true;
                continue;
            }
            out2.push(items[i].clone());
            i += 1;
        }
        *items = out2;

        // Pass C (#1065): backward liveness-based dead store elimination on function-private,
        // non-escaped direct IRAM (`0x08..0x7F`) frame slots.
        if private_mask != 0
            && dse::eliminate_dead_frame_stores_in_chunk(items, private_mask, known_fn_labels)
        {
            changed = true;
        }

        if !changed && items.len() == before_len {
            break;
        }
    }
}

fn overwrites_a_unconditionally(item: &Mcs51Item) -> bool {
    matches!(
        item,
        Mcs51Item::Inst(
            Mcs51Inst::MovADirect(_)
                | Mcs51Inst::MovAImm(_)
                | Mcs51Inst::MovARn(_)
                | Mcs51Inst::MovxADptr
                | Mcs51Inst::ClrA
        )
    )
}

fn pure_iram_store_dst(inst: &Mcs51Inst) -> Option<u8> {
    match inst {
        Mcs51Inst::MovDirectA(d)
        | Mcs51Inst::MovDirectRn(d, _)
        | Mcs51Inst::MovDirectImm(d, _)
        | Mcs51Inst::MovDirectDirect(d, _)
            if *d < 0x80 =>
        {
            Some(*d)
        }
        _ => None,
    }
}

fn inst_reads_direct(inst: &Mcs51Inst, addr: u8) -> bool {
    match inst {
        Mcs51Inst::MovDirectDirect(_, sa) => *sa == addr,
        _ => false,
    }
}

fn compute_label_addrs(items: &[Mcs51Item]) -> (Vec<u16>, HashMap<String, u16>) {
    let mut pc = 0u16;
    let mut pcs = Vec::with_capacity(items.len());
    let mut syms = HashMap::new();
    for item in items {
        pcs.push(pc);
        match item {
            Mcs51Item::Org(a) => {
                pc = *a;
            }
            Mcs51Item::Label(l) => {
                syms.insert(l.clone(), pc);
            }
            Mcs51Item::Db(v) => {
                pc = pc.wrapping_add(v.len() as u16);
            }
            Mcs51Item::Dw(v) => {
                pc = pc.wrapping_add((v.len() * 2) as u16);
            }
            Mcs51Item::Ds(n) => {
                pc = pc.wrapping_add(*n as u16);
            }
            Mcs51Item::Inst(inst) => {
                pc = pc.wrapping_add(inst_byte_size(inst));
            }
        }
    }
    (pcs, syms)
}

fn count_label_refs(items: &[Mcs51Item]) -> HashMap<String, usize> {
    let mut refs: HashMap<String, usize> = HashMap::new();
    for item in items {
        if let Mcs51Item::Inst(inst) = item {
            match inst {
                Mcs51Inst::Ljmp(t)
                | Mcs51Inst::Sjmp(t)
                | Mcs51Inst::Ajmp(t)
                | Mcs51Inst::Lcall(t)
                | Mcs51Inst::Acall(t)
                | Mcs51Inst::CondJump(_, t)
                | Mcs51Inst::BitJump { target: t, .. }
                | Mcs51Inst::DjnzDirect { target: t, .. }
                | Mcs51Inst::DjnzReg { target: t, .. } => {
                    *refs.entry(t.clone()).or_insert(0) += 1;
                }
                Mcs51Inst::Raw { ops, .. } => {
                    for op in ops {
                        let t = op.trim();
                        if !t.is_empty() && !t.starts_with('#') {
                            *refs.entry(t.to_string()).or_insert(0) += 1;
                        }
                    }
                }
                _ => {}
            }
        }
    }
    refs
}

/// Fixed-point branch and call relaxation:
/// 1. Folds conditional-jump-over-jump trampolines (`jz skip; ljmp target; skip:` -> `jnz target`)
///    and `djnz` trampolines when the real target is within `-128..=127` bytes.
/// 2. Shrinks `ljmp` -> `sjmp` (when within `±127` B).
/// 3. Shrinks remaining `ljmp` -> `ajmp` and `lcall` -> `acall` (when in the same 2 KB page).
pub fn relax_branches(items: &mut Vec<Mcs51Item>) {
    // Phase 1: relative-branch folding & `ljmp` -> `sjmp` to fixed point.
    for _ in 0..8 {
        let (pcs, syms) = compute_label_addrs(items);
        let refs = count_label_refs(items);
        let mut changed = false;
        let mut out = Vec::with_capacity(items.len());
        let mut i = 0;
        let mut in_jtab = false;

        while i < items.len() {
            match &items[i] {
                Mcs51Item::Label(l) => {
                    in_jtab = l.starts_with("__jtab_")
                        && !l.starts_with("__jtab_chk_")
                        && !l.starts_with("__jtab_def_");
                }
                Mcs51Item::Inst(Mcs51Inst::Ljmp(_)) => {}
                _ => {
                    in_jtab = false;
                }
            }
            // Pattern A: `jnb/jb bit, skip; ljmp/sjmp target; skip:` -> `jb/jnb bit, target`
            if let (
                Some(Mcs51Item::Inst(Mcs51Inst::BitJump {
                    bit,
                    set,
                    target: skip,
                })),
                Some(Mcs51Item::Inst(Mcs51Inst::Ljmp(real_t) | Mcs51Inst::Sjmp(real_t))),
                Some(Mcs51Item::Label(lbl)),
            ) = (items.get(i), items.get(i + 1), items.get(i + 2))
                && skip == lbl
                && refs.get(skip).copied().unwrap_or(0) == 1
                && let Some(&t_addr) = syms.get(real_t)
            {
                let end_pc = pcs[i].wrapping_add(3) as i32;
                let diff = (t_addr as i32) - end_pc;
                if (-120..=120).contains(&diff) {
                    out.push(Mcs51Item::Inst(Mcs51Inst::BitJump {
                        bit: bit.clone(),
                        set: !*set,
                        target: real_t.clone(),
                    }));
                    i += 3;
                    changed = true;
                    continue;
                }
            }

            // Pattern B: `jz/jnz/jc/jnc skip; ljmp/sjmp target; skip:` -> `inverted target`
            if let (
                Some(Mcs51Item::Inst(Mcs51Inst::CondJump(ck, skip))),
                Some(Mcs51Item::Inst(Mcs51Inst::Ljmp(real_t) | Mcs51Inst::Sjmp(real_t))),
                Some(Mcs51Item::Label(lbl)),
            ) = (items.get(i), items.get(i + 1), items.get(i + 2))
                && skip == lbl
                && refs.get(skip).copied().unwrap_or(0) == 1
                && let Some(&t_addr) = syms.get(real_t)
            {
                let end_pc = pcs[i].wrapping_add(2) as i32;
                let diff = (t_addr as i32) - end_pc;
                if (-120..=120).contains(&diff) {
                    out.push(Mcs51Item::Inst(Mcs51Inst::CondJump(
                        ck.invert(),
                        real_t.clone(),
                    )));
                    i += 3;
                    changed = true;
                    continue;
                }
            }

            // Pattern C: `djnz direct, go_nz; sjmp done; go_nz: ljmp/sjmp nz_bb; done:`
            if let (
                Some(Mcs51Item::Inst(Mcs51Inst::DjnzDirect {
                    direct,
                    target: go_nz,
                })),
                Some(Mcs51Item::Inst(Mcs51Inst::Sjmp(done_lbl))),
                Some(Mcs51Item::Label(l_go)),
                Some(Mcs51Item::Inst(Mcs51Inst::Ljmp(nz_t) | Mcs51Inst::Sjmp(nz_t))),
                Some(Mcs51Item::Label(l_done)),
            ) = (
                items.get(i),
                items.get(i + 1),
                items.get(i + 2),
                items.get(i + 3),
                items.get(i + 4),
            ) && go_nz == l_go
                && done_lbl == l_done
                && refs.get(go_nz).copied().unwrap_or(0) == 1
                && refs.get(done_lbl).copied().unwrap_or(0) == 1
                && let Some(&t_addr) = syms.get(nz_t)
            {
                let end_pc = pcs[i].wrapping_add(3) as i32;
                let diff = (t_addr as i32) - end_pc;
                if (-120..=120).contains(&diff) {
                    out.push(Mcs51Item::Inst(Mcs51Inst::DjnzDirect {
                        direct: *direct,
                        target: nz_t.clone(),
                    }));
                    i += 5;
                    changed = true;
                    continue;
                }
            }

            // Pattern C2 (#214): `cjne op0, op1, go_ne; sjmp done; go_ne: ljmp/sjmp real_ne; done:`
            // -> `cjne op0, op1, real_ne` when `real_ne` is within relative branch range.
            if let (
                Some(Mcs51Item::Inst(Mcs51Inst::Raw { mnem, ops })),
                Some(Mcs51Item::Inst(Mcs51Inst::Sjmp(done_lbl))),
                Some(Mcs51Item::Label(l_go)),
                Some(Mcs51Item::Inst(Mcs51Inst::Ljmp(real_ne) | Mcs51Inst::Sjmp(real_ne))),
                Some(Mcs51Item::Label(l_done)),
            ) = (
                items.get(i),
                items.get(i + 1),
                items.get(i + 2),
                items.get(i + 3),
                items.get(i + 4),
            ) && mnem == "cjne"
                && ops.len() == 3
                && ops[2] == *l_go
                && done_lbl == l_done
                && refs.get(l_go).copied().unwrap_or(0) == 1
                && refs.get(done_lbl).copied().unwrap_or(0) == 1
                && let Some(&t_addr) = syms.get(real_ne)
            {
                let end_pc = pcs[i].wrapping_add(3) as i32;
                let diff = (t_addr as i32) - end_pc;
                if (-120..=120).contains(&diff) {
                    out.push(Mcs51Item::Inst(Mcs51Inst::Raw {
                        mnem: "cjne".to_string(),
                        ops: vec![ops[0].clone(), ops[1].clone(), real_ne.clone()],
                    }));
                    i += 5;
                    changed = true;
                    continue;
                }
            }

            // Pattern C3 (#214): `cjne op0, op1, go_ne; ljmp/sjmp eq_t; go_ne: ljmp/sjmp real_ne`
            // -> `cjne op0, op1, real_ne; ljmp/sjmp eq_t` when `real_ne` is in range.
            if let (
                Some(Mcs51Item::Inst(Mcs51Inst::Raw { mnem, ops })),
                Some(Mcs51Item::Inst(Mcs51Inst::Ljmp(_) | Mcs51Inst::Sjmp(_))),
                Some(Mcs51Item::Label(l_go)),
                Some(Mcs51Item::Inst(Mcs51Inst::Ljmp(real_ne) | Mcs51Inst::Sjmp(real_ne))),
            ) = (
                items.get(i),
                items.get(i + 1),
                items.get(i + 2),
                items.get(i + 3),
            ) && mnem == "cjne"
                && ops.len() == 3
                && ops[2] == *l_go
                && refs.get(l_go).copied().unwrap_or(0) == 1
                && let Some(&t_addr) = syms.get(real_ne)
            {
                let end_pc = pcs[i].wrapping_add(3) as i32;
                let diff = (t_addr as i32) - end_pc;
                if (-120..=120).contains(&diff) {
                    out.push(Mcs51Item::Inst(Mcs51Inst::Raw {
                        mnem: "cjne".to_string(),
                        ops: vec![ops[0].clone(), ops[1].clone(), real_ne.clone()],
                    }));
                    out.push(items[i + 1].clone());
                    i += 4;
                    changed = true;
                    continue;
                }
            }

            // Pattern D: `ljmp target` -> `sjmp target` when within -124..=124 bytes
            // (never shrink fixed 3-byte `ljmp` entries inside `__jtab_*` jump tables).
            if !in_jtab
                && let Mcs51Item::Inst(Mcs51Inst::Ljmp(target)) = &items[i]
                && let Some(&t_addr) = syms.get(target)
            {
                let end_pc = pcs[i].wrapping_add(2) as i32;
                let diff = (t_addr as i32) - end_pc;
                if (-124..=124).contains(&diff) {
                    out.push(Mcs51Item::Inst(Mcs51Inst::Sjmp(target.clone())));
                    i += 1;
                    changed = true;
                    continue;
                }
            }

            out.push(items[i].clone());
            i += 1;
        }
        *items = out;
        if !changed {
            break;
        }
    }

    // Phase 2: `ljmp` -> `ajmp` and `lcall` -> `acall` within the same 2 KB page.
    // Re-verify after shrinking because moving an instruction across a 2 KB page boundary
    // could invalidate an earlier `ajmp`/`acall` (revert any invalidated one to `ljmp`/`lcall`).
    let mut locked_long: HashSet<usize> = HashSet::new();
    for _ in 0..8 {
        let (pcs, syms) = compute_label_addrs(items);
        let mut changed = false;
        let mut in_jtab = false;
        for (idx, item) in items.iter_mut().enumerate() {
            match item {
                Mcs51Item::Label(l) => {
                    in_jtab = l.starts_with("__jtab_")
                        && !l.starts_with("__jtab_chk_")
                        && !l.starts_with("__jtab_def_");
                }
                Mcs51Item::Inst(Mcs51Inst::Ljmp(target))
                    if !in_jtab && !locked_long.contains(&idx) =>
                {
                    if let Some(&t_addr) = syms.get(target) {
                        let next_pc = pcs[idx].wrapping_add(2);
                        if (t_addr & 0xF800) == (next_pc & 0xF800) {
                            *item = Mcs51Item::Inst(Mcs51Inst::Ajmp(target.clone()));
                            changed = true;
                        }
                    }
                }
                Mcs51Item::Inst(Mcs51Inst::Ljmp(_)) => {}
                Mcs51Item::Inst(Mcs51Inst::Lcall(target)) if !locked_long.contains(&idx) => {
                    in_jtab = false;
                    if let Some(&t_addr) = syms.get(target) {
                        let next_pc = pcs[idx].wrapping_add(2);
                        if (t_addr & 0xF800) == (next_pc & 0xF800) {
                            *item = Mcs51Item::Inst(Mcs51Inst::Acall(target.clone()));
                            changed = true;
                        }
                    }
                }
                _ => {
                    in_jtab = false;
                }
            }
        }
        // Validate every `ajmp`/`acall` after shrinking; revert and lock any that crossed a page.
        let (pcs2, syms2) = compute_label_addrs(items);
        for (idx, item) in items.iter_mut().enumerate() {
            match item {
                Mcs51Item::Inst(Mcs51Inst::Ajmp(target)) => {
                    if let Some(&t_addr) = syms2.get(target) {
                        let next_pc = pcs2[idx].wrapping_add(2);
                        if (t_addr & 0xF800) != (next_pc & 0xF800) {
                            *item = Mcs51Item::Inst(Mcs51Inst::Ljmp(target.clone()));
                            locked_long.insert(idx);
                            changed = true;
                        }
                    }
                }
                Mcs51Item::Inst(Mcs51Inst::Acall(target)) => {
                    if let Some(&t_addr) = syms2.get(target) {
                        let next_pc = pcs2[idx].wrapping_add(2);
                        if (t_addr & 0xF800) != (next_pc & 0xF800) {
                            *item = Mcs51Item::Inst(Mcs51Inst::Lcall(target.clone()));
                            locked_long.insert(idx);
                            changed = true;
                        }
                    }
                }
                _ => {}
            }
        }
        if !changed {
            break;
        }
    }
}

/// Formats a typed LIR stream back into MCS-51 assembly text.
pub fn format_lir(items: &[Mcs51Item]) -> String {
    let mut out = String::from("; Aun MCS-51 / WCH CH559 generated assembly\n");
    for item in items {
        match item {
            Mcs51Item::Org(a) => writeln!(out, ".org 0x{a:04X}").unwrap(),
            Mcs51Item::Label(l) => writeln!(out, "{l}:").unwrap(),
            Mcs51Item::Db(v) => writeln!(out, "    .db {}", v.join(", ")).unwrap(),
            Mcs51Item::Dw(v) => writeln!(out, "    .dw {}", v.join(", ")).unwrap(),
            Mcs51Item::Ds(n) => writeln!(out, "    .ds {n}").unwrap(),
            Mcs51Item::Inst(inst) => format_inst(&mut out, inst),
        }
    }
    out
}

fn format_inst(out: &mut String, inst: &Mcs51Inst) {
    match inst {
        Mcs51Inst::MovDptrImm(e) => writeln!(out, "    mov dptr, #{e}").unwrap(),
        Mcs51Inst::MovADirect(d) => writeln!(out, "    mov a, 0x{d:02X}").unwrap(),
        Mcs51Inst::MovDirectA(d) => writeln!(out, "    mov 0x{d:02X}, a").unwrap(),
        Mcs51Inst::MovAImm(v) => writeln!(out, "    mov a, #0x{v:02X}").unwrap(),
        Mcs51Inst::MovARn(r) => writeln!(out, "    mov a, r{r}").unwrap(),
        Mcs51Inst::MovRnA(r) => writeln!(out, "    mov r{r}, a").unwrap(),
        Mcs51Inst::MovRnDirect(r, d) => writeln!(out, "    mov r{r}, 0x{d:02X}").unwrap(),
        Mcs51Inst::MovDirectRn(d, r) => writeln!(out, "    mov 0x{d:02X}, r{r}").unwrap(),
        Mcs51Inst::MovDirectImm(d, v) => writeln!(out, "    mov 0x{d:02X}, #0x{v:02X}").unwrap(),
        Mcs51Inst::MovDirectDirect(d, s) => writeln!(out, "    mov 0x{d:02X}, 0x{s:02X}").unwrap(),
        Mcs51Inst::MovRnImm(r, e) => writeln!(out, "    mov r{r}, #{e}").unwrap(),
        Mcs51Inst::MovxADptr => writeln!(out, "    movx a, @dptr").unwrap(),
        Mcs51Inst::MovxDptrA => writeln!(out, "    movx @dptr, a").unwrap(),
        Mcs51Inst::MovxDptr1IncA => writeln!(out, "    movx @dptr1++, a").unwrap(),
        Mcs51Inst::ClrA => writeln!(out, "    clr a").unwrap(),
        Mcs51Inst::IncDptr => writeln!(out, "    inc dptr").unwrap(),
        Mcs51Inst::Ljmp(t) => writeln!(out, "    ljmp {t}").unwrap(),
        Mcs51Inst::Sjmp(t) => writeln!(out, "    sjmp {t}").unwrap(),
        Mcs51Inst::Ajmp(t) => writeln!(out, "    ajmp {t}").unwrap(),
        Mcs51Inst::Lcall(t) => writeln!(out, "    lcall {t}").unwrap(),
        Mcs51Inst::Acall(t) => writeln!(out, "    acall {t}").unwrap(),
        Mcs51Inst::CondJump(ck, t) => writeln!(out, "    {} {t}", ck.mnem()).unwrap(),
        Mcs51Inst::BitJump { bit, set, target } => {
            let m = if *set { "jb" } else { "jnb" };
            writeln!(out, "    {m} {bit}, {target}").unwrap();
        }
        Mcs51Inst::DjnzDirect { direct, target } => {
            writeln!(out, "    djnz 0x{direct:02X}, {target}").unwrap();
        }
        Mcs51Inst::DjnzReg { reg, target } => writeln!(out, "    djnz r{reg}, {target}").unwrap(),
        Mcs51Inst::Ret => writeln!(out, "    ret").unwrap(),
        Mcs51Inst::Reti => writeln!(out, "    reti").unwrap(),
        Mcs51Inst::Raw { mnem, ops } => {
            if ops.is_empty() {
                writeln!(out, "    {mnem}").unwrap();
            } else {
                writeln!(out, "    {mnem} {}", ops.join(", ")).unwrap();
            }
        }
    }
}

#[derive(Debug, Clone, Copy, Default)]
struct RegClobbers {
    acc: bool,
    b: bool,
    dptr: bool,
}

impl RegClobbers {
    const ALL: Self = Self {
        acc: true,
        b: true,
        dptr: true,
    };

    fn merge(&mut self, other: Self) -> bool {
        let mut changed = false;
        if other.acc && !self.acc {
            self.acc = true;
            changed = true;
        }
        if other.b && !self.b {
            self.b = true;
            changed = true;
        }
        if other.dptr && !self.dptr {
            self.dptr = true;
            changed = true;
        }
        changed
    }
}

fn mark_direct_clobber(da: u8, c: &mut RegClobbers) {
    match da {
        0xE0 => c.acc = true,
        0xF0 => c.b = true,
        0x82 | 0x83 | 0xA2 => c.dptr = true,
        _ => {}
    }
}

fn mark_op_clobber(op: &str, c: &mut RegClobbers) {
    let u = op.trim().to_ascii_uppercase();
    match u.as_str() {
        "A" | "ACC" | "0XE0" => c.acc = true,
        "B" | "0XF0" => c.b = true,
        "DPL" | "DPH" | "DPTR" | "0X82" | "0X83" | "XBUS_AUX" | "0XA2" => c.dptr = true,
        _ => {
            if let Some(da) = parse_u8_hex_or_dec(&u) {
                mark_direct_clobber(da, c);
                if (0xE0..=0xE7).contains(&da) {
                    c.acc = true;
                } else if (0xF0..=0xF7).contains(&da) {
                    c.b = true;
                }
            }
        }
    }
}

fn inst_reg_clobbers(inst: &Mcs51Inst) -> (RegClobbers, Option<&str>) {
    let mut c = RegClobbers::default();
    match inst {
        Mcs51Inst::MovDptrImm(_)
        | Mcs51Inst::MovxDptrA
        | Mcs51Inst::MovxDptr1IncA
        | Mcs51Inst::IncDptr => {
            c.dptr = true;
        }
        Mcs51Inst::MovADirect(_)
        | Mcs51Inst::MovAImm(_)
        | Mcs51Inst::MovARn(_)
        | Mcs51Inst::ClrA => {
            c.acc = true;
        }
        Mcs51Inst::MovDirectA(d)
        | Mcs51Inst::MovDirectRn(d, _)
        | Mcs51Inst::MovDirectImm(d, _)
        | Mcs51Inst::MovDirectDirect(d, _) => {
            mark_direct_clobber(*d, &mut c);
        }
        Mcs51Inst::MovxADptr => {
            c.acc = true;
            c.dptr = true;
        }
        Mcs51Inst::Lcall(t) | Mcs51Inst::Acall(t) => {
            return (c, Some(t.as_str()));
        }
        Mcs51Inst::MovRnA(_)
        | Mcs51Inst::MovRnDirect(_, _)
        | Mcs51Inst::MovRnImm(_, _)
        | Mcs51Inst::Ljmp(_)
        | Mcs51Inst::Sjmp(_)
        | Mcs51Inst::Ajmp(_)
        | Mcs51Inst::CondJump(_, _)
        | Mcs51Inst::BitJump { .. }
        | Mcs51Inst::DjnzDirect { .. }
        | Mcs51Inst::DjnzReg { .. }
        | Mcs51Inst::Ret
        | Mcs51Inst::Reti => {}
        Mcs51Inst::Raw { mnem, ops } => match mnem.as_str() {
            "mul" | "div" => {
                c.acc = true;
                c.b = true;
            }
            "movc" => {
                c.acc = true;
            }
            "movx" => {
                c.acc = true;
                c.dptr = true;
            }
            "add" | "addc" | "subb" | "rl" | "rlc" | "rr" | "rrc" | "swap" | "da" => {
                c.acc = true;
            }
            "xch" | "xchd" => {
                c.acc = true;
                if let Some(op1) = ops.get(1) {
                    mark_op_clobber(op1, &mut c);
                }
            }
            "anl" | "orl" | "xrl" | "inc" | "dec" | "clr" | "cpl" | "setb" | "mov" | "pop" => {
                if let Some(op0) = ops.first() {
                    mark_op_clobber(op0, &mut c);
                }
            }
            "cjne" | "push" | "nop" => {}
            "jmp" if ops.len() == 1 && ops[0].trim().eq_ignore_ascii_case("@a+dptr") => {}
            _ => {
                c = RegClobbers::ALL;
            }
        },
    }
    (c, None)
}

fn is_push_of(item: Option<&Mcs51Item>, reg: &str) -> bool {
    matches!(
        item,
        Some(Mcs51Item::Inst(Mcs51Inst::Raw { mnem, ops }))
            if mnem == "push" && ops.len() == 1 && ops[0].eq_ignore_ascii_case(reg)
    )
}

fn is_pop_of(item: Option<&Mcs51Item>, reg: &str) -> bool {
    matches!(
        item,
        Some(Mcs51Item::Inst(Mcs51Inst::Raw { mnem, ops }))
            if mnem == "pop" && ops.len() == 1 && ops[0].eq_ignore_ascii_case(reg)
    )
}

/// Omits unused `acc`, `b`, and `dpl`/`dph` register saves/restores from ISR prologues
/// and epilogues after scanning each ISR body and its transitive callees (#215).
pub fn prune_unused_isr_saves(program: &aun_ir::IrProgram, items: &mut Vec<Mcs51Item>) {
    let mut isr_labels: HashSet<String> = HashSet::new();
    let mut fn_labels: HashSet<String> = HashSet::new();
    for f in &program.functions {
        if f.is_test || f.blocks.is_empty() {
            continue;
        }
        let lbl = crate::codegen::fn_label(program, f.id);
        if program.is_isr_root(f) {
            isr_labels.insert(lbl.clone());
        }
        fn_labels.insert(lbl);
    }
    if isr_labels.is_empty() {
        return;
    }

    // Identify top-level labels (user functions, naked bodies, runtime helpers).
    let mut top_labels: HashSet<String> = fn_labels.clone();
    for (&ext_id, body) in &program.naked_bodies {
        let lbl = body
            .export_name
            .clone()
            .unwrap_or_else(|| format!("_{}", program.externs[ext_id as usize].name));
        top_labels.insert(lbl);
    }
    for item in items.iter() {
        if let Mcs51Item::Label(l) = item
            && l.starts_with("__aun_")
            && !matches!(l.as_str(), "__aun_start" | "__aun_halt")
        {
            top_labels.insert(l.clone());
        }
    }

    // Track ISR prologue/epilogue save/restore item indices so they are excluded from clobber
    // analysis and can be selectively removed.
    #[derive(Default)]
    struct IsrSaves {
        acc: Vec<usize>,
        b: Vec<usize>,
        dptr: Vec<usize>,
    }
    let mut isr_saves: HashMap<String, IsrSaves> = HashMap::new();
    let mut excluded_indices: HashSet<usize> = HashSet::new();

    let mut cur_fn: Option<String> = None;
    for i in 0..items.len() {
        match &items[i] {
            Mcs51Item::Org(_) | Mcs51Item::Db(_) | Mcs51Item::Dw(_) | Mcs51Item::Ds(_) => {
                cur_fn = None;
            }
            Mcs51Item::Label(l) => {
                if top_labels.contains(l) {
                    cur_fn = Some(l.clone());
                    if isr_labels.contains(l)
                        && is_push_of(items.get(i + 1), "psw")
                        && is_push_of(items.get(i + 2), "acc")
                        && is_push_of(items.get(i + 3), "b")
                        && is_push_of(items.get(i + 4), "dpl")
                        && is_push_of(items.get(i + 5), "dph")
                    {
                        let entry = isr_saves.entry(l.clone()).or_default();
                        entry.acc.push(i + 2);
                        entry.b.push(i + 3);
                        entry.dptr.push(i + 4);
                        entry.dptr.push(i + 5);
                        excluded_indices.extend([i + 1, i + 2, i + 3, i + 4, i + 5]);
                    }
                } else if l.starts_with("__g_") {
                    cur_fn = None;
                }
            }
            Mcs51Item::Inst(Mcs51Inst::Reti) => {
                if let Some(ref fname) = cur_fn
                    && isr_labels.contains(fname)
                    && i >= 5
                    && is_pop_of(items.get(i - 5), "dph")
                    && is_pop_of(items.get(i - 4), "dpl")
                    && is_pop_of(items.get(i - 3), "b")
                    && is_pop_of(items.get(i - 2), "acc")
                    && is_pop_of(items.get(i - 1), "psw")
                {
                    let entry = isr_saves.entry(fname.clone()).or_default();
                    entry.dptr.push(i - 5);
                    entry.dptr.push(i - 4);
                    entry.b.push(i - 3);
                    entry.acc.push(i - 2);
                    excluded_indices.extend([i - 5, i - 4, i - 3, i - 2, i - 1]);
                }
            }
            _ => {}
        }
    }

    // Compute direct clobbers and call edges per top-level function/helper.
    let mut clobbers: HashMap<String, RegClobbers> = HashMap::new();
    let mut callees: HashMap<String, Vec<String>> = HashMap::new();
    let mut cur_fn: Option<String> = None;
    for (i, item) in items.iter().enumerate() {
        match item {
            Mcs51Item::Org(_) | Mcs51Item::Db(_) | Mcs51Item::Dw(_) | Mcs51Item::Ds(_) => {
                cur_fn = None;
            }
            Mcs51Item::Label(l) => {
                if top_labels.contains(l) {
                    cur_fn = Some(l.clone());
                    clobbers.entry(l.clone()).or_default();
                } else if l.starts_with("__g_") {
                    cur_fn = None;
                } else if l.contains("icall_ret")
                    && let Some(ref fname) = cur_fn
                {
                    // Indirect call (`push` + `ret` returning to `__icall_ret_*`): conservatively
                    // assume the target may clobber all caller-saved registers.
                    clobbers
                        .entry(fname.clone())
                        .or_default()
                        .merge(RegClobbers::ALL);
                }
            }
            Mcs51Item::Inst(inst) => {
                if excluded_indices.contains(&i) {
                    continue;
                }
                if let Some(ref fname) = cur_fn {
                    let (c, call_target) = inst_reg_clobbers(inst);
                    clobbers.entry(fname.clone()).or_default().merge(c);
                    if let Some(target) = call_target {
                        if top_labels.contains(target) {
                            callees
                                .entry(fname.clone())
                                .or_default()
                                .push(target.to_string());
                        } else {
                            // Unknown external callee: conservatively preserve all registers.
                            clobbers
                                .entry(fname.clone())
                                .or_default()
                                .merge(RegClobbers::ALL);
                        }
                    }
                }
            }
        }
    }

    // Fixed-point transitive propagation over the call graph.
    let fn_keys: Vec<String> = clobbers.keys().cloned().collect();
    for _ in 0..fn_keys.len().max(1) {
        let mut changed = false;
        for f in &fn_keys {
            if let Some(targets) = callees.get(f) {
                let mut combined = *clobbers.get(f).unwrap();
                for t in targets {
                    if let Some(&tc) = clobbers.get(t) {
                        combined.merge(tc);
                    } else {
                        combined.merge(RegClobbers::ALL);
                    }
                }
                if clobbers.get_mut(f).unwrap().merge(combined) {
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }

    let mut remove: HashSet<usize> = HashSet::new();
    for (isr, saves) in &isr_saves {
        let c = clobbers.get(isr).copied().unwrap_or(RegClobbers::ALL);
        if !c.b {
            remove.extend(&saves.b);
        }
        if !c.dptr {
            remove.extend(&saves.dptr);
        }
        if !c.acc {
            remove.extend(&saves.acc);
        }
    }
    if remove.is_empty() {
        return;
    }
    let mut idx = 0usize;
    items.retain(|_| {
        let keep = !remove.contains(&idx);
        idx += 1;
        keep
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn adjacent_xdata_access_respects_dptr_clobbers() {
        let mut items = parse_lir(
            "main:\n mov dptr, #0x00ff\n movx @dptr, a\n mov dptr, #0x0100\n movx a, @dptr\n mov 0x82, a\n mov dptr, #0x0101\n movx @dptr, a\n ret\n",
        );
        peephole_optimize(&mut items);
        let out = format_lir(&items);
        assert_eq!(out.matches("inc dptr").count(), 1, "{out}");
        assert!(
            out.contains("mov dptr, #0x0101") && out.contains("movx a, @dptr"),
            "{out}"
        );
    }

    #[test]
    fn issue220_peephole_elides_non_volatile_movx_reload_and_keeps_volatile() {
        let asm = "\
main:
    mov a, 0x22
    mov dptr, #0x0100
    movx @dptr, a
    mov dptr, #0x0100
    movx a, @dptr
    anl a, #0x0F
    mov dptr, #0x2446
    movx @dptr, a
    movx a, @dptr ; volatile
    ret
";
        let mut items = parse_lir(asm);
        peephole_optimize(&mut items);
        let out = format_lir(&items);
        let movx_reads = out.matches("movx a, @dptr").count();
        assert_eq!(
            movx_reads, 1,
            "expected non-volatile movx reload removed and volatile reload preserved:\n{out}"
        );
    }

    #[test]
    fn issue223_idata_r0_tracking_and_store_reload_peephole() {
        let asm = "\
main:
    mov a, 0x28
    mov r0, #0x81
    mov @r0, a
    mov r0, #0x81
    mov a, @r0
    mov 0x7C, a
    mov r0, #0x8F
    mov a, @r0
    mov 0x4D, a
    mov r0, #0x90
    mov a, @r0
    mov 0x4E, a
    mov r0, #0x8F
    mov a, @r0
    mov 0x4F, a
    ret
";
        let mut items = parse_lir(asm);
        peephole_optimize(&mut items);
        let out = format_lir(&items);
        assert_eq!(
            out.matches("mov r0, #0x81").count(),
            1,
            "expected duplicate mov r0, #0x81 eliminated:\n{out}"
        );
        assert_eq!(
            out.matches("mov a, @r0").count(),
            3,
            "expected store-then-reload mov a, @r0 eliminated:\n{out}"
        );
        assert!(
            out.contains("inc r0") && out.contains("dec r0"),
            "expected sequential mov r0, #0x90 / #0x8F folded to inc/dec r0:\n{out}"
        );
    }

    #[test]
    fn peephole_invalidates_dynamic_r0_on_direct_write_and_bit_ops() {
        // When r0 is unknown (e.g. dynamic pointer), writing to direct IRAM 0x30 may alias @r0,
        // so the subsequent `mov a, @r0` must NOT be elided. Similarly, `setb 0x00` mutates
        // bit-addressable IRAM 0x20, so reloading `mov a, 0x20` must NOT be elided.
        let asm = "\
main:
    mov a, @r0
    mov 0x30, #0x55
    mov a, @r0
    mov 0x20, a
    setb 0x00
    mov a, 0x20
    ret
";
        let mut items = parse_lir(asm);
        peephole_optimize(&mut items);
        let out = format_lir(&items);
        assert_eq!(
            out.matches("mov a, @r0").count(),
            2,
            "expected dynamic @r0 reload preserved after direct IRAM write:\n{out}"
        );
        assert_eq!(
            out.matches("mov a, 0x20").count(),
            1,
            "expected mov a, 0x20 preserved after setb 0x00:\n{out}"
        );
    }

    #[test]
    fn prune_unused_isr_saves_keeps_all_regs_across_call_indirect() {
        let mut prog = aun_ir::IrProgram::default();
        prog.functions.push(aun_ir::IrFunction {
            id: 0,
            name: "on_t0".to_string(),
            is_pub: false,
            inline_hint: aun_ir::InlineHint::Auto,
            is_hot: false,
            param_count: 0,
            locals: Vec::new(),
            ret_ty: aun_ir::IrType::Unit,
            is_test: false,
            expected_panic: None,
            is_reentrant: false,
            interrupt_source: Some("Timer0".to_string()),
            isr_using: None,
            allow_regs: Vec::new(),
            requires_banks: Vec::new(),
            requires_di: false,
            overlay_state: None,
            owner_state: None,
            mock_target: None,
            export_name: None,
            cycle_budget: None,
            loop_bounds: std::collections::HashMap::new(),
            branch_hints: std::collections::HashMap::new(),
            unroll_hints: Default::default(),
            blocks: vec![aun_ir::BasicBlock::default()],
            next_val: 0,
            ..Default::default()
        });
        let asm = "\
_on_t0:
    push psw
    push acc
    push b
    push dpl
    push dph
    mov a, #lo(__icall_ret_0)
    push acc
    mov a, #hi(__icall_ret_0)
    push acc
    push 0x30
    push 0x31
    ret
__icall_ret_0:
    pop dph
    pop dpl
    pop b
    pop acc
    pop psw
    reti
";
        let mut items = parse_lir(asm);
        prune_unused_isr_saves(&prog, &mut items);
        let out = format_lir(&items);
        assert!(
            out.contains("push b") && out.contains("pop b"),
            "b save pruned:\n{out}"
        );
        assert!(
            out.contains("push dpl") && out.contains("pop dpl"),
            "dpl save pruned:\n{out}"
        );
        assert!(
            out.contains("push acc") && out.contains("pop acc"),
            "acc save pruned:\n{out}"
        );
    }
}
