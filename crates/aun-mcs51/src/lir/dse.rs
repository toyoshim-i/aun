//! Backward liveness-based dead store elimination for function-private MCS-51 direct IRAM
//! (`0x08..0x7F`) frame slots (#1065).
//!
//! After Pass A (`known_a` reload forwarding) eliminates redundant `mov a, 0xXX` reloads, the
//! preceding `mov 0xXX, a` (or `mov 0xXX, rN` / `#imm` / `0xYY`) spill to a function's private
//! non-escaped *Uchiguri* frame slot often becomes completely unread before the next overwrite or
//! function return. Because direct IRAM has at most 128 bytes (`0x00..0x7F`), exact CFG backward
//! liveness fits in a single `u128` bitmask per basic block.

use super::{Mcs51Inst, Mcs51Item, parse_u8_hex_or_dec};
use std::collections::{HashMap, HashSet};

/// Bitmask covering bit-addressable IRAM bytes `0x20..=0x2F`.
const BIT_IRAM_MASK: u128 = 0xFFFFu128 << 0x20;

#[derive(Clone, Copy)]
struct InstEffect {
    /// Private IRAM bytes read by this instruction (masked to `private_mask`).
    reads: u128,
    /// Private IRAM byte unconditionally overwritten if this is a deletable pure store.
    pure_store_dst: u128,
    /// Private IRAM byte unconditionally overwritten even if the instruction itself cannot be deleted.
    always_kill: u128,
}

impl InstEffect {
    const NONE: Self = Self {
        reads: 0,
        pure_store_dst: 0,
        always_kill: 0,
    };

    const fn read_all(mask: u128) -> Self {
        Self {
            reads: mask,
            pure_store_dst: 0,
            always_kill: 0,
        }
    }
}

struct BasicBlock {
    /// Inclusive item indices `[start..end)` inside the function's item slice.
    start: usize,
    end: usize,
    succs: Vec<usize>,
    /// Bits conservatively live upon leaving the function from this block (`0` for normal `ret`/`reti`).
    exit_live: u128,
}

/// Eliminates dead stores to `private_mask` (a bitmask of function-private, non-escaped direct
/// IRAM bytes in `0x08..0x7F`) within a single function's LIR item slice.
///
/// Returns `true` if one or more instructions were removed.
pub(super) fn eliminate_dead_frame_stores_in_chunk(
    items: &mut Vec<Mcs51Item>,
    private_mask: u128,
    known_fn_labels: &HashSet<String>,
) -> bool {
    // Restrict strictly to non-bank0 direct IRAM (`0x08..0x7F`).
    let private_mask = private_mask & !0xFFu128;
    if private_mask == 0 || items.is_empty() {
        return false;
    }

    // Refuse chunks containing raw data/org directives (not a plain function body).
    if items.iter().any(|it| {
        matches!(
            it,
            Mcs51Item::Org(_) | Mcs51Item::Db(_) | Mcs51Item::Dw(_) | Mcs51Item::Ds(_)
        )
    }) {
        return false;
    }

    // Partition `items` into basic blocks.
    let mut bb_starts: Vec<usize> = vec![0];
    for (idx, item) in items.iter().enumerate() {
        match item {
            Mcs51Item::Label(_) if idx > 0 => bb_starts.push(idx),
            Mcs51Item::Inst(inst) if is_terminator(inst) && idx + 1 < items.len() => {
                bb_starts.push(idx + 1);
            }
            _ => {}
        }
    }
    bb_starts.sort_unstable();
    bb_starts.dedup();

    let n_bbs = bb_starts.len();
    let mut label_to_bb: HashMap<&str, usize> = HashMap::new();
    let mut label_to_item: HashMap<&str, usize> = HashMap::new();
    let mut item_to_bb: Vec<usize> = vec![0; items.len()];
    let mut icall_ret_bbs: HashSet<usize> = HashSet::new();

    for (bi, &start) in bb_starts.iter().enumerate() {
        let end = bb_starts.get(bi + 1).copied().unwrap_or(items.len());
        for (idx, item) in items.iter().enumerate().take(end).skip(start) {
            item_to_bb[idx] = bi;
            if let Mcs51Item::Label(l) = item {
                label_to_bb.insert(l.as_str(), bi);
                label_to_item.insert(l.as_str(), idx);
                if l.contains("icall_ret") {
                    icall_ret_bbs.insert(bi);
                }
            }
        }
    }

    // Build CFG edges and per-block exit liveness.
    let mut blocks: Vec<BasicBlock> = Vec::with_capacity(n_bbs);
    let mut reached_icall_rets: HashSet<usize> = HashSet::new();

    for (bi, &start) in bb_starts.iter().enumerate() {
        let end = bb_starts.get(bi + 1).copied().unwrap_or(items.len());
        let mut succs: Vec<usize> = Vec::new();
        let mut exit_live = 0u128;

        let last_inst = items[start..end].iter().rev().find_map(|it| match it {
            Mcs51Item::Inst(inst) => Some(inst),
            _ => None,
        });

        let add_target = |succs: &mut Vec<usize>, exit_live: &mut u128, target: &str| {
            let t = target.trim();
            if t == "$" {
                succs.push(bi);
            } else if let Some(&dst) = label_to_bb.get(t) {
                succs.push(dst);
            } else if known_fn_labels.contains(t) {
                // Tail-jump into another function: private frame is dead on exit.
            } else {
                *exit_live = private_mask;
            }
        };

        match last_inst {
            None => {
                if bi + 1 < n_bbs {
                    succs.push(bi + 1);
                } else {
                    exit_live = private_mask;
                }
            }
            Some(Mcs51Inst::Ljmp(t) | Mcs51Inst::Sjmp(t) | Mcs51Inst::Ajmp(t)) => {
                add_target(&mut succs, &mut exit_live, t);
            }
            Some(
                Mcs51Inst::CondJump(_, t)
                | Mcs51Inst::BitJump { target: t, .. }
                | Mcs51Inst::DjnzDirect { target: t, .. }
                | Mcs51Inst::DjnzReg { target: t, .. },
            ) => {
                if bi + 1 < n_bbs {
                    succs.push(bi + 1);
                } else {
                    exit_live = private_mask;
                }
                add_target(&mut succs, &mut exit_live, t);
            }
            Some(Mcs51Inst::Ret) => {
                // Indirect calls (`CallIndirect`) push `#lo(__icall_ret_N)` / `#hi(...)` and
                // execute `ret` to jump to the callee, resuming at `__icall_ret_N:`.
                if let Some(ret_lbl) = find_icall_ret_target(&items[start..end], &label_to_bb) {
                    let dst = label_to_bb[ret_lbl];
                    succs.push(dst);
                    reached_icall_rets.insert(dst);
                } else if bi + 1 < n_bbs
                    && icall_ret_bbs.contains(&(bi + 1))
                    && block_pushes_stack(&items[start..end])
                {
                    succs.push(bi + 1);
                    reached_icall_rets.insert(bi + 1);
                }
                // Otherwise normal function return: `exit_live = 0`.
            }
            Some(Mcs51Inst::Reti) => {
                // Normal ISR exit: `exit_live = 0`.
            }
            Some(Mcs51Inst::Raw { mnem, ops }) if mnem == "cjne" && ops.len() == 3 => {
                if bi + 1 < n_bbs {
                    succs.push(bi + 1);
                } else {
                    exit_live = private_mask;
                }
                add_target(&mut succs, &mut exit_live, &ops[2]);
            }
            Some(Mcs51Inst::Raw { mnem, ops }) if mnem == "jbc" && ops.len() == 2 => {
                if bi + 1 < n_bbs {
                    succs.push(bi + 1);
                } else {
                    exit_live = private_mask;
                }
                add_target(&mut succs, &mut exit_live, &ops[1]);
            }
            Some(Mcs51Inst::Raw { mnem, ops }) if mnem == "jmp" => {
                // Resolve `mov dptr, #__jtab_N; jmp @a+dptr` jump tables precisely; bail out on
                // any other indirect jump so we never miss an edge.
                let is_jtab = ops.len() == 1 && ops[0].trim().eq_ignore_ascii_case("@a+dptr");
                if !is_jtab {
                    return false;
                }
                let Some(tbl_lbl) = items[start..end].iter().rev().find_map(|it| match it {
                    Mcs51Item::Inst(Mcs51Inst::MovDptrImm(lbl)) => Some(lbl.trim()),
                    _ => None,
                }) else {
                    return false;
                };
                let Some(&tbl_item_idx) = label_to_item.get(tbl_lbl) else {
                    return false;
                };
                let mut found_entry = false;
                for (j, it) in items.iter().enumerate().skip(tbl_item_idx + 1) {
                    if matches!(
                        it,
                        Mcs51Item::Inst(
                            Mcs51Inst::Ljmp(_) | Mcs51Inst::Sjmp(_) | Mcs51Inst::Ajmp(_)
                        )
                    ) {
                        succs.push(item_to_bb[j]);
                        found_entry = true;
                    } else {
                        break;
                    }
                }
                if !found_entry {
                    return false;
                }
            }
            Some(_) => {
                if bi + 1 < n_bbs {
                    succs.push(bi + 1);
                } else {
                    exit_live = private_mask;
                }
            }
        }

        blocks.push(BasicBlock {
            start,
            end,
            succs,
            exit_live,
        });
    }

    // If any `__icall_ret_*` label was not linked from its fake `ret`, bail out safely.
    if icall_ret_bbs
        .iter()
        .any(|b| !reached_icall_rets.contains(b))
    {
        return false;
    }

    // Precompute per-item effects using a simple intra-BB `r0` constant tracker so `IData`
    // (`0x80..0xFF`) indirect accesses via `@r0` do not falsely alias `Data` (`0x08..0x7F`).
    let mut effects: Vec<InstEffect> = vec![InstEffect::NONE; items.len()];
    for bb in &blocks {
        let mut r0_const: Option<u8> = None;
        for idx in bb.start..bb.end {
            let Mcs51Item::Inst(inst) = &items[idx] else {
                continue;
            };
            let r0_is_idata = r0_const.is_some_and(|v| v >= 0x80);
            effects[idx] = inst_effect(inst, private_mask, r0_is_idata);
            update_r0_const(inst, &mut r0_const);
        }
    }

    // Monotone backward dataflow fixed point over `u128` bitmasks.
    // Note: skipping `reads` of dead `MovDirectDirect(d, s)` preserves monotonicity on `(u128, ⊆)`.
    let mut live_in: Vec<u128> = vec![0; n_bbs];
    let max_iters = (n_bbs * 4).clamp(32, 256);
    let mut converged = false;
    for _ in 0..max_iters {
        let mut changed = false;
        for bi in (0..n_bbs).rev() {
            let bb = &blocks[bi];
            let mut live = bb.exit_live;
            for &s in &bb.succs {
                live |= live_in[s];
            }
            for idx in (bb.start..bb.end).rev() {
                let eff = effects[idx];
                if eff.pure_store_dst != 0 && (live & eff.pure_store_dst) == 0 {
                    // Dead store: does not execute, so its source reads do not become live.
                    continue;
                }
                live = (live & !(eff.pure_store_dst | eff.always_kill)) | eff.reads;
            }
            if live != live_in[bi] {
                live_in[bi] = live;
                changed = true;
            }
        }
        if !changed {
            converged = true;
            break;
        }
    }
    if !converged {
        return false;
    }

    // Final backward sweep to collect dead private-frame store indices.
    let mut dead: Vec<bool> = vec![false; items.len()];
    let mut removed_any = false;
    for bb in &blocks {
        let mut live = bb.exit_live;
        for &s in &bb.succs {
            live |= live_in[s];
        }
        for idx in (bb.start..bb.end).rev() {
            let eff = effects[idx];
            if eff.pure_store_dst != 0 && (live & eff.pure_store_dst) == 0 {
                dead[idx] = true;
                removed_any = true;
                continue;
            }
            live = (live & !(eff.pure_store_dst | eff.always_kill)) | eff.reads;
        }
    }

    if !removed_any {
        return false;
    }
    let mut it = dead.into_iter();
    items.retain(|_| !it.next().unwrap());
    true
}

fn is_terminator(inst: &Mcs51Inst) -> bool {
    match inst {
        Mcs51Inst::Ljmp(_)
        | Mcs51Inst::Sjmp(_)
        | Mcs51Inst::Ajmp(_)
        | Mcs51Inst::CondJump(_, _)
        | Mcs51Inst::BitJump { .. }
        | Mcs51Inst::DjnzDirect { .. }
        | Mcs51Inst::DjnzReg { .. }
        | Mcs51Inst::Ret
        | Mcs51Inst::Reti => true,
        Mcs51Inst::Raw { mnem, .. } => matches!(mnem.as_str(), "cjne" | "jbc" | "jmp"),
        _ => false,
    }
}

fn find_icall_ret_target<'a>(
    block_items: &'a [Mcs51Item],
    label_to_bb: &HashMap<&str, usize>,
) -> Option<&'a str> {
    for item in block_items {
        let Mcs51Item::Inst(Mcs51Inst::Raw { mnem, ops }) = item else {
            continue;
        };
        if mnem != "mov" || ops.len() != 2 {
            continue;
        }
        let op1 = ops[1].trim();
        let inner = op1
            .strip_prefix("#lo(")
            .or_else(|| op1.strip_prefix("#hi("))
            .and_then(|s| s.strip_suffix(')'))
            .map(str::trim);
        if let Some(lbl) = inner
            && lbl.contains("icall_ret")
            && label_to_bb.contains_key(lbl)
        {
            return Some(lbl);
        }
    }
    None
}

fn block_pushes_stack(block_items: &[Mcs51Item]) -> bool {
    block_items
        .iter()
        .any(|it| matches!(it, Mcs51Item::Inst(Mcs51Inst::Raw { mnem, .. }) if mnem == "push"))
}

fn update_r0_const(inst: &Mcs51Inst, r0_const: &mut Option<u8>) {
    match inst {
        Mcs51Inst::MovRnImm(0, expr) => {
            *r0_const = parse_u8_hex_or_dec(expr);
        }
        Mcs51Inst::MovRnA(0)
        | Mcs51Inst::MovRnDirect(0, _)
        | Mcs51Inst::DjnzReg { reg: 0, .. }
        | Mcs51Inst::Lcall(_)
        | Mcs51Inst::Acall(_) => {
            *r0_const = None;
        }
        Mcs51Inst::MovDirectA(d)
        | Mcs51Inst::MovDirectRn(d, _)
        | Mcs51Inst::MovDirectImm(d, _)
        | Mcs51Inst::MovDirectDirect(d, _)
        | Mcs51Inst::DjnzDirect { direct: d, .. }
            if *d < 0x20 || *d == 0xD0 =>
        {
            *r0_const = None;
        }
        Mcs51Inst::Raw { mnem, ops } => {
            if mnem == "inc" && ops.len() == 1 && ops[0].trim().eq_ignore_ascii_case("r0") {
                *r0_const = r0_const.map(|v| v.wrapping_add(1));
            } else if mnem == "dec" && ops.len() == 1 && ops[0].trim().eq_ignore_ascii_case("r0") {
                *r0_const = r0_const.map(|v| v.wrapping_sub(1));
            } else if ops.first().is_some_and(|o| {
                let u = o.trim().to_ascii_uppercase();
                u == "R0" || u == "PSW" || u == "0XD0" || u == "0X00" || u == "0"
            }) || matches!(mnem.as_str(), "pop" | "xch" | "xchd" | "jmp")
            {
                *r0_const = None;
            }
        }
        _ => {}
    }
}

#[inline]
fn direct_bit(addr: u8, private_mask: u128) -> u128 {
    if addr < 0x80 {
        (1u128 << addr) & private_mask
    } else {
        0
    }
}

/// Resolves an MCS-51 bit operand (e.g. `0x20.3`, `0x05`, `acc.7`, `c`, `ea`, `/0x05`) to the
/// private IRAM byte mask it may read.
fn bit_operand_read_mask(op: &str, private_mask: u128) -> u128 {
    let t = op.trim().trim_start_matches('/').trim();
    if t.is_empty() {
        return BIT_IRAM_MASK & private_mask;
    }
    if let Some((base, _bit)) = t.split_once('.') {
        let base_t = base.trim();
        if let Some(addr) = parse_u8_hex_or_dec(base_t) {
            return direct_bit(addr, private_mask);
        }
        // Named SFR bit like `acc.7`, `psw.7`, `p0.1`, `tcon.4` -> SFR (`>= 0x80`), not IRAM.
        return 0;
    }
    if let Some(bit_num) = parse_u8_hex_or_dec(t) {
        return if bit_num < 0x80 {
            direct_bit(0x20 + (bit_num >> 3), private_mask)
        } else {
            0
        };
    }
    let lo = t.to_ascii_lowercase();
    if matches!(
        lo.as_str(),
        "c" | "cy"
            | "ea"
            | "ac"
            | "ov"
            | "p"
            | "f0"
            | "rs0"
            | "rs1"
            | "tr0"
            | "tf0"
            | "tr1"
            | "tf1"
            | "ie0"
            | "ie1"
            | "it0"
            | "it1"
            | "ex0"
            | "ex1"
            | "et0"
            | "et1"
            | "es"
            | "ri"
            | "ti"
            | "rb8"
            | "tb8"
            | "ren"
            | "sm0"
            | "sm1"
            | "sm2"
    ) {
        return 0;
    }
    BIT_IRAM_MASK & private_mask
}

fn is_known_non_iram_operand(op: &str) -> bool {
    let t = op.trim();
    if t.starts_with('#') {
        return true;
    }
    let lo = t.to_ascii_lowercase();
    matches!(
        lo.as_str(),
        "a" | "acc"
            | "ab"
            | "b"
            | "c"
            | "dptr"
            | "dpl"
            | "dph"
            | "sp"
            | "psw"
            | "r0"
            | "r1"
            | "r2"
            | "r3"
            | "r4"
            | "r5"
            | "r6"
            | "r7"
            | "@dptr"
            | "@dptr1++"
            | "@a+dptr"
            | "@a+pc"
            | "xbus_aux"
    )
}

/// Parses a `Raw` non-indirect operand for direct IRAM reads; returns `private_mask` on any
/// unrecognized symbolic operand so inline `asm!` symbols are handled soundly.
fn raw_direct_read_mask(op: &str, private_mask: u128) -> u128 {
    let t = op.trim();
    if t.is_empty() || is_known_non_iram_operand(t) {
        return 0;
    }
    if let Some(addr) = parse_u8_hex_or_dec(t) {
        return direct_bit(addr, private_mask);
    }
    if t.contains('.') {
        return bit_operand_read_mask(t, private_mask);
    }
    // Unknown bare identifier (could be a user equate for an IRAM byte in `asm!`).
    private_mask
}

fn inst_effect(inst: &Mcs51Inst, private_mask: u128, r0_is_idata: bool) -> InstEffect {
    match inst {
        Mcs51Inst::MovDirectA(d) | Mcs51Inst::MovDirectRn(d, _) | Mcs51Inst::MovDirectImm(d, _) => {
            InstEffect {
                reads: 0,
                pure_store_dst: direct_bit(*d, private_mask),
                always_kill: 0,
            }
        }
        Mcs51Inst::MovDirectDirect(d, s) => InstEffect {
            reads: direct_bit(*s, private_mask),
            pure_store_dst: direct_bit(*d, private_mask),
            always_kill: 0,
        },
        Mcs51Inst::MovADirect(s) | Mcs51Inst::MovRnDirect(_, s) => InstEffect {
            reads: direct_bit(*s, private_mask),
            pure_store_dst: 0,
            always_kill: 0,
        },
        Mcs51Inst::DjnzDirect { direct, .. } => InstEffect {
            reads: direct_bit(*direct, private_mask),
            pure_store_dst: 0,
            always_kill: 0,
        },
        Mcs51Inst::BitJump { bit, .. } => InstEffect {
            reads: bit_operand_read_mask(bit, private_mask),
            pure_store_dst: 0,
            always_kill: 0,
        },
        Mcs51Inst::MovDptrImm(_)
        | Mcs51Inst::MovAImm(_)
        | Mcs51Inst::MovARn(_)
        | Mcs51Inst::MovRnA(_)
        | Mcs51Inst::MovRnImm(_, _)
        | Mcs51Inst::MovxADptr
        | Mcs51Inst::MovxDptrA
        | Mcs51Inst::MovxDptr1IncA
        | Mcs51Inst::ClrA
        | Mcs51Inst::IncDptr
        | Mcs51Inst::Ljmp(_)
        | Mcs51Inst::Sjmp(_)
        | Mcs51Inst::Ajmp(_)
        | Mcs51Inst::Lcall(_)
        | Mcs51Inst::Acall(_)
        | Mcs51Inst::CondJump(_, _)
        | Mcs51Inst::DjnzReg { .. }
        | Mcs51Inst::Ret
        | Mcs51Inst::Reti => InstEffect::NONE,
        Mcs51Inst::Raw { mnem, ops } => raw_inst_effect(mnem, ops, private_mask, r0_is_idata),
    }
}

fn raw_inst_effect(
    mnem: &str,
    ops: &[String],
    private_mask: u128,
    r0_is_idata: bool,
) -> InstEffect {
    // Check indirect IRAM (`@r0` / `@r1`) operands first.
    let uses_r1_ind = ops.iter().any(|o| o.trim().eq_ignore_ascii_case("@r1"));
    if uses_r1_ind {
        return InstEffect::read_all(private_mask);
    }
    let uses_r0_ind = ops.iter().any(|o| o.trim().eq_ignore_ascii_case("@r0"));
    if uses_r0_ind && !r0_is_idata {
        return InstEffect::read_all(private_mask);
    }

    match mnem {
        "nop" | "mul" | "div" | "da" | "rr" | "rrc" | "rl" | "rlc" | "swap" | "movc" | "movx" => {
            InstEffect::NONE
        }
        "jmp" if ops.len() == 1 && ops[0].trim().eq_ignore_ascii_case("@a+dptr") => {
            InstEffect::NONE
        }
        "setb" | "clr" | "cpl" => {
            if ops.len() == 1 && ops[0].trim().eq_ignore_ascii_case("a") {
                return InstEffect::NONE;
            }
            let reads = ops
                .first()
                .map_or(private_mask, |o| bit_operand_read_mask(o, private_mask));
            InstEffect {
                reads,
                pure_store_dst: 0,
                always_kill: 0,
            }
        }
        "jbc" => {
            let reads = ops
                .first()
                .map_or(private_mask, |o| bit_operand_read_mask(o, private_mask));
            InstEffect {
                reads,
                pure_store_dst: 0,
                always_kill: 0,
            }
        }
        "push" | "inc" | "dec" => {
            let Some(op0) = ops.first() else {
                return InstEffect::read_all(private_mask);
            };
            let reads = if op0.trim().eq_ignore_ascii_case("@r0") {
                0
            } else {
                raw_direct_read_mask(op0, private_mask)
            };
            InstEffect {
                reads,
                pure_store_dst: 0,
                always_kill: 0,
            }
        }
        "pop" => {
            let kill = ops
                .first()
                .and_then(|o| parse_u8_hex_or_dec(o))
                .map_or(0, |a| direct_bit(a, private_mask));
            InstEffect {
                reads: 0,
                pure_store_dst: 0,
                always_kill: kill,
            }
        }
        "cjne" if ops.len() == 3 => {
            let mut reads = 0u128;
            for op in &ops[..2] {
                if !op.trim().eq_ignore_ascii_case("@r0") {
                    reads |= raw_direct_read_mask(op, private_mask);
                }
            }
            InstEffect {
                reads,
                pure_store_dst: 0,
                always_kill: 0,
            }
        }
        "add" | "addc" | "subb" | "anl" | "orl" | "xrl" | "xch" | "xchd" => {
            if ops.len() != 2 {
                return InstEffect::read_all(private_mask);
            }
            if matches!(mnem, "anl" | "orl") && ops[0].trim().eq_ignore_ascii_case("c") {
                return InstEffect {
                    reads: bit_operand_read_mask(&ops[1], private_mask),
                    pure_store_dst: 0,
                    always_kill: 0,
                };
            }
            let mut reads = 0u128;
            for op in ops {
                if !op.trim().eq_ignore_ascii_case("@r0") {
                    reads |= raw_direct_read_mask(op, private_mask);
                }
            }
            InstEffect {
                reads,
                pure_store_dst: 0,
                always_kill: 0,
            }
        }
        "mov" if ops.len() == 2 => {
            let d = ops[0].trim();
            let s = ops[1].trim();
            if d.eq_ignore_ascii_case("c") {
                return InstEffect {
                    reads: bit_operand_read_mask(s, private_mask),
                    pure_store_dst: 0,
                    always_kill: 0,
                };
            }
            if s.eq_ignore_ascii_case("c") {
                // Bit write reads the other 7 bits of the containing byte (preserve prior byte store).
                return InstEffect {
                    reads: bit_operand_read_mask(d, private_mask),
                    pure_store_dst: 0,
                    always_kill: 0,
                };
            }
            let reads = if s.eq_ignore_ascii_case("@r0") {
                0
            } else {
                raw_direct_read_mask(s, private_mask)
            };
            // `mov 0xXX, #lo(lbl)` / `#hi(lbl)`: pure overwrite of private IRAM byte `0xXX`.
            let pure_store_dst = if s.starts_with('#') {
                parse_u8_hex_or_dec(d).map_or(0, |a| direct_bit(a, private_mask))
            } else {
                0
            };
            InstEffect {
                reads,
                pure_store_dst,
                always_kill: 0,
            }
        }
        _ => InstEffect::read_all(private_mask),
    }
}

#[cfg(test)]
mod tests {
    use super::super::{format_lir, parse_lir, peephole_optimize_with_frames};
    use std::collections::{HashMap, HashSet};

    fn mask_of(addrs: &[u8]) -> u128 {
        addrs.iter().fold(0u128, |m, &a| m | (1u128 << a))
    }

    #[test]
    fn issue1065_eliminates_dead_clock_cfg_frame_spills_after_pass_a_forwarding() {
        let asm = "\
__fn_ch559_init:
    mov a, 0xB3
    mov 0x32, a
    mov a, 0x32
    anl a, #0xE0
    mov 0x33, a
    mov a, 0x33
    orl a, #0x06
    mov 0x32, a
    mov a, 0x32
    mov 0xB3, a
    ret
";
        let mut items = parse_lir(asm);
        let frames = HashMap::from([("__fn_ch559_init".to_string(), mask_of(&[0x32, 0x33]))]);
        let fns = HashSet::from(["__fn_ch559_init".to_string()]);
        peephole_optimize_with_frames(&mut items, &frames, &fns);
        let out = format_lir(&items);
        assert!(
            !out.contains("0x32") && !out.contains("0x33"),
            "expected all dead local IRAM frame spills eliminated:\n{out}"
        );
        assert!(
            out.contains("mov a, 0xB3")
                && out.contains("anl a, #0xE0")
                && out.contains("orl a, #0x06")
                && out.contains("mov 0xB3, a"),
            "expected live SFR read-modify-write preserved:\n{out}"
        );
    }

    #[test]
    fn issue1065_preserves_live_loop_carried_callee_param_and_indirect_alias_stores() {
        // 1. Loop-carried read via backedge must keep `mov 0x32, a` alive.
        // 2. Callee parameter write to `0x40` (outside private_mask) before `lcall` must stay.
        // 3. Dynamic `@r0` read must keep `mov 0x33, a` alive before `@r0`.
        // 4. Dead copy chain `mov 0x34, a; mov 0x35, 0x34` after `@r0` must drop both.
        let asm = "\
__fn_keep:
    mov a, #0x01
    mov 0x32, a
    mov 0x33, a
__fn_keep_bb1:
    mov a, 0x32
    add a, #0x01
    mov 0x32, a
    mov 0x40, a
    lcall __fn_callee
    cjne a, #0x05, __fn_keep_bb1
    mov a, @r0
    mov 0x34, a
    mov 0x35, 0x34
    mov 0xB3, a
    ret
";
        let mut items = parse_lir(asm);
        let frames = HashMap::from([("__fn_keep".to_string(), mask_of(&[0x32, 0x33, 0x34, 0x35]))]);
        let fns = HashSet::from(["__fn_keep".to_string(), "__fn_callee".to_string()]);
        peephole_optimize_with_frames(&mut items, &frames, &fns);
        let out = format_lir(&items);
        assert!(
            out.contains("mov 0x32, a"),
            "loop-carried 0x32 dropped:\n{out}"
        );
        assert!(
            out.contains("mov 0x40, a"),
            "callee param 0x40 dropped:\n{out}"
        );
        assert!(
            out.contains("mov 0x33, a"),
            "dynamic @r0-aliased 0x33 dropped:\n{out}"
        );
        assert!(
            !out.contains("0x34") && !out.contains("0x35"),
            "dead copy chain 0x34->0x35 should be eliminated:\n{out}"
        );
    }

    #[test]
    fn issue1065_tracks_icall_ret_continuation_and_jump_tables_soundly() {
        // `mov 0x32, a` before indirect call (`ret` resuming at `__icall_ret_0`) is read after
        // `__icall_ret_0:`, so it MUST NOT be treated as dead at `ret`.
        let asm = "\
__fn_icall:
    mov 0x32, a
    mov 0x33, a
    mov a, #lo(__icall_ret_0)
    push acc
    mov a, #hi(__icall_ret_0)
    push acc
    push 0x30
    push 0x31
    ret
__icall_ret_0:
    mov a, 0x32
    mov 0xB3, a
    ret
";
        let mut items = parse_lir(asm);
        let frames = HashMap::from([("__fn_icall".to_string(), mask_of(&[0x32, 0x33]))]);
        let fns = HashSet::from(["__fn_icall".to_string()]);
        peephole_optimize_with_frames(&mut items, &frames, &fns);
        let out = format_lir(&items);
        assert!(
            out.contains("mov 0x32, a"),
            "store live across CallIndirect continuation was dropped:\n{out}"
        );
        assert!(
            !out.contains("0x33"),
            "truly dead 0x33 before CallIndirect should be eliminated:\n{out}"
        );
    }
}
