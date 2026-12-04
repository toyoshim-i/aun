//! Static 1T E8051 (WCH CH55X / `sim559`) cycle and WCET estimation.

use crate::codegen::fn_label;
use crate::lir::{Mcs51Inst, Mcs51Item};
use aun_ir::{BlockId, IrFunction, IrProgram};
use std::collections::{HashMap, HashSet};

/// Estimated 1T E8051 (CH559) execution cycles for a single LIR instruction (worst-case branch taken).
pub fn inst_cycles_1t(inst: &Mcs51Inst) -> u32 {
    match inst {
        Mcs51Inst::ClrA | Mcs51Inst::MovARn(_) | Mcs51Inst::MovRnA(_) | Mcs51Inst::IncDptr => 1,
        Mcs51Inst::MovAImm(_)
        | Mcs51Inst::MovADirect(_)
        | Mcs51Inst::MovDirectA(_)
        | Mcs51Inst::MovRnDirect(_, _)
        | Mcs51Inst::MovDirectRn(_, _)
        | Mcs51Inst::MovRnImm(_, _)
        | Mcs51Inst::MovxADptr
        | Mcs51Inst::MovxDptrA
        | Mcs51Inst::MovxDptr1IncA => 2,
        Mcs51Inst::MovDptrImm(_)
        | Mcs51Inst::MovDirectImm(_, _)
        | Mcs51Inst::MovDirectDirect(_, _)
        | Mcs51Inst::Sjmp(_)
        | Mcs51Inst::Ajmp(_)
        | Mcs51Inst::Ljmp(_)
        | Mcs51Inst::CondJump(_, _)
        | Mcs51Inst::DjnzReg { .. } => 3,
        Mcs51Inst::Lcall(_)
        | Mcs51Inst::Acall(_)
        | Mcs51Inst::BitJump { .. }
        | Mcs51Inst::DjnzDirect { .. }
        | Mcs51Inst::Ret
        | Mcs51Inst::Reti => 4,
        Mcs51Inst::Raw { mnem, ops } => match mnem.as_str() {
            "nop" | "clr" | "cpl" | "setb" | "rl" | "rlc" | "rr" | "rrc" | "swap" | "da" => 1,
            "inc" | "dec" | "add" | "addc" | "subb" | "anl" | "orl" | "xrl" | "xch" => {
                if ops.len() >= 2 && ops[0].trim().starts_with("0x") {
                    3
                } else {
                    2
                }
            }
            "push" | "pop" | "movx" => 2,
            "movc" | "jmp" => 3,
            "mul" | "div" | "cjne" | "jbc" => 4,
            _ => 2,
        },
    }
}

/// Computes `(fn_cycles, fn_wcet_cycles)` across all non-test functions in `program`.
pub fn estimate_program_cycles(
    program: &IrProgram,
    items: &[Mcs51Item],
) -> (HashMap<String, u32>, HashMap<String, u32>) {
    // Partition items by function label and basic block label (`{fname}_bb{id}`).
    let label_to_fn: HashMap<String, &IrFunction> = program
        .functions
        .iter()
        .filter(|f| !f.is_test && !f.blocks.is_empty())
        .map(|f| (fn_label(program, f.id), f))
        .collect();

    let mut fn_static_cycles: HashMap<String, u32> = HashMap::new();
    let mut fn_block_cycles: HashMap<String, HashMap<BlockId, u32>> = HashMap::new();
    let mut fn_block_callees: HashMap<String, HashMap<BlockId, Vec<String>>> = HashMap::new();
    let mut fn_prologue_cycles: HashMap<String, u32> = HashMap::new();
    let mut helper_cycles: HashMap<String, u32> = HashMap::new();

    let mut cur_fn: Option<String> = None;
    let mut cur_bb: Option<BlockId> = None;
    let mut cur_helper: Option<String> = None;

    for item in items {
        match item {
            Mcs51Item::Label(lbl) => {
                if label_to_fn.contains_key(lbl) {
                    cur_fn = Some(lbl.clone());
                    cur_bb = None;
                    cur_helper = None;
                    fn_static_cycles.entry(lbl.clone()).or_insert(0);
                } else if let Some(ref f_lbl) = cur_fn
                    && let Some(rest) = lbl.strip_prefix(&format!("{f_lbl}_bb"))
                    && let Ok(bid) = rest.parse::<BlockId>()
                {
                    cur_bb = Some(bid);
                } else if lbl.starts_with("__aun_") {
                    cur_fn = None;
                    cur_bb = None;
                    cur_helper = Some(lbl.clone());
                    helper_cycles.entry(lbl.clone()).or_insert(0);
                }
            }
            Mcs51Item::Inst(inst) => {
                let cyc = inst_cycles_1t(inst);
                if let Some(ref f_lbl) = cur_fn {
                    *fn_static_cycles.entry(f_lbl.clone()).or_insert(0) += cyc;
                    if let Some(bid) = cur_bb {
                        *fn_block_cycles
                            .entry(f_lbl.clone())
                            .or_default()
                            .entry(bid)
                            .or_insert(0) += cyc;
                        if let Mcs51Inst::Lcall(t) | Mcs51Inst::Acall(t) = inst {
                            fn_block_callees
                                .entry(f_lbl.clone())
                                .or_default()
                                .entry(bid)
                                .or_default()
                                .push(t.clone());
                        }
                    } else {
                        *fn_prologue_cycles.entry(f_lbl.clone()).or_insert(0) += cyc;
                    }
                } else if let Some(ref h_lbl) = cur_helper {
                    *helper_cycles.entry(h_lbl.clone()).or_insert(0) += cyc;
                }
            }
            Mcs51Item::Org(_) | Mcs51Item::Db(_) | Mcs51Item::Dw(_) | Mcs51Item::Ds(_) => {}
        }
    }

    // Compute WCET per function via memoized DFS over the call graph & CFG.
    let mut wcet_memo: HashMap<String, Option<u32>> = HashMap::new();
    let mut visiting: HashSet<String> = HashSet::new();

    #[allow(clippy::too_many_arguments)]
    fn compute_fn_wcet(
        f_lbl: &str,
        label_to_fn: &HashMap<String, &IrFunction>,
        fn_block_cycles: &HashMap<String, HashMap<BlockId, u32>>,
        fn_block_callees: &HashMap<String, HashMap<BlockId, Vec<String>>>,
        fn_prologue_cycles: &HashMap<String, u32>,
        helper_cycles: &HashMap<String, u32>,
        memo: &mut HashMap<String, Option<u32>>,
        visiting: &mut HashSet<String>,
    ) -> Option<u32> {
        if let Some(&cached) = memo.get(f_lbl) {
            return cached;
        }
        if let Some(&h_cyc) = helper_cycles.get(f_lbl) {
            return Some(h_cyc);
        }
        let &func = label_to_fn.get(f_lbl)?;
        if func.is_reentrant || !visiting.insert(f_lbl.to_string()) {
            return None;
        }

        let cfg = aun_ir::cfg::Cfg::build(func);
        let b_cycs = fn_block_cycles.get(f_lbl);
        let b_calls = fn_block_callees.get(f_lbl);

        // Pre-compute each block's total single-iteration cycle cost (own + callees).
        let mut blk_cost: HashMap<BlockId, u32> = HashMap::new();
        for bb in &func.blocks {
            let mut cost = b_cycs.and_then(|m| m.get(&bb.id)).copied().unwrap_or(0);
            if let Some(callees) = b_calls.and_then(|m| m.get(&bb.id)) {
                for callee in callees {
                    let c = compute_fn_wcet(
                        callee,
                        label_to_fn,
                        fn_block_cycles,
                        fn_block_callees,
                        fn_prologue_cycles,
                        helper_cycles,
                        memo,
                        visiting,
                    )?;
                    cost = cost.saturating_add(c);
                }
            }
            blk_cost.insert(bb.id, cost);
        }

        // Longest path over CFG; back-edges use `func.loop_bounds` if present, else unbounded.
        let mut bb_memo: HashMap<BlockId, Option<u32>> = HashMap::new();
        let mut on_stack: HashSet<BlockId> = HashSet::new();
        fn dfs_bb(
            bid: BlockId,
            func: &IrFunction,
            cfg: &aun_ir::cfg::Cfg,
            blk_cost: &HashMap<BlockId, u32>,
            bb_memo: &mut HashMap<BlockId, Option<u32>>,
            on_stack: &mut HashSet<BlockId>,
        ) -> Option<u32> {
            if let Some(&c) = bb_memo.get(&bid) {
                return c;
            }
            if !on_stack.insert(bid) {
                return None;
            }
            let own = blk_cost.get(&bid).copied().unwrap_or(0);
            let mut max_succ = 0u32;
            let mut has_backedge = false;
            for &s in cfg.succs(bid) {
                if on_stack.contains(&s) {
                    has_backedge = true;
                    continue;
                }
                let sc = dfs_bb(s, func, cfg, blk_cost, bb_memo, on_stack)?;
                max_succ = max_succ.max(sc);
            }
            on_stack.remove(&bid);
            let res = if has_backedge {
                let bound = func.loop_bounds.get(&bid).copied()?;
                Some(own.saturating_mul(bound).saturating_add(max_succ))
            } else {
                Some(own.saturating_add(max_succ))
            };
            bb_memo.insert(bid, res);
            res
        }

        let entry_bid = func.blocks.first().map(|b| b.id).unwrap_or(0);
        let body = dfs_bb(
            entry_bid,
            func,
            &cfg,
            &blk_cost,
            &mut bb_memo,
            &mut on_stack,
        );
        visiting.remove(f_lbl);
        let total =
            body.map(|b| b.saturating_add(fn_prologue_cycles.get(f_lbl).copied().unwrap_or(0)));
        memo.insert(f_lbl.to_string(), total);
        total
    }

    let mut out_cycles = HashMap::new();
    let mut out_wcet = HashMap::new();
    for f in &program.functions {
        if f.is_test || f.blocks.is_empty() {
            continue;
        }
        let lbl = fn_label(program, f.id);
        if let Some(&cyc) = fn_static_cycles.get(&lbl) {
            out_cycles.insert(f.name.clone(), cyc);
        }
        if let Some(wcet) = compute_fn_wcet(
            &lbl,
            &label_to_fn,
            &fn_block_cycles,
            &fn_block_callees,
            &fn_prologue_cycles,
            &helper_cycles,
            &mut wcet_memo,
            &mut visiting,
        ) {
            out_wcet.insert(f.name.clone(), wcet);
        }
    }

    (out_cycles, out_wcet)
}
