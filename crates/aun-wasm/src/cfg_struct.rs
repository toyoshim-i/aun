//! Structured WebAssembly CFG reconstruction (`block` / `loop` / `if` / `else`).
//!
//! Uses `aun_ir::cfg::Cfg` (Cooper-Harvey-Kennedy dominators + natural loops) to
//! reconstruct native WebAssembly structured control flow for reducible CFGs so hot
//! DSP loops and `if`/`else` diamonds execute with zero `br_table` dispatch overhead.
//!
//! Any irreducible CFG, multi-exit loop, or complex switch cleanly returns `None` and
//! falls back to the universal `br_table` dispatcher in `codegen.rs`.

use std::collections::{BTreeSet, HashMap, HashSet};

use aun_ir::cfg::Cfg;
use aun_ir::{BlockId, IrFunction, Terminator, ValueId};

/// Structured control-flow tree lowered directly to Wasm `block`/`loop`/`if`/`else`.
#[derive(Debug)]
pub(crate) enum StructNode {
    Seq(Vec<StructNode>),
    /// Emit `bb_id`'s instructions followed by `exit`.
    Block {
        bb_id: BlockId,
        exit: BlockExit,
    },
    /// Emit `bb_id`'s instructions, evaluate `cond`, and branch to `then_node` / `else_node`.
    If {
        bb_id: BlockId,
        cond: ValueId,
        then_node: Box<StructNode>,
        else_node: Option<Box<StructNode>>,
    },
    /// Emit `block $exit { loop $header { body } }`.
    Loop {
        header: BlockId,
        exit: Option<BlockId>,
        body: Box<StructNode>,
    },
    /// Emit a bare edge jump (phi copies for `(from, to)` + `br` if `branch` is true).
    Edge {
        from: BlockId,
        to: BlockId,
        branch: bool,
    },
}

#[derive(Debug, Clone, Copy)]
pub(crate) enum BlockExit {
    Return(Option<ValueId>),
    Unreachable,
    /// Fallthrough to the immediately following sibling in `Seq` (emit phi copies only).
    Fallthrough {
        to: BlockId,
    },
    /// Jump to an active enclosing loop header (`Continue`) or loop exit (`Break`).
    Branch {
        to: BlockId,
    },
}

struct LoopInfo {
    exit: Option<BlockId>,
}

struct StructBuilder<'a> {
    f: &'a IrFunction,
    cfg: Cfg,
    bb_map: HashMap<BlockId, usize>,
    loops: HashMap<BlockId, LoopInfo>,
    visited: HashSet<BlockId>,
}

/// Attempts to reconstruct a structured Wasm control-flow tree for `f`.
/// Returns `None` if the CFG is irreducible, has multi-exit loops, or cannot be
/// cleanly structured without block duplication.
pub(crate) fn try_build_structured_cfg(f: &IrFunction) -> Option<StructNode> {
    if f.blocks.len() <= 1 {
        return None;
    }
    let cfg = Cfg::build(f);
    let entry = cfg.entry_block()?;

    let mut bb_map = HashMap::with_capacity(f.blocks.len());
    for (i, bb) in f.blocks.iter().enumerate() {
        bb_map.insert(bb.id, i);
    }

    // 1. Verify reducibility: every back-edge (rpo(v) <= rpo(u)) must be dominated by v.
    for &u in cfg.rpo() {
        let u_pos = cfg.rpo_pos(u)?;
        for &v in cfg.succs(u) {
            let v_pos = cfg.rpo_pos(v)?;
            if v_pos <= u_pos && !cfg.dominates(v, u) {
                return None;
            }
        }
    }

    // 2. Merge natural loops sharing a header and verify single-exit (<= 1 exit target).
    let mut merged: HashMap<BlockId, BTreeSet<BlockId>> = HashMap::new();
    for nl in cfg.natural_loops() {
        merged
            .entry(nl.header)
            .or_default()
            .extend(nl.body.iter().copied());
    }

    // Verify strict loop nesting (no partial overlap).
    let headers: Vec<BlockId> = merged.keys().copied().collect();
    for i in 0..headers.len() {
        for j in (i + 1)..headers.len() {
            let a = &merged[&headers[i]];
            let b = &merged[&headers[j]];
            let has_inter = a.iter().any(|x| b.contains(x));
            if has_inter && !a.is_subset(b) && !b.is_subset(a) {
                return None;
            }
        }
    }

    let mut loops = HashMap::new();
    for (header, body) in merged {
        // Verify single-entry: no outside block jumps into a non-header block of `body`.
        for &b in &body {
            if b == header {
                continue;
            }
            for p in cfg.reachable_preds(b) {
                if !body.contains(&p) {
                    return None;
                }
            }
        }
        // Collect distinct exit targets outside `body`.
        let mut exits: BTreeSet<BlockId> = BTreeSet::new();
        for &b in &body {
            for &s in cfg.succs(b) {
                if !body.contains(&s) {
                    exits.insert(s);
                }
            }
        }
        if exits.len() > 1 {
            return None;
        }
        let exit = exits.into_iter().next();
        loops.insert(header, LoopInfo { exit });
    }

    let mut builder = StructBuilder {
        f,
        cfg,
        bb_map,
        loops,
        visited: HashSet::new(),
    };

    let active_loops: Vec<(BlockId, Option<BlockId>)> = Vec::new();
    let root = builder.build_region(entry, None, &active_loops)?;

    // Soundness check: every reachable block must have been emitted exactly once.
    for &b in builder.cfg.rpo() {
        if !builder.visited.contains(&b) {
            return None;
        }
    }

    Some(root)
}

impl<'a> StructBuilder<'a> {
    fn is_active_loop_target(
        &self,
        target: BlockId,
        active_loops: &[(BlockId, Option<BlockId>)],
    ) -> bool {
        active_loops
            .iter()
            .rev()
            .any(|&(h, ex)| h == target || ex == Some(target))
    }

    /// Forward-reachable blocks from `start`, stopping at `stop`, active loop targets,
    /// and back-edges.
    fn forward_reachable(
        &self,
        start: BlockId,
        stop: Option<BlockId>,
        active_loops: &[(BlockId, Option<BlockId>)],
    ) -> HashSet<BlockId> {
        let mut seen = HashSet::new();
        let mut stack = vec![start];
        while let Some(u) = stack.pop() {
            if Some(u) == stop || self.is_active_loop_target(u, active_loops) {
                continue;
            }
            if !seen.insert(u) {
                continue;
            }
            let Some(u_pos) = self.cfg.rpo_pos(u) else {
                continue;
            };
            for &v in self.cfg.succs(u) {
                let Some(v_pos) = self.cfg.rpo_pos(v) else {
                    continue;
                };
                if v_pos > u_pos {
                    stack.push(v);
                }
            }
        }
        seen
    }

    fn find_merge(
        &self,
        then_bb: BlockId,
        else_bb: BlockId,
        stop: Option<BlockId>,
        active_loops: &[(BlockId, Option<BlockId>)],
    ) -> Option<BlockId> {
        let r_then = self.forward_reachable(then_bb, stop, active_loops);
        let r_else = self.forward_reachable(else_bb, stop, active_loops);
        let mut best: Option<(usize, BlockId)> = None;
        for &b in &r_then {
            if r_else.contains(&b)
                && let Some(pos) = self.cfg.rpo_pos(b)
                && best.is_none_or(|(bp, _)| pos < bp)
            {
                best = Some((pos, b));
            }
        }
        best.map(|(_, b)| b)
    }

    fn build_region(
        &mut self,
        mut cur: BlockId,
        stop: Option<BlockId>,
        active_loops: &[(BlockId, Option<BlockId>)],
    ) -> Option<StructNode> {
        let mut seq = Vec::new();
        loop {
            if Some(cur) == stop {
                break;
            }
            if self.is_active_loop_target(cur, active_loops) {
                // Should have been handled by predecessor's Branch/Edge.
                return None;
            }

            // If `cur` is a loop header not yet active, wrap its body in a `StructNode::Loop`.
            if let Some(linfo) = self.loops.get(&cur)
                && !active_loops.iter().any(|&(h, _)| h == cur)
            {
                let exit = linfo.exit;
                let mut inner_loops = active_loops.to_vec();
                inner_loops.push((cur, exit));
                let body = self.build_loop_body(cur, &inner_loops)?;
                seq.push(StructNode::Loop {
                    header: cur,
                    exit,
                    body: Box::new(body),
                });
                match exit {
                    Some(ex)
                        if Some(ex) != stop && !self.is_active_loop_target(ex, active_loops) =>
                    {
                        cur = ex;
                        continue;
                    }
                    Some(ex) if self.is_active_loop_target(ex, active_loops) => {
                        seq.push(StructNode::Edge {
                            from: u32::MAX,
                            to: ex,
                            branch: true,
                        });
                        break;
                    }
                    _ => break,
                }
            }

            if !self.visited.insert(cur) {
                return None;
            }
            let bb = &self.f.blocks[self.bb_map[&cur]];
            match bb.term {
                Terminator::Return(v) => {
                    seq.push(StructNode::Block {
                        bb_id: cur,
                        exit: BlockExit::Return(v),
                    });
                    break;
                }
                Terminator::Unreachable => {
                    seq.push(StructNode::Block {
                        bb_id: cur,
                        exit: BlockExit::Unreachable,
                    });
                    break;
                }
                Terminator::Goto(tgt) => {
                    if Some(tgt) == stop {
                        seq.push(StructNode::Block {
                            bb_id: cur,
                            exit: BlockExit::Fallthrough { to: tgt },
                        });
                        break;
                    }
                    if self.is_active_loop_target(tgt, active_loops) {
                        seq.push(StructNode::Block {
                            bb_id: cur,
                            exit: BlockExit::Branch { to: tgt },
                        });
                        break;
                    }
                    seq.push(StructNode::Block {
                        bb_id: cur,
                        exit: BlockExit::Fallthrough { to: tgt },
                    });
                    cur = tgt;
                }
                Terminator::Branch {
                    cond,
                    then_bb,
                    else_bb,
                } => {
                    let merge = self.find_merge(then_bb, else_bb, stop, active_loops);
                    let branch_stop = merge.or(stop);

                    let then_node =
                        self.build_branch_arm(cur, then_bb, branch_stop, active_loops)?;
                    let else_node = if else_bb == branch_stop.unwrap_or(u32::MAX) && merge.is_some()
                    {
                        // `else_bb` is the merge point itself; still emit phi copies if needed.
                        Some(Box::new(StructNode::Edge {
                            from: cur,
                            to: else_bb,
                            branch: false,
                        }))
                    } else if Some(else_bb) == stop {
                        Some(Box::new(StructNode::Edge {
                            from: cur,
                            to: else_bb,
                            branch: false,
                        }))
                    } else {
                        Some(Box::new(self.build_branch_arm(
                            cur,
                            else_bb,
                            branch_stop,
                            active_loops,
                        )?))
                    };

                    seq.push(StructNode::If {
                        bb_id: cur,
                        cond,
                        then_node: Box::new(then_node),
                        else_node,
                    });

                    if let Some(m) = merge {
                        if Some(m) == stop || self.is_active_loop_target(m, active_loops) {
                            break;
                        }
                        cur = m;
                    } else {
                        break;
                    }
                }
                Terminator::Switch(_) => return None,
            }
        }
        Ok_or_seq(seq)
    }

    fn build_loop_body(
        &mut self,
        header: BlockId,
        active_loops: &[(BlockId, Option<BlockId>)],
    ) -> Option<StructNode> {
        if !self.visited.insert(header) {
            return None;
        }
        let bb = &self.f.blocks[self.bb_map[&header]];
        let mut seq = Vec::new();
        match bb.term {
            Terminator::Return(v) => {
                seq.push(StructNode::Block {
                    bb_id: header,
                    exit: BlockExit::Return(v),
                });
            }
            Terminator::Unreachable => {
                seq.push(StructNode::Block {
                    bb_id: header,
                    exit: BlockExit::Unreachable,
                });
            }
            Terminator::Goto(tgt) => {
                if self.is_active_loop_target(tgt, active_loops) {
                    seq.push(StructNode::Block {
                        bb_id: header,
                        exit: BlockExit::Branch { to: tgt },
                    });
                } else {
                    seq.push(StructNode::Block {
                        bb_id: header,
                        exit: BlockExit::Fallthrough { to: tgt },
                    });
                    let rest = self.build_region(tgt, None, active_loops)?;
                    seq.push(rest);
                }
            }
            Terminator::Branch {
                cond,
                then_bb,
                else_bb,
            } => {
                let merge = self.find_merge(then_bb, else_bb, None, active_loops);
                let then_node = self.build_branch_arm(header, then_bb, merge, active_loops)?;
                let else_node = self.build_branch_arm(header, else_bb, merge, active_loops)?;
                seq.push(StructNode::If {
                    bb_id: header,
                    cond,
                    then_node: Box::new(then_node),
                    else_node: Some(Box::new(else_node)),
                });
                if let Some(m) = merge
                    && !self.is_active_loop_target(m, active_loops)
                {
                    let rest = self.build_region(m, None, active_loops)?;
                    seq.push(rest);
                }
            }
            Terminator::Switch(_) => return None,
        }
        Ok_or_seq(seq)
    }

    fn build_branch_arm(
        &mut self,
        from: BlockId,
        target: BlockId,
        stop: Option<BlockId>,
        active_loops: &[(BlockId, Option<BlockId>)],
    ) -> Option<StructNode> {
        if Some(target) == stop {
            return Some(StructNode::Edge {
                from,
                to: target,
                branch: false,
            });
        }
        if self.is_active_loop_target(target, active_loops) {
            return Some(StructNode::Edge {
                from,
                to: target,
                branch: true,
            });
        }
        // Emit phi edge (from -> target) inside the arm, then the target's region.
        let body = self.build_region(target, stop, active_loops)?;
        Some(StructNode::Seq(vec![
            StructNode::Edge {
                from,
                to: target,
                branch: false,
            },
            body,
        ]))
    }
}

#[allow(non_snake_case)]
fn Ok_or_seq(mut seq: Vec<StructNode>) -> Option<StructNode> {
    if seq.len() == 1 {
        Some(seq.pop().unwrap())
    } else {
        Some(StructNode::Seq(seq))
    }
}

/// Stackifier plan for any reducible CFG (including multi-exit loops, short-circuit
/// `&&`/`||` diamonds, `switch` chains, and early `return`s inside loops) with zero
/// `br_table` dispatch overhead (#382).
#[derive(Debug)]
pub(crate) struct StackifierPlan {
    /// Loop-contiguous RPO emission order of all reachable blocks.
    pub(crate) order: Vec<BlockId>,
    /// `block $target` scopes opened at the very top of the function (outside all loops),
    /// sorted by descending target index (outermost first).
    pub(crate) top_blocks: Vec<BlockId>,
    /// For each loop header `H`, the `block $target` scopes opened immediately inside
    /// `loop $H`, sorted by descending target index (outermost first).
    pub(crate) loop_inner_blocks: HashMap<BlockId, Vec<BlockId>>,
    /// For each block index `i`, the loop header `H` starting at `i` (if any).
    pub(crate) loop_starts: HashMap<usize, BlockId>,
    /// For each block index `i`, the loop headers ending at `i` (innermost first).
    pub(crate) loop_ends: HashMap<usize, Vec<BlockId>>,
    /// Set of target `BlockId`s that have a `block $target` closing immediately before them.
    pub(crate) block_closes: HashSet<BlockId>,
}

/// Builds a Stackifier plan for any reducible CFG with strictly nested loops (#382).
/// Returns `None` only for irreducible CFGs or partially overlapping loops.
pub(crate) fn try_build_stackifier_cfg(f: &IrFunction) -> Option<StackifierPlan> {
    if f.blocks.len() <= 1 {
        return None;
    }
    let cfg = Cfg::build(f);
    let entry = cfg.entry_block()?;

    // 1. Verify reducibility: every back-edge (rpo(v) <= rpo(u)) must be dominated by v.
    for &u in cfg.rpo() {
        let u_pos = cfg.rpo_pos(u)?;
        for &v in cfg.succs(u) {
            let v_pos = cfg.rpo_pos(v)?;
            if v_pos <= u_pos && !cfg.dominates(v, u) {
                return None;
            }
        }
    }

    // 2. Merge natural loops sharing a header and verify strict nesting + single entry.
    let mut merged: HashMap<BlockId, BTreeSet<BlockId>> = HashMap::new();
    for nl in cfg.natural_loops() {
        merged
            .entry(nl.header)
            .or_default()
            .extend(nl.body.iter().copied());
    }
    let headers: Vec<BlockId> = merged.keys().copied().collect();
    for i in 0..headers.len() {
        let a = &merged[&headers[i]];
        for &b in a {
            if b != headers[i] && cfg.reachable_preds(b).into_iter().any(|p| !a.contains(&p)) {
                return None;
            }
        }
        for j in (i + 1)..headers.len() {
            let b = &merged[&headers[j]];
            let has_inter = a.iter().any(|x| b.contains(x));
            if has_inter && !a.is_subset(b) && !b.is_subset(a) {
                return None;
            }
        }
    }

    // 3. Build loop-contiguous RPO emission order.
    let rpo = cfg.rpo().to_vec();
    let mut order: Vec<BlockId> = Vec::with_capacity(rpo.len());
    let mut placed: HashSet<BlockId> = HashSet::new();

    fn emit_order_scope(
        scope: Option<&BTreeSet<BlockId>>,
        rpo: &[BlockId],
        merged: &HashMap<BlockId, BTreeSet<BlockId>>,
        placed: &mut HashSet<BlockId>,
        order: &mut Vec<BlockId>,
    ) {
        for &b in rpo {
            if placed.contains(&b) {
                continue;
            }
            if let Some(sc) = scope
                && !sc.contains(&b)
            {
                continue;
            }
            if let Some(body) = merged.get(&b) {
                placed.insert(b);
                order.push(b);
                emit_order_scope(Some(body), rpo, merged, placed, order);
            } else {
                placed.insert(b);
                order.push(b);
            }
        }
    }
    let _ = entry;
    emit_order_scope(None, &rpo, &merged, &mut placed, &mut order);
    if order.len() != rpo.len() {
        return None;
    }

    let mut pos_of: HashMap<BlockId, usize> = HashMap::with_capacity(order.len());
    for (i, &b) in order.iter().enumerate() {
        pos_of.insert(b, i);
    }

    // Verify all back-edges go backward/self and all non-back-edges go forward.
    let mut loop_ranges: Vec<(BlockId, usize, usize)> = Vec::new();
    for (&h, body) in &merged {
        let start = pos_of[&h];
        let mut end = start;
        for &b in body {
            let p = pos_of[&b];
            if p < start {
                return None;
            }
            end = end.max(p);
        }
        // Verify contiguity: every block in `start..=end` belongs to `body`.
        for &b in &order[start..=end] {
            if !body.contains(&b) {
                return None;
            }
        }
        loop_ranges.push((h, start, end));
    }

    // 4. Identify every target block `j` needing a forward `block $j` scope.
    let mut block_closes: HashSet<BlockId> = HashSet::new();
    for (i, &u) in order.iter().enumerate() {
        for &v in cfg.succs(u) {
            let Some(&j) = pos_of.get(&v) else {
                continue;
            };
            if j > i + 1 {
                block_closes.insert(v);
            }
        }
    }

    // 5. Assign each forward `block $j` to its innermost strictly enclosing loop
    //    (`start < j <= end`), or top-level if none.
    let mut top_blocks: Vec<BlockId> = Vec::new();
    let mut loop_inner_blocks: HashMap<BlockId, Vec<BlockId>> = HashMap::new();
    for &v in &block_closes {
        let j = pos_of[&v];
        let mut best_loop: Option<(usize, BlockId)> = None;
        for &(h, start, end) in &loop_ranges {
            if start < j && j <= end && best_loop.is_none_or(|(bs, _)| start > bs) {
                best_loop = Some((start, h));
            }
        }
        if let Some((_, h)) = best_loop {
            loop_inner_blocks.entry(h).or_default().push(v);
        } else {
            top_blocks.push(v);
        }
    }
    top_blocks.sort_unstable_by(|a, b| pos_of[b].cmp(&pos_of[a]));
    for vlist in loop_inner_blocks.values_mut() {
        vlist.sort_unstable_by(|a, b| pos_of[b].cmp(&pos_of[a]));
    }

    let mut loop_starts: HashMap<usize, BlockId> = HashMap::new();
    let mut loop_ends: HashMap<usize, Vec<BlockId>> = HashMap::new();
    for &(h, start, end) in &loop_ranges {
        loop_starts.insert(start, h);
        loop_ends.entry(end).or_default().push(h);
    }
    for ends in loop_ends.values_mut() {
        // Innermost loop (largest start) closes first.
        ends.sort_unstable_by(|a, b| pos_of[b].cmp(&pos_of[a]));
    }

    Some(StackifierPlan {
        order,
        top_blocks,
        loop_inner_blocks,
        loop_starts,
        loop_ends,
        block_closes,
    })
}
