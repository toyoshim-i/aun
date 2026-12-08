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
