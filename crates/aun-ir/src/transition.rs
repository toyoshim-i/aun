//! Expands `StateTransition` into explicit hook calls, payload stores, and a bare tag write.
//!
//! The order follows the language reference: `on_exit` hooks run bottom-up below the lowest
//! common ancestor of the source and target states, then the tag and the payload are written,
//! `#[zero_on_enter]` statics are reset, and `on_enter` hooks run top-down. When the source
//! state is unknown, leaf states needing different hooks are told apart by their tag.
//!
//! What remains is a `StateTransition` without payload, for which a backend only stores the tag,
//! after loading the overlay image of the target state if the machine has swap boundaries.

use crate::{
    ArithMode, BasicBlock, BlockId, IntType, IrBinOp, IrFunction, IrGlobal, IrInst, IrProgram,
    IrType, MachineDef, PanicCode, Terminator, ValueId,
};
use std::collections::HashMap;

/// A `#[zero_on_enter]` static to reset, with a ROM image if its defaults are not all zero.
#[derive(Clone, Copy)]
struct ResetGlobal {
    global: u32,
    size: u16,
    image: Option<u32>,
}

/// Work shared by a set of possible source states.
#[derive(PartialEq, Eq)]
struct Path {
    legal: bool,
    exits: Vec<u32>,
    /// Entered states, outermost first.
    entered: Vec<u8>,
}

fn path_from(mdef: &MachineDef, from: u8, to: u8, check: bool) -> Path {
    let lca = mdef.lca(from, to);
    let below = |s: &u8| lca.is_none_or(|l| *s != l && mdef.is_ancestor(l, *s));
    Path {
        legal: !check || mdef.is_transition_allowed(from, to),
        exits: mdef
            .ancestors(from)
            .into_iter()
            .rev()
            .filter(below)
            .filter_map(|s| mdef.states[s as usize].on_exit)
            .collect(),
        entered: mdef.ancestors(to).into_iter().filter(below).collect(),
    }
}

struct Expander<'a> {
    machines: &'a [MachineDef],
    resets: &'a HashMap<(u32, u8), Vec<ResetGlobal>>,
    size_of: &'a dyn Fn(&IrType) -> u16,
    blocks: Vec<BasicBlock>,
    cur: BasicBlock,
    next_val: ValueId,
    next_block: BlockId,
}

impl Expander<'_> {
    fn val(&mut self) -> ValueId {
        self.next_val += 1;
        self.next_val - 1
    }

    fn block(&mut self) -> BlockId {
        self.next_block += 1;
        self.next_block - 1
    }

    /// Ends the current block with `term` and continues in block `next`.
    fn end(&mut self, term: Terminator, next: BlockId) {
        self.cur.term = term;
        let next = BasicBlock {
            id: next,
            ..Default::default()
        };
        self.blocks.push(std::mem::replace(&mut self.cur, next));
    }

    fn call(&mut self, func: u32, machine_addr: ValueId) {
        self.cur.insts.push(IrInst::Call {
            dst: None,
            func,
            args: vec![machine_addr],
            site_id: None,
        });
    }

    fn enter(&mut self, inst: &IrInst, entered: &[u8]) {
        let IrInst::StateTransition {
            machine_addr,
            machine_id,
            from_state,
            to_state,
            field_vals,
            site_id,
        } = inst
        else {
            unreachable!("only transitions are expanded");
        };
        let mdef = &self.machines[*machine_id as usize];
        self.cur.insts.push(IrInst::StateTransition {
            machine_addr: *machine_addr,
            machine_id: *machine_id,
            from_state: *from_state,
            to_state: *to_state,
            field_vals: Vec::new(),
            site_id: *site_id,
        });
        for (off, val, ty) in field_vals {
            let len = (self.size_of)(ty);
            if len == 0 {
                continue;
            }
            let addr = self.val();
            self.cur.insts.push(IrInst::FieldAddr {
                dst: addr,
                base: *machine_addr,
                byte_offset: mdef.payload_offset + off,
            });
            self.cur.insts.push(if ty.is_scalar() {
                IrInst::StorePtr {
                    addr,
                    val: *val,
                    ty: ty.clone(),
                    volatile: false,
                }
            } else {
                IrInst::MemCopy {
                    dst_addr: addr,
                    src_addr: *val,
                    len,
                }
            });
        }
        for &s in entered {
            let resets = self.resets;
            for r in resets.get(&(*machine_id, s)).into_iter().flatten() {
                let (dst_addr, src) = (self.val(), self.val());
                self.cur.insts.push(IrInst::AddrGlobal {
                    dst: dst_addr,
                    global: r.global,
                });
                if let Some(global) = r.image {
                    self.cur.insts.push(IrInst::AddrGlobal { dst: src, global });
                    self.cur.insts.push(IrInst::MemCopy {
                        dst_addr,
                        src_addr: src,
                        len: r.size,
                    });
                } else {
                    self.cur.insts.push(IrInst::ConstInt {
                        dst: src,
                        ty: IrType::Int(IntType::U8),
                        val: 0,
                    });
                    self.cur.insts.push(IrInst::MemSet {
                        dst_addr,
                        val: src,
                        len: r.size,
                    });
                }
            }
            if let Some(hook) = mdef.states[s as usize].on_enter {
                self.call(hook, *machine_addr);
            }
        }
    }

    fn expand(&mut self, inst: &IrInst, check: bool) {
        let &IrInst::StateTransition {
            machine_addr,
            machine_id,
            from_state,
            to_state,
            site_id,
            ..
        } = inst
        else {
            unreachable!("only transitions are expanded");
        };
        let mdef = &self.machines[machine_id as usize];
        // Source states grouped by the work they need, in state order.
        let mut paths: Vec<(Path, Vec<u8>)> = Vec::new();
        let sources: Vec<u8> = match from_state {
            Some(s) => vec![s],
            None => (0..mdef.states.len() as u8)
                .filter(|&s| mdef.states[s as usize].is_leaf)
                .collect(),
        };
        for s in sources {
            let p = path_from(mdef, s, to_state, check && from_state.is_none());
            match paths.iter_mut().find(|(q, _)| *q == p) {
                Some((_, from)) => from.push(s),
                None => paths.push((p, vec![s])),
            }
        }
        // The largest group needs no comparison.
        paths.sort_by_key(|(_, from)| from.len());
        let Some((default, _)) = paths.pop() else {
            return;
        };
        // Entry work shared by every legal path is emitted once, after they join.
        let entries: Vec<Vec<u8>> = paths
            .iter()
            .map(|(p, _)| p)
            .chain([&default])
            .filter(|p| p.legal)
            .map(|p| p.entered.clone())
            .collect();
        let same_entry = entries.windows(2).all(|w| w[0] == w[1]);
        let join = self.block();
        if !paths.is_empty() {
            let tag = self.val();
            self.cur.insts.push(IrInst::StateTag {
                dst: tag,
                machine_addr,
                machine_id,
            });
            let targets: Vec<BlockId> = paths.iter().map(|_| self.block()).collect();
            for ((_, from), &target) in paths.iter().zip(&targets) {
                for &s in from {
                    let (id, eq, next) = (self.val(), self.val(), self.block());
                    self.cur.insts.push(IrInst::ConstInt {
                        dst: id,
                        ty: IrType::Int(IntType::U8),
                        val: i64::from(s),
                    });
                    self.cur.insts.push(IrInst::BinOp {
                        dst: eq,
                        op: IrBinOp::Eq,
                        mode: ArithMode::Wrapping,
                        ty: IrType::Int(IntType::U8),
                        lhs: tag,
                        rhs: id,
                        site_id,
                    });
                    self.end(
                        Terminator::Branch {
                            cond: eq,
                            then_bb: target,
                            else_bb: next,
                        },
                        next,
                    );
                }
            }
            self.path(inst, &default, same_entry);
            for ((p, _), &target) in paths.iter().zip(&targets) {
                self.end(Terminator::Goto(join), target);
                self.path(inst, p, same_entry);
            }
            self.end(Terminator::Goto(join), join);
        } else {
            self.path(inst, &default, same_entry);
        }
        if same_entry && let Some(entered) = entries.first() {
            self.enter(inst, entered);
        }
    }

    /// Emits the hooks of one path, and the entry work too unless the paths share it. An illegal
    /// transition traps instead.
    fn path(&mut self, inst: &IrInst, p: &Path, same_entry: bool) {
        let &IrInst::StateTransition {
            machine_addr,
            site_id,
            ..
        } = inst
        else {
            unreachable!("only transitions are expanded");
        };
        if !p.legal {
            self.cur.insts.push(IrInst::Panic {
                code: PanicCode::InvalidTransition,
                site_id,
            });
            let dead = self.block();
            self.end(Terminator::Unreachable, dead);
            return;
        }
        for &hook in &p.exits {
            self.call(hook, machine_addr);
        }
        if !same_entry {
            self.enter(inst, &p.entered);
        }
    }
}

/// Collects the `#[zero_on_enter]` statics and adds the needed ROM images.
fn collect_resets(program: &mut IrProgram) -> HashMap<(u32, u8), Vec<ResetGlobal>> {
    let mut resets: HashMap<(u32, u8), Vec<ResetGlobal>> = HashMap::new();
    for gid in 0..program.globals.len() {
        let g = &program.globals[gid];
        let Some(owner) = g.owner_state else { continue };
        if !g.zero_on_enter || g.in_rom || g.is_extern {
            continue;
        }
        let size = program.type_size(&g.ty);
        let has_image = g.init.len() == usize::from(size) && g.init.iter().any(|&b| b != 0);
        let image = has_image.then(|| IrGlobal {
            name: format!("{}__reset", g.name),
            is_pub: false,
            mutable: false,
            in_rom: true,
            volatile: false,
            fixed_addr: None,
            space: None,
            owner_state: None,
            owned_by_irq: None,
            export_name: None,
            zero_on_enter: false,
            export_asm_layout: None,
            ..g.clone()
        });
        let image = image.map(|g| {
            program.globals.push(g);
            program.globals.len() as u32 - 1
        });
        if size > 0 {
            resets.entry(owner).or_default().push(ResetGlobal {
                global: gid as u32,
                size,
                image,
            });
        }
    }
    resets
}

/// Expands every transition of `program`. With `check`, a transition from an unknown
/// state traps when the machine does not list it.
pub fn lower_state_transitions(program: &mut IrProgram, check: bool) {
    let selected = |inst: &IrInst| matches!(inst, IrInst::StateTransition { .. });
    let affected: Vec<usize> = (0..program.functions.len())
        .filter(|&fi| {
            let mut insts = program.functions[fi].blocks.iter().flat_map(|b| &b.insts);
            insts.any(selected)
        })
        .collect();
    if affected.is_empty() {
        return;
    }
    let resets = collect_resets(program);
    for fi in affected {
        let func = &program.functions[fi];
        let mut ex = Expander {
            machines: &program.machines,
            resets: &resets,
            size_of: &|ty| program.type_size(ty),
            blocks: Vec::with_capacity(func.blocks.len() + 4),
            cur: BasicBlock::default(),
            next_val: func.next_val,
            next_block: func.blocks.iter().map(|b| b.id + 1).max().unwrap_or(0),
        };
        // The last piece of a split block now precedes its successors.
        let mut tail_of: HashMap<BlockId, BlockId> = HashMap::new();
        for bb in &func.blocks {
            ex.cur = BasicBlock {
                id: bb.id,
                ..Default::default()
            };
            for inst in &bb.insts {
                if selected(inst) {
                    ex.expand(inst, check);
                } else {
                    ex.cur.insts.push(inst.clone());
                }
            }
            ex.cur.term = bb.term.clone();
            if ex.cur.id != bb.id {
                tail_of.insert(bb.id, ex.cur.id);
            }
            let done = std::mem::take(&mut ex.cur);
            ex.blocks.push(done);
        }
        let (mut blocks, next_val) = (ex.blocks, ex.next_val);
        rename_phi_preds(&mut blocks, &tail_of);
        let func: &mut IrFunction = &mut program.functions[fi];
        func.blocks = blocks;
        func.next_val = next_val;
    }
}

fn rename_phi_preds(blocks: &mut [BasicBlock], tail_of: &HashMap<BlockId, BlockId>) {
    if tail_of.is_empty() {
        return;
    }
    for inst in blocks.iter_mut().flat_map(|b| &mut b.insts) {
        if let IrInst::Phi { incoming, .. } = inst {
            for (pred, _) in incoming {
                if let Some(&tail) = tail_of.get(pred) {
                    *pred = tail;
                }
            }
        }
    }
}
