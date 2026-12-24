//! Liveness-based *Uchiguri* intra-function frame slot coloring.
//!
//! Assigns byte offsets within a single function's static frame so that non-overlapping
//! non-escaped locals and SSA temporaries share storage, shrinking Uchiguri state frames
//! without changing any language semantics.

use crate::{BlockId, IrFunction, IrInst, IrProgram, SlotId, Terminator, ValueId};
use std::collections::{HashMap, HashSet};

/// Computed intra-function relative byte offsets for locals and SSA values.
#[derive(Debug, Clone)]
pub struct FunctionFrameLayout {
    /// Total frame size in bytes (aligned to `frame_align`).
    pub frame_size: u32,
    /// Relative byte offset for each local slot `0..func.locals.len()`.
    pub slot_offs: Vec<u32>,
    /// `(value_id, byte_size, relative_offset)` for every SSA value defined in `func`.
    pub val_offs: Vec<(ValueId, u16, u32)>,
}

fn align_up(addr: u32, align: u32) -> u32 {
    if align <= 1 {
        return addr;
    }
    (addr + align - 1) & !(align - 1)
}

fn align_for_size(sz: u32, max_align: u32) -> u32 {
    let natural = if sz >= 8 {
        8
    } else if sz >= 4 {
        4
    } else if sz >= 2 {
        2
    } else {
        1
    };
    natural.min(max_align.max(1))
}

#[derive(Clone)]
struct BitSet {
    words: Vec<u64>,
}

impl BitSet {
    fn new(bits: usize) -> Self {
        Self {
            words: vec![0u64; bits.div_ceil(64)],
        }
    }

    #[inline]
    fn insert(&mut self, bit: usize) -> bool {
        let w = bit / 64;
        let m = 1u64 << (bit % 64);
        let had = (self.words[w] & m) != 0;
        self.words[w] |= m;
        !had
    }

    #[inline]
    fn remove(&mut self, bit: usize) {
        let w = bit / 64;
        self.words[w] &= !(1u64 << (bit % 64));
    }

    fn union_from(&mut self, other: &Self) -> bool {
        let mut changed = false;
        for (a, &b) in self.words.iter_mut().zip(&other.words) {
            let next = *a | b;
            if next != *a {
                *a = next;
                changed = true;
            }
        }
        changed
    }

    fn for_each_set(&self, mut f: impl FnMut(usize)) {
        for (wi, &w) in self.words.iter().enumerate() {
            let mut bits = w;
            while bits != 0 {
                let tz = bits.trailing_zeros() as usize;
                f(wi * 64 + tz);
                bits &= bits - 1;
            }
        }
    }
}

/// Computes a liveness-colored Uchiguri frame layout for a single function `func`.
///
/// - Parameter slots (`0..func.params.len()`) and address-taken locals (`AddrLocal`) are pinned
///   so callers and pointers always observe stable, non-overlapping storage.
/// - All non-pinned locals and SSA temporaries are analyzed via exact backward CFG liveness
///   (including `Phi` copy-edge interference) and packed into the lowest non-overlapping
///   aligned offsets.
pub fn layout_function_frame(
    program: &IrProgram,
    func: &IrFunction,
    max_align: u32,
    frame_align: u32,
) -> FunctionFrameLayout {
    layout_function_frame_with_byte_priority(program, func, max_align, frame_align, false)
}

/// Prefer short byte displacements on targets where byte accesses have
/// a smaller immediate range than word accesses. Pinned slots stay fixed.
pub fn layout_function_frame_with_byte_priority(
    program: &IrProgram,
    func: &IrFunction,
    max_align: u32,
    frame_align: u32,
    byte_first: bool,
) -> FunctionFrameLayout {
    let mut escaped_slots: HashSet<SlotId> = HashSet::new();
    for bb in &func.blocks {
        for inst in &bb.insts {
            if let IrInst::AddrLocal { slot, .. } = inst {
                escaped_slots.insert(*slot);
            }
        }
    }

    // 1. Place pinned locals (parameters + escaped locals) first at offset 0..pinned_end.
    let mut slot_offs = vec![0u32; func.locals.len()];
    let mut pinned_cur = 0u32;
    let mut slot_to_obj: Vec<Option<usize>> = vec![None; func.locals.len()];
    let mut obj_sizes: Vec<u32> = Vec::new();
    let mut obj_aligns: Vec<u32> = Vec::new();

    for (si, loc) in func.locals.iter().enumerate() {
        let sz = program.type_size_u32(&loc.ty).max(1);
        let align = align_for_size(sz, max_align);
        let is_pinned = si < func.param_count || escaped_slots.contains(&(si as SlotId));
        if is_pinned {
            let off = align_up(pinned_cur, align);
            slot_offs[si] = off;
            pinned_cur = off + sz;
        } else {
            let obj = obj_sizes.len();
            slot_to_obj[si] = Some(obj);
            obj_sizes.push(sz);
            obj_aligns.push(align);
        }
    }

    // 2. Collect all SSA values defined in `func`.
    let mut val_defs: Vec<(ValueId, u16, usize)> = Vec::new();
    let mut val_to_obj: HashMap<ValueId, usize> = HashMap::new();
    for bb in &func.blocks {
        for inst in &bb.insts {
            if let Some((dst, raw_sz)) = program.inst_dst_and_size(inst)
                && !val_to_obj.contains_key(&dst)
            {
                let sz = raw_sz.max(1);
                let obj = obj_sizes.len();
                val_to_obj.insert(dst, obj);
                val_defs.push((dst, sz, obj));
                obj_sizes.push(sz as u32);
                obj_aligns.push(align_for_size(sz as u32, max_align));
            }
        }
    }

    let num_objs = obj_sizes.len();
    if num_objs == 0 {
        return FunctionFrameLayout {
            frame_size: align_up(pinned_cur, frame_align),
            slot_offs,
            val_offs: Vec::new(),
        };
    }

    // 3. Build CFG successor/predecessor maps and Phi-edge copy tables.
    let num_blocks = func.blocks.len();
    let mut id_to_bi: HashMap<BlockId, usize> = HashMap::with_capacity(num_blocks);
    for (bi, bb) in func.blocks.iter().enumerate() {
        id_to_bi.insert(bb.id, bi);
    }

    let mut succs: Vec<Vec<usize>> = vec![Vec::new(); num_blocks];
    for (bi, bb) in func.blocks.iter().enumerate() {
        match bb.term {
            Terminator::Goto(t) => {
                if let Some(&ti) = id_to_bi.get(&t) {
                    succs[bi].push(ti);
                }
            }
            Terminator::Branch {
                then_bb, else_bb, ..
            } => {
                if let Some(&ti) = id_to_bi.get(&then_bb) {
                    succs[bi].push(ti);
                }
                if let Some(&ei) = id_to_bi.get(&else_bb)
                    && !succs[bi].contains(&ei)
                {
                    succs[bi].push(ei);
                }
            }
            Terminator::Return(_) | Terminator::Unreachable => {}
        }
    }

    // `phi_dsts[bi]` = all Phi dst objects in block `bi`.
    // `phi_edge_copies[(pred_bi, succ_bi)]` = `(dst_obj, src_obj)` copied on `pred_bi -> succ_bi`.
    let mut phi_dsts: Vec<Vec<usize>> = vec![Vec::new(); num_blocks];
    let mut phi_edge_copies: HashMap<(usize, usize), Vec<(usize, usize)>> = HashMap::new();
    for (bi, bb) in func.blocks.iter().enumerate() {
        for inst in &bb.insts {
            if let IrInst::Phi { dst, incoming, .. } = inst
                && let Some(&d_obj) = val_to_obj.get(dst)
            {
                phi_dsts[bi].push(d_obj);
                for &(pred_id, val) in incoming {
                    if let (Some(&p_bi), Some(&s_obj)) =
                        (id_to_bi.get(&pred_id), val_to_obj.get(&val))
                    {
                        phi_edge_copies
                            .entry((p_bi, bi))
                            .or_default()
                            .push((d_obj, s_obj));
                    }
                }
            }
        }
    }

    // 4. Backward dataflow liveness fixed-point over CFG.
    let mut live_in: Vec<BitSet> = (0..num_blocks).map(|_| BitSet::new(num_objs)).collect();
    let mut live_out: Vec<BitSet> = (0..num_blocks).map(|_| BitSet::new(num_objs)).collect();

    loop {
        let mut changed = false;
        for bi in (0..num_blocks).rev() {
            let mut out = BitSet::new(num_objs);
            for &si in &succs[bi] {
                let mut succ_in = live_in[si].clone();
                for &pd in &phi_dsts[si] {
                    succ_in.remove(pd);
                }
                out.union_from(&succ_in);
                if let Some(copies) = phi_edge_copies.get(&(bi, si)) {
                    for &(_, s_obj) in copies {
                        out.insert(s_obj);
                    }
                }
            }

            let mut cur = out.clone();
            match func.blocks[bi].term {
                Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } => {
                    if let Some(&o) = val_to_obj.get(&v) {
                        cur.insert(o);
                    }
                }
                Terminator::Return(None) | Terminator::Goto(_) | Terminator::Unreachable => {}
            }

            for inst in func.blocks[bi].insts.iter().rev() {
                if matches!(inst, IrInst::Phi { .. }) {
                    continue;
                }
                step_liveness_backward(inst, &slot_to_obj, &val_to_obj, &mut cur);
            }

            if live_out[bi].union_from(&out) {
                changed = true;
            }
            if live_in[bi].union_from(&cur) {
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    // 5. Build exact interference graph.
    let mut interfere: Vec<BitSet> = (0..num_objs).map(|_| BitSet::new(num_objs)).collect();
    let add_edge = |interfere: &mut [BitSet], a: usize, b: usize| {
        if a != b {
            interfere[a].insert(b);
            interfere[b].insert(a);
        }
    };

    for bi in 0..num_blocks {
        // Phi edge interference: all dsts/srcs on an edge interfere with each other and with
        // every live-through value entering `si`, so sequential phi copies never clobber sources.
        for &si in &succs[bi] {
            if let Some(copies) = phi_edge_copies.get(&(bi, si)) {
                let mut live_through = live_in[si].clone();
                for &pd in &phi_dsts[si] {
                    live_through.remove(pd);
                }
                for &(d_obj, _) in copies {
                    live_through.for_each_set(|v| add_edge(&mut interfere, d_obj, v));
                    for &(d2, s2) in copies {
                        add_edge(&mut interfere, d_obj, d2);
                        add_edge(&mut interfere, d_obj, s2);
                    }
                }
            }
        }

        let mut cur = live_out[bi].clone();
        match func.blocks[bi].term {
            Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } => {
                if let Some(&o) = val_to_obj.get(&v) {
                    cur.insert(o);
                }
            }
            Terminator::Return(None) | Terminator::Goto(_) | Terminator::Unreachable => {}
        }

        for inst in func.blocks[bi].insts.iter().rev() {
            if matches!(inst, IrInst::Phi { .. }) {
                continue;
            }
            // Any defined object interferes with everything live immediately after this inst
            // (including dead defs, since codegen still writes to the dst slot) AND with this
            // instruction's own inputs so multi-step lowerings (e.g. MakeSlice) never clobber an
            // input before reading it.
            if let Some(d_obj) = inst_def_obj(inst, &slot_to_obj, &val_to_obj) {
                cur.for_each_set(|v| add_edge(&mut interfere, d_obj, v));
                if let IrInst::LoadLocal { slot, .. } = inst
                    && let Some(Some(o)) = slot_to_obj.get(*slot as usize)
                {
                    add_edge(&mut interfere, d_obj, *o);
                }
                inst.for_each_use(|v| {
                    if let Some(&o) = val_to_obj.get(&v) {
                        add_edge(&mut interfere, d_obj, o);
                    }
                });
                cur.remove(d_obj);
            }
            inst_add_use_objs(inst, &slot_to_obj, &val_to_obj, &mut cur);
        }
    }

    // 6. Greedy first-fit offset packing (largest alignment & size first to reduce fragmentation).
    // When `byte_first` is enabled (e.g. pi32v2 where b[r15+imm] <= 255, h[r15+imm] <= 510,
    // [r15+imm] <= 1020), prioritize 1-byte slots first and 2-byte halfword slots second (#919).
    let mut order: Vec<usize> = (0..num_objs).collect();
    let narrow_tier = |sz: u32| -> u8 {
        if !byte_first {
            2
        } else if sz == 1 {
            0
        } else if sz == 2 {
            1
        } else {
            2
        }
    };
    order.sort_unstable_by(|&a, &b| {
        narrow_tier(obj_sizes[a])
            .cmp(&narrow_tier(obj_sizes[b]))
            .then_with(|| obj_aligns[b].cmp(&obj_aligns[a]))
            .then_with(|| obj_sizes[b].cmp(&obj_sizes[a]))
            .then_with(|| a.cmp(&b))
    });

    let mut obj_offs: Vec<Option<u32>> = vec![None; num_objs];
    let mut max_end = pinned_cur;
    let mut occupied: Vec<(u32, u32)> = Vec::new();

    for u in order {
        let sz = obj_sizes[u];
        let align = obj_aligns[u];
        occupied.clear();
        interfere[u].for_each_set(|v| {
            if let Some(vo) = obj_offs[v] {
                occupied.push((vo, vo + obj_sizes[v]));
            }
        });
        occupied.sort_unstable_by_key(|&(s, _)| s);

        let mut cand = align_up(pinned_cur, align);
        for &(s, e) in &occupied {
            if cand + sz <= s {
                break;
            }
            if cand < e {
                cand = align_up(e, align);
            }
        }
        obj_offs[u] = Some(cand);
        max_end = max_end.max(cand + sz);
    }

    for (si, opt_obj) in slot_to_obj.iter().enumerate() {
        if let Some(obj) = opt_obj {
            slot_offs[si] = obj_offs[*obj].unwrap_or(pinned_cur);
        }
    }
    let val_offs: Vec<(ValueId, u16, u32)> = val_defs
        .into_iter()
        .map(|(vid, sz, obj)| (vid, sz, obj_offs[obj].unwrap_or(pinned_cur)))
        .collect();

    FunctionFrameLayout {
        frame_size: align_up(max_end, frame_align),
        slot_offs,
        val_offs,
    }
}

fn inst_def_obj(
    inst: &IrInst,
    slot_to_obj: &[Option<usize>],
    val_to_obj: &HashMap<ValueId, usize>,
) -> Option<usize> {
    match inst {
        IrInst::StoreLocal { slot, .. } => slot_to_obj.get(*slot as usize).copied().flatten(),
        _ => inst.dst().and_then(|d| val_to_obj.get(&d).copied()),
    }
}

fn inst_add_use_objs(
    inst: &IrInst,
    slot_to_obj: &[Option<usize>],
    val_to_obj: &HashMap<ValueId, usize>,
    live: &mut BitSet,
) {
    if let IrInst::LoadLocal { slot, .. } = inst
        && let Some(Some(o)) = slot_to_obj.get(*slot as usize)
    {
        live.insert(*o);
    }
    inst.for_each_use(|v| {
        if let Some(&o) = val_to_obj.get(&v) {
            live.insert(o);
        }
    });
}

fn step_liveness_backward(
    inst: &IrInst,
    slot_to_obj: &[Option<usize>],
    val_to_obj: &HashMap<ValueId, usize>,
    live: &mut BitSet,
) {
    if let Some(d_obj) = inst_def_obj(inst, slot_to_obj, val_to_obj) {
        live.remove(d_obj);
    }
    inst_add_use_objs(inst, slot_to_obj, val_to_obj, live);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ArithMode, BasicBlock, IntType, IrBinOp, IrType, LocalSlot};

    fn make_fn(
        name: &str,
        param_count: usize,
        locals: Vec<LocalSlot>,
        blocks: Vec<BasicBlock>,
        next_val: u32,
    ) -> IrFunction {
        IrFunction {
            id: 0,
            name: name.to_string(),
            is_pub: true,
            inline_hint: Default::default(),
            is_hot: false,
            branch_hints: Default::default(),
            unroll_hints: Default::default(),
            param_count,
            locals,
            ret_ty: IrType::Int(IntType::U32),
            is_test: false,
            expected_panic: None,
            is_reentrant: false,
            interrupt_source: None,
            isr_using: None,
            requires_banks: Vec::new(),
            requires_di: false,
            overlay_state: None,
            owner_state: None,
            mock_target: None,
            export_name: None,
            cycle_budget: None,
            loop_bounds: HashMap::new(),
            blocks,
            next_val,
        }
    }

    #[test]
    fn reuses_non_overlapping_ssa_slots_and_preserves_interference() {
        // v0 = 1; v1 = v0 + v0; v2 = v1 + v1; v3 = v2 + v2; return v3
        // At most 2 u32 values are simultaneously live (def + its input), so frame_size == 8 bytes
        // instead of 16 bytes without coloring.
        let mut prog = IrProgram::default();
        let u32t = IrType::Int(IntType::U32);
        let func = make_fn(
            "chain",
            0,
            Vec::new(),
            vec![BasicBlock {
                id: 0,
                insts: vec![
                    IrInst::ConstInt {
                        dst: 0,
                        val: 1,
                        ty: u32t.clone(),
                    },
                    IrInst::BinOp {
                        dst: 1,
                        op: IrBinOp::Add,
                        mode: ArithMode::Wrapping,
                        ty: u32t.clone(),
                        lhs: 0,
                        rhs: 0,
                        site_id: 0,
                    },
                    IrInst::BinOp {
                        dst: 2,
                        op: IrBinOp::Add,
                        mode: ArithMode::Wrapping,
                        ty: u32t.clone(),
                        lhs: 1,
                        rhs: 1,
                        site_id: 0,
                    },
                    IrInst::BinOp {
                        dst: 3,
                        op: IrBinOp::Add,
                        mode: ArithMode::Wrapping,
                        ty: u32t.clone(),
                        lhs: 2,
                        rhs: 2,
                        site_id: 0,
                    },
                ],
                term: Terminator::Return(Some(3)),
            }],
            4,
        );
        prog.functions.push(func);
        let fl = layout_function_frame(&prog, &prog.functions[0], 4, 4);
        assert_eq!(fl.frame_size, 8, "4 sequential u32s should color into 8B");
        let off = |vid: ValueId| fl.val_offs.iter().find(|v| v.0 == vid).unwrap().2;
        assert_eq!(off(0), off(2));
        assert_eq!(off(1), off(3));
        assert_ne!(off(0), off(1));
    }

    #[test]
    fn byte_priority_keeps_flags_low_and_words_aligned() {
        let prog = IrProgram::default();
        let word = IrType::Int(IntType::U32);
        let byte = IrType::Int(IntType::U8);
        let f = make_fn(
            "flags",
            0,
            vec![],
            vec![BasicBlock {
                id: 0,
                insts: vec![
                    IrInst::ConstInt {
                        dst: 0,
                        val: 7,
                        ty: word,
                    },
                    IrInst::ConstInt {
                        dst: 1,
                        val: 1,
                        ty: byte,
                    },
                ],
                term: Terminator::Return(Some(0)),
            }],
            2,
        );
        let standard = layout_function_frame(&prog, &f, 4, 4);
        let compact = layout_function_frame_with_byte_priority(&prog, &f, 4, 4, true);
        assert_eq!(standard.val_offs, [(0, 4, 0), (1, 1, 4)]);
        assert_eq!(compact.val_offs, [(0, 4, 4), (1, 1, 0)]);
        assert_eq!(compact.frame_size, standard.frame_size);
    }

    #[test]
    fn pins_params_and_escaped_locals_separately() {
        let mut prog = IrProgram::default();
        let u32t = IrType::Int(IntType::U32);
        let func = make_fn(
            "pinned",
            1,
            vec![
                LocalSlot {
                    id: 0,
                    name: "p".to_string(),
                    ty: u32t.clone(),
                    mutable: false,
                },
                LocalSlot {
                    id: 1,
                    name: "esc".to_string(),
                    ty: u32t.clone(),
                    mutable: true,
                },
            ],
            vec![BasicBlock {
                id: 0,
                insts: vec![
                    IrInst::AddrLocal { dst: 0, slot: 1 },
                    IrInst::LoadLocal {
                        dst: 1,
                        slot: 0,
                        ty: u32t.clone(),
                    },
                ],
                term: Terminator::Return(Some(1)),
            }],
            2,
        );
        prog.functions.push(func);
        let fl = layout_function_frame(&prog, &prog.functions[0], 4, 4);
        assert_eq!(fl.slot_offs[0], 0);
        assert_eq!(fl.slot_offs[1], 4);
        // SSA values placed after pinned region (offset >= 8).
        for &(_, _, off) in &fl.val_offs {
            assert!(off >= 8);
        }
    }
}
