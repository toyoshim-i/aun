//! Liveness-based *Uchiguri* intra-function frame slot coloring.
//!
//! Assigns byte offsets within a single function's static frame so that non-overlapping
//! non-escaped locals and SSA temporaries share storage, shrinking Uchiguri state frames
//! without changing any language semantics.

use crate::{BlockId, IrFunction, IrInst, IrProgram, SlotId, ValueId};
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

/// Address-space placement of a local slot or SSA temporary inside a dual-space frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DualSpaceSlot {
    /// Short-addressable fast space (e.g. Direct Page / Zero Page).
    Fast(u32),
    /// General RAM spill space (e.g. WRAM / ARAM).
    Main(u32),
}

/// Computed intra-function relative offsets for a dual-space (Fast DP/ZP + Main RAM) *Uchiguri* frame.
#[derive(Debug, Clone)]
pub struct DualSpaceFrameLayout {
    pub fast_size: u32,
    pub main_size: u32,
    pub slot_offs: Vec<DualSpaceSlot>,
    pub val_offs: Vec<(ValueId, u16, DualSpaceSlot)>,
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
    layout_frame(
        program,
        func,
        max_align,
        frame_align,
        byte_first,
        &HashMap::new(),
    )
}

/// Like [`layout_function_frame`], but gives each `LoadLocal` result in `load_aliases` the
/// storage of its slot, whose live range then covers the uses of the result.
///
/// `load_aliases` must come from [`crate::regalloc::stable_local_loads`] with loads as wide as
/// their slot.
pub fn layout_function_frame_sharing_loads(
    program: &IrProgram,
    func: &IrFunction,
    max_align: u32,
    frame_align: u32,
    load_aliases: &HashMap<ValueId, SlotId>,
) -> FunctionFrameLayout {
    layout_frame(program, func, max_align, frame_align, false, load_aliases)
}

fn layout_frame(
    program: &IrProgram,
    func: &IrFunction,
    max_align: u32,
    frame_align: u32,
    byte_first: bool,
    load_aliases: &HashMap<ValueId, SlotId>,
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
    let mut shared_vals: Vec<(ValueId, u16, SlotId)> = Vec::new();
    for bb in &func.blocks {
        for inst in &bb.insts {
            if let Some((dst, raw_sz)) = program.inst_dst_and_size(inst)
                && !val_to_obj.contains_key(&dst)
            {
                let sz = raw_sz.max(1);
                if let Some(&slot) = load_aliases.get(&dst) {
                    // Pinned slots have no object: they are never reused.
                    if let Some(obj) = slot_to_obj[slot as usize] {
                        val_to_obj.insert(dst, obj);
                    }
                    shared_vals.push((dst, sz, slot));
                    continue;
                }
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
            val_offs: shared_vals
                .into_iter()
                .map(|(vid, sz, slot)| (vid, sz, slot_offs[slot as usize]))
                .collect(),
            slot_offs,
        };
    }

    let interfere = build_interference_graph(func, num_objs, &slot_to_obj, &val_to_obj);

    // Greedy first-fit offset packing (largest alignment & size first to reduce fragmentation).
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

    let (obj_offs, max_end) =
        pack_colored_pool(&order, pinned_cur, &obj_sizes, &obj_aligns, &interfere);

    for (si, opt_obj) in slot_to_obj.iter().enumerate() {
        if let Some(obj) = opt_obj {
            slot_offs[si] = obj_offs[*obj].unwrap_or(pinned_cur);
        }
    }
    let val_offs: Vec<(ValueId, u16, u32)> = val_defs
        .into_iter()
        .map(|(vid, sz, obj)| (vid, sz, obj_offs[obj].unwrap_or(pinned_cur)))
        .chain(
            shared_vals
                .iter()
                .map(|&(vid, sz, slot)| (vid, sz, slot_offs[slot as usize])),
        )
        .collect();

    FunctionFrameLayout {
        frame_size: align_up(max_end, frame_align),
        slot_offs,
        val_offs,
    }
}

/// Computes a liveness-colored dual-space *Uchiguri* frame layout for targets with a
/// small fast page (Direct Page / Zero Page) backed by general RAM (`65816`, `spc700`).
///
/// - Parameter slots and `AddrLocal`-escaped locals are pinned in their assigned pool.
/// - Non-pinned locals in each pool are liveness-colored via exact backward CFG liveness.
/// - Small (`<= 4B`) SSA temporaries are liveness-colored as a contiguous unit and placed
///   in the fast pool when the span fits `fast_total_budget`, preventing multi-byte values
///   from straddling the fast/main boundary; larger (`> 4B`) SSA temporaries are liveness-
///   colored directly in the main RAM pool.
pub fn layout_dual_space_function_frame(
    program: &IrProgram,
    func: &IrFunction,
    fast_local_budget: u32,
    fast_total_budget: u32,
    is_explicit_fast: impl Fn(Option<&str>) -> bool,
    is_explicit_main: impl Fn(Option<&str>) -> bool,
    is_fast_preferred: impl Fn(&crate::IrType) -> bool,
) -> DualSpaceFrameLayout {
    let mut escaped_slots: HashSet<SlotId> = HashSet::new();
    for bb in &func.blocks {
        for inst in &bb.insts {
            if let IrInst::AddrLocal { slot, .. } = inst {
                escaped_slots.insert(*slot);
            }
        }
    }

    let mut slot_offs = vec![DualSpaceSlot::Main(0); func.locals.len()];
    let mut fast_pinned_cur = 0u32;
    let mut main_pinned_cur = 0u32;

    let mut slot_to_obj: Vec<Option<usize>> = vec![None; func.locals.len()];
    let mut obj_sizes: Vec<u32> = Vec::new();
    let mut obj_aligns: Vec<u32> = Vec::new();
    let mut fast_local_objs: Vec<(usize, bool /* explicit */)> = Vec::new();
    let mut main_local_objs: Vec<usize> = Vec::new();

    for (si, loc) in func.locals.iter().enumerate() {
        let sz = program.type_size_u32(&loc.ty).max(1);
        let sp = loc.space.as_deref();
        let explicit_fast = is_explicit_fast(sp);
        let explicit_main = is_explicit_main(sp);
        let wants_fast = explicit_fast || (!explicit_main && is_fast_preferred(&loc.ty));
        let is_pinned = si < func.param_count || escaped_slots.contains(&(si as SlotId));

        if is_pinned {
            if explicit_fast || (wants_fast && fast_pinned_cur + sz <= fast_local_budget) {
                slot_offs[si] = DualSpaceSlot::Fast(fast_pinned_cur);
                fast_pinned_cur += sz;
            } else {
                slot_offs[si] = DualSpaceSlot::Main(main_pinned_cur);
                main_pinned_cur += sz;
            }
        } else {
            let obj = obj_sizes.len();
            slot_to_obj[si] = Some(obj);
            obj_sizes.push(sz);
            obj_aligns.push(1);
            if wants_fast {
                fast_local_objs.push((obj, explicit_fast));
            } else {
                main_local_objs.push(obj);
            }
        }
    }

    let mut val_defs: Vec<(ValueId, u16, usize)> = Vec::new();
    let mut val_to_obj: HashMap<ValueId, usize> = HashMap::new();
    let mut small_val_objs: Vec<usize> = Vec::new();
    let mut large_val_objs: Vec<usize> = Vec::new();
    for bb in &func.blocks {
        for inst in &bb.insts {
            if let Some((dst, raw_sz)) = program.inst_dst_and_size(inst)
                && !val_to_obj.contains_key(&dst)
            {
                let sz = raw_sz.max(1);
                let obj = obj_sizes.len();
                val_to_obj.insert(dst, obj);
                val_defs.push((dst, sz, obj));
                obj_sizes.push(u32::from(sz));
                obj_aligns.push(1);
                if sz <= 4 {
                    small_val_objs.push(obj);
                } else {
                    large_val_objs.push(obj);
                }
            }
        }
    }

    let num_objs = obj_sizes.len();
    if num_objs == 0 {
        return DualSpaceFrameLayout {
            fast_size: fast_pinned_cur,
            main_size: main_pinned_cur,
            slot_offs,
            val_offs: Vec::new(),
        };
    }

    let interfere = build_interference_graph(func, num_objs, &slot_to_obj, &val_to_obj);

    // 1. Color fast-pool locals (explicit first, then largest first); overflow non-explicit
    //    locals into `main_local_objs` if they would exceed `fast_local_budget`.
    fast_local_objs.sort_unstable_by(|&(a, ea), &(b, eb)| {
        eb.cmp(&ea)
            .then_with(|| obj_sizes[b].cmp(&obj_sizes[a]))
            .then_with(|| a.cmp(&b))
    });
    let mut obj_placement: Vec<Option<DualSpaceSlot>> = vec![None; num_objs];
    let mut fast_offs: Vec<Option<u32>> = vec![None; num_objs];
    let mut fast_locals_end = fast_pinned_cur;
    let mut occupied: Vec<(u32, u32)> = Vec::new();

    for (u, explicit) in fast_local_objs {
        let sz = obj_sizes[u];
        occupied.clear();
        interfere[u].for_each_set(|v| {
            if let Some(vo) = fast_offs[v] {
                occupied.push((vo, vo + obj_sizes[v]));
            }
        });
        occupied.sort_unstable_by_key(|&(s, _)| s);
        let mut cand = fast_pinned_cur;
        for &(s, e) in &occupied {
            if cand + sz <= s {
                break;
            }
            if cand < e {
                cand = e;
            }
        }
        if !explicit && cand + sz > fast_local_budget {
            main_local_objs.push(u);
        } else {
            fast_offs[u] = Some(cand);
            obj_placement[u] = Some(DualSpaceSlot::Fast(cand));
            fast_locals_end = fast_locals_end.max(cand + sz);
        }
    }

    // 2. Color main-pool locals starting at `main_pinned_cur`.
    main_local_objs
        .sort_unstable_by(|&a, &b| obj_sizes[b].cmp(&obj_sizes[a]).then_with(|| a.cmp(&b)));
    let (main_local_offs, main_locals_end) = pack_colored_pool(
        &main_local_objs,
        main_pinned_cur,
        &obj_sizes,
        &obj_aligns,
        &interfere,
    );
    for &u in &main_local_objs {
        if let Some(off) = main_local_offs[u] {
            obj_placement[u] = Some(DualSpaceSlot::Main(off));
        }
    }

    // 3. Color small (`<= 4B`) SSA values as one contiguous span; place in Fast if it fits
    //    `fast_total_budget`, otherwise spill the whole small-SSA span to Main.
    small_val_objs
        .sort_unstable_by(|&a, &b| obj_sizes[b].cmp(&obj_sizes[a]).then_with(|| a.cmp(&b)));
    let (small_rel_offs, small_span) =
        pack_colored_pool(&small_val_objs, 0, &obj_sizes, &obj_aligns, &interfere);
    let mut fast_size = fast_locals_end;
    let mut main_size = main_locals_end;
    if small_span > 0 {
        if fast_locals_end + small_span <= fast_total_budget {
            for &u in &small_val_objs {
                if let Some(rel) = small_rel_offs[u] {
                    obj_placement[u] = Some(DualSpaceSlot::Fast(fast_locals_end + rel));
                }
            }
            fast_size = fast_locals_end + small_span;
        } else {
            for &u in &small_val_objs {
                if let Some(rel) = small_rel_offs[u] {
                    obj_placement[u] = Some(DualSpaceSlot::Main(main_locals_end + rel));
                }
            }
            main_size = main_locals_end + small_span;
        }
    }

    // 4. Color large (`> 4B`) SSA values directly into Main starting at `main_size`.
    if !large_val_objs.is_empty() {
        large_val_objs
            .sort_unstable_by(|&a, &b| obj_sizes[b].cmp(&obj_sizes[a]).then_with(|| a.cmp(&b)));
        let (large_offs, new_main_end) = pack_colored_pool(
            &large_val_objs,
            main_size,
            &obj_sizes,
            &obj_aligns,
            &interfere,
        );
        for &u in &large_val_objs {
            if let Some(off) = large_offs[u] {
                obj_placement[u] = Some(DualSpaceSlot::Main(off));
            }
        }
        main_size = new_main_end;
    }

    for (si, opt_obj) in slot_to_obj.iter().enumerate() {
        if let Some(obj) = opt_obj {
            slot_offs[si] = obj_placement[*obj].unwrap_or(DualSpaceSlot::Main(main_pinned_cur));
        }
    }
    let val_offs: Vec<(ValueId, u16, DualSpaceSlot)> = val_defs
        .into_iter()
        .map(|(vid, sz, obj)| {
            (
                vid,
                sz,
                obj_placement[obj].unwrap_or(DualSpaceSlot::Main(main_locals_end)),
            )
        })
        .collect();

    DualSpaceFrameLayout {
        fast_size,
        main_size,
        slot_offs,
        val_offs,
    }
}

fn build_interference_graph(
    func: &IrFunction,
    num_objs: usize,
    slot_to_obj: &[Option<usize>],
    val_to_obj: &HashMap<ValueId, usize>,
) -> Vec<BitSet> {
    // Build CFG successor/predecessor maps and Phi-edge copy tables.
    let num_blocks = func.blocks.len();
    let mut id_to_bi: HashMap<BlockId, usize> = HashMap::with_capacity(num_blocks);
    for (bi, bb) in func.blocks.iter().enumerate() {
        id_to_bi.insert(bb.id, bi);
    }

    let mut succs: Vec<Vec<usize>> = vec![Vec::new(); num_blocks];
    for (bi, bb) in func.blocks.iter().enumerate() {
        bb.term.for_each_succ(|t| {
            if let Some(&ti) = id_to_bi.get(&t)
                && !succs[bi].contains(&ti)
            {
                succs[bi].push(ti);
            }
        });
    }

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

    // Backward dataflow liveness fixed-point over CFG.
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
            func.blocks[bi].term.for_each_use(|v| {
                if let Some(&o) = val_to_obj.get(&v) {
                    cur.insert(o);
                }
            });

            for inst in func.blocks[bi].insts.iter().rev() {
                if matches!(inst, IrInst::Phi { .. }) {
                    continue;
                }
                step_liveness_backward(inst, slot_to_obj, val_to_obj, &mut cur);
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

    // Build exact interference graph.
    let mut interfere: Vec<BitSet> = (0..num_objs).map(|_| BitSet::new(num_objs)).collect();
    let add_edge = |interfere: &mut [BitSet], a: usize, b: usize| {
        if a != b {
            interfere[a].insert(b);
            interfere[b].insert(a);
        }
    };

    for bi in 0..num_blocks {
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
        func.blocks[bi].term.for_each_use(|v| {
            if let Some(&o) = val_to_obj.get(&v) {
                cur.insert(o);
            }
        });

        for inst in func.blocks[bi].insts.iter().rev() {
            if matches!(inst, IrInst::Phi { .. }) {
                continue;
            }
            if let Some(d_obj) = inst_def_obj(inst, slot_to_obj, val_to_obj) {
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
            inst_add_use_objs(inst, slot_to_obj, val_to_obj, &mut cur);
        }
    }

    interfere
}

fn pack_colored_pool(
    order: &[usize],
    base_off: u32,
    obj_sizes: &[u32],
    obj_aligns: &[u32],
    interfere: &[BitSet],
) -> (Vec<Option<u32>>, u32) {
    let mut obj_offs: Vec<Option<u32>> = vec![None; obj_sizes.len()];
    let mut max_end = base_off;
    let mut occupied: Vec<(u32, u32)> = Vec::new();

    for &u in order {
        let sz = obj_sizes[u];
        let align = obj_aligns[u];
        occupied.clear();
        interfere[u].for_each_set(|v| {
            if let Some(vo) = obj_offs[v] {
                occupied.push((vo, vo + obj_sizes[v]));
            }
        });
        occupied.sort_unstable_by_key(|&(s, _)| s);

        let mut cand = align_up(base_off, align);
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

    (obj_offs, max_end)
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
    use crate::{ArithMode, BasicBlock, IntType, IrBinOp, IrType, LocalSlot, Terminator};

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
            allow_regs: Vec::new(),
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
            ..Default::default()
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
    fn shared_loads_live_in_their_slot_until_the_last_use() {
        // v0 = load p; v1 = 1; v2 = v0 + v1; return v2
        let prog = IrProgram::default();
        let ty = IrType::Int(IntType::U32);
        let f = make_fn(
            "load",
            1,
            vec![LocalSlot::new(0, "p".into(), ty.clone(), false)],
            vec![BasicBlock {
                id: 0,
                insts: vec![
                    IrInst::LoadLocal {
                        dst: 0,
                        slot: 0,
                        ty: ty.clone(),
                    },
                    IrInst::ConstInt {
                        dst: 1,
                        val: 1,
                        ty: ty.clone(),
                    },
                    IrInst::BinOp {
                        dst: 2,
                        op: IrBinOp::Add,
                        mode: ArithMode::Wrapping,
                        ty,
                        lhs: 0,
                        rhs: 1,
                        site_id: 0,
                    },
                ],
                term: Terminator::Return(Some(2)),
            }],
            3,
        );
        let loads = crate::regalloc::stable_local_loads(&f, |_, _, _| true);
        let fl = layout_function_frame_sharing_loads(&prog, &f, 4, 4, &loads);
        let off = |vid: ValueId| fl.val_offs.iter().find(|v| v.0 == vid).unwrap().2;
        assert_eq!(off(0), fl.slot_offs[0]);
        assert_ne!(off(1), off(0));
        assert_eq!(fl.frame_size, 12);
        assert_eq!(layout_function_frame(&prog, &f, 4, 4).frame_size, 16);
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
                LocalSlot::new(0, "p".to_string(), u32t.clone(), false),
                LocalSlot::new(1, "esc".to_string(), u32t.clone(), true),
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

    #[test]
    fn dual_space_colors_non_overlapping_small_ssa_in_fast_pool_and_spills_aggregates() {
        let mut prog = IrProgram::default();
        let u16t = IrType::Int(IntType::U16);
        let arr16 = IrType::Array {
            elem: Box::new(IrType::Int(IntType::U8)),
            len: 16,
        };
        let func = make_fn(
            "dual_space",
            1,
            vec![
                LocalSlot::new(0, "p".to_string(), u16t.clone(), false),
                LocalSlot::new(1, "buf".to_string(), arr16.clone(), true),
            ],
            vec![BasicBlock {
                id: 0,
                insts: vec![
                    IrInst::ConstInt {
                        dst: 0,
                        val: 1,
                        ty: u16t.clone(),
                    },
                    IrInst::BinOp {
                        dst: 1,
                        op: IrBinOp::Add,
                        mode: ArithMode::Wrapping,
                        ty: u16t.clone(),
                        lhs: 0,
                        rhs: 0,
                        site_id: 0,
                    },
                    IrInst::BinOp {
                        dst: 2,
                        op: IrBinOp::Add,
                        mode: ArithMode::Wrapping,
                        ty: u16t.clone(),
                        lhs: 1,
                        rhs: 1,
                        site_id: 0,
                    },
                    IrInst::LoadLocal {
                        dst: 3,
                        slot: 1,
                        ty: arr16.clone(),
                    },
                ],
                term: Terminator::Return(Some(2)),
            }],
            4,
        );
        prog.functions.push(func);
        let fl = layout_dual_space_function_frame(
            &prog,
            &prog.functions[0],
            48,
            64,
            |_| false,
            |_| false,
            |ty| matches!(ty, IrType::Int(_)),
        );
        // Param `p` (2B) pinned in Fast(0); large array `buf` (16B) placed in Main(0).
        assert_eq!(fl.slot_offs[0], DualSpaceSlot::Fast(0));
        assert_eq!(fl.slot_offs[1], DualSpaceSlot::Main(0));
        // 3 sequential u16 SSA values color into 4B (not 6B) in Fast starting at 2 -> fast_size == 6.
        assert_eq!(fl.fast_size, 6);
        let find_val = |vid: ValueId| fl.val_offs.iter().find(|v| v.0 == vid).unwrap().2;
        assert_eq!(find_val(0), find_val(2));
        assert!(matches!(find_val(0), DualSpaceSlot::Fast(_)));
        // 16B aggregate SSA value spills to Main.
        assert!(matches!(find_val(3), DualSpaceSlot::Main(_)));
    }
}
