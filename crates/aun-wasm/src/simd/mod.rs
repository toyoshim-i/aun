//! WebAssembly Fixed-Width SIMD (`simd128` / `v128`) memory lowering and
//! SoA loop auto-vectorization (#400, #419).

mod analyze;
use analyze::analyze_simd_loop;

use crate::codegen::{ModuleCtx, emit_val_read};
use crate::locals::FnLocals;
use crate::wasm_enc::FuncBuilder;
use aun_ir::{
    ArithMode, BlockId, IntType, IrBinOp, IrFunction, IrInst, IrType, IrUnOp, SlotId, Terminator,
    ValueId,
};
use std::collections::{HashMap, HashSet};

// =============================================================================
// Part 1: 16-byte `v128` Memory Operations
// =============================================================================

/// Emits a byte-copy loop copying `sz` bytes from `src_local` to `dst_local` using `cnt_local`,
/// using 16-byte `v128.load`/`v128.store` when `fb.simd128` is enabled (#400).
pub(crate) fn emit_copy_bytes_locals(
    fb: &mut FuncBuilder,
    dst_local: u32,
    src_local: u32,
    cnt_local: u32,
    sz: u32,
) {
    if sz == 0 {
        return;
    }
    if fb.simd128 && sz >= 16 {
        emit_copy_bytes_simd(fb, dst_local, src_local, cnt_local, sz);
        return;
    }
    if sz <= 16 {
        emit_copy_tail(fb, dst_local, src_local, 0, sz);
        return;
    }
    fb.i32_const(sz as i32);
    fb.local_set(cnt_local);
    fb.block_void();
    fb.loop_void();
    fb.local_get(cnt_local);
    fb.i32_eqz();
    fb.br_if(1);
    fb.local_get(dst_local);
    fb.local_get(src_local);
    fb.i32_load8_u(0);
    fb.i32_store8(0);
    fb.local_get(dst_local);
    fb.i32_const(1);
    fb.i32_add();
    fb.local_set(dst_local);
    fb.local_get(src_local);
    fb.i32_const(1);
    fb.i32_add();
    fb.local_set(src_local);
    fb.local_get(cnt_local);
    fb.i32_const(1);
    fb.i32_sub();
    fb.local_set(cnt_local);
    fb.br(0);
    fb.end();
    fb.end();
}

/// Copies `sz` bytes from `src_local` to `dst_local` using `v128.load`/`v128.store`
/// (16 bytes per iteration), with unrolled `i32`/`i8` tail for `sz % 16`.
pub(crate) fn emit_copy_bytes_simd(
    fb: &mut FuncBuilder,
    dst_local: u32,
    src_local: u32,
    cnt_local: u32,
    sz: u32,
) {
    if sz < 16 {
        emit_copy_tail(fb, dst_local, src_local, 0, sz);
        return;
    }
    if sz <= 64 {
        let mut off = 0u32;
        while off + 16 <= sz {
            fb.local_get(dst_local);
            fb.local_get(src_local);
            fb.v128_load(0, off);
            fb.v128_store(0, off);
            off += 16;
        }
        emit_copy_tail(fb, dst_local, src_local, off, sz - off);
        return;
    }
    let chunks = sz / 16;
    let rem = sz % 16;
    fb.i32_const(chunks as i32);
    fb.local_set(cnt_local);
    fb.block_void();
    fb.loop_void();
    fb.local_get(cnt_local);
    fb.i32_eqz();
    fb.br_if(1);
    fb.local_get(dst_local);
    fb.local_get(src_local);
    fb.v128_load(0, 0);
    fb.v128_store(0, 0);
    fb.local_get(dst_local);
    fb.i32_const(16);
    fb.i32_add();
    fb.local_set(dst_local);
    fb.local_get(src_local);
    fb.i32_const(16);
    fb.i32_add();
    fb.local_set(src_local);
    fb.local_get(cnt_local);
    fb.i32_const(1);
    fb.i32_sub();
    fb.local_set(cnt_local);
    fb.br(0);
    fb.end();
    fb.end();
    emit_copy_tail(fb, dst_local, src_local, 0, rem);
}

fn emit_copy_tail(fb: &mut FuncBuilder, dst_local: u32, src_local: u32, mut off: u32, rem: u32) {
    let end = off + rem;
    while off + 4 <= end {
        fb.local_get(dst_local);
        fb.local_get(src_local);
        fb.i32_load(0, off);
        fb.i32_store(0, off);
        off += 4;
    }
    while off < end {
        fb.local_get(dst_local);
        fb.local_get(src_local);
        fb.i32_load8_u(off);
        fb.i32_store8(off);
        off += 1;
    }
}

/// Fills `len` bytes at `dst_local` with zero using `v128.const 0` + `v128.store`.
pub(crate) fn emit_memzero_simd(
    fb: &mut FuncBuilder,
    dst_local: u32,
    cnt_local: u32,
    v128_local: u32,
    len: u32,
) {
    if len == 0 {
        return;
    }
    if len >= 16 {
        fb.v128_const([0u8; 16]);
        fb.local_set(v128_local);
    }
    emit_v128_store_repeated(fb, dst_local, cnt_local, v128_local, len, None);
}

/// Fills `len` bytes at `dst_local` with byte `val_local` using `i8x16.splat` + `v128.store`.
pub(crate) fn emit_memset_simd(
    fb: &mut FuncBuilder,
    dst_local: u32,
    val_local: u32,
    cnt_local: u32,
    v128_local: u32,
    len: u32,
) {
    if len == 0 {
        return;
    }
    if len >= 16 {
        fb.local_get(val_local);
        fb.i8x16_splat();
        fb.local_set(v128_local);
    }
    emit_v128_store_repeated(fb, dst_local, cnt_local, v128_local, len, Some(val_local));
}

fn emit_v128_store_repeated(
    fb: &mut FuncBuilder,
    dst_local: u32,
    cnt_local: u32,
    v128_local: u32,
    len: u32,
    scalar_byte_local: Option<u32>,
) {
    let tail_start = if len < 16 {
        0u32
    } else if len <= 64 {
        let mut off = 0u32;
        while off + 16 <= len {
            fb.local_get(dst_local);
            fb.local_get(v128_local);
            fb.v128_store(0, off);
            off += 16;
        }
        off
    } else {
        let chunks = len / 16;
        fb.i32_const(chunks as i32);
        fb.local_set(cnt_local);
        fb.block_void();
        fb.loop_void();
        fb.local_get(cnt_local);
        fb.i32_eqz();
        fb.br_if(1);
        fb.local_get(dst_local);
        fb.local_get(v128_local);
        fb.v128_store(0, 0);
        fb.local_get(dst_local);
        fb.i32_const(16);
        fb.i32_add();
        fb.local_set(dst_local);
        fb.local_get(cnt_local);
        fb.i32_const(1);
        fb.i32_sub();
        fb.local_set(cnt_local);
        fb.br(0);
        fb.end();
        fb.end();
        0
    };
    let rem = if len <= 64 {
        len - tail_start
    } else {
        len % 16
    };
    let mut off = tail_start;
    let end = tail_start + rem;
    if scalar_byte_local.is_none() {
        while off + 4 <= end {
            fb.local_get(dst_local);
            fb.i32_const(0);
            fb.i32_store(0, off);
            off += 4;
        }
    }
    while off < end {
        fb.local_get(dst_local);
        if let Some(vl) = scalar_byte_local {
            fb.local_get(vl);
        } else {
            fb.i32_const(0);
        }
        fb.i32_store8(off);
        off += 1;
    }
}

/// Emits `IrInst::MemFill` (replicate element 0 at `base_local` to `1..cnt`) using SIMD splat
/// when `esz` is 1/2/4 and total bytes `>= 16`. Returns `true` if handled.
pub(crate) fn try_emit_memfill_simd(
    fb: &mut FuncBuilder,
    dst_local: u32,
    src_local: u32,
    cnt_local: u32,
    v128_local: u32,
    esz: u32,
    cnt: u32,
) -> bool {
    let total = esz.saturating_mul(cnt);
    if total < 16 || !matches!(esz, 1 | 2 | 4) {
        return false;
    }
    // Load element 0 from `src_local` and splat into `v128_local`.
    fb.local_get(src_local);
    match esz {
        1 => {
            fb.i32_load8_u(0);
            fb.i8x16_splat();
        }
        2 => {
            fb.i32_load16_u(0);
            fb.i16x8_splat();
        }
        4 => {
            fb.i32_load(0, 0);
            fb.i32x4_splat();
        }
        _ => unreachable!(),
    }
    fb.local_set(v128_local);
    // Overwrite `0..total` (element 0 gets its own identical value, enabling 16B aligned chunks).
    fb.local_get(src_local);
    fb.local_set(dst_local);
    if total <= 64 {
        let mut off = 0u32;
        while off + 16 <= total {
            fb.local_get(dst_local);
            fb.local_get(v128_local);
            fb.v128_store(0, off);
            off += 16;
        }
        while off < total {
            fb.local_get(dst_local);
            fb.local_get(src_local);
            match esz {
                1 => {
                    fb.i32_load8_u(0);
                    fb.i32_store8(off);
                }
                2 => {
                    fb.i32_load16_u(0);
                    fb.i32_store16(off);
                }
                4 => {
                    fb.i32_load(0, 0);
                    fb.i32_store(0, off);
                }
                _ => unreachable!(),
            }
            off += esz;
        }
        return true;
    }
    let chunks = total / 16;
    let rem = total % 16;
    fb.i32_const(chunks as i32);
    fb.local_set(cnt_local);
    fb.block_void();
    fb.loop_void();
    fb.local_get(cnt_local);
    fb.i32_eqz();
    fb.br_if(1);
    fb.local_get(dst_local);
    fb.local_get(v128_local);
    fb.v128_store(0, 0);
    fb.local_get(dst_local);
    fb.i32_const(16);
    fb.i32_add();
    fb.local_set(dst_local);
    fb.local_get(cnt_local);
    fb.i32_const(1);
    fb.i32_sub();
    fb.local_set(cnt_local);
    fb.br(0);
    fb.end();
    fb.end();
    let mut off = 0u32;
    while off < rem {
        fb.local_get(dst_local);
        fb.local_get(src_local);
        match esz {
            1 => {
                fb.i32_load8_u(0);
                fb.i32_store8(off);
            }
            2 => {
                fb.i32_load16_u(0);
                fb.i32_store16(off);
            }
            4 => {
                fb.i32_load(0, 0);
                fb.i32_store(0, off);
            }
            _ => unreachable!(),
        }
        off += esz;
    }
    true
}

// =============================================================================
// Part 2: Fixed-Trip-Count SoA Loop Auto-Vectorization
// =============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum LaneKind {
    I8,
    U8,
    I16,
    U16,
    I32,
    U32,
}

impl LaneKind {
    fn from_ir(ty: &IrType) -> Option<Self> {
        let int_ty = match ty {
            IrType::Int(it) | IrType::Fixed { base: it, .. } => it,
            _ => return None,
        };
        match int_ty {
            IntType::I8 => Some(Self::I8),
            IntType::U8 => Some(Self::U8),
            IntType::I16 => Some(Self::I16),
            IntType::U16 => Some(Self::U16),
            IntType::I32 => Some(Self::I32),
            IntType::U32 => Some(Self::U32),
        }
    }

    const fn elem_bytes(self) -> u32 {
        match self {
            Self::I8 | Self::U8 => 1,
            Self::I16 | Self::U16 => 2,
            Self::I32 | Self::U32 => 4,
        }
    }

    const fn lanes(self) -> u32 {
        16 / self.elem_bytes()
    }

    const fn is_signed(self) -> bool {
        matches!(self, Self::I8 | Self::I16 | Self::I32)
    }
}

/// Canonical provenance of a loop-invariant array base address, used to prove non-aliasing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum BaseKey {
    Global(u32, u32),
    Local(SlotId, u32),
    Param(ValueId),
}

#[derive(Debug, Clone)]
enum VecExpr {
    Load {
        base_val: ValueId,
        /// `Some(ptr_phi_idx)` for OSR walking-pointer loops; `None` for indexed loops.
        walk_ptr_idx: Option<usize>,
        kind: LaneKind,
    },
    Splat {
        scalar_val: ValueId,
        kind: LaneKind,
    },
    BinOp {
        op: IrBinOp,
        mode: ArithMode,
        kind: LaneKind,
        lhs: Box<VecExpr>,
        rhs: Box<VecExpr>,
    },
    Shift {
        op: IrBinOp,
        kind: LaneKind,
        lhs: Box<VecExpr>,
        shift_val: ValueId,
    },
    UnOp {
        op: IrUnOp,
        kind: LaneKind,
        val: Box<VecExpr>,
    },
    MinMax {
        is_min: bool,
        kind: LaneKind,
        lhs: Box<VecExpr>,
        rhs: Box<VecExpr>,
    },
    /// Narrowing `i32` clamped to `[-32768, 32767]` (or `[0, 65535]`) into `i16`/`u16`.
    NarrowI32ToI16 {
        signed: bool,
        src: Box<VecExpr>,
    },
    /// Sign/zero-extending `i16`/`u16` array load into `i32x4` (`v128.load16x4_s/u`, #419).
    ExtendLoadI16ToI32 {
        signed: bool,
        base_val: ValueId,
        walk_ptr_idx: Option<usize>,
    },
    /// Widening fixed-point multiply-shift `((a as i64 * b as i64) >> shift) as i32` (#419).
    MulShrI32 {
        lhs: Box<VecExpr>,
        rhs: Box<VecExpr>,
        shift: u32,
    },
    /// Signed `i32x4` clamp to `[lo, hi]` (e.g. `sat16(x) as i32`, #419).
    ClampI32Const {
        src: Box<VecExpr>,
        lo: i32,
        hi: i32,
    },
}

#[derive(Debug, Clone, Copy)]
enum LoopIv {
    Phi(ValueId),
    Slot(SlotId),
}

impl LoopIv {
    fn wasm_local(self, locs: &FnLocals) -> Option<u32> {
        match self {
            Self::Phi(v) => locs.val_local.get(&v).copied(),
            Self::Slot(s) => locs.slot_local.get(&s).copied(),
        }
    }
}

#[derive(Debug, Clone, Copy)]
enum TripBound {
    Const(u32),
    Runtime(ValueId),
    Rotated { idx: usize, end: ValueId },
}

#[derive(Debug, Clone, Copy)]
enum WalkPtr {
    Phi { phi_val: ValueId, elem_bytes: u32 },
    Slot { slot: SlotId, elem_bytes: u32 },
}

impl WalkPtr {
    fn elem_bytes(self) -> u32 {
        match self {
            Self::Phi { elem_bytes, .. } | Self::Slot { elem_bytes, .. } => elem_bytes,
        }
    }

    fn wasm_local(self, locs: &FnLocals) -> Option<u32> {
        match self {
            Self::Phi { phi_val, .. } => locs.val_local.get(&phi_val).copied(),
            Self::Slot { slot, .. } => locs.slot_local.get(&slot).copied(),
        }
    }
}

struct SimdStore {
    dst_base_val: ValueId,
    walk_ptr_idx: Option<usize>,
    dst_key: BaseKey,
    read_keys: Vec<BaseKey>,
    store_kind: LaneKind,
    expr: VecExpr,
}

struct SimdLoopPlan {
    iv: Option<LoopIv>,
    walk_ptrs: Vec<WalkPtr>,
    trip_bound: TripBound,
    /// True when a scalar tail loop must run after the SIMD main loop (runtime or non-multiple bound).
    needs_scalar_tail: bool,
    /// Vector step in elements per iteration (max lane count across stores: 4, 8, or 16).
    step_elems: u32,
    stores: Vec<SimdStore>,
}

/// Collects all `BlockId`s contained in a `StructNode` subtree.
pub(crate) fn collect_struct_blocks(node: &crate::cfg_struct::StructNode, out: &mut Vec<BlockId>) {
    use crate::cfg_struct::StructNode;
    match node {
        StructNode::Seq(ns) => {
            for n in ns {
                collect_struct_blocks(n, out);
            }
        }
        StructNode::Block { bb_id, .. } => out.push(*bb_id),
        StructNode::If {
            bb_id,
            then_node,
            else_node,
            ..
        } => {
            out.push(*bb_id);
            collect_struct_blocks(then_node, out);
            if let Some(en) = else_node {
                collect_struct_blocks(en, out);
            }
        }
        StructNode::Loop { body, .. } => collect_struct_blocks(body, out),
        StructNode::Edge { .. } => {}
    }
}

/// Key for intra-iteration `v128.load*` CSE (#421).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct LoadCseKey {
    base_val: ValueId,
    walk_ptr_idx: Option<usize>,
    /// `0` = plain `v128.load`, `1` = `v128.load16x4_s`, `2` = `v128.load16x4_u`.
    load_op: u8,
    elem_bytes: u32,
    extra_elems: u32,
}

/// Per-loop LICM/CSE/index-sharing state used during SIMD loop emission (#421).
struct LoopEmitCache {
    hoisted_splats: HashMap<(ValueId, LaneKind), u32>,
    cse_loads: HashMap<LoadCseKey, u32>,
    idx_b4: Option<u32>,
    idx_b2: Option<u32>,
}

fn collect_expr_uses(
    expr: &VecExpr,
    extra_elems: u32,
    splats: &mut Vec<(ValueId, LaneKind)>,
    load_counts: &mut HashMap<LoadCseKey, usize>,
    load_order: &mut Vec<LoadCseKey>,
    idx_scale_counts: &mut [usize; 5],
) {
    match expr {
        VecExpr::Splat { scalar_val, kind } => {
            if !splats.contains(&(*scalar_val, *kind)) {
                splats.push((*scalar_val, *kind));
            }
        }
        VecExpr::Load {
            base_val,
            walk_ptr_idx,
            kind,
        } => {
            let esz = kind.elem_bytes();
            if walk_ptr_idx.is_none() {
                idx_scale_counts[esz as usize] += 1;
            }
            let key = LoadCseKey {
                base_val: *base_val,
                walk_ptr_idx: *walk_ptr_idx,
                load_op: 0,
                elem_bytes: esz,
                extra_elems,
            };
            let c = load_counts.entry(key).or_insert(0);
            if *c == 0 {
                load_order.push(key);
            }
            *c += 1;
        }
        VecExpr::ExtendLoadI16ToI32 {
            signed,
            base_val,
            walk_ptr_idx,
        } => {
            if walk_ptr_idx.is_none() {
                idx_scale_counts[2] += 1;
            }
            let key = LoadCseKey {
                base_val: *base_val,
                walk_ptr_idx: *walk_ptr_idx,
                load_op: if *signed { 1 } else { 2 },
                elem_bytes: 2,
                extra_elems,
            };
            let c = load_counts.entry(key).or_insert(0);
            if *c == 0 {
                load_order.push(key);
            }
            *c += 1;
        }
        VecExpr::BinOp { lhs, rhs, .. }
        | VecExpr::MinMax { lhs, rhs, .. }
        | VecExpr::MulShrI32 { lhs, rhs, .. } => {
            collect_expr_uses(
                lhs,
                extra_elems,
                splats,
                load_counts,
                load_order,
                idx_scale_counts,
            );
            collect_expr_uses(
                rhs,
                extra_elems,
                splats,
                load_counts,
                load_order,
                idx_scale_counts,
            );
        }
        VecExpr::Shift { lhs, .. } => {
            collect_expr_uses(
                lhs,
                extra_elems,
                splats,
                load_counts,
                load_order,
                idx_scale_counts,
            );
        }
        VecExpr::UnOp { val, .. } => {
            collect_expr_uses(
                val,
                extra_elems,
                splats,
                load_counts,
                load_order,
                idx_scale_counts,
            );
        }
        VecExpr::ClampI32Const { src, .. } => {
            collect_expr_uses(
                src,
                extra_elems,
                splats,
                load_counts,
                load_order,
                idx_scale_counts,
            );
        }
        VecExpr::NarrowI32ToI16 { src, .. } => {
            collect_expr_uses(
                src,
                extra_elems,
                splats,
                load_counts,
                load_order,
                idx_scale_counts,
            );
            collect_expr_uses(
                src,
                extra_elems + 4,
                splats,
                load_counts,
                load_order,
                idx_scale_counts,
            );
        }
    }
}

/// Emits the address operand for a `v128.load*` / `v128.store` and returns the effective `memarg.offset`.
/// Folds `StaticBss` constant global base addresses into `memarg.offset` and reuses shared scaled
/// indices (`i << 2`, `i << 1`) when available (#421).
#[allow(clippy::too_many_arguments)]
fn emit_vec_addr(
    ctx: &ModuleCtx<'_>,
    fb: &mut FuncBuilder,
    f: &IrFunction,
    locs: &FnLocals,
    walk_ptrs: &[WalkPtr],
    cache: &LoopEmitCache,
    base_val: ValueId,
    walk_ptr_idx: Option<usize>,
    elem_bytes: u32,
    idx_l: u32,
    byte_off: u32,
) -> u32 {
    if let Some(wp_i) = walk_ptr_idx {
        let wp_local = walk_ptrs[wp_i].wasm_local(locs).unwrap();
        fb.local_get(wp_local);
        return byte_off;
    }
    let emit_scaled_idx = |fb: &mut FuncBuilder| match elem_bytes {
        4 => {
            if let Some(b4) = cache.idx_b4 {
                fb.local_get(b4);
            } else {
                fb.local_get(idx_l);
                fb.i32_const(2);
                fb.i32_shl();
            }
        }
        2 => {
            if let Some(b2) = cache.idx_b2 {
                fb.local_get(b2);
            } else {
                fb.local_get(idx_l);
                fb.i32_const(1);
                fb.i32_shl();
            }
        }
        _ => {
            fb.local_get(idx_l);
        }
    };
    if let Some(&const_base) = locs.const_addrs.get(&base_val)
        && let Some(folded_off) = const_base.checked_add(byte_off)
    {
        emit_scaled_idx(fb);
        return folded_off;
    }
    if let Some(&(root, base_off)) = locs.addr_offsets.get(&base_val)
        && let Some(folded_off) = base_off.checked_add(byte_off)
    {
        crate::codegen::emit_addr_root(ctx, fb, f, locs, root);
        emit_scaled_idx(fb);
        fb.i32_add();
        return folded_off;
    }
    emit_val_read(ctx, fb, f, locs, base_val, 4, false);
    emit_scaled_idx(fb);
    fb.i32_add();
    byte_off
}

/// Attempts to recognize and emit a `wasm32(simd128)` vectorized loop for a structured
/// `StructNode::Loop`. Returns `Ok(true)` if emitted, `Ok(false)` to fall back to scalar codegen.
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_emit_simd_loop(
    ctx: &ModuleCtx<'_>,
    fb: &mut FuncBuilder,
    f: &IrFunction,
    locs: &FnLocals,
    bb_map: &HashMap<BlockId, usize>,
    header: BlockId,
    exit: Option<BlockId>,
    body: &crate::cfg_struct::StructNode,
) -> Result<bool, String> {
    let Some(exit_bb) = exit else {
        return Ok(false);
    };
    let mut body_blocks = Vec::new();
    collect_struct_blocks(body, &mut body_blocks);
    let Some(plan) = analyze_simd_loop(f, locs, bb_map, header, exit_bb, &body_blocks) else {
        return Ok(false);
    };

    // Analyze splats (for preheader LICM), repeated read-only loads (for intra-iteration CSE),
    // and scaled index reuse (`i << 2`, `i << 1`) (#421).
    let mut splats: Vec<(ValueId, LaneKind)> = Vec::new();
    let mut load_counts: HashMap<LoadCseKey, usize> = HashMap::new();
    let mut load_order: Vec<LoadCseKey> = Vec::new();
    let mut idx_scale_counts = [0usize; 5];
    let dst_base_vals: HashSet<ValueId> = plan.stores.iter().map(|s| s.dst_base_val).collect();
    let dst_const_addrs: HashSet<u32> = plan
        .stores
        .iter()
        .filter_map(|s| locs.const_addrs.get(&s.dst_base_val).copied())
        .collect();
    for st in &plan.stores {
        let store_lanes = st.store_kind.lanes();
        let chunks = plan.step_elems / store_lanes;
        for chunk in 0..chunks {
            if st.walk_ptr_idx.is_none() {
                idx_scale_counts[st.store_kind.elem_bytes() as usize] += 1;
            }
            collect_expr_uses(
                &st.expr,
                chunk * store_lanes,
                &mut splats,
                &mut load_counts,
                &mut load_order,
                &mut idx_scale_counts,
            );
        }
    }

    let mut next_pool = 0u32;
    let alloc_v128 = |next: &mut u32| -> Option<u32> {
        let start = locs.tmp_v128_pool_start?;
        if *next < locs.tmp_v128_pool_len {
            let l = start + *next;
            *next += 1;
            Some(l)
        } else {
            None
        }
    };

    // 1. Preheader LICM: hoist unique loop-invariant splats into `v128` pool locals (#421.1).
    let mut hoisted_splats: HashMap<(ValueId, LaneKind), u32> = HashMap::new();
    for &(scalar_val, kind) in &splats {
        if let Some(vl) = alloc_v128(&mut next_pool) {
            emit_val_read(
                ctx,
                fb,
                f,
                locs,
                scalar_val,
                kind.elem_bytes() as u16,
                kind.is_signed(),
            );
            match kind {
                LaneKind::I8 | LaneKind::U8 => fb.i8x16_splat(),
                LaneKind::I16 | LaneKind::U16 => fb.i16x8_splat(),
                LaneKind::I32 | LaneKind::U32 => fb.i32x4_splat(),
            }
            fb.local_set(vl);
            hoisted_splats.insert((scalar_val, kind), vl);
        }
    }

    // 2. Reserve `v128` pool locals for repeated read-only loads (`count >= 2`, #421.2).
    let mut cse_load_list: Vec<(LoadCseKey, u32)> = Vec::new();
    let mut cse_loads: HashMap<LoadCseKey, u32> = HashMap::new();
    for key in load_order {
        let is_written = dst_base_vals.contains(&key.base_val)
            || locs
                .const_addrs
                .get(&key.base_val)
                .is_some_and(|a| dst_const_addrs.contains(a));
        if !is_written
            && load_counts[&key] >= 2
            && let Some(vl) = alloc_v128(&mut next_pool)
        {
            cse_load_list.push((key, vl));
            cse_loads.insert(key, vl);
        }
    }

    let cache = LoopEmitCache {
        hoisted_splats,
        cse_loads,
        idx_b4: (idx_scale_counts[4] >= 2).then_some(locs.tmp0),
        idx_b2: (idx_scale_counts[2] >= 2).then_some(locs.tmp1),
    };

    // Emit vectorized loop:
    //   $tmp2 = 0 (element index i = 0, step = plan.step_elems, while i < vec_limit)
    // For runtime or non-multiple bounds (`plan.needs_scalar_tail`), `vec_limit = bound & !(step - 1)`
    // is stored in `$tmp3`, and after the SIMD loop finishes we update the loop IV local and
    // return `Ok(false)` so the original scalar loop executes the remaining `0..step-1` tail elements!
    let idx_l = locs.tmp2;
    let lim_l = locs.tmp3;
    let const_vec_limit = match plan.trip_bound {
        TripBound::Const(n) => Some(n & !(plan.step_elems - 1)),
        TripBound::Rotated { end, .. } => {
            emit_val_read(ctx, fb, f, locs, end, 4, false);
            fb.local_set(lim_l);
            None
        }
        TripBound::Runtime(bound_v) => {
            emit_val_read(ctx, fb, f, locs, bound_v, 4, false);
            fb.i32_const(!(plan.step_elems - 1) as i32);
            fb.i32_and();
            fb.local_set(lim_l);
            None
        }
    };
    fb.i32_const(0);
    fb.local_set(idx_l);
    fb.block_void();
    fb.loop_void();
    if let TripBound::Rotated { idx, .. } = plan.trip_bound {
        // Leave at least one element for the original do-while tail.
        // Compare before subtracting to avoid unsigned underflow.
        let ptr = plan.walk_ptrs[idx];
        let p = ptr.wasm_local(locs).unwrap();
        fb.local_get(p);
        fb.local_get(lim_l);
        fb.i32_ge_u();
        fb.br_if(1);
        fb.local_get(lim_l);
        fb.local_get(p);
        fb.i32_sub();
        fb.i32_const((plan.step_elems * ptr.elem_bytes()) as i32);
        fb.i32_le_u();
        fb.br_if(1);
    } else {
        fb.local_get(idx_l);
        if let Some(cl) = const_vec_limit {
            fb.i32_const(cl as i32);
        } else {
            fb.local_get(lim_l);
        }
        fb.i32_ge_u();
        fb.br_if(1);
    }
    // 3. Compute shared scaled indices (`i << 2`, `i << 1`) once per iteration (#421.3).
    if let Some(b4) = cache.idx_b4 {
        fb.local_get(idx_l);
        fb.i32_const(2);
        fb.i32_shl();
        fb.local_set(b4);
    }
    if let Some(b2) = cache.idx_b2 {
        fb.local_get(idx_l);
        fb.i32_const(1);
        fb.i32_shl();
        fb.local_set(b2);
    }

    // 4. Emit CSE'd read-only vector loads once at the start of the iteration (#421.2).
    for &(key, vl) in &cse_load_list {
        let off = emit_vec_addr(
            ctx,
            fb,
            f,
            locs,
            &plan.walk_ptrs,
            &cache,
            key.base_val,
            key.walk_ptr_idx,
            key.elem_bytes,
            idx_l,
            key.extra_elems * key.elem_bytes,
        );
        match key.load_op {
            0 => fb.v128_load(0, off),
            1 => fb.v128_load16x4_s(0, off),
            _ => fb.v128_load16x4_u(0, off),
        }
        fb.local_set(vl);
    }

    for st in &plan.stores {
        let store_lanes = st.store_kind.lanes();
        let chunks = plan.step_elems / store_lanes;
        for chunk in 0..chunks {
            let extra_elems = chunk * store_lanes;
            let store_off = emit_vec_addr(
                ctx,
                fb,
                f,
                locs,
                &plan.walk_ptrs,
                &cache,
                st.dst_base_val,
                st.walk_ptr_idx,
                st.store_kind.elem_bytes(),
                idx_l,
                chunk * 16,
            );

            if let VecExpr::NarrowI32ToI16 { signed, src } = &st.expr {
                // Compute low 4 i32 lanes (extra_elems) and high 4 i32 lanes (extra_elems + 4), then narrow!
                emit_vec_expr(
                    ctx,
                    fb,
                    f,
                    locs,
                    &plan.walk_ptrs,
                    &cache,
                    src,
                    idx_l,
                    extra_elems,
                );
                emit_vec_expr(
                    ctx,
                    fb,
                    f,
                    locs,
                    &plan.walk_ptrs,
                    &cache,
                    src,
                    idx_l,
                    extra_elems + 4,
                );
                if *signed {
                    fb.i16x8_narrow_i32x4_s();
                } else {
                    fb.i16x8_narrow_i32x4_u();
                }
            } else {
                emit_vec_expr(
                    ctx,
                    fb,
                    f,
                    locs,
                    &plan.walk_ptrs,
                    &cache,
                    &st.expr,
                    idx_l,
                    extra_elems,
                );
            }
            fb.v128_store(0, store_off);
        }
    }

    // Advance any OSR walking-pointer locals by `step_elems * elem_bytes`.
    for wp in &plan.walk_ptrs {
        if let Some(wp_l) = wp.wasm_local(locs) {
            fb.local_get(wp_l);
            fb.i32_const((plan.step_elems * wp.elem_bytes()) as i32);
            fb.i32_add();
            fb.local_set(wp_l);
        }
    }

    fb.local_get(idx_l);
    fb.i32_const(plan.step_elems as i32);
    fb.i32_add();
    fb.local_set(idx_l);
    fb.br(0);
    fb.end();
    fb.end();

    // Update IV local to final vectorized index (`idx_l`) so either post-loop uses or the
    // scalar tail loop starts at the exact remainder index.
    if let Some(iv) = plan.iv
        && let Some(iv_l) = iv.wasm_local(locs)
    {
        fb.local_get(idx_l);
        fb.local_set(iv_l);
    }
    Ok(!plan.needs_scalar_tail)
}

#[allow(clippy::too_many_arguments)]
fn emit_vec_expr(
    ctx: &ModuleCtx<'_>,
    fb: &mut FuncBuilder,
    f: &IrFunction,
    locs: &FnLocals,
    walk_ptrs: &[WalkPtr],
    cache: &LoopEmitCache,
    expr: &VecExpr,
    idx_l: u32,
    extra_elems: u32,
) {
    match expr {
        VecExpr::Load {
            base_val,
            walk_ptr_idx,
            kind,
        } => {
            let key = LoadCseKey {
                base_val: *base_val,
                walk_ptr_idx: *walk_ptr_idx,
                load_op: 0,
                elem_bytes: kind.elem_bytes(),
                extra_elems,
            };
            if let Some(&vl) = cache.cse_loads.get(&key) {
                fb.local_get(vl);
                return;
            }
            let off = emit_vec_addr(
                ctx,
                fb,
                f,
                locs,
                walk_ptrs,
                cache,
                *base_val,
                *walk_ptr_idx,
                kind.elem_bytes(),
                idx_l,
                extra_elems * kind.elem_bytes(),
            );
            fb.v128_load(0, off);
        }
        VecExpr::ExtendLoadI16ToI32 {
            signed,
            base_val,
            walk_ptr_idx,
        } => {
            let key = LoadCseKey {
                base_val: *base_val,
                walk_ptr_idx: *walk_ptr_idx,
                load_op: if *signed { 1 } else { 2 },
                elem_bytes: 2,
                extra_elems,
            };
            if let Some(&vl) = cache.cse_loads.get(&key) {
                fb.local_get(vl);
                return;
            }
            let off = emit_vec_addr(
                ctx,
                fb,
                f,
                locs,
                walk_ptrs,
                cache,
                *base_val,
                *walk_ptr_idx,
                2,
                idx_l,
                extra_elems * 2,
            );
            if *signed {
                fb.v128_load16x4_s(0, off);
            } else {
                fb.v128_load16x4_u(0, off);
            }
        }
        VecExpr::MulShrI32 { lhs, rhs, shift } => {
            let va = locs.tmp_v128.expect("tmp_v128");
            let vb = locs.tmp_v128_b.expect("tmp_v128_b");
            emit_vec_expr(ctx, fb, f, locs, walk_ptrs, cache, lhs, idx_l, extra_elems);
            fb.local_set(va);
            emit_vec_expr(ctx, fb, f, locs, walk_ptrs, cache, rhs, idx_l, extra_elems);
            fb.local_set(vb);
            fb.local_get(va);
            fb.local_get(vb);
            fb.i64x2_extmul_low_i32x4_s();
            fb.i32_const(*shift as i32);
            fb.i64x2_shr_s();
            fb.local_get(va);
            fb.local_get(vb);
            fb.i64x2_extmul_high_i32x4_s();
            fb.i32_const(*shift as i32);
            fb.i64x2_shr_s();
            fb.i8x16_shuffle([0, 1, 2, 3, 8, 9, 10, 11, 16, 17, 18, 19, 24, 25, 26, 27]);
        }
        VecExpr::Splat { scalar_val, kind } => {
            if let Some(&vl) = cache.hoisted_splats.get(&(*scalar_val, *kind)) {
                fb.local_get(vl);
                return;
            }
            emit_val_read(
                ctx,
                fb,
                f,
                locs,
                *scalar_val,
                kind.elem_bytes() as u16,
                kind.is_signed(),
            );
            match kind {
                LaneKind::I8 | LaneKind::U8 => fb.i8x16_splat(),
                LaneKind::I16 | LaneKind::U16 => fb.i16x8_splat(),
                LaneKind::I32 | LaneKind::U32 => fb.i32x4_splat(),
            }
        }
        VecExpr::BinOp {
            op,
            mode,
            kind,
            lhs,
            rhs,
        } => {
            emit_vec_expr(ctx, fb, f, locs, walk_ptrs, cache, lhs, idx_l, extra_elems);
            emit_vec_expr(ctx, fb, f, locs, walk_ptrs, cache, rhs, idx_l, extra_elems);
            let sat = *mode == ArithMode::Saturating;
            match (op, kind, sat) {
                (IrBinOp::Add, LaneKind::I8, true) => fb.i8x16_add_sat_s(),
                (IrBinOp::Add, LaneKind::U8, true) => fb.i8x16_add_sat_u(),
                (IrBinOp::Add, LaneKind::I8 | LaneKind::U8, false) => fb.i8x16_add(),
                (IrBinOp::Add, LaneKind::I16, true) => fb.i16x8_add_sat_s(),
                (IrBinOp::Add, LaneKind::U16, true) => fb.i16x8_add_sat_u(),
                (IrBinOp::Add, LaneKind::I16 | LaneKind::U16, false) => fb.i16x8_add(),
                (IrBinOp::Add, LaneKind::I32 | LaneKind::U32, false) => fb.i32x4_add(),
                (IrBinOp::Sub, LaneKind::I8, true) => fb.i8x16_sub_sat_s(),
                (IrBinOp::Sub, LaneKind::U8, true) => fb.i8x16_sub_sat_u(),
                (IrBinOp::Sub, LaneKind::I8 | LaneKind::U8, false) => fb.i8x16_sub(),
                (IrBinOp::Sub, LaneKind::I16, true) => fb.i16x8_sub_sat_s(),
                (IrBinOp::Sub, LaneKind::U16, true) => fb.i16x8_sub_sat_u(),
                (IrBinOp::Sub, LaneKind::I16 | LaneKind::U16, false) => fb.i16x8_sub(),
                (IrBinOp::Sub, LaneKind::I32 | LaneKind::U32, false) => fb.i32x4_sub(),
                (IrBinOp::Mul, LaneKind::I16 | LaneKind::U16, false) => fb.i16x8_mul(),
                (IrBinOp::Mul, LaneKind::I32 | LaneKind::U32, false) => fb.i32x4_mul(),
                (IrBinOp::BitAnd, _, _) => fb.v128_and(),
                (IrBinOp::BitOr, _, _) => fb.v128_or(),
                (IrBinOp::BitXor, _, _) => fb.v128_xor(),
                _ => unreachable!("validated in analyze_simd_loop"),
            }
        }
        VecExpr::Shift {
            op,
            kind,
            lhs,
            shift_val,
        } => {
            emit_vec_expr(ctx, fb, f, locs, walk_ptrs, cache, lhs, idx_l, extra_elems);
            emit_val_read(ctx, fb, f, locs, *shift_val, 4, false);
            match (op, kind) {
                (IrBinOp::Shl, LaneKind::I8 | LaneKind::U8) => fb.i8x16_shl(),
                (IrBinOp::Shr, LaneKind::I8) => fb.i8x16_shr_s(),
                (IrBinOp::Shr, LaneKind::U8) => fb.i8x16_shr_u(),
                (IrBinOp::Shl, LaneKind::I16 | LaneKind::U16) => fb.i16x8_shl(),
                (IrBinOp::Shr, LaneKind::I16) => fb.i16x8_shr_s(),
                (IrBinOp::Shr, LaneKind::U16) => fb.i16x8_shr_u(),
                (IrBinOp::Shl, LaneKind::I32 | LaneKind::U32) => fb.i32x4_shl(),
                (IrBinOp::Shr, LaneKind::I32) => fb.i32x4_shr_s(),
                (IrBinOp::Shr, LaneKind::U32) => fb.i32x4_shr_u(),
                _ => unreachable!("validated in analyze_simd_loop"),
            }
        }
        VecExpr::UnOp { op, kind, val } => {
            emit_vec_expr(ctx, fb, f, locs, walk_ptrs, cache, val, idx_l, extra_elems);
            match (op, kind) {
                (IrUnOp::Neg, LaneKind::I8 | LaneKind::U8) => fb.i8x16_neg(),
                (IrUnOp::Neg, LaneKind::I16 | LaneKind::U16) => fb.i16x8_neg(),
                (IrUnOp::Neg, LaneKind::I32 | LaneKind::U32) => fb.i32x4_neg(),
                (IrUnOp::Not, _) => fb.v128_not(),
            }
        }
        VecExpr::MinMax {
            is_min,
            kind,
            lhs,
            rhs,
        } => {
            emit_vec_expr(ctx, fb, f, locs, walk_ptrs, cache, lhs, idx_l, extra_elems);
            emit_vec_expr(ctx, fb, f, locs, walk_ptrs, cache, rhs, idx_l, extra_elems);
            match (is_min, kind) {
                (true, LaneKind::I8) => fb.i8x16_min_s(),
                (true, LaneKind::U8) => fb.i8x16_min_u(),
                (false, LaneKind::I8) => fb.i8x16_max_s(),
                (false, LaneKind::U8) => fb.i8x16_max_u(),
                (true, LaneKind::I16) => fb.i16x8_min_s(),
                (true, LaneKind::U16) => fb.i16x8_min_u(),
                (false, LaneKind::I16) => fb.i16x8_max_s(),
                (false, LaneKind::U16) => fb.i16x8_max_u(),
                (true, LaneKind::I32) => fb.i32x4_min_s(),
                (true, LaneKind::U32) => fb.i32x4_min_u(),
                (false, LaneKind::I32) => fb.i32x4_max_s(),
                (false, LaneKind::U32) => fb.i32x4_max_u(),
            }
        }
        VecExpr::ClampI32Const { src, lo, hi } => {
            emit_vec_expr(ctx, fb, f, locs, walk_ptrs, cache, src, idx_l, extra_elems);
            let lo_b = lo.to_le_bytes();
            let hi_b = hi.to_le_bytes();
            let mut v_lo = [0u8; 16];
            let mut v_hi = [0u8; 16];
            for i in 0..4 {
                v_lo[i * 4..i * 4 + 4].copy_from_slice(&lo_b);
                v_hi[i * 4..i * 4 + 4].copy_from_slice(&hi_b);
            }
            fb.v128_const(v_lo);
            fb.i32x4_max_s();
            fb.v128_const(v_hi);
            fb.i32x4_min_s();
        }
        VecExpr::NarrowI32ToI16 { .. } => {
            unreachable!("handled at store root");
        }
    }
}
