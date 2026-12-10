//! WebAssembly Fixed-Width SIMD (`simd128` / `v128`) memory lowering and
//! fixed-trip-count SoA loop auto-vectorization (#400).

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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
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
        match ty {
            IrType::Int(IntType::I8) => Some(Self::I8),
            IrType::Int(IntType::U8) => Some(Self::U8),
            IrType::Int(IntType::I16) => Some(Self::I16),
            IrType::Int(IntType::U16) => Some(Self::U16),
            IrType::Int(IntType::I32) => Some(Self::I32),
            IrType::Int(IntType::U32) => Some(Self::U32),
            _ => None,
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
    iv_phi: Option<ValueId>,
    walk_ptrs: Vec<WalkPtr>,
    trip_count: u32,
    /// Vector step in elements per iteration (4 for i32x4, 8 for i16x8 or i32->i16 narrow, 16 for i8x16).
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

/// Attempts to recognize and emit a `wasm32(simd128)` vectorized loop for a structured
/// `StructNode::Loop`. Returns `Ok(true)` if emitted, `Ok(false)` to fall back to scalar codegen.
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_emit_simd_loop(
    ctx: &mut ModuleCtx<'_>,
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

    // Emit vectorized loop:
    //   $tmp2 = 0 (element index i = 0, step = plan.step_elems, while i < trip_count)
    let idx_l = locs.tmp2;
    fb.i32_const(0);
    fb.local_set(idx_l);
    fb.block_void();
    fb.loop_void();
    fb.local_get(idx_l);
    fb.i32_const(plan.trip_count as i32);
    fb.i32_ge_u();
    fb.br_if(1);

    for st in &plan.stores {
        if let Some(wp_i) = st.walk_ptr_idx {
            let wp_local = plan.walk_ptrs[wp_i].wasm_local(locs).unwrap();
            fb.local_get(wp_local);
        } else {
            // Compute destination address: dst_base + i * store_kind.elem_bytes()
            emit_val_read(ctx, fb, f, locs, st.dst_base_val, 4, false);
            fb.local_get(idx_l);
            let esz = st.store_kind.elem_bytes();
            if esz > 1 {
                fb.i32_const(esz.trailing_zeros() as i32);
                fb.i32_shl();
            }
            fb.i32_add();
        }

        if let VecExpr::NarrowI32ToI16 { signed, src } = &st.expr {
            // Compute low 4 i32 lanes (at offset +0) and high 4 i32 lanes (at offset +16), then narrow!
            emit_vec_expr(ctx, fb, f, locs, &plan.walk_ptrs, src, idx_l, 0);
            emit_vec_expr(ctx, fb, f, locs, &plan.walk_ptrs, src, idx_l, 16);
            if *signed {
                fb.i16x8_narrow_i32x4_s();
            } else {
                fb.i16x8_narrow_i32x4_u();
            }
        } else {
            emit_vec_expr(ctx, fb, f, locs, &plan.walk_ptrs, &st.expr, idx_l, 0);
        }
        fb.v128_store(0, 0);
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

    // Update IV local to final value in case anything after the loop reads it.
    if let Some(iv_phi) = plan.iv_phi
        && let Some(&iv_l) = locs.val_local.get(&iv_phi)
    {
        fb.i32_const(plan.trip_count as i32);
        fb.local_set(iv_l);
    }
    Ok(true)
}

#[allow(clippy::too_many_arguments)]
fn emit_vec_expr(
    ctx: &mut ModuleCtx<'_>,
    fb: &mut FuncBuilder,
    f: &IrFunction,
    locs: &FnLocals,
    walk_ptrs: &[WalkPtr],
    expr: &VecExpr,
    idx_l: u32,
    extra_byte_off: u32,
) {
    match expr {
        VecExpr::Load {
            base_val,
            walk_ptr_idx,
            kind,
        } => {
            if let Some(wp_i) = *walk_ptr_idx {
                let wp_local = walk_ptrs[wp_i].wasm_local(locs).unwrap();
                fb.local_get(wp_local);
            } else {
                emit_val_read(ctx, fb, f, locs, *base_val, 4, false);
                fb.local_get(idx_l);
                let esz = kind.elem_bytes();
                if esz > 1 {
                    fb.i32_const(esz.trailing_zeros() as i32);
                    fb.i32_shl();
                }
                fb.i32_add();
            }
            fb.v128_load(0, extra_byte_off);
        }
        VecExpr::Splat { scalar_val, kind } => {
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
            emit_vec_expr(ctx, fb, f, locs, walk_ptrs, lhs, idx_l, extra_byte_off);
            emit_vec_expr(ctx, fb, f, locs, walk_ptrs, rhs, idx_l, extra_byte_off);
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
            emit_vec_expr(ctx, fb, f, locs, walk_ptrs, lhs, idx_l, extra_byte_off);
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
            emit_vec_expr(ctx, fb, f, locs, walk_ptrs, val, idx_l, extra_byte_off);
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
            emit_vec_expr(ctx, fb, f, locs, walk_ptrs, lhs, idx_l, extra_byte_off);
            emit_vec_expr(ctx, fb, f, locs, walk_ptrs, rhs, idx_l, extra_byte_off);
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
        VecExpr::NarrowI32ToI16 { .. } => {
            unreachable!("handled at store root");
        }
    }
}

fn analyze_simd_loop(
    f: &IrFunction,
    locs: &FnLocals,
    bb_map: &HashMap<BlockId, usize>,
    header: BlockId,
    exit: BlockId,
    body_blocks: &[BlockId],
) -> Option<SimdLoopPlan> {
    if body_blocks.is_empty() || body_blocks.len() > 12 || body_blocks[0] != header {
        return None;
    }
    let loop_bb_set: HashSet<BlockId> = body_blocks.iter().copied().collect();

    // Build value-def map, constant map, and base-provenance map across the whole function.
    let mut def_inst: HashMap<ValueId, &IrInst> = HashMap::new();
    let mut def_bb: HashMap<ValueId, BlockId> = HashMap::new();
    let mut const_vals: HashMap<ValueId, i64> = HashMap::new();
    let mut base_keys: HashMap<ValueId, BaseKey> = HashMap::new();
    for bb in &f.blocks {
        for inst in &bb.insts {
            if let Some(d) = inst.dst() {
                def_inst.insert(d, inst);
                def_bb.insert(d, bb.id);
            }
            match inst {
                IrInst::ConstInt { dst, val, .. } => {
                    const_vals.insert(*dst, *val);
                }
                IrInst::AddrGlobal { dst, global } => {
                    base_keys.insert(*dst, BaseKey::Global(*global, 0));
                }
                IrInst::AddrLocal { dst, slot } => {
                    base_keys.insert(*dst, BaseKey::Local(*slot, 0));
                }
                IrInst::FieldAddr {
                    dst,
                    base,
                    byte_offset,
                } => {
                    if let Some(&bk) = base_keys.get(base) {
                        let shifted = match bk {
                            BaseKey::Global(g, o) => {
                                BaseKey::Global(g, o + u32::from(*byte_offset))
                            }
                            BaseKey::Local(s, o) => BaseKey::Local(s, o + u32::from(*byte_offset)),
                            BaseKey::Param(_) => continue,
                        };
                        base_keys.insert(*dst, shifted);
                    }
                }
                IrInst::LoadLocal { dst, slot, .. } if (*slot as usize) < f.param_count => {
                    base_keys.insert(*dst, BaseKey::Param(*dst));
                }
                _ => {}
            }
        }
    }

    // Collect pure min/max Phi diamonds inside the loop body (e.g. `if x < lo { lo } else { x }`).
    let phi_minmax = collect_phi_minmax_diamonds(f, bb_map, body_blocks, header, &def_inst);

    // Find the unique backedge latch block in `body_blocks` that branches/gotos back to `header`.
    let mut latches = Vec::new();
    for &bid in body_blocks {
        let bb = &f.blocks[*bb_map.get(&bid)?];
        let back = match bb.term {
            Terminator::Goto(t) => t == header,
            Terminator::Branch {
                then_bb, else_bb, ..
            } => then_bb == header || else_bb == header,
            _ => false,
        };
        if back {
            latches.push(bid);
        }
    }
    if latches.len() != 1 {
        return None;
    }
    let latch_id = latches[0];
    let hdr_bb = &f.blocks[*bb_map.get(&header)?];
    let latch_bb = &f.blocks[*bb_map.get(&latch_id)?];

    // Inspect all Phis in `header`: either a single integer IV phi OR OSR walking-pointer phis!
    let mut iv_phi: Option<ValueId> = None;
    let mut walk_ptrs: Vec<WalkPtr> = Vec::new();
    let mut walk_ptr_map: HashMap<ValueId, (usize, ValueId, BaseKey, u32)> = HashMap::new(); // phi -> (idx, init_base, base_key, elem_bytes)
    let mut walk_step_map: HashMap<ValueId, (ValueId, u32)> = HashMap::new(); // step_val -> (phi, elem_bytes)
    let mut header_phis: HashSet<ValueId> = HashSet::new();

    for inst in &hdr_bb.insts {
        let IrInst::Phi { dst, incoming, .. } = inst else {
            continue;
        };
        header_phis.insert(*dst);
        if incoming.len() != 2 {
            return None;
        }
        let mut init_val = None;
        let mut step_val = None;
        for &(pred, val) in incoming {
            if pred == latch_id {
                step_val = Some(val);
            } else if !loop_bb_set.contains(&pred) {
                init_val = Some(val);
            } else {
                return None;
            }
        }
        let init_v = init_val?;
        let step_v = step_val?;
        let IrInst::BinOp {
            op: IrBinOp::Add,
            lhs: sl,
            rhs: sr,
            ..
        } = def_inst.get(&step_v)?
        else {
            return None;
        };
        let delta = if *sl == *dst {
            *const_vals.get(sr)?
        } else if *sr == *dst {
            *const_vals.get(sl)?
        } else {
            return None;
        };

        if const_vals.get(&init_v) == Some(&0) && delta == 1 {
            if iv_phi.is_some() {
                return None;
            }
            iv_phi = Some(*dst);
        } else if let Some(&bk) = base_keys.get(&init_v)
            && matches!(delta, 1 | 2 | 4)
        {
            let elem_bytes = delta as u32;
            let idx = walk_ptrs.len();
            walk_ptrs.push(WalkPtr::Phi {
                phi_val: *dst,
                elem_bytes,
            });
            walk_ptr_map.insert(*dst, (idx, init_v, bk, elem_bytes));
            walk_step_map.insert(step_v, (*dst, elem_bytes));
        } else {
            return None;
        }
    }

    // Also recognize OSR walking-pointer `LocalSlot`s created by `aun-ir::loop_opt::iv_reduce`:
    //   outside loop: StoreLocal(slot, init_v) where base_keys[init_v] = bk
    //   inside loop:  p = LoadLocal(slot); ...; StoreLocal(slot, p + delta)
    let mut slot_outside_stores: HashMap<SlotId, Vec<ValueId>> = HashMap::new();
    let mut slot_loop_stores: HashMap<SlotId, Vec<(BlockId, ValueId)>> = HashMap::new();
    let mut slot_loop_loads: HashMap<SlotId, Vec<(BlockId, ValueId)>> = HashMap::new();
    for bb in &f.blocks {
        let in_loop = loop_bb_set.contains(&bb.id);
        for inst in &bb.insts {
            match inst {
                IrInst::StoreLocal { slot, val, .. } => {
                    if in_loop {
                        slot_loop_stores
                            .entry(*slot)
                            .or_default()
                            .push((bb.id, *val));
                    } else {
                        slot_outside_stores.entry(*slot).or_default().push(*val);
                    }
                }
                IrInst::LoadLocal { dst, slot, .. } if in_loop => {
                    slot_loop_loads
                        .entry(*slot)
                        .or_default()
                        .push((bb.id, *dst));
                }
                _ => {}
            }
        }
    }

    let mut walk_slots: HashSet<SlotId> = HashSet::new();
    for (&slot, loop_sts) in &slot_loop_stores {
        if loop_sts.len() != 1 || !locs.slot_local.contains_key(&slot) {
            continue;
        }
        let Some(out_sts) = slot_outside_stores.get(&slot) else {
            continue;
        };
        let Some(&init_v) = out_sts.last() else {
            continue;
        };
        let Some(&bk) = base_keys.get(&init_v) else {
            continue;
        };
        let (_, step_v) = loop_sts[0];
        let Some(IrInst::BinOp {
            op: IrBinOp::Add,
            lhs: sl,
            rhs: sr,
            ..
        }) = def_inst.get(&step_v)
        else {
            continue;
        };
        let loads = slot_loop_loads.get(&slot).map(Vec::as_slice).unwrap_or(&[]);
        let is_slot_load = |v: ValueId| loads.iter().any(|&(_, ld)| ld == v);
        let delta = if is_slot_load(*sl) {
            const_vals.get(sr).copied()
        } else if is_slot_load(*sr) {
            const_vals.get(sl).copied()
        } else {
            None
        };
        let Some(delta) = delta.filter(|&d| matches!(d, 1 | 2 | 4)) else {
            continue;
        };
        let elem_bytes = delta as u32;
        let idx = walk_ptrs.len();
        walk_ptrs.push(WalkPtr::Slot { slot, elem_bytes });
        walk_slots.insert(slot);
        for &(_, ld_v) in loads {
            walk_ptr_map.insert(ld_v, (idx, init_v, bk, elem_bytes));
        }
        if let Some(&(_, first_ld)) = loads.first() {
            walk_step_map.insert(step_v, (first_ld, elem_bytes));
        }
    }

    // Also recognize `StoreLocal`-based min/max diamonds (e.g. `if x < -32768 { c = -32768 } else { c = x }`).
    let mut phi_minmax = phi_minmax;
    let mut diamond_slots: HashSet<SlotId> = HashSet::new();
    collect_slot_minmax_diamonds(
        f,
        bb_map,
        body_blocks,
        &def_inst,
        &mut phi_minmax,
        &mut diamond_slots,
    );

    if iv_phi.is_none() && walk_ptrs.is_empty() {
        return None;
    }

    // Determine loop exit branch and constant trip count `N`.
    let trip_count: u32 = if latch_id == header {
        // Single-block rotated post-tested loop.
        let Terminator::Branch {
            cond,
            then_bb,
            else_bb,
        } = hdr_bb.term
        else {
            return None;
        };
        let continue_on_true = if then_bb == header && else_bb == exit {
            true
        } else if else_bb == header && then_bb == exit {
            false
        } else {
            return None;
        };
        extract_any_trip_count(
            def_inst.get(&cond)?,
            iv_phi,
            &walk_ptr_map,
            &walk_step_map,
            continue_on_true,
            &def_inst,
            &const_vals,
            &base_keys,
            &slot_outside_stores,
        )?
    } else if matches!(latch_bb.term, Terminator::Goto(t) if t == header) {
        // Pre-tested header loop (`header` branches to body or `exit`; `latch` gotos `header`).
        let Terminator::Branch {
            cond,
            then_bb,
            else_bb,
        } = hdr_bb.term
        else {
            return None;
        };
        let continue_on_true = if loop_bb_set.contains(&then_bb) && else_bb == exit {
            true
        } else if loop_bb_set.contains(&else_bb) && then_bb == exit {
            false
        } else {
            return None;
        };
        extract_any_trip_count(
            def_inst.get(&cond)?,
            iv_phi,
            &walk_ptr_map,
            &walk_step_map,
            continue_on_true,
            &def_inst,
            &const_vals,
            &base_keys,
            &slot_outside_stores,
        )?
    } else {
        // Rotated multi-block loop (e.g. clamp diamond inside rotated loop): `latch` branches to `header` or `exit`.
        let Terminator::Branch {
            cond,
            then_bb,
            else_bb,
        } = latch_bb.term
        else {
            return None;
        };
        let continue_on_true = if then_bb == header && else_bb == exit {
            true
        } else if else_bb == header && then_bb == exit {
            false
        } else {
            return None;
        };
        extract_any_trip_count(
            def_inst.get(&cond)?,
            iv_phi,
            &walk_ptr_map,
            &walk_step_map,
            continue_on_true,
            &def_inst,
            &const_vals,
            &base_keys,
            &slot_outside_stores,
        )?
    };
    if trip_count == 0 {
        return None;
    }

    // Ensure no value defined inside the loop (other than header Phis) is used outside the loop.
    for bb in &f.blocks {
        if loop_bb_set.contains(&bb.id) {
            continue;
        }
        let mut escapes = false;
        for inst in &bb.insts {
            inst.for_each_use(|v| {
                if !header_phis.contains(&v)
                    && def_bb.get(&v).is_some_and(|b| loop_bb_set.contains(b))
                {
                    escapes = true;
                }
            });
        }
        if let Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } = bb.term
            && !header_phis.contains(&v)
            && def_bb.get(&v).is_some_and(|b| loop_bb_set.contains(b))
        {
            escapes = true;
        }
        if escapes {
            return None;
        }
    }

    // Verify all instructions inside loop blocks have no side effects other than `StorePtr`.
    // Also verify every internal Branch (other than the loop exit branch) is part of a pure min/max diamond.
    let mut stores_raw: Vec<(ValueId, ValueId, &IrType)> = Vec::new();
    for &bid in body_blocks {
        let bb = &f.blocks[*bb_map.get(&bid)?];
        for inst in &bb.insts {
            match inst {
                IrInst::Phi { dst, .. } => {
                    if bid != header && !phi_minmax.contains_key(dst) {
                        return None;
                    }
                }
                IrInst::LoadLocal { slot, .. } => {
                    if !walk_slots.contains(slot)
                        && !diamond_slots.contains(slot)
                        && slot_loop_stores.contains_key(slot)
                    {
                        return None;
                    }
                }
                IrInst::StoreLocal { slot, .. } => {
                    if !walk_slots.contains(slot) && !diamond_slots.contains(slot) {
                        return None;
                    }
                }
                IrInst::ConstInt { .. }
                | IrInst::ConstBool { .. }
                | IrInst::AddrGlobal { .. }
                | IrInst::AddrLocal { .. }
                | IrInst::FieldAddr { .. }
                | IrInst::IndexAddr { .. }
                | IrInst::LoadPtr {
                    volatile: false, ..
                }
                | IrInst::BinOp { .. }
                | IrInst::UnOp { .. }
                | IrInst::Cast { .. }
                | IrInst::Select { .. } => {}
                IrInst::StorePtr {
                    addr,
                    val,
                    ty,
                    volatile: false,
                } => {
                    stores_raw.push((*addr, *val, ty));
                }
                _ => return None,
            }
        }
    }
    if stores_raw.is_empty() {
        return None;
    }

    let is_invariant = |v: ValueId| -> bool {
        if locs.fn_consts.contains_key(&v) {
            return true;
        }
        if !def_bb.get(&v).is_some_and(|b| loop_bb_set.contains(b)) {
            return true;
        }
        // A `LoadLocal(slot)` inside the loop is invariant if `slot` is never stored inside the loop.
        matches!(def_inst.get(&v), Some(IrInst::LoadLocal { slot, .. }) if !slot_loop_stores.contains_key(slot))
    };

    // Match every store and build its `VecExpr` tree.
    let mut stores = Vec::with_capacity(stores_raw.len());
    let mut load_keys: Vec<BaseKey> = Vec::new();
    let mut step_elems: Option<u32> = None;

    for (addr, val, ty) in stores_raw {
        let store_kind = LaneKind::from_ir(ty)?;
        let (dst_base_val, walk_ptr_idx, dst_key) = if let Some(&(wp_i, base_v, bk, esz)) =
            walk_ptr_map.get(&addr)
            && esz == store_kind.elem_bytes()
        {
            (base_v, Some(wp_i), bk)
        } else if let Some(iv) = iv_phi
            && let Some((base_v, bk)) = match_indexed_addr(
                addr,
                iv,
                store_kind.elem_bytes(),
                &def_inst,
                &base_keys,
                &is_invariant,
            )
        {
            (base_v, None, bk)
        } else {
            return None;
        };

        let mut store_read_keys: Vec<BaseKey> = Vec::new();
        let expr = build_vec_expr(
            val,
            store_kind,
            iv_phi,
            &walk_ptr_map,
            &phi_minmax,
            &def_inst,
            &const_vals,
            &base_keys,
            &is_invariant,
            &mut store_read_keys,
        )?;
        load_keys.extend_from_slice(&store_read_keys);
        let lanes = store_kind.lanes();
        if let Some(prev) = step_elems {
            if prev != lanes {
                return None;
            }
        } else {
            step_elems = Some(lanes);
        }
        stores.push(SimdStore {
            dst_base_val,
            walk_ptr_idx,
            dst_key,
            read_keys: store_read_keys,
            store_kind,
            expr,
        });
    }

    let step = step_elems?;
    if trip_count < step || !trip_count.is_multiple_of(step) {
        return None;
    }

    // Aliasing check:
    for st in &stores {
        if let BaseKey::Param(_) = st.dst_key {
            for &lk in &load_keys {
                if matches!(lk, BaseKey::Param(_)) && lk != st.dst_key {
                    return None;
                }
            }
            for other in &stores {
                if matches!(other.dst_key, BaseKey::Param(_)) && other.dst_key != st.dst_key {
                    return None;
                }
            }
        }
    }

    // Inter-store RAW hazard ordering: if store `j` reads `stores[k].dst_key` (with `k != j`),
    // `j` must execute BEFORE `k` overwrites it. Also reject duplicate `dst_key` or cycles.
    if stores.len() > 1 {
        let m = stores.len();
        for a in 0..m {
            for b in (a + 1)..m {
                if stores[a].dst_key == stores[b].dst_key {
                    return None;
                }
            }
        }
        // `before[a]` holds stores that must execute before `a`.
        let mut deps: Vec<Vec<usize>> = vec![Vec::new(); m];
        for k in 0..m {
            for j in 0..m {
                if j != k && stores[j].read_keys.contains(&stores[k].dst_key) {
                    // `j` must run before `k`.
                    deps[k].push(j);
                }
            }
        }
        let mut order: Vec<usize> = Vec::with_capacity(m);
        let mut placed = vec![false; m];
        for _ in 0..m {
            let next = (0..m).find(|&i| !placed[i] && deps[i].iter().all(|&d| placed[d]))?;
            placed[next] = true;
            order.push(next);
        }
        let mut old: Vec<Option<SimdStore>> = stores.into_iter().map(Some).collect();
        stores = order.into_iter().map(|i| old[i].take().unwrap()).collect();
    }

    Some(SimdLoopPlan {
        iv_phi,
        walk_ptrs,
        trip_count,
        step_elems: step,
        stores,
    })
}

/// Detects pure `if cmp(a, b) { a } else { b }` Phi diamonds inside `body_blocks`.
/// Maps `phi_dst -> (is_min, lhs, rhs, lane_kind)`.
fn collect_phi_minmax_diamonds(
    f: &IrFunction,
    bb_map: &HashMap<BlockId, usize>,
    body_blocks: &[BlockId],
    header: BlockId,
    def_inst: &HashMap<ValueId, &IrInst>,
) -> HashMap<ValueId, (bool, ValueId, ValueId, LaneKind)> {
    let mut out = HashMap::new();
    for &bid in body_blocks {
        if bid == header {
            continue;
        }
        let Some(&bi) = bb_map.get(&bid) else {
            continue;
        };
        let bb = &f.blocks[bi];
        for inst in &bb.insts {
            let IrInst::Phi {
                dst, ty, incoming, ..
            } = inst
            else {
                continue;
            };
            let Some(kind) = LaneKind::from_ir(ty) else {
                continue;
            };
            if incoming.len() != 2 {
                continue;
            }
            let (p0, v0) = incoming[0];
            let (p1, v1) = incoming[1];
            // Find the common branching block `br_bb` that directly branches to `p0` and `p1`
            // (or one arm IS `br_bb` itself, as in `if c1 > 32767 { c1 = 32767 }`).
            let br_match = body_blocks.iter().find_map(|&cand| {
                let cbb = &f.blocks[*bb_map.get(&cand)?];
                let Terminator::Branch {
                    cond,
                    then_bb,
                    else_bb,
                } = cbb.term
                else {
                    return None;
                };
                // Case 1: `cand` branches to `p0` (then) and `p1` (else) -> both goto `bid`.
                if then_bb == p0 && else_bb == p1 {
                    return Some((cond, v0, v1));
                }
                if then_bb == p1 && else_bb == p0 {
                    return Some((cond, v1, v0));
                }
                // Case 2: 1-sided diamond: `cand` branches to `p0` (then) and directly `bid` (else).
                if cand == p1 && then_bb == p0 && else_bb == bid {
                    return Some((cond, v0, v1));
                }
                if cand == p0 && then_bb == p1 && else_bb == bid {
                    return Some((cond, v1, v0));
                }
                if cand == p1 && else_bb == p0 && then_bb == bid {
                    return Some((cond, v1, v0));
                }
                if cand == p0 && else_bb == p1 && then_bb == bid {
                    return Some((cond, v0, v1));
                }
                None
            });
            let Some((cond, true_val, false_val)) = br_match else {
                continue;
            };
            let Some(IrInst::BinOp { op, lhs, rhs, .. }) = def_inst.get(&cond) else {
                continue;
            };
            let is_min = match op {
                IrBinOp::Lt | IrBinOp::Le if true_val == *lhs && false_val == *rhs => true,
                IrBinOp::Gt | IrBinOp::Ge if true_val == *rhs && false_val == *lhs => true,
                IrBinOp::Gt | IrBinOp::Ge if true_val == *lhs && false_val == *rhs => false,
                IrBinOp::Lt | IrBinOp::Le if true_val == *rhs && false_val == *lhs => false,
                _ => continue,
            };
            out.insert(*dst, (is_min, *lhs, *rhs, kind));
        }
    }
    out
}

/// Also detects `StoreLocal`-based min/max diamonds inside `body_blocks`
/// (e.g. `if x < -32768 { s = -32768 } else { s = x }; LoadLocal(s)` and
/// `if c1 > 32767 { s = 32767 }; LoadLocal(s)`).
fn collect_slot_minmax_diamonds(
    f: &IrFunction,
    bb_map: &HashMap<BlockId, usize>,
    body_blocks: &[BlockId],
    def_inst: &HashMap<ValueId, &IrInst>,
    out: &mut HashMap<ValueId, (bool, ValueId, ValueId, LaneKind)>,
    diamond_slots: &mut HashSet<SlotId>,
) {
    // Track per-block single-slot store: `bb_id -> (slot, val)`.
    let mut bb_single_store: HashMap<BlockId, (SlotId, ValueId)> = HashMap::new();
    for &bid in body_blocks {
        let Some(&bi) = bb_map.get(&bid) else {
            continue;
        };
        let bb = &f.blocks[bi];
        let mut st = None;
        let mut ok = true;
        for inst in &bb.insts {
            match inst {
                IrInst::ConstInt { .. } | IrInst::ConstBool { .. } => {}
                IrInst::StoreLocal { slot, val, .. } if st.is_none() => {
                    st = Some((*slot, *val));
                }
                _ => {
                    ok = false;
                    break;
                }
            }
        }
        if ok && let Some(s) = st {
            bb_single_store.insert(bid, s);
        }
    }

    for &bid in body_blocks {
        let Some(&bi) = bb_map.get(&bid) else {
            continue;
        };
        let bb = &f.blocks[bi];
        let Some(IrInst::LoadLocal {
            dst: merge_ld,
            slot: merge_slot,
            ty,
        }) = bb.insts.first()
        else {
            continue;
        };
        let Some(kind) = LaneKind::from_ir(ty) else {
            continue;
        };
        let merge_slot = *merge_slot;
        let merge_ld = *merge_ld;

        // Find branching block `cand` in `body_blocks` forming a 2-arm or 1-arm diamond into `bid`.
        let matched = body_blocks.iter().find_map(|&cand| {
            let cbb = &f.blocks[*bb_map.get(&cand)?];
            let Terminator::Branch {
                cond,
                then_bb,
                else_bb,
            } = cbb.term
            else {
                return None;
            };
            let then_gotos_bid = bb_map
                .get(&then_bb)
                .is_some_and(|&ti| matches!(f.blocks[ti].term, Terminator::Goto(t) if t == bid));
            let else_gotos_bid = bb_map
                .get(&else_bb)
                .is_some_and(|&ei| matches!(f.blocks[ei].term, Terminator::Goto(t) if t == bid));

            // 2-arm diamond: both arms store to `merge_slot` and goto `bid`.
            if then_gotos_bid
                && else_gotos_bid
                && let Some(&(ts, tv)) = bb_single_store.get(&then_bb)
                && let Some(&(es, ev)) = bb_single_store.get(&else_bb)
                && ts == merge_slot
                && es == merge_slot
            {
                return Some((cond, tv, ev));
            }
            // 1-arm diamond (then stores to `merge_slot`, else falls straight to `bid`,
            // so else-value is the value loaded from `merge_slot` in `cand`).
            let cand_ld = cbb.insts.iter().rev().find_map(|i| match i {
                IrInst::LoadLocal { dst, slot, .. } if *slot == merge_slot => Some(*dst),
                _ => None,
            });
            if then_gotos_bid
                && else_bb == bid
                && let Some(&(ts, tv)) = bb_single_store.get(&then_bb)
                && ts == merge_slot
                && let Some(prev_v) = cand_ld
            {
                return Some((cond, tv, prev_v));
            }
            if else_gotos_bid
                && then_bb == bid
                && let Some(&(es, ev)) = bb_single_store.get(&else_bb)
                && es == merge_slot
                && let Some(prev_v) = cand_ld
            {
                return Some((cond, prev_v, ev));
            }
            None
        });
        let Some((cond, true_val, false_val)) = matched else {
            continue;
        };
        let Some(IrInst::BinOp { op, lhs, rhs, .. }) = def_inst.get(&cond) else {
            continue;
        };
        let is_min = match op {
            IrBinOp::Lt | IrBinOp::Le if true_val == *lhs && false_val == *rhs => true,
            IrBinOp::Gt | IrBinOp::Ge if true_val == *rhs && false_val == *lhs => true,
            IrBinOp::Gt | IrBinOp::Ge if true_val == *lhs && false_val == *rhs => false,
            IrBinOp::Lt | IrBinOp::Le if true_val == *rhs && false_val == *lhs => false,
            _ => continue,
        };
        out.insert(merge_ld, (is_min, *lhs, *rhs, kind));
        diamond_slots.insert(merge_slot);
    }
}

#[allow(clippy::too_many_arguments)]
fn extract_any_trip_count(
    cond_inst: &IrInst,
    iv_phi: Option<ValueId>,
    walk_ptr_map: &HashMap<ValueId, (usize, ValueId, BaseKey, u32)>,
    walk_step_map: &HashMap<ValueId, (ValueId, u32)>,
    continue_on_true: bool,
    def_inst: &HashMap<ValueId, &IrInst>,
    const_vals: &HashMap<ValueId, i64>,
    base_keys: &HashMap<ValueId, BaseKey>,
    slot_outside_stores: &HashMap<SlotId, Vec<ValueId>>,
) -> Option<u32> {
    if let Some(iv) = iv_phi
        && let Some(n) = extract_trip_count(cond_inst, iv, continue_on_true, const_vals)
    {
        return Some(n);
    }
    // Check OSR walking-pointer bound: `ptr < end_ptr` (or `ptr != end_ptr`) where
    // `end_ptr = base_with_same_key + (N * elem_bytes)`.
    let IrInst::BinOp { op, lhs, rhs, .. } = cond_inst else {
        return None;
    };
    let resolve_ptr = |v: ValueId| -> Option<(BaseKey, u32)> {
        if let Some(&(_, _, bk, esz)) = walk_ptr_map.get(&v) {
            return Some((bk, esz));
        }
        if let Some(&(phi, esz)) = walk_step_map.get(&v)
            && let Some(&(_, _, bk, _)) = walk_ptr_map.get(&phi)
        {
            return Some((bk, esz));
        }
        None
    };
    let (norm_op, init_bk, esz, bound_v) = if let Some((b, e)) = resolve_ptr(*lhs) {
        (*op, b, e, *rhs)
    } else if let Some((b, e)) = resolve_ptr(*rhs) {
        let flipped = match op {
            IrBinOp::Lt => IrBinOp::Gt,
            IrBinOp::Le => IrBinOp::Ge,
            IrBinOp::Gt => IrBinOp::Lt,
            IrBinOp::Ge => IrBinOp::Le,
            IrBinOp::Eq => IrBinOp::Eq,
            IrBinOp::Ne => IrBinOp::Ne,
            _ => return None,
        };
        (flipped, b, e, *lhs)
    } else {
        return None;
    };
    let eff_op = if continue_on_true {
        norm_op
    } else {
        match norm_op {
            IrBinOp::Lt => IrBinOp::Ge,
            IrBinOp::Le => IrBinOp::Gt,
            IrBinOp::Gt => IrBinOp::Le,
            IrBinOp::Ge => IrBinOp::Lt,
            IrBinOp::Eq => IrBinOp::Ne,
            IrBinOp::Ne => IrBinOp::Eq,
            _ => return None,
        }
    };
    if !matches!(eff_op, IrBinOp::Lt | IrBinOp::Ne) {
        return None;
    }
    // Unwrap `LoadLocal(end_slot)` if `end_ptr` was stored in a preheader local slot.
    let eff_bound_v = match def_inst.get(&bound_v) {
        Some(IrInst::LoadLocal { slot, .. }) => slot_outside_stores
            .get(slot)
            .and_then(|v| v.last().copied())
            .unwrap_or(bound_v),
        _ => bound_v,
    };
    let total_bytes: u32 = match def_inst.get(&eff_bound_v)? {
        IrInst::FieldAddr {
            base, byte_offset, ..
        } if base_keys.get(base) == Some(&init_bk) => u32::from(*byte_offset),
        IrInst::BinOp {
            op: IrBinOp::Add,
            lhs: al,
            rhs: ar,
            ..
        } => {
            let delta_v = if base_keys.get(al) == Some(&init_bk) {
                *ar
            } else if base_keys.get(ar) == Some(&init_bk) {
                *al
            } else {
                return None;
            };
            eval_const_u32(delta_v, def_inst, const_vals)?
        }
        _ => return None,
    };
    if total_bytes == 0 || !total_bytes.is_multiple_of(esz) {
        return None;
    }
    Some(total_bytes / esz)
}

fn eval_const_u32(
    v: ValueId,
    def_inst: &HashMap<ValueId, &IrInst>,
    const_vals: &HashMap<ValueId, i64>,
) -> Option<u32> {
    if let Some(&c) = const_vals.get(&v) {
        return u32::try_from(c).ok();
    }
    if let Some(IrInst::BinOp {
        op: IrBinOp::Mul,
        lhs,
        rhs,
        ..
    }) = def_inst.get(&v)
    {
        let a = eval_const_u32(*lhs, def_inst, const_vals)?;
        let b = eval_const_u32(*rhs, def_inst, const_vals)?;
        return a.checked_mul(b);
    }
    None
}

fn extract_trip_count(
    cond_inst: &IrInst,
    iv: ValueId,
    continue_on_true: bool,
    const_vals: &HashMap<ValueId, i64>,
) -> Option<u32> {
    let IrInst::BinOp { op, lhs, rhs, .. } = cond_inst else {
        return None;
    };
    let (norm_op, c) = if *lhs == iv {
        (*op, *const_vals.get(rhs)?)
    } else if *rhs == iv {
        let flipped = match op {
            IrBinOp::Lt => IrBinOp::Gt,
            IrBinOp::Le => IrBinOp::Ge,
            IrBinOp::Gt => IrBinOp::Lt,
            IrBinOp::Ge => IrBinOp::Le,
            IrBinOp::Eq => IrBinOp::Eq,
            IrBinOp::Ne => IrBinOp::Ne,
            _ => return None,
        };
        (flipped, *const_vals.get(lhs)?)
    } else {
        return None;
    };
    let eff_op = if continue_on_true {
        norm_op
    } else {
        match norm_op {
            IrBinOp::Lt => IrBinOp::Ge,
            IrBinOp::Le => IrBinOp::Gt,
            IrBinOp::Gt => IrBinOp::Le,
            IrBinOp::Ge => IrBinOp::Lt,
            IrBinOp::Eq => IrBinOp::Ne,
            IrBinOp::Ne => IrBinOp::Eq,
            _ => return None,
        }
    };
    match eff_op {
        IrBinOp::Lt | IrBinOp::Ne if c > 0 => u32::try_from(c).ok(),
        IrBinOp::Le if c >= 0 => u32::try_from(c + 1).ok(),
        _ => None,
    }
}

fn match_indexed_addr<F: Fn(ValueId) -> bool>(
    addr: ValueId,
    iv: ValueId,
    elem_bytes: u32,
    def_inst: &HashMap<ValueId, &IrInst>,
    base_keys: &HashMap<ValueId, BaseKey>,
    is_invariant: &F,
) -> Option<(ValueId, BaseKey)> {
    let IrInst::IndexAddr {
        base,
        index,
        elem_size,
        ..
    } = def_inst.get(&addr)?
    else {
        return None;
    };
    if u32::from(*elem_size) != elem_bytes || !is_invariant(*base) {
        return None;
    }
    // Index must be `iv` directly (or widening cast of `iv`).
    let idx_ok =
        *index == iv || matches!(def_inst.get(index), Some(IrInst::Cast { val, .. }) if *val == iv);
    if !idx_ok {
        return None;
    }
    let key = *base_keys.get(base)?;
    Some((*base, key))
}

#[allow(clippy::too_many_arguments)]
fn build_vec_expr<F: Fn(ValueId) -> bool>(
    val: ValueId,
    expected: LaneKind,
    iv: Option<ValueId>,
    walk_ptr_map: &HashMap<ValueId, (usize, ValueId, BaseKey, u32)>,
    phi_minmax: &HashMap<ValueId, (bool, ValueId, ValueId, LaneKind)>,
    def_inst: &HashMap<ValueId, &IrInst>,
    const_vals: &HashMap<ValueId, i64>,
    base_keys: &HashMap<ValueId, BaseKey>,
    is_invariant: &F,
    load_keys: &mut Vec<BaseKey>,
) -> Option<VecExpr> {
    if is_invariant(val) {
        return Some(VecExpr::Splat {
            scalar_val: val,
            kind: expected,
        });
    }
    if let Some(&(is_min, lhs, rhs, k)) = phi_minmax.get(&val) {
        if k.elem_bytes() != expected.elem_bytes() {
            return None;
        }
        let l = build_vec_expr(
            lhs,
            k,
            iv,
            walk_ptr_map,
            phi_minmax,
            def_inst,
            const_vals,
            base_keys,
            is_invariant,
            load_keys,
        )?;
        let r = build_vec_expr(
            rhs,
            k,
            iv,
            walk_ptr_map,
            phi_minmax,
            def_inst,
            const_vals,
            base_keys,
            is_invariant,
            load_keys,
        )?;
        return Some(VecExpr::MinMax {
            is_min,
            kind: k,
            lhs: Box::new(l),
            rhs: Box::new(r),
        });
    }
    let inst = *def_inst.get(&val)?;
    match inst {
        IrInst::LoadPtr {
            addr,
            ty,
            volatile: false,
            ..
        } => {
            let k = LaneKind::from_ir(ty)?;
            if k.elem_bytes() != expected.elem_bytes() {
                return None;
            }
            if let Some(&(wp_i, base_val, key, esz)) = walk_ptr_map.get(addr)
                && esz == k.elem_bytes()
            {
                load_keys.push(key);
                return Some(VecExpr::Load {
                    base_val,
                    walk_ptr_idx: Some(wp_i),
                    kind: expected,
                });
            }
            let iv_v = iv?;
            let (base_val, key) = match_indexed_addr(
                *addr,
                iv_v,
                k.elem_bytes(),
                def_inst,
                base_keys,
                is_invariant,
            )?;
            load_keys.push(key);
            Some(VecExpr::Load {
                base_val,
                walk_ptr_idx: None,
                kind: expected,
            })
        }
        IrInst::BinOp {
            op,
            mode,
            ty,
            lhs,
            rhs,
            ..
        } => {
            let k = LaneKind::from_ir(ty)?;
            if k.elem_bytes() != expected.elem_bytes() {
                return None;
            }
            match op {
                IrBinOp::Shl | IrBinOp::Shr => {
                    if !is_invariant(*rhs) {
                        return None;
                    }
                    let l = build_vec_expr(
                        *lhs,
                        k,
                        iv,
                        walk_ptr_map,
                        phi_minmax,
                        def_inst,
                        const_vals,
                        base_keys,
                        is_invariant,
                        load_keys,
                    )?;
                    Some(VecExpr::Shift {
                        op: *op,
                        kind: k,
                        lhs: Box::new(l),
                        shift_val: *rhs,
                    })
                }
                IrBinOp::Add | IrBinOp::Sub => {
                    if *mode == ArithMode::Saturating && matches!(k, LaneKind::I32 | LaneKind::U32)
                    {
                        return None;
                    }
                    let l = build_vec_expr(
                        *lhs,
                        k,
                        iv,
                        walk_ptr_map,
                        phi_minmax,
                        def_inst,
                        const_vals,
                        base_keys,
                        is_invariant,
                        load_keys,
                    )?;
                    let r = build_vec_expr(
                        *rhs,
                        k,
                        iv,
                        walk_ptr_map,
                        phi_minmax,
                        def_inst,
                        const_vals,
                        base_keys,
                        is_invariant,
                        load_keys,
                    )?;
                    Some(VecExpr::BinOp {
                        op: *op,
                        mode: *mode,
                        kind: k,
                        lhs: Box::new(l),
                        rhs: Box::new(r),
                    })
                }
                IrBinOp::Mul => {
                    if *mode == ArithMode::Saturating || matches!(k, LaneKind::I8 | LaneKind::U8) {
                        return None;
                    }
                    let l = build_vec_expr(
                        *lhs,
                        k,
                        iv,
                        walk_ptr_map,
                        phi_minmax,
                        def_inst,
                        const_vals,
                        base_keys,
                        is_invariant,
                        load_keys,
                    )?;
                    let r = build_vec_expr(
                        *rhs,
                        k,
                        iv,
                        walk_ptr_map,
                        phi_minmax,
                        def_inst,
                        const_vals,
                        base_keys,
                        is_invariant,
                        load_keys,
                    )?;
                    Some(VecExpr::BinOp {
                        op: *op,
                        mode: *mode,
                        kind: k,
                        lhs: Box::new(l),
                        rhs: Box::new(r),
                    })
                }
                IrBinOp::BitAnd | IrBinOp::BitOr | IrBinOp::BitXor => {
                    let l = build_vec_expr(
                        *lhs,
                        k,
                        iv,
                        walk_ptr_map,
                        phi_minmax,
                        def_inst,
                        const_vals,
                        base_keys,
                        is_invariant,
                        load_keys,
                    )?;
                    let r = build_vec_expr(
                        *rhs,
                        k,
                        iv,
                        walk_ptr_map,
                        phi_minmax,
                        def_inst,
                        const_vals,
                        base_keys,
                        is_invariant,
                        load_keys,
                    )?;
                    Some(VecExpr::BinOp {
                        op: *op,
                        mode: *mode,
                        kind: k,
                        lhs: Box::new(l),
                        rhs: Box::new(r),
                    })
                }
                _ => None,
            }
        }
        IrInst::UnOp { op, ty, val: v, .. } => {
            let k = LaneKind::from_ir(ty)?;
            if k.elem_bytes() != expected.elem_bytes() || !matches!(op, IrUnOp::Neg | IrUnOp::Not) {
                return None;
            }
            let inner = build_vec_expr(
                *v,
                k,
                iv,
                walk_ptr_map,
                phi_minmax,
                def_inst,
                const_vals,
                base_keys,
                is_invariant,
                load_keys,
            )?;
            Some(VecExpr::UnOp {
                op: *op,
                kind: k,
                val: Box::new(inner),
            })
        }
        IrInst::Select {
            ty,
            cond,
            true_val,
            false_val,
            ..
        } => {
            let k = LaneKind::from_ir(ty)?;
            if k.elem_bytes() != expected.elem_bytes() {
                return None;
            }
            let IrInst::BinOp { op, lhs, rhs, .. } = def_inst.get(cond)? else {
                return None;
            };
            let is_min = match op {
                IrBinOp::Lt | IrBinOp::Le if *true_val == *lhs && *false_val == *rhs => true,
                IrBinOp::Gt | IrBinOp::Ge if *true_val == *rhs && *false_val == *lhs => true,
                IrBinOp::Gt | IrBinOp::Ge if *true_val == *lhs && *false_val == *rhs => false,
                IrBinOp::Lt | IrBinOp::Le if *true_val == *rhs && *false_val == *lhs => false,
                _ => return None,
            };
            let l = build_vec_expr(
                *lhs,
                k,
                iv,
                walk_ptr_map,
                phi_minmax,
                def_inst,
                const_vals,
                base_keys,
                is_invariant,
                load_keys,
            )?;
            let r = build_vec_expr(
                *rhs,
                k,
                iv,
                walk_ptr_map,
                phi_minmax,
                def_inst,
                const_vals,
                base_keys,
                is_invariant,
                load_keys,
            )?;
            Some(VecExpr::MinMax {
                is_min,
                kind: k,
                lhs: Box::new(l),
                rhs: Box::new(r),
            })
        }
        IrInst::Cast {
            val: inner_v,
            from_ty,
            to_ty,
            ..
        } => {
            // Recognize saturating clamp of i32 -> i16 (`i16x8.narrow_i32x4_s`)!
            if matches!(from_ty, IrType::Int(IntType::I32))
                && matches!(to_ty, IrType::Int(IntType::I16))
                && matches!(expected, LaneKind::I16)
                && let Some(unclamped) =
                    match_i32_clamp_to_i16(*inner_v, phi_minmax, def_inst, const_vals)
            {
                let src = build_vec_expr(
                    unclamped,
                    LaneKind::I32,
                    iv,
                    walk_ptr_map,
                    phi_minmax,
                    def_inst,
                    const_vals,
                    base_keys,
                    is_invariant,
                    load_keys,
                )?;
                return Some(VecExpr::NarrowI32ToI16 {
                    signed: true,
                    src: Box::new(src),
                });
            }
            None
        }
        _ => None,
    }
}

/// Matches `clamp(x, -32768, 32767)` represented as nested `Select` or `Phi` min/max in either order.
fn match_i32_clamp_to_i16(
    v: ValueId,
    phi_minmax: &HashMap<ValueId, (bool, ValueId, ValueId, LaneKind)>,
    def_inst: &HashMap<ValueId, &IrInst>,
    const_vals: &HashMap<ValueId, i64>,
) -> Option<ValueId> {
    let (op1_is_min, a1, c1) = match_const_minmax(v, phi_minmax, def_inst, const_vals)?;
    let (op2_is_min, x, c2) = match_const_minmax(a1, phi_minmax, def_inst, const_vals)?;
    if (op1_is_min && c1 == 32767 && !op2_is_min && c2 == -32768)
        || (!op1_is_min && c1 == -32768 && op2_is_min && c2 == 32767)
    {
        Some(x)
    } else {
        None
    }
}

fn match_const_minmax(
    v: ValueId,
    phi_minmax: &HashMap<ValueId, (bool, ValueId, ValueId, LaneKind)>,
    def_inst: &HashMap<ValueId, &IrInst>,
    const_vals: &HashMap<ValueId, i64>,
) -> Option<(bool, ValueId, i64)> {
    if let Some(&(is_min, lhs, rhs, _)) = phi_minmax.get(&v) {
        if let Some(&c) = const_vals.get(&rhs) {
            return Some((is_min, lhs, c));
        } else if let Some(&c) = const_vals.get(&lhs) {
            return Some((is_min, rhs, c));
        }
    }
    let IrInst::Select {
        cond,
        true_val,
        false_val,
        ..
    } = def_inst.get(&v)?
    else {
        return None;
    };
    let IrInst::BinOp { op, lhs, rhs, .. } = def_inst.get(cond)? else {
        return None;
    };
    let is_min = match op {
        IrBinOp::Lt | IrBinOp::Le if *true_val == *lhs && *false_val == *rhs => true,
        IrBinOp::Gt | IrBinOp::Ge if *true_val == *rhs && *false_val == *lhs => true,
        IrBinOp::Gt | IrBinOp::Ge if *true_val == *lhs && *false_val == *rhs => false,
        IrBinOp::Lt | IrBinOp::Le if *true_val == *rhs && *false_val == *lhs => false,
        _ => return None,
    };
    if let Some(&c) = const_vals.get(rhs) {
        Some((is_min, *lhs, c))
    } else if let Some(&c) = const_vals.get(lhs) {
        Some((is_min, *rhs, c))
    } else {
        None
    }
}
