//! Linear-memory *Uchiguri* layout for WebAssembly (`wasm32`) (#284).
//!
//! - `WASM_DATA_BASE = 1024` reserves a 1 KiB null-guard at address 0 so no valid Aun object
//!   ever has linear-memory address 0.
//! - Immutable ROM globals (`g.in_rom`) are packed into `.rodata` starting at `WASM_DATA_BASE`.
//! - Mutable RAM globals + per-function *Uchiguri* static frames live in `__aun_ram`:
//!   - `StateModel::StaticBss`: placed in linear memory at `ram_base` (aligned after `.rodata`),
//!     initialized via active Wasm data segment (`init_bytes`) + zeroed tail.
//!   - `StateModel::Context`: offsets are relative to `ctx: i32` (`0..total_ram_bytes`);
//!     `init_bytes` are stored in `.rodata` at `ctx_init_rodata_addr` so `aun_state_init(ctx)`
//!     copies them into `ctx` and zeroes the BSS tail.

use aun_ir::{IrProgram, IrType, SlotId, ValueId, Wasm32Variant};
use std::collections::{HashMap, HashSet};

/// Null-guard base address in linear memory (1 KiB).
pub const WASM_DATA_BASE: u32 = 1024;
/// WebAssembly linear memory page size (64 KiB).
pub const WASM_PAGE_SIZE: u32 = 65_536;

/// Where a global lives in Wasm linear memory.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GlobalLoc {
    /// Immutable constant data at absolute linear-memory address (`.rodata`).
    RoData(u32),
    /// Mutable global at offset `off` inside `__aun_ram` (absolute address is
    /// `ram_base + off` in `StaticBss`, or `ctx + off` in `Context`).
    Ram(u32),
    /// Fixed absolute linear-memory address (`static mut X: T @ 0x...`).
    Fixed(u32),
}

#[derive(Debug, Clone)]
pub struct LayoutWasm {
    pub variant: Wasm32Variant,
    /// Absolute linear-memory start of `.rodata` (`WASM_DATA_BASE`).
    pub rodata_base: u32,
    /// Concatenated `.rodata` bytes (ROM globals + optional Context-mode init template).
    pub rodata_bytes: Vec<u8>,
    /// Absolute linear-memory start of `__aun_ram` in `StaticBss` mode (16-byte aligned).
    pub ram_base: u32,
    /// Initialized prefix of `__aun_ram` (mutable globals with non-zero init).
    pub init_bytes: Vec<u8>,
    /// Linear-memory address of `init_bytes` inside `.rodata` (used by `aun_state_init(ctx)`).
    pub ctx_init_rodata_addr: u32,
    /// Total size in bytes of `__aun_ram` (mutable globals + Uchiguri frames, 4-byte aligned).
    pub total_ram_bytes: u32,
    /// Minimum number of 64 KiB Wasm linear-memory pages required.
    pub initial_pages: u32,
    /// Global index -> linear-memory location.
    pub global_locs: HashMap<usize, GlobalLoc>,
    /// Per-function local slot offsets (relative to `__aun_ram`).
    pub slot_offs: Vec<Vec<u32>>,
    /// Per-SSA value offsets (relative to `__aun_ram`).
    pub val_offs: HashMap<(u32, ValueId), u32>,
    /// Per-SSA value byte sizes.
    pub val_sizes: HashMap<(u32, ValueId), u16>,
    /// Per-function set of `LocalSlot`s that must live in linear memory (escaped or aggregate).
    pub fn_escaped_locals: HashMap<u32, HashSet<SlotId>>,
    /// Per-function set of `ValueId`s that must live in linear memory (aggregate > 4B or slice).
    pub fn_mem_vals: HashMap<u32, HashSet<ValueId>>,
}

fn align_up(v: u32, align: u32) -> u32 {
    let a = align.max(1);
    (v + a - 1) & !(a - 1)
}

pub fn type_size(program: &IrProgram, ty: &IrType) -> u16 {
    program.type_size(ty)
}

pub fn is_scalar_i32_ty(program: &IrProgram, ty: &IrType) -> bool {
    let sz = type_size(program, ty);
    matches!(sz, 1 | 2 | 4)
        && !matches!(
            ty,
            IrType::Array { .. } | IrType::Struct(_) | IrType::Machine(_) | IrType::Slice { .. }
        )
}

pub fn compute_layout(program: &IrProgram) -> Result<LayoutWasm, String> {
    let variant = match program.target.as_ref().and_then(|t| t.resolved_cpu().ok()) {
        Some(aun_ir::TargetCpu::Wasm32(v)) => v,
        _ => Wasm32Variant::Mvp,
    };

    let mut global_locs: HashMap<usize, GlobalLoc> = HashMap::new();
    let mut rodata_bytes: Vec<u8> = Vec::new();
    let mut ram_off: u32 = 0;

    // 1. Place immutable ROM globals in `.rodata` starting at WASM_DATA_BASE.
    for (gi, g) in program.globals.iter().enumerate() {
        if g.is_extern {
            continue;
        }
        if let Some(fixed) = g.fixed_addr {
            global_locs.insert(gi, GlobalLoc::Fixed(fixed));
            continue;
        }
        if g.in_rom || !g.mutable {
            let align = (g.align as u32).max(4);
            let cur = align_up(WASM_DATA_BASE + rodata_bytes.len() as u32, align);
            let pad = (cur - (WASM_DATA_BASE + rodata_bytes.len() as u32)) as usize;
            rodata_bytes.resize(rodata_bytes.len() + pad, 0);
            global_locs.insert(gi, GlobalLoc::RoData(cur));
            let sz = program.type_size_u32(&g.ty) as usize;
            let n = g.init.len().min(sz);
            rodata_bytes.extend_from_slice(&g.init[..n]);
            if n < sz {
                rodata_bytes.resize(rodata_bytes.len() + (sz - n), 0);
            }
        }
    }

    // 2. Place initialized mutable RAM globals first so `init_bytes` is compact,
    //    then zero-initialized mutable RAM globals.
    let mut init_bytes: Vec<u8> = Vec::new();
    for (gi, g) in program.globals.iter().enumerate() {
        if g.is_extern || g.fixed_addr.is_some() || g.in_rom || !g.mutable {
            continue;
        }
        if g.init.iter().any(|&b| b != 0) {
            let align = (g.align as u32).max(4);
            ram_off = align_up(ram_off, align);
            init_bytes.resize(ram_off as usize, 0);
            global_locs.insert(gi, GlobalLoc::Ram(ram_off));
            let sz = program.type_size_u32(&g.ty) as usize;
            let n = g.init.len().min(sz);
            init_bytes.extend_from_slice(&g.init[..n]);
            if n < sz {
                init_bytes.resize(init_bytes.len() + (sz - n), 0);
            }
            ram_off = init_bytes.len() as u32;
        }
    }

    for (gi, g) in program.globals.iter().enumerate() {
        if g.is_extern
            || g.fixed_addr.is_some()
            || g.in_rom
            || !g.mutable
            || global_locs.contains_key(&gi)
        {
            continue;
        }
        let align = (g.align as u32).max(4);
        ram_off = align_up(ram_off, align);
        global_locs.insert(gi, GlobalLoc::Ram(ram_off));
        ram_off += program.type_size_u32(&g.ty);
    }

    // 3. Compute per-function local + SSA frame layouts via liveness coloring.
    let mut fn_ram_size = vec![0u32; program.functions.len()];
    let mut fn_slot_rel: Vec<Vec<u32>> = Vec::with_capacity(program.functions.len());
    let mut fn_val_rel: Vec<Vec<(ValueId, u16, u32)>> = Vec::with_capacity(program.functions.len());
    let mut fn_escaped_locals: HashMap<u32, HashSet<SlotId>> = HashMap::new();
    let mut fn_mem_vals: HashMap<u32, HashSet<ValueId>> = HashMap::new();

    for (fid, f) in program.functions.iter().enumerate() {
        let fl = aun_ir::frame_alloc::layout_function_frame(program, f, 4, 4);
        fn_ram_size[fid] = fl.frame_size;

        let mut escaped = HashSet::new();
        for bb in &f.blocks {
            for inst in &bb.insts {
                if let aun_ir::IrInst::AddrLocal { slot, .. } = inst {
                    escaped.insert(*slot);
                }
            }
        }
        for loc in &f.locals {
            if !is_scalar_i32_ty(program, &loc.ty) && type_size(program, &loc.ty) > 0 {
                escaped.insert(loc.id);
            }
        }
        let mut mem_vals = HashSet::new();
        for &(vid, sz, _) in &fl.val_offs {
            if !matches!(sz, 1 | 2 | 4) {
                mem_vals.insert(vid);
            }
        }
        // Also force slice/struct/array/machine SSA values (even if 1..4 bytes) into memory.
        for bb in &f.blocks {
            for inst in &bb.insts {
                let agg_dst = match inst {
                    aun_ir::IrInst::LoadLocal { dst, ty, .. }
                    | aun_ir::IrInst::LoadPtr { dst, ty, .. }
                    | aun_ir::IrInst::Phi { dst, ty, .. }
                        if !is_scalar_i32_ty(program, ty) && type_size(program, ty) > 0 =>
                    {
                        Some(*dst)
                    }
                    aun_ir::IrInst::Call {
                        dst: Some(d),
                        func: cfid,
                        ..
                    } => {
                        let rty = &program.functions[*cfid as usize].ret_ty;
                        (!is_scalar_i32_ty(program, rty) && type_size(program, rty) > 0)
                            .then_some(*d)
                    }
                    _ => None,
                };
                if let Some(d) = agg_dst {
                    mem_vals.insert(d);
                }
            }
        }
        fn_escaped_locals.insert(f.id, escaped);
        fn_mem_vals.insert(f.id, mem_vals);
        fn_slot_rel.push(fl.slot_offs);
        fn_val_rel.push(fl.val_offs);
    }

    // 4. Overlay call trees from every exported root (`#[export]`, `main`, `#[entry]`).
    let frame_base = align_up(ram_off, 4);
    let callees = aun_ir::call_graph::build_call_graph(program);
    let mut roots: Vec<usize> = program
        .functions
        .iter()
        .enumerate()
        .filter(|(_, f)| {
            !f.is_test
                && !f.blocks.is_empty()
                && (f.export_name.is_some() || f.name == "main" || program.entry_fn == Some(f.id))
        })
        .map(|(i, _)| i)
        .collect();
    if let Some(eid) = program.entry_fn
        && !roots.contains(&(eid as usize))
        && (eid as usize) < program.functions.len()
    {
        roots.push(eid as usize);
    }

    let ram_limit = 0x1000_0000u32;
    let mut fn_ram_base: Vec<Option<u32>> = vec![None; program.functions.len()];
    let mut frame_peak = frame_base;
    let mut visiting = HashSet::new();
    for root in roots {
        aun_ir::call_graph::place_single_space_tree(
            root,
            &callees,
            &fn_ram_size,
            frame_base,
            ram_limit,
            4,
            0,
            "wasm32",
            &mut fn_ram_base,
            &mut frame_peak,
            &mut visiting,
        )?;
    }
    for idx in 0..program.functions.len() {
        let f = &program.functions[idx];
        if f.is_test || f.blocks.is_empty() || fn_ram_base[idx].is_some() {
            continue;
        }
        let base = align_up(frame_peak, 4);
        let end = base + fn_ram_size[idx];
        fn_ram_base[idx] = Some(base);
        frame_peak = frame_peak.max(end);
    }

    let mut slot_offs = Vec::with_capacity(program.functions.len());
    let mut val_offs = HashMap::new();
    let mut val_sizes = HashMap::new();
    for idx in 0..program.functions.len() {
        let rb = fn_ram_base[idx].unwrap_or(frame_base);
        slot_offs.push(fn_slot_rel[idx].iter().map(|&rel| rb + rel).collect());
        for &(vid, sz, rel) in &fn_val_rel[idx] {
            val_offs.insert((idx as u32, vid), rb + rel);
            val_sizes.insert((idx as u32, vid), sz);
        }
    }

    let total_ram_bytes = align_up(frame_peak, 4).max(4);

    // Append `init_bytes` template into `.rodata` for Context-mode `aun_state_init(ctx)`.
    let ctx_init_rodata_addr = if init_bytes.is_empty() {
        WASM_DATA_BASE
    } else {
        let cur = align_up(WASM_DATA_BASE + rodata_bytes.len() as u32, 4);
        let pad = (cur - (WASM_DATA_BASE + rodata_bytes.len() as u32)) as usize;
        rodata_bytes.resize(rodata_bytes.len() + pad, 0);
        rodata_bytes.extend_from_slice(&init_bytes);
        cur
    };

    let ram_base = align_up(WASM_DATA_BASE + rodata_bytes.len() as u32, 16);
    let total_mem_end = ram_base + total_ram_bytes;
    let initial_pages = total_mem_end.div_ceil(WASM_PAGE_SIZE).max(1);

    Ok(LayoutWasm {
        variant,
        rodata_base: WASM_DATA_BASE,
        rodata_bytes,
        ram_base,
        init_bytes,
        ctx_init_rodata_addr,
        total_ram_bytes,
        initial_pages,
        global_locs,
        slot_offs,
        val_offs,
        val_sizes,
        fn_escaped_locals,
        fn_mem_vals,
    })
}
