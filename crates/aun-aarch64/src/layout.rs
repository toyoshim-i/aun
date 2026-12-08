//! Static *Uchiguri* state-frame layout for 64-bit AArch64 linkable modules.
//!
//! All RAM offsets are relative to the module's state base register (`x19`), starting at `0`.

use aun_ir::{Aarch64Variant, IrGlobal, IrProgram, IrType, TargetCpu, ValueId};
use std::collections::{HashMap, HashSet};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GlobalLoc {
    /// Byte offset inside `__aun_ram` (addressed via `[x19, #offset]`).
    Ram(u32),
    /// Immutable ROM/rodata global index (emitted as `__aun_ro_{idx}`).
    Rom(usize),
}

#[derive(Debug, Clone)]
pub struct LayoutAarch64 {
    pub variant: Aarch64Variant,
    /// Total 16-byte-aligned size of the module's static state buffer (`AUN_STATE_SIZE`).
    pub total_state_size: u32,
    /// End of allocated mutable globals (relative to `x19`).
    pub globals_end: u32,
    pub global_locs: HashMap<usize, GlobalLoc>,
    /// Non-zero mutable global initializers `(ram_offset, init_bytes)`.
    pub ram_inits: Vec<(u32, Vec<u8>)>,
    /// Per-function local slot offsets (relative to `x19`).
    pub slot_offs: Vec<Vec<u32>>,
    /// Per-SSA value offsets (relative to `x19`).
    pub val_offs: HashMap<(u32, ValueId), u32>,
    pub val_sizes: HashMap<(u32, ValueId), u16>,
    /// Static return buffer offset (relative to `x19`) for aggregate returns (`sz == 3 || (sz > 4 && sz != 8)`).
    pub ret_buf_off: u32,
    /// Worst-case hardware stack usage (bytes, 16-byte aligned per AAPCS64).
    pub max_stack_bytes: u32,
}

pub fn resolve_variant(program: &IrProgram) -> Aarch64Variant {
    if let Some(t) = &program.target
        && let Ok(TargetCpu::Aarch64(v)) = t.resolved_cpu()
    {
        return v;
    }
    Aarch64Variant::Armv8A
}

pub fn type_size(program: &IrProgram, ty: &IrType) -> u16 {
    program.type_size(ty)
}

fn align_for_size(sz: u32) -> u32 {
    if sz >= 8 {
        8
    } else if sz >= 4 {
        4
    } else if sz >= 2 {
        2
    } else {
        1
    }
}

fn align_up(addr: u32, align: u32) -> u32 {
    if align <= 1 {
        return addr;
    }
    (addr + align - 1) & !(align - 1)
}

fn eval_init_bytes_le(program: &IrProgram, g: &IrGlobal) -> Vec<u8> {
    let sz = type_size(program, &g.ty) as usize;
    let mut raw = vec![0u8; sz];
    let n = g.init.len().min(sz);
    raw[..n].copy_from_slice(&g.init[..n]);
    raw
}

fn is_zero_bytes(bytes: &[u8]) -> bool {
    bytes.iter().all(|&b| b == 0)
}

pub fn compute_layout(program: &aun_ir::pipeline::PreparedIr) -> Result<LayoutAarch64, String> {
    let variant = resolve_variant(program);

    // Reject bare-metal-only hardware features on hosted AArch64 library targets.
    if let Some(t) = &program.target {
        if !t.bank_groups.is_empty() {
            return Err("AArch64 module targets do not support hardware `bank_group`".to_string());
        }
        if !t.interrupt_controllers.is_empty() {
            return Err(
                "AArch64 module targets do not support hardware `interrupt_controller`".to_string(),
            );
        }
        if !t.overlay_slots.is_empty() {
            return Err("AArch64 module targets do not support `overlay_slot`".to_string());
        }
    }

    // 1. Validate globals and classify ROM vs mutable RAM globals (small scalars vs large arrays).
    let mut global_locs = HashMap::new();
    let mut small_ram_globals: Vec<(usize, u32)> = Vec::new();
    let mut large_ram_globals: Vec<(usize, u32)> = Vec::new();
    for (idx, g) in program.globals.iter().enumerate() {
        if g.fixed_addr.is_some() {
            return Err(format!(
                "AArch64 PIC module target does not support fixed-address global `{}`",
                g.name
            ));
        }
        let sz = type_size(program, &g.ty).max(1) as u32;
        if g.in_rom || !g.mutable {
            global_locs.insert(idx, GlobalLoc::Rom(idx));
        } else if sz <= 64 {
            small_ram_globals.push((idx, sz));
        } else {
            large_ram_globals.push((idx, sz));
        }
    }

    // 2. Reserve static aggregate return buffer at offset 0 if needed, followed immediately by
    //    Uchiguri local/SSA frames so hot local loads/stores hit `[x19, #imm12]` directly instead
    //    of being pushed past large `static mut` arrays.
    let mut frame_cur = 0u32;
    let max_ret_buf_sz: u32 = program
        .functions
        .iter()
        .filter(|f| !f.is_test && !f.blocks.is_empty())
        .map(|f| type_size(program, &f.ret_ty) as u32)
        .filter(|&sz| sz > 0 && !matches!(sz, 1 | 2 | 4 | 8))
        .max()
        .unwrap_or(0);
    let ret_buf_off = frame_cur;
    if max_ret_buf_sz > 0 {
        frame_cur = align_up(frame_cur + max_ret_buf_sz, 8);
    }

    // 3. Compute per-function local + SSA frame sizes.
    let mut fn_ram_size = vec![0u32; program.functions.len()];
    let mut fn_slot_rel: Vec<Vec<u32>> = Vec::with_capacity(program.functions.len());
    let mut fn_val_rel: Vec<Vec<(ValueId, u16, u32)>> = Vec::with_capacity(program.functions.len());
    for (fid, f) in program.functions.iter().enumerate() {
        let mut off = 0u32;
        let mut s_rel = Vec::with_capacity(f.locals.len());
        for loc in &f.locals {
            let sz = type_size(program, &loc.ty).max(1) as u32;
            off = align_up(off, align_for_size(sz));
            s_rel.push(off);
            off += sz;
        }
        let mut v_rel = Vec::new();
        let mut seen = HashSet::new();
        for bb in &f.blocks {
            for inst in &bb.insts {
                if let Some((dst, sz)) = inst_dst_and_size(program, inst)
                    && seen.insert(dst)
                {
                    off = align_up(off, align_for_size(sz as u32));
                    v_rel.push((dst, sz, off));
                    off += sz as u32;
                }
            }
        }
        fn_ram_size[fid] = align_up(off, 8);
        fn_slot_rel.push(s_rel);
        fn_val_rel.push(v_rel);
    }

    // 4. Overlay call trees from every exported root (`pub fn` or `main` / `entry_fn`).
    let callees = aun_ir::call_graph::build_call_graph(program);
    let mut roots: Vec<usize> = program
        .functions
        .iter()
        .enumerate()
        .filter(|(_, f)| !f.is_test && !f.blocks.is_empty() && (f.is_pub || f.name == "main"))
        .map(|(i, _)| i)
        .collect();
    if let Some(eid) = program.entry_fn
        && !roots.contains(&(eid as usize))
        && (eid as usize) < program.functions.len()
    {
        roots.push(eid as usize);
    }

    let ram_limit = 0x1000_0000u32; // 256 MiB sanity cap for static state buffer
    let mut fn_ram_base: Vec<Option<u32>> = vec![None; program.functions.len()];
    let mut frame_peak = frame_cur;
    let mut visiting = HashSet::new();
    let mut max_call_stack = 0u32;

    // Each internal AArch64 function pushes `stp x29, x30, [sp, #-16]!` (16 bytes).
    for root in roots {
        let depth = aun_ir::call_graph::place_single_space_tree(
            root,
            &callees,
            &fn_ram_size,
            frame_cur,
            ram_limit,
            8,
            16,
            "AArch64",
            &mut fn_ram_base,
            &mut frame_peak,
            &mut visiting,
        )?;
        max_call_stack = max_call_stack.max(depth);
    }

    // Place any remaining non-test functions.
    for idx in 0..program.functions.len() {
        let f = &program.functions[idx];
        if f.is_test || f.blocks.is_empty() || fn_ram_base[idx].is_some() {
            continue;
        }
        let base = align_up(frame_peak, 8);
        let end = base + fn_ram_size[idx];
        fn_ram_base[idx] = Some(base);
        frame_peak = frame_peak.max(end);
    }

    let mut slot_offs = Vec::with_capacity(program.functions.len());
    let mut val_offs = HashMap::new();
    let mut val_sizes = HashMap::new();
    for idx in 0..program.functions.len() {
        let rb = fn_ram_base[idx].unwrap_or(frame_cur);
        slot_offs.push(fn_slot_rel[idx].iter().map(|&rel| rb + rel).collect());
        for &(vid, sz, rel) in &fn_val_rel[idx] {
            val_offs.insert((idx as u32, vid), rb + rel);
            val_sizes.insert((idx as u32, vid), sz);
        }
    }

    // 5. Place small scalar mutable globals right after the Uchiguri frame (so they also fit in
    //    `[x19, #imm12]`), then large mutable arrays after them.
    let mut ram_cur = align_up(frame_peak, 8);
    let mut ram_inits = Vec::new();
    for (idx, sz) in small_ram_globals
        .into_iter()
        .chain(large_ram_globals.into_iter())
    {
        let g = &program.globals[idx];
        let align = align_for_size(sz);
        let off = align_up(ram_cur, align);
        global_locs.insert(idx, GlobalLoc::Ram(off));
        let bytes = eval_init_bytes_le(program, g);
        if !is_zero_bytes(&bytes) {
            ram_inits.push((off, bytes));
        }
        ram_cur = off + sz;
    }
    let globals_end = align_up(ram_cur, 8);

    // Exported C wrapper pushes 32 bytes (x29, x30, x19, pad) + max internal call depth.
    let max_stack_bytes = 32 + max_call_stack;
    let total_state_size = align_up(globals_end.max(16), 16);

    Ok(LayoutAarch64 {
        variant,
        total_state_size,
        globals_end,
        global_locs,
        ram_inits,
        slot_offs,
        val_offs,
        val_sizes,
        ret_buf_off,
        max_stack_bytes,
    })
}

fn inst_dst_and_size(program: &IrProgram, inst: &aun_ir::IrInst) -> Option<(ValueId, u16)> {
    program
        .inst_dst_and_size(inst)
        .map(|(d, sz)| (d, sz.max(1)))
}
