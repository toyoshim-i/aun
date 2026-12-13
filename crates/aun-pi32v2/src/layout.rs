//! Static *Uchiguri* state-frame and XIP/SRAM code-section layout for JieLi `pi32v2` modules.
//!
//! All RAM offsets are relative to the module's state base register (`r15`), starting at `0`.

use aun_ir::{IrAddrSpace, IrGlobal, IrProgram, IrType, Pi32v2Variant, TargetCpu, ValueId};
use std::collections::{HashMap, HashSet};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CodeSpace {
    /// Default XIP Flash code (`.text`).
    Xip,
    /// Zero-wait-state SRAM-resident code (`.section .ram_text,"ax",@progbits`).
    Sram,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GlobalLoc {
    /// Byte offset inside `__aun_ram` (addressed via `r15`).
    Ram(u32),
    /// Immutable ROM/rodata global index (emitted as `__aun_ro_{idx}`).
    Rom(usize),
}

#[derive(Debug, Clone)]
pub struct LayoutPi32v2 {
    pub variant: Pi32v2Variant,
    /// Total 4-byte-aligned size of the module's static state buffer (`AUN_STATE_SIZE`).
    pub total_state_size: u32,
    /// End of allocated mutable globals (relative to `r15`).
    pub globals_end: u32,
    pub global_locs: HashMap<usize, GlobalLoc>,
    /// Non-zero mutable global initializers `(ram_offset, init_bytes)`.
    pub ram_inits: Vec<(u32, Vec<u8>)>,
    /// Per-function local slot offsets (relative to `r15`).
    pub slot_offs: Vec<Vec<u32>>,
    /// Per-SSA value offsets (relative to `r15`).
    pub val_offs: HashMap<(u32, ValueId), u32>,
    pub val_sizes: HashMap<(u32, ValueId), u16>,
    /// Per-function XIP (`.text`) vs SRAM (`.ram_text` / `.app_ram`) placement.
    pub fn_code_space: Vec<CodeSpace>,
    /// Target ELF section name for `CodeSpace::Sram` (default `.ram_text`, or `.app_ram` for `AppRam` / `--sram-section`).
    pub sram_section: String,
    /// Static return buffer offset (relative to `r15`) for aggregate returns (`sz == 3 || sz > 4`).
    pub ret_buf_off: u32,
    /// Worst-case hardware stack usage (bytes, 4-byte aligned).
    pub max_stack_bytes: u32,
}

impl LayoutPi32v2 {
    /// Returns a map of static RAM global IDs to their assigned offsets in `__aun_ram`.
    pub fn ram_global_addrs(&self) -> HashMap<u32, u32> {
        self.global_locs
            .iter()
            .filter_map(|(&gid, &loc)| match loc {
                GlobalLoc::Ram(off) => Some((gid as u32, off)),
                _ => None,
            })
            .collect()
    }
}

pub fn resolve_variant(program: &IrProgram) -> Pi32v2Variant {
    if let Some(t) = &program.target
        && let Ok(TargetCpu::Pi32v2(v)) = t.resolved_cpu()
    {
        return v;
    }
    Pi32v2Variant::R3
}

pub fn type_size(program: &IrProgram, ty: &IrType) -> u16 {
    program.type_size(ty)
}

fn align_for_size(sz: u32) -> u32 {
    if sz >= 4 {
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
    let sz = program.type_size_u32(&g.ty) as usize;
    let mut raw = vec![0u8; sz];
    let n = g.init.len().min(sz);
    raw[..n].copy_from_slice(&g.init[..n]);
    raw
}

fn is_zero_bytes(bytes: &[u8]) -> bool {
    bytes.iter().all(|&b| b == 0)
}

fn space_is_sram_code(name: &str) -> bool {
    let l = name.to_ascii_lowercase();
    l == "sramcode"
        || l == "sram_code"
        || l == "ramcode"
        || l == "ram_code"
        || l == "ramtext"
        || l == "ram_text"
        || l == "appram"
        || l == "app_ram"
}

fn space_is_xip_code(name: &str) -> bool {
    let l = name.to_ascii_lowercase();
    (l == "code" || l == "rom" || l == "flash" || l == "xip" || l == "xipflash" || l == "xip_flash")
        && !space_is_sram_code(name)
}

pub fn compute_layout(
    program: &aun_ir::pipeline::PreparedIr,
    sram_section_override: Option<&str>,
) -> Result<LayoutPi32v2, String> {
    let variant = resolve_variant(program);

    // Reject bare-metal-only hardware features on linkable pi32v2 module targets.
    let mut sram_code_space_name: Option<String> = None;
    let mut xip_space_name: Option<String> = None;
    if let Some(t) = &program.target {
        if !t.bank_groups.is_empty() {
            return Err("pi32v2 module targets do not support hardware `bank_group`".to_string());
        }
        if !t.interrupt_controllers.is_empty() {
            return Err(
                "pi32v2 module targets do not support hardware `interrupt_controller`".to_string(),
            );
        }
        if !t.overlay_slots.is_empty() {
            return Err("pi32v2 module targets do not support `overlay_slot`".to_string());
        }
        for sp in &t.spaces {
            let is_sram_code = sp.kind == IrAddrSpace::SramCode
                || (sp.kind == IrAddrSpace::Flat && space_is_sram_code(&sp.name));
            let is_xip = sp.kind == IrAddrSpace::Code
                || (sp.kind == IrAddrSpace::Flat && space_is_xip_code(&sp.name));
            if is_sram_code {
                sram_code_space_name = Some(sp.name.clone());
            } else if is_xip {
                xip_space_name = Some(sp.name.clone());
            }
        }
    }

    // 1. Decide XIP (`.text`) vs SRAM (`.ram_text`) code placement per function, matching `aun-arm`.
    let callees = aun_ir::call_graph::build_call_graph(program);
    let mut fn_code_space = Vec::with_capacity(program.functions.len());
    for f in &program.functions {
        let cs = if let Some(sp_name) = program.fn_spaces.get(&f.id) {
            if sram_code_space_name.as_deref() == Some(sp_name.as_str())
                || space_is_sram_code(sp_name)
            {
                CodeSpace::Sram
            } else if xip_space_name.as_deref() == Some(sp_name.as_str())
                || space_is_xip_code(sp_name)
            {
                CodeSpace::Xip
            } else {
                return Err(format!(
                    "pi32v2 function `{}` cannot be placed in non-code space `{sp_name}`",
                    f.name
                ));
            }
        } else if sram_code_space_name.is_some() && (f.is_hot || program.is_isr_root(f)) {
            CodeSpace::Sram
        } else {
            CodeSpace::Xip
        };
        fn_code_space.push(cs);
    }

    // Transitive propagation for `#[space(Name, recursive)]` roots (#263).
    for (root_idx, f) in program.functions.iter().enumerate() {
        if !program.fn_spaces_recursive.contains(&f.id) {
            continue;
        }
        let target_cs = fn_code_space[root_idx];
        let mut stack = vec![root_idx];
        let mut visited = HashSet::new();
        visited.insert(root_idx);
        while let Some(cur) = stack.pop() {
            for &callee_idx in &callees[cur] {
                if !visited.insert(callee_idx) {
                    continue;
                }
                let cf = &program.functions[callee_idx];
                if program.fn_spaces.contains_key(&cf.id) || program.fn_cold.contains(&cf.id) {
                    continue;
                }
                fn_code_space[callee_idx] = target_cs;
                stack.push(callee_idx);
            }
        }
    }

    // 2. Validate globals and classify ROM vs mutable RAM globals (small scalars vs large arrays).
    let mut global_locs = HashMap::new();
    let mut small_ram_globals: Vec<(usize, u32)> = Vec::new();
    let mut large_ram_globals: Vec<(usize, u32)> = Vec::new();
    for (idx, g) in program.globals.iter().enumerate() {
        if g.fixed_addr.is_some() {
            return Err(format!(
                "pi32v2 module target does not support fixed-address global `{}`",
                g.name
            ));
        }
        let sz = program.type_size_u32(&g.ty).max(1);
        if g.in_rom || !g.mutable {
            global_locs.insert(idx, GlobalLoc::Rom(idx));
        } else if sz <= 64 {
            small_ram_globals.push((idx, sz));
        } else {
            large_ram_globals.push((idx, sz));
        }
    }

    // 3. Reserve static aggregate return buffer at offset 0 if needed, followed immediately by
    //    Uchiguri local/SSA frames so hot locals hit `[r15+imm]` directly.
    let mut frame_cur = 0u32;
    let max_ret_buf_sz: u32 = program
        .functions
        .iter()
        .filter(|f| !f.is_test && !f.blocks.is_empty())
        .map(|f| type_size(program, &f.ret_ty) as u32)
        .filter(|&sz| sz > 0 && !matches!(sz, 1 | 2 | 4))
        .max()
        .unwrap_or(0);
    let ret_buf_off = frame_cur;
    if max_ret_buf_sz > 0 {
        frame_cur = align_up(frame_cur + max_ret_buf_sz, 4);
    }

    // 4. Compute per-function local + SSA frame sizes via liveness coloring.
    let mut fn_ram_size = vec![0u32; program.functions.len()];
    let mut fn_slot_rel: Vec<Vec<u32>> = Vec::with_capacity(program.functions.len());
    let mut fn_val_rel: Vec<Vec<(ValueId, u16, u32)>> = Vec::with_capacity(program.functions.len());
    for (fid, f) in program.functions.iter().enumerate() {
        let fl =
            aun_ir::frame_alloc::layout_function_frame_with_byte_priority(program, f, 4, 4, true);
        fn_ram_size[fid] = fl.frame_size;
        fn_slot_rel.push(fl.slot_offs);
        fn_val_rel.push(fl.val_offs);
    }

    // 5. Overlay call trees from every exported root (`pub fn` or `main` / `entry_fn`).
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

    let ram_limit = 0x0008_0000u32; // 512 KiB sanity cap (AC791N on-chip SRAM)
    let mut fn_ram_base: Vec<Option<u32>> = vec![None; program.functions.len()];
    let mut frame_peak = frame_cur;
    let mut visiting = HashSet::new();
    let mut max_call_stack = 0u32;

    // Worst-case internal function prologue saves `{rets, r13-r4}` = 11 * 4 = 44 bytes.
    for root in roots {
        let depth = aun_ir::call_graph::place_single_space_tree(
            root,
            &callees,
            &fn_ram_size,
            frame_cur,
            ram_limit,
            4,
            44,
            "pi32v2",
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
        let base = align_up(frame_peak, 4);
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

    // 6. Place small scalar mutable globals right after the Uchiguri frame (so they also fit in
    //    `[r15+imm]`), then large mutable arrays after them.
    let mut ram_cur = align_up(frame_peak, 4);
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
    let globals_end = align_up(ram_cur, 4);

    // Exported C wrapper saves `{rets, r15, r14}` (12 bytes) + max internal call depth.
    let max_stack_bytes = 12 + max_call_stack;
    let total_state_size = align_up(globals_end.max(4), 4);
    let sram_section = if let Some(ov) = sram_section_override {
        if ov.starts_with('.') {
            ov.to_string()
        } else {
            format!(".{ov}")
        }
    } else if sram_code_space_name
        .as_deref()
        .is_some_and(|n| matches!(n.to_ascii_lowercase().as_str(), "appram" | "app_ram"))
    {
        ".app_ram".to_string()
    } else {
        ".ram_text".to_string()
    };

    Ok(LayoutPi32v2 {
        variant,
        total_state_size,
        globals_end,
        global_locs,
        ram_inits,
        slot_offs,
        val_offs,
        val_sizes,
        fn_code_space,
        sram_section,
        ret_buf_off,
        max_stack_bytes,
    })
}
