//! Big-endian, even-aligned 32-bit *Uchiguri* RAM layout and static stack depth proof
//! for Motorola 68000 (`m68k`).

use aun_ir::{IrGlobal, IrProgram, IrType, M68kVariant, TargetCpu, ValueId};
use std::collections::{HashMap, HashSet};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GlobalLoc {
    /// Fixed or bare-metal allocated 32-bit RAM / MMIO address (never relocated).
    Ram(u32),
    /// Relocatable initialized `.data` offset (Human68k `.X`).
    Data(u32),
    /// Relocatable zero-initialized `.bss` offset (Human68k `.X`).
    Bss(u32),
    /// ROM constant table label (`__aun_rom_g<N>`).
    Rom(usize),
}

#[derive(Debug, Clone)]
pub struct RamInit {
    pub addr: u32,
    pub bytes: Vec<u8>,
}

#[derive(Debug, Clone)]
pub struct LayoutM68k {
    pub variant: M68kVariant,
    pub x68k_exec: bool,
    pub code_origin: u32,
    pub code_end: u32,
    pub ram_start: u32,
    pub ram_end: u32,
    pub ram_used_end: u32,
    pub stack_top: u32,
    pub stack_budget: u32,
    pub max_stack_bytes: u32,
    pub global_locs: HashMap<usize, GlobalLoc>,
    pub rom_inits: HashMap<usize, Vec<u8>>,
    pub ram_inits: Vec<RamInit>,
    /// Contiguous initialized `.data` payload for Human68k `.X` (even-padded).
    pub data_bytes: Vec<u8>,
    /// Total zero-initialized `.bss` byte size for Human68k `.X` (4-byte aligned).
    pub bss_size: u32,
    /// Per-function local/param slot RAM addresses (or `.bss` offsets in `.X` mode).
    pub slot_addrs: Vec<Vec<u32>>,
    /// Per-function SSA value RAM addresses (or `.bss` offsets in `.X` mode).
    pub val_addrs: HashMap<(u32, ValueId), u32>,
    /// Per-function SSA value byte sizes: `(fn_idx, value_id) -> size`.
    pub val_sizes: HashMap<(u32, ValueId), u16>,
    /// Hardware autovector IRQ handlers (bare-metal): index 0..=6 -> Level 1..=7 (vectors 25..=31).
    pub irq_levels: [Option<usize>; 7],
    /// Functions emitted as direct `movem.l ...; rte` entries (all `#[interrupt]` in `.X` mode,
    /// plus bare `#[interrupt]` in bare-metal mode).
    pub rte_isrs: HashSet<usize>,
    /// Static RAM return buffer for functions returning 3 bytes or > 4 bytes (0 if unused).
    pub ret_buf_addr: u32,
    /// Functions whose address is taken via `IrInst::AddrFn(IrFnTarget::Fn(fid))`.
    pub addr_taken_fns: HashSet<usize>,
    /// `(address, size)` of each function's static frame.
    pub fn_frames: Vec<(u32, u32)>,
}

/// Most bytes of `.data` covered by the `d16(a5)` window at the expense of `.bss`.
const MAX_A5_DATA: u32 = 0x4000;

impl LayoutM68k {
    /// Bytes at the end of `.data` that the 64 KiB `d16(a5)` window covers before `.bss`.
    pub fn a5_data_bytes(&self) -> u32 {
        (self.data_bytes.len() as u32).min(MAX_A5_DATA)
    }
}

pub fn type_size(program: &IrProgram, ty: &IrType) -> u16 {
    program.type_size(ty)
}

/// Converts little-endian scalar initializer bytes produced by `aun-front` into
/// big-endian 68000 byte order according to `ty`.
pub fn to_be_init_bytes(program: &IrProgram, ty: &IrType, le_bytes: &[u8]) -> Vec<u8> {
    aun_ir::backend::to_big_endian_init_bytes(program, ty, le_bytes)
}

fn eval_init_bytes_be(program: &IrProgram, g: &IrGlobal) -> Vec<u8> {
    if g.init.is_empty() {
        return vec![0u8; program.type_size_u32(&g.ty) as usize];
    }
    to_be_init_bytes(program, &g.ty, &g.init)
}

fn is_zero_bytes(bytes: &[u8]) -> bool {
    bytes.iter().all(|&b| b == 0)
}

fn align_up(addr: u32, align: u32) -> u32 {
    if align <= 1 {
        return addr;
    }
    let rem = addr % align;
    if rem == 0 { addr } else { addr + (align - rem) }
}

pub fn compute_layout(
    program: &aun_ir::pipeline::PreparedIr,
    default_code_origin: u32,
    x68k_exec: bool,
) -> Result<LayoutM68k, String> {
    let variant = match program.target.as_ref().map(|t| t.resolved_cpu()) {
        Some(Ok(TargetCpu::M68k(v))) => v,
        Some(Ok(other)) => {
            return Err(format!(
                "aun-m68k cannot compile target CPU {:?} (expected m68k)",
                other
            ));
        }
        Some(Err(e)) => return Err(e),
        None => M68kVariant::M68000,
    };

    let mut code_origin: u32 = if x68k_exec { 0 } else { default_code_origin };
    let mut code_end: u32 = if x68k_exec { 0x00FF_FFFF } else { 0x003F_FFFF };
    let mut ram_start: u32 = if x68k_exec { 0 } else { 0x00FF_0000 };
    let mut ram_limit: u32 = if x68k_exec { 0x00BF_FFFF } else { 0x00FF_F7FF };
    let mut stack_top: u32 = 0x00FF_FFFE;
    let mut stack_budget: u32 = if x68k_exec { 4096 } else { 2048 };
    let mut named_spaces: HashMap<String, (u32, u32)> = HashMap::new();

    if let Some(t) = &program.target {
        for sp in &t.spaces {
            named_spaces.insert(sp.name.clone(), (sp.start, sp.end));
            match sp.kind {
                aun_ir::IrAddrSpace::Code if !x68k_exec => {
                    code_origin = sp.start;
                    code_end = sp.end;
                }
                aun_ir::IrAddrSpace::Ram | aun_ir::IrAddrSpace::Data => {
                    if x68k_exec {
                        ram_limit = sp.end.saturating_sub(sp.start);
                    } else {
                        ram_start = sp.start;
                        ram_limit = sp.end;
                    }
                }
                _ => match sp.name.as_str() {
                    "Rom" | "PrgRom" | "Code" if !x68k_exec => {
                        code_origin = sp.start;
                        code_end = sp.end;
                    }
                    "Ram" | "WorkRam" | "MainRam" | "WRam" => {
                        if x68k_exec {
                            ram_limit = sp.end.saturating_sub(sp.start);
                        } else {
                            ram_start = sp.start;
                            ram_limit = sp.end;
                        }
                    }
                    _ => {}
                },
            }
        }
        if let Some(stk) = t.stacks.first() {
            // 68000 stack pointer must be even-aligned.
            stack_top = (stk.end.saturating_add(1)) & !1;
            stack_budget = stk.end.saturating_sub(stk.start).saturating_add(1);
        }
    }

    let mut ram_cur = align_up(ram_start, 2);
    let mut named_cursors: HashMap<String, u32> = named_spaces
        .iter()
        .map(|(k, &(s, _))| (k.clone(), s))
        .collect();

    let mut global_locs = HashMap::new();
    let mut rom_inits = HashMap::new();
    let mut ram_inits = Vec::new();
    let mut data_bytes: Vec<u8> = Vec::new();
    let mut pending_data: Vec<(usize, u32, Vec<u8>)> = Vec::new();
    // Defer main-RAM/`.bss` globals until after Uchiguri function frames and sort them by
    // ascending size so hot frames and small scalar/struct globals stay inside the 64 KiB
    // `d16(a5)` base-relative window even when a program declares >64 KiB framebuffers/arrays.
    let mut pending_ram_globals: Vec<(usize, u32, u32, Option<Vec<u8>>)> = Vec::new();

    for (idx, g) in program.globals.iter().enumerate() {
        if let Some(fixed) = g.fixed_addr {
            global_locs.insert(idx, GlobalLoc::Ram(fixed));
            continue;
        }
        if g.in_rom {
            global_locs.insert(idx, GlobalLoc::Rom(idx));
            rom_inits.insert(idx, eval_init_bytes_be(program, g));
            continue;
        }
        let sz = program.type_size_u32(&g.ty).max(1);
        // 68000 requires even alignment for 16-bit/32-bit accesses.
        let min_align = if sz >= 2 { 2 } else { 1 };
        let align = (g.align as u32).max(min_align);
        if x68k_exec {
            let init = if g.init.is_empty() {
                Vec::new()
            } else {
                eval_init_bytes_be(program, g)
            };
            if !is_zero_bytes(&init) {
                pending_data.push((idx, align, init));
            } else {
                pending_ram_globals.push((idx, sz, align, None));
            }
            continue;
        }
        let named_non_main = match g.space.as_deref() {
            Some(sp_name)
                if sp_name != "Ram"
                    && sp_name != "WorkRam"
                    && sp_name != "MainRam"
                    && sp_name != "WRam" =>
            {
                named_spaces.get(sp_name).copied().map(|b| (sp_name, b))
            }
            _ => None,
        };
        if let Some((sp_name, (s, e))) = named_non_main {
            let cur = named_cursors.entry(sp_name.to_string()).or_insert(s);
            let a = align_up(*cur, align);
            if a + sz > e + 1 {
                return Err(format!(
                    "global `{}` ({sz}B) overflows space `{sp_name}` (0x{s:06X}..0x{e:06X})",
                    g.name
                ));
            }
            *cur = a + sz;
            global_locs.insert(idx, GlobalLoc::Ram(a));
            let init = eval_init_bytes_be(program, g);
            if !is_zero_bytes(&init) {
                ram_inits.push(RamInit {
                    addr: a,
                    bytes: init,
                });
            }
        } else {
            let init = eval_init_bytes_be(program, g);
            let init_opt = if is_zero_bytes(&init) {
                None
            } else {
                Some(init)
            };
            pending_ram_globals.push((idx, sz, align, init_opt));
        }
    }
    // `.data` precedes `.bss`: its small objects go last, next to the hot part of `.bss`.
    pending_data.sort_by_key(|(idx, _, init)| (std::cmp::Reverse(init.len()), *idx));
    for (idx, align, init) in pending_data {
        let off = align_up(data_bytes.len() as u32, align);
        data_bytes.resize(off as usize, 0);
        data_bytes.extend_from_slice(&init);
        global_locs.insert(idx, GlobalLoc::Data(off));
    }
    if x68k_exec && (data_bytes.len() & 1) != 0 {
        data_bytes.push(0);
    }

    // Discover main, IRQ handlers, dynamic RTE ISRs, and call graph.
    let mut irq_levels: [Option<usize>; 7] = [None; 7];
    let mut rte_isrs: HashSet<usize> = HashSet::new();
    let mut isr_roots: Vec<usize> = Vec::new();
    let mut main_fn = None;
    for (idx, f) in program.functions.iter().enumerate() {
        if f.name == "main" {
            main_fn = Some(idx);
        }
        if let Some(src) = &f.interrupt_source {
            if x68k_exec || src.is_empty() {
                rte_isrs.insert(idx);
                isr_roots.push(idx);
            } else {
                let u = src.to_ascii_uppercase();
                let lvl = if u.contains("VBLANK") || u.contains("IRQ6") || u.contains("LEVEL6") {
                    6usize
                } else if u.contains("HBLANK") || u.contains("IRQ4") || u.contains("LEVEL4") {
                    4usize
                } else if u.contains("EXT") || u.contains("IRQ2") || u.contains("LEVEL2") {
                    2usize
                } else if u.contains("NMI") || u.contains("IRQ7") || u.contains("LEVEL7") {
                    7usize
                } else if u.contains("IRQ5") || u.contains("LEVEL5") {
                    5usize
                } else if u.contains("IRQ3") || u.contains("LEVEL3") {
                    3usize
                } else {
                    1usize
                };
                if f.is_fixed_abi {
                    rte_isrs.insert(idx);
                }
                irq_levels[lvl - 1] = Some(idx);
                isr_roots.push(idx);
            }
        } else if f.isr_entry.is_some() {
            isr_roots.push(idx);
        }
    }

    let callees = aun_ir::call_graph::build_call_graph(program);
    let main_roots: Vec<usize> = main_fn.into_iter().collect();
    aun_ir::call_graph::validate_disjoint_isr_reachability(
        program,
        &callees,
        &main_roots,
        &isr_roots,
    )?;

    let max_ret_sz = program
        .functions
        .iter()
        .map(|f| type_size(program, &f.ret_ty))
        .max()
        .unwrap_or(0);
    let ret_buf_addr = if max_ret_sz == 3 || max_ret_sz > 4 {
        ram_cur = align_up(ram_cur, 2);
        let end = u64::from(ram_cur) + u64::from(align_up(u32::from(max_ret_sz), 2));
        if end > u64::from(ram_limit) + 1 {
            return Err(format!(
                "RAM overflow allocating {max_ret_sz}-byte m68k return buffer"
            ));
        }
        let addr = ram_cur;
        ram_cur = end as u32;
        addr
    } else {
        0
    };

    // Compute per-function RAM frame demands via shared liveness-colored Uchiguri frame allocation
    // (all >= 2B values even-aligned for 68000).
    let mut fn_slot_rel: Vec<Vec<u32>> = Vec::with_capacity(program.functions.len());
    let mut fn_val_rel: Vec<Vec<(ValueId, u16, u32)>> = Vec::with_capacity(program.functions.len());
    let mut fn_ram_size: Vec<u32> = Vec::with_capacity(program.functions.len());

    for f in &program.functions {
        let loads = aun_ir::regalloc::stable_local_loads(f, |_, slot, ty| {
            type_size(program, ty) == type_size(program, &f.locals[slot as usize].ty)
        });
        let fl = aun_ir::frame_alloc::layout_function_frame_sharing_loads(program, f, 2, 2, &loads);
        fn_ram_size.push(fl.frame_size);
        fn_slot_rel.push(fl.slot_offs);
        fn_val_rel.push(fl.val_offs);
    }

    let mut fn_ram_base: Vec<Option<u32>> = vec![None; program.functions.len()];
    let mut ram_peak = align_up(ram_cur, 2);

    let mut max_main_stack = 0u32;
    if let Some(m) = main_fn {
        let mut visiting = HashSet::new();
        max_main_stack = 4 + aun_ir::call_graph::place_single_space_tree(
            m,
            &callees,
            &fn_ram_size,
            ram_peak,
            ram_limit,
            2,
            4,
            "m68k",
            &mut fn_ram_base,
            &mut ram_peak,
            &mut visiting,
        )?;
    }

    // Disjoint Uchiguri partitions for IRQ levels 1..=7.
    let mut isr_stack = 0u32;
    for isr_root in isr_roots {
        let mut visiting = HashSet::new();
        let depth = aun_ir::call_graph::place_single_space_tree(
            isr_root,
            &callees,
            &fn_ram_size,
            ram_peak,
            ram_limit,
            2,
            4,
            "m68k",
            &mut fn_ram_base,
            &mut ram_peak,
            &mut visiting,
        )?;
        // 68000 exception pushes SR (2) + PC (4) = 6B + MOVEM D0-D7/A0-A6 (60B) = 66B.
        isr_stack += 66 + depth;
    }

    for idx in 0..program.functions.len() {
        if fn_ram_base[idx].is_none() {
            let mut visiting = HashSet::new();
            let _ = aun_ir::call_graph::place_single_space_tree(
                idx,
                &callees,
                &fn_ram_size,
                ram_peak,
                ram_limit,
                2,
                4,
                "m68k",
                &mut fn_ram_base,
                &mut ram_peak,
                &mut visiting,
            )?;
        }
    }

    // Place main-RAM/`.bss` globals after Uchiguri function frames, smallest first, so small
    // scalar/struct globals remain in the 64 KiB `d16(a5)` range ahead of large buffers.
    pending_ram_globals.sort_by_key(|&(_, sz, _, _)| sz);
    for (idx, sz, align, init_opt) in pending_ram_globals {
        let g = &program.globals[idx];
        let a = align_up(ram_peak, align);
        if u64::from(a) + u64::from(sz) > u64::from(ram_limit) + 1 {
            return Err(format!(
                "global `{}` ({sz}B) overflows {} (0x{ram_start:06X}..0x{ram_limit:06X})",
                g.name,
                if x68k_exec { ".bss RAM budget" } else { "Ram" }
            ));
        }
        ram_peak = a + sz;
        if x68k_exec {
            global_locs.insert(idx, GlobalLoc::Bss(a));
        } else {
            global_locs.insert(idx, GlobalLoc::Ram(a));
            if let Some(bytes) = init_opt {
                ram_inits.push(RamInit { addr: a, bytes });
            }
        }
    }

    let mut addr_taken_fns: HashSet<usize> = HashSet::new();
    let mut max_indirect_arg_stack: u32 = 0;
    let mut uses_arith_helper = false;
    for f in &program.functions {
        for bb in &f.blocks {
            for inst in &bb.insts {
                match inst {
                    aun_ir::IrInst::BinOp { op, ty, .. } => {
                        let sz = type_size(program, ty);
                        let has_frac =
                            matches!(ty, aun_ir::IrType::Fixed { frac_bits, .. } if *frac_bits > 0);
                        if matches!(
                            op,
                            aun_ir::IrBinOp::Mul
                                | aun_ir::IrBinOp::MulFixedTrunc
                                | aun_ir::IrBinOp::Div
                                | aun_ir::IrBinOp::Rem
                        ) && (sz == 4 || has_frac)
                        {
                            uses_arith_helper = true;
                        }
                    }
                    aun_ir::IrInst::AddrFn {
                        target: aun_ir::IrFnTarget::Fn(tfid),
                        ..
                    } => {
                        addr_taken_fns.insert(*tfid as usize);
                    }
                    aun_ir::IrInst::CallIndirect {
                        sig: Some(sid),
                        args,
                        ..
                    } => {
                        let sd = &program.fn_ptr_sigs[*sid as usize];
                        if sd.params.iter().all(|(_, r)| r.is_empty()) {
                            let mut reg_used = 0usize;
                            let mut stk = 0u32;
                            for (_, pty) in args {
                                let sz = type_size(program, pty);
                                if matches!(sz, 1 | 2 | 4) && reg_used < 3 {
                                    reg_used += 1;
                                } else {
                                    stk += align_up(u32::from(sz.max(2)), 2);
                                }
                            }
                            let thunk_save = if stk > 0 { 4 } else { 0 };
                            max_indirect_arg_stack = max_indirect_arg_stack.max(stk + thunk_save);
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    let max_asm_out_stack = program
        .functions
        .iter()
        .flat_map(|f| f.blocks.iter())
        .flat_map(|bb| bb.insts.iter())
        .filter_map(|inst| match inst {
            aun_ir::IrInst::InlineAsm(asm) => Some((asm.outputs.len() as u32) * 4),
            _ => None,
        })
        .max()
        .unwrap_or(0);
    let helper_stack = if uses_arith_helper { 32 } else { 0 };
    let max_stack_bytes =
        max_main_stack + isr_stack + max_asm_out_stack + max_indirect_arg_stack + helper_stack + 16;
    if max_stack_bytes > stack_budget {
        return Err(format!(
            "m68k stack overflow: worst-case {max_stack_bytes} bytes exceeds budget {stack_budget} bytes"
        ));
    }

    let mut slot_addrs = Vec::with_capacity(program.functions.len());
    let mut fn_frames = Vec::with_capacity(program.functions.len());
    let mut val_addrs = HashMap::new();
    let mut val_sizes = HashMap::new();
    for idx in 0..program.functions.len() {
        let rb = fn_ram_base[idx].unwrap_or(ram_start);
        fn_frames.push((rb, fn_ram_size[idx]));
        slot_addrs.push(fn_slot_rel[idx].iter().map(|&rel| rb + rel).collect());
        for &(vid, sz, rel) in &fn_val_rel[idx] {
            val_addrs.insert((idx as u32, vid), rb + rel);
            val_sizes.insert((idx as u32, vid), sz);
        }
    }

    let ram_used_end = if x68k_exec {
        align_up(ram_peak, 4)
    } else {
        ram_peak
    };
    let bss_size = if x68k_exec { ram_used_end } else { 0 };

    Ok(LayoutM68k {
        variant,
        x68k_exec,
        code_origin,
        code_end,
        ram_start,
        ram_end: ram_limit,
        ram_used_end,
        stack_top,
        stack_budget,
        max_stack_bytes,
        global_locs,
        rom_inits,
        ram_inits,
        data_bytes,
        bss_size,
        slot_addrs,
        val_addrs,
        val_sizes,
        irq_levels,
        rte_isrs,
        ret_buf_addr,
        addr_taken_fns,
        fn_frames,
    })
}
