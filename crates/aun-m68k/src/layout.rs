//! Big-endian, even-aligned 32-bit *Uchiguri* RAM layout and static stack depth proof
//! for Motorola 68000 (`m68k`).

use aun_ir::{IrGlobal, IrInst, IrProgram, IrType, M68kVariant, TargetCpu, ValueId};
use std::collections::{HashMap, HashSet};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GlobalLoc {
    /// Fixed or allocated 32-bit RAM / MMIO address.
    Ram(u32),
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
    /// Per-function local/param slot RAM addresses: `slot_addrs[fn_idx][slot_idx]`.
    pub slot_addrs: Vec<Vec<u32>>,
    /// Per-function SSA value RAM addresses: `(fn_idx, value_id) -> addr`.
    pub val_addrs: HashMap<(u32, ValueId), u32>,
    /// Per-function SSA value byte sizes: `(fn_idx, value_id) -> size`.
    pub val_sizes: HashMap<(u32, ValueId), u16>,
    /// Hardware autovector IRQ handlers: index 0..=6 corresponds to Level 1..=7 (vectors 25..=31).
    pub irq_levels: [Option<usize>; 7],
}

pub fn type_size(program: &IrProgram, ty: &IrType) -> u16 {
    match ty {
        IrType::Ref { .. } | IrType::VolatileRef { .. } | IrType::FnPtr(_) => 4,
        IrType::Slice { .. } | IrType::ConstSlice(_) => 8,
        IrType::Array { elem, len } => type_size(program, elem) * len,
        _ => program.type_size(ty),
    }
}

/// Converts little-endian scalar initializer bytes produced by `aun-front` into
/// big-endian 68000 byte order according to `ty`.
pub fn to_be_init_bytes(program: &IrProgram, ty: &IrType, le_bytes: &[u8]) -> Vec<u8> {
    let sz = type_size(program, ty) as usize;
    let mut raw = vec![0u8; sz];
    let n = le_bytes.len().min(sz);
    raw[..n].copy_from_slice(&le_bytes[..n]);
    match ty {
        IrType::Int(i) | IrType::Enum { repr: i, .. } | IrType::Fixed { base: i, .. } => {
            match i.byte_size() {
                2 => raw[0..2].reverse(),
                4 => raw[0..4].reverse(),
                _ => {}
            }
            raw
        }
        IrType::Bcd { .. } => {
            if sz == 2 {
                raw[0..2].reverse();
            } else if sz == 4 {
                raw[0..4].reverse();
            }
            raw
        }
        IrType::Array { elem, len } => {
            let esz = type_size(program, elem) as usize;
            if esz == 0 {
                return raw;
            }
            let mut out = Vec::with_capacity(sz);
            for i in 0..(*len as usize) {
                let slice = raw.get(i * esz..(i + 1) * esz).unwrap_or(&[]);
                out.extend_from_slice(&to_be_init_bytes(program, elem, slice));
            }
            out
        }
        _ => raw,
    }
}

fn eval_init_bytes_be(program: &IrProgram, g: &IrGlobal) -> Vec<u8> {
    if g.init.is_empty() {
        return vec![0u8; type_size(program, &g.ty) as usize];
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

pub fn compute_layout(program: &IrProgram, default_code_origin: u32) -> Result<LayoutM68k, String> {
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

    let mut code_origin: u32 = default_code_origin;
    let mut code_end: u32 = 0x003F_FFFF;
    let mut ram_start: u32 = 0x00FF_0000;
    let mut ram_limit: u32 = 0x00FF_F7FF;
    let mut stack_top: u32 = 0x00FF_FFFE;
    let mut stack_budget: u32 = 2048;
    let mut named_spaces: HashMap<String, (u32, u32)> = HashMap::new();

    if let Some(t) = &program.target {
        for sp in &t.spaces {
            named_spaces.insert(sp.name.clone(), (sp.start, sp.end));
            match sp.name.as_str() {
                "Rom" | "PrgRom" | "Code" => {
                    code_origin = sp.start;
                    code_end = sp.end;
                }
                "Ram" | "WorkRam" | "MainRam" | "WRam" => {
                    ram_start = sp.start;
                    ram_limit = sp.end;
                }
                _ => {}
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
        let sz = type_size(program, &g.ty).max(1) as u32;
        // 68000 requires even alignment for 16-bit/32-bit accesses.
        let min_align = if sz >= 2 { 2 } else { 1 };
        let align = (g.align as u32).max(min_align);
        let addr = match g.space.as_deref() {
            Some(sp_name)
                if sp_name != "Ram"
                    && sp_name != "WorkRam"
                    && sp_name != "MainRam"
                    && sp_name != "WRam" =>
            {
                if let Some(&(s, e)) = named_spaces.get(sp_name) {
                    let cur = named_cursors.entry(sp_name.to_string()).or_insert(s);
                    let a = align_up(*cur, align);
                    if a + sz > e + 1 {
                        return Err(format!(
                            "global `{}` ({sz}B) overflows space `{sp_name}` (0x{s:06X}..0x{e:06X})",
                            g.name
                        ));
                    }
                    *cur = a + sz;
                    a
                } else {
                    let a = align_up(ram_cur, align);
                    if a + sz > ram_limit + 1 {
                        return Err(format!(
                            "global `{}` ({sz}B) overflows Ram (0x{ram_start:06X}..0x{ram_limit:06X})",
                            g.name
                        ));
                    }
                    ram_cur = a + sz;
                    a
                }
            }
            _ => {
                let a = align_up(ram_cur, align);
                if a + sz > ram_limit + 1 {
                    return Err(format!(
                        "global `{}` ({sz}B) overflows Ram (0x{ram_start:06X}..0x{ram_limit:06X})",
                        g.name
                    ));
                }
                ram_cur = a + sz;
                a
            }
        };
        global_locs.insert(idx, GlobalLoc::Ram(addr));
        let init = eval_init_bytes_be(program, g);
        if !is_zero_bytes(&init) {
            ram_inits.push(RamInit { addr, bytes: init });
        }
    }

    // Discover main, IRQ level handlers, and call graph.
    let mut irq_levels: [Option<usize>; 7] = [None; 7];
    let mut main_fn = None;
    for (idx, f) in program.functions.iter().enumerate() {
        if f.name == "main" {
            main_fn = Some(idx);
        }
        if let Some(src) = &f.interrupt_source {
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
            irq_levels[lvl - 1] = Some(idx);
        }
    }

    let mut callees: Vec<Vec<usize>> = vec![Vec::new(); program.functions.len()];
    for (idx, f) in program.functions.iter().enumerate() {
        let mut set = HashSet::new();
        for bb in &f.blocks {
            for inst in &bb.insts {
                if let IrInst::Call { func, .. } = inst {
                    let cid = *func as usize;
                    if cid < program.functions.len() && set.insert(cid) {
                        callees[idx].push(cid);
                    }
                }
            }
        }
    }

    // Compute per-function RAM frame demands (all >= 2B values even-aligned).
    let mut fn_slot_rel: Vec<Vec<u32>> = vec![Vec::new(); program.functions.len()];
    let mut fn_val_rel: Vec<Vec<(ValueId, u16, u32)>> = vec![Vec::new(); program.functions.len()];
    let mut fn_ram_size: Vec<u32> = vec![0; program.functions.len()];

    for (idx, f) in program.functions.iter().enumerate() {
        let mut f_ram = 0u32;
        for slot in &f.locals {
            let sz = type_size(program, &slot.ty).max(1) as u32;
            let align = if sz >= 2 { 2 } else { 1 };
            f_ram = align_up(f_ram, align);
            fn_slot_rel[idx].push(f_ram);
            f_ram += sz;
        }
        let mut seen_vals = HashSet::new();
        for bb in &f.blocks {
            for inst in &bb.insts {
                if let Some((vid, sz)) = inst_dst_and_size(program, inst)
                    && seen_vals.insert(vid)
                {
                    let bsz = sz.max(1) as u32;
                    let align = if bsz >= 2 { 2 } else { 1 };
                    f_ram = align_up(f_ram, align);
                    fn_val_rel[idx].push((vid, sz.max(1), f_ram));
                    f_ram += bsz;
                }
            }
        }
        fn_ram_size[idx] = align_up(f_ram, 2);
    }

    let mut fn_ram_base: Vec<Option<u32>> = vec![None; program.functions.len()];
    let mut ram_peak = align_up(ram_cur, 2);

    #[allow(clippy::too_many_arguments)]
    fn place_tree(
        fn_idx: usize,
        callees: &[Vec<usize>],
        fn_ram_size: &[u32],
        cur_ram: u32,
        ram_limit: u32,
        fn_ram_base: &mut [Option<u32>],
        ram_peak: &mut u32,
        visiting: &mut HashSet<usize>,
    ) -> Result<u32, String> {
        if !visiting.insert(fn_idx) {
            return Err("recursive call detected without #[reentrant] on m68k".to_string());
        }
        let actual_base = align_up(cur_ram, 2);
        let next_ram = actual_base + fn_ram_size[fn_idx];
        if next_ram > ram_limit + 1 {
            return Err(format!(
                "RAM overflow during m68k Uchiguri placement (need 0x{next_ram:06X}, limit 0x{ram_limit:06X})"
            ));
        }
        let eff = fn_ram_base[fn_idx].map_or(actual_base, |p| p.max(actual_base));
        fn_ram_base[fn_idx] = Some(eff);
        if next_ram > *ram_peak {
            *ram_peak = next_ram;
        }
        let mut max_child_stack = 0u32;
        for &child in &callees[fn_idx] {
            let child_stk = place_tree(
                child,
                callees,
                fn_ram_size,
                next_ram,
                ram_limit,
                fn_ram_base,
                ram_peak,
                visiting,
            )?;
            // JSR pushes 4-byte return address on 68000.
            max_child_stack = max_child_stack.max(child_stk + 4);
        }
        visiting.remove(&fn_idx);
        Ok(max_child_stack)
    }

    let mut max_main_stack = 0u32;
    if let Some(m) = main_fn {
        let mut visiting = HashSet::new();
        max_main_stack = 4 + place_tree(
            m,
            &callees,
            &fn_ram_size,
            ram_peak,
            ram_limit,
            &mut fn_ram_base,
            &mut ram_peak,
            &mut visiting,
        )?;
    }

    // Disjoint Uchiguri partitions for IRQ levels 1..=7.
    let mut isr_stack = 0u32;
    for isr_root in irq_levels.into_iter().flatten() {
        let mut visiting = HashSet::new();
        let depth = place_tree(
            isr_root,
            &callees,
            &fn_ram_size,
            ram_peak,
            ram_limit,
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
            let _ = place_tree(
                idx,
                &callees,
                &fn_ram_size,
                ram_peak,
                ram_limit,
                &mut fn_ram_base,
                &mut ram_peak,
                &mut visiting,
            )?;
        }
    }

    let max_stack_bytes = max_main_stack + isr_stack + 16;
    if max_stack_bytes > stack_budget {
        return Err(format!(
            "m68k stack overflow: worst-case {max_stack_bytes} bytes exceeds budget {stack_budget} bytes"
        ));
    }

    let mut slot_addrs = Vec::with_capacity(program.functions.len());
    let mut val_addrs = HashMap::new();
    let mut val_sizes = HashMap::new();
    for idx in 0..program.functions.len() {
        let rb = fn_ram_base[idx].unwrap_or(ram_start);
        slot_addrs.push(fn_slot_rel[idx].iter().map(|&rel| rb + rel).collect());
        for &(vid, sz, rel) in &fn_val_rel[idx] {
            val_addrs.insert((idx as u32, vid), rb + rel);
            val_sizes.insert((idx as u32, vid), sz);
        }
    }

    Ok(LayoutM68k {
        variant,
        code_origin,
        code_end,
        ram_start,
        ram_end: ram_limit,
        ram_used_end: ram_peak,
        stack_top,
        stack_budget,
        max_stack_bytes,
        global_locs,
        rom_inits,
        ram_inits,
        slot_addrs,
        val_addrs,
        val_sizes,
        irq_levels,
    })
}

fn inst_dst_and_size(program: &IrProgram, inst: &IrInst) -> Option<(ValueId, u16)> {
    match inst {
        IrInst::ConstInt { dst, ty, .. }
        | IrInst::BinOp { dst, ty, .. }
        | IrInst::UnOp { dst, ty, .. }
        | IrInst::LoadLocal { dst, ty, .. }
        | IrInst::LoadPtr { dst, ty, .. }
        | IrInst::Phi { dst, ty, .. } => Some((*dst, type_size(program, ty))),
        IrInst::Cast { dst, to_ty, .. } => Some((*dst, type_size(program, to_ty))),
        IrInst::FixedInt { dst, base, .. } => Some((*dst, type_size(program, &IrType::Int(*base)))),
        IrInst::ConstBool { dst, .. }
        | IrInst::StateTag { dst, .. }
        | IrInst::PoolAlloc { dst, .. }
        | IrInst::PortIn { dst, .. }
        | IrInst::PortBitIn { dst, .. }
        | IrInst::QueuePush { dst, .. }
        | IrInst::QueuePop { dst, .. }
        | IrInst::QueueIsEmpty { dst, .. }
        | IrInst::QueueLen { dst, .. }
        | IrInst::BcdCompare { dst, .. }
        | IrInst::BcdChain { dst, .. }
        | IrInst::BcdShiftByte { dst, .. } => Some((*dst, 1)),
        IrInst::BcdChainConst { dst: Some(dst), .. } => Some((*dst, 1)),
        IrInst::BcdByte { dst, .. } => Some((*dst, 2)),
        IrInst::AddrLocal { dst, .. }
        | IrInst::AddrGlobal { dst, .. }
        | IrInst::FieldAddr { dst, .. }
        | IrInst::IndexAddr { dst, .. }
        | IrInst::SlicePtr { dst, .. }
        | IrInst::AddrFn { dst, .. }
        | IrInst::PoolElemAddr { dst, .. } => Some((*dst, 4)),
        IrInst::SliceLen { dst, .. } => Some((*dst, 2)),
        IrInst::MakeSlice { dst, .. } => Some((*dst, 8)),
        IrInst::Call {
            dst: Some(dst),
            func,
            ..
        } => {
            let ret_sz = type_size(program, &program.functions[*func as usize].ret_ty).max(1);
            Some((*dst, ret_sz))
        }
        IrInst::StateDispatch {
            dst: Some(dst),
            machine_id,
            method,
            ..
        } => {
            let m = &program.machines[*machine_id as usize];
            let ret_sz = m
                .states
                .iter()
                .find_map(|s| {
                    s.methods.iter().find_map(|(name, fid)| {
                        if name == method {
                            Some(
                                type_size(program, &program.functions[*fid as usize].ret_ty).max(1),
                            )
                        } else {
                            None
                        }
                    })
                })
                .unwrap_or(1);
            Some((*dst, ret_sz))
        }
        IrInst::ExternCall {
            dst: Some(dst),
            extern_fn,
            ..
        } => {
            let sz = program.externs[*extern_fn as usize]
                .ret
                .as_ref()
                .map_or(1, |(t, _)| type_size(program, t));
            Some((*dst, sz))
        }
        IrInst::CallIndirect {
            dst: Some(dst),
            sig,
            ..
        } => {
            let sz = sig
                .and_then(|sid| program.fn_ptr_sigs.get(sid as usize))
                .and_then(|s| s.ret.as_ref())
                .map_or(4, |(t, _)| type_size(program, t));
            Some((*dst, sz))
        }
        _ => None,
    }
}
