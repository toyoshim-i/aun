//! Unified Zero Page / RAM memory model, call-graph *Uchiguri* layout,
//! and compile-time 256-byte hardware stack depth proof for MOS 6502 / RP2A03.

use aun_ir::{IrGlobal, IrInst, IrProgram, IrType, Mos6502Variant, TargetCpu, ValueId};
use std::collections::{HashMap, HashSet};

/// Compiler-reserved Zero Page scratch addresses (`$00..=$0F`).
pub const ZP_PTR0: u8 = 0x00; // 2 bytes: indirect pointer 0
pub const ZP_PTR1: u8 = 0x02; // 2 bytes: indirect pointer 1
pub const ZP_TMP0: u8 = 0x04; // 4 bytes: ALU/mul/div scratch 0..3
pub const ZP_TMP4: u8 = 0x08; // 4 bytes: ALU/mul/div scratch 4..7
pub const ZP_RET0: u8 = 0x0C; // 4 bytes: return value slots (lo..hi)
pub const ZP_USER_MIN: u8 = 0x10;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GlobalLoc {
    /// Fixed or allocated RAM / Zero Page / MMIO address.
    Ram(u16),
    /// ROM constant table label (`__aun_rom_g<N>`).
    Rom(usize),
}

#[derive(Debug, Clone)]
pub struct RamInit {
    pub addr: u16,
    pub bytes: Vec<u8>,
}

#[derive(Debug, Clone)]
pub struct Layout6502 {
    pub variant: Mos6502Variant,
    pub code_origin: u16,
    pub code_end: u16,
    /// Logical base address of Zero Page (`0x0000` on 6502/RP2A03, `0x2000` on HuC6280).
    pub zp_base: u16,
    pub zp_start: u8,
    pub zp_end: u8,
    pub ram_start: u16,
    pub ram_end: u16,
    pub zp_used_end: u16,
    pub ram_used_end: u16,
    pub stack_budget: u16,
    pub max_stack_bytes: u16,
    pub global_locs: HashMap<usize, GlobalLoc>,
    pub ram_inits: Vec<RamInit>,
    /// Per-function local/param slot RAM addresses: `slot_addrs[fn_idx][slot_idx]`.
    pub slot_addrs: Vec<Vec<u16>>,
    /// Per-function SSA value RAM/ZP addresses: `(fn_idx, value_id) -> addr`.
    pub val_addrs: HashMap<(u32, ValueId), u16>,
    /// Per-function SSA value byte sizes: `(fn_idx, value_id) -> size`.
    pub val_sizes: HashMap<(u32, ValueId), u16>,
    /// Interrupt vector handlers (`NMI`, `IRQ`/`IRQ1`, HuC6280 `IRQ2`, HuC6280 `TIMER`).
    pub nmi_fn: Option<usize>,
    pub irq_fn: Option<usize>,
    pub irq2_fn: Option<usize>,
    pub timer_fn: Option<usize>,
}

pub fn type_size(program: &IrProgram, ty: &IrType) -> u16 {
    program.type_size(ty)
}

fn eval_init_bytes(program: &IrProgram, g: &IrGlobal) -> Vec<u8> {
    if !g.init.is_empty() {
        return g.init.clone();
    }
    let sz = type_size(program, &g.ty) as usize;
    vec![0u8; sz]
}

fn is_zero_bytes(bytes: &[u8]) -> bool {
    bytes.iter().all(|&b| b == 0)
}

fn is_zp_preferred_ty(program: &IrProgram, ty: &IrType) -> bool {
    match ty {
        IrType::Int(_)
        | IrType::Bool
        | IrType::Fixed { .. }
        | IrType::Ref { .. }
        | IrType::Slice { .. }
        | IrType::Handle(_) => type_size(program, ty) <= 4,
        _ => false,
    }
}

pub fn compute_layout(program: &IrProgram, default_code_origin: u16) -> Result<Layout6502, String> {
    let variant = match program.target.as_ref().map(|t| t.resolved_cpu()) {
        Some(Ok(TargetCpu::Mos6502(v))) => v,
        Some(Ok(other)) => {
            return Err(format!(
                "aun-6502 cannot compile target CPU {:?} (expected mos6502)",
                other
            ));
        }
        Some(Err(e)) => return Err(e),
        None => Mos6502Variant::Rp2a03,
    };

    let zp_base: u16 = if variant == Mos6502Variant::HuC6280 {
        0x2000
    } else {
        0x0000
    };
    let mut zp_start: u16 = zp_base + ZP_USER_MIN as u16;
    let mut zp_limit: u16 = zp_base + 0x00FF;
    let mut ram_start: u16 = if variant == Mos6502Variant::HuC6280 {
        0x2200
    } else {
        0x0200
    };
    let mut ram_limit: u16 = if variant == Mos6502Variant::HuC6280 {
        0x3FFF
    } else {
        0x07FF
    };
    let mut code_origin: u16 = default_code_origin;
    let mut code_end: u16 = 0xFFFF;
    let mut stack_budget: u16 = 256;
    let mut named_spaces: HashMap<String, (u16, u16)> = HashMap::new();

    if let Some(t) = &program.target {
        for sp in &t.spaces {
            let (s, e) = (sp.start as u16, sp.end as u16);
            named_spaces.insert(sp.name.clone(), (s, e));
            match sp.name.as_str() {
                "ZeroPage" | "ZP" => {
                    zp_start = s.max(zp_base + ZP_USER_MIN as u16);
                    zp_limit = e.min(zp_base + 0x00FF);
                }
                "Ram" | "WorkRam" | "MainRam" => {
                    ram_start = s;
                    ram_limit = e;
                }
                "PrgRom" | "Rom" | "Code" => {
                    code_origin = s;
                    code_end = e;
                }
                _ => {}
            }
        }
        if let Some(stk) = t.stacks.first() {
            stack_budget = (stk.end as u16)
                .saturating_sub(stk.start as u16)
                .saturating_add(1);
        }
    }

    let mut zp_cur = zp_start;
    let mut ram_cur = ram_start;
    let mut named_cursors: HashMap<String, u16> = named_spaces
        .iter()
        .map(|(k, &(s, _))| (k.clone(), s))
        .collect();

    let mut global_locs = HashMap::new();
    let mut ram_inits = Vec::new();

    // 1. Place globals (fixed MMIO/RAM, ROM tables, ZeroPage, named spaces, general Ram).
    for (idx, g) in program.globals.iter().enumerate() {
        if let Some(fixed) = g.fixed_addr {
            global_locs.insert(idx, GlobalLoc::Ram(fixed as u16));
            continue;
        }
        if g.in_rom {
            global_locs.insert(idx, GlobalLoc::Rom(idx));
            continue;
        }
        let sz = type_size(program, &g.ty).max(1);
        let align = g.align.max(1);
        let addr = match g.space.as_deref() {
            Some("ZeroPage") | Some("ZP") => {
                let a = align_up(zp_cur, align);
                if a + sz > zp_limit + 1 {
                    return Err(format!(
                        "global `{}` ({sz}B) overflows ZeroPage (0x{zp_start:02X}..0x{zp_limit:02X})",
                        g.name
                    ));
                }
                zp_cur = a + sz;
                a
            }
            Some(sp_name) if sp_name != "Ram" && sp_name != "WorkRam" && sp_name != "MainRam" => {
                if let Some(&(s, e)) = named_spaces.get(sp_name) {
                    let cur = named_cursors.entry(sp_name.to_string()).or_insert(s);
                    let a = align_up(*cur, align);
                    if a + sz > e + 1 {
                        return Err(format!(
                            "global `{}` ({sz}B) overflows space `{sp_name}` (0x{s:04X}..0x{e:04X})",
                            g.name
                        ));
                    }
                    *cur = a + sz;
                    a
                } else {
                    let a = align_up(ram_cur, align);
                    if a + sz > ram_limit + 1 {
                        return Err(format!(
                            "global `{}` ({sz}B) overflows Ram (0x{ram_start:04X}..0x{ram_limit:04X})",
                            g.name
                        ));
                    }
                    ram_cur = a + sz;
                    a
                }
            }
            _ => {
                // Auto-clustering: small 1–2B scalars prefer ZeroPage when room exists.
                if sz <= 2 && align == 1 && zp_cur + sz <= zp_limit + 1 {
                    let a = zp_cur;
                    zp_cur += sz;
                    a
                } else {
                    let a = align_up(ram_cur, align);
                    if a + sz > ram_limit + 1 {
                        return Err(format!(
                            "global `{}` ({sz}B) overflows Ram (0x{ram_start:04X}..0x{ram_limit:04X})",
                            g.name
                        ));
                    }
                    ram_cur = a + sz;
                    a
                }
            }
        };
        global_locs.insert(idx, GlobalLoc::Ram(addr));
        let init = eval_init_bytes(program, g);
        if !is_zero_bytes(&init) {
            ram_inits.push(RamInit { addr, bytes: init });
        }
    }

    // 2. Discover call graph, interrupt roots, and stack depth.
    let mut nmi_fn = None;
    let mut irq_fn = None;
    let mut irq2_fn = None;
    let mut timer_fn = None;
    let mut main_fn = None;
    for (idx, f) in program.functions.iter().enumerate() {
        if f.name == "main" {
            main_fn = Some(idx);
        }
        if let Some(src) = &f.interrupt_source {
            let src_up = src.to_ascii_uppercase();
            if src_up.contains("NMI") {
                nmi_fn = Some(idx);
            } else if src_up.contains("TIMER") {
                timer_fn = Some(idx);
            } else if src_up.contains("IRQ2") {
                irq2_fn = Some(idx);
            } else {
                irq_fn = Some(idx);
            }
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

    // Compute per-function frame demands: (zp_bytes, ram_bytes) and per-slot relative offsets.
    #[derive(Clone, Copy)]
    enum SlotRegion {
        Zp(u16),
        Ram(u16),
    }
    let mut fn_slot_rel: Vec<Vec<SlotRegion>> = vec![Vec::new(); program.functions.len()];
    let mut fn_val_rel: Vec<Vec<(ValueId, u16, SlotRegion)>> =
        vec![Vec::new(); program.functions.len()];
    let mut fn_zp_size: Vec<u16> = vec![0; program.functions.len()];
    let mut fn_ram_size: Vec<u16> = vec![0; program.functions.len()];

    for (idx, f) in program.functions.iter().enumerate() {
        let mut f_zp = 0u16;
        let mut f_ram = 0u16;
        let mut rels = Vec::with_capacity(f.locals.len());
        for loc in &f.locals {
            let sz = type_size(program, &loc.ty).max(1);
            let local_sp = program
                .local_spaces
                .get(&(idx as u32, loc.id))
                .map(String::as_str);
            let explicit_zp = matches!(local_sp, Some("ZeroPage") | Some("ZP"));
            let explicit_ram = matches!(local_sp, Some("Ram") | Some("WorkRam"));
            if explicit_zp
                || (!explicit_ram && is_zp_preferred_ty(program, &loc.ty) && f_zp + sz <= 48)
            {
                rels.push(SlotRegion::Zp(f_zp));
                f_zp += sz;
            } else {
                rels.push(SlotRegion::Ram(f_ram));
                f_ram += sz;
            }
        }
        // Allocate SSA value slots inside the function's Uchiguri frame (preferring ZP for
        // small temporaries, spilling cleanly to RAM if the per-function ZP budget is full).
        let mut seen_vals = HashSet::new();
        let mut vrels = Vec::new();
        for bb in &f.blocks {
            for inst in &bb.insts {
                if let Some((vid, sz)) = inst_dst_and_size(program, inst)
                    && seen_vals.insert(vid)
                {
                    let sz = sz.max(1);
                    if sz <= 4 && f_zp + sz <= 64 {
                        vrels.push((vid, sz, SlotRegion::Zp(f_zp)));
                        f_zp += sz;
                    } else {
                        vrels.push((vid, sz, SlotRegion::Ram(f_ram)));
                        f_ram += sz;
                    }
                }
            }
        }
        fn_slot_rel[idx] = rels;
        fn_val_rel[idx] = vrels;
        fn_zp_size[idx] = f_zp;
        fn_ram_size[idx] = f_ram;
    }

    // Call-graph Uchiguri coloring per root tree (main, nmi, irq).
    let mut fn_zp_base: Vec<Option<u16>> = vec![None; program.functions.len()];
    let mut fn_ram_base: Vec<Option<u16>> = vec![None; program.functions.len()];
    let mut zp_peak = zp_cur;
    let mut ram_peak = ram_cur;

    #[allow(clippy::too_many_arguments)]
    fn place_tree(
        fn_idx: usize,
        callees: &[Vec<usize>],
        fn_zp_size: &[u16],
        fn_ram_size: &[u16],
        zp_base: u16,
        ram_base: u16,
        zp_limit: u16,
        ram_limit: u16,
        fn_zp_base: &mut [Option<u16>],
        fn_ram_base: &mut [Option<u16>],
        zp_peak: &mut u16,
        ram_peak: &mut u16,
        visiting: &mut HashSet<usize>,
    ) -> Result<u16, String> {
        if !visiting.insert(fn_idx) {
            return Err("unbounded recursion detected on 6502 target".to_string());
        }
        let my_zp_end = zp_base + fn_zp_size[fn_idx];
        let my_ram_end = ram_base + fn_ram_size[fn_idx];
        // Spill this function's ZP demand to RAM if ZP would overflow.
        let (actual_zp_base, next_zp, actual_ram_base, next_ram) = if my_zp_end <= zp_limit + 1 {
            (zp_base, my_zp_end, ram_base, my_ram_end)
        } else {
            let spilled_ram_end = ram_base + fn_zp_size[fn_idx] + fn_ram_size[fn_idx];
            if spilled_ram_end > ram_limit + 1 {
                return Err(format!(
                    "RAM overflow during Uchiguri frame placement (need 0x{spilled_ram_end:04X}, limit 0x{ram_limit:04X})"
                ));
            }
            (
                ram_base,
                zp_base,
                ram_base + fn_zp_size[fn_idx],
                spilled_ram_end,
            )
        };
        if next_ram > ram_limit + 1 {
            return Err(format!(
                "RAM overflow during Uchiguri frame placement (need 0x{next_ram:04X}, limit 0x{ram_limit:04X})"
            ));
        }

        // Record max base across all call paths to fn_idx so it never overlaps any ancestor.
        let eff_zp = fn_zp_base[fn_idx].map_or(actual_zp_base, |prev| prev.max(actual_zp_base));
        let eff_ram = fn_ram_base[fn_idx].map_or(actual_ram_base, |prev| prev.max(actual_ram_base));
        fn_zp_base[fn_idx] = Some(eff_zp);
        fn_ram_base[fn_idx] = Some(eff_ram);
        if next_zp > *zp_peak {
            *zp_peak = next_zp;
        }
        if next_ram > *ram_peak {
            *ram_peak = next_ram;
        }

        let mut max_child_stack = 0u16;
        for &child in &callees[fn_idx] {
            let child_stk = place_tree(
                child,
                callees,
                fn_zp_size,
                fn_ram_size,
                next_zp,
                next_ram,
                zp_limit,
                ram_limit,
                fn_zp_base,
                fn_ram_base,
                zp_peak,
                ram_peak,
                visiting,
            )?;
            max_child_stack = max_child_stack.max(child_stk + 2); // 2 bytes for JSR return address
        }
        visiting.remove(&fn_idx);
        Ok(max_child_stack)
    }

    let mut max_main_stack = 0u16;
    if let Some(m) = main_fn {
        let mut visiting = HashSet::new();
        max_main_stack = 2 + place_tree(
            m,
            &callees,
            &fn_zp_size,
            &fn_ram_size,
            zp_cur,
            ram_cur,
            zp_limit,
            ram_limit,
            &mut fn_zp_base,
            &mut fn_ram_base,
            &mut zp_peak,
            &mut ram_peak,
            &mut visiting,
        )?;
    }

    // Disjoint Uchiguri partitions for NMI / IRQ / IRQ2 / TIMER trees.
    let mut isr_stack = 0u16;
    for isr_root in [nmi_fn, irq_fn, irq2_fn, timer_fn].into_iter().flatten() {
        let isr_zp_start = zp_peak;
        let isr_ram_start = ram_peak;
        let mut visiting = HashSet::new();
        let depth = place_tree(
            isr_root,
            &callees,
            &fn_zp_size,
            &fn_ram_size,
            isr_zp_start,
            isr_ram_start,
            zp_limit,
            ram_limit,
            &mut fn_zp_base,
            &mut fn_ram_base,
            &mut zp_peak,
            &mut ram_peak,
            &mut visiting,
        )?;
        // Hardware pushes PC (2) + P (1) + ISR saves A/X/Y (3) + ZP scratch (16) = 22 bytes.
        isr_stack += 22 + depth;
    }

    // Place any unreached public/test functions.
    for idx in 0..program.functions.len() {
        if fn_zp_base[idx].is_none() {
            let mut visiting = HashSet::new();
            let _ = place_tree(
                idx,
                &callees,
                &fn_zp_size,
                &fn_ram_size,
                zp_peak,
                ram_peak,
                zp_limit,
                ram_limit,
                &mut fn_zp_base,
                &mut fn_ram_base,
                &mut zp_peak,
                &mut ram_peak,
                &mut visiting,
            )?;
        }
    }

    let max_stack_bytes = max_main_stack + isr_stack + 4; // +4 bytes for runtime helper calls
    if max_stack_bytes > stack_budget {
        return Err(format!(
            "6502 hardware stack overflow: worst-case {max_stack_bytes} bytes exceeds stack budget {stack_budget} bytes"
        ));
    }

    let mut slot_addrs = Vec::with_capacity(program.functions.len());
    let mut val_addrs = HashMap::new();
    let mut val_sizes = HashMap::new();
    for idx in 0..program.functions.len() {
        let zb = fn_zp_base[idx].unwrap_or(zp_start);
        let rb = fn_ram_base[idx].unwrap_or(ram_start);
        let mut addrs = Vec::with_capacity(fn_slot_rel[idx].len());
        for rel in &fn_slot_rel[idx] {
            match *rel {
                SlotRegion::Zp(off) => addrs.push(zb + off),
                SlotRegion::Ram(off) => addrs.push(rb + off),
            }
        }
        slot_addrs.push(addrs);
        for &(vid, sz, rel) in &fn_val_rel[idx] {
            let a = match rel {
                SlotRegion::Zp(off) => zb + off,
                SlotRegion::Ram(off) => rb + off,
            };
            val_addrs.insert((idx as u32, vid), a);
            val_sizes.insert((idx as u32, vid), sz);
        }
    }

    Ok(Layout6502 {
        variant,
        code_origin,
        code_end,
        zp_base,
        zp_start: (zp_start - zp_base) as u8,
        zp_end: (zp_limit - zp_base) as u8,
        ram_start,
        ram_end: ram_limit,
        zp_used_end: zp_peak.saturating_sub(zp_base),
        ram_used_end: ram_peak,
        stack_budget,
        max_stack_bytes,
        global_locs,
        ram_inits,
        slot_addrs,
        val_addrs,
        val_sizes,
        nmi_fn,
        irq_fn,
        irq2_fn,
        timer_fn,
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
        | IrInst::SliceLen { dst, .. }
        | IrInst::AddrFn { dst, .. }
        | IrInst::PoolElemAddr { dst, .. } => Some((*dst, 2)),
        IrInst::MakeSlice { dst, .. } => Some((*dst, 4)),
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
                .map_or(2, |(t, _)| type_size(program, t));
            Some((*dst, sz))
        }
        _ => None,
    }
}

fn align_up(addr: u16, align: u16) -> u16 {
    if align <= 1 {
        return addr;
    }
    let rem = addr % align;
    if rem == 0 { addr } else { addr + (align - rem) }
}
