//! Unified Direct Page (`$00..=$EF`) / ARAM memory model, call-graph *Uchiguri* layout,
//! and compile-time 256-byte hardware stack depth proof for Sony SPC700.

use aun_ir::{IrGlobal, IrInst, IrProgram, IrType, Spc700Variant, TargetCpu, ValueId};
use std::collections::{HashMap, HashSet};

/// Compiler-reserved Direct Page scratch (`$00..=$0F`; `$F0..=$FF` are S-SMP MMIO registers).
pub const DP_PTR0: u8 = 0x00; // 2B indirect pointer 0
pub const DP_PTR1: u8 = 0x02; // 2B indirect pointer 1
pub const DP_TMP0: u8 = 0x04; // 4B ALU scratch 0..3
pub const DP_TMP4: u8 = 0x08; // 4B ALU scratch 4..7
pub const DP_RET0: u8 = 0x0C; // 4B return slots
pub const DP_USER_MIN: u8 = 0x10;
pub const DP_USER_MAX: u8 = 0xEF; // $F0..=$FF are hardware S-SMP registers!

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GlobalLoc {
    Ram(u16),
    Rom(usize),
}

#[derive(Debug, Clone)]
pub struct RamInit {
    pub addr: u16,
    pub bytes: Vec<u8>,
}

#[derive(Debug, Clone)]
pub struct LayoutSpc700 {
    pub variant: Spc700Variant,
    pub code_origin: u16,
    pub code_end: u16,
    pub dp_start: u8,
    pub dp_end: u8,
    pub ram_start: u16,
    pub ram_end: u16,
    pub dp_used_end: u16,
    pub ram_used_end: u16,
    pub stack_budget: u16,
    pub max_stack_bytes: u16,
    pub global_locs: HashMap<usize, GlobalLoc>,
    pub ram_inits: Vec<RamInit>,
    pub slot_addrs: Vec<Vec<u16>>,
    pub val_addrs: HashMap<(u32, ValueId), u16>,
    pub val_sizes: HashMap<(u32, ValueId), u16>,
}

pub fn type_size(program: &IrProgram, ty: &IrType) -> u16 {
    program.type_size(ty)
}

fn eval_init_bytes(program: &IrProgram, g: &IrGlobal) -> Vec<u8> {
    if !g.init.is_empty() {
        return g.init.clone();
    }
    vec![0u8; type_size(program, &g.ty) as usize]
}

fn is_zero_bytes(bytes: &[u8]) -> bool {
    bytes.iter().all(|&b| b == 0)
}

fn is_dp_preferred_ty(program: &IrProgram, ty: &IrType) -> bool {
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

pub fn compute_layout(
    program: &IrProgram,
    default_code_origin: u16,
) -> Result<LayoutSpc700, String> {
    let variant = match program.target.as_ref().map(|t| t.resolved_cpu()) {
        Some(Ok(TargetCpu::Spc700(v))) => v,
        Some(Ok(other)) => {
            return Err(format!(
                "aun-spc700 cannot compile target CPU {:?} (expected spc700)",
                other
            ));
        }
        Some(Err(e)) => return Err(e),
        None => Spc700Variant::Spc700,
    };

    let mut dp_start: u16 = DP_USER_MIN as u16;
    let mut dp_limit: u16 = DP_USER_MAX as u16;
    let mut code_origin: u16 = default_code_origin;
    let mut code_end: u16 = 0xFFBF;
    let mut ram_start: u16 = 0x4000;
    let mut ram_limit: u16 = 0xFFBF;
    let mut stack_budget: u16 = 256;
    let mut named_spaces: HashMap<String, (u16, u16)> = HashMap::new();

    if let Some(t) = &program.target {
        for sp in &t.spaces {
            let (s, e) = (sp.start as u16, sp.end as u16);
            named_spaces.insert(sp.name.clone(), (s, e));
            match sp.name.as_str() {
                "DirectPage" | "ZeroPage" | "DP" | "ZP" => {
                    dp_start = s.max(DP_USER_MIN as u16);
                    dp_limit = e.min(DP_USER_MAX as u16);
                }
                "Code" | "CodeRam" => {
                    code_origin = s;
                    code_end = e;
                }
                "ARam" | "Ram" | "WorkRam" | "DataRam" => {
                    ram_start = s;
                    ram_limit = e;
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

    let mut dp_cur = dp_start;
    let mut ram_cur = ram_start;
    let mut named_cursors: HashMap<String, u16> = named_spaces
        .iter()
        .map(|(k, &(s, _))| (k.clone(), s))
        .collect();

    let mut global_locs = HashMap::new();
    let mut ram_inits = Vec::new();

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
            Some("DirectPage") | Some("ZeroPage") | Some("DP") | Some("ZP") => {
                let a = align_up(dp_cur, align);
                if a + sz > dp_limit + 1 {
                    return Err(format!(
                        "global `{}` ({sz}B) overflows DirectPage (0x{dp_start:02X}..0x{dp_limit:02X})",
                        g.name
                    ));
                }
                dp_cur = a + sz;
                a
            }
            Some(sp_name) if !matches!(sp_name, "ARam" | "Ram" | "WorkRam" | "DataRam") => {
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
                        return Err(format!("global `{}` ({sz}B) overflows ARAM", g.name));
                    }
                    ram_cur = a + sz;
                    a
                }
            }
            _ => {
                if sz <= 2 && align == 1 && dp_cur + sz <= dp_limit + 1 {
                    let a = dp_cur;
                    dp_cur += sz;
                    a
                } else {
                    let a = align_up(ram_cur, align);
                    if a + sz > ram_limit + 1 {
                        return Err(format!("global `{}` ({sz}B) overflows ARAM", g.name));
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

    let main_fn = program.functions.iter().position(|f| f.name == "main");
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

    #[derive(Clone, Copy)]
    enum SlotRegion {
        Dp(u16),
        Ram(u16),
    }
    let mut fn_slot_rel: Vec<Vec<SlotRegion>> = vec![Vec::new(); program.functions.len()];
    let mut fn_val_rel: Vec<Vec<(ValueId, u16, SlotRegion)>> =
        vec![Vec::new(); program.functions.len()];
    let mut fn_dp_size: Vec<u16> = vec![0; program.functions.len()];
    let mut fn_ram_size: Vec<u16> = vec![0; program.functions.len()];

    for (idx, f) in program.functions.iter().enumerate() {
        let mut f_dp = 0u16;
        let mut f_ram = 0u16;
        let mut rels = Vec::with_capacity(f.locals.len());
        for loc in &f.locals {
            let sz = type_size(program, &loc.ty).max(1);
            let local_sp = program
                .local_spaces
                .get(&(idx as u32, loc.id))
                .map(String::as_str);
            let explicit_dp = matches!(
                local_sp,
                Some("DirectPage") | Some("ZeroPage") | Some("DP") | Some("ZP")
            );
            let explicit_ram = matches!(local_sp, Some("ARam") | Some("Ram") | Some("WorkRam"));
            if explicit_dp
                || (!explicit_ram && is_dp_preferred_ty(program, &loc.ty) && f_dp + sz <= 48)
            {
                rels.push(SlotRegion::Dp(f_dp));
                f_dp += sz;
            } else {
                rels.push(SlotRegion::Ram(f_ram));
                f_ram += sz;
            }
        }
        let mut seen_vals = HashSet::new();
        let mut vrels = Vec::new();
        for bb in &f.blocks {
            for inst in &bb.insts {
                if let Some((vid, sz)) = inst_dst_and_size(program, inst)
                    && seen_vals.insert(vid)
                {
                    let sz = sz.max(1);
                    if sz <= 4 && f_dp + sz <= 64 {
                        vrels.push((vid, sz, SlotRegion::Dp(f_dp)));
                        f_dp += sz;
                    } else {
                        vrels.push((vid, sz, SlotRegion::Ram(f_ram)));
                        f_ram += sz;
                    }
                }
            }
        }
        fn_slot_rel[idx] = rels;
        fn_val_rel[idx] = vrels;
        fn_dp_size[idx] = f_dp;
        fn_ram_size[idx] = f_ram;
    }

    let mut fn_dp_base: Vec<Option<u16>> = vec![None; program.functions.len()];
    let mut fn_ram_base: Vec<Option<u16>> = vec![None; program.functions.len()];
    let mut dp_peak = dp_cur;
    let mut ram_peak = ram_cur;

    #[allow(clippy::too_many_arguments)]
    fn place_tree(
        fn_idx: usize,
        callees: &[Vec<usize>],
        fn_dp_size: &[u16],
        fn_ram_size: &[u16],
        dp_base: u16,
        ram_base: u16,
        dp_limit: u16,
        ram_limit: u16,
        fn_dp_base: &mut [Option<u16>],
        fn_ram_base: &mut [Option<u16>],
        dp_peak: &mut u16,
        ram_peak: &mut u16,
        visiting: &mut HashSet<usize>,
    ) -> Result<u16, String> {
        if !visiting.insert(fn_idx) {
            return Err("unbounded recursion detected on SPC700 target".to_string());
        }
        let my_dp_end = dp_base + fn_dp_size[fn_idx];
        let my_ram_end = ram_base + fn_ram_size[fn_idx];
        let (actual_dp_base, next_dp, actual_ram_base, next_ram) = if my_dp_end <= dp_limit + 1 {
            (dp_base, my_dp_end, ram_base, my_ram_end)
        } else {
            let spilled_ram_end = ram_base + fn_dp_size[fn_idx] + fn_ram_size[fn_idx];
            if spilled_ram_end > ram_limit + 1 {
                return Err(format!(
                    "ARAM overflow during Uchiguri frame placement (need 0x{spilled_ram_end:04X}, limit 0x{ram_limit:04X})"
                ));
            }
            (
                ram_base,
                dp_base,
                ram_base + fn_dp_size[fn_idx],
                spilled_ram_end,
            )
        };
        if next_ram > ram_limit + 1 {
            return Err(format!(
                "ARAM overflow during Uchiguri frame placement (need 0x{next_ram:04X}, limit 0x{ram_limit:04X})"
            ));
        }

        let eff_dp = fn_dp_base[fn_idx].map_or(actual_dp_base, |prev| prev.max(actual_dp_base));
        let eff_ram = fn_ram_base[fn_idx].map_or(actual_ram_base, |prev| prev.max(actual_ram_base));
        fn_dp_base[fn_idx] = Some(eff_dp);
        fn_ram_base[fn_idx] = Some(eff_ram);
        if next_dp > *dp_peak {
            *dp_peak = next_dp;
        }
        if next_ram > *ram_peak {
            *ram_peak = next_ram;
        }

        let mut max_child_stack = 0u16;
        for &child in &callees[fn_idx] {
            let child_stk = place_tree(
                child,
                callees,
                fn_dp_size,
                fn_ram_size,
                next_dp,
                next_ram,
                dp_limit,
                ram_limit,
                fn_dp_base,
                fn_ram_base,
                dp_peak,
                ram_peak,
                visiting,
            )?;
            max_child_stack = max_child_stack.max(child_stk + 2);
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
            &fn_dp_size,
            &fn_ram_size,
            dp_cur,
            ram_cur,
            dp_limit,
            ram_limit,
            &mut fn_dp_base,
            &mut fn_ram_base,
            &mut dp_peak,
            &mut ram_peak,
            &mut visiting,
        )?;
    }
    for idx in 0..program.functions.len() {
        if fn_dp_base[idx].is_none() {
            let mut visiting = HashSet::new();
            let _ = place_tree(
                idx,
                &callees,
                &fn_dp_size,
                &fn_ram_size,
                dp_peak,
                ram_peak,
                dp_limit,
                ram_limit,
                &mut fn_dp_base,
                &mut fn_ram_base,
                &mut dp_peak,
                &mut ram_peak,
                &mut visiting,
            )?;
        }
    }

    let max_stack_bytes = max_main_stack + 4;
    if max_stack_bytes > stack_budget {
        return Err(format!(
            "SPC700 hardware stack overflow: worst-case {max_stack_bytes} bytes exceeds stack budget {stack_budget} bytes"
        ));
    }

    let mut slot_addrs = Vec::with_capacity(program.functions.len());
    let mut val_addrs = HashMap::new();
    let mut val_sizes = HashMap::new();
    for idx in 0..program.functions.len() {
        let db = fn_dp_base[idx].unwrap_or(dp_start);
        let rb = fn_ram_base[idx].unwrap_or(ram_start);
        let mut addrs = Vec::with_capacity(fn_slot_rel[idx].len());
        for rel in &fn_slot_rel[idx] {
            match *rel {
                SlotRegion::Dp(off) => addrs.push(db + off),
                SlotRegion::Ram(off) => addrs.push(rb + off),
            }
        }
        slot_addrs.push(addrs);
        for &(vid, sz, rel) in &fn_val_rel[idx] {
            let a = match rel {
                SlotRegion::Dp(off) => db + off,
                SlotRegion::Ram(off) => rb + off,
            };
            val_addrs.insert((idx as u32, vid), a);
            val_sizes.insert((idx as u32, vid), sz);
        }
    }

    Ok(LayoutSpc700 {
        variant,
        code_origin,
        code_end,
        dp_start: dp_start as u8,
        dp_end: dp_limit as u8,
        ram_start,
        ram_end: ram_limit,
        dp_used_end: dp_peak,
        ram_used_end: ram_peak,
        stack_budget,
        max_stack_bytes,
        global_locs,
        ram_inits,
        slot_addrs,
        val_addrs,
        val_sizes,
    })
}

fn align_up(addr: u16, align: u16) -> u16 {
    if align <= 1 {
        return addr;
    }
    let rem = addr % align;
    if rem == 0 { addr } else { addr + (align - rem) }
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
        } => Some((
            *dst,
            type_size(program, &program.functions[*func as usize].ret_ty).max(1),
        )),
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
        _ => None,
    }
}
