//! Tiny-model (`CS = DS = SS`) *Uchiguri* static RAM layout, static stack depth proof,
//! and whole-program far-segment (`ES`) pointer inference for Intel 8086 (`i8086`).

use aun_ir::{I8086Variant, IrGlobal, IrInst, IrProgram, IrType, TargetCpu, ValueId};
use std::collections::{HashMap, HashSet};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GlobalLoc {
    /// Near 16-bit offset inside `DS` (`0x0000..=0xFFFF`).
    NearRam(u16),
    /// Far 20-bit physical address (`seg:off`, accessed automatically via `ES` override).
    FarSeg { seg: u16, off: u16 },
    /// Constant table label (`__aun_rom_g<N>`) in `CS = DS`.
    Rom(usize),
}

#[derive(Debug, Clone)]
pub struct RamInit {
    pub addr: u16,
    pub bytes: Vec<u8>,
}

#[derive(Debug, Clone)]
pub struct LayoutI8086 {
    pub variant: I8086Variant,
    pub code_origin: u16,
    pub code_end: u16,
    pub ram_start: u16,
    pub ram_end: u16,
    pub ram_used_end: u16,
    pub stack_budget: u16,
    pub max_stack_bytes: u16,
    pub global_locs: HashMap<usize, GlobalLoc>,
    pub ram_inits: Vec<RamInit>,
    /// Per-function local/param slot offsets in `DS`: `slot_addrs[fn_idx][slot_idx]`.
    pub slot_addrs: Vec<Vec<u16>>,
    /// Per-function SSA value offsets in `DS`: `(fn_idx, value_id) -> offset`.
    pub val_addrs: HashMap<(u32, ValueId), u16>,
    /// Per-function SSA value byte sizes: `(fn_idx, value_id) -> size`.
    pub val_sizes: HashMap<(u32, ValueId), u16>,
    /// Whole-program inferred far segment (`Some(seg)`) for pointer SSA values targeting `fixed_addr >= 0x10000`.
    pub val_segs: HashMap<(u32, ValueId), u16>,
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

fn align_up(addr: u16, align: u16) -> u16 {
    if align <= 1 {
        return addr;
    }
    let rem = addr % align;
    if rem == 0 { addr } else { addr + (align - rem) }
}

pub fn compute_layout(
    program: &IrProgram,
    default_code_origin: u16,
) -> Result<LayoutI8086, String> {
    let variant = match program.target.as_ref().map(|t| t.resolved_cpu()) {
        Some(Ok(TargetCpu::I8086(v))) => v,
        Some(Ok(other)) => {
            return Err(format!(
                "aun-i8086 cannot compile target CPU {:?} (expected i8086)",
                other
            ));
        }
        Some(Err(e)) => return Err(e),
        None => I8086Variant::I8086,
    };

    let mut code_origin: u16 = default_code_origin;
    let mut code_end: u16 = 0x7FFF;
    let mut ram_start: u16 = 0x8000;
    let mut ram_limit: u16 = 0xEFFF;
    let mut stack_budget: u16 = 4096;
    let mut named_spaces: HashMap<String, (u32, u32)> = HashMap::new();

    if let Some(t) = &program.target {
        for sp in &t.spaces {
            named_spaces.insert(sp.name.clone(), (sp.start, sp.end));
            match sp.name.as_str() {
                "Code" | "Rom" | "PrgRom" => {
                    code_origin = sp.start as u16;
                    code_end = sp.end as u16;
                }
                "Ram" | "WorkRam" | "MainRam" | "Data" => {
                    ram_start = sp.start as u16;
                    ram_limit = sp.end as u16;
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

    let mut ram_cur = ram_start;
    let mut global_locs = HashMap::new();
    let mut ram_inits = Vec::new();

    for (idx, g) in program.globals.iter().enumerate() {
        if let Some(fixed) = g.fixed_addr {
            if fixed >= 0x10000 {
                // Convert 20-bit physical address into paragraph-aligned `seg:off` (off in 0..=15).
                let seg = ((fixed >> 4) & 0xFFFF) as u16;
                let off = (fixed & 0x0F) as u16;
                global_locs.insert(idx, GlobalLoc::FarSeg { seg, off });
            } else {
                let addr = fixed as u16;
                let sz = type_size(program, &g.ty).max(1);
                if addr >= ram_start && addr <= ram_limit {
                    ram_cur = ram_cur.max(addr.saturating_add(sz));
                }
                global_locs.insert(idx, GlobalLoc::NearRam(addr));
            }
            continue;
        }
        if g.in_rom {
            global_locs.insert(idx, GlobalLoc::Rom(idx));
            continue;
        }
        let sz = type_size(program, &g.ty).max(1);
        let align = g.align.max(1);
        let addr = align_up(ram_cur, align);
        if (addr as u32) + (sz as u32) > (ram_limit as u32) + 1 {
            return Err(format!(
                "global `{}` ({sz}B) overflows i8086 Ram (0x{ram_start:04X}..0x{ram_limit:04X})",
                g.name
            ));
        }
        ram_cur = addr + sz;
        global_locs.insert(idx, GlobalLoc::NearRam(addr));
        let init = eval_init_bytes(program, g);
        if !is_zero_bytes(&init) {
            ram_inits.push(RamInit { addr, bytes: init });
        }
    }

    // Call graph (including StateDispatch targets).
    let mut main_fn = None;
    let mut callees: Vec<Vec<usize>> = vec![Vec::new(); program.functions.len()];
    for (idx, f) in program.functions.iter().enumerate() {
        if f.name == "main" {
            main_fn = Some(idx);
        }
        let mut set = HashSet::new();
        for bb in &f.blocks {
            for inst in &bb.insts {
                match inst {
                    IrInst::Call { func, .. } => {
                        let cid = *func as usize;
                        if cid < program.functions.len() && set.insert(cid) {
                            callees[idx].push(cid);
                        }
                    }
                    IrInst::StateDispatch {
                        machine_id, method, ..
                    } => {
                        if let Some(m) = program.machines.get(*machine_id as usize) {
                            for st in &m.states {
                                if let Some(&cid) = st.methods.get(method)
                                    && set.insert(cid as usize)
                                {
                                    callees[idx].push(cid as usize);
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    // Compute per-function RAM frame demands.
    let mut fn_slot_rel: Vec<Vec<u16>> = vec![Vec::new(); program.functions.len()];
    let mut fn_val_rel: Vec<Vec<(ValueId, u16, u16)>> = vec![Vec::new(); program.functions.len()];
    let mut fn_ram_size: Vec<u16> = vec![0; program.functions.len()];

    for (idx, f) in program.functions.iter().enumerate() {
        let mut f_ram = 0u16;
        for slot in &f.locals {
            let sz = type_size(program, &slot.ty).max(1);
            fn_slot_rel[idx].push(f_ram);
            f_ram = f_ram.saturating_add(sz);
        }
        let mut seen = HashSet::new();
        for bb in &f.blocks {
            for inst in &bb.insts {
                if let Some((vid, sz)) = inst_dst_and_size(program, inst)
                    && seen.insert(vid)
                {
                    let bsz = sz.max(1);
                    fn_val_rel[idx].push((vid, bsz, f_ram));
                    f_ram = f_ram.saturating_add(bsz);
                }
            }
        }
        fn_ram_size[idx] = f_ram;
    }

    let mut fn_ram_base: Vec<Option<u16>> = vec![None; program.functions.len()];
    let mut ram_peak = ram_cur;

    #[allow(clippy::too_many_arguments)]
    fn place_tree(
        fn_idx: usize,
        callees: &[Vec<usize>],
        fn_ram_size: &[u16],
        cur_ram: u16,
        ram_limit: u16,
        fn_ram_base: &mut [Option<u16>],
        ram_peak: &mut u16,
        visiting: &mut HashSet<usize>,
    ) -> Result<u16, String> {
        if !visiting.insert(fn_idx) {
            return Err("recursive call detected without #[reentrant] on i8086".to_string());
        }
        let next_ram = (cur_ram as u32) + (fn_ram_size[fn_idx] as u32);
        if next_ram > (ram_limit as u32) + 1 {
            return Err(format!(
                "RAM overflow during i8086 Uchiguri placement (need 0x{next_ram:04X}, limit 0x{ram_limit:04X})"
            ));
        }
        let next_ram = next_ram as u16;
        let eff = fn_ram_base[fn_idx].map_or(cur_ram, |p| p.max(cur_ram));
        fn_ram_base[fn_idx] = Some(eff);
        if next_ram > *ram_peak {
            *ram_peak = next_ram;
        }
        let mut max_child_stack = 0u16;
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
            // Near CALL pushes 2-byte IP on 8086.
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
            &fn_ram_size,
            ram_peak,
            ram_limit,
            &mut fn_ram_base,
            &mut ram_peak,
            &mut visiting,
        )?;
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

    let max_stack_bytes = max_main_stack + 16;
    if max_stack_bytes > stack_budget {
        return Err(format!(
            "i8086 stack overflow: worst-case {max_stack_bytes} bytes exceeds budget {stack_budget} bytes"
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

    // Whole-program far-segment inference (`val_segs`): propagates `FarSeg { seg, .. }`
    // from `AddrGlobal` through `FieldAddr`, `IndexAddr`, `Cast`, `Phi`, and `StoreLocal`/`LoadLocal`.
    let mut val_segs: HashMap<(u32, ValueId), u16> = HashMap::new();
    let mut slot_segs: HashMap<(u32, u32), u16> = HashMap::new();
    let mut changed = true;
    while changed {
        changed = false;
        for (fid, f) in program.functions.iter().enumerate() {
            let fid = fid as u32;
            for bb in &f.blocks {
                for inst in &bb.insts {
                    match inst {
                        IrInst::AddrGlobal { dst, global } => {
                            if let Some(GlobalLoc::FarSeg { seg, .. }) =
                                global_locs.get(&(*global as usize))
                                && val_segs.insert((fid, *dst), *seg) != Some(*seg)
                            {
                                changed = true;
                            }
                        }
                        IrInst::FieldAddr { dst, base, .. }
                        | IrInst::IndexAddr { dst, base, .. } => {
                            if let Some(&seg) = val_segs.get(&(fid, *base))
                                && val_segs.insert((fid, *dst), seg) != Some(seg)
                            {
                                changed = true;
                            }
                        }
                        IrInst::Cast { dst, val, .. } => {
                            if let Some(&seg) = val_segs.get(&(fid, *val))
                                && val_segs.insert((fid, *dst), seg) != Some(seg)
                            {
                                changed = true;
                            }
                        }
                        IrInst::Phi { dst, incoming, .. } => {
                            if let Some(&seg) =
                                incoming.iter().find_map(|&(_, v)| val_segs.get(&(fid, v)))
                                && val_segs.insert((fid, *dst), seg) != Some(seg)
                            {
                                changed = true;
                            }
                        }
                        IrInst::StoreLocal { slot, val, .. } => {
                            if let Some(&seg) = val_segs.get(&(fid, *val))
                                && slot_segs.insert((fid, *slot), seg) != Some(seg)
                            {
                                changed = true;
                            }
                        }
                        IrInst::LoadLocal { dst, slot, .. } => {
                            if let Some(&seg) = slot_segs.get(&(fid, *slot))
                                && val_segs.insert((fid, *dst), seg) != Some(seg)
                            {
                                changed = true;
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
    }

    Ok(LayoutI8086 {
        variant,
        code_origin,
        code_end,
        ram_start,
        ram_end: ram_limit,
        ram_used_end: ram_peak,
        stack_budget,
        max_stack_bytes,
        global_locs,
        ram_inits,
        slot_addrs,
        val_addrs,
        val_sizes,
        val_segs,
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
                    s.methods.get(method).map(|&fid| {
                        type_size(program, &program.functions[fid as usize].ret_ty).max(1)
                    })
                })
                .unwrap_or(1);
            Some((*dst, ret_sz))
        }
        IrInst::ExternCall {
            dst: Some(dst),
            extern_fn,
            ..
        } => Some((
            *dst,
            program.externs[*extern_fn as usize]
                .ret
                .as_ref()
                .map_or(1, |(t, _)| type_size(program, t)),
        )),
        IrInst::CallIndirect {
            dst: Some(dst),
            sig,
            ..
        } => Some((
            *dst,
            sig.and_then(|sid| program.fn_ptr_sigs.get(sid as usize))
                .and_then(|s| s.ret.as_ref())
                .map_or(2, |(t, _)| type_size(program, t)),
        )),
        _ => None,
    }
}
