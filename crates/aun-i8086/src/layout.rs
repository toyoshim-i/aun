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
    /// Static `DS` return buffer for functions returning 3 bytes or > 4 bytes (0 if unused).
    pub ret_buf_addr: u16,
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
    program: &aun_ir::pipeline::PreparedIr,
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
            match sp.kind {
                aun_ir::IrAddrSpace::Code => {
                    code_origin = sp.start as u16;
                    code_end = sp.end as u16;
                }
                aun_ir::IrAddrSpace::Ram | aun_ir::IrAddrSpace::Data => {
                    ram_start = sp.start as u16;
                    ram_limit = sp.end as u16;
                }
                _ => match sp.name.as_str() {
                    "Code" | "Rom" | "PrgRom" => {
                        code_origin = sp.start as u16;
                        code_end = sp.end as u16;
                    }
                    "Ram" | "WorkRam" | "MainRam" | "Data" => {
                        ram_start = sp.start as u16;
                        ram_limit = sp.end as u16;
                    }
                    _ => {}
                },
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

    let main_fn = program.functions.iter().position(|f| f.name == "main");
    let callees = aun_ir::call_graph::build_call_graph(program);

    let max_ret_sz = program
        .functions
        .iter()
        .map(|f| type_size(program, &f.ret_ty))
        .max()
        .unwrap_or(0);
    let ret_buf_addr = if max_ret_sz == 3 || max_ret_sz > 4 {
        let end = u32::from(ram_cur) + u32::from(max_ret_sz);
        if end > u32::from(ram_limit) + 1 {
            return Err(format!(
                "RAM overflow allocating {max_ret_sz}-byte i8086 return buffer"
            ));
        }
        let addr = ram_cur;
        ram_cur = end as u16;
        addr
    } else {
        0
    };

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

    let fn_ram_size_u32: Vec<u32> = fn_ram_size.iter().map(|&s| u32::from(s)).collect();
    let mut fn_ram_base_u32: Vec<Option<u32>> = vec![None; program.functions.len()];
    let mut ram_peak_u32 = u32::from(ram_cur);

    let mut max_main_stack = 0u16;
    if let Some(m) = main_fn {
        let mut visiting = HashSet::new();
        let depth = aun_ir::call_graph::place_single_space_tree(
            m,
            &callees,
            &fn_ram_size_u32,
            ram_peak_u32,
            u32::from(ram_limit),
            1,
            2,
            "i8086",
            &mut fn_ram_base_u32,
            &mut ram_peak_u32,
            &mut visiting,
        )?;
        max_main_stack = (2 + depth).min(u32::from(u16::MAX)) as u16;
    }

    for idx in 0..program.functions.len() {
        if fn_ram_base_u32[idx].is_none() {
            let mut visiting = HashSet::new();
            let _ = aun_ir::call_graph::place_single_space_tree(
                idx,
                &callees,
                &fn_ram_size_u32,
                ram_peak_u32,
                u32::from(ram_limit),
                1,
                2,
                "i8086",
                &mut fn_ram_base_u32,
                &mut ram_peak_u32,
                &mut visiting,
            )?;
        }
    }
    let fn_ram_base: Vec<Option<u16>> = fn_ram_base_u32
        .into_iter()
        .map(|o| o.map(|v| v as u16))
        .collect();
    let ram_peak = ram_peak_u32 as u16;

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
    // Monotonic lattice far-segment (`ES`) inference so conflicting segments terminate cleanly
    // and cross-function `Call` arguments/returns propagate their far segment.
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum SegState {
        Seg(u16),
        Conflict,
    }
    let join_seg = |cur: Option<SegState>, incoming: SegState| -> SegState {
        match (cur, incoming) {
            (None, s) => s,
            (Some(SegState::Conflict), _) | (_, SegState::Conflict) => SegState::Conflict,
            (Some(SegState::Seg(a)), SegState::Seg(b)) if a == b => SegState::Seg(a),
            _ => SegState::Conflict,
        }
    };
    let mut val_seg_state: HashMap<(u32, ValueId), SegState> = HashMap::new();
    let mut slot_seg_state: HashMap<(u32, u32), SegState> = HashMap::new();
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
                            {
                                let next = join_seg(
                                    val_seg_state.get(&(fid, *dst)).copied(),
                                    SegState::Seg(*seg),
                                );
                                if val_seg_state.insert((fid, *dst), next) != Some(next) {
                                    changed = true;
                                }
                            }
                        }
                        IrInst::FieldAddr { dst, base, .. }
                        | IrInst::IndexAddr { dst, base, .. }
                        | IrInst::Cast { dst, val: base, .. } => {
                            if let Some(&st) = val_seg_state.get(&(fid, *base)) {
                                let next = join_seg(val_seg_state.get(&(fid, *dst)).copied(), st);
                                if val_seg_state.insert((fid, *dst), next) != Some(next) {
                                    changed = true;
                                }
                            }
                        }
                        IrInst::Phi { dst, incoming, .. } => {
                            for &(_, v) in incoming {
                                if let Some(&st) = val_seg_state.get(&(fid, v)) {
                                    let next =
                                        join_seg(val_seg_state.get(&(fid, *dst)).copied(), st);
                                    if val_seg_state.insert((fid, *dst), next) != Some(next) {
                                        changed = true;
                                    }
                                }
                            }
                        }
                        IrInst::StoreLocal { slot, val, .. } => {
                            if let Some(&st) = val_seg_state.get(&(fid, *val)) {
                                let next = join_seg(slot_seg_state.get(&(fid, *slot)).copied(), st);
                                if slot_seg_state.insert((fid, *slot), next) != Some(next) {
                                    changed = true;
                                }
                            }
                        }
                        IrInst::LoadLocal { dst, slot, .. } => {
                            if let Some(&st) = slot_seg_state.get(&(fid, *slot)) {
                                let next = join_seg(val_seg_state.get(&(fid, *dst)).copied(), st);
                                if val_seg_state.insert((fid, *dst), next) != Some(next) {
                                    changed = true;
                                }
                            }
                        }
                        IrInst::Call {
                            dst, func, args, ..
                        } => {
                            for (ai, &av) in args.iter().enumerate() {
                                if let Some(&st) = val_seg_state.get(&(fid, av)) {
                                    let next = join_seg(
                                        slot_seg_state.get(&(*func, ai as u32)).copied(),
                                        st,
                                    );
                                    if slot_seg_state.insert((*func, ai as u32), next) != Some(next)
                                    {
                                        changed = true;
                                    }
                                }
                            }
                            if let Some(d) = dst {
                                let callee = &program.functions[*func as usize];
                                for cbb in &callee.blocks {
                                    if let aun_ir::Terminator::Return(Some(rv)) = cbb.term
                                        && let Some(&st) = val_seg_state.get(&(*func, rv))
                                    {
                                        let next =
                                            join_seg(val_seg_state.get(&(fid, *d)).copied(), st);
                                        if val_seg_state.insert((fid, *d), next) != Some(next) {
                                            changed = true;
                                        }
                                    }
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
    }
    let mut val_segs: HashMap<(u32, ValueId), u16> = HashMap::new();
    for (k, st) in val_seg_state {
        match st {
            SegState::Seg(seg) => {
                val_segs.insert(k, seg);
            }
            SegState::Conflict => {
                return Err(format!(
                    "conflicting i8086 far segments merged into value v{} in function `{}`",
                    k.1, program.functions[k.0 as usize].name
                ));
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
        ret_buf_addr,
    })
}

fn inst_dst_and_size(program: &IrProgram, inst: &IrInst) -> Option<(ValueId, u16)> {
    program
        .inst_dst_and_size(inst)
        .map(|(d, sz)| (d, sz.max(1)))
}
