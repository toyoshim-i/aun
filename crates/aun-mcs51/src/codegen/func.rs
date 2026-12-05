use super::*;

impl<'a> Codegen<'a> {
    pub(super) fn emit_function(&mut self, func: &IrFunction) -> Result<(), String> {
        let fid = func.id;
        let fname = fn_label(self.program, fid);
        let is_isr = self.program.is_isr_root(func);
        writeln!(self.asm, "\n{fname}:").unwrap();

        if is_isr {
            writeln!(self.asm, "    push psw").unwrap();
            writeln!(self.asm, "    push acc").unwrap();
            writeln!(self.asm, "    push b").unwrap();
            writeln!(self.asm, "    push dpl").unwrap();
            writeln!(self.asm, "    push dph").unwrap();
            if let Some(bank) = func.isr_using {
                let psw_bits = (bank & 0x03) << 3;
                writeln!(self.asm, "    mov psw, #0x{psw_bits:02X}").unwrap();
            } else {
                for r in 0..8u8 {
                    writeln!(self.asm, "    push 0x{r:02X}").unwrap();
                }
            }
        }
        // For `#[reentrant]` functions, buffer the body so we can inspect which frame bytes
        // are actually touched before emitting the save/restore prologue/epilogue (#218).
        let reent_saved_asm = if func.is_reentrant {
            Some(std::mem::take(&mut self.asm))
        } else {
            None
        };

        // Map constants observed per-function for immediate folding and direct Sfr/Bit access.
        let mut const_vals: HashMap<ValueId, i64> = HashMap::new();
        let mut const_global: HashMap<ValueId, u32> = HashMap::new();
        let mut local_ptr_slot: HashMap<ValueId, SlotId> = HashMap::new();
        let mut use_counts: HashMap<ValueId, u32> = HashMap::new();
        let direct_call_loads = crate::layout::collect_direct_call_load_locals(self.program, func);
        for bb in &func.blocks {
            for inst in &bb.insts {
                match inst {
                    IrInst::ConstInt { dst, val, .. } => {
                        const_vals.insert(*dst, *val);
                    }
                    IrInst::ConstBool { dst, val } => {
                        const_vals.insert(*dst, i64::from(*val));
                    }
                    IrInst::AddrGlobal { dst, global } => {
                        const_global.insert(*dst, *global);
                    }
                    IrInst::AddrLocal { dst, slot } => {
                        local_ptr_slot.insert(*dst, *slot);
                    }
                    _ => {}
                }
                inst.for_each_use(|u| {
                    *use_counts.entry(u).or_insert(0) += 1;
                });
            }
            match bb.term {
                Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } => {
                    *use_counts.entry(v).or_insert(0) += 1;
                }
                _ => {}
            }
        }

        // Determine which ConstInt/ConstBool, AddrGlobal/AddrLocal, and constant MakeSlice
        // values actually need to be materialized in RAM (#211, #213, #228).
        let mut const_slices: HashMap<ValueId, (ValueId, ValueId)> = HashMap::new();
        for bb in &func.blocks {
            for inst in &bb.insts {
                if let IrInst::MakeSlice { dst, ptr, len, ty } = inst
                    && self.program.type_size(ty) == 4
                    && (const_global.contains_key(ptr) || local_ptr_slot.contains_key(ptr))
                    && const_vals.contains_key(len)
                {
                    const_slices.insert(*dst, (*ptr, *len));
                }
            }
        }
        let mut const_mem_needed: std::collections::HashSet<ValueId> =
            std::collections::HashSet::new();
        let mut addr_mem_needed: std::collections::HashSet<ValueId> =
            std::collections::HashSet::new();
        let mut slice_mem_needed: std::collections::HashSet<ValueId> =
            std::collections::HashSet::new();
        let mut direct_ptr_vals: std::collections::HashSet<ValueId> =
            std::collections::HashSet::new();
        let mut numeric_addr_vals: std::collections::HashSet<ValueId> =
            std::collections::HashSet::new();
        for (&v, &gid) in &const_global {
            let ga = self.layout.global(gid);
            if ga.rom_label.is_none() {
                numeric_addr_vals.insert(v);
                if matches!(ga.space, PtrSpace::Data | PtrSpace::XData) {
                    direct_ptr_vals.insert(v);
                }
            }
        }
        for &v in local_ptr_slot.keys() {
            direct_ptr_vals.insert(v);
            numeric_addr_vals.insert(v);
        }
        for bb in &func.blocks {
            for inst in &bb.insts {
                match inst {
                    IrInst::PortIn { .. }
                    | IrInst::PortOut { .. }
                    | IrInst::PortBitIn { .. }
                    | IrInst::PortBitOut { .. } => {}
                    IrInst::LoadPtr { addr, .. } => {
                        const_mem_needed.insert(*addr);
                        slice_mem_needed.insert(*addr);
                        if !direct_ptr_vals.contains(addr) {
                            addr_mem_needed.insert(*addr);
                        }
                    }
                    IrInst::FieldAddr { base, .. } => {
                        const_mem_needed.insert(*base);
                        slice_mem_needed.insert(*base);
                        if !numeric_addr_vals.contains(base) {
                            addr_mem_needed.insert(*base);
                        }
                    }
                    IrInst::IndexAddr { base, index, .. } => {
                        const_mem_needed.insert(*base);
                        const_mem_needed.insert(*index);
                        slice_mem_needed.insert(*base);
                        slice_mem_needed.insert(*index);
                        addr_mem_needed.insert(*index);
                        if !numeric_addr_vals.contains(base) {
                            addr_mem_needed.insert(*base);
                        }
                    }
                    IrInst::StoreLocal { val, .. } => {
                        addr_mem_needed.insert(*val);
                        slice_mem_needed.insert(*val);
                    }
                    IrInst::StorePtr { addr, val, .. } => {
                        let is_direct = direct_ptr_vals.contains(addr);
                        if !is_direct {
                            const_mem_needed.insert(*addr);
                            const_mem_needed.insert(*val);
                            addr_mem_needed.insert(*addr);
                        }
                        addr_mem_needed.insert(*val);
                        slice_mem_needed.insert(*addr);
                        slice_mem_needed.insert(*val);
                    }
                    IrInst::MakeSlice { dst, ptr, len, .. } => {
                        if !const_slices.contains_key(dst) {
                            const_mem_needed.insert(*ptr);
                            const_mem_needed.insert(*len);
                            addr_mem_needed.insert(*ptr);
                            addr_mem_needed.insert(*len);
                            slice_mem_needed.insert(*ptr);
                            slice_mem_needed.insert(*len);
                        }
                    }
                    IrInst::Call {
                        func: cid, args, ..
                    } => {
                        let callee = &self.program.functions[*cid as usize];
                        for (i, &av) in args.iter().enumerate() {
                            let sz = self.program.type_size(&callee.locals[i].ty);
                            let direct_arg = const_vals.contains_key(&av)
                                || (sz == 2
                                    && (const_global.contains_key(&av)
                                        || local_ptr_slot.contains_key(&av)))
                                || (sz == 4 && const_slices.contains_key(&av));
                            if !direct_arg {
                                const_mem_needed.insert(av);
                                addr_mem_needed.insert(av);
                                slice_mem_needed.insert(av);
                            }
                        }
                    }
                    IrInst::BinOp { op, lhs, rhs, .. } => {
                        addr_mem_needed.insert(*lhs);
                        addr_mem_needed.insert(*rhs);
                        slice_mem_needed.insert(*lhs);
                        slice_mem_needed.insert(*rhs);
                        match op {
                            IrBinOp::Lt | IrBinOp::Le | IrBinOp::Gt | IrBinOp::Ge => {}
                            IrBinOp::Eq
                            | IrBinOp::Ne
                            | IrBinOp::Add
                            | IrBinOp::BitAnd
                            | IrBinOp::BitOr
                            | IrBinOp::BitXor => {
                                if const_vals.contains_key(rhs) {
                                    if const_vals.contains_key(lhs) {
                                        const_mem_needed.insert(*lhs);
                                    }
                                } else if !const_vals.contains_key(lhs) {
                                    const_mem_needed.insert(*lhs);
                                    const_mem_needed.insert(*rhs);
                                }
                            }
                            IrBinOp::Sub | IrBinOp::Shl | IrBinOp::Shr => {
                                const_mem_needed.insert(*lhs);
                                if !const_vals.contains_key(rhs) {
                                    const_mem_needed.insert(*rhs);
                                }
                            }
                            _ => {
                                const_mem_needed.insert(*lhs);
                                const_mem_needed.insert(*rhs);
                            }
                        }
                    }
                    _ => {
                        inst.for_each_use(|u| {
                            const_mem_needed.insert(u);
                            addr_mem_needed.insert(u);
                            slice_mem_needed.insert(u);
                        });
                    }
                }
            }
            match bb.term {
                Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } => {
                    const_mem_needed.insert(v);
                    addr_mem_needed.insert(v);
                    slice_mem_needed.insert(v);
                }
                _ => {}
            }
        }
        for (&sdst, &(ptr_v, len_v)) in &const_slices {
            if slice_mem_needed.contains(&sdst) {
                addr_mem_needed.insert(ptr_v);
                const_mem_needed.insert(len_v);
            }
        }

        let is_side_effect = |inst: &IrInst| {
            matches!(
                inst,
                IrInst::StorePtr { .. }
                    | IrInst::Call { .. }
                    | IrInst::ExternCall { .. }
                    | IrInst::CallIndirect { .. }
                    | IrInst::InlineAsm { .. }
                    | IrInst::StateTransition { .. }
                    | IrInst::StateDispatch { .. }
                    | IrInst::MemCopy { .. }
                    | IrInst::MemFill { .. }
                    | IrInst::CriticalEnter
                    | IrInst::CriticalExit
            )
        };

        let cfg = aun_ir::cfg::Cfg::build(func);
        let order = cfg.rpo_indices();
        let bid_to_idx: HashMap<BlockId, usize> = func
            .blocks
            .iter()
            .enumerate()
            .map(|(i, b)| (b.id, i))
            .collect();
        let mut pred_counts: HashMap<BlockId, usize> = HashMap::new();
        for b in &func.blocks {
            for &s in cfg.succs(b.id) {
                *pred_counts.entry(s).or_insert(0) += 1;
            }
        }
        let mut skip_in_other_block: std::collections::HashSet<(BlockId, usize)> =
            std::collections::HashSet::new();

        // Pre-scan CFG for dense u8 match/switch chains (>= 6 arms, span <= 85, density >= 50%)
        // to lower directly into O(1) `jmp @a+dptr` jump tables (#219).
        struct JumpTable {
            cond_idx: usize,
            scrutinee_loc: SlotRegion,
            min_v: u8,
            default_bb: BlockId,
            targets: Vec<BlockId>,
        }
        let mut val_load_slot: HashMap<ValueId, SlotId> = HashMap::new();
        let mut val_store_slot: HashMap<ValueId, SlotId> = HashMap::new();
        for b in &func.blocks {
            for inst in &b.insts {
                match inst {
                    IrInst::LoadLocal { dst, slot, .. } => {
                        val_load_slot.insert(*dst, *slot);
                    }
                    IrInst::StoreLocal { slot, val, .. } => {
                        val_store_slot.insert(*val, *slot);
                    }
                    _ => {}
                }
            }
        }
        let mut jump_table_at: HashMap<BlockId, JumpTable> = HashMap::new();
        let mut skip_blocks: std::collections::HashSet<BlockId> = std::collections::HashSet::new();
        for &bb_idx in order {
            let bb0 = &func.blocks[bb_idx];
            if skip_blocks.contains(&bb0.id) {
                continue;
            }
            let Terminator::Branch {
                cond,
                then_bb,
                else_bb,
            } = bb0.term
            else {
                continue;
            };
            if use_counts.get(&cond).copied().unwrap_or(0) != 1 {
                continue;
            }
            let mut cond_idx = None;
            let mut clean = true;
            for i in (0..bb0.insts.len()).rev() {
                if bb0.insts[i].dst() == Some(cond) {
                    cond_idx = Some(i);
                    break;
                }
                if is_side_effect(&bb0.insts[i]) {
                    clean = false;
                    break;
                }
            }
            let Some(ci0) = cond_idx else { continue };
            if !clean {
                continue;
            }
            let IrInst::BinOp {
                op: op0 @ (IrBinOp::Eq | IrBinOp::Ne),
                lhs: lhs0,
                rhs: rhs0,
                ty: ty0,
                ..
            } = &bb0.insts[ci0]
            else {
                continue;
            };
            if self.program.type_size(ty0) != 1 {
                continue;
            }
            let Some((scrut_val, k0)) = (match (const_vals.get(lhs0), const_vals.get(rhs0)) {
                (None, Some(&c)) if (0..=255).contains(&c) => Some((*lhs0, c as u8)),
                (Some(&c), None) if (0..=255).contains(&c) => Some((*rhs0, c as u8)),
                _ => None,
            }) else {
                continue;
            };
            let scrut_loc = self.val_loc(fid, scrut_val);
            let scrut_clobbered = bb0.insts[ci0 + 1..].iter().any(|inst| {
                inst.dst().is_some_and(|d| {
                    let Some(&dloc) = self.layout.val_locs.get(&(fid, d)) else {
                        return false;
                    };
                    let dsz = self.val_size_or(fid, d, 1);
                    match (scrut_loc, dloc) {
                        (SlotRegion::Data(va), SlotRegion::Data(da))
                        | (SlotRegion::IData(va), SlotRegion::IData(da)) => {
                            (va as u16) >= (da as u16) && (va as u16) < (da as u16) + dsz
                        }
                        (SlotRegion::XData(va), SlotRegion::XData(da)) => va >= da && va < da + dsz,
                        _ => false,
                    }
                })
            });
            if scrut_clobbered {
                continue;
            }
            let scrut_slot = val_load_slot
                .get(&scrut_val)
                .or_else(|| val_store_slot.get(&scrut_val))
                .copied();
            let (arm0, mut cur_next) = if *op0 == IrBinOp::Eq {
                (then_bb, else_bb)
            } else {
                (else_bb, then_bb)
            };
            let mut arms: Vec<(u8, BlockId)> = vec![(k0, arm0)];
            let mut absorbed: Vec<BlockId> = Vec::new();
            let mut visited: std::collections::HashSet<BlockId> = std::collections::HashSet::new();
            visited.insert(bb0.id);

            while pred_counts.get(&cur_next).copied().unwrap_or(0) == 1
                && !visited.contains(&cur_next)
                && let Some(&cidx) = bid_to_idx.get(&cur_next)
            {
                let cbb = &func.blocks[cidx];
                let Terminator::Branch {
                    cond: c_cond,
                    then_bb: c_then,
                    else_bb: c_else,
                } = cbb.term
                else {
                    break;
                };
                if use_counts.get(&c_cond).copied().unwrap_or(0) != 1 {
                    break;
                }
                let mut c_cmp: Option<(IrBinOp, ValueId, ValueId)> = None;
                let mut c_ok = true;
                for inst in &cbb.insts {
                    match inst {
                        IrInst::ConstInt { dst, .. } | IrInst::ConstBool { dst, .. } => {
                            if const_mem_needed.contains(dst)
                                && use_counts.get(dst).copied().unwrap_or(0) > 1
                            {
                                c_ok = false;
                                break;
                            }
                        }
                        IrInst::LoadLocal { dst, slot, .. } => {
                            if scrut_slot != Some(*slot)
                                || use_counts.get(dst).copied().unwrap_or(0) != 1
                            {
                                c_ok = false;
                                break;
                            }
                        }
                        IrInst::BinOp {
                            dst,
                            op: op @ (IrBinOp::Eq | IrBinOp::Ne),
                            lhs,
                            rhs,
                            ty,
                            ..
                        } if *dst == c_cond && self.program.type_size(ty) == 1 => {
                            c_cmp = Some((*op, *lhs, *rhs));
                        }
                        _ => {
                            c_ok = false;
                            break;
                        }
                    }
                }
                let Some((cop, clhs, crhs)) = c_cmp else {
                    break;
                };
                if !c_ok {
                    break;
                }
                let Some((c_scrut, ck)) = (match (const_vals.get(&clhs), const_vals.get(&crhs)) {
                    (None, Some(&c)) if (0..=255).contains(&c) => Some((clhs, c as u8)),
                    (Some(&c), None) if (0..=255).contains(&c) => Some((crhs, c as u8)),
                    _ => None,
                }) else {
                    break;
                };
                let same_scrut = c_scrut == scrut_val
                    || (scrut_slot.is_some() && val_load_slot.get(&c_scrut).copied() == scrut_slot);
                if !same_scrut {
                    break;
                }
                let (c_arm, next_after) = if cop == IrBinOp::Eq {
                    (c_then, c_else)
                } else {
                    (c_else, c_then)
                };
                visited.insert(cur_next);
                absorbed.push(cur_next);
                arms.push((ck, c_arm));
                cur_next = next_after;
            }

            let mut dedup: Vec<(u8, BlockId)> = Vec::new();
            let mut seen_vals = [false; 256];
            for (v, arm) in arms {
                if !seen_vals[v as usize] {
                    seen_vals[v as usize] = true;
                    dedup.push((v, arm));
                }
            }
            if dedup.len() >= 6 {
                let min_v = dedup.iter().map(|&(v, _)| v).min().unwrap();
                let max_v = dedup.iter().map(|&(v, _)| v).max().unwrap();
                let span = (max_v as usize - min_v as usize) + 1;
                if span <= 85 && dedup.len() * 2 >= span {
                    let mut targets = vec![cur_next; span];
                    for (v, arm) in dedup {
                        targets[(v - min_v) as usize] = arm;
                    }
                    for b_id in absorbed {
                        skip_blocks.insert(b_id);
                    }
                    jump_table_at.insert(
                        bb0.id,
                        JumpTable {
                            cond_idx: ci0,
                            scrutinee_loc: scrut_loc,
                            min_v,
                            default_bb: cur_next,
                            targets,
                        },
                    );
                }
            }
        }

        let shared_isr_exit = is_isr
            && order
                .iter()
                .filter(|&&idx| {
                    !skip_blocks.contains(&func.blocks[idx].id)
                        && matches!(func.blocks[idx].term, Terminator::Return(_))
                })
                .count()
                >= 2;

        for (pos, &bb_idx) in order.iter().enumerate() {
            let bb = &func.blocks[bb_idx];
            if skip_blocks.contains(&bb.id) {
                continue;
            }
            let next_bb = order[pos + 1..]
                .iter()
                .find(|&&idx| !skip_blocks.contains(&func.blocks[idx].id))
                .map(|&idx| func.blocks[idx].id);
            writeln!(self.asm, "{fname}_bb{}:", bb.id).unwrap();

            // Pre-scan basic block for 8051-native instruction selection patterns:
            // 1. SFR read-modify-write: `SFR |= imm` / `SFR &= imm` / `SFR ^= imm` -> `orl`/`anl`/`xrl direct, #imm`
            // 2. Bit-space branch condition: `if BIT { ... }` / `if !BIT { ... }` -> `jb`/`jnb bit, label`
            // 3. Countdown loop latch: `i = i - 1; if i != 0` (u8 in Data) -> `djnz direct, label`
            enum DirectRmw {
                BitOp(&'static str, u8, u8),
                AddConst { addr: u8, sz: u16, imm: u16 },
            }
            enum EqBranchRhs {
                Imm(u8),
                Direct(u8),
                IData(u8),
                XData(u16),
            }
            struct EqBranch {
                lhs_loc: SlotRegion,
                rhs: EqBranchRhs,
                eq_bb: BlockId,
                ne_bb: BlockId,
            }
            enum CmpOp {
                Imm(u8),
                Reg(SlotRegion),
            }
            struct U8CmpBranch {
                a: CmpOp,
                b: CmpOp,
                lt_bb: BlockId, // taken when C == 1 (a < b)
                ge_bb: BlockId, // taken when C == 0 (a >= b)
            }
            let mut skip_insts = vec![false; bb.insts.len()];
            let mut direct_rmw_at: HashMap<usize, DirectRmw> = HashMap::new();
            let mut bit_branch: Option<(u8, bool)> = None;
            let mut djnz_branch: Option<(u8, BlockId, BlockId)> = None;
            let mut eq_branch: Option<EqBranch> = None;
            let mut u8_cmp_branch: Option<U8CmpBranch> = None;
            let jt_here = jump_table_at.get(&bb.id);
            if let Some(jt) = jt_here {
                skip_insts[jt.cond_idx] = true;
            }

            // Pattern 1: Direct SFR/Data RMW (`orl`/`anl`/`xrl direct, #imm`,
            // and 1-byte/2-byte Data `inc`/`dec`/`add` constant RMW).
            for i in 0..bb.insts.len() {
                if let IrInst::PortOut {
                    port: out_port,
                    val: store_val,
                } = &bb.insts[i]
                    && let Some(&sfr_raw) = const_vals.get(out_port)
                    && (0x80..=0xFF).contains(&sfr_raw)
                    && use_counts.get(store_val).copied().unwrap_or(0) == 1
                {
                    let direct_addr = sfr_raw as u8;
                    let mut bin_idx = None;
                    let mut clean = true;
                    for j in (0..i).rev() {
                        if bb.insts[j].dst() == Some(*store_val) {
                            bin_idx = Some(j);
                            break;
                        }
                        if is_side_effect(&bb.insts[j]) {
                            clean = false;
                            break;
                        }
                    }
                    if clean
                        && let Some(bj) = bin_idx
                        && let IrInst::BinOp {
                            op: op @ (IrBinOp::BitOr | IrBinOp::BitAnd | IrBinOp::BitXor),
                            lhs,
                            rhs,
                            ..
                        } = &bb.insts[bj]
                    {
                        let imm_and_src = if let Some(&c) = const_vals.get(rhs) {
                            Some((*lhs, c as u8))
                        } else {
                            const_vals.get(lhs).map(|&c| (*rhs, c as u8))
                        };
                        if let Some((src_v, imm8)) = imm_and_src
                            && use_counts.get(&src_v).copied().unwrap_or(0) == 1
                        {
                            let mut in_idx = None;
                            let mut clean2 = true;
                            for k in (0..bj).rev() {
                                if bb.insts[k].dst() == Some(src_v) {
                                    in_idx = Some(k);
                                    break;
                                }
                                if is_side_effect(&bb.insts[k]) {
                                    clean2 = false;
                                    break;
                                }
                            }
                            if clean2
                                && let Some(lk) = in_idx
                                && let IrInst::PortIn { port: in_port, .. } = &bb.insts[lk]
                                && const_vals.get(in_port) == Some(&sfr_raw)
                            {
                                let mnem = match op {
                                    IrBinOp::BitOr => "orl",
                                    IrBinOp::BitAnd => "anl",
                                    IrBinOp::BitXor => "xrl",
                                    _ => unreachable!(),
                                };
                                skip_insts[lk] = true;
                                skip_insts[bj] = true;
                                direct_rmw_at.insert(i, DirectRmw::BitOp(mnem, direct_addr, imm8));
                            }
                        }
                    }
                } else if let IrInst::StorePtr {
                    addr: store_addr,
                    val: store_val,
                    ty,
                    ..
                } = &bb.insts[i]
                    && let sz = self.program.type_size(ty)
                    && (sz == 1 || sz == 2)
                    && let Some(&gid) = const_global.get(store_addr)
                    && let ga = self.layout.global(gid)
                    && ga.space == PtrSpace::Data
                    && use_counts.get(store_val).copied().unwrap_or(0) == 1
                {
                    let direct_addr = ga.addr as u8;
                    let target_space = ga.space;
                    let mut bin_idx = None;
                    let mut clean = true;
                    for j in (0..i).rev() {
                        if bb.insts[j].dst() == Some(*store_val) {
                            bin_idx = Some(j);
                            break;
                        }
                        if is_side_effect(&bb.insts[j]) {
                            clean = false;
                            break;
                        }
                    }
                    if clean
                        && let Some(bj) = bin_idx
                        && let IrInst::BinOp { op, lhs, rhs, .. } = &bb.insts[bj]
                    {
                        let matched_op: Option<(ValueId, DirectRmw)> = match op {
                            IrBinOp::BitOr | IrBinOp::BitAnd | IrBinOp::BitXor if sz == 1 => {
                                let imm_and_src = if let Some(&c) = const_vals.get(rhs) {
                                    Some((*lhs, c as u8))
                                } else {
                                    const_vals.get(lhs).map(|&c| (*rhs, c as u8))
                                };
                                imm_and_src.map(|(src_v, imm8)| {
                                    let mnem = match op {
                                        IrBinOp::BitOr => "orl",
                                        IrBinOp::BitAnd => "anl",
                                        IrBinOp::BitXor => "xrl",
                                        _ => unreachable!(),
                                    };
                                    (src_v, DirectRmw::BitOp(mnem, direct_addr, imm8))
                                })
                            }
                            IrBinOp::Add if target_space == PtrSpace::Data => {
                                let imm_and_src = if let Some(&c) = const_vals.get(rhs) {
                                    Some((*lhs, c as u16))
                                } else {
                                    const_vals.get(lhs).map(|&c| (*rhs, c as u16))
                                };
                                imm_and_src.map(|(src_v, imm)| {
                                    (
                                        src_v,
                                        DirectRmw::AddConst {
                                            addr: direct_addr,
                                            sz,
                                            imm,
                                        },
                                    )
                                })
                            }
                            IrBinOp::Sub if target_space == PtrSpace::Data => {
                                const_vals.get(rhs).map(|&c| {
                                    (
                                        *lhs,
                                        DirectRmw::AddConst {
                                            addr: direct_addr,
                                            sz,
                                            imm: 0u16.wrapping_sub(c as u16),
                                        },
                                    )
                                })
                            }
                            _ => None,
                        };
                        if let Some((src_v, rmw)) = matched_op
                            && use_counts.get(&src_v).copied().unwrap_or(0) == 1
                        {
                            let mut load_idx = None;
                            let mut clean2 = true;
                            for k in (0..bj).rev() {
                                if bb.insts[k].dst() == Some(src_v) {
                                    load_idx = Some(k);
                                    break;
                                }
                                if is_side_effect(&bb.insts[k]) {
                                    clean2 = false;
                                    break;
                                }
                            }
                            if clean2
                                && let Some(lk) = load_idx
                                && let IrInst::LoadPtr {
                                    addr: load_addr, ..
                                } = &bb.insts[lk]
                                && let Some(&lgid) = const_global.get(load_addr)
                                && self.layout.global(lgid).space == target_space
                                && self.layout.global(lgid).addr as u8 == direct_addr
                            {
                                skip_insts[lk] = true;
                                skip_insts[bj] = true;
                                direct_rmw_at.insert(i, rmw);
                            }
                        }
                    }
                }
            }

            // Pattern 2 & 3: Bit-space branch (`jb`/`jnb`) and countdown loop (`djnz`)
            if jt_here.is_none()
                && let Terminator::Branch {
                    cond,
                    then_bb,
                    else_bb,
                } = bb.term
                && use_counts.get(&cond).copied().unwrap_or(0) == 1
            {
                let mut cond_idx = None;
                let mut clean = true;
                for i in (0..bb.insts.len()).rev() {
                    if bb.insts[i].dst() == Some(cond) {
                        cond_idx = Some(i);
                        break;
                    }
                    if is_side_effect(&bb.insts[i]) {
                        clean = false;
                        break;
                    }
                }
                if clean && let Some(ci) = cond_idx {
                    if let IrInst::PortBitIn { port, bit, .. } = &bb.insts[ci]
                        && let Some(&sfr_raw) = const_vals.get(port)
                        && let Some(&bit_idx) = const_vals.get(bit)
                        && (0x80..=0xFF).contains(&sfr_raw)
                        && sfr_raw % 8 == 0
                        && (0..=7).contains(&bit_idx)
                    {
                        skip_insts[ci] = true;
                        bit_branch = Some(((sfr_raw + bit_idx) as u8, false));
                    } else if let IrInst::UnOp {
                        op: IrUnOp::Not,
                        val: inner,
                        ..
                    } = &bb.insts[ci]
                        && use_counts.get(inner).copied().unwrap_or(0) == 1
                    {
                        let mut load_idx = None;
                        let mut clean2 = true;
                        for j in (0..ci).rev() {
                            if bb.insts[j].dst() == Some(*inner) {
                                load_idx = Some(j);
                                break;
                            }
                            if is_side_effect(&bb.insts[j]) {
                                clean2 = false;
                                break;
                            }
                        }
                        if clean2
                            && let Some(lj) = load_idx
                            && let IrInst::PortBitIn { port, bit, .. } = &bb.insts[lj]
                            && let Some(&sfr_raw) = const_vals.get(port)
                            && let Some(&bit_idx) = const_vals.get(bit)
                            && (0x80..=0xFF).contains(&sfr_raw)
                            && sfr_raw % 8 == 0
                            && (0..=7).contains(&bit_idx)
                        {
                            skip_insts[lj] = true;
                            skip_insts[ci] = true;
                            bit_branch = Some(((sfr_raw + bit_idx) as u8, true));
                        }
                    } else if let IrInst::BinOp {
                        op: cmp_op @ (IrBinOp::Ne | IrBinOp::Gt | IrBinOp::Eq),
                        ty: cmp_ty,
                        lhs,
                        rhs,
                        ..
                    } = &bb.insts[ci]
                        && self.program.type_size(cmp_ty) == 1
                        && !is_signed_ty(cmp_ty)
                    {
                        let v2_opt = if const_vals.get(rhs) == Some(&0) {
                            Some(*lhs)
                        } else if matches!(cmp_op, IrBinOp::Ne | IrBinOp::Eq)
                            && const_vals.get(lhs) == Some(&0)
                        {
                            Some(*rhs)
                        } else {
                            None
                        };
                        if let Some(v2) = v2_opt
                            && use_counts.get(&v2).copied().unwrap_or(0) == 2
                        {
                            let (nz_bb, z_bb) = if *cmp_op == IrBinOp::Eq {
                                (else_bb, then_bb)
                            } else {
                                (then_bb, else_bb)
                            };
                            // Find `v2 = Sub(v1, 1)` in this block, and `StoreLocal(slot, v2)` either
                            // in this block or in single-predecessor `nz_bb` (SSA-destructed back-edge).
                            let mut store_in_same: Option<(usize, SlotId)> = None;
                            let mut store_in_nz: Option<(usize, SlotId)> = None;
                            let mut sub_idx = None;
                            for j in (0..ci).rev() {
                                if store_in_same.is_none()
                                    && let IrInst::StoreLocal { slot, val, ty } = &bb.insts[j]
                                    && *val == v2
                                    && self.program.type_size(ty) == 1
                                {
                                    store_in_same = Some((j, *slot));
                                }
                                if bb.insts[j].dst() == Some(v2) {
                                    sub_idx = Some(j);
                                    break;
                                }
                            }
                            if store_in_same.is_none()
                                && pred_counts.get(&nz_bb).copied().unwrap_or(0) == 1
                                && let Some(&nz_idx) = bid_to_idx.get(&nz_bb)
                            {
                                let nz_block = &func.blocks[nz_idx];
                                for (j, ninst) in nz_block.insts.iter().enumerate() {
                                    if let IrInst::StoreLocal { slot, val, ty } = ninst
                                        && *val == v2
                                        && self.program.type_size(ty) == 1
                                    {
                                        store_in_nz = Some((j, *slot));
                                        break;
                                    }
                                }
                            }
                            let target_slot = store_in_same
                                .map(|(_, s)| s)
                                .or_else(|| store_in_nz.map(|(_, s)| s));
                            if let (Some(sbi), Some(slot)) = (sub_idx, target_slot)
                                && let SlotRegion::Data(direct_addr) = self.slot_loc(fid, slot)
                                && let IrInst::BinOp {
                                    op: IrBinOp::Sub,
                                    mode: aun_ir::ArithMode::Wrapping,
                                    lhs: sub_lhs,
                                    rhs: sub_rhs,
                                    ..
                                } = &bb.insts[sbi]
                                && const_vals.get(sub_rhs) == Some(&1)
                            {
                                let mut load_idx = None;
                                for k in (0..sbi).rev() {
                                    if bb.insts[k].dst() == Some(*sub_lhs) {
                                        load_idx = Some(k);
                                        break;
                                    }
                                }
                                if let Some(li) = load_idx
                                    && let IrInst::LoadLocal { slot: lslot, .. } = &bb.insts[li]
                                    && *lslot == slot
                                {
                                    let same_si = store_in_same.map(|(idx, _)| idx);
                                    let slot_clean = ((li + 1)..bb.insts.len()).all(|idx| {
                                        same_si == Some(idx)
                                            || !matches!(
                                                &bb.insts[idx],
                                                IrInst::StoreLocal { slot: s, .. }
                                                    | IrInst::AddrLocal { slot: s, .. }
                                                    if *s == slot
                                            )
                                    });
                                    // Also ensure no LoadLocal of `slot` after `same_si` if stored in same block.
                                    let no_late_load = same_si.is_none_or(|si| {
                                        ((si + 1)..bb.insts.len()).all(|idx| {
                                            !matches!(
                                                &bb.insts[idx],
                                                IrInst::LoadLocal { slot: s, .. } if *s == slot
                                            )
                                        })
                                    });
                                    if slot_clean && no_late_load {
                                        if use_counts.get(sub_lhs).copied().unwrap_or(0) == 1 {
                                            skip_insts[li] = true;
                                        }
                                        skip_insts[sbi] = true;
                                        if let Some(si) = same_si {
                                            skip_insts[si] = true;
                                        } else if let Some((ni, _)) = store_in_nz {
                                            skip_in_other_block.insert((nz_bb, ni));
                                        }
                                        skip_insts[ci] = true;
                                        djnz_branch = Some((direct_addr, nz_bb, z_bb));
                                    }
                                }
                            }
                        }
                    }

                    // Pattern 3b (#214, #224): Fuse 1-byte Eq/Ne and unsigned Lt/Ge/Gt/Le + Branch
                    // directly into `cjne`/`xrl+jz`/`subb+jc/jnc` without bool materialization.
                    if bit_branch.is_none()
                        && djnz_branch.is_none()
                        && let IrInst::BinOp {
                            op:
                                op @ (IrBinOp::Eq
                                | IrBinOp::Ne
                                | IrBinOp::Lt
                                | IrBinOp::Ge
                                | IrBinOp::Gt
                                | IrBinOp::Le),
                            lhs,
                            rhs,
                            ty,
                            ..
                        } = &bb.insts[ci]
                        && self.program.type_size(ty) == 1
                    {
                        let val_clobbered_after = |v: ValueId| -> bool {
                            let Some(&vloc) = self.layout.val_locs.get(&(fid, v)) else {
                                return false;
                            };
                            for (k, &skipped) in skip_insts.iter().enumerate().skip(ci + 1) {
                                if skipped {
                                    continue;
                                }
                                if let Some(d) = bb.insts[k].dst()
                                    && let Some(&dloc) = self.layout.val_locs.get(&(fid, d))
                                {
                                    let dsz = self.val_size_or(fid, d, 1);
                                    match (vloc, dloc) {
                                        (SlotRegion::Data(va), SlotRegion::Data(da))
                                        | (SlotRegion::IData(va), SlotRegion::IData(da)) => {
                                            let a0 = va as u16;
                                            let d0 = da as u16;
                                            if a0 >= d0 && a0 < d0 + dsz {
                                                return true;
                                            }
                                        }
                                        (SlotRegion::XData(va), SlotRegion::XData(da)) => {
                                            if va >= da && va < da + dsz {
                                                return true;
                                            }
                                        }
                                        _ => {}
                                    }
                                }
                            }
                            false
                        };
                        if matches!(op, IrBinOp::Eq | IrBinOp::Ne) {
                            let matched_eq = match (const_vals.get(lhs), const_vals.get(rhs)) {
                                (None, Some(&c)) if !val_clobbered_after(*lhs) => {
                                    Some((self.val_loc(fid, *lhs), EqBranchRhs::Imm(c as u8)))
                                }
                                (Some(&c), None) if !val_clobbered_after(*rhs) => {
                                    Some((self.val_loc(fid, *rhs), EqBranchRhs::Imm(c as u8)))
                                }
                                (None, None)
                                    if !val_clobbered_after(*lhs) && !val_clobbered_after(*rhs) =>
                                {
                                    let lloc = self.val_loc(fid, *lhs);
                                    let rloc = self.val_loc(fid, *rhs);
                                    match (lloc, rloc) {
                                        (_, SlotRegion::Data(da)) => {
                                            Some((lloc, EqBranchRhs::Direct(da)))
                                        }
                                        (SlotRegion::Data(da), _) => {
                                            Some((rloc, EqBranchRhs::Direct(da)))
                                        }
                                        (_, SlotRegion::IData(ia)) => {
                                            Some((lloc, EqBranchRhs::IData(ia)))
                                        }
                                        (SlotRegion::IData(ia), _) => {
                                            Some((rloc, EqBranchRhs::IData(ia)))
                                        }
                                        (_, SlotRegion::XData(xa)) => {
                                            Some((lloc, EqBranchRhs::XData(xa)))
                                        }
                                    }
                                }
                                _ => None,
                            };
                            if let Some((lhs_loc, rhs_op)) = matched_eq {
                                skip_insts[ci] = true;
                                let (eq_bb, ne_bb) = if *op == IrBinOp::Eq {
                                    (then_bb, else_bb)
                                } else {
                                    (else_bb, then_bb)
                                };
                                eq_branch = Some(EqBranch {
                                    lhs_loc,
                                    rhs: rhs_op,
                                    eq_bb,
                                    ne_bb,
                                });
                            }
                        } else if matches!(
                            ty,
                            IrType::Int(IntType::U8)
                                | IrType::Bool
                                | IrType::Enum {
                                    repr: IntType::U8,
                                    ..
                                }
                        ) && !val_clobbered_after(*lhs)
                            && !val_clobbered_after(*rhs)
                        {
                            let op_of = |v: ValueId| -> CmpOp {
                                if let Some(&c) = const_vals.get(&v) {
                                    CmpOp::Imm(c as u8)
                                } else {
                                    CmpOp::Reg(self.val_loc(fid, v))
                                }
                            };
                            let (a, b, lt_bb, ge_bb) = match op {
                                IrBinOp::Lt => (op_of(*lhs), op_of(*rhs), then_bb, else_bb),
                                IrBinOp::Ge => (op_of(*lhs), op_of(*rhs), else_bb, then_bb),
                                IrBinOp::Gt => (op_of(*rhs), op_of(*lhs), then_bb, else_bb),
                                IrBinOp::Le => (op_of(*rhs), op_of(*lhs), else_bb, then_bb),
                                _ => unreachable!(),
                            };
                            skip_insts[ci] = true;
                            u8_cmp_branch = Some(U8CmpBranch { a, b, lt_bb, ge_bb });
                        }
                    }
                }
            }

            // Pattern 4 (#211): Zero-copy SlicePtr (load only 2-byte ptr instead of 4-byte fat
            // pointer) and direct DPTR fusion for 1-byte FieldAddr/IndexAddr/SlicePtr LoadPtr/StorePtr.
            let mut slice_ptr_src: HashMap<usize, (SlotRegion, PtrSpace, Option<SlotRegion>)> =
                HashMap::new();
            let mut direct_ptr_alias: HashMap<ValueId, (usize, SlotRegion, PtrSpace)> =
                HashMap::new();
            for i in 0..bb.insts.len() {
                if skip_insts[i] {
                    continue;
                }
                if let IrInst::SlicePtr { dst, slice, .. } = &bb.insts[i] {
                    let mut aliased = false;
                    if use_counts.get(slice).copied().unwrap_or(0) == 1 {
                        let mut load_idx = None;
                        let mut clean = true;
                        for j in (0..i).rev() {
                            if bb.insts[j].dst() == Some(*slice) {
                                load_idx = Some(j);
                                break;
                            }
                            if is_side_effect(&bb.insts[j])
                                || matches!(bb.insts[j], IrInst::StoreLocal { .. })
                            {
                                clean = false;
                                break;
                            }
                        }
                        if clean
                            && let Some(lj) = load_idx
                            && !skip_insts[lj]
                        {
                            let src_info = match &bb.insts[lj] {
                                IrInst::LoadLocal { slot, .. } => Some((
                                    self.slot_loc(fid, *slot),
                                    self.slot_ptr_space(fid, *slot),
                                    self.layout.slot_ptr_tags.get(&(fid, *slot)).copied(),
                                )),
                                IrInst::LoadPtr { addr, .. } => {
                                    if let Some(&slot) = local_ptr_slot.get(addr) {
                                        Some((
                                            self.slot_loc(fid, slot),
                                            self.slot_ptr_space(fid, slot),
                                            self.layout.slot_ptr_tags.get(&(fid, slot)).copied(),
                                        ))
                                    } else if let Some(&gid) = const_global.get(addr)
                                        && matches!(
                                            self.layout.global(gid).space,
                                            PtrSpace::Data | PtrSpace::XData
                                        )
                                        && self.layout.global(gid).rom_label.is_none()
                                    {
                                        let ga = self.layout.global(gid);
                                        let reg = if ga.space == PtrSpace::Data {
                                            SlotRegion::Data(ga.addr as u8)
                                        } else {
                                            SlotRegion::XData(ga.addr)
                                        };
                                        Some((
                                            reg,
                                            self.val_ptr_space(fid, *slice),
                                            self.layout.val_ptr_tags.get(&(fid, *slice)).copied(),
                                        ))
                                    } else {
                                        None
                                    }
                                }
                                _ => None,
                            };
                            if let Some((s_reg, s_sp, s_tag)) = src_info {
                                skip_insts[lj] = true;
                                slice_ptr_src.insert(i, (s_reg, s_sp, s_tag));
                                if s_tag.is_none() {
                                    direct_ptr_alias.insert(*dst, (i, s_reg, s_sp));
                                }
                                aliased = true;
                            }
                        }
                    }
                    if !aliased {
                        let sloc = self.val_loc(fid, *slice);
                        let st = self.layout.val_ptr_tags.get(&(fid, *slice)).copied();
                        if st.is_none() {
                            direct_ptr_alias
                                .insert(*dst, (i, sloc, self.val_ptr_space(fid, *slice)));
                        }
                    }
                }
            }

            #[derive(Clone)]
            enum DptrAddrSpec {
                ConstAddr(u16),
                ConstBaseIndex {
                    base_addr: u16,
                    idx_reg: SlotRegion,
                    idx_sz: u16,
                    elem_size: u16,
                },
                Field {
                    base_reg: SlotRegion,
                    offset: u16,
                },
                Index {
                    base_reg: SlotRegion,
                    idx_reg: SlotRegion,
                    idx_sz: u16,
                },
                RomTableU8 {
                    lbl: String,
                    idx_imm: Option<u8>,
                    idx_reg: SlotRegion,
                },
            }
            enum FusedDptrOp {
                Load {
                    spec: DptrAddrSpec,
                    sp: PtrSpace,
                    dst: SlotRegion,
                    sz: u16,
                    volatile: bool,
                },
                Store {
                    spec: DptrAddrSpec,
                    val_imm: Option<u64>,
                    val_loc: SlotRegion,
                    sz: u16,
                },
            }
            let resolve_const_addr = |v: ValueId| -> Option<u16> {
                if let Some(&gid) = const_global.get(&v) {
                    let ga = self.layout.global(gid);
                    if ga.rom_label.is_none() {
                        return Some(ga.addr);
                    }
                }
                if let Some(&lslot) = local_ptr_slot.get(&v) {
                    return Some(match self.slot_loc(fid, lslot) {
                        SlotRegion::Data(a) | SlotRegion::IData(a) => a as u16,
                        SlotRegion::XData(a) => a,
                    });
                }
                None
            };
            let mut fused_dptr_at: HashMap<usize, FusedDptrOp> = HashMap::new();
            for i in 0..bb.insts.len() {
                if skip_insts[i] || direct_rmw_at.contains_key(&i) {
                    continue;
                }
                let (is_store, addr_v, ty_ref, dst_v_opt, val_v_opt, is_vol) = match &bb.insts[i] {
                    IrInst::LoadPtr {
                        dst,
                        addr,
                        ty,
                        volatile,
                    } => (false, *addr, ty, Some(*dst), None, *volatile),
                    IrInst::StorePtr { addr, val, ty, .. } => {
                        (true, *addr, ty, None, Some(*val), false)
                    }
                    _ => continue,
                };
                let op_sz = self.program.type_size(ty_ref);
                if !(1..=4).contains(&op_sz) || direct_ptr_vals.contains(&addr_v) {
                    continue;
                }
                if op_sz > 1 {
                    if is_store {
                        let vv = val_v_opt.unwrap();
                        if !const_vals.contains_key(&vv)
                            && matches!(self.val_loc(fid, vv), SlotRegion::XData(_))
                        {
                            continue;
                        }
                    } else if matches!(self.val_loc(fid, dst_v_opt.unwrap()), SlotRegion::XData(_))
                    {
                        continue;
                    }
                }
                let sp = self.val_ptr_space(fid, addr_v);
                if is_store && sp != PtrSpace::XData {
                    continue;
                }
                if !is_store && !matches!(sp, PtrSpace::XData | PtrSpace::Code) {
                    continue;
                }
                if self.layout.val_ptr_tags.contains_key(&(fid, addr_v))
                    || use_counts.get(&addr_v).copied().unwrap_or(0) != 1
                {
                    continue;
                }
                let mut def_idx = None;
                for j in (0..i).rev() {
                    if bb.insts[j].dst() == Some(addr_v) {
                        def_idx = Some(j);
                        break;
                    }
                }
                let Some(dj) = def_idx else { continue };
                if skip_insts[dj] {
                    continue;
                }
                let region_range_clobbered =
                    |from_excl: usize, to_excl: usize, reg: SlotRegion, sz: u16| -> bool {
                        for (k, &skipped) in skip_insts
                            .iter()
                            .enumerate()
                            .take(to_excl)
                            .skip(from_excl + 1)
                        {
                            if skipped {
                                continue;
                            }
                            if let Some(d) = bb.insts[k].dst()
                                && let Some(&dloc) = self.layout.val_locs.get(&(fid, d))
                            {
                                let dsz = self.val_size_or(fid, d, 1);
                                match (reg, dloc) {
                                    (SlotRegion::Data(a), SlotRegion::Data(da))
                                    | (SlotRegion::IData(a), SlotRegion::IData(da)) => {
                                        let a0 = a as u16;
                                        let d0 = da as u16;
                                        if a0 < d0 + dsz && d0 < a0 + sz {
                                            return true;
                                        }
                                    }
                                    (SlotRegion::XData(a), SlotRegion::XData(da)) => {
                                        if a < da + dsz && da < a + sz {
                                            return true;
                                        }
                                    }
                                    _ => {}
                                }
                            }
                        }
                        false
                    };
                let resolve_base = |base_v: ValueId| -> Option<(Option<usize>, SlotRegion)> {
                    if let Some(&(sp_idx, breg, _)) = direct_ptr_alias.get(&base_v)
                        && use_counts.get(&base_v).copied().unwrap_or(0) == 1
                        && !skip_insts[sp_idx]
                    {
                        let sp_clean = (sp_idx + 1..dj).all(|k| {
                            !is_side_effect(&bb.insts[k])
                                && !matches!(bb.insts[k], IrInst::StoreLocal { .. })
                        }) && !region_range_clobbered(sp_idx, i, breg, 2);
                        if sp_clean {
                            return Some((Some(sp_idx), breg));
                        }
                    }
                    if let Some(&breg) = self.layout.val_locs.get(&(fid, base_v))
                        && !region_range_clobbered(dj, i, breg, 2)
                    {
                        return Some((None, breg));
                    }
                    None
                };

                let matched: Option<(Option<usize>, DptrAddrSpec)> = match &bb.insts[dj] {
                    IrInst::FieldAddr {
                        base, byte_offset, ..
                    } => {
                        if let Some(base_addr) = resolve_const_addr(*base) {
                            Some((
                                None,
                                DptrAddrSpec::ConstAddr(base_addr.wrapping_add(*byte_offset)),
                            ))
                        } else {
                            resolve_base(*base).map(|(opt_sp, breg)| {
                                (
                                    opt_sp,
                                    DptrAddrSpec::Field {
                                        base_reg: breg,
                                        offset: *byte_offset,
                                    },
                                )
                            })
                        }
                    }
                    IrInst::SlicePtr { .. } => {
                        if let Some(&(sp_idx, breg, _)) = direct_ptr_alias.get(&addr_v)
                            && sp_idx == dj
                            && !region_range_clobbered(dj, i, breg, 2)
                        {
                            Some((
                                None,
                                DptrAddrSpec::Field {
                                    base_reg: breg,
                                    offset: 0,
                                },
                            ))
                        } else {
                            None
                        }
                    }
                    IrInst::IndexAddr {
                        base,
                        index,
                        elem_size,
                        len,
                        ..
                    } if !(self.opts.check_bounds && *len > 0) => {
                        let rom_table = if op_sz == 1
                            && *elem_size == 1
                            && !is_store
                            && sp == PtrSpace::Code
                            && let Some(&gid) = const_global.get(base)
                            && let Some(ref lbl) = self.layout.global(gid).rom_label
                        {
                            if let Some(&c) = const_vals.get(index)
                                && (0..=255).contains(&c)
                            {
                                Some((
                                    None,
                                    DptrAddrSpec::RomTableU8 {
                                        lbl: lbl.clone(),
                                        idx_imm: Some(c as u8),
                                        idx_reg: SlotRegion::Data(0),
                                    },
                                ))
                            } else if self.val_size_or(fid, *index, 1) == 1
                                && let Some(&ireg) = self.layout.val_locs.get(&(fid, *index))
                                && !region_range_clobbered(dj, i, ireg, 1)
                            {
                                Some((
                                    None,
                                    DptrAddrSpec::RomTableU8 {
                                        lbl: lbl.clone(),
                                        idx_imm: None,
                                        idx_reg: ireg,
                                    },
                                ))
                            } else {
                                None
                            }
                        } else {
                            None
                        };
                        rom_table.or_else(|| {
                            if let Some(base_addr) = resolve_const_addr(*base) {
                                if let Some(&c) = const_vals.get(index) {
                                    let off = (c as u16).wrapping_mul(*elem_size);
                                    return Some((
                                        None,
                                        DptrAddrSpec::ConstAddr(base_addr.wrapping_add(off)),
                                    ));
                                }
                                if matches!(*elem_size, 1 | 2 | 4 | 8)
                                    && let Some(&ireg) = self.layout.val_locs.get(&(fid, *index))
                                {
                                    let isz = self.val_size_or(fid, *index, 1);
                                    if (isz == 1 || isz == 2)
                                        && !region_range_clobbered(dj, i, ireg, isz)
                                    {
                                        return Some((
                                            None,
                                            DptrAddrSpec::ConstBaseIndex {
                                                base_addr,
                                                idx_reg: ireg,
                                                idx_sz: isz,
                                                elem_size: *elem_size,
                                            },
                                        ));
                                    }
                                }
                                return None;
                            }
                            if *elem_size != 1 {
                                return None;
                            }
                            let (opt_sp, breg) = resolve_base(*base)?;
                            if let Some(&c) = const_vals.get(index) {
                                Some((
                                    opt_sp,
                                    DptrAddrSpec::Field {
                                        base_reg: breg,
                                        offset: c as u16,
                                    },
                                ))
                            } else if let Some(&ireg) = self.layout.val_locs.get(&(fid, *index)) {
                                let isz = self.val_size_or(fid, *index, 1);
                                if (isz == 1 || isz == 2)
                                    && !region_range_clobbered(dj, i, ireg, isz)
                                {
                                    Some((
                                        opt_sp,
                                        DptrAddrSpec::Index {
                                            base_reg: breg,
                                            idx_reg: ireg,
                                            idx_sz: isz,
                                        },
                                    ))
                                } else {
                                    None
                                }
                            } else {
                                None
                            }
                        })
                    }
                    _ => None,
                };

                if let Some((opt_sp, spec)) = matched {
                    skip_insts[dj] = true;
                    if let Some(si) = opt_sp {
                        skip_insts[si] = true;
                    }
                    if is_store {
                        let vv = val_v_opt.unwrap();
                        let val_imm = const_vals.get(&vv).map(|&c| c as u64);
                        let val_loc = if val_imm.is_some() {
                            self.layout
                                .val_locs
                                .get(&(fid, vv))
                                .copied()
                                .unwrap_or(SlotRegion::Data(0))
                        } else {
                            self.val_loc(fid, vv)
                        };
                        fused_dptr_at.insert(
                            i,
                            FusedDptrOp::Store {
                                spec,
                                val_imm,
                                val_loc,
                                sz: op_sz,
                            },
                        );
                    } else {
                        let dv = dst_v_opt.unwrap();
                        fused_dptr_at.insert(
                            i,
                            FusedDptrOp::Load {
                                spec,
                                sp,
                                dst: self.val_loc(fid, dv),
                                sz: op_sz,
                                volatile: is_vol,
                            },
                        );
                    }
                }
            }

            // Fuse 2-use same-block constant-offset FieldAddr/IndexAddr (e.g. `s[1] = s[5]; s[5] = s[9]`
            // after GVN CSEs SlicePtr) directly into both LoadPtr/StorePtr DPTR ops (#232).
            for dj in 0..bb.insts.len() {
                if skip_insts[dj] {
                    continue;
                }
                let (addr_v, base, offset) = match &bb.insts[dj] {
                    IrInst::FieldAddr {
                        dst,
                        base,
                        byte_offset,
                    } => (*dst, *base, *byte_offset),
                    IrInst::IndexAddr {
                        dst,
                        base,
                        index,
                        elem_size,
                        len,
                        ..
                    } if !(self.opts.check_bounds && *len > 0)
                        && const_vals.contains_key(index) =>
                    {
                        let off = (const_vals[index] as u16).wrapping_mul(*elem_size);
                        (*dst, *base, off)
                    }
                    _ => continue,
                };
                if use_counts.get(&addr_v).copied().unwrap_or(0) != 2
                    || self.layout.val_ptr_tags.contains_key(&(fid, addr_v))
                    || self.val_ptr_space(fid, addr_v) != PtrSpace::XData
                {
                    continue;
                }
                let spec_opt = if let Some(base_addr) = resolve_const_addr(base) {
                    Some((
                        None,
                        DptrAddrSpec::ConstAddr(base_addr.wrapping_add(offset)),
                    ))
                } else if let Some(&breg @ SlotRegion::Data(_)) =
                    self.layout.val_locs.get(&(fid, base))
                {
                    Some((
                        Some(breg),
                        DptrAddrSpec::Field {
                            base_reg: breg,
                            offset,
                        },
                    ))
                } else {
                    None
                };
                let Some((breg_opt, spec)) = spec_opt else {
                    continue;
                };
                let mut uses: Vec<usize> = Vec::new();
                for (k, &skipped) in skip_insts.iter().enumerate().skip(dj + 1) {
                    if skipped || fused_dptr_at.contains_key(&k) || direct_rmw_at.contains_key(&k) {
                        continue;
                    }
                    let is_ok = matches!(
                        &bb.insts[k],
                        IrInst::LoadPtr { addr, ty, .. } | IrInst::StorePtr { addr, ty, .. }
                            if *addr == addr_v && self.program.type_size(ty) == 1
                    );
                    if is_ok {
                        uses.push(k);
                    }
                }
                if uses.len() != 2 {
                    continue;
                }
                let last_u = uses[1];
                if let Some(SlotRegion::Data(ba)) = breg_opt {
                    let clobbered = ((dj + 1)..last_u).any(|k| {
                        !skip_insts[k]
                            && bb.insts[k].dst().is_some_and(|d| {
                                self.layout.val_locs.get(&(fid, d)).is_some_and(|&dloc| {
                                    if let SlotRegion::Data(da) = dloc {
                                        let dsz = self.val_size_or(fid, d, 1);
                                        (ba as u16) < (da as u16) + dsz
                                            && (da as u16) < (ba as u16) + 2
                                    } else {
                                        false
                                    }
                                })
                            })
                    });
                    if clobbered {
                        continue;
                    }
                }
                skip_insts[dj] = true;
                for ui in uses {
                    match &bb.insts[ui] {
                        IrInst::LoadPtr { dst, volatile, .. } => {
                            fused_dptr_at.insert(
                                ui,
                                FusedDptrOp::Load {
                                    spec: spec.clone(),
                                    sp: PtrSpace::XData,
                                    dst: self.val_loc(fid, *dst),
                                    sz: 1,
                                    volatile: *volatile,
                                },
                            );
                        }
                        IrInst::StorePtr { val, .. } => {
                            let val_imm = const_vals.get(val).map(|&c| c as u64);
                            let val_loc = if val_imm.is_some() {
                                self.layout
                                    .val_locs
                                    .get(&(fid, *val))
                                    .copied()
                                    .unwrap_or(SlotRegion::Data(0))
                            } else {
                                self.val_loc(fid, *val)
                            };
                            fused_dptr_at.insert(
                                ui,
                                FusedDptrOp::Store {
                                    spec: spec.clone(),
                                    val_imm,
                                    val_loc,
                                    sz: 1,
                                },
                            );
                        }
                        _ => unreachable!(),
                    }
                }
            }

            for (idx, inst) in bb.insts.iter().enumerate() {
                if skip_insts[idx] || skip_in_other_block.contains(&(bb.id, idx)) {
                    continue;
                }
                if let Some(&(s_reg, s_sp, s_tag)) = slice_ptr_src.get(&idx)
                    && let IrInst::SlicePtr { dst, .. } = inst
                {
                    let dloc = self.val_loc(fid, *dst);
                    self.emit_copy_region(dloc, s_reg, 2);
                    self.copy_val_ptr_tag(fid, *dst, s_sp, s_tag);
                    continue;
                }
                if let Some(fop) = fused_dptr_at.get(&idx) {
                    let emit_set_dptr = |asm: &mut String, spec: &DptrAddrSpec| match spec {
                        DptrAddrSpec::ConstAddr(addr) => {
                            writeln!(asm, "    mov dptr, #0x{addr:04X}").unwrap();
                        }
                        DptrAddrSpec::ConstBaseIndex {
                            base_addr,
                            idx_reg,
                            idx_sz,
                            elem_size,
                        } => {
                            let lo = (*base_addr & 0xFF) as u8;
                            let hi = (*base_addr >> 8) as u8;
                            if *elem_size == 1 {
                                match (*idx_reg, *idx_sz) {
                                    (SlotRegion::Data(ia), 1) => {
                                        writeln!(asm, "    mov a, 0x{ia:02X}").unwrap();
                                        writeln!(asm, "    add a, #0x{lo:02X}").unwrap();
                                        writeln!(asm, "    mov dpl, a").unwrap();
                                        writeln!(asm, "    clr a").unwrap();
                                        writeln!(asm, "    addc a, #0x{hi:02X}").unwrap();
                                        writeln!(asm, "    mov dph, a").unwrap();
                                    }
                                    (SlotRegion::Data(ia), _) => {
                                        writeln!(asm, "    mov a, 0x{ia:02X}").unwrap();
                                        writeln!(asm, "    add a, #0x{lo:02X}").unwrap();
                                        writeln!(asm, "    mov dpl, a").unwrap();
                                        writeln!(asm, "    mov a, 0x{:02X}", ia.wrapping_add(1))
                                            .unwrap();
                                        writeln!(asm, "    addc a, #0x{hi:02X}").unwrap();
                                        writeln!(asm, "    mov dph, a").unwrap();
                                    }
                                    (SlotRegion::IData(ia), 1) => {
                                        writeln!(asm, "    mov r0, #0x{ia:02X}").unwrap();
                                        writeln!(asm, "    mov a, @r0").unwrap();
                                        writeln!(asm, "    add a, #0x{lo:02X}").unwrap();
                                        writeln!(asm, "    mov dpl, a").unwrap();
                                        writeln!(asm, "    clr a").unwrap();
                                        writeln!(asm, "    addc a, #0x{hi:02X}").unwrap();
                                        writeln!(asm, "    mov dph, a").unwrap();
                                    }
                                    (SlotRegion::IData(ia), _) => {
                                        writeln!(asm, "    mov r0, #0x{ia:02X}").unwrap();
                                        writeln!(asm, "    mov a, @r0").unwrap();
                                        writeln!(asm, "    add a, #0x{lo:02X}").unwrap();
                                        writeln!(asm, "    mov dpl, a").unwrap();
                                        writeln!(asm, "    inc r0").unwrap();
                                        writeln!(asm, "    mov a, @r0").unwrap();
                                        writeln!(asm, "    addc a, #0x{hi:02X}").unwrap();
                                        writeln!(asm, "    mov dph, a").unwrap();
                                    }
                                    (SlotRegion::XData(xa), 1) => {
                                        writeln!(asm, "    mov dptr, #0x{xa:04X}").unwrap();
                                        writeln!(asm, "    movx a, @dptr").unwrap();
                                        writeln!(asm, "    add a, #0x{lo:02X}").unwrap();
                                        writeln!(asm, "    mov dpl, a").unwrap();
                                        writeln!(asm, "    clr a").unwrap();
                                        writeln!(asm, "    addc a, #0x{hi:02X}").unwrap();
                                        writeln!(asm, "    mov dph, a").unwrap();
                                    }
                                    (SlotRegion::XData(xa), _) => {
                                        writeln!(asm, "    mov dptr, #0x{xa:04X}").unwrap();
                                        writeln!(asm, "    movx a, @dptr").unwrap();
                                        writeln!(asm, "    add a, #0x{lo:02X}").unwrap();
                                        writeln!(asm, "    mov r2, a").unwrap();
                                        writeln!(asm, "    inc dptr").unwrap();
                                        writeln!(asm, "    movx a, @dptr").unwrap();
                                        writeln!(asm, "    addc a, #0x{hi:02X}").unwrap();
                                        writeln!(asm, "    mov dpl, r2").unwrap();
                                        writeln!(asm, "    mov dph, a").unwrap();
                                    }
                                }
                            } else {
                                // elem_size in {2, 4, 8}: load idx -> r2:r3, shift left, add base_addr -> dptr.
                                match (*idx_reg, *idx_sz) {
                                    (SlotRegion::Data(ia), 1) => {
                                        writeln!(asm, "    mov r2, 0x{ia:02X}").unwrap();
                                        writeln!(asm, "    mov r3, #0x00").unwrap();
                                    }
                                    (SlotRegion::Data(ia), _) => {
                                        writeln!(asm, "    mov r2, 0x{ia:02X}").unwrap();
                                        writeln!(asm, "    mov r3, 0x{:02X}", ia.wrapping_add(1))
                                            .unwrap();
                                    }
                                    (SlotRegion::IData(ia), 1) => {
                                        writeln!(asm, "    mov r0, #0x{ia:02X}").unwrap();
                                        writeln!(asm, "    mov a, @r0").unwrap();
                                        writeln!(asm, "    mov r2, a").unwrap();
                                        writeln!(asm, "    mov r3, #0x00").unwrap();
                                    }
                                    (SlotRegion::IData(ia), _) => {
                                        writeln!(asm, "    mov r0, #0x{ia:02X}").unwrap();
                                        writeln!(asm, "    mov a, @r0").unwrap();
                                        writeln!(asm, "    mov r2, a").unwrap();
                                        writeln!(asm, "    inc r0").unwrap();
                                        writeln!(asm, "    mov a, @r0").unwrap();
                                        writeln!(asm, "    mov r3, a").unwrap();
                                    }
                                    (SlotRegion::XData(xa), 1) => {
                                        writeln!(asm, "    mov dptr, #0x{xa:04X}").unwrap();
                                        writeln!(asm, "    movx a, @dptr").unwrap();
                                        writeln!(asm, "    mov r2, a").unwrap();
                                        writeln!(asm, "    mov r3, #0x00").unwrap();
                                    }
                                    (SlotRegion::XData(xa), _) => {
                                        writeln!(asm, "    mov dptr, #0x{xa:04X}").unwrap();
                                        writeln!(asm, "    movx a, @dptr").unwrap();
                                        writeln!(asm, "    mov r2, a").unwrap();
                                        writeln!(asm, "    inc dptr").unwrap();
                                        writeln!(asm, "    movx a, @dptr").unwrap();
                                        writeln!(asm, "    mov r3, a").unwrap();
                                    }
                                }
                                for _ in 0..elem_size.trailing_zeros() {
                                    writeln!(asm, "    mov a, r2").unwrap();
                                    writeln!(asm, "    add a, acc").unwrap();
                                    writeln!(asm, "    mov r2, a").unwrap();
                                    writeln!(asm, "    mov a, r3").unwrap();
                                    writeln!(asm, "    rlc a").unwrap();
                                    writeln!(asm, "    mov r3, a").unwrap();
                                }
                                writeln!(asm, "    mov a, r2").unwrap();
                                writeln!(asm, "    add a, #0x{lo:02X}").unwrap();
                                writeln!(asm, "    mov dpl, a").unwrap();
                                writeln!(asm, "    mov a, r3").unwrap();
                                writeln!(asm, "    addc a, #0x{hi:02X}").unwrap();
                                writeln!(asm, "    mov dph, a").unwrap();
                            }
                        }
                        DptrAddrSpec::Field { base_reg, offset } => match *base_reg {
                            SlotRegion::Data(base_data) => {
                                let hi_a = base_data.wrapping_add(1);
                                if *offset == 0 {
                                    writeln!(asm, "    mov dpl, 0x{base_data:02X}").unwrap();
                                    writeln!(asm, "    mov dph, 0x{hi_a:02X}").unwrap();
                                } else {
                                    writeln!(asm, "    mov a, 0x{base_data:02X}").unwrap();
                                    writeln!(asm, "    add a, #0x{:02X}", (*offset & 0xFF) as u8)
                                        .unwrap();
                                    writeln!(asm, "    mov dpl, a").unwrap();
                                    writeln!(asm, "    mov a, 0x{hi_a:02X}").unwrap();
                                    writeln!(asm, "    addc a, #0x{:02X}", (*offset >> 8) as u8)
                                        .unwrap();
                                    writeln!(asm, "    mov dph, a").unwrap();
                                }
                            }
                            SlotRegion::IData(ia) => {
                                writeln!(asm, "    mov r0, #0x{ia:02X}").unwrap();
                                writeln!(asm, "    mov a, @r0").unwrap();
                                if *offset != 0 {
                                    writeln!(asm, "    add a, #0x{:02X}", (*offset & 0xFF) as u8)
                                        .unwrap();
                                }
                                writeln!(asm, "    mov dpl, a").unwrap();
                                writeln!(asm, "    inc r0").unwrap();
                                writeln!(asm, "    mov a, @r0").unwrap();
                                if *offset != 0 {
                                    writeln!(asm, "    addc a, #0x{:02X}", (*offset >> 8) as u8)
                                        .unwrap();
                                }
                                writeln!(asm, "    mov dph, a").unwrap();
                            }
                            SlotRegion::XData(xa) => {
                                writeln!(asm, "    mov dptr, #0x{xa:04X}").unwrap();
                                writeln!(asm, "    movx a, @dptr").unwrap();
                                if *offset != 0 {
                                    writeln!(asm, "    add a, #0x{:02X}", (*offset & 0xFF) as u8)
                                        .unwrap();
                                }
                                writeln!(asm, "    mov r2, a").unwrap();
                                writeln!(asm, "    inc dptr").unwrap();
                                writeln!(asm, "    movx a, @dptr").unwrap();
                                if *offset != 0 {
                                    writeln!(asm, "    addc a, #0x{:02X}", (*offset >> 8) as u8)
                                        .unwrap();
                                }
                                writeln!(asm, "    mov dpl, r2").unwrap();
                                writeln!(asm, "    mov dph, a").unwrap();
                            }
                        },
                        DptrAddrSpec::Index {
                            base_reg,
                            idx_reg,
                            idx_sz,
                        } => match (*base_reg, *idx_reg) {
                            (SlotRegion::Data(base_data), SlotRegion::Data(idx_data)) => {
                                let hi_a = base_data.wrapping_add(1);
                                writeln!(asm, "    mov a, 0x{base_data:02X}").unwrap();
                                writeln!(asm, "    add a, 0x{idx_data:02X}").unwrap();
                                writeln!(asm, "    mov dpl, a").unwrap();
                                writeln!(asm, "    mov a, 0x{hi_a:02X}").unwrap();
                                if *idx_sz >= 2 {
                                    writeln!(asm, "    addc a, 0x{:02X}", idx_data.wrapping_add(1))
                                        .unwrap();
                                } else {
                                    writeln!(asm, "    addc a, #0x00").unwrap();
                                }
                                writeln!(asm, "    mov dph, a").unwrap();
                            }
                            (breg, ireg) => {
                                match ireg {
                                    SlotRegion::Data(ia) => {
                                        writeln!(asm, "    mov r2, 0x{ia:02X}").unwrap();
                                        if *idx_sz >= 2 {
                                            writeln!(
                                                asm,
                                                "    mov r3, 0x{:02X}",
                                                ia.wrapping_add(1)
                                            )
                                            .unwrap();
                                        }
                                    }
                                    SlotRegion::IData(ia) => {
                                        writeln!(asm, "    mov r0, #0x{ia:02X}").unwrap();
                                        writeln!(asm, "    mov a, @r0").unwrap();
                                        writeln!(asm, "    mov r2, a").unwrap();
                                        if *idx_sz >= 2 {
                                            writeln!(asm, "    inc r0").unwrap();
                                            writeln!(asm, "    mov a, @r0").unwrap();
                                            writeln!(asm, "    mov r3, a").unwrap();
                                        }
                                    }
                                    SlotRegion::XData(ia) => {
                                        writeln!(asm, "    mov dptr, #0x{ia:04X}").unwrap();
                                        writeln!(asm, "    movx a, @dptr").unwrap();
                                        writeln!(asm, "    mov r2, a").unwrap();
                                        if *idx_sz >= 2 {
                                            writeln!(asm, "    inc dptr").unwrap();
                                            writeln!(asm, "    movx a, @dptr").unwrap();
                                            writeln!(asm, "    mov r3, a").unwrap();
                                        }
                                    }
                                }
                                match breg {
                                    SlotRegion::Data(ba) => {
                                        writeln!(asm, "    mov a, 0x{ba:02X}").unwrap();
                                        writeln!(asm, "    add a, r2").unwrap();
                                        writeln!(asm, "    mov dpl, a").unwrap();
                                        writeln!(asm, "    mov a, 0x{:02X}", ba.wrapping_add(1))
                                            .unwrap();
                                        if *idx_sz >= 2 {
                                            writeln!(asm, "    addc a, r3").unwrap();
                                        } else {
                                            writeln!(asm, "    addc a, #0x00").unwrap();
                                        }
                                        writeln!(asm, "    mov dph, a").unwrap();
                                    }
                                    SlotRegion::IData(ba) => {
                                        writeln!(asm, "    mov r0, #0x{ba:02X}").unwrap();
                                        writeln!(asm, "    mov a, @r0").unwrap();
                                        writeln!(asm, "    add a, r2").unwrap();
                                        writeln!(asm, "    mov dpl, a").unwrap();
                                        writeln!(asm, "    inc r0").unwrap();
                                        writeln!(asm, "    mov a, @r0").unwrap();
                                        if *idx_sz >= 2 {
                                            writeln!(asm, "    addc a, r3").unwrap();
                                        } else {
                                            writeln!(asm, "    addc a, #0x00").unwrap();
                                        }
                                        writeln!(asm, "    mov dph, a").unwrap();
                                    }
                                    SlotRegion::XData(xa) => {
                                        writeln!(asm, "    mov dptr, #0x{xa:04X}").unwrap();
                                        writeln!(asm, "    movx a, @dptr").unwrap();
                                        writeln!(asm, "    add a, r2").unwrap();
                                        writeln!(asm, "    mov r2, a").unwrap();
                                        writeln!(asm, "    inc dptr").unwrap();
                                        writeln!(asm, "    movx a, @dptr").unwrap();
                                        if *idx_sz >= 2 {
                                            writeln!(asm, "    addc a, r3").unwrap();
                                        } else {
                                            writeln!(asm, "    addc a, #0x00").unwrap();
                                        }
                                        writeln!(asm, "    mov dpl, r2").unwrap();
                                        writeln!(asm, "    mov dph, a").unwrap();
                                    }
                                }
                            }
                        },
                        DptrAddrSpec::RomTableU8 { .. } => unreachable!(),
                    };
                    match fop {
                        FusedDptrOp::Load {
                            spec,
                            sp,
                            dst,
                            sz,
                            volatile,
                        } => {
                            if let DptrAddrSpec::RomTableU8 {
                                lbl,
                                idx_imm,
                                idx_reg,
                            } = spec
                            {
                                if let Some(imm) = idx_imm {
                                    writeln!(self.asm, "    mov dptr, #{lbl}").unwrap();
                                    writeln!(self.asm, "    mov a, #0x{imm:02X}").unwrap();
                                } else {
                                    match *idx_reg {
                                        SlotRegion::Data(ia) => {
                                            writeln!(self.asm, "    mov dptr, #{lbl}").unwrap();
                                            writeln!(self.asm, "    mov a, 0x{ia:02X}").unwrap();
                                        }
                                        SlotRegion::IData(ia) => {
                                            writeln!(self.asm, "    mov dptr, #{lbl}").unwrap();
                                            writeln!(self.asm, "    mov r0, #0x{ia:02X}").unwrap();
                                            writeln!(self.asm, "    mov a, @r0").unwrap();
                                        }
                                        SlotRegion::XData(ia) => {
                                            writeln!(self.asm, "    mov dptr, #0x{ia:04X}")
                                                .unwrap();
                                            writeln!(self.asm, "    movx a, @dptr").unwrap();
                                            writeln!(self.asm, "    mov dptr, #{lbl}").unwrap();
                                        }
                                    }
                                }
                                writeln!(self.asm, "    movc a, @a+dptr").unwrap();
                                self.emit_store_region_byte_a(*dst, 0);
                            } else {
                                emit_set_dptr(&mut self.asm, spec);
                                for b in 0..*sz {
                                    if b > 0 {
                                        writeln!(self.asm, "    inc dptr").unwrap();
                                    }
                                    if *sp == PtrSpace::Code {
                                        writeln!(self.asm, "    clr a").unwrap();
                                        writeln!(self.asm, "    movc a, @a+dptr").unwrap();
                                    } else if *volatile {
                                        writeln!(self.asm, "    movx a, @dptr ; volatile").unwrap();
                                    } else {
                                        writeln!(self.asm, "    movx a, @dptr").unwrap();
                                    }
                                    self.emit_store_region_byte_a(*dst, b);
                                }
                            }
                        }
                        FusedDptrOp::Store {
                            spec,
                            val_imm,
                            val_loc,
                            sz,
                        } => {
                            if *sz == 1
                                && val_imm.is_none()
                                && matches!(val_loc, SlotRegion::XData(_))
                            {
                                self.emit_load_region_byte_rn(*val_loc, 0, R4);
                                emit_set_dptr(&mut self.asm, spec);
                                writeln!(self.asm, "    mov a, r4").unwrap();
                                writeln!(self.asm, "    movx @dptr, a").unwrap();
                            } else {
                                emit_set_dptr(&mut self.asm, spec);
                                for b in 0..*sz {
                                    if b > 0 {
                                        writeln!(self.asm, "    inc dptr").unwrap();
                                    }
                                    if let Some(imm) = val_imm {
                                        let byte = ((imm >> (8 * b)) & 0xFF) as u8;
                                        if byte == 0 {
                                            writeln!(self.asm, "    clr a").unwrap();
                                        } else {
                                            writeln!(self.asm, "    mov a, #0x{byte:02X}").unwrap();
                                        }
                                    } else {
                                        self.emit_load_region_byte_a(*val_loc, b);
                                    }
                                    writeln!(self.asm, "    movx @dptr, a").unwrap();
                                }
                            }
                        }
                    }
                    continue;
                }
                if let Some(rmw) = direct_rmw_at.get(&idx) {
                    match *rmw {
                        DirectRmw::BitOp(mnem, addr, imm8) => {
                            writeln!(self.asm, "    {mnem} 0x{addr:02X}, #0x{imm8:02X}").unwrap();
                        }
                        DirectRmw::AddConst { addr, sz: 1, imm } => {
                            let imm8 = imm as u8;
                            if imm8 == 1 {
                                writeln!(self.asm, "    inc 0x{addr:02X}").unwrap();
                            } else if imm8 == 0xFF {
                                writeln!(self.asm, "    dec 0x{addr:02X}").unwrap();
                            } else if imm8 != 0 {
                                writeln!(self.asm, "    mov a, 0x{addr:02X}").unwrap();
                                writeln!(self.asm, "    add a, #0x{imm8:02X}").unwrap();
                                writeln!(self.asm, "    mov 0x{addr:02X}, a").unwrap();
                            }
                        }
                        DirectRmw::AddConst { addr, sz: 2, imm } => {
                            let hi = addr.wrapping_add(1);
                            if imm == 1 {
                                let done = self.fresh_lbl("inc16");
                                writeln!(self.asm, "    inc 0x{addr:02X}").unwrap();
                                writeln!(self.asm, "    mov a, 0x{addr:02X}").unwrap();
                                writeln!(self.asm, "    jnz {done}").unwrap();
                                writeln!(self.asm, "    inc 0x{hi:02X}").unwrap();
                                writeln!(self.asm, "{done}:").unwrap();
                            } else if imm != 0 {
                                writeln!(self.asm, "    mov a, 0x{addr:02X}").unwrap();
                                writeln!(self.asm, "    add a, #0x{:02X}", (imm & 0xFF) as u8)
                                    .unwrap();
                                writeln!(self.asm, "    mov 0x{addr:02X}, a").unwrap();
                                writeln!(self.asm, "    mov a, 0x{hi:02X}").unwrap();
                                writeln!(self.asm, "    addc a, #0x{:02X}", (imm >> 8) as u8)
                                    .unwrap();
                                writeln!(self.asm, "    mov 0x{hi:02X}, a").unwrap();
                            }
                        }
                        DirectRmw::AddConst { .. } => unreachable!(),
                    }
                    continue;
                }
                self.emit_inst(
                    func,
                    is_isr,
                    inst,
                    &const_vals,
                    &const_mem_needed,
                    &addr_mem_needed,
                    &slice_mem_needed,
                    &const_global,
                    &local_ptr_slot,
                    &const_slices,
                    &direct_call_loads,
                )?;
            }

            match bb.term {
                Terminator::Unreachable => {
                    writeln!(self.asm, "    sjmp $").unwrap();
                }
                Terminator::Return(val_opt) => {
                    let ret_sz = if let Some(rv) = val_opt {
                        let sz = self.program.type_size(&func.ret_ty);
                        if sz > 0 && sz <= 4 {
                            let src = self.val_loc(fid, rv);
                            self.emit_load_region_n_to_regs(src, sz, 2);
                        }
                        sz
                    } else {
                        0
                    };
                    if func.is_reentrant {
                        writeln!(self.asm, "    ; __REENT_EPILOGUE__").unwrap();
                    }
                    if ret_sz == 1 {
                        writeln!(self.asm, "    mov a, r2").unwrap();
                    }
                    if is_isr {
                        if shared_isr_exit {
                            writeln!(self.asm, "    ljmp {fname}_isr_exit").unwrap();
                        } else {
                            if func.isr_using.is_none() {
                                for r in (0..8u8).rev() {
                                    writeln!(self.asm, "    pop 0x{r:02X}").unwrap();
                                }
                            }
                            writeln!(self.asm, "    pop dph").unwrap();
                            writeln!(self.asm, "    pop dpl").unwrap();
                            writeln!(self.asm, "    pop b").unwrap();
                            writeln!(self.asm, "    pop acc").unwrap();
                            writeln!(self.asm, "    pop psw").unwrap();
                            writeln!(self.asm, "    reti").unwrap();
                        }
                    } else {
                        writeln!(self.asm, "    ret").unwrap();
                    }
                }
                Terminator::Goto(target) => {
                    if next_bb != Some(target) {
                        writeln!(self.asm, "    ljmp {fname}_bb{target}").unwrap();
                    }
                }
                Terminator::Branch {
                    cond,
                    then_bb,
                    else_bb,
                } => {
                    if let Some(jt) = jt_here {
                        let def_lbl = self.fresh_lbl("jtab_def");
                        let chk_lbl = self.fresh_lbl("jtab_chk");
                        let tab_lbl = self.fresh_lbl("jtab");
                        self.emit_load_region_byte_a(jt.scrutinee_loc, 0);
                        if jt.min_v != 0 {
                            writeln!(self.asm, "    clr c").unwrap();
                            writeln!(self.asm, "    subb a, #0x{:02X}", jt.min_v).unwrap();
                            writeln!(self.asm, "    jc {def_lbl}").unwrap();
                        }
                        let span = jt.targets.len() as u8;
                        writeln!(self.asm, "    cjne a, #0x{span:02X}, {chk_lbl}").unwrap();
                        writeln!(self.asm, "{chk_lbl}:").unwrap();
                        writeln!(self.asm, "    jnc {def_lbl}").unwrap();
                        writeln!(self.asm, "    mov r2, a").unwrap();
                        writeln!(self.asm, "    add a, r2").unwrap();
                        writeln!(self.asm, "    add a, r2").unwrap();
                        writeln!(self.asm, "    mov dptr, #{tab_lbl}").unwrap();
                        writeln!(self.asm, "    jmp @a+dptr").unwrap();
                        writeln!(self.asm, "{def_lbl}:").unwrap();
                        writeln!(self.asm, "    ljmp {fname}_bb{}", jt.default_bb).unwrap();
                        writeln!(self.asm, "{tab_lbl}:").unwrap();
                        for &t_bb in &jt.targets {
                            writeln!(self.asm, "    ljmp {fname}_bb{t_bb}").unwrap();
                        }
                    } else if let Some((direct_addr, nz_bb, z_bb)) = djnz_branch {
                        let go_nz = self.fresh_lbl("djnz_nz");
                        let done = self.fresh_lbl("djnz_dn");
                        writeln!(self.asm, "    djnz 0x{direct_addr:02X}, {go_nz}").unwrap();
                        if next_bb == Some(z_bb) {
                            writeln!(self.asm, "    sjmp {done}").unwrap();
                        } else {
                            writeln!(self.asm, "    ljmp {fname}_bb{z_bb}").unwrap();
                        }
                        writeln!(self.asm, "{go_nz}:").unwrap();
                        writeln!(self.asm, "    ljmp {fname}_bb{nz_bb}").unwrap();
                        if next_bb == Some(z_bb) {
                            writeln!(self.asm, "{done}:").unwrap();
                        }
                    } else if let Some((bit_addr, inverted)) = bit_branch {
                        let skip = self.fresh_lbl("br_bit");
                        if inverted {
                            writeln!(self.asm, "    jb 0x{bit_addr:02X}, {skip}").unwrap();
                        } else {
                            writeln!(self.asm, "    jnb 0x{bit_addr:02X}, {skip}").unwrap();
                        }
                        writeln!(self.asm, "    ljmp {fname}_bb{then_bb}").unwrap();
                        writeln!(self.asm, "{skip}:").unwrap();
                        if next_bb != Some(else_bb) {
                            writeln!(self.asm, "    ljmp {fname}_bb{else_bb}").unwrap();
                        }
                    } else if let Some(eb) = eq_branch {
                        self.emit_load_region_byte_a(eb.lhs_loc, 0);
                        match eb.rhs {
                            EqBranchRhs::Imm(0) => {
                                if next_bb == Some(eb.eq_bb) {
                                    let skip = self.fresh_lbl("eq0_eq");
                                    writeln!(self.asm, "    jz {skip}").unwrap();
                                    writeln!(self.asm, "    ljmp {fname}_bb{}", eb.ne_bb).unwrap();
                                    writeln!(self.asm, "{skip}:").unwrap();
                                } else {
                                    let skip = self.fresh_lbl("eq0_ne");
                                    writeln!(self.asm, "    jnz {skip}").unwrap();
                                    writeln!(self.asm, "    ljmp {fname}_bb{}", eb.eq_bb).unwrap();
                                    writeln!(self.asm, "{skip}:").unwrap();
                                    if next_bb != Some(eb.ne_bb) {
                                        writeln!(self.asm, "    ljmp {fname}_bb{}", eb.ne_bb)
                                            .unwrap();
                                    }
                                }
                            }
                            EqBranchRhs::Imm(imm) => {
                                if next_bb == Some(eb.eq_bb) {
                                    let go_ne = self.fresh_lbl("cjne_ne");
                                    let done = self.fresh_lbl("cjne_eq");
                                    writeln!(self.asm, "    cjne a, #0x{imm:02X}, {go_ne}")
                                        .unwrap();
                                    writeln!(self.asm, "    sjmp {done}").unwrap();
                                    writeln!(self.asm, "{go_ne}:").unwrap();
                                    writeln!(self.asm, "    ljmp {fname}_bb{}", eb.ne_bb).unwrap();
                                    writeln!(self.asm, "{done}:").unwrap();
                                } else {
                                    let go_ne = self.fresh_lbl("cjne_ne");
                                    writeln!(self.asm, "    cjne a, #0x{imm:02X}, {go_ne}")
                                        .unwrap();
                                    writeln!(self.asm, "    ljmp {fname}_bb{}", eb.eq_bb).unwrap();
                                    writeln!(self.asm, "{go_ne}:").unwrap();
                                    if next_bb != Some(eb.ne_bb) {
                                        writeln!(self.asm, "    ljmp {fname}_bb{}", eb.ne_bb)
                                            .unwrap();
                                    }
                                }
                            }
                            EqBranchRhs::Direct(da) => {
                                if next_bb == Some(eb.eq_bb) {
                                    let go_ne = self.fresh_lbl("cjne_ne");
                                    let done = self.fresh_lbl("cjne_eq");
                                    writeln!(self.asm, "    cjne a, 0x{da:02X}, {go_ne}").unwrap();
                                    writeln!(self.asm, "    sjmp {done}").unwrap();
                                    writeln!(self.asm, "{go_ne}:").unwrap();
                                    writeln!(self.asm, "    ljmp {fname}_bb{}", eb.ne_bb).unwrap();
                                    writeln!(self.asm, "{done}:").unwrap();
                                } else {
                                    let go_ne = self.fresh_lbl("cjne_ne");
                                    writeln!(self.asm, "    cjne a, 0x{da:02X}, {go_ne}").unwrap();
                                    writeln!(self.asm, "    ljmp {fname}_bb{}", eb.eq_bb).unwrap();
                                    writeln!(self.asm, "{go_ne}:").unwrap();
                                    if next_bb != Some(eb.ne_bb) {
                                        writeln!(self.asm, "    ljmp {fname}_bb{}", eb.ne_bb)
                                            .unwrap();
                                    }
                                }
                            }
                            EqBranchRhs::IData(ia) => {
                                writeln!(self.asm, "    mov r0, #0x{ia:02X}").unwrap();
                                writeln!(self.asm, "    xrl a, @r0").unwrap();
                                if next_bb == Some(eb.eq_bb) {
                                    let skip = self.fresh_lbl("eq0_eq");
                                    writeln!(self.asm, "    jz {skip}").unwrap();
                                    writeln!(self.asm, "    ljmp {fname}_bb{}", eb.ne_bb).unwrap();
                                    writeln!(self.asm, "{skip}:").unwrap();
                                } else {
                                    let skip = self.fresh_lbl("eq0_ne");
                                    writeln!(self.asm, "    jnz {skip}").unwrap();
                                    writeln!(self.asm, "    ljmp {fname}_bb{}", eb.eq_bb).unwrap();
                                    writeln!(self.asm, "{skip}:").unwrap();
                                    if next_bb != Some(eb.ne_bb) {
                                        writeln!(self.asm, "    ljmp {fname}_bb{}", eb.ne_bb)
                                            .unwrap();
                                    }
                                }
                            }
                            EqBranchRhs::XData(xa) => {
                                writeln!(self.asm, "    mov r2, a").unwrap();
                                writeln!(self.asm, "    mov dptr, #0x{xa:04X}").unwrap();
                                writeln!(self.asm, "    movx a, @dptr").unwrap();
                                writeln!(self.asm, "    xrl a, r2").unwrap();
                                if next_bb == Some(eb.eq_bb) {
                                    let skip = self.fresh_lbl("eq0_eq");
                                    writeln!(self.asm, "    jz {skip}").unwrap();
                                    writeln!(self.asm, "    ljmp {fname}_bb{}", eb.ne_bb).unwrap();
                                    writeln!(self.asm, "{skip}:").unwrap();
                                } else {
                                    let skip = self.fresh_lbl("eq0_ne");
                                    writeln!(self.asm, "    jnz {skip}").unwrap();
                                    writeln!(self.asm, "    ljmp {fname}_bb{}", eb.eq_bb).unwrap();
                                    writeln!(self.asm, "{skip}:").unwrap();
                                    if next_bb != Some(eb.ne_bb) {
                                        writeln!(self.asm, "    ljmp {fname}_bb{}", eb.ne_bb)
                                            .unwrap();
                                    }
                                }
                            }
                        }
                    } else if let Some(cb) = u8_cmp_branch {
                        // Load `b` into R2 first only if `b` is XData (so DPTR isn't clobbered after loading `a`).
                        let b_in_r2 = matches!(cb.b, CmpOp::Reg(SlotRegion::XData(_)));
                        if let CmpOp::Reg(SlotRegion::XData(xa)) = cb.b {
                            writeln!(self.asm, "    mov dptr, #0x{xa:04X}").unwrap();
                            writeln!(self.asm, "    movx a, @dptr").unwrap();
                            writeln!(self.asm, "    mov r2, a").unwrap();
                        }
                        match cb.a {
                            CmpOp::Imm(c) => writeln!(self.asm, "    mov a, #0x{c:02X}").unwrap(),
                            CmpOp::Reg(r) => self.emit_load_region_byte_a(r, 0),
                        }
                        writeln!(self.asm, "    clr c").unwrap();
                        if b_in_r2 {
                            writeln!(self.asm, "    subb a, r2").unwrap();
                        } else {
                            match cb.b {
                                CmpOp::Imm(c) => {
                                    writeln!(self.asm, "    subb a, #0x{c:02X}").unwrap()
                                }
                                CmpOp::Reg(SlotRegion::Data(da)) => {
                                    writeln!(self.asm, "    subb a, 0x{da:02X}").unwrap()
                                }
                                CmpOp::Reg(SlotRegion::IData(ia)) => {
                                    writeln!(self.asm, "    mov r0, #0x{ia:02X}").unwrap();
                                    writeln!(self.asm, "    subb a, @r0").unwrap();
                                }
                                CmpOp::Reg(SlotRegion::XData(_)) => unreachable!(),
                            }
                        }
                        // C == 1 iff a < b (lt_bb), C == 0 iff a >= b (ge_bb).
                        if next_bb == Some(cb.lt_bb) {
                            let skip = self.fresh_lbl("cmp_lt");
                            writeln!(self.asm, "    jc {skip}").unwrap();
                            writeln!(self.asm, "    ljmp {fname}_bb{}", cb.ge_bb).unwrap();
                            writeln!(self.asm, "{skip}:").unwrap();
                        } else {
                            let skip = self.fresh_lbl("cmp_ge");
                            writeln!(self.asm, "    jnc {skip}").unwrap();
                            writeln!(self.asm, "    ljmp {fname}_bb{}", cb.lt_bb).unwrap();
                            writeln!(self.asm, "{skip}:").unwrap();
                            if next_bb != Some(cb.ge_bb) {
                                writeln!(self.asm, "    ljmp {fname}_bb{}", cb.ge_bb).unwrap();
                            }
                        }
                    } else {
                        let cloc = self.val_loc(fid, cond);
                        self.emit_load_region_byte_a(cloc, 0);
                        let skip = self.fresh_lbl("br_else");
                        writeln!(self.asm, "    jz {skip}").unwrap();
                        writeln!(self.asm, "    ljmp {fname}_bb{then_bb}").unwrap();
                        writeln!(self.asm, "{skip}:").unwrap();
                        if next_bb != Some(else_bb) {
                            writeln!(self.asm, "    ljmp {fname}_bb{else_bb}").unwrap();
                        }
                    }
                }
            }
        }
        if shared_isr_exit {
            writeln!(self.asm, "{fname}_isr_exit:").unwrap();
            if func.isr_using.is_none() {
                for r in (0..8u8).rev() {
                    writeln!(self.asm, "    pop 0x{r:02X}").unwrap();
                }
            }
            writeln!(self.asm, "    pop dph").unwrap();
            writeln!(self.asm, "    pop dpl").unwrap();
            writeln!(self.asm, "    pop b").unwrap();
            writeln!(self.asm, "    pop acc").unwrap();
            writeln!(self.asm, "    pop psw").unwrap();
            writeln!(self.asm, "    reti").unwrap();
        }
        if let Some(saved_asm) = reent_saved_asm {
            let body_asm = std::mem::replace(&mut self.asm, saved_asm);
            if let Some(mut eff_rf) = self.layout.reentrant_frames.get(&fid).cloned() {
                if self.reentrant_param_bytes(func) == 0 {
                    let body_items = crate::lir::parse_lir(&body_asm);
                    let mut touches_data = false;
                    let mut touches_xdata = false;
                    let d_lo = eff_rf.data_base as u16;
                    let d_hi = d_lo + eff_rf.data_size;
                    for item in &body_items {
                        if let crate::lir::Mcs51Item::Inst(inst) = item {
                            match inst {
                                crate::lir::Mcs51Inst::MovADirect(a)
                                | crate::lir::Mcs51Inst::MovDirectA(a)
                                | crate::lir::Mcs51Inst::MovRnDirect(_, a)
                                | crate::lir::Mcs51Inst::MovDirectRn(a, _)
                                | crate::lir::Mcs51Inst::MovDirectImm(a, _)
                                | crate::lir::Mcs51Inst::DjnzDirect { direct: a, .. } => {
                                    let v = *a as u16;
                                    if v >= d_lo && v < d_hi {
                                        touches_data = true;
                                    }
                                }
                                crate::lir::Mcs51Inst::MovDirectDirect(d, s) => {
                                    let dv = *d as u16;
                                    let sv = *s as u16;
                                    if (dv >= d_lo && dv < d_hi) || (sv >= d_lo && sv < d_hi) {
                                        touches_data = true;
                                    }
                                }
                                crate::lir::Mcs51Inst::MovxADptr
                                | crate::lir::Mcs51Inst::MovxDptrA
                                | crate::lir::Mcs51Inst::MovxDptr1IncA => {
                                    touches_xdata = true;
                                }
                                crate::lir::Mcs51Inst::Raw { mnem, ops } => {
                                    if mnem == "movx" {
                                        touches_xdata = true;
                                    }
                                    for op in ops {
                                        let u = op.trim().to_ascii_uppercase();
                                        if u.contains("@R0") || u.contains("@R1") {
                                            touches_data = true;
                                        }
                                        if let Some(hex) = u.strip_prefix("0X")
                                            && let Ok(v) = u16::from_str_radix(hex, 16)
                                            && v >= d_lo
                                            && v < d_hi
                                        {
                                            touches_data = true;
                                        }
                                    }
                                }
                                _ => {}
                            }
                        }
                    }
                    if !touches_data {
                        eff_rf.data_size = 0;
                    }
                    if !touches_xdata {
                        eff_rf.xdata_size = 0;
                    }
                }
                self.emit_reentrant_prologue_with(func, &eff_rf);
                for line in body_asm.lines() {
                    if line.trim() == "; __REENT_EPILOGUE__" {
                        self.emit_reentrant_epilogue_with(func, &eff_rf);
                    } else {
                        writeln!(self.asm, "{line}").unwrap();
                    }
                }
            } else {
                self.asm.push_str(&body_asm);
            }
        }
        Ok(())
    }
}
