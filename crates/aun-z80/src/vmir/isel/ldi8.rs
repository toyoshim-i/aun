//! Planning of unrolled `ldi` runs for constant-stride 2D block copies.

use super::*;

impl<'a> IselCtx<'a> {
    pub(super) fn ldi8_duff_template(lbl: &str) -> String {
        format!(
            "jp (iy)\n{lbl}:\n{}\njp pe, {lbl}",
            crate::loop_opt::ldi_run_template(8)
        )
    }

    pub(super) fn try_hoist_ldi8_iy(
        &mut self,
        outer_hdr: BlockId,
        outer_body: &std::collections::BTreeSet<BlockId>,
        inv_cnt_slot: SlotId,
        uid: &mut usize,
        hoists: &mut Vec<Ldi8HoistPlan>,
    ) -> Option<(String, VReg)> {
        let lbl = format!("__aun_ldi8_2d_{}_{}", self.func.id, *uid);
        let mut pre_insts = Vec::with_capacity(10);
        let a0 = self.vmir.new_vreg(RegClass::Acc8);
        if let Some(&cnt_v) = self.slot_vreg.get(&inv_cnt_slot) {
            pre_insts.push(VmirInst::Mov8 {
                dst: a0,
                src: cnt_v,
            });
        } else if let Some(&fsid) = self.slot_frame.get(&inv_cnt_slot) {
            pre_insts.push(VmirInst::LoadFrame8 {
                dst: a0,
                slot: fsid,
                offset: 0,
            });
        } else {
            return None;
        }
        *uid += 1;
        let a1 = self.vmir.new_vreg(RegClass::Acc8);
        pre_insts.push(VmirInst::Neg { dst: a1, src: a0 });
        let a2 = self.emit_alu8_acc(AluOp8::And, a1, VOp8::Imm(7), &mut pre_insts);
        let a3 = self.emit_alu8_acc(AluOp8::Add, a2, VOp8::VReg(a2), &mut pre_insts);
        let (z_hi, lo_g) = (
            self.vmir.new_vreg(RegClass::Gpr8),
            self.emit_mov8_to(a3, RegClass::Gpr8, &mut pre_insts),
        );
        pre_insts.push(VmirInst::Const8 { dst: z_hi, val: 0 });
        let off16 = self.vmir.new_vreg(RegClass::BcDe16);
        pre_insts.push(VmirInst::PairJoin {
            dst: off16,
            hi: z_hi,
            lo: lo_g,
        });
        let iy_v = self.vmir.new_vreg(RegClass::Fixed16(PhysReg16::IY));
        pre_insts.push(VmirInst::Const16 {
            dst: iy_v,
            val: SymExpr::Sym(lbl.clone()),
        });
        pre_insts.push(VmirInst::Add16 {
            dst: iy_v,
            lhs: iy_v,
            rhs: off16,
        });
        let (v_pre, v_hdr) = (self.alloc_vbid(), self.bb_map[&outer_hdr]);
        hoists.push(Ldi8HoistPlan {
            v_hdr,
            v_pre,
            outer_body: outer_body.clone(),
            pre_block: VmirBlock {
                id: v_pre,
                label: None,
                insts: pre_insts,
                term: VmirTerm::Jump(v_hdr),
            },
        });
        Some((lbl, iy_v))
    }

    /// Plans `#885` 8x `ldi` slides for `#[unroll]` 2D `ldir` loops (hoisting `IY` entry setup
    /// into an outer-loop preheader when `IY` is available and the inner `u8` count is invariant).
    #[allow(clippy::type_complexity)]
    pub(super) fn plan_unrolled_2d_ldi8(
        &mut self,
        mir_cfg: &aun_ir::cfg::Cfg,
        rpo_blocks: &HashSet<BlockId>,
        fn_consts: &HashMap<ValueId, i64>,
        bcl_by_hdr: &HashMap<BlockId, usize>,
        clamp_skip_blocks: &HashSet<BlockId>,
    ) -> (
        Vec<Ldi8HoistPlan>,
        HashMap<(usize, usize), (String, VReg)>,
        HashMap<BlockId, Ldi8BclSite>,
    ) {
        let (mut hoists, mut asm_sites, mut bcl_sites) =
            (Vec::new(), HashMap::new(), HashMap::new());
        if !self.func.unroll_hints.values().any(|&p| p > 0) {
            return (hoists, asm_sites, bcl_sites);
        }
        let val_load_slot: HashMap<ValueId, SlotId> = self
            .func
            .blocks
            .iter()
            .flat_map(|bb| &bb.insts)
            .filter_map(|i| match i {
                IrInst::LoadLocal { dst, slot, ty } if self.program.type_size(ty) == 1 => {
                    Some((*dst, *slot))
                }
                _ => None,
            })
            .collect();
        let bb_index: HashMap<BlockId, usize> = self
            .func
            .blocks
            .iter()
            .enumerate()
            .map(|(i, bb)| (bb.id, i))
            .collect();
        let (entry_id, mut uid, mut claimed) = (self.func.blocks[0].id, 0usize, HashSet::new());

        for lp in mir_cfg.natural_loops() {
            if !claimed.insert(lp.header)
                || lp.header == entry_id
                || !rpo_blocks.contains(&lp.header)
                || clamp_skip_blocks.contains(&lp.header)
                || !lp
                    .body
                    .iter()
                    .any(|b| self.func.unroll_hints.get(b).is_some_and(|&p| p > 0))
                || !mir_cfg
                    .preds(lp.header)
                    .iter()
                    .any(|p| rpo_blocks.contains(p) && !lp.body.contains(p))
            {
                continue;
            }
            let (mut written, mut ldir_asms, mut bcl_cands, mut ok) =
                (HashSet::new(), Vec::new(), Vec::new(), true);
            for &bid in &lp.body {
                if let Some(&bcl_idx) = bcl_by_hdr.get(&bid)
                    && bid != lp.header
                {
                    if self.fa.byte_copy_loops[bcl_idx].is_u8_cnt {
                        bcl_cands.push(bid);
                    }
                    continue;
                }
                let Some(&bi) = bb_index.get(&bid) else {
                    continue;
                };
                for (ii, inst) in self.func.blocks[bi].insts.iter().enumerate() {
                    match inst {
                        IrInst::StoreLocal { slot, .. } => {
                            written.insert(*slot);
                        }
                        IrInst::Call { .. }
                        | IrInst::CallIndirect { .. }
                        | IrInst::ExternCall { .. }
                        | IrInst::StateDispatch { .. }
                        | IrInst::StateTransition { .. } => {
                            ok = false;
                            break;
                        }
                        IrInst::InlineAsm(asm) => {
                            let has_r = |n: &str| {
                                asm.inputs.iter().any(|(r, _, _)| r.eq_ignore_ascii_case(n))
                            };
                            let u8_ldir = asm.template.trim() == "ldir"
                                && asm.outputs.is_empty()
                                && asm.dst.is_none()
                                && asm.inputs.len() == 4
                                && has_r("hl")
                                && has_r("de")
                                && asm.inputs.iter().any(|(r, v, _)| {
                                    r.eq_ignore_ascii_case("b") && fn_consts.get(v) == Some(&0)
                                });
                            if !u8_ldir {
                                ok = false;
                                break;
                            }
                            if let Some((_, cv, _)) = asm
                                .inputs
                                .iter()
                                .find(|(r, _, _)| r.eq_ignore_ascii_case("c"))
                                && let Some(&cs) = val_load_slot.get(cv)
                            {
                                ldir_asms.push((bi, ii, cs));
                            }
                        }
                        _ => {}
                    }
                }
                if !ok {
                    break;
                }
            }
            if !ok {
                continue;
            }
            let is_inv = |s: SlotId| {
                !written.contains(&s)
                    && !self
                        .fa
                        .escaped_locals
                        .get(s as usize)
                        .copied()
                        .unwrap_or(true)
            };
            if self.can_use_iy && ldir_asms.len() == 1 && bcl_cands.is_empty() {
                let (abi, aii, inv) = ldir_asms[0];
                if is_inv(inv)
                    && let Some(site) =
                        self.try_hoist_ldi8_iy(lp.header, &lp.body, inv, &mut uid, &mut hoists)
                {
                    asm_sites.insert((abi, aii), site);
                }
            } else if bcl_cands.len() == 1 && ldir_asms.is_empty() {
                let bcl_hdr = bcl_cands[0];
                let bcl = &self.fa.byte_copy_loops[bcl_by_hdr[&bcl_hdr]];
                let (mut const_cnt, mut inv_cand, mut mixed) = (None, None, false);
                for &bid in &lp.body {
                    if bid == bcl.hdr_bb || bid == bcl.step_bb {
                        continue;
                    }
                    let Some(&bi) = bb_index.get(&bid) else {
                        continue;
                    };
                    for inst in &self.func.blocks[bi].insts {
                        let IrInst::StoreLocal { slot, val, .. } = inst else {
                            continue;
                        };
                        if *slot != bcl.cnt_slot {
                            continue;
                        }
                        if let Some(&c) = fn_consts.get(val)
                            && (1..=255).contains(&c)
                        {
                            let k = c as u16;
                            mixed |= inv_cand.is_some() || const_cnt.is_some_and(|p| p != k);
                            const_cnt = Some(k);
                        } else if let Some(&ss) = val_load_slot.get(val)
                            && ss != bcl.cnt_slot
                            && is_inv(ss)
                        {
                            mixed |= const_cnt.is_some() || inv_cand.is_some_and(|p| p != ss);
                            inv_cand = Some(ss);
                        } else {
                            mixed = true;
                        }
                    }
                }
                if mixed {
                    continue;
                }
                if let Some(count) = const_cnt {
                    let lbl = format!("__aun_ldi8_2d_{}_{}", self.func.id, uid);
                    uid += 1;
                    bcl_sites.insert(bcl_hdr, Ldi8BclSite::ConstCount { lbl, count });
                } else if self.can_use_iy
                    && let Some(inv) = inv_cand
                    && let Some((lbl, iy_v)) =
                        self.try_hoist_ldi8_iy(lp.header, &lp.body, inv, &mut uid, &mut hoists)
                {
                    bcl_sites.insert(bcl_hdr, Ldi8BclSite::HoistedIy { lbl, iy_v });
                }
            }
        }
        (hoists, asm_sites, bcl_sites)
    }
}
