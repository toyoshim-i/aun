use super::super::runtime::emit_port_write_op;
use super::super::{EmitCtx, HlBase, fmt_uchiguri_mem};
use super::clamp::{detect_abs_diff_u8, detect_clamp16_to_u8};
use super::prepass::*;
use crate::lir::builder as b;
use crate::lir::{Reg8, Reg16};
use crate::regalloc::{RegLoc, RegMask};
use aun_ir::*;
use std::collections::{BTreeSet, HashMap, HashSet};

pub(super) type CountdownBranch = (usize, SlotId, RegLoc, BlockId, BlockId);

pub(super) struct FuncBodyEnv<'b> {
    pub(super) fname: &'b str,
    pub(super) fn_clobber_mask: RegMask,
    pub(super) save_iy: bool,
    pub(super) nonneg_ix_blocks: &'b HashMap<BlockId, i8>,
    pub(super) countdown_branches: &'b [Option<CountdownBranch>],
    pub(super) fn_consts: &'b HashMap<ValueId, i64>,
    pub(super) entry_hl_ptr: Option<(HlBase, i32)>,
}

impl<'a> EmitCtx<'a> {
    pub(super) fn emit_function_body(&mut self, env: FuncBodyEnv<'_>) -> Result<(), String> {
        let fname = env.fname;
        let fn_clobber_mask = env.fn_clobber_mask;
        let save_iy = env.save_iy;
        let nonneg_ix_blocks = env.nonneg_ix_blocks;
        let countdown_branches = env.countdown_branches;
        let fn_consts = env.fn_consts;
        let program = self.program;
        let func = self.func;
        let fa = self.fa;
        let layout = self.layout;
        let body_save_ix = self.body_save_ix;
        let fused_cmp_dsts = &fa.fused_cmp_dsts;
        let bcl_by_hdr: HashMap<BlockId, &crate::analysis::ByteCopyLoop> =
            fa.byte_copy_loops.iter().map(|b| (b.hdr_bb, b)).collect();
        let bcl_skip_steps: HashSet<BlockId> = fa
            .byte_copy_loops
            .iter()
            .filter(|b| b.step_bb != b.hdr_bb)
            .map(|b| b.step_bb)
            .collect();
        let mut bcl_spill_tramps: Vec<(String, SlotId, BlockId)> = Vec::new();

        let scan_loops = detect_scan_loops(
            program,
            func,
            fa,
            &layout.slot_addrs,
            countdown_branches,
            fn_consts,
        );
        let mut scan_by_preheader: HashMap<usize, usize> = HashMap::new();
        let mut scan_by_header: HashMap<usize, usize> = HashMap::new();
        let mut scan_by_latch: HashMap<usize, usize> = HashMap::new();
        let mut scan_by_cold_end: HashMap<usize, usize> = HashMap::new();
        let mut scan_block_to_loop: HashMap<BlockId, usize> = HashMap::new();
        let mut scan_reenter_referenced: HashSet<usize> = HashSet::new();
        for (si, sl) in scan_loops.iter().enumerate() {
            scan_by_preheader.insert(sl.preheader_bi, si);
            scan_by_header.insert(sl.header_bi, si);
            scan_by_latch.insert(sl.latch_bi, si);
            for &cid in &sl.cold_region {
                scan_block_to_loop.insert(cid, si);
            }
        }

        let mut bb_order = compute_bb_order(func, &scan_loops, self.program.fn_opt_goal(func.id));
        bb_order.retain(|&idx| !bcl_skip_steps.contains(&func.blocks[idx].id));
        let loop_bbs: HashSet<BlockId> = aun_ir::cfg::Cfg::build(func)
            .natural_loops()
            .iter()
            .flat_map(|lp| lp.body.iter().copied())
            .collect();
        let inner_reg = fa.ix_inner_region.as_ref().filter(|r| !r.use_iy);
        let inner_bbs_ref = inner_reg.map(|r| &r.inner_bbs);
        let pure_exits_ref = inner_reg.map(|r| &r.pure_exit_bbs);
        let resolve_edge_target =
            |src_bi: usize, src_id: BlockId, target: BlockId| -> (String, bool) {
                if let Some(reg) = inner_reg {
                    if reg.inner_bbs.contains(&src_id) && reg.mixed_exit_bbs.contains(&target) {
                        return (format!("{fname}_ixpop_{target}"), true);
                    }
                    if reg.pre_bb_idx == src_bi {
                        if matches!(reg.kind, crate::analysis::IxInnerKind::LocalSlot { .. })
                            && reg.pre_branch_skip_bb == Some(target)
                        {
                            return (format!("{fname}_ixpop_{target}"), true);
                        }
                        if matches!(reg.kind, crate::analysis::IxInnerKind::StaticElem(_))
                            && reg.pre_branch_skip_bb.is_some()
                            && target == reg.header_id
                        {
                            return (format!("{fname}_ixpush_{target}"), true);
                        }
                    }
                }
                (format!("{fname}_bb{target}"), false)
            };
        let mut bb_preds: HashMap<BlockId, Vec<BlockId>> = HashMap::new();
        for &bi in &bb_order {
            let src_id = func.blocks[bi].id;
            func.blocks[bi].term.for_each_succ(|t| {
                let entry = bb_preds.entry(t).or_default();
                if !entry.contains(&src_id) {
                    entry.push(src_id);
                }
            });
        }
        let mut clamp_forbidden: HashSet<BlockId> = HashSet::new();
        clamp_forbidden.extend(bcl_by_hdr.keys().copied());
        clamp_forbidden.extend(bcl_skip_steps.iter().copied());
        for sl in &scan_loops {
            clamp_forbidden.insert(func.blocks[sl.preheader_bi].id);
            clamp_forbidden.insert(sl.header_id);
            clamp_forbidden.insert(sl.latch_id);
        }
        for (bi, cb) in countdown_branches.iter().enumerate() {
            if cb.is_some() {
                clamp_forbidden.insert(func.blocks[bi].id);
            }
        }
        let mut bb_preds_done_uses: HashMap<ValueId, usize> = HashMap::new();
        for bb in &func.blocks {
            for inst in &bb.insts {
                inst.for_each_use(|v| *bb_preds_done_uses.entry(v).or_default() += 1);
            }
            bb.term
                .for_each_use(|v| *bb_preds_done_uses.entry(v).or_default() += 1);
        }
        let mut clamp16_plans =
            detect_clamp16_to_u8(program, func, fa, fn_consts, &bb_preds, &clamp_forbidden);
        // #624: Allow 16-bit-to-u8 clamps strictly inside a `scan_loops` cold_region,
        // rejecting only plans that would straddle a cold_region boundary (e.g. jumping
        // directly to `sl.latch_id` and bypassing `__scan_reenter`).
        clamp16_plans.retain(|&head_id, plan| {
            let head_loop = scan_block_to_loop.get(&head_id).copied();
            if plan
                .skip_blocks
                .iter()
                .any(|sb| scan_block_to_loop.get(sb).copied() != head_loop)
            {
                return false;
            }
            if let super::clamp::Clamp16Sink::StoreLocal { join_bb, .. } = plan.sink
                && scan_block_to_loop.get(&join_bb).copied() != head_loop
            {
                return false;
            }
            true
        });
        if !clamp16_plans.is_empty() {
            let clamp_skip_bbs: HashSet<BlockId> = clamp16_plans
                .values()
                .flat_map(|p| p.skip_blocks.iter().copied())
                .collect();
            bb_order.retain(|&idx| !clamp_skip_bbs.contains(&func.blocks[idx].id));
        }
        let mut abs_diff_forbidden = clamp_forbidden.clone();
        for (head_id, p) in &clamp16_plans {
            abs_diff_forbidden.insert(*head_id);
            abs_diff_forbidden.extend(p.skip_blocks.iter().copied());
        }
        let mut abs_diff_plans = detect_abs_diff_u8(func, fa, &bb_preds, &abs_diff_forbidden);
        abs_diff_plans.retain(|&head_id, plan| {
            let head_loop = scan_block_to_loop.get(&head_id).copied();
            if plan
                .skip_blocks
                .iter()
                .any(|sb| scan_block_to_loop.get(sb).copied() != head_loop)
            {
                return false;
            }
            if let super::clamp::Clamp16Sink::StoreLocal { join_bb, .. } = plan.sink
                && scan_block_to_loop.get(&join_bb).copied() != head_loop
            {
                return false;
            }
            true
        });
        if !abs_diff_plans.is_empty() {
            let ad_skip_bbs: HashSet<BlockId> = abs_diff_plans
                .values()
                .flat_map(|p| p.skip_blocks.iter().copied())
                .collect();
            bb_order.retain(|&idx| !ad_skip_bbs.contains(&func.blocks[idx].id));
        }
        // Find the last block in `bb_order` (after clamp block absorption) belonging to each scan
        // loop's `cold_region` so `__scan_reenter` is emitted right after it (#624).
        for (si, sl) in scan_loops.iter().enumerate() {
            if sl.reenters_latch
                && let Some(last_pos) = bb_order
                    .iter()
                    .rposition(|&bi| sl.cold_region.contains(&func.blocks[bi].id))
            {
                scan_by_cold_end.insert(bb_order[last_pos], si);
            }
        }
        let mut bb_exit_hl_ptr: HashMap<BlockId, Option<(HlBase, i32)>> = HashMap::new();
        let mut bb_exit_a_val: HashMap<BlockId, Option<ValueId>> = HashMap::new();

        for (order_pos, &bb_idx) in bb_order.iter().enumerate() {
            let bb = &func.blocks[bb_idx];
            self.cur_bb_in_loop = loop_bbs.contains(&bb.id);
            self.asm
                .emit_item(crate::lir::LirItem::Label(format!("{}_bb{}", fname, bb.id)))
                .unwrap();
            if pure_exits_ref.is_some_and(|exits| exits.contains(&bb.id)) {
                emit_inst!(self.asm, Pop, b::r16(Reg16::IX)).unwrap();
            }
            let next_bb_id = bb_order.get(order_pos + 1).map(|&idx| func.blocks[idx].id);

            if let Some(&bcl) = bcl_by_hdr.get(&bb.id) {
                if bcl.sentinel.is_none() {
                    let bcl_fast = func.is_hot
                        || func.unroll_hints.get(&bcl.hdr_bb).is_some_and(|&p| p > 0)
                        || func.unroll_hints.get(&bcl.step_bb).is_some_and(|&p| p > 0)
                        || !func.unroll_hints.is_empty()
                            && func.unroll_hints.values().any(|&p| p > 0)
                            && !self.cur_bb_in_loop;
                    if bcl_fast {
                        // #873 / #880: Computed-entry 8x `ldi` + `jp pe` Duff's device slide (17.25 T/B).
                        // Prefix with `__aun_ldi8_` so stack_depth exempts its internal `jp (iy)`.
                        let uid = self.label_counter;
                        self.label_counter += 1;
                        let lbl = format!("__aun_ldi8_bcl_{}_{}", func.id, uid);
                        self.asm
                            .emit_region(crate::lir::LirRegion::AsmBegin)
                            .unwrap();
                        for inst in [
                            crate::lir::LirInst::Push(Reg16::DE),
                            crate::lir::LirInst::Ld8 {
                                dst: Reg8::A,
                                src: crate::lir::Op8::Reg(Reg8::C),
                            },
                            crate::lir::LirInst::Neg,
                            crate::lir::LirInst::Alu8 {
                                op: crate::lir::AluOp8::And,
                                src: crate::lir::Op8::Imm(7),
                            },
                            crate::lir::LirInst::Alu8 {
                                op: crate::lir::AluOp8::Add,
                                src: crate::lir::Op8::Reg(Reg8::A),
                            },
                            crate::lir::LirInst::Ld8 {
                                dst: Reg8::E,
                                src: crate::lir::Op8::Reg(Reg8::A),
                            },
                            crate::lir::LirInst::Ld8 {
                                dst: Reg8::D,
                                src: crate::lir::Op8::Imm(0),
                            },
                            crate::lir::LirInst::Ld16Imm {
                                dst: Reg16::IY,
                                val: crate::lir::SymExpr::Sym(lbl.clone()),
                            },
                            crate::lir::LirInst::Add16 {
                                dst: Reg16::IY,
                                src: Reg16::DE,
                            },
                            crate::lir::LirInst::Pop(Reg16::DE),
                            crate::lir::LirInst::JpInd(Reg16::IY),
                        ] {
                            self.asm.emit_instruction(inst).unwrap();
                        }
                        self.asm
                            .emit_item(crate::lir::LirItem::Label(lbl.clone()))
                            .unwrap();
                        for _ in 0..8 {
                            self.asm.emit_instruction(crate::lir::LirInst::Ldi).unwrap();
                        }
                        self.asm
                            .emit_instruction(crate::lir::LirInst::Jp {
                                cond: Some(crate::lir::Cond::PE),
                                target: lbl,
                            })
                            .unwrap();
                        self.asm.emit_region(crate::lir::LirRegion::AsmEnd).unwrap();
                    } else {
                        // Sentinel-free contiguous byte copy: single 2-byte `ldir` (#412)!
                        emit_inst!(self.asm, Ldir).unwrap();
                    }
                } else {
                    emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::mem(b::r16(Reg16::HL))).unwrap();
                    if let Some((sval, exit_on_eq)) = bcl.sentinel {
                        if sval == 0 {
                            emit_inst!(self.asm, Or, b::r8(Reg8::A)).unwrap();
                        } else {
                            emit_inst!(self.asm, Cp, b::arg(&sval)).unwrap();
                        }
                        let exit_s = bcl.exit_sentinel_bb.unwrap();
                        let cc = if exit_on_eq { "z" } else { "nz" };
                        if bcl.dst_live_out {
                            let spill_lbl = self.fresh_label("bcl_exit");
                            emit_inst!(self.asm, Jp, b::arg(&cc), b::arg(&spill_lbl)).unwrap();
                            bcl_spill_tramps.push((spill_lbl, bcl.dst_slot, exit_s));
                        } else {
                            emit_inst!(
                                self.asm,
                                Jp,
                                b::arg(&cc),
                                b::symbol(format!("{}_bb{}", fname, exit_s))
                            )
                            .unwrap();
                        }
                    }
                    emit_inst!(self.asm, Ld, b::mem(b::r16(Reg16::DE)), b::r8(Reg8::A)).unwrap();
                    emit_inst!(self.asm, Inc, b::r16(Reg16::HL)).unwrap();
                    let inc_e =
                        bcl.inc_e_fixed || (bcl.inc_e_ram_global && !self.opts.relocatable_ram);
                    if inc_e {
                        emit_inst!(self.asm, Inc, b::r8(Reg8::E)).unwrap();
                    } else {
                        emit_inst!(self.asm, Inc, b::r16(Reg16::DE)).unwrap();
                    }
                    if bcl.is_u8_cnt {
                        emit_inst!(
                            self.asm,
                            Djnz,
                            b::symbol(format!("{}_bb{}", fname, bcl.hdr_bb))
                        )
                        .unwrap();
                    } else {
                        emit_inst!(self.asm, Dec, b::r16(Reg16::BC)).unwrap();
                        emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::B)).unwrap();
                        emit_inst!(self.asm, Or, b::r8(Reg8::C)).unwrap();
                        emit_inst!(
                            self.asm,
                            Jp,
                            b::symbol("nz".to_string()),
                            b::symbol(format!("{}_bb{}", fname, bcl.hdr_bb))
                        )
                        .unwrap();
                    }
                }
                if bcl.dst_live_out {
                    let dst_mem = fmt_uchiguri_mem(
                        layout.ram_base,
                        layout.slot_addrs[&(func.id, bcl.dst_slot)],
                    );
                    emit_inst!(self.asm, Ld, b::arg(&dst_mem), b::r16(Reg16::DE)).unwrap();
                }
                if next_bb_id != Some(bcl.exit_bound_bb) {
                    emit_inst!(
                        self.asm,
                        Jp,
                        b::symbol(format!("{}_bb{}", fname, bcl.exit_bound_bb))
                    )
                    .unwrap();
                }
                bb_exit_hl_ptr.insert(bb.id, None);
                continue;
            }

            if let Some(&si) = scan_by_header.get(&bb_idx) {
                let sl = &scan_loops[si];
                self.reset_bb(None, bb.id);
                emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::mem(b::r16(Reg16::HL))).unwrap();
                match sl.cmp_imm {
                    None | Some(0) => {
                        emit_inst!(self.asm, Or, b::r8(Reg8::A)).unwrap();
                    }
                    Some(k) => {
                        emit_inst!(self.asm, Cp, b::arg(&k)).unwrap();
                    }
                }
                let cold_entry = if sl.needs_cold_save {
                    format!("__scan_cold_save_{fname}_{}", sl.header_id)
                } else {
                    format!("{fname}_bb{}", sl.cold_id)
                };
                emit_inst!(self.asm, Jp, b::arg(&sl.jp_cc_to_cold), b::arg(&cold_entry)).unwrap();
                if next_bb_id != Some(sl.latch_id) {
                    emit_inst!(
                        self.asm,
                        Jp,
                        b::symbol(format!("{}_bb{}", fname, sl.latch_id))
                    )
                    .unwrap();
                }
                bb_exit_hl_ptr.insert(bb.id, None);
                continue;
            }

            if let Some(&si) = scan_by_latch.get(&bb_idx) {
                let sl = &scan_loops[si];
                self.reset_bb(None, bb.id);
                emit_inst!(self.asm, Add, b::r16(Reg16::HL), b::r16(Reg16::DE)).unwrap();
                match sl.countdown_reg {
                    RegLoc::B => {
                        emit_inst!(
                            self.asm,
                            Djnz,
                            b::symbol(format!("{}_bb{}", fname, sl.header_id))
                        )
                        .unwrap();
                    }
                    RegLoc::C => {
                        emit_inst!(self.asm, Dec, b::r8(Reg8::C)).unwrap();
                        emit_inst!(
                            self.asm,
                            Jp,
                            b::symbol("nz".to_string()),
                            b::symbol(format!("{}_bb{}", fname, sl.header_id))
                        )
                        .unwrap();
                    }
                    RegLoc::BC | RegLoc::DE | RegLoc::D | RegLoc::E => unreachable!(),
                }
                if next_bb_id != Some(sl.exit_id) {
                    emit_inst!(
                        self.asm,
                        Jp,
                        b::symbol(format!("{}_bb{}", fname, sl.exit_id))
                    )
                    .unwrap();
                }
                if sl.needs_cold_save {
                    self.asm
                        .emit_item(crate::lir::LirItem::Label(format!(
                            "__scan_cold_save_{}_{}",
                            fname, sl.header_id
                        )))
                        .unwrap();
                    emit_scan_hl_sub_field_off(self.asm, sl.field_off);
                    if sl.ptr_is_ix {
                        emit_inst!(self.asm, Push, b::r16(Reg16::HL)).unwrap();
                        emit_inst!(self.asm, Pop, b::r16(Reg16::IX)).unwrap();
                    } else {
                        let mem = fmt_uchiguri_mem(layout.ram_base, sl.ptr_addr);
                        emit_inst!(self.asm, Ld, b::arg(&mem), b::r16(Reg16::HL)).unwrap();
                    }
                    if next_bb_id != Some(sl.cold_id) {
                        emit_inst!(
                            self.asm,
                            Jp,
                            b::symbol(format!("{}_bb{}", fname, sl.cold_id))
                        )
                        .unwrap();
                    }
                }
                bb_exit_hl_ptr.insert(bb.id, None);
                continue;
            }

            // Detect countdown loop latch (`slot = slot - 1; slot != 0 -> branch then_bb / else_bb`)
            // where `slot` is allocated to `B`, `C`, or `BC` so we can lower directly to `djnz` / `dec r; jp nz` / `dec bc; ld a, b; or c; jp nz`.
            let countdown_branch = countdown_branches[bb_idx];

            // Detect fused Compare + Branch at the end of the basic block!
            let clamp16_plan = clamp16_plans.get(&bb.id);
            let abs_diff_plan = abs_diff_plans.get(&bb.id);
            let fused_cmp_branch = if clamp16_plan.is_some()
                || abs_diff_plan.is_some()
                || countdown_branch.is_some()
            {
                None
            } else if let Terminator::Branch {
                cond,
                then_bb,
                else_bb,
            } = bb.term
                && !resolve_edge_target(bb_idx, bb.id, then_bb).1
                && !resolve_edge_target(bb_idx, bb.id, else_bb).1
                && let Some(IrInst::BinOp {
                    dst,
                    op,
                    ty,
                    lhs,
                    rhs,
                    ..
                }) = bb.insts.last()
                && *dst == cond
                && fused_cmp_dsts.contains(dst)
            {
                Some((*dst, *op, ty.clone(), *lhs, *rhs, then_bb, else_bb))
            } else {
                None
            };

            let inst_count = if let Some((skip_from, _, _, _, _)) = countdown_branch {
                skip_from
            } else if fused_cmp_branch.is_some() {
                bb.insts.len() - 1
            } else {
                bb.insts.len()
            };

            self.reset_bb(nonneg_ix_blocks.get(&bb.id).copied(), bb.id);
            if bb_idx == 0 {
                if bb_preds.get(&bb.id).is_none_or(|p| p.is_empty()) {
                    self.hl_ptr = env.entry_hl_ptr;
                }
            } else if let Some(preds) = bb_preds.get(&bb.id)
                && !preds.is_empty()
                && preds.iter().all(|p| bb_exit_hl_ptr.contains_key(p))
            {
                let first = bb_exit_hl_ptr[&preds[0]];
                if first.is_some() && preds[1..].iter().all(|p| bb_exit_hl_ptr[p] == first) {
                    self.hl_ptr = first;
                }
            }
            // Forward `A` across a single-predecessor fused 8-bit `cp` branch when this block's
            // first non-const instruction consumes that exact value directly in `A` (#951).
            if bb_idx != 0
                && let Some(preds) = bb_preds.get(&bb.id)
                && let [pred_id] = preds.as_slice()
                && let Some(&Some(av)) = bb_exit_a_val.get(pred_id)
                && !self.val_in_reg.contains_key(&av)
                && !self.const_vals.contains_key(&av)
            {
                let first_non_const = bb.insts[..inst_count].iter().enumerate().find(|(ii, i)| {
                    !self.fused_skip_insts.contains(&(bb_idx, *ii))
                        && !matches!(i, IrInst::ConstInt { .. } | IrInst::ConstBool { .. })
                });
                let first_uses_av_in_a = first_non_const.is_some_and(|(_, inst)| {
                    matches!(
                        inst,
                        IrInst::BinOp {
                            op: IrBinOp::Add
                                | IrBinOp::Sub
                                | IrBinOp::BitAnd
                                | IrBinOp::BitOr
                                | IrBinOp::BitXor,
                            ty,
                            lhs,
                            rhs,
                            ..
                        } if program.type_size(ty) == 1
                            && *lhs == av
                            && self.const_vals.contains_key(rhs)
                    )
                });
                let used_again_later = first_non_const.is_some_and(|(fi, _)| {
                    bb.insts[fi + 1..inst_count].iter().any(|i| i.uses_val(av))
                        || matches!(
                            bb.term,
                            Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. }
                                if v == av
                        )
                });
                if first_uses_av_in_a && !used_again_later {
                    self.entry_a_val = Some(av);
                }
            }
            self.iy_bb_ptr_target = fa.iy_bb_ptrs.get(&bb_idx).copied();
            let in_inner_ix_region = inner_bbs_ref.is_some_and(|inner| inner.contains(&bb.id));
            self.cur_bb_is_tail_return_none = matches!(bb.term, Terminator::Return(None))
                && func.interrupt_source.is_none()
                && !in_inner_ix_region
                && inst_count == bb.insts.len();
            self.cur_bb_inst_len = inst_count;

            let scan_skip_ii = scan_by_preheader
                .get(&bb_idx)
                .and_then(|&si| scan_loops[si].preheader_ix_init.map(|(ii, _)| ii));
            let mut ext_skipped: HashSet<usize> = HashSet::new();
            if let Some(ii) = scan_skip_ii {
                ext_skipped.insert(ii);
            }
            if let Some(p) = clamp16_plan {
                ext_skipped.extend(p.skip_head_insts.iter().copied());
            }
            if let Some(p) = abs_diff_plan {
                ext_skipped.extend(p.skip_head_insts.iter().copied());
            }
            let bit_rmw_plans = self.detect_block_bool_bit_rmws(
                bb_idx,
                &bb.insts[..inst_count],
                &bb_preds_done_uses,
                &ext_skipped,
            );
            self.last_folded_dyn_bank = None;
            for (inst_idx, inst) in bb.insts[..inst_count].iter().enumerate() {
                if self.fused_skip_insts.contains(&(bb_idx, inst_idx))
                    || ext_skipped.contains(&inst_idx)
                    || bit_rmw_plans.skip_insts.contains(&inst_idx)
                {
                    continue;
                }
                if let Some(rmw_plan) = bit_rmw_plans.emit_at_store.get(&inst_idx) {
                    self.last_folded_dyn_bank = None;
                    self.emit_bool_bit_rmw(rmw_plan);
                    continue;
                }
                if !matches!(
                    inst,
                    IrInst::BankEnter { .. }
                        | IrInst::BankExit { .. }
                        | IrInst::AddrGlobal { .. }
                        | IrInst::ConstInt { .. }
                        | IrInst::StorePtr { .. }
                ) {
                    self.last_folded_dyn_bank = None;
                }
                self.emit_inst(bb_idx, inst_idx, inst)?;
            }

            if let Some(plan) = clamp16_plan {
                self.emit_clamp16_to_u8(
                    plan,
                    fname,
                    next_bb_id,
                    fn_clobber_mask,
                    save_iy,
                    in_inner_ix_region,
                );
                bb_exit_hl_ptr.insert(bb.id, None);
                if let Some(&si) = scan_by_cold_end.get(&bb_idx) {
                    let sl = &scan_loops[si];
                    if scan_reenter_referenced.contains(&si) {
                        self.asm
                            .emit_item(crate::lir::LirItem::Label(format!(
                                "__scan_reenter_{}_{}",
                                fname, sl.header_id
                            )))
                            .unwrap();
                    }
                    emit_scan_load_hl_and_de(self.asm, layout.ram_base, sl);
                    emit_inst!(
                        self.asm,
                        Jp,
                        b::symbol(format!("{}_bb{}", fname, sl.latch_id))
                    )
                    .unwrap();
                }
                continue;
            }
            if let Some(plan) = abs_diff_plan {
                self.emit_abs_diff_u8(
                    plan,
                    fname,
                    next_bb_id,
                    fn_clobber_mask,
                    save_iy,
                    in_inner_ix_region,
                );
                bb_exit_hl_ptr.insert(bb.id, None);
                if let Some(&si) = scan_by_cold_end.get(&bb_idx) {
                    let sl = &scan_loops[si];
                    if scan_reenter_referenced.contains(&si) {
                        self.asm
                            .emit_item(crate::lir::LirItem::Label(format!(
                                "__scan_reenter_{}_{}",
                                fname, sl.header_id
                            )))
                            .unwrap();
                    }
                    emit_scan_load_hl_and_de(self.asm, layout.ram_base, sl);
                    emit_inst!(
                        self.asm,
                        Jp,
                        b::symbol(format!("{}_bb{}", fname, sl.latch_id))
                    )
                    .unwrap();
                }
                continue;
            }

            if let Some(&si) = scan_by_preheader.get(&bb_idx) {
                let sl = &scan_loops[si];
                if let Some((_, init_val)) = sl.preheader_ix_init {
                    self.emit_load_hl_from(init_val);
                    emit_scan_field_off_and_de(self.asm, sl);
                } else {
                    emit_scan_load_hl_and_de(self.asm, layout.ram_base, sl);
                }
                if next_bb_id != Some(sl.header_id) {
                    emit_inst!(
                        self.asm,
                        Jp,
                        b::symbol(format!("{}_bb{}", fname, sl.header_id))
                    )
                    .unwrap();
                }
                bb_exit_hl_ptr.insert(bb.id, None);
                continue;
            }

            if let Some((_, _, reg, then_bb, else_bb)) = countdown_branch {
                let (then_lbl, then_redir) = resolve_edge_target(bb_idx, bb.id, then_bb);
                let (else_lbl, else_redir) = resolve_edge_target(bb_idx, bb.id, else_bb);
                match reg {
                    RegLoc::B
                        if !then_redir
                            && can_use_direct_djnz(
                                program, func, &bb_order, order_pos, then_bb,
                            ) =>
                    {
                        emit_inst!(self.asm, Djnz, b::arg(&then_lbl)).unwrap();
                    }
                    RegLoc::B | RegLoc::C | RegLoc::D | RegLoc::E => {
                        let r_ch = reg.reg8_name();
                        emit_inst!(self.asm, Dec, b::arg(&r_ch)).unwrap();
                        emit_inst!(self.asm, Jp, b::symbol("nz".to_string()), b::arg(&then_lbl))
                            .unwrap();
                    }
                    RegLoc::BC => {
                        emit_inst!(self.asm, Dec, b::r16(Reg16::BC)).unwrap();
                        emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::B)).unwrap();
                        emit_inst!(self.asm, Or, b::r8(Reg8::C)).unwrap();
                        emit_inst!(self.asm, Jp, b::symbol("nz".to_string()), b::arg(&then_lbl))
                            .unwrap();
                    }
                    RegLoc::DE => {
                        emit_inst!(self.asm, Dec, b::r16(Reg16::DE)).unwrap();
                        emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::D)).unwrap();
                        emit_inst!(self.asm, Or, b::r8(Reg8::E)).unwrap();
                        emit_inst!(self.asm, Jp, b::symbol("nz".to_string()), b::arg(&then_lbl))
                            .unwrap();
                    }
                }
                if else_redir || next_bb_id != Some(else_bb) {
                    emit_inst!(self.asm, Jp, b::arg(&else_lbl)).unwrap();
                }
                if reg == RegLoc::BC && matches!(self.hl_ptr, Some((HlBase::BcReg, _))) {
                    self.hl_ptr = None;
                }
                bb_exit_hl_ptr.insert(
                    bb.id,
                    if then_redir || else_redir {
                        None
                    } else {
                        self.hl_ptr
                    },
                );
                continue;
            }

            if let Some((dst, op, ty, lhs, rhs, then_bb, else_bb)) = fused_cmp_branch {
                self.emit_fused_cmp_branch(
                    fname,
                    dst,
                    op,
                    &ty,
                    lhs,
                    rhs,
                    (then_bb, else_bb, next_bb_id),
                );
                bb_exit_hl_ptr.insert(bb.id, self.hl_ptr);
                bb_exit_a_val.insert(bb.id, self.last_a_val);
                continue;
            }
            let mut term_exit_hl = None;
            match &bb.term {
                Terminator::Return(Some(v)) => {
                    let ret_sz = program.type_size(&func.ret_ty);
                    match ret_sz {
                        1 => self.emit_load_a_from(*v),
                        2 => self.emit_load_hl_from(*v),
                        4 => self.emit_load_hlde_from(*v),
                        _ => {
                            debug_assert!(false, "unexpected non-unit return size {ret_sz}");
                        }
                    }
                    if save_iy {
                        emit_inst!(self.asm, Pop, b::r16(Reg16::IY)).unwrap();
                    }
                    if in_inner_ix_region {
                        emit_inst!(self.asm, Pop, b::r16(Reg16::IX)).unwrap();
                    }
                    if body_save_ix {
                        emit_inst!(self.asm, Pop, b::r16(Reg16::IX)).unwrap();
                    }
                    self.asm
                        .emit_annotated(
                            b::build(b::Opcode::Ret, vec![]),
                            None,
                            ret_live_annot(ret_sz, fn_clobber_mask),
                        )
                        .unwrap();
                }
                Terminator::Return(None) => {
                    if let Some(src_name) = &func.interrupt_source {
                        // Emit interrupt controller rearm port writes, restore regs, EI + RETI
                        if let Some(target) = &program.target {
                            for ic in &target.interrupt_controllers {
                                if let Some(src) = ic.sources.iter().find(|s| &s.name == src_name) {
                                    let ops = if !src.rearm.is_empty() {
                                        &src.rearm
                                    } else {
                                        &ic.default_rearm
                                    };
                                    for op in ops {
                                        emit_port_write_op(op, self.asm)?;
                                    }
                                }
                            }
                        }
                        emit_inst!(self.asm, Pop, b::r16(Reg16::IY)).unwrap();
                        emit_inst!(self.asm, Pop, b::r16(Reg16::IX)).unwrap();
                        emit_inst!(self.asm, Pop, b::r16(Reg16::HL)).unwrap();
                        emit_inst!(self.asm, Pop, b::r16(Reg16::DE)).unwrap();
                        emit_inst!(self.asm, Pop, b::r16(Reg16::BC)).unwrap();
                        emit_inst!(self.asm, Pop, b::r16(Reg16::AF)).unwrap();
                        emit_inst!(self.asm, Ei).unwrap();
                        emit_inst!(self.asm, Reti).unwrap();
                    } else if !self.tail_jumped_trampoline {
                        if save_iy {
                            emit_inst!(self.asm, Pop, b::r16(Reg16::IY)).unwrap();
                        }
                        if in_inner_ix_region {
                            emit_inst!(self.asm, Pop, b::r16(Reg16::IX)).unwrap();
                        }
                        if body_save_ix {
                            emit_inst!(self.asm, Pop, b::r16(Reg16::IX)).unwrap();
                        }
                        self.asm
                            .emit_annotated(
                                b::build(b::Opcode::Ret, vec![]),
                                None,
                                ret_live_annot(0, fn_clobber_mask),
                            )
                            .unwrap();
                    }
                }
                Terminator::Goto(target) => {
                    if let Some(&bcl) = bcl_by_hdr.get(target) {
                        let src_mem = fmt_uchiguri_mem(
                            layout.ram_base,
                            layout.slot_addrs[&(func.id, bcl.src_slot)],
                        );
                        let dst_mem = fmt_uchiguri_mem(
                            layout.ram_base,
                            layout.slot_addrs[&(func.id, bcl.dst_slot)],
                        );
                        let cnt_mem = fmt_uchiguri_mem(
                            layout.ram_base,
                            layout.slot_addrs[&(func.id, bcl.cnt_slot)],
                        );
                        emit_inst!(self.asm, Ld, b::r16(Reg16::HL), b::arg(&src_mem)).unwrap();
                        emit_inst!(self.asm, Ld, b::r16(Reg16::DE), b::arg(&dst_mem)).unwrap();
                        if bcl.is_u8_cnt {
                            emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::arg(&cnt_mem)).unwrap();
                            if bcl.sentinel.is_none() {
                                emit_inst!(self.asm, Ld, b::r8(Reg8::C), b::r8(Reg8::A)).unwrap();
                                emit_inst!(self.asm, Ld, b::r8(Reg8::B), b::imm(0)).unwrap();
                            } else {
                                emit_inst!(self.asm, Ld, b::r8(Reg8::B), b::r8(Reg8::A)).unwrap();
                            }
                        } else {
                            emit_inst!(self.asm, Ld, b::r16(Reg16::BC), b::arg(&cnt_mem)).unwrap();
                        }
                    }
                    if let Some(&si) = scan_block_to_loop.get(&bb.id)
                        && *target == scan_loops[si].latch_id
                    {
                        let is_cold_end = scan_by_cold_end.get(&bb_idx) == Some(&si);
                        if !is_cold_end {
                            scan_reenter_referenced.insert(si);
                            emit_inst!(
                                self.asm,
                                Jp,
                                b::symbol(format!(
                                    "__scan_reenter_{}_{}",
                                    fname, scan_loops[si].header_id
                                ))
                            )
                            .unwrap();
                        }
                    } else {
                        if let Some(reg) = inner_reg
                            && matches!(reg.kind, crate::analysis::IxInnerKind::StaticElem(_))
                            && reg.pre_bb_idx == bb_idx
                            && reg.pre_branch_skip_bb.is_none()
                            && *target == reg.header_id
                        {
                            emit_inst!(self.asm, Push, b::r16(Reg16::IX)).unwrap();
                            if reg.spill_outer_ix
                                && let Some(sa) = self.outer_ix_spill_addr
                            {
                                let sa_mem = fmt_uchiguri_mem(layout.ram_base, sa);
                                emit_inst!(self.asm, Ld, b::arg(&sa_mem), b::r16(Reg16::IX))
                                    .unwrap();
                            }
                        }
                        let (t_lbl, redir) = resolve_edge_target(bb_idx, bb.id, *target);
                        if redir || next_bb_id != Some(*target) {
                            emit_inst!(self.asm, Jp, b::arg(&t_lbl)).unwrap();
                        }
                        if !bcl_by_hdr.contains_key(target) && !redir {
                            term_exit_hl = self.hl_ptr;
                        }
                    }
                }
                Terminator::Branch {
                    cond,
                    then_bb,
                    else_bb,
                } => {
                    self.emit_load_a_from(*cond);
                    emit_inst!(self.asm, Or, b::r8(Reg8::A)).unwrap();
                    let (then_lbl, then_redir) = resolve_edge_target(bb_idx, bb.id, *then_bb);
                    let (else_lbl, else_redir) = resolve_edge_target(bb_idx, bb.id, *else_bb);
                    if !then_redir && next_bb_id == Some(*then_bb) {
                        emit_inst!(self.asm, Jp, b::symbol("z".to_string()), b::arg(&else_lbl))
                            .unwrap();
                    } else {
                        emit_inst!(self.asm, Jp, b::symbol("nz".to_string()), b::arg(&then_lbl))
                            .unwrap();
                        if else_redir || next_bb_id != Some(*else_bb) {
                            emit_inst!(self.asm, Jp, b::arg(&else_lbl)).unwrap();
                        }
                    }
                    if !then_redir && !else_redir {
                        term_exit_hl = self.hl_ptr;
                    }
                }
                Terminator::Unreachable => {
                    emit_inst!(self.asm, Halt).unwrap();
                }
                Terminator::Switch(_) => {
                    unreachable!(
                        "Terminator::Switch must be lowered by aun_ir::pipeline before codegen"
                    )
                }
            }
            bb_exit_hl_ptr.insert(bb.id, term_exit_hl);
            if let Some(&si) = scan_by_cold_end.get(&bb_idx) {
                let sl = &scan_loops[si];
                if scan_reenter_referenced.contains(&si) {
                    self.asm
                        .emit_item(crate::lir::LirItem::Label(format!(
                            "__scan_reenter_{}_{}",
                            fname, sl.header_id
                        )))
                        .unwrap();
                }
                emit_scan_load_hl_and_de(self.asm, layout.ram_base, sl);
                emit_inst!(
                    self.asm,
                    Jp,
                    b::symbol(format!("{}_bb{}", fname, sl.latch_id))
                )
                .unwrap();
            }
        }
        if !self.tail_cold_stubs.is_empty() {
            self.asm.append(&mut self.tail_cold_stubs);
        }
        if let Some(reg) = inner_reg {
            let mut pop_targets: BTreeSet<BlockId> = reg.mixed_exit_bbs.iter().copied().collect();
            if matches!(reg.kind, crate::analysis::IxInnerKind::LocalSlot { .. })
                && let Some(skip) = reg.pre_branch_skip_bb
            {
                pop_targets.insert(skip);
            }
            for eb in pop_targets {
                self.asm
                    .emit_item(crate::lir::LirItem::Label(format!(
                        "{}_ixpop_{}",
                        fname, eb
                    )))
                    .unwrap();
                emit_inst!(self.asm, Pop, b::r16(Reg16::IX)).unwrap();
                emit_inst!(self.asm, Jp, b::symbol(format!("{}_bb{}", fname, eb))).unwrap();
            }
            if matches!(reg.kind, crate::analysis::IxInnerKind::StaticElem(_))
                && reg.pre_branch_skip_bb.is_some()
            {
                self.asm
                    .emit_item(crate::lir::LirItem::Label(format!(
                        "{}_ixpush_{}",
                        fname, reg.header_id
                    )))
                    .unwrap();
                emit_inst!(self.asm, Push, b::r16(Reg16::IX)).unwrap();
                if reg.spill_outer_ix
                    && let Some(sa) = self.outer_ix_spill_addr
                {
                    let sa_mem = fmt_uchiguri_mem(layout.ram_base, sa);
                    emit_inst!(self.asm, Ld, b::arg(&sa_mem), b::r16(Reg16::IX)).unwrap();
                }
                emit_inst!(
                    self.asm,
                    Jp,
                    b::symbol(format!("{}_bb{}", fname, reg.header_id))
                )
                .unwrap();
            }
        }
        for (spill_lbl, dst_slot, exit_s) in bcl_spill_tramps {
            self.asm
                .emit_item(crate::lir::LirItem::Label(spill_lbl.to_string()))
                .unwrap();
            let dst_mem =
                fmt_uchiguri_mem(layout.ram_base, layout.slot_addrs[&(func.id, dst_slot)]);
            emit_inst!(self.asm, Ld, b::arg(&dst_mem), b::r16(Reg16::DE)).unwrap();
            emit_inst!(self.asm, Jp, b::symbol(format!("{}_bb{}", fname, exit_s))).unwrap();
        }
        Ok(())
    }
}
