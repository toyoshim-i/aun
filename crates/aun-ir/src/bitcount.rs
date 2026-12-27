//! Bit-counting intrinsics (`ctz`, `clz`, `popcnt`): constant evaluation and portable
//! MIR loop fallback lowering for backends without native lowering (#963).

use crate::{
    ArithMode, BasicBlock, BlockId, IntType, IrBinOp, IrFunction, IrInst, IrProgram, IrType,
    LocalSlot, Terminator, ValueId,
};

/// Bit-counting intrinsic operation (`ctz`, `clz`, `popcnt`). Always produces `u8`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BitCountOp {
    Ctz,
    Clz,
    Popcnt,
}

/// Evaluates `op(val)` for an unsigned integer of type `src_ty`, returning the `u8` result.
pub fn eval_bitcount(op: BitCountOp, src_ty: IntType, raw_val: i64) -> u8 {
    let bits = u32::from(src_ty.bit_width());
    let mask = if bits >= 32 {
        u32::MAX
    } else {
        (1u32 << bits) - 1
    };
    let u = (raw_val as u32) & mask;
    match op {
        BitCountOp::Ctz => {
            if u == 0 {
                bits as u8
            } else {
                u.trailing_zeros() as u8
            }
        }
        BitCountOp::Clz => {
            if u == 0 {
                bits as u8
            } else {
                (u << (32 - bits)).leading_zeros() as u8
            }
        }
        BitCountOp::Popcnt => u.count_ones() as u8,
    }
}

/// Lowers every [`IrInst::BitCount`] not natively supported by `is_native` into a portable
/// bounded MIR loop. When VRP has set `non_zero = true` on `Ctz`/`Clz`, omits the redundant
/// `count < bits` guard. Returns `true` if any function was modified.
pub fn lower_portable<F: Fn(BitCountOp, IntType) -> bool>(
    program: &mut IrProgram,
    is_native: F,
) -> bool {
    let mut any_changed = false;
    for func in &mut program.functions {
        if func.blocks.is_empty() {
            continue;
        }
        if lower_fn_portable(func, &is_native) {
            any_changed = true;
        }
    }
    any_changed
}

fn lower_fn_portable<F: Fn(BitCountOp, IntType) -> bool>(
    func: &mut IrFunction,
    is_native: &F,
) -> bool {
    let has_unsupported = func.blocks.iter().any(|b| {
        b.insts.iter().any(|i| {
            matches!(
                i,
                IrInst::BitCount { op, src_ty, .. } if !is_native(*op, *src_ty)
            )
        })
    });
    if !has_unsupported {
        return false;
    }

    let mut next_bb_id: BlockId = func.blocks.iter().map(|b| b.id).max().map_or(0, |m| m + 1);
    let fresh_val = |nv: &mut ValueId| -> ValueId {
        let v = *nv;
        *nv += 1;
        v
    };

    let orig_blocks = std::mem::take(&mut func.blocks);
    let mut out_blocks: Vec<BasicBlock> = Vec::with_capacity(orig_blocks.len() + 4);
    let mut tail_remap: std::collections::HashMap<BlockId, BlockId> =
        std::collections::HashMap::new();

    for bb in orig_blocks {
        let orig_bb_id = bb.id;
        let mut cur_id = bb.id;
        let mut cur_insts: Vec<IrInst> = Vec::with_capacity(bb.insts.len());
        let orig_term = bb.term;

        for inst in bb.insts {
            let IrInst::BitCount {
                dst,
                op,
                src_ty,
                val,
                non_zero,
            } = inst
            else {
                cur_insts.push(inst);
                continue;
            };
            if is_native(op, src_ty) {
                cur_insts.push(IrInst::BitCount {
                    dst,
                    op,
                    src_ty,
                    val,
                    non_zero,
                });
                continue;
            }

            let bits = src_ty.bit_width();
            let x_ty = IrType::Int(src_ty);
            let u8_ty = IrType::Int(IntType::U8);

            let x_slot = func.locals.len() as u32;
            func.locals.push(LocalSlot::new(
                x_slot,
                format!("__bc_x_{x_slot}"),
                x_ty.clone(),
                true,
            ));
            let c_slot = func.locals.len() as u32;
            func.locals.push(LocalSlot::new(
                c_slot,
                format!("__bc_c_{c_slot}"),
                u8_ty.clone(),
                true,
            ));

            cur_insts.push(IrInst::StoreLocal {
                slot: x_slot,
                val,
                ty: x_ty.clone(),
            });
            let zero_u8 = fresh_val(&mut func.next_val);
            cur_insts.push(IrInst::ConstInt {
                dst: zero_u8,
                ty: u8_ty.clone(),
                val: 0,
            });
            cur_insts.push(IrInst::StoreLocal {
                slot: c_slot,
                val: zero_u8,
                ty: u8_ty.clone(),
            });

            let head_bb = next_bb_id;
            next_bb_id += 1;
            let body_bb = next_bb_id;
            next_bb_id += 1;
            let cont_bb = next_bb_id;
            next_bb_id += 1;
            func.loop_bounds.insert(head_bb, u32::from(bits));

            out_blocks.push(BasicBlock {
                id: cur_id,
                insts: cur_insts,
                term: Terminator::Goto(head_bb),
            });

            let cur_x = fresh_val(&mut func.next_val);
            let mut head_insts = vec![IrInst::LoadLocal {
                dst: cur_x,
                slot: x_slot,
                ty: x_ty.clone(),
            }];

            match op {
                BitCountOp::Popcnt => {
                    let zero_x = fresh_val(&mut func.next_val);
                    let nz = fresh_val(&mut func.next_val);
                    head_insts.push(IrInst::ConstInt {
                        dst: zero_x,
                        ty: x_ty.clone(),
                        val: 0,
                    });
                    head_insts.push(IrInst::BinOp {
                        dst: nz,
                        op: IrBinOp::Ne,
                        mode: ArithMode::Wrapping,
                        ty: x_ty.clone(),
                        lhs: cur_x,
                        rhs: zero_x,
                        site_id: 0,
                    });
                    out_blocks.push(BasicBlock {
                        id: head_bb,
                        insts: head_insts,
                        term: Terminator::Branch {
                            cond: nz,
                            then_bb: body_bb,
                            else_bb: cont_bb,
                        },
                    });

                    // Kernighan's trick: x &= x - 1; count += 1;
                    let bx = fresh_val(&mut func.next_val);
                    let one_x = fresh_val(&mut func.next_val);
                    let xm1 = fresh_val(&mut func.next_val);
                    let next_x = fresh_val(&mut func.next_val);
                    let cur_c = fresh_val(&mut func.next_val);
                    let one_u8 = fresh_val(&mut func.next_val);
                    let next_c = fresh_val(&mut func.next_val);
                    out_blocks.push(BasicBlock {
                        id: body_bb,
                        insts: vec![
                            IrInst::LoadLocal {
                                dst: bx,
                                slot: x_slot,
                                ty: x_ty.clone(),
                            },
                            IrInst::ConstInt {
                                dst: one_x,
                                ty: x_ty.clone(),
                                val: 1,
                            },
                            IrInst::BinOp {
                                dst: xm1,
                                op: IrBinOp::Sub,
                                mode: ArithMode::Wrapping,
                                ty: x_ty.clone(),
                                lhs: bx,
                                rhs: one_x,
                                site_id: 0,
                            },
                            IrInst::BinOp {
                                dst: next_x,
                                op: IrBinOp::BitAnd,
                                mode: ArithMode::Wrapping,
                                ty: x_ty.clone(),
                                lhs: bx,
                                rhs: xm1,
                                site_id: 0,
                            },
                            IrInst::StoreLocal {
                                slot: x_slot,
                                val: next_x,
                                ty: x_ty.clone(),
                            },
                            IrInst::LoadLocal {
                                dst: cur_c,
                                slot: c_slot,
                                ty: u8_ty.clone(),
                            },
                            IrInst::ConstInt {
                                dst: one_u8,
                                ty: u8_ty.clone(),
                                val: 1,
                            },
                            IrInst::BinOp {
                                dst: next_c,
                                op: IrBinOp::Add,
                                mode: ArithMode::Wrapping,
                                ty: u8_ty.clone(),
                                lhs: cur_c,
                                rhs: one_u8,
                                site_id: 0,
                            },
                            IrInst::StoreLocal {
                                slot: c_slot,
                                val: next_c,
                                ty: u8_ty.clone(),
                            },
                        ],
                        term: Terminator::Goto(head_bb),
                    });
                }
                BitCountOp::Ctz | BitCountOp::Clz => {
                    let mask_val: i64 = if op == BitCountOp::Ctz {
                        1
                    } else {
                        1i64 << (bits - 1)
                    };
                    if non_zero {
                        let mask = fresh_val(&mut func.next_val);
                        let masked = fresh_val(&mut func.next_val);
                        let zero_x = fresh_val(&mut func.next_val);
                        let is_zero = fresh_val(&mut func.next_val);
                        head_insts.push(IrInst::ConstInt {
                            dst: mask,
                            ty: x_ty.clone(),
                            val: mask_val,
                        });
                        head_insts.push(IrInst::BinOp {
                            dst: masked,
                            op: IrBinOp::BitAnd,
                            mode: ArithMode::Wrapping,
                            ty: x_ty.clone(),
                            lhs: cur_x,
                            rhs: mask,
                            site_id: 0,
                        });
                        head_insts.push(IrInst::ConstInt {
                            dst: zero_x,
                            ty: x_ty.clone(),
                            val: 0,
                        });
                        head_insts.push(IrInst::BinOp {
                            dst: is_zero,
                            op: IrBinOp::Eq,
                            mode: ArithMode::Wrapping,
                            ty: x_ty.clone(),
                            lhs: masked,
                            rhs: zero_x,
                            site_id: 0,
                        });
                        out_blocks.push(BasicBlock {
                            id: head_bb,
                            insts: head_insts,
                            term: Terminator::Branch {
                                cond: is_zero,
                                then_bb: body_bb,
                                else_bb: cont_bb,
                            },
                        });
                    } else {
                        let check_bit_bb = next_bb_id;
                        next_bb_id += 1;
                        let cur_c = fresh_val(&mut func.next_val);
                        let max_c = fresh_val(&mut func.next_val);
                        let lt_bits = fresh_val(&mut func.next_val);
                        head_insts.push(IrInst::LoadLocal {
                            dst: cur_c,
                            slot: c_slot,
                            ty: u8_ty.clone(),
                        });
                        head_insts.push(IrInst::ConstInt {
                            dst: max_c,
                            ty: u8_ty.clone(),
                            val: i64::from(bits),
                        });
                        head_insts.push(IrInst::BinOp {
                            dst: lt_bits,
                            op: IrBinOp::Lt,
                            mode: ArithMode::Wrapping,
                            ty: u8_ty.clone(),
                            lhs: cur_c,
                            rhs: max_c,
                            site_id: 0,
                        });
                        out_blocks.push(BasicBlock {
                            id: head_bb,
                            insts: head_insts,
                            term: Terminator::Branch {
                                cond: lt_bits,
                                then_bb: check_bit_bb,
                                else_bb: cont_bb,
                            },
                        });

                        let mask = fresh_val(&mut func.next_val);
                        let masked = fresh_val(&mut func.next_val);
                        let zero_x = fresh_val(&mut func.next_val);
                        let is_zero = fresh_val(&mut func.next_val);
                        out_blocks.push(BasicBlock {
                            id: check_bit_bb,
                            insts: vec![
                                IrInst::ConstInt {
                                    dst: mask,
                                    ty: x_ty.clone(),
                                    val: mask_val,
                                },
                                IrInst::BinOp {
                                    dst: masked,
                                    op: IrBinOp::BitAnd,
                                    mode: ArithMode::Wrapping,
                                    ty: x_ty.clone(),
                                    lhs: cur_x,
                                    rhs: mask,
                                    site_id: 0,
                                },
                                IrInst::ConstInt {
                                    dst: zero_x,
                                    ty: x_ty.clone(),
                                    val: 0,
                                },
                                IrInst::BinOp {
                                    dst: is_zero,
                                    op: IrBinOp::Eq,
                                    mode: ArithMode::Wrapping,
                                    ty: x_ty.clone(),
                                    lhs: masked,
                                    rhs: zero_x,
                                    site_id: 0,
                                },
                            ],
                            term: Terminator::Branch {
                                cond: is_zero,
                                then_bb: body_bb,
                                else_bb: cont_bb,
                            },
                        });
                    }

                    let bx = fresh_val(&mut func.next_val);
                    let one_x = fresh_val(&mut func.next_val);
                    let next_x = fresh_val(&mut func.next_val);
                    let bc = fresh_val(&mut func.next_val);
                    let one_u8 = fresh_val(&mut func.next_val);
                    let next_c = fresh_val(&mut func.next_val);
                    out_blocks.push(BasicBlock {
                        id: body_bb,
                        insts: vec![
                            IrInst::LoadLocal {
                                dst: bx,
                                slot: x_slot,
                                ty: x_ty.clone(),
                            },
                            IrInst::ConstInt {
                                dst: one_x,
                                ty: x_ty.clone(),
                                val: 1,
                            },
                            IrInst::BinOp {
                                dst: next_x,
                                op: if op == BitCountOp::Ctz {
                                    IrBinOp::Shr
                                } else {
                                    IrBinOp::Shl
                                },
                                mode: ArithMode::Wrapping,
                                ty: x_ty.clone(),
                                lhs: bx,
                                rhs: one_x,
                                site_id: 0,
                            },
                            IrInst::StoreLocal {
                                slot: x_slot,
                                val: next_x,
                                ty: x_ty.clone(),
                            },
                            IrInst::LoadLocal {
                                dst: bc,
                                slot: c_slot,
                                ty: u8_ty.clone(),
                            },
                            IrInst::ConstInt {
                                dst: one_u8,
                                ty: u8_ty.clone(),
                                val: 1,
                            },
                            IrInst::BinOp {
                                dst: next_c,
                                op: IrBinOp::Add,
                                mode: ArithMode::Wrapping,
                                ty: u8_ty.clone(),
                                lhs: bc,
                                rhs: one_u8,
                                site_id: 0,
                            },
                            IrInst::StoreLocal {
                                slot: c_slot,
                                val: next_c,
                                ty: u8_ty.clone(),
                            },
                        ],
                        term: Terminator::Goto(head_bb),
                    });
                }
            }

            cur_id = cont_bb;
            cur_insts = vec![IrInst::LoadLocal {
                dst,
                slot: c_slot,
                ty: u8_ty,
            }];
        }

        if cur_id != orig_bb_id {
            tail_remap.insert(orig_bb_id, cur_id);
        }
        out_blocks.push(BasicBlock {
            id: cur_id,
            insts: cur_insts,
            term: orig_term,
        });
    }

    if !tail_remap.is_empty() {
        for bb in &mut out_blocks {
            for inst in &mut bb.insts {
                if let IrInst::Phi { incoming, .. } = inst {
                    for (pred, _) in incoming {
                        if let Some(&new_pred) = tail_remap.get(pred) {
                            *pred = new_pred;
                        }
                    }
                }
            }
        }
        let old_hints = std::mem::take(&mut func.branch_hints);
        for (bid, hint) in old_hints {
            let mapped = tail_remap.get(&bid).copied().unwrap_or(bid);
            func.branch_hints.insert(mapped, hint);
        }
    }

    func.blocks = out_blocks;
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn eval_bitcount_exact_across_u8_u16_u32() {
        assert_eq!(eval_bitcount(BitCountOp::Ctz, IntType::U8, 0), 8);
        assert_eq!(eval_bitcount(BitCountOp::Ctz, IntType::U8, 1), 0);
        assert_eq!(eval_bitcount(BitCountOp::Ctz, IntType::U8, 0x80), 7);
        assert_eq!(eval_bitcount(BitCountOp::Ctz, IntType::U16, 0), 16);
        assert_eq!(eval_bitcount(BitCountOp::Ctz, IntType::U16, 0x0100), 8);
        assert_eq!(eval_bitcount(BitCountOp::Ctz, IntType::U32, 0), 32);
        assert_eq!(
            eval_bitcount(BitCountOp::Ctz, IntType::U32, 0x8000_0000u32 as i64),
            31
        );

        assert_eq!(eval_bitcount(BitCountOp::Clz, IntType::U8, 0), 8);
        assert_eq!(eval_bitcount(BitCountOp::Clz, IntType::U8, 1), 7);
        assert_eq!(eval_bitcount(BitCountOp::Clz, IntType::U8, 0x80), 0);
        assert_eq!(eval_bitcount(BitCountOp::Clz, IntType::U16, 0), 16);
        assert_eq!(eval_bitcount(BitCountOp::Clz, IntType::U16, 0x0080), 8);
        assert_eq!(eval_bitcount(BitCountOp::Clz, IntType::U32, 0), 32);
        assert_eq!(eval_bitcount(BitCountOp::Clz, IntType::U32, 1), 31);

        assert_eq!(eval_bitcount(BitCountOp::Popcnt, IntType::U8, 0xA5), 4);
        assert_eq!(eval_bitcount(BitCountOp::Popcnt, IntType::U16, 0xFFFF), 16);
        assert_eq!(
            eval_bitcount(BitCountOp::Popcnt, IntType::U32, 0xFFFF_FFFFu32 as i64),
            32
        );
    }
}
