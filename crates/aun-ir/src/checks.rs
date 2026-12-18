//! Lower debug arithmetic checks into MIR control flow before register allocation.
//! Guard computations use wrapping arithmetic; only the original operation's range
//! is checked. This also makes all helper calls visible to stack/WCET analysis.
use crate::*;

struct Checks<'a> {
    f: &'a mut IrFunction,
    bb: BlockId,
    site: u16,
}

impl Checks<'_> {
    fn value(&mut self) -> ValueId {
        let v = self.f.next_val;
        self.f.next_val += 1;
        v
    }
    fn emit(&mut self, inst: IrInst) {
        self.f.blocks[self.bb as usize].insts.push(inst);
    }
    fn int(&mut self, it: IntType, val: i64) -> ValueId {
        let dst = self.value();
        self.emit(IrInst::ConstInt {
            dst,
            ty: IrType::Int(it),
            val,
        });
        dst
    }
    fn bin(&mut self, it: IntType, op: IrBinOp, lhs: ValueId, rhs: ValueId) -> ValueId {
        let dst = self.value();
        self.emit(IrInst::BinOp {
            dst,
            op,
            mode: ArithMode::Wrapping,
            ty: IrType::Int(it),
            lhs,
            rhs,
            site_id: self.site,
        });
        dst
    }
    fn cast(&mut self, val: ValueId, from: IntType, to: IntType) -> ValueId {
        let dst = self.value();
        self.emit(IrInst::Cast {
            dst,
            val,
            from_ty: IrType::Int(from),
            to_ty: IrType::Int(to),
        });
        dst
    }
    fn raw(&mut self, val: ValueId, ty: &IrType, it: IntType) -> ValueId {
        if matches!(ty, IrType::Fixed { .. }) {
            let dst = self.value();
            self.emit(IrInst::FixedInt {
                dst,
                val,
                base: it,
                frac_bits: 0,
            });
            dst
        } else {
            val
        }
    }
    fn guard(&mut self, cond: ValueId, code: PanicCode) {
        let fail = self.f.blocks.len() as BlockId;
        self.f.blocks.push(BasicBlock {
            id: fail,
            insts: vec![IrInst::Panic {
                code,
                site_id: self.site,
            }],
            term: Terminator::Unreachable,
        });
        let next = self.f.blocks.len() as BlockId;
        self.f.blocks.push(BasicBlock {
            id: next,
            insts: vec![],
            term: Terminator::Unreachable,
        });
        self.f.blocks[self.bb as usize].term = Terminator::Branch {
            cond,
            then_bb: next,
            else_bb: fail,
        };
        self.bb = next;
    }
    fn range(&mut self, v: ValueId, wide: IntType, narrow: IntType) {
        let lo = self.int(wide, narrow.min_i64());
        let hi = self.int(wide, narrow.max_i64());
        let above = self.bin(wide, IrBinOp::Ge, v, lo);
        self.guard(above, PanicCode::Overflow);
        let below = self.bin(wide, IrBinOp::Le, v, hi);
        self.guard(below, PanicCode::Overflow);
    }
    fn mul_guard(&mut self, it: IntType, a: ValueId, b: ValueId) {
        // Magnitudes fit the unsigned counterpart, including signed MIN. The
        // allowed magnitude is MAX for a positive result and MAX+1 for negative.
        let ut = unsigned(it);
        let zero = self.int(ut, 0);
        let one = self.int(ut, 1);
        let (a, b, limit) = if it.is_signed() {
            let shift = self.int(it, i64::from(it.bit_width() - 1));
            let sa = self.bin(it, IrBinOp::Shr, a, shift);
            let sb = self.bin(it, IrBinOp::Shr, b, shift);
            let ax = self.bin(it, IrBinOp::BitXor, a, sa);
            let bx = self.bin(it, IrBinOp::BitXor, b, sb);
            let am = self.bin(it, IrBinOp::Sub, ax, sa);
            let bm = self.bin(it, IrBinOp::Sub, bx, sb);
            let sign = self.bin(it, IrBinOp::BitXor, sa, sb);
            let sign = self.cast(sign, it, ut);
            let negative = self.bin(ut, IrBinOp::BitAnd, sign, one);
            let max = self.int(ut, it.max_i64());
            let limit = self.bin(ut, IrBinOp::Add, max, negative);
            (self.cast(am, it, ut), self.cast(bm, it, ut), limit)
        } else {
            (a, b, self.int(ut, it.max_i64()))
        };
        let is_zero = self.bin(ut, IrBinOp::Eq, b, zero);
        let z = self.value();
        self.emit(IrInst::Cast {
            dst: z,
            val: is_zero,
            from_ty: IrType::Bool,
            to_ty: IrType::Int(ut),
        });
        let divisor = self.bin(ut, IrBinOp::BitOr, b, z); // 1 if b == 0
        let max_a = self.bin(ut, IrBinOp::Div, limit, divisor);
        let fits = self.bin(ut, IrBinOp::Le, a, max_a);
        let ok = self.value();
        self.emit(IrInst::BinOp {
            dst: ok,
            op: IrBinOp::BitOr,
            mode: ArithMode::Wrapping,
            ty: IrType::Bool,
            lhs: fits,
            rhs: is_zero,
            site_id: self.site,
        });
        self.guard(ok, PanicCode::Overflow);
    }
    fn lower(&mut self, inst: IrInst) {
        match inst.clone() {
            IrInst::BinOp {
                dst: _,
                op,
                mode,
                ty,
                lhs,
                rhs,
                site_id,
            } => {
                self.site = site_id;
                let (it, frac) = match ty {
                    IrType::Int(it) => (it, 0),
                    IrType::Fixed { base, frac_bits } => (base, frac_bits),
                    _ => {
                        self.emit(inst);
                        return;
                    }
                };
                let arithmetic = mode == ArithMode::Checked;
                let shift = matches!(op, IrBinOp::Shl | IrBinOp::Shr);
                if !(shift
                    || (arithmetic
                        && matches!(
                            op,
                            IrBinOp::Add
                                | IrBinOp::Sub
                                | IrBinOp::Mul
                                | IrBinOp::Div
                                | IrBinOp::Rem
                        )))
                {
                    self.emit(inst);
                    return;
                }
                let a = self.raw(lhs, &ty, it);
                let b = self.raw(rhs, &ty, it);
                if shift {
                    // Unsigned reinterpretation rejects negative signed counts as well.
                    let ut = unsigned(it);
                    let count = self.cast(b, it, ut);
                    let width = self.int(ut, i64::from(it.bit_width()));
                    let ok = self.bin(ut, IrBinOp::Lt, count, width);
                    self.guard(ok, PanicCode::Overflow);
                }
                if matches!(op, IrBinOp::Div | IrBinOp::Rem) {
                    let zero = self.int(it, 0);
                    let nonzero = self.bin(it, IrBinOp::Ne, b, zero);
                    self.guard(nonzero, PanicCode::DivByZero);
                }
                if matches!(op, IrBinOp::Mul | IrBinOp::Div) && frac != 0 {
                    // Small fixed-point operations fit a double-width integer before scaling.
                    // 32-bit fixed-point (fixed<i32/u32, F>) has no 64-bit IR integer type, so
                    // only the div-by-zero guard above applies in checked builds.
                    if let Some(wide) = match (it.byte_size(), it.is_signed()) {
                        (1, false) => Some(IntType::U16),
                        (1, true) => Some(IntType::I16),
                        (2, false) => Some(IntType::U32),
                        (2, true) => Some(IntType::I32),
                        _ => None,
                    } {
                        let a = self.cast(a, it, wide);
                        let b = self.cast(b, it, wide);
                        let count = self.int(wide, i64::from(frac));
                        let result = if op == IrBinOp::Mul {
                            let product = self.bin(wide, IrBinOp::Mul, a, b);
                            self.bin(wide, IrBinOp::Shr, product, count)
                        } else {
                            let dividend = self.bin(wide, IrBinOp::Shl, a, count);
                            self.bin(wide, IrBinOp::Div, dividend, b)
                        };
                        self.range(result, wide, it);
                    }
                } else if op == IrBinOp::Mul {
                    self.mul_guard(it, a, b);
                } else if op == IrBinOp::Div && it.is_signed() {
                    let min = self.int(it, it.min_i64());
                    let minus_one = self.int(it, -1);
                    let not_min = self.bin(it, IrBinOp::Ne, a, min);
                    let not_minus_one = self.bin(it, IrBinOp::Ne, b, minus_one);
                    let ok = self.value();
                    self.emit(IrInst::BinOp {
                        dst: ok,
                        op: IrBinOp::BitOr,
                        mode: ArithMode::Wrapping,
                        ty: IrType::Bool,
                        lhs: not_min,
                        rhs: not_minus_one,
                        site_id,
                    });
                    self.guard(ok, PanicCode::Overflow);
                }
                if matches!(op, IrBinOp::Add | IrBinOp::Sub) {
                    let r = self.bin(it, op, a, b);
                    let ok = if it.is_signed() {
                        let x = self.bin(
                            it,
                            IrBinOp::BitXor,
                            a,
                            if op == IrBinOp::Add { r } else { b },
                        );
                        let y = self.bin(
                            it,
                            IrBinOp::BitXor,
                            if op == IrBinOp::Add { b } else { a },
                            r,
                        );
                        let signs = self.bin(it, IrBinOp::BitAnd, x, y);
                        let zero = self.int(it, 0);
                        self.bin(it, IrBinOp::Ge, signs, zero)
                    } else if op == IrBinOp::Add {
                        self.bin(it, IrBinOp::Ge, r, a)
                    } else {
                        self.bin(it, IrBinOp::Ge, a, b)
                    };
                    self.guard(ok, PanicCode::Overflow);
                }
                self.emit(inst);
            }
            IrInst::UnOp {
                op: IrUnOp::Neg,
                mode: ArithMode::Checked,
                ty,
                val,
                site_id,
                ..
            } => {
                self.site = site_id;
                let it = match ty {
                    IrType::Int(it) => it,
                    IrType::Fixed { base, .. } => base,
                    _ => {
                        self.emit(inst);
                        return;
                    }
                };
                let raw = self.raw(val, &ty, it);
                let limit = self.int(it, if it.is_signed() { it.min_i64() } else { 0 });
                let ok = self.bin(
                    it,
                    if it.is_signed() {
                        IrBinOp::Ne
                    } else {
                        IrBinOp::Eq
                    },
                    raw,
                    limit,
                );
                self.guard(ok, PanicCode::Overflow);
                self.emit(inst);
            }
            _ => self.emit(inst),
        }
    }
}

fn unsigned(it: IntType) -> IntType {
    match it.byte_size() {
        1 => IntType::U8,
        2 => IntType::U16,
        _ => IntType::U32,
    }
}

/// Lowers `ArithMode::Checked` arithmetic overflow, division-by-zero, and shift-range
/// guards into explicit target-independent MIR branches ending in `IrInst::Panic`.
pub fn lower_arithmetic_checks(program: &mut IrProgram) {
    for f in &mut program.functions {
        if f.is_test || f.blocks.is_empty() {
            continue;
        }
        // Optimized MIR may have sparse block IDs. Normalize before appending
        // continuations, and keep Phi edges and loop-bound contracts in sync.
        let ids: std::collections::HashMap<_, _> = f
            .blocks
            .iter()
            .enumerate()
            .map(|(i, b)| (b.id, i as BlockId))
            .collect();
        for bb in &mut f.blocks {
            bb.id = ids[&bb.id];
            match &mut bb.term {
                Terminator::Goto(target) => *target = ids[target],
                Terminator::Branch {
                    then_bb, else_bb, ..
                } => {
                    *then_bb = ids[then_bb];
                    *else_bb = ids[else_bb];
                }
                _ => {}
            }
            for inst in &mut bb.insts {
                if let IrInst::Phi { incoming, .. } = inst {
                    for (pred, _) in incoming {
                        if let Some(&id) = ids.get(pred) {
                            *pred = id;
                        }
                    }
                }
            }
        }
        f.loop_bounds = std::mem::take(&mut f.loop_bounds)
            .into_iter()
            .filter_map(|(id, bound)| ids.get(&id).map(|&i| (i, bound)))
            .collect();
        f.unroll_hints = std::mem::take(&mut f.unroll_hints)
            .into_iter()
            .filter_map(|(id, pct)| ids.get(&id).map(|&i| (i, pct)))
            .collect();
        let original = f.blocks.clone();
        for bb in &mut f.blocks {
            bb.insts.clear();
            bb.term = Terminator::Unreachable;
        }
        let mut exits = vec![0; original.len()];
        for bb in original {
            let mut c = Checks {
                f,
                bb: bb.id,
                site: 0,
            };
            for inst in bb.insts {
                c.lower(inst);
            }
            c.f.blocks[c.bb as usize].term = bb.term;
            exits[bb.id as usize] = c.bb;
        }
        // Split predecessors now leave through their final continuation block.
        for bb in &mut f.blocks {
            for inst in &mut bb.insts {
                if let IrInst::Phi { incoming, .. } = inst {
                    for (pred, _) in incoming {
                        *pred = exits[*pred as usize];
                    }
                }
            }
        }
    }
}
