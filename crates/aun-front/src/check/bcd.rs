//! Packed-decimal lowering. Synthesizes helper MIR directly (without source string
//! re-parsing) while preserving domain instructions for decimal carry chains, byte
//! arithmetic, comparisons, and nibble rotations.
use super::*;

fn mode_name(m: ArithMode) -> &'static str {
    match m {
        ArithMode::Checked => "checked",
        ArithMode::Wrapping => "wrap",
        ArithMode::Saturating => "sat",
    }
}

fn unsigned(i: IntType) -> IntType {
    match i.byte_size() {
        1 => IntType::U8,
        2 => IntType::U16,
        _ => IntType::U32,
    }
}

/// Direct MIR builder for synthesized `__aun_bcd_*` helper functions.
struct BcdMirBuilder {
    func: IrFunction,
    cur_bb: BlockId,
    ptr_bytes: u16,
}

impl BcdMirBuilder {
    fn new(
        id: u32,
        name: String,
        params: Vec<(&str, IrType)>,
        ret_ty: IrType,
        ptr_bytes: u16,
    ) -> Self {
        let locals = params
            .iter()
            .enumerate()
            .map(|(i, (pname, ty))| {
                LocalSlot::new(i as SlotId, (*pname).to_string(), ty.clone(), true)
            })
            .collect();
        Self {
            func: IrFunction {
                id,
                name,
                inline_hint: InlineHint::Never,
                param_count: params.len(),
                locals,
                ret_ty,
                blocks: vec![BasicBlock::default()],
                next_val: 0,
                ..Default::default()
            },
            cur_bb: 0,
            ptr_bytes,
        }
    }

    fn ptr_param_ty(ptr_bytes: u16, mutable: bool, len: u32) -> IrType {
        if ptr_bytes == 8 {
            IrType::Ref {
                mutable,
                inner: Box::new(IrType::Array {
                    elem: Box::new(IrType::Int(IntType::U8)),
                    len,
                }),
            }
        } else if ptr_bytes == 4 {
            IrType::Int(IntType::U32)
        } else {
            IrType::Int(IntType::U16)
        }
    }

    fn val(&mut self) -> ValueId {
        let id = self.func.next_val;
        self.func.next_val += 1;
        id
    }

    fn local(&mut self, name: &str, ty: IrType) -> SlotId {
        let id = self.func.locals.len() as SlotId;
        self.func
            .locals
            .push(LocalSlot::new(id, name.to_string(), ty, true));
        id
    }

    fn bb(&mut self) -> BlockId {
        let id = self.func.blocks.len() as BlockId;
        self.func.blocks.push(BasicBlock {
            id,
            insts: Vec::new(),
            term: Terminator::Unreachable,
        });
        id
    }

    fn switch(&mut self, bb: BlockId) {
        self.cur_bb = bb;
    }

    fn emit(&mut self, inst: IrInst) {
        self.func.blocks[self.cur_bb as usize].insts.push(inst);
    }

    fn term(&mut self, term: Terminator) {
        self.func.blocks[self.cur_bb as usize].term = term;
    }

    fn load(&mut self, slot: SlotId) -> ValueId {
        let ty = self.func.locals[slot as usize].ty.clone();
        let dst = self.val();
        self.emit(IrInst::LoadLocal { dst, slot, ty });
        dst
    }

    fn store(&mut self, slot: SlotId, val: ValueId) {
        let ty = self.func.locals[slot as usize].ty.clone();
        self.emit(IrInst::StoreLocal { slot, val, ty });
    }

    fn cint(&mut self, it: IntType, val: i64) -> ValueId {
        let dst = self.val();
        self.emit(IrInst::ConstInt {
            dst,
            ty: IrType::Int(it),
            val,
        });
        dst
    }

    fn cu8(&mut self, val: u8) -> ValueId {
        self.cint(IntType::U8, i64::from(val))
    }

    fn bin(&mut self, op: IrBinOp, ty: IrType, lhs: ValueId, rhs: ValueId) -> ValueId {
        let dst = self.val();
        self.emit(IrInst::BinOp {
            dst,
            op,
            mode: ArithMode::Wrapping,
            ty,
            lhs,
            rhs,
            site_id: 0,
        });
        dst
    }

    fn cast(&mut self, val: ValueId, from_ty: IrType, to_ty: IrType) -> ValueId {
        let dst = self.val();
        self.emit(IrInst::Cast {
            dst,
            val,
            from_ty,
            to_ty,
        });
        dst
    }

    fn byte_addr(&mut self, base: ValueId, off: u8) -> ValueId {
        if off == 0 {
            return base;
        }
        if self.ptr_bytes == 8 {
            let dst = self.val();
            self.emit(IrInst::FieldAddr {
                dst,
                base,
                byte_offset: u16::from(off),
            });
            dst
        } else {
            let it = if self.ptr_bytes == 4 {
                IntType::U32
            } else {
                IntType::U16
            };
            let off_v = self.cint(it, i64::from(off));
            self.bin(IrBinOp::Add, IrType::Int(it), base, off_v)
        }
    }

    fn read_byte(&mut self, base: ValueId, off: u8) -> ValueId {
        let addr = self.byte_addr(base, off);
        let dst = self.val();
        self.emit(IrInst::LoadPtr {
            dst,
            addr,
            ty: IrType::Int(IntType::U8),
            volatile: false,
        });
        dst
    }

    fn read_bytes(&mut self, base: ValueId, digits: u8) -> Vec<ValueId> {
        let n = digits.div_ceil(2);
        (0..n).map(|i| self.read_byte(base, i)).collect()
    }

    fn write_byte(&mut self, base: ValueId, off: u8, val: ValueId) {
        let addr = self.byte_addr(base, off);
        self.emit(IrInst::StorePtr {
            addr,
            val,
            ty: IrType::Int(IntType::U8),
            volatile: false,
        });
    }

    fn nibble(&mut self, byte: ValueId, is_high: bool) -> ValueId {
        let u8t = IrType::Int(IntType::U8);
        if is_high {
            let four = self.cu8(4);
            self.bin(IrBinOp::Shr, u8t, byte, four)
        } else {
            let mask = self.cu8(0x0F);
            self.bin(IrBinOp::BitAnd, u8t, byte, mask)
        }
    }

    fn mask_top_nibble(&mut self, out: ValueId, digits: u8) {
        if digits % 2 == 1 {
            let i = digits / 2;
            let top = self.read_byte(out, i);
            let masked = self.nibble(top, false);
            self.write_byte(out, i, masked);
        }
    }

    fn finish(self) -> IrFunction {
        self.func
    }
}

impl Checker {
    pub(super) fn bcd_constant(&mut self, expr: &Expr, digits: u8) -> Option<Vec<u8>> {
        let inner = if let ExprKind::Cast {
            expr: inner, ty, ..
        } = &expr.kind
        {
            if self.resolve_type(ty, expr.span, false) != (IrType::Bcd { digits }) {
                return None;
            }
            inner.as_ref()
        } else {
            expr
        };
        fn integer(c: &mut Checker, e: &Expr) -> Option<i128> {
            match &e.kind {
                ExprKind::IntLit { value, suffix } => {
                    if let Some(suffix) = suffix {
                        let IrType::Int(t) =
                            c.resolve_type(&TypeExpr::Named(suffix.clone()), e.span, false)
                        else {
                            return None;
                        };
                        if i128::from(*value) > i128::from(t.max_i64()) {
                            c.error("integer literal out of range in BCD conversion", e.span);
                            return None;
                        }
                    }
                    Some(i128::from(*value))
                }
                ExprKind::Unary {
                    op: UnaryOp::Neg,
                    expr,
                } => integer(c, expr).map(|v| -v),
                ExprKind::Ident(name) => {
                    if let Some((IrType::Int(_), v)) = c.consts.get(name) {
                        return Some(i128::from(*v));
                    }
                    let (ty, _) = c.aggregate_consts.get(name)?.clone();
                    let IrType::Bcd { digits } = ty else {
                        return None;
                    };
                    let bytes = c.eval_const_bytes(e, &ty)?;
                    Some(i128::from(aun_ir::bcd::unpack(&bytes, digits)?))
                }
                ExprKind::Cast { expr, ty, .. } => {
                    let target = c.resolve_type(ty, e.span, false);
                    if let IrType::Bcd { digits } = target {
                        return integer(c, expr)
                            .map(|v| v.rem_euclid(i128::from(aun_ir::bcd::modulus(digits))));
                    }
                    let IrType::Int(t) = target else {
                        return None;
                    };
                    let v = integer(c, expr)?;
                    let modulus = 1i128 << t.bit_width();
                    let v = v.rem_euclid(modulus);
                    Some(if t.is_signed() && v >= modulus / 2 {
                        v - modulus
                    } else {
                        v
                    })
                }
                _ => None,
            }
        }
        let raw = integer(self, inner)?;
        let modulus = i128::from(aun_ir::bcd::modulus(digits));
        if !matches!(expr.kind, ExprKind::Cast { .. }) && !(0..modulus).contains(&raw) {
            self.error(
                "BCD literal out of range (use an explicit cast for modular conversion)",
                expr.span,
            );
            return None;
        }
        let value = raw.rem_euclid(modulus) as i64;
        Some(aun_ir::bcd::pack(value, digits))
    }
    fn synthesize_bcd_helper(
        &mut self,
        key: &str,
        params: Vec<(&str, IrType)>,
        ret_ty: IrType,
        build: impl FnOnce(&mut BcdMirBuilder),
    ) -> u32 {
        let name = format!("__aun_bcd_{key}");
        if let Some(sig) = self.fn_sigs.get(&name) {
            return sig.id;
        }
        let id = self.program.functions.len() as u32;
        let ptr_bytes = self.program.data_layout().pointer_bytes;
        let param_tys: Vec<IrType> = params.iter().map(|(_, ty)| ty.clone()).collect();
        let param_ranges = vec![None; param_tys.len()];
        self.fn_sigs.insert(
            name.clone(),
            FnSig {
                id,
                is_extern: false,
                is_unsafe: false,
                params: param_tys,
                param_ranges,
                ret_ty: ret_ty.clone(),
                ret_range: None,
            },
        );
        let mut builder = BcdMirBuilder::new(id, name, params, ret_ty, ptr_bytes);
        build(&mut builder);
        self.program.functions.push(builder.finish());
        id
    }
}

impl FnLowerer<'_> {
    pub(super) fn bcd_literal_uses_rom(&self) -> bool {
        // Harvard MCS-51 places `in_rom` globals in `CODE` space (`movc`), while BCD
        // helpers read `u16` pointers from `XData` (`movx`). All unified-address-space
        // targets can read deduplicated ROM BCD literals directly without RAM staging (#545).
        self.checker
            .program
            .target
            .as_ref()
            .and_then(|t| t.resolved_arch().ok())
            != Some(TargetArch::Mcs51)
    }

    pub(super) fn emit_bcd_bytes_to_addr(&mut self, dst_addr: ValueId, bytes: &[u8]) {
        for (i, &byte) in bytes.iter().enumerate() {
            let p = if i == 0 {
                dst_addr
            } else {
                let p = self.fresh_val();
                self.emit(IrInst::FieldAddr {
                    dst: p,
                    base: dst_addr,
                    byte_offset: i as u16,
                });
                p
            };
            let val = self.fresh_val();
            self.emit(IrInst::ConstInt {
                dst: val,
                ty: IrType::Int(IntType::U8),
                val: i64::from(byte),
            });
            self.emit(IrInst::StorePtr {
                addr: p,
                val,
                ty: IrType::Int(IntType::U8),
                volatile: false,
            });
        }
    }

    pub(super) fn bcd_literal(&mut self, bytes: Vec<u8>, digits: u8) -> (ValueId, IrType) {
        let ty = IrType::Bcd { digits };
        if self.bcd_literal_uses_rom() {
            let gid = self.checker.intern_bcd_rom_bytes(&bytes, digits);
            let addr = self.fresh_val();
            self.emit(IrInst::AddrGlobal {
                dst: addr,
                global: gid,
            });
            return (addr, ty);
        }
        let slot = self.alloc_local_slot("__bcd_literal".into(), ty.clone(), true);
        let addr = self.fresh_val();
        self.emit(IrInst::AddrLocal { dst: addr, slot });
        self.emit_bcd_bytes_to_addr(addr, &bytes);
        (addr, ty)
    }
    pub(super) fn bcd_snapshot(&mut self, addr: ValueId, digits: u8) -> ValueId {
        let out = self.bcd_out(digits);
        self.emit_aggregate_copy_to_addr(out, addr, &IrType::Bcd { digits });
        out
    }
    fn bcd_pointer(&mut self, addr: ValueId, ty: IrType) -> ValueId {
        let ptr_bytes = self.checker.program.data_layout().pointer_bytes;
        if ptr_bytes == 8 {
            // 64-bit targets pass BCD pointers directly as 8-byte `Ref` values without integer truncation.
            return addr;
        }
        let ptr_int = if ptr_bytes == 4 {
            IntType::U32
        } else {
            IntType::U16
        };
        let dst = self.fresh_val();
        self.emit(IrInst::Cast {
            dst,
            val: addr,
            from_ty: IrType::Ref {
                mutable: false,
                inner: Box::new(ty),
            },
            to_ty: IrType::Int(ptr_int),
        });
        dst
    }
    fn bcd_site(&mut self, span: Span) -> ValueId {
        let dst = self.fresh_val();
        let site = self.checker.program.intern_site(span);
        self.emit(IrInst::ConstInt {
            dst,
            ty: IrType::Int(IntType::U16),
            val: i64::from(site),
        });
        dst
    }
    fn bcd_out(&mut self, digits: u8) -> ValueId {
        let slot = self.alloc_local_slot("__bcd_result".into(), IrType::Bcd { digits }, true);
        let dst = self.fresh_val();
        self.emit(IrInst::AddrLocal { dst, slot });
        dst
    }
    fn bcd_invoke(&mut self, id: u32, args: Vec<ValueId>, ret: IrType) -> ValueId {
        let dst = if ret == IrType::Unit {
            None
        } else {
            Some(self.fresh_val())
        };
        self.emit(IrInst::Call {
            dst,
            func: id,
            args,
            site_id: None,
        });
        dst.unwrap_or(0)
    }

    pub(super) fn bcd_binary(
        &mut self,
        (lhs, digits): (ValueId, u8),
        (rhs, rty): (ValueId, IrType),
        (op, mode): (BinOp, ArithMode),
        span: Span,
    ) -> Option<(ValueId, IrType)> {
        self.bcd_binary_to((lhs, digits), (rhs, rty), (op, mode), span, None)
    }

    pub(super) fn bcd_binary_to(
        &mut self,
        (lhs, digits): (ValueId, u8),
        (rhs, rty): (ValueId, IrType),
        (op, mode): (BinOp, ArithMode),
        span: Span,
        destination: Option<ValueId>,
    ) -> Option<(ValueId, IrType)> {
        let shift = matches!(op, BinOp::Shl | BinOp::Shr);
        if rty
            != if shift {
                IrType::Int(IntType::U8)
            } else {
                IrType::Bcd { digits }
            }
        {
            self.checker.error(
                "BCD operands require identical digit widths; decimal shift counts must be u8",
                span,
            );
            return None;
        }
        let cmp = matches!(
            op,
            BinOp::Eq | BinOp::Ne | BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge
        );
        if !cmp && !shift && !matches!(op, BinOp::Add | BinOp::Sub) {
            self.checker.error("BCD supports +, -, decimal shifts and comparisons; bitwise, multiplication and division are not supported",span);
            return None;
        }
        let n = digits.div_ceil(2);
        let n_u32 = u32::from(n);
        let opname = match op {
            BinOp::Add => "add",
            BinOp::Sub => "sub",
            BinOp::Shl => "shl",
            BinOp::Shr => "shr",
            BinOp::Eq => "eq",
            BinOp::Ne => "ne",
            BinOp::Lt => "lt",
            BinOp::Le => "le",
            BinOp::Gt => "gt",
            _ => "ge",
        };
        if cmp {
            let l = self.bcd_pointer(lhs, IrType::Bcd { digits });
            let r = self.bcd_pointer(rhs, rty);
            let dst = self.fresh_val();
            let op = match op {
                BinOp::Eq => IrBinOp::Eq,
                BinOp::Ne => IrBinOp::Ne,
                BinOp::Lt => IrBinOp::Lt,
                BinOp::Le => IrBinOp::Le,
                BinOp::Gt => IrBinOp::Gt,
                _ => IrBinOp::Ge,
            };
            self.emit(IrInst::BcdCompare {
                dst,
                lhs: l,
                rhs: r,
                digits,
                op,
            });
            return Some((dst, IrType::Bool));
        }
        let out = destination.unwrap_or_else(|| self.bcd_out(digits));
        let o = self.bcd_pointer(out, IrType::Bcd { digits });
        let l = self.bcd_pointer(lhs, IrType::Bcd { digits });
        let site = self.bcd_site(span);
        let ptr_bytes = self.checker.program.data_layout().pointer_bytes;
        let out_ty = BcdMirBuilder::ptr_param_ty(ptr_bytes, true, n_u32);
        let in_ty = BcdMirBuilder::ptr_param_ty(ptr_bytes, false, n_u32);
        if shift {
            if op == BinOp::Shr
                && let Some(amount) =
                    self.func()
                        .blocks
                        .iter()
                        .flat_map(|b| &b.insts)
                        .find_map(|i| match i {
                            IrInst::ConstInt { dst, val, .. } if *dst == rhs => Some(*val as u8),
                            _ => None,
                        })
            {
                self.emit(IrInst::BcdRight {
                    out: o,
                    val: l,
                    digits,
                    amount,
                });
                return Some((out, IrType::Bcd { digits }));
            }

            let constant = self
                .func()
                .blocks
                .iter()
                .flat_map(|b| &b.insts)
                .find_map(|i| match i {
                    IrInst::ConstInt { dst, val, .. } if *dst == rhs => {
                        Some((*val as u8).min(digits))
                    }
                    _ => None,
                });
            let is_left = op == BinOp::Shl;
            let suffix = constant
                .map(|c| c.to_string())
                .unwrap_or_else(|| "dynamic".into());
            let id = self.checker.synthesize_bcd_helper(
                &format!("{opname}_{digits}_{suffix}"),
                vec![
                    ("out", out_ty),
                    ("lhs", in_ty),
                    ("amount", IrType::Int(IntType::U8)),
                    ("site", IrType::Int(IntType::U16)),
                ],
                IrType::Unit,
                |b| {
                    let u8t = IrType::Int(IntType::U8);
                    let p_out = b.load(0);
                    let p_lhs = b.load(1);
                    let p_amt = b.load(2);
                    let p_site = b.load(3);
                    let lbytes = b.read_bytes(p_lhs, digits);
                    let indices: Vec<u8> = if is_left {
                        (0..n).collect()
                    } else {
                        (0..n).rev().collect()
                    };
                    if let Some(count) = constant {
                        if is_left && count > 0 {
                            let mut any_lost: Option<ValueId> = None;
                            for d in (digits - count)..digits {
                                let nib = b.nibble(lbytes[usize::from(d / 2)], d % 2 == 1);
                                any_lost = Some(match any_lost {
                                    None => nib,
                                    Some(acc) => b.bin(IrBinOp::BitOr, u8t.clone(), acc, nib),
                                });
                            }
                            if let Some(lost_bits) = any_lost {
                                let z = b.cu8(0);
                                let ok = b.bin(IrBinOp::Eq, u8t.clone(), lost_bits, z);
                                b.emit(IrInst::Check {
                                    cond: ok,
                                    site: p_site,
                                    code: PanicCode::Overflow,
                                    kind: Some(CheckKind::Overflow),
                                });
                            }
                        }
                        let offset = count / 2;
                        let odd_shift = count % 2 == 1;
                        let mut carry = if odd_shift { Some(b.cu8(0)) } else { None };
                        for i in indices {
                            let source = if is_left {
                                i.checked_sub(offset)
                            } else {
                                i.checked_add(offset).filter(|v| *v < n)
                            };
                            let val = source
                                .map(|j| lbytes[usize::from(j)])
                                .unwrap_or_else(|| b.cu8(0));
                            b.write_byte(p_out, i, val);
                            if let Some(c) = carry {
                                let addr = b.byte_addr(p_out, i);
                                let next_c = b.val();
                                b.emit(IrInst::BcdShiftByte {
                                    dst: next_c,
                                    addr,
                                    carry: c,
                                    left: is_left,
                                });
                                carry = Some(next_c);
                            }
                        }
                        if is_left {
                            b.mask_top_nibble(p_out, digits);
                        }
                        b.term(Terminator::Return(None));
                    } else {
                        for i in 0..n {
                            b.write_byte(p_out, i, lbytes[usize::from(i)]);
                        }
                        let count_slot = b.local("count", u8t.clone());
                        b.store(count_slot, p_amt);
                        let c_dig = b.cu8(digits);
                        let too_big = b.bin(IrBinOp::Gt, u8t.clone(), p_amt, c_dig);
                        let clamp_bb = b.bb();
                        let cond_bb = b.bb();
                        let body_bb = b.bb();
                        let exit_bb = b.bb();
                        b.func.loop_bounds.insert(cond_bb, u32::from(digits));
                        b.term(Terminator::Branch {
                            cond: too_big,
                            then_bb: clamp_bb,
                            else_bb: cond_bb,
                        });

                        b.switch(clamp_bb);
                        let c_dig_clamped = b.cu8(digits);
                        b.store(count_slot, c_dig_clamped);
                        b.term(Terminator::Goto(cond_bb));

                        b.switch(cond_bb);
                        let cur = b.load(count_slot);
                        let z = b.cu8(0);
                        let more = b.bin(IrBinOp::Gt, u8t.clone(), cur, z);
                        b.term(Terminator::Branch {
                            cond: more,
                            then_bb: body_bb,
                            else_bb: exit_bb,
                        });

                        b.switch(body_bb);
                        let mut carry = b.cu8(0);
                        for i in indices {
                            let addr = b.byte_addr(p_out, i);
                            let next_c = b.val();
                            b.emit(IrInst::BcdShiftByte {
                                dst: next_c,
                                addr,
                                carry,
                                left: is_left,
                            });
                            carry = next_c;
                        }
                        if is_left {
                            let lost = if digits % 2 == 1 {
                                let top = b.read_byte(p_out, n - 1);
                                let hi_mask = b.cu8(0xF0);
                                let top_hi = b.bin(IrBinOp::BitAnd, u8t.clone(), top, hi_mask);
                                b.bin(IrBinOp::BitOr, u8t.clone(), carry, top_hi)
                            } else {
                                carry
                            };
                            let z2 = b.cu8(0);
                            let ok = b.bin(IrBinOp::Eq, u8t.clone(), lost, z2);
                            b.emit(IrInst::Check {
                                cond: ok,
                                site: p_site,
                                code: PanicCode::Overflow,
                                kind: Some(CheckKind::Overflow),
                            });
                            b.mask_top_nibble(p_out, digits);
                        }
                        let one = b.cu8(1);
                        let next_cnt = b.bin(IrBinOp::Sub, u8t, cur, one);
                        b.store(count_slot, next_cnt);
                        b.term(Terminator::Goto(cond_bb));

                        b.switch(exit_bb);
                        b.term(Terminator::Return(None));
                    }
                },
            );
            self.bcd_invoke(id, vec![o, l, rhs, site], IrType::Unit);
        } else {
            let subtract = op == BinOp::Sub;
            let id = self.checker.synthesize_bcd_helper(
                &format!("{opname}_{digits}_{}", mode_name(mode)),
                vec![
                    ("out", out_ty),
                    ("lhs", in_ty.clone()),
                    ("rhs", in_ty),
                    ("site", IrType::Int(IntType::U16)),
                ],
                IrType::Unit,
                |b| {
                    let u8t = IrType::Int(IntType::U8);
                    let p_out = b.load(0);
                    let p_lhs = b.load(1);
                    let p_rhs = b.load(2);
                    let p_site = b.load(3);
                    let carry = b.val();
                    b.emit(IrInst::BcdChain {
                        dst: carry,
                        out: p_out,
                        lhs: p_lhs,
                        rhs: p_rhs,
                        digits,
                        subtract,
                    });
                    match mode {
                        ArithMode::Checked => {
                            let z = b.cu8(0);
                            let ok = b.bin(IrBinOp::Eq, u8t, carry, z);
                            b.emit(IrInst::Check {
                                cond: ok,
                                site: p_site,
                                code: PanicCode::Overflow,
                                kind: Some(CheckKind::Overflow),
                            });
                            b.term(Terminator::Return(None));
                        }
                        ArithMode::Saturating => {
                            let z = b.cu8(0);
                            let lost = b.bin(IrBinOp::Ne, u8t, carry, z);
                            let sat_bb = b.bb();
                            let done_bb = b.bb();
                            b.term(Terminator::Branch {
                                cond: lost,
                                then_bb: sat_bb,
                                else_bb: done_bb,
                            });
                            b.switch(sat_bb);
                            for i in 0..n {
                                let v = if subtract {
                                    0u8
                                } else if digits % 2 == 1 && i == n - 1 {
                                    9u8
                                } else {
                                    0x99u8
                                };
                                let cv = b.cu8(v);
                                b.write_byte(p_out, i, cv);
                            }
                            b.term(Terminator::Goto(done_bb));
                            b.switch(done_bb);
                            b.term(Terminator::Return(None));
                        }
                        ArithMode::Wrapping => {
                            b.term(Terminator::Return(None));
                        }
                    }
                },
            );
            let r = self.bcd_pointer(rhs, rty);
            self.bcd_invoke(id, vec![o, l, r, site], IrType::Unit);
        }
        Some((out, IrType::Bcd { digits }))
    }
    pub(super) fn bcd_cast(
        &mut self,
        val: ValueId,
        from: IrType,
        to: IrType,
        span: Span,
    ) -> Option<(ValueId, IrType)> {
        let ptr_bytes = self.checker.program.data_layout().pointer_bytes;
        match (&from, &to) {
            (IrType::Int(int), IrType::Bcd { digits }) => {
                let out = self.bcd_out(*digits);
                self.emit(IrInst::BcdFromInt {
                    out,
                    val,
                    int: *int,
                    digits: *digits,
                });
                Some((out, to))
            }
            (IrType::Bcd { digits }, IrType::Int(int)) => {
                let digits = *digits;
                let int = *int;
                let u = unsigned(int);
                let in_ty =
                    BcdMirBuilder::ptr_param_ty(ptr_bytes, false, u32::from(digits.div_ceil(2)));
                let id = self.checker.synthesize_bcd_helper(
                    &format!("to_{digits}_{int}"),
                    vec![("lhs", in_ty), ("site", IrType::Int(IntType::U16))],
                    IrType::Int(int),
                    |b| {
                        let p_lhs = b.load(0);
                        let lbytes = b.read_bytes(p_lhs, digits);
                        let uty = IrType::Int(u);
                        let u8t = IrType::Int(IntType::U8);
                        let mut res: Option<ValueId> = None;
                        for d in (0..digits).rev() {
                            let dig = b.nibble(lbytes[usize::from(d / 2)], d % 2 == 1);
                            let dig_u = if u == IntType::U8 {
                                dig
                            } else {
                                b.cast(dig, u8t.clone(), uty.clone())
                            };
                            res = Some(match res {
                                None => dig_u,
                                Some(acc) => {
                                    let c3 = b.cint(u, 3);
                                    let c1 = b.cint(u, 1);
                                    let mul8 = b.bin(IrBinOp::Shl, uty.clone(), acc, c3);
                                    let mul2 = b.bin(IrBinOp::Shl, uty.clone(), acc, c1);
                                    let mul10 = b.bin(IrBinOp::Add, uty.clone(), mul8, mul2);
                                    b.bin(IrBinOp::Add, uty.clone(), mul10, dig_u)
                                }
                            });
                        }
                        let acc = res.unwrap_or_else(|| b.cint(u, 0));
                        let out_v = if int == u {
                            acc
                        } else {
                            b.cast(acc, uty, IrType::Int(int))
                        };
                        b.term(Terminator::Return(Some(out_v)));
                    },
                );
                let ptr = self.bcd_pointer(val, from);
                let site = self.bcd_site(span);
                Some((self.bcd_invoke(id, vec![ptr, site], to.clone()), to))
            }
            (IrType::Bcd { digits }, IrType::Bcd { digits: dest }) => {
                let digits = *digits;
                let dest = *dest;
                if dest >= digits && dest.div_ceil(2) == digits.div_ceil(2) {
                    let dst = self.fresh_val();
                    self.emit(IrInst::Cast {
                        dst,
                        val,
                        from_ty: IrType::Ref {
                            mutable: false,
                            inner: Box::new(from.clone()),
                        },
                        to_ty: IrType::Ref {
                            mutable: false,
                            inner: Box::new(to.clone()),
                        },
                    });
                    return Some((dst, to));
                }

                let out_ty =
                    BcdMirBuilder::ptr_param_ty(ptr_bytes, true, u32::from(dest.div_ceil(2)));
                let in_ty =
                    BcdMirBuilder::ptr_param_ty(ptr_bytes, false, u32::from(digits.div_ceil(2)));
                let id = self.checker.synthesize_bcd_helper(
                    &format!("resize_{digits}_{dest}"),
                    vec![
                        ("out", out_ty),
                        ("lhs", in_ty),
                        ("site", IrType::Int(IntType::U16)),
                    ],
                    IrType::Unit,
                    |b| {
                        let p_out = b.load(0);
                        let p_lhs = b.load(1);
                        let lbytes = b.read_bytes(p_lhs, digits);
                        let src_n = digits.div_ceil(2);
                        let dst_n = dest.div_ceil(2);
                        for i in 0..dst_n {
                            let mut v = if i < src_n {
                                lbytes[usize::from(i)]
                            } else {
                                b.cu8(0)
                            };
                            if dest % 2 == 1 && i == dest / 2 {
                                v = b.nibble(v, false);
                            }
                            b.write_byte(p_out, i, v);
                        }
                        b.term(Terminator::Return(None));
                    },
                );
                let out = self.bcd_out(dest);
                let o = self.bcd_pointer(out, to.clone());
                let l = self.bcd_pointer(val, from);
                let site = self.bcd_site(span);
                self.bcd_invoke(id, vec![o, l, site], IrType::Unit);
                Some((out, to))
            }
            _ => {
                self.checker
                    .error("BCD casts require integer or BCD types", span);
                None
            }
        }
    }
    pub(super) fn bcd_intrinsic(
        &mut self,
        name: &str,
        args: &[Expr],
        span: Span,
    ) -> Option<(ValueId, IrType)> {
        let ptr_bytes = self.checker.program.data_layout().pointer_bytes;
        let ptr_ty = IrType::Int(if ptr_bytes == 4 {
            IntType::U32
        } else {
            IntType::U16
        });
        if matches!(name, "__aun_bcd_chain_add" | "__aun_bcd_chain_sub") {
            if args.len() != 4 {
                self.checker.error("invalid BCD chain arguments", span);
                return None;
            }
            let mut values = Vec::new();
            for arg in &args[..3] {
                let expected = if ptr_bytes == 8 { None } else { Some(&ptr_ty) };
                let (v, t) = self.lower_expr(arg, expected)?;
                let ok = if ptr_bytes == 8 {
                    matches!(t, IrType::Ref { .. })
                } else {
                    t == ptr_ty
                };
                if !ok {
                    self.checker.error("BCD chain expects byte pointers", span);
                    return None;
                }
                values.push(v);
            }
            let ExprKind::IntLit { value: digits, .. } = args[3].kind else {
                self.checker
                    .error("BCD chain digit count must be constant", span);
                return None;
            };
            if !(1..=16).contains(&digits) {
                self.checker.error("invalid BCD chain digit count", span);
                return None;
            }
            let dst = self.fresh_val();
            self.emit(IrInst::BcdChain {
                dst,
                out: values[0],
                lhs: values[1],
                rhs: values[2],
                digits: digits as u8,
                subtract: name.ends_with("sub"),
            });
            return Some((dst, IrType::Int(IntType::U8)));
        }
        let byte = matches!(name, "__aun_bcd_byte_add" | "__aun_bcd_byte_sub");
        let shift = matches!(name, "__aun_bcd_shift_left" | "__aun_bcd_shift_right");
        if args.len() != if byte { 3 } else { 2 } {
            self.checker
                .error("invalid internal BCD intrinsic arguments", span);
            return None;
        }
        let types = if byte {
            vec![IrType::Int(IntType::U8); 3]
        } else if shift {
            vec![ptr_ty, IrType::Int(IntType::U8)]
        } else {
            vec![IrType::Bool, IrType::Int(IntType::U16)]
        };
        let mut vals = Vec::new();
        for (idx, (arg, ty)) in args.iter().zip(types).enumerate() {
            let is_ref_arg = shift && idx == 0 && ptr_bytes == 8;
            let expected = if is_ref_arg { None } else { Some(&ty) };
            let (v, t) = self.lower_expr(arg, expected)?;
            let ok = if is_ref_arg {
                matches!(t, IrType::Ref { .. })
            } else {
                t == ty
            };
            if !ok {
                self.checker
                    .error("invalid internal BCD intrinsic type", span);
                return None;
            }
            vals.push(v);
        }
        if byte {
            let dst = self.fresh_val();
            self.emit(IrInst::BcdByte {
                dst,
                lhs: vals[0],
                rhs: vals[1],
                carry: vals[2],
                subtract: name.ends_with("sub"),
            });
            Some((dst, IrType::Int(IntType::U16)))
        } else if shift {
            let dst = self.fresh_val();
            self.emit(IrInst::BcdShiftByte {
                dst,
                addr: vals[0],
                carry: vals[1],
                left: name.ends_with("left"),
            });
            Some((dst, IrType::Int(IntType::U8)))
        } else {
            self.emit(IrInst::Check {
                cond: vals[0],
                site: vals[1],
                code: if name == "__aun_bcd_valid" {
                    PanicCode::InvalidBcd
                } else {
                    PanicCode::Overflow
                },
                kind: if name == "__aun_bcd_valid" {
                    None
                } else {
                    Some(CheckKind::Overflow)
                },
            });
            Some((0, IrType::Unit))
        }
    }
    pub(super) fn bcd_method(
        &mut self,
        addr: ValueId,
        digits: u8,
        method: &str,
        args: &[Expr],
        span: Span,
    ) -> Option<(ValueId, IrType)> {
        if args.len() != 1 {
            self.checker.error("BCD method expects one argument", span);
            return None;
        }
        // #147: `m.digit(k)` with a compile-time constant `k` reads the nibble in place
        // (no snapshot, no `__aun_bcd_digit_N` call, and VRP knows the result is in 0..=9).
        let const_digit_k = if method == "digit" {
            match &args[0].kind {
                ExprKind::IntLit { value, .. } => Some(*value as i64),
                ExprKind::Ident(name) => self
                    .checker
                    .consts
                    .get(name)
                    .filter(|(ty, _)| *ty == IrType::Int(IntType::U8))
                    .map(|(_, v)| *v),
                _ => None,
            }
        } else {
            None
        };
        if let Some(k) = const_digit_k {
            let u8_ty = IrType::Int(IntType::U8);
            if k < 0 || k >= i64::from(digits) {
                let z = self.fresh_val();
                self.emit(IrInst::ConstInt {
                    dst: z,
                    ty: u8_ty.clone(),
                    val: 0,
                });
                self.val_ranges.insert(z, IntRange::new(0, 0));
                return Some((z, u8_ty));
            }
            let site_id = self.checker.program.intern_site(span);
            let byte_off = (k as u16) / 2;
            let baddr = if byte_off == 0 {
                addr
            } else {
                let a = self.fresh_val();
                self.emit(IrInst::FieldAddr {
                    dst: a,
                    base: addr,
                    byte_offset: byte_off,
                });
                a
            };
            let raw = self.fresh_val();
            self.emit(IrInst::LoadPtr {
                dst: raw,
                addr: baddr,
                ty: u8_ty.clone(),
                volatile: false,
            });
            let dst = self.fresh_val();
            if k % 2 == 0 {
                let mask = self.fresh_val();
                self.emit(IrInst::ConstInt {
                    dst: mask,
                    ty: u8_ty.clone(),
                    val: 0x0F,
                });
                self.emit(IrInst::BinOp {
                    dst,
                    op: IrBinOp::BitAnd,
                    mode: ArithMode::Wrapping,
                    ty: u8_ty.clone(),
                    lhs: raw,
                    rhs: mask,
                    site_id,
                });
            } else {
                let sh = self.fresh_val();
                self.emit(IrInst::ConstInt {
                    dst: sh,
                    ty: u8_ty.clone(),
                    val: 4,
                });
                self.emit(IrInst::BinOp {
                    dst,
                    op: IrBinOp::Shr,
                    mode: ArithMode::Wrapping,
                    ty: u8_ty.clone(),
                    lhs: raw,
                    rhs: sh,
                    site_id,
                });
            }
            self.val_ranges.insert(dst, IntRange::new(0, 9));
            return Some((dst, u8_ty));
        }
        let addr = self.bcd_snapshot(addr, digits);
        let ptr_bytes = self.checker.program.data_layout().pointer_bytes;
        let in_ty = BcdMirBuilder::ptr_param_ty(ptr_bytes, false, u32::from(digits.div_ceil(2)));
        let (arg, id, ret) = match method {
            "digit" => {
                let (v, t) = self.lower_expr(&args[0], Some(&IrType::Int(IntType::U8)))?;
                if t != IrType::Int(IntType::U8) {
                    self.checker.error("digit index must be u8", span);
                    return None;
                }
                let id = self.checker.synthesize_bcd_helper(
                    &format!("digit_{digits}"),
                    vec![
                        ("lhs", in_ty),
                        ("index", IrType::Int(IntType::U8)),
                        ("site", IrType::Int(IntType::U16)),
                    ],
                    IrType::Int(IntType::U8),
                    |b| {
                        let u8t = IrType::Int(IntType::U8);
                        let p_lhs = b.load(0);
                        let p_idx = b.load(1);
                        let lbytes = b.read_bytes(p_lhs, digits);
                        for d in 0..digits {
                            let c_d = b.cu8(d);
                            let eq = b.bin(IrBinOp::Eq, u8t.clone(), p_idx, c_d);
                            let hit_bb = b.bb();
                            let next_bb = b.bb();
                            b.term(Terminator::Branch {
                                cond: eq,
                                then_bb: hit_bb,
                                else_bb: next_bb,
                            });
                            b.switch(hit_bb);
                            let nib = b.nibble(lbytes[usize::from(d / 2)], d % 2 == 1);
                            b.term(Terminator::Return(Some(nib)));
                            b.switch(next_bb);
                        }
                        let z = b.cu8(0);
                        b.term(Terminator::Return(Some(z)));
                    },
                );
                (v, id, IrType::Int(IntType::U8))
            }
            "to_ascii" => {
                let arr_ty = IrType::Array {
                    elem: Box::new(IrType::Int(IntType::U8)),
                    len: u32::from(digits),
                };
                let ty = IrType::Ref {
                    mutable: true,
                    inner: Box::new(arr_ty.clone()),
                };
                let (v, t) = self.lower_expr(&args[0], Some(&ty))?;
                if t != ty {
                    self.checker
                        .error("to_ascii requires &mut [u8; digits]", span);
                    return None;
                }
                let out_ty = BcdMirBuilder::ptr_param_ty(ptr_bytes, true, u32::from(digits));
                let id = self.checker.synthesize_bcd_helper(
                    &format!("to_ascii_{digits}"),
                    vec![
                        ("lhs", in_ty),
                        ("out", out_ty),
                        ("site", IrType::Int(IntType::U16)),
                    ],
                    IrType::Unit,
                    |b| {
                        let u8t = IrType::Int(IntType::U8);
                        let p_lhs = b.load(0);
                        let p_out = b.load(1);
                        let lbytes = b.read_bytes(p_lhs, digits);
                        for d in 0..digits {
                            let p = digits - 1 - d;
                            let nib = b.nibble(lbytes[usize::from(p / 2)], p % 2 == 1);
                            let ascii0 = b.cu8(b'0');
                            let ch = b.bin(IrBinOp::Add, u8t.clone(), nib, ascii0);
                            b.write_byte(p_out, d, ch);
                        }
                        b.term(Terminator::Return(None));
                    },
                );
                let ptr = self.bcd_pointer(v, arr_ty);
                (ptr, id, IrType::Unit)
            }
            _ => {
                self.checker
                    .error("unknown BCD method (expected digit or to_ascii)", span);
                return None;
            }
        };
        let l = self.bcd_pointer(addr, IrType::Bcd { digits });
        let site = self.bcd_site(span);
        Some((self.bcd_invoke(id, vec![l, arg, site], ret.clone()), ret))
    }
}

impl FnLowerer<'_> {
    fn bcd_store(&mut self, slot: SlotId, val: ValueId, ty: IrType) {
        self.emit(IrInst::StoreLocal { slot, val, ty });
    }
    #[allow(clippy::too_many_arguments)]
    pub(super) fn lower_for_bcd(
        &mut self,
        var: &str,
        value: &Expr,
        (msd, padded): (bool, bool),
        body: &Block,
        max_iters: Option<u32>,
        unroll_pct: Option<u8>,
        span: Span,
    ) {
        // When traversing a read-only BCD place (`G_SCORE`, local `bcd<N>`, or `&bcd<N>`) whose
        // body performs no calls, inline asm, or mutations to it, read directly in place instead
        // of emitting a redundant `MemCopy` (`ldir`) snapshot (#355).
        let (mut addr, mut ty) = if let ExprKind::Ident(name) = &value.kind
            && !block_may_mutate_bcd(body, Some(name.as_str()))
            && let Some((lv_addr, lv_ty, _is_mut, is_vol)) = self.lower_lvalue_ext(value)
            && !is_vol
        {
            match lv_ty {
                IrType::Bcd { .. } => (lv_addr, lv_ty),
                IrType::Ref {
                    mutable: false,
                    inner,
                } if matches!(inner.as_ref(), IrType::Bcd { .. })
                    && !block_may_mutate_bcd(body, None) =>
                {
                    let ptr = self.fresh_val();
                    self.emit(IrInst::LoadPtr {
                        dst: ptr,
                        addr: lv_addr,
                        ty: IrType::Ref {
                            mutable: false,
                            inner: inner.clone(),
                        },
                        volatile: false,
                    });
                    (ptr, *inner)
                }
                _ => {
                    let Some(pair) = self.lower_expr(value, None) else {
                        return;
                    };
                    pair
                }
            }
        } else {
            let Some(pair) = self.lower_expr(value, None) else {
                return;
            };
            pair
        };
        if let IrType::Ref { mutable, inner } = ty {
            ty = *inner;
            if let IrType::Bcd { digits } = ty
                && (mutable || block_may_mutate_bcd(body, None))
            {
                addr = self.bcd_snapshot(addr, digits);
            }
        }
        let IrType::Bcd { digits } = ty else {
            self.checker
                .error("digit traversal requires a BCD value or reference", span);
            return;
        };
        if padded && should_unroll_for_bcd(digits, body) {
            let site_id = self.checker.program.intern_site(span);
            let u8ty = IrType::Int(IntType::U8);
            let n_bytes = usize::from(digits.div_ceil(2));
            let mut loaded_bytes = Vec::with_capacity(n_bytes);
            for byte_idx in 0..n_bytes {
                let byte_addr = if byte_idx == 0 {
                    addr
                } else {
                    let fa = self.fresh_val();
                    self.emit(IrInst::FieldAddr {
                        dst: fa,
                        base: addr,
                        byte_offset: byte_idx as u16,
                    });
                    fa
                };
                let b = self.fresh_val();
                self.emit(IrInst::LoadPtr {
                    dst: b,
                    addr: byte_addr,
                    ty: u8ty.clone(),
                    volatile: false,
                });
                loaded_bytes.push(b);
            }
            self.scopes.push(HashMap::new());
            let digit = self.alloc_local(var.to_string(), u8ty.clone(), false);
            let exit_bb = self.new_block();
            let order: Vec<u8> = if msd {
                (0..digits).rev().collect()
            } else {
                (0..digits).collect()
            };
            for (step_idx, d_idx) in order.into_iter().enumerate() {
                let b = loaded_bytes[usize::from(d_idx / 2)];
                let d_val = if d_idx % 2 == 1 {
                    let four = self.emit_u8_const(4);
                    self.emit_u8_op(IrBinOp::Shr, b, four, site_id)
                } else {
                    let mask = self.emit_u8_const(15);
                    self.emit_u8_op(IrBinOp::BitAnd, b, mask, site_id)
                };
                self.bcd_store(digit, d_val, u8ty.clone());
                let next_bb = if step_idx + 1 == usize::from(digits) {
                    exit_bb
                } else {
                    self.new_block()
                };
                self.loop_stack.push((next_bb, exit_bb));
                self.lower_block(body, None);
                self.loop_stack.pop();
                if !self.is_terminated() {
                    self.set_term(Terminator::Goto(next_bb));
                }
                self.cur_bb = next_bb;
            }
            self.scopes.pop();
            return;
        }
        let ptr = self.bcd_pointer(addr, ty);
        let length = if padded {
            self.emit_u8_const(i64::from(digits))
        } else {
            let ptr_bytes = self.checker.program.data_layout().pointer_bytes;
            let in_ty =
                BcdMirBuilder::ptr_param_ty(ptr_bytes, false, u32::from(digits.div_ceil(2)));
            let fid = self.checker.synthesize_bcd_helper(
                &format!("digit_count_{digits}"),
                vec![("lhs", in_ty)],
                IrType::Int(IntType::U8),
                |b| {
                    let u8t = IrType::Int(IntType::U8);
                    let p_lhs = b.load(0);
                    let lbytes = b.read_bytes(p_lhs, digits);
                    for i in (0..digits.div_ceil(2)).rev() {
                        let byte_v = lbytes[usize::from(i)];
                        if i * 2 + 1 < digits {
                            let c16 = b.cu8(16);
                            let ge16 = b.bin(IrBinOp::Ge, u8t.clone(), byte_v, c16);
                            let hit_bb = b.bb();
                            let next_bb = b.bb();
                            b.term(Terminator::Branch {
                                cond: ge16,
                                then_bb: hit_bb,
                                else_bb: next_bb,
                            });
                            b.switch(hit_bb);
                            let rv = b.cu8(i * 2 + 2);
                            b.term(Terminator::Return(Some(rv)));
                            b.switch(next_bb);
                        }
                        if i > 0 {
                            let z = b.cu8(0);
                            let nz = b.bin(IrBinOp::Ne, u8t.clone(), byte_v, z);
                            let hit_bb = b.bb();
                            let next_bb = b.bb();
                            b.term(Terminator::Branch {
                                cond: nz,
                                then_bb: hit_bb,
                                else_bb: next_bb,
                            });
                            b.switch(hit_bb);
                            let rv = b.cu8(i * 2 + 1);
                            b.term(Terminator::Return(Some(rv)));
                            b.switch(next_bb);
                        }
                    }
                    let one = b.cu8(1);
                    b.term(Terminator::Return(Some(one)));
                },
            );
            self.bcd_invoke(fid, vec![ptr], IrType::Int(IntType::U8))
        };
        let site_id = self.checker.program.intern_site(span);
        let u8ty = IrType::Int(IntType::U8);
        let n_bytes = u32::from(digits).div_ceil(2);
        self.scopes.push(HashMap::new());
        // #355: Keep only a single `u8` digit index (`__bcd_idx`) across the loop instead of
        // 4 iterator state locals (`cursor`, `packed`, `high`, `remaining`) so Z80 keeps the
        // iterator in registers with zero static RAM spills.
        let idx_slot = self.alloc_local_slot("__bcd_idx".into(), u8ty.clone(), true);
        let digit = self.alloc_local(var.to_string(), u8ty.clone(), false);
        let init_idx = if msd {
            let one = self.emit_u8_const(1);
            self.emit_u8_op(IrBinOp::Sub, length, one, site_id)
        } else {
            self.emit_u8_const(0)
        };
        self.bcd_store(idx_slot, init_idx, u8ty.clone());
        let cond_bb = self.new_block();
        let high_bb = self.new_block();
        let low_bb = self.new_block();
        let body_bb = self.new_block();
        let step_bb = self.new_block();
        let exit_bb = self.new_block();
        self.func_mut()
            .loop_bounds
            .insert(cond_bb, max_iters.unwrap_or(u32::from(digits)));
        if let Some(pct) = unroll_pct {
            self.func_mut().unroll_hints.insert(cond_bb, pct);
        }
        self.set_term(Terminator::Goto(cond_bb));
        self.cur_bb = cond_bb;
        let cur_idx = self.emit_load_u8(idx_slot);
        let one_shift = self.emit_u8_const(1);
        let byte_off = self.emit_u8_op(IrBinOp::Shr, cur_idx, one_shift, site_id);
        let byte_addr = self.fresh_val();
        self.emit(IrInst::IndexAddr {
            dst: byte_addr,
            base: addr,
            index: byte_off,
            elem_size: 1,
            len: n_bytes,
            site_id,
        });
        let byte_val = self.fresh_val();
        self.emit(IrInst::LoadPtr {
            dst: byte_val,
            addr: byte_addr,
            ty: u8ty.clone(),
            volatile: false,
        });
        let one_mask = self.emit_u8_const(1);
        let nibble_bit = self.emit_u8_op(IrBinOp::BitAnd, cur_idx, one_mask, site_id);
        let zero = self.emit_u8_const(0);
        let is_high = self.emit_u8_op(IrBinOp::Ne, nibble_bit, zero, site_id);
        self.set_term(Terminator::Branch {
            cond: is_high,
            then_bb: high_bb,
            else_bb: low_bb,
        });
        for (bb, op, k) in [(high_bb, IrBinOp::Shr, 4), (low_bb, IrBinOp::BitAnd, 15)] {
            self.cur_bb = bb;
            let k = self.emit_u8_const(k);
            let d = self.emit_u8_op(op, byte_val, k, site_id);
            self.bcd_store(digit, d, u8ty.clone());
            self.set_term(Terminator::Goto(body_bb));
        }
        self.cur_bb = body_bb;
        self.loop_stack.push((step_bb, exit_bb));
        self.lower_block(body, None);
        self.loop_stack.pop();
        if !self.is_terminated() {
            self.set_term(Terminator::Goto(step_bb));
        }
        self.cur_bb = step_bb;
        let cur_step = self.emit_load_u8(idx_slot);
        if msd {
            let zero = self.emit_u8_const(0);
            let more = self.emit_u8_op(IrBinOp::Ne, cur_step, zero, site_id);
            let dec_bb = self.new_block();
            self.set_term(Terminator::Branch {
                cond: more,
                then_bb: dec_bb,
                else_bb: exit_bb,
            });
            self.cur_bb = dec_bb;
            let one = self.emit_u8_const(1);
            let next = self.emit_u8_op(IrBinOp::Sub, cur_step, one, site_id);
            self.bcd_store(idx_slot, next, u8ty);
            self.set_term(Terminator::Goto(cond_bb));
        } else {
            let one = self.emit_u8_const(1);
            let next = self.emit_u8_op(IrBinOp::Add, cur_step, one, site_id);
            self.bcd_store(idx_slot, next, u8ty);
            let more = self.emit_u8_op(IrBinOp::Lt, next, length, site_id);
            self.set_term(Terminator::Branch {
                cond: more,
                then_bb: cond_bb,
                else_bb: exit_bb,
            });
        }
        self.scopes.pop();
        self.cur_bb = exit_bb;
    }
}

impl FnLowerer<'_> {
    pub(super) fn bcd_from_packed(
        &mut self,
        digits: u8,
        bytes: &Expr,
        span: Span,
    ) -> Option<(ValueId, IrType)> {
        let raw_ty = IrType::Array {
            elem: Box::new(IrType::Int(IntType::U8)),
            len: u32::from(digits).div_ceil(2),
        };
        let expected = IrType::Ref {
            mutable: false,
            inner: Box::new(raw_ty.clone()),
        };
        let (src, ty) = self.lower_expr(bytes, Some(&expected))?;
        if !matches!(ty,IrType::Ref{ref inner,..} if **inner==raw_ty) {
            self.checker.error(
                "BCD from expects a reference to exactly ceil(N/2) packed bytes",
                span,
            );
            return None;
        }
        let slot = self.alloc_local_slot("__bcd_packed_input".into(), raw_ty.clone(), true);
        let snapshot = self.fresh_val();
        self.emit(IrInst::AddrLocal {
            dst: snapshot,
            slot,
        });
        self.emit_aggregate_copy_to_addr(snapshot, src, &raw_ty);
        let ptr = self.bcd_pointer(snapshot, raw_ty.clone());
        let site = self.bcd_site(span);
        let ptr_bytes = self.checker.program.data_layout().pointer_bytes;
        let in_ty = BcdMirBuilder::ptr_param_ty(ptr_bytes, false, u32::from(digits.div_ceil(2)));
        let fid = self.checker.synthesize_bcd_helper(
            &format!("from_packed_{digits}"),
            vec![("lhs", in_ty), ("site", IrType::Int(IntType::U16))],
            IrType::Unit,
            |b| {
                let u8t = IrType::Int(IntType::U8);
                let p_lhs = b.load(0);
                let p_site = b.load(1);
                let lbytes = b.read_bytes(p_lhs, digits);
                let n = digits.div_ceil(2);
                for i in 0..n {
                    let lv = lbytes[usize::from(i)];
                    let nine = b.cu8(9);
                    let valid = if digits % 2 == 1 && i == digits / 2 {
                        b.bin(IrBinOp::Le, u8t.clone(), lv, nine)
                    } else {
                        let lo = b.nibble(lv, false);
                        let hi = b.nibble(lv, true);
                        let lo_ok = b.bin(IrBinOp::Le, u8t.clone(), lo, nine);
                        let hi_ok = b.bin(IrBinOp::Le, u8t.clone(), hi, nine);
                        b.bin(IrBinOp::BitAnd, IrType::Bool, lo_ok, hi_ok)
                    };
                    b.emit(IrInst::Check {
                        cond: valid,
                        site: p_site,
                        code: PanicCode::InvalidBcd,
                        kind: None,
                    });
                }
                b.term(Terminator::Return(None));
            },
        );
        self.bcd_invoke(fid, vec![ptr, site], IrType::Unit);
        let out = self.bcd_out(digits);
        self.emit_aggregate_copy_to_addr(out, snapshot, &raw_ty);
        Some((out, IrType::Bcd { digits }))
    }
}

pub(super) fn expr_has_control_flow(expr: &Expr) -> bool {
    match &expr.kind {
        ExprKind::If { .. } | ExprKind::Match { .. } | ExprKind::Block(_) => true,
        ExprKind::Binary { lhs, rhs, .. } => {
            expr_has_control_flow(lhs) || expr_has_control_flow(rhs)
        }
        ExprKind::Unary { expr: e, .. }
        | ExprKind::Cast { expr: e, .. }
        | ExprKind::Field { base: e, .. }
        | ExprKind::Deref(e)
        | ExprKind::Ref { expr: e, .. } => expr_has_control_flow(e),
        ExprKind::Index { base, index } => {
            expr_has_control_flow(base) || expr_has_control_flow(index)
        }
        ExprKind::SliceIndex {
            base, start, end, ..
        } => {
            expr_has_control_flow(base)
                || start.as_deref().is_some_and(expr_has_control_flow)
                || end.as_deref().is_some_and(expr_has_control_flow)
        }
        ExprKind::Call { callee, args } => {
            expr_has_control_flow(callee) || args.iter().any(expr_has_control_flow)
        }
        ExprKind::MethodCall { receiver, args, .. } => {
            expr_has_control_flow(receiver) || args.iter().any(expr_has_control_flow)
        }
        _ => false,
    }
}

fn should_unroll_for_bcd(digits: u8, body: &Block) -> bool {
    if digits == 1 {
        return true;
    }
    if digits > 4 {
        return false;
    }
    let mut cost = 0usize;
    for stmt in &body.stmts {
        match stmt {
            Stmt::Let { init, .. } | Stmt::LetConcat { init, .. } => {
                if expr_has_control_flow(init) {
                    return false;
                }
                cost += 1;
            }
            Stmt::Assign { target, value, .. } => {
                if expr_has_control_flow(target) || expr_has_control_flow(value) {
                    return false;
                }
                cost += 1;
            }
            Stmt::Expr(e) => {
                if expr_has_control_flow(e) {
                    return false;
                }
                cost += 1;
            }
            Stmt::Break(_) | Stmt::Continue(_) | Stmt::Return(None, _) => {
                cost += 1;
            }
            Stmt::Return(Some(e), _) => {
                if expr_has_control_flow(e) {
                    return false;
                }
                cost += 1;
            }
            Stmt::While { .. }
            | Stmt::Loop { .. }
            | Stmt::For { .. }
            | Stmt::ForBcd { .. }
            | Stmt::ForPool { .. }
            | Stmt::ForIterable { .. }
            | Stmt::ForBank { .. } => return false,
        }
    }
    if let Some(tail) = &body.tail {
        if expr_has_control_flow(tail) {
            return false;
        }
        cost += 1;
    }
    if digits == 2 { cost <= 4 } else { cost <= 2 }
}

/// Conservative check for whether `block` may mutate `target_name` (or any aliased BCD
/// storage when `target_name` is `None`). Used to elide redundant `bcd_snapshot` copies (#355).
fn block_may_mutate_bcd(block: &Block, target_name: Option<&str>) -> bool {
    fn expr_may_mutate(e: &Expr, target: Option<&str>) -> bool {
        match &e.kind {
            ExprKind::Ref {
                mutable: true,
                expr,
            } => {
                target.is_none()
                    || matches!(&expr.kind, ExprKind::Ident(n) if Some(n.as_str()) == target)
                    || expr_may_mutate(expr, target)
            }
            ExprKind::Ref {
                mutable: false,
                expr,
            }
            | ExprKind::Deref(expr)
            | ExprKind::Unary { expr, .. }
            | ExprKind::Cast { expr, .. }
            | ExprKind::Field { base: expr, .. } => expr_may_mutate(expr, target),
            ExprKind::Binary { lhs, rhs, .. } => {
                expr_may_mutate(lhs, target) || expr_may_mutate(rhs, target)
            }
            ExprKind::Index { base, index } => {
                expr_may_mutate(base, target) || expr_may_mutate(index, target)
            }
            ExprKind::If {
                cond,
                then_block,
                else_branch,
            } => {
                expr_may_mutate(cond, target)
                    || block_may_mutate_bcd(then_block, target)
                    || else_branch
                        .as_ref()
                        .is_some_and(|eb| expr_may_mutate(eb, target))
            }
            ExprKind::Block(b) => block_may_mutate_bcd(b, target),
            ExprKind::ArrayLit(elems) | ExprKind::Concat(elems) => {
                elems.iter().any(|x| expr_may_mutate(x, target))
            }
            ExprKind::ArrayRepeat { val, .. } => expr_may_mutate(val, target),
            ExprKind::StructLit { fields, .. } => {
                fields.iter().any(|(_, v)| expr_may_mutate(v, target))
            }
            ExprKind::Match { scrutinee, arms } => {
                expr_may_mutate(scrutinee, target)
                    || arms.iter().any(|(_, body)| expr_may_mutate(body, target))
            }
            ExprKind::IntLit { .. }
            | ExprKind::FixedLit { .. }
            | ExprKind::BoolLit(_)
            | ExprKind::StrLit(_)
            | ExprKind::Ident(_)
            | ExprKind::Path(_) => false,
            _ => true,
        }
    }

    fn assign_hits(lhs: &Expr, target: Option<&str>) -> bool {
        match &lhs.kind {
            ExprKind::Ident(n) => target.is_none() || Some(n.as_str()) == target,
            ExprKind::Deref(_) => true,
            ExprKind::Field { base, .. } | ExprKind::Index { base, .. } => {
                assign_hits(base, target)
            }
            _ => true,
        }
    }

    for stmt in &block.stmts {
        match stmt {
            Stmt::Let { init, .. } | Stmt::LetConcat { init, .. } => {
                if expr_may_mutate(init, target_name) {
                    return true;
                }
            }
            Stmt::Assign { target, value, .. } => {
                if assign_hits(target, target_name)
                    || expr_may_mutate(target, target_name)
                    || expr_may_mutate(value, target_name)
                {
                    return true;
                }
            }
            Stmt::Expr(e) | Stmt::Return(Some(e), _) => {
                if expr_may_mutate(e, target_name) {
                    return true;
                }
            }
            Stmt::While { cond, body, .. } => {
                if expr_may_mutate(cond, target_name) || block_may_mutate_bcd(body, target_name) {
                    return true;
                }
            }
            Stmt::Loop { body, .. }
            | Stmt::For { body, .. }
            | Stmt::ForPool { body, .. }
            | Stmt::ForIterable { body, .. }
            | Stmt::ForBank { body, .. } => {
                if block_may_mutate_bcd(body, target_name) {
                    return true;
                }
            }
            Stmt::ForBcd { value, body, .. } => {
                if expr_may_mutate(value, target_name) || block_may_mutate_bcd(body, target_name) {
                    return true;
                }
            }
            Stmt::Break(_) | Stmt::Continue(_) | Stmt::Return(None, _) => {}
        }
    }
    block
        .tail
        .as_ref()
        .is_some_and(|e| expr_may_mutate(e, target_name))
}
