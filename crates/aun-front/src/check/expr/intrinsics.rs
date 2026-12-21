//! Built-in value/default/bit intrinsics (`default::<T>()`, `reset_value`, `ctz`, `clz`, `popcnt`).

use super::super::*;

impl<'a> FnLowerer<'a> {
    /// Emits a value of type `ty` initialized to its universal Aun default.
    pub(super) fn emit_default_value(
        &mut self,
        ty: &IrType,
        span: Span,
    ) -> Option<(ValueId, IrType)> {
        if *ty == IrType::Unit {
            return Some((0, IrType::Unit));
        }
        let Some(bytes) = self.checker.default_bytes_for_type(ty, None) else {
            self.checker
                .error(format!("type `{ty:?}` does not have a default value"), span);
            return None;
        };
        if ty.is_scalar() {
            let dst = self.fresh_val();
            match ty {
                IrType::Bool => {
                    self.emit(IrInst::ConstBool {
                        dst,
                        val: bytes.first().copied().unwrap_or(0) != 0,
                    });
                }
                IrType::Int(it)
                | IrType::Enum { repr: it, .. }
                | IrType::Fixed { base: it, .. } => {
                    let val: i64 = match it {
                        IntType::U8 => bytes[0] as i64,
                        IntType::I8 => (bytes[0] as i8) as i64,
                        IntType::U16 => u16::from_le_bytes([bytes[0], bytes[1]]) as i64,
                        IntType::I16 => i16::from_le_bytes([bytes[0], bytes[1]]) as i64,
                        IntType::U32 => {
                            u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as i64
                        }
                        IntType::I32 => {
                            i32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as i64
                        }
                    };
                    self.emit(IrInst::ConstInt {
                        dst,
                        ty: ty.clone(),
                        val,
                    });
                }
                IrType::Handle(_) => {
                    self.emit(IrInst::ConstInt {
                        dst,
                        ty: ty.clone(),
                        val: 0xFF,
                    });
                }
                _ => {
                    self.checker.error(
                        format!("type `{ty:?}` does not have a scalar default value"),
                        span,
                    );
                    return None;
                }
            }
            return Some((dst, ty.clone()));
        }

        // Aggregate default: allocate temporary local slot and initialize its bytes.
        let slot = self.alloc_local_slot(
            format!("__default_{}", self.func().next_val),
            ty.clone(),
            true,
        );
        let addr = self.fresh_val();
        self.emit(IrInst::AddrLocal { dst: addr, slot });
        self.emit_default_bytes_to_addr(addr, ty, span);
        Some((addr, ty.clone()))
    }

    /// Overwrites the storage at `addr` with the universal default bytes of `ty`.
    pub(super) fn emit_default_bytes_to_addr(&mut self, addr: ValueId, ty: &IrType, span: Span) {
        if *ty == IrType::Unit {
            return;
        }
        let Some(bytes) = self.checker.default_bytes_for_type(ty, None) else {
            self.checker
                .error(format!("type `{ty:?}` does not have a default value"), span);
            return;
        };
        if ty.is_scalar() {
            if let Some((val, _)) = self.emit_default_value(ty, span) {
                self.emit(IrInst::StorePtr {
                    addr,
                    val,
                    ty: ty.clone(),
                    volatile: false,
                });
            }
            return;
        }
        let u8_ty = IrType::Int(IntType::U8);
        for (off, &b) in bytes.iter().enumerate() {
            let baddr = if off == 0 {
                addr
            } else {
                let d = self.fresh_val();
                self.emit(IrInst::FieldAddr {
                    dst: d,
                    base: addr,
                    byte_offset: off as u16,
                });
                d
            };
            let bv = self.fresh_val();
            self.emit(IrInst::ConstInt {
                dst: bv,
                ty: u8_ty.clone(),
                val: i64::from(b),
            });
            self.emit(IrInst::StorePtr {
                addr: baddr,
                val: bv,
                ty: u8_ty.clone(),
                volatile: false,
            });
        }
    }

    /// Lowers `ctz(x)`, `clz(x)`, and `popcnt(x)` for unsigned integer scalars (`u8`, `u16`, `u32`),
    /// returning a `u8` in `0..=bit_width` (with `ctz(0) == bit_width`, `clz(0) == bit_width`,
    /// and `popcnt(0) == 0`).
    pub(super) fn lower_bit_intrinsic(
        &mut self,
        name: &str,
        args: &[Expr],
        span: Span,
    ) -> Option<(ValueId, IrType)> {
        if args.len() != 1 {
            self.checker.error(
                format!("`{name}()` expects exactly 1 unsigned integer argument"),
                span,
            );
            return None;
        }
        let (x_val, x_ty) = self.lower_expr(&args[0], None)?;
        let it = match x_ty {
            IrType::Int(it) if !it.is_signed() => it,
            other => {
                self.checker.error(
                    format!(
                        "`{name}()` requires an unsigned integer (`u8`, `u16`, or `u32`), found `{other:?}`"
                    ),
                    args[0].span,
                );
                return None;
            }
        };
        let bits = it.bit_width();
        let u8_ty = IrType::Int(IntType::U8);
        let x_slot = self.alloc_local_slot(format!("__{name}_x"), x_ty.clone(), true);
        let count_slot = self.alloc_local_slot(format!("__{name}_c"), u8_ty.clone(), true);
        self.emit(IrInst::StoreLocal {
            slot: x_slot,
            val: x_val,
            ty: x_ty.clone(),
        });
        let zero_u8 = self.fresh_val();
        self.emit(IrInst::ConstInt {
            dst: zero_u8,
            ty: u8_ty.clone(),
            val: 0,
        });
        self.emit(IrInst::StoreLocal {
            slot: count_slot,
            val: zero_u8,
            ty: u8_ty.clone(),
        });

        let head_bb = self.new_block();
        let body_bb = self.new_block();
        let exit_bb = self.new_block();
        self.func_mut().loop_bounds.insert(head_bb, u32::from(bits));
        self.set_term(Terminator::Goto(head_bb));

        self.cur_bb = head_bb;
        let cur_x = self.fresh_val();
        self.emit(IrInst::LoadLocal {
            dst: cur_x,
            slot: x_slot,
            ty: x_ty.clone(),
        });

        match name {
            "popcnt" => {
                let zero_x = self.fresh_val();
                self.emit(IrInst::ConstInt {
                    dst: zero_x,
                    ty: x_ty.clone(),
                    val: 0,
                });
                let nz = self.fresh_val();
                self.emit(IrInst::BinOp {
                    dst: nz,
                    op: IrBinOp::Ne,
                    mode: ArithMode::Wrapping,
                    ty: x_ty.clone(),
                    lhs: cur_x,
                    rhs: zero_x,
                    site_id: 0,
                });
                self.set_term(Terminator::Branch {
                    cond: nz,
                    then_bb: body_bb,
                    else_bb: exit_bb,
                });

                // Kernighan's trick: x &= x - 1; count += 1;
                self.cur_bb = body_bb;
                let bx = self.fresh_val();
                self.emit(IrInst::LoadLocal {
                    dst: bx,
                    slot: x_slot,
                    ty: x_ty.clone(),
                });
                let one_x = self.fresh_val();
                self.emit(IrInst::ConstInt {
                    dst: one_x,
                    ty: x_ty.clone(),
                    val: 1,
                });
                let xm1 = self.fresh_val();
                self.emit(IrInst::BinOp {
                    dst: xm1,
                    op: IrBinOp::Sub,
                    mode: ArithMode::Wrapping,
                    ty: x_ty.clone(),
                    lhs: bx,
                    rhs: one_x,
                    site_id: 0,
                });
                let next_x = self.fresh_val();
                self.emit(IrInst::BinOp {
                    dst: next_x,
                    op: IrBinOp::BitAnd,
                    mode: ArithMode::Wrapping,
                    ty: x_ty.clone(),
                    lhs: bx,
                    rhs: xm1,
                    site_id: 0,
                });
                self.emit(IrInst::StoreLocal {
                    slot: x_slot,
                    val: next_x,
                    ty: x_ty.clone(),
                });
                let cur_c = self.fresh_val();
                self.emit(IrInst::LoadLocal {
                    dst: cur_c,
                    slot: count_slot,
                    ty: u8_ty.clone(),
                });
                let one_u8 = self.fresh_val();
                self.emit(IrInst::ConstInt {
                    dst: one_u8,
                    ty: u8_ty.clone(),
                    val: 1,
                });
                let next_c = self.fresh_val();
                self.emit(IrInst::BinOp {
                    dst: next_c,
                    op: IrBinOp::Add,
                    mode: ArithMode::Wrapping,
                    ty: u8_ty.clone(),
                    lhs: cur_c,
                    rhs: one_u8,
                    site_id: 0,
                });
                self.emit(IrInst::StoreLocal {
                    slot: count_slot,
                    val: next_c,
                    ty: u8_ty.clone(),
                });
                self.set_term(Terminator::Goto(head_bb));
            }
            "ctz" | "clz" => {
                // Loop while count < bits and tested bit (LSB for ctz, MSB for clz) is 0.
                let cur_c = self.fresh_val();
                self.emit(IrInst::LoadLocal {
                    dst: cur_c,
                    slot: count_slot,
                    ty: u8_ty.clone(),
                });
                let max_c = self.fresh_val();
                self.emit(IrInst::ConstInt {
                    dst: max_c,
                    ty: u8_ty.clone(),
                    val: i64::from(bits),
                });
                let lt_bits = self.fresh_val();
                self.emit(IrInst::BinOp {
                    dst: lt_bits,
                    op: IrBinOp::Lt,
                    mode: ArithMode::Wrapping,
                    ty: u8_ty.clone(),
                    lhs: cur_c,
                    rhs: max_c,
                    site_id: 0,
                });
                let check_bit_bb = self.new_block();
                self.set_term(Terminator::Branch {
                    cond: lt_bits,
                    then_bb: check_bit_bb,
                    else_bb: exit_bb,
                });

                self.cur_bb = check_bit_bb;
                let mask_val: i64 = if name == "ctz" { 1 } else { 1i64 << (bits - 1) };
                let mask = self.fresh_val();
                self.emit(IrInst::ConstInt {
                    dst: mask,
                    ty: x_ty.clone(),
                    val: mask_val,
                });
                let masked = self.fresh_val();
                self.emit(IrInst::BinOp {
                    dst: masked,
                    op: IrBinOp::BitAnd,
                    mode: ArithMode::Wrapping,
                    ty: x_ty.clone(),
                    lhs: cur_x,
                    rhs: mask,
                    site_id: 0,
                });
                let zero_x = self.fresh_val();
                self.emit(IrInst::ConstInt {
                    dst: zero_x,
                    ty: x_ty.clone(),
                    val: 0,
                });
                let is_zero = self.fresh_val();
                self.emit(IrInst::BinOp {
                    dst: is_zero,
                    op: IrBinOp::Eq,
                    mode: ArithMode::Wrapping,
                    ty: x_ty.clone(),
                    lhs: masked,
                    rhs: zero_x,
                    site_id: 0,
                });
                self.set_term(Terminator::Branch {
                    cond: is_zero,
                    then_bb: body_bb,
                    else_bb: exit_bb,
                });

                self.cur_bb = body_bb;
                let bx = self.fresh_val();
                self.emit(IrInst::LoadLocal {
                    dst: bx,
                    slot: x_slot,
                    ty: x_ty.clone(),
                });
                let one_x = self.fresh_val();
                self.emit(IrInst::ConstInt {
                    dst: one_x,
                    ty: x_ty.clone(),
                    val: 1,
                });
                let next_x = self.fresh_val();
                self.emit(IrInst::BinOp {
                    dst: next_x,
                    op: if name == "ctz" {
                        IrBinOp::Shr
                    } else {
                        IrBinOp::Shl
                    },
                    mode: ArithMode::Wrapping,
                    ty: x_ty.clone(),
                    lhs: bx,
                    rhs: one_x,
                    site_id: 0,
                });
                self.emit(IrInst::StoreLocal {
                    slot: x_slot,
                    val: next_x,
                    ty: x_ty.clone(),
                });
                let bc = self.fresh_val();
                self.emit(IrInst::LoadLocal {
                    dst: bc,
                    slot: count_slot,
                    ty: u8_ty.clone(),
                });
                let one_u8 = self.fresh_val();
                self.emit(IrInst::ConstInt {
                    dst: one_u8,
                    ty: u8_ty.clone(),
                    val: 1,
                });
                let next_c = self.fresh_val();
                self.emit(IrInst::BinOp {
                    dst: next_c,
                    op: IrBinOp::Add,
                    mode: ArithMode::Wrapping,
                    ty: u8_ty.clone(),
                    lhs: bc,
                    rhs: one_u8,
                    site_id: 0,
                });
                self.emit(IrInst::StoreLocal {
                    slot: count_slot,
                    val: next_c,
                    ty: u8_ty.clone(),
                });
                self.set_term(Terminator::Goto(head_bb));
            }
            _ => unreachable!(),
        }

        self.cur_bb = exit_bb;
        let res = self.fresh_val();
        self.emit(IrInst::LoadLocal {
            dst: res,
            slot: count_slot,
            ty: u8_ty.clone(),
        });
        self.val_ranges
            .insert(res, IntRange::new(0, i64::from(bits)));
        Some((res, u8_ty))
    }

    /// Lowers `hash_u32(val)` for scalar keys (`Int`/`Bool`/`Enum`/`Fixed`/`Handle`) or
    /// fixed byte-array keys (`[u8; M]`, passed by value or `&[u8; M]`), returning a `u32` hash.
    pub(super) fn lower_hash_u32_intrinsic(
        &mut self,
        args: &[Expr],
        span: Span,
    ) -> Option<(ValueId, IrType)> {
        if args.len() != 1 {
            self.checker
                .error("`hash_u32()` expects exactly 1 argument", span);
            return None;
        }
        let (val, ty) = self.lower_expr(&args[0], None)?;
        let u32_ty = IrType::Int(IntType::U32);
        let (eff_val, eff_ty, is_ptr) = match ty {
            IrType::Ref { inner, .. } => (val, *inner, true),
            other => (val, other, false),
        };

        // 1. Scalar key: Knuth multiplicative 32-bit hash.
        if matches!(
            eff_ty,
            IrType::Int(_)
                | IrType::Bool
                | IrType::Enum { .. }
                | IrType::Fixed { .. }
                | IrType::Handle(_)
        ) {
            let scalar = if is_ptr {
                let ld = self.fresh_val();
                self.emit(IrInst::LoadPtr {
                    dst: ld,
                    addr: eff_val,
                    ty: eff_ty.clone(),
                    volatile: false,
                });
                ld
            } else {
                eff_val
            };
            let wide = if eff_ty == u32_ty {
                scalar
            } else {
                let cast = self.fresh_val();
                self.emit(IrInst::Cast {
                    dst: cast,
                    val: scalar,
                    from_ty: eff_ty,
                    to_ty: u32_ty.clone(),
                });
                cast
            };
            let mult = self.fresh_val();
            self.emit(IrInst::ConstInt {
                dst: mult,
                ty: u32_ty.clone(),
                val: 2_654_435_761,
            });
            let hashed = self.fresh_val();
            self.emit(IrInst::BinOp {
                dst: hashed,
                op: IrBinOp::Mul,
                mode: ArithMode::Wrapping,
                ty: u32_ty.clone(),
                lhs: wide,
                rhs: mult,
                site_id: 0,
            });
            return Some((hashed, u32_ty));
        }

        // 2. Fixed byte array `[u8; M]`: 32-bit FNV-1a over all `M` bytes.
        if let IrType::Array { ref elem, len } = eff_ty
            && **elem == IrType::Int(IntType::U8)
        {
            let u8_ty = IrType::Int(IntType::U8);
            let mut h = self.fresh_val();
            self.emit(IrInst::ConstInt {
                dst: h,
                ty: u32_ty.clone(),
                val: 2_166_136_261,
            });
            if len == 0 {
                return Some((h, u32_ty));
            }
            let prime = self.fresh_val();
            self.emit(IrInst::ConstInt {
                dst: prime,
                ty: u32_ty.clone(),
                val: 16_777_619,
            });
            if len <= 16 {
                for i in 0..len {
                    let baddr = if i == 0 {
                        eff_val
                    } else {
                        let fa = self.fresh_val();
                        self.emit(IrInst::FieldAddr {
                            dst: fa,
                            base: eff_val,
                            byte_offset: i as u16,
                        });
                        fa
                    };
                    let b = self.fresh_val();
                    self.emit(IrInst::LoadPtr {
                        dst: b,
                        addr: baddr,
                        ty: u8_ty.clone(),
                        volatile: false,
                    });
                    let bw = self.fresh_val();
                    self.emit(IrInst::Cast {
                        dst: bw,
                        val: b,
                        from_ty: u8_ty.clone(),
                        to_ty: u32_ty.clone(),
                    });
                    let xored = self.fresh_val();
                    self.emit(IrInst::BinOp {
                        dst: xored,
                        op: IrBinOp::BitXor,
                        mode: ArithMode::Wrapping,
                        ty: u32_ty.clone(),
                        lhs: h,
                        rhs: bw,
                        site_id: 0,
                    });
                    let next = self.fresh_val();
                    self.emit(IrInst::BinOp {
                        dst: next,
                        op: IrBinOp::Mul,
                        mode: ArithMode::Wrapping,
                        ty: u32_ty.clone(),
                        lhs: xored,
                        rhs: prime,
                        site_id: 0,
                    });
                    h = next;
                }
                return Some((h, u32_ty));
            }

            // General MIR loop for larger `[u8; M]` arrays.
            let u16_ty = IrType::Int(IntType::U16);
            let h_slot = self.alloc_local_slot(
                format!("__hash_acc_{}", self.func().next_val),
                u32_ty.clone(),
                true,
            );
            let i_slot = self.alloc_local_slot(
                format!("__hash_idx_{}", self.func().next_val),
                u16_ty.clone(),
                true,
            );
            self.emit(IrInst::StoreLocal {
                slot: h_slot,
                val: h,
                ty: u32_ty.clone(),
            });
            let z16 = self.fresh_val();
            self.emit(IrInst::ConstInt {
                dst: z16,
                ty: u16_ty.clone(),
                val: 0,
            });
            self.emit(IrInst::StoreLocal {
                slot: i_slot,
                val: z16,
                ty: u16_ty.clone(),
            });
            let head_bb = self.new_block();
            let body_bb = self.new_block();
            let exit_bb = self.new_block();
            self.set_term(Terminator::Goto(head_bb));

            self.cur_bb = head_bb;
            let cur_i = self.fresh_val();
            self.emit(IrInst::LoadLocal {
                dst: cur_i,
                slot: i_slot,
                ty: u16_ty.clone(),
            });
            let len_v = self.fresh_val();
            self.emit(IrInst::ConstInt {
                dst: len_v,
                ty: u16_ty.clone(),
                val: i64::from(len),
            });
            let cond = self.fresh_val();
            self.emit(IrInst::BinOp {
                dst: cond,
                op: IrBinOp::Lt,
                mode: ArithMode::Wrapping,
                ty: u16_ty.clone(),
                lhs: cur_i,
                rhs: len_v,
                site_id: 0,
            });
            self.set_term(Terminator::Branch {
                cond,
                then_bb: body_bb,
                else_bb: exit_bb,
            });

            self.cur_bb = body_bb;
            let bi = self.fresh_val();
            self.emit(IrInst::LoadLocal {
                dst: bi,
                slot: i_slot,
                ty: u16_ty.clone(),
            });
            let elem_addr = self.fresh_val();
            self.emit(IrInst::IndexAddr {
                dst: elem_addr,
                base: eff_val,
                index: bi,
                elem_size: 1,
                len,
                site_id: 0,
            });
            let b = self.fresh_val();
            self.emit(IrInst::LoadPtr {
                dst: b,
                addr: elem_addr,
                ty: u8_ty.clone(),
                volatile: false,
            });
            let bw = self.fresh_val();
            self.emit(IrInst::Cast {
                dst: bw,
                val: b,
                from_ty: u8_ty,
                to_ty: u32_ty.clone(),
            });
            let cur_h = self.fresh_val();
            self.emit(IrInst::LoadLocal {
                dst: cur_h,
                slot: h_slot,
                ty: u32_ty.clone(),
            });
            let xored = self.fresh_val();
            self.emit(IrInst::BinOp {
                dst: xored,
                op: IrBinOp::BitXor,
                mode: ArithMode::Wrapping,
                ty: u32_ty.clone(),
                lhs: cur_h,
                rhs: bw,
                site_id: 0,
            });
            let lp_prime = self.fresh_val();
            self.emit(IrInst::ConstInt {
                dst: lp_prime,
                ty: u32_ty.clone(),
                val: 16_777_619,
            });
            let next_h = self.fresh_val();
            self.emit(IrInst::BinOp {
                dst: next_h,
                op: IrBinOp::Mul,
                mode: ArithMode::Wrapping,
                ty: u32_ty.clone(),
                lhs: xored,
                rhs: lp_prime,
                site_id: 0,
            });
            self.emit(IrInst::StoreLocal {
                slot: h_slot,
                val: next_h,
                ty: u32_ty.clone(),
            });
            let one16 = self.fresh_val();
            self.emit(IrInst::ConstInt {
                dst: one16,
                ty: u16_ty.clone(),
                val: 1,
            });
            let next_i = self.fresh_val();
            self.emit(IrInst::BinOp {
                dst: next_i,
                op: IrBinOp::Add,
                mode: ArithMode::Wrapping,
                ty: u16_ty.clone(),
                lhs: bi,
                rhs: one16,
                site_id: 0,
            });
            self.emit(IrInst::StoreLocal {
                slot: i_slot,
                val: next_i,
                ty: u16_ty,
            });
            self.set_term(Terminator::Goto(head_bb));

            self.cur_bb = exit_bb;
            let res = self.fresh_val();
            self.emit(IrInst::LoadLocal {
                dst: res,
                slot: h_slot,
                ty: u32_ty.clone(),
            });
            return Some((res, u32_ty));
        }

        self.checker.error(
            format!("`hash_u32()` requires a scalar or `[u8; M]` key type, found `{eff_ty:?}`"),
            args[0].span,
        );
        None
    }
}
