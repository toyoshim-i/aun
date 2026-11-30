//! Canonical packed-decimal representation, shared by checking and execution.
pub fn modulus(digits: u8) -> u64 {
    10u64.pow(u32::from(digits))
}
pub fn pack(value: i64, digits: u8) -> Vec<u8> {
    let mut value = value.rem_euclid(modulus(digits) as i64) as u64;
    let mut out = vec![0; usize::from(digits).div_ceil(2)];
    for byte in &mut out {
        *byte = ((value / 10 % 10) as u8) << 4 | (value % 10) as u8;
        value /= 100;
    }
    out
}
/// Decode canonical packed storage; reject nonzero odd-width padding.
pub fn unpack(bytes: &[u8], digits: u8) -> Option<u64> {
    if bytes.len() != usize::from(digits).div_ceil(2)
        || (digits % 2 == 1 && bytes.last().copied()? > 9)
    {
        return None;
    }
    let mut result = 0u64;
    for byte in bytes.iter().rev() {
        result = result * 100 + u64::try_from(byte_value(*byte)?).ok()?;
    }
    Some(result)
}
pub fn byte_value(byte: u8) -> Option<i16> {
    ((byte & 15) <= 9 && (byte >> 4) <= 9)
        .then_some(i16::from(byte >> 4) * 10 + i16::from(byte & 15))
}
pub fn byte_arithmetic(lhs: u8, rhs: u8, carry: u8, subtract: bool) -> Option<u16> {
    if carry > 1 {
        return None;
    }
    let (l, r) = (byte_value(lhs)?, byte_value(rhs)?);
    let value = if subtract {
        l - r - i16::from(carry)
    } else {
        l + r + i16::from(carry)
    };
    let flag = if subtract { value < 0 } else { value >= 100 };
    let v = value.rem_euclid(100) as u16;
    Some((u16::from(flag) << 8) | ((v / 10) << 4) | (v % 10))
}

use crate::*;

/// Remove disabled checks before DCE, preserving unconditional validity checks.
pub fn retain_checks(program: &mut IrProgram, enabled: impl Fn(CheckKind) -> bool) {
    for f in &mut program.functions {
        for bb in &mut f.blocks {
            bb.insts
                .retain(|i| !matches!(i, IrInst::Check { kind: Some(k), .. } if !enabled(*k)));
        }
    }
}

struct Builder<'a> {
    insts: Vec<IrInst>,
    next: &'a mut ValueId,
}
impl Builder<'_> {
    fn fresh(&mut self) -> ValueId {
        let v = *self.next;
        *self.next += 1;
        v
    }
    fn constant(&mut self, n: i64) -> ValueId {
        let dst = self.fresh();
        self.insts.push(IrInst::ConstInt {
            dst,
            ty: IrType::Int(IntType::U16),
            val: n,
        });
        dst
    }
    fn bin(&mut self, op: IrBinOp, lhs: ValueId, rhs: ValueId) -> ValueId {
        let dst = self.fresh();
        self.insts.push(IrInst::BinOp {
            dst,
            op,
            mode: ArithMode::Wrapping,
            ty: IrType::Int(IntType::U16),
            lhs,
            rhs,
            site_id: 0,
        });
        dst
    }
    fn cast(&mut self, val: ValueId, from: IntType, to: IntType) -> ValueId {
        let dst = self.fresh();
        self.insts.push(IrInst::Cast {
            dst,
            val,
            from_ty: IrType::Int(from),
            to_ty: IrType::Int(to),
        });
        dst
    }
    fn copy_to(&mut self, dst: ValueId, val: ValueId, from: IntType, to: IntType) {
        self.insts.push(IrInst::Cast {
            dst,
            val,
            from_ty: IrType::Int(from),
            to_ty: IrType::Int(to),
        });
    }
    fn decode(&mut self, v: ValueId, mask: ValueId, four: ValueId, ten: ValueId) -> ValueId {
        let v = self.cast(v, IntType::U8, IntType::U16);
        let lo = self.bin(IrBinOp::BitAnd, v, mask);
        let hi = self.bin(IrBinOp::Shr, v, four);
        let tens = self.bin(IrBinOp::Mul, hi, ten);
        self.bin(IrBinOp::Add, lo, tens)
    }
}

/// Portable lowering for targets without native decimal byte instructions.
/// This deliberately lives in IR rather than making the frontend ISA-aware.
pub fn lower_portable(program: &mut IrProgram) {
    expand_chains(program);
    for f in &mut program.functions {
        for bb in &mut f.blocks {
            let old = std::mem::take(&mut bb.insts);
            let mut b = Builder {
                insts: Vec::new(),
                next: &mut f.next_val,
            };
            for inst in old {
                match inst {
                    IrInst::BcdByte {
                        dst,
                        lhs,
                        rhs,
                        carry,
                        subtract,
                    } => {
                        let mask = b.constant(15);
                        let four = b.constant(4);
                        let ten = b.constant(10);
                        let hundred = b.constant(100);
                        let eight = b.constant(8);
                        let l = b.decode(lhs, mask, four, ten);
                        let r = b.decode(rhs, mask, four, ten);
                        let c = b.cast(carry, IntType::U8, IntType::U16);
                        let sum = if subtract {
                            let x = b.bin(IrBinOp::Add, l, hundred);
                            let x = b.bin(IrBinOp::Sub, x, r);
                            b.bin(IrBinOp::Sub, x, c)
                        } else {
                            let x = b.bin(IrBinOp::Add, l, r);
                            b.bin(IrBinOp::Add, x, c)
                        };
                        let flag = b.bin(
                            if subtract { IrBinOp::Lt } else { IrBinOp::Ge },
                            sum,
                            hundred,
                        );
                        let flag16 = b.fresh();
                        b.insts.push(IrInst::Cast {
                            dst: flag16,
                            val: flag,
                            from_ty: IrType::Bool,
                            to_ty: IrType::Int(IntType::U16),
                        });
                        let flag = b.bin(IrBinOp::Shl, flag16, eight);
                        let dec = b.bin(IrBinOp::Rem, sum, hundred);
                        let hi = b.bin(IrBinOp::Div, dec, ten);
                        let lo = b.bin(IrBinOp::Rem, dec, ten);
                        let hi = b.bin(IrBinOp::Shl, hi, four);
                        let packed = b.bin(IrBinOp::BitOr, hi, lo);
                        let value = b.bin(IrBinOp::BitOr, packed, flag);
                        b.copy_to(dst, value, IntType::U16, IntType::U16);
                    }
                    IrInst::BcdShiftByte {
                        dst,
                        addr,
                        carry,
                        left,
                    } => {
                        let old = b.fresh();
                        b.insts.push(IrInst::LoadPtr {
                            dst: old,
                            addr,
                            ty: IrType::Int(IntType::U8),
                            volatile: false,
                        });
                        let old = b.cast(old, IntType::U8, IntType::U16);
                        let c = b.cast(carry, IntType::U8, IntType::U16);
                        let four = b.constant(4);
                        let mask = b.constant(15);
                        let c = b.bin(IrBinOp::BitAnd, c, mask);
                        let digit = b.bin(
                            if left { IrBinOp::Shr } else { IrBinOp::BitAnd },
                            old,
                            if left { four } else { mask },
                        );
                        let value = if left {
                            let x = b.bin(IrBinOp::Shl, old, four);
                            b.bin(IrBinOp::BitOr, x, c)
                        } else {
                            let x = b.bin(IrBinOp::Shr, old, four);
                            let c = b.bin(IrBinOp::Shl, c, four);
                            b.bin(IrBinOp::BitOr, x, c)
                        };
                        let value = b.cast(value, IntType::U16, IntType::U8);
                        b.insts.push(IrInst::StorePtr {
                            addr,
                            val: value,
                            ty: IrType::Int(IntType::U8),
                            volatile: false,
                        });
                        b.copy_to(dst, digit, IntType::U16, IntType::U8);
                    }
                    other => b.insts.push(other),
                }
            }
            bb.insts = b.insts;
        }
    }
}

/// Expand a multi-byte chain without introducing target registers or flags.
fn expand_chains(program: &mut IrProgram) {
    for f in &mut program.functions {
        for bb in &mut f.blocks {
            let mut b = Builder {
                insts: Vec::new(),
                next: &mut f.next_val,
            };
            for inst in std::mem::take(&mut bb.insts) {
                if let IrInst::BcdChain {
                    dst,
                    out,
                    lhs,
                    rhs,
                    digits,
                    subtract,
                } = inst
                {
                    let mut carry = b.fresh();
                    b.insts.push(IrInst::ConstInt {
                        dst: carry,
                        ty: IrType::Int(IntType::U8),
                        val: 0,
                    });
                    let bytes = digits.div_ceil(2);
                    for i in 0..bytes {
                        let mut addresses = Vec::new();
                        for base in [out, lhs, rhs] {
                            let addr = b.fresh();
                            b.insts.push(IrInst::FieldAddr {
                                dst: addr,
                                base,
                                byte_offset: u16::from(i),
                            });
                            addresses.push(addr);
                        }
                        let l = b.fresh();
                        let r = b.fresh();
                        for (dst, addr) in [(l, addresses[1]), (r, addresses[2])] {
                            b.insts.push(IrInst::LoadPtr {
                                dst,
                                addr,
                                ty: IrType::Int(IntType::U8),
                                volatile: false,
                            });
                        }
                        let wide = b.fresh();
                        b.insts.push(IrInst::BcdByte {
                            dst: wide,
                            lhs: l,
                            rhs: r,
                            carry,
                            subtract,
                        });
                        let eight = b.constant(8);
                        let hi = b.bin(IrBinOp::Shr, wide, eight);
                        let low = if i + 1 == bytes && digits % 2 == 1 {
                            let topmask = b.constant(240);
                            let top = b.bin(IrBinOp::BitAnd, wide, topmask);
                            let flags = b.bin(IrBinOp::BitOr, hi, top);
                            let zero = b.constant(0);
                            let lost = b.bin(IrBinOp::Ne, flags, zero);
                            carry = b.fresh();
                            b.insts.push(IrInst::Cast {
                                dst: carry,
                                val: lost,
                                from_ty: IrType::Bool,
                                to_ty: IrType::Int(IntType::U8),
                            });
                            let mask = b.constant(15);
                            let low = b.bin(IrBinOp::BitAnd, wide, mask);
                            b.cast(low, IntType::U16, IntType::U8)
                        } else {
                            carry = b.cast(hi, IntType::U16, IntType::U8);
                            b.cast(wide, IntType::U16, IntType::U8)
                        };
                        b.insts.push(IrInst::StorePtr {
                            addr: addresses[0],
                            val: low,
                            ty: IrType::Int(IntType::U8),
                            volatile: false,
                        });
                    }
                    b.copy_to(dst, carry, IntType::U8, IntType::U8);
                } else {
                    b.insts.push(inst);
                }
            }
            bb.insts = b.insts;
        }
    }
}
