//! Encodes generated instructions directly from LIR. The legacy encoder remains
//! the explicit external/opaque-assembly ingress.
use super::*;
use crate::lir::{AluOp8, Cond, IndexReg, LirInst, Op8, Reg8, Reg16, ShiftOp, SymExpr};

fn r8(r: Reg8) -> u8 {
    match r {
        Reg8::B => 0,
        Reg8::C => 1,
        Reg8::D => 2,
        Reg8::E => 3,
        Reg8::H => 4,
        Reg8::L => 5,
        Reg8::A => 7,
    }
}
fn pair(r: Reg16) -> Result<u8, String> {
    match r {
        Reg16::BC => Ok(0),
        Reg16::DE => Ok(1),
        Reg16::HL => Ok(2),
        Reg16::SP => Ok(3),
        _ => Err(format!("invalid register pair {r:?}")),
    }
}
fn prefix(r: IndexReg) -> u8 {
    match r {
        IndexReg::IX => 0xdd,
        IndexReg::IY => 0xfd,
    }
}
fn cc(c: Cond) -> u8 {
    match c {
        Cond::NZ => 0,
        Cond::Z => 1,
        Cond::NC => 2,
        Cond::C => 3,
        Cond::PO => 4,
        Cond::PE => 5,
        Cond::P => 6,
        Cond::M => 7,
    }
}
fn byte_code(op: Op8) -> Result<u8, String> {
    match op {
        Op8::Reg(r) => Ok(r8(r)),
        Op8::HlInd => Ok(6),
        _ => Err("expected byte register or (HL)".into()),
    }
}
fn cb(base: u8, target: Op8, bit: bool) -> Result<(Vec<u8>, u8), String> {
    match target {
        Op8::Indexed(r, d) => Ok((
            vec![prefix(r), 0xcb, d as u8, base | 6],
            if bit { 20 } else { 23 },
        )),
        t => {
            let r = byte_code(t)?;
            Ok((
                vec![0xcb, base | r],
                if r == 6 { if bit { 12 } else { 15 } } else { 8 },
            ))
        }
    }
}

pub(crate) fn encode_lir(
    inst: &LirInst,
    pc: u16,
    symbols: &HashMap<String, i32>,
    scope: &str,
    ext_file: Option<usize>,
    pass2: bool,
) -> Result<(Vec<u8>, u8), String> {
    use LirInst::*;
    let eval = |s: &str| eval_or_zero(s, symbols, scope, ext_file, pc, pass2).map(|n| n as u16);
    let address = |e: &SymExpr| -> Result<u16, String> {
        match e {
            SymExpr::Addr(n) => Ok(*n),
            SymExpr::Sym(s) => eval(s),
            SymExpr::SymOffset(s, n) => eval(s).map(|a| a.wrapping_add(*n as u16)),
        }
    };
    let relative = |target: &str, name: &str| -> Result<u8, String> {
        if !pass2 {
            return Ok(0);
        }
        let target_pc = eval_expr_in(target, symbols, scope, ext_file, pc)?;
        let d = target_pc - (i32::from(pc) + 2);
        if !(-128..=127).contains(&d) {
            return Err(format!("{name} target `{target}` out of range ({d})"));
        }
        Ok(d as i8 as u8)
    };
    let word = |opcode: u8, value: u16, ts: u8| {
        let [lo, hi] = value.to_le_bytes();
        (vec![opcode, lo, hi], ts)
    };
    let prefixed_word = |pre: u8, opcode: u8, value: u16, ts: u8| {
        let [lo, hi] = value.to_le_bytes();
        (vec![pre, opcode, lo, hi], ts)
    };
    Ok(match inst {
        Ld8 { dst, src } => {
            let d = r8(*dst);
            match src {
                Op8::Imm(n) => (vec![0x06 | (d << 3), *n], 7),
                Op8::Indexed(r, n) => (vec![prefix(*r), 0x46 | (d << 3), *n as u8], 19),
                s => (
                    vec![0x40 | (d << 3) | byte_code(*s)?],
                    if *s == Op8::HlInd { 7 } else { 4 },
                ),
            }
        }
        Ld8SymHi { dst, sym } => (vec![0x06 | (r8(*dst) << 3), (address(sym)? >> 8) as u8], 7),
        LdAInd16(r) | StInd16A(r) => {
            let op = match r {
                Reg16::BC => 0x02,
                Reg16::DE => 0x12,
                _ => return Err("LD indirect requires BC or DE".into()),
            };
            (
                vec![op | if matches!(inst, LdAInd16(_)) { 8 } else { 0 }],
                7,
            )
        }
        LdMem8 { dst: Reg8::A, addr } => word(0x3a, address(addr)?, 13),
        StMem8 { addr, src: Reg8::A } => word(0x32, address(addr)?, 13),
        LdMem8 { .. } | StMem8 { .. } => return Err("absolute byte LD requires A".into()),
        LdInd8 { reg, disp, src } => match src {
            Op8::Imm(n) => (vec![prefix(*reg), 0x36, *disp as u8, *n], 19),
            Op8::Reg(r) => (vec![prefix(*reg), 0x70 | r8(*r), *disp as u8], 19),
            _ => return Err("indexed LD source must be a register or immediate".into()),
        },
        StHlInd8 { src } => match src {
            Op8::Imm(n) => (vec![0x36, *n], 10),
            Op8::Reg(r) => (vec![0x70 | r8(*r)], 7),
            _ => return Err("(HL) store source must be a register or immediate".into()),
        },
        Ld16Imm { dst, val } => match dst {
            Reg16::IX => prefixed_word(0xdd, 0x21, address(val)?, 14),
            Reg16::IY => prefixed_word(0xfd, 0x21, address(val)?, 14),
            r => word(0x01 | (pair(*r)? << 4), address(val)?, 10),
        },
        Ld16Mem { dst, addr } | St16Mem { src: dst, addr } => {
            let load = matches!(inst, Ld16Mem { .. });
            let op = if load { 0x2a } else { 0x22 };
            let a = address(addr)?;
            match dst {
                Reg16::HL => word(op, a, 16),
                Reg16::IX => prefixed_word(0xdd, op, a, 20),
                Reg16::IY => prefixed_word(0xfd, op, a, 20),
                r => prefixed_word(
                    0xed,
                    (if load { 0x4b } else { 0x43 }) | (pair(*r)? << 4),
                    a,
                    20,
                ),
            }
        }
        LdSp(r) => match r {
            Reg16::HL => (vec![0xf9], 6),
            Reg16::IX => (vec![0xdd, 0xf9], 10),
            Reg16::IY => (vec![0xfd, 0xf9], 10),
            _ => return Err("LD SP source must be HL, IX or IY".into()),
        },
        Alu8 { op, src } => {
            let n = match op {
                AluOp8::Add => 0,
                AluOp8::Adc => 1,
                AluOp8::Sub => 2,
                AluOp8::Sbc => 3,
                AluOp8::And => 4,
                AluOp8::Xor => 5,
                AluOp8::Or => 6,
                AluOp8::Cp => 7,
            };
            match src {
                Op8::Imm(v) => (vec![0xc6 | (n << 3), *v], 7),
                Op8::Indexed(r, d) => (vec![prefix(*r), 0x86 | (n << 3), *d as u8], 19),
                s => (
                    vec![0x80 | (n << 3) | byte_code(*s)?],
                    if *s == Op8::HlInd { 7 } else { 4 },
                ),
            }
        }
        Add16 { dst, src } => match dst {
            Reg16::HL => (vec![0x09 | (pair(*src)? << 4)], 11),
            Reg16::IX | Reg16::IY => {
                let p = if *dst == Reg16::IX { 0xdd } else { 0xfd };
                let n = if src == dst {
                    2
                } else {
                    match src {
                        Reg16::BC => 0,
                        Reg16::DE => 1,
                        Reg16::SP => 3,
                        _ => return Err("invalid indexed ADD source".into()),
                    }
                };
                (vec![p, 0x09 | (n << 4)], 15)
            }
            _ => return Err("ADD16 destination must be HL, IX or IY".into()),
        },
        SbcHl { src } | AdcHl { src } => (
            vec![
                0xed,
                (if matches!(inst, SbcHl { .. }) {
                    0x42
                } else {
                    0x4a
                }) | (pair(*src)? << 4),
            ],
            15,
        ),
        Inc8(t) | Dec8(t) => {
            let base = if matches!(inst, Inc8(_)) { 0x04 } else { 0x05 };
            match t {
                Op8::Indexed(r, d) => (vec![prefix(*r), base | 0x30, *d as u8], 23),
                t => {
                    let r = byte_code(*t)?;
                    (vec![base | (r << 3)], if r == 6 { 11 } else { 4 })
                }
            }
        }
        Inc16(r) | Dec16(r) => {
            let base = if matches!(inst, Inc16(_)) { 0x03 } else { 0x0b };
            match r {
                Reg16::IX => (vec![0xdd, base | 0x20], 10),
                Reg16::IY => (vec![0xfd, base | 0x20], 10),
                r => (vec![base | (pair(*r)? << 4)], 6),
            }
        }
        Shift8 { op, target } => cb(
            match op {
                ShiftOp::Rlc => 0x00,
                ShiftOp::Rrc => 0x08,
                ShiftOp::Rl => 0x10,
                ShiftOp::Rr => 0x18,
                ShiftOp::Sla => 0x20,
                ShiftOp::Sra => 0x28,
                ShiftOp::Srl => 0x38,
            },
            *target,
            false,
        )?,
        Bit { bit, target } | Set { bit, target } | Res { bit, target } => {
            if *bit > 7 {
                return Err("bit index out of range 0..=7".into());
            }
            let base = if matches!(inst, Bit { .. }) {
                0x40
            } else if matches!(inst, Res { .. }) {
                0x80
            } else {
                0xc0
            };
            cb(base | (*bit << 3), *target, matches!(inst, Bit { .. }))?
        }
        ExDeHl => (vec![0xeb], 4),
        ExAf => (vec![0x08], 4),
        Exx => (vec![0xd9], 4),
        ExSpHl => (vec![0xe3], 19),
        ExSpIndex(r) => (vec![prefix(*r), 0xe3], 23),
        Push(r) | Pop(r) => {
            let push = matches!(inst, Push(_));
            let base = if push { 0xc5 } else { 0xc1 };
            match r {
                Reg16::IX => (vec![0xdd, base | 0x20], if push { 15 } else { 14 }),
                Reg16::IY => (vec![0xfd, base | 0x20], if push { 15 } else { 14 }),
                r => {
                    let n = if *r == Reg16::AF { 3 } else { pair(*r)? };
                    if *r == Reg16::SP {
                        return Err("PUSH/POP SP is invalid".into());
                    }
                    (vec![base | (n << 4)], if push { 11 } else { 10 })
                }
            }
        }
        Jp { cond, target } => word(
            cond.map_or(0xc3, |c| 0xc2 | (cc(c) << 3)),
            eval(target)?,
            10,
        ),
        Call { cond, target } => word(
            cond.map_or(0xcd, |c| 0xc4 | (cc(c) << 3)),
            eval(target)?,
            17,
        ),
        JpInd(r) => match r {
            Reg16::HL => (vec![0xe9], 4),
            Reg16::IX => (vec![0xdd, 0xe9], 8),
            Reg16::IY => (vec![0xfd, 0xe9], 8),
            _ => return Err("indirect JP requires HL, IX or IY".into()),
        },
        Jr { cond, target } => {
            let op = match cond {
                None => 0x18,
                Some(c) if cc(*c) < 4 => 0x20 | (cc(*c) << 3),
                _ => return Err("invalid JR condition".into()),
            };
            (vec![op, relative(target, "JR")?], 12)
        }
        Djnz(target) => (vec![0x10, relative(target, "DJNZ")?], 13),
        Ret(None) => (vec![0xc9], 10),
        Ret(Some(c)) => (vec![0xc0 | (cc(*c) << 3)], 11),
        InAImm(n) => (vec![0xdb, *n], 11),
        OutImmA(n) => (vec![0xd3, *n], 11),
        InAC => (vec![0xed, 0x78], 12),
        OutCA => (vec![0xed, 0x79], 12),
        Nop => (vec![0x00], 4),
        Halt => (vec![0x76], 4),
        Di => (vec![0xf3], 4),
        Ei => (vec![0xfb], 4),
        Scf => (vec![0x37], 4),
        Ccf => (vec![0x3f], 4),
        Cpl => (vec![0x2f], 4),
        Daa => (vec![0x27], 4),
        Rla => (vec![0x17], 4),
        Rra => (vec![0x1f], 4),
        Rlca => (vec![0x07], 4),
        Rrca => (vec![0x0f], 4),
        Rld => (vec![0xed, 0x6f], 18),
        Rrd => (vec![0xed, 0x67], 18),
        Neg => (vec![0xed, 0x44], 8),
        Ldi => (vec![0xed, 0xa0], 16),
        Ldd => (vec![0xed, 0xa8], 16),
        Ldir => (vec![0xed, 0xb0], 21),
        Lddr => (vec![0xed, 0xb8], 21),
        Reti => (vec![0xed, 0x4d], 14),
        Retn => (vec![0xed, 0x45], 14),
        Raw(_) => return Err("opaque assembly must enter through the external parser".into()),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn typed_encodings_match_the_legacy_encoder() {
        let regs = [
            Reg8::A,
            Reg8::B,
            Reg8::C,
            Reg8::D,
            Reg8::E,
            Reg8::H,
            Reg8::L,
        ];
        let pairs = [Reg16::BC, Reg16::DE, Reg16::HL, Reg16::SP];
        let mut ops: Vec<_> = regs.iter().copied().map(Op8::Reg).collect();
        ops.extend([Op8::HlInd, Op8::Imm(0), Op8::Imm(255)]);
        for r in [IndexReg::IX, IndexReg::IY] {
            for d in [-128, 0, 127] {
                ops.push(Op8::Indexed(r, d));
            }
        }
        let mut instructions = Vec::new();
        for src in &ops {
            for dst in regs {
                instructions.push(LirInst::Ld8 { dst, src: *src });
            }
            for op in [
                AluOp8::Add,
                AluOp8::Adc,
                AluOp8::Sub,
                AluOp8::Sbc,
                AluOp8::And,
                AluOp8::Xor,
                AluOp8::Or,
                AluOp8::Cp,
            ] {
                instructions.push(LirInst::Alu8 { op, src: *src });
            }
            if !matches!(src, Op8::Imm(_)) {
                instructions.extend([LirInst::Inc8(*src), LirInst::Dec8(*src)]);
                for op in [
                    ShiftOp::Rlc,
                    ShiftOp::Rrc,
                    ShiftOp::Rl,
                    ShiftOp::Rr,
                    ShiftOp::Sla,
                    ShiftOp::Sra,
                    ShiftOp::Srl,
                ] {
                    instructions.push(LirInst::Shift8 { op, target: *src });
                }
                for bit in 0..8 {
                    instructions.extend([
                        LirInst::Bit { bit, target: *src },
                        LirInst::Set { bit, target: *src },
                        LirInst::Res { bit, target: *src },
                    ]);
                }
            }
            if matches!(src, Op8::Reg(_) | Op8::Imm(_)) {
                instructions.push(LirInst::StHlInd8 { src: *src });
                for reg in [IndexReg::IX, IndexReg::IY] {
                    for disp in [-128, 0, 127] {
                        instructions.push(LirInst::LdInd8 {
                            reg,
                            disp,
                            src: *src,
                        });
                    }
                }
            }
        }
        for r in pairs.into_iter().chain([Reg16::IX, Reg16::IY]) {
            instructions.extend([LirInst::Inc16(r), LirInst::Dec16(r)]);
            for val in [
                SymExpr::Addr(0),
                SymExpr::Addr(65535),
                SymExpr::Sym("sym".into()),
                SymExpr::SymOffset("sym".into(), -3),
            ] {
                instructions.extend([
                    LirInst::Ld16Imm {
                        dst: r,
                        val: val.clone(),
                    },
                    LirInst::Ld16Mem {
                        dst: r,
                        addr: val.clone(),
                    },
                    LirInst::St16Mem { src: r, addr: val },
                ]);
            }
            if r != Reg16::SP {
                instructions.extend([LirInst::Push(r), LirInst::Pop(r)]);
            }
        }
        instructions.extend([LirInst::Push(Reg16::AF), LirInst::Pop(Reg16::AF)]);
        for src in pairs {
            instructions.extend([
                LirInst::Add16 {
                    dst: Reg16::HL,
                    src,
                },
                LirInst::AdcHl { src },
                LirInst::SbcHl { src },
            ]);
        }
        for dst in [Reg16::IX, Reg16::IY] {
            for src in [Reg16::BC, Reg16::DE, dst, Reg16::SP] {
                instructions.push(LirInst::Add16 { dst, src });
            }
        }
        for cond in [
            None,
            Some(Cond::NZ),
            Some(Cond::Z),
            Some(Cond::NC),
            Some(Cond::C),
            Some(Cond::PO),
            Some(Cond::PE),
            Some(Cond::P),
            Some(Cond::M),
        ] {
            instructions.extend([
                LirInst::Jp {
                    cond,
                    target: "dest".into(),
                },
                LirInst::Call {
                    cond,
                    target: "dest".into(),
                },
                LirInst::Ret(cond),
            ]);
            if cond.is_none_or(|c| cc(c) < 4) {
                instructions.push(LirInst::Jr {
                    cond,
                    target: "dest".into(),
                });
            }
        }
        for reg in [Reg16::HL, Reg16::IX, Reg16::IY] {
            instructions.push(LirInst::JpInd(reg));
        }
        for reg in [Reg16::BC, Reg16::DE] {
            instructions.extend([LirInst::LdAInd16(reg), LirInst::StInd16A(reg)]);
        }
        instructions.extend([
            LirInst::LdMem8 {
                dst: Reg8::A,
                addr: SymExpr::Sym("sym".into()),
            },
            LirInst::StMem8 {
                src: Reg8::A,
                addr: SymExpr::SymOffset("sym".into(), 5),
            },
            LirInst::LdSp(Reg16::HL),
            LirInst::ExDeHl,
            LirInst::ExSpHl,
            LirInst::ExSpIndex(IndexReg::IX),
            LirInst::ExSpIndex(IndexReg::IY),
            LirInst::Djnz("dest".into()),
            LirInst::InAImm(255),
            LirInst::OutImmA(0),
            LirInst::InAC,
            LirInst::OutCA,
            LirInst::Nop,
            LirInst::Halt,
            LirInst::Di,
            LirInst::Ei,
            LirInst::Scf,
            LirInst::Ccf,
            LirInst::Cpl,
            LirInst::Daa,
            LirInst::Rla,
            LirInst::Rra,
            LirInst::Rlca,
            LirInst::Rrca,
            LirInst::Rld,
            LirInst::Rrd,
            LirInst::Neg,
            LirInst::Ldi,
            LirInst::Ldd,
            LirInst::Ldir,
            LirInst::Lddr,
            LirInst::ExAf,
            LirInst::Reti,
            LirInst::Retn,
        ]);
        let symbols = HashMap::from([("sym".into(), 0x2345), ("dest".into(), 0x1004)]);
        for inst in instructions {
            let text = inst.format_zilog();
            let (mnemonic, tail) = text.split_once(' ').unwrap_or((&text, ""));
            let operands: Vec<String> = if tail.is_empty() {
                Vec::new()
            } else {
                tail.split(',').map(|s| s.trim().into()).collect()
            };
            let expected =
                encode_inst(mnemonic, &operands, 0x1000, &symbols, "f", None, true).unwrap();
            let encoded = encode_lir(&inst, 0x1000, &symbols, "f", None, true).unwrap();
            assert_eq!(encoded, expected, "{text}");
            assert_eq!(encoded.0.len(), inst.byte_len(), "{text}");
        }
    }
}
