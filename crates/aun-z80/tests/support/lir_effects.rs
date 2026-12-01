//! Check memory and stack effects against actual execution, beyond register-only windows.
use super::*;
use aun_z80::lir::{LirItem, MemoryAddress, MemoryKind, MemorySize, Reg16, StackEffect, SymExpr};

fn registers(cpu: &Z80) -> [u16; 11] {
    [
        cpu.a.into(),
        cpu.f.into(),
        cpu.b.into(),
        cpu.c.into(),
        cpu.d.into(),
        cpu.e.into(),
        cpu.h.into(),
        cpu.l.into(),
        cpu.ix,
        cpu.iy,
        cpu.sp,
    ]
}

fn base(reg: Reg16, r: &[u16; 11]) -> u16 {
    match reg {
        Reg16::AF => r[0] << 8 | r[1],
        Reg16::BC => r[2] << 8 | r[3],
        Reg16::DE => r[4] << 8 | r[5],
        Reg16::HL => r[6] << 8 | r[7],
        Reg16::IX => r[8],
        Reg16::IY => r[9],
        Reg16::SP => r[10],
    }
}

#[test]
fn memory_stack_and_preserved_registers_match_reference_execution() {
    let texts = [
        "ld a, (hl)",
        "ld (hl), e",
        "ld (hl), 0x81",
        "ld a, (bc)",
        "ld (de), a",
        "ld l, (ix - 2)",
        "ld (iy + 3), a",
        "ld (ix - 3), 0x81",
        "ld a, (0xC000)",
        "ld (0xC000), a",
        "ld hl, (0xC000)",
        "ld (0xC000), de",
        "ld (0xFFFF), hl",
        "ld ix, (0xC000)",
        "inc (hl)",
        "dec (ix - 2)",
        "rl (iy + 3)",
        "bit 7, (hl)",
        "set 2, (ix - 2)",
        "res 3, (iy + 3)",
        "rld",
        "rrd",
        "ldir",
        "lddr",
        "push hl",
        "pop af",
        "push ix",
        "pop iy",
        "ex (sp), hl",
        "ex (sp), ix",
        "call 0x0040",
        "call z, 0x0040",
        "ret",
        "ret nz",
        "reti",
        "retn",
        "inc sp",
        "dec sp",
        "ld sp, hl",
        "jp (hl)",
        "djnz 0x0010",
        "daa",
    ];
    for text in texts {
        let LirItem::Inst(inst) = aun_z80::lir::parse_zilog_to_lir(text).remove(0) else {
            panic!("not an instruction: {text}");
        };
        let effects = inst.effects();
        assert!(!effects.unknown, "{text}");
        let code = aun_z80::asm::assemble_z80(text, 0).unwrap();
        for seed in 0..8u8 {
            let mut cpu = Z80::new();
            for (i, byte) in cpu.ram.iter_mut().enumerate() {
                *byte = (i as u8).wrapping_mul(17).wrapping_add(seed * 13);
            }
            cpu.ram[..code.bytes.len()].copy_from_slice(&code.bytes);
            cpu.a = seed.wrapping_mul(37);
            cpu.f = seed.wrapping_mul(31);
            cpu.set_bc(4);
            cpu.set_de(0xC200);
            cpu.set_hl(0xC100);
            cpu.ix = 0xC300;
            cpu.iy = 0xC400;
            cpu.sp = 0xD000;
            let before = registers(&cpu);
            let memory = cpu.ram.clone();
            cpu.step(&mut MockHal::default());
            let after = registers(&cpu);
            for i in 0..11 {
                let unwritten = if i == 1 {
                    u16::from(0xD7 & !effects.flags_written.bits())
                } else if effects.writes.bits() & (1 << i) == 0 {
                    u16::MAX
                } else {
                    0
                };
                assert_eq!(
                    (before[i] ^ after[i]) & unwritten,
                    0,
                    "undeclared register write: {text}, seed {seed}, register {i}"
                );
            }
            let delta = cpu.sp.wrapping_sub(before[10]);
            match effects.stack {
                StackEffect::Adjust(expected) => assert_eq!(delta, expected as u16, "{text}"),
                StackEffect::ConditionalAdjust(expected) => {
                    assert!(delta == 0 || delta == expected as u16, "{text}")
                }
                StackEffect::Assign => {}
                StackEffect::Unknown => panic!("unknown SP: {text}"),
            }
            for (address, (&old, &new)) in memory.iter().zip(&cpu.ram).enumerate() {
                if old == new {
                    continue;
                }
                let covered = effects.memory.iter().flatten().any(|access| {
                    if access.kind == MemoryKind::Read {
                        return false;
                    }
                    let count = match access.size {
                        MemorySize::Bytes(n) => u32::from(n),
                        MemorySize::BcCount => {
                            let n = base(Reg16::BC, &before);
                            if n == 0 { 65536 } else { u32::from(n) }
                        }
                        MemorySize::Unknown => return true,
                    };
                    let (start, descending) = match access.address {
                        MemoryAddress::Fixed(SymExpr::Addr(n)) => (*n, false),
                        MemoryAddress::Indirect {
                            base: reg,
                            displacement,
                        } => (base(reg, &before).wrapping_add(displacement as u16), false),
                        MemoryAddress::Block {
                            base: reg,
                            descending,
                        } => (base(reg, &before), descending),
                        _ => panic!("unresolved test address: {text}"),
                    };
                    let distance = if descending {
                        start.wrapping_sub(address as u16)
                    } else {
                        (address as u16).wrapping_sub(start)
                    };
                    u32::from(distance) < count
                });
                assert!(
                    covered,
                    "undeclared memory write: {text}, seed {seed}, address {address:04X}"
                );
            }
        }
    }
}
