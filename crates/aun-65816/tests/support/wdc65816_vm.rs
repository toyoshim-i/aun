//! Lightweight built-in WDC 65C816 / Ricoh 5A22 (Super Famicom / SNES) VM for compiler E2E tests.
#![allow(dead_code)]

use aun_ir::Wdc65816Variant;

const FLAG_C: u8 = 0x01;
const FLAG_Z: u8 = 0x02;
const FLAG_I: u8 = 0x04;
const FLAG_D: u8 = 0x08;
const FLAG_X: u8 = 0x10; // Index width (1 = 8-bit, 0 = 16-bit)
const FLAG_M: u8 = 0x20; // Accumulator width (1 = 8-bit, 0 = 16-bit)
const FLAG_V: u8 = 0x40;
const FLAG_N: u8 = 0x80;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StopReason {
    HaltLoop(u16),
    CycleLimit,
}

pub struct Wdc65816Vm {
    pub variant: Wdc65816Variant,
    pub a: u16,
    pub x: u16,
    pub y: u16,
    pub sp: u16,
    pub d: u16,
    pub dbr: u8,
    pub pbr: u8,
    pub p: u8,
    pub emul: bool,
    pub pc: u16,
    pub wram: [u8; 8192],
    pub rom: Vec<u8>,
    pub vram: Vec<u8>,
    pub cgram: [u8; 512],
    pub oam: [u8; 544],
    pub vmadd: u16,
    pub cgadd: u16,
    pub oamadd: u16,
    pub ppu_writes: Vec<(u16, u8)>,
    pub wrmpya: u8,
    pub rdmp: u16,
    pub joy1: u16,
    pub cycles: u64,
}

impl Wdc65816Vm {
    pub fn new(variant: Wdc65816Variant) -> Self {
        Self {
            variant,
            a: 0,
            x: 0,
            y: 0,
            sp: 0x01FF,
            d: 0,
            dbr: 0,
            pbr: 0,
            p: FLAG_I | FLAG_M | FLAG_X,
            emul: true,
            pc: 0,
            wram: [0; 8192],
            rom: vec![0; 32768],
            vram: vec![0; 65536],
            cgram: [0; 512],
            oam: [0; 544],
            vmadd: 0,
            cgadd: 0,
            oamadd: 0,
            ppu_writes: Vec::new(),
            wrmpya: 0,
            rdmp: 0,
            joy1: 0,
            cycles: 0,
        }
    }

    pub fn load_sfc(&mut self, sfc: &[u8]) -> Result<(), String> {
        if sfc.len() < 32768 {
            return Err("SFC ROM must be at least 32 KiB".to_string());
        }
        // Verify SNES LoROM checksum & complement at 0x7FDC..0x7FDF.
        let comp = u16::from_le_bytes([sfc[0x7FDC], sfc[0x7FDD]]);
        let sum = u16::from_le_bytes([sfc[0x7FDE], sfc[0x7FDF]]);
        if (comp ^ sum) != 0xFFFF {
            return Err(format!(
                "invalid SNES checksum complement: comp=0x{comp:04X}, sum=0x{sum:04X}"
            ));
        }
        self.rom = sfc.to_vec();
        self.reset();
        Ok(())
    }

    pub fn reset(&mut self) {
        self.emul = true;
        self.sp = 0x01FF;
        self.d = 0;
        self.dbr = 0;
        self.pbr = 0;
        self.p = FLAG_I | FLAG_M | FLAG_X;
        let lo = self.read(0xFFFC) as u16;
        let hi = self.read(0xFFFD) as u16;
        self.pc = (hi << 8) | lo;
    }

    pub fn trigger_nmi(&mut self) {
        if !self.emul {
            self.push8(self.pbr);
            self.push16(self.pc);
            self.push8(self.p);
            self.pbr = 0;
            self.p |= FLAG_I;
            self.p &= !FLAG_D;
            let lo = self.read(0xFFEA) as u16;
            let hi = self.read(0xFFEB) as u16;
            self.pc = (hi << 8) | lo;
        } else {
            self.push16(self.pc);
            self.push8(self.p);
            self.p |= FLAG_I;
            let lo = self.read(0xFFFA) as u16;
            let hi = self.read(0xFFFB) as u16;
            self.pc = (hi << 8) | lo;
        }
    }

    fn a8(&self) -> bool {
        self.emul || (self.p & FLAG_M) != 0
    }

    fn i8(&self) -> bool {
        self.emul || (self.p & FLAG_X) != 0
    }

    pub fn read(&self, addr: u16) -> u8 {
        match addr {
            0x0000..=0x1FFF => self.wram[addr as usize],
            0x4210 => 0x80, // RDNMI: VBlank flag set
            0x4212 => 0x00, // HVBJOY: auto-joypad ready
            0x4216 => (self.rdmp & 0xFF) as u8,
            0x4217 => (self.rdmp >> 8) as u8,
            0x4218 => (self.joy1 & 0xFF) as u8,
            0x4219 => (self.joy1 >> 8) as u8,
            0x8000..=0xFFFF => self.rom[(addr - 0x8000) as usize % self.rom.len()],
            _ => 0,
        }
    }

    pub fn write(&mut self, addr: u16, val: u8) {
        match addr {
            0x0000..=0x1FFF => self.wram[addr as usize] = val,
            0x2100..=0x213F => {
                self.ppu_writes.push((addr, val));
                match addr {
                    0x2102 => self.oamadd = (self.oamadd & 0xFF00) | (val as u16),
                    0x2103 => self.oamadd = (self.oamadd & 0x00FF) | (((val & 1) as u16) << 8),
                    0x2104 => {
                        let idx = (self.oamadd as usize) % self.oam.len();
                        self.oam[idx] = val;
                        self.oamadd = self.oamadd.wrapping_add(1);
                    }
                    0x2116 => self.vmadd = (self.vmadd & 0xFF00) | (val as u16),
                    0x2117 => self.vmadd = (self.vmadd & 0x00FF) | ((val as u16) << 8),
                    0x2118 => {
                        let idx = ((self.vmadd as usize) * 2) & 0xFFFF;
                        self.vram[idx] = val;
                    }
                    0x2119 => {
                        let idx = (((self.vmadd as usize) * 2) + 1) & 0xFFFF;
                        self.vram[idx] = val;
                        self.vmadd = self.vmadd.wrapping_add(1);
                    }
                    0x2121 => self.cgadd = (val as u16) * 2,
                    0x2122 => {
                        let idx = (self.cgadd as usize) & 0x1FF;
                        self.cgram[idx] = val;
                        self.cgadd = self.cgadd.wrapping_add(1);
                    }
                    _ => {}
                }
            }
            0x4202 => self.wrmpya = val,
            0x4203 => self.rdmp = (self.wrmpya as u16) * (val as u16),
            _ => {}
        }
    }

    fn fetch8(&mut self) -> u8 {
        let b = self.read(self.pc);
        self.pc = self.pc.wrapping_add(1);
        b
    }

    fn fetch16(&mut self) -> u16 {
        let lo = self.fetch8() as u16;
        let hi = self.fetch8() as u16;
        (hi << 8) | lo
    }

    fn push8(&mut self, v: u8) {
        self.wram[(self.sp as usize) & 0x1FFF] = v;
        if self.emul {
            self.sp = 0x0100 | ((self.sp.wrapping_sub(1)) & 0xFF);
        } else {
            self.sp = self.sp.wrapping_sub(1);
        }
    }

    fn pop8(&mut self) -> u8 {
        if self.emul {
            self.sp = 0x0100 | ((self.sp.wrapping_add(1)) & 0xFF);
        } else {
            self.sp = self.sp.wrapping_add(1);
        }
        self.wram[(self.sp as usize) & 0x1FFF]
    }

    fn push16(&mut self, v: u16) {
        self.push8((v >> 8) as u8);
        self.push8((v & 0xFF) as u8);
    }

    fn pop16(&mut self) -> u16 {
        let lo = self.pop8() as u16;
        let hi = self.pop8() as u16;
        (hi << 8) | lo
    }

    fn set_flag(&mut self, f: u8, cond: bool) {
        if cond {
            self.p |= f;
        } else {
            self.p &= !f;
        }
    }

    fn set_zn8(&mut self, v: u8) -> u8 {
        self.set_flag(FLAG_Z, v == 0);
        self.set_flag(FLAG_N, (v & 0x80) != 0);
        v
    }

    fn set_zn16(&mut self, v: u16) -> u16 {
        self.set_flag(FLAG_Z, v == 0);
        self.set_flag(FLAG_N, (v & 0x8000) != 0);
        v
    }

    fn dp_addr(&mut self) -> u16 {
        self.d.wrapping_add(self.fetch8() as u16)
    }

    fn dpx_addr(&mut self) -> u16 {
        self.d
            .wrapping_add(self.fetch8() as u16)
            .wrapping_add(self.x & 0xFF)
    }

    fn indy_addr(&mut self) -> u16 {
        let dp = self.dp_addr();
        let lo = self.read(dp) as u16;
        let hi = self.read(dp.wrapping_add(1)) as u16;
        ((hi << 8) | lo).wrapping_add(self.y & if self.i8() { 0xFF } else { 0xFFFF })
    }

    fn adc8(&mut self, rhs: u8) {
        let a = (self.a & 0xFF) as u8;
        let c = u16::from((self.p & FLAG_C) != 0);
        let sum = (a as u16) + (rhs as u16) + c;
        let res = sum as u8;
        let ov = (((a ^ rhs) & 0x80) == 0) && (((a ^ res) & 0x80) != 0);
        self.set_flag(FLAG_C, sum > 0xFF);
        self.set_flag(FLAG_V, ov);
        self.a = (self.a & 0xFF00) | (self.set_zn8(res) as u16);
    }

    fn cmp8(&mut self, lhs: u8, rhs: u8) {
        self.set_flag(FLAG_C, lhs >= rhs);
        self.set_zn8(lhs.wrapping_sub(rhs));
    }

    fn branch(&mut self, cond: bool) {
        let disp = self.fetch8() as i8;
        if cond {
            self.pc = self.pc.wrapping_add(disp as i16 as u16);
        }
    }

    pub fn run(&mut self, max_cycles: u64) -> StopReason {
        let target = self.cycles.saturating_add(max_cycles);
        while self.cycles < target {
            let start_pc = self.pc;
            let op = self.fetch8();
            self.cycles += 2;
            match op {
                // 65C816 native mode & register width control
                0xFB => {
                    let old_c = (self.p & FLAG_C) != 0;
                    self.set_flag(FLAG_C, self.emul);
                    self.emul = old_c;
                    if self.emul {
                        self.p |= FLAG_M | FLAG_X;
                        self.x &= 0xFF;
                        self.y &= 0xFF;
                        self.sp = 0x0100 | (self.sp & 0xFF);
                    }
                }
                0xC2 => {
                    let imm = self.fetch8();
                    self.p &= !imm;
                    if self.emul {
                        self.p |= FLAG_M | FLAG_X;
                    }
                }
                0xE2 => {
                    let imm = self.fetch8();
                    self.p |= imm;
                    if self.i8() {
                        self.x &= 0xFF;
                        self.y &= 0xFF;
                    }
                }

                // Stack (6502 + 65C816)
                0x48 => self.push8((self.a & 0xFF) as u8),
                0x68 => {
                    let v = self.pop8();
                    self.a = (self.a & 0xFF00) | (self.set_zn8(v) as u16);
                }
                0xDA => {
                    if self.i8() {
                        self.push8(self.x as u8);
                    } else {
                        self.push16(self.x);
                    }
                }
                0xFA => {
                    if self.i8() {
                        let v = self.pop8();
                        self.x = self.set_zn8(v) as u16;
                    } else {
                        let v = self.pop16();
                        self.x = self.set_zn16(v);
                    }
                }
                0x5A => {
                    if self.i8() {
                        self.push8(self.y as u8);
                    } else {
                        self.push16(self.y);
                    }
                }
                0x7A => {
                    if self.i8() {
                        let v = self.pop8();
                        self.y = self.set_zn8(v) as u16;
                    } else {
                        let v = self.pop16();
                        self.y = self.set_zn16(v);
                    }
                }
                0xF4 => {
                    let v = self.fetch16();
                    self.push16(v);
                }
                0x2B => {
                    let v = self.pop16();
                    self.d = self.set_zn16(v);
                }
                0x4B => self.push8(self.pbr),
                0xAB => {
                    let v = self.pop8();
                    self.dbr = self.set_zn8(v);
                }

                // LDA / LDX / LDY
                0xA9 => {
                    if self.a8() {
                        let v = self.fetch8();
                        self.a = (self.a & 0xFF00) | (self.set_zn8(v) as u16);
                    } else {
                        let v = self.fetch16();
                        self.a = self.set_zn16(v);
                    }
                }
                0xA5 | 0xB5 | 0xAD | 0xBD | 0xB9 | 0xB1 => {
                    let a = match op {
                        0xA5 => self.dp_addr(),
                        0xB5 => self.dpx_addr(),
                        0xAD => self.fetch16(),
                        0xBD => self.fetch16().wrapping_add(self.x),
                        0xB9 => self.fetch16().wrapping_add(self.y),
                        _ => self.indy_addr(),
                    };
                    let v = self.read(a);
                    self.a = (self.a & 0xFF00) | (self.set_zn8(v) as u16);
                }
                0xA2 => {
                    if self.i8() {
                        let v = self.fetch8();
                        self.x = self.set_zn8(v) as u16;
                    } else {
                        let v = self.fetch16();
                        self.x = self.set_zn16(v);
                    }
                }
                0xA6 | 0xAE => {
                    let a = if op == 0xA6 {
                        self.dp_addr()
                    } else {
                        self.fetch16()
                    };
                    let v = self.read(a);
                    self.x = self.set_zn8(v) as u16;
                }
                0xA0 => {
                    if self.i8() {
                        let v = self.fetch8();
                        self.y = self.set_zn8(v) as u16;
                    } else {
                        let v = self.fetch16();
                        self.y = self.set_zn16(v);
                    }
                }
                0xA4 | 0xAC => {
                    let a = if op == 0xA4 {
                        self.dp_addr()
                    } else {
                        self.fetch16()
                    };
                    let v = self.read(a);
                    self.y = self.set_zn8(v) as u16;
                }

                // STA / STX / STY / STZ
                0x85 | 0x95 | 0x8D | 0x9D | 0x99 | 0x91 => {
                    let a = match op {
                        0x85 => self.dp_addr(),
                        0x95 => self.dpx_addr(),
                        0x8D => self.fetch16(),
                        0x9D => self.fetch16().wrapping_add(self.x),
                        0x99 => self.fetch16().wrapping_add(self.y),
                        _ => self.indy_addr(),
                    };
                    self.write(a, (self.a & 0xFF) as u8);
                }
                0x86 | 0x8E => {
                    let a = if op == 0x86 {
                        self.dp_addr()
                    } else {
                        self.fetch16()
                    };
                    self.write(a, self.x as u8);
                }
                0x84 | 0x8C => {
                    let a = if op == 0x84 {
                        self.dp_addr()
                    } else {
                        self.fetch16()
                    };
                    self.write(a, self.y as u8);
                }
                0x64 | 0x74 | 0x9C | 0x9E => {
                    let a = match op {
                        0x64 => self.dp_addr(),
                        0x74 => self.dpx_addr(),
                        0x9C => self.fetch16(),
                        _ => self.fetch16().wrapping_add(self.x),
                    };
                    self.write(a, 0);
                }

                // Transfers
                0xAA => self.x = self.set_zn8(self.a as u8) as u16,
                0xA8 => self.y = self.set_zn8(self.a as u8) as u16,
                0x8A => self.a = (self.a & 0xFF00) | (self.set_zn8(self.x as u8) as u16),
                0x98 => self.a = (self.a & 0xFF00) | (self.set_zn8(self.y as u8) as u16),
                0x9A => {
                    self.sp = if self.emul {
                        0x0100 | (self.x & 0xFF)
                    } else {
                        self.x
                    };
                }

                // Logic & ALU
                0x29 | 0x25 | 0x2D => {
                    let v = match op {
                        0x29 => self.fetch8(),
                        0x25 => {
                            let a = self.dp_addr();
                            self.read(a)
                        }
                        _ => {
                            let a = self.fetch16();
                            self.read(a)
                        }
                    };
                    self.a = (self.a & 0xFF00) | (self.set_zn8((self.a as u8) & v) as u16);
                }
                0x09 | 0x05 | 0x0D => {
                    let v = match op {
                        0x09 => self.fetch8(),
                        0x05 => {
                            let a = self.dp_addr();
                            self.read(a)
                        }
                        _ => {
                            let a = self.fetch16();
                            self.read(a)
                        }
                    };
                    self.a = (self.a & 0xFF00) | (self.set_zn8((self.a as u8) | v) as u16);
                }
                0x49 | 0x45 | 0x4D => {
                    let v = match op {
                        0x49 => self.fetch8(),
                        0x45 => {
                            let a = self.dp_addr();
                            self.read(a)
                        }
                        _ => {
                            let a = self.fetch16();
                            self.read(a)
                        }
                    };
                    self.a = (self.a & 0xFF00) | (self.set_zn8((self.a as u8) ^ v) as u16);
                }
                0x69 | 0x65 | 0x6D => {
                    let v = match op {
                        0x69 => self.fetch8(),
                        0x65 => {
                            let a = self.dp_addr();
                            self.read(a)
                        }
                        _ => {
                            let a = self.fetch16();
                            self.read(a)
                        }
                    };
                    self.adc8(v);
                }
                0xE9 | 0xE5 | 0xED => {
                    let v = match op {
                        0xE9 => self.fetch8(),
                        0xE5 => {
                            let a = self.dp_addr();
                            self.read(a)
                        }
                        _ => {
                            let a = self.fetch16();
                            self.read(a)
                        }
                    };
                    self.adc8(!v);
                }
                0xC9 | 0xC5 | 0xCD => {
                    let v = match op {
                        0xC9 => self.fetch8(),
                        0xC5 => {
                            let a = self.dp_addr();
                            self.read(a)
                        }
                        _ => {
                            let a = self.fetch16();
                            self.read(a)
                        }
                    };
                    self.cmp8(self.a as u8, v);
                }
                0xE0 | 0xE4 | 0xEC => {
                    let v = match op {
                        0xE0 => self.fetch8(),
                        0xE4 => {
                            let a = self.dp_addr();
                            self.read(a)
                        }
                        _ => {
                            let a = self.fetch16();
                            self.read(a)
                        }
                    };
                    self.cmp8(self.x as u8, v);
                }
                0xC0 | 0xC4 | 0xCC => {
                    let v = match op {
                        0xC0 => self.fetch8(),
                        0xC4 => {
                            let a = self.dp_addr();
                            self.read(a)
                        }
                        _ => {
                            let a = self.fetch16();
                            self.read(a)
                        }
                    };
                    self.cmp8(self.y as u8, v);
                }

                // INC / DEC / Shifts
                0xE6 | 0xEE => {
                    let a = if op == 0xE6 {
                        self.dp_addr()
                    } else {
                        self.fetch16()
                    };
                    let v = self.read(a).wrapping_add(1);
                    self.write(a, v);
                    self.set_zn8(v);
                }
                0xC6 | 0xCE => {
                    let a = if op == 0xC6 {
                        self.dp_addr()
                    } else {
                        self.fetch16()
                    };
                    let v = self.read(a).wrapping_sub(1);
                    self.write(a, v);
                    self.set_zn8(v);
                }
                0xE8 => self.x = self.set_zn8((self.x as u8).wrapping_add(1)) as u16,
                0xC8 => self.y = self.set_zn8((self.y as u8).wrapping_add(1)) as u16,
                0xCA => self.x = self.set_zn8((self.x as u8).wrapping_sub(1)) as u16,
                0x88 => self.y = self.set_zn8((self.y as u8).wrapping_sub(1)) as u16,
                0x0A => {
                    let a = self.a as u8;
                    self.set_flag(FLAG_C, (a & 0x80) != 0);
                    self.a = (self.a & 0xFF00) | (self.set_zn8(a << 1) as u16);
                }
                0x06 | 0x0E => {
                    let a = if op == 0x06 {
                        self.dp_addr()
                    } else {
                        self.fetch16()
                    };
                    let v = self.read(a);
                    self.set_flag(FLAG_C, (v & 0x80) != 0);
                    let r = self.set_zn8(v << 1);
                    self.write(a, r);
                }
                0x4A => {
                    let a = self.a as u8;
                    self.set_flag(FLAG_C, (a & 1) != 0);
                    self.a = (self.a & 0xFF00) | (self.set_zn8(a >> 1) as u16);
                }
                0x2A | 0x6A => {
                    let a = self.a as u8;
                    let c = u8::from((self.p & FLAG_C) != 0);
                    let (out, r) = if op == 0x2A {
                        (a & 0x80, (a << 1) | c)
                    } else {
                        (a & 1, (a >> 1) | (c << 7))
                    };
                    self.set_flag(FLAG_C, out != 0);
                    self.a = (self.a & 0xFF00) | (self.set_zn8(r) as u16);
                }
                0x46 | 0x4E => {
                    let a = if op == 0x46 {
                        self.dp_addr()
                    } else {
                        self.fetch16()
                    };
                    let v = self.read(a);
                    self.set_flag(FLAG_C, (v & 1) != 0);
                    let r = self.set_zn8(v >> 1);
                    self.write(a, r);
                }
                0x26 | 0x2E => {
                    let a = if op == 0x26 {
                        self.dp_addr()
                    } else {
                        self.fetch16()
                    };
                    let v = self.read(a);
                    let c = u8::from((self.p & FLAG_C) != 0);
                    self.set_flag(FLAG_C, (v & 0x80) != 0);
                    let r = self.set_zn8((v << 1) | c);
                    self.write(a, r);
                }
                0x66 | 0x6E => {
                    let a = if op == 0x66 {
                        self.dp_addr()
                    } else {
                        self.fetch16()
                    };
                    let v = self.read(a);
                    let c = if (self.p & FLAG_C) != 0 { 0x80 } else { 0 };
                    self.set_flag(FLAG_C, (v & 1) != 0);
                    let r = self.set_zn8((v >> 1) | c);
                    self.write(a, r);
                }

                // Jumps / Calls / Branches / Flags
                0x4C => {
                    let dst = self.fetch16();
                    if dst == start_pc {
                        self.pc = start_pc;
                        return StopReason::HaltLoop(start_pc);
                    }
                    self.pc = dst;
                }
                0x20 => {
                    let dst = self.fetch16();
                    self.push16(self.pc.wrapping_sub(1));
                    self.pc = dst;
                }
                0x60 => self.pc = self.pop16().wrapping_add(1),
                0x40 => {
                    self.p = self.pop8();
                    self.pc = self.pop16();
                    if !self.emul {
                        self.pbr = self.pop8();
                    }
                }
                0x80 => self.branch(true), // BRA
                0x10 => self.branch((self.p & FLAG_N) == 0),
                0x30 => self.branch((self.p & FLAG_N) != 0),
                0x50 => self.branch((self.p & FLAG_V) == 0),
                0x70 => self.branch((self.p & FLAG_V) != 0),
                0x90 => self.branch((self.p & FLAG_C) == 0),
                0xB0 => self.branch((self.p & FLAG_C) != 0),
                0xD0 => self.branch((self.p & FLAG_Z) == 0),
                0xF0 => self.branch((self.p & FLAG_Z) != 0),
                0x18 => self.set_flag(FLAG_C, false),
                0x38 => self.set_flag(FLAG_C, true),
                0x58 => self.set_flag(FLAG_I, false),
                0x78 => self.set_flag(FLAG_I, true),
                0xB8 => self.set_flag(FLAG_V, false),
                0xD8 => self.set_flag(FLAG_D, false),
                0xF8 => self.set_flag(FLAG_D, true),
                0xEA => {} // NOP
                other => panic!("unsupported 65816 opcode 0x{other:02X} at 0x{start_pc:04X}"),
            }
        }
        StopReason::CycleLimit
    }
}
