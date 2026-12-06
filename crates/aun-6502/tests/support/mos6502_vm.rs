//! Lightweight built-in MOS 6502 / Ricoh RP2A03 (Famicom / NES) VM for compiler E2E tests.
//!
//! Mirrors `crates/aun-z80/tests/support/z80_vm.rs` and `crates/aun-mcs51/tests/support/mcs51_vm.rs`.
#![allow(dead_code)]

use aun_ir::Mos6502Variant;
use aun_link::{SectionKind, read_exec_elf};

const FLAG_C: u8 = 0x01;
const FLAG_Z: u8 = 0x02;
const FLAG_I: u8 = 0x04;
const FLAG_D: u8 = 0x08;
const FLAG_B: u8 = 0x10;
const FLAG_U: u8 = 0x20;
const FLAG_V: u8 = 0x40;
const FLAG_N: u8 = 0x80;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StopReason {
    HaltLoop(u16),
    CycleLimit,
}

pub struct Mos6502Vm {
    pub variant: Mos6502Variant,
    pub a: u8,
    pub x: u8,
    pub y: u8,
    pub sp: u8,
    pub p: u8,
    pub pc: u16,
    pub ram: [u8; 2048],
    pub pce_ram: [u8; 8192],
    pub mpr: [u8; 8],
    pub high_speed: bool,
    pub prg_rom: Vec<u8>,
    pub chr_rom: Vec<u8>,
    pub mapper: u16,
    pub active_prg_bank: usize,
    pub oam: [u8; 256],
    pub ppu_writes: Vec<(u16, u8)>,
    pub pce_io_writes: Vec<(u16, u8)>,
    pub cycles: u64,
}

impl Mos6502Vm {
    pub fn new(variant: Mos6502Variant) -> Self {
        Self {
            variant,
            a: 0,
            x: 0,
            y: 0,
            sp: 0xFD,
            p: FLAG_I | FLAG_U,
            pc: 0,
            ram: [0; 2048],
            pce_ram: [0; 8192],
            mpr: [0xFF, 0xF8, 0, 0, 0, 0, 0, 0x00],
            high_speed: false,
            prg_rom: vec![0xFF; 32768],
            chr_rom: Vec::new(),
            mapper: 0,
            active_prg_bank: 0,
            oam: [0; 256],
            ppu_writes: Vec::new(),
            pce_io_writes: Vec::new(),
            cycles: 0,
        }
    }

    /// Loads a linked ELF32 executable emitted by `aun-link` into 32KB PRG-ROM (`$8000..=$FFFF`).
    pub fn load_elf(&mut self, elf_bytes: &[u8]) -> Result<(), String> {
        let img = read_exec_elf(elf_bytes)?;
        self.prg_rom = vec![0xFF; 32768];
        self.mapper = 0;
        for sec in &img.sections {
            if sec.kind == SectionKind::ProgBits && !sec.data.is_empty() {
                if sec.space.as_deref() == Some("ChrRom") || sec.name == ".chr" {
                    self.chr_rom = sec.data.clone();
                } else if sec.lma >= 0x8000 {
                    let off = (sec.lma - 0x8000) as usize;
                    if off + sec.data.len() > self.prg_rom.len() {
                        return Err(format!("PRG section `{}` exceeds 32KB", sec.name));
                    }
                    self.prg_rom[off..off + sec.data.len()].copy_from_slice(&sec.data);
                }
            }
        }
        self.reset();
        Ok(())
    }

    /// Loads an iNES / NES 2.0 `.nes` ROM image (supports Mapper 0 NROM and Mapper 2 UxROM).
    pub fn load_nes(&mut self, nes: &[u8]) -> Result<(), String> {
        if nes.len() < 16 || &nes[0..4] != b"NES\x1A" {
            return Err("invalid iNES header".to_string());
        }
        let prg_banks = nes[4] as usize;
        let chr_banks = nes[5] as usize;
        let mapper = ((nes[7] & 0xF0) as u16) | ((nes[6] >> 4) as u16);
        let prg_size = prg_banks * 16384;
        let chr_size = chr_banks * 8192;
        if nes.len() < 16 + prg_size + chr_size {
            return Err("truncated .nes ROM".to_string());
        }
        self.mapper = mapper;
        self.prg_rom = nes[16..16 + prg_size].to_vec();
        self.chr_rom = nes[16 + prg_size..16 + prg_size + chr_size].to_vec();
        self.active_prg_bank = 0;
        self.reset();
        Ok(())
    }

    /// Loads a headerless PC Engine HuCard `.pce` ROM image (bank 0 mapped at MPR7 `$E000..=$FFFF` on reset).
    pub fn load_pce(&mut self, rom: &[u8]) -> Result<(), String> {
        if rom.len() < 8192 || !rom.len().is_multiple_of(8192) {
            return Err(format!("invalid .pce ROM size ({} bytes)", rom.len()));
        }
        self.prg_rom = rom.to_vec();
        self.mpr = [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00];
        self.high_speed = false;
        self.reset();
        Ok(())
    }

    pub fn reset(&mut self) {
        self.sp = 0xFD;
        self.p = FLAG_I | FLAG_U;
        let vec_addr = if self.variant == Mos6502Variant::HuC6280 {
            0xFFFE
        } else {
            0xFFFC
        };
        let lo = self.read(vec_addr) as u16;
        let hi = self.read(vec_addr + 1) as u16;
        self.pc = (hi << 8) | lo;
    }

    fn zp_base(&self) -> u16 {
        if self.variant == Mos6502Variant::HuC6280 {
            0x2000
        } else {
            0x0000
        }
    }

    pub fn trigger_nmi(&mut self) {
        self.push_u16(self.pc);
        self.push8((self.p & !FLAG_B) | FLAG_U);
        self.p |= FLAG_I;
        let lo = self.read(0xFFFA) as u16;
        let hi = self.read(0xFFFB) as u16;
        self.pc = (hi << 8) | lo;
    }

    pub fn trigger_irq(&mut self) {
        if (self.p & FLAG_I) != 0 {
            return;
        }
        self.push_u16(self.pc);
        self.push8((self.p & !FLAG_B) | FLAG_U);
        self.p |= FLAG_I;
        let lo = self.read(0xFFFE) as u16;
        let hi = self.read(0xFFFF) as u16;
        self.pc = (hi << 8) | lo;
    }

    pub fn read(&self, addr: u16) -> u8 {
        if self.variant == Mos6502Variant::HuC6280 {
            let bank = self.mpr[(addr >> 13) as usize];
            let off = (addr & 0x1FFF) as usize;
            return match bank {
                0xF8 => self.pce_ram[off],
                0xFF => {
                    // VDC status ($0000): report VBlank bit 5 set for polling.
                    if (off & 0x1FFF) == 0x0000 { 0x20 } else { 0 }
                }
                b => {
                    let phys = (b as usize) * 8192 + off;
                    self.prg_rom[phys % self.prg_rom.len()]
                }
            };
        }
        match addr {
            0x0000..=0x1FFF => self.ram[(addr & 0x07FF) as usize],
            0x2000..=0x3FFF => 0x80, // PPUSTATUS VBlank bit set for simple polling
            0x8000..=0xFFFF => {
                if self.mapper == 2 && self.prg_rom.len() >= 32768 {
                    let bank_count = self.prg_rom.len() / 16384;
                    if addr < 0xC000 {
                        let bank = self.active_prg_bank % bank_count;
                        self.prg_rom[bank * 16384 + (addr - 0x8000) as usize]
                    } else {
                        let last = bank_count - 1;
                        self.prg_rom[last * 16384 + (addr - 0xC000) as usize]
                    }
                } else if self.prg_rom.len() == 16384 {
                    self.prg_rom[((addr - 0x8000) & 0x3FFF) as usize]
                } else {
                    self.prg_rom[(addr - 0x8000) as usize % self.prg_rom.len()]
                }
            }
            _ => 0,
        }
    }

    pub fn write(&mut self, addr: u16, val: u8) {
        if self.variant == Mos6502Variant::HuC6280 {
            let bank = self.mpr[(addr >> 13) as usize];
            let off = (addr & 0x1FFF) as usize;
            match bank {
                0xF8 => self.pce_ram[off] = val,
                0xFF => self.pce_io_writes.push((off as u16, val)),
                _ => {}
            }
            return;
        }
        match addr {
            0x0000..=0x1FFF => self.ram[(addr & 0x07FF) as usize] = val,
            0x2000..=0x3FFF => {
                let reg = 0x2000 + (addr & 0x0007);
                self.ppu_writes.push((reg, val));
            }
            0x4014 => {
                // OAM DMA: copy 256 bytes from page `val`.
                let base = (val as u16) << 8;
                for i in 0..256u16 {
                    self.oam[i as usize] = self.read(base.wrapping_add(i));
                }
            }
            0x8000..=0xFFFF => {
                if self.mapper == 2 {
                    self.active_prg_bank = val as usize;
                }
            }
            _ => {}
        }
    }

    fn read16(&self, addr: u16) -> u16 {
        let lo = self.read(addr) as u16;
        let hi = self.read(addr.wrapping_add(1)) as u16;
        (hi << 8) | lo
    }

    fn read16_zp(&self, zp: u8) -> u16 {
        let base = self.zp_base();
        let lo = self.read(base + zp as u16) as u16;
        let hi = self.read(base + zp.wrapping_add(1) as u16) as u16;
        (hi << 8) | lo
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
        if self.variant == Mos6502Variant::HuC6280 {
            self.write(0x2100 + self.sp as u16, v);
        } else {
            self.ram[0x0100 + self.sp as usize] = v;
        }
        self.sp = self.sp.wrapping_sub(1);
    }

    fn pop8(&mut self) -> u8 {
        self.sp = self.sp.wrapping_add(1);
        if self.variant == Mos6502Variant::HuC6280 {
            self.read(0x2100 + self.sp as u16)
        } else {
            self.ram[0x0100 + self.sp as usize]
        }
    }

    fn push_u16(&mut self, v: u16) {
        self.push8((v >> 8) as u8);
        self.push8((v & 0xFF) as u8);
    }

    fn pop_u16(&mut self) -> u16 {
        let lo = self.pop8() as u16;
        let hi = self.pop8() as u16;
        (hi << 8) | lo
    }

    fn set_zn(&mut self, v: u8) -> u8 {
        self.p = (self.p & !(FLAG_Z | FLAG_N)) | if v == 0 { FLAG_Z } else { 0 } | (v & FLAG_N);
        v
    }

    fn set_flag(&mut self, flag: u8, cond: bool) {
        if cond {
            self.p |= flag;
        } else {
            self.p &= !flag;
        }
    }

    fn adc(&mut self, rhs: u8) {
        let c = u16::from((self.p & FLAG_C) != 0);
        if self.variant == Mos6502Variant::Nmos6502 && (self.p & FLAG_D) != 0 {
            let mut lo = (self.a & 0x0F) as u16 + (rhs & 0x0F) as u16 + c;
            if lo > 9 {
                lo += 6;
            }
            let mut hi = ((self.a >> 4) as u16) + ((rhs >> 4) as u16) + u16::from(lo > 0x0F);
            if hi > 9 {
                hi += 6;
            }
            let res = (((hi & 0x0F) << 4) | (lo & 0x0F)) as u8;
            self.set_flag(FLAG_C, hi > 0x0F);
            self.a = self.set_zn(res);
            return;
        }
        let sum = (self.a as u16) + (rhs as u16) + c;
        let res = sum as u8;
        let ov = (((self.a ^ rhs) & 0x80) == 0) && (((self.a ^ res) & 0x80) != 0);
        self.set_flag(FLAG_C, sum > 0xFF);
        self.set_flag(FLAG_V, ov);
        self.a = self.set_zn(res);
    }

    fn sbc(&mut self, rhs: u8) {
        if self.variant == Mos6502Variant::Nmos6502 && (self.p & FLAG_D) != 0 {
            let borrow = i16::from((self.p & FLAG_C) == 0);
            let mut lo = (self.a & 0x0F) as i16 - (rhs & 0x0F) as i16 - borrow;
            let mut hi_borrow = 0i16;
            if lo < 0 {
                lo = (lo - 6) & 0x0F;
                hi_borrow = 1;
            }
            let mut hi = (self.a >> 4) as i16 - (rhs >> 4) as i16 - hi_borrow;
            let underflow = hi < 0;
            if underflow {
                hi = (hi - 6) & 0x0F;
            }
            let res = ((hi as u8) << 4) | (lo as u8);
            self.set_flag(FLAG_C, !underflow);
            self.a = self.set_zn(res);
            return;
        }
        self.adc(!rhs);
    }

    fn cmp(&mut self, lhs: u8, rhs: u8) {
        self.set_flag(FLAG_C, lhs >= rhs);
        self.set_zn(lhs.wrapping_sub(rhs));
    }

    fn branch(&mut self, cond: bool) {
        let disp = self.fetch8() as i8;
        if cond {
            self.pc = self.pc.wrapping_add(disp as i16 as u16);
        }
    }

    fn addr_zp(&mut self) -> u16 {
        self.zp_base() + self.fetch8() as u16
    }
    fn addr_zpx(&mut self) -> u16 {
        self.zp_base() + self.fetch8().wrapping_add(self.x) as u16
    }
    fn addr_zpy(&mut self) -> u16 {
        self.zp_base() + self.fetch8().wrapping_add(self.y) as u16
    }
    fn addr_abs(&mut self) -> u16 {
        self.fetch16()
    }
    fn addr_absx(&mut self) -> u16 {
        self.fetch16().wrapping_add(self.x as u16)
    }
    fn addr_absy(&mut self) -> u16 {
        self.fetch16().wrapping_add(self.y as u16)
    }
    fn addr_indx(&mut self) -> u16 {
        let zp = self.fetch8().wrapping_add(self.x);
        self.read16_zp(zp)
    }
    fn addr_indy(&mut self) -> u16 {
        let zp = self.fetch8();
        self.read16_zp(zp).wrapping_add(self.y as u16)
    }

    pub fn run(&mut self, max_cycles: u64) -> StopReason {
        let target_cycles = self.cycles.saturating_add(max_cycles);
        while self.cycles < target_cycles {
            let start_pc = self.pc;
            let op = self.fetch8();
            self.cycles += 2;
            match op {
                // LDA
                0xA9 => {
                    let v = self.fetch8();
                    self.a = self.set_zn(v);
                }
                0xA5 => {
                    let a = self.addr_zp();
                    let v = self.read(a);
                    self.a = self.set_zn(v);
                }
                0xB5 => {
                    let a = self.addr_zpx();
                    let v = self.read(a);
                    self.a = self.set_zn(v);
                }
                0xAD => {
                    let a = self.addr_abs();
                    let v = self.read(a);
                    self.a = self.set_zn(v);
                }
                0xBD => {
                    let a = self.addr_absx();
                    let v = self.read(a);
                    self.a = self.set_zn(v);
                }
                0xB9 => {
                    let a = self.addr_absy();
                    let v = self.read(a);
                    self.a = self.set_zn(v);
                }
                0xA1 => {
                    let a = self.addr_indx();
                    let v = self.read(a);
                    self.a = self.set_zn(v);
                }
                0xB1 => {
                    let a = self.addr_indy();
                    let v = self.read(a);
                    self.a = self.set_zn(v);
                }

                // LDX
                0xA2 => {
                    let v = self.fetch8();
                    self.x = self.set_zn(v);
                }
                0xA6 => {
                    let a = self.addr_zp();
                    let v = self.read(a);
                    self.x = self.set_zn(v);
                }
                0xB6 => {
                    let a = self.addr_zpy();
                    let v = self.read(a);
                    self.x = self.set_zn(v);
                }
                0xAE => {
                    let a = self.addr_abs();
                    let v = self.read(a);
                    self.x = self.set_zn(v);
                }
                0xBE => {
                    let a = self.addr_absy();
                    let v = self.read(a);
                    self.x = self.set_zn(v);
                }

                // LDY
                0xA0 => {
                    let v = self.fetch8();
                    self.y = self.set_zn(v);
                }
                0xA4 => {
                    let a = self.addr_zp();
                    let v = self.read(a);
                    self.y = self.set_zn(v);
                }
                0xB4 => {
                    let a = self.addr_zpx();
                    let v = self.read(a);
                    self.y = self.set_zn(v);
                }
                0xAC => {
                    let a = self.addr_abs();
                    let v = self.read(a);
                    self.y = self.set_zn(v);
                }
                0xBC => {
                    let a = self.addr_absx();
                    let v = self.read(a);
                    self.y = self.set_zn(v);
                }

                // STA / STX / STY
                0x85 => {
                    let a = self.addr_zp();
                    self.write(a, self.a);
                }
                0x95 => {
                    let a = self.addr_zpx();
                    self.write(a, self.a);
                }
                0x8D => {
                    let a = self.addr_abs();
                    self.write(a, self.a);
                }
                0x9D => {
                    let a = self.addr_absx();
                    self.write(a, self.a);
                }
                0x99 => {
                    let a = self.addr_absy();
                    self.write(a, self.a);
                }
                0x81 => {
                    let a = self.addr_indx();
                    self.write(a, self.a);
                }
                0x91 => {
                    let a = self.addr_indy();
                    self.write(a, self.a);
                }
                0x86 => {
                    let a = self.addr_zp();
                    self.write(a, self.x);
                }
                0x96 => {
                    let a = self.addr_zpy();
                    self.write(a, self.x);
                }
                0x8E => {
                    let a = self.addr_abs();
                    self.write(a, self.x);
                }
                0x84 => {
                    let a = self.addr_zp();
                    self.write(a, self.y);
                }
                0x94 => {
                    let a = self.addr_zpx();
                    self.write(a, self.y);
                }
                0x8C => {
                    let a = self.addr_abs();
                    self.write(a, self.y);
                }

                // Transfers & Stack
                0xAA => self.x = self.set_zn(self.a),
                0xA8 => self.y = self.set_zn(self.a),
                0x8A => self.a = self.set_zn(self.x),
                0x98 => self.a = self.set_zn(self.y),
                0xBA => self.x = self.set_zn(self.sp),
                0x9A => self.sp = self.x,
                0x48 => self.push8(self.a),
                0x08 => self.push8(self.p | FLAG_B | FLAG_U),
                0x68 => {
                    let v = self.pop8();
                    self.a = self.set_zn(v);
                }
                0x28 => self.p = (self.pop8() & !FLAG_B) | FLAG_U,

                // AND
                0x29 => {
                    let v = self.fetch8();
                    self.a = self.set_zn(self.a & v);
                }
                0x25 => {
                    let a = self.addr_zp();
                    let v = self.read(a);
                    self.a = self.set_zn(self.a & v);
                }
                0x35 => {
                    let a = self.addr_zpx();
                    let v = self.read(a);
                    self.a = self.set_zn(self.a & v);
                }
                0x2D => {
                    let a = self.addr_abs();
                    let v = self.read(a);
                    self.a = self.set_zn(self.a & v);
                }
                0x3D => {
                    let a = self.addr_absx();
                    let v = self.read(a);
                    self.a = self.set_zn(self.a & v);
                }
                0x39 => {
                    let a = self.addr_absy();
                    let v = self.read(a);
                    self.a = self.set_zn(self.a & v);
                }
                0x21 => {
                    let a = self.addr_indx();
                    let v = self.read(a);
                    self.a = self.set_zn(self.a & v);
                }
                0x31 => {
                    let a = self.addr_indy();
                    let v = self.read(a);
                    self.a = self.set_zn(self.a & v);
                }

                // EOR
                0x49 => {
                    let v = self.fetch8();
                    self.a = self.set_zn(self.a ^ v);
                }
                0x45 => {
                    let a = self.addr_zp();
                    let v = self.read(a);
                    self.a = self.set_zn(self.a ^ v);
                }
                0x55 => {
                    let a = self.addr_zpx();
                    let v = self.read(a);
                    self.a = self.set_zn(self.a ^ v);
                }
                0x4D => {
                    let a = self.addr_abs();
                    let v = self.read(a);
                    self.a = self.set_zn(self.a ^ v);
                }
                0x5D => {
                    let a = self.addr_absx();
                    let v = self.read(a);
                    self.a = self.set_zn(self.a ^ v);
                }
                0x59 => {
                    let a = self.addr_absy();
                    let v = self.read(a);
                    self.a = self.set_zn(self.a ^ v);
                }
                0x41 => {
                    let a = self.addr_indx();
                    let v = self.read(a);
                    self.a = self.set_zn(self.a ^ v);
                }
                0x51 => {
                    let a = self.addr_indy();
                    let v = self.read(a);
                    self.a = self.set_zn(self.a ^ v);
                }

                // ORA
                0x09 => {
                    let v = self.fetch8();
                    self.a = self.set_zn(self.a | v);
                }
                0x05 => {
                    let a = self.addr_zp();
                    let v = self.read(a);
                    self.a = self.set_zn(self.a | v);
                }
                0x15 => {
                    let a = self.addr_zpx();
                    let v = self.read(a);
                    self.a = self.set_zn(self.a | v);
                }
                0x0D => {
                    let a = self.addr_abs();
                    let v = self.read(a);
                    self.a = self.set_zn(self.a | v);
                }
                0x1D => {
                    let a = self.addr_absx();
                    let v = self.read(a);
                    self.a = self.set_zn(self.a | v);
                }
                0x19 => {
                    let a = self.addr_absy();
                    let v = self.read(a);
                    self.a = self.set_zn(self.a | v);
                }
                0x01 => {
                    let a = self.addr_indx();
                    let v = self.read(a);
                    self.a = self.set_zn(self.a | v);
                }
                0x11 => {
                    let a = self.addr_indy();
                    let v = self.read(a);
                    self.a = self.set_zn(self.a | v);
                }

                // BIT
                0x24 | 0x2C => {
                    let a = if op == 0x24 {
                        self.addr_zp()
                    } else {
                        self.addr_abs()
                    };
                    let v = self.read(a);
                    self.set_flag(FLAG_Z, (self.a & v) == 0);
                    self.set_flag(FLAG_N, (v & 0x80) != 0);
                    self.set_flag(FLAG_V, (v & 0x40) != 0);
                }

                // ADC
                0x69 => {
                    let v = self.fetch8();
                    self.adc(v);
                }
                0x65 => {
                    let a = self.addr_zp();
                    let v = self.read(a);
                    self.adc(v);
                }
                0x75 => {
                    let a = self.addr_zpx();
                    let v = self.read(a);
                    self.adc(v);
                }
                0x6D => {
                    let a = self.addr_abs();
                    let v = self.read(a);
                    self.adc(v);
                }
                0x7D => {
                    let a = self.addr_absx();
                    let v = self.read(a);
                    self.adc(v);
                }
                0x79 => {
                    let a = self.addr_absy();
                    let v = self.read(a);
                    self.adc(v);
                }
                0x61 => {
                    let a = self.addr_indx();
                    let v = self.read(a);
                    self.adc(v);
                }
                0x71 => {
                    let a = self.addr_indy();
                    let v = self.read(a);
                    self.adc(v);
                }

                // SBC
                0xE9 => {
                    let v = self.fetch8();
                    self.sbc(v);
                }
                0xE5 => {
                    let a = self.addr_zp();
                    let v = self.read(a);
                    self.sbc(v);
                }
                0xF5 => {
                    let a = self.addr_zpx();
                    let v = self.read(a);
                    self.sbc(v);
                }
                0xED => {
                    let a = self.addr_abs();
                    let v = self.read(a);
                    self.sbc(v);
                }
                0xFD => {
                    let a = self.addr_absx();
                    let v = self.read(a);
                    self.sbc(v);
                }
                0xF9 => {
                    let a = self.addr_absy();
                    let v = self.read(a);
                    self.sbc(v);
                }
                0xE1 => {
                    let a = self.addr_indx();
                    let v = self.read(a);
                    self.sbc(v);
                }
                0xF1 => {
                    let a = self.addr_indy();
                    let v = self.read(a);
                    self.sbc(v);
                }

                // CMP / CPX / CPY
                0xC9 => {
                    let v = self.fetch8();
                    self.cmp(self.a, v);
                }
                0xC5 => {
                    let a = self.addr_zp();
                    let v = self.read(a);
                    self.cmp(self.a, v);
                }
                0xD5 => {
                    let a = self.addr_zpx();
                    let v = self.read(a);
                    self.cmp(self.a, v);
                }
                0xCD => {
                    let a = self.addr_abs();
                    let v = self.read(a);
                    self.cmp(self.a, v);
                }
                0xDD => {
                    let a = self.addr_absx();
                    let v = self.read(a);
                    self.cmp(self.a, v);
                }
                0xD9 => {
                    let a = self.addr_absy();
                    let v = self.read(a);
                    self.cmp(self.a, v);
                }
                0xC1 => {
                    let a = self.addr_indx();
                    let v = self.read(a);
                    self.cmp(self.a, v);
                }
                0xD1 => {
                    let a = self.addr_indy();
                    let v = self.read(a);
                    self.cmp(self.a, v);
                }
                0xE0 => {
                    let v = self.fetch8();
                    self.cmp(self.x, v);
                }
                0xE4 => {
                    let a = self.addr_zp();
                    let v = self.read(a);
                    self.cmp(self.x, v);
                }
                0xEC => {
                    let a = self.addr_abs();
                    let v = self.read(a);
                    self.cmp(self.x, v);
                }
                0xC0 => {
                    let v = self.fetch8();
                    self.cmp(self.y, v);
                }
                0xC4 => {
                    let a = self.addr_zp();
                    let v = self.read(a);
                    self.cmp(self.y, v);
                }
                0xCC => {
                    let a = self.addr_abs();
                    let v = self.read(a);
                    self.cmp(self.y, v);
                }

                // INC / DEC / INX / INY / DEX / DEY
                0xE6 | 0xF6 | 0xEE | 0xFE => {
                    let a = match op {
                        0xE6 => self.addr_zp(),
                        0xF6 => self.addr_zpx(),
                        0xEE => self.addr_abs(),
                        _ => self.addr_absx(),
                    };
                    let v = self.read(a).wrapping_add(1);
                    self.write(a, v);
                    self.set_zn(v);
                }
                0xC6 | 0xD6 | 0xCE | 0xDE => {
                    let a = match op {
                        0xC6 => self.addr_zp(),
                        0xD6 => self.addr_zpx(),
                        0xCE => self.addr_abs(),
                        _ => self.addr_absx(),
                    };
                    let v = self.read(a).wrapping_sub(1);
                    self.write(a, v);
                    self.set_zn(v);
                }
                0xE8 => self.x = self.set_zn(self.x.wrapping_add(1)),
                0xC8 => self.y = self.set_zn(self.y.wrapping_add(1)),
                0xCA => self.x = self.set_zn(self.x.wrapping_sub(1)),
                0x88 => self.y = self.set_zn(self.y.wrapping_sub(1)),

                // ASL / LSR / ROL / ROR
                0x0A => {
                    self.set_flag(FLAG_C, (self.a & 0x80) != 0);
                    self.a = self.set_zn(self.a << 1);
                }
                0x06 | 0x16 | 0x0E | 0x1E => {
                    let a = match op {
                        0x06 => self.addr_zp(),
                        0x16 => self.addr_zpx(),
                        0x0E => self.addr_abs(),
                        _ => self.addr_absx(),
                    };
                    let v = self.read(a);
                    self.set_flag(FLAG_C, (v & 0x80) != 0);
                    let r = self.set_zn(v << 1);
                    self.write(a, r);
                }
                0x4A => {
                    self.set_flag(FLAG_C, (self.a & 1) != 0);
                    self.a = self.set_zn(self.a >> 1);
                }
                0x46 | 0x56 | 0x4E | 0x5E => {
                    let a = match op {
                        0x46 => self.addr_zp(),
                        0x56 => self.addr_zpx(),
                        0x4E => self.addr_abs(),
                        _ => self.addr_absx(),
                    };
                    let v = self.read(a);
                    self.set_flag(FLAG_C, (v & 1) != 0);
                    let r = self.set_zn(v >> 1);
                    self.write(a, r);
                }
                0x2A => {
                    let c = u8::from((self.p & FLAG_C) != 0);
                    self.set_flag(FLAG_C, (self.a & 0x80) != 0);
                    self.a = self.set_zn((self.a << 1) | c);
                }
                0x26 | 0x36 | 0x2E | 0x3E => {
                    let a = match op {
                        0x26 => self.addr_zp(),
                        0x36 => self.addr_zpx(),
                        0x2E => self.addr_abs(),
                        _ => self.addr_absx(),
                    };
                    let v = self.read(a);
                    let c = u8::from((self.p & FLAG_C) != 0);
                    self.set_flag(FLAG_C, (v & 0x80) != 0);
                    let r = self.set_zn((v << 1) | c);
                    self.write(a, r);
                }
                0x6A => {
                    let c = if (self.p & FLAG_C) != 0 { 0x80 } else { 0 };
                    self.set_flag(FLAG_C, (self.a & 1) != 0);
                    self.a = self.set_zn((self.a >> 1) | c);
                }
                0x66 | 0x76 | 0x6E | 0x7E => {
                    let a = match op {
                        0x66 => self.addr_zp(),
                        0x76 => self.addr_zpx(),
                        0x6E => self.addr_abs(),
                        _ => self.addr_absx(),
                    };
                    let v = self.read(a);
                    let c = if (self.p & FLAG_C) != 0 { 0x80 } else { 0 };
                    self.set_flag(FLAG_C, (v & 1) != 0);
                    let r = self.set_zn((v >> 1) | c);
                    self.write(a, r);
                }

                // Jumps / Calls / Returns
                0x4C => {
                    let dst = self.fetch16();
                    if dst == start_pc {
                        self.pc = start_pc;
                        return StopReason::HaltLoop(start_pc);
                    }
                    self.pc = dst;
                }
                0x6C => {
                    let ptr = self.fetch16();
                    // Replicate classic NMOS 6502 page-boundary indirect jump wrap.
                    let lo = self.read(ptr) as u16;
                    let hi_addr = (ptr & 0xFF00) | ((ptr + 1) & 0x00FF);
                    let hi = self.read(hi_addr) as u16;
                    self.pc = (hi << 8) | lo;
                }
                0x20 => {
                    let dst = self.fetch16();
                    self.push_u16(self.pc.wrapping_sub(1));
                    self.pc = dst;
                }
                0x60 => self.pc = self.pop_u16().wrapping_add(1),
                0x40 => {
                    self.p = (self.pop8() & !FLAG_B) | FLAG_U;
                    self.pc = self.pop_u16();
                }
                0x00 => {
                    self.pc = self.pc.wrapping_add(1);
                    self.push_u16(self.pc);
                    self.push8(self.p | FLAG_B | FLAG_U);
                    self.p |= FLAG_I;
                    self.pc = self.read16(0xFFFE);
                }
                0xEA => {} // NOP

                // Branches
                0x10 => self.branch((self.p & FLAG_N) == 0),
                0x30 => self.branch((self.p & FLAG_N) != 0),
                0x50 => self.branch((self.p & FLAG_V) == 0),
                0x70 => self.branch((self.p & FLAG_V) != 0),
                0x90 => self.branch((self.p & FLAG_C) == 0),
                0xB0 => self.branch((self.p & FLAG_C) != 0),
                0xD0 => self.branch((self.p & FLAG_Z) == 0),
                0xF0 => self.branch((self.p & FLAG_Z) != 0),

                // Flags
                0x18 => self.set_flag(FLAG_C, false),
                0x38 => self.set_flag(FLAG_C, true),
                0x58 => self.set_flag(FLAG_I, false),
                0x78 => self.set_flag(FLAG_I, true),
                0xB8 => self.set_flag(FLAG_V, false),
                0xD8 => self.set_flag(FLAG_D, false),
                0xF8 => self.set_flag(FLAG_D, true),

                // 65C02 / HuC6280 extensions
                0x80 => self.branch(true),  // BRA
                0xDA => self.push8(self.x), // PHX
                0x5A => self.push8(self.y), // PHY
                0xFA => {
                    let v = self.pop8();
                    self.x = self.set_zn(v);
                }
                0x7A => {
                    let v = self.pop8();
                    self.y = self.set_zn(v);
                }
                0x1A => self.a = self.set_zn(self.a.wrapping_add(1)), // INC A
                0x3A => self.a = self.set_zn(self.a.wrapping_sub(1)), // DEC A
                0x64 => {
                    let a = self.addr_zp();
                    self.write(a, 0);
                }
                0x74 => {
                    let a = self.addr_zpx();
                    self.write(a, 0);
                }
                0x9C => {
                    let a = self.addr_abs();
                    self.write(a, 0);
                }
                0x9E => {
                    let a = self.addr_absx();
                    self.write(a, 0);
                }
                0x54 => self.high_speed = false, // CSL
                0xD4 => self.high_speed = true,  // CSH
                0x53 => {
                    // TAM #mask
                    let mask = self.fetch8();
                    for i in 0..8 {
                        if (mask & (1 << i)) != 0 {
                            self.mpr[i] = self.a;
                        }
                    }
                }
                0x43 => {
                    // TMA #mask
                    let mask = self.fetch8();
                    for i in 0..8 {
                        if (mask & (1 << i)) != 0 {
                            self.a = self.mpr[i];
                        }
                    }
                }
                0x03 => {
                    // ST0 #imm -> VDC reg select ($0000 in I/O bank)
                    let v = self.fetch8();
                    self.pce_io_writes.push((0x0000, v));
                }
                0x13 => {
                    // ST1 #imm -> VDC data lo ($0002 in I/O bank)
                    let v = self.fetch8();
                    self.pce_io_writes.push((0x0002, v));
                }
                0x23 => {
                    // ST2 #imm -> VDC data hi ($0003 in I/O bank)
                    let v = self.fetch8();
                    self.pce_io_writes.push((0x0003, v));
                }
                0x62 => self.a = 0,                               // CLA
                0x82 => self.x = 0,                               // CLX
                0xC2 => self.y = 0,                               // CLY
                0x02 => std::mem::swap(&mut self.x, &mut self.y), // SXY
                0x22 => std::mem::swap(&mut self.a, &mut self.x), // SAX
                0x42 => std::mem::swap(&mut self.a, &mut self.y), // SAY
                0x73 | 0xC3 | 0xD3 | 0xE3 | 0xF3 => {
                    // HuC6280 block transfers: TII / TDD / TIN / TIA / TAI
                    let mut src = self.fetch16();
                    let mut dst = self.fetch16();
                    let raw_len = self.fetch16();
                    let count: u32 = if raw_len == 0 { 65536 } else { raw_len as u32 };
                    let mut alt = 0u16;
                    for _ in 0..count {
                        let b = self.read(src);
                        self.write(dst, b);
                        match op {
                            0x73 => {
                                src = src.wrapping_add(1);
                                dst = dst.wrapping_add(1);
                            }
                            0xC3 => {
                                src = src.wrapping_sub(1);
                                dst = dst.wrapping_sub(1);
                            }
                            0xD3 => src = src.wrapping_add(1),
                            0xE3 => {
                                src = src.wrapping_add(1);
                                dst = if alt == 0 {
                                    dst.wrapping_add(1)
                                } else {
                                    dst.wrapping_sub(1)
                                };
                                alt ^= 1;
                            }
                            _ => {
                                src = if alt == 0 {
                                    src.wrapping_add(1)
                                } else {
                                    src.wrapping_sub(1)
                                };
                                dst = dst.wrapping_add(1);
                                alt ^= 1;
                            }
                        }
                    }
                }

                other => panic!("unsupported 6502 opcode 0x{other:02X} at 0x{start_pc:04X}"),
            }
        }
        StopReason::CycleLimit
    }
}
