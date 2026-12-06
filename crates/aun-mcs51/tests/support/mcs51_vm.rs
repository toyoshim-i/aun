//! Lightweight built-in MCS-51 / WCH CH559 (E8051) VM for compiler E2E tests.
//!
//! Mirrors `crates/aun-z80/tests/support/z80_vm.rs` so `aun-mcs51` E2E tests can run
//! fast and self-contained without requiring an external simulator binary.
#![allow(dead_code)]

use aun_link::{SectionKind, read_exec_elf};

const SFR_SP: u8 = 0x81;
const SFR_DPL: u8 = 0x82;
const SFR_DPH: u8 = 0x83;
const SFR_XBUS_AUX: u8 = 0xA2;
const SFR_IE: u8 = 0xA8;
const SFR_PSW: u8 = 0xD0;
const SFR_ACC: u8 = 0xE0;
const SFR_B: u8 = 0xF0;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StopReason {
    HaltLoop(u16),
    CycleLimit,
}

pub struct Mcs51Vm {
    pub pc: u16,
    pub code: Vec<u8>,
    pub iram: [u8; 256],
    pub xram: Vec<u8>,
    pub sfr: [u8; 128],
    pub dptr0: u16,
    pub dptr1: u16,
    pub cycles: u64,
    pub in_isr: bool,
}

impl Default for Mcs51Vm {
    fn default() -> Self {
        Self::new()
    }
}

impl Mcs51Vm {
    pub fn new() -> Self {
        let mut vm = Self {
            pc: 0,
            code: vec![0xFF; 65536],
            iram: [0; 256],
            xram: vec![0; 65536],
            sfr: [0; 128],
            dptr0: 0,
            dptr1: 0,
            cycles: 0,
            in_isr: false,
        };
        vm.write_sfr(SFR_SP, 0x07);
        vm.write_sfr(0x80, 0xFF); // P0
        vm.write_sfr(0x90, 0xFF); // P1
        vm.write_sfr(0xA0, 0xFF); // P2
        vm.write_sfr(0xB0, 0xFF); // P3
        vm
    }

    /// Loads a linked ELF32 executable emitted by `aun-link` into CODE memory.
    pub fn load_elf(&mut self, elf_bytes: &[u8]) -> Result<(), String> {
        let img = read_exec_elf(elf_bytes)?;
        for sec in &img.sections {
            if sec.kind == SectionKind::ProgBits && !sec.data.is_empty() {
                let start = sec.lma as usize;
                let end = start + sec.data.len();
                if end > self.code.len() {
                    return Err(format!("CODE section `{}` exceeds 64KB", sec.name));
                }
                self.code[start..end].copy_from_slice(&sec.data);
            }
        }
        self.pc = 0;
        Ok(())
    }

    pub fn trigger_irq(&mut self, vector: u16) {
        if self.in_isr || (self.read_sfr(SFR_IE) & 0x80) == 0 {
            return;
        }
        self.push_u16(self.pc);
        self.pc = vector;
        self.in_isr = true;
    }

    fn dptr_sel(&self) -> bool {
        (self.read_sfr(SFR_XBUS_AUX) & 0x01) != 0
    }

    fn dptr_auto_inc(&self) -> bool {
        (self.read_sfr(SFR_XBUS_AUX) & 0x10) != 0
    }

    pub fn read_dptr(&self) -> u16 {
        if self.dptr_sel() {
            self.dptr1
        } else {
            self.dptr0
        }
    }

    pub fn write_dptr(&mut self, val: u16) {
        if self.dptr_sel() {
            self.dptr1 = val;
        } else {
            self.dptr0 = val;
        }
        self.sfr[(SFR_DPL - 0x80) as usize] = (val & 0xFF) as u8;
        self.sfr[(SFR_DPH - 0x80) as usize] = (val >> 8) as u8;
    }

    pub fn read_sfr(&self, addr: u8) -> u8 {
        match addr {
            SFR_DPL => (self.read_dptr() & 0xFF) as u8,
            SFR_DPH => (self.read_dptr() >> 8) as u8,
            _ => self.sfr[(addr - 0x80) as usize],
        }
    }

    pub fn write_sfr(&mut self, addr: u8, val: u8) {
        match addr {
            SFR_DPL => {
                let d = (self.read_dptr() & 0xFF00) | (val as u16);
                self.write_dptr(d);
            }
            SFR_DPH => {
                let d = (self.read_dptr() & 0x00FF) | ((val as u16) << 8);
                self.write_dptr(d);
            }
            SFR_ACC => {
                self.sfr[(SFR_ACC - 0x80) as usize] = val;
                let parity = (val.count_ones() & 1) as u8;
                let psw = (self.sfr[(SFR_PSW - 0x80) as usize] & !1) | parity;
                self.sfr[(SFR_PSW - 0x80) as usize] = psw;
            }
            _ => {
                self.sfr[(addr - 0x80) as usize] = val;
            }
        }
    }

    fn read_direct(&self, addr: u8) -> u8 {
        if addr < 0x80 {
            self.iram[addr as usize]
        } else {
            self.read_sfr(addr)
        }
    }

    fn write_direct(&mut self, addr: u8, val: u8) {
        if addr < 0x80 {
            self.iram[addr as usize] = val;
        } else {
            self.write_sfr(addr, val);
        }
    }

    fn read_bit(&self, bit: u8) -> bool {
        if bit < 0x80 {
            let byte = self.iram[(0x20 + (bit >> 3)) as usize];
            ((byte >> (bit & 7)) & 1) != 0
        } else {
            let sfr_addr = bit & 0xF8;
            let byte = self.read_sfr(sfr_addr);
            ((byte >> (bit & 7)) & 1) != 0
        }
    }

    fn write_bit(&mut self, bit: u8, val: bool) {
        let mask = 1u8 << (bit & 7);
        if bit < 0x80 {
            let idx = (0x20 + (bit >> 3)) as usize;
            if val {
                self.iram[idx] |= mask;
            } else {
                self.iram[idx] &= !mask;
            }
        } else {
            let sfr_addr = bit & 0xF8;
            let mut byte = self.read_sfr(sfr_addr);
            if val {
                byte |= mask;
            } else {
                byte &= !mask;
            }
            self.write_sfr(sfr_addr, byte);
        }
    }

    fn reg_addr(&self, r: u8) -> usize {
        let bank = ((self.read_sfr(SFR_PSW) >> 3) & 0x03) as usize;
        bank * 8 + (r as usize & 7)
    }

    fn a(&self) -> u8 {
        self.read_sfr(SFR_ACC)
    }

    fn set_a(&mut self, v: u8) {
        self.write_sfr(SFR_ACC, v);
    }

    fn cy(&self) -> bool {
        (self.read_sfr(SFR_PSW) & 0x80) != 0
    }

    fn set_cy(&mut self, c: bool) {
        let mut p = self.read_sfr(SFR_PSW);
        if c {
            p |= 0x80;
        } else {
            p &= !0x80;
        }
        self.write_sfr(SFR_PSW, p);
    }

    fn set_ac(&mut self, ac: bool) {
        let mut p = self.read_sfr(SFR_PSW);
        if ac {
            p |= 0x40;
        } else {
            p &= !0x40;
        }
        self.write_sfr(SFR_PSW, p);
    }

    fn set_ov(&mut self, ov: bool) {
        let mut p = self.read_sfr(SFR_PSW);
        if ov {
            p |= 0x04;
        } else {
            p &= !0x04;
        }
        self.write_sfr(SFR_PSW, p);
    }

    fn fetch8(&mut self) -> u8 {
        let b = self.code[self.pc as usize];
        self.pc = self.pc.wrapping_add(1);
        b
    }

    fn fetch16(&mut self) -> u16 {
        let hi = self.fetch8() as u16;
        let lo = self.fetch8() as u16;
        (hi << 8) | lo
    }

    fn push8(&mut self, v: u8) {
        let sp = self.read_sfr(SFR_SP).wrapping_add(1);
        self.write_sfr(SFR_SP, sp);
        self.iram[sp as usize] = v;
    }

    fn pop8(&mut self) -> u8 {
        let sp = self.read_sfr(SFR_SP);
        let v = self.iram[sp as usize];
        self.write_sfr(SFR_SP, sp.wrapping_sub(1));
        v
    }

    fn push_u16(&mut self, v: u16) {
        self.push8((v & 0xFF) as u8);
        self.push8((v >> 8) as u8);
    }

    fn pop_u16(&mut self) -> u16 {
        let hi = self.pop8() as u16;
        let lo = self.pop8() as u16;
        (hi << 8) | lo
    }

    fn add_a(&mut self, rhs: u8, carry: u8) {
        let a = self.a();
        let sum = (a as u16) + (rhs as u16) + (carry as u16);
        let ac = ((a & 0x0F) + (rhs & 0x0F) + carry) > 0x0F;
        let ov = (((a ^ rhs) & 0x80) == 0) && (((a ^ (sum as u8)) & 0x80) != 0);
        self.set_a(sum as u8);
        self.set_cy(sum > 0xFF);
        self.set_ac(ac);
        self.set_ov(ov);
    }

    fn subb_a(&mut self, rhs: u8) {
        let a = self.a();
        let c = if self.cy() { 1u16 } else { 0u16 };
        let diff = (a as i32) - (rhs as i32) - (c as i32);
        let ac = ((a & 0x0F) as i32) - ((rhs & 0x0F) as i32) - (c as i32) < 0;
        let res = (diff & 0xFF) as u8;
        let ov = (((a ^ rhs) & 0x80) != 0) && (((a ^ res) & 0x80) != 0);
        self.set_a(res);
        self.set_cy(diff < 0);
        self.set_ac(ac);
        self.set_ov(ov);
    }

    fn rel_jump(&mut self, disp: u8) {
        self.pc = self.pc.wrapping_add((disp as i8) as i16 as u16);
    }

    pub fn run(&mut self, max_cycles: u64) -> StopReason {
        while self.cycles < max_cycles {
            let start_pc = self.pc;
            let op = self.fetch8();
            self.cycles += 1;
            match op {
                0x00 => {} // NOP
                // AJMP addr11
                0x01 | 0x21 | 0x41 | 0x61 | 0x81 | 0xA1 | 0xC1 | 0xE1 => {
                    let lo = self.fetch8() as u16;
                    let hi3 = ((op as u16) & 0xE0) << 3;
                    self.pc = (self.pc & 0xF800) | hi3 | lo;
                }
                // ACALL addr11
                0x11 | 0x31 | 0x51 | 0x71 | 0x91 | 0xB1 | 0xD1 | 0xF1 => {
                    let lo = self.fetch8() as u16;
                    let hi3 = ((op as u16) & 0xE0) << 3;
                    self.push_u16(self.pc);
                    self.pc = (self.pc & 0xF800) | hi3 | lo;
                }
                0x02 => self.pc = self.fetch16(), // LJMP
                0x12 => {
                    let dst = self.fetch16();
                    self.push_u16(self.pc);
                    self.pc = dst;
                } // LCALL
                0x22 => self.pc = self.pop_u16(), // RET
                0x32 => {
                    self.pc = self.pop_u16();
                    self.in_isr = false;
                } // RETI
                0x80 => {
                    let disp = self.fetch8();
                    if disp == 0xFE {
                        self.pc = start_pc;
                        return StopReason::HaltLoop(start_pc);
                    }
                    self.rel_jump(disp);
                }
                0x73 => self.pc = self.read_dptr().wrapping_add(self.a() as u16), // JMP @A+DPTR

                // INC / DEC
                0x04 => self.set_a(self.a().wrapping_add(1)),
                0x05 => {
                    let d = self.fetch8();
                    let v = self.read_direct(d).wrapping_add(1);
                    self.write_direct(d, v);
                }
                0x06 | 0x07 => {
                    let p = self.iram[self.reg_addr(op & 1)] as usize;
                    self.iram[p] = self.iram[p].wrapping_add(1);
                }
                0x08..=0x0F => {
                    let r = self.reg_addr(op - 0x08);
                    self.iram[r] = self.iram[r].wrapping_add(1);
                }
                0x14 => self.set_a(self.a().wrapping_sub(1)),
                0x15 => {
                    let d = self.fetch8();
                    let v = self.read_direct(d).wrapping_sub(1);
                    self.write_direct(d, v);
                }
                0x16 | 0x17 => {
                    let p = self.iram[self.reg_addr(op & 1)] as usize;
                    self.iram[p] = self.iram[p].wrapping_sub(1);
                }
                0x18..=0x1F => {
                    let r = self.reg_addr(op - 0x18);
                    self.iram[r] = self.iram[r].wrapping_sub(1);
                }
                0xA3 => {
                    let d = self.read_dptr().wrapping_add(1);
                    self.write_dptr(d);
                }

                // Rotates / SWAP / CLR / CPL
                0x03 => self.set_a(self.a().rotate_right(1)), // RR A
                0x13 => {
                    let a = self.a();
                    let old_c = if self.cy() { 0x80 } else { 0 };
                    self.set_cy((a & 1) != 0);
                    self.set_a((a >> 1) | old_c);
                } // RRC A
                0x23 => self.set_a(self.a().rotate_left(1)),  // RL A
                0x33 => {
                    let a = self.a();
                    let old_c = if self.cy() { 1 } else { 0 };
                    self.set_cy((a & 0x80) != 0);
                    self.set_a((a << 1) | old_c);
                } // RLC A
                0xC4 => self.set_a(self.a().rotate_left(4)),  // SWAP A
                0xE4 => self.set_a(0),                        // CLR A
                0xF4 => self.set_a(!self.a()),                // CPL A

                // Bit & Branch ops
                0x10 => {
                    let bit = self.fetch8();
                    let disp = self.fetch8();
                    if self.read_bit(bit) {
                        self.write_bit(bit, false);
                        self.rel_jump(disp);
                    }
                }
                0x20 => {
                    let bit = self.fetch8();
                    let disp = self.fetch8();
                    if self.read_bit(bit) {
                        self.rel_jump(disp);
                    }
                }
                0x30 => {
                    let bit = self.fetch8();
                    let disp = self.fetch8();
                    if !self.read_bit(bit) {
                        self.rel_jump(disp);
                    }
                }
                0x40 => {
                    let disp = self.fetch8();
                    if self.cy() {
                        self.rel_jump(disp);
                    }
                }
                0x50 => {
                    let disp = self.fetch8();
                    if !self.cy() {
                        self.rel_jump(disp);
                    }
                }
                0x60 => {
                    let disp = self.fetch8();
                    if self.a() == 0 {
                        self.rel_jump(disp);
                    }
                }
                0x70 => {
                    let disp = self.fetch8();
                    if self.a() != 0 {
                        self.rel_jump(disp);
                    }
                }
                0x72 => {
                    let bit = self.fetch8();
                    let c = self.cy() || self.read_bit(bit);
                    self.set_cy(c);
                }
                0x82 => {
                    let bit = self.fetch8();
                    let c = self.cy() && self.read_bit(bit);
                    self.set_cy(c);
                }
                0x92 => {
                    let bit = self.fetch8();
                    let c = self.cy();
                    self.write_bit(bit, c);
                }
                0xA0 => {
                    let bit = self.fetch8();
                    let c = self.cy() || !self.read_bit(bit);
                    self.set_cy(c);
                }
                0xA2 => {
                    let bit = self.fetch8();
                    let v = self.read_bit(bit);
                    self.set_cy(v);
                }
                0xB0 => {
                    let bit = self.fetch8();
                    let c = self.cy() && !self.read_bit(bit);
                    self.set_cy(c);
                }
                0xB2 => {
                    let bit = self.fetch8();
                    let v = !self.read_bit(bit);
                    self.write_bit(bit, v);
                }
                0xB3 => {
                    let c = !self.cy();
                    self.set_cy(c);
                }
                0xC2 => {
                    let bit = self.fetch8();
                    self.write_bit(bit, false);
                }
                0xC3 => self.set_cy(false),
                0xD2 => {
                    let bit = self.fetch8();
                    self.write_bit(bit, true);
                }
                0xD3 => self.set_cy(true),

                // ADD / ADDC / SUBB
                0x24 => {
                    let imm = self.fetch8();
                    self.add_a(imm, 0);
                }
                0x25 => {
                    let d = self.fetch8();
                    let v = self.read_direct(d);
                    self.add_a(v, 0);
                }
                0x26 | 0x27 => {
                    let p = self.iram[self.reg_addr(op & 1)] as usize;
                    let v = self.iram[p];
                    self.add_a(v, 0);
                }
                0x28..=0x2F => {
                    let v = self.iram[self.reg_addr(op - 0x28)];
                    self.add_a(v, 0);
                }
                0x34 => {
                    let imm = self.fetch8();
                    let c = u8::from(self.cy());
                    self.add_a(imm, c);
                }
                0x35 => {
                    let d = self.fetch8();
                    let v = self.read_direct(d);
                    let c = u8::from(self.cy());
                    self.add_a(v, c);
                }
                0x36 | 0x37 => {
                    let p = self.iram[self.reg_addr(op & 1)] as usize;
                    let v = self.iram[p];
                    let c = u8::from(self.cy());
                    self.add_a(v, c);
                }
                0x38..=0x3F => {
                    let v = self.iram[self.reg_addr(op - 0x38)];
                    let c = u8::from(self.cy());
                    self.add_a(v, c);
                }
                0x94 => {
                    let imm = self.fetch8();
                    self.subb_a(imm);
                }
                0x95 => {
                    let d = self.fetch8();
                    let v = self.read_direct(d);
                    self.subb_a(v);
                }
                0x96 | 0x97 => {
                    let p = self.iram[self.reg_addr(op & 1)] as usize;
                    let v = self.iram[p];
                    self.subb_a(v);
                }
                0x98..=0x9F => {
                    let v = self.iram[self.reg_addr(op - 0x98)];
                    self.subb_a(v);
                }

                // ORL / ANL / XRL
                0x42 => {
                    let d = self.fetch8();
                    let v = self.read_direct(d) | self.a();
                    self.write_direct(d, v);
                }
                0x43 => {
                    let d = self.fetch8();
                    let imm = self.fetch8();
                    let v = self.read_direct(d) | imm;
                    self.write_direct(d, v);
                }
                0x44 => {
                    let imm = self.fetch8();
                    self.set_a(self.a() | imm);
                }
                0x45 => {
                    let d = self.fetch8();
                    let v = self.read_direct(d);
                    self.set_a(self.a() | v);
                }
                0x46 | 0x47 => {
                    let p = self.iram[self.reg_addr(op & 1)] as usize;
                    self.set_a(self.a() | self.iram[p]);
                }
                0x48..=0x4F => {
                    let v = self.iram[self.reg_addr(op - 0x48)];
                    self.set_a(self.a() | v);
                }
                0x52 => {
                    let d = self.fetch8();
                    let v = self.read_direct(d) & self.a();
                    self.write_direct(d, v);
                }
                0x53 => {
                    let d = self.fetch8();
                    let imm = self.fetch8();
                    let v = self.read_direct(d) & imm;
                    self.write_direct(d, v);
                }
                0x54 => {
                    let imm = self.fetch8();
                    self.set_a(self.a() & imm);
                }
                0x55 => {
                    let d = self.fetch8();
                    let v = self.read_direct(d);
                    self.set_a(self.a() & v);
                }
                0x56 | 0x57 => {
                    let p = self.iram[self.reg_addr(op & 1)] as usize;
                    self.set_a(self.a() & self.iram[p]);
                }
                0x58..=0x5F => {
                    let v = self.iram[self.reg_addr(op - 0x58)];
                    self.set_a(self.a() & v);
                }
                0x62 => {
                    let d = self.fetch8();
                    let v = self.read_direct(d) ^ self.a();
                    self.write_direct(d, v);
                }
                0x63 => {
                    let d = self.fetch8();
                    let imm = self.fetch8();
                    let v = self.read_direct(d) ^ imm;
                    self.write_direct(d, v);
                }
                0x64 => {
                    let imm = self.fetch8();
                    self.set_a(self.a() ^ imm);
                }
                0x65 => {
                    let d = self.fetch8();
                    let v = self.read_direct(d);
                    self.set_a(self.a() ^ v);
                }
                0x66 | 0x67 => {
                    let p = self.iram[self.reg_addr(op & 1)] as usize;
                    self.set_a(self.a() ^ self.iram[p]);
                }
                0x68..=0x6F => {
                    let v = self.iram[self.reg_addr(op - 0x68)];
                    self.set_a(self.a() ^ v);
                }

                // MUL AB / DIV AB
                0xA4 => {
                    let a = self.a() as u16;
                    let b = self.read_sfr(SFR_B) as u16;
                    let prod = a * b;
                    self.set_a((prod & 0xFF) as u8);
                    self.write_sfr(SFR_B, (prod >> 8) as u8);
                    self.set_cy(false);
                    self.set_ov(prod > 0xFF);
                }
                0x84 => {
                    let a = self.a();
                    let b = self.read_sfr(SFR_B);
                    self.set_cy(false);
                    if b == 0 {
                        self.set_ov(true);
                    } else {
                        self.set_a(a / b);
                        self.write_sfr(SFR_B, a % b);
                        self.set_ov(false);
                    }
                }

                // MOV family
                0x74 => {
                    let imm = self.fetch8();
                    self.set_a(imm);
                }
                0x75 => {
                    let d = self.fetch8();
                    let imm = self.fetch8();
                    self.write_direct(d, imm);
                }
                0x76 | 0x77 => {
                    let imm = self.fetch8();
                    let p = self.iram[self.reg_addr(op & 1)] as usize;
                    self.iram[p] = imm;
                }
                0x78..=0x7F => {
                    let imm = self.fetch8();
                    let r = self.reg_addr(op - 0x78);
                    self.iram[r] = imm;
                }
                0x85 => {
                    let src = self.fetch8();
                    let dst = self.fetch8();
                    let v = self.read_direct(src);
                    self.write_direct(dst, v);
                }
                0x86 | 0x87 => {
                    let dst = self.fetch8();
                    let p = self.iram[self.reg_addr(op & 1)] as usize;
                    self.write_direct(dst, self.iram[p]);
                }
                0x88..=0x8F => {
                    let dst = self.fetch8();
                    let v = self.iram[self.reg_addr(op - 0x88)];
                    self.write_direct(dst, v);
                }
                0x90 => {
                    let val = self.fetch16();
                    self.write_dptr(val);
                }
                0xA6 | 0xA7 => {
                    let src = self.fetch8();
                    let p = self.iram[self.reg_addr(op & 1)] as usize;
                    self.iram[p] = self.read_direct(src);
                }
                0xA8..=0xAF => {
                    let src = self.fetch8();
                    let r = self.reg_addr(op - 0xA8);
                    self.iram[r] = self.read_direct(src);
                }
                0xE5 => {
                    let d = self.fetch8();
                    let v = self.read_direct(d);
                    self.set_a(v);
                }
                0xE6 | 0xE7 => {
                    let p = self.iram[self.reg_addr(op & 1)] as usize;
                    self.set_a(self.iram[p]);
                }
                0xE8..=0xEF => {
                    let v = self.iram[self.reg_addr(op - 0xE8)];
                    self.set_a(v);
                }
                0xF5 => {
                    let d = self.fetch8();
                    let a = self.a();
                    self.write_direct(d, a);
                }
                0xF6 | 0xF7 => {
                    let p = self.iram[self.reg_addr(op & 1)] as usize;
                    self.iram[p] = self.a();
                }
                0xF8..=0xFF => {
                    let r = self.reg_addr(op - 0xF8);
                    self.iram[r] = self.a();
                }

                // MOVC / MOVX / CH559 0xA5
                0x83 => {
                    let addr = self.pc.wrapping_add(self.a() as u16);
                    self.set_a(self.code[addr as usize]);
                }
                0x93 => {
                    let addr = self.read_dptr().wrapping_add(self.a() as u16);
                    self.set_a(self.code[addr as usize]);
                }
                0xE0 => {
                    let addr = self.read_dptr();
                    self.set_a(self.xram[addr as usize]);
                    if self.dptr_auto_inc() {
                        self.write_dptr(addr.wrapping_add(1));
                    }
                }
                0xF0 => {
                    let addr = self.read_dptr();
                    self.xram[addr as usize] = self.a();
                    if self.dptr_auto_inc() {
                        self.write_dptr(addr.wrapping_add(1));
                    }
                }
                0xA5 => {
                    // CH559 E8051 extended instruction: MOVX @DPTR1++, A
                    let addr = self.dptr1;
                    self.xram[addr as usize] = self.a();
                    self.dptr1 = addr.wrapping_add(1);
                }
                0xE2 | 0xE3 => {
                    let p = self.iram[self.reg_addr(op & 1)] as usize;
                    self.set_a(self.xram[p]);
                }
                0xF2 | 0xF3 => {
                    let p = self.iram[self.reg_addr(op & 1)] as usize;
                    self.xram[p] = self.a();
                }

                // PUSH / POP / XCH / XCHD
                0xC0 => {
                    let d = self.fetch8();
                    let v = self.read_direct(d);
                    self.push8(v);
                }
                0xD0 => {
                    let d = self.fetch8();
                    let v = self.pop8();
                    self.write_direct(d, v);
                }
                0xC5 => {
                    let d = self.fetch8();
                    let a = self.a();
                    let v = self.read_direct(d);
                    self.set_a(v);
                    self.write_direct(d, a);
                }
                0xC6 | 0xC7 => {
                    let p = self.iram[self.reg_addr(op & 1)] as usize;
                    let a = self.a();
                    let v = self.iram[p];
                    self.set_a(v);
                    self.iram[p] = a;
                }
                0xC8..=0xCF => {
                    let r = self.reg_addr(op - 0xC8);
                    let a = self.a();
                    let v = self.iram[r];
                    self.set_a(v);
                    self.iram[r] = a;
                }
                0xD6 | 0xD7 => {
                    let p = self.iram[self.reg_addr(op & 1)] as usize;
                    let a = self.a();
                    let v = self.iram[p];
                    self.set_a((a & 0xF0) | (v & 0x0F));
                    self.iram[p] = (v & 0xF0) | (a & 0x0F);
                }

                // CJNE / DJNZ
                0xB4 => {
                    let imm = self.fetch8();
                    let disp = self.fetch8();
                    let a = self.a();
                    self.set_cy(a < imm);
                    if a != imm {
                        self.rel_jump(disp);
                    }
                }
                0xB5 => {
                    let d = self.fetch8();
                    let disp = self.fetch8();
                    let v = self.read_direct(d);
                    let a = self.a();
                    self.set_cy(a < v);
                    if a != v {
                        self.rel_jump(disp);
                    }
                }
                0xB6 | 0xB7 => {
                    let imm = self.fetch8();
                    let disp = self.fetch8();
                    let p = self.iram[self.reg_addr(op & 1)] as usize;
                    let v = self.iram[p];
                    self.set_cy(v < imm);
                    if v != imm {
                        self.rel_jump(disp);
                    }
                }
                0xB8..=0xBF => {
                    let imm = self.fetch8();
                    let disp = self.fetch8();
                    let v = self.iram[self.reg_addr(op - 0xB8)];
                    self.set_cy(v < imm);
                    if v != imm {
                        self.rel_jump(disp);
                    }
                }
                0xD5 => {
                    let d = self.fetch8();
                    let disp = self.fetch8();
                    let v = self.read_direct(d).wrapping_sub(1);
                    self.write_direct(d, v);
                    if v != 0 {
                        self.rel_jump(disp);
                    }
                }
                0xD8..=0xDF => {
                    let disp = self.fetch8();
                    let r = self.reg_addr(op - 0xD8);
                    self.iram[r] = self.iram[r].wrapping_sub(1);
                    if self.iram[r] != 0 {
                        self.rel_jump(disp);
                    }
                }

                // DA A
                0xD4 => {
                    let mut a = self.a() as u16;
                    let ac = (self.read_sfr(SFR_PSW) & 0x40) != 0;
                    if (a & 0x0F) > 9 || ac {
                        a += 6;
                    }
                    if a > 0x9F || self.cy() {
                        a += 0x60;
                        self.set_cy(true);
                    }
                    self.set_a(a as u8);
                }
            }
        }
        StopReason::CycleLimit
    }
}
