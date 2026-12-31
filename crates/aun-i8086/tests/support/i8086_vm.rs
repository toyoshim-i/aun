//! Minimal 1 MiB real-mode Intel 8086 VM for `aun-i8086` E2E verification.
//! Loads DOS `.COM` images at `CS=DS=ES=SS=0x1000, IP=0x0100, SP=0xFFFE` and mocks
//! `INT 10h` (BIOS video mode), `INT 16h` (BIOS keyboard), and `INT 21h` (DOS exit/char out).

use std::collections::HashMap;

pub struct I8086Vm {
    pub ram: Vec<u8>,
    /// General-purpose 16-bit registers: `[AX, CX, DX, BX, SP, BP, SI, DI]`.
    pub regs: [u16; 8],
    /// Segment registers: `[ES, CS, SS, DS]`.
    pub sregs: [u16; 4],
    pub ip: u16,
    pub cf: bool,
    pub zf: bool,
    pub sf: bool,
    pub of: bool,
    pub df: bool,
    pub iflag: bool,
    pub halted: bool,
    pub dos_exit_code: Option<u8>,
    pub video_modes: Vec<u8>,
    pub int16_calls: u32,
    pub dos_stdout: Vec<u8>,
    pub port_writes: Vec<(u16, u8)>,
    pub port_inputs: HashMap<u16, u8>,
}

const ES: usize = 0;
const CS: usize = 1;
const SS: usize = 2;
const DS: usize = 3;

const AX: usize = 0;
const CX: usize = 1;
const DX: usize = 2;
const BX: usize = 3;
const SP: usize = 4;
const BP: usize = 5;
const SI: usize = 6;
const DI: usize = 7;

impl I8086Vm {
    pub fn new_dos_com(com_bytes: &[u8]) -> Self {
        let mut vm = Self {
            ram: vec![0u8; 0x10_0000],
            regs: [0; 8],
            sregs: [0x1000; 4],
            ip: 0x0100,
            cf: false,
            zf: false,
            sf: false,
            of: false,
            df: false,
            iflag: true,
            halted: false,
            dos_exit_code: None,
            video_modes: Vec::new(),
            int16_calls: 0,
            dos_stdout: Vec::new(),
            port_writes: Vec::new(),
            port_inputs: HashMap::new(),
        };
        vm.regs[SP] = 0xFFFE;
        let base = vm.phys(0x1000, 0x0100);
        vm.ram[base..base + com_bytes.len()].copy_from_slice(com_bytes);
        vm
    }

    #[inline]
    pub fn phys(&self, seg: u16, off: u16) -> usize {
        (((seg as usize) << 4) + (off as usize)) & 0xF_FFFF
    }

    #[inline]
    pub fn read8(&self, seg: u16, off: u16) -> u8 {
        self.ram[self.phys(seg, off)]
    }

    #[inline]
    pub fn write8(&mut self, seg: u16, off: u16, v: u8) {
        let p = self.phys(seg, off);
        self.ram[p] = v;
    }

    #[inline]
    pub fn read16(&self, seg: u16, off: u16) -> u16 {
        let lo = self.read8(seg, off) as u16;
        let hi = self.read8(seg, off.wrapping_add(1)) as u16;
        lo | (hi << 8)
    }

    #[inline]
    pub fn write16(&mut self, seg: u16, off: u16, v: u16) {
        self.write8(seg, off, v as u8);
        self.write8(seg, off.wrapping_add(1), (v >> 8) as u8);
    }

    #[inline]
    fn get_r8(&self, r: u8) -> u8 {
        let idx = (r & 3) as usize;
        if r < 4 {
            self.regs[idx] as u8
        } else {
            (self.regs[idx] >> 8) as u8
        }
    }

    #[inline]
    fn set_r8(&mut self, r: u8, v: u8) {
        let idx = (r & 3) as usize;
        if r < 4 {
            self.regs[idx] = (self.regs[idx] & 0xFF00) | (v as u16);
        } else {
            self.regs[idx] = (self.regs[idx] & 0x00FF) | ((v as u16) << 8);
        }
    }

    fn fetch8(&mut self) -> u8 {
        let b = self.read8(self.sregs[CS], self.ip);
        self.ip = self.ip.wrapping_add(1);
        b
    }

    fn fetch16(&mut self) -> u16 {
        let lo = self.fetch8() as u16;
        let hi = self.fetch8() as u16;
        lo | (hi << 8)
    }

    fn push16(&mut self, v: u16) {
        self.regs[SP] = self.regs[SP].wrapping_sub(2);
        self.write16(self.sregs[SS], self.regs[SP], v);
    }

    fn pop16(&mut self) -> u16 {
        let v = self.read16(self.sregs[SS], self.regs[SP]);
        self.regs[SP] = self.regs[SP].wrapping_add(2);
        v
    }

    fn decode_ea(&mut self, modrm: u8, seg_override: Option<usize>) -> (u16, u16) {
        let m = modrm >> 6;
        let rm = modrm & 7;
        let mut default_seg = DS;
        let off = match (m, rm) {
            (0, 0) => self.regs[BX].wrapping_add(self.regs[SI]),
            (0, 1) => self.regs[BX].wrapping_add(self.regs[DI]),
            (0, 2) => {
                default_seg = SS;
                self.regs[BP].wrapping_add(self.regs[SI])
            }
            (0, 3) => {
                default_seg = SS;
                self.regs[BP].wrapping_add(self.regs[DI])
            }
            (0, 4) => self.regs[SI],
            (0, 5) => self.regs[DI],
            (0, 6) => self.fetch16(),
            (0, 7) => self.regs[BX],
            (1 | 2, _) => {
                let base = match rm {
                    0 => self.regs[BX].wrapping_add(self.regs[SI]),
                    1 => self.regs[BX].wrapping_add(self.regs[DI]),
                    2 => {
                        default_seg = SS;
                        self.regs[BP].wrapping_add(self.regs[SI])
                    }
                    3 => {
                        default_seg = SS;
                        self.regs[BP].wrapping_add(self.regs[DI])
                    }
                    4 => self.regs[SI],
                    5 => self.regs[DI],
                    6 => {
                        default_seg = SS;
                        self.regs[BP]
                    }
                    _ => self.regs[BX],
                };
                let disp = if m == 1 {
                    self.fetch8() as i8 as i16 as u16
                } else {
                    self.fetch16()
                };
                base.wrapping_add(disp)
            }
            _ => unreachable!(),
        };
        let seg = self.sregs[seg_override.unwrap_or(default_seg)];
        (seg, off)
    }

    fn set_sz8(&mut self, v: u8) {
        self.zf = v == 0;
        self.sf = (v & 0x80) != 0;
    }

    fn set_sz16(&mut self, v: u16) {
        self.zf = v == 0;
        self.sf = (v & 0x8000) != 0;
    }

    fn alu8(&mut self, op: u8, a: u8, b: u8) -> u8 {
        match op {
            0 => {
                let (r, c) = a.overflowing_add(b);
                self.cf = c;
                self.of = ((!(a ^ b) & (a ^ r)) & 0x80) != 0;
                self.set_sz8(r);
                r
            }
            1 => {
                let r = a | b;
                self.cf = false;
                self.of = false;
                self.set_sz8(r);
                r
            }
            2 => {
                let c_in = u8::from(self.cf);
                let sum = (a as u16) + (b as u16) + (c_in as u16);
                let r = sum as u8;
                self.cf = sum > 0xFF;
                self.of = ((!(a ^ b) & (a ^ r)) & 0x80) != 0;
                self.set_sz8(r);
                r
            }
            3 => {
                let c_in = u8::from(self.cf);
                let diff = (a as i16) - (b as i16) - (c_in as i16);
                let r = diff as u8;
                self.cf = diff < 0;
                self.of = (((a ^ b) & (a ^ r)) & 0x80) != 0;
                self.set_sz8(r);
                r
            }
            4 => {
                let r = a & b;
                self.cf = false;
                self.of = false;
                self.set_sz8(r);
                r
            }
            5 | 7 => {
                let (r, c) = a.overflowing_sub(b);
                self.cf = c;
                self.of = (((a ^ b) & (a ^ r)) & 0x80) != 0;
                self.set_sz8(r);
                if op == 7 { a } else { r }
            }
            6 => {
                let r = a ^ b;
                self.cf = false;
                self.of = false;
                self.set_sz8(r);
                r
            }
            _ => unreachable!(),
        }
    }

    fn alu16(&mut self, op: u8, a: u16, b: u16) -> u16 {
        match op {
            0 => {
                let (r, c) = a.overflowing_add(b);
                self.cf = c;
                self.of = ((!(a ^ b) & (a ^ r)) & 0x8000) != 0;
                self.set_sz16(r);
                r
            }
            1 => {
                let r = a | b;
                self.cf = false;
                self.of = false;
                self.set_sz16(r);
                r
            }
            2 => {
                let c_in = u32::from(self.cf);
                let sum = (a as u32) + (b as u32) + c_in;
                let r = sum as u16;
                self.cf = sum > 0xFFFF;
                self.of = ((!(a ^ b) & (a ^ r)) & 0x8000) != 0;
                self.set_sz16(r);
                r
            }
            3 => {
                let c_in = i32::from(self.cf);
                let diff = (a as i32) - (b as i32) - c_in;
                let r = diff as u16;
                self.cf = diff < 0;
                self.of = (((a ^ b) & (a ^ r)) & 0x8000) != 0;
                self.set_sz16(r);
                r
            }
            4 => {
                let r = a & b;
                self.cf = false;
                self.of = false;
                self.set_sz16(r);
                r
            }
            5 | 7 => {
                let (r, c) = a.overflowing_sub(b);
                self.cf = c;
                self.of = (((a ^ b) & (a ^ r)) & 0x8000) != 0;
                self.set_sz16(r);
                if op == 7 { a } else { r }
            }
            6 => {
                let r = a ^ b;
                self.cf = false;
                self.of = false;
                self.set_sz16(r);
                r
            }
            _ => unreachable!(),
        }
    }

    pub fn run(&mut self, max_steps: usize) -> Result<usize, String> {
        for step in 0..max_steps {
            if self.halted {
                return Ok(step);
            }
            self.step()?;
        }
        Err(format!(
            "i8086 VM exceeded {max_steps} steps at CS:IP={:04X}:{:04X}",
            self.sregs[CS], self.ip
        ))
    }

    pub fn step(&mut self) -> Result<(), String> {
        let mut seg_ov: Option<usize> = None;
        let mut rep = false;
        let op = loop {
            let b = self.fetch8();
            match b {
                0x26 => seg_ov = Some(ES),
                0x2E => seg_ov = Some(CS),
                0x36 => seg_ov = Some(SS),
                0x3E => seg_ov = Some(DS),
                0xF3 => rep = true,
                _ => break b,
            }
        };

        match op {
            0x90 => {} // NOP
            0xFA => self.iflag = false,
            0xFB => self.iflag = true,
            0xFC => self.df = false,
            0xFD => self.df = true,
            0xF4 => self.halted = true,
            0x98 => {
                // CBW
                let al = self.get_r8(0) as i8 as i16 as u16;
                self.regs[AX] = al;
            }
            0x99 => {
                // CWD
                self.regs[DX] = if (self.regs[AX] & 0x8000) != 0 {
                    0xFFFF
                } else {
                    0
                };
            }
            0xC3 => {
                self.ip = self.pop16();
            }
            0xA4 => {
                // [REP] MOVSB
                let count = if rep { self.regs[CX] } else { 1 };
                let src_seg = self.sregs[seg_ov.unwrap_or(DS)];
                for _ in 0..count {
                    let b = self.read8(src_seg, self.regs[SI]);
                    self.write8(self.sregs[ES], self.regs[DI], b);
                    if self.df {
                        self.regs[SI] = self.regs[SI].wrapping_sub(1);
                        self.regs[DI] = self.regs[DI].wrapping_sub(1);
                    } else {
                        self.regs[SI] = self.regs[SI].wrapping_add(1);
                        self.regs[DI] = self.regs[DI].wrapping_add(1);
                    }
                }
                if rep {
                    self.regs[CX] = 0;
                }
            }
            0xAA => {
                // [REP] STOSB
                let count = if rep { self.regs[CX] } else { 1 };
                let al = self.get_r8(0);
                for _ in 0..count {
                    self.write8(self.sregs[ES], self.regs[DI], al);
                    if self.df {
                        self.regs[DI] = self.regs[DI].wrapping_sub(1);
                    } else {
                        self.regs[DI] = self.regs[DI].wrapping_add(1);
                    }
                }
                if rep {
                    self.regs[CX] = 0;
                }
            }
            0xCD => {
                let int_no = self.fetch8();
                let ah = self.get_r8(4);
                let al = self.get_r8(0);
                match int_no {
                    0x10 => {
                        if ah == 0x00 {
                            self.video_modes.push(al);
                        }
                    }
                    0x16 => {
                        if ah == 0x00 {
                            self.int16_calls += 1;
                            self.regs[AX] = 0x1C0D; // Enter key
                        }
                    }
                    0x21 => match ah {
                        0x4C => {
                            self.dos_exit_code = Some(al);
                            self.halted = true;
                        }
                        0x02 => {
                            self.dos_stdout.push(self.get_r8(2));
                        }
                        _ => {}
                    },
                    _ => {}
                }
            }
            0xEC => {
                let port = self.regs[DX];
                let v = self.port_inputs.get(&port).copied().unwrap_or(0);
                self.set_r8(0, v);
            }
            0xEE => {
                let port = self.regs[DX];
                let v = self.get_r8(0);
                self.port_writes.push((port, v));
            }
            0x06 | 0x0E | 0x16 | 0x1E => {
                let sr = ((op >> 3) & 3) as usize;
                self.push16(self.sregs[sr]);
            }
            0x07 | 0x17 | 0x1F => {
                let sr = ((op >> 3) & 3) as usize;
                self.sregs[sr] = self.pop16();
            }
            0x40..=0x47 => {
                let r = (op - 0x40) as usize;
                let a = self.regs[r];
                let res = a.wrapping_add(1);
                self.regs[r] = res;
                self.of = a == 0x7FFF;
                self.set_sz16(res);
            }
            0x48..=0x4F => {
                let r = (op - 0x48) as usize;
                let a = self.regs[r];
                let res = a.wrapping_sub(1);
                self.regs[r] = res;
                self.of = a == 0x8000;
                self.set_sz16(res);
            }
            0x50..=0x57 => {
                let r = (op - 0x50) as usize;
                self.push16(self.regs[r]);
            }
            0x58..=0x5F => {
                let r = (op - 0x58) as usize;
                self.regs[r] = self.pop16();
            }
            0x70..=0x7F => {
                let disp = self.fetch8() as i8 as i16 as u16;
                let take = match op {
                    0x70 => self.of,
                    0x71 => !self.of,
                    0x72 => self.cf,
                    0x73 => !self.cf,
                    0x74 => self.zf,
                    0x75 => !self.zf,
                    0x76 => self.cf || self.zf,
                    0x77 => !self.cf && !self.zf,
                    0x78 => self.sf,
                    0x79 => !self.sf,
                    0x7C => self.sf != self.of,
                    0x7D => self.sf == self.of,
                    0x7E => self.zf || (self.sf != self.of),
                    0x7F => !self.zf && (self.sf == self.of),
                    _ => false,
                };
                if take {
                    self.ip = self.ip.wrapping_add(disp);
                }
            }
            0xE8 => {
                let disp = self.fetch16();
                self.push16(self.ip);
                self.ip = self.ip.wrapping_add(disp);
            }
            0xE9 => {
                let disp = self.fetch16();
                self.ip = self.ip.wrapping_add(disp);
            }
            0xB0..=0xB7 => {
                let imm = self.fetch8();
                self.set_r8(op - 0xB0, imm);
            }
            0xB8..=0xBF => {
                let imm = self.fetch16();
                self.regs[(op - 0xB8) as usize] = imm;
            }
            0x88..=0x8B => {
                let modrm = self.fetch8();
                let reg = (modrm >> 3) & 7;
                let is16 = (op & 1) != 0;
                let dir_to_reg = (op & 2) != 0;
                if (modrm >> 6) == 3 {
                    let rm = modrm & 7;
                    if is16 {
                        if dir_to_reg {
                            self.regs[reg as usize] = self.regs[rm as usize];
                        } else {
                            self.regs[rm as usize] = self.regs[reg as usize];
                        }
                    } else if dir_to_reg {
                        let v = self.get_r8(rm);
                        self.set_r8(reg, v);
                    } else {
                        let v = self.get_r8(reg);
                        self.set_r8(rm, v);
                    }
                } else {
                    let (seg, off) = self.decode_ea(modrm, seg_ov);
                    if is16 {
                        if dir_to_reg {
                            self.regs[reg as usize] = self.read16(seg, off);
                        } else {
                            self.write16(seg, off, self.regs[reg as usize]);
                        }
                    } else if dir_to_reg {
                        let v = self.read8(seg, off);
                        self.set_r8(reg, v);
                    } else {
                        self.write8(seg, off, self.get_r8(reg));
                    }
                }
            }
            0x8C => {
                let modrm = self.fetch8();
                let sr = ((modrm >> 3) & 3) as usize;
                let rm = (modrm & 7) as usize;
                self.regs[rm] = self.sregs[sr];
            }
            0x8E => {
                let modrm = self.fetch8();
                let sr = ((modrm >> 3) & 3) as usize;
                let rm = (modrm & 7) as usize;
                self.sregs[sr] = self.regs[rm];
            }
            0xC6 => {
                let modrm = self.fetch8();
                let (seg, off) = self.decode_ea(modrm, seg_ov);
                let imm = self.fetch8();
                self.write8(seg, off, imm);
            }
            0xC7 => {
                let modrm = self.fetch8();
                let (seg, off) = self.decode_ea(modrm, seg_ov);
                let imm = self.fetch16();
                self.write16(seg, off, imm);
            }
            0x80 => {
                let modrm = self.fetch8();
                let sub = (modrm >> 3) & 7;
                if (modrm >> 6) == 3 {
                    let rm = modrm & 7;
                    let imm = self.fetch8();
                    let a = self.get_r8(rm);
                    let r = self.alu8(sub, a, imm);
                    self.set_r8(rm, r);
                } else {
                    let (seg, off) = self.decode_ea(modrm, seg_ov);
                    let imm = self.fetch8();
                    let a = self.read8(seg, off);
                    let r = self.alu8(sub, a, imm);
                    if sub != 7 {
                        self.write8(seg, off, r);
                    }
                }
            }
            0x81 => {
                let modrm = self.fetch8();
                let sub = (modrm >> 3) & 7;
                if (modrm >> 6) == 3 {
                    let rm = (modrm & 7) as usize;
                    let imm = self.fetch16();
                    let a = self.regs[rm];
                    let r = self.alu16(sub, a, imm);
                    self.regs[rm] = r;
                } else {
                    let (seg, off) = self.decode_ea(modrm, seg_ov);
                    let imm = self.fetch16();
                    let a = self.read16(seg, off);
                    let r = self.alu16(sub, a, imm);
                    if sub != 7 {
                        self.write16(seg, off, r);
                    }
                }
            }
            0x02 | 0x0A | 0x12 | 0x1A | 0x22 | 0x2A | 0x32 | 0x3A => {
                // ALU r8, r/m8
                let sub = (op >> 3) & 7;
                let modrm = self.fetch8();
                let reg = (modrm >> 3) & 7;
                let b = if (modrm >> 6) == 3 {
                    self.get_r8(modrm & 7)
                } else {
                    let (seg, off) = self.decode_ea(modrm, seg_ov);
                    self.read8(seg, off)
                };
                let a = self.get_r8(reg);
                let r = self.alu8(sub, a, b);
                self.set_r8(reg, r);
            }
            0x03 | 0x0B | 0x13 | 0x1B | 0x23 | 0x2B | 0x33 | 0x3B => {
                // ALU r16, r/m16
                let sub = (op >> 3) & 7;
                let modrm = self.fetch8();
                let reg = ((modrm >> 3) & 7) as usize;
                let b = if (modrm >> 6) == 3 {
                    self.regs[(modrm & 7) as usize]
                } else {
                    let (seg, off) = self.decode_ea(modrm, seg_ov);
                    self.read16(seg, off)
                };
                let a = self.regs[reg];
                let r = self.alu16(sub, a, b);
                self.regs[reg] = r;
            }
            0xD0 | 0xD2 => {
                let modrm = self.fetch8();
                let sub = (modrm >> 3) & 7;
                let rm = modrm & 7;
                let cnt = if op == 0xD0 { 1 } else { self.get_r8(1) };
                let mut v = self.get_r8(rm);
                for _ in 0..cnt {
                    match sub {
                        0..=3 => {
                            let left = sub & 1 == 0;
                            let out = v & if left { 0x80 } else { 1 } != 0;
                            let fill = if sub < 2 { out } else { self.cf };
                            v = if left {
                                (v << 1) | u8::from(fill)
                            } else {
                                (v >> 1) | (u8::from(fill) << 7)
                            };
                            self.cf = out;
                        }
                        4 => {
                            self.cf = (v & 0x80) != 0;
                            v <<= 1;
                        }
                        5 => {
                            self.cf = (v & 1) != 0;
                            v >>= 1;
                        }
                        7 => {
                            self.cf = (v & 1) != 0;
                            v = ((v as i8) >> 1) as u8;
                        }
                        _ => return Err(format!("unsupported shift8 sub={sub}")),
                    }
                }
                self.set_r8(rm, v);
                if cnt > 0 && sub >= 4 {
                    self.set_sz8(v);
                }
            }
            0xD1 | 0xD3 => {
                let modrm = self.fetch8();
                let sub = (modrm >> 3) & 7;
                let rm = (modrm & 7) as usize;
                let cnt = if op == 0xD1 { 1 } else { self.get_r8(1) };
                let mut v = self.regs[rm];
                for _ in 0..cnt {
                    match sub {
                        0..=3 => {
                            let left = sub & 1 == 0;
                            let out = v & if left { 0x8000 } else { 1 } != 0;
                            let fill = if sub < 2 { out } else { self.cf };
                            v = if left {
                                (v << 1) | u16::from(fill)
                            } else {
                                (v >> 1) | (u16::from(fill) << 15)
                            };
                            self.cf = out;
                        }
                        4 => {
                            self.cf = (v & 0x8000) != 0;
                            v <<= 1;
                        }
                        5 => {
                            self.cf = (v & 1) != 0;
                            v >>= 1;
                        }
                        7 => {
                            self.cf = (v & 1) != 0;
                            v = ((v as i16) >> 1) as u16;
                        }
                        _ => return Err(format!("unsupported shift16 sub={sub}")),
                    }
                }
                self.regs[rm] = v;
                if cnt > 0 && sub >= 4 {
                    self.set_sz16(v);
                }
            }
            0xF6 => {
                let modrm = self.fetch8();
                let sub = (modrm >> 3) & 7;
                let rm = modrm & 7;
                let v = self.get_r8(rm);
                match sub {
                    2 => self.set_r8(rm, !v),
                    3 => {
                        let r = self.alu8(5, 0, v);
                        self.set_r8(rm, r);
                    }
                    4 => {
                        let res = (self.get_r8(0) as u16) * (v as u16);
                        self.regs[AX] = res;
                        self.cf = (res >> 8) != 0;
                        self.of = self.cf;
                    }
                    5 => {
                        let res = ((self.get_r8(0) as i8) as i16) * ((v as i8) as i16);
                        self.regs[AX] = res as u16;
                    }
                    6 => {
                        if v == 0 {
                            return Err("i8086 VM: 8-bit unsigned divide by zero".to_string());
                        }
                        let num = self.regs[AX];
                        let q = (num / (v as u16)) as u8;
                        let r = (num % (v as u16)) as u8;
                        self.set_r8(0, q);
                        self.set_r8(4, r);
                    }
                    7 => {
                        if v == 0 {
                            return Err("i8086 VM: 8-bit signed divide by zero".to_string());
                        }
                        let num = self.regs[AX] as i16;
                        let den = (v as i8) as i16;
                        let q = (num / den) as i8 as u8;
                        let r = (num % den) as i8 as u8;
                        self.set_r8(0, q);
                        self.set_r8(4, r);
                    }
                    _ => return Err(format!("unsupported 0xF6 sub={sub}")),
                }
            }
            0xF7 => {
                let modrm = self.fetch8();
                let sub = (modrm >> 3) & 7;
                let rm = (modrm & 7) as usize;
                let v = self.regs[rm];
                match sub {
                    2 => self.regs[rm] = !v,
                    3 => {
                        let r = self.alu16(5, 0, v);
                        self.regs[rm] = r;
                    }
                    4 => {
                        let res = (self.regs[AX] as u32) * (v as u32);
                        self.regs[AX] = res as u16;
                        self.regs[DX] = (res >> 16) as u16;
                        self.cf = self.regs[DX] != 0;
                        self.of = self.cf;
                    }
                    5 => {
                        let res = ((self.regs[AX] as i16) as i32) * ((v as i16) as i32);
                        self.regs[AX] = res as u16;
                        self.regs[DX] = ((res as u32) >> 16) as u16;
                    }
                    6 => {
                        if v == 0 {
                            return Err("i8086 VM: 16-bit unsigned divide by zero".to_string());
                        }
                        let num = ((self.regs[DX] as u32) << 16) | (self.regs[AX] as u32);
                        self.regs[AX] = (num / (v as u32)) as u16;
                        self.regs[DX] = (num % (v as u32)) as u16;
                    }
                    7 => {
                        if v == 0 {
                            return Err("i8086 VM: 16-bit signed divide by zero".to_string());
                        }
                        let num = (((self.regs[DX] as u32) << 16) | (self.regs[AX] as u32)) as i32;
                        let den = (v as i16) as i32;
                        self.regs[AX] = (num / den) as i16 as u16;
                        self.regs[DX] = (num % den) as i16 as u16;
                    }
                    _ => return Err(format!("unsupported 0xF7 sub={sub}")),
                }
            }
            0xFE => {
                let modrm = self.fetch8();
                let sub = (modrm >> 3) & 7;
                let rm = modrm & 7;
                let a = self.get_r8(rm);
                let r = match sub {
                    0 => a.wrapping_add(1),
                    1 => a.wrapping_sub(1),
                    _ => return Err(format!("unsupported 0xFE sub={sub}")),
                };
                self.set_r8(rm, r);
                self.set_sz8(r);
            }
            _ => {
                return Err(format!(
                    "i8086 VM: unimplemented opcode 0x{op:02X} at CS:IP={:04X}:{:04X}",
                    self.sregs[CS],
                    self.ip.wrapping_sub(1)
                ));
            }
        }
        Ok(())
    }
}
