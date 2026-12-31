//! Lightweight built-in Sony SPC700 (S-SMP + S-DSP) VM for compiler E2E tests.
#![allow(dead_code)]

const PSW_C: u8 = 0x01;
const PSW_Z: u8 = 0x02;
const PSW_I: u8 = 0x04;
const PSW_H: u8 = 0x08;
const PSW_P: u8 = 0x20;
const PSW_V: u8 = 0x40;
const PSW_N: u8 = 0x80;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StopReason {
    HaltLoop(u16),
    CycleLimit,
}

pub struct Spc700Vm {
    pub a: u8,
    pub x: u8,
    pub y: u8,
    pub sp: u8,
    pub psw: u8,
    pub pc: u16,
    pub aram: Vec<u8>,
    pub dsp_addr: u8,
    pub dsp_regs: [u8; 128],
    pub dsp_writes: Vec<(u8, u8)>,
    pub cpu_out: [u8; 4],
    pub timer0_out: u8,
    pub cycles: u64,
}

impl Default for Spc700Vm {
    fn default() -> Self {
        Self::new()
    }
}

impl Spc700Vm {
    pub fn new() -> Self {
        Self {
            a: 0,
            x: 0,
            y: 0,
            sp: 0xEF,
            psw: 0x02,
            pc: 0x0200,
            aram: vec![0; 65536],
            dsp_addr: 0,
            dsp_regs: [0; 128],
            dsp_writes: Vec::new(),
            cpu_out: [0; 4],
            timer0_out: 0,
            cycles: 0,
        }
    }

    pub fn load_spc(&mut self, spc: &[u8]) -> Result<(), String> {
        if spc.len() < 256 + 65536 + 128 || &spc[0..33] != b"SNES-SPC700 Sound File Data v0.30" {
            return Err("invalid .spc file".to_string());
        }
        self.pc = u16::from_le_bytes([spc[37], spc[38]]);
        self.a = spc[39];
        self.x = spc[40];
        self.y = spc[41];
        self.psw = spc[42];
        self.sp = spc[43];
        self.aram.copy_from_slice(&spc[256..256 + 65536]);
        self.dsp_regs
            .copy_from_slice(&spc[256 + 65536..256 + 65536 + 128]);
        Ok(())
    }

    fn dp_base(&self) -> u16 {
        if (self.psw & PSW_P) != 0 {
            0x0100
        } else {
            0x0000
        }
    }

    pub fn read(&mut self, addr: u16) -> u8 {
        match addr {
            0x00F2 => self.dsp_addr,
            0x00F3 => self.dsp_regs[(self.dsp_addr & 0x7F) as usize],
            0x00FD => {
                let v = self.timer0_out;
                self.timer0_out = 0;
                v
            }
            _ => self.aram[addr as usize],
        }
    }

    pub fn write(&mut self, addr: u16, val: u8) {
        self.aram[addr as usize] = val;
        match addr {
            0x00F2 => self.dsp_addr = val,
            0x00F3 => {
                let reg = self.dsp_addr & 0x7F;
                self.dsp_regs[reg as usize] = val;
                self.dsp_writes.push((reg, val));
            }
            0x00F4..=0x00F7 => self.cpu_out[(addr - 0x00F4) as usize] = val,
            _ => {}
        }
    }

    fn fetch8(&mut self) -> u8 {
        let b = self.aram[self.pc as usize];
        self.pc = self.pc.wrapping_add(1);
        b
    }

    fn fetch16(&mut self) -> u16 {
        let lo = self.fetch8() as u16;
        let hi = self.fetch8() as u16;
        (hi << 8) | lo
    }

    fn push8(&mut self, v: u8) {
        self.aram[0x0100 + self.sp as usize] = v;
        self.sp = self.sp.wrapping_sub(1);
    }

    fn pop8(&mut self) -> u8 {
        self.sp = self.sp.wrapping_add(1);
        self.aram[0x0100 + self.sp as usize]
    }

    fn set_flag(&mut self, f: u8, c: bool) {
        if c {
            self.psw |= f;
        } else {
            self.psw &= !f;
        }
    }

    fn set_zn(&mut self, v: u8) -> u8 {
        self.set_flag(PSW_Z, v == 0);
        self.set_flag(PSW_N, (v & 0x80) != 0);
        v
    }

    fn adc(&mut self, rhs: u8) {
        let c = u16::from((self.psw & PSW_C) != 0);
        let sum = (self.a as u16) + (rhs as u16) + c;
        let res = sum as u8;
        let ov = (((self.a ^ rhs) & 0x80) == 0) && (((self.a ^ res) & 0x80) != 0);
        self.set_flag(PSW_C, sum > 0xFF);
        self.set_flag(PSW_V, ov);
        self.a = self.set_zn(res);
    }

    fn cmp(&mut self, lhs: u8, rhs: u8) {
        self.set_flag(PSW_C, lhs >= rhs);
        self.set_zn(lhs.wrapping_sub(rhs));
    }

    fn branch(&mut self, cond: bool) {
        let disp = self.fetch8() as i8;
        if cond {
            self.pc = self.pc.wrapping_add(disp as i16 as u16);
        }
    }

    fn ind_y(&mut self) -> u16 {
        let dp = self.dp_base() | (self.fetch8() as u16);
        let lo = self.read(dp) as u16;
        let hi = self.read(dp.wrapping_add(1)) as u16;
        ((hi << 8) | lo).wrapping_add(self.y as u16)
    }

    pub fn run(&mut self, max_cycles: u64) -> StopReason {
        let target = self.cycles.saturating_add(max_cycles);
        while self.cycles < target {
            let start_pc = self.pc;
            let op = self.fetch8();
            self.cycles += 2;
            if (self.cycles & 0x7F) == 0 {
                self.timer0_out = self.timer0_out.wrapping_add(1) & 0x0F;
            }
            match op {
                0x00 => {} // NOP
                0x20 => self.set_flag(PSW_P, false),
                0x40 => self.set_flag(PSW_P, true),
                0x60 => self.set_flag(PSW_C, false),
                0x80 => self.set_flag(PSW_C, true),
                0xA0 => self.set_flag(PSW_I, true),
                0xC0 => self.set_flag(PSW_I, false),
                0xE0 => {
                    self.set_flag(PSW_V, false);
                    self.set_flag(PSW_H, false);
                }

                // Hardware MUL YA & DIV YA, X
                0xCF => {
                    let prod = (self.y as u16) * (self.a as u16);
                    self.a = (prod & 0xFF) as u8;
                    self.y = (prod >> 8) as u8;
                    self.set_zn(self.y);
                }
                0x9E => {
                    let ya = ((self.y as u16) << 8) | (self.a as u16);
                    let x = self.x as u16;
                    if x == 0 {
                        self.a = 0xFF;
                        self.y = 0xFF;
                        self.set_flag(PSW_V, true);
                    } else {
                        let q = ya / x;
                        let r = ya % x;
                        self.a = (q & 0xFF) as u8;
                        self.y = (r & 0xFF) as u8;
                        self.set_flag(PSW_V, q > 0xFF);
                    }
                    self.set_zn(self.a);
                }

                // MOV reg/imm/mem
                0xE8 => {
                    let v = self.fetch8();
                    self.a = self.set_zn(v);
                }
                0xCD => {
                    let v = self.fetch8();
                    self.x = self.set_zn(v);
                }
                0x8D => {
                    let v = self.fetch8();
                    self.y = self.set_zn(v);
                }
                0xE4 => {
                    let a = self.dp_base() | (self.fetch8() as u16);
                    let v = self.read(a);
                    self.a = self.set_zn(v);
                }
                0xF4 => {
                    let a = self.dp_base() | (self.fetch8().wrapping_add(self.x) as u16);
                    let v = self.read(a);
                    self.a = self.set_zn(v);
                }
                0xE5 => {
                    let a = self.fetch16();
                    let v = self.read(a);
                    self.a = self.set_zn(v);
                }
                0xF7 => {
                    let a = self.ind_y();
                    let v = self.read(a);
                    self.a = self.set_zn(v);
                }
                0xF8 => {
                    let a = self.dp_base() | (self.fetch8() as u16);
                    let v = self.read(a);
                    self.x = self.set_zn(v);
                }
                0xE9 => {
                    let a = self.fetch16();
                    let v = self.read(a);
                    self.x = self.set_zn(v);
                }
                0xEB => {
                    let a = self.dp_base() | (self.fetch8() as u16);
                    let v = self.read(a);
                    self.y = self.set_zn(v);
                }
                0xEC => {
                    let a = self.fetch16();
                    let v = self.read(a);
                    self.y = self.set_zn(v);
                }
                0xC4 => {
                    let a = self.dp_base() | (self.fetch8() as u16);
                    self.write(a, self.a);
                }
                0xD4 => {
                    let a = self.dp_base() | (self.fetch8().wrapping_add(self.x) as u16);
                    self.write(a, self.a);
                }
                0xC5 => {
                    let a = self.fetch16();
                    self.write(a, self.a);
                }
                0xD7 => {
                    let a = self.ind_y();
                    self.write(a, self.a);
                }
                0xD8 => {
                    let a = self.dp_base() | (self.fetch8() as u16);
                    self.write(a, self.x);
                }
                0xC9 => {
                    let a = self.fetch16();
                    self.write(a, self.x);
                }
                0xCB => {
                    let a = self.dp_base() | (self.fetch8() as u16);
                    self.write(a, self.y);
                }
                0xCC => {
                    let a = self.fetch16();
                    self.write(a, self.y);
                }
                0x8F => {
                    let imm = self.fetch8();
                    let dp = self.dp_base() | (self.fetch8() as u16);
                    self.write(dp, imm);
                }
                0xFA => {
                    let src = self.dp_base() | (self.fetch8() as u16);
                    let dst = self.dp_base() | (self.fetch8() as u16);
                    let v = self.read(src);
                    self.write(dst, v);
                }
                0x7D => self.a = self.set_zn(self.x),
                0x5D => self.x = self.set_zn(self.a),
                0xDD => self.a = self.set_zn(self.y),
                0xFD => self.y = self.set_zn(self.a),
                0x9D => self.x = self.set_zn(self.sp),
                0xBD => self.sp = self.x,

                // ALU
                0x08 | 0x04 | 0x05 => {
                    let v = match op {
                        0x08 => self.fetch8(),
                        0x04 => {
                            let a = self.dp_base() | (self.fetch8() as u16);
                            self.read(a)
                        }
                        _ => {
                            let a = self.fetch16();
                            self.read(a)
                        }
                    };
                    self.a = self.set_zn(self.a | v);
                }
                0x28 | 0x24 | 0x25 => {
                    let v = match op {
                        0x28 => self.fetch8(),
                        0x24 => {
                            let a = self.dp_base() | (self.fetch8() as u16);
                            self.read(a)
                        }
                        _ => {
                            let a = self.fetch16();
                            self.read(a)
                        }
                    };
                    self.a = self.set_zn(self.a & v);
                }
                0x48 | 0x44 | 0x45 => {
                    let v = match op {
                        0x48 => self.fetch8(),
                        0x44 => {
                            let a = self.dp_base() | (self.fetch8() as u16);
                            self.read(a)
                        }
                        _ => {
                            let a = self.fetch16();
                            self.read(a)
                        }
                    };
                    self.a = self.set_zn(self.a ^ v);
                }
                0x68 | 0x64 | 0x65 => {
                    let v = match op {
                        0x68 => self.fetch8(),
                        0x64 => {
                            let a = self.dp_base() | (self.fetch8() as u16);
                            self.read(a)
                        }
                        _ => {
                            let a = self.fetch16();
                            self.read(a)
                        }
                    };
                    self.cmp(self.a, v);
                }
                0xC8 => {
                    let v = self.fetch8();
                    self.cmp(self.x, v);
                }
                0xAD => {
                    let v = self.fetch8();
                    self.cmp(self.y, v);
                }
                0x88 | 0x84 | 0x85 => {
                    let v = match op {
                        0x88 => self.fetch8(),
                        0x84 => {
                            let a = self.dp_base() | (self.fetch8() as u16);
                            self.read(a)
                        }
                        _ => {
                            let a = self.fetch16();
                            self.read(a)
                        }
                    };
                    self.adc(v);
                }
                0xA8 | 0xA4 | 0xA5 => {
                    let v = match op {
                        0xA8 => self.fetch8(),
                        0xA4 => {
                            let a = self.dp_base() | (self.fetch8() as u16);
                            self.read(a)
                        }
                        _ => {
                            let a = self.fetch16();
                            self.read(a)
                        }
                    };
                    self.adc(!v);
                }

                // INC / DEC / Shifts
                0xBC => self.a = self.set_zn(self.a.wrapping_add(1)),
                0x3D => self.x = self.set_zn(self.x.wrapping_add(1)),
                0xFC => self.y = self.set_zn(self.y.wrapping_add(1)),
                0x9C => self.a = self.set_zn(self.a.wrapping_sub(1)),
                0x1D => self.x = self.set_zn(self.x.wrapping_sub(1)),
                0xDC => self.y = self.set_zn(self.y.wrapping_sub(1)),
                0xAB | 0xAC => {
                    let a = if op == 0xAB {
                        self.dp_base() | (self.fetch8() as u16)
                    } else {
                        self.fetch16()
                    };
                    let v = self.read(a).wrapping_add(1);
                    self.write(a, v);
                    self.set_zn(v);
                }
                0x8B | 0x8C => {
                    let a = if op == 0x8B {
                        self.dp_base() | (self.fetch8() as u16)
                    } else {
                        self.fetch16()
                    };
                    let v = self.read(a).wrapping_sub(1);
                    self.write(a, v);
                    self.set_zn(v);
                }
                0x1C => {
                    self.set_flag(PSW_C, (self.a & 0x80) != 0);
                    self.a = self.set_zn(self.a << 1);
                }
                0x0B | 0x0C => {
                    let a = if op == 0x0B {
                        self.dp_base() | (self.fetch8() as u16)
                    } else {
                        self.fetch16()
                    };
                    let v = self.read(a);
                    self.set_flag(PSW_C, (v & 0x80) != 0);
                    let r = self.set_zn(v << 1);
                    self.write(a, r);
                }
                0x5C => {
                    self.set_flag(PSW_C, (self.a & 1) != 0);
                    self.a = self.set_zn(self.a >> 1);
                }
                0x3C | 0x7C => {
                    let c = u8::from((self.psw & PSW_C) != 0);
                    let (out, r) = if op == 0x3C {
                        (self.a & 0x80, (self.a << 1) | c)
                    } else {
                        (self.a & 1, (self.a >> 1) | (c << 7))
                    };
                    self.set_flag(PSW_C, out != 0);
                    self.a = self.set_zn(r);
                }
                0x9F => self.a = self.set_zn(self.a.rotate_left(4)),
                0x4B | 0x4C => {
                    let a = if op == 0x4B {
                        self.dp_base() | (self.fetch8() as u16)
                    } else {
                        self.fetch16()
                    };
                    let v = self.read(a);
                    self.set_flag(PSW_C, (v & 1) != 0);
                    let r = self.set_zn(v >> 1);
                    self.write(a, r);
                }
                0x2B | 0x2C => {
                    let a = if op == 0x2B {
                        self.dp_base() | (self.fetch8() as u16)
                    } else {
                        self.fetch16()
                    };
                    let v = self.read(a);
                    let c = u8::from((self.psw & PSW_C) != 0);
                    self.set_flag(PSW_C, (v & 0x80) != 0);
                    let r = self.set_zn((v << 1) | c);
                    self.write(a, r);
                }
                0x6B | 0x6C => {
                    let a = if op == 0x6B {
                        self.dp_base() | (self.fetch8() as u16)
                    } else {
                        self.fetch16()
                    };
                    let v = self.read(a);
                    let c = if (self.psw & PSW_C) != 0 { 0x80 } else { 0 };
                    self.set_flag(PSW_C, (v & 1) != 0);
                    let r = self.set_zn((v >> 1) | c);
                    self.write(a, r);
                }

                // Branches / Jumps / Calls / Stack
                0x2F => {
                    let disp = self.fetch8() as i8;
                    if disp == -2 {
                        self.pc = start_pc;
                        return StopReason::HaltLoop(start_pc);
                    }
                    self.pc = self.pc.wrapping_add(disp as i16 as u16);
                }
                0x10 => self.branch((self.psw & PSW_N) == 0),
                0x30 => self.branch((self.psw & PSW_N) != 0),
                0x50 => self.branch((self.psw & PSW_V) == 0),
                0x70 => self.branch((self.psw & PSW_V) != 0),
                0x90 => self.branch((self.psw & PSW_C) == 0),
                0xB0 => self.branch((self.psw & PSW_C) != 0),
                0xD0 => self.branch((self.psw & PSW_Z) == 0),
                0xF0 => self.branch((self.psw & PSW_Z) != 0),
                0x5F => {
                    let dst = self.fetch16();
                    if dst == start_pc {
                        self.pc = start_pc;
                        return StopReason::HaltLoop(start_pc);
                    }
                    self.pc = dst;
                }
                0x3F => {
                    let dst = self.fetch16();
                    self.push8((self.pc >> 8) as u8);
                    self.push8((self.pc & 0xFF) as u8);
                    self.pc = dst;
                }
                0x6F => {
                    let lo = self.pop8() as u16;
                    let hi = self.pop8() as u16;
                    self.pc = (hi << 8) | lo;
                }
                0x2D => self.push8(self.a),
                0x4D => self.push8(self.x),
                0x6D => self.push8(self.y),
                0x0D => self.push8(self.psw),
                0xAE => self.a = self.pop8(),
                0xCE => self.x = self.pop8(),
                0xEE => self.y = self.pop8(),
                0x8E => self.psw = self.pop8(),
                0xFF => return StopReason::HaltLoop(start_pc),
                other => panic!("unsupported SPC700 opcode 0x{other:02X} at 0x{start_pc:04X}"),
            }
        }
        StopReason::CycleLimit
    }
}
