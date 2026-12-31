//! Minimal ARMv8-M Mainline (Cortex-M33 / Thumb-2) emulator for RP2350 E2E testing.
//!
//! Models XIP Flash (`0x1000_0000..`), 520 KiB SRAM (`0x2000_0000..=0x2008_1FFF`),
//! RP2350 SIO/GPIO MMIO (`0xD000_0000..`), vector-table boot, `r9`-relative state frames,
//! and Cortex-M NVIC exception stacking + `EXC_RETURN`.

use std::collections::BTreeMap;

const XIP_BASE: u32 = 0x1000_0000;
const SRAM_BASE: u32 = 0x2000_0000;
const SRAM_SIZE: usize = 0x0008_2000; // 520 KiB (512 KiB main + 8 KiB Scratch X/Y)
const EXC_RETURN_THREAD_MSP: u32 = 0xFFFF_FFF9;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StopReason {
    HaltLoop(u32),
    StepLimit,
}

pub struct ThumbVm {
    pub r: [u32; 16], // r0..r12, r13=sp, r14=lr, r15=pc
    pub n: bool,
    pub z: bool,
    pub c: bool,
    pub v: bool,
    pub primask: bool,
    pub it_state: u8,
    pub flash: Vec<u8>,
    pub sram: Vec<u8>,
    pub mmio: BTreeMap<u32, u32>,
    pub mmio_writes: Vec<(u32, u32)>,
    pub xip_exec_count: u64,
    pub sram_exec_count: u64,
}

impl ThumbVm {
    pub fn new() -> Self {
        Self {
            r: [0; 16],
            n: false,
            z: false,
            c: false,
            v: false,
            primask: false,
            it_state: 0,
            flash: Vec::new(),
            // Poison SRAM with 0xA5 (like uninitialized silicon) so missing `.bss` zeroing is caught.
            sram: vec![0xA5u8; SRAM_SIZE],
            mmio: BTreeMap::new(),
            mmio_writes: Vec::new(),
            xip_exec_count: 0,
            sram_exec_count: 0,
        }
    }

    pub fn load_flash(&mut self, bin: &[u8]) {
        self.flash = bin.to_vec();
        // ARMv8-M reset sequence: SP = [0x10000000], PC = [0x10000004] & !1 (Thumb bit must be 1).
        self.r[13] = self.read32(XIP_BASE);
        let reset_vec = self.read32(XIP_BASE + 4);
        assert_eq!(
            reset_vec & 1,
            1,
            "ThumbVm: Reset vector 0x{reset_vec:08X} missing Thumb bit 0 (INVSTATE)"
        );
        self.r[15] = reset_vec & !1;
        self.r[14] = 0xFFFF_FFFF;
    }

    fn is_mmio(addr: u32) -> bool {
        (0x4000_0000..0x5000_0000).contains(&addr) || addr >= 0xD000_0000
    }

    pub fn read8(&self, addr: u32) -> u8 {
        if addr >= XIP_BASE && ((addr - XIP_BASE) as usize) < self.flash.len() {
            self.flash[(addr - XIP_BASE) as usize]
        } else if addr >= SRAM_BASE && ((addr - SRAM_BASE) as usize) < self.sram.len() {
            self.sram[(addr - SRAM_BASE) as usize]
        } else if Self::is_mmio(addr) {
            let aligned = addr & !3;
            let word = if aligned == 0x4002_0008 {
                // RP2350 RESETS.RESET_DONE: every peripheral not held in RESET (0x4002_0000) is done.
                !self.mmio.get(&0x4002_0000).copied().unwrap_or(0)
            } else {
                self.mmio.get(&aligned).copied().unwrap_or(0)
            };
            ((word >> ((addr & 3) * 8)) & 0xFF) as u8
        } else {
            panic!("ThumbVm: BusFault reading unmapped address 0x{addr:08X}");
        }
    }

    pub fn read16(&self, addr: u32) -> u16 {
        u16::from_le_bytes([self.read8(addr), self.read8(addr + 1)])
    }

    pub fn read32(&self, addr: u32) -> u32 {
        u32::from_le_bytes([
            self.read8(addr),
            self.read8(addr + 1),
            self.read8(addr + 2),
            self.read8(addr + 3),
        ])
    }

    pub fn write8(&mut self, addr: u32, val: u8) {
        if addr >= SRAM_BASE && ((addr - SRAM_BASE) as usize) < self.sram.len() {
            self.sram[(addr - SRAM_BASE) as usize] = val;
        } else if Self::is_mmio(addr) {
            let aligned = addr & !3;
            let shift = (addr & 3) * 8;
            let cur = self.mmio.get(&aligned).copied().unwrap_or(0);
            let next = (cur & !(0xFF << shift)) | ((val as u32) << shift);
            self.mmio.insert(aligned, next);
            self.mmio_writes.push((addr, val as u32));
        } else {
            panic!("ThumbVm: BusFault writing to read-only/unmapped address 0x{addr:08X}");
        }
    }

    pub fn write16(&mut self, addr: u32, val: u16) {
        let b = val.to_le_bytes();
        self.write8(addr, b[0]);
        self.write8(addr + 1, b[1]);
    }

    pub fn write32(&mut self, addr: u32, val: u32) {
        if Self::is_mmio(addr) {
            assert_eq!(
                addr & 3,
                0,
                "ThumbVm: unaligned 32-bit MMIO write to 0x{addr:08X}"
            );
            self.mmio.insert(addr, val);
            self.mmio_writes.push((addr, val));
            return;
        }
        let b = val.to_le_bytes();
        for (i, &byte) in b.iter().enumerate() {
            self.write8(addr + i as u32, byte);
        }
    }

    fn xpsr(&self) -> u32 {
        (u32::from(self.n) << 31)
            | (u32::from(self.z) << 30)
            | (u32::from(self.c) << 29)
            | (u32::from(self.v) << 28)
            | (1 << 24) // Thumb bit
    }

    fn set_xpsr(&mut self, xpsr: u32) {
        self.n = (xpsr & (1 << 31)) != 0;
        self.z = (xpsr & (1 << 30)) != 0;
        self.c = (xpsr & (1 << 29)) != 0;
        self.v = (xpsr & (1 << 28)) != 0;
    }

    /// Triggers an NVIC external IRQ (vector byte offset = `0x40 + irq * 4`).
    pub fn trigger_irq(&mut self, irq: u32) {
        if self.primask {
            return;
        }
        // ARMv8-M CCR.STKALIGN = 1: align SP down to 8 bytes and record pad in xPSR bit 9.
        let pad = (self.r[13] & 4) != 0;
        let xpsr = self.xpsr() | if pad { 1 << 9 } else { 0 };
        self.r[13] = self.r[13].wrapping_sub(if pad { 36 } else { 32 });
        let sp = self.r[13];
        self.write32(sp, self.r[0]);
        self.write32(sp + 4, self.r[1]);
        self.write32(sp + 8, self.r[2]);
        self.write32(sp + 12, self.r[3]);
        self.write32(sp + 16, self.r[12]);
        self.write32(sp + 20, self.r[14]);
        self.write32(sp + 24, self.r[15]);
        self.write32(sp + 28, xpsr);
        self.r[14] = EXC_RETURN_THREAD_MSP;
        let vec_addr = XIP_BASE + 0x40 + irq * 4;
        let handler = self.read32(vec_addr);
        assert_eq!(
            handler & 1,
            1,
            "ThumbVm: IRQ{irq} vector 0x{handler:08X} missing Thumb bit 0 (INVSTATE)"
        );
        self.r[15] = handler & !1;
    }

    fn exception_return(&mut self) {
        let sp = self.r[13];
        self.r[0] = self.read32(sp);
        self.r[1] = self.read32(sp + 4);
        self.r[2] = self.read32(sp + 8);
        self.r[3] = self.read32(sp + 12);
        self.r[12] = self.read32(sp + 16);
        self.r[14] = self.read32(sp + 20);
        self.r[15] = self.read32(sp + 24) & !1;
        let xpsr = self.read32(sp + 28);
        self.set_xpsr(xpsr);
        let pad = (xpsr & (1 << 9)) != 0;
        self.r[13] = sp.wrapping_add(if pad { 36 } else { 32 });
    }

    fn cond_passed(&self, cond: u16) -> bool {
        match cond {
            0x0 => self.z,
            0x1 => !self.z,
            0x2 => self.c,
            0x3 => !self.c,
            0x4 => self.n,
            0x5 => !self.n,
            0x6 => self.v,
            0x7 => !self.v,
            0x8 => self.c && !self.z,
            0x9 => !self.c || self.z,
            0xA => self.n == self.v,
            0xB => self.n != self.v,
            0xC => !self.z && (self.n == self.v),
            0xD => self.z || (self.n != self.v),
            _ => true,
        }
    }

    fn set_cmp_flags(&mut self, a: u32, b: u32) {
        let (res, borrow) = a.overflowing_sub(b);
        let (_, signed_ovf) = (a as i32).overflowing_sub(b as i32);
        self.n = (res & 0x8000_0000) != 0;
        self.z = res == 0;
        self.c = !borrow;
        self.v = signed_ovf;
    }

    pub fn run(&mut self, max_steps: usize) -> StopReason {
        let mut prev_pc = 0u32;
        for _ in 0..max_steps {
            let pc = self.r[15];
            if pc == 0 {
                panic!(
                    "ThumbVm jumped to PC=0 from prev_pc=0x{prev_pc:08X}, lr=0x{:08X}, sp=0x{:08X}, r0=0x{:08X}, r12=0x{:08X}, sram_exec={}, xip_exec={}",
                    self.r[14],
                    self.r[13],
                    self.r[0],
                    self.r[12],
                    self.sram_exec_count,
                    self.xip_exec_count
                );
            }
            prev_pc = pc;
            if pc >= SRAM_BASE && ((pc - SRAM_BASE) as usize) < self.sram.len() {
                self.sram_exec_count += 1;
            } else if pc >= XIP_BASE {
                self.xip_exec_count += 1;
            }

            let hw1 = self.read16(pc);
            let is_t32 = (hw1 & 0xF800) >= 0xE800;
            let in_it = self.it_state != 0;
            let should_exec = if in_it {
                let cur_cond = u16::from(self.it_state >> 4);
                let run = self.cond_passed(cur_cond);
                let next_low5 = ((self.it_state & 0x1F) << 1) & 0x1F;
                self.it_state = if (next_low5 & 0x0F) == 0 {
                    0
                } else {
                    (self.it_state & 0xE0) | next_low5
                };
                run
            } else {
                true
            };
            if !is_t32 {
                self.r[15] = pc.wrapping_add(2);
                if should_exec {
                    let next = self.exec_t16(hw1, pc, in_it);
                    if next == Some(StopReason::HaltLoop(pc)) {
                        return StopReason::HaltLoop(pc);
                    }
                }
            } else {
                let hw2 = self.read16(pc + 2);
                self.r[15] = pc.wrapping_add(4);
                if should_exec {
                    let next = self.exec_t32(hw1, hw2, pc);
                    if next == Some(StopReason::HaltLoop(pc)) {
                        return StopReason::HaltLoop(pc);
                    }
                }
            }
        }
        StopReason::StepLimit
    }

    /// `a + b + C`, setting all four flags.
    fn add_with_carry(&mut self, a: u32, b: u32) -> u32 {
        let sum = u64::from(a) + u64::from(b) + u64::from(self.c);
        let res = sum as u32;
        self.n = res >> 31 != 0;
        self.z = res == 0;
        self.c = sum >> 32 != 0;
        self.v = ((a ^ res) & (b ^ res)) >> 31 != 0;
        res
    }

    fn exec_t16(&mut self, hw: u16, pc: u32, in_it: bool) -> Option<StopReason> {
        let set_add_flags = |vm: &mut Self, a: u32, b: u32, carry_in: u32| -> u32 {
            let sum64 = u64::from(a) + u64::from(b) + u64::from(carry_in);
            let res = sum64 as u32;
            let signed_sum = (a as i32 as i64) + (b as i32 as i64) + i64::from(carry_in);
            vm.n = (res & 0x8000_0000) != 0;
            vm.z = res == 0;
            vm.c = (sum64 >> 32) != 0;
            vm.v = signed_sum < i64::from(i32::MIN) || signed_sum > i64::from(i32::MAX);
            res
        };
        match hw {
            0xBF00 | 0xBF10 | 0xBF20 | 0xBF30 | 0xBF40 => {} // NOP / YIELD / WFE / WFI / SEV
            _ if (hw & 0xFF00) == 0xBF00 && (hw & 0x000F) != 0 => {
                // T1 IT{x{y{z}}} firstcond
                self.it_state = (hw & 0xFF) as u8;
            }
            _ if matches!(hw & 0xFFC0, 0x4140 | 0x4180) => {
                // T1 ADCS / SBCS Rdn, Rm
                let (rm, rd) = (((hw >> 3) & 7) as usize, (hw & 7) as usize);
                let b = self.r[rm];
                let b = if hw & 0xFFC0 == 0x4140 { b } else { !b };
                self.r[rd] = self.add_with_carry(self.r[rd], b);
            }
            0xB672 => self.primask = true,  // CPSID i
            0xB662 => self.primask = false, // CPSIE i
            _ if (hw & 0xE000) == 0x0000 && (hw & 0xF800) != 0x1800 => {
                // T1 LSLS / LSRS / ASRS Rd, Rm, #imm5
                let op = (hw >> 11) & 3;
                let imm5 = u32::from((hw >> 6) & 0x1F);
                let rm = ((hw >> 3) & 7) as usize;
                let rd = (hw & 7) as usize;
                let v = self.r[rm];
                let (res, c_out) = match op {
                    0 => {
                        if imm5 == 0 {
                            (v, self.c)
                        } else {
                            (v << imm5, ((v >> (32 - imm5)) & 1) != 0)
                        }
                    }
                    1 => {
                        let sh = if imm5 == 0 { 32 } else { imm5 };
                        if sh == 32 {
                            (0, (v >> 31) != 0)
                        } else {
                            (v >> sh, ((v >> (sh - 1)) & 1) != 0)
                        }
                    }
                    _ => {
                        let sh = if imm5 == 0 { 32 } else { imm5 };
                        if sh == 32 {
                            let s = (v as i32) >> 31;
                            (s as u32, (v >> 31) != 0)
                        } else {
                            (((v as i32) >> sh) as u32, ((v >> (sh - 1)) & 1) != 0)
                        }
                    }
                };
                self.r[rd] = res;
                if !in_it {
                    self.n = (res & 0x8000_0000) != 0;
                    self.z = res == 0;
                    self.c = c_out;
                }
            }
            _ if (hw & 0xF800) == 0x1800 => {
                // T1 ADDS/SUBS Rd, Rn, Rm/#imm3
                let op = (hw >> 9) & 3;
                let arg = (hw >> 6) & 7;
                let rn = ((hw >> 3) & 7) as usize;
                let rd = (hw & 7) as usize;
                let a = self.r[rn];
                let b = if (op & 2) == 0 {
                    self.r[arg as usize]
                } else {
                    u32::from(arg)
                };
                let is_sub = (op & 1) != 0;
                let res = if is_sub {
                    if !in_it {
                        self.set_cmp_flags(a, b);
                    }
                    a.wrapping_sub(b)
                } else if !in_it {
                    set_add_flags(self, a, b, 0)
                } else {
                    a.wrapping_add(b)
                };
                self.r[rd] = res;
            }
            _ if (hw & 0xF800) == 0x2000 => {
                // T1 MOVS Rd, #imm8 (inside IT block: MOV<c> Rd, #imm8, does not update flags)
                let rd = ((hw >> 8) & 7) as usize;
                let imm8 = u32::from(hw & 0xFF);
                self.r[rd] = imm8;
                if !in_it {
                    self.n = false;
                    self.z = imm8 == 0;
                }
            }
            _ if (hw & 0xF800) == 0x2800 => {
                // T1 CMP Rn, #imm8
                let rn = ((hw >> 8) & 7) as usize;
                let imm8 = u32::from(hw & 0xFF);
                self.set_cmp_flags(self.r[rn], imm8);
            }
            _ if (hw & 0xF000) == 0x3000 => {
                // T2 ADDS/SUBS Rdn, #imm8
                let is_sub = (hw & 0x0800) != 0;
                let rd = ((hw >> 8) & 7) as usize;
                let imm8 = u32::from(hw & 0xFF);
                let a = self.r[rd];
                let res = if is_sub {
                    if !in_it {
                        self.set_cmp_flags(a, imm8);
                    }
                    a.wrapping_sub(imm8)
                } else if !in_it {
                    set_add_flags(self, a, imm8, 0)
                } else {
                    a.wrapping_add(imm8)
                };
                self.r[rd] = res;
            }
            _ if (hw & 0xFC00) == 0x4000 => {
                // T1 data-processing register ops (ANDS, EORS, LSLS, LSRS, ASRS, ADCS, TST, CMP, ORRS, MULS, MVNS)
                let op = (hw >> 6) & 0xF;
                let rm = ((hw >> 3) & 7) as usize;
                let rd = (hw & 7) as usize;
                let a = self.r[rd];
                let b = self.r[rm];
                match op {
                    0x0 => {
                        let res = a & b;
                        self.r[rd] = res;
                        if !in_it {
                            self.n = (res & 0x8000_0000) != 0;
                            self.z = res == 0;
                        }
                    }
                    0x1 => {
                        let res = a ^ b;
                        self.r[rd] = res;
                        if !in_it {
                            self.n = (res & 0x8000_0000) != 0;
                            self.z = res == 0;
                        }
                    }
                    0x2 => {
                        let sh = b & 0xFF;
                        let (res, c_out) = if sh == 0 {
                            (a, self.c)
                        } else if sh < 32 {
                            (a << sh, ((a >> (32 - sh)) & 1) != 0)
                        } else if sh == 32 {
                            (0, (a & 1) != 0)
                        } else {
                            (0, false)
                        };
                        self.r[rd] = res;
                        if !in_it {
                            self.n = (res & 0x8000_0000) != 0;
                            self.z = res == 0;
                            self.c = c_out;
                        }
                    }
                    0x3 => {
                        let sh = b & 0xFF;
                        let (res, c_out) = if sh == 0 {
                            (a, self.c)
                        } else if sh < 32 {
                            (a >> sh, ((a >> (sh - 1)) & 1) != 0)
                        } else if sh == 32 {
                            (0, (a >> 31) != 0)
                        } else {
                            (0, false)
                        };
                        self.r[rd] = res;
                        if !in_it {
                            self.n = (res & 0x8000_0000) != 0;
                            self.z = res == 0;
                            self.c = c_out;
                        }
                    }
                    0x4 => {
                        let sh = b & 0xFF;
                        let (res, c_out) = if sh == 0 {
                            (a, self.c)
                        } else if sh < 32 {
                            (((a as i32) >> sh) as u32, ((a >> (sh - 1)) & 1) != 0)
                        } else {
                            let s = (a as i32) >> 31;
                            (s as u32, (a >> 31) != 0)
                        };
                        self.r[rd] = res;
                        if !in_it {
                            self.n = (res & 0x8000_0000) != 0;
                            self.z = res == 0;
                            self.c = c_out;
                        }
                    }
                    0x5 => {
                        let cin = u32::from(self.c);
                        let res = if !in_it {
                            set_add_flags(self, a, b, cin)
                        } else {
                            a.wrapping_add(b).wrapping_add(cin)
                        };
                        self.r[rd] = res;
                    }
                    0x8 => {
                        let res = a & b;
                        self.n = (res & 0x8000_0000) != 0;
                        self.z = res == 0;
                    }
                    0xA => {
                        self.set_cmp_flags(a, b);
                    }
                    0xC => {
                        let res = a | b;
                        self.r[rd] = res;
                        if !in_it {
                            self.n = (res & 0x8000_0000) != 0;
                            self.z = res == 0;
                        }
                    }
                    0xD => {
                        let res = a.wrapping_mul(b);
                        self.r[rd] = res;
                        if !in_it {
                            self.n = (res & 0x8000_0000) != 0;
                            self.z = res == 0;
                        }
                    }
                    0xF => {
                        let res = !b;
                        self.r[rd] = res;
                        if !in_it {
                            self.n = (res & 0x8000_0000) != 0;
                            self.z = res == 0;
                        }
                    }
                    _ => panic!(
                        "ThumbVm: unimplemented T16 ALU op 0x{op:X} (hw=0x{hw:04X}) at PC=0x{pc:08X}"
                    ),
                }
            }
            _ if (hw & 0xFF00) == 0x4400 => {
                // T2 ADD Rdn, Rm (no flags)
                let rd = ((((hw >> 7) & 1) << 3) | (hw & 7)) as usize;
                let rm = ((hw >> 3) & 0xF) as usize;
                self.r[rd] = self.r[rd].wrapping_add(self.r[rm]);
            }
            _ if (hw & 0xFF00) == 0x4500 => {
                // T2 CMP Rn, Rm
                let rn = ((((hw >> 7) & 1) << 3) | (hw & 7)) as usize;
                let rm = ((hw >> 3) & 0xF) as usize;
                self.set_cmp_flags(self.r[rn], self.r[rm]);
            }
            _ if (hw & 0xFF00) == 0x4600 => {
                // MOV Rd, Rm
                let rd = (((hw >> 7) & 1) << 3) | (hw & 7);
                let rm = (hw >> 3) & 0xF;
                self.r[rd as usize] = self.r[rm as usize];
            }
            _ if (hw & 0xF000) == 0x5000 => {
                // T1 register-offset LDR/STR/LDRH/STRH/LDRB/STRB/LDRSH/LDRSB Rt, [Rn, Rm]
                let op = (hw >> 9) & 7;
                let rm = ((hw >> 6) & 7) as usize;
                let rn = ((hw >> 3) & 7) as usize;
                let rt = (hw & 7) as usize;
                let addr = self.r[rn].wrapping_add(self.r[rm]);
                match op {
                    0 => self.write32(addr, self.r[rt]),
                    1 => self.write16(addr, self.r[rt] as u16),
                    2 => self.write8(addr, self.r[rt] as u8),
                    3 => self.r[rt] = (self.read8(addr) as i8) as i32 as u32,
                    4 => self.r[rt] = self.read32(addr),
                    5 => self.r[rt] = u32::from(self.read16(addr)),
                    6 => self.r[rt] = u32::from(self.read8(addr)),
                    _ => self.r[rt] = (self.read16(addr) as i16) as i32 as u32,
                }
            }
            _ if (hw & 0xE000) == 0x6000 => {
                // T1 LDR/STR/LDRB/STRB Rt, [Rn, #imm5]
                let is_byte = (hw & 0x1000) != 0;
                let is_load = (hw & 0x0800) != 0;
                let imm5 = u32::from((hw >> 6) & 0x1F);
                let rn = ((hw >> 3) & 7) as usize;
                let rt = (hw & 7) as usize;
                let off = if is_byte { imm5 } else { imm5 << 2 };
                let addr = self.r[rn].wrapping_add(off);
                match (is_byte, is_load) {
                    (false, false) => self.write32(addr, self.r[rt]),
                    (false, true) => self.r[rt] = self.read32(addr),
                    (true, false) => self.write8(addr, self.r[rt] as u8),
                    (true, true) => self.r[rt] = u32::from(self.read8(addr)),
                }
            }
            _ if (hw & 0xF000) == 0x8000 => {
                // T1 LDRH/STRH Rt, [Rn, #imm5*2]
                let is_load = (hw & 0x0800) != 0;
                let imm5 = u32::from((hw >> 6) & 0x1F);
                let rn = ((hw >> 3) & 7) as usize;
                let rt = (hw & 7) as usize;
                let addr = self.r[rn].wrapping_add(imm5 << 1);
                if is_load {
                    self.r[rt] = u32::from(self.read16(addr));
                } else {
                    self.write16(addr, self.r[rt] as u16);
                }
            }
            _ if (hw & 0xF000) == 0x9000 => {
                // T2 LDR/STR Rt, [SP, #imm8*4]
                let is_load = (hw & 0x0800) != 0;
                let rt = ((hw >> 8) & 7) as usize;
                let imm8 = u32::from(hw & 0xFF);
                let addr = self.r[13].wrapping_add(imm8 << 2);
                if is_load {
                    self.r[rt] = self.read32(addr);
                } else {
                    self.write32(addr, self.r[rt]);
                }
            }
            _ if (hw & 0xF000) == 0xD000 && (hw & 0x0F00) < 0x0E00 => {
                // T1 B<cc>.N label
                let cond = (hw >> 8) & 0xF;
                if self.cond_passed(cond) {
                    let off = (i32::from((hw & 0xFF) as i8)) << 1;
                    let target = pc.wrapping_add(4).wrapping_add(off as u32);
                    self.r[15] = target;
                    if target == pc {
                        return Some(StopReason::HaltLoop(pc));
                    }
                }
            }
            _ if (hw & 0xF800) == 0xE000 => {
                // T2 B.N label
                let imm11 = i32::from(hw & 0x7FF);
                let signed = if (imm11 & 0x400) != 0 {
                    imm11 | !0x7FF
                } else {
                    imm11
                };
                let target = pc.wrapping_add(4).wrapping_add((signed << 1) as u32);
                self.r[15] = target;
                if target == pc {
                    return Some(StopReason::HaltLoop(pc));
                }
            }
            _ if (hw & 0xF800) == 0xC000 => {
                // T1 STMIA Rn!, {r0-r7}
                let rn = ((hw >> 8) & 7) as usize;
                let mask = hw & 0x00FF;
                let mut addr = self.r[rn];
                for reg in 0..8 {
                    if (mask & (1 << reg)) != 0 {
                        self.write32(addr, self.r[reg]);
                        addr = addr.wrapping_add(4);
                    }
                }
                self.r[rn] = addr;
            }
            _ if (hw & 0xF800) == 0xC800 => {
                // T1 LDMIA Rn{!}, {r0-r7}
                let rn = ((hw >> 8) & 7) as usize;
                let mask = hw & 0x00FF;
                let mut addr = self.r[rn];
                for reg in 0..8 {
                    if (mask & (1 << reg)) != 0 {
                        self.r[reg] = self.read32(addr);
                        addr = addr.wrapping_add(4);
                    }
                }
                if (mask & (1 << rn)) == 0 {
                    self.r[rn] = addr;
                }
            }
            _ if (hw & 0xFE00) == 0xB400 => {
                // T1 PUSH {r0-r7, lr}
                let mask = (hw & 0x00FF) | (((hw >> 8) & 1) << 14);
                let count = mask.count_ones();
                self.r[13] = self.r[13].wrapping_sub(count * 4);
                let mut addr = self.r[13];
                for reg in 0..16 {
                    if (mask & (1 << reg)) != 0 {
                        self.write32(addr, self.r[reg]);
                        addr += 4;
                    }
                }
            }
            _ if (hw & 0xFE00) == 0xBC00 => {
                // T1 POP {r0-r7, pc}
                let mask = (hw & 0x00FF) | (((hw >> 8) & 1) << 15);
                let mut addr = self.r[13];
                let mut loaded_pc: Option<u32> = None;
                for reg in 0..16 {
                    if (mask & (1 << reg)) != 0 {
                        let v = self.read32(addr);
                        addr += 4;
                        if reg == 15 {
                            loaded_pc = Some(v);
                        } else {
                            self.r[reg] = v;
                        }
                    }
                }
                self.r[13] = addr;
                if let Some(target) = loaded_pc {
                    if (target & 0xF000_0000) == 0xF000_0000 {
                        self.exception_return();
                    } else {
                        assert_eq!(
                            target & 1,
                            1,
                            "ThumbVm: T1 POP {{pc}} target 0x{target:08X} missing Thumb bit 0 (INVSTATE)"
                        );
                        self.r[15] = target & !1;
                    }
                }
            }
            _ if (hw & 0xFF87) == 0x4700 => {
                // BX Rm
                let rm = ((hw >> 3) & 0xF) as usize;
                let target = self.r[rm];
                if (target & 0xF000_0000) == 0xF000_0000 {
                    self.exception_return();
                } else {
                    assert_eq!(
                        target & 1,
                        1,
                        "ThumbVm: BX target 0x{target:08X} missing Thumb bit 0 (INVSTATE)"
                    );
                    self.r[15] = target & !1;
                }
            }
            _ if (hw & 0xFF87) == 0x4780 => {
                // BLX Rm
                let rm = ((hw >> 3) & 0xF) as usize;
                let target = self.r[rm];
                assert_eq!(
                    target & 1,
                    1,
                    "ThumbVm: BLX target 0x{target:08X} missing Thumb bit 0 (INVSTATE)"
                );
                self.r[14] = self.r[15] | 1;
                self.r[15] = target & !1;
            }
            _ if (hw & 0xFF00) == 0xB200 => {
                let rd = (hw & 7) as usize;
                let rm = ((hw >> 3) & 7) as usize;
                let v = self.r[rm];
                self.r[rd] = match (hw >> 6) & 3 {
                    0 => (v as i16) as i32 as u32, // SXTH
                    1 => (v as i8) as i32 as u32,  // SXTB
                    2 => v & 0xFFFF,               // UXTH
                    _ => v & 0xFF,                 // UXTB
                };
            }
            _ => panic!("ThumbVm: unimplemented T16 opcode 0x{hw:04X} at PC=0x{pc:08X}"),
        }
        None
    }

    fn exec_t32(&mut self, hw1: u16, hw2: u16, pc: u32) -> Option<StopReason> {
        // DSB / DMB / ISB memory barriers
        if hw1 == 0xF3BF && (hw2 == 0x8F4F || hw2 == 0x8F5F || hw2 == 0x8F6F) {
            return None;
        }
        // T3 PUSH (STR Rt, [SP, #-4]!)
        if hw1 == 0xF84D && (hw2 & 0x0FFF) == 0x0D04 {
            let rt = ((hw2 >> 12) & 0xF) as usize;
            self.r[13] = self.r[13].wrapping_sub(4);
            self.write32(self.r[13], self.r[rt]);
            return None;
        }
        // T3 POP (LDR Rt, [SP], #4)
        if hw1 == 0xF85D && (hw2 & 0x0FFF) == 0x0B04 {
            let rt = ((hw2 >> 12) & 0xF) as usize;
            let v = self.read32(self.r[13]);
            self.r[13] = self.r[13].wrapping_add(4);
            if rt == 15 {
                if (v & 0xF000_0000) == 0xF000_0000 {
                    self.exception_return();
                } else {
                    assert_eq!(v & 1, 1, "ThumbVm: T3 POP {{pc}} missing Thumb bit 0");
                    self.r[15] = v & !1;
                }
            } else {
                self.r[rt] = v;
            }
            return None;
        }
        // T2 STMIA.W Rn{!}, {reglist}
        if (hw1 & 0xFFD0) == 0xE880 {
            let rn = (hw1 & 0x0F) as usize;
            let writeback = (hw1 & 0x0020) != 0;
            let mut addr = self.r[rn];
            for reg in 0..16 {
                if (hw2 & (1 << reg)) != 0 {
                    self.write32(addr, self.r[reg]);
                    addr = addr.wrapping_add(4);
                }
            }
            if writeback {
                self.r[rn] = addr;
            }
            return None;
        }
        // T2 LDMIA.W Rn{!}, {reglist} (excluding POP SP! handled above)
        if (hw1 & 0xFFD0) == 0xE890 && hw1 != 0xE8BD {
            let rn = (hw1 & 0x0F) as usize;
            let writeback = (hw1 & 0x0020) != 0;
            let mut addr = self.r[rn];
            for reg in 0..15 {
                if (hw2 & (1 << reg)) != 0 {
                    self.r[reg] = self.read32(addr);
                    addr = addr.wrapping_add(4);
                }
            }
            if writeback && (hw2 & (1 << rn)) == 0 {
                self.r[rn] = addr;
            }
            return None;
        }
        // PUSH (T2 STMDB SP!, {reglist}) — ARMv8-M requires >= 2 registers
        if hw1 == 0xE92D {
            let count = hw2.count_ones();
            assert!(
                count >= 2,
                "ThumbVm: UNPREDICTABLE 1-register T2 PUSH.W (mask=0x{hw2:04X}) at PC=0x{pc:08X}"
            );
            self.r[13] = self.r[13].wrapping_sub(count * 4);
            let mut addr = self.r[13];
            for reg in 0..16 {
                if (hw2 & (1 << reg)) != 0 {
                    self.write32(addr, self.r[reg]);
                    addr += 4;
                }
            }
            return None;
        }
        // POP (T2 LDMIA SP!, {reglist}) — ARMv8-M requires >= 2 registers
        if hw1 == 0xE8BD {
            assert!(
                hw2.count_ones() >= 2,
                "ThumbVm: UNPREDICTABLE 1-register T2 POP.W (mask=0x{hw2:04X}) at PC=0x{pc:08X}"
            );
            let mut addr = self.r[13];
            let mut loaded_pc: Option<u32> = None;
            for reg in 0..16 {
                if (hw2 & (1 << reg)) != 0 {
                    let v = self.read32(addr);
                    addr += 4;
                    if reg == 15 {
                        loaded_pc = Some(v);
                    } else {
                        self.r[reg] = v;
                    }
                }
            }
            self.r[13] = addr;
            if let Some(target) = loaded_pc {
                if (target & 0xF000_0000) == 0xF000_0000 {
                    self.exception_return();
                } else {
                    assert_eq!(
                        target & 1,
                        1,
                        "ThumbVm: T2 POP {{pc}} target 0x{target:08X} missing Thumb bit 0 (INVSTATE)"
                    );
                    self.r[15] = target & !1;
                }
            }
            return None;
        }
        // T3 post-increment LDR/LDRH/LDRB/LDRSH/LDRSB/STR/STRH/STRB Rt, [Rn], #imm8 (#291)
        if (hw1 & 0xFE80) == 0xF800 && (hw2 & 0x0F00) == 0x0B00 {
            let is_signed = (hw1 & 0x0100) != 0;
            let op = (hw1 >> 4) & 0x7;
            let rn = (hw1 & 0xF) as usize;
            let rt = ((hw2 >> 12) & 0xF) as usize;
            let imm8 = (hw2 & 0xFF) as u32;
            let addr = self.r[rn];
            match (is_signed, op) {
                (false, 0x5) => self.r[rt] = self.read32(addr),
                (false, 0x3) => self.r[rt] = u32::from(self.read16(addr)),
                (false, 0x1) => self.r[rt] = u32::from(self.read8(addr)),
                (true, 0x3) => self.r[rt] = (self.read16(addr) as i16) as i32 as u32,
                (true, 0x1) => self.r[rt] = (self.read8(addr) as i8) as i32 as u32,
                (false, 0x4) => self.write32(addr, self.r[rt]),
                (false, 0x2) => self.write16(addr, self.r[rt] as u16),
                (false, 0x0) => self.write8(addr, self.r[rt] as u8),
                _ => panic!("ThumbVm: unsupported T3 post-inc op signed={is_signed} op={op}"),
            }
            self.r[rn] = addr.wrapping_add(imm8);
            return None;
        }
        // T2 register-offset LDR/LDRH/LDRB/LDRSH/LDRSB/STR/STRH/STRB Rt, [Rn, Rm, LSL #imm2]
        if (hw1 & 0xFE80) == 0xF800 && (hw2 & 0x0FC0) == 0 {
            let is_signed = (hw1 & 0x0100) != 0;
            let op = (hw1 >> 4) & 0x7;
            let rn = (hw1 & 0xF) as usize;
            let rt = ((hw2 >> 12) & 0xF) as usize;
            let shift = ((hw2 >> 4) & 0x3) as u32;
            let rm = (hw2 & 0xF) as usize;
            let addr = self.r[rn].wrapping_add(self.r[rm].wrapping_shl(shift));
            match (is_signed, op) {
                (false, 0x5) => self.r[rt] = self.read32(addr),
                (false, 0x3) => self.r[rt] = u32::from(self.read16(addr)),
                (false, 0x1) => self.r[rt] = u32::from(self.read8(addr)),
                (true, 0x3) => self.r[rt] = (self.read16(addr) as i16) as i32 as u32,
                (true, 0x1) => self.r[rt] = (self.read8(addr) as i8) as i32 as u32,
                (false, 0x4) => self.write32(addr, self.r[rt]),
                (false, 0x2) => self.write16(addr, self.r[rt] as u16),
                (false, 0x0) => self.write8(addr, self.r[rt] as u8),
                _ => panic!("ThumbVm: unsupported T2 reg-offset op signed={is_signed} op={op}"),
            }
            return None;
        }
        // MOVW / MOVT
        if (hw1 & 0xFB70) == 0xF240 && (hw2 & 0x8000) == 0 {
            let is_movt = (hw1 & 0x0080) != 0;
            let i = ((hw1 >> 10) & 1) as u32;
            let imm4 = (hw1 & 0xF) as u32;
            let imm3 = ((hw2 >> 12) & 0x7) as u32;
            let rd = ((hw2 >> 8) & 0xF) as usize;
            let imm8 = (hw2 & 0xFF) as u32;
            let imm16 = (imm4 << 12) | (i << 11) | (imm3 << 8) | imm8;
            if is_movt {
                self.r[rd] = (self.r[rd] & 0x0000_FFFF) | (imm16 << 16);
            } else {
                self.r[rd] = imm16;
            }
            return None;
        }
        // ADDW / SUBW (T4 12-bit imm)
        if ((hw1 & 0xFBF0) == 0xF200 || (hw1 & 0xFBF0) == 0xF2A0) && (hw2 & 0x8000) == 0 {
            let is_sub = (hw1 & 0x00F0) == 0x00A0;
            let rn = (hw1 & 0xF) as usize;
            let i = ((hw1 >> 10) & 1) as u32;
            let imm3 = ((hw2 >> 12) & 0x7) as u32;
            let rd = ((hw2 >> 8) & 0xF) as usize;
            let imm8 = (hw2 & 0xFF) as u32;
            let imm12 = (i << 11) | (imm3 << 8) | imm8;
            self.r[rd] = if is_sub {
                self.r[rn].wrapping_sub(imm12)
            } else {
                self.r[rn].wrapping_add(imm12)
            };
            return None;
        }
        // LDR/STR [Rn, #imm12]
        if (hw1 & 0xFE00) == 0xF800 {
            let rn = (hw1 & 0xF) as usize;
            let rt = ((hw2 >> 12) & 0xF) as usize;
            let imm12 = (hw2 & 0xFFF) as u32;
            let addr = self.r[rn].wrapping_add(imm12);
            match hw1 & 0xFFF0 {
                0xF8D0 => self.r[rt] = self.read32(addr),
                0xF8B0 => self.r[rt] = self.read16(addr) as u32,
                0xF890 => self.r[rt] = self.read8(addr) as u32,
                0xF9B0 => self.r[rt] = (self.read16(addr) as i16) as i32 as u32,
                0xF990 => self.r[rt] = (self.read8(addr) as i8) as i32 as u32,
                0xF8C0 => self.write32(addr, self.r[rt]),
                0xF8A0 => self.write16(addr, self.r[rt] as u16),
                0xF880 => self.write8(addr, self.r[rt] as u8),
                _ => panic!("ThumbVm: unimplemented LDR/STR 0x{hw1:04X} 0x{hw2:04X}"),
            }
            return None;
        }
        // Branches: B.W (T4), BL (T1), B<cc>.W (T3)
        if (hw1 & 0xF800) == 0xF000 && (hw2 & 0x8000) != 0 {
            let bit12 = (hw2 & 0x1000) != 0;
            if bit12 {
                // B.W or BL
                let is_bl = (hw2 & 0x4000) != 0;
                let s = ((hw1 >> 10) & 1) as u32;
                let j1 = ((hw2 >> 13) & 1) as u32;
                let j2 = ((hw2 >> 11) & 1) as u32;
                let i1 = (!(j1 ^ s)) & 1;
                let i2 = (!(j2 ^ s)) & 1;
                let imm10 = (hw1 & 0x3FF) as u32;
                let imm11 = (hw2 & 0x7FF) as u32;
                let raw = (s << 24) | (i1 << 23) | (i2 << 22) | (imm10 << 12) | (imm11 << 1);
                let disp = ((raw as i32) << 7) >> 7;
                let target = (pc as i64 + 4 + disp as i64) as u32;
                if is_bl {
                    self.r[14] = (pc + 4) | 1;
                    self.r[15] = target;
                } else {
                    self.r[15] = target;
                    if target == pc {
                        return Some(StopReason::HaltLoop(pc));
                    }
                }
                return None;
            } else {
                // B<cc>.W (T3)
                let cond = (hw1 >> 6) & 0xF;
                if self.cond_passed(cond) {
                    let s = ((hw1 >> 10) & 1) as u32;
                    let j1 = ((hw2 >> 13) & 1) as u32;
                    let j2 = ((hw2 >> 11) & 1) as u32;
                    let imm6 = (hw1 & 0x3F) as u32;
                    let imm11 = (hw2 & 0x7FF) as u32;
                    let raw = (s << 20) | (j2 << 19) | (j1 << 18) | (imm6 << 12) | (imm11 << 1);
                    let disp = ((raw as i32) << 11) >> 11;
                    self.r[15] = (pc as i64 + 4 + disp as i64) as u32;
                }
                return None;
            }
        }
        // TBB [Rn, Rm] (T1): 1110 1000 1101 Rn | 1111 0000 0000 Rm (#653)
        if (hw1 & 0xFFF0) == 0xE8D0 && (hw2 & 0xFFF0) == 0xF000 {
            let rn = (hw1 & 0xF) as usize;
            let rm = (hw2 & 0xF) as usize;
            let base = if rn == 15 {
                pc.wrapping_add(4)
            } else {
                self.r[rn]
            };
            let off = u32::from(self.read8(base.wrapping_add(self.r[rm])));
            self.r[15] = pc.wrapping_add(4).wrapping_add(off * 2);
            return None;
        }
        // Data processing (modified immediate): AND/ORR/EOR/ADD/SUB/SUBS/CMP/RSB (#291)
        if (hw1 & 0xFBE0) == 0xF000
            || (hw1 & 0xFBE0) == 0xF040
            || (hw1 & 0xFBE0) == 0xF080
            || (hw1 & 0xFBF0) == 0xF100
            || (hw1 & 0xFBF0) == 0xF1A0
            || (hw1 & 0xFBF0) == 0xF1B0
            || (hw1 & 0xFBF0) == 0xF1C0
            || (hw1 & 0xFBF0) == 0xF1D0
        {
            let rn = (hw1 & 0xF) as usize;
            let rd = ((hw2 >> 8) & 0xF) as usize;
            let imm12 = (((hw1 >> 10) & 1) << 11) | (((hw2 >> 12) & 0x7) << 8) | (hw2 & 0xFF);
            let imm = decode_thumb_mod_imm(imm12);
            match hw1 & 0xFBF0 {
                0xF000 => self.r[rd] = self.r[rn] & imm,
                0xF010 => {
                    let res = self.r[rn] & imm;
                    self.n = (res & 0x8000_0000) != 0;
                    self.z = res == 0;
                    if rd != 15 {
                        self.r[rd] = res;
                    }
                }
                0xF040 => self.r[rd] = self.r[rn] | imm,
                0xF080 => self.r[rd] = self.r[rn] ^ imm,
                0xF100 => self.r[rd] = self.r[rn].wrapping_add(imm),
                0xF1A0 => self.r[rd] = self.r[rn].wrapping_sub(imm),
                0xF1B0 => {
                    let lhs = self.r[rn];
                    self.set_cmp_flags(lhs, imm);
                    if rd != 15 {
                        self.r[rd] = lhs.wrapping_sub(imm);
                    }
                }
                0xF1D0 => {
                    let rhs = self.r[rn];
                    self.set_cmp_flags(imm, rhs);
                    self.r[rd] = imm.wrapping_sub(rhs);
                }
                0xF1C0 => self.r[rd] = imm.wrapping_sub(self.r[rn]),
                _ => panic!("ThumbVm: unimplemented DP-imm 0x{hw1:04X} 0x{hw2:04X}"),
            }
            return None;
        }
        // Data processing (shifted register): ADD/SUB/SUBS/CMP/AND/ORR/EOR/MVN/shift-imm
        if (hw1 & 0xFE00) == 0xEA00 {
            let rn = (hw1 & 0xF) as usize;
            let rd = ((hw2 >> 8) & 0xF) as usize;
            let rm = (hw2 & 0xF) as usize;
            let imm3 = ((hw2 >> 12) & 0x7) as u32;
            let imm2 = ((hw2 >> 6) & 0x3) as u32;
            let sh = (imm3 << 2) | imm2;
            let stype = (hw2 >> 4) & 3;
            let shifted_rm = if sh == 0 {
                self.r[rm]
            } else {
                match stype {
                    0 => self.r[rm].wrapping_shl(sh),
                    1 => self.r[rm].wrapping_shr(sh),
                    2 => ((self.r[rm] as i32).wrapping_shr(sh)) as u32,
                    _ => self.r[rm].rotate_right(sh),
                }
            };
            match hw1 & 0xFFF0 {
                0xEB00 => self.r[rd] = self.r[rn].wrapping_add(shifted_rm),
                0xEB10 => {
                    let lhs = self.r[rn];
                    let sum = u64::from(lhs) + u64::from(shifted_rm);
                    let res = sum as u32;
                    self.n = (res & 0x8000_0000) != 0;
                    self.z = res == 0;
                    self.c = sum > 0xFFFF_FFFF;
                    self.v = ((lhs ^ res) & (shifted_rm ^ res) & 0x8000_0000) != 0;
                    if rd != 15 {
                        self.r[rd] = res;
                    }
                }
                0xEB40 => {
                    let carry = u32::from(self.c);
                    self.r[rd] = self.r[rn].wrapping_add(shifted_rm).wrapping_add(carry);
                }
                0xEB50 | 0xEB70 => {
                    let rhs = if hw1 & 0xFFF0 == 0xEB50 {
                        shifted_rm
                    } else {
                        !shifted_rm
                    };
                    self.r[rd] = self.add_with_carry(self.r[rn], rhs);
                }
                0xEBA0 => self.r[rd] = self.r[rn].wrapping_sub(shifted_rm),
                0xEBB0 => {
                    let lhs = self.r[rn];
                    self.set_cmp_flags(lhs, shifted_rm);
                    if rd != 15 {
                        self.r[rd] = lhs.wrapping_sub(shifted_rm);
                    }
                }
                0xEA00 => self.r[rd] = self.r[rn] & shifted_rm,
                0xEA10 => {
                    let res = self.r[rn] & shifted_rm;
                    self.n = (res & 0x8000_0000) != 0;
                    self.z = res == 0;
                    if rd != 15 {
                        self.r[rd] = res;
                    }
                }
                0xEA40 if rn == 15 => self.r[rd] = shifted_rm,
                0xEA40 => self.r[rd] = self.r[rn] | shifted_rm,
                0xEA60 => self.r[rd] = !shifted_rm,
                0xEA80 => self.r[rd] = self.r[rn] ^ shifted_rm,
                0xEAC0 => {
                    // PKHBT (T=0, LSL) / PKHTB (T=1, ASR)
                    let tb = (hw2 >> 5) & 1;
                    let imm5 = (((hw2 >> 12) & 7) << 2) | ((hw2 >> 6) & 3);
                    if tb == 0 {
                        let op2 = self.r[rm].wrapping_shl(imm5 as u32);
                        self.r[rd] = (self.r[rn] & 0xFFFF) | (op2 & 0xFFFF_0000);
                    } else {
                        let sh = if imm5 == 0 { 32 } else { imm5 as u32 };
                        let op2 = if sh >= 32 {
                            ((self.r[rm] as i32) >> 31) as u32
                        } else {
                            ((self.r[rm] as i32) >> sh) as u32
                        };
                        self.r[rd] = (self.r[rn] & 0xFFFF_0000) | (op2 & 0xFFFF);
                    }
                }
                0xEBC0 => self.r[rd] = shifted_rm.wrapping_sub(self.r[rn]),
                0xEBD0 => {
                    let res = shifted_rm.wrapping_sub(self.r[rn]);
                    self.set_cmp_flags(shifted_rm, self.r[rn]);
                    self.r[rd] = res;
                }
                _ => panic!("ThumbVm: unimplemented DP-reg 0x{hw1:04X} 0x{hw2:04X}"),
            }
            return None;
        }
        // Register shifts (LSL/LSR/ASR reg)
        if (hw1 & 0xFF80) == 0xFA00 && (hw2 & 0xF0F0) == 0xF000 {
            let rn = (hw1 & 0xF) as usize;
            let rd = ((hw2 >> 8) & 0xF) as usize;
            let rm = (hw2 & 0xF) as usize;
            let sh = self.r[rm] & 0xFF;
            self.r[rd] = match (hw1 >> 4) & 0xF {
                0x0 => {
                    if sh >= 32 {
                        0
                    } else {
                        self.r[rn] << sh
                    }
                }
                0x2 => {
                    if sh >= 32 {
                        0
                    } else {
                        self.r[rn] >> sh
                    }
                }
                0x4 => {
                    if sh >= 32 {
                        if (self.r[rn] as i32) < 0 { u32::MAX } else { 0 }
                    } else {
                        ((self.r[rn] as i32) >> sh) as u32
                    }
                }
                0x6 => self.r[rn].rotate_right(sh & 31),
                _ => panic!("ThumbVm: unimplemented shift 0x{hw1:04X} 0x{hw2:04X}"),
            };
            return None;
        }
        // MUL / MLS / SDIV / UDIV / SMULL / UMULL
        if (hw1 & 0xFF00) == 0xFB00 {
            let rn = (hw1 & 0xF) as usize;
            let rd = ((hw2 >> 8) & 0xF) as usize;
            let rm = (hw2 & 0xF) as usize;
            let ra = ((hw2 >> 12) & 0xF) as usize;
            match (hw1 & 0xFFF0, hw2 & 0x00F0) {
                (0xFB20, 0) => {
                    let x = self.r[rn] as i32;
                    let y = self.r[rm] as i32;
                    let low = (x as i16 as i32) * (y as i16 as i32);
                    let high = (x >> 16) * (y >> 16);
                    let acc = if ra == 15 { 0 } else { self.r[ra] };
                    self.r[rd] = acc.wrapping_add(low.wrapping_add(high) as u32);
                }
                (0xFB00, 0x0000) => {
                    self.r[rd] = self.r[rn].wrapping_mul(self.r[rm]);
                }
                (0xFB00, 0x0010) => {
                    let prod = self.r[rn].wrapping_mul(self.r[rm]);
                    self.r[rd] = self.r[ra].wrapping_sub(prod);
                }
                (0xFB90, 0x00F0) => {
                    let a = self.r[rn] as i32;
                    let b = self.r[rm] as i32;
                    self.r[rd] = if b == 0 { 0 } else { a.wrapping_div(b) as u32 };
                }
                (0xFBB0, 0x00F0) => {
                    let a = self.r[rn];
                    let b = self.r[rm];
                    self.r[rd] = if b == 0 { 0 } else { a / b };
                }
                (0xFB30, 0x0000) => {
                    // SMULWB (Ra=15) / SMLAWB (Ra!=15)
                    let prod = ((self.r[rn] as i32 as i64) * (self.r[rm] as i16 as i64)) >> 16;
                    self.r[rd] = if ra == 15 {
                        prod as u32
                    } else {
                        (self.r[ra] as i32).wrapping_add(prod as i32) as u32
                    };
                }
                (0xFB30, 0x0010) => {
                    // SMULWT (Ra=15) / SMLAWT (Ra!=15)
                    let top = (self.r[rm] >> 16) as i16 as i64;
                    let prod = ((self.r[rn] as i32 as i64) * top) >> 16;
                    self.r[rd] = if ra == 15 {
                        prod as u32
                    } else {
                        (self.r[ra] as i32).wrapping_add(prod as i32) as u32
                    };
                }
                (0xFB50, 0x0000) | (0xFB50, 0x0010) => {
                    // SMMUL{R} (Ra=15) / SMMLA{R} (Ra!=15)
                    let prod = (self.r[rn] as i32 as i64) * (self.r[rm] as i32 as i64);
                    let acc = if ra == 15 {
                        0i64
                    } else {
                        (self.r[ra] as i32 as i64) << 32
                    };
                    let round = if (hw2 & 0x0010) != 0 {
                        0x8000_0000i64
                    } else {
                        0
                    };
                    let sum = acc.wrapping_add(prod).wrapping_add(round);
                    self.r[rd] = ((sum as u64) >> 32) as u32;
                }
                (0xFB80, 0x0000) => {
                    let p = (self.r[rn] as i32 as i64) * (self.r[rm] as i32 as i64);
                    self.r[ra] = p as u32;
                    self.r[rd] = (p >> 32) as u32;
                }
                (0xFBA0, 0x0000) => {
                    let p = (self.r[rn] as u64) * (self.r[rm] as u64);
                    self.r[ra] = p as u32;
                    self.r[rd] = (p >> 32) as u32;
                }
                (0xFBC0, 0x0000) => {
                    // SMLAL RdLo(=ra), RdHi(=rd), Rn, Rm
                    let acc = ((self.r[rd] as u64) << 32) | (self.r[ra] as u64);
                    let p = (acc as i64)
                        .wrapping_add((self.r[rn] as i32 as i64) * (self.r[rm] as i32 as i64));
                    self.r[ra] = p as u32;
                    self.r[rd] = (p >> 32) as u32;
                }
                (0xFBE0, 0x0000) => {
                    // UMLAL RdLo(=ra), RdHi(=rd), Rn, Rm
                    let acc = ((self.r[rd] as u64) << 32) | (self.r[ra] as u64);
                    let p = acc.wrapping_add((self.r[rn] as u64) * (self.r[rm] as u64));
                    self.r[ra] = p as u32;
                    self.r[rd] = (p >> 32) as u32;
                }
                _ => panic!("ThumbVm: unimplemented MUL/DIV 0x{hw1:04X} 0x{hw2:04X}"),
            }
            return None;
        }
        // T32 SXTH (0xFA0F) / UXTH (0xFA1F) / SXTB (0xFA4F) / UXTB (0xFA5F)
        if matches!(hw1, 0xFA0F | 0xFA1F | 0xFA2F | 0xFA4F | 0xFA5F) && (hw2 & 0xF0C0) == 0xF080 {
            let rd = ((hw2 >> 8) & 0xF) as usize;
            let rm = (hw2 & 0xF) as usize;
            let rot = (((hw2 >> 4) & 3) * 8) as u32;
            let v = self.r[rm].rotate_right(rot);
            self.r[rd] = match hw1 {
                0xFA0F => (v as i16) as i32 as u32,
                0xFA1F => v & 0xFFFF,
                0xFA2F => ((v as i8 as i16 as u16) as u32) | (((v >> 16) as i8 as u32) << 16),
                0xFA4F => (v as i8) as i32 as u32,
                _ => v & 0xFF,
            };
            return None;
        }
        // T32 UBFX (0xF3C0) / SBFX (0xF340)
        if ((hw1 & 0xFFF0) == 0xF3C0 || (hw1 & 0xFFF0) == 0xF340) && (hw2 & 0x8020) == 0x0000 {
            let signed = (hw1 & 0x0080) == 0;
            let rn = (hw1 & 0xF) as usize;
            let rd = ((hw2 >> 8) & 0xF) as usize;
            let lsb = ((((hw2 >> 12) & 7) << 2) | ((hw2 >> 6) & 3)) as u32;
            let width = ((hw2 & 0x1F) + 1) as u32;
            let val = self.r[rn];
            self.r[rd] = if signed {
                let sh_l = 32u32.saturating_sub(lsb + width);
                let sh_r = 32u32.saturating_sub(width);
                (((val as i32).wrapping_shl(sh_l)) >> sh_r) as u32
            } else if width >= 32 {
                val >> lsb
            } else {
                (val >> lsb) & ((1u32 << width) - 1)
            };
            return None;
        }
        // T32 SSAT (0xF300/0xF320) / USAT (0xF380/0xF3A0) with optional LSL/ASR shift:
        if (hw1 & 0xFF50) == 0xF300 && (hw2 & 0x8020) == 0x0000 {
            let unsigned = (hw1 & 0x0080) != 0;
            let sh_asr = (hw1 & 0x0020) != 0;
            let rn = (hw1 & 0xF) as usize;
            let rd = ((hw2 >> 8) & 0xF) as usize;
            let sat_imm = (hw2 & 0x1F) as u32;
            let imm5 = (((hw2 >> 12) & 7) << 2) | ((hw2 >> 6) & 3);
            let raw = self.r[rn] as i32 as i64;
            let val = if sh_asr {
                let sh = if imm5 == 0 { 32 } else { imm5 as u32 };
                raw >> sh
            } else {
                raw << (imm5 as u32)
            };
            if unsigned {
                let hi = if sat_imm == 0 {
                    0i64
                } else {
                    (1i64 << sat_imm) - 1
                };
                self.r[rd] = val.clamp(0, hi) as u32;
            } else {
                let bits = sat_imm + 1;
                if bits >= 32 {
                    self.r[rd] = val.clamp(i32::MIN as i64, i32::MAX as i64) as i32 as u32;
                } else {
                    let hi = (1i64 << (bits - 1)) - 1;
                    let lo = -(1i64 << (bits - 1));
                    self.r[rd] = val.clamp(lo, hi) as i32 as u32;
                }
            }
            return None;
        }
        panic!("ThumbVm: unimplemented T32 opcode 0x{hw1:04X} 0x{hw2:04X} at PC=0x{pc:08X}");
    }
}

fn decode_thumb_mod_imm(imm12: u16) -> u32 {
    if (imm12 >> 10) == 0 {
        let imm8 = (imm12 & 0xFF) as u32;
        match (imm12 >> 8) & 3 {
            0 => imm8,
            1 => imm8 | (imm8 << 16),
            2 => (imm8 << 8) | (imm8 << 24),
            _ => imm8.wrapping_mul(0x0101_0101),
        }
    } else {
        let rot = (imm12 >> 7) as u32;
        let unrot = 0x80u32 | ((imm12 & 0x7F) as u32);
        unrot.rotate_right(rot)
    }
}
