//! Self-contained Z80 machine-code E2E verification test for `mdxnt_drv.aun`
//! (and comparison against the hand-written Z80 reference `mdxnt_drv_z80.rel`).

use aun_z80::{CompileOptions, compile_z80, compile_z80_sdasz80};
use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

// ---------------------------------------------------------------------------
// Minimal Mock YM2203 / PC-88 HAL (sdcccall(1))
// ---------------------------------------------------------------------------

const MOCK_HAL_ASM: &str = r#"
        .module mock_hal
        .optsdcc -mz80 sdcccall(1)
        .area   _DATA
        .area   _INITIALIZED
        .area   _INITIALIZER
        .area   _CODE

; void mdxnt_opn_write(uint8_t reg, uint8_t val) -- A = reg, L = val
_mdxnt_opn_write::
        out     (0xF0), a
        ret

; void mdxnt_hw_enable_irq(uint8_t init_tb) -- A = init_tb
_mdxnt_hw_enable_irq::
        out     (0xF1), a
        ret

; void mdxnt_hw_disable_irq(void)
_mdxnt_hw_disable_irq::
        out     (0xF2), a
        ret

; void mdxnt_hw_ack_timer_b(void)
_mdxnt_hw_ack_timer_b::
        out     (0xF3), a
        ret

; void mdxnt_enter_crit(void) -- preserves all regs/flags
_mdxnt_enter_crit::
        out     (0xF4), a
        ret

; void mdxnt_leave_crit(void) -- preserves all regs/flags
_mdxnt_leave_crit::
        out     (0xF5), a
        ret
"#;

#[derive(Debug, Clone)]
struct MockHal {
    regs: [u8; 256],
    last_tb: u8,
    irq_enabled: bool,
    ack_count: u32,
    in_crit: bool,
    opn_writes: Vec<(u8, u8)>,
}

impl Default for MockHal {
    fn default() -> Self {
        Self {
            regs: [0; 256],
            last_tb: 0,
            irq_enabled: false,
            ack_count: 0,
            in_crit: false,
            opn_writes: Vec::new(),
        }
    }
}

impl MockHal {
    fn reset(&mut self) {
        self.regs = [0; 256];
        self.last_tb = 0;
        self.irq_enabled = false;
        self.ack_count = 0;
        self.in_crit = false;
        self.opn_writes.clear();
    }

    fn on_out(&mut self, port: u8, a: u8, l: u8) {
        match port {
            0xF0 => {
                self.regs[a as usize] = l;
                self.opn_writes.push((a, l));
            }
            0xF1 => {
                self.last_tb = a;
                self.irq_enabled = true;
                self.in_crit = false;
            }
            0xF2 => {
                self.irq_enabled = false;
                self.in_crit = false;
            }
            0xF3 => {
                self.ack_count += 1;
            }
            0xF4 => {
                self.in_crit = true;
            }
            0xF5 => {
                self.in_crit = false;
            }
            other => panic!("unexpected Z80 OUT port 0x{other:02X} (A=0x{a:02X}, L=0x{l:02X})"),
        }
    }

    /// Filters out Timer-B ack writes (0x27 <- 0x3A) if needed, or returns all OPN writes.
    fn filtered_opn_writes(&self) -> Vec<(u8, u8)> {
        self.opn_writes
            .iter()
            .copied()
            .filter(|&(r, v)| !(r == 0x27 && v == 0x3A))
            .collect()
    }
}

// ---------------------------------------------------------------------------
// Clean, Accurate Z80 CPU Interpreter (64 KB RAM)
// ---------------------------------------------------------------------------

const FLAG_C: u8 = 0x01;
const FLAG_N: u8 = 0x02;
const FLAG_PV: u8 = 0x04;
const FLAG_X: u8 = 0x08;
const FLAG_H: u8 = 0x10;
const FLAG_Y: u8 = 0x20;
const FLAG_Z: u8 = 0x40;
const FLAG_S: u8 = 0x80;

#[inline]
fn parity_even(v: u8) -> bool {
    v.count_ones() % 2 == 0
}

#[derive(Clone, Copy)]
enum IndexMode {
    Hl,
    Ix,
    Iy,
}

struct Z80 {
    ram: Vec<u8>,
    a: u8,
    f: u8,
    b: u8,
    c: u8,
    d: u8,
    e: u8,
    h: u8,
    l: u8,
    a_alt: u8,
    f_alt: u8,
    b_alt: u8,
    c_alt: u8,
    d_alt: u8,
    e_alt: u8,
    h_alt: u8,
    l_alt: u8,
    ix: u16,
    iy: u16,
    sp: u16,
    pc: u16,
    i: u8,
    r: u8,
    iff1: bool,
    iff2: bool,
    im: u8,
    halted: bool,
    tstates: u64,
    steps: u64,
    /// Lowest `SP` seen by `call` since it set `SP` to `0xF000`.
    min_sp: u16,
}

impl Z80 {
    fn new() -> Self {
        Self {
            ram: vec![0; 65536],
            a: 0,
            f: 0,
            b: 0,
            c: 0,
            d: 0,
            e: 0,
            h: 0,
            l: 0,
            a_alt: 0,
            f_alt: 0,
            b_alt: 0,
            c_alt: 0,
            d_alt: 0,
            e_alt: 0,
            h_alt: 0,
            l_alt: 0,
            ix: 0,
            iy: 0,
            sp: 0xF000,
            pc: 0,
            i: 0,
            r: 0,
            iff1: false,
            iff2: false,
            im: 0,
            halted: false,
            tstates: 0,
            steps: 0,
            min_sp: 0xF000,
        }
    }

    #[inline]
    fn read8(&self, addr: u16) -> u8 {
        self.ram[addr as usize]
    }

    #[inline]
    fn write8(&mut self, addr: u16, val: u8) {
        self.ram[addr as usize] = val;
    }

    #[inline]
    fn read16(&self, addr: u16) -> u16 {
        let lo = self.read8(addr) as u16;
        let hi = self.read8(addr.wrapping_add(1)) as u16;
        lo | (hi << 8)
    }

    #[inline]
    fn write16(&mut self, addr: u16, val: u16) {
        self.write8(addr, val as u8);
        self.write8(addr.wrapping_add(1), (val >> 8) as u8);
    }

    #[inline]
    fn fetch8(&mut self) -> u8 {
        let v = self.read8(self.pc);
        self.pc = self.pc.wrapping_add(1);
        v
    }

    #[inline]
    fn fetch16(&mut self) -> u16 {
        let lo = self.fetch8() as u16;
        let hi = self.fetch8() as u16;
        lo | (hi << 8)
    }

    #[inline]
    fn push16(&mut self, val: u16) {
        self.sp = self.sp.wrapping_sub(2);
        self.write16(self.sp, val);
    }

    #[inline]
    fn pop16(&mut self) -> u16 {
        let val = self.read16(self.sp);
        self.sp = self.sp.wrapping_add(2);
        val
    }

    #[inline]
    fn af(&self) -> u16 {
        ((self.a as u16) << 8) | (self.f as u16)
    }
    #[inline]
    fn set_af(&mut self, v: u16) {
        self.a = (v >> 8) as u8;
        self.f = v as u8;
    }
    #[inline]
    fn bc(&self) -> u16 {
        ((self.b as u16) << 8) | (self.c as u16)
    }
    #[inline]
    fn set_bc(&mut self, v: u16) {
        self.b = (v >> 8) as u8;
        self.c = v as u8;
    }
    #[inline]
    fn de(&self) -> u16 {
        ((self.d as u16) << 8) | (self.e as u16)
    }
    #[inline]
    fn set_de(&mut self, v: u16) {
        self.d = (v >> 8) as u8;
        self.e = v as u8;
    }
    #[inline]
    fn hl(&self) -> u16 {
        ((self.h as u16) << 8) | (self.l as u16)
    }
    #[inline]
    fn set_hl(&mut self, v: u16) {
        self.h = (v >> 8) as u8;
        self.l = v as u8;
    }

    #[inline]
    fn idx_reg(&self, mode: IndexMode) -> u16 {
        match mode {
            IndexMode::Hl => self.hl(),
            IndexMode::Ix => self.ix,
            IndexMode::Iy => self.iy,
        }
    }

    #[inline]
    fn set_idx_reg(&mut self, mode: IndexMode, v: u16) {
        match mode {
            IndexMode::Hl => self.set_hl(v),
            IndexMode::Ix => self.ix = v,
            IndexMode::Iy => self.iy = v,
        }
    }

    fn get_rp(&self, idx: u8, mode: IndexMode) -> u16 {
        match idx & 3 {
            0 => self.bc(),
            1 => self.de(),
            2 => self.idx_reg(mode),
            3 => self.sp,
            _ => unreachable!(),
        }
    }

    fn set_rp(&mut self, idx: u8, mode: IndexMode, v: u16) {
        match idx & 3 {
            0 => self.set_bc(v),
            1 => self.set_de(v),
            2 => self.set_idx_reg(mode, v),
            3 => self.sp = v,
            _ => unreachable!(),
        }
    }

    fn get_rp2(&self, idx: u8, mode: IndexMode) -> u16 {
        match idx & 3 {
            0 => self.bc(),
            1 => self.de(),
            2 => self.idx_reg(mode),
            3 => self.af(),
            _ => unreachable!(),
        }
    }

    fn set_rp2(&mut self, idx: u8, mode: IndexMode, v: u16) {
        match idx & 3 {
            0 => self.set_bc(v),
            1 => self.set_de(v),
            2 => self.set_idx_reg(mode, v),
            3 => self.set_af(v),
            _ => unreachable!(),
        }
    }

    #[inline]
    fn get_r8_direct(&self, idx: u8, mode: IndexMode) -> u8 {
        match idx & 7 {
            0 => self.b,
            1 => self.c,
            2 => self.d,
            3 => self.e,
            4 => match mode {
                IndexMode::Hl => self.h,
                IndexMode::Ix => (self.ix >> 8) as u8,
                IndexMode::Iy => (self.iy >> 8) as u8,
            },
            5 => match mode {
                IndexMode::Hl => self.l,
                IndexMode::Ix => self.ix as u8,
                IndexMode::Iy => self.iy as u8,
            },
            7 => self.a,
            other => panic!("get_r8_direct called with idx={other}"),
        }
    }

    #[inline]
    fn set_r8_direct(&mut self, idx: u8, mode: IndexMode, v: u8) {
        match idx & 7 {
            0 => self.b = v,
            1 => self.c = v,
            2 => self.d = v,
            3 => self.e = v,
            4 => match mode {
                IndexMode::Hl => self.h = v,
                IndexMode::Ix => self.ix = (self.ix & 0x00FF) | ((v as u16) << 8),
                IndexMode::Iy => self.iy = (self.iy & 0x00FF) | ((v as u16) << 8),
            },
            5 => match mode {
                IndexMode::Hl => self.l = v,
                IndexMode::Ix => self.ix = (self.ix & 0xFF00) | (v as u16),
                IndexMode::Iy => self.iy = (self.iy & 0xFF00) | (v as u16),
            },
            7 => self.a = v,
            other => panic!("set_r8_direct called with idx={other}"),
        }
    }

    #[inline]
    fn cond(&self, cc: u8) -> bool {
        match cc & 7 {
            0 => (self.f & FLAG_Z) == 0,  // NZ
            1 => (self.f & FLAG_Z) != 0,  // Z
            2 => (self.f & FLAG_C) == 0,  // NC
            3 => (self.f & FLAG_C) != 0,  // C
            4 => (self.f & FLAG_PV) == 0, // PO
            5 => (self.f & FLAG_PV) != 0, // PE
            6 => (self.f & FLAG_S) == 0,  // P
            7 => (self.f & FLAG_S) != 0,  // M
            _ => unreachable!(),
        }
    }

    #[inline]
    fn sz_xy(&self, v: u8) -> u8 {
        (v & (FLAG_S | FLAG_X | FLAG_Y)) | if v == 0 { FLAG_Z } else { 0 }
    }

    fn alu(&mut self, op: u8, val: u8) {
        let a = self.a;
        match op & 7 {
            0 => {
                // ADD
                let sum = (a as u16) + (val as u16);
                let res = sum as u8;
                let h = ((a & 0x0F) + (val & 0x0F)) > 0x0F;
                let pv = ((a ^ res) & (val ^ res) & 0x80) != 0;
                self.a = res;
                self.f = self.sz_xy(res)
                    | if h { FLAG_H } else { 0 }
                    | if pv { FLAG_PV } else { 0 }
                    | if sum > 0xFF { FLAG_C } else { 0 };
            }
            1 => {
                // ADC
                let cin = if (self.f & FLAG_C) != 0 { 1u16 } else { 0u16 };
                let sum = (a as u16) + (val as u16) + cin;
                let res = sum as u8;
                let h = ((a & 0x0F) as u16 + (val & 0x0F) as u16 + cin) > 0x0F;
                let pv = ((a ^ res) & (val ^ res) & 0x80) != 0;
                self.a = res;
                self.f = self.sz_xy(res)
                    | if h { FLAG_H } else { 0 }
                    | if pv { FLAG_PV } else { 0 }
                    | if sum > 0xFF { FLAG_C } else { 0 };
            }
            2 => {
                // SUB
                let diff = (a as i16) - (val as i16);
                let res = diff as u8;
                let h = (a & 0x0F) < (val & 0x0F);
                let pv = ((a ^ val) & (a ^ res) & 0x80) != 0;
                self.a = res;
                self.f = self.sz_xy(res)
                    | FLAG_N
                    | if h { FLAG_H } else { 0 }
                    | if pv { FLAG_PV } else { 0 }
                    | if diff < 0 { FLAG_C } else { 0 };
            }
            3 => {
                // SBC
                let cin = if (self.f & FLAG_C) != 0 { 1i16 } else { 0i16 };
                let diff = (a as i16) - (val as i16) - cin;
                let res = diff as u8;
                let h = ((a & 0x0F) as i16 - (val & 0x0F) as i16 - cin) < 0;
                let pv = ((a ^ val) & (a ^ res) & 0x80) != 0;
                self.a = res;
                self.f = self.sz_xy(res)
                    | FLAG_N
                    | if h { FLAG_H } else { 0 }
                    | if pv { FLAG_PV } else { 0 }
                    | if diff < 0 { FLAG_C } else { 0 };
            }
            4 => {
                // AND
                let res = a & val;
                self.a = res;
                self.f = self.sz_xy(res) | FLAG_H | if parity_even(res) { FLAG_PV } else { 0 };
            }
            5 => {
                // XOR
                let res = a ^ val;
                self.a = res;
                self.f = self.sz_xy(res) | if parity_even(res) { FLAG_PV } else { 0 };
            }
            6 => {
                // OR
                let res = a | val;
                self.a = res;
                self.f = self.sz_xy(res) | if parity_even(res) { FLAG_PV } else { 0 };
            }
            7 => {
                // CP (X/Y come from val, A unchanged)
                let diff = (a as i16) - (val as i16);
                let res = diff as u8;
                let h = (a & 0x0F) < (val & 0x0F);
                let pv = ((a ^ val) & (a ^ res) & 0x80) != 0;
                self.f = (res & FLAG_S)
                    | if res == 0 { FLAG_Z } else { 0 }
                    | (val & (FLAG_X | FLAG_Y))
                    | FLAG_N
                    | if h { FLAG_H } else { 0 }
                    | if pv { FLAG_PV } else { 0 }
                    | if diff < 0 { FLAG_C } else { 0 };
            }
            _ => unreachable!(),
        }
    }

    fn inc8(&mut self, v: u8) -> u8 {
        let res = v.wrapping_add(1);
        let h = (v & 0x0F) == 0x0F;
        let pv = v == 0x7F;
        self.f = (self.f & FLAG_C)
            | self.sz_xy(res)
            | if h { FLAG_H } else { 0 }
            | if pv { FLAG_PV } else { 0 };
        res
    }

    fn dec8(&mut self, v: u8) -> u8 {
        let res = v.wrapping_sub(1);
        let h = (v & 0x0F) == 0x00;
        let pv = v == 0x80;
        self.f = (self.f & FLAG_C)
            | self.sz_xy(res)
            | FLAG_N
            | if h { FLAG_H } else { 0 }
            | if pv { FLAG_PV } else { 0 };
        res
    }

    fn add16(&mut self, a: u16, b: u16) -> u16 {
        let sum = (a as u32) + (b as u32);
        let res = sum as u16;
        let h = ((a & 0x0FFF) + (b & 0x0FFF)) > 0x0FFF;
        self.f = (self.f & (FLAG_S | FLAG_Z | FLAG_PV))
            | (((res >> 8) as u8) & (FLAG_X | FLAG_Y))
            | if h { FLAG_H } else { 0 }
            | if sum > 0xFFFF { FLAG_C } else { 0 };
        res
    }

    fn adc_hl(&mut self, rr: u16) {
        let hl = self.hl();
        let cin = if (self.f & FLAG_C) != 0 { 1u32 } else { 0u32 };
        let sum = (hl as u32) + (rr as u32) + cin;
        let res = sum as u16;
        let h = ((hl & 0x0FFF) as u32 + (rr & 0x0FFF) as u32 + cin) > 0x0FFF;
        let pv = ((hl ^ res) & (rr ^ res) & 0x8000) != 0;
        self.set_hl(res);
        self.f = (((res >> 8) as u8) & (FLAG_S | FLAG_X | FLAG_Y))
            | if res == 0 { FLAG_Z } else { 0 }
            | if h { FLAG_H } else { 0 }
            | if pv { FLAG_PV } else { 0 }
            | if sum > 0xFFFF { FLAG_C } else { 0 };
    }

    fn sbc_hl(&mut self, rr: u16) {
        let hl = self.hl();
        let cin = if (self.f & FLAG_C) != 0 { 1i32 } else { 0i32 };
        let diff = (hl as i32) - (rr as i32) - cin;
        let res = diff as u16;
        let h = ((hl & 0x0FFF) as i32 - (rr & 0x0FFF) as i32 - cin) < 0;
        let pv = ((hl ^ rr) & (hl ^ res) & 0x8000) != 0;
        self.set_hl(res);
        self.f = (((res >> 8) as u8) & (FLAG_S | FLAG_X | FLAG_Y))
            | FLAG_N
            | if res == 0 { FLAG_Z } else { 0 }
            | if h { FLAG_H } else { 0 }
            | if pv { FLAG_PV } else { 0 }
            | if diff < 0 { FLAG_C } else { 0 };
    }

    fn rot_shift(&mut self, op: u8, v: u8) -> u8 {
        let cin = if (self.f & FLAG_C) != 0 { 1u8 } else { 0u8 };
        let (res, cout) = match op & 7 {
            0 => (v.rotate_left(1), (v & 0x80) != 0),           // RLC
            1 => (v.rotate_right(1), (v & 0x01) != 0),          // RRC
            2 => ((v << 1) | cin, (v & 0x80) != 0),             // RL
            3 => ((v >> 1) | (cin << 7), (v & 0x01) != 0),      // RR
            4 => (v << 1, (v & 0x80) != 0),                     // SLA
            5 => ((v >> 1) | (v & 0x80), (v & 0x01) != 0),      // SRA
            6 => ((v << 1) | 1, (v & 0x80) != 0),               // SLL
            7 => (v >> 1, (v & 0x01) != 0),                     // SRL
            _ => unreachable!(),
        };
        self.f = self.sz_xy(res)
            | if parity_even(res) { FLAG_PV } else { 0 }
            | if cout { FLAG_C } else { 0 };
        res
    }

    fn daa(&mut self) {
        let mut a = self.a;
        let mut corr = 0u8;
        let mut carry = (self.f & FLAG_C) != 0;
        if (self.f & FLAG_H) != 0 || (a & 0x0F) > 9 {
            corr |= 0x06;
        }
        if carry || a > 0x99 {
            corr |= 0x60;
            carry = true;
        }
        let h = if (self.f & FLAG_N) != 0 {
            let new_h = (a & 0x0F) < (corr & 0x0F);
            a = a.wrapping_sub(corr);
            new_h
        } else {
            let new_h = (a & 0x0F) + (corr & 0x0F) > 0x0F;
            a = a.wrapping_add(corr);
            new_h
        };
        self.a = a;
        self.f = self.sz_xy(a)
            | (self.f & FLAG_N)
            | if h { FLAG_H } else { 0 }
            | if parity_even(a) { FLAG_PV } else { 0 }
            | if carry { FLAG_C } else { 0 };
    }

    fn bit_test(&mut self, bit: u8, val: u8) {
        let z = (val & (1u8 << bit)) == 0;
        self.f = (self.f & FLAG_C)
            | FLAG_H
            | if z { FLAG_Z | FLAG_PV } else { 0 }
            | if bit == 7 && !z { FLAG_S } else { 0 }
            | (val & (FLAG_X | FLAG_Y));
    }

    fn step(&mut self, hal: &mut MockHal) {
        if self.halted {
            self.tstates += 4;
            return;
        }
        self.steps += 1;
        let start_pc = self.pc;
        let mut mode = IndexMode::Hl;
        let mut op = self.fetch8();
        let mut prefix_t: u64 = 0;

        while op == 0xDD || op == 0xFD {
            mode = if op == 0xDD {
                IndexMode::Ix
            } else {
                IndexMode::Iy
            };
            prefix_t += 4;
            op = self.fetch8();
        }

        if op == 0xED {
            self.step_ed(start_pc, hal);
            return;
        }
        if op == 0xCB {
            match mode {
                IndexMode::Hl => self.step_cb(),
                IndexMode::Ix | IndexMode::Iy => self.step_idx_cb(mode),
            }
            return;
        }

        self.tstates += prefix_t;
        let x = op >> 6;
        let y = (op >> 3) & 7;
        let z = op & 7;
        let p = y >> 1;
        let q = y & 1;

        match x {
            0 => match z {
                0 => match y {
                    0 => self.tstates += 4, // NOP
                    1 => {
                        std::mem::swap(&mut self.a, &mut self.a_alt);
                        std::mem::swap(&mut self.f, &mut self.f_alt);
                        self.tstates += 4;
                    }
                    2 => {
                        let d = self.fetch8() as i8;
                        self.b = self.b.wrapping_sub(1);
                        if self.b != 0 {
                            self.pc = self.pc.wrapping_add_signed(d as i16);
                            self.tstates += 13;
                        } else {
                            self.tstates += 8;
                        }
                    }
                    3 => {
                        let d = self.fetch8() as i8;
                        self.pc = self.pc.wrapping_add_signed(d as i16);
                        self.tstates += 12;
                    }
                    4..=7 => {
                        let d = self.fetch8() as i8;
                        if self.cond(y - 4) {
                            self.pc = self.pc.wrapping_add_signed(d as i16);
                            self.tstates += 12;
                        } else {
                            self.tstates += 7;
                        }
                    }
                    _ => unreachable!(),
                },
                1 => {
                    if q == 0 {
                        let nn = self.fetch16();
                        self.set_rp(p, mode, nn);
                        self.tstates += 10;
                    } else {
                        let lhs = self.idx_reg(mode);
                        let rhs = self.get_rp(p, mode);
                        let res = self.add16(lhs, rhs);
                        self.set_idx_reg(mode, res);
                        self.tstates += 11;
                    }
                }
                2 => match y {
                    0 => {
                        self.write8(self.bc(), self.a);
                        self.tstates += 7;
                    }
                    1 => {
                        self.a = self.read8(self.bc());
                        self.tstates += 7;
                    }
                    2 => {
                        self.write8(self.de(), self.a);
                        self.tstates += 7;
                    }
                    3 => {
                        self.a = self.read8(self.de());
                        self.tstates += 7;
                    }
                    4 => {
                        let nn = self.fetch16();
                        let v = self.idx_reg(mode);
                        self.write16(nn, v);
                        self.tstates += 16;
                    }
                    5 => {
                        let nn = self.fetch16();
                        let v = self.read16(nn);
                        self.set_idx_reg(mode, v);
                        self.tstates += 16;
                    }
                    6 => {
                        let nn = self.fetch16();
                        self.write8(nn, self.a);
                        self.tstates += 13;
                    }
                    7 => {
                        let nn = self.fetch16();
                        self.a = self.read8(nn);
                        self.tstates += 13;
                    }
                    _ => unreachable!(),
                },
                3 => {
                    let v = self.get_rp(p, mode);
                    let res = if q == 0 {
                        v.wrapping_add(1)
                    } else {
                        v.wrapping_sub(1)
                    };
                    self.set_rp(p, mode, res);
                    self.tstates += 6;
                }
                4 => {
                    if y == 6 {
                        let addr = self.eff_addr(mode);
                        let v = self.read8(addr);
                        let res = self.inc8(v);
                        self.write8(addr, res);
                        self.tstates += if matches!(mode, IndexMode::Hl) { 11 } else { 19 };
                    } else {
                        let v = self.get_r8_direct(y, mode);
                        let res = self.inc8(v);
                        self.set_r8_direct(y, mode, res);
                        self.tstates += 4;
                    }
                }
                5 => {
                    if y == 6 {
                        let addr = self.eff_addr(mode);
                        let v = self.read8(addr);
                        let res = self.dec8(v);
                        self.write8(addr, res);
                        self.tstates += if matches!(mode, IndexMode::Hl) { 11 } else { 19 };
                    } else {
                        let v = self.get_r8_direct(y, mode);
                        let res = self.dec8(v);
                        self.set_r8_direct(y, mode, res);
                        self.tstates += 4;
                    }
                }
                6 => {
                    if y == 6 {
                        let addr = self.eff_addr(mode);
                        let n = self.fetch8();
                        self.write8(addr, n);
                        self.tstates += if matches!(mode, IndexMode::Hl) { 10 } else { 15 };
                    } else {
                        let n = self.fetch8();
                        self.set_r8_direct(y, mode, n);
                        self.tstates += 7;
                    }
                }
                7 => {
                    match y {
                        0 => {
                            // RLCA
                            let c = (self.a & 0x80) != 0;
                            self.a = self.a.rotate_left(1);
                            self.f = (self.f & (FLAG_S | FLAG_Z | FLAG_PV))
                                | (self.a & (FLAG_X | FLAG_Y))
                                | if c { FLAG_C } else { 0 };
                        }
                        1 => {
                            // RRCA
                            let c = (self.a & 0x01) != 0;
                            self.a = self.a.rotate_right(1);
                            self.f = (self.f & (FLAG_S | FLAG_Z | FLAG_PV))
                                | (self.a & (FLAG_X | FLAG_Y))
                                | if c { FLAG_C } else { 0 };
                        }
                        2 => {
                            // RLA
                            let cin = if (self.f & FLAG_C) != 0 { 1 } else { 0 };
                            let cout = (self.a & 0x80) != 0;
                            self.a = (self.a << 1) | cin;
                            self.f = (self.f & (FLAG_S | FLAG_Z | FLAG_PV))
                                | (self.a & (FLAG_X | FLAG_Y))
                                | if cout { FLAG_C } else { 0 };
                        }
                        3 => {
                            // RRA
                            let cin = if (self.f & FLAG_C) != 0 { 0x80 } else { 0 };
                            let cout = (self.a & 0x01) != 0;
                            self.a = (self.a >> 1) | cin;
                            self.f = (self.f & (FLAG_S | FLAG_Z | FLAG_PV))
                                | (self.a & (FLAG_X | FLAG_Y))
                                | if cout { FLAG_C } else { 0 };
                        }
                        4 => self.daa(),
                        5 => {
                            // CPL
                            self.a = !self.a;
                            self.f = (self.f & (FLAG_S | FLAG_Z | FLAG_PV | FLAG_C))
                                | (self.a & (FLAG_X | FLAG_Y))
                                | FLAG_H
                                | FLAG_N;
                        }
                        6 => {
                            // SCF
                            self.f = (self.f & (FLAG_S | FLAG_Z | FLAG_PV))
                                | (self.a & (FLAG_X | FLAG_Y))
                                | FLAG_C;
                        }
                        7 => {
                            // CCF
                            let old_c = (self.f & FLAG_C) != 0;
                            self.f = (self.f & (FLAG_S | FLAG_Z | FLAG_PV))
                                | (self.a & (FLAG_X | FLAG_Y))
                                | if old_c { FLAG_H } else { FLAG_C };
                        }
                        _ => unreachable!(),
                    }
                    self.tstates += 4;
                }
                _ => unreachable!(),
            },
            1 => {
                if y == 6 && z == 6 {
                    // HALT (not affected by DD/FD prefix)
                    self.halted = true;
                    self.tstates += 4;
                } else if y == 6 || z == 6 {
                    // When (IX+d)/(IY+d) is involved, the other H/L operand is NOT IXH/IXL
                    let addr = self.eff_addr(mode);
                    if y == 6 {
                        let v = self.get_r8_direct(z, IndexMode::Hl);
                        self.write8(addr, v);
                    } else {
                        let v = self.read8(addr);
                        self.set_r8_direct(y, IndexMode::Hl, v);
                    }
                    self.tstates += if matches!(mode, IndexMode::Hl) { 7 } else { 15 };
                } else {
                    let v = self.get_r8_direct(z, mode);
                    self.set_r8_direct(y, mode, v);
                    self.tstates += 4;
                }
            }
            2 => {
                let v = if z == 6 {
                    let addr = self.eff_addr(mode);
                    self.tstates += if matches!(mode, IndexMode::Hl) { 7 } else { 15 };
                    self.read8(addr)
                } else {
                    self.tstates += 4;
                    self.get_r8_direct(z, mode)
                };
                self.alu(y, v);
            }
            3 => match z {
                0 => {
                    if self.cond(y) {
                        self.pc = self.pop16();
                        self.tstates += 11;
                    } else {
                        self.tstates += 5;
                    }
                }
                1 => {
                    if q == 0 {
                        let v = self.pop16();
                        self.set_rp2(p, mode, v);
                        self.tstates += 10;
                    } else {
                        match p {
                            0 => {
                                self.pc = self.pop16();
                                self.tstates += 10;
                            }
                            1 => {
                                std::mem::swap(&mut self.b, &mut self.b_alt);
                                std::mem::swap(&mut self.c, &mut self.c_alt);
                                std::mem::swap(&mut self.d, &mut self.d_alt);
                                std::mem::swap(&mut self.e, &mut self.e_alt);
                                std::mem::swap(&mut self.h, &mut self.h_alt);
                                std::mem::swap(&mut self.l, &mut self.l_alt);
                                self.tstates += 4;
                            }
                            2 => {
                                self.pc = self.idx_reg(mode);
                                self.tstates += 4;
                            }
                            3 => {
                                self.sp = self.idx_reg(mode);
                                self.tstates += 6;
                            }
                            _ => unreachable!(),
                        }
                    }
                }
                2 => {
                    let nn = self.fetch16();
                    if self.cond(y) {
                        self.pc = nn;
                    }
                    self.tstates += 10;
                }
                3 => match y {
                    0 => {
                        self.pc = self.fetch16();
                        self.tstates += 10;
                    }
                    2 => {
                        let port = self.fetch8();
                        hal.on_out(port, self.a, self.l);
                        self.tstates += 11;
                    }
                    3 => {
                        let _port = self.fetch8();
                        self.a = 0;
                        self.tstates += 11;
                    }
                    4 => {
                        let top = self.read16(self.sp);
                        let cur = self.idx_reg(mode);
                        self.write16(self.sp, cur);
                        self.set_idx_reg(mode, top);
                        self.tstates += 19;
                    }
                    5 => {
                        // EX DE, HL (unaffected by DD/FD)
                        let de = self.de();
                        let hl = self.hl();
                        self.set_de(hl);
                        self.set_hl(de);
                        self.tstates += 4;
                    }
                    6 => {
                        self.iff1 = false;
                        self.iff2 = false;
                        self.tstates += 4;
                    }
                    7 => {
                        self.iff1 = true;
                        self.iff2 = true;
                        self.tstates += 4;
                    }
                    other => panic!("unsupported Z80 opcode 0x{op:02X} (y={other}) at PC=0x{start_pc:04X}"),
                },
                4 => {
                    let nn = self.fetch16();
                    if self.cond(y) {
                        self.push16(self.pc);
                        self.pc = nn;
                        self.tstates += 17;
                    } else {
                        self.tstates += 10;
                    }
                }
                5 => {
                    if q == 0 {
                        let v = self.get_rp2(p, mode);
                        self.push16(v);
                        self.tstates += 11;
                    } else if p == 0 {
                        let nn = self.fetch16();
                        self.push16(self.pc);
                        self.pc = nn;
                        self.tstates += 17;
                    } else {
                        unreachable!();
                    }
                }
                6 => {
                    let n = self.fetch8();
                    self.alu(y, n);
                    self.tstates += 7;
                }
                7 => {
                    self.push16(self.pc);
                    self.pc = (y as u16) * 8;
                    self.tstates += 11;
                }
                _ => unreachable!(),
            },
            _ => unreachable!(),
        }
    }

    #[inline]
    fn eff_addr(&mut self, mode: IndexMode) -> u16 {
        match mode {
            IndexMode::Hl => self.hl(),
            IndexMode::Ix => {
                let d = self.fetch8() as i8;
                self.ix.wrapping_add_signed(d as i16)
            }
            IndexMode::Iy => {
                let d = self.fetch8() as i8;
                self.iy.wrapping_add_signed(d as i16)
            }
        }
    }

    fn step_cb(&mut self) {
        let op = self.fetch8();
        let x = op >> 6;
        let y = (op >> 3) & 7;
        let z = op & 7;
        let v = if z == 6 {
            self.read8(self.hl())
        } else {
            self.get_r8_direct(z, IndexMode::Hl)
        };

        match x {
            0 => {
                let res = self.rot_shift(y, v);
                if z == 6 {
                    self.write8(self.hl(), res);
                    self.tstates += 15;
                } else {
                    self.set_r8_direct(z, IndexMode::Hl, res);
                    self.tstates += 8;
                }
            }
            1 => {
                self.bit_test(y, v);
                self.tstates += if z == 6 { 12 } else { 8 };
            }
            2 => {
                let res = v & !(1u8 << y);
                if z == 6 {
                    self.write8(self.hl(), res);
                    self.tstates += 15;
                } else {
                    self.set_r8_direct(z, IndexMode::Hl, res);
                    self.tstates += 8;
                }
            }
            3 => {
                let res = v | (1u8 << y);
                if z == 6 {
                    self.write8(self.hl(), res);
                    self.tstates += 15;
                } else {
                    self.set_r8_direct(z, IndexMode::Hl, res);
                    self.tstates += 8;
                }
            }
            _ => unreachable!(),
        }
    }

    fn step_idx_cb(&mut self, mode: IndexMode) {
        let d = self.fetch8() as i8;
        let op = self.fetch8();
        let addr = self.idx_reg(mode).wrapping_add_signed(d as i16);
        let x = op >> 6;
        let y = (op >> 3) & 7;
        let z = op & 7;
        let v = self.read8(addr);

        match x {
            0 => {
                let res = self.rot_shift(y, v);
                self.write8(addr, res);
                if z != 6 {
                    self.set_r8_direct(z, IndexMode::Hl, res);
                }
                self.tstates += 23;
            }
            1 => {
                self.bit_test(y, v);
                self.tstates += 20;
            }
            2 => {
                let res = v & !(1u8 << y);
                self.write8(addr, res);
                if z != 6 {
                    self.set_r8_direct(z, IndexMode::Hl, res);
                }
                self.tstates += 23;
            }
            3 => {
                let res = v | (1u8 << y);
                self.write8(addr, res);
                if z != 6 {
                    self.set_r8_direct(z, IndexMode::Hl, res);
                }
                self.tstates += 23;
            }
            _ => unreachable!(),
        }
    }

    fn step_ed(&mut self, start_pc: u16, hal: &mut MockHal) {
        let op = self.fetch8();
        let x = op >> 6;
        let y = (op >> 3) & 7;
        let z = op & 7;
        let p = y >> 1;
        let q = y & 1;

        match x {
            1 => match z {
                0 => {
                    let v = 0u8;
                    if y != 6 {
                        self.set_r8_direct(y, IndexMode::Hl, v);
                    }
                    self.f = (self.f & FLAG_C) | self.sz_xy(v) | if parity_even(v) { FLAG_PV } else { 0 };
                    self.tstates += 12;
                }
                1 => {
                    let v = if y == 6 {
                        0
                    } else {
                        self.get_r8_direct(y, IndexMode::Hl)
                    };
                    hal.on_out(self.c, v, self.l);
                    self.tstates += 12;
                }
                2 => {
                    let rr = self.get_rp(p, IndexMode::Hl);
                    if q == 0 {
                        self.sbc_hl(rr);
                    } else {
                        self.adc_hl(rr);
                    }
                    self.tstates += 15;
                }
                3 => {
                    let nn = self.fetch16();
                    if q == 0 {
                        let v = self.get_rp(p, IndexMode::Hl);
                        self.write16(nn, v);
                    } else {
                        let v = self.read16(nn);
                        self.set_rp(p, IndexMode::Hl, v);
                    }
                    self.tstates += 20;
                }
                4 => {
                    // NEG
                    let a = self.a;
                    self.a = 0;
                    self.alu(2, a);
                    self.tstates += 8;
                }
                5 => {
                    // RETN / RETI
                    self.iff1 = self.iff2;
                    self.pc = self.pop16();
                    self.tstates += 14;
                }
                6 => {
                    self.im = match y {
                        0 | 1 | 4 | 5 => 0,
                        2 | 6 => 1,
                        3 | 7 => 2,
                        _ => 0,
                    };
                    self.tstates += 8;
                }
                7 => {
                    match y {
                        0 => {
                            self.i = self.a;
                            self.tstates += 9;
                        }
                        1 => {
                            self.r = self.a;
                            self.tstates += 9;
                        }
                        2 => {
                            self.a = self.i;
                            self.f = (self.f & FLAG_C) | self.sz_xy(self.a) | if self.iff2 { FLAG_PV } else { 0 };
                            self.tstates += 9;
                        }
                        3 => {
                            self.a = self.r;
                            self.f = (self.f & FLAG_C) | self.sz_xy(self.a) | if self.iff2 { FLAG_PV } else { 0 };
                            self.tstates += 9;
                        }
                        4 => {
                            // RRD
                            let m = self.read8(self.hl());
                            let new_m = (m >> 4) | (self.a << 4);
                            self.a = (self.a & 0xF0) | (m & 0x0F);
                            self.write8(self.hl(), new_m);
                            self.f = (self.f & FLAG_C) | self.sz_xy(self.a) | if parity_even(self.a) { FLAG_PV } else { 0 };
                            self.tstates += 18;
                        }
                        5 => {
                            // RLD
                            let m = self.read8(self.hl());
                            let new_m = (m << 4) | (self.a & 0x0F);
                            self.a = (self.a & 0xF0) | (m >> 4);
                            self.write8(self.hl(), new_m);
                            self.f = (self.f & FLAG_C) | self.sz_xy(self.a) | if parity_even(self.a) { FLAG_PV } else { 0 };
                            self.tstates += 18;
                        }
                        _ => self.tstates += 8,
                    }
                }
                _ => unreachable!(),
            },
            2 => match op {
                0xA0 | 0xA8 | 0xB0 | 0xB8 => {
                    // LDI, LDD, LDIR, LDDR
                    let dec = (op & 0x08) != 0;
                    let rep = (op & 0x10) != 0;
                    let val = self.read8(self.hl());
                    self.write8(self.de(), val);
                    if dec {
                        self.set_hl(self.hl().wrapping_sub(1));
                        self.set_de(self.de().wrapping_sub(1));
                    } else {
                        self.set_hl(self.hl().wrapping_add(1));
                        self.set_de(self.de().wrapping_add(1));
                    }
                    let bc = self.bc().wrapping_sub(1);
                    self.set_bc(bc);
                    self.f = (self.f & (FLAG_S | FLAG_Z | FLAG_C)) | if bc != 0 { FLAG_PV } else { 0 };
                    if rep && bc != 0 {
                        self.pc = self.pc.wrapping_sub(2);
                        self.tstates += 21;
                    } else {
                        self.tstates += 16;
                    }
                }
                0xA1 | 0xA9 | 0xB1 | 0xB9 => {
                    // CPI, CPD, CPIR, CPDR
                    let dec = (op & 0x08) != 0;
                    let rep = (op & 0x10) != 0;
                    let val = self.read8(self.hl());
                    let diff = (self.a as i16) - (val as i16);
                    let res = diff as u8;
                    let h = (self.a & 0x0F) < (val & 0x0F);
                    if dec {
                        self.set_hl(self.hl().wrapping_sub(1));
                    } else {
                        self.set_hl(self.hl().wrapping_add(1));
                    }
                    let bc = self.bc().wrapping_sub(1);
                    self.set_bc(bc);
                    self.f = (self.f & FLAG_C)
                        | (res & FLAG_S)
                        | if res == 0 { FLAG_Z } else { 0 }
                        | if h { FLAG_H } else { 0 }
                        | if bc != 0 { FLAG_PV } else { 0 }
                        | FLAG_N;
                    if rep && bc != 0 && res != 0 {
                        self.pc = self.pc.wrapping_sub(2);
                        self.tstates += 21;
                    } else {
                        self.tstates += 16;
                    }
                }
                other => panic!("unsupported Z80 ED opcode 0xED 0x{other:02X} at PC=0x{start_pc:04X}"),
            },
            _ => panic!("unsupported Z80 ED opcode 0xED 0x{op:02X} at PC=0x{start_pc:04X}"),
        }
    }

    fn call(&mut self, hal: &mut MockHal, addr: u16, hl_arg: u16, max_steps: u64) -> u64 {
        self.sp = 0xF000;
        self.write8(0xFFFF, 0x76); // HALT sentinel
        self.push16(0xFFFF);
        self.set_hl(hl_arg);
        self.pc = addr;
        self.halted = false;
        self.min_sp = self.sp;
        let start_t = self.tstates;
        let start_steps = self.steps;

        while !self.halted {
            if self.steps - start_steps >= max_steps {
                panic!(
                    "Z80 execution exceeded max_steps={max_steps} at PC=0x{:04X} (entry=0x{addr:04X}, SP=0x{:04X}, AF=0x{:04X}, BC=0x{:04X}, DE=0x{:04X}, HL=0x{:04X}, IX=0x{:04X}, IY=0x{:04X})",
                    self.pc,
                    self.sp,
                    self.af(),
                    self.bc(),
                    self.de(),
                    self.hl(),
                    self.ix,
                    self.iy,
                );
            }
            self.step(hal);
            self.min_sp = self.min_sp.min(self.sp);
        }
        assert_eq!(
            self.pc, 0x0000, // fetched 0x76 at 0xFFFF -> PC wrapped to 0x0000
            "expected HALT at 0xFFFF, halted at PC=0x{:04X}",
            self.pc.wrapping_sub(1)
        );
        self.tstates - start_t
    }
}

// ---------------------------------------------------------------------------
// Assembler / Linker / Intel HEX / Map Loader
// ---------------------------------------------------------------------------

struct TempDirGuard {
    path: PathBuf,
}

impl TempDirGuard {
    fn new(tag: &str) -> Self {
        let mut dir = std::env::temp_dir();
        let pid = std::process::id();
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        dir.push(format!("aun_z80_e2e_{tag}_{pid}_{nanos}"));
        fs::create_dir_all(&dir).expect("create temp dir");
        Self { path: dir }
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

struct LinkedImage {
    ram: Vec<u8>,
    symbols: HashMap<String, u16>,
    init_copy: Option<(u16, u16, u16)>, // (src_initializer, dst_initialized, len)
}

fn assemble_sdasz80(s_path: &Path, rel_path: &Path) {
    let out = Command::new("sdasz80")
        .arg("-lo")
        .arg(rel_path)
        .arg(s_path)
        .output()
        .expect("run sdasz80");
    if !out.status.success() {
        panic!(
            "sdasz80 failed on {}:\nstdout: {}\nstderr: {}",
            s_path.display(),
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
    }
}

fn link_sdldz80(out_base: &Path, rels: &[&Path]) -> LinkedImage {
    let mut cmd = Command::new("sdldz80");
    cmd.arg("-n")
        .arg("-m")
        .arg("-i")
        .arg("-j")
        .arg("-b")
        .arg("_CODE=0x0100")
        .arg("-b")
        .arg("_INITIALIZER=0x2800")
        .arg("-b")
        .arg("_DATA=0xC000")
        .arg("-b")
        .arg("_INITIALIZED=0xC400")
        .arg(out_base);
    for rel in rels {
        cmd.arg(rel);
    }
    let out = cmd.output().expect("run sdldz80");
    if !out.status.success() {
        panic!(
            "sdldz80 failed:\nstdout: {}\nstderr: {}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
    }

    let ihx_path = out_base.with_extension("ihx");
    let noi_path = out_base.with_extension("noi");
    let map_path = out_base.with_extension("map");

    let ram = parse_ihx(&fs::read_to_string(&ihx_path).expect("read .ihx"));
    let symbols = parse_noi(&fs::read_to_string(&noi_path).expect("read .noi"));
    let init_copy = parse_map_initializer(&fs::read_to_string(&map_path).expect("read .map"));

    LinkedImage {
        ram,
        symbols,
        init_copy,
    }
}

fn parse_ihx(ihx: &str) -> Vec<u8> {
    let mut ram = vec![0u8; 65536];
    for line in ihx.lines() {
        let line = line.trim();
        if line.is_empty() || !line.starts_with(':') {
            continue;
        }
        let byte_count = usize::from_str_radix(&line[1..3], 16).expect("ihx byte_count");
        let addr = usize::from_str_radix(&line[3..7], 16).expect("ihx addr");
        let rec_type = u8::from_str_radix(&line[7..9], 16).expect("ihx rec_type");
        if rec_type == 0x00 {
            for i in 0..byte_count {
                let off = 9 + i * 2;
                let b = u8::from_str_radix(&line[off..off + 2], 16).expect("ihx data byte");
                ram[(addr + i) & 0xFFFF] = b;
            }
        } else if rec_type == 0x01 {
            break;
        }
    }
    ram
}

fn parse_noi(noi: &str) -> HashMap<String, u16> {
    let mut syms = HashMap::new();
    for line in noi.lines() {
        let mut parts = line.split_whitespace();
        if parts.next() == Some("DEF")
            && let (Some(name), Some(addr_str)) = (parts.next(), parts.next())
        {
            let hex = addr_str.trim_start_matches("0x").trim_start_matches("0X");
            if let Ok(addr) = u32::from_str_radix(hex, 16) {
                syms.insert(name.to_string(), addr as u16);
            }
        }
    }
    syms
}

fn parse_map_initializer(map: &str) -> Option<(u16, u16, u16)> {
    let mut initer_addr = None;
    let mut initer_size = None;
    let mut inited_addr = None;
    for line in map.lines() {
        let cols: Vec<&str> = line.split_whitespace().collect();
        if cols.len() >= 3 {
            if cols[0] == "_INITIALIZER"
                && let (Ok(a), Ok(s)) = (u16::from_str_radix(cols[1], 16), u16::from_str_radix(cols[2], 16))
            {
                initer_addr = Some(a);
                initer_size = Some(s);
            } else if cols[0] == "_INITIALIZED"
                && let Ok(a) = u16::from_str_radix(cols[1], 16)
            {
                inited_addr = Some(a);
            }
        }
    }
    match (initer_addr, inited_addr, initer_size) {
        (Some(src), Some(dst), Some(len)) if len > 0 => Some((src, dst, len)),
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// Driver Harness (calls exported sdcccall(1) entry points on Z80)
// ---------------------------------------------------------------------------

struct DriverVm {
    cpu: Z80,
    hal: MockHal,
    symbols: HashMap<String, u16>,
    init_copy: Option<(u16, u16, u16)>,
    base_ram: Vec<u8>,
    total_cycles: u64,
}

impl DriverVm {
    fn from_image(img: LinkedImage) -> Self {
        let mut vm = Self {
            cpu: Z80::new(),
            hal: MockHal::default(),
            symbols: img.symbols,
            init_copy: img.init_copy,
            base_ram: img.ram,
            total_cycles: 0,
        };
        vm.reset();
        vm
    }

    fn reset(&mut self) {
        self.cpu = Z80::new();
        self.cpu.ram = self.base_ram.clone();
        if let Some((src, dst, len)) = self.init_copy {
            for i in 0..len {
                let b = self.cpu.read8(src.wrapping_add(i));
                self.cpu.write8(dst.wrapping_add(i), b);
            }
        }
        self.hal.reset();
        self.total_cycles = 0;
    }

    fn load_data(&mut self, addr: u16, data: &[u8]) {
        for (i, &b) in data.iter().enumerate() {
            self.cpu.write8(addr.wrapping_add(i as u16), b);
        }
    }

    fn sym(&self, name: &str) -> u16 {
        *self
            .symbols
            .get(name)
            .unwrap_or_else(|| panic!("missing symbol `{name}`"))
    }

    fn call_void(&mut self, name: &str) {
        let addr = self.sym(name);
        self.total_cycles += self.cpu.call(&mut self.hal, addr, 0, 500_000);
    }

    fn call_u16(&mut self, name: &str, arg: u16) {
        let addr = self.sym(name);
        self.total_cycles += self.cpu.call(&mut self.hal, addr, arg, 500_000);
    }

    fn call_ret_u8(&mut self, name: &str) -> u8 {
        let addr = self.sym(name);
        self.total_cycles += self.cpu.call(&mut self.hal, addr, 0, 500_000);
        self.cpu.a
    }
}

// ---------------------------------------------------------------------------
// Ported Driver Host Scenarios (test_driver_host.c)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq)]
struct ScenarioSnapshot {
    regs_after_fm: [u8; 256],
    writes_fm: Vec<(u8, u8)>,
    ticks_ssg_regs: Vec<[u8; 256]>,
    writes_ssg: Vec<(u8, u8)>,
    total_cycles: u64,
}

fn run_both_scenarios(vm: &mut DriverVm) -> ScenarioSnapshot {
    // -----------------------------------------------------------------------
    // 1. test_fm_con4_and_pitch
    // -----------------------------------------------------------------------
    #[rustfmt::skip]
    const SONG: &[u8] = &[
        b'M', b'D', b'X', b'T', 6, 220,
        20, 0,          // voice_tbl_off = 20
        46, 0,          // ch A off = 46
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        // Voice @0 (26 bytes): DT/ML, TL=0, KS/AR, DR, SR, SL/RR, FB/CON=0x04
        1, 1, 1, 1,
        0, 0, 0, 0,
        31, 31, 31, 31,
        0, 0, 0, 0,
        0, 0, 0, 0,
        15, 15, 15, 15,
        0x04, 0,
        // Ch A stream: @0, v8 (FM_VOL_TL[8] = 16), note 57 (o4 a) for 16 ticks, end
        0xFD, 0,
        0xFB, 8,
        0x80 + 57, 15,
        0xF1, 0, 0,
    ];

    vm.reset();
    vm.load_data(0x8000, SONG);
    vm.call_void("_mdxnt_init");
    assert!(vm.hal.irq_enabled, "mdxnt_init should enable IRQ");
    assert_eq!(vm.hal.last_tb, 220, "mdxnt_init should set Timer-B = 220");

    vm.call_u16("_mdxnt_play_bgm", 0x8000);
    vm.call_void("_mdxnt_tick_isr");

    // CON 4 carriers are OP2 (0x48) and OP4 (0x4C); modulators OP1 (0x40) & OP3 (0x44) stay 0
    assert_eq!(vm.hal.regs[0x40], 0, "OP1 TL should stay 0");
    assert_eq!(vm.hal.regs[0x44], 0, "OP3 TL should stay 0");
    assert_eq!(vm.hal.regs[0x48], 16, "OP2 TL should be 16");
    assert_eq!(vm.hal.regs[0x4C], 16, "OP4 TL should be 16");

    // A4 = Block 4, F_num = 1040 (0x410): reg 0xA4 = (4 << 3) | 4 = 0x24, reg 0xA0 = 0x10
    assert_eq!(vm.hal.regs[0xA4], 0x24, "FM A4 high reg mismatch");
    assert_eq!(vm.hal.regs[0xA0], 0x10, "FM A4 low reg mismatch");

    let regs_after_fm = vm.hal.regs;
    vm.call_void("_mdxnt_shutdown");
    assert!(!vm.hal.irq_enabled, "mdxnt_shutdown should disable IRQ");
    assert!(!vm.hal.in_crit, "left in critical section after shutdown");
    let writes_fm = vm.hal.filtered_opn_writes();

    // -----------------------------------------------------------------------
    // 2. test_ssg_tie_and_se_restore
    // -----------------------------------------------------------------------
    #[rustfmt::skip]
    const BGM: &[u8] = &[
        b'M', b'D', b'X', b'T', 6, 220,
        0, 0,
        0, 0, 0, 0, 0, 0, 0, 0,
        20, 0,          // ch E (SSG ch.B = hw_ch 1)
        0, 0,
        // Ch E: @0, v12, q4, note 81 (o6 a, TP=71) 8t, v15, &, note 81 8t, end
        0xFD, 0,
        0xFB, 12,
        0xF8, 4,
        0x80 + 81, 7,
        0xFB, 15,
        0xF7,
        0x80 + 81, 7,
        0xF1, 0, 0,
    ];
    #[rustfmt::skip]
    const SE: &[u8] = &[
        b'M', b'D', b'X', b'T', 6, 220,
        0, 0,
        0, 0, 0, 0, 0, 0, 0, 0,
        20, 0,
        0, 0,
        0xFD, 0,
        0xFB, 10,
        0x80 + 48, 1,
        0xF1, 0, 0,
    ];

    let fm_cycles = vm.total_cycles;
    vm.reset();
    vm.load_data(0x8000, BGM);
    vm.load_data(0x9000, SE);

    let mut ticks_ssg_regs = Vec::new();
    vm.call_void("_mdxnt_init");
    vm.call_u16("_mdxnt_play_bgm", 0x8000);

    // Tick 1: BGM starts o6 a -> rounded TP = (2269 + 16) >> 5 = 71, vol = 12
    vm.call_void("_mdxnt_tick_isr");
    let tp1 = (vm.hal.regs[2] as u16) | ((vm.hal.regs[3] as u16) << 8);
    assert_eq!(tp1, 71, "Tick 1 SSG TP expected 71");
    assert_eq!(vm.hal.regs[9], 12, "Tick 1 SSG vol expected 12");
    ticks_ssg_regs.push(vm.hal.regs);

    // Ticks 2..5: tie lookahead across v15 must keep note sustained (no gate-off at tick 4!)
    for _ in 0..4 {
        vm.call_void("_mdxnt_tick_isr");
        ticks_ssg_regs.push(vm.hal.regs);
    }
    assert_eq!(vm.hal.regs[9], 12, "Tick 5 SSG vol expected 12");

    // Trigger SE on SSG ch.B: SE hijacks hw_ch 1 with TP=477, vol=10
    vm.call_u16("_mdxnt_play_se", 0x9000);
    assert_eq!(vm.call_ret_u8("_mdxnt_se_busy"), 1, "SE should be busy");

    vm.call_void("_mdxnt_tick_isr"); // SE tick 1
    let tp_se = (vm.hal.regs[2] as u16) | ((vm.hal.regs[3] as u16) << 8);
    assert_eq!(tp_se, 477, "SE tick 1 SSG TP expected 477");
    assert_eq!(vm.hal.regs[9], 10, "SE tick 1 SSG vol expected 10");
    ticks_ssg_regs.push(vm.hal.regs);

    vm.call_void("_mdxnt_tick_isr"); // Tick 7: SE tick 2
    ticks_ssg_regs.push(vm.hal.regs);

    vm.call_void("_mdxnt_tick_isr"); // Tick 8: SE ends -> BGM restores (TP=71, vol=12)
    assert_eq!(vm.call_ret_u8("_mdxnt_se_busy"), 0, "SE should have finished");
    let tp_restored = (vm.hal.regs[2] as u16) | ((vm.hal.regs[3] as u16) << 8);
    assert_eq!(tp_restored, 71, "BGM restore SSG TP expected 71");
    assert_eq!(vm.hal.regs[9], 12, "BGM restore SSG vol expected 12");
    ticks_ssg_regs.push(vm.hal.regs);

    vm.call_void("_mdxnt_tick_isr"); // Tick 9: BGM executes v15 & tied note -> vol updates to 15
    assert_eq!(vm.hal.regs[9], 15, "Tick 9 SSG vol expected 15");
    ticks_ssg_regs.push(vm.hal.regs);

    vm.call_void("_mdxnt_shutdown");
    assert!(!vm.hal.in_crit, "left in critical section after shutdown");
    let writes_ssg = vm.hal.filtered_opn_writes();

    ScenarioSnapshot {
        regs_after_fm,
        writes_fm,
        ticks_ssg_regs,
        writes_ssg,
        total_cycles: fm_cycles + vm.total_cycles,
    }
}

#[test]
fn z80_e2e_aun_mdxnt_driver_matches_mock_and_hand_asm() {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let repo_root = manifest_dir.join("..").join("..");
    let aun_src_path = repo_root.join("bench/suite/mdxnt_drv.aun");
    let hand_rel_path = repo_root.join("bench/mdxnt/build/mdxnt_drv_z80.rel");

    let aun_src = fs::read_to_string(&aun_src_path)
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", aun_src_path.display()));
    let prog = aun_front::compile_str(0, &aun_src)
        .unwrap_or_else(|errs| panic!("aun_front compile failed: {errs:?}"));

    let (sdas, ram_bytes, max_stack) = compile_z80_sdasz80(
        "mdxnt_drv",
        &prog,
        CompileOptions {
            ram_base: 0xC000,
            ..CompileOptions::release()
        },
    )
    .expect("compile_z80_sdasz80 failed");

    let tmp = TempDirGuard::new("mdxnt");
    let hal_s = tmp.path.join("mock_hal.s");
    let hal_rel = tmp.path.join("mock_hal.rel");
    fs::write(&hal_s, MOCK_HAL_ASM).expect("write mock_hal.s");
    assemble_sdasz80(&hal_s, &hal_rel);

    // 1. Freshly compiled Aun Z80 machine code
    let aun_s = tmp.path.join("mdxnt_drv_aun.s");
    let aun_rel = tmp.path.join("mdxnt_drv_aun.rel");
    fs::write(&aun_s, &sdas).expect("write mdxnt_drv_aun.s");
    assemble_sdasz80(&aun_s, &aun_rel);

    // Quality budgets from the pre-#80 baseline. Inlined aliases must not
    // shorten the existing static-element IX lifetime in ssg_restore_channel.
    let rel = fs::read_to_string(&aun_rel).expect("read assembled MDXNT object");
    let code_bytes = rel
        .lines()
        .find_map(|line| {
            let fields: Vec<_> = line.split_whitespace().collect();
            (fields.len() >= 4 && fields[..3] == ["A", "_CODE", "size"])
                .then(|| usize::from_str_radix(fields[3], 16).expect("CODE size"))
        })
        .expect("MDXNT CODE area");
    assert!(code_bytes <= 5342, "MDXNT CODE regression: {code_bytes} bytes");
    assert!(ram_bytes <= 481, "MDXNT RAM regression: {ram_bytes} bytes");

    let aun_img = link_sdldz80(
        &tmp.path.join("aun_test"),
        &[hal_rel.as_path(), aun_rel.as_path()],
    );
    let mut aun_vm = DriverVm::from_image(aun_img);
    let aun_snap = run_both_scenarios(&mut aun_vm);

    assert!(
        aun_snap.total_cycles <= 90749,
        "MDXNT basic-path cycle regression: {}",
        aun_snap.total_cycles
    );

    eprintln!(
        "[z80_e2e] Aun mdxnt_drv: RAM={ram_bytes}B, max_stack={max_stack}B, total_cycles={}",
        aun_snap.total_cycles
    );

    // 2. Compare against hand-written Z80 ASM reference if present
    if hand_rel_path.exists() {
        let hand_img = link_sdldz80(
            &tmp.path.join("hand_test"),
            &[hal_rel.as_path(), hand_rel_path.as_path()],
        );
        let mut hand_vm = DriverVm::from_image(hand_img);
        let hand_snap = run_both_scenarios(&mut hand_vm);

        eprintln!(
            "[z80_e2e] Hand Z80 ASM mdxnt_drv_z80: total_cycles={}",
            hand_snap.total_cycles
        );

        assert_eq!(
            aun_snap.regs_after_fm, hand_snap.regs_after_fm,
            "FM final OPN register state differs between Aun and hand Z80 ASM"
        );
        assert_eq!(
            aun_snap.ticks_ssg_regs, hand_snap.ticks_ssg_regs,
            "Per-tick SSG OPN register snapshots differ between Aun and hand Z80 ASM"
        );
        assert_eq!(
            aun_snap.writes_fm, hand_snap.writes_fm,
            "FM OPN write sequence differs between Aun and hand Z80 ASM"
        );
        assert_eq!(
            aun_snap.writes_ssg, hand_snap.writes_ssg,
            "SSG OPN write sequence differs between Aun and hand Z80 ASM"
        );
    }
}

#[test]
fn z80_e2e_u32_and_i32_ops_and_sdcccall1_abi() {
    let src = r#"
struct ScoreBox {
    lo: u8,
    total: u32,
    delta: i16,
}

static mut G_BOX: ScoreBox;

pub fn ret_const_u32() -> u32 {
    0x12345678u32
}

pub fn score_accum(cur: u32, bonus: u32) -> u32 {
    let mut s: u32 = cur +% bonus;
    if s > 999999999u32 {
        s = 999999999u32;
    }
    s
}

pub fn arg_u8_u32(a: u8, b: u32) -> u32 {
    b +% (a as u32)
}

pub fn arg_u8_u8_u32(a: u8, b: u8, c: u32) -> u32 {
    c +% (a as u32) +% (b as u32)
}

pub fn arg_u32_u8(a: u32, b: u8) -> u32 {
    a -% (b as u32)
}

pub fn bit_and_shift_u32(x: u32, sh: u8) -> u32 {
    let masked: u32 = (x & 0x0FF0F00Fu32) | 0x00010000u32;
    let moved: u32 = ((x << 4u32) >> (sh as u32)) >> 16u32;
    masked ^ (moved << 16u32)
}

pub fn mul_div_rem_u32(a: u32, b: u32) -> u32 {
    ((a *% 1000u32) / b) +% (a % b)
}

pub fn signed_i32_ops(a: i32, b: i32) -> i32 {
    let mut r: i32 = -a;
    if a < b && b >= -100i32 {
        r = (a / b) +% (a % b);
    }
    let q: i32 = r >> 2i32;
    q -% 1i32
}

fn add_box(boxp: &mut ScoreBox, add: u16, neg8: i8) -> u32 {
    boxp.total = boxp.total +% (add as u32) +% ((neg8 as i32) as u32);
    boxp.total
}

pub fn run_box_test(init_v: u32, add: u16, neg8: i8) -> u32 {
    G_BOX.lo = 7u8;
    G_BOX.total = init_v;
    G_BOX.delta = neg8 as i16;
    add_box(&mut G_BOX, add, neg8)
}
"#;

    let prog = aun_front::compile_str(0, src).expect("32-bit aun_front compile should succeed");
    // 1. Verify built-in assembler encodes every emitted 32-bit instruction cleanly.
    let built_in = compile_z80(&prog).expect("built-in compile_z80 should assemble all u32/i32 code");
    assert!(built_in.symbols.contains_key("ret_const_u32"));
    assert!(built_in.symbols.contains_key("__aun_mul32"));
    assert!(built_in.symbols.contains_key("__aun_udiv32"));
    assert!(built_in.symbols.contains_key("__aun_sdiv32"));

    // 2. Compile via sdasz80 + sdldz80 and execute in Z80 emulator under sdcccall(1).
    let (sdas, _ram_bytes, _max_stack) = compile_z80_sdasz80(
        "u32_test",
        &prog,
        CompileOptions {
            ram_base: 0xC000,
            ..CompileOptions::release()
        },
    )
    .expect("compile_z80_sdasz80 failed");

    let tmp = TempDirGuard::new("u32");
    let hal_s = tmp.path.join("mock_hal.s");
    let hal_rel = tmp.path.join("mock_hal.rel");
    fs::write(&hal_s, MOCK_HAL_ASM).expect("write mock_hal.s");
    assemble_sdasz80(&hal_s, &hal_rel);

    let asm_path = tmp.path.join("u32_test.s");
    let rel_path = tmp.path.join("u32_test.rel");
    fs::write(&asm_path, &sdas).expect("write u32_test.s");
    assemble_sdasz80(&asm_path, &rel_path);
    let img = link_sdldz80(
        &tmp.path.join("u32_img"),
        &[hal_rel.as_path(), rel_path.as_path()],
    );

    #[derive(Clone, Copy)]
    enum StackArg {
        U8(u8),
        U16(u16),
        U32(u32),
    }

    let mut vm = DriverVm::from_image(img);
    let call32 = |vm: &mut DriverVm,
                  sym: &str,
                  setup: &dyn Fn(&mut Z80),
                  stack_args_rtl: &[StackArg]| -> u32 {
        let addr = vm.sym(sym);
        vm.cpu.sp = 0xF000;
        for &arg in stack_args_rtl {
            match arg {
                StackArg::U8(b) => {
                    vm.cpu.sp = vm.cpu.sp.wrapping_sub(1);
                    vm.cpu.write8(vm.cpu.sp, b);
                }
                StackArg::U16(w) => vm.cpu.push16(w),
                StackArg::U32(d) => {
                    vm.cpu.push16((d >> 16) as u16);
                    vm.cpu.push16(d as u16);
                }
            }
        }
        vm.cpu.write8(0xFFFF, 0x76);
        vm.cpu.push16(0xFFFF);
        setup(&mut vm.cpu);
        vm.cpu.pc = addr;
        vm.cpu.halted = false;
        while !vm.cpu.halted {
            assert!(vm.cpu.steps < 5_000_000, "Z80 step timeout calling {sym}");
            vm.cpu.step(&mut vm.hal);
        }
        assert_eq!(vm.cpu.sp, 0xF000, "sdcccall(1) stack cleanup mismatch on {sym}");
        ((vm.cpu.hl() as u32) << 16) | (vm.cpu.de() as u32)
    };
    let set_hlde = |cpu: &mut Z80, v: u32| {
        cpu.set_de(v as u16);
        cpu.set_hl((v >> 16) as u16);
    };

    assert_eq!(call32(&mut vm, "_ret_const_u32", &|_| {}, &[]), 0x1234_5678);

    // 9-digit score math + clamping (HLDE + 4-byte stacked bonus)
    let r1 = call32(
        &mut vm,
        "_score_accum",
        &|c| set_hlde(c, 123_456_789),
        &[StackArg::U32(70_000)],
    );
    assert_eq!(r1, 123_526_789);
    let r_clamp = call32(
        &mut vm,
        "_score_accum",
        &|c| set_hlde(c, 999_999_000),
        &[StackArg::U32(5_000)],
    );
    assert_eq!(r_clamp, 999_999_999);

    // Mixed arg ABIs: (u8, u32), (u8, u8, u32), (u32, u8)
    assert_eq!(
        call32(
            &mut vm,
            "_arg_u8_u32",
            &|c| c.a = 42,
            &[StackArg::U32(0x1234_5670)],
        ),
        0x1234_5670 + 42
    );
    assert_eq!(
        call32(
            &mut vm,
            "_arg_u8_u8_u32",
            &|c| {
                c.a = 10;
                c.e = 25;
            },
            &[StackArg::U32(0x0001_FFF0)],
        ),
        0x0001_FFF0 + 35
    );
    assert_eq!(
        call32(
            &mut vm,
            "_arg_u32_u8",
            &|c| set_hlde(c, 0x0001_0005),
            &[StackArg::U8(10)],
        ),
        0x0000_FFFB
    );

    // Bitwise & shifts
    let x = 0xABCDEF12u32;
    let sh = 5u8;
    let exp_bit = ((x & 0x0FF0_F00F) | 0x0001_0000) ^ ((((x << 4) >> sh) >> 16) << 16);
    assert_eq!(
        call32(
            &mut vm,
            "_bit_and_shift_u32",
            &|c| set_hlde(c, x),
            &[StackArg::U8(sh)],
        ),
        exp_bit
    );

    // 32-bit unsigned mul / div / rem
    let ma = 123_456u32;
    let mb = 789u32;
    assert_eq!(
        call32(
            &mut vm,
            "_mul_div_rem_u32",
            &|c| set_hlde(c, ma),
            &[StackArg::U32(mb)],
        ),
        (ma.wrapping_mul(1000) / mb).wrapping_add(ma % mb)
    );

    // Signed i32: negative comparisons, div, rem, arith shr, neg
    let sa: i32 = -123_457;
    let sb: i32 = -17;
    let exp_s1 = ((sa / sb).wrapping_add(sa % sb) >> 2).wrapping_sub(1) as u32;
    assert_eq!(
        call32(
            &mut vm,
            "_signed_i32_ops",
            &|c| set_hlde(c, sa as u32),
            &[StackArg::U32(sb as u32)],
        ),
        exp_s1
    );
    let sa2: i32 = 1000;
    let sb2: i32 = -200;
    let exp_s2 = ((-sa2) >> 2).wrapping_sub(1) as u32;
    assert_eq!(
        call32(
            &mut vm,
            "_signed_i32_ops",
            &|c| set_hlde(c, sa2 as u32),
            &[StackArg::U32(sb2 as u32)],
        ),
        exp_s2
    );

    // 4-byte struct fields via IX + sign/zero-extending casts
    let exp_box = 1_000_000u32.wrapping_add(500).wrapping_add((-7i8 as i32) as u32);
    assert_eq!(
        call32(
            &mut vm,
            "_run_box_test",
            &|c| set_hlde(c, 1_000_000),
            &[StackArg::U8(-7i8 as u8), StackArg::U16(500)],
        ),
        exp_box
    );
}

#[test]
fn z80_e2e_mem_write_fixed_addr_and_extern_statics() {
    let ext_asm = r#"
        .module ext_data
        .optsdcc -mz80 sdcccall(1)
        .area   _DATA
_EXT_U16::
        .ds     2
_EXT_STRUCT::
        .ds     4
        .area   _INITIALIZED
        .area   _INITIALIZER
        .area   _CODE
"#;

    let src = r#"
        struct CapsuleState {
            x: u8,
            y: u8,
            score: u16,
        }

        struct ExtPair {
            lo: u8,
            hi: u8,
            w: u16,
        }

        static mut G_STATE: CapsuleState @ 0xEC00;

        extern "asm" {
            static mut _EXT_U16: u16;
            static mut _EXT_STRUCT: ExtPair;
        }

        pub fn run_io_and_shared(tag: u8, tvram_word: u16) -> u16 {
            G_STATE.x = tag;
            G_STATE.y = unsafe { mem_read_u8(0xEC10) } +% 3u8;
            G_STATE.score = unsafe { mem_read_u16(0xEC12) } +% tvram_word;

            _EXT_U16 = _EXT_U16 +% 0x0102u16;
            _EXT_STRUCT.lo = G_STATE.x;
            _EXT_STRUCT.hi = G_STATE.y;
            _EXT_STRUCT.w = _EXT_U16;

            unsafe { mem_write_u8(0xF3C8, G_STATE.y) };
            unsafe { mem_write_u16(0xF3CA, G_STATE.score) };

            G_STATE.score
        }
    "#;

    let prog = aun_front::compile_str(0, src).expect("aun_front compile should succeed");
    let layout = aun_z80::uchiguri::allocate_uchiguri(&prog, 0xC000).expect("layout succeeds");
    assert_eq!(
        layout.overlay_base, layout.ram_base,
        "fixed-address and extern statics must consume 0B of __aun_ram globals"
    );
    let (sdas, _ram_bytes, _max_stack) = compile_z80_sdasz80(
        "io_shared",
        &prog,
        CompileOptions {
            ram_base: 0xC000,
            ..CompileOptions::release()
        },
    )
    .expect("compile_z80_sdasz80 should succeed");

    // Emitted instructions access 0xEC00 / _EXT_* directly without touching __aun_ram
    assert!(
        !sdas.contains("(__aun_ram"),
        "expected no instruction references to __aun_ram:\n{sdas}"
    );
    assert!(sdas.contains(".globl  _EXT_U16"));
    assert!(sdas.contains(".globl  _EXT_STRUCT"));

    let tmp = TempDirGuard::new("issue2_sdas");
    let ext_s = tmp.path.join("ext_data.s");
    let ext_rel = tmp.path.join("ext_data.rel");
    fs::write(&ext_s, ext_asm).unwrap();
    assemble_sdasz80(&ext_s, &ext_rel);

    let aun_s = tmp.path.join("io_shared.s");
    let aun_rel = tmp.path.join("io_shared.rel");
    fs::write(&aun_s, &sdas).unwrap();
    assemble_sdasz80(&aun_s, &aun_rel);

    let img = link_sdldz80(
        &tmp.path.join("issue2_img"),
        &[ext_rel.as_path(), aun_rel.as_path()],
    );

    let mut vm = DriverVm::from_image(img);
    let ext_u16_addr = vm.sym("_EXT_U16");
    let ext_struct_addr = vm.sym("_EXT_STRUCT");
    let fn_addr = vm.sym("_run_io_and_shared");

    // Seed input memory & extern global before calling
    vm.cpu.write8(0xEC10, 0x20);
    vm.cpu.write16(0xEC12, 0x1000);
    vm.cpu.write16(ext_u16_addr, 0x0304);

    // Call `run_io_and_shared(0x7A, 0x0055)` under sdcccall(1): A = u8, DE = u16
    vm.cpu.sp = 0xF000;
    vm.cpu.write8(0xFFFF, 0x76);
    vm.cpu.push16(0xFFFF);
    vm.cpu.a = 0x7A;
    vm.cpu.set_de(0x0055);
    vm.cpu.pc = fn_addr;
    vm.cpu.halted = false;
    while !vm.cpu.halted {
        assert!(vm.cpu.steps < 1_000_000);
        vm.cpu.step(&mut vm.hal);
    }
    assert_eq!(vm.cpu.sp, 0xF000);
    // 16-bit sdcccall(1) return in DE
    assert_eq!(vm.cpu.de(), 0x1055);

    // Verify fixed-address struct @ 0xEC00
    assert_eq!(vm.cpu.read8(0xEC00), 0x7A);
    assert_eq!(vm.cpu.read8(0xEC01), 0x23);
    assert_eq!(vm.cpu.read16(0xEC02), 0x1055);

    // Verify mem_write_u8 / mem_write_u16 targets (TVRAM 0xF3C8 / 0xF3CA)
    assert_eq!(vm.cpu.read8(0xF3C8), 0x23);
    assert_eq!(vm.cpu.read16(0xF3CA), 0x1055);

    // Verify extern "asm" statics (_EXT_U16 and _EXT_STRUCT)
    assert_eq!(vm.cpu.read16(ext_u16_addr), 0x0406);
    assert_eq!(vm.cpu.read8(ext_struct_addr), 0x7A);
    assert_eq!(vm.cpu.read8(ext_struct_addr + 1), 0x23);
    assert_eq!(vm.cpu.read16(ext_struct_addr + 2), 0x0406);
}

#[test]
fn z80_e2e_include_and_extern_rom_const() {
    let ext_asm = r#"
        .module ext_rom_data
        .optsdcc -mz80 sdcccall(1)
        .area   _DATA
        .area   _INITIALIZED
        .area   _INITIALIZER
        .area   _CODE
_EXT_LUT::
        .db     0x10, 0x20, 0x30, 0x40
"#;

    let tmp = TempDirGuard::new("issue3_include");
    let data_dir = tmp.path.join("gen");
    fs::create_dir_all(&data_dir).unwrap();
    fs::write(
        data_dir.join("table_data.aun"),
        "const LOCAL_BIAS: u8 = 5u8;\nconst STAGE_LUT: [u8; 4] = [1u8, 3u8, 7u8, 9u8];\n",
    )
    .unwrap();
    let main_aun = tmp.path.join("main.aun");
    fs::write(
        &main_aun,
        r#"
            include!("gen/table_data.aun");

            extern "asm" {
                const _EXT_LUT: [u8; 4];
            }

            pub fn sample_tables(idx: u8) -> u8 {
                STAGE_LUT[idx] +% _EXT_LUT[idx] +% LOCAL_BIAS
            }
        "#,
    )
    .unwrap();

    let (_src, prog) = aun_front::compile_file(&main_aun).expect("compile_file should succeed");
    let (sdas, _ram_bytes, _max_stack) = compile_z80_sdasz80(
        "inc_test",
        &prog,
        CompileOptions {
            ram_base: 0xC000,
            ..CompileOptions::release()
        },
    )
    .expect("compile_z80_sdasz80 should succeed");

    assert!(sdas.contains(".globl  _EXT_LUT"));
    assert!(sdas.contains("STAGE_LUT:"));
    assert!(!sdas.contains("_EXT_LUT:"));

    let ext_s = tmp.path.join("ext_rom.s");
    let ext_rel = tmp.path.join("ext_rom.rel");
    fs::write(&ext_s, ext_asm).unwrap();
    assemble_sdasz80(&ext_s, &ext_rel);

    let aun_s = tmp.path.join("inc_test.s");
    let aun_rel = tmp.path.join("inc_test.rel");
    fs::write(&aun_s, &sdas).unwrap();
    assemble_sdasz80(&aun_s, &aun_rel);

    let img = link_sdldz80(
        &tmp.path.join("issue3_img"),
        &[ext_rel.as_path(), aun_rel.as_path()],
    );

    let mut vm = DriverVm::from_image(img);
    let fn_addr = vm.sym("_sample_tables");
    for (idx, expected) in [(0u8, 1 + 0x10 + 5), (1, 3 + 0x20 + 5), (2, 7 + 0x30 + 5), (3, 9 + 0x40 + 5)] {
        vm.cpu.sp = 0xF000;
        vm.cpu.write8(0xFFFF, 0x76);
        vm.cpu.push16(0xFFFF);
        vm.cpu.a = idx;
        vm.cpu.pc = fn_addr;
        vm.cpu.halted = false;
        while !vm.cpu.halted {
            assert!(vm.cpu.steps < 1_000_000);
            vm.cpu.step(&mut vm.hal);
        }
        assert_eq!(vm.cpu.sp, 0xF000);
        assert_eq!(vm.cpu.a, expected, "mismatch for idx={idx}");
    }
}

#[test]
fn z80_e2e_div_rem_u8_i8_u16_i16() {
    let src = r#"
        pub fn div_u16(a: u16, b: u16) -> u16 { a / b }
        pub fn rem_u16(a: u16, b: u16) -> u16 { a % b }
        pub fn div_i16(a: i16, b: i16) -> i16 { a / b }
        pub fn rem_i16(a: i16, b: i16) -> i16 { a % b }
        pub fn div_u8(a: u8, b: u8) -> u8 { a / b }
        pub fn rem_u8(a: u8, b: u8) -> u8 { a % b }
        pub fn div_i8(a: i8, b: i8) -> i8 { a / b }
        pub fn rem_i8(a: i8, b: i8) -> i8 { a % b }

        pub fn loop_live_bc(n: u8, x: u16, d: u16) -> u16 {
            let mut acc: u16 = 0u16;
            let mut i: u8 = 0u8;
            while i < n {
                let q: u16 = (x +% (i as u16)) / d;
                let r: u16 = (x +% (i as u16)) % (d as u8 as u16 +% 1u16);
                let q8: u8 = (i +% 10u8) / 3u8;
                let r8: u8 = (i +% 10u8) % 3u8;
                acc = acc +% q +% r +% (q8 as u16) +% (r8 as u16);
                i = i +% 1u8;
            }
            acc
        }
    "#;

    let prog = aun_front::compile_str(0, src).expect("compile should succeed");
    let (sdas, _ram, _stack) = compile_z80_sdasz80(
        "div_rem_e2e",
        &prog,
        CompileOptions {
            ram_base: 0xC000,
            ..CompileOptions::release()
        },
    )
    .expect("compile_z80_sdasz80 should succeed");

    let stub_asm = r#"
        .module issue7_stub
        .optsdcc -mz80 sdcccall(1)
        .area   _DATA
        .area   _INITIALIZED
        .area   _INITIALIZER
        .area   _CODE
"#;
    let tmp = TempDirGuard::new("issue7_div_rem");
    let stub_s = tmp.path.join("stub.s");
    let stub_rel = tmp.path.join("stub.rel");
    fs::write(&stub_s, stub_asm).unwrap();
    assemble_sdasz80(&stub_s, &stub_rel);

    let aun_s = tmp.path.join("div_rem_e2e.s");
    let aun_rel = tmp.path.join("div_rem_e2e.rel");
    fs::write(&aun_s, &sdas).unwrap();
    assemble_sdasz80(&aun_s, &aun_rel);
    let img = link_sdldz80(
        &tmp.path.join("issue7_img"),
        &[stub_rel.as_path(), aun_rel.as_path()],
    );
    let mut vm = DriverVm::from_image(img);

    let call16 = |vm: &mut DriverVm, sym: &str, a: u16, b: u16| -> u16 {
        let addr = vm.sym(sym);
        vm.cpu.sp = 0xF000;
        vm.cpu.write8(0xFFFF, 0x76);
        vm.cpu.push16(0xFFFF);
        vm.cpu.set_hl(a);
        vm.cpu.set_de(b);
        vm.cpu.pc = addr;
        vm.cpu.halted = false;
        while !vm.cpu.halted {
            assert!(vm.cpu.steps < 1_000_000, "infinite loop in {sym}");
            vm.cpu.step(&mut vm.hal);
        }
        assert_eq!(vm.cpu.sp, 0xF000);
        vm.cpu.de()
    };

    let call8 = |vm: &mut DriverVm, sym: &str, a: u8, b: u8| -> u8 {
        let addr = vm.sym(sym);
        vm.cpu.sp = 0xF000;
        vm.cpu.write8(0xFFFF, 0x76);
        vm.cpu.push16(0xFFFF);
        vm.cpu.a = a;
        vm.cpu.e = b;
        vm.cpu.pc = addr;
        vm.cpu.halted = false;
        while !vm.cpu.halted {
            assert!(vm.cpu.steps < 1_000_000, "infinite loop in {sym}");
            vm.cpu.step(&mut vm.hal);
        }
        assert_eq!(vm.cpu.sp, 0xF000);
        vm.cpu.a
    };

    for (a, b) in [
        (0u16, 1u16),
        (1000, 10),
        (65535, 1),
        (65535, 32768),
        (65535, 65535),
        (12345, 97),
        (10, 100),
    ] {
        assert_eq!(call16(&mut vm, "_div_u16", a, b), a / b, "u16 {a}/{b}");
        assert_eq!(call16(&mut vm, "_rem_u16", a, b), a % b, "u16 {a}%{b}");
    }

    for (a, b) in [
        (1000i16, 7i16),
        (-1000, 7),
        (1000, -7),
        (-1000, -7),
        (-32768, 2),
        (-32768, -2),
        (-32768, 3),
        (-32768, -32768),
        (100, -32768),
    ] {
        assert_eq!(
            call16(&mut vm, "_div_i16", a as u16, b as u16) as i16,
            a / b,
            "i16 {a}/{b}"
        );
        assert_eq!(
            call16(&mut vm, "_rem_i16", a as u16, b as u16) as i16,
            a % b,
            "i16 {a}%{b}"
        );
    }

    for (a, b) in [(0u8, 1u8), (255, 1), (255, 128), (255, 255), (200, 13), (7, 20)] {
        assert_eq!(call8(&mut vm, "_div_u8", a, b), a / b, "u8 {a}/{b}");
        assert_eq!(call8(&mut vm, "_rem_u8", a, b), a % b, "u8 {a}%{b}");
    }

    for (a, b) in [
        (100i8, 7i8),
        (-100, 7),
        (100, -7),
        (-100, -7),
        (-128, 2),
        (-128, -2),
        (-128, 3),
        (-128, -128),
    ] {
        assert_eq!(
            call8(&mut vm, "_div_i8", a as u8, b as u8) as i8,
            a / b,
            "i8 {a}/{b}"
        );
        assert_eq!(
            call8(&mut vm, "_rem_i8", a as u8, b as u8) as i8,
            a % b,
            "i8 {a}%{b}"
        );
    }

    // Check loop with live u8/u16 variables across div/rem calls (BC survival check)
    let addr = vm.sym("_loop_live_bc");
    let n: u8 = 5;
    let x: u16 = 1234;
    let d: u16 = 17;
    vm.cpu.sp = 0xF000;
    vm.cpu.write8(0xFFFF, 0x76);
    vm.cpu.a = n;
    vm.cpu.set_de(x);
    vm.cpu.push16(d);
    vm.cpu.push16(0xFFFF);
    vm.cpu.pc = addr;
    vm.cpu.halted = false;
    while !vm.cpu.halted {
        assert!(vm.cpu.steps < 1_000_000);
        vm.cpu.step(&mut vm.hal);
    }
    assert_eq!(vm.cpu.sp, 0xF000);
    let mut expected: u16 = 0;
    for i in 0..n {
        let xi = x.wrapping_add(i as u16);
        let q = xi / d;
        let r = xi % ((d as u8 as u16).wrapping_add(1));
        let q8 = i.wrapping_add(10) / 3;
        let r8 = i.wrapping_add(10) % 3;
        expected = expected
            .wrapping_add(q)
            .wrapping_add(r)
            .wrapping_add(q8 as u16)
            .wrapping_add(r8 as u16);
    }
    assert_eq!(vm.cpu.de(), expected, "loop_live_bc mismatch");
}

#[test]
fn z80_e2e_rom_strings_byte_strings_and_array_ref_slices() {
    let src = r#"
        const HEADER: [u8; 4] = b"AUN!";

        fn fill_from_str(dst: &mut [u8; 6], tag: &const [u8]) {
            let n: u16 = tag.len();
            let mut i: u16 = 0u16;
            while i < n && i < dst.len() {
                dst[i] = tag[i];
                i = i +% 1u16;
            }
            dst[4] = HEADER[0];
            dst[5] = b"\x21"[0];
        }

        fn sum_bytes(s: &[u8]) -> u16 {
            let mut sum: u16 = 0u16;
            let mut i: u16 = 0u16;
            while i < s.len() {
                sum = sum +% (s[i] as u16);
                i = i +% 1u16;
            }
            sum
        }

        pub fn check_strings(flag: u8) -> u16 {
            let mut buf: [u8; 6] = [0u8; 6];
            if flag != 0u8 {
                fill_from_str(&mut buf, "ABCD");
            } else {
                fill_from_str(&mut buf, b"WXYZ");
            }
            sum_bytes(&buf) +% ("OK".len() *% 100u16) +% ("OK"[1] as u16)
        }
    "#;

    let prog = aun_front::compile_str(0, src).expect("compile should succeed");
    let (sdas, _ram, _stack) = compile_z80_sdasz80(
        "str_slice_e2e",
        &prog,
        CompileOptions {
            ram_base: 0xC000,
            ..CompileOptions::release()
        },
    )
    .expect("compile_z80_sdasz80 should succeed");

    let stub_asm = r#"
        .module issue9_stub
        .optsdcc -mz80 sdcccall(1)
        .area   _DATA
        .area   _INITIALIZED
        .area   _INITIALIZER
        .area   _CODE
"#;
    let tmp = TempDirGuard::new("issue9_strings");
    let stub_s = tmp.path.join("stub.s");
    let stub_rel = tmp.path.join("stub.rel");
    fs::write(&stub_s, stub_asm).unwrap();
    assemble_sdasz80(&stub_s, &stub_rel);

    let aun_s = tmp.path.join("str_slice_e2e.s");
    let aun_rel = tmp.path.join("str_slice_e2e.rel");
    fs::write(&aun_s, &sdas).unwrap();
    assemble_sdasz80(&aun_s, &aun_rel);
    let img = link_sdldz80(
        &tmp.path.join("issue9_img"),
        &[stub_rel.as_path(), aun_rel.as_path()],
    );
    let mut vm = DriverVm::from_image(img);
    let fn_addr = vm.sym("_check_strings");

    for flag in [1u8, 0u8] {
        vm.cpu.sp = 0xF000;
        vm.cpu.write8(0xFFFF, 0x76);
        vm.cpu.push16(0xFFFF);
        vm.cpu.a = flag;
        vm.cpu.pc = fn_addr;
        vm.cpu.halted = false;
        while !vm.cpu.halted {
            assert!(vm.cpu.steps < 1_000_000);
            vm.cpu.step(&mut vm.hal);
        }
        assert_eq!(vm.cpu.sp, 0xF000);
        let tag = if flag != 0 { b"ABCD" } else { b"WXYZ" };
        let expected: u16 = tag.iter().map(|&b| b as u16).sum::<u16>()
            + (b'A' as u16)
            + 0x21
            + 2 * 100
            + (b'K' as u16);
        assert_eq!(vm.cpu.de(), expected, "flag={flag}");
    }
}

#[test]
fn z80_e2e_addr_of_fn_fixed_indirect_call_sdcccall_stack_and_volatile() {
    let ext_c = r#"
#include <stdint.h>
uint16_t ext_stack_calc(uint8_t a, uint8_t b, uint8_t c_stack, uint16_t d_stack) {
    return (uint16_t)a + ((uint16_t)b << 1) + ((uint16_t)c_stack * 3u) + d_stack;
}
"#;
    let ext_asm = r#"
        .module issue10_ext
        .optsdcc -mz80 sdcccall(1)
        .area   _DATA
_VDP_TICK::
        .ds     1
        .area   _CODE
        .globl  _ext_cb
_ext_cb::
        add     a, #10
        ld      (0xF201), a
        ret
"#;
    let src = r#"
        struct Pair {
            a: u16,
            b: u16,
        }

        volatile static mut ISR_ACC: u8 @ 0xF208;

        extern "asm" {
            volatile static mut _VDP_TICK: u8;
            fn _ext_cb(x: u8 in a);
            fn _bios_poke(v: u8 in a) @ 0x4000;
            fn _ext_stack_calc(a: u8 in a, b: u8 in l, c: u8 in stack, d: u16 in stack) -> u16 in de;
        }
        extern "asm" {
            const _ext_cb: u8;
        }

        fn bump_pair(p: &mut Pair) {
            p.a = p.a +% 5u16;
            p.b = p.b +% (ISR_ACC as u16);
        }

        fn helper_u16(v: u16) {
            unsafe { mem_write_u16_volatile(0xF202u16, v +% (_VDP_TICK as u16)) };
        }

        pub fn check_issue10(flag: u8) -> u16 {
            _bios_poke(0x42u8);
            let poke_addr: u16 = addr_of(_bios_poke);
            unsafe { call_u16(poke_addr, 0x77u8) };

            let cb_addr: u16 = addr_of(_ext_cb);
            unsafe { call_u16(cb_addr, 5u8) };

            let h_addr: u16 = addr_of(helper_u16);
            unsafe { call_u16(h_addr, 0x1200u16) };

            let mut p = Pair { a: 10u16, b: 20u16 };
            let bp_addr: u16 = addr_of(bump_pair);
            unsafe { call_u16(bp_addr, &mut p) };

            let mut acc: u16 = 0u16;
            let mut i: u8 = 0u8;
            while i < 3u8 {
                acc = acc +% _ext_stack_calc(1u8, i, flag, 0x0100u16);
                i = i +% 1u8;
            }
            let r1 = unsafe { mem_read_u8_volatile(0xF210u16) };
            let r2 = unsafe { mem_read_u8_volatile(0xF210u16) };
            acc +% p.a +% p.b +% (r1 as u16) +% (r2 as u16)
        }
"#;
    let prog = aun_front::compile_str(0, src).expect("Issue #10 front compile");
    let (sdas, _ram_bytes, _max_stack) = compile_z80_sdasz80(
        "issue10_e2e",
        &prog,
        CompileOptions {
            ram_base: 0xC000,
            ..CompileOptions::release()
        },
    )
    .expect("compile_z80_sdasz80 should succeed");

    // 1. Fixed-addr extern fn does NOT emit `.globl`, duplicate `_ext_cb` `.globl` deduplicates to 1.
    assert!(
        !sdas.contains(".globl  _bios_poke") && sdas.contains("0x4000"),
        "expected fixed address call 0x4000 without `.globl _bios_poke`:\n{sdas}"
    );
    assert_eq!(
        sdas.lines()
            .filter(|l| l.trim() == ".globl  _ext_cb")
            .count(),
        1,
        "expected deduplicated `.globl _ext_cb`:\n{sdas}"
    );
    // 2. Both consecutive volatile reads from 0xF210 are preserved in final assembly!
    assert_eq!(
        sdas.matches("ld\ta, (0xF210)").count() + sdas.matches("ld      a, (0xF210)").count() + sdas.matches("ld a, (0xF210)").count(),
        2,
        "both consecutive volatile reads must survive optimization:\n{sdas}"
    );

    let tmp = TempDirGuard::new("aun_e2e_issue10");
    let c_path = tmp.path.join("ext.c");
    let c_rel = tmp.path.join("ext.rel");
    fs::write(&c_path, ext_c).unwrap();
    let sdcc_out = Command::new("sdcc")
        .args(["-mz80", "--sdcccall", "1", "-c"])
        .arg(&c_path)
        .arg("-o")
        .arg(&c_rel)
        .output()
        .expect("run sdcc");
    assert!(
        sdcc_out.status.success(),
        "sdcc failed: {}",
        String::from_utf8_lossy(&sdcc_out.stderr)
    );

    let ext_s = tmp.path.join("ext_asm.s");
    let ext_rel = tmp.path.join("ext_asm.rel");
    fs::write(&ext_s, ext_asm).unwrap();
    assemble_sdasz80(&ext_s, &ext_rel);

    let aun_s = tmp.path.join("issue10_e2e.s");
    let aun_rel = tmp.path.join("issue10_e2e.rel");
    fs::write(&aun_s, &sdas).unwrap();
    assemble_sdasz80(&aun_s, &aun_rel);

    let img = link_sdldz80(
        &tmp.path.join("issue10_img"),
        &[c_rel.as_path(), ext_rel.as_path(), aun_rel.as_path()],
    );
    let mut vm = DriverVm::from_image(img);
    let fn_addr = vm.sym("_check_issue10");
    let vdp_addr = vm.sym("_VDP_TICK");

    // Place fixed-address routine at 0x4000: `ld (0xF200), a; ret`
    vm.cpu.write8(0x4000, 0x32);
    vm.cpu.write8(0x4001, 0x00);
    vm.cpu.write8(0x4002, 0xF2);
    vm.cpu.write8(0x4003, 0xC9);
    vm.cpu.write8(vdp_addr, 0x07);
    vm.cpu.write8(0xF208, 3);
    vm.cpu.write8(0xF210, 0x11);

    vm.cpu.sp = 0xF000;
    vm.cpu.write8(0xFFFF, 0x76);
    vm.cpu.push16(0xFFFF);
    vm.cpu.a = 4; // flag = 4
    vm.cpu.pc = fn_addr;
    vm.cpu.halted = false;
    while !vm.cpu.halted {
        assert!(vm.cpu.steps < 1_000_000, "Z80 step timeout");
        vm.cpu.step(&mut vm.hal);
    }
    assert_eq!(vm.cpu.sp, 0xF000);
    assert_eq!(vm.cpu.read8(0xF200), 0x77);
    assert_eq!(vm.cpu.read8(0xF201), 15);
    assert_eq!(vm.cpu.read16(0xF202), 0x1207);
    // acc = sum_{i=0..3} (1 + 2*i + 3*4 + 0x0100) = 269 + 271 + 273 = 813
    // p.a = 10 + 5 = 15, p.b = 20 + 3 = 23, r1 + r2 = 0x11 + 0x11 = 34
    assert_eq!(vm.cpu.de(), 813 + 15 + 23 + 34);
}

#[test]
fn z80_e2e_direct_aggregate_memset_shadowing_and_mul16() {
    let ext_asm = r#"
        .module issue11_ext
        .optsdcc -mz80 sdcccall(1)
        .area   _DATA
        .area   _INITIALIZED
        .area   _INITIALIZER
        .area   _CODE
        .globl  _sum_pair_ptrs
_sum_pair_ptrs::
        ld      a, (hl)
        inc     hl
        ld      b, (hl)
        ex      de, hl
        add     a, (hl)
        ld      e, a
        ld      d, #0
        ld      l, b
        ld      h, #0
        add     hl, de
        ex      de, hl
        ret
"#;
    let src = r#"
        const LUT_A: [u8; 4] = [3u8, 7u8, 11u8, 13u8];
        const LUT_B: [u8; 4] = [5u8, 9u8, 15u8, 19u8];

        struct Pair11 {
            x: u16,
            y: u16,
        }

        extern "asm" {
            fn _sum_pair_ptrs(a: u16 in hl, b: u16 in de) -> u16 in de;
        }

        pub fn check_issue11(row: u16, idx: u16) -> u16 {
            let mut line: [u8; 44] = [b' '; 44];
            let words: [u16; 8] = [0x0102u16; 8];
            let s = Pair11 { x: 10u16, y: 20u16 };
            let s = Pair11 { x: s.y +% 1u16, y: s.x +% 2u16 };
            line[idx] = 10u8;
            let psum = _sum_pair_ptrs(addr_of(LUT_A), addr_of(LUT_B));
            (row *% 120u16)
                +% (line[0] as u16)
                +% (line[43] as u16)
                +% (line[idx] as u16)
                +% words[7]
                +% s.x
                +% s.y
                +% psum
        }
"#;
    let prog = aun_front::compile_str(0, src).expect("Issue #11 front compile");
    let (sdas, ram_bytes, _max_stack) = compile_z80_sdasz80(
        "issue11_e2e",
        &prog,
        CompileOptions {
            ram_base: 0xC000,
            ..CompileOptions::release()
        },
    )
    .expect("compile_z80_sdasz80 should succeed");

    // 44B line + 16B words + 8B shadowed Pair11 structs = 68B + tiny scratch (< 100B)
    assert!(
        ram_bytes < 100,
        "expected no double-allocated [u8; 44] buffer (got {ram_bytes}B):\n{sdas}"
    );
    assert!(
        !sdas.contains("0x0078"),
        "expected folded row *% 120u16 without 0x0078 literal:\n{sdas}"
    );

    let tmp = TempDirGuard::new("aun_e2e_issue11");
    let ext_s = tmp.path.join("ext11.s");
    let ext_rel = tmp.path.join("ext11.rel");
    fs::write(&ext_s, ext_asm).unwrap();
    assemble_sdasz80(&ext_s, &ext_rel);

    let aun_s = tmp.path.join("issue11_e2e.s");
    let aun_rel = tmp.path.join("issue11_e2e.rel");
    fs::write(&aun_s, &sdas).unwrap();
    assemble_sdasz80(&aun_s, &aun_rel);

    let img = link_sdldz80(
        &tmp.path.join("issue11_img"),
        &[ext_rel.as_path(), aun_rel.as_path()],
    );
    let mut vm = DriverVm::from_image(img);
    let fn_addr = vm.sym("_check_issue11");

    vm.cpu.sp = 0xF000;
    vm.cpu.write8(0xFFFF, 0x76);
    vm.cpu.push16(0xFFFF);
    vm.cpu.set_hl(3);
    vm.cpu.set_de(5);
    vm.cpu.pc = fn_addr;
    vm.cpu.halted = false;
    while !vm.cpu.halted {
        assert!(vm.cpu.steps < 1_000_000);
        vm.cpu.step(&mut vm.hal);
    }
    assert_eq!(vm.cpu.sp, 0xF000);
    // 3 * 120 = 360; line[0]=32, line[43]=32, line[5]=10 -> 74; words[7]=0x0102=258;
    // s.x=21, s.y=12 -> 33; psum = 3 + 7 + 5 = 15. Total = 360 + 74 + 258 + 33 + 15 = 740
    assert_eq!(vm.cpu.de(), 740);
}

#[test]
fn z80_e2e_multi_file_mod_use_and_whole_program_lto() {
    let ext_asm = r#"
        .module mod_lto_ext
        .optsdcc -mz80 sdcccall(1)
        .area   _DATA
        .area   _INITIALIZED
        .area   _INITIALIZER
        .area   _CODE
        .globl  _ext_mul2
_ext_mul2::
        add     a, a
        ret
"#;
    let tmp = TempDirGuard::new("aun_e2e_mod_lto");
    fs::write(
        tmp.path.join("utils.aun"),
        r#"
pub struct Pair {
    a: u8,
    b: u8,
}

pub fn pair_sum(p: &Pair) -> u16 {
    (p.a as u16) +% (p.b as u16)
}
"#,
    )
    .unwrap();
    fs::write(
        tmp.path.join("audio.aun"),
        r#"
static mut BIAS: u8;

extern "asm" {
    fn _ext_mul2(v: u8 in a) -> u8 in a clobbers(A, F);
}

fn helper(v: u8) -> u16 {
    (_ext_mul2(v) +% BIAS) as u16
}

pub fn audio_init() {
    BIAS = 5u8;
}

pub fn audio_add(v: u8) -> u16 {
    helper(v) +% 10u16
}
"#,
    )
    .unwrap();
    fs::write(
        tmp.path.join("main.aun"),
        r#"
mod utils;
use utils::{Pair, pair_sum};
use audio::{audio_add, audio_init};

extern "asm" {
    fn _ext_mul2(v: u8 in a) -> u8 in a clobbers(A, F);
}

fn helper(v: u8) -> u16 {
    (_ext_mul2(v) as u16) +% 100u16
}

pub fn main_run(x: u8) -> u16 {
    audio_init();
    let p = Pair { a: x, b: x +% 2u8 };
    pair_sum(&p) +% helper(x) +% audio_add(3u8)
}
"#,
    )
    .unwrap();

    let main_p = tmp.path.join("main.aun");
    let audio_p = tmp.path.join("audio.aun");
    let (_, prog) = aun_front::compile_files(&[main_p.as_path(), audio_p.as_path()])
        .expect("multi-file mod/use LTO front compile");
    let (sdas, _ram_bytes, _max_stack) = compile_z80_sdasz80(
        "mod_lto_e2e",
        &prog,
        CompileOptions {
            ram_base: 0xC000,
            ..CompileOptions::release()
        },
    )
    .expect("compile_z80_sdasz80 should succeed");

    // Both top-level units' `pub fn`s are exported as C ABI wrappers, while submodule `pair_sum` is internal.
    assert!(sdas.contains(".globl  _main_run"));
    assert!(sdas.contains(".globl  _audio_add"));
    assert!(!sdas.contains(".globl  _pair_sum"));

    let ext_s = tmp.path.join("ext_mod.s");
    let ext_rel = tmp.path.join("ext_mod.rel");
    fs::write(&ext_s, ext_asm).unwrap();
    assemble_sdasz80(&ext_s, &ext_rel);

    let aun_s = tmp.path.join("mod_lto_e2e.s");
    let aun_rel = tmp.path.join("mod_lto_e2e.rel");
    fs::write(&aun_s, &sdas).unwrap();
    assemble_sdasz80(&aun_s, &aun_rel);

    let img = link_sdldz80(
        &tmp.path.join("mod_lto_img"),
        &[ext_rel.as_path(), aun_rel.as_path()],
    );
    let mut vm = DriverVm::from_image(img);

    let main_addr = vm.sym("_main_run");
    vm.cpu.sp = 0xF000;
    vm.cpu.write8(0xFFFF, 0x76);
    vm.cpu.push16(0xFFFF);
    vm.cpu.a = 7;
    vm.cpu.pc = main_addr;
    vm.cpu.halted = false;
    while !vm.cpu.halted {
        assert!(vm.cpu.steps < 1_000_000);
        vm.cpu.step(&mut vm.hal);
    }
    assert_eq!(vm.cpu.sp, 0xF000);
    // pair_sum(7, 9) = 16; main::helper(7) = 14 + 100 = 114; audio_add(3) = (6 + 5) + 10 = 21. Total = 151.
    assert_eq!(vm.cpu.de(), 151);

    // Verify `_audio_add` is also directly callable from C/ASM.
    let audio_addr = vm.sym("_audio_add");
    vm.cpu.sp = 0xF000;
    vm.cpu.write8(0xFFFF, 0x76);
    vm.cpu.push16(0xFFFF);
    vm.cpu.a = 4;
    vm.cpu.pc = audio_addr;
    vm.cpu.halted = false;
    while !vm.cpu.halted {
        assert!(vm.cpu.steps < 1_000_000);
        vm.cpu.step(&mut vm.hal);
    }
    assert_eq!(vm.cpu.sp, 0xF000);
    // (4*2 + 5) + 10 = 23
    assert_eq!(vm.cpu.de(), 23);
}

#[test]
fn z80_e2e_bin_links_external_sdasz80_files() {
    let ext_s1 = r#"
        .module ext_data_and_math
        .optsdcc -mz80 sdcccall(1)
        .area   _DATA
_EXT_STATE::
        .ds     1
        .area   _CODE
        .globl  _ext_step
_ext_step::
        ld      hl, #_EXT_STATE
        add     a, (hl)
1$:
        inc     a
        dec     l
        jr      z, 1$
        ld      (_EXT_STATE), a
        ret
"#;
    let ext_s2 = r#"
        .module ext_helper2
        .area   _CODE
        .globl  _ext_double_de
_ext_double_de::
        ex      de, hl
        add     hl, hl
        ex      de, hl
        ret
"#;
    let aun_src = r#"
        extern "asm" {
            static mut _EXT_STATE: u8;
            fn _ext_step(delta: u8 in a) -> u8 in a clobbers(A, H, L, F);
            fn _ext_double_de(val: u16 in de) -> u16 in de clobbers(D, E, H, L, F);
        }

        pub fn main_bin_link(x: u8) -> u16 {
            _EXT_STATE = 10u8;
            let a = _ext_step(x);
            let b = _ext_step(2u8);
            _ext_double_de(((a as u16) +% (b as u16)) +% (_EXT_STATE as u16))
        }
"#;
    let prog = aun_front::compile_str(0, aun_src).expect("front compile");
    let out = aun_z80::compile_z80_with_options(
        &prog,
        &[ext_s1, ext_s2],
        CompileOptions {
            code_origin: 0x0100,
            ram_base: 0xC000,
            ..CompileOptions::release()
        },
    )
    .expect("compile_z80_with_options should link external .s files");

    let ext_state_addr = *out.symbols.get("_EXT_STATE").expect("_EXT_STATE symbol");
    assert!(ext_state_addr >= out.ram_base);
    assert!(out.ram_end >= ext_state_addr + 1);
    assert!(out.symbols.contains_key("_ext_step"));
    assert!(out.symbols.contains_key("_ext_double_de"));
    assert!(out.fn_tstates.contains_key("_ext_step"));

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    let fn_addr = *out.symbols.get("main_bin_link").expect("main_bin_link sym");

    cpu.sp = 0xF000;
    cpu.write8(0xFFFF, 0x76);
    cpu.push16(0xFFFF);
    cpu.a = 5;
    cpu.pc = fn_addr;
    cpu.halted = false;
    while !cpu.halted {
        assert!(cpu.steps < 100_000, "Z80 step timeout");
        cpu.step(&mut hal);
    }
    assert_eq!(cpu.sp, 0xF000);
    // _EXT_STATE=10 -> _ext_step(5)=10+5+1=16 -> _EXT_STATE=16 -> _ext_step(2)=16+2+1=19 -> _EXT_STATE=19
    // (16 + 19 + 19) * 2 = 108
    assert_eq!(cpu.read8(ext_state_addr), 19);
    assert_eq!(cpu.hl(), 108);
}

#[test]
fn z80_e2e_sdcccall1_u16_u8_and_extern_callback_uchiguri() {
    let ext_c = r#"
#include <stdint.h>
typedef struct {
    uint16_t score;
    uint8_t fever;
} GameState;

extern uint16_t add_fever(GameState *gs, uint8_t amt);

uint16_t c_call_add_fever(GameState *gs, uint8_t amt) {
    return add_fever(gs, amt) + add_fever(gs, 3);
}
"#;
    let ext_asm = r#"
        .module issue14_ext
        .optsdcc -mz80 sdcccall(1)
        .area   _DATA
_G_ASM_GS::
        .ds     3
        .area   _CODE
        .globl  _add_fever
        .globl  _asm_call_u16_u8
        .globl  _asm_step_with_cb
_asm_call_u16_u8::
        ld      hl, #_G_ASM_GS
        ld      (hl), #0x0A
        inc     hl
        ld      (hl), #0x00
        inc     hl
        ld      (hl), #0x01
        ld      a, #2
        push    af
        inc     sp
        ld      hl, #_G_ASM_GS
        call    _add_fever
        ret
_asm_step_with_cb::
        ; Call back into Aun `pub fn add_fever(gs, amt)` while caller `main_with_cb` has live locals!
        push    af
        inc     sp
        call    _add_fever
        ret
"#;
    let aun_src = r#"
        struct GameState {
            score: u16,
            fever: u8,
        }

        extern "asm" {
            static mut _G_ASM_GS: GameState;
            fn _asm_step_with_cb(gs: &mut GameState in hl, amt: u8 in a) -> u16 in de
                clobbers(AF, BC, DE, HL);
        }

        pub fn add_fever(gs: &mut GameState, amt: u8) -> u16 {
            let mut bonus: u16 = (amt as u16) *% 10u16;
            let mut next_f: u8 = gs.fever +% amt;
            let mut extra: u16 = (next_f as u16) +% bonus;
            gs.fever = next_f;
            gs.score = gs.score +% extra;
            gs.score
        }

        pub fn main_with_cb(amt: u8) -> u16 {
            let mut gs = GameState { score: 100u16, fever: 4u8 };
            let mut saved_a: u16 = (amt as u16) +% 11u16;
            let mut saved_b: u16 = saved_a *% 3u16;
            let mut saved_c: u16 = saved_b +% 7u16;
            let ret_cb = _asm_step_with_cb(&mut gs, amt);
            // If Uchiguri overlapped `main_with_cb` and `add_fever`, saved_a/b/c or gs would corrupt!
            ret_cb +% saved_a +% saved_b +% saved_c +% (gs.fever as u16)
        }
"#;
    let prog = aun_front::compile_str(0, aun_src).expect("Issue #14 front compile");
    let (sdas, _ram_bytes, _max_stack) = compile_z80_sdasz80(
        "issue14_e2e",
        &prog,
        CompileOptions {
            ram_base: 0xC000,
            ..CompileOptions::release()
        },
    )
    .expect("compile_z80_sdasz80 should succeed");

    let tmp = TempDirGuard::new("aun_e2e_issue14");
    let c_path = tmp.path.join("ext14.c");
    let c_rel = tmp.path.join("ext14.rel");
    fs::write(&c_path, ext_c).unwrap();
    let sdcc_out = Command::new("sdcc")
        .args(["-mz80", "--sdcccall", "1", "-c"])
        .arg(&c_path)
        .arg("-o")
        .arg(&c_rel)
        .output()
        .expect("run sdcc");
    assert!(
        sdcc_out.status.success(),
        "sdcc failed: {}",
        String::from_utf8_lossy(&sdcc_out.stderr)
    );

    let ext_s = tmp.path.join("ext14_asm.s");
    let ext_rel = tmp.path.join("ext14_asm.rel");
    fs::write(&ext_s, ext_asm).unwrap();
    assemble_sdasz80(&ext_s, &ext_rel);

    let aun_s = tmp.path.join("issue14_e2e.s");
    let aun_rel = tmp.path.join("issue14_e2e.rel");
    fs::write(&aun_s, &sdas).unwrap();
    assemble_sdasz80(&aun_s, &aun_rel);

    let img = link_sdldz80(
        &tmp.path.join("issue14_img"),
        &[c_rel.as_path(), ext_rel.as_path(), aun_rel.as_path()],
    );
    let mut vm = DriverVm::from_image(img);

    // 1. Hand-written Z80 asm calling `_add_fever` with `--sdcccall 1` `(HL, stack 1B)`
    let asm_caller = vm.sym("_asm_call_u16_u8");
    vm.cpu.sp = 0xF000;
    vm.cpu.write8(0xFFFF, 0x76);
    vm.cpu.push16(0xFFFF);
    vm.cpu.pc = asm_caller;
    vm.cpu.halted = false;
    while !vm.cpu.halted {
        assert!(vm.cpu.steps < 100_000);
        vm.cpu.step(&mut vm.hal);
    }
    assert_eq!(vm.cpu.sp, 0xF000, "callee must clean 1-byte stack arg");
    // score=10, fever=1, amt=2 -> next_f=3, bonus=20, extra=23 -> score=33
    assert_eq!(vm.cpu.de(), 33);

    // 2. SDCC C calling `_add_fever(&gs, 5)` then `_add_fever(&gs, 3)`
    let gs_addr = vm.sym("_G_ASM_GS");
    vm.cpu.write16(gs_addr, 100);
    vm.cpu.write8(gs_addr + 2, 1);
    let c_caller = vm.sym("_c_call_add_fever");
    vm.cpu.sp = 0xF000;
    vm.cpu.sp = vm.cpu.sp.wrapping_sub(1);
    vm.cpu.write8(vm.cpu.sp, 5);
    vm.cpu.write8(0xFFFF, 0x76);
    vm.cpu.push16(0xFFFF);
    vm.cpu.set_hl(gs_addr);
    vm.cpu.pc = c_caller;
    vm.cpu.halted = false;
    while !vm.cpu.halted {
        assert!(vm.cpu.steps < 100_000);
        vm.cpu.step(&mut vm.hal);
    }
    // call1(5): next_f=6, bonus=50, extra=56 -> score=156
    // call2(3): next_f=9, bonus=30, extra=39 -> score=195
    // total = 156 + 195 = 351
    assert_eq!(vm.cpu.de(), 351);
    assert_eq!(vm.cpu.read16(gs_addr), 195);
    assert_eq!(vm.cpu.read8(gs_addr + 2), 9);

    // 3. `main_with_cb(2)` calls extern `_asm_step_with_cb` which calls back into `add_fever`
    let main_cb = vm.sym("_main_with_cb");
    vm.cpu.sp = 0xF000;
    vm.cpu.write8(0xFFFF, 0x76);
    vm.cpu.push16(0xFFFF);
    vm.cpu.a = 2;
    vm.cpu.pc = main_cb;
    vm.cpu.halted = false;
    while !vm.cpu.halted {
        assert!(vm.cpu.steps < 100_000);
        vm.cpu.step(&mut vm.hal);
    }
    assert_eq!(vm.cpu.sp, 0xF000);
    // amt=2, gs={100,4}: cb -> next_f=6, bonus=20, extra=26 -> score=126
    // saved_a=13, saved_b=39, saved_c=46, gs.fever=6 -> 126+13+39+46+6 = 230
    assert_eq!(vm.cpu.de(), 230);
}

#[test]
fn z80_e2e_if_else_struct_copy() {
    let ext_asm = r#"
        .module issue15_ext
        .optsdcc -mz80 sdcccall(1)
        .area   _DATA
        .area   _INITIALIZED
        .area   _INITIALIZER
        .area   _CODE
"#;
    let aun_src = r#"
        struct Pair {
            a: i16,
            b: i16,
        }

        struct SoftSpring2D {
            x: i16,
            y: i16,
            vx: i16,
            vy: i16,
        }

        struct State {
            left: Pair,
            right: Pair,
            spring_l: SoftSpring2D,
            spring_r: SoftSpring2D,
        }

        static mut G: State @ 0xEC00;

        pub fn init_issue15() {
            G.left.a = 10i16;
            G.left.b = 20i16;
            G.right.a = 30i16;
            G.right.b = 40i16;
            G.spring_l.x = 100i16;
            G.spring_l.y = 200i16;
            G.spring_l.vx = 3i16;
            G.spring_l.vy = 4i16;
            G.spring_r.x = 500i16;
            G.spring_r.y = 600i16;
            G.spring_r.vx = 7i16;
            G.spring_r.vy = 8i16;
        }

        pub fn pick_pair(flag: bool) -> i16 {
            let p: Pair = if flag { G.right } else { G.left };
            let sp: SoftSpring2D = if flag { G.spring_r } else { G.spring_l };
            (p.a +% p.b) +% (sp.x +% sp.y +% sp.vx +% sp.vy)
        }
"#;
    let prog = aun_front::compile_str(0, aun_src).expect("Issue #15 front compile");
    let (sdas, _ram_bytes, _max_stack) = compile_z80_sdasz80(
        "issue15_e2e",
        &prog,
        CompileOptions {
            ram_base: 0xC000,
            ..CompileOptions::release()
        },
    )
    .expect("compile_z80_sdasz80 should succeed");

    let tmp = TempDirGuard::new("aun_e2e_issue15");
    let ext_s = tmp.path.join("ext15.s");
    let ext_rel = tmp.path.join("ext15.rel");
    fs::write(&ext_s, ext_asm).unwrap();
    assemble_sdasz80(&ext_s, &ext_rel);

    let aun_s = tmp.path.join("issue15_e2e.s");
    let aun_rel = tmp.path.join("issue15_e2e.rel");
    fs::write(&aun_s, &sdas).unwrap();
    assemble_sdasz80(&aun_s, &aun_rel);

    let img = link_sdldz80(
        &tmp.path.join("issue15_img"),
        &[ext_rel.as_path(), aun_rel.as_path()],
    );
    let mut vm = DriverVm::from_image(img);

    let init_addr = vm.sym("_init_issue15");
    vm.cpu.sp = 0xF000;
    vm.cpu.write8(0xFFFF, 0x76);
    vm.cpu.push16(0xFFFF);
    vm.cpu.pc = init_addr;
    vm.cpu.halted = false;
    while !vm.cpu.halted {
        assert!(vm.cpu.steps < 100_000);
        vm.cpu.step(&mut vm.hal);
    }

    let pick_addr = vm.sym("_pick_pair");
    vm.cpu.sp = 0xF000;
    vm.cpu.write8(0xFFFF, 0x76);
    vm.cpu.push16(0xFFFF);
    vm.cpu.a = 0; // false
    vm.cpu.pc = pick_addr;
    vm.cpu.halted = false;
    while !vm.cpu.halted {
        assert!(vm.cpu.steps < 100_000);
        vm.cpu.step(&mut vm.hal);
    }
    assert_eq!(vm.cpu.sp, 0xF000);
    // (10 + 20) + (100 + 200 + 3 + 4) = 337
    assert_eq!(vm.cpu.de(), 337);

    vm.cpu.sp = 0xF000;
    vm.cpu.write8(0xFFFF, 0x76);
    vm.cpu.push16(0xFFFF);
    vm.cpu.a = 1; // true
    vm.cpu.pc = pick_addr;
    vm.cpu.halted = false;
    while !vm.cpu.halted {
        assert!(vm.cpu.steps < 100_000);
        vm.cpu.step(&mut vm.hal);
    }
    assert_eq!(vm.cpu.sp, 0xF000);
    // (30 + 40) + (500 + 600 + 7 + 8) = 1185
    assert_eq!(vm.cpu.de(), 1185);
}

#[test]
fn z80_e2e_bin_format_runs_outliner_and_reports_unknown_external_stack() {
    let ext_s = r#"
        .module ext_out_sink
        .optsdcc -mz80 sdcccall(1)
        .area   _DATA
_SINK_BUF::
        .ds     16
        .area   _CODE
        .globl  _emit_row
_emit_row::
        out     (0xF0), a
        ret
"#;
    let aun_src = r#"
        extern "asm" {
            fn _emit_row(port: u8 in a, val: u8 in l) clobbers(F);
        }

        const TABLE: [u8; 8] = [10u8, 20u8, 30u8, 40u8, 50u8, 60u8, 70u8, 80u8];

        pub fn emit_all(bias: u8) -> u16 {
            let mut acc: u16 = 0u16;
            _emit_row(0x10u8, TABLE[0] +% bias);
            _emit_row(0x11u8, TABLE[1] +% bias);
            _emit_row(0x12u8, TABLE[2] +% bias);
            acc = acc +% (TABLE[0] as u16) +% (TABLE[1] as u16) +% (TABLE[2] as u16);

            _emit_row(0x10u8, TABLE[0] +% bias);
            _emit_row(0x11u8, TABLE[1] +% bias);
            _emit_row(0x12u8, TABLE[2] +% bias);
            acc = acc +% (TABLE[3] as u16) +% (TABLE[4] as u16) +% (TABLE[5] as u16);

            _emit_row(0x10u8, TABLE[0] +% bias);
            _emit_row(0x11u8, TABLE[1] +% bias);
            _emit_row(0x12u8, TABLE[2] +% bias);
            acc +% (TABLE[6] as u16) +% (TABLE[7] as u16) +% (bias as u16)
        }
"#;
    let prog = aun_front::compile_str(0, aun_src).expect("front compile");
    let out = aun_z80::compile_z80_with_options(
        &prog,
        &[ext_s],
        CompileOptions {
            code_origin: 0x0100,
            ram_base: 0xC000,
            ..CompileOptions::release()
        },
    )
    .expect("compile_z80_with_options should succeed");

    assert!(
        out.symbols.keys().any(|k| k.starts_with("__aun_out_")),
        "expected outline_lir to emit __aun_out_* helpers in --format bin:\n{}",
        out.asm_listing
    );
    // Linked external `.s` body (`_emit_row: out (0xF0), a; ret`) is analyzed for stack (#133).
    assert!(out.max_stack_bytes.is_some());
    assert!(out.stack_analysis.unknowns.is_empty());

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    let fn_addr = *out.symbols.get("emit_all").expect("emit_all sym");

    cpu.sp = 0xF000;
    cpu.write8(0xFFFF, 0x76);
    cpu.push16(0xFFFF);
    cpu.a = 3;
    cpu.pc = fn_addr;
    cpu.halted = false;
    while !cpu.halted {
        assert!(cpu.steps < 100_000, "Z80 step timeout");
        cpu.step(&mut hal);
    }
    assert_eq!(cpu.sp, 0xF000);
    // sum(10..=80) = 360, + bias(3) = 363
    assert_eq!(cpu.hl(), 363);
    assert_eq!(hal.opn_writes.len(), 9);
    assert_eq!(hal.opn_writes[0], (0x10, 13));
    assert_eq!(hal.opn_writes[8], (0x12, 33));
}

#[test]
fn z80_e2e_wave2_divrem_mul16x8_osr_and_countdown() {
    let aun_src = r#"
        extern "asm" {
            fn _emit_row(reg: u8 in A, val: u8 in C);
        }

        struct Item { a: u8, b: u16 }
        static mut ITEMS: [Item; 8];

        fn helper_mul(x: u16, y: u8) -> u32 {
            (x as u32) *% (y as u32)
        }

        pub fn run_wave2(mult: u8, base_val: u16) -> u32 {
            let mut i: u8 = 0u8;
            while i < 8u8 {
                ITEMS[i as u16].a = i +% 1u8;
                ITEMS[i as u16].b = base_val +% ((i as u16) *% 10u16);
                i = i +% 1u8;
            }
            let mut sum_b: u16 = 0u16;
            let mut j: u8 = 0u8;
            while j < 8u8 {
                sum_b = sum_b +% ITEMS[j as u16].b;
                j = j +% 1u8;
            }
            let prod: u32 = helper_mul(sum_b, mult);
            let mut s: u32 = prod;
            let mut k: u8 = 0u8;
            while k < 4u8 {
                let d: u8 = (s % 10u32) as u8;
                _emit_row(k, d);
                s = s / 10u32;
                k = k +% 1u8;
            }
            prod
        }
    "#;
    let ext_s = r#"
        .globl _emit_row
_emit_row:
        ld l, c
        out (0xF0), a
        ret
    "#;

    let prog = aun_front::compile_str(0, aun_src).expect("front compile");
    let out = aun_z80::compile_z80_with_options(
        &prog,
        &[ext_s],
        CompileOptions {
            code_origin: 0x0100,
            ram_base: 0xC000,
            ..CompileOptions::release()
        },
    )
    .expect("compile_z80_with_options should succeed");

    // 1. Single-caller helper_mul inlined & eliminated; u16*u8 avoids __aun_mul32; Div/Rem fused.
    assert!(!out.symbols.contains_key("helper_mul"));
    assert!(
        !out.symbols.contains_key("__aun_mul32"),
        "u16 * u8 -> u32 must use inline 16x8->32 loop instead of __aun_mul32"
    );
    assert!(
        out.asm_listing.contains("__aun_udivrem32"),
        "adjacent % 10 / 10 must fuse to __aun_udivrem32:\n{}",
        out.asm_listing
    );
    assert!(
        out.asm_listing.contains("djnz ") || out.asm_listing.contains("dec b"),
        "expected djnz or dec b countdown in:\n{}",
        out.asm_listing
    );

    // 2. Verify runtime execution on Z80 emulator:
    // base_val = 100, mult = 250 -> items.b = [100,110,120,130,140,150,160,170], sum_b = 1080
    // prod = 1080 * 250 = 270000 (0x00041EB0 -> HL=0x0004, DE=0x1EB0)
    // low 4 decimal digits of 270000 emitted via _emit_row: 0, 0, 0, 0 (next would be 7, 2)
    // Try base_val = 123, mult = 19 -> items.b sum = 8*123 + 280 = 1264, prod = 1264 * 19 = 24016
    // digits from LSB: 6, 1, 0, 4
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    let fn_addr = *out.symbols.get("run_wave2").expect("run_wave2 sym");

    cpu.sp = 0xF000;
    cpu.write8(0xFFFF, 0x76);
    cpu.push16(0xFFFF);
    cpu.a = 19;
    cpu.set_de(123);
    cpu.pc = fn_addr;
    cpu.halted = false;
    while !cpu.halted {
        assert!(cpu.steps < 500_000, "Z80 step timeout");
        cpu.step(&mut hal);
    }
    assert_eq!(cpu.sp, 0xF000);
    let ret32 = ((cpu.hl() as u32) << 16) | (cpu.de() as u32);
    assert_eq!(ret32, 1264 * 19);
    // 1264 * 19 = 24016 -> low 4 decimal digits emitted: 6, 1, 0, 4
    assert_eq!(hal.opn_writes, vec![(0, 6), (1, 1), (2, 0), (3, 4)]);
}

#[test]
fn z80_e2e_state_transition_writes_u32_and_array_payloads() {
    let aun_src = r#"
        extern "asm" {
            fn _log_u8(ch: u8 in A, v: u8 in C);
        }

        static mut OUT_SCORE: u32;

        machine Tracker {
            state A { seed: u32 };
            state B { score: u32, tag: [u8; 3] };
            transitions {
                A -> B;
            }
            on A {
                fn advance(&mut self) {
                    goto B {
                        score: self.seed +% 100000u32,
                        tag: [0x11u8, 0x22u8, 0x33u8],
                    };
                }
                fn report(&mut self) {}
            }
            on B {
                fn advance(&mut self) {}
                fn report(&mut self) {
                    OUT_SCORE = self.score;
                    _log_u8(0u8, self.tag[0]);
                    _log_u8(1u8, self.tag[1]);
                    _log_u8(2u8, self.tag[2]);
                }
            }
        }

        pub fn run_transition(seed_init: u32) -> u32 {
            let mut tr: Tracker = Tracker::new();
            tr.goto(A { seed: seed_init });
            tr.advance();
            tr.report();
            OUT_SCORE
        }
    "#;
    let ext_s = r#"
        .globl _log_u8
_log_u8:
        ld l, c
        out (0xF0), a
        ret
    "#;

    let prog = aun_front::compile_str(0, aun_src).expect("front compile");
    let out = aun_z80::compile_z80_with_options(
        &prog,
        &[ext_s],
        CompileOptions {
            code_origin: 0x0100,
            ram_base: 0xC000,
            ..CompileOptions::release()
        },
    )
    .expect("compile_z80_with_options should succeed");

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    let fn_addr = *out.symbols.get("run_transition").expect("run_transition sym");

    // Pass u32 `0x0001_E240` (123456) in HLDE
    cpu.sp = 0xF000;
    cpu.write8(0xFFFF, 0x76);
    cpu.push16(0xFFFF);
    cpu.set_de(0xE240);
    cpu.set_hl(0x0001);
    cpu.pc = fn_addr;
    cpu.halted = false;
    while !cpu.halted {
        assert!(cpu.steps < 50_000, "Z80 step timeout");
        cpu.step(&mut hal);
    }
    assert_eq!(cpu.sp, 0xF000);
    let ret32 = ((cpu.hl() as u32) << 16) | (cpu.de() as u32);
    assert_eq!(ret32, 123_456 + 100_000);
    assert_eq!(hal.opn_writes, vec![(0, 0x11), (1, 0x22), (2, 0x33)]);
}

#[test]
fn z80_e2e_sdasz80_nonzero_static_mut_initializers() {
    let src = r#"
        static mut S_RNG: u16 = 0x5A3Cu16;
        static mut S_TAG: [u8; 4] = [b'A', b'U', b'N', 1u8];
        static mut S_ZERO: u16;

        pub fn step_rng() -> u16 {
            let cur: u16 = S_RNG;
            S_RNG = cur +% 0x0101u16;
            cur +% (S_TAG[3] as u16) +% S_ZERO
        }

        pub fn tag_sum() -> u16 {
            (S_TAG[0] as u16) +% (S_TAG[1] as u16) +% (S_TAG[2] as u16) +% (S_TAG[3] as u16)
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front compile");
    let (sdas, ram_bytes, _max_stack) = compile_z80_sdasz80(
        "nz_init",
        &prog,
        CompileOptions {
            ram_base: 0xC000,
            ..CompileOptions::release()
        },
    )
    .expect("compile_z80_sdasz80 failed");

    assert!(sdas.contains(".area _INITIALIZED"), "missing _INITIALIZED:\n{sdas}");
    assert!(sdas.contains(".area _INITIALIZER"), "missing _INITIALIZER:\n{sdas}");
    assert!(sdas.contains("__aun_init:"), "missing __aun_init:\n{sdas}");
    assert!(ram_bytes >= 6, "expected >= 6 initialized bytes, got {ram_bytes}");

    let tmp = TempDirGuard::new("nz_init");
    let hal_s = tmp.path.join("mock_hal.s");
    let hal_rel = tmp.path.join("mock_hal.rel");
    fs::write(&hal_s, MOCK_HAL_ASM).expect("write mock_hal.s");
    assemble_sdasz80(&hal_s, &hal_rel);

    let asm_path = tmp.path.join("nz_init.s");
    let rel_path = tmp.path.join("nz_init.rel");
    fs::write(&asm_path, &sdas).expect("write nz_init.s");
    assemble_sdasz80(&asm_path, &rel_path);
    let img = link_sdldz80(
        &tmp.path.join("nz_init_img"),
        &[hal_rel.as_path(), rel_path.as_path()],
    );

    let mut vm = DriverVm::from_image(img);
    let call_u16 = |vm: &mut DriverVm, sym: &str| -> u16 {
        let addr = vm.sym(sym);
        vm.cpu.sp = 0xF000;
        vm.cpu.write8(0xFFFF, 0x76);
        vm.cpu.push16(0xFFFF);
        vm.cpu.pc = addr;
        vm.cpu.halted = false;
        while !vm.cpu.halted {
            assert!(vm.cpu.steps < 100_000, "Z80 step timeout");
            vm.cpu.step(&mut vm.hal);
        }
        vm.cpu.de()
    };

    assert_eq!(call_u16(&mut vm, "_tag_sum"), 65 + 85 + 78 + 1);
    assert_eq!(call_u16(&mut vm, "_step_rng"), 0x5A3D);
    assert_eq!(call_u16(&mut vm, "_step_rng"), 0x5B3E);
}

#[test]
fn z80_e2e_isr_entry_and_reentrant_helper_isolation() {
    let src = r#"
        static mut G_LOG: [u8; 4];

        #[reentrant]
        fn shared_accum(seed: u8, add: u8) -> u8 {
            let mut local_tmp: u8 = seed +% 1u8;
            if add > 15u8 {
                local_tmp = local_tmp +% add;
            } else {
                local_tmp = local_tmp +% (add *% 2u8);
            }
            local_tmp
        }

        pub fn api_tick(x: u8) -> u8 {
            let mut mloc: u8 = x +% 2u8;
            let r: u8 = shared_accum(mloc, 10u8);
            G_LOG[0] = r;
            r
        }

        #[isr_entry]
        pub fn on_irq(v: u8) {
            let mut iloc: u8 = v +% 3u8;
            G_LOG[1] = shared_accum(iloc, 20u8);
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front compile");
    let out = aun_z80::compile_z80_with_options(
        &prog,
        &[],
        CompileOptions {
            code_origin: 0x0100,
            ram_base: 0xC000,
            ..CompileOptions::release()
        },
    )
    .expect("compile_z80_with_options should succeed");

    // Both copies must exist and have distinct Uchiguri frames:
    assert!(out.symbols.contains_key("shared_accum"));
    assert!(out.symbols.contains_key("shared_accum__isr_p0"));
    let api_f = out.fn_frames.iter().find(|f| f.name == "api_tick").unwrap();
    let isr_f = out.fn_frames.iter().find(|f| f.name == "on_irq").unwrap();
    assert!(
        isr_f.locals_base >= api_f.locals_base + api_f.locals_size + api_f.scratch_size,
        "#[isr_entry] locals must not overlap pub fn locals in library mode"
    );

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);

    // Call api_tick(5) -> mloc = 7 -> local_tmp = 8 + (10*2) = 28
    cpu.sp = 0xF000;
    cpu.write8(0xFFFF, 0x76);
    cpu.push16(0xFFFF);
    cpu.a = 5;
    cpu.pc = out.symbols["api_tick"];
    cpu.halted = false;
    while !cpu.halted {
        assert!(cpu.steps < 50_000, "Z80 step timeout");
        cpu.step(&mut hal);
    }
    assert_eq!(cpu.a, 28);

    // Call on_irq(9) -> iloc = 12 -> local_tmp = 13 + 20 = 33
    cpu.sp = 0xF000;
    cpu.push16(0xFFFF);
    cpu.a = 9;
    cpu.pc = out.symbols["on_irq"];
    cpu.halted = false;
    while !cpu.halted {
        assert!(cpu.steps < 50_000, "Z80 step timeout");
        cpu.step(&mut hal);
    }
    let g_log = out.globals.iter().find(|g| g.name == "G_LOG").unwrap().addr;
    assert_eq!(cpu.read8(g_log), 28);
    assert_eq!(cpu.read8(g_log + 1), 33);
}

#[test]
fn z80_e2e_const_shifts_and_widening_mul16_to_32() {
    let src = r#"
        static mut IN_U16: u16 = 0u16;
        static mut IN_I16: i16 = 0i16;
        static mut IN_U32: u32 = 0u32;
        static mut IN_I32: i32 = 0i32;
        static mut IN_A: u16 = 0u16;
        static mut IN_B: u16 = 0u16;
        static mut IN_SA: i16 = 0i16;
        static mut IN_SB: i16 = 0i16;
        static mut OUT_U16: [u16; 12] = [0u16; 12];
        static mut OUT_I16: [i16; 12] = [0i16; 12];
        static mut OUT_U32: [u32; 16] = [0u32; 16];
        static mut OUT_I32: [i32; 16] = [0i32; 16];

        pub fn run_all() {
            test_shifts_and_mul(IN_U16, IN_I16, IN_U32, IN_I32, IN_A, IN_B, IN_SA, IN_SB);
        }

        fn test_shifts_and_mul(u: u16, s: i16, u32v: u32, s32v: i32, a: u16, b: u16, sa: i16, sb: i16) {
            let min_i16: i16 = 0x8000u16 as i16;
            OUT_U16[0] = u << 5u16;
            OUT_U16[1] = u << 6u16;
            OUT_U16[2] = u << 7u16;
            OUT_U16[3] = u << 11u16;
            OUT_U16[4] = u >> 4u16;
            OUT_U16[5] = u >> 5u16;
            OUT_U16[6] = u >> 6u16;
            OUT_U16[7] = u >> 7u16;
            OUT_U16[8] = u >> 11u16;
            OUT_U16[9] = u >> 15u16;
            OUT_U16[10] = u << 0u16;
            OUT_U16[11] = u >> 15u16;

            OUT_I16[0] = s << 5i16;
            OUT_I16[1] = s << 6i16;
            OUT_I16[2] = s >> 4i16;
            OUT_I16[3] = s >> 5i16;
            OUT_I16[4] = s >> 6i16;
            OUT_I16[5] = s >> 7i16;
            OUT_I16[6] = s >> 8i16;
            OUT_I16[7] = s >> 9i16;
            OUT_I16[8] = s >> 14i16;
            OUT_I16[9] = s >> 15i16;
            OUT_I16[10] = s >> 1i16;
            OUT_I16[11] = s << 9i16;

            OUT_U32[0] = u32v << 1u32;
            OUT_U32[1] = u32v << 4u32;
            OUT_U32[2] = u32v << 8u32;
            OUT_U32[3] = u32v << 9u32;
            OUT_U32[4] = u32v << 12u32;
            OUT_U32[5] = u32v << 20u32;
            OUT_U32[6] = u32v << 24u32;
            OUT_U32[7] = u32v << 29u32;
            OUT_U32[8] = u32v >> 1u32;
            OUT_U32[9] = u32v >> 4u32;
            OUT_U32[10] = u32v >> 8u32;
            OUT_U32[11] = u32v >> 10u32;
            OUT_U32[12] = u32v >> 13u32;
            OUT_U32[13] = u32v >> 20u32;
            OUT_U32[14] = u32v >> 24u32;
            OUT_U32[15] = u32v >> 30u32;

            OUT_I32[0] = s32v >> 1i32;
            OUT_I32[1] = s32v >> 4i32;
            OUT_I32[2] = s32v >> 8i32;
            OUT_I32[3] = s32v >> 10i32;
            OUT_I32[4] = s32v >> 13i32;
            OUT_I32[5] = s32v >> 16i32;
            OUT_I32[6] = s32v >> 20i32;
            OUT_I32[7] = s32v >> 24i32;
            OUT_I32[8] = s32v >> 27i32;
            OUT_I32[9] = s32v >> 30i32;
            OUT_I32[10] = s32v >> 31i32;
            OUT_I32[11] = ((0x8000u16 as u32) *% (b as u32)) as i32;
            OUT_I32[12] = ((a as u32) *% (b as u32)) as i32;
            OUT_I32[13] = (sa as i32) *% (sb as i32);
            OUT_I32[14] = (sa as i32) *% 300i32;
            OUT_I32[15] = (min_i16 as i32) *% (min_i16 as i32);
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front compile");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("compile_z80_with_options should succeed");

    assert!(
        !out.symbols.contains_key("__aun_mul32"),
        "widening 16x16->32 multiply must use __aun_mulu16_32 / __aun_muls16_32 instead of __aun_mul32:\n{}",
        out.asm_listing
    );
    assert!(out.symbols.contains_key("__aun_mulu16_32"));
    assert!(out.symbols.contains_key("__aun_muls16_32"));

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);

    let addr = |name: &str| out.globals.iter().find(|g| g.name == name).unwrap().addr;
    let u_val: u16 = 0xB35A;
    let s_val: i16 = -0x4CA6; // 0xB35A signed
    let u32_val: u32 = 0x9E37_79B9;
    let s32_val: i32 = -0x61C8_8647; // 0x9E37_79B9 signed
    let a_val: u16 = 0xFFFF;
    let b_val: u16 = 0xF00D;
    let sa_val: i16 = -12345;
    let sb_val: i16 = 23456;

    let write_u32 = |cpu: &mut Z80, a: u16, v: u32| {
        cpu.write16(a, (v & 0xFFFF) as u16);
        cpu.write16(a + 2, (v >> 16) as u16);
    };
    cpu.write16(addr("IN_U16"), u_val);
    cpu.write16(addr("IN_I16"), s_val as u16);
    write_u32(&mut cpu, addr("IN_U32"), u32_val);
    write_u32(&mut cpu, addr("IN_I32"), s32_val as u32);
    cpu.write16(addr("IN_A"), a_val);
    cpu.write16(addr("IN_B"), b_val);
    cpu.write16(addr("IN_SA"), sa_val as u16);
    cpu.write16(addr("IN_SB"), sb_val as u16);

    cpu.sp = 0xF000;
    cpu.write8(0xFFFF, 0x76);
    cpu.push16(0xFFFF);
    cpu.pc = out.symbols["run_all"];
    cpu.halted = false;
    while !cpu.halted {
        assert!(cpu.steps < 50_000, "Z80 step timeout");
        cpu.step(&mut hal);
    }

    let read_u32 = |cpu: &Z80, base: u16, idx: u16| -> u32 {
        let lo = cpu.read16(base + idx * 4) as u32;
        let hi = cpu.read16(base + idx * 4 + 2) as u32;
        lo | (hi << 16)
    };

    let ou16 = addr("OUT_U16");
    assert_eq!(cpu.read16(ou16 + 0), u_val << 5);
    assert_eq!(cpu.read16(ou16 + 2), u_val << 6);
    assert_eq!(cpu.read16(ou16 + 4), u_val << 7);
    assert_eq!(cpu.read16(ou16 + 6), u_val << 11);
    assert_eq!(cpu.read16(ou16 + 8), u_val >> 4);
    assert_eq!(cpu.read16(ou16 + 10), u_val >> 5);
    assert_eq!(cpu.read16(ou16 + 12), u_val >> 6);
    assert_eq!(cpu.read16(ou16 + 14), u_val >> 7);
    assert_eq!(cpu.read16(ou16 + 16), u_val >> 11);
    assert_eq!(cpu.read16(ou16 + 18), u_val >> 15);
    assert_eq!(cpu.read16(ou16 + 20), u_val);

    let oi16 = addr("OUT_I16");
    assert_eq!(cpu.read16(oi16 + 0) as i16, s_val << 5);
    assert_eq!(cpu.read16(oi16 + 2) as i16, s_val << 6);
    assert_eq!(cpu.read16(oi16 + 4) as i16, s_val >> 4);
    assert_eq!(cpu.read16(oi16 + 6) as i16, s_val >> 5);
    assert_eq!(cpu.read16(oi16 + 8) as i16, s_val >> 6);
    assert_eq!(cpu.read16(oi16 + 10) as i16, s_val >> 7);
    assert_eq!(cpu.read16(oi16 + 12) as i16, s_val >> 8);
    assert_eq!(cpu.read16(oi16 + 14) as i16, s_val >> 9);
    assert_eq!(cpu.read16(oi16 + 16) as i16, s_val >> 14);
    assert_eq!(cpu.read16(oi16 + 18) as i16, s_val >> 15);
    assert_eq!(cpu.read16(oi16 + 20) as i16, s_val >> 1);
    assert_eq!(cpu.read16(oi16 + 22) as i16, s_val << 9);

    let ou32 = addr("OUT_U32");
    assert_eq!(read_u32(&cpu, ou32, 0), u32_val << 1);
    assert_eq!(read_u32(&cpu, ou32, 1), u32_val << 4);
    assert_eq!(read_u32(&cpu, ou32, 2), u32_val << 8);
    assert_eq!(read_u32(&cpu, ou32, 3), u32_val << 9);
    assert_eq!(read_u32(&cpu, ou32, 4), u32_val << 12);
    assert_eq!(read_u32(&cpu, ou32, 5), u32_val << 20);
    assert_eq!(read_u32(&cpu, ou32, 6), u32_val << 24);
    assert_eq!(read_u32(&cpu, ou32, 7), u32_val << 29);
    assert_eq!(read_u32(&cpu, ou32, 8), u32_val >> 1);
    assert_eq!(read_u32(&cpu, ou32, 9), u32_val >> 4);
    assert_eq!(read_u32(&cpu, ou32, 10), u32_val >> 8);
    assert_eq!(read_u32(&cpu, ou32, 11), u32_val >> 10);
    assert_eq!(read_u32(&cpu, ou32, 12), u32_val >> 13);
    assert_eq!(read_u32(&cpu, ou32, 13), u32_val >> 20);
    assert_eq!(read_u32(&cpu, ou32, 14), u32_val >> 24);
    assert_eq!(read_u32(&cpu, ou32, 15), u32_val >> 30);

    let oi32 = addr("OUT_I32");
    assert_eq!(read_u32(&cpu, oi32, 0) as i32, s32_val >> 1);
    assert_eq!(read_u32(&cpu, oi32, 1) as i32, s32_val >> 4);
    assert_eq!(read_u32(&cpu, oi32, 2) as i32, s32_val >> 8);
    assert_eq!(read_u32(&cpu, oi32, 3) as i32, s32_val >> 10);
    assert_eq!(read_u32(&cpu, oi32, 4) as i32, s32_val >> 13);
    assert_eq!(read_u32(&cpu, oi32, 5) as i32, s32_val >> 16);
    assert_eq!(read_u32(&cpu, oi32, 6) as i32, s32_val >> 20);
    assert_eq!(read_u32(&cpu, oi32, 7) as i32, s32_val >> 24);
    assert_eq!(read_u32(&cpu, oi32, 8) as i32, s32_val >> 27);
    assert_eq!(read_u32(&cpu, oi32, 9) as i32, s32_val >> 30);
    assert_eq!(read_u32(&cpu, oi32, 10) as i32, s32_val >> 31);
    assert_eq!(read_u32(&cpu, oi32, 11), (0x8000u32).wrapping_mul(b_val as u32));
    assert_eq!(read_u32(&cpu, oi32, 12), (a_val as u32).wrapping_mul(b_val as u32));
    assert_eq!(
        read_u32(&cpu, oi32, 13) as i32,
        (sa_val as i32).wrapping_mul(sb_val as i32)
    );
    assert_eq!(
        read_u32(&cpu, oi32, 14) as i32,
        (sa_val as i32).wrapping_mul(300)
    );
    assert_eq!(
        read_u32(&cpu, oi32, 15) as i32,
        (-32768i32).wrapping_mul(-32768i32)
    );
}

#[test]
fn z80_e2e_const_slice_passing_and_iteration() {
    let ext_s = r#"
        .module ext_putch
        .area   _CODE
        .globl  _ext_putch
_ext_putch::
        ld      l, a
        xor     a
        out     (0xF0), a
        ret
"#;
    let src = r#"
        extern "asm" {
            #[no_callback]
            fn _ext_putch(c: u8 in a) clobbers(F, L);
        }

        fn put_str(s: &const [u8]) {
            let mut i: u16 = 0u16;
            while i < s.len() {
                _ext_putch(s[i]);
                i = i +% 1u16;
            }
        }

        pub fn main() {
            put_str("HELLO");
            _ext_putch(0x0Au8);
            put_str("AUN");
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front compile");
    let out = aun_z80::compile_z80_with_options(&prog, &[ext_s], CompileOptions::release())
        .expect("compile_z80_with_options should succeed");

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.sp = 0xF000;
    cpu.write8(0xFFFF, 0x76);
    cpu.push16(0xFFFF);
    cpu.pc = out.symbols["main"];
    cpu.halted = false;
    while !cpu.halted {
        assert!(cpu.steps < 50_000, "Z80 step timeout");
        cpu.step(&mut hal);
    }

    let emitted: Vec<u8> = hal.opn_writes.iter().map(|(_, v)| *v).collect();
    assert_eq!(emitted, b"HELLO\nAUN");
    assert!(
        !out.asm_listing.contains("__aun_ram + 14"),
        "slice passing/iteration should not spill redundant MakeSlice/SlicePtr scratch chains:\n{}",
        out.asm_listing
    );
}

#[test]
fn z80_e2e_aligned256_index_ldir_loops_and_index_cse() {
    let src = r#"
        struct Pair {
            a: u8,
            b: u8,
        }

        static mut VRAM: [u8; 256] @ 0xD000 = [0u8; 256];
        static mut FILL_BUF: [u8; 64] = [0u8; 64];
        static mut COPY_DST: [u8; 32] = [0u8; 32];
        static mut PAIRS: [Pair; 8] = [Pair { a: 0u8, b: 0u8 }; 8];

        pub fn run(idx: u8, branch_flag: u8) -> u8 {
            VRAM[idx] = 0x5Au8;
            let mut i: u8 = 0u8;
            while i < 64u8 {
                FILL_BUF[i] = 0x3Cu8;
                i = i +% 1u8;
            }
            let mut j: u8 = 0u8;
            while j < 32u8 {
                COPY_DST[j] = FILL_BUF[j] +% j;
                j = j +% 1u8;
            }
            let mut k: u8 = 0u8;
            while k < 32u8 {
                COPY_DST[k] = FILL_BUF[k];
                k = k +% 1u8;
            }
            PAIRS[idx].a = 0x11u8;
            if branch_flag != 0u8 {
                PAIRS[idx].b = PAIRS[idx].a +% 0x22u8;
            } else {
                PAIRS[idx].b = PAIRS[idx].a +% 0x44u8;
            }
            VRAM[idx] +% COPY_DST[31] +% PAIRS[idx].b
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front compile");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("compile_z80_with_options should succeed");

    // 1. 256B-aligned fixed address 0xD000 folds into `ld h, 0xD0` without `add hl, de` / `ld de, 0xD000`.
    assert!(
        out.asm_listing.contains("ld h, 0xD0"),
        "expected 256B-aligned VRAM index to emit `ld h, 0xD0`:\n{}",
        out.asm_listing
    );
    assert!(
        !out.asm_listing.contains("ld de, 0xD000"),
        "256B-aligned VRAM index should not add 0xD000 via DE:\n{}",
        out.asm_listing
    );
    // 2. Both the constant fill loop (len=64 >= 16) and copy loop (len=32) lower to `ldir`.
    assert!(
        out.asm_listing.matches("    ldir").count() >= 2,
        "expected >= 2 `ldir` instructions from fill64 + copy32 loops:\n{}",
        out.asm_listing
    );

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.a = 3;
    cpu.e = 1;
    cpu.sp = 0xF000;
    cpu.write8(0xFFFF, 0x76);
    cpu.push16(0xFFFF);
    cpu.pc = out.symbols["run"];
    cpu.halted = false;
    while !cpu.halted {
        assert!(cpu.steps < 50_000, "Z80 step timeout");
        cpu.step(&mut hal);
    }

    assert_eq!(cpu.read8(0xD003), 0x5A);
    let fill_addr = out.globals.iter().find(|g| g.name == "FILL_BUF").unwrap().addr;
    let copy_addr = out.globals.iter().find(|g| g.name == "COPY_DST").unwrap().addr;
    assert_eq!(&cpu.ram[fill_addr as usize..fill_addr as usize + 64], &[0x3Cu8; 64]);
    assert_eq!(&cpu.ram[copy_addr as usize..copy_addr as usize + 32], &[0x3Cu8; 32]);
    assert_eq!(cpu.a, 0x5Au8.wrapping_add(0x3C).wrapping_add(0x33));
}

#[test]
fn z80_e2e_fast_udivrem32_8_mul8_and_cmp16_idioms() {
    let src = r#"
        static mut SINK: u32 = 0u32;
        fn sink(x: u32) {
            SINK = SINK +% x;
        }

        pub fn div32_u8_cases(x: u32, d: u8) -> u32 {
            sink(0u32 / 10u32);
            sink(0u32 % 10u32);
            let q = x / 10u32;
            let r = x % 10u32;
            sink(q);
            sink(r);
            let qmax = 0xFFFF_FFFFu32 / 255u32;
            let rmax = 0xFFFF_FFFFu32 % 255u32;
            let q1 = 42u32 / 1u32;
            let q200 = 0x8000_0000u32 / 200u32;
            let r200 = 0x8000_0000u32 % 200u32;
            let dv = d as u32;
            let qd = x / dv;
            let rd = x % dv;
            qmax +% rmax +% q1 +% q200 +% r200 +% qd +% rd
        }

        pub fn mul8_cases(x: u8, y: u8) -> u8 {
            let a = x *% 0u8;
            let b = x *% 1u8;
            let c = x *% 3u8;
            let d = x *% 6u8;
            let e = x *% 10u8;
            let f = x *% 128u8;
            let g = x *% 255u8;
            let h = x *% y;
            a +% b +% c +% d +% e +% f +% g +% h
        }

        pub fn cmp16_cases(v: u16) -> u8 {
            let mut acc: u8 = 0u8;
            if v < 1u16 { acc = acc +% 1u8; }
            if v >= 1u16 { acc = acc +% 2u8; }
            if v == 1u16 { acc = acc +% 4u8; }
            if v != 1u16 { acc = acc +% 8u8; }
            if v < 256u16 { acc = acc +% 16u8; }
            if v >= 256u16 { acc = acc +% 32u8; }
            if v <= 255u16 { acc = acc +% 64u8; }
            if v > 255u16 { acc = acc +% 128u8; }
            acc
        }

        pub fn test_div32(x: u32) -> u32 {
            SINK = 0u32;
            div32_u8_cases(x, 17u8) +% (x / 10u32) +% (x % 10u32) +% SINK
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front compile");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("compile_z80_with_options");

    assert!(
        out.asm_listing.contains("__aun_udivrem32_8"),
        "expected fast u32/u8 divider:\n{}",
        out.asm_listing
    );
    assert!(
        !out.symbols.contains_key("__aun_udiv32"),
        "full 32-bit divider should not be linked when divisor fits u8:\n{}",
        out.asm_listing
    );
    assert!(
        out.asm_listing.contains("__aun_mul8"),
        "expected shared __aun_mul8 for dynamic u8 multiply:\n{}",
        out.asm_listing
    );

    let run_fn = |name: &str, hl: u16, de: u16, a: u8| -> (u16, u16, u8) {
        let mut cpu = Z80::new();
        let mut hal = MockHal::default();
        cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
            .copy_from_slice(&out.resident_bin);
        cpu.sp = 0xF000;
        cpu.write8(0xFFFF, 0x76);
        cpu.push16(0xFFFF);
        cpu.set_hl(hl);
        cpu.set_de(de);
        cpu.a = a;
        cpu.pc = out.symbols[name];
        cpu.halted = false;
        while !cpu.halted {
            assert!(cpu.steps < 50_000, "Z80 timeout in {name}");
            cpu.step(&mut hal);
        }
        (cpu.hl(), cpu.de(), cpu.a)
    };

    for &x in &[0u32, 123_456_789u32, 0xFFFF_FFFFu32] {
        let (rhl, rde, _) = run_fn("test_div32", (x >> 16) as u16, x as u16, 0);
        let got32 = ((rhl as u32) << 16) | (rde as u32);
        let expected32 = (x / 10)
            .wrapping_add(x % 10)
            .wrapping_add(0xFFFF_FFFFu32 / 255)
            .wrapping_add(0xFFFF_FFFFu32 % 255)
            .wrapping_add(42)
            .wrapping_add(0x8000_0000u32 / 200)
            .wrapping_add(0x8000_0000u32 % 200)
            .wrapping_add(x / 17)
            .wrapping_add(x % 17)
            .wrapping_add(x / 10)
            .wrapping_add(x % 10);
        assert_eq!(got32, expected32, "u32/u8 mismatch for x={x:#x}");
    }

    for &(vx, vy) in &[(0u8, 0u8), (7, 13), (0xFF, 0xFF), (129, 5)] {
        let (_, _, got8) = run_fn("mul8_cases", 0, vy as u16, vx);
        let expected8 = vx
            .wrapping_mul(0)
            .wrapping_add(vx.wrapping_mul(1))
            .wrapping_add(vx.wrapping_mul(3))
            .wrapping_add(vx.wrapping_mul(6))
            .wrapping_add(vx.wrapping_mul(10))
            .wrapping_add(vx.wrapping_mul(128))
            .wrapping_add(vx.wrapping_mul(255))
            .wrapping_add(vx.wrapping_mul(vy));
        assert_eq!(got8, expected8, "mul8 mismatch for x={vx}, y={vy}");
    }

    for &v in &[0u16, 1, 2, 255, 256, 65535] {
        let (_, _, got_cmp) = run_fn("cmp16_cases", v, 0, 0);
        let mut expected_cmp = 0u8;
        if v < 1 { expected_cmp |= 1; }
        if v >= 1 { expected_cmp |= 2; }
        if v == 1 { expected_cmp |= 4; }
        if v != 1 { expected_cmp |= 8; }
        if v < 256 { expected_cmp |= 16; }
        if v >= 256 { expected_cmp |= 32; }
        if v <= 255 { expected_cmp |= 64; }
        if v > 255 { expected_cmp |= 128; }
        assert_eq!(got_cmp, expected_cmp, "cmp16 mismatch for v={v}");
    }
}

#[test]
fn z80_e2e_local_osr_struct_ptr_ix_promotion() {
    let src = r#"
        struct Entity {
            x: u8,
            y: u8,
            hp: u8,
            flags: u8,
        }

        static mut ENTITIES: [Entity; 8] = [Entity { x: 0u8, y: 0u8, hp: 0u8, flags: 0u8 }; 8];
        static mut EXTRA_ENTITY: Entity = Entity { x: 0u8, y: 0u8, hp: 0u8, flags: 0u8 };

        pub fn update_entities() -> u16 {
            let mut sum: u16 = 0u16;
            let mut i: u8 = 0u8;
            while i < 8u8 {
                let base: u8 = i *% 3u8;
                ENTITIES[i as u16].x = ENTITIES[i as u16].x +% base +% 1u8;
                ENTITIES[i as u16].y = ENTITIES[i as u16].y +% base +% 2u8;
                ENTITIES[i as u16].hp = ENTITIES[i as u16].hp +% 5u8;
                ENTITIES[i as u16].flags = ENTITIES[i as u16].flags ^ 0x0Fu8;
                sum = sum
                    +% (ENTITIES[i as u16].x as u16)
                    +% (ENTITIES[i as u16].y as u16)
                    +% (ENTITIES[i as u16].hp as u16)
                    +% (ENTITIES[i as u16].flags as u16);
                i = i +% 1u8;
            }
            sum
        }

        fn touch_entity_and_update(e: &mut Entity) -> u16 {
            e.x = e.x +% 10u8;
            e.y = e.y +% 20u8;
            let s: u16 = update_entities();
            s +% (e.x as u16) +% (e.y as u16) +% (e.hp as u16) +% (e.flags as u16)
        }

        pub fn test_caller_ix_preserved() -> u16 {
            EXTRA_ENTITY.x = 3u8;
            EXTRA_ENTITY.y = 4u8;
            EXTRA_ENTITY.hp = 5u8;
            EXTRA_ENTITY.flags = 6u8;
            let a: u16 = touch_entity_and_update(&mut EXTRA_ENTITY);
            let b: u16 = touch_entity_and_update(&mut EXTRA_ENTITY);
            a +% b
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front compile");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("compile_z80_with_options should succeed");

    let update_start = out
        .asm_listing
        .find("\nupdate_entities:")
        .expect("update_entities label in asm");
    let update_rest = &out.asm_listing[update_start + 1..];
    let update_end = update_rest
        .find("\n\n")
        .or_else(|| update_rest.find("\ntouch_entity_and_update:"))
        .or_else(|| update_rest.find("\ntest_caller_ix_preserved:"))
        .unwrap_or(update_rest.len());
    let update_asm = &update_rest[..update_end];

    assert!(
        update_asm.contains("(ix + "),
        "expected update_entities to access Entity fields via (ix + d):\n{update_asm}"
    );
    assert!(
        update_asm.contains("add ix, de") || update_asm.contains("inc ix"),
        "expected update_entities to advance promoted IX pointer in-place:\n{update_asm}"
    );

    let run_fn = |cpu: &mut Z80, name: &str| -> u16 {
        let mut hal = MockHal::default();
        cpu.sp = 0xF000;
        cpu.write8(0xFFFF, 0x76);
        cpu.push16(0xFFFF);
        cpu.pc = out.symbols[name];
        cpu.halted = false;
        while !cpu.halted {
            assert!(cpu.steps < 50_000, "Z80 timeout in {name}");
            cpu.step(&mut hal);
        }
        cpu.hl()
    };

    let mut cpu = Z80::new();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    assert_eq!(run_fn(&mut cpu, "update_entities"), 352);
    assert_eq!(run_fn(&mut cpu, "update_entities"), 464);

    let mut cpu2 = Z80::new();
    cpu2.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    assert_eq!(run_fn(&mut cpu2, "test_caller_ix_preserved"), 942);
}

#[test]
fn z80_e2e_inc_ix_stride1_and_2_bin_format() {
    let src = r#"
        struct Pair {
            lo: u8,
            hi: u8,
        }

        static mut PAIRS: [Pair; 6] = [Pair { lo: 1u8, hi: 2u8 }; 6];
        static mut BYTES: [u8; 6] = [10u8, 20u8, 30u8, 40u8, 50u8, 60u8];

        pub fn step_pairs() -> u16 {
            let mut sum: u16 = 0u16;
            let mut i: u8 = 0u8;
            while i < 6u8 {
                PAIRS[i as u16].lo = PAIRS[i as u16].lo +% i;
                PAIRS[i as u16].hi = PAIRS[i as u16].hi +% (i *% 2u8);
                sum = sum +% (PAIRS[i as u16].lo as u16) +% (PAIRS[i as u16].hi as u16);
                i = i +% 1u8;
            }
            sum
        }

        pub fn step_bytes() -> u16 {
            let mut acc: u16 = 0u16;
            let mut i: u8 = 0u8;
            while i < 6u8 {
                let v: u8 = BYTES[i as u16];
                BYTES[i as u16] = v +% 3u8;
                let doubled: u8 = BYTES[i as u16] +% v;
                BYTES[i as u16] = doubled;
                acc = acc +% (BYTES[i as u16] as u16);
                i = i +% 1u8;
            }
            acc
        }
        pub fn main() -> u16 {
            let mut k: u8 = 0u8;
            while k < 6u8 {
                PAIRS[k as u16].lo = 1u8;
                PAIRS[k as u16].hi = 2u8;
                BYTES[k as u16] = (k +% 1u8) *% 10u8;
                k = k +% 1u8;
            }
            let a: u16 = step_pairs();
            let b: u16 = step_bytes();
            a +% b
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front compile");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("compile_z80_with_options (--format bin) should assemble inc ix cleanly");

    assert!(
        out.asm_listing.contains("    inc ix"),
        "expected promoted IX pointer step of 1 or 2 to emit `inc ix`:\n{}",
        out.asm_listing
    );

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.sp = 0xF000;
    cpu.write8(0xFFFF, 0x76);
    cpu.push16(0xFFFF);
    cpu.pc = out.symbols["main"];
    cpu.halted = false;
    while !cpu.halted {
        assert!(cpu.steps < 50_000, "Z80 timeout in main");
        cpu.step(&mut hal);
    }
    // Pairs: sum += (1+i) + (2+2i) = 63; Bytes: sum = 2*210 + 18 = 438; total = 501
    assert_eq!(cpu.hl(), 63 + 438);
}

#[test]
fn z80_e2e_hsm_auto_uchiguri_overlays_and_loadop_swap() {
    let src = r#"
        target pc88sr : z80 {
            space MainRam   @ 0x0100..0x9FFF;
            stack MainStack @ 0x9E00..0x9FFF;

            bank_group HighWindow @ 0xC000..0xFFFF {
                bank HighMainRam @ 0xC000..0xEFFF;
                default HighMainRam;
            }

            on_swap(ops: &const [LoadOp]) => mock_swap(ops);
        }

        static mut SWAP_TOTAL_OPS: u8;
        static mut SWAP_CALLS: u8;
        static mut OP_LOG: [u8; 8];
        static mut TRACE: [u16; 8];
        static mut TRACE_LEN: u8;

        extern "asm" {
            // Copies `len` bytes from mock ROM/disk slot (0xA000 + blob_id * 0x0400) to `dst`.
            fn hal_copy_blob(blob_id: u8 in A, dst: u16 in DE) clobbers(AF, BC, DE, HL);
            fn hal_set_copy_len(len: u16 in HL) clobbers(HL);
        }

        #[overlay(App::InGame)]
        extern "asm" {
            fn ext_ingame_bonus() -> u8 in A clobbers(AF);
        }

        fn log_step(v: u16) {
            let idx: u8 = TRACE_LEN;
            TRACE[idx as u16] = v;
            TRACE_LEN = idx +% 1u8;
        }

        fn mock_swap(ops: &const [LoadOp]) {
            let c: u8 = SWAP_CALLS;
            SWAP_CALLS = c +% 1u8;
            let n: u16 = ops.len();
            let mut i: u16 = 0u16;
            while i < n {
                let op: LoadOp = ops[i];
                if op.space != SPACE_MainRam {
                    return;
                }
                let tot: u8 = SWAP_TOTAL_OPS;
                OP_LOG[tot as u16] = op.blob_id;
                SWAP_TOTAL_OPS = tot +% 1u8;
                hal_set_copy_len(op.size);
                hal_copy_blob(op.blob_id, op.dst);
                i = i +% 1u16;
            }
        }

        // Private sub-machine only called inside Stage1 -> auto-partitioned into Stage1 blob!
        machine BossAi {
            state Idle { ticks: u8 };
            state Attack { dmg: u8 };
            transitions {
                Idle -> Attack;
                Attack -> Idle;
            }
            on Idle {
                fn tick(&mut self) -> u8 {
                    let next: u8 = self.ticks +% 5u8;
                    goto Attack { dmg: next };
                    next
                }
            }
            on Attack {
                fn tick(&mut self) -> u8 {
                    self.dmg
                }
            }
        }

        machine App {
            state Title { cursor: u8 };

            #[swap_boundary]
            state InGame {
                score: u16,
                static mut INGAME_BUF: [u8; 4] in HighMainRam;

                #[swap_boundary]
                state Stage1 {
                    hp: u8,
                    static mut S1_BUF: [u8; 4] in HighMainRam;
                };
                #[swap_boundary]
                state Stage2 {
                    wave: u8,
                    static mut S2_BUF: [u8; 4] in HighMainRam;
                };

                initial Stage1;
            }

            transitions {
                Title -> InGame;
                InGame::Stage1 -> InGame::Stage2;
                InGame -> Title;
            }

            on InGame {
                fn on_enter(&mut self) {
                    INGAME_BUF[0] = 0x10u8;
                    log_step(100u16 +% self.score);
                }
                fn on_exit(&mut self) {
                    log_step(900u16);
                }
                fn add_shared(&mut self, pts: u16) {
                    self.score = self.score +% pts;
                }
            }

            on InGame::Stage1 {
                fn on_enter(&mut self) {
                    S1_BUF[0] = self.hp;
                    log_step(200u16 +% (self.hp as u16));
                }
                fn on_exit(&mut self) {
                    log_step(299u16);
                }
                fn update(&mut self) {
                    let mut boss: BossAi = BossAi::new();
                    let b: u8 = boss.tick();
                    let bonus: u8 = ext_ingame_bonus();
                    self.add_shared((b as u16) +% (bonus as u16));
                    log_step(210u16 +% (INGAME_BUF[0] as u16) +% (S1_BUF[0] as u16));
                    goto InGame::Stage2 { wave: 7u8 };
                }
            }

            on InGame::Stage2 {
                fn on_enter(&mut self) {
                    S2_BUF[0] = self.wave;
                    log_step(300u16 +% (self.wave as u16));
                }
                fn update(&mut self) {
                    let bonus: u8 = ext_ingame_bonus();
                    self.add_shared(bonus as u16);
                    log_step(310u16 +% self.score +% (INGAME_BUF[0] as u16) +% (S2_BUF[0] as u16));
                }
            }
        }

        pub fn main() -> u16 {
            let mut app: App = App::new();
            // 1. Title -> InGame::Stage1 (loads [InGame, Stage1])
            app.goto(InGame::Stage1 { score: 20u16, hp: 3u8 });
            // 2. Stage1::update calls BossAi + ext_ingame_bonus, then tail-jumps to Stage2!
            app.update();
            // 3. Now in Stage2: run Stage2::update, then return to Title!
            app.update();
            app.goto(Title { cursor: 1u8 });
            TRACE_LEN as u16
        }
    "#;

    let hal_res_s = r#"
__mock_copy_len:
    .dw 0
hal_set_copy_len:
    ld (__mock_copy_len), hl
    ret
hal_copy_blob:
    ; A = blob_id, DE = dst; src = 0xA000 + blob_id * 0x0400
    add a, a
    add a, a
    add a, 0xA0
    ld h, a
    ld l, 0
    ld bc, (__mock_copy_len)
    ld a, b
    or c
    ret z
    ldir
    ret
"#;
    let ext_ingame_s = r#"
ext_ingame_bonus:
    ld a, 11
    ret
"#;

    let prog = aun_front::compile_str(0, src).expect("HSM frontend should succeed");
    let ext_asms = vec![
        aun_z80::ExternalAsm {
            name: "hal_disk.s".to_string(),
            source: hal_res_s.to_string(),
            owner_state: None,
            is_startup: false,
        },
        aun_z80::ExternalAsm {
            name: "ingame.s".to_string(),
            source: ext_ingame_s.to_string(),
            owner_state: Some("App::InGame".to_string()),
            is_startup: false,
        },
    ];
    let out = aun_z80::compile_z80_with_external_asms(
        &prog,
        &ext_asms,
        CompileOptions {
            code_origin: 0x0100,
            ram_base: 0x8000,
            ..CompileOptions::debug()
        },
    )
    .expect("HSM auto Uchiguri overlay compile should succeed");

    // 1. Verify overlay tree structure, automatic addresses, and auto-partitioning
    assert_eq!(out.overlays.len(), 3, "expected InGame, Stage1, Stage2 blobs");
    let res_end = 0x0100u16 + out.resident_bin.len() as u16;
    assert_eq!(out.overlays[0].state_name, "InGame");
    assert_eq!(out.overlays[0].parent_state, None);
    assert_eq!(out.overlays[0].origin, res_end);
    assert_eq!(out.overlays[0].asm_files, vec!["ingame.s".to_string()]);

    let s1 = &out.overlays[1];
    let s2 = &out.overlays[2];
    assert_eq!(s1.state_name, "InGame::Stage1");
    assert_eq!(s1.parent_state.as_deref(), Some("App::InGame"));
    assert_eq!(s2.state_name, "InGame::Stage2");
    assert_eq!(s2.parent_state.as_deref(), Some("App::InGame"));
    let expected_child_origin = res_end + out.overlays[0].bin.len() as u16;
    assert_eq!(s1.origin, expected_child_origin);
    assert_eq!(s2.origin, expected_child_origin, "sibling Stage1/Stage2 share origin");
    assert!(
        s1.asm_listing.contains("BossAi__"),
        "BossAi methods should be auto-partitioned into Stage1 blob:\n{}",
        s1.asm_listing
    );
    assert!(!out.symbols.contains_key("ext_ingame_bonus"));
    assert!(!out.symbols.contains_key("App__InGame__Stage1__update"));

    // 2. Verify sibling state buffers in HighMainRam share exact addresses after parent's buffer
    let gb_ig = out.globals.iter().find(|g| g.name.ends_with("INGAME_BUF")).unwrap();
    let gb_s1 = out.globals.iter().find(|g| g.name.ends_with("S1_BUF")).unwrap();
    let gb_s2 = out.globals.iter().find(|g| g.name.ends_with("S2_BUF")).unwrap();
    assert!((0xC000..=0xEFFF).contains(&gb_ig.addr));
    assert_eq!(gb_s1.addr, gb_ig.addr + 4);
    assert_eq!(gb_s2.addr, gb_ig.addr + 4);

    // 3. Execute on Z80 with overlay memory initially zeroed & blobs staged at 0xA000 + id * 0x0400!
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    for ovl in &out.overlays {
        let disk_addr = 0xA000usize + (ovl.id as usize) * 0x0400;
        cpu.ram[disk_addr..disk_addr + ovl.bin.len()].copy_from_slice(&ovl.bin);
    }
    cpu.sp = 0x9FFF;
    cpu.write8(0xFFFF, 0x76);
    cpu.push16(0xFFFF);
    cpu.pc = out.symbols["main"];
    cpu.halted = false;
    while !cpu.halted {
        assert!(cpu.steps < 100_000, "Z80 timeout in HSM overlay test");
        cpu.step(&mut hal);
    }

    let read_global_u8 = |name: &str| -> u8 {
        let addr = out.globals.iter().find(|g| g.name == name).unwrap().addr;
        cpu.ram[addr as usize]
    };
    let read_global_u16 = |name: &str, idx: usize| -> u16 {
        let addr = out.globals.iter().find(|g| g.name == name).unwrap().addr as usize + idx * 2;
        u16::from_le_bytes([cpu.ram[addr], cpu.ram[addr + 1]])
    };

    assert_eq!(read_global_u8("SWAP_CALLS"), 2, "two boundary swaps (Title->Stage1, Stage1->Stage2)");
    assert_eq!(read_global_u8("SWAP_TOTAL_OPS"), 3, "total 3 LoadOps ([0, 1] then [2])");
    let op_log_addr = out.globals.iter().find(|g| g.name == "OP_LOG").unwrap().addr as usize;
    assert_eq!(&cpu.ram[op_log_addr..op_log_addr + 3], &[0, 1, 2]);

    // Trace events:
    // 0: InGame::on_enter -> 100 + 20 = 120
    // 1: Stage1::on_enter -> 200 + 3 = 203
    // 2: Stage1::update -> 210 + INGAME_BUF[0](0x10=16) + S1_BUF[0](3) = 229
    // 3: Stage1::on_exit -> 299 (NO InGame::on_exit!)
    // 4: Stage2::on_enter -> 300 + 7 = 307 (NO InGame::on_enter!)
    // 5: Stage2::update -> 310 + score(20 + 5 + 11 + 11 = 47) + INGAME_BUF[0](16) + S2_BUF[0](7) = 380
    // 6: InGame::on_exit -> 900
    assert_eq!(cpu.hl(), 7);
    let traces: Vec<u16> = (0..7).map(|i| read_global_u16("TRACE", i)).collect();
    assert_eq!(traces, vec![120, 203, 229, 299, 307, 380, 900]);
}

#[test]
fn z80_rejects_cross_overlay_direct_call() {
    let src = r#"
        target pc88sr : z80 {
            space MainRam @ 0x0100..0xBFFF;
            on_swap(ops: &const [LoadOp]) => noop_swap(ops);
        }
        fn noop_swap(_ops: &const [LoadOp]) {}

        #[overlay(App::Stage1)]
        extern "asm" {
            fn s1_only() -> u8 in A clobbers(AF);
        }

        machine App {
            initial Stage1;
            #[swap_boundary] state Stage1 { a: u8 };
            #[swap_boundary] state Stage2 { b: u8 };
            transitions {
                Stage1 -> Stage2;
                Stage2 -> Stage1;
            }
            on Stage1 {
                fn run(&mut self) -> u8 { s1_only() }
            }
            on Stage2 {
                fn run(&mut self) -> u8 { s1_only() }
            }
        }

        pub fn main() -> u8 {
            let mut app: App = App::new();
            app.run()
        }
    "#;
    let ext = aun_z80::ExternalAsm {
        name: "s1.s".to_string(),
        source: "s1_only:\n    ld a, 1\n    ret\n".to_string(),
        owner_state: Some("App::Stage1".to_string()),
        is_startup: false,
    };
    let prog = aun_front::compile_str(0, src).expect("front");
    let err = aun_z80::compile_z80_with_external_asms(&prog, &[ext], CompileOptions::debug())
        .unwrap_err();
    assert!(
        err.contains("illegal cross-overlay"),
        "expected illegal cross-overlay error, got: {err}"
    );
}

#[test]
fn z80_e2e_wcet_path_sensitive_loops_budgets_and_machine_dispatch() {
    // (a) if/else takes max(then, else) instead of sum
    let if_src = r#"
        static mut OUT_A: u8 = 0u8;
        pub fn branch_cmp(flag: bool, x: u8) -> u8 {
            if flag {
                let a = x +% 1u8;
                let b = a +% 2u8;
                let c = b +% 3u8;
                OUT_A = c;
                c
            } else {
                1u8
            }
        }
    "#;
    let if_prog = aun_front::compile_str(0, if_src).expect("if_src front");
    let if_out = aun_z80::compile_z80_with_options(&if_prog, &[], CompileOptions::release())
        .expect("if_src z80");
    let flat_ts = *if_out.fn_tstates.get("branch_cmp").expect("branch_cmp fn_tstates");
    let wcet_ts = *if_out.fn_wcet_tstates.get("branch_cmp").expect("branch_cmp wcet");
    assert!(
        wcet_ts < flat_ts,
        "path-sensitive WCET ({wcet_ts}T) must be strictly less than flat sum ({flat_ts}T) for if/else"
    );

    // (b) `for i in 0u8..8u8` automatically multiplies body WCET by 8 (and `0u8..=7u8` matches)
    let for_src = r#"
        static mut ACC: u8 = 0u8;
        #[budget(1000T)]
        pub fn sum_eight() -> u8 {
            let mut s: u8 = 0u8;
            for i in 0u8..8u8 {
                s = s +% i;
            }
            ACC = s;
            s
        }
        #[budget(1000T)]
        pub fn sum_eight_incl() -> u8 {
            let mut s: u8 = 0u8;
            for i in 0u8..=7u8 {
                s = s +% i;
            }
            ACC = s;
            s
        }
    "#;
    let for_prog = aun_front::compile_str(0, for_src).expect("for_src front");
    assert_eq!(for_prog.functions[0].loop_bounds.values().copied().collect::<Vec<_>>(), vec![8]);
    assert_eq!(for_prog.functions[1].loop_bounds.values().copied().collect::<Vec<_>>(), vec![8]);
    let for_out = aun_z80::compile_z80_with_options(&for_prog, &[], CompileOptions::release())
        .expect("for_src under 1000T budget");
    let sum8_wcet = *for_out.fn_wcet_tstates.get("sum_eight").unwrap();
    let sum8_flat = *for_out.fn_tstates.get("sum_eight").unwrap();
    assert!(
        sum8_wcet > sum8_flat * 3,
        "for 0u8..8u8 WCET ({sum8_wcet}T) should reflect 8x loop iterations vs flat code ({sum8_flat}T)"
    );

    // (c) `#[max_iters(16)] while ...` multiplies body by 16
    let while_src = r#"
        #[budget(4000T)]
        pub fn wait_loop(n_in: u8) -> u8 {
            let mut n: u8 = n_in;
            let mut acc: u8 = 0u8;
            #[max_iters(16)]
            while n > 0u8 {
                acc = acc +% n;
                n = n -% 1u8;
            }
            acc
        }
        pub fn wait_loop_1(n_in: u8) -> u8 {
            let mut n: u8 = n_in;
            let mut acc: u8 = 0u8;
            #[max_iters(1)]
            while n > 0u8 {
                acc = acc +% n;
                n = n -% 1u8;
            }
            acc
        }
    "#;
    let mut while_prog = aun_front::compile_str(0, while_src).expect("while_src front");
    // Keep the pure loops intact to test #[max_iters] WCET scaling (speed mode tabulates pure u8->u8 loops).
    while_prog.opt_goal = aun_ir::OptGoal::Size;
    let while_out = aun_z80::compile_z80_with_options(&while_prog, &[], CompileOptions::release())
        .expect("while_src under 4000T budget");
    let wait_wcet = *while_out.fn_wcet_tstates.get("wait_loop").unwrap();
    let wait1_wcet = *while_out.fn_wcet_tstates.get("wait_loop_1").unwrap();
    assert!(wait_wcet > wait1_wcet);
    assert_eq!(
        (wait_wcet - wait1_wcet) % 15,
        0,
        "#[max_iters(16)] ({wait_wcet}T) - #[max_iters(1)] ({wait1_wcet}T) must be 15x body WCET"
    );

    // (d) `#[budget(500T)]` passes when under limit and rejects when over limit
    let tight_ok = r#"
        #[budget(500T)]
        pub fn fast_fn(x: u8) -> u8 {
            x +% 1u8
        }
    "#;
    let ok_prog = aun_front::compile_str(0, tight_ok).expect("tight_ok front");
    let ok_out = aun_z80::compile_z80_with_options(&ok_prog, &[], CompileOptions::release())
        .expect("fast_fn should fit under 500T");
    assert!(*ok_out.fn_wcet_tstates.get("fast_fn").unwrap() <= 500);

    let tight_fail = r#"
        #[budget(vblank = 100T)]
        pub fn slow_fn() -> u8 {
            let mut s: u8 = 0u8;
            for i in 0u8..8u8 {
                s = s +% i;
            }
            s
        }
    "#;
    let fail_prog = aun_front::compile_str(0, tight_fail).expect("tight_fail front");
    let fail_err = aun_z80::compile_z80_with_options(&fail_prog, &[], CompileOptions::release())
        .unwrap_err();
    assert!(
        fail_err.contains("slow_fn") && fail_err.contains("vblank") && fail_err.contains("100"),
        "expected cycle budget exceeded error, got: {fail_err}"
    );

    // (e) Unbounded `while` inside `#[budget(...)]` rejects requesting `#[max_iters(N)]`
    let unb_src = r#"
        #[budget(5000)]
        pub fn unb_fn(x_in: u8) -> u8 {
            let mut x: u8 = x_in;
            while x > 0u8 {
                x = x -% 1u8;
            }
            x
        }
    "#;
    let unb_prog = aun_front::compile_str(0, unb_src).expect("unb_src front");
    let unb_err = aun_z80::compile_z80_with_options(&unb_prog, &[], CompileOptions::release())
        .unwrap_err();
    assert!(
        unb_err.contains("unb_fn") && unb_err.contains("#[max_iters(N)]"),
        "expected unbounded loop error asking for #[max_iters(N)], got: {unb_err}"
    );

    // (f) Dispatched `machine` method takes `max` across state handlers (both #[smc] and vtable)
    let mach_src = r#"
        #[smc]
        machine Actor {
            initial Idle;
            state Idle { x: u8 }
            state Heavy { x: u8 }
            transitions {
                Idle -> Heavy;
                Heavy -> Idle;
            }
            on Idle {
                fn step(&mut self) -> u8 {
                    1u8
                }
            }
            on Heavy {
                fn step(&mut self) -> u8 {
                    let mut s: u8 = 0u8;
                    for i in 0u8..8u8 {
                        s = s +% i;
                    }
                    self.x = s;
                    s
                }
            }
        }

        pub fn drive(a: &mut Actor) -> u8 {
            a.step()
        }
    "#;
    let mach_prog = aun_front::compile_str(0, mach_src).expect("mach_src front");
    let mach_out = aun_z80::compile_z80_with_options(&mach_prog, &[], CompileOptions::release())
        .expect("mach_src z80");
    let idle_wcet = *mach_out.fn_wcet_tstates.get("Actor::Idle::step").unwrap();
    let heavy_wcet = *mach_out.fn_wcet_tstates.get("Actor::Heavy::step").unwrap();
    let disp_wcet = *mach_out.fn_wcet_tstates.get("Actor_disp_step").unwrap();
    let drive_wcet = *mach_out.fn_wcet_tstates.get("drive").unwrap();
    assert!(heavy_wcet > idle_wcet);
    assert!(
        disp_wcet >= heavy_wcet,
        "dispatcher WCET ({disp_wcet}T) must be >= max state handler Heavy::step ({heavy_wcet}T)"
    );
    assert!(
        disp_wcet < heavy_wcet + idle_wcet,
        "dispatcher WCET ({disp_wcet}T) must take max, not sum ({}T)",
        heavy_wcet + idle_wcet
    );
    assert!(drive_wcet >= disp_wcet);
}

#[test]
fn z80_e2e_critical_owned_by_and_spsc_queue() {
    let src = r#"
        target pc88sr : z80 {
            space MainRam @ 0x0100..0x7FFF;
            stack MainStack @ 0x7E00..0x7FFF;
            interrupt_controller Pic {
                disable => asm!("di");
                enable  => asm!("ei");
                source Vrtc @ im2(0x7D00);
            }
        }

        struct Event {
            kind: u8,
            arg: u16,
        }

        #[owned_by(Vrtc)]
        static mut VRTC_COUNTER: u16 = 0u16;

        static mut BYTE_Q: Queue<u8, 4>;
        static mut EV_Q: Queue<Event, 4>;
        static EMPTY_EV_Q: Queue<Event, 4>;
        static mut LOG: [u16; 8];
        static mut LOG_LEN: u8 = 0u8;

        fn push_log(v: u16) {
            let idx: u8 = LOG_LEN;
            if idx < 8u8 {
                LOG[idx] = v;
                LOG_LEN = idx +% 1u8;
            }
        }

        #[interrupt(Vrtc)]
        fn on_vrtc() {
            VRTC_COUNTER = VRTC_COUNTER +% 1u16;
            // Nested `critical` inside ISR must NOT emit `ei` before `reti`!
            critical {
                let _ = EV_Q.push(Event { kind: 0xAAu8, arg: VRTC_COUNTER });
            }
        }

        // Also exercise runtime `&mut Queue<Event, 4>` pointer path
        fn pop_event_ref(q: &mut Queue<Event, 4>, out: &mut Event) -> bool {
            q.pop(out)
        }

        pub fn main() -> u16 {
            // 1. `critical { ... }` around #[owned_by(Vrtc)] emits `di`/`ei` (no duplicate for nested)
            let snap: u16 = critical {
                VRTC_COUNTER = VRTC_COUNTER +% 10u16;
                critical { VRTC_COUNTER }
            };
            push_log(snap); // 10

            // 2. Wrap-around FIFO on `Queue<u8, 4>` (usable capacity = 3)
            let mut ok: bool = BYTE_Q.is_empty();
            push_log(if ok { 1u16 } else { 0u16 }); // 1
            let _ = BYTE_Q.push(10u8);
            let _ = BYTE_Q.push(20u8);
            let _ = BYTE_Q.push(30u8);
            let full_push: bool = BYTE_Q.push(40u8);
            push_log(if full_push { 1u16 } else { 0u16 }); // 0
            push_log(BYTE_Q.len() as u16); // 3

            let mut b: u8 = 0u8;
            let _ = BYTE_Q.pop(&mut b);
            push_log(b as u16); // 10
            let _ = BYTE_Q.push(40u8); // wraps tail to 0!
            let _ = BYTE_Q.pop(&mut b);
            push_log(b as u16); // 20
            let _ = BYTE_Q.pop(&mut b);
            push_log(b as u16); // 30
            let _ = BYTE_Q.pop(&mut b);
            push_log(b as u16); // 40
            let empty_pop: bool = BYTE_Q.pop(&mut b);
            push_log(if empty_pop { 1u16 } else { 0u16 }); // 0

            // 3. Wrap-around FIFO on `Queue<Event, 4>` (3-byte struct!)
            let mut ev: Event = Event { kind: 0u8, arg: 0u16 };
            if snap == 10u16 {
                assert!(EV_Q.is_empty());
            }
            // Push 3 via main? Wait: on_vrtc pushes to EV_Q, so let's trigger ISR or test local Queue<Event, 4>!
            let mut ev2: Event = Event { kind: 0u8, arg: 0u16 };
            let mut local_q: Queue<Event, 4> = EMPTY_EV_Q; // zero-initialized local Queue<Event, 4>
            assert!(local_q.push(Event { kind: 1u8, arg: 0x1111u16 }));
            assert!(local_q.push(Event { kind: 2u8, arg: 0x2222u16 }));
            assert!(local_q.push(Event { kind: 3u8, arg: 0x3333u16 }));
            assert!(!local_q.push(Event { kind: 4u8, arg: 0x4444u16 }));
            assert!(local_q.len() == 3u8);
            assert!(pop_event_ref(&mut local_q, &mut ev2) && ev2.kind == 1u8 && ev2.arg == 0x1111u16);
            assert!(local_q.push(Event { kind: 4u8, arg: 0x4444u16 }));
            assert!(pop_event_ref(&mut local_q, &mut ev2) && ev2.kind == 2u8 && ev2.arg == 0x2222u16);
            assert!(pop_event_ref(&mut local_q, &mut ev2) && ev2.kind == 3u8 && ev2.arg == 0x3333u16);
            assert!(pop_event_ref(&mut local_q, &mut ev2) && ev2.kind == 4u8 && ev2.arg == 0x4444u16);
            assert!(!pop_event_ref(&mut local_q, &mut ev2));
            assert!(local_q.is_empty());

            // Return 0 if EV_Q is still empty before ISR fires (ev unused unless ISR runs)
            if EV_Q.pop(&mut ev) {
                ev.arg
            } else {
                snap
            }
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front compile");
    let out = aun_z80::compile_z80_with_external_asms(
        &prog,
        &[],
        CompileOptions {
            code_origin: 0x0100,
            ram_base: 0x8000,
            ..CompileOptions::debug()
        },
    )
    .expect("Z80 compile");

    let fn_asm = |label: &str| -> String {
        let mut out_lines = Vec::new();
        let mut in_fn = false;
        let prefix = format!("{label}_");
        for line in out.asm_listing.lines() {
            let trimmed = line.trim();
            if trimmed == format!("{label}:") {
                in_fn = true;
                continue;
            }
            if in_fn {
                if let Some(lbl) = trimmed.strip_suffix(':')
                    && !lbl.contains(' ')
                    && !lbl.starts_with(&prefix)
                {
                    break;
                }
                out_lines.push(line);
            }
        }
        out_lines.join("\n")
    };

    // Verify `main` emits `di` and `ei` (exactly once for the nested critical block)
    let main_asm = fn_asm("main");
    let di_count = main_asm.lines().filter(|l| l.trim() == "di").count();
    let ei_count = main_asm.lines().filter(|l| l.trim() == "ei").count();
    assert_eq!(di_count, 1, "expected exactly 1 `di` in main:\n{main_asm}");
    assert_eq!(ei_count, 1, "expected exactly 1 `ei` in main:\n{main_asm}");

    // Verify `on_vrtc` does NOT emit `di`, and only emits `ei` once right before `reti`
    let isr_asm = fn_asm("on_vrtc");
    assert_eq!(
        isr_asm.lines().filter(|l| l.trim() == "di").count(),
        0,
        "ISR must not emit `di` for nested critical:\n{isr_asm}"
    );
    assert_eq!(
        isr_asm.lines().filter(|l| l.trim() == "ei").count(),
        1,
        "ISR must only emit `ei` once before `reti`:\n{isr_asm}"
    );

    // Run `main` on Z80 CPU emulator
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.sp = 0x7FFF;
    cpu.write8(0xFFFF, 0x76);
    cpu.push16(0xFFFF);
    cpu.pc = out.symbols["main"];
    cpu.halted = false;
    while !cpu.halted {
        assert!(cpu.steps < 50_000, "Z80 timeout in main");
        cpu.step(&mut hal);
    }
    assert_eq!(cpu.hl(), 10);
    assert!(cpu.iff1, "critical exit must have re-enabled interrupts (iff1 == true)");

    let log_addr = out.globals.iter().find(|g| g.name == "LOG").unwrap().addr as usize;
    let logs: Vec<u16> = (0..8)
        .map(|i| u16::from_le_bytes([cpu.ram[log_addr + i * 2], cpu.ram[log_addr + i * 2 + 1]]))
        .collect();
    assert_eq!(logs, vec![10, 1, 0, 3, 10, 20, 30, 40]);

    // Also run `on_vrtc` ISR directly and verify it pushes Event { kind: 0xAA, arg: 11 } to EV_Q!
    cpu.sp = 0x7FFF;
    cpu.push16(0xFFFF);
    cpu.pc = out.symbols["on_vrtc"];
    cpu.halted = false;
    while !cpu.halted {
        assert!(cpu.steps < 60_000, "Z80 timeout in on_vrtc");
        cpu.step(&mut hal);
    }
    let vrtc_cnt_addr = out.globals.iter().find(|g| g.name == "VRTC_COUNTER").unwrap().addr as usize;
    let vrtc_cnt = u16::from_le_bytes([cpu.ram[vrtc_cnt_addr], cpu.ram[vrtc_cnt_addr + 1]]);
    assert_eq!(vrtc_cnt, 11);

    // Now run `main` again: EV_Q now has Event(0xAA, 11) so `EV_Q.pop(&mut ev)` succeeds and returns 11!
    cpu.sp = 0x7FFF;
    cpu.push16(0xFFFF);
    cpu.pc = out.symbols["main"];
    cpu.halted = false;
    while !cpu.halted {
        assert!(cpu.steps < 100_000, "Z80 timeout in second main");
        cpu.step(&mut hal);
    }
    assert_eq!(cpu.hl(), 11);
    assert!(cpu.iff1, "second main must exit cleanly without panic");
}

#[test]
fn z80_e2e_issue33_hot_inlining_and_outliner_loop_suppression() {
    let aun_src = r#"
        extern "asm" {
            fn _hw_tick(tag: u8 in A, val: u8 in L) clobbers(F);
        }

        struct Ball {
            x: u16,
            y: u16,
            vx: i16,
            vy: i16,
            px: u8,
            py: u8,
            active: bool,
        }

        struct State {
            balls: [Ball; 4],
            bounces: u16,
            scratch_sum: u16,
        }

        static mut G_STATE: State;

        fn sync_ball_px(bi: u8) {
            G_STATE.balls[bi as u16].px = (G_STATE.balls[bi as u16].x >> 4u16) as u8;
            G_STATE.balls[bi as u16].py = (G_STATE.balls[bi as u16].y >> 4u16) as u8;
        }

        fn guard_right_divider(bi: u8) {
            if G_STATE.balls[bi as u16].x > 1600u16 && G_STATE.balls[bi as u16].vx > 0i16 {
                G_STATE.balls[bi as u16].x = 1600u16;
                G_STATE.balls[bi as u16].vx = -G_STATE.balls[bi as u16].vx;
                G_STATE.bounces = G_STATE.bounces +% 1u16;
            }
        }

        // Larger loop-hot callee (> 100B, calls extern so not a tiny leaf) containing repeated
        // patterns that must NOT be outlined because it is reachable from physics_step_frame's loop.
        fn collide_hull(bi: u8) {
            if G_STATE.balls[bi as u16].y > 1200u16 {
                G_STATE.balls[bi as u16].y = 1200u16;
                G_STATE.balls[bi as u16].vy = -G_STATE.balls[bi as u16].vy;
                _hw_tick(1u8, G_STATE.balls[bi as u16].px);
                _hw_tick(2u8, G_STATE.balls[bi as u16].py);
                _hw_tick(3u8, bi);
                G_STATE.scratch_sum = G_STATE.scratch_sum +% G_STATE.balls[bi as u16].x;
            } else {
                _hw_tick(1u8, G_STATE.balls[bi as u16].px);
                _hw_tick(2u8, G_STATE.balls[bi as u16].py);
                _hw_tick(3u8, bi);
                G_STATE.scratch_sum = G_STATE.scratch_sum +% G_STATE.balls[bi as u16].y;
            }
            if G_STATE.balls[bi as u16].x < 16u16 {
                G_STATE.balls[bi as u16].x = 16u16;
                _hw_tick(1u8, G_STATE.balls[bi as u16].px);
                _hw_tick(2u8, G_STATE.balls[bi as u16].py);
                _hw_tick(3u8, bi);
            }
        }

        fn step_ball_substep(bi: u8) {
            G_STATE.balls[bi as u16].x = G_STATE.balls[bi as u16].x +% (G_STATE.balls[bi as u16].vx as u16);
            G_STATE.balls[bi as u16].y = G_STATE.balls[bi as u16].y +% (G_STATE.balls[bi as u16].vy as u16);
            guard_right_divider(bi);
            sync_ball_px(bi);
        }

        pub fn init_balls() {
            let mut bi: u8 = 0u8;
            while bi < 4u8 {
                G_STATE.balls[bi as u16].x = 1580u16 +% ((bi as u16) *% 16u16);
                G_STATE.balls[bi as u16].y = 1180u16 +% ((bi as u16) *% 16u16);
                G_STATE.balls[bi as u16].vx = 32i16;
                G_STATE.balls[bi as u16].vy = 32i16;
                G_STATE.balls[bi as u16].active = true;
                sync_ball_px(bi);
                bi = bi +% 1u8;
            }
            G_STATE.bounces = 0u16;
            G_STATE.scratch_sum = 0u16;
        }

        pub fn physics_step_frame() -> u16 {
            let mut bi: u8 = 0u8;
            while bi < 4u8 {
                if G_STATE.balls[bi as u16].active {
                    step_ball_substep(bi);
                    step_ball_substep(bi);
                    collide_hull(bi);
                }
                bi = bi +% 1u8;
            }
            let mut total: u16 = G_STATE.bounces;
            let mut j: u8 = 0u8;
            while j < 4u8 {
                total = total +% (G_STATE.balls[j as u16].px as u16) +% (G_STATE.balls[j as u16].py as u16);
                j = j +% 1u8;
            }
            total
        }

        // Cold functions outside any loop with repeated >= 10B blocks must still outline.
        pub fn cold_stage_a() {
            _hw_tick(0x10u8, 0x21u8);
            _hw_tick(0x11u8, 0x22u8);
            _hw_tick(0x12u8, 0x23u8);
            _hw_tick(0x13u8, 0x24u8);
        }

        pub fn cold_stage_b() {
            _hw_tick(0x10u8, 0x21u8);
            _hw_tick(0x11u8, 0x22u8);
            _hw_tick(0x12u8, 0x23u8);
            _hw_tick(0x13u8, 0x24u8);
            _hw_tick(0x14u8, 0x25u8);
        }
    "#;
    let ext_s = r#"
        .module hw_tick
        .optsdcc -mz80 sdcccall(1)
        .area   _CODE
        .globl  _hw_tick
_hw_tick::
        out     (0xF0), a
        ret
    "#;

    let prog = aun_front::compile_str(0, aun_src).expect("front compile");
    let out = aun_z80::compile_z80_with_options(
        &prog,
        &[ext_s],
        CompileOptions {
            code_origin: 0x0100,
            ram_base: 0xC000,
            ..CompileOptions::release()
        },
    )
    .expect("compile_z80_with_options should succeed");

    // 1. Small private helpers called in hot physics path must inline & vanish.
    assert!(
        !out.symbols.contains_key("guard_right_divider"),
        "guard_right_divider must inline into step_ball_substep:\n{}",
        out.asm_listing
    );
    assert!(
        !out.asm_listing.contains("call sync_ball_px"),
        "sync_ball_px must inline inside hot callers:\n{}",
        out.asm_listing
    );
    // All pub fn exports remain intact.
    for pub_sym in ["init_balls", "physics_step_frame", "cold_stage_a", "cold_stage_b"] {
        assert!(out.symbols.contains_key(pub_sym), "missing pub fn {pub_sym}");
    }

    // 2. Outliner must NOT extract __aun_out_* calls inside physics_step_frame or its loop-hot callees,
    // while cold_stage_a / cold_stage_b still outline cleanly.
    let extract_fn_body = |label: &str| -> String {
        let mut body = Vec::new();
        let mut active = false;
        let prefix = format!("{label}_");
        for line in out.asm_listing.lines() {
            let t = line.trim();
            if t == format!("{label}:") {
                active = true;
                continue;
            }
            if active {
                if let Some(lbl) = t.strip_suffix(':')
                    && !lbl.contains(' ')
                    && !lbl.starts_with(&prefix)
                {
                    break;
                }
                body.push(line);
            }
        }
        body.join("\n")
    };
    for hot_fn in ["physics_step_frame", "step_ball_substep", "collide_hull"] {
        if out.symbols.contains_key(hot_fn) {
            let body = extract_fn_body(hot_fn);
            assert!(
                !body.contains("__aun_out_") && !body.contains("__aun_mir_out_"),
                "loop-hot function {hot_fn} must not call outlined helpers:\n{body}"
            );
        }
    }
    assert!(
        out.symbols
            .keys()
            .any(|k| k.starts_with("__aun_out_") || k.starts_with("__aun_mir_out_")),
        "cold_stage_a/b should still emit an outlined helper:\n{}",
        out.asm_listing
    );

    // 3. Also verify sdasz80 preserves all pub fn exports.
    let (sdas, _, _) =
        compile_z80_sdasz80("issue33_phys", &prog, CompileOptions::release()).expect("sdasz80");
    for c_sym in ["_init_balls::", "_physics_step_frame::", "_cold_stage_a::", "_cold_stage_b::"] {
        assert!(sdas.contains(c_sym), "sdasz80 missing {c_sym}");
    }

    // 4. Execute on Z80 emulator and verify correctness + cycle count.
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);

    cpu.sp = 0xF000;
    cpu.write8(0xFFFF, 0x76);
    cpu.push16(0xFFFF);
    cpu.pc = out.symbols["init_balls"];
    cpu.halted = false;
    while !cpu.halted {
        assert!(cpu.steps < 100_000, "Z80 timeout in init_balls");
        cpu.step(&mut hal);
    }

    let t0 = cpu.tstates;
    cpu.sp = 0xF000;
    cpu.push16(0xFFFF);
    cpu.pc = out.symbols["physics_step_frame"];
    cpu.halted = false;
    while !cpu.halted {
        assert!(cpu.steps < 200_000, "Z80 timeout in physics_step_frame");
        cpu.step(&mut hal);
    }
    let step_tstates = cpu.tstates - t0;
    assert_eq!(cpu.sp, 0xF000);
    // Initial:
    // b0: x=1580, y=1180 -> +2*32 -> x=1644 (>1600 -> 1600, vx=-32, bounce #1), then 1600-32=1568 (px=98); y=1244 (py=77, collide_hull clamps y=1200)
    // b1: x=1596, y=1196 -> +32 -> 1628 (>1600 -> 1600, vx=-32, bounce #2) -> -32 -> 1568 (px=98); y=1260 (py=78)
    // b2: x=1612, y=1212 -> +32 -> 1644 (>1600 -> 1600, vx=-32, bounce #3) -> -32 -> 1568 (px=98); y=1276 (py=79)
    // b3: x=1628, y=1228 -> +32 -> 1660 (>1600 -> 1600, vx=-32, bounce #4) -> -32 -> 1568 (px=98); y=1292 (py=80)
    // total = 4 bounces + 4*98 + (77 + 78 + 79 + 80) = 4 + 392 + 314 = 710
    assert_eq!(cpu.hl(), 710, "unexpected physics_step_frame return value");
    eprintln!("[z80_e2e] issue33 physics_step_frame T-states = {step_tstates}");
}

#[test]
fn z80_e2e_static_struct_array_ix_promotion_bin_and_sdasz80() {
    let src = r#"
        struct Ball {
            x: i16,
            y: i16,
            vx: i16,
            vy: i16,
            active: u8,
            hp: u8,
            flags: u8,
        }

        struct GameState {
            score: u16,
            balls: [Ball; 4],
        }

        static mut G_STATE: GameState = GameState {
            score: 0u16,
            balls: [Ball {
                x: 0i16,
                y: 0i16,
                vx: 0i16,
                vy: 0i16,
                active: 0u8,
                hp: 0u8,
                flags: 0u8,
            }; 4],
        };
        static mut G_CUR: u8 = 0u8;
        static mut OTHER_BALLS: [Ball; 2] = [Ball {
            x: 0i16,
            y: 0i16,
            vx: 0i16,
            vy: 0i16,
            active: 0u8,
            hp: 0u8,
            flags: 0u8,
        }; 2];

        fn helper_bump(b: &mut Ball) {
            b.flags = b.flags +% 1u8;
        }

        fn nested_ix_callee(b: &mut Ball) {
            b.x = b.x +% 1i16;
            b.y = b.y -% 1i16;
            b.flags = b.flags +% 2u8;
        }

        fn nested_other_ix(oi: u8) -> i16 {
            OTHER_BALLS[oi].x = OTHER_BALLS[oi].x +% OTHER_BALLS[oi].vx;
            OTHER_BALLS[oi].y = OTHER_BALLS[oi].y +% OTHER_BALLS[oi].vy;
            OTHER_BALLS[oi].hp = OTHER_BALLS[oi].hp +% 1u8;
            OTHER_BALLS[oi].x +% OTHER_BALLS[oi].y
        }

        fn clobber_cur() {
            G_CUR = 2u8;
        }

        pub fn init_balls() {
            let mut i: u8 = 0u8;
            while i < 4u8 {
                G_STATE.balls[i].x = (i as i16) *% 10i16 -% 15i16;
                G_STATE.balls[i].y = (i as i16) *% 5i16;
                G_STATE.balls[i].vx = 3i16 -% (i as i16);
                G_STATE.balls[i].vy = -2i16;
                G_STATE.balls[i].active = if i == 0u8 { 0u8 } else { 1u8 };
                G_STATE.balls[i].hp = 10u8 +% i;
                G_STATE.balls[i].flags = i;
                i = i +% 1u8;
            }
            G_CUR = 1u8;
            let mut j: u8 = 0u8;
            while j < 2u8 {
                OTHER_BALLS[j].x = 100i16;
                OTHER_BALLS[j].y = 200i16;
                OTHER_BALLS[j].vx = 1i16;
                OTHER_BALLS[j].vy = 2i16;
                OTHER_BALLS[j].active = 1u8;
                OTHER_BALLS[j].hp = 5u8;
                OTHER_BALLS[j].flags = 0u8;
                j = j +% 1u8;
            }
        }

        pub fn step_ball(bi: u8) -> i16 {
            if G_STATE.balls[bi].active == 0u8 {
                return -1i16;
            }
            G_STATE.balls[bi].x = G_STATE.balls[bi].x +% G_STATE.balls[bi].vx;
            G_STATE.balls[bi].y = G_STATE.balls[bi].y +% G_STATE.balls[bi].vy;
            if G_STATE.balls[bi].x < 0i16 {
                G_STATE.balls[bi].vx = -G_STATE.balls[bi].vx;
            }
            G_STATE.balls[bi].hp = G_STATE.balls[bi].hp -% 1u8;
            helper_bump(&mut G_STATE.balls[bi]);
            G_STATE.balls[bi].x +% G_STATE.balls[bi].y +% (G_STATE.balls[bi].hp as i16) +% (G_STATE.balls[bi].flags as i16)
        }

        pub fn sum_ball_in_loop(bi: u8) -> i16 {
            let mut i: u8 = 0u8;
            let mut acc: i16 = 0i16;
            while i < 3u8 {
                acc = acc +% G_STATE.balls[bi].x +% G_STATE.balls[bi].y +% G_STATE.balls[bi].vx;
                i = i +% 1u8;
            }
            acc
        }

        pub fn mutated_idx_soundness(bi: u8) -> i16 {
            let mut idx: u8 = bi;
            let x0: i16 = G_STATE.balls[idx].x;
            idx = idx +% 1u8;
            let y1: i16 = G_STATE.balls[idx].y;
            let vx1: i16 = G_STATE.balls[idx].vx;
            let hp1: i16 = G_STATE.balls[idx].hp as i16;
            x0 +% y1 +% vx1 +% hp1
        }

        pub fn aliasing_call_soundness() -> i16 {
            let a: i16 = G_STATE.balls[G_CUR].x +% G_STATE.balls[G_CUR].y +% G_STATE.balls[G_CUR].vx;
            clobber_cur();
            let b: i16 = G_STATE.balls[G_CUR].x +% G_STATE.balls[G_CUR].y +% G_STATE.balls[G_CUR].vx;
            a +% b
        }

        pub fn nested_ix_calls(bi: u8) -> i16 {
            G_STATE.balls[bi].x = G_STATE.balls[bi].x +% 10i16;
            G_STATE.balls[bi].y = G_STATE.balls[bi].y +% 20i16;
            nested_ix_callee(&mut G_STATE.balls[bi]);
            let o: i16 = nested_other_ix(0u8);
            G_STATE.balls[bi].x +% G_STATE.balls[bi].y +% (G_STATE.balls[bi].flags as i16) +% o
        }

        pub fn touch_nested_twice() -> i16 {
            let mut tmp: Ball = Ball {
                x: 1i16,
                y: 2i16,
                vx: 3i16,
                vy: 4i16,
                active: 1u8,
                hp: 5u8,
                flags: 6u8,
            };
            nested_ix_callee(&mut tmp);
            let o: i16 = nested_other_ix(1u8);
            tmp.x +% tmp.y +% (tmp.flags as i16) +% o
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front compile");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("compile_z80_with_options release");
    let out_dbg = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::debug())
        .expect("compile_z80_with_options debug");
    let (sdas, _, _) = compile_z80_sdasz80("balls_ix", &prog, CompileOptions::release())
        .expect("compile_z80_sdasz80");

    let extract_fn = |listing: &str, name: &str| -> String {
        let mut lines = Vec::new();
        let mut inside = false;
        let prefix = format!("{name}_");
        for line in listing.lines() {
            let t = line.trim();
            if t == format!("{name}:") {
                inside = true;
                continue;
            }
            if inside {
                if let Some(lbl) = t.strip_suffix(':')
                    && !lbl.contains(' ')
                    && !lbl.starts_with(&prefix)
                {
                    break;
                }
                lines.push(line);
            }
        }
        lines.join("\n")
    };

    let step_asm = extract_fn(&out.asm_listing, "step_ball");
    assert!(
        step_asm.contains("(ix + "),
        "expected step_ball to access Ball fields via (ix + d):\n{step_asm}"
    );
    assert!(
        step_asm.contains("dec (ix + ") || step_asm.contains("inc (ix + "),
        "expected step_ball to emit inc/dec (ix + d) for hp/flags:\n{step_asm}"
    );
    assert!(
        !step_asm.contains("(__aun_ram + "),
        "expected step_ball not to spill struct-array element pointer to __aun_ram:\n{step_asm}"
    );
    for field_off in ["0x0002", "0x0004", "0x0006", "0x0008", "0x0009", "0x000A"] {
        assert!(
            !step_asm.contains(&format!("ld de, {field_off}")),
            "expected no field offset `ld de, {field_off}` recomputation in step_ball:\n{step_asm}"
        );
    }

    let loop_asm = extract_fn(&out.asm_listing, "sum_ball_in_loop");
    let loop_body = loop_asm
        .split_once("sum_ball_in_loop_bb2:")
        .map(|(_, b)| b)
        .unwrap_or(&loop_asm);
    assert!(
        loop_body.contains("(ix + ") && !loop_body.contains("call ") && !loop_body.contains("ld de,"),
        "expected sum_ball_in_loop loop body to use (ix + d) with IX hoisted out of the loop:\n{loop_asm}"
    );

    let sdas_step = extract_fn(&sdas, "step_ball");
    assert!(
        sdas_step.contains("(ix)") && !sdas_step.contains("(ix + "),
        "expected SDASZ80 syntax d(ix) in step_ball:\n{sdas_step}"
    );

    for (mode_name, compiled) in [("release", &out), ("debug", &out_dbg)] {
        let mut cpu = Z80::new();
        let mut hal = MockHal::default();
        cpu.ram[compiled.code_origin as usize
            ..compiled.code_origin as usize + compiled.resident_bin.len()]
            .copy_from_slice(&compiled.resident_bin);

        let mut call_fn = |cpu: &mut Z80, name: &str, a: u8| -> i16 {
            cpu.sp = 0xF000;
            cpu.write8(0xFFFF, 0x76);
            cpu.push16(0xFFFF);
            cpu.a = a;
            cpu.ix = 0xBEEF;
            cpu.pc = compiled.symbols[name];
            cpu.halted = false;
            while !cpu.halted {
                assert!(cpu.steps < 50_000, "Z80 timeout in {name} ({mode_name})");
                cpu.step(&mut hal);
            }
            assert_eq!(cpu.ix, 0xBEEF, "{name} ({mode_name}) must preserve caller IX");
            cpu.hl() as i16
        };

        call_fn(&mut cpu, "init_balls", 0);
        // bi = 0: active == 0 -> -1
        assert_eq!(call_fn(&mut cpu, "step_ball", 0), -1, "{mode_name}");
        // bi = 1: x=-5+2=-3 (<0 -> vx=2->-2), y=5-2=3, hp=11-1=10, flags=1+1=2 => -3+3+10+2 = 12
        assert_eq!(call_fn(&mut cpu, "step_ball", 1), 12, "{mode_name}");
        // bi = 2: x=5+1=6, y=10-2=8, hp=12-1=11, flags=2+1=3 => 6+8+11+3 = 28
        assert_eq!(call_fn(&mut cpu, "step_ball", 2), 28, "{mode_name}");
        // bi = 1 in loop: x=-3, y=3, vx=-2 => (-3+3-2)*3 = -6
        assert_eq!(call_fn(&mut cpu, "sum_ball_in_loop", 1), -6, "{mode_name}");
        // mutated_idx_soundness(1): balls[1].x (-3) + balls[2].y (8) + balls[2].vx (1) + balls[2].hp (11) = 17
        assert_eq!(call_fn(&mut cpu, "mutated_idx_soundness", 1), 17, "{mode_name}");
        // aliasing_call_soundness(): G_CUR starts at 1 (-3+3-2 = -2), clobber_cur sets G_CUR=2 (6+8+1 = 15) => 13
        assert_eq!(call_fn(&mut cpu, "aliasing_call_soundness", 0), 13, "{mode_name}");
        // nested_ix_calls(1): balls[1] starts x=-3, y=3, flags=2 -> +10/+20 -> +1/-1, flags+2=4 -> x=8, y=22, flags=4
        // nested_other_ix(0): OTHER_BALLS[0] x=100+1=101, y=200+2=202 -> o=303 => 8+22+4+303 = 337
        assert_eq!(call_fn(&mut cpu, "nested_ix_calls", 1), 337, "{mode_name}");
        // touch_nested_twice(): tmp=(2,1,flags=8)->11, OTHER_BALLS[1] x=101, y=202 -> 303 => 314
        assert_eq!(call_fn(&mut cpu, "touch_nested_twice", 0), 314, "{mode_name}");
    }
}

#[test]
fn z80_e2e_signed_i16_compares_exhaustive_no_xor80() {
    let src = r#"
        pub fn cmp_branches(a: i16, b: i16) -> u16 {
            let mut r: u16 = 0u16;
            if a < b  { r = r | 0x0001u16; }
            if a <= b { r = r | 0x0002u16; }
            if a > b  { r = r | 0x0004u16; }
            if a >= b { r = r | 0x0008u16; }
            if a == b { r = r | 0x0010u16; }
            if a != b { r = r | 0x0020u16; }
            if a < 0i16  { r = r | 0x0040u16; }
            if a <= 0i16 { r = r | 0x0080u16; }
            if a > 0i16  { r = r | 0x0100u16; }
            if a >= 0i16 { r = r | 0x0200u16; }
            if a == 0i16 { r = r | 0x0400u16; }
            if a != 0i16 { r = r | 0x0800u16; }
            if 0i16 < a  { r = r | 0x1000u16; }
            if 0i16 >= a { r = r | 0x2000u16; }
            r
        }

        pub fn cmp_bools(a: i16, b: i16) -> u16 {
            let c0: bool = a < b;
            let c1: bool = a <= b;
            let c2: bool = a > b;
            let c3: bool = a >= b;
            let c4: bool = a == b;
            let c5: bool = a != b;
            let c6: bool = a < 0i16;
            let c7: bool = a <= 0i16;
            let c8: bool = a > 0i16;
            let c9: bool = a >= 0i16;
            let c10: bool = a == 0i16;
            let c11: bool = a != 0i16;
            let c12: bool = 0i16 < a;
            let c13: bool = 0i16 >= a;
            let mut r: u16 = 0u16;
            if c0  { r = r | 0x0001u16; }
            if c1  { r = r | 0x0002u16; }
            if c2  { r = r | 0x0004u16; }
            if c3  { r = r | 0x0008u16; }
            if c4  { r = r | 0x0010u16; }
            if c5  { r = r | 0x0020u16; }
            if c6  { r = r | 0x0040u16; }
            if c7  { r = r | 0x0080u16; }
            if c8  { r = r | 0x0100u16; }
            if c9  { r = r | 0x0200u16; }
            if c10 { r = r | 0x0400u16; }
            if c11 { r = r | 0x0800u16; }
            if c12 { r = r | 0x1000u16; }
            if c13 { r = r | 0x2000u16; }
            r
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front compile");
    let out_rel = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("compile release");
    let out_dbg = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::debug())
        .expect("compile debug");
    let (sdas, _, _) = compile_z80_sdasz80("cmp_i16", &prog, CompileOptions::release())
        .expect("compile sdasz80");

    for (label, text) in [
        ("release", &out_rel.asm_listing),
        ("debug", &out_dbg.asm_listing),
        ("sdasz80", &sdas),
    ] {
        assert!(
            !text.contains("xor 0x80") && !text.contains("xor #0x80"),
            "no xor 0x80 should be emitted in {label}:\n{text}"
        );
    }

    let vals: &[i16] = &[-32768, -32767, -2, -1, 0, 1, 2, 32766, 32767];
    for (mode_name, compiled) in [("release", &out_rel), ("debug", &out_dbg)] {
        let mut cpu = Z80::new();
        let mut hal = MockHal::default();
        cpu.ram[compiled.code_origin as usize
            ..compiled.code_origin as usize + compiled.resident_bin.len()]
            .copy_from_slice(&compiled.resident_bin);

        for &a in vals {
            for &b in vals {
                let mut expected: u16 = 0;
                if a < b { expected |= 0x0001; }
                if a <= b { expected |= 0x0002; }
                if a > b { expected |= 0x0004; }
                if a >= b { expected |= 0x0008; }
                if a == b { expected |= 0x0010; }
                if a != b { expected |= 0x0020; }
                if a < 0 { expected |= 0x0040; }
                if a <= 0 { expected |= 0x0080; }
                if a > 0 { expected |= 0x0100; }
                if a >= 0 { expected |= 0x0200; }
                if a == 0 { expected |= 0x0400; }
                if a != 0 { expected |= 0x0800; }
                if 0 < a { expected |= 0x1000; }
                if 0 >= a { expected |= 0x2000; }

                for fn_name in ["cmp_branches", "cmp_bools"] {
                    cpu.sp = 0xF000;
                    cpu.write8(0xFFFF, 0x76);
                    cpu.push16(0xFFFF);
                    cpu.set_hl(a as u16);
                    cpu.set_de(b as u16);
                    cpu.pc = compiled.symbols[fn_name];
                    cpu.halted = false;
                    while !cpu.halted {
                        assert!(cpu.steps < 50_000, "Z80 timeout in {fn_name}");
                        cpu.step(&mut hal);
                    }
                    assert_eq!(
                        cpu.hl(),
                        expected,
                        "{mode_name} {fn_name} mismatch for a={a}, b={b}: got 0x{:04X}, expected 0x{expected:04X}",
                        cpu.hl()
                    );
                }
            }
        }
    }
}

#[test]
fn z80_e2e_u32_eq_avoids_aun_ram_copies() {
    // 1. Minimal module comparing two u32 globals in control flow and bool expressions:
    //    only the 8 bytes for G_A + G_B should exist in __aun_ram (0 bytes of scratch copies).
    let minimal_src = r#"
static mut G_A: u32 = 0u32;
static mut G_B: u32 = 0u32;

pub fn cmp_ne_branch() -> u8 {
    if G_A != G_B {
        1u8
    } else {
        0u8
    }
}

pub fn cmp_eq_bool() -> bool {
    G_A == G_B
}
"#;
    let min_prog = aun_front::compile_str(0, minimal_src).expect("front");
    let min_out = aun_z80::compile_z80_with_options(
        &min_prog,
        &[],
        CompileOptions {
            code_origin: 0x0100,
            ram_base: 0x8000,
            ..CompileOptions::release()
        },
    )
    .expect("Z80 compile minimal u32 eq");
    assert!(
        !min_out.asm_listing.contains("ld (0x800") && !min_out.asm_listing.contains("ld (__aun_ram"),
        "expected zero scratch stores to __aun_ram for u32 ==/!=:\n{}",
        min_out.asm_listing
    );

    let min_sdas = aun_z80::compile_z80_sdasz80(
        "u32_eq_min",
        &min_prog,
        CompileOptions::release(),
    )
    .expect("sdasz80 compile minimal u32 eq");
    assert!(
        min_sdas.0.contains("ld de, (__aun_ram"),
        "expected direct global load into DE in sdasz80:\n{}",
        min_sdas.0
    );
    assert!(
        !min_sdas.0.contains("__aun_ram + 8") && !min_sdas.0.contains("ld (__aun_ram"),
        "expected zero scratch copies to __aun_ram for u32 ==/!=:\n{}",
        min_sdas.0
    );

    // 2. Comprehensive u32 / i32 equality and inequality E2E tests across globals,
    //    constants, IX struct fields, aliasing (same ptr), and runtime array slots.
    let src = r#"
struct Pair32 {
    x: u32,
    y: u32,
}

static mut G_A: u32 = 0u32;
static mut G_B: u32 = 0u32;
static mut G_IA: i32 = 0i32;
static mut G_IB: i32 = 0i32;
static mut G_P1: Pair32 = Pair32 { x: 0u32, y: 0u32 };
static mut G_P2: Pair32 = Pair32 { x: 0u32, y: 0u32 };
static mut G_KEY: u32 = 0u32;
static mut G_IDX: u8 = 0u8;
static mut G_ARR: [u32; 2] = [0u32, 0u32];

fn check_ix_vs_arg(p: &Pair32, k: u32) -> u8 {
    let mut mask: u8 = 0u8;
    if p.x == k {
        mask = mask | 0x01u8;
    }
    if p.y != 0xABCD_0000u32 {
        mask = mask | 0x02u8;
    }
    if p.x == p.y {
        mask = mask | 0x04u8;
    }
    if p.x == p.x {
        mask = mask | 0x08u8;
    }
    mask
}

fn check_ix_alias(p: &Pair32, q: &Pair32) -> bool {
    p.x == q.x
}

pub fn run_u32_eq_suite() -> u16 {
    let mut res: u16 = 0u16;
    if G_A != G_B {
        res = res | 0x0001u16;
    }
    if G_A == G_B {
        res = res | 0x0002u16;
    }
    if G_A == 0u32 {
        res = res | 0x0004u16;
    }
    if 0x1234_0000u32 == G_B {
        res = res | 0x0008u16;
    }
    if G_IA == -1i32 {
        res = res | 0x0010u16;
    }
    if G_IA != G_IB {
        res = res | 0x0020u16;
    }
    let b_eq: bool = G_A == G_B;
    if b_eq {
        res = res | 0x0040u16;
    }
    let ix_bits: u8 = check_ix_vs_arg(&G_P1, G_KEY);
    res = res | ((ix_bits as u16) << 8u16);
    if check_ix_alias(&G_P1, &G_P2) {
        res = res | 0x0080u16;
    }
    if check_ix_alias(&G_P1, &G_P1) && (G_ARR[G_IDX] == G_KEY) {
        res = res | 0x1000u16;
    }
    res
}
"#;
    let prog = aun_front::compile_str(0, src).expect("front");
    let out = aun_z80::compile_z80_with_options(
        &prog,
        &[],
        CompileOptions {
            code_origin: 0x0100,
            ram_base: 0x8000,
            ..CompileOptions::release()
        },
    )
    .expect("Z80 compile u32 eq suite");

    let sdas = aun_z80::compile_z80_sdasz80("u32_eq_suite", &prog, CompileOptions::release())
        .expect("sdasz80 compile u32 eq suite");
    assert!(sdas.0.contains("run_u32_eq_suite"));

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);

    let g_addr = |name: &str| -> usize {
        out.globals.iter().find(|g| g.name == name).unwrap().addr as usize
    };
    let write_u32 = |cpu: &mut Z80, addr: usize, v: u32| {
        let b = v.to_le_bytes();
        cpu.ram[addr..addr + 4].copy_from_slice(&b);
    };

    let cases: &[(u32, u32, i32, i32, u32, u32, u32, u32, u32, u8, u32, u32)] = &[
        // Matching both halves
        (0x1234_5678, 0x1234_5678, -1, -1, 0x9999_0001, 0xABCD_0000, 0x9999_0001, 0x0, 0x9999_0001, 0, 0x9999_0001, 0),
        // Low half differs, high half equal
        (0x1234_5678, 0x1234_5679, -1, 0, 0x1111_2222, 0x1111_2223, 0x1111_2222, 0, 0x1111_2222, 1, 0, 0x1111_2222),
        // Low half equal, high half differs
        (0x1234_5678, 0x1235_5678, 0x7FFF_0000, -0x7FFF_0000, 0xAAAA_5555, 0xAAAA_5555, 0xBBBB_5555, 0, 0xAAAA_5555, 1, 0, 0xFFFF_FFFF),
        // Zero and high-word const checks
        (0, 0x1234_0000, -0x8000_0000, -0x8000_0000, 0x0000_0001, 0xABCD_0000, 0x0000_0002, 0, 0x0000_0001, 0, 0, 0),
    ];

    for &(ga, gb, gia, gib, p1x, p1y, p2x, p2y, key, idx, a0, a1) in cases {
        write_u32(&mut cpu, g_addr("G_A"), ga);
        write_u32(&mut cpu, g_addr("G_B"), gb);
        write_u32(&mut cpu, g_addr("G_IA"), gia as u32);
        write_u32(&mut cpu, g_addr("G_IB"), gib as u32);
        write_u32(&mut cpu, g_addr("G_P1"), p1x);
        write_u32(&mut cpu, g_addr("G_P1") + 4, p1y);
        write_u32(&mut cpu, g_addr("G_P2"), p2x);
        write_u32(&mut cpu, g_addr("G_P2") + 4, p2y);
        write_u32(&mut cpu, g_addr("G_KEY"), key);
        cpu.ram[g_addr("G_IDX")] = idx;
        write_u32(&mut cpu, g_addr("G_ARR"), a0);
        write_u32(&mut cpu, g_addr("G_ARR") + 4, a1);

        cpu.sp = 0x7FFF;
        cpu.write8(0xFFFF, 0x76);
        cpu.push16(0xFFFF);
        cpu.pc = out.symbols["run_u32_eq_suite"];
        cpu.halted = false;
        while !cpu.halted {
            assert!(cpu.steps < 50_000, "Z80 timeout in run_u32_eq_suite");
            cpu.step(&mut hal);
        }

        let mut expected: u16 = 0;
        if ga != gb {
            expected |= 0x0001;
        }
        if ga == gb {
            expected |= 0x0002 | 0x0040;
        }
        if ga == 0 {
            expected |= 0x0004;
        }
        if gb == 0x1234_0000 {
            expected |= 0x0008;
        }
        if gia == -1 {
            expected |= 0x0010;
        }
        if gia != gib {
            expected |= 0x0020;
        }
        if p1x == p2x {
            expected |= 0x0080;
        }
        let mut ix_bits: u16 = 0;
        if p1x == key {
            ix_bits |= 0x01;
        }
        if p1y != 0xABCD_0000 {
            ix_bits |= 0x02;
        }
        if p1x == p1y {
            ix_bits |= 0x04;
        }
        ix_bits |= 0x08;
        expected |= ix_bits << 8;
        let arr_val = if idx == 0 { a0 } else { a1 };
        if arr_val == key {
            expected |= 0x1000;
        }
        assert_eq!(
            cpu.hl(),
            expected,
            "mismatch for case ga={ga:#x} gb={gb:#x} p1=({p1x:#x},{p1y:#x}) key={key:#x}"
        );
    }
}

#[test]
fn z80_e2e_loop_phi_reg_no_ram_roundtrip_and_swap_cycles() {
    // 1. put_2d-style loop: register-allocated loop variables must not round-trip to __aun_ram.
    let put_2d_src = r#"
pub fn put_2d(v_in: u8) -> u16 {
    let mut v: u8 = v_in;
    let mut d: u8 = 0u8;
    while v >= 10u8 {
        v = v -% 10u8;
        d = d +% 1u8;
    }
    ((d as u16) << 8u16) | (v as u16)
}
"#;
    let put_prog = aun_front::compile_str(0, put_2d_src).expect("front");
    let put_out = aun_z80::compile_z80_with_options(
        &put_prog,
        &[],
        CompileOptions {
            code_origin: 0x0100,
            ram_base: 0x8000,
            ..CompileOptions::release()
        },
    )
    .expect("Z80 compile put_2d");
    assert!(
        !put_out.asm_listing.contains("(0x800"),
        "put_2d loop should not access __aun_ram:\n{}",
        put_out.asm_listing
    );

    let put_sdas = aun_z80::compile_z80_sdasz80("put_2d", &put_prog, CompileOptions::release())
        .expect("sdasz80 compile put_2d");
    assert!(
        !put_sdas.0.contains("__aun_ram"),
        "put_2d must not access __aun_ram per iteration:\n{}",
        put_sdas.0
    );

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[put_out.code_origin as usize..put_out.code_origin as usize + put_out.resident_bin.len()]
        .copy_from_slice(&put_out.resident_bin);
    for v_in in [0u8, 1, 9, 10, 11, 19, 42, 99, 100, 200, 255] {
        cpu.sp = 0x7FFF;
        cpu.write8(0xFFFF, 0x76);
        cpu.push16(0xFFFF);
        cpu.a = v_in;
        cpu.pc = put_out.symbols["put_2d"];
        cpu.halted = false;
        while !cpu.halted {
            assert!(cpu.steps < 5_000, "Z80 timeout in put_2d({v_in})");
            cpu.step(&mut hal);
        }
        let expected = (((v_in / 10) as u16) << 8) | ((v_in % 10) as u16);
        assert_eq!(cpu.hl(), expected, "put_2d({v_in}) failed");
    }

    // 2. Swap cycle (a, b = b, a) and 3-way rotation cycle (a, b, c = b, c, a) + u16 Phi accumulators.
    let cycle_src = r#"
static mut C_A: u8 = 0u8;
static mut C_B: u8 = 0u8;
static mut C_C: u8 = 0u8;
static mut C_N: u8 = 0u8;
static mut C_STEP: u16 = 0u16;

pub fn run_swap2() -> u16 {
    let mut a: u8 = C_A;
    let mut b: u8 = C_B;
    let mut n: u8 = C_N;
    while n > 0u8 {
        let t: u8 = a;
        a = b;
        b = t;
        n = n -% 1u8;
    }
    ((a as u16) << 8u16) | (b as u16)
}

pub fn run_rot3() -> u16 {
    let mut a: u8 = C_A;
    let mut b: u8 = C_B;
    let mut c: u8 = C_C;
    let mut n: u8 = C_N;
    while n > 0u8 {
        let t: u8 = a;
        a = b;
        b = c;
        c = t;
        n = n -% 1u8;
    }
    ((a as u16) << 8u16) | ((b as u16) << 4u16) | (c as u16)
}

pub fn run_accum16() -> u16 {
    let mut acc: u16 = 0x1000u16;
    let step: u16 = C_STEP;
    let mut n: u8 = C_N;
    while n > 0u8 {
        acc = acc +% step;
        n = n -% 1u8;
    }
    acc
}
"#;
    let cyc_prog = aun_front::compile_str(0, cycle_src).expect("front");
    let cyc_out = aun_z80::compile_z80_with_options(
        &cyc_prog,
        &[],
        CompileOptions {
            code_origin: 0x0100,
            ram_base: 0x8000,
            ..CompileOptions::release()
        },
    )
    .expect("Z80 compile phi cycle tests");

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[cyc_out.code_origin as usize..cyc_out.code_origin as usize + cyc_out.resident_bin.len()]
        .copy_from_slice(&cyc_out.resident_bin);
    let g = |name: &str| -> usize {
        cyc_out.globals.iter().find(|g| g.name == name).unwrap().addr as usize
    };

    for n in 0u8..=5 {
        cpu.ram[g("C_A")] = 0x12;
        cpu.ram[g("C_B")] = 0xA7;
        cpu.ram[g("C_N")] = n;
        cpu.sp = 0x7FFF;
        cpu.write8(0xFFFF, 0x76);
        cpu.push16(0xFFFF);
        cpu.pc = cyc_out.symbols["run_swap2"];
        cpu.halted = false;
        while !cpu.halted {
            assert!(cpu.steps < 5_000, "Z80 timeout in run_swap2({n})");
            cpu.step(&mut hal);
        }
        let exp2 = if n % 2 == 0 { 0x12A7u16 } else { 0xA712u16 };
        assert_eq!(cpu.hl(), exp2, "run_swap2(n={n}) failed");

        cpu.ram[g("C_A")] = 1;
        cpu.ram[g("C_B")] = 2;
        cpu.ram[g("C_C")] = 3;
        cpu.ram[g("C_N")] = n;
        cpu.sp = 0x7FFF;
        cpu.push16(0xFFFF);
        cpu.pc = cyc_out.symbols["run_rot3"];
        cpu.halted = false;
        while !cpu.halted {
            assert!(cpu.steps < 5_000, "Z80 timeout in run_rot3({n})");
            cpu.step(&mut hal);
        }
        let exp3 = match n % 3 {
            0 => (1 << 8) | (2 << 4) | 3,
            1 => (2 << 8) | (3 << 4) | 1,
            _ => (3 << 8) | (1 << 4) | 2,
        };
        assert_eq!(cpu.hl(), exp3, "run_rot3(n={n}) failed");

        let step = 0x0123u16;
        cpu.ram[g("C_STEP")..g("C_STEP") + 2].copy_from_slice(&step.to_le_bytes());
        cpu.ram[g("C_N")] = n;
        cpu.sp = 0x7FFF;
        cpu.push16(0xFFFF);
        cpu.pc = cyc_out.symbols["run_accum16"];
        cpu.halted = false;
        while !cpu.halted {
            assert!(cpu.steps < 5_000, "Z80 timeout in run_accum16({n})");
            cpu.step(&mut hal);
        }
        assert_eq!(
            cpu.hl(),
            0x1000u16.wrapping_add(step.wrapping_mul(n as u16)),
            "run_accum16(n={n}) failed"
        );
    }
}

#[test]
fn z80_e2e_mulu16_32_and_muls16_32_8x16_fast_path() {
    let src = r#"
static mut IN_UA: u16 = 0u16;
static mut IN_UB: u16 = 0u16;
static mut OUT_U: u32 = 0u32;
static mut IN_SA: i16 = 0i16;
static mut IN_SB: i16 = 0i16;
static mut OUT_S: i32 = 0i32;

pub fn mul_u16_32() -> u32 {
    let r: u32 = (IN_UA as u32) * (IN_UB as u32);
    OUT_U = r;
    r
}

pub fn mul_s16_32() -> i32 {
    let r: i32 = (IN_SA as i32) * (IN_SB as i32);
    OUT_S = r;
    r
}
"#;
    let prog = aun_front::compile_str(0, src).expect("front");
    let out = aun_z80::compile_z80_with_options(
        &prog,
        &[],
        CompileOptions {
            code_origin: 0x0100,
            ram_base: 0x8000,
            ..CompileOptions::release()
        },
    )
    .expect("Z80 compile mul16->32 fast path");

    // WCET must remain finitely boundable through __aun_mulu16_32 / __aun_muls16_32.
    let wcet_dbg = aun_z80::wcet::compute_wcet(&prog, &out.asm_listing, &out.symbols, &out.overlays);
    assert!(
        out.fn_wcet_tstates.get("mul_u16_32").copied().unwrap_or(0) > 0,
        "expected finite WCET for mul_u16_32: bounds={:?}",
        wcet_dbg.fn_bounds
    );
    assert!(
        out.fn_wcet_tstates.get("mul_s16_32").copied().unwrap_or(0) > 0,
        "expected finite WCET for mul_s16_32: bounds={:?}",
        wcet_dbg.fn_bounds
    );

    let sdas = aun_z80::compile_z80_sdasz80("mul16_32", &prog, CompileOptions::release())
        .expect("sdasz80 compile mul16->32");
    assert!(sdas.0.contains("__aun_mulu16_32_8lp"));

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    let g = |name: &str| -> usize {
        out.globals.iter().find(|g| g.name == name).unwrap().addr as usize
    };

    let run_u = |cpu: &mut Z80, hal: &mut MockHal, a: u16, b: u16| -> (u32, u64) {
        cpu.ram[g("IN_UA")..g("IN_UA") + 2].copy_from_slice(&a.to_le_bytes());
        cpu.ram[g("IN_UB")..g("IN_UB") + 2].copy_from_slice(&b.to_le_bytes());
        cpu.sp = 0x7FFF;
        cpu.write8(0xFFFF, 0x76);
        cpu.push16(0xFFFF);
        cpu.pc = out.symbols["mul_u16_32"];
        cpu.halted = false;
        cpu.steps = 0;
        let t0 = cpu.tstates;
        while !cpu.halted {
            assert!(cpu.steps < 5_000, "Z80 timeout in mul_u16_32({a}, {b})");
            cpu.step(hal);
        }
        let elapsed = cpu.tstates - t0;
        let out_addr = g("OUT_U");
        let mem_val = u32::from_le_bytes([
            cpu.ram[out_addr],
            cpu.ram[out_addr + 1],
            cpu.ram[out_addr + 2],
            cpu.ram[out_addr + 3],
        ]);
        let reg_val = ((cpu.hl() as u32) << 16) | (cpu.de() as u32);
        assert_eq!(mem_val, reg_val, "OUT_U != HL:DE for {a:#x} * {b:#x}");
        (mem_val, elapsed)
    };

    let run_s = |cpu: &mut Z80, hal: &mut MockHal, a: i16, b: i16| -> (i32, u64) {
        cpu.ram[g("IN_SA")..g("IN_SA") + 2].copy_from_slice(&a.to_le_bytes());
        cpu.ram[g("IN_SB")..g("IN_SB") + 2].copy_from_slice(&b.to_le_bytes());
        cpu.sp = 0x7FFF;
        cpu.write8(0xFFFF, 0x76);
        cpu.push16(0xFFFF);
        cpu.pc = out.symbols["mul_s16_32"];
        cpu.halted = false;
        cpu.steps = 0;
        let t0 = cpu.tstates;
        while !cpu.halted {
            assert!(cpu.steps < 5_000, "Z80 timeout in mul_s16_32({a}, {b})");
            cpu.step(hal);
        }
        let elapsed = cpu.tstates - t0;
        let out_addr = g("OUT_S");
        let mem_val = i32::from_le_bytes([
            cpu.ram[out_addr],
            cpu.ram[out_addr + 1],
            cpu.ram[out_addr + 2],
            cpu.ram[out_addr + 3],
        ]);
        let reg_val = (((cpu.hl() as u32) << 16) | (cpu.de() as u32)) as i32;
        assert_eq!(mem_val, reg_val, "OUT_S != HL:DE for {a} * {b}");
        (mem_val, elapsed)
    };

    let u_edge: &[u16] = &[0, 1, 2, 0x00FF, 0x0100, 0x0101, 0x7FFF, 0x8000, 0x8001, 0xFFFF];
    for &a in u_edge {
        for &b in u_edge {
            let (got, _) = run_u(&mut cpu, &mut hal, a, b);
            assert_eq!(got, (a as u32) * (b as u32), "u16*u16 failed: {a:#x} * {b:#x}");
        }
    }

    let s_edge: &[i16] = &[0, 1, -1, 127, -128, 255, -255, 256, -256, 0x7FFF, -0x7FFF, -32768];
    for &a in s_edge {
        for &b in s_edge {
            let (got, _) = run_s(&mut cpu, &mut hal, a, b);
            assert_eq!(got, (a as i32) * (b as i32), "i16*i16 failed: {a} * {b}");
        }
    }

    // Verify 8x16 fast path triggers on either operand having high byte == 0 and saves T-states.
    let (v_lhs8, t_lhs8) = run_u(&mut cpu, &mut hal, 0x00FF, 0xFFFF);
    let (v_rhs8, t_rhs8) = run_u(&mut cpu, &mut hal, 0xFFFF, 0x00FF);
    let (v_full, t_full) = run_u(&mut cpu, &mut hal, 0x01FF, 0xFFFF);
    assert_eq!(v_lhs8, 0x00FF * 0xFFFF);
    assert_eq!(v_rhs8, 0xFFFF * 0x00FF);
    assert_eq!(v_full, 0x01FF * 0xFFFF);
    assert!(
        t_lhs8 + 150 < t_full,
        "expected LHS hi==0 fast path to save >=150 T-states (lhs8={t_lhs8}, full16={t_full})"
    );
    assert!(
        t_rhs8 + 150 < t_full,
        "expected RHS hi==0 fast path to save >=150 T-states (rhs8={t_rhs8}, full16={t_full})"
    );

    let (vs_fast, ts_fast) = run_s(&mut cpu, &mut hal, -255, 0x7FFF);
    let (vs_full, ts_full) = run_s(&mut cpu, &mut hal, -257, 0x7FFF);
    assert_eq!(vs_fast, -255 * 0x7FFF);
    assert_eq!(vs_full, -257 * 0x7FFF);
    assert!(
        ts_fast + 150 < ts_full,
        "expected signed abs-hi==0 fast path to save >=150 T-states (fast={ts_fast}, full={ts_full})"
    );
}

#[test]
fn z80_e2e_hud_mem_write_ldir_slice_osr_and_aligned256_store() {
    let src = r#"
        struct Hud {
            line: [u8; 44],
        }

        // Force G_HUD onto the next 256B page (0xC100 under default ram_base 0xC000)
        // to test non-zero high-byte folding (`ld h, 0xC1`).
        static mut PAD_BEFORE: [u8; 7] = [0u8; 7];
        #[align(256)]
        static mut G_HUD: Hud = Hud { line: [0u8; 44] };

        pub fn tvram_flush(dst: u16) {
            let col0: u16 = 2u16;
            for i in 0u8..44u8 {
                unsafe { mem_write_u8(dst +% col0 +% (i as u16), G_HUD.line[i as u16]) };
            }
        }

        pub fn put_str(col: u8, s: &const [u8]) {
            let mut c: u8 = col;
            let mut i: u16 = 0u16;
            while i < s.len() {
                G_HUD.line[c as u16] = s[i];
                c = c +% 1u8;
                i = i +% 1u16;
            }
        }

        pub fn put_str_for(col: u8, s: &const [u8]) {
            let mut c: u8 = col;
            for i in 0u16..s.len() {
                G_HUD.line[c as u16] = s[i];
                c = c +% 1u8;
            }
        }

        pub fn read_vram_loop(src: u16) {
            for i in 0u8..44u8 {
                G_HUD.line[i as u16] = unsafe { mem_read_u8(src +% (i as u16)) };
            }
        }

        pub fn fill_vram_loop(dst: u16) {
            for i in 0u8..20u8 {
                unsafe { mem_write_u8(dst +% (i as u16), 0x20u8) };
            }
        }

        pub fn run() -> u8 {
            PAD_BEFORE[0] = 0xAAu8;
            put_str(0u8, "SCORE");
            put_str_for(6u8, "0042");
            tvram_flush(0xD800u16);
            fill_vram_loop(0xDA00u16);
            PAD_BEFORE[0]
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front compile");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("compile_z80_with_options should succeed");

    let fn_asm = |label: &str| -> String {
        let mut inside = false;
        let mut lines = Vec::new();
        for line in out.asm_listing.lines() {
            let trimmed = line.trim();
            if trimmed == format!("{label}:") {
                inside = true;
            } else if inside && trimmed.ends_with(':') && !trimmed.starts_with(&format!("{label}_")) {
                break;
            }
            if inside {
                lines.push(line);
            }
        }
        // Follow a final jump into a tail shared with another function (`_tail<N>`).
        if let Some(tail) = lines.iter().rev().find(|l| !l.trim().is_empty()).and_then(|l| {
            let t = l.trim();
            t.strip_prefix("jr ").or_else(|| t.strip_prefix("jp ")).filter(|x| x.contains("_tail"))
        }) {
            let tail_lbl = format!("{tail}:");
            let mut in_tail = false;
            for line in out.asm_listing.lines() {
                if line.trim() == tail_lbl {
                    in_tail = true;
                } else if in_tail {
                    lines.push(line);
                    if line.trim() == "ret" {
                        break;
                    }
                }
            }
        }
        lines.join("\n")
    };

    let flush_asm = fn_asm("tvram_flush");
    assert!(
        flush_asm.contains("    ldir"),
        "tvram_flush should lower mem_write_u8 copy loop to ldir:\n{flush_asm}"
    );
    let read_asm = fn_asm("read_vram_loop");
    assert!(
        read_asm.contains("    ldir"),
        "read_vram_loop should lower mem_read_u8 copy loop to ldir:\n{read_asm}"
    );
    let fill_asm = fn_asm("fill_vram_loop");
    assert!(
        fill_asm.contains("    ldir"),
        "fill_vram_loop should lower mem_write_u8 fill loop (len=20) to overlapping ldir:\n{fill_asm}"
    );

    let hud_addr = out.globals.iter().find(|g| g.name == "G_HUD").unwrap().addr;
    assert_eq!(hud_addr & 0x00FF, 0, "G_HUD must be 256B-aligned: {hud_addr:#06x}");
    assert_eq!(hud_addr, 0xC100, "G_HUD expected at 0xC100 after PAD_BEFORE");

    for fname in ["put_str", "put_str_for"] {
        let asm = fn_asm(fname);
        assert!(
            asm.contains("ld h, 0xC1"),
            "{fname} should fold 256B-aligned G_HUD.line[c] store into `ld h, 0xC1`:\n{asm}"
        );
        assert!(
            !asm.contains("add hl, de"),
            "{fname} should not emit `add hl, de` for either slice OSR or 256B-aligned store:\n{asm}"
        );
        assert!(
            asm.contains("inc ix") && asm.contains("dec bc"),
            "{fname} should walk slice via OSR IX pointer + BC countdown:\n{asm}"
        );
    }

    // Check sdasz80 mode preserves relocatable `#__aun_ram` (does not hardcode fixed `ld h, #0xC1`).
    let (sdas, _ram_bytes, _max_stack) =
        compile_z80_sdasz80("hud_e2e", &prog, CompileOptions::release())
            .expect("compile_z80_sdasz80 should succeed");
    assert!(
        !sdas.contains("ld h, #0xC1"),
        "sdasz80 must not hardcode fixed 256B page high byte for relocatable __aun_ram:\n{sdas}"
    );
    assert!(
        sdas.contains("ld de, #(__aun_ram + 256)")
            && sdas.contains("ldir")
            && sdas.contains("inc ix"),
        "sdasz80 should still emit ldir and slice OSR `inc ix` while keeping #(__aun_ram + 256) relocatable:\n{sdas}"
    );

    // Execute on Z80 emulator and verify runtime output!
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.sp = 0xF000;
    cpu.write8(0xFFFF, 0x76);
    cpu.push16(0xFFFF);
    cpu.pc = out.symbols["run"];
    cpu.halted = false;
    while !cpu.halted {
        assert!(cpu.steps < 50_000, "Z80 step timeout in run");
        cpu.step(&mut hal);
    }
    assert_eq!(cpu.a, 0xAA);
    assert_eq!(&cpu.ram[0xD802..0xD807], b"SCORE");
    assert_eq!(cpu.ram[0xD807], 0);
    assert_eq!(&cpu.ram[0xD808..0xD80C], b"0042");
    assert_eq!(&cpu.ram[0xD80C..0xD82E], &[0u8; 34]);
    assert_eq!(&cpu.ram[0xDA00..0xDA14], &[0x20u8; 20]);

    // Also test read_vram_loop(0xD900) copies 44 bytes into G_HUD.line
    let pattern: Vec<u8> = (0u8..44u8).map(|i| i ^ 0x5A).collect();
    cpu.ram[0xD900..0xD92C].copy_from_slice(&pattern);
    cpu.sp = 0xF000;
    cpu.push16(0xFFFF);
    cpu.set_hl(0xD900);
    cpu.pc = out.symbols["read_vram_loop"];
    cpu.halted = false;
    while !cpu.halted {
        assert!(cpu.steps < 50_000, "Z80 step timeout in read_vram_loop");
        cpu.step(&mut hal);
    }
    assert_eq!(&cpu.ram[hud_addr as usize..hud_addr as usize + 44], &pattern[..]);
}

#[test]
fn z80_e2e_static_mut_nonzero_init_with_crt0_and_gsinit() {
    let src = r#"
pub static mut COUNTER: u16 = 0x1234u16;
pub static mut BYTE_INIT: u8 = 0x5Au8;
pub static mut TABLE: [u8; 4] = [0x11u8, 0x22u8, 0x33u8, 0x44u8];
pub static mut ZERO_VAL: u16 = 0u16;
pub static mut UNINIT_BUF: [u8; 4];

pub fn main() -> u16 {
    if ZERO_VAL != 0u16 || UNINIT_BUF[0] != 0u8 {
        return 0xDEADu16;
    }
    COUNTER = COUNTER + 1u16;
    COUNTER + (BYTE_INIT as u16) + (TABLE[2] as u16)
}
"#;
    let crt0 = r#"
    .area _CODE
_crt0_entry::
    ; Zero-fill s__DATA .. s__DATA + l__DATA (gsinit pattern)
    ld hl, #s__DATA
    ld bc, #l__DATA
_gs_zero_loop:
    ld a, b
    or c
    jr z, _gs_zero_done
    ld (hl), #0
    inc hl
    dec bc
    jr _gs_zero_loop
_gs_zero_done:
    ; Copy s__INITIALIZER -> s__INITIALIZED (l__INITIALIZER bytes)
    ld hl, #s__INITIALIZER
    ld de, #s__INITIALIZED
    ld bc, #l__INITIALIZER
    ld a, b
    or c
    jr z, _gs_init_done
    ldir
_gs_init_done:
    call _main
    ret
"#;
    let file = aun_front::Parser::parse_str(0, src).expect("parse");
    let prog = aun_front::Checker::check_and_lower(&file).expect("check");
    let mut opts = CompileOptions::release();
    opts.symbol_prefix = Some("_".to_string());
    let ext = vec![aun_z80::ExternalAsm {
        name: "crt0.s".to_string(),
        source: crt0.to_string(),
        owner_state: None,
        is_startup: true,
    }];
    let out = aun_z80::compile_z80_with_external_asms(&prog, &ext, opts)
        .expect("compile_z80_with_external_asms");

    let s_init = out.symbols["s__INITIALIZED"];
    let l_init = out.symbols["l__INITIALIZER"];
    let s_data = out.symbols["s__DATA"];
    assert!(l_init >= 7, "expected >= 7 initialized bytes, got {l_init}");
    assert_eq!(s_data, s_init + l_init);

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    // Pre-poison RAM so we verify gsinit zeroes s__DATA without clobbering s__INITIALIZED.
    for b in &mut cpu.ram[0xC000..0xC080] {
        *b = 0xAA;
    }
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.sp = 0xF000;
    cpu.write8(0xFFFF, 0x76);
    cpu.push16(0xFFFF);
    cpu.pc = out.code_origin;
    cpu.halted = false;
    while !cpu.halted {
        assert!(cpu.steps < 100_000, "Z80 timeout in gsinit e2e");
        cpu.step(&mut hal);
    }
    // 0x1235 + 0x5A + 0x33 = 0x12C2
    assert_eq!(cpu.hl(), 0x12C2);
    let table_addr = out.symbols["_TABLE"] as usize;
    assert_eq!(&cpu.ram[table_addr..table_addr + 4], &[0x11, 0x22, 0x33, 0x44]);
    let zero_addr = out.symbols["_ZERO_VAL"] as usize;
    assert_eq!(&cpu.ram[zero_addr..zero_addr + 2], &[0x00, 0x00]);
}

#[test]
fn z80_e2e_default_startup_init_and_reentrant_main() {
    let src = r#"
pub static mut X: u16 = 0x1000u16;
pub static mut Z: u8 = 0u8;

pub fn main() -> u16 {
    X = X + 1u16;
    Z = Z + 1u8;
    X + (Z as u16)
}
"#;
    let file = aun_front::Parser::parse_str(0, src).expect("parse");
    let prog = aun_front::Checker::check_and_lower(&file).expect("check");
    let out = compile_z80(&prog).expect("compile_z80");
    assert!(out.symbols.contains_key("__aun_start"));
    assert!(out.symbols.contains_key("__aun_startup_init"));

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);

    // 1st invocation from code_origin runs __aun_start -> __aun_startup_init -> main.
    cpu.sp = 0xF000;
    cpu.write8(0xFFFF, 0x76);
    cpu.push16(0xFFFF);
    cpu.pc = out.code_origin;
    cpu.halted = false;
    while !cpu.halted {
        assert!(cpu.steps < 100_000);
        cpu.step(&mut hal);
    }
    assert_eq!(cpu.hl(), 0x1002);

    // 2nd invocation directly at `main` must preserve mutated RAM state (not re-init globals).
    cpu.sp = 0xF000;
    cpu.write8(0xFFFF, 0x76);
    cpu.push16(0xFFFF);
    cpu.pc = out.symbols["main"];
    cpu.halted = false;
    while !cpu.halted {
        assert!(cpu.steps < 100_000);
        cpu.step(&mut hal);
    }
    assert_eq!(cpu.hl(), 0x1004);
}

#[test]
fn z80_e2e_external_asm_private_label_scoping_and_symbol_prefix() {
    let src = r#"
#[export_name = "_custom_state"]
pub static mut STATE: u8 = 0x05u8;
pub static mut BASE_VAL: u16 = 0x0100u16;

#[export_name("_stage1_on_target_hit")]
pub fn hit_bonus() -> u16 {
    BASE_VAL + 7u16
}

pub fn main() -> u16 {
    BASE_VAL = BASE_VAL + (STATE as u16);
    BASE_VAL
}
"#;
    let mod_a = r#"
    .area _CODE
ITER = 3
_mod_a_sum::
    ld b, #ITER
    xor a
_psp_loop:
    add a, #0x10
    djnz _psp_loop
    jr 1$
    nop
1$:
    push af
    call _shared_bonus
    ld c, a
    pop af
    add a, c
    ret
_priv_ref:
    .dw _psp_loop
"#;
    let mod_b = r#"
    .area _CODE
ITER = 4
_mod_b_sum::
    ld b, #ITER
    xor a
_psp_loop:
    inc a
    djnz _psp_loop
    jr 1$
    nop
1$:
    push af
    call _shared_bonus
    ld c, a
    pop af
    add a, c
    ret
    .globl _shared_bonus
_shared_bonus:
    ld a, #2
    ret
_priv_ref:
    .dw _psp_loop
"#;
    let crt0 = r#"
    .area _CODE
_crt0_entry::
    call __aun_startup_init
    call _mod_a_sum
    ld e, a
    call _mod_b_sum
    add a, e
    ld e, a
    ld d, #0
    push de
    call _stage1_on_target_hit
    pop de
    add hl, de
    push hl
    call _main
    pop de
    add hl, de
    ld a, (_custom_state)
    ld e, a
    ld d, #0
    add hl, de
    ret
"#;
    let file = aun_front::Parser::parse_str(0, src).expect("parse");
    let prog = aun_front::Checker::check_and_lower(&file).expect("check");
    let mut opts = CompileOptions::release();
    opts.symbol_prefix = Some("_".to_string());
    let ext = vec![
        aun_z80::ExternalAsm {
            name: "crt0.s".to_string(),
            source: crt0.to_string(),
            owner_state: None,
            is_startup: true,
        },
        aun_z80::ExternalAsm {
            name: "mod_a.s".to_string(),
            source: mod_a.to_string(),
            owner_state: None,
            is_startup: false,
        },
        aun_z80::ExternalAsm {
            name: "mod_b.s".to_string(),
            source: mod_b.to_string(),
            owner_state: None,
            is_startup: false,
        },
    ];
    let out = aun_z80::compile_z80_with_external_asms(&prog, &ext, opts)
        .expect("compile_z80_with_external_asms");
    assert!(out.symbols.contains_key("_main"));
    assert!(out.symbols.contains_key("_stage1_on_target_hit"));
    assert!(out.symbols.contains_key("_custom_state"));
    assert!(out.symbols.contains_key("_BASE_VAL"));
    assert!(!out.symbols.contains_key("_psp_loop"));
    assert!(!out.symbols.contains_key("_priv_ref"));
    assert!(!out.symbols.contains_key("ITER"));

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.sp = 0xF000;
    cpu.write8(0xFFFF, 0x76);
    cpu.push16(0xFFFF);
    cpu.pc = out.code_origin;
    cpu.halted = false;
    while !cpu.halted {
        assert!(cpu.steps < 100_000, "Z80 timeout in multi-ext scoping e2e");
        cpu.step(&mut hal);
    }
    // mod_a_sum = 3*0x10 + 2 = 0x32 (50)
    // mod_b_sum = 4*1 + 2 = 6
    // stage1_on_target_hit = 0x0100 + 7 = 0x0107 (263)
    // main = 0x0100 + 5 = 0x0105 (261)
    // _custom_state = 5
    // total = 50 + 6 + 263 + 261 + 5 = 585 (0x0249)
    assert_eq!(cpu.hl(), 585);
}

#[test]
fn z80_e2e_issue38_stack_arg_extern_call_not_outlined() {
    let aun_src = r#"
        extern "asm" {
            fn _callee_stack_u8(ptr: u16 in HL, val: u8 in stack) clobbers(A, B, C, D, E, H, L, F);
        }

        static mut FLAG: u8 = 0u8;
        static mut LOG: u16 = 0u16;

        pub fn stage_hit(kind: u8) -> u8 {
            if kind == 1u8 {
                _callee_stack_u8(0xC800u16, 5u8);
                if FLAG != 0u8 { return 1u8; }
            } else {
                _callee_stack_u8(0xC800u16, 5u8);
                if FLAG != 0u8 { return 2u8; }
            }
            0u8
        }

        pub fn main() -> u16 {
            let r1: u8 = stage_hit(1u8);
            let a1: u16 = LOG;
            let r2: u8 = stage_hit(2u8);
            let a2: u16 = LOG;
            a1 + a2 + (r1 as u16) + (r2 as u16)
        }
    "#;
    // Exact SDCC --sdcccall(1) 1-byte stack arg callee-cleanup:
    // Before `call`: caller executed `push af; inc sp` -> SP decreases by 1, arg byte at [SP+0].
    // After `call`: return address at [SP+0..+1], arg byte at [SP+2].
    // Callee pops return addr (hl), reads arg byte + pops 1 byte (`dec sp; pop af`), jumps `(hl)`.
    let ext_s_exact = r#"
        .area _CODE
        .globl _callee_stack_u8
    _callee_stack_u8:
        ex de, hl       ; ptr in DE
        pop hl          ; return addr in HL
        dec sp          ; align so high byte of AF is the 1-byte stack arg
        pop af          ; A = stack arg, SP += 2 -> net SP += 1 (callee cleaned 1B arg)
        xor e
        xor d
        ld (LOG), a
        ld a, #1
        ld (FLAG), a
        jp (hl)
    "#;
    let prog = aun_front::compile_str(0, aun_src).expect("front");

    // 1. Verify `--format sdasz80` never places `_callee_stack_u8` inside `__aun_out_*`.
    let (sdas_txt, _, _) =
        aun_z80::compile_z80_sdasz80("issue38", &prog, CompileOptions::release())
            .expect("sdasz80");
    if let Some(pos) = sdas_txt.find("__aun_out_") {
        assert!(
            !sdas_txt[pos..].contains("_callee_stack_u8"),
            "outlined helper must never call stack-arg extern `_callee_stack_u8`:\n{sdas_txt}"
        );
    }

    // 2. Verify `--format bin` + Z80 execution preserves SP & return address cleanly.
    let ext = vec![aun_z80::ExternalAsm {
        name: "callee.s".to_string(),
        source: ext_s_exact.to_string(),
        owner_state: None,
        is_startup: false,
    }];
    let out = aun_z80::compile_z80_with_external_asms(&prog, &ext, CompileOptions::release())
        .expect("bin");
    if let Some(pos) = out.asm_listing.find("__aun_out_") {
        assert!(
            !out.asm_listing[pos..].contains("_callee_stack_u8"),
            "outlined helper in bin mode must never call `_callee_stack_u8`:\n{}",
            out.asm_listing
        );
    }

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.sp = 0xF000;
    cpu.write8(0xFFFF, 0x76);
    cpu.push16(0xFFFF);
    cpu.pc = out.code_origin;
    cpu.halted = false;
    while !cpu.halted {
        assert!(cpu.steps < 50_000, "Z80 timeout/corrupt return on #38");
        cpu.step(&mut hal);
    }
    assert_eq!(cpu.sp, 0xF000, "SP must remain balanced across stack-arg calls");
    // A = 5 ^ 0x00 ^ 0xC8 = 205; a1=205, a2=205, r1=1, r2=2 => 413
    assert_eq!(cpu.hl(), 413);
}

#[test]
fn z80_e2e_issue39_main_event_loop_retains_cold_outlining() {
    // Standalone `main() { loop { ... } }` event loops call every scene/menu handler in the
    // binary; transitive `loop_hot` must NOT suppress cold outlining across those handlers, while
    // running inside Z80 emulation with exact semantics.
    let src = r#"
        extern "asm" {
            fn _hw_sync(tick: u8 in A) clobbers(A, B, C, D, E, H, L, F);
        }

        static mut ACC: u16 = 0u16;
        static mut DONE: u8 = 0u8;
        static mut SX: u16 = 10u16;
        static mut SY: u16 = 20u16;
        static mut SZ: u16 = 30u16;

        pub fn scene_cold_a(x: u16, y: u16, z: u16) {
            ACC = ACC + (x ^ 0x13u16) + (y ^ 0x29u16) + (z ^ 0x37u16) + 7u16;
        }

        pub fn scene_cold_b(x: u16, y: u16, z: u16) {
            ACC = ACC + (x ^ 0x13u16) + (y ^ 0x29u16) + (z ^ 0x37u16) + 9u16;
        }

        pub fn scene_cold_c(x: u16, y: u16, z: u16) {
            ACC = ACC + (x ^ 0x13u16) + (y ^ 0x29u16) + (z ^ 0x37u16) + 11u16;
        }

        pub fn main() -> u16 {
            let mut phase: u8 = 0u8;
            loop {
                _hw_sync(phase);
                if phase == 0u8 {
                    scene_cold_a(SX, SY, SZ);
                } else if phase == 1u8 {
                    scene_cold_b(SX, SY, SZ);
                } else if phase == 2u8 {
                    scene_cold_c(SX, SY, SZ);
                } else {
                    DONE = 1u8;
                    break;
                }
                phase = phase + 1u8;
            }
            ACC
        }
    "#;
    let ext_s = r#"
        .area _CODE
        .globl _hw_sync
    _hw_sync:
        ret
    "#;
    let prog = aun_front::compile_str(0, src).expect("front");

    let (sdas_txt, _, _) =
        aun_z80::compile_z80_sdasz80("issue39", &prog, CompileOptions::release())
            .expect("sdasz80");
    assert!(
        sdas_txt.contains("__aun_out_"),
        "cold handlers called from main() event loop must still emit `__aun_out_*` helpers:\n{sdas_txt}"
    );

    let ext = vec![aun_z80::ExternalAsm {
        name: "sync.s".to_string(),
        source: ext_s.to_string(),
        owner_state: None,
        is_startup: false,
    }];
    let out = aun_z80::compile_z80_with_external_asms(&prog, &ext, CompileOptions::release())
        .expect("bin");
    assert!(
        out.asm_listing.contains("__aun_out_"),
        "bin mode must also emit `__aun_out_*` helpers under main() event loop:\n{}",
        out.asm_listing
    );

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.sp = 0xF000;
    cpu.write8(0xFFFF, 0x76);
    cpu.push16(0xFFFF);
    cpu.pc = out.code_origin;
    cpu.halted = false;
    while !cpu.halted {
        assert!(cpu.steps < 50_000, "Z80 timeout on #39");
        cpu.step(&mut hal);
    }
    // (10^0x13) + (20^0x29) + (30^0x37) = 25 + 61 + 41 = 127
    // phase 0: 127 + 7 = 134; phase 1: 127 + 9 = 136; phase 2: 127 + 11 = 138 => total 408
    assert_eq!(cpu.sp, 0xF000);
    assert_eq!(cpu.hl(), 408);
}

#[test]
fn z80_e2e_issue40_phi_inlining_and_small_array_u8_mul() {
    // 33-byte struct matching `[Ball; 3]` (`3 * 33 = 99 <= 255`):
    // 2 + 2 + 1 + 1 + 1 + 26 = 33 bytes
    let src = r#"
        struct Struct33 {
            x: i16,
            y: i16,
            vx: i8,
            vy: i8,
            active: u8,
            pad: [u8; 26],
        }

        static mut ITEMS: [Struct33; 3] = [
            Struct33 { x: -5i16, y: 10i16, vx: 2i8, vy: 0i8, active: 1u8, pad: [1u8; 26] },
            Struct33 { x: 40i16, y: 250i16, vx: 0i8, vy: 3i8, active: 1u8, pad: [2u8; 26] },
            Struct33 { x: 15i16, y: 20i16, vx: 4i8, vy: 5i8, active: 0u8, pad: [3u8; 26] },
        ];

        // Multi-caller hot helper with if/else + &&/|| branches (Phi nodes in SSA).
        fn clamp_u8(v: i16) -> u8 {
            if v < 0i16 {
                0u8
            } else if v > 200i16 {
                200u8
            } else {
                v as u8
            }
        }

        fn is_moving(b: &Struct33) -> bool {
            b.active != 0u8 && (b.vx > 1i8 || b.vy > 1i8)
        }

        pub fn cold_helper_probe(v: i16) -> u8 {
            clamp_u8(v)
        }

        pub fn cold_moving_probe(idx: u8) -> u8 {
            if is_moving(&ITEMS[idx]) { 1u8 } else { 0u8 }
        }

        fn step_one(bi: u8) -> u16 {
            let cx: u8 = clamp_u8(ITEMS[bi].x);
            let cy: u8 = clamp_u8(ITEMS[bi].y);
            let mut bonus: u16 = 0u16;
            if is_moving(&ITEMS[bi]) {
                bonus = 7u16;
            }
            let total: u16 = (cx as u16) +% (cy as u16) +% (ITEMS[bi].pad[3] as u16) +% bonus;
            total
        }

        pub fn main() -> u16 {
            let mut sum: u16 = 0u16;
            let mut i: u8 = 0u8;
            while i < 3u8 {
                sum = sum +% step_one(i);
                i = i +% 1u8;
            }
            sum
        }
    "#;

    let prog = aun_front::compile_str(0, src).expect("front");

    let (sdas_txt, _, _) =
        compile_z80_sdasz80("issue40", &prog, CompileOptions::release()).expect("sdasz80");
    assert!(
        !sdas_txt.contains("call __aun_mul_hl_33") && !sdas_txt.contains("call __aun_mul_a_33"),
        "release sdasz80 must not emit call __aun_mul_hl_33 / __aun_mul_a_33:\n{sdas_txt}"
    );
    assert!(
        !sdas_txt.contains("__aun_mul_hl_33:") && !sdas_txt.contains("__aun_mul_a_33:"),
        "release sdasz80 must not define unused __aun_mul_*_33 helper:\n{sdas_txt}"
    );

    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("release bin");
    assert!(
        !out.asm_listing.contains("call __aun_mul_hl_33")
            && !out.asm_listing.contains("call __aun_mul_a_33"),
        "release bin must not emit call __aun_mul_hl_33 / __aun_mul_a_33:\n{}",
        out.asm_listing
    );
    assert!(
        !out.asm_listing.contains("call step_one"),
        "single-caller hot loop helper step_one must be inlined:\n{}",
        out.asm_listing
    );
    // Extract main() body before next top-level label to confirm clamp_u8/is_moving inlined into hot loop.
    let main_pos = out
        .asm_listing
        .find("\nmain:\n")
        .expect("main label in listing");
    let main_tail = &out.asm_listing[main_pos + 1..];
    let main_end = main_tail
        .find("\ncold_")
        .unwrap_or(main_tail.len());
    let main_asm = &main_tail[..main_end];
    assert!(
        !main_asm.contains("call clamp_u8") && !main_asm.contains("call is_moving"),
        "hot Phi-bearing helpers clamp_u8 and is_moving must inline into main loop:\n{main_asm}"
    );

    // Run both Release and Debug binaries in Z80 emulator and verify exact checksum:
    // bi=0: clamp(-5)=0, clamp(10)=10, pad[3]=1, active=1 && vx=2>1 => bonus=7 => 18
    // bi=1: clamp(40)=40, clamp(250)=200, pad[3]=2, active=1 && vy=3>1 => bonus=7 => 249
    // bi=2: clamp(15)=15, clamp(20)=20, pad[3]=3, active=0 => bonus=0 => 38
    // total = 18 + 249 + 38 = 305
    for (mode_name, opts) in [
        ("release", CompileOptions::release()),
        ("debug", CompileOptions::debug()),
    ] {
        let bin_out = aun_z80::compile_z80_with_options(&prog, &[], opts).expect(mode_name);
        let mut cpu = Z80::new();
        let mut hal = MockHal::default();
        cpu.ram[bin_out.code_origin as usize..bin_out.code_origin as usize + bin_out.resident_bin.len()]
            .copy_from_slice(&bin_out.resident_bin);
        cpu.sp = 0xF000;
        cpu.write8(0xFFFF, 0x76);
        cpu.push16(0xFFFF);
        cpu.pc = bin_out.code_origin;
        cpu.halted = false;
        while !cpu.halted {
            assert!(cpu.steps < 50_000, "Z80 timeout on #40 ({mode_name})");
            cpu.step(&mut hal);
        }
        assert_eq!(cpu.sp, 0xF000, "SP mismatch ({mode_name})");
        assert_eq!(cpu.hl(), 305, "checksum mismatch ({mode_name})");
    }
}

#[test]
fn z80_e2e_issue41_slice_copy_loop_no_dead_len_and_reg_osr() {
    let src = r#"
        pub fn read_at(a: u16, s: &const [u8], idx: u16) -> u8 {
            s[idx] +% (a as u8)
        }

        pub fn put_str(col: u8, s: &const [u8]) -> u8 {
            let mut c: u8 = col;
            let mut i: u16 = 0u16;
            while i < s.len() && c < 44u8 {
                let ch: u8 = s[i];
                if ch == 0u8 {
                    return c;
                }
                unsafe { mem_write_u8(0xF100u16 +% (c as u16), ch) };
                c = c +% 1u8;
                i = i +% 1u16;
            }
            c
        }

        pub fn main() -> u16 {
            let r1: u8 = put_str(2u8, b"HELLO");
            let r2: u8 = put_str(10u8, b"AB\x00XYZ");
            let r3: u8 = put_str(40u8, b"0123456789");
            let r4: u8 = put_str(44u8, b"SKIP");
            let v1: u8 = read_at(1u16, b"WXYZ", 2u16);
            let v2: u8 = read_at(2u16, b"PQRS", 1u16);
            (r1 as u16) +% ((r2 as u16) << 4) +% (r3 as u16) +% (r4 as u16) +% (v1 as u16) +% (v2 as u16)
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front");
    let out =
        aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release()).expect("z80");
    let asm = &out.asm_listing;

    let fn_slice = |name: &str| -> &str {
        let needle = format!("{name}:\n");
        let start = if asm.starts_with(&needle) {
            0
        } else {
            asm.find(&format!("\n{needle}"))
                .map(|p| p + 1)
                .unwrap_or_else(|| panic!("missing function label `{name}:` in:\n{asm}"))
        };
        let rest = &asm[start + needle.len()..];
        let end = rest
            .lines()
            .scan(start + needle.len(), |off, line| {
                let cur = *off;
                *off += line.len() + 1;
                Some((cur, line))
            })
            .find(|(_, line)| {
                !line.is_empty()
                    && !line.starts_with(' ')
                    && !line.starts_with('.')
                    && !line.starts_with(';')
                    && !line.starts_with(&format!("{name}_"))
                    && line.ends_with(':')
            })
            .map(|(cur, _)| cur)
            .unwrap_or(asm.len());
        &asm[start..end]
    };

    let read_at_asm = fn_slice("read_at");
    assert!(
        !read_at_asm.contains("ld d, h")
            && !read_at_asm.contains("ld e, l")
            && !read_at_asm.contains("(ix+8)"),
        "read_at must not reload/copy dead slice .len in release mode:\n{read_at_asm}"
    );

    let put_str_asm = fn_slice("put_str");
    let loop_start = put_str_asm
        .find("ld a, (hl)")
        .unwrap_or_else(|| panic!("expected walking-pointer OSR `ld a, (hl)` in put_str:\n{put_str_asm}"));
    let loop_end = put_str_asm[loop_start..]
        .find("djnz")
        .map(|o| loop_start + o + 4)
        .unwrap_or_else(|| panic!("expected `djnz` countdown in put_str:\n{put_str_asm}"));
    let loop_body = &put_str_asm[loop_start..loop_end];
    assert!(
        loop_body.contains("or a")
            && loop_body.contains("ld (de), a")
            && loop_body.contains("inc hl")
            && loop_body.contains("inc e"),
        "expected tight walking-pointer loop in put_str:\n{loop_body}"
    );
    assert!(
        !loop_body.contains("__aun_ram")
            && !loop_body.contains("ex de, hl")
            && !loop_body.contains("add hl, de"),
        "hot copy loop body must not reload fat-ptr len or spill to __aun_ram:\n{loop_body}"
    );

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    // Sentinel values in VRAM around write ranges to catch overruns.
    for addr in 0xF100u16..=0xF135u16 {
        cpu.ram[addr as usize] = 0xAA;
    }
    cpu.sp = 0xF000;
    cpu.write8(0xFFFF, 0x76);
    cpu.push16(0xFFFF);
    cpu.pc = out.code_origin;
    cpu.halted = false;
    while !cpu.halted {
        assert!(cpu.steps < 50_000, "Z80 timeout on #41");
        cpu.step(&mut hal);
    }

    assert_eq!(cpu.sp, 0xF000);
    // r1 = 7, r2 = 12, r3 = 44, r4 = 44, v1 = b'Y' + 1 = 90, v2 = b'Q' + 2 = 83
    // -> 7 + (12 << 4) + 44 + 44 + 90 + 83 = 7 + 192 + 44 + 44 + 90 + 83 = 460
    assert_eq!(
        cpu.hl(),
        460,
        "mismatch: hl={}, vram_02={:?}, vram_0a={:?}, vram_28={:?}\nput_str:\n{put_str_asm}\nread_at:\n{read_at_asm}",
        cpu.hl(),
        &cpu.ram[0xF102..0xF108],
        &cpu.ram[0xF10A..0xF10E],
        &cpu.ram[0xF128..0xF12E],
    );
    assert_eq!(&cpu.ram[0xF102..0xF107], b"HELLO");
    assert_eq!(cpu.ram[0xF107], 0xAA);
    assert_eq!(&cpu.ram[0xF10A..0xF10C], b"AB");
    assert_eq!(cpu.ram[0xF10C], 0xAA);
    assert_eq!(&cpu.ram[0xF128..0xF12C], b"0123");
    assert_eq!(cpu.ram[0xF12C], 0xAA);
}

#[test]
fn z80_e2e_issue42_u8_rot_shifts_u16_bitpack_and_ldir_memset() {
    let src = r#"
        struct PackInput {
            f0: u8,
            f1: u8,
            f2: u8,
            f3: u8,
            f4: u8,
            f5: u8,
            f6: u8,
            f7: u8,
        }

        static mut INPUT: PackInput = PackInput {
            f0: 0u8,
            f1: 0u8,
            f2: 0u8,
            f3: 0u8,
            f4: 0u8,
            f5: 0u8,
            f6: 0u8,
            f7: 0u8,
        };
        static mut GUARD_PRE: u8 = 0xAAu8;
        static mut BUF44: [u8; 44] = [0u8; 44];
        static mut GUARD_POST: u8 = 0x55u8;
        static mut BUF8: [u8; 8] = [0u8; 8];
        static mut SHIFT_OUT: [u8; 9] = [0u8; 9];

        pub fn run_u8_shifts(u: u8, s: i8) {
            SHIFT_OUT[0] = u << 5;
            SHIFT_OUT[1] = u << 6;
            SHIFT_OUT[2] = u << 7;
            SHIFT_OUT[3] = u >> 5;
            SHIFT_OUT[4] = u >> 6;
            SHIFT_OUT[5] = u >> 7;
            SHIFT_OUT[6] = (s >> 5) as u8;
            SHIFT_OUT[7] = (s >> 6) as u8;
            SHIFT_OUT[8] = (s >> 7) as u8;
        }

        pub fn pack_u16_key(p: &PackInput) -> u16 {
            ((p.f0 as u16))
                | (((p.f1 & 0x07u8) as u16) << 2)
                | ((p.f2 as u16) << 5)
                | ((p.f3 as u16) << 6)
                | ((p.f4 as u16) << 7)
                | ((p.f5 as u16) << 8)
                | ((p.f6 as u16) << 12)
                | ((p.f7 as u16) << 15)
        }

        pub fn fill_buffers(v44: u8, v8: u8) {
            let mut i: u8 = 0u8;
            while i < 44u8 {
                BUF44[i] = v44;
                i = i +% 1u8;
            }
            let mut j: u8 = 0u8;
            while j < 8u8 {
                BUF8[j] = v8;
                j = j +% 1u8;
            }
        }

        pub fn main() -> u16 {
            // Test edge values for u8 << 5..7, u8 >> 5..7, and i8 >> 5..7
            let vals: [u8; 6] = [0x00u8, 0xFFu8, 0xA5u8, 0x81u8, 0x5Au8, 0x01u8];
            let mut idx: u8 = 0u8;
            while idx < 6u8 {
                let v = vals[idx];
                let sv = v as i8;
                run_u8_shifts(v, sv);
                if SHIFT_OUT[0] != (v << 5)
                    || SHIFT_OUT[1] != (v << 6)
                    || SHIFT_OUT[2] != (v << 7)
                    || SHIFT_OUT[3] != (v >> 5)
                    || SHIFT_OUT[4] != (v >> 6)
                    || SHIFT_OUT[5] != (v >> 7)
                    || SHIFT_OUT[6] != ((sv >> 5) as u8)
                    || SHIFT_OUT[7] != ((sv >> 6) as u8)
                    || SHIFT_OUT[8] != ((sv >> 7) as u8)
                {
                    return 0xEE00u16 +% (idx as u16);
                }
                idx = idx +% 1u8;
            }

            // Test 44-byte LDIR memset and 8-byte short memset without buffer overrun
            fill_buffers(0x3Cu8, 0x7Eu8);
            if GUARD_PRE != 0xAAu8 || GUARD_POST != 0x55u8 {
                return 0xEE10u16;
            }
            let mut k: u8 = 0u8;
            while k < 44u8 {
                if BUF44[k] != 0x3Cu8 {
                    return 0xEE20u16 +% (k as u16);
                }
                k = k +% 1u8;
            }
            let mut m: u8 = 0u8;
            while m < 8u8 {
                if BUF8[m] != 0x7Eu8 {
                    return 0xEE30u16 +% (m as u16);
                }
                m = m +% 1u8;
            }

            // Test bit-packed u16 key across edge inputs
            INPUT.f0 = 0x03u8;
            INPUT.f1 = 0x05u8; // (0x05 & 7) << 2 = 0x0014
            INPUT.f2 = 0x02u8; // << 5 = 0x0040
            INPUT.f3 = 0x03u8; // << 6 = 0x00C0
            INPUT.f4 = 0x05u8; // << 7 = 0x0280
            INPUT.f5 = 0x0Au8; // << 8 = 0x0A00
            INPUT.f6 = 0x06u8; // << 12 = 0x6000
            INPUT.f7 = 0x01u8; // << 15 = 0x8000
            // 0x0003 | 0x0014 | 0x0040 | 0x00C0 | 0x0280 | 0x0A00 | 0x6000 | 0x8000 = 0xEAD7
            let p1 = pack_u16_key(&INPUT);
            if p1 != 0xEAD7u16 {
                return p1;
            }

            INPUT.f0 = 0x00u8;
            INPUT.f1 = 0xFFu8; // &7 << 2 = 0x001C
            INPUT.f2 = 0xA5u8; // << 5 = 0x14A0
            INPUT.f3 = 0x81u8; // << 6 = 0x2040
            INPUT.f4 = 0xFFu8; // << 7 = 0x7F80
            INPUT.f5 = 0x01u8; // << 8 = 0x0100
            INPUT.f6 = 0x02u8; // << 12 = 0x2000
            INPUT.f7 = 0x00u8;
            // 0x001C | 0x14A0 | 0x2040 | 0x7F80 | 0x0100 | 0x2000 = 0x7FFC
            pack_u16_key(&INPUT)
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("compile_z80_with_options");

    let fn_asm = |label: &str| -> String {
        let mut inside = false;
        let mut lines = Vec::new();
        for line in out.asm_listing.lines() {
            let trimmed = line.trim();
            if trimmed == format!("{label}:") {
                inside = true;
            } else if inside && trimmed.ends_with(':') && !trimmed.starts_with(&format!("{label}_")) {
                break;
            }
            if inside {
                lines.push(line);
            }
        }
        lines.join("\n")
    };

    let sh_asm = fn_asm("run_u8_shifts");
    assert!(
        sh_asm.contains("rrca") && sh_asm.contains("rlca"),
        "run_u8_shifts must use rrca/rlca for u8 << 5..7 and >> 5..7:\n{sh_asm}"
    );
    assert!(
        sh_asm.contains("sra a"),
        "run_u8_shifts must preserve exact sra a for signed i8 >> 5..7:\n{sh_asm}"
    );

    let fill_asm = fn_asm("fill_buffers");
    assert!(
        fill_asm.contains("    ldir"),
        "fill_buffers must lower 44-byte memset to overlapping ldir:\n{fill_asm}"
    );
    assert!(
        fill_asm.contains("djnz fill_buffers_memset_"),
        "fill_buffers must preserve djnz for 8-byte short memset:\n{fill_asm}"
    );

    let pack_asm = fn_asm("pack_u16_key");
    let pack_body = pack_asm
        .split_once("pop ix")
        .map(|(_, rest)| rest)
        .unwrap_or(&pack_asm);
    assert!(
        !pack_body.contains("push hl") && !pack_body.contains("pop hl"),
        "pack_u16_key must not emit push hl / pop hl across bit-pack chain:\n{pack_asm}"
    );
    assert!(
        pack_body.contains("ex de, hl")
            && (pack_body.contains("or e") || pack_body.contains("or l"))
            && (pack_body.contains("or d") || pack_body.contains("or h"))
            && !pack_body.contains("__aun_ram"),
        "pack_u16_key should use DE/HL half-word ORs without __aun_ram:\n{pack_asm}"
    );

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.sp = 0xF000;
    cpu.write8(0xFFFF, 0x76);
    cpu.push16(0xFFFF);
    cpu.pc = out.code_origin;
    cpu.halted = false;
    while !cpu.halted {
        assert!(cpu.steps < 100_000, "Z80 timeout on #42");
        cpu.step(&mut hal);
    }
    assert_eq!(cpu.sp, 0xF000);
    assert_eq!(cpu.hl(), 0x7FFC);

    // Explicitly verify every shift result in SHIFT_OUT for the last iteration (v = 0x01, s = 1)
    let out_addr = out.globals.iter().find(|g| g.name == "SHIFT_OUT").unwrap().addr;
    assert_eq!(cpu.read8(out_addr), 0x01u8 << 5);
    assert_eq!(cpu.read8(out_addr + 1), 0x01u8 << 6);
    assert_eq!(cpu.read8(out_addr + 2), 0x01u8 << 7);
    assert_eq!(cpu.read8(out_addr + 3), 0x01u8 >> 5);
    assert_eq!(cpu.read8(out_addr + 4), 0x01u8 >> 6);
    assert_eq!(cpu.read8(out_addr + 5), 0x01u8 >> 7);

    // Explicitly verify all 44 bytes of BUF44 and the pre/post guard bytes in emulator RAM
    let guard_pre = out.globals.iter().find(|g| g.name == "GUARD_PRE").unwrap().addr;
    let buf44 = out.globals.iter().find(|g| g.name == "BUF44").unwrap().addr;
    let guard_post = out.globals.iter().find(|g| g.name == "GUARD_POST").unwrap().addr;
    assert_eq!(cpu.read8(guard_pre), 0xAA);
    for i in 0..44u16 {
        assert_eq!(cpu.read8(buf44 + i), 0x3C, "BUF44[{i}] mismatch");
    }
    assert_eq!(cpu.read8(guard_post), 0x55);
}

#[test]
fn z80_e2e_issue43_signed_cmp_fallthrough_high_byte_spills_and_scan() {
    let src = r#"
        struct Ball {
            pad0: u8,
            active: u8,
            x: i16,
            vx: i16,
            ticks: u8,
            last_idx: u8,
        }

        static mut BALLS: [Ball; 6] = [
            Ball { pad0: 0u8, active: 0u8, x: 0i16, vx: 0i16, ticks: 0u8, last_idx: 0u8 }; 6
        ];

        struct Node {
            f0: u16,
            f1: u16,
        }

        pub fn branch_masks(x: i16, y: i16) -> u16 {
            let mut m: u16 = 0u16;
            if x < y { m = m | 0x0001u16; }
            if x <= y { m = m | 0x0002u16; }
            if x > y { m = m | 0x0004u16; }
            if x >= y { m = m | 0x0008u16; }
            if x < 0x0400i16 { m = m | 0x0010u16; }
            if x >= 0x0400i16 { m = m | 0x0020u16; }
            if x <= 0x03FFi16 { m = m | 0x0040u16; }
            if x > 0x03FFi16 { m = m | 0x0080u16; }
            if x < -1024i16 { m = m | 0x0100u16; }
            if x >= -1024i16 { m = m | 0x0200u16; }
            if x <= -1025i16 { m = m | 0x0400u16; }
            if x > -1025i16 { m = m | 0x0800u16; }
            if x <= 0x0400i16 { m = m | 0x1000u16; }
            if x > 0x0400i16 { m = m | 0x2000u16; }
            if x < 0i16 { m = m | 0x4000u16; }
            if x >= -1i16 { m = m | 0x8000u16; }
            m
        }

        pub fn bool_masks(x: i16, y: i16) -> u16 {
            let c0: bool = x < y;
            let c1: bool = x <= y;
            let c2: bool = x > y;
            let c3: bool = x >= y;
            let c4: bool = x < 0x0400i16;
            let c5: bool = x >= 0x0400i16;
            let c6: bool = x <= 0x03FFi16;
            let c7: bool = x > 0x03FFi16;
            let c8: bool = x < -1024i16;
            let c9: bool = x >= -1024i16;
            let c10: bool = x <= -1025i16;
            let c11: bool = x > -1025i16;
            let c12: bool = x <= 0x0400i16;
            let c13: bool = x > 0x0400i16;
            let c14: bool = x < 0i16;
            let c15: bool = x >= -1i16;
            (c0 as u16)
                | ((c1 as u16) << 1)
                | ((c2 as u16) << 2)
                | ((c3 as u16) << 3)
                | ((c4 as u16) << 4)
                | ((c5 as u16) << 5)
                | ((c6 as u16) << 6)
                | ((c7 as u16) << 7)
                | ((c8 as u16) << 8)
                | ((c9 as u16) << 9)
                | ((c10 as u16) << 10)
                | ((c11 as u16) << 11)
                | ((c12 as u16) << 12)
                | ((c13 as u16) << 13)
                | ((c14 as u16) << 14)
                | ((c15 as u16) << 15)
        }

        pub fn ref_masks(n: &mut Node, delta: i16) -> u16 {
            let v: u16 = n.f0 +% n.f1;
            let s1: u16 = n.f0 >> 1;
            n.f1 = v +% (delta as u16);
            s1 +% n.f1
        }

        pub fn step_balls() {
            for k in 0u8..6u8 {
                let ki: u16 = k as u16;
                if BALLS[ki].active != 0u8 {
                    let next_x: i16 = BALLS[ki].x +% BALLS[ki].vx;
                    if next_x < -1024i16 || next_x >= 0x0400i16 {
                        BALLS[ki].vx = 0i16 -% BALLS[ki].vx;
                    } else {
                        BALLS[ki].x = next_x;
                    }
                    BALLS[ki].ticks = BALLS[ki].ticks +% 1u8;
                    BALLS[ki].last_idx = k;
                }
            }
        }

        pub fn verify_signed_cmps() -> u16 {
            let xs: [i16; 10] = [
                (-32767i16 -% 1i16), -1025i16, -1024i16, -1023i16, -1i16,
                0i16, 1023i16, 1024i16, 1025i16, 32767i16,
            ];
            let ys: [i16; 7] = [
                (-32767i16 -% 1i16), -30000i16, -1024i16, -1i16, 0i16, 1024i16, 32767i16,
            ];
            let mut errs: u16 = 0u16;
            for i in 0u8..10u8 {
                let x: i16 = xs[i as u16];
                for j in 0u8..7u8 {
                    let y: i16 = ys[j as u16];
                    let bm: u16 = branch_masks(x, y);
                    let lm: u16 = bool_masks(x, y);
                    if bm != lm {
                        errs = errs +% 1u16;
                    }
                    // Verify exact partitioning invariants:
                    if ((bm & 0x0010u16) ^ ((bm & 0x0020u16) >> 1)) != 0x0010u16 { errs = errs +% 1u16; }
                    if ((bm & 0x0040u16) ^ ((bm & 0x0080u16) >> 1)) != 0x0040u16 { errs = errs +% 1u16; }
                    if ((bm & 0x0100u16) ^ ((bm & 0x0200u16) >> 1)) != 0x0100u16 { errs = errs +% 1u16; }
                    if ((bm & 0x0400u16) ^ ((bm & 0x0800u16) >> 1)) != 0x0400u16 { errs = errs +% 1u16; }
                    if ((bm & 0x1000u16) ^ ((bm & 0x2000u16) >> 1)) != 0x1000u16 { errs = errs +% 1u16; }
                    // Verify 0x0400 <= vs < consistency (< 1024 == <= 1023, and 1025 fails <= 0x0400)
                    if (bm & 0x0010u16) != ((bm & 0x0040u16) >> 2) { errs = errs +% 1u16; }
                    if (bm & 0x0100u16) != ((bm & 0x0400u16) >> 2) { errs = errs +% 1u16; }
                }
            }
            // Also spot-check exact bitmasks on edge inputs via runtime reference
            if branch_masks(1024i16, (-32767i16 -% 1i16)) != 0x9AACu16 { errs = errs +% 100u16; }
            if branch_masks(1025i16, 1025i16) != 0xAAAAu16 { errs = errs +% 1000u16; }
            if branch_masks(1023i16, 1024i16) != 0x9A53u16 { errs = errs +% 10000u16; }
            errs
        }

        pub fn main() -> u16 {
            let cmp_errs: u16 = verify_signed_cmps();
            if cmp_errs != 0u16 {
                return cmp_errs;
            }
            // Specific boundary sanity check for overflow + aligned constants:
            if !(branch_masks((-32767i16 -% 1i16), 30000i16) == 0x5553u16) {
                return 0xEE01u16;
            }
            if !(branch_masks(32767i16, -30000i16) == 0xAAACu16) {
                return 0xEE02u16;
            }
            if !(branch_masks(-1025i16, -1024i16) == 0x5553u16) {
                return 0xEE03u16;
            }
            if !(branch_masks(-1024i16, -1024i16) == 0x5A5Au16) {
                return 0xEE04u16;
            }

            let mut nd: Node = Node { f0: 20u16, f1: 7u16 };
            let r_sum: u16 = ref_masks(&mut nd, -3i16);
            // s1 = 10, n.f1 = 27 - 3 = 24, r_sum = 34
            if r_sum != 34u16 || nd.f1 != 24u16 {
                return 0xEE05u16;
            }

            // Initialize active balls at index 0, 2, 5; indices 1, 3, 4 remain inactive.
            BALLS[0].active = 1u8;
            BALLS[0].x = 1020i16;
            BALLS[0].vx = 5i16;   // bounces at >= 0x0400 (1025 >= 1024)
            BALLS[2].active = 1u8;
            BALLS[2].x = -1020i16;
            BALLS[2].vx = -4i16;  // hits -1024 (>= -1024): moves to -1024
            BALLS[5].active = 1u8;
            BALLS[5].x = -1024i16;
            BALLS[5].vx = -1i16;  // bounces at < -1024 (-1025 < -1024)

            step_balls();

            if BALLS[0].vx != -5i16 || BALLS[0].x != 1020i16 || BALLS[0].ticks != 1u8 || BALLS[0].last_idx != 0u8 {
                return 0xEE06u16;
            }
            if BALLS[1].ticks != 0u8 || BALLS[3].ticks != 0u8 || BALLS[4].ticks != 0u8 {
                return 0xEE07u16;
            }
            if BALLS[2].x != -1024i16 || BALLS[2].vx != -4i16 || BALLS[2].ticks != 1u8 || BALLS[2].last_idx != 2u8 {
                return 0xEE08u16;
            }
            if BALLS[5].vx != 1i16 || BALLS[5].x != -1024i16 || BALLS[5].ticks != 1u8 || BALLS[5].last_idx != 5u8 {
                return 0xEE09u16;
            }
            0x4343u16
        }
    "#;

    let prog = aun_front::compile_str(0, src).expect("front");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("compile_z80");

    assert!(
        out.asm_listing.contains("_cmp_ovf_") || out.asm_listing.contains("__aun_cmp_s16"),
        "expected out-of-line _cmp_ovf_ stubs or cold __aun_cmp_s16 helper in listing:\n{}",
        out.asm_listing
    );
    assert!(
        out.asm_listing.contains("ld a, (hl)") && out.asm_listing.contains("djnz "),
        "expected HL + djnz scan loop lowering for step_balls:\n{}",
        out.asm_listing
    );

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.sp = 0xF000;
    cpu.write8(0xFFFF, 0x76);
    cpu.push16(0xFFFF);
    cpu.pc = out.code_origin;
    cpu.halted = false;
    while !cpu.halted {
        assert!(cpu.steps < 500_000, "Z80 timeout on #43");
        cpu.step(&mut hal);
    }
    assert_eq!(cpu.sp, 0xF000);
    assert_eq!(
        cpu.hl(),
        0x4343,
        "unexpected result 0x{:04X} (err code or checksum mismatch)",
        cpu.hl()
    );
}

#[test]
fn z80_e2e_issue47_aggregate_by_value_returns() {
    let src = r#"
        struct S1 { a: u8 }
        struct S2 { a: u8, b: u8 }
        struct S3 { a: u8, b: u16 }
        struct S4 { a: u16, b: u16 }
        struct DiskOp {
            drv: u8,
            flags: u8,
            lba: u16,
            count: u16,
        }

        machine Loader {
            seq: u8,
            state Idle;
            state Ready { bias: u16 };
            initial Idle;
            transitions {
                Idle -> Ready;
            }

            on Idle {
                fn next_op(&mut self, lba: u16) -> DiskOp {
                    self.seq = self.seq +% 1u8;
                    DiskOp { drv: 0u8, flags: self.seq, lba: lba, count: 3u16 }
                }
            }
            on Ready {
                fn next_op(&mut self, lba: u16) -> DiskOp {
                    self.seq = self.seq +% 2u8;
                    DiskOp { drv: 1u8, flags: self.seq, lba: lba +% self.bias, count: 5u16 }
                }
            }
        }

        pub fn make_s1(v: u8) -> S1 { S1 { a: v } }
        pub fn make_s2(a: u8, b: u8) -> S2 { S2 { a: a, b: b } }
        pub fn make_s3(a: u8, b: u16) -> S3 { S3 { a: a, b: b } }
        pub fn make_s4(a: u16, b: u16) -> S4 { S4 { a: a, b: b } }

        pub fn make_op(drv: u8, lba: u16) -> DiskOp {
            if drv == 0u8 {
                return DiskOp { drv: 0u8, flags: 0x11u8, lba: lba, count: 1u16 };
            }
            DiskOp { drv: drv, flags: 0x22u8, lba: lba +% 10u16, count: 4u16 }
        }

        fn chain_op(drv: u8, lba: u16) -> DiskOp {
            return make_op(drv, lba);
        }

        pub fn make_op_cond(flag: bool) -> DiskOp {
            if flag {
                make_op(0u8, 0x0100u16)
            } else {
                make_op(2u8, 0x0200u16)
            }
        }

        pub fn make_arr3(x: u8) -> [u8; 3] {
            [x, x +% 1u8, x +% 2u8]
        }

        pub fn make_arr5(x: u8) -> [u8; 5] {
            [x, x +% 1u8, x +% 2u8, x +% 3u8, x +% 4u8]
        }

        pub fn main() -> u16 {
            let s1: S1 = make_s1(0x5Au8);
            if s1.a != 0x5Au8 { return 0xEE01u16; }

            let s2: S2 = make_s2(0x12u8, 0x34u8);
            if s2.a != 0x12u8 || s2.b != 0x34u8 { return 0xEE02u16; }

            let s3: S3 = make_s3(0x77u8, 0xCAFEu16);
            if s3.a != 0x77u8 || s3.b != 0xCAFEu16 { return 0xEE03u16; }

            let s4: S4 = make_s4(0x1122u16, 0x3344u16);
            if s4.a != 0x1122u16 || s4.b != 0x3344u16 { return 0xEE04u16; }

            let op0: DiskOp = make_op(0u8, 0x1234u16);
            if op0.drv != 0u8 || op0.flags != 0x11u8 || op0.lba != 0x1234u16 || op0.count != 1u16 {
                return 0xEE05u16;
            }

            let op1: DiskOp = chain_op(3u8, 0x0100u16);
            if op1.drv != 3u8 || op1.flags != 0x22u8 || op1.lba != 0x010Au16 || op1.count != 4u16 {
                return 0xEE06u16;
            }

            let opc: DiskOp = make_op_cond(false);
            if opc.drv != 2u8 || opc.lba != 0x020Au16 || opc.count != 4u16 {
                return 0xEE07u16;
            }

            if make_op(1u8, 50u16).lba != 60u16 {
                return 0xEE08u16;
            }

            let a3: [u8; 3] = make_arr3(10u8);
            let a5: [u8; 5] = make_arr5(20u8);
            if a3[0] != 10u8 || a3[2] != 12u8 || a5[0] != 20u8 || a5[4] != 24u8 {
                return 0xEE09u16;
            }

            let mut ldr: Loader = Loader::new();
            let m0: DiskOp = ldr.next_op(0x2000u16);
            if m0.drv != 0u8 || m0.flags != 1u8 || m0.lba != 0x2000u16 || m0.count != 3u16 {
                return 0xEE0Au16;
            }
            ldr.goto(Ready { bias: 0x0040u16 });
            let m1: DiskOp = ldr.next_op(0x2000u16);
            if m1.drv != 1u8 || m1.flags != 3u8 || m1.lba != 0x2040u16 || m1.count != 5u16 {
                return 0xEE0Bu16;
            }
            0x4747u16
        }
    "#;

    let prog = aun_front::compile_str(0, src).expect("front");
    aun_ir::verify::verify_program(&prog).expect("verify");

    for opts in [CompileOptions::debug(), CompileOptions::release()] {
        let out = aun_z80::compile_z80_with_options(&prog, &[], opts.clone())
            .expect("compile_z80");
        let mut cpu = Z80::new();
        let mut hal = MockHal::default();
        cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
            .copy_from_slice(&out.resident_bin);
        cpu.sp = 0xF000;
        cpu.write8(0xFFFF, 0x76);
        cpu.push16(0xFFFF);
        cpu.pc = out.code_origin;
        cpu.halted = false;
        while !cpu.halted {
            assert!(cpu.steps < 500_000, "Z80 timeout on #47");
            cpu.step(&mut hal);
        }
        assert_eq!(cpu.sp, 0xF000);
        assert_eq!(
            cpu.hl(),
            0x4747,
            "unexpected result 0x{:04X} (err code mismatch)",
            cpu.hl()
        );

        let (sdas, _, _) = compile_z80_sdasz80("issue47", &prog, opts)
            .expect("compile_z80_sdasz80");
        assert!(sdas.contains("_make_op::"), "missing _make_op:: in sdasz80:\n{sdas}");
        assert!(sdas.contains("_make_s4::"), "missing _make_s4:: in sdasz80:\n{sdas}");
    }
}

#[test]
fn z80_e2e_issue48_countdown_early_exit_iv_rewrite() {
    let src = r#"
        struct Slot { active: u8, val: u8 }
        static mut SLOTS3: [Slot; 3] = [Slot { active: 0u8, val: 0u8 }; 3];
        static mut GUARD3: [u8; 4] = [0xA5u8; 4];
        static mut FOUND: u8 = 0xFFu8;

        static mut SLOTS6: [Slot; 6] = [Slot { active: 0u8, val: 0u8 }; 6];
        static mut CAPS: [u8; 4] = [0u8; 4];
        static mut CAPS_OUT: [u8; 4] = [0u8; 4];
        static mut CAPS_GUARD: [u8; 4] = [0x5Au8; 4];

        pub fn find_return(v: u8) {
            for i in 0u8..3u8 {
                let ii: u16 = i as u16;
                if SLOTS3[ii].active == 0u8 {
                    SLOTS3[ii].active = 1u8;
                    SLOTS3[ii].val = v;
                    FOUND = i;
                    return;
                }
            }
        }

        pub fn find_break() -> u8 {
            let mut found: u8 = 0xFFu8;
            for i in 0u8..6u8 {
                let ii: u16 = i as u16;
                if SLOTS6[ii].active == 0u8 {
                    found = i;
                    break;
                }
            }
            found
        }

        pub fn collect_capsule() {
            for i in 0u8..4u8 {
                let ii: u16 = i as u16;
                if CAPS[ii] == 0u8 {
                    CAPS[ii] = 1u8;
                    CAPS_OUT[ii] = i +% 10u8;
                    break;
                }
            }
        }

        pub fn find_u16_return(n: u16, want: u16) -> u16 {
            for i in 0u16..n {
                if i == want {
                    return i;
                }
            }
            0xFFFFu16
        }

        pub fn find_u16_break(n: u16, want: u16) -> u16 {
            let mut out: u16 = 0xFFFFu16;
            for i in 0u16..n {
                if i == want {
                    out = i +% 100u16;
                    break;
                }
            }
            out
        }

        pub fn reuse_iv_after_break(stop: u8) -> u8 {
            let mut i: u8 = 0u8;
            while i < 3u8 {
                if i == stop {
                    break;
                }
                i = i +% 1u8;
            }
            while i < 5u8 {
                i = i +% 1u8;
            }
            i
        }

        pub fn main() -> u16 {
            // 1. Sequential find_return: fills slots 0, 1, 2 in order without touching GUARD3.
            find_return(0x11u8);
            if FOUND != 0u8 || SLOTS3[0].active != 1u8 || SLOTS3[0].val != 0x11u8 || SLOTS3[1].active != 0u8 {
                return 0xEE01u16;
            }
            find_return(0x22u8);
            if FOUND != 1u8 || SLOTS3[1].active != 1u8 || SLOTS3[1].val != 0x22u8 || SLOTS3[2].active != 0u8 {
                return 0xEE02u16;
            }
            find_return(0x33u8);
            if FOUND != 2u8 || SLOTS3[2].active != 1u8 || SLOTS3[2].val != 0x33u8 {
                return 0xEE03u16;
            }
            FOUND = 0xFFu8;
            find_return(0x44u8);
            if FOUND != 0xFFu8 || GUARD3[0] != 0xA5u8 || GUARD3[3] != 0xA5u8 {
                return 0xEE04u16;
            }

            // 2. find_break: returns first free index 0..5 or 0xFF.
            if find_break() != 0u8 { return 0xEE05u16; }
            SLOTS6[0].active = 1u8;
            SLOTS6[1].active = 1u8;
            if find_break() != 2u8 { return 0xEE06u16; }
            SLOTS6[2].active = 1u8;
            SLOTS6[3].active = 1u8;
            SLOTS6[4].active = 1u8;
            if find_break() != 5u8 { return 0xEE07u16; }
            SLOTS6[5].active = 1u8;
            if find_break() != 0xFFu8 { return 0xEE08u16; }

            // 3. collect_capsule: writes ascending index into CAPS_OUT[ii] inside break arm.
            collect_capsule();
            collect_capsule();
            if CAPS_OUT[0] != 10u8 || CAPS_OUT[1] != 11u8 || CAPS_OUT[2] != 0u8 || CAPS_GUARD[0] != 0x5Au8 {
                return 0xEE09u16;
            }

            // 4. u16 early return/break & post-loop i reuse.
            if find_u16_return(5u16, 1u16) != 1u16 || find_u16_return(5u16, 9u16) != 0xFFFFu16 {
                return 0xEE0Au16;
            }
            if find_u16_break(6u16, 2u16) != 102u16 || find_u16_break(6u16, 8u16) != 0xFFFFu16 {
                return 0xEE0Bu16;
            }
            if reuse_iv_after_break(1u8) != 5u8 || reuse_iv_after_break(9u8) != 5u8 {
                return 0xEE0Cu16;
            }
            0x4848u16
        }
    "#;

    let prog = aun_front::compile_str(0, src).expect("front");
    aun_ir::verify::verify_program(&prog).expect("verify");

    for (is_release, opts) in [(false, CompileOptions::debug()), (true, CompileOptions::release())] {
        let out = aun_z80::compile_z80_with_options(&prog, &[], opts).expect("compile_z80");
        if is_release {
            assert!(
                out.asm_listing.contains("djnz "),
                "expected scan loops with early exit to still use djnz in release:\n{}",
                out.asm_listing
            );
        }
        let mut cpu = Z80::new();
        let mut hal = MockHal::default();
        cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
            .copy_from_slice(&out.resident_bin);
        cpu.sp = 0xF000;
        cpu.write8(0xFFFF, 0x76);
        cpu.push16(0xFFFF);
        cpu.pc = out.code_origin;
        cpu.halted = false;
        while !cpu.halted {
            assert!(cpu.steps < 500_000, "Z80 timeout on #48");
            cpu.step(&mut hal);
        }
        assert_eq!(cpu.sp, 0xF000);
        assert_eq!(
            cpu.hl(),
            0x4848,
            "unexpected result 0x{:04X} (is_release={is_release})",
            cpu.hl()
        );
    }
}

#[test]
fn z80_e2e_sat16_and_fixed_cast_and_entity_pool() {
    let ep_src = include_str!("../../../bench/suite/entity_pool.aun");
    let driver = r#"
        pub fn sat_u16_add(a: u16, b: u16) -> u16 { a +| b }
        pub fn sat_u16_sub(a: u16, b: u16) -> u16 { a -| b }
        pub fn sat_i16_add(a: i16, b: i16) -> i16 { a +| b }
        pub fn sat_i16_sub(a: i16, b: i16) -> i16 { a -| b }
        pub fn sat_zero_sub(b: i16) -> i16 { 0i16 -| b }
        pub fn sat_small_const(a: i16) -> i16 { a +| 1i16 }

        pub fn fx_mul_half(x: q8_8) -> q8_8 { x *% 0.50q8_8 }
        pub fn fx_mul_qtr(x: q8_8) -> q8_8 { x *% 0.25q8_8 }
        pub fn fx_mul_rt(a: q8_8, b: q8_8) -> q8_8 { a *% b }
        pub fn fx_mul_q10_6(a: q10_6, b: q10_6) -> q10_6 { a *% b }
        pub fn fx_div_q8_8(a: q8_8, b: q8_8) -> q8_8 { a / b }
        pub fn fx_div_q10_6(a: q10_6, b: q10_6) -> q10_6 { a / b }
        pub fn fx_mul_u4_4(a: fixed<u8, 4>, b: fixed<u8, 4>) -> fixed<u8, 4> { a *% b }
        pub fn fx_div_u4_4(a: fixed<u8, 4>, b: fixed<u8, 4>) -> fixed<u8, 4> { a / b }

        pub fn main() -> u16 {
            // 16-bit saturating unsigned +| / -|
            if sat_u16_add(60000u16, 10000u16) != 0xFFFFu16 { return 0xE001u16; }
            if sat_u16_add(100u16, 200u16) != 300u16 { return 0xE002u16; }
            if sat_u16_sub(10u16, 50u16) != 0u16 { return 0xE003u16; }
            if sat_u16_sub(500u16, 123u16) != 377u16 { return 0xE004u16; }

            // 16-bit saturating signed +| / -| (including 0 -| i16::MIN and small const)
            let i16_min: i16 = -32767i16 -% 1i16;
            if sat_i16_add(30000i16, 5000i16) != 32767i16 { return 0xE005u16; }
            if sat_i16_add(-30000i16, -5000i16) != i16_min { return 0xE006u16; }
            if sat_i16_add(1200i16, -500i16) != 700i16 { return 0xE007u16; }
            if sat_i16_sub(30000i16, -5000i16) != 32767i16 { return 0xE008u16; }
            if sat_i16_sub(-30000i16, 5000i16) != i16_min { return 0xE009u16; }
            if sat_zero_sub(i16_min) != 32767i16 { return 0xE00Au16; }
            if sat_small_const(32767i16) != 32767i16 { return 0xE00Bu16; }

            // Fixed-point Cast scaling checks
            let q_u: q8_8 = 5u8 as q8_8;
            let q_i: q10_6 = (-3i8) as q10_6;
            let q_w: q8_8 = q_i as q8_8;
            let q_n: q10_6 = q_u as q10_6;
            let q_int: i16 = (-2.25q8_8) as i16;
            let q_i8: i8 = (-2.25q8_8) as i8;
            if q_u.raw() != 0x0500i16 || q_i.raw() != -192i16 { return 0xE00Cu16; }
            if q_w.raw() != -0x0300i16 || q_n.raw() != 320i16 { return 0xE00Du16; }
            if q_int != -3i16 || q_i8 != -3i8 { return 0xE00Eu16; }

            // Fixed-point Mul & Div scaling checks (pow2 const, runtime signed/unsigned, 8/16-bit)
            if fx_mul_half(-3.00q8_8) != -1.50q8_8 { return 0xE013u16; }
            if fx_mul_qtr(12.00q8_8) != 3.00q8_8 { return 0xE014u16; }
            if fx_mul_rt(1.50q8_8, -2.25q8_8) != -3.375q8_8 { return 0xE015u16; }
            if fx_mul_q10_6(-4.50q10_6, 3.00q10_6) != -13.50q10_6 { return 0xE016u16; }
            if fx_div_q8_8(3.00q8_8, 1.50q8_8) != 2.00q8_8 { return 0xE017u16; }
            if fx_div_q8_8(-3.00q8_8, 2.00q8_8) != -1.50q8_8 { return 0xE018u16; }
            if fx_div_q10_6(-9.00q10_6, -1.50q10_6) != 6.00q10_6 { return 0xE019u16; }
            let u4_25: fixed<u8, 4> = 2.5;
            let u4_15: fixed<u8, 4> = 1.5;
            let u4_30: fixed<u8, 4> = 3.0;
            if fx_mul_u4_4(u4_25, u4_15).raw() != 0x3Cu8 { return 0xE01Au16; }
            if fx_div_u4_4(u4_30, u4_15).raw() != 0x20u8 { return 0xE01Bu16; }

            // Execute entity_pool.aun simulation directly on Z80
            entity_pool_reset();
            if entity_pool_spawn(0u8, 20u8, 100u8, 4u8) != 1u8 || LIVE_MASK != 1u8 {
                return 0xE00Fu16;
            }
            let y1: u16 = entity_pool_step_all(0i8);
            if y1 != 100u16 { return 0xE010u16; }
            let y2: u16 = entity_pool_step_all(0i8);
            if y2 != 98u16 { return 0xE011u16; }
            for _t in 0u8..5u8 {
                let _y: u16 = entity_pool_step_all(0i8);
            }
            if LIVE_MASK != 0u8 { return 0xE012u16; }
            0x5A5Au16
        }
    "#;
    let combined = format!("{ep_src}\n{driver}");
    let prog = aun_front::compile_str(0, &combined).expect("front");
    aun_ir::verify::verify_program(&prog).expect("verify");

    for (is_release, opts) in [(false, CompileOptions::debug()), (true, CompileOptions::release())] {
        let out = aun_z80::compile_z80_with_options(&prog, &[], opts).expect("compile_z80");
        if is_release {
            let active_sec = out
                .asm_listing
                .split("Actor__Active__step:")
                .nth(1)
                .and_then(|s| s.split("entity_pool_reset:").next())
                .expect("Actor__Active__step in listing");
            assert!(
                active_sec.contains("(ix + "),
                "expected IX self-promotion in Actor__Active__step:\n{active_sec}"
            );
            assert!(
                out.asm_listing.contains("ld bc, 0x0100"),
                "expected 1-byte bitmap PoolAlloc specialization in release asm"
            );
        }
        let mut cpu = Z80::new();
        let mut hal = MockHal::default();
        cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
            .copy_from_slice(&out.resident_bin);
        cpu.sp = 0xF000;
        cpu.write8(0xFFFF, 0x76);
        cpu.push16(0xFFFF);
        cpu.pc = out.code_origin;
        cpu.halted = false;
        while !cpu.halted {
            assert!(cpu.steps < 500_000, "Z80 timeout on sat16/fixed/entity_pool");
            cpu.step(&mut hal);
        }
        assert_eq!(cpu.sp, 0xF000);
        assert_eq!(
            cpu.hl(),
            0x5A5A,
            "unexpected result 0x{:04X} (is_release={is_release})",
            cpu.hl()
        );
    }
}

#[test]
fn z80_e2e_issue49_selective_hot_inlining_and_post_inline_static_ix() {
    let src = r#"
        struct Ball {
            x: i16,
            y: i16,
            vx: i16,
            vy: i16,
            px: u8,
            py: u8,
            active: u8,
            in_shooter: u8,
            pad: [u8; 21],
        }

        static mut BALLS: [Ball; 3] = [
            Ball { x: 0i16, y: 0i16, vx: 0i16, vy: 0i16, px: 0u8, py: 0u8, active: 0u8, in_shooter: 0u8, pad: [0u8; 21] },
            Ball { x: 0i16, y: 0i16, vx: 0i16, vy: 0i16, px: 0u8, py: 0u8, active: 0u8, in_shooter: 0u8, pad: [0u8; 21] },
            Ball { x: 0i16, y: 0i16, vx: 0i16, vy: 0i16, px: 0u8, py: 0u8, active: 0u8, in_shooter: 0u8, pad: [0u8; 21] },
        ];
        static mut BOUNCES: u16 = 0u16;
        static mut SCORE: u16 = 0u16;

        // 9 total call sites: 5 cold (physics_init_game + physics_spawn_ball) + 4 hot
        fn sync_ball_px(bi: u8) {
            let b: &mut Ball = &mut BALLS[bi as u16];
            let mut sx: i16 = b.x >> 4i16;
            if sx < 0i16 { sx = 0i16; }
            if sx > 255i16 { sx = 255i16; }
            let mut sy: i16 = b.y >> 4i16;
            if sy < 0i16 { sy = 0i16; }
            if sy > 255i16 { sy = 255i16; }
            b.px = sx as u8;
            b.py = sy as u8;
        }

        // 2 hot call sites (> 40 IR insts)
        fn guard_right_divider(bi: u8) {
            let b: &mut Ball = &mut BALLS[bi as u16];
            if b.in_shooter == 0u8 && b.y > 400i16 && b.x > 1600i16 {
                b.x = 1600i16;
                if b.vx > 0i16 {
                    b.vx = -b.vx;
                    BOUNCES = BOUNCES +% 1u16;
                }
                if b.vy > 200i16 {
                    b.vy = b.vy -% 16i16;
                }
            }
        }

        // 1 hot call site (> 96 IR insts)
        fn clamp_ball_speed(bi: u8) {
            let b: &mut Ball = &mut BALLS[bi as u16];
            if b.vx > 96i16 { b.vx = 96i16; } else if b.vx < -96i16 { b.vx = -96i16; }
            if b.vy > 96i16 { b.vy = 96i16; } else if b.vy < -96i16 { b.vy = -96i16; }
            let ax: i16 = if b.vx < 0i16 { -b.vx } else { b.vx };
            let ay: i16 = if b.vy < 0i16 { -b.vy } else { b.vy };
            if ax +% ay > 150i16 {
                b.vx = b.vx -% (b.vx >> 2i16);
                b.vy = b.vy -% (b.vy >> 2i16);
            }
            if b.x < 16i16 {
                b.x = 16i16;
                if b.vx < 0i16 { b.vx = -b.vx; }
            }
            if b.y < 16i16 {
                b.y = 16i16;
                if b.vy < 0i16 { b.vy = -b.vy; }
            }
        }

        // > 200 IR insts across shooter + playfield paths, calling guard_right_divider, clamp_ball_speed, sync_ball_px
        fn step_ball_substep(bi: u8) {
            if BALLS[bi as u16].active == 0u8 {
                return;
            }
            if BALLS[bi as u16].in_shooter != 0u8 {
                let b: &mut Ball = &mut BALLS[bi as u16];
                b.vy = b.vy +% 4i16;
                b.x = b.x +% b.vx;
                b.y = b.y +% b.vy;
                if b.y < 200i16 {
                    b.in_shooter = 0u8;
                    b.vx = -48i16;
                    SCORE = SCORE +% 10u16;
                }
                if b.x > 1800i16 {
                    b.x = 1800i16;
                    b.vx = -b.vx;
                }
                if b.y > 1800i16 {
                    b.y = 1800i16;
                    b.vy = -b.vy;
                }
                sync_ball_px(bi);
            } else {
                let b: &mut Ball = &mut BALLS[bi as u16];
                b.vy = b.vy +% 6i16;
                b.x = b.x +% b.vx;
                b.y = b.y +% b.vy;
                if b.y > 1900i16 {
                    b.y = 1900i16;
                    b.vy = -b.vy;
                    BOUNCES = BOUNCES +% 1u16;
                }
                if b.x < 32i16 {
                    b.x = 32i16;
                    if b.vx < 0i16 { b.vx = -b.vx; }
                    SCORE = SCORE +% 5u16;
                }
                guard_right_divider(bi);
                clamp_ball_speed(bi);
                sync_ball_px(bi);
            }
        }

        fn collide_walls(bi: u8) {
            if BALLS[bi as u16].active == 0u8 {
                return;
            }
            guard_right_divider(bi);
            if BALLS[bi as u16].y > 1600i16 {
                BALLS[bi as u16].y = 1600i16;
                BALLS[bi as u16].vy = -BALLS[bi as u16].vy;
                SCORE = SCORE +% 2u16;
            }
            sync_ball_px(bi);
        }

        fn collide_flipper_one(bi: u8, fy: i16) {
            let b: &mut Ball = &mut BALLS[bi as u16];
            if b.active != 0u8 && b.y > fy && b.y < fy +% 48i16 {
                b.vy = -64i16;
                SCORE = SCORE +% 25u16;
                sync_ball_px(bi);
            }
        }

        pub fn physics_init_game() {
            BALLS[0].x = 1700i16; BALLS[0].y = 500i16; BALLS[0].vx = 60i16; BALLS[0].vy = 20i16; BALLS[0].active = 1u8; BALLS[0].in_shooter = 0u8;
            BALLS[1].x = 1750i16; BALLS[1].y = 220i16; BALLS[1].vx = 10i16; BALLS[1].vy = -30i16; BALLS[1].active = 1u8; BALLS[1].in_shooter = 1u8;
            BALLS[2].x = 100i16; BALLS[2].y = 100i16; BALLS[2].vx = 0i16; BALLS[2].vy = 0i16; BALLS[2].active = 0u8; BALLS[2].in_shooter = 0u8;
            sync_ball_px(0u8);
            sync_ball_px(1u8);
            sync_ball_px(2u8);
            BOUNCES = 0u16;
            SCORE = 0u16;
        }

        pub fn physics_spawn_ball(slot: u8, sx: i16, sy: i16) {
            BALLS[slot as u16].x = sx;
            BALLS[slot as u16].y = sy;
            BALLS[slot as u16].vx = 120i16;
            BALLS[slot as u16].vy = 110i16;
            BALLS[slot as u16].active = 1u8;
            BALLS[slot as u16].in_shooter = 0u8;
            sync_ball_px(slot);
            if slot == 2u8 {
                BALLS[2].pad[0] = 1u8;
                sync_ball_px(2u8);
            }
        }

        pub fn physics_step_frame() {
            let mut bi: u8 = 0u8;
            while bi < 3u8 {
                if BALLS[bi as u16].active != 0u8 {
                    step_ball_substep(bi);
                    step_ball_substep(bi);
                    collide_walls(bi);
                    collide_flipper_one(bi, 1500i16);
                }
                bi = bi +% 1u8;
            }
        }

        pub fn main() -> u16 {
            physics_init_game();
            physics_spawn_ball(2u8, 1650i16, 480i16);
            let mut frame: u8 = 0u8;
            while frame < 4u8 {
                physics_step_frame();
                frame = frame +% 1u8;
            }
            let mut acc: u16 = BOUNCES +% SCORE;
            let mut i: u8 = 0u8;
            while i < 3u8 {
                acc = acc +% (BALLS[i as u16].px as u16) +% (BALLS[i as u16].py as u16) +% (BALLS[i as u16].x as u16);
                i = i +% 1u8;
            }
            acc
        }
    "#;

    let prog = aun_front::compile_str(0, src).expect("front compile");
    let extract_fn_body = |listing: &str, label: &str| -> String {
        let mut body = Vec::new();
        let mut active = false;
        let prefix = format!("{label}_");
        for line in listing.lines() {
            let t = line.trim();
            if t == format!("{label}:") {
                active = true;
                continue;
            }
            if active {
                if let Some(lbl) = t.strip_suffix(':')
                    && !lbl.contains(' ')
                    && !lbl.starts_with(&prefix)
                {
                    break;
                }
                body.push(line);
            }
        }
        body.join("\n")
    };

    let mut results = Vec::new();
    for (is_release, opts) in [(false, CompileOptions::debug()), (true, CompileOptions::release())] {
        let out = aun_z80::compile_z80_with_options(&prog, &[], opts).expect("compile_z80");
        if is_release {
            assert!(
                out.symbols.contains_key("sync_ball_px"),
                "sync_ball_px must remain defined for cold callers:\n{}",
                out.asm_listing
            );
            assert!(
                !out.symbols.contains_key("guard_right_divider")
                    && !out.symbols.contains_key("clamp_ball_speed"),
                "guard_right_divider and clamp_ball_speed must be fully inlined and eliminated:\n{}",
                out.asm_listing
            );
            let step_body = extract_fn_body(&out.asm_listing, "step_ball_substep");
            assert!(
                !step_body.is_empty(),
                "step_ball_substep should exist:\n{}",
                out.asm_listing
            );
            for helper in ["sync_ball_px", "guard_right_divider", "clamp_ball_speed"] {
                assert!(
                    !step_body.contains(&format!("call {helper}")),
                    "step_ball_substep must inline {helper}:\n{step_body}"
                );
            }
            let ix_loads = step_body.matches("push hl\n    pop ix").count();
            assert_eq!(
                ix_loads, 1,
                "step_ball_substep must compute static-IX base once in prologue (got {ix_loads}):\n{step_body}"
            );
            assert_eq!(
                step_body.matches("ld de, __aun_ram").count(),
                1,
                "step_ball_substep must add __aun_ram base once in prologue:\n{step_body}"
            );
            assert!(
                !step_body.contains("__aun_mul_"),
                "step_ball_substep must not emit shared multiply calls for [Ball; 3]:\n{step_body}"
            );
            let init_body = extract_fn_body(&out.asm_listing, "physics_init_game");
            let spawn_body = extract_fn_body(&out.asm_listing, "physics_spawn_ball");
            assert!(
                init_body.contains("call sync_ball_px") && spawn_body.contains("call sync_ball_px"),
                "cold callers must keep out-of-line calls to sync_ball_px"
            );
        }

        let mut cpu = Z80::new();
        let mut hal = MockHal::default();
        cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
            .copy_from_slice(&out.resident_bin);
        cpu.sp = 0xF000;
        cpu.write8(0xFFFF, 0x76);
        cpu.push16(0xFFFF);
        cpu.pc = out.code_origin;
        cpu.halted = false;
        while !cpu.halted {
            assert!(cpu.steps < 500_000, "Z80 timeout on issue49 (is_release={is_release})");
            cpu.step(&mut hal);
        }
        assert_eq!(cpu.sp, 0xF000);
        results.push(cpu.hl());
    }
    assert_eq!(
        results[0], results[1],
        "debug (0x{:04X}) and release (0x{:04X}) results must match",
        results[0], results[1]
    );
}

#[test]
fn z80_e2e_issue50_put_str_iv_bound_exit_and_aligned_static_struct_array() {
    let src = r#"
        const HUD_WIDTH: u8 = 44u8;

        struct HudWork {
            line: [u8; 44],
            pad: [u8; 4],
        }

        static mut G_HUD: HudWork @ 0xF100;
        static mut G_HUD2: HudWork @ 0xF200;

        fn put_str(pos_in: u8, s: &const [u8]) {
            let mut pos: u8 = pos_in;
            let n: u16 = s.len();
            let mut i: u16 = 0u16;
            while i < n && pos < HUD_WIDTH {
                let ch: u8 = s[i];
                if ch == 0u8 {
                    i = n;
                } else {
                    G_HUD.line[pos as u16] = ch;
                    pos = pos +% 1u8;
                    i = i +% 1u16;
                }
            }
        }

        // Soundness check: when `i` is live-out after `i = n`, OSR must preserve exact `i`.
        fn put_str_count_out(pos_in: u8, s: &const [u8]) -> u16 {
            let mut pos: u8 = pos_in;
            let n: u16 = s.len();
            let mut i: u16 = 0u16;
            while i < n && pos < HUD_WIDTH {
                let ch: u8 = s[i];
                if ch == 0u8 {
                    i = n;
                } else {
                    G_HUD2.line[pos as u16] = ch;
                    pos = pos +% 1u8;
                    i = i +% 1u16;
                }
            }
            i
        }

        pub fn main() -> u16 {
            // 1. Normal slice copy (no NUL) at offset 2
            put_str(2u8, b"HELLO");
            // 2. Early NUL termination via `i = n` at offset 10
            put_str(10u8, b"AB\x00XYZ");
            // 3. Truncation at pos == HUD_WIDTH (40 + 4 = 44)
            put_str(40u8, b"0123456789");
            // 4. pos_in == HUD_WIDTH (44): writes nothing
            put_str(44u8, b"SKIP");
            // 5. pos_in > HUD_WIDTH (255 wrap edge): writes nothing
            put_str(255u8, b"WRAP");
            // 6. Empty slice and immediate NUL at offset 20
            put_str(20u8, b"");
            put_str(20u8, b"\x00Z");
            // 7. `i` live-out check: early `i = n` returns `n = 5`, normal truncation returns `4`.
            let c1: u16 = put_str_count_out(30u8, b"Q\x00RST");
            let c2: u16 = put_str_count_out(42u8, b"WXYZ");
            if c1 != 5u16 { return 0xE001u16; }
            if c2 != 2u16 { return 0xE002u16; }
            0x5050u16
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front");
    aun_ir::verify::verify_program(&prog).expect("verify");

    for (is_release, opts) in [(false, CompileOptions::debug()), (true, CompileOptions::release())] {
        let out = aun_z80::compile_z80_with_options(&prog, &[], opts).expect("z80");
        let asm = &out.asm_listing;

        if is_release {
            let needle = "put_str:\n";
            let start = asm
                .find(&format!("\n{needle}"))
                .map(|p| p + 1)
                .or_else(|| asm.starts_with(needle).then_some(0))
                .unwrap_or_else(|| panic!("missing `put_str:` in:\n{asm}"));
            let rest = &asm[start + needle.len()..];
            let end = rest
                .lines()
                .scan(start + needle.len(), |off, line| {
                    let cur = *off;
                    *off += line.len() + 1;
                    Some((cur, line))
                })
                .find(|(_, line)| {
                    !line.is_empty()
                        && !line.starts_with(' ')
                        && !line.starts_with('.')
                        && !line.starts_with(';')
                        && !line.starts_with("put_str_")
                        && line.ends_with(':')
                })
                .map(|(cur, _)| cur)
                .unwrap_or(asm.len());
            let put_str_asm = &asm[start..end];

            let loop_start = put_str_asm.find("ld a, (hl)").unwrap_or_else(|| {
                panic!("expected walking-pointer OSR `ld a, (hl)` in put_str:\n{put_str_asm}")
            });
            let loop_end = put_str_asm[loop_start..]
                .find("djnz")
                .map(|o| loop_start + o + 4)
                .unwrap_or_else(|| {
                    panic!("expected `djnz` countdown in put_str:\n{put_str_asm}")
                });
            let loop_body = &put_str_asm[loop_start..loop_end];
            assert!(
                loop_body.contains("or a")
                    && loop_body.contains("ld (de), a")
                    && loop_body.contains("inc hl")
                    && loop_body.contains("inc e"),
                "expected tight walking-pointer loop in put_str:\n{loop_body}"
            );
            assert!(
                !loop_body.contains("__aun_ram")
                    && !loop_body.contains("ex de, hl")
                    && !loop_body.contains("add hl, de"),
                "hot copy loop body must not spill pos/ch to __aun_ram:\n{loop_body}"
            );
        }

        let mut cpu = Z80::new();
        let mut hal = MockHal::default();
        cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
            .copy_from_slice(&out.resident_bin);
        for addr in 0xF100u16..=0xF138u16 {
            cpu.ram[addr as usize] = 0xAA;
        }
        for addr in 0xF200u16..=0xF238u16 {
            cpu.ram[addr as usize] = 0xAA;
        }
        cpu.sp = 0xF000;
        cpu.write8(0xFFFF, 0x76);
        cpu.push16(0xFFFF);
        cpu.pc = out.code_origin;
        cpu.halted = false;
        while !cpu.halted {
            assert!(cpu.steps < 50_000, "Z80 timeout on #50 (release={is_release})");
            cpu.step(&mut hal);
        }

        assert_eq!(cpu.sp, 0xF000);
        assert_eq!(cpu.hl(), 0x5050, "unexpected return 0x{:04X} (release={is_release})", cpu.hl());
        assert_eq!(&cpu.ram[0xF102..0xF107], b"HELLO");
        assert_eq!(cpu.ram[0xF107], 0xAA);
        assert_eq!(&cpu.ram[0xF10A..0xF10C], b"AB");
        assert_eq!(cpu.ram[0xF10C], 0xAA);
        assert_eq!(cpu.ram[0xF114], 0xAA, "empty/NUL string at 20 must not write");
        assert_eq!(&cpu.ram[0xF128..0xF12C], b"0123");
        for addr in 0xF12Cu16..=0xF138u16 {
            assert_eq!(
                cpu.ram[addr as usize], 0xAA,
                "out-of-bounds write past HUD_WIDTH at {addr:#06X} (release={is_release})"
            );
        }
        assert_eq!(cpu.ram[0xF21E], b'Q');
        assert_eq!(cpu.ram[0xF21F], 0xAA);
        assert_eq!(&cpu.ram[0xF22A..0xF22C], b"WX");
        assert_eq!(cpu.ram[0xF22C], 0xAA);
        // Check wrap at pos_in = 255 did not touch 0xF1FF or 0xF100
        assert_eq!(cpu.ram[0xF100], 0xAA);
    }
}

#[test]
fn z80_e2e_issue51_load_sinking_reordering_and_hl_walk() {
    let src = r#"
        pub struct Ball {
            active: u8,
            x: q10_6,
            y: q10_6,
            vx: q10_6,
            vy: q10_6,
            x_px: u8,
            y_px: u8,
            kind: u8,
            flag: u8,
        }

        static mut BALLS: [Ball; 4] = [
            Ball {
                active: 0u8,
                x: 0.0q10_6,
                y: 0.0q10_6,
                vx: 0.0q10_6,
                vy: 0.0q10_6,
                x_px: 0u8,
                y_px: 0u8,
                kind: 0u8,
                flag: 0u8,
            }; 4
        ];
        static mut DUMMY: Ball = Ball {
            active: 0u8,
            x: 0.0q10_6,
            y: 0.0q10_6,
            vx: 0.0q10_6,
            vy: 0.0q10_6,
            x_px: 0u8,
            y_px: 0u8,
            kind: 0u8,
            flag: 0u8,
        };
        static mut SNAP_X: u8 = 0u8;
        static mut SNAP_Y: u8 = 0u8;

        #[inline(never)]
        pub fn sync_ball_px(b: &mut Ball) {
            // Back-to-back field loads before consuming `x` and writing `x_px`:
            let bx: q10_6 = b.x;
            let by: q10_6 = b.y;
            b.x_px = bx.int() as u8;
            b.y_px = by.int() as u8;
        }

        #[inline(never)]
        pub fn step_ball_substep(b: &mut Ball) -> i16 {
            // Cold-only eager loads before fast early-exit guard `b.flag == 0`:
            let orig_x: q10_6 = b.x;
            let orig_y: q10_6 = b.y;
            if b.flag == 0u8 {
                return 0i16;
            }
            let sum: q10_6 = orig_x + orig_y;
            sum.raw()
        }

        #[inline(never)]
        pub fn stage1_step_ball_bi(bi: u8, dummy: &mut Ball) -> u16 {
            // `dummy` occupies IX so `&BALLS[bi]` spills and walks HL across adjacent fields.
            dummy.kind = 1u8;
            let b: &mut Ball = &mut BALLS[bi as u16];
            if b.active == 0u8 {
                return 0u16;
            }
            if b.flag == 0u8 {
                return 1u16;
            }
            SNAP_X = b.x_px;
            SNAP_Y = b.y_px;
            ((SNAP_X as u16) << 8) | (SNAP_Y as u16)
        }

        #[inline(never)]
        pub fn walk_16bit_sum_bi(bi: u8, dummy: &mut Ball) -> i16 {
            dummy.kind = 1u8;
            let b: &mut Ball = &mut BALLS[bi as u16];
            let rx: i16 = b.x.raw();
            let ry: i16 = b.y.raw();
            rx +% ry
        }

        #[inline(never)]
        pub fn alias_barrier_check(b: &mut Ball, alias: &mut u8) -> u8 {
            let before: u8 = b.x_px;
            *alias = 0x55u8;
            if b.flag == 0u8 {
                return 0xAAu8;
            }
            before
        }

        pub fn main() -> u16 {
            BALLS[0].active = 1u8;
            BALLS[0].x = 12.25q10_6;
            BALLS[0].y = 34.50q10_6;
            BALLS[0].flag = 0u8;
            sync_ball_px(&mut BALLS[0]);
            if BALLS[0].x_px != 12u8 || BALLS[0].y_px != 34u8 {
                return 0xE101u16;
            }
            if step_ball_substep(&mut BALLS[0]) != 0i16 {
                return 0xE102u16;
            }
            if stage1_step_ball_bi(0u8, &mut DUMMY) != 1u16 {
                return 0xE103u16;
            }

            BALLS[1].active = 1u8;
            BALLS[1].x = 20.0q10_6;
            BALLS[1].y = 5.5q10_6;
            BALLS[1].flag = 1u8;
            sync_ball_px(&mut BALLS[1]);
            let sub: i16 = step_ball_substep(&mut BALLS[1]);
            // (20.0 + 5.5) * 64 = 1632
            if sub != 1632i16 {
                return 0xE104u16;
            }
            let px_pair: u16 = stage1_step_ball_bi(1u8, &mut DUMMY);
            if px_pair != 0x1405u16 {
                return 0xE105u16;
            }
            if walk_16bit_sum_bi(1u8, &mut DUMMY) != 1632i16 {
                return 0xE107u16;
            }

            // Alias barrier test: `before` must reflect value BEFORE `*alias = 0x55`!
            BALLS[2].x_px = 0x11u8;
            BALLS[2].flag = 1u8;
            let got: u8 = alias_barrier_check(&mut BALLS[2], &mut BALLS[2].x_px);
            if got != 0x11u8 || BALLS[2].x_px != 0x55u8 {
                return 0xE106u16;
            }
            0x7777u16
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front");
    aun_ir::verify::verify_program(&prog).expect("verify");

    for (is_release, opts) in [(false, CompileOptions::debug()), (true, CompileOptions::release())] {
        let out = aun_z80::compile_z80_with_options(&prog, &[], opts).expect("compile_z80");
        if is_release {
            let fn_slice = |name: &str| -> String {
                let start = out.asm_listing.find(&format!("{name}:")).expect(name);
                let rest = &out.asm_listing[start..];
                let end = rest[1..]
                    .find("\nstep_ball_substep:")
                    .or_else(|| rest[1..].find("\nstage1_step_ball_bi:"))
                    .or_else(|| rest[1..].find("\nwalk_16bit_sum_bi:"))
                    .or_else(|| rest[1..].find("\nalias_barrier_check:"))
                    .or_else(|| rest[1..].find("\nmain:"))
                    .map(|o| o + 1)
                    .unwrap_or(rest.len());
                rest[..end].to_string()
            };

            // Pattern 1: `sync_ball_px` must not round-trip `b.x`/`b.y` through `__aun_ram`.
            let sync_asm = fn_slice("sync_ball_px");
            assert!(
                !sync_asm.contains("__aun_ram"),
                "sync_ball_px should eliminate all __aun_ram spills/reloads:\n{sync_asm}"
            );

            // Pattern 2: `step_ball_substep` entry block before the `flag == 0` branch must not
            // load `(ix + 1)..(ix + 4)` (`orig_x` / `orig_y`) or spill to `__aun_ram`.
            let step_asm = fn_slice("step_ball_substep");
            let step_guard_end = step_asm
                .find("jr z,")
                .or_else(|| step_asm.find("jp z,"))
                .or_else(|| step_asm.find("jr nz,"))
                .or_else(|| step_asm.find("jp nz,"))
                .expect("branch in step_ball_substep");
            let step_guard = &step_asm[..step_guard_end];
            assert!(
                !step_guard.contains("__aun_ram")
                    && !step_guard.contains("(ix + 1)")
                    && !step_guard.contains("(ix + 2)")
                    && !step_guard.contains("(ix + 3)")
                    && !step_guard.contains("(ix + 4)"),
                "step_ball_substep guard block must sink orig_x/orig_y loads into cold path:\n{step_guard}\nfull:\n{step_asm}"
            );

            // Pattern 3: `stage1_step_ball_bi` must walk HL via `inc hl` for adjacent `y_px` (+10)
            // instead of reloading `&BALLS[bi]` and adding `#0x000A`.
            let stage1_asm = fn_slice("stage1_step_ball_bi");
            assert!(
                stage1_asm.contains("inc hl") && !stage1_asm.contains("0x000A"),
                "stage1_step_ball_bi should walk HL from +9 to +10 via inc hl without 0x000A:\n{stage1_asm}"
            );
            let walk16_asm = fn_slice("walk_16bit_sum_bi");
            assert!(
                walk16_asm.matches("inc hl").count() >= 2 && !walk16_asm.contains("0x0003"),
                "walk_16bit_sum_bi should walk HL across 16-bit read (+1..+2 -> +3) without 0x0003:\n{walk16_asm}"
            );
        }

        let mut cpu = Z80::new();
        let mut hal = MockHal::default();
        cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
            .copy_from_slice(&out.resident_bin);
        cpu.sp = 0xF000;
        cpu.write8(0xFFFF, 0x76);
        cpu.push16(0xFFFF);
        cpu.pc = out.code_origin;
        cpu.halted = false;
        while !cpu.halted {
            assert!(cpu.steps < 500_000, "Z80 timeout on issue51 e2e");
            cpu.step(&mut hal);
        }
        assert_eq!(cpu.sp, 0xF000);
        assert_eq!(
            cpu.hl(),
            0x7777,
            "unexpected result 0x{:04X} (is_release={is_release})",
            cpu.hl()
        );
    }
}

#[test]
fn z80_e2e_issue52_u16_bitpack_8bit_de_accumulators_and_spillover_soundness() {
    let src = r#"
        pub fn pack_bbb88(b: u8, c: u8, d: u8) -> u16 {
            (unsafe { mem_read_u8(0xF01Eu16) } as u16)
                | (((unsafe { mem_read_u8(0xF022u16) } & 0x03u8) as u16) << 3)
                | (((unsafe { mem_read_u8(0xF01Fu16) } & 0x07u8) as u16) << 5)
                | ((b as u16) << 8)
                | ((c as u16) << 10)
                | ((d as u16) << 13)
        }

        pub fn pack_if_shr_u16mask(cond: bool, a: u8, b: u8, s: u8, p: u8, q: u8) -> u16 {
            let add_m = (((a +% b) & 0x03u8) as u16) << 8;
            let sel = if cond { a & 0x03u8 } else { b & 0x07u8 };
            let m16 = ((p as u16) & 0x0003u16) << 3;
            let shr5 = ((s >> 5) as u16) << 5;
            (sel as u16) | m16 | shr5 | add_m | ((q as u16) << 10)
        }

        pub fn pack_mid_clobber(a: u8, b: u8, p: u8, q: u8) -> u16 {
            (((p & 0x07u8) as u16) << 2)
                | ((((a +% b) & 0x03u8) as u16) << 8)
                | ((q as u16) << 10)
        }

        pub fn pack_tree_with_const(a: u8, b: u8, c: u8, d: u8) -> u16 {
            (((a & 0x07u8) as u16) | (((b & 0x0Fu8) as u16) << 3))
                | (0x0400u16 | ((c as u16) << 11) | ((d as u16) << 14))
        }

        pub fn pack_low_only(a: u8, b: u8) -> u16 {
            ((a & 0x07u8) as u16) | (((b & 0x0Fu8) as u16) << 3)
        }

        pub fn pack_high_only(a: u8, b: u8) -> u16 {
            ((a as u16) << 8) | ((b as u16) << 12)
        }

        fn helper_add1(x: u8) -> u8 {
            x +% 1u8
        }

        pub fn pack_with_call_and_bc(n: u8, x: u8, y: u8) -> u16 {
            let mut acc: u16 = 0u16;
            let mut i: u8 = 0u8;
            while i < n {
                let lo = (x +% i) & 0x07u8;
                let hi = helper_add1(y +% i);
                acc = acc ^ ((lo as u16) | (((y & 0x03u8) as u16) << 3) | ((hi as u16) << 8));
                i = i +% 1u8;
            }
            acc
        }

        pub fn pack_unmasked_spillover(a: u8, b: u8, c: u8) -> u16 {
            ((a as u16) << 3) | ((b as u16) << 5) | ((c as u16) << 10)
        }

        pub fn pack_if_mixed_unmasked(cond: bool, a: u8, b: u8) -> u16 {
            let v = if cond { a & 0x03u8 } else { b };
            (v as u16) << 5
        }

        pub fn main() -> u16 {
            unsafe { mem_write_u8(0xF01Eu16, 0x05u8) };
            unsafe { mem_write_u8(0xF022u16, 0xFEu8) }; // & 0x03 = 2 -> << 3 = 0x0010
            unsafe { mem_write_u8(0xF01Fu16, 0xABu8) }; // & 0x07 = 3 -> << 5 = 0x0060
            // low = 0x05 | 0x10 | 0x60 = 0x75
            // high: b=0x03 -> 0x0300, c=0x05 -> 0x1400, d=0x06 -> 0xC000 => 0xD700
            let r1 = pack_bbb88(0x03u8, 0x05u8, 0x06u8);
            if r1 != 0xD775u16 {
                return 0xE001u16;
            }

            // Test cond=true (a&3=1) and cond=false (b&7=6)
            // true: sel=1, m16=(0xFD&3)<<3=0x08, shr5=(0xE0>>5)<<5=0xE0 => lo=0xE9
            //       add_m=((37+6)&3)<<8 = 0x0300, q=0x0B<<10 = 0x2C00 => hi=0x2F00
            let r2 = pack_if_shr_u16mask(true, 37u8, 6u8, 0xE0u8, 0xFDu8, 0x0Bu8);
            if r2 != 0x2FE9u16 {
                return 0xE002u16;
            }
            // false: sel=7, m16=0x18, shr5=0xA0 => lo=0xBF, add_m=0x0100, q=0x15<<10=0x5400 => hi=0x5500
            let r3 = pack_if_shr_u16mask(false, 0x02u8, 0xFFu8, 0xA3u8, 0x03u8, 0x15u8);
            if r3 != 0x55BFu16 {
                return 0xE003u16;
            }
            if pack_mid_clobber(37u8, 6u8, 0xFDu8, 0x0Bu8) != (0x14u16 | 0x0300u16 | 0x2C00u16) {
                return 0xE00Eu16;
            }

            // Tree with const
            // (0xF3&7)=3 | ((0xAA&0xF)=0xA << 3 = 0x50) = 0x53
            // 0x0400 | (0x05 << 11 = 0x2800) | (0x02 << 14 = 0x8000) = 0xAC00
            let r4 = pack_tree_with_const(0xF3u8, 0xAAu8, 0x05u8, 0x02u8);
            if r4 != 0xAC53u16 {
                return 0xE004u16;
            }

            if pack_low_only(0xF5u8, 0xF9u8) != (0x05u16 | (0x09u16 << 3)) {
                return 0xE005u16;
            }
            if pack_high_only(0x3Au8, 0x0Cu8) != 0xFA00u16 {
                return 0xE006u16;
            }

            // Loop with BC live locals + helper call inside bit-pack
            // i=0: lo=1, y&3<<3=0x10 => 0x11; hi=helper(2+0)=3 => 0x0311
            // i=1: lo=2, y&3<<3=0x10 => 0x12; hi=helper(2+1)=4 => 0x0412
            // 0x0311 ^ 0x0412 = 0x0703
            let r5 = pack_with_call_and_bc(2u8, 1u8, 2u8);
            if r5 != 0x0703u16 {
                return 0xE007u16;
            }

            // CRITICAL SOUNDNESS: arbitrary/unmasked u8 spillover above bit 7 MUST NEVER be dropped!
            if pack_unmasked_spillover(0xFFu8, 0x00u8, 0x00u8) != 0x07F8u16 {
                return 0xE008u16;
            }
            if pack_unmasked_spillover(0x00u8, 0xFFu8, 0x00u8) != 0x1FE0u16 {
                return 0xE009u16;
            }
            if pack_unmasked_spillover(0x00u8, 0x00u8, 0xFFu8) != 0xFC00u16 {
                return 0xE00Au16;
            }
            if pack_unmasked_spillover(0xA5u8, 0x5Au8, 0x3Cu8) != 0xFF68u16 {
                return 0xE00Bu16;
            }
            if pack_if_mixed_unmasked(true, 0xFFu8, 0xFFu8) != 0x0060u16 {
                return 0xE00Cu16;
            }
            if pack_if_mixed_unmasked(false, 0x01u8, 0xFFu8) != 0x1FE0u16 {
                return 0xE00Du16;
            }

            0x5252u16
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front");
    aun_ir::verify::verify_program(&prog).expect("verify");

    for (is_release, opts) in [(false, CompileOptions::debug()), (true, CompileOptions::release())] {
        let out = aun_z80::compile_z80_with_options(&prog, &[], opts).expect("compile_z80");
        if is_release {
            let fn_asm = |label: &str| -> String {
                let mut inside = false;
                let mut lines = Vec::new();
                for line in out.asm_listing.lines() {
                    let trimmed = line.trim();
                    if trimmed == format!("{label}:") {
                        inside = true;
                    } else if inside
                        && trimmed.ends_with(':')
                        && !trimmed.starts_with(&format!("{label}_"))
                    {
                        break;
                    }
                    if inside {
                        lines.push(line);
                    }
                }
                lines.join("\n")
            };

            for name in [
                "pack_bbb88",
                "pack_if_shr_u16mask",
                "pack_tree_with_const",
                "pack_low_only",
                "pack_high_only",
            ] {
                let asm = fn_asm(name);
                assert!(
                    !asm.contains("add hl, hl"),
                    "{name} must not emit add hl, hl widening:\n{asm}"
                );
                assert!(
                    !asm.contains(", hl") && !asm.contains("hl, (__aun_ram"),
                    "{name} must not emit intermediate HL stores/loads in __aun_ram:\n{asm}"
                );
            }
            let bbb_asm = fn_asm("pack_bbb88");
            assert!(
                !bbb_asm.contains("ld h, 0x00") && !bbb_asm.contains("ld h, 0"),
                "pack_bbb88 must not zero-extend intermediate terms with ld h, 0:\n{bbb_asm}"
            );
            assert!(
                bbb_asm.contains("or e") && bbb_asm.contains("or d"),
                "pack_bbb88 should accumulate low/high bytes in E and D:\n{bbb_asm}"
            );
        }

        let mut cpu = Z80::new();
        let mut hal = MockHal::default();
        cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
            .copy_from_slice(&out.resident_bin);
        cpu.sp = 0xF000;
        cpu.write8(0xFFFF, 0x76);
        cpu.push16(0xFFFF);
        cpu.pc = out.code_origin;
        cpu.halted = false;
        while !cpu.halted {
            assert!(cpu.steps < 200_000, "Z80 timeout on #52");
            cpu.step(&mut hal);
        }
        assert_eq!(cpu.sp, 0xF000);
        assert_eq!(
            cpu.hl(),
            0x5252,
            "unexpected result 0x{:04X} (is_release={is_release})",
            cpu.hl()
        );
    }
}

#[test]
fn z80_e2e_issue53_overlay_lir_outliner_jumptable_and_ext_asm() {
    let src = r#"
        target hsm_lir : z80 {
            space MainRam : flat @ 0x0100..0xBFFF;
            stack MainStack @ 0xBF00..0xBFFF;
            on_swap(ops: &const [LoadOp]) => copy_swap(ops);
        }

        static mut LAST: u16 = 0u16;
        static mut SUM: u16 = 0u16;

        extern "asm" {
            fn ovl_ext_bias() -> u8 in A;
            fn copy_blob_stub(src: u16 in HL, dst: u16 in DE, len: u16 in BC);
        }

        fn copy_swap(ops: &const [LoadOp]) {
            let n: u16 = ops.len();
            let mut i: u16 = 0u16;
            while i < n {
                let op: LoadOp = ops[i];
                let src: u16 = 0x7000u16 +% ((op.blob_id as u16) << 10u16);
                copy_blob_stub(src, op.dst, op.size);
                i = i +% 1u16;
            }
        }

        pub fn res_dispatch(k: u8) -> u8 {
            if k == 0u8 { return 10u8; }
            if k == 1u8 { return 20u8; }
            if k == 2u8 { return 30u8; }
            if k == 3u8 { return 40u8; }
            if k == 4u8 { return 50u8; }
            if k == 5u8 { return 60u8; }
            if k == 6u8 { return 70u8; }
            if k == 7u8 { return 80u8; }
            if k == 8u8 { return 90u8; }
            if k == 9u8 { return 100u8; }
            if k == 10u8 { return 110u8; }
            if k == 11u8 { return 120u8; }
            if k == 12u8 { return 130u8; }
            if k == 13u8 { return 140u8; }
            1u8
        }

        machine Runner {
            state Ready;
            #[swap_boundary]
            state Active {
                #[swap_boundary]
                state Sub1;
                #[swap_boundary]
                state Sub2;
                initial Sub1;
            }
            transitions {
                Ready -> Active;
                Active::Sub1 -> Active::Sub2;
                Active -> Ready;
            }
            on Ready {}
            on Active {
                fn helper_step(&mut self, x: u8) -> u16 {
                    let b: u16 = ovl_ext_bias() as u16;
                    if x == 0u8 { return 100u16 +% b; }
                    if x == 1u8 { return 200u16 +% b; }
                    if x == 2u8 { return 300u16 +% b; }
                    if x == 3u8 { return 400u16 +% b; }
                    if x == 4u8 { return 500u16 +% b; }
                    if x == 5u8 { return 600u16 +% b; }
                    if x == 6u8 { return 700u16 +% b; }
                    if x == 7u8 { return 800u16 +% b; }
                    if x == 8u8 { return 900u16 +% b; }
                    if x == 9u8 { return 1000u16 +% b; }
                    if x == 10u8 { return 1100u16 +% b; }
                    if x == 11u8 { return 1200u16 +% b; }
                    if x == 12u8 { return 1300u16 +% b; }
                    if x == 13u8 { return 1400u16 +% b; }
                    999u16 +% b
                }
            }
            on Active::Sub1 {
                fn eval(&mut self, x: u8) -> u16 {
                    // Repeated 3-statement block to trigger overlay outliner + dense jump table
                    let a: u16 = ((x as u16) *% 3u16) +% 11u16;
                    SUM = (SUM +% a) ^ 0x0055u16;
                    if x == 0u8 { return self.helper_step(0u8) +% SUM; }
                    SUM = (SUM +% a) ^ 0x0055u16;
                    if x == 1u8 { return self.helper_step(1u8) +% SUM; }
                    SUM = (SUM +% a) ^ 0x0055u16;
                    if x == 2u8 { return self.helper_step(2u8) +% SUM; }
                    SUM = (SUM +% a) ^ 0x0055u16;
                    if x == 3u8 { return self.helper_step(3u8) +% SUM; }
                    SUM = (SUM +% a) ^ 0x0055u16;
                    if x == 4u8 { return self.helper_step(4u8) +% SUM; }
                    SUM = (SUM +% a) ^ 0x0055u16;
                    self.helper_step(x) +% SUM
                }
            }
            on Active::Sub2 {
                fn eval(&mut self, x: u8) -> u16 {
                    if x == 0u8 { return 1u16; }
                    if x == 1u8 { return 2u16; }
                    if x == 2u8 { return 3u16; }
                    if x == 3u8 { return 4u16; }
                    if x == 4u8 { return 5u16; }
                    if x == 5u8 { return 6u16; }
                    if x == 6u8 { return 7u16; }
                    if x == 7u8 { return 8u16; }
                    if x == 8u8 { return 9u16; }
                    if x == 9u8 { return 10u16; }
                    if x == 10u8 { return 11u16; }
                    if x == 11u8 { return 12u16; }
                    if x == 12u8 { return 13u16; }
                    if x == 13u8 { return 14u16; }
                    99u16
                }
            }
        }

        pub fn main() -> u16 {
            SUM = 0u16;
            LAST = res_dispatch(3u8) as u16;
            let mut m: Runner = Runner::new();
            m.goto(Active::Sub1 {});
            let r1: u16 = m.eval(2u8);
            let r2: u16 = m.eval(4u8);
            m.goto(Active::Sub2 {});
            let r3: u16 = m.eval(5u8);
            m.goto(Ready {});
            LAST +% r1 +% r2 +% r3
        }
    "#;

    let ext_res = aun_z80::ExternalAsm {
        name: "res_copy.s".to_string(),
        source: "copy_blob_stub:\n    ldir\n    ret\n".to_string(),
        owner_state: None,
        is_startup: false,
    };
    let ext_ovl = aun_z80::ExternalAsm {
        name: "ovl_bias.s".to_string(),
        source: "ovl_ext_bias:\n    ld a, #0x07\n    ret\n".to_string(),
        owner_state: Some("Runner::Active".to_string()),
        is_startup: false,
    };

    let prog = aun_front::compile_str(0, src).expect("front");
    let mut results = Vec::new();
    for (is_release, base_opts) in [(false, CompileOptions::debug()), (true, CompileOptions::release())] {
        let out = aun_z80::compile_z80_with_external_asms(
            &prog,
            &[ext_res.clone(), ext_ovl.clone()],
            CompileOptions {
                code_origin: 0x0100,
                ram_base: 0x9000,
                ..base_opts
            },
        )
        .expect("compile_z80_with_external_asms");

        if is_release {
            assert_eq!(out.overlays.len(), 3);
            assert!(out.symbols.contains_key("__aun_jtbl_dispatch"));
            for ovl in &out.overlays {
                assert!(
                    !ovl.asm_listing.contains("__aun_jtbl_dispatch:"),
                    "overlay {} must reuse Resident __aun_jtbl_dispatch",
                    ovl.state_name
                );
            }
            assert!(
                out.overlays[0].asm_listing.contains("__aun_jt_ovl0_0:"),
                "Active overlay should emit namespaced jump table:\n{}",
                out.overlays[0].asm_listing
            );
            assert!(
                out.overlays[1].asm_listing.contains("__aun_out_ovl1_0:"),
                "Sub1 overlay should emit namespaced outliner helper:\n{}",
                out.overlays[1].asm_listing
            );
            assert!(
                out.overlays[2].asm_listing.contains("__aun_jt_ovl2_0:"),
                "Sub2 overlay should emit namespaced jump table:\n{}",
                out.overlays[2].asm_listing
            );
        }

        let mut cpu = Z80::new();
        let mut hal = MockHal::default();
        cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
            .copy_from_slice(&out.resident_bin);
        for ovl in &out.overlays {
            let disk = 0x7000usize + (ovl.id as usize) * 1024;
            cpu.ram[disk..disk + ovl.bin.len()].copy_from_slice(&ovl.bin);
        }
        cpu.sp = 0xBF80;
        cpu.write8(0xFFFF, 0x76);
        cpu.push16(0xFFFF);
        cpu.pc = out.code_origin;
        cpu.halted = false;
        while !cpu.halted {
            assert!(cpu.steps < 200_000, "Z80 timeout on #53 (is_release={is_release})");
            cpu.step(&mut hal);
        }
        assert_eq!(cpu.sp, 0xBF80);
        results.push(cpu.hl());
    }

    assert_eq!(results[0], 1062, "unexpected checksum in debug: {}", results[0]);
    assert_eq!(results[0], results[1], "debug and release overlay execution must match");
}

#[test]
fn z80_e2e_issue55_ix_static_ptr_in_ix_abi_debug_and_release() {
    let src = r#"
        struct Ball {
            x: i16,
            y: i16,
            vx: i16,
            vy: i16,
            px: u8,
            py: u8,
            active: u8,
            pad: [u8; 22],
        }
        struct GameState {
            balls: [Ball; 4],
        }
        static mut G_STATE: GameState = GameState {
            balls: [
                Ball { x: 256, y: 512, vx: 32, vy: 64, px: 0, py: 0, active: 1, pad: [0u8; 22] },
                Ball { x: 768, y: 1024, vx: -16, vy: 48, px: 0, py: 0, active: 1, pad: [0u8; 22] },
                Ball { x: 1280, y: 1536, vx: 64, vy: -32, px: 0, py: 0, active: 0, pad: [0u8; 22] },
                Ball { x: 0, y: 0, vx: 0, vy: 0, px: 0, py: 0, active: 0, pad: [0u8; 22] },
            ],
        };

        fn leaf_only_fast(bi: u8) {
            if G_STATE.balls[bi].active != 0u8 {
                G_STATE.balls[bi].x = G_STATE.balls[bi].x +% G_STATE.balls[bi].vx;
                G_STATE.balls[bi].y = G_STATE.balls[bi].y +% G_STATE.balls[bi].vy;
                G_STATE.balls[bi].pad[0] = G_STATE.balls[bi].pad[0] +% 1u8;
                G_STATE.balls[bi].pad[1] = G_STATE.balls[bi].pad[1] +% 2u8;
                G_STATE.balls[bi].pad[2] = G_STATE.balls[bi].pad[2] +% 3u8;
                G_STATE.balls[bi].pad[3] = G_STATE.balls[bi].pad[3] +% 4u8;
                G_STATE.balls[bi].pad[4] = G_STATE.balls[bi].pad[4] +% 5u8;
                G_STATE.balls[bi].pad[5] = G_STATE.balls[bi].pad[5] +% 6u8;
            }
        }

        fn dual_sync_px(bi: u8) {
            G_STATE.balls[bi].px = (G_STATE.balls[bi].x >> 8) as u8;
            G_STATE.balls[bi].py = (G_STATE.balls[bi].y >> 8) as u8;
            G_STATE.balls[bi].pad[6] = G_STATE.balls[bi].pad[6] +% 1u8;
            G_STATE.balls[bi].pad[7] = G_STATE.balls[bi].pad[7] +% 2u8;
            G_STATE.balls[bi].pad[8] = G_STATE.balls[bi].pad[8] +% 3u8;
            G_STATE.balls[bi].pad[9] = G_STATE.balls[bi].pad[9] +% 4u8;
            G_STATE.balls[bi].pad[10] = G_STATE.balls[bi].pad[10] +% 5u8;
            G_STATE.balls[bi].pad[11] = G_STATE.balls[bi].pad[11] +% 6u8;
        }

        fn accum_live_idx(delta: i16, bi: u8) -> i16 {
            let bonus: i16 = if G_STATE.balls[bi].active != 0u8 {
                (G_STATE.balls[bi].px as i16) +% (G_STATE.balls[bi].py as i16)
            } else {
                0
            };
            G_STATE.balls[bi].pad[12] = G_STATE.balls[bi].pad[12] +% 1u8;
            G_STATE.balls[bi].pad[13] = G_STATE.balls[bi].pad[13] +% 2u8;
            G_STATE.balls[bi].pad[14] = G_STATE.balls[bi].pad[14] +% 3u8;
            G_STATE.balls[bi].pad[15] = G_STATE.balls[bi].pad[15] +% 4u8;
            G_STATE.balls[bi].pad[16] = G_STATE.balls[bi].pad[16] +% 5u8;
            G_STATE.balls[bi].pad[17] = G_STATE.balls[bi].pad[17] +% 6u8;
            G_STATE.balls[bi].vx +% G_STATE.balls[bi].vy +% delta +% bonus +% (bi as i16)
        }

        fn step_ball(bi: u8) -> i16 {
            if G_STATE.balls[bi].active == 0u8 {
                return 0;
            }
            leaf_only_fast(bi);
            dual_sync_px(bi);
            let r: i16 = accum_live_idx(10, bi);
            G_STATE.balls[bi].x
                +% G_STATE.balls[bi].y
                +% (G_STATE.balls[bi].px as i16)
                +% (G_STATE.balls[bi].py as i16)
                +% r
        }

        fn step_pair(bi: u8, other_bi: u8) -> i16 {
            G_STATE.balls[bi].x = G_STATE.balls[bi].x +% 256;
            leaf_only_fast(bi);
            dual_sync_px(other_bi);
            G_STATE.balls[bi].x +% G_STATE.balls[bi].y +% G_STATE.balls[bi].vx
        }

        pub fn main() -> i16 {
            let r0: i16 = step_ball(0u8);
            let r1: i16 = step_ball(1u8);
            let mut rp: i16 = step_pair(1u8, 0u8);
            if rp == -9999 {
                rp = rp +% step_pair(0u8, 1u8);
            }
            dual_sync_px(2u8);
            let r2: i16 = accum_live_idx(7, 2u8);
            r0 +% r1 +% rp +% r2 +% (G_STATE.balls[2].px as i16) +% (G_STATE.balls[2].py as i16)
        }
    "#;

    let prog = aun_front::compile_str(0, src).expect("front");
    let mut results = Vec::new();
    for (is_release, base_opts) in [
        (false, CompileOptions::debug()),
        (true, CompileOptions::release()),
    ] {
        let out = aun_z80::compile_z80_with_options(
            &prog,
            &[],
            CompileOptions {
                code_origin: 0x0100,
                ram_base: 0x9000,
                ..base_opts
            },
        )
        .expect("compile_z80_with_options");
        if is_release {
            assert!(
                out.asm_listing.contains("dual_sync_px__ix:"),
                "release must emit dual_sync_px__ix"
            );
            assert!(
                out.asm_listing.contains("accum_live_idx__ix:"),
                "release must emit accum_live_idx__ix"
            );
            assert!(
                !out.asm_listing.contains("leaf_only_fast__ix:"),
                "all-fast leaf_only_fast must omit redundant wrapper"
            );
        }
        let mut cpu = Z80::new();
        let mut hal = MockHal::default();
        cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
            .copy_from_slice(&out.resident_bin);
        cpu.sp = 0xBF80;
        cpu.write8(0xFFFF, 0x76);
        cpu.push16(0xFFFF);
        cpu.pc = out.code_origin;
        cpu.halted = false;
        while !cpu.halted {
            assert!(cpu.steps < 100_000, "Z80 timeout on #55 (release={is_release})");
            cpu.step(&mut hal);
        }
        assert_eq!(cpu.sp, 0xBF80);
        results.push(cpu.hl());
    }

    assert_eq!(results[0], 5003, "unexpected debug result: {}", results[0]);
    assert_eq!(results[1], 5003, "unexpected release result: {}", results[1]);
}

#[test]
fn z80_e2e_issue56_state_buffers_high_space_zero_on_enter_and_asm_layout() {
    let src = r#"
        target pc88sr : z80 {
            space MainRam @ 0x0100..0xEBFF;
            space HighMainRam @ 0xED00..0xF0FF;
            stack MainStack @ 0xDE00..0xDFFF;
            on_swap(ops: &const [LoadOp]) => mock_swap(ops);
        }

        struct Stage1State {
            buf: [u8; 8],
        }

        struct Stage2State {
            boss_hp: u8,
            timer: u16,
            flags: u8,
        }

        extern "asm" {
            fn hal_copy_blob(blob_id: u8 in A, dst: u16 in DE) clobbers(AF, BC, DE, HL);
            fn hal_set_copy_len(len: u16 in HL) clobbers(HL);
        }

        #[overlay(Game::Stage2)]
        extern "asm" {
            fn _s2_asm_touch() clobbers(AF, HL);
        }

        static mut OBS_BEFORE_ENTER: u16 = 0xFFFFu16;

        fn mock_swap(ops: &const [LoadOp]) {
            let n: u16 = ops.len();
            let mut i: u16 = 0u16;
            while i < n {
                let op: LoadOp = ops[i];
                hal_set_copy_len(op.size);
                hal_copy_blob(op.blob_id, op.dst);
                i = i +% 1u16;
            }
        }

        machine Game {
            initial Stage1;

            #[swap_boundary]
            state Stage1 {
                dummy: u8,
                static mut S1_STATE: Stage1State in HighMainRam;
            }

            #[swap_boundary]
            state Stage2 {
                #[zero_on_enter]
                #[export_asm_layout]
                static mut S2_STATE: Stage2State in HighMainRam;
            }

            transitions {
                Stage1 -> Stage2;
                Stage2 -> Stage1;
            }

            on Stage1 {
                fn dirty_high_ram(&mut self) {
                    for i in 0u8..8u8 {
                        S1_STATE.buf[i] = 0xAAu8;
                    }
                }
            }

            on Stage2 {
                fn on_enter(&mut self) {
                    OBS_BEFORE_ENTER = (S2_STATE.boss_hp as u16)
                        +% S2_STATE.timer
                        +% (S2_STATE.flags as u16);
                    S2_STATE.boss_hp = 42u8;
                }

                fn touch_and_sum(&mut self) -> u16 {
                    _s2_asm_touch();
                    (S2_STATE.boss_hp as u16)
                        +% S2_STATE.timer
                        +% (S2_STATE.flags as u16)
                }
            }
        }

        static mut GAME: Game = Game::new();

        pub fn main() -> u16 {
            GAME.goto(Stage2 {});
            let obs0: u16 = OBS_BEFORE_ENTER;
            let sum1: u16 = GAME.touch_and_sum();

            GAME.goto(Stage1 { dummy: 1u8 });
            GAME.dirty_high_ram();

            OBS_BEFORE_ENTER = 0x7777u16;
            GAME.goto(Stage2 {});
            let obs1: u16 = OBS_BEFORE_ENTER;
            let sum2: u16 = GAME.touch_and_sum();

            // Must observe 0 before each Stage2 on_enter, and _s2_asm_touch sees boss_hp=42 -> 42+0x0102+7
            if obs0 == 0u16 && obs1 == 0u16 && sum1 == sum2 {
                sum2
            } else {
                0xBAD0u16 +% obs0 +% obs1
            }
        }
    "#;

    let hal_res_s = r#"
__s56_copy_len:
    .dw 0
hal_set_copy_len:
    ld (__s56_copy_len), hl
    ret
hal_copy_blob:
    add a, a
    add a, a
    add a, 0xA0
    ld h, a
    ld l, 0
    ld bc, (__s56_copy_len)
    ld a, b
    or c
    ret z
    ldir
    ret
"#;

    let ovl_s = r#"
_s2_asm_touch:
    ld hl, S2_STATE + STAGE2STATE_OFF_TIMER
    ld (hl), 0x02
    inc hl
    ld (hl), 0x01
    ld a, 0x07
    ld (S2_STATE + STAGE2STATE_OFF_FLAGS), a
    ret
"#;

    let prog = aun_front::compile_str(0, src).expect("front");
    let exts = vec![
        aun_z80::ExternalAsm {
            name: "hal_disk.s".to_string(),
            source: hal_res_s.to_string(),
            owner_state: None,
            is_startup: false,
        },
        aun_z80::ExternalAsm {
            name: "stage2_asm.s".to_string(),
            source: ovl_s.to_string(),
            owner_state: Some("Game::Stage2".to_string()),
            is_startup: false,
        },
    ];

    for (is_release, base_opts) in [
        (false, CompileOptions::debug()),
        (true, CompileOptions::release()),
    ] {
        let out = aun_z80::compile_z80_with_external_asms(
            &prog,
            &exts,
            CompileOptions {
                code_origin: 0x0100,
                ram_base: 0xC000,
                ..base_opts
            },
        )
        .expect("compile_z80");

        let s1_g = out
            .globals
            .iter()
            .find(|g| g.name == "Game__Stage1__S1_STATE")
            .expect("S1_STATE global entry");
        let s2_g = out
            .globals
            .iter()
            .find(|g| g.name == "Game__Stage2__S2_STATE")
            .expect("S2_STATE global entry");
        assert_eq!(s1_g.addr, 0xED00);
        assert_eq!(s2_g.addr, 0xED00, "sibling state buffers must overlap in HighMainRam");
        assert!(out.asm_layout_equates.contains(&("S2_STATE".to_string(), 0xED00)));
        assert!(
            out.asm_layout_equates
                .contains(&("STAGE2STATE_SIZE".to_string(), 4))
        );
        assert!(
            out.asm_layout_equates
                .contains(&("STAGE2STATE_OFF_BOSS_HP".to_string(), 0))
        );
        assert!(
            out.asm_layout_equates
                .contains(&("STAGE2STATE_OFF_TIMER".to_string(), 1))
        );
        assert!(
            out.asm_layout_equates
                .contains(&("STAGE2STATE_OFF_FLAGS".to_string(), 3))
        );

        let mut cpu = Z80::new();
        let mut hal = MockHal::default();
        cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
            .copy_from_slice(&out.resident_bin);
        for ovl in &out.overlays {
            let disk_addr = 0xA000usize + (ovl.id as usize) * 0x0400;
            cpu.ram[disk_addr..disk_addr + ovl.bin.len()].copy_from_slice(&ovl.bin);
        }
        cpu.sp = 0xDFF0;
        cpu.write8(0xFFFF, 0x76);
        cpu.push16(0xFFFF);
        cpu.pc = out.code_origin;
        cpu.halted = false;
        while !cpu.halted {
            assert!(cpu.steps < 100_000, "Z80 timeout on #56 (release={is_release})");
            cpu.step(&mut hal);
        }
        assert_eq!(cpu.sp, 0xDFF0);
        // 42 + 0x0102 (258) + 7 = 307
        assert_eq!(cpu.hl(), 307, "issue #56 mismatch (release={is_release})");
    }
}

#[test]
fn z80_e2e_issue59_reg_param2_and_peephole_spills() {
    let src = r#"
        static mut LOG: [u16; 8] = [0u16; 8];

        #[inline(never)]
        fn mix3_u8(a: u8, b: u8, c: u8) -> u16 {
            ((a as u16) * 3u16) +% ((b as u16) * 5u16) +% ((c as u16) * 7u16)
        }

        #[inline(never)]
        fn mix3_u16(a: u8, b: u16, c: u16) -> u16 {
            ((a as u16) +% b) ^ c
        }

        #[inline(never)]
        fn mix4_mixed(a: u8, b: u8, c: u16, d: u8) -> u16 {
            let t: u16 = mix3_u8(c as u8, b, d);
            t +% (a as u16) +% c
        }

        pub fn main() -> u16 {
            let mut acc: u16 = 0u16;
            let mut k: u8 = 1u8;
            while k <= 3u8 {
                let r1: u16 = mix3_u8(k, k +% 1u8, k +% 2u8);
                let r2: u16 = mix3_u16(k, r1, 0x00A5u16);
                let r3: u16 = mix4_mixed(k, k +% 3u8, r2, k +% 4u8);
                LOG[k as u16] = r3;
                acc = acc +% r1 +% r2 +% r3;
                k = k +% 1u8;
            }
            acc
        }
    "#;

    let prog = aun_front::compile_str(0, src).expect("front");
    let mut results = Vec::new();
    for (is_release, base_opts) in [
        (false, CompileOptions::debug()),
        (true, CompileOptions::release()),
    ] {
        let out = aun_z80::compile_z80_with_options(
            &prog,
            &[],
            CompileOptions {
                code_origin: 0x0100,
                ram_base: 0x9000,
                ..base_opts
            },
        )
        .expect("compile_z80");

        if is_release {
            // `mix3_u8` and `mix3_u16` have 3 register params (A/E/C or A/DE/BC) -> 0 RAM arg stores!
            let main_start = out.asm_listing.find("main:").unwrap();
            let main_asm = &out.asm_listing[main_start..];
            assert!(
                main_asm.contains("ld c,") || main_asm.contains("ld bc,"),
                "main should pass 3rd args in C/BC:\n{main_asm}"
            );
        }

        let mut cpu = Z80::new();
        let mut hal = MockHal::default();
        cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
            .copy_from_slice(&out.resident_bin);
        cpu.sp = 0xBFFF;
        cpu.write8(0xFFFF, 0x76);
        cpu.push16(0xFFFF);
        cpu.pc = out.code_origin;
        cpu.halted = false;
        while !cpu.halted {
            assert!(cpu.steps < 100_000, "Z80 timeout on #59 (release={is_release})");
            cpu.step(&mut hal);
        }
        assert_eq!(cpu.sp, 0xBFFF);
        results.push(cpu.hl());
    }
    assert_eq!(results[0], results[1], "debug/release mismatch on #59");
}

#[test]
fn z80_e2e_issue60_dce_cmp_s16_and_cold_outliner() {
    let src = r#"
        #[inline(always)]
        fn sync_ball_px_dead(x: i16) -> u8 {
            ((x >> 6) & 0x00FF) as u8
        }

        // >= 3 cold signed i16 ordered compares trigger shared `__aun_cmp_s16` helper for cold blocks,
        // while keeping hot-loop signed i16 compares inline (`_cmp_ovf_`).
        #[inline(never)]
        fn cold_cmp_classify(a: i16, b: i16) -> u8 {
            let mut m: u8 = 0u8;
            if a < b { m = m | 1u8; }
            if a <= b { m = m | 2u8; }
            if a > b { m = m | 4u8; }
            if a >= b { m = m | 8u8; }
            m
        }

        #[inline(never)]
        fn hot_loop_cmp(arr: &[i16], lim: i16) -> u8 {
            let mut cnt: u8 = 0u8;
            let mut i: u16 = 0u16;
            while i < arr.len() {
                if arr[i] < lim {
                    cnt = cnt +% 1u8;
                }
                i = i +% 1u16;
            }
            cnt +% sync_ball_px_dead(lim)
        }

        static mut SAMPLES: [i16; 6] = [-32767i16, -257i16, -1i16, 0i16, 257i16, 32767i16];

        pub fn main() -> u16 {
            let mut checksum: u16 = 0u16;
            let i16_min: i16 = -32767i16 -% 1i16;
            // Exercise edge-case pairs including i16 overflow (MIN vs MAX, -1 vs 32767, etc.)
            let m0: u8 = cold_cmp_classify(i16_min, 32767i16);
            let m1: u8 = cold_cmp_classify(32767i16, i16_min);
            let m2: u8 = cold_cmp_classify(-1i16, -1i16);
            let m3: u8 = cold_cmp_classify(-20000i16, 20000i16);
            let m4: u8 = cold_cmp_classify(20000i16, -20000i16);
            // Expect m0==3 (<,<=), m1==12 (>,>=), m2==10 (<=,>=), m3==3, m4==12
            if m0 != 3u8 || m1 != 12u8 || m2 != 10u8 || m3 != 3u8 || m4 != 12u8 {
                return 0xDEADu16;
            }
            let hc: u8 = hot_loop_cmp(&SAMPLES, 100i16);
            checksum = (m0 as u16) +% ((m1 as u16) << 4) +% ((m2 as u16) << 8) +% (hc as u16);
            checksum
        }
    "#;

    let prog = aun_front::compile_str(0, src).expect("front");
    let mut results = Vec::new();
    for (is_release, base_opts) in [
        (false, CompileOptions::debug()),
        (true, CompileOptions::release()),
    ] {
        let out = aun_z80::compile_z80_with_options(
            &prog,
            &[],
            CompileOptions {
                code_origin: 0x0100,
                ram_base: 0x9000,
                ..base_opts
            },
        )
        .expect("compile_z80");

        assert!(
            !out.symbols.contains_key("sync_ball_px_dead"),
            "fully inlined non-pub function must be DCE'd before codegen (release={is_release})"
        );
        assert!(
            out.asm_listing.contains("call __aun_cmp_s16"),
            "cold signed i16 compares should call __aun_cmp_s16 (release={is_release})"
        );
        let hot_start = out.asm_listing.find("hot_loop_cmp:").unwrap();
        let hot_end = out.asm_listing[hot_start..]
            .find("\nmain:")
            .map(|o| hot_start + o)
            .unwrap_or(out.asm_listing.len());
        let hot_asm = &out.asm_listing[hot_start..hot_end];
        assert!(
            !hot_asm.contains("call __aun_cmp_s16"),
            "hot loop signed i16 compare must stay inline, not call __aun_cmp_s16:\n{hot_asm}"
        );

        let mut cpu = Z80::new();
        let mut hal = MockHal::default();
        cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
            .copy_from_slice(&out.resident_bin);
        cpu.sp = 0xBFFF;
        cpu.write8(0xFFFF, 0x76);
        cpu.push16(0xFFFF);
        cpu.pc = out.code_origin;
        cpu.halted = false;
        while !cpu.halted {
            assert!(cpu.steps < 100_000, "Z80 timeout on #60 (release={is_release})");
            cpu.step(&mut hal);
        }
        assert_eq!(cpu.sp, 0xBFFF);
        results.push(cpu.hl());
    }
    assert_eq!(results[0], results[1], "debug/release mismatch on #60");
    assert_ne!(results[0], 0xDEAD);
}

#[test]
fn z80_e2e_issue61_ptr_in_ix_inner_loop_and_outer_loop_propagation() {
    let src = r#"
        struct Ball {
            x: i16,
            y: i16,
            vx: i16,
            vy: i16,
            flags: u8,
            active: u8,
            kind: u8,
            pad: [u8; 22],
        }

        struct Wall {
            x0: i16,
            x1: i16,
            active: u8,
            tag: u8,
        }

        static mut BALLS: [Ball; 4] = [
            Ball {
                x: 0i16,
                y: 0i16,
                vx: 0i16,
                vy: 0i16,
                flags: 0u8,
                active: 0u8,
                kind: 0u8,
                pad: [0u8; 22],
            };
            4
        ];

        static mut WALLS: [Wall; 3] = [
            Wall { x0: 100i16, x1: 120i16, active: 1u8, tag: 0x10u8 },
            Wall { x0: 200i16, x1: 230i16, active: 0u8, tag: 0x20u8 },
            Wall { x0: 50i16, x1: 80i16, active: 1u8, tag: 0x40u8 },
        ];

        #[inline(never)]
        fn mix_vel(vx_ref: &i16, bias: u8) -> u16 {
            ((*vx_ref) as u16) +% (bias as u16)
        }

        // Low access count (2 accesses) — must be promoted via interprocedural caller context (#61).
        #[inline(never)]
        fn apply_gravity(bi: u8) {
            let idx: u16 = bi as u16;
            BALLS[idx].vy = BALLS[idx].vy +% 2i16;
            BALLS[idx].y = BALLS[idx].y +% BALLS[idx].vy;
        }

        // Uses outer `BALLS[bi]` before & after an inner `WALLS` loop (`IxInnerRegion`, #61),
        // plus passes `FieldAddr` `&BALLS[idx].vx` (disp != 0) to `mix_vel`.
        #[inline(never)]
        fn collide_walls(bi: u8) -> u16 {
            let idx: u16 = bi as u16;
            if BALLS[idx].active == 0u8 {
                return 0u16;
            }
            let bx: i16 = BALLS[idx].x +% BALLS[idx].vx;
            let mut hit_mask: u8 = 0u8;
            for wi in 0u8..3u8 {
                let widx: u16 = wi as u16;
                if WALLS[widx].active != 0u8 && bx >= WALLS[widx].x0 && bx <= WALLS[widx].x1 {
                    hit_mask = hit_mask | WALLS[widx].tag;
                }
            }
            BALLS[idx].x = bx;
            if hit_mask != 0u8 {
                BALLS[idx].vx = 0i16 -% BALLS[idx].vx;
                BALLS[idx].flags = BALLS[idx].flags | hit_mask;
            }
            mix_vel(&BALLS[idx].vx, BALLS[idx].flags)
        }

        // Forwarding-only helper: accesses 0 `BALLS` fields directly, forwards `bi` to multiple callees (#61).
        #[inline(never)]
        fn step_substep(bi: u8) -> u16 {
            apply_gravity(bi);
            collide_walls(bi)
        }

        #[inline(never)]
        fn step_all_balls() -> u16 {
            let mut sum: u16 = 0u16;
            for bi in 0u8..4u8 {
                if BALLS[bi as u16].active != 0u8 {
                    sum = sum +% step_substep(bi);
                }
            }
            sum
        }

        pub fn main() -> u16 {
            BALLS[0].active = 1u8;
            BALLS[0].x = 55i16;
            BALLS[0].vx = 10i16;
            BALLS[0].y = 10i16;
            BALLS[0].vy = 3i16;

            BALLS[2].active = 1u8;
            BALLS[2].x = 205i16;
            BALLS[2].vx = 5i16;
            BALLS[2].y = 20i16;
            BALLS[2].vy = 1i16;

            BALLS[3].active = 1u8;
            BALLS[3].x = 95i16;
            BALLS[3].vx = 10i16;
            BALLS[3].y = 0i16;
            BALLS[3].vy = 0i16;

            let s0: u16 = step_all_balls();
            let s1: u16 = step_all_balls();
            s0 +% (s1 << 1)
                +% (BALLS[0].flags as u16)
                +% (BALLS[3].flags as u16)
                +% (BALLS[0].y as u16)
        }
    "#;

    let prog = aun_front::compile_str(0, src).expect("front");
    let mut results = Vec::new();
    for (is_release, base_opts) in [
        (false, CompileOptions::debug()),
        (true, CompileOptions::release()),
    ] {
        let out = aun_z80::compile_z80_with_options(
            &prog,
            &[],
            CompileOptions {
                code_origin: 0x0100,
                ram_base: 0x9000,
                ..base_opts
            },
        )
        .expect("compile_z80");

        if is_release {
            for fname in ["step_substep:", "apply_gravity:", "collide_walls:"] {
                let start = out.asm_listing.find(fname).unwrap_or_else(|| {
                    panic!("missing {fname} in listing:\n{}", out.asm_listing)
                });
                let rest = &out.asm_listing[start + fname.len()..];
                let end = rest
                    .find("\napply_gravity:")
                    .or_else(|| rest.find("\ncollide_walls:"))
                    .or_else(|| rest.find("\nstep_substep:"))
                    .or_else(|| rest.find("\nstep_all_balls:"))
                    .or_else(|| rest.find("\nmain:"))
                    .unwrap_or(rest.len());
                let body = &rest[..end];
                assert!(
                    !body.contains("__aun_mul_a_33") && !body.contains("__aun_mul_hl_33"),
                    "{fname} should receive IX in reg without bi*33 multiply:\n{body}"
                );
            }
            let cw_start = out.asm_listing.find("collide_walls:").unwrap();
            let cw_rest = &out.asm_listing[cw_start..];
            let cw_end = cw_rest.find("\nstep_substep:").unwrap_or(cw_rest.len());
            let cw_body = &cw_rest[..cw_end];
            assert!(
                cw_body.contains("push ix") && cw_body.contains("pop ix"),
                "collide_walls should push/pop outer IX around inner WALLS loop:\n{cw_body}"
            );
        }

        let mut cpu = Z80::new();
        let mut hal = MockHal::default();
        cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
            .copy_from_slice(&out.resident_bin);
        cpu.sp = 0xBFFF;
        cpu.write8(0xFFFF, 0x76);
        cpu.push16(0xFFFF);
        cpu.pc = out.code_origin;
        cpu.halted = false;
        while !cpu.halted {
            assert!(cpu.steps < 200_000, "Z80 timeout on #61 (release={is_release})");
            cpu.step(&mut hal);
        }
        assert_eq!(cpu.sp, 0xBFFF);
        results.push(cpu.hl());
    }
    assert_eq!(results[0], results[1], "debug/release mismatch on #61");
    assert_ne!(results[0], 0);
}

#[test]
fn z80_e2e_issue62_loop_hot_cmp_s16_and_test_root_dce() {
    let src = r#"
        fn test_only_helper(x: i16) -> i16 {
            x +% 17i16
        }

        #[test]
        fn unit_only_test() {
            let v: i16 = test_only_helper(5i16);
            assert!(v == 22i16);
        }

        #[inline(never)]
        fn hot_cmp_helper(a: i16, b: i16) -> u8 {
            let mut m: u8 = 0u8;
            if a < b { m = m | 1u8; }
            if a <= b { m = m | 2u8; }
            if a > b { m = m | 4u8; }
            if a >= b { m = m | 8u8; }
            m
        }

        #[inline(never)]
        fn cold_cmp_helper(a: i16, b: i16) -> u8 {
            let mut m: u8 = 0u8;
            if a < b { m = m | 1u8; }
            if a <= b { m = m | 2u8; }
            if a > b { m = m | 4u8; }
            if a >= b { m = m | 8u8; }
            m
        }

        pub fn main() -> u16 {
            let mut acc: u16 = cold_cmp_helper(-10i16, 20i16) as u16;
            for i in 0u8..4u8 {
                let a: i16 = ((i as i16) -% 2i16) *% 10000i16;
                let b: i16 = 5000i16 -% ((i as i16) *% 4000i16);
                acc = acc +% (hot_cmp_helper(a, b) as u16);
            }
            acc +% (cold_cmp_helper(30000i16, -30000i16) as u16)
        }
    "#;

    let prog = aun_front::compile_str(0, src).expect("front");
    let mut results = Vec::new();
    for (is_release, base_opts) in [
        (false, CompileOptions::debug()),
        (true, CompileOptions::release()),
    ] {
        let out = aun_z80::compile_z80_with_options(
            &prog,
            &[],
            CompileOptions {
                code_origin: 0x0100,
                ram_base: 0x9000,
                ..base_opts
            },
        )
        .expect("compile_z80");

        assert!(
            !out.symbols.contains_key("unit_only_test")
                && !out.symbols.contains_key("test_only_helper"),
            "non-test build must drop #[test] roots and test-only helpers (release={is_release})"
        );
        let extract_fn = |name: &str| -> &str {
            let start = out.asm_listing.find(name).unwrap_or_else(|| {
                panic!("missing {name} in listing:\n{}", out.asm_listing)
            });
            let rest = &out.asm_listing[start..];
            let end = rest
                .find("\nhot_cmp_helper:")
                .or_else(|| rest.find("\ncold_cmp_helper:"))
                .or_else(|| rest.find("\nmain:"))
                .filter(|&e| e > 0)
                .unwrap_or(rest.len());
            &rest[..end]
        };
        assert!(
            !extract_fn("hot_cmp_helper:").contains("call __aun_cmp_s16"),
            "loop-reachable hot_cmp_helper must keep i16 compares inline:\n{}",
            extract_fn("hot_cmp_helper:")
        );
        assert!(
            extract_fn("cold_cmp_helper:").contains("call __aun_cmp_s16"),
            "cold_cmp_helper must still share __aun_cmp_s16:\n{}",
            extract_fn("cold_cmp_helper:")
        );

        let mut cpu = Z80::new();
        let mut hal = MockHal::default();
        cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
            .copy_from_slice(&out.resident_bin);
        cpu.sp = 0xBFFF;
        cpu.write8(0xFFFF, 0x76);
        cpu.push16(0xFFFF);
        cpu.pc = out.code_origin;
        cpu.halted = false;
        while !cpu.halted {
            assert!(cpu.steps < 100_000, "Z80 timeout on #62 (release={is_release})");
            cpu.step(&mut hal);
        }
        assert_eq!(cpu.sp, 0xBFFF);
        results.push(cpu.hl());
    }
    assert_eq!(results[0], results[1], "debug/release mismatch on #62");
    assert_ne!(results[0], 0);
}

#[test]
fn z80_e2e_issue63_physics_ball_loop_chain_ptr_in_ix() {
    let src = r#"
        struct Ball {
            x: i16,
            y: i16,
            vx: i16,
            vy: i16,
            flags: u8,
            active: u8,
            kind: u8,
            pad: [u8; 22],
        }

        struct GState {
            cooldown: [u8; 15],
            ball_count: u8,
            balls: [Ball; 3],
        }

        struct WallSeg {
            x0: i16,
            x1: i16,
            y0: i16,
            y1: i16,
            active: u8,
            tag: u8,
        }

        struct Target {
            tx: i16,
            ty: i16,
            kind: u8,
            pts: u8,
        }

        static mut G_STATE: GState = GState {
            cooldown: [0u8; 15],
            ball_count: 0u8,
            balls: [
                Ball {
                    x: 0i16,
                    y: 0i16,
                    vx: 0i16,
                    vy: 0i16,
                    flags: 0u8,
                    active: 0u8,
                    kind: 0u8,
                    pad: [0u8; 22],
                };
                3
            ],
        };

        static mut WALL_SEGS: [WallSeg; 3] = [
            WallSeg { x0: 90i16, x1: 120i16, y0: 0i16, y1: 100i16, active: 1u8, tag: 0x04u8 },
            WallSeg { x0: 200i16, x1: 240i16, y0: 10i16, y1: 90i16, active: 0u8, tag: 0x08u8 },
            WallSeg { x0: 40i16, x1: 80i16, y0: 0i16, y1: 150i16, active: 1u8, tag: 0x10u8 },
        ];

        static mut TARGETS: [Target; 3] = [
            Target { tx: 60i16, ty: 20i16, kind: 1u8, pts: 5u8 },
            Target { tx: 100i16, ty: 40i16, kind: 2u8, pts: 9u8 },
            Target { tx: 220i16, ty: 50i16, kind: 1u8, pts: 3u8 },
        ];

        #[inline(never)]
        fn push_and_reflect(b: &mut Ball, tag: u8) {
            b.vx = 0i16 -% b.vx;
            b.vy = b.vy +% 1i16;
            b.flags = b.flags | tag;
        }

        #[inline(never)]
        fn damp_field(v: &mut i16) {
            if *v > 2i16 {
                *v = *v -% 1i16;
            }
        }

        // Low-count (2 accesses) on `G_STATE.balls[bi]`
        #[inline(never)]
        fn apply_crotch_gravity_bi(bi: u8) {
            let idx: u16 = bi as u16;
            G_STATE.balls[idx].vy = G_STATE.balls[idx].vy +% 2i16;
            G_STATE.balls[idx].y = G_STATE.balls[idx].y +% G_STATE.balls[idx].vy;
        }

        // Dual index `(bi, ti)` accessing `TARGETS[ti]` and `G_STATE.balls[bi]`
        #[inline(never)]
        fn hit_tgt_kind(bi: u8, ti: u8) -> u8 {
            let bidx: u16 = bi as u16;
            let tidx: u16 = ti as u16;
            if TARGETS[tidx].kind != 0u8 && G_STATE.balls[bidx].x >= TARGETS[tidx].tx {
                G_STATE.balls[bidx].flags = G_STATE.balls[bidx].flags | TARGETS[tidx].pts;
                return TARGETS[tidx].kind;
            }
            0u8
        }

        #[inline(never)]
        fn stage1_step_ball_bi(bi: u8) -> u16 {
            apply_crotch_gravity_bi(bi);
            let mut sum: u16 = 0u16;
            for ti in 0u8..3u8 {
                sum = sum +% (hit_tgt_kind(bi, ti) as u16);
            }
            sum
        }

        // Outer `G_STATE.balls[bi]` interleaved with inner `WALL_SEGS[wi]` `ix_static_elem`,
        // plus `&mut` whole-struct (`push_and_reflect`) and derived-field (`damp_field`) calls.
        #[inline(never)]
        fn collide_walls(bi: u8) -> u16 {
            let bidx: u16 = bi as u16;
            if G_STATE.balls[bidx].active == 0u8 {
                return 0u16;
            }
            G_STATE.balls[bidx].x = G_STATE.balls[bidx].x +% G_STATE.balls[bidx].vx;
            let mut hit_any: u8 = 0u8;
            for wi in 0u8..3u8 {
                let widx: u16 = wi as u16;
                if WALL_SEGS[widx].active != 0u8
                    && G_STATE.balls[bidx].x >= WALL_SEGS[widx].x0
                    && G_STATE.balls[bidx].x <= WALL_SEGS[widx].x1
                    && G_STATE.balls[bidx].y >= WALL_SEGS[widx].y0
                    && G_STATE.balls[bidx].y <= WALL_SEGS[widx].y1
                {
                    hit_any = hit_any | WALL_SEGS[widx].tag;
                }
            }
            if hit_any != 0u8 {
                push_and_reflect(&mut G_STATE.balls[bidx], hit_any);
            } else {
                damp_field(&mut G_STATE.balls[bidx].vx);
            }
            let out: u16 = (G_STATE.balls[bidx].x as u16) +% (G_STATE.balls[bidx].flags as u16);
            out
        }

        // Forwarding-only helper along the ball-loop chain
        #[inline(never)]
        fn step_ball_substep(bi: u8) -> u16 {
            let s: u16 = stage1_step_ball_bi(bi);
            s +% collide_walls(bi)
        }

        #[inline(never)]
        fn physics_step_frame() -> u16 {
            // 15-iteration cooldown loop walking `[u8; 15]` (disp == 0) that must NOT steal IX
            // away from the outer ball loop calling `step_ball_substep(bi)`.
            for ci in 0u8..15u8 {
                if G_STATE.cooldown[ci as u16] > 0u8 {
                    G_STATE.cooldown[ci as u16] = G_STATE.cooldown[ci as u16] -% 1u8;
                }
            }
            // Dynamic-bound outer ball loop
            let mut acc: u16 = 0u16;
            for bi in 0u8..G_STATE.ball_count {
                if G_STATE.balls[bi as u16].active != 0u8 {
                    acc = acc +% step_ball_substep(bi);
                }
            }
            acc
        }

        pub fn main() -> u16 {
            G_STATE.cooldown[1] = 3u8;
            G_STATE.cooldown[14] = 2u8;
            G_STATE.ball_count = 3u8;

            G_STATE.balls[0].active = 1u8;
            G_STATE.balls[0].x = 55i16;
            G_STATE.balls[0].y = 10i16;
            G_STATE.balls[0].vx = 10i16;
            G_STATE.balls[0].vy = 3i16;

            G_STATE.balls[1].active = 1u8;
            G_STATE.balls[1].x = 92i16;
            G_STATE.balls[1].y = 25i16;
            G_STATE.balls[1].vx = 6i16;
            G_STATE.balls[1].vy = -1i16;

            G_STATE.balls[2].active = 0u8;

            let r0: u16 = physics_step_frame();
            let r1: u16 = physics_step_frame();
            r0 +% (r1 << 1)
                +% (G_STATE.cooldown[1] as u16)
                +% (G_STATE.cooldown[14] as u16)
                +% (G_STATE.balls[0].flags as u16)
                +% (G_STATE.balls[1].flags as u16)
        }
    "#;

    let prog = aun_front::compile_str(0, src).expect("front");
    let mut results = Vec::new();
    for (is_release, base_opts) in [
        (false, CompileOptions::debug()),
        (true, CompileOptions::release()),
    ] {
        let out = aun_z80::compile_z80_with_options(
            &prog,
            &[],
            CompileOptions {
                code_origin: 0x0100,
                ram_base: 0x9000,
                ..base_opts
            },
        )
        .expect("compile_z80");

        if is_release {
            let all_labels: Vec<&str> = [
                "push_and_reflect",
                "damp_field",
                "apply_crotch_gravity_bi",
                "hit_tgt_kind",
                "stage1_step_ball_bi",
                "collide_walls",
                "step_ball_substep",
                "physics_step_frame",
                "main",
                "__aun_startup_init",
            ]
            .into_iter()
            .collect();
            let slice_body = |fname: &str| -> String {
                let lbl = format!("{fname}:");
                let start = out
                    .asm_listing
                    .find(&lbl)
                    .unwrap_or_else(|| panic!("missing {lbl} in listing:\n{}", out.asm_listing));
                let rest = &out.asm_listing[start + lbl.len()..];
                let end = all_labels
                    .iter()
                    .filter(|&&other| other != fname)
                    .filter_map(|other| rest.find(&format!("\n{other}:")))
                    .min()
                    .unwrap_or(rest.len());
                rest[..end].to_string()
            };
            let hot_fns = [
                "step_ball_substep",
                "collide_walls",
                "stage1_step_ball_bi",
                "apply_crotch_gravity_bi",
                "hit_tgt_kind",
                "push_and_reflect",
            ];
            for fname in hot_fns {
                let body = slice_body(fname);
                assert!(
                    !body.contains("__aun_mul_a_33")
                        && !body.contains("__aun_mul_hl_33")
                        && !body.contains("ld de, __aun_ram + 64"),
                    "{fname} must avoid bi*33 base recomputation via ptr_in_ix:\n{body}"
                );
            }
            for ix_leaf_or_chain in [
                "step_ball_substep",
                "stage1_step_ball_bi",
                "apply_crotch_gravity_bi",
                "hit_tgt_kind",
            ] {
                let body = slice_body(ix_leaf_or_chain);
                assert!(
                    !body.contains("push ix") && !body.contains("pop ix"),
                    "{ix_leaf_or_chain} must inherit IX directly without push/pop ix:\n{body}"
                );
            }
            let cw_body = slice_body("collide_walls");
            assert!(
                cw_body.contains("push iy")
                    && cw_body.contains("ld iy, __aun_ram")
                    && cw_body.contains("pop iy")
                    && !cw_body.contains(", ix")
                    && cw_body.contains("call push_and_reflect")
                    && cw_body.contains("call damp_field"),
                "collide_walls must promote inner WALL_SEGS loop to IY while keeping outer IX live without RAM spills:\n{cw_body}"
            );
            let psf_body = slice_body("physics_step_frame");
            assert!(
                psf_body.contains("ld ix, __aun_ram + 64")
                    && psf_body.contains("ld de, 0x0021")
                    && psf_body.contains("add ix, de")
                    && psf_body.contains("call step_ball_substep"),
                "physics_step_frame must walk G_STATE.balls in IX and call step_ball_substep:\n{psf_body}"
            );
        }

        let mut cpu = Z80::new();
        let mut hal = MockHal::default();
        cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
            .copy_from_slice(&out.resident_bin);
        cpu.sp = 0xBFFF;
        cpu.write8(0xFFFF, 0x76);
        cpu.push16(0xFFFF);
        cpu.pc = out.code_origin;
        cpu.halted = false;
        while !cpu.halted {
            assert!(
                cpu.steps < 250_000,
                "Z80 timeout on #63 (release={is_release})"
            );
            cpu.step(&mut hal);
        }
        assert_eq!(cpu.sp, 0xBFFF);
        results.push(cpu.hl());
    }
    assert_eq!(results[0], results[1], "debug/release mismatch on #63");
    assert_eq!(results[0], 562);
}

#[test]
fn z80_e2e_issue64_inner_static_elem_multi_bb_no_outer_ix_spill_clobber() {
    let src = r#"
        struct Ball {
            x: i16,
            y: i16,
            vx: i16,
            vy: i16,
            flags: u8,
            active: u8,
            pad: [u8; 23],
        }

        struct GState {
            ball_count: u8,
            balls: [Ball; 2],
        }

        struct WallSeg {
            x0: i16,
            x1: i16,
            y0: i16,
            y1: i16,
            active: u8,
            tag: u8,
            bonus: u8,
        }

        static mut G_STATE: GState = GState {
            ball_count: 2u8,
            balls: [
                Ball {
                    x: 0i16,
                    y: 0i16,
                    vx: 0i16,
                    vy: 0i16,
                    flags: 0u8,
                    active: 0u8,
                    pad: [0u8; 23],
                };
                2
            ],
        };

        static mut WALL_SEGS: [WallSeg; 3] = [
            WallSeg { x0: 90i16, x1: 120i16, y0: 0i16, y1: 100i16, active: 1u8, tag: 0x04u8, bonus: 11u8 },
            WallSeg { x0: 200i16, x1: 240i16, y0: 10i16, y1: 90i16, active: 0u8, tag: 0x08u8, bonus: 22u8 },
            WallSeg { x0: 40i16, x1: 80i16, y0: 0i16, y1: 50i16, active: 1u8, tag: 0x10u8, bonus: 7u8 },
        ];

        static mut SEG_ORDER: [u8; 4] = [2u8, 0u8, 1u8, 0u8];

        #[inline(never)]
        fn push_and_reflect(b: &mut Ball, tag: u8) {
            b.vx = 0i16 -% b.vx;
            b.vy = b.vy +% 1i16;
            b.flags = b.flags | tag;
        }

        #[inline(never)]
        fn damp_field(v: &mut i16) {
            if *v > 2i16 {
                *v = *v -% 1i16;
            }
        }

        #[inline(never)]
        fn collide_walls_static_inner(bi: u8) -> u16 {
            let bidx: u16 = bi as u16;
            if G_STATE.balls[bidx].active == 0u8 {
                return 0u16;
            }
            G_STATE.balls[bidx].x = G_STATE.balls[bidx].x +% G_STATE.balls[bidx].vx;
            let mut bonus_acc: u16 = 0u16;
            for wi in 0u8..4u8 {
                let si: u16 = SEG_ORDER[wi as u16] as u16;
                if WALL_SEGS[si].active != 0u8 {
                    if G_STATE.balls[bidx].x >= WALL_SEGS[si].x0
                        && G_STATE.balls[bidx].x <= WALL_SEGS[si].x1
                    {
                        if G_STATE.balls[bidx].y >= WALL_SEGS[si].y0
                            && G_STATE.balls[bidx].y <= WALL_SEGS[si].y1
                        {
                            push_and_reflect(&mut G_STATE.balls[bidx], WALL_SEGS[si].tag);
                            bonus_acc = bonus_acc +% (WALL_SEGS[si].bonus as u16);
                        } else {
                            damp_field(&mut G_STATE.balls[bidx].vx);
                        }
                    }
                }
            }
            let out: u16 = bonus_acc
                +% (G_STATE.balls[bidx].x as u16)
                +% (G_STATE.balls[bidx].vx as u16)
                +% (G_STATE.balls[bidx].flags as u16);
            out
        }

        #[inline(never)]
        fn step_all() -> u16 {
            let mut acc: u16 = 0u16;
            for bi in 0u8..G_STATE.ball_count {
                if G_STATE.balls[bi as u16].active != 0u8 {
                    acc = acc +% collide_walls_static_inner(bi);
                }
            }
            acc
        }

        pub fn main() -> u16 {
            G_STATE.balls[0].active = 1u8;
            G_STATE.balls[0].x = 55i16;
            G_STATE.balls[0].y = 20i16;
            G_STATE.balls[0].vx = 10i16;
            G_STATE.balls[0].vy = 3i16;

            G_STATE.balls[1].active = 1u8;
            G_STATE.balls[1].x = 92i16;
            G_STATE.balls[1].y = 120i16;
            G_STATE.balls[1].vx = 8i16;
            G_STATE.balls[1].vy = -1i16;

            let r0: u16 = step_all();
            let r1: u16 = step_all();
            let total: u16 = r0 +% (r1 << 1);
            total
        }
    "#;

    let prog = aun_front::compile_str(0, src).expect("front");
    let mut results = Vec::new();
    for (is_release, base_opts) in [
        (false, CompileOptions::debug()),
        (true, CompileOptions::release()),
    ] {
        let out = aun_z80::compile_z80_with_options(
            &prog,
            &[],
            CompileOptions {
                code_origin: 0x0100,
                ram_base: 0x9000,
                ..base_opts
            },
        )
        .expect("compile_z80");

        if is_release {
            let start = out
                .asm_listing
                .find("collide_walls_static_inner:")
                .expect("missing collide_walls_static_inner");
            let rest = &out.asm_listing[start..];
            let end = rest
                .find("\nstep_all:")
                .or_else(|| rest.find("\nmain:"))
                .unwrap_or(rest.len());
            let body = &rest[..end];
            // With #74, the inner WALL_SEGS pointer is promoted to IY so outer IX stays live
            // without any RAM spill (`ld (...), ix`) or extra `push ix` around the loop.
            assert!(
                body.contains("push iy") && body.contains("pop iy") && !body.contains(", ix"),
                "expected inner IY promotion without outer IX RAM spill in collide_walls_static_inner:\n{body}"
            );
        }

        let mut cpu = Z80::new();
        let mut hal = MockHal::default();
        cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
            .copy_from_slice(&out.resident_bin);
        cpu.sp = 0xBFFF;
        cpu.write8(0xFFFF, 0x76);
        cpu.push16(0xFFFF);
        cpu.pc = out.code_origin;
        cpu.halted = false;
        while !cpu.halted {
            assert!(
                cpu.steps < 250_000,
                "Z80 timeout on #64 (release={is_release})"
            );
            cpu.step(&mut hal);
        }
        assert_eq!(cpu.sp, 0xBFFF);
        results.push(cpu.hl());
    }
    assert_eq!(results[0], results[1], "debug/release mismatch on #64");
    assert_eq!(results[0], 580);
}

#[test]
fn z80_e2e_issue65_smc_overlay_tables_no_vtbl_and_clean_prologue() {
    let src = r#"
        target pc88sr : z80 {
            space MainRam   @ 0x0100..0x9FFF;
            stack MainStack @ 0x9E00..0x9FFF;

            on_swap(ops: &const [LoadOp]) => mock_swap(ops);
        }

        extern "asm" {
            fn hal_copy_blob(blob_id: u8 in A, dst: u16 in DE) clobbers(AF, BC, DE, HL);
            fn hal_set_copy_len(len: u16 in HL) clobbers(HL);
        }

        fn mock_swap(ops: &const [LoadOp]) {
            let n: u16 = ops.len();
            let mut i: u16 = 0u16;
            while i < n {
                let op: LoadOp = ops[i];
                hal_set_copy_len(op.size);
                hal_copy_blob(op.blob_id, op.dst);
                i = i +% 1u16;
            }
        }

        #[smc]
        machine Game {
            state Title { cursor: u8 };
            #[swap_boundary]
            state Stage1 { hp: u8 };
            #[swap_boundary]
            state Stage2 { wave: u8 };

            transitions {
                Title -> Stage1;
                Stage1 -> Stage2;
                Stage2 -> Title;
            }

            on Title {
                fn init(&mut self) -> u8 { 1u8 }
                fn tick(&mut self) -> u8 { self.cursor +% 10u8 }
                fn draw(&mut self) -> u8 { 2u8 }
                fn hit(&mut self) -> u8 { 3u8 }
                fn bonus(&mut self) { }
            }

            on Stage1 {
                fn init(&mut self) -> u8 { 11u8 }
                fn tick(&mut self) -> u8 { self.hp +% 20u8 }
                fn draw(&mut self) -> u8 { 12u8 }
                fn hit(&mut self) -> u8 { 13u8 }
                fn bonus(&mut self) {
                    goto Stage2 { wave: 7u8 };
                }
            }

            on Stage2 {
                fn init(&mut self) -> u8 { 21u8 }
                fn tick(&mut self) -> u8 { self.wave +% 30u8 }
                fn draw(&mut self) -> u8 { 22u8 }
                fn hit(&mut self) -> u8 { 23u8 }
                fn bonus(&mut self) {
                    goto Title { cursor: 9u8 };
                }
            }
        }

        pub fn main() -> u16 {
            let mut g: Game = Game::new();
            let mut sum: u16 = 0u16;
            // Title (initial)
            sum = sum +% (g.init() as u16) +% (g.tick() as u16) +% (g.draw() as u16)
                +% (g.hit() as u16);
            g.bonus();
            // Dynamic transition Title -> Stage1
            g.goto(Stage1 { hp: 5u8 });
            sum = sum +% (g.init() as u16) +% (g.tick() as u16) +% (g.draw() as u16)
                +% (g.hit() as u16);
            // Static transition Stage1 -> Stage2 (tail-exiting Stage1 overlay)
            g.bonus();
            // Now in Stage2
            sum = sum +% (g.init() as u16) +% (g.tick() as u16) +% (g.draw() as u16)
                +% (g.hit() as u16);
            // Static transition Stage2 -> Title (tail-exiting Stage2 overlay)
            g.bonus();
            sum = sum +% (g.tick() as u16);
            sum
        }
    "#;

    let hal_asm = r#"
        .area _CODE
        .globl hal_set_copy_len
        .globl hal_copy_blob
    hal_set_copy_len:
        ld (_copy_len), hl
        ret
    hal_copy_blob:
        ; src = 0xA000 + blob_id * 0x0400
        ld l, #0
        add a, a
        add a, a
        add a, #0xA0
        ld h, a
        ld bc, (_copy_len)
        ld a, b
        or c
        ret z
        ldir
        ret
        .area _DATA
    _copy_len:
        .ds 2
    "#;

    let prog = aun_front::compile_str(0, src).expect("front compile");
    let ext = vec![aun_z80::ExternalAsm {
        name: "hal.s".to_string(),
        source: hal_asm.to_string(),
        owner_state: None,
        is_startup: false,
    }];
    let out = aun_z80::compile_z80_with_external_asms(&prog, &ext, CompileOptions::release())
        .expect("compile_z80_with_external_asms");

    // 1. No unused *_vtbl_* emitted for #[smc] machine!
    assert!(
        !out.symbols.keys().any(|k| k.contains("_vtbl_")),
        "expected zero *_vtbl_* symbols for #[smc] machine, found: {:?}",
        out.symbols
            .keys()
            .filter(|k| k.contains("_vtbl_"))
            .collect::<Vec<_>>()
    );
    assert!(!out.asm_listing.contains("_vtbl_"));

    // 2. Contiguous Game_disp_base + Game_disp_* slots (3-byte stride) and shared binder!
    assert!(out.symbols.contains_key("Game_disp_base"));
    assert!(out.symbols.contains_key("__aun_smc_bind_Game"));
    let base = out.symbols["Game_disp_base"];
    let mut disp_addrs: Vec<u16> = ["bonus", "draw", "hit", "init", "tick"]
        .iter()
        .map(|m| out.symbols[&format!("Game_disp_{m}")])
        .collect();
    disp_addrs.sort_unstable();
    assert_eq!(disp_addrs[0], base);
    for w in disp_addrs.windows(2) {
        assert_eq!(w[1] - w[0], 3, "SMC dispatch slots must be contiguous 3B JPs");
    }

    // 3. Per-state SMC tables for Stage1 & Stage2 live in their overlay blobs, NOT Resident!
    assert!(
        out.symbols.contains_key("Game_smc_tbl_s0"),
        "Title (Resident) SMC table should live in Resident"
    );
    assert!(
        !out.symbols.contains_key("Game_smc_tbl_s1"),
        "Stage1 (overlay) SMC table must NOT live in Resident"
    );
    assert!(
        !out.symbols.contains_key("Game_smc_tbl_s2"),
        "Stage2 (overlay) SMC table must NOT live in Resident"
    );
    let has_s1_ovl = out
        .overlays
        .iter()
        .any(|o| o.symbols.contains_key("Game_smc_tbl_s1"));
    let has_s2_ovl = out
        .overlays
        .iter()
        .any(|o| o.symbols.contains_key("Game_smc_tbl_s2"));
    assert!(has_s1_ovl, "expected Game_smc_tbl_s1 inside Stage1 overlay");
    assert!(has_s2_ovl, "expected Game_smc_tbl_s2 inside Stage2 overlay");
    assert!(
        !out.asm_listing.contains("+1), hl"),
        "Resident should use __aun_smc_bind_Game instead of inline ld (disp+1), hl chains"
    );

    // 4. Dynamic transition prologue without on_exit should NOT emit redundant stack shuffles!
    assert!(
        !out.asm_listing.contains("pop de\n    pop af\n    push af\n    push de"),
        "redundant old_state reload should be omitted when machine has no on_exit"
    );

    // 5. Execute on Z80 emulator with mock overlay loader and verify exact results!
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    for ovl in &out.overlays {
        let src_slot = 0xA000 + (ovl.id as usize) * 0x0400;
        cpu.ram[src_slot..src_slot + ovl.bin.len()].copy_from_slice(&ovl.bin);
    }
    cpu.sp = 0x9FFF;
    cpu.write8(0xFFFF, 0x76);
    cpu.push16(0xFFFF);
    cpu.pc = out.code_origin;
    cpu.halted = false;
    while !cpu.halted {
        assert!(cpu.steps < 100_000, "Z80 timeout on #65");
        cpu.step(&mut hal);
    }
    assert_eq!(cpu.sp, 0x9FFF);
    // Title: 1 + (0+10) + 2 + 3 = 16
    // Stage1 (hp=5): 11 + 25 + 12 + 13 = 61
    // Stage2 (wave=7): 21 + 37 + 22 + 23 = 103
    // Title (cursor=9): tick = 19
    // Total = 16 + 61 + 103 + 19 = 199
    assert_eq!(cpu.hl(), 199);
}

#[test]
fn z80_e2e_issue66_bndry256_gap_backfill_minimizes_padding() {
    let make_src = |extra_pad_bytes: usize| {
        let mut s = String::from(
            r#"
        extern "asm" {
            fn lut_read(idx: u8 in A) -> u8 in A clobbers(AF, HL);
        }

        const T1: [u8; 71] = [1u8; 71];
        const T2: [u8; 53] = [2u8; 53];
        const T3: [u8; 37] = [3u8; 37];
        const T4: [u8; 29] = [4u8; 29];
        const T5: [u8; 19] = [5u8; 19];
        const T6: [u8; 13] = [6u8; 13];
        const T7: [u8; 7] = [7u8; 7];
        const T8: [u8; 3] = [8u8; 3];
"#,
        );
        if extra_pad_bytes > 0 {
            s.push_str(&format!(
                "        const EXTRA: [u8; {extra_pad_bytes}] = [9u8; {extra_pad_bytes}];\n"
            ));
        }
        s.push_str(
            r#"
        pub fn helper_a(x: u8) -> u8 {
            T1[x as u16] +% T2[x as u16] +% T3[x as u16] +% T4[x as u16]
        }

        pub fn helper_b(x: u8) -> u8 {
            T5[x as u16] +% T6[x as u16] +% T7[x as u16] +% T8[x as u16]
        }

        pub fn main() -> u16 {
            let mut acc: u16 = 0u16;
            acc = acc +% (helper_a(1u8) as u16);
            acc = acc +% (helper_b(1u8) as u16);
            acc = acc +% (lut_read(0u8) as u16);
            acc = acc +% (lut_read(5u8) as u16);
            acc = acc +% (lut_read(255u8) as u16);
"#,
        );
        if extra_pad_bytes > 0 {
            s.push_str("            acc = acc +% (EXTRA[0] as u16);\n");
        }
        s.push_str(
            r#"            acc
        }
"#,
        );
        s
    };

    let mut lut_src = String::from(
        r#"
        .area _CODE
        .globl lut_read
        .globl _aligned_lut
        .bndry 256
    _aligned_lut:
"#,
    );
    for row in 0..16 {
        let vals: Vec<String> = (0..16)
            .map(|c| format!("0x{:02X}", ((row * 16 + c) & 0xFF) as u8))
            .collect();
        lut_src.push_str(&format!("        .db {}\n", vals.join(", ")));
    }
    lut_src.push_str(
        r#"    lut_read:
        ld h, #>_aligned_lut
        ld l, a
        ld a, (hl)
        ret
"#,
    );

    let ext = vec![aun_z80::ExternalAsm {
        name: "lut256.s".to_string(),
        source: lut_src,
        owner_state: None,
        is_startup: false,
    }];

    // Compile base version and +1B / +17B / +64B versions to verify smooth growth (no +256B jump!).
    let mut sizes = Vec::new();
    for extra in [0usize, 1, 17, 64] {
        let src = make_src(extra);
        let prog = aun_front::compile_str(0, &src).expect("front");
        let out = aun_z80::compile_z80_with_external_asms(&prog, &ext, CompileOptions::release())
            .expect("compile_z80_with_external_asms");

        let lut_addr = out.symbols["_aligned_lut"];
        assert_eq!(
            lut_addr & 0x00FF,
            0,
            "_aligned_lut must remain 256B-aligned (got 0x{lut_addr:04X})"
        );
        // Backfilling should place _aligned_lut at 0x0200 (after filling the 0x0106..0x0200 gap
        // with relocatable Aun chunks), NOT after all code!
        assert_eq!(
            lut_addr, 0x0200,
            "expected gap-backfilling to place _aligned_lut at 0x0200, got 0x{lut_addr:04X}"
        );
        sizes.push(out.resident_bin.len());

        // Execute on Z80 emulator and verify runtime correctness!
        let mut cpu = Z80::new();
        let mut hal = MockHal::default();
        cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
            .copy_from_slice(&out.resident_bin);
        cpu.sp = 0xF000;
        cpu.write8(0xFFFF, 0x76);
        cpu.push16(0xFFFF);
        cpu.pc = out.code_origin;
        cpu.halted = false;
        while !cpu.halted {
            assert!(cpu.steps < 50_000, "Z80 timeout on #66 (extra={extra})");
            cpu.step(&mut hal);
        }
        assert_eq!(cpu.sp, 0xF000);
        // helper_a = 1+2+3+4 = 10, helper_b = 5+6+7+8 = 26, lut(0)+lut(5)+lut(255) = 0+5+255 = 260
        // base = 296; with EXTRA[0]=9 => 305
        let expected = if extra == 0 { 296 } else { 305 };
        assert_eq!(cpu.hl(), expected);
    }

    // Adding 1 byte of data (+small load in main) must NEVER cause a +256B boundary jump!
    let delta_1 = sizes[1].abs_diff(sizes[0]);
    assert!(
        delta_1 < 32,
        "expected smooth size growth when adding 1B of data (no +256B jump), got sizes={sizes:?}"
    );
    let delta_64 = sizes[3].abs_diff(sizes[0]);
    assert!(
        delta_64 < 96,
        "expected smooth size growth when adding 64B of data, got sizes={sizes:?}"
    );
}

#[test]
fn z80_e2e_gap_backfill_works_after_a_startup_that_uses_org() {
    let make_src = |extra_pad_bytes: usize| {
        let mut s = String::from(
            r#"
        extern "asm" {
            fn lut_read(idx: u8 in A) -> u8 in A clobbers(AF, HL);
        }

        const T1: [u8; 71] = [1u8; 71];
        const T2: [u8; 53] = [2u8; 53];
        const T3: [u8; 37] = [3u8; 37];
        const T4: [u8; 29] = [4u8; 29];
        const T5: [u8; 19] = [5u8; 19];
        const T6: [u8; 13] = [6u8; 13];
        const T7: [u8; 7] = [7u8; 7];
        const T8: [u8; 3] = [8u8; 3];
"#,
        );
        if extra_pad_bytes > 0 {
            s.push_str(&format!(
                "        const EXTRA: [u8; {extra_pad_bytes}] = [9u8; {extra_pad_bytes}];\n"
            ));
        }
        s.push_str(
            r#"
        pub fn helper_a(x: u8) -> u8 {
            T1[x as u16] +% T2[x as u16] +% T3[x as u16] +% T4[x as u16]
        }

        pub fn helper_b(x: u8) -> u8 {
            T5[x as u16] +% T6[x as u16] +% T7[x as u16] +% T8[x as u16]
        }

        pub fn main() -> u16 {
            let mut acc: u16 = 0u16;
            acc = acc +% (helper_a(1u8) as u16);
            acc = acc +% (helper_b(1u8) as u16);
            acc = acc +% (lut_read(0u8) as u16);
            acc = acc +% (lut_read(5u8) as u16);
            acc = acc +% (lut_read(255u8) as u16);
"#,
        );
        if extra_pad_bytes > 0 {
            s.push_str("            acc = acc +% (EXTRA[0] as u16);\n");
        }
        s.push_str(
            r#"            acc
        }
"#,
        );
        s
    };

    let mut lut_src = String::from(
        r#"
        .area _CODE
        .globl lut_read
        .globl _aligned_lut
        .bndry 256
    _aligned_lut:
"#,
    );
    for row in 0..16 {
        let vals: Vec<String> = (0..16)
            .map(|c| format!("0x{:02X}", ((row * 16 + c) & 0xFF) as u8))
            .collect();
        lut_src.push_str(&format!("        .db {}\n", vals.join(", ")));
    }
    lut_src.push_str(
        r#"    lut_read:
        ld h, #>_aligned_lut
        ld l, a
        ld a, (hl)
        ret
"#,
    );

    let crt0 = r#"
        .globl _vectors
        .area _HEADER (ABS)
        .org 0x0100
    _start:
        jp _boot
        .org 0x0200
    _vectors:
        .dw 0, 0, 0, 0, 0, 0, 0, 0
        .area _CODE
    _boot:
        call __aun_startup_init
        jp main
"#;

    let ext = vec![aun_z80::ExternalAsm {
        name: "crt0.s".to_string(),
        source: crt0.to_string(),
        owner_state: None,
        is_startup: true,
    }, aun_z80::ExternalAsm {
        name: "lut256.s".to_string(),
        source: lut_src,
        owner_state: None,
        is_startup: false,
    }];

    // Compile base version and +1B / +17B / +64B versions to verify smooth growth (no +256B jump!).
    let mut sizes = Vec::new();
    for extra in [0usize, 1, 17, 64] {
        let src = make_src(extra);
        let prog = aun_front::compile_str(0, &src).expect("front");
        let out = aun_z80::compile_z80_with_external_asms(&prog, &ext, CompileOptions::release())
            .expect("compile_z80_with_external_asms");

        let lut_addr = out.symbols["_aligned_lut"];
        assert_eq!(
            lut_addr & 0x00FF,
            0,
            "_aligned_lut must remain 256B-aligned (got 0x{lut_addr:04X})"
        );
        // The startup ends past the vector table at 0x0210; relocatable chunks fill the rest of
        // that page, so the table lands on the very next boundary.
        assert_eq!(out.symbols["_vectors"], 0x0200);
        assert_eq!(
            lut_addr, 0x0300,
            "expected gap-backfilling to place _aligned_lut at 0x0300, got 0x{lut_addr:04X}"
        );
        sizes.push(out.resident_bin.len());

        // Execute on Z80 emulator and verify runtime correctness!
        let mut cpu = Z80::new();
        let mut hal = MockHal::default();
        cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
            .copy_from_slice(&out.resident_bin);
        cpu.sp = 0xF000;
        cpu.write8(0xFFFF, 0x76);
        cpu.push16(0xFFFF);
        cpu.pc = out.code_origin;
        cpu.halted = false;
        while !cpu.halted {
            assert!(cpu.steps < 50_000, "Z80 timeout with org startup (extra={extra})");
            cpu.step(&mut hal);
        }
        assert_eq!(cpu.sp, 0xF000);
        // helper_a = 1+2+3+4 = 10, helper_b = 5+6+7+8 = 26, lut(0)+lut(5)+lut(255) = 0+5+255 = 260
        // base = 296; with EXTRA[0]=9 => 305
        let expected = if extra == 0 { 296 } else { 305 };
        assert_eq!(cpu.hl(), expected);
    }

    // Adding 1 byte of data (+small load in main) must NEVER cause a +256B boundary jump!
    let delta_1 = sizes[1].abs_diff(sizes[0]);
    assert!(
        delta_1 < 32,
        "expected smooth size growth when adding 1B of data (no +256B jump), got sizes={sizes:?}"
    );
    let delta_64 = sizes[3].abs_diff(sizes[0]);
    assert!(
        delta_64 < 96,
        "expected smooth size growth when adding 64B of data, got sizes={sizes:?}"
    );
}

#[test]
fn z80_e2e_issue67_1_no_dead_zext_before_mulu16_32() {
    let src = r#"
        static mut MULT: u16 = 12u16;
        static mut SCORE: u32 = 0u32;

        pub fn add_score_raw(base_pts_10: u16) -> u32 {
            let pts: u32 = ((base_pts_10 as u32) *% (MULT as u32) +% 5u32) / 10u32;
            SCORE = SCORE +% pts;
            SCORE
        }

        pub fn main() -> u16 {
            let s1: u32 = add_score_raw(25u16);
            let s2: u32 = add_score_raw(100u16);
            (s1 +% s2) as u16
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("compile_z80");

    // Extract add_score_raw body before `call __aun_mulu16_32` and verify no dead zero-extension!
    let start = out
        .asm_listing
        .find("add_score_raw:")
        .expect("missing add_score_raw");
    let rest = &out.asm_listing[start..];
    let mul_pos = rest
        .find("call __aun_mulu16_32")
        .expect("expected call __aun_mulu16_32");
    let before_mul = &rest[..mul_pos];
    assert!(
        !before_mul.contains("xor a"),
        "expected dead u16->u32 zero-extension eliminated before __aun_mulu16_32:\n{before_mul}"
    );
    assert!(
        !before_mul.contains("push de"),
        "expected direct BC/DE load without push de/pop bc shuffle:\n{before_mul}"
    );

    // Execute on Z80 emulator:
    // s1 = (25 * 12 + 5) / 10 = 305 / 10 = 30
    // s2 = 30 + (100 * 12 + 5) / 10 = 30 + 120 = 150
    // s1 + s2 = 180
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.sp = 0xF000;
    cpu.write8(0xFFFF, 0x76);
    cpu.push16(0xFFFF);
    cpu.pc = out.code_origin;
    cpu.halted = false;
    while !cpu.halted {
        assert!(cpu.steps < 50_000, "Z80 timeout on #67-1");
        cpu.step(&mut hal);
    }
    assert_eq!(cpu.hl(), 180);
}

#[test]
fn z80_e2e_issue67_2_saturating_u8_imm_no_reg_hop() {
    let src = r#"
        static mut COMBO: u8 = 254u8;
        static mut TIMER: u8 = 1u8;
        static mut SVAL: i8 = 126i8;

        pub fn step_sat() -> u8 {
            COMBO = COMBO +| 1u8;
            TIMER = TIMER -| 1u8;
            SVAL = SVAL +| 3i8;
            COMBO ^ TIMER ^ (SVAL as u8)
        }

        pub fn main() -> u16 {
            let a: u8 = step_sat();
            let b: u8 = step_sat();
            ((a as u16) << 8) | (b as u16)
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("compile_z80");

    let start = out.asm_listing.find("step_sat:").expect("missing step_sat");
    let rest = &out.asm_listing[start..];
    let end = rest.find("\nmain:").unwrap_or(rest.len());
    let body = &rest[..end];
    // The signed `+| 3i8` still branches; the unsigned steps by one before it do not.
    let sat_part = &body[..body.find("step_sat_sat_0:").expect("missing sat_0")];
    assert!(
        sat_part.contains("add a, 0x01")
            && sat_part.contains("sub 0x01")
            && sat_part.contains("add a, 0x03"),
        "expected direct immediate saturating ALU ops in step_sat:\n{sat_part}"
    );
    assert!(
        !sat_part.contains("ld e, a"),
        "expected zero `ld e, a` reg hops for immediate saturating u8/i8 ops:\n{sat_part}"
    );

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.sp = 0xF000;
    cpu.write8(0xFFFF, 0x76);
    cpu.push16(0xFFFF);
    cpu.pc = out.code_origin;
    cpu.halted = false;
    while !cpu.halted {
        assert!(cpu.steps < 50_000, "Z80 timeout on #67-2");
        cpu.step(&mut hal);
    }
    // 1st call: COMBO=255, TIMER=0, SVAL=127 => 255 ^ 0 ^ 127 = 128 (0x80)
    // 2nd call: COMBO=255, TIMER=0, SVAL=127 => 255 ^ 0 ^ 127 = 128 (0x80)
    assert_eq!(cpu.hl(), 0x8080);
}

#[test]
fn z80_e2e_issue67_3_bitor_zero_chain_and_ix_de_hl() {
    let src = r#"
        struct Spring {
            dx: i16,
            dy: i16,
            vx: i16,
            vy: i16,
        }

        static mut SP_A: Spring = Spring { dx: 0i16, dy: 0i16, vx: 0i16, vy: 0i16 };
        static mut SP_B: Spring = Spring { dx: 4i16, dy: -2i16, vx: 3i16, vy: 1i16 };

        fn combine(a: i16, b: i16) -> i16 {
            a +% b +% b
        }

        pub fn step_spring(s: &mut Spring) -> i16 {
            if (s.dx | s.dy | s.vx | s.vy) == 0i16 {
                return 0i16;
            }
            let r: i16 = combine(s.dx, s.vx);
            s.dx = r;
            r +% s.dy +% s.vy
        }

        pub fn main() -> u16 {
            let r0: i16 = step_spring(&mut SP_A);
            let r1: i16 = step_spring(&mut SP_B);
            (r0 +% r1) as u16
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("compile_z80");

    let start = out
        .asm_listing
        .find("step_spring:")
        .expect("missing step_spring");
    let rest = &out.asm_listing[start..];
    let end = rest.find("\nmain:").unwrap_or(rest.len());
    let body = &rest[..end];

    // Verify 4-way i16 OR-zero check folds directly into `ld a, (ix+0); or (ix+1); ... or (ix+7)`!
    assert!(
        body.contains("ld a, (ix + 0)")
            && body.contains("or (ix + 1)")
            && body.contains("or (ix + 7)"),
        "expected direct 8-byte IX OR-chain in step_spring:\n{body}"
    );
    assert!(
        !body.contains("ex de, hl"),
        "expected zero redundant `ex de, hl` round-trips in step_spring:\n{body}"
    );

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.sp = 0xF000;
    cpu.write8(0xFFFF, 0x76);
    cpu.push16(0xFFFF);
    cpu.pc = out.code_origin;
    cpu.halted = false;
    while !cpu.halted {
        assert!(cpu.steps < 50_000, "Z80 timeout on #67-3");
        cpu.step(&mut hal);
    }
    // SP_A: all zero => 0
    // SP_B: combine(4, 3) = 4 + 3 + 3 = 10; 10 + (-2) + 1 = 9
    assert_eq!(cpu.hl(), 9);
}

#[test]
fn z80_e2e_issue67_5_adc0_and_redundant_xor_a() {
    let src = r#"
        static mut R0: u8 = 1u8;
        static mut R1: u8 = 2u8;
        static mut R2: u8 = 3u8;
        static mut R3: u8 = 4u8;
        static mut R4: u8 = 5u8;
        static mut ACC: u32 = 0x0001FFFEu32;

        pub fn stop_all() {
            R0 = 0u8;
            R1 = 0u8;
            R2 = 0u8;
            R3 = 0u8;
            R4 = 0u8;
        }

        pub fn bump_acc() -> u32 {
            ACC = ACC +% 5u32;
            ACC
        }

        pub fn main() -> u16 {
            stop_all();
            let v: u32 = bump_acc();
            let sum_r: u16 = (R0 as u16) +% (R1 as u16) +% (R2 as u16) +% (R3 as u16) +% (R4 as u16);
            // v = 0x00020003 => (v >> 16) + (v & 0xFFFF) + sum_r = 2 + 3 + 0 = 5
            ((v >> 16) as u16) +% (v as u16) +% sum_r
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("compile_z80");

    // 1. stop_all must emit at most ONE `xor a` across all 5 zero stores!
    let s_start = out.asm_listing.find("stop_all:").expect("missing stop_all");
    let s_rest = &out.asm_listing[s_start..];
    let s_end = s_rest.find("\nbump_acc:").unwrap_or(s_rest.len());
    let stop_body = &s_rest[..s_end];
    let xor_count = stop_body.lines().filter(|l| l.trim() == "xor a").count();
    assert_eq!(
        xor_count, 1,
        "expected exactly 1 `xor a` in stop_all, got {xor_count}:\n{stop_body}"
    );

    // 2. bump_acc must use `jr nc, ...; inc hl` instead of `ld de, 0x0000; adc hl, de`!
    let b_start = out.asm_listing.find("bump_acc:").expect("missing bump_acc");
    let b_rest = &out.asm_listing[b_start..];
    let b_end = b_rest.find("\nmain:").unwrap_or(b_rest.len());
    let bump_body = &b_rest[..b_end];
    assert!(
        !bump_body.contains("adc hl, de"),
        "expected 32-bit +5 carry to use `jr nc; inc hl` instead of `adc hl, de`:\n{bump_body}"
    );
    assert!(
        bump_body.contains("inc hl"),
        "expected `inc hl` for 32-bit carry propagation in bump_acc:\n{bump_body}"
    );

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.sp = 0xF000;
    cpu.write8(0xFFFF, 0x76);
    cpu.push16(0xFFFF);
    cpu.pc = out.code_origin;
    cpu.halted = false;
    while !cpu.halted {
        assert!(cpu.steps < 50_000, "Z80 timeout on #67-5");
        cpu.step(&mut hal);
    }
    assert_eq!(cpu.hl(), 5);
}

#[test]
fn z80_e2e_issue68_state_dispatch_canonical_param_slots_no_clobber() {
    let src = r#"
        static mut LAST_TIDX: u8 = 0u8;
        static mut LAST_PTR: u16 = 0u16;

        fn pad_s1(a: u16, b: u16) -> u16 { a +% b }
        fn pad_s2(a: u16) -> u16 { a +% 1u16 }

        #[smc]
        machine Game {
            state Boot { x: u8 };
            state Stage1 { hp: u8 };
            state Stage2 { wave: u8 };
            state Stage3 { boss: u8 };

            transitions {
                Boot -> Stage1;
                Stage1 -> Stage2;
                Stage2 -> Stage3;
                Stage3 -> Boot;
            }

            on Boot {
                fn on_target_hit(&mut self, tidx: u8, b_addr: u16) -> u16 {
                    LAST_TIDX = tidx;
                    LAST_PTR = b_addr;
                    (tidx as u16) +% b_addr
                }
            }

            on Stage1 {
                fn on_target_hit(&mut self, tidx: u8, b_addr: u16) -> u16 {
                    let t: u16 = pad_s1(b_addr, self.hp as u16);
                    LAST_TIDX = tidx;
                    LAST_PTR = b_addr;
                    t +% (tidx as u16)
                }
            }

            on Stage2 {
                fn on_target_hit(&mut self, tidx: u8, b_addr: u16) -> u16 {
                    let t: u16 = pad_s2(b_addr);
                    LAST_TIDX = tidx;
                    LAST_PTR = b_addr;
                    t +% (tidx as u16) +% (self.wave as u16)
                }
            }

            on Stage3 {
                fn on_target_hit(&mut self, tidx: u8, b_addr: u16) -> u16 {
                    LAST_TIDX = tidx;
                    LAST_PTR = b_addr;
                    (tidx as u16) +% b_addr +% (self.boss as u16)
                }
            }
        }

        static mut G_GAME: Game;

        pub fn dispatch_hit(tidx: u8, b_addr: u16) -> u16 {
            G_GAME.on_target_hit(tidx, b_addr)
        }

        pub fn main() -> u16 {
            G_GAME = Game::new();
            let mut ok: u16 = 0u16;
            // Boot
            let r0: u16 = dispatch_hit(1u8, 0xEC00u16);
            if LAST_TIDX == 1u8 && LAST_PTR == 0xEC00u16 && r0 == 0xEC01u16 { ok = ok +% 1u16; }
            // Stage1
            G_GAME.goto(Stage1 { hp: 3u8 });
            let r1: u16 = dispatch_hit(2u8, 0xEC00u16);
            if LAST_TIDX == 2u8 && LAST_PTR == 0xEC00u16 && r1 == 0xEC05u16 { ok = ok +% 1u16; }
            // Stage2 (exact scenario from #68 where Stage3's b_addr high byte 0xEC clobbered Stage2's tidx!)
            G_GAME.goto(Stage2 { wave: 4u8 });
            let r2: u16 = dispatch_hit(3u8, 0xEC00u16);
            if LAST_TIDX == 3u8 && LAST_PTR == 0xEC00u16 && r2 == 0xEC08u16 { ok = ok +% 1u16; }
            // Stage3
            G_GAME.goto(Stage3 { boss: 5u8 });
            let r3: u16 = dispatch_hit(4u8, 0xEC00u16);
            if LAST_TIDX == 4u8 && LAST_PTR == 0xEC00u16 && r3 == 0xEC09u16 { ok = ok +% 1u16; }
            ok
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("compile_z80");

    // Verify dispatch_hit writes each argument ONCE (canonical shared param slots), not 4 times!
    let start = out
        .asm_listing
        .find("dispatch_hit:")
        .expect("missing dispatch_hit");
    let rest = &out.asm_listing[start..];
    let end = rest.find("\nmain:").unwrap_or(rest.len());
    let body = &rest[..end];
    let store_a_cnt = body
        .lines()
        .filter(|l| l.trim().starts_with("ld (") && l.trim().ends_with(", a"))
        .count();
    let store_hl_cnt = body
        .lines()
        .filter(|l| {
            let l = l.trim();
            l.starts_with("ld (") && (l.ends_with(", hl") || l.ends_with(", de"))
        })
        .count();
    assert_eq!(
        store_a_cnt, 1,
        "expected exactly 1 store for arg0 (u8) in dispatch_hit, got {store_a_cnt}:\n{body}"
    );
    assert_eq!(
        store_hl_cnt, 1,
        "expected exactly 1 store for arg1 (u16) in dispatch_hit, got {store_hl_cnt}:\n{body}"
    );

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.sp = 0xF000;
    cpu.write8(0xFFFF, 0x76);
    cpu.push16(0xFFFF);
    cpu.pc = out.code_origin;
    cpu.halted = false;
    while !cpu.halted {
        assert!(cpu.steps < 50_000, "Z80 timeout on #68");
        cpu.step(&mut hal);
    }
    assert_eq!(cpu.sp, 0xF000);
    assert_eq!(cpu.hl(), 4, "all 4 state dispatches must receive exact unclobbered (tidx, 0xEC00)");
}

#[test]
fn z80_e2e_issue69_multi_space_swap_boundary_bidirectional_and_bank_safe() {
    // Issue #69: A single `#[swap_boundary(MainRam, Stage3High)]` state spans
    // two disjoint code spaces:
    //  - `MainRam` has a tight budget after Resident so Stage3 cannot fit in MainRam alone.
    //  - `Stage3High` lives inside `HighWindow` (`0xC000..0xFFFF`), which overlaps a
    //    switchable bank (`VramAlu`).
    //  - Bank-switching functions (`requires bank(VramAlu)`) MUST stay pinned in `MainRam`.
    //  - Pure functions and bank-safe `const` tables spill automatically into `Stage3High`.
    //  - Bidirectional calls (`MainRam` -> `Stage3High` -> `MainRam`) link cleanly without E005.
    //  - `on_swap` receives both co-resident `LoadOp` entries on a single `goto(Stage3)`.
    let src = r#"
        target pc88_multi : z80 {
            space MainRam : flat @ 0x0100..0x032F;
            space Stage3High : flat @ 0xD600..0xDF7F;
            bank_group HighWindow @ 0xC000..0xFFFF {
                bank MainHigh @ 0xC000..0xEFFF;
                bank VramAlu @ 0xC000..0xFFFF;
                default MainHigh;
                switch(to) {
                    MainHigh => { io_out(0xF0u8, 0x00u8); }
                    VramAlu  => { io_out(0xF0u8, 0x80u8); }
                }
            }
            stack MainStack @ 0xBF00..0xBFFF;
            on_swap(ops: &const [LoadOp]) => copy_swap(ops);
        }

        static mut SWAP_COUNT: u8 = 0u8;
        static mut BANK_TOUCHED: u8 = 0u8;

        extern "asm" {
            fn copy_blob_stub(src: u16 in HL, dst: u16 in DE, len: u16 in BC);
        }

        fn copy_swap(ops: &const [LoadOp]) {
            let n: u16 = ops.len();
            SWAP_COUNT = n as u8;
            let mut i: u16 = 0u16;
            while i < n {
                let op: LoadOp = ops[i];
                let src: u16 = 0x7000u16 +% ((op.blob_id as u16) << 11u16);
                copy_blob_stub(src, op.dst, op.size);
                i = i +% 1u16;
            }
        }

        // Large Stage3-only ROM table (> 256B) so MainRam alone overflows and spills to Stage3High.
        const STAGE3_LUT: [u8; 320] = [
            1u8, 2u8, 3u8, 4u8, 5u8, 6u8, 7u8, 8u8, 9u8, 10u8, 11u8, 12u8, 13u8, 14u8, 15u8, 16u8,
            17u8, 18u8, 19u8, 20u8, 21u8, 22u8, 23u8, 24u8, 25u8, 26u8, 27u8, 28u8, 29u8, 30u8, 31u8, 32u8,
            1u8, 2u8, 3u8, 4u8, 5u8, 6u8, 7u8, 8u8, 9u8, 10u8, 11u8, 12u8, 13u8, 14u8, 15u8, 16u8,
            17u8, 18u8, 19u8, 20u8, 21u8, 22u8, 23u8, 24u8, 25u8, 26u8, 27u8, 28u8, 29u8, 30u8, 31u8, 32u8,
            1u8, 2u8, 3u8, 4u8, 5u8, 6u8, 7u8, 8u8, 9u8, 10u8, 11u8, 12u8, 13u8, 14u8, 15u8, 16u8,
            17u8, 18u8, 19u8, 20u8, 21u8, 22u8, 23u8, 24u8, 25u8, 26u8, 27u8, 28u8, 29u8, 30u8, 31u8, 32u8,
            1u8, 2u8, 3u8, 4u8, 5u8, 6u8, 7u8, 8u8, 9u8, 10u8, 11u8, 12u8, 13u8, 14u8, 15u8, 16u8,
            17u8, 18u8, 19u8, 20u8, 21u8, 22u8, 23u8, 24u8, 25u8, 26u8, 27u8, 28u8, 29u8, 30u8, 31u8, 32u8,
            1u8, 2u8, 3u8, 4u8, 5u8, 6u8, 7u8, 8u8, 9u8, 10u8, 11u8, 12u8, 13u8, 14u8, 15u8, 16u8,
            17u8, 18u8, 19u8, 20u8, 21u8, 22u8, 23u8, 24u8, 25u8, 26u8, 27u8, 28u8, 29u8, 30u8, 31u8, 32u8,
            1u8, 2u8, 3u8, 4u8, 5u8, 6u8, 7u8, 8u8, 9u8, 10u8, 11u8, 12u8, 13u8, 14u8, 15u8, 16u8,
            17u8, 18u8, 19u8, 20u8, 21u8, 22u8, 23u8, 24u8, 25u8, 26u8, 27u8, 28u8, 29u8, 30u8, 31u8, 32u8,
            1u8, 2u8, 3u8, 4u8, 5u8, 6u8, 7u8, 8u8, 9u8, 10u8, 11u8, 12u8, 13u8, 14u8, 15u8, 16u8,
            17u8, 18u8, 19u8, 20u8, 21u8, 22u8, 23u8, 24u8, 25u8, 26u8, 27u8, 28u8, 29u8, 30u8, 31u8, 32u8,
            1u8, 2u8, 3u8, 4u8, 5u8, 6u8, 7u8, 8u8, 9u8, 10u8, 11u8, 12u8, 13u8, 14u8, 15u8, 16u8,
            17u8, 18u8, 19u8, 20u8, 21u8, 22u8, 23u8, 24u8, 25u8, 26u8, 27u8, 28u8, 29u8, 30u8, 31u8, 32u8,
            1u8, 2u8, 3u8, 4u8, 5u8, 6u8, 7u8, 8u8, 9u8, 10u8, 11u8, 12u8, 13u8, 14u8, 15u8, 16u8,
            17u8, 18u8, 19u8, 20u8, 21u8, 22u8, 23u8, 24u8, 25u8, 26u8, 27u8, 28u8, 29u8, 30u8, 31u8, 32u8,
            1u8, 2u8, 3u8, 4u8, 5u8, 6u8, 7u8, 8u8, 9u8, 10u8, 11u8, 12u8, 13u8, 14u8, 15u8, 16u8,
            17u8, 18u8, 19u8, 20u8, 21u8, 22u8, 23u8, 24u8, 25u8, 26u8, 27u8, 28u8, 29u8, 30u8, 31u8, 32u8
        ];

        // Bank-switching helper: MUST remain pinned in MainRam (spaces[0])!
        #[cold]
        #[requires(bank(VramAlu))]
        fn stage3_vram_blit(v: u8) -> u8 {
            BANK_TOUCHED = BANK_TOUCHED +% 1u8;
            v +% 7u8
        }

        // Pure helper: calls back into MainRam (`stage3_vram_blit` via `stage3_blit_bridge`)
        // AND reads `STAGE3_LUT` — exercises bidirectional calls across co-resident spaces!
        #[cold]
        fn stage3_blit_bridge(v: u8) -> u8 {
            with bank(VramAlu) {
                stage3_vram_blit(v)
            }
        }

        #[cold]
        fn stage3_pure_heavy(k: u8) -> u16 {
            let mut acc: u16 = 0u16;
            if k == 0u8 { acc = acc +% (STAGE3_LUT[0u16] as u16); }
            if k == 1u8 { acc = acc +% (STAGE3_LUT[1u16] as u16); }
            if k == 2u8 { acc = acc +% (STAGE3_LUT[2u16] as u16); }
            if k == 3u8 { acc = acc +% (STAGE3_LUT[3u16] as u16); }
            if k == 4u8 { acc = acc +% (STAGE3_LUT[4u16] as u16); }
            if k == 5u8 { acc = acc +% (STAGE3_LUT[5u16] as u16); }
            if k == 6u8 { acc = acc +% (STAGE3_LUT[6u16] as u16); }
            if k == 7u8 { acc = acc +% (STAGE3_LUT[7u16] as u16); }
            if k == 8u8 { acc = acc +% (STAGE3_LUT[8u16] as u16); }
            if k == 9u8 { acc = acc +% (STAGE3_LUT[9u16] as u16); }
            if k == 10u8 { acc = acc +% (STAGE3_LUT[10u16] as u16); }
            if k == 11u8 { acc = acc +% (STAGE3_LUT[11u16] as u16); }
            if k == 12u8 { acc = acc +% (STAGE3_LUT[12u16] as u16); }
            if k == 13u8 { acc = acc +% (STAGE3_LUT[13u16] as u16); }
            if k == 14u8 { acc = acc +% (STAGE3_LUT[14u16] as u16); }
            if k == 15u8 { acc = acc +% (STAGE3_LUT[15u16] as u16); }
            let lut_v: u8 = STAGE3_LUT[k as u16];
            let blitted: u8 = stage3_blit_bridge(lut_v);
            acc +% (blitted as u16)
        }

        #[smc]
        machine Game {
            initial Boot;
            state Boot;
            #[swap_boundary(MainRam, Stage3High)]
            state Stage3 { bonus: u8 }

            transitions {
                Boot -> Stage3;
                Stage3 -> Boot;
            }

            on Boot {
                fn step(&mut self, k: u8) -> u16 {
                    k as u16
                }
            }

            on Stage3 {
                fn step(&mut self, k: u8) -> u16 {
                    let h: u16 = stage3_pure_heavy(k);
                    h +% (self.bonus as u16)
                }
            }
        }

        static mut G_GAME: Game;

        pub fn main() -> u16 {
            G_GAME = Game::new();
            G_GAME.goto(Stage3 { bonus: 10u8 });
            let r1: u16 = G_GAME.step(4u8); // STAGE3_LUT[4]=5 -> acc=5, blitted=5+7=12, +bonus 10 = 27
            let r2: u16 = G_GAME.step(9u8); // STAGE3_LUT[9]=10 -> acc=10, blitted=10+7=17, +bonus 10 = 37
            r1 +% r2 +% ((SWAP_COUNT as u16) *% 100u16) +% ((BANK_TOUCHED as u16) *% 1000u16)
        }
    "#;

    let copy_stub_asm = aun_z80::ExternalAsm {
        name: "copy_stub.s".to_string(),
        source: r#"
.area _CODE
copy_blob_stub::
    ld a, b
    or c
    ret z
    ldir
    ret
"#
        .to_string(),
        is_startup: false,
        owner_state: None,
    };

    let prog = aun_front::compile_str(0, src).expect("front compile #69");
    let out = aun_z80::compile_z80_with_external_asms(
        &prog,
        &[copy_stub_asm],
        CompileOptions {
            code_origin: 0x0100,
            ram_base: 0x6000,
            overlay_load_align: 256,
            ..CompileOptions::release()
        },
    )
    .expect("compile_z80 #69 multi-space swap_boundary");

    // Verify Stage3 produced two co-resident blobs: one in MainRam and one in Stage3High
    let stage3_blobs: Vec<_> = out
        .overlays
        .iter()
        .filter(|o| o.state_name == "Stage3")
        .collect();
    assert_eq!(
        stage3_blobs.len(),
        2,
        "expected 2 co-resident blobs for Stage3 (MainRam + Stage3High), got: {:?}",
        stage3_blobs
            .iter()
            .map(|o| (&o.space_name, o.origin, o.bin.len()))
            .collect::<Vec<_>>()
    );
    let main_blob = stage3_blobs
        .iter()
        .find(|o| o.space_name == "MainRam")
        .expect("MainRam blob");
    let high_blob = stage3_blobs
        .iter()
        .find(|o| o.space_name == "Stage3High")
        .expect("Stage3High blob");
    assert!(
        main_blob.origin >= 0x0100 && main_blob.origin < 0x0800,
        "MainRam blob origin 0x{:04X} out of MainRam",
        main_blob.origin
    );
    assert!(
        high_blob.origin >= 0xD600 && high_blob.origin <= 0xDF7F,
        "Stage3High blob origin 0x{:04X} out of Stage3High",
        high_blob.origin
    );
    assert!(
        !main_blob.bin.is_empty() && !high_blob.bin.is_empty(),
        "both co-resident blobs must be non-empty"
    );
    // Bank-switching functions MUST be pinned in MainRam, never in Stage3High!
    assert!(
        main_blob.asm_listing.contains("stage3_vram_blit:"),
        "bank-switching stage3_vram_blit must stay pinned in MainRam"
    );
    assert!(
        !high_blob.asm_listing.contains("stage3_vram_blit:"),
        "bank-switching stage3_vram_blit must NOT spill into Stage3High"
    );
    assert!(
        main_blob.asm_listing.contains("stage3_blit_bridge:"),
        "BankEnter caller stage3_blit_bridge must stay pinned in MainRam"
    );
    // Verify Stage3High received BOTH spilled code (`stage3_pure_heavy`) and spilled LUT
    assert!(
        high_blob.asm_listing.contains("stage3_pure_heavy:")
            && high_blob.asm_listing.contains("STAGE3_LUT"),
        "expected both pure code and LUT to spill into Stage3High"
    );

    // Execute end-to-end on the Z80 emulator!
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    for ovl in &out.overlays {
        let stage_addr = 0x7000usize + ((ovl.id as usize) << 11);
        cpu.ram[stage_addr..stage_addr + ovl.bin.len()].copy_from_slice(&ovl.bin);
    }
    cpu.sp = 0xBFFF;
    cpu.write8(0xFFFF, 0x76);
    cpu.push16(0xFFFF);
    cpu.pc = out.code_origin;
    cpu.halted = false;
    let mut high_pc_hits = 0usize;
    let mut prev_writes = 0usize;
    let mut vram_active = false;
    while !cpu.halted {
        assert!(cpu.steps < 50_000, "Z80 timeout on #69");
        if cpu.pc >= 0xD600 && cpu.pc <= 0xDF7F {
            assert!(
                !vram_active,
                "PC executed Stage3High (0x{:04X}) while VramAlu bank was active!",
                cpu.pc
            );
            high_pc_hits += 1;
        }
        cpu.step(&mut hal);
        while prev_writes < hal.opn_writes.len() {
            vram_active = hal.opn_writes[prev_writes].0 == 0x80;
            prev_writes += 1;
        }
    }
    assert_eq!(cpu.sp, 0xBFFF);
    assert!(
        !vram_active && hal.opn_writes.len() == 4,
        "expected 2 bank enter/exit pairs, got {:?}",
        hal.opn_writes
    );
    assert!(
        high_pc_hits > 0,
        "expected Z80 to actually execute spilled code in Stage3High"
    );
    // Expected: r1(27) + r2(37) + SWAP_COUNT(2)*100 + BANK_TOUCHED(2)*1000 = 2264
    assert_eq!(
        cpu.hl(),
        2264,
        "expected 2264 (r1=27, r2=37, swap_ops=2, bank_calls=2), got {}",
        cpu.hl()
    );
}

#[test]
fn z80_e2e_issue70_multi_space_bin_packer_probes_secondary_and_best_fit() {
    // Issue #70: With `overlay_load_align = 256` and a tight secondary space (`SecHigh`, 256 B),
    // when the primary overlay only slightly exceeds its aligned budget:
    //  - Moving the largest candidate (`BIG_LUT`, 248 B) into `SecHigh` would overflow 256 B
    //    once secondary blob overhead (SMC table / glue) is included.
    //  - The bin-packer must probe the real assembled secondary blob size, roll back any
    //    overspill, and prefer a smaller best-fit candidate (`small_helper`) so both spaces fit.
    let src = r#"
        target pc88_tight : z80 {
            space MainRam : flat @ 0x0100..0x03FF;
            space SecHigh : flat @ 0xD600..0xD6FF;
            stack MainStack @ 0xBF00..0xBFFF;
            on_swap(ops: &const [LoadOp]) => copy_swap(ops);
        }

        extern "asm" {
            fn copy_blob_stub(src: u16 in HL, dst: u16 in DE, len: u16 in BC);
        }

        fn copy_swap(ops: &const [LoadOp]) {
            let n: u16 = ops.len();
            let mut i: u16 = 0u16;
            while i < n {
                let op: LoadOp = ops[i];
                let src: u16 = 0x7000u16 +% ((op.blob_id as u16) << 10u16);
                copy_blob_stub(src, op.dst, op.size);
                i = i +% 1u16;
            }
        }

        // 248 B table: fits raw (248 <= 256), but exceeds 256 B once secondary SMC/glue is added
        // if paired with code or when primary only needs a small spill.
        const BIG_LUT: [u8; 248] = [
            1u8, 2u8, 3u8, 4u8, 5u8, 6u8, 7u8, 8u8,
            9u8, 10u8, 11u8, 12u8, 13u8, 14u8, 15u8, 16u8,
            1u8, 2u8, 3u8, 4u8, 5u8, 6u8, 7u8, 8u8,
            9u8, 10u8, 11u8, 12u8, 13u8, 14u8, 15u8, 16u8,
            1u8, 2u8, 3u8, 4u8, 5u8, 6u8, 7u8, 8u8,
            9u8, 10u8, 11u8, 12u8, 13u8, 14u8, 15u8, 16u8,
            1u8, 2u8, 3u8, 4u8, 5u8, 6u8, 7u8, 8u8,
            9u8, 10u8, 11u8, 12u8, 13u8, 14u8, 15u8, 16u8,
            1u8, 2u8, 3u8, 4u8, 5u8, 6u8, 7u8, 8u8,
            9u8, 10u8, 11u8, 12u8, 13u8, 14u8, 15u8, 16u8,
            1u8, 2u8, 3u8, 4u8, 5u8, 6u8, 7u8, 8u8,
            9u8, 10u8, 11u8, 12u8, 13u8, 14u8, 15u8, 16u8,
            1u8, 2u8, 3u8, 4u8, 5u8, 6u8, 7u8, 8u8,
            9u8, 10u8, 11u8, 12u8, 13u8, 14u8, 15u8, 16u8,
            1u8, 2u8, 3u8, 4u8, 5u8, 6u8, 7u8, 8u8,
            9u8, 10u8, 11u8, 12u8, 13u8, 14u8, 15u8, 16u8,
            1u8, 2u8, 3u8, 4u8, 5u8, 6u8, 7u8, 8u8,
            9u8, 10u8, 11u8, 12u8, 13u8, 14u8, 15u8, 16u8,
            1u8, 2u8, 3u8, 4u8, 5u8, 6u8, 7u8, 8u8,
            9u8, 10u8, 11u8, 12u8, 13u8, 14u8, 15u8, 16u8,
            1u8, 2u8, 3u8, 4u8, 5u8, 6u8, 7u8, 8u8,
            9u8, 10u8, 11u8, 12u8, 13u8, 14u8, 15u8, 16u8,
            1u8, 2u8, 3u8, 4u8, 5u8, 6u8, 7u8, 8u8,
            9u8, 10u8, 11u8, 12u8, 13u8, 14u8, 15u8, 16u8,
            1u8, 2u8, 3u8, 4u8, 5u8, 6u8, 7u8, 8u8,
            9u8, 10u8, 11u8, 12u8, 13u8, 14u8, 15u8, 16u8,
            1u8, 2u8, 3u8, 4u8, 5u8, 6u8, 7u8, 8u8,
            9u8, 10u8, 11u8, 12u8, 13u8, 14u8, 15u8, 16u8,
            1u8, 2u8, 3u8, 4u8, 5u8, 6u8, 7u8, 8u8,
            9u8, 10u8, 11u8, 12u8, 13u8, 14u8, 15u8, 16u8,
            1u8, 2u8, 3u8, 4u8, 5u8, 6u8, 7u8, 8u8
        ];

        const MID_LUT: [u8; 224] = [2u8; 224];

        #[cold]
        fn small_helper(x: u8) -> u8 {
            let a: u8 = x +% 3u8;
            let b: u8 = a ^ 0x15u8;
            b +% 1u8
        }

        #[cold]
        fn mid_helper(k: u8) -> u8 {
            let mut s: u8 = BIG_LUT[k as u16];
            s = s +% MID_LUT[k as u16];
            s = s +% small_helper(k);
            s
        }

        #[smc]
        machine App {
            initial Boot;
            state Boot;
            #[swap_boundary(MainRam, SecHigh)]
            state Work;

            transitions {
                Boot -> Work;
                Work -> Boot;
            }

            on Boot {
                fn step(&mut self, k: u8) -> u8 {
                    k
                }
            }

            on Work {
                fn step(&mut self, k: u8) -> u8 {
                    mid_helper(k)
                }
            }
        }

        static mut G_APP: App;

        pub fn main() -> u8 {
            G_APP = App::new();
            G_APP.goto(Work);
            G_APP.step(4u8)
        }
    "#;
    let ext_asm = aun_z80::ExternalAsm {
        name: "stub.s".to_string(),
        source: r#"
.area _CODE
copy_blob_stub::
    ld a, b
    or c
    ret z
    ldir
    ret
"#
        .to_string(),
        is_startup: false,
        owner_state: None,
    };
    let prog = aun_front::compile_str(0, src).expect("issue #70 source should compile");
    let out = aun_z80::compile_z80_with_external_asms(
        &prog,
        &[ext_asm],
        CompileOptions {
            code_origin: 0x0100,
            ram_base: 0x6000,
            overlay_load_align: 256,
            ..CompileOptions::release()
        },
    )
    .expect("issue #70 tight multi-space overlay should pack without E006");
    let main_blob = out
        .overlays
        .iter()
        .find(|o| o.space_name == "MainRam")
        .expect("expected MainRam overlay blob");
    let sec_blob = out
        .overlays
        .iter()
        .find(|o| o.space_name == "SecHigh")
        .expect("expected a spilled SecHigh overlay blob");
    assert!(
        main_blob.bin.len() <= 512,
        "MainRam blob ({} B) must fit within 512 B aligned budget",
        main_blob.bin.len()
    );
    assert!(
        sec_blob.bin.len() <= 256,
        "SecHigh blob ({} B) must fit within 256 B budget",
        sec_blob.bin.len()
    );
    assert!(
        !sec_blob.asm_listing.contains("BIG_LUT:")
            && !sec_blob.asm_listing.contains("MID_LUT:")
            && sec_blob.bin.len() < 100,
        "best-fit spill should move a small function rather than overspilling BIG_LUT/MID_LUT:\n{}",
        sec_blob.asm_listing
    );
}

#[test]
fn z80_e2e_issue132_multi_space_respills_after_resident_growth() {
    // Issue #132: With `overlay_load_align = 256`, if Resident grows slightly between the
    // initial probe (Pass 1) and the final layout (Pass 3), a multi-space state's usable
    // primary window `floor(budget / 256) * 256` can drop by a full 256 B step.
    // The linker must re-run multi-space spilling with the final Resident window whenever
    // secondary spaces still have room, rather than failing with E006.
    let ext_asm = aun_z80::ExternalAsm {
        name: "stub.s".to_string(),
        source: r#"
.area _CODE
copy_blob_stub::
    ld a, b
    or c
    ret z
    ldir
    ret
"#
        .to_string(),
        is_startup: false,
        owner_state: None,
    };

    let build_src = |main_ram_end: u16| -> String {
        format!(
            r#"
        target pc88_respill : z80 {{
            space MainRam : flat @ 0x0100..0x{main_ram_end:04X};
            space SecHigh : flat @ 0xD600..0xDDFF;
            stack MainStack @ 0xBF00..0xBFFF;
            on_swap(ops: &const [LoadOp]) => copy_swap(ops);
        }}

        extern "asm" {{
            fn copy_blob_stub(src: u16 in HL, dst: u16 in DE, len: u16 in BC);
        }}

        fn copy_swap(ops: &const [LoadOp]) {{
            let n: u16 = ops.len();
            let mut i: u16 = 0u16;
            while i < n {{
                let op: LoadOp = ops[i];
                let src: u16 = 0x7000u16 +% ((op.blob_id as u16) << 10u16);
                copy_blob_stub(src, op.dst, op.size);
                i = i +% 1u16;
            }}
        }}

        const LUT_A: [u8; 200] = [1u8; 200];
        const LUT_B: [u8; 200] = [2u8; 200];
        const LUT_C: [u8; 200] = [3u8; 200];
        const LUT_D: [u8; 200] = [4u8; 200];

        #[cold]
        fn work_a(k: u8) -> u8 {{ LUT_A[k as u16] +% LUT_B[k as u16] }}

        #[cold]
        fn work_b(k: u8) -> u8 {{ LUT_C[k as u16] +% LUT_D[k as u16] }}

        #[smc]
        machine App {{
            initial Boot;
            state Boot;
            #[swap_boundary(MainRam, SecHigh)]
            state S1;
            #[swap_boundary(MainRam, SecHigh)]
            state S2;

            transitions {{
                Boot -> S1;
                Boot -> S2;
                S1 -> S2;
                S2 -> S1;
                S1 -> Boot;
                S2 -> Boot;
            }}

            on Boot {{
                fn step(&mut self, k: u8) -> u8 {{ k }}
                fn aux(&mut self, k: u8) -> u8 {{ k +% 1u8 }}
            }}

            on S1 {{
                fn step(&mut self, k: u8) -> u8 {{ work_a(k) }}
                fn aux(&mut self, k: u8) -> u8 {{ work_a(k +% 1u8) ^ 0x5Au8 }}
            }}

            on S2 {{
                fn step(&mut self, k: u8) -> u8 {{ work_b(k) }}
                fn aux(&mut self, k: u8) -> u8 {{ work_b(k +% 1u8) ^ 0xA5u8 }}
            }}
        }}

        static mut G_APP: App;

        pub fn main(sel: u8) -> u8 {{
            G_APP = App::new();
            if sel == 0u8 {{
                G_APP.goto(S1);
            }} else {{
                G_APP.goto(S2);
            }}
            G_APP.step(4u8) +% G_APP.aux(5u8)
        }}
    "#
        )
    };

    // First measure Resident end with plenty of room, then sweep `MainRam` end right across
    // the 256 B alignment boundary where Resident growth shrinks the primary window by 256 B.
    let probe_src = build_src(0x2FFF);
    let probe_prog = aun_front::compile_str(0, &probe_src).expect("probe compile");
    let probe_out = aun_z80::compile_z80_with_external_asms(
        &probe_prog,
        &[ext_asm.clone()],
        CompileOptions {
            code_origin: 0x0100,
            ram_base: 0x6000,
            overlay_load_align: 256,
            ..CompileOptions::release()
        },
    )
    .expect("probe link");
    let res_end = 0x0100u16 + probe_out.resident_bin.len() as u16;
    // Place MainRam end so primary budget is around 512 B (2 * 256 B), straddling the
    // 256 B alignment step across +/- 24 B in 4 B increments.
    let boundary_end = res_end + 511;
    for delta in (-24i32..=24i32).step_by(4) {
        let end_addr = (boundary_end as i32 + delta) as u16;
        let src = build_src(end_addr);
        let prog = aun_front::compile_str(0, &src).expect("issue #132 source should compile");
        let out = aun_z80::compile_z80_with_external_asms(
            &prog,
            &[ext_asm.clone()],
            CompileOptions {
                code_origin: 0x0100,
                ram_base: 0x6000,
                overlay_load_align: 256,
                ..CompileOptions::release()
            },
        )
        .unwrap_or_else(|e| {
            panic!("issue #132 failed at MainRam end 0x{end_addr:04X} (delta={delta}):\n{e}")
        });
        for ovl in &out.overlays {
            assert!(
                ovl.origin <= ovl.budget_end
                    && ovl.aligned_size <= (ovl.budget_end - ovl.origin) as usize + 1,
                "overlay {} in {} exceeded budget at MainRam end 0x{end_addr:04X}",
                ovl.state_name,
                ovl.space_name
            );
        }
    }
}

/// Cross-checks the superoptimizer's instruction semantics (`aun_z80::superopt::exec`), which its
/// exhaustive equivalence proofs rely on, against this file's reference Z80 emulator for every
/// modeled instruction form on random register/flag states (documented flag bits only).
#[test]
fn z80_e2e_superopt_semantics_match_reference_emulator() {
    use aun_z80::lir::{LirItem, parse_zilog_to_lir};
    use aun_z80::superopt::{F_DOCUMENTED, State, exec, is_supported};

    let regs = ["a", "b", "c", "d", "e", "h", "l"];
    let imms = ["0x00", "0x01", "0x0F", "0x7F", "0x80", "0xFF", "0x3C"];
    let mut texts: Vec<String> = Vec::new();
    for d in regs {
        for s in regs {
            texts.push(format!("ld {d}, {s}"));
        }
        for n in imms {
            texts.push(format!("ld {d}, {n}"));
        }
        for op in ["inc", "dec", "sla", "sra", "srl", "rl", "rr"] {
            texts.push(format!("{op} {d}"));
        }
        for b in [0, 3, 7] {
            texts.push(format!("set {b}, {d}"));
            texts.push(format!("res {b}, {d}"));
        }
    }
    for op in ["add a,", "adc a,", "sub", "sbc a,", "and", "xor", "or", "cp"] {
        for s in regs.iter().chain(imms.iter()) {
            texts.push(format!("{op} {s}"));
        }
    }
    for t in ["neg", "cpl", "rla", "rra", "rlca", "rrca", "scf", "ccf", "nop", "ex de, hl"] {
        texts.push(t.to_string());
    }
    for rr in ["bc", "de", "hl"] {
        texts.push(format!("add hl, {rr}"));
        texts.push(format!("adc hl, {rr}"));
        texts.push(format!("sbc hl, {rr}"));
        texts.push(format!("inc {rr}"));
        texts.push(format!("dec {rr}"));
        texts.push(format!("ld {rr}, 0x8001"));
    }

    let mut seed: u64 = 0x2545_F491_4F6C_DD1D;
    let mut next = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let mut checked = 0usize;
    for text in &texts {
        let inst = parse_zilog_to_lir(&format!("    {text}\n"))
            .into_iter()
            .find_map(|it| match it {
                LirItem::Inst(i) => Some(i),
                _ => None,
            })
            .unwrap_or_else(|| panic!("`{text}` did not parse"));
        assert!(is_supported(&inst), "`{text}` should be modeled");
        let effects = inst.effects();
        let code = aun_z80::asm::assemble_z80(&format!("    {}\n    halt\n", inst.format_zilog()), 0)
            .unwrap_or_else(|e| panic!("assemble `{text}`: {e}"));
        for _ in 0..400 {
            let r = next().to_le_bytes();
            let init = State { r };
            let mut model = init;
            assert!(exec(&inst, &mut model), "`{text}`");

            let mut cpu = Z80::new();
            let mut hal = MockHal::default();
            cpu.ram[..code.bytes.len()].copy_from_slice(&code.bytes);
            [cpu.a, cpu.f, cpu.b, cpu.c, cpu.d, cpu.e, cpu.h, cpu.l] = r;
            cpu.pc = 0;
            while !cpu.halted {
                cpu.step(&mut hal);
            }
            let got = [cpu.a, cpu.f, cpu.b, cpu.c, cpu.d, cpu.e, cpu.h, cpu.l];
            // Verify the shared effect description against actual machine-code
            // execution, independently of the instruction match in effects().
            for i in 0..8 {
                let written = if i == 1 {
                    effects.flags_written.bits()
                } else if effects.writes.bits() & (1 << i) != 0 {
                    0xff
                } else {
                    0
                };
                let relevant = if i == 1 { F_DOCUMENTED } else { 0xff };
                assert_eq!((r[i] ^ got[i]) & relevant & !written, 0,
                    "undeclared write by `{text}` to register {i}");
                // A non-input bit must not influence any declared output.
                // exec's semantics are cross-checked against the emulator below.
                for bit in 0..8 {
                    let read = if i == 1 {
                        effects.flags_read.bits() & (1 << bit) != 0
                    } else {
                        effects.reads.bits() & (1 << i) != 0
                    };
                    if read || (i == 1 && F_DOCUMENTED & (1 << bit) == 0) {
                        continue;
                    }
                    let mut alternate = init;
                    alternate.r[i] ^= 1 << bit;
                    assert!(exec(&inst, &mut alternate));
                    for j in 0..8 {
                        let output = if j == 1 {
                            effects.flags_written.bits()
                        } else if effects.writes.bits() & (1 << j) != 0 {
                            0xff
                        } else {
                            0
                        };
                        assert_eq!((alternate.r[j] ^ model.r[j]) & output, 0,
                            "undeclared input to `{text}`: register {i}, bit {bit}, output {j}");
                    }
                }
            }
            for i in 0..8 {
                let mask = if i == 1 { F_DOCUMENTED } else { 0xFF };
                assert_eq!(
                    model.r[i] & mask,
                    got[i] & mask,
                    "`{text}` reg #{i} from {init:?}: model {:?} vs emulator {got:?}",
                    model.r
                );
            }
            checked += 1;
        }
    }
    assert!(checked > 100_000, "checked {checked} cases");
}

#[test]
fn z80_e2e_issue76_saturating_ops_clamp_on_every_width() {
    // (aun type, zero literal, bytes, signed, fraction bits)
    const TYPES: &[(&str, &str, usize, bool, u32)] = &[
        ("u8", "0u8", 1, false, 0),
        ("i8", "0i8", 1, true, 0),
        ("u16", "0u16", 2, false, 0),
        ("i16", "0i16", 2, true, 0),
        ("u32", "0u32", 4, false, 0),
        ("i32", "0i32", 4, true, 0),
        ("fixed<u8, 4>", "0.0", 1, false, 4),
        ("fixed<i8, 4>", "0.0", 1, true, 4),
        ("fixed<u16, 8>", "0.0", 2, false, 8),
        ("q8_8", "0.0q8_8", 2, true, 8),
        ("q10_6", "0.0q10_6", 2, true, 6),
        ("fixed<u32, 16>", "0.0", 4, false, 16),
        ("fixed<i32, 16>", "0.0", 4, true, 16),
    ];
    const OPS: &[&str] = &["+|", "-|", "*|"];

    // Constant right-hand sides: (type index, literal, raw value)
    const CONSTS: &[(usize, &str, i64)] = &[
        (0, "1u8", 1),
        (0, "7u8", 7),
        (1, "3i8", 3),
        (1, "-5i8", -5),
        (2, "1u16", 1),
        (2, "1000u16", 1000),
        (3, "3i16", 3),
        (3, "-300i16", -300),
        (4, "300u32", 300),
        (4, "100000u32", 100_000),
        (5, "300i32", 300),
        (5, "-100000i32", -100_000),
        (9, "1.5q8_8", 384),
        (9, "-3.0q8_8", -768),
        (10, "4.0q10_6", 256),
    ];

    let expected = |ti: usize, op: &str, a: i64, b: i64| -> i64 {
        let (_, _, bytes, signed, frac) = TYPES[ti];
        let bits = 8 * bytes as u32;
        let (min, max) = if signed {
            (-(1i128 << (bits - 1)), (1i128 << (bits - 1)) - 1)
        } else {
            (0, (1i128 << bits) - 1)
        };
        let raw = match op {
            "+|" => a as i128 + b as i128,
            "-|" => a as i128 - b as i128,
            _ => (a as i128 * b as i128) >> frac,
        };
        raw.clamp(min, max) as i64
    };

    let mut src = String::new();
    let mut main_body = String::new();
    // (function name, type index, op, constant rhs)
    let mut cases: Vec<(String, usize, &str, Option<i64>)> = Vec::new();
    for (ti, &(ty, zero, ..)) in TYPES.iter().enumerate() {
        for g in ["A", "B", "R", "R2", "RA", "RB"] {
            src.push_str(&format!("static mut {g}{ti}: {ty} = {zero};\n"));
        }
        for (oi, &op) in OPS.iter().enumerate() {
            // Nonzero-fraction fixed32 multiplication is explicitly unsupported on Z80.
            if op == "*|" && TYPES[ti].2 == 4 && TYPES[ti].4 > 0 {
                continue;
            }
            let name = format!("op{ti}_{oi}");
            src.push_str(&format!("pub fn {name}() {{ R{ti} = A{ti} {op} B{ti}; }}\n"));
            main_body.push_str(&format!("{name}();\n"));
            cases.push((name, ti, op, None));

            // Operands stay live across the operation and a surrounding loop counter.
            let name = format!("live{ti}_{oi}");
            src.push_str(&format!(
                "pub fn {name}() {{ let a: {ty} = A{ti}; let b: {ty} = B{ti}; \
                 for _i in 0u8..3u8 {{ R{ti} = a {op} b; R2{ti} = a {op} b; }} \
                 RA{ti} = a; RB{ti} = b; }}\n"
            ));
            main_body.push_str(&format!("{name}();\n"));
            cases.push((name, ti, op, None));
        }
    }
    for (ci, &(ti, lit, raw)) in CONSTS.iter().enumerate() {
        for (oi, &op) in OPS.iter().enumerate() {
            let name = format!("k{ci}_{oi}");
            src.push_str(&format!("pub fn {name}() {{ R{ti} = A{ti} {op} {lit}; }}\n"));
            main_body.push_str(&format!("{name}();\n"));
            cases.push((name, ti, op, Some(raw)));
        }
    }
    src.push_str(&format!("pub fn main() {{\n{main_body}}}\n"));

    let prog = aun_front::compile_str(0, &src).expect("front");
    aun_ir::verify::verify_program(&prog).expect("verify");

    let values = |ti: usize| -> Vec<i64> {
        let (_, _, bytes, signed, _) = TYPES[ti];
        let bits = 8 * bytes as u32;
        let mask = (1u64 << bits) - 1;
        let mut raw: Vec<u64> = vec![
            0, 1, 2, 3, 15, 16, 100, 127, 128, 181, 182, 255, 256, 300, 0x7FFF, 0x8000, 0xFFFF,
            0x1_0000, 100_000, 46_340, 46_341, 0x7FFF_FFFF, 0x8000_0000, 0x8000_0001,
            0xFFFF_0000, 0xFFFF_FFFF,
        ];
        raw.extend([1u64, 3, 300, 100_000].map(|v| 0u64.wrapping_sub(v)));
        raw.push(1u64 << (bits - 1));
        raw.push((1u64 << (bits - 1)) - 1);
        let mut out: Vec<i64> = raw
            .into_iter()
            .map(|v| {
                let v = v & mask;
                if signed && (v >> (bits - 1)) != 0 {
                    v as i64 - (1i64 << bits)
                } else {
                    v as i64
                }
            })
            .collect();
        out.sort_unstable();
        out.dedup();
        out
    };

    for (label, opts) in [("debug", CompileOptions::debug()), ("release", CompileOptions::release())] {
        let out = aun_z80::compile_z80_with_options(&prog, &[], opts).expect("compile_z80");
        let addr_of = |name: String| -> u16 {
            out.globals
                .iter()
                .find(|g| g.name == name)
                .unwrap_or_else(|| panic!("missing global {name}"))
                .addr
        };
        let mut cpu = Z80::new();
        let mut hal = MockHal::default();
        cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
            .copy_from_slice(&out.resident_bin);

        let mut failures: Vec<String> = Vec::new();
        for (name, ti, op, konst) in &cases {
            let (ty, _, bytes, signed, _) = TYPES[*ti];
            let entry = *out.symbols.get(name.as_str()).unwrap_or_else(|| panic!("missing {name}"));
            let write = |cpu: &mut Z80, addr: u16, v: i64| {
                for i in 0..bytes {
                    cpu.write8(addr + i as u16, (v >> (8 * i)) as u8);
                }
            };
            let read = |cpu: &Z80, addr: u16| -> i64 {
                let mut v = 0i64;
                for i in 0..bytes {
                    v |= (cpu.ram[addr as usize + i] as i64) << (8 * i);
                }
                if signed && (v >> (8 * bytes - 1)) != 0 {
                    v -= 1i64 << (8 * bytes);
                }
                v
            };
            let rhs_values = konst.map_or_else(|| values(*ti), |k| vec![k]);
            'pairs: for a in values(*ti) {
                for &b in &rhs_values {
                    write(&mut cpu, addr_of(format!("A{ti}")), a);
                    write(&mut cpu, addr_of(format!("B{ti}")), b);
                    cpu.sp = 0xF000;
                    cpu.write8(0xFFFF, 0x76);
                    cpu.push16(0xFFFF);
                    cpu.pc = entry;
                    cpu.halted = false;
                    cpu.steps = 0;
                    while !cpu.halted {
                        assert!(cpu.steps < 100_000, "timeout in {name}");
                        cpu.step(&mut hal);
                    }
                    assert_eq!(cpu.sp, 0xF000, "stack imbalance in {name}");
                    let want = expected(*ti, op, a, b);
                    let mut got = vec![("R", read(&cpu, addr_of(format!("R{ti}"))), want)];
                    if name.starts_with("live") {
                        got.push(("R2", read(&cpu, addr_of(format!("R2{ti}"))), want));
                        got.push(("RA", read(&cpu, addr_of(format!("RA{ti}"))), a));
                        got.push(("RB", read(&cpu, addr_of(format!("RB{ti}"))), b));
                    }
                    if let Some((which, g, w)) = got.into_iter().find(|(_, g, w)| g != w) {
                        failures.push(format!("{name} [{ty}] {a} {op} {b}: {which} = {g}, want {w}"));
                        break 'pairs;
                    }
                }
            }
        }
        assert!(failures.is_empty(), "{label} mismatches:\n{}", failures.join("\n"));
    }
}

#[test]
fn z80_e2e_saturating_mul_helpers_stay_within_static_stack_depth() {
    for ty in ["u8", "i8", "u16", "i16", "u32", "i32"] {
        let src = format!(
            "static mut A: {ty} = 0{ty};\nstatic mut B: {ty} = 0{ty};\n\
             pub fn main() {{ A = A *| B; }}\n"
        );
        let prog = aun_front::compile_str(0, &src).expect("front");
        let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
            .expect("compile_z80");
        let mut cpu = Z80::new();
        let mut hal = MockHal::default();
        cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
            .copy_from_slice(&out.resident_bin);
        // All-ones operands (-1 when signed) take the sign-negating paths of the helpers.
        for g in &out.globals {
            for i in 0..g.size {
                cpu.write8(g.addr + i, 0xFF);
            }
        }
        cpu.sp = 0xF000;
        cpu.write8(0xFFFF, 0x76);
        cpu.push16(0xFFFF);
        cpu.pc = *out.symbols.get("main").expect("main");
        let mut min_sp = cpu.sp;
        while !cpu.halted {
            assert!(cpu.steps < 100_000, "timeout ({ty})");
            cpu.step(&mut hal);
            if !cpu.halted {
                min_sp = min_sp.min(cpu.sp);
            }
        }
        let used = 0xF000 - min_sp;
        assert!(
            used <= out.max_stack_bytes.expect("complete final-code stack bound"),
            "{ty}: `*|` used {used} stack bytes, static bound is {}",
            out.max_stack_bytes.expect("complete final-code stack bound")
        );
    }
}

#[test]
fn z80_e2e_issue81_bc_pointer_survives_third_argument_load() {
    // HI sums to 6 and LO to 15; each callee also adds its integer arguments into `S`.
    let head = "struct Sp { trk: u8, sec: u8, nsec: u8 }\n\
        struct Cfg { col: u8, row: u16 }\n\
        const HI: Sp = Sp { trk: 1u8, sec: 2u8, nsec: 3u8 };\n\
        const LO: Sp = Sp { trk: 4u8, sec: 5u8, nsec: 6u8 };\n\
        const ARR: [Sp; 2] = [Sp { trk: 1u8, sec: 2u8, nsec: 3u8 }, Sp { trk: 4u8, sec: 5u8, nsec: 6u8 }];\n\
        static mut S: u16 = 0u16;\n\
        static mut F: u8 = 0u8;\n\
        static mut CFG: Cfg = Cfg { col: 0u8, row: 0u16 };\n\
        fn sum(p: &Sp) -> u16 { (p.trk as u16) +% (p.sec as u16) +% (p.nsec as u16) }\n";
    // (label, program body, `S` for F = 1, `S` for F = 0)
    let cases: &[(&str, &str, u16, u16)] = &[
        (
            "ref, u8, u8",
            "#[inline(never)] fn f(p: &Sp, a: u8, b: u8) { S = sum(p) +% (a as u16) +% (b as u16); }\n\
             pub fn main() { let c: bool = F != 0u8; f(if c { &HI } else { &LO }, 2u8, 20u8); }",
            28,
            37,
        ),
        (
            "ref, u8, u16",
            "#[inline(never)] fn f(p: &Sp, a: u8, b: u16) { S = sum(p) +% (a as u16) +% b; }\n\
             pub fn main() { let c: bool = F != 0u8; f(if c { &HI } else { &LO }, 2u8, 20u16); }",
            28,
            37,
        ),
        (
            "u8, ref, u8",
            "#[inline(never)] fn f(a: u8, p: &Sp, b: u8) { S = sum(p) +% (a as u16) +% (b as u16); }\n\
             pub fn main() { let c: bool = F != 0u8; f(2u8, if c { &HI } else { &LO }, 20u8); }",
            28,
            37,
        ),
        (
            "loop element pointer",
            "#[inline(never)] fn f(p: &Sp, a: u8, b: u8) { S = S +% sum(p) +% (a as u16) +% (b as u16); }\n\
             pub fn main() { S = 0u16; for i in 0u16..2u16 { let p: &Sp = &ARR[i]; f(p, 2u8, 20u8); f(p, 0u8, F); } }",
            88,
            86,
        ),
        (
            "caller holds its own pointer in IX",
            "#[inline(never)] fn f(p: &Sp, a: u8, b: u8) { S = S +% sum(p) +% (a as u16) +% (b as u16); }\n\
             #[inline(never)] fn g(cfg: &Cfg) { let c: bool = F != 0u8; f(if c { &HI } else { &LO }, 2u8, cfg.col); S = S +% cfg.row; }\n\
             pub fn main() { S = 0u16; CFG.col = 20u8; CFG.row = 100u16; g(&CFG); }",
            128,
            137,
        ),
    ];

    for &(label, body, want_set, want_clear) in cases {
        let prog = aun_front::compile_str(0, &format!("{head}{body}")).expect("front");
        for (mode, opts) in [("debug", CompileOptions::debug()), ("release", CompileOptions::release())] {
            let out = aun_z80::compile_z80_with_options(&prog, &[], opts).expect("compile_z80");
            let addr = |name: &str| out.globals.iter().find(|g| g.name == name).unwrap().addr;
            // A caller with its own `IX` must exchange, not reload, to keep it on the stack.
            if label == "caller holds its own pointer in IX" {
                assert!(
                    out.asm_listing.contains("ex (sp), ix"),
                    "expected `ex (sp), ix` [{mode}]\n{}",
                    out.asm_listing
                );
            }
            for (flag, want) in [(1u8, want_set), (0u8, want_clear)] {
                let mut cpu = Z80::new();
                let mut hal = MockHal::default();
                cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
                    .copy_from_slice(&out.resident_bin);
                cpu.write8(addr("F"), flag);
                cpu.sp = 0xF000;
                cpu.write8(0xFFFF, 0x76);
                cpu.push16(0xFFFF);
                cpu.pc = out.symbols["main"];
                while !cpu.halted {
                    assert!(cpu.steps < 100_000, "timeout: {label} [{mode}]");
                    cpu.step(&mut hal);
                }
                assert_eq!(cpu.sp, 0xF000, "stack imbalance: {label} [{mode}]");
                let s = addr("S") as usize;
                let got = u16::from_le_bytes([cpu.ram[s], cpu.ram[s + 1]]);
                assert_eq!(got, want, "{label} [{mode}] F={flag}\n{}", out.asm_listing);
            }
        }
    }
}

#[test]
fn z80_e2e_issue87_budget_bounds_compiler_generated_loops() {
    // (label, per-site declarations, body). `@` is the site number. With four identical sites
    // the outliner moves the loop counter setup into a shared helper; a single site keeps it.
    let cases: &[(&str, &str, &str)] = &[
        ("u16 mul", "static mut A@: u16 = 0u16; static mut B@: u16 = 0u16;", "A@ = A@ *% B@;"),
        ("u16 x u8 mul", "static mut A@: u16 = 0u16; static mut B@: u8 = 0u8; static mut R@: u32 = 0u32;",
         "R@ = (A@ as u32) *% (B@ as u32);"),
        ("fixed div, frac 5", "static mut A@: fixed<i16, 5> = 1.0;", "A@ = A@ / A@;"),
        ("fixed div, frac 11", "static mut A@: fixed<i16, 11> = 1.0;", "A@ = A@ / A@;"),
        ("u32 shl 13", "static mut A@: u32 = 0u32;", "A@ = A@ << 13u32;"),
        ("u8 shl variable", "static mut A@: u8 = 0u8; static mut N@: u8 = 0u8;", "A@ = A@ << N@;"),
        ("u16 shr variable", "static mut A@: u16 = 0u16; static mut N@: u16 = 0u16;", "A@ = A@ >> N@;"),
        ("u32 shl variable", "static mut A@: u32 = 0u32; static mut N@: u32 = 0u32;", "A@ = A@ << N@;"),
    ];
    let source = |decls: &str, body: &str, sites: usize| -> String {
        let mut src = String::new();
        for i in 1..=sites {
            src.push_str(&format!(
                "{}\n#[inline(never)]\n#[budget(60000T)]\nfn f{i}() {{ {} }}\n",
                decls.replace('@', &i.to_string()),
                body.replace('@', &i.to_string())
            ));
        }
        let calls: String = (1..=sites).map(|i| format!("f{i}(); ")).collect();
        src.push_str(&format!("pub fn main() {{ {calls}}}\n"));
        src
    };
    for &(label, decls, body) in cases {
        let prog = aun_front::compile_str(0, &source(decls, body, 4)).expect("front");
        let single = aun_front::compile_str(0, &source(decls, body, 1)).expect("front");
        for (mode, opts) in [("debug", CompileOptions::debug()), ("release", CompileOptions::release())] {
            let out = aun_z80::compile_z80_with_options(&prog, &[], opts)
                .unwrap_or_else(|e| panic!("{label} [{mode}]: {e}"));
            let mut cpu = Z80::new();
            let mut hal = MockHal::default();
            cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
                .copy_from_slice(&out.resident_bin);
            // All-ones operands: every multiplier bit set, and the largest shift count.
            for g in &out.globals {
                for i in 0..g.size {
                    cpu.write8(g.addr + i, 0xFF);
                }
            }
            cpu.sp = 0xF000;
            cpu.write8(0xFFFF, 0x76);
            cpu.push16(0xFFFF);
            cpu.pc = out.symbols["f1"];
            while !cpu.halted {
                assert!(cpu.steps < 100_000, "timeout: {label} [{mode}]");
                cpu.step(&mut hal);
            }
            // The trailing HALT sentinel is not part of `f1`.
            let measured = cpu.tstates - 4;
            let bound = u64::from(out.fn_wcet_tstates["f1"]);
            assert!(measured <= bound, "{label} [{mode}]: measured {measured} T > bound {bound} T");
            // Outlining may only add its own call and return overhead to the bound.
            let (_, single_opts) = [
                ("debug", CompileOptions::debug()),
                ("release", CompileOptions::release()),
            ]
            .into_iter()
            .find(|(m, _)| *m == mode)
            .unwrap();
            let one = aun_z80::compile_z80_with_options(&single, &[], single_opts)
                .unwrap_or_else(|e| panic!("{label} [{mode}] single: {e}"));
            let one_bound = u64::from(one.fn_wcet_tstates["f1"]);
            // Debug arithmetic guards add further outlining opportunities and calls.
            let outline_allowance = if mode == "debug" { 600 } else { 120 };
            assert!(
                bound >= one_bound && bound <= one_bound + outline_allowance,
                "{label} [{mode}]: bound {bound} T with shared helpers, {one_bound} T without"
            );
        }
    }
}

#[test]
fn z80_e2e_issue87_budget_bounds_pool_scan_loops() {
    // Capacities on both sides of the single-byte bitmap specialization.
    for cap in [4u16, 8, 16, 20] {
        let src = format!(
            "struct E {{ v: u8 }}\nstatic mut P: Pool<E, {cap}>;\n\
             #[inline(never)]\n#[budget(60000T)]\n\
             fn f() {{ let h: Handle<E> = P.alloc(E {{ v: 1u8 }}); {{ let e: &mut E = P.get_mut(h); e.v = 2u8; }} P.free(h); }}\n\
             pub fn main() {{ f(); }}\n"
        );
        let prog = aun_front::compile_str(0, &src).expect("front");
        for (mode, opts) in [("debug", CompileOptions::debug()), ("release", CompileOptions::release())] {
            let out = aun_z80::compile_z80_with_options(&prog, &[], opts)
                .unwrap_or_else(|e| panic!("cap {cap} [{mode}]: {e}"));
            let mut cpu = Z80::new();
            let mut hal = MockHal::default();
            cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
                .copy_from_slice(&out.resident_bin);
            // Every slot but the last is taken, so the scan runs its full length. The alive
            // bitmap follows the `cap` one-byte elements.
            let pool = out.globals.iter().find(|g| g.name == "P").unwrap().addr;
            for slot in 0..cap - 1 {
                let byte = pool + cap + slot / 8;
                let v = cpu.ram[byte as usize] | (1 << (slot % 8));
                cpu.write8(byte, v);
            }
            cpu.sp = 0xF000;
            cpu.write8(0xFFFF, 0x76);
            cpu.push16(0xFFFF);
            cpu.pc = out.symbols["f"];
            while !cpu.halted {
                assert!(cpu.steps < 100_000, "timeout: cap {cap} [{mode}]");
                cpu.step(&mut hal);
            }
            assert_eq!(cpu.sp, 0xF000, "stack imbalance: cap {cap} [{mode}]");
            assert_eq!(cpu.ram[(pool + cap - 1) as usize], 2, "last slot not used: cap {cap} [{mode}]");
            let measured = cpu.tstates - 4;
            let bound = u64::from(out.fn_wcet_tstates["f"]);
            assert!(measured <= bound, "cap {cap} [{mode}]: measured {measured} T > bound {bound} T");
            // Loose upper limit: catches a scan bounded far above the capacity.
            assert!(
                bound <= measured * 2,
                "cap {cap} [{mode}]: bound {bound} T is far above the measured {measured} T"
            );
        }
    }
}

#[test]
fn z80_e2e_issue84_interrupt_preserves_iy() {
    for (ty, zero, op, helper, a, b, expected) in [
        ("u32", "0u32", "*%", "__aun_mul32", 7u32, 9u32, 63u32),
        ("u32", "0u32", "/", "__aun_udiv32", 81, 9, 9),
        ("i32", "0i32", "/", "__aun_sdiv32", (-81i32) as u32, 9, (-9i32) as u32),
    ] {
        let src = format!(r#"
            target t : z80 {{
                space MainRam @ 0x0100..0x7FFF;
                stack MainStack @ 0x7E00..0x7FFF;
                interrupt_controller Pic {{
                    disable => asm!("di");
                    enable => asm!("ei");
                    source Vrtc @ im2(0x7D00);
                }}
            }}
            #[owned_by(Vrtc)] static mut A: {ty} = {zero};
            #[owned_by(Vrtc)] static mut B: {ty} = {zero};
            #[owned_by(Vrtc)] static mut R: {ty} = {zero};
            #[interrupt(Vrtc)] fn on_vrtc() {{ R = A {op} B; }}
            pub fn main() {{}}
        "#);
        let prog = aun_front::compile_str(0, &src).expect("front");
        for opts in [CompileOptions::debug(), CompileOptions::release()] {
            let out = aun_z80::compile_z80_with_options(&prog, &[], opts).expect("z80");
            assert!(out.asm_listing.contains(&format!("call {helper}")));
            let mut cpu = Z80::new();
            let mut hal = MockHal::default();
            cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
                .copy_from_slice(&out.resident_bin);
            let addr = |name: &str| out.globals.iter().find(|g| g.name == name).unwrap().addr as usize;
            cpu.ram[addr("A")..addr("A") + 4].copy_from_slice(&a.to_le_bytes());
            cpu.ram[addr("B")..addr("B") + 4].copy_from_slice(&b.to_le_bytes());
            cpu.iy = 0x1234;
            cpu.ix = 0x5678;
            cpu.set_bc(0xABCD);
            cpu.set_de(0x9876);
            cpu.a = 0x42;
            cpu.f = 0xA5;
            cpu.call(&mut hal, out.symbols["on_vrtc"], 0xFEDC, 100_000);
            assert_eq!(cpu.iy, 0x1234, "{ty} {op}: ISR must restore IY");
            assert_eq!(cpu.ix, 0x5678);
            assert_eq!(cpu.bc(), 0xABCD);
            assert_eq!(cpu.de(), 0x9876);
            assert_eq!(cpu.hl(), 0xFEDC);
            assert_eq!(cpu.a, 0x42);
            assert_eq!(cpu.f, 0xA5);
            assert_eq!(cpu.sp, 0xF000);
            assert!(cpu.iff1);
            assert_eq!(&cpu.ram[addr("R")..addr("R") + 4], &expected.to_le_bytes());
        }
    }
}

#[test]
fn z80_e2e_issue88_sdasz80_enforces_cycle_and_stack_budgets() {
    let cycles = r#"
        static mut A: u16 = 0u16;
        #[budget(10T)]
        pub fn f() { A = A +% 1u16; A = A +% A; }
        pub fn main() { f(); }
    "#;
    let unbounded = r#"
        static mut A: u8 = 0u8;
        #[budget(10000T)]
        pub fn f() { while A != 0u8 { A = A -% 1u8; } }
        pub fn main() { f(); }
    "#;
    let stack = r#"
        target t : z80 {
            space MainRam @ 0x0100..0x7FFF;
            stack MainStack @ 0x7FFC..0x7FFF;
        }
        static mut A: u8 = 0u8;
        #[inline(never)] fn d() { A = A +% 1u8; }
        #[inline(never)] fn c() { d(); d(); A = A +% 1u8; }
        #[inline(never)] fn b() { c(); c(); A = A +% 1u8; }
        #[inline(never)] fn a() { b(); b(); A = A +% 1u8; }
        pub fn main() { a(); }
    "#;
    for (src, diagnostic) in [
        (cycles, "exceeds cycle budget"),
        (unbounded, "contains unbounded loop"),
        (stack, "exceeds stack `MainStack` budget (4 bytes)"),
    ] {
        let prog = aun_front::compile_str(0, src).expect("front");
        for opts in [CompileOptions::debug(), CompileOptions::release()] {
            let bin_err = aun_z80::compile_z80_with_options(&prog, &[], opts.clone()).unwrap_err();
            assert!(bin_err.contains(diagnostic), "bin: {bin_err}");
            let err = compile_z80_sdasz80("budget", &prog, opts).unwrap_err();
            assert!(err.contains(diagnostic), "sdasz80: {err}");
        }
    }
    // Accept sufficiently large limits as well as rejecting small ones.
    for src in [cycles.replace("10T", "10000T"), stack.replace("0x7FFC", "0x7F00")] {
        let prog = aun_front::compile_str(0, &src).expect("front");
        compile_z80_sdasz80("budget_ok", &prog, CompileOptions::release()).expect("adequate budget");
    }
}

#[test]
fn z80_e2e_issue88_sdasz80_requires_external_budget_contracts() {
    let source = |attr: &str, budget: u32| format!(r#"
        extern "asm" {{ {attr} fn ext(); }}
        #[budget({budget}T)] pub fn f() {{ ext(); }}
        pub fn main() {{ f(); }}
    "#);
    for attr in ["", "#[max_iters(8)]"] {
        let prog = aun_front::compile_str(0, &source(attr, 10000)).expect("front");
        let err = compile_z80_sdasz80("unknown", &prog, CompileOptions::release()).unwrap_err();
        assert!(err.contains("supply #[wcet(...)]"), "{err}");
    }
    let prog = aun_front::compile_str(0, &source("#[wcet(1200T)]", 100)).expect("front");
    let err = compile_z80_sdasz80("tight", &prog, CompileOptions::release()).unwrap_err();
    assert!(err.contains("exceeds cycle budget"), "{err}");
    let prog = aun_front::compile_str(0, &source("#[wcet(1200T)]", 2000)).expect("front");
    compile_z80_sdasz80("contract", &prog, CompileOptions::release()).expect("WCET contract");
    // An unavailable external body must not make a declared stack limit look verified.
    let src = format!(r#"
        target t : z80 {{
            space MainRam @ 0x0100..0x7FFF;
            stack MainStack @ 0x7E00..0x7FFF;
        }}
        {}
    "#, source("#[wcet(1200T)]", 2000));
    let prog = aun_front::compile_str(0, &src).expect("front");
    let (_, _, stack) = compile_z80_sdasz80("unknown_stack", &prog, CompileOptions::release()).unwrap();
    assert!(stack.max_stack_bytes.is_none());
    assert!(stack.unknowns.iter().any(|unknown| unknown.symbol == "ext"));
    // Without a declared budget, external assembly remains usable without a contract.
    let prog = aun_front::compile_str(0, "extern \"asm\" { fn ext(); } pub fn main() { ext(); }")
        .expect("front");
    compile_z80_sdasz80("no_budget", &prog, CompileOptions::release()).expect("no budget");
}

#[test]
fn z80_e2e_issue85_runtime_arithmetic_stays_within_static_stack_depth() {
    let mut cases = Vec::new();
    for ty in ["u8", "i8", "u16", "i16", "u32", "i32"] {
        for op in ["*%", "/", "%"] {
            cases.push((ty.to_string(), format!("0{ty}"), format!("A {op} B")));
        }
    }
    for ty in ["fixed<u8, 4>", "fixed<i8, 4>", "fixed<u16, 8>", "fixed<i16, 8>"] {
        for op in ["*%", "/"] {
            cases.push((ty.to_string(), "0.0".to_string(), format!("A {op} B")));
        }
    }
    for ty in ["u16", "i16"] {
        let wide = if ty == "u16" { "u32" } else { "i32" };
        cases.push((ty.to_string(), format!("0{ty}"), format!("((A as {wide}) *% (B as {wide})) as {ty}")));
    }
    for (ty, zero, expression) in cases {
        let src = format!("static mut A: {ty} = {zero}; static mut B: {ty} = {zero}; pub fn main() {{ A = {expression}; }}");
        let prog = aun_front::compile_str(0, &src).expect("front");
        for opts in [CompileOptions::debug(), CompileOptions::release()] {
            let out = aun_z80::compile_z80_with_options(&prog, &[], opts).expect("z80");
            let mut cpu = Z80::new();
            let mut hal = MockHal::default();
            cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
                .copy_from_slice(&out.resident_bin);
            for g in &out.globals {
                for i in 0..g.size { cpu.write8(g.addr + i, 0xFF); }
            }
            cpu.sp = 0xF000;
            cpu.write8(0xFFFF, 0x76);
            cpu.push16(0xFFFF);
            cpu.pc = out.symbols["main"];
            let mut min_sp = cpu.sp;
            while !cpu.halted {
                assert!(cpu.steps < 100_000, "{ty}: {expression} timed out");
                cpu.step(&mut hal);
                if !cpu.halted { min_sp = min_sp.min(cpu.sp); }
            }
            let used = 0xF000 - min_sp;
            assert!(used <= out.max_stack_bytes.expect("complete final-code stack bound"),
                "{ty}: {expression} used {used} bytes, bound {}", out.max_stack_bytes.expect("complete final-code stack bound"));
        }
    }
}

#[test]
fn z80_e2e_issue85_helper_stack_overflow_is_rejected_in_both_formats() {
    let src = r#"
        target t : z80 {
            space MainRam @ 0x0100..0x7FFF;
            stack MainStack @ 0x7FF8..0x7FFF;
        }
        static mut A: u32 = 0u32;
        static mut B: u32 = 0u32;
        pub fn main() { A = A *% B; }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front");
    let bin_err = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release()).unwrap_err();
    let sdas_err = compile_z80_sdasz80("stack", &prog, CompileOptions::release()).unwrap_err();
    for err in [bin_err, sdas_err] {
        assert!(err.contains("exceeds stack `MainStack` budget (8 bytes)"), "{err}");
    }
}

#[test]
fn z80_e2e_issue82_rejects_unimplemented_fixed32_mul_and_div() {
    for base in ["i32", "u32"] {
        for frac in [1, 16, 31] {
            for op in ["*", "*%", "*|", "/"] {
                for rhs in ["B", "0.0"] {
                    let src = format!("static mut A: fixed<{base}, {frac}> = 0.0; static mut B: fixed<{base}, {frac}> = 0.0; pub fn main() {{ A = A {op} {rhs}; }}");
                    let prog = aun_front::compile_str(0, &src).expect("front");
                    for opts in [CompileOptions::debug(), CompileOptions::release()] {
                        let bin_err = aun_z80::compile_z80_with_options(&prog, &[], opts.clone()).unwrap_err();
                        let sdas_err = compile_z80_sdasz80("fixed32", &prog, opts).unwrap_err();
                        for err in [bin_err, sdas_err] {
                            assert!(err.contains("64-bit intermediate is required"), "{err}");
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn z80_e2e_issue89_arithmetic_traps_match_wide_integer_model() {
    // Exercise dynamic operands so neither constant folding nor host evaluation
    // can hide target checks. Record traps before running the panic handler.
    for (ty, zero, bytes, signed, frac) in [
        ("u8", "0u8", 1usize, false, 0u32), ("i8", "0i8", 1, true, 0),
        ("u16", "0u16", 2, false, 0), ("i16", "0i16", 2, true, 0),
        ("u32", "0u32", 4, false, 0), ("i32", "0i32", 4, true, 0),
        ("fixed<u8, 4>", "0.0", 1, false, 4), ("fixed<i8, 4>", "0.0", 1, true, 4),
        ("fixed<u16, 8>", "0.0", 2, false, 8), ("fixed<i16, 8>", "0.0", 2, true, 8),
        ("fixed<u32, 16>", "0.0", 4, false, 16), ("fixed<i32, 16>", "0.0", 4, true, 16),
    ] {
        let bits = bytes * 8;
        let min = if signed { -(1i64 << (bits - 1)) } else { 0 };
        let max = if signed { (1i64 << (bits - 1)) - 1 } else { (1i64 << bits) - 1 };
        let mut values = vec![min, min + 1, max, max - 1, 0, 1, 2, 3, 7, 8, 15, 16, 31, 32, 63, 64, 100];
        if bytes > 1 { values.extend([255, 256, 257]); }
        if signed { values.extend([-1, -2, -3, -7, -16]); }
        values.retain(|&v| v >= min && v <= max);
        values.sort_unstable(); values.dedup();
        let mut ops = vec!["+", "-", "*", "/", "%", "<<", ">>"];
        if bytes == 4 && frac > 0 { ops.retain(|op| !["*", "/"].contains(op)); }
        // Fixed-point shift counts are not part of the source language.
        if frac > 0 { ops.retain(|op| !["<<", ">>", "%"].contains(op)); }
        let mut src = format!("static mut A: {ty} = {zero}; static mut B: {ty} = {zero}; static mut R: {ty} = {zero};\n");
        for (i, op) in ops.iter().enumerate() {
            src.push_str(&format!("pub fn op{i}() {{ R = A {op} B; }}\n"));
        }
        if signed { src.push_str("pub fn neg() { R = -A; }\n"); }
        let prog = aun_front::compile_str(0, &src).expect("front");
        for opts in [CompileOptions::debug(), CompileOptions { check_overflow: true, ..CompileOptions::release() }] {
            let out = aun_z80::compile_z80_with_options(&prog, &[], opts).unwrap_or_else(|e| panic!("{ty}: {e}"));
            let addr = |name: &str| out.globals.iter().find(|g| g.name == name).unwrap().addr;
            let mut cpu = Z80::new();
            let mut hal = MockHal::default();
            cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
                .copy_from_slice(&out.resident_bin);
            let mut run = |entry: &str, a: i64, b: i64| -> (Option<u8>, i64) {
                for (name, value) in [("A", a), ("B", b)] {
                    for i in 0..bytes { cpu.write8(addr(name) + i as u16, (value >> (i * 8)) as u8); }
                }
                cpu.sp = 0xF000; cpu.write8(0xFFFF, 0x76); cpu.push16(0xFFFF);
                cpu.pc = out.symbols[entry]; cpu.halted = false;
                let start = cpu.steps;
                let mut min_sp = cpu.sp;
                while !cpu.halted && cpu.pc != out.symbols["__aun_panic"] {
                    assert!(cpu.steps - start < 100_000, "{ty} {entry} timeout");
                    cpu.step(&mut hal);
                    if !cpu.halted { min_sp = min_sp.min(cpu.sp); }
                }
                assert!(0xF000 - min_sp <= out.max_stack_bytes.expect("complete final-code stack bound"),
                    "{ty} {entry}: checks exceed static stack bound");
                let trap = (!cpu.halted).then_some(cpu.a);
                if trap.is_some() {
                    let f = prog.functions.iter().find(|f| f.name == entry).unwrap();
                    let site = f.blocks.iter().flat_map(|b| &b.insts).find_map(|i| match i {
                        aun_ir::IrInst::BinOp { site_id, .. } | aun_ir::IrInst::UnOp { site_id, .. } => Some(*site_id),
                        _ => None,
                    }).unwrap();
                    assert_eq!(cpu.hl(), site, "{ty} {entry}: panic site");
                }
                let mut result = 0i64;
                for i in 0..bytes { result |= i64::from(cpu.read8(addr("R") + i as u16)) << (8 * i); }
                if signed && result & (1i64 << (bits - 1)) != 0 { result -= 1i64 << bits; }
                (trap, result)
            };
            for (i, &op) in ops.iter().enumerate() {
                for &a in &values { for &b in &values {
                    let raw = match op {
                        "+" => Some(a as i128 + b as i128), "-" => Some(a as i128 - b as i128),
                        "*" => Some((a as i128 * b as i128) >> frac),
                        "/" if b != 0 => Some(((a as i128) << frac) / b as i128),
                        "%" if b != 0 => Some(a as i128 % b as i128),
                        _ => None,
                    };
                    let trap = if ["/", "%"].contains(&op) && b == 0 { Some(5) }
                        else if ["<<", ">>"].contains(&op) {
                            if b < 0 || b >= bits as i64 { Some(4) } else { None }
                        } else if raw.is_some_and(|r| r < min as i128 || r > max as i128) { Some(4) }
                        else { None };
                    let (actual, result) = run(&format!("op{i}"), a, b);
                    assert_eq!(actual, trap, "{ty}: {a} {op} {b}");
                    if trap.is_none() {
                        let r = raw.unwrap_or_else(|| if op == "<<" { (a as i128) << b } else { (a as i128) >> b });
                        let mut expected = (r & ((1i128 << bits) - 1)) as i64;
                        if signed && expected & (1i64 << (bits - 1)) != 0 { expected -= 1i64 << bits; }
                        assert_eq!(result, expected, "{ty}: {a} {op} {b}\n{}", out.asm_listing);
                    }
                } }
            }
            if signed { for &a in &values {
                let (actual, result) = run("neg", a, 0);
                assert_eq!(actual, if a == min { Some(4) } else { None }, "{ty}: -({a})");
                if a != min { assert_eq!(result, -a); }
            } }
        }
    }
}

#[test]
fn z80_e2e_issue89_constant_operands_and_wrapping_modes() {
    for (ty, min, max, bytes, signed) in [
        ("u8", 0i64, 255i64, 1, false), ("i8", -128, 127, 1, true),
        ("u16", 0, 65535, 2, false), ("i16", -32768, 32767, 2, true),
        ("u32", 0, 4294967295, 4, false), ("i32", -2147483648, 2147483647, 4, true),
    ] {
        let source = format!(r#"
            static mut A: {ty} = 0{ty}; static mut R: {ty} = 0{ty};
            pub fn inc() {{ R = A + 1{ty}; }}
            pub fn dec() {{ R = A - 1{ty}; }}
            pub fn mul() {{ R = A * 2{ty}; }}
            pub fn zero_div() {{ R = A / 0{ty}; }}
            pub fn shift() {{ R = A << {bits}{ty}; }}
            pub fn constant_shift() {{ R = 1{ty} << {bits}{ty}; }}
            pub fn wrap() {{ R = A +% 1{ty}; }}
            pub fn sat() {{ R = A +| 1{ty}; }}
        "#, bits = bytes * 8);
        let prog = aun_front::compile_str(0, &source).expect("front");
        for (checks, opts) in [(true, CompileOptions::debug()), (false, CompileOptions::release())] {
            let out = aun_z80::compile_z80_with_options(&prog, &[], opts).expect("z80");
            let a_addr = out.globals.iter().find(|g| g.name == "A").unwrap().addr;
            let mut cpu = Z80::new(); let mut hal = MockHal::default();
            cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
                .copy_from_slice(&out.resident_bin);
            for (name, value, expected) in [("inc", max, 4), ("dec", min, 4), ("mul", max, 4),
                ("zero_div", 1, 5), ("shift", 1, 4), ("constant_shift", 1, 4), ("wrap", max, 0), ("sat", max, 0)] {
                for i in 0..bytes { cpu.write8(a_addr + i as u16, (value >> (8 * i)) as u8); }
                cpu.sp = 0xF000; cpu.write8(0xFFFF, 0x76); cpu.push16(0xFFFF);
                cpu.pc = out.symbols[name]; cpu.halted = false;
                let start = cpu.steps;
                while !cpu.halted && Some(&cpu.pc) != out.symbols.get("__aun_panic") {
                    assert!(cpu.steps - start < 100_000, "{ty} {name}"); cpu.step(&mut hal);
                }
                let actual = if cpu.halted { 0 } else { cpu.a };
                assert_eq!(actual, if checks { expected } else { 0 }, "{ty} {name}, checks={checks}, signed={signed}");
            }
        }
    }
}

#[test]
fn z80_e2e_issue89_guard_spill_survives_failure_edge() {
    // A value copied from BB scratch into a persistent slot must remain live
    // on the guard's success edge, even when the failure block terminates.
    let src = r#"
        .org 0x0100
        __aun_ram = 0xC000
        guard:
            ld hl, (0x8000)
            ld (__aun_ram + 2), hl
            ld hl, (__aun_ram + 2)
            ld (__aun_ram), hl
            ld hl, (__aun_ram)
            ld (__aun_ram + 2), hl
            ld hl, (__aun_ram + 2)
            ld de, 0x8000
            or a
            sbc hl, de
            jp nz, guard_bb2
        guard_bb1:
            halt
        guard_bb2:
            ld hl, (__aun_ram)
            ret
    "#;
    let private = HashMap::from([("guard".to_string(), vec![(0xC000, 0xC004)])]);
    let sb = HashMap::from([("guard".to_string(), (0xC002, 0xC004))]);
    let asm = aun_z80::peephole::optimize_asm_full(src, &private, &sb, &Default::default());
    let out = aun_z80::asm::assemble_z80(&asm, 0x0100).expect("assemble");
    for value in [0x0200u16, 0x1234, 0xDEAD] {
        let mut cpu = Z80::new(); let mut hal = MockHal::default();
        cpu.ram[0x0100..0x0100 + out.bytes.len()].copy_from_slice(&out.bytes);
        cpu.write8(0x8000, value as u8); cpu.write8(0x8001, (value >> 8) as u8);
        cpu.call(&mut hal, out.symbols["guard"], 0, 1000);
        assert_eq!(cpu.hl(), value, "{asm}");
    }
}

#[test]
fn z80_e2e_issue86_nominal_enums_keep_integer_layout_and_asm_abi() {
    let src = r#"
        enum Sfx: u8 { None = 0, Flip = 7 }
        enum Code: u16 { Start = 257, Next = 258 }
        struct Packet { tag: Sfx, code: Code }
        static INIT: Packet = Packet { tag: Sfx::Flip, code: Code::Next };
        static mut RESULT: u16;
        extern "asm" { fn _echo(v: Sfx in A) -> Sfx in A; }
        fn get_code() -> Code { INIT.code }
        pub fn main() {
            let s: Sfx = _echo(INIT.tag);
            RESULT = (get_code() as u16) +% (s as u16);
        }
    "#;
    let p = aun_front::compile_str(0, src).expect("front");
    for opts in [CompileOptions::debug(), CompileOptions::release()] {
        let out = aun_z80::compile_z80_with_options(&p, &["_echo:\n ret\n"], opts).expect("z80");
        let mut cpu = Z80::new(); let mut hal = MockHal::default();
        cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
            .copy_from_slice(&out.resident_bin);
        for g in &p.globals {
            if let Some(loc) = out.globals.iter().find(|o| o.name == g.name) {
                cpu.ram[loc.addr as usize..loc.addr as usize + g.init.len()].copy_from_slice(&g.init);
            }
        }
        cpu.call(&mut hal, out.symbols["main"], 0, 10000);
        let r = out.globals.iter().find(|g| g.name == "RESULT").unwrap().addr;
        assert_eq!(u16::from_le_bytes([cpu.read8(r), cpu.read8(r + 1)]), 265);
    }
}

#[test]
fn z80_e2e_issue77_match_dispatch_values_and_narrowed_transitions() {
    let src = r#"
        enum Scene: u8 { A = 0, B = 1, C = 2, D = 3, E = 4 }
        volatile static mut SC: Scene;
        static mut COUNT: u8;
        struct Pair { a: u8, b: u16 }
        #[strict_transitions]
        machine Actor {
            state Idle { x: u8 }; state Active { y: u8 };
            transitions { Idle -> Active; Active -> Idle; }
        }
        fn next() -> Scene { COUNT = COUNT +% 1u8; SC }
        fn step(a: &mut Actor) {
            match a {
                Idle(s) => goto Active { y: s.x +% 1u8 },
                Active(s) => s.goto(Idle { x: s.y +% 1u8 }),
            }
        }
        pub fn main() -> u16 {
            COUNT = 0u8;
            let score: u16 = match next() {
                Scene::A => 10u16, Scene::B => 20u16, Scene::C => 30u16,
                Scene::D => 40u16, Scene::E => 50u16,
            };
            let mut a = Actor::new();
            step(&mut a);
            let y: u16 = match a { Active(s) => s.y as u16, _ => 0u16 };
            step(&mut a);
            let x: u16 = match a { Idle(s) => s.x as u16, _ => 0u16 };
            let p: Pair = match true {
                true => Pair { a: 7u8, b: 258u16 },
                false => Pair { a: 0u8, b: 0u16 },
            };
            score +% x +% y +% (COUNT as u16) +% (p.a as u16) +% p.b
        }
    "#;
    let p = aun_front::compile_str(0, src).expect("front");
    for opts in [CompileOptions::debug(), CompileOptions::release()] {
        let out = aun_z80::compile_z80_with_options(&p, &[], opts).expect("z80");
        for sc in [0u8, 1, 2, 3, 4, 255] {
            let mut cpu = Z80::new(); let mut hal = MockHal::default();
            cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
                .copy_from_slice(&out.resident_bin);
            let addr = |name: &str| out.globals.iter().find(|g| g.name == name).unwrap().addr;
            cpu.write8(addr("SC"), sc);
            if sc != 255 {
                cpu.call(&mut hal, out.symbols["main"], 0, 100_000);
                assert_eq!(cpu.hl(), 279 + u16::from(sc) * 10, "scene {sc}");
            } else {
                cpu.sp = 0xF000; cpu.write8(0xFFFF, 0x76); cpu.push16(0xFFFF);
                cpu.pc = out.symbols["main"];
                while !cpu.halted && cpu.pc != out.symbols["__aun_panic"] {
                    assert!(cpu.steps < 100_000); cpu.step(&mut hal);
                }
                assert!(!cpu.halted, "invalid discriminant must trap");
                assert_eq!(cpu.a, aun_ir::PanicCode::InvalidEnum as u8);
            }
            assert_eq!(cpu.read8(addr("COUNT")), 1, "scrutinee evaluated once");
        }
    }
}

#[test]
fn z80_e2e_issue90_pool_iteration_none_and_alloc_or_panic() {
    // Capacities on both sides of the single-byte bitmap specialization.
    for cap in [3u8, 8, 9, 20] {
        let src = format!(
            r#"
            struct E {{ v: u8, w: u16 }}
            static mut P: Pool<E, {cap}>;
            static mut FULL: u8;
            static mut SUM: u16;
            static mut ORDER: u16;
            pub fn main() {{
                for i in 0u8..{cap}u8 {{ P.alloc_or_panic(E {{ v: i, w: i as u16 }}); }}
                FULL = if P.alloc(E {{ v: 0u8, w: 0u16 }}) == Handle::NONE {{ 1u8 }} else {{ 0u8 }};
                for h in P.iter_handles() {{
                    if P.get(h).v % 3u8 == 0u8 {{ P.free(h); }}
                }}
                for item in P.iter_mut() {{ item.w = item.w +% 100u16; }}
                SUM = 0u16;
                ORDER = 0u16;
                for h in P.iter_handles() {{
                    SUM = SUM +% P.get(h).w;
                    ORDER = ORDER *% 31u16 +% (P.get(h).v as u16);
                }}
            }}
            pub fn overfill() {{
                for i in 0u8..={cap}u8 {{ P.alloc_or_panic(E {{ v: i, w: 0u16 }}); }}
            }}
        "#
        );
        let live = || (0..u16::from(cap)).filter(|i| i % 3 != 0);
        let sum = live().fold(0u16, |a, i| a.wrapping_add(i + 100));
        let order = live().fold(0u16, |a, i| a.wrapping_mul(31).wrapping_add(i));
        let p = aun_front::compile_str(0, &src).expect("front");
        for (mode, opts) in [("debug", CompileOptions::debug()), ("release", CompileOptions::release())] {
            let out = aun_z80::compile_z80_with_options(&p, &[], opts)
                .unwrap_or_else(|e| panic!("cap {cap} [{mode}]: {e}"));
            let mut cpu = Z80::new();
            let mut hal = MockHal::default();
            cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
                .copy_from_slice(&out.resident_bin);
            let addr = |name: &str| out.globals.iter().find(|g| g.name == name).unwrap().addr;
            cpu.call(&mut hal, out.symbols["main"], 0, 200_000);
            let read16 = |cpu: &Z80, a: u16| u16::from_le_bytes([cpu.read8(a), cpu.read8(a + 1)]);
            assert_eq!(cpu.read8(addr("FULL")), 1, "cap {cap} [{mode}]");
            assert_eq!(read16(&cpu, addr("SUM")), sum, "cap {cap} [{mode}]");
            assert_eq!(read16(&cpu, addr("ORDER")), order, "cap {cap} [{mode}]");

            // `alloc_or_panic` on a full pool traps in debug and release alike.
            let pool = addr("P");
            for byte in 0..u16::from(cap).div_ceil(8) {
                cpu.write8(pool + u16::from(cap) * 3 + byte, 0);
            }
            cpu.halted = false;
            cpu.sp = 0xF000;
            cpu.write8(0xFFFF, 0x76);
            cpu.push16(0xFFFF);
            cpu.pc = out.symbols["overfill"];
            while !cpu.halted && cpu.pc != out.symbols["__aun_panic"] {
                assert!(cpu.steps < 500_000, "timeout: cap {cap} [{mode}]");
                cpu.step(&mut hal);
            }
            assert!(!cpu.halted, "overfill must trap: cap {cap} [{mode}]");
            assert_eq!(cpu.a, 2, "InvalidHandle: cap {cap} [{mode}]");
        }
    }
}

#[test]
fn z80_e2e_issue102_pool_free_runs_on_exit() {
    let src = r#"
        static mut TRACE: [u16; 4];
        static mut LOG: u16;
        machine M {
            state Idle { x: u8 };
            state Busy {
                y: u8,
                state Working { z: u8 };
                state Waiting { w: u8 };
                initial Working;
            };
            state Quiet { q: u8 };
            initial Idle;
            transitions { Idle -> Busy::Working; Idle -> Busy::Waiting; Idle -> Quiet; }
            on Idle { fn on_exit(&mut self) { LOG = LOG *% 10u16 +% 9u16; } }
            on Busy { fn on_exit(&mut self) { LOG = LOG *% 10u16 +% 3u16; } }
            on Busy::Working { fn on_exit(&mut self) { LOG = LOG *% 10u16 +% (self.z as u16); } }
        }
        static mut P: Pool<M, 4>;
        static mut IDS: [u8; 4];
        fn setup() {
            for i in 0u8..4u8 { P.alloc_or_panic(M::new()); }
            let mut n: u8 = 0u8;
            for h in P.iter_handles() {
                if n == 1u8 { P.get_mut(h).goto(Busy::Working { y: 1u8, z: 2u8 }); }
                if n == 2u8 { P.get_mut(h).goto(Busy::Waiting { y: 1u8, w: 4u8 }); }
                if n == 3u8 { P.get_mut(h).goto(Quiet { q: 5u8 }); }
                n = n +% 1u8;
            }
        }
        pub fn main() {
            setup();
            let mut n: u8 = 0u8;
            for h in P.iter_handles() {
                LOG = 0u16;
                P.free(h);
                TRACE[n] = LOG;
                n = n +% 1u8;
            }
        }
        pub fn double_free() {
            let h = P.alloc_or_panic(M::new());
            P.free(h);
            LOG = 0u16;
            P.free(h);
        }
    "#;
    let p = aun_front::compile_str(0, src).expect("front");
    for (mode, opts) in [("debug", CompileOptions::debug()), ("release", CompileOptions::release())] {
        let out = aun_z80::compile_z80_with_options(&p, &[], opts)
            .unwrap_or_else(|e| panic!("[{mode}]: {e}"));
        let mut cpu = Z80::new();
        let mut hal = MockHal::default();
        cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
            .copy_from_slice(&out.resident_bin);
        let addr = |name: &str| out.globals.iter().find(|g| g.name == name).unwrap().addr;
        let read16 = |cpu: &Z80, a: u16| u16::from_le_bytes([cpu.read8(a), cpu.read8(a + 1)]);
        cpu.call(&mut hal, out.symbols["main"], 0, 100_000);
        let trace: Vec<u16> = (0..4).map(|i| read16(&cpu, addr("TRACE") + i * 2)).collect();
        assert_eq!(trace, [9, 23, 3, 0], "[{mode}]");

        if mode == "debug" {
            cpu.halted = false;
            cpu.sp = 0xF000;
            cpu.write8(0xFFFF, 0x76);
            cpu.push16(0xFFFF);
            cpu.pc = out.symbols["double_free"];
            while !cpu.halted && cpu.pc != out.symbols["__aun_panic"] {
                assert!(cpu.steps < 200_000, "timeout [{mode}]");
                cpu.step(&mut hal);
            }
            assert!(!cpu.halted, "double free must trap [{mode}]");
            assert_eq!(cpu.a, 2, "InvalidHandle [{mode}]");
            assert_eq!(read16(&cpu, addr("LOG")), 0, "no hook runs for a freed slot [{mode}]");
        }
    }
}

#[test]
fn z80_e2e_issue79_saturating_steps_by_one() {
    let src = r#"
        static mut A8: u8;
        static mut A16: u16;
        static mut I8: u8;
        static mut D8: u8;
        static mut I16: u16;
        static mut D16: u16;
        static mut C8: u8;
        static mut C16: u16;
        static mut CD: [u8; 4];
        pub fn values() {
            I8 = A8 +| 1u8;
            D8 = A8 -| 1u8;
            I16 = A16 +| 1u16;
            D16 = A16 -| 1u16;
        }
        pub fn commuted() {
            I8 = 1u8 +| A8;
            I16 = 1u16 +| A16;
        }
        pub fn in_place() {
            C8 = C8 -| 1u8;
            C16 = C16 -| 1u16;
        }
        pub fn arr_sat() {
            for i in 0u8..4u8 {
                CD[i as u16] = CD[i as u16] -| 1u8;
            }
        }
    "#;
    let p = aun_front::compile_str(0, src).expect("front");
    for (mode, opts) in [("debug", CompileOptions::debug()), ("release", CompileOptions::release())] {
        let out = aun_z80::compile_z80_with_options(&p, &[], opts)
            .unwrap_or_else(|e| panic!("[{mode}]: {e}"));
        if mode == "release" {
            assert!(out.asm_listing.contains("adc a, 0x00"), "branchless u8 decrement");
            assert!(!out.asm_listing.contains("ld de, 0x0001"), "u16 step loads no constant");
            let arr_asm = out
                .asm_listing
                .split("arr_sat:\n")
                .nth(1)
                .expect("arr_sat")
                .split("\n\n")
                .next()
                .unwrap();
            assert!(
                arr_asm.contains("ld a, (ix + 0)") && !arr_asm.contains("ld e, (ix + 0)"),
                "arr_sat should load (ix + 0) directly into A without hopping through E:\n{arr_asm}"
            );
        }
        let mut cpu = Z80::new();
        let mut hal = MockHal::default();
        cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
            .copy_from_slice(&out.resident_bin);
        let addr = |name: &str| out.globals.iter().find(|g| g.name == name).unwrap().addr;
        let read16 = |cpu: &Z80, a: u16| u16::from_le_bytes([cpu.read8(a), cpu.read8(a + 1)]);
        let write16 = |cpu: &mut Z80, a: u16, v: u16| {
            cpu.write8(a, v as u8);
            cpu.write8(a + 1, (v >> 8) as u8);
        };
        let mut run = |cpu: &mut Z80, name: &str| {
            cpu.halted = false;
            cpu.call(&mut hal, out.symbols[name], 0, 10_000);
        };
        let wide = [0u16, 1, 2, 0x00FF, 0x0100, 0x0101, 0x7FFF, 0x8000, 0xFF00, 0xFFFE, 0xFFFF];
        for v in 0u16..=255 {
            let a8 = v as u8;
            let a16 = wide[usize::from(v) % wide.len()];
            cpu.write8(addr("A8"), a8);
            write16(&mut cpu, addr("A16"), a16);
            run(&mut cpu, "values");
            assert_eq!(cpu.read8(addr("I8")), a8.saturating_add(1), "[{mode}] {a8} +| 1");
            assert_eq!(cpu.read8(addr("D8")), a8.saturating_sub(1), "[{mode}] {a8} -| 1");
            assert_eq!(read16(&cpu, addr("I16")), a16.saturating_add(1), "[{mode}] {a16} +| 1");
            assert_eq!(read16(&cpu, addr("D16")), a16.saturating_sub(1), "[{mode}] {a16} -| 1");
            cpu.write8(addr("I8"), 0);
            write16(&mut cpu, addr("I16"), 0);
            run(&mut cpu, "commuted");
            assert_eq!(cpu.read8(addr("I8")), a8.saturating_add(1), "[{mode}] 1 +| {a8}");
            assert_eq!(read16(&cpu, addr("I16")), a16.saturating_add(1), "[{mode}] 1 +| {a16}");
            cpu.write8(addr("C8"), a8);
            write16(&mut cpu, addr("C16"), a16);
            run(&mut cpu, "in_place");
            assert_eq!(cpu.read8(addr("C8")), a8.saturating_sub(1), "[{mode}]");
            assert_eq!(read16(&cpu, addr("C16")), a16.saturating_sub(1), "[{mode}]");
        }
    }
}

#[test]
fn z80_e2e_issue78_fixed_multiply_matches_the_widened_product() {
    // Values around every byte boundary and both signs, plus a pseudo-random spread.
    let mut values = vec![
        0u16, 1, 2, 0x007F, 0x0080, 0x00FF, 0x0100, 0x0101, 0x0180, 0x0200, 0x7F00, 0x7FFF,
        0x8000, 0x8001, 0xFE00, 0xFF00, 0xFF01, 0xFF7F, 0xFF80, 0xFFFF,
    ];
    let mut seed = 0x1234u16;
    for _ in 0..24 {
        seed = seed.wrapping_mul(25173).wrapping_add(13849);
        values.push(seed);
    }
    for frac in 1u32..=8 {
        for signed in [false, true] {
            let ty = format!("fixed<{}, {frac}>", if signed { "i16" } else { "u16" });
            let src = format!(
                "static mut A: {ty};\nstatic mut B: {ty};\nstatic mut R: {ty};\n\
                 pub fn main() {{ R = A *% B; }}\n"
            );
            let p = aun_front::compile_str(0, &src).expect("front");
            let out = aun_z80::compile_z80_with_options(&p, &[], CompileOptions::release())
                .expect("z80");
            assert!(out.asm_listing.contains("call __aun_mulfix_"));
            assert!(!out.asm_listing.contains("__aun_mulu16_32"), "wide helper still linked");
            let mut cpu = Z80::new();
            let mut hal = MockHal::default();
            cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
                .copy_from_slice(&out.resident_bin);
            let addr = |name: &str| out.globals.iter().find(|g| g.name == name).unwrap().addr;
            let bound = u64::from(out.fn_wcet_tstates["main"]);
            for &a in &values {
                for &b in &values {
                    for (name, v) in [("A", a), ("B", b)] {
                        cpu.write8(addr(name), v as u8);
                        cpu.write8(addr(name) + 1, (v >> 8) as u8);
                    }
                    cpu.halted = false;
                    let before = cpu.tstates;
                    cpu.call(&mut hal, out.symbols["main"], 0, 10_000);
                    assert!(cpu.tstates - before <= bound + 4, "{ty}: {a:04X} * {b:04X}");
                    let got = u16::from_le_bytes([cpu.read8(addr("R")), cpu.read8(addr("R") + 1)]);
                    let want = if signed {
                        ((i64::from(a as i16) * i64::from(b as i16)) >> frac) as u16
                    } else {
                        ((u64::from(a) * u64::from(b)) >> frac) as u16
                    };
                    assert_eq!(got, want, "{ty}: {a:04X} * {b:04X}");
                }
            }
        }
    }
}

#[test]
fn z80_e2e_issue71_strength_reduction_with_a_runtime_start() {
    let src = r#"
        struct Seg { min_x: u8, nx: u16, pad: [u8; 22] }
        static mut SEGS: [Seg; 6];
        static mut WS: u16;
        static mut WE: u16;
        static mut BX: u8;
        static mut HIT: u16;
        static mut HIT8: u16;
        #[inline(never)]
        fn from_param(bx: u8, ws: u16) {
            for wi in ws..6u16 {
                if bx < SEGS[wi].min_x { continue; }
                HIT = HIT +% SEGS[wi].nx;
            }
        }
        #[inline(never)]
        fn byte_index(ws: u8, we: u8) {
            for wi in ws..we {
                HIT8 = HIT8 +% SEGS[wi].nx +% (SEGS[wi].min_x as u16);
            }
        }
        pub fn main() {
            HIT = 0u16;
            HIT8 = 0u16;
            from_param(BX, WS);
            byte_index(WS as u8, WE as u8);
        }
    "#;
    let p = aun_front::compile_str(0, src).expect("front");
    for (mode, opts) in [("debug", CompileOptions::debug()), ("release", CompileOptions::release())] {
        let out = aun_z80::compile_z80_with_options(&p, &[], opts)
            .unwrap_or_else(|e| panic!("[{mode}]: {e}"));
        if mode == "release" {
            let listing = &out.asm_listing;
            let body = &listing[listing.find("from_param:").expect("from_param")..];
            let body = &body[..body.find("\n\n").unwrap_or(body.len())];
            assert!(body.contains("add ix, de"), "pointer is stepped, not recomputed:\n{body}");
        }
        let addr = |name: &str| out.globals.iter().find(|g| g.name == name).unwrap().addr;
        for ws in 0u16..=7 {
            for we in 0u16..=6 {
                for bx in [0u8, 25, 255] {
                    let mut cpu = Z80::new();
                    let mut hal = MockHal::default();
                    cpu.ram[out.code_origin as usize
                        ..out.code_origin as usize + out.resident_bin.len()]
                        .copy_from_slice(&out.resident_bin);
                    for i in 0..6u16 {
                        let seg = addr("SEGS") + i * 25;
                        cpu.write8(seg, (i * 10) as u8);
                        cpu.write8(seg + 1, (100 + i) as u8);
                        cpu.write8(seg + 2, i as u8);
                    }
                    for (name, v) in [("WS", ws), ("WE", we)] {
                        cpu.write8(addr(name), v as u8);
                        cpu.write8(addr(name) + 1, 0);
                    }
                    cpu.write8(addr("BX"), bx);
                    cpu.call(&mut hal, out.symbols["main"], 0, 100_000);
                    let read16 = |a: u16| u16::from_le_bytes([cpu.read8(a), cpu.read8(a + 1)]);
                    let nx = |i: u16| 100 + i + (i << 8);
                    let hit: u16 = (ws..6).filter(|i| u16::from(bx) >= i * 10).map(nx).fold(0, u16::wrapping_add);
                    let hit8: u16 = (ws..we).map(|i| nx(i) + i * 10).fold(0, u16::wrapping_add);
                    assert_eq!(read16(addr("HIT")), hit, "[{mode}] ws={ws} we={we} bx={bx}");
                    assert_eq!(read16(addr("HIT8")), hit8, "[{mode}] ws={ws} we={we} bx={bx}");
                }
            }
        }
    }
}

#[test]
fn z80_e2e_issue72_loop_carried_values_survive_slot_coalescing() {
    // Shapes where merging a header slot with a latch slot would be wrong if the live
    // ranges were judged badly: swaps, uses of the previous value after an update,
    // several `continue`s, `break`, and nesting.
    let src = r#"
        static mut DATA: [u8; 16];
        static mut OUT: [u16; 13];
        #[inline(never)]
        fn walk(n: u8, seed: u16) {
            let mut a: u16 = seed;
            let mut b: u16 = 3u16;
            let mut last: u8 = 0u8;
            let mut prev: u8 = 7u8;
            let mut best: u8 = 0u8;
            let mut trail: u16 = 0u16;
            for i in 0u8..n {
                let v: u8 = DATA[i];
                if v & 1u8 == 0u8 { continue; }
                if v > 200u8 { let t: u16 = a; a = b; b = t; continue; }
                if v == 99u8 { break; }
                prev = last;
                last = v;
                if v > best { best = v; }
                trail = trail *% 3u16 +% (prev as u16);
                let old: u16 = a;
                a = a +% (v as u16);
                b = b ^ old;
            }
            OUT[0] = a;
            OUT[1] = b;
            OUT[2] = last as u16;
            OUT[3] = prev as u16;
            OUT[4] = best as u16;
            OUT[5] = trail;
        }
        #[inline(never)]
        fn nested(n: u8) {
            let mut sum: u16 = 0u16;
            let mut keep: u16 = 1u16;
            for i in 0u8..n {
                for j in 0u8..n {
                    if DATA[j] < DATA[i] { continue; }
                    keep = keep +% sum;
                    sum = sum +% (DATA[j] as u16);
                }
                if DATA[i] & 2u8 == 0u8 { continue; }
                keep = keep ^ (i as u16);
            }
            OUT[6] = sum;
            OUT[7] = keep;
        }
        // Header slots copied into each other that are live at the same time.
        #[inline(never)]
        fn swaps(n: u8, p0: u16, q0: u16) {
            let mut p: u16 = p0;
            let mut q: u16 = q0;
            let mut r: u16 = 5u16;
            for i in 0u8..n {
                let t: u16 = p;
                p = q;
                q = r;
                r = t;
            }
            OUT[8] = p;
            OUT[9] = q;
            OUT[10] = r;
            let mut lag: u16 = 0u16;
            let mut x: u16 = p0;
            let mut k: u8 = 0u8;
            while k < n {
                let t: u16 = lag;
                lag = x;
                x = t +% 1u16;
                k = k +% 1u8;
            }
            OUT[11] = lag;
            OUT[12] = x;
        }
        pub fn main() {
            swaps(DATA[0] & 15u8, 100u16, 200u16);
            walk(16u8, 11u16);
            nested(16u8);
        }
    "#;
    let p = aun_front::compile_str(0, src).expect("front");
    for (mode, opts) in [("debug", CompileOptions::debug()), ("release", CompileOptions::release())] {
        let out = aun_z80::compile_z80_with_options(&p, &[], opts)
            .unwrap_or_else(|e| panic!("[{mode}]: {e}"));
        let addr = |name: &str| out.globals.iter().find(|g| g.name == name).unwrap().addr;
        let mut seed = 0x35u8;
        for round in 0..200 {
            let mut data = [0u8; 16];
            for v in &mut data {
                seed = seed.wrapping_mul(141).wrapping_add(29);
                *v = if seed % 31 == 0 { 99 } else { seed.rotate_left(3) };
            }
            let mut a = 11u16;
            let (mut b, mut last, mut prev, mut best, mut trail) = (3u16, 0u8, 7u8, 0u8, 0u16);
            for &v in &data {
                if v & 1 == 0 { continue; }
                if v > 200 { std::mem::swap(&mut a, &mut b); continue; }
                if v == 99 { break; }
                prev = last;
                last = v;
                best = best.max(v);
                trail = trail.wrapping_mul(3).wrapping_add(u16::from(prev));
                let old = a;
                a = a.wrapping_add(u16::from(v));
                b ^= old;
            }
            let (mut sum, mut keep) = (0u16, 1u16);
            for i in 0..16 {
                for j in 0..16 {
                    if data[j] < data[i] { continue; }
                    keep = keep.wrapping_add(sum);
                    sum = sum.wrapping_add(u16::from(data[j]));
                }
                if data[i] & 2 == 0 { continue; }
                keep ^= i as u16;
            }
            let n = data[0] & 15;
            let (mut p_, mut q, mut r) = (100u16, 200u16, 5u16);
            let (mut lag, mut x) = (0u16, 100u16);
            for _ in 0..n {
                (p_, q, r) = (q, r, p_);
                (lag, x) = (x, lag.wrapping_add(1));
            }
            let want = [
                a, b, u16::from(last), u16::from(prev), u16::from(best), trail, sum, keep,
                p_, q, r, lag, x,
            ];

            let mut cpu = Z80::new();
            let mut hal = MockHal::default();
            cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
                .copy_from_slice(&out.resident_bin);
            let base = addr("DATA") as usize;
            cpu.ram[base..base + 16].copy_from_slice(&data);
            cpu.call(&mut hal, out.symbols["main"], 0, 500_000);
            for (i, w) in want.iter().enumerate() {
                let at = addr("OUT") + 2 * i as u16;
                let got = u16::from_le_bytes([cpu.read8(at), cpu.read8(at + 1)]);
                assert_eq!(got, *w, "[{mode}] round {round} OUT[{i}] data {data:?}");
            }
        }
    }
}

#[test]
fn z80_e2e_issue73_constant_countdowns_use_a_byte_counter() {
    for n in [0u16, 1, 2, 4, 100, 254, 255, 256, 257, 600] {
        let src = format!(
            r#"
            static mut CALLS: u16;
            static mut PLAIN: u16;
            static mut NESTED: u16;
            #[inline(never)]
            fn tick() {{ CALLS = CALLS +% 1u16; }}
            #[inline(never)]
            fn with_call() {{ for i in 0u16..{n}u16 {{ tick(); }} }}
            #[inline(never)]
            fn without_call() {{ for i in 0u16..{n}u16 {{ PLAIN = PLAIN +% 3u16; }} }}
            #[inline(never)]
            fn nested() {{
                for i in 0u16..5u16 {{
                    for j in 0u16..{n}u16 {{ NESTED = NESTED +% 1u16; }}
                    tick();
                }}
            }}
            pub fn main() {{
                CALLS = 0u16;
                PLAIN = 0u16;
                NESTED = 0u16;
                with_call();
                without_call();
                nested();
            }}
        "#
        );
        let p = aun_front::compile_str(0, &src).expect("front");
        for (mode, opts) in [("debug", CompileOptions::debug()), ("release", CompileOptions::release())] {
            let out = aun_z80::compile_z80_with_options(&p, &[], opts)
                .unwrap_or_else(|e| panic!("n={n} [{mode}]: {e}"));
            if mode == "release" && (1..=256).contains(&n) {
                let listing = &out.asm_listing;
                let body = &listing[listing.find("with_call:").expect("with_call")..];
                let body = &body[..body.find("\n\n").unwrap_or(body.len())];
                assert!(!body.contains("dec bc"), "n={n}: byte counter expected:\n{body}");
                if n == 256 {
                    assert!(
                        body.contains("dec b") || body.contains("dec c") || body.contains("djnz"),
                        "256 iterations must use a byte counter too:\n{body}"
                    );
                    assert!(!body.contains("0x0100"), "encode 256 as zero:\n{body}");
                }
            }
            let mut cpu = Z80::new();
            let mut hal = MockHal::default();
            cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
                .copy_from_slice(&out.resident_bin);
            let addr = |name: &str| out.globals.iter().find(|g| g.name == name).unwrap().addr;
            cpu.call(&mut hal, out.symbols["main"], 0, 2_000_000);
            let read16 = |a: u16| u16::from_le_bytes([cpu.read8(a), cpu.read8(a + 1)]);
            assert_eq!(read16(addr("CALLS")), n.wrapping_add(5), "n={n} [{mode}]");
            assert_eq!(read16(addr("PLAIN")), n.wrapping_mul(3), "n={n} [{mode}]");
            assert_eq!(read16(addr("NESTED")), n.wrapping_mul(5), "n={n} [{mode}]");
        }
    }
}

#[test]
fn z80_e2e_issue80_inlined_reference_parameters_use_ix() {
    let src = r#"
        struct Ball { active: u8, x: u16, y: u16, vx: u16, vy: u16, tag: u8 }
        static mut BALLS: [Ball; 3];
        static mut OTHER: [Ball; 3];
        fn step(b: &mut Ball) {
            b.vy = b.vy +% 64u16;
            b.y = b.y +% (b.vy >> 2u16);
        }
        fn blend(a: &mut Ball, c: &Ball) {
            a.x = a.x +% c.vx;
            if c.active == 1u8 { a.tag = a.tag +% c.tag; } else { a.vx = a.vx +% 7u16; }
        }
        fn outer(b: &mut Ball) { step(b); b.x = b.x ^ b.y; }
        pub fn step_all() { for i in 0u16..3u16 { step(&mut BALLS[i]); } }
        pub fn main() {
            step_all();
            for i in 0u16..3u16 { blend(&mut BALLS[i], &OTHER[i]); }
            for i in 0u16..3u16 { outer(&mut BALLS[i]); }
        }
    "#;
    let p = aun_front::compile_str(0, src).expect("front");
    for (mode, opts) in [("debug", CompileOptions::debug()), ("release", CompileOptions::release())] {
        let out = aun_z80::compile_z80_with_options(&p, &[], opts)
            .unwrap_or_else(|e| panic!("[{mode}]: {e}"));
        if mode == "release" {
            let listing = &out.asm_listing;
            let body = &listing[listing.find("step_all:").expect("step_all")..];
            let body = &body[..body.find("\n\n").unwrap_or(body.len())];
            assert!(body.contains("(ix + 7)"), "inlined `&mut` field access through IX:\n{body}");
        }
        let mut cpu = Z80::new();
        let mut hal = MockHal::default();
        cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
            .copy_from_slice(&out.resident_bin);
        let addr = |name: &str| out.globals.iter().find(|g| g.name == name).unwrap().addr;
        // Ball is 10 bytes: active, x, y, vx, vy, tag.
        let (balls, other) = (addr("BALLS"), addr("OTHER"));
        let put16 = |cpu: &mut Z80, a: u16, v: u16| {
            cpu.write8(a, v as u8);
            cpu.write8(a + 1, (v >> 8) as u8);
        };
        let mut want = Vec::new();
        for i in 0..3u16 {
            let (x, y, vx, vy, tag) = (100 * i, 900 + i, 5 + i, 0xFF00 + i, 3 + i as u8);
            let (active, ovx, otag) = ((i % 2) as u8, 11 * (i + 1), 40 + i as u8);
            let b = balls + 10 * i;
            put16(&mut cpu, b + 1, x);
            put16(&mut cpu, b + 3, y);
            put16(&mut cpu, b + 5, vx);
            put16(&mut cpu, b + 7, vy);
            cpu.write8(b + 9, tag);
            cpu.write8(other + 10 * i, active);
            put16(&mut cpu, other + 10 * i + 5, ovx);
            cpu.write8(other + 10 * i + 9, otag);

            let mut vy = vy.wrapping_add(64);
            let mut y = y.wrapping_add(vy >> 2);
            let mut x = x.wrapping_add(ovx);
            let (mut tag, mut vx) = (tag, vx);
            if active == 1 { tag = tag.wrapping_add(otag); } else { vx = vx.wrapping_add(7); }
            vy = vy.wrapping_add(64);
            y = y.wrapping_add(vy >> 2);
            x ^= y;
            want.push((x, y, vx, vy, tag));
        }
        cpu.call(&mut hal, out.symbols["main"], 0, 100_000);
        let read16 = |a: u16| u16::from_le_bytes([cpu.read8(a), cpu.read8(a + 1)]);
        for (i, w) in want.iter().enumerate() {
            let b = balls + 10 * i as u16;
            let got = (read16(b + 1), read16(b + 3), read16(b + 5), read16(b + 7), cpu.read8(b + 9));
            assert_eq!(got, *w, "[{mode}] ball {i}");
        }
    }
}

#[test]
fn z80_e2e_issue109_proven_enum_values_remove_only_impossible_fallbacks() {
    let source = r#"
        enum Scene: u8 { A = 0, B = 2, C = 5, D = 9 }
        static mut SC: Scene = Scene::A;
        pub fn set_scene(n: u8) {
            if n == 0u8 { SC = Scene::A; }
            else if n == 1u8 { SC = Scene::B; }
            else if n == 2u8 { SC = Scene::C; }
            else { SC = Scene::D; }
        }
        pub fn known() -> u16 {
            match SC { Scene::A => 10u16, Scene::B => 20u16, Scene::C => 30u16, Scene::D => 40u16 }
        }
        pub fn selected(n: u8) -> u16 {
            let s: Scene = if n == 0u8 { Scene::B } else { Scene::D };
            match s { Scene::A => 10u16, Scene::B => 20u16, Scene::C => 30u16, Scene::D => 40u16 }
        }
        pub fn guarded(n: u8) -> u16 {
            if n != 0u8 && n != 2u8 && n != 5u8 && n != 9u8 { return 99u16; }
            match (n as Scene) { Scene::A => 10u16, Scene::B => 20u16, Scene::C => 30u16, Scene::D => 40u16 }
        }
        pub fn untrusted(n: u8) -> u16 {
            match (n as Scene) { Scene::A => 10u16, Scene::B => 20u16, Scene::C => 30u16, Scene::D => 40u16 }
        }
    "#;
    let p = aun_front::compile_str(0, source).expect("front");
    let mut optimized = p.clone();
    aun_ir::opt::optimize_program(&mut optimized);
    aun_ir::verify::verify_program(&optimized).expect("optimized MIR");
    for name in ["known", "selected", "guarded", "untrusted"] {
        let f = optimized.functions.iter().find(|f| f.name == name).unwrap();
        let traps = f.blocks.iter().flat_map(|b| &b.insts).any(|i| {
            matches!(
                i,
                aun_ir::IrInst::Panic {
                    code: aun_ir::PanicCode::InvalidEnum,
                    ..
                }
            )
        });
        assert_eq!(traps, name == "untrusted", "{name}: {f:#?}");
    }
    for opts in [CompileOptions::debug(), CompileOptions::release()] {
        let out = aun_z80::compile_z80_with_options(&p, &[], opts).unwrap();
        let mut cpu = Z80::new();
        let mut hal = MockHal::default();
        cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
            .copy_from_slice(&out.resident_bin);
        for n in 0..=255u16 {
            cpu.a = n as u8;
            cpu.call(&mut hal, out.symbols["set_scene"], 0, 100_000);
            cpu.call(&mut hal, out.symbols["known"], 0, 100_000);
            assert_eq!(
                cpu.hl(),
                match n {
                    0 => 10,
                    1 => 20,
                    2 => 30,
                    _ => 40,
                }
            );
            cpu.a = n as u8;
            cpu.call(&mut hal, out.symbols["selected"], 0, 100_000);
            assert_eq!(cpu.hl(), if n == 0 { 20 } else { 40 });
            cpu.a = n as u8;
            cpu.call(&mut hal, out.symbols["guarded"], 0, 100_000);
            assert_eq!(
                cpu.hl(),
                match n {
                    0 => 10,
                    2 => 20,
                    5 => 30,
                    9 => 40,
                    _ => 99,
                }
            );
        }
    }
}

#[test]
fn z80_e2e_issue109_invalid_enum_calls_user_panic_handler_in_release_too() {
    let src = r#"
        enum Scene: u8 { A = 2, B = 9 }
        extern "asm" {
            fn __aun_panic(code: u8 in A, site: u16 in HL) clobbers();
        }
        pub fn dispatch(raw: u8) -> u16 {
            match (raw as Scene) { Scene::A => 10u16, Scene::B => 20u16 }
        }
        pub fn looped(raw: u8) -> u16 {
            let mut value: u8 = 0u8;
            for i in 0u16..(raw as u16) { value = value +% 1u8; }
            match (value as Scene) { Scene::A => 10u16, Scene::B => 20u16 }
        }
    "#;
    // Terminal test handler: save the ABI arguments and finish at the harness
    // sentinel. A real handler may report the fault, reset or stop the machine.
    let handler = "__aun_panic:\n ld (0x9000), a\n ld (0x9001), hl\n jp 0xFFFF\n";
    let p = aun_front::compile_str(0, src).unwrap();
    let site_for = |entry: &str| {
        p.functions
            .iter()
            .filter(|f| f.name == entry)
            .flat_map(|f| &f.blocks)
            .flat_map(|b| &b.insts)
            .find_map(|i| {
                if let aun_ir::IrInst::Panic {
                    code: aun_ir::PanicCode::InvalidEnum,
                    site_id,
                } = i
                {
                    Some(*site_id)
                } else {
                    None
                }
            })
            .unwrap()
    };
    for opts in [CompileOptions::debug(), CompileOptions::release()] {
        let out = aun_z80::compile_z80_with_options(&p, &[handler], opts).unwrap();
        for entry in ["dispatch", "looped"] {
            for raw in 0..=255u16 {
                let mut cpu = Z80::new();
                let mut hal = MockHal::default();
                cpu.ram
                    [out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
                    .copy_from_slice(&out.resident_bin);
                cpu.a = raw as u8;
                cpu.call(&mut hal, out.symbols[entry], 0, 100_000);
                if raw == 2 || raw == 9 {
                    assert_eq!(cpu.hl(), if raw == 2 { 10 } else { 20 });
                    assert_eq!(cpu.read8(0x9000), 0);
                } else {
                    assert_eq!(cpu.read8(0x9000), aun_ir::PanicCode::InvalidEnum as u8);
                    let reported = u16::from_le_bytes([cpu.read8(0x9001), cpu.read8(0x9002)]);
                    assert_eq!(reported, site_for(entry));
                }
            }
        }
    }
}

#[test]
fn z80_e2e_issue109_linked_assembly_invalidates_only_referenced_private_globals() {
    let src = r#"
        enum E:u8 { A=0, B=2 }
        static mut SC:E=E::A;
        pub fn dispatch()->u8 { match SC { E::A=>1u8, E::B=>2u8 } }
    "#;
    let p = aun_front::compile_str(0, src).unwrap();

    // Unrelated external assembly cannot name private `SC`, so the proof holds
    // and `__aun_panic` is not linked.
    let unrelated_asm = ".area _CODE\n_LUT::\n .ds 4\n";
    for opts in [CompileOptions::debug(), CompileOptions::release()] {
        let out = aun_z80::compile_z80_with_options(&p, &[unrelated_asm], opts).unwrap();
        assert!(
            !out.symbols.contains_key("__aun_panic"),
            "unrelated external asm should not pull in __aun_panic"
        );
    }

    // External assembly referencing `__aun_ram` (or the global's exported alias)
    // can overwrite private RAM, so the InvalidEnum fallback must be retained.
    let ram_touch_asm = "corrupt_ram:\n ld a, #255\n ld (__aun_ram), a\n ret\n";
    for opts in [CompileOptions::debug(), CompileOptions::release()] {
        let out = aun_z80::compile_z80_with_options(&p, &[ram_touch_asm], opts).unwrap();
        let sc = out.globals.iter().find(|g| g.name == "SC").unwrap().addr;
        let mut cpu = Z80::new();
        let mut hal = MockHal::default();
        cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
            .copy_from_slice(&out.resident_bin);
        cpu.write8(sc, 255);
        cpu.sp = 0xF000;
        cpu.push16(0xFFFF);
        cpu.pc = out.symbols["dispatch"];
        while !cpu.halted && cpu.pc != out.symbols["__aun_panic"] {
            assert!(cpu.steps < 100_000);
            cpu.step(&mut hal);
        }
        assert!(!cpu.halted);
        assert_eq!(cpu.a, aun_ir::PanicCode::InvalidEnum as u8);
    }

    // External assembly referencing `_SC` under `--symbol-prefix _` invalidates `SC`.
    let sym_touch_asm = "corrupt_sc:\n ld a, #255\n ld (_SC), a\n ret\n";
    let mut opts = CompileOptions::release();
    opts.symbol_prefix = Some("_".to_string());
    let out = aun_z80::compile_z80_with_options(&p, &[sym_touch_asm], opts).unwrap();
    assert!(
        out.symbols.contains_key("__aun_panic"),
        "external asm referencing _SC must retain __aun_panic"
    );
}

#[test]
fn z80_e2e_issue96_assert_facts_require_retained_checks() {
    let src = r#"
        static mut TOUCH:u8;
        pub fn masked(x:u16)->u16 { assert!(x < 16u16); x & 15u16 }
        pub fn across(x:u16)->u16 {
            assert!(x < 16u16);
            if (x & 1u16) == 0u16 { TOUCH=TOUCH+%1u8; }
            x % 16u16
        }
        pub fn changed(x:u16)->u16 {
            let mut y:u16=x;
            assert!(y < 16u16);
            y=y+%32u16;
            y & 15u16
        }
        pub fn before(x:u16)->u16 {
            let prior:u16=x & 15u16;
            assert!(x < 16u16);
            prior
        }
    "#;
    let p = aun_front::compile_str(0, src).unwrap();
    for enabled in [false, true] {
        let mut opt = p.clone();
        let mut config = aun_ir::opt::OptConfig::z80();
        config.assertions_enabled = enabled;
        aun_ir::opt::optimize_program_with_config(&mut opt, &config);
        aun_ir::verify::verify_program(&opt).unwrap();
        for name in ["masked", "across", "changed", "before"] {
            let f = opt.functions.iter().find(|f| f.name == name).unwrap();
            let consts: std::collections::HashMap<_, _> = f
                .blocks
                .iter()
                .flat_map(|b| &b.insts)
                .filter_map(|i| {
                    if let aun_ir::IrInst::ConstInt { dst, val, .. } = i {
                        Some((*dst, *val))
                    } else {
                        None
                    }
                })
                .collect();
            let mask = f.blocks.iter().flat_map(|b| &b.insts).any(|i| match i {
                aun_ir::IrInst::BinOp {
                    op: aun_ir::IrBinOp::BitAnd,
                    lhs,
                    rhs,
                    ..
                } => consts.get(lhs) == Some(&15) || consts.get(rhs) == Some(&15),
                aun_ir::IrInst::BinOp {
                    op: aun_ir::IrBinOp::Rem,
                    rhs,
                    ..
                } => consts.get(rhs) == Some(&16),
                _ => false,
            });
            // `across` still has its unrelated parity mask. `changed` refers to
            // a new value, and `before` precedes the assertion in the same BB.
            if name == "masked" || name == "across" {
                assert_eq!(mask, !enabled);
            }
            if name == "changed" || name == "before" {
                assert!(mask, "{name}: {f:#?}");
            }
            assert!(
                f.blocks
                    .iter()
                    .flat_map(|b| &b.insts)
                    .any(|i| matches!(i, aun_ir::IrInst::Assert { .. }))
            );
        }
    }
    let mut debug_no_checks = CompileOptions::debug();
    debug_no_checks.check_bounds = false;
    debug_no_checks.check_overflow = false;
    let mut release_overflow = CompileOptions::release();
    release_overflow.check_overflow = true;
    let single = aun_front::compile_str(
        0,
        "pub fn masked(x:u16)->u16 { assert!(x < 16u16); x & 15u16 }",
    )
    .unwrap();
    for opts in [
        CompileOptions::debug(),
        debug_no_checks,
        CompileOptions::release(),
        release_overflow,
    ] {
        let checks = !opts.release;
        let out = aun_z80::compile_z80_with_options(&p, &[], opts.clone()).unwrap();
        let (sdas, _, _) = aun_z80::compile_z80_sdasz80("assert_facts", &single, opts).unwrap();
        let masked = &sdas[sdas.find("\nmasked:").unwrap()..];
        let masked = &masked[..masked.find("\n\n").unwrap_or(masked.len())];
        assert!(
            !masked.contains("and #0x0F"),
            "assert!(x < 16u16) must fold x & 15u16 in both debug and release (checks={checks}):\n{masked}"
        );
        for name in ["masked", "across", "changed", "before"] {
            for x in (0..=255u16).chain([256, 1023, 32767, 65535]) {
                let mut cpu = Z80::new();
                let mut hal = MockHal::default();
                cpu.ram
                    [out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
                    .copy_from_slice(&out.resident_bin);
                if checks && x >= 16 {
                    cpu.sp = 0xF000;
                    cpu.push16(0xFFFF);
                    cpu.set_hl(x);
                    cpu.pc = out.symbols[name];
                    while !cpu.halted && cpu.pc != out.symbols["__aun_panic"] {
                        assert!(cpu.steps < 100_000);
                        cpu.step(&mut hal);
                    }
                    assert!(!cpu.halted, "{name}({x}) must trap");
                    assert_eq!(cpu.a, aun_ir::PanicCode::AssertionFailed as u8);
                } else if !checks && x >= 16 && (name == "masked" || name == "across") {
                    // Release treats `assert!(x < 16u16)` as an optimization assumption;
                    // out-of-contract inputs are outside the asserted domain.
                    continue;
                } else {
                    cpu.call(&mut hal, out.symbols[name], x, 100_000);
                    assert_eq!(cpu.hl(), x & 15, "{name}({x}) checks={checks}");
                }
            }
        }
    }
}

#[test]
fn z80_e2e_issue78_fixed_multiply_fast_path_costs() {
    let source = "static mut A:q8_8; static mut B:q8_8; static mut R:q8_8; pub fn main(){R=A*%B;}";
    let p = aun_front::compile_str(0, source).unwrap();
    let out = aun_z80::compile_z80_with_options(&p, &[], CompileOptions::release()).unwrap();
    // Helper includes unrolled 8x8 and 8x16 fast paths (~275 B once), trading a one-time
    // helper cost for 4-7 B saved at every call site (HL/DE -> HL ABI).
    assert!(out.resident_bin.len() <= 305, "helper code-size regression: {}", out.resident_bin.len());
    assert!(out.fn_wcet_tstates["main"] <= 1300);
    assert!(out.max_stack_bytes.expect("complete final-code stack bound") <= 8);
    let addr = |name: &str| out.globals.iter().find(|g| g.name == name).unwrap().addr;
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    let mut run = |a: u16, b: u16| {
        for (name, v) in [("A", a), ("B", b)] {
            cpu.write8(addr(name), v as u8);
            cpu.write8(addr(name) + 1, (v >> 8) as u8);
        }
        let cycles = cpu.call(&mut hal, out.symbols["main"], 0, 10000);
        let got = u16::from_le_bytes([cpu.read8(addr("R")), cpu.read8(addr("R") + 1)]);
        let want = ((i64::from(a as i16) * i64::from(b as i16)) >> 8) as u16;
        assert_eq!(got, want, "{a:04x} * {b:04x}");
        cycles
    };
    for (a, b) in [
        (0, 0x180),
        (0x80, 0x180),
        (0x100, 0x180),
        (0xff00, 0x180),
        (0xffff, 0x180),
        (0x7fff, 0x7fff),
        (0x8000, 0x8000),
        (0x101, 0x101),
        (0xff, 0xff),
    ] {
        let old_wide = match (a, b) {
            (0, _) => 686,
            (0x80, _) => 699,
            (0x100, _) => 1172,
            (0xff00, _) => 1252,
            (0xffff, _) => 779,
            (0x7fff, _) => 1438,
            (0x8000, _) => 1210,
            (0x101, _) => 1190,
            (0xff, _) => 790,
            _ => unreachable!(),
        };
        let cycles = run(a, b);
        assert!(
            cycles <= old_wide,
            "{a:04x} * {b:04x}: {cycles} > {old_wide}"
        );
    }
    let small = [
        0, 1, 0x20, 0x40, 0x80, 0xc0, 0x100, 0x180, 0x200, 0x300, 0x3ff, 0xffe0, 0xff80, 0xff00,
        0xfe80, 0xfe00, 0xfd00, 0xfc01,
    ];
    let (mut total, mut worst) = (0, 0);
    for a in small {
        for b in small {
            let c = run(a, b);
            total += c;
            worst = worst.max(c);
        }
    }
    assert!(
        total <= 160_000,
        "small-value total {total} exceeds fast-path 24-bit helper budget"
    );
    assert!(worst <= 900, "small-value worst {worst} exceeds budget");
}

#[test]
fn z80_e2e_issue78_fixed_multiply_const_shift_add_and_call_site_abi() {
    // Verify inline shift/add for negative powers of two and two-term power-of-two constants
    // matches exact floor rounding across boundary and signed/unsigned inputs, without calling
    // `__aun_mulfix_*`.
    let cases: &[(&str, bool, u32, &str, i64)] = &[
        ("q8_8", true, 8, "-1.0q8_8", -256),
        ("q8_8", true, 8, "-0.5q8_8", -128),
        ("q8_8", true, 8, "-2.0q8_8", -512),
        ("q8_8", true, 8, "0.75q8_8", 192),
        ("q8_8", true, 8, "-0.75q8_8", -192),
        ("q8_8", true, 8, "0.875q8_8", 224),
        ("q8_8", true, 8, "1.25q8_8", 320),
        ("q8_8", true, 8, "1.5q8_8", 384),
        ("q8_8", true, 8, "-1.5q8_8", -384),
        ("q8_8", true, 8, "3.0q8_8", 768),
        ("q8_8", true, 8, "-3.0q8_8", -768),
        ("fixed<u16, 8>", false, 8, "0.75", 192),
        ("fixed<u16, 8>", false, 8, "1.5", 384),
        ("fixed<u16, 8>", false, 8, "3.0", 768),
        ("q10_6", true, 6, "0.75q10_6", 48),
        ("q10_6", true, 6, "-0.5q10_6", -32),
    ];
    let inputs: &[u16] = &[
        0x0000, 0x0001, 0x0002, 0x007F, 0x0080, 0x00FF, 0x0100, 0x0180, 0x1234, 0x7FFF, 0x8000,
        0x8001, 0xFE80, 0xFF00, 0xFF80, 0xFFFE, 0xFFFF,
    ];
    for &(ty, signed, frac, lit, raw_c) in cases {
        let src = format!(
            "const K: {ty} = {lit};\nstatic mut X: {ty};\nstatic mut R: {ty};\n\
             pub fn main() {{ R = X *% K; }}\n"
        );
        let p = aun_front::compile_str(0, &src).expect("front");
        let out = aun_z80::compile_z80_with_options(&p, &[], CompileOptions::release()).expect("z80");
        assert!(
            !out.asm_listing.contains("__aun_mulfix_"),
            "{ty} * {lit} should inline shift/add:\n{}",
            out.asm_listing
        );
        let addr = |name: &str| out.globals.iter().find(|g| g.name == name).unwrap().addr;
        let mut cpu = Z80::new();
        let mut hal = MockHal::default();
        cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
            .copy_from_slice(&out.resident_bin);
        for &x in inputs {
            cpu.write8(addr("X"), x as u8);
            cpu.write8(addr("X") + 1, (x >> 8) as u8);
            cpu.call(&mut hal, out.symbols["main"], 0, 10_000);
            let got = u16::from_le_bytes([cpu.read8(addr("R")), cpu.read8(addr("R") + 1)]);
            let want = if signed {
                ((i64::from(x as i16) * raw_c) >> frac) as u16
            } else {
                ((u64::from(x) * (raw_c as u64)) >> frac) as u16
            };
            assert_eq!(got, want, "{ty}: {x:04X} * {lit}");
        }
    }

    // Verify call-site ABI uses HL/DE directly without `push hl; pop bc` or `ld h, l; ld l, d`.
    let chain_src = r#"
        static mut A: q8_8;
        static mut B: q8_8;
        static mut C: q8_8;
        static mut R: q8_8;
        pub fn main() {
            R = (A *% B) *% C;
        }
    "#;
    let p = aun_front::compile_str(0, chain_src).expect("front");
    let out = aun_z80::compile_z80_with_options(&p, &[], CompileOptions::release()).expect("z80");
    let main_asm = out
        .asm_listing
        .split("__aun_mulfix_s16:")
        .next()
        .unwrap_or(&out.asm_listing);
    assert!(
        !main_asm.contains("pop bc"),
        "q8_8 call site should not stage via push/pop bc:\n{main_asm}"
    );
    assert!(
        !main_asm.contains("ld l, d"),
        "q8_8 call site should receive result directly in HL:\n{main_asm}"
    );
}

#[test]
fn z80_e2e_issue75_overlay_ptr_in_ix_abi() {
    let src = r#"
        target ovl_ix : z80 {
            space MainRam : flat @ 0x0100..0xBFFF;
            stack MainStack @ 0xBF00..0xBFFF;
            on_swap(ops: &const [LoadOp]) => copy_swap(ops);
        }

        struct Ball {
            x: i16,
            y: i16,
            vx: i16,
            vy: i16,
            flags: u8,
            pad: [u8; 24],
        }
        static mut BALLS: [Ball; 3] = [Ball { x: 0i16, y: 0i16, vx: 0i16, vy: 0i16, flags: 0u8, pad: [0u8; 24] }; 3];

        fn copy_swap(ops: &const [LoadOp]) {
            let _ = ops.len();
        }

        #[inline(never)]
        fn resident_bump(bi: u16) -> i16 {
            BALLS[bi].x = BALLS[bi].x +% BALLS[bi].vx;
            BALLS[bi].y = BALLS[bi].y +% BALLS[bi].vy;
            BALLS[bi].x +% BALLS[bi].y
        }

        #[inline(never)]
        fn stage1_check_target(bi: u16) -> i16 {
            BALLS[bi].vx = BALLS[bi].vx +% 1i16;
            BALLS[bi].vy = BALLS[bi].vy +% 2i16;
            BALLS[bi].x +% BALLS[bi].vx +% BALLS[bi].vy
        }

        #[inline(never)]
        fn stage1_driver(bi: u16) -> i16 {
            let a: i16 = stage1_check_target(bi);
            let b: i16 = resident_bump(bi);
            BALLS[bi].x = BALLS[bi].x +% 1i16;
            a +% b
        }

        machine Game {
            state Idle;
            #[swap_boundary]
            state Stage1;
            transitions {
                Idle -> Stage1;
                Stage1 -> Idle;
            }
            on Idle {}
            on Stage1 {
                fn step_ball(&mut self, bi: u16) -> i16 {
                    stage1_driver(bi)
                }
            }
        }
        static mut G: Game = Game::Idle;

        pub fn init_ball(bi: u16, x: i16, y: i16, vx: i16, vy: i16) {
            BALLS[bi].x = x;
            BALLS[bi].y = y;
            BALLS[bi].vx = vx;
            BALLS[bi].vy = vy;
        }

        pub fn resident_use(bi: u16) -> i16 {
            resident_bump(bi)
        }

        pub fn run_step(bi: u16) -> i16 {
            G.goto(Stage1);
            G.step_ball(bi)
        }
    "#;

    let prog = aun_front::compile_str(0, src).expect("front");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("z80 release");
    let ovl = out
        .overlays
        .iter()
        .find(|o| o.state_name.contains("Stage1"))
        .expect("Stage1 overlay");
    // Overlay caller `step_ball` has `IX = &BALLS[bi]` (via static-elem hoisting or forwarding):
    // both overlay->resident (`resident_bump__ix`) and same-overlay (`stage1_check_target`)
    // must receive `IX` directly without recomputing `bi * 33`.
    assert!(
        ovl.asm_listing.contains("call resident_bump__ix"),
        "overlay should call resident_bump__ix:\nRES:\n{}\nOVL:\n{}",
        out.asm_listing,
        ovl.asm_listing
    );
    let check_body = ovl
        .asm_listing
        .split("stage1_check_target:")
        .nth(1)
        .unwrap_or("")
        .split("\n\n")
        .next()
        .unwrap_or("");
    assert!(
        !check_body.contains("push ix") && !check_body.contains("add a, a"),
        "same-overlay private stage1_check_target should use direct IX-only fast ABI:\n{}",
        ovl.asm_listing
    );
}

#[test]
fn z80_e2e_issue74_second_struct_ptr_in_iy_loop_and_cross_block() {
    let src = r#"
        struct Ball { x: i16, y: i16, x_px: u8, y_px: u16, pad: [u8; 26] }
        struct Seg { min_x: u8, max_x: u8, min_y: u16, nx: i16, pad: [u8; 6] }
        struct Target { tag: u8, pad0: [u8; 5], x_px: u8, y_px: u16, r_px: u8, score: u16 }

        static mut BALLS: [Ball; 3] = [Ball { x: 0i16, y: 0i16, x_px: 0u8, y_px: 0u16, pad: [0u8; 26] }; 3];
        const SEGS: [Seg; 4] = [
            Seg { min_x: 10u8, max_x: 50u8, min_y: 20u16, nx: 3i16, pad: [0u8; 6] },
            Seg { min_x: 60u8, max_x: 90u8, min_y: 10u16, nx: 5i16, pad: [0u8; 6] },
            Seg { min_x: 10u8, max_x: 80u8, min_y: 5u16, nx: 7i16, pad: [0u8; 6] },
            Seg { min_x: 0u8, max_x: 200u8, min_y: 100u16, nx: 11i16, pad: [0u8; 6] },
        ];
        const TARGETS: [Target; 4] = [
            Target { tag: 1u8, pad0: [0u8; 5], x_px: 20u8, y_px: 30u16, r_px: 6u8, score: 100u16 },
            Target { tag: 2u8, pad0: [0u8; 5], x_px: 40u8, y_px: 50u16, r_px: 8u8, score: 250u16 },
            Target { tag: 3u8, pad0: [0u8; 5], x_px: 60u8, y_px: 70u16, r_px: 4u8, score: 500u16 },
            Target { tag: 4u8, pad0: [0u8; 5], x_px: 80u8, y_px: 90u16, r_px: 5u8, score: 900u16 },
        ];

        pub fn init_ball(bi: u16, x: i16, x_px: u8, y_px: u16) {
            BALLS[bi].x = x;
            BALLS[bi].x_px = x_px;
            BALLS[bi].y_px = y_px;
        }

        // Case 1 (#74): Ball in IX + ROM wall table in IY across loop (no outer IX spill / double push ix).
        pub fn loop_e(bi: u16) -> i16 {
            let bx: u8 = BALLS[bi].x_px;
            let by: u16 = BALLS[bi].y_px;
            for wi in 0u16..4u16 {
                if bx < SEGS[wi].min_x || bx > SEGS[wi].max_x || by < SEGS[wi].min_y {
                    continue;
                }
                BALLS[bi].x = BALLS[bi].x +% SEGS[wi].nx;
            }
            BALLS[bi].x
        }

        // Case 2 (#74): Ball in IX + ROM target element in IY across branches (no loop).
        pub fn check_target_hit(bi: u16, ti: u16) -> u16 {
            let bx: u8 = BALLS[bi].x_px;
            let by: u16 = BALLS[bi].y_px;
            let tx: u8 = TARGETS[ti].x_px;
            let r: u8 = TARGETS[ti].r_px;
            if bx < tx {
                if tx -% bx > r { return 0u16; }
            } else {
                if bx -% tx > r { return 0u16; }
            }
            let ty: u16 = TARGETS[ti].y_px;
            if by < ty {
                if ty -% by > (r as u16) { return 0u16; }
            }
            BALLS[bi].x = BALLS[bi].x +% (TARGETS[ti].score as i16);
            TARGETS[ti].score
        }
    "#;

    let prog = aun_front::compile_str(0, src).expect("front");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("z80 release");
    let slice_fn = |name: &str| {
        let marker = format!("{name}:\n");
        let rest = out
            .asm_listing
            .split(&marker)
            .nth(1)
            .unwrap_or_else(|| panic!("missing {name} in:\n{}", out.asm_listing));
        rest.split("\n\n").next().unwrap_or(rest).to_string()
    };

    let loop_e_body = slice_fn("loop_e");
    assert!(
        loop_e_body.contains("push iy")
            && loop_e_body.contains("ld iy, SEGS")
            && loop_e_body.contains("(iy +")
            && !loop_e_body.contains(", ix"),
        "loop_e must keep Ball in IX and SEGS in IY with no outer IX spill:\n{loop_e_body}"
    );
    assert_eq!(
        loop_e_body.matches("push ix").count(),
        1,
        "loop_e must not double-push IX:\n{loop_e_body}"
    );

    let hit_body = slice_fn("check_target_hit");
    assert!(
        hit_body.contains("push iy") && hit_body.contains("(iy +"),
        "check_target_hit must keep TARGETS[ti] in IY across branches:\n{hit_body}"
    );

    // Execute both functions on Z80 emulator to verify exact semantics.
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    // init_ball(1, 100, 22, 30)
    let init_addr = out.symbols["init_ball"];
    // Call loop_e(1) and check_target_hit(1, 0) via direct RAM init or call.
    // Use stack args for init_ball(bi=1 in HL, x=100 in DE, x_px=22, y_px=30).
    let balls_addr = out.globals.iter().find(|g| g.name == "BALLS").unwrap().addr;
    let b1 = balls_addr + 33;
    cpu.write16(b1, 100);
    cpu.write8(b1 + 4, 22); // x_px
    cpu.write16(b1 + 5, 30); // y_px
    let _ = init_addr;

    cpu.call(&mut hal, out.symbols["loop_e"], 1, 100_000);
    // Matches SEGS[0] (+3) and SEGS[2] (+7) => 100 + 3 + 7 = 110.
    assert_eq!(cpu.hl(), 110);

    cpu.set_de(0);
    cpu.call(&mut hal, out.symbols["check_target_hit"], 1, 100_000);
    // bx=22, tx=20, r=6 (|22-20|<=6), by=30, ty=30 => hit! score=100, x=210.
    assert_eq!(cpu.hl(), 100);
    assert_eq!(cpu.read16(b1), 210);
}

#[test]
fn z80_e2e_issue111_runtime_bound_countdowns_narrow_to_u8() {
    let src = r#"
        static mut BUF: [u8; 256] = [1u8; 256];

        pub fn sum_u8_len(n: u8) -> u16 {
            let mut acc: u16 = 0u16;
            for i in 0u16..(n as u16) {
                acc = acc +% (BUF[i] as u16);
            }
            acc
        }

        pub fn sum_start_to_256(start: u8) -> u16 {
            let mut acc: u16 = 0u16;
            for i in (start as u16)..256u16 {
                acc = acc +% (BUF[i] as u16);
            }
            acc
        }

        pub fn sum_range_u8(start: u8, end: u8) -> u16 {
            let mut acc: u16 = 0u16;
            for i in (start as u16)..(end as u16) {
                acc = acc +% (BUF[i] as u16);
            }
            acc
        }

        pub fn count_unbounded_u16(n: u16) -> u16 {
            let mut acc: u16 = 0u16;
            for _i in 0u16..n {
                acc = acc +% 1u16;
            }
            acc
        }
    "#;

    let prog = aun_front::compile_str(0, src).expect("front");
    for opts in [CompileOptions::debug(), CompileOptions::release()] {
        let is_release = opts.release;
        let out = aun_z80::compile_z80_with_options(&prog, &[], opts).expect("z80");
        let slice_fn = |name: &str| {
            let marker = format!("{name}:\n");
            let rest = out
                .asm_listing
                .split(&marker)
                .nth(1)
                .unwrap_or_else(|| panic!("missing {name} in:\n{}", out.asm_listing));
            rest.split("\n\n").next().unwrap_or(rest).to_string()
        };

        if is_release {
            for name in ["sum_u8_len", "sum_start_to_256", "sum_range_u8"] {
                let body = slice_fn(name);
                assert!(
                    !body.contains("dec bc") && !body.contains("inc bc") && body.contains("djnz "),
                    "{name} should OSR and narrow runtime countdown to djnz:\n{body}"
                );
            }
        }

        let mut cpu = Z80::new();
        let mut hal = MockHal::default();
        cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
            .copy_from_slice(&out.resident_bin);
        // Initialize BUF[0..256] = 1
        let buf_addr = out.globals.iter().find(|g| g.name == "BUF").unwrap().addr;
        for k in 0..256u16 {
            cpu.write8(buf_addr + k, 1);
        }

        // sum_u8_len: 0, 1, 5, 255
        for n in [0u8, 1, 5, 255] {
            cpu.a = n;
            cpu.call(&mut hal, out.symbols["sum_u8_len"], 0, 200_000);
            assert_eq!(cpu.hl(), n as u16, "sum_u8_len({n})");
        }

        // sum_start_to_256: 0 (256 iters!), 1 (255 iters), 250 (6 iters), 255 (1 iter)
        for start in [0u8, 1, 250, 255] {
            cpu.a = start;
            cpu.call(&mut hal, out.symbols["sum_start_to_256"], 0, 200_000);
            assert_eq!(cpu.hl(), 256u16 - start as u16, "sum_start_to_256({start})");
        }

        // sum_range_u8: empty (0..0, 10..10, 20..5) and non-empty (3..10, 0..255)
        for (s, e) in [(0u8, 0u8), (10, 10), (20, 5), (3, 10), (0, 255)] {
            cpu.a = s;
            cpu.e = e;
            cpu.call(&mut hal, out.symbols["sum_range_u8"], e as u16, 200_000);
            let expected = if s < e { (e - s) as u16 } else { 0 };
            assert_eq!(cpu.hl(), expected, "sum_range_u8({s}, {e})");
        }

        // count_unbounded_u16: must still handle 0, 256, 257 accurately.
        for n in [0u16, 1, 256, 257] {
            cpu.call(&mut hal, out.symbols["count_unbounded_u16"], n, 200_000);
            assert_eq!(cpu.hl(), n, "count_unbounded_u16({n})");
        }
    }
}

#[test]
fn z80_e2e_issue125_djnz_and_live_iv_narrowing() {
    let src = r#"
        struct Seg { lo: u8, hi: u8, v: u16, pad: [u8; 12] }
        const SEGS: [Seg; 4] = [
            Seg { lo: 1u8, hi: 50u8, v: 3u16, pad: [0u8; 12] },
            Seg { lo: 10u8, hi: 60u8, v: 5u16, pad: [0u8; 12] },
            Seg { lo: 20u8, hi: 70u8, v: 7u16, pad: [0u8; 12] },
            Seg { lo: 30u8, hi: 80u8, v: 11u16, pad: [0u8; 12] },
        ];
        static mut BUF: [u8; 256] = [2u8; 256];

        pub fn scan_segs(bx: u8) -> u16 {
            let ws: u16 = if bx < 15u8 { 1u16 } else { 0u16 };
            let mut acc: u16 = 0u16;
            for wi in ws..4u16 {
                if bx < SEGS[wi].lo || bx > SEGS[wi].hi { continue; }
                acc = acc +% SEGS[wi].v;
            }
            acc
        }

        pub fn weighted_range_u8(start: u8, end: u8) -> u16 {
            let mut acc: u16 = 0u16;
            for i in (start as u16)..(end as u16) {
                acc = acc +% (BUF[i] as u16) +% i;
            }
            acc
        }

        pub fn weighted_to_256(start: u8) -> u16 {
            let mut acc: u16 = 0u16;
            for i in (start as u16)..256u16 {
                acc = acc +% (BUF[i] as u16) +% i;
            }
            acc
        }
    "#;

    let prog = aun_front::compile_str(0, src).expect("front");
    for opts in [CompileOptions::debug(), CompileOptions::release()] {
        let is_release = opts.release;
        let out = aun_z80::compile_z80_with_options(&prog, &[], opts).expect("z80");
        let slice_fn = |name: &str| {
            let marker = format!("{name}:\n");
            let rest = out
                .asm_listing
                .split(&marker)
                .nth(1)
                .unwrap_or_else(|| panic!("missing {name} in:\n{}", out.asm_listing));
            rest.split("\n\n").next().unwrap_or(rest).to_string()
        };

        if is_release {
            let scan_body = slice_fn("scan_segs");
            assert!(
                scan_body.contains("djnz ") && !scan_body.contains("dec b\n"),
                "scan_segs should fuse dec b; jr nz into djnz:\n{scan_body}"
            );
            for name in ["weighted_range_u8", "weighted_to_256"] {
                let body = slice_fn(name);
                assert!(
                    body.contains("djnz ") && !body.contains("inc bc"),
                    "{name} should narrow live u16 IV to byte countdown djnz:\n{body}"
                );
            }
        }

        let mut cpu = Z80::new();
        let mut hal = MockHal::default();
        cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
            .copy_from_slice(&out.resident_bin);
        if let Some(&init_addr) = out.symbols.get("__aun_startup_init") {
            cpu.call(&mut hal, init_addr, 0, 100_000);
        }

        // scan_segs: bx=12 (ws=1, matches seg1=5), bx=25 (ws=0, matches seg0+seg1+seg2=15)
        cpu.a = 12;
        cpu.call(&mut hal, out.symbols["scan_segs"], 0, 50_000);
        assert_eq!(cpu.hl(), 5);
        cpu.a = 25;
        cpu.call(&mut hal, out.symbols["scan_segs"], 0, 50_000);
        assert_eq!(cpu.hl(), 15);

        // weighted_range_u8: empty and non-empty ranges
        for (s, e) in [(0u8, 0u8), (10, 10), (20, 5), (3, 10), (0, 255)] {
            cpu.a = s;
            cpu.e = e;
            cpu.call(&mut hal, out.symbols["weighted_range_u8"], e as u16, 300_000);
            let expected: u16 = (s as u16..e as u16).fold(0u16, |acc, i| acc.wrapping_add(2 + i));
            assert_eq!(cpu.hl(), expected, "weighted_range_u8({s}, {e})");
        }

        // weighted_to_256: 0 (256 iters!), 1, 250, 255
        for s in [0u8, 1, 250, 255] {
            cpu.a = s;
            cpu.call(&mut hal, out.symbols["weighted_to_256"], 0, 300_000);
            let expected: u16 = (s as u16..256u16).fold(0u16, |acc, i| acc.wrapping_add(2 + i));
            assert_eq!(cpu.hl(), expected, "weighted_to_256({s})");
        }
    }
}

#[test]
fn z80_e2e_issue116_two_level_indexing_hoist_and_osr() {
    let src = r#"
        struct Pal { pal_rb: [u8; 8], pal_g: [u8; 8] }
        const PALS: [Pal; 2] = [
            Pal {
                pal_rb: [0x00u8, 0x09u8, 0x12u8, 0x1Bu8, 0x24u8, 0x2Du8, 0x36u8, 0x3Fu8],
                pal_g:  [0x40u8, 0x41u8, 0x42u8, 0x43u8, 0x44u8, 0x45u8, 0x46u8, 0x47u8],
            },
            Pal {
                pal_rb: [0x38u8, 0x31u8, 0x2Au8, 0x23u8, 0x1Cu8, 0x15u8, 0x0Eu8, 0x07u8],
                pal_g:  [0x47u8, 0x46u8, 0x45u8, 0x44u8, 0x43u8, 0x42u8, 0x41u8, 0x40u8],
            },
        ];
        static mut RB: [u8; 8] = [0u8; 8];
        static mut G: [u8; 8] = [0u8; 8];

        pub fn fade_a(pal_idx: u8, lv: u8) -> u16 {
            let base: u16 = addr_of(PALS) +% ((pal_idx as u16) << 4u16);
            for i in 0u8..8u8 {
                let prb: u8 = unsafe { mem_read_u8(base +% (i as u16)) };
                let pg: u8 = unsafe { mem_read_u8(base +% 8u16 +% (i as u16)) };
                RB[i as u16] = ((((prb >> 3u8) & 7u8) *% lv / 7u8) << 3u8) | ((prb & 7u8) *% lv / 7u8);
                G[i as u16] = 0x40u8 | ((pg & 7u8) *% lv / 7u8);
            }
            let mut h: u16 = 0u16;
            for i in 0u16..8u16 {
                h = (h *% 31u16) +% (RB[i] as u16) +% (G[i] as u16);
            }
            h
        }

        pub fn fade_b(pal_idx: u8, lv: u8) -> u16 {
            let p: u16 = pal_idx as u16;
            for i in 0u8..8u8 {
                let prb: u8 = PALS[p].pal_rb[i as u16];
                let pg: u8 = PALS[p].pal_g[i as u16];
                RB[i as u16] = ((((prb >> 3u8) & 7u8) *% lv / 7u8) << 3u8) | ((prb & 7u8) *% lv / 7u8);
                G[i as u16] = 0x40u8 | ((pg & 7u8) *% lv / 7u8);
            }
            let mut h: u16 = 0u16;
            for i in 0u16..8u16 {
                h = (h *% 31u16) +% (RB[i] as u16) +% (G[i] as u16);
            }
            h
        }

        pub fn fade_c(pal_idx: u8, lv: u8) -> u16 {
            let pal: &Pal = &PALS[pal_idx as u16];
            for i in 0u8..8u8 {
                let prb: u8 = pal.pal_rb[i as u16];
                let pg: u8 = pal.pal_g[i as u16];
                RB[i as u16] = ((((prb >> 3u8) & 7u8) *% lv / 7u8) << 3u8) | ((prb & 7u8) *% lv / 7u8);
                G[i as u16] = 0x40u8 | ((pg & 7u8) *% lv / 7u8);
            }
            let mut h: u16 = 0u16;
            for i in 0u16..8u16 {
                h = (h *% 31u16) +% (RB[i] as u16) +% (G[i] as u16);
            }
            h
        }
    "#;

    let prog = aun_front::compile_str(0, src).expect("front");
    for opts in [CompileOptions::debug(), CompileOptions::release()] {
        let is_release = opts.release;
        let out = aun_z80::compile_z80_with_options(&prog, &[], opts).expect("z80");
        let slice_fn = |name: &str| {
            let marker = format!("{name}:\n");
            let rest = out
                .asm_listing
                .split(&marker)
                .nth(1)
                .unwrap_or_else(|| panic!("missing {name} in:\n{}", out.asm_listing));
            rest.split("\n\n").next().unwrap_or(rest).to_string()
        };

        if is_release {
            for name in ["fade_b", "fade_c"] {
                let body = slice_fn(name);
                assert!(
                    body.contains("(ix + 0)")
                        && body.contains("(ix + 8)")
                        && body.contains("inc ix"),
                    "{name} should share one IX stepped pointer for pal_rb[i] and pal_g[i]:\n{body}"
                );
            }
        }

        let mut cpu = Z80::new();
        let mut hal = MockHal::default();
        cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
            .copy_from_slice(&out.resident_bin);
        if let Some(&init_addr) = out.symbols.get("__aun_startup_init") {
            cpu.call(&mut hal, init_addr, 0, 100_000);
        }

        for pal_idx in [0u8, 1u8] {
            for lv in [0u8, 3u8, 7u8] {
                cpu.a = pal_idx;
                cpu.e = lv;
                cpu.call(&mut hal, out.symbols["fade_a"], lv as u16, 200_000);
                let ha = cpu.hl();

                cpu.a = pal_idx;
                cpu.e = lv;
                cpu.call(&mut hal, out.symbols["fade_b"], lv as u16, 200_000);
                let hb = cpu.hl();

                cpu.a = pal_idx;
                cpu.e = lv;
                cpu.call(&mut hal, out.symbols["fade_c"], lv as u16, 200_000);
                let hc = cpu.hl();

                assert_eq!(hb, ha, "fade_b({pal_idx}, {lv}) != fade_a");
                assert_eq!(hc, ha, "fade_c({pal_idx}, {lv}) != fade_a");
            }
        }
    }
}

#[test]
fn z80_e2e_issue110_loop_carried_phi_coalescing_and_reg_retention() {
    let src = r#"
        struct Ball { x: i16, y: i16, x_px: u8, y_px: u16, pad: [u8; 26] }
        struct Seg { min_x: u8, max_x: u8, min_y: u16, max_y: u16, dx: u8, dy: u16 }

        static mut BALLS: [Ball; 3] = [Ball { x: 0i16, y: 0i16, x_px: 0u8, y_px: 0u16, pad: [0u8; 26] }; 3];
        const SEGS: [Seg; 4] = [
            Seg { min_x: 10u8, max_x: 50u8, min_y: 20u16, max_y: 80u16, dx: 2u8, dy: 5u16 },
            Seg { min_x: 60u8, max_x: 90u8, min_y: 10u16, max_y: 40u16, dx: 1u8, dy: 3u16 },
            Seg { min_x: 10u8, max_x: 80u8, min_y: 5u16, max_y: 100u16, dx: 4u8, dy: 7u16 },
            Seg { min_x: 0u8, max_x: 200u8, min_y: 200u16, max_y: 300u16, dx: 9u8, dy: 11u16 },
        ];

        pub fn collide_multi_continue(bi: u16) -> u16 {
            let mut bx: u8 = BALLS[bi].x_px;
            let mut by: u16 = BALLS[bi].y_px;
            for wi in 0u16..4u16 {
                if bx < SEGS[wi].min_x { continue; }
                if bx > SEGS[wi].max_x { continue; }
                if by < SEGS[wi].min_y { continue; }
                if by > SEGS[wi].max_y { continue; }
                bx = bx +% SEGS[wi].dx;
                by = by +% SEGS[wi].dy;
            }
            BALLS[bi].x_px = bx;
            BALLS[bi].y_px = by;
            by +% (bx as u16)
        }
    "#;

    let prog = aun_front::compile_str(0, src).expect("front");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("z80 release");

    // Verify exact runtime results on Z80 emulator across hit and continue paths.
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    let balls_addr = out.globals.iter().find(|g| g.name == "BALLS").unwrap().addr;
    let b0 = balls_addr;
    // Start at bx=20, by=30:
    // wi=0: 10<=20<=50, 20<=30<=80 -> hit: bx=22, by=35
    // wi=1: 22<60 -> continue
    // wi=2: 10<=22<=80, 5<=35<=100 -> hit: bx=26, by=42
    // wi=3: 42<200 -> continue
    // Final: bx=26, by=42, ret=68
    cpu.write8(b0 + 4, 20);
    cpu.write16(b0 + 5, 30);
    cpu.call(&mut hal, out.symbols["collide_multi_continue"], 0, 100_000);
    assert_eq!(cpu.hl(), 68);
    assert_eq!(cpu.read8(b0 + 4), 26);
    assert_eq!(cpu.read16(b0 + 5), 42);
}

#[test]
fn z80_e2e_bcd_odd_even_arithmetic_and_decimal_shifts() {
    for digits in [1u8, 2, 3, 4, 15, 16] {
        let src = format!(
            r#"
            static mut A:bcd<{digits}>;static mut B:bcd<{digits}>;
            static mut SUM:bcd<{digits}>;static mut DIFF:bcd<{digits}>;
            static mut SAT:bcd<{digits}>;static mut LEFT:bcd<{digits}>;static mut RIGHT:bcd<{digits}>;
            static mut TEXT:[u8;{digits}];
            pub fn main(){{SUM=A+%B;DIFF=A-%B;SAT=A+|B;LEFT=A<<1u8;RIGHT=A>>1u8;A.to_ascii(&mut TEXT);}}
        "#
        );
        let p = aun_front::compile_str(0, &src).unwrap_or_else(|e| panic!("{e:#?}"));
        let out = aun_z80::compile_z80_with_options(&p, &[], CompileOptions::release()).unwrap();
        assert!(out.asm_listing.contains("daa"));
        assert!(out.asm_listing.contains("rld"));
        if digits > 1 {
            assert!(out.asm_listing.contains("rrd"));
        }
        let addr = |name: &str| out.globals.iter().find(|g| g.name == name).unwrap().addr;
        let mut cpu = Z80::new();
        let mut hal = MockHal::default();
        cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
            .copy_from_slice(&out.resident_bin);
        let modulus = aun_ir::bcd::modulus(digits);
        let n = usize::from(digits).div_ceil(2);
        for (a, b) in [
            (0, 1),
            (9, 1),
            (modulus - 1, 1),
            (modulus / 2, modulus / 2),
            (modulus - 1, modulus - 1),
            (modulus / 3, modulus / 7),
        ] {
            for (name, v) in [("A", a), ("B", b)] {
                for (i, byte) in aun_ir::bcd::pack(v as i64, digits).iter().enumerate() {
                    cpu.write8(addr(name) + i as u16, *byte);
                }
            }
            cpu.sp = 0xf000;
            cpu.write8(0xffff, 0x76);
            cpu.push16(0xffff);
            cpu.pc = out.symbols["main"];
            cpu.halted = false;
            let start = cpu.steps;
            let mut min_sp = cpu.sp;
            while !cpu.halted {
                assert!(cpu.steps - start < 200000);
                cpu.step(&mut hal);
                if !cpu.halted {
                    min_sp = min_sp.min(cpu.sp);
                }
            }
            assert_eq!(cpu.sp, 0xf000);
            assert!(
                0xf000 - min_sp <= out.max_stack_bytes.expect("complete final-code stack bound"),
                "digits={digits}: used {}, bound {}",
                0xf000 - min_sp,
                out.max_stack_bytes.expect("complete final-code stack bound")
            );
            for (name, v) in [
                ("SUM", (a + b) % modulus),
                ("DIFF", (a + modulus - b) % modulus),
                ("SAT", (a + b).min(modulus - 1)),
                ("LEFT", a * 10 % modulus),
                ("RIGHT", a / 10),
            ] {
                let got: Vec<_> = (0..n).map(|i| cpu.read8(addr(name) + i as u16)).collect();
                assert_eq!(
                    got,
                    aun_ir::bcd::pack(v as i64, digits),
                    "{name} digits={digits} a={a} b={b}"
                );
            }
            let got: Vec<_> = (0..digits)
                .map(|i| cpu.read8(addr("TEXT") + u16::from(i)))
                .collect();
            assert_eq!(
                got,
                format!("{a:0width$}", width = usize::from(digits)).as_bytes()
            );
        }
    }
}

#[test]
fn z80_e2e_bcd_decimal_byte_carry_and_borrow_exhaustive() {
    let src = "static mut A:u8;static mut B:u8;static mut C:u8;static mut R:u16;pub fn add(){R=__aun_bcd_byte_add(A,B,C);}pub fn sub(){R=__aun_bcd_byte_sub(A,B,C);}";
    let p = aun_front::compile_str(0, src).unwrap();
    let out = aun_z80::compile_z80_with_options(&p, &[], CompileOptions::release()).unwrap();
    let addr = |name: &str| out.globals.iter().find(|g| g.name == name).unwrap().addr;
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    for a in 0..100 {
        for b in 0..100 {
            for c in 0..=1 {
                for subtract in [false, true] {
                    let a = aun_ir::bcd::pack(a, 2)[0];
                    let b = aun_ir::bcd::pack(b, 2)[0];
                    cpu.write8(addr("A"), a);
                    cpu.write8(addr("B"), b);
                    cpu.write8(addr("C"), c);
                    cpu.call(
                        &mut hal,
                        out.symbols[if subtract { "sub" } else { "add" }],
                        0,
                        2000,
                    );
                    let got = u16::from_le_bytes([cpu.read8(addr("R")), cpu.read8(addr("R") + 1)]);
                    assert_eq!(
                        got,
                        aun_ir::bcd::byte_arithmetic(a, b, c, subtract).unwrap(),
                        "{a:02x} {b:02x} {c} subtract={subtract}"
                    );
                }
            }
        }
    }
}

#[test]
fn z80_e2e_bcd_runtime_integer_conversion_and_checks() {
    let source = r#"
        static mut INPUT:u32;static mut SIGNED:i16;static mut VALUE:bcd<16>;static mut NEG:bcd<5>;
        static mut RESULT:u32;static mut SHIFT:u8;static mut PACKED:[u8;8] @ 0x9400;
        pub fn convert(){VALUE=INPUT as bcd<16>;RESULT=VALUE as u32;NEG=SIGNED as bcd<5>;}
        pub fn checked(){let a:bcd<3>=999;let b:bcd<3>=1;let c:bcd<3>=a+b;RESULT=c as u32;}
        pub fn invalid(){let value:bcd<16>=bcd<16>::from(&PACKED);RESULT=value as u32;}
        pub fn shift(){VALUE=VALUE>>SHIFT;RESULT=VALUE as u32;}
    "#;
    let p = aun_front::compile_str(0, source).unwrap();
    for opts in [CompileOptions::debug(), CompileOptions::release()] {
        let release = opts.release;
        let out = aun_z80::compile_z80_with_options(&p, &[], opts).unwrap();
        let addr = |name: &str| out.globals.iter().find(|g| g.name == name).unwrap().addr;
        let mut cpu = Z80::new();
        let mut hal = MockHal::default();
        cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
            .copy_from_slice(&out.resident_bin);
        for value in [0u32, 1, 255, 65535, 123456789, u32::MAX] {
            for (i, byte) in value.to_le_bytes().iter().enumerate() {
                cpu.write8(addr("INPUT") + i as u16, *byte);
            }
            cpu.write8(addr("SIGNED"), 0);
            cpu.write8(addr("SIGNED") + 1, 0x80);
            cpu.call(&mut hal, out.symbols["convert"], 0, 500000);
            let got: u32 = u32::from_le_bytes(std::array::from_fn(|i| {
                cpu.read8(addr("RESULT") + i as u16)
            }));
            assert_eq!(got, value, "release={release}");
            let neg: Vec<_> = (0..3).map(|i| cpu.read8(addr("NEG") + i)).collect();
            assert_eq!(neg, aun_ir::bcd::pack(-32768, 5));
        }
        for count in [0u8, 1, 2, 15, 16, 255] {
            let value = 9_876_543_210_123_456u64;
            for (i, byte) in aun_ir::bcd::pack(value as i64, 16).iter().enumerate() {
                cpu.write8(addr("VALUE") + i as u16, *byte);
            }
            cpu.write8(addr("SHIFT"), count);
            cpu.call(&mut hal, out.symbols["shift"], 0, 500000);
            let got = u32::from_le_bytes(std::array::from_fn(|i| {
                cpu.read8(addr("RESULT") + i as u16)
            }));
            let want = if count >= 16 {
                0
            } else {
                value / 10u64.pow(u32::from(count))
            };
            assert_eq!(got, want as u32, "dynamic count={count} release={release}");
        }
        for (entry, expected) in [
            (
                "checked",
                if release {
                    None
                } else {
                    Some(aun_ir::PanicCode::Overflow)
                },
            ),
            ("invalid", Some(aun_ir::PanicCode::InvalidBcd)),
        ] {
            cpu.write8(addr("PACKED"), 0xfa);
            cpu.sp = 0xf000;
            cpu.push16(0xffff);
            cpu.pc = out.symbols[entry];
            cpu.halted = false;
            let start = cpu.steps;
            while !cpu.halted && cpu.pc != out.symbols["__aun_panic"] {
                assert!(cpu.steps - start < 100000);
                cpu.step(&mut hal);
            }
            if let Some(code) = expected {
                assert_eq!(cpu.pc, out.symbols["__aun_panic"]);
                assert_eq!(cpu.a, code as u8);
                let site = p.sites[usize::from(cpu.hl())];
                assert_eq!(site.file_id, 0, "trap must report the caller source");
            } else {
                assert!(cpu.halted);
                assert_eq!(cpu.read8(addr("RESULT")), 0);
            }
        }
    }
}

#[test]
fn z80_e2e_bcd_digit_traversal_cost_and_directions() {
    for n in [3u8, 8] {
        let source = format!(
            r#"
            static mut VALUE:bcd<{n}>;static mut OUT:[u8;{n}] @ 0x9000;static mut COUNT:u8 @ 0x9100;
            pub fn sig_lsd(){{let mut i:u8=0u8;for d in VALUE.digits_lsd(){{OUT[i]=d;i=i+%1u8;}}COUNT=i;}}
            pub fn sig_msd(){{let mut i:u8=0u8;for d in VALUE.digits_msd(){{OUT[i]=d;i=i+%1u8;}}COUNT=i;}}
            pub fn baseline(){{let mut i:u8=0u8;while i<{n}u8{{OUT[i]=VALUE.digit(i);i=i+%1u8;}}}}
            pub fn lsd(){{let mut i:u8=0u8;for d in VALUE.digits_lsd_padded(){{OUT[i]=d;i=i+%1u8;}}}}
            pub fn msd(){{let mut i:u8=0u8;for d in VALUE.digits_msd_padded(){{OUT[i]=d;i=i+%1u8;}}}}
        "#
        );
        let p = aun_front::compile_str(0, &source).unwrap();
        for opts in [CompileOptions::debug(), CompileOptions::release()] {
            let release=opts.release;
            let out = aun_z80::compile_z80_with_options(&p, &[], opts).unwrap();
            let addr = out.globals.iter().find(|g| g.name == "VALUE").unwrap().addr;
            let mut cpu = Z80::new();
            let mut hal = MockHal::default();
            cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
                .copy_from_slice(&out.resident_bin);
            let value = 12345678u64 % aun_ir::bcd::modulus(n);
            for (i, byte) in aun_ir::bcd::pack(value as i64, n).iter().enumerate() {
                cpu.write8(addr + i as u16, *byte);
            }
            let baseline = cpu.call(&mut hal, out.symbols["baseline"], 0, 200000);
            let expected: Vec<_> = (0..n).map(|i| cpu.read8(0x9000 + u16::from(i))).collect();
            let lsd = cpu.call(&mut hal, out.symbols["lsd"], 0, 200000);
            assert_eq!(
                (0..n)
                    .map(|i| cpu.read8(0x9000 + u16::from(i)))
                    .collect::<Vec<_>>(),
                expected
            );
            let msd = cpu.call(&mut hal, out.symbols["msd"], 0, 200000);
            assert_eq!(
                (0..n)
                    .rev()
                    .map(|i| cpu.read8(0x9000 + u16::from(i)))
                    .collect::<Vec<_>>(),
                expected
            );
            eprintln!(
                "digits={n}: baseline={baseline}, lsd={lsd}, msd={msd}, bytes={}",
                out.resident_bin.len()
            );
            // Both paths improved when implicit validity checks were removed.
            // Keep absolute ceilings as well as requiring a win over current digit().
            assert!(lsd<=baseline && msd<=baseline);
            let budget=match (n,release){(3,false)=>1100,(3,true)=>800,(8,false)=>2800,_=>1900};
            assert!(lsd <= budget, "LSD {lsd} exceeds {budget}");
            assert!(msd <= budget, "MSD {msd} exceeds {budget}");
            assert!(out.resident_bin.len() <= 900);
            assert!(out.max_stack_bytes.expect("complete final-code stack bound") <= 32);
            for value in [0u64, 12, 123] {
                for (i, byte) in aun_ir::bcd::pack(value as i64, n).iter().enumerate() {
                    cpu.write8(addr + i as u16, *byte);
                }
                for (entry, reverse) in [("sig_msd", false), ("sig_lsd", true)] {
                    cpu.call(&mut hal, out.symbols[entry], 0, 200000);
                    let mut expected: Vec<_> =
                        value.to_string().bytes().map(|b| b - b'0').collect();
                    if reverse {
                        expected.reverse();
                    }
                    assert_eq!(cpu.read8(0x9100) as usize, expected.len());
                    assert_eq!(
                        (0..expected.len())
                            .map(|i| cpu.read8(0x9000 + i as u16))
                            .collect::<Vec<_>>(),
                        expected
                    );
                }
            }
        }
    }
}

#[test]
fn z80_e2e_bcd_add_chain_costs() {
    for n in [3u8, 8, 16] {
        for op in ["+%", "-%", "+|", "-|"] {
            let source = format!(
                "static mut A:bcd<{n}>;static mut B:bcd<{n}>;static mut R:bcd<{n}>;pub fn main(){{R=A{op}B;}}"
            );
            let p = aun_front::compile_str(0, &source).unwrap();
            let out =
                aun_z80::compile_z80_with_options(&p, &[], CompileOptions::release()).unwrap();
            let addr = |name: &str| out.globals.iter().find(|g| g.name == name).unwrap().addr;
            let modulus = aun_ir::bcd::modulus(n);
            let mut cpu = Z80::new();
            let mut hal = MockHal::default();
            cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
                .copy_from_slice(&out.resident_bin);
            let mut pairs = vec![
                (12, 3),
                (modulus - 1, 1),
                (0, 1),
                (modulus - 1, modulus - 1),
            ];
            let mut seed = 0x13ab_1247_90ff_0021u64;
            for _ in 0..32 {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                let a = seed % modulus;
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                pairs.push((a, seed % modulus));
            }
            for (case, (a, b)) in pairs.into_iter().enumerate() {
                for (name, value) in [("A", a), ("B", b)] {
                    for (i, byte) in aun_ir::bcd::pack(value as i64, n).iter().enumerate() {
                        cpu.write8(addr(name) + i as u16, *byte);
                    }
                }
                cpu.sp = 0xf000;
                cpu.write8(0xffff, 0x76);
                cpu.push16(0xffff);
                cpu.set_hl(0);
                cpu.pc = out.symbols["main"];
                cpu.halted = false;
                let start = cpu.tstates;
                let start_steps = cpu.steps;
                let mut min_sp = cpu.sp;
                while !cpu.halted {
                    assert!(cpu.steps - start_steps < 100000);
                    cpu.step(&mut hal);
                    if !cpu.halted {
                        min_sp = min_sp.min(cpu.sp);
                    }
                    if n % 2 == 1 {
                        assert!(
                            cpu.read8(addr("R") + u16::from(n / 2)) <= 9,
                            "odd padding must remain canonical at every visible store"
                        );
                    }
                }
                assert_eq!(cpu.sp, 0xf000);
                assert!(0xf000 - min_sp <= out.max_stack_bytes.expect("complete final-code stack bound"));
                let cycles = cpu.tstates - start;
                let budget = match (n, op.contains('|')) {
                    (3, false) => 1150,
                    (3, true) => 1300,
                    (8, false) => 2900,
                    (8, true) => 3000,
                    (_, false) => 5800,
                    _ => 6000,
                };
                assert!(
                    cycles <= budget,
                    "n={n} op={op} cycles={cycles}, budget={budget}"
                );
                assert!(
                    out.resident_bin.len()
                        <= match n {
                            3 => 330,
                            8 => 500,
                            _ => 920,
                        }
                );
                assert!(out.max_stack_bytes.expect("complete final-code stack bound") <= 12);
                let expected = match op {
                    "+%" => (a + b) % modulus,
                    "-%" => (a + modulus - b) % modulus,
                    "+|" => (a + b).min(modulus - 1),
                    _ => (a as i64 - b as i64).max(0) as u64,
                };
                let actual: Vec<_> = (0..n.div_ceil(2))
                    .map(|i| cpu.read8(addr("R") + u16::from(i)))
                    .collect();
                assert_eq!(actual, aun_ir::bcd::pack(expected as i64, n));
                if case < 4 {
                    eprintln!(
                        "BCD n={n} op={op} a={a} b={b}: cycles={cycles} bytes={} stack={}",
                        out.resident_bin.len(),
                        out.max_stack_bytes.expect("complete final-code stack bound")
                    );
                }
            }
        }
    }
}

#[test]
fn z80_e2e_bcd_chain_preserves_checked_failures_and_aliases() {
    for n in [3u8, 8] {
        let src = format!(
            r#"
            static mut A:bcd<{n}>;static mut B:bcd<{n}>;static mut R:bcd<{n}>;static mut RAW:[u8;{bytes}] @ 0x9400;
            pub fn checked(){{R=A+B;}}
            pub fn sat(){{let a:bcd<{n}>=bcd<{n}>::from(&RAW);R=a+|B;}}
            fn mutate()->bcd<{n}>{{R=2;3 as bcd<{n}>}}
            pub fn alias(){{R=R+%mutate();}}
        "#,bytes=n.div_ceil(2)
        );
        let p = aun_front::compile_str(0, &src).unwrap();
        for opts in [CompileOptions::debug(), CompileOptions::release()] {
            let release = opts.release;
            let out = aun_z80::compile_z80_with_options(&p, &[], opts).unwrap();
            let addr = |name: &str| out.globals.iter().find(|g| g.name == name).unwrap().addr;
            let mut cpu = Z80::new();
            let mut hal = MockHal::default();
            cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
                .copy_from_slice(&out.resident_bin);
            let write = |cpu: &mut Z80, name: &str, value: u64| {
                for (i, b) in aun_ir::bcd::pack(value as i64, n).iter().enumerate() {
                    cpu.write8(addr(name) + i as u16, *b);
                }
            };
            write(&mut cpu, "R", 1);
            cpu.call(&mut hal, out.symbols["alias"], 0, 100000);
            assert_eq!(cpu.read8(addr("R")), 4);
            for (entry, bad) in [("checked", false), ("sat", true)] {
                write(&mut cpu, "A", aun_ir::bcd::modulus(n) - 1);
                write(&mut cpu, "B", 1);
                write(&mut cpu, "R", 42);
                if bad {
                    cpu.write8(addr("RAW"), 0xfa);
                }
                cpu.sp = 0xf000;
                cpu.write8(0xffff, 0x76);
                cpu.push16(0xffff);
                cpu.pc = out.symbols[entry];
                cpu.halted = false;
                let start = cpu.steps;
                while !cpu.halted && cpu.pc != out.symbols["__aun_panic"] {
                    assert!(cpu.steps - start < 100000);
                    cpu.step(&mut hal);
                }
                if bad || !release {
                    assert_eq!(cpu.pc, out.symbols["__aun_panic"]);
                    assert_eq!(
                        cpu.a,
                        if bad {
                            aun_ir::PanicCode::InvalidBcd
                        } else {
                            aun_ir::PanicCode::Overflow
                        } as u8
                    );
                    let got: Vec<_> = (0..n.div_ceil(2))
                        .map(|i| cpu.read8(addr("R") + u16::from(i)))
                        .collect();
                    assert_eq!(
                        got,
                        aun_ir::bcd::pack(42, n),
                        "destination changed before a failed check"
                    );
                } else {
                    assert!(cpu.halted);
                    assert_eq!(cpu.read8(addr("R")), 0);
                }
            }
        }
    }
}

#[test]
fn z80_e2e_bcd_fast_integer_conversion_all_widths(){
    for n in [1u8,2,3,4,5,8,9,10,15,16] {
        let mut src=format!("static mut R:bcd<{n}>;");
        for ty in ["i8","u8","i16","u16","i32","u32"]{src.push_str(&format!("static mut V{ty}:{ty};pub fn cv{ty}(){{R=V{ty} as bcd<{n}>;}}"));}
        let p=aun_front::compile_str(0,&src).unwrap();let out=aun_z80::compile_z80_with_options(&p,&[],CompileOptions::release()).unwrap();
        let addr=|name:&str|out.globals.iter().find(|g|g.name==name).unwrap().addr;let mut cpu=Z80::new();let mut hal=MockHal::default();cpu.ram[out.code_origin as usize..out.code_origin as usize+out.resident_bin.len()].copy_from_slice(&out.resident_bin);
        for ty in ["i8","u8","i16","u16","i32","u32"] {
            let len=if ty.ends_with('8'){1}else if ty.ends_with("16"){2}else{4};
            let mut values=vec![0u32,1,9,10,99,100,255,256,32767,32768,65535,65536,0x7fff_ffff,0x8000_0000,u32::MAX];
            if len==1{values=(0..=255).collect();}else{let mut seed=0x9876ab12u32;for _ in 0..32{seed=seed.wrapping_mul(1664525).wrapping_add(1013904223);values.push(seed);}}
            for bits in values {
                for(i,b)in bits.to_le_bytes().iter().take(len).enumerate(){cpu.write8(addr(&format!("V{ty}"))+i as u16,*b);}
                cpu.sp=0xf000;cpu.write8(0xffff,0x76);cpu.push16(0xffff);cpu.pc=out.symbols[&format!("cv{ty}")];cpu.halted=false;let start=cpu.steps;let mut min=cpu.sp;
                while !cpu.halted{assert!(cpu.steps-start<100000);cpu.step(&mut hal);if !cpu.halted{min=min.min(cpu.sp);}}
                assert_eq!(cpu.sp,0xf000);assert!(0xf000-min<=out.max_stack_bytes.expect("complete final-code stack bound"),"{ty} n={n}: used {}, bound {}",0xf000-min,out.max_stack_bytes.expect("complete final-code stack bound"));
                let value=match ty{"i8"=>bits as i8 as i64,"u8"=>bits as u8 as i64,"i16"=>bits as i16 as i64,"u16"=>bits as u16 as i64,"i32"=>bits as i32 as i64,_=>i64::from(bits)};
                let got:Vec<_>=(0..n.div_ceil(2)).map(|i|cpu.read8(addr("R")+u16::from(i))).collect();assert_eq!(got,aun_ir::bcd::pack(value,n),"{ty} n={n} bits={bits:x}");
            }
        }
    }
}

#[test]
fn z80_e2e_bcd_issue121_whole_score_path(){
    let source=r#"
        static mut BASE:u16;static mut MULT:u16;static mut BUFF:u16;static mut LIL:u8;
        static mut SCORE:u32;static mut PEAK:u32;static mut BSCORE:bcd<10>;static mut BPEAK:bcd<10>;
        static mut LINE:[u8;9] @ 0x9000;
        const POW:[u32;9]=[100000000u32,10000000u32,1000000u32,100000u32,10000u32,1000u32,100u32,10u32,1u32];
        fn pts_u32()->u32{
            let mut pts:u32=((BASE as u32)*(MULT as u32)+5u32)/10u32;
            if BUFF>10u16{pts=(pts*(BUFF as u32)+5u32)/10u32;}
            if LIL>0u8{pts=(pts*7u32)/10u32;}pts
        }
        pub fn cur_add(){SCORE=SCORE+pts_u32();if SCORE>PEAK{PEAK=SCORE;}}
        pub fn bcd_add(){let pts:u32=pts_u32();BSCORE=BSCORE+|(pts as bcd<10>);if BSCORE>BPEAK{BPEAK=BSCORE;}}
        pub fn cur_hud(){
            let mut value:u32=SCORE;let mut seen:bool=false;
            for i in 0u8..9u8{
                let pow:u32=POW[i];let mut digit:u8=0u8;
                #[max_iters(9)] while value>=pow{value=value-%pow;digit=digit+%1u8;}
                if digit!=0u8||seen||i==8u8{LINE[i]=b'0'+%digit;seen=true;}else{LINE[i]=b' ';}
            }
        }
        pub fn bcd_hud(){let mut k:u8=8u8;for digit in BSCORE.digits_lsd(){LINE[k]=b'0'+%digit;k=k-%1u8;}while k!=255u8{LINE[k]=b' ';k=k-%1u8;}}
    "#;
    let p=aun_front::compile_str(0,source).unwrap();let out=aun_z80::compile_z80_with_options(&p,&[],CompileOptions::release()).unwrap();
    let addr=|name:&str|out.globals.iter().find(|g|g.name==name).unwrap().addr;
    let mut cpu=Z80::new();let mut hal=MockHal::default();cpu.ram[out.code_origin as usize..out.code_origin as usize+out.resident_bin.len()].copy_from_slice(&out.resident_bin);
    let mut total_old=0;let mut total_bcd=0;
    for (base,mult,buff,lil) in [(1200u16,10u16,10u16,0u8),(1200,10,25,0),(1200,25,35,1),(0,10,10,0),(65535,65535,10,0)] {
        for score in [123456u32,98765432] {
            for(name,v,len)in[("BASE",u32::from(base),2),("MULT",u32::from(mult),2),("BUFF",u32::from(buff),2),("LIL",u32::from(lil),1),("SCORE",score,4),("PEAK",score+500,4)]{for(i,b)in v.to_le_bytes().iter().take(len).enumerate(){cpu.write8(addr(name)+i as u16,*b);}}
            for(name,v)in[("BSCORE",score),("BPEAK",score+500)]{for(i,b)in aun_ir::bcd::pack(i64::from(v),10).iter().enumerate(){cpu.write8(addr(name)+i as u16,*b);}}
            let add_old=cpu.call(&mut hal,out.symbols["cur_add"],0,1_000_000);let hud_old=cpu.call(&mut hal,out.symbols["cur_hud"],0,1_000_000);let old_line:Vec<_>=(0..9).map(|i|cpu.read8(0x9000+i)).collect();
            let add_bcd=cpu.call(&mut hal,out.symbols["bcd_add"],0,1_000_000);let hud_bcd=cpu.call(&mut hal,out.symbols["bcd_hud"],0,1_000_000);let bcd_line:Vec<_>=(0..9).map(|i|cpu.read8(0x9000+i)).collect();assert_eq!(bcd_line,old_line);
            for (binary,decimal) in [("SCORE","BSCORE"),("PEAK","BPEAK")] {
                let value=u32::from_le_bytes(std::array::from_fn(|i|cpu.read8(addr(binary)+i as u16)));let packed:Vec<_>=(0..5).map(|i|cpu.read8(addr(decimal)+i)).collect();assert_eq!(aun_ir::bcd::unpack(&packed,10),Some(u64::from(value)));if binary=="SCORE"{assert_eq!(old_line,format!("{value:>9}").as_bytes());}
            }
            let old=add_old+hud_old;let new=add_bcd+hud_bcd;total_old+=old;total_bcd+=new;
            eprintln!("SCOREPATH base={base} mult={mult} buff={buff} lil={lil} score={score}: u32={add_old}+{hud_old}={old}, bcd={add_bcd}+{hud_bcd}={new}");
            assert!(new<old,"whole path regressed: {new} >= {old}");
        }
    }
    eprintln!("SCOREPATH total: u32={total_old} bcd={total_bcd}, code={} stack={}",out.resident_bin.len(),out.max_stack_bytes.expect("complete final-code stack bound"));
}

#[test]
fn z80_e2e_bcd_fast_comparison_all_relations(){
    for n in [1u8,2,3,8,16] {
        let src=format!(r#"static mut A:bcd<{n}>;static mut B:bcd<{n}>;static mut R:u8;
        pub fn main(){{let mut r:u8=0u8;if A==B{{r=r|1u8;}}if A!=B{{r=r|2u8;}}if A<B{{r=r|4u8;}}if A<=B{{r=r|8u8;}}if A>B{{r=r|16u8;}}if A>=B{{r=r|32u8;}}R=r;}}"#);
        let p=aun_front::compile_str(0,&src).unwrap();let out=aun_z80::compile_z80_with_options(&p,&[],CompileOptions::release()).unwrap();let addr=|name:&str|out.globals.iter().find(|g|g.name==name).unwrap().addr;let mut cpu=Z80::new();let mut hal=MockHal::default();cpu.ram[out.code_origin as usize..out.code_origin as usize+out.resident_bin.len()].copy_from_slice(&out.resident_bin);
        let modulus=aun_ir::bcd::modulus(n);let mut values=vec![0,1,modulus-1,modulus/2];for x in [9,10,99,100,999,1000]{if x<modulus{values.push(x);}}
        for &a in &values{for &b in &values{for(name,value)in[("A",a),("B",b)]{for(i,byte)in aun_ir::bcd::pack(value as i64,n).iter().enumerate(){cpu.write8(addr(name)+i as u16,*byte);}}cpu.call(&mut hal,out.symbols["main"],0,100000);let expected=if a==b{1|8|32}else if a<b{2|4|8}else{2|16|32};assert_eq!(cpu.read8(addr("R")),expected,"n={n}: {a} vs {b}");}}
    }
}

#[test]
fn z80_e2e_bcd_issue139_to_ascii_and_digits_lsd() {
    let src = r#"
        static mut BSCORE10: bcd<10> = 0;
        static mut DIG: [u8; 10] = [0u8; 10];
        static mut LINE: [u8; 16] @ 0x9000;
        pub fn d10_native_lsd() {
            let mut k: u8 = 9u8;
            for d in BSCORE10.digits_lsd() {
                LINE[k as u16] = b'0' +% d;
                k = k -% 1u8;
            }
            while k != 0xFFu8 {
                LINE[k as u16] = b' ';
                k = k -% 1u8;
            }
        }
        pub fn d10_to_ascii() {
            BSCORE10.to_ascii(&mut DIG);
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front compile");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("z80 release compile");
    assert!(
        !out.asm_listing.contains("ldir"),
        "neither d10_to_ascii nor d10_native_lsd should emit ldir operand snapshots:\n{}",
        out.asm_listing
    );
    let addr = |name: &str| out.globals.iter().find(|g| g.name == name).unwrap().addr;
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    for &val in &[0u64, 123456, 98765432, 9_999_999_999] {
        for (i, b) in aun_ir::bcd::pack(val as i64, 10).iter().enumerate() {
            cpu.write8(addr("BSCORE10") + i as u16, *b);
        }
        let t_ascii = cpu.call(&mut hal, out.symbols["d10_to_ascii"], 0, 100_000);
        let got_ascii: Vec<u8> = (0..10).map(|i| cpu.read8(addr("DIG") + i)).collect();
        assert_eq!(got_ascii, format!("{val:010}").as_bytes());
        assert!(
            t_ascii <= 620,
            "bcd<10> to_ascii should be ~570 T (was 1,137 T), got {t_ascii} T"
        );

        let t_lsd = cpu.call(&mut hal, out.symbols["d10_native_lsd"], 0, 100_000);
        let got_line: Vec<u8> = (0..10).map(|i| cpu.read8(0x9000 + i)).collect();
        assert_eq!(got_line, format!("{val:>10}").as_bytes());
        eprintln!("issue139 val={val}: to_ascii={t_ascii} T, digits_lsd={t_lsd} T");
    }
}

#[test]
fn z80_e2e_phase3_range_annotations_casts_and_vrp() {
    let src = r#"
        type Vol = u8 in 0..=15;
        pub fn clamp_vol(x: u16) -> u8 {
            let v: Vol = x as| _;
            v
        }
        pub fn wrap_pow2(x: u8) -> u8 {
            let v: Vol = x as% _;
            v
        }
        pub fn wrap_ten(x: u8) -> u8 {
            let v: u8 in 0..=9 = x as% _;
            v
        }
        pub fn wrap_signed(x: i8) -> i8 {
            let v: i8 in -3..=3 = x as% _;
            v
        }
        pub fn checked_vol(x: u8) -> u8 {
            let v: Vol = x as! _;
            v & 15u8
        }
        pub fn ranged_param_vrp(v: Vol) -> u8 {
            v & 15u8
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front compile");
    let out_rel = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("z80 release compile");
    // In release, ranged_param_vrp receives a callee-entry assert that VRP uses to fold `v & 15u8`!
    let rpv = out_rel
        .asm_listing
        .split("\nranged_param_vrp:\n")
        .nth(1)
        .unwrap()
        .split("\n\n")
        .next()
        .unwrap();
    assert!(
        !rpv.contains("and 0x0F") && !rpv.contains("and 15"),
        "ranged_param_vrp should fold redundant `v & 15u8` via VRP in release:\n{rpv}"
    );
    // Power-of-two `as% Vol` should lower to `and 0x0F` without division/remainder!
    let wp2 = out_rel
        .asm_listing
        .split("\nwrap_pow2:\n")
        .nth(1)
        .unwrap()
        .split("\n\n")
        .next()
        .unwrap();
    assert!(
        !wp2.contains("__aun_udiv"),
        "wrap_pow2 must use bitwise mask, not division:\n{wp2}"
    );

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out_rel.code_origin as usize..out_rel.code_origin as usize + out_rel.resident_bin.len()]
        .copy_from_slice(&out_rel.resident_bin);
    for &(x, exp) in &[(0u16, 0u8), (7, 7), (15, 15), (16, 15), (300, 15), (65535, 15)] {
        cpu.call(&mut hal, out_rel.symbols["clamp_vol"], x, 100_000);
        assert_eq!(cpu.a, exp, "clamp_vol({x})");
    }
    for x in [0u8, 1, 15, 16, 31, 255] {
        cpu.a = x;
        cpu.call(&mut hal, out_rel.symbols["wrap_pow2"], u16::from(x), 100_000);
        assert_eq!(cpu.a, x & 15, "wrap_pow2({x})");
        cpu.a = x;
        cpu.call(&mut hal, out_rel.symbols["wrap_ten"], u16::from(x), 100_000);
        assert_eq!(cpu.a, x % 10, "wrap_ten({x})");
    }
    for x in [-10i8, -4, -3, -1, 0, 1, 3, 4, 10] {
        cpu.a = x as u8;
        cpu.call(&mut hal, out_rel.symbols["wrap_signed"], u16::from(x as u8), 100_000);
        let expected = ((i16::from(x) + 3).rem_euclid(7) - 3) as i8;
        assert_eq!(cpu.a as i8, expected, "wrap_signed({x})");
    }
    for x in 0u8..=15 {
        cpu.a = x;
        cpu.call(&mut hal, out_rel.symbols["checked_vol"], u16::from(x), 100_000);
        assert_eq!(cpu.a, x, "checked_vol({x})");
        cpu.a = x;
        cpu.call(&mut hal, out_rel.symbols["ranged_param_vrp"], u16::from(x), 100_000);
        assert_eq!(cpu.a, x, "ranged_param_vrp({x})");
    }

    // In debug mode, out-of-range inputs to `checked_vol` and `ranged_param_vrp` must trap!
    let out_dbg = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::debug())
        .expect("z80 debug compile");
    for name in ["checked_vol", "ranged_param_vrp"] {
        let mut cpu = Z80::new();
        cpu.ram
            [out_dbg.code_origin as usize..out_dbg.code_origin as usize + out_dbg.resident_bin.len()]
            .copy_from_slice(&out_dbg.resident_bin);
        cpu.sp = 0xF000;
        cpu.push16(0xFFFF);
        cpu.a = 16;
        cpu.pc = out_dbg.symbols[name];
        while !cpu.halted && cpu.pc != out_dbg.symbols["__aun_panic"] {
            assert!(cpu.steps < 100_000);
            cpu.step(&mut hal);
        }
        assert!(!cpu.halted, "debug {name}(16) must trap");
        assert_eq!(cpu.a, aun_ir::PanicCode::AssertionFailed as u8);
    }
}

/// Compiles `src` and returns its sdasz80 text and the `u16` that `pub fn run(seed: u8)` yields
/// for each seed.
fn run_seeds(tag: &str, src: &str, opts: CompileOptions, seeds: &[u8]) -> (String, Vec<u16>) {
    let prog = aun_front::compile_str(0, src).expect("compile should succeed");
    let opts = CompileOptions {
        ram_base: 0xC000,
        ..opts
    };
    let (sdas, _ram, stack_bound) =
        compile_z80_sdasz80(tag, &prog, opts).expect("compile_z80_sdasz80 should succeed");
    let tmp = TempDirGuard::new(tag);
    let s = tmp.path.join(format!("{tag}.s"));
    let rel = tmp.path.join(format!("{tag}.rel"));
    fs::write(&s, &sdas).unwrap();
    assemble_sdasz80(&s, &rel);
    // Orders the areas the linker script expects.
    let stub_s = tmp.path.join("stub.s");
    let stub_rel = tmp.path.join("stub.rel");
    fs::write(
        &stub_s,
        "\t.module stub\n\t.area _DATA\n\t.area _INITIALIZED\n\t.area _INITIALIZER\n\t.area _CODE\n",
    )
    .unwrap();
    assemble_sdasz80(&stub_s, &stub_rel);
    let img = link_sdldz80(&tmp.path.join("img"), &[stub_rel.as_path(), rel.as_path()]);
    let mut vm = DriverVm::from_image(img);
    let entry = vm.sym("_run");
    let results = seeds
        .iter()
        .map(|&seed| {
            vm.cpu.sp = 0xF000;
            vm.cpu.write8(0xFFFF, 0x76);
            vm.cpu.push16(0xFFFF);
            vm.cpu.a = seed;
            vm.cpu.pc = entry;
            vm.cpu.halted = false;
            let start = vm.cpu.steps;
            let mut min_sp = vm.cpu.sp;
            while !vm.cpu.halted {
                assert!(vm.cpu.steps - start < 1_000_000);
                vm.cpu.step(&mut vm.hal);
                min_sp = min_sp.min(vm.cpu.sp);
            }
            assert_eq!(vm.cpu.sp, 0xF000);
            // The static bound is a guarantee for a caller entering the exported `_run`.
            let used = 0xF000 - min_sp;
            assert!(used <= *stack_bound.function_bounds.get("_run").expect("complete final-code bound for the tested entry"), "{tag}: used {used} B of stack, bound {stack_bound} B");
            vm.cpu.de()
        })
        .collect();
    (sdas, results)
}

#[test]
fn z80_e2e_slice_params_are_split_into_registers() {
    let src = format!(
        r#"
        static mut OUT: [u8; 8] = [0u8; 8];
        const LONG: [u8; 300] = [3u8; 300];

        #[inline(never)]
        fn sum_at(base: u8, s: &const [u8]) -> u16 {{
            let mut sum: u16 = base as u16;
            let mut i: u16 = 0u16;
            while i < s.len() {{
                sum = sum +% (s[i] as u16);
                i = i +% 1u16;
            }}
            sum
        }}

        #[inline(never)]
        fn forward(s: &const [u8], extra: u8) -> u16 {{
            sum_at(extra, s) +% s.len()
        }}

        #[inline(never)]
        fn wide(s: &const [u8]) -> u16 {{
            sum_at(0u8, s)
        }}

        #[inline(never)]
        fn fill(dst: &mut [u8], v: u8) {{
            let mut i: u16 = 0u16;
            while i < dst.len() {{
                dst[i] = v +% (i as u8);
                i = i +% 1u16;
            }}
        }}

        #[inline(never)]
        fn late(a: u8, b: u8, c: u8, s: &const [u8], d: u8) -> u16 {{
            sum_at(a +% b +% c, s) +% (d as u16)
        }}

        struct Holder {{
            text: &const [u8],
        }}

        #[inline(never)]
        pub fn public_len(s: &const [u8]) -> u16 {{
            s.len()
        }}

        #[inline(never)]
        fn identity(s: &const [u8]) -> &const [u8] {{
            s
        }}

        #[inline(never)]
        fn rebuilt(s: &const [u8]) -> u16 {{
            let h: Holder = Holder {{ text: s }};
            public_len(s) +% sum_at(0u8, h.text) +% sum_at(0u8, identity(s))
        }}

        pub fn run(seed: u8) -> u16 {{
            fill(&mut OUT, seed);
            let chosen: &const [u8] = if seed > 4u8 {{ b"{long}" }} else {{ b"xy" }};
            let mut acc: u16 = forward(b"ABC", seed) +% forward(b"", 7u8);
            acc = acc +% wide(&LONG) +% sum_at(1u8, chosen);
            acc = acc +% late(seed, 2u8, 3u8, b"hi", seed);
            acc = acc +% rebuilt(b"MN");
            acc +% sum_at(seed, &OUT)
        }}
    "#,
        long = "z".repeat(40)
    );
    let sum = |s: &[u8]| s.iter().map(|&b| u16::from(b)).sum::<u16>();
    let expected = |seed: u8| {
        let out: Vec<u8> = (0..8).map(|i| seed.wrapping_add(i)).collect();
        let chosen = if seed > 4 { "z".repeat(40) } else { "xy".into() };
        let forward = u16::from(seed) + sum(b"ABC") + 3 + 7;
        let late = u16::from(seed.wrapping_add(5)) + sum(b"hi") + u16::from(seed);
        forward
            + 900
            + 1
            + sum(chosen.as_bytes())
            + late
            + 2
            + 2 * sum(b"MN")
            + u16::from(seed)
            + sum(&out)
    };
    for (tag, opts) in [
        ("slice_rel", CompileOptions::release()),
        ("slice_dbg", CompileOptions::default()),
    ] {
        let (sdas, got) = run_seeds(tag, &src, opts, &[0, 9, 250]);
        assert_eq!(got, [expected(0), expected(9), expected(250)], "{tag}");
        // `forward(b"ABC", seed)`: pointer in HL, 8-bit length in E.
        assert!(sdas.contains("ld e, #0x03"), "{tag}:\n{sdas}");
    }
}

#[test]
fn z80_e2e_fourth_and_fifth_u8_params_use_b_and_d() {
    let src = r#"
        static mut LOG: [u8; 8] = [0u8; 8];
        const T: [u8; 4] = [11u8, 22u8, 33u8, 44u8];

        #[inline(never)]
        fn put(a: u8, b: u8, c: u8, d: u8, e: u8) {
            LOG[0u16] = a;
            LOG[1u16] = b;
            LOG[2u16] = c;
            LOG[3u16] = d;
            LOG[4u16] = e;
        }

        #[inline(never)]
        fn wide_first(p: u16, b: u8, c: u8, d: u8) {
            LOG[5u16] = (p as u8) +% b;
            LOG[6u16] = c;
            LOG[7u16] = d;
        }

        #[inline(never)]
        fn mix() -> u16 {
            let mut h: u16 = 0u16;
            for i in 0u8..8u8 {
                h = (h *% 31u16) +% (LOG[i as u16] as u16);
            }
            h
        }

        pub fn run(seed: u8) -> u16 {
            let mut h: u16 = 0u16;
            put(1u8, 2u8, 3u8, 4u8, 5u8);
            wide_first(0x1234u16, 1u8, 2u8, 3u8);
            h = h +% mix();
            put(6u8, 7u8, 8u8, 9u8, 10u8);
            wide_first(0x0102u16, 4u8, 5u8, 6u8);
            h = h +% mix();
            for i in 0u8..4u8 {
                let x: u8 = seed +% i;
                let y: u8 = x *% 3u8;
                put(i, x, y, y +% 1u8, T[i as u16]);
                wide_first(seed as u16, x, y, x ^ y);
                h = (h *% 7u16) +% mix() +% (x as u16) +% (y as u16);
            }
            put(1u8, 1u8, 1u8, 1u8, 1u8);
            put(2u8, 2u8, 2u8, 2u8, 2u8);
            h +% mix()
        }
    "#;
    let expected = |seed: u8| {
        let mix = |log: &[u8; 8]| {
            log.iter()
                .fold(0u16, |h, &v| h.wrapping_mul(31).wrapping_add(v.into()))
        };
        let mut log = [1, 2, 3, 4, 5, 0x35, 2, 3];
        let mut h = mix(&log);
        log = [6, 7, 8, 9, 10, 0x06, 5, 6];
        h = h.wrapping_add(mix(&log));
        for i in 0u8..4 {
            let x = seed.wrapping_add(i);
            let y = x.wrapping_mul(3);
            let t = [11, 22, 33, 44][usize::from(i)];
            log = [i, x, y, y.wrapping_add(1), t, seed.wrapping_add(x), y, x ^ y];
            h = h
                .wrapping_mul(7)
                .wrapping_add(mix(&log))
                .wrapping_add(x.into())
                .wrapping_add(y.into());
        }
        log[..5].fill(2);
        h.wrapping_add(mix(&log))
    };
    for (tag, opts) in [
        ("regarg_rel", CompileOptions::release()),
        ("regarg_dbg", CompileOptions::default()),
    ] {
        let (sdas, got) = run_seeds(tag, src, opts, &[0, 5, 200]);
        assert_eq!(got, [expected(0), expected(5), expected(200)], "{tag}");
        assert!(sdas.contains("ld b, #0x04"), "{tag}:\n{sdas}");
        assert!(sdas.contains("ld d, #0x05"), "{tag}:\n{sdas}");
        // A computed fourth argument waits on the stack until the first three are placed.
        assert!(sdas.contains("ex (sp), hl"), "{tag}:\n{sdas}");
    }
}

#[test]
fn z80_e2e_byte_sized_u16_locals_and_entry_param_shuffles() {
    let src = r#"
        static mut LINE: [u8; 44] = [0u8; 44];

        #[inline(never)]
        fn put(pos_in: u8, s: &const [u8]) {
            let mut pos: u8 = pos_in;
            let n: u16 = s.len();
            let mut i: u16 = 0u16;
            while i < n && pos < 44u8 {
                let ch: u8 = s[i];
                if ch == 0u8 {
                    i = n;
                } else {
                    LINE[pos as u16] = ch;
                    pos = pos +% 1u8;
                    i = i +% 1u16;
                }
            }
        }

        #[inline(never)]
        fn pick(a: u8, b: u8) -> u16 {
            // A byte-valued `u16` copied into another local must stay 16-bit.
            let t: u16 = if a != 0u8 { 2u16 } else if b != 0u8 { 1u16 } else { 0u16 };
            let u: u16 = t;
            (u << 8u16) +% t
        }

        #[inline(never)]
        fn row(r: u8, s: &const [u8], x: u8) -> u16 {
            ((r as u16) << 8u16) +% s.len() +% (x as u16)
        }

        #[inline(never)]
        fn sum() -> u16 {
            let mut h: u16 = 0u16;
            for i in 0u8..44u8 {
                h = (h *% 3u16) +% (LINE[i as u16] as u16);
            }
            h
        }

        pub fn run(seed: u8) -> u16 {
            for i in 0u8..44u8 {
                LINE[i as u16] = 0u8;
            }
            put(seed, b"HELLO");
            put(40u8, b"WORLD");
            put(2u8, b"A\x00B");
            put(9u8, b"");
            sum() +% pick(seed & 1u8, seed & 2u8) +% row(seed, b"xyz", seed)
        }
    "#;
    let expected = |seed: u8| {
        let mut line = [0u8; 44];
        let mut put = |pos: u8, s: &[u8]| {
            for (k, &ch) in s.iter().enumerate() {
                let p = usize::from(pos) + k;
                if p >= 44 || ch == 0 {
                    break;
                }
                line[p] = ch;
            }
        };
        put(seed, b"HELLO");
        put(40, b"WORLD");
        put(2, b"A\0B");
        let sum = line
            .iter()
            .fold(0u16, |h, &v| h.wrapping_mul(3).wrapping_add(v.into()));
        let t: u16 = if seed & 1 != 0 { 2 } else if seed & 2 != 0 { 1 } else { 0 };
        let row = (u16::from(seed) << 8) + 3 + u16::from(seed);
        sum.wrapping_add((t << 8) + t).wrapping_add(row)
    };
    for (tag, opts) in [
        ("narrow_rel", CompileOptions::release()),
        ("narrow_dbg", CompileOptions::default()),
    ] {
        let seeds = [0u8, 1, 2, 3, 41, 43, 44, 200];
        let (sdas, got) = run_seeds(tag, src, opts, &seeds);
        let want: Vec<u16> = seeds.iter().map(|&s| expected(s)).collect();
        assert_eq!(got, want, "{tag}");
        if tag == "narrow_rel" {
            // The byte-sized length is compared as a byte.
            let put = sdas.split("\nput:").nth(1).unwrap().split("\n\n").next().unwrap();
            assert!(!put.contains("sbc hl"), "{put}");
        }
    }
}


#[test]
fn z80_e2e_iy_pointer_survives_32bit_mul_div_helpers() {
    // `SEGS[wi]` lives in `IY` across 32-bit helpers that use `IY` as their frame pointer.
    let src = r#"
        struct Seg { lo: u8, k: i16, m: u32, q: q8_8 }
        const SEGS: [Seg; 4] = [
            Seg { lo: 1u8, k: 3i16, m: 100003u32, q: 2.0q8_8 },
            Seg { lo: 2u8, k: -7i16, m: 7u32, q: -2.0q8_8 },
            Seg { lo: 0u8, k: 300i16, m: 65537u32, q: 0.5q8_8 },
            Seg { lo: 5u8, k: -1i16, m: 3u32, q: 4.0q8_8 },
        ];
        struct Ball { x: i16, y: i16, px: u8, acc: u32, sat: u32, s: u32, f: q8_8 }
        static mut BALLS: [Ball; 2] = [Ball { x: 0i16, y: 0i16, px: 0u8, acc: 0u32, sat: 0u32, s: 0u32, f: 0.0q8_8 }; 2];

        #[inline(never)]
        fn step(bi: u16) {
            let px: u8 = BALLS[bi].px;
            for wi in 0u16..4u16 {
                if px < SEGS[wi].lo { continue; }
                BALLS[bi].x = (((BALLS[bi].y as i32) *% (SEGS[wi].k as i32)) >> 4i32) as i16;
                BALLS[bi].acc = BALLS[bi].acc *% SEGS[wi].m;
                BALLS[bi].sat = BALLS[bi].sat *| SEGS[wi].m;
                let a: u32 = BALLS[bi].acc;
                let d: u32 = SEGS[wi].m +% 3u32;
                BALLS[bi].s = BALLS[bi].s +% (a / d) +% (a % d);
                BALLS[bi].f = BALLS[bi].f / SEGS[wi].q;
            }
        }

        pub fn run(seed: u8) -> u16 {
            BALLS[1u16].x = 0i16;
            BALLS[1u16].y = (seed as i16) -% 50i16;
            BALLS[1u16].px = seed & 7u8;
            BALLS[1u16].acc = (seed as u32) *% 12345u32 +% 1u32;
            BALLS[1u16].sat = (seed as u32) +% 2u32;
            BALLS[1u16].s = 0u32;
            BALLS[1u16].f = 3.0q8_8;
            step(1u16);
            let b: u32 = BALLS[1u16].acc ^ BALLS[1u16].sat ^ BALLS[1u16].s;
            (BALLS[1u16].x as u16) ^ (b as u16) ^ ((b >> 16u32) as u16) ^ (BALLS[1u16].f.raw() as u16)
        }
    "#;
    let segs: [(u8, i16, u32, i32); 4] =
        [(1, 3, 100003, 512), (2, -7, 7, -512), (0, 300, 65537, 128), (5, -1, 3, 1024)];
    let expected = |seed: u8| {
        let px = seed & 7;
        let y = i16::from(seed).wrapping_sub(50);
        let (mut x, mut acc, mut sat, mut s, mut f) = (
            0i16,
            u32::from(seed).wrapping_mul(12345).wrapping_add(1),
            u32::from(seed) + 2,
            0u32,
            3 * 256i32,
        );
        for &(lo, k, m, q) in &segs {
            if px < lo {
                continue;
            }
            x = ((i32::from(y) * i32::from(k)) >> 4) as i16;
            acc = acc.wrapping_mul(m);
            sat = sat.saturating_mul(m);
            let d = m.wrapping_add(3);
            s = s.wrapping_add(acc / d).wrapping_add(acc % d);
            assert_eq!((f << 8) % q, 0, "test values must divide exactly");
            f = (f << 8) / q;
        }
        let b = acc ^ sat ^ s;
        (x as u16) ^ (b as u16) ^ ((b >> 16) as u16) ^ (f as i16 as u16)
    };
    for (tag, opts) in [
        ("iy32_rel", CompileOptions::release()),
        ("iy32_dbg", CompileOptions::default()),
    ] {
        let seeds = [0u8, 1, 2, 5, 7, 63, 200, 255];
        let (sdas, got) = run_seeds(tag, src, opts, &seeds);
        let want: Vec<u16> = seeds.iter().map(|&s| expected(s)).collect();
        assert_eq!(got, want, "{tag}");
        let step = sdas.split("\nstep:").nth(1).unwrap().split("\n\n").next().unwrap();
        assert!(step.contains("(iy)"), "{tag}: SEGS should stay in IY:\n{step}");
        assert!(step.contains("call __aun_mul32"), "{tag}:\n{step}");
    }
}

#[test]
fn z80_e2e_issue111_runtime_start_countdowns_use_byte_latches() {
    // The `collide_walls` shapes from #111: runtime or Phi starts and ends, an IX-strided
    // element and `continue`. Each should count down in one byte register.
    let src = r#"
        struct Seg { min_x: u8, max_x: u8, min_y: u16, max_y: u16, x1: i16, y1: i16, nx: i16, ny: i16, pad: [u8; 11] }
        const SEGS: [Seg; 4] = [
            Seg { min_x: 1u8, max_x: 9u8, min_y: 2u16, max_y: 3u16, x1: 1i16, y1: 2i16, nx: 3i16, ny: 4i16, pad: [0u8; 11] },
            Seg { min_x: 5u8, max_x: 9u8, min_y: 2u16, max_y: 3u16, x1: 1i16, y1: 2i16, nx: 30i16, ny: 4i16, pad: [0u8; 11] },
            Seg { min_x: 50u8, max_x: 9u8, min_y: 2u16, max_y: 3u16, x1: 1i16, y1: 2i16, nx: 300i16, ny: 4i16, pad: [0u8; 11] },
            Seg { min_x: 0u8, max_x: 9u8, min_y: 2u16, max_y: 3u16, x1: 1i16, y1: 2i16, nx: 3000i16, ny: 4i16, pad: [0u8; 11] },
        ];
        static mut HIT: u16 = 0u16;
        static mut BIG: [u8; 300] = [1u8; 300];

        #[inline(never)]
        fn t3(start: u8, bx: u8) { for wi in (start as u16)..4u16 { if bx < SEGS[wi].min_x { continue; } HIT = HIT +% (SEGS[wi].nx as u16); } }
        #[inline(never)]
        fn t4(bx: u8) { let ws: u16 = if bx < 10u8 { 2u16 } else { 0u16 }; for wi in ws..4u16 { if bx < SEGS[wi].min_x { continue; } HIT = HIT +% (SEGS[wi].nx as u16); } }
        #[inline(never)]
        fn t5(bx: u8) { let we: u16 = if bx < 10u8 { 2u16 } else { 4u16 }; for wi in 0u16..we { if bx < SEGS[wi].min_x { continue; } HIT = HIT +% (SEGS[wi].nx as u16); } }
        #[inline(never)]
        fn t6(bx: u8, by: u16) {
            let mut ws: u16 = 0u16; let mut we: u16 = 0u16;
            if by < 161u16 { ws = 0u16; we = 1u16; }
            else if by < 246u16 { ws = if bx < 20u8 { 2u16 } else { 0u16 }; we = 4u16; }
            else { ws = if bx < 120u8 { 1u16 } else { 0u16 }; we = 4u16; }
            for wi in ws..we { if bx < SEGS[wi].min_x { continue; } HIT = HIT +% (SEGS[wi].nx as u16); }
        }
        // More than 255 iterations: stays a 16-bit count.
        #[inline(never)]
        fn wide(start: u16) { for i in start..300u16 { HIT = HIT +% (BIG[i] as u16); } }

        pub fn run(seed: u8) -> u16 {
            HIT = 0u16;
            t3(seed & 7u8, seed);
            t4(seed);
            t5(seed);
            t6(seed, (seed as u16) *% 2u16);
            wide((seed as u16) *% 3u16);
            HIT
        }
    "#;
    let segs: [(u8, u16); 4] = [(1, 3), (5, 30), (50, 300), (0, 3000)];
    let walk = |hit: &mut u16, bx: u8, ws: u16, we: u16| {
        for wi in ws..we {
            let (min_x, nx) = segs[wi as usize];
            if bx >= min_x {
                *hit = hit.wrapping_add(nx);
            }
        }
    };
    let expected = |seed: u8| {
        let mut hit = 0u16;
        walk(&mut hit, seed, u16::from(seed & 7), 4);
        walk(&mut hit, seed, if seed < 10 { 2 } else { 0 }, 4);
        walk(&mut hit, seed, 0, if seed < 10 { 2 } else { 4 });
        let by = u16::from(seed) * 2;
        let (ws, we) = if by < 161 {
            (0, 1)
        } else if by < 246 {
            (if seed < 20 { 2 } else { 0 }, 4)
        } else {
            (if seed < 120 { 1 } else { 0 }, 4)
        };
        walk(&mut hit, seed, ws, we);
        hit.wrapping_add(300u16.saturating_sub(u16::from(seed) * 3))
    };
    for (tag, opts) in [
        ("i111_rel", CompileOptions::release()),
        ("i111_dbg", CompileOptions::default()),
    ] {
        let seeds = [0u8, 1, 3, 4, 5, 7, 9, 10, 60, 81, 100, 123, 130, 200, 255];
        let (sdas, got) = run_seeds(tag, src, opts, &seeds);
        let want: Vec<u16> = seeds.iter().map(|&s| expected(s)).collect();
        assert_eq!(got, want, "{tag}");
        if tag == "i111_rel" {
            for name in ["t3", "t4", "t5", "t6"] {
                let body = sdas
                    .split(&format!("\n{name}:"))
                    .nth(1)
                    .unwrap()
                    .split("\n\n")
                    .next()
                    .unwrap();
                assert!(!body.contains("inc bc") && !body.contains("dec bc"), "{name}:\n{body}");
                assert!(body.contains("dec b\n") || body.contains("djnz"), "{name}:\n{body}");
            }
        }
    }
}

#[test]
fn z80_e2e_loop_carried_copies_skip_continue_edges() {
    // #110: `bx` / `by` change only on the hit path. The continue edges must not copy `by`
    // back to its own slot.
    let src = r#"
        struct Seg { min_x: u8, max_x: u8, min_y: u16, nx: i16 }
        const SEGS: [Seg; 4] = [
            Seg { min_x: 1u8, max_x: 9u8, min_y: 2u16, nx: 3i16 },
            Seg { min_x: 5u8, max_x: 200u8, min_y: 300u16, nx: 30i16 },
            Seg { min_x: 0u8, max_x: 90u8, min_y: 0u16, nx: 300i16 },
            Seg { min_x: 20u8, max_x: 255u8, min_y: 100u16, nx: 3000i16 },
        ];
        static mut HIT: i16 = 0i16;
        static mut BX: u8 = 0u8;
        static mut BY: u16 = 0u16;

        #[inline(never)]
        fn loop_d(bx0: u8, by0: u16) {
            let mut bx: u8 = bx0;
            let mut by: u16 = by0;
            for wi in 0u16..4u16 {
                if bx < SEGS[wi].min_x || bx > SEGS[wi].max_x || by < SEGS[wi].min_y { continue; }
                HIT = HIT +% SEGS[wi].nx +% (by as i16);
                bx = BX; by = BY;
            }
        }

        pub fn run(seed: u8) -> u16 {
            HIT = 0i16;
            BX = seed >> 1u8;
            BY = (seed as u16) *% 3u16;
            loop_d(seed, (seed as u16) *% 5u16);
            HIT as u16
        }
    "#;
    let segs: [(u8, u8, u16, i16); 4] = [(1, 9, 2, 3), (5, 200, 300, 30), (0, 90, 0, 300), (20, 255, 100, 3000)];
    let expected = |seed: u8| {
        let (mut bx, mut by, mut hit) = (seed, u16::from(seed) * 5, 0i16);
        for &(min_x, max_x, min_y, nx) in &segs {
            if bx < min_x || bx > max_x || by < min_y {
                continue;
            }
            hit = hit.wrapping_add(nx).wrapping_add(by as i16);
            bx = seed >> 1;
            by = u16::from(seed) * 3;
        }
        hit as u16
    };
    for (tag, opts) in [
        ("i110_rel", CompileOptions::release()),
        ("i110_dbg", CompileOptions::default()),
    ] {
        let seeds = [0u8, 1, 2, 5, 9, 10, 40, 60, 61, 80, 100, 150, 255];
        let (sdas, got) = run_seeds(tag, src, opts, &seeds);
        let want: Vec<u16> = seeds.iter().map(|&s| expected(s)).collect();
        assert_eq!(got, want, "{tag}");
        if tag == "i110_rel" {
            let body = sdas.split("\nloop_d:").nth(1).unwrap().split("\n\n").next().unwrap();
            // No `ld hl, (m)` that is stored straight back to `m` (labels in between allowed).
            let insts: Vec<&str> =
                body.lines().map(str::trim).filter(|l| !l.is_empty() && !l.ends_with(':')).collect();
            for w in insts.windows(2) {
                if let Some(m) = w[0].strip_prefix("ld hl, ") {
                    assert_ne!(w[1], format!("ld {m}, hl"), "{body}");
                }
            }
        }
    }
}

#[path = "support/tracking_bench.rs"]
mod tracking_bench;

#[test]
fn z80_e2e_loop_element_pointer_passes_ix_to_index_callee() {
    // #75: a loop over `BALLS[bi]` keeps the element pointer in `IX` and calls a callee that
    // takes `bi` through its `IX` entry, also when an inner loop walks a field array of the
    // same element.
    let src = r#"
        struct Ball { x: i16, y: i16, vx: i16, vy: i16, active: u8, cd: [u8; 4], pad: [u8; 20] }
        static mut BALLS: [Ball; 3] = [Ball { x: 0i16, y: 0i16, vx: 0i16, vy: 0i16, active: 0u8, cd: [0u8; 4], pad: [0u8; 20] }; 3];
        static mut T: u16 = 0u16;

        #[inline(never)]
        fn step(bi: u16, sh: u8) -> u8 {
            BALLS[bi].vy = BALLS[bi].vy +% 3i16;
            BALLS[bi].x = BALLS[bi].x +% (BALLS[bi].vx >> (sh as i16));
            BALLS[bi].y = BALLS[bi].y +% (BALLS[bi].vy >> (sh as i16));
            if BALLS[bi].y > 100i16 { 0u8 } else { 1u8 }
        }

        #[inline(never)]
        fn frame_a() {
            for bi in 0u16..3u16 {
                if BALLS[bi].active == 0u8 { continue; }
                for _k in 0u8..2u8 { if step(bi, 1u8) == 0u8 { break; } }
                if BALLS[bi].vx > 10i16 { T = T +% 1u16; }
            }
        }

        #[inline(never)]
        fn frame_b() {
            for bi in 0u16..3u16 {
                if BALLS[bi].active == 0u8 { continue; }
                for s in 0u16..4u16 { if BALLS[bi].cd[s] > 0u8 { BALLS[bi].cd[s] = BALLS[bi].cd[s] -% 1u8; } }
                for _k in 0u8..2u8 { if step(bi, 1u8) == 0u8 { break; } }
                if BALLS[bi].vx > 10i16 { T = T +% 1u16; }
            }
        }

        pub fn run(seed: u8) -> u16 {
            T = 0u16;
            for i in 0u16..3u16 {
                let k: u8 = seed +% (i as u8);
                BALLS[i].x = (k as i16) *% 3i16;
                BALLS[i].y = (k as i16) -% 60i16;
                BALLS[i].vx = ((k & 31u8) as i16) -% 8i16;
                BALLS[i].vy = (k >> 3u8) as i16;
                BALLS[i].active = k & 1u8;
                for s in 0u16..4u16 { BALLS[i].cd[s] = (k >> (s as u8)) & 3u8; }
            }
            frame_a();
            frame_b();
            let mut h: u16 = T;
            for i in 0u16..3u16 {
                h = (h *% 31u16) +% (BALLS[i].x as u16) +% (BALLS[i].y as u16) *% 7u16 +% (BALLS[i].vy as u16);
                for s in 0u16..4u16 { h = (h *% 3u16) +% (BALLS[i].cd[s] as u16); }
            }
            h
        }
    "#;
    #[derive(Clone, Copy)]
    struct B {
        x: i16,
        y: i16,
        vx: i16,
        vy: i16,
        active: u8,
        cd: [u8; 4],
    }
    let expected = |seed: u8| {
        let mut balls = [B { x: 0, y: 0, vx: 0, vy: 0, active: 0, cd: [0; 4] }; 3];
        for (i, b) in balls.iter_mut().enumerate() {
            let k = seed.wrapping_add(i as u8);
            b.x = i16::from(k).wrapping_mul(3);
            b.y = i16::from(k).wrapping_sub(60);
            b.vx = i16::from(k & 31) - 8;
            b.vy = i16::from(k >> 3);
            b.active = k & 1;
            for s in 0..4 {
                b.cd[s] = (k >> s) & 3;
            }
        }
        let step = |b: &mut B| {
            b.vy = b.vy.wrapping_add(3);
            b.x = b.x.wrapping_add(b.vx >> 1);
            b.y = b.y.wrapping_add(b.vy >> 1);
            if b.y > 100 { 0 } else { 1 }
        };
        let mut t = 0u16;
        for inner in [false, true] {
            for b in balls.iter_mut() {
                if b.active == 0 {
                    continue;
                }
                if inner {
                    for c in b.cd.iter_mut() {
                        *c = c.saturating_sub(1);
                    }
                }
                for _ in 0..2 {
                    if step(b) == 0 {
                        break;
                    }
                }
                if b.vx > 10 {
                    t = t.wrapping_add(1);
                }
            }
        }
        let mut h = t;
        for b in &balls {
            h = h
                .wrapping_mul(31)
                .wrapping_add(b.x as u16)
                .wrapping_add((b.y as u16).wrapping_mul(7))
                .wrapping_add(b.vy as u16);
            for &c in &b.cd {
                h = h.wrapping_mul(3).wrapping_add(c.into());
            }
        }
        h
    };
    for (tag, opts) in [
        ("i75_rel", CompileOptions::release()),
        ("i75_dbg", CompileOptions::default()),
    ] {
        let seeds = [0u8, 1, 7, 33, 64, 99, 128, 200, 255];
        let (sdas, got) = run_seeds(tag, src, opts, &seeds);
        let want: Vec<u16> = seeds.iter().map(|&s| expected(s)).collect();
        assert_eq!(got, want, "{tag}");
        if tag == "i75_rel" {
            // Neither caller rebuilds the element pointer from `bi` for `step`: it is entered
            // with `IX` already pointing at the element.
            let step = sdas.split("\nstep:").nth(1).unwrap().split("\n\n").next().unwrap();
            assert!(!step.lines().take(4).any(|l| l.contains("pop ix")), "{step}");
            for name in ["frame_a", "frame_b"] {
                let body = sdas.split(&format!("\n{name}:")).nth(1).unwrap().split("\n\n").next().unwrap();
                assert!(body.contains("add ix, de"), "{name}:\n{body}");
            }
        }
    }
}

#[test]
fn z80_e2e_issue123_4byte_ix_iy_disp_124_and_125() {
    let src = r#"
        struct Big128 {
            pad: [u8; 124],
            val: u32,
        }
        struct ArrAt125 {
            pad: u8,
            arr: [u32; 32],
            tail_u8: u8,
        }
        struct OuterBox {
            acc: u32,
            px: u8,
            py: u16,
        }
        struct Pad125Val {
            pad: [u8; 125],
            val: u32,
        }
        static mut BIGS: [Big128; 2] = [
            Big128 { pad: [0u8; 124], val: 0x11223344u32 },
            Big128 { pad: [0u8; 124], val: 0x55667788u32 },
        ];
        static mut OUTERS: [OuterBox; 2] = [
            OuterBox { acc: 0u32, px: 1u8, py: 2u16 },
            OuterBox { acc: 0u32, px: 3u8, py: 4u16 },
        ];
        static mut ARR_ITEM: ArrAt125 = ArrAt125 { pad: 7u8, arr: [0u32; 32], tail_u8: 9u8 };
        static mut INNER_125: [Pad125Val; 2] = [
            Pad125Val { pad: [10u8; 125], val: 100u32 },
            Pad125Val { pad: [12u8; 125], val: 200u32 },
        ];
        static mut OUT_A: u32;
        static mut OUT_B: u32;
        static mut OUT_C: u32;
        static mut OUT_D: u32;

        #[inline(never)]
        fn bump_param_arr125(s: &mut ArrAt125, delta: u32) -> u32 {
            // `s` is promoted to IX; `s.arr` has disp=1, `s.arr[31]` folds to disp=125!
            let cur: u32 = s.arr[31u16];
            let next: u32 = cur +% delta;
            s.arr[31u16] = next;
            s.pad = s.pad +% 1u8;
            s.arr[0u16] = s.arr[0u16] +% 1u32;
            s.arr[31u16]
        }

        #[inline(never)]
        fn inner_iy_and_outer_ix(bi: u16, add_v: u32) -> u32 {
            // `OUTERS[bi]` hoisted to IX; `BIGS[j]` promoted to IY with 4-byte `val` at disp=124.
            let p_init: u8 = OUTERS[bi].px;
            let py_init: u16 = OUTERS[bi].py;
            for j in 0u16..2u16 {
                BIGS[j].val = BIGS[j].val +% add_v;
                OUTERS[bi].acc =
                    OUTERS[bi].acc +% BIGS[j].val +% (BIGS[j].pad[0u16] as u32);
                BIGS[j].pad[0u16] = BIGS[j].pad[0u16] +% 1u8;
            }
            OUTERS[bi].px = p_init +% 1u8;
            OUTERS[bi].py = py_init +% 1u16;
            OUTERS[bi].acc
        }

        #[inline(never)]
        fn inner_iy_disp125(bi: u16, delta: u32) -> u32 {
            // `OUTERS[bi]` hoisted to IX; `INNER_125[j]` promoted to IY with 4-byte `val` at disp=125.
            let p_init: u8 = OUTERS[bi].px;
            let py_init: u16 = OUTERS[bi].py;
            for j in 0u16..2u16 {
                INNER_125[j].val = INNER_125[j].val +% delta;
                OUTERS[bi].acc =
                    OUTERS[bi].acc +% INNER_125[j].val +% (INNER_125[j].pad[0u16] as u32);
                INNER_125[j].pad[0u16] = INNER_125[j].pad[0u16] +% 1u8;
            }
            OUTERS[bi].px = p_init +% 1u8;
            OUTERS[bi].py = py_init +% 1u16;
            OUTERS[bi].acc
        }

        pub fn main() {
            ARR_ITEM.arr[31u16] = 0x12345678u32;
            OUT_A = bump_param_arr125(&mut ARR_ITEM, 0x01020304u32);
            OUT_B = ARR_ITEM.arr[31u16];
            OUTERS[0u16].acc = 10u32;
            OUTERS[1u16].acc = 20u32;
            OUT_C = inner_iy_and_outer_ix(0u16, 1u32) ^ inner_iy_and_outer_ix(1u16, 1u32);
            OUT_D = inner_iy_disp125(0u16, 5u32);
        }
    "#;
    let p = aun_front::compile_str(0, src).expect("front");
    for (mode, opts) in [("debug", CompileOptions::debug()), ("release", CompileOptions::release())] {
        let out = aun_z80::compile_z80_with_options(&p, &[], opts)
            .unwrap_or_else(|e| panic!("[{mode}]: {e}"));
        let slice_fn = |name: &str| -> String {
            let marker = format!("{name}:\n");
            let rest = out
                .asm_listing
                .split(&marker)
                .nth(1)
                .unwrap_or_else(|| panic!("missing {name} in:\n{}", out.asm_listing));
            rest.split("\n\n").next().unwrap_or(rest).to_string()
        };
        assert!(
            !out.asm_listing.contains("128)"),
            "[{mode}] displacement must never wrap to -128:\n{}",
            out.asm_listing
        );
        for fname in ["bump_param_arr125", "inner_iy_disp125"] {
            let body = slice_fn(fname);
            assert!(
                !body.contains("(ix + 125)") && !body.contains("(iy + 125)"),
                "[{mode}] {fname} must fall back to HL instead of (ix/iy + 125):\n{body}"
            );
        }
        if mode == "release" {
            let iy124_fn = slice_fn("inner_iy_and_outer_ix");
            assert!(
                iy124_fn.contains("(iy + 127)") && iy124_fn.contains("(iy + 124)"),
                "[release] inner_iy_and_outer_ix should use IY at disp=124..127:\n{iy124_fn}"
            );
            let iy125_fn = slice_fn("inner_iy_disp125");
            assert!(
                iy125_fn.contains("iy") && iy125_fn.contains("0x007D"),
                "[release] inner_iy_disp125 should use IY for small offsets and HL+0x007D fallback at disp=125:\n{iy125_fn}"
            );
        }
        let mut cpu = Z80::new();
        let mut hal = MockHal::default();
        cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
            .copy_from_slice(&out.resident_bin);
        let addr = |name: &str| out.globals.iter().find(|g| g.name == name).unwrap().addr;
        let read32 = |cpu: &Z80, a: u16| {
            u32::from_le_bytes([
                cpu.read8(a),
                cpu.read8(a + 1),
                cpu.read8(a + 2),
                cpu.read8(a + 3),
            ])
        };
        cpu.call(&mut hal, out.code_origin, 0, 200_000);
        assert_eq!(read32(&cpu, addr("OUT_A")), 0x1336597Cu32, "[{mode}] OUT_A");
        assert_eq!(read32(&cpu, addr("OUT_B")), 0x1336597Cu32, "[{mode}] OUT_B");
        let sum0 = 10u32.wrapping_add(0x11223345).wrapping_add(0x55667789);
        let sum1 = 20u32
            .wrapping_add(0x11223346 + 1)
            .wrapping_add(0x5566778A + 1);
        assert_eq!(
            read32(&cpu, addr("OUT_C")),
            sum0 ^ sum1,
            "[{mode}] OUT_C"
        );
        // OUT_D = sum0 + (100 + 5 + 10) + (200 + 5 + 12) = sum0 + 332
        assert_eq!(
            read32(&cpu, addr("OUT_D")),
            sum0.wrapping_add(332),
            "[{mode}] OUT_D"
        );
    }
}

#[test]
fn z80_e2e_issue104_child_machine_on_exit_and_pool_free() {
    let src = r#"
        static mut TRACE: [u16; 32];
        static mut LEN: u8;

        fn log(code: u16) {
            let i: u8 = LEN;
            TRACE[i as u16] = code;
            LEN = i +% 1u8;
        }

        machine Child {
            id: u8,
            state A;
            state B { v: u8 };
            initial A;
            transitions { A -> B; B -> A; }
            on A {
                fn on_enter(&mut self) { log(10u16 +% (self.id as u16)); }
                fn on_exit(&mut self) { log(20u16 +% (self.id as u16)); }
            }
            on B {
                fn on_exit(&mut self) { log(30u16 +% (self.id as u16) +% (self.v as u16)); }
            }
        }

        fn mk_child(id: u8) -> Child {
            let mut c: Child = Child::new();
            c.id = id;
            c
        }

        struct Wrapper {
            mid: Child,
            arr: [Child; 2],
        }

        machine Parent {
            shared_c: Child,
            state Idle;
            state Busy {
                first: Child,
                wrap: Wrapper,
            };
            state InGame {
                hud: Child,
                state Stage1 { boss: Child };
                state Stage2;
                initial Stage1;
            };
            initial Idle;
            transitions {
                Idle -> Busy;
                Busy -> Idle;
                Idle -> InGame::Stage1;
                InGame::Stage1 -> InGame::Stage2;
                InGame -> Idle;
            }
            on Busy {
                fn on_exit(&mut self) { log(900u16); }
            }
            on InGame {
                fn on_exit(&mut self) { log(901u16); }
            }
            on InGame::Stage1 {
                fn on_exit(&mut self) { log(902u16); }
                fn next(&mut self) { goto InGame::Stage2; }
            }
            on InGame::Stage2 {
                fn on_exit(&mut self) { log(903u16); }
            }
        }

        static mut P_PARENT: Pool<Parent, 2>;
        static mut P_WRAP: Pool<Wrapper, 2>;

        pub fn main() {
            let mut p: Parent = Parent::new();
            p.shared_c = mk_child(9u8);
            p.goto(Busy {
                first: mk_child(1u8),
                wrap: Wrapper {
                    mid: mk_child(2u8),
                    arr: [mk_child(3u8), mk_child(4u8)],
                },
            });
            LEN = 0u8;
            // Transition Busy -> Idle: first(21), mid(22), arr[0](23), arr[1](24), Busy(900)
            p.goto(Idle);
            // HSM LCA preservation: Stage1 -> Stage2 exits boss(26), Stage1(902) only
            p.goto(InGame::Stage1 {
                hud: mk_child(5u8),
                boss: mk_child(6u8),
            });
            // Skip constructor logs by recording only from here:
            p.next();
            // Stage2 -> Idle exits Stage2(903), hud(25), InGame(901)
            p.goto(Idle);

            // Pool<Parent, 2> free: exits Busy children + Busy(900) BEFORE shared_c(27)
            let mut pm: Parent = Parent::new();
            pm.shared_c = mk_child(7u8);
            let h = P_PARENT.alloc_or_panic(pm);
            P_PARENT.get_mut(h).goto(Busy {
                first: mk_child(8u8),
                wrap: Wrapper {
                    mid: mk_child(1u8),
                    arr: [mk_child(2u8), mk_child(3u8)],
                },
            });
            P_PARENT.free(h);

            // Pool<Wrapper, 2> free: exits mid(24), arr[0](25), arr[1](26)
            let hw = P_WRAP.alloc_or_panic(Wrapper {
                mid: mk_child(4u8),
                arr: [mk_child(5u8), mk_child(6u8)],
            });
            P_WRAP.free(hw);
        }
    "#;
    let p = aun_front::compile_str(0, src).expect("front");
    aun_ir::verify::verify_program(&p).expect("verify");
    for (mode, opts) in [("debug", CompileOptions::debug()), ("release", CompileOptions::release())] {
        let out = aun_z80::compile_z80_with_options(&p, &[], opts)
            .unwrap_or_else(|e| panic!("[{mode}]: {e}"));
        let mut cpu = Z80::new();
        let mut hal = MockHal::default();
        cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
            .copy_from_slice(&out.resident_bin);
        let addr = |name: &str| out.globals.iter().find(|g| g.name == name).unwrap().addr;
        let read16 = |cpu: &Z80, a: u16| u16::from_le_bytes([cpu.read8(a), cpu.read8(a + 1)]);
        cpu.call(&mut hal, out.code_origin, 0, 400_000);
        let len = cpu.read8(addr("LEN")) as usize;
        let trace: Vec<u16> = (0..len)
            .map(|i| read16(&cpu, addr("TRACE") + (i as u16) * 2))
            .collect();
        // Filter out Child::new() on_enter(10) logs to check exact exit sequence:
        let exits: Vec<u16> = trace.iter().copied().filter(|&v| v != 10).collect();
        assert_eq!(
            exits,
            vec![
                // Busy -> Idle
                21, 22, 23, 24, 900,
                // InGame::Stage1 -> InGame::Stage2
                26, 902,
                // InGame::Stage2 -> Idle
                903, 25, 901,
                // P_PARENT.free (Busy -> shared_c)
                28, 21, 22, 23, 900, 27,
                // P_WRAP.free
                24, 25, 26,
            ],
            "[{mode}] full trace={trace:?}"
        );
    }
}

#[test]
fn z80_e2e_issue104_swap_boundary_child_machine_on_exit() {
    let src = r#"
        target pc88sr : z80 {
            space MainRam   @ 0x0100..0x9FFF;
            stack MainStack @ 0x9E00..0x9FFF;
            on_swap(ops: &const [LoadOp]) => mock_swap(ops);
        }
        static mut TRACE: [u16; 8];
        static mut TRACE_LEN: u8;

        extern "asm" {
            fn hal_copy_blob(blob_id: u8 in A, dst: u16 in DE) clobbers(AF, BC, DE, HL);
            fn hal_set_copy_len(len: u16 in HL) clobbers(HL);
        }

        fn log_step(v: u16) {
            let idx: u8 = TRACE_LEN;
            TRACE[idx as u16] = v;
            TRACE_LEN = idx +% 1u8;
        }

        fn mock_swap(ops: &const [LoadOp]) {
            let n: u16 = ops.len();
            let mut i: u16 = 0u16;
            while i < n {
                let op: LoadOp = ops[i];
                hal_set_copy_len(op.size);
                hal_copy_blob(op.blob_id, op.dst);
                i = i +% 1u16;
            }
        }

        machine Sub {
            state Active { tag: u8 };
            initial Active;
            on Active {
                fn on_exit(&mut self) { log_step(200u16 +% (self.tag as u16)); }
            }
        }

        machine App {
            state Home;
            #[swap_boundary]
            state Screen { sub: Sub };
            initial Home;
            transitions {
                Home -> Screen;
                Screen -> Home;
            }
            on Screen {
                fn on_enter(&mut self) { log_step(100u16); }
                fn on_exit(&mut self) { log_step(900u16); }
            }
        }

        pub fn main() {
            let mut app: App = App::new();
            let mut s: Sub = Sub::new();
            s.goto(Active { tag: 7u8 });
            app.goto(Screen { sub: s });
            app.goto(Home);
        }
    "#;
    let hal_res_s = r#"
__mock_copy_len:
    .dw 0
hal_set_copy_len:
    ld (__mock_copy_len), hl
    ret
hal_copy_blob:
    add a, a
    add a, a
    add a, 0xA0
    ld h, a
    ld l, 0
    ld bc, (__mock_copy_len)
    ld a, b
    or c
    ret z
    ldir
    ret
"#;
    let prog = aun_front::compile_str(0, src).expect("front");
    aun_ir::verify::verify_program(&prog).expect("verify");
    let ext_asms = vec![aun_z80::ExternalAsm {
        name: "hal_disk.s".to_string(),
        source: hal_res_s.to_string(),
        owner_state: None,
        is_startup: false,
    }];
    let out = aun_z80::compile_z80_with_external_asms(
        &prog,
        &ext_asms,
        CompileOptions::release(),
    )
    .expect("z80 overlay compile");
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    for ovl in &out.overlays {
        let disk_addr = 0xA000usize + (ovl.id as usize) * 0x0400;
        cpu.ram[disk_addr..disk_addr + ovl.bin.len()].copy_from_slice(&ovl.bin);
    }
    cpu.sp = 0x9FFF;
    cpu.write8(0xFFFF, 0x76);
    cpu.push16(0xFFFF);
    cpu.pc = out.symbols["main"];
    cpu.halted = false;
    while !cpu.halted {
        assert!(cpu.steps < 100_000, "Z80 timeout");
        cpu.step(&mut hal);
    }
    let addr = |name: &str| out.globals.iter().find(|g| g.name == name).unwrap().addr;
    let read16 = |a: u16| u16::from_le_bytes([cpu.read8(a), cpu.read8(a + 1)]);
    let len = cpu.read8(addr("TRACE_LEN")) as usize;
    let trace: Vec<u16> = (0..len).map(|i| read16(addr("TRACE") + (i as u16) * 2)).collect();
    // 200: s.goto(Active { tag: 7 }) self-exits initial Active(tag=0)
    // 100: App::Screen::on_enter
    // 207: Sub::Active::on_exit (tag=7) inside Screen before overlay swap
    // 900: App::Screen::on_exit
    assert_eq!(trace, vec![200, 100, 207, 900]);
}

#[test]
fn z80_e2e_issue127_scan_loops_avoid_unnecessary_ix_promotion() {
    let src = r#"
        struct Line { active: u8, x: u8, y: u8, len: u8, pat: u8 }
        static mut LINES: [Line; 4] = [Line { active: 0u8, x: 0u8, y: 0u8, len: 0u8, pat: 0u8 }; 4];
        static mut MASK: u8 = 0u8;

        #[inline(never)]
        fn toggle(idx: u8) {
            MASK = MASK | (1u8 << idx);
        }

        pub fn clear_lines() {
            for i in 0u8..4u8 {
                if LINES[i].active != 0u8 {
                    toggle(i);
                    LINES[i].active = 0u8;
                }
            }
        }

        struct Sh { act: [u8; 4], x: [i16; 4], y: [i16; 4] }
        static mut ST: Sh = Sh { act: [0u8; 4], x: [0i16; 4], y: [0i16; 4] };

        #[inline(never)]
        pub fn spawn(x: i16, y: i16, parried: bool, clr: u8) {
            for i in 0u8..4u8 {
                if ST.act[i] == 0u8 {
                    let mut flags: u8 = 0x01u8 | ((clr & 0x07u8) << 4u8);
                    if parried { flags = flags | 0x02u8; }
                    ST.act[i] = flags;
                    ST.x[i] = x;
                    ST.y[i] = y;
                    return;
                }
            }
        }

        pub fn run_spawn() {
            spawn(120i16, -40i16, true, 5u8);
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("z80 release");
    let slice_fn = |name: &str| {
        let marker = format!("\n{name}:\n");
        out.asm_listing
            .split(&marker)
            .nth(1)
            .unwrap_or_else(|| panic!("missing {name}"))
            .split("\n\n")
            .next()
            .unwrap()
            .to_string()
    };
    let cl = slice_fn("clear_lines");
    assert!(
        !cl.contains("push ix") && !cl.contains("ld b, 0x00"),
        "clear_lines should keep HL without IX plumbing or dead ld b, 0:\n{cl}"
    );
    assert!(
        cl.contains("push hl") && cl.contains("pop hl") && cl.contains("ld (hl), 0x00"),
        "clear_lines should save HL on stack around call and write (hl):\n{cl}"
    );
    let sp = slice_fn("spawn");
    assert!(
        !sp.contains("push ix") && !sp.contains("ld b, 0x00") && sp.contains("ld (hl), a"),
        "spawn should keep HL directly without IX plumbing:\n{sp}"
    );

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    let addr = |name: &str| out.globals.iter().find(|g| g.name == name).unwrap().addr;
    // Mark LINES[1] and LINES[3] active.
    cpu.write8(addr("LINES") + 5, 1);
    cpu.write8(addr("LINES") + 15, 1);
    cpu.call(&mut hal, out.symbols["clear_lines"], 0, 20_000);
    assert_eq!(cpu.read8(addr("MASK")), 0b1010);
    for i in 0..4u16 {
        assert_eq!(cpu.read8(addr("LINES") + i * 5), 0);
    }
    // Pre-fill ST.act[0] = 1 so spawn picks slot 1.
    cpu.write8(addr("ST"), 1);
    cpu.call(&mut hal, out.symbols["run_spawn"], 0, 20_000);
    assert_eq!(cpu.read8(addr("ST") + 1), 0x53);
    assert_eq!(
        u16::from_le_bytes([cpu.read8(addr("ST") + 4 + 2), cpu.read8(addr("ST") + 4 + 3)]),
        120
    );
    assert_eq!(
        u16::from_le_bytes([cpu.read8(addr("ST") + 12 + 2), cpu.read8(addr("ST") + 12 + 3)]),
        (-40i16) as u16
    );
}

#[test]
fn z80_e2e_issue124_collide_walls_loop_carried_ptr_in_iy() {
    let src = r#"
        struct Orb { x: i16, y: i16, vx: i16, vy: i16, x_px: u8, y_px: u16 }
        struct Seg {
            x1: i16, y1: i16, x2: i16, y2: i16,
            dx: i16, dy: i16, nx: i16, ny: i16,
            min_x: u8, max_x: u8, min_y: u16, max_y: u16,
            kind: u8,
        }
        const SEGS: [Seg; 4] = [
            Seg { x1: 10i16, y1: 10i16, x2: 50i16, y2: 50i16, dx: 40i16, dy: 40i16, nx: 3i16, ny: -2i16, min_x: 5u8, max_x: 80u8, min_y: 5u16, max_y: 120u16, kind: 1u8 },
            Seg { x1: 20i16, y1: 20i16, x2: 60i16, y2: 60i16, dx: 40i16, dy: 40i16, nx: 7i16, ny: 4i16, min_x: 5u8, max_x: 80u8, min_y: 5u16, max_y: 120u16, kind: 2u8 },
            Seg { x1: 30i16, y1: 30i16, x2: 70i16, y2: 70i16, dx: 40i16, dy: 40i16, nx: -5i16, ny: 6i16, min_x: 90u8, max_x: 120u8, min_y: 5u16, max_y: 120u16, kind: 1u8 },
            Seg { x1: 15i16, y1: 15i16, x2: 55i16, y2: 55i16, dx: 40i16, dy: 40i16, nx: 11i16, ny: -3i16, min_x: 5u8, max_x: 80u8, min_y: 5u16, max_y: 120u16, kind: 2u8 },
        ];
        static mut ORBS: [Orb; 2] = [
            Orb { x: 25i16, y: 25i16, vx: 0i16, vy: 0i16, x_px: 40u8, y_px: 40u16 },
            Orb { x: 25i16, y: 25i16, vx: 0i16, vy: 0i16, x_px: 40u8, y_px: 40u16 },
        ];
        static mut HITS: u16 = 0u16;

        #[inline(never)]
        fn nudge(orb: &mut Orb, seg: &Seg) {
            orb.vx = orb.vx +% seg.nx;
            orb.vy = orb.vy +% seg.ny;
            HITS = HITS +% (seg.kind as u16);
        }

        #[inline(never)]
        fn collide_ref(orb: &mut Orb, ws: u16, we: u16) {
            let bx_px: u8 = orb.x_px;
            let by_px: u16 = orb.y_px;
            for wi in ws..we {
                if bx_px < SEGS[wi].min_x || bx_px > SEGS[wi].max_x || by_px < SEGS[wi].min_y || by_px > SEGS[wi].max_y {
                    continue;
                }
                orb.x = orb.x +% SEGS[wi].nx;
                orb.y = orb.y +% SEGS[wi].ny;
                if SEGS[wi].kind == 2u8 {
                    nudge(orb, &SEGS[wi]);
                }
                HITS = HITS +% (SEGS[wi].kind as u16);
            }
        }

        pub fn run(ws: u16) -> u16 {
            HITS = 0u16;
            collide_ref(&mut ORBS[0], ws, 4u16);
            (ORBS[0].x as u16) +% (ORBS[0].vx as u16) +% HITS
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front");
    for (mode, opts) in [("debug", CompileOptions::debug()), ("release", CompileOptions::release())] {
        let out = aun_z80::compile_z80_with_options(&prog, &[], opts)
            .unwrap_or_else(|e| panic!("[{mode}]: {e}"));
        if mode == "release" {
            let body = out
                .asm_listing
                .split("collide_ref:\n")
                .nth(1)
                .expect("collide_ref")
                .split("\n\n")
                .next()
                .unwrap();
            assert!(
                body.contains("push iy")
                    && body.contains("add iy, de")
                    && body.contains("(iy + 20)")
                    && body.contains("(iy + 22)"),
                "collide_ref should promote loop-carried wall pointer to IY:\n{body}"
            );
        }
        let mut cpu = Z80::new();
        let mut hal = MockHal::default();
        cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
            .copy_from_slice(&out.resident_bin);
        if let Some(&init) = out.symbols.get("__aun_startup_init") {
            cpu.call(&mut hal, init, 0, 50_000);
        }
        // ws=0: seg0 (x+=3, HITS+=1), seg1 (x+=7, vx+=7, HITS+=4), seg2 skip, seg3 (x+=11, vx+=11, HITS+=4)
        // x = 25 + 3 + 7 + 11 = 46, vx = 7 + 11 = 18, HITS = 1 + 4 + 4 = 9 => 73
        cpu.call(&mut hal, out.symbols["run"], 0, 50_000);
        assert_eq!(cpu.hl(), 73, "[{mode}]");
    }
}

#[test]
fn z80_e2e_issue145_iy_preserved_across_32bit_helpers_and_call_indirect() {
    // #145: A caller holding a stepped struct-array pointer in `IY` across calls to
    // non-inlined functions that invoke 32-bit mul/div/rem helpers (or indirect calls)
    // must resume with `IY` intact.
    let src = r#"
        struct Seg { lo: i16, k: u16, n: i16 }
        struct Ball { x: i16, acc: i16 }
        const SEGS: [Seg; 4] = [
            Seg { lo: 0i16, k: 300u16, n: 1i16 },
            Seg { lo: 10i16, k: 500u16, n: 2i16 },
            Seg { lo: 20i16, k: 700u16, n: 3i16 },
            Seg { lo: 30i16, k: 900u16, n: 4i16 },
        ];
        static mut G_BALLS: [Ball; 2] = [
            Ball { x: 25i16, acc: 0i16 },
            Ball { x: 35i16, acc: 0i16 },
        ];

        #[inline(never)]
        fn proj_mul32(x: i16, wi: u16) -> i16 {
            let d: u32 = (x as u32) *% (SEGS[wi].k as u32);
            (d >> 8u32) as i16
        }

        #[inline(never)]
        fn proj_umulsat32(x: i16, wi: u16) -> i16 {
            let d: u32 = (x as u32) *| (SEGS[wi].k as u32);
            (d >> 8u32) as i16
        }

        #[inline(never)]
        fn proj_smulsat32(x: i16, wi: u16) -> i16 {
            let d: i32 = (x as i32) *| (SEGS[wi].k as i32);
            (d >> 8i32) as i16
        }

        #[inline(never)]
        fn proj_udivrem32(x: i16, wi: u16) -> i16 {
            let num: u32 = ((x as u32) << 12u32) +% (SEGS[wi].k as u32);
            let den: u32 = (SEGS[wi].k as u32) +% 17u32;
            let q: u32 = num / den;
            let r: u32 = num % den;
            ((q +% r) & 0xFFu32) as i16
        }

        #[inline(never)]
        fn proj_sdivrem32(x: i16, wi: u16) -> i16 {
            let num: i32 = -(((x as i32) << 12i32) +% (SEGS[wi].k as i32));
            let den: i32 = (SEGS[wi].k as i32) +% 19i32;
            let q: i32 = num / den;
            let r: i32 = num % den;
            ((q +% r) as i16)
        }

        #[inline(never)]
        fn walk_mul32(b: &mut Ball) {
            for wi in 0u16..4u16 {
                if b.x < SEGS[wi].lo {
                    continue;
                }
                b.acc = b.acc +% proj_mul32(b.x, wi) +% SEGS[wi].n;
            }
        }

        #[inline(never)]
        fn walk_all(b: &mut Ball) {
            for wi in 0u16..4u16 {
                if b.x < SEGS[wi].lo {
                    continue;
                }
                let t0: i16 = proj_umulsat32(b.x, wi);
                let t1: i16 = proj_smulsat32(b.x, wi);
                let t2: i16 = proj_udivrem32(b.x, wi);
                let t3: i16 = proj_sdivrem32(b.x, wi);
                b.acc = b.acc +% t0 +% t1 +% t2 +% t3 +% SEGS[wi].n;
            }
        }

        pub fn run_mul32(i: u8) -> i16 {
            G_BALLS[i].acc = 0i16;
            walk_mul32(&mut G_BALLS[i]);
            G_BALLS[i].acc
        }

        pub fn run_all(i: u8) -> i16 {
            G_BALLS[i].acc = 0i16;
            walk_all(&mut G_BALLS[i]);
            G_BALLS[i].acc
        }
    "#;
    let segs: [(i16, u16, i16); 4] = [(0, 300, 1), (10, 500, 2), (20, 700, 3), (30, 900, 4)];
    let expected_all = |x: i16| -> i16 {
        let mut acc: i16 = 0;
        for &(lo, k, n) in &segs {
            if x < lo {
                continue;
            }
            let t0 = (((x as u32).saturating_mul(k as u32)) >> 8) as i16;
            let t1 = (((x as i32).saturating_mul(k as i32)) >> 8) as i16;
            let unum = ((x as u32) << 12).wrapping_add(k as u32);
            let uden = (k as u32).wrapping_add(17);
            let t2 = ((unum / uden).wrapping_add(unum % uden) & 0xFF) as i16;
            let snum = -(((x as i32) << 12).wrapping_add(k as i32));
            let sden = (k as i32).wrapping_add(19);
            let t3 = (snum / sden).wrapping_add(snum % sden) as i16;
            acc = acc
                .wrapping_add(t0)
                .wrapping_add(t1)
                .wrapping_add(t2)
                .wrapping_add(t3)
                .wrapping_add(n);
        }
        acc
    };
    let prog_speed = aun_front::compile_str(0, src).expect("front");
    let mut prog_size = prog_speed.clone();
    prog_size.opt_goal = aun_ir::OptGoal::Size;
    for (mode, prog, opts) in [
        ("debug", &prog_speed, CompileOptions::debug()),
        ("release_speed", &prog_speed, CompileOptions::release()),
        ("release_size", &prog_size, CompileOptions::release()),
    ] {
        let out = aun_z80::compile_z80_with_options(prog, &[], opts)
            .unwrap_or_else(|e| panic!("[{mode}]: {e}"));
        if mode != "debug" {
            let body = out
                .asm_listing
                .split("walk_mul32:\n")
                .nth(1)
                .expect("walk_mul32")
                .split("\n\n")
                .next()
                .unwrap();
            assert!(
                body.contains("push iy") && body.contains("add iy, de"),
                "[{mode}] walk_mul32 should keep SEGS pointer in IY across call:\n{body}"
            );
        }
        let mut cpu = Z80::new();
        let mut hal = MockHal::default();
        cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
            .copy_from_slice(&out.resident_bin);
        if let Some(&init) = out.symbols.get("__aun_startup_init") {
            cpu.call(&mut hal, init, 0, 50_000);
        }
        cpu.a = 0;
        cpu.call(&mut hal, out.symbols["run_mul32"], 0, 100_000);
        assert_eq!(cpu.hl() as i16, 151, "[{mode}] run_mul32(0)");
        cpu.a = 1;
        cpu.call(&mut hal, out.symbols["run_mul32"], 1, 100_000);
        assert_eq!(cpu.hl() as i16, 337, "[{mode}] run_mul32(1)");

        cpu.a = 0;
        cpu.call(&mut hal, out.symbols["run_all"], 0, 200_000);
        assert_eq!(cpu.hl() as i16, expected_all(25), "[{mode}] run_all(0)");
        cpu.a = 1;
        cpu.call(&mut hal, out.symbols["run_all"], 1, 200_000);
        assert_eq!(cpu.hl() as i16, expected_all(35), "[{mode}] run_all(1)");
    }
}

#[test]
fn z80_e2e_phase3_impl_receiver_methods_pin_ix_across_subtree() {
    let src = r#"
        enum EnvPhase: u8 { Attack = 0u8, Decay = 1u8, Hold = 2u8 }
        impl EnvPhase {
            fn is_active(self) -> bool { self != Self::Hold }
            fn next(self) -> Self {
                if self == Self::Attack { Self::Decay }
                else if self == Self::Decay { Self::Hold }
                else { Self::Hold }
            }
        }

        struct Ch {
            vol: u8 in 0..=15,
            acc: u16,
            phase: EnvPhase,
            step_cnt: u8,
        }

        impl Ch {
            fn new(vol: u8 in 0..=15) -> Self {
                Self { vol: vol, acc: 0u16, phase: EnvPhase::Attack, step_cnt: 0u8 }
            }

            #[inline(never)]
            fn advance_env(&mut self, delta: u8) {
                if self.phase.is_active() {
                    self.acc = self.acc +% (delta as u16) +% (self.vol as u16);
                    self.phase = self.phase.next();
                }
                self.step_cnt = self.step_cnt +% 1u8;
            }

            #[inline(never)]
            fn tick(&mut self, delta: u8) -> u16 {
                self.advance_env(delta);
                self.acc +% (self.step_cnt as u16)
            }
        }

        static mut CHANNELS: [Ch; 2] = [
            Ch { vol: 5u8, acc: 10u16, phase: EnvPhase::Attack, step_cnt: 0u8 },
            Ch { vol: 12u8, acc: 20u16, phase: EnvPhase::Decay, step_cnt: 0u8 },
        ];

        pub fn run(idx: u8, delta: u8) -> u16 {
            let mut tmp = Ch::new(delta & 15u8);
            let t0 = tmp.tick(3u8);
            let t1 = CHANNELS[idx].tick(delta);
            t0 +% t1
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front");
    for (mode, opts) in [
        ("debug", CompileOptions::debug()),
        ("release", CompileOptions::release()),
    ] {
        let out = aun_z80::compile_z80_with_options(&prog, &[], opts)
            .unwrap_or_else(|e| panic!("[{mode}]: {e}"));
        if mode == "release" {
            // Verify `Ch::tick` and `Ch::advance_env` pin `&mut self` in `IX` across the call subtree.
            let tick_body = out
                .asm_listing
                .split("Ch__tick:\n")
                .nth(1)
                .expect("Ch__tick label")
                .split("\n\n")
                .next()
                .unwrap();
            let adv_body = out
                .asm_listing
                .split("Ch__advance_env:\n")
                .nth(1)
                .expect("Ch__advance_env label")
                .split("\n\n")
                .next()
                .unwrap();
            assert!(
                tick_body.contains("call Ch__advance_env")
                    && adv_body.contains("(ix + "),
                "expected IX-pinned receiver call subtree:\n{tick_body}\n---\n{adv_body}"
            );
        }
        let mut cpu = Z80::new();
        let mut hal = MockHal::default();
        cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
            .copy_from_slice(&out.resident_bin);
        if let Some(&init) = out.symbols.get("__aun_startup_init") {
            cpu.call(&mut hal, init, 0, 50_000);
        }
        // idx=0, delta=7:
        // tmp: vol=7, acc=0 -> advance_env(3): acc=0+3+7=10, step_cnt=1 -> t0 = 11
        // CHANNELS[0]: vol=5, acc=10, Attack -> advance_env(7): acc=10+7+5=22, step_cnt=1 -> t1 = 23
        // total = 34
        cpu.a = 0;
        cpu.e = 7;
        cpu.call(&mut hal, out.symbols["run"], 0, 100_000);
        assert_eq!(cpu.hl(), 34, "[{mode}] run(0, 7)");

        // Second call idx=0, delta=4 (CHANNELS[0] is now Decay, acc=22, step_cnt=1):
        // tmp: vol=4, acc=0 -> advance_env(3): acc=7, step_cnt=1 -> t0 = 8
        // CHANNELS[0]: Decay -> acc=22+4+5=31, phase=Hold, step_cnt=2 -> t1 = 33
        // total = 41
        cpu.a = 0;
        cpu.e = 4;
        cpu.call(&mut hal, out.symbols["run"], 0, 100_000);
        assert_eq!(cpu.hl(), 41, "[{mode}] run(0, 4)");

        // Third call idx=0, delta=9 (CHANNELS[0] is now Hold, acc=31, step_cnt=2):
        // tmp: vol=9 -> acc=12, step_cnt=1 -> t0 = 13
        // CHANNELS[0]: Hold -> inactive, acc stays 31, step_cnt=3 -> t1 = 34
        // total = 47
        cpu.a = 0;
        cpu.e = 9;
        cpu.call(&mut hal, out.symbols["run"], 0, 100_000);
        assert_eq!(cpu.hl(), 47, "[{mode}] run(0, 9)");
    }
}

#[test]
fn z80_e2e_phase3_bits_packed_structs_emit_bit_set_res() {
    let src = r#"
        enum EnvPhase: u8 { Off = 0u8, Attack = 1u8, Decay = 2u8, Hold = 3u8 }

        #[bits]
        struct ChFlags {
            active: bool,     // bit 0
            key_on: bool,     // bit 1
            muted: bool,      // bit 2
            phase: EnvPhase,  // bits 3..4 (2b)
            vol: u8 in 0..=7, // bits 5..7 (3b) -> 1 byte total
        }

        struct Ch {
            flags: ChFlags,
            acc: u8,
        }

        static mut CHS: [Ch; 2] = [
            Ch {
                flags: ChFlags {
                    active: true,
                    key_on: false,
                    muted: true,
                    phase: EnvPhase::Attack,
                    vol: 5u8,
                },
                acc: 10u8,
            },
            Ch {
                flags: ChFlags {
                    active: false,
                    key_on: false,
                    muted: false,
                    phase: EnvPhase::Off,
                    vol: 0u8,
                },
                acc: 0u8,
            },
        ];

        #[inline(never)]
        fn set_key_on(ch: &mut Ch) -> u8 {
            ch.flags.key_on = true;
            ch.acc
        }

        #[inline(never)]
        fn clear_muted(ch: &mut Ch) -> u8 {
            ch.flags.muted = false;
            ch.acc
        }

        #[inline(never)]
        fn update_ch(ch: &mut Ch, new_vol: u8 in 0..=7) -> u8 {
            if ch.flags.active {
                ch.flags.vol = new_vol;
                ch.flags.phase = EnvPhase::Hold;
                let _ = set_key_on(ch);
                let _ = clear_muted(ch);
            }
            let mut res: u8 = ch.acc;
            if ch.flags.key_on && !ch.flags.muted {
                res = res +% ch.flags.vol;
            }
            if ch.flags.phase == EnvPhase::Hold {
                res = res +% 100u8;
            }
            res
        }

        pub fn run(idx: u8, v: u8) -> u8 {
            let rv: u8 in 0..=7 = v & 7u8;
            update_ch(&mut CHS[idx], rv)
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front");
    for (mode, opts) in [
        ("debug", CompileOptions::debug()),
        ("release", CompileOptions::release()),
    ] {
        let out = aun_z80::compile_z80_with_options(&prog, &[], opts)
            .unwrap_or_else(|e| panic!("[{mode}]: {e}"));
        if mode == "release" {
            let body = out
                .asm_listing
                .split("update_ch:\n")
                .nth(1)
                .expect("update_ch")
                .split("\n\n")
                .next()
                .unwrap();
            let set_body = out
                .asm_listing
                .split("set_key_on:\n")
                .nth(1)
                .expect("set_key_on")
                .split("\n\n")
                .next()
                .unwrap();
            let res_body = out
                .asm_listing
                .split("clear_muted:\n")
                .nth(1)
                .expect("clear_muted")
                .split("\n\n")
                .next()
                .unwrap();
            assert!(
                body.contains("bit 0, (ix + 0)")
                    && body.contains("bit 1, (ix + 0)")
                    && (set_body.contains("set 1, (ix + 0)") || set_body.contains("set 1, (hl)"))
                    && (res_body.contains("res 2, (ix + 0)") || res_body.contains("res 2, (hl)")),
                "expected bit/set/res on packed #[bits] struct:\n{body}\n---\n{set_body}\n---\n{res_body}"
            );
        }
        let mut cpu = Z80::new();
        let mut hal = MockHal::default();
        cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
            .copy_from_slice(&out.resident_bin);
        if let Some(&init) = out.symbols.get("__aun_startup_init") {
            cpu.call(&mut hal, init, 0, 50_000);
        }
        // CHS[0]: active=true -> key_on=true, muted=false, vol=6, phase=Hold
        // res = 10 + 6 + 100 = 116
        cpu.a = 0;
        cpu.e = 6;
        cpu.call(&mut hal, out.symbols["run"], 0, 100_000);
        assert_eq!(cpu.a, 116, "[{mode}] run(0, 6)");

        // CHS[1]: active=false -> unchanged (key_on=false, phase=Off, acc=0) -> 0
        cpu.a = 1;
        cpu.e = 7;
        cpu.call(&mut hal, out.symbols["run"], 0, 100_000);
        assert_eq!(cpu.a, 0, "[{mode}] run(1, 7)");
    }
}

#[test]
fn z80_e2e_issue152_secondary_overlay_origin_excludes_sibling_state_buffers() {
    // #152: Mutually exclusive sibling states with differently sized state_buffers in a
    // shared secondary space must compute each state's secondary overlay origin from only
    // the globals simultaneously live with that state (not the global max across siblings).
    let src = r#"
        target pc88_i152 : z80 {
            space MainRam : flat @ 0x0100..0x03FF;
            space HighMainRam : flat @ 0xC000..0xEFFF;
            stack MainStack @ 0xBF00..0xBFFF;
            on_swap(ops: &const [LoadOp]) => noop_swap(ops);
        }

        fn noop_swap(ops: &const [LoadOp]) {
            let _ = ops.len();
        }

        const BIG_LUT: [u8; 768] = [42u8; 768];

        machine Game {
            state Play {
                #[swap_boundary]
                state Stage1 {
                    static mut ANIM_PACK: [u8; 6656] in HighMainRam;
                }
                #[swap_boundary(MainRam, HighMainRam)]
                state Stage5A {
                    static mut ANIM_PACK: [u8; 2560] in HighMainRam;
                }
                initial Stage1;
            }
            initial Play;

            on Play::Stage1 {
                fn tick(&mut self) -> u8 {
                    ANIM_PACK[0u16] = 1u8;
                    ANIM_PACK[0u16]
                }
            }

            on Play::Stage5A {
                fn tick(&mut self) -> u8 {
                    ANIM_PACK[0u16] = BIG_LUT[0u16];
                    ANIM_PACK[0u16]
                }
            }
        }

        static mut G: Game;

        pub fn main_entry() -> u8 {
            G.goto(Play::Stage5A);
            G.tick()
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("compile_z80");
    let sec_blob = out
        .overlays
        .iter()
        .find(|b| b.state_name.contains("Stage5A") && b.space_name == "HighMainRam")
        .expect("Stage5A should spill into HighMainRam");
    assert_eq!(
        sec_blob.origin, 0xCA00,
        "Stage5A secondary overlay should start right after Stage5A::ANIM_PACK (0xC000 + 2560 = 0xCA00), not after sibling Stage1::ANIM_PACK (0xDA00); got 0x{:04X}",
        sec_blob.origin
    );
}

#[test]
fn z80_e2e_issue151_u16_div_rem_fuses_to_single_udivmod16() {
    // #151: `x / k` and `x % k` on the same u16 operands (even across an intervening call)
    // must fuse into a single `__aun_udivmod16` call instead of calling `__aun_udiv16` + `__aun_urem16`.
    let src = r#"
        static mut T: u16 = 0u16;
        static mut LINE: [u8; 4] = [0u8; 4];

        #[inline(never)]
        fn put(pos: u8, v: u8) {
            LINE[pos] = v;
        }

        pub fn show(secs: u16) -> u16 {
            T = secs;
            let s: u16 = T;
            put(0u8, (s / 60u16) as u8);
            put(1u8, (s % 60u16) as u8);
            ((LINE[0u8] as u16) << 8u16) | (LINE[1u8] as u16)
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front");
    for (mode, opts) in [
        ("debug", CompileOptions::debug()),
        ("release", CompileOptions::release()),
    ] {
        let out = aun_z80::compile_z80_with_options(&prog, &[], opts)
            .unwrap_or_else(|e| panic!("[{mode}]: {e}"));
        if mode == "release" {
            let body = out
                .asm_listing
                .split("show:\n")
                .nth(1)
                .expect("show")
                .split("\n\n")
                .next()
                .unwrap();
            assert!(
                body.contains("call __aun_udivmod16")
                    && !body.contains("call __aun_udiv16")
                    && !body.contains("call __aun_urem16"),
                "expected single __aun_udivmod16 call in show:\n{body}"
            );
        }
        let mut cpu = Z80::new();
        let mut hal = MockHal::default();
        cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
            .copy_from_slice(&out.resident_bin);
        if let Some(&init) = out.symbols.get("__aun_startup_init") {
            cpu.call(&mut hal, init, 0, 50_000);
        }
        for secs in [0u16, 59, 60, 125, 3599, 5999] {
            cpu.call(&mut hal, out.symbols["show"], secs, 100_000);
            let want = (((secs / 60) as u8 as u16) << 8) | ((secs % 60) as u8 as u16);
            assert_eq!(cpu.hl(), want, "[{mode}] show({secs})");
        }
    }
}

#[test]
fn z80_e2e_issue144_repeat_literal_inline_always_and_const_field_index() {
    // #144:
    // 1. `V.line = [b' '; 44]` fills `V.line` in place (single ldir, no 44-byte temp).
    // 2. `#[inline(always)]` is honored even inside a large caller.
    // 3. `TVRAM[row].attr[0u8] = 36u8` folds the constant index into the `+0x50` field offset.
    let mut big_body = String::new();
    for k in 0..45u16 {
        big_body.push_str(&format!(
            "acc = acc +% (if outside(v +% {k}u16, &WIN) {{ 1u16 }} else {{ 2u16 }});\n"
        ));
    }
    let src = format!(
        r#"
        struct View {{ line: [u8; 44], x: u8 }}
        static mut V: View;

        struct TimerWin {{ lo: u16, hi: u16 }}
        const WIN: TimerWin = TimerWin {{ lo: 10u16, hi: 20u16 }};

        struct TvRow {{ left: [u8; 36], hud: [u8; 44], attr: [u8; 40] }}
        static mut TVRAM: [TvRow; 4] @ 0xD000u16;

        pub fn blank_rep() -> u8 {{
            V.line = [b' '; 44];
            V.line[0u8] +% V.line[43u8]
        }}

        #[inline(always)]
        fn outside(v: u16, w: &TimerWin) -> bool {{
            v < w.lo || v > w.hi
        }}

        pub fn big_caller(v: u16) -> u16 {{
            let mut acc: u16 = 0u16;
            {big_body}
            acc
        }}

        pub fn flush_attr(row: u8) -> u8 {{
            TVRAM[row].attr[0u8] = 36u8;
            TVRAM[row].attr[0u8]
        }}
    "#
    );
    let prog = aun_front::compile_str(0, &src).expect("front");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("compile_z80");

    // 1. blank_rep: only 1 ldir (in-place fill), no 44-byte temp copy
    let blank_body = out
        .asm_listing
        .split("blank_rep:\n")
        .nth(1)
        .expect("blank_rep")
        .split("\n\n")
        .next()
        .unwrap();
    assert_eq!(
        blank_body.matches("ldir").count(),
        1,
        "blank_rep should fill V.line in place with 1 ldir:\n{blank_body}"
    );

    // 2. big_caller: `outside` is inlined everywhere (no `call outside`)
    let big_body_asm = out
        .asm_listing
        .split("big_caller:\n")
        .nth(1)
        .expect("big_caller")
        .split("\n\n")
        .next()
        .unwrap();
    assert!(
        !big_body_asm.contains("call outside"),
        "#[inline(always)] must be honored in large callers:\n{big_body_asm}"
    );

    // 3. flush_attr: constant attr[0] folds into +0x50 with no runtime zero-index add
    let flush_body = out
        .asm_listing
        .split("flush_attr:\n")
        .nth(1)
        .expect("flush_attr")
        .split("\n\n")
        .next()
        .unwrap();
    assert!(
        !flush_body.contains("ld h, 0x00\n    add hl, de"),
        "TVRAM[row].attr[0] should fold constant index into field offset:\n{flush_body}"
    );

    // Runtime verification
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    if let Some(&init) = out.symbols.get("__aun_startup_init") {
        cpu.call(&mut hal, init, 0, 50_000);
    }
    cpu.call(&mut hal, out.symbols["blank_rep"], 0, 50_000);
    assert_eq!(cpu.a, b' '.wrapping_add(b' '));
    cpu.a = 2;
    cpu.call(&mut hal, out.symbols["flush_attr"], 0, 50_000);
    assert_eq!(cpu.a, 36);
    assert_eq!(cpu.ram[0xD000 + 2 * 120 + 80], 36);
}

#[test]
fn z80_e2e_issue147_bcd_const_digit_loop_cmp_and_single_ldir_copy() {
    // #147:
    // 1. `m.digit(const k)` reads the nibble in place (no snapshot, no `__aun_bcd_digit_*` helper).
    // 2. BCD `!=` on multi-byte BCD uses a compact `djnz` loop instead of unrolling 5x.
    // 3. `PREV = SC` between non-overlapping statics emits a single `ldir` (no temp snapshot).
    let src = r#"
        static mut SC: bcd<10> = 1234567890u32 as bcd<10>;
        static mut PREV: bcd<10> = 0u32 as bcd<10>;
        static mut LINE: [u8; 4] = [0u8; 4];

        pub fn show_mult(raw: u16) -> u16 {
            let m: bcd<4> = raw as bcd<4>;
            LINE[0u8] = b'0' +% m.digit(3u8);
            LINE[1u8] = b'0' +% m.digit(2u8);
            LINE[2u8] = b'0' +% m.digit(1u8);
            LINE[3u8] = b'0' +% m.digit(0u8);
            ((LINE[0u8] as u16) << 8u16) | (LINE[3u8] as u16)
        }

        pub fn score_changed() -> u8 {
            if SC != PREV {
                PREV = SC;
                return 1u8;
            }
            0u8
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("compile_z80");

    let mult_body = out
        .asm_listing
        .split("show_mult:\n")
        .nth(1)
        .expect("show_mult")
        .split("\n\n")
        .next()
        .unwrap();
    assert!(
        !mult_body.contains("__aun_bcd_digit_"),
        "constant m.digit(k) must not call __aun_bcd_digit_*:\n{mult_body}"
    );

    let sc_body = out
        .asm_listing
        .split("score_changed:\n")
        .nth(1)
        .expect("score_changed")
        .split("\n\n")
        .next()
        .unwrap();
    assert!(
        sc_body.contains("djnz"),
        "bcd<10> != should use compact djnz loop:\n{sc_body}"
    );
    assert_eq!(
        sc_body.matches("ldir").count(),
        1,
        "PREV = SC between disjoint statics should use a single ldir:\n{sc_body}"
    );

    // Runtime verification
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    if let Some(&init) = out.symbols.get("__aun_startup_init") {
        cpu.call(&mut hal, init, 0, 50_000);
    }
    cpu.call(&mut hal, out.symbols["show_mult"], 4729, 100_000);
    assert_eq!(cpu.hl(), ((b'4' as u16) << 8) | (b'9' as u16));

    cpu.call(&mut hal, out.symbols["score_changed"], 0, 100_000);
    assert_eq!(cpu.a, 1);
    cpu.call(&mut hal, out.symbols["score_changed"], 0, 100_000);
    assert_eq!(cpu.a, 0);
}

#[test]
fn z80_e2e_issue149_4th_arg_enum_match_and_select() {
    // #149:
    // 1. 4th u8 arg of a function with `ix_static_elem` is passed in `B` instead of RAM at every call site.
    // 2. Exhaustive match on a private struct-field enum proves domain and drops `__aun_panic`.
    // 3. Redundant `or a; jr z` after `or a; ret z; ld c, a` is eliminated.
    // 4. Constant select diamond folds to `ld r, k2; jr <cc>, L2; ld r, k1`.
    let src = r#"
        struct Row { hud: [u8; 8], attr: [u8; 6] }
        static mut ROWS: [Row; 4] @ 0xD100u16;
        static mut LINE: [u8; 8] = [1u8; 8];

        #[inline(never)]
        fn flush(row: u8, a_main: u8, split: u8, a_split: u8) {
            let r: &mut Row = &mut ROWS[row];
            r.hud = LINE;
            r.attr[1u8] = a_main;
            r.attr[2u8] = split;
            r.attr[3u8] = a_split;
        }

        pub fn draw() -> u8 {
            flush(0u8, 0xE8u8, 40u8, 0xC8u8);
            flush(1u8, 0xA8u8, 41u8, 0x68u8);
            flush(2u8, 0x48u8, 42u8, 0xE8u8);
            ROWS[0u8].attr[3u8] +% ROWS[1u8].attr[3u8] +% ROWS[2u8].attr[3u8]
        }

        enum Step : u8 { Idle, Clear, Line1, Line2 }
        struct Hud { pad: u8, step: Step, evt: u8, acc: u8 }
        static mut H: Hud = Hud { pad: 0u8, step: Step::Idle, evt: 0u8, acc: 0u8 };

        #[inline(never)]
        fn draw_line(col: u8, y: u8) {
            H.acc = H.acc +% col +% y;
        }

        fn step() {
            let idx: u8 = H.evt;
            match H.step {
                Step::Idle => {}
                Step::Clear => { H.acc = H.acc +% 1u8; H.step = Step::Line1; }
                Step::Line1 => {
                    let c: u8 = if idx == 3u8 { 2u8 } else { 7u8 };
                    draw_line(c, idx);
                    H.step = Step::Line2;
                }
                Step::Line2 => { draw_line(7u8, idx); H.step = Step::Idle; }
            }
        }

        pub fn tick(e: u8) -> u8 {
            H.acc = 0u8;
            H.evt = e;
            H.step = Step::Clear;
            while H.step != Step::Idle { step(); }
            H.acc
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("compile_z80");

    // 1. draw passes 4th arg in B (`ld b, 0xC8` / `ld b, 0x68` / `ld b, 0xE8`)
    let draw_body = out
        .asm_listing
        .split("draw:\n")
        .nth(1)
        .expect("draw")
        .split("\n\n")
        .next()
        .unwrap();
    assert!(
        draw_body.contains("ld b, 0xC8") && draw_body.contains("ld b, 0x68"),
        "expected 4th arg passed in B in draw:\n{draw_body}"
    );

    // 2. tick drops __aun_panic on exhaustive private struct-field enum match
    let tick_body = out
        .asm_listing
        .split("tick:\n")
        .nth(1)
        .expect("tick")
        .split("\n\n")
        .next()
        .unwrap();
    assert!(
        !tick_body.contains("__aun_panic"),
        "exhaustive match on private struct-field enum must not keep __aun_panic:\n{tick_body}"
    );

    // Runtime verification
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    if let Some(&init) = out.symbols.get("__aun_startup_init") {
        cpu.call(&mut hal, init, 0, 50_000);
    }
    cpu.call(&mut hal, out.symbols["draw"], 0, 100_000);
    assert_eq!(cpu.a, 0xC8u8.wrapping_add(0x68).wrapping_add(0xE8));

    // tick(3): Clear(+1) -> Line1(c=2, +2+3) -> Line2(+7+3) = 16
    cpu.a = 3;
    cpu.call(&mut hal, out.symbols["tick"], 0, 100_000);
    assert_eq!(cpu.a, 16);
    // tick(1): Clear(+1) -> Line1(c=7, +7+1) -> Line2(+7+1) = 17
    cpu.a = 1;
    cpu.call(&mut hal, out.symbols["tick"], 0, 100_000);
    assert_eq!(cpu.a, 17);
}

#[test]
fn z80_e2e_issue148_fixed_static_locals_rematerialize_across_calls() {
    // #148: Locals loaded from a fixed-address static that is not written by intervening
    // calls must be rematerialized directly from the static instead of spilled to Uchiguri RAM.
    let src = r#"
        struct St { a: u8, b: u8, c: u8, d: u8 }
        static mut G: St @ 0xD200u16;
        static mut LINE: [u8; 8] = [0u8; 8];

        #[inline(never)]
        fn put(pos: u8, v: u8) {
            LINE[pos] = v;
        }

        #[inline(never)]
        fn clobber_g(v: u8) {
            G.c = v;
        }

        pub fn draw() -> u8 {
            let a: u8 = G.a;
            let b: u8 = G.b;
            let c: u8 = G.c;
            put(0u8, a);
            put(1u8, b);
            put(2u8, c);
            put(3u8, a +% b +% c);
            LINE[3u8]
        }

        pub fn draw_clobbered() -> u8 {
            let a: u8 = G.a;
            let b: u8 = G.b;
            let c: u8 = G.c;
            clobber_g(99u8);
            put(0u8, a);
            put(1u8, b);
            put(2u8, c);
            put(3u8, a +% b +% c);
            LINE[3u8]
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("compile_z80");

    let draw_body = out
        .asm_listing
        .split("draw:\n")
        .nth(1)
        .expect("draw")
        .split("\n\n")
        .next()
        .unwrap();
    // No spill stores to __aun_ram inside `draw` (a, b, c reload directly from 0xD200..0xD202).
    assert!(
        !draw_body.contains("ld (__aun_ram"),
        "draw should rematerialize G.a/b/c from 0xD200..0xD202 instead of spilling to __aun_ram:\n{draw_body}"
    );
    assert!(
        draw_body.contains("ld a, (0xD202)"),
        "draw should reload G.c directly from 0xD202:\n{draw_body}"
    );

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    if let Some(&init) = out.symbols.get("__aun_startup_init") {
        cpu.call(&mut hal, init, 0, 50_000);
    }
    cpu.ram[0xD200] = 10;
    cpu.ram[0xD201] = 20;
    cpu.ram[0xD202] = 30;
    cpu.call(&mut hal, out.symbols["draw"], 0, 100_000);
    assert_eq!(cpu.a, 60);

    // Soundness: when a callee mutates G.c, `c` must keep its snapshot (30, not 99).
    cpu.ram[0xD200] = 10;
    cpu.ram[0xD201] = 20;
    cpu.ram[0xD202] = 30;
    cpu.call(&mut hal, out.symbols["draw_clobbered"], 0, 100_000);
    assert_eq!(cpu.a, 60);
    assert_eq!(cpu.ram[0xD202], 99);
}

#[test]
fn z80_e2e_issue150_leaf_helpers_entry_params_osr_and_bcd_unroll() {
    // #150:
    // 1. Entry register args move directly via register moves (`ld b, c` / `ld c, a`)
    //    and store straight into struct literal fields without Uchiguri round-trips.
    // 2. `LINE[p] = s[i]; p = p +% 1u8;` strength-reduces `LINE[p]` to a running pointer.
    // 3. `(val as bcd<2>).digits_msd_padded()` unrolls to straight-line nibble extracts.
    let src = r#"
        struct FillOp { col: u8, y: u8, w: u8, h: u8, color: u8 }
        static mut LINE: [u8; 44] = [0u8; 44];
        static mut LAST_SUM: u8 = 0u8;

        #[inline(never)]
        fn sink_op(op: &FillOp) {
            LAST_SUM = op.col +% op.y +% op.w +% op.h +% op.color;
        }

        #[inline(never)]
        fn put_str(pos: u8, s: &const [u8]) {
            let mut p: u8 = pos;
            for i in 0u16..s.len() {
                LINE[p] = s[i];
                p = p +% 1u8;
            }
        }

        #[inline(never)]
        fn put_2d(pos: u8, val: u8) {
            let mut p: u8 = pos;
            for d in (val as bcd<2>).digits_msd_padded() {
                LINE[p] = b'0' +% d;
                p = p +% 1u8;
            }
        }

        #[inline(never)]
        fn fill_box(col: u8, y: u8, w: u8, h: u8, color: u8) {
            let op: FillOp = FillOp { col: col, y: y, w: w, h: h, color: color };
            sink_op(&op);
        }

        pub fn run() -> u8 {
            put_str(0u8, b"HI");
            put_2d(4u8, 42u8);
            fill_box(1u8, 2u8, 3u8, 4u8, 5u8);
            fill_box(1u8, 2u8, 3u8, 4u8, 5u8);
            fill_box(1u8, 2u8, 3u8, 4u8, 5u8);
            LAST_SUM
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("compile_z80");

    let fn_body = |name: &str| -> &str {
        out.asm_listing
            .split(&format!("{name}:\n"))
            .nth(1)
            .unwrap_or_else(|| panic!("missing {name}"))
            .split("\n\n")
            .next()
            .unwrap()
    };

    // 1. put_str: direct `ld b, c` + `ld c, a` (no param spill), and running pointer in loop
    let put_str_body = fn_body("put_str");
    assert!(
        put_str_body.contains("ld b, c"),
        "put_str should move len directly with `ld b, c`:\n{put_str_body}"
    );
    assert!(
        !put_str_body.contains("ld (__aun_ram"),
        "put_str should not spill entry reg params to __aun_ram:\n{put_str_body}"
    );
    let put_str_loop = put_str_body.split("put_str_bb2:\n").nth(1).unwrap_or("");
    assert!(
        !put_str_loop.contains("add hl, de"),
        "put_str loop should use a running pointer instead of recomputing &LINE[p]:\n{put_str_body}"
    );

    // 2. put_2d: unrolled bcd<2> digits_msd_padded() with zero branches
    let put_2d_body = fn_body("put_2d");
    assert!(
        !put_2d_body.contains("jr ") && !put_2d_body.contains("jp "),
        "put_2d should unroll bcd<2>.digits_msd_padded() without loop branches:\n{put_2d_body}"
    );

    // 3. fill_box: all 5 register params stored straight into FillOp (exact 5 stores, no param spills)
    let fill_box_body = fn_body("fill_box");
    let store_count = fill_box_body.matches("ld (__aun_ram").count();
    assert_eq!(
        store_count, 5,
        "fill_box should store 5 reg params straight into FillOp (got {store_count} stores):\n{fill_box_body}"
    );

    // Runtime verification
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    if let Some(&init) = out.symbols.get("__aun_startup_init") {
        cpu.call(&mut hal, init, 0, 50_000);
    }
    cpu.call(&mut hal, out.symbols["run"], 0, 100_000);
    assert_eq!(cpu.a, 15);
    let line_addr = out.symbols["LINE"] as usize;
    assert_eq!(cpu.ram[line_addr], b'H');
    assert_eq!(cpu.ram[line_addr + 1], b'I');
    assert_eq!(cpu.ram[line_addr + 4], b'4');
    assert_eq!(cpu.ram[line_addr + 5], b'2');
}

#[test]
fn z80_e2e_issue153_two_consecutive_clamps_on_extern_return() {
    // #153: VRP must not drop the second of two consecutive clamps on an extern "asm"
    // return value (whose SSA value has TOP/unknown interval before the Phi).
    let src = r#"
        static mut OUT_I: i16 = 0i16;
        static mut OUT_U: u16 = 0u16;
        #[no_callback]
        extern "asm" {
            fn ext_i(a: i16 in HL) -> i16 in DE clobbers(A, B, C, D, E, H, L, F);
            fn ext_u(a: u16 in HL) -> u16 in DE clobbers(A, B, C, D, E, H, L, F);
        }
        pub fn run_i(a: i16) {
            let mut x: i16 = ext_i(a);
            if x > 100i16 { x = 100i16; }
            if x < -100i16 { x = -100i16; }
            OUT_I = x;
        }
        pub fn run_u(a: u16) {
            let mut x: u16 = ext_u(a);
            if x < 10u16 { x = 10u16; }
            if x > 200u16 { x = 200u16; }
            OUT_U = x;
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front");
    let ext_asm = "ext_i:\n    ex de, hl\n    ret\next_u:\n    ex de, hl\n    ret\n";
    let out = aun_z80::compile_z80_with_options(&prog, &[ext_asm], CompileOptions::release())
        .expect("compile_z80");

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    if let Some(&init) = out.symbols.get("__aun_startup_init") {
        cpu.call(&mut hal, init, 0, 50_000);
    }

    let out_i_addr = out.symbols["OUT_I"] as usize;
    for &(input, expected) in &[
        (250i16, 100i16),
        (42i16, 42i16),
        (-42i16, -42i16),
        (-250i16, -100i16),
    ] {
        cpu.call(&mut hal, out.symbols["run_i"], input as u16, 50_000);
        let got = i16::from_le_bytes([cpu.ram[out_i_addr], cpu.ram[out_i_addr + 1]]);
        assert_eq!(got, expected, "run_i({input})\n{}", out.asm_listing);
    }

    let out_u_addr = out.symbols["OUT_U"] as usize;
    for &(input, expected) in &[(0u16, 10u16), (50u16, 50u16), (500u16, 200u16)] {
        cpu.call(&mut hal, out.symbols["run_u"], input, 50_000);
        let got = u16::from_le_bytes([cpu.ram[out_u_addr], cpu.ram[out_u_addr + 1]]);
        assert_eq!(got, expected, "run_u({input})\n{}", out.asm_listing);
    }
}

#[test]
fn z80_e2e_issue154_size_goal_uses_cmp_s16_helper_in_loop_hot_fn() {
    // #154: Under OptGoal::Size, loop-hot functions (and loops) should use __aun_cmp_s16
    // instead of expanding 15-byte inline `jp pe, *_cmp_ovf_*` stubs, while OptGoal::Speed
    // keeps the inline form in loop-hot code.
    let src = r#"
        static mut A: i16 = 0i16;
        static mut B: i16 = 0i16;
        static mut C: i16 = 0i16;
        static mut ACC: u8 = 0u8;

        #[inline(never)]
        fn step_hot() {
            if A < 123i16 { ACC = ACC +% 1u8; }
            if B > -45i16 { ACC = ACC +% 2u8; }
            if C <= 77i16 { ACC = ACC +% 4u8; }
        }

        pub fn main() -> u8 {
            ACC = 0u8;
            for _ in 0u8..3u8 {
                step_hot();
            }
            ACC
        }
    "#;
    let mut prog_size = aun_front::compile_str(0, src).expect("front");
    prog_size.opt_goal = aun_ir::OptGoal::Size;
    let out_size = aun_z80::compile_z80_with_options(&prog_size, &[], CompileOptions::release())
        .expect("compile_z80 size");

    let mut prog_speed = aun_front::compile_str(0, src).expect("front");
    prog_speed.opt_goal = aun_ir::OptGoal::Speed;
    let out_speed = aun_z80::compile_z80_with_options(&prog_speed, &[], CompileOptions::release())
        .expect("compile_z80 speed");

    let step_size = out_size
        .asm_listing
        .split("step_hot:\n")
        .nth(1)
        .expect("step_hot size")
        .split("\n\n")
        .next()
        .unwrap();
    assert!(
        step_size.contains("call __aun_cmp_s16"),
        "OptGoal::Size should use __aun_cmp_s16 in loop-hot step_hot:\n{step_size}"
    );
    assert!(
        !step_size.contains("_cmp_ovf_"),
        "OptGoal::Size should not emit inline _cmp_ovf_ stubs in step_hot:\n{step_size}"
    );

    let step_speed = out_speed
        .asm_listing
        .split("step_hot:\n")
        .nth(1)
        .expect("step_hot speed")
        .split("\n\n")
        .next()
        .unwrap();
    assert!(
        !step_speed.contains("call __aun_cmp_s16"),
        "OptGoal::Speed should keep inline signed i16 compares in loop-hot step_hot:\n{step_speed}"
    );

    // Runtime verification under OptGoal::Size
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out_size.code_origin as usize..out_size.code_origin as usize + out_size.resident_bin.len()]
        .copy_from_slice(&out_size.resident_bin);
    if let Some(&init) = out_size.symbols.get("__aun_startup_init") {
        cpu.call(&mut hal, init, 0, 50_000);
    }
    let write_i16 = |cpu: &mut Z80, sym: &str, v: i16| {
        let a = out_size.symbols[sym] as usize;
        let b = v.to_le_bytes();
        cpu.ram[a] = b[0];
        cpu.ram[a + 1] = b[1];
    };
    write_i16(&mut cpu, "A", 10);
    write_i16(&mut cpu, "B", -10);
    write_i16(&mut cpu, "C", 100);
    cpu.call(&mut hal, out_size.symbols["main"], 0, 50_000);
    // 3 iterations * (1 + 2 + 0) = 9
    assert_eq!(cpu.a, 9);
}

#[test]
fn z80_e2e_phase3_struct_defaults_update_and_compact_reset() {
    // Phase 3-4 / #131:
    // 1. Resetting a large mostly-zero struct (`STATE = BigState { hp: 10u8, .. };`)
    //    lowers to a single compact `ldir` zero-fill + non-zero patch stores.
    // 2. Struct update syntax (`p = Pair { a: p.b, b: p.a, ..p }`) evaluates scalar
    //    overrides before overwriting `p`.
    // 3. `#[zero_on_enter]` state buffers apply non-zero declared struct field defaults.
    let src = r#"
        enum Mode: u8 { Normal = 3, Hard = 7 }

        struct BigState {
            mode: Mode,
            hp: u8 = 5u8,
            buf: [u8; 40],
        }

        struct Pair { a: u8 = 10u8, b: u8 = 20u8, c: u8 = 30u8 }

        static mut STATE: BigState;
        static mut PAIR: Pair;

        #[inline(never)]
        pub fn reset_state() {
            STATE = BigState { hp: 12u8, .. };
        }

        #[inline(never)]
        pub fn swap_pair() -> u8 {
            PAIR = Pair { a: PAIR.b, b: PAIR.a, ..PAIR };
            PAIR.a +% PAIR.c
        }

        machine M {
            state A {};
            state B {
                #[zero_on_enter]
                static mut S: BigState;
            };
            initial A;
            transitions { A -> B; B -> A; }
            on A { fn enter_b(&mut self) { goto B; } }
            on B {
                fn read_and_dirty(&mut self) -> u8 {
                    let sum: u8 = (S.mode as u8) +% S.hp +% S.buf[39u8];
                    S.hp = 99u8;
                    S.buf[39u8] = 77u8;
                    sum
                }
                fn leave_b(&mut self) { goto A; }
            }
        }

        static mut G_M: M;

        pub fn run_machine() -> u8 {
            G_M = M::new();
            G_M.enter_b();
            let r1: u8 = G_M.read_and_dirty();
            G_M.leave_b();
            G_M.enter_b();
            let r2: u8 = G_M.read_and_dirty();
            r1 +% r2
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("compile_z80");

    let reset_body = out
        .asm_listing
        .split("reset_state:\n")
        .nth(1)
        .expect("reset_state")
        .split("\n\n")
        .next()
        .unwrap();
    assert!(
        reset_body.contains("ldir"),
        "reset_state should lower mostly-zero BigState reset to compact `ldir`:\n{reset_body}"
    );

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    if let Some(&init) = out.symbols.get("__aun_startup_init") {
        cpu.call(&mut hal, init, 0, 50_000);
    }

    // Dirty STATE, then reset_state()
    let st_addr = out.symbols["STATE"] as usize;
    for i in 0..42 {
        cpu.ram[st_addr + i] = 0xAA;
    }
    cpu.call(&mut hal, out.symbols["reset_state"], 0, 50_000);
    assert_eq!(cpu.ram[st_addr], 3); // Mode::Normal default
    assert_eq!(cpu.ram[st_addr + 1], 12); // explicit hp override
    assert_eq!(cpu.ram[st_addr + 2], 0);
    assert_eq!(cpu.ram[st_addr + 41], 0);

    // swap_pair: initial PAIR = {10, 20, 30} -> after swap {20, 10, 30}, returns 20 + 30 = 50
    cpu.call(&mut hal, out.symbols["swap_pair"], 0, 50_000);
    assert_eq!(cpu.a, 50);
    let pair_addr = out.symbols["PAIR"] as usize;
    assert_eq!(cpu.ram[pair_addr], 20);
    assert_eq!(cpu.ram[pair_addr + 1], 10);
    assert_eq!(cpu.ram[pair_addr + 2], 30);

    // run_machine: enter B twice -> both times S.mode(3) + S.hp(5) + S.buf[39](0) = 8 -> 16
    cpu.call(&mut hal, out.symbols["run_machine"], 0, 100_000);
    assert_eq!(cpu.a, 16);
}

#[test]
fn z80_e2e_issue155_call_u16_uses_jp_hl_without_iy_save() {
    // #155: `call_u16(fp, u8_arg)` (0 args or 1-byte arg in A) has HL free and should
    // dispatch through `__aun_jp_hl` (`jp (hl)`) with zero `push iy` / `pop iy` overhead.
    let src = r#"
        static mut FP: u16 = 0u16;
        static mut V: u8 = 0u8;
        static mut ACC: u8 = 0u8;

        #[inline(never)]
        pub fn callee(x: u8) {
            ACC = ACC +% x;
        }

        pub fn run() -> u8 {
            unsafe { call_u16(FP, V) };
            unsafe { call_u16(FP, V +% 1u8) };
            ACC
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("compile_z80");

    assert!(
        out.asm_listing.contains("__aun_jp_hl"),
        "expected __aun_jp_hl trampoline:\n{}",
        out.asm_listing
    );
    assert!(
        !out.asm_listing.contains("push iy"),
        "call_u16(fp, u8) should not emit push iy:\n{}",
        out.asm_listing
    );

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    if let Some(&init) = out.symbols.get("__aun_startup_init") {
        cpu.call(&mut hal, init, 0, 50_000);
    }
    let fp_addr = out.symbols["FP"] as usize;
    let callee_addr = out.symbols["callee"];
    let [lo, hi] = callee_addr.to_le_bytes();
    cpu.ram[fp_addr] = lo;
    cpu.ram[fp_addr + 1] = hi;
    cpu.ram[out.symbols["V"] as usize] = 10;
    cpu.call(&mut hal, out.symbols["run"], 0, 50_000);
    // callee(10) + callee(11) = 21
    assert_eq!(cpu.a, 21);
}

#[test]
fn z80_e2e_issue136_proven_enum_params_drop_invalid_enum_trap() {
    let proven_src = r#"
        pub enum Tier : u8 { Minor = 0, Major = 1, Rare = 2 }
        static mut OUT: u8 = 0u8;

        #[inline(never)]
        fn reward(tier: Tier, v: u8) {
            let k: u8 = match tier {
                Tier::Rare => 7u8,
                Tier::Major => v & 1u8,
                Tier::Minor => 0u8,
            };
            OUT = OUT +% k;
        }

        #[inline(never)]
        fn mid(tier: Tier, v: u8) {
            reward(tier, v);
        }

        pub fn a(v: u8) { reward(Tier::Minor, v); }
        pub fn b(v: u8) { mid(Tier::Major, v); }
        pub fn c(v: u8) { mid(Tier::Rare, v); }
        pub fn main() -> u8 {
            OUT = 0u8;
            a(1u8);
            b(3u8);
            c(2u8);
            OUT
        }
    "#;
    let prog = aun_front::compile_str(0, proven_src).expect("front");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("compile_z80");
    assert!(
        !out.asm_listing.contains("__aun_panic"),
        "private enum param proven across all callers should drop InvalidEnum trap:\n{}",
        out.asm_listing
    );

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    if let Some(&init) = out.symbols.get("__aun_startup_init") {
        cpu.call(&mut hal, init, 0, 50_000);
    }
    cpu.call(&mut hal, out.symbols["main"], 0, 50_000);
    // 0 + (3 & 1) + 7 = 8
    assert_eq!(cpu.a, 8);

    // A public callee (or a private callee passed an unproven value) must keep the trap.
    let unproven_src = r#"
        pub enum Tier : u8 { Minor = 0, Major = 1, Rare = 2 }
        static mut OUT: u8 = 0u8;

        #[inline(never)]
        pub fn reward_pub(tier: Tier, v: u8) {
            let k: u8 = match tier {
                Tier::Rare => 7u8,
                Tier::Major => v & 1u8,
                Tier::Minor => 0u8,
            };
            OUT = OUT +% k;
        }

        pub fn main() {
            reward_pub(Tier::Minor, 1u8);
        }
    "#;
    let prog2 = aun_front::compile_str(0, unproven_src).expect("front2");
    let out2 = aun_z80::compile_z80_with_options(&prog2, &[], CompileOptions::release())
        .expect("compile_z80 2");
    assert!(
        out2.asm_listing.contains("__aun_panic"),
        "public enum param must retain InvalidEnum trap:\n{}",
        out2.asm_listing
    );
}

#[test]
fn z80_e2e_issue158_size_goal_keeps_16bit_shift_and_cmp_helpers_out_of_line() {
    let src = r#"
        struct Spring { dx: i16, dy: i16, vx: i16, vy: i16 }
        static mut S: Spring = Spring { dx: 0i16, dy: 0i16, vx: 0i16, vy: 0i16 };

        fn step_v(d: i16, v: i16) -> i16 {
            let nv: i16 = v -% (d >> 2i16);
            nv -% (nv >> 3i16)
        }

        fn clamp_d(d: i16) -> i16 {
            if d > 1024i16 { 1024i16 } else if d < -1024i16 { -1024i16 } else { d }
        }

        fn step(sp: &mut Spring) {
            let nvx: i16 = step_v(sp.dx, sp.vx);
            let ndx: i16 = clamp_d(sp.dx +% nvx);
            let nvy: i16 = step_v(sp.dy, sp.vy);
            let ndy: i16 = clamp_d(sp.dy +% nvy);
            sp.dx = ndx; sp.dy = ndy; sp.vx = nvx; sp.vy = nvy;
        }

        pub fn main() {
            step(&mut S);
        }
    "#;
    let mut prog = aun_front::compile_str(0, src).expect("front");
    prog.opt_goal = aun_ir::OptGoal::Size;
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("compile_z80");
    assert!(
        out.symbols.contains_key("step_v") && out.symbols.contains_key("clamp_d"),
        "step_v and clamp_d should remain out-of-line under OptGoal::Size:\n{}",
        out.asm_listing
    );
    assert!(
        out.resident_bin.len() <= 145,
        "expected compact size <= 145 B, got {} B:\n{}",
        out.resident_bin.len(),
        out.asm_listing
    );
}

#[test]
fn z80_e2e_issue160_saturating_clamp_single_branch_and_both_bounds() {
    let as_sat_src = r#"
        static mut S_LEN: u8 = 0u8;
        pub fn clamp_u8() -> u8 {
            let n: u8 = S_LEN as| u8 in 0..=8;
            n
        }
        pub fn clamp_i16(x: i16) -> i16 {
            x as| i16 in -100..=100
        }
    "#;
    let manual_if_src = r#"
        static mut S_LEN: u8 = 0u8;
        pub fn clamp_u8() -> u8 {
            let n: u8 = if S_LEN < 8u8 { S_LEN } else { 8u8 };
            n
        }
        pub fn clamp_i16(x: i16) -> i16 {
            if x < -100i16 { -100i16 } else if x > 100i16 { 100i16 } else { x }
        }
    "#;
    let mut p_sat = aun_front::compile_str(0, as_sat_src).expect("front sat");
    p_sat.opt_goal = aun_ir::OptGoal::Size;
    let out_sat = aun_z80::compile_z80_with_options(&p_sat, &[], CompileOptions::release())
        .expect("z80 sat");

    let mut p_if = aun_front::compile_str(0, manual_if_src).expect("front if");
    p_if.opt_goal = aun_ir::OptGoal::Size;
    let out_if = aun_z80::compile_z80_with_options(&p_if, &[], CompileOptions::release())
        .expect("z80 if");

    assert!(
        out_sat.resident_bin.len() <= out_if.resident_bin.len(),
        "as| clamp ({} B) should be <= manual if clamp ({} B)\n--- as| ---\n{}\n--- if ---\n{}",
        out_sat.resident_bin.len(),
        out_if.resident_bin.len(),
        out_sat.asm_listing,
        out_if.asm_listing
    );

    // Execute boundary inputs on Z80 emulator to verify exact semantics.
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out_sat.code_origin as usize..out_sat.code_origin as usize + out_sat.resident_bin.len()]
        .copy_from_slice(&out_sat.resident_bin);
    let len_addr = out_sat.symbols["S_LEN"] as usize;
    let fn_u8 = out_sat.symbols["clamp_u8"];
    let fn_i16 = out_sat.symbols["clamp_i16"];

    for (inp, exp) in [(0u8, 0u8), (5, 5), (8, 8), (9, 8), (255, 8)] {
        cpu.ram[len_addr] = inp;
        cpu.call(&mut hal, fn_u8, 0, 10_000);
        assert_eq!(cpu.a, exp, "clamp_u8({inp})");
    }
    for (inp, exp) in [(-500i16, -100i16), (-100, -100), (0, 0), (100, 100), (500, 100)] {
        cpu.call(&mut hal, fn_i16, inp as u16, 10_000);
        assert_eq!(cpu.hl() as i16, exp, "clamp_i16({inp})");
    }
}

#[test]
fn z80_e2e_issue161_size_goal_shares_resident_memzero_across_overlays() {
    let src = r#"
        struct BigState {
            flag: u8 = 0u8,
            buf: [u8; 24],
            tail: u8 = 0u8,
        }
        static mut A_STATE: BigState;
        static mut B_STATE: BigState;
        static mut C_STATE: BigState;

        pub fn reset_a(v: u8) {
            A_STATE = BigState { flag: v, .. };
        }
        pub fn reset_b(v: u8) {
            B_STATE = BigState { flag: v, .. };
        }
        pub fn reset_c(v: u8) {
            C_STATE = BigState { flag: v, .. };
        }
        pub fn check() -> u8 {
            A_STATE.flag +% A_STATE.buf[12] +% B_STATE.flag +% B_STATE.buf[23] +% C_STATE.flag +% C_STATE.tail
        }
    "#;
    let mut prog_size = aun_front::compile_str(0, src).expect("front");
    prog_size.opt_goal = aun_ir::OptGoal::Size;
    let out_size = aun_z80::compile_z80_with_options(&prog_size, &[], CompileOptions::release())
        .expect("z80 size");

    let mut prog_speed = aun_front::compile_str(0, src).expect("front speed");
    prog_speed.opt_goal = aun_ir::OptGoal::Speed;
    let out_speed = aun_z80::compile_z80_with_options(&prog_speed, &[], CompileOptions::release())
        .expect("z80 speed");

    assert!(
        out_size.asm_listing.contains("__aun_memzero8"),
        "OptGoal::Size with 3 reset sites should emit shared __aun_memzero8:\n{}",
        out_size.asm_listing
    );
    assert!(
        !out_speed.asm_listing.contains("__aun_memzero8"),
        "OptGoal::Speed should keep inline ldir:\n{}",
        out_speed.asm_listing
    );
    assert!(
        out_size.resident_bin.len() <= out_speed.resident_bin.len(),
        "size mode ({} B) should be <= speed mode ({} B)",
        out_size.resident_bin.len(),
        out_speed.resident_bin.len()
    );

    // Execute on Z80 emulator: pre-fill RAM with 0xFF and verify all 3 resets zero the padding.
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out_size.code_origin as usize..out_size.code_origin as usize + out_size.resident_bin.len()]
        .copy_from_slice(&out_size.resident_bin);
    for sym in ["A_STATE", "B_STATE", "C_STATE"] {
        let addr = out_size.symbols[sym] as usize;
        for b in &mut cpu.ram[addr..addr + 26] {
            *b = 0xFF;
        }
    }
    cpu.a = 3;
    cpu.call(&mut hal, out_size.symbols["reset_a"], 0, 20_000);
    cpu.a = 5;
    cpu.call(&mut hal, out_size.symbols["reset_b"], 0, 20_000);
    cpu.a = 7;
    cpu.call(&mut hal, out_size.symbols["reset_c"], 0, 20_000);
    cpu.call(&mut hal, out_size.symbols["check"], 0, 20_000);
    assert_eq!(cpu.a, 15);
}

#[test]
fn z80_e2e_issue164_unaliased_struct_lit_stores_fields_directly() {
    let src = r#"
        struct Span { trk: u8, sec: u8, nsec: u8 }
        struct Op { trk: u8, sec: u8, nsec: u8, dst: u16 }

        const SPANS: [Span; 2] = [
            Span { trk: 1u8, sec: 2u8, nsec: 3u8 },
            Span { trk: 4u8, sec: 5u8, nsec: 6u8 },
        ];

        extern "asm" {
            fn _load(op: u16 in HL) clobbers(A, B, C, D, E, H, L, F);
        }

        #[inline(never)]
        fn load(sp: &Span, dst: u16) {
            let op: Op = Op { trk: sp.trk, sec: sp.sec, nsec: sp.nsec, dst: dst };
            _load(addr_of(op));
        }

        pub fn main() {
            load(&SPANS[0], 0xC000u16);
            load(&SPANS[1], 0xD000u16);
        }
    "#;
    let mut prog = aun_front::compile_str(0, src).expect("front");
    prog.opt_goal = aun_ir::OptGoal::Size;
    let (sdas, ram_bytes, _) =
        aun_z80::compile_z80_sdasz80("issue164", &prog, CompileOptions::release())
            .expect("sdasz80");
    // Unaliased fresh local `op` (5 B) must not allocate extra RAM staging temporaries.
    assert!(
        ram_bytes <= 7,
        "expected RAM <= 7 B without staging temporaries, got {ram_bytes} B:\n{sdas}"
    );
    // Count loads from `__aun_ram` inside `load:`: there should be none (only stores into `op`).
    let load_body = sdas.split("load:\n").nth(1).unwrap_or("");
    let load_fn = load_body.split("\n\n").next().unwrap_or(load_body);
    assert!(
        !load_fn.contains("ld a, (__aun_ram"),
        "fresh struct literal should not reload staged temporaries from __aun_ram:\n{load_fn}"
    );
}

#[test]
fn z80_e2e_issue159_cross_unit_extern_static_exports_global_in_sdasz80() {
    let owner_src = r#"
        target Demo : z80 {
            space MainRam @ 0xC000..0xFFFF;
            space HighMainRam @ 0xC600..0xCFFF;
        }
        #[export_asm_layout]
        static mut STAGE_TEXT_BUF: [u8; 16] in HighMainRam;
        pub static mut PUB_RAM: u8 = 0u8;
        pub const PUB_LUT: [u8; 4] = [10u8, 20u8, 30u8, 40u8];

        pub fn owner_init() {
            STAGE_TEXT_BUF[0] = 1u8;
        }
    "#;
    let owner_prog = aun_front::compile_str(0, owner_src).expect("owner front");
    let (owner_sdas, owner_ram, _) =
        aun_z80::compile_z80_sdasz80("owner", &owner_prog, CompileOptions::release())
            .expect("owner sdasz80");

    assert!(
        owner_sdas.contains(".globl  STAGE_TEXT_BUF"),
        "owner must export .globl STAGE_TEXT_BUF:\n{owner_sdas}"
    );
    assert!(
        owner_sdas.contains("STAGE_TEXT_BUF == 0xC600"),
        "owner must emit global equate STAGE_TEXT_BUF == 0xC600:\n{owner_sdas}"
    );
    assert!(
        !owner_sdas.contains("STAGE_TEXT_BUF = 0xC600"),
        "owner must not emit conflicting local equate STAGE_TEXT_BUF = 0xC600:\n{owner_sdas}"
    );
    assert!(
        owner_sdas.contains(".globl  PUB_RAM") && owner_sdas.contains("PUB_RAM == __aun_ram + 0x0000"),
        "owner must export relocatable pub static PUB_RAM:\n{owner_sdas}"
    );
    assert!(
        owner_ram >= 1,
        "unreferenced pub static in _DATA must stay live (owner_ram={owner_ram})"
    );
    assert!(
        owner_sdas.contains(".globl  PUB_LUT") && owner_sdas.contains("\nPUB_LUT::\n"),
        "owner must export pub const ROM table PUB_LUT:\n{owner_sdas}"
    );

    let consumer_src = r#"
        target Demo : z80 {
            space MainRam @ 0xC000..0xFFFF;
            space HighMainRam @ 0xC600..0xCFFF;
        }
        extern {
            static mut STAGE_TEXT_BUF: [u8; 16] in HighMainRam;
            static mut PUB_RAM: u8;
            const PUB_LUT: [u8; 4];
        }

        pub fn consumer_step(i: u8) -> u8 {
            if i < 16u8 {
                STAGE_TEXT_BUF[i as u16] = PUB_RAM;
            }
            PUB_LUT[(i & 3u8) as u16]
        }
    "#;
    let consumer_prog = aun_front::compile_str(0, consumer_src).expect("consumer front");
    let (consumer_sdas, _, _) =
        aun_z80::compile_z80_sdasz80("consumer", &consumer_prog, CompileOptions::release())
            .expect("consumer sdasz80");

    for sym in ["STAGE_TEXT_BUF", "PUB_RAM", "PUB_LUT"] {
        assert!(
            consumer_sdas.contains(&format!(".globl  {sym}")),
            "consumer must import .globl {sym}:\n{consumer_sdas}"
        );
    }
    assert!(
        consumer_sdas.contains("STAGE_TEXT_BUF"),
        "consumer must reference STAGE_TEXT_BUF:\n{consumer_sdas}"
    );
}

#[test]
fn z80_e2e_issue170_mut_array_param_loop_cursor_initialized() {
    let src = r#"
        struct St { pad: u8, ramp_cd: [u8; 3], fuma_cd: [u8; 3], tail: u8 }
        static mut S: St;

        #[inline(never)]
        fn dec3(cd: &mut [u8; 3]) {
            for i in 0u8..3u8 {
                if cd[i] > 0u8 {
                    cd[i] = cd[i] -% 1u8;
                }
            }
        }

        pub fn main() -> u16 {
            S.pad = 0xAAu8;
            S.ramp_cd = [3u8, 0u8, 1u8];
            S.fuma_cd = [2u8, 2u8, 0u8];
            S.tail = 0x55u8;
            dec3(&mut S.ramp_cd);
            dec3(&mut S.fuma_cd);
            if S.pad != 0xAAu8 || S.tail != 0x55u8 {
                return 0xFF00u16;
            }
            if S.ramp_cd[0] != 2u8 || S.ramp_cd[1] != 0u8 || S.ramp_cd[2] != 0u8 {
                return 0xFF01u16;
            }
            if S.fuma_cd[0] != 1u8 || S.fuma_cd[1] != 1u8 || S.fuma_cd[2] != 0u8 {
                return 0xFF02u16;
            }
            0x0042u16
        }
    "#;
    for (label, base_opts, opt_goal) in [
        ("debug/speed", CompileOptions::debug(), aun_ir::OptGoal::Speed),
        ("release/speed", CompileOptions::release(), aun_ir::OptGoal::Speed),
        ("release/size", CompileOptions::release(), aun_ir::OptGoal::Size),
    ] {
        let mut prog = aun_front::compile_str(0, src).expect("front");
        prog.opt_goal = opt_goal;
        let out = aun_z80::compile_z80_with_options(
            &prog,
            &[],
            CompileOptions {
                code_origin: 0x0100,
                ram_base: 0x9000,
                ..base_opts
            },
        )
        .expect("compile_z80");

        let mut cpu = Z80::new();
        let mut hal = MockHal::default();
        cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
            .copy_from_slice(&out.resident_bin);
        cpu.sp = 0xBFFF;
        cpu.write8(0xFFFF, 0x76);
        cpu.push16(0xFFFF);
        // Poison DE with a stray RAM address before calling main so any uninitialized DE cursor fails loudly.
        cpu.d = 0x90;
        cpu.e = 0x00;
        cpu.pc = out.code_origin;
        cpu.halted = false;
        while !cpu.halted {
            assert!(cpu.steps < 50_000, "Z80 timeout on #170 ({label})");
            cpu.step(&mut hal);
        }
        assert_eq!(cpu.sp, 0xBFFF, "SP mismatch ({label})");
        assert_eq!(
            cpu.hl(),
            0x0042,
            "wrong result on #170 ({label}):\n{}",
            out.asm_listing
        );
    }
}

#[test]
fn z80_e2e_issue168_array_equality_compares_contents_in_interp_and_z80() {
    let src = r#"
        static mut M: [u8; 4] = [0x42u8, 0x38u8, 0x38u8, 0x54u8];
        static mut BIG_A: [u8; 12] = [1u8, 2u8, 3u8, 4u8, 5u8, 6u8, 7u8, 8u8, 9u8, 10u8, 11u8, 12u8];
        static mut BIG_B: [u8; 12] = [1u8, 2u8, 3u8, 4u8, 5u8, 6u8, 7u8, 8u8, 9u8, 10u8, 11u8, 12u8];

        #[inline(never)]
        fn check_lit() -> u8 {
            if M == [0x42u8, 0x38u8, 0x38u8, 0x54u8] { 1u8 } else { 0u8 }
        }

        #[inline(never)]
        fn check_ne() -> u8 {
            if M != [0x42u8, 0x38u8, 0x38u8, 0x00u8] { 1u8 } else { 0u8 }
        }

        #[inline(never)]
        fn check_big() -> u8 {
            if BIG_A == BIG_B { 1u8 } else { 0u8 }
        }

        pub fn main() -> u16 {
            let mut r: u8 = 0u8;
            if check_lit() == 1u8 { r = r | 1u8; }
            if check_ne() == 1u8 { r = r | 2u8; }
            if check_big() == 1u8 { r = r | 4u8; }
            M[2] = 0x99u8;
            if check_lit() == 0u8 { r = r | 8u8; }
            BIG_B[11] = 99u8;
            if check_big() == 0u8 { r = r | 16u8; }
            let eq_val: bool = M == [0x42u8, 0x38u8, 0x99u8, 0x54u8];
            if eq_val { r = r | 32u8; }
            r as u16
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front");

    // Verify Z80 execution in debug and release.
    for (label, base_opts) in [
        ("debug", CompileOptions::debug()),
        ("release", CompileOptions::release()),
    ] {
        let out = aun_z80::compile_z80_with_options(
            &prog,
            &[],
            CompileOptions {
                code_origin: 0x0100,
                ram_base: 0x9000,
                ..base_opts
            },
        )
        .expect("compile_z80");
        let mut cpu = Z80::new();
        let mut hal = MockHal::default();
        cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
            .copy_from_slice(&out.resident_bin);
        cpu.sp = 0xBFFF;
        cpu.write8(0xFFFF, 0x76);
        cpu.push16(0xFFFF);
        cpu.pc = out.code_origin;
        cpu.halted = false;
        while !cpu.halted {
            assert!(cpu.steps < 50_000, "Z80 timeout on #168 ({label})");
            cpu.step(&mut hal);
        }
        assert_eq!(cpu.hl(), 63, "Z80 mismatch on #168 ({label}):\n{}", out.asm_listing);
    }
}

#[test]
fn z80_e2e_issue171_entry_attr_pins_function_at_code_origin() {
    let src = r#"
        #[inline(never)]
        fn helper_above(x: u8) -> u8 {
            x +% 10u8
        }

        #[entry]
        pub fn scene_entry(x: u8) -> u8 {
            helper_above(x) +% 2u8
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front");
    let out = aun_z80::compile_z80_with_options(
        &prog,
        &[],
        CompileOptions {
            code_origin: 0xC000,
            ram_base: 0xD000,
            ..CompileOptions::release()
        },
    )
    .expect("compile_z80");
    assert_eq!(
        out.symbols.get("scene_entry").copied(),
        Some(0xC000),
        "#[entry] must pin scene_entry at code_origin 0xC000:\n{}",
        out.asm_listing
    );
    assert_ne!(
        out.symbols.get("helper_above").copied(),
        Some(0xC000),
        "helper_above must not displace scene_entry at 0xC000"
    );

    // Execute starting directly at 0xC000 with A = 5 -> expects A = 17.
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[0xC000..0xC000 + out.resident_bin.len()].copy_from_slice(&out.resident_bin);
    cpu.sp = 0xEFFF;
    cpu.write8(0xFFFF, 0x76);
    cpu.push16(0xFFFF);
    cpu.a = 5;
    cpu.pc = 0xC000;
    cpu.halted = false;
    while !cpu.halted {
        assert!(cpu.steps < 10_000);
        cpu.step(&mut hal);
    }
    assert_eq!(cpu.a, 17);
}

#[test]
fn z80_e2e_issue166_inlined_bool_and_chain_threads_to_short_circuit_branches() {
    let helper_src = r#"
        struct Toc { magic: [u8; 4], n: u8 }
        static mut TOC: Toc @ 0xC000;
        static mut OUT: u8;

        #[inline]
        fn valid() -> bool {
            TOC.magic[0] == 0x42u8
                && TOC.magic[1] == 0x38u8
                && TOC.magic[2] == 0x38u8
                && TOC.magic[3] == 0x54u8
        }

        pub fn main() {
            if valid() {
                OUT = TOC.n;
            }
        }
    "#;
    let inline_src = r#"
        struct Toc { magic: [u8; 4], n: u8 }
        static mut TOC: Toc @ 0xC000;
        static mut OUT: u8;

        pub fn main() {
            if TOC.magic[0] == 0x42u8
                && TOC.magic[1] == 0x38u8
                && TOC.magic[2] == 0x38u8
                && TOC.magic[3] == 0x54u8
            {
                OUT = TOC.n;
            }
        }
    "#;
    let mut helper_prog = aun_front::compile_str(0, helper_src).expect("helper front");
    helper_prog.opt_goal = aun_ir::OptGoal::Size;
    let mut inline_prog = aun_front::compile_str(0, inline_src).expect("inline front");
    inline_prog.opt_goal = aun_ir::OptGoal::Size;

    let helper_out = aun_z80::compile_z80_with_options(
        &helper_prog,
        &[],
        CompileOptions {
            code_origin: 0x0100,
            ram_base: 0x9000,
            ..CompileOptions::release()
        },
    )
    .expect("helper compile");
    let inline_out = aun_z80::compile_z80_with_options(
        &inline_prog,
        &[],
        CompileOptions {
            code_origin: 0x0100,
            ram_base: 0x9000,
            ..CompileOptions::release()
        },
    )
    .expect("inline compile");

    assert_eq!(
        helper_out.resident_bin.len(),
        inline_out.resident_bin.len(),
        "inlined bool && helper ({} B) should match inline condition ({} B):\n--- helper ---\n{}\n--- inline ---\n{}",
        helper_out.resident_bin.len(),
        inline_out.resident_bin.len(),
        helper_out.asm_listing,
        inline_out.asm_listing
    );
    assert!(
        !helper_out.asm_listing.contains("or a"),
        "inlined bool && helper must not materialize/re-test 0/1 flags:\n{}",
        helper_out.asm_listing
    );

    // Also verify `if !valid()` and array `==` inside `#[inline] fn valid() -> bool` (#166 + #168).
    let arr_helper_src = r#"
        struct Toc { magic: [u8; 4], n: u8 }
        static mut TOC: Toc @ 0xC000;
        static mut OUT: u8;

        #[inline]
        fn valid() -> bool {
            TOC.magic == [0x42u8, 0x38u8, 0x38u8, 0x54u8]
        }

        pub fn main() {
            if valid() {
                OUT = TOC.n;
            }
        }
    "#;
    let mut arr_prog = aun_front::compile_str(0, arr_helper_src).expect("arr helper front");
    arr_prog.opt_goal = aun_ir::OptGoal::Size;
    let arr_out = aun_z80::compile_z80_with_options(
        &arr_prog,
        &[],
        CompileOptions {
            code_origin: 0x0100,
            ram_base: 0x9000,
            ..CompileOptions::release()
        },
    )
    .expect("arr helper compile");
    assert_eq!(
        arr_out.resident_bin.len(),
        inline_out.resident_bin.len(),
        "inlined array == helper ({} B) should match inline condition ({} B):\n{}",
        arr_out.resident_bin.len(),
        inline_out.resident_bin.len(),
        arr_out.asm_listing
    );
}

#[test]
fn z80_e2e_issue115_subslice_const_fold_and_runtime() {
    let src = r#"
        const MSG: [u8; 8] = [72u8, 69u8, 76u8, 76u8, 79u8, 33u8, 33u8, 0u8];
        static mut BUF: [u8; 6];

        #[inline(never)]
        fn sum(s: &const [u8]) -> u16 {
            let mut acc: u16 = 0u16;
            let n: u8 = s.len() as u8;
            for i in 0u8..n {
                acc = acc +% (s[i as u16] as u16);
            }
            acc
        }

        #[inline(never)]
        fn fill(s: &mut [u8], v: u8) {
            let n: u8 = s.len() as u8;
            for i in 0u8..n {
                s[i as u16] = v;
            }
        }

        pub fn main() -> u16 {
            let a: u16 = sum(&MSG[2..5]);      // 76 + 76 + 79 = 231
            let b: u16 = sum(&MSG[..2]);       // 72 + 69 = 141
            let c: u16 = sum(&MSG[5..]);       // 33 + 33 + 0 = 66
            let sub: &const [u8] = &MSG[1..6];
            let d: u16 = sum(&sub[1..4]);      // 76 + 76 + 79 = 231
            fill(&mut BUF[1..4], 5u8);
            let e: u16 = (BUF[0] as u16) +% (BUF[1] as u16) +% (BUF[3] as u16) +% (BUF[4] as u16); // 10
            a +% b +% c +% d +% e              // 231 + 141 + 66 + 231 + 10 = 679
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front");
    for (label, base_opts) in [
        ("debug", CompileOptions::debug()),
        ("release", CompileOptions::release()),
    ] {
        let out = aun_z80::compile_z80_with_options(
            &prog,
            &[],
            CompileOptions {
                code_origin: 0x0100,
                ram_base: 0x9000,
                ..base_opts
            },
        )
        .expect("compile_z80");
        if label == "release" {
            // Constant sub-slice `&MSG[2..5]` folds to `MSG + 2`.
            assert!(
                out.asm_listing.contains("MSG + 2"),
                "expected constant sub-slice `&MSG[2..5]` to fold to `MSG + 2`:\n{}",
                out.asm_listing
            );
        }
        let mut cpu = Z80::new();
        let mut hal = MockHal::default();
        cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
            .copy_from_slice(&out.resident_bin);
        cpu.sp = 0xBFFF;
        cpu.write8(0xFFFF, 0x76);
        cpu.push16(0xFFFF);
        cpu.pc = out.code_origin;
        cpu.halted = false;
        while !cpu.halted {
            assert!(cpu.steps < 50_000, "Z80 timeout on #115 ({label})");
            cpu.step(&mut hal);
        }
        assert_eq!(cpu.hl(), 679, "Z80 mismatch on #115 ({label}):\n{}", out.asm_listing);
    }
}

#[test]
fn z80_e2e_issue172_iy_loop_ptr_passed_as_ix_arg() {
    let src = r#"
        struct InputState { flip_l: u8, flip_r: u8, plunger: u8, nudge_dir: i8 }
        struct Ball { active: u8, x: i16, y: i16, vx: i16, vy: i16, flags: u8 }

        static mut INP: InputState;
        static mut BALLS: [Ball; 4];

        #[inline(never)]
        fn step_ball_substep(b: &mut Ball, boost: u8, ndg: i8) {
            b.vx = b.vx +% (ndg as i16);
            b.x = b.x +% b.vx +% (boost as i16);
            b.y = b.y +% b.vy;
            b.flags = b.flags | 1u8;
        }

        #[inline(never)]
        pub fn physics_step_frame(_gs: u16, inp: &InputState) {
            let fl: u8 = inp.flip_l;
            let fr: u8 = inp.flip_r;
            let pl: u8 = inp.plunger;
            let ndg: i8 = inp.nudge_dir;
            let boost: u8 = fl +% fr +% pl;
            for i in 0u8..4u8 {
                let b = &mut BALLS[i as u16];
                if b.active != 0u8 {
                    b.vy = b.vy +% 1i16;
                    step_ball_substep(b, boost, ndg);
                }
            }
        }

        pub fn main() -> u16 {
            INP = InputState { flip_l: 2u8, flip_r: 3u8, plunger: 1u8, nudge_dir: 4i8 };
            BALLS[0] = Ball { active: 1u8, x: 100i16, y: 200i16, vx: 5i16, vy: 10i16, flags: 0u8 };
            BALLS[2] = Ball { active: 1u8, x: 300i16, y: 400i16, vx: 1i16, vy: 2i16, flags: 0u8 };
            physics_step_frame(0u16, &INP);
            // BALLS[0]: vx = 9, vy = 11, x = 100 + 9 + 6 = 115, y = 211, flags = 1
            // BALLS[2]: vx = 5, vy = 3, x = 300 + 5 + 6 = 311, y = 403, flags = 1
            if BALLS[0].x != 115i16 || BALLS[0].y != 211i16 || BALLS[0].flags != 1u8 {
                return 0xFF01u16;
            }
            if BALLS[2].x != 311i16 || BALLS[2].y != 403i16 || BALLS[2].flags != 1u8 {
                return 0xFF02u16;
            }
            if BALLS[1].active != 0u8 || BALLS[3].active != 0u8 {
                return 0xFF03u16;
            }
            0x0072u16
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front");
    for (label, base_opts) in [
        ("debug", CompileOptions::debug()),
        ("release", CompileOptions::release()),
    ] {
        let out = aun_z80::compile_z80_with_options(
            &prog,
            &[],
            CompileOptions {
                code_origin: 0x0100,
                ram_base: 0x9000,
                ..base_opts
            },
        )
        .expect("compile_z80");

        let mut cpu = Z80::new();
        let mut hal = MockHal::default();
        cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
            .copy_from_slice(&out.resident_bin);
        cpu.sp = 0xBFFF;
        cpu.write8(0xFFFF, 0x76);
        cpu.push16(0xFFFF);
        cpu.pc = out.code_origin;
        cpu.halted = false;
        while !cpu.halted {
            assert!(cpu.steps < 50_000, "Z80 timeout on #172 ({label})");
            cpu.step(&mut hal);
        }
        assert_eq!(
            cpu.hl(),
            0x0072,
            "Z80 mismatch on #172 ({label}):\n{}",
            out.asm_listing
        );
    }
}

#[test]
fn z80_e2e_issue173_struct_lit_keeps_self_field_and_zeroes_only_tail() {
    let src = r#"
        struct Relics {
            counts: [u8; 10],
            hits: u8,
            cd: u8,
            warp: u8,
            icd: u16,
            bx: u8,
            by: u16,
            chakra: [u8; 3],
            parry: [u8; 2],
            draft: u8,
            last: u8,
            active: u8,
            deck: u8,
            pend: u8,
        }
        static mut R: Relics;

        #[inline(never)]
        fn reset_keep_counts() {
            R = Relics { counts: R.counts, .. };
            R.active = 0xFFu8;
        }

        pub fn main() -> u16 {
            R.counts = [1u8, 2u8, 3u8, 4u8, 5u8, 6u8, 7u8, 8u8, 9u8, 10u8];
            R.hits = 5u8;
            R.last = 9u8;
            R.pend = 4u8;
            reset_keep_counts();
            if R.counts[0] != 1u8 || R.counts[5] != 6u8 || R.counts[9] != 10u8 {
                return 0xFF01u16;
            }
            if R.hits != 0u8 || R.last != 0u8 || R.pend != 0u8 || R.active != 0xFFu8 {
                return 0xFF02u16;
            }
            0x0073u16
        }
    "#;
    let mut prog = aun_front::compile_str(0, src).expect("front");
    prog.opt_goal = aun_ir::OptGoal::Size;
    let out = aun_z80::compile_z80_with_options(
        &prog,
        &[],
        CompileOptions {
            code_origin: 0x0100,
            ram_base: 0x9000,
            ..CompileOptions::release()
        },
    )
    .expect("compile_z80");

    // `reset_keep_counts` must zero only the 18-byte tail (R + 10..R + 28, bc = 17), not all 28 bytes (bc = 27).
    let fn_body = out.asm_listing.split("reset_keep_counts:\n").nth(1).unwrap_or("");
    let fn_body = fn_body.split("\n\n").next().unwrap_or(fn_body);
    assert!(
        !fn_body.contains("0x001B") && !fn_body.contains("27"),
        "reset_keep_counts must not zero all 28 bytes:\n{fn_body}"
    );

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.sp = 0xBFFF;
    cpu.write8(0xFFFF, 0x76);
    cpu.push16(0xFFFF);
    cpu.pc = out.code_origin;
    cpu.halted = false;
    while !cpu.halted {
        assert!(cpu.steps < 50_000, "Z80 timeout on #173");
        cpu.step(&mut hal);
    }
    assert_eq!(cpu.hl(), 0x0073, "Z80 mismatch on #173:\n{}", out.asm_listing);
}

#[test]
fn z80_e2e_issue165_exhaustive_machine_match_elides_invalid_enum_panic() {
    let src = r#"
        machine Game {
            state Boot {
                x: u8,
            }
            state Play {
                state System {}
                state Stage1 { s: u8 }
                state Stage2 { s: u8 }
                initial System;
            }
            initial Boot;
            transitions {
                Boot -> Play::System;
                Play::Stage1 -> Play::System;
                Play::Stage2 -> Play::System;
            }
        }
        static mut G: Game;

        #[inline(never)]
        fn go_system() {
            match G {
                Boot(s) => s.goto(Play::System {}),
                Play::System(_) => {}
                Play::Stage1(s) => s.goto(Play::System {}),
                Play::Stage2(s) => s.goto(Play::System {}),
            }
        }

        pub fn main() -> u16 {
            G = Game::new();
            go_system();
            if is_state!(G, Game::Play::System) { 0x0065u16 } else { 0u16 }
        }
    "#;
    let mut prog = aun_front::compile_str(0, src).expect("front");
    prog.opt_goal = aun_ir::OptGoal::Size;
    let out = aun_z80::compile_z80_with_options(
        &prog,
        &[],
        CompileOptions {
            code_origin: 0x0100,
            ram_base: 0x9000,
            ..CompileOptions::release()
        },
    )
    .expect("compile_z80");

    assert!(
        !out.asm_listing.contains("__aun_panic"),
        "exhaustive machine match in release build must not emit __aun_panic:\n{}",
        out.asm_listing
    );

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.sp = 0xBFFF;
    cpu.write8(0xFFFF, 0x76);
    cpu.push16(0xFFFF);
    cpu.pc = out.code_origin;
    cpu.halted = false;
    while !cpu.halted {
        assert!(cpu.steps < 50_000, "Z80 timeout on #165");
        cpu.step(&mut hal);
    }
    assert_eq!(cpu.hl(), 0x0065, "Z80 mismatch on #165:\n{}", out.asm_listing);
}

#[test]
fn z80_e2e_issue174_pub_crate_fn_and_static_not_exported_in_sdasz80() {
    let src = r#"
        #[inline]
        pub(crate) fn disk_toc_valid(x: u8) -> bool {
            x == 0x42u8
        }
        pub(crate) static mut INTERNAL_STATE: u8 = 0u8;

        pub fn unit_entry(x: u8) -> u8 {
            if disk_toc_valid(x) {
                INTERNAL_STATE = 1u8;
                1u8
            } else {
                0u8
            }
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front");
    let (sdas, _, _) =
        aun_z80::compile_z80_sdasz80("unit_a", &prog, CompileOptions::release()).expect("sdasz80");
    assert!(
        sdas.contains(".globl  _unit_entry"),
        "pub fn must still be exported:\n{sdas}"
    );
    assert!(
        !sdas.contains("_disk_toc_valid") && !sdas.contains(".globl  disk_toc_valid"),
        "pub(crate) fn must not export a linker symbol:\n{sdas}"
    );
    assert!(
        !sdas.contains(".globl  INTERNAL_STATE"),
        "pub(crate) static must not export a linker symbol:\n{sdas}"
    );
}

#[test]
fn z80_e2e_issue169_typed_fn_ptr_api_table_and_volatile_ref() {
    let src = r#"
        #[stack(16)]
        type SfxPlayFn = extern "asm" fn(id: u8 in A) clobbers(AF, BC, DE, HL);
        #[stack(16)]
        type ReadPtrFn = extern "asm" fn(p: &u8 in HL) -> u8 in A clobbers(AF, BC, DE, HL);

        struct ClearTallyApi {
            sfx_play: SfxPlayFn,
            read_ptr: ReadPtrFn,
            vblank: &volatile u8,
            ctrl: &mut volatile u8,
        }

        static mut SFX_ACC: u8 = 0u8;
        static volatile mut VBLANK_FLAG: u8 = 0u8;
        static volatile mut CTRL_REG: u8 = 0u8;
        static SAMPLE: u8 = 40u8;

        #[inline(never)]
        fn sfx_impl(id: u8) {
            SFX_ACC = SFX_ACC +% id;
        }

        #[inline(never)]
        fn read_ptr_impl(p: &u8) -> u8 {
            *p +% 2u8
        }

        #[inline(never)]
        fn run_tally(api: &ClearTallyApi, s: &u8) -> u8 {
            api.sfx_play(10u8);
            api.sfx_play(5u8);
            api.ctrl.write(0x22u8);
            let a: u8 = api.read_ptr(s);
            let b: u8 = api.vblank.read();
            a +% b +% SFX_ACC
        }

        pub fn main() -> u16 {
            SFX_ACC = 0u8;
            VBLANK_FLAG = 7u8;
            CTRL_REG = 0u8;
            let api: ClearTallyApi = ClearTallyApi {
                sfx_play: sfx_impl,
                read_ptr: read_ptr_impl,
                vblank: &VBLANK_FLAG,
                ctrl: &mut CTRL_REG,
            };
            let res: u8 = run_tally(&api, &SAMPLE);
            // res = (40 + 2) + 7 + 15 = 64 = 0x40; CTRL_REG = 0x22 -> 0x2240
            ((CTRL_REG as u16) << 8u16) | (res as u16)
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front");
    let out = aun_z80::compile_z80_with_options(
        &prog,
        &[],
        CompileOptions {
            code_origin: 0x0100,
            ram_base: 0x9000,
            ..CompileOptions::release()
        },
    )
    .expect("z80");
    assert!(
        out.max_stack_bytes.is_some(),
        "#[stack(16)] on FnPtr type alias should keep static stack depth bounded; unknowns={:?}\n{}",
        out.stack_analysis.unknowns,
        out.asm_listing
    );
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.sp = 0xBFFF;
    cpu.write8(0xFFFF, 0x76);
    cpu.push16(0xFFFF);
    cpu.pc = out.code_origin;
    cpu.halted = false;
    while !cpu.halted {
        assert!(cpu.steps < 50_000, "Z80 timeout on #169:\n{}", out.asm_listing);
        cpu.step(&mut hal);
    }
    assert_eq!(cpu.hl(), 0x2240, "Z80 mismatch on #169:\n{}", out.asm_listing);
}

#[test]
fn z80_e2e_issue175_cold_ref_param_yields_ix_to_hot_loop_pointer() {
    let src = r#"
        struct InputState {
            flip_l: u8,
            flip_r: u8,
            plunger: u8,
            nudge_dir: i8,
        }
        struct Ball {
            active: u8,
            x: u16,
            y: u16,
            vx: u8,
            vy: u8,
            flags: u8,
            spin: u8,
            timer: u8,
            pad0: u8,
            pad1: u8,
            pad2: u8,
            score_mul: u8,
        }
        static mut BALLS: [Ball; 4];
        static mut INP: InputState = InputState {
            flip_l: 1u8,
            flip_r: 2u8,
            plunger: 3u8,
            nudge_dir: 4i8,
        };

        #[inline(never)]
        pub fn read_input_pair(inp: &InputState) -> u8 {
            inp.flip_l +% inp.flip_r
        }

        #[inline(never)]
        pub fn physics_step_frame(_gs: u16, inp: &InputState) -> u8 {
            let fl: u8 = inp.flip_l;
            let fr: u8 = inp.flip_r;
            let pl: u8 = inp.plunger;
            let nd: u8 = inp.nudge_dir as u8;
            let boost: u8 = fl +% fr +% pl +% nd;
            let mut acc: u8 = 0u8;
            for i in 0u8..4u8 {
                let bi: u16 = i as u16;
                if BALLS[bi].active != 0u8 {
                    BALLS[bi].vx = BALLS[bi].vx +% boost;
                    BALLS[bi].vy = BALLS[bi].vy +% 1u8;
                    BALLS[bi].score_mul = BALLS[bi].score_mul +% BALLS[bi].vx +% BALLS[bi].vy;
                    acc = acc +% BALLS[bi].score_mul;
                }
            }
            acc
        }

        pub fn main() -> u16 {
            BALLS[0].active = 1u8;
            BALLS[0].vx = 2u8;
            BALLS[0].vy = 3u8;
            BALLS[0].score_mul = 5u8;
            BALLS[2].active = 1u8;
            BALLS[2].vx = 1u8;
            BALLS[2].vy = 4u8;
            BALLS[2].score_mul = 7u8;
            let p: u8 = read_input_pair(&INP);
            let s: u8 = physics_step_frame(0u16, &INP);
            // boost = 1+2+3+4 = 10
            // ball 0: vx=12, vy=4, score_mul=5+12+4=21
            // ball 2: vx=11, vy=5, score_mul=7+11+5=23
            // s = 44 (0x2C), p = 3 (0x03) -> 0x032C
            ((p as u16) << 8u16) | (s as u16)
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front");
    let out = aun_z80::compile_z80_with_options(
        &prog,
        &[],
        CompileOptions {
            code_origin: 0x0100,
            ram_base: 0x9000,
            ..CompileOptions::release()
        },
    )
    .expect("z80");

    let start_pair = out.asm_listing.find("read_input_pair:").unwrap();
    let end_pair = out.asm_listing[start_pair + 1..]
        .find("\nphysics_step_frame:")
        .unwrap();
    let pair_body = &out.asm_listing[start_pair..start_pair + 1 + end_pair];
    assert!(
        !pair_body.contains("push ix"),
        "short read-only entry prefix `read_input_pair` must not bind IX:\n{pair_body}"
    );

    let start_phys = out.asm_listing.find("physics_step_frame:").unwrap();
    let end_phys = out.asm_listing[start_phys + 1..]
        .find("\nmain:")
        .unwrap_or(out.asm_listing.len() - start_phys - 1);
    let phys_body = &out.asm_listing[start_phys..start_phys + 1 + end_phys];
    assert!(
        phys_body.contains("(ix +") && !phys_body.contains("(iy +"),
        "hot ball loop in `physics_step_frame` must get IX instead of being pushed to IY:\n{phys_body}"
    );

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.sp = 0xBFFF;
    cpu.write8(0xFFFF, 0x76);
    cpu.push16(0xFFFF);
    cpu.pc = out.code_origin;
    cpu.halted = false;
    while !cpu.halted {
        assert!(cpu.steps < 50_000, "Z80 timeout on #175:\n{}", out.asm_listing);
        cpu.step(&mut hal);
    }
    assert_eq!(cpu.hl(), 0x032C, "Z80 mismatch on #175:\n{}", out.asm_listing);
}

#[test]
fn z80_e2e_issue138_disjoint_if_else_bools_not_bitpacked_and_keep_u8_in_reg() {
    let src = r#"
        struct Capsule {
            active: u8,
            cat: u8,
            sub_id: u8,
        }
        static mut CAPS: [Capsule; 4];
        static mut HAND_ID: [u8; 4] = [0xFFu8; 4];
        static mut HAND_TIER: [u8; 4] = [0u8; 4];
        static mut SCORE: u16 = 0u16;
        static mut LOG: u8 = 0u8;

        #[inline(never)]
        fn fx_a(x: u8) { LOG = LOG +% x; }
        #[inline(never)]
        fn fx_b(x: u8) { LOG = LOG ^ x; }

        #[inline(never)]
        pub fn collect_capsule(slot: u8) {
            let cat: u8 = CAPS[slot as u16].cat;
            let sub_id: u8 = CAPS[slot as u16].sub_id;
            CAPS[slot as u16].active = 0u8;
            fx_a(1u8);
            fx_b(2u8);
            if cat == 0u8 {
                let mut applied: bool = false;
                if sub_id == 1u8 {
                    SCORE = SCORE +% 10u16;
                    applied = true;
                } else if sub_id == 2u8 {
                    SCORE = SCORE +% 20u16;
                    applied = true;
                }
                if !applied {
                    SCORE = SCORE +% 50u16;
                }
            } else {
                let mut done: bool = false;
                for k in 0u8..4u8 {
                    let ki: u16 = k as u16;
                    if HAND_ID[ki] == sub_id && HAND_TIER[ki] < 3u8 {
                        HAND_TIER[ki] = HAND_TIER[ki] +% 1u8;
                        done = true;
                        break;
                    }
                }
                if !done {
                    for k in 0u8..4u8 {
                        let ki: u16 = k as u16;
                        if HAND_ID[ki] == 0xFFu8 {
                            HAND_ID[ki] = sub_id;
                            HAND_TIER[ki] = 1u8;
                            done = true;
                            break;
                        }
                    }
                }
            }
        }

        pub fn main() -> u16 {
            CAPS[0] = Capsule { active: 1u8, cat: 0u8, sub_id: 2u8 };
            CAPS[1] = Capsule { active: 1u8, cat: 1u8, sub_id: 7u8 };
            CAPS[2] = Capsule { active: 1u8, cat: 1u8, sub_id: 7u8 };
            collect_capsule(0u8);
            collect_capsule(1u8);
            collect_capsule(2u8);
            // SCORE = 20, HAND_ID[0] = 7, HAND_TIER[0] = 2 -> 20 + 7 + 2 = 29 (0x001D)
            SCORE +% (HAND_ID[0] as u16) +% (HAND_TIER[0] as u16)
        }
    "#;
    let mut prog = aun_front::compile_str(0, src).expect("front");
    aun_ir::opt::optimize_program(&mut prog);
    let cc = prog
        .functions
        .iter()
        .find(|f| f.name == "collect_capsule")
        .unwrap();
    assert!(
        !cc.locals.iter().any(|l| l.name.starts_with("__aun_bool_pack_")),
        "disjoint `applied` and `done` bools in `collect_capsule` must not be bit-packed"
    );

    let prog2 = aun_front::compile_str(0, src).expect("front");
    let out = aun_z80::compile_z80_with_options(
        &prog2,
        &[],
        CompileOptions {
            code_origin: 0x0100,
            ram_base: 0x9000,
            ..CompileOptions::release()
        },
    )
    .expect("z80");
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.sp = 0xBFFF;
    cpu.write8(0xFFFF, 0x76);
    cpu.push16(0xFFFF);
    cpu.pc = out.code_origin;
    cpu.halted = false;
    while !cpu.halted {
        assert!(cpu.steps < 50_000, "Z80 timeout on #138:\n{}", out.asm_listing);
        cpu.step(&mut hal);
    }
    assert_eq!(cpu.hl(), 0x001D, "Z80 mismatch on #138:\n{}", out.asm_listing);
}

#[test]
fn z80_e2e_issue120_bcd_small_const_updates_and_checked_direct_dest() {
    // 1. Small constant updates: in-place (+% 1, -% 1, += 1) and out-of-place (R = A +% 1)
    //    across odd (3) and even (8) digit widths.
    for n in [3u8, 8u8] {
        let modulus = aun_ir::bcd::modulus(n);
        let src = format!(
            r#"
            static mut A: bcd<{n}>;
            static mut R: bcd<{n}>;
            pub fn inc_in_place() {{ A = A +% 1; }}
            pub fn dec_in_place() {{ A = A -% 1; }}
            pub fn inc_out_of_place() {{ R = A +% 1; }}
            pub fn checked_add_assign_1() {{ A += 1; }}
            pub fn main() {{ inc_in_place(); }}
            "#
        );
        let prog = aun_front::compile_str(0, &src).expect("front");
        let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
            .expect("z80");
        assert!(
            !out.asm_listing.contains("__aun_bcd_add_"),
            "n={n} small const updates should lower to BcdChainConst without calling helper:\n{}",
            out.asm_listing
        );
        assert!(
            !out.asm_listing.contains("ldir"),
            "n={n} release `A += 1` must eliminate staging MemCopy:\n{}",
            out.asm_listing
        );
        let addr_a = out.globals.iter().find(|g| g.name == "A").unwrap().addr;
        let addr_r = out.globals.iter().find(|g| g.name == "R").unwrap().addr;
        let mut cpu = Z80::new();
        let mut hal = MockHal::default();
        cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
            .copy_from_slice(&out.resident_bin);
        let run_fn = |cpu: &mut Z80, hal: &mut MockHal, sym: &str, init_a: u64| -> (u64, u64, u64) {
            for (i, b) in aun_ir::bcd::pack(init_a as i64, n).iter().enumerate() {
                cpu.write8(addr_a + i as u16, *b);
            }
            for i in 0..u16::from(n.div_ceil(2)) {
                cpu.write8(addr_r + i, 0);
            }
            cpu.sp = 0xF000;
            cpu.write8(0xFFFF, 0x76);
            cpu.push16(0xFFFF);
            cpu.pc = out.symbols[sym];
            cpu.halted = false;
            let start = cpu.tstates;
            while !cpu.halted {
                assert!(cpu.steps < 50_000);
                cpu.step(hal);
                if n % 2 == 1 {
                    assert!(cpu.read8(addr_a + u16::from(n / 2)) <= 9);
                    assert!(cpu.read8(addr_r + u16::from(n / 2)) <= 9);
                }
            }
            let cycles = cpu.tstates - start;
            let a_bytes: Vec<u8> = (0..u16::from(n.div_ceil(2)))
                .map(|i| cpu.read8(addr_a + i))
                .collect();
            let r_bytes: Vec<u8> = (0..u16::from(n.div_ceil(2)))
                .map(|i| cpu.read8(addr_r + i))
                .collect();
            (
                aun_ir::bcd::unpack(&a_bytes, n).unwrap(),
                aun_ir::bcd::unpack(&r_bytes, n).unwrap(),
                cycles,
            )
        };
        // Ordinary case vs all-nine worst case for in-place +1
        let (a1, _, cyc_ord) = run_fn(&mut cpu, &mut hal, "inc_in_place", 123);
        assert_eq!(a1, 124);
        let (a2, _, cyc_nine) = run_fn(&mut cpu, &mut hal, "inc_in_place", modulus - 1);
        assert_eq!(a2, 0);
        assert!(
            cyc_ord < cyc_nine,
            "n={n}: expected early exit on ordinary +1 ({cyc_ord}T) < all-nine ({cyc_nine}T)\n{}",
            out.asm_listing
        );
        // In-place -1: ordinary and full-borrow (0 -> modulus - 1)
        let (a3, _, _) = run_fn(&mut cpu, &mut hal, "dec_in_place", 120);
        assert_eq!(a3, 119);
        let (a4, _, _) = run_fn(&mut cpu, &mut hal, "dec_in_place", 0);
        assert_eq!(a4, modulus - 1);
        // Out-of-place R = A +% 1: upper bytes must be copied accurately!
        let (a5, r5, _) = run_fn(&mut cpu, &mut hal, "inc_out_of_place", modulus - 10);
        assert_eq!(a5, modulus - 10);
        assert_eq!(r5, modulus - 9);
        // Release `A += 1`: works in-place!
        let (a6, _, _) = run_fn(&mut cpu, &mut hal, "checked_add_assign_1", 99);
        assert_eq!(a6, 100);
    }

    // 2. Checked `R = A + B` and `A += B`:
    //    - release (`check_overflow = false`) elides staging `MemCopy`
    //    - debug (`check_overflow = true`) retains staging so overflow trap leaves `A` untouched!
    let checked_src = r#"
        static mut A: bcd<4>;
        static mut B: bcd<4>;
        static mut R: bcd<4>;
        pub fn add_checked() { R = A + B; }
        pub fn add_assign_checked() { A += B; }
        pub fn main() { add_assign_checked(); }
    "#;
    let prog_c = aun_front::compile_str(0, checked_src).expect("front");
    let out_rel = aun_z80::compile_z80_with_options(&prog_c, &[], CompileOptions::release())
        .expect("z80 release");
    assert!(
        !out_rel.asm_listing.contains("ldir"),
        "release checked BCD add / += must elide staging ldir:\n{}",
        out_rel.asm_listing
    );
    let out_dbg = aun_z80::compile_z80_with_options(&prog_c, &[], CompileOptions::debug())
        .expect("z80 debug");
    let addr_a_dbg = out_dbg.globals.iter().find(|g| g.name == "A").unwrap().addr;
    let addr_b_dbg = out_dbg.globals.iter().find(|g| g.name == "B").unwrap().addr;
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out_dbg.code_origin as usize..out_dbg.code_origin as usize + out_dbg.resident_bin.len()]
        .copy_from_slice(&out_dbg.resident_bin);
    // Set A = 9999, B = 1 -> overflow trap in debug mode MUST leave A == 9999!
    for (i, b) in aun_ir::bcd::pack(9999, 4).iter().enumerate() {
        cpu.write8(addr_a_dbg + i as u16, *b);
    }
    for (i, b) in aun_ir::bcd::pack(1, 4).iter().enumerate() {
        cpu.write8(addr_b_dbg + i as u16, *b);
    }
    cpu.sp = 0xF000;
    cpu.write8(0xFFFF, 0x76);
    cpu.push16(0xFFFF);
    cpu.pc = out_dbg.symbols["main"];
    cpu.halted = false;
    while !cpu.halted {
        assert!(cpu.steps < 50_000);
        cpu.step(&mut hal);
    }
    assert_ne!(cpu.pc, 0x0000, "debug overflow should trap in __aun_panic");
    let a_after: Vec<u8> = (0..2).map(|i| cpu.read8(addr_a_dbg + i)).collect();
    assert_eq!(
        aun_ir::bcd::unpack(&a_after, 4),
        Some(9999),
        "debug overflow trap must preserve original destination A"
    );
}

#[test]
fn z80_e2e_issue96_u16_small_const_fast_path_split_in_speed_mode() {
    let src = r#"
        #[inline(never)]
        pub fn check_wait(wait: u16) -> u8 {
            let mut bits: u8 = 0u8;
            if wait > 1u16 { bits = bits | 1u8; }
            if wait <= 1u16 { bits = bits | 2u8; }
            if wait >= 255u16 { bits = bits | 4u8; }
            if wait < 255u16 { bits = bits | 8u8; }
            bits
        }

        pub fn main() -> u16 {
            let mut acc: u16 = 0u16;
            // 0: <=1 (2) | <255 (8) = 10
            acc = acc +% (check_wait(0u16) as u16);
            // 1: <=1 (2) | <255 (8) = 10
            acc = acc +% ((check_wait(1u16) as u16) << 4u16);
            // 2: >1 (1) | <255 (8) = 9
            acc = acc +% ((check_wait(2u16) as u16) << 8u16);
            // 255: >1 (1) | >=255 (4) = 5; 256: >1 (1) | >=255 (4) = 5; 0xFFFF: 5
            let hi_sum: u8 = check_wait(255u16) +% check_wait(256u16) +% check_wait(0xFFFFu16);
            // hi_sum = 15 (0xF); acc = 0x09AA + 0xF000 = 0xF9AA
            acc +% ((hi_sum as u16) << 12u16)
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front");
    let out = aun_z80::compile_z80_with_options(
        &prog,
        &[],
        CompileOptions {
            code_origin: 0x0100,
            ram_base: 0x9000,
            ..CompileOptions::release()
        },
    )
    .expect("z80");
    let start = out.asm_listing.find("check_wait:").unwrap();
    let end = out.asm_listing[start + 1..].find("\nmain:").unwrap();
    let body = &out.asm_listing[start..start + 1 + end];
    assert!(
        !body.contains("sbc hl, de") && body.contains("cp 0x02") && body.contains("cp 0xFF"),
        "speed mode should split u16 small-const compares into hi-byte `or a` + low-byte `cp`:\n{body}"
    );
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.sp = 0xBFFF;
    cpu.write8(0xFFFF, 0x76);
    cpu.push16(0xFFFF);
    cpu.pc = out.code_origin;
    cpu.halted = false;
    while !cpu.halted {
        assert!(cpu.steps < 50_000, "Z80 timeout on #96:\n{}", out.asm_listing);
        cpu.step(&mut hal);
    }
    assert_eq!(cpu.hl(), 0xF9AA, "Z80 mismatch on #96:\n{}", out.asm_listing);
}

#[test]
fn z80_e2e_issue114_fixed_mul_hook_and_trunc_rounding() {
    // 1. Built-in #[fixed_rounding(trunc)] vs default floor on Z80 (both q8_8 and q10_6).
    let src = r#"
        #[inline(never)]
        fn mul_q88_floor(a: q8_8, b: q8_8) -> q8_8 {
            a *% b
        }

        #[inline(never)]
        #[fixed_rounding(trunc)]
        fn mul_q88_trunc(a: q8_8, b: q8_8) -> q8_8 {
            a *% b
        }

        #[inline(never)]
        fn mul_q106_floor(a: q10_6, b: q10_6) -> q10_6 {
            a *% b
        }

        #[inline(never)]
        #[fixed_rounding(trunc)]
        fn mul_q106_trunc(a: q10_6, b: q10_6) -> q10_6 {
            a *% b
        }

        pub fn main() -> u16 {
            // q8_8: -0.5 (-128) * 0.004 (1) = -128/256 -> floor = -1, trunc = 0
            let f8: i16 = mul_q88_floor(-0.5q8_8, 0.004q8_8).raw();
            let t8: i16 = mul_q88_trunc(-0.5q8_8, 0.004q8_8).raw();
            // q8_8 exact: -1.5 (-384) * 0.5 (128) = -49152/256 = -192 (exact in both!)
            let e8: i16 = mul_q88_trunc(-1.5q8_8, 0.5q8_8).raw();
            // q10_6: -0.5 (-32) * 0.016 (1) = -32/64 -> floor = -1, trunc = 0
            let f6: i16 = mul_q106_floor(-0.5q10_6, 0.016q10_6).raw();
            let t6: i16 = mul_q106_trunc(-0.5q10_6, 0.016q10_6).raw();
            // Check all 5 values and pack result bits: expect 0x001F
            let mut ok: u16 = 0u16;
            if f8 == -1i16 { ok = ok | 1u16; }
            if t8 == 0i16 { ok = ok | 2u16; }
            if e8 == -192i16 { ok = ok | 4u16; }
            if f6 == -1i16 { ok = ok | 8u16; }
            if t6 == 0i16 { ok = ok | 16u16; }
            ok
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front");
    let out = aun_z80::compile_z80_with_options(
        &prog,
        &[],
        CompileOptions {
            code_origin: 0x0100,
            ram_base: 0x9000,
            ..CompileOptions::release()
        },
    )
    .expect("z80");
    assert!(
        out.asm_listing.contains("__aun_mulfix_s16_trunc"),
        "expected __aun_mulfix_s16_trunc helper:\n{}",
        out.asm_listing
    );
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.sp = 0xBFFF;
    cpu.write8(0xFFFF, 0x76);
    cpu.push16(0xFFFF);
    cpu.pc = out.code_origin;
    cpu.halted = false;
    while !cpu.halted {
        assert!(cpu.steps < 50_000, "Z80 timeout on #114");
        cpu.step(&mut hal);
    }
    assert_eq!(cpu.hl(), 0x001F, "Z80 mismatch on #114:\n{}", out.asm_listing);

    // 2. Custom #[fixed_mul(q8_8)] extern "asm" hook linked with external ASM routine.
    let hook_src = r#"
        extern "asm" {
            #[fixed_mul(q8_8)]
            #[wcet(50T)]
            fn custom_fmul_q88(a: q8_8 in HL, b: q8_8 in DE) -> q8_8 in HL clobbers(AF, HL);
        }

        pub fn main() -> u16 {
            let r: q8_8 = 1.0q8_8 *% 2.0q8_8;
            r.raw() as u16
        }
    "#;
    let ext_asm = aun_z80::ExternalAsm {
        name: "custom_fmul.s".to_string(),
        source: r#"
.area _CODE
custom_fmul_q88::
    add hl, de
    ret
"#
        .to_string(),
        is_startup: false,
        owner_state: None,
    };
    let prog_h = aun_front::compile_str(0, hook_src).expect("front hook");
    let out_h = aun_z80::compile_z80_with_external_asms(
        &prog_h,
        &[ext_asm],
        CompileOptions {
            code_origin: 0x0100,
            ram_base: 0x9000,
            ..CompileOptions::release()
        },
    )
    .expect("z80 hook");
    assert!(
        out_h.asm_listing.contains("call custom_fmul_q88")
            || out_h.asm_listing.contains("jp custom_fmul_q88"),
        "#[fixed_mul(q8_8)] must emit call/tail-jump to bound extern even for constant operands:\n{}",
        out_h.asm_listing
    );
    let mut cpu2 = Z80::new();
    let mut hal2 = MockHal::default();
    cpu2.ram[out_h.code_origin as usize..out_h.code_origin as usize + out_h.resident_bin.len()]
        .copy_from_slice(&out_h.resident_bin);
    cpu2.sp = 0xBFFF;
    cpu2.write8(0xFFFF, 0x76);
    cpu2.push16(0xFFFF);
    cpu2.pc = out_h.code_origin;
    cpu2.halted = false;
    while !cpu2.halted {
        assert!(cpu2.steps < 50_000, "Z80 timeout on #114 hook");
        cpu2.step(&mut hal2);
    }
    // custom_fmul_q88 returns HL + DE = 0x0100 + 0x0200 = 0x0300 (proving the custom hook ran!)
    assert_eq!(cpu2.hl(), 0x0300, "Z80 hook mismatch on #114:\n{}", out_h.asm_listing);
}

#[test]
fn z80_e2e_issue103_soa_pool_aligned_field_arrays() {
    let src = r#"
        struct Bullet {
            x: u8,
            y: u8,
            vx: u8,
        }

        #[layout(soa, align(256))]
        static mut BULLETS: Pool<Bullet, 8>;

        pub fn main() -> u16 {
            let h0: Handle<Bullet> = BULLETS.alloc_or_panic(Bullet { x: 10u8, y: 20u8, vx: 3u8 });
            let h1: Handle<Bullet> = BULLETS.alloc_or_panic(Bullet { x: 40u8, y: 50u8, vx: 5u8 });
            for b in BULLETS.iter_mut() {
                b.x = b.x +% b.vx;
            }
            BULLETS.get_mut(h0).y = 77u8;
            let a: u8 = BULLETS.get(h0).x +% BULLETS.get(h0).y; // 13 + 77 = 90 (0x5A)
            BULLETS.free(h0);
            let mut bsum: u8 = 0u8;
            for h in BULLETS.iter_handles() {
                bsum = bsum +% BULLETS.get(h).x; // 45 (0x2D)
            }
            ((a as u16) << 8u16) | (bsum as u16)
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front");
    let out = aun_z80::compile_z80_with_options(
        &prog,
        &[],
        CompileOptions {
            code_origin: 0x0100,
            ram_base: 0x9000,
            ..CompileOptions::release()
        },
    )
    .expect("z80");
    // Verify per-field arrays exist and are 256-byte aligned!
    for fname in ["__soa_BULLETS_x", "__soa_BULLETS_y", "__soa_BULLETS_vx"] {
        let g = out
            .globals
            .iter()
            .find(|g| g.name == fname)
            .unwrap_or_else(|| panic!("missing SoA field global `{fname}`"));
        assert_eq!(
            g.addr & 0xFF,
            0,
            "SoA field global `{fname}` at 0x{:04X} must be 256-byte aligned",
            g.addr
        );
    }
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.sp = 0xBFFF;
    cpu.write8(0xFFFF, 0x76);
    cpu.push16(0xFFFF);
    cpu.pc = out.code_origin;
    cpu.halted = false;
    while !cpu.halted {
        assert!(cpu.steps < 50_000, "Z80 timeout on #103:\n{}", out.asm_listing);
        cpu.step(&mut hal);
    }
    assert_eq!(cpu.hl(), 0x5A2D, "Z80 mismatch on #103:\n{}", out.asm_listing);
}

#[test]
fn z80_e2e_issue130_enforced_recursion_budget_and_partial_stack_analysis() {
    // 1. Enforced recursion budget: proves a finite stack bound with zero unknowns/assumptions
    //    and enforces max_depth at runtime on Z80.
    let bounded_src = r#"
        static mut ACC: u8 = 0u8;

        #[reentrant(max_depth = 4)]
        fn step_down(n: u8) -> u8 {
            if !recursion_budget_ok() {
                return 0xEEu8;
            }
            if n == 0u8 {
                return ACC;
            }
            ACC = ACC +% 1u8;
            step_down(n -% 1u8)
        }

        pub fn main() -> u16 {
            ACC = 0u8;
            let a: u8 = step_down(3u8);
            let b: u8 = step_down(6u8);
            ACC = 10u8;
            let c: u8 = step_down(2u8);
            // a == 3 (fits in depth 4), b == 0xEE (rejected at depth 5), c == 12 (counter unwound)
            if b != 0xEEu8 {
                return 0xBAD0u16;
            }
            return ((a as u16) << 8u16) | (c as u16);
        }
    "#;
    let prog = aun_front::compile_str(0, bounded_src).expect("front compile bounded");
    let out = compile_z80(&prog).expect("z80 compile bounded");
    assert!(
        out.stack_analysis.max_stack_bytes.is_some(),
        "enforced #[reentrant(max_depth = 4)] must yield a proven stack bound, unknowns: {:?}",
        out.stack_analysis.unknowns
    );
    assert!(
        out.stack_analysis.assumptions.is_empty(),
        "enforced recursion budget is compiler-enforced, not an unchecked assumption: {:?}",
        out.stack_analysis.assumptions
    );
    assert!(
        out.stack_analysis
            .enforced_recursions
            .iter()
            .any(|r| r.symbol == "step_down" && r.max_depth == 4 && r.per_frame_bytes >= 2),
        "expected enforced recursion record for step_down, got: {:?}",
        out.stack_analysis.enforced_recursions
    );
    assert!(
        out.stack_analysis
            .function_local_bounds
            .contains_key("step_down"),
        "expected local stack bound for step_down"
    );

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.sp = 0xBFFF;
    cpu.write8(0xFFFF, 0x76);
    cpu.push16(0xFFFF);
    cpu.pc = out.code_origin;
    cpu.halted = false;
    while !cpu.halted {
        assert!(cpu.steps < 50_000, "Z80 timeout on #130:\n{}", out.asm_listing);
        cpu.step(&mut hal);
    }
    assert_eq!(cpu.hl(), 0x030C, "Z80 mismatch on #130:\n{}", out.asm_listing);

    // 2. Unbounded recursion: remains unknown, but partial stack analysis still reports
    //    per-function local max stack bytes.
    let unbounded_src = r#"
        #[reentrant]
        fn walk_unbounded(n: u8) -> u8 {
            if n == 0u8 {
                return 0u8;
            }
            walk_unbounded(n -% 1u8) +% 1u8
        }

        pub fn main() -> u8 {
            walk_unbounded(3u8)
        }
    "#;
    let uprog = aun_front::compile_str(0, unbounded_src).expect("front compile unbounded");
    let uout = compile_z80(&uprog).expect("z80 compile unbounded");
    assert!(uout.stack_analysis.max_stack_bytes.is_none());
    assert!(
        uout.stack_analysis
            .unknowns
            .iter()
            .any(|u| u.symbol == "walk_unbounded" && u.reason.contains("recursively")),
        "expected recursion unknown, got: {:?}",
        uout.stack_analysis.unknowns
    );
    assert!(
        uout.stack_analysis
            .function_local_bounds
            .contains_key("walk_unbounded"),
        "partial stack analysis must still report local bound for walk_unbounded"
    );
}

#[test]
fn z80_e2e_issue176_fn_ptr_stack_arg_no_spill() {
    let src = r#"
        pub type BlipFn = extern "asm" fn(
            ch: u8 in A,
            tp: u16 in DE,
            vol_ticks: u16 in stack
        ) -> u16 in HL clobbers(A, B, C, D, E, H, L, F);

        pub struct Api {
            pad: u16,
            blip: BlipFn,
        }

        extern "asm" {
            fn _blip(
                ch: u8 in A,
                tp: u16 in DE,
                vol_ticks: u16 in stack
            ) -> u16 in HL clobbers(A, B, C, D, E, H, L, F);
        }

        static mut API: Api;

        pub fn call_via_global(pct: u8) -> u16 {
            let tp: u16 = 340u16 -% ((pct as u16) << 1u16);
            API.blip(3u8, tp, 0x020Bu16)
        }

        pub fn main() -> u16 {
            API.blip = _blip;
            call_via_global(10u8)
        }
    "#;
    let ext_asm = r#"
        .globl _blip
        _blip:
            pop hl        ; ret_addr
            pop bc        ; vol_ticks = 0x020B
            push hl       ; restore ret_addr
            ; Return (A + DE + BC) in HL: 3 + (340 - 20) + 0x020B = 3 + 320 + 523 = 846 = 0x034E
            ld l, a
            ld h, 0
            add hl, de
            add hl, bc
            ret
    "#;
    let prog = aun_front::compile_str(0, src).expect("front compile #176");
    let opts = CompileOptions {
        check_bounds: false,
        check_overflow: false,
        ..CompileOptions::default()
    };
    let ext = aun_z80::ExternalAsm {
        name: "blip.s".to_string(),
        source: ext_asm.to_string(),
        owner_state: None,
        is_startup: false,
    };
    let out = aun_z80::compile_z80_with_external_asms(&prog, &[ext], opts)
        .expect("z80 compile #176");

    // Extract `call_via_global` assembly and verify the fn pointer is NOT spilled to RAM.
    let fn_asm = out
        .asm_listing
        .split("call_via_global:")
        .nth(1)
        .and_then(|s| s.split("\nmain:").next())
        .expect("call_via_global in asm_listing");
    let hl_stores = fn_asm
        .lines()
        .filter(|l| l.trim().starts_with("ld (") && l.trim().ends_with(", hl"))
        .count();
    assert_eq!(
        hl_stores, 0,
        "issue #176: fn pointer must not be spilled to RAM in call_via_global:\n{fn_asm}"
    );

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.sp = 0xBFFF;
    cpu.write8(0xFFFF, 0x76);
    cpu.push16(0xFFFF);
    cpu.pc = out.code_origin;
    cpu.halted = false;
    while !cpu.halted {
        assert!(cpu.steps < 50_000, "Z80 timeout on #176:\n{}", out.asm_listing);
        cpu.step(&mut hal);
    }
    assert_eq!(cpu.hl(), 0x034E, "Z80 mismatch on #176:\n{}", out.asm_listing);
}

#[test]
fn z80_e2e_issue177_phase_a_asm_operands_labels_and_interpolation() {
    let src = r#"
        struct Ball {
            x: u8,
            y: u8,
            vx: u8,
        }

        const STEP_BONUS: u8 = 5u8;

        static mut G_BALL: Ball;

        pub fn main() -> u16 {
            G_BALL.x = 10u8;
            G_BALL.y = 20u8;
            G_BALL.vx = 4u8;
            let k: u8 = 3u8;
            let mut out_a: u8 = 0u8;
            let mut out_sz: u8 = 0u8;
            unsafe {
                asm!(
                    "; add vx + STEP_BONUS k times into A\n",
                    "ld b, a\n",
                    "ld a, ({G_BALL.vx})\n",
                    "ld c, a\n",
                    "xor a\n",
                    "1$:\n",
                    "add a, c\n",
                    "djnz 1$\n",
                    "add a, {STEP_BONUS}\n",
                    "ld l, {offset_of(Ball, vx)}\n",
                    "add a, l\n",
                    "ld l, {sizeof(Ball)}\n",
                    "jr .Ldone\n",
                    ".Ldone:\n",
                    in("a") k,
                    out("a") out_a,
                    out("l") out_sz,
                    clobbers(B, C, L, F),
                );
            }
            // out_a = 4 * 3 + 5 + offset_of(Ball, vx)=2 = 19 (0x13)
            // out_sz = sizeof(Ball) = 3 (0x03)
            return ((out_sz as u16) << 8u16) | (out_a as u16);
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front compile #177 Phase A");
    let out = compile_z80(&prog).expect("z80 compile #177 Phase A");

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.sp = 0xBFFF;
    cpu.write8(0xFFFF, 0x76);
    cpu.push16(0xFFFF);
    cpu.pc = out.code_origin;
    cpu.halted = false;
    while !cpu.halted {
        assert!(cpu.steps < 50_000, "Z80 timeout on #177 Phase A:\n{}", out.asm_listing);
        cpu.step(&mut hal);
    }
    assert_eq!(cpu.hl(), 0x0313, "Z80 mismatch on #177 Phase A:\n{}", out.asm_listing);
}

#[test]
fn z80_e2e_issue177_phase_b_naked_fn_abi_fn_ptr_and_inline_data() {
    let src = r#"
        struct Ball {
            x: u8,
            y: u8,
            vx: u8,
        }

        #[stack(4)]
        pub type StepFn = extern "asm" fn(b: &mut Ball in HL, k: u8 in A) -> u8 in A clobbers(A, B, C, H, L, F);

        #[naked]
        #[stack(4)]
        #[wcet(120T)]
        pub fn step_ball(b: &mut Ball in HL, k: u8 in A) -> u8 in A clobbers(A, B, C, H, L, F) {
            asm!(
                "ld b, a\n",
                "push hl\n",
                "ld c, {offset_of(Ball, vx)}\n",
                "ld a, l\n",
                "add a, c\n",
                "ld l, a\n",
                "jr nc, 1$\n",
                "inc h\n",
                "1$:\n",
                "ld c, (hl)\n",
                "pop hl\n",
                "ld a, (hl)\n",
                "2$:\n",
                "add a, c\n",
                "djnz 2$\n",
                "ld c, a\n",
                "ld a, (.Lbonus)\n",
                "add a, c\n",
                "ld (hl), a\n",
                "ret\n",
                ".Lbonus:\n",
                ".db 0x05\n",
            );
        }

        static mut G_BALL: Ball;

        pub fn main() -> u16 {
            G_BALL.x = 10u8;
            G_BALL.y = 20u8;
            G_BALL.vx = 3u8;
            // Direct call: x = 10 + 3*2 + 5 = 21 (0x15)
            let r1: u8 = step_ball(&mut G_BALL, 2u8);
            // Indirect call via typed fn ptr (#169): x = 21 + 3*3 + 5 = 35 (0x23)
            let fp: StepFn = step_ball;
            let r2: u8 = fp(&mut G_BALL, 3u8);
            ((r1 as u16) << 8u16) | (r2 as u16)
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front compile #177 Phase B");
    let out = compile_z80(&prog).expect("z80 compile #177 Phase B");
    assert!(
        out.stack_analysis.max_stack_bytes.is_some(),
        "#[naked] with #[stack(4)] must keep stack depth bounded, unknowns={:?}",
        out.stack_analysis.unknowns
    );
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.sp = 0xBFFF;
    cpu.write8(0xFFFF, 0x76);
    cpu.push16(0xFFFF);
    cpu.pc = out.code_origin;
    cpu.halted = false;
    while !cpu.halted {
        assert!(cpu.steps < 50_000, "Z80 timeout on #177 Phase B:\n{}", out.asm_listing);
        cpu.step(&mut hal);
    }
    assert_eq!(cpu.hl(), 0x1523, "Z80 mismatch on #177 Phase B:\n{}", out.asm_listing);
}

#[test]
fn z80_e2e_issue177_phase_c_naked_state_method_direct_dispatch() {
    let src = r#"
        struct Ball {
            x: u8,
            vx: u8,
        }

        #[smc]
        machine Game {
            state Stage1;
            state Stage2;
            transitions {
                Stage1 -> Stage2;
            }
            on Stage1 {
                #[naked]
                #[stack(2)]
                #[wcet(60T)]
                fn step_ball_fast(b: &mut Ball in HL) -> u8 in A clobbers(A, C, H, L, F) {
                    asm!(
                        "ld c, (hl)\n",
                        "inc hl\n",
                        "ld a, (hl)\n",
                        "add a, c\n",
                        "dec hl\n",
                        "ld (hl), a\n",
                        "ret\n",
                    );
                }
            }
            on Stage2 {
                #[naked]
                #[stack(2)]
                #[wcet(60T)]
                fn step_ball_fast(b: &mut Ball in HL) -> u8 in A clobbers(A, C, H, L, F) {
                    asm!(
                        "ld c, (hl)\n",
                        "inc hl\n",
                        "ld a, (hl)\n",
                        "add a, a\n",
                        "add a, c\n",
                        "dec hl\n",
                        "ld (hl), a\n",
                        "ret\n",
                    );
                }
            }
        }

        static mut G_GAME: Game;
        static mut G_BALL: Ball;

        pub fn main() -> u16 {
            G_GAME = Game::new();
            G_BALL.x = 10u8;
            G_BALL.vx = 4u8;
            // Stage1: x = 10 + 4 = 14 (0x0E)
            let r1: u8 = G_GAME.step_ball_fast(&mut G_BALL);
            G_GAME.goto(Stage2);
            // Stage2: x = 14 + 2*4 = 22 (0x16)
            let r2: u8 = G_GAME.step_ball_fast(&mut G_BALL);
            ((r1 as u16) << 8u16) | (r2 as u16)
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front compile #177 Phase C");
    let out = compile_z80(&prog).expect("z80 compile #177 Phase C");
    assert!(
        out.asm_listing.contains("Game_disp_step_ball_fast:\n    jp Game__Stage1__step_ball_fast"),
        "SMC dispatch vector must jump directly to #[naked] state impl:\n{}",
        out.asm_listing
    );
    assert!(
        out.stack_analysis.max_stack_bytes.is_some(),
        "#[naked] state method with #[stack(2)] must remain stack-bounded, unknowns={:?}",
        out.stack_analysis.unknowns
    );
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.sp = 0xBFFF;
    cpu.write8(0xFFFF, 0x76);
    cpu.push16(0xFFFF);
    cpu.pc = out.code_origin;
    cpu.halted = false;
    while !cpu.halted {
        assert!(cpu.steps < 50_000, "Z80 timeout on #177 Phase C:\n{}", out.asm_listing);
        cpu.step(&mut hal);
    }
    assert_eq!(cpu.hl(), 0x0E16, "Z80 mismatch on #177 Phase C:\n{}", out.asm_listing);
}

#[test]
fn z80_e2e_issue179_overlay_pub_fn_called_only_from_linked_asm() {
    let ext_src = r#"
        .area _CODE
        .globl _a_step
_a_step::
        ld a, #1
        jp _a_on_hit
"#;
    for extra_attr in ["", "#[export_name(\"_a_on_hit\")]"] {
        let src = format!(
            r#"
            target t : z80 {{
                space MainRam @ 0x0100..0xBFFF;
                stack MainStack @ 0xBF80..0xBFFF;
                on_swap(ops: &const [LoadOp]) => swap(ops);
            }}
            fn swap(ops: &const [LoadOp]) {{ let _n: u16 = ops.len(); }}
            static mut HITS: u8 = 0u8;
            #[no_callback]
            extern "asm" {{
                #[overlay(M::A)]
                fn _a_step() clobbers(A, B, C, D, E, H, L, F);
            }}
            #[overlay(M::A)]
            fn a_helper() {{ HITS = HITS +% 1u8; }}
            #[overlay(M::A)]
            {extra_attr}
            pub fn a_on_hit(k: u8) {{
                HITS = HITS +% k;
                a_helper();
            }}
            machine M {{
                #[swap_boundary]
                state A;
                #[swap_boundary]
                state B;
                transitions {{ A -> B; B -> A; }}
                on A {{ fn step(&mut self) {{ _a_step(); }} }}
                on B {{ fn step(&mut self) {{}} }}
                initial A;
            }}
            static mut G_M: M = M::new();
            pub fn main() {{
                loop {{ G_M.step(); }}
            }}
        "#
        );
        let mut prog = aun_front::compile_str(0, &src).expect("front compile #179");
        let ext_syms: std::collections::HashSet<String> = ext_src
            .split(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
            .filter(|s| !s.is_empty() && !s.as_bytes()[0].is_ascii_digit())
            .map(str::to_string)
            .collect();
        let elim = aun_ir::opt::eliminate_dead_whole_program_bin(&mut prog, &ext_syms, None);
        assert!(
            !elim.iter().any(|e| e.name == "a_on_hit"),
            "issue #179 ({extra_attr}): a_on_hit must not be eliminated by DCE: {elim:?}"
        );
        let ext = aun_z80::ExternalAsm {
            name: "a.s".to_string(),
            source: ext_src.to_string(),
            owner_state: Some("M::A".to_string()),
            is_startup: false,
        };
        let out = aun_z80::compile_z80_with_external_asms(&prog, &[ext], CompileOptions::release())
            .unwrap_or_else(|e| panic!("issue #179 ({extra_attr}) compile failed: {e}"));
        assert!(
            !out.symbols.contains_key("a_on_hit"),
            "issue #179 ({extra_attr}): #[overlay(M::A)] a_on_hit must be placed in M::A overlay, not Resident"
        );
    }
}

#[test]
fn z80_e2e_issue180_multi_space_spilled_fn_calls_primary_overlay_asm() {
    // Primary space `MainRam` is tightly sized so `enter_stage_asm` (which calls
    // `[overlay_asm]` symbol `_stage5a_phys_enter` residing in primary `MainRam`)
    // spills into secondary space `HighMainRam`.
    let src = r#"
        target t : z80 {
            space MainRam @ 0x0100..0x0228;
            space HighMainRam @ 0xD000..0xDFFF;
            stack MainStack @ 0xBF80..0xBFFF;
            on_swap(ops: &const [LoadOp]) => swap(ops);
        }
        fn swap(ops: &const [LoadOp]) { let _n: u16 = ops.len(); }

        static mut ACC: u8 = 0u8;

        #[no_callback]
        extern "asm" {
            #[overlay(Game::Stage5A)]
            fn _stage5a_phys_enter() clobbers(A, H, L);
        }

        #[overlay(Game::Stage5A)]
        #[inline(never)]
        fn big_stage5a_helper(x: u8) -> u8 {
            _stage5a_phys_enter();
            let mut a: u8 = x +% 1u8;
            a = a +% 2u8;
            a = a +% 3u8;
            a = a +% 4u8;
            a = a +% 5u8;
            a = a +% 6u8;
            a = a +% 7u8;
            a = a +% 8u8;
            ACC = ACC +% a;
            a
        }

        machine Game {
            #[swap_boundary(MainRam, HighMainRam)]
            state Stage5A;
            #[swap_boundary(MainRam, HighMainRam)]
            state Stage5B;
            transitions { Stage5A -> Stage5B; Stage5B -> Stage5A; }
            on Stage5A {
                fn enter_stage_asm(&mut self) {
                    _stage5a_phys_enter();
                    let _r: u8 = big_stage5a_helper(1u8);
                }
            }
            on Stage5B {
                fn enter_stage_asm(&mut self) {}
            }
            initial Stage5A;
        }

        static mut G_GAME: Game = Game::new();

        pub fn main() {
            loop { G_GAME.enter_stage_asm(); }
        }
    "#;
    // Pad the `[overlay_asm]` in `MainRam` so `MainRam` cannot hold both the `.s`
    // and `big_stage5a_helper`, forcing `big_stage5a_helper` (which calls `_stage5a_phys_enter`)
    // to spill into `HighMainRam`.
    let mut ext_src = String::from(
        "        .area _CODE\n        .globl _stage5a_phys_enter\n_stage5a_phys_enter::\n",
    );
    for _ in 0..240 {
        ext_src.push_str("        nop\n");
    }
    ext_src.push_str("        ret\n");

    let prog = aun_front::compile_str(0, src).expect("front compile #180");
    let ext = aun_z80::ExternalAsm {
        name: "stage5a_phys.s".to_string(),
        source: ext_src,
        owner_state: Some("Game::Stage5A".to_string()),
        is_startup: false,
    };
    let out = aun_z80::compile_z80_with_external_asms(
        &prog,
        &[ext],
        CompileOptions {
            ram_base: 0xC000,
            ..CompileOptions::release()
        },
    )
    .expect("issue #180: multi-space spilled fn calling primary [overlay_asm] must link cleanly");
    assert!(
        out.overlays
            .iter()
            .any(|ov| ov.space_name == "HighMainRam" && !ov.bin.is_empty()),
        "expected Stage5A to spill at least one fn into HighMainRam"
    );
}

#[test]
fn z80_e2e_issue182_release_strips_dead_param_range_check() {
    let src = r#"
        static mut ARR: [u8; 3] = [0u8, 0u8, 0u8];
        pub fn hit(tidx: u8, bi: u8 in 0..=2) {
            if bi < 3u8 {
                ARR[bi] = tidx;
            }
        }
        pub fn noop(_tidx: u8, _bi: u8 in 0..=2) {}
        pub fn main() -> u8 {
            hit(0x42u8, 1u8);
            noop(0u8, 2u8);
            ARR[1]
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front compile #182");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("z80 release compile #182");

    // Extract asm bodies of `hit` and `noop`.
    let extract_fn = |name: &str| -> String {
        let mut body = Vec::new();
        let mut in_fn = false;
        for line in out.asm_listing.lines() {
            if line == format!("{name}:") {
                in_fn = true;
                continue;
            }
            if in_fn {
                if !line.is_empty()
                    && !line.starts_with(' ')
                    && !line.starts_with(&format!("{name}_"))
                    && line.ends_with(':')
                {
                    break;
                }
                body.push(line);
            }
        }
        body.join("\n")
    };

    let hit_asm = extract_fn("hit");
    assert!(
        !hit_asm.contains("cp 0x03") && !hit_asm.contains("cp 3"),
        "issue #182: release build should not emit dead `cp 0x03` range check in `hit`:\n{hit_asm}"
    );
    let noop_asm = extract_fn("noop");
    let noop_insts: Vec<&str> = noop_asm
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .collect();
    assert_eq!(
        noop_insts,
        vec!["ret"],
        "issue #182: empty fn with ranged param should compile to just `ret` in release:\n{noop_asm}"
    );

    // Runtime verification.
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    let main_addr = *out.symbols.get("main").expect("main symbol");
    cpu.pc = main_addr;
    cpu.sp = 0xBFFF;
    cpu.write8(0xFFFF, 0x76); // HALT return
    cpu.push16(0xFFFF);
    cpu.halted = false;
    while !cpu.halted {
        assert!(cpu.steps < 10_000, "Z80 timeout on #182");
        cpu.step(&mut hal);
    }
    assert_eq!(cpu.a, 0x42, "hit(0x42, 1) must write ARR[1]");
}

#[test]
fn z80_e2e_issue178_saturating_cast_matches_if_chain_size() {
    let src = r#"
        struct Ball {
            vx: i16,
            vy: i16,
        }
        static mut N: u8 = 0u8;
        static mut T: u16 = 0u16;
        static mut V: i16 = 0i16;
        static mut B: Ball = Ball { vx: 0i16, vy: 0i16 };

        pub fn s_if() -> u8 {
            let s: u8 = N;
            if s >= 6u8 { 5u8 } else if s > 0u8 { s } else { 1u8 }
        }
        pub fn s_as() -> u8 in 1..=5 {
            N as| u8 in 1..=5
        }

        pub fn p_if() -> u8 {
            let r: u16 = T / 60u16;
            if r >= 100u16 { 100u8 } else { r as u8 }
        }
        pub fn p_as() -> u8 {
            let r: u16 = T / 60u16;
            let p: u8 in 0..=100 = r as| u8 in 0..=100;
            p
        }

        pub fn v_if() {
            if V > 310i16 { V = 310i16; }
        }
        pub fn v_as() {
            V = V as| i16 in -32768..=310;
        }

        pub fn b_if(b: &mut Ball) {
            if b.vy > 310i16 { b.vy = 310i16; }
        }
        pub fn b_as(b: &mut Ball) {
            b.vy = b.vy as| i16 in -32768..=310;
        }

        pub fn main() -> u8 {
            // Exercise all functions so none are DCE'd.
            N = 0u8;
            if s_as() != s_if() || s_as() != 1u8 { return 1u8; }
            N = 3u8;
            if s_as() != s_if() || s_as() != 3u8 { return 2u8; }
            N = 9u8;
            if s_as() != s_if() || s_as() != 5u8 { return 3u8; }

            T = 5940u16; // 99
            if p_as() != p_if() || p_as() != 99u8 { return 4u8; }
            T = 6000u16; // 100
            if p_as() != p_if() || p_as() != 100u8 { return 5u8; }
            T = 9000u16; // 150 -> 100
            if p_as() != p_if() || p_as() != 100u8 { return 6u8; }

            V = 309i16; v_as();
            if V != 309i16 { return 7u8; }
            V = 311i16; v_as();
            if V != 310i16 { return 8u8; }
            V = -1000i16; v_if();
            if V != -1000i16 { return 9u8; }

            B.vy = 309i16; b_as(&mut B);
            if B.vy != 309i16 { return 10u8; }
            B.vy = 500i16; b_as(&mut B);
            if B.vy != 310i16 { return 11u8; }
            B.vy = 500i16; b_if(&mut B);
            if B.vy != 310i16 { return 12u8; }

            0u8
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front compile #178");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("z80 release compile #178");

    let code_end = out.code_origin as usize + out.resident_bin.len();
    let mut fn_starts: Vec<(usize, String)> = out
        .symbols
        .iter()
        .filter(|(k, v)| {
            let a = **v as usize;
            a >= out.code_origin as usize
                && a < code_end
                && !k.contains("_bb")
                && !k.contains("_cmp_")
                && !k.contains("_tail")
        })
        .map(|(k, v)| (*v as usize, k.clone()))
        .collect();
    fn_starts.sort_by_key(|(addr, _)| *addr);
    let fn_size = |name: &str| -> usize {
        let idx = fn_starts
            .iter()
            .position(|(_, k)| k == name)
            .unwrap_or_else(|| panic!("missing symbol {name}"));
        let start = fn_starts[idx].0;
        let end = fn_starts
            .iter()
            .skip(idx + 1)
            .find(|(a, _)| *a > start)
            .map(|(a, _)| *a)
            .unwrap_or(code_end);
        end - start
    };
    let s_if_sz = fn_size("s_if");
    let s_as_sz = fn_size("s_as");
    let p_if_sz = fn_size("p_if");
    let p_as_sz = fn_size("p_as");
    let v_if_sz = fn_size("v_if");
    let v_as_sz = fn_size("v_as");
    let b_if_sz = fn_size("b_if");
    let b_as_sz = fn_size("b_as");

    assert!(
        s_as_sz <= s_if_sz,
        "issue #178 (1): s_as ({s_as_sz} B) should be <= s_if ({s_if_sz} B):\n{}",
        out.asm_listing
    );
    assert!(
        p_as_sz <= p_if_sz,
        "issue #178 (2): p_as ({p_as_sz} B) should be <= p_if ({p_if_sz} B):\n{}",
        out.asm_listing
    );
    assert!(
        v_as_sz <= v_if_sz,
        "issue #178 (3a): v_as ({v_as_sz} B) should be <= v_if ({v_if_sz} B):\n{}",
        out.asm_listing
    );
    assert!(
        b_as_sz <= b_if_sz,
        "issue #178 (3b): b_as ({b_as_sz} B) should be <= b_if ({b_if_sz} B):\n{}",
        out.asm_listing
    );

    // Runtime verification on Z80.
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.pc = out.code_origin;
    cpu.sp = 0xBFFF;
    cpu.write8(0xFFFF, 0x76);
    cpu.push16(0xFFFF);
    cpu.halted = false;
    while !cpu.halted {
        assert!(cpu.steps < 50_000, "Z80 timeout on #178");
        cpu.step(&mut hal);
    }
    assert_eq!(cpu.a, 0, "issue #178 runtime check failed at step {}", cpu.a);
}

#[test]
fn z80_e2e_granular_assert_and_range_checks_in_release() {
    let src = r#"
        pub fn check_user(x: u8) -> u8 {
            assert!(x < 10u8);
            x
        }
        pub fn check_ranged(x: u8 in 0..=2) -> u8 {
            x
        }
        pub fn main() -> u8 {
            check_user(1u8) + check_ranged(2u8)
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front compile granular checks");

    let extract_fn = |asm: &str, name: &str| -> String {
        let mut body = Vec::new();
        let mut in_fn = false;
        for line in asm.lines() {
            if line == format!("{name}:") {
                in_fn = true;
                continue;
            }
            if in_fn {
                if !line.is_empty()
                    && !line.starts_with(' ')
                    && !line.starts_with(&format!("{name}_"))
                    && line.ends_with(':')
                {
                    break;
                }
                body.push(line);
            }
        }
        body.join("\n")
    };

    // 1. --release default: both stripped.
    let out_none = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("release default");
    assert!(!extract_fn(&out_none.asm_listing, "check_user").contains("__aun_panic"));
    assert!(!extract_fn(&out_none.asm_listing, "check_ranged").contains("__aun_panic"));

    // 2. --release + check_asserts only: user assert kept, range check stripped.
    let out_assert = aun_z80::compile_z80_with_options(
        &prog,
        &[],
        CompileOptions {
            check_asserts: true,
            ..CompileOptions::release()
        },
    )
    .expect("release + check_asserts");
    assert!(extract_fn(&out_assert.asm_listing, "check_user").contains("__aun_panic"));
    assert!(!extract_fn(&out_assert.asm_listing, "check_ranged").contains("__aun_panic"));

    // 3. --release + check_range only: range check kept, user assert stripped.
    let out_range = aun_z80::compile_z80_with_options(
        &prog,
        &[],
        CompileOptions {
            check_range: true,
            ..CompileOptions::release()
        },
    )
    .expect("release + check_range");
    assert!(!extract_fn(&out_range.asm_listing, "check_user").contains("__aun_panic"));
    assert!(extract_fn(&out_range.asm_listing, "check_ranged").contains("__aun_panic"));

    // 4. --release + both: both kept.
    let out_both = aun_z80::compile_z80_with_options(
        &prog,
        &[],
        CompileOptions {
            check_asserts: true,
            check_range: true,
            ..CompileOptions::release()
        },
    )
    .expect("release + check_asserts + check_range");
    assert!(extract_fn(&out_both.asm_listing, "check_user").contains("__aun_panic"));
    assert!(extract_fn(&out_both.asm_listing, "check_ranged").contains("__aun_panic"));
}

#[test]
fn z80_e2e_issue179_probe_blob_emits_overlay_pub_fn_aliases() {
    // Regression for reopened #179: when a machine has a multi-space sibling state
    // (`#[swap_boundary(MainRam, HighMainRam)]`), `probe_blob` assembles overlay blobs
    // during multi-space spill sizing and must inject `ovl_fn_aliases` (`_name` and
    // `#[export_name]`) before assembling `[overlay_asm]`.
    let src = r#"
        target t : z80 {
            space MainRam     @ 0x0100..0x0600;
            space HighMainRam @ 0xD800..0xDFFF;
            stack MainStack   @ 0xBF80..0xBFFF;
            on_swap(ops: &const [LoadOp]) => swap(ops);
        }
        fn swap(ops: &const [LoadOp]) { let _n: u16 = ops.len(); }
        static mut HITS: u8 = 0u8;

        #[no_callback]
        extern "asm" {
            #[overlay(Game::Play::Stage1)]
            fn _s1_step() clobbers(A, B, C, D, E, H, L, F);
        }

        #[overlay(Game::Play::Stage1)]
        pub fn stage1_asm_on_target_hit(v: u8) {
            HITS = HITS +% v;
        }

        #[overlay(Game::Play::Stage1)]
        #[export_name("_stage1_exp_hit")]
        pub fn stage1_exp_hit_impl(v: u8) {
            HITS = HITS +% v;
        }

        machine Game {
            state Boot;
            state Play {
                #[swap_boundary]
                state Stage1;
                #[swap_boundary(MainRam, HighMainRam)]
                state Stage5A;
            }
            transitions {
                Boot -> Play::Stage1;
                Boot -> Play::Stage5A;
                Play::Stage1 -> Play::Stage5A;
            }
            on Boot {
                fn go(&mut self) { goto Play::Stage1; }
                fn go5a(&mut self) { goto Play::Stage5A; }
                fn tick(&mut self) {}
            }
            on Play::Stage1 {
                fn go(&mut self) {}
                fn go5a(&mut self) { goto Play::Stage5A; }
                fn tick(&mut self) { unsafe { _s1_step(); } }
            }
            on Play::Stage5A {
                fn go(&mut self) {}
                fn go5a(&mut self) {}
                fn tick(&mut self) { HITS = HITS +% 1u8; }
            }
        }

        static mut G: Game = Game::Boot;
        pub fn main() -> u8 {
            G.go();
            G.tick();
            G.go5a();
            G.tick();
            HITS
        }
    "#;
    let ext = aun_z80::ExternalAsm {
        name: "stage1_phys.s".to_string(),
        source: r#"
            .area _CODE
            .globl _s1_step
        _s1_step::
            ld a, #3
            call _stage1_asm_on_target_hit
            ld a, #4
            jp _stage1_exp_hit
        "#
        .to_string(),
        owner_state: Some("Game::Play::Stage1".to_string()),
        is_startup: false,
    };
    let prog = aun_front::compile_str(0, src).expect("front compile #179 probe_blob");
    let out = aun_z80::compile_z80_with_external_asms(
        &prog,
        &[ext],
        CompileOptions {
            ram_base: 0xC000,
            ..CompileOptions::release()
        },
    )
    .expect("reopened #179: probe_blob must emit overlay pub fn and #[export_name] aliases");
    assert!(
        out.overlays.iter().any(|ov| ov.state_name == "Play::Stage1"),
        "expected Play::Stage1 overlay"
    );
}

#[test]
fn z80_e2e_issue187_const_table_reads_load_immediately_without_addr_spill() {
    let src = r#"
        const SX: [u8; 9] = [10u8, 20u8, 30u8, 40u8, 50u8, 60u8, 70u8, 80u8, 90u8];
        const SY: [u8; 9] = [11u8, 21u8, 31u8, 41u8, 51u8, 61u8, 71u8, 81u8, 91u8];
        const TX: [u8; 9] = [12u8, 22u8, 32u8, 42u8, 52u8, 62u8, 72u8, 82u8, 92u8];

        static mut OUT: u8 = 0u8;

        #[inline(never)]
        fn aim(sx: u8, tx: u8, lim: i8) -> i8 {
            (((tx as i16) -% (sx as i16)) >> 5i16) as i8 +% lim
        }
        #[inline(never)]
        fn spawn(kind: u8, sx: u8, sy: u8, vx: i8, vy: i8, tmr: u8) {
            OUT = kind +% sx +% sy +% (vx as u8) +% (vy as u8) +% tmr;
        }

        pub fn spawn_sword(p_idx: u8, lock_f: u8) {
            let pi: u16 = p_idx as u16;
            let sx: u8 = SX[pi];
            let sy: u8 = SY[pi];
            spawn(2u8, sx, sy, aim(sx, TX[pi], 3i8), 3i8, lock_f);
        }

        pub fn main() -> u8 {
            spawn_sword(3u8, 7u8);
            OUT
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front compile #187");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("z80 release compile #187");

    // Extract spawn_sword body and verify no 16-bit address spill (`ld (__aun_ram + ...), hl`).
    let mut body = Vec::new();
    let mut in_fn = false;
    for line in out.asm_listing.lines() {
        if line == "spawn_sword:" {
            in_fn = true;
            continue;
        }
        if in_fn {
            if !line.is_empty()
                && !line.starts_with(' ')
                && !line.starts_with("spawn_sword_")
                && line.ends_with(':')
            {
                break;
            }
            body.push(line);
        }
    }
    let fn_asm = body.join("\n");
    let hl_spills = fn_asm
        .lines()
        .filter(|l| l.contains("ld (__aun_ram +") && l.ends_with(", hl"))
        .count();
    assert_eq!(
        hl_spills, 0,
        "issue #187: spawn_sword should not spill 16-bit index/element addresses to RAM:\n{fn_asm}"
    );

    // Runtime verification.
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.pc = out.code_origin;
    cpu.sp = 0xBFFF;
    cpu.write8(0xFFFF, 0x76);
    cpu.push16(0xFFFF);
    cpu.halted = false;
    while !cpu.halted {
        assert!(cpu.steps < 50_000, "Z80 timeout on #187");
        cpu.step(&mut hal);
    }
    // SX[3]=40, SY[3]=41, TX[3]=42 -> aim(40,42,3) = ((42-40)>>5)+3 = 3 -> OUT = 2+40+41+3+3+7 = 96
    assert_eq!(cpu.a, 96, "issue #187 runtime mismatch");
}

#[test]
fn z80_e2e_issue186_loop_struct_ref_across_calls_uses_ix() {
    let src = r#"
        pub struct Ball {
            active: bool,
            x: i16,
            y: i16,
            vx: i16,
            vy: i16,
            x_px: u8,
            y_px: u16,
            in_shooter: bool,
            magnet_held: u8,
        }
        static mut BALLS: [Ball; 3] = [
            Ball { active: true, x: 0i16, y: 0i16, vx: 1i16, vy: 2i16, x_px: 50u8, y_px: 80u16, in_shooter: false, magnet_held: 0u8 },
            Ball { active: false, x: 0i16, y: 0i16, vx: 3i16, vy: 4i16, x_px: 50u8, y_px: 80u16, in_shooter: false, magnet_held: 0u8 },
            Ball { active: true, x: 0i16, y: 0i16, vx: 5i16, vy: 6i16, x_px: 55u8, y_px: 84u16, in_shooter: false, magnet_held: 0u8 },
        ];

        #[inline(never)]
        fn dist(a: u8, b: u8) -> u8 {
            if a > b { a -% b } else { b -% a }
        }

        pub fn swat(hx: u8, hsy: u8, nvx: i16, nvy: i16) -> bool {
            let mut hit: bool = false;
            for bi in 0u8..3u8 {
                let b: &mut Ball = &mut BALLS[bi];
                if b.active && !b.in_shooter && b.magnet_held == 0u8 {
                    if dist(b.x_px, hx) < 12u8 && dist((b.y_px >> 1u16) as u8, hsy) < 10u8 {
                        b.vx = nvx;
                        b.vy = nvy;
                        hit = true;
                    }
                }
            }
            hit
        }

        pub fn main() -> u8 {
            let ok: bool = swat(52u8, 41u8, 123i16, -45i16);
            if !ok { return 1u8; }
            if BALLS[0].vx != 123i16 || BALLS[0].vy != -45i16 { return 2u8; }
            if BALLS[1].vx != 3i16 || BALLS[1].vy != 4i16 { return 3u8; }
            if BALLS[2].vx != 123i16 || BALLS[2].vy != -45i16 { return 4u8; }
            0u8
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front compile #186");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("z80 release compile #186");

    let mut body = Vec::new();
    let mut in_fn = false;
    for line in out.asm_listing.lines() {
        if line == "swat:" {
            in_fn = true;
            continue;
        }
        if in_fn {
            if !line.is_empty()
                && !line.starts_with(' ')
                && !line.starts_with("swat_")
                && line.ends_with(':')
            {
                break;
            }
            body.push(line);
        }
    }
    let fn_asm = body.join("\n");
    assert!(
        fn_asm.contains("(ix +") && fn_asm.contains("add ix, de"),
        "issue #186: swat must promote loop &mut Ball to IX with (ix + d) field accesses and `add ix, de`:\n{fn_asm}"
    );

    // Runtime verification.
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.pc = out.code_origin;
    cpu.sp = 0xBFFF;
    cpu.write8(0xFFFF, 0x76);
    cpu.push16(0xFFFF);
    cpu.halted = false;
    while !cpu.halted {
        assert!(cpu.steps < 50_000, "Z80 timeout on #186");
        cpu.step(&mut hal);
    }
    assert_eq!(cpu.a, 0, "issue #186 runtime failed at step {}", cpu.a);
}

#[test]
fn z80_e2e_issue185_soa_struct_arrays_share_single_ix_base() {
    let src = r#"
        pub struct Proj {
            kind: [u8; 6],
            st: [u8; 6],
            tmr: [u8; 6],
            sx: [u8; 6],
            sy: [u8; 6],
            vx: [i8; 6],
            vy: [i8; 6],
        }
        static mut P: Proj = Proj {
            kind: [1u8, 0u8, 1u8, 1u8, 0u8, 0u8],
            st: [1u8, 0u8, 0u8, 1u8, 0u8, 0u8],
            tmr: [10u8, 0u8, 20u8, 30u8, 0u8, 0u8],
            sx: [50u8, 0u8, 15u8, 80u8, 0u8, 0u8],
            sy: [95u8, 0u8, 40u8, 98u8, 0u8, 0u8],
            vx: [3i8, 0i8, 2i8, -2i8, 0i8, 0i8],
            vy: [2i8, 0i8, 1i8, 5i8, 0i8, 0i8],
        };
        static mut HIT_MASK: u8 = 0u8;

        #[inline(never)]
        fn hit(pi: u8) {
            HIT_MASK = HIT_MASK | (1u8 << pi);
        }

        #[inline(never)]
        pub fn step() {
            for pi in 0u8..6u8 {
                let kind: u8 = P.kind[pi];
                if kind == 0u8 { continue; }
                let mut sx: u8 = P.sx[pi];
                let mut sy: u8 = P.sy[pi];
                let vx: i8 = P.vx[pi];
                let vy: i8 = P.vy[pi];
                if P.st[pi] == 1u8 { P.tmr[pi] = P.tmr[pi] +% 1u8; }
                sx = sx +% (vx as u8);
                sy = sy +% (vy as u8);
                if (sx -% 20u8) > 228u8 { P.kind[pi] = 0u8; continue; }
                P.sx[pi] = sx;
                P.sy[pi] = sy;
                if sy > 100u8 { hit(pi); }
            }
        }

        pub fn main() -> u8 {
            step();
            // slot 0: kind=1, st=1 -> tmr=11, sx=53, sy=97 (<=100, no hit)
            if P.tmr[0] != 11u8 { return 1u8; }
            if P.sx[0] != 53u8 { return 2u8; }
            if P.sy[0] != 97u8 { return 3u8; }
            // slot 2: kind=1, st=0 -> tmr=20, sx=17 -> (17 -% 20) = 253 > 228 -> kind=0, sx unchanged
            if P.kind[2] != 0u8 { return 4u8; }
            if P.sx[2] != 15u8 { return 5u8; }
            // slot 3: kind=1, st=1 -> tmr=31, sx=78, sy=103 (>100 -> hit(3))
            if P.tmr[3] != 31u8 { return 6u8; }
            if P.sx[3] != 78u8 { return 7u8; }
            if P.sy[3] != 103u8 { return 8u8; }
            if HIT_MASK != 8u8 { return 9u8; }
            0u8
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front #185");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("z80 release compile #185");

    let mut body = Vec::new();
    let mut in_fn = false;
    for line in out.asm_listing.lines() {
        if line == "step:" {
            in_fn = true;
            continue;
        }
        if in_fn {
            if !line.is_empty()
                && !line.starts_with(' ')
                && !line.starts_with("step_")
                && line.ends_with(':')
            {
                break;
            }
            body.push(line);
        }
    }
    let fn_asm = body.join("\n");
    assert!(
        fn_asm.contains("(ix + 0)")
            && fn_asm.contains("(ix + 6)")
            && fn_asm.contains("(ix + 12)")
            && fn_asm.contains("(ix + 18)")
            && fn_asm.contains("(ix + 24)")
            && fn_asm.contains("(ix + 30)")
            && fn_asm.contains("(ix + 36)")
            && fn_asm.contains("inc ix"),
        "issue #185: step must share a single IX base pointer with displacements and `inc ix`:\n{fn_asm}"
    );
    assert!(
        !fn_asm.contains("add hl, de"),
        "issue #185: step must not recompute array element addresses with `add hl, de`:\n{fn_asm}"
    );

    // Runtime verification.
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.pc = out.code_origin;
    cpu.sp = 0xBFFF;
    cpu.write8(0xFFFF, 0x76);
    cpu.push16(0xFFFF);
    cpu.halted = false;
    while !cpu.halted {
        assert!(cpu.steps < 50_000, "Z80 timeout on #185");
        cpu.step(&mut hal);
    }
    assert_eq!(cpu.a, 0, "issue #185 runtime failed at step {}", cpu.a);
}

#[test]
fn z80_e2e_issue183_smc_singleton_methods_drop_self_and_use_reg_args() {
    let src = r#"
        static mut HITS: u8 = 0u8;

        #[smc]
        machine M {
            acc: u8,
            state A;
            state B;
            transitions { A -> B; B -> A; }
            on A {
                fn nudge(&mut self, dir: u8) { HITS = HITS +% dir; }
                fn tick(&mut self) { HITS = HITS +% 1u8; }
                fn add2(&mut self, x: u8, y: u8) {
                    self.acc = self.acc +% x +% y;
                }
                fn flip(&mut self) { goto B; }
            }
            on B {
                fn nudge(&mut self, dir: u8) { HITS = HITS -% dir; }
                fn tick(&mut self) {}
                fn add2(&mut self, x: u8, y: u8) {
                    self.acc = self.acc -% x +% y;
                }
                fn flip(&mut self) { goto A; }
            }
            initial A;
        }

        static mut G_M: M = M::new();

        #[inline(never)]
        pub fn asm_nudge(dir: u8) { G_M.nudge(dir); }
        #[inline(never)]
        pub fn asm_tick() { G_M.tick(); }
        #[inline(never)]
        pub fn asm_add2(x: u8, y: u8) { G_M.add2(x, y); }

        pub fn main() -> u8 {
            asm_tick();           // A: HITS = 1
            asm_nudge(10u8);      // A: HITS = 11
            asm_add2(4u8, 7u8);   // A: acc = 11
            G_M.flip();           // A -> B
            asm_tick();           // B: HITS = 11
            asm_nudge(3u8);       // B: HITS = 8
            asm_add2(2u8, 5u8);   // B: acc = 11 - 2 + 5 = 14
            if HITS != 8u8 { return 1u8; }
            if G_M.acc != 14u8 { return 2u8; }
            0u8
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front #183");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("z80 release compile #183");

    let extract_fn = |name: &str| -> String {
        let mut body = Vec::new();
        let mut in_fn = false;
        let label = format!("{name}:");
        let prefix = format!("{name}_");
        for line in out.asm_listing.lines() {
            if line == label {
                in_fn = true;
                continue;
            }
            if in_fn {
                if !line.is_empty()
                    && !line.starts_with(' ')
                    && !line.starts_with(&prefix)
                    && line.ends_with(':')
                {
                    break;
                }
                if !line.trim().is_empty() {
                    body.push(line.trim());
                }
            }
        }
        body.join("\n")
    };

    let nudge_asm = extract_fn("asm_nudge");
    let tick_asm = extract_fn("asm_tick");
    assert_eq!(
        nudge_asm, "jp M_disp_nudge",
        "issue #183: asm_nudge must tail-call directly without self load or arg spill:\n{nudge_asm}"
    );
    assert_eq!(
        tick_asm, "jp M_disp_tick",
        "issue #183: asm_tick must tail-call directly without self load:\n{tick_asm}"
    );

    // Runtime verification.
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.pc = out.code_origin;
    cpu.sp = 0xBFFF;
    cpu.write8(0xFFFF, 0x76);
    cpu.push16(0xFFFF);
    cpu.halted = false;
    while !cpu.halted {
        assert!(cpu.steps < 50_000, "Z80 timeout on #183");
        cpu.step(&mut hal);
    }
    assert_eq!(cpu.a, 0, "issue #183 runtime failed at step {}", cpu.a);
}

#[test]
fn z80_e2e_issue194_zero_hi_reg_reuse_and_no_spilled_u16_table_iv() {
    let src = r#"
        const LUT_A: [u16; 16] = [
            10u16, 20u16, 30u16, 40u16, 50u16, 60u16, 70u16, 80u16,
            90u16, 100u16, 110u16, 120u16, 130u16, 140u16, 150u16, 160u16,
        ];
        const LUT_B: [u16; 16] = [
            1u16, 2u16, 3u16, 4u16, 5u16, 6u16, 7u16, 8u16,
            9u16, 10u16, 11u16, 12u16, 13u16, 14u16, 15u16, 16u16,
        ];
        const POS_X: [u8; 6] = [10u8, 20u8, 30u8, 40u8, 50u8, 60u8];
        const POS_Y: [u16; 6] = [100u16, 200u16, 300u16, 400u16, 500u16, 600u16];

        pub struct Cap { a: u8, b: u8, c: u8, d: u8, e: u8 }
        static mut CAPS: [Cap; 6] = [
            Cap { a: 1u8, b: 2u8, c: 3u8, d: 4u8, e: 5u8 },
            Cap { a: 2u8, b: 3u8, c: 4u8, d: 5u8, e: 6u8 },
            Cap { a: 3u8, b: 4u8, c: 5u8, d: 6u8, e: 7u8 },
            Cap { a: 4u8, b: 5u8, c: 6u8, d: 7u8, e: 8u8 },
            Cap { a: 5u8, b: 6u8, c: 7u8, d: 8u8, e: 9u8 },
            Cap { a: 6u8, b: 7u8, c: 8u8, d: 9u8, e: 10u8 },
        ];

        #[inline(never)]
        pub fn multi_lut(ang: u8) -> u16 {
            let idx: u16 = (ang & 0x0Fu8) as u16;
            let mut acc: u16 = LUT_A[idx] +% LUT_B[idx];
            if ang != 0u8 {
                acc = acc +% LUT_A[idx] +% LUT_B[idx];
            }
            acc
        }

        #[inline(never)]
        pub fn capsule_sum(ball: &mut Cap) -> u16 {
            let mut acc: u16 = ball.a as u16;
            for i in 0u8..6u8 {
                let x: u8 = POS_X[i];
                let y: u16 = POS_Y[i];
                let c: u8 = CAPS[i].e;
                acc = acc +% (x as u16) +% y +% (c as u16);
            }
            acc
        }

        pub fn main() -> u8 {
            let mut s: u16 = 0u16;
            for k in 0u8..2u8 {
                s = s +% multi_lut(2u8 +% k);
            }
            // multi_lut(2): 2*(30+3)=66; multi_lut(3): 2*(40+4)=88 -> 154
            if s != 154u16 { return 1u8; }
            // capsule_sum(&mut CAPS[0]): 1 + (10+20+30+40+50+60=210) + (100+..+600=2100) + (5+6+7+8+9+10=45) = 2356
            if capsule_sum(&mut CAPS[0]) != 2356u16 { return 2u8; }
            0u8
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front #194");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("z80 release compile #194");

    let extract_fn = |name: &str| -> String {
        let mut body = Vec::new();
        let mut in_fn = false;
        let label = format!("{name}:");
        let prefix = format!("{name}_");
        for line in out.asm_listing.lines() {
            if line == label {
                in_fn = true;
                continue;
            }
            if in_fn {
                if !line.is_empty()
                    && !line.starts_with(' ')
                    && !line.starts_with(&prefix)
                    && line.ends_with(':')
                {
                    break;
                }
                body.push(line);
            }
        }
        body.join("\n")
    };

    let lut_asm = extract_fn("multi_lut");
    assert!(
        lut_asm.contains("ld h, b"),
        "issue #194: multi_lut must hoist `ld b, 0` and reuse `ld h, b` for narrowed LUT indices:\n{lut_asm}"
    );

    let cap_asm = extract_fn("capsule_sum");
    assert!(
        !cap_asm.contains("inc hl\n    inc hl"),
        "issue #194: capsule_sum must not spill POS_Y[i] as a 2-byte stepped pointer IV in RAM:\n{cap_asm}"
    );

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.pc = out.code_origin;
    cpu.sp = 0xBFFF;
    cpu.write8(0xFFFF, 0x76);
    cpu.push16(0xFFFF);
    cpu.halted = false;
    while !cpu.halted {
        assert!(cpu.steps < 50_000, "Z80 timeout on #194");
        cpu.step(&mut hal);
    }
    assert_eq!(cpu.a, 0, "issue #194 runtime failed at step {}", cpu.a);
}

#[test]
fn z80_e2e_issue197_bool_and_chain_head_fuses_branch() {
    let src = r#"
        pub struct St {
            armor_broken: u8,
            core_grace: u8,
            orbs: u8,
            unlocked: bool,
            elle: u8,
            noel: u8,
            last: u8,
        }
        static mut S: St = St {
            armor_broken: 0u8,
            core_grace: 0u8,
            orbs: 0u8,
            unlocked: false,
            elle: 0u8,
            noel: 0u8,
            last: 0u8,
        };

        #[inline(never)]
        fn orbs_alive() -> bool { S.orbs != 0u8 }

        #[inline(never)]
        pub fn sync_unlock() {
            S.unlocked = S.armor_broken != 0u8 && S.core_grace == 0u8 && !orbs_alive();
        }

        #[inline(never)]
        pub fn damage(force: u8, side: u8) -> u8 {
            let both: bool = S.elle == 0u8 && S.noel == 0u8;
            let synchro: bool = force == 0u8 && both && S.last != 0u8 && S.last != side;
            if force > 0u8 { force } else if synchro { 2u8 } else { 1u8 }
        }

        pub fn main() -> u8 {
            // Case 1: armor_broken = 0 -> unlocked = false
            sync_unlock();
            if S.unlocked { return 1u8; }
            // Case 2: armor_broken = 1, core_grace = 0, orbs = 0 -> unlocked = true
            S.armor_broken = 1u8;
            sync_unlock();
            if !S.unlocked { return 2u8; }
            // Case 3: orbs = 2 -> unlocked = false
            S.orbs = 2u8;
            sync_unlock();
            if S.unlocked { return 3u8; }
            // Case 4: damage with force=5 -> 5
            if damage(5u8, 1u8) != 5u8 { return 4u8; }
            // Case 5: damage with force=0, elle=0, noel=0, last=2, side=1 -> synchro=true -> 2
            S.last = 2u8;
            if damage(0u8, 1u8) != 2u8 { return 5u8; }
            // Case 6: damage with side == last -> synchro=false -> 1
            if damage(0u8, 2u8) != 1u8 { return 6u8; }
            0u8
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front #197");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("z80 release compile #197");

    let extract_fn = |name: &str| -> String {
        let mut body = Vec::new();
        let mut in_fn = false;
        let label = format!("{name}:");
        let prefix = format!("{name}_");
        for line in out.asm_listing.lines() {
            if line == label {
                in_fn = true;
                continue;
            }
            if in_fn {
                if !line.is_empty()
                    && !line.starts_with(' ')
                    && !line.starts_with(&prefix)
                    && line.ends_with(':')
                {
                    break;
                }
                body.push(line);
            }
        }
        body.join("\n")
    };

    let sync_asm = extract_fn("sync_unlock");
    assert!(
        !sync_asm.contains("_cmp_"),
        "issue #197: sync_unlock must not materialize 0/1 and re-test in && chain:\n{sync_asm}"
    );
    let dmg_asm = extract_fn("damage");
    assert!(
        !dmg_asm.contains("damage_cmp_0:\n    or a")
            && !dmg_asm.contains("damage_cmp_1:\n    or a")
            && !dmg_asm.contains("damage_cmp_2:\n    or a"),
        "issue #197: damage must not materialize 0/1 and immediately re-test in && chain:\n{dmg_asm}"
    );

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.pc = out.code_origin;
    cpu.sp = 0xBFFF;
    cpu.write8(0xFFFF, 0x76);
    cpu.push16(0xFFFF);
    cpu.halted = false;
    while !cpu.halted {
        assert!(cpu.steps < 50_000, "Z80 timeout on #197");
        cpu.step(&mut hal);
    }
    assert_eq!(cpu.a, 0, "issue #197 runtime failed at step {}", cpu.a);
}

#[test]
fn z80_e2e_issue195_single_static_array_loop_uses_ptr_iv_and_djnz() {
    let src = r#"
        pub struct St { a: u8, cd: [u8; 3], flash: [u8; 5] }
        static mut ST: St = St {
            a: 9u8,
            cd: [0u8, 1u8, 5u8],
            flash: [0u8, 3u8, 0u8, 2u8, 1u8],
        };

        #[inline(never)]
        pub fn tick() {
            for bi in 0u8..3u8 {
                ST.cd[bi] = ST.cd[bi] -| 1u8;
            }
            for i in 0u8..5u8 {
                if ST.flash[i] > 0u8 { ST.flash[i] = ST.flash[i] -% 1u8; }
            }
        }

        pub fn main() -> u8 {
            tick();
            if ST.cd[0] != 0u8 { return 1u8; }
            if ST.cd[1] != 0u8 { return 2u8; }
            if ST.cd[2] != 4u8 { return 3u8; }
            if ST.flash[0] != 0u8 { return 4u8; }
            if ST.flash[1] != 2u8 { return 5u8; }
            if ST.flash[2] != 0u8 { return 6u8; }
            if ST.flash[3] != 1u8 { return 7u8; }
            if ST.flash[4] != 0u8 { return 8u8; }
            0u8
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front #195");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("z80 release compile #195");

    let mut body = Vec::new();
    let mut in_fn = false;
    for line in out.asm_listing.lines() {
        if line == "tick:" {
            in_fn = true;
            continue;
        }
        if in_fn {
            if !line.is_empty()
                && !line.starts_with(' ')
                && !line.starts_with("tick_")
                && line.ends_with(':')
            {
                break;
            }
            body.push(line);
        }
    }
    let fn_asm = body.join("\n");
    assert_eq!(
        fn_asm.matches("djnz ").count(),
        2,
        "issue #195: both single-array constant-trip loops must use djnz:\n{fn_asm}"
    );
    assert!(
        !fn_asm.contains("add hl, de"),
        "issue #195: single-array loops must use a pointer IV instead of recomputing &ARR[i] with add hl, de:\n{fn_asm}"
    );

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.pc = out.code_origin;
    cpu.sp = 0xBFFF;
    cpu.write8(0xFFFF, 0x76);
    cpu.push16(0xFFFF);
    cpu.halted = false;
    while !cpu.halted {
        assert!(cpu.steps < 50_000, "Z80 timeout on #195");
        cpu.step(&mut hal);
    }
    assert_eq!(cpu.a, 0, "issue #195 runtime failed at step {}", cpu.a);
}

#[test]
fn z80_e2e_issue196_non_loop_mixed_size_sibling_arrays_share_ix() {
    let src = r#"
        pub struct Shuriken {
            act: [u8; 4],
            x: [i16; 4],
            y: [i16; 4],
            vx: [i16; 4],
            vy: [i16; 4],
        }
        static mut SH: Shuriken = Shuriken {
            act: [1u8, 0u8, 1u8, 0u8],
            x: [100i16, 0i16, 200i16, 0i16],
            y: [16000i16, 0i16, 17200i16, 0i16],
            vx: [28i16, 0i16, -64i16, 0i16],
            vy: [64i16, 0i16, 128i16, 0i16],
        };
        static mut HIT_CNT: u8 = 0u8;

        #[inline(never)]
        fn shr6(v: i16) -> i16 { v >> 6i16 }
        #[inline(never)]
        fn hit(_px: u8, _py: u16) -> u8 {
            HIT_CNT = HIT_CNT +% 1u8;
            1u8
        }

        #[inline(never)]
        pub fn step_one(si: u8) {
            let act: u8 = SH.act[si];
            if (act & 1u8) == 0u8 { return; }
            let sx: i16 = SH.x[si] + SH.vx[si];
            let sy: i16 = SH.y[si] + SH.vy[si];
            SH.x[si] = sx;
            SH.y[si] = sy;
            let px: u8 = if sx < 0i16 { 0u8 } else { shr6(sx) as u8 };
            let py: u16 = if sy < 0i16 { 0u16 } else { shr6(sy) as u16 };
            if py > 267u16 && hit(px, py) != 0u8 { SH.act[si] = 0u8; }
        }

        pub fn main() -> u8 {
            step_one(1u8); // inactive
            step_one(0u8); // x=128, y=16064 -> py=251 (<=267, no hit)
            step_one(2u8); // x=136, y=17328 -> py=270 (>267, hit -> act[2]=0)
            if SH.x[0] != 128i16 { return 1u8; }
            if SH.y[0] != 16064i16 { return 2u8; }
            if SH.act[0] != 1u8 { return 3u8; }
            if SH.x[2] != 136i16 { return 4u8; }
            if SH.y[2] != 17328i16 { return 5u8; }
            if SH.act[2] != 0u8 { return 6u8; }
            if HIT_CNT != 1u8 { return 7u8; }
            0u8
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front #196");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("z80 release compile #196");

    let mut body = Vec::new();
    let mut in_fn = false;
    for line in out.asm_listing.lines() {
        if line == "step_one:" {
            in_fn = true;
            continue;
        }
        if in_fn {
            if !line.is_empty()
                && !line.starts_with(' ')
                && !line.starts_with("step_one_")
                && line.ends_with(':')
            {
                break;
            }
            body.push(line);
        }
    }
    let fn_asm = body.join("\n");
    assert!(
        fn_asm.contains("(ix + 0)")
            && fn_asm.contains("(ix + 8)")
            && fn_asm.contains("(ix + 16)")
            && fn_asm.contains("(ix + 24)"),
        "issue #196: step_one must coalesce sibling i16 arrays onto one IX base with displacements 0/8/16/24:\n{fn_asm}"
    );
    assert!(
        fn_asm.matches("add hl, hl").count() <= 1,
        "issue #196: step_one must compute si*2 at most once:\n{fn_asm}"
    );

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.pc = out.code_origin;
    cpu.sp = 0xBFFF;
    cpu.write8(0xFFFF, 0x76);
    cpu.push16(0xFFFF);
    cpu.halted = false;
    while !cpu.halted {
        assert!(cpu.steps < 50_000, "Z80 timeout on #196");
        cpu.step(&mut hal);
    }
    assert_eq!(cpu.a, 0, "issue #196 runtime failed at step {}", cpu.a);
}

#[test]
fn z80_e2e_issue198_abs_i16_leaf_preserves_bc_and_uses_hl_directly() {
    let src = r#"
        static mut OUT: [i16; 4] = [0i16, 0i16, 0i16, 0i16];

        #[inline(never)]
        fn abs_i16(v: i16) -> i16 {
            if v < 0i16 { 0i16 -% v } else { v }
        }

        #[inline(never)]
        pub fn dists(ax: i16, ay: i16, n: u8) {
            for i in 0u8..n {
                OUT[i] = abs_i16(ax -% (i as i16)) +% abs_i16(ay);
            }
        }

        pub fn main() -> u8 {
            dists(1i16, -10i16, 4u8);
            // i=0: |1|+|-10|=11, i=1: |0|+10=10, i=2: |-1|+10=11, i=3: |-2|+10=12
            if OUT[0] != 11i16 { return 1u8; }
            if OUT[1] != 10i16 { return 2u8; }
            if OUT[2] != 11i16 { return 3u8; }
            if OUT[3] != 12i16 { return 4u8; }
            0u8
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front #198");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("z80 release compile #198");

    let extract_fn = |name: &str| -> String {
        let mut body = Vec::new();
        let mut in_fn = false;
        let label = format!("{name}:");
        let prefix = format!("{name}_");
        for line in out.asm_listing.lines() {
            if line == label {
                in_fn = true;
                continue;
            }
            if in_fn {
                if !line.is_empty()
                    && !line.starts_with(' ')
                    && !line.starts_with(&prefix)
                    && line.ends_with(':')
                {
                    break;
                }
                body.push(line);
            }
        }
        body.join("\n")
    };

    let abs_asm = extract_fn("abs_i16");
    assert!(
        abs_asm.contains("bit 7, h")
            && abs_asm.contains("ret z")
            && !abs_asm.contains("ld b, h")
            && !abs_asm.contains("ld c, l"),
        "issue #198: abs_i16 must operate directly on HL without copying through BC:\n{abs_asm}"
    );
    let dists_asm = extract_fn("dists");
    assert!(
        !dists_asm.contains("push bc"),
        "issue #198: caller dists must not push/pop BC around abs_i16:\n{dists_asm}"
    );

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.pc = out.code_origin;
    cpu.sp = 0xBFFF;
    cpu.write8(0xFFFF, 0x76);
    cpu.push16(0xFFFF);
    cpu.halted = false;
    while !cpu.halted {
        assert!(cpu.steps < 50_000, "Z80 timeout on #198");
        cpu.step(&mut hal);
    }
    assert_eq!(cpu.a, 0, "issue #198 runtime failed at step {}", cpu.a);
}

#[test]
fn z80_e2e_issue199_narrowing_extern_clobbers_monotonic_and_no_adj_store_reload() {
    let make_src = |clobbers: &str| {
        format!(
            r#"
        struct Cap {{
            fever_active: u8,
        }}
        struct S4State {{
            storm_tmr: u16,
            anim_tick: u8,
            mat_sy: [u8; 4],
            mat_hit: [u8; 4],
            pet_cd: [u8; 4],
            pet_vx: [i8; 4],
            pet_vy: [i8; 4],
            pet_sx: [u8; 4],
            pet_sy: [u8; 4],
        }}
        static mut G_CAP: Cap = Cap {{ fever_active: 0u8 }};
        static mut S4_STATE: S4State = S4State {{
            storm_tmr: 0u16,
            anim_tick: 0u8,
            mat_sy: [0u8; 4],
            mat_hit: [0u8; 4],
            pet_cd: [0u8; 4],
            pet_vx: [0i8; 4],
            pet_vy: [0i8; 4],
            pet_sx: [0u8; 4],
            pet_sy: [0u8; 4],
        }};

        extern "asm" {{
            fn _physics_rand16() -> u16 in de @ 0x4000 clobbers({clobbers});
        }}

        pub fn s4_step_ambient() {{
            let storm: bool = G_CAP.fever_active != 0u8 || S4_STATE.storm_tmr > 0u16;
            let t_base: u8 = if storm {{ S4_STATE.anim_tick << 1u8 }} else {{ S4_STATE.anim_tick }};
            for i in 0u8..4u8 {{
                let st: u8 = t_base +% (i *% 5u8);
                S4_STATE.mat_sy[i] = (((st >> 3u8) *% 5u8) +% (i *% 3u8)) & 15u8;
                if S4_STATE.mat_hit[i] > 0u8 {{ S4_STATE.mat_hit[i] = S4_STATE.mat_hit[i] -% 1u8; }}
                if S4_STATE.pet_cd[i] > 0u8 {{ S4_STATE.pet_cd[i] = S4_STATE.pet_cd[i] -% 1u8; }}
                let sway: i8 = if ((S4_STATE.anim_tick +% (i << 1u8)) & 8u8) != 0u8 {{ 2i8 }} else {{ -2i8 }};
                let mut dvx: i8 = S4_STATE.pet_vx[i] + sway;
                let mut dvy: i8 = S4_STATE.pet_vy[i];
                if storm {{
                    dvx = dvx << 1i8;
                    dvy = dvy << 1i8;
                }}
                let mut nx: i16 = (S4_STATE.pet_sx[i] as i16) +% (dvx as i16);
                let mut ny: i16 = (S4_STATE.pet_sy[i] as i16) +% (dvy as i16);
                if ny >= 194i16 || nx < 26i16 || nx > 244i16 {{
                    let r: u16 = _physics_rand16();
                    nx = 72i16 +% ((r & 0x7Fu16) as i16);
                    ny = 10i16 +% (((r >> 8u16) & 7u16) as i16);
                    S4_STATE.pet_vx[i] = 0i8;
                    S4_STATE.pet_vy[i] = 2i8;
                }} else {{
                    if S4_STATE.pet_vx[i] > 1i8 {{ S4_STATE.pet_vx[i] = S4_STATE.pet_vx[i] - 2i8; }}
                    else if S4_STATE.pet_vx[i] < -1i8 {{ S4_STATE.pet_vx[i] = S4_STATE.pet_vx[i] + 2i8; }}
                    else {{ S4_STATE.pet_vx[i] = 0i8; }}
                    if S4_STATE.pet_vy[i] < 2i8 {{ S4_STATE.pet_vy[i] = S4_STATE.pet_vy[i] + 2i8; }}
                }}
                S4_STATE.pet_sx[i] = nx as u8;
                S4_STATE.pet_sy[i] = ny as u8;
            }}
        }}

        pub fn main() -> u8 {{
            G_CAP.fever_active = 1u8;
            S4_STATE.anim_tick = 4u8;
            S4_STATE.pet_sx[0] = 100u8;
            S4_STATE.pet_sy[0] = 50u8;
            S4_STATE.pet_vx[0] = 3i8;
            S4_STATE.pet_vy[0] = 1i8;
            S4_STATE.pet_sx[1] = 250u8;
            S4_STATE.pet_sy[1] = 50u8;
            s4_step_ambient();
            if S4_STATE.pet_sx[0] != 102u8 {{ return 1u8; }}
            if S4_STATE.pet_sy[0] != 52u8 {{ return 2u8; }}
            if S4_STATE.pet_vx[0] != 1i8 {{ return 3u8; }}
            if S4_STATE.pet_vy[0] != 3i8 {{ return 4u8; }}
            if S4_STATE.pet_sx[1] != 107u8 {{ return 5u8; }}
            if S4_STATE.pet_sy[1] != 15u8 {{ return 6u8; }}
            0u8
        }}
        "#
        )
    };

    let has_adj_store_reload = |asm: &str| -> Option<String> {
        let mut prev: Option<&str> = None;
        for line in asm.lines() {
            let t = line.trim();
            if t.is_empty() || t.starts_with(';') {
                continue;
            }
            if let Some(p) = prev
                && let Some(slot) = p.strip_prefix("ld (").and_then(|s| s.strip_suffix("), a"))
                && t == format!("ld a, ({slot})")
            {
                return Some(format!("{p}\n{t}"));
            }
            prev = Some(t);
        }
        None
    };

    let broad_src = make_src("A, B, C, D, E, H, L, F");
    let narrow_src = make_src("A, D, E, H, L, F");

    let broad_prog = aun_front::compile_str(0, &broad_src).expect("broad front");
    let narrow_prog = aun_front::compile_str(0, &narrow_src).expect("narrow front");

    let opts = CompileOptions::release();
    let broad_out = aun_z80::compile_z80_with_options(&broad_prog, &[], opts.clone())
        .expect("broad compile");
    let narrow_out = aun_z80::compile_z80_with_options(&narrow_prog, &[], opts)
        .expect("narrow compile");

    assert!(
        has_adj_store_reload(&broad_out.asm_listing).is_none(),
        "issue #199: broad asm has adjacent store+reload: {:?}\n{}",
        has_adj_store_reload(&broad_out.asm_listing),
        broad_out.asm_listing
    );
    assert!(
        has_adj_store_reload(&narrow_out.asm_listing).is_none(),
        "issue #199: narrow asm has adjacent store+reload: {:?}\n{}",
        has_adj_store_reload(&narrow_out.asm_listing),
        narrow_out.asm_listing
    );
    assert!(
        narrow_out.resident_bin.len() <= broad_out.resident_bin.len(),
        "issue #199: narrowing _physics_rand16 clobbers grew binary from {} B to {} B\n--- BROAD ---\n{}\n--- NARROW ---\n{}",
        broad_out.resident_bin.len(),
        narrow_out.resident_bin.len(),
        broad_out.asm_listing,
        narrow_out.asm_listing
    );

    for (label, out) in [("broad", &broad_out), ("narrow", &narrow_out)] {
        let mut cpu = Z80::new();
        let mut hal = MockHal::default();
        cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
            .copy_from_slice(&out.resident_bin);
        // Stub _physics_rand16 at 0x4000: ld de, 0x0523; ret (0x11, 0x23, 0x05, 0xC9)
        cpu.write8(0x4000, 0x11);
        cpu.write8(0x4001, 0x23);
        cpu.write8(0x4002, 0x05);
        cpu.write8(0x4003, 0xC9);
        cpu.pc = out.code_origin;
        cpu.sp = 0xBFFF;
        cpu.write8(0xFFFF, 0x76);
        cpu.push16(0xFFFF);
        cpu.halted = false;
        while !cpu.halted {
            assert!(cpu.steps < 50_000, "Z80 timeout on #199 ({label})");
            cpu.step(&mut hal);
        }
        assert_eq!(cpu.a, 0, "issue #199 ({label}) runtime failed at step {}", cpu.a);
    }
}

#[path = "support/lir_effects.rs"]
mod lir_effects;
