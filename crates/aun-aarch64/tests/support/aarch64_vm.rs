//! Lightweight AArch64 assembly VM for end-to-end verification of `aun-aarch64` output
//! (both Apple Darwin Mach-O `.s` and Linux ELF `.s`, with 64-bit addresses above 4 GiB).

use std::collections::HashMap;

const RODATA_BASE: u64 = 0x0000_0001_0010_0000;
const DATA_BASE: u64 = 0x0000_0001_0020_0000;
const STACK_TOP: u64 = 0x0000_0001_0040_0000;
const RET_SENTINEL: u64 = 0xDEAD_BEEF_CAFE_0000;

#[derive(Debug, Clone)]
struct AsmInst {
    mnem: String,
    ops: Vec<String>,
}

pub struct Aarch64Vm {
    pub x: [u64; 31],
    pub sp: u64,
    pub n: bool,
    pub z: bool,
    pub c: bool,
    pub v: bool,
    code: Vec<AsmInst>,
    code_labels: HashMap<String, usize>,
    data_labels: HashMap<String, u64>,
    mem: HashMap<u64, u8>,
}

impl Default for Aarch64Vm {
    fn default() -> Self {
        Self::new()
    }
}

impl Aarch64Vm {
    pub fn new() -> Self {
        Self {
            x: [0u64; 31],
            sp: STACK_TOP,
            n: false,
            z: false,
            c: false,
            v: false,
            code: Vec::new(),
            code_labels: HashMap::new(),
            data_labels: HashMap::new(),
            mem: HashMap::new(),
        }
    }

    pub fn load_asm(&mut self, src: &str) {
        #[derive(Clone, Copy, PartialEq, Eq)]
        enum Sec {
            Text,
            Rodata,
            Data,
        }
        let mut sec = Sec::Text;
        let mut ro_cur = RODATA_BASE;
        let mut data_cur = DATA_BASE;

        for raw_line in src.lines() {
            let line = raw_line.split("//").next().unwrap_or("").trim();
            if line.is_empty() {
                continue;
            }
            if line.starts_with(".section __TEXT,__text") || line == ".text" {
                sec = Sec::Text;
                continue;
            }
            if line.starts_with(".section __TEXT,__const") || line == ".section .rodata" {
                sec = Sec::Rodata;
                continue;
            }
            if line.starts_with(".section __DATA,__data") || line == ".data" || line == ".bss" {
                sec = Sec::Data;
                continue;
            }
            if let Some(rest) = line.strip_prefix(".zerofill ") {
                // .zerofill __DATA,__bss,L__aun_ram,SIZE,4
                let parts: Vec<&str> = rest.split(',').map(str::trim).collect();
                if parts.len() >= 4 {
                    let sym = parts[2].to_string();
                    let sz: u64 = parts[3].parse().expect("zerofill size");
                    data_cur = (data_cur + 15) & !15;
                    self.data_labels.insert(sym, data_cur);
                    for i in 0..sz {
                        self.mem.insert(data_cur + i, 0);
                    }
                    data_cur += sz;
                }
                continue;
            }
            if line.starts_with(".globl ")
                || line.starts_with(".p2align ")
                || line.starts_with(".balign ")
            {
                if line.starts_with(".p2align 4") || line.starts_with(".balign 16") {
                    if sec == Sec::Data {
                        data_cur = (data_cur + 15) & !15;
                    } else if sec == Sec::Rodata {
                        ro_cur = (ro_cur + 15) & !15;
                    }
                }
                continue;
            }
            if let Some(lbl) = line.strip_suffix(':') {
                let lbl = lbl.trim().to_string();
                match sec {
                    Sec::Text => {
                        self.code_labels.insert(lbl, self.code.len());
                    }
                    Sec::Rodata => {
                        self.data_labels.insert(lbl, ro_cur);
                    }
                    Sec::Data => {
                        self.data_labels.insert(lbl, data_cur);
                    }
                }
                continue;
            }
            if let Some(rest) = line.strip_prefix(".byte ") {
                let cur = match sec {
                    Sec::Rodata => &mut ro_cur,
                    Sec::Data => &mut data_cur,
                    Sec::Text => panic!("unexpected .byte in .text"),
                };
                for item in rest.split(',') {
                    let b = parse_imm(item.trim()) as u8;
                    self.mem.insert(*cur, b);
                    *cur += 1;
                }
                continue;
            }
            if let Some(rest) = line.strip_prefix(".zero ") {
                let sz: u64 = rest.trim().parse().expect(".zero size");
                let cur = match sec {
                    Sec::Rodata => &mut ro_cur,
                    Sec::Data => &mut data_cur,
                    Sec::Text => panic!("unexpected .zero in .text"),
                };
                for _ in 0..sz {
                    self.mem.insert(*cur, 0);
                    *cur += 1;
                }
                continue;
            }
            if sec == Sec::Text {
                let mut parts = line.splitn(2, char::is_whitespace);
                let mnem = parts.next().unwrap().to_ascii_lowercase();
                let tail = parts.next().unwrap_or("").trim();
                let ops = split_ops(tail);
                self.code.push(AsmInst { mnem, ops });
            }
        }
    }

    pub fn write8(&mut self, addr: u64, val: u8) {
        self.mem.insert(addr, val);
    }

    pub fn read8(&self, addr: u64) -> u8 {
        *self
            .mem
            .get(&addr)
            .unwrap_or_else(|| panic!("Aarch64Vm: read uninitialized address 0x{addr:016X}"))
    }

    pub fn write32(&mut self, addr: u64, val: u32) {
        for (i, &b) in val.to_le_bytes().iter().enumerate() {
            self.write8(addr + i as u64, b);
        }
    }

    pub fn read32(&self, addr: u64) -> u32 {
        u32::from_le_bytes([
            self.read8(addr),
            self.read8(addr + 1),
            self.read8(addr + 2),
            self.read8(addr + 3),
        ])
    }

    pub fn write64(&mut self, addr: u64, val: u64) {
        for (i, &b) in val.to_le_bytes().iter().enumerate() {
            self.write8(addr + i as u64, b);
        }
    }

    pub fn read64(&self, addr: u64) -> u64 {
        let mut b = [0u8; 8];
        for (i, slot) in b.iter_mut().enumerate() {
            *slot = self.read8(addr + i as u64);
        }
        u64::from_le_bytes(b)
    }

    pub fn poison_region(&mut self, addr: u64, len: u64, byte: u8) {
        for i in 0..len {
            self.write8(addr + i, byte);
        }
    }

    /// Calls an exported AArch64 symbol using AAPCS64 (`x0..x7` args -> `x0` return),
    /// asserting that callee-saved `x19` and `sp` are preserved and `sp` stays 16-byte aligned.
    pub fn call(&mut self, sym: &str, args: &[u64]) -> u64 {
        let mut pc = *self
            .code_labels
            .get(sym)
            .unwrap_or_else(|| panic!("Aarch64Vm: unknown symbol `{sym}`"));
        let saved_x19 = 0x1122_3344_5566_7788u64;
        let saved_sp = self.sp;
        self.x[19] = saved_x19;
        for (i, &a) in args.iter().enumerate() {
            self.x[i] = a;
        }
        self.x[30] = RET_SENTINEL;

        let mut steps = 0usize;
        while steps < 500_000 {
            steps += 1;
            assert_eq!(
                self.sp & 0xF,
                0,
                "Aarch64Vm: SP 0x{:016X} not 16B aligned",
                self.sp
            );
            let inst = self.code[pc].clone();
            pc += 1;
            match inst.mnem.as_str() {
                "ret" => {
                    let target = self.x[30];
                    if target == RET_SENTINEL {
                        assert_eq!(
                            self.x[19], saved_x19,
                            "callee-saved x19 clobbered by `{sym}`"
                        );
                        assert_eq!(self.sp, saved_sp, "SP not balanced by `{sym}`");
                        return self.x[0];
                    }
                    pc = target as usize;
                }
                "bl" => {
                    self.x[30] = pc as u64;
                    pc = self.resolve_code(&inst.ops[0]);
                }
                "b" => pc = self.resolve_code(&inst.ops[0]),
                "b.eq" | "b.ne" | "b.lo" | "b.ls" | "b.hi" | "b.hs" | "b.lt" | "b.le" | "b.gt"
                | "b.ge" => {
                    let cond = &inst.mnem[2..];
                    if self.cond_passed(cond) {
                        pc = self.resolve_code(&inst.ops[0]);
                    }
                }
                "cbz" => {
                    let v = self.read_reg(&inst.ops[0]);
                    if v == 0 {
                        pc = self.resolve_code(&inst.ops[1]);
                    }
                }
                "cbnz" => {
                    let v = self.read_reg(&inst.ops[0]);
                    if v != 0 {
                        pc = self.resolve_code(&inst.ops[1]);
                    }
                }
                "brk" => panic!("Aarch64Vm: hit BRK trap in `{sym}` at inst {pc}"),
                "stp" => {
                    let v1 = self.read_reg(&inst.ops[0]);
                    let v2 = self.read_reg(&inst.ops[1]);
                    let addr = self.eval_mem(&inst.ops[2]);
                    self.write64(addr, v1);
                    self.write64(addr + 8, v2);
                }
                "ldp" => {
                    let (addr, post_inc) = self.eval_mem_post(&inst.ops[2], inst.ops.get(3));
                    let v1 = self.read64(addr);
                    let v2 = self.read64(addr + 8);
                    self.write_reg(&inst.ops[0], v1);
                    self.write_reg(&inst.ops[1], v2);
                    if let Some((base_reg, inc)) = post_inc {
                        let cur = self.read_reg(&base_reg);
                        self.write_reg(&base_reg, cur.wrapping_add(inc as u64));
                    }
                }
                "mov" => {
                    let v = self.read_reg(&inst.ops[1]);
                    self.write_reg(&inst.ops[0], v);
                }
                "movz" => {
                    let imm = parse_imm(&inst.ops[1]);
                    self.write_reg(&inst.ops[0], imm);
                }
                "movk" => {
                    let cur = self.read_reg(&inst.ops[0]);
                    let imm = parse_imm(&inst.ops[1]) & 0xFFFF;
                    let shift = inst
                        .ops
                        .get(2)
                        .and_then(|s| s.strip_prefix("lsl "))
                        .map(|s| parse_imm(s.trim()))
                        .unwrap_or(0);
                    let next = (cur & !(0xFFFFu64 << shift)) | (imm << shift);
                    self.write_reg(&inst.ops[0], next);
                }
                "adrp" => {
                    let sym_addr = self.resolve_sym(&inst.ops[1]);
                    self.write_reg(&inst.ops[0], sym_addr & !0xFFF);
                }
                "add" => {
                    let a = self.read_reg(&inst.ops[1]);
                    let mut b = self.eval_rhs(&inst.ops[2]);
                    if let Some(sh) = inst.ops.get(3).and_then(|s| s.strip_prefix("lsl ")) {
                        b = b.wrapping_shl(parse_imm(sh.trim()) as u32);
                    }
                    let is_w = inst.ops[0].starts_with('w');
                    let res = if is_w {
                        u64::from((a as u32).wrapping_add(b as u32))
                    } else {
                        a.wrapping_add(b)
                    };
                    self.write_reg(&inst.ops[0], res);
                }
                "sub" => {
                    let a = self.read_reg(&inst.ops[1]);
                    let b = self.eval_rhs(&inst.ops[2]);
                    let is_w = inst.ops[0].starts_with('w');
                    let res = if is_w {
                        u64::from((a as u32).wrapping_sub(b as u32))
                    } else {
                        a.wrapping_sub(b)
                    };
                    self.write_reg(&inst.ops[0], res);
                }
                "mul" => {
                    let a = self.read_reg(&inst.ops[1]);
                    let b = self.read_reg(&inst.ops[2]);
                    let is_w = inst.ops[0].starts_with('w');
                    let res = if is_w {
                        u64::from((a as u32).wrapping_mul(b as u32))
                    } else {
                        a.wrapping_mul(b)
                    };
                    self.write_reg(&inst.ops[0], res);
                }
                "sdiv" => {
                    let a = self.read_reg(&inst.ops[1]);
                    let b = self.read_reg(&inst.ops[2]);
                    let is_w = inst.ops[0].starts_with('w');
                    let res = if is_w {
                        let d = b as i32;
                        u64::from(if d == 0 {
                            0
                        } else {
                            (a as i32).wrapping_div(d)
                        } as u32)
                    } else {
                        let d = b as i64;
                        (if d == 0 {
                            0
                        } else {
                            (a as i64).wrapping_div(d)
                        }) as u64
                    };
                    self.write_reg(&inst.ops[0], res);
                }
                "udiv" => {
                    let a = self.read_reg(&inst.ops[1]);
                    let b = self.read_reg(&inst.ops[2]);
                    let is_w = inst.ops[0].starts_with('w');
                    let res = if is_w {
                        let d = b as u32;
                        u64::from(if d == 0 { 0 } else { (a as u32) / d })
                    } else if b == 0 {
                        0
                    } else {
                        a / b
                    };
                    self.write_reg(&inst.ops[0], res);
                }
                "msub" => {
                    let a = self.read_reg(&inst.ops[1]) as u32;
                    let b = self.read_reg(&inst.ops[2]) as u32;
                    let c = self.read_reg(&inst.ops[3]) as u32;
                    self.write_reg(&inst.ops[0], u64::from(c.wrapping_sub(a.wrapping_mul(b))));
                }
                "and" | "orr" | "eor" => {
                    let a = self.read_reg(&inst.ops[1]);
                    let b = self.eval_rhs(&inst.ops[2]);
                    let is_w = inst.ops[0].starts_with('w');
                    let r = match inst.mnem.as_str() {
                        "and" => a & b,
                        "orr" => a | b,
                        _ => a ^ b,
                    };
                    self.write_reg(&inst.ops[0], if is_w { u64::from(r as u32) } else { r });
                }
                "lsl" | "lsr" | "asr" | "ror" => {
                    let a = self.read_reg(&inst.ops[1]);
                    let sh = self.eval_rhs(&inst.ops[2]) as u32;
                    let is_w = inst.ops[0].starts_with('w');
                    let r = if is_w {
                        let aw = a as u32;
                        let s = sh & 31;
                        u64::from(match inst.mnem.as_str() {
                            "lsl" => aw.wrapping_shl(s),
                            "lsr" => aw.wrapping_shr(s),
                            "ror" => aw.rotate_right(s),
                            _ => ((aw as i32).wrapping_shr(s)) as u32,
                        })
                    } else {
                        let s = sh & 63;
                        match inst.mnem.as_str() {
                            "lsl" => a.wrapping_shl(s),
                            "lsr" => a.wrapping_shr(s),
                            "ror" => a.rotate_right(s),
                            _ => ((a as i64).wrapping_shr(s)) as u64,
                        }
                    };
                    self.write_reg(&inst.ops[0], r);
                }
                "neg" => {
                    let a = self.read_reg(&inst.ops[1]);
                    let is_w = inst.ops[0].starts_with('w');
                    let r = if is_w {
                        u64::from((a as u32).wrapping_neg())
                    } else {
                        a.wrapping_neg()
                    };
                    self.write_reg(&inst.ops[0], r);
                }
                "mvn" => {
                    let a = self.read_reg(&inst.ops[1]);
                    let is_w = inst.ops[0].starts_with('w');
                    self.write_reg(&inst.ops[0], if is_w { u64::from(!(a as u32)) } else { !a });
                }
                "smull" => {
                    let a = self.read_reg(&inst.ops[1]) as u32 as i32 as i64;
                    let b = self.read_reg(&inst.ops[2]) as u32 as i32 as i64;
                    self.write_reg(&inst.ops[0], a.wrapping_mul(b) as u64);
                }
                "umull" => {
                    let a = self.read_reg(&inst.ops[1]) as u32 as u64;
                    let b = self.read_reg(&inst.ops[2]) as u32 as u64;
                    self.write_reg(&inst.ops[0], a.wrapping_mul(b));
                }
                "smaddl" => {
                    let a = self.read_reg(&inst.ops[1]) as u32 as i32 as i64;
                    let b = self.read_reg(&inst.ops[2]) as u32 as i32 as i64;
                    let c = self.read_reg(&inst.ops[3]) as i64;
                    self.write_reg(&inst.ops[0], c.wrapping_add(a.wrapping_mul(b)) as u64);
                }
                "umaddl" => {
                    let a = self.read_reg(&inst.ops[1]) as u32 as u64;
                    let b = self.read_reg(&inst.ops[2]) as u32 as u64;
                    let c = self.read_reg(&inst.ops[3]);
                    self.write_reg(&inst.ops[0], c.wrapping_add(a.wrapping_mul(b)));
                }
                "sxtb" => {
                    let a = self.read_reg(&inst.ops[1]) as u8 as i8 as i32 as u32;
                    self.write_reg(&inst.ops[0], u64::from(a));
                }
                "sxth" => {
                    let a = self.read_reg(&inst.ops[1]) as u16 as i16 as i32 as u32;
                    self.write_reg(&inst.ops[0], u64::from(a));
                }
                "uxtb" => {
                    let a = self.read_reg(&inst.ops[1]) & 0xFF;
                    self.write_reg(&inst.ops[0], a);
                }
                "uxth" => {
                    let a = self.read_reg(&inst.ops[1]) & 0xFFFF;
                    self.write_reg(&inst.ops[0], a);
                }
                "sxtw" => {
                    let a = self.read_reg(&inst.ops[1]) as u32 as i32 as i64 as u64;
                    self.write_reg(&inst.ops[0], a);
                }
                op @ ("adds" | "adcs" | "subs" | "sbcs") => {
                    let a = self.read_reg(&inst.ops[1]) as u32;
                    let b = self.eval_rhs(&inst.ops[2]) as u32;
                    let b = if op.starts_with('a') { b } else { !b };
                    let c = match op {
                        "adds" => 0,
                        "subs" => 1,
                        _ => u64::from(self.c),
                    };
                    let sum = u64::from(a) + u64::from(b) + c;
                    let res = sum as u32;
                    self.n = res >> 31 != 0;
                    self.z = res == 0;
                    self.c = sum >> 32 != 0;
                    self.v = ((a ^ res) & (b ^ res)) >> 31 != 0;
                    self.write_reg(&inst.ops[0], u64::from(res));
                }
                "cmp" => {
                    let is_w = inst.ops[0].starts_with('w');
                    let a = self.read_reg(&inst.ops[0]);
                    let b = self.eval_rhs(&inst.ops[1]);
                    if is_w {
                        let (aw, bw) = (a as u32, b as u32);
                        let res = aw.wrapping_sub(bw);
                        self.n = (res & 0x8000_0000) != 0;
                        self.z = res == 0;
                        self.c = aw >= bw;
                        self.v = ((aw ^ bw) & (aw ^ res) & 0x8000_0000) != 0;
                    } else {
                        let res = a.wrapping_sub(b);
                        self.n = (res & (1u64 << 63)) != 0;
                        self.z = res == 0;
                        self.c = a >= b;
                        self.v = ((a ^ b) & (a ^ res) & (1u64 << 63)) != 0;
                    }
                }
                "cset" => {
                    let v = u64::from(self.cond_passed(&inst.ops[1]));
                    self.write_reg(&inst.ops[0], v);
                }
                "ldr" | "ldrh" | "ldrb" | "ldrsh" | "ldrsb" => {
                    let addr = self.eval_mem(&inst.ops[1]);
                    let is_x = inst.ops[0].starts_with('x');
                    let v = match (inst.mnem.as_str(), is_x) {
                        ("ldrb", _) => u64::from(self.read8(addr)),
                        ("ldrsb", _) => u64::from((self.read8(addr) as i8 as i32) as u32),
                        ("ldrh", _) => {
                            u64::from(u16::from_le_bytes([self.read8(addr), self.read8(addr + 1)]))
                        }
                        ("ldrsh", _) => {
                            let h = u16::from_le_bytes([self.read8(addr), self.read8(addr + 1)]);
                            u64::from((h as i16 as i32) as u32)
                        }
                        ("ldr", false) => u64::from(self.read32(addr)),
                        ("ldr", true) => self.read64(addr),
                        _ => unreachable!(),
                    };
                    self.write_reg(&inst.ops[0], v);
                }
                "str" | "strh" | "strb" => {
                    let v = self.read_reg(&inst.ops[0]);
                    let addr = self.eval_mem(&inst.ops[1]);
                    let is_x = inst.ops[0].starts_with('x') || inst.ops[0] == "xzr";
                    match (inst.mnem.as_str(), is_x) {
                        ("strb", _) => self.write8(addr, v as u8),
                        ("strh", _) => {
                            let b = (v as u16).to_le_bytes();
                            self.write8(addr, b[0]);
                            self.write8(addr + 1, b[1]);
                        }
                        ("str", false) => self.write32(addr, v as u32),
                        ("str", true) => self.write64(addr, v),
                        _ => unreachable!(),
                    }
                }
                other => panic!(
                    "Aarch64Vm: unsupported instruction `{other}` {:?}",
                    inst.ops
                ),
            }
        }
        panic!("Aarch64Vm: step limit exceeded in `{sym}`");
    }

    fn cond_passed(&self, cond: &str) -> bool {
        match cond {
            "eq" => self.z,
            "ne" => !self.z,
            "hs" | "cs" => self.c,
            "lo" | "cc" => !self.c,
            "hi" => self.c && !self.z,
            "ls" => !self.c || self.z,
            "ge" => self.n == self.v,
            "lt" => self.n != self.v,
            "gt" => !self.z && (self.n == self.v),
            "le" => self.z || (self.n != self.v),
            _ => panic!("unknown cond `{cond}`"),
        }
    }

    fn read_reg(&self, name: &str) -> u64 {
        let s = name.trim();
        if s == "sp" {
            return self.sp;
        }
        if s == "xzr" || s == "wzr" {
            return 0;
        }
        if let Some(n) = s.strip_prefix('x') {
            return self.x[n.parse::<usize>().unwrap()];
        }
        if let Some(n) = s.strip_prefix('w') {
            return u64::from(self.x[n.parse::<usize>().unwrap()] as u32);
        }
        panic!("Aarch64Vm: invalid register `{s}`");
    }

    fn write_reg(&mut self, name: &str, val: u64) {
        let s = name.trim();
        if s == "sp" {
            self.sp = val;
            return;
        }
        if s == "xzr" || s == "wzr" {
            return;
        }
        if let Some(n) = s.strip_prefix('x') {
            self.x[n.parse::<usize>().unwrap()] = val;
            return;
        }
        if let Some(n) = s.strip_prefix('w') {
            self.x[n.parse::<usize>().unwrap()] = u64::from(val as u32);
            return;
        }
        panic!("Aarch64Vm: invalid dst register `{s}`");
    }

    fn resolve_code(&self, lbl: &str) -> usize {
        *self
            .code_labels
            .get(lbl.trim())
            .unwrap_or_else(|| panic!("Aarch64Vm: unknown code label `{lbl}`"))
    }

    fn resolve_sym(&self, raw: &str) -> u64 {
        let sym = raw
            .trim()
            .strip_suffix("@PAGE")
            .or_else(|| raw.trim().strip_suffix("@PAGEOFF"))
            .or_else(|| raw.trim().strip_prefix(":lo12:"))
            .unwrap_or(raw.trim());
        if let Some(&addr) = self.data_labels.get(sym) {
            addr
        } else if let Some(&pc) = self.code_labels.get(sym) {
            pc as u64
        } else {
            panic!("Aarch64Vm: unknown symbol `{sym}` (raw `{raw}`)");
        }
    }

    fn eval_rhs(&self, op: &str) -> u64 {
        let s = op.trim();
        if s.ends_with("@PAGEOFF") || s.starts_with(":lo12:") {
            return self.resolve_sym(s) & 0xFFF;
        }
        if s.starts_with('#') {
            return parse_imm(s);
        }
        self.read_reg(s)
    }

    fn eval_mem(&mut self, op: &str) -> u64 {
        let s = op.trim();
        let pre_idx = s.ends_with('!');
        let inner = s
            .trim_end_matches('!')
            .strip_prefix('[')
            .and_then(|x| x.strip_suffix(']'))
            .unwrap_or_else(|| panic!("Aarch64Vm: invalid mem operand `{s}`"));
        let parts: Vec<&str> = inner.split(',').map(str::trim).collect();
        let base = self.read_reg(parts[0]);
        let off = if let Some(&p1) = parts.get(1) {
            if p1.starts_with('x') || p1.starts_with('w') {
                let mut idx = self.read_reg(p1);
                if let Some(&p2) = parts.get(2)
                    && let Some(sh) = p2.strip_prefix("lsl ")
                {
                    idx = idx.wrapping_shl(parse_imm(sh.trim()) as u32);
                }
                idx
            } else {
                parse_signed_imm(p1) as u64
            }
        } else {
            0
        };
        let addr = base.wrapping_add(off);
        if pre_idx {
            self.write_reg(parts[0], addr);
        }
        addr
    }

    fn eval_mem_post(&mut self, op: &str, post: Option<&String>) -> (u64, Option<(String, i64)>) {
        let s = op.trim();
        let inner = s
            .strip_prefix('[')
            .and_then(|x| x.strip_suffix(']'))
            .unwrap_or_else(|| panic!("Aarch64Vm: invalid mem operand `{s}`"));
        let parts: Vec<&str> = inner.split(',').map(str::trim).collect();
        let base = self.read_reg(parts[0]);
        let off = parts.get(1).map(|p| parse_signed_imm(p)).unwrap_or(0);
        let post_inc = post.map(|p| (parts[0].to_string(), parse_signed_imm(p)));
        (base.wrapping_add(off as u64), post_inc)
    }
}

fn parse_imm(s: &str) -> u64 {
    let t = s.trim().trim_start_matches('#');
    if let Some(hex) = t.strip_prefix("0x").or_else(|| t.strip_prefix("0X")) {
        u64::from_str_radix(hex, 16).unwrap_or_else(|_| panic!("bad hex imm `{s}`"))
    } else {
        t.parse::<i64>()
            .unwrap_or_else(|_| panic!("bad dec imm `{s}`")) as u64
    }
}

fn parse_signed_imm(s: &str) -> i64 {
    let t = s.trim().trim_start_matches('#');
    t.parse::<i64>()
        .unwrap_or_else(|_| panic!("bad signed imm `{s}`"))
}

fn split_ops(s: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut depth = 0i32;
    for ch in s.chars() {
        match ch {
            '[' => {
                depth += 1;
                cur.push(ch);
            }
            ']' => {
                depth -= 1;
                cur.push(ch);
            }
            ',' if depth == 0 => {
                let t = cur.trim();
                if !t.is_empty() {
                    out.push(t.to_string());
                }
                cur.clear();
            }
            _ => cur.push(ch),
        }
    }
    let t = cur.trim();
    if !t.is_empty() {
        out.push(t.to_string());
    }
    out
}
