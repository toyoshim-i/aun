//! Lightweight `pi32v2` assembly interpreter for E2E verification of `aun-pi32v2` output.
//!
//! Enforces the JieLi `pi32v2` calling convention (`r0`–`r3` args/return, `r4`–`r15`
//! callee-saved, dedicated `sp` and `rets`) and tracks `.text` vs `.ram_text` section
//! membership per symbol so tests can verify `#[space(SramCode, recursive)]` placement.

use std::collections::HashMap;

const DATA_BASE: u32 = 0x2000_0000;
const RODATA_BASE: u32 = 0x0200_0000;
const STACK_TOP: u32 = 0x2004_0000;
const HOST_BASE: u32 = 0x2008_0000;
const RETURN_SENTINEL: u32 = 0xFFFF_FFF0;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Section {
    Text,
    RamText,
    Rodata,
    Data,
    Bss,
}

#[derive(Debug, Clone)]
pub struct Pi32v2Vm {
    pub r: [u32; 16],
    pub sp: u32,
    pub rets: u32,
    pub mem: HashMap<u32, u8>,
    pub insts: Vec<(String, Section)>,
    pub code_labels: HashMap<String, usize>,
    pub label_sections: HashMap<String, Section>,
    pub data_symbols: HashMap<String, u32>,
    pub host_next: u32,
    pub last_steps: usize,
    pub last_r15_accesses: usize,
}

impl Pi32v2Vm {
    pub fn load(asm: &str) -> Self {
        let mut vm = Self {
            r: [0; 16],
            sp: STACK_TOP,
            rets: RETURN_SENTINEL,
            mem: HashMap::new(),
            insts: Vec::new(),
            code_labels: HashMap::new(),
            label_sections: HashMap::new(),
            data_symbols: HashMap::new(),
            host_next: HOST_BASE,
            last_steps: 0,
            last_r15_accesses: 0,
        };

        let mut cur_sec = Section::Text;
        let mut ro_cur = RODATA_BASE;
        let mut data_cur = DATA_BASE;

        for raw_line in asm.lines() {
            let line = strip_comment(raw_line).trim();
            if line.is_empty() {
                continue;
            }
            if line.starts_with(".text") {
                cur_sec = Section::Text;
                continue;
            }
            if line.starts_with(".section") {
                if line.contains(".ram_text") || line.contains(".app_ram") {
                    cur_sec = Section::RamText;
                } else if line.contains(".rodata") {
                    cur_sec = Section::Rodata;
                } else if line.contains(".data") {
                    cur_sec = Section::Data;
                } else if line.contains(".bss") {
                    cur_sec = Section::Bss;
                } else {
                    cur_sec = Section::Text;
                }
                continue;
            }
            if line.starts_with(".data") {
                cur_sec = Section::Data;
                continue;
            }
            if line.starts_with(".bss") {
                cur_sec = Section::Bss;
                continue;
            }
            if line.starts_with(".p2align") {
                if let Some(arg) = line.split_whitespace().nth(1)
                    && let Ok(p) = arg.parse::<u32>()
                {
                    let align = 1u32 << p;
                    match cur_sec {
                        Section::Rodata => ro_cur = (ro_cur + align - 1) & !(align - 1),
                        Section::Data | Section::Bss => {
                            data_cur = (data_cur + align - 1) & !(align - 1)
                        }
                        _ => {}
                    }
                }
                continue;
            }
            if line.starts_with(".globl")
                || line.starts_with(".type")
                || line.starts_with(".size")
                || line.starts_with(".file")
            {
                continue;
            }
            if let Some(lbl) = line.strip_suffix(':') {
                let lbl = lbl.trim().to_string();
                vm.label_sections.insert(lbl.clone(), cur_sec);
                match cur_sec {
                    Section::Text | Section::RamText => {
                        vm.code_labels.insert(lbl, vm.insts.len());
                    }
                    Section::Rodata => {
                        vm.data_symbols.insert(lbl, ro_cur);
                    }
                    Section::Data | Section::Bss => {
                        vm.data_symbols.insert(lbl, data_cur);
                    }
                }
                continue;
            }
            if let Some(rest) = line.strip_prefix(".byte") {
                for tok in rest.split(',') {
                    let b = parse_u32(tok.trim()) as u8;
                    match cur_sec {
                        Section::Rodata => {
                            vm.mem.insert(ro_cur, b);
                            ro_cur += 1;
                        }
                        Section::Data | Section::Bss => {
                            vm.mem.insert(data_cur, b);
                            data_cur += 1;
                        }
                        _ => {}
                    }
                }
                continue;
            }
            if let Some(rest) = line.strip_prefix(".zero") {
                let n = parse_u32(rest.trim());
                for _ in 0..n {
                    vm.mem.insert(data_cur, 0);
                    data_cur += 1;
                }
                continue;
            }
            if matches!(cur_sec, Section::Text | Section::RamText) {
                vm.insts.push((line.to_string(), cur_sec));
            }
        }
        vm
    }

    pub fn alloc_host_buf(&mut self, bytes: &[u8]) -> u32 {
        let addr = (self.host_next + 3) & !3;
        for (i, &b) in bytes.iter().enumerate() {
            self.mem.insert(addr + i as u32, b);
        }
        self.host_next = addr + (bytes.len() as u32).max(4);
        addr
    }

    pub fn read_u8(&self, addr: u32) -> u8 {
        self.mem.get(&addr).copied().unwrap_or(0)
    }

    pub fn read_u16(&self, addr: u32) -> u16 {
        u16::from_le_bytes([self.read_u8(addr), self.read_u8(addr + 1)])
    }

    pub fn read_u32(&self, addr: u32) -> u32 {
        u32::from_le_bytes([
            self.read_u8(addr),
            self.read_u8(addr + 1),
            self.read_u8(addr + 2),
            self.read_u8(addr + 3),
        ])
    }

    pub fn write_u8(&mut self, addr: u32, v: u8) {
        self.mem.insert(addr, v);
    }

    pub fn write_u16(&mut self, addr: u32, v: u16) {
        let b = v.to_le_bytes();
        self.mem.insert(addr, b[0]);
        self.mem.insert(addr + 1, b[1]);
    }

    pub fn write_u32(&mut self, addr: u32, v: u32) {
        let b = v.to_le_bytes();
        for (i, &byte) in b.iter().enumerate() {
            self.mem.insert(addr + i as u32, byte);
        }
    }

    /// Calls exported C function `name` with `args`, asserting `r4..r15` and `sp` preservation.
    pub fn call(&mut self, name: &str, args: &[u32]) -> u32 {
        let entry = *self
            .code_labels
            .get(name)
            .unwrap_or_else(|| panic!("symbol `{name}` not found"));

        // Seed sentinels in callee-saved registers r4..r15 to verify preservation.
        let mut saved_sentinels = [0u32; 12];
        for (i, slot) in saved_sentinels.iter_mut().enumerate() {
            let s = 0xCAFE_0000 | (i as u32 + 4);
            self.r[i + 4] = s;
            *slot = s;
        }

        for i in 0..4 {
            self.r[i] = args.get(i).copied().unwrap_or(0);
        }
        let extra = args.len().saturating_sub(4);
        let orig_sp = self.sp;
        if extra > 0 {
            self.sp -= (extra as u32) * 4;
            for (i, &arg) in args.iter().skip(4).enumerate() {
                self.write_u32(self.sp + (i as u32) * 4, arg);
            }
        }
        let call_sp = self.sp;
        self.rets = RETURN_SENTINEL;

        let mut pc = entry;
        let mut steps = 0usize;
        let mut r15_accesses = 0usize;
        while pc != RETURN_SENTINEL as usize {
            steps += 1;
            assert!(
                steps < 500_000,
                "pi32v2 VM exceeded step limit at pc={pc} (`{}`)",
                self.insts.get(pc).map(|x| x.0.as_str()).unwrap_or("?")
            );
            let ins = self.insts[pc].0.clone();
            if ins.contains("[r15+") {
                r15_accesses += 1;
            }
            pc = self.exec_one(&ins, pc);
        }
        self.last_steps = steps;
        self.last_r15_accesses = r15_accesses;

        assert_eq!(
            self.sp, call_sp,
            "stack pointer mismatch after calling `{name}`"
        );
        self.sp = orig_sp;
        for (i, &expected) in saved_sentinels.iter().enumerate() {
            assert_eq!(
                self.r[i + 4],
                expected,
                "callee-saved register r{} clobbered by `{name}`",
                i + 4
            );
        }
        self.r[0]
    }

    fn exec_one(&mut self, ins: &str, pc: usize) -> usize {
        if let Some((a, b)) = ins.split_once(" # ") {
            let next_a = self.exec_one(a.trim(), pc);
            assert_eq!(next_a, pc + 1, "parallel bundle cannot branch: `{ins}`");
            return self.exec_one(b.trim(), pc);
        }
        if ins == "rts" {
            return self.rets as usize;
        }
        if ins == "cli" || ins == "sti" || ins == "csync" || ins == "nop" || ins == "}" {
            return pc + 1;
        }
        if let Some(target) = ins.strip_prefix("goto ") {
            return *self
                .code_labels
                .get(target.trim())
                .unwrap_or_else(|| panic!("unknown label `{target}`"));
        }
        if let Some(target) = ins.strip_prefix("call ") {
            let t = target.trim();
            self.rets = (pc + 1) as u32;
            if let Some(r) = parse_reg(t) {
                return self.r[r] as usize;
            }
            return *self
                .code_labels
                .get(t)
                .unwrap_or_else(|| panic!("unknown call target `{t}`"));
        }
        // Push: `[--sp] = {rets, ...}`
        if let Some(list) = ins
            .strip_prefix("[--sp] = {")
            .and_then(|s| s.strip_suffix('}'))
        {
            for item in parse_reg_list(list) {
                self.sp -= 4;
                let v = match item {
                    RegItem::Rets => self.rets,
                    RegItem::Gpr(r) => self.r[r],
                    RegItem::Pc => unreachable!(),
                };
                self.write_u32(self.sp, v);
            }
            return pc + 1;
        }
        // Pop: `{pc, ...} = [sp++]`
        if let Some(list) = ins
            .strip_prefix('{')
            .and_then(|s| s.strip_suffix("} = [sp++]"))
        {
            let mut next_pc = pc + 1;
            let items = parse_reg_list(list);
            for item in items.into_iter().rev() {
                let v = self.read_u32(self.sp);
                self.sp += 4;
                match item {
                    RegItem::Pc => next_pc = v as usize,
                    RegItem::Rets => self.rets = v,
                    RegItem::Gpr(r) => self.r[r] = v,
                }
            }
            return next_pc;
        }
        // Conditional branch or 0-branch predicated block:
        // `if (...) goto .L` / `ifs (...) goto .L` / `if (...) {` / `ifs (...) {`
        if ins.starts_with("if ") || ins.starts_with("ifs ") {
            let signed = ins.starts_with("ifs ");
            let rest = if signed { &ins[4..] } else { &ins[3..] };
            if let Some(cond_part) = rest.strip_suffix(") {") {
                let cond = cond_part.trim_start_matches('(').trim();
                let parts: Vec<&str> = cond.split_whitespace().collect();
                assert_eq!(parts.len(), 3, "bad predicated cond `{cond}`");
                let a = self.eval_operand(parts[0]);
                let b = self.eval_operand(parts[2]);
                let taken = match (parts[1], signed) {
                    ("==", _) => a == b,
                    ("!=", _) => a != b,
                    ("<", false) => a < b,
                    ("<=", false) => a <= b,
                    (">", false) => a > b,
                    (">=", false) => a >= b,
                    ("<", true) => (a as i32) < (b as i32),
                    ("<=", true) => (a as i32) <= (b as i32),
                    (">", true) => (a as i32) > (b as i32),
                    (">=", true) => (a as i32) >= (b as i32),
                    _ => panic!("unsupported predicated cond op `{}`", parts[1]),
                };
                if taken {
                    return pc + 1;
                }
                let mut skip = pc + 1;
                while skip < self.insts.len() && self.insts[skip].0 != "}" {
                    skip += 1;
                }
                assert!(
                    skip < self.insts.len(),
                    "unterminated predicated block at pc={pc}"
                );
                return skip + 1;
            }
            let (cond_part, tgt) = rest
                .split_once(") goto ")
                .unwrap_or_else(|| panic!("unsupported branch `{ins}`"));
            let cond = cond_part.trim_start_matches('(').trim();
            let taken = if let Some(rstr) = cond
                .strip_prefix("--")
                .and_then(|s| s.strip_suffix(" != 0"))
            {
                let r = parse_reg(rstr.trim()).unwrap();
                self.r[r] = self.r[r].wrapping_sub(1);
                self.r[r] != 0
            } else {
                let parts: Vec<&str> = cond.split_whitespace().collect();
                assert_eq!(parts.len(), 3, "bad cond `{cond}`");
                let a = self.eval_operand(parts[0]);
                let b = self.eval_operand(parts[2]);
                match (parts[1], signed) {
                    ("==", _) => a == b,
                    ("!=", _) => a != b,
                    ("<", false) => a < b,
                    ("<=", false) => a <= b,
                    (">", false) => a > b,
                    (">=", false) => a >= b,
                    ("<", true) => (a as i32) < (b as i32),
                    ("<=", true) => (a as i32) <= (b as i32),
                    (">", true) => (a as i32) > (b as i32),
                    (">=", true) => (a as i32) >= (b as i32),
                    _ => panic!("unsupported cond op `{}`", parts[1]),
                }
            };
            if taken {
                return *self
                    .code_labels
                    .get(tgt.trim())
                    .unwrap_or_else(|| panic!("unknown label `{tgt}`"));
            }
            return pc + 1;
        }
        // 64-bit mul/shift: `r1_r0 = r0 * r1 (s)` / `r1_r0 += r0 * r1 (s)` / `r1_r0 >>>= r2` /
        // `r1_r0 >>= r2`
        let mac = ins.strip_prefix("r1_r0 += ");
        if let Some(rhs) = ins.strip_prefix("r1_r0 = ").or(mac) {
            let (expr, signed) = if let Some(e) = rhs.strip_suffix("(s)") {
                (e.trim(), true)
            } else if let Some(e) = rhs.strip_suffix("(u)") {
                (e.trim(), false)
            } else {
                panic!("unsupported 64-bit expr `{ins}`");
            };
            let parts: Vec<&str> = expr.split_whitespace().collect();
            assert_eq!(parts.len(), 3);
            assert_eq!(parts[1], "*");
            let a = self.eval_operand(parts[0]);
            let b = self.eval_operand(parts[2]);
            let prod: u64 = if signed {
                ((a as i32 as i64).wrapping_mul(b as i32 as i64)) as u64
            } else {
                (a as u64).wrapping_mul(b as u64)
            };
            let acc = if mac.is_some() {
                ((self.r[1] as u64) << 32) | (self.r[0] as u64)
            } else {
                0
            };
            let res = acc.wrapping_add(prod);
            self.r[0] = res as u32;
            self.r[1] = (res >> 32) as u32;
            return pc + 1;
        }
        if let Some(rhs) = ins.strip_prefix("r1_r0 >>>= ") {
            let sh = self.eval_operand(rhs.trim()) & 63;
            let v = (((self.r[1] as u64) << 32) | (self.r[0] as u64)) as i64;
            let res = (v >> sh) as u64;
            self.r[0] = res as u32;
            self.r[1] = (res >> 32) as u32;
            return pc + 1;
        }
        if let Some(rhs) = ins.strip_prefix("r1_r0 >>= ") {
            let sh = self.eval_operand(rhs.trim()) & 63;
            let v = ((self.r[1] as u64) << 32) | (self.r[0] as u64);
            let res = v >> sh;
            self.r[0] = res as u32;
            self.r[1] = (res >> 32) as u32;
            return pc + 1;
        }
        // `sp += imm` / `rX += imm` / `[addr] += rV`
        if let Some((lhs, rhs)) = ins.split_once(" += ") {
            let lhs = lhs.trim();
            let rhs = rhs.trim();
            let v = self.eval_operand(rhs);
            if lhs == "sp" {
                self.sp = self.sp.wrapping_add(v);
            } else if let Some(r) = parse_reg(lhs) {
                self.r[r] = self.r[r].wrapping_add(v);
            } else if let Some(inner) = lhs.strip_prefix('[').and_then(|s| s.strip_suffix(']')) {
                let addr = self.eval_addr(inner);
                let cur = self.read_u32(addr);
                self.write_u32(addr, cur.wrapping_add(v));
            } else {
                panic!("unsupported += `{ins}`");
            }
            return pc + 1;
        }
        // Assignment: `lhs = rhs`
        let (lhs, rhs) = ins
            .split_once(" = ")
            .unwrap_or_else(|| panic!("unsupported instruction `{ins}`"));
        let lhs = lhs.trim();
        let rhs = rhs.trim();

        // Store to memory: `[addr] = rX`, `h[addr] = rX`, `b[addr] = rX`
        if lhs.starts_with('[') || lhs.starts_with("h[") || lhs.starts_with("b[") {
            let val = self.eval_operand(rhs);
            let (sz, inner) =
                if let Some(s) = lhs.strip_prefix("b[").and_then(|s| s.strip_suffix(']')) {
                    (1u16, s)
                } else if let Some(s) = lhs.strip_prefix("h[").and_then(|s| s.strip_suffix(']')) {
                    (2u16, s)
                } else if let Some(s) = lhs.strip_prefix('[').and_then(|s| s.strip_suffix(']')) {
                    (4u16, s)
                } else {
                    panic!("bad store `{ins}`");
                };
            let addr = self.eval_addr(inner);
            match sz {
                1 => self.write_u8(addr, val as u8),
                2 => self.write_u16(addr, val as u16),
                _ => self.write_u32(addr, val),
            }
            return pc + 1;
        }

        // Destination must be a GPR.
        let dst = parse_reg(lhs).unwrap_or_else(|| panic!("bad lhs `{lhs}` in `{ins}`"));

        // Load from memory: `b[...] (u/s)`, `h[...] (u/s)`, `[...]`
        if rhs.starts_with('[') || rhs.starts_with("h[") || rhs.starts_with("b[") {
            let (body, signed) = if let Some(b) = rhs.strip_suffix("(s)") {
                (b.trim(), true)
            } else if let Some(b) = rhs.strip_suffix("(u)") {
                (b.trim(), false)
            } else {
                (rhs, false)
            };
            let (sz, inner) =
                if let Some(s) = body.strip_prefix("b[").and_then(|s| s.strip_suffix(']')) {
                    (1u16, s)
                } else if let Some(s) = body.strip_prefix("h[").and_then(|s| s.strip_suffix(']')) {
                    (2u16, s)
                } else if let Some(s) = body.strip_prefix('[').and_then(|s| s.strip_suffix(']')) {
                    (4u16, s)
                } else {
                    panic!("bad load `{ins}`");
                };
            let addr = self.eval_addr(inner);
            let v = match (sz, signed) {
                (1, false) => self.read_u8(addr) as u32,
                (1, true) => self.read_u8(addr) as i8 as i32 as u32,
                (2, false) => self.read_u16(addr) as u32,
                (2, true) => self.read_u16(addr) as i16 as i32 as u32,
                _ => self.read_u32(addr),
            };
            self.r[dst] = v;
            return pc + 1;
        }

        // `rD = smin(rA, rB)` / `rD = smax(rA, rB)`
        if let Some(args) = rhs
            .strip_prefix("smin(")
            .and_then(|s| s.strip_suffix(')'))
            .or_else(|| rhs.strip_prefix("smax(").and_then(|s| s.strip_suffix(')')))
        {
            let is_min = rhs.starts_with("smin(");
            let (a_str, b_str) = args
                .split_once(',')
                .unwrap_or_else(|| panic!("bad smin/smax `{ins}`"));
            let a = self.eval_operand(a_str.trim()) as i32;
            let b = self.eval_operand(b_str.trim()) as i32;
            self.r[dst] = (if is_min { a.min(b) } else { a.max(b) }) as u32;
            return pc + 1;
        }

        // Bitwise NOT: `~rX`
        if let Some(rest) = rhs.strip_prefix('~') {
            self.r[dst] = !self.eval_operand(rest.trim());
            return pc + 1;
        }

        // Sign/zero extension: `rX.b0 (u/s)` / `rX.l (u/s)`
        if rhs.contains(".b0") || rhs.contains(".l") {
            let (base, signed) = if let Some(b) = rhs.strip_suffix("(s)") {
                (b.trim(), true)
            } else if let Some(b) = rhs.strip_suffix("(u)") {
                (b.trim(), false)
            } else {
                panic!("bad ext `{ins}`");
            };
            let (rstr, kind) = base.split_once('.').unwrap();
            let v = self.eval_operand(rstr);
            self.r[dst] = match (kind, signed) {
                ("b0", false) => v & 0xFF,
                ("b0", true) => (v as u8 as i8 as i32) as u32,
                ("l", false) => v & 0xFFFF,
                ("l", true) => (v as u16 as i16 as i32) as u32,
                _ => panic!("bad ext kind `{kind}`"),
            };
            return pc + 1;
        }

        // Binary op: `a OP b [(s)/(u)]`
        let (expr, signed_sfx) = if let Some(e) = rhs.strip_suffix("(s)") {
            (e.trim(), Some(true))
        } else if let Some(e) = rhs.strip_suffix("(u)") {
            (e.trim(), Some(false))
        } else {
            (rhs, None)
        };
        let parts: Vec<&str> = expr.split_whitespace().collect();
        if parts.len() == 3 {
            let a = self.eval_operand(parts[0]);
            let b = self.eval_operand(parts[2]);
            self.r[dst] = match parts[1] {
                "+" => a.wrapping_add(b),
                "-" => a.wrapping_sub(b),
                "&" => a & b,
                "|" => a | b,
                "^" => a ^ b,
                "*" => a.wrapping_mul(b),
                "<<" => a.wrapping_shl(b & 31),
                ">>" => a.wrapping_shr(b & 31),
                ">>>" => ((a as i32).wrapping_shr(b & 31)) as u32,
                "/" => {
                    if signed_sfx == Some(true) {
                        ((a as i32).wrapping_div(b as i32)) as u32
                    } else {
                        a / b
                    }
                }
                op => panic!("unsupported binop `{op}` in `{ins}`"),
            };
            return pc + 1;
        }

        // Simple move / immediate / symbol address
        self.r[dst] = self.eval_operand(rhs);
        pc + 1
    }

    fn eval_addr(&mut self, inner: &str) -> u32 {
        let s = inner.trim();
        if let Some((rstr, step)) = s.split_once("++=") {
            let r = parse_reg(rstr.trim()).unwrap();
            let addr = self.r[r];
            let inc = parse_u32(step.trim());
            self.r[r] = addr.wrapping_add(inc);
            return addr;
        }
        if let Some((base, off)) = s.split_once('+') {
            let b = self.eval_operand(base.trim());
            let o = if let Some((idx, sh)) = off.trim().split_once("<<") {
                let iv = self.eval_operand(idx.trim());
                let sv = parse_u32(sh.trim()) & 31;
                iv.wrapping_shl(sv)
            } else {
                self.eval_operand(off.trim())
            };
            return b.wrapping_add(o);
        }
        self.eval_operand(s)
    }

    fn eval_operand(&self, tok: &str) -> u32 {
        let t = tok.trim();
        if t == "sp" {
            return self.sp;
        }
        if let Some(r) = parse_reg(t) {
            return self.r[r];
        }
        if let Some(&addr) = self.data_symbols.get(t) {
            return addr;
        }
        if let Some(&pc) = self.code_labels.get(t) {
            return pc as u32;
        }
        parse_u32(t)
    }
}

#[derive(Debug, Clone, Copy)]
enum RegItem {
    Rets,
    Pc,
    Gpr(usize),
}

fn parse_reg_list(list: &str) -> Vec<RegItem> {
    let mut out = Vec::new();
    for part in list.split(',') {
        let p = part.trim();
        if p == "rets" {
            out.push(RegItem::Rets);
        } else if p == "pc" {
            out.push(RegItem::Pc);
        } else if let Some((hi, lo)) = p.split_once('-') {
            let h = parse_reg(hi.trim()).unwrap();
            let l = parse_reg(lo.trim()).unwrap();
            for r in (l..=h).rev() {
                out.push(RegItem::Gpr(r));
            }
        } else if let Some(r) = parse_reg(p) {
            out.push(RegItem::Gpr(r));
        } else {
            panic!("bad reg list item `{p}`");
        }
    }
    out
}

fn parse_reg(s: &str) -> Option<usize> {
    let n = s.strip_prefix('r')?.parse::<usize>().ok()?;
    (n <= 15).then_some(n)
}

fn parse_u32(s: &str) -> u32 {
    let s = s.trim();
    if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
        u32::from_str_radix(hex, 16).unwrap_or_else(|_| panic!("bad hex `{s}`"))
    } else if let Some(neg) = s.strip_prefix('-') {
        (-neg
            .parse::<i64>()
            .unwrap_or_else(|_| panic!("bad int `{s}`"))) as u32
    } else {
        s.parse::<i64>().unwrap_or_else(|_| panic!("bad int `{s}`")) as u32
    }
}

fn strip_comment(line: &str) -> &str {
    line.split(';').next().unwrap_or(line)
}
