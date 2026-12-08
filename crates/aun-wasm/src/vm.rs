//! Lightweight self-contained WebAssembly 1.0 MVP stack-machine VM for testing
//! and cross-target conformance verification (#284).

use std::collections::HashMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Val {
    I32(i32),
    I64(i64),
}

impl Val {
    pub fn as_i32(self) -> i32 {
        match self {
            Self::I32(v) => v,
            Self::I64(v) => panic!("expected i32, got i64({v})"),
        }
    }

    pub fn as_i64(self) -> i64 {
        match self {
            Self::I64(v) => v,
            Self::I32(v) => panic!("expected i64, got i32({v})"),
        }
    }
}

#[derive(Debug, Clone)]
struct FuncSig {
    params: usize,
    results: usize,
}

#[derive(Debug, Clone)]
struct DefinedFunc {
    type_idx: usize,
    local_types: Vec<u8>, // 0x7F = i32, 0x7E = i64
    code: Vec<u8>,
}

#[derive(Debug, Clone)]
struct ImportFunc {
    name: String,
    type_idx: usize,
}

struct Reader<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }

    fn eof(&self) -> bool {
        self.pos >= self.bytes.len()
    }

    fn u8(&mut self) -> Result<u8, String> {
        if self.pos >= self.bytes.len() {
            return Err("unexpected EOF in Wasm binary".to_string());
        }
        let b = self.bytes[self.pos];
        self.pos += 1;
        Ok(b)
    }

    fn bytes(&mut self, n: usize) -> Result<&'a [u8], String> {
        if self.pos + n > self.bytes.len() {
            return Err("unexpected EOF reading Wasm slice".to_string());
        }
        let s = &self.bytes[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }

    fn uleb32(&mut self) -> Result<u32, String> {
        let mut res = 0u32;
        let mut shift = 0u32;
        loop {
            let b = self.u8()?;
            res |= u32::from(b & 0x7F) << shift;
            if (b & 0x80) == 0 {
                return Ok(res);
            }
            shift += 7;
            if shift > 35 {
                return Err("ULEB128 u32 overflow".to_string());
            }
        }
    }

    fn sleb32(&mut self) -> Result<i32, String> {
        let mut res = 0i32;
        let mut shift = 0u32;
        loop {
            let b = self.u8()?;
            res |= i32::from(b & 0x7F) << shift;
            shift += 7;
            if (b & 0x80) == 0 {
                if shift < 32 && (b & 0x40) != 0 {
                    res |= !0i32 << shift;
                }
                return Ok(res);
            }
            if shift > 35 {
                return Err("SLEB128 i32 overflow".to_string());
            }
        }
    }

    fn sleb64(&mut self) -> Result<i64, String> {
        let mut res = 0i64;
        let mut shift = 0u32;
        loop {
            let b = self.u8()?;
            res |= i64::from(b & 0x7F) << shift;
            shift += 7;
            if (b & 0x80) == 0 {
                if shift < 64 && (b & 0x40) != 0 {
                    res |= !0i64 << shift;
                }
                return Ok(res);
            }
            if shift > 70 {
                return Err("SLEB128 i64 overflow".to_string());
            }
        }
    }

    fn string(&mut self) -> Result<String, String> {
        let len = self.uleb32()? as usize;
        let b = self.bytes(len)?;
        std::str::from_utf8(b)
            .map(str::to_string)
            .map_err(|e| format!("invalid UTF-8 in Wasm: {e}"))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BlockKind {
    Function,
    Block,
    Loop,
    If,
}

#[derive(Debug, Clone, Copy)]
struct Label {
    kind: BlockKind,
    /// Start PC of body (for `Loop`, branch jumps here).
    start_pc: usize,
    /// End PC right after matching `end` (for `Block`/`If`, branch jumps here).
    end_pc: usize,
    /// Stack height upon entry.
    stack_height: usize,
    /// Arity (0 or 1).
    arity: usize,
}

type HostFn = Box<dyn FnMut(&mut [u8], &[i32]) -> Option<i32>>;

/// In-process WebAssembly 1.0 MVP virtual machine.
pub struct WasmVm {
    types: Vec<FuncSig>,
    imports: Vec<ImportFunc>,
    defs: Vec<DefinedFunc>,
    exports: HashMap<String, u32>,
    table: Vec<Option<u32>>,
    pub memory: Vec<u8>,
    host_fns: HashMap<String, HostFn>,
    pub custom_sections: HashMap<String, Vec<u8>>,
}

impl WasmVm {
    /// Parses and instantiates a standalone `.wasm` binary.
    pub fn instantiate(wasm: &[u8]) -> Result<Self, String> {
        let mut r = Reader::new(wasm);
        if r.bytes(8)? != b"\x00asm\x01\x00\x00\x00" {
            return Err("invalid Wasm magic/version header".to_string());
        }

        let mut types = Vec::new();
        let mut imports = Vec::new();
        let mut fn_types = Vec::new();
        let mut defs = Vec::new();
        let mut exports = HashMap::new();
        let mut table: Vec<Option<u32>> = Vec::new();
        let mut memory = vec![0u8; 65_536];
        let mut custom_sections = HashMap::new();

        while !r.eof() {
            let sec_id = r.u8()?;
            let sec_len = r.uleb32()? as usize;
            let sec_bytes = r.bytes(sec_len)?;
            let mut sr = Reader::new(sec_bytes);
            match sec_id {
                0 => {
                    let name = sr.string()?;
                    let payload = sec_bytes[sr.pos..].to_vec();
                    custom_sections.insert(name, payload);
                }
                1 => {
                    let cnt = sr.uleb32()?;
                    for _ in 0..cnt {
                        let tag = sr.u8()?;
                        if tag != 0x60 {
                            return Err(format!("expected 0x60 func type, got 0x{tag:02X}"));
                        }
                        let pc = sr.uleb32()? as usize;
                        sr.bytes(pc)?;
                        let rc = sr.uleb32()? as usize;
                        sr.bytes(rc)?;
                        types.push(FuncSig {
                            params: pc,
                            results: rc,
                        });
                    }
                }
                2 => {
                    let cnt = sr.uleb32()?;
                    for _ in 0..cnt {
                        let _mod = sr.string()?;
                        let name = sr.string()?;
                        let kind = sr.u8()?;
                        match kind {
                            0x00 => {
                                let tidx = sr.uleb32()? as usize;
                                imports.push(ImportFunc {
                                    name,
                                    type_idx: tidx,
                                });
                            }
                            0x02 => {
                                let flags = sr.u8()?;
                                let min_pages = sr.uleb32()? as usize;
                                if (flags & 1) != 0 {
                                    let _max = sr.uleb32()?;
                                }
                                memory = vec![0u8; min_pages.max(1) * 65_536];
                            }
                            _ => return Err(format!("unsupported import kind 0x{kind:02X}")),
                        }
                    }
                }
                3 => {
                    let cnt = sr.uleb32()?;
                    for _ in 0..cnt {
                        fn_types.push(sr.uleb32()? as usize);
                    }
                }
                4 => {
                    let cnt = sr.uleb32()?;
                    for _ in 0..cnt {
                        let _elem_ty = sr.u8()?;
                        let flags = sr.u8()?;
                        let min = sr.uleb32()? as usize;
                        if (flags & 1) != 0 {
                            let _max = sr.uleb32()?;
                        }
                        table = vec![None; min];
                    }
                }
                5 => {
                    let cnt = sr.uleb32()?;
                    for _ in 0..cnt {
                        let flags = sr.u8()?;
                        let min_pages = sr.uleb32()? as usize;
                        if (flags & 1) != 0 {
                            let _max = sr.uleb32()?;
                        }
                        memory = vec![0u8; min_pages.max(1) * 65_536];
                    }
                }
                7 => {
                    let cnt = sr.uleb32()?;
                    for _ in 0..cnt {
                        let name = sr.string()?;
                        let kind = sr.u8()?;
                        let idx = sr.uleb32()?;
                        if kind == 0x00 {
                            exports.insert(name, idx);
                        }
                    }
                }
                9 => {
                    let cnt = sr.uleb32()?;
                    for _ in 0..cnt {
                        let _tidx = sr.uleb32()?;
                        let op = sr.u8()?;
                        if op != 0x41 {
                            return Err("elem offset must be i32.const".to_string());
                        }
                        let off = sr.sleb32()? as usize;
                        let end = sr.u8()?;
                        if end != 0x0B {
                            return Err("elem offset missing 0x0B".to_string());
                        }
                        let ecnt = sr.uleb32()? as usize;
                        if table.len() < off + ecnt {
                            table.resize(off + ecnt, None);
                        }
                        for i in 0..ecnt {
                            table[off + i] = Some(sr.uleb32()?);
                        }
                    }
                }
                10 => {
                    let cnt = sr.uleb32()? as usize;
                    for &tidx in fn_types.iter().take(cnt) {
                        let body_len = sr.uleb32()? as usize;
                        let body = sr.bytes(body_len)?;
                        let mut br = Reader::new(body);
                        let decl_cnt = br.uleb32()?;
                        let mut local_types = Vec::new();
                        for _ in 0..decl_cnt {
                            let n = br.uleb32()?;
                            let vt = br.u8()?;
                            for _ in 0..n {
                                local_types.push(vt);
                            }
                        }
                        let code = body[br.pos..].to_vec();
                        defs.push(DefinedFunc {
                            type_idx: tidx,
                            local_types,
                            code,
                        });
                    }
                }
                11 => {
                    let cnt = sr.uleb32()?;
                    for _ in 0..cnt {
                        let _mem = sr.uleb32()?;
                        let op = sr.u8()?;
                        if op != 0x41 {
                            return Err("data offset must be i32.const".to_string());
                        }
                        let off = sr.sleb32()? as usize;
                        let end = sr.u8()?;
                        if end != 0x0B {
                            return Err("data offset missing 0x0B".to_string());
                        }
                        let dlen = sr.uleb32()? as usize;
                        let data = sr.bytes(dlen)?;
                        if off + dlen > memory.len() {
                            return Err(format!(
                                "data segment out of bounds: {off} + {dlen} > {}",
                                memory.len()
                            ));
                        }
                        memory[off..off + dlen].copy_from_slice(data);
                    }
                }
                _ => {}
            }
        }

        Ok(Self {
            types,
            imports,
            defs,
            exports,
            table,
            memory,
            host_fns: HashMap::new(),
            custom_sections,
        })
    }

    pub fn register_host_fn<F>(&mut self, name: &str, f: F)
    where
        F: FnMut(&mut [u8], &[i32]) -> Option<i32> + 'static,
    {
        self.host_fns.insert(name.to_string(), Box::new(f));
    }

    pub fn read_u32(&self, addr: u32) -> u32 {
        let a = addr as usize;
        u32::from_le_bytes(self.memory[a..a + 4].try_into().unwrap())
    }

    pub fn write_u32(&mut self, addr: u32, v: u32) {
        let a = addr as usize;
        self.memory[a..a + 4].copy_from_slice(&v.to_le_bytes());
    }

    pub fn read_i16(&self, addr: u32) -> i16 {
        let a = addr as usize;
        i16::from_le_bytes(self.memory[a..a + 2].try_into().unwrap())
    }

    pub fn call_export(&mut self, name: &str, args: &[i32]) -> Result<Option<i32>, String> {
        let &fidx = self
            .exports
            .get(name)
            .ok_or_else(|| format!("Wasm export `{name}` not found"))?;
        self.call_func(fidx, args, 0)
    }

    fn call_func(
        &mut self,
        func_idx: u32,
        args: &[i32],
        depth: usize,
    ) -> Result<Option<i32>, String> {
        if depth > 128 {
            return Err("WasmVm: call stack overflow".to_string());
        }
        let fi = func_idx as usize;
        if fi < self.imports.len() {
            let name = self.imports[fi].name.clone();
            let mut host = self
                .host_fns
                .remove(&name)
                .ok_or_else(|| format!("WasmVm: missing host import `{name}`"))?;
            let res = host(&mut self.memory, args);
            self.host_fns.insert(name, host);
            return Ok(res);
        }

        let def = self.defs[fi - self.imports.len()].clone();
        let sig = self.types[def.type_idx].clone();
        if args.len() != sig.params {
            return Err(format!(
                "WasmVm: arg count mismatch: expected {}, got {}",
                sig.params,
                args.len()
            ));
        }

        let mut locals: Vec<Val> = Vec::with_capacity(args.len() + def.local_types.len());
        for &a in args {
            locals.push(Val::I32(a));
        }
        for &vt in &def.local_types {
            locals.push(if vt == 0x7E { Val::I64(0) } else { Val::I32(0) });
        }

        // Precompute matching `else` and `end` offsets for structured control flow.
        let (end_map, else_map) = precompute_block_targets(&def.code)?;

        let mut stack: Vec<Val> = Vec::new();
        let mut labels: Vec<Label> = vec![Label {
            kind: BlockKind::Function,
            start_pc: 0,
            end_pc: def.code.len(),
            stack_height: 0,
            arity: sig.results,
        }];

        let mut pc = 0usize;
        let mut steps = 0u64;
        while pc < def.code.len() {
            steps += 1;
            if steps > 5_000_000 {
                return Err("WasmVm: execution step limit exceeded".to_string());
            }
            let op_pc = pc;
            let op = def.code[pc];
            pc += 1;

            match op {
                0x00 => return Err(format!("WasmVm: unreachable trap at pc={op_pc}")),
                0x01 => {}
                0x02 | 0x03 => {
                    let bt = def.code[pc];
                    pc += 1;
                    let arity = usize::from(bt != 0x40);
                    let end_pc = end_map[&op_pc];
                    labels.push(Label {
                        kind: if op == 0x02 {
                            BlockKind::Block
                        } else {
                            BlockKind::Loop
                        },
                        start_pc: pc,
                        end_pc,
                        stack_height: stack.len(),
                        arity,
                    });
                }
                0x04 => {
                    let bt = def.code[pc];
                    pc += 1;
                    let arity = usize::from(bt != 0x40);
                    let cond = stack.pop().unwrap().as_i32();
                    let end_pc = end_map[&op_pc];
                    if cond != 0 {
                        labels.push(Label {
                            kind: BlockKind::If,
                            start_pc: pc,
                            end_pc,
                            stack_height: stack.len(),
                            arity,
                        });
                    } else if let Some(&else_pc) = else_map.get(&op_pc) {
                        labels.push(Label {
                            kind: BlockKind::If,
                            start_pc: else_pc,
                            end_pc,
                            stack_height: stack.len(),
                            arity,
                        });
                        pc = else_pc;
                    } else {
                        pc = end_pc;
                    }
                }
                0x05 => {
                    // Reached `else` from taken `if` branch -> jump to `end_pc`.
                    let lbl = labels.pop().unwrap();
                    pc = lbl.end_pc;
                }
                0x0B => {
                    let lbl = labels.pop().unwrap();
                    if lbl.kind == BlockKind::Function {
                        return Ok(if sig.results > 0 {
                            Some(stack.pop().unwrap().as_i32())
                        } else {
                            None
                        });
                    }
                }
                0x0C | 0x0D => {
                    let target = read_uleb32_at(&def.code, &mut pc)? as usize;
                    let take = if op == 0x0C {
                        true
                    } else {
                        stack.pop().unwrap().as_i32() != 0
                    };
                    if take {
                        do_branch(&mut labels, &mut stack, target, &mut pc);
                        if labels.is_empty() {
                            return Ok(if sig.results > 0 {
                                Some(stack.pop().unwrap().as_i32())
                            } else {
                                None
                            });
                        }
                    }
                }
                0x0E => {
                    let cnt = read_uleb32_at(&def.code, &mut pc)? as usize;
                    let mut targets = Vec::with_capacity(cnt);
                    for _ in 0..cnt {
                        targets.push(read_uleb32_at(&def.code, &mut pc)? as usize);
                    }
                    let default = read_uleb32_at(&def.code, &mut pc)? as usize;
                    let idx = stack.pop().unwrap().as_i32() as u32 as usize;
                    let target = targets.get(idx).copied().unwrap_or(default);
                    do_branch(&mut labels, &mut stack, target, &mut pc);
                    if labels.is_empty() {
                        return Ok(if sig.results > 0 {
                            Some(stack.pop().unwrap().as_i32())
                        } else {
                            None
                        });
                    }
                }
                0x0F => {
                    return Ok(if sig.results > 0 {
                        Some(stack.pop().unwrap().as_i32())
                    } else {
                        None
                    });
                }
                0x10 => {
                    let target_fn = read_uleb32_at(&def.code, &mut pc)?;
                    let callee_sig = if (target_fn as usize) < self.imports.len() {
                        self.types[self.imports[target_fn as usize].type_idx].clone()
                    } else {
                        self.types[self.defs[target_fn as usize - self.imports.len()].type_idx]
                            .clone()
                    };
                    let mut cargs = vec![0i32; callee_sig.params];
                    for i in (0..callee_sig.params).rev() {
                        cargs[i] = stack.pop().unwrap().as_i32();
                    }
                    if let Some(rv) = self.call_func(target_fn, &cargs, depth + 1)? {
                        stack.push(Val::I32(rv));
                    }
                }
                0x11 => {
                    let tidx = read_uleb32_at(&def.code, &mut pc)? as usize;
                    let _table_idx = def.code[pc];
                    pc += 1;
                    let elem_idx = stack.pop().unwrap().as_i32() as u32 as usize;
                    let target_fn =
                        self.table.get(elem_idx).and_then(|&o| o).ok_or_else(|| {
                            format!("WasmVm: null/OOB call_indirect slot {elem_idx}")
                        })?;
                    let callee_sig = self.types[tidx].clone();
                    let mut cargs = vec![0i32; callee_sig.params];
                    for i in (0..callee_sig.params).rev() {
                        cargs[i] = stack.pop().unwrap().as_i32();
                    }
                    if let Some(rv) = self.call_func(target_fn, &cargs, depth + 1)? {
                        stack.push(Val::I32(rv));
                    }
                }
                0x1A => {
                    stack.pop();
                }
                0x1B => {
                    let c = stack.pop().unwrap().as_i32();
                    let v2 = stack.pop().unwrap();
                    let v1 = stack.pop().unwrap();
                    stack.push(if c != 0 { v1 } else { v2 });
                }
                0x20 => {
                    let idx = read_uleb32_at(&def.code, &mut pc)? as usize;
                    stack.push(locals[idx]);
                }
                0x21 => {
                    let idx = read_uleb32_at(&def.code, &mut pc)? as usize;
                    locals[idx] = stack.pop().unwrap();
                }
                0x22 => {
                    let idx = read_uleb32_at(&def.code, &mut pc)? as usize;
                    let v = *stack.last().unwrap();
                    locals[idx] = v;
                }
                0x28 | 0x2C | 0x2D | 0x2E | 0x2F => {
                    let _align = read_uleb32_at(&def.code, &mut pc)?;
                    let offset = read_uleb32_at(&def.code, &mut pc)?;
                    let base = stack.pop().unwrap().as_i32() as u32;
                    let addr = base.wrapping_add(offset) as usize;
                    let v = match op {
                        0x28 => i32::from_le_bytes(self.memory[addr..addr + 4].try_into().unwrap()),
                        0x2C => (self.memory[addr] as i8) as i32,
                        0x2D => i32::from(self.memory[addr]),
                        0x2E => i16::from_le_bytes(self.memory[addr..addr + 2].try_into().unwrap())
                            as i32,
                        _ => u16::from_le_bytes(self.memory[addr..addr + 2].try_into().unwrap())
                            as i32,
                    };
                    stack.push(Val::I32(v));
                }
                0x36 | 0x3A | 0x3B => {
                    let _align = read_uleb32_at(&def.code, &mut pc)?;
                    let offset = read_uleb32_at(&def.code, &mut pc)?;
                    let val = stack.pop().unwrap().as_i32();
                    let base = stack.pop().unwrap().as_i32() as u32;
                    let addr = base.wrapping_add(offset) as usize;
                    match op {
                        0x36 => self.memory[addr..addr + 4].copy_from_slice(&val.to_le_bytes()),
                        0x3A => self.memory[addr] = val as u8,
                        _ => {
                            self.memory[addr..addr + 2].copy_from_slice(&(val as u16).to_le_bytes())
                        }
                    }
                }
                0x41 => {
                    let v = read_sleb32_at(&def.code, &mut pc)?;
                    stack.push(Val::I32(v));
                }
                0x42 => {
                    let v = read_sleb64_at(&def.code, &mut pc)?;
                    stack.push(Val::I64(v));
                }
                0x45 => {
                    let a = stack.pop().unwrap().as_i32();
                    stack.push(Val::I32(i32::from(a == 0)));
                }
                0x46..=0x4F => {
                    let b = stack.pop().unwrap().as_i32();
                    let a = stack.pop().unwrap().as_i32();
                    let r = match op {
                        0x46 => a == b,
                        0x47 => a != b,
                        0x48 => a < b,
                        0x49 => (a as u32) < (b as u32),
                        0x4A => a > b,
                        0x4B => (a as u32) > (b as u32),
                        0x4C => a <= b,
                        0x4D => (a as u32) <= (b as u32),
                        0x4E => a >= b,
                        _ => (a as u32) >= (b as u32),
                    };
                    stack.push(Val::I32(i32::from(r)));
                }
                0x53 => {
                    let b = stack.pop().unwrap().as_i64();
                    let a = stack.pop().unwrap().as_i64();
                    stack.push(Val::I32(i32::from(a < b)));
                }
                0x6A..=0x76 => {
                    let b = stack.pop().unwrap().as_i32();
                    let a = stack.pop().unwrap().as_i32();
                    let r = match op {
                        0x6A => a.wrapping_add(b),
                        0x6B => a.wrapping_sub(b),
                        0x6C => a.wrapping_mul(b),
                        0x6D => a.wrapping_div(b),
                        0x6E => ((a as u32) / (b as u32)) as i32,
                        0x6F => a.wrapping_rem(b),
                        0x70 => ((a as u32) % (b as u32)) as i32,
                        0x71 => a & b,
                        0x72 => a | b,
                        0x73 => a ^ b,
                        0x74 => a.wrapping_shl((b as u32) & 31),
                        0x75 => a.wrapping_shr((b as u32) & 31),
                        _ => ((a as u32).wrapping_shr((b as u32) & 31)) as i32,
                    };
                    stack.push(Val::I32(r));
                }
                0x7D | 0x7E | 0x7F | 0x80 | 0x86 | 0x87 | 0x88 => {
                    let b = stack.pop().unwrap().as_i64();
                    let a = stack.pop().unwrap().as_i64();
                    let r = match op {
                        0x7D => a.wrapping_sub(b),
                        0x7E => a.wrapping_mul(b),
                        0x7F => a.wrapping_div(b),
                        0x80 => ((a as u64) / (b as u64)) as i64,
                        0x86 => a.wrapping_shl((b as u32) & 63),
                        0x87 => a.wrapping_shr((b as u32) & 63),
                        _ => ((a as u64).wrapping_shr((b as u32) & 63)) as i64,
                    };
                    stack.push(Val::I64(r));
                }
                0xA7 => {
                    let a = stack.pop().unwrap().as_i64();
                    stack.push(Val::I32(a as i32));
                }
                0xAC => {
                    let a = stack.pop().unwrap().as_i32();
                    stack.push(Val::I64(i64::from(a)));
                }
                0xAD => {
                    let a = stack.pop().unwrap().as_i32();
                    stack.push(Val::I64(i64::from(a as u32)));
                }
                other => {
                    return Err(format!(
                        "WasmVm: unimplemented opcode 0x{other:02X} at pc={op_pc}"
                    ));
                }
            }
        }
        Ok(None)
    }
}

fn do_branch(labels: &mut Vec<Label>, stack: &mut Vec<Val>, depth: usize, pc: &mut usize) {
    let target_idx = labels.len() - 1 - depth;
    let lbl = labels[target_idx];
    let val = if lbl.arity > 0 && lbl.kind != BlockKind::Loop {
        stack.pop()
    } else {
        None
    };
    stack.truncate(lbl.stack_height);
    if let Some(v) = val {
        stack.push(v);
    }
    if lbl.kind == BlockKind::Loop {
        labels.truncate(target_idx + 1);
        *pc = lbl.start_pc;
    } else {
        labels.truncate(target_idx);
        *pc = lbl.end_pc;
    }
}

fn read_uleb32_at(code: &[u8], pc: &mut usize) -> Result<u32, String> {
    let mut r = Reader {
        bytes: code,
        pos: *pc,
    };
    let v = r.uleb32()?;
    *pc = r.pos;
    Ok(v)
}

fn read_sleb32_at(code: &[u8], pc: &mut usize) -> Result<i32, String> {
    let mut r = Reader {
        bytes: code,
        pos: *pc,
    };
    let v = r.sleb32()?;
    *pc = r.pos;
    Ok(v)
}

fn read_sleb64_at(code: &[u8], pc: &mut usize) -> Result<i64, String> {
    let mut r = Reader {
        bytes: code,
        pos: *pc,
    };
    let v = r.sleb64()?;
    *pc = r.pos;
    Ok(v)
}

type BlockTargetMaps = (HashMap<usize, usize>, HashMap<usize, usize>);

fn precompute_block_targets(code: &[u8]) -> Result<BlockTargetMaps, String> {
    let mut end_map = HashMap::new();
    let mut else_map = HashMap::new();
    let mut stk: Vec<usize> = Vec::new();
    let mut pc = 0usize;
    while pc < code.len() {
        let op_pc = pc;
        let op = code[pc];
        pc += 1;
        match op {
            0x02..=0x04 => {
                pc += 1; // blocktype
                stk.push(op_pc);
            }
            0x05 => {
                if let Some(&if_pc) = stk.last() {
                    else_map.insert(if_pc, pc);
                }
            }
            0x0B => {
                if let Some(start_pc) = stk.pop() {
                    end_map.insert(start_pc, pc);
                }
            }
            0x0C | 0x0D | 0x10 | 0x20 | 0x21 | 0x22 => {
                let _ = read_uleb32_at(code, &mut pc)?;
            }
            0x0E => {
                let cnt = read_uleb32_at(code, &mut pc)?;
                for _ in 0..=cnt {
                    let _ = read_uleb32_at(code, &mut pc)?;
                }
            }
            0x11 => {
                let _ = read_uleb32_at(code, &mut pc)?;
                pc += 1;
            }
            0x28 | 0x2C | 0x2D | 0x2E | 0x2F | 0x36 | 0x3A | 0x3B => {
                let _ = read_uleb32_at(code, &mut pc)?;
                let _ = read_uleb32_at(code, &mut pc)?;
            }
            0x41 => {
                let _ = read_sleb32_at(code, &mut pc)?;
            }
            0x42 => {
                let _ = read_sleb64_at(code, &mut pc)?;
            }
            _ => {}
        }
    }
    Ok((end_map, else_map))
}
