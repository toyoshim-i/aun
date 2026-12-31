//! Self-contained WebAssembly 1.0 MVP binary encoder, WAT text printer,
//! and relocatable `.o` (`linking` v2 + `reloc.CODE`) emitter (#284).

use std::fmt::Write as _;

/// Wasm value types used by `aun-wasm`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ValType {
    I32,
    I64,
    V128,
}

impl ValType {
    pub const fn byte(self) -> u8 {
        match self {
            Self::I32 => 0x7F,
            Self::I64 => 0x7E,
            Self::V128 => 0x7B,
        }
    }

    pub const fn wat(self) -> &'static str {
        match self {
            Self::I32 => "i32",
            Self::I64 => "i64",
            Self::V128 => "v128",
        }
    }
}

/// Wasm function signature (`params -> results`).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct FuncType {
    pub params: Vec<ValType>,
    pub results: Vec<ValType>,
}

/// Relocation kind per WebAssembly Object File Linking Convention v2.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RelocKind {
    /// `R_WASM_FUNCTION_INDEX_LEB` (0): 5-byte unsigned LEB128 function index.
    FunctionIndexLeb = 0,
    /// `R_WASM_TABLE_INDEX_SLEB` (1): 5-byte signed LEB128 table index.
    TableIndexSleb = 1,
    /// `R_WASM_MEMORY_ADDR_SLEB` (4): 5-byte signed LEB128 memory address + addend (`i32.const`).
    MemoryAddrSleb = 4,
    /// `R_WASM_TYPE_INDEX_LEB` (6): 5-byte unsigned LEB128 type index (`call_indirect`).
    TypeIndexLeb = 6,
}

/// Pending relocation recorded inside a function body (offset relative to body start).
#[derive(Debug, Clone, Copy)]
pub struct BodyReloc {
    pub kind: RelocKind,
    /// Byte offset inside the encoded instruction stream (excluding local declarations & size prefix).
    pub code_offset: u32,
    pub sym_index: u32,
    pub addend: i32,
}

/// Encoded LEB128 helpers.
pub fn write_uleb32(out: &mut Vec<u8>, mut v: u32) {
    loop {
        let mut byte = (v & 0x7F) as u8;
        v >>= 7;
        if v != 0 {
            byte |= 0x80;
        }
        out.push(byte);
        if v == 0 {
            break;
        }
    }
}

/// Fixed 5-byte unsigned LEB128 (required for relocatable `.o` operands).
pub fn write_uleb32_fixed5(out: &mut Vec<u8>, mut v: u32) {
    for i in 0..5 {
        let mut byte = (v & 0x7F) as u8;
        v >>= 7;
        if i < 4 {
            byte |= 0x80;
        }
        out.push(byte);
    }
}

pub fn write_sleb32(out: &mut Vec<u8>, mut v: i32) {
    loop {
        let byte = (v & 0x7F) as u8;
        v >>= 7;
        let done = (v == 0 && (byte & 0x40) == 0) || (v == -1 && (byte & 0x40) != 0);
        if done {
            out.push(byte);
            break;
        } else {
            out.push(byte | 0x80);
        }
    }
}

/// Fixed 5-byte signed LEB128 (required for relocatable `.o` `i32.const` operands).
pub fn write_sleb32_fixed5(out: &mut Vec<u8>, mut v: i32) {
    for i in 0..5 {
        let mut byte = (v & 0x7F) as u8;
        v >>= 7;
        if i < 4 {
            byte |= 0x80;
        }
        out.push(byte);
    }
}

pub fn write_sleb64(out: &mut Vec<u8>, mut v: i64) {
    loop {
        let byte = (v & 0x7F) as u8;
        v >>= 7;
        let done = (v == 0 && (byte & 0x40) == 0) || (v == -1 && (byte & 0x40) != 0);
        if done {
            out.push(byte);
            break;
        } else {
            out.push(byte | 0x80);
        }
    }
}

pub fn write_str(out: &mut Vec<u8>, s: &str) {
    write_uleb32(out, s.len() as u32);
    out.extend_from_slice(s.as_bytes());
}

fn write_section(out: &mut Vec<u8>, id: u8, payload: &[u8]) {
    out.push(id);
    write_uleb32(out, payload.len() as u32);
    out.extend_from_slice(payload);
}

/// Instruction builder for a single Wasm function body, emitting both binary bytecode
/// and optional WAT text simultaneously.
#[derive(Default)]
pub struct FuncBuilder {
    pub code: Vec<u8>,
    pub wat: String,
    pub relocs: Vec<BodyReloc>,
    pub relocatable: bool,
    pub simd128: bool,
    indent: usize,
    /// Tracks an immediately preceding `local.set idx` so a back-to-back `local.get idx`
    /// can be folded into `local.tee idx` (multi-use) or elided completely (single-use, #381).
    last_local_set: Option<(u32, usize, usize, bool)>,
}

impl FuncBuilder {
    pub fn new(relocatable: bool) -> Self {
        Self::new_with_simd(relocatable, false)
    }

    pub fn new_with_simd(relocatable: bool, simd128: bool) -> Self {
        Self {
            code: Vec::with_capacity(256),
            wat: String::with_capacity(512),
            relocs: Vec::new(),
            relocatable,
            simd128,
            indent: 2,
            last_local_set: None,
        }
    }

    fn wat_line(&mut self, s: &str) {
        self.last_local_set = None;
        for _ in 0..self.indent {
            self.wat.push_str("  ");
        }
        self.wat.push_str(s);
        self.wat.push('\n');
    }

    pub fn unreachable(&mut self) {
        self.code.push(0x00);
        self.wat_line("unreachable");
    }

    pub fn nop(&mut self) {
        self.code.push(0x01);
        self.wat_line("nop");
    }

    pub fn block_void(&mut self) {
        self.code.extend_from_slice(&[0x02, 0x40]);
        self.wat_line("block");
        self.indent += 1;
    }

    pub fn loop_void(&mut self) {
        self.code.extend_from_slice(&[0x03, 0x40]);
        self.wat_line("loop");
        self.indent += 1;
    }

    pub fn if_void(&mut self) {
        self.code.extend_from_slice(&[0x04, 0x40]);
        self.wat_line("if");
        self.indent += 1;
    }

    pub fn if_i32(&mut self) {
        self.code.extend_from_slice(&[0x04, 0x7F]);
        self.wat_line("if (result i32)");
        self.indent += 1;
    }

    pub fn else_(&mut self) {
        self.code.push(0x05);
        self.indent = self.indent.saturating_sub(1);
        self.wat_line("else");
        self.indent += 1;
    }

    pub fn end(&mut self) {
        self.code.push(0x0B);
        self.indent = self.indent.saturating_sub(1);
        self.wat_line("end");
    }

    pub fn br(&mut self, depth: u32) {
        self.code.push(0x0C);
        write_uleb32(&mut self.code, depth);
        self.wat_line(&format!("br {depth}"));
    }

    pub fn br_if(&mut self, depth: u32) {
        self.code.push(0x0D);
        write_uleb32(&mut self.code, depth);
        self.wat_line(&format!("br_if {depth}"));
    }

    pub fn br_table(&mut self, targets: &[u32], default: u32) {
        self.code.push(0x0E);
        write_uleb32(&mut self.code, targets.len() as u32);
        for &t in targets {
            write_uleb32(&mut self.code, t);
        }
        write_uleb32(&mut self.code, default);
        let mut s = String::from("br_table");
        for &t in targets {
            let _ = write!(s, " {t}");
        }
        let _ = write!(s, " {default}");
        self.wat_line(&s);
    }

    pub fn return_(&mut self) {
        self.code.push(0x0F);
        self.wat_line("return");
    }

    pub fn call(&mut self, func_idx: u32, sym_idx: Option<u32>) {
        self.code.push(0x10);
        if self.relocatable
            && let Some(si) = sym_idx
        {
            let off = self.code.len() as u32;
            write_uleb32_fixed5(&mut self.code, func_idx);
            self.relocs.push(BodyReloc {
                kind: RelocKind::FunctionIndexLeb,
                code_offset: off,
                sym_index: si,
                addend: 0,
            });
        } else {
            write_uleb32(&mut self.code, func_idx);
        }
        self.wat_line(&format!("call {func_idx}"));
    }

    pub fn call_indirect(&mut self, type_idx: u32) {
        self.code.push(0x11);
        if self.relocatable {
            let off = self.code.len() as u32;
            write_uleb32_fixed5(&mut self.code, type_idx);
            self.relocs.push(BodyReloc {
                kind: RelocKind::TypeIndexLeb,
                code_offset: off,
                sym_index: type_idx,
                addend: 0,
            });
        } else {
            write_uleb32(&mut self.code, type_idx);
        }
        self.code.push(0x00); // table 0
        self.wat_line(&format!("call_indirect (type {type_idx})"));
    }

    pub fn drop_val(&mut self) {
        self.code.push(0x1A);
        self.wat_line("drop");
    }

    pub fn select(&mut self) {
        self.code.push(0x1B);
        self.wat_line("select");
    }

    pub fn local_get(&mut self, idx: u32) {
        if let Some((prev_idx, code_start, wat_start, single_use)) = self.last_local_set.take()
            && prev_idx == idx
        {
            if single_use {
                self.code.truncate(code_start);
                self.wat.truncate(wat_start);
                return;
            }
            self.code[code_start] = 0x22; // local.tee
            self.wat.truncate(wat_start);
            self.wat_line(&format!("local.tee {idx}"));
            return;
        }
        self.code.push(0x20);
        write_uleb32(&mut self.code, idx);
        self.wat_line(&format!("local.get {idx}"));
    }

    pub fn local_set(&mut self, idx: u32) {
        self.local_set_impl(idx, false);
    }

    pub fn local_set_single_use(&mut self, idx: u32) {
        self.local_set_impl(idx, true);
    }

    fn local_set_impl(&mut self, idx: u32, single_use: bool) {
        let code_start = self.code.len();
        let wat_start = self.wat.len();
        self.code.push(0x21);
        write_uleb32(&mut self.code, idx);
        self.wat_line(&format!("local.set {idx}"));
        self.last_local_set = Some((idx, code_start, wat_start, single_use));
    }

    pub fn local_tee(&mut self, idx: u32) {
        self.code.push(0x22);
        write_uleb32(&mut self.code, idx);
        self.wat_line(&format!("local.tee {idx}"));
    }

    pub fn i32_load(&mut self, align_log2: u32, offset: u32) {
        self.code.push(0x28);
        write_uleb32(&mut self.code, align_log2);
        write_uleb32(&mut self.code, offset);
        self.wat_line(&format!("i32.load offset={offset}"));
    }

    pub fn i32_load8_s(&mut self, offset: u32) {
        self.code.push(0x2C);
        write_uleb32(&mut self.code, 0);
        write_uleb32(&mut self.code, offset);
        self.wat_line(&format!("i32.load8_s offset={offset}"));
    }

    pub fn i32_load8_u(&mut self, offset: u32) {
        self.code.push(0x2D);
        write_uleb32(&mut self.code, 0);
        write_uleb32(&mut self.code, offset);
        self.wat_line(&format!("i32.load8_u offset={offset}"));
    }

    pub fn i32_load16_s(&mut self, offset: u32) {
        self.code.push(0x2E);
        write_uleb32(&mut self.code, 0);
        write_uleb32(&mut self.code, offset);
        self.wat_line(&format!("i32.load16_s offset={offset}"));
    }

    pub fn i32_load16_u(&mut self, offset: u32) {
        self.code.push(0x2F);
        write_uleb32(&mut self.code, 0);
        write_uleb32(&mut self.code, offset);
        self.wat_line(&format!("i32.load16_u offset={offset}"));
    }

    pub fn i32_store(&mut self, align_log2: u32, offset: u32) {
        self.code.push(0x36);
        write_uleb32(&mut self.code, align_log2);
        write_uleb32(&mut self.code, offset);
        self.wat_line(&format!("i32.store offset={offset}"));
    }

    pub fn i32_store8(&mut self, offset: u32) {
        self.code.push(0x3A);
        write_uleb32(&mut self.code, 0);
        write_uleb32(&mut self.code, offset);
        self.wat_line(&format!("i32.store8 offset={offset}"));
    }

    pub fn i32_store16(&mut self, offset: u32) {
        self.code.push(0x3B);
        write_uleb32(&mut self.code, 0);
        write_uleb32(&mut self.code, offset);
        self.wat_line(&format!("i32.store16 offset={offset}"));
    }

    pub fn i32_const(&mut self, v: i32) {
        self.code.push(0x41);
        write_sleb32(&mut self.code, v);
        self.wat_line(&format!("i32.const {v}"));
    }

    /// Emits `i32.const <addr>` with an optional `R_WASM_MEMORY_ADDR_SLEB` relocation in `.o` mode.
    pub fn i32_const_mem_addr(&mut self, addr: u32, sym_idx: Option<u32>, addend: i32) {
        self.code.push(0x41);
        if self.relocatable
            && let Some(si) = sym_idx
        {
            let off = self.code.len() as u32;
            write_sleb32_fixed5(&mut self.code, addend);
            self.relocs.push(BodyReloc {
                kind: RelocKind::MemoryAddrSleb,
                code_offset: off,
                sym_index: si,
                addend,
            });
        } else {
            write_sleb32(&mut self.code, addr as i32);
        }
        self.wat_line(&format!("i32.const {addr}"));
    }

    /// Emits `i32.const <table_idx>` with an optional `R_WASM_TABLE_INDEX_SLEB` relocation.
    pub fn i32_const_table_idx(&mut self, table_idx: u32, sym_idx: Option<u32>) {
        self.code.push(0x41);
        if self.relocatable
            && let Some(si) = sym_idx
        {
            let off = self.code.len() as u32;
            write_sleb32_fixed5(&mut self.code, table_idx as i32);
            self.relocs.push(BodyReloc {
                kind: RelocKind::TableIndexSleb,
                code_offset: off,
                sym_index: si,
                addend: 0,
            });
        } else {
            write_sleb32(&mut self.code, table_idx as i32);
        }
        self.wat_line(&format!("i32.const {table_idx}"));
    }

    pub fn i64_const(&mut self, v: i64) {
        self.code.push(0x42);
        write_sleb64(&mut self.code, v);
        self.wat_line(&format!("i64.const {v}"));
    }

    pub fn i32_eqz(&mut self) {
        self.code.push(0x45);
        self.wat_line("i32.eqz");
    }
    pub fn i32_eq(&mut self) {
        self.code.push(0x46);
        self.wat_line("i32.eq");
    }
    pub fn i32_ne(&mut self) {
        self.code.push(0x47);
        self.wat_line("i32.ne");
    }
    pub fn i32_lt_s(&mut self) {
        self.code.push(0x48);
        self.wat_line("i32.lt_s");
    }
    pub fn i32_lt_u(&mut self) {
        self.code.push(0x49);
        self.wat_line("i32.lt_u");
    }
    pub fn i32_gt_s(&mut self) {
        self.code.push(0x4A);
        self.wat_line("i32.gt_s");
    }
    pub fn i32_gt_u(&mut self) {
        self.code.push(0x4B);
        self.wat_line("i32.gt_u");
    }
    pub fn i32_le_s(&mut self) {
        self.code.push(0x4C);
        self.wat_line("i32.le_s");
    }
    pub fn i32_le_u(&mut self) {
        self.code.push(0x4D);
        self.wat_line("i32.le_u");
    }
    pub fn i32_ge_s(&mut self) {
        self.code.push(0x4E);
        self.wat_line("i32.ge_s");
    }
    pub fn i32_ge_u(&mut self) {
        self.code.push(0x4F);
        self.wat_line("i32.ge_u");
    }

    pub fn i32_clz(&mut self) {
        self.code.push(0x67);
        self.wat_line("i32.clz");
    }
    pub fn i32_ctz(&mut self) {
        self.code.push(0x68);
        self.wat_line("i32.ctz");
    }
    pub fn i32_popcnt(&mut self) {
        self.code.push(0x69);
        self.wat_line("i32.popcnt");
    }
    pub fn i32_add(&mut self) {
        self.code.push(0x6A);
        self.wat_line("i32.add");
    }
    pub fn i32_sub(&mut self) {
        self.code.push(0x6B);
        self.wat_line("i32.sub");
    }
    pub fn i32_mul(&mut self) {
        self.code.push(0x6C);
        self.wat_line("i32.mul");
    }
    pub fn i32_div_s(&mut self) {
        self.code.push(0x6D);
        self.wat_line("i32.div_s");
    }
    pub fn i32_div_u(&mut self) {
        self.code.push(0x6E);
        self.wat_line("i32.div_u");
    }
    pub fn i32_rem_s(&mut self) {
        self.code.push(0x6F);
        self.wat_line("i32.rem_s");
    }
    pub fn i32_rem_u(&mut self) {
        self.code.push(0x70);
        self.wat_line("i32.rem_u");
    }
    pub fn i32_and(&mut self) {
        self.code.push(0x71);
        self.wat_line("i32.and");
    }
    pub fn i32_or(&mut self) {
        self.code.push(0x72);
        self.wat_line("i32.or");
    }
    pub fn i32_xor(&mut self) {
        self.code.push(0x73);
        self.wat_line("i32.xor");
    }
    pub fn i32_shl(&mut self) {
        self.code.push(0x74);
        self.wat_line("i32.shl");
    }
    pub fn i32_shr_s(&mut self) {
        self.code.push(0x75);
        self.wat_line("i32.shr_s");
    }
    pub fn i32_shr_u(&mut self) {
        self.code.push(0x76);
        self.wat_line("i32.shr_u");
    }
    pub fn i32_rotl(&mut self) {
        self.code.push(0x77);
        self.wat_line("i32.rotl");
    }

    pub fn i64_lt_s(&mut self) {
        self.code.push(0x53);
        self.wat_line("i64.lt_s");
    }
    pub fn i64_sub(&mut self) {
        self.code.push(0x7D);
        self.wat_line("i64.sub");
    }
    pub fn i64_mul(&mut self) {
        self.code.push(0x7E);
        self.wat_line("i64.mul");
    }
    pub fn i64_div_s(&mut self) {
        self.code.push(0x7F);
        self.wat_line("i64.div_s");
    }
    pub fn i64_div_u(&mut self) {
        self.code.push(0x80);
        self.wat_line("i64.div_u");
    }
    pub fn i64_shl(&mut self) {
        self.code.push(0x86);
        self.wat_line("i64.shl");
    }
    pub fn i64_shr_s(&mut self) {
        self.code.push(0x87);
        self.wat_line("i64.shr_s");
    }
    pub fn i64_shr_u(&mut self) {
        self.code.push(0x88);
        self.wat_line("i64.shr_u");
    }
    pub fn i32_wrap_i64(&mut self) {
        self.code.push(0xA7);
        self.wat_line("i32.wrap_i64");
    }
    pub fn i64_extend_i32_s(&mut self) {
        self.code.push(0xAC);
        self.wat_line("i64.extend_i32_s");
    }
    pub fn i64_extend_i32_u(&mut self) {
        self.code.push(0xAD);
        self.wat_line("i64.extend_i32_u");
    }

    // -------------------------------------------------------------------------
    // WebAssembly Fixed-Width SIMD (`simd128` / `v128`, `0xFD` prefix) (#400)
    // -------------------------------------------------------------------------

    fn emit_simd_op(&mut self, op: u32, wat: &str) {
        self.code.push(0xFD);
        write_uleb32(&mut self.code, op);
        self.wat_line(wat);
    }

    fn emit_simd_mem(&mut self, op: u32, wat: &str, align_log2: u32, offset: u32) {
        self.code.push(0xFD);
        write_uleb32(&mut self.code, op);
        write_uleb32(&mut self.code, align_log2);
        write_uleb32(&mut self.code, offset);
        if offset == 0 {
            self.wat_line(wat);
        } else {
            self.wat_line(&format!("{wat} offset={offset}"));
        }
    }

    pub fn v128_load(&mut self, align_log2: u32, offset: u32) {
        self.emit_simd_mem(0x00, "v128.load", align_log2, offset);
    }
    pub fn v128_load16x4_s(&mut self, align_log2: u32, offset: u32) {
        self.emit_simd_mem(0x03, "v128.load16x4_s", align_log2, offset);
    }
    pub fn v128_load16x4_u(&mut self, align_log2: u32, offset: u32) {
        self.emit_simd_mem(0x04, "v128.load16x4_u", align_log2, offset);
    }
    pub fn v128_store(&mut self, align_log2: u32, offset: u32) {
        self.emit_simd_mem(0x0B, "v128.store", align_log2, offset);
    }
    pub fn v128_const(&mut self, bytes: [u8; 16]) {
        self.code.push(0xFD);
        write_uleb32(&mut self.code, 0x0C);
        self.code.extend_from_slice(&bytes);
        let lanes: [i32; 4] = [
            i32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]),
            i32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]),
            i32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]),
            i32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]),
        ];
        self.wat_line(&format!(
            "v128.const i32x4 {} {} {} {}",
            lanes[0], lanes[1], lanes[2], lanes[3]
        ));
    }
    pub fn i8x16_shuffle(&mut self, lanes: [u8; 16]) {
        self.code.push(0xFD);
        write_uleb32(&mut self.code, 0x0D);
        self.code.extend_from_slice(&lanes);
        let s: Vec<String> = lanes.iter().map(|b| b.to_string()).collect();
        self.wat_line(&format!("i8x16.shuffle {}", s.join(" ")));
    }
    pub fn i8x16_splat(&mut self) {
        self.emit_simd_op(0x0F, "i8x16.splat");
    }
    pub fn i16x8_splat(&mut self) {
        self.emit_simd_op(0x10, "i16x8.splat");
    }
    pub fn i32x4_splat(&mut self) {
        self.emit_simd_op(0x11, "i32x4.splat");
    }
    pub fn i32x4_extract_lane(&mut self, lane: u8) {
        self.code.push(0xFD);
        write_uleb32(&mut self.code, 0x1B);
        self.code.push(lane);
        self.wat_line(&format!("i32x4.extract_lane {lane}"));
    }
    pub fn v128_not(&mut self) {
        self.emit_simd_op(0x4D, "v128.not");
    }
    pub fn v128_and(&mut self) {
        self.emit_simd_op(0x4E, "v128.and");
    }
    pub fn v128_or(&mut self) {
        self.emit_simd_op(0x50, "v128.or");
    }
    pub fn v128_xor(&mut self) {
        self.emit_simd_op(0x51, "v128.xor");
    }
    pub fn i8x16_neg(&mut self) {
        self.emit_simd_op(0x61, "i8x16.neg");
    }
    pub fn i8x16_shl(&mut self) {
        self.emit_simd_op(0x6B, "i8x16.shl");
    }
    pub fn i8x16_shr_s(&mut self) {
        self.emit_simd_op(0x6C, "i8x16.shr_s");
    }
    pub fn i8x16_shr_u(&mut self) {
        self.emit_simd_op(0x6D, "i8x16.shr_u");
    }
    pub fn i8x16_add(&mut self) {
        self.emit_simd_op(0x6E, "i8x16.add");
    }
    pub fn i8x16_add_sat_s(&mut self) {
        self.emit_simd_op(0x6F, "i8x16.add_sat_s");
    }
    pub fn i8x16_add_sat_u(&mut self) {
        self.emit_simd_op(0x70, "i8x16.add_sat_u");
    }
    pub fn i8x16_sub(&mut self) {
        self.emit_simd_op(0x71, "i8x16.sub");
    }
    pub fn i8x16_sub_sat_s(&mut self) {
        self.emit_simd_op(0x72, "i8x16.sub_sat_s");
    }
    pub fn i8x16_sub_sat_u(&mut self) {
        self.emit_simd_op(0x73, "i8x16.sub_sat_u");
    }
    pub fn i8x16_min_s(&mut self) {
        self.emit_simd_op(0x76, "i8x16.min_s");
    }
    pub fn i8x16_min_u(&mut self) {
        self.emit_simd_op(0x77, "i8x16.min_u");
    }
    pub fn i8x16_max_s(&mut self) {
        self.emit_simd_op(0x78, "i8x16.max_s");
    }
    pub fn i8x16_max_u(&mut self) {
        self.emit_simd_op(0x79, "i8x16.max_u");
    }
    pub fn i16x8_neg(&mut self) {
        self.emit_simd_op(0x81, "i16x8.neg");
    }
    pub fn i16x8_narrow_i32x4_s(&mut self) {
        self.emit_simd_op(0x85, "i16x8.narrow_i32x4_s");
    }
    pub fn i16x8_narrow_i32x4_u(&mut self) {
        self.emit_simd_op(0x86, "i16x8.narrow_i32x4_u");
    }
    pub fn i16x8_shl(&mut self) {
        self.emit_simd_op(0x8B, "i16x8.shl");
    }
    pub fn i16x8_shr_s(&mut self) {
        self.emit_simd_op(0x8C, "i16x8.shr_s");
    }
    pub fn i16x8_shr_u(&mut self) {
        self.emit_simd_op(0x8D, "i16x8.shr_u");
    }
    pub fn i16x8_add(&mut self) {
        self.emit_simd_op(0x8E, "i16x8.add");
    }
    pub fn i16x8_add_sat_s(&mut self) {
        self.emit_simd_op(0x8F, "i16x8.add_sat_s");
    }
    pub fn i16x8_add_sat_u(&mut self) {
        self.emit_simd_op(0x90, "i16x8.add_sat_u");
    }
    pub fn i16x8_sub(&mut self) {
        self.emit_simd_op(0x91, "i16x8.sub");
    }
    pub fn i16x8_sub_sat_s(&mut self) {
        self.emit_simd_op(0x92, "i16x8.sub_sat_s");
    }
    pub fn i16x8_sub_sat_u(&mut self) {
        self.emit_simd_op(0x93, "i16x8.sub_sat_u");
    }
    pub fn i16x8_mul(&mut self) {
        self.emit_simd_op(0x95, "i16x8.mul");
    }
    pub fn i16x8_min_s(&mut self) {
        self.emit_simd_op(0x96, "i16x8.min_s");
    }
    pub fn i16x8_min_u(&mut self) {
        self.emit_simd_op(0x97, "i16x8.min_u");
    }
    pub fn i16x8_max_s(&mut self) {
        self.emit_simd_op(0x98, "i16x8.max_s");
    }
    pub fn i16x8_max_u(&mut self) {
        self.emit_simd_op(0x99, "i16x8.max_u");
    }
    pub fn i32x4_neg(&mut self) {
        self.emit_simd_op(0xA1, "i32x4.neg");
    }
    pub fn i32x4_shl(&mut self) {
        self.emit_simd_op(0xAB, "i32x4.shl");
    }
    pub fn i32x4_shr_s(&mut self) {
        self.emit_simd_op(0xAC, "i32x4.shr_s");
    }
    pub fn i32x4_shr_u(&mut self) {
        self.emit_simd_op(0xAD, "i32x4.shr_u");
    }
    pub fn i32x4_add(&mut self) {
        self.emit_simd_op(0xAE, "i32x4.add");
    }
    pub fn i32x4_sub(&mut self) {
        self.emit_simd_op(0xB1, "i32x4.sub");
    }
    pub fn i32x4_mul(&mut self) {
        self.emit_simd_op(0xB5, "i32x4.mul");
    }
    pub fn i32x4_min_s(&mut self) {
        self.emit_simd_op(0xB6, "i32x4.min_s");
    }
    pub fn i32x4_min_u(&mut self) {
        self.emit_simd_op(0xB7, "i32x4.min_u");
    }
    pub fn i32x4_max_s(&mut self) {
        self.emit_simd_op(0xB8, "i32x4.max_s");
    }
    pub fn i32x4_max_u(&mut self) {
        self.emit_simd_op(0xB9, "i32x4.max_u");
    }
    pub fn i64x2_shr_s(&mut self) {
        self.emit_simd_op(0xCC, "i64x2.shr_s");
    }
    pub fn i64x2_extmul_low_i32x4_s(&mut self) {
        self.emit_simd_op(0xDC, "i64x2.extmul_low_i32x4_s");
    }
    pub fn i64x2_extmul_high_i32x4_s(&mut self) {
        self.emit_simd_op(0xDD, "i64x2.extmul_high_i32x4_s");
    }
}

/// Imported function from `"env"`.
#[derive(Debug, Clone)]
pub struct WasmImportFn {
    pub module: String,
    pub name: String,
    pub type_idx: u32,
}

/// Defined function in the module.
#[derive(Debug, Clone)]
pub struct WasmDefFn {
    pub name: String,
    pub export_name: Option<String>,
    pub type_idx: u32,
    pub extra_locals: Vec<(u32, ValType)>,
    pub code: Vec<u8>,
    pub wat_body: String,
    pub relocs: Vec<BodyReloc>,
}

/// Active data segment in linear memory 0.
#[derive(Debug, Clone)]
pub struct WasmDataSeg {
    pub name: String,
    pub offset: u32,
    pub align_log2: u32,
    pub bytes: Vec<u8>,
}

/// Linking v2 symbol entry for `--format wasm-o`.
#[derive(Debug, Clone)]
pub enum LinkSym {
    Function {
        name: String,
        func_idx: u32,
        is_undefined: bool,
        is_local: bool,
        is_exported: bool,
    },
    Data {
        name: String,
        seg_idx: u32,
        offset: u32,
        size: u32,
        is_local: bool,
    },
}

/// Complete Wasm module ready to serialize to `.wasm` or relocatable `.o` + `.wat`.
pub struct WasmModule {
    pub types: Vec<FuncType>,
    pub import_fns: Vec<WasmImportFn>,
    pub def_fns: Vec<WasmDefFn>,
    pub table_elems: Vec<u32>,
    pub initial_pages: u32,
    pub data_segs: Vec<WasmDataSeg>,
    pub relocatable: bool,
    pub simd128: bool,
    pub link_syms: Vec<LinkSym>,
}

impl WasmModule {
    pub fn encode(&self) -> (Vec<u8>, String) {
        let mut bin = Vec::with_capacity(4096);
        bin.extend_from_slice(b"\x00asm\x01\x00\x00\x00");

        let mut section_count = 0u32;

        // Section 1: Type
        if !self.types.is_empty() {
            let mut p = Vec::new();
            write_uleb32(&mut p, self.types.len() as u32);
            for t in &self.types {
                p.push(0x60);
                write_uleb32(&mut p, t.params.len() as u32);
                for &pt in &t.params {
                    p.push(pt.byte());
                }
                write_uleb32(&mut p, t.results.len() as u32);
                for &rt in &t.results {
                    p.push(rt.byte());
                }
            }
            write_section(&mut bin, 1, &p);
            section_count += 1;
        }

        // Section 2: Import (imported extern fns + `env.__linear_memory` in relocatable mode)
        let import_count = self.import_fns.len() + usize::from(self.relocatable);
        if import_count > 0 {
            let mut p = Vec::new();
            write_uleb32(&mut p, import_count as u32);
            if self.relocatable {
                write_str(&mut p, "env");
                write_str(&mut p, "__linear_memory");
                p.push(0x02); // memory
                p.push(0x00); // min only
                write_uleb32(&mut p, self.initial_pages);
            }
            for imp in &self.import_fns {
                write_str(&mut p, &imp.module);
                write_str(&mut p, &imp.name);
                p.push(0x00); // func
                write_uleb32(&mut p, imp.type_idx);
            }
            write_section(&mut bin, 2, &p);
            section_count += 1;
        }

        // Section 3: Function
        if !self.def_fns.is_empty() {
            let mut p = Vec::new();
            write_uleb32(&mut p, self.def_fns.len() as u32);
            for f in &self.def_fns {
                write_uleb32(&mut p, f.type_idx);
            }
            write_section(&mut bin, 3, &p);
            section_count += 1;
        }

        // Section 4: Table (for indirect calls `AddrFn` / `CallIndirect`)
        if !self.table_elems.is_empty() {
            let mut p = Vec::new();
            write_uleb32(&mut p, 1);
            p.push(0x70); // funcref
            p.push(0x00); // min only
            write_uleb32(&mut p, (self.table_elems.len() + 1) as u32); // slot 0 = null
            write_section(&mut bin, 4, &p);
            section_count += 1;
        }

        // Section 5: Memory (standalone `.wasm` only; relocatable `.o` imports `env.__linear_memory`)
        if !self.relocatable {
            let mut p = Vec::new();
            write_uleb32(&mut p, 1);
            p.push(0x00); // min only
            write_uleb32(&mut p, self.initial_pages);
            write_section(&mut bin, 5, &p);
            section_count += 1;
        }

        // Section 7: Export (standalone `.wasm` exports memory + pub fns)
        if !self.relocatable {
            let mut exports: Vec<(String, u8, u32)> = Vec::new();
            exports.push(("memory".to_string(), 0x02, 0));
            let base_idx = self.import_fns.len() as u32;
            for (i, f) in self.def_fns.iter().enumerate() {
                if let Some(ref exp) = f.export_name {
                    exports.push((exp.clone(), 0x00, base_idx + i as u32));
                }
            }
            let mut p = Vec::new();
            write_uleb32(&mut p, exports.len() as u32);
            for (name, kind, idx) in &exports {
                write_str(&mut p, name);
                p.push(*kind);
                write_uleb32(&mut p, *idx);
            }
            write_section(&mut bin, 7, &p);
            section_count += 1;
        }

        // Section 9: Element (populates table 0 starting at slot 1)
        if !self.table_elems.is_empty() {
            let mut p = Vec::new();
            write_uleb32(&mut p, 1); // 1 segment
            p.push(0x00); // active, table 0
            p.push(0x41); // i32.const 1
            write_sleb32(&mut p, 1);
            p.push(0x0B);
            write_uleb32(&mut p, self.table_elems.len() as u32);
            for &fi in &self.table_elems {
                write_uleb32(&mut p, fi);
            }
            write_section(&mut bin, 9, &p);
            section_count += 1;
        }

        // Section 10: Code
        let code_section_idx = section_count;
        let mut code_relocs: Vec<(RelocKind, u32, u32, i32)> = Vec::new();
        if !self.def_fns.is_empty() {
            let mut p = Vec::new();
            write_uleb32(&mut p, self.def_fns.len() as u32);
            for f in &self.def_fns {
                let mut body = Vec::with_capacity(f.code.len() + 16);
                write_uleb32(&mut body, f.extra_locals.len() as u32);
                for &(cnt, vt) in &f.extra_locals {
                    write_uleb32(&mut body, cnt);
                    body.push(vt.byte());
                }
                let code_start_in_body = body.len() as u32;
                body.extend_from_slice(&f.code);
                body.push(0x0B); // end of function

                let body_len_start = p.len();
                write_uleb32(&mut p, body.len() as u32);
                let body_content_start = p.len() as u32;
                p.extend_from_slice(&body);
                let _ = body_len_start;

                for r in &f.relocs {
                    code_relocs.push((
                        r.kind,
                        body_content_start + code_start_in_body + r.code_offset,
                        r.sym_index,
                        r.addend,
                    ));
                }
            }
            write_section(&mut bin, 10, &p);
            section_count += 1;
        }

        // Section 11: Data
        if !self.data_segs.is_empty() {
            let mut p = Vec::new();
            write_uleb32(&mut p, self.data_segs.len() as u32);
            for seg in &self.data_segs {
                p.push(0x00); // active, memory 0
                p.push(0x41); // i32.const offset
                write_sleb32(&mut p, seg.offset as i32);
                p.push(0x0B);
                write_uleb32(&mut p, seg.bytes.len() as u32);
                p.extend_from_slice(&seg.bytes);
            }
            write_section(&mut bin, 11, &p);
            let _ = section_count;
        }

        // Relocatable `.o` Custom Sections: `linking` (v2) and `reloc.CODE`
        if self.relocatable {
            let mut linking = Vec::new();
            write_str(&mut linking, "linking");
            write_uleb32(&mut linking, 2); // version 2

            // WASM_SEGMENT_INFO (5)
            if !self.data_segs.is_empty() {
                let mut seg_info = Vec::new();
                write_uleb32(&mut seg_info, self.data_segs.len() as u32);
                for seg in &self.data_segs {
                    write_str(&mut seg_info, &seg.name);
                    write_uleb32(&mut seg_info, seg.align_log2);
                    write_uleb32(&mut seg_info, 0); // flags
                }
                linking.push(5);
                write_uleb32(&mut linking, seg_info.len() as u32);
                linking.extend_from_slice(&seg_info);
            }

            // WASM_SYMBOL_TABLE (8)
            if !self.link_syms.is_empty() {
                let mut symtab = Vec::new();
                write_uleb32(&mut symtab, self.link_syms.len() as u32);
                for sym in &self.link_syms {
                    match sym {
                        LinkSym::Function {
                            name,
                            func_idx,
                            is_undefined,
                            is_local,
                            is_exported,
                        } => {
                            symtab.push(0); // SYMTAB_FUNCTION
                            let mut flags = 0u32;
                            if *is_local {
                                flags |= 0x02; // WASM_SYM_BINDING_LOCAL
                            }
                            if *is_undefined {
                                flags |= 0x10; // WASM_SYM_UNDEFINED
                            }
                            if *is_exported {
                                flags |= 0x20; // WASM_SYM_EXPORTED
                            }
                            write_uleb32(&mut symtab, flags);
                            write_uleb32(&mut symtab, *func_idx);
                            if !*is_undefined {
                                write_str(&mut symtab, name);
                            }
                        }
                        LinkSym::Data {
                            name,
                            seg_idx,
                            offset,
                            size,
                            is_local,
                        } => {
                            symtab.push(1); // SYMTAB_DATA
                            let flags = if *is_local { 0x02 } else { 0x00 };
                            write_uleb32(&mut symtab, flags);
                            write_str(&mut symtab, name);
                            write_uleb32(&mut symtab, *seg_idx);
                            write_uleb32(&mut symtab, *offset);
                            write_uleb32(&mut symtab, *size);
                        }
                    }
                }
                linking.push(8);
                write_uleb32(&mut linking, symtab.len() as u32);
                linking.extend_from_slice(&symtab);
            }
            write_section(&mut bin, 0, &linking);

            if !code_relocs.is_empty() {
                let mut reloc = Vec::new();
                write_str(&mut reloc, "reloc.CODE");
                write_uleb32(&mut reloc, code_section_idx);
                write_uleb32(&mut reloc, code_relocs.len() as u32);
                for &(kind, offset, sym_idx, addend) in &code_relocs {
                    reloc.push(kind as u8);
                    write_uleb32(&mut reloc, offset);
                    write_uleb32(&mut reloc, sym_idx);
                    if kind == RelocKind::MemoryAddrSleb {
                        write_sleb32(&mut reloc, addend);
                    }
                }
                write_section(&mut bin, 0, &reloc);
            }

            if self.simd128 {
                let mut tf = Vec::new();
                write_str(&mut tf, "target_features");
                write_uleb32(&mut tf, 1);
                tf.push(b'+');
                write_str(&mut tf, "simd128");
                write_section(&mut bin, 0, &tf);
            }
        }

        let wat = self.format_wat();
        (bin, wat)
    }

    fn format_wat(&self) -> String {
        let mut s = String::from("(module\n");
        for (i, t) in self.types.iter().enumerate() {
            let _ = write!(s, "  (type (;{i};) (func");
            for pt in &t.params {
                let _ = write!(s, " (param {})", pt.wat());
            }
            for rt in &t.results {
                let _ = write!(s, " (result {})", rt.wat());
            }
            s.push_str("))\n");
        }
        if self.relocatable {
            let _ = writeln!(
                s,
                "  (import \"env\" \"__linear_memory\" (memory {}))",
                self.initial_pages
            );
        }
        for (i, imp) in self.import_fns.iter().enumerate() {
            let _ = writeln!(
                s,
                "  (import \"{}\" \"{}\" (func (;{i};) (type {})))",
                imp.module, imp.name, imp.type_idx
            );
        }
        if !self.relocatable {
            let _ = writeln!(s, "  (memory (export \"memory\") {})", self.initial_pages);
        }
        if !self.table_elems.is_empty() {
            let _ = writeln!(s, "  (table {} funcref)", self.table_elems.len() + 1);
            let _ = write!(s, "  (elem (i32.const 1) func");
            for &fi in &self.table_elems {
                let _ = write!(s, " {fi}");
            }
            s.push_str(")\n");
        }
        let base_idx = self.import_fns.len();
        for (i, f) in self.def_fns.iter().enumerate() {
            let idx = base_idx + i;
            let _ = write!(s, "  (func ${} (;{idx};)", f.name);
            if let Some(ref exp) = f.export_name {
                let _ = write!(s, " (export \"{exp}\")");
            }
            let _ = write!(s, " (type {})", f.type_idx);
            s.push('\n');
            for &(cnt, vt) in &f.extra_locals {
                for _ in 0..cnt {
                    let _ = writeln!(s, "    (local {})", vt.wat());
                }
            }
            s.push_str(&f.wat_body);
            s.push_str("  )\n");
        }
        for seg in &self.data_segs {
            let _ = writeln!(
                s,
                "  (data (;{};) (i32.const {}) \"... {} bytes ...\")",
                seg.name,
                seg.offset,
                seg.bytes.len()
            );
        }
        s.push_str(")\n");
        s
    }
}
