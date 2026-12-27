//! WebAssembly (`wasm32`) code generator (#284).
//!
//! Maps non-escaped scalar `LocalSlot`s and SSA `ValueId`s directly to Wasm `local`s (`i32`),
//! while mutable globals, escaped locals, aggregates, `machine`s, and `Pool`s live in linear
//! memory (*Uchiguri* static frame in `StaticBss` mode, or `ctx`-relative buffer in `Context`).

use crate::bindings::{emit_c_header, emit_dts, emit_rust_ffi};
use crate::layout::{GlobalLoc, LayoutWasm, compute_layout, is_scalar_i32_ty, type_size};
use crate::locals::FnLocals;
use crate::simd::emit_copy_bytes_locals;
use crate::wasm_enc::{
    FuncBuilder, FuncType, LinkSym, ValType, WasmDataSeg, WasmDefFn, WasmImportFn, WasmModule,
};
use aun_ir::{
    BlockId, IntType, IrBinOp, IrFnTarget, IrFunction, IrInst, IrProgram, IrType, IrUnOp, SlotId,
    TargetArch, Terminator, ValueId, Wasm32Variant,
};
use std::collections::{BTreeMap, HashMap};

/// State storage model (matches `aun-aarch64` and `aun-pi32v2`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum StateModel {
    /// Static linear-memory `__aun_ram` data segment; exported `pub fn`s keep exact signatures.
    #[default]
    StaticBss,
    /// Caller passes `ctx: i32` linear-memory pointer as the first argument; exports `aun_state_init(ctx)`.
    Context,
}

/// Output artifact format for `aun-wasm`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum WasmOutputFormat {
    /// Standalone `.wasm` binary (default) + `.wat` + `.d.ts` + `.h`.
    #[default]
    Standalone,
    /// Relocatable WebAssembly object file (`.o`, `linking` v2 + `reloc.CODE`) + `.rs` + `.h`.
    RelocatableObj,
}

#[derive(Debug, Clone)]
pub struct CompileOptions {
    pub release: bool,
    pub state_model: StateModel,
    pub format: WasmOutputFormat,
    pub module_stem: String,
    pub check_overflow: bool,
    pub check_bounds: bool,
    pub check_transitions: bool,
    pub check_bank: bool,
    pub check_asserts: bool,
    pub check_range: bool,
}

impl Default for CompileOptions {
    fn default() -> Self {
        Self::debug()
    }
}

impl CompileOptions {
    pub fn debug() -> Self {
        Self {
            release: false,
            state_model: StateModel::StaticBss,
            format: WasmOutputFormat::Standalone,
            module_stem: "module".to_string(),
            check_overflow: true,
            check_bounds: true,
            check_transitions: true,
            check_bank: true,
            check_asserts: true,
            check_range: true,
        }
    }

    pub fn release() -> Self {
        Self {
            release: true,
            state_model: StateModel::StaticBss,
            format: WasmOutputFormat::Standalone,
            module_stem: "module".to_string(),
            check_overflow: false,
            check_bounds: false,
            check_transitions: false,
            check_bank: false,
            check_asserts: false,
            check_range: false,
        }
    }
}

#[derive(Debug, Clone)]
pub struct WasmOutput {
    pub variant: Wasm32Variant,
    pub state_model: StateModel,
    pub format: WasmOutputFormat,
    /// Standalone `.wasm` or relocatable `.o` binary bytes.
    pub wasm_bytes: Vec<u8>,
    /// Human-readable WebAssembly text (`.wat`).
    pub wat_text: String,
    /// TypeScript bindings (`.d.ts`).
    pub dts_text: String,
    /// C99 header (`.h`).
    pub c_header: String,
    /// Rust `extern "C"` FFI declarations (`.rs`, for `wasm32-unknown-unknown`).
    pub rust_ffi: String,
    /// Total mutable state size in linear memory (`__aun_ram` / `ctx`).
    pub state_bytes: u32,
    /// Total `.rodata` bytes.
    pub rodata_bytes: u32,
    /// Initial linear memory pages (64 KiB each).
    pub initial_pages: u32,
}

pub(crate) fn wasm_sym(name: &str) -> String {
    name.replace("::", "__")
}

fn is_signed_ty(ty: &IrType) -> bool {
    matches!(
        ty,
        IrType::Int(IntType::I8 | IntType::I16 | IntType::I32)
            | IrType::Fixed {
                base: IntType::I8 | IntType::I16 | IntType::I32,
                ..
            }
    )
}

type PhiCopyMap = HashMap<(BlockId, BlockId), Vec<(ValueId, ValueId, IrType)>>;

pub(crate) struct ModuleCtx<'a> {
    program: &'a IrProgram,
    layout: &'a LayoutWasm,
    state_model: StateModel,
    relocatable: bool,
    types: Vec<FuncType>,
    type_map: HashMap<FuncType, u32>,
    /// Extern fn id -> Wasm func index.
    extern_func_idx: HashMap<u32, u32>,
    /// Defined IrFunction id -> Wasm func index.
    fn_func_idx: HashMap<u32, u32>,
    /// Wasm func index -> linking symbol table index (relocatable mode).
    func_sym_idx: HashMap<u32, u32>,
    /// Data symbol indices in `link_syms` (relocatable mode).
    rodata_sym_idx: Option<u32>,
    ram_sym_idx: Option<u32>,
    /// Function index -> 1-based table slot for indirect calls (`AddrFn`).
    fn_table_slot: HashMap<u32, u32>,
    table_elems: Vec<u32>,
}

impl<'a> ModuleCtx<'a> {
    fn intern_type(&mut self, ft: FuncType) -> u32 {
        if let Some(&idx) = self.type_map.get(&ft) {
            return idx;
        }
        let idx = self.types.len() as u32;
        self.types.push(ft.clone());
        self.type_map.insert(ft, idx);
        idx
    }

    fn fn_wasm_sig(&self, f: &IrFunction) -> FuncType {
        let mut params = Vec::new();
        if self.state_model == StateModel::Context {
            params.push(ValType::I32); // ctx
        }
        let ret_sz = type_size(self.program, &f.ret_ty);
        let is_sret = ret_sz > 4;
        if is_sret {
            params.push(ValType::I32); // sret ptr
        }
        for i in 0..f.param_count {
            let loc = &f.locals[i];
            if matches!(loc.ty, IrType::Slice { .. }) {
                params.push(ValType::I32); // ptr
                params.push(ValType::I32); // len
            } else {
                params.push(ValType::I32);
            }
        }
        let results = if matches!(f.ret_ty, IrType::Unit) || is_sret {
            vec![]
        } else {
            vec![ValType::I32]
        };
        FuncType { params, results }
    }

    fn extern_wasm_sig(&self, ef: &aun_ir::IrExternFn) -> FuncType {
        let mut params = Vec::new();
        for (_, pty, _) in &ef.params {
            if matches!(pty, IrType::Slice { .. }) {
                params.push(ValType::I32);
                params.push(ValType::I32);
            } else {
                params.push(ValType::I32);
            }
        }
        let ret_sz = ef
            .ret
            .as_ref()
            .map(|(ty, _)| type_size(self.program, ty))
            .unwrap_or(0);
        let results = if ret_sz == 0 || ret_sz > 4 {
            vec![]
        } else {
            vec![ValType::I32]
        };
        FuncType { params, results }
    }

    fn fn_ptr_wasm_sig(&self, sig_id: u32) -> FuncType {
        let sig = &self.program.fn_ptr_sigs[sig_id as usize];
        let mut params = Vec::new();
        if self.state_model == StateModel::Context {
            params.push(ValType::I32);
        }
        let ret_sz = sig
            .ret
            .as_ref()
            .map(|(ty, _)| type_size(self.program, ty))
            .unwrap_or(0);
        let is_sret = ret_sz > 4;
        if is_sret {
            params.push(ValType::I32);
        }
        for (pty, _) in &sig.params {
            if matches!(pty, IrType::Slice { .. }) {
                params.push(ValType::I32);
                params.push(ValType::I32);
            } else {
                params.push(ValType::I32);
            }
        }
        let results = if ret_sz == 0 || is_sret {
            vec![]
        } else {
            vec![ValType::I32]
        };
        FuncType { params, results }
    }

    fn intern_table_slot(&mut self, wasm_fn_idx: u32) -> u32 {
        if let Some(&slot) = self.fn_table_slot.get(&wasm_fn_idx) {
            return slot;
        }
        let slot = (self.table_elems.len() + 1) as u32; // 1-based; 0 = null
        self.table_elems.push(wasm_fn_idx);
        self.fn_table_slot.insert(wasm_fn_idx, slot);
        slot
    }

    fn emit_ram_addr(&self, fb: &mut FuncBuilder, ctx_local: Option<u32>, ram_off: u32) {
        match self.state_model {
            StateModel::StaticBss => {
                let abs = self.layout.ram_base + ram_off;
                fb.i32_const_mem_addr(abs, self.ram_sym_idx, ram_off as i32);
            }
            StateModel::Context => {
                fb.local_get(ctx_local.expect("ctx local in Context mode"));
                if ram_off != 0 {
                    fb.i32_const(ram_off as i32);
                    fb.i32_add();
                }
            }
        }
    }

    fn emit_rodata_addr(&self, fb: &mut FuncBuilder, abs_addr: u32) {
        let rel = (abs_addr - self.layout.rodata_base) as i32;
        fb.i32_const_mem_addr(abs_addr, self.rodata_sym_idx, rel);
    }
}

fn emit_mask_extend(fb: &mut FuncBuilder, sz: u16, signed: bool) {
    match (sz, signed) {
        (1, false) => {
            fb.i32_const(0xFF);
            fb.i32_and();
        }
        (1, true) => {
            fb.i32_const(24);
            fb.i32_shl();
            fb.i32_const(24);
            fb.i32_shr_s();
        }
        (2, false) => {
            fb.i32_const(0xFFFF);
            fb.i32_and();
        }
        (2, true) => {
            fb.i32_const(16);
            fb.i32_shl();
            fb.i32_const(16);
            fb.i32_shr_s();
        }
        _ => {}
    }
}

fn emit_load_scalar(fb: &mut FuncBuilder, sz: u16, signed: bool, offset: u32) {
    match (sz, signed) {
        (1, false) => fb.i32_load8_u(offset),
        (1, true) => fb.i32_load8_s(offset),
        (2, false) => fb.i32_load16_u(offset),
        (2, true) => fb.i32_load16_s(offset),
        _ => fb.i32_load(0, offset),
    }
}

fn emit_store_scalar(fb: &mut FuncBuilder, sz: u16, offset: u32) {
    match sz {
        1 => fb.i32_store8(offset),
        2 => fb.i32_store16(offset),
        _ => fb.i32_store(0, offset),
    }
}

pub(crate) fn emit_val_read(
    ctx: &ModuleCtx<'_>,
    fb: &mut FuncBuilder,
    f: &IrFunction,
    locs: &FnLocals,
    v: ValueId,
    sz: u16,
    signed: bool,
) {
    if let Some(&(raw, _)) = locs.fn_consts.get(&v) {
        let imm = match (sz, signed) {
            (1, true) => (raw as i8) as i32,
            (1, false) => (raw as u8) as i32,
            (2, true) => (raw as i16) as i32,
            (2, false) => (raw as u16) as i32,
            _ => raw as i32,
        };
        fb.i32_const(imm);
        return;
    }
    if let Some(&addr) = locs.const_addrs.get(&v) {
        fb.i32_const(addr as i32);
        return;
    }
    if let Some(&l) = locs.val_local.get(&v) {
        fb.local_get(l);
        if !(sz == 1 && !signed && locs.bool_vals.contains(&v)) {
            emit_mask_extend(fb, sz, signed);
        }
    } else {
        let off = ctx.layout.val_offs[&(f.id, v)];
        ctx.emit_ram_addr(fb, locs.ctx_local, off);
        emit_load_scalar(fb, sz, signed, 0);
    }
}

fn emit_val_addr(
    ctx: &ModuleCtx<'_>,
    fb: &mut FuncBuilder,
    f: &IrFunction,
    locs: &FnLocals,
    v: ValueId,
) {
    let off = ctx.layout.val_offs[&(f.id, v)];
    ctx.emit_ram_addr(fb, locs.ctx_local, off);
}

fn emit_slot_addr(
    ctx: &ModuleCtx<'_>,
    fb: &mut FuncBuilder,
    f: &IrFunction,
    locs: &FnLocals,
    slot: SlotId,
) {
    let off = ctx.layout.slot_offs[f.id as usize][slot as usize];
    ctx.emit_ram_addr(fb, locs.ctx_local, off);
}

fn val_size(ctx: &ModuleCtx<'_>, fid: u32, v: ValueId) -> u16 {
    ctx.layout.val_sizes.get(&(fid, v)).copied().unwrap_or(4)
}

fn emit_val_write(
    ctx: &ModuleCtx<'_>,
    fb: &mut FuncBuilder,
    f: &IrFunction,
    locs: &FnLocals,
    dst: ValueId,
    sz: u16,
) {
    if let Some(&l) = locs.val_local.get(&dst) {
        if locs.single_use_vals.contains(&dst) {
            fb.local_set_single_use(l);
        } else {
            fb.local_set(l);
        }
    } else {
        fb.local_set(locs.tmp0);
        emit_val_addr(ctx, fb, f, locs, dst);
        fb.local_get(locs.tmp0);
        emit_store_scalar(fb, sz, 0);
    }
}

fn emit_inst(
    ctx: &ModuleCtx<'_>,
    fb: &mut FuncBuilder,
    f: &IrFunction,
    locs: &FnLocals,
    inst: &IrInst,
) -> Result<(), String> {
    let program = ctx.program;
    match inst {
        IrInst::Phi { .. } | IrInst::CriticalEnter | IrInst::CriticalExit => {}
        IrInst::ConstInt { dst, val, ty } => {
            if locs.fn_consts.contains_key(dst) {
                return Ok(());
            }
            let sz = type_size(program, ty);
            fb.i32_const(*val as i32);
            emit_val_write(ctx, fb, f, locs, *dst, sz);
        }
        IrInst::ConstBool { dst, val } => {
            if locs.fn_consts.contains_key(dst) {
                return Ok(());
            }
            fb.i32_const(i32::from(*val));
            emit_val_write(ctx, fb, f, locs, *dst, 1);
        }
        IrInst::LoadLocal { dst, slot, ty } => {
            let sz = type_size(program, ty);
            if let Some(&sl) = locs.slot_local.get(slot) {
                fb.local_get(sl);
                emit_mask_extend(fb, sz, is_signed_ty(ty));
                emit_val_write(ctx, fb, f, locs, *dst, sz);
            } else if is_scalar_i32_ty(program, ty) {
                emit_slot_addr(ctx, fb, f, locs, *slot);
                emit_load_scalar(fb, sz, is_signed_ty(ty), 0);
                emit_val_write(ctx, fb, f, locs, *dst, sz);
            } else if sz > 0 {
                emit_val_addr(ctx, fb, f, locs, *dst);
                fb.local_set(locs.tmp0);
                emit_slot_addr(ctx, fb, f, locs, *slot);
                fb.local_set(locs.tmp1);
                emit_copy_bytes_locals(fb, locs.tmp0, locs.tmp1, locs.tmp2, sz as u32);
            }
        }
        IrInst::StoreLocal { slot, val, ty } => {
            let sz = type_size(program, ty);
            if let Some(&sl) = locs.slot_local.get(slot) {
                emit_val_read(ctx, fb, f, locs, *val, sz, is_signed_ty(ty));
                fb.local_set(sl);
            } else if is_scalar_i32_ty(program, ty) {
                emit_slot_addr(ctx, fb, f, locs, *slot);
                emit_val_read(ctx, fb, f, locs, *val, sz, false);
                emit_store_scalar(fb, sz, 0);
            } else if sz > 0 {
                emit_slot_addr(ctx, fb, f, locs, *slot);
                fb.local_set(locs.tmp0);
                emit_val_addr(ctx, fb, f, locs, *val);
                fb.local_set(locs.tmp1);
                emit_copy_bytes_locals(fb, locs.tmp0, locs.tmp1, locs.tmp2, sz as u32);
            }
        }
        IrInst::AddrLocal { dst, slot } => {
            emit_slot_addr(ctx, fb, f, locs, *slot);
            emit_val_write(ctx, fb, f, locs, *dst, 4);
        }
        IrInst::AddrGlobal { dst, global } => {
            if locs.const_addrs.contains_key(dst) {
                return Ok(());
            }
            match ctx.layout.global_locs[&(*global as usize)] {
                GlobalLoc::RoData(addr) => ctx.emit_rodata_addr(fb, addr),
                GlobalLoc::Ram(off) => ctx.emit_ram_addr(fb, locs.ctx_local, off),
                GlobalLoc::Fixed(addr) => fb.i32_const(addr as i32),
            }
            emit_val_write(ctx, fb, f, locs, *dst, 4);
        }
        IrInst::AddrFn { dst, target } => {
            let wasm_idx = match target {
                IrFnTarget::Fn(fid) => ctx.fn_func_idx[fid],
                IrFnTarget::Extern(eid) => ctx.extern_func_idx[eid],
            };
            let slot = ctx.fn_table_slot[&wasm_idx];
            let sym_idx = ctx.func_sym_idx.get(&wasm_idx).copied();
            fb.i32_const_table_idx(slot, sym_idx);
            emit_val_write(ctx, fb, f, locs, *dst, 4);
        }
        IrInst::FieldAddr {
            dst,
            base,
            byte_offset,
        } => {
            if locs.const_addrs.contains_key(dst) {
                return Ok(());
            }
            emit_val_read(ctx, fb, f, locs, *base, 4, false);
            if *byte_offset != 0 {
                fb.i32_const(*byte_offset as i32);
                fb.i32_add();
            }
            emit_val_write(ctx, fb, f, locs, *dst, 4);
        }
        IrInst::IndexAddr {
            dst,
            base,
            index,
            elem_size,
            ..
        } => {
            emit_val_read(ctx, fb, f, locs, *base, 4, false);
            let idx_sz = val_size(ctx, f.id, *index);
            emit_val_read(ctx, fb, f, locs, *index, idx_sz, false);
            if *elem_size > 1 {
                if elem_size.is_power_of_two() {
                    fb.i32_const(elem_size.trailing_zeros() as i32);
                    fb.i32_shl();
                } else {
                    fb.i32_const(*elem_size as i32);
                    fb.i32_mul();
                }
            }
            fb.i32_add();
            emit_val_write(ctx, fb, f, locs, *dst, 4);
        }
        IrInst::LoadPtr { dst, addr, ty, .. } => {
            let sz = type_size(program, ty);
            if is_scalar_i32_ty(program, ty) {
                if let Some(&abs) = locs.const_addrs.get(addr) {
                    fb.i32_const(0);
                    emit_load_scalar(fb, sz, is_signed_ty(ty), abs);
                } else {
                    emit_val_read(ctx, fb, f, locs, *addr, 4, false);
                    emit_load_scalar(fb, sz, is_signed_ty(ty), 0);
                }
                emit_val_write(ctx, fb, f, locs, *dst, sz);
            } else if sz > 0 {
                emit_val_addr(ctx, fb, f, locs, *dst);
                fb.local_set(locs.tmp0);
                emit_val_read(ctx, fb, f, locs, *addr, 4, false);
                fb.local_set(locs.tmp1);
                emit_copy_bytes_locals(fb, locs.tmp0, locs.tmp1, locs.tmp2, sz as u32);
            }
        }
        IrInst::StorePtr { addr, val, ty, .. } => {
            let sz = type_size(program, ty);
            if is_scalar_i32_ty(program, ty) {
                if let Some(&abs) = locs.const_addrs.get(addr) {
                    fb.i32_const(0);
                    emit_val_read(ctx, fb, f, locs, *val, sz, false);
                    emit_store_scalar(fb, sz, abs);
                } else {
                    emit_val_read(ctx, fb, f, locs, *addr, 4, false);
                    emit_val_read(ctx, fb, f, locs, *val, sz, false);
                    emit_store_scalar(fb, sz, 0);
                }
            } else if sz > 0 {
                emit_val_read(ctx, fb, f, locs, *addr, 4, false);
                fb.local_set(locs.tmp0);
                emit_val_addr(ctx, fb, f, locs, *val);
                fb.local_set(locs.tmp1);
                emit_copy_bytes_locals(fb, locs.tmp0, locs.tmp1, locs.tmp2, sz as u32);
            }
        }
        IrInst::MemCopy {
            dst_addr,
            src_addr,
            len,
        } => {
            emit_val_read(ctx, fb, f, locs, *dst_addr, 4, false);
            fb.local_set(locs.tmp0);
            emit_val_read(ctx, fb, f, locs, *src_addr, 4, false);
            fb.local_set(locs.tmp1);
            emit_copy_bytes_locals(fb, locs.tmp0, locs.tmp1, locs.tmp2, *len as u32);
        }
        IrInst::MemSet { dst_addr, val, len } => {
            let l = *len as u32;
            emit_val_read(ctx, fb, f, locs, *dst_addr, 4, false);
            fb.local_set(locs.tmp0);
            emit_val_read(ctx, fb, f, locs, *val, 1, false);
            fb.local_set(locs.tmp1);
            if let Some(v128_l) = locs.tmp_v128 {
                crate::simd::emit_memset_simd(fb, locs.tmp0, locs.tmp1, locs.tmp2, v128_l, l);
                return Ok(());
            }
            fb.i32_const(l as i32);
            fb.local_set(locs.tmp2);
            fb.block_void();
            fb.loop_void();
            fb.local_get(locs.tmp2);
            fb.i32_eqz();
            fb.br_if(1);
            fb.local_get(locs.tmp0);
            fb.local_get(locs.tmp1);
            fb.i32_store8(0);
            fb.local_get(locs.tmp0);
            fb.i32_const(1);
            fb.i32_add();
            fb.local_set(locs.tmp0);
            fb.local_get(locs.tmp2);
            fb.i32_const(1);
            fb.i32_sub();
            fb.local_set(locs.tmp2);
            fb.br(0);
            fb.end();
            fb.end();
        }
        IrInst::SlicePtr { dst, slice, .. } => {
            emit_val_addr(ctx, fb, f, locs, *slice);
            fb.i32_load(0, 0);
            emit_val_write(ctx, fb, f, locs, *dst, 4);
        }
        IrInst::SliceLen { dst, slice, .. } => {
            emit_val_addr(ctx, fb, f, locs, *slice);
            fb.i32_load(0, 4);
            emit_val_write(ctx, fb, f, locs, *dst, 4);
        }
        IrInst::FixedInt {
            dst,
            val,
            base,
            frac_bits,
        } => {
            let sz = base.byte_size();
            let signed = matches!(base, IntType::I8 | IntType::I16 | IntType::I32);
            emit_val_read(ctx, fb, f, locs, *val, sz, signed);
            if *frac_bits > 0 {
                fb.i32_const(i32::from(*frac_bits));
                if signed {
                    fb.i32_shr_s();
                } else {
                    fb.i32_shr_u();
                }
            }
            emit_mask_extend(fb, sz, signed);
            emit_val_write(ctx, fb, f, locs, *dst, sz);
        }
        IrInst::Cast {
            dst,
            val,
            from_ty,
            to_ty,
        } => {
            let fsz = type_size(program, from_ty);
            let tsz = type_size(program, to_ty);
            emit_val_read(ctx, fb, f, locs, *val, fsz, is_signed_ty(from_ty));
            if matches!(to_ty, IrType::Bool) {
                fb.i32_const(0);
                fb.i32_ne();
            } else {
                emit_mask_extend(fb, tsz, is_signed_ty(to_ty));
            }
            emit_val_write(ctx, fb, f, locs, *dst, tsz);
        }
        IrInst::UnOp {
            dst, op, ty, val, ..
        } => {
            let sz = type_size(program, ty);
            let signed = is_signed_ty(ty);
            match op {
                IrUnOp::Neg => {
                    fb.i32_const(0);
                    emit_val_read(ctx, fb, f, locs, *val, sz, signed);
                    fb.i32_sub();
                    emit_mask_extend(fb, sz, signed);
                }
                IrUnOp::Not => {
                    if matches!(ty, IrType::Bool) {
                        emit_val_read(ctx, fb, f, locs, *val, 1, false);
                        fb.i32_eqz();
                    } else {
                        emit_val_read(ctx, fb, f, locs, *val, sz, false);
                        fb.i32_const(-1);
                        fb.i32_xor();
                        emit_mask_extend(fb, sz, signed);
                    }
                }
            }
            emit_val_write(ctx, fb, f, locs, *dst, sz);
        }
        IrInst::BinOp {
            dst,
            op,
            ty,
            lhs,
            rhs,
            ..
        } => {
            emit_binop(ctx, fb, f, locs, *dst, *op, ty, *lhs, *rhs);
        }
        IrInst::Call {
            dst, func, args, ..
        } => {
            let callee = &program.functions[*func as usize];
            let ret_sz = type_size(program, &callee.ret_ty);
            let is_sret = ret_sz > 4;
            if let Some(cl) = locs.ctx_local {
                fb.local_get(cl);
            }
            if is_sret {
                if let Some(d) = dst {
                    emit_val_addr(ctx, fb, f, locs, *d);
                } else {
                    fb.i32_const(0);
                }
            }
            for (i, &arg) in args.iter().enumerate() {
                let pty = &callee.locals[i].ty;
                let psz = type_size(program, pty);
                if matches!(pty, IrType::Slice { .. }) {
                    emit_val_addr(ctx, fb, f, locs, arg);
                    fb.local_tee(locs.tmp0);
                    fb.i32_load(0, 0);
                    fb.local_get(locs.tmp0);
                    fb.i32_load(0, 4);
                } else if is_scalar_i32_ty(program, pty) {
                    emit_val_read(ctx, fb, f, locs, arg, psz, is_signed_ty(pty));
                } else {
                    emit_val_addr(ctx, fb, f, locs, arg);
                }
            }
            let wasm_idx = ctx.fn_func_idx[func];
            let sym_idx = ctx.func_sym_idx.get(&wasm_idx).copied();
            fb.call(wasm_idx, sym_idx);
            if !matches!(callee.ret_ty, IrType::Unit) && !is_sret {
                if let Some(d) = dst {
                    emit_val_write(ctx, fb, f, locs, *d, ret_sz);
                } else {
                    fb.drop_val();
                }
            }
        }
        IrInst::ExternCall {
            dst,
            extern_fn,
            args,
        } => {
            let ef = &program.externs[*extern_fn as usize];
            let ret_sz = ef
                .ret
                .as_ref()
                .map(|(ty, _)| type_size(program, ty))
                .unwrap_or(0);
            for (i, &arg) in args.iter().enumerate() {
                let pty = &ef.params[i].1;
                let psz = type_size(program, pty);
                if matches!(pty, IrType::Slice { .. }) {
                    emit_val_addr(ctx, fb, f, locs, arg);
                    fb.local_tee(locs.tmp0);
                    fb.i32_load(0, 0);
                    fb.local_get(locs.tmp0);
                    fb.i32_load(0, 4);
                } else if is_scalar_i32_ty(program, pty) {
                    emit_val_read(ctx, fb, f, locs, arg, psz, is_signed_ty(pty));
                } else {
                    emit_val_addr(ctx, fb, f, locs, arg);
                }
            }
            let wasm_idx = ctx.extern_func_idx[extern_fn];
            let sym_idx = ctx.func_sym_idx.get(&wasm_idx).copied();
            fb.call(wasm_idx, sym_idx);
            if ret_sz > 0 && ret_sz <= 4 {
                if let Some(d) = dst {
                    emit_val_write(ctx, fb, f, locs, *d, ret_sz);
                } else {
                    fb.drop_val();
                }
            }
        }
        IrInst::CallIndirect {
            dst,
            addr,
            args,
            sig,
        } => {
            let ret_sz = sig
                .and_then(|sid| program.fn_ptr_sigs.get(sid as usize))
                .and_then(|s| s.ret.as_ref())
                .map(|(ty, _)| type_size(program, ty))
                .unwrap_or(0);
            let is_sret = ret_sz > 4;
            if let Some(cl) = locs.ctx_local {
                fb.local_get(cl);
            }
            if is_sret {
                if let Some(d) = dst {
                    emit_val_addr(ctx, fb, f, locs, *d);
                } else {
                    fb.i32_const(0);
                }
            }
            for &(arg, ref pty) in args {
                let psz = type_size(program, pty);
                if matches!(pty, IrType::Slice { .. }) {
                    emit_val_addr(ctx, fb, f, locs, arg);
                    fb.local_tee(locs.tmp0);
                    fb.i32_load(0, 0);
                    fb.local_get(locs.tmp0);
                    fb.i32_load(0, 4);
                } else if is_scalar_i32_ty(program, pty) {
                    emit_val_read(ctx, fb, f, locs, arg, psz, is_signed_ty(pty));
                } else {
                    emit_val_addr(ctx, fb, f, locs, arg);
                }
            }
            emit_val_read(ctx, fb, f, locs, *addr, 4, false);
            let ft = if let Some(sid) = sig {
                ctx.fn_ptr_wasm_sig(*sid)
            } else {
                let mut params = Vec::new();
                if ctx.state_model == StateModel::Context {
                    params.push(ValType::I32);
                }
                if is_sret {
                    params.push(ValType::I32);
                }
                for (_, pty) in args {
                    if matches!(pty, IrType::Slice { .. }) {
                        params.push(ValType::I32);
                        params.push(ValType::I32);
                    } else {
                        params.push(ValType::I32);
                    }
                }
                FuncType {
                    params,
                    results: vec![],
                }
            };
            let tidx = ctx.type_map[&ft];
            fb.call_indirect(tidx);
            if ret_sz > 0 && !is_sret {
                if let Some(d) = dst {
                    emit_val_write(ctx, fb, f, locs, *d, ret_sz);
                } else {
                    fb.drop_val();
                }
            }
        }
        IrInst::StateTransition {
            machine_id,
            machine_addr,
            to_state,
            field_vals,
            ..
        } => {
            let mdef = &program.machines[*machine_id as usize];
            // Invoke `on_exit` hook for the current state (if any state defines one).
            let exit_hooks: Vec<(u8, u32)> = mdef
                .states
                .iter()
                .filter_map(|st| st.on_exit.map(|fn_id| (st.id, fn_id)))
                .collect();
            if !exit_hooks.is_empty() {
                emit_val_read(ctx, fb, f, locs, *machine_addr, 4, false);
                fb.i32_load8_u(mdef.tag_offset as u32);
                fb.local_set(locs.tmp3);
                fb.block_void();
                for (st_id, exit_fn) in exit_hooks {
                    fb.local_get(locs.tmp3);
                    fb.i32_const(i32::from(st_id));
                    fb.i32_eq();
                    fb.if_void();
                    if let Some(cl) = locs.ctx_local {
                        fb.local_get(cl);
                    }
                    emit_val_read(ctx, fb, f, locs, *machine_addr, 4, false);
                    let wasm_idx = ctx.fn_func_idx[&exit_fn];
                    let sym_idx = ctx.func_sym_idx.get(&wasm_idx).copied();
                    fb.call(wasm_idx, sym_idx);
                    fb.br(1);
                    fb.end();
                }
                fb.end();
            }

            // Write new state tag and payload fields.
            emit_val_read(ctx, fb, f, locs, *machine_addr, 4, false);
            fb.i32_const(i32::from(*to_state));
            fb.i32_store8(mdef.tag_offset as u32);
            for &(off, fv, ref fty) in field_vals {
                let fsz = type_size(program, fty);
                let total_off = (mdef.payload_offset + off) as u32;
                if is_scalar_i32_ty(program, fty) {
                    emit_val_read(ctx, fb, f, locs, *machine_addr, 4, false);
                    emit_val_read(ctx, fb, f, locs, fv, fsz, false);
                    emit_store_scalar(fb, fsz, total_off);
                } else if fsz > 0 {
                    emit_val_read(ctx, fb, f, locs, *machine_addr, 4, false);
                    if total_off != 0 {
                        fb.i32_const(total_off as i32);
                        fb.i32_add();
                    }
                    fb.local_set(locs.tmp0);
                    emit_val_addr(ctx, fb, f, locs, fv);
                    fb.local_set(locs.tmp1);
                    emit_copy_bytes_locals(fb, locs.tmp0, locs.tmp1, locs.tmp2, fsz as u32);
                }
            }

            // Invoke `on_enter` hook for the target state (if defined).
            if let Some(enter_fn) = mdef
                .states
                .get(*to_state as usize)
                .and_then(|st| st.on_enter)
            {
                if let Some(cl) = locs.ctx_local {
                    fb.local_get(cl);
                }
                emit_val_read(ctx, fb, f, locs, *machine_addr, 4, false);
                let wasm_idx = ctx.fn_func_idx[&enter_fn];
                let sym_idx = ctx.func_sym_idx.get(&wasm_idx).copied();
                fb.call(wasm_idx, sym_idx);
            }
        }
        IrInst::StateDispatch {
            dst,
            machine_id,
            machine_addr,
            method,
            args,
        } => {
            let mdef = &program.machines[*machine_id as usize];
            emit_val_read(ctx, fb, f, locs, *machine_addr, 4, false);
            fb.i32_load8_u(mdef.tag_offset as u32);
            fb.local_set(locs.tmp3);

            let mut entries: Vec<(u8, u32)> = Vec::new();
            for st in &mdef.states {
                if let Some(&fid) = st.methods.get(method) {
                    entries.push((st.id, fid));
                }
            }
            fb.block_void();
            for (sid, cfid) in entries {
                fb.local_get(locs.tmp3);
                fb.i32_const(i32::from(sid));
                fb.i32_eq();
                fb.if_void();
                let callee = &program.functions[cfid as usize];
                let ret_sz = type_size(program, &callee.ret_ty);
                let is_sret = ret_sz > 4;
                if let Some(cl) = locs.ctx_local {
                    fb.local_get(cl);
                }
                if is_sret {
                    if let Some(d) = dst {
                        emit_val_addr(ctx, fb, f, locs, *d);
                    } else {
                        fb.i32_const(0);
                    }
                }
                emit_val_read(ctx, fb, f, locs, *machine_addr, 4, false);
                for (i, &arg) in args.iter().enumerate() {
                    let pty = &callee.locals[i + 1].ty;
                    let psz = type_size(program, pty);
                    if matches!(pty, IrType::Slice { .. }) {
                        emit_val_addr(ctx, fb, f, locs, arg);
                        fb.local_tee(locs.tmp0);
                        fb.i32_load(0, 0);
                        fb.local_get(locs.tmp0);
                        fb.i32_load(0, 4);
                    } else if is_scalar_i32_ty(program, pty) {
                        emit_val_read(ctx, fb, f, locs, arg, psz, is_signed_ty(pty));
                    } else {
                        emit_val_addr(ctx, fb, f, locs, arg);
                    }
                }
                let wasm_idx = ctx.fn_func_idx[&cfid];
                let sym_idx = ctx.func_sym_idx.get(&wasm_idx).copied();
                fb.call(wasm_idx, sym_idx);
                if !matches!(callee.ret_ty, IrType::Unit) && !is_sret {
                    if let Some(d) = dst {
                        emit_val_write(ctx, fb, f, locs, *d, ret_sz);
                    } else {
                        fb.drop_val();
                    }
                }
                fb.br(1);
                fb.end();
            }
            fb.end();
        }
        IrInst::Assert { cond, .. } | IrInst::Check { cond, .. } => {
            emit_val_read(ctx, fb, f, locs, *cond, 1, false);
            fb.i32_eqz();
            fb.if_void();
            fb.unreachable();
            fb.end();
        }
        IrInst::Panic { .. } => {
            fb.unreachable();
        }
        IrInst::MemFill {
            dst_addr,
            elem_size,
            count,
        } => {
            let esz = *elem_size as u32;
            let cnt = *count as u32;
            if esz > 0 && cnt > 1 {
                // Element 0 is already at dst_addr; replicate to elements 1..cnt.
                emit_val_read(ctx, fb, f, locs, *dst_addr, 4, false);
                fb.local_set(locs.tmp1);
                if let Some(v128_l) = locs.tmp_v128
                    && crate::simd::try_emit_memfill_simd(
                        fb, locs.tmp0, locs.tmp1, locs.tmp2, v128_l, esz, cnt,
                    )
                {
                    return Ok(());
                }
                fb.local_get(locs.tmp1);
                fb.i32_const(esz as i32);
                fb.i32_add();
                fb.local_set(locs.tmp0);
                fb.i32_const((cnt - 1) as i32);
                fb.local_set(locs.tmp2);
                fb.block_void();
                fb.loop_void();
                fb.local_get(locs.tmp2);
                fb.i32_eqz();
                fb.br_if(1);
                let mut off = 0u32;
                while off < esz {
                    fb.local_get(locs.tmp0);
                    fb.local_get(locs.tmp1);
                    fb.i32_load8_u(off);
                    fb.i32_store8(off);
                    off += 1;
                }
                fb.local_get(locs.tmp0);
                fb.i32_const(esz as i32);
                fb.i32_add();
                fb.local_set(locs.tmp0);
                fb.local_get(locs.tmp2);
                fb.i32_const(1);
                fb.i32_sub();
                fb.local_set(locs.tmp2);
                fb.br(0);
                fb.end();
                fb.end();
            }
        }
        IrInst::Select {
            dst,
            ty,
            cond,
            true_val,
            false_val,
        } => {
            let sz = type_size(program, ty);
            let signed = is_signed_ty(ty);
            emit_val_read(ctx, fb, f, locs, *true_val, sz, signed);
            emit_val_read(ctx, fb, f, locs, *false_val, sz, signed);
            emit_val_read(ctx, fb, f, locs, *cond, 1, false);
            fb.select();
            emit_val_write(ctx, fb, f, locs, *dst, sz);
        }
        IrInst::MakeSlice { dst, ptr, len, .. } => {
            emit_val_addr(ctx, fb, f, locs, *dst);
            fb.local_tee(locs.tmp0);
            emit_val_read(ctx, fb, f, locs, *ptr, 4, false);
            fb.i32_store(0, 0);
            fb.local_get(locs.tmp0);
            emit_val_read(ctx, fb, f, locs, *len, 4, false);
            fb.i32_store(0, 4);
        }
        IrInst::PoolAlloc {
            dst,
            pool_addr,
            init_addr,
            elem_size,
            capacity,
        } => {
            let esz = *elem_size as u32;
            let cap = *capacity as u32;
            let bitmap_off = esz * cap;
            // tmp3 = found handle (0xFF = none), tmp2 = loop idx (0..cap)
            fb.i32_const(0xFF);
            fb.local_set(locs.tmp3);
            fb.i32_const(0);
            fb.local_set(locs.tmp2);
            fb.block_void();
            fb.loop_void();
            fb.local_get(locs.tmp2);
            fb.i32_const(cap as i32);
            fb.i32_ge_u();
            fb.br_if(1);
            // byte_addr = pool_addr + bitmap_off + (idx >> 3)
            emit_val_read(ctx, fb, f, locs, *pool_addr, 4, false);
            fb.i32_const(bitmap_off as i32);
            fb.i32_add();
            fb.local_get(locs.tmp2);
            fb.i32_const(3);
            fb.i32_shr_u();
            fb.i32_add();
            fb.local_tee(locs.tmp0);
            fb.i32_load8_u(0);
            // bit = 1 << (idx & 7)
            fb.i32_const(1);
            fb.local_get(locs.tmp2);
            fb.i32_const(7);
            fb.i32_and();
            fb.i32_shl();
            fb.local_tee(locs.tmp1);
            fb.i32_and();
            fb.i32_eqz();
            fb.if_void();
            // Mark bit set: mem[tmp0] |= tmp1
            fb.local_get(locs.tmp0);
            fb.local_get(locs.tmp0);
            fb.i32_load8_u(0);
            fb.local_get(locs.tmp1);
            fb.i32_or();
            fb.i32_store8(0);
            // Copy init_addr -> pool_addr + idx * esz
            emit_val_read(ctx, fb, f, locs, *pool_addr, 4, false);
            fb.local_get(locs.tmp2);
            if esz > 1 {
                fb.i32_const(esz as i32);
                fb.i32_mul();
            }
            fb.i32_add();
            fb.local_set(locs.tmp0);
            emit_val_read(ctx, fb, f, locs, *init_addr, 4, false);
            fb.local_set(locs.tmp1);
            // Save found handle before reusing tmp2 as copy counter.
            fb.local_get(locs.tmp2);
            fb.local_set(locs.tmp3);
            emit_copy_bytes_locals(fb, locs.tmp0, locs.tmp1, locs.tmp2, esz);
            fb.br(2);
            fb.end();
            fb.local_get(locs.tmp2);
            fb.i32_const(1);
            fb.i32_add();
            fb.local_set(locs.tmp2);
            fb.br(0);
            fb.end();
            fb.end();
            fb.local_get(locs.tmp3);
            emit_val_write(ctx, fb, f, locs, *dst, 1);
        }
        IrInst::PoolFree {
            pool_addr,
            handle,
            elem_size,
            capacity,
            ..
        } => {
            let bitmap_off = (*elem_size as u32) * (*capacity as u32);
            emit_val_read(ctx, fb, f, locs, *handle, 1, false);
            fb.local_tee(locs.tmp2);
            fb.i32_const(*capacity as i32);
            fb.i32_lt_u();
            fb.if_void();
            emit_val_read(ctx, fb, f, locs, *pool_addr, 4, false);
            fb.i32_const(bitmap_off as i32);
            fb.i32_add();
            fb.local_get(locs.tmp2);
            fb.i32_const(3);
            fb.i32_shr_u();
            fb.i32_add();
            fb.local_tee(locs.tmp0);
            fb.local_get(locs.tmp0);
            fb.i32_load8_u(0);
            fb.i32_const(1);
            fb.local_get(locs.tmp2);
            fb.i32_const(7);
            fb.i32_and();
            fb.i32_shl();
            fb.i32_const(-1);
            fb.i32_xor();
            fb.i32_and();
            fb.i32_store8(0);
            fb.end();
        }
        IrInst::PoolElemAddr {
            dst,
            pool_addr,
            handle,
            elem_size,
            ..
        } => {
            let esz = *elem_size as u32;
            emit_val_read(ctx, fb, f, locs, *pool_addr, 4, false);
            emit_val_read(ctx, fb, f, locs, *handle, 1, false);
            if esz > 1 {
                fb.i32_const(esz as i32);
                fb.i32_mul();
            }
            fb.i32_add();
            emit_val_write(ctx, fb, f, locs, *dst, 4);
        }
        IrInst::QueuePush {
            dst,
            queue_addr,
            val,
            elem_ty,
            capacity,
        } => {
            let esz = type_size(program, elem_ty) as u32;
            let cap = *capacity as u32;
            let mask = (cap - 1) as i32;
            let head_off = esz * cap;
            // tmp0 = head_addr, tmp1 = tail, tmp2 = next_tail, tmp3 = result (0 or 1)
            emit_val_read(ctx, fb, f, locs, *queue_addr, 4, false);
            fb.i32_const(head_off as i32);
            fb.i32_add();
            fb.local_set(locs.tmp0);
            fb.local_get(locs.tmp0);
            fb.i32_load8_u(1); // tail
            fb.local_tee(locs.tmp1);
            fb.i32_const(1);
            fb.i32_add();
            fb.i32_const(mask);
            fb.i32_and();
            fb.local_tee(locs.tmp2); // next_tail
            fb.local_get(locs.tmp0);
            fb.i32_load8_u(0); // head
            fb.i32_eq();
            fb.if_void();
            fb.i32_const(0);
            fb.local_set(locs.tmp3);
            fb.else_();
            // Store element at queue_addr + tail * esz
            emit_val_read(ctx, fb, f, locs, *queue_addr, 4, false);
            fb.local_get(locs.tmp1);
            if esz > 1 {
                fb.i32_const(esz as i32);
                fb.i32_mul();
            }
            fb.i32_add();
            if is_scalar_i32_ty(program, elem_ty) {
                emit_val_read(ctx, fb, f, locs, *val, esz as u16, false);
                emit_store_scalar(fb, esz as u16, 0);
            } else {
                fb.local_set(locs.tmp1);
                emit_val_read(ctx, fb, f, locs, *val, 4, false);
                fb.local_set(locs.tmp3);
                let mut off = 0u32;
                while off < esz {
                    fb.local_get(locs.tmp1);
                    fb.local_get(locs.tmp3);
                    fb.i32_load8_u(off);
                    fb.i32_store8(off);
                    off += 1;
                }
            }
            // Write next_tail to head_addr + 1
            fb.local_get(locs.tmp0);
            fb.local_get(locs.tmp2);
            fb.i32_store8(1);
            fb.i32_const(1);
            fb.local_set(locs.tmp3);
            fb.end();
            fb.local_get(locs.tmp3);
            emit_val_write(ctx, fb, f, locs, *dst, 1);
        }
        IrInst::QueuePop {
            dst,
            queue_addr,
            out_addr,
            elem_size,
            capacity,
        } => {
            let esz = *elem_size as u32;
            let cap = *capacity as u32;
            let mask = (cap - 1) as i32;
            let head_off = esz * cap;
            emit_val_read(ctx, fb, f, locs, *queue_addr, 4, false);
            fb.i32_const(head_off as i32);
            fb.i32_add();
            fb.local_set(locs.tmp0);
            fb.local_get(locs.tmp0);
            fb.i32_load8_u(0); // head
            fb.local_tee(locs.tmp1);
            fb.local_get(locs.tmp0);
            fb.i32_load8_u(1); // tail
            fb.i32_eq();
            fb.if_void();
            fb.i32_const(0);
            fb.local_set(locs.tmp3);
            fb.else_();
            // Copy queue_addr + head * esz -> out_addr
            emit_val_read(ctx, fb, f, locs, *out_addr, 4, false);
            fb.local_set(locs.tmp2);
            emit_val_read(ctx, fb, f, locs, *queue_addr, 4, false);
            fb.local_get(locs.tmp1);
            if esz > 1 {
                fb.i32_const(esz as i32);
                fb.i32_mul();
            }
            fb.i32_add();
            fb.local_set(locs.tmp3);
            let mut off = 0u32;
            while off < esz {
                fb.local_get(locs.tmp2);
                fb.local_get(locs.tmp3);
                fb.i32_load8_u(off);
                fb.i32_store8(off);
                off += 1;
            }
            // head = (head + 1) & mask
            fb.local_get(locs.tmp0);
            fb.local_get(locs.tmp1);
            fb.i32_const(1);
            fb.i32_add();
            fb.i32_const(mask);
            fb.i32_and();
            fb.i32_store8(0);
            fb.i32_const(1);
            fb.local_set(locs.tmp3);
            fb.end();
            fb.local_get(locs.tmp3);
            emit_val_write(ctx, fb, f, locs, *dst, 1);
        }
        IrInst::QueueIsEmpty {
            dst,
            queue_addr,
            elem_size,
            capacity,
        } => {
            let head_off = (*elem_size as u32) * (*capacity as u32);
            emit_val_read(ctx, fb, f, locs, *queue_addr, 4, false);
            fb.i32_const(head_off as i32);
            fb.i32_add();
            fb.local_tee(locs.tmp0);
            fb.i32_load8_u(0);
            fb.local_get(locs.tmp0);
            fb.i32_load8_u(1);
            fb.i32_eq();
            emit_val_write(ctx, fb, f, locs, *dst, 1);
        }
        IrInst::QueueLen {
            dst,
            queue_addr,
            elem_size,
            capacity,
        } => {
            let head_off = (*elem_size as u32) * (*capacity as u32);
            let mask = (*capacity as i32) - 1;
            emit_val_read(ctx, fb, f, locs, *queue_addr, 4, false);
            fb.i32_const(head_off as i32);
            fb.i32_add();
            fb.local_tee(locs.tmp0);
            fb.i32_load8_u(1); // tail
            fb.local_get(locs.tmp0);
            fb.i32_load8_u(0); // head
            fb.i32_sub();
            fb.i32_const(mask);
            fb.i32_and();
            emit_val_write(ctx, fb, f, locs, *dst, 1);
        }
        other => {
            return Err(format!(
                "wasm32 backend: unsupported IR instruction {other:?}"
            ));
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn emit_binop(
    ctx: &ModuleCtx<'_>,
    fb: &mut FuncBuilder,
    f: &IrFunction,
    locs: &FnLocals,
    dst: ValueId,
    op: IrBinOp,
    ty: &IrType,
    lhs: ValueId,
    rhs: ValueId,
) {
    let program = ctx.program;
    let sz = type_size(program, ty);
    let signed = is_signed_ty(ty);
    let frac_bits = match ty {
        IrType::Fixed { frac_bits, .. } => *frac_bits,
        _ => 0,
    };

    match op {
        IrBinOp::Add | IrBinOp::Sub | IrBinOp::BitAnd | IrBinOp::BitOr | IrBinOp::BitXor => {
            emit_val_read(ctx, fb, f, locs, lhs, sz, signed);
            emit_val_read(ctx, fb, f, locs, rhs, sz, signed);
            match op {
                IrBinOp::Add => fb.i32_add(),
                IrBinOp::Sub => fb.i32_sub(),
                IrBinOp::BitAnd => fb.i32_and(),
                IrBinOp::BitOr => fb.i32_or(),
                _ => fb.i32_xor(),
            }
            emit_mask_extend(fb, sz, signed);
            emit_val_write(ctx, fb, f, locs, dst, sz);
        }
        IrBinOp::Shl | IrBinOp::Shr => {
            let r_sz = val_size(ctx, f.id, rhs);
            let mask = match sz {
                1 => 7,
                2 => 15,
                _ => 31,
            };
            emit_val_read(ctx, fb, f, locs, lhs, sz, signed);
            emit_val_read(ctx, fb, f, locs, rhs, r_sz, false);
            // Wasm `i32.shl`/`shr_s`/`shr_u` already mask the shift amount modulo 32 (#383).
            let need_mask = mask != 31
                && !locs
                    .fn_consts
                    .get(&rhs)
                    .is_some_and(|&(c, _)| (c as i32) >= 0 && (c as i32) <= mask);
            if need_mask {
                fb.i32_const(mask);
                fb.i32_and();
            }
            if op == IrBinOp::Shl {
                fb.i32_shl();
            } else if signed {
                fb.i32_shr_s();
            } else {
                fb.i32_shr_u();
            }
            emit_mask_extend(fb, sz, signed);
            emit_val_write(ctx, fb, f, locs, dst, sz);
        }
        IrBinOp::Mul | IrBinOp::MulFixedTrunc => {
            if frac_bits == 0 {
                emit_val_read(ctx, fb, f, locs, lhs, sz, signed);
                emit_val_read(ctx, fb, f, locs, rhs, sz, signed);
                fb.i32_mul();
                emit_mask_extend(fb, sz, signed);
            } else {
                // Native 64-bit fixed-point multiply via Wasm `i64` (#284).
                emit_val_read(ctx, fb, f, locs, lhs, sz, signed);
                if signed {
                    fb.i64_extend_i32_s();
                } else {
                    fb.i64_extend_i32_u();
                }
                emit_val_read(ctx, fb, f, locs, rhs, sz, signed);
                if signed {
                    fb.i64_extend_i32_s();
                } else {
                    fb.i64_extend_i32_u();
                }
                fb.i64_mul();
                if signed && op == IrBinOp::MulFixedTrunc {
                    fb.local_set(locs.tmp64);
                    fb.local_get(locs.tmp64);
                    fb.i64_const(0);
                    fb.i64_lt_s();
                    fb.if_i32();
                    fb.i64_const(0);
                    fb.i64_const(0);
                    fb.local_get(locs.tmp64);
                    fb.i64_sub();
                    fb.i64_const(i64::from(frac_bits));
                    fb.i64_shr_u();
                    fb.i64_sub();
                    fb.i32_wrap_i64();
                    fb.else_();
                    fb.local_get(locs.tmp64);
                    fb.i64_const(i64::from(frac_bits));
                    fb.i64_shr_u();
                    fb.i32_wrap_i64();
                    fb.end();
                } else {
                    fb.i64_const(i64::from(frac_bits));
                    if signed {
                        fb.i64_shr_s();
                    } else {
                        fb.i64_shr_u();
                    }
                    fb.i32_wrap_i64();
                }
                emit_mask_extend(fb, sz, signed);
            }
            emit_val_write(ctx, fb, f, locs, dst, sz);
        }
        IrBinOp::Div | IrBinOp::Rem => {
            emit_val_read(ctx, fb, f, locs, lhs, sz, signed);
            fb.local_set(locs.tmp0);
            emit_val_read(ctx, fb, f, locs, rhs, sz, signed);
            fb.local_set(locs.tmp1);
            // Guard against division by zero (Aun returns 0 on div-by-zero when unchecked).
            fb.local_get(locs.tmp1);
            fb.i32_eqz();
            fb.if_i32();
            fb.i32_const(0);
            fb.else_();
            if op == IrBinOp::Div && frac_bits > 0 {
                fb.local_get(locs.tmp0);
                if signed {
                    fb.i64_extend_i32_s();
                } else {
                    fb.i64_extend_i32_u();
                }
                fb.i64_const(i64::from(frac_bits));
                fb.i64_shl();
                fb.local_get(locs.tmp1);
                if signed {
                    fb.i64_extend_i32_s();
                    fb.i64_div_s();
                } else {
                    fb.i64_extend_i32_u();
                    fb.i64_div_u();
                }
                fb.i32_wrap_i64();
            } else {
                fb.local_get(locs.tmp0);
                fb.local_get(locs.tmp1);
                match (op, signed) {
                    (IrBinOp::Div, true) => fb.i32_div_s(),
                    (IrBinOp::Div, false) => fb.i32_div_u(),
                    (IrBinOp::Rem, true) => fb.i32_rem_s(),
                    _ => fb.i32_rem_u(),
                }
            }
            fb.end();
            emit_mask_extend(fb, sz, signed);
            emit_val_write(ctx, fb, f, locs, dst, sz);
        }
        IrBinOp::Eq | IrBinOp::Ne | IrBinOp::Lt | IrBinOp::Le | IrBinOp::Gt | IrBinOp::Ge => {
            let l_sz = val_size(ctx, f.id, lhs);
            emit_val_read(ctx, fb, f, locs, lhs, l_sz, signed);
            emit_val_read(ctx, fb, f, locs, rhs, l_sz, signed);
            match (op, signed) {
                (IrBinOp::Eq, _) => fb.i32_eq(),
                (IrBinOp::Ne, _) => fb.i32_ne(),
                (IrBinOp::Lt, true) => fb.i32_lt_s(),
                (IrBinOp::Lt, false) => fb.i32_lt_u(),
                (IrBinOp::Le, true) => fb.i32_le_s(),
                (IrBinOp::Le, false) => fb.i32_le_u(),
                (IrBinOp::Gt, true) => fb.i32_gt_s(),
                (IrBinOp::Gt, false) => fb.i32_gt_u(),
                (IrBinOp::Ge, true) => fb.i32_ge_s(),
                (IrBinOp::Ge, false) => fb.i32_ge_u(),
                _ => unreachable!(),
            }
            emit_val_write(ctx, fb, f, locs, dst, 1);
        }
    }
}

/// Emits parallel phi-edge copies for edge `from_bb -> to_bb`.
fn emit_phi_edge(
    ctx: &ModuleCtx<'_>,
    fb: &mut FuncBuilder,
    f: &IrFunction,
    locs: &FnLocals,
    phi_copies: &PhiCopyMap,
    from_bb: BlockId,
    to_bb: BlockId,
) {
    let Some(copies) = phi_copies.get(&(from_bb, to_bb)) else {
        return;
    };
    let program = ctx.program;
    // Push all scalar source values onto the Wasm operand stack first (zero-temp parallel swap!),
    // then pop them into destinations in reverse order.
    let mut scalar_dsts: Vec<(ValueId, u16)> = Vec::new();
    for (dst, src, ty) in copies {
        let sz = type_size(program, ty);
        if is_scalar_i32_ty(program, ty) {
            emit_val_read(ctx, fb, f, locs, *src, sz, is_signed_ty(ty));
            scalar_dsts.push((*dst, sz));
        } else if sz > 0 {
            emit_val_addr(ctx, fb, f, locs, *dst);
            fb.local_set(locs.tmp0);
            emit_val_addr(ctx, fb, f, locs, *src);
            fb.local_set(locs.tmp1);
            emit_copy_bytes_locals(fb, locs.tmp0, locs.tmp1, locs.tmp2, sz as u32);
        }
    }
    for (dst, sz) in scalar_dsts.into_iter().rev() {
        emit_val_write(ctx, fb, f, locs, dst, sz);
    }
}

fn emit_return_term(
    ctx: &ModuleCtx<'_>,
    fb: &mut FuncBuilder,
    f: &IrFunction,
    locs: &FnLocals,
    val: Option<ValueId>,
) {
    let ret_sz = type_size(ctx.program, &f.ret_ty);
    if let Some(v) = val {
        if ret_sz > 4 {
            if let Some(sr) = locs.sret_local {
                fb.local_get(sr);
                fb.local_set(locs.tmp0);
                emit_val_addr(ctx, fb, f, locs, v);
                fb.local_set(locs.tmp1);
                emit_copy_bytes_locals(fb, locs.tmp0, locs.tmp1, locs.tmp2, ret_sz as u32);
            }
        } else if !matches!(f.ret_ty, IrType::Unit) {
            emit_val_read(ctx, fb, f, locs, v, ret_sz, is_signed_ty(&f.ret_ty));
        }
    } else if !matches!(f.ret_ty, IrType::Unit) && ret_sz <= 4 {
        // Diverging `Return(None)` (e.g. `goto` in a value-returning state method):
        // WebAssembly requires a value of the declared result type on the stack.
        fb.i32_const(0);
    }
    fb.return_();
}

#[derive(Clone, Copy)]
enum WasmLabel {
    If,
    LoopContinue(BlockId),
    LoopBreak(Option<BlockId>),
}

fn find_label_depth(labels: &[WasmLabel], target: BlockId) -> Option<u32> {
    for (depth, lbl) in labels.iter().rev().enumerate() {
        match *lbl {
            WasmLabel::LoopContinue(h) if h == target => return Some(depth as u32),
            WasmLabel::LoopBreak(Some(ex)) if ex == target => return Some(depth as u32),
            _ => {}
        }
    }
    None
}

/// Emits a basic block's instructions with LE16 load coalescing (#384) and 1-use
/// `FieldAddr`/`IndexAddr(const_base)` memarg offset folding (#384).
fn emit_block_insts(
    ctx: &ModuleCtx<'_>,
    fb: &mut FuncBuilder,
    f: &IrFunction,
    locs: &FnLocals,
    insts: &[IrInst],
) -> Result<(), String> {
    let program = ctx.program;
    let fn_consts_u32: HashMap<ValueId, (u32, u16)> = locs
        .fn_consts
        .iter()
        .map(|(&v, &(c, sz))| (v, (c as u32, sz)))
        .collect();
    let (le16_skip, le16_emit) = aun_ir::le16::detect_le16_loads(
        program,
        insts,
        &locs.total_uses,
        &fn_consts_u32,
        u16::MAX,
        |_, _| false,
    );

    let mut ii = 0usize;
    while ii < insts.len() {
        if le16_skip.contains(&ii) {
            ii += 1;
            continue;
        }
        if let Some(&c) = le16_emit.get(&ii) {
            let static_base = locs.const_addrs.get(&c.base).copied();
            if let Some(off) = c.byte_offset {
                if let Some(abs) = static_base.and_then(|b| b.checked_add(u32::from(off))) {
                    fb.i32_const(0);
                    emit_load_scalar(fb, 2, c.signed, abs);
                } else {
                    emit_val_read(ctx, fb, f, locs, c.base, 4, false);
                    emit_load_scalar(fb, 2, c.signed, u32::from(off));
                }
            } else {
                let idx_sz = val_size(ctx, f.id, c.index);
                if let Some(abs) = static_base {
                    emit_val_read(ctx, fb, f, locs, c.index, idx_sz, false);
                    emit_load_scalar(fb, 2, c.signed, abs);
                } else {
                    emit_val_read(ctx, fb, f, locs, c.base, 4, false);
                    emit_val_read(ctx, fb, f, locs, c.index, idx_sz, false);
                    fb.i32_add();
                    emit_load_scalar(fb, 2, c.signed, 0);
                }
            }
            emit_val_write(ctx, fb, f, locs, c.dst, c.dst_sz);
            ii += 1;
            continue;
        }
        // Fuse 1-use `FieldAddr` + immediately following scalar `LoadPtr`/`StorePtr` into memarg offset (#384).
        if ii + 1 < insts.len()
            && !le16_skip.contains(&(ii + 1))
            && !le16_emit.contains_key(&(ii + 1))
            && let IrInst::FieldAddr {
                dst: fa_dst,
                base,
                byte_offset,
            } = &insts[ii]
            && !locs.const_addrs.contains_key(fa_dst)
            && locs.total_uses.get(fa_dst).copied().unwrap_or(0) == 1
        {
            match &insts[ii + 1] {
                IrInst::LoadPtr { dst, addr, ty, .. }
                    if *addr == *fa_dst && is_scalar_i32_ty(program, ty) =>
                {
                    let sz = type_size(program, ty);
                    emit_val_read(ctx, fb, f, locs, *base, 4, false);
                    emit_load_scalar(fb, sz, is_signed_ty(ty), u32::from(*byte_offset));
                    emit_val_write(ctx, fb, f, locs, *dst, sz);
                    ii += 2;
                    continue;
                }
                IrInst::StorePtr { addr, val, ty, .. }
                    if *addr == *fa_dst && is_scalar_i32_ty(program, ty) =>
                {
                    let sz = type_size(program, ty);
                    emit_val_read(ctx, fb, f, locs, *base, 4, false);
                    emit_val_read(ctx, fb, f, locs, *val, sz, false);
                    emit_store_scalar(fb, sz, u32::from(*byte_offset));
                    ii += 2;
                    continue;
                }
                _ => {}
            }
        }
        // Fuse 1-use `IndexAddr` on a static `const_addrs` base + immediately following scalar
        // `LoadPtr`/`StorePtr` into `memarg.offset = base_addr` (#384).
        if ii + 1 < insts.len()
            && !le16_skip.contains(&(ii + 1))
            && !le16_emit.contains_key(&(ii + 1))
            && let IrInst::IndexAddr {
                dst: ia_dst,
                base,
                index,
                elem_size,
                ..
            } = &insts[ii]
            && let Some(&base_addr) = locs.const_addrs.get(base)
            && locs.total_uses.get(ia_dst).copied().unwrap_or(0) == 1
        {
            match &insts[ii + 1] {
                IrInst::LoadPtr { dst, addr, ty, .. }
                    if *addr == *ia_dst && is_scalar_i32_ty(program, ty) =>
                {
                    let sz = type_size(program, ty);
                    let idx_sz = val_size(ctx, f.id, *index);
                    emit_val_read(ctx, fb, f, locs, *index, idx_sz, false);
                    if *elem_size > 1 {
                        if elem_size.is_power_of_two() {
                            fb.i32_const(elem_size.trailing_zeros() as i32);
                            fb.i32_shl();
                        } else {
                            fb.i32_const(*elem_size as i32);
                            fb.i32_mul();
                        }
                    }
                    emit_load_scalar(fb, sz, is_signed_ty(ty), base_addr);
                    emit_val_write(ctx, fb, f, locs, *dst, sz);
                    ii += 2;
                    continue;
                }
                IrInst::StorePtr { addr, val, ty, .. }
                    if *addr == *ia_dst && is_scalar_i32_ty(program, ty) =>
                {
                    let sz = type_size(program, ty);
                    let idx_sz = val_size(ctx, f.id, *index);
                    emit_val_read(ctx, fb, f, locs, *index, idx_sz, false);
                    if *elem_size > 1 {
                        if elem_size.is_power_of_two() {
                            fb.i32_const(elem_size.trailing_zeros() as i32);
                            fb.i32_shl();
                        } else {
                            fb.i32_const(*elem_size as i32);
                            fb.i32_mul();
                        }
                    }
                    emit_val_read(ctx, fb, f, locs, *val, sz, false);
                    emit_store_scalar(fb, sz, base_addr);
                    ii += 2;
                    continue;
                }
                _ => {}
            }
        }
        emit_inst(ctx, fb, f, locs, &insts[ii])?;
        ii += 1;
    }
    Ok(())
}

fn emit_stackifier_cfg(
    ctx: &ModuleCtx<'_>,
    fb: &mut FuncBuilder,
    f: &IrFunction,
    locs: &FnLocals,
    phi_copies: &PhiCopyMap,
    plan: &crate::cfg_struct::StackifierPlan,
) -> Result<(), String> {
    let mut bb_map: HashMap<BlockId, usize> = HashMap::with_capacity(f.blocks.len());
    for (i, bb) in f.blocks.iter().enumerate() {
        bb_map.insert(bb.id, i);
    }
    let mut labels: Vec<WasmLabel> = Vec::new();

    for &tgt in &plan.top_blocks {
        fb.block_void();
        labels.push(WasmLabel::LoopBreak(Some(tgt)));
    }

    for (i, &bb_id) in plan.order.iter().enumerate() {
        if plan.block_closes.contains(&bb_id) {
            let popped = labels.pop();
            debug_assert!(matches!(popped, Some(WasmLabel::LoopBreak(Some(t))) if t == bb_id));
            fb.end();
        }
        if let Some(&hdr) = plan.loop_starts.get(&i) {
            fb.loop_void();
            labels.push(WasmLabel::LoopContinue(hdr));
            if let Some(inners) = plan.loop_inner_blocks.get(&hdr) {
                for &tgt in inners {
                    fb.block_void();
                    labels.push(WasmLabel::LoopBreak(Some(tgt)));
                }
            }
        }

        let bb = &f.blocks[bb_map[&bb_id]];
        let next_bb = plan.order.get(i + 1).copied();
        emit_block_insts(ctx, fb, f, locs, &bb.insts)?;

        match bb.term {
            Terminator::Return(v) => emit_return_term(ctx, fb, f, locs, v),
            Terminator::Unreachable => fb.unreachable(),
            Terminator::Goto(tgt) => {
                emit_phi_edge(ctx, fb, f, locs, phi_copies, bb_id, tgt);
                if next_bb != Some(tgt) {
                    let d = find_label_depth(&labels, tgt)
                        .ok_or_else(|| format!("wasm32 stackifier: unresolved label {tgt}"))?;
                    fb.br(d);
                }
            }
            Terminator::Branch {
                cond,
                then_bb,
                else_bb,
            } => {
                let then_has_phi = phi_copies
                    .get(&(bb_id, then_bb))
                    .is_some_and(|v| !v.is_empty());
                let else_has_phi = phi_copies
                    .get(&(bb_id, else_bb))
                    .is_some_and(|v| !v.is_empty());
                if next_bb == Some(else_bb) && !else_has_phi {
                    emit_val_read(ctx, fb, f, locs, cond, 1, false);
                    if !then_has_phi && next_bb != Some(then_bb) {
                        let d = find_label_depth(&labels, then_bb).ok_or_else(|| {
                            format!("wasm32 stackifier: unresolved label {then_bb}")
                        })?;
                        fb.br_if(d);
                    } else if next_bb != Some(then_bb) || then_has_phi {
                        fb.if_void();
                        labels.push(WasmLabel::If);
                        emit_phi_edge(ctx, fb, f, locs, phi_copies, bb_id, then_bb);
                        if next_bb != Some(then_bb) {
                            let d = find_label_depth(&labels, then_bb).ok_or_else(|| {
                                format!("wasm32 stackifier: unresolved label {then_bb}")
                            })?;
                            fb.br(d);
                        }
                        labels.pop();
                        fb.end();
                    }
                } else if next_bb == Some(then_bb) && !then_has_phi {
                    emit_val_read(ctx, fb, f, locs, cond, 1, false);
                    fb.i32_eqz();
                    if !else_has_phi {
                        let d = find_label_depth(&labels, else_bb).ok_or_else(|| {
                            format!("wasm32 stackifier: unresolved label {else_bb}")
                        })?;
                        fb.br_if(d);
                    } else {
                        fb.if_void();
                        labels.push(WasmLabel::If);
                        emit_phi_edge(ctx, fb, f, locs, phi_copies, bb_id, else_bb);
                        let d = find_label_depth(&labels, else_bb).ok_or_else(|| {
                            format!("wasm32 stackifier: unresolved label {else_bb}")
                        })?;
                        fb.br(d);
                        labels.pop();
                        fb.end();
                    }
                } else {
                    emit_val_read(ctx, fb, f, locs, cond, 1, false);
                    fb.if_void();
                    labels.push(WasmLabel::If);
                    emit_phi_edge(ctx, fb, f, locs, phi_copies, bb_id, then_bb);
                    if next_bb != Some(then_bb) {
                        let d = find_label_depth(&labels, then_bb).ok_or_else(|| {
                            format!("wasm32 stackifier: unresolved label {then_bb}")
                        })?;
                        fb.br(d);
                    }
                    fb.else_();
                    emit_phi_edge(ctx, fb, f, locs, phi_copies, bb_id, else_bb);
                    if next_bb != Some(else_bb) {
                        let d = find_label_depth(&labels, else_bb).ok_or_else(|| {
                            format!("wasm32 stackifier: unresolved label {else_bb}")
                        })?;
                        fb.br(d);
                    }
                    labels.pop();
                    fb.end();
                }
            }
        }

        if let Some(ends) = plan.loop_ends.get(&i) {
            for &hdr in ends {
                let popped = labels.pop();
                debug_assert!(matches!(popped, Some(WasmLabel::LoopContinue(h)) if h == hdr));
                fb.end();
            }
        }
    }

    debug_assert!(labels.is_empty());
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn emit_structured_node(
    ctx: &ModuleCtx<'_>,
    fb: &mut FuncBuilder,
    f: &IrFunction,
    locs: &FnLocals,
    bb_map: &HashMap<BlockId, usize>,
    phi_copies: &PhiCopyMap,
    labels: &mut Vec<WasmLabel>,
    node: &crate::cfg_struct::StructNode,
) -> Result<(), String> {
    use crate::cfg_struct::{BlockExit, StructNode};
    match node {
        StructNode::Seq(nodes) => {
            for n in nodes {
                emit_structured_node(ctx, fb, f, locs, bb_map, phi_copies, labels, n)?;
            }
        }
        StructNode::Block { bb_id, exit } => {
            let bb = &f.blocks[bb_map[bb_id]];
            emit_block_insts(ctx, fb, f, locs, &bb.insts)?;
            match *exit {
                BlockExit::Return(v) => emit_return_term(ctx, fb, f, locs, v),
                BlockExit::Unreachable => fb.unreachable(),
                BlockExit::Fallthrough { to } => {
                    emit_phi_edge(ctx, fb, f, locs, phi_copies, *bb_id, to);
                }
                BlockExit::Branch { to } => {
                    emit_phi_edge(ctx, fb, f, locs, phi_copies, *bb_id, to);
                    let depth = find_label_depth(labels, to)
                        .ok_or_else(|| format!("wasm32 structured CFG: unresolved label {to}"))?;
                    fb.br(depth);
                }
            }
        }
        StructNode::If {
            bb_id,
            cond,
            then_node,
            else_node,
            ..
        } => {
            let bb = &f.blocks[bb_map[bb_id]];
            emit_block_insts(ctx, fb, f, locs, &bb.insts)?;
            emit_val_read(ctx, fb, f, locs, *cond, 1, false);
            fb.if_void();
            labels.push(WasmLabel::If);
            emit_structured_node(ctx, fb, f, locs, bb_map, phi_copies, labels, then_node)?;
            if let Some(en) = else_node {
                fb.else_();
                emit_structured_node(ctx, fb, f, locs, bb_map, phi_copies, labels, en)?;
            }
            labels.pop();
            fb.end();
        }
        StructNode::Loop { header, exit, body } => {
            if fb.simd128
                && crate::simd::try_emit_simd_loop(ctx, fb, f, locs, bb_map, *header, *exit, body)?
            {
                return Ok(());
            }
            fb.block_void();
            labels.push(WasmLabel::LoopBreak(*exit));
            fb.loop_void();
            labels.push(WasmLabel::LoopContinue(*header));
            emit_structured_node(ctx, fb, f, locs, bb_map, phi_copies, labels, body)?;
            labels.pop();
            fb.end();
            labels.pop();
            fb.end();
        }
        StructNode::Edge { from, to, branch } => {
            if *from != u32::MAX {
                emit_phi_edge(ctx, fb, f, locs, phi_copies, *from, *to);
            }
            if *branch {
                let depth = find_label_depth(labels, *to)
                    .ok_or_else(|| format!("wasm32 structured CFG: unresolved edge label {to}"))?;
                fb.br(depth);
            }
        }
    }
    Ok(())
}

fn compile_function(ctx: &ModuleCtx<'_>, f: &IrFunction) -> Result<WasmDefFn, String> {
    let program = ctx.program;
    let locs = FnLocals::build(program, ctx.layout, ctx.state_model, ctx.relocatable, f);
    let mut fb = FuncBuilder::new_with_simd(
        ctx.relocatable,
        ctx.layout.variant == Wasm32Variant::Simd128,
    );

    // Prologue: spill escaped scalar params, slice params, and aggregate params into Uchiguri frame.
    let escaped = &ctx.layout.fn_escaped_locals[&f.id];
    for i in 0..f.param_count {
        let loc = &f.locals[i];
        let (p0, p1) = locs.param_locals[&loc.id];
        if let Some(len_l) = p1 {
            // Slice param `(ptr, len)` -> store at slot + 0, slot + 4.
            emit_slot_addr(ctx, &mut fb, f, &locs, loc.id);
            fb.local_tee(locs.tmp0);
            fb.local_get(p0);
            fb.i32_store(0, 0);
            fb.local_get(locs.tmp0);
            fb.local_get(len_l);
            fb.i32_store(0, 4);
        } else if escaped.contains(&loc.id) {
            let sz = type_size(program, &loc.ty);
            if is_scalar_i32_ty(program, &loc.ty) {
                emit_slot_addr(ctx, &mut fb, f, &locs, loc.id);
                fb.local_get(p0);
                emit_store_scalar(&mut fb, sz, 0);
            } else if sz > 0 {
                emit_slot_addr(ctx, &mut fb, f, &locs, loc.id);
                fb.local_set(locs.tmp0);
                fb.local_get(p0);
                fb.local_set(locs.tmp1);
                emit_copy_bytes_locals(&mut fb, locs.tmp0, locs.tmp1, locs.tmp2, sz as u32);
            }
        }
    }

    // Collect phi copies per `(pred_bb, dst_bb)`.
    let mut phi_copies: PhiCopyMap = HashMap::new();
    for bb in &f.blocks {
        for inst in &bb.insts {
            if let IrInst::Phi { dst, ty, incoming } = inst {
                for &(pred, src) in incoming {
                    phi_copies
                        .entry((pred, bb.id))
                        .or_default()
                        .push((*dst, src, ty.clone()));
                }
            }
        }
    }

    // Fast path 1: single-block function needs zero dispatch loop.
    if f.blocks.len() == 1 {
        let bb = &f.blocks[0];
        emit_block_insts(ctx, &mut fb, f, &locs, &bb.insts)?;
        match bb.term {
            Terminator::Return(v) => emit_return_term(ctx, &mut fb, f, &locs, v),
            Terminator::Unreachable => fb.unreachable(),
            Terminator::Goto(_) | Terminator::Branch { .. } => fb.unreachable(),
        }
    } else if let Some(tree) = crate::cfg_struct::try_build_structured_cfg(f) {
        // Fast path 2: structured Wasm `block`/`loop`/`if`/`else` without `br_table`.
        let mut bb_map: HashMap<BlockId, usize> = HashMap::with_capacity(f.blocks.len());
        for (i, bb) in f.blocks.iter().enumerate() {
            bb_map.insert(bb.id, i);
        }
        let mut labels = Vec::new();
        emit_structured_node(
            ctx,
            &mut fb,
            f,
            &locs,
            &bb_map,
            &phi_copies,
            &mut labels,
            &tree,
        )?;
        let ret_sz = type_size(program, &f.ret_ty);
        if !matches!(f.ret_ty, IrType::Unit) && ret_sz <= 4 {
            fb.unreachable();
        }
    } else if let Some(plan) = crate::cfg_struct::try_build_stackifier_cfg(f) {
        // Fast path 3: Stackifier structured Wasm `block`/`loop`/`br` for any reducible CFG
        // (multi-exit loops, `&&`/`||` diamonds, early returns) with zero `br_table` (#382).
        emit_stackifier_cfg(ctx, &mut fb, f, &locs, &phi_copies, &plan)?;
        let ret_sz = type_size(program, &f.ret_ty);
        if !matches!(f.ret_ty, IrType::Unit) && ret_sz <= 4 {
            fb.unreachable();
        }
    } else {
        // Universal CFG dispatcher:
        //   $bb = 0
        //   loop $dispatch
        //     block $b_{N-1}
        //       ...
        //         block $b_0
        //           br_table 0 1 ... N-1 0 (local.get $bb)
        //         end
        //         <bb 0 body; set $bb = target; br $dispatch>
        //       ...
        //     end
        //     <bb N-1 body; set $bb = target; br $dispatch>
        //   end
        let n = f.blocks.len();
        let mut bb_to_idx: HashMap<BlockId, usize> = HashMap::new();
        for (i, bb) in f.blocks.iter().enumerate() {
            bb_to_idx.insert(bb.id, i);
        }

        fb.i32_const(0);
        fb.local_set(locs.bb_local);
        fb.loop_void();
        for _ in 0..n {
            fb.block_void();
        }
        fb.local_get(locs.bb_local);
        let targets: Vec<u32> = (0..n as u32).collect();
        fb.br_table(&targets, 0);

        for (bi, bb) in f.blocks.iter().enumerate() {
            fb.end(); // closes block $b_{bi}; remaining enclosing blocks = (n - 1 - bi), loop is at depth (n - 1 - bi)
            let loop_depth = (n - 1 - bi) as u32;
            emit_block_insts(ctx, &mut fb, f, &locs, &bb.insts)?;
            match bb.term {
                Terminator::Goto(tgt) => {
                    emit_phi_edge(ctx, &mut fb, f, &locs, &phi_copies, bb.id, tgt);
                    fb.i32_const(bb_to_idx[&tgt] as i32);
                    fb.local_set(locs.bb_local);
                    fb.br(loop_depth);
                }
                Terminator::Branch {
                    cond,
                    then_bb,
                    else_bb,
                } => {
                    emit_val_read(ctx, &mut fb, f, &locs, cond, 1, false);
                    fb.if_void();
                    emit_phi_edge(ctx, &mut fb, f, &locs, &phi_copies, bb.id, then_bb);
                    fb.i32_const(bb_to_idx[&then_bb] as i32);
                    fb.local_set(locs.bb_local);
                    fb.br(loop_depth + 1);
                    fb.else_();
                    emit_phi_edge(ctx, &mut fb, f, &locs, &phi_copies, bb.id, else_bb);
                    fb.i32_const(bb_to_idx[&else_bb] as i32);
                    fb.local_set(locs.bb_local);
                    fb.br(loop_depth + 1);
                    fb.end();
                }
                Terminator::Return(v) => {
                    emit_return_term(ctx, &mut fb, f, &locs, v);
                }
                Terminator::Unreachable => {
                    fb.unreachable();
                }
            }
        }
        fb.end(); // end loop
        fb.unreachable();
    }

    let ft = ctx.fn_wasm_sig(f);
    let type_idx = ctx.type_map[&ft];
    let sym = wasm_sym(&f.name);
    let export_name = if f.is_pub || f.name == "main" || f.export_name.is_some() {
        Some(f.export_name.clone().unwrap_or_else(|| sym.clone()))
    } else {
        None
    };

    Ok(WasmDefFn {
        name: sym,
        export_name,
        type_idx,
        extra_locals: locs.extra_locals,
        code: fb.code,
        wat_body: fb.wat,
        relocs: fb.relocs,
    })
}

/// Emits `aun_state_init(ctx: i32)` for `StateModel::Context`.
fn compile_state_init(ctx: &mut ModuleCtx<'_>) -> WasmDefFn {
    let simd = ctx.layout.variant == Wasm32Variant::Simd128;
    let mut fb = FuncBuilder::new_with_simd(ctx.relocatable, simd);
    let ctx_l = 0u32;
    let dst_l = 1u32;
    let src_l = 2u32;
    let cnt_l = 3u32;
    let v128_l = 4u32;

    let init_len = ctx.layout.init_bytes.len() as u32;
    let total_len = ctx.layout.total_ram_bytes;
    if init_len > 0 {
        fb.local_get(ctx_l);
        fb.local_set(dst_l);
        ctx.emit_rodata_addr(&mut fb, ctx.layout.ctx_init_rodata_addr);
        fb.local_set(src_l);
        emit_copy_bytes_locals(&mut fb, dst_l, src_l, cnt_l, init_len);
    }
    let bss_len = total_len.saturating_sub(init_len);
    if bss_len > 0 {
        fb.local_get(ctx_l);
        if init_len > 0 {
            fb.i32_const(init_len as i32);
            fb.i32_add();
        }
        fb.local_set(dst_l);
        if simd {
            crate::simd::emit_memzero_simd(&mut fb, dst_l, cnt_l, v128_l, bss_len);
        } else {
            fb.i32_const(bss_len as i32);
            fb.local_set(cnt_l);
            fb.block_void();
            fb.loop_void();
            fb.local_get(cnt_l);
            fb.i32_eqz();
            fb.br_if(1);
            fb.local_get(dst_l);
            fb.i32_const(0);
            fb.i32_store8(0);
            fb.local_get(dst_l);
            fb.i32_const(1);
            fb.i32_add();
            fb.local_set(dst_l);
            fb.local_get(cnt_l);
            fb.i32_const(1);
            fb.i32_sub();
            fb.local_set(cnt_l);
            fb.br(0);
            fb.end();
            fb.end();
        }
    }

    let type_idx = ctx.intern_type(FuncType {
        params: vec![ValType::I32],
        results: vec![],
    });
    let mut extra_locals = vec![(3, ValType::I32)];
    if simd {
        extra_locals.push((1, ValType::V128));
    }
    WasmDefFn {
        name: "aun_state_init".to_string(),
        export_name: Some("aun_state_init".to_string()),
        type_idx,
        extra_locals,
        code: fb.code,
        wat_body: fb.wat,
        relocs: fb.relocs,
    }
}

fn prepare_wasm_mir(program: &IrProgram, opts: &CompileOptions) -> aun_ir::pipeline::PreparedIr {
    let prep = aun_ir::pipeline::PrepareOptions::from_checks(
        opts.release,
        opts.check_overflow,
        opts.check_bounds,
        opts.check_transitions,
        opts.check_bank,
        opts.check_asserts,
        opts.check_range,
    );
    aun_ir::pipeline::prepare(program, TargetArch::Wasm32, &prep)
}

pub fn compile_wasm(program: &IrProgram, opts: CompileOptions) -> Result<WasmOutput, String> {
    let prog = prepare_wasm_mir(program, &opts);
    let layout = compute_layout(&prog)?;
    let relocatable = opts.format == WasmOutputFormat::RelocatableObj;

    let mut ctx = ModuleCtx {
        program: &prog,
        layout: &layout,
        state_model: opts.state_model,
        relocatable,
        types: Vec::new(),
        type_map: HashMap::new(),
        extern_func_idx: HashMap::new(),
        fn_func_idx: HashMap::new(),
        func_sym_idx: HashMap::new(),
        rodata_sym_idx: None,
        ram_sym_idx: None,
        fn_table_slot: HashMap::new(),
        table_elems: Vec::new(),
    };

    // 1. Collect imported extern functions (module "env").
    let mut import_fns: Vec<WasmImportFn> = Vec::new();
    let mut link_syms: Vec<LinkSym> = Vec::new();
    for (ei, ef) in prog.externs.iter().enumerate() {
        let eid = ei as u32;
        let ft = ctx.extern_wasm_sig(ef);
        let tidx = ctx.intern_type(ft);
        let wasm_idx = import_fns.len() as u32;
        let sym_name = ef.name.clone();
        import_fns.push(WasmImportFn {
            module: "env".to_string(),
            name: sym_name.clone(),
            type_idx: tidx,
        });
        ctx.extern_func_idx.insert(eid, wasm_idx);
        if relocatable {
            let si = link_syms.len() as u32;
            link_syms.push(LinkSym::Function {
                name: sym_name,
                func_idx: wasm_idx,
                is_undefined: true,
                is_local: false,
                is_exported: false,
            });
            ctx.func_sym_idx.insert(wasm_idx, si);
        }
    }

    // 2. Assign Wasm function indices for all live defined functions (+ `aun_state_init` in Context mode).
    let mut live_fns: Vec<&IrFunction> = Vec::new();
    for f in &prog.functions {
        if !f.is_test && !f.blocks.is_empty() {
            let wasm_idx = (import_fns.len() + live_fns.len()) as u32;
            ctx.fn_func_idx.insert(f.id, wasm_idx);
            live_fns.push(f);
            if relocatable {
                let sym = f.export_name.clone().unwrap_or_else(|| wasm_sym(&f.name));
                let is_pub = f.is_pub || f.name == "main" || f.export_name.is_some();
                let si = link_syms.len() as u32;
                link_syms.push(LinkSym::Function {
                    name: sym,
                    func_idx: wasm_idx,
                    is_undefined: false,
                    is_local: !is_pub,
                    is_exported: is_pub,
                });
                ctx.func_sym_idx.insert(wasm_idx, si);
            }
        }
    }
    if opts.state_model == StateModel::Context && relocatable {
        let init_wasm_idx = (import_fns.len() + live_fns.len()) as u32;
        let si = link_syms.len() as u32;
        link_syms.push(LinkSym::Function {
            name: "aun_state_init".to_string(),
            func_idx: init_wasm_idx,
            is_undefined: false,
            is_local: false,
            is_exported: true,
        });
        ctx.func_sym_idx.insert(init_wasm_idx, si);
    }

    // 3. Build data segments & linking data symbols.
    let mut data_segs: Vec<WasmDataSeg> = Vec::new();
    if !layout.rodata_bytes.is_empty() {
        let seg_idx = data_segs.len() as u32;
        data_segs.push(WasmDataSeg {
            name: ".rodata.__aun_rodata".to_string(),
            offset: if relocatable { 0 } else { layout.rodata_base },
            align_log2: 2,
            bytes: layout.rodata_bytes.clone(),
        });
        if relocatable {
            let si = link_syms.len() as u32;
            link_syms.push(LinkSym::Data {
                name: "__aun_rodata".to_string(),
                seg_idx,
                offset: 0,
                size: layout.rodata_bytes.len() as u32,
                is_local: true,
            });
            ctx.rodata_sym_idx = Some(si);
        }
    }
    if opts.state_model == StateModel::StaticBss {
        let mut ram_seg = layout.init_bytes.clone();
        if relocatable {
            ram_seg.resize(layout.total_ram_bytes as usize, 0);
        }
        if !ram_seg.is_empty() || relocatable {
            let seg_idx = data_segs.len() as u32;
            let seg_offset = if relocatable {
                data_segs.iter().map(|s| s.bytes.len() as u32).sum()
            } else {
                layout.ram_base
            };
            data_segs.push(WasmDataSeg {
                name: ".data.__aun_ram".to_string(),
                offset: seg_offset,
                align_log2: 4,
                bytes: ram_seg,
            });
            if relocatable {
                let si = link_syms.len() as u32;
                link_syms.push(LinkSym::Data {
                    name: "__aun_ram".to_string(),
                    seg_idx,
                    offset: 0,
                    size: layout.total_ram_bytes,
                    is_local: true,
                });
                ctx.ram_sym_idx = Some(si);
            }
        }
    }

    // 4. Pre-intern types and table slots so defined functions compile in parallel.
    for f in &live_fns {
        for inst in f.blocks.iter().flat_map(|bb| bb.insts.iter()) {
            match inst {
                IrInst::AddrFn { target, .. } => {
                    let wi = match target {
                        IrFnTarget::Fn(fid) => ctx.fn_func_idx[fid],
                        IrFnTarget::Extern(eid) => ctx.extern_func_idx[eid],
                    };
                    ctx.intern_table_slot(wi);
                }
                IrInst::CallIndirect { sig, args, .. } => {
                    let ft = if let Some(sid) = sig {
                        ctx.fn_ptr_wasm_sig(*sid)
                    } else {
                        let mut params: Vec<ValType> = (ctx.state_model == StateModel::Context)
                            .then_some(ValType::I32)
                            .into_iter()
                            .collect();
                        for (_, pty) in args {
                            params.push(ValType::I32);
                            if matches!(pty, IrType::Slice { .. }) {
                                params.push(ValType::I32);
                            }
                        }
                        FuncType {
                            params,
                            results: vec![],
                        }
                    };
                    ctx.intern_type(ft);
                }
                _ => {}
            }
        }
        let ft = ctx.fn_wasm_sig(f);
        ctx.intern_type(ft);
    }
    let mut def_fns: Vec<WasmDefFn> = Vec::with_capacity(live_fns.len() + 1);
    {
        let _t_cg =
            aun_ir::timings::phase_detail("wasm::codegen", || format!("{} fns", live_fns.len()));
        for res in aun_ir::parallel::par_map_indexed(&live_fns, |_, f| compile_function(&ctx, f)) {
            def_fns.push(res?);
        }
    }
    if opts.state_model == StateModel::Context {
        def_fns.push(compile_state_init(&mut ctx));
    }

    // Silence unused BTreeMap import if not needed; keep deterministic ordering.
    let _ = BTreeMap::<u32, u32>::new();

    let module = WasmModule {
        types: ctx.types,
        import_fns,
        def_fns,
        table_elems: ctx.table_elems,
        initial_pages: layout.initial_pages,
        data_segs,
        relocatable,
        simd128: layout.variant == Wasm32Variant::Simd128,
        link_syms,
    };
    let (wasm_bytes, wat_text) = module.encode();
    let dts_text = emit_dts(&prog, &layout, opts.state_model);
    let c_header = emit_c_header(&prog, &layout, opts.state_model, &opts.module_stem);
    let rust_ffi = emit_rust_ffi(&prog, &layout, opts.state_model);

    Ok(WasmOutput {
        variant: layout.variant,
        state_model: opts.state_model,
        format: opts.format,
        wasm_bytes,
        wat_text,
        dts_text,
        c_header,
        rust_ffi,
        state_bytes: layout.total_ram_bytes,
        rodata_bytes: layout.rodata_bytes.len() as u32,
        initial_pages: layout.initial_pages,
    })
}
