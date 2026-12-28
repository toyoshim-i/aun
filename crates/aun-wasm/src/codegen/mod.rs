//! WebAssembly (`wasm32`) code generator (#284).
//!
//! Maps non-escaped scalar `LocalSlot`s and SSA `ValueId`s directly to Wasm `local`s (`i32`),
//! while mutable globals, escaped locals, aggregates, `machine`s, and `Pool`s live in linear
//! memory (*Uchiguri* static frame in `StaticBss` mode, or `ctx`-relative buffer in `Context`).

mod func;
mod inst;

use self::func::compile_function;
use crate::bindings::{emit_c_header, emit_dts, emit_rust_ffi};
use crate::layout::{GlobalLoc, LayoutWasm, compute_layout, is_scalar_i32_ty, type_size};
use crate::locals::{AddrRoot, FnLocals};
use crate::simd::emit_copy_bytes_locals;
use crate::wasm_enc::{
    FuncBuilder, FuncType, LinkSym, ValType, WasmDataSeg, WasmDefFn, WasmImportFn, WasmModule,
};
use aun_ir::{
    BlockId, IntType, IrBinOp, IrFnTarget, IrFunction, IrInst, IrProgram, IrType, IrUnOp, SlotId,
    TargetArch, Terminator, ValueId, Wasm32Variant,
};
use std::collections::{BTreeMap, HashMap};

/// State storage model (shared with `aun-aarch64` and `aun-pi32v2`).
pub use aun_ir::backend::StateModel;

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

pub(crate) fn emit_addr_root(
    ctx: &ModuleCtx<'_>,
    fb: &mut FuncBuilder,
    f: &IrFunction,
    locs: &FnLocals,
    root: AddrRoot,
) {
    match root {
        AddrRoot::Val(v) => emit_val_read(ctx, fb, f, locs, v, 4, false),
        AddrRoot::Ctx => fb.local_get(locs.ctx_local.expect("ctx local in Context mode")),
    }
}

#[derive(Clone, Copy)]
enum ValReadMode {
    Unsigned,
    Signed,
    Trunc,
}

fn emit_val_read_mode(
    ctx: &ModuleCtx<'_>,
    fb: &mut FuncBuilder,
    f: &IrFunction,
    locs: &FnLocals,
    v: ValueId,
    sz: u16,
    mode: ValReadMode,
) {
    let signed = matches!(mode, ValReadMode::Signed);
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
    if locs.elided_addrs.contains(&v)
        && let Some(&(root, off)) = locs.addr_offsets.get(&v)
    {
        emit_addr_root(ctx, fb, f, locs, root);
        if off != 0 {
            fb.i32_const(off as i32);
            fb.i32_add();
        }
        return;
    }
    if let Some(&l) = locs.val_local.get(&v) {
        fb.local_get(l);
        if !matches!(mode, ValReadMode::Trunc) {
            let already_ok = locs
                .val_ext
                .get(&v)
                .is_some_and(|e| e.satisfies(sz, signed));
            if !already_ok {
                emit_mask_extend(fb, sz, signed);
            }
        }
    } else {
        let off = ctx.layout.val_offs[&(f.id, v)];
        ctx.emit_ram_addr(fb, locs.ctx_local, off);
        emit_load_scalar(fb, sz, signed, 0);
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
    let mode = if signed {
        ValReadMode::Signed
    } else {
        ValReadMode::Unsigned
    };
    emit_val_read_mode(ctx, fb, f, locs, v, sz, mode);
}

/// Reads a scalar value when the consumer only observes the low `sz` bytes (e.g., `i32.store8`,
/// `i32.store16`, wrapping `Add`/`Sub`/`Mul`, or shift counts masked by Wasm / `& 7`).
pub(crate) fn emit_val_read_trunc(
    ctx: &ModuleCtx<'_>,
    fb: &mut FuncBuilder,
    f: &IrFunction,
    locs: &FnLocals,
    v: ValueId,
    sz: u16,
) {
    emit_val_read_mode(ctx, fb, f, locs, v, sz, ValReadMode::Trunc);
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
                let is_exported =
                    f.export_name.is_some() || f.name == "main" || prog.entry_fn == Some(f.id);
                let si = link_syms.len() as u32;
                link_syms.push(LinkSym::Function {
                    name: sym,
                    func_idx: wasm_idx,
                    is_undefined: false,
                    is_local: !is_exported,
                    is_exported,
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
