//! AArch64 (ARMv8-A 64-bit) code generator emitting Apple Darwin (Mach-O) or Linux ELF
//! assembly with `x19`-pinned *Uchiguri* static state frames.

use crate::header::generate_c_header;
use crate::layout::{GlobalLoc, LayoutAarch64, compute_layout, type_size};
use crate::util::{
    PhiCopyMap, collect_phi_copies, detect_aarch64_le16, emit_byte_directives, is_signed_ty,
};
use aun_ir::{
    Aarch64Variant, BlockId, IrBinOp, IrFnTarget, IrInst, IrProgram, IrType, IrUnOp, SlotId,
    TargetArch, Terminator, ValueId,
};
use std::collections::HashMap;
use std::fmt::Write;

mod binop;

/// Target assembly dialect (OS / object format — independent of the CPU ISA).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum AsmDialect {
    /// macOS / Apple Silicon Mach-O assembly (`_sym`, `@PAGE`/`@PAGEOFF`, `__TEXT,__text`).
    #[default]
    Darwin,
    /// Linux AArch64 ELF assembly (`sym`, `:lo12:`, `.text`).
    Elf,
}

/// How the module's *Uchiguri* static state buffer is supplied at runtime.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum StateModel {
    /// Default: static `.data`/`.bss` buffer (`__aun_ram`) loaded via PIC `adrp`/`add` into `x19`.
    #[default]
    StaticBss,
    /// Multi-instance / thread-safe: caller passes `void *ctx` in `x0` (moved to `x19`),
    /// initialized via `aun_state_init(void *ctx)`.
    Context,
}

#[derive(Debug, Clone)]
pub struct CompileOptions {
    pub release: bool,
    pub dialect: AsmDialect,
    pub state_model: StateModel,
    pub module_name: String,
    pub check_overflow: bool,
    pub check_bounds: bool,
    pub check_transitions: bool,
    pub check_bank: bool,
    pub check_asserts: bool,
    pub check_range: bool,
}

impl CompileOptions {
    pub fn debug() -> Self {
        Self {
            release: false,
            dialect: AsmDialect::Darwin,
            state_model: StateModel::StaticBss,
            module_name: "module".to_string(),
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
            dialect: AsmDialect::Darwin,
            state_model: StateModel::StaticBss,
            module_name: "module".to_string(),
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
pub struct Aarch64Output {
    pub variant: Aarch64Variant,
    pub dialect: AsmDialect,
    pub state_model: StateModel,
    pub asm_listing: String,
    pub c_header: String,
    pub state_size_bytes: u32,
    pub max_stack_bytes: u32,
}

fn sanitize_ident(name: &str) -> String {
    name.chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect()
}

fn internal_fn_label(program: &IrProgram, fid: u32) -> String {
    format!(
        "__aun_fn_{}_{}",
        fid,
        sanitize_ident(&program.functions[fid as usize].name)
    )
}

/// Caller-saved AArch64 scratch pool (`x8..x15`) used for intra-block SSA values without
/// adding any prologue/epilogue stack save overhead (flushed across calls).
const AARCH64_REG_POOL: [u8; 8] = [8, 9, 10, 11, 12, 13, 14, 15];

/// Callee-saved AArch64 pool (`x20..x28`) used for function-wide cross-block locals and
/// loop-carried SSA values (#270). Preserved across calls via prologue/epilogue `stp`/`ldp`.
const AARCH64_CALLEE_POOL: [u8; 9] = [20, 21, 22, 23, 24, 25, 26, 27, 28];

#[derive(Clone, Copy, PartialEq, Eq)]
enum ValExt {
    Unknown,
    ZeroExt8,
    SignExt8,
    ZeroExt16,
    SignExt16,
    Full,
}

impl ValExt {
    fn from_load(sz: u16, signed: bool) -> Self {
        match (sz, signed) {
            (1, false) => Self::ZeroExt8,
            (1, true) => Self::SignExt8,
            (2, false) => Self::ZeroExt16,
            (2, true) => Self::SignExt16,
            _ => Self::Full,
        }
    }

    fn from_const_u32(v: u32, sz: u16) -> Self {
        match sz {
            1 => Self::ZeroExt8,
            2 => Self::ZeroExt16,
            _ => {
                if v <= 0xFF {
                    Self::ZeroExt8
                } else if v <= 0xFFFF {
                    Self::ZeroExt16
                } else {
                    Self::Full
                }
            }
        }
    }

    fn satisfies(self, sz: u16, signed: bool) -> bool {
        match (sz, signed) {
            (1, false) => self == Self::ZeroExt8,
            (1, true) => self == Self::SignExt8,
            (2, false) => matches!(self, Self::ZeroExt16 | Self::ZeroExt8),
            (2, true) => matches!(self, Self::SignExt16 | Self::SignExt8 | Self::ZeroExt8),
            _ => true,
        }
    }
}

#[derive(Clone, Copy)]
struct CachedVal {
    pool_idx: u8,
    sz: u16,
    in_ram: bool,
    ext: ValExt,
}

#[derive(Clone, Copy)]
struct DstTarget {
    reg_num: u8,
    pool_idx: Option<u8>,
    needs_ram: bool,
}

#[derive(Default)]
struct BlockRegState {
    local_rem: HashMap<ValueId, usize>,
    bb_uses: HashMap<ValueId, usize>,
    val_to_reg: HashMap<ValueId, CachedVal>,
    /// Zero-instruction aliases from a block-local `LoadLocal` dst directly to the
    /// callee-saved register holding its `LocalSlot` (valid when no intervening `StoreLocal`
    /// overwrites that slot before `dst`'s last use).
    alias_to_fn_reg: HashMap<ValueId, u8>,
    reg_owner: [Option<ValueId>; 8],
}

impl BlockRegState {
    fn reset_block(&mut self) {
        self.local_rem.clear();
        self.bb_uses.clear();
        self.val_to_reg.clear();
        self.alias_to_fn_reg.clear();
        self.reg_owner = [None; 8];
    }

    fn free_slot(&mut self, pool_idx: u8) {
        if let Some(vid) = self.reg_owner[pool_idx as usize].take() {
            self.val_to_reg.remove(&vid);
        }
    }

    fn alloc_slot(&mut self) -> Option<u8> {
        for i in 0..AARCH64_REG_POOL.len() {
            if self.reg_owner[i].is_none() {
                return Some(i as u8);
            }
        }
        for i in 0..AARCH64_REG_POOL.len() {
            if let Some(vid) = self.reg_owner[i]
                && self.val_to_reg.get(&vid).is_some_and(|c| c.in_ram)
            {
                self.free_slot(i as u8);
                return Some(i as u8);
            }
        }
        None
    }
}

struct Codegen<'a> {
    program: &'a IrProgram,
    layout: &'a LayoutAarch64,
    dialect: AsmDialect,
    state_model: StateModel,
    asm: String,
    lbl_counter: u32,
    lbl_scope: Option<u32>,
    reg: BlockRegState,
    /// Function-wide callee-saved register (`20..=28`) per promoted `LocalSlot` (#270).
    fn_slot_regs: HashMap<SlotId, u8>,
    /// Function-wide callee-saved register (`20..=28`) per promoted cross-block SSA `ValueId` (#270).
    fn_val_regs: HashMap<ValueId, u8>,
    /// Function-wide scalar integer/bool constants (`dst -> (masked_u64, sz)`) folded on demand (#276).
    fn_consts: HashMap<ValueId, (u64, u16)>,
    /// Number of callee-saved registers (`0..=9`) saved/restored in the current function.
    fn_callee_saved_count: u8,
}

impl<'a> Codegen<'a> {
    fn new(
        program: &'a IrProgram,
        layout: &'a LayoutAarch64,
        dialect: AsmDialect,
        state_model: StateModel,
    ) -> Self {
        Self {
            program,
            layout,
            dialect,
            state_model,
            asm: String::with_capacity(8192),
            lbl_counter: 0,
            lbl_scope: None,
            reg: BlockRegState::default(),
            fn_slot_regs: HashMap::new(),
            fn_val_regs: HashMap::new(),
            fn_consts: HashMap::new(),
            fn_callee_saved_count: 0,
        }
    }

    fn fresh_lbl(&mut self, prefix: &str) -> String {
        let id = self.lbl_counter;
        self.lbl_counter += 1;
        let pfx = match self.dialect {
            AsmDialect::Darwin => "L__aun_",
            AsmDialect::Elf => ".L__aun_",
        };
        match self.lbl_scope {
            Some(fid) => format!("{pfx}{prefix}_f{fid}_{id}"),
            None => format!("{pfx}{prefix}_{id}"),
        }
    }

    fn export_sym(&self, name: &str) -> String {
        match self.dialect {
            AsmDialect::Darwin => format!("_{name}"),
            AsmDialect::Elf => name.to_string(),
        }
    }

    fn local_sym(&self, name: &str) -> String {
        match self.dialect {
            AsmDialect::Darwin => format!("L{name}"),
            AsmDialect::Elf => name.to_string(),
        }
    }

    /// Emit PIC address load `reg = &sym` using `adrp` + `add`.
    fn emit_adrp_add(&mut self, reg: &str, sym: &str) {
        match self.dialect {
            AsmDialect::Darwin => {
                let _ = writeln!(self.asm, "    adrp {reg}, {sym}@PAGE");
                let _ = writeln!(self.asm, "    add {reg}, {reg}, {sym}@PAGEOFF");
            }
            AsmDialect::Elf => {
                let _ = writeln!(self.asm, "    adrp {reg}, {sym}");
                let _ = writeln!(self.asm, "    add {reg}, {reg}, :lo12:{sym}");
            }
        }
    }

    fn emit_mov_u64(&mut self, reg: &str, val: u64) {
        let h0 = (val & 0xFFFF) as u16;
        let h1 = ((val >> 16) & 0xFFFF) as u16;
        let h2 = ((val >> 32) & 0xFFFF) as u16;
        let h3 = ((val >> 48) & 0xFFFF) as u16;
        let _ = writeln!(self.asm, "    movz {reg}, #0x{h0:04X}");
        if h1 != 0 {
            let _ = writeln!(self.asm, "    movk {reg}, #0x{h1:04X}, lsl #16");
        }
        if h2 != 0 {
            let _ = writeln!(self.asm, "    movk {reg}, #0x{h2:04X}, lsl #32");
        }
        if h3 != 0 {
            let _ = writeln!(self.asm, "    movk {reg}, #0x{h3:04X}, lsl #48");
        }
    }

    fn emit_mov_u32(&mut self, wreg: &str, val: u32) {
        let lo = (val & 0xFFFF) as u16;
        let hi = (val >> 16) as u16;
        let _ = writeln!(self.asm, "    movz {wreg}, #0x{lo:04X}");
        if hi != 0 {
            let _ = writeln!(self.asm, "    movk {wreg}, #0x{hi:04X}, lsl #16");
        }
    }

    /// Compute `reg = x19 + off`.
    fn emit_state_addr(&mut self, xreg: &str, off: u32) {
        if off == 0 {
            let _ = writeln!(self.asm, "    mov {xreg}, x19");
        } else if off <= 4095 {
            let _ = writeln!(self.asm, "    add {xreg}, x19, #{off}");
        } else {
            self.emit_mov_u64(xreg, u64::from(off));
            let _ = writeln!(self.asm, "    add {xreg}, x19, {xreg}");
        }
    }

    /// Load `sz` bytes (`1`, `2`, `4`, or `8`) from `[x19 + off]` into `xreg`/`wreg`.
    fn emit_load_state(&mut self, reg_num: u8, off: u32, sz: u16, signed: bool) {
        let wreg = format!("w{reg_num}");
        let xreg = format!("x{reg_num}");
        let (mn, dst, scale): (&str, &str, u32) = match (sz, signed) {
            (1, false) => ("ldrb", &wreg, 1),
            (1, true) => ("ldrsb", &wreg, 1),
            (2, false) => ("ldrh", &wreg, 2),
            (2, true) => ("ldrsh", &wreg, 2),
            (4, _) => ("ldr", &wreg, 4),
            (8, _) => ("ldr", &xreg, 8),
            _ => ("ldr", &wreg, 4),
        };
        if off.is_multiple_of(scale) && (off / scale) <= 4095 {
            let _ = writeln!(self.asm, "    {mn} {dst}, [x19, #{off}]");
        } else {
            self.emit_state_addr("x16", off);
            let _ = writeln!(self.asm, "    {mn} {dst}, [x16, #0]");
        }
    }

    /// Store `sz` bytes (`1`, `2`, `4`, or `8`) from `xreg`/`wreg` into `[x19 + off]`.
    fn emit_store_state(&mut self, reg_num: u8, off: u32, sz: u16) {
        let wreg = format!("w{reg_num}");
        let xreg = format!("x{reg_num}");
        let (mn, src, scale): (&str, &str, u32) = match sz {
            1 => ("strb", &wreg, 1),
            2 => ("strh", &wreg, 2),
            4 => ("str", &wreg, 4),
            8 => ("str", &xreg, 8),
            _ => ("str", &wreg, 4),
        };
        if off.is_multiple_of(scale) && (off / scale) <= 4095 {
            let _ = writeln!(self.asm, "    {mn} {src}, [x19, #{off}]");
        } else {
            self.emit_state_addr("x16", off);
            let _ = writeln!(self.asm, "    {mn} {src}, [x16, #0]");
        }
    }

    /// Copy `sz` bytes between two state-frame offsets (`[x19 + dst_off] = [x19 + src_off]`).
    fn emit_copy_state(&mut self, dst_off: u32, src_off: u32, sz: u16) {
        if dst_off == src_off || sz == 0 {
            return;
        }
        let mut off = 0u32;
        let total = u32::from(sz);
        while off + 8 <= total {
            self.emit_load_state(0, src_off + off, 8, false);
            self.emit_store_state(0, dst_off + off, 8);
            off += 8;
        }
        while off + 4 <= total {
            self.emit_load_state(0, src_off + off, 4, false);
            self.emit_store_state(0, dst_off + off, 4);
            off += 4;
        }
        while off + 2 <= total {
            self.emit_load_state(0, src_off + off, 2, false);
            self.emit_store_state(0, dst_off + off, 2);
            off += 2;
        }
        while off < total {
            self.emit_load_state(0, src_off + off, 1, false);
            self.emit_store_state(0, dst_off + off, 1);
            off += 1;
        }
    }

    fn slot_off(&self, fid: u32, slot: SlotId) -> u32 {
        self.layout.slot_offs[fid as usize][slot as usize]
    }

    fn val_off(&self, fid: u32, vid: ValueId) -> u32 {
        self.layout.val_offs[&(fid, vid)]
    }

    fn val_size(&self, fid: u32, vid: ValueId) -> u16 {
        self.layout.val_sizes.get(&(fid, vid)).copied().unwrap_or(4)
    }

    fn emit_program(&mut self) -> Result<(), String> {
        let _ = writeln!(
            self.asm,
            "// Generated by aun-aarch64 (ARMv8-A 64-bit, {:?}, {:?})",
            self.dialect, self.state_model
        );
        match self.dialect {
            AsmDialect::Darwin => {
                let _ = writeln!(self.asm, ".section __TEXT,__text,regular,pure_instructions");
                let _ = writeln!(self.asm, ".p2align 2\n");
            }
            AsmDialect::Elf => {
                let _ = writeln!(self.asm, ".text");
                let _ = writeln!(self.asm, ".balign 4\n");
            }
        }

        // In Context mode, emit `aun_state_init(void *ctx)`.
        if self.state_model == StateModel::Context {
            self.emit_context_init();
        }

        // Emit exported AAPCS64 C wrappers for every `pub fn`.
        for (idx, f) in self.program.functions.iter().enumerate() {
            if f.is_test || f.blocks.is_empty() || !f.is_pub {
                continue;
            }
            self.emit_export_wrapper(idx as u32)?;
        }

        // Emit internal functions in parallel (all assume `x19` already holds state base).
        let fids: Vec<u32> = self
            .program
            .functions
            .iter()
            .enumerate()
            .filter(|(_, f)| !f.is_test && !f.blocks.is_empty())
            .map(|(idx, _)| idx as u32)
            .collect();
        let _t_cg =
            aun_ir::timings::phase_detail("aarch64::codegen", || format!("{} fns", fids.len()));
        let (prog, layout, dialect, sm) =
            (self.program, self.layout, self.dialect, self.state_model);
        let parts: Vec<Result<String, String>> =
            aun_ir::parallel::par_map_indexed(&fids, |_, &fid| {
                let mut local = Codegen::new(prog, layout, dialect, sm);
                local.lbl_scope = Some(fid);
                local.emit_internal_function(fid)?;
                Ok(local.asm)
            });
        for part in parts {
            self.asm.push_str(&part?);
        }

        // Emit `.rodata` for immutable ROM globals and (in Context mode) non-zero init templates.
        let mut has_rodata = false;
        let ro_header = |asm: &mut String, dialect: AsmDialect| match dialect {
            AsmDialect::Darwin => {
                let _ = writeln!(asm, "\n.section __TEXT,__const");
                let _ = writeln!(asm, ".p2align 3");
            }
            AsmDialect::Elf => {
                let _ = writeln!(asm, "\n.section .rodata");
                let _ = writeln!(asm, ".balign 8");
            }
        };

        for (idx, g) in self.program.globals.iter().enumerate() {
            if !matches!(self.layout.global_locs.get(&idx), Some(GlobalLoc::Rom(_))) {
                continue;
            }
            if !has_rodata {
                ro_header(&mut self.asm, self.dialect);
                has_rodata = true;
            }
            let lbl = self.local_sym(&format!("__aun_ro_{idx}"));
            let sz = type_size(self.program, &g.ty).max(1) as usize;
            let _ = writeln!(self.asm, "{lbl}:");
            let mut bytes = vec![0u8; sz];
            let n = g.init.len().min(sz);
            bytes[..n].copy_from_slice(&g.init[..n]);
            emit_byte_directives(&mut self.asm, &bytes);
        }

        if self.state_model == StateModel::Context {
            for (idx, (_, bytes)) in self.layout.ram_inits.iter().enumerate() {
                if !has_rodata {
                    ro_header(&mut self.asm, self.dialect);
                    has_rodata = true;
                }
                let lbl = self.local_sym(&format!("__aun_init_{idx}"));
                let _ = writeln!(self.asm, "{lbl}:");
                emit_byte_directives(&mut self.asm, bytes);
            }
        }

        // In StaticBss mode, emit `__aun_ram` pre-initialized in `.data` (or `.bss` if all zero).
        if self.state_model == StateModel::StaticBss {
            let ram_lbl = self.local_sym("__aun_ram");
            if self.layout.ram_inits.is_empty() {
                match self.dialect {
                    AsmDialect::Darwin => {
                        let _ = writeln!(
                            self.asm,
                            "\n.zerofill __DATA,__bss,{ram_lbl},{},4",
                            self.layout.total_state_size
                        );
                    }
                    AsmDialect::Elf => {
                        let _ = writeln!(self.asm, "\n.bss");
                        let _ = writeln!(self.asm, ".balign 16");
                        let _ = writeln!(self.asm, "{ram_lbl}:");
                        let _ = writeln!(self.asm, "    .zero {}", self.layout.total_state_size);
                    }
                }
            } else {
                match self.dialect {
                    AsmDialect::Darwin => {
                        let _ = writeln!(self.asm, "\n.section __DATA,__data");
                        let _ = writeln!(self.asm, ".p2align 4");
                    }
                    AsmDialect::Elf => {
                        let _ = writeln!(self.asm, "\n.data");
                        let _ = writeln!(self.asm, ".balign 16");
                    }
                }
                let _ = writeln!(self.asm, "{ram_lbl}:");
                let mut img = vec![0u8; self.layout.total_state_size as usize];
                for (off, bytes) in &self.layout.ram_inits {
                    let s = *off as usize;
                    img[s..s + bytes.len()].copy_from_slice(bytes);
                }
                emit_byte_directives(&mut self.asm, &img);
            }
        }

        Ok(())
    }

    fn emit_context_init(&mut self) {
        let sym = self.export_sym("aun_state_init");
        let _ = writeln!(self.asm, ".globl {sym}");
        let _ = writeln!(self.asm, "{sym}:");
        // x0 = void *ctx
        let zero_lp = self.fresh_lbl("ctx_zero_lp");
        let zero_dn = self.fresh_lbl("ctx_zero_dn");
        let _ = writeln!(self.asm, "    mov x1, x0");
        self.emit_mov_u64("x2", u64::from(self.layout.total_state_size));
        let _ = writeln!(self.asm, "{zero_lp}:");
        let _ = writeln!(self.asm, "    cbz x2, {zero_dn}");
        let _ = writeln!(self.asm, "    str xzr, [x1, #0]");
        let _ = writeln!(self.asm, "    add x1, x1, #8");
        let _ = writeln!(self.asm, "    sub x2, x2, #8");
        let _ = writeln!(self.asm, "    b {zero_lp}");
        let _ = writeln!(self.asm, "{zero_dn}:");

        for (idx, (off, bytes)) in self.layout.ram_inits.clone().iter().enumerate() {
            let lp = self.fresh_lbl("ctx_init_lp");
            let dn = self.fresh_lbl("ctx_init_dn");
            let init_lbl = self.local_sym(&format!("__aun_init_{idx}"));
            self.emit_adrp_add("x1", &init_lbl);
            if *off == 0 {
                let _ = writeln!(self.asm, "    mov x2, x0");
            } else if *off <= 4095 {
                let _ = writeln!(self.asm, "    add x2, x0, #{off}");
            } else {
                self.emit_mov_u64("x2", u64::from(*off));
                let _ = writeln!(self.asm, "    add x2, x0, x2");
            }
            self.emit_mov_u64("x3", bytes.len() as u64);
            let _ = writeln!(self.asm, "{lp}:");
            let _ = writeln!(self.asm, "    cbz x3, {dn}");
            let _ = writeln!(self.asm, "    ldrb w4, [x1, #0]");
            let _ = writeln!(self.asm, "    strb w4, [x2, #0]");
            let _ = writeln!(self.asm, "    add x1, x1, #1");
            let _ = writeln!(self.asm, "    add x2, x2, #1");
            let _ = writeln!(self.asm, "    sub x3, x3, #1");
            let _ = writeln!(self.asm, "    b {lp}");
            let _ = writeln!(self.asm, "{dn}:");
        }
        let _ = writeln!(self.asm, "    ret\n");
    }

    fn emit_export_wrapper(&mut self, fid: u32) -> Result<(), String> {
        let f = &self.program.functions[fid as usize];
        let export_name = f.export_name.as_deref().unwrap_or(&f.name);
        let sym = self.export_sym(export_name);
        let first_reg: u8 = if self.state_model == StateModel::Context {
            1
        } else {
            0
        };
        if (first_reg as usize) + f.param_count > 8 {
            return Err(format!(
                "AArch64 exported function `{}` exceeds 8 AAPCS64 register arguments",
                f.name
            ));
        }

        let _ = writeln!(self.asm, ".globl {sym}");
        let _ = writeln!(self.asm, "{sym}:");
        let _ = writeln!(self.asm, "    stp x29, x30, [sp, #-32]!");
        let _ = writeln!(self.asm, "    mov x29, sp");
        let _ = writeln!(self.asm, "    str x19, [sp, #16]");

        match self.state_model {
            StateModel::StaticBss => {
                let ram_lbl = self.local_sym("__aun_ram");
                self.emit_adrp_add("x19", &ram_lbl);
            }
            StateModel::Context => {
                let _ = writeln!(self.asm, "    mov x19, x0");
            }
        }

        let reg_n = self.reg_param_count(fid);
        for i in 0..f.param_count {
            let p_sz = type_size(self.program, &f.locals[i].ty);
            if !matches!(p_sz, 1 | 2 | 4 | 8) {
                return Err(format!(
                    "AArch64 exported function `{}` parameter `{}` has non-scalar size {p_sz}B (pass by `&T` / `&mut T`)",
                    f.name, f.locals[i].name
                ));
            }
            let src_reg = first_reg + (i as u8);
            if i < reg_n {
                // Internal function receives leading scalar params in `x0..x{reg_n-1}` (#266).
                if src_reg != (i as u8) {
                    if p_sz == 8 {
                        let _ = writeln!(self.asm, "    mov x{i}, x{src_reg}");
                    } else {
                        let _ = writeln!(self.asm, "    mov w{i}, w{src_reg}");
                    }
                }
            } else {
                let p_off = self.slot_off(fid, i as SlotId);
                self.emit_store_state(src_reg, p_off, p_sz);
            }
        }

        let internal = internal_fn_label(self.program, fid);
        let _ = writeln!(self.asm, "    bl {internal}");
        let _ = writeln!(self.asm, "    ldr x19, [sp, #16]");
        let _ = writeln!(self.asm, "    ldp x29, x30, [sp], #32");
        let _ = writeln!(self.asm, "    ret\n");
        Ok(())
    }

    fn const_val_ext(&self, v: ValueId, sz: u16, signed: bool) -> Option<u64> {
        let &(raw, _) = self.fn_consts.get(&v)?;
        Some(match (sz, signed) {
            (1, true) => (raw as u8 as i8 as i32 as u32) as u64,
            (1, false) => raw & 0xFF,
            (2, true) => (raw as u16 as i16 as i32 as u32) as u64,
            (2, false) => raw & 0xFFFF,
            (4, _) => raw & 0xFFFF_FFFF,
            _ => raw,
        })
    }

    fn emit_load_val(&mut self, dst_num: u8, fid: u32, v: ValueId, sz: u16, signed: bool) {
        if let Some(c) = self.const_val_ext(v, sz, signed) {
            if sz == 8 {
                self.emit_mov_u64(&format!("x{dst_num}"), c);
            } else {
                self.emit_mov_u32(&format!("w{dst_num}"), c as u32);
            }
            return;
        }
        if let Some(c) = self.reg.val_to_reg.get(&v).copied() {
            let r = AARCH64_REG_POOL[c.pool_idx as usize];
            if c.ext.satisfies(sz, signed) {
                if dst_num != r {
                    if sz == 8 {
                        let _ = writeln!(self.asm, "    mov x{dst_num}, x{r}");
                    } else {
                        let _ = writeln!(self.asm, "    mov w{dst_num}, w{r}");
                    }
                }
            } else {
                match (sz, signed) {
                    (8, _) => {
                        if dst_num != r {
                            let _ = writeln!(self.asm, "    mov x{dst_num}, x{r}");
                        }
                    }
                    (1, true) => {
                        let _ = writeln!(self.asm, "    sxtb w{dst_num}, w{r}");
                    }
                    (1, false) => {
                        let _ = writeln!(self.asm, "    uxtb w{dst_num}, w{r}");
                    }
                    (2, true) => {
                        let _ = writeln!(self.asm, "    sxth w{dst_num}, w{r}");
                    }
                    (2, false) => {
                        let _ = writeln!(self.asm, "    uxth w{dst_num}, w{r}");
                    }
                    _ => {
                        if dst_num != r {
                            let _ = writeln!(self.asm, "    mov w{dst_num}, w{r}");
                        }
                    }
                }
            }
            if let Some(rem) = self.reg.local_rem.get_mut(&v) {
                *rem = rem.saturating_sub(1);
                if *rem == 0 {
                    self.reg.free_slot(c.pool_idx);
                }
            }
            return;
        }
        if let Some(&r) = self
            .reg
            .alias_to_fn_reg
            .get(&v)
            .or_else(|| self.fn_val_regs.get(&v))
        {
            match (sz, signed) {
                (8, _) => {
                    if dst_num != r {
                        let _ = writeln!(self.asm, "    mov x{dst_num}, x{r}");
                    }
                }
                (1, true) => {
                    let _ = writeln!(self.asm, "    sxtb w{dst_num}, w{r}");
                }
                (1, false) => {
                    let _ = writeln!(self.asm, "    uxtb w{dst_num}, w{r}");
                }
                (2, true) => {
                    let _ = writeln!(self.asm, "    sxth w{dst_num}, w{r}");
                }
                (2, false) => {
                    let _ = writeln!(self.asm, "    uxth w{dst_num}, w{r}");
                }
                _ => {
                    if dst_num != r {
                        let _ = writeln!(self.asm, "    mov w{dst_num}, w{r}");
                    }
                }
            }
            if let Some(rem) = self.reg.local_rem.get_mut(&v) {
                *rem = rem.saturating_sub(1);
            }
            return;
        }
        let off = self.val_off(fid, v);
        self.emit_load_state(dst_num, off, sz, signed);
        if let Some(rem) = self.reg.local_rem.get_mut(&v) {
            *rem = rem.saturating_sub(1);
        }
    }

    /// Return a register number holding `v` extended to `(sz, signed)`.
    /// Uses `v`'s allocated pool register directly when already properly extended,
    /// avoiding `mov` ping-pong and redundant `uxtb`/`uxth` (#267).
    fn read_val_reg(&mut self, fallback: u8, fid: u32, v: ValueId, sz: u16, signed: bool) -> u8 {
        if let Some(c) = self.const_val_ext(v, sz, signed) {
            if sz == 8 {
                self.emit_mov_u64(&format!("x{fallback}"), c);
            } else {
                self.emit_mov_u32(&format!("w{fallback}"), c as u32);
            }
            return fallback;
        }
        if let Some(c) = self.reg.val_to_reg.get(&v).copied() {
            let r = AARCH64_REG_POOL[c.pool_idx as usize];
            let out_reg = if c.ext.satisfies(sz, signed) {
                r
            } else {
                match (sz, signed) {
                    (1, true) => {
                        let _ = writeln!(self.asm, "    sxtb w{fallback}, w{r}");
                        fallback
                    }
                    (1, false) => {
                        let _ = writeln!(self.asm, "    uxtb w{fallback}, w{r}");
                        fallback
                    }
                    (2, true) => {
                        let _ = writeln!(self.asm, "    sxth w{fallback}, w{r}");
                        fallback
                    }
                    (2, false) => {
                        let _ = writeln!(self.asm, "    uxth w{fallback}, w{r}");
                        fallback
                    }
                    _ => r,
                }
            };
            if let Some(rem) = self.reg.local_rem.get_mut(&v) {
                *rem = rem.saturating_sub(1);
                if *rem == 0 {
                    self.reg.free_slot(c.pool_idx);
                }
            }
            return out_reg;
        }
        if let Some(&r) = self
            .reg
            .alias_to_fn_reg
            .get(&v)
            .or_else(|| self.fn_val_regs.get(&v))
        {
            let out_reg = match (sz, signed) {
                (1, true) => {
                    let _ = writeln!(self.asm, "    sxtb w{fallback}, w{r}");
                    fallback
                }
                (1, false) => {
                    let _ = writeln!(self.asm, "    uxtb w{fallback}, w{r}");
                    fallback
                }
                (2, true) => {
                    let _ = writeln!(self.asm, "    sxth w{fallback}, w{r}");
                    fallback
                }
                (2, false) => {
                    let _ = writeln!(self.asm, "    uxth w{fallback}, w{r}");
                    fallback
                }
                _ => r,
            };
            if let Some(rem) = self.reg.local_rem.get_mut(&v) {
                *rem = rem.saturating_sub(1);
            }
            return out_reg;
        }
        let off = self.val_off(fid, v);
        self.emit_load_state(fallback, off, sz, signed);
        if let Some(rem) = self.reg.local_rem.get_mut(&v) {
            *rem = rem.saturating_sub(1);
        }
        fallback
    }

    /// Return a register number holding the low `sz` bytes of `v` without sign/zero extension (#276).
    fn read_val_reg_raw(&mut self, fallback: u8, fid: u32, v: ValueId, sz: u16) -> u8 {
        if let Some(&(c, _)) = self.fn_consts.get(&v) {
            if sz == 8 {
                self.emit_mov_u64(&format!("x{fallback}"), c);
            } else {
                self.emit_mov_u32(&format!("w{fallback}"), c as u32);
            }
            return fallback;
        }
        if let Some(c) = self.reg.val_to_reg.get(&v).copied() {
            let r = AARCH64_REG_POOL[c.pool_idx as usize];
            if let Some(rem) = self.reg.local_rem.get_mut(&v) {
                *rem = rem.saturating_sub(1);
                if *rem == 0 {
                    self.reg.free_slot(c.pool_idx);
                }
            }
            return r;
        }
        if let Some(&r) = self
            .reg
            .alias_to_fn_reg
            .get(&v)
            .or_else(|| self.fn_val_regs.get(&v))
        {
            if let Some(rem) = self.reg.local_rem.get_mut(&v) {
                *rem = rem.saturating_sub(1);
            }
            return r;
        }
        let off = self.val_off(fid, v);
        self.emit_load_state(fallback, off, sz, false);
        if let Some(rem) = self.reg.local_rem.get_mut(&v) {
            *rem = rem.saturating_sub(1);
        }
        fallback
    }

    /// Reserve a direct destination register for `dst` so 3-address instructions can
    /// write straight into the allocated register without routing through `x0`/`w0`.
    fn alloc_dst_reg(&mut self, dst: ValueId, sz: u16, fallback: u8) -> DstTarget {
        if let Some(&r) = self.fn_val_regs.get(&dst) {
            return DstTarget {
                reg_num: r,
                pool_idx: None,
                needs_ram: false,
            };
        }
        if matches!(sz, 1 | 2 | 4 | 8) {
            if self.reg.local_rem.contains_key(&dst) {
                if let Some(pool_idx) = self.reg.alloc_slot() {
                    return DstTarget {
                        reg_num: AARCH64_REG_POOL[pool_idx as usize],
                        pool_idx: Some(pool_idx),
                        needs_ram: false,
                    };
                }
            } else if self.reg.bb_uses.get(&dst).copied().unwrap_or(0) > 0
                && let Some(pool_idx) = self.reg.alloc_slot()
            {
                return DstTarget {
                    reg_num: AARCH64_REG_POOL[pool_idx as usize],
                    pool_idx: Some(pool_idx),
                    needs_ram: true,
                };
            }
        }
        DstTarget {
            reg_num: fallback,
            pool_idx: None,
            needs_ram: true,
        }
    }

    fn commit_dst_reg(&mut self, target: DstTarget, fid: u32, dst: ValueId, sz: u16, ext: ValExt) {
        if target.needs_ram {
            let off = self.val_off(fid, dst);
            self.emit_store_state(target.reg_num, off, sz);
        }
        if let Some(pool_idx) = target.pool_idx {
            self.reg.reg_owner[pool_idx as usize] = Some(dst);
            self.reg.val_to_reg.insert(
                dst,
                CachedVal {
                    pool_idx,
                    sz,
                    in_ram: target.needs_ram,
                    ext,
                },
            );
        }
    }

    fn emit_store_val(&mut self, src_num: u8, fid: u32, dst: ValueId, sz: u16) {
        self.emit_store_val_ext(src_num, fid, dst, sz, ValExt::Unknown);
    }

    fn emit_store_val_ext(&mut self, src_num: u8, fid: u32, dst: ValueId, sz: u16, ext: ValExt) {
        if let Some(&r) = self.fn_val_regs.get(&dst) {
            if r != src_num {
                if sz == 8 {
                    let _ = writeln!(self.asm, "    mov x{r}, x{src_num}");
                } else {
                    let _ = writeln!(self.asm, "    mov w{r}, w{src_num}");
                }
            }
            return;
        }
        if matches!(sz, 1 | 2 | 4 | 8)
            && self.reg.local_rem.contains_key(&dst)
            && let Some(pool_idx) = self.reg.alloc_slot()
        {
            let r = AARCH64_REG_POOL[pool_idx as usize];
            if r != src_num {
                if sz == 8 {
                    let _ = writeln!(self.asm, "    mov x{r}, x{src_num}");
                } else {
                    let _ = writeln!(self.asm, "    mov w{r}, w{src_num}");
                }
            }
            self.reg.reg_owner[pool_idx as usize] = Some(dst);
            self.reg.val_to_reg.insert(
                dst,
                CachedVal {
                    pool_idx,
                    sz,
                    in_ram: false,
                    ext,
                },
            );
            return;
        }
        let off = self.val_off(fid, dst);
        self.emit_store_state(src_num, off, sz);
        if matches!(sz, 1 | 2 | 4 | 8)
            && self.reg.bb_uses.get(&dst).copied().unwrap_or(0) > 0
            && let Some(pool_idx) = self.reg.alloc_slot()
        {
            let r = AARCH64_REG_POOL[pool_idx as usize];
            if r != src_num {
                if sz == 8 {
                    let _ = writeln!(self.asm, "    mov x{r}, x{src_num}");
                } else {
                    let _ = writeln!(self.asm, "    mov w{r}, w{src_num}");
                }
            }
            self.reg.reg_owner[pool_idx as usize] = Some(dst);
            self.reg.val_to_reg.insert(
                dst,
                CachedVal {
                    pool_idx,
                    sz,
                    in_ram: true,
                    ext,
                },
            );
        }
    }

    fn try_alias_identity_cast(&mut self, dst: ValueId, val: ValueId, sz: u16) -> bool {
        if !matches!(sz, 1 | 2 | 4 | 8) || !self.reg.local_rem.contains_key(&dst) {
            return false;
        }
        if self.reg.local_rem.get(&val).copied() == Some(1)
            && let Some(c) = self.reg.val_to_reg.remove(&val)
        {
            self.reg.local_rem.remove(&val);
            self.reg.reg_owner[c.pool_idx as usize] = Some(dst);
            self.reg.val_to_reg.insert(
                dst,
                CachedVal {
                    pool_idx: c.pool_idx,
                    sz,
                    in_ram: false,
                    ext: c.ext,
                },
            );
            return true;
        }
        false
    }

    fn flush_regs_to_ram(&mut self, fid: u32) {
        for i in 0..AARCH64_REG_POOL.len() {
            if let Some(vid) = self.reg.reg_owner[i].take()
                && let Some(c) = self.reg.val_to_reg.remove(&vid)
                && !c.in_ram
            {
                let off = self.val_off(fid, vid);
                let r = AARCH64_REG_POOL[c.pool_idx as usize];
                self.emit_store_state(r, off, c.sz);
            }
        }
    }

    /// Number of leading scalar parameters passed in `x0..x6` for internal AArch64 calls (#266).
    fn reg_param_count(&self, fid: u32) -> usize {
        let f = &self.program.functions[fid as usize];
        let mut n = 0;
        for i in 0..f.param_count.min(7) {
            let sz = type_size(self.program, &f.locals[i].ty);
            if matches!(sz, 1 | 2 | 4 | 8) {
                n += 1;
            } else {
                break;
            }
        }
        n
    }

    fn emit_internal_function(&mut self, fid: u32) -> Result<(), String> {
        let f = &self.program.functions[fid as usize];
        let lbl = internal_fn_label(self.program, fid);

        let phi_copies = collect_phi_copies(self.program, fid);
        let mut phi_vals: std::collections::HashSet<ValueId> = std::collections::HashSet::new();
        let mut total_uses: HashMap<ValueId, usize> = HashMap::new();
        let mut must_be_in_ram: std::collections::HashSet<ValueId> =
            std::collections::HashSet::new();

        for bb in &f.blocks {
            for inst in &bb.insts {
                if let IrInst::Phi { dst, incoming, .. } = inst {
                    phi_vals.insert(*dst);
                    for &(_, val) in incoming {
                        phi_vals.insert(val);
                        *total_uses.entry(val).or_default() += 1;
                    }
                    continue;
                }
                match inst {
                    IrInst::StateTransition {
                        machine_addr,
                        field_vals,
                        ..
                    } => {
                        must_be_in_ram.insert(*machine_addr);
                        for &(_, fv, _) in field_vals {
                            must_be_in_ram.insert(fv);
                        }
                    }
                    IrInst::StateDispatch {
                        dst,
                        machine_addr,
                        args,
                        ..
                    } => {
                        if let Some(d) = dst {
                            must_be_in_ram.insert(*d);
                        }
                        must_be_in_ram.insert(*machine_addr);
                        for &arg in args {
                            must_be_in_ram.insert(arg);
                        }
                    }
                    IrInst::InlineAsm(asm) => {
                        for &(_, v, _) in &asm.inputs {
                            must_be_in_ram.insert(v);
                        }
                        for &(_, v, _) in &asm.outputs {
                            must_be_in_ram.insert(v);
                        }
                    }
                    _ => {}
                }
                inst.for_each_use(|v| *total_uses.entry(v).or_default() += 1);
            }
            match bb.term {
                Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } => {
                    *total_uses.entry(v).or_default() += 1;
                }
                Terminator::Return(None) | Terminator::Goto(_) | Terminator::Unreachable => {}
            }
        }

        // Function-wide cross-block register allocation into callee-saved `x20..x28` (#270).
        let mut fn_val_sizes: HashMap<ValueId, u16> = HashMap::new();
        for (&(v_fid, vid), &sz) in &self.layout.val_sizes {
            if v_fid == fid && !must_be_in_ram.contains(&vid) {
                fn_val_sizes.insert(vid, sz);
            }
        }
        let cb_alloc = aun_ir::regalloc::allocate_cross_block_regs(
            self.program,
            f,
            &fn_val_sizes,
            8,
            AARCH64_CALLEE_POOL.len() as u8,
        );
        self.fn_slot_regs.clear();
        for (sid, c) in cb_alloc.slot_regs {
            self.fn_slot_regs
                .insert(sid, AARCH64_CALLEE_POOL[c as usize]);
        }
        self.fn_val_regs.clear();
        for (vid, c) in cb_alloc.val_regs {
            if !must_be_in_ram.contains(&vid) {
                self.fn_val_regs
                    .insert(vid, AARCH64_CALLEE_POOL[c as usize]);
            }
        }
        self.fn_consts = aun_ir::regalloc::collect_fn_consts(self.program, f, 8, &must_be_in_ram);
        self.fn_callee_saved_count = cb_alloc.num_used;

        let save_pairs = u32::from(self.fn_callee_saved_count).div_ceil(2);
        let frame_bytes = 16 + save_pairs * 16;

        let _ = writeln!(self.asm, "{lbl}:");
        let _ = writeln!(self.asm, "    stp x29, x30, [sp, #-{frame_bytes}]!");
        let _ = writeln!(self.asm, "    mov x29, sp");
        for p in 0..save_pairs as usize {
            let off = 16 + p * 16;
            let ra = AARCH64_CALLEE_POOL[p * 2];
            if p * 2 + 1 < self.fn_callee_saved_count as usize {
                let rb = AARCH64_CALLEE_POOL[p * 2 + 1];
                let _ = writeln!(self.asm, "    stp x{ra}, x{rb}, [sp, #{off}]");
            } else {
                let _ = writeln!(self.asm, "    str x{ra}, [sp, #{off}]");
            }
        }

        // Initialize scalar parameters into their promoted callee-saved registers or local slots.
        let reg_params = self.reg_param_count(fid);
        for i in 0..reg_params {
            let sid = i as SlotId;
            let p_sz = type_size(self.program, &f.locals[i].ty);
            if let Some(&r) = self.fn_slot_regs.get(&sid) {
                if p_sz == 8 {
                    let _ = writeln!(self.asm, "    mov x{r}, x{i}");
                } else {
                    let _ = writeln!(self.asm, "    mov w{r}, w{i}");
                }
            } else {
                let p_off = self.slot_off(fid, sid);
                self.emit_store_state(i as u8, p_off, p_sz);
            }
        }
        for i in reg_params..f.param_count {
            let sid = i as SlotId;
            if let Some(&r) = self.fn_slot_regs.get(&sid) {
                let p_sz = type_size(self.program, &f.locals[i].ty);
                let p_off = self.slot_off(fid, sid);
                self.emit_load_state(r, p_off, p_sz, is_signed_ty(&f.locals[i].ty));
            }
        }

        let emit_order = aun_ir::cfg::compute_bb_emit_order(f);
        for (pos, &bi) in emit_order.iter().enumerate() {
            let bb = &f.blocks[bi];
            let next_bb = emit_order.get(pos + 1).map(|&nbi| f.blocks[nbi].id);
            self.reg.reset_block();
            for inst in &bb.insts {
                if matches!(inst, IrInst::Phi { .. }) {
                    continue;
                }
                inst.for_each_use(|v| *self.reg.bb_uses.entry(v).or_default() += 1);
            }
            match bb.term {
                Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } => {
                    *self.reg.bb_uses.entry(v).or_default() += 1;
                }
                Terminator::Return(None) | Terminator::Goto(_) | Terminator::Unreachable => {}
            }
            for inst in &bb.insts {
                if matches!(inst, IrInst::Phi { .. }) {
                    continue;
                }
                if let Some(dst) = inst.dst() {
                    let sz = self.val_size(fid, dst);
                    let bb_u = self.reg.bb_uses.get(&dst).copied().unwrap_or(0);
                    let tot_u = total_uses.get(&dst).copied().unwrap_or(0);
                    if matches!(sz, 1 | 2 | 4 | 8)
                        && bb_u > 0
                        && bb_u == tot_u
                        && !phi_vals.contains(&dst)
                        && !must_be_in_ram.contains(&dst)
                    {
                        self.reg.local_rem.insert(dst, bb_u);
                    }
                }
            }

            // Fuse trailing comparison BinOp directly into `Terminator::Branch` (#265).
            let fused_cmp = aun_ir::regalloc::detect_fused_cmp_branch(bb, &total_uses);
            let emit_end = if fused_cmp.is_some() {
                bb.insts.len() - 1
            } else {
                bb.insts.len()
            };

            let (le16_skip, le16_emit) = detect_aarch64_le16(
                self.program,
                self.layout,
                fid,
                &bb.insts[..emit_end],
                &total_uses,
                &self.fn_consts,
                &self.fn_val_regs,
            );

            let _ = writeln!(self.asm, "{lbl}__bb{}:", bb.id);
            let mut ii = 0usize;
            while ii < emit_end {
                if le16_skip.contains(&ii) {
                    ii += 1;
                    continue;
                }
                if let Some(&c) = le16_emit.get(&ii) {
                    let b_sz = self.val_size(fid, c.base);
                    let base_r = self.read_val_reg(1, fid, c.base, b_sz, false);
                    let dst_t = self.alloc_dst_reg(c.dst, c.dst_sz, 0);
                    let dr = dst_t.reg_num;
                    let (mn, umn) = if c.signed {
                        ("ldrsh", "ldursh")
                    } else {
                        ("ldrh", "ldurh")
                    };
                    if let Some(off) = c.byte_offset {
                        if off % 2 == 0 {
                            let _ = writeln!(self.asm, "    {mn} w{dr}, [x{base_r}, #{off}]");
                        } else if off <= 255 {
                            let _ = writeln!(self.asm, "    {umn} w{dr}, [x{base_r}, #{off}]");
                        } else {
                            let _ = writeln!(self.asm, "    add x1, x{base_r}, #{off}");
                            let _ = writeln!(self.asm, "    {mn} w{dr}, [x1, #0]");
                        }
                    } else {
                        let idx_sz = self.val_size(fid, c.index);
                        let idx_r = self.read_val_reg(2, fid, c.index, idx_sz, false);
                        let _ = writeln!(self.asm, "    {mn} w{dr}, [x{base_r}, x{idx_r}]");
                    }
                    let ext = if c.signed {
                        ValExt::SignExt16
                    } else {
                        ValExt::ZeroExt16
                    };
                    self.commit_dst_reg(dst_t, fid, c.dst, c.dst_sz, ext);
                    ii += 1;
                    continue;
                }
                // Zero-instruction alias when loading a callee-saved promoted `LocalSlot`
                // into a block-local SSA value, provided no intervening instruction clobbers
                // `fn_r` (via any slot or cross-block SSA value sharing `fn_r`) before `dst`'s
                // last use (#270, #272).
                if let IrInst::LoadLocal { dst, slot, ty } = &bb.insts[ii]
                    && let Some(&fn_r) = self.fn_slot_regs.get(slot)
                    && matches!(type_size(self.program, ty), 1 | 2 | 4 | 8)
                    && self.reg.local_rem.contains_key(dst)
                    && !self.fn_val_regs.contains_key(dst)
                    && aun_ir::regalloc::can_alias_load_local_to_fn_reg(
                        bb,
                        ii,
                        *dst,
                        *slot,
                        fn_r,
                        &self.fn_slot_regs,
                        &self.fn_val_regs,
                    )
                {
                    self.reg.alias_to_fn_reg.insert(*dst, fn_r);
                    ii += 1;
                    continue;
                }
                // Zero-instruction alias for same-width identity `Cast` whose sole use is
                // the immediately following instruction (#276).
                if ii + 1 < emit_end
                    && let IrInst::Cast {
                        dst,
                        val,
                        from_ty,
                        to_ty,
                    } = &bb.insts[ii]
                    && !matches!(from_ty, IrType::Fixed { .. })
                    && !matches!(to_ty, IrType::Fixed { .. })
                    && type_size(self.program, from_ty) == type_size(self.program, to_ty)
                    && matches!(type_size(self.program, to_ty), 1 | 2 | 4 | 8)
                    && total_uses.get(dst).copied().unwrap_or(0) == 1
                    && !self.fn_val_regs.contains_key(dst)
                    && bb.insts[ii + 1].uses_val(*dst)
                    && let Some(&fn_r) = self
                        .reg
                        .alias_to_fn_reg
                        .get(val)
                        .or_else(|| self.fn_val_regs.get(val))
                {
                    self.reg.alias_to_fn_reg.insert(*dst, fn_r);
                    ii += 1;
                    continue;
                }
                // Fuse `FieldAddr` + immediately following `LoadPtr`/`StorePtr` into `[xBase, #imm]`.
                if ii + 1 < emit_end
                    && let IrInst::FieldAddr {
                        dst: fa_dst,
                        base,
                        byte_offset,
                    } = &bb.insts[ii]
                    && total_uses.get(fa_dst).copied().unwrap_or(0) == 1
                {
                    match &bb.insts[ii + 1] {
                        IrInst::LoadPtr { dst, addr, ty, .. }
                            if *addr == *fa_dst
                                && matches!(type_size(self.program, ty), 1 | 2 | 4 | 8) =>
                        {
                            let sz = type_size(self.program, ty);
                            if *byte_offset % sz == 0
                                && u32::from(*byte_offset) <= 4095 * u32::from(sz)
                            {
                                let b_sz = self.val_size(fid, *base);
                                let base_r = self.read_val_reg(1, fid, *base, b_sz, false);
                                let dst_t = self.alloc_dst_reg(*dst, sz, 0);
                                let dr = dst_t.reg_num;
                                let (mn, reg) = match sz {
                                    1 => ("ldrb", format!("w{dr}")),
                                    2 => ("ldrh", format!("w{dr}")),
                                    4 => ("ldr", format!("w{dr}")),
                                    _ => ("ldr", format!("x{dr}")),
                                };
                                let _ = writeln!(
                                    self.asm,
                                    "    {mn} {reg}, [x{base_r}, #{byte_offset}]"
                                );
                                self.commit_dst_reg(
                                    dst_t,
                                    fid,
                                    *dst,
                                    sz,
                                    ValExt::from_load(sz, false),
                                );
                                ii += 2;
                                continue;
                            }
                        }
                        IrInst::StorePtr { addr, val, ty, .. }
                            if *addr == *fa_dst
                                && matches!(type_size(self.program, ty), 1 | 2 | 4 | 8) =>
                        {
                            let sz = type_size(self.program, ty);
                            if *byte_offset % sz == 0
                                && u32::from(*byte_offset) <= 4095 * u32::from(sz)
                            {
                                let b_sz = self.val_size(fid, *base);
                                let base_r = self.read_val_reg(1, fid, *base, b_sz, false);
                                let val_r = self.read_val_reg(0, fid, *val, sz, false);
                                let (mn, reg) = match sz {
                                    1 => ("strb", format!("w{val_r}")),
                                    2 => ("strh", format!("w{val_r}")),
                                    4 => ("str", format!("w{val_r}")),
                                    _ => ("str", format!("x{val_r}")),
                                };
                                let _ = writeln!(
                                    self.asm,
                                    "    {mn} {reg}, [x{base_r}, #{byte_offset}]"
                                );
                                ii += 2;
                                continue;
                            }
                        }
                        _ => {}
                    }
                }
                // Fuse `IndexAddr` + immediately following `LoadPtr`/`StorePtr` (#266).
                if ii + 1 < emit_end
                    && let IrInst::IndexAddr {
                        dst: idx_dst,
                        base,
                        index,
                        elem_size,
                        ..
                    } = &bb.insts[ii]
                    && total_uses.get(idx_dst).copied().unwrap_or(0) == 1
                    && matches!(*elem_size, 1 | 2 | 4 | 8)
                {
                    let shift = elem_size.trailing_zeros();
                    match &bb.insts[ii + 1] {
                        IrInst::LoadPtr { dst, addr, ty, .. }
                            if *addr == *idx_dst
                                && matches!(type_size(self.program, ty), 1 | 2 | 4 | 8) =>
                        {
                            let sz = type_size(self.program, ty);
                            let b_sz = self.val_size(fid, *base);
                            let idx_sz = self.val_size(fid, *index);
                            let base_r = self.read_val_reg(1, fid, *base, b_sz, false);
                            let idx_r = self.read_val_reg(2, fid, *index, idx_sz, false);
                            let dst_t = self.alloc_dst_reg(*dst, sz, 0);
                            let dr = dst_t.reg_num;
                            let (mn, reg) = match sz {
                                1 => ("ldrb", format!("w{dr}")),
                                2 => ("ldrh", format!("w{dr}")),
                                4 => ("ldr", format!("w{dr}")),
                                _ => ("ldr", format!("x{dr}")),
                            };
                            if shift == 0 {
                                let _ = writeln!(self.asm, "    {mn} {reg}, [x{base_r}, x{idx_r}]");
                            } else if *elem_size == sz {
                                let _ = writeln!(
                                    self.asm,
                                    "    {mn} {reg}, [x{base_r}, x{idx_r}, lsl #{shift}]"
                                );
                            } else {
                                let _ = writeln!(
                                    self.asm,
                                    "    add x1, x{base_r}, x{idx_r}, lsl #{shift}"
                                );
                                let _ = writeln!(self.asm, "    {mn} {reg}, [x1, #0]");
                            }
                            self.commit_dst_reg(dst_t, fid, *dst, sz, ValExt::from_load(sz, false));
                            ii += 2;
                            continue;
                        }
                        IrInst::StorePtr { addr, val, ty, .. }
                            if *addr == *idx_dst
                                && matches!(type_size(self.program, ty), 1 | 2 | 4 | 8) =>
                        {
                            let sz = type_size(self.program, ty);
                            let b_sz = self.val_size(fid, *base);
                            let idx_sz = self.val_size(fid, *index);
                            let base_r = self.read_val_reg(1, fid, *base, b_sz, false);
                            let idx_r = self.read_val_reg(2, fid, *index, idx_sz, false);
                            let val_r = self.read_val_reg(0, fid, *val, sz, false);
                            let (mn, reg) = match sz {
                                1 => ("strb", format!("w{val_r}")),
                                2 => ("strh", format!("w{val_r}")),
                                4 => ("str", format!("w{val_r}")),
                                _ => ("str", format!("x{val_r}")),
                            };
                            if shift == 0 {
                                let _ = writeln!(self.asm, "    {mn} {reg}, [x{base_r}, x{idx_r}]");
                            } else if *elem_size == sz {
                                let _ = writeln!(
                                    self.asm,
                                    "    {mn} {reg}, [x{base_r}, x{idx_r}, lsl #{shift}]"
                                );
                            } else {
                                let _ = writeln!(
                                    self.asm,
                                    "    add x1, x{base_r}, x{idx_r}, lsl #{shift}"
                                );
                                let _ = writeln!(self.asm, "    {mn} {reg}, [x1, #0]");
                            }
                            ii += 2;
                            continue;
                        }
                        _ => {}
                    }
                }
                self.emit_inst(fid, &bb.insts[ii])?;
                ii += 1;
            }
            self.emit_terminator(fid, bb.id, next_bb, &bb.term, &lbl, &phi_copies, fused_cmp);
        }
        let _ = writeln!(self.asm);
        Ok(())
    }

    fn emit_phi_edge(
        &mut self,
        fid: u32,
        from_bb: BlockId,
        to_bb: BlockId,
        phi_copies: &PhiCopyMap,
    ) {
        let Some(copies) = phi_copies.get(&(from_bb, to_bb)) else {
            return;
        };
        // Parallel copy lowering (#270):
        // 1. Write all `* -> RAM` destinations first (does not clobber any callee-saved reg).
        // 2. Execute `Reg -> Reg` copies as a parallel move (breaking cycles via `x0`).
        // 3. Load all `RAM -> Reg` destinations last (all reg sources have been read).
        let mut reg_to_reg: Vec<(u8, u8, u16)> = Vec::new();
        let mut ram_to_reg: Vec<(u8, u32, u16)> = Vec::new();
        let mut const_to_reg: Vec<(u8, u64, u16)> = Vec::new();
        for &(dst_v, src_v, sz) in copies {
            let dst_reg = self.fn_val_regs.get(&dst_v).copied();
            if let Some(&(c, _)) = self.fn_consts.get(&src_v) {
                match dst_reg {
                    None => {
                        let dst_off = self.val_off(fid, dst_v);
                        if sz == 8 {
                            self.emit_mov_u64("x0", c);
                        } else {
                            self.emit_mov_u32("w0", c as u32);
                        }
                        self.emit_store_state(0, dst_off, sz);
                    }
                    Some(dr) => const_to_reg.push((dr, c, sz)),
                }
                continue;
            }
            let src_reg = self.fn_val_regs.get(&src_v).copied();
            match (dst_reg, src_reg) {
                (None, None) => {
                    let dst_off = self.val_off(fid, dst_v);
                    let src_off = self.val_off(fid, src_v);
                    self.emit_copy_state(dst_off, src_off, sz);
                }
                (None, Some(sr)) => {
                    let dst_off = self.val_off(fid, dst_v);
                    self.emit_store_state(sr, dst_off, sz);
                }
                (Some(dr), Some(sr)) => {
                    if dr != sr {
                        reg_to_reg.push((dr, sr, sz));
                    }
                }
                (Some(dr), None) => {
                    let src_off = self.val_off(fid, src_v);
                    ram_to_reg.push((dr, src_off, sz));
                }
            }
        }
        while !reg_to_reg.is_empty() {
            if let Some(pos) = reg_to_reg
                .iter()
                .position(|&(dr, _, _)| !reg_to_reg.iter().any(|&(_, sr, _)| sr == dr))
            {
                let (dr, sr, sz) = reg_to_reg.swap_remove(pos);
                if sz == 8 {
                    let _ = writeln!(self.asm, "    mov x{dr}, x{sr}");
                } else {
                    let _ = writeln!(self.asm, "    mov w{dr}, w{sr}");
                }
            } else {
                // Pure cycle: save one source into `x0` to break it.
                let (_, sr, sz) = reg_to_reg[0];
                if sz == 8 {
                    let _ = writeln!(self.asm, "    mov x0, x{sr}");
                } else {
                    let _ = writeln!(self.asm, "    mov w0, w{sr}");
                }
                for entry in &mut reg_to_reg {
                    if entry.1 == sr {
                        entry.1 = 0;
                    }
                }
            }
        }
        for (dr, src_off, sz) in ram_to_reg {
            self.emit_load_state(dr, src_off, sz, false);
        }
        for (dr, c, sz) in const_to_reg {
            if sz == 8 {
                self.emit_mov_u64(&format!("x{dr}"), c);
            } else {
                self.emit_mov_u32(&format!("w{dr}"), c as u32);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_terminator(
        &mut self,
        fid: u32,
        cur_bb: BlockId,
        next_bb: Option<BlockId>,
        term: &Terminator,
        fn_lbl: &str,
        phi_copies: &PhiCopyMap,
        fused_cmp: Option<(IrBinOp, &IrType, ValueId, ValueId)>,
    ) {
        match term {
            Terminator::Goto(target) => {
                self.emit_phi_edge(fid, cur_bb, *target, phi_copies);
                if next_bb != Some(*target) {
                    let _ = writeln!(self.asm, "    b {fn_lbl}__bb{target}");
                }
            }
            Terminator::Branch {
                cond,
                then_bb,
                else_bb,
            } => {
                let (br_true, br_false) = if let Some((op, ty, lhs, rhs)) = fused_cmp {
                    let signed = is_signed_ty(ty);
                    let l_sz = self.val_size(fid, lhs);
                    let pfx = if l_sz == 8 { "x" } else { "w" };
                    let eff_op = if let Some(rc) =
                        self.const_val_ext(rhs, l_sz, signed).filter(|&c| c <= 4095)
                    {
                        let lr = self.read_val_reg(0, fid, lhs, l_sz, signed);
                        let _ = writeln!(self.asm, "    cmp {pfx}{lr}, #{rc}");
                        op
                    } else if let Some(lc) =
                        self.const_val_ext(lhs, l_sz, signed).filter(|&c| c <= 4095)
                    {
                        let rr = self.read_val_reg(0, fid, rhs, l_sz, signed);
                        let _ = writeln!(self.asm, "    cmp {pfx}{rr}, #{lc}");
                        match op {
                            IrBinOp::Lt => IrBinOp::Gt,
                            IrBinOp::Le => IrBinOp::Ge,
                            IrBinOp::Gt => IrBinOp::Lt,
                            IrBinOp::Ge => IrBinOp::Le,
                            other => other,
                        }
                    } else {
                        let lr = self.read_val_reg(0, fid, lhs, l_sz, signed);
                        let rr = self.read_val_reg(1, fid, rhs, l_sz, signed);
                        let _ = writeln!(self.asm, "    cmp {pfx}{lr}, {pfx}{rr}");
                        op
                    };
                    match (eff_op, signed) {
                        (IrBinOp::Eq, _) => ("b.eq", "b.ne"),
                        (IrBinOp::Ne, _) => ("b.ne", "b.eq"),
                        (IrBinOp::Lt, false) => ("b.lo", "b.hs"),
                        (IrBinOp::Le, false) => ("b.ls", "b.hi"),
                        (IrBinOp::Gt, false) => ("b.hi", "b.ls"),
                        (IrBinOp::Ge, false) => ("b.hs", "b.lo"),
                        (IrBinOp::Lt, true) => ("b.lt", "b.ge"),
                        (IrBinOp::Le, true) => ("b.le", "b.gt"),
                        (IrBinOp::Gt, true) => ("b.gt", "b.le"),
                        (IrBinOp::Ge, true) => ("b.ge", "b.lt"),
                        _ => unreachable!(),
                    }
                } else {
                    let cr = self.read_val_reg(0, fid, *cond, 1, false);
                    let bt = if cr == 0 {
                        "cbnz w0,"
                    } else {
                        // Use a format string via owned branch mnemonic below? Keep simple:
                        ""
                    };
                    if !bt.is_empty() {
                        ("cbnz w0,", "cbz w0,")
                    } else {
                        let _ = writeln!(self.asm, "    cmp w{cr}, #0");
                        ("b.ne", "b.eq")
                    }
                };
                let has_then_phi = phi_copies
                    .get(&(cur_bb, *then_bb))
                    .is_some_and(|v| !v.is_empty());
                let has_else_phi = phi_copies
                    .get(&(cur_bb, *else_bb))
                    .is_some_and(|v| !v.is_empty());

                if !has_then_phi && !has_else_phi {
                    if next_bb == Some(*then_bb) {
                        let _ = writeln!(self.asm, "    {br_false} {fn_lbl}__bb{else_bb}");
                    } else if next_bb == Some(*else_bb) {
                        let _ = writeln!(self.asm, "    {br_true} {fn_lbl}__bb{then_bb}");
                    } else {
                        let _ = writeln!(self.asm, "    {br_false} {fn_lbl}__bb{else_bb}");
                        let _ = writeln!(self.asm, "    b {fn_lbl}__bb{then_bb}");
                    }
                } else if !has_else_phi {
                    let _ = writeln!(self.asm, "    {br_false} {fn_lbl}__bb{else_bb}");
                    self.emit_phi_edge(fid, cur_bb, *then_bb, phi_copies);
                    if next_bb != Some(*then_bb) {
                        let _ = writeln!(self.asm, "    b {fn_lbl}__bb{then_bb}");
                    }
                } else if !has_then_phi && next_bb == Some(*else_bb) {
                    let _ = writeln!(self.asm, "    {br_true} {fn_lbl}__bb{then_bb}");
                    self.emit_phi_edge(fid, cur_bb, *else_bb, phi_copies);
                } else {
                    let else_tramp = self.fresh_lbl("br_else");
                    let _ = writeln!(self.asm, "    {br_false} {else_tramp}");
                    self.emit_phi_edge(fid, cur_bb, *then_bb, phi_copies);
                    let _ = writeln!(self.asm, "    b {fn_lbl}__bb{then_bb}");
                    let _ = writeln!(self.asm, "{else_tramp}:");
                    self.emit_phi_edge(fid, cur_bb, *else_bb, phi_copies);
                    if next_bb != Some(*else_bb) {
                        let _ = writeln!(self.asm, "    b {fn_lbl}__bb{else_bb}");
                    }
                }
            }
            Terminator::Return(val) => {
                if let Some(v) = val {
                    let sz = self.val_size(fid, *v);
                    if matches!(sz, 1 | 2 | 4 | 8) {
                        self.emit_load_val(0, fid, *v, sz, false);
                    } else if sz > 0 {
                        let off = self.val_off(fid, *v);
                        self.emit_copy_state(self.layout.ret_buf_off, off, sz);
                    }
                }
                let save_pairs = u32::from(self.fn_callee_saved_count).div_ceil(2);
                let frame_bytes = 16 + save_pairs * 16;
                for p in 0..save_pairs as usize {
                    let off = 16 + p * 16;
                    let ra = AARCH64_CALLEE_POOL[p * 2];
                    if p * 2 + 1 < self.fn_callee_saved_count as usize {
                        let rb = AARCH64_CALLEE_POOL[p * 2 + 1];
                        let _ = writeln!(self.asm, "    ldp x{ra}, x{rb}, [sp, #{off}]");
                    } else {
                        let _ = writeln!(self.asm, "    ldr x{ra}, [sp, #{off}]");
                    }
                }
                let _ = writeln!(self.asm, "    ldp x29, x30, [sp], #{frame_bytes}");
                let _ = writeln!(self.asm, "    ret");
            }
            Terminator::Unreachable => {
                let _ = writeln!(self.asm, "    brk #1");
            }
        }
    }

    fn emit_inst(&mut self, fid: u32, inst: &IrInst) -> Result<(), String> {
        match inst {
            IrInst::Phi { .. } => {}
            IrInst::ConstInt { dst, val, ty } => {
                if self.fn_consts.contains_key(dst) {
                    return Ok(());
                }
                let sz = type_size(self.program, ty);
                let dst_t = self.alloc_dst_reg(*dst, sz, 0);
                let dr = dst_t.reg_num;
                let ext = if sz == 8 {
                    self.emit_mov_u64(&format!("x{dr}"), *val as u64);
                    ValExt::Full
                } else {
                    let masked = (*val as u32)
                        & match sz {
                            1 => 0xFF,
                            2 => 0xFFFF,
                            _ => 0xFFFF_FFFF,
                        };
                    self.emit_mov_u32(&format!("w{dr}"), masked);
                    ValExt::from_const_u32(masked, sz)
                };
                self.commit_dst_reg(dst_t, fid, *dst, sz, ext);
            }
            IrInst::ConstBool { dst, val } => {
                if self.fn_consts.contains_key(dst) {
                    return Ok(());
                }
                let dst_t = self.alloc_dst_reg(*dst, 1, 0);
                let dr = dst_t.reg_num;
                self.emit_mov_u32(&format!("w{dr}"), u32::from(*val));
                self.commit_dst_reg(dst_t, fid, *dst, 1, ValExt::ZeroExt8);
            }
            IrInst::FixedInt { dst, val, base, .. } => {
                let sz = base.byte_size();
                let masked = (*val)
                    & match sz {
                        1 => 0xFF,
                        2 => 0xFFFF,
                        _ => 0xFFFF_FFFF,
                    };
                let dst_t = self.alloc_dst_reg(*dst, sz, 0);
                let dr = dst_t.reg_num;
                self.emit_mov_u32(&format!("w{dr}"), masked);
                self.commit_dst_reg(dst_t, fid, *dst, sz, ValExt::from_const_u32(masked, sz));
            }
            IrInst::LoadLocal { dst, slot, ty } => {
                let sz = type_size(self.program, ty);
                if matches!(sz, 1 | 2 | 4 | 8)
                    && let Some(&fn_r) = self.fn_slot_regs.get(slot)
                {
                    let dst_t = self.alloc_dst_reg(*dst, sz, fn_r);
                    let dr = dst_t.reg_num;
                    if dr != fn_r {
                        if sz == 8 {
                            let _ = writeln!(self.asm, "    mov x{dr}, x{fn_r}");
                        } else {
                            let _ = writeln!(self.asm, "    mov w{dr}, w{fn_r}");
                        }
                    }
                    let ext = if sz >= 4 {
                        ValExt::Full
                    } else {
                        ValExt::Unknown
                    };
                    self.commit_dst_reg(dst_t, fid, *dst, sz, ext);
                    return Ok(());
                }
                let s = self.slot_off(fid, *slot);
                if matches!(sz, 1 | 2 | 4 | 8) {
                    let signed = is_signed_ty(ty);
                    let dst_t = self.alloc_dst_reg(*dst, sz, 0);
                    self.emit_load_state(dst_t.reg_num, s, sz, signed);
                    self.commit_dst_reg(dst_t, fid, *dst, sz, ValExt::from_load(sz, signed));
                } else {
                    let d = self.val_off(fid, *dst);
                    self.emit_copy_state(d, s, sz);
                }
            }
            IrInst::StoreLocal { slot, val, ty } => {
                let sz = type_size(self.program, ty);
                if matches!(sz, 1 | 2 | 4 | 8)
                    && let Some(&fn_r) = self.fn_slot_regs.get(slot)
                {
                    let vr = self.read_val_reg_raw(fn_r, fid, *val, sz);
                    if vr != fn_r {
                        if sz == 8 {
                            let _ = writeln!(self.asm, "    mov x{fn_r}, x{vr}");
                        } else {
                            let _ = writeln!(self.asm, "    mov w{fn_r}, w{vr}");
                        }
                    }
                    return Ok(());
                }
                let s = self.slot_off(fid, *slot);
                if matches!(sz, 1 | 2 | 4 | 8) {
                    let vr = self.read_val_reg_raw(0, fid, *val, sz);
                    self.emit_store_state(vr, s, sz);
                } else {
                    let v = self.val_off(fid, *val);
                    self.emit_copy_state(s, v, sz);
                }
            }
            IrInst::AddrLocal { dst, slot } => {
                let s = self.slot_off(fid, *slot);
                let dst_t = self.alloc_dst_reg(*dst, 8, 0);
                let dr = dst_t.reg_num;
                self.emit_state_addr(&format!("x{dr}"), s);
                self.commit_dst_reg(dst_t, fid, *dst, 8, ValExt::Full);
            }
            IrInst::AddrGlobal { dst, global } => {
                let dst_t = self.alloc_dst_reg(*dst, 8, 0);
                let dr = dst_t.reg_num;
                let reg = format!("x{dr}");
                match self.layout.global_locs[&(*global as usize)] {
                    GlobalLoc::Ram(off) => self.emit_state_addr(&reg, off),
                    GlobalLoc::Rom(idx) => {
                        let lbl = self.local_sym(&format!("__aun_ro_{idx}"));
                        self.emit_adrp_add(&reg, &lbl);
                    }
                }
                self.commit_dst_reg(dst_t, fid, *dst, 8, ValExt::Full);
            }
            IrInst::AddrFn { dst, target } => {
                let dst_t = self.alloc_dst_reg(*dst, 8, 0);
                let dr = dst_t.reg_num;
                let reg = format!("x{dr}");
                match target {
                    IrFnTarget::Fn(target_fid) => {
                        let lbl = internal_fn_label(self.program, *target_fid);
                        self.emit_adrp_add(&reg, &lbl);
                    }
                    IrFnTarget::Extern(eid) => {
                        let ext = &self.program.externs[*eid as usize];
                        let sym = self.export_sym(&ext.name);
                        self.emit_adrp_add(&reg, &sym);
                    }
                }
                self.commit_dst_reg(dst_t, fid, *dst, 8, ValExt::Full);
            }
            IrInst::LoadPtr { dst, addr, ty, .. } => {
                let sz = type_size(self.program, ty);
                if matches!(sz, 1 | 2 | 4 | 8) {
                    let addr_r = self.read_val_reg(1, fid, *addr, 8, false);
                    let dst_t = self.alloc_dst_reg(*dst, sz, 0);
                    let dr = dst_t.reg_num;
                    let (mn, reg) = match sz {
                        1 => ("ldrb", format!("w{dr}")),
                        2 => ("ldrh", format!("w{dr}")),
                        4 => ("ldr", format!("w{dr}")),
                        _ => ("ldr", format!("x{dr}")),
                    };
                    let _ = writeln!(self.asm, "    {mn} {reg}, [x{addr_r}, #0]");
                    self.commit_dst_reg(dst_t, fid, *dst, sz, ValExt::from_load(sz, false));
                } else {
                    self.emit_load_val(1, fid, *addr, 8, false);
                    let d = self.val_off(fid, *dst);
                    for i in 0..u32::from(sz) {
                        let _ = writeln!(self.asm, "    ldrb w0, [x1, #0]");
                        self.emit_store_state(0, d + i, 1);
                        if i + 1 < u32::from(sz) {
                            let _ = writeln!(self.asm, "    add x1, x1, #1");
                        }
                    }
                }
            }
            IrInst::StorePtr { addr, val, ty, .. } => {
                let sz = type_size(self.program, ty);
                if matches!(sz, 1 | 2 | 4 | 8) {
                    let addr_r = self.read_val_reg(1, fid, *addr, 8, false);
                    let val_r = self.read_val_reg(0, fid, *val, sz, false);
                    let (mn, reg) = match sz {
                        1 => ("strb", format!("w{val_r}")),
                        2 => ("strh", format!("w{val_r}")),
                        4 => ("str", format!("w{val_r}")),
                        _ => ("str", format!("x{val_r}")),
                    };
                    let _ = writeln!(self.asm, "    {mn} {reg}, [x{addr_r}, #0]");
                } else {
                    self.emit_load_val(1, fid, *addr, 8, false);
                    let v = self.val_off(fid, *val);
                    for i in 0..u32::from(sz) {
                        self.emit_load_state(0, v + i, 1, false);
                        let _ = writeln!(self.asm, "    strb w0, [x1, #0]");
                        if i + 1 < u32::from(sz) {
                            let _ = writeln!(self.asm, "    add x1, x1, #1");
                        }
                    }
                }
            }
            IrInst::IndexAddr {
                dst,
                base,
                index,
                elem_size,
                ..
            } => {
                let b_sz = self.val_size(fid, *base);
                let idx_sz = self.val_size(fid, *index);
                let base_r = self.read_val_reg(0, fid, *base, b_sz, false);
                let idx_r = self.read_val_reg(1, fid, *index, idx_sz, false);
                let dst_t = self.alloc_dst_reg(*dst, 8, 0);
                let dr = dst_t.reg_num;
                if *elem_size == 1 {
                    let _ = writeln!(self.asm, "    add x{dr}, x{base_r}, x{idx_r}");
                } else if elem_size.is_power_of_two() && *elem_size <= 16 {
                    let sh = elem_size.trailing_zeros();
                    let _ = writeln!(self.asm, "    add x{dr}, x{base_r}, x{idx_r}, lsl #{sh}");
                } else {
                    self.emit_mov_u64("x2", u64::from(*elem_size));
                    let _ = writeln!(self.asm, "    mul x1, x{idx_r}, x2");
                    let _ = writeln!(self.asm, "    add x{dr}, x{base_r}, x1");
                }
                self.commit_dst_reg(dst_t, fid, *dst, 8, ValExt::Full);
            }
            IrInst::FieldAddr {
                dst,
                base,
                byte_offset,
            } => {
                let b_sz = self.val_size(fid, *base);
                let base_r = self.read_val_reg(0, fid, *base, b_sz, false);
                let dst_t = self.alloc_dst_reg(*dst, 8, 0);
                let dr = dst_t.reg_num;
                if *byte_offset == 0 {
                    if dr != base_r {
                        let _ = writeln!(self.asm, "    mov x{dr}, x{base_r}");
                    }
                } else if *byte_offset <= 4095 {
                    let _ = writeln!(self.asm, "    add x{dr}, x{base_r}, #{byte_offset}");
                } else {
                    self.emit_mov_u64("x1", u64::from(*byte_offset));
                    let _ = writeln!(self.asm, "    add x{dr}, x{base_r}, x1");
                }
                self.commit_dst_reg(dst_t, fid, *dst, 8, ValExt::Full);
            }
            IrInst::Select {
                dst,
                ty,
                cond,
                true_val,
                false_val,
            } => {
                let sz = type_size(self.program, ty);
                let signed = is_signed_ty(ty);
                let pfx = if sz == 8 { "x" } else { "w" };
                let cr = self.read_val_reg(0, fid, *cond, 1, false);
                let tr = self.read_val_reg(1, fid, *true_val, sz, signed);
                let fr = self.read_val_reg(2, fid, *false_val, sz, signed);
                let dst_t = self.alloc_dst_reg(*dst, sz, 0);
                let dr = dst_t.reg_num;
                let _ = writeln!(self.asm, "    cmp w{cr}, #0");
                let _ = writeln!(self.asm, "    csel {pfx}{dr}, {pfx}{tr}, {pfx}{fr}, ne");
                self.commit_dst_reg(dst_t, fid, *dst, sz, ValExt::Unknown);
            }
            IrInst::MakeSlice { dst, ptr, len, .. } => {
                let d = self.val_off(fid, *dst);
                let l_sz = self.val_size(fid, *len);
                let pr = self.read_val_reg(0, fid, *ptr, 8, false);
                self.emit_store_state(pr, d, 8);
                let lr = self.read_val_reg(1, fid, *len, l_sz, false);
                self.emit_store_state(lr, d + 8, 8);
            }
            IrInst::SlicePtr { dst, slice, .. } => {
                let s = self.val_off(fid, *slice);
                let dst_t = self.alloc_dst_reg(*dst, 8, 0);
                self.emit_load_state(dst_t.reg_num, s, 8, false);
                self.commit_dst_reg(dst_t, fid, *dst, 8, ValExt::Full);
            }
            IrInst::SliceLen { dst, slice } => {
                let s = self.val_off(fid, *slice);
                let dst_t = self.alloc_dst_reg(*dst, 2, 0);
                self.emit_load_state(dst_t.reg_num, s + 8, 2, false);
                self.commit_dst_reg(dst_t, fid, *dst, 2, ValExt::ZeroExt16);
            }
            IrInst::MemCopy {
                dst_addr,
                src_addr,
                len,
            } => {
                self.emit_load_val(0, fid, *dst_addr, 8, false);
                self.emit_load_val(1, fid, *src_addr, 8, false);
                self.emit_mov_u64("x2", u64::from(*len));
                let lp = self.fresh_lbl("memcpy_lp");
                let dn = self.fresh_lbl("memcpy_dn");
                let _ = writeln!(self.asm, "{lp}:");
                let _ = writeln!(self.asm, "    cbz x2, {dn}");
                let _ = writeln!(self.asm, "    ldrb w3, [x1, #0]");
                let _ = writeln!(self.asm, "    strb w3, [x0, #0]");
                let _ = writeln!(self.asm, "    add x0, x0, #1");
                let _ = writeln!(self.asm, "    add x1, x1, #1");
                let _ = writeln!(self.asm, "    sub x2, x2, #1");
                let _ = writeln!(self.asm, "    b {lp}");
                let _ = writeln!(self.asm, "{dn}:");
            }
            IrInst::MemSet { dst_addr, val, len } => {
                self.emit_load_val(0, fid, *dst_addr, 8, false);
                self.emit_load_val(3, fid, *val, 1, false);
                self.emit_mov_u64("x2", u64::from(*len));
                let lp = self.fresh_lbl("memset_lp");
                let dn = self.fresh_lbl("memset_dn");
                let _ = writeln!(self.asm, "{lp}:");
                let _ = writeln!(self.asm, "    cbz x2, {dn}");
                let _ = writeln!(self.asm, "    strb w3, [x0, #0]");
                let _ = writeln!(self.asm, "    add x0, x0, #1");
                let _ = writeln!(self.asm, "    sub x2, x2, #1");
                let _ = writeln!(self.asm, "    b {lp}");
                let _ = writeln!(self.asm, "{dn}:");
            }
            IrInst::MemFill {
                dst_addr,
                elem_size,
                count,
            } => {
                if *count > 1 && *elem_size > 0 {
                    let total = u64::from(*elem_size) * u64::from(*count - 1);
                    self.emit_load_val(1, fid, *dst_addr, 8, false);
                    if *elem_size <= 4095 {
                        let _ = writeln!(self.asm, "    add x0, x1, #{elem_size}");
                    } else {
                        self.emit_mov_u64("x0", u64::from(*elem_size));
                        let _ = writeln!(self.asm, "    add x0, x1, x0");
                    }
                    self.emit_mov_u64("x2", total);
                    let lp = self.fresh_lbl("mfill_lp");
                    let dn = self.fresh_lbl("mfill_dn");
                    let _ = writeln!(self.asm, "{lp}:");
                    let _ = writeln!(self.asm, "    cbz x2, {dn}");
                    let _ = writeln!(self.asm, "    ldrb w3, [x1, #0]");
                    let _ = writeln!(self.asm, "    strb w3, [x0, #0]");
                    let _ = writeln!(self.asm, "    add x0, x0, #1");
                    let _ = writeln!(self.asm, "    add x1, x1, #1");
                    let _ = writeln!(self.asm, "    sub x2, x2, #1");
                    let _ = writeln!(self.asm, "    b {lp}");
                    let _ = writeln!(self.asm, "{dn}:");
                }
            }
            IrInst::Cast {
                dst,
                val,
                from_ty,
                to_ty,
                ..
            } => {
                let from_sz = type_size(self.program, from_ty);
                let to_sz = type_size(self.program, to_ty);
                if from_sz == to_sz
                    && !matches!(to_ty, IrType::Bool)
                    && self.try_alias_identity_cast(*dst, *val, to_sz)
                {
                    return Ok(());
                }
                let signed_from = is_signed_ty(from_ty);
                let src_r = self.read_val_reg(0, fid, *val, from_sz, signed_from);
                if matches!(to_ty, IrType::Bool) {
                    let dst_t = self.alloc_dst_reg(*dst, to_sz, 0);
                    let dr = dst_t.reg_num;
                    let _ = writeln!(self.asm, "    cmp w{src_r}, #0");
                    let _ = writeln!(self.asm, "    cset w{dr}, ne");
                    self.commit_dst_reg(dst_t, fid, *dst, to_sz, ValExt::ZeroExt8);
                } else {
                    let ext = if to_sz >= from_sz {
                        ValExt::from_load(from_sz, signed_from)
                    } else {
                        ValExt::Unknown
                    };
                    self.emit_store_val_ext(src_r, fid, *dst, to_sz, ext);
                }
            }
            IrInst::UnOp {
                dst, op, val, ty, ..
            } => {
                let sz = type_size(self.program, ty);
                let signed = is_signed_ty(ty);
                let src_r = self.read_val_reg(0, fid, *val, sz, signed);
                let dst_t = self.alloc_dst_reg(*dst, sz, 0);
                let dr = dst_t.reg_num;
                let ext = match op {
                    IrUnOp::Neg => {
                        let _ = writeln!(self.asm, "    neg w{dr}, w{src_r}");
                        if sz >= 4 {
                            ValExt::Full
                        } else {
                            ValExt::Unknown
                        }
                    }
                    IrUnOp::Not => {
                        if matches!(ty, IrType::Bool) {
                            let _ = writeln!(self.asm, "    cmp w{src_r}, #0");
                            let _ = writeln!(self.asm, "    cset w{dr}, eq");
                            ValExt::ZeroExt8
                        } else {
                            let _ = writeln!(self.asm, "    mvn w{dr}, w{src_r}");
                            if sz >= 4 {
                                ValExt::Full
                            } else {
                                ValExt::Unknown
                            }
                        }
                    }
                };
                self.commit_dst_reg(dst_t, fid, *dst, sz, ext);
            }
            IrInst::BinOp {
                dst,
                op,
                lhs,
                rhs,
                ty,
                ..
            } => {
                self.emit_binop(fid, *dst, *op, ty, *lhs, *rhs);
            }
            IrInst::Call {
                dst, func, args, ..
            } => {
                let callee = &self.program.functions[*func as usize];
                let reg_n = self.reg_param_count(*func).min(args.len());
                for (i, &arg) in args.iter().enumerate().skip(reg_n) {
                    let p_sz = type_size(self.program, &callee.locals[i].ty);
                    let p_off = self.slot_off(*func, i as SlotId);
                    if matches!(p_sz, 1 | 2 | 4 | 8) {
                        let ar = self.read_val_reg(0, fid, arg, p_sz, false);
                        self.emit_store_state(ar, p_off, p_sz);
                    } else {
                        let a_off = self.val_off(fid, arg);
                        self.emit_copy_state(p_off, a_off, p_sz);
                    }
                }
                for (i, &arg) in args.iter().enumerate().take(reg_n) {
                    let p_sz = type_size(self.program, &callee.locals[i].ty);
                    self.emit_load_val(i as u8, fid, arg, p_sz, false);
                }
                // Flush caller-saved x8..x15 before crossing the call boundary (does not touch x0..x6).
                self.flush_regs_to_ram(fid);
                let target = internal_fn_label(self.program, *func);
                let _ = writeln!(self.asm, "    bl {target}");
                if let Some(d_vid) = dst {
                    let ret_sz = type_size(self.program, &callee.ret_ty);
                    if matches!(ret_sz, 1 | 2 | 4 | 8) {
                        self.emit_store_val(0, fid, *d_vid, ret_sz);
                    } else if ret_sz > 0 {
                        let d_off = self.val_off(fid, *d_vid);
                        self.emit_copy_state(d_off, self.layout.ret_buf_off, ret_sz);
                    }
                }
            }
            IrInst::StateTag {
                dst,
                machine_addr,
                machine_id,
            } => {
                let tag_off = self.program.machines[*machine_id as usize].tag_offset;
                self.emit_load_val(1, fid, *machine_addr, 8, false);
                let _ = writeln!(self.asm, "    ldrb w0, [x1, #{tag_off}]");
                self.emit_store_val(0, fid, *dst, 1);
            }
            IrInst::StateTransition {
                machine_id,
                machine_addr,
                to_state,
                field_vals,
                ..
            } => {
                self.flush_regs_to_ram(fid);
                let m = &self.program.machines[*machine_id as usize];
                let tag_off = m.tag_offset;
                let payload_off = m.payload_offset;
                let p = self.val_off(fid, *machine_addr);

                let exit_hooks: Vec<(u8, u32)> = m
                    .states
                    .iter()
                    .filter_map(|st| st.on_exit.map(|fn_id| (st.id, fn_id)))
                    .collect();
                if !exit_hooks.is_empty() {
                    let exit_done = self.fresh_lbl("st_exit_done");
                    for (st_id, exit_fn) in exit_hooks {
                        let next_lbl = self.fresh_lbl("st_exit_next");
                        self.emit_load_state(1, p, 8, false);
                        let _ = writeln!(self.asm, "    ldrb w0, [x1, #{tag_off}]");
                        let _ = writeln!(self.asm, "    cmp w0, #{st_id}");
                        let _ = writeln!(self.asm, "    b.ne {next_lbl}");
                        if self.reg_param_count(exit_fn) >= 1 {
                            self.emit_load_state(0, p, 8, false);
                        } else {
                            let self_dst = self.slot_off(exit_fn, 0);
                            self.emit_copy_state(self_dst, p, 8);
                        }
                        let lbl = internal_fn_label(self.program, exit_fn);
                        let _ = writeln!(self.asm, "    bl {lbl}");
                        let _ = writeln!(self.asm, "    b {exit_done}\n{next_lbl}:");
                    }
                    let _ = writeln!(self.asm, "{exit_done}:");
                }

                self.emit_load_state(1, p, 8, false);
                self.emit_mov_u32("w0", u32::from(*to_state));
                let _ = writeln!(self.asm, "    strb w0, [x1, #{tag_off}]");
                for &(off, fv, ref fty) in field_vals {
                    let fsz = type_size(self.program, fty);
                    let fva = self.val_off(fid, fv);
                    let total_off = u32::from(payload_off + off);
                    self.emit_load_state(1, p, 8, false);
                    if total_off != 0 {
                        if total_off <= 4095 {
                            let _ = writeln!(self.asm, "    add x1, x1, #{total_off}");
                        } else {
                            self.emit_mov_u64("x2", u64::from(total_off));
                            let _ = writeln!(self.asm, "    add x1, x1, x2");
                        }
                    }
                    if matches!(fsz, 1 | 2 | 4 | 8) {
                        self.emit_load_state(0, fva, fsz, false);
                        let (mn, reg) = match fsz {
                            1 => ("strb", "w0"),
                            2 => ("strh", "w0"),
                            4 => ("str", "w0"),
                            _ => ("str", "x0"),
                        };
                        let _ = writeln!(self.asm, "    {mn} {reg}, [x1, #0]");
                    } else {
                        for i in 0..u32::from(fsz) {
                            self.emit_load_state(0, fva + i, 1, false);
                            let _ = writeln!(self.asm, "    strb w0, [x1, #0]");
                            if i + 1 < u32::from(fsz) {
                                let _ = writeln!(self.asm, "    add x1, x1, #1");
                            }
                        }
                    }
                }

                if let Some(enter_fn) = self.program.machines[*machine_id as usize]
                    .states
                    .get(*to_state as usize)
                    .and_then(|st| st.on_enter)
                {
                    if self.reg_param_count(enter_fn) >= 1 {
                        self.emit_load_state(0, p, 8, false);
                    } else {
                        let self_dst = self.slot_off(enter_fn, 0);
                        self.emit_copy_state(self_dst, p, 8);
                    }
                    let lbl = internal_fn_label(self.program, enter_fn);
                    let _ = writeln!(self.asm, "    bl {lbl}");
                }
            }
            IrInst::StateDispatch {
                dst,
                machine_id,
                method,
                machine_addr,
                args,
            } => {
                self.flush_regs_to_ram(fid);
                let m = &self.program.machines[*machine_id as usize];
                let tag_off = m.tag_offset;
                let p = self.val_off(fid, *machine_addr);
                let done_lbl = self.fresh_lbl("sdisp_done");
                for st in &m.states {
                    if let Some(&callee_id) = st.methods.get(method) {
                        let next_lbl = self.fresh_lbl("sdisp_next");
                        self.emit_load_state(1, p, 8, false);
                        let _ = writeln!(self.asm, "    ldrb w0, [x1, #{tag_off}]");
                        let _ = writeln!(self.asm, "    cmp w0, #{}", st.id);
                        let _ = writeln!(self.asm, "    b.ne {next_lbl}");
                        let callee = &self.program.functions[callee_id as usize];
                        let reg_n = self.reg_param_count(callee_id).min(1 + args.len());
                        if reg_n == 0 {
                            let self_dst = self.slot_off(callee_id, 0);
                            self.emit_copy_state(self_dst, p, 8);
                        }
                        for (i, &arg) in args.iter().enumerate() {
                            let param_idx = i + 1;
                            if param_idx >= reg_n {
                                let p_sz = type_size(self.program, &callee.locals[param_idx].ty);
                                let a_off = self.val_off(fid, arg);
                                let p_off = self.slot_off(callee_id, param_idx as SlotId);
                                self.emit_copy_state(p_off, a_off, p_sz);
                            }
                        }
                        if reg_n >= 1 {
                            self.emit_load_state(0, p, 8, false);
                        }
                        for (i, &arg) in args.iter().enumerate() {
                            let param_idx = i + 1;
                            if param_idx < reg_n {
                                let p_sz = type_size(self.program, &callee.locals[param_idx].ty);
                                let a_off = self.val_off(fid, arg);
                                self.emit_load_state(param_idx as u8, a_off, p_sz, false);
                            }
                        }
                        let target = internal_fn_label(self.program, callee_id);
                        let _ = writeln!(self.asm, "    bl {target}");
                        if let Some(d_vid) = dst {
                            let ret_sz = type_size(self.program, &callee.ret_ty);
                            let d_off = self.val_off(fid, *d_vid);
                            if matches!(ret_sz, 1 | 2 | 4 | 8) {
                                self.emit_store_state(0, d_off, ret_sz);
                            } else if ret_sz > 0 {
                                self.emit_copy_state(d_off, self.layout.ret_buf_off, ret_sz);
                            }
                        }
                        let _ = writeln!(self.asm, "    b {done_lbl}\n{next_lbl}:");
                    }
                }
                let _ = writeln!(self.asm, "{done_lbl}:");
            }
            IrInst::InlineAsm(asm) => {
                let aun_ir::InlineAsmInst {
                    template,
                    inputs,
                    outputs,
                    dst,
                    ..
                } = asm.as_ref();
                self.flush_regs_to_ram(fid);
                let parse_aarch64_reg_num = |r: &str| -> Result<u8, String> {
                    r.strip_prefix('w')
                        .or_else(|| r.strip_prefix('x'))
                        .and_then(|n| n.parse::<u8>().ok())
                        .ok_or_else(|| {
                            format!("AArch64 backend: invalid inline asm register `{r}`")
                        })
                };
                for (reg, val, ty) in inputs {
                    let rnum = parse_aarch64_reg_num(reg)?;
                    let sz = type_size(self.program, ty);
                    let off = self.val_off(fid, *val);
                    self.emit_load_state(rnum, off, sz, is_signed_ty(ty));
                }
                for line in template.lines() {
                    let t = line.trim();
                    if !t.is_empty() {
                        let _ = writeln!(self.asm, "    {t}");
                    }
                }
                if let Some((reg, dst_v, ty)) = dst {
                    let rnum = parse_aarch64_reg_num(reg)?;
                    let sz = type_size(self.program, ty);
                    self.emit_store_val(rnum, fid, *dst_v, sz);
                }
                if outputs.len() == 1 && parse_aarch64_reg_num(&outputs[0].0)? != 1 {
                    let (ref reg, addr_val, ref ty) = outputs[0];
                    let rnum = parse_aarch64_reg_num(reg)?;
                    let sz = type_size(self.program, ty);
                    let addr_off = self.val_off(fid, addr_val);
                    self.emit_load_state(1, addr_off, 8, false);
                    let (mn, src_r) = match sz {
                        1 => ("strb", format!("w{rnum}")),
                        2 => ("strh", format!("w{rnum}")),
                        4 => ("str", format!("w{rnum}")),
                        _ => ("str", format!("x{rnum}")),
                    };
                    let _ = writeln!(self.asm, "    {mn} {src_r}, [x1, #0]");
                } else if !outputs.is_empty() {
                    for (reg, _, _) in outputs {
                        let rnum = parse_aarch64_reg_num(reg)?;
                        let _ = writeln!(self.asm, "    str x{rnum}, [sp, #-16]!");
                    }
                    for (_, addr_val, ty) in outputs.iter().rev() {
                        let sz = type_size(self.program, ty);
                        let addr_off = self.val_off(fid, *addr_val);
                        let _ = writeln!(self.asm, "    ldr x0, [sp], #16");
                        self.emit_load_state(1, addr_off, 8, false);
                        let (mn, src_r) = match sz {
                            1 => ("strb", "w0"),
                            2 => ("strh", "w0"),
                            4 => ("str", "w0"),
                            _ => ("str", "x0"),
                        };
                        let _ = writeln!(self.asm, "    {mn} {src_r}, [x1, #0]");
                    }
                }
            }
            IrInst::Assert { cond, .. } | IrInst::Check { cond, .. } => {
                let ok = self.fresh_lbl("assert_ok");
                let cr = self.read_val_reg(0, fid, *cond, 1, false);
                let _ = writeln!(self.asm, "    cbnz w{cr}, {ok}");
                let _ = writeln!(self.asm, "    brk #1");
                let _ = writeln!(self.asm, "{ok}:");
            }
            IrInst::Panic { .. } => {
                let _ = writeln!(self.asm, "    brk #1");
            }
            other => {
                return Err(format!(
                    "AArch64 backend: unsupported IR instruction {other:?}"
                ));
            }
        }
        Ok(())
    }
}

fn prepare_aarch64_mir(program: &IrProgram, opts: &CompileOptions) -> aun_ir::pipeline::PreparedIr {
    let prep = aun_ir::pipeline::PrepareOptions::from_checks(
        opts.release,
        opts.check_overflow,
        opts.check_bounds,
        opts.check_transitions,
        opts.check_bank,
        opts.check_asserts,
        opts.check_range,
    );
    aun_ir::pipeline::prepare(program, TargetArch::Aarch64, &prep)
}

pub fn compile_aarch64(program: &IrProgram, opts: CompileOptions) -> Result<Aarch64Output, String> {
    let prog = prepare_aarch64_mir(program, &opts);
    let layout = compute_layout(&prog)?;
    let mut cg = Codegen::new(&prog, &layout, opts.dialect, opts.state_model);
    cg.emit_program()?;
    let asm_listing = crate::peephole::peephole_aarch64(&cg.asm);
    let c_header = generate_c_header(&prog, &layout, opts.state_model, &opts.module_name);

    Ok(Aarch64Output {
        variant: layout.variant,
        dialect: opts.dialect,
        state_model: opts.state_model,
        asm_listing,
        c_header,
        state_size_bytes: layout.total_state_size,
        max_stack_bytes: layout.max_stack_bytes,
    })
}
