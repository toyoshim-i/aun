//! JieLi `pi32v2` (32-bit RISC/DSP) code generator emitting JieLi Clang-compatible
//! ELF assembly with `r15`-pinned *Uchiguri* static state frames and `.ram_text` support.

use crate::header::generate_c_header;
use crate::layout::{CodeSpace, GlobalLoc, LayoutPi32v2, compute_layout, type_size};
use aun_ir::{
    BlockId, IrBinOp, IrFnTarget, IrInst, IrProgram, IrType, IrUnOp, Pi32v2Variant, SlotId,
    TargetArch, Terminator, ValueId,
};
use std::collections::HashMap;
use std::fmt::Write;

/// How the module's *Uchiguri* static state buffer is supplied at runtime.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum StateModel {
    /// Default: static `.data`/`.bss` buffer (`__aun_ram`) loaded via `r15 = __aun_ram`.
    #[default]
    StaticBss,
    /// Multi-instance / dual-core safe: caller passes `void *ctx` in `r0` (`r15 = r0`),
    /// initialized via `aun_state_init(void *ctx)`.
    Context,
}

#[derive(Debug, Clone)]
pub struct CompileOptions {
    pub release: bool,
    pub state_model: StateModel,
    pub module_name: String,
    pub sram_section: Option<String>,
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
            state_model: StateModel::StaticBss,
            module_name: "module".to_string(),
            sram_section: None,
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
            module_name: "module".to_string(),
            sram_section: None,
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
pub struct Pi32v2Output {
    pub variant: Pi32v2Variant,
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

pub(crate) fn is_signed_ty(ty: &IrType) -> bool {
    match ty {
        IrType::Int(it) => it.is_signed(),
        IrType::Fixed { base, .. } => base.is_signed(),
        _ => false,
    }
}

type PhiCopyMap = HashMap<(BlockId, BlockId), Vec<(ValueId, ValueId, u16)>>;

/// Callee-saved `pi32v2` register pool (`r4..r13`) used by `aun_ir::regalloc` for
/// function-wide cross-block locals and SSA values.
/// `r0..r3` are caller-saved scratch/arg regs, `r14` is reserved scratch, `r15` is Uchiguri base.
const PI32V2_CALLEE_POOL: [u8; 10] = [4, 5, 6, 7, 8, 9, 10, 11, 12, 13];

/// Tracks which out-of-line 64-bit multiply-shift helpers are needed and whether
/// any caller is in `.ram_text` (AC79 erratum mitigation).
#[derive(Default)]
struct HelperTracker {
    need_mul64_shr_s: bool,
    need_mul64_shr_u: bool,
    need_mul64_trunc_s: bool,
    need_div_fixed_u32: bool,
    need_div_fixed_s32: bool,
    in_sram: bool,
}

pub fn compile_pi32v2(program: &IrProgram, opts: CompileOptions) -> Result<Pi32v2Output, String> {
    let prep_opts = aun_ir::pipeline::PrepareOptions::from_checks(
        opts.release,
        opts.check_overflow,
        opts.check_bounds,
        opts.check_transitions,
        opts.check_bank,
        opts.check_asserts,
        opts.check_range,
    );
    let mut prepared = aun_ir::pipeline::prepare(program, TargetArch::Pi32v2, &prep_opts);

    let mut layout = compute_layout(&prepared, opts.sram_section.as_deref())?;
    if opts.release
        && aun_ir::cluster_osr::osr_adjacent_static_clusters(
            prepared.as_program_mut(),
            &layout.ram_global_addrs(),
            255,
            aun_ir::IntType::U32,
        )
    {
        layout = compute_layout(&prepared, opts.sram_section.as_deref())?;
    }
    let c_header = generate_c_header(&prepared, &layout, opts.state_model, &opts.module_name);

    let mut cg = CodegenPi32v2::new(&prepared, &layout, &opts);
    cg.emit_module()?;
    let raw_asm = cg.asm;
    let mut fn_ssa_offs: HashMap<String, std::collections::HashSet<u32>> = HashMap::new();
    for (&(fid, _), &off) in &layout.val_offs {
        let lbl = internal_fn_label(&prepared, fid);
        fn_ssa_offs.entry(lbl).or_default().insert(off);
    }
    let asm_listing = crate::peephole::peephole_pi32v2(&raw_asm, &fn_ssa_offs);

    Ok(Pi32v2Output {
        variant: layout.variant,
        state_model: opts.state_model,
        asm_listing,
        c_header,
        state_size_bytes: layout.total_state_size,
        max_stack_bytes: layout.max_stack_bytes,
    })
}

pub(crate) struct CodegenPi32v2<'a> {
    pub(crate) program: &'a IrProgram,
    pub(crate) layout: &'a LayoutPi32v2,
    opts: &'a CompileOptions,
    pub(crate) asm: String,
    lbl_counter: u32,
    helpers: HelperTracker,
    /// Cross-block register allocation for the currently emitted function.
    pub(crate) cur_slot_regs: HashMap<SlotId, u8>,
    pub(crate) cur_val_regs: HashMap<ValueId, u8>,
    pub(crate) cur_consts: HashMap<ValueId, (u64, u16)>,
    cur_code_space: CodeSpace,
    cur_has_calls: bool,
    cur_num_callee_regs: u8,
    addr_taken_fns: std::collections::BTreeSet<u32>,
}

impl<'a> CodegenPi32v2<'a> {
    fn new(program: &'a IrProgram, layout: &'a LayoutPi32v2, opts: &'a CompileOptions) -> Self {
        let helpers_in_sram = program.functions.iter().enumerate().any(|(fi, f)| {
            !f.is_test
                && layout.fn_code_space.get(fi).copied() == Some(CodeSpace::Sram)
                && f.blocks.iter().any(|b| {
                    b.insts.iter().any(|inst| match inst {
                        IrInst::BinOp {
                            op: IrBinOp::MulFixedTrunc | IrBinOp::Div,
                            ty: IrType::Fixed { base, frac_bits },
                            ..
                        } => *frac_bits > 0 && base.byte_size() == 4,
                        _ => false,
                    })
                })
        });
        Self {
            program,
            layout,
            opts,
            asm: String::with_capacity(8192),
            lbl_counter: 0,
            helpers: HelperTracker {
                in_sram: helpers_in_sram,
                ..Default::default()
            },
            cur_slot_regs: HashMap::new(),
            cur_val_regs: HashMap::new(),
            cur_consts: HashMap::new(),
            cur_code_space: CodeSpace::Xip,
            cur_has_calls: false,
            cur_num_callee_regs: 0,
            addr_taken_fns: std::collections::BTreeSet::new(),
        }
    }

    fn fresh_lbl(&mut self, prefix: &str) -> String {
        let id = self.lbl_counter;
        self.lbl_counter += 1;
        format!(".L_{prefix}_{id}")
    }

    fn bb_lbl(&self, fid: u32, bb: BlockId) -> String {
        format!(".L_f{fid}_bb{bb}")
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

    fn emit_section_for_space(&mut self, space: CodeSpace) {
        match space {
            CodeSpace::Xip => {
                let _ = writeln!(self.asm, "\t.text");
            }
            CodeSpace::Sram => {
                let _ = writeln!(
                    self.asm,
                    "\t.section\t{},\"ax\",@progbits",
                    self.layout.sram_section
                );
            }
        }
    }

    /// Emits a direct `call` within the same `CodeSpace`, or an indirect `r14 = sym; call r14`
    /// when crossing between XIP Flash (`0x0200_0000`) and SRAM (`0x01C0_0000`) (#433.3).
    fn emit_call_in_space(&mut self, target: &str, callee_space: CodeSpace) {
        if self.cur_code_space == callee_space {
            let _ = writeln!(self.asm, "\tcall {target}");
        } else {
            let _ = writeln!(self.asm, "\tr14 = {target}");
            let _ = writeln!(self.asm, "\tcall r14");
        }
    }

    /// Emits `r{dst} = imm` (32-bit immediate in a single `pi32v2` instruction).
    fn emit_mov_u32(&mut self, dst: u8, val: u32) {
        let _ = writeln!(self.asm, "\tr{dst} = {val}");
    }

    /// Computes `r{dst} = r{base} + off` using `r{tmp}` if `off` does not fit in small immediate.
    fn emit_add_imm(&mut self, dst: u8, base: u8, off: u32, tmp: u8) {
        if off == 0 {
            if dst != base {
                let _ = writeln!(self.asm, "\tr{dst} = r{base}");
            }
        } else if dst == base && off <= 127 {
            let _ = writeln!(self.asm, "\tr{dst} += {off}");
        } else {
            debug_assert!(tmp != base);
            self.emit_mov_u32(tmp, off);
            let _ = writeln!(self.asm, "\tr{dst} = r{base} + r{tmp}");
        }
    }

    /// Loads `sz` bytes (1, 2, or 4) from `[r{base} + off]` into `r{dst}`.
    fn emit_load_mem(&mut self, dst: u8, base: u8, off: u32, sz: u16, signed: bool, scratch: u8) {
        let ext = if signed { "(s)" } else { "(u)" };
        let fits_imm = match sz {
            1 => off <= 255,
            2 => off <= 510 && off.is_multiple_of(2),
            _ => off <= 1020 && off.is_multiple_of(4),
        };
        if fits_imm {
            match sz {
                1 => {
                    let _ = writeln!(self.asm, "\tr{dst} = b[r{base}+{off}] {ext}");
                }
                2 => {
                    let _ = writeln!(self.asm, "\tr{dst} = h[r{base}+{off}] {ext}");
                }
                _ => {
                    let _ = writeln!(self.asm, "\tr{dst} = [r{base}+{off}]");
                }
            }
        } else {
            self.emit_mov_u32(scratch, off);
            match sz {
                1 => {
                    let _ = writeln!(self.asm, "\tr{dst} = b[r{base}+r{scratch}] {ext}");
                }
                2 => {
                    let _ = writeln!(self.asm, "\tr{dst} = h[r{base}+r{scratch}] {ext}");
                }
                _ => {
                    let _ = writeln!(self.asm, "\tr{dst} = [r{base}+r{scratch}]");
                }
            }
        }
    }

    /// Stores `sz` bytes (1, 2, or 4) from `r{src}` to `[r{base} + off]`.
    fn emit_store_mem(&mut self, src: u8, base: u8, off: u32, sz: u16, scratch: u8) {
        let fits_imm = match sz {
            1 => off <= 255,
            2 => off <= 510 && off.is_multiple_of(2),
            _ => off <= 1020 && off.is_multiple_of(4),
        };
        if fits_imm {
            match sz {
                1 => {
                    let _ = writeln!(self.asm, "\tb[r{base}+{off}] = r{src}");
                }
                2 => {
                    let _ = writeln!(self.asm, "\th[r{base}+{off}] = r{src}");
                }
                _ => {
                    let _ = writeln!(self.asm, "\t[r{base}+{off}] = r{src}");
                }
            }
        } else {
            self.emit_mov_u32(scratch, off);
            match sz {
                1 => {
                    let _ = writeln!(self.asm, "\tb[r{base}+r{scratch}] = r{src}");
                }
                2 => {
                    let _ = writeln!(self.asm, "\th[r{base}+r{scratch}] = r{src}");
                }
                _ => {
                    let _ = writeln!(self.asm, "\t[r{base}+r{scratch}] = r{src}");
                }
            }
        }
    }

    /// Loads from the Uchiguri state frame (`r15 + off`).
    fn emit_load_state(&mut self, dst: u8, off: u32, sz: u16, signed: bool) {
        self.emit_load_mem(dst, 15, off, sz, signed, 14);
    }

    /// Stores into the Uchiguri state frame (`r15 + off`).
    fn emit_store_state(&mut self, src: u8, off: u32, sz: u16) {
        self.emit_store_mem(src, 15, off, sz, 14);
    }

    /// Copies `len` bytes inside the Uchiguri state frame from `src_off` to `dst_off`.
    fn emit_copy_state(&mut self, dst_off: u32, src_off: u32, len: u16) {
        if len == 0 || dst_off == src_off {
            return;
        }
        let mut rem = u32::from(len);
        let mut cur = 0u32;
        while rem >= 4 && (dst_off + cur).is_multiple_of(4) && (src_off + cur).is_multiple_of(4) {
            self.emit_load_state(0, src_off + cur, 4, false);
            self.emit_store_state(0, dst_off + cur, 4);
            cur += 4;
            rem -= 4;
        }
        while rem > 0 {
            self.emit_load_state(0, src_off + cur, 1, false);
            self.emit_store_state(0, dst_off + cur, 1);
            cur += 1;
            rem -= 1;
        }
    }

    /// Extends `r{reg}` in-place to match `(sz, signed)`.
    fn emit_extend_reg(&mut self, reg: u8, sz: u16, signed: bool) {
        match (sz, signed) {
            (1, false) => {
                let _ = writeln!(self.asm, "\tr{reg} = r{reg}.b0 (u)");
            }
            (1, true) => {
                let _ = writeln!(self.asm, "\tr{reg} = r{reg}.b0 (s)");
            }
            (2, false) => {
                let _ = writeln!(self.asm, "\tr{reg} = r{reg}.l (u)");
            }
            (2, true) => {
                let _ = writeln!(self.asm, "\tr{reg} = r{reg}.l (s)");
            }
            _ => {}
        }
    }

    fn const_val_ext(&self, vid: ValueId, sz: u16, signed: bool) -> Option<u32> {
        let &(raw, _) = self.cur_consts.get(&vid)?;
        Some(match (sz, signed) {
            (1, true) => (raw as u8 as i8 as i32) as u32,
            (1, false) => (raw & 0xFF) as u32,
            (2, true) => (raw as u16 as i16 as i32) as u32,
            (2, false) => (raw & 0xFFFF) as u32,
            _ => raw as u32,
        })
    }

    /// Loads an SSA value (from its constant, allocated callee-saved register, or Uchiguri state frame) into `r{dst}`.
    fn emit_load_val(&mut self, dst: u8, fid: u32, vid: ValueId, sz: u16, signed: bool) {
        if let Some(c) = self.const_val_ext(vid, sz, signed) {
            self.emit_mov_u32(dst, c);
            return;
        }
        if let Some(&reg) = self.cur_val_regs.get(&vid) {
            if reg != dst {
                let _ = writeln!(self.asm, "\tr{dst} = r{reg}");
            }
            if sz < 4 {
                self.emit_extend_reg(dst, sz, signed);
            }
            return;
        }
        let off = self.val_off(fid, vid);
        self.emit_load_state(dst, off, sz, signed);
    }

    /// Stores `r{src}` into an SSA value's allocated callee-saved register or Uchiguri state frame.
    fn emit_store_val(&mut self, src: u8, fid: u32, vid: ValueId, sz: u16) {
        if let Some(&reg) = self.cur_val_regs.get(&vid) {
            if reg != src {
                let _ = writeln!(self.asm, "\tr{reg} = r{src}");
            }
            return;
        }
        let off = self.val_off(fid, vid);
        self.emit_store_state(src, off, sz);
    }

    /// Returns the register holding `vid` directly when no sign/zero extension is needed;
    /// otherwise loads `vid` into `scratch` and returns `scratch`.
    pub(crate) fn load_val_or_reg(
        &mut self,
        scratch: u8,
        fid: u32,
        vid: ValueId,
        sz: u16,
        signed: bool,
    ) -> u8 {
        if let Some(&reg) = self.cur_val_regs.get(&vid)
            && sz == 4
        {
            return reg;
        }
        self.emit_load_val(scratch, fid, vid, sz, signed);
        scratch
    }

    /// Returns the destination register for `dst` if register-allocated, else `fallback`.
    pub(crate) fn dst_reg_or(&self, dst: ValueId, fallback: u8) -> u8 {
        self.cur_val_regs.get(&dst).copied().unwrap_or(fallback)
    }

    /// Stores `reg` into `dst`'s Uchiguri slot if `dst` is not already allocated to `reg`.
    pub(crate) fn finish_dst(&mut self, reg: u8, fid: u32, dst: ValueId, sz: u16) {
        if self.cur_val_regs.get(&dst) != Some(&reg) {
            self.emit_store_val(reg, fid, dst, sz);
        }
    }

    /// Loads a local slot (from its allocated callee-saved register or Uchiguri state frame) into `r{dst}`.
    fn emit_load_slot(&mut self, dst: u8, fid: u32, slot: SlotId, sz: u16, signed: bool) {
        if let Some(&reg) = self.cur_slot_regs.get(&slot) {
            if reg != dst {
                let _ = writeln!(self.asm, "\tr{dst} = r{reg}");
            }
            if sz < 4 {
                self.emit_extend_reg(dst, sz, signed);
            }
            return;
        }
        let off = self.slot_off(fid, slot);
        self.emit_load_state(dst, off, sz, signed);
    }

    /// Stores `r{src}` into a local slot's allocated callee-saved register or Uchiguri state frame.
    fn emit_store_slot(&mut self, src: u8, fid: u32, slot: SlotId, sz: u16) {
        if let Some(&reg) = self.cur_slot_regs.get(&slot) {
            if reg != src {
                let _ = writeln!(self.asm, "\tr{reg} = r{src}");
            }
            return;
        }
        let off = self.slot_off(fid, slot);
        self.emit_store_state(src, off, sz);
    }

    fn emit_prologue(&mut self) {
        let n = self.cur_num_callee_regs;
        if !self.cur_has_calls && n == 0 {
            return;
        }
        if n == 0 {
            let _ = writeln!(self.asm, "\t[--sp] = {{rets}}");
        } else {
            let hi = PI32V2_CALLEE_POOL[(n - 1) as usize];
            if hi == 4 {
                let _ = writeln!(self.asm, "\t[--sp] = {{rets, r4}}");
            } else {
                let _ = writeln!(self.asm, "\t[--sp] = {{rets, r{hi}-r4}}");
            }
        }
    }

    fn emit_epilogue(&mut self) {
        let n = self.cur_num_callee_regs;
        if !self.cur_has_calls && n == 0 {
            let _ = writeln!(self.asm, "\trts");
            return;
        }
        if n == 0 {
            let _ = writeln!(self.asm, "\t{{pc}} = [sp++]");
        } else {
            let hi = PI32V2_CALLEE_POOL[(n - 1) as usize];
            if hi == 4 {
                let _ = writeln!(self.asm, "\t{{pc, r4}} = [sp++]");
            } else {
                let _ = writeln!(self.asm, "\t{{pc, r{hi}-r4}} = [sp++]");
            }
        }
    }

    fn emit_module(&mut self) -> Result<(), String> {
        let _ = writeln!(
            self.asm,
            "; Generated by aun-pi32v2 ({:?}, {:?})",
            self.layout.variant, self.opts.state_model
        );
        let _ = writeln!(self.asm, "\t.file\t\"{}.aun\"\n", self.opts.module_name);

        // 1. Emit exported `pub fn` C ABI wrappers and internal function bodies.
        for (fid, f) in self.program.functions.iter().enumerate() {
            if f.is_test || f.blocks.is_empty() {
                continue;
            }
            let space = self.layout.fn_code_space[fid];
            if f.is_pub {
                self.emit_pub_wrapper(fid as u32, space)?;
            }
            self.emit_internal_fn(fid as u32, space)?;
        }

        // 2. Emit C-ABI-to-Uchiguri thunks for address-taken internal functions (`AddrFn`).
        let thunks: Vec<u32> = self.addr_taken_fns.iter().copied().collect();
        for tfid in thunks {
            let space = self.layout.fn_code_space[tfid as usize];
            self.emit_fn_ptr_thunk(tfid, space)?;
        }

        // 3. Emit `aun_state_init(void *ctx)` in Context mode.
        if self.opts.state_model == StateModel::Context {
            self.emit_context_init_fn();
        }

        // 4. Emit out-of-line 64-bit multiply-shift & fixed-div helpers if needed.
        self.emit_mul64_helpers();

        // 5. Emit read-only globals (`.rodata`) and static state buffer (`.data`/`.bss`).
        self.emit_rodata_and_state();

        Ok(())
    }

    fn emit_fn_ptr_thunk(&mut self, fid: u32, space: CodeSpace) -> Result<(), String> {
        let f = &self.program.functions[fid as usize];
        let thunk_lbl = format!("__aun_thunk_{fid}");
        let internal = internal_fn_label(self.program, fid);
        self.emit_section_for_space(space);
        let _ = writeln!(self.asm, "\t.p2align\t1");
        let _ = writeln!(self.asm, "\t.type\t{thunk_lbl},@function");
        let _ = writeln!(self.asm, "{thunk_lbl}:");
        let _ = writeln!(self.asm, "\t[--sp] = {{rets, r14}}");
        for i in 0..f.param_count.min(4) {
            let p_sz = type_size(self.program, &f.locals[i].ty);
            let p_off = self.slot_off(fid, i as SlotId);
            if matches!(p_sz, 1 | 2 | 4) {
                self.emit_store_state(i as u8, p_off, p_sz);
            }
        }
        for i in 4..f.param_count {
            let p_sz = type_size(self.program, &f.locals[i].ty);
            let p_off = self.slot_off(fid, i as SlotId);
            let sp_off = 8u32 + ((i - 4) as u32) * 4;
            if matches!(p_sz, 1 | 2 | 4) {
                let _ = writeln!(self.asm, "\tr0 = [sp+{sp_off}]");
                self.emit_store_state(0, p_off, p_sz);
            }
        }
        let _ = writeln!(self.asm, "\tcall {internal}");
        let _ = writeln!(self.asm, "\t{{pc, r14}} = [sp++]");
        let _ = writeln!(self.asm, "\t.size\t{thunk_lbl}, .-{thunk_lbl}\n");
        Ok(())
    }

    fn emit_pub_wrapper(&mut self, fid: u32, space: CodeSpace) -> Result<(), String> {
        let f = &self.program.functions[fid as usize];
        let export = f.export_name.as_deref().unwrap_or(&f.name);
        let internal = internal_fn_label(self.program, fid);

        self.emit_section_for_space(space);
        let _ = writeln!(self.asm, "\t.globl\t{export}");
        let _ = writeln!(self.asm, "\t.p2align\t1");
        let _ = writeln!(self.asm, "\t.type\t{export},@function");
        let _ = writeln!(self.asm, "{export}:");
        // Save return address, caller's r15 (Uchiguri base), and r14 (scratch) (12 bytes on stack).
        let _ = writeln!(self.asm, "\t[--sp] = {{rets, r15, r14}}");

        let is_ctx = self.opts.state_model == StateModel::Context;
        if is_ctx {
            let _ = writeln!(self.asm, "\tr15 = r0");
        } else {
            let _ = writeln!(self.asm, "\tr15 = __aun_ram");
        }

        // Copy C ABI parameters into the callee's Uchiguri parameter slots.
        // In StaticBss mode: param 0..3 are in r0..r3, param 4+ at [sp + 12 + (i-4)*4].
        // In Context mode:   ctx is in r0, param 0..2 are in r1..r3, param 3+ at [sp + 12 + (i-3)*4].
        let reg_base = if is_ctx { 1usize } else { 0usize };
        let max_reg_params = 4 - reg_base;

        // First copy register args while r0..r3 are still live.
        for i in 0..f.param_count.min(max_reg_params) {
            let p_sz = type_size(self.program, &f.locals[i].ty);
            let p_off = self.slot_off(fid, i as SlotId);
            let reg = (reg_base + i) as u8;
            if matches!(p_sz, 1 | 2 | 4) {
                self.emit_store_state(reg, p_off, p_sz);
            } else {
                return Err(format!(
                    "pi32v2 exported `pub fn {}` parameter `{}` has unsupported aggregate C ABI size {p_sz}",
                    f.name, f.locals[i].name
                ));
            }
        }
        // Then copy stack args (if any).
        for i in max_reg_params..f.param_count {
            let p_sz = type_size(self.program, &f.locals[i].ty);
            let p_off = self.slot_off(fid, i as SlotId);
            let sp_off = 12u32 + ((i - max_reg_params) as u32) * 4;
            if matches!(p_sz, 1 | 2 | 4) {
                let _ = writeln!(self.asm, "\tr0 = [sp+{sp_off}]");
                self.emit_store_state(0, p_off, p_sz);
            } else {
                return Err(format!(
                    "pi32v2 exported `pub fn {}` parameter `{}` has unsupported aggregate C ABI size {p_sz}",
                    f.name, f.locals[i].name
                ));
            }
        }

        let _ = writeln!(self.asm, "\tcall {internal}");
        let ret_sz = type_size(self.program, &f.ret_ty);
        if ret_sz == 3 || ret_sz > 4 {
            let ret_off = self.layout.ret_buf_off;
            self.emit_add_imm(0, 15, ret_off, 1);
        }
        let _ = writeln!(self.asm, "\t{{pc, r15, r14}} = [sp++]");
        let _ = writeln!(self.asm, "\t.size\t{export}, .-{export}\n");
        Ok(())
    }

    fn emit_internal_fn(&mut self, fid: u32, space: CodeSpace) -> Result<(), String> {
        let f = &self.program.functions[fid as usize];
        let lbl = internal_fn_label(self.program, fid);

        // Build per-function val_sizes map for cross-block regalloc.
        let mut fn_val_sizes: HashMap<ValueId, u16> = HashMap::new();
        for (&(f_id, vid), &sz) in &self.layout.val_sizes {
            if f_id == fid {
                fn_val_sizes.insert(vid, sz);
            }
        }

        // Pre-scan `InlineAsm` so callee-saved registers touched/clobbered by asm! are
        // excluded from cross-block regalloc and still saved in the prologue/epilogue.
        let mut asm_clob_mask: u16 = 0;
        for bb in &f.blocks {
            for inst in &bb.insts {
                if let IrInst::InlineAsm {
                    inputs,
                    outputs,
                    dst,
                    clobbers,
                    ..
                } = inst
                {
                    if let Some(cs) = clobbers {
                        for r in cs
                            .iter()
                            .map(String::as_str)
                            .chain(inputs.iter().map(|(r, _, _)| r.as_str()))
                            .chain(outputs.iter().map(|(r, _, _)| r.as_str()))
                            .chain(dst.iter().map(|(r, _, _)| r.as_str()))
                        {
                            if let Ok(rn) = parse_pi32v2_reg(r)
                                && (4..=13).contains(&rn)
                            {
                                asm_clob_mask |= 1 << rn;
                            }
                        }
                    } else {
                        for rn in 4..=13u8 {
                            asm_clob_mask |= 1 << rn;
                        }
                    }
                }
            }
        }
        let avail_pool: Vec<u8> = PI32V2_CALLEE_POOL
            .iter()
            .copied()
            .filter(|&rn| (asm_clob_mask & (1 << rn)) == 0)
            .collect();

        // Run function-wide cross-block graph-coloring register allocator on available r4..r13.
        let alloc = aun_ir::regalloc::allocate_cross_block_regs(
            self.program,
            f,
            &fn_val_sizes,
            4,
            avail_pool.len() as u8,
        );
        let mut max_saved_reg: u8 = 0;
        self.cur_slot_regs.clear();
        for (&slot, &idx) in &alloc.slot_regs {
            let rn = avail_pool[idx as usize];
            max_saved_reg = max_saved_reg.max(rn);
            self.cur_slot_regs.insert(slot, rn);
        }
        self.cur_val_regs.clear();
        for (&vid, &idx) in &alloc.val_regs {
            let rn = avail_pool[idx as usize];
            max_saved_reg = max_saved_reg.max(rn);
            self.cur_val_regs.insert(vid, rn);
        }
        for rn in 4..=13u8 {
            if (asm_clob_mask & (1 << rn)) != 0 {
                max_saved_reg = max_saved_reg.max(rn);
            }
        }
        self.cur_num_callee_regs = if max_saved_reg >= 4 {
            max_saved_reg - 3
        } else {
            0
        };
        self.cur_code_space = space;

        // Detect whether this function makes any calls (including 32-bit fixed mul/div helpers).
        self.cur_has_calls = f.blocks.iter().any(|bb| {
            bb.insts.iter().any(|inst| match inst {
                IrInst::Call { .. }
                | IrInst::ExternCall { .. }
                | IrInst::CallIndirect { .. }
                | IrInst::StateTransition { .. }
                | IrInst::StateDispatch { .. } => true,
                IrInst::BinOp { op, ty, .. }
                    if matches!(op, IrBinOp::MulFixedTrunc | IrBinOp::Div)
                        && matches!(ty, IrType::Fixed { frac_bits, .. } if *frac_bits > 0)
                        && type_size(self.program, ty) == 4 =>
                {
                    true
                }
                _ => false,
            })
        });

        self.cur_consts = aun_ir::regalloc::collect_fn_consts(
            self.program,
            f,
            4,
            &std::collections::HashSet::new(),
        );
        // #434: Allocate intra-block SSA temporaries to `r3` (zero prologue cost) and any
        // unused callee-saved registers in `avail_pool` so hot loops avoid `[r15]` spill/reload.
        let used_cross_regs: std::collections::HashSet<u8> = self
            .cur_slot_regs
            .values()
            .chain(self.cur_val_regs.values())
            .copied()
            .collect();
        let (per_bb_intra_regs, intra_max_callee) = crate::regalloc::allocate_intra_block_regs(
            self.program,
            f,
            &fn_val_sizes,
            &avail_pool,
            &used_cross_regs,
            &self.cur_slot_regs,
            &self.cur_val_regs,
            &self.cur_consts,
        );
        if intra_max_callee > max_saved_reg {
            max_saved_reg = intra_max_callee;
            self.cur_num_callee_regs = if max_saved_reg >= 4 {
                max_saved_reg - 3
            } else {
                0
            };
        }
        let phi_copies = collect_phi_copies(self.program, f);
        let mut total_uses: HashMap<ValueId, usize> = HashMap::new();
        for bb in &f.blocks {
            for inst in &bb.insts {
                inst.for_each_use(|v| *total_uses.entry(v).or_default() += 1);
            }
            match bb.term {
                Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } => {
                    *total_uses.entry(v).or_default() += 1;
                }
                _ => {}
            }
        }

        self.emit_section_for_space(space);
        let _ = writeln!(self.asm, "\t.p2align\t1");
        let _ = writeln!(self.asm, "\t.type\t{lbl},@function");
        let _ = writeln!(self.asm, "{lbl}:");
        self.emit_prologue();

        // Any parameter allocated to a callee-saved register is seeded from its Uchiguri slot.
        for i in 0..f.param_count {
            let slot = i as SlotId;
            if let Some(&reg) = self.cur_slot_regs.get(&slot) {
                let ty = &f.locals[i].ty;
                let sz = type_size(self.program, ty);
                let signed = is_signed_ty(ty);
                let off = self.slot_off(fid, slot);
                self.emit_load_state(reg, off, sz, signed);
            }
        }

        let emit_order = aun_ir::cfg::compute_bb_emit_order(f);
        for (pos, &bi) in emit_order.iter().enumerate() {
            let bb = &f.blocks[bi];
            let next_bb = emit_order.get(pos + 1).map(|&nbi| f.blocks[nbi].id);
            let intra_regs = &per_bb_intra_regs[bi];
            for (&vid, &reg) in intra_regs {
                self.cur_val_regs.insert(vid, reg);
            }
            let (le16_skip, le16_emit) = crate::regalloc::detect_le16_loads(
                self.program,
                self.layout,
                fid,
                &bb.insts,
                &total_uses,
                &self.cur_consts,
                &self.cur_val_regs,
            );
            let fused_cmp = aun_ir::regalloc::detect_fused_cmp_branch(bb, &total_uses);
            let emit_end = if fused_cmp.is_some() {
                bb.insts.len() - 1
            } else {
                bb.insts.len()
            };
            let le16_emit_keys: std::collections::HashSet<usize> =
                le16_emit.keys().copied().collect();
            let select_plan = crate::select_fuse::SelectFusionPlan::analyze(
                self,
                fid,
                bb,
                emit_end,
                &le16_skip,
                &le16_emit_keys,
                &total_uses,
            );

            let (rmw_load_skip, rmw_add_map) = crate::select_fuse::analyze_rmw_accumulates(
                self,
                fid,
                bb,
                emit_end,
                &le16_skip,
                &select_plan.skip,
                &total_uses,
            );

            let bb_l = self.bb_lbl(fid, bb.id);
            let _ = writeln!(self.asm, "{bb_l}:");
            let mut ii = 0usize;
            while ii < emit_end {
                if le16_skip.contains(&ii)
                    || select_plan.skip.contains(&ii)
                    || rmw_load_skip.contains(&ii)
                {
                    ii += 1;
                    continue;
                }
                if let Some(&le) = le16_emit.get(&ii) {
                    let dr = self.dst_reg_or(le.dst, 0);
                    if let Some(off) = le.byte_offset {
                        let br = self.load_val_or_reg(1, fid, le.base, 4, false);
                        self.emit_load_mem(dr, br, u32::from(off), 2, le.signed, 2);
                    } else {
                        let br = self.load_val_or_reg(0, fid, le.base, 4, false);
                        let idx_sz = self.val_size(fid, le.index);
                        let ir = self.load_val_or_reg(1, fid, le.index, idx_sz, false);
                        let ext = if le.signed { "(s)" } else { "(u)" };
                        let _ = writeln!(self.asm, "\tr{dr} = h[r{br}+r{ir}] {ext}");
                    }
                    self.finish_dst(dr, fid, le.dst, le.dst_sz);
                    ii += 1;
                    continue;
                }
                // #438.2 / #446 / #447: Fused 1-use `Cmp` + `Select` -> `rD = smin/smax(...)`
                // (including `x as| i16` 1-bound/2-bound clamps) or 0-branch predicated
                // `if/ifs (rL op rR) { rD = rT }`.
                if let IrInst::Select {
                    dst: sel_dst,
                    cond,
                    true_val,
                    false_val,
                    ty: sel_ty,
                } = &bb.insts[ii]
                    && let Some(&(cmp_op, ref cmp_ty, lhs, rhs)) =
                        select_plan.deferred_cmps.get(cond)
                {
                    let next_ii = self.emit_fused_cmp_select(
                        fid,
                        bb,
                        ii,
                        emit_end,
                        (*sel_dst, *true_val, *false_val, sel_ty),
                        (cmp_op, cmp_ty, lhs, rhs),
                        &select_plan,
                        &total_uses,
                    );
                    ii = next_ii;
                    continue;
                }
                // #438.3 / #453: Fused 32-bit RMW accumulate (`LoadPtr ... Add -> StorePtr`)
                // into a single pi32v2 `[rAddr+0] += rDelta`.
                if let Some(&(ld_addr, delta)) = rmw_add_map.get(&ii) {
                    let ar = self.load_val_or_reg(1, fid, ld_addr, 4, false);
                    let vr = self.load_val_or_reg(0, fid, delta, 4, false);
                    let _ = writeln!(self.asm, "\t[r{ar}+0] += r{vr}");
                    ii += 2;
                    continue;
                }
                // #450: Fold 1-use constant-offset pointer arithmetic (`FieldAddr`, `IndexAddr`
                // with const index, or 32-bit `BinOp::Add(base, const_imm)`) + scalar
                // `LoadPtr`/`StorePtr` directly into `[rBase+imm]` / `h[rBase+imm]` / `b[rBase+imm]`.
                if ii + 1 < emit_end
                    && !le16_skip.contains(&(ii + 1))
                    && !le16_emit.contains_key(&(ii + 1))
                    && !select_plan.skip.contains(&(ii + 1))
                    && !rmw_load_skip.contains(&(ii + 1))
                    && let Some((addr_dst, base_val, byte_off)) = match &bb.insts[ii] {
                        IrInst::FieldAddr {
                            dst,
                            base,
                            byte_offset,
                            ..
                        } => Some((*dst, *base, u32::from(*byte_offset))),
                        IrInst::IndexAddr {
                            dst,
                            base,
                            index,
                            elem_size,
                            ..
                        } => self
                            .cur_consts
                            .get(index)
                            .and_then(|&(c, _)| (c as u32).checked_mul(u32::from(*elem_size)))
                            .map(|off| (*dst, *base, off)),
                        IrInst::BinOp {
                            dst,
                            op: IrBinOp::Add,
                            ty,
                            lhs,
                            rhs,
                            ..
                        } if type_size(self.program, ty) == 4 => {
                            if let Some(&(c, _)) = self.cur_consts.get(rhs)
                                && (c as u32) <= 1020
                            {
                                Some((*dst, *lhs, c as u32))
                            } else if let Some(&(c, _)) = self.cur_consts.get(lhs)
                                && (c as u32) <= 1020
                            {
                                Some((*dst, *rhs, c as u32))
                            } else {
                                None
                            }
                        }
                        _ => None,
                    }
                    && total_uses.get(&addr_dst).copied().unwrap_or(0) == 1
                {
                    let fits_imm = |sz: u16, off: u32| -> bool {
                        match sz {
                            1 => off <= 255,
                            2 => off <= 510 && off.is_multiple_of(2),
                            4 => off <= 1020 && off.is_multiple_of(4),
                            _ => false,
                        }
                    };
                    match &bb.insts[ii + 1] {
                        IrInst::LoadPtr {
                            dst,
                            addr,
                            ty,
                            volatile: false,
                        } if *addr == addr_dst
                            && fits_imm(type_size(self.program, ty), byte_off) =>
                        {
                            let sz = type_size(self.program, ty);
                            let br = self.load_val_or_reg(1, fid, base_val, 4, false);
                            let dr = self.dst_reg_or(*dst, 0);
                            self.emit_load_mem(dr, br, byte_off, sz, is_signed_ty(ty), 14);
                            self.finish_dst(dr, fid, *dst, sz);
                            ii += 2;
                            continue;
                        }
                        IrInst::StorePtr {
                            addr,
                            val,
                            ty,
                            volatile: false,
                        } if *addr == addr_dst
                            && fits_imm(type_size(self.program, ty), byte_off) =>
                        {
                            let sz = type_size(self.program, ty);
                            let br = self.load_val_or_reg(1, fid, base_val, 4, false);
                            let vr = self.load_val_or_reg(0, fid, *val, sz, false);
                            self.emit_store_mem(vr, br, byte_off, sz, 14);
                            ii += 2;
                            continue;
                        }
                        _ => {}
                    }
                }
                // #438.3: Fuse 1-use `IndexAddr(base, idx, elem_size=1|2|4)` + scalar `LoadPtr`/`StorePtr`
                // into scaled indexed addressing `h[rBase+rIdx<<1] (s)/(u)` or `[rBase+rIdx<<2]`.
                if ii + 1 < emit_end
                    && !le16_skip.contains(&(ii + 1))
                    && !le16_emit.contains_key(&(ii + 1))
                    && let IrInst::IndexAddr {
                        dst: ia_dst,
                        base,
                        index,
                        elem_size,
                        ..
                    } = &bb.insts[ii]
                    && matches!(*elem_size, 1 | 2 | 4)
                    && total_uses.get(ia_dst).copied().unwrap_or(0) == 1
                {
                    let idx_sz = self.val_size(fid, *index);
                    let scale = match *elem_size {
                        1 => "",
                        2 => "<<1",
                        _ => "<<2",
                    };
                    match &bb.insts[ii + 1] {
                        IrInst::LoadPtr { dst, addr, ty, .. }
                            if *addr == *ia_dst && type_size(self.program, ty) == *elem_size =>
                        {
                            let sz = *elem_size;
                            let ext = if is_signed_ty(ty) { "(s)" } else { "(u)" };
                            let br = self.load_val_or_reg(0, fid, *base, 4, false);
                            let ir = self.load_val_or_reg(1, fid, *index, idx_sz, false);
                            let dr = self.dst_reg_or(*dst, 0);
                            match sz {
                                1 => {
                                    let _ = writeln!(self.asm, "\tr{dr} = b[r{br}+r{ir}] {ext}");
                                }
                                2 => {
                                    let _ =
                                        writeln!(self.asm, "\tr{dr} = h[r{br}+r{ir}{scale}] {ext}");
                                }
                                _ => {
                                    let _ = writeln!(self.asm, "\tr{dr} = [r{br}+r{ir}{scale}]");
                                }
                            }
                            self.finish_dst(dr, fid, *dst, sz);
                            ii += 2;
                            continue;
                        }
                        IrInst::StorePtr { addr, val, ty, .. }
                            if *addr == *ia_dst && type_size(self.program, ty) == *elem_size =>
                        {
                            let sz = *elem_size;
                            let br = self.load_val_or_reg(1, fid, *base, 4, false);
                            let ir = self.load_val_or_reg(2, fid, *index, idx_sz, false);
                            let vr = self.load_val_or_reg(0, fid, *val, sz, false);
                            match sz {
                                1 => {
                                    let _ = writeln!(self.asm, "\tb[r{br}+r{ir}] = r{vr}");
                                }
                                2 => {
                                    let _ = writeln!(self.asm, "\th[r{br}+r{ir}{scale}] = r{vr}");
                                }
                                _ => {
                                    let _ = writeln!(self.asm, "\t[r{br}+r{ir}{scale}] = r{vr}");
                                }
                            }
                            ii += 2;
                            continue;
                        }
                        _ => {}
                    }
                }
                // Fuse 1-use `FieldAddr` + immediately following scalar `LoadPtr`/`StorePtr`
                // directly into `[rBase + byte_offset]`.
                if ii + 1 < emit_end
                    && !le16_skip.contains(&(ii + 1))
                    && !le16_emit.contains_key(&(ii + 1))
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
                                && matches!(type_size(self.program, ty), 1 | 2 | 4) =>
                        {
                            let sz = type_size(self.program, ty);
                            let signed = is_signed_ty(ty);
                            let br = self.load_val_or_reg(1, fid, *base, 4, false);
                            let dr = self.dst_reg_or(*dst, 0);
                            self.emit_load_mem(dr, br, u32::from(*byte_offset), sz, signed, 2);
                            self.finish_dst(dr, fid, *dst, sz);
                            ii += 2;
                            continue;
                        }
                        IrInst::StorePtr { addr, val, ty, .. }
                            if *addr == *fa_dst
                                && matches!(type_size(self.program, ty), 1 | 2 | 4) =>
                        {
                            let sz = type_size(self.program, ty);
                            let br = self.load_val_or_reg(1, fid, *base, 4, false);
                            let vr = self.load_val_or_reg(0, fid, *val, sz, false);
                            self.emit_store_mem(vr, br, u32::from(*byte_offset), sz, 2);
                            ii += 2;
                            continue;
                        }
                        _ => {}
                    }
                }
                self.emit_inst(fid, &bb.insts[ii])?;
                ii += 1;
            }
            self.emit_terminator(fid, bb.id, next_bb, &bb.term, &phi_copies, fused_cmp)?;
            for &vid in intra_regs.keys() {
                self.cur_val_regs.remove(&vid);
            }
        }

        let _ = writeln!(self.asm, "\t.size\t{lbl}, .-{lbl}\n");
        Ok(())
    }

    fn emit_phi_copies_for_edge(
        &mut self,
        fid: u32,
        from: BlockId,
        to: BlockId,
        phi_copies: &PhiCopyMap,
    ) {
        let Some(copies) = phi_copies.get(&(from, to)) else {
            return;
        };
        if copies.is_empty() {
            return;
        }
        // Snapshot all incoming sources into Uchiguri slots first if there could be register cycles,
        // or copy directly when safe. Copying to destination Uchiguri/reg via temp r0 is simple;
        // for multi-phi edges with register-allocated phis, stage through stack/temp to avoid cycles.
        if copies.len() == 1 {
            let (dst, src, sz) = copies[0];
            if matches!(sz, 1 | 2 | 4) {
                self.emit_load_val(0, fid, src, sz, false);
                self.emit_store_val(0, fid, dst, sz);
            } else {
                let d_off = self.val_off(fid, dst);
                let s_off = self.val_off(fid, src);
                self.emit_copy_state(d_off, s_off, sz);
            }
            return;
        }
        // Stage all sources into their Uchiguri backing slots (for reg-allocated dsts, save to dst's
        // Uchiguri slot first, then reload all reg-allocated dsts) — completely cycle-free!
        for &(dst, src, sz) in copies {
            let d_off = self.val_off(fid, dst);
            if matches!(sz, 1 | 2 | 4) {
                self.emit_load_val(0, fid, src, sz, false);
                self.emit_store_state(0, d_off, sz);
            } else {
                let s_off = self.val_off(fid, src);
                self.emit_copy_state(d_off, s_off, sz);
            }
        }
        for &(dst, _src, sz) in copies {
            if let Some(&reg) = self.cur_val_regs.get(&dst) {
                let d_off = self.val_off(fid, dst);
                self.emit_load_state(reg, d_off, sz, false);
            }
        }
    }

    fn emit_terminator(
        &mut self,
        fid: u32,
        bb_id: BlockId,
        next_bb: Option<BlockId>,
        term: &Terminator,
        phi_copies: &PhiCopyMap,
        fused_cmp: Option<(IrBinOp, &IrType, ValueId, ValueId)>,
    ) -> Result<(), String> {
        match term {
            Terminator::Unreachable => {
                self.emit_epilogue();
            }
            Terminator::Return(val) => {
                if let Some(vid) = val {
                    let f = &self.program.functions[fid as usize];
                    let sz = type_size(self.program, &f.ret_ty);
                    let signed = is_signed_ty(&f.ret_ty);
                    if matches!(sz, 1 | 2 | 4) {
                        self.emit_load_val(0, fid, *vid, sz, signed);
                    } else if sz > 0 {
                        let s_off = self.val_off(fid, *vid);
                        self.emit_copy_state(self.layout.ret_buf_off, s_off, sz);
                    }
                }
                self.emit_epilogue();
            }
            Terminator::Goto(target) => {
                self.emit_phi_copies_for_edge(fid, bb_id, *target, phi_copies);
                if next_bb != Some(*target) {
                    let tgt = self.bb_lbl(fid, *target);
                    let _ = writeln!(self.asm, "\tgoto {tgt}");
                }
            }
            Terminator::Branch {
                cond,
                then_bb,
                else_bb,
            } => {
                let has_then_phi = phi_copies
                    .get(&(bb_id, *then_bb))
                    .is_some_and(|v| !v.is_empty());
                let has_else_phi = phi_copies
                    .get(&(bb_id, *else_bb))
                    .is_some_and(|v| !v.is_empty());
                let then_lbl = self.bb_lbl(fid, *then_bb);
                let else_lbl = self.bb_lbl(fid, *else_bb);
                let (cond_true, cond_false) = if let Some((op, ty, lhs, rhs)) = fused_cmp {
                    let signed = is_signed_ty(ty);
                    let l_sz = self.val_size(fid, lhs);
                    let lr = self.load_val_or_reg(0, fid, lhs, l_sz, signed);
                    let rr = self.load_val_or_reg(1, fid, rhs, l_sz, signed);
                    let kw = if signed && !matches!(op, IrBinOp::Eq | IrBinOp::Ne) {
                        "ifs"
                    } else {
                        "if"
                    };
                    let (sym, inv_sym) = match op {
                        IrBinOp::Eq => ("==", "!="),
                        IrBinOp::Ne => ("!=", "=="),
                        IrBinOp::Lt => ("<", ">="),
                        IrBinOp::Le => ("<=", ">"),
                        IrBinOp::Gt => (">", "<="),
                        IrBinOp::Ge => (">=", "<"),
                        _ => unreachable!(),
                    };
                    (
                        format!("{kw} (r{lr} {sym} r{rr})"),
                        format!("{kw} (r{lr} {inv_sym} r{rr})"),
                    )
                } else {
                    let cr = self.load_val_or_reg(0, fid, *cond, 1, false);
                    (format!("if (r{cr} != 0)"), format!("if (r{cr} == 0)"))
                };
                if !has_then_phi && !has_else_phi {
                    if next_bb == Some(*then_bb) {
                        let _ = writeln!(self.asm, "\t{cond_false} goto {else_lbl}");
                    } else if next_bb == Some(*else_bb) {
                        let _ = writeln!(self.asm, "\t{cond_true} goto {then_lbl}");
                    } else {
                        let _ = writeln!(self.asm, "\t{cond_true} goto {then_lbl}");
                        let _ = writeln!(self.asm, "\tgoto {else_lbl}");
                    }
                } else {
                    let edge_then = self.fresh_lbl("br_then");
                    let _ = writeln!(self.asm, "\t{cond_true} goto {edge_then}");
                    self.emit_phi_copies_for_edge(fid, bb_id, *else_bb, phi_copies);
                    let _ = writeln!(self.asm, "\tgoto {else_lbl}");
                    let _ = writeln!(self.asm, "{edge_then}:");
                    self.emit_phi_copies_for_edge(fid, bb_id, *then_bb, phi_copies);
                    let _ = writeln!(self.asm, "\tgoto {then_lbl}");
                }
            }
        }
        Ok(())
    }

    fn emit_inst(&mut self, fid: u32, inst: &IrInst) -> Result<(), String> {
        match inst {
            IrInst::Phi { .. } => {}
            IrInst::ConstInt { dst, val, ty } => {
                if self.cur_consts.contains_key(dst) {
                    return Ok(());
                }
                let sz = type_size(self.program, ty);
                let masked = match sz {
                    1 => (*val as u32) & 0xFF,
                    2 => (*val as u32) & 0xFFFF,
                    _ => *val as u32,
                };
                self.emit_mov_u32(0, masked);
                self.emit_store_val(0, fid, *dst, sz);
            }
            IrInst::ConstBool { dst, val } => {
                if self.cur_consts.contains_key(dst) {
                    return Ok(());
                }
                self.emit_mov_u32(0, u32::from(*val));
                self.emit_store_val(0, fid, *dst, 1);
            }
            IrInst::FixedInt { dst, val, base, .. } => {
                let sz = base.byte_size();
                self.emit_load_val(0, fid, *val, sz, base.is_signed());
                self.emit_store_val(0, fid, *dst, sz);
            }
            IrInst::LoadLocal { dst, slot, ty } => {
                let sz = type_size(self.program, ty);
                if matches!(sz, 1 | 2 | 4) {
                    let dr = self.dst_reg_or(*dst, 0);
                    self.emit_load_slot(dr, fid, *slot, sz, is_signed_ty(ty));
                    self.finish_dst(dr, fid, *dst, sz);
                } else if sz > 0 {
                    let s_off = self.slot_off(fid, *slot);
                    let d_off = self.val_off(fid, *dst);
                    self.emit_copy_state(d_off, s_off, sz);
                }
            }
            IrInst::StoreLocal { slot, val, ty } => {
                let sz = type_size(self.program, ty);
                if matches!(sz, 1 | 2 | 4) {
                    let vr = self.load_val_or_reg(0, fid, *val, sz, is_signed_ty(ty));
                    self.emit_store_slot(vr, fid, *slot, sz);
                } else if sz > 0 {
                    let s_off = self.val_off(fid, *val);
                    let d_off = self.slot_off(fid, *slot);
                    self.emit_copy_state(d_off, s_off, sz);
                }
            }
            IrInst::AddrLocal { dst, slot } => {
                let off = self.slot_off(fid, *slot);
                self.emit_add_imm(0, 15, off, 1);
                self.emit_store_val(0, fid, *dst, 4);
            }
            IrInst::AddrGlobal { dst, global } => {
                match self.layout.global_locs[&(*global as usize)] {
                    GlobalLoc::Ram(off) => {
                        self.emit_add_imm(0, 15, off, 1);
                    }
                    GlobalLoc::Rom(idx) => {
                        let _ = writeln!(self.asm, "\tr0 = __aun_ro_{idx}");
                    }
                }
                self.emit_store_val(0, fid, *dst, 4);
            }
            IrInst::AddrFn { dst, target } => {
                match target {
                    IrFnTarget::Fn(id) => {
                        self.addr_taken_fns.insert(*id);
                        let _ = writeln!(self.asm, "\tr0 = __aun_thunk_{id}");
                    }
                    IrFnTarget::Extern(id) => {
                        let name = &self.program.externs[*id as usize].name;
                        let _ = writeln!(self.asm, "\tr0 = {name}");
                    }
                }
                self.emit_store_val(0, fid, *dst, 4);
            }
            IrInst::FieldAddr {
                dst,
                base,
                byte_offset,
            } => {
                let br = self.load_val_or_reg(0, fid, *base, 4, false);
                let dr = self.dst_reg_or(*dst, 0);
                if *byte_offset == 0 {
                    if dr != br {
                        let _ = writeln!(self.asm, "\tr{dr} = r{br}");
                    }
                } else if *byte_offset <= 127 {
                    if dr != br {
                        let _ = writeln!(self.asm, "\tr{dr} = r{br}");
                    }
                    let _ = writeln!(self.asm, "\tr{dr} += {}", *byte_offset);
                } else {
                    self.emit_add_imm(dr, br, u32::from(*byte_offset), 1);
                }
                self.finish_dst(dr, fid, *dst, 4);
            }
            IrInst::IndexAddr {
                dst,
                base,
                index,
                elem_size,
                ..
            } => {
                let idx_sz = self.val_size(fid, *index);
                let br = self.load_val_or_reg(0, fid, *base, 4, false);
                let dr = self.dst_reg_or(*dst, 0);
                let ir = if *elem_size == 1 {
                    self.load_val_or_reg(1, fid, *index, idx_sz, false)
                } else {
                    let raw_ir = self.load_val_or_reg(1, fid, *index, idx_sz, false);
                    match *elem_size {
                        2 => {
                            let _ = writeln!(self.asm, "\tr1 = r{raw_ir} << 1");
                        }
                        4 => {
                            let _ = writeln!(self.asm, "\tr1 = r{raw_ir} << 2");
                        }
                        8 => {
                            let _ = writeln!(self.asm, "\tr1 = r{raw_ir} << 3");
                        }
                        n => {
                            self.emit_mov_u32(2, u32::from(n));
                            let _ = writeln!(self.asm, "\tr1 = r{raw_ir} * r2");
                        }
                    }
                    1
                };
                let _ = writeln!(self.asm, "\tr{dr} = r{br} + r{ir}");
                self.finish_dst(dr, fid, *dst, 4);
            }
            IrInst::LoadPtr { dst, addr, ty, .. } => {
                let sz = type_size(self.program, ty);
                let ar = self.load_val_or_reg(1, fid, *addr, 4, false);
                if matches!(sz, 1 | 2 | 4) {
                    let dr = self.dst_reg_or(*dst, 0);
                    self.emit_load_mem(dr, ar, 0, sz, is_signed_ty(ty), 2);
                    self.finish_dst(dr, fid, *dst, sz);
                } else if sz > 0 {
                    let d_off = self.val_off(fid, *dst);
                    for i in 0..u32::from(sz) {
                        self.emit_load_mem(0, ar, i, 1, false, 2);
                        self.emit_store_state(0, d_off + i, 1);
                    }
                }
            }
            IrInst::StorePtr { addr, val, ty, .. } => {
                let sz = type_size(self.program, ty);
                let ar = self.load_val_or_reg(1, fid, *addr, 4, false);
                if matches!(sz, 1 | 2 | 4) {
                    let vr = self.load_val_or_reg(0, fid, *val, sz, is_signed_ty(ty));
                    self.emit_store_mem(vr, ar, 0, sz, 2);
                } else if sz > 0 {
                    let s_off = self.val_off(fid, *val);
                    for i in 0..u32::from(sz) {
                        self.emit_load_state(0, s_off + i, 1, false);
                        self.emit_store_mem(0, ar, i, 1, 2);
                    }
                }
            }
            IrInst::MakeSlice { dst, ptr, len, .. } => {
                let d_off = self.val_off(fid, *dst);
                self.emit_load_val(0, fid, *ptr, 4, false);
                self.emit_store_state(0, d_off, 4);
                let l_sz = self.val_size(fid, *len);
                self.emit_load_val(0, fid, *len, l_sz, false);
                self.emit_store_state(0, d_off + 4, 4);
            }
            IrInst::SlicePtr { dst, slice, .. } => {
                let s_off = self.val_off(fid, *slice);
                self.emit_load_state(0, s_off, 4, false);
                self.emit_store_val(0, fid, *dst, 4);
            }
            IrInst::SliceLen { dst, slice } => {
                let s_off = self.val_off(fid, *slice);
                self.emit_load_state(0, s_off + 4, 4, false);
                let d_sz = self.val_size(fid, *dst);
                self.emit_store_val(0, fid, *dst, d_sz);
            }
            IrInst::MemCopy {
                dst_addr,
                src_addr,
                len,
            } => {
                if *len > 0 {
                    let lp = self.fresh_lbl("memcpy");
                    self.emit_load_val(0, fid, *dst_addr, 4, false);
                    self.emit_load_val(1, fid, *src_addr, 4, false);
                    self.emit_mov_u32(2, u32::from(*len));
                    let _ = writeln!(self.asm, "{lp}:");
                    let _ = writeln!(self.asm, "\tr3 = b[r1++=1] (u)");
                    let _ = writeln!(self.asm, "\tb[r0++=1] = r3");
                    let _ = writeln!(self.asm, "\tif (--r2 != 0) goto {lp}");
                }
            }
            IrInst::MemSet { dst_addr, val, len } => {
                if *len > 0 {
                    let lp = self.fresh_lbl("memset");
                    self.emit_load_val(0, fid, *dst_addr, 4, false);
                    self.emit_load_val(1, fid, *val, 1, false);
                    self.emit_mov_u32(2, u32::from(*len));
                    let _ = writeln!(self.asm, "{lp}:");
                    let _ = writeln!(self.asm, "\tb[r0++=1] = r1");
                    let _ = writeln!(self.asm, "\tif (--r2 != 0) goto {lp}");
                }
            }
            IrInst::MemFill {
                dst_addr,
                elem_size,
                count,
            } => {
                if *count > 1 && *elem_size > 0 {
                    let outer = self.fresh_lbl("memfill_o");
                    let inner = self.fresh_lbl("memfill_i");
                    // r0 = dst cursor (starts at base + elem_size), r1 = src base, r2 = count - 1
                    self.emit_load_val(1, fid, *dst_addr, 4, false);
                    self.emit_add_imm(0, 1, u32::from(*elem_size), 2);
                    self.emit_mov_u32(2, u32::from(*count - 1));
                    let _ = writeln!(self.asm, "{outer}:");
                    self.emit_mov_u32(3, 0);
                    let _ = writeln!(self.asm, "{inner}:");
                    let _ = writeln!(self.asm, "\tr14 = b[r1+r3] (u)");
                    let _ = writeln!(self.asm, "\tb[r0++=1] = r14");
                    let _ = writeln!(self.asm, "\tr3 += 1");
                    self.emit_mov_u32(14, u32::from(*elem_size));
                    let _ = writeln!(self.asm, "\tif (r3 < r14) goto {inner}");
                    let _ = writeln!(self.asm, "\tif (--r2 != 0) goto {outer}");
                }
            }
            IrInst::Cast {
                dst,
                val,
                from_ty,
                to_ty,
            } => {
                let from_sz = type_size(self.program, from_ty);
                let to_sz = type_size(self.program, to_ty);
                let from_signed = is_signed_ty(from_ty);
                self.emit_load_val(0, fid, *val, from_sz, from_signed);
                if matches!(to_ty, IrType::Bool) {
                    let z_lbl = self.fresh_lbl("bool_z");
                    let _ = writeln!(self.asm, "\tif (r0 == 0) goto {z_lbl}");
                    let _ = writeln!(self.asm, "\tr0 = 1");
                    let _ = writeln!(self.asm, "{z_lbl}:");
                } else if to_sz < 4 {
                    self.emit_extend_reg(0, to_sz, is_signed_ty(to_ty));
                }
                self.emit_store_val(0, fid, *dst, to_sz);
            }
            IrInst::UnOp {
                dst, op, ty, val, ..
            } => {
                let sz = type_size(self.program, ty);
                let signed = is_signed_ty(ty);
                self.emit_load_val(0, fid, *val, sz, signed);
                match op {
                    IrUnOp::Neg => {
                        let _ = writeln!(self.asm, "\tr0 = 0x0 - r0");
                    }
                    IrUnOp::Not => {
                        if matches!(ty, IrType::Bool) {
                            let _ = writeln!(self.asm, "\tr1 = 1");
                            let _ = writeln!(self.asm, "\tr0 = r0 ^ r1");
                        } else {
                            let _ = writeln!(self.asm, "\tr0 = ~r0");
                        }
                    }
                }
                self.emit_store_val(0, fid, *dst, sz);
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
            IrInst::Call { dst, func, args } => {
                let callee = &self.program.functions[*func as usize];
                for (i, &arg) in args.iter().enumerate() {
                    let p_sz = type_size(self.program, &callee.locals[i].ty);
                    let p_off = self.slot_off(*func, i as SlotId);
                    if matches!(p_sz, 1 | 2 | 4) {
                        self.emit_load_val(0, fid, arg, p_sz, false);
                        self.emit_store_state(0, p_off, p_sz);
                    } else if p_sz > 0 {
                        let a_off = self.val_off(fid, arg);
                        self.emit_copy_state(p_off, a_off, p_sz);
                    }
                }
                let target = internal_fn_label(self.program, *func);
                let callee_space = self
                    .layout
                    .fn_code_space
                    .get(*func as usize)
                    .copied()
                    .unwrap_or(CodeSpace::Xip);
                self.emit_call_in_space(&target, callee_space);
                if let Some(d_vid) = dst {
                    let ret_sz = type_size(self.program, &callee.ret_ty);
                    if matches!(ret_sz, 1 | 2 | 4) {
                        self.emit_store_val(0, fid, *d_vid, ret_sz);
                    } else if ret_sz > 0 {
                        let d_off = self.val_off(fid, *d_vid);
                        self.emit_copy_state(d_off, self.layout.ret_buf_off, ret_sz);
                    }
                }
            }
            IrInst::ExternCall {
                dst,
                extern_fn,
                args,
            } => {
                let ef = &self.program.externs[*extern_fn as usize];
                let stack_args = args.len().saturating_sub(4);
                let stack_bytes = (stack_args as u32) * 4;
                if stack_bytes > 0 {
                    let _ = writeln!(self.asm, "\tsp += -{stack_bytes}");
                    for (idx, &arg) in args.iter().enumerate().skip(4) {
                        let a_sz = self.val_size(fid, arg);
                        let a_signed = ef
                            .params
                            .get(idx)
                            .is_some_and(|(_, ty, _)| is_signed_ty(ty));
                        self.emit_load_val(0, fid, arg, a_sz, a_signed);
                        let sp_off = ((idx - 4) as u32) * 4;
                        let _ = writeln!(self.asm, "\t[sp+{sp_off}] = r0");
                    }
                }
                for (i, &arg) in args.iter().enumerate().take(4) {
                    let a_sz = self.val_size(fid, arg);
                    let a_signed = ef.params.get(i).is_some_and(|(_, ty, _)| is_signed_ty(ty));
                    self.emit_load_val(i as u8, fid, arg, a_sz, a_signed);
                }
                let _ = writeln!(self.asm, "\tcall {}", ef.name);
                if stack_bytes > 0 {
                    let _ = writeln!(self.asm, "\tsp += {stack_bytes}");
                }
                if let Some(d_vid) = dst
                    && let Some((ref rty, _)) = ef.ret
                {
                    let ret_sz = type_size(self.program, rty);
                    if matches!(ret_sz, 1 | 2 | 4) {
                        self.emit_store_val(0, fid, *d_vid, ret_sz);
                    }
                }
            }
            IrInst::CallIndirect {
                dst, addr, args, ..
            } => {
                let stack_args = args.len().saturating_sub(4);
                let stack_bytes = (stack_args as u32) * 4;
                if stack_bytes > 0 {
                    let _ = writeln!(self.asm, "\tsp += -{stack_bytes}");
                    for (idx, &(arg, ref ty)) in args.iter().enumerate().skip(4) {
                        let a_sz = type_size(self.program, ty);
                        self.emit_load_val(0, fid, arg, a_sz, is_signed_ty(ty));
                        let sp_off = ((idx - 4) as u32) * 4;
                        let _ = writeln!(self.asm, "\t[sp+{sp_off}] = r0");
                    }
                }
                for (i, &(arg, ref ty)) in args.iter().enumerate().take(4) {
                    let a_sz = type_size(self.program, ty);
                    self.emit_load_val(i as u8, fid, arg, a_sz, is_signed_ty(ty));
                }
                // Load target pointer into r14 last so large-offset arg loads cannot clobber it.
                self.emit_load_val(14, fid, *addr, 4, false);
                let _ = writeln!(self.asm, "\tcall r14");
                if stack_bytes > 0 {
                    let _ = writeln!(self.asm, "\tsp += {stack_bytes}");
                }
                if let Some(d_vid) = dst {
                    let ret_sz = self.val_size(fid, *d_vid);
                    if matches!(ret_sz, 1 | 2 | 4) {
                        self.emit_store_val(0, fid, *d_vid, ret_sz);
                    }
                }
            }
            IrInst::StateTag {
                dst,
                machine_addr,
                machine_id,
            } => {
                let tag_off = u32::from(self.program.machines[*machine_id as usize].tag_offset);
                self.emit_load_val(1, fid, *machine_addr, 4, false);
                self.emit_load_mem(0, 1, tag_off, 1, false, 2);
                self.emit_store_val(0, fid, *dst, 1);
            }
            IrInst::StateTransition {
                machine_id,
                machine_addr,
                to_state,
                field_vals,
                ..
            } => {
                let m = &self.program.machines[*machine_id as usize];
                let tag_off = u32::from(m.tag_offset);
                let payload_off = u32::from(m.payload_offset);
                let p = self.val_off(fid, *machine_addr);

                // Ensure machine_addr is flushed to its Uchiguri slot if register-allocated.
                if let Some(&reg) = self.cur_val_regs.get(machine_addr) {
                    self.emit_store_state(reg, p, 4);
                }

                let exit_hooks: Vec<(u8, u32)> = m
                    .states
                    .iter()
                    .filter_map(|st| st.on_exit.map(|fn_id| (st.id, fn_id)))
                    .collect();
                if !exit_hooks.is_empty() {
                    let exit_done = self.fresh_lbl("st_exit_done");
                    for (st_id, exit_fn) in exit_hooks {
                        let next_lbl = self.fresh_lbl("st_exit_next");
                        self.emit_load_state(1, p, 4, false);
                        self.emit_load_mem(0, 1, tag_off, 1, false, 2);
                        self.emit_mov_u32(2, u32::from(st_id));
                        let _ = writeln!(self.asm, "\tif (r0 != r2) goto {next_lbl}");
                        let self_dst = self.slot_off(exit_fn, 0);
                        self.emit_copy_state(self_dst, p, 4);
                        let lbl = internal_fn_label(self.program, exit_fn);
                        let callee_space = self
                            .layout
                            .fn_code_space
                            .get(exit_fn as usize)
                            .copied()
                            .unwrap_or(CodeSpace::Xip);
                        self.emit_call_in_space(&lbl, callee_space);
                        let _ = writeln!(self.asm, "\tgoto {exit_done}\n{next_lbl}:");
                    }
                    let _ = writeln!(self.asm, "{exit_done}:");
                }

                self.emit_load_state(1, p, 4, false);
                self.emit_mov_u32(0, u32::from(*to_state));
                self.emit_store_mem(0, 1, tag_off, 1, 2);

                for &(off, fv, ref fty) in field_vals {
                    let fsz = type_size(self.program, fty);
                    let total_off = payload_off + u32::from(off);
                    self.emit_load_state(1, p, 4, false);
                    if matches!(fsz, 1 | 2 | 4) {
                        self.emit_load_val(0, fid, fv, fsz, false);
                        self.emit_store_mem(0, 1, total_off, fsz, 2);
                    } else {
                        let fva = self.val_off(fid, fv);
                        for i in 0..u32::from(fsz) {
                            self.emit_load_state(0, fva + i, 1, false);
                            self.emit_store_mem(0, 1, total_off + i, 1, 2);
                        }
                    }
                }

                if let Some(enter_fn) = self.program.machines[*machine_id as usize]
                    .states
                    .get(*to_state as usize)
                    .and_then(|st| st.on_enter)
                {
                    let self_dst = self.slot_off(enter_fn, 0);
                    self.emit_copy_state(self_dst, p, 4);
                    let lbl = internal_fn_label(self.program, enter_fn);
                    let callee_space = self
                        .layout
                        .fn_code_space
                        .get(enter_fn as usize)
                        .copied()
                        .unwrap_or(CodeSpace::Xip);
                    self.emit_call_in_space(&lbl, callee_space);
                }
            }
            IrInst::StateDispatch {
                dst,
                machine_id,
                method,
                machine_addr,
                args,
            } => {
                let m = &self.program.machines[*machine_id as usize];
                let tag_off = u32::from(m.tag_offset);
                let p = self.val_off(fid, *machine_addr);
                if let Some(&reg) = self.cur_val_regs.get(machine_addr) {
                    self.emit_store_state(reg, p, 4);
                }

                let done_lbl = self.fresh_lbl("st_disp_done");
                for st in &m.states {
                    let Some(&target_fn) = st.methods.get(method) else {
                        continue;
                    };
                    let next_lbl = self.fresh_lbl("st_disp_next");
                    self.emit_load_state(1, p, 4, false);
                    self.emit_load_mem(0, 1, tag_off, 1, false, 2);
                    self.emit_mov_u32(2, u32::from(st.id));
                    let _ = writeln!(self.asm, "\tif (r0 != r2) goto {next_lbl}");

                    let callee = &self.program.functions[target_fn as usize];
                    let self_dst = self.slot_off(target_fn, 0);
                    self.emit_copy_state(self_dst, p, 4);
                    for (i, &arg) in args.iter().enumerate() {
                        let p_idx = i + 1;
                        let p_sz = type_size(self.program, &callee.locals[p_idx].ty);
                        let p_off = self.slot_off(target_fn, p_idx as SlotId);
                        if matches!(p_sz, 1 | 2 | 4) {
                            self.emit_load_val(0, fid, arg, p_sz, false);
                            self.emit_store_state(0, p_off, p_sz);
                        } else if p_sz > 0 {
                            let a_off = self.val_off(fid, arg);
                            self.emit_copy_state(p_off, a_off, p_sz);
                        }
                    }
                    let lbl = internal_fn_label(self.program, target_fn);
                    let callee_space = self
                        .layout
                        .fn_code_space
                        .get(target_fn as usize)
                        .copied()
                        .unwrap_or(CodeSpace::Xip);
                    self.emit_call_in_space(&lbl, callee_space);
                    if let Some(d_vid) = dst {
                        let ret_sz = type_size(self.program, &callee.ret_ty);
                        if matches!(ret_sz, 1 | 2 | 4) {
                            self.emit_store_val(0, fid, *d_vid, ret_sz);
                        } else if ret_sz > 0 {
                            let d_off = self.val_off(fid, *d_vid);
                            self.emit_copy_state(d_off, self.layout.ret_buf_off, ret_sz);
                        }
                    }
                    let _ = writeln!(self.asm, "\tgoto {done_lbl}\n{next_lbl}:");
                }
                let _ = writeln!(self.asm, "{done_lbl}:");
            }
            IrInst::CriticalEnter => {
                let _ = writeln!(self.asm, "\tcli");
            }
            IrInst::CriticalExit => {
                let _ = writeln!(self.asm, "\tcsync");
                let _ = writeln!(self.asm, "\tsti");
            }
            IrInst::InlineAsm {
                template,
                inputs,
                outputs,
                dst,
                ..
            } => {
                // Load non-r14 inputs first, then r14 last so large-offset `emit_load_state`
                // scratch `r14` cannot clobber an already-loaded `r14` input.
                let mut r14_input: Option<(ValueId, &IrType)> = None;
                for (reg, vid, ty) in inputs {
                    let rnum = parse_pi32v2_reg(reg)?;
                    if rnum == 14 {
                        r14_input = Some((*vid, ty));
                    } else {
                        let sz = type_size(self.program, ty);
                        self.emit_load_val(rnum, fid, *vid, sz, is_signed_ty(ty));
                    }
                }
                if let Some((vid, ty)) = r14_input {
                    let sz = type_size(self.program, ty);
                    self.emit_load_val(14, fid, vid, sz, is_signed_ty(ty));
                }
                for line in template.lines() {
                    let t = line.trim();
                    if !t.is_empty() {
                        let _ = writeln!(self.asm, "\t{t}");
                    }
                }
                if let Some((reg, d_vid, ty)) = dst {
                    let rnum = parse_pi32v2_reg(reg)?;
                    let sz = type_size(self.program, ty);
                    if rnum == 14 {
                        // Avoid r14 scratch clobber inside `emit_store_val` for large offsets.
                        let _ = writeln!(self.asm, "\tr0 = r14");
                        self.emit_store_val(0, fid, *d_vid, sz);
                    } else {
                        self.emit_store_val(rnum, fid, *d_vid, sz);
                    }
                }
                if outputs.len() == 1 {
                    let (reg, addr, ty) = &outputs[0];
                    let rnum = parse_pi32v2_reg(reg)?;
                    let sz = type_size(self.program, ty);
                    let src_reg = if rnum == 14 {
                        let _ = writeln!(self.asm, "\tr0 = r14");
                        0
                    } else {
                        rnum
                    };
                    let addr_reg = if src_reg == 1 { 2 } else { 1 };
                    self.emit_load_val(addr_reg, fid, *addr, 4, false);
                    self.emit_store_mem(src_reg, addr_reg, 0, sz, 14);
                } else if outputs.len() > 1 {
                    // Stage multiple output registers on stack so loading addresses into r1/r14
                    // cannot clobber unread output registers.
                    let n = outputs.len() as u32;
                    let bytes = n * 4;
                    let _ = writeln!(self.asm, "\tsp += -{bytes}");
                    for (i, (reg, _, _)) in outputs.iter().enumerate() {
                        let rnum = parse_pi32v2_reg(reg)?;
                        let sp_off = (i as u32) * 4;
                        let _ = writeln!(self.asm, "\t[sp+{sp_off}] = r{rnum}");
                    }
                    for (i, (_, addr, ty)) in outputs.iter().enumerate() {
                        let sz = type_size(self.program, ty);
                        let sp_off = (i as u32) * 4;
                        self.emit_load_val(1, fid, *addr, 4, false);
                        let _ = writeln!(self.asm, "\tr0 = [sp+{sp_off}]");
                        self.emit_store_mem(0, 1, 0, sz, 14);
                    }
                    let _ = writeln!(self.asm, "\tsp += {bytes}");
                }
            }
            IrInst::Assert { cond, .. } | IrInst::Check { cond, .. } => {
                let ok_lbl = self.fresh_lbl("assert_ok");
                self.emit_load_val(0, fid, *cond, 1, false);
                let _ = writeln!(self.asm, "\tif (r0 != 0) goto {ok_lbl}");
                let trap = self.fresh_lbl("trap");
                let _ = writeln!(self.asm, "{trap}:\n\tgoto {trap}");
                let _ = writeln!(self.asm, "{ok_lbl}:");
            }
            IrInst::Select {
                dst,
                cond,
                true_val,
                false_val,
                ty,
            } => {
                let sz = type_size(self.program, ty);
                let signed = is_signed_ty(ty);
                let false_lbl = self.fresh_lbl("sel_fl");
                let done_lbl = self.fresh_lbl("sel_dn");
                let dr = self.dst_reg_or(*dst, 0);
                let cr = self.load_val_or_reg(2, fid, *cond, 1, false);
                let _ = writeln!(self.asm, "\tif (r{cr} == 0) goto {false_lbl}");
                let tr = self.load_val_or_reg(0, fid, *true_val, sz, signed);
                if dr != tr {
                    let _ = writeln!(self.asm, "\tr{dr} = r{tr}");
                }
                let _ = writeln!(self.asm, "\tgoto {done_lbl}");
                let _ = writeln!(self.asm, "{false_lbl}:");
                let fr = self.load_val_or_reg(1, fid, *false_val, sz, signed);
                if dr != fr {
                    let _ = writeln!(self.asm, "\tr{dr} = r{fr}");
                }
                let _ = writeln!(self.asm, "{done_lbl}:");
                self.finish_dst(dr, fid, *dst, sz);
            }
            IrInst::Panic { .. } => {
                let trap = self.fresh_lbl("panic");
                let _ = writeln!(self.asm, "{trap}:\n\tgoto {trap}");
            }
            other => {
                return Err(format!(
                    "pi32v2 backend does not support IR instruction `{other:?}`"
                ));
            }
        }
        Ok(())
    }

    fn emit_binop(
        &mut self,
        fid: u32,
        dst: ValueId,
        op: IrBinOp,
        ty: &IrType,
        lhs: ValueId,
        rhs: ValueId,
    ) {
        let sz = type_size(self.program, ty);
        let signed = is_signed_ty(ty);

        match op {
            IrBinOp::Add | IrBinOp::Sub | IrBinOp::BitAnd | IrBinOp::BitOr | IrBinOp::BitXor => {
                let dr = self.dst_reg_or(dst, 0);
                // Use 1-instruction `rD += imm` for small signed constant add/sub (-128..=127).
                if matches!(op, IrBinOp::Add | IrBinOp::Sub)
                    && let Some(&(rc, _)) = self.cur_consts.get(&rhs)
                {
                    let delta_i64 = if op == IrBinOp::Add {
                        (rc as i32) as i64
                    } else {
                        -((rc as i32) as i64)
                    };
                    if (-128..=127).contains(&delta_i64) {
                        let lr = self.load_val_or_reg(0, fid, lhs, sz, signed);
                        if dr != lr {
                            let _ = writeln!(self.asm, "\tr{dr} = r{lr}");
                        }
                        if delta_i64 != 0 {
                            let _ = writeln!(self.asm, "\tr{dr} += {delta_i64}");
                        }
                        self.finish_dst(dr, fid, dst, sz);
                        return;
                    }
                }
                let lr = self.load_val_or_reg(0, fid, lhs, sz, signed);
                let rr = self.load_val_or_reg(1, fid, rhs, sz, signed);
                let sym = match op {
                    IrBinOp::Add => "+",
                    IrBinOp::Sub => "-",
                    IrBinOp::BitAnd => "&",
                    IrBinOp::BitOr => "|",
                    IrBinOp::BitXor => "^",
                    _ => unreachable!(),
                };
                let _ = writeln!(self.asm, "\tr{dr} = r{lr} {sym} r{rr}");
                self.finish_dst(dr, fid, dst, sz);
            }
            IrBinOp::Shl | IrBinOp::Shr => {
                let r_sz = self.val_size(fid, rhs);
                let mask = match sz {
                    1 => 7u32,
                    2 => 15u32,
                    _ => 31u32,
                };
                let sym = if op == IrBinOp::Shl {
                    "<<"
                } else if signed {
                    ">>>"
                } else {
                    ">>"
                };
                let dr = self.dst_reg_or(dst, 0);
                let lr = self.load_val_or_reg(0, fid, lhs, sz, signed);
                if let Some(&(rc, _)) = self.cur_consts.get(&rhs) {
                    let sh = (rc as u32) & mask;
                    if sh != 0 {
                        let _ = writeln!(self.asm, "\tr{dr} = r{lr} {sym} {sh}");
                    } else if dr != lr {
                        let _ = writeln!(self.asm, "\tr{dr} = r{lr}");
                    }
                } else {
                    let rr = self.load_val_or_reg(1, fid, rhs, r_sz, false);
                    let _ = writeln!(self.asm, "\tr1 = r{rr} & 0x{mask:X}");
                    let _ = writeln!(self.asm, "\tr{dr} = r{lr} {sym} r1");
                }
                self.finish_dst(dr, fid, dst, sz);
            }
            IrBinOp::Mul | IrBinOp::MulFixedTrunc => {
                let frac_bits = match ty {
                    IrType::Fixed { frac_bits, .. } => *frac_bits,
                    _ => 0,
                };
                if frac_bits == 0 {
                    let dr = self.dst_reg_or(dst, 0);
                    // #452: Strength-reduce power-of-2 constant integer multiply (`x * (1 << k)`)
                    // to a single-instruction left shift (`rD = rS << k`) without loading `r1`.
                    let pow2_shift = |v: ValueId| -> Option<u32> {
                        let &(c, _) = self.cur_consts.get(&v)?;
                        let c32 = c as u32;
                        (c32 != 0 && c32.is_power_of_two()).then(|| c32.trailing_zeros())
                    };
                    if let Some(sh) = pow2_shift(rhs) {
                        let lr = self.load_val_or_reg(0, fid, lhs, sz, signed);
                        if sh == 0 {
                            if dr != lr {
                                let _ = writeln!(self.asm, "\tr{dr} = r{lr}");
                            }
                        } else {
                            let _ = writeln!(self.asm, "\tr{dr} = r{lr} << {sh}");
                        }
                    } else if let Some(sh) = pow2_shift(lhs) {
                        let rr = self.load_val_or_reg(0, fid, rhs, sz, signed);
                        if sh == 0 {
                            if dr != rr {
                                let _ = writeln!(self.asm, "\tr{dr} = r{rr}");
                            }
                        } else {
                            let _ = writeln!(self.asm, "\tr{dr} = r{rr} << {sh}");
                        }
                    } else {
                        let lr = self.load_val_or_reg(0, fid, lhs, sz, signed);
                        let rr = self.load_val_or_reg(1, fid, rhs, sz, signed);
                        let _ = writeln!(self.asm, "\tr{dr} = r{lr} * r{rr}");
                    }
                    self.finish_dst(dr, fid, dst, sz);
                    return;
                }
                self.emit_load_val(0, fid, lhs, sz, signed);
                self.emit_load_val(1, fid, rhs, sz, signed);
                if sz <= 2 {
                    // 8/16-bit fixed-point products fit cleanly in 32 bits without 64-bit mul.
                    let _ = writeln!(self.asm, "\tr0 = r0 * r1");
                    if signed && op == IrBinOp::MulFixedTrunc {
                        let pos = self.fresh_lbl("fx_pos");
                        let dn = self.fresh_lbl("fx_dn");
                        let _ = writeln!(self.asm, "\tr2 = 0");
                        let _ = writeln!(self.asm, "\tifs (r0 >= r2) goto {pos}");
                        let _ = writeln!(self.asm, "\tr0 = 0x0 - r0");
                        let _ = writeln!(self.asm, "\tr0 = r0 >> {frac_bits}");
                        let _ = writeln!(self.asm, "\tr0 = 0x0 - r0");
                        let _ = writeln!(self.asm, "\tgoto {dn}\n{pos}:");
                        let _ = writeln!(self.asm, "\tr0 = r0 >> {frac_bits}");
                        let _ = writeln!(self.asm, "{dn}:");
                    } else {
                        let sh = if signed { ">>>" } else { ">>" };
                        let _ = writeln!(self.asm, "\tr0 = r0 {sh} {frac_bits}");
                    }
                } else if op == IrBinOp::Mul {
                    // #438.1: Inline 2-instruction 64-bit fixed-point multiply+shift (AC79 mul64
                    // erratum spacing against adjacent `h[...]` loads is enforced in `peephole.rs`).
                    let sfx = if signed { "(s)" } else { "(u)" };
                    let sh = if signed { ">>>=" } else { ">>=" };
                    let _ = writeln!(self.asm, "\tr1_r0 = r0 * r1 {sfx}");
                    let _ = writeln!(self.asm, "\tr1_r0 {sh} {frac_bits}");
                } else {
                    // Signed truncating 32-bit fixed-point multiply stays out-of-line.
                    if self.cur_code_space == CodeSpace::Sram {
                        self.helpers.in_sram = true;
                    }
                    let helper_space = if self.helpers.in_sram {
                        CodeSpace::Sram
                    } else {
                        CodeSpace::Xip
                    };
                    self.emit_mov_u32(2, u32::from(frac_bits));
                    self.helpers.need_mul64_trunc_s = true;
                    self.emit_call_in_space("__aun_mul64_trunc_s", helper_space);
                }
                self.emit_store_val(0, fid, dst, sz);
            }
            IrBinOp::Div | IrBinOp::Rem => {
                let frac_bits = match ty {
                    IrType::Fixed { frac_bits, .. } => *frac_bits,
                    _ => 0,
                };
                let sfx = if signed { "(s)" } else { "(u)" };
                self.emit_load_val(0, fid, lhs, sz, signed);
                self.emit_load_val(1, fid, rhs, sz, signed);
                if op == IrBinOp::Div {
                    if frac_bits > 0 && sz == 4 {
                        if self.cur_code_space == CodeSpace::Sram {
                            self.helpers.in_sram = true;
                        }
                        let helper_space = if self.helpers.in_sram {
                            CodeSpace::Sram
                        } else {
                            CodeSpace::Xip
                        };
                        let _ = writeln!(self.asm, "\tr2 = {frac_bits}");
                        if signed {
                            self.helpers.need_div_fixed_s32 = true;
                            self.helpers.need_div_fixed_u32 = true;
                            self.emit_call_in_space("__aun_div_fixed_s32", helper_space);
                        } else {
                            self.helpers.need_div_fixed_u32 = true;
                            self.emit_call_in_space("__aun_div_fixed_u32", helper_space);
                        }
                    } else {
                        if frac_bits > 0 {
                            let _ = writeln!(self.asm, "\tr0 = r0 << {frac_bits}");
                        }
                        let _ = writeln!(self.asm, "\tr0 = r0 / r1 {sfx}");
                    }
                } else {
                    let _ = writeln!(self.asm, "\tr2 = r0 / r1 {sfx}");
                    let _ = writeln!(self.asm, "\tr2 = r2 * r1");
                    let _ = writeln!(self.asm, "\tr0 = r0 - r2");
                }
                self.emit_store_val(0, fid, dst, sz);
            }
            IrBinOp::Eq | IrBinOp::Ne | IrBinOp::Lt | IrBinOp::Le | IrBinOp::Gt | IrBinOp::Ge => {
                self.emit_load_val(0, fid, lhs, sz, signed);
                self.emit_load_val(1, fid, rhs, sz, signed);
                let kw = if signed && !matches!(op, IrBinOp::Eq | IrBinOp::Ne) {
                    "ifs"
                } else {
                    "if"
                };
                let cmp_sym = match op {
                    IrBinOp::Eq => "==",
                    IrBinOp::Ne => "!=",
                    IrBinOp::Lt => "<",
                    IrBinOp::Le => "<=",
                    IrBinOp::Gt => ">",
                    IrBinOp::Ge => ">=",
                    _ => unreachable!(),
                };
                let t_lbl = self.fresh_lbl("cmp_t");
                let d_lbl = self.fresh_lbl("cmp_d");
                let _ = writeln!(self.asm, "\t{kw} (r0 {cmp_sym} r1) goto {t_lbl}");
                let _ = writeln!(self.asm, "\tr0 = 0");
                let _ = writeln!(self.asm, "\tgoto {d_lbl}\n{t_lbl}:");
                let _ = writeln!(self.asm, "\tr0 = 1");
                let _ = writeln!(self.asm, "{d_lbl}:");
                self.emit_store_val(0, fid, dst, 1);
            }
        }
    }

    fn emit_context_init_fn(&mut self) {
        let _ = writeln!(self.asm, "\t.text");
        let _ = writeln!(self.asm, "\t.globl\taun_state_init");
        let _ = writeln!(self.asm, "\t.p2align\t1");
        let _ = writeln!(self.asm, "\t.type\taun_state_init,@function");
        let _ = writeln!(self.asm, "aun_state_init:");
        let _ = writeln!(self.asm, "\t[--sp] = {{rets, r14}}");
        // r0 = void *ctx. Zero-fill AUN_STATE_SIZE bytes (4-byte aligned).
        let zero_lp = self.fresh_lbl("init_zero");
        let _ = writeln!(self.asm, "\tr1 = r0");
        self.emit_mov_u32(2, self.layout.total_state_size / 4);
        let _ = writeln!(self.asm, "\tr3 = 0");
        let _ = writeln!(self.asm, "{zero_lp}:");
        let _ = writeln!(self.asm, "\t[r1++=4] = r3");
        let _ = writeln!(self.asm, "\tif (--r2 != 0) goto {zero_lp}");

        // Copy non-zero mutable global initializers from `.rodata`.
        for (i, (off, bytes)) in self.layout.ram_inits.iter().enumerate() {
            if bytes.is_empty() {
                continue;
            }
            let cp_lp = self.fresh_lbl("init_cp");
            self.emit_add_imm(1, 0, *off, 3);
            let _ = writeln!(self.asm, "\tr2 = __aun_init_{i}");
            self.emit_mov_u32(3, bytes.len() as u32);
            let _ = writeln!(self.asm, "{cp_lp}:");
            let _ = writeln!(self.asm, "\tr14 = b[r2++=1] (u)");
            let _ = writeln!(self.asm, "\tb[r1++=1] = r14");
            let _ = writeln!(self.asm, "\tif (--r3 != 0) goto {cp_lp}");
        }
        let _ = writeln!(self.asm, "\t{{pc, r14}} = [sp++]");
        let _ = writeln!(self.asm, "\t.size\taun_state_init, .-aun_state_init\n");
    }

    fn emit_mul64_helpers(&mut self) {
        if !self.helpers.need_mul64_shr_s
            && !self.helpers.need_mul64_shr_u
            && !self.helpers.need_mul64_trunc_s
            && !self.helpers.need_div_fixed_u32
            && !self.helpers.need_div_fixed_s32
        {
            return;
        }
        let space = if self.helpers.in_sram {
            CodeSpace::Sram
        } else {
            CodeSpace::Xip
        };
        self.emit_section_for_space(space);

        if self.helpers.need_mul64_shr_s {
            let _ = writeln!(self.asm, "\t.p2align\t1");
            let _ = writeln!(self.asm, "\t.type\t__aun_mul64_shr_s,@function");
            let _ = writeln!(self.asm, "__aun_mul64_shr_s:");
            let _ = writeln!(self.asm, "\tr1_r0 = r0 * r1 (s)");
            let _ = writeln!(self.asm, "\tr1_r0 >>>= r2");
            let _ = writeln!(self.asm, "\trts");
            let _ = writeln!(
                self.asm,
                "\t.size\t__aun_mul64_shr_s, .-__aun_mul64_shr_s\n"
            );
        }
        if self.helpers.need_mul64_shr_u {
            let _ = writeln!(self.asm, "\t.p2align\t1");
            let _ = writeln!(self.asm, "\t.type\t__aun_mul64_shr_u,@function");
            let _ = writeln!(self.asm, "__aun_mul64_shr_u:");
            let _ = writeln!(self.asm, "\tr1_r0 = r0 * r1 (u)");
            let _ = writeln!(self.asm, "\tr1_r0 >>= r2");
            let _ = writeln!(self.asm, "\trts");
            let _ = writeln!(
                self.asm,
                "\t.size\t__aun_mul64_shr_u, .-__aun_mul64_shr_u\n"
            );
        }
        if self.helpers.need_mul64_trunc_s {
            let _ = writeln!(self.asm, "\t.p2align\t1");
            let _ = writeln!(self.asm, "\t.type\t__aun_mul64_trunc_s,@function");
            let _ = writeln!(self.asm, "__aun_mul64_trunc_s:");
            let _ = writeln!(self.asm, "\tr1_r0 = r0 * r1 (s)");
            let _ = writeln!(self.asm, "\tr3 = 0");
            let _ = writeln!(self.asm, "\tifs (r1 >= r3) goto .L_m64t_pos");
            // Negate 64-bit product r1_r0 -> shift logically -> negate low 32-bit result
            let _ = writeln!(self.asm, "\tr0 = ~r0");
            let _ = writeln!(self.asm, "\tr1 = ~r1");
            let _ = writeln!(self.asm, "\tr0 += 1");
            let _ = writeln!(self.asm, "\tif (r0 != 0) goto .L_m64t_nc");
            let _ = writeln!(self.asm, "\tr1 += 1");
            let _ = writeln!(self.asm, ".L_m64t_nc:");
            let _ = writeln!(self.asm, "\tr1_r0 >>= r2");
            let _ = writeln!(self.asm, "\tr0 = 0x0 - r0");
            let _ = writeln!(self.asm, "\trts");
            let _ = writeln!(self.asm, ".L_m64t_pos:");
            let _ = writeln!(self.asm, "\tr1_r0 >>= r2");
            let _ = writeln!(self.asm, "\trts");
            let _ = writeln!(
                self.asm,
                "\t.size\t__aun_mul64_trunc_s, .-__aun_mul64_trunc_s\n"
            );
        }
        if self.helpers.need_div_fixed_u32 {
            // 64-by-32 unsigned restoring division: r0 = ((u64::from(r0) << r2) / u64::from(r1)) as u32.
            let _ = writeln!(self.asm, "\t.p2align\t1");
            let _ = writeln!(self.asm, "\t.type\t__aun_div_fixed_u32,@function");
            let _ = writeln!(self.asm, "__aun_div_fixed_u32:");
            let _ = writeln!(self.asm, "\t[--sp] = {{rets, r7-r4}}");
            // r4 = lo = r0 << r2, r5 = rem = (r0 >> (32 - r2)) % r1, r6 = divisor = r1, r7 = quot = 0
            let _ = writeln!(self.asm, "\tr6 = r1");
            let _ = writeln!(self.asm, "\tr4 = r0 << r2");
            let _ = writeln!(self.asm, "\tr3 = 32");
            let _ = writeln!(self.asm, "\tr3 = r3 - r2");
            let _ = writeln!(self.asm, "\tr5 = r0 >> r3");
            let _ = writeln!(self.asm, "\tr3 = r5 / r6 (u)");
            let _ = writeln!(self.asm, "\tr3 = r3 * r6");
            let _ = writeln!(self.asm, "\tr5 = r5 - r3");
            let _ = writeln!(self.asm, "\tr7 = 0");
            let _ = writeln!(self.asm, "\tr2 = 32");
            let _ = writeln!(self.asm, ".L_dfu_lp:");
            let _ = writeln!(self.asm, "\tr3 = r5 >> 31");
            let _ = writeln!(self.asm, "\tr5 = r5 << 1");
            let _ = writeln!(self.asm, "\tr0 = r4 >> 31");
            let _ = writeln!(self.asm, "\tr5 = r5 | r0");
            let _ = writeln!(self.asm, "\tr4 = r4 << 1");
            let _ = writeln!(self.asm, "\tr7 = r7 << 1");
            let _ = writeln!(self.asm, "\tif (r3 != 0) goto .L_dfu_sub");
            let _ = writeln!(self.asm, "\tif (r5 < r6) goto .L_dfu_next");
            let _ = writeln!(self.asm, ".L_dfu_sub:");
            let _ = writeln!(self.asm, "\tr5 = r5 - r6");
            let _ = writeln!(self.asm, "\tr0 = 1");
            let _ = writeln!(self.asm, "\tr7 = r7 | r0");
            let _ = writeln!(self.asm, ".L_dfu_next:");
            let _ = writeln!(self.asm, "\tif (--r2 != 0) goto .L_dfu_lp");
            let _ = writeln!(self.asm, "\tr0 = r7");
            let _ = writeln!(self.asm, "\t{{pc, r7-r4}} = [sp++]");
            let _ = writeln!(
                self.asm,
                "\t.size\t__aun_div_fixed_u32, .-__aun_div_fixed_u32\n"
            );
        }
        if self.helpers.need_div_fixed_s32 {
            // 64-by-32 signed fixed-point division via __aun_div_fixed_u32.
            let _ = writeln!(self.asm, "\t.p2align\t1");
            let _ = writeln!(self.asm, "\t.type\t__aun_div_fixed_s32,@function");
            let _ = writeln!(self.asm, "__aun_div_fixed_s32:");
            let _ = writeln!(self.asm, "\t[--sp] = {{rets, r4}}");
            let _ = writeln!(self.asm, "\tr4 = r0 ^ r1");
            let _ = writeln!(self.asm, "\tr3 = 0");
            let _ = writeln!(self.asm, "\tifs (r0 >= r3) goto .L_dfs_a");
            let _ = writeln!(self.asm, "\tr0 = 0x0 - r0");
            let _ = writeln!(self.asm, ".L_dfs_a:");
            let _ = writeln!(self.asm, "\tifs (r1 >= r3) goto .L_dfs_b");
            let _ = writeln!(self.asm, "\tr1 = 0x0 - r1");
            let _ = writeln!(self.asm, ".L_dfs_b:");
            let _ = writeln!(self.asm, "\tcall __aun_div_fixed_u32");
            let _ = writeln!(self.asm, "\tr3 = 0");
            let _ = writeln!(self.asm, "\tifs (r4 >= r3) goto .L_dfs_dn");
            let _ = writeln!(self.asm, "\tr0 = 0x0 - r0");
            let _ = writeln!(self.asm, ".L_dfs_dn:");
            let _ = writeln!(self.asm, "\t{{pc, r4}} = [sp++]");
            let _ = writeln!(
                self.asm,
                "\t.size\t__aun_div_fixed_s32, .-__aun_div_fixed_s32\n"
            );
        }
    }

    fn emit_rodata_and_state(&mut self) {
        // 1. Read-only globals (`static` / `const` tables).
        let mut ro_globals: Vec<usize> = self
            .layout
            .global_locs
            .iter()
            .filter_map(|(&idx, &loc)| match loc {
                GlobalLoc::Rom(_) => Some(idx),
                GlobalLoc::Ram(_) => None,
            })
            .collect();
        ro_globals.sort_unstable();

        if !ro_globals.is_empty()
            || (self.opts.state_model == StateModel::Context && !self.layout.ram_inits.is_empty())
        {
            let _ = writeln!(self.asm, "\t.section\t.rodata,\"a\",@progbits");
            for idx in ro_globals {
                let g = &self.program.globals[idx];
                let sz = self.program.type_size_u32(&g.ty).max(1) as usize;
                let mut raw = vec![0u8; sz];
                let n = g.init.len().min(sz);
                raw[..n].copy_from_slice(&g.init[..n]);
                let _ = writeln!(self.asm, "\t.p2align\t2");
                let _ = writeln!(self.asm, "\t.type\t__aun_ro_{idx},@object");
                let _ = writeln!(self.asm, "__aun_ro_{idx}:");
                emit_byte_lines(&mut self.asm, &raw);
                let _ = writeln!(self.asm, "\t.size\t__aun_ro_{idx}, {sz}\n");
            }
            if self.opts.state_model == StateModel::Context {
                for (i, (_off, bytes)) in self.layout.ram_inits.iter().enumerate() {
                    let _ = writeln!(self.asm, "\t.p2align\t2");
                    let _ = writeln!(self.asm, "__aun_init_{i}:");
                    emit_byte_lines(&mut self.asm, bytes);
                    let _ = writeln!(self.asm, "\t.size\t__aun_init_{i}, {}\n", bytes.len());
                }
            }
        }

        // 2. Static state buffer `__aun_ram` in `StaticBss` mode.
        if self.opts.state_model == StateModel::StaticBss {
            let total = self.layout.total_state_size as usize;
            if self.layout.ram_inits.is_empty() {
                let _ = writeln!(self.asm, "\t.bss");
                let _ = writeln!(self.asm, "\t.p2align\t2");
                let _ = writeln!(self.asm, "\t.type\t__aun_ram,@object");
                let _ = writeln!(self.asm, "__aun_ram:");
                let _ = writeln!(self.asm, "\t.zero\t{total}");
                let _ = writeln!(self.asm, "\t.size\t__aun_ram, {total}");
            } else {
                let mut img = vec![0u8; total];
                for (off, bytes) in &self.layout.ram_inits {
                    let start = *off as usize;
                    let end = (start + bytes.len()).min(total);
                    img[start..end].copy_from_slice(&bytes[..end - start]);
                }
                let _ = writeln!(self.asm, "\t.data");
                let _ = writeln!(self.asm, "\t.p2align\t2");
                let _ = writeln!(self.asm, "\t.type\t__aun_ram,@object");
                let _ = writeln!(self.asm, "__aun_ram:");
                emit_byte_lines(&mut self.asm, &img);
                let _ = writeln!(self.asm, "\t.size\t__aun_ram, {total}");
            }
        }
    }
}

fn parse_pi32v2_reg(reg: &str) -> Result<u8, String> {
    let rnum: u8 = reg
        .strip_prefix('r')
        .and_then(|n| n.parse().ok())
        .ok_or_else(|| format!("invalid pi32v2 asm! register `{reg}`"))?;
    if rnum > 14 {
        return Err(format!(
            "pi32v2 asm! register `{reg}` out of range (expected r0..r14)"
        ));
    }
    Ok(rnum)
}

fn emit_byte_lines(out: &mut String, bytes: &[u8]) {
    for chunk in bytes.chunks(16) {
        let _ = write!(out, "\t.byte\t");
        for (i, b) in chunk.iter().enumerate() {
            if i > 0 {
                let _ = write!(out, ", ");
            }
            let _ = write!(out, "0x{b:02X}");
        }
        let _ = writeln!(out);
    }
}

fn collect_phi_copies(program: &IrProgram, func: &aun_ir::IrFunction) -> PhiCopyMap {
    let mut map: PhiCopyMap = HashMap::new();
    for bb in &func.blocks {
        for inst in &bb.insts {
            if let IrInst::Phi { dst, ty, incoming } = inst {
                let sz = type_size(program, ty);
                for &(pred_bb, val) in incoming {
                    map.entry((pred_bb, bb.id))
                        .or_default()
                        .push((*dst, val, sz));
                }
            }
        }
    }
    map
}
