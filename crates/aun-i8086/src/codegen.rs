//! Intel 8086 (`i8086`, 16-bit real mode, Tiny model + automatic `ES` far-segment access)
//! code generator lowering `aun-ir` to Intel-syntax 8086 assembly and linking via `aun-i8086::asm` + `aun-link`.

use crate::asm::assemble_i8086;
use crate::layout::{GlobalLoc, LayoutI8086, compute_layout, type_size};
use crate::{CompileOptions, I8086Output};
use aun_ir::*;
use std::collections::HashMap;
use std::fmt::Write;

mod add_carry;
mod rotate;

fn sanitize_sym(name: &str) -> String {
    name.replace("::", "__")
}

fn fn_label(program: &IrProgram, fid: u32) -> String {
    let f = &program.functions[fid as usize];
    if f.name == "main" {
        "main".to_string()
    } else if let Some(ref exp) = f.export_name {
        exp.clone()
    } else {
        format!("__fn_{}", sanitize_sym(&f.name))
    }
}

use aun_ir::codegen_util::is_signed_ty;

type PhiCopyMap = HashMap<(BlockId, BlockId), Vec<(u16, u16, u16)>>;

struct Codegen<'a> {
    program: &'a IrProgram,
    layout: &'a LayoutI8086,
    asm: String,
    lbl_counter: u32,
    lbl_scope: Option<u32>,
    carry_steps: aun_ir::add_carry::Steps,
    fn_consts: std::collections::HashMap<ValueId, (u64, u16)>,
    cur_slot_regs: std::collections::HashMap<SlotId, &'static str>,
    cur_saved_bp: bool,
}

impl<'a> Codegen<'a> {
    fn new(
        program: &'a aun_ir::pipeline::PreparedIr,
        layout: &'a LayoutI8086,
        _opts: &'a CompileOptions,
    ) -> Self {
        Self::new_raw(program.as_program(), layout, None)
    }

    fn new_raw(program: &'a IrProgram, layout: &'a LayoutI8086, lbl_scope: Option<u32>) -> Self {
        Self {
            program,
            layout,
            asm: String::new(),
            lbl_counter: 0,
            lbl_scope,
            carry_steps: Default::default(),
            fn_consts: std::collections::HashMap::new(),
            cur_slot_regs: std::collections::HashMap::new(),
            cur_saved_bp: false,
        }
    }

    fn fresh_lbl(&mut self, prefix: &str) -> String {
        let id = self.lbl_counter;
        self.lbl_counter += 1;
        match self.lbl_scope {
            Some(fid) => format!("__{prefix}_f{fid}_{id}"),
            None => format!("__{prefix}_{id}"),
        }
    }

    fn val_addr(&self, fid: u32, v: ValueId) -> u16 {
        self.layout.val_addrs[&(fid, v)]
    }

    fn val_size(&self, fid: u32, v: ValueId) -> u16 {
        self.layout.val_sizes.get(&(fid, v)).copied().unwrap_or(1)
    }

    fn slot_addr(&self, fid: u32, slot: SlotId) -> u16 {
        self.layout.slot_addrs[fid as usize][slot as usize]
    }

    fn val_seg(&self, fid: u32, v: ValueId) -> Option<u16> {
        self.layout.val_segs.get(&(fid, v)).copied()
    }

    /// Loads the address of the state tag of the machine whose pointer is stored at `p` into `bx`.
    fn emit_load_tag_ptr(&mut self, p: u16, tag_offset: u16) {
        let _ = writeln!(self.asm, "    mov bx, [0x{p:04X}]");
        if tag_offset != 0 {
            let _ = writeln!(self.asm, "    add bx, 0x{tag_offset:04X}");
        }
    }

    /// Emits a 5-byte near conditional jump (`J!cc skip; JMP target`) so branches work across
    /// the entire 64 KiB Tiny-model segment on authentic 8086/8088 (whose `Jcc` is rel8-only).
    fn emit_jcc_near(&mut self, inv_cc: &str, target: &str) {
        let skip = self.fresh_lbl("jcc_skip");
        let _ = writeln!(self.asm, "    {inv_cc} {skip}\n    jmp {target}\n{skip}:");
    }

    /// Copies `n` bytes between two near `DS` addresses.
    fn emit_copy_bytes(&mut self, dst: u16, src: u16, n: u16) {
        if dst == src || n == 0 {
            return;
        }
        if n == 1 {
            let _ = writeln!(
                self.asm,
                "    mov al, [0x{src:04X}]\n    mov [0x{dst:04X}], al"
            );
            return;
        }
        if n == 2 {
            let _ = writeln!(
                self.asm,
                "    mov ax, [0x{src:04X}]\n    mov [0x{dst:04X}], ax"
            );
            return;
        }
        if n == 4 {
            let _ = writeln!(
                self.asm,
                "    mov ax, [0x{src:04X}]\n    mov [0x{dst:04X}], ax\n    mov ax, [0x{:04X}]\n    mov [0x{:04X}], ax",
                src.wrapping_add(2),
                dst.wrapping_add(2)
            );
            return;
        }
        let _ = writeln!(
            self.asm,
            "    mov ax, ds\n    mov es, ax\n    mov si, 0x{src:04X}\n    mov di, 0x{dst:04X}\n    mov cx, 0x{n:04X}\n    rep movsb"
        );
    }

    /// Loads a 1-, 2-, or 4-byte value from `DS:[addr]` into `AX` (or `DX:AX` for 4 bytes),
    /// sign- or zero-extending when widening 1->2 bytes.
    fn emit_load_ax(&mut self, addr: u16, sz: u16, signed: bool) {
        match sz {
            1 => {
                let _ = writeln!(self.asm, "    mov al, [0x{addr:04X}]");
                if signed {
                    let _ = writeln!(self.asm, "    cbw");
                } else {
                    let _ = writeln!(self.asm, "    xor ah, ah");
                }
            }
            2 => {
                let _ = writeln!(self.asm, "    mov ax, [0x{addr:04X}]");
            }
            _ => {
                let _ = writeln!(
                    self.asm,
                    "    mov ax, [0x{addr:04X}]\n    mov dx, [0x{:04X}]",
                    addr.wrapping_add(2)
                );
            }
        }
    }

    /// Loads a 1-, 2-, or 4-byte value into `DX:AX` (32-bit), widening from 1 or 2 bytes.
    fn emit_load_dx_ax(&mut self, addr: u16, sz: u16, signed: bool) {
        match sz {
            1 => {
                let _ = writeln!(self.asm, "    mov al, [0x{addr:04X}]");
                if signed {
                    let _ = writeln!(self.asm, "    cbw\n    cwd");
                } else {
                    let _ = writeln!(self.asm, "    xor ah, ah\n    xor dx, dx");
                }
            }
            2 => {
                let _ = writeln!(self.asm, "    mov ax, [0x{addr:04X}]");
                if signed {
                    let _ = writeln!(self.asm, "    cwd");
                } else {
                    let _ = writeln!(self.asm, "    xor dx, dx");
                }
            }
            _ => {
                let _ = writeln!(
                    self.asm,
                    "    mov ax, [0x{addr:04X}]\n    mov dx, [0x{:04X}]",
                    addr.wrapping_add(2)
                );
            }
        }
    }

    fn emit_store_ax(&mut self, addr: u16, sz: u16) {
        match sz {
            1 => {
                let _ = writeln!(self.asm, "    mov [0x{addr:04X}], al");
            }
            2 => {
                let _ = writeln!(self.asm, "    mov [0x{addr:04X}], ax");
            }
            _ => {
                let _ = writeln!(
                    self.asm,
                    "    mov [0x{addr:04X}], ax\n    mov [0x{:04X}], dx",
                    addr.wrapping_add(2)
                );
            }
        }
    }

    /// Emits startup entry point at `code_origin` (`0x0100` for DOS `.COM`).
    fn emit_startup(&mut self) {
        let _ = writeln!(
            self.asm,
            "; Intel 8086 (i8086 Tiny model + automatic ES far access)"
        );
        let _ = writeln!(self.asm, ".org 0x{:04X}", self.layout.code_origin);
        let _ = writeln!(self.asm, "__aun_start:");
        let _ = writeln!(
            self.asm,
            "    cld\n    mov ax, cs\n    mov ds, ax\n    mov es, ax\n    mov ss, ax\n    mov sp, 0xFFFE"
        );

        // Zero-initialize static RAM `[ram_start..ram_used_end)`.
        let ram_bytes = self
            .layout
            .ram_used_end
            .saturating_sub(self.layout.ram_start);
        if ram_bytes > 0 {
            let _ = writeln!(
                self.asm,
                "    mov di, 0x{:04X}\n    mov cx, 0x{:04X}\n    xor al, al\n    rep stosb",
                self.layout.ram_start, ram_bytes
            );
        }

        // Copy non-zero static initializers from code segment into RAM.
        for (idx, init) in self.layout.ram_inits.iter().enumerate() {
            let lbl = format!("__aun_init_{idx}");
            let _ = writeln!(
                self.asm,
                "    mov si, {lbl}\n    mov di, 0x{:04X}\n    mov cx, 0x{:04X}\n    rep movsb",
                init.addr,
                init.bytes.len()
            );
        }

        if let Some(main_fid) = self.program.functions.iter().position(|f| f.name == "main") {
            let main_lbl = fn_label(self.program, main_fid as u32);
            let _ = writeln!(self.asm, "    call {main_lbl}");
        }

        // Clean DOS exit (`INT 21h`, `AH = 4Ch`, exit code `AL = 00h`).
        let _ = writeln!(self.asm, "__aun_exit:");
        let _ = writeln!(self.asm, "    mov ax, 0x4C00\n    int 0x21");
        let _ = writeln!(self.asm, "__aun_halt:");
        let _ = writeln!(self.asm, "    mov ax, 0x4C01\n    int 0x21");
        let _ = writeln!(self.asm, "    cli\n    hlt\n    jmp __aun_halt");
    }

    fn emit_rodata(&mut self) {
        for (idx, init) in self.layout.ram_inits.iter().enumerate() {
            let _ = writeln!(self.asm, "__aun_init_{idx}:");
            self.emit_byte_table(&init.bytes);
        }
        for (idx, g) in self.program.globals.iter().enumerate() {
            if matches!(self.layout.global_locs.get(&idx), Some(GlobalLoc::Rom(_))) {
                let _ = writeln!(self.asm, "__aun_rom_g{idx}:");
                let bytes = if g.init.is_empty() {
                    vec![0u8; type_size(self.program, &g.ty) as usize]
                } else {
                    g.init.clone()
                };
                self.emit_byte_table(&bytes);
            }
        }
    }

    fn emit_byte_table(&mut self, bytes: &[u8]) {
        for chunk in bytes.chunks(16) {
            let _ = write!(self.asm, "    .byte ");
            for (i, &b) in chunk.iter().enumerate() {
                if i > 0 {
                    let _ = write!(self.asm, ", ");
                }
                let _ = write!(self.asm, "0x{b:02X}");
            }
            let _ = writeln!(self.asm);
        }
    }

    fn emit_function(&mut self, fid: u32) -> Result<(), String> {
        let func = &self.program.functions[fid as usize];
        let is_isr = self.program.is_isr_root(func);
        let label = fn_label(self.program, fid);
        let _ = writeln!(self.asm, "\n; fn {}", func.name);
        let _ = writeln!(self.asm, "{label}:");
        if is_isr {
            let _ = writeln!(
                self.asm,
                "    push ax\n    push bx\n    push cx\n    push dx\n    push si\n    push di\n    push ds\n    push es\n    mov ax, cs\n    mov ds, ax"
            );
        }

        // Allocate the hottest cross-block 1/2-byte local slot into callee-saved `bp`.
        let alloc = aun_ir::regalloc::allocate_cross_block_regs(
            self.program,
            func,
            &std::collections::HashMap::new(),
            2,
            1,
        );
        self.cur_slot_regs.clear();
        self.cur_saved_bp = !alloc.slot_regs.is_empty();
        if self.cur_saved_bp {
            let _ = writeln!(self.asm, "    push bp");
            for &sid in alloc.slot_regs.keys() {
                self.cur_slot_regs.insert(sid, "bp");
            }
            for i in 0..func.param_count {
                let sid = i as SlotId;
                if self.cur_slot_regs.contains_key(&sid) {
                    let sz = type_size(self.program, &func.locals[i].ty);
                    let addr = self.slot_addr(fid, sid);
                    self.emit_load_ax(addr, sz, false);
                    let _ = writeln!(self.asm, "    mov bp, ax");
                }
            }
        }

        // Precompute phi edge copies: (pred_block, succ_block) -> Vec<(dst_addr, src_addr, size)>.
        let phi_copies: PhiCopyMap =
            aun_ir::codegen_util::collect_phi_copies_mapped(self.program, func, |v| {
                self.val_addr(fid, v)
            });

        self.carry_steps = aun_ir::add_carry::Steps::collect(func);
        self.fn_consts = aun_ir::regalloc::collect_fn_consts(
            self.program,
            func,
            2,
            &std::collections::HashSet::new(),
        );
        let mut total_uses: std::collections::HashMap<ValueId, usize> =
            std::collections::HashMap::new();
        for blk in &func.blocks {
            for inst in &blk.insts {
                inst.for_each_use(|v| *total_uses.entry(v).or_default() += 1);
            }
            match blk.term {
                Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } => {
                    *total_uses.entry(v).or_default() += 1;
                }
                _ => {}
            }
        }

        let emit_order = aun_ir::cfg::compute_bb_emit_order(func);
        for (pos, &bi) in emit_order.iter().enumerate() {
            let blk = &func.blocks[bi];
            let next_bb = emit_order.get(pos + 1).map(|&nbi| func.blocks[nbi].id);
            let fused_cmp = aun_ir::regalloc::detect_fused_cmp_branch(blk, &total_uses)
                .filter(|&(_, _, lhs, _)| matches!(self.val_size(fid, lhs), 1 | 2));
            let emit_end = if fused_cmp.is_some() {
                blk.insts.len() - 1
            } else {
                blk.insts.len()
            };
            let blk_lbl = format!("{label}__bb{}", blk.id);
            let _ = writeln!(self.asm, "{blk_lbl}:");
            for inst in &blk.insts[..emit_end] {
                self.emit_inst(fid, inst)?;
            }
            self.emit_term(
                fid,
                blk.id,
                next_bb,
                &label,
                &blk.term,
                &phi_copies,
                fused_cmp,
            );
        }
        Ok(())
    }

    fn emit_phi_edge(&mut self, pred: BlockId, succ: BlockId, phi_copies: &PhiCopyMap) {
        if let Some(copies) = phi_copies.get(&(pred, succ)) {
            for &(dst, src, sz) in copies {
                self.emit_copy_bytes(dst, src, sz);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_term(
        &mut self,
        fid: u32,
        cur_bb: BlockId,
        next_bb: Option<BlockId>,
        fn_lbl: &str,
        term: &Terminator,
        phi_copies: &PhiCopyMap,
        fused_cmp: Option<(IrBinOp, &IrType, ValueId, ValueId)>,
    ) {
        match term {
            Terminator::Goto(target) => {
                self.emit_phi_edge(cur_bb, *target, phi_copies);
                if next_bb != Some(*target) {
                    let _ = writeln!(self.asm, "    jmp {fn_lbl}__bb{target}");
                }
            }
            Terminator::Branch {
                cond,
                then_bb,
                else_bb,
            } => {
                // `emit_jcc_near(jcc_true, target)` jumps to `target` when `jcc_true` is FALSE!
                let jcc_true = if let Some((op, ty, lhs, rhs)) = fused_cmp {
                    let signed = is_signed_ty(ty);
                    let l_sz = self.val_size(fid, lhs);
                    let l = self.val_addr(fid, lhs);
                    if l_sz == 1 {
                        let _ = writeln!(self.asm, "    mov al, [0x{l:04X}]");
                        if let Some(&(rc, _)) = self.fn_consts.get(&rhs) {
                            let _ = writeln!(self.asm, "    cmp al, 0x{:02X}", rc as u8);
                        } else {
                            let r = self.val_addr(fid, rhs);
                            let _ = writeln!(self.asm, "    cmp al, [0x{r:04X}]");
                        }
                    } else {
                        let _ = writeln!(self.asm, "    mov ax, [0x{l:04X}]");
                        if let Some(&(rc, _)) = self.fn_consts.get(&rhs) {
                            let _ = writeln!(self.asm, "    cmp ax, 0x{:04X}", rc as u16);
                        } else {
                            let r = self.val_addr(fid, rhs);
                            let _ = writeln!(self.asm, "    cmp ax, [0x{r:04X}]");
                        }
                    }
                    match (op, signed) {
                        (IrBinOp::Eq, _) => "je",
                        (IrBinOp::Ne, _) => "jne",
                        (IrBinOp::Lt, false) => "jb",
                        (IrBinOp::Le, false) => "jbe",
                        (IrBinOp::Gt, false) => "ja",
                        (IrBinOp::Ge, false) => "jae",
                        (IrBinOp::Lt, true) => "jl",
                        (IrBinOp::Le, true) => "jle",
                        (IrBinOp::Gt, true) => "jg",
                        (IrBinOp::Ge, true) => "jge",
                        _ => unreachable!(),
                    }
                } else {
                    let c_addr = self.val_addr(fid, *cond);
                    let _ = writeln!(self.asm, "    mov al, [0x{c_addr:04X}]\n    cmp al, 0x00");
                    "jne"
                };
                let else_tramp = self.fresh_lbl("br_else");
                self.emit_jcc_near(jcc_true, &else_tramp);
                self.emit_phi_edge(cur_bb, *then_bb, phi_copies);
                let _ = writeln!(self.asm, "    jmp {fn_lbl}__bb{then_bb}");
                let _ = writeln!(self.asm, "{else_tramp}:");
                self.emit_phi_edge(cur_bb, *else_bb, phi_copies);
                if next_bb != Some(*else_bb) {
                    let _ = writeln!(self.asm, "    jmp {fn_lbl}__bb{else_bb}");
                }
            }
            Terminator::Return(val) => {
                let is_isr = self
                    .program
                    .is_isr_root(&self.program.functions[fid as usize]);
                if let Some(v) = val {
                    let sz = self.val_size(fid, *v);
                    let addr = self.val_addr(fid, *v);
                    if sz == 1 || sz == 2 || sz == 4 {
                        self.emit_load_ax(addr, sz, false);
                    } else if sz > 0 {
                        self.emit_copy_bytes(self.layout.ret_buf_addr, addr, sz);
                    }
                }
                if self.cur_saved_bp {
                    let _ = writeln!(self.asm, "    pop bp");
                }
                if is_isr {
                    let _ = writeln!(
                        self.asm,
                        "    pop es\n    pop ds\n    pop di\n    pop si\n    pop dx\n    pop cx\n    pop bx\n    pop ax\n    iret"
                    );
                } else {
                    let _ = writeln!(self.asm, "    ret");
                }
            }
            Terminator::Unreachable => {
                let _ = writeln!(self.asm, "    jmp __aun_halt");
            }
            Terminator::Switch(_) => {
                unreachable!(
                    "Terminator::Switch must be lowered by aun_ir::pipeline before codegen"
                )
            }
        }
    }

    fn emit_inst(&mut self, fid: u32, inst: &IrInst) -> Result<(), String> {
        match inst {
            IrInst::AddCarry { dst, .. } => {
                if let Some(step) = self.carry_steps.at(*dst) {
                    self.emit_add_carry(fid, &step);
                }
            }
            IrInst::Phi { .. } => {}
            IrInst::ConstInt { dst, val, ty } => {
                let sz = type_size(self.program, ty);
                let d = self.val_addr(fid, *dst);
                let v = *val as u64;
                match sz {
                    1 => {
                        let _ = writeln!(self.asm, "    mov byte [0x{d:04X}], 0x{:02X}", v as u8);
                    }
                    2 => {
                        let _ = writeln!(self.asm, "    mov word [0x{d:04X}], 0x{:04X}", v as u16);
                    }
                    _ => {
                        let lo = (v & 0xFFFF) as u16;
                        let hi = ((v >> 16) & 0xFFFF) as u16;
                        let _ = writeln!(
                            self.asm,
                            "    mov word [0x{d:04X}], 0x{lo:04X}\n    mov word [0x{:04X}], 0x{hi:04X}",
                            d.wrapping_add(2)
                        );
                    }
                }
            }
            IrInst::ConstBool { dst, val } => {
                let d = self.val_addr(fid, *dst);
                let b = u8::from(*val);
                let _ = writeln!(self.asm, "    mov byte [0x{d:04X}], 0x{b:02X}");
            }
            IrInst::FixedInt {
                dst,
                val,
                base,
                frac_bits,
            } => {
                let sz = base.byte_size();
                let d = self.val_addr(fid, *dst);
                let v = self.val_addr(fid, *val);
                let v_sz = self.val_size(fid, *val);
                self.emit_load_ax(v, v_sz, base.is_signed());
                if *frac_bits > 0 {
                    match sz {
                        1 => {
                            let _ = writeln!(
                                self.asm,
                                "    mov cl, 0x{:02X}\n    shl al, cl",
                                *frac_bits
                            );
                        }
                        2 => {
                            let _ = writeln!(
                                self.asm,
                                "    mov cl, 0x{:02X}\n    shl ax, cl",
                                *frac_bits
                            );
                        }
                        _ => {
                            let lp = self.fresh_lbl("fix32_shl");
                            let _ = writeln!(
                                self.asm,
                                "    mov cl, 0x{:02X}\n{lp}:\n    shl ax, 1\n    adc dx, dx\n    dec cl\n    jnz {lp}",
                                *frac_bits
                            );
                        }
                    }
                }
                self.emit_store_ax(d, sz);
            }
            IrInst::LoadLocal { dst, slot, ty } => {
                let sz = type_size(self.program, ty);
                let d = self.val_addr(fid, *dst);
                if self.cur_slot_regs.contains_key(slot) {
                    let _ = writeln!(self.asm, "    mov ax, bp");
                    self.emit_store_ax(d, sz);
                } else {
                    let s = self.slot_addr(fid, *slot);
                    self.emit_copy_bytes(d, s, sz);
                }
            }
            IrInst::StoreLocal { slot, val, ty } => {
                let sz = type_size(self.program, ty);
                let s = self.val_addr(fid, *val);
                if self.cur_slot_regs.contains_key(slot) {
                    self.emit_load_ax(s, sz, false);
                    let _ = writeln!(self.asm, "    mov bp, ax");
                } else {
                    let d = self.slot_addr(fid, *slot);
                    self.emit_copy_bytes(d, s, sz);
                }
            }
            IrInst::AddrLocal { dst, slot } => {
                let d = self.val_addr(fid, *dst);
                let s = self.slot_addr(fid, *slot);
                let _ = writeln!(self.asm, "    mov word [0x{d:04X}], 0x{s:04X}");
            }
            IrInst::AddrGlobal { dst, global } => {
                let d = self.val_addr(fid, *dst);
                match self.layout.global_locs.get(&(*global as usize)) {
                    Some(GlobalLoc::NearRam(addr)) => {
                        let _ = writeln!(self.asm, "    mov word [0x{d:04X}], 0x{addr:04X}");
                    }
                    Some(GlobalLoc::FarSeg { off, .. }) => {
                        // Far segment is tracked statically in `layout.val_segs`; pointer holds 16-bit offset.
                        let _ = writeln!(self.asm, "    mov word [0x{d:04X}], 0x{off:04X}");
                    }
                    Some(GlobalLoc::Rom(idx)) => {
                        let _ = writeln!(
                            self.asm,
                            "    mov ax, __aun_rom_g{idx}\n    mov [0x{d:04X}], ax"
                        );
                    }
                    None => {
                        return Err(format!("aun-i8086: unknown global id {global}"));
                    }
                }
            }
            IrInst::FieldAddr {
                dst,
                base,
                byte_offset,
            } => {
                let b = self.val_addr(fid, *base);
                let d = self.val_addr(fid, *dst);
                if *byte_offset == 0 {
                    self.emit_copy_bytes(d, b, 2);
                } else {
                    let _ = writeln!(
                        self.asm,
                        "    mov ax, [0x{b:04X}]\n    add ax, 0x{:04X}\n    mov [0x{d:04X}], ax",
                        *byte_offset
                    );
                }
            }
            IrInst::IndexAddr {
                dst,
                base,
                index,
                elem_size,
                ..
            } => {
                let b = self.val_addr(fid, *base);
                let ix = self.val_addr(fid, *index);
                let ix_sz = self.val_size(fid, *index);
                let d = self.val_addr(fid, *dst);
                self.emit_load_ax(ix, ix_sz, false);
                if *elem_size == 2 {
                    let _ = writeln!(self.asm, "    shl ax, 1");
                } else if *elem_size == 4 {
                    let _ = writeln!(self.asm, "    shl ax, 1\n    shl ax, 1");
                } else if *elem_size != 1 {
                    let _ = writeln!(self.asm, "    mov bx, 0x{:04X}\n    mul bx", *elem_size);
                }
                let _ = writeln!(self.asm, "    add ax, [0x{b:04X}]\n    mov [0x{d:04X}], ax");
            }
            IrInst::MakeSlice { dst, ptr, len, .. } => {
                let d = self.val_addr(fid, *dst);
                let p = self.val_addr(fid, *ptr);
                let l = self.val_addr(fid, *len);
                let l_sz = self.val_size(fid, *len);
                self.emit_copy_bytes(d, p, 2);
                self.emit_load_ax(l, l_sz, false);
                let _ = writeln!(self.asm, "    mov [0x{:04X}], ax", d.wrapping_add(2));
            }
            IrInst::SlicePtr { dst, slice, .. } => {
                let d = self.val_addr(fid, *dst);
                let s = self.val_addr(fid, *slice);
                self.emit_copy_bytes(d, s, 2);
            }
            IrInst::SliceLen { dst, slice } => {
                let d = self.val_addr(fid, *dst);
                let s = self.val_addr(fid, *slice).wrapping_add(2);
                let d_sz = self.val_size(fid, *dst);
                let _ = writeln!(self.asm, "    mov ax, [0x{s:04X}]");
                self.emit_store_ax(d, d_sz);
            }
            IrInst::LoadPtr { dst, addr, ty, .. } => {
                let sz = type_size(self.program, ty);
                let p = self.val_addr(fid, *addr);
                let d = self.val_addr(fid, *dst);
                let far_seg = self.val_seg(fid, *addr);
                let pref = if let Some(seg) = far_seg {
                    let _ = writeln!(self.asm, "    mov ax, 0x{seg:04X}\n    mov es, ax");
                    "es:"
                } else {
                    ""
                };
                match sz {
                    1 => {
                        let _ = writeln!(
                            self.asm,
                            "    mov bx, [0x{p:04X}]\n    mov al, {pref}[bx]\n    mov [0x{d:04X}], al"
                        );
                    }
                    2 => {
                        let _ = writeln!(
                            self.asm,
                            "    mov bx, [0x{p:04X}]\n    mov ax, {pref}[bx]\n    mov [0x{d:04X}], ax"
                        );
                    }
                    4 => {
                        let _ = writeln!(
                            self.asm,
                            "    mov bx, [0x{p:04X}]\n    mov ax, {pref}[bx]\n    mov [0x{d:04X}], ax\n    inc bx\n    inc bx\n    mov ax, {pref}[bx]\n    mov [0x{:04X}], ax",
                            d.wrapping_add(2)
                        );
                    }
                    _ => {
                        let lp = self.fresh_lbl("ldptr");
                        let _ = writeln!(
                            self.asm,
                            "    mov bx, [0x{p:04X}]\n    mov di, 0x{d:04X}\n    mov cx, 0x{sz:04X}\n{lp}:\n    mov al, {pref}[bx]\n    mov [di], al\n    inc bx\n    inc di\n    dec cx\n    jnz {lp}"
                        );
                    }
                }
                if far_seg.is_some() {
                    let _ = writeln!(self.asm, "    mov ax, ds\n    mov es, ax");
                }
            }
            IrInst::StorePtr { addr, val, ty, .. } => {
                let sz = type_size(self.program, ty);
                let p = self.val_addr(fid, *addr);
                let s = self.val_addr(fid, *val);
                let far_seg = self.val_seg(fid, *addr);
                let pref = if let Some(seg) = far_seg {
                    let _ = writeln!(self.asm, "    mov ax, 0x{seg:04X}\n    mov es, ax");
                    "es:"
                } else {
                    ""
                };
                match sz {
                    1 => {
                        let _ = writeln!(
                            self.asm,
                            "    mov bx, [0x{p:04X}]\n    mov al, [0x{s:04X}]\n    mov {pref}[bx], al"
                        );
                    }
                    2 => {
                        let _ = writeln!(
                            self.asm,
                            "    mov bx, [0x{p:04X}]\n    mov ax, [0x{s:04X}]\n    mov {pref}[bx], ax"
                        );
                    }
                    4 => {
                        let _ = writeln!(
                            self.asm,
                            "    mov bx, [0x{p:04X}]\n    mov ax, [0x{s:04X}]\n    mov {pref}[bx], ax\n    inc bx\n    inc bx\n    mov ax, [0x{:04X}]\n    mov {pref}[bx], ax",
                            s.wrapping_add(2)
                        );
                    }
                    _ => {
                        let lp = self.fresh_lbl("stptr");
                        let _ = writeln!(
                            self.asm,
                            "    mov bx, [0x{p:04X}]\n    mov si, 0x{s:04X}\n    mov cx, 0x{sz:04X}\n{lp}:\n    mov al, [si]\n    mov {pref}[bx], al\n    inc si\n    inc bx\n    dec cx\n    jnz {lp}"
                        );
                    }
                }
                if far_seg.is_some() {
                    let _ = writeln!(self.asm, "    mov ax, ds\n    mov es, ax");
                }
            }
            IrInst::MemCopy {
                dst_addr,
                src_addr,
                len,
            } => {
                if *len == 0 {
                    return Ok(());
                }
                let d_ptr = self.val_addr(fid, *dst_addr);
                let s_ptr = self.val_addr(fid, *src_addr);
                let dst_seg = self.val_seg(fid, *dst_addr);
                let src_seg = self.val_seg(fid, *src_addr);
                let _ = writeln!(
                    self.asm,
                    "    mov si, [0x{s_ptr:04X}]\n    mov di, [0x{d_ptr:04X}]\n    mov cx, 0x{:04X}",
                    *len
                );
                if let Some(ds_seg) = dst_seg {
                    let _ = writeln!(self.asm, "    mov ax, 0x{ds_seg:04X}\n    mov es, ax");
                } else {
                    let _ = writeln!(self.asm, "    mov ax, ds\n    mov es, ax");
                }
                if let Some(ss_seg) = src_seg {
                    let _ = writeln!(
                        self.asm,
                        "    push ds\n    mov ax, 0x{ss_seg:04X}\n    mov ds, ax\n    rep movsb\n    pop ds"
                    );
                } else {
                    let _ = writeln!(self.asm, "    rep movsb");
                }
                if dst_seg.is_some() {
                    let _ = writeln!(self.asm, "    mov ax, ds\n    mov es, ax");
                }
            }
            IrInst::MemSet { dst_addr, val, len } => {
                if *len == 0 {
                    return Ok(());
                }
                let d_ptr = self.val_addr(fid, *dst_addr);
                let seg = self
                    .val_seg(fid, *dst_addr)
                    .map_or("ds".to_string(), |s| format!("0x{s:04X}"));
                let v = self.val_addr(fid, *val);
                let _ = writeln!(
                    self.asm,
                    "    mov di, [0x{d_ptr:04X}]\n    mov ax, {seg}\n    mov es, ax\n    mov al, [0x{v:04X}]\n    mov cx, 0x{len:04X}\n    rep stosb"
                );
            }
            IrInst::MemFill {
                dst_addr,
                elem_size,
                count,
            } => {
                if *count > 1 && *elem_size > 0 {
                    let total = elem_size.wrapping_mul(*count - 1);
                    let d_ptr = self.val_addr(fid, *dst_addr);
                    let lp = self.fresh_lbl("mfill");
                    let _ = writeln!(
                        self.asm,
                        "    mov si, [0x{d_ptr:04X}]\n    mov di, si\n    add di, 0x{:04X}\n    mov cx, 0x{total:04X}\n{lp}:\n    mov al, [si]\n    mov [di], al\n    inc si\n    inc di\n    dec cx\n    jnz {lp}",
                        *elem_size
                    );
                }
            }
            IrInst::BinOp {
                dst,
                op,
                lhs,
                rhs,
                ty,
                ..
            } => {
                self.emit_binop(fid, *dst, *op, *lhs, *rhs, ty)?;
            }
            IrInst::UnOp {
                dst, op, val, ty, ..
            } => {
                let sz = type_size(self.program, ty);
                let s = self.val_addr(fid, *val);
                let d = self.val_addr(fid, *dst);
                match op {
                    IrUnOp::Not => {
                        if matches!(ty, IrType::Bool) {
                            let _ = writeln!(
                                self.asm,
                                "    mov al, [0x{s:04X}]\n    xor al, 0x01\n    mov [0x{d:04X}], al"
                            );
                        } else {
                            match sz {
                                1 => {
                                    let _ = writeln!(
                                        self.asm,
                                        "    mov al, [0x{s:04X}]\n    not al\n    mov [0x{d:04X}], al"
                                    );
                                }
                                2 => {
                                    let _ = writeln!(
                                        self.asm,
                                        "    mov ax, [0x{s:04X}]\n    not ax\n    mov [0x{d:04X}], ax"
                                    );
                                }
                                _ => {
                                    let _ = writeln!(
                                        self.asm,
                                        "    mov ax, [0x{s:04X}]\n    not ax\n    mov [0x{d:04X}], ax\n    mov ax, [0x{:04X}]\n    not ax\n    mov [0x{:04X}], ax",
                                        s.wrapping_add(2),
                                        d.wrapping_add(2)
                                    );
                                }
                            }
                        }
                    }
                    IrUnOp::Neg => match sz {
                        1 => {
                            let _ = writeln!(
                                self.asm,
                                "    mov al, [0x{s:04X}]\n    neg al\n    mov [0x{d:04X}], al"
                            );
                        }
                        2 => {
                            let _ = writeln!(
                                self.asm,
                                "    mov ax, [0x{s:04X}]\n    neg ax\n    mov [0x{d:04X}], ax"
                            );
                        }
                        _ => {
                            let _ = writeln!(
                                self.asm,
                                "    xor ax, ax\n    xor dx, dx\n    sub ax, [0x{s:04X}]\n    sbb dx, [0x{:04X}]\n    mov [0x{d:04X}], ax\n    mov [0x{:04X}], dx",
                                s.wrapping_add(2),
                                d.wrapping_add(2)
                            );
                        }
                    },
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
                let s = self.val_addr(fid, *val);
                let d = self.val_addr(fid, *dst);
                self.emit_load_dx_ax(s, from_sz, is_signed_ty(from_ty));
                self.emit_store_ax(d, to_sz);
            }
            IrInst::Call {
                dst, func, args, ..
            } => {
                let callee = &self.program.functions[*func as usize];
                for (i, &arg) in args.iter().enumerate() {
                    let p_sz = type_size(self.program, &callee.locals[i].ty);
                    let a_addr = self.val_addr(fid, arg);
                    let p_addr = self.slot_addr(*func, i as SlotId);
                    self.emit_copy_bytes(p_addr, a_addr, p_sz);
                }
                let target = fn_label(self.program, *func);
                let _ = writeln!(self.asm, "    call {target}");
                if let Some(d_vid) = dst {
                    let ret_sz = type_size(self.program, &callee.ret_ty);
                    let d_addr = self.val_addr(fid, *d_vid);
                    if ret_sz == 1 || ret_sz == 2 || ret_sz == 4 {
                        self.emit_store_ax(d_addr, ret_sz);
                    } else if ret_sz > 0 {
                        self.emit_copy_bytes(d_addr, self.layout.ret_buf_addr, ret_sz);
                    }
                }
            }
            IrInst::StateTag {
                dst,
                machine_addr,
                machine_id,
            } => {
                let p = self.val_addr(fid, *machine_addr);
                let d = self.val_addr(fid, *dst);
                let tag_offset = self.program.machines[*machine_id as usize].tag_offset;
                self.emit_load_tag_ptr(p, tag_offset);
                let _ = writeln!(self.asm, "    mov al, [bx]\n    mov [0x{d:04X}], al");
            }
            // Hooks and payload stores were expanded by `aun_ir::transition`.
            IrInst::StateTransition {
                machine_addr,
                machine_id,
                to_state,
                ..
            } => {
                let p = self.val_addr(fid, *machine_addr);
                let tag_offset = self.program.machines[*machine_id as usize].tag_offset;
                self.emit_load_tag_ptr(p, tag_offset);
                let _ = writeln!(self.asm, "    mov byte [bx], 0x{:02X}", *to_state);
            }
            IrInst::StateDispatch {
                dst,
                machine_id,
                method,
                machine_addr,
                args,
            } => {
                let m = &self.program.machines[*machine_id as usize];
                let p = self.val_addr(fid, *machine_addr);
                let done_lbl = self.fresh_lbl("sdisp_done");
                for st in &m.states {
                    if let Some(&callee_id) = st.methods.get(method) {
                        let next_lbl = self.fresh_lbl("sdisp_next");
                        self.emit_load_tag_ptr(p, m.tag_offset);
                        let _ = writeln!(self.asm, "    mov al, [bx]\n    cmp al, 0x{:02X}", st.id);
                        self.emit_jcc_near("je", &next_lbl);
                        let callee = &self.program.functions[callee_id as usize];
                        let self_dst = self.slot_addr(callee_id, 0);
                        self.emit_copy_bytes(self_dst, p, 2);
                        for (i, &arg) in args.iter().enumerate() {
                            let p_sz = type_size(self.program, &callee.locals[i + 1].ty);
                            let a_addr = self.val_addr(fid, arg);
                            let p_addr = self.slot_addr(callee_id, (i + 1) as SlotId);
                            self.emit_copy_bytes(p_addr, a_addr, p_sz);
                        }
                        let target = fn_label(self.program, callee_id);
                        let _ = writeln!(self.asm, "    call {target}");
                        if let Some(d_vid) = dst {
                            let ret_sz = type_size(self.program, &callee.ret_ty);
                            let d_addr = self.val_addr(fid, *d_vid);
                            if ret_sz == 1 || ret_sz == 2 || ret_sz == 4 {
                                self.emit_store_ax(d_addr, ret_sz);
                            } else if ret_sz > 0 {
                                self.emit_copy_bytes(d_addr, self.layout.ret_buf_addr, ret_sz);
                            }
                        }
                        let _ = writeln!(self.asm, "    jmp {done_lbl}\n{next_lbl}:");
                    }
                }
                let _ = writeln!(self.asm, "{done_lbl}:");
            }
            IrInst::PortIn { dst, port } => {
                let p_addr = self.val_addr(fid, *port);
                let p_sz = self.val_size(fid, *port);
                let d_addr = self.val_addr(fid, *dst);
                self.emit_load_ax(p_addr, p_sz, false);
                let _ = writeln!(
                    self.asm,
                    "    mov dx, ax\n    in al, dx\n    mov [0x{d_addr:04X}], al"
                );
            }
            IrInst::PortOut { port, val } => {
                let p_addr = self.val_addr(fid, *port);
                let p_sz = self.val_size(fid, *port);
                let v_addr = self.val_addr(fid, *val);
                self.emit_load_ax(p_addr, p_sz, false);
                let _ = writeln!(
                    self.asm,
                    "    mov dx, ax\n    mov al, [0x{v_addr:04X}]\n    out dx, al"
                );
            }
            IrInst::CriticalEnter => {
                let _ = writeln!(self.asm, "    cli");
            }
            IrInst::CriticalExit => {
                let _ = writeln!(self.asm, "    sti");
            }
            IrInst::InlineAsm(asm) => {
                let InlineAsmInst {
                    template,
                    inputs,
                    outputs,
                    dst,
                    ..
                } = asm.as_ref();
                if !inputs.is_empty() || !outputs.is_empty() || dst.is_some() {
                    return Err(
                        "aun-i8086: InlineAsm register inputs/outputs are not yet supported"
                            .to_string(),
                    );
                }
                for line in template.lines() {
                    let t = line.trim();
                    if !t.is_empty() {
                        let _ = writeln!(self.asm, "    {t}");
                    }
                }
            }
            IrInst::Assert { cond, .. } | IrInst::Check { cond, .. } => {
                let c = self.val_addr(fid, *cond);
                let ok = self.fresh_lbl("assert_ok");
                let _ = writeln!(self.asm, "    mov al, [0x{c:04X}]\n    cmp al, 0x00");
                self.emit_jcc_near("je", &ok);
                let _ = writeln!(self.asm, "    jmp __aun_halt\n{ok}:");
            }
            IrInst::Panic { .. } => {
                let _ = writeln!(self.asm, "    jmp __aun_halt");
            }
            other => {
                return Err(format!(
                    "aun-i8086: unsupported IR instruction `{other:?}` in `{}`",
                    self.program.functions[fid as usize].name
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
        lhs: ValueId,
        rhs: ValueId,
        ty: &IrType,
    ) -> Result<(), String> {
        let sz = type_size(self.program, ty);
        let l = self.val_addr(fid, lhs);
        let r = self.val_addr(fid, rhs);
        let d = self.val_addr(fid, dst);
        let signed = is_signed_ty(ty);

        match op {
            IrBinOp::Add | IrBinOp::Sub | IrBinOp::BitAnd | IrBinOp::BitOr | IrBinOp::BitXor => {
                let (mn_lo, mn_hi) = match op {
                    IrBinOp::Add => ("add", "adc"),
                    IrBinOp::Sub => ("sub", "sbb"),
                    IrBinOp::BitAnd => ("and", "and"),
                    IrBinOp::BitOr => ("or", "or"),
                    _ => ("xor", "xor"),
                };
                match sz {
                    1 => {
                        if let Some(&(rc, _)) = self.fn_consts.get(&rhs) {
                            let _ = writeln!(
                                self.asm,
                                "    mov al, [0x{l:04X}]\n    {mn_lo} al, 0x{:02X}\n    mov [0x{d:04X}], al",
                                rc as u8
                            );
                        } else {
                            let _ = writeln!(
                                self.asm,
                                "    mov al, [0x{l:04X}]\n    {mn_lo} al, [0x{r:04X}]\n    mov [0x{d:04X}], al"
                            );
                        }
                    }
                    2 => {
                        if let Some(&(rc, _)) = self.fn_consts.get(&rhs) {
                            let _ = writeln!(
                                self.asm,
                                "    mov ax, [0x{l:04X}]\n    {mn_lo} ax, 0x{:04X}\n    mov [0x{d:04X}], ax",
                                rc as u16
                            );
                        } else {
                            let _ = writeln!(
                                self.asm,
                                "    mov ax, [0x{l:04X}]\n    {mn_lo} ax, [0x{r:04X}]\n    mov [0x{d:04X}], ax"
                            );
                        }
                    }
                    _ => {
                        let _ = writeln!(
                            self.asm,
                            "    mov ax, [0x{l:04X}]\n    {mn_lo} ax, [0x{r:04X}]\n    mov [0x{d:04X}], ax\n    mov ax, [0x{:04X}]\n    {mn_hi} ax, [0x{:04X}]\n    mov [0x{:04X}], ax",
                            l.wrapping_add(2),
                            r.wrapping_add(2),
                            d.wrapping_add(2)
                        );
                    }
                }
            }
            IrBinOp::RotL => {
                let count = self.fn_consts.get(&rhs).map(|&(c, _)| c);
                self.emit_rotl(d, l, r, count, sz);
            }
            IrBinOp::Shl | IrBinOp::Shr => {
                let mn = if op == IrBinOp::Shl {
                    "shl"
                } else if signed {
                    "sar"
                } else {
                    "shr"
                };
                match sz {
                    1 => {
                        if let Some(&(rc, _)) = self.fn_consts.get(&rhs)
                            && (rc & 7) == 1
                        {
                            let _ = writeln!(
                                self.asm,
                                "    mov al, [0x{l:04X}]\n    {mn} al, 1\n    mov [0x{d:04X}], al"
                            );
                        } else {
                            let _ = writeln!(
                                self.asm,
                                "    mov al, [0x{l:04X}]\n    mov cl, [0x{r:04X}]\n    and cl, 0x07\n    {mn} al, cl\n    mov [0x{d:04X}], al"
                            );
                        }
                    }
                    2 => {
                        if let Some(&(rc, _)) = self.fn_consts.get(&rhs)
                            && (rc & 15) == 1
                        {
                            let _ = writeln!(
                                self.asm,
                                "    mov ax, [0x{l:04X}]\n    {mn} ax, 1\n    mov [0x{d:04X}], ax"
                            );
                        } else {
                            let _ = writeln!(
                                self.asm,
                                "    mov ax, [0x{l:04X}]\n    mov cl, [0x{r:04X}]\n    and cl, 0x0F\n    {mn} ax, cl\n    mov [0x{d:04X}], ax"
                            );
                        }
                    }
                    _ => {
                        // 32-bit shift loop by CL (masked to 0..31 for 8086).
                        let lp = self.fresh_lbl("sh32_lp");
                        let done = self.fresh_lbl("sh32_done");
                        let _ = writeln!(
                            self.asm,
                            "    mov ax, [0x{l:04X}]\n    mov dx, [0x{:04X}]\n    mov cl, [0x{r:04X}]\n    and cl, 0x1F\n    cmp cl, 0x00\n    je {done}\n{lp}:",
                            l.wrapping_add(2)
                        );
                        if op == IrBinOp::Shl {
                            // 32-bit left shift: shl ax,1; adc dx,dx (carry from bit 15 of ax enters bit 0 of dx!)
                            let _ = writeln!(self.asm, "    shl ax, 1\n    adc dx, dx");
                        } else {
                            // 32-bit right shift: sar/shr dx, 1; if CF set, set bit 15 of ax after shr ax, 1.
                            let no_c = self.fresh_lbl("sh32_nc");
                            let _ = writeln!(
                                self.asm,
                                "    {mn} dx, 1\n    jnc {no_c}\n    shr ax, 1\n    or ax, 0x8000\n    jmp {no_c}_end\n{no_c}:\n    shr ax, 1\n{no_c}_end:"
                            );
                        }
                        let _ = writeln!(
                            self.asm,
                            "    dec cl\n    jnz {lp}\n{done}:\n    mov [0x{d:04X}], ax\n    mov [0x{:04X}], dx",
                            d.wrapping_add(2)
                        );
                    }
                }
            }
            IrBinOp::Mul => {
                let mn = if signed { "imul" } else { "mul" };
                match sz {
                    1 => {
                        let _ = writeln!(
                            self.asm,
                            "    mov al, [0x{l:04X}]\n    mov bl, [0x{r:04X}]\n    {mn} bl\n    mov [0x{d:04X}], al"
                        );
                    }
                    2 => {
                        let _ = writeln!(
                            self.asm,
                            "    mov ax, [0x{l:04X}]\n    mov bx, [0x{r:04X}]\n    {mn} bx\n    mov [0x{d:04X}], ax"
                        );
                    }
                    _ => {
                        // 32x32 -> 32-bit multiply: (lo1*lo2) + ((lo1*hi2 + hi1*lo2) << 16).
                        let _ = writeln!(
                            self.asm,
                            "    mov ax, [0x{l:04X}]\n    mov bx, [0x{r:04X}]\n    mul bx\n    mov cx, dx\n    mov [0x{d:04X}], ax\n    mov ax, [0x{l:04X}]\n    mov bx, [0x{:04X}]\n    mul bx\n    add cx, ax\n    mov ax, [0x{:04X}]\n    mov bx, [0x{r:04X}]\n    mul bx\n    add cx, ax\n    mov [0x{:04X}], cx",
                            r.wrapping_add(2),
                            l.wrapping_add(2),
                            d.wrapping_add(2)
                        );
                    }
                }
            }
            IrBinOp::Div | IrBinOp::Rem => {
                let is_rem = op == IrBinOp::Rem;
                match sz {
                    1 => {
                        let _ = writeln!(self.asm, "    mov al, [0x{l:04X}]");
                        if signed {
                            let _ =
                                writeln!(self.asm, "    cbw\n    mov bl, [0x{r:04X}]\n    idiv bl");
                        } else {
                            let _ = writeln!(
                                self.asm,
                                "    xor ah, ah\n    mov bl, [0x{r:04X}]\n    div bl"
                            );
                        }
                        if is_rem {
                            let _ = writeln!(self.asm, "    mov [0x{d:04X}], ah");
                        } else {
                            let _ = writeln!(self.asm, "    mov [0x{d:04X}], al");
                        }
                    }
                    2 => {
                        let _ = writeln!(self.asm, "    mov ax, [0x{l:04X}]");
                        if signed {
                            let _ =
                                writeln!(self.asm, "    cwd\n    mov bx, [0x{r:04X}]\n    idiv bx");
                        } else {
                            let _ = writeln!(
                                self.asm,
                                "    xor dx, dx\n    mov bx, [0x{r:04X}]\n    div bx"
                            );
                        }
                        if is_rem {
                            let _ = writeln!(self.asm, "    mov [0x{d:04X}], dx");
                        } else {
                            let _ = writeln!(self.asm, "    mov [0x{d:04X}], ax");
                        }
                    }
                    _ => {
                        return Err(
                            "aun-i8086: 32-bit hardware division/remainder is not yet implemented; use u16/i16 or shifts"
                                .to_string(),
                        );
                    }
                }
            }
            IrBinOp::Eq | IrBinOp::Ne | IrBinOp::Lt | IrBinOp::Le | IrBinOp::Gt | IrBinOp::Ge => {
                let op_sz = self.val_size(fid, lhs);
                let l_signed = signed;
                let true_lbl = self.fresh_lbl("cmp_t");
                let done_lbl = self.fresh_lbl("cmp_d");
                let jcc = match (op, l_signed) {
                    (IrBinOp::Eq, _) => "je",
                    (IrBinOp::Ne, _) => "jne",
                    (IrBinOp::Lt, true) => "jl",
                    (IrBinOp::Lt, false) => "jb",
                    (IrBinOp::Le, true) => "jle",
                    (IrBinOp::Le, false) => "jbe",
                    (IrBinOp::Gt, true) => "jg",
                    (IrBinOp::Gt, false) => "ja",
                    (IrBinOp::Ge, true) => "jge",
                    (IrBinOp::Ge, false) => "jae",
                    _ => unreachable!(),
                };
                match op_sz {
                    1 => {
                        let _ = writeln!(
                            self.asm,
                            "    mov al, [0x{l:04X}]\n    cmp al, [0x{r:04X}]\n    {jcc} {true_lbl}\n    mov byte [0x{d:04X}], 0x00\n    jmp {done_lbl}\n{true_lbl}:\n    mov byte [0x{d:04X}], 0x01\n{done_lbl}:"
                        );
                    }
                    2 => {
                        let _ = writeln!(
                            self.asm,
                            "    mov ax, [0x{l:04X}]\n    cmp ax, [0x{r:04X}]\n    {jcc} {true_lbl}\n    mov byte [0x{d:04X}], 0x00\n    jmp {done_lbl}\n{true_lbl}:\n    mov byte [0x{d:04X}], 0x01\n{done_lbl}:"
                        );
                    }
                    _ => {
                        // 32-bit comparison: compare high word first; if equal, compare low word unsigned.
                        let lo_cmp = self.fresh_lbl("cmp32_lo");
                        let false_lbl = self.fresh_lbl("cmp32_f");
                        let hi_jcc = match (op, l_signed) {
                            (IrBinOp::Eq, _) => "jne", // if hi !=, jump false
                            (IrBinOp::Ne, _) => "jne", // if hi !=, jump true
                            (IrBinOp::Lt | IrBinOp::Le, true) => "jl",
                            (IrBinOp::Lt | IrBinOp::Le, false) => "jb",
                            (IrBinOp::Gt | IrBinOp::Ge, true) => "jg",
                            (IrBinOp::Gt | IrBinOp::Ge, false) => "ja",
                            _ => unreachable!(),
                        };
                        let lo_jcc = match op {
                            IrBinOp::Eq => "je",
                            IrBinOp::Ne => "jne",
                            IrBinOp::Lt => "jb",
                            IrBinOp::Le => "jbe",
                            IrBinOp::Gt => "ja",
                            IrBinOp::Ge => "jae",
                            _ => unreachable!(),
                        };
                        let _ = writeln!(
                            self.asm,
                            "    mov ax, [0x{:04X}]\n    cmp ax, [0x{:04X}]",
                            l.wrapping_add(2),
                            r.wrapping_add(2)
                        );
                        match op {
                            IrBinOp::Eq => {
                                let _ = writeln!(self.asm, "    jne {false_lbl}");
                            }
                            IrBinOp::Ne => {
                                let _ = writeln!(self.asm, "    jne {true_lbl}");
                            }
                            _ => {
                                let _ = writeln!(
                                    self.asm,
                                    "    {hi_jcc} {true_lbl}\n    je {lo_cmp}\n    jmp {false_lbl}"
                                );
                            }
                        }
                        let _ = writeln!(
                            self.asm,
                            "{lo_cmp}:\n    mov ax, [0x{l:04X}]\n    cmp ax, [0x{r:04X}]\n    {lo_jcc} {true_lbl}\n{false_lbl}:\n    mov byte [0x{d:04X}], 0x00\n    jmp {done_lbl}\n{true_lbl}:\n    mov byte [0x{d:04X}], 0x01\n{done_lbl}:"
                        );
                    }
                }
            }
            other => {
                return Err(format!("aun-i8086: unsupported binary op `{other:?}`"));
            }
        }
        Ok(())
    }
}

fn prepare_i8086_mir(program: &IrProgram, opts: &CompileOptions) -> aun_ir::pipeline::PreparedIr {
    let prep = aun_ir::pipeline::PrepareOptions::from_checks(
        opts.release,
        opts.check_overflow,
        opts.check_bounds,
        opts.check_transitions,
        opts.check_bank,
        opts.check_asserts,
        opts.check_range,
    );
    aun_ir::pipeline::prepare(program, TargetArch::I8086, &prep)
}

pub fn compile(program: &IrProgram, opts: CompileOptions) -> Result<I8086Output, String> {
    let prog = prepare_i8086_mir(program, &opts);
    let layout = compute_layout(&prog, opts.code_origin)?;

    let mut cg = Codegen::new(&prog, &layout, &opts);
    cg.emit_startup();
    let fids: Vec<u32> = (0..prog.functions.len() as u32).collect();
    {
        let _t_cg =
            aun_ir::timings::phase_detail("i8086::codegen", || format!("{} fns", fids.len()));
        let prog_ref = prog.as_program();
        let parts: Vec<Result<String, String>> =
            aun_ir::parallel::par_map_indexed(&fids, |_, &fid| {
                let mut local = Codegen::new_raw(prog_ref, &layout, Some(fid));
                local.emit_function(fid)?;
                Ok(local.asm)
            });
        for part in parts {
            cg.asm.push_str(&part?);
        }
    }
    cg.emit_rodata();

    let asm_out = assemble_i8086(
        &cg.asm,
        layout.code_origin,
        layout.code_end,
        opts.emit_dos_com,
    )?;
    let ram_bytes = layout.ram_used_end.saturating_sub(layout.ram_start);

    Ok(I8086Output {
        variant: layout.variant,
        resident_bin: asm_out.bin,
        elf_bytes: asm_out.elf_bytes,
        dos_com: asm_out.dos_com,
        asm_listing: cg.asm,
        symbols: asm_out.symbols,
        ram_bytes,
        max_stack_bytes: layout.max_stack_bytes,
    })
}
