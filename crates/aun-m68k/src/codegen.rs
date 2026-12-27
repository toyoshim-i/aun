//! Motorola 68000 (`m68k`) code generator lowering `aun-ir` to big-endian 68000 assembly
//! and linking via `aun-m68k::asm` + `aun-link`.

use crate::asm::assemble_m68k;
use crate::layout::{GlobalLoc, LayoutM68k, compute_layout, type_size};
use crate::{CompileOptions, M68kOutput};
use aun_ir::*;
use std::fmt::Write;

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

fn is_signed_ty(ty: &IrType) -> bool {
    matches!(
        ty,
        IrType::Int(i) | IrType::Fixed { base: i, .. } if i.is_signed()
    )
}

fn sz_suf(sz: u16) -> &'static str {
    match sz {
        1 => "b",
        2 => "w",
        _ => "l",
    }
}

type PhiCopyMap = std::collections::HashMap<(BlockId, BlockId), Vec<(u32, u32, u16)>>;

struct Codegen<'a> {
    program: &'a IrProgram,
    layout: &'a LayoutM68k,
    asm: String,
    lbl_counter: u32,
    lbl_scope: Option<u32>,
    fn_consts: std::collections::HashMap<ValueId, (u64, u16)>,
    cur_slot_regs: std::collections::HashMap<SlotId, &'static str>,
    cur_saved_regs: Vec<&'static str>,
}

impl<'a> Codegen<'a> {
    fn new(
        program: &'a aun_ir::pipeline::PreparedIr,
        layout: &'a LayoutM68k,
        _opts: &'a CompileOptions,
    ) -> Self {
        Self::new_raw(program.as_program(), layout, None)
    }

    fn new_raw(program: &'a IrProgram, layout: &'a LayoutM68k, lbl_scope: Option<u32>) -> Self {
        Self {
            program,
            layout,
            asm: String::new(),
            lbl_counter: 0,
            lbl_scope,
            fn_consts: std::collections::HashMap::new(),
            cur_slot_regs: std::collections::HashMap::new(),
            cur_saved_regs: Vec::new(),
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

    fn val_addr(&self, fid: u32, v: ValueId) -> u32 {
        self.layout.val_addrs[&(fid, v)]
    }

    fn val_size(&self, fid: u32, v: ValueId) -> u16 {
        self.layout.val_sizes.get(&(fid, v)).copied().unwrap_or(1)
    }

    fn slot_addr(&self, fid: u32, slot: SlotId) -> u32 {
        self.layout.slot_addrs[fid as usize][slot as usize]
    }

    fn emit_copy_bytes(&mut self, dst: u32, src: u32, n: u16) {
        if dst == src || n == 0 {
            return;
        }
        if (n == 1 || n == 2 || n == 4) && (n == 1 || (dst & 1 == 0 && src & 1 == 0)) {
            let s = sz_suf(n);
            let _ = writeln!(self.asm, "    move.{s} ${src:08X}.L, ${dst:08X}.L");
            return;
        }
        for i in 0..n as u32 {
            let _ = writeln!(
                self.asm,
                "    move.b ${:08X}.L, ${:08X}.L",
                src + i,
                dst + i
            );
        }
    }

    fn emit_load_reg(&mut self, reg: &str, addr: u32, sz: u16, signed: bool) {
        match sz {
            1 => {
                if signed {
                    let _ = writeln!(
                        self.asm,
                        "    move.b ${addr:08X}.L, {reg}\n    ext.w {reg}\n    ext.l {reg}"
                    );
                } else {
                    let _ = writeln!(self.asm, "    clr.l {reg}\n    move.b ${addr:08X}.L, {reg}");
                }
            }
            2 => {
                if signed {
                    let _ = writeln!(self.asm, "    move.w ${addr:08X}.L, {reg}\n    ext.l {reg}");
                } else {
                    let _ = writeln!(self.asm, "    clr.l {reg}\n    move.w ${addr:08X}.L, {reg}");
                }
            }
            _ => {
                let _ = writeln!(self.asm, "    move.l ${addr:08X}.L, {reg}");
            }
        }
    }

    fn emit_store_reg(&mut self, reg: &str, addr: u32, sz: u16) {
        let s = sz_suf(sz);
        let _ = writeln!(self.asm, "    move.{s} {reg}, ${addr:08X}.L");
    }

    fn emit_load_ptr(&mut self, reg: &str, fid: u32, v: ValueId) {
        let p = self.val_addr(fid, v);
        if self.val_size(fid, v) == 2 {
            let hi = self.layout.ram_start & 0xFFFF_0000;
            let _ = writeln!(
                self.asm,
                "    move.l #${hi:08X}, d0\n    move.w ${p:08X}.L, d0"
            );
            if reg != "d0" {
                let _ = writeln!(self.asm, "    movea.l d0, {reg}");
            }
        } else if reg.starts_with('a') {
            let _ = writeln!(self.asm, "    movea.l ${p:08X}.L, {reg}");
        } else {
            let _ = writeln!(self.asm, "    move.l ${p:08X}.L, {reg}");
        }
    }

    fn emit_program(&mut self) -> Result<(), String> {
        let _ = writeln!(self.asm, "; Generated by Aun Motorola 68000 (m68k) backend");

        // 68000 vector table at $000000..=$0000FF (64 longwords).
        let _ = writeln!(self.asm, "    .org $000000");
        let _ = writeln!(self.asm, "    .long ${:08X}", self.layout.stack_top);
        let _ = writeln!(self.asm, "    .long __aun_start");
        for _ in 2..25 {
            let _ = writeln!(self.asm, "    .long __aun_exc_default");
        }
        for lvl in 1..=7 {
            let _ = writeln!(self.asm, "    .long __aun_irq{lvl}");
        }
        for _ in 32..64 {
            let _ = writeln!(self.asm, "    .long __aun_exc_default");
        }

        // Start code at >= $000200 so $000000..$0001FF holds vectors (+ optional SEGA header).
        let start_org = self.layout.code_origin.max(0x0000_0200);
        let _ = writeln!(self.asm, "    .org ${start_org:06X}");
        let _ = writeln!(self.asm, "__aun_start:");
        let _ = writeln!(self.asm, "    ori.w #$0700, sr");
        let _ = writeln!(self.asm, "    movea.l #${:08X}, sp", self.layout.stack_top);

        // Zero user Work RAM (ram_start..ram_used_end).
        if self.layout.ram_used_end > self.layout.ram_start {
            let ram_len = self.layout.ram_used_end - self.layout.ram_start;
            let lbl = self.fresh_lbl("ramclr");
            let _ = writeln!(self.asm, "    lea ${:08X}.L, a0", self.layout.ram_start);
            let _ = writeln!(self.asm, "    move.l #${ram_len:08X}, d0");
            let _ = writeln!(self.asm, "{lbl}:");
            let _ = writeln!(self.asm, "    clr.b (a0)+");
            let _ = writeln!(self.asm, "    subq.l #1, d0");
            let _ = writeln!(self.asm, "    bne.w {lbl}");
        }

        // Copy non-zero static initializers from ROM.
        for (idx, init) in self.layout.ram_inits.iter().enumerate() {
            let lbl = format!("__aun_init_{idx}");
            let copy_lbl = self.fresh_lbl("initcp");
            let len = init.bytes.len() as u32;
            let _ = writeln!(self.asm, "    lea {lbl}, a0");
            let _ = writeln!(self.asm, "    lea ${:08X}.L, a1", init.addr);
            let _ = writeln!(self.asm, "    move.l #${len:08X}, d0");
            let _ = writeln!(self.asm, "{copy_lbl}:");
            let _ = writeln!(self.asm, "    move.b (a0)+, (a1)+");
            let _ = writeln!(self.asm, "    subq.l #1, d0");
            let _ = writeln!(self.asm, "    bne.w {copy_lbl}");
        }

        if self.program.functions.iter().any(|f| f.name == "main") {
            let _ = writeln!(self.asm, "    jsr main");
        }
        let _ = writeln!(self.asm, "__aun_halt:");
        let _ = writeln!(self.asm, "    bra.w __aun_halt");

        // Emit all functions in parallel, preserving canonical function order.
        let fids: Vec<u32> = (0..self.program.functions.len())
            .filter(|&fid| !self.program.functions[fid].blocks.is_empty())
            .map(|fid| fid as u32)
            .collect();
        let _t_cg =
            aun_ir::timings::phase_detail("m68k::codegen", || format!("{} fns", fids.len()));
        let program = self.program;
        let layout = self.layout;
        let parts: Vec<Result<String, String>> =
            aun_ir::parallel::par_map_indexed(&fids, |_, &fid| {
                let mut local = Codegen::new_raw(program, layout, Some(fid));
                local.emit_function(fid)?;
                Ok(local.asm)
            });
        for part in parts {
            self.asm.push_str(&part?);
        }

        // Default exception + Level 1..7 autovector IRQ wrappers.
        let _ = writeln!(self.asm, "__aun_exc_default:\n    rte");
        for lvl in 1..=7 {
            let label = format!("__aun_irq{lvl}");
            let _ = writeln!(self.asm, "{label}:");
            if let Some(fid) = self.layout.irq_levels[lvl - 1] {
                let target = fn_label(self.program, fid as u32);
                let _ = writeln!(self.asm, "    movem.l d0-d7/a0-a6, -(sp)");
                let _ = writeln!(self.asm, "    jsr {target}");
                let _ = writeln!(self.asm, "    movem.l (sp)+, d0-d7/a0-a6");
            }
            let _ = writeln!(self.asm, "    rte");
        }

        // Emit ROM constant tables (even-aligned, big-endian).
        for (idx, g) in self.program.globals.iter().enumerate() {
            if matches!(self.layout.global_locs.get(&idx), Some(GlobalLoc::Rom(_))) {
                let _ = writeln!(self.asm, "    .align 2");
                let _ = writeln!(self.asm, "__aun_rom_g{idx}:");
                let bytes = self
                    .layout
                    .rom_inits
                    .get(&idx)
                    .map(Vec::as_slice)
                    .unwrap_or(&g.init);
                self.emit_byte_table(bytes);
            }
        }
        for (idx, init) in self.layout.ram_inits.iter().enumerate() {
            let _ = writeln!(self.asm, "    .align 2");
            let _ = writeln!(self.asm, "__aun_init_{idx}:");
            self.emit_byte_table(&init.bytes);
        }

        Ok(())
    }

    fn emit_byte_table(&mut self, bytes: &[u8]) {
        if bytes.is_empty() {
            let _ = writeln!(self.asm, "    .byte $00");
            return;
        }
        for chunk in bytes.chunks(16) {
            let _ = write!(self.asm, "    .byte ");
            for (i, b) in chunk.iter().enumerate() {
                if i > 0 {
                    let _ = write!(self.asm, ", ");
                }
                let _ = write!(self.asm, "${b:02X}");
            }
            let _ = writeln!(self.asm);
        }
    }

    fn emit_function(&mut self, fid: u32) -> Result<(), String> {
        let f = &self.program.functions[fid as usize];
        let lbl = fn_label(self.program, fid);
        let _ = writeln!(self.asm, "    .align 2");
        let _ = writeln!(self.asm, "{lbl}:");

        // Allocate cross-block scalar local slots into callee-saved M68k data registers.
        let mut has_mul32 = false;
        let mut has_div32 = false;
        let mut has_dispatch = false;
        for bb in &f.blocks {
            for inst in &bb.insts {
                match inst {
                    IrInst::BinOp { op, ty, .. } if type_size(self.program, ty) == 4 => match op {
                        IrBinOp::Mul | IrBinOp::MulFixedTrunc => has_mul32 = true,
                        IrBinOp::Div | IrBinOp::Rem => has_div32 = true,
                        _ => {}
                    },
                    IrInst::StateDispatch { .. } => has_dispatch = true,
                    _ => {}
                }
            }
        }
        let mut pool: Vec<&'static str> = vec!["d6"];
        if !has_div32 {
            pool.push("d5");
        }
        if !has_mul32 && !has_div32 {
            pool.push("d4");
            pool.push("d3");
        }
        if !has_dispatch {
            pool.push("d7");
        }
        let alloc = aun_ir::regalloc::allocate_cross_block_regs(
            self.program,
            f,
            &std::collections::HashMap::new(),
            4,
            pool.len() as u8,
        );
        self.cur_slot_regs.clear();
        self.cur_saved_regs.clear();
        let mut used_idx: Vec<u8> = alloc.slot_regs.values().copied().collect();
        used_idx.sort_unstable();
        used_idx.dedup();
        for idx in used_idx {
            let r = pool[idx as usize];
            self.cur_saved_regs.push(r);
            let _ = writeln!(self.asm, "    move.l {r}, -(sp)");
        }
        for (&sid, &idx) in &alloc.slot_regs {
            self.cur_slot_regs.insert(sid, pool[idx as usize]);
        }
        for i in 0..f.param_count {
            let sid = i as SlotId;
            if let Some(&r) = self.cur_slot_regs.get(&sid) {
                let sz = type_size(self.program, &f.locals[i].ty);
                let addr = self.slot_addr(fid, sid);
                self.emit_load_reg(r, addr, sz, false);
            }
        }

        let mut phi_copies: PhiCopyMap = std::collections::HashMap::new();
        for bb in &f.blocks {
            for inst in &bb.insts {
                if let IrInst::Phi { dst, ty, incoming } = inst {
                    let d_addr = self.val_addr(fid, *dst);
                    let sz = type_size(self.program, ty);
                    for &(pred, val) in incoming {
                        let s_addr = self.val_addr(fid, val);
                        phi_copies
                            .entry((pred, bb.id))
                            .or_default()
                            .push((d_addr, s_addr, sz));
                    }
                }
            }
        }

        self.fn_consts = aun_ir::regalloc::collect_fn_consts(
            self.program,
            f,
            4,
            &std::collections::HashSet::new(),
        );
        let mut total_uses: std::collections::HashMap<ValueId, usize> =
            std::collections::HashMap::new();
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

        let emit_order = aun_ir::cfg::compute_bb_emit_order(f);
        for (pos, &bi) in emit_order.iter().enumerate() {
            let bb = &f.blocks[bi];
            let next_bb = emit_order.get(pos + 1).map(|&nbi| f.blocks[nbi].id);
            let fused_cmp = aun_ir::regalloc::detect_fused_cmp_branch(bb, &total_uses);
            let emit_end = if fused_cmp.is_some() {
                bb.insts.len() - 1
            } else {
                bb.insts.len()
            };
            let _ = writeln!(self.asm, "{lbl}_bb{}:", bb.id);
            for inst in &bb.insts[..emit_end] {
                self.emit_inst(fid, inst)?;
            }
            self.emit_term(fid, &lbl, bb.id, next_bb, &bb.term, &phi_copies, fused_cmp);
        }
        Ok(())
    }

    fn emit_phi_moves(&mut self, from: BlockId, to: BlockId, phi_copies: &PhiCopyMap) {
        if let Some(moves) = phi_copies.get(&(from, to)) {
            for &(d, s, sz) in moves {
                self.emit_copy_bytes(d, s, sz);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_term(
        &mut self,
        fid: u32,
        fn_lbl: &str,
        bb_id: BlockId,
        next_bb: Option<BlockId>,
        term: &Terminator,
        phi_copies: &PhiCopyMap,
        fused_cmp: Option<(IrBinOp, &IrType, ValueId, ValueId)>,
    ) {
        match term {
            Terminator::Goto(target) => {
                self.emit_phi_moves(bb_id, *target, phi_copies);
                if next_bb != Some(*target) {
                    let _ = writeln!(self.asm, "    bra.w {fn_lbl}_bb{target}");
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
                let (br_true, br_false) = if let Some((op, ty, lhs, rhs)) = fused_cmp {
                    let signed = is_signed_ty(ty);
                    let l_sz = self.val_size(fid, lhs);
                    let csf = sz_suf(l_sz);
                    let l = self.val_addr(fid, lhs);
                    let _ = writeln!(self.asm, "    move.{csf} ${l:08X}.L, d0");
                    if let Some(&(rc, _)) = self.fn_consts.get(&rhs) {
                        let _ = writeln!(self.asm, "    cmpi.{csf} #${:08X}, d0", rc as u32);
                    } else {
                        let r = self.val_addr(fid, rhs);
                        let _ = writeln!(self.asm, "    cmp.{csf} ${r:08X}.L, d0");
                    }
                    match (op, signed) {
                        (IrBinOp::Eq, _) => ("beq.w", "bne.w"),
                        (IrBinOp::Ne, _) => ("bne.w", "beq.w"),
                        (IrBinOp::Lt, false) => ("bcs.w", "bcc.w"),
                        (IrBinOp::Le, false) => ("bls.w", "bhi.w"),
                        (IrBinOp::Gt, false) => ("bhi.w", "bls.w"),
                        (IrBinOp::Ge, false) => ("bcc.w", "bcs.w"),
                        (IrBinOp::Lt, true) => ("blt.w", "bge.w"),
                        (IrBinOp::Le, true) => ("ble.w", "bgt.w"),
                        (IrBinOp::Gt, true) => ("bgt.w", "ble.w"),
                        (IrBinOp::Ge, true) => ("bge.w", "blt.w"),
                        _ => unreachable!(),
                    }
                } else {
                    let c = self.val_addr(fid, *cond);
                    let _ = writeln!(self.asm, "    tst.b ${c:08X}.L");
                    ("bne.w", "beq.w")
                };
                if !has_then_phi && !has_else_phi {
                    if next_bb == Some(*then_bb) {
                        let _ = writeln!(self.asm, "    {br_false} {fn_lbl}_bb{else_bb}");
                    } else if next_bb == Some(*else_bb) {
                        let _ = writeln!(self.asm, "    {br_true} {fn_lbl}_bb{then_bb}");
                    } else {
                        let _ = writeln!(self.asm, "    {br_false} {fn_lbl}_bb{else_bb}");
                        let _ = writeln!(self.asm, "    bra.w {fn_lbl}_bb{then_bb}");
                    }
                } else {
                    let else_lbl = self.fresh_lbl("br");
                    let _ = writeln!(self.asm, "    {br_false} {else_lbl}");
                    self.emit_phi_moves(bb_id, *then_bb, phi_copies);
                    let _ = writeln!(self.asm, "    bra.w {fn_lbl}_bb{then_bb}");
                    let _ = writeln!(self.asm, "{else_lbl}:");
                    self.emit_phi_moves(bb_id, *else_bb, phi_copies);
                    if next_bb != Some(*else_bb) {
                        let _ = writeln!(self.asm, "    bra.w {fn_lbl}_bb{else_bb}");
                    }
                }
            }
            Terminator::Return(val_opt) => {
                if let Some(v) = val_opt {
                    let ret_ty = &self.program.functions[fid as usize].ret_ty;
                    let ret_sz = type_size(self.program, ret_ty);
                    let src = self.val_addr(fid, *v);
                    if ret_sz == 1 || ret_sz == 2 || ret_sz == 4 {
                        self.emit_load_reg("d0", src, ret_sz, false);
                    } else if ret_sz > 0 {
                        self.emit_copy_bytes(self.layout.ret_buf_addr, src, ret_sz);
                    }
                }
                for &r in self.cur_saved_regs.iter().rev() {
                    let _ = writeln!(self.asm, "    move.l (sp)+, {r}");
                }
                let _ = writeln!(self.asm, "    rts");
            }
            Terminator::Unreachable => {
                for &r in self.cur_saved_regs.iter().rev() {
                    let _ = writeln!(self.asm, "    move.l (sp)+, {r}");
                }
                let _ = writeln!(self.asm, "    rts");
            }
        }
    }

    fn emit_inst(&mut self, fid: u32, inst: &IrInst) -> Result<(), String> {
        match inst {
            IrInst::Phi { .. } => {}
            IrInst::ConstInt { dst, ty, val } => {
                let sz = type_size(self.program, ty);
                let d = self.val_addr(fid, *dst);
                let s = sz_suf(sz);
                let masked = (*val as u32)
                    & match sz {
                        1 => 0xFF,
                        2 => 0xFFFF,
                        _ => 0xFFFF_FFFF,
                    };
                let _ = writeln!(self.asm, "    move.{s} #${masked:08X}, ${d:08X}.L");
            }
            IrInst::ConstBool { dst, val } => {
                let d = self.val_addr(fid, *dst);
                let v = u8::from(*val);
                let _ = writeln!(self.asm, "    move.b #${v:02X}, ${d:08X}.L");
            }
            IrInst::FixedInt {
                dst,
                val,
                base,
                frac_bits,
            } => {
                let sz = base.byte_size();
                let s = sz_suf(sz);
                let d = self.val_addr(fid, *dst);
                let v = self.val_addr(fid, *val);
                let v_sz = self.val_size(fid, *val);
                self.emit_load_reg("d0", v, v_sz, base.is_signed());
                if *frac_bits > 0 {
                    if *frac_bits <= 8 {
                        let _ = writeln!(self.asm, "    lsl.{s} #{frac_bits}, d0");
                    } else {
                        let _ = writeln!(self.asm, "    move.l #${:08X}, d1", *frac_bits as u32);
                        let _ = writeln!(self.asm, "    lsl.{s} d1, d0");
                    }
                }
                let _ = writeln!(self.asm, "    move.{s} d0, ${d:08X}.L");
            }
            IrInst::LoadLocal { dst, slot, ty } => {
                let sz = type_size(self.program, ty);
                let d = self.val_addr(fid, *dst);
                if let Some(&r) = self.cur_slot_regs.get(slot) {
                    self.emit_store_reg(r, d, sz);
                } else {
                    let s = self.slot_addr(fid, *slot);
                    self.emit_copy_bytes(d, s, sz);
                }
            }
            IrInst::StoreLocal { slot, val, ty } => {
                let sz = type_size(self.program, ty);
                let s = self.val_addr(fid, *val);
                if let Some(&r) = self.cur_slot_regs.get(slot) {
                    self.emit_load_reg(r, s, sz, false);
                } else {
                    let d = self.slot_addr(fid, *slot);
                    self.emit_copy_bytes(d, s, sz);
                }
            }
            IrInst::AddrLocal { dst, slot } => {
                let a = self.slot_addr(fid, *slot);
                let d = self.val_addr(fid, *dst);
                let _ = writeln!(self.asm, "    move.l #${a:08X}, ${d:08X}.L");
            }
            IrInst::AddrGlobal { dst, global } => {
                let d = self.val_addr(fid, *dst);
                match self.layout.global_locs[&(*global as usize)] {
                    GlobalLoc::Ram(a) => {
                        let _ = writeln!(self.asm, "    move.l #${a:08X}, ${d:08X}.L");
                    }
                    GlobalLoc::Rom(gid) => {
                        let _ = writeln!(
                            self.asm,
                            "    lea __aun_rom_g{gid}, a0\n    move.l a0, ${d:08X}.L"
                        );
                    }
                }
            }
            IrInst::FieldAddr {
                dst,
                base,
                byte_offset,
            } => {
                let d = self.val_addr(fid, *dst);
                self.emit_load_ptr("d0", fid, *base);
                if *byte_offset != 0 {
                    let _ = writeln!(self.asm, "    addi.l #${:08X}, d0", *byte_offset as u32);
                }
                let _ = writeln!(self.asm, "    move.l d0, ${d:08X}.L");
            }
            IrInst::IndexAddr {
                dst,
                base,
                index,
                elem_size,
                ..
            } => {
                let idx_a = self.val_addr(fid, *index);
                let idx_sz = self.val_size(fid, *index);
                let d = self.val_addr(fid, *dst);
                self.emit_load_ptr("a0", fid, *base);
                self.emit_load_reg("d0", idx_a, idx_sz, false);
                if *elem_size > 1 {
                    let _ = writeln!(self.asm, "    mulu.w #${elem_size:04X}, d0");
                }
                let _ = writeln!(self.asm, "    adda.l d0, a0\n    move.l a0, ${d:08X}.L");
            }
            IrInst::MakeSlice { dst, ptr, len, .. } => {
                let d = self.val_addr(fid, *dst);
                let p = self.val_addr(fid, *ptr);
                let l = self.val_addr(fid, *len);
                let _ = writeln!(self.asm, "    move.l ${p:08X}.L, ${d:08X}.L");
                let _ = writeln!(self.asm, "    move.w ${l:08X}.L, ${:08X}.L", d + 4);
            }
            IrInst::SlicePtr { dst, slice, .. } => {
                let d = self.val_addr(fid, *dst);
                let s = self.val_addr(fid, *slice);
                let _ = writeln!(self.asm, "    move.l ${s:08X}.L, ${d:08X}.L");
            }
            IrInst::SliceLen { dst, slice, .. } => {
                let d = self.val_addr(fid, *dst);
                let s = self.val_addr(fid, *slice);
                let _ = writeln!(self.asm, "    move.w ${:08X}.L, ${d:08X}.L", s + 4);
            }
            IrInst::LoadPtr {
                dst,
                addr,
                ty,
                volatile,
                ..
            } => {
                let sz = type_size(self.program, ty);
                let d = self.val_addr(fid, *dst);
                self.emit_load_ptr("a0", fid, *addr);
                if sz == 1 || (*volatile && (sz == 2 || sz == 4)) {
                    let s = sz_suf(sz);
                    let _ = writeln!(self.asm, "    move.{s} (a0), ${d:08X}.L");
                } else {
                    // Use byte-by-byte copy for non-volatile multi-byte loads so odd-aligned
                    // packed struct / machine fields never trigger a 68000 Address Error trap.
                    let _ = writeln!(self.asm, "    lea ${d:08X}.L, a1");
                    for _ in 0..sz {
                        let _ = writeln!(self.asm, "    move.b (a0)+, (a1)+");
                    }
                }
            }
            IrInst::StorePtr {
                addr,
                val,
                ty,
                volatile,
                ..
            } => {
                let sz = type_size(self.program, ty);
                let v = self.val_addr(fid, *val);
                self.emit_load_ptr("a0", fid, *addr);
                if sz == 1 || (*volatile && (sz == 2 || sz == 4)) {
                    let s = sz_suf(sz);
                    let _ = writeln!(self.asm, "    move.{s} ${v:08X}.L, (a0)");
                } else {
                    // Use byte-by-byte copy for non-volatile multi-byte stores to avoid
                    // 68000 odd-address word/long Address Error traps.
                    let _ = writeln!(self.asm, "    lea ${v:08X}.L, a1");
                    for _ in 0..sz {
                        let _ = writeln!(self.asm, "    move.b (a1)+, (a0)+");
                    }
                }
            }
            IrInst::MemCopy {
                dst_addr,
                src_addr,
                len,
            } => {
                if *len > 0 {
                    let lbl = self.fresh_lbl("mcpy");
                    self.emit_load_ptr("a0", fid, *src_addr);
                    self.emit_load_ptr("a1", fid, *dst_addr);
                    let _ = writeln!(
                        self.asm,
                        "    move.l #${:08X}, d0\n{lbl}:\n    move.b (a0)+, (a1)+\n    subq.l #1, d0\n    bne.w {lbl}",
                        *len as u32
                    );
                }
            }
            IrInst::MemSet { dst_addr, val, len } => {
                if *len > 0 {
                    let v = self.val_addr(fid, *val);
                    let lbl = self.fresh_lbl("mset");
                    self.emit_load_ptr("a0", fid, *dst_addr);
                    let _ = writeln!(
                        self.asm,
                        "    move.b ${v:08X}.L, d1\n    move.l #${:08X}, d0\n{lbl}:\n    move.b d1, (a0)+\n    subq.l #1, d0\n    bne.w {lbl}",
                        *len as u32
                    );
                }
            }
            IrInst::MemFill {
                dst_addr,
                elem_size,
                count,
            } => {
                if *count > 1 && *elem_size > 0 {
                    let total = (*elem_size as u32) * (*count as u32 - 1);
                    let lbl = self.fresh_lbl("mfill");
                    self.emit_load_ptr("a0", fid, *dst_addr);
                    let _ = writeln!(
                        self.asm,
                        "    movea.l a0, a1\n    adda.l #${:08X}, a1\n    move.l #${total:08X}, d0\n{lbl}:\n    move.b (a0)+, (a1)+\n    subq.l #1, d0\n    bne.w {lbl}",
                        *elem_size as u32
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
                let sf = sz_suf(sz);
                match op {
                    IrUnOp::Not => {
                        if matches!(ty, IrType::Bool) {
                            let _ = writeln!(
                                self.asm,
                                "    move.b ${s:08X}.L, d0\n    eori.b #$01, d0\n    move.b d0, ${d:08X}.L"
                            );
                        } else {
                            let _ = writeln!(
                                self.asm,
                                "    move.{sf} ${s:08X}.L, d0\n    not.{sf} d0\n    move.{sf} d0, ${d:08X}.L"
                            );
                        }
                    }
                    IrUnOp::Neg => {
                        let _ = writeln!(
                            self.asm,
                            "    move.{sf} ${s:08X}.L, d0\n    neg.{sf} d0\n    move.{sf} d0, ${d:08X}.L"
                        );
                    }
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
                self.emit_load_reg("d0", s, from_sz, is_signed_ty(from_ty));
                self.emit_store_reg("d0", d, to_sz);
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
                let _ = writeln!(self.asm, "    jsr {target}");
                if let Some(d_vid) = dst {
                    let ret_sz = type_size(self.program, &callee.ret_ty);
                    let d_addr = self.val_addr(fid, *d_vid);
                    if ret_sz == 1 || ret_sz == 2 || ret_sz == 4 {
                        self.emit_store_reg("d0", d_addr, ret_sz);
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
                let tag_off = self.program.machines[*machine_id as usize].tag_offset as u32;
                let p = self.val_addr(fid, *machine_addr);
                let d = self.val_addr(fid, *dst);
                let _ = writeln!(self.asm, "    movea.l ${p:08X}.L, a0");
                if tag_off != 0 {
                    let _ = writeln!(self.asm, "    adda.l #${tag_off:08X}, a0");
                }
                let _ = writeln!(self.asm, "    move.b (a0), ${d:08X}.L");
            }
            IrInst::StateTransition {
                machine_id,
                machine_addr,
                to_state,
                field_vals,
                ..
            } => {
                let m = &self.program.machines[*machine_id as usize];
                let tag_off = m.tag_offset as u32;
                let payload_off = m.payload_offset;
                let p = self.val_addr(fid, *machine_addr);
                let _ = writeln!(self.asm, "    movea.l ${p:08X}.L, a0");
                if tag_off != 0 {
                    let _ = writeln!(self.asm, "    adda.l #${tag_off:08X}, a0");
                }
                let _ = writeln!(self.asm, "    move.b #${to_state:02X}, (a0)");
                for &(off, fv, ref fty) in field_vals {
                    let fsz = type_size(self.program, fty);
                    let fva = self.val_addr(fid, fv);
                    let total_off = (payload_off + off) as u32;
                    let _ = writeln!(
                        self.asm,
                        "    movea.l ${p:08X}.L, a0\n    adda.l #${total_off:08X}, a0"
                    );
                    if fsz == 1 {
                        let _ = writeln!(self.asm, "    move.b ${fva:08X}.L, (a0)");
                    } else {
                        // Byte-by-byte copy avoids 68000 Address Error traps when payload_off+off is odd.
                        let _ = writeln!(self.asm, "    lea ${fva:08X}.L, a1");
                        for _ in 0..fsz {
                            let _ = writeln!(self.asm, "    move.b (a1)+, (a0)+");
                        }
                    }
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
                let tag_off = m.tag_offset as u32;
                let p = self.val_addr(fid, *machine_addr);
                let done_lbl = self.fresh_lbl("sdisp_done");
                let _ = writeln!(self.asm, "    movea.l ${p:08X}.L, a0");
                if tag_off != 0 {
                    let _ = writeln!(self.asm, "    adda.l #${tag_off:08X}, a0");
                }
                let _ = writeln!(self.asm, "    move.b (a0), d7");
                for st in &m.states {
                    if let Some(&callee_id) = st.methods.get(method) {
                        let next_lbl = self.fresh_lbl("sdisp_next");
                        let _ = writeln!(
                            self.asm,
                            "    cmpi.b #${:02X}, d7\n    bne.w {next_lbl}",
                            st.id
                        );
                        let callee = &self.program.functions[callee_id as usize];
                        let self_dst = self.slot_addr(callee_id, 0);
                        let _ = writeln!(self.asm, "    move.l ${p:08X}.L, ${self_dst:08X}.L");
                        for (i, &arg) in args.iter().enumerate() {
                            let p_sz = type_size(self.program, &callee.locals[i + 1].ty);
                            let a_addr = self.val_addr(fid, arg);
                            let p_addr = self.slot_addr(callee_id, (i + 1) as SlotId);
                            self.emit_copy_bytes(p_addr, a_addr, p_sz);
                        }
                        let target = fn_label(self.program, callee_id);
                        let _ = writeln!(self.asm, "    jsr {target}");
                        if let Some(d_vid) = dst {
                            let ret_sz = type_size(self.program, &callee.ret_ty);
                            let d_addr = self.val_addr(fid, *d_vid);
                            if ret_sz == 1 || ret_sz == 2 || ret_sz == 4 {
                                self.emit_store_reg("d0", d_addr, ret_sz);
                            } else if ret_sz > 0 {
                                self.emit_copy_bytes(d_addr, self.layout.ret_buf_addr, ret_sz);
                            }
                        }
                        let _ = writeln!(self.asm, "    bra.w {done_lbl}\n{next_lbl}:");
                    }
                }
                let _ = writeln!(self.asm, "{done_lbl}:");
            }
            IrInst::CriticalEnter => {
                let _ = writeln!(self.asm, "    ori.w #$0700, sr");
            }
            IrInst::CriticalExit => {
                let _ = writeln!(self.asm, "    andi.w #$F8FF, sr");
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
                        "aun-m68k: InlineAsm register inputs/outputs are not yet supported"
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
                let _ = writeln!(
                    self.asm,
                    "    tst.b ${c:08X}.L\n    bne.w {ok}\n    jmp __aun_halt\n{ok}:"
                );
            }
            IrInst::Panic { .. } => {
                let _ = writeln!(self.asm, "    jmp __aun_halt");
            }
            other => {
                return Err(format!(
                    "aun-m68k: unsupported IR instruction `{other:?}` in `{}`",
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
        let sf = sz_suf(sz);

        match op {
            IrBinOp::Add | IrBinOp::Sub | IrBinOp::BitAnd | IrBinOp::BitOr => {
                let _ = writeln!(self.asm, "    move.{sf} ${l:08X}.L, d0");
                if let Some(&(rc, _)) = self.fn_consts.get(&rhs) {
                    let rc32 = rc as u32;
                    match op {
                        IrBinOp::Add if (1..=8).contains(&rc32) => {
                            let _ = writeln!(self.asm, "    addq.{sf} #{rc32}, d0");
                        }
                        IrBinOp::Sub if (1..=8).contains(&rc32) => {
                            let _ = writeln!(self.asm, "    subq.{sf} #{rc32}, d0");
                        }
                        IrBinOp::Add => {
                            let _ = writeln!(self.asm, "    addi.{sf} #${rc32:08X}, d0");
                        }
                        IrBinOp::Sub => {
                            let _ = writeln!(self.asm, "    subi.{sf} #${rc32:08X}, d0");
                        }
                        IrBinOp::BitAnd => {
                            let _ = writeln!(self.asm, "    andi.{sf} #${rc32:08X}, d0");
                        }
                        _ => {
                            let _ = writeln!(self.asm, "    ori.{sf} #${rc32:08X}, d0");
                        }
                    }
                } else {
                    let mn = match op {
                        IrBinOp::Add => "add",
                        IrBinOp::Sub => "sub",
                        IrBinOp::BitAnd => "and",
                        _ => "or",
                    };
                    let _ = writeln!(self.asm, "    {mn}.{sf} ${r:08X}.L, d0");
                }
                let _ = writeln!(self.asm, "    move.{sf} d0, ${d:08X}.L");
            }
            IrBinOp::BitXor => {
                let _ = writeln!(self.asm, "    move.{sf} ${l:08X}.L, d0");
                if let Some(&(rc, _)) = self.fn_consts.get(&rhs) {
                    let _ = writeln!(self.asm, "    eori.{sf} #${:08X}, d0", rc as u32);
                } else {
                    let _ = writeln!(
                        self.asm,
                        "    move.{sf} ${r:08X}.L, d1\n    eor.{sf} d1, d0"
                    );
                }
                let _ = writeln!(self.asm, "    move.{sf} d0, ${d:08X}.L");
            }
            IrBinOp::Shl | IrBinOp::Shr => {
                let mn = if op == IrBinOp::Shl {
                    "lsl"
                } else if signed {
                    "asr"
                } else {
                    "lsr"
                };
                let _ = writeln!(self.asm, "    move.{sf} ${l:08X}.L, d0");
                if let Some(&(rc, _)) = self.fn_consts.get(&rhs)
                    && let sh = (rc as u32)
                        & match sz {
                            1 => 7,
                            2 => 15,
                            _ => 31,
                        }
                    && (1..=8).contains(&sh)
                {
                    let _ = writeln!(self.asm, "    {mn}.{sf} #{sh}, d0");
                } else {
                    let r_sz = self.val_size(fid, rhs);
                    self.emit_load_reg("d1", r, r_sz, false);
                    let _ = writeln!(self.asm, "    {mn}.{sf} d1, d0");
                }
                let _ = writeln!(self.asm, "    move.{sf} d0, ${d:08X}.L");
            }
            IrBinOp::Mul | IrBinOp::MulFixedTrunc => {
                self.emit_load_reg("d0", l, sz, signed);
                self.emit_load_reg("d1", r, sz, signed);
                if sz == 4 {
                    // Full 32x32->32 wrapping multiply:
                    // (A_lo*B_lo) + (((A_hi*B_lo) + (A_lo*B_hi)) << 16)
                    let _ = writeln!(
                        self.asm,
                        "    move.l d0, d2\n    move.l d1, d3\n    move.l d0, d4\n    mulu.w d1, d0\n    swap d2\n    mulu.w d1, d2\n    swap d3\n    mulu.w d4, d3\n    add.w d3, d2\n    swap d2\n    clr.w d2\n    add.l d2, d0"
                    );
                } else {
                    let mn = if signed { "muls.w" } else { "mulu.w" };
                    let _ = writeln!(self.asm, "    {mn} d1, d0");
                }
                self.emit_store_reg("d0", d, sz);
            }
            IrBinOp::Div | IrBinOp::Rem => {
                self.emit_load_reg("d0", l, sz, signed);
                self.emit_load_reg("d1", r, sz, signed);
                if sz == 4 {
                    // Full 32/32 software restoring division (68000 DIVU.W/DIVS.W is 32/16->16).
                    let loop_lbl = self.fresh_lbl("div32_lp");
                    let no_msb_lbl = self.fresh_lbl("div32_nomsb");
                    let skip_sub_lbl = self.fresh_lbl("div32_nosub");
                    if signed {
                        let d0_pos = self.fresh_lbl("div32_p0");
                        let d1_pos = self.fresh_lbl("div32_p1");
                        let _ = writeln!(
                            self.asm,
                            "    move.l d0, d4\n    move.l d0, d5\n    eor.l d1, d5\n    tst.l d0\n    bge.w {d0_pos}\n    neg.l d0\n{d0_pos}:\n    tst.l d1\n    bge.w {d1_pos}\n    neg.l d1\n{d1_pos}:"
                        );
                    }
                    let _ = writeln!(
                        self.asm,
                        "    clr.l d2\n    move.l #$00000020, d3\n{loop_lbl}:\n    lsl.l #1, d2\n    tst.l d0\n    bge.w {no_msb_lbl}\n    addq.l #1, d2\n{no_msb_lbl}:\n    lsl.l #1, d0\n    cmp.l d1, d2\n    bcs.w {skip_sub_lbl}\n    sub.l d1, d2\n    addq.l #1, d0\n{skip_sub_lbl}:\n    subq.l #1, d3\n    bne.w {loop_lbl}"
                    );
                    if op == IrBinOp::Rem {
                        let _ = writeln!(self.asm, "    move.l d2, d0");
                        if signed {
                            let rem_pos = self.fresh_lbl("div32_rpos");
                            let _ = writeln!(
                                self.asm,
                                "    tst.l d4\n    bge.w {rem_pos}\n    neg.l d0\n{rem_pos}:"
                            );
                        }
                    } else if signed {
                        let q_pos = self.fresh_lbl("div32_qpos");
                        let _ = writeln!(
                            self.asm,
                            "    tst.l d5\n    bge.w {q_pos}\n    neg.l d0\n{q_pos}:"
                        );
                    }
                } else {
                    let mn = if signed { "divs.w" } else { "divu.w" };
                    let _ = writeln!(self.asm, "    {mn} d1, d0");
                    if op == IrBinOp::Rem {
                        let _ = writeln!(self.asm, "    swap d0");
                    }
                }
                self.emit_store_reg("d0", d, sz);
            }
            IrBinOp::Eq | IrBinOp::Ne | IrBinOp::Lt | IrBinOp::Le | IrBinOp::Gt | IrBinOp::Ge => {
                let l_sz = self.val_size(fid, lhs);
                let csf = sz_suf(l_sz);
                let br = match (op, signed) {
                    (IrBinOp::Eq, _) => "beq.w",
                    (IrBinOp::Ne, _) => "bne.w",
                    (IrBinOp::Lt, false) => "bcs.w",
                    (IrBinOp::Le, false) => "bls.w",
                    (IrBinOp::Gt, false) => "bhi.w",
                    (IrBinOp::Ge, false) => "bcc.w",
                    (IrBinOp::Lt, true) => "blt.w",
                    (IrBinOp::Le, true) => "ble.w",
                    (IrBinOp::Gt, true) => "bgt.w",
                    (IrBinOp::Ge, true) => "bge.w",
                    _ => unreachable!(),
                };
                let t_lbl = self.fresh_lbl("cmp_t");
                let d_lbl = self.fresh_lbl("cmp_d");
                let _ = writeln!(
                    self.asm,
                    "    move.{csf} ${l:08X}.L, d0\n    cmp.{csf} ${r:08X}.L, d0\n    {br} {t_lbl}\n    clr.b ${d:08X}.L\n    bra.w {d_lbl}\n{t_lbl}:\n    move.b #$01, ${d:08X}.L\n{d_lbl}:"
                );
            }
        }
        Ok(())
    }
}

fn prepare_m68k_mir(program: &IrProgram, opts: &CompileOptions) -> aun_ir::pipeline::PreparedIr {
    let prep = aun_ir::pipeline::PrepareOptions::from_checks(
        opts.release,
        opts.check_overflow,
        opts.check_bounds,
        opts.check_transitions,
        opts.check_bank,
        opts.check_asserts,
        opts.check_range,
    );
    aun_ir::pipeline::prepare(program, TargetArch::M68k, &prep)
}

pub fn compile(program: &IrProgram, opts: CompileOptions) -> Result<M68kOutput, String> {
    let prog = prepare_m68k_mir(program, &opts);
    let layout = compute_layout(&prog, opts.code_origin)?;
    let mut cg = Codegen::new(&prog, &layout, &opts);
    cg.emit_program()?;
    let assembled = assemble_m68k(
        &cg.asm,
        layout.code_origin,
        layout.code_end,
        opts.md_header.as_ref(),
    )?;
    Ok(M68kOutput {
        variant: layout.variant,
        resident_bin: assembled.bin,
        elf_bytes: assembled.elf_bytes,
        md_rom: assembled.md_rom,
        asm_listing: cg.asm,
        symbols: assembled.symbols,
        ram_bytes: layout.ram_used_end.saturating_sub(layout.ram_start),
        max_stack_bytes: layout.max_stack_bytes,
    })
}
