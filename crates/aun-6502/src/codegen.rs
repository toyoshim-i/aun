//! MOS 6502 / Ricoh RP2A03 code generator lowering `aun-ir` to 6502 assembly
//! and linking via `aun-6502::asm` + `aun-link`.

use crate::asm::assemble_mos6502;
use crate::layout::{
    GlobalLoc, Layout6502, ZP_PTR0, ZP_PTR1, ZP_RET0, ZP_TMP0, ZP_TMP4, compute_layout, type_size,
};
use crate::{CompileOptions, Mos6502Output};
use aun_ir::*;
use std::collections::{BTreeSet, HashMap, HashSet};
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

fn addr_fmt_for(addr: u16, zp_base: u16) -> String {
    if addr >= zp_base && addr <= zp_base.saturating_add(0xFF) {
        format!("${:02X}", (addr - zp_base) as u8)
    } else if addr <= 0xFF {
        // HuC6280 hardware I/O in $0000..=$00FF must use forced 16-bit absolute addressing.
        format!("!${addr:04X}")
    } else {
        format!("${addr:04X}")
    }
}

#[derive(Clone, Copy)]
enum Address {
    Fixed(u16),
    Rom(usize, u16),
}

impl Address {
    fn offset(self, n: u16) -> Self {
        match self {
            Self::Fixed(a) => Self::Fixed(a.wrapping_add(n)),
            Self::Rom(id, off) => Self::Rom(id, off.wrapping_add(n)),
        }
    }

    fn operand(self, zp: u16, suffix: &str) -> String {
        match self {
            Self::Fixed(a) if !suffix.is_empty() => format!("!${a:04X}{suffix}"),
            Self::Fixed(a) => addr_fmt_for(a, zp),
            Self::Rom(id, off) => {
                format!("__aun_rom_g{id}+{off}{suffix}")
            }
        }
    }
}

struct Selection {
    fn_consts: HashMap<ValueId, (u64, u16)>,
    addresses: HashMap<ValueId, Address>,
    total_uses: HashMap<ValueId, usize>,
    counters: Vec<crate::counter::Counter>,
    indexed_x: HashMap<ValueId, Address>,
    spill_x: HashSet<ValueId>,
    omitted: HashSet<ValueId>,
}

// The set of folded definitions depends on address availability, never on
// concrete local addresses. During frame coloring those addresses are pending.
fn select_operands(
    program: &IrProgram,
    f: &IrFunction,
    globals: &HashMap<usize, GlobalLoc>,
    slot_addrs: &[u16],
) -> Selection {
    let fn_consts = aun_ir::regalloc::collect_fn_consts(program, f, 4, &HashSet::new());
    let sizes: HashMap<_, _> = f
        .blocks
        .iter()
        .flat_map(|bb| &bb.insts)
        .filter_map(|inst| program.inst_dst_and_size(inst))
        .collect();
    let mut total_uses: HashMap<ValueId, usize> = HashMap::new();
    for bb in &f.blocks {
        for inst in &bb.insts {
            inst.for_each_use(|v| *total_uses.entry(v).or_insert(0) += 1);
        }
        match &bb.term {
            Terminator::Branch { cond, .. } => {
                *total_uses.entry(*cond).or_insert(0) += 1;
            }
            Terminator::Return(Some(v)) => {
                *total_uses.entry(*v).or_insert(0) += 1;
            }
            _ => {}
        }
    }

    // A constant address can be rematerialized at any use. Count only uses
    // which actually need its bytes in the frame.
    let mut addresses: HashMap<ValueId, Address> = HashMap::new();
    let mut needed = total_uses.clone();
    for inst in f.blocks.iter().flat_map(|bb| &bb.insts) {
        let addr = match *inst {
            IrInst::AddrGlobal { global, .. } => Some(match globals[&(global as usize)] {
                GlobalLoc::Ram(a) => Address::Fixed(a),
                GlobalLoc::Rom(id) => Address::Rom(id, 0),
            }),
            IrInst::AddrLocal { slot, .. } => Some(Address::Fixed(slot_addrs[slot as usize])),
            IrInst::ConstInt { val, .. } => Some(Address::Fixed(val as u16)),
            IrInst::FieldAddr {
                base, byte_offset, ..
            } => addresses.get(&base).map(|a| a.offset(byte_offset)),
            IrInst::IndexAddr {
                base,
                index,
                elem_size,
                ..
            } => addresses
                .get(&base)
                .zip(fn_consts.get(&index))
                .map(|(a, &(n, _))| a.offset((n as u16).wrapping_mul(elem_size))),
            _ => None,
        };
        if let Some(a) = addr {
            addresses.insert(inst.dst().unwrap(), a);
        }
    }
    let counters = crate::counter::find(f, &fn_consts, &total_uses);

    let bodies: HashMap<_, _> = counters.iter().map(|c| (c.body, c)).collect();
    let mut indexed_x = HashMap::new();
    let mut spill_x = HashSet::new();
    for body in &f.blocks {
        let Some(c) = bodies.get(&body.id) else {
            continue;
        };
        let mut folded = 2;
        let mut indices = HashMap::new();
        for inst in &body.insts {
            match *inst {
                IrInst::IndexAddr {
                    dst,
                    base,
                    index,
                    elem_size: 1,
                    ..
                } if index == c.value
                    && total_uses.get(&dst) == Some(&1)
                    && addresses.contains_key(&base) =>
                {
                    indices.insert(dst, base);
                }
                IrInst::LoadPtr { addr, ref ty, .. } | IrInst::StorePtr { addr, ref ty, .. }
                    if type_size(program, ty) == 1 =>
                {
                    if let Some(&base) = indices.get(&addr) {
                        indexed_x.insert(addr, addresses[&base]);
                        *needed.get_mut(&base).unwrap() -= 1;
                        folded += 1;
                    }
                }
                _ => {}
            }
        }
        if total_uses[&c.value] != folded {
            spill_x.insert(c.value);
        }
    }
    let mut omitted: HashSet<_> = indexed_x.keys().copied().collect();
    for bb in &f.blocks {
        for (i, inst) in bb.insts.iter().enumerate() {
            let mut consume = |v| {
                *needed.get_mut(&v).unwrap() -= 1;
            };
            match *inst {
                IrInst::LoadPtr { addr, .. } | IrInst::StorePtr { addr, .. } => {
                    if addresses.contains_key(&addr) {
                        consume(addr);
                    } else if !indexed_x.contains_key(&addr)
                        && i > 0
                        && total_uses.get(&addr) == Some(&1)
                        && let IrInst::IndexAddr {
                            dst,
                            base,
                            index,
                            elem_size: 1,
                            ..
                        } = bb.insts[i - 1]
                        && dst == addr
                        && sizes[&index] == 1
                        && matches!(inst, IrInst::LoadPtr {ty,..} | IrInst::StorePtr {ty,..} if type_size(program,ty)==1)
                    {
                        omitted.insert(addr);
                        if addresses.contains_key(&base) {
                            consume(base);
                        }
                    }
                    if let IrInst::StorePtr { val, .. } = *inst
                        && fn_consts.contains_key(&val)
                    {
                        consume(val);
                    }
                }
                IrInst::MemCopy {
                    dst_addr,
                    src_addr,
                    len: 1..=256,
                } if addresses.contains_key(&dst_addr) && addresses.contains_key(&src_addr) => {
                    consume(dst_addr);
                    consume(src_addr);
                }
                IrInst::StoreLocal { val, .. } if fn_consts.contains_key(&val) => consume(val),
                IrInst::BinOp {
                    op:
                        IrBinOp::Add | IrBinOp::Sub | IrBinOp::BitAnd | IrBinOp::BitOr | IrBinOp::BitXor,
                    rhs,
                    ..
                } if fn_consts.contains_key(&rhs) => consume(rhs),
                _ => {}
            }
        }
    }
    for bb in &f.blocks {
        if let Some((IrBinOp::Eq | IrBinOp::Ne | IrBinOp::Lt | IrBinOp::Ge, _, _, rhs)) =
            aun_ir::regalloc::detect_fused_cmp_branch(bb, &total_uses)
            && fn_consts.contains_key(&rhs)
        {
            *needed.get_mut(&rhs).unwrap() -= 1;
        }
        for inst in &bb.insts {
            if let IrInst::BinOp {
                op: op @ (IrBinOp::Shl | IrBinOp::Shr),
                ty,
                rhs,
                ..
            } = inst
                && let Some(&(count, _)) = fn_consts.get(rhs)
            {
                let bytes = type_size(program, ty);
                let logical = *op == IrBinOp::Shl || !is_signed_ty(ty);
                if bytes <= 2 && (count <= 3 || logical && (bytes == 1 || (6..=8).contains(&count)))
                {
                    *needed.get_mut(rhs).unwrap() -= 1;
                }
            }
        }
    }
    // Propagate through folded address chains without dropping shared definitions.
    for inst in f.blocks.iter().flat_map(|b| &b.insts).rev() {
        if let Some(dst) = inst.dst()
            && needed.get(&dst).copied().unwrap_or(0) == 0
            && (addresses.contains_key(&dst) || matches!(inst, IrInst::ConstBool { .. }))
        {
            omitted.insert(dst);
            inst.for_each_use(|v| *needed.get_mut(&v).unwrap() -= 1);
        }
    }

    Selection {
        fn_consts,
        addresses,
        total_uses,
        counters,
        indexed_x,
        spill_x,
        omitted,
    }
}

pub(crate) fn colored_frame(
    program: &IrProgram,
    f: &IrFunction,
    globals: &HashMap<usize, GlobalLoc>,
) -> aun_ir::frame_alloc::FunctionFrameLayout {
    let selection = select_operands(program, f, globals, &vec![0; f.locals.len()]);
    let mut live = f.clone();
    for bb in &mut live.blocks {
        // Retain dynamic IndexAddr uses to keep the index and base live up
        // to the fused load/store. Pure constant definitions need no storage.
        bb.insts.retain(|inst| {
            !inst.dst().is_some_and(|v| {
                selection.omitted.contains(&v)
                    && (selection.addresses.contains_key(&v)
                        || selection.fn_consts.contains_key(&v))
            })
        });
    }
    aun_ir::frame_alloc::layout_function_frame(program, &live, 1, 1)
}

struct Codegen<'a> {
    program: &'a IrProgram,
    layout: &'a Layout6502,
    asm: String,
    lbl_counter: u32,
    lbl_scope: Option<u32>,
    used_helpers: BTreeSet<&'static str>,
    fn_consts: HashMap<ValueId, (u64, u16)>,
    addresses: HashMap<ValueId, Address>,
}

impl<'a> Codegen<'a> {
    fn new(
        program: &'a aun_ir::pipeline::PreparedIr,
        layout: &'a Layout6502,
        _opts: &'a CompileOptions,
    ) -> Self {
        Self::new_raw(program.as_program(), layout, None)
    }

    fn new_raw(program: &'a IrProgram, layout: &'a Layout6502, lbl_scope: Option<u32>) -> Self {
        Self {
            program,
            layout,
            asm: String::new(),
            lbl_counter: 0,
            lbl_scope,
            used_helpers: BTreeSet::new(),
            fn_consts: HashMap::new(),
            addresses: HashMap::new(),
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

    fn slot_addr(&self, fid: u32, slot: SlotId) -> u16 {
        self.layout.slot_addrs[fid as usize][slot as usize]
    }

    fn addr_fmt(&self, addr: u16) -> String {
        addr_fmt_for(addr, self.layout.zp_base)
    }

    fn zp(&self, off: u8) -> u16 {
        self.layout.zp_base + off as u16
    }

    fn emit_copy_bytes(&mut self, dst: u16, src: u16, n: u16) {
        if dst == src {
            return;
        }
        for i in 0..n {
            let _ = writeln!(self.asm, "    lda {}", self.addr_fmt(src + i));
            let _ = writeln!(self.asm, "    sta {}", self.addr_fmt(dst + i));
        }
    }

    fn emit_program(&mut self) -> Result<(), String> {
        let _ = writeln!(self.asm, "; Generated by Aun MOS 6502 / RP2A03 backend");
        let _ = writeln!(self.asm, "    .org ${:04X}", self.layout.code_origin);

        // Startup (__aun_reset)
        let _ = writeln!(self.asm, "__aun_reset:");
        let _ = writeln!(self.asm, "    sei");
        let _ = writeln!(self.asm, "    cld");
        let _ = writeln!(self.asm, "    ldx #$FF");
        let _ = writeln!(self.asm, "    txs");

        // Zero user ZeroPage and RAM before copying non-zero initializers.
        let _ = writeln!(self.asm, "    lda #$00");
        let zp_lo = self.layout.zp_start;
        let zp_hi = self.layout.zp_used_end.min(0x100);
        if (zp_lo as u16) < zp_hi {
            let _ = writeln!(self.asm, "    ldx #${:02X}", zp_lo);
            let lbl = self.fresh_lbl("zclr");
            let _ = writeln!(self.asm, "{lbl}:");
            let _ = writeln!(self.asm, "    sta $00,x");
            let _ = writeln!(self.asm, "    inx");
            if zp_hi < 0x100 {
                let _ = writeln!(self.asm, "    cpx #${:02X}", zp_hi as u8);
            }
            let _ = writeln!(self.asm, "    bne {lbl}");
        }
        if self.layout.ram_used_end > self.layout.ram_start {
            let ram_len = self.layout.ram_used_end - self.layout.ram_start;
            let _ = writeln!(
                self.asm,
                "    lda #<${:04X}\n    sta ${:02X}\n    lda #>${:04X}\n    sta ${:02X}",
                self.layout.ram_start,
                ZP_PTR0,
                self.layout.ram_start,
                ZP_PTR0 + 1
            );
            let _ = writeln!(
                self.asm,
                "    lda #<${:04X}\n    sta ${:02X}\n    lda #>${:04X}\n    sta ${:02X}",
                ram_len,
                ZP_TMP0,
                ram_len,
                ZP_TMP0 + 1
            );
            let _ = writeln!(self.asm, "    lda #$00");
            self.used_helpers.insert("memset");
            let _ = writeln!(self.asm, "    jsr __aun_memset");
        }

        // Copy non-zero static initializers from ROM.
        for (idx, init) in self.layout.ram_inits.iter().enumerate() {
            let lbl = format!("__aun_init_{idx}");
            let len = init.bytes.len() as u16;
            if self.layout.variant == Mos6502Variant::HuC6280 && len > 0 {
                let _ = writeln!(self.asm, "    tii {lbl}, ${:04X}, ${len:04X}", init.addr);
                continue;
            }
            let _ = writeln!(
                self.asm,
                "    lda #<{lbl}\n    sta ${:02X}\n    lda #>{lbl}\n    sta ${:02X}",
                ZP_PTR1,
                ZP_PTR1 + 1
            );
            let _ = writeln!(
                self.asm,
                "    lda #<${:04X}\n    sta ${:02X}\n    lda #>${:04X}\n    sta ${:02X}",
                init.addr,
                ZP_PTR0,
                init.addr,
                ZP_PTR0 + 1
            );
            let _ = writeln!(
                self.asm,
                "    lda #<${:04X}\n    sta ${:02X}\n    lda #>${:04X}\n    sta ${:02X}",
                len,
                ZP_TMP0,
                len,
                ZP_TMP0 + 1
            );
            self.used_helpers.insert("memcpy");
            let _ = writeln!(self.asm, "    jsr __aun_memcpy");
        }

        if self.program.functions.iter().any(|f| f.name == "main") {
            let _ = writeln!(self.asm, "    jsr main");
        }
        let _ = writeln!(self.asm, "__aun_halt:");
        let _ = writeln!(self.asm, "    jmp __aun_halt");

        // Emit all functions in parallel, preserving canonical function order.
        let fids: Vec<u32> = (0..self.program.functions.len())
            .filter(|&fid| !self.program.functions[fid].blocks.is_empty())
            .map(|fid| fid as u32)
            .collect();
        let _t_cg =
            aun_ir::timings::phase_detail("mos6502::codegen", || format!("{} fns", fids.len()));
        let program = self.program;
        let layout = self.layout;
        let parts: Vec<Result<(String, BTreeSet<&'static str>), String>> =
            aun_ir::parallel::par_map_indexed(&fids, |_, &fid| {
                let mut local = Codegen::new_raw(program, layout, Some(fid));
                local.emit_function(fid)?;
                Ok((local.asm, local.used_helpers))
            });
        let mut scratch = HashMap::new();
        for (&fid, part) in fids.iter().zip(parts) {
            let (fn_asm, helpers) = part?;
            let f = &self.program.functions[fid as usize];
            let mut opaque = false;
            let mut mask = if helpers.is_empty() { 0 } else { u16::MAX };
            for inst in f.blocks.iter().flat_map(|b| &b.insts) {
                match inst {
                    IrInst::InlineAsm(asm) => {
                        opaque = true;
                        mask |= crate::asm::inline_scratch(&asm.template, layout.zp_base)
                            .unwrap_or(u16::MAX);
                    }
                    IrInst::ExternCall { .. } | IrInst::CallIndirect { .. } => {
                        opaque = true;
                        mask = u16::MAX;
                    }
                    _ => {}
                }
            }
            for line in fn_asm.lines() {
                let Some((_, arg)) = line.trim().split_once(' ') else {
                    continue;
                };
                if let Some(hex) = arg.strip_prefix('$')
                    && let Ok(n) = u8::from_str_radix(hex, 16)
                    && n < 16
                {
                    mask |= 1u16 << n;
                }
            }
            scratch.insert(fid, mask);
            if opaque {
                self.asm.push_str(&fn_asm);
            } else {
                let mut private = HashSet::new();
                for v in f
                    .blocks
                    .iter()
                    .flat_map(|b| &b.insts)
                    .filter_map(IrInst::dst)
                {
                    if let Some(&addr) = layout.val_addrs.get(&(fid, v)) {
                        for i in 0..layout.val_sizes[&(fid, v)] {
                            private.insert(self.addr_fmt(addr + i));
                        }
                    }
                }
                let optimized = aun_ir::lir_opt::run_parallel_text_peephole(
                    "mos6502::peephole",
                    &fn_asm,
                    |_| false,
                    |chunk| crate::peephole::optimize(chunk, &private),
                );
                self.asm.push_str(&optimized);
            }
            self.used_helpers.extend(helpers);
        }

        // Include state-machine dispatch and indirect callees in ISR scratch use.
        let callees = aun_ir::call_graph::build_call_graph(self.program);
        // Emit NMI / IRQ vector wrappers (plus IRQ2 / TIMER for HuC6280).
        self.emit_isr_wrapper("__aun_nmi", self.layout.nmi_fn, &scratch, &callees);
        self.emit_isr_wrapper("__aun_irq", self.layout.irq_fn, &scratch, &callees);
        if self.layout.variant == Mos6502Variant::HuC6280 {
            self.emit_isr_wrapper("__aun_irq2", self.layout.irq2_fn, &scratch, &callees);
            self.emit_isr_wrapper("__aun_timer", self.layout.timer_fn, &scratch, &callees);
        }

        // Emit runtime helpers.
        self.emit_runtime_helpers();

        // Emit ROM constant globals and non-zero RAM init tables.
        for (idx, g) in self.program.globals.iter().enumerate() {
            if matches!(self.layout.global_locs.get(&idx), Some(GlobalLoc::Rom(_))) {
                let _ = writeln!(self.asm, "__aun_rom_g{idx}:");
                self.emit_byte_table(&g.init);
            }
        }
        for (idx, init) in self.layout.ram_inits.iter().enumerate() {
            let _ = writeln!(self.asm, "__aun_init_{idx}:");
            self.emit_byte_table(&init.bytes);
        }

        // Emit hardware vector table (HuC6280: boot trampoline at $FFD0 + 5 vectors at $FFF6;
        // 6502/RP2A03: 3 vectors at $FFFA).
        if self.layout.variant == Mos6502Variant::HuC6280 {
            let _ = writeln!(self.asm, "    .org $FFD0");
            let _ = writeln!(self.asm, "__aun_boot:");
            let _ = writeln!(self.asm, "    sei");
            let _ = writeln!(self.asm, "    csh");
            let _ = writeln!(self.asm, "    cld");
            let _ = writeln!(self.asm, "    lda #$FF");
            let _ = writeln!(self.asm, "    tam #$01");
            let _ = writeln!(self.asm, "    lda #$F8");
            let _ = writeln!(self.asm, "    tam #$02");
            let _ = writeln!(self.asm, "    lda #$01");
            let _ = writeln!(self.asm, "    tam #$10");
            let _ = writeln!(self.asm, "    lda #$02");
            let _ = writeln!(self.asm, "    tam #$20");
            let _ = writeln!(self.asm, "    lda #$03");
            let _ = writeln!(self.asm, "    tam #$40");
            let _ = writeln!(self.asm, "    jmp __aun_reset");
            let _ = writeln!(self.asm, "    .org $FFF6");
            let _ = writeln!(self.asm, "    .word __aun_irq2");
            let _ = writeln!(self.asm, "    .word __aun_irq");
            let _ = writeln!(self.asm, "    .word __aun_timer");
            let _ = writeln!(self.asm, "    .word __aun_nmi");
            let _ = writeln!(self.asm, "    .word __aun_boot");
        } else {
            let _ = writeln!(self.asm, "    .org $FFFA");
            let _ = writeln!(self.asm, "    .word __aun_nmi");
            let _ = writeln!(self.asm, "    .word __aun_reset");
            let _ = writeln!(self.asm, "    .word __aun_irq");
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

    fn emit_isr_wrapper(
        &mut self,
        label: &str,
        handler: Option<usize>,
        scratch: &HashMap<u32, u16>,
        callees: &[Vec<usize>],
    ) {
        let _ = writeln!(self.asm, "{label}:");
        let Some(fid) = handler else {
            let _ = writeln!(self.asm, "    rti");
            return;
        };
        let mut work = vec![fid as u32];
        let mut seen = HashSet::new();
        let mut mask = 0u16;
        while let Some(id) = work.pop() {
            if !seen.insert(id) {
                continue;
            }
            mask |= scratch.get(&id).copied().unwrap_or(u16::MAX);
            work.extend(callees[id as usize].iter().map(|&callee| callee as u32));
        }
        let _ = writeln!(self.asm, "    pha\n    txa\n    pha\n    tya\n    pha");
        let count = 16 - mask.leading_zeros();
        if mask.count_ones() <= 4 {
            for n in 0..count {
                if mask & (1 << n) != 0 {
                    let _ = writeln!(self.asm, "    lda ${n:02X}\n    pha");
                }
            }
        } else {
            let save = self.fresh_lbl("isr_save");
            let _ = writeln!(
                self.asm,
                "    ldx #$00\n{save}:\n    lda $00,x\n    pha\n    inx\n    cpx #${count:02X}\n    bne {save}"
            );
        }
        let target = fn_label(self.program, fid as u32);
        let _ = writeln!(self.asm, "    jsr {target}");
        if mask.count_ones() <= 4 {
            for n in (0..count).rev() {
                if mask & (1 << n) != 0 {
                    let _ = writeln!(self.asm, "    pla\n    sta ${n:02X}");
                }
            }
        } else {
            let rest = self.fresh_lbl("isr_rest");
            let _ = writeln!(
                self.asm,
                "    ldx #${:02X}\n{rest}:\n    pla\n    sta $00,x\n    dex\n    bpl {rest}",
                count - 1
            );
        }
        let _ = writeln!(
            self.asm,
            "    pla\n    tay\n    pla\n    tax\n    pla\n    rti"
        );
    }

    fn emit_function(&mut self, fid: u32) -> Result<(), String> {
        let f = &self.program.functions[fid as usize];
        let lbl = fn_label(self.program, fid);
        let _ = writeln!(self.asm, "{lbl}:");

        let Selection {
            fn_consts,
            addresses,
            total_uses,
            counters,
            indexed_x,
            spill_x,
            mut omitted,
        } = select_operands(
            self.program,
            f,
            &self.layout.global_locs,
            &self.layout.slot_addrs[fid as usize],
        );
        self.fn_consts = fn_consts;
        self.addresses = addresses;
        let headers: HashMap<_, _> = counters.iter().map(|c| (c.header, c)).collect();
        let bodies: HashMap<_, _> = counters.iter().map(|c| (c.body, c)).collect();
        for (bi, bb) in f.blocks.iter().enumerate() {
            let next_bb = f.blocks.get(bi + 1).map(|b| b.id);
            let fused_cmp = aun_ir::regalloc::detect_fused_cmp_branch(bb, &total_uses);
            let inst_count = if fused_cmp.is_some() {
                bb.insts.len() - 1
            } else {
                bb.insts.len()
            };
            // Only replace adjacent, single-use operations. BIT reads volatile
            // memory exactly once, whereas INC/DEC perform a dummy write on NMOS.
            let active: Vec<_> = bb.insts[..inst_count]
                .iter()
                .filter(|inst| !inst.dst().is_some_and(|v| omitted.contains(&v)))
                .collect();
            let mut bit_branch = None;
            if let Some((op @ (IrBinOp::Eq | IrBinOp::Ne), _, test, zero)) = fused_cmp
                && self.fn_consts.get(&zero).is_some_and(|c| c.0 == 0)
                && let [
                    ..,
                    IrInst::LoadPtr {
                        dst: v, addr, ty, ..
                    },
                    IrInst::BinOp {
                        dst,
                        op: IrBinOp::BitAnd,
                        lhs,
                        rhs,
                        ..
                    },
                ] = active.as_slice()
                && *dst == test
                && v == lhs
                && type_size(self.program, ty) == 1
                && total_uses.get(v) == Some(&1)
                && total_uses.get(dst) == Some(&1)
                && let Some(a) = self.addresses.get(addr)
                && let Some(&(mask @ (64 | 128), _)) = self.fn_consts.get(rhs)
            {
                omitted.extend([*v, *dst]);
                bit_branch = Some((a.operand(self.layout.zp_base, ""), mask, op));
            }
            let mut updates = HashMap::new();
            for w in active.windows(3) {
                let [
                    load,
                    IrInst::BinOp {
                        dst,
                        op: op @ (IrBinOp::Add | IrBinOp::Sub),
                        mode: ArithMode::Wrapping,
                        ty,
                        lhs,
                        rhs,
                        ..
                    },
                    store,
                ] = w
                else {
                    continue;
                };
                if type_size(self.program, ty) != 1
                    || self.fn_consts.get(rhs).map(|c| c.0) != Some(1)
                    || total_uses.get(lhs) != Some(&1)
                    || total_uses.get(dst) != Some(&1)
                {
                    continue;
                }
                let addr = match (load, store) {
                    (
                        IrInst::LoadLocal { slot, dst: v, .. },
                        IrInst::StoreLocal { slot: s, val, .. },
                    ) if slot == s && v == lhs && val == dst => self.slot_addr(fid, *slot),
                    (
                        IrInst::LoadPtr {
                            addr,
                            dst: v,
                            volatile: false,
                            ..
                        },
                        IrInst::StorePtr {
                            addr: a,
                            val,
                            volatile: false,
                            ..
                        },
                    ) if addr == a
                        && v == lhs
                        && val == dst
                        && matches!(self.addresses.get(addr), Some(Address::Fixed(_))) =>
                    {
                        let Address::Fixed(n) = self.addresses[addr] else {
                            unreachable!()
                        };
                        n
                    }
                    _ => continue,
                };
                omitted.extend([*lhs, *dst]);
                updates.insert(
                    *dst,
                    (if *op == IrBinOp::Add { "inc" } else { "dec" }, addr),
                );
            }
            let _ = writeln!(self.asm, "{lbl}_bb{}:", bb.id);
            if let Some(c) = headers.get(&bb.id) {
                let _ = writeln!(
                    self.asm,
                    "    ldx {}",
                    self.addr_fmt(self.slot_addr(fid, c.slot))
                );
                let pass = if c.down {
                    "bne"
                } else {
                    let _ = writeln!(self.asm, "    cpx #${:02X}", c.limit);
                    "bcc"
                };
                let skip = self.fresh_lbl("enter");
                let _ = writeln!(
                    self.asm,
                    "    {pass} {skip}\n    jmp {lbl}_bb{}\n{skip}:",
                    c.exit
                );
                if next_bb != Some(c.body) {
                    let _ = writeln!(self.asm, "    jmp {lbl}_bb{}", c.body);
                }
                continue;
            }
            let counter = bodies.get(&bb.id);
            if let Some(c) = counter
                && spill_x.contains(&c.value)
            {
                let _ = writeln!(
                    self.asm,
                    "    stx {}",
                    self.addr_fmt(self.val_addr(fid, c.value))
                );
            }
            let mut forwarded_to = None;
            for (i, inst) in bb.insts[..inst_count].iter().enumerate() {
                if forwarded_to == Some(i) {
                    continue;
                }
                if let IrInst::LoadPtr { addr, dst, .. } = inst
                    && total_uses.get(dst) == Some(&1)
                    && let Some(IrInst::StorePtr { addr: to, val, .. }) = bb.insts.get(i + 1)
                    && dst == val
                    && let (Some(src), Some(dest)) = (indexed_x.get(addr), indexed_x.get(to))
                {
                    let _ = writeln!(
                        self.asm,
                        "    lda {}\n    sta {}",
                        src.operand(self.layout.zp_base, ",x"),
                        dest.operand(self.layout.zp_base, ",x")
                    );
                    forwarded_to = Some(i + 1);
                    continue;
                }
                if counter.is_some_and(|c| {
                    inst.dst() == Some(c.step)
                        || matches!(inst,IrInst::StoreLocal{val,..} if *val==c.step)
                }) {
                    continue;
                }
                if let IrInst::LoadPtr { addr, .. } | IrInst::StorePtr { addr, .. } = *inst
                    && let Some(a) = indexed_x.get(&addr)
                {
                    let operand = a.operand(self.layout.zp_base, ",x");
                    if let IrInst::LoadPtr { dst, .. } = *inst {
                        let _ = writeln!(
                            self.asm,
                            "    lda {operand}\n    sta {}",
                            self.addr_fmt(self.val_addr(fid, dst))
                        );
                    } else if let IrInst::StorePtr { val, .. } = *inst {
                        let _ = writeln!(
                            self.asm,
                            "    lda {}\n    sta {operand}",
                            self.value_byte(fid, val, 0)
                        );
                    }
                    continue;
                }
                if inst.dst().is_some_and(|v| omitted.contains(&v)) {
                    continue;
                }
                if let IrInst::StorePtr { val, .. } | IrInst::StoreLocal { val, .. } = inst
                    && let Some(&(op, addr)) = updates.get(val)
                {
                    let _ = writeln!(self.asm, "    {op} {}", self.addr_fmt(addr));
                    continue;
                }
                if let IrInst::LoadPtr { addr, .. } | IrInst::StorePtr { addr, .. } = *inst
                    && omitted.contains(&addr)
                    && !self.addresses.contains_key(&addr)
                    && let IrInst::IndexAddr { base, index, .. } = bb.insts[i - 1]
                {
                    let operand = if let Some(a) = self.addresses.get(&base) {
                        a.operand(self.layout.zp_base, ",y")
                    } else {
                        self.emit_copy_bytes(self.zp(ZP_PTR0), self.val_addr(fid, base), 2);
                        format!("(${ZP_PTR0:02X}),y")
                    };
                    let _ = writeln!(
                        self.asm,
                        "    ldy {}",
                        self.addr_fmt(self.val_addr(fid, index))
                    );
                    if let IrInst::LoadPtr { dst, .. } = *inst {
                        let _ = writeln!(
                            self.asm,
                            "    lda {operand}\n    sta {}",
                            self.addr_fmt(self.val_addr(fid, dst))
                        );
                    } else if let IrInst::StorePtr { val, .. } = *inst {
                        let _ = writeln!(
                            self.asm,
                            "    lda {}\n    sta {operand}",
                            self.value_byte(fid, val, 0)
                        );
                    }
                    continue;
                }
                self.emit_inst(fid, inst)?;
            }
            if let Some(c) = counter {
                if c.down {
                    let _ = writeln!(self.asm, "    dex");
                } else {
                    let _ = writeln!(self.asm, "    inx\n    cpx #${:02X}", c.limit);
                }
                let done = self.fresh_lbl("done");
                let _ = writeln!(
                    self.asm,
                    "    beq {done}\n    jmp {lbl}_bb{}\n{done}:",
                    c.body
                );
                if next_bb != Some(c.exit) {
                    let _ = writeln!(self.asm, "    jmp {lbl}_bb{}", c.exit);
                }
                continue;
            }
            if let Some((operand, mask, op)) = bit_branch
                && let Terminator::Branch {
                    then_bb, else_bb, ..
                } = bb.term
            {
                let (set, clear) = if op == IrBinOp::Ne {
                    (then_bb, else_bb)
                } else {
                    (else_bb, then_bb)
                };
                let skip = self.fresh_lbl("bit");
                let (branch, target, fall) = if next_bb == Some(set) {
                    (if mask == 128 { "bmi" } else { "bvs" }, clear, set)
                } else {
                    (if mask == 128 { "bpl" } else { "bvc" }, set, clear)
                };
                let _ = writeln!(
                    self.asm,
                    "    bit {operand}\n    {branch} {skip}\n    jmp {lbl}_bb{target}\n{skip}:"
                );
                if next_bb != Some(fall) {
                    let _ = writeln!(self.asm, "    jmp {lbl}_bb{fall}");
                }
                continue;
            }
            self.emit_terminator(fid, &lbl, &bb.term, next_bb, fused_cmp)?;
        }
        Ok(())
    }

    fn emit_terminator(
        &mut self,
        fid: u32,
        fn_lbl: &str,
        term: &Terminator,
        next_bb: Option<u32>,
        fused_cmp: Option<(IrBinOp, &IrType, ValueId, ValueId)>,
    ) -> Result<(), String> {
        match term {
            Terminator::Goto(target) => {
                if next_bb != Some(*target) {
                    let _ = writeln!(self.asm, "    jmp {fn_lbl}_bb{target}");
                }
            }
            Terminator::Branch {
                cond,
                then_bb,
                else_bb,
            } => {
                if let Some((op, ty, lhs, rhs)) = fused_cmp {
                    self.emit_fused_branch(
                        fid, fn_lbl, op, ty, lhs, rhs, *then_bb, *else_bb, next_bb,
                    );
                    return Ok(());
                }
                let c_addr = self.val_addr(fid, *cond);
                let skip = self.fresh_lbl("br");
                let _ = writeln!(self.asm, "    lda {}", self.addr_fmt(c_addr));
                if next_bb == Some(*else_bb) {
                    let _ = writeln!(self.asm, "    beq {skip}");
                    let _ = writeln!(self.asm, "    jmp {fn_lbl}_bb{then_bb}");
                    let _ = writeln!(self.asm, "{skip}:");
                } else if next_bb == Some(*then_bb) {
                    let _ = writeln!(self.asm, "    bne {skip}");
                    let _ = writeln!(self.asm, "    jmp {fn_lbl}_bb{else_bb}");
                    let _ = writeln!(self.asm, "{skip}:");
                } else {
                    let _ = writeln!(self.asm, "    beq {skip}");
                    let _ = writeln!(self.asm, "    jmp {fn_lbl}_bb{then_bb}");
                    let _ = writeln!(self.asm, "{skip}:");
                    let _ = writeln!(self.asm, "    jmp {fn_lbl}_bb{else_bb}");
                }
            }
            Terminator::Return(val_opt) => {
                if let Some(v) = val_opt {
                    let f = &self.program.functions[fid as usize];
                    let ret_sz = type_size(self.program, &f.ret_ty).max(1);
                    let src = self.val_addr(fid, *v);
                    let dst = if ret_sz <= 4 {
                        self.zp(ZP_RET0)
                    } else {
                        self.layout.ret_buf_addr
                    };
                    self.emit_copy_bytes(dst, src, ret_sz);
                }
                let _ = writeln!(self.asm, "    rts");
            }
            Terminator::Unreachable => {
                let _ = writeln!(self.asm, "    jmp __aun_halt");
            }
            Terminator::Switch(_) => {
                return Err(
                    "6502 codegen: Terminator::Switch must be lowered before codegen".to_string(),
                );
            }
        }
        Ok(())
    }

    fn value_byte(&self, fid: u32, val: ValueId, i: u16) -> String {
        if let Some(&(c, _)) = self.fn_consts.get(&val) {
            format!("#${:02X}", (c >> (i * 8)) as u8)
        } else {
            self.addr_fmt(self.val_addr(fid, val) + i)
        }
    }

    fn emit_inst(&mut self, fid: u32, inst: &IrInst) -> Result<(), String> {
        match inst {
            IrInst::ConstInt { dst, ty, val } => {
                let d = self.val_addr(fid, *dst);
                let sz = type_size(self.program, ty);
                let bits = *val as u64;
                for i in 0..sz {
                    let b = ((bits >> (i * 8)) & 0xFF) as u8;
                    let _ = writeln!(self.asm, "    lda #${b:02X}");
                    let _ = writeln!(self.asm, "    sta {}", self.addr_fmt(d + i));
                }
            }
            IrInst::ConstBool { dst, val } => {
                let d = self.val_addr(fid, *dst);
                let _ = writeln!(self.asm, "    lda #${:02X}", u8::from(*val));
                let _ = writeln!(self.asm, "    sta {}", self.addr_fmt(d));
            }
            IrInst::LoadLocal { dst, slot, ty } => {
                let d = self.val_addr(fid, *dst);
                let s = self.slot_addr(fid, *slot);
                let sz = type_size(self.program, ty);
                self.emit_copy_bytes(d, s, sz);
            }
            IrInst::StoreLocal { slot, val, ty } => {
                let d = self.slot_addr(fid, *slot);
                for i in 0..type_size(self.program, ty) {
                    let _ = writeln!(
                        self.asm,
                        "    lda {}\n    sta {}",
                        self.value_byte(fid, *val, i),
                        self.addr_fmt(d + i)
                    );
                }
            }
            IrInst::AddrLocal { dst, slot } => {
                let d = self.val_addr(fid, *dst);
                let a = self.slot_addr(fid, *slot);
                let _ = writeln!(self.asm, "    lda #${:02X}", (a & 0xFF) as u8);
                let _ = writeln!(self.asm, "    sta {}", self.addr_fmt(d));
                let _ = writeln!(self.asm, "    lda #${:02X}", (a >> 8) as u8);
                let _ = writeln!(self.asm, "    sta {}", self.addr_fmt(d + 1));
            }
            IrInst::AddrGlobal { dst, global } => {
                let d = self.val_addr(fid, *dst);
                match self.layout.global_locs[&(*global as usize)] {
                    GlobalLoc::Ram(a) => {
                        let _ = writeln!(self.asm, "    lda #${:02X}", (a & 0xFF) as u8);
                        let _ = writeln!(self.asm, "    sta {}", self.addr_fmt(d));
                        let _ = writeln!(self.asm, "    lda #${:02X}", (a >> 8) as u8);
                        let _ = writeln!(self.asm, "    sta {}", self.addr_fmt(d + 1));
                    }
                    GlobalLoc::Rom(idx) => {
                        let _ = writeln!(self.asm, "    lda #<__aun_rom_g{idx}");
                        let _ = writeln!(self.asm, "    sta {}", self.addr_fmt(d));
                        let _ = writeln!(self.asm, "    lda #>__aun_rom_g{idx}");
                        let _ = writeln!(self.asm, "    sta {}", self.addr_fmt(d + 1));
                    }
                }
            }
            IrInst::FieldAddr {
                dst,
                base,
                byte_offset,
            } => {
                let d = self.val_addr(fid, *dst);
                let b = self.val_addr(fid, *base);
                if *byte_offset == 0 {
                    self.emit_copy_bytes(d, b, 2);
                } else {
                    let _ = writeln!(self.asm, "    clc");
                    let _ = writeln!(self.asm, "    lda {}", self.addr_fmt(b));
                    let _ = writeln!(self.asm, "    adc #${:02X}", (*byte_offset & 0xFF) as u8);
                    let _ = writeln!(self.asm, "    sta {}", self.addr_fmt(d));
                    let _ = writeln!(self.asm, "    lda {}", self.addr_fmt(b + 1));
                    let _ = writeln!(self.asm, "    adc #${:02X}", (*byte_offset >> 8) as u8);
                    let _ = writeln!(self.asm, "    sta {}", self.addr_fmt(d + 1));
                }
            }
            IrInst::IndexAddr {
                dst,
                base,
                index,
                elem_size,
                ..
            } => {
                let d = self.val_addr(fid, *dst);
                let b = self.val_addr(fid, *base);
                let idx_a = self.val_addr(fid, *index);
                let idx_sz = self
                    .layout
                    .val_sizes
                    .get(&(fid, *index))
                    .copied()
                    .unwrap_or(2);
                // Compute 16-bit offset = zero_extend(index) * elem_size into ZP_TMP0..1.
                self.emit_load_ext16(self.zp(ZP_TMP0), idx_a, idx_sz, false);
                if *elem_size != 1 {
                    if elem_size.is_power_of_two() {
                        let shifts = elem_size.trailing_zeros();
                        for _ in 0..shifts {
                            let _ = writeln!(self.asm, "    asl ${:02X}", ZP_TMP0);
                            let _ = writeln!(self.asm, "    rol ${:02X}", ZP_TMP0 + 1);
                        }
                    } else {
                        let _ = writeln!(self.asm, "    lda #${:02X}", (*elem_size & 0xFF) as u8);
                        let _ = writeln!(self.asm, "    sta ${:02X}", ZP_TMP4);
                        let _ = writeln!(self.asm, "    lda #${:02X}", (*elem_size >> 8) as u8);
                        let _ = writeln!(self.asm, "    sta ${:02X}", ZP_TMP4 + 1);
                        self.used_helpers.insert("mul16");
                        let _ = writeln!(self.asm, "    jsr __aun_mul16");
                        self.emit_copy_bytes(self.zp(ZP_TMP0), self.zp(ZP_RET0), 2);
                    }
                }
                let _ = writeln!(self.asm, "    clc");
                let _ = writeln!(self.asm, "    lda {}", self.addr_fmt(b));
                let _ = writeln!(self.asm, "    adc ${:02X}", ZP_TMP0);
                let _ = writeln!(self.asm, "    sta {}", self.addr_fmt(d));
                let _ = writeln!(self.asm, "    lda {}", self.addr_fmt(b + 1));
                let _ = writeln!(self.asm, "    adc ${:02X}", ZP_TMP0 + 1);
                let _ = writeln!(self.asm, "    sta {}", self.addr_fmt(d + 1));
            }
            IrInst::LoadPtr { addr, ty, .. } | IrInst::StorePtr { addr, ty, .. } => {
                let direct = self.addresses.get(addr).copied();
                if direct.is_none() {
                    self.emit_copy_bytes(self.zp(ZP_PTR0), self.val_addr(fid, *addr), 2);
                }
                for i in 0..type_size(self.program, ty) {
                    let mem = if let Some(a) = direct {
                        a.offset(i).operand(self.layout.zp_base, "")
                    } else {
                        if i > 0 && (i & 0xFF) == 0 {
                            let _ = writeln!(self.asm, "    inc ${:02X}", ZP_PTR0 + 1);
                        }
                        let _ = writeln!(self.asm, "    ldy #${:02X}", i as u8);
                        format!("(${ZP_PTR0:02X}),y")
                    };
                    if let IrInst::LoadPtr { dst, .. } = *inst {
                        let _ = writeln!(
                            self.asm,
                            "    lda {mem}\n    sta {}",
                            self.addr_fmt(self.val_addr(fid, dst) + i)
                        );
                    } else if let IrInst::StorePtr { val, .. } = *inst {
                        let _ = writeln!(
                            self.asm,
                            "    lda {}\n    sta {mem}",
                            self.value_byte(fid, val, i)
                        );
                    }
                }
            }
            IrInst::MakeSlice { dst, ptr, len, .. } => {
                let d = self.val_addr(fid, *dst);
                let p = self.val_addr(fid, *ptr);
                let l = self.val_addr(fid, *len);
                self.emit_copy_bytes(d, p, 2);
                self.emit_copy_bytes(d + 2, l, 2);
            }
            IrInst::SlicePtr { dst, slice, .. } => {
                let d = self.val_addr(fid, *dst);
                let s = self.val_addr(fid, *slice);
                self.emit_copy_bytes(d, s, 2);
            }
            IrInst::SliceLen { dst, slice } => {
                let d = self.val_addr(fid, *dst);
                let s = self.val_addr(fid, *slice);
                self.emit_copy_bytes(d, s + 2, 2);
            }
            IrInst::MemSet { dst_addr, val, len } => {
                let p = self.val_addr(fid, *dst_addr);
                let v = self.val_addr(fid, *val);
                self.emit_copy_bytes(self.zp(ZP_PTR0), p, 2);
                let _ = writeln!(
                    self.asm,
                    "    lda #${:02X}\n    sta ${:02X}",
                    (*len & 0xFF) as u8,
                    ZP_TMP0
                );
                let _ = writeln!(
                    self.asm,
                    "    lda #${:02X}\n    sta ${:02X}",
                    (*len >> 8) as u8,
                    ZP_TMP0 + 1
                );
                let _ = writeln!(self.asm, "    lda {}", self.addr_fmt(v));
                self.used_helpers.insert("memset");
                let _ = writeln!(self.asm, "    jsr __aun_memset");
            }
            IrInst::MemCopy {
                dst_addr,
                src_addr,
                len,
            } => {
                // MIR may already have replaced a counted byte loop with MemCopy.
                if (1..=256).contains(len)
                    && let (Some(src), Some(dst)) =
                        (self.addresses.get(src_addr), self.addresses.get(dst_addr))
                {
                    let src = src.operand(self.layout.zp_base, ",x");
                    let dst = dst.operand(self.layout.zp_base, ",x");
                    let label = self.fresh_lbl("copy");
                    let _ = writeln!(
                        self.asm,
                        "    ldx #$00\n{label}:\n    lda {src}\n    sta {dst}\n    inx"
                    );
                    if *len < 256 {
                        let _ = writeln!(self.asm, "    cpx #${len:02X}");
                    }
                    let _ = writeln!(self.asm, "    bne {label}");
                    return Ok(());
                }
                let dp = self.val_addr(fid, *dst_addr);
                let sp = self.val_addr(fid, *src_addr);
                self.emit_copy_bytes(self.zp(ZP_PTR0), dp, 2);
                self.emit_copy_bytes(self.zp(ZP_PTR1), sp, 2);
                let _ = writeln!(
                    self.asm,
                    "    lda #${:02X}\n    sta ${:02X}",
                    (*len & 0xFF) as u8,
                    ZP_TMP0
                );
                let _ = writeln!(
                    self.asm,
                    "    lda #${:02X}\n    sta ${:02X}",
                    (*len >> 8) as u8,
                    ZP_TMP0 + 1
                );
                self.used_helpers.insert("memcpy");
                let _ = writeln!(self.asm, "    jsr __aun_memcpy");
            }
            IrInst::MemFill {
                dst_addr,
                elem_size,
                count,
            } => {
                if *count > 1 && *elem_size > 0 {
                    let dp = self.val_addr(fid, *dst_addr);
                    let total = (*count - 1) * *elem_size;
                    // Copy elem 0 repeatedly: src = dst, dst = dst + elem_size, len = total.
                    self.emit_copy_bytes(self.zp(ZP_PTR1), dp, 2);
                    let _ = writeln!(self.asm, "    clc");
                    let _ = writeln!(self.asm, "    lda {}", self.addr_fmt(dp));
                    let _ = writeln!(self.asm, "    adc #${:02X}", (*elem_size & 0xFF) as u8);
                    let _ = writeln!(self.asm, "    sta ${:02X}", ZP_PTR0);
                    let _ = writeln!(self.asm, "    lda {}", self.addr_fmt(dp + 1));
                    let _ = writeln!(self.asm, "    adc #${:02X}", (*elem_size >> 8) as u8);
                    let _ = writeln!(self.asm, "    sta ${:02X}", ZP_PTR0 + 1);
                    let _ = writeln!(
                        self.asm,
                        "    lda #${:02X}\n    sta ${:02X}",
                        (total & 0xFF) as u8,
                        ZP_TMP0
                    );
                    let _ = writeln!(
                        self.asm,
                        "    lda #${:02X}\n    sta ${:02X}",
                        (total >> 8) as u8,
                        ZP_TMP0 + 1
                    );
                    self.used_helpers.insert("memcpy");
                    let _ = writeln!(self.asm, "    jsr __aun_memcpy");
                }
            }
            IrInst::UnOp {
                dst, op, ty, val, ..
            } => {
                let d = self.val_addr(fid, *dst);
                let s = self.val_addr(fid, *val);
                let sz = type_size(self.program, ty);
                match op {
                    IrUnOp::Not => {
                        if matches!(ty, IrType::Bool) {
                            let _ = writeln!(self.asm, "    lda {}", self.addr_fmt(s));
                            let _ = writeln!(self.asm, "    eor #$01");
                            let _ = writeln!(self.asm, "    sta {}", self.addr_fmt(d));
                        } else {
                            for i in 0..sz {
                                let _ = writeln!(self.asm, "    lda {}", self.addr_fmt(s + i));
                                let _ = writeln!(self.asm, "    eor #$FF");
                                let _ = writeln!(self.asm, "    sta {}", self.addr_fmt(d + i));
                            }
                        }
                    }
                    IrUnOp::Neg => {
                        let _ = writeln!(self.asm, "    sec");
                        for i in 0..sz {
                            let _ = writeln!(self.asm, "    lda #$00");
                            let _ = writeln!(self.asm, "    sbc {}", self.addr_fmt(s + i));
                            let _ = writeln!(self.asm, "    sta {}", self.addr_fmt(d + i));
                        }
                    }
                }
            }
            IrInst::Cast {
                dst,
                val,
                from_ty,
                to_ty,
            } => {
                let d = self.val_addr(fid, *dst);
                let s = self.val_addr(fid, *val);
                let from_sz = type_size(self.program, from_ty);
                let to_sz = type_size(self.program, to_ty);
                let copy_n = from_sz.min(to_sz);
                self.emit_copy_bytes(d, s, copy_n);
                if to_sz > from_sz {
                    if is_signed_ty(from_ty) {
                        let pos_lbl = self.fresh_lbl("sext_pos");
                        let done_lbl = self.fresh_lbl("sext_done");
                        let _ = writeln!(self.asm, "    lda {}", self.addr_fmt(s + from_sz - 1));
                        let _ = writeln!(self.asm, "    bpl {pos_lbl}");
                        let _ = writeln!(self.asm, "    lda #$FF\n    jmp {done_lbl}");
                        let _ = writeln!(self.asm, "{pos_lbl}:\n    lda #$00");
                        let _ = writeln!(self.asm, "{done_lbl}:");
                        for i in from_sz..to_sz {
                            let _ = writeln!(self.asm, "    sta {}", self.addr_fmt(d + i));
                        }
                    } else {
                        let _ = writeln!(self.asm, "    lda #$00");
                        for i in from_sz..to_sz {
                            let _ = writeln!(self.asm, "    sta {}", self.addr_fmt(d + i));
                        }
                    }
                }
            }
            IrInst::FixedInt {
                dst,
                val,
                base,
                frac_bits,
            } => {
                let d = self.val_addr(fid, *dst);
                let s = self.val_addr(fid, *val);
                let sz = type_size(self.program, &IrType::Int(*base));
                self.emit_copy_bytes(d, s, sz);
                for _ in 0..*frac_bits {
                    if base.is_signed() {
                        let _ = writeln!(self.asm, "    lda {}", self.addr_fmt(d + sz - 1));
                        let _ = writeln!(self.asm, "    asl a");
                        for i in (0..sz).rev() {
                            let _ = writeln!(self.asm, "    ror {}", self.addr_fmt(d + i));
                        }
                    } else {
                        let _ = writeln!(self.asm, "    clc");
                        for i in (0..sz).rev() {
                            let _ = writeln!(self.asm, "    ror {}", self.addr_fmt(d + i));
                        }
                    }
                }
            }
            IrInst::BinOp {
                dst,
                op,
                ty,
                lhs,
                rhs,
                ..
            } => {
                self.emit_binop(fid, *dst, *op, ty, *lhs, *rhs)?;
            }
            IrInst::Call {
                dst, func, args, ..
            } => {
                let callee = &self.program.functions[*func as usize];
                for (i, &arg_v) in args.iter().enumerate() {
                    let param_slot = i as SlotId;
                    let param_sz = type_size(self.program, &callee.locals[i].ty);
                    let dst_a = self.slot_addr(*func, param_slot);
                    let src_a = self.val_addr(fid, arg_v);
                    self.emit_copy_bytes(dst_a, src_a, param_sz);
                }
                let target = fn_label(self.program, *func);
                let _ = writeln!(self.asm, "    jsr {target}");
                if let Some(d_val) = dst {
                    let ret_sz = type_size(self.program, &callee.ret_ty).max(1);
                    let d_addr = self.val_addr(fid, *d_val);
                    let src_a = if ret_sz <= 4 {
                        self.zp(ZP_RET0)
                    } else {
                        self.layout.ret_buf_addr
                    };
                    self.emit_copy_bytes(d_addr, src_a, ret_sz);
                }
            }
            IrInst::StateTag {
                dst,
                machine_addr,
                machine_id,
            } => {
                let mdef = &self.program.machines[*machine_id as usize];
                let d = self.val_addr(fid, *dst);
                let p = self.val_addr(fid, *machine_addr);
                self.emit_copy_bytes(self.zp(ZP_PTR0), p, 2);
                let _ = writeln!(self.asm, "    ldy #${:02X}", mdef.tag_offset as u8);
                let _ = writeln!(self.asm, "    lda (${:02X}),y", ZP_PTR0);
                let _ = writeln!(self.asm, "    sta {}", self.addr_fmt(d));
            }
            IrInst::StateTransition {
                machine_addr,
                machine_id,
                to_state,
                field_vals,
                ..
            } => {
                let mdef = &self.program.machines[*machine_id as usize];
                let target_leaf = mdef.resolve_to_leaf(*to_state);
                let p = self.val_addr(fid, *machine_addr);
                // Store 2-byte state tag (leaf_id, 0) at mdef.tag_offset.
                self.emit_copy_bytes(self.zp(ZP_PTR0), p, 2);
                let _ = writeln!(self.asm, "    ldy #${:02X}", mdef.tag_offset as u8);
                let _ = writeln!(self.asm, "    lda #${:02X}", target_leaf);
                let _ = writeln!(self.asm, "    sta (${:02X}),y", ZP_PTR0);
                let _ = writeln!(
                    self.asm,
                    "    iny\n    lda #$00\n    sta (${:02X}),y",
                    ZP_PTR0
                );
                // Store payload fields starting at mdef.payload_offset + rel_offset.
                for (rel_off, fval, fty) in field_vals {
                    let fsz = type_size(self.program, fty);
                    let fv_addr = self.val_addr(fid, *fval);
                    let payload_off = mdef.payload_offset + *rel_off;
                    for i in 0..fsz {
                        let _ = writeln!(self.asm, "    ldy #${:02X}", (payload_off + i) as u8);
                        let _ = writeln!(self.asm, "    lda {}", self.addr_fmt(fv_addr + i));
                        let _ = writeln!(self.asm, "    sta (${:02X}),y", ZP_PTR0);
                    }
                }
            }
            IrInst::StateDispatch {
                dst,
                machine_addr,
                machine_id,
                method,
                args,
            } => {
                let m = &self.program.machines[*machine_id as usize];
                let p = self.val_addr(fid, *machine_addr);
                let done_lbl = self.fresh_lbl("sdisp_done");
                self.emit_copy_bytes(self.zp(ZP_PTR0), p, 2);
                let _ = writeln!(self.asm, "    ldy #${:02X}", m.tag_offset as u8);
                let _ = writeln!(self.asm, "    lda (${:02X}),y", ZP_PTR0);
                let _ = writeln!(self.asm, "    sta ${:02X}", ZP_TMP4);

                for st in &m.states {
                    let Some((_, target_fid)) = st
                        .methods
                        .iter()
                        .find(|(n, _)| n.as_str() == method.as_str())
                    else {
                        continue;
                    };
                    let match_lbl = self.fresh_lbl("sdisp_hit");
                    let next_lbl = self.fresh_lbl("sdisp_next");
                    let _ = writeln!(self.asm, "    lda ${:02X}", ZP_TMP4);
                    let _ = writeln!(self.asm, "    cmp #${:02X}", st.id);
                    let _ = writeln!(self.asm, "    beq {match_lbl}");
                    let _ = writeln!(self.asm, "    jmp {next_lbl}");
                    let _ = writeln!(self.asm, "{match_lbl}:");
                    // Pass self (machine_addr) as arg 0, then remaining args.
                    let callee = &self.program.functions[*target_fid as usize];
                    let self_dst = self.slot_addr(*target_fid, 0);
                    self.emit_copy_bytes(self_dst, p, 2);
                    for (i, &arg_v) in args.iter().enumerate() {
                        let slot = (i + 1) as SlotId;
                        let psz = type_size(self.program, &callee.locals[slot as usize].ty);
                        let dst_a = self.slot_addr(*target_fid, slot);
                        let src_a = self.val_addr(fid, arg_v);
                        self.emit_copy_bytes(dst_a, src_a, psz);
                    }
                    let t_lbl = fn_label(self.program, *target_fid);
                    let _ = writeln!(self.asm, "    jsr {t_lbl}");
                    if let Some(d_val) = dst {
                        let ret_sz = type_size(self.program, &callee.ret_ty).max(1);
                        let d_addr = self.val_addr(fid, *d_val);
                        let src_a = if ret_sz <= 4 {
                            self.zp(ZP_RET0)
                        } else {
                            self.layout.ret_buf_addr
                        };
                        self.emit_copy_bytes(d_addr, src_a, ret_sz);
                    }
                    let _ = writeln!(self.asm, "    jmp {done_lbl}");
                    let _ = writeln!(self.asm, "{next_lbl}:");
                }
                let _ = writeln!(self.asm, "{done_lbl}:");
            }
            IrInst::CriticalEnter => {
                let _ = writeln!(self.asm, "    sei");
            }
            IrInst::CriticalExit => {
                let _ = writeln!(self.asm, "    cli");
            }
            IrInst::BankEnter {
                group,
                banks,
                needs_di,
            } => {
                if *needs_di {
                    let _ = writeln!(self.asm, "    sei");
                }
                self.emit_bank_switch(group, banks)?;
            }
            IrInst::BankExit {
                group,
                restore_banks,
                restore_ei,
            } => {
                self.emit_bank_switch(group, restore_banks)?;
                if *restore_ei {
                    let _ = writeln!(self.asm, "    cli");
                }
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
                        "aun-6502: InlineAsm register inputs/outputs are not yet supported"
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
                let ok_lbl = self.fresh_lbl("chk_ok");
                let _ = writeln!(self.asm, "    lda {}", self.addr_fmt(c));
                let _ = writeln!(self.asm, "    bne {ok_lbl}");
                let _ = writeln!(self.asm, "    jmp __aun_halt");
                let _ = writeln!(self.asm, "{ok_lbl}:");
            }
            IrInst::Panic { .. } => {
                let _ = writeln!(self.asm, "    jmp __aun_halt");
            }
            IrInst::PortOut { .. }
            | IrInst::PortIn { .. }
            | IrInst::PortBitOut { .. }
            | IrInst::PortBitIn { .. } => {
                return Err(
                    "6502 uses memory-mapped I/O (`volatile static mut @ 0xXXXX`), not port I/O"
                        .to_string(),
                );
            }
            other => {
                return Err(format!("aun-6502: unsupported IR instruction `{other:?}`"));
            }
        }
        Ok(())
    }

    fn emit_bank_switch(&mut self, group_name: &str, banks: &[String]) -> Result<(), String> {
        let Some(target) = &self.program.target else {
            return Ok(());
        };
        let Some(bg) = target.bank_groups.iter().find(|g| g.name == group_name) else {
            return Ok(());
        };
        let Some((_, ops)) = bg.switches.iter().find(|(combo, _)| combo == banks) else {
            return Ok(());
        };
        // On 6502/NES mappers, bank switch specs can write constant values to mapper addresses
        // (encoded via inline asm or fixed-address writes).
        for op in ops {
            let _ = writeln!(
                self.asm,
                "    ; bank switch {group_name} -> {banks:?} (0x{:02X}: {})",
                op.port, op.val_expr
            );
        }
        Ok(())
    }

    fn rhs_op(&self, r: u16, rhs_const: Option<u64>, i: u16) -> String {
        if let Some(c) = rhs_const {
            format!("#${:02X}", (c >> (i * 8)) as u8)
        } else {
            self.addr_fmt(r + i)
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_fused_branch(
        &mut self,
        fid: u32,
        fn_lbl: &str,
        op: IrBinOp,
        ty: &IrType,
        lhs: ValueId,
        rhs: ValueId,
        then_bb: u32,
        else_bb: u32,
        next_bb: Option<u32>,
    ) {
        let mut l = lhs;
        let mut r = rhs;
        let lhs_c = self.fn_consts.get(&lhs).map(|&(c, _)| c);
        let rhs_c = self.fn_consts.get(&rhs).map(|&(c, _)| c);
        let sz = type_size(self.program, ty);
        let signed = is_signed_ty(ty);

        match op {
            IrBinOp::Eq | IrBinOp::Ne => {
                if rhs_c.is_none() && lhs_c.is_some() {
                    std::mem::swap(&mut l, &mut r);
                }
                let ne_lbl = self.fresh_lbl("br_ne");
                for i in 0..sz {
                    let _ = writeln!(
                        self.asm,
                        "    lda {}",
                        self.addr_fmt(self.val_addr(fid, l) + i)
                    );
                    let _ = writeln!(self.asm, "    cmp {}", self.value_byte(fid, r, i));
                    let _ = writeln!(self.asm, "    bne {ne_lbl}");
                }
                let (eq_bb, ne_bb) = if op == IrBinOp::Eq {
                    (then_bb, else_bb)
                } else {
                    (else_bb, then_bb)
                };
                let _ = writeln!(self.asm, "    jmp {fn_lbl}_bb{eq_bb}");
                let _ = writeln!(self.asm, "{ne_lbl}:");
                if next_bb != Some(ne_bb) {
                    let _ = writeln!(self.asm, "    jmp {fn_lbl}_bb{ne_bb}");
                }
            }
            IrBinOp::Lt | IrBinOp::Ge | IrBinOp::Gt | IrBinOp::Le => {
                let (a, b, invert) = match op {
                    IrBinOp::Lt => (l, r, false),
                    IrBinOp::Ge => (l, r, true),
                    IrBinOp::Gt => (r, l, false),
                    IrBinOp::Le => (r, l, true),
                    _ => unreachable!(),
                };
                let lt_lbl = self.fresh_lbl("br_lt");
                let _ = writeln!(self.asm, "    sec");
                for i in 0..sz {
                    let _ = writeln!(
                        self.asm,
                        "    lda {}",
                        self.addr_fmt(self.val_addr(fid, a) + i)
                    );
                    let _ = writeln!(self.asm, "    sbc {}", self.value_byte(fid, b, i));
                }
                if signed {
                    let no_ov = self.fresh_lbl("br_nv");
                    let _ = writeln!(self.asm, "    bvc {no_ov}");
                    let _ = writeln!(self.asm, "    eor #$80");
                    let _ = writeln!(self.asm, "{no_ov}:");
                    let _ = writeln!(self.asm, "    bmi {lt_lbl}");
                } else {
                    let _ = writeln!(self.asm, "    bcc {lt_lbl}");
                }
                let (false_bb, true_bb) = if invert {
                    (then_bb, else_bb)
                } else {
                    (else_bb, then_bb)
                };
                let _ = writeln!(self.asm, "    jmp {fn_lbl}_bb{false_bb}");
                let _ = writeln!(self.asm, "{lt_lbl}:");
                if next_bb != Some(true_bb) {
                    let _ = writeln!(self.asm, "    jmp {fn_lbl}_bb{true_bb}");
                }
            }
            _ => unreachable!(),
        }
    }

    fn emit_binop(
        &mut self,
        fid: u32,
        dst: ValueId,
        op: IrBinOp,
        ty: &IrType,
        lhs: ValueId,
        rhs: ValueId,
    ) -> Result<(), String> {
        let d = self.val_addr(fid, dst);
        let mut l = lhs;
        let mut r = rhs;
        let mut lhs_c = self.fn_consts.get(&lhs).map(|&(c, _)| c);
        let mut rhs_c = self.fn_consts.get(&rhs).map(|&(c, _)| c);
        let sz = type_size(self.program, ty);
        let signed = is_signed_ty(ty);

        if matches!(
            op,
            IrBinOp::Add
                | IrBinOp::BitAnd
                | IrBinOp::BitOr
                | IrBinOp::BitXor
                | IrBinOp::Eq
                | IrBinOp::Ne
        ) && rhs_c.is_none()
            && lhs_c.is_some()
        {
            std::mem::swap(&mut l, &mut r);
            std::mem::swap(&mut lhs_c, &mut rhs_c);
        }

        let l = self.val_addr(fid, l);
        if matches!(op, IrBinOp::Shl | IrBinOp::Shr)
            && let Some(n) = rhs_c
        {
            if sz == 1 && (op == IrBinOp::Shl || !signed) {
                let _ = writeln!(self.asm, "    lda {}", self.addr_fmt(l));
                let shift = if op == IrBinOp::Shl { "asl" } else { "lsr" };
                if n >= 8 {
                    let _ = writeln!(self.asm, "    lda #$00");
                } else if n == 7 {
                    let seq = if op == IrBinOp::Shl {
                        "lsr a\n    lda #$00\n    ror a"
                    } else {
                        "asl a\n    lda #$00\n    rol a"
                    };
                    let _ = writeln!(self.asm, "    {seq}");
                } else {
                    for _ in 0..n {
                        let _ = writeln!(self.asm, "    {shift} a");
                    }
                }
                let _ = writeln!(self.asm, "    sta {}", self.addr_fmt(d));
                return Ok(());
            }
            if sz == 2 && (6..=8).contains(&n) && (op == IrBinOp::Shl || !signed) {
                let (src, dst, zero) = if op == IrBinOp::Shl {
                    (l, d + 1, d)
                } else {
                    (l + 1, d, d + 1)
                };
                self.emit_copy_bytes(dst, src, 1);
                let _ = writeln!(self.asm, "    lda #$00\n    sta {}", self.addr_fmt(zero));
                // Start with a byte shift, then rotate back through the
                // discarded byte to recover the remaining one or two bits.
                if n < 8 {
                    let (discard, shift, rotate) = if op == IrBinOp::Shl {
                        (l + 1, "lsr", "ror")
                    } else {
                        (l, "asl", "rol")
                    };
                    let _ = writeln!(self.asm, "    lda {}", self.addr_fmt(discard));
                    for _ in n..8 {
                        let _ = writeln!(
                            self.asm,
                            "    {shift} a\n    {rotate} {}\n    {rotate} {}",
                            self.addr_fmt(dst),
                            self.addr_fmt(zero)
                        );
                    }
                }
                return Ok(());
            }
        }

        match op {
            IrBinOp::Add => {
                let _ = writeln!(self.asm, "    clc");
                for i in 0..sz {
                    let _ = writeln!(self.asm, "    lda {}", self.addr_fmt(l + i));
                    let _ = writeln!(self.asm, "    adc {}", self.value_byte(fid, r, i));
                    let _ = writeln!(self.asm, "    sta {}", self.addr_fmt(d + i));
                }
            }
            IrBinOp::Sub => {
                let _ = writeln!(self.asm, "    sec");
                for i in 0..sz {
                    let _ = writeln!(self.asm, "    lda {}", self.addr_fmt(l + i));
                    let _ = writeln!(self.asm, "    sbc {}", self.value_byte(fid, r, i));
                    let _ = writeln!(self.asm, "    sta {}", self.addr_fmt(d + i));
                }
            }
            IrBinOp::BitAnd => {
                for i in 0..sz {
                    let _ = writeln!(self.asm, "    lda {}", self.addr_fmt(l + i));
                    let _ = writeln!(self.asm, "    and {}", self.value_byte(fid, r, i));
                    let _ = writeln!(self.asm, "    sta {}", self.addr_fmt(d + i));
                }
            }
            IrBinOp::BitOr => {
                for i in 0..sz {
                    let _ = writeln!(self.asm, "    lda {}", self.addr_fmt(l + i));
                    let _ = writeln!(self.asm, "    ora {}", self.value_byte(fid, r, i));
                    let _ = writeln!(self.asm, "    sta {}", self.addr_fmt(d + i));
                }
            }
            IrBinOp::BitXor => {
                for i in 0..sz {
                    let _ = writeln!(self.asm, "    lda {}", self.addr_fmt(l + i));
                    let _ = writeln!(self.asm, "    eor {}", self.value_byte(fid, r, i));
                    let _ = writeln!(self.asm, "    sta {}", self.addr_fmt(d + i));
                }
            }
            IrBinOp::Shl => {
                self.emit_copy_bytes(d, l, sz);
                if let Some(cnt) = rhs_c.filter(|&c| (0..=3).contains(&c) && (c == 0 || sz <= 2)) {
                    for _ in 0..cnt {
                        let _ = writeln!(self.asm, "    asl {}", self.addr_fmt(d));
                        for i in 1..sz {
                            let _ = writeln!(self.asm, "    rol {}", self.addr_fmt(d + i));
                        }
                    }
                } else {
                    let loop_lbl = self.fresh_lbl("shl");
                    let done_lbl = self.fresh_lbl("shl_done");
                    let _ = writeln!(self.asm, "    ldx {}", self.addr_fmt(self.val_addr(fid, r)));
                    let _ = writeln!(self.asm, "    beq {done_lbl}");
                    let _ = writeln!(self.asm, "{loop_lbl}:");
                    let _ = writeln!(self.asm, "    asl {}", self.addr_fmt(d));
                    for i in 1..sz {
                        let _ = writeln!(self.asm, "    rol {}", self.addr_fmt(d + i));
                    }
                    let _ = writeln!(self.asm, "    dex\n    bne {loop_lbl}");
                    let _ = writeln!(self.asm, "{done_lbl}:");
                }
            }
            IrBinOp::Shr => {
                self.emit_copy_bytes(d, l, sz);
                if let Some(cnt) = rhs_c.filter(|&c| (0..=3).contains(&c) && (c == 0 || sz <= 2)) {
                    for _ in 0..cnt {
                        if signed {
                            let _ = writeln!(self.asm, "    lda {}", self.addr_fmt(d + sz - 1));
                            let _ = writeln!(self.asm, "    asl a");
                            for i in (0..sz).rev() {
                                let _ = writeln!(self.asm, "    ror {}", self.addr_fmt(d + i));
                            }
                        } else {
                            let _ = writeln!(self.asm, "    lsr {}", self.addr_fmt(d + sz - 1));
                            for i in (0..sz - 1).rev() {
                                let _ = writeln!(self.asm, "    ror {}", self.addr_fmt(d + i));
                            }
                        }
                    }
                } else {
                    let loop_lbl = self.fresh_lbl("shr");
                    let done_lbl = self.fresh_lbl("shr_done");
                    let _ = writeln!(self.asm, "    ldx {}", self.addr_fmt(self.val_addr(fid, r)));
                    let _ = writeln!(self.asm, "    beq {done_lbl}");
                    let _ = writeln!(self.asm, "{loop_lbl}:");
                    if signed {
                        let _ = writeln!(self.asm, "    lda {}", self.addr_fmt(d + sz - 1));
                        let _ = writeln!(self.asm, "    asl a");
                        for i in (0..sz).rev() {
                            let _ = writeln!(self.asm, "    ror {}", self.addr_fmt(d + i));
                        }
                    } else {
                        let _ = writeln!(self.asm, "    lsr {}", self.addr_fmt(d + sz - 1));
                        for i in (0..sz - 1).rev() {
                            let _ = writeln!(self.asm, "    ror {}", self.addr_fmt(d + i));
                        }
                    }
                    let _ = writeln!(self.asm, "    dex\n    bne {loop_lbl}");
                    let _ = writeln!(self.asm, "{done_lbl}:");
                }
            }
            IrBinOp::Mul => {
                if sz <= 2 {
                    self.emit_load_ext16(self.zp(ZP_TMP0), l, sz, false);
                    self.emit_load_ext16(self.zp(ZP_TMP4), self.val_addr(fid, r), sz, false);
                    self.used_helpers.insert("mul16");
                    let _ = writeln!(self.asm, "    jsr __aun_mul16");
                    self.emit_copy_bytes(d, self.zp(ZP_RET0), sz);
                } else {
                    self.emit_copy_bytes(self.zp(ZP_TMP0), l, 4);
                    self.emit_copy_bytes(self.zp(ZP_TMP4), self.val_addr(fid, r), 4);
                    self.used_helpers.insert("mul32");
                    let _ = writeln!(self.asm, "    jsr __aun_mul32");
                    self.emit_copy_bytes(d, self.zp(ZP_RET0), 4);
                }
            }
            IrBinOp::Div | IrBinOp::Rem => {
                if sz <= 2 && !signed {
                    self.emit_load_ext16(self.zp(ZP_TMP0), l, sz, false);
                    self.emit_load_ext16(self.zp(ZP_TMP4), self.val_addr(fid, r), sz, false);
                    self.used_helpers.insert("udiv16");
                    let _ = writeln!(self.asm, "    jsr __aun_udiv16");
                    if op == IrBinOp::Div {
                        self.emit_copy_bytes(d, self.zp(ZP_RET0), sz);
                    } else {
                        self.emit_copy_bytes(d, self.zp(ZP_RET0 + 2), sz);
                    }
                } else {
                    return Err(format!(
                        "aun-6502: signed/32-bit {:?} not yet implemented",
                        op
                    ));
                }
            }
            IrBinOp::Eq | IrBinOp::Ne => {
                let ne_lbl = self.fresh_lbl("cmp_ne");
                let done_lbl = self.fresh_lbl("cmp_done");
                for i in 0..sz {
                    let _ = writeln!(self.asm, "    lda {}", self.addr_fmt(l + i));
                    let _ = writeln!(self.asm, "    cmp {}", self.value_byte(fid, r, i));
                    let _ = writeln!(self.asm, "    bne {ne_lbl}");
                }
                let eq_val = u8::from(op == IrBinOp::Eq);
                let ne_val = 1 - eq_val;
                let _ = writeln!(self.asm, "    lda #${eq_val:02X}\n    jmp {done_lbl}");
                let _ = writeln!(self.asm, "{ne_lbl}:\n    lda #${ne_val:02X}");
                let _ = writeln!(self.asm, "{done_lbl}:\n    sta {}", self.addr_fmt(d));
            }
            IrBinOp::Lt | IrBinOp::Ge => {
                self.emit_cmp_lt(
                    d,
                    l,
                    self.val_addr(fid, r),
                    rhs_c,
                    sz,
                    signed,
                    op == IrBinOp::Ge,
                );
            }
            IrBinOp::Gt | IrBinOp::Le => {
                // `l > r` is `r < l`; `l <= r` is `!(r < l)`.
                self.emit_cmp_lt(
                    d,
                    self.val_addr(fid, r),
                    l,
                    lhs_c,
                    sz,
                    signed,
                    op == IrBinOp::Le,
                );
            }
            IrBinOp::MulFixedTrunc => {
                return Err("aun-6502: MulFixedTrunc not yet implemented".to_string());
            }
        }
        Ok(())
    }

    fn emit_load_ext16(&mut self, dst: u16, src: u16, sz: u16, _signed: bool) {
        self.emit_copy_bytes(dst, src, sz.min(2));
        if sz == 1 {
            let _ = writeln!(self.asm, "    lda #$00");
            let _ = writeln!(self.asm, "    sta {}", self.addr_fmt(dst + 1));
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_cmp_lt(
        &mut self,
        dst: u16,
        l: u16,
        r: u16,
        rhs_const: Option<u64>,
        sz: u16,
        signed: bool,
        invert: bool,
    ) {
        let true_lbl = self.fresh_lbl("lt_t");
        let done_lbl = self.fresh_lbl("lt_d");
        let _ = writeln!(self.asm, "    sec");
        for i in 0..sz {
            let _ = writeln!(self.asm, "    lda {}", self.addr_fmt(l + i));
            let _ = writeln!(self.asm, "    sbc {}", self.rhs_op(r, rhs_const, i));
        }
        if signed {
            let no_ov = self.fresh_lbl("lt_nv");
            let _ = writeln!(self.asm, "    bvc {no_ov}");
            let _ = writeln!(self.asm, "    eor #$80");
            let _ = writeln!(self.asm, "{no_ov}:");
            let _ = writeln!(self.asm, "    bmi {true_lbl}");
        } else {
            let _ = writeln!(self.asm, "    bcc {true_lbl}");
        }
        let false_val = u8::from(invert);
        let true_val = 1 - false_val;
        let _ = writeln!(self.asm, "    lda #${false_val:02X}\n    jmp {done_lbl}");
        let _ = writeln!(self.asm, "{true_lbl}:\n    lda #${true_val:02X}");
        let _ = writeln!(self.asm, "{done_lbl}:\n    sta {}", self.addr_fmt(dst));
    }

    fn emit_runtime_helpers(&mut self) {
        if self.used_helpers.contains("memset") {
            // A = fill byte, ZP_PTR0 = dst, ZP_TMP0..1 = len.
            let _ = writeln!(
                self.asm,
                "__aun_memset:\n\
                    sta ${tmp2:02X}\n\
                    ldy #$00\n\
                    ldx ${len_hi:02X}\n\
                    beq __aun_memset_rem\n\
                __aun_memset_pg:\n\
                    lda ${tmp2:02X}\n\
                    sta (${ptr0:02X}),y\n\
                    iny\n\
                    bne __aun_memset_pg\n\
                    inc ${ptr0_hi:02X}\n\
                    dex\n\
                    bne __aun_memset_pg\n\
                __aun_memset_rem:\n\
                    ldx ${len_lo:02X}\n\
                    beq __aun_memset_done\n\
                    lda ${tmp2:02X}\n\
                __aun_memset_rloop:\n\
                    sta (${ptr0:02X}),y\n\
                    iny\n\
                    dex\n\
                    bne __aun_memset_rloop\n\
                __aun_memset_done:\n\
                    rts",
                tmp2 = ZP_TMP0 + 2,
                len_lo = ZP_TMP0,
                len_hi = ZP_TMP0 + 1,
                ptr0 = ZP_PTR0,
                ptr0_hi = ZP_PTR0 + 1,
            );
        }

        if self.used_helpers.contains("memcpy") {
            // ZP_PTR0 = dst, ZP_PTR1 = src, ZP_TMP0..1 = len.
            let _ = writeln!(
                self.asm,
                "__aun_memcpy:\n\
                    ldy #$00\n\
                    ldx ${len_hi:02X}\n\
                    beq __aun_memcpy_rem\n\
                __aun_memcpy_pg:\n\
                    lda (${ptr1:02X}),y\n\
                    sta (${ptr0:02X}),y\n\
                    iny\n\
                    bne __aun_memcpy_pg\n\
                    inc ${ptr0_hi:02X}\n\
                    inc ${ptr1_hi:02X}\n\
                    dex\n\
                    bne __aun_memcpy_pg\n\
                __aun_memcpy_rem:\n\
                    ldx ${len_lo:02X}\n\
                    beq __aun_memcpy_done\n\
                __aun_memcpy_rloop:\n\
                    lda (${ptr1:02X}),y\n\
                    sta (${ptr0:02X}),y\n\
                    iny\n\
                    dex\n\
                    bne __aun_memcpy_rloop\n\
                __aun_memcpy_done:\n\
                    rts",
                len_lo = ZP_TMP0,
                len_hi = ZP_TMP0 + 1,
                ptr0 = ZP_PTR0,
                ptr0_hi = ZP_PTR0 + 1,
                ptr1 = ZP_PTR1,
                ptr1_hi = ZP_PTR1 + 1,
            );
        }

        if self.used_helpers.contains("mul16") {
            // ZP_TMP0..1 * ZP_TMP4..5 -> ZP_RET0..1 (16-bit product).
            let _ = writeln!(
                self.asm,
                "__aun_mul16:\n\
                    lda #$00\n\
                    sta ${r0:02X}\n\
                    sta ${r1:02X}\n\
                    ldx #$10\n\
                __aun_mul16_loop:\n\
                    lsr ${a1:02X}\n\
                    ror ${a0:02X}\n\
                    bcc __aun_mul16_skip\n\
                    clc\n\
                    lda ${r0:02X}\n\
                    adc ${b0:02X}\n\
                    sta ${r0:02X}\n\
                    lda ${r1:02X}\n\
                    adc ${b1:02X}\n\
                    sta ${r1:02X}\n\
                __aun_mul16_skip:\n\
                    asl ${b0:02X}\n\
                    rol ${b1:02X}\n\
                    dex\n\
                    bne __aun_mul16_loop\n\
                    rts",
                a0 = ZP_TMP0,
                a1 = ZP_TMP0 + 1,
                b0 = ZP_TMP4,
                b1 = ZP_TMP4 + 1,
                r0 = ZP_RET0,
                r1 = ZP_RET0 + 1,
            );
        }

        if self.used_helpers.contains("udiv16") {
            // ZP_TMP0..1 / ZP_TMP4..5 -> ZP_RET0..1 (quotient), ZP_RET0+2..3 (remainder).
            let _ = writeln!(
                self.asm,
                "__aun_udiv16:\n\
                    lda ${a0:02X}\n\
                    sta ${q0:02X}\n\
                    lda ${a1:02X}\n\
                    sta ${q1:02X}\n\
                    lda #$00\n\
                    sta ${rem0:02X}\n\
                    sta ${rem1:02X}\n\
                    ldx #$10\n\
                __aun_udiv16_loop:\n\
                    asl ${q0:02X}\n\
                    rol ${q1:02X}\n\
                    rol ${rem0:02X}\n\
                    rol ${rem1:02X}\n\
                    sec\n\
                    lda ${rem0:02X}\n\
                    sbc ${d0:02X}\n\
                    tay\n\
                    lda ${rem1:02X}\n\
                    sbc ${d1:02X}\n\
                    bcc __aun_udiv16_skip\n\
                    sta ${rem1:02X}\n\
                    sty ${rem0:02X}\n\
                    inc ${q0:02X}\n\
                __aun_udiv16_skip:\n\
                    dex\n\
                    bne __aun_udiv16_loop\n\
                    rts",
                a0 = ZP_TMP0,
                a1 = ZP_TMP0 + 1,
                d0 = ZP_TMP4,
                d1 = ZP_TMP4 + 1,
                q0 = ZP_RET0,
                q1 = ZP_RET0 + 1,
                rem0 = ZP_RET0 + 2,
                rem1 = ZP_RET0 + 3,
            );
        }

        if self.used_helpers.contains("mul32") {
            // ZP_TMP0..3 * ZP_TMP4..7 -> ZP_RET0..3.
            let _ = writeln!(
                self.asm,
                "__aun_mul32:\n\
                    lda #$00\n\
                    sta ${r0:02X}\n\
                    sta ${r1:02X}\n\
                    sta ${r2:02X}\n\
                    sta ${r3:02X}\n\
                    ldx #$20\n\
                __aun_mul32_loop:\n\
                    lsr ${a3:02X}\n\
                    ror ${a2:02X}\n\
                    ror ${a1:02X}\n\
                    ror ${a0:02X}\n\
                    bcc __aun_mul32_skip\n\
                    clc\n\
                    lda ${r0:02X}\n\
                    adc ${b0:02X}\n\
                    sta ${r0:02X}\n\
                    lda ${r1:02X}\n\
                    adc ${b1:02X}\n\
                    sta ${r1:02X}\n\
                    lda ${r2:02X}\n\
                    adc ${b2:02X}\n\
                    sta ${r2:02X}\n\
                    lda ${r3:02X}\n\
                    adc ${b3:02X}\n\
                    sta ${r3:02X}\n\
                __aun_mul32_skip:\n\
                    asl ${b0:02X}\n\
                    rol ${b1:02X}\n\
                    rol ${b2:02X}\n\
                    rol ${b3:02X}\n\
                    dex\n\
                    bne __aun_mul32_loop\n\
                    rts",
                a0 = ZP_TMP0,
                a1 = ZP_TMP0 + 1,
                a2 = ZP_TMP0 + 2,
                a3 = ZP_TMP0 + 3,
                b0 = ZP_TMP4,
                b1 = ZP_TMP4 + 1,
                b2 = ZP_TMP4 + 2,
                b3 = ZP_TMP4 + 3,
                r0 = ZP_RET0,
                r1 = ZP_RET0 + 1,
                r2 = ZP_RET0 + 2,
                r3 = ZP_RET0 + 3,
            );
        }
    }
}

fn prepare_mos6502_mir(program: &IrProgram, opts: &CompileOptions) -> aun_ir::pipeline::PreparedIr {
    let prep = aun_ir::pipeline::PrepareOptions::from_checks(
        opts.release,
        opts.check_overflow,
        opts.check_bounds,
        opts.check_transitions,
        opts.check_bank,
        opts.check_asserts,
        opts.check_range,
    );
    aun_ir::pipeline::prepare(program, TargetArch::Mos6502, &prep)
}

pub fn compile(program: &IrProgram, opts: CompileOptions) -> Result<Mos6502Output, String> {
    let prog = prepare_mos6502_mir(program, &opts);
    let layout = compute_layout(&prog, opts.code_origin)?;
    let mut cg = Codegen::new(&prog, &layout, &opts);
    cg.emit_program()?;
    let assembled = assemble_mos6502(
        &cg.asm,
        layout.code_origin,
        layout.code_end,
        opts.chr_rom.as_deref(),
        opts.nes_header.as_ref(),
        opts.pce_header.as_ref(),
    )?;
    Ok(Mos6502Output {
        variant: layout.variant,
        resident_bin: assembled.bin,
        elf_bytes: assembled.elf_bytes,
        nes_rom: assembled.nes_rom,
        pce_rom: assembled.pce_rom,
        asm_listing: cg.asm,
        symbols: assembled.symbols,
        zp_bytes: layout.zp_used_end,
        ram_bytes: layout.ram_used_end.saturating_sub(layout.ram_start),
        max_stack_bytes: layout.max_stack_bytes,
    })
}
