//! LIR dense dispatch-chain compression into Z80 jump tables (`__aun_jtbl_dispatch`).
//!
//! Converts consecutive `cp #imm; jr/jp z, target` dispatch chains of >= 5 dense cases
//! into O(1) bounds-checked jump-table lookups (`sub #min; cp #span; jp nc, default;
//! ld hl, #table; jp __aun_jtbl_dispatch`), verifying register/flag deadness before
//! transforming.

use crate::analysis::z80_sym;
use crate::lir::{AluOp8, Cond, FlagSet, LirInst, LirItem, Op8, Reg8, Reg16, RegSet, SymExpr};
use aun_ir::{IrProgram, IrType};
use std::collections::{BTreeMap, HashMap, HashSet};

#[derive(Clone, Copy, Default, PartialEq, Eq, Hash)]
struct RegState {
    a: bool,
    d: bool,
    e: bool,
    h: bool,
    l: bool,
    z_flags: bool, // Z, S, P/V
    c_flag: bool,  // C
}

impl RegState {
    fn bits(self) -> u8 {
        u8::from(self.a)
            | (u8::from(self.d) << 1)
            | (u8::from(self.e) << 2)
            | (u8::from(self.h) << 3)
            | (u8::from(self.l) << 4)
            | (u8::from(self.z_flags) << 5)
            | (u8::from(self.c_flag) << 6)
    }

    fn all_done(self) -> bool {
        self.a && self.d && self.e && self.h && self.l && self.z_flags && self.c_flag
    }

    fn kill_reg8(&mut self, r: Reg8) {
        match r {
            Reg8::A => self.a = true,
            Reg8::D => self.d = true,
            Reg8::E => self.e = true,
            Reg8::H => self.h = true,
            Reg8::L => self.l = true,
            Reg8::B | Reg8::C => {}
        }
    }

    fn kill_reg16(&mut self, r: Reg16) {
        match r {
            Reg16::DE => {
                self.d = true;
                self.e = true;
            }
            Reg16::HL => {
                self.h = true;
                self.l = true;
            }
            Reg16::AF => {
                self.a = true;
                self.z_flags = true;
                self.c_flag = true;
            }
            Reg16::BC | Reg16::SP | Reg16::IX | Reg16::IY => {}
        }
    }

    fn kill_named(&mut self, reg: &str) {
        match reg.trim().to_ascii_uppercase().as_str() {
            "A" => self.a = true,
            "D" => self.d = true,
            "E" => self.e = true,
            "H" => self.h = true,
            "L" => self.l = true,
            "F" | "FLAGS" => {
                self.z_flags = true;
                self.c_flag = true;
            }
            "AF" => self.kill_reg16(Reg16::AF),
            "DE" => self.kill_reg16(Reg16::DE),
            "HL" => self.kill_reg16(Reg16::HL),
            _ => {}
        }
    }

    fn is_live_named(self, reg: &str) -> bool {
        match reg.trim().to_ascii_uppercase().as_str() {
            "A" => !self.a,
            "D" => !self.d,
            "E" => !self.e,
            "H" => !self.h,
            "L" => !self.l,
            "F" | "FLAGS" => !self.z_flags || !self.c_flag,
            "AF" => self.is_live_reg16(Reg16::AF),
            "DE" => self.is_live_reg16(Reg16::DE),
            "HL" => self.is_live_reg16(Reg16::HL),
            _ => false,
        }
    }

    fn is_live_reg8(self, r: Reg8) -> bool {
        match r {
            Reg8::A => !self.a,
            Reg8::D => !self.d,
            Reg8::E => !self.e,
            Reg8::H => !self.h,
            Reg8::L => !self.l,
            Reg8::B | Reg8::C => false,
        }
    }

    fn is_live_reg16(self, r: Reg16) -> bool {
        match r {
            Reg16::DE => !self.d || !self.e,
            Reg16::HL => !self.h || !self.l,
            Reg16::AF => !self.a || !self.z_flags || !self.c_flag,
            Reg16::BC | Reg16::SP | Reg16::IX | Reg16::IY => false,
        }
    }

    fn reads_flags(self, flags: FlagSet) -> bool {
        (!self.c_flag && flags.intersects(FlagSet::C))
            || (!self.z_flags && flags.intersects(FlagSet::S | FlagSet::Z | FlagSet::PV))
    }

    fn apply_effects(&mut self, inst: &LirInst) -> bool {
        let effects = inst.effects();
        if effects.is_reg_opaque() || self.reads_flags(effects.flags_read) {
            return false;
        }
        // Value-sensitive identity retained from this pass: XOR A / SUB A
        // produce zero independently of A. The shared effects remain conservative.
        let self_zero = matches!(
            inst,
            LirInst::Alu8 {
                op: AluOp8::Xor | AluOp8::Sub,
                src: Op8::Reg(Reg8::A),
            }
        );
        let reads = effects.reads.bits()
            & if self_zero {
                !RegSet::r8(Reg8::A).bits()
            } else {
                u16::MAX
            };
        for reg in [Reg8::A, Reg8::D, Reg8::E, Reg8::H, Reg8::L] {
            if reads & RegSet::r8(reg).bits() != 0 && self.is_live_reg8(reg) {
                return false;
            }
        }
        for reg in [Reg8::A, Reg8::D, Reg8::E, Reg8::H, Reg8::L] {
            if effects.writes.contains(RegSet::r8(reg)) {
                self.kill_reg8(reg);
            }
        }
        if effects
            .flags_written
            .contains(FlagSet::S | FlagSet::Z | FlagSet::PV)
        {
            self.z_flags = true;
        }
        if effects.flags_written.contains(FlagSet::C) {
            self.c_flag = true;
        }
        true
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum RetReg {
    Void,
    RegA,
    RegHl,
}

#[derive(Clone)]
enum FnCallSpec {
    /// Internal Aun call: checks argument register liveness and kills all caller-saved regs.
    Internal {
        ra: bool,
        rd: bool,
        re: bool,
        rhl: bool,
    },
    /// `extern "asm"` call: explicit parameter registers read, explicit clobbers + ret killed.
    Extern {
        reads: Vec<String>,
        clobbers: Vec<String>,
    },
}

/// Analyzes an internal function's emitted LIR entry to determine which of
/// `A` (bit 0), `D` (bit 1), `E` (bit 2), `H` (bit 3), `L` (bit 4) may be read
/// before being overwritten. Returns `None` if the budget expires or an
/// unanalyzable construct is hit (caller falls back to conservative type-based reads).
fn analyze_callee_entry_reads(
    items: &[LirItem],
    label_pos: &HashMap<String, usize>,
    start_idx: usize,
    callee_ret: RetReg,
) -> Option<u8> {
    #[allow(clippy::too_many_arguments)]
    fn dfs(
        items: &[LirItem],
        label_pos: &HashMap<String, usize>,
        mut idx: usize,
        mut killed: u8,
        callee_ret: RetReg,
        reads: &mut u8,
        visited: &mut HashSet<(usize, u8)>,
        budget: &mut usize,
    ) -> bool {
        const REGS: [(Reg8, u8); 5] = [
            (Reg8::A, 0x01),
            (Reg8::D, 0x02),
            (Reg8::E, 0x04),
            (Reg8::H, 0x08),
            (Reg8::L, 0x10),
        ];
        while idx < items.len() {
            if killed == 0x1F || (*reads | killed) == 0x1F {
                return true;
            }
            if *budget == 0 {
                return false;
            }
            *budget -= 1;
            if !visited.insert((idx, killed)) {
                return true;
            }
            match &items[idx] {
                LirItem::Blank | LirItem::Comment(_) | LirItem::Region(_) | LirItem::Label(_) => {
                    idx += 1;
                }
                LirItem::DataBytes(_)
                | LirItem::DataWords(_)
                | LirItem::Org(_)
                | LirItem::Bndry(_)
                | LirItem::Equ(_, _) => return false,
                LirItem::Inst(inst) => match inst {
                    LirInst::ExDeHl => {
                        let d = (killed & 0x02) != 0;
                        let e = (killed & 0x04) != 0;
                        let h = (killed & 0x08) != 0;
                        let l = (killed & 0x10) != 0;
                        killed = (killed & 0x01)
                            | (u8::from(h) << 1)
                            | (u8::from(l) << 2)
                            | (u8::from(d) << 3)
                            | (u8::from(e) << 4);
                        idx += 1;
                    }
                    LirInst::Jp { cond: None, target } | LirInst::Jr { cond: None, target } => {
                        if let Some(&tpos) = label_pos.get(target) {
                            idx = tpos + 1;
                        } else {
                            *reads |= (!killed) & 0x1F;
                            return true;
                        }
                    }
                    LirInst::Jp {
                        cond: Some(_),
                        target,
                    }
                    | LirInst::Jr {
                        cond: Some(_),
                        target,
                    }
                    | LirInst::Djnz(target) => {
                        let Some(&tpos) = label_pos.get(target) else {
                            *reads |= (!killed) & 0x1F;
                            return true;
                        };
                        if !dfs(
                            items,
                            label_pos,
                            idx + 1,
                            killed,
                            callee_ret,
                            reads,
                            visited,
                            budget,
                        ) {
                            return false;
                        }
                        return dfs(
                            items,
                            label_pos,
                            tpos + 1,
                            killed,
                            callee_ret,
                            reads,
                            visited,
                            budget,
                        );
                    }
                    LirInst::Call { .. } | LirInst::JpInd(_) | LirInst::Raw(_) => {
                        *reads |= (!killed) & 0x1F;
                        return true;
                    }
                    LirInst::Ret(cond) => {
                        match callee_ret {
                            RetReg::Void => {}
                            RetReg::RegA => *reads |= (!killed) & 0x01,
                            RetReg::RegHl => *reads |= (!killed) & 0x18,
                        }
                        if cond.is_none() {
                            return true;
                        }
                        idx += 1;
                    }
                    _ => {
                        let eff = inst.effects();
                        for (reg, bit) in REGS {
                            if (killed & bit) == 0 && eff.reads.contains(RegSet::r8(reg)) {
                                *reads |= bit;
                            }
                        }
                        for (reg, bit) in REGS {
                            if eff.writes.contains(RegSet::r8(reg)) {
                                killed |= bit;
                            }
                        }
                        idx += 1;
                    }
                },
            }
        }
        false
    }

    let mut reads = 0u8;
    let mut visited = HashSet::new();
    let mut budget = 512usize;
    if dfs(
        items,
        label_pos,
        start_idx,
        0,
        callee_ret,
        &mut reads,
        &mut visited,
        &mut budget,
    ) {
        Some(reads)
    } else {
        None
    }
}

/// Checks forward across all reachable control-flow paths from `start_idx` whether
/// dispatch-clobbered registers (`A`, `D`, `E`, `H`, `L`, `Z/S/PV`, `C`) are never read before
/// being overwritten. On `default` (`!check_de_hl`), `a_preserved` reflects whether `A` arrives
/// intact (true only when `min_v == 0` with no table holes).
fn check_dead_at(
    items: &[LirItem],
    label_pos: &HashMap<String, usize>,
    fn_specs: &HashMap<String, FnCallSpec>,
    start_idx: usize,
    check_de_hl: bool,
    a_preserved: bool,
    cur_fn_ret: Option<RetReg>,
) -> bool {
    let init_k = if check_de_hl {
        RegState::default()
    } else {
        RegState {
            a: a_preserved,
            d: true,
            e: true,
            h: true,
            l: true,
            z_flags: false,
            c_flag: false,
        }
    };
    let mut visited: HashSet<(usize, u8)> = HashSet::new();
    let mut budget = 4096usize;
    check_dead_dfs(
        items,
        label_pos,
        fn_specs,
        start_idx,
        init_k,
        check_de_hl,
        cur_fn_ret,
        &mut visited,
        &mut budget,
    )
}

#[allow(clippy::too_many_arguments)]
fn check_dead_dfs(
    items: &[LirItem],
    label_pos: &HashMap<String, usize>,
    fn_specs: &HashMap<String, FnCallSpec>,
    mut idx: usize,
    mut k: RegState,
    check_de_hl: bool,
    cur_fn_ret: Option<RetReg>,
    visited: &mut HashSet<(usize, u8)>,
    budget: &mut usize,
) -> bool {
    while idx < items.len() {
        if k.all_done() {
            return true;
        }
        if *budget == 0 {
            return false;
        }
        *budget -= 1;
        if !visited.insert((idx, k.bits())) {
            // Already proved or actively exploring cycle without any prior read.
            return true;
        }

        match &items[idx] {
            LirItem::Blank | LirItem::Comment(_) | LirItem::Region(_) | LirItem::Label(_) => {
                idx += 1;
                continue;
            }
            LirItem::DataBytes(_)
            | LirItem::DataWords(_)
            | LirItem::Org(_)
            | LirItem::Bndry(_)
            | LirItem::Equ(_, _) => {
                return false;
            }
            LirItem::Inst(inst) => match inst {
                // Preserve this pass's existing transfer function for exchanges:
                // it propagates which values were already overwritten.
                LirInst::ExDeHl => {
                    std::mem::swap(&mut k.d, &mut k.h);
                    std::mem::swap(&mut k.e, &mut k.l);
                }
                LirInst::Jp { cond: None, target } | LirInst::Jr { cond: None, target } => {
                    if let Some(&tpos) = label_pos.get(target) {
                        idx = tpos + 1;
                        continue;
                    }
                    // Tail-call to an external function (not in `label_pos`): check its ABI reads.
                    if let Some(FnCallSpec::Extern { reads, .. }) = fn_specs.get(target) {
                        return reads.iter().all(|r| !k.is_live_named(r));
                    }
                    return false;
                }
                LirInst::Jp {
                    cond: Some(_),
                    target,
                }
                | LirInst::Jr {
                    cond: Some(_),
                    target,
                } => {
                    if k.reads_flags(inst.effects().flags_read) {
                        return false;
                    }
                    let Some(&tpos) = label_pos.get(target) else {
                        return false;
                    };
                    if !check_dead_dfs(
                        items,
                        label_pos,
                        fn_specs,
                        idx + 1,
                        k,
                        check_de_hl,
                        cur_fn_ret,
                        visited,
                        budget,
                    ) {
                        return false;
                    }
                    return check_dead_dfs(
                        items,
                        label_pos,
                        fn_specs,
                        tpos + 1,
                        k,
                        check_de_hl,
                        cur_fn_ret,
                        visited,
                        budget,
                    );
                }
                LirInst::Call { cond: None, target } => match fn_specs.get(target) {
                    Some(FnCallSpec::Internal { ra, rd, re, rhl }) => {
                        if (*ra && !k.a)
                            || (*rd && !k.d)
                            || (*re && !k.e)
                            || (*rhl && (!k.h || !k.l))
                        {
                            return false;
                        }
                        return true;
                    }
                    Some(FnCallSpec::Extern { reads, clobbers }) => {
                        for r in reads {
                            if k.is_live_named(r) {
                                return false;
                            }
                        }
                        for c in clobbers {
                            k.kill_named(c);
                        }
                    }
                    None => return false,
                },
                LirInst::Ret(None) => match cur_fn_ret {
                    Some(RetReg::Void) => return true,
                    Some(RetReg::RegA) => return k.a,
                    Some(RetReg::RegHl) => return !check_de_hl || (k.h && k.l),
                    None => return if check_de_hl { k.a && k.h && k.l } else { k.a },
                },
                // Retain historical barriers; more precise effects must not
                // silently enable new jump-table transformations in this step.
                LirInst::Daa
                | LirInst::Rld
                | LirInst::Rrd
                | LirInst::Ldi
                | LirInst::Ldd
                | LirInst::Ldir
                | LirInst::Lddr
                | LirInst::ExAf
                | LirInst::Exx
                | LirInst::Halt
                | LirInst::Djnz(_)
                | LirInst::JpInd(_)
                | LirInst::Call { cond: Some(_), .. }
                | LirInst::Ret(Some(_))
                | LirInst::Reti
                | LirInst::Retn
                | LirInst::ExSpHl
                | LirInst::ExSpIndex(_)
                | LirInst::InAImm(_)
                | LirInst::InAC
                | LirInst::OutImmA(_)
                | LirInst::OutCA
                | LirInst::Raw(_) => return false,
                _ => {
                    if !k.apply_effects(inst) {
                        return false;
                    }
                }
            },
        }
        idx += 1;
    }
    false
}

#[derive(Clone)]
struct ChainEntry {
    start_idx: usize,
    load_inst: Option<LirInst>,
    imm: u8,
    target: String,
    end_idx: usize, // exclusive
}

fn is_a_load(inst: &LirInst) -> bool {
    matches!(
        inst,
        LirInst::Ld8 {
            dst: Reg8::A,
            src: Op8::Reg(_) | Op8::Indexed(_, _),
        } | LirInst::LdMem8 { dst: Reg8::A, .. }
    )
}

/// Scans `items` for dense `cp #imm; jr/jp z, target` dispatch chains and replaces
/// profitable ones with `__aun_jtbl_dispatch` jump-table lookups.
pub fn compress_jump_tables(program: &IrProgram, items: &mut Vec<LirItem>) -> usize {
    compress_jump_tables_with_options(program, items, "__aun_jt_", false)
}

/// Like `compress_jump_tables`, allowing callers (e.g. HSM overlay blobs) to
/// namespace generated jump-table/fallthrough labels and reuse an already-linked
/// `__aun_jtbl_dispatch` helper from `visible_syms`.
pub fn compress_jump_tables_with_options(
    program: &IrProgram,
    items: &mut Vec<LirItem>,
    label_prefix: &str,
    reuse_dispatch: bool,
) -> usize {
    compress_jump_tables_with_annots(program, items, label_prefix, reuse_dispatch, None)
}

/// Like `compress_jump_tables_with_options`, keeping an index-aligned `superopt::Annot` table
/// synchronized with `items`.
pub fn compress_jump_tables_with_annots(
    program: &IrProgram,
    items: &mut Vec<LirItem>,
    label_prefix: &str,
    reuse_dispatch: bool,
    mut annots: Option<&mut Vec<crate::superopt::Annot>>,
) -> usize {
    let mut fn_specs: HashMap<String, FnCallSpec> = HashMap::new();
    let mut fn_ret_reg: HashMap<String, RetReg> = HashMap::new();
    for f in &program.functions {
        if f.is_test {
            continue;
        }
        let sym = z80_sym(&f.name);
        let ra = f.param_count >= 1 && program.type_size(&f.locals[0].ty) == 1;
        let rhl = f.param_count >= 1 && program.type_size(&f.locals[0].ty) == 2;
        let p1_size = if f.param_count >= 2 {
            program.type_size(&f.locals[1].ty)
        } else {
            0
        };
        let rd = p1_size >= 2 || (f.param_count >= 4 && !f.is_pub);
        let re = p1_size >= 1;
        fn_specs.insert(sym.clone(), FnCallSpec::Internal { ra, rd, re, rhl });
        let ret_reg = if f.ret_ty == IrType::Unit {
            RetReg::Void
        } else if program.type_size(&f.ret_ty) == 1 {
            RetReg::RegA
        } else {
            RetReg::RegHl
        };
        fn_ret_reg.insert(sym, ret_reg);
    }
    for ext in &program.externs {
        let sym = z80_sym(&ext.name);
        let reads = ext.params.iter().map(|(_, _, reg)| reg.clone()).collect();
        let mut clobbers = ext
            .clobbers
            .clone()
            .unwrap_or_else(|| vec!["AF".into(), "BC".into(), "DE".into(), "HL".into()]);
        if let Some((_, ret_reg)) = &ext.ret {
            clobbers.push(ret_reg.clone());
        }
        fn_specs.insert(sym, FnCallSpec::Extern { reads, clobbers });
    }

    // Count references to every label (jumps, calls, data tables).
    let mut label_refs: HashMap<String, usize> = HashMap::new();
    let mut label_pos: HashMap<String, usize> = HashMap::new();
    for (idx, it) in items.iter().enumerate() {
        match it {
            LirItem::Label(l) => {
                label_pos.insert(l.clone(), idx);
            }
            LirItem::Inst(
                LirInst::Jp { target, .. }
                | LirInst::Jr { target, .. }
                | LirInst::Djnz(target)
                | LirInst::Call { target, .. },
            ) => {
                *label_refs.entry(target.clone()).or_insert(0) += 1;
            }
            LirItem::DataWords(ws) => {
                for w in ws {
                    if let SymExpr::Sym(s) = w {
                        *label_refs.entry(s.clone()).or_insert(0) += 1;
                    }
                }
            }
            _ => {}
        }
    }

    struct ChosenTable {
        replace_start: usize,
        replace_end: usize, // exclusive
        min_v: u8,
        span: u8,
        table_label: String,
        entries: Vec<String>,
        default_label: String,
        fallthrough_label: String,
        needs_fallthrough_label: bool,
    }

    // Refine internal function parameter reads using actual emitted LIR entry code
    // (e.g. `ix_in_reg` functions take their pointer parameter in IX rather than HL/DE).
    for (sym, spec) in &mut fn_specs {
        if let FnCallSpec::Internal { ra, rd, re, rhl } = spec
            && (*ra || *rd || *re || *rhl)
            && let Some(&entry_pos) = label_pos.get(sym)
        {
            let ret = fn_ret_reg.get(sym).copied().unwrap_or(RetReg::Void);
            if let Some(reads) = analyze_callee_entry_reads(items, &label_pos, entry_pos + 1, ret) {
                *ra &= (reads & 0x01) != 0;
                *rd &= (reads & 0x02) != 0;
                *re &= (reads & 0x04) != 0;
                *rhl &= (reads & 0x18) != 0;
            }
        }
    }

    let mut replacements: Vec<ChosenTable> = Vec::new();
    let mut table_id = 0usize;
    let mut cur_fn_ret: Option<RetReg> = None;
    let mut i = 0usize;

    while i < items.len() {
        if let LirItem::Label(lbl) = &items[i]
            && let Some(&rr) = fn_ret_reg.get(lbl)
        {
            cur_fn_ret = Some(rr);
        }
        // Parse maximal chain starting at `i` (first entry starts at an instruction, not its BB label).
        let Some(e0) = parse_entry(items, i, None, &label_refs, &fn_ret_reg, true) else {
            i += 1;
            continue;
        };

        // Check consistency for subsequent entries.
        let mut chain = vec![e0];
        let mut cur = chain[0].end_idx;
        let mut expected_load = chain[0].load_inst.clone();
        while let Some(ek) = parse_entry(
            items,
            cur,
            expected_load.as_ref(),
            &label_refs,
            &fn_ret_reg,
            false,
        ) {
            if expected_load.is_none()
                && let Some(lk) = ek.load_inst.as_ref()
            {
                if chain.len() == 1 && prev_saved_a_into(items, chain[0].start_idx, lk) {
                    expected_load = ek.load_inst.clone();
                } else {
                    break;
                }
            }
            cur = ek.end_idx;
            chain.push(ek);
        }

        // Aun's `match` lowers the final arm as an inverted branch:
        //   [load A;] cp #LAST; jr/jp nz, default_lbl
        //   <last arm body>
        // Capture it so non-zero-base matches don't leave `A` live at `rep_end`.
        let trailing_inverted = parse_inverted_entry(
            items,
            cur,
            expected_load.as_ref(),
            &label_refs,
            &fn_ret_reg,
            chain.len() == 1,
            chain[0].start_idx,
        );

        let total_entries = chain.len() + usize::from(trailing_inverted.is_some());
        if total_entries < 5 {
            i = cur.max(i + 1);
            continue;
        }

        struct BestSlice {
            savings: isize,
            rep_start: usize,
            rep_end: usize,
            min_v: u8,
            span: u8,
            entries: Vec<String>,
            explicit_default: Option<String>,
        }
        let mut best_slice: Option<BestSlice> = None;
        let modes: [bool; 2] = if trailing_inverted.is_some() {
            [true, false]
        } else {
            [false, false]
        };
        let mode_count = if trailing_inverted.is_some() { 2 } else { 1 };
        for &use_inverted in &modes[..mode_count] {
            let eff_len = chain.len() + usize::from(use_inverted);
            if eff_len < 5 {
                continue;
            }
            for lo in 0..=(eff_len - 5).min(chain.len().saturating_sub(1)) {
                // Verify `chain[lo]` either is `lo == 0` or its leading load matches; if `chain[lo]` expects `A` already loaded, keep `load_inst` behavior:
                let rep_start = if lo == 0 {
                    // Keep `e0`'s own `load_inst` if present, so replace starting at `cp`!
                    find_cp_idx(items, chain[0].start_idx)
                } else {
                    // For lo > 0, `A` is live from previous cp or load at `chain[lo]`; replace starting at `chain[lo].start_idx` (or after its load).
                    if chain[lo].load_inst.is_some() {
                        find_cp_idx(items, chain[lo].start_idx)
                    } else {
                        chain[lo].start_idx
                    }
                };
                let rep_end = if use_inverted {
                    trailing_inverted.as_ref().unwrap().2
                } else {
                    chain[chain.len() - 1].end_idx
                };

                let slice = &chain[lo..];
                let mut val_map: BTreeMap<u8, String> = BTreeMap::new();
                for e in slice {
                    val_map.entry(e.imm).or_insert_with(|| e.target.clone());
                }
                if use_inverted {
                    let (last_imm, _, _) = trailing_inverted.as_ref().unwrap();
                    val_map
                        .entry(*last_imm)
                        .or_insert_with(|| "__AUN_JT_LAST__".to_string());
                }
                if val_map.len() < 5 {
                    continue;
                }
                let min_v = *val_map.keys().next().unwrap();
                let max_v = *val_map.keys().next_back().unwrap();
                let span_u16 = (max_v as u16) - (min_v as u16) + 1;
                if span_u16 > 127 {
                    continue;
                }
                let span = span_u16 as u8;
                if val_map.len() * 2 < span as usize {
                    continue;
                }

                // Check that all case targets have dead A, DE, HL, and flags!
                let all_targets_safe = val_map.values().all(|t| {
                    if t == "__AUN_JT_LAST__" {
                        check_dead_at(
                            items, &label_pos, &fn_specs, rep_end, true, false, cur_fn_ret,
                        )
                    } else {
                        label_pos.get(t).is_some_and(|&tp| {
                            check_dead_at(
                                items,
                                &label_pos,
                                &fn_specs,
                                tp + 1,
                                true,
                                false,
                                cur_fn_ret,
                            )
                        })
                    }
                });
                if !all_targets_safe {
                    continue;
                }

                // Default path preserves A only when min_v == 0 with no holes (cp #span; jp nc).
                let has_holes = val_map.len() < span as usize;
                let a_preserved_default = min_v == 0 && !has_holes;
                let default_safe = if use_inverted {
                    let (_, def_lbl, _) = trailing_inverted.as_ref().unwrap();
                    label_pos.get(def_lbl).is_some_and(|&dp| {
                        check_dead_at(
                            items,
                            &label_pos,
                            &fn_specs,
                            dp + 1,
                            has_holes,
                            a_preserved_default,
                            cur_fn_ret,
                        )
                    })
                } else {
                    check_dead_at(
                        items,
                        &label_pos,
                        &fn_specs,
                        rep_end,
                        false,
                        a_preserved_default,
                        cur_fn_ret,
                    )
                };
                if !default_safe {
                    continue;
                }

                let before_bytes: usize = items[rep_start..rep_end]
                    .iter()
                    .filter_map(|it| match it {
                        LirItem::Inst(ins) => Some(ins.byte_len()),
                        _ => None,
                    })
                    .sum();
                let has_top_bound = (min_v as u16) + (span as u16) < 256;
                let after_bytes = usize::from(min_v > 0) * 2
                    + usize::from(has_top_bound) * 2
                    + 3 // jp nc/c, default
                    + 3 // ld hl, #table
                    + 3 // jp __aun_jtbl_dispatch
                    + (span as usize) * 2;
                let dispatch_overhead =
                    if !reuse_dispatch && replacements.is_empty() && table_id == 0 {
                        10
                    } else {
                        0
                    };
                let savings =
                    (before_bytes as isize) - ((after_bytes + dispatch_overhead) as isize);
                if savings < 2 {
                    continue;
                }

                if best_slice.as_ref().is_none_or(|b| savings > b.savings) {
                    let mut entries = Vec::with_capacity(span as usize);
                    for offset in 0..span {
                        let v = min_v + offset;
                        entries.push(
                            val_map
                                .get(&v)
                                .cloned()
                                .unwrap_or_else(|| "__AUN_JT_DEFAULT__".to_string()),
                        );
                    }
                    let explicit_default = if use_inverted {
                        Some(trailing_inverted.as_ref().unwrap().1.clone())
                    } else {
                        None
                    };
                    best_slice = Some(BestSlice {
                        savings,
                        rep_start,
                        rep_end,
                        min_v,
                        span,
                        entries,
                        explicit_default,
                    });
                }
            }
        }

        if let Some(BestSlice {
            rep_start,
            rep_end,
            min_v,
            span,
            entries,
            explicit_default,
            ..
        }) = best_slice
        {
            let (fallthrough_label, needs_fallthrough_label) = match find_next_label(items, rep_end)
            {
                Some(l) => (l, false),
                None => (format!("{label_prefix}def_{table_id}"), true),
            };
            let default_label = explicit_default.unwrap_or_else(|| fallthrough_label.clone());
            let table_label = format!("{label_prefix}{table_id}");
            table_id += 1;

            replacements.push(ChosenTable {
                replace_start: rep_start,
                replace_end: rep_end,
                min_v,
                span,
                table_label,
                entries,
                default_label,
                fallthrough_label,
                needs_fallthrough_label,
            });
            cur = cur.max(rep_end);
        }

        i = cur.max(i + 1);
    }

    if replacements.is_empty() {
        return 0;
    }

    let count = replacements.len();
    let mut new_items: Vec<LirItem> = Vec::with_capacity(items.len());
    let mut new_annots: Option<Vec<crate::superopt::Annot>> = annots.as_deref_mut().map(|a| {
        a.resize(items.len(), crate::superopt::Annot::default());
        Vec::with_capacity(items.len())
    });
    let mut tables: Vec<LirItem> = Vec::new();
    let mut cur_pos = 0usize;

    for mut rep in replacements {
        new_items.extend_from_slice(&items[cur_pos..rep.replace_start]);
        if let (Some(na), Some(a)) = (new_annots.as_mut(), annots.as_deref()) {
            na.extend_from_slice(&a[cur_pos..rep.replace_start]);
        }

        let before_rep = new_items.len();
        // If `fallthrough_label` had placeholder empty/synthetic fix, patch entries now:
        if rep.min_v > 0 {
            new_items.push(LirItem::Inst(LirInst::Alu8 {
                op: AluOp8::Sub,
                src: Op8::Imm(rep.min_v),
            }));
        }
        let has_top_bound = (rep.min_v as u16) + (rep.span as u16) < 256;
        let oob_cond = if has_top_bound {
            new_items.push(LirItem::Inst(LirInst::Alu8 {
                op: AluOp8::Cp,
                src: Op8::Imm(rep.span),
            }));
            Cond::NC
        } else {
            Cond::C
        };

        new_items.push(LirItem::Inst(LirInst::Jp {
            cond: Some(oob_cond),
            target: rep.default_label.clone(),
        }));
        new_items.push(LirItem::Inst(LirInst::Ld16Imm {
            dst: Reg16::HL,
            val: SymExpr::Sym(rep.table_label.clone()),
        }));
        new_items.push(LirItem::Inst(LirInst::Jp {
            cond: None,
            target: "__aun_jtbl_dispatch".to_string(),
        }));

        if rep.needs_fallthrough_label {
            new_items.push(LirItem::Label(rep.fallthrough_label.clone()));
        }
        if let Some(na) = new_annots.as_mut() {
            na.resize(
                na.len() + (new_items.len() - before_rep),
                crate::superopt::Annot::default(),
            );
        }

        // Point hole entries to `default_label` and inverted-last entry to `fallthrough_label`.
        for e in &mut rep.entries {
            if e == "__AUN_JT_DEFAULT__" {
                *e = rep.default_label.clone();
            } else if e == "__AUN_JT_LAST__" {
                *e = rep.fallthrough_label.clone();
            }
        }

        tables.push(LirItem::Blank);
        tables.push(LirItem::Label(rep.table_label));
        tables.push(LirItem::DataWords(
            rep.entries.into_iter().map(SymExpr::Sym).collect(),
        ));

        cur_pos = rep.replace_end;
    }
    new_items.extend_from_slice(&items[cur_pos..]);
    if let (Some(na), Some(a)) = (new_annots.as_mut(), annots.as_deref()) {
        na.extend_from_slice(&a[cur_pos..]);
    }

    // Emit shared 10-byte `__aun_jtbl_dispatch` helper (unless imported) + jump tables at the end of `_CODE`.
    if !reuse_dispatch {
        new_items.push(LirItem::Blank);
        new_items.push(LirItem::Label("__aun_jtbl_dispatch".to_string()));
        new_items.push(LirItem::Inst(LirInst::Alu8 {
            op: AluOp8::Add,
            src: Op8::Reg(Reg8::A),
        }));
        new_items.push(LirItem::Inst(LirInst::Ld8 {
            dst: Reg8::E,
            src: Op8::Reg(Reg8::A),
        }));
        new_items.push(LirItem::Inst(LirInst::Ld8 {
            dst: Reg8::D,
            src: Op8::Imm(0),
        }));
        new_items.push(LirItem::Inst(LirInst::Add16 {
            dst: Reg16::HL,
            src: Reg16::DE,
        }));
        new_items.push(LirItem::Inst(LirInst::Ld8 {
            dst: Reg8::E,
            src: Op8::HlInd,
        }));
        new_items.push(LirItem::Inst(LirInst::Inc16(Reg16::HL)));
        new_items.push(LirItem::Inst(LirInst::Ld8 {
            dst: Reg8::D,
            src: Op8::HlInd,
        }));
        new_items.push(LirItem::Inst(LirInst::ExDeHl));
        new_items.push(LirItem::Inst(LirInst::JpInd(Reg16::HL)));
    }
    new_items.extend(tables);

    *items = new_items;
    if let (Some(mut na), Some(a)) = (new_annots, annots) {
        na.resize(items.len(), crate::superopt::Annot::default());
        *a = na;
    }
    count
}

fn find_next_label(items: &[LirItem], idx: usize) -> Option<String> {
    let mut k = idx;
    while k < items.len() {
        match &items[k] {
            LirItem::Blank | LirItem::Comment(_) | LirItem::Region(_) => k += 1,
            LirItem::Label(l) => return Some(l.clone()),
            _ => return None,
        }
    }
    None
}

fn find_cp_idx(items: &[LirItem], mut idx: usize) -> usize {
    while idx < items.len() {
        if matches!(
            items[idx],
            LirItem::Inst(
                LirInst::Alu8 {
                    op: AluOp8::Cp,
                    src: Op8::Imm(_),
                } | LirInst::Alu8 {
                    op: AluOp8::Or,
                    src: Op8::Reg(Reg8::A),
                }
            )
        ) {
            return idx;
        }
        idx += 1;
    }
    idx
}

fn prev_saved_a_into(items: &[LirItem], cp_start: usize, load_inst: &LirInst) -> bool {
    let mut k = cp_start;
    while k > 0 {
        k -= 1;
        match &items[k] {
            LirItem::Blank | LirItem::Comment(_) | LirItem::Region(_) => continue,
            LirItem::Inst(LirInst::Ld8 {
                dst,
                src: Op8::Reg(Reg8::A),
            }) => {
                return matches!(load_inst, LirInst::Ld8 { dst: Reg8::A, src: Op8::Reg(r) } if r == dst);
            }
            _ => return false,
        }
    }
    false
}

fn parse_entry(
    items: &[LirItem],
    mut idx: usize,
    expected_load: Option<&LirInst>,
    label_refs: &HashMap<String, usize>,
    fn_ret_reg: &HashMap<String, RetReg>,
    is_first: bool,
) -> Option<ChainEntry> {
    let start_idx = idx;
    if !is_first {
        while idx < items.len()
            && matches!(
                items[idx],
                LirItem::Blank | LirItem::Comment(_) | LirItem::Region(_)
            )
        {
            idx += 1;
        }
        if idx < items.len()
            && let LirItem::Label(lbl) = &items[idx]
        {
            if label_refs.get(lbl).copied().unwrap_or(0) > 0 || fn_ret_reg.contains_key(lbl) {
                return None;
            }
            idx += 1;
        }
    }
    while idx < items.len()
        && matches!(
            items[idx],
            LirItem::Blank | LirItem::Comment(_) | LirItem::Region(_)
        )
    {
        idx += 1;
    }

    let mut load_inst: Option<LirInst> = None;

    if idx < items.len()
        && let LirItem::Inst(inst) = &items[idx]
        && is_a_load(inst)
    {
        if !is_first
            && let Some(exp) = expected_load
            && inst != exp
        {
            return None;
        }
        load_inst = Some(inst.clone());
        idx += 1;
    }

    let imm = match items.get(idx)? {
        LirItem::Inst(LirInst::Alu8 {
            op: AluOp8::Cp,
            src: Op8::Imm(imm),
        }) => *imm,
        LirItem::Inst(LirInst::Alu8 {
            op: AluOp8::Or,
            src: Op8::Reg(Reg8::A),
        }) => 0,
        _ => return None,
    };
    idx += 1;

    let target = match items.get(idx)? {
        LirItem::Inst(LirInst::Jp {
            cond: Some(Cond::Z),
            target,
        }) => target.clone(),
        LirItem::Inst(LirInst::Jr {
            cond: Some(Cond::Z),
            target,
        }) => target.clone(),
        _ => return None,
    };
    idx += 1;

    Some(ChainEntry {
        start_idx,
        load_inst,
        imm,
        target,
        end_idx: idx,
    })
}

fn parse_inverted_entry(
    items: &[LirItem],
    mut idx: usize,
    expected_load: Option<&LirInst>,
    label_refs: &HashMap<String, usize>,
    fn_ret_reg: &HashMap<String, RetReg>,
    is_second_entry: bool,
    first_start_idx: usize,
) -> Option<(u8, String, usize)> {
    while idx < items.len()
        && matches!(
            items[idx],
            LirItem::Blank | LirItem::Comment(_) | LirItem::Region(_)
        )
    {
        idx += 1;
    }
    if idx < items.len()
        && let LirItem::Label(lbl) = &items[idx]
    {
        if label_refs.get(lbl).copied().unwrap_or(0) > 0 || fn_ret_reg.contains_key(lbl) {
            return None;
        }
        idx += 1;
    }
    while idx < items.len()
        && matches!(
            items[idx],
            LirItem::Blank | LirItem::Comment(_) | LirItem::Region(_)
        )
    {
        idx += 1;
    }

    if idx < items.len()
        && let LirItem::Inst(inst) = &items[idx]
        && is_a_load(inst)
    {
        if let Some(exp) = expected_load {
            if inst != exp {
                return None;
            }
        } else if !(is_second_entry && prev_saved_a_into(items, first_start_idx, inst)) {
            return None;
        }
        idx += 1;
    }

    let imm = match items.get(idx)? {
        LirItem::Inst(LirInst::Alu8 {
            op: AluOp8::Cp,
            src: Op8::Imm(imm),
        }) => *imm,
        LirItem::Inst(LirInst::Alu8 {
            op: AluOp8::Or,
            src: Op8::Reg(Reg8::A),
        }) => 0,
        _ => return None,
    };
    idx += 1;

    let default_target = match items.get(idx)? {
        LirItem::Inst(LirInst::Jp {
            cond: Some(Cond::NZ),
            target,
        }) => target.clone(),
        LirItem::Inst(LirInst::Jr {
            cond: Some(Cond::NZ),
            target,
        }) => target.clone(),
        _ => return None,
    };
    idx += 1;

    Some((imm, default_target, idx))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lir::{LirItem, parse_zilog_to_lir};

    fn dummy_fn(name: &str, ret_ty: IrType) -> aun_ir::IrFunction {
        aun_ir::IrFunction {
            id: 0,
            name: name.to_string(),
            is_pub: false,
            inline_hint: Default::default(),
            is_hot: false,
            branch_hints: Default::default(),
            unroll_hints: Default::default(),
            param_count: 1,
            locals: vec![aun_ir::LocalSlot::new(
                0,
                "x".to_string(),
                IrType::Int(aun_ir::IntType::U8),
                false,
            )],
            ret_ty,
            is_test: false,
            expected_panic: None,
            is_reentrant: false,
            interrupt_source: None,
            isr_using: None,
            allow_regs: Vec::new(),
            requires_banks: vec![],
            requires_di: false,
            overlay_state: None,
            owner_state: None,
            mock_target: None,
            export_name: None,
            cycle_budget: None,
            loop_bounds: std::collections::HashMap::new(),
            blocks: vec![],
            next_val: 0,
            ..Default::default()
        }
    }

    #[test]
    fn compresses_dense_cp_chain_into_jump_table() {
        let asm = "\
dispatch:
    ld c, a
    cp 0xF0
    jp z, case_0
dispatch_bb1:
    ld a, c
    cp 0xF1
    jp z, case_1
dispatch_bb2:
    ld a, c
    cp 0xF2
    jp z, case_2
dispatch_bb3:
    ld a, c
    cp 0xF3
    jp z, case_3
dispatch_bb4:
    ld a, c
    cp 0xF4
    jp z, case_4
dispatch_bb5:
    ld a, c
    cp 0xF5
    jp z, case_5
dispatch_bb6:
    ld a, c
    cp 0xF6
    jp z, case_6
dispatch_bb7:
    ld a, c
    cp 0xF8
    jp z, case_8
default_blk:
    ld a, 0
    ret
case_0:
    ld a, 1
    ret
case_1:
    ld a, 2
    ret
case_2:
    ld a, 3
    ret
case_3:
    ld a, 4
    ret
case_4:
    ld a, 5
    ret
case_5:
    ld a, 6
    ret
case_6:
    ld a, 7
    ret
case_8:
    ld a, 9
    ret
";
        let mut prog = IrProgram::default();
        prog.functions
            .push(dummy_fn("dispatch", IrType::Int(aun_ir::IntType::U8)));
        let mut items = parse_zilog_to_lir(asm);
        let n = compress_jump_tables(&prog, &mut items);
        assert_eq!(n, 1);
        assert!(items.iter().any(|it| matches!(
            it,
            LirItem::Label(l) if l == "__aun_jtbl_dispatch"
        )));
        assert!(
            items
                .iter()
                .any(|it| matches!(it, LirItem::DataWords(w) if w.len() == 9))
        );
    }

    #[test]
    fn skips_sparse_or_externally_targeted_chain() {
        let asm = "\
dispatch:
    cp 0x01
    jp z, c0
dispatch_bb1:
    cp 0x40
    jp z, c1
dispatch_bb2:
    cp 0x80
    jp z, c2
dispatch_bb3:
    cp 0xC0
    jp z, c3
dispatch_bb4:
    cp 0xFF
    jp z, c4
    ld a, 0
    ret
other_caller:
    jp dispatch_bb2
c0:
    ld a, 1
    ret
c1:
    ld a, 2
    ret
c2:
    ld a, 3
    ret
c3:
    ld a, 4
    ret
c4:
    ld a, 5
    ret
";
        let mut prog = IrProgram::default();
        prog.functions
            .push(dummy_fn("dispatch", IrType::Int(aun_ir::IntType::U8)));
        let mut items = parse_zilog_to_lir(asm);
        assert_eq!(compress_jump_tables(&prog, &mut items), 0);
    }

    #[test]
    fn compresses_dispatch_loop_with_ex_de_hl_and_extern_call() {
        let asm = "\
loop_top:
    ld a, (0xC000)
    or a
    jr z, exit_fn
dispatch:
    cp 0xF8
    jp z, c_fb
    cp 0xF9
    jp z, c_fb
    cp 0xFA
    jp z, c_fb
    cp 0xFB
    jp z, c_fb
    cp 0xFC
    jp z, c_fc
    cp 0xFD
    jp z, c_fd
    cp 0xFE
    jp z, c_fe
    cp 0xFF
    jp z, c_ff
exit_fn:
    ret
c_fb:
    ld l, (ix + 1)
    ld h, (ix + 2)
    ld e, (hl)
    inc hl
    ld d, (hl)
    ex de, hl
    ld (ix + 0), l
    jr loop_top
c_fc:
    ld l, (ix + 1)
    ld h, (ix + 2)
    ld a, (hl)
    ld l, a
    ld a, 0x26
    call _ext_write
    jr loop_top
c_fd:
    ld (ix + 1), 0x01
    jr loop_top
c_fe:
    ld hl, 0x1234
    ld de, 0x0001
    add hl, de
    ret
c_ff:
    xor a
    ld de, 0x0002
    ld hl, 0x0003
    ret
";
        let mut prog = IrProgram::default();
        prog.functions.push(dummy_fn("loop_top", IrType::Unit));
        prog.externs.push(aun_ir::IrExternFn {
            name: "_ext_write".to_string(),
            params: vec![
                ("reg".to_string(), IrType::Unit, "A".to_string()),
                ("val".to_string(), IrType::Unit, "L".to_string()),
            ],
            ret: None,
            clobbers: Some(vec![
                "A".to_string(),
                "B".to_string(),
                "D".to_string(),
                "F".to_string(),
            ]),
            requires_di: false,
            requires_banks: vec![],
            fixed_addr: None,
            no_callback: false,
            owner_state: None,
            wcet_tstates: None,
            stack_bytes: None,
            max_iters: None,
            loop_bounds: HashMap::new(),
        });
        let mut items = parse_zilog_to_lir(asm);
        let n = compress_jump_tables(&prog, &mut items);
        assert_eq!(n, 1);
    }

    #[test]
    fn skips_live_return_reg_partial_flags_and_hole_with_live_a() {
        let u8t = IrType::Int(aun_ir::IntType::U8);

        // 1. Default returns incoming `A` untouched when `min_v > 0` (`sub` would corrupt A!).
        let default_ret_a = "\
dispatch:
    cp 0x10
    jp z, c0
    cp 0x11
    jp z, c1
    cp 0x12
    jp z, c2
    cp 0x13
    jp z, c3
    cp 0x14
    jp z, c4
    cp 0x15
    jp z, c5
    cp 0x16
    jp z, c6
    cp 0x17
    jp z, c7
    ret
c0: ld a, 1
    ret
c1: ld a, 2
    ret
c2: ld a, 3
    ret
c3: ld a, 4
    ret
c4: ld a, 5
    ret
c5: ld a, 6
    ret
c6: ld a, 7
    ret
c7: ld a, 8
    ret
";
        let mut p1 = IrProgram::default();
        p1.functions.push(dummy_fn("dispatch", u8t.clone()));
        assert_eq!(
            compress_jump_tables(&p1, &mut parse_zilog_to_lir(default_ret_a)),
            0
        );

        // 2. Partial flags preserved by `bit` (C) or `add hl, de` / `scf` (Z) must block jump table!
        let partial_flags = "\
dispatch:
    cp 0x10
    jp z, c0
    cp 0x11
    jp z, c1
    cp 0x12
    jp z, c1
    cp 0x13
    jp z, c1
    cp 0x14
    jp z, c1
    cp 0x15
    jp z, c1
    cp 0x16
    jp z, c1
    cp 0x17
    jp z, c1
    ret
c0:
    bit 0, b
    jr c, c1
    ret
c1:
    ret
";
        let mut p2 = IrProgram::default();
        p2.functions.push(dummy_fn("dispatch", IrType::Unit));
        assert_eq!(
            compress_jump_tables(&p2, &mut parse_zilog_to_lir(partial_flags)),
            0
        );

        // 3. `min_v == 0` WITH a hole (`0x02` missing) where default returns `A`:
        // holes enter __aun_jtbl_dispatch and double A -> must skip!
        let min0_holes = "\
dispatch:
    cp 0x00
    jp z, c0
    cp 0x01
    jp z, c1
    cp 0x03
    jp z, c3
    cp 0x04
    jp z, c4
    cp 0x05
    jp z, c5
    cp 0x06
    jp z, c6
    cp 0x07
    jp z, c7
    ret
c0: ld a, 10
    ret
c1: ld a, 11
    ret
c3: ld a, 13
    ret
c4: ld a, 14
    ret
c5: ld a, 15
    ret
c6: ld a, 16
    ret
c7: ld a, 17
    ret
";
        let mut p3 = IrProgram::default();
        p3.functions.push(dummy_fn("dispatch", u8t));
        assert_eq!(
            compress_jump_tables(&p3, &mut parse_zilog_to_lir(min0_holes)),
            0
        );
    }

    #[test]
    fn issue551_compresses_or_a_zero_leading_load_0_to_7_chain_into_jump_table() {
        let asm = "\
stage1_hit:
    ld a, (__aun_ram + 809)
    or a
    jp z, stage1_hit_bb1
    cp 0x01
    jp z, stage1_hit_bb2
    cp 0x02
    jp z, stage1_hit_bb3
    cp 0x03
    jp z, stage1_hit_bb4
    cp 0x04
    jp z, stage1_hit_bb5
    cp 0x05
    jp z, stage1_hit_bb6
    cp 0x06
    jp z, stage1_hit_bb7
    cp 0x07
    jp z, stage1_hit_bb8
    ret
stage1_hit_bb1:
    ret
stage1_hit_bb2:
    ret
stage1_hit_bb3:
    ret
stage1_hit_bb4:
    ret
stage1_hit_bb5:
    ret
stage1_hit_bb6:
    ret
stage1_hit_bb7:
    ret
stage1_hit_bb8:
    ret
";
        let mut prog = IrProgram::default();
        prog.functions.push(dummy_fn("stage1_hit", IrType::Unit));
        let mut items = parse_zilog_to_lir(asm);
        let n = compress_jump_tables(&prog, &mut items);
        assert_eq!(n, 1, "expected 0..=7 or-a + cp chain to form 1 jump table");
        assert!(items.iter().any(|it| matches!(
            it,
            LirItem::Label(l) if l == "__aun_jtbl_dispatch"
        )));
        assert!(
            items
                .iter()
                .any(|it| matches!(it, LirItem::DataWords(w) if w.len() == 8)),
            "expected 8-entry jump table for cases 0..=7"
        );
        assert!(
            items
                .iter()
                .any(|it| matches!(it, LirItem::Inst(LirInst::LdMem8 { dst: Reg8::A, .. }))),
            "leading ld a, (__aun_ram + 809) must be preserved"
        );
    }

    #[test]
    fn compresses_trailing_inverted_match_with_ix_in_reg_callee_and_extern_tail() {
        let asm = "\
fetch_u8:
    ld l, (ix+1)
    ld h, (ix+2)
    inc hl
    ld (ix+1), l
    ld (ix+2), h
    dec hl
    ld a, (hl)
    ret
dispatch:
    call fetch_u8
    cp 0xF5
    jp z, c_f5
    cp 0xF6
    jp z, c_f6
    cp 0xF7
    jp z, c_f7
    cp 0xF8
    jp z, c_f8
    cp 0xF9
    jp z, c_f9
    cp 0xFA
    jp z, c_fa
    cp 0xFB
    jp z, c_fb
    cp 0xFC
    jp z, c_fc
    cp 0xFD
    jp z, c_fd
    cp 0xFE
    jp z, c_fe
    cp 0xFF
    jp nz, def_arm
    call fetch_u8
    ret
c_f5:
    call fetch_u8
    ret
c_f6:
    call fetch_u8
    ret
c_f7:
    call fetch_u8
    ret
c_f8:
    call fetch_u8
    ret
c_f9:
    call fetch_u8
    ret
c_fa:
    call fetch_u8
    ret
c_fb:
    call fetch_u8
    ret
c_fc:
    call fetch_u8
    ret
c_fd:
    call fetch_u8
    ret
c_fe:
    call fetch_u8
    ret
def_arm:
    ld e, 0x28
    xor a
    jp ext_write
";
        let mut prog = IrProgram::default();
        let mut fetch_fn = dummy_fn("fetch_u8", IrType::Int(aun_ir::IntType::U8));
        fetch_fn.param_count = 1;
        fetch_fn.locals.push(aun_ir::LocalSlot::new(
            0,
            "c".into(),
            IrType::Int(aun_ir::IntType::U16),
            false,
        ));
        prog.functions.push(fetch_fn);
        prog.functions.push(dummy_fn("dispatch", IrType::Unit));
        prog.externs.push(aun_ir::IrExternFn {
            name: "ext_write".into(),
            params: vec![
                ("reg".into(), IrType::Int(aun_ir::IntType::U8), "E".into()),
                ("val".into(), IrType::Int(aun_ir::IntType::U8), "A".into()),
            ],
            ret: None,
            clobbers: Some(vec!["AF".into(), "DE".into(), "HL".into()]),
            requires_di: false,
            requires_banks: vec![],
            fixed_addr: None,
            no_callback: false,
            owner_state: None,
            wcet_tstates: None,
            stack_bytes: None,
            max_iters: None,
            loop_bounds: HashMap::new(),
        });

        let mut items = parse_zilog_to_lir(asm);
        let n = compress_jump_tables(&prog, &mut items);
        assert_eq!(
            n, 1,
            "expected non-zero-base match with trailing inverted branch, ix_in_reg callee, and extern tail-call to form 1 jump table"
        );
        assert!(items.iter().any(|it| matches!(
            it,
            LirItem::Label(l) if l == "__aun_jtbl_dispatch"
        )));
        assert!(
            items
                .iter()
                .any(|it| matches!(it, LirItem::DataWords(w) if w.len() == 11)),
            "expected 11-entry jump table for cases 0xF5..=0xFF"
        );
    }
}
