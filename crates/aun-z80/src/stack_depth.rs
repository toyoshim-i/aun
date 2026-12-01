//! Stack depth of final code.
//!
//! Walks the final LIR (after peephole, outlining and relaxation) from a code label and
//! tracks how far `SP` moves below its value at entry: `push`/`pop`, `inc`/`dec sp`, and for
//! each `call` the callee's own depth plus its return address. Every instruction that
//! touches the stack is accounted for by what it is, so codegen and later passes need no
//! separate bookkeeping.
//!
//! The walk follows both arms of conditional branches and continues across unconditional
//! jumps, including tail jumps into other functions. An indirect jump, and a `jp`/`call` whose
//! operand the code rewrites at run time (state-dispatch stubs), may go to any code label whose
//! address is taken as a value, so the deepest of those is used. It refuses, rather than
//! guesses, when it meets something it cannot bound: `SP` loaded from a register or memory,
//! unparsed inline assembly, a call or jump to a symbol outside the code, recursion, or a loop
//! that does not return `SP` to the same depth. Declared external routines, whose bodies are
//! not part of the analyzed code, count as their return address only (they have no stack
//! contract yet); the stacked arguments they remove on return are taken off again.

use std::collections::{HashMap, HashSet};

use aun_ir::IrProgram;

use crate::analysis::z80_sym;
use crate::lir::{ControlFlow, LirInst, LirItem, StackEffect, SymExpr};

/// Depth of one code label: the most bytes below `SP` at entry that its execution uses,
/// excluding the return address its caller pushed.
pub struct StackDepths<'a> {
    items: &'a [LirItem],
    labels: HashMap<&'a str, usize>,
    /// Labels defined more than once (e.g. in two overlay blobs); jumps to them are ambiguous.
    duplicates: HashSet<&'a str>,
    memo: HashMap<String, Result<u16, String>>,
    in_progress: HashSet<String>,
    /// External routine -> bytes of stacked arguments it removes before returning.
    externs: HashMap<String, u16>,
    /// Code labels whose address is taken as a value: the possible indirect targets.
    address_taken: Vec<String>,
    /// Instructions whose `jp`/`call` operand is rewritten at run time.
    patched: HashSet<usize>,
}

impl<'a> StackDepths<'a> {
    pub fn new(items: &'a [LirItem]) -> Self {
        let mut labels = HashMap::new();
        let mut duplicates = HashSet::new();
        for (i, it) in items.iter().enumerate() {
            if let LirItem::Label(l) = it
                && labels.insert(l.as_str(), i).is_some()
            {
                duplicates.insert(l.as_str());
            }
        }
        // A code label is one followed by an instruction (rather than data).
        let code_at = |l: &str| {
            labels.get(l).is_some_and(|&i: &usize| {
                items[i + 1..]
                    .iter()
                    .find(|it| !matches!(it, LirItem::Label(_) | LirItem::Blank | LirItem::Comment(_) | LirItem::Region(_)))
                    .is_some_and(|it| matches!(it, LirItem::Inst(_)))
            })
        };
        let mut address_taken: Vec<String> = address_taken_labels(items)
            .into_iter()
            .filter(|l| code_at(l))
            .collect();
        address_taken.sort();
        // A code label written to or loaded with an offset (`ld (stub + 1), hl`,
        // `ld de, stubs + 1` for a block copy) heads a run of patched `jp`/`call` stubs.
        let mut patched = HashSet::new();
        let mut mark = |e: &SymExpr, with_offset_only: bool| {
            let (SymExpr::Sym(l) | SymExpr::SymOffset(l, _)) = e else {
                return;
            };
            let offset = matches!(e, SymExpr::SymOffset(_, k) if *k != 0);
            if (offset || !with_offset_only) && code_at(l) {
                let start = labels[l.as_str()] + 1;
                for (j, it) in items.iter().enumerate().skip(start) {
                    match it {
                        LirItem::Label(_) | LirItem::Blank | LirItem::Comment(_) | LirItem::Region(_) => {}
                        LirItem::Inst(LirInst::Jp { cond: None, .. } | LirInst::Call { .. }) => {
                            patched.insert(j);
                        }
                        _ => break,
                    }
                }
            }
        };
        for it in items {
            match it {
                LirItem::Inst(LirInst::Ld16Imm { val, .. }) => mark(val, true),
                LirItem::Inst(
                    LirInst::Ld16Mem { addr, .. }
                    | LirInst::St16Mem { addr, .. }
                    | LirInst::LdMem8 { addr, .. }
                    | LirInst::StMem8 { addr, .. },
                ) => mark(addr, false),
                _ => {}
            }
        }
        Self {
            items,
            labels,
            duplicates,
            memo: HashMap::new(),
            in_progress: HashSet::new(),
            externs: HashMap::new(),
            address_taken,
            patched,
        }
    }

    /// Treats these symbols (and absolute addresses) as external routines of depth 0 that
    /// remove the given bytes of stacked arguments.
    pub fn with_externs(mut self, externs: HashMap<String, u16>) -> Self {
        self.externs = externs;
        self
    }

    fn is_extern(&self, target: &str) -> bool {
        !self.labels.contains_key(target)
            && (self.externs.contains_key(target) || crate::lir::parse_u16(target).is_some())
    }

    /// Deepest entry among the possible indirect targets.
    fn any_target_depth(&mut self) -> Result<u16, String> {
        let mut deepest = 0u16;
        for l in self.address_taken.clone() {
            deepest = deepest.max(self.depth(&l)?);
        }
        Ok(deepest)
    }

    pub fn has_label(&self, label: &str) -> bool {
        self.labels.contains_key(label)
    }

    /// Bytes below the entry `SP` used by code entered at `label`, or why it cannot be bounded.
    pub fn depth(&mut self, label: &str) -> Result<u16, String> {
        if let Some(r) = self.memo.get(label) {
            return r.clone();
        }
        if !self.in_progress.insert(label.to_string()) {
            return Err(format!("`{label}` is reached recursively"));
        }
        let r = match self.labels.get(label) {
            _ if self.duplicates.contains(label) => {
                Err(format!("`{label}` is defined more than once"))
            }
            Some(&i) => self.walk(i + 1, label),
            None => Err(format!("`{label}` is not in the analyzed code")),
        };
        self.in_progress.remove(label);
        self.memo.insert(label.to_string(), r.clone());
        r
    }

    fn walk(&mut self, start: usize, entry: &str) -> Result<u16, String> {
        let items = self.items;
        let mut seen: HashMap<usize, i32> = HashMap::new();
        let mut work: Vec<(usize, i32)> = vec![(start, 0)];
        let mut max_depth: i32 = 0;
        while let Some((mut i, mut d)) = work.pop() {
            loop {
                if i >= items.len() {
                    break;
                }
                match seen.get(&i) {
                    Some(&prev) if prev == d => break,
                    Some(&prev) => {
                        return Err(format!(
                            "`{entry}` reaches the same instruction with stack depths {prev} and {d}"
                        ));
                    }
                    None => {
                        seen.insert(i, d);
                    }
                }
                max_depth = max_depth.max(d);
                let inst = match &items[i] {
                    LirItem::Inst(inst) => inst,
                    // Labels, comments and equates fall through to the next item.
                    LirItem::Label(_) | LirItem::Blank | LirItem::Comment(_) | LirItem::Region(_) | LirItem::Equ(..) => {
                        i += 1;
                        continue;
                    }
                    LirItem::Org(_) | LirItem::DataBytes(_) | LirItem::DataWords(_) => {
                        return Err(format!("`{entry}` runs into data"));
                    }
                };
                let effects = inst.effects();
                // Control-flow stack effects are handled at the call/return
                // boundary below, not as an enduring change in the caller.
                if effects.flow == ControlFlow::Next {
                    match effects.stack {
                        StackEffect::Adjust(delta) => d -= i32::from(delta),
                        StackEffect::Assign => return Err(format!("`{entry}` loads SP")),
                        StackEffect::Unknown | StackEffect::ConditionalAdjust(_) => {
                            return Err(format!("`{entry}` has an unknown SP change"));
                        }
                    }
                }
                match effects.flow {
                    ControlFlow::Call { .. } if self.patched.contains(&i) => {
                        let callee = self.any_target_depth()?;
                        max_depth =
                            max_depth.max(d + call_stack_bytes(effects.stack) + i32::from(callee));
                    }
                    ControlFlow::Branch {
                        conditional: false, ..
                    } if self.patched.contains(&i) && matches!(inst, LirInst::Jp { .. }) => {
                        let target = self.any_target_depth()?;
                        max_depth = max_depth.max(d + i32::from(target));
                        break;
                    }
                    ControlFlow::Call { target, .. } if self.is_extern(target) => {
                        max_depth = max_depth.max(d + call_stack_bytes(effects.stack));
                        d -= i32::from(self.externs.get(target).copied().unwrap_or(0));
                    }
                    ControlFlow::Call { target, .. } => {
                        let callee = self.depth(target)?;
                        max_depth =
                            max_depth.max(d + call_stack_bytes(effects.stack) + i32::from(callee));
                    }
                    ControlFlow::Branch {
                        conditional,
                        target,
                    } if self.is_extern(target) && !matches!(inst, LirInst::Djnz(_)) => {
                        // A tail jump into an external routine returns to our caller.
                        if !conditional {
                            break;
                        }
                    }
                    ControlFlow::Branch {
                        conditional,
                        target,
                    } => {
                        let Some(&t) = self.labels.get(target) else {
                            return Err(format!("`{entry}` jumps to `{target}` outside the code"));
                        };
                        if self.duplicates.contains(target) {
                            return Err(format!("`{target}` is defined more than once"));
                        }
                        if !conditional {
                            i = t;
                            continue;
                        }
                        work.push((t, d));
                    }
                    ControlFlow::Indirect { .. } => {
                        let target = self.any_target_depth()?;
                        max_depth = max_depth.max(d + i32::from(target));
                        break;
                    }
                    ControlFlow::Return { conditional: false } => break,
                    ControlFlow::Unknown => {
                        let text = match inst {
                            LirInst::Raw(text) => text.trim().to_string(),
                            _ => inst.format_zilog(),
                        };
                        return Err(format!("`{entry}` contains unparsed `{text}`"));
                    }
                    // Preserve the existing conservative fallthrough at HALT.
                    ControlFlow::Next
                    | ControlFlow::Return { conditional: true }
                    | ControlFlow::Halt => {}
                }
                i += 1;
            }
        }
        Ok(u16::try_from(max_depth.max(0)).unwrap_or(u16::MAX))
    }
}

fn call_stack_bytes(stack: StackEffect) -> i32 {
    i32::from(
        stack
            .max_push_bytes()
            .expect("CALL must describe its return-address push"),
    )
}

/// Program-wide bound on the hardware stack from final code: the deepest entry into any
/// non-interrupt function (or `extra_roots`, e.g. C entry wrappers), plus for each interrupt
/// priority the deepest of its handlers, since handlers of different priorities can nest.
/// Every entry counts the 2-byte return address (or interrupt `PC` push) above it.
pub fn program_bound(
    items: &[LirItem],
    program: &IrProgram,
    extra_roots: &[String],
) -> Result<u16, String> {
    let externs: HashMap<String, u16> = program
        .externs
        .iter()
        .map(|e| {
            let stacked = e
                .params
                .iter()
                .filter(|(_, _, loc)| loc.eq_ignore_ascii_case("stack"))
                .map(|(_, ty, _)| program.type_size(ty))
                .sum();
            (e.name.clone(), stacked)
        })
        .collect();
    let mut sd = StackDepths::new(items).with_externs(externs);
    let mut main = 0u16;
    let mut groups: std::collections::BTreeMap<u8, u16> = std::collections::BTreeMap::new();
    for f in &program.functions {
        if f.is_test || f.blocks.is_empty() {
            continue;
        }
        let sym = z80_sym(&f.name);
        if !sd.has_label(&sym) {
            continue;
        }
        let total = sd.depth(&sym)?.saturating_add(2);
        match program.isr_priority(f) {
            Some(prio) => {
                let g = groups.entry(prio).or_default();
                *g = (*g).max(total);
            }
            None => main = main.max(total),
        }
    }
    for root in extra_roots {
        main = main.max(sd.depth(root)?.saturating_add(2));
    }
    Ok(groups.values().fold(main, |acc, &g| acc.saturating_add(g)))
}

/// Labels whose address is taken as a value (`ld rr, label` or a `.dw` table entry).
pub fn address_taken_labels(items: &[LirItem]) -> HashSet<String> {
    let mut out = HashSet::new();
    let mut note = |e: &SymExpr| {
        if let SymExpr::Sym(s) | SymExpr::SymOffset(s, 0) = e {
            out.insert(s.clone());
        }
    };
    for it in items {
        match it {
            LirItem::Inst(LirInst::Ld16Imm { val, .. }) => note(val),
            LirItem::DataWords(ws) => ws.iter().for_each(&mut note),
            _ => {}
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lir::parse_zilog_to_lir;

    fn depth_of(src: &str, label: &str) -> Result<u16, String> {
        let items = parse_zilog_to_lir(src);
        StackDepths::new(&items).depth(label)
    }

    #[test]
    fn counts_pushes_calls_and_branches() {
        let src = "\
f:
    push ix
    jr z, f_bb1
    push hl
    call g
    pop hl
f_bb1:
    pop ix
    ret
g:
    push bc
    push de
    pop de
    pop bc
    ret
";
        // push ix (2) + push hl (2) + return address (2) + g's two pushes (4).
        assert_eq!(depth_of(src, "f"), Ok(10));
        assert_eq!(depth_of(src, "g"), Ok(4));
    }

    #[test]
    fn follows_tail_jumps_and_sp_adjustments() {
        let src = "\
f:
    dec sp
    dec sp
    inc sp
    inc sp
    jp g
g:
    push af
    pop af
    ret
";
        assert_eq!(depth_of(src, "f"), Ok(2));
    }

    #[test]
    fn conditional_calls_and_stack_exchanges_use_instruction_local_effects() {
        let src = "f:\n    call z, g\n    ret nz\n    dec sp\n    inc sp\n    ret\ng:\n    push ix\n    ex (sp), hl\n    pop ix\n    ret\n";
        // The conditional call may take its 2-byte return address plus g's
        // 2-byte push. EX touches stack memory without changing SP.
        assert_eq!(depth_of(src, "f"), Ok(4));
        assert_eq!(depth_of(src, "g"), Ok(2));
    }

    #[test]
    fn externals_count_their_return_address_only() {
        let items = parse_zilog_to_lir("f:\n    push hl\n    call ext\n    pop hl\n    jp ext\n");
        let mut sd = StackDepths::new(&items).with_externs(HashMap::from([("ext".to_string(), 0)]));
        assert_eq!(sd.depth("f"), Ok(4));
        let dup = parse_zilog_to_lir("f:\n    jp g\ng:\n    ret\ng:\n    push hl\n    ret\n");
        assert!(StackDepths::new(&dup).depth("f").is_err());
    }

    #[test]
    fn stacked_extern_arguments_and_indirect_targets() {
        // `ext` removes its 3 bytes of stacked arguments, so the join sees one depth.
        let items = parse_zilog_to_lir(
            "f:\n    jr z, f_bb1\n    push hl\n    push af\n    inc sp\n    call ext\nf_bb1:\n    ret\n",
        );
        let mut sd = StackDepths::new(&items).with_externs(HashMap::from([("ext".to_string(), 3)]));
        assert_eq!(sd.depth("f"), Ok(5));
        // `jp (hl)` and a rewritten stub may reach any address-taken label: `h` is the deepest.
        let src = "\
f:
    ld hl, g
    ld de, h
    jp (hl)
s:
    ld (stub + 1), hl
    call stub
    ret
stub:
    jp g
g:
    ret
h:
    push bc
    pop bc
    ret
";
        let items = parse_zilog_to_lir(src);
        let mut sd = StackDepths::new(&items);
        assert_eq!(sd.depth("f"), Ok(2));
        assert_eq!(sd.depth("s"), Ok(4));
    }

    #[test]
    fn refuses_what_it_cannot_bound() {
        assert!(depth_of("f:\n    ld sp, hl\n    ret\n", "f").is_err());
        assert!(depth_of("f:\n    call ext\n    ret\n", "f").is_err());
        assert!(depth_of("f:\n    call f\n    ret\n", "f").is_err());
        // A loop that pushes every iteration has no bound.
        assert!(depth_of("f:\nf_bb1:\n    push hl\n    jr f_bb1\n", "f").is_err());
    }
}
