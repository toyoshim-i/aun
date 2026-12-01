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
//! operand the code rewrites at run time (state-dispatch stubs), requires an explicit complete
//! target set; address-taking alone is not a proof. It refuses, rather than
//! guesses, when it meets something it cannot bound: `SP` loaded from a register or memory,
//! unparsed inline assembly, a call or jump to a symbol outside the code, recursion, or a loop
//! that does not return `SP` to the same depth. Declared external routines, whose bodies are
//! not part of the analyzed code, remain explicit unknowns. A caller may opt into an
//! explicit zero-body-depth external contract through StackDepths::with_externs.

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
    /// A caller-supplied complete target set; address-taking alone is not a proof.
    indirect_targets: Option<Vec<String>>,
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
            indirect_targets: None,
            patched,
        }
    }

    /// Treats these symbols (and absolute addresses) as external routines of depth 0 that
    /// remove the given bytes of stacked arguments.
    pub fn with_externs(mut self, externs: HashMap<String, u16>) -> Self {
        self.externs = externs;
        self.memo.clear();
        self
    }

    fn is_extern(&self, target: &str) -> bool {
        !self.labels.contains_key(target)
            && self.externs.contains_key(target)
    }

    /// Supply a proven complete target set for indirect/rewritten dispatch.
    /// The compiler does not infer this contract merely from address-taking.
    pub fn with_indirect_targets(mut self, targets:Vec<String>)->Self {
        self.indirect_targets=Some(targets);self.memo.clear();self
    }

    fn any_target_depth(&mut self) -> Result<u16, String> {
        let targets=self.indirect_targets.clone().filter(|targets|!targets.is_empty())
            .ok_or_else(||"indirect target set has no proven contract".to_string())?;
        let mut deepest=0;
        for target in targets {deepest=deepest.max(self.depth(&target)?);}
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
                // The entry return address is at entry-SP .. entry-SP+2.
                // Once code reads it into a register or overwrites it, treating
                // a later RET as a normal return requires a value-flow proof.
                if matches!(inst,LirInst::Pop(_)) && (-2..2).contains(&d) {
                    return Err(format!("{entry} pops its entry return address; saved-return tracking is unknown"));
                }
                for access in effects.memory.iter().flatten() {
                    use crate::lir::{MemoryAddress,MemoryKind,MemorySize,Reg16};
                    if access.kind!=MemoryKind::Read
                        && let MemoryAddress::Indirect{base:Reg16::SP,displacement}=access.address {
                        let start=-d+i32::from(displacement);
                        let size=match access.size {MemorySize::Bytes(n)=>i32::from(n),_=>return Err(format!("{entry} has an unknown stack write"))};
                        if start<2 && start+size>0 {
                            return Err(format!("{entry} overwrites its entry return address"));
                        }
                    }
                }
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
                            self.memo.entry(target.to_string()).or_insert_with(||Err("target is outside the analyzed code".into()));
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
                        if d!=0 {return Err(format!("{entry} jumps indirectly with live stack data"));}
                        let target = self.any_target_depth()?;
                        max_depth = max_depth.max(d + i32::from(target));
                        break;
                    }
                    ControlFlow::Return { conditional } if d!=0 => {
                        // PUSH target; RET is an indirect tail jump, not a
                        // return. Only this balanced shape can reuse the entry
                        // return address for a callee with a complete target set.
                        if d!=2 {return Err(format!("{entry} returns at unknown stack depth {d}"));}
                        let target=self.any_target_depth()?;
                        max_depth=max_depth.max(i32::from(target));
                        if !conditional {break;}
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
        u16::try_from(max_depth.max(0)).map_err(|_|format!("stack usage from {entry} exceeds 65535 bytes"))
    }
}

fn call_stack_bytes(stack: StackEffect) -> i32 {
    i32::from(
        stack
            .max_push_bytes()
            .expect("CALL must describe its return-address push"),
    )
}

/// A symbol whose stack use could not be bounded, with the unresolved cause.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StackUnknown {
    pub symbol: String,
    pub reason: String,
}

/// Known function bounds and unresolved dependencies. The known contribution is
/// never a whole-program upper bound when unresolved symbols remain.
#[derive(Debug, Clone, Default)]
pub struct StackAnalysis {
    /// A proven whole-program upper bound, absent if any entry is unresolved.
    pub max_stack_bytes: Option<u16>,
    /// Combined contribution of bounded entries; never a whole-program bound when unknowns remain.
    pub known_stack_bytes: u16,
    /// Includes the entry return address except for the hardware startup root.
    pub function_bounds: std::collections::BTreeMap<String, u16>,
    pub unknowns: Vec<StackUnknown>,
}
impl StackAnalysis {
    pub fn note_unknown(&mut self, symbol: String, reason: String) {
        if !self.unknowns.iter().any(|unknown| unknown.symbol == symbol) {
            self.unknowns.push(StackUnknown { symbol, reason });
            self.unknowns.sort_by(|a, b| a.symbol.cmp(&b.symbol));
        }
        self.max_stack_bytes = None;
    }
}
pub fn format_bound(bound: Option<u16>) -> String {
    bound.map_or_else(|| "unknown".into(), |n| n.to_string())
}
impl std::fmt::Display for StackAnalysis {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.max_stack_bytes {
            Some(n) => write!(f, "{n}"),
            None => write!(f, "unknown"),
        }
    }
}

pub fn analyze_program(
    items: &[LirItem],
    program: &IrProgram,
    extra_roots: &[String],
) -> StackAnalysis {
    // External bodies and numeric targets have no implicit zero-stack contract.
    let mut sd = StackDepths::new(items);
    let mut main = 0u16;
    let mut groups = std::collections::BTreeMap::<u8, u16>::new();
    let mut function_bounds = std::collections::BTreeMap::new();
    let mut failures = std::collections::BTreeMap::new();
    let mut roots = Vec::new();
    for f in &program.functions {
        if f.is_test || f.blocks.is_empty() {
            continue;
        }
        let sym = z80_sym(&f.name);
        if sd.has_label(&sym) {
            roots.push((sym, program.isr_priority(f), 2u16));
        }
    }
    roots.extend(extra_roots.iter().cloned().map(|s| (s, None, 2u16)));
    // The generated hardware entry is reached without a caller return address.
    if sd.has_label("__aun_start") {
        roots.push(("__aun_start".into(), None, 0));
    }
    for (symbol, priority, entry_bytes) in roots {
        let bound = sd.depth(&symbol).and_then(|n| {
            n.checked_add(entry_bytes)
                .ok_or_else(|| "entry return address exceeds stack address space".into())
        });
        match bound {
            Ok(n) => {
                function_bounds.insert(symbol, n);
                match priority {
                    Some(p) => {
                        let group = groups.entry(p).or_default();
                        *group = (*group).max(n);
                    }
                    None => main = main.max(n),
                }
            }
            Err(reason) => {
                failures.insert(symbol, reason);
            }
        }
    }
    for (index, item) in items.iter().enumerate() {
        if sd.patched.contains(&index) {
            continue;
        }
        if let LirItem::Inst(inst) = item {
            if let ControlFlow::Call { target, .. } | ControlFlow::Branch { target, .. } =
                inst.effects().flow
            {
                if !sd.labels.contains_key(target) {
                    failures
                        .entry(target.to_string())
                        .or_insert_with(|| "target is outside the analyzed code".into());
                }
            }
        }
    }
    for (symbol, result) in sd.memo {
        if let Err(reason) = result {
            failures.entry(symbol).or_insert(reason);
        }
    }
    let total = groups.values().try_fold(main, |sum, n| sum.checked_add(*n));
    if total.is_none() {
        failures.insert(
            "interrupt nesting".into(),
            "combined stack usage exceeds 65535 bytes".into(),
        );
    }
    let unknowns = failures
        .into_iter()
        .map(|(symbol, reason)| StackUnknown { symbol, reason })
        .collect::<Vec<_>>();
    StackAnalysis {
        max_stack_bytes: if unknowns.is_empty() { total } else { None },
        known_stack_bytes: total.unwrap_or(u16::MAX),
        function_bounds,
        unknowns,
    }
}

pub fn program_bound(
    items: &[LirItem],
    program: &IrProgram,
    extra_roots: &[String],
) -> Result<u16, String> {
    let report = analyze_program(items, program, extra_roots);
    report.max_stack_bytes.ok_or_else(|| {
        report
            .unknowns
            .iter()
            .map(|u| format!("{}: {}", u.symbol, u.reason))
            .collect::<Vec<_>>()
            .join("; ")
    })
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
        let mut sd = StackDepths::new(&items).with_indirect_targets(vec!["g".into(),"h".into()]);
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


#[cfg(test)]
mod report_tests {
    use super::*;
    use crate::lir::parse_zilog_to_lir;

    #[test]
    fn unknown_dependencies_do_not_hide_known_function_bounds() {
        let program=aun_front::compile_str(0,"pub fn unknown() {} pub fn known() {}").unwrap();
        let items=parse_zilog_to_lir("unknown:\n call ext\n ret\nknown:\n push hl\n pop hl\n ret\n");
        let report=analyze_program(&items,&program,&[]);
        assert_eq!(report.max_stack_bytes,None);
        assert_eq!(report.known_stack_bytes,4);
        assert_eq!(report.function_bounds.get("known"),Some(&4));
        assert!(!report.function_bounds.contains_key("unknown"));
        assert!(report.unknowns.iter().any(|u|u.symbol=="ext"));
        assert!(report.unknowns.iter().any(|u|u.symbol=="unknown"));
    }

    #[test]
    fn return_based_dispatch_is_not_mistaken_for_a_return() {
        let items=parse_zilog_to_lir("caller:\n push ix\n call dispatch\n pop ix\n ret\ndispatch:\n push hl\n pop hl\n push de\n ret\nhandler:\n push ix\n push hl\n pop hl\n pop ix\n ret\n");
        assert!(StackDepths::new(&items).depth("caller").is_err());
        let mut analyzer=StackDepths::new(&items).with_indirect_targets(vec!["handler".into()]);
        assert_eq!(analyzer.depth("caller"),Ok(8)); // Plus the caller's 2-byte return address.
        for body in ["ex (sp), hl\n ret","pop hl\n push de\n ret"] {
            let items=parse_zilog_to_lir(&format!("f:\n {body}\n"));
            assert!(StackDepths::new(&items).depth("f").is_err(),"{body}");
        }
        let staging=parse_zilog_to_lir("f:\n push de\n ex (sp), hl\n pop de\n ret\n");
        assert_eq!(StackDepths::new(&staging).depth("f"),Ok(2));
    }

    #[test]
    fn changing_an_explicit_target_contract_invalidates_cached_depths() {
        let items=parse_zilog_to_lir("f:\n jp (hl)\ng:\n ret\nh:\n push bc\n pop bc\n ret\n");
        let mut analyzer=StackDepths::new(&items).with_indirect_targets(vec!["g".into()]);
        assert_eq!(analyzer.depth("f"),Ok(0));
        let mut analyzer=analyzer.with_indirect_targets(vec!["h".into()]);
        assert_eq!(analyzer.depth("f"),Ok(2));
    }

    #[test]
    fn recursion_numeric_targets_and_empty_indirect_sets_are_explicit_unknowns() {
        let program=aun_front::compile_str(0,"pub fn f() {}").unwrap();
        for body in ["call f\n ret","call 0x1234\n ret","jp (hl)","ld hl, g\n jp (hl)\ng:\n ret","ld sp, hl\n ret"] {
            let items=parse_zilog_to_lir(&format!("f:\n {body}\n"));
            let report=analyze_program(&items,&program,&[]);
            assert!(report.max_stack_bytes.is_none(),"{body}");
            assert!(!report.unknowns.is_empty(),"{body}");
        }
        let tail=parse_zilog_to_lir("f:\n jp f\n");
        assert_eq!(analyze_program(&tail,&program,&[]).max_stack_bytes,Some(2));
    }
}
