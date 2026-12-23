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

mod code_labels;
mod register_advance;
mod switch;
mod targets;

use code_labels::{item_byte_len, parse_dot_relative_target, resolve_dot_relative_idx};

#[derive(Debug, Clone, PartialEq, Eq)]
struct DepthOutcome {
    bytes: u16,
    local_bytes: u16,
    unknown: Option<String>,
    rec_backedges: Vec<(String, u16)>,
    /// Distinct ways the walked code returns to its caller (#505 / #506):
    /// `(cleanup, skip)` = caller stack bytes dropped (callee cleanup) and bytes the return
    /// address was advanced past the call (inline arguments; `None` if not a constant).
    exits: Vec<(i32, Option<i32>)>,
    /// Continuations after discarding this call's return address; resume in the caller.
    escapes: Vec<(usize, i32)>,
    /// #518: the only unknown is a `jp (rr)` through the value `rr` held at entry; a caller
    /// that knows that code label can measure this code again with it.
    entry_dep: Option<crate::lir::Reg16>,
}

/// #518: placeholder for "the value this register held at entry" in the code-label tracking.
const ENTRY_VALUE: &str = "\u{0}entry";

/// #518: an entry register known to hold a code label (`true` if an offset was added).
type EntryCtx = (crate::lir::Reg16, String, bool);

/// A compiler-enforced recursion bound proven via `#[reentrant(max_depth = N)]`
/// with a terminating entry `if !recursion_budget_ok() { return ...; }` guard (#130).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EnforcedRecursion {
    pub symbol: String,
    pub max_depth: u16,
    pub per_frame_bytes: u16,
    pub total_bytes: u16,
}

/// User-declared stack contracts (from `#[stack(N)]` on `extern "asm"` or
/// `[stack.externs]` / `[stack.indirect]` in `aun.toml`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct StackContract {
    /// Entries allowed to hand off to a fresh stack without returning.
    pub noreturn_switches: std::collections::BTreeSet<String>,
    /// Declared max stack bytes (excluding caller's 2-byte CALL return address)
    /// for out-of-image symbols, normalized absolute addresses (e.g. `"0xC000"`),
    /// or external startup modules (e.g. `"<startup:crt0.s>"` or `"crt0.s"`).
    pub extern_bytes: std::collections::BTreeMap<String, u16>,
    /// Declared max stack bytes for indirect dispatch inside a given function symbol.
    pub indirect_max_bytes: std::collections::BTreeMap<String, u16>,
    /// Declared complete target set for indirect dispatch inside a given function symbol.
    pub indirect_targets: std::collections::BTreeMap<String, Vec<String>>,
}

/// Normalizes a numeric Z80 target expression (`0xC000`, `$C000`, `0C000h`, `#0xC000`,
/// or decimal) to canonical uppercase `"0xNNNN"` form; leaves symbolic names unchanged.
pub fn normalize_stack_target(raw: &str) -> String {
    let s = raw.trim().trim_start_matches('#').trim();
    if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X"))
        && let Ok(v) = u16::from_str_radix(hex, 16)
    {
        return format!("0x{v:04X}");
    }
    if let Some(hex) = s.strip_prefix('$')
        && let Ok(v) = u16::from_str_radix(hex, 16)
    {
        return format!("0x{v:04X}");
    }
    if let Some(hex) = s.strip_suffix('h').or_else(|| s.strip_suffix('H'))
        && !hex.is_empty()
        && hex.bytes().next().is_some_and(|b| b.is_ascii_digit())
        && let Ok(v) = u16::from_str_radix(hex, 16)
    {
        return format!("0x{v:04X}");
    }
    if !s.is_empty()
        && s.bytes().all(|b| b.is_ascii_digit())
        && let Ok(v) = s.parse::<u16>()
    {
        return format!("0x{v:04X}");
    }
    s.to_string()
}

/// Depth of one code label: the most bytes below `SP` at entry that its execution uses,
/// excluding the return address its caller pushed.
pub struct StackDepths<'a> {
    items: &'a [LirItem],
    labels: HashMap<&'a str, usize>,
    /// Labels defined more than once (e.g. in two overlay blobs); jumps to them are ambiguous.
    duplicates: HashSet<&'a str>,
    /// Numeric `.equ` constants defined in `items`.
    equs: HashMap<&'a str, u16>,
    /// Jump sites resolved to copied local stubs inside `check_switch` (#531).
    resolved_switch_jumps: HashSet<usize>,
    memo: HashMap<String, DepthOutcome>,
    in_progress: HashSet<String>,
    /// External routine -> bytes of stacked arguments it removes before returning.
    externs: HashMap<String, u16>,
    /// Callee-cleanup externs (SDCC `--sdcccall 1` `in stack` params) -> arg bytes removed on return.
    callee_cleanup_bytes: HashMap<String, u16>,
    /// User-declared external stack contracts: normalized target -> (max_bytes, assumption detail).
    extern_contracts: HashMap<String, (u16, String)>,
    /// User-declared indirect dispatch max bytes per entry symbol.
    indirect_site_max_bytes: HashMap<String, (u16, String)>,
    /// User-declared indirect dispatch target sets per entry symbol.
    indirect_site_targets: HashMap<String, (Vec<String>, String)>,
    noreturn_switches: std::collections::BTreeSet<String>,
    /// Assumptions actually relied on during analysis (symbol -> detail).
    used_assumptions: std::collections::BTreeMap<String, String>,
    switch_roots: std::collections::BTreeMap<(String, u16), u16>,
    /// Compiler-enforced recursion budgets (`symbol -> max_depth`).
    enforced_max_depths: HashMap<String, u16>,
    /// Declared but unenforced recursion budgets (`symbol -> max_depth`) for diagnostics.
    unenforced_max_depths: HashMap<String, u16>,
    /// Enforced recursion bounds proven during analysis.
    resolved_recursions: std::collections::BTreeMap<String, EnforcedRecursion>,
    /// A caller-supplied complete target set; address-taking alone is not a proof.
    indirect_targets: Option<Vec<String>>,
    /// Instructions whose `jp`/`call` operand is rewritten at run time.
    patched: HashSet<usize>,
}

impl<'a> StackDepths<'a> {
    pub fn new(items: &'a [LirItem]) -> Self {
        let mut labels = HashMap::new();
        let mut duplicates = HashSet::new();
        let mut equs = HashMap::new();
        for (i, it) in items.iter().enumerate() {
            match it {
                LirItem::Label(l) if labels.insert(l.as_str(), i).is_some() => {
                    duplicates.insert(l.as_str());
                }
                LirItem::Equ(name, val) => {
                    equs.insert(name.as_str(), *val);
                }
                _ => {}
            }
        }
        // A code label is one followed by an instruction (rather than data).
        let code_at = |l: &str| {
            labels.get(l).is_some_and(|&i: &usize| {
                items[i + 1..]
                    .iter()
                    .find(|it| {
                        !matches!(
                            it,
                            LirItem::Label(_)
                                | LirItem::Blank
                                | LirItem::Comment(_)
                                | LirItem::Region(_)
                        )
                    })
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
                        LirItem::Label(_)
                        | LirItem::Blank
                        | LirItem::Comment(_)
                        | LirItem::Region(_) => {}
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
                LirItem::Inst(
                    LirInst::Ld16Imm { val, .. } | LirInst::Ld8SymHi { sym: val, .. },
                ) => {
                    mark(val, true);
                }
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
            equs,
            resolved_switch_jumps: HashSet::new(),
            memo: HashMap::new(),
            in_progress: HashSet::new(),
            externs: HashMap::new(),
            callee_cleanup_bytes: HashMap::new(),
            extern_contracts: HashMap::new(),
            indirect_site_max_bytes: HashMap::new(),
            indirect_site_targets: HashMap::new(),
            noreturn_switches: Default::default(),
            switch_roots: Default::default(),
            used_assumptions: std::collections::BTreeMap::new(),
            enforced_max_depths: HashMap::new(),
            unenforced_max_depths: HashMap::new(),
            resolved_recursions: std::collections::BTreeMap::new(),
            indirect_targets: None,
            patched,
        }
    }

    pub fn with_enforced_recursions(
        mut self,
        enforced: HashMap<String, u16>,
        unenforced: HashMap<String, u16>,
    ) -> Self {
        self.enforced_max_depths = enforced;
        self.unenforced_max_depths = unenforced;
        self.memo.clear();
        self
    }

    /// Treats these symbols (and absolute addresses) as external routines of depth 0 that
    /// remove the given bytes of stacked arguments.
    pub fn with_externs(mut self, externs: HashMap<String, u16>) -> Self {
        self.externs = externs;
        self.memo.clear();
        self
    }

    pub fn with_extern_contracts(mut self, contracts: HashMap<String, (u16, String)>) -> Self {
        self.extern_contracts = contracts;
        self.memo.clear();
        self
    }

    /// Records the number of stacked argument bytes cleaned up by callee-cleanup externs
    /// (SDCC `--sdcccall 1` `in stack` parameters) on return, without implying a zero-depth body.
    pub fn with_callee_cleanup_bytes(mut self, cleanup: HashMap<String, u16>) -> Self {
        self.callee_cleanup_bytes = cleanup;
        self.memo.clear();
        self
    }

    pub fn with_indirect_site_contracts(
        mut self,
        max_bytes: HashMap<String, (u16, String)>,
        targets: HashMap<String, (Vec<String>, String)>,
    ) -> Self {
        self.indirect_site_max_bytes = max_bytes;
        self.indirect_site_targets = targets;
        self.memo.clear();
        self
    }

    fn lookup_extern_contract(&self, target: &str) -> Option<(String, u16, String)> {
        let norm = normalize_stack_target(target);
        if let Some((b, detail)) = self.extern_contracts.get(&norm) {
            return Some((norm, *b, detail.clone()));
        }
        if let Some(stripped) = norm.strip_prefix('_')
            && let Some((b, detail)) = self.extern_contracts.get(stripped)
        {
            return Some((norm, *b, detail.clone()));
        }
        let prefixed = format!("_{norm}");
        if let Some((b, detail)) = self.extern_contracts.get(&prefixed) {
            return Some((prefixed, *b, detail.clone()));
        }
        None
    }

    fn lookup_callee_cleanup(&self, target: &str) -> u16 {
        let norm = normalize_stack_target(target);
        if let Some(&b) = self.callee_cleanup_bytes.get(&norm) {
            return b;
        }
        if let Some(stripped) = norm.strip_prefix('_')
            && let Some(&b) = self.callee_cleanup_bytes.get(stripped)
        {
            return b;
        }
        let prefixed = format!("_{norm}");
        if let Some(&b) = self.callee_cleanup_bytes.get(&prefixed) {
            return b;
        }
        0
    }

    fn is_extern(&self, target: &str) -> bool {
        !self.labels.contains_key(target) && self.externs.contains_key(target)
    }

    /// Supply a proven complete target set for indirect/rewritten dispatch.
    /// The compiler does not infer this contract merely from address-taking.
    pub fn with_indirect_targets(mut self, targets: Vec<String>) -> Self {
        self.indirect_targets = Some(targets);
        self.memo.clear();
        self
    }

    fn any_target_depth(&mut self, entry: &str) -> DepthOutcome {
        fn lookup_key<V>(map: &HashMap<String, V>, entry: &str) -> Option<String> {
            if map.contains_key(entry) {
                return Some(entry.to_string());
            }
            if let Some(s) = entry.strip_prefix('_')
                && map.contains_key(s)
            {
                return Some(s.to_string());
            }
            let pref = format!("_{entry}");
            if map.contains_key(&pref) {
                return Some(pref);
            }
            if map.contains_key("*") {
                return Some("*".to_string());
            }
            None
        }
        if let Some(k) = lookup_key(&self.indirect_site_max_bytes, entry) {
            let (bytes, detail) = self.indirect_site_max_bytes[&k].clone();
            self.used_assumptions.insert(entry.to_string(), detail);
            return DepthOutcome {
                bytes,
                local_bytes: 0,
                unknown: None,
                rec_backedges: Vec::new(),
                exits: Vec::new(),
                escapes: Vec::new(),
                entry_dep: None,
            };
        }
        let targets = if let Some(k) = lookup_key(&self.indirect_site_targets, entry) {
            let (ts, detail) = self.indirect_site_targets[&k].clone();
            if !ts.is_empty() && !detail.is_empty() {
                self.used_assumptions.insert(entry.to_string(), detail);
            }
            Some(ts)
        } else {
            self.indirect_targets.clone()
        };
        let Some(targets) = targets.filter(|targets| !targets.is_empty()) else {
            return DepthOutcome {
                bytes: 0,
                local_bytes: 0,
                unknown: Some("indirect target set has no proven contract".to_string()),
                rec_backedges: Vec::new(),
                exits: Vec::new(),
                escapes: Vec::new(),
                entry_dep: None,
            };
        };
        let mut deepest = 0u16;
        let mut first_unknown: Option<String> = None;
        let mut rec_backedges = Vec::new();
        for target in targets {
            let out = self.depth_outcome(&target);
            deepest = deepest.max(out.bytes);
            if first_unknown.is_none() {
                first_unknown = out.unknown.or_else(|| {
                    (!out.escapes.is_empty())
                        .then(|| format!("`{target}` escapes through an indirect call"))
                });
            }
            rec_backedges.extend(out.rec_backedges);
        }
        DepthOutcome {
            bytes: deepest,
            local_bytes: 0,
            unknown: first_unknown,
            rec_backedges,
            exits: Vec::new(),
            escapes: Vec::new(),
            entry_dep: None,
        }
    }

    pub fn has_label(&self, label: &str) -> bool {
        self.labels.contains_key(label)
    }

    fn depth_outcome(&mut self, label: &str) -> DepthOutcome {
        self.depth_outcome_ctx(label, None)
    }

    /// #518: depth of `label` entered with `ctx` (an entry register holding a known code label).
    fn depth_outcome_ctx(&mut self, label: &str, ctx: Option<EntryCtx>) -> DepthOutcome {
        let memo_key = match &ctx {
            None => label.to_string(),
            Some((r, lbl, off)) => format!(
                "{label}\u{0}{}={lbl}{}",
                r.as_str(),
                if *off { "+" } else { "" }
            ),
        };
        if let Some(r) = self.memo.get(&memo_key) {
            return r.clone();
        }
        if let Some((key, bytes, detail)) = self.lookup_extern_contract(label) {
            self.used_assumptions.insert(key, detail);
            let out = DepthOutcome {
                bytes,
                local_bytes: 0,
                unknown: None,
                rec_backedges: Vec::new(),
                exits: Vec::new(),
                escapes: Vec::new(),
                entry_dep: None,
            };
            self.memo.insert(memo_key, out.clone());
            return out;
        }
        if !self.in_progress.insert(label.to_string()) {
            if self.enforced_max_depths.contains_key(label) {
                return DepthOutcome {
                    bytes: 0,
                    local_bytes: 0,
                    unknown: None,
                    rec_backedges: vec![(label.to_string(), 0)],
                    exits: Vec::new(),
                    escapes: Vec::new(),
                    entry_dep: None,
                };
            }
            let reason = if let Some(&n) = self.unenforced_max_depths.get(label) {
                format!(
                    "`{label}` is reached recursively (`#[reentrant(max_depth = {n})]` is not enforced by a terminating entry `if !recursion_budget_ok() {{ return ...; }}` guard)"
                )
            } else {
                format!("`{label}` is reached recursively")
            };
            return DepthOutcome {
                bytes: 0,
                local_bytes: 0,
                unknown: Some(reason),
                rec_backedges: Vec::new(),
                exits: Vec::new(),
                escapes: Vec::new(),
                entry_dep: None,
            };
        }
        let mut r = match self.labels.get(label) {
            _ if self.duplicates.contains(label) => DepthOutcome {
                bytes: 0,
                local_bytes: 0,
                unknown: Some(format!("`{label}` is defined more than once")),
                rec_backedges: Vec::new(),
                exits: Vec::new(),
                escapes: Vec::new(),
                entry_dep: None,
            },
            Some(&i) => self.walk(i + 1, label, ctx),
            None => DepthOutcome {
                bytes: 0,
                local_bytes: 0,
                unknown: Some(format!("`{label}` is not in the analyzed code")),
                rec_backedges: Vec::new(),
                exits: Vec::new(),
                escapes: Vec::new(),
                entry_dep: None,
            },
        };
        self.in_progress.remove(label);
        let mut self_steps = Vec::new();
        let mut outer_backedges = Vec::new();
        for (anc, step) in r.rec_backedges.drain(..) {
            if anc == label {
                self_steps.push(step);
            } else {
                outer_backedges.push((anc, step));
            }
        }
        r.rec_backedges = outer_backedges;
        if !self_steps.is_empty()
            && let Some(&max_depth) = self.enforced_max_depths.get(label)
        {
            let per_frame_bytes = self_steps.into_iter().max().unwrap_or(0);
            let total = (max_depth as u32)
                .saturating_mul(per_frame_bytes as u32)
                .saturating_add(r.bytes as u32);
            if let Ok(total_u16) = u16::try_from(total) {
                r.bytes = r.bytes.max(total_u16);
                self.resolved_recursions.insert(
                    label.to_string(),
                    EnforcedRecursion {
                        symbol: label.to_string(),
                        max_depth,
                        per_frame_bytes,
                        total_bytes: r.bytes,
                    },
                );
            } else {
                r.bytes = u16::MAX;
                if r.unknown.is_none() {
                    r.unknown = Some(format!("stack usage from {label} exceeds 65535 bytes"));
                }
            }
        }
        if r.rec_backedges.is_empty() {
            self.memo.insert(memo_key, r.clone());
        }
        r
    }

    /// Bytes below the entry `SP` used by code entered at `label`, or why it cannot be bounded.
    pub fn depth(&mut self, label: &str) -> Result<u16, String> {
        let out = self.depth_outcome(label);
        match out.unknown {
            None if out.escapes.is_empty() => Ok(out.bytes),
            None => Err(format!("`{label}` escapes into its caller frame")),
            Some(reason) => Err(reason),
        }
    }

    fn walk(&mut self, start: usize, entry: &str, ctx: Option<EntryCtx>) -> DepthOutcome {
        use crate::lir::{Reg16, RegSet};
        #[derive(Debug, Clone, Copy, PartialEq, Eq)]
        enum RetState {
            /// Return address is on the stack at `entry_sp - base .. entry_sp - base + 2`,
            /// where `base <= 0` (`0` at entry, `-N` after callee-cleanup of `N` arg bytes).
            /// The second field is how far it was advanced past the call (#506).
            OnStack(i32, Option<i32>),
            /// Return address was popped into this register and has not yet been pushed back,
            /// advanced by the second field so far.
            InReg(Reg16, Option<i32>),
        }
        let items = self.items;
        // #517 / #518: code labels loaded into HL/IX/IY (`true` once an offset was added).
        type CodeRegs = Vec<(Reg16, String, bool)>;
        let mut seen: HashMap<usize, (i32, RetState, CodeRegs)> = HashMap::new();
        // HL/IX/IY start as "the value at entry" unless the caller supplied a code label.
        let entry_regs: CodeRegs = [Reg16::HL, Reg16::IX, Reg16::IY]
            .into_iter()
            .map(|r| match &ctx {
                Some((cr, lbl, off)) if *cr == r => (r, lbl.clone(), *off),
                _ => (r, ENTRY_VALUE.to_string(), false),
            })
            .collect();
        let mut work: Vec<(usize, i32, RetState, CodeRegs)> =
            vec![(start, 0, RetState::OnStack(0, Some(0)), entry_regs)];
        let mut entry_dep: Option<Reg16> = None;
        let mut entry_dep_conflict = false;
        let mut exits: Vec<(i32, Option<i32>)> = Vec::new();
        let mut escapes = Vec::new();
        let mut max_depth: i32 = 0;
        let mut max_local_depth: i32 = 0;
        let mut rec_backedges: Vec<(String, u16)> = Vec::new();
        let mut first_unknown: Option<String> = None;
        let mut note_unknown = |reason: String| {
            if first_unknown.is_none() {
                first_unknown = Some(reason);
            }
        };
        while let Some((mut i, mut d, mut ret_state, mut code_regs)) = work.pop() {
            loop {
                if i >= items.len() {
                    if matches!(ret_state, RetState::InReg(..)) {
                        note_unknown(format!(
                            "{entry} pops its entry return address; saved-return tracking is unknown"
                        ));
                    }
                    break;
                }
                match seen.get_mut(&i) {
                    // A merge keeps only the code labels every path agrees on; walk on again
                    // when that drops one.
                    Some((prev_d, prev_ret, prev_regs))
                        if *prev_d == d && *prev_ret == ret_state =>
                    {
                        let met: CodeRegs = prev_regs
                            .iter()
                            .filter(|e| code_regs.contains(e))
                            .cloned()
                            .collect();
                        if met.len() == prev_regs.len() {
                            break;
                        }
                        *prev_regs = met.clone();
                        code_regs = met;
                    }
                    Some(&mut (prev_d, _, _)) if prev_d != d => {
                        note_unknown(format!(
                            "`{entry}` reaches the same instruction with stack depths {prev_d} and {d}"
                        ));
                        break;
                    }
                    Some(_) => {
                        note_unknown(format!(
                            "`{entry}` reaches the same instruction with inconsistent return-address tracking"
                        ));
                        break;
                    }
                    None => {
                        seen.insert(i, (d, ret_state, code_regs.clone()));
                    }
                }
                max_depth = max_depth.max(d);
                max_local_depth = max_local_depth.max(d);
                let inst = match &items[i] {
                    LirItem::Inst(inst) => inst,
                    // Labels, comments and equates fall through to the next item.
                    LirItem::Label(_)
                    | LirItem::Blank
                    | LirItem::Comment(_)
                    | LirItem::Region(_)
                    | LirItem::Equ(..) => {
                        i += 1;
                        continue;
                    }
                    LirItem::Org(_)
                    | LirItem::Bndry(_)
                    | LirItem::DataBytes(_)
                    | LirItem::DataWords(_) => {
                        note_unknown(format!("`{entry}` runs into data"));
                        break;
                    }
                };
                let mut effects = inst.effects();
                // #507: known SP/PC-neutral raw asm keeps its conservative register effects.
                if let LirInst::Raw(text) = inst
                    && is_stack_neutral_raw(text)
                {
                    effects.stack = StackEffect::Adjust(0);
                    effects.flow = ControlFlow::Next;
                }
                // Track the return address across callee-cleanup wrappers (e.g.
                // sdcccall(1) `pop iy; ...; push iy`) while rejecting clobbers,
                // partial pops, or returns/calls while the return address is off-stack.
                match ret_state {
                    RetState::OnStack(ret_base, adv) => {
                        let d_rel = d - ret_base;
                        if let LirInst::Pop(reg) = inst {
                            if d_rel == 0
                                && matches!(
                                    reg,
                                    Reg16::BC | Reg16::DE | Reg16::HL | Reg16::IX | Reg16::IY
                                )
                            {
                                ret_state = RetState::InReg(*reg, adv);
                            } else if (-2..2).contains(&d_rel) {
                                note_unknown(format!(
                                    "{entry} pops its entry return address; saved-return tracking is unknown"
                                ));
                                break;
                            }
                        }
                        if matches!(ret_state, RetState::OnStack(..)) {
                            let mut bad_stack_write = false;
                            for access in effects.memory.iter().flatten() {
                                use crate::lir::{MemoryAddress, MemoryKind, MemorySize};
                                if access.kind != MemoryKind::Read
                                    && let MemoryAddress::Indirect {
                                        base: Reg16::SP,
                                        displacement,
                                    } = access.address
                                {
                                    let start_off = -d_rel + i32::from(displacement);
                                    let size = match access.size {
                                        MemorySize::Bytes(n) => i32::from(n),
                                        _ => {
                                            note_unknown(format!(
                                                "{entry} has an unknown stack write"
                                            ));
                                            bad_stack_write = true;
                                            break;
                                        }
                                    };
                                    if start_off < 2 && start_off + size > 0 {
                                        note_unknown(format!(
                                            "{entry} overwrites its entry return address"
                                        ));
                                        bad_stack_write = true;
                                        break;
                                    }
                                }
                            }
                            if bad_stack_write {
                                break;
                            }
                        }
                    }
                    RetState::InReg(saved_reg, adv) => {
                        // #505: `jp (saved)` returns; the caller's SP is `-d - 2` bytes
                        // above where a plain `ret` leaves it (the stack arguments dropped).
                        if matches!(inst, LirInst::JpInd(r) if *r == saved_reg) {
                            exits.push((-d - 2, adv));
                            break;
                        }
                        // #505: `ex (sp), saved` puts the return address back on top.
                        if matches!(
                            (inst, saved_reg),
                            (LirInst::ExSpHl, Reg16::HL)
                                | (LirInst::ExSpIndex(crate::lir::IndexReg::IX), Reg16::IX)
                                | (LirInst::ExSpIndex(crate::lir::IndexReg::IY), Reg16::IY)
                        ) {
                            if d > -2 {
                                note_unknown(format!(
                                    "{entry} pops its entry return address; saved-return tracking is unknown"
                                ));
                                break;
                            }
                            ret_state = RetState::OnStack(d, adv);
                            i += 1;
                            continue;
                        }
                        // A jump within the analyzed code keeps tracking; tail jumps into
                        // externals, calls and returns need the return address on the stack.
                        let local_branch = match effects.flow {
                            ControlFlow::Branch { target, .. } => {
                                let target = self.resolve_target(target);
                                parse_dot_relative_target(target).is_some()
                                    || (self.labels.contains_key(target)
                                        && !self.duplicates.contains(target)
                                        && !self.is_extern(target)
                                        && self.lookup_extern_contract(target).is_none()
                                        && !self.indirect_site_max_bytes.contains_key(target)
                                        && !self.indirect_site_targets.contains_key(target))
                            }
                            _ => false,
                        };
                        let call_advance = match effects.flow {
                            ControlFlow::Call {
                                target,
                                conditional,
                            } if !self.patched.contains(&i) => self
                                .register_advance(self.resolve_target(target), saved_reg)
                                .filter(|delta| !conditional || *delta == 0),
                            _ => None,
                        };
                        if matches!(effects.flow, ControlFlow::Return { .. }) && d <= -2 {
                            escapes.push((i, d));
                            break;
                        }
                        if effects.flow != ControlFlow::Next
                            && !local_branch
                            && call_advance.is_none()
                        {
                            note_unknown(format!(
                                "{entry} pops its entry return address; saved-return tracking is unknown"
                            ));
                            break;
                        }
                        if let Some(delta) = call_advance {
                            ret_state =
                                RetState::InReg(saved_reg, adv.and_then(|a| a.checked_add(delta)));
                        }
                        if matches!(inst, LirInst::Push(r) if *r == saved_reg) {
                            d += 2;
                            if d > 0 {
                                note_unknown(format!(
                                    "{entry} pops its entry return address; saved-return tracking is unknown"
                                ));
                                break;
                            }
                            ret_state = RetState::OnStack(d, adv);
                            i += 1;
                            continue;
                        }
                        // #505: `ex de, hl` moves the saved return address to the other pair.
                        if matches!(inst, LirInst::ExDeHl)
                            && matches!(saved_reg, Reg16::DE | Reg16::HL)
                        {
                            let other = if saved_reg == Reg16::DE {
                                Reg16::HL
                            } else {
                                Reg16::DE
                            };
                            ret_state = RetState::InReg(other, adv);
                            i += 1;
                            continue;
                        }
                        // #506: count how far the saved return address is advanced.
                        match inst {
                            LirInst::Inc16(r) if *r == saved_reg => {
                                ret_state = RetState::InReg(saved_reg, adv.map(|a| a + 1));
                            }
                            LirInst::Dec16(r) if *r == saved_reg => {
                                ret_state = RetState::InReg(saved_reg, adv.map(|a| a - 1));
                            }
                            LirInst::Add16 { dst: r, .. } if *r == saved_reg => {
                                ret_state = RetState::InReg(saved_reg, None);
                            }
                            _ => {}
                        }
                        if call_advance.is_none()
                            && effects.writes.intersects(RegSet::r16(saved_reg))
                            && !matches!(
                                inst,
                                LirInst::Inc16(r) | LirInst::Dec16(r) | LirInst::Add16 { dst: r, .. }
                                if *r == saved_reg
                            )
                        {
                            if d <= -2 {
                                escapes.push((i, d));
                                break;
                            }
                            note_unknown(format!(
                                "{entry} pops its entry return address; saved-return tracking is unknown"
                            ));
                            break;
                        }
                    }
                }
                // Control-flow stack effects are handled at the call/return
                // boundary below, not as an enduring change in the caller.
                if effects.flow == ControlFlow::Next {
                    match effects.stack {
                        StackEffect::Adjust(delta) => d -= i32::from(delta),
                        StackEffect::Assign => {
                            if entry == "__aun_start" {
                                d = 0;
                                continue;
                            }
                            if let LirInst::Ld16Imm {
                                dst: Reg16::SP,
                                val: SymExpr::Addr(sp),
                            } = inst
                                && self.check_switch(entry, i, *sp)
                            {
                                break;
                            }
                            note_unknown(format!("`{entry}` loads SP"));
                            break;
                        }
                        StackEffect::Unknown | StackEffect::ConditionalAdjust(_) => {
                            note_unknown(format!("`{entry}` has an unknown SP change"));
                            break;
                        }
                    }
                }
                let d_rel = match ret_state {
                    RetState::OnStack(base, _) => d - base,
                    RetState::InReg(..) => 0,
                };
                // #517: `ld hl, <table>; jp __aun_jtbl_dispatch` branches to every table entry.
                // #518: `jp (rr)` with `rr` = a code label (plus an offset) stays in this frame.
                // Inline `asm!` lines stay `Raw`; read them as the instruction they spell.
                let parsed_raw = match inst {
                    LirInst::Raw(text) => match crate::lir::parse_zilog_to_lir(text).as_slice() {
                        [LirItem::Inst(p)] => Some(p.clone()),
                        _ => None,
                    },
                    _ => None,
                };
                let shape = parsed_raw.as_ref().unwrap_or(inst);
                if !self.patched.contains(&i) {
                    let code_reg = |r: Reg16| code_regs.iter().find(|(cr, _, _)| *cr == r);
                    // A computed `jp (rr)` is only resolved where it used to be unknown (live
                    // stack data); otherwise declared indirect-target contracts still apply.
                    let frame_live = d_rel != 0 || matches!(ret_state, RetState::InReg(..));
                    // A bare indirect tail jump can be a local call trampoline.
                    // Explicit dispatch contracts still take precedence.
                    let trampoline = matches!(shape, LirInst::JpInd(_))
                        && i >= start
                        && !self.indirect_site_max_bytes.contains_key(entry)
                        && !self.indirect_site_targets.contains_key(entry)
                        && self.indirect_targets.is_none()
                        && items[start..i]
                            .iter()
                            .all(|it| !matches!(it, LirItem::Inst(_)));
                    let targets = match shape {
                        LirInst::Jp { cond: None, target } if target == "__aun_jtbl_dispatch" => {
                            code_reg(Reg16::HL)
                                .filter(|(_, _, off)| !off)
                                .and_then(|(_, tbl, _)| self.jump_table_entries(tbl))
                        }
                        LirInst::JpInd(r) if frame_live || trampoline => {
                            code_reg(*r).and_then(|(_, lbl, off)| {
                                let t = self.local_label_idx(lbl)?;
                                if *off {
                                    self.computed_entry_region(t)
                                } else {
                                    Some(vec![t])
                                }
                            })
                        }
                        _ => None,
                    };
                    if let Some(targets) = targets {
                        for t in targets {
                            work.push((t, d, ret_state, code_regs.clone()));
                        }
                        break;
                    }
                    // #518: a jump through the entry value depends on what the caller passes.
                    if let LirInst::JpInd(r) = shape
                        && (frame_live || trampoline)
                        && code_reg(*r).is_some_and(|(_, lbl, _)| lbl == ENTRY_VALUE)
                    {
                        if entry_dep.is_some_and(|prev| prev != *r) {
                            entry_dep_conflict = true;
                        }
                        entry_dep = Some(*r);
                        break;
                    }
                }
                let regs_before = code_regs.clone();
                // A call keeps only labels the callee provably preserves (unknown code: none).
                let shape_effects = shape.effects();
                if shape_effects.unknown || self.patched.contains(&i) {
                    code_regs.clear();
                } else if let ControlFlow::Call { target, .. } = shape_effects.flow {
                    let target = self.resolve_target(target);
                    // Keep labels in registers the callee provably leaves unchanged.
                    code_regs.retain(|(cr, lbl, off)| {
                        let ctx = (lbl != ENTRY_VALUE).then_some((lbl.as_str(), *off));
                        self.register_advance_ctx(target, *cr, ctx) == Some(0)
                    });
                }
                let clobbers = |cr: &Reg16| shape_effects.writes.intersects(RegSet::r16(*cr));
                match shape {
                    LirInst::Ld16Imm {
                        dst: r @ (Reg16::HL | Reg16::IX | Reg16::IY),
                        val: SymExpr::Sym(s),
                    } => {
                        code_regs.retain(|(cr, _, _)| cr != r);
                        code_regs.push((*r, s.clone(), false));
                    }
                    LirInst::Add16 { dst, src } if dst != src => {
                        for e in code_regs.iter_mut().filter(|(cr, _, _)| cr == dst) {
                            e.2 = true;
                        }
                        code_regs.retain(|(cr, _, _)| cr == dst || !clobbers(cr));
                    }
                    _ => code_regs.retain(|(cr, _, _)| !clobbers(cr)),
                }
                match effects.flow {
                    ControlFlow::Call { .. } if self.patched.contains(&i) => {
                        let callee = self.any_target_depth(entry);
                        if let Some(reason) = callee.unknown {
                            note_unknown(reason);
                        }
                        max_depth = max_depth
                            .max(d + call_stack_bytes(effects.stack) + i32::from(callee.bytes));
                    }
                    ControlFlow::Branch {
                        conditional: false, ..
                    } if self.patched.contains(&i) && matches!(inst, LirInst::Jp { .. }) => {
                        let target = self.any_target_depth(entry);
                        if let Some(reason) = target.unknown {
                            note_unknown(reason);
                        }
                        max_depth = max_depth.max(d + i32::from(target.bytes));
                        break;
                    }
                    ControlFlow::Call {
                        target,
                        conditional,
                    } => {
                        let target = self.resolve_target(target);
                        if self.is_extern(target) {
                            max_depth = max_depth.max(d + call_stack_bytes(effects.stack));
                            d -= i32::from(self.externs.get(target).copied().unwrap_or(0));
                            i += 1;
                            continue;
                        }
                        let call_ret = call_stack_bytes(effects.stack);
                        let mut callee = self.depth_outcome(target);
                        // #518: the callee jumps through a register this call site knows.
                        if let Some(r) = callee.entry_dep
                            && let Some((_, lbl, off)) =
                                regs_before.iter().find(|(cr, _, _)| *cr == r)
                        {
                            if lbl == ENTRY_VALUE {
                                // Passed through from our own entry: our caller decides.
                                if entry_dep.is_some_and(|prev| prev != r) {
                                    entry_dep_conflict = true;
                                }
                                entry_dep = Some(r);
                                callee.unknown = None;
                            } else {
                                callee =
                                    self.depth_outcome_ctx(target, Some((r, lbl.clone(), *off)));
                            }
                        }
                        if let Some(reason) = callee.unknown {
                            note_unknown(reason);
                        }
                        for (anc, step) in callee.rec_backedges {
                            let step_sum = (d + call_ret + i32::from(step))
                                .clamp(0, i32::from(u16::MAX))
                                as u16;
                            rec_backedges.push((anc, step_sum));
                        }
                        max_depth = max_depth.max(d + call_ret + i32::from(callee.bytes));
                        for &(resume, depth) in &callee.escapes {
                            if matches!(ret_state, RetState::OnStack(..)) {
                                work.push((resume, d + call_ret + depth, ret_state, Vec::new()));
                            } else {
                                note_unknown(format!(
                                    "`{target}` escapes while caller return address is off-stack"
                                ));
                            }
                        }
                        // #738: `__aun_panic` (and any callee with no returning exit) is
                        // noreturn — do not attempt to match inline-arg return offsets or
                        // continue past an unconditional call to it.
                        if !conditional && (target == "__aun_panic" || callee.exits.is_empty()) {
                            break;
                        }
                        // #505 / #506: how the callee returns (dropped stack arguments and
                        // inline argument bytes skipped after the call).
                        let mut shapes = callee.exits.clone();
                        shapes.sort();
                        shapes.dedup();
                        let (cleanup, skip) = match shapes.as_slice() {
                            [] => (0, Some(0)),
                            [one] => *one,
                            _ => {
                                note_unknown(format!(
                                    "`{target}` returns with different stack cleanups or return offsets"
                                ));
                                break;
                            }
                        };
                        let declared = i32::from(self.lookup_callee_cleanup(target));
                        d -= if declared != 0 { declared } else { cleanup };
                        match skip {
                            Some(0) => {}
                            Some(n) if n > 0 && !conditional => {
                                // Step over exactly `n` bytes of inline data after the call.
                                let mut j = i + 1;
                                let mut left = n;
                                while left > 0 && j < items.len() {
                                    match &items[j] {
                                        LirItem::DataBytes(_) | LirItem::DataWords(_) => {
                                            left -= item_byte_len(&items[j]);
                                        }
                                        LirItem::Label(_)
                                        | LirItem::Blank
                                        | LirItem::Comment(_)
                                        | LirItem::Region(_) => {}
                                        _ => break,
                                    }
                                    j += 1;
                                }
                                if left != 0 {
                                    note_unknown(format!(
                                        "`{entry}`: `{target}` skips {n} inline argument byte(s) that do not match the data after the call"
                                    ));
                                    break;
                                }
                                i = j;
                                continue;
                            }
                            _ => {
                                note_unknown(format!(
                                    "`{entry}`: `{target}` returns to an unknown offset after the call"
                                ));
                                break;
                            }
                        }
                    }
                    ControlFlow::Branch {
                        conditional,
                        target,
                    } => {
                        let target = self.resolve_target(target);
                        if self.is_extern(target) && !matches!(inst, LirInst::Djnz(_)) {
                            // A tail jump into an external routine returns to our caller.
                            if !conditional {
                                break;
                            }
                            i += 1;
                            continue;
                        }
                        if let Some((key, bytes, detail)) = self.lookup_extern_contract(target)
                            && !matches!(inst, LirInst::Djnz(_))
                        {
                            self.used_assumptions.insert(key, detail);
                            max_depth = max_depth.max(d + i32::from(bytes));
                            if !conditional {
                                break;
                            }
                            i += 1;
                            continue;
                        }
                        if (self.indirect_site_max_bytes.contains_key(target)
                            || self.indirect_site_targets.contains_key(target))
                            && !matches!(inst, LirInst::Djnz(_))
                        {
                            let out = self.depth_outcome(target);
                            if let Some(reason) = out.unknown {
                                note_unknown(reason);
                            }
                            max_depth = max_depth.max(d + i32::from(out.bytes));
                            if !conditional {
                                break;
                            }
                            i += 1;
                            continue;
                        }
                        if let Some(rel_bytes) = parse_dot_relative_target(target)
                            && let Some(t) = resolve_dot_relative_idx(items, i, rel_bytes)
                        {
                            if !conditional {
                                i = t;
                                continue;
                            }
                            work.push((t, d, ret_state, code_regs.clone()));
                            i += 1;
                            continue;
                        }
                        let Some(&t) = self.labels.get(target) else {
                            self.memo
                                .entry(target.to_string())
                                .or_insert_with(|| DepthOutcome {
                                    bytes: 0,
                                    local_bytes: 0,
                                    unknown: Some("target is outside the analyzed code".into()),
                                    rec_backedges: Vec::new(),
                                    exits: Vec::new(),
                                    escapes: Vec::new(),
                                    entry_dep: None,
                                });
                            note_unknown(format!("`{entry}` jumps to `{target}` outside the code"));
                            if !conditional {
                                break;
                            }
                            i += 1;
                            continue;
                        };
                        if self.duplicates.contains(target) {
                            note_unknown(format!("`{target}` is defined more than once"));
                            if !conditional {
                                break;
                            }
                            i += 1;
                            continue;
                        }
                        if !conditional {
                            i = t;
                            continue;
                        }
                        work.push((t, d, ret_state, code_regs.clone()));
                    }
                    ControlFlow::Indirect { .. }
                        if matches!(inst, LirInst::JpInd(Reg16::IY))
                            && matches!(items.get(i + 1), Some(LirItem::Label(l)) if l.starts_with("__aun_ldi_run_") || l.starts_with("__aun_ldi8_")) =>
                        {}
                    ControlFlow::Indirect { .. } => {
                        if d_rel != 0 {
                            note_unknown(format!("{entry} jumps indirectly with live stack data"));
                            break;
                        }
                        let target = self.any_target_depth(entry);
                        if let Some(reason) = target.unknown {
                            note_unknown(reason);
                        }
                        max_depth = max_depth.max(d + i32::from(target.bytes));
                        break;
                    }
                    ControlFlow::Return { conditional } if d_rel != 0 => {
                        // PUSH target; RET is an indirect tail jump, not a
                        // return. Only this balanced shape can reuse the entry
                        // return address for a callee with a complete target set.
                        if d_rel != 2 {
                            note_unknown(format!("{entry} returns at unknown stack depth {d_rel}"));
                            if !conditional {
                                break;
                            }
                            i += 1;
                            continue;
                        }
                        let target = self.any_target_depth(entry);
                        if let Some(reason) = target.unknown {
                            note_unknown(reason);
                        }
                        max_depth = max_depth.max(d - 2 + i32::from(target.bytes));
                        if !conditional {
                            break;
                        }
                    }
                    ControlFlow::Return { conditional } => {
                        if let RetState::OnStack(base, adv) = ret_state {
                            exits.push((-base, adv));
                        }
                        if !conditional {
                            break;
                        }
                    }
                    ControlFlow::Unknown => {
                        let text = match inst {
                            LirInst::Raw(text) => text.trim().to_string(),
                            _ => inst.format_zilog(),
                        };
                        note_unknown(format!("`{entry}` contains unparsed `{text}`"));
                        break;
                    }
                    ControlFlow::Halt
                        if (i > 0
                            && matches!(items.get(i - 1), Some(LirItem::Inst(LirInst::Di))))
                            || entry.starts_with("__aun_panic") =>
                    {
                        break;
                    }
                    ControlFlow::Next | ControlFlow::Halt => {}
                }
                i += 1;
            }
        }
        exits.sort();
        exits.dedup();
        // Any other unknown makes the dependency irrelevant: the code stays unknown anyway.
        let other_unknown = first_unknown.is_some();
        if let Some(r) = entry_dep
            && first_unknown.is_none()
        {
            first_unknown = Some(format!(
                "{entry} jumps through the code address it receives in {}",
                r.as_str()
            ));
        }
        let entry_dep = entry_dep.filter(|_| !entry_dep_conflict && !other_unknown);
        let local_bytes = u16::try_from(max_local_depth.max(0)).unwrap_or(u16::MAX);
        match u16::try_from(max_depth.max(0)) {
            Ok(bytes) => DepthOutcome {
                bytes,
                local_bytes,
                unknown: first_unknown,
                rec_backedges,
                exits: exits.clone(),
                escapes: escapes.clone(),
                entry_dep,
            },
            Err(_) => DepthOutcome {
                bytes: u16::MAX,
                local_bytes,
                unknown: first_unknown
                    .or_else(|| Some(format!("stack usage from {entry} exceeds 65535 bytes"))),
                rec_backedges,
                exits: exits.clone(),
                escapes: escapes.clone(),
                entry_dep,
            },
        }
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

/// A user-declared stack assumption relied on to prove a bound.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StackAssumption {
    pub symbol: String,
    pub detail: String,
}

/// Known function bounds, user assumptions, and unresolved dependencies. The known
/// contribution is never a whole-program upper bound when unresolved symbols remain.
#[derive(Debug, Clone, Default)]
pub struct StackAnalysis {
    /// Separate fresh stacks, keyed by entry and initial SP.
    pub switch_roots: std::collections::BTreeMap<(String, u16), u16>,
    /// A proven whole-program upper bound, absent if any entry is unresolved.
    pub max_stack_bytes: Option<u16>,
    /// Combined contribution of bounded entries; never a whole-program bound when unknowns remain.
    pub known_stack_bytes: u16,
    /// Includes the entry return address except for the hardware startup root.
    pub function_bounds: std::collections::BTreeMap<String, u16>,
    /// Per-function local max stack bytes (frame + transient pushes, excluding callee bodies),
    /// reported even when a function's callee-inclusive bound is unresolved (#130).
    pub function_local_bounds: std::collections::BTreeMap<String, u16>,
    /// Compiler-enforced recursion bounds proven via `#[reentrant(max_depth = N)]` +
    /// terminating entry `if !recursion_budget_ok() { return ...; }` guard (#130).
    pub enforced_recursions: Vec<EnforcedRecursion>,
    pub unknowns: Vec<StackUnknown>,
    pub assumptions: Vec<StackAssumption>,
    pub verified_targets: std::collections::BTreeSet<(String, u16)>,
}
impl StackAnalysis {
    pub fn note_unknown(&mut self, symbol: String, reason: String) {
        if !self.unknowns.iter().any(|unknown| unknown.symbol == symbol) {
            self.unknowns.push(StackUnknown { symbol, reason });
            self.unknowns.sort_by(|a, b| a.symbol.cmp(&b.symbol));
        }
        self.max_stack_bytes = None;
    }

    pub fn note_assumption(
        &mut self,
        symbol: String,
        detail: String,
        extra_main_bytes: Option<u16>,
    ) {
        if !self.assumptions.iter().any(|a| a.symbol == symbol) {
            self.assumptions.push(StackAssumption { symbol, detail });
            self.assumptions.sort_by(|a, b| a.symbol.cmp(&b.symbol));
        }
        if let Some(bytes) = extra_main_bytes {
            self.known_stack_bytes = self.known_stack_bytes.max(bytes);
            if let Some(m) = self.max_stack_bytes.as_mut() {
                *m = (*m).max(bytes);
            }
        }
    }
}
pub fn format_bound(bound: Option<u16>) -> String {
    bound.map_or_else(|| "unknown".into(), |n| n.to_string())
}
impl std::fmt::Display for StackAnalysis {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.max_stack_bytes {
            Some(n) if self.assumptions.is_empty() => write!(f, "{n}"),
            Some(n) => write!(f, "{n} (with {} assumption(s))", self.assumptions.len()),
            None => write!(f, "unknown ({} + unmanaged)", self.known_stack_bytes),
        }
    }
}

pub fn analyze_program(
    items: &[LirItem],
    program: &IrProgram,
    extra_roots: &[String],
) -> StackAnalysis {
    analyze_program_with_contract(items, program, extra_roots, &StackContract::default())
}

fn collect_patchable_dispatch_targets(
    items: &[LirItem],
    program: &IrProgram,
) -> HashMap<String, Vec<String>> {
    use crate::lir::{Reg16, RegSet};
    let mut out: HashMap<String, Vec<String>> = HashMap::new();
    let has_smc = program.machines.iter().any(|m| m.smc);
    if !has_smc {
        return out;
    }

    let mut label_indices: HashMap<&str, usize> = HashMap::new();
    let mut data_tables: HashMap<&str, Vec<String>> = HashMap::new();
    let mut cur_tbl: Option<&str> = None;
    for (idx, item) in items.iter().enumerate() {
        match item {
            LirItem::Label(l) => {
                label_indices.entry(l.as_str()).or_insert(idx);
                cur_tbl = Some(l.as_str());
            }
            LirItem::DataWords(words) => {
                if let Some(lbl) = cur_tbl {
                    let entry = data_tables.entry(lbl).or_default();
                    for w in words {
                        match w {
                            SymExpr::Sym(s) | SymExpr::SymOffset(s, 0) => entry.push(s.clone()),
                            SymExpr::Addr(a) => entry.push(format!("0x{a:04X}")),
                            _ => {}
                        }
                    }
                }
            }
            LirItem::Blank | LirItem::Comment(_) | LirItem::Region(_) | LirItem::Equ(..) => {}
            LirItem::Inst(_) | LirItem::Org(_) | LirItem::Bndry(_) | LirItem::DataBytes(_) => {
                cur_tbl = None;
            }
        }
    }

    // Track direct single-method SMC patches: `ld rr, <sym>; ...; ld (<disp>+1), rr`.
    let reg_slot = |r: Reg16| -> Option<usize> {
        match r {
            Reg16::BC => Some(0),
            Reg16::DE => Some(1),
            Reg16::HL => Some(2),
            _ => None,
        }
    };
    let mut direct_patches: HashMap<String, Vec<String>> = HashMap::new();
    let mut loaded_sym: [Option<String>; 3] = [None, None, None];
    for item in items {
        match item {
            LirItem::Label(_) => {
                loaded_sym = [None, None, None];
            }
            LirItem::Inst(LirInst::Ld16Imm { dst, val }) => {
                if let Some(slot) = reg_slot(*dst) {
                    loaded_sym[slot] = match val {
                        SymExpr::Sym(s) | SymExpr::SymOffset(s, 0) => Some(s.clone()),
                        SymExpr::Addr(a) => Some(format!("0x{a:04X}")),
                        _ => None,
                    };
                }
            }
            LirItem::Inst(LirInst::St16Mem {
                addr: SymExpr::SymOffset(lbl, 1),
                src,
            }) => {
                if let Some(slot) = reg_slot(*src)
                    && let Some(sym) = &loaded_sym[slot]
                {
                    let list = direct_patches.entry(lbl.clone()).or_default();
                    if !list.contains(sym) {
                        list.push(sym.clone());
                    }
                }
            }
            LirItem::Inst(inst) => {
                let eff = inst.effects();
                if eff.flow != ControlFlow::Next {
                    loaded_sym = [None, None, None];
                } else {
                    if eff.writes.intersects(RegSet::r16(Reg16::BC)) {
                        loaded_sym[0] = None;
                    }
                    if eff.writes.intersects(RegSet::r16(Reg16::DE)) {
                        loaded_sym[1] = None;
                    }
                    if eff.writes.intersects(RegSet::r16(Reg16::HL)) {
                        loaded_sym[2] = None;
                    }
                }
            }
            _ => {}
        }
    }

    let push_unique = |vec: &mut Vec<String>, sym: String| {
        if !vec.contains(&sym) {
            vec.push(sym);
        }
    };

    for mdef in &program.machines {
        if !mdef.smc {
            continue;
        }
        let mut method_names: std::collections::BTreeSet<String> =
            std::collections::BTreeSet::new();
        for st in &mdef.states {
            for m in st.methods.keys() {
                method_names.insert(m.clone());
            }
        }
        for (mid, mname) in program.naked_state_methods.keys() {
            if *mid == mdef.id {
                method_names.insert(mname.clone());
            }
        }
        let methods: Vec<String> = method_names.into_iter().collect();
        for (mi, method) in methods.iter().enumerate() {
            let disp_sym = format!("{}_disp_{method}", mdef.name);
            let Some(&disp_idx) = label_indices.get(disp_sym.as_str()) else {
                continue;
            };
            let mut targets: Vec<String> = Vec::new();
            // 1. Initial `jp <target>` at the dispatch stub.
            for it in items.iter().skip(disp_idx + 1) {
                match it {
                    LirItem::Label(_)
                    | LirItem::Blank
                    | LirItem::Comment(_)
                    | LirItem::Region(_) => {}
                    LirItem::Inst(LirInst::Jp { cond: None, target }) => {
                        push_unique(&mut targets, target.clone());
                        break;
                    }
                    _ => break,
                }
            }
            // 2. Direct single-method `ld (M_disp_<method>+1), rr` patches.
            let has_direct_patches = direct_patches.contains_key(&disp_sym);
            if let Some(patched_targets) = direct_patches.get(&disp_sym) {
                for t in patched_targets {
                    push_unique(&mut targets, t.clone());
                }
            }
            // 3. Per-state `M_smc_tbl_s*` table entries (with fallback for states without a table in `items`).
            for st in &mdef.states {
                let tbl_lbl = format!("{}_smc_tbl_s{}", mdef.name, st.id);
                if let Some(entries) = data_tables.get(tbl_lbl.as_str())
                    && let Some(t) = entries.get(mi)
                {
                    push_unique(&mut targets, t.clone());
                    continue;
                }
                if st.id == mdef.initial_state {
                    continue;
                }
                if let Some(&fid) = st.methods.get(method)
                    && let Some(f) = program.functions.get(fid as usize)
                {
                    let hsym = z80_sym(&f.name);
                    if label_indices.contains_key(hsym.as_str()) || f.overlay_state.is_some() {
                        push_unique(&mut targets, hsym);
                    }
                } else if !has_direct_patches && label_indices.contains_key("__aun_noop_ret") {
                    push_unique(&mut targets, "__aun_noop_ret".to_string());
                }
            }
            if !targets.is_empty() {
                out.insert(disp_sym, targets);
            }
        }
        // `on_exit` uses a vtable stub even on `#[dispatch(patchable)]` machines.
        if mdef.states.iter().any(|s| s.on_exit.is_some()) {
            let on_exit_disp = format!("{}_disp_on_exit", mdef.name);
            let on_exit_vtbl = format!("{}_vtbl_on_exit", mdef.name);
            if label_indices.contains_key(on_exit_disp.as_str())
                && let Some(entries) = data_tables.get(on_exit_vtbl.as_str())
            {
                let mut targets = Vec::new();
                for t in entries {
                    push_unique(&mut targets, t.clone());
                }
                if !targets.is_empty() {
                    out.insert(on_exit_disp, targets);
                }
            }
        }
    }
    out
}

pub fn analyze_program_with_contract(
    items: &[LirItem],
    program: &IrProgram,
    extra_roots: &[String],
    contract: &StackContract,
) -> StackAnalysis {
    // External bodies and numeric targets have no implicit zero-stack contract;
    // explicit user contracts from `#[stack(N)]` or `aun.toml [stack]` are tracked
    // as user assumptions.
    let mut extern_contracts: HashMap<String, (u16, String)> = HashMap::new();
    let mut callee_cleanup_bytes: HashMap<String, u16> = HashMap::new();
    for ef in &program.externs {
        let mut cleanup = 0u16;
        for (_, pty, reg) in &ef.params {
            if reg.eq_ignore_ascii_case("stack") {
                let sz = program.type_size(pty);
                if matches!(sz, 1 | 2 | 4) {
                    cleanup = cleanup.saturating_add(sz);
                }
            }
        }
        if cleanup > 0 {
            callee_cleanup_bytes.insert(ef.name.clone(), cleanup);
            callee_cleanup_bytes.insert(z80_sym(&ef.name), cleanup);
            if let Some(addr) = ef.fixed_addr {
                callee_cleanup_bytes.insert(format!("0x{addr:04X}"), cleanup);
            }
        }
        if let Some(bytes) = ef.stack_bytes {
            let detail = format!("declared #[stack({bytes})] on extern \"asm\" `{}`", ef.name);
            extern_contracts.insert(ef.name.clone(), (bytes, detail.clone()));
            extern_contracts.insert(z80_sym(&ef.name), (bytes, detail.clone()));
            if let Some(addr) = ef.fixed_addr {
                extern_contracts.insert(format!("0x{addr:04X}"), (bytes, detail));
            }
        }
    }
    for (&fid, stack_params) in &program.fixed_abi_stack_params {
        if let Some(f) = program.functions.get(fid as usize) {
            let cleanup: u16 = stack_params
                .iter()
                .filter_map(|&p| f.locals.get(p))
                .map(|l| program.type_size(&l.ty))
                .sum();
            if cleanup > 0 {
                callee_cleanup_bytes.insert(f.name.clone(), cleanup);
                callee_cleanup_bytes.insert(z80_sym(&f.name), cleanup);
                if let Some(ref exp) = f.export_name {
                    callee_cleanup_bytes.insert(exp.clone(), cleanup);
                }
            }
        }
    }
    for (k, &bytes) in &contract.extern_bytes {
        let norm = normalize_stack_target(k);
        let detail = format!("declared stack({bytes}) in aun.toml [stack.externs]");
        extern_contracts.insert(norm, (bytes, detail));
    }
    let mut indirect_site_max_bytes: HashMap<String, (u16, String)> = HashMap::new();
    // Stacked signatures share the same machine-code trampoline but have
    // distinct symbol aliases, so cleanup and bounds stay call-site specific.
    for (id, sig) in program.fn_ptr_sigs.iter().enumerate() {
        let cleanup: u16 = sig
            .params
            .iter()
            .filter(|(_, reg)| reg.eq_ignore_ascii_case("stack"))
            .map(|(ty, _)| program.type_size(ty))
            .sum();
        if cleanup == 0 {
            continue;
        }
        for reg in ["hl", "iy"] {
            let name = format!("__aun_jp_{reg}_sig{id}");
            callee_cleanup_bytes.insert(name.clone(), cleanup);
            if let Some(bytes) = sig.stack_bytes {
                indirect_site_max_bytes.insert(
                    name,
                    (
                        bytes,
                        format!("declared #[stack({bytes})] on typed function pointer(s)"),
                    ),
                );
            }
        }
    }
    let mut saw_any_indirect = false;
    let mut all_indirect_bounded = true;
    let mut max_fn_ptr_stack = 0u16;
    for f in &program.functions {
        for bb in &f.blocks {
            for inst in &bb.insts {
                if let aun_ir::IrInst::CallIndirect { sig, .. } = inst {
                    if sig
                        .and_then(|id| program.fn_ptr_sigs.get(id as usize))
                        .is_some_and(|s| {
                            s.params
                                .iter()
                                .any(|(_, r)| r.eq_ignore_ascii_case("stack"))
                        })
                    {
                        continue;
                    }
                    saw_any_indirect = true;
                    if let Some(sig_id) = sig
                        && let Some(b) = program
                            .fn_ptr_sigs
                            .get(*sig_id as usize)
                            .and_then(|s| s.stack_bytes)
                    {
                        max_fn_ptr_stack = max_fn_ptr_stack.max(b);
                    } else {
                        all_indirect_bounded = false;
                    }
                }
            }
        }
    }
    if saw_any_indirect && all_indirect_bounded {
        let detail = format!("declared #[stack({max_fn_ptr_stack})] on typed function pointer(s)");
        indirect_site_max_bytes.insert(
            "__aun_jp_hl".to_string(),
            (max_fn_ptr_stack, detail.clone()),
        );
        indirect_site_max_bytes.insert("__aun_jp_iy".to_string(), (max_fn_ptr_stack, detail));
    }
    for (k, &bytes) in &contract.indirect_max_bytes {
        indirect_site_max_bytes.insert(
            k.clone(),
            (
                bytes,
                format!("declared indirect max stack({bytes}) in aun.toml [stack.indirect]"),
            ),
        );
    }
    let mut indirect_site_targets: HashMap<String, (Vec<String>, String)> = HashMap::new();
    for (k, targets) in &contract.indirect_targets {
        indirect_site_targets.insert(
            k.clone(),
            (
                targets.clone(),
                format!(
                    "declared indirect targets [{}] in aun.toml [stack.indirect]",
                    targets.join(", ")
                ),
            ),
        );
    }
    // Auto-bind compiler-generated `#[dispatch(patchable)]` `*_disp_*` stubs unless
    // explicitly overridden in `aun.toml [stack.indirect]`.
    for (disp_sym, targets) in collect_patchable_dispatch_targets(items, program) {
        if !indirect_site_max_bytes.contains_key(&disp_sym)
            && !indirect_site_targets.contains_key(&disp_sym)
        {
            indirect_site_targets.insert(disp_sym, (targets, String::new()));
        }
    }

    let mut enforced_max_depths: HashMap<String, u16> = HashMap::new();
    let mut unenforced_max_depths: HashMap<String, u16> = HashMap::new();
    for f in &program.functions {
        if let Some(budget) = program.reentrant_budgets.get(&f.id) {
            let sym = z80_sym(&f.name);
            if budget.enforced {
                enforced_max_depths.insert(sym, budget.max_depth);
            } else {
                unenforced_max_depths.insert(sym, budget.max_depth);
            }
        }
    }

    let mut sd = StackDepths::new(items)
        .with_extern_contracts(extern_contracts)
        .with_callee_cleanup_bytes(callee_cleanup_bytes)
        .with_indirect_site_contracts(indirect_site_max_bytes, indirect_site_targets)
        .with_enforced_recursions(enforced_max_depths, unenforced_max_depths);
    sd.noreturn_switches.clone_from(&contract.noreturn_switches);
    let mut main = 0u16;
    let mut groups = std::collections::BTreeMap::<u8, u16>::new();
    let mut function_bounds = std::collections::BTreeMap::new();
    let mut function_local_bounds = std::collections::BTreeMap::new();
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
        let mut outcome = sd.depth_outcome(&symbol);
        if !outcome.escapes.is_empty() && outcome.unknown.is_none() {
            outcome.unknown = Some(format!("`{symbol}` escapes into its caller frame"));
        }
        function_local_bounds.insert(symbol.clone(), outcome.local_bytes);
        let total_bytes = outcome.bytes.checked_add(entry_bytes);
        let bytes = total_bytes.unwrap_or(u16::MAX);
        match priority {
            Some(p) => {
                let group = groups.entry(p).or_default();
                *group = (*group).max(bytes);
            }
            None => main = main.max(bytes),
        }
        match (outcome.unknown, total_bytes) {
            (None, Some(n)) => {
                function_bounds.insert(symbol, n);
            }
            (Some(reason), _) => {
                failures.insert(symbol, reason);
            }
            (None, None) => {
                failures.insert(
                    symbol,
                    "entry return address exceeds stack address space".into(),
                );
            }
        }
    }
    // Check unresolved direct targets in items, skipping functions overridden by a user contract.
    let mut current_label: Option<&str> = None;
    for (index, item) in items.iter().enumerate() {
        if let LirItem::Label(l) = item {
            current_label = Some(l.as_str());
            continue;
        }
        if sd.patched.contains(&index) || sd.resolved_switch_jumps.contains(&index) {
            continue;
        }
        if current_label.is_some_and(|l| sd.lookup_extern_contract(l).is_some()) {
            continue;
        }
        if let LirItem::Inst(inst) = item
            && let ControlFlow::Call { target, .. } | ControlFlow::Branch { target, .. } =
                inst.effects().flow
        {
            let resolved = sd.resolve_target(target);
            if !sd.labels.contains_key(resolved)
                && sd.lookup_extern_contract(resolved).is_none()
                && !(matches!(inst.effects().flow, ControlFlow::Branch { .. })
                    && parse_dot_relative_target(resolved)
                        .is_some_and(|rel| resolve_dot_relative_idx(items, index, rel).is_some()))
            {
                failures
                    .entry(target.to_string())
                    .or_insert_with(|| "target is outside the analyzed code".into());
            } else if resolved != target {
                // #531: Analyze the resolved relocated helper body even if the enclosing
                // stub was reached only through a contracted handoff jump.
                let _ = sd.depth_outcome(resolved);
            }
        }
    }
    for (symbol, outcome) in &sd.memo {
        // An entry-dependent summary is a request for caller context, not an
        // independent root. Unresolved uses already propagate to their roots.
        if outcome.entry_dep.is_some() || symbol.contains('\0') {
            continue;
        }
        if let Some(reason) = &outcome.unknown {
            failures
                .entry(symbol.clone())
                .or_insert_with(|| reason.clone());
        }
    }
    // #526: report naked bodies using the same CALL-inclusive convention.
    // Probe them after collecting failures: a local assembly helper may need
    // caller register context and is not an independent image entry point.
    for (&id, body) in &program.naked_bodies {
        let symbol = body
            .export_name
            .clone()
            .unwrap_or_else(|| z80_sym(&program.externs[id as usize].name));
        if !sd.has_label(&symbol) || function_bounds.contains_key(&symbol) {
            continue;
        }
        let outcome = sd.depth_outcome(&symbol);
        if outcome.unknown.is_none()
            && outcome.entry_dep.is_none()
            && outcome.escapes.is_empty()
            && let Some(bytes) = outcome.bytes.checked_add(2)
        {
            function_local_bounds.insert(symbol.clone(), outcome.local_bytes);
            function_bounds.insert(symbol, bytes);
        }
    }
    // #532: probe function-pointer `#[stack(N)]` targets defined in linked external `.s`
    // modules using the same CALL-inclusive convention, without adding them to top-level
    // entry roots or polluting image failures when a `.s` body is unanalyzable.
    for (name, _) in &program.fn_stack_checks {
        let symbol = z80_sym(name);
        if !sd.has_label(&symbol) || function_bounds.contains_key(&symbol) {
            continue;
        }
        let saved_assumptions = sd.used_assumptions.clone();
        let outcome = sd.depth_outcome(&symbol);
        if outcome.unknown.is_none()
            && outcome.entry_dep.is_none()
            && outcome.escapes.is_empty()
            && let Some(bytes) = outcome.bytes.checked_add(2)
        {
            function_local_bounds.insert(symbol.clone(), outcome.local_bytes);
            function_bounds.insert(symbol, bytes);
        } else {
            sd.used_assumptions = saved_assumptions;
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
    let assumptions = sd
        .used_assumptions
        .into_iter()
        .map(|(symbol, detail)| StackAssumption { symbol, detail })
        .collect::<Vec<_>>();
    let enforced_recursions = sd.resolved_recursions.into_values().collect::<Vec<_>>();
    StackAnalysis {
        verified_targets: Default::default(),
        switch_roots: sd.switch_roots,
        max_stack_bytes: if unknowns.is_empty() { total } else { None },
        known_stack_bytes: total.unwrap_or(u16::MAX),
        function_bounds,
        function_local_bounds,
        enforced_recursions,
        unknowns,
        assumptions,
    }
}

/// Parses a linked external `.s` assembly module into `LirItem`s for stack analysis,
/// scoping file-local and `$` block-local labels to `ext_idx` so they never collide
/// with Aun symbols or other external modules.
pub fn parse_external_asm_for_stack(ext_idx: usize, source: &str) -> Vec<LirItem> {
    let mut globals: HashSet<String> = HashSet::new();
    let mut file_locals: HashSet<String> = HashSet::new();

    // Pass 1: collect global vs file-local label definitions.
    for raw_line in source.lines() {
        let code = raw_line.split(';').next().unwrap_or("").trim();
        if code.is_empty() {
            continue;
        }
        let lower = code.to_ascii_lowercase();
        if let Some(rest) = lower
            .strip_prefix(".globl")
            .or_else(|| lower.strip_prefix(".global"))
            && rest.starts_with(char::is_whitespace)
        {
            let orig_rest = &code[code.len() - rest.len()..];
            for sym in orig_rest.split(',') {
                let s = sym.trim();
                if !s.is_empty() {
                    globals.insert(s.to_string());
                }
            }
            continue;
        }
        if let Some((lbl, is_global, _)) = split_leading_asm_label(code)
            && !lbl.ends_with('$')
        {
            if is_global {
                globals.insert(lbl.to_string());
            } else {
                file_locals.insert(lbl.to_string());
            }
        }
    }

    let mut items = Vec::new();
    let mut in_data_area = false;
    let mut cond_stack: Vec<bool> = Vec::new();
    let mut cur_scope = "__root".to_string();

    for raw_line in source.lines() {
        let code = raw_line.split(';').next().unwrap_or("").trim();
        if code.is_empty() {
            continue;
        }
        let lower = code.to_ascii_lowercase();
        if lower.starts_with(".ifdef") || lower.starts_with(".ifndef") {
            let is_ifndef = lower.starts_with(".ifndef");
            let active = cond_stack.iter().all(|&b| b) && is_ifndef;
            cond_stack.push(active);
            continue;
        }
        if lower == ".else" {
            if !cond_stack.is_empty() {
                let parent_active = cond_stack[..cond_stack.len() - 1].iter().all(|&b| b);
                if let Some(last) = cond_stack.last_mut() {
                    *last = parent_active && !*last;
                }
            }
            continue;
        }
        if lower == ".endif" {
            cond_stack.pop();
            continue;
        }
        if !cond_stack.iter().all(|&b| b) {
            continue;
        }

        let mut rest = code;
        while let Some((lbl, is_global, after)) = split_leading_asm_label(rest) {
            if !in_data_area {
                let scoped = if lbl.ends_with('$') {
                    format!("__aun_ext{ext_idx}::{cur_scope}::{lbl}")
                } else {
                    cur_scope = lbl.to_string();
                    if is_global || globals.contains(lbl) {
                        lbl.to_string()
                    } else {
                        format!("__aun_ext{ext_idx}::{lbl}")
                    }
                };
                items.push(LirItem::Label(scoped));
            }
            rest = after.trim();
            if rest.is_empty() {
                break;
            }
        }
        if rest.is_empty() {
            continue;
        }

        let rest_lower = rest.to_ascii_lowercase();
        let head = rest_lower.split_whitespace().next().unwrap_or("");
        if head == ".area" {
            let area_name = rest_lower[head.len()..].trim();
            in_data_area = area_name.contains("data")
                || area_name.contains("bss")
                || area_name.contains("dseg")
                || area_name.contains("bseg")
                || area_name.contains("xseg");
            continue;
        }
        if in_data_area {
            continue;
        }
        if matches!(
            head,
            ".globl"
                | ".global"
                | ".module"
                | ".optsdcc"
                | ".bndry"
                | ".align"
                | ".org"
                | ".equ"
                | ".include"
                | ".list"
                | ".nlist"
                | ".radix"
        ) || rest.contains(" = ")
        {
            continue;
        }
        if matches!(
            head,
            ".db"
                | ".dw"
                | ".ds"
                | ".blkb"
                | ".ascii"
                | ".asciz"
                | ".str"
                | ".strz"
                | ".byte"
                | ".word"
                | "db"
                | "dw"
                | "ds"
                | "defb"
                | "defw"
                | "defs"
        ) {
            // #506: exact sizes let callers step over inline arguments; anything else is
            // an opaque placeholder that never matches an inline-argument skip.
            items.push(match ext_data_len(head, rest[head.len()..].trim()) {
                Some(n) => LirItem::DataBytes(vec![0; n]),
                None => LirItem::Org(0),
            });
            continue;
        }

        let inst = parse_ext_z80_inst(rest, ext_idx, &cur_scope, &globals, &file_locals);
        items.push(LirItem::Inst(inst));
    }
    items
}

/// Byte size of a simple `.db`/`.dw`-style directive with literal or symbolic operands.
fn ext_data_len(head: &str, args: &str) -> Option<usize> {
    let unit = match head {
        ".db" | ".byte" | "db" | "defb" => 1,
        ".dw" | ".word" | "dw" | "defw" => 2,
        _ => return None,
    };
    let args = args.split(';').next().unwrap_or("").trim();
    if args.is_empty() || args.contains('"') || args.contains('\'') {
        return None;
    }
    Some(args.split(',').count() * unit)
}

fn split_leading_asm_label(code: &str) -> Option<(&str, bool, &str)> {
    let bytes = code.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        let b = bytes[i];
        if b == b':' {
            if i == 0 {
                return None;
            }
            let lbl = &code[..i];
            if lbl.contains(char::is_whitespace) {
                return None;
            }
            if i + 1 < bytes.len() && bytes[i + 1] == b':' {
                return Some((lbl, true, &code[i + 2..]));
            }
            return Some((lbl, false, &code[i + 1..]));
        }
        if b.is_ascii_whitespace() || b == b',' || b == b'(' {
            return None;
        }
        i += 1;
    }
    None
}

/// Formats and parses all non-SMC-stub `#[naked]` bodies for static stack analysis (#493).
pub(crate) fn append_naked_stack_items(
    items: &mut Vec<LirItem>,
    program: &IrProgram,
    ext_idx: usize,
) {
    let mut sorted_naked: Vec<(u32, &aun_ir::NakedAsmBody)> = program
        .naked_bodies
        .iter()
        .filter(|&(&eid, body)| !crate::codegen::is_inline_smc_naked_stub_pub(program, eid, body))
        .map(|(&id, b)| (id, b))
        .collect();
    sorted_naked.sort_by_key(|(id, _)| *id);
    if sorted_naked.is_empty() {
        return;
    }
    let mut text = String::from("\n        .area _CODE\n");
    for (eid, body) in sorted_naked {
        let ef = &program.externs[eid as usize];
        let sym = body
            .export_name
            .clone()
            .unwrap_or_else(|| crate::codegen::z80_sym(&ef.name));
        text.push_str("        .globl ");
        text.push_str(&sym);
        text.push('\n');
        crate::codegen::format_naked_asm_body_text(&mut text, program, ef, body);
    }
    items.extend(parse_external_asm_for_stack(ext_idx, &text));
}

fn scope_ext_target(
    raw: &str,
    ext_idx: usize,
    cur_scope: &str,
    globals: &HashSet<String>,
    file_locals: &HashSet<String>,
) -> String {
    let t = raw.trim();
    if let Some((org, label, base)) = code_labels::parse_relocated_target(t) {
        let scoped_l = scope_ext_target(label, ext_idx, cur_scope, globals, file_locals);
        let scoped_b = scope_ext_target(base, ext_idx, cur_scope, globals, file_locals);
        let norm_org = normalize_stack_target(org);
        return format!("{norm_org} + ({scoped_l} - {scoped_b})");
    }
    if t.ends_with('$') {
        return format!("__aun_ext{ext_idx}::{cur_scope}::{t}");
    }
    if !globals.contains(t) && file_locals.contains(t) {
        return format!("__aun_ext{ext_idx}::{t}");
    }
    normalize_stack_target(t)
}

fn normalize_sdas_operand(op: &str) -> String {
    let s = op.trim().trim_start_matches('#').trim();
    // Convert SDASZ80 `off(ix)` / `off(iy)` to Zilog `(ix+off)` / `(iy+off)`.
    let lower = s.to_ascii_lowercase();
    for reg in ["(ix)", "(iy)"] {
        if lower.ends_with(reg) && s.len() > 4 {
            let prefix = s[..s.len() - 4].trim();
            if !prefix.is_empty() && !prefix.starts_with('(') {
                let r = &reg[1..3];
                if prefix.starts_with('-') {
                    return format!("({r}{prefix})");
                }
                return format!("({r}+{prefix})");
            }
        }
    }
    s.to_string()
}

fn operand_mentions_sp(ops: &[String]) -> bool {
    ops.iter().any(|op| {
        let lower = op.to_ascii_lowercase();
        let trimmed = lower.trim().trim_matches(|c| c == '(' || c == ')').trim();
        trimmed == "sp"
    })
}

fn parse_ext_z80_inst(
    code: &str,
    ext_idx: usize,
    cur_scope: &str,
    globals: &HashSet<String>,
    file_locals: &HashSet<String>,
) -> LirInst {
    let mut parts = code.splitn(2, |c: char| c.is_whitespace());
    let mnem = parts.next().unwrap_or("").to_ascii_lowercase();
    let tail = parts.next().unwrap_or("").trim();
    let raw_ops: Vec<&str> = if tail.is_empty() {
        Vec::new()
    } else {
        tail.split(',').map(str::trim).collect()
    };
    let ops: Vec<String> = raw_ops.iter().map(|o| normalize_sdas_operand(o)).collect();

    // Handle control-flow instructions with scoped targets first.
    match (mnem.as_str(), ops.as_slice()) {
        ("reti" | "retn", []) => return LirInst::Ret(None),
        ("rst", [vec_expr]) => {
            let target = normalize_stack_target(vec_expr);
            return LirInst::Call { cond: None, target };
        }
        ("call", [target]) => {
            let scoped = scope_ext_target(target, ext_idx, cur_scope, globals, file_locals);
            return LirInst::Call {
                cond: None,
                target: scoped,
            };
        }
        ("call", [cond_s, target]) => {
            if let Some(cond) = parse_ext_cond(cond_s) {
                let scoped = scope_ext_target(target, ext_idx, cur_scope, globals, file_locals);
                return LirInst::Call {
                    cond: Some(cond),
                    target: scoped,
                };
            }
        }
        ("jp", [target]) => {
            let tl = target.to_ascii_lowercase();
            if tl == "(hl)" {
                return LirInst::JpInd(crate::lir::Reg16::HL);
            }
            if tl == "(ix)" {
                return LirInst::JpInd(crate::lir::Reg16::IX);
            }
            if tl == "(iy)" {
                return LirInst::JpInd(crate::lir::Reg16::IY);
            }
            let scoped = scope_ext_target(target, ext_idx, cur_scope, globals, file_locals);
            return LirInst::Jp {
                cond: None,
                target: scoped,
            };
        }
        ("jp", [cond_s, target]) => {
            if let Some(cond) = parse_ext_cond(cond_s) {
                let scoped = scope_ext_target(target, ext_idx, cur_scope, globals, file_locals);
                return LirInst::Jp {
                    cond: Some(cond),
                    target: scoped,
                };
            }
        }
        ("jr", [target]) => {
            let scoped = scope_ext_target(target, ext_idx, cur_scope, globals, file_locals);
            return LirInst::Jr {
                cond: None,
                target: scoped,
            };
        }
        ("jr", [cond_s, target]) => {
            if let Some(cond) = parse_ext_cond(cond_s) {
                let scoped = scope_ext_target(target, ext_idx, cur_scope, globals, file_locals);
                return LirInst::Jr {
                    cond: Some(cond),
                    target: scoped,
                };
            }
        }
        ("djnz", [target]) => {
            let scoped = scope_ext_target(target, ext_idx, cur_scope, globals, file_locals);
            return LirInst::Djnz(scoped);
        }
        _ => {}
    }

    // Try the standard Zilog LIR parser with normalized operands.
    let norm_line = if ops.is_empty() {
        mnem.clone()
    } else {
        format!("{mnem} {}", ops.join(", "))
    };
    if let LirItem::Inst(inst) = crate::lir::parse_line(&norm_line)
        && !matches!(inst, LirInst::Raw(_))
    {
        // #518: a code label loaded into a register names the same scoped label as a jump.
        if let LirInst::Ld16Imm {
            dst,
            val: SymExpr::Sym(sym),
        } = &inst
        {
            return LirInst::Ld16Imm {
                dst: *dst,
                val: SymExpr::Sym(scope_ext_target(
                    sym,
                    ext_idx,
                    cur_scope,
                    globals,
                    file_locals,
                )),
            };
        }
        return inst;
    }

    if is_stack_neutral_mnemonic(&mnem, &ops) {
        LirInst::Nop
    } else {
        LirInst::Raw(code.to_string())
    }
}

/// #507: a raw inline-asm instruction the LIR parser keeps as `Raw` (e.g. `ex af, af'`,
/// `exx`) that never touches SP or PC.
fn is_stack_neutral_raw(code: &str) -> bool {
    let mut parts = code.trim().splitn(2, |c: char| c.is_whitespace());
    let mnem = parts.next().unwrap_or("").to_ascii_lowercase();
    let tail = parts.next().unwrap_or("").trim();
    let ops: Vec<String> = if tail.is_empty() {
        Vec::new()
    } else {
        tail.split(',').map(normalize_sdas_operand).collect()
    };
    is_stack_neutral_mnemonic(&mnem, &ops)
}

/// Stack- and control-flow-neutral Z80 instructions (never touching SP or PC).
fn is_stack_neutral_mnemonic(mnem: &str, ops: &[String]) -> bool {
    let sp_touched = operand_mentions_sp(ops);
    match mnem {
        "in" | "out" | "ini" | "ind" | "inir" | "indr" | "outi" | "outd" | "otir" | "otdr"
        | "ldi" | "ldd" | "ldir" | "lddr" | "cpi" | "cpd" | "cpir" | "cpdr" | "exx" | "im"
        | "bit" | "set" | "res" | "rl" | "rr" | "rlc" | "rrc" | "sla" | "sra" | "srl" | "sll"
        | "nop" | "di" | "ei" | "daa" | "cpl" | "ccf" | "scf" | "neg" | "rld" | "rrd" | "rla"
        | "rra" | "rlca" | "rrca" => true,
        "ld" | "ex" | "add" | "adc" | "sub" | "sbc" | "and" | "or" | "xor" | "cp" | "inc"
        | "dec" => !sp_touched,
        _ => false,
    }
}

fn parse_ext_cond(s: &str) -> Option<crate::lir::Cond> {
    use crate::lir::Cond;
    match s.to_ascii_lowercase().as_str() {
        "nz" => Some(Cond::NZ),
        "z" => Some(Cond::Z),
        "nc" => Some(Cond::NC),
        "c" => Some(Cond::C),
        "po" => Some(Cond::PO),
        "pe" => Some(Cond::PE),
        "p" => Some(Cond::P),
        "m" => Some(Cond::M),
        _ => None,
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
        if let LirItem::Inst(LirInst::Ld16Imm { val, .. } | LirInst::Ld8SymHi { sym: val, .. }) = it
        {
            note(val);
        } else if let LirItem::DataWords(ws) = it {
            ws.iter().for_each(&mut note);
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
        let src = "f:\n    push ix\n    jr z, f_bb1\n    push hl\n    call g\n    pop hl\nf_bb1:\n    pop ix\n    ret\ng:\n    push bc\n    push de\n    pop de\n    pop bc\n    ret\n";
        // push ix (2) + push hl (2) + return address (2) + g's two pushes (4).
        assert_eq!(depth_of(src, "f"), Ok(10));
        assert_eq!(depth_of(src, "g"), Ok(4));
    }

    #[test]
    fn issue507_shadow_register_exchanges_are_stack_neutral() {
        let src = "f:\n    ex af, af'\n    push af\n    exx\n    pop af\n    exx\n    ex af, af'\n    ret\n";
        assert_eq!(depth_of(src, "f"), Ok(2));
        // A raw instruction that does touch SP stays unknown.
        assert!(depth_of("f:\n    ld sp, (0x8000)\n    ret\n", "f").is_err());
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
        let mut sd = StackDepths::new(&items).with_indirect_targets(vec!["g".into(), "h".into()]);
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
mod report_tests;
