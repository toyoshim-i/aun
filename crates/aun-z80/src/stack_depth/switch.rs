//! Non-returning loader handoffs (#527 / #531).
use super::*;
use crate::lir::{Reg16, RegSet};

impl StackDepths<'_> {
    fn is_noreturn_switch(&self, entry: &str) -> bool {
        self.noreturn_switches.contains(entry)
            || entry
                .strip_prefix('_')
                .is_some_and(|s| self.noreturn_switches.contains(s))
            || self.noreturn_switches.contains(&format!("_{entry}"))
    }

    pub(super) fn check_switch(&mut self, entry: &str, site: usize, sp: u16) -> bool {
        type CopiedStubs = Vec<(u16, usize)>;
        type SwitchState = (usize, i32, Option<usize>, Option<u16>, CopiedStubs);
        let saved_assumptions = self.used_assumptions.clone();
        // Work state: `(idx, depth, hl_label, de_addr, copied_stubs)`.
        let mut work: Vec<SwitchState> = vec![(site + 1, 0i32, None, None, Vec::new())];
        let mut seen: HashMap<usize, (i32, CopiedStubs)> = HashMap::new();
        let mut assumptions = std::collections::BTreeMap::new();
        let mut switch_jumps: Vec<usize> = Vec::new();
        let mut peak = 0;
        let ok = 'walk: {
            while let Some((i, depth, mut hl_label, mut de_addr, mut copied_stubs)) = work.pop() {
                match seen.get_mut(&i) {
                    Some((prev_d, prev_stubs)) if *prev_d == depth => {
                        let met: CopiedStubs = prev_stubs
                            .iter()
                            .filter(|e| copied_stubs.contains(e))
                            .copied()
                            .collect();
                        if met.len() == prev_stubs.len() {
                            continue;
                        }
                        *prev_stubs = met.clone();
                        copied_stubs = met;
                    }
                    Some(_) => break 'walk false,
                    None => {
                        seen.insert(i, (depth, copied_stubs.clone()));
                    }
                }
                let Some(item) = self.items.get(i) else {
                    break 'walk false;
                };
                let inst = match item {
                    LirItem::Inst(inst) => inst,
                    LirItem::Label(_)
                    | LirItem::Comment(_)
                    | LirItem::Blank
                    | LirItem::Region(_)
                    | LirItem::Equ(..) => {
                        work.push((i + 1, depth, hl_label, de_addr, copied_stubs));
                        continue;
                    }
                    _ => break 'walk false,
                };
                if self.patched.contains(&i) {
                    break 'walk false;
                }
                let mut e = inst.effects();
                if let LirInst::Raw(text) = inst
                    && is_stack_neutral_raw(text)
                {
                    e.stack = StackEffect::Adjust(0);
                    e.flow = ControlFlow::Next;
                    e.unknown = false;
                }
                if e.unknown {
                    break 'walk false;
                }
                // #531: Track `ld hl, <local_label>; ld de, <org>; ...; ldir` so a subsequent
                // `jp <org>` (when not overridden by `[stack.externs]`) enters `<local_label>`.
                if matches!(inst, LirInst::Ldir)
                    && let (Some(base_idx), Some(org)) = (hl_label, de_addr)
                {
                    copied_stubs.retain(|&(o, _)| o != org);
                    copied_stubs.push((org, base_idx));
                }
                let mut next_hl = hl_label;
                let mut next_de = de_addr;
                match inst {
                    LirInst::Ld16Imm {
                        dst: Reg16::HL,
                        val: SymExpr::Sym(lbl),
                    } => next_hl = self.local_label_idx(lbl),
                    LirInst::Ld16Imm {
                        dst: Reg16::DE,
                        val: SymExpr::Addr(org),
                    } => next_de = Some(*org),
                    LirInst::Ld16Imm {
                        dst: Reg16::DE,
                        val: SymExpr::Sym(name),
                    } => next_de = self.equs.get(name.as_str()).copied(),
                    _ => {
                        if e.writes.intersects(RegSet::r16(Reg16::HL)) {
                            next_hl = None;
                        }
                        if e.writes.intersects(RegSet::r16(Reg16::DE)) {
                            next_de = None;
                        }
                    }
                }
                hl_label = next_hl;
                de_addr = next_de;

                if let ControlFlow::Call {
                    conditional,
                    target,
                } = e.flow
                {
                    let call_ret = call_stack_bytes(e.stack);
                    let resolved = self.resolve_target(target);
                    let callee = self.depth_outcome(resolved);
                    if callee.unknown.is_some() || !callee.escapes.is_empty() {
                        break 'walk false;
                    }
                    let mut shapes = callee.exits.clone();
                    shapes.sort();
                    shapes.dedup();
                    let (cleanup, skip) = match shapes.as_slice() {
                        [] => (0, Some(0)),
                        [one] => *one,
                        _ => break 'walk false,
                    };
                    if skip != Some(0) || (conditional && cleanup != 0) {
                        break 'walk false;
                    }
                    peak = peak.max(depth + call_ret + i32::from(callee.bytes));
                    let declared = i32::from(self.lookup_callee_cleanup(resolved));
                    let next_depth = depth - if declared != 0 { declared } else { cleanup };
                    if next_depth < 0 {
                        break 'walk false;
                    }
                    work.push((i + 1, next_depth, None, None, copied_stubs));
                    continue;
                }

                let StackEffect::Adjust(delta) = e.stack else {
                    break 'walk false;
                };
                let depth = depth - i32::from(delta);
                if depth < 0 {
                    break 'walk false;
                }
                peak = peak.max(depth);
                match e.flow {
                    ControlFlow::Next => work.push((i + 1, depth, hl_label, de_addr, copied_stubs)),
                    ControlFlow::Halt => {}
                    ControlFlow::Branch {
                        conditional,
                        target,
                    } => {
                        if conditional {
                            work.push((i + 1, depth, None, None, copied_stubs.clone()));
                        }
                        let resolved = self.resolve_target(target);
                        if let Some(rel_bytes) = parse_dot_relative_target(resolved)
                            && let Some(idx) = resolve_dot_relative_idx(self.items, i, rel_bytes)
                        {
                            work.push((idx, depth, None, None, copied_stubs));
                        } else if let Some(idx) = self.local_label_idx(resolved) {
                            work.push((idx, depth, None, None, copied_stubs));
                        } else if !self.labels.contains_key(resolved)
                            && self.is_noreturn_switch(entry)
                            && let Some((key, bytes, detail)) =
                                self.lookup_extern_contract(resolved)
                        {
                            // An external byte bound alone says nothing about return behavior.
                            peak = peak.max(depth + i32::from(bytes));
                            assumptions.insert(key, detail);
                        } else if let Some(org) = code_labels::parse_imm_u16(resolved)
                            .or_else(|| self.equs.get(resolved).copied())
                            && let Some(&(_, base_idx)) =
                                copied_stubs.iter().find(|&&(o, _)| o == org)
                        {
                            switch_jumps.push(i);
                            work.push((base_idx, depth, None, None, copied_stubs));
                        } else {
                            break 'walk false;
                        }
                    }
                    _ => break 'walk false,
                }
            }
            true
        };
        if !ok || peak > i32::from(sp) {
            self.used_assumptions = saved_assumptions;
            return false;
        }
        self.resolved_switch_jumps.extend(switch_jumps);
        if !assumptions.is_empty() {
            self.used_assumptions.extend(assumptions);
            self.used_assumptions.insert(
                format!("{entry}@0x{sp:04X}"),
                format!("declared noreturn in [stack.switch], fresh stack {peak} bytes"),
            );
        }
        let bound = self
            .switch_roots
            .entry((entry.to_string(), sp))
            .or_default();
        *bound = (*bound).max(peak as u16);
        true
    }
}

#[test]
fn issue527_bounded_handoff_keeps_stacks_separate() {
    let mut contract = StackContract::default();
    contract.extern_bytes.insert("0xF200".into(), 8);
    contract.noreturn_switches.insert("launch".into());
    let analyze = |tail: &str, contract: &StackContract| {
        let items = crate::lir::parse_zilog_to_lir(&format!(
            "launch:\n push hl\n ld sp, 0xF1FE\n push bc\n push de\n ld hl, .Lchain_stub\n ld de, 0xF200\n ld bc, .Lchain_stub_end - .Lchain_stub\n ldir\n {tail}\n"
        ));
        analyze_program_with_contract(&items, &IrProgram::default(), &["launch".into()], contract)
    };
    let report = analyze("jp 0xF200", &contract);
    assert_eq!(report.max_stack_bytes, Some(4), "{report:?}");
    assert!(
        report
            .assumptions
            .iter()
            .any(|a| a.detail.contains("fresh stack 12 bytes"))
    );
    for tail in ["ret", "jp 0xF201", "jp z, 0xF200", "ld sp, hl", "nop"] {
        assert!(analyze(tail, &contract).max_stack_bytes.is_none(), "{tail}");
    }
    contract.noreturn_switches.clear();
    assert!(analyze("jp 0xF200", &contract).max_stack_bytes.is_none());
}

#[test]
fn issue527_check_all_local_paths() {
    let analyze = |tail: &str| {
        let items = crate::lir::parse_zilog_to_lir(&format!(
            "launch:\n ld sp, 0x8000\n jr z, done\n push bc\n {tail}\ndone:\n halt\n"
        ));
        analyze_program_with_contract(
            &items,
            &IrProgram::default(),
            &["launch".into()],
            &StackContract::default(),
        )
    };
    let safe = analyze("wait:\n jp wait");
    assert_eq!(safe.max_stack_bytes, Some(2), "{safe:?}");
    assert_eq!(safe.switch_roots[&("launch".into(), 0x8000)], 2);
    for tail in ["ret", "wait:\n push af\n jp wait", "jp (hl)"] {
        assert!(analyze(tail).max_stack_bytes.is_none());
    }
}
