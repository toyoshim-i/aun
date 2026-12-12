//! Non-returning loader handoffs (#527).
use super::*;

impl StackDepths<'_> {
    pub(super) fn check_switch(&mut self, entry: &str, site: usize, sp: u16) -> bool {
        let mut work = vec![(site + 1, 0i32)];
        let mut seen = HashMap::new();
        let mut assumptions = std::collections::BTreeMap::new();
        let mut peak = 0;
        while let Some((i, depth)) = work.pop() {
            if let Some(prev) = seen.insert(i, depth) {
                if prev != depth {
                    return false;
                }
                continue;
            }
            let Some(item) = self.items.get(i) else {
                return false;
            };
            let inst = match item {
                LirItem::Inst(inst) => inst,
                LirItem::Label(_)
                | LirItem::Comment(_)
                | LirItem::Blank
                | LirItem::Region(_)
                | LirItem::Equ(..) => {
                    work.push((i + 1, depth));
                    continue;
                }
                _ => return false,
            };
            if self.patched.contains(&i) {
                return false;
            }
            let e = inst.effects();
            if e.unknown {
                return false;
            }
            let StackEffect::Adjust(delta) = e.stack else {
                return false;
            };
            let depth = depth - i32::from(delta);
            if depth < 0 {
                return false;
            }
            peak = peak.max(depth);
            match e.flow {
                ControlFlow::Next => work.push((i + 1, depth)),
                ControlFlow::Halt => {}
                ControlFlow::Branch {
                    conditional,
                    target,
                } => {
                    if conditional {
                        work.push((i + 1, depth));
                    }
                    if let Some(idx) = self.local_label_idx(target) {
                        work.push((idx, depth));
                    } else if !self.labels.contains_key(target)
                        && self.noreturn_switches.contains(entry)
                        && let Some((key, bytes, detail)) = self.lookup_extern_contract(target)
                    {
                        // An external byte bound alone says nothing about return behavior.
                        peak = peak.max(depth + i32::from(bytes));
                        assumptions.insert(key, detail);
                    } else {
                        return false;
                    }
                }
                _ => return false,
            }
        }
        if peak > i32::from(sp) {
            return false;
        }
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
