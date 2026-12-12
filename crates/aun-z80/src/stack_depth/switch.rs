//! Explicit non-returning loader handoffs (#527).
use super::*;

impl StackDepths<'_> {
    /// Only accept a straight-line handoff to a contracted external jump.
    /// Keep the fresh stack's peak separate from the abandoned caller frame.
    pub(super) fn check_switch(&mut self, entry: &str, site: usize, sp: u16) -> bool {
        if !self.noreturn_switches.contains(entry) {
            return false;
        }
        let mut depth = 0i32;
        let mut peak = 0;
        for (i, item) in self.items.iter().enumerate().skip(site + 1) {
            let inst = match item {
                LirItem::Inst(inst) => inst,
                LirItem::Label(_)
                | LirItem::Comment(_)
                | LirItem::Blank
                | LirItem::Region(_)
                | LirItem::Equ(..) => continue,
                _ => return false,
            };
            if self.patched.contains(&i) {
                return false;
            }
            let e = inst.effects();
            if let ControlFlow::Branch {
                conditional: false,
                target,
            } = e.flow
            {
                let Some((key, bytes, detail)) = self.lookup_extern_contract(target) else {
                    return false;
                };
                peak = peak.max(depth + i32::from(bytes));
                if peak > i32::from(sp) {
                    return false;
                }
                self.used_assumptions.insert(key, detail);
                self.used_assumptions.insert(format!("{entry}@0x{sp:04X}"),
                    format!("declared noreturn in [stack.switch], fresh stack {peak} bytes including {target}"));
                return true;
            }
            if e.flow != ControlFlow::Next || e.unknown {
                return false;
            }
            let StackEffect::Adjust(delta) = e.stack else {
                return false;
            };
            depth -= i32::from(delta);
            if depth < 0 {
                return false;
            }
            peak = peak.max(depth);
        }
        false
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
