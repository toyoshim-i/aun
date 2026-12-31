//! Hooks, payloads, and state statics of machine transitions, with the program all backends share.

#[allow(dead_code)]
#[path = "support/aarch64_vm.rs"]
mod aarch64_vm;

use aarch64_vm::Aarch64Vm;
use aun_aarch64::{AsmDialect, CompileOptions, compile_aarch64};

const TARGET: &str = r#"
target host : aarch64 {}
"#;
const PROGRAM: &str = include_str!("../../aun-ir/testdata/state_transitions.aun");
const STATE_EXIT: &str = include_str!("../../aun-ir/testdata/state_exit.aun");
const CONCAT: &str = include_str!("../../aun-ir/testdata/concat.aun");
const SELF_TRANSITION: &str = include_str!("../../aun-ir/testdata/self_transition.aun");

fn check(program: &str, entry: &str, expected: u16) {
    let src = format!("{}{program}", TARGET.replace("run_transitions", entry));
    let prog = aun_front::compile_str(0, &src).expect("front-end compile");
    for release in [false, true] {
        let mut opts = if release {
            CompileOptions::release()
        } else {
            CompileOptions::debug()
        };
        opts.dialect = AsmDialect::Elf;
        let out = compile_aarch64(&prog, opts).expect("compile_aarch64");
        let mut vm = Aarch64Vm::new();
        vm.load_asm(&out.asm_listing);
        assert_eq!(vm.call(entry, &[]) as u16, expected, "release={release}");
    }
}

#[test]
fn hierarchical_transitions_run_hooks_and_copy_payloads() {
    check(PROGRAM, "run_transitions", 3230);
}

#[test]
fn transitions_end_the_handlers_of_the_states_they_leave() {
    // Hosted code has no interrupts to mask.
    let program = STATE_EXIT.replace("critical {", "{");
    check(&program, "run_state_exit", 24228);
}

#[test]
fn self_transitions_leave_the_state_and_enter_it_again() {
    check(SELF_TRANSITION, "run_self_transition", 53408);
}

#[test]
fn concatenation_carry_sums_and_rotates_match_the_interpreter() {
    check(CONCAT, "run_carry_sums", 57550);
    check(CONCAT, "run_rotates", 26995);
    check(CONCAT, "run_rotate_counts", 11932);
    check(CONCAT, "run_carry_chains", 63554);
    check(CONCAT, "run_concat_places", 26625);
}
