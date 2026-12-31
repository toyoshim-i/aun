//! Hooks, payloads, and state statics of machine transitions, with the program all backends share.

mod support;

use aun_i8086::{CompileOptions, compile_i8086};
use support::i8086_vm::I8086Vm;

const TARGET: &str = r#"
target dos : i8086 {
    space Code @ 0x0100..0x7FFF;
    space Ram  @ 0x8000..0xEFFF;
    stack Main @ 0xF000..0xFFFE;
}
static mut OUT: u16 @ 0x8000;
fn main() { OUT = run_transitions(); }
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
        opts.emit_dos_com = true;
        let out = compile_i8086(&prog, opts).expect("compile_i8086");
        let mut vm = I8086Vm::new_dos_com(out.dos_com.as_ref().unwrap());
        vm.run(400_000).expect("run");
        assert_eq!(vm.read16(0x1000, 0x8000), expected, "release={release}");
    }
}

#[test]
fn hierarchical_transitions_run_hooks_and_copy_payloads() {
    check(PROGRAM, "run_transitions", 3230);
}

#[test]
fn transitions_end_the_handlers_of_the_states_they_leave() {
    check(STATE_EXIT, "run_state_exit", 24228);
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
