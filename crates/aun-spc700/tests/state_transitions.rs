//! Hooks, payloads, and state statics of machine transitions, with the program all backends share.

#[path = "support/spc700_vm.rs"]
mod spc700_vm;

use aun_spc700::{CompileOptions, compile_spc700};
use spc700_vm::{Spc700Vm, StopReason};

const TARGET: &str = r#"
target snes_apu : spc700 {
    space DirectPage @ 0x0000..0x00EF;
    stack HwStack    @ 0x0100..0x01FF;
    space Code       @ 0x0200..0x7FFF;
    space ARam       @ 0x8000..0xFFBF;
}
static mut OUT: u16 @ 0x9000;
pub fn main() { OUT = run_transitions(); }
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
        opts.spc_header = Some(aun_link::SpcHeaderConfig::new("AUN SPC700 E2E", 0x0200));
        let out = compile_spc700(&prog, opts).expect("compile_spc700");
        let mut vm = Spc700Vm::new();
        vm.load_spc(out.spc_file.as_ref().unwrap()).expect("load");
        assert!(matches!(vm.run(400_000), StopReason::HaltLoop(_)));
        assert_eq!(
            u16::from_le_bytes([vm.aram[0x9000], vm.aram[0x9001]]),
            expected,
            "release={release}"
        );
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
