//! Hooks, payloads, and state statics of machine transitions, with the program all backends share.

#[path = "support/mcs51_vm.rs"]
mod mcs51_vm;

use aun_mcs51::{CompileOptions, compile_mcs51};
use mcs51_vm::{Mcs51Vm, StopReason};

const TARGET: &str = r#"
target board : mcs51(ch559) {
    space Data  : data  @ 0x08..0x7F;
    space IData : idata @ 0x80..0xFF;
    space XData : xdata @ 0x0000..0x17FF;
    stack IStack @ 0x80..0xFF;
}
#[space(XData)] static mut OUT: [u8; 2] @ 0x0100;
pub fn main() {
    let r: u16 = run_transitions();
    OUT[0] = (r & 0xFFu16) as u8;
    OUT[1] = (r >> 8u16) as u8;
}
"#;
const PROGRAM: &str = include_str!("../../aun-ir/testdata/state_transitions.aun");
const STATE_EXIT: &str = include_str!("../../aun-ir/testdata/state_exit.aun");
const CONCAT: &str = include_str!("../../aun-ir/testdata/concat.aun");
const SELF_TRANSITION: &str = include_str!("../../aun-ir/testdata/self_transition.aun");

fn check(program: &str, entry: &str, expected: u16) {
    let src = format!("{}{program}", TARGET.replace("run_transitions", entry));
    let prog = aun_front::compile_str(0, &src).expect("front-end compile");
    for release in [false, true] {
        let opts = if release {
            CompileOptions::release()
        } else {
            CompileOptions::debug()
        };
        let out = compile_mcs51(&prog, opts).expect("compile_mcs51");
        let mut vm = Mcs51Vm::new();
        vm.load_elf(&out.elf_bytes).expect("load");
        assert!(matches!(vm.run(400_000), StopReason::HaltLoop(_)));
        assert_eq!(
            u16::from_le_bytes([vm.xram[0x100], vm.xram[0x101]]),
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
