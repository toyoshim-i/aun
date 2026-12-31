//! Hooks, payloads, and state statics of machine transitions, with the program all backends share.

#[allow(dead_code)]
#[path = "support/thumb_vm.rs"]
mod thumb_vm;

use aun_arm::{CompileOptions, compile_arm};
use thumb_vm::{StopReason, ThumbVm};

const TARGET: &str = r#"
target pico2 : arm(cortex_m33) {
    space XipFlash : code @ 0x10000000..0x103FFFFF;
    space SramCode : sram_code @ 0x20000000..0x2003FFFF;
    space SramData : ram @ 0x20040000..0x2007FFFF;
    stack Msp      @ 0x20081000..0x20081FFF;
    on_swap(ops: &const [LoadOp]) => do_swap(ops);
}
fn do_swap(_ops: &const [LoadOp]) {}
static mut OUT: u32 @ 0x20040200;
pub fn main() { OUT = run_transitions() as u32; }
"#;
const PROGRAM: &str = include_str!("../../aun-ir/testdata/state_transitions.aun");
const STATE_EXIT: &str = include_str!("../../aun-ir/testdata/state_exit.aun");
const CONCAT: &str = include_str!("../../aun-ir/testdata/concat.aun");
const SELF_TRANSITION: &str = include_str!("../../aun-ir/testdata/self_transition.aun");

fn check(program: &str, entry: &str, expected: u32) {
    let src = format!("{}{program}", TARGET.replace("run_transitions", entry));
    let prog = aun_front::compile_str(0, &src).expect("front-end compile");
    for release in [false, true] {
        let opts = if release {
            CompileOptions::release()
        } else {
            CompileOptions::debug()
        };
        let out = compile_arm(&prog, opts).expect("compile_arm");
        let mut vm = ThumbVm::new();
        vm.load_flash(&out.resident_bin);
        assert!(matches!(vm.run(400_000), StopReason::HaltLoop(_)));
        assert_eq!(vm.read32(0x2004_0200), expected, "release={release}");
    }
}

#[test]
fn hierarchical_transitions_run_hooks_and_copy_payloads() {
    check(PROGRAM, "run_transitions", 3230);
}

#[test]
fn overlaid_transitions_run_hooks_and_copy_payloads() {
    let overlaid = PROGRAM
        .replace(
            "    state Title;",
            "    #[swap_boundary(SramCode)]\n    state Title;",
        )
        .replace(
            "    state Play {",
            "    #[swap_boundary(SramCode)]\n    state Play {",
        );
    check(&overlaid, "run_transitions", 3230);
}

#[test]
fn transitions_end_the_handlers_of_the_states_they_leave() {
    check(STATE_EXIT, "run_state_exit", 24228);
    let overlaid = STATE_EXIT
        .replace(
            "    state Title;",
            "    #[swap_boundary(SramCode)]\n    state Title;",
        )
        .replace(
            "    state Play {",
            "    #[swap_boundary(SramCode)]\n    state Play {",
        );
    check(&overlaid, "run_state_exit", 24228);
}

#[test]
fn self_transitions_leave_the_state_and_enter_it_again() {
    check(SELF_TRANSITION, "run_self_transition", 53408);
}

#[test]
fn unlisted_dynamic_transition_traps_in_debug_builds() {
    let src = format!(
        "{}{PROGRAM}",
        TARGET.replace(
            "OUT = run_transitions() as u32;",
            "OUT = 1u32; GAME.walk(1u8); OUT = 2u32; GAME.walk(2u8); OUT = 3u32;"
        )
    );
    let prog = aun_front::compile_str(0, &src).expect("front-end compile");
    for (opts, last) in [(CompileOptions::debug(), 2), (CompileOptions::release(), 3)] {
        let out = compile_arm(&prog, opts).expect("compile_arm");
        let mut vm = ThumbVm::new();
        vm.load_flash(&out.resident_bin);
        assert!(matches!(vm.run(400_000), StopReason::HaltLoop(_)));
        assert_eq!(vm.read32(0x2004_0200), last);
    }
}

#[test]
fn concatenation_carry_sums_and_rotates_match_the_interpreter() {
    check(CONCAT, "run_carry_sums", 57550);
    check(CONCAT, "run_rotates", 26995);
    check(CONCAT, "run_rotate_counts", 11932);
    check(CONCAT, "run_carry_chains", 63554);
    check(CONCAT, "run_concat_places", 26625);
}
