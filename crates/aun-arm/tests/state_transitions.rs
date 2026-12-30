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

fn check(program: &str) {
    let src = format!("{TARGET}{program}");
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
        assert_eq!(vm.read32(0x2004_0200), 3230, "release={release}");
    }
}

#[test]
fn hierarchical_transitions_run_hooks_and_copy_payloads() {
    check(PROGRAM);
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
    check(&overlaid);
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
