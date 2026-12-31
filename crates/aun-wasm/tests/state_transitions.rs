//! Hooks, payloads, and state statics of machine transitions, with the program all backends share.

use aun_wasm::vm::WasmVm;
use aun_wasm::{CompileOptions, compile_wasm};

const TARGET: &str = r#"
target web : wasm32 {}
"#;
const PROGRAM: &str = include_str!("../../aun-ir/testdata/state_transitions.aun");
const STATE_EXIT: &str = include_str!("../../aun-ir/testdata/state_exit.aun");
const SELF_TRANSITION: &str = include_str!("../../aun-ir/testdata/self_transition.aun");

fn check(program: &str, entry: &str, expected: i32) {
    let src = format!("{}{program}", TARGET.replace("run_transitions", entry));
    let prog = aun_front::compile_str(0, &src).expect("front-end compile");
    for release in [false, true] {
        let opts = if release {
            CompileOptions::release()
        } else {
            CompileOptions::debug()
        };
        let out = compile_wasm(&prog, opts).expect("compile_wasm");
        let mut vm = WasmVm::instantiate(&out.wasm_bytes).expect("instantiate");
        assert_eq!(
            vm.call_export(entry, &[]).unwrap(),
            Some(expected as _),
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
