//! Hooks, payloads, and state statics of machine transitions, with the program all backends share.

use aun_wasm::vm::WasmVm;
use aun_wasm::{CompileOptions, compile_wasm};

const TARGET: &str = r#"
target web : wasm32 {}
"#;
const PROGRAM: &str = include_str!("../../aun-ir/testdata/state_transitions.aun");

#[test]
fn hierarchical_transitions_run_hooks_and_copy_payloads() {
    let src = format!("{TARGET}{PROGRAM}");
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
            vm.call_export("run_transitions", &[]).unwrap(),
            Some(3230),
            "release={release}"
        );
    }
}
