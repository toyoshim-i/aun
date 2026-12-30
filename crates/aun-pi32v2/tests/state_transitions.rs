//! Hooks, payloads, and state statics of machine transitions, with the program all backends share.

#[allow(dead_code)]
mod support;

use aun_pi32v2::{CompileOptions, StateModel, compile_pi32v2};
use support::pi32v2_vm::Pi32v2Vm;

const TARGET: &str = r#"
target fm1 : pi32v2 {}
"#;
const PROGRAM: &str = include_str!("../../aun-ir/testdata/state_transitions.aun");

#[test]
fn hierarchical_transitions_run_hooks_and_copy_payloads() {
    let src = format!("{TARGET}{PROGRAM}");
    let prog = aun_front::compile_str(0, &src).expect("front-end compile");
    for release in [false, true] {
        let mut opts = if release {
            CompileOptions::release()
        } else {
            CompileOptions::debug()
        };
        opts.state_model = StateModel::StaticBss;
        let out = compile_pi32v2(&prog, opts).expect("compile_pi32v2");
        let mut vm = Pi32v2Vm::load(&out.asm_listing);
        assert_eq!(
            vm.call("run_transitions", &[]) as u16,
            3230,
            "release={release}"
        );
    }
}
