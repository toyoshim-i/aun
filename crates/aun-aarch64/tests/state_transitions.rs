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
        opts.dialect = AsmDialect::Elf;
        let out = compile_aarch64(&prog, opts).expect("compile_aarch64");
        let mut vm = Aarch64Vm::new();
        vm.load_asm(&out.asm_listing);
        assert_eq!(
            vm.call("run_transitions", &[]) as u16,
            3230,
            "release={release}"
        );
    }
}
