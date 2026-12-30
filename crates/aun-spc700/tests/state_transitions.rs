//! Hooks, payloads, and state statics of machine transitions, with the program all backends share.

#[path = "support/spc700_vm.rs"]
mod spc700_vm;

use aun_spc700::{CompileOptions, compile_spc700};
use spc700_vm::{Spc700Vm, StopReason};

const TARGET: &str = r#"
target snes_apu : spc700 {
    space DirectPage @ 0x0000..0x00EF;
    stack HwStack    @ 0x0100..0x01FF;
    space Code       @ 0x0200..0x3FFF;
    space ARam       @ 0x4000..0xFFBF;
}
static mut OUT: u16 @ 0x5000;
pub fn main() { OUT = run_transitions(); }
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
        opts.spc_header = Some(aun_link::SpcHeaderConfig::new("AUN SPC700 E2E", 0x0200));
        let out = compile_spc700(&prog, opts).expect("compile_spc700");
        let mut vm = Spc700Vm::new();
        vm.load_spc(out.spc_file.as_ref().unwrap()).expect("load");
        assert!(matches!(vm.run(400_000), StopReason::HaltLoop(_)));
        assert_eq!(
            u16::from_le_bytes([vm.aram[0x5000], vm.aram[0x5001]]),
            3230,
            "release={release}"
        );
    }
}
