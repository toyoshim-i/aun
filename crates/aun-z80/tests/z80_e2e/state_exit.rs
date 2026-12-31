//! Transitions that end the handlers of the states they leave, with the program all backends share.

use super::*;

const STATE_EXIT: &str = include_str!("../../../aun-ir/testdata/state_exit.aun");
const SELF_TRANSITION: &str = include_str!("../../../aun-ir/testdata/self_transition.aun");

const TARGET: &str = r#"
target board : z80 {
    space MainRam   @ 0x0100..0x9FFF;
    stack MainStack @ 0x9E00..0x9FFF;
    on_swap(ops: &const [LoadOp]) => mock_swap(ops);
}

extern "asm" {
    fn hal_copy_blob(blob_id: u8 in A, dst: u16 in DE, len: u16 in BC) clobbers(AF, BC, DE, HL);
}

static mut SWAPS: u8;

fn mock_swap(ops: &const [LoadOp]) {
    SWAPS = SWAPS +% 1u8;
    let n: u16 = ops.len();
    let mut i: u16 = 0u16;
    while i < n {
        let op: LoadOp = ops[i];
        hal_copy_blob(op.blob_id, op.dst, op.size);
        i = i +% 1u16;
    }
}

pub fn main() -> u16 { run_state_exit() }
"#;

const HAL: &str = r#"
hal_copy_blob:
    ; Blobs are staged at 0xA000 + blob_id * 0x0800.
    add a, a
    add a, a
    add a, a
    add a, 0xA0
    ld h, a
    ld l, 0
    ld a, b
    or c
    ret z
    ldir
    ret
"#;

/// Runs the program with the given states overlaid and returns the number of swaps.
fn check(overlaid: &[&str], opts: CompileOptions) -> u8 {
    run(STATE_EXIT, "run_state_exit", 24228, overlaid, opts)
}

fn run(program: &str, entry: &str, expected: u16, overlaid: &[&str], opts: CompileOptions) -> u8 {
    let mut program = program.to_string();
    for state in overlaid {
        let decl = format!("state {state}");
        assert_eq!(program.matches(&decl).count(), 1, "{decl}");
        program = program.replace(&decl, &format!("#[swap_boundary] {decl}"));
    }
    let target = TARGET.replace("run_state_exit", entry);
    let prog = aun_front::compile_str(0, &format!("{target}{program}")).expect("front-end compile");
    let hal = [aun_z80::ExternalAsm {
        name: "hal.s".to_string(),
        source: HAL.to_string(),
        owner_state: None,
        is_startup: false,
    }];
    let release = opts.release;
    let out = aun_z80::compile_z80_with_external_asms(
        &prog,
        &hal,
        CompileOptions {
            code_origin: 0x0100,
            ram_base: 0x8000,
            ..opts
        },
    )
    .expect("compile_z80");
    assert_eq!(out.overlays.len(), overlaid.len());

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    let origin = out.code_origin as usize;
    cpu.ram[origin..origin + out.resident_bin.len()].copy_from_slice(&out.resident_bin);
    for ovl in &out.overlays {
        assert!(ovl.bin.len() <= 0x800);
        let staged = 0xA000 + ovl.id as usize * 0x800;
        cpu.ram[staged..staged + ovl.bin.len()].copy_from_slice(&ovl.bin);
    }
    cpu.sp = 0x9FFF;
    cpu.write8(0xFFFF, 0x76);
    cpu.push16(0xFFFF);
    cpu.pc = out.symbols["main"];
    cpu.halted = false;
    while !cpu.halted {
        assert!(
            cpu.steps < 200_000,
            "timeout: {overlaid:?} release={release}"
        );
        cpu.step(&mut hal);
    }
    assert_eq!(cpu.hl(), expected, "{overlaid:?} release={release}");
    assert_eq!(cpu.sp, 0x9FFF);
    let swaps = out.globals.iter().find(|g| g.name == "SWAPS").unwrap();
    cpu.ram[swaps.addr as usize]
}

#[test]
fn transitions_end_the_handlers_of_the_states_they_leave() {
    for opts in [
        CompileOptions::debug(),
        CompileOptions::release(),
        release_no_shadow(),
    ] {
        assert_eq!(check(&[], opts), 0);
    }
}

#[test]
fn transitions_out_of_overlaid_states_return_before_the_code_is_replaced() {
    for opts in [CompileOptions::debug(), CompileOptions::release()] {
        assert!(check(&["Play "], opts.clone()) > 0);
        // The code of `Walk` and `Swim` replaces each other.
        assert!(check(&["Play ", "Walk", "Swim"], opts) > 2);
    }
}

#[test]
fn self_transitions_leave_the_state_and_enter_it_again() {
    let run = |overlaid: &[&str], opts| {
        run(
            SELF_TRANSITION,
            "run_self_transition",
            53408,
            overlaid,
            opts,
        )
    };
    for opts in [
        CompileOptions::debug(),
        CompileOptions::release(),
        release_no_shadow(),
    ] {
        assert_eq!(run(&[], opts.clone()), 0);
        // The code of the state is loaded once, by the transition from `Off`.
        assert_eq!(run(&["On ", "Run ", "One "], opts), 2);
    }
}
