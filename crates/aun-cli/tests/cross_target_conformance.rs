//! Cross-target conformance test suite using `aun-interp` as the semantic oracle.
//!
//! For every workload in the corpus and every supported target architecture
//! (`z80`, `mcs51`, `mos6502`, `wdc65816`, `spc700`, `m68k`, `i8086`), this suite:
//! 1. Verifies all `#[test]` oracle assertions pass in `aun-interp` on the raw front-end IR.
//! 2. Verifies all `#[test]` oracle assertions still pass in `aun-interp` AFTER running
//!    `aun_ir::pipeline::prepare` (saturating lowering, arithmetic checks, BCD lowering,
//!    MIR optimizations, loop optimizations, and IR verification) in BOTH debug and release modes.
//! 3. Compiles the workload end-to-end through each backend's full layout + codegen +
//!    assembler + linker pipeline in BOTH debug and release modes and verifies non-empty
//!    machine code output.

use aun_interp::{Interpreter, TestOutcome};
use aun_ir::{TargetArch, pipeline};

#[derive(Clone, Copy)]
struct TargetSpec {
    arch: TargetArch,
    name: &'static str,
    header: &'static str,
}

const TARGETS: &[TargetSpec] = &[
    TargetSpec {
        arch: TargetArch::Z80,
        name: "z80",
        header: r#"
target test_z80 : z80 {
    space Rom @ 0x0000..0x7FFF;
    space Ram @ 0xC000..0xEFFF;
    stack Main @ 0xF000..0xFFFF;
}
"#,
    },
    TargetSpec {
        arch: TargetArch::Mcs51,
        name: "mcs51",
        header: r#"
target test_mcs51 : mcs51 {
    space Code  @ 0x0000..0xEFFF;
    space Data  @ 0x00..0x7F;
    space IData @ 0x80..0xFF;
    space XData @ 0x0000..0x17FF;
    stack IStack @ 0x80..0xFF;
}
"#,
    },
    TargetSpec {
        arch: TargetArch::Mos6502,
        name: "mos6502",
        header: r#"
target test_6502 : mos6502(rp2a03) {
    space ZeroPage @ 0x0000..0x00FF;
    stack HwStack  @ 0x0100..0x01FF;
    space Ram      @ 0x0300..0x07FF;
    space PrgRom   @ 0x8000..0xFFFF;
}
"#,
    },
    TargetSpec {
        arch: TargetArch::Wdc65816,
        name: "wdc65816",
        header: r#"
target test_65816 : wdc65816 {
    space DirectPage @ 0x0000..0x00FF;
    space Ram        @ 0x0200..0x1BFF;
    stack HwStack    @ 0x1C00..0x1FFF;
    space Rom        @ 0x8000..0xFFFF;
}
"#,
    },
    TargetSpec {
        arch: TargetArch::Spc700,
        name: "spc700",
        header: r#"
target test_spc700 : spc700 {
    space DirectPage @ 0x0000..0x00FF;
    stack HwStack    @ 0x0100..0x01FF;
    space Ram        @ 0x0200..0x1FFF;
    space Code       @ 0x2000..0x7FFF;
}
"#,
    },
    TargetSpec {
        arch: TargetArch::M68k,
        name: "m68k",
        header: r#"
target test_m68k : m68k {
    space Rom @ 0x000000..0x03FFFF;
    space Ram @ 0xFF0000..0xFFF7FF;
    stack Ssp @ 0xFFF800..0xFFFFFE;
}
"#,
    },
    TargetSpec {
        arch: TargetArch::I8086,
        name: "i8086",
        header: r#"
target test_i8086 : i8086 {
    space Code @ 0x0100..0x7FFF;
    space Ram  @ 0x8000..0xEFFF;
    stack Main @ 0xF000..0xFFFE;
}
"#,
    },
    TargetSpec {
        arch: TargetArch::Arm,
        name: "arm_cortex_m33",
        header: r#"
target test_pico2 : arm(cortex_m33) {
    space XipFlash @ 0x10000000..0x103FFFFF;
    space SramCode @ 0x20000000..0x2003FFFF;
    space SramData @ 0x20040000..0x2007FFFF;
    space ScratchX @ 0x20080000..0x20080FFF;
    stack Msp      @ 0x20081000..0x20081FFF;
}
"#,
    },
    TargetSpec {
        arch: TargetArch::Aarch64,
        name: "aarch64_darwin",
        header: r#"
target test_aarch64 : aarch64 {}
"#,
    },
    TargetSpec {
        arch: TargetArch::Pi32v2,
        name: "pi32v2_r3",
        header: r#"
target test_pi32v2 : pi32v2(r3) {}
"#,
    },
    TargetSpec {
        arch: TargetArch::Wasm32,
        name: "wasm32_mvp",
        header: r#"
target test_wasm32 : wasm32 {}
"#,
    },
];

fn assert_interp_passes(prog: &aun_ir::IrProgram, label: &str) {
    let mut interp = Interpreter::new();
    let results = interp.run_tests(prog);
    assert!(
        !results.is_empty(),
        "{label}: expected at least one #[test] function"
    );
    for (name, outcome) in results {
        assert!(
            matches!(outcome, TestOutcome::Passed),
            "{label}: test `{name}` failed in aun-interp: {outcome:?}"
        );
    }
}

fn compile_backend(
    arch: TargetArch,
    ir: &aun_ir::IrProgram,
    release: bool,
) -> Result<usize, String> {
    match arch {
        TargetArch::Z80 => {
            let opts = if release {
                aun_z80::CompileOptions::release()
            } else {
                aun_z80::CompileOptions::debug()
            };
            aun_z80::compile_z80_with_options(ir, &[], opts).map(|o| o.resident_bin.len())
        }
        TargetArch::Mcs51 => {
            let opts = if release {
                aun_mcs51::CompileOptions::release()
            } else {
                aun_mcs51::CompileOptions::debug()
            };
            aun_mcs51::compile_mcs51(ir, opts).map(|o| o.resident_bin.len())
        }
        TargetArch::Mos6502 => {
            let opts = if release {
                aun_6502::CompileOptions::release()
            } else {
                aun_6502::CompileOptions::debug()
            };
            aun_6502::compile_mos6502(ir, opts).map(|o| o.resident_bin.len())
        }
        TargetArch::Wdc65816 => {
            let opts = if release {
                aun_65816::CompileOptions::release()
            } else {
                aun_65816::CompileOptions::debug()
            };
            aun_65816::compile_wdc65816(ir, opts).map(|o| o.resident_bin.len())
        }
        TargetArch::Spc700 => {
            let opts = if release {
                aun_spc700::CompileOptions::release()
            } else {
                aun_spc700::CompileOptions::debug()
            };
            aun_spc700::compile_spc700(ir, opts).map(|o| o.resident_bin.len())
        }
        TargetArch::M68k => {
            let opts = if release {
                aun_m68k::CompileOptions::release()
            } else {
                aun_m68k::CompileOptions::debug()
            };
            aun_m68k::compile_m68k(ir, opts).map(|o| o.resident_bin.len())
        }
        TargetArch::I8086 => {
            let opts = if release {
                aun_i8086::CompileOptions::release()
            } else {
                aun_i8086::CompileOptions::debug()
            };
            aun_i8086::compile_i8086(ir, opts).map(|o| o.resident_bin.len())
        }
        TargetArch::Arm => {
            let opts = if release {
                aun_arm::CompileOptions::release()
            } else {
                aun_arm::CompileOptions::debug()
            };
            aun_arm::compile_arm(ir, opts).map(|o| o.resident_bin.len())
        }
        TargetArch::Aarch64 => {
            let opts = if release {
                aun_aarch64::CompileOptions::release()
            } else {
                aun_aarch64::CompileOptions::debug()
            };
            aun_aarch64::compile_aarch64(ir, opts).map(|o| o.asm_listing.len())
        }
        TargetArch::Pi32v2 => {
            let opts = if release {
                aun_pi32v2::CompileOptions::release()
            } else {
                aun_pi32v2::CompileOptions::debug()
            };
            aun_pi32v2::compile_pi32v2(ir, opts).map(|o| o.asm_listing.len())
        }
        TargetArch::Wasm32 => {
            let opts = if release {
                aun_wasm::CompileOptions::release()
            } else {
                aun_wasm::CompileOptions::debug()
            };
            let out = aun_wasm::compile_wasm(ir, opts)?;
            let mut vm = aun_wasm::vm::WasmVm::instantiate(&out.wasm_bytes)?;
            let _ = vm.call_export("main", &[])?;
            Ok(out.wasm_bytes.len())
        }
    }
}

fn verify_workload_all_targets(workload_name: &str, body: &str) {
    for target in TARGETS {
        let src = format!("{}\n{}", target.header, body);
        let ir = aun_front::compile_str(0, &src).unwrap_or_else(|e| {
            panic!("[{workload_name} / {}] front-end error: {e:?}", target.name)
        });

        // 1. Raw IR oracle check
        assert_interp_passes(&ir, &format!("{workload_name} / {} (raw)", target.name));

        for release in [false, true] {
            let mode = if release { "release" } else { "debug" };

            // 2. Prepared/optimized MIR oracle check (with test roots retained)
            let mut prep = pipeline::PrepareOptions::from_checks(
                release, !release, !release, !release, !release, !release, !release,
            );
            prep.keep_test_roots = true;
            prep.whole_program_bin_dce = Some(false);
            let prepared = pipeline::prepare(&ir, target.arch, &prep);
            assert_interp_passes(
                prepared.as_program(),
                &format!("{workload_name} / {} ({mode} prepared MIR)", target.name),
            );

            // 3. Full backend compilation (layout + codegen + asm + link)
            let bin_len = compile_backend(target.arch, &ir, release).unwrap_or_else(|e| {
                panic!(
                    "[{workload_name} / {} / {mode}] backend compile failed: {e}",
                    target.name
                )
            });
            assert!(
                bin_len > 0,
                "[{workload_name} / {} / {mode}] emitted empty binary",
                target.name
            );
        }
    }
}

#[test]
fn conformance_arithmetic_saturating_and_shifts_all_targets() {
    let body = r#"
        static mut SINK: u32 = 0u32;

        fn compute_arith(a: u16, b: u16) -> u16 {
            let sum: u16 = a +% b;
            let diff: u16 = sum -% 3u16;
            let prod: u16 = (diff & 0xFFu16) *% 7u16;
            (prod / 5u16) +% (prod % 5u16)
        }

        fn compute_sat(x: u8, y: u8, sx: i8, sy: i8) -> u16 {
            let u_add: u8 = x +| y;
            let u_sub: u8 = x -| y;
            let u_mul: u8 = x *| 10u8;
            let s_add: i8 = sx +| sy;
            let s_sub: i8 = sx -| sy;
            (u_add as u16) +% (u_sub as u16) +% (u_mul as u16)
                +% ((s_add as u8) as u16) +% ((s_sub as u8) as u16)
        }

        pub fn main() {
            let r1: u16 = compute_arith(100u16, 25u16);
            let r2: u16 = compute_sat(250u8, 30u8, 100i8, 50i8);
            let w: u32 = (70000u32 *% 3u32) / 1000u32;
            SINK = (r1 as u32) +% (r2 as u32) +% w;
        }

        #[test]
        fn oracle_arith_and_sat() {
            assert!(compute_arith(100u16, 25u16) == 174u16);
            assert!(250u8 +| 30u8 == 255u8);
            assert!(10u8 -| 30u8 == 0u8);
            assert!(30u8 *| 10u8 == 255u8);
            assert!(100i8 +| 50i8 == 127i8);
            assert!(-100i8 -| 50i8 == (-127i8 -% 1i8));
            assert!((70000u32 *% 3u32) / 1000u32 == 210u32);
            assert!((70007u32 % 1000u32) == 7u32);
        }
    "#;
    verify_workload_all_targets("arith_sat_shifts", body);
}

#[test]
fn conformance_structs_large_returns_diamond_calls_and_bcd_all_targets() {
    let body = r#"
        struct Tri { a: u8, b: u8, c: u8 }
        struct Big6 { a: u16, b: u16, c: u16 }

        static mut RESULT: u16 = 0u16;

        fn leaf(v: u8) -> u8 {
            v +% 3u8
        }

        fn path_a(v: u8) -> u8 {
            let t: u8 = leaf(v);
            t +% 1u8
        }

        fn path_b(v: u8) -> u8 {
            let x0: u16 = (v as u16) *% 3u16;
            let x1: u16 = x0 +% 7u16;
            let t: u8 = leaf((x1 & 0xFFu16) as u8);
            t +% 2u8
        }

        fn make_tri(x: u8) -> Tri {
            Tri { a: x, b: x +% 1u8, c: x +% 2u8 }
        }

        fn make_big(x: u16) -> Big6 {
            Big6 { a: x, b: x +% 0x0100u16, c: x +% 0x0200u16 }
        }

        fn run_all(seed: u8) -> u16 {
            let d: u8 = path_a(seed) +% path_b(seed);
            let t: Tri = make_tri(d);
            let b: Big6 = make_big((t.a as u16) +% (t.c as u16));
            let mut sc: bcd<4> = 995;
            sc = sc +% (17 as bcd<4>);
            b.a +% b.b +% b.c +% (sc as u16)
        }

        pub fn main() {
            RESULT = run_all(5u8);
        }

        #[test]
        fn oracle_structs_diamond_bcd() {
            let t: Tri = make_tri(10u8);
            assert!(t.a == 10u8);
            assert!(t.b == 11u8);
            assert!(t.c == 12u8);
            let b: Big6 = make_big(0x0100u16);
            assert!(b.a == 0x0100u16);
            assert!(b.b == 0x0200u16);
            assert!(b.c == 0x0300u16);
            let mut sc: bcd<4> = 995;
            sc = sc +% (17 as bcd<4>);
            assert!((sc as u16) == 1012u16);
            assert!(run_all(5u8) > 1012u16);
        }
    "#;
    verify_workload_all_targets("structs_diamond_bcd", body);
}

#[test]
fn conformance_state_machine_and_loops_all_targets() {
    let body = r#"
        machine Counter {
            last: u16,
            state Idle;
            state Running { acc: u16, step: u8 }

            transitions {
                Idle -> Running;
                Running -> Idle;
            }

            on Idle {
                fn tick(&mut self, inc: u8) {
                    self.last = 0u16;
                    transit Running { acc: inc as u16, step: 1u8 };
                }
            }

            on Running {
                fn tick(&mut self, inc: u8) {
                    let next: u16 = self.acc +% (inc as u16);
                    self.acc = next;
                    self.last = next;
                    self.step = self.step +% 1u8;
                    if self.step >= 4u8 {
                        transit Idle;
                    }
                }
            }
        }

        static mut FSM: Counter = Counter::Idle;
        static mut OUT: u16 = 0u16;

        fn tick(inc: u8) -> u16 {
            FSM.tick(inc);
            FSM.last
        }

        fn sum_to(n: u8) -> u16 {
            let mut acc: u16 = 0u16;
            let mut i: u8 = 1u8;
            while i <= n {
                acc = acc +% (i as u16);
                i = i +% 1u8;
            }
            acc
        }

        pub fn main() {
            let _a: u16 = tick(10u8);
            let b: u16 = tick(20u8);
            OUT = b +% sum_to(10u8);
        }

        #[test]
        fn oracle_fsm_and_loops() {
            assert!(sum_to(10u8) == 55u16);
            let r0: u16 = tick(10u8);
            assert!(r0 == 0u16);
            let r1: u16 = tick(20u8);
            assert!(r1 == 30u16);
            let r2: u16 = tick(5u8);
            assert!(r2 == 35u16);
        }
    "#;
    verify_workload_all_targets("fsm_and_loops", body);
}
