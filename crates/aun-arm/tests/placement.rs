#[path = "support/thumb_vm.rs"]
#[allow(dead_code)]
mod thumb_vm;
use aun_arm::{CompileOptions, compile_arm};
use thumb_vm::{StopReason, ThumbVm};

#[test]
fn recursive_sram_entry_survives_inlining() {
    let src = r#"
target r : arm(cortex_m33) {
    space XipFlash : code        @ 0x10000000..0x103FFFFF;
    space SramCode : sram_code   @ 0x20000000..0x2000FFFF;
    space SramData : ram         @ 0x20010000..0x2007FFFF;
    space ScratchX : state_frame @ 0x20080000..0x200807FF;
    stack Msp                    @ 0x20080800..0x20080FFF;
}
static mut A: [u32; 64];
static mut N: u32 = 0u32;
fn work(i: u32) { A[i & 63u32] = A[(i +% 1u32) & 63u32] +% N; }
#[space(SramCode, recursive)]
fn audio_loop() { loop { N = N +% 1u32; work(N); } }
pub fn main() { N = 3u32; audio_loop(); }
"#;
    let prog = aun_front::compile_str(0, src).unwrap();
    let out = compile_arm(&prog, CompileOptions::release()).unwrap();
    assert!(
        out.symbols
            .iter()
            .any(|(name, &addr)| name.contains("__audio_loop_")
                && (0x20000000..0x20010000).contains(&addr))
    );
    assert!(out.asm_listing.contains("blx r12"));
}

#[test]
fn swap_sibling_images_and_call_hook() {
    let src = r#"
target r : arm(cortex_m33) {
    space XipFlash : code        @ 0x10000000..0x103FFFFF;
    space SramCode : sram_code   @ 0x20000000..0x2000FFFF;
    space SramData : ram         @ 0x20010000..0x2007FFFF;
    space ScratchX : state_frame @ 0x20080000..0x200807FF;
    stack Msp                    @ 0x20080800..0x20080FFF;
    on_swap(ops: &const [LoadOp]) => do_swap(ops);
}

static mut A: [u32; 64];
static mut N: u32 = 0u32;
static mut META: [u32;4] @ 0x20070000;

fn do_swap(ops: &const [LoadOp]) {
    N = N +% (ops.len() as u32);
    META[0] = (META[0] << 4u32) | ((ops[0].blob_id as u32) +% 1u32);
    META[1] = ops[0].space as u32;
    META[2] = ops[0].dst as u32;
    META[3] = ops[0].size as u32;
}

#[inline(never)]
pub fn shared() -> u32 { N }
#[inline(never)]
fn synth_work(i: u32) { A[i & 63u32] = A[(i +% 1u32) & 63u32] +% shared(); }
fn mapper_work(i: u32) { A[(i +% 7u32) & 63u32] = A[i & 63u32] ^ shared(); }

machine Fw {
    #[swap_boundary(SramCode)]
    state Synth { k: u32 };
    #[swap_boundary(SramCode)]
    state Game { k: u32 };
    transitions {
        Synth -> Synth | Game;
        Game -> Synth;
    }
    on Synth {
        fn step(&mut self) { self.k = self.k +% 1u32; synth_work(self.k); }
    }
    on Game {
        fn on_enter(&mut self) { A[50] = N; }
        fn on_exit(&mut self) { A[51] = N; }
        fn step(&mut self) { self.k = self.k +% 3u32; mapper_work(self.k); }
    }
}

pub fn main() {
    let mut fw: Fw = Fw::new();
    fw.transit(Synth { k: 0u32 });
    fw.step();
    fw.transit(Game { k: 0u32 });
    fw.step();
    fw.transit(Synth { k: 3u32 });
    fw.step();
}
"#;
    let prog = aun_front::compile_str(0, src).unwrap();
    for opts in [CompileOptions::debug(), CompileOptions::release()] {
        let out = compile_arm(&prog, opts.clone()).unwrap();
        let sym = |name: &str| out.symbols[name];
        let a = sym("__aun_overlay_m0_s0_vma");
        let b = sym("__aun_overlay_m0_s1_vma");
        assert_eq!(a, b);
        assert_eq!(out.overlay_images.len(), 2);
        assert!(
            out.symbols
                .iter()
                .any(|(k, &v)| k.starts_with("__shared_") && v < 0x20000000)
        );
        assert!(
            out.symbols
                .iter()
                .any(|(k, &v)| k.starts_with("__synth_work_")
                    && v >= a
                    && v < a + sym("__aun_overlay_m0_s0_size"))
        );
        assert_ne!(
            sym("__aun_overlay_m0_s0_lma"),
            sym("__aun_overlay_m0_s1_lma")
        );
        for name in ["Synth", "Game"] {
            assert!(out.symbols.iter().any(
                |(k, &v)| k.starts_with(&format!("__Fw__{name}__step_"))
                    && v >= a + 4
                    && v < 0x20010000
            ));
        }
        assert_eq!(
            out.sram_code_bytes,
            a - 0x20000000 + sym("__aun_overlay_m0_s0_size").max(sym("__aun_overlay_m0_s1_size"))
        );
        let mut vm = ThumbVm::new();
        vm.load_flash(&out.resident_bin);
        assert!(matches!(vm.run(100000), StopReason::HaltLoop(_)));
        assert_eq!(vm.read32(0x200100c8), 2, "game enter after swap");
        assert_eq!(vm.read32(0x200100cc), 2, "game exit before swap");
        assert_eq!(vm.read32(0x20010100), 3, "hook count");
        assert_eq!(vm.read32(0x20010004), 1, "synth result");
        assert_eq!(vm.read32(0x20010028), 2, "game result");
        assert_eq!(vm.read32(0x20010010), 3, "synth reloaded");
        assert_eq!(vm.read32(a), sym("__aun_overlay_m0_s0_lma"));
        assert_eq!(vm.read32(0x20070000) & 0xfff, 0x121);
        assert_eq!(vm.read32(0x20070004), 1);
        assert_eq!(vm.read32(0x20070008), a - 0x20000000);
        assert_eq!(vm.read32(0x2007000c), sym("__aun_overlay_m0_s0_size"));
        for (i, blob) in out.overlay_images.values().enumerate() {
            let start = (sym(&format!("__aun_overlay_m0_s{i}_lma")) - 0x10000000) as usize;
            assert_eq!(blob, &out.resident_bin[start..start + blob.len()]);
        }
        let limit = 0x20000000u32 + out.sram_code_bytes - 1;
        for (end, ok) in [(limit, true), (limit - 1, false)] {
            let code = src.replace("0x2000FFFF", &format!("0x{end:X}"));
            let p = aun_front::compile_str(0, &code).unwrap();
            let res = compile_arm(&p, opts.clone());
            if ok {
                res.unwrap();
            } else {
                assert!(res.unwrap_err().contains("SramCode overflow"));
            }
        }
    }
}

#[test]
fn swap_boundary_single_caller_dispatch_preserves_overlays() {
    let src = r#"
target r : arm(cortex_m33) {
    space XipFlash : code        @ 0x10000000..0x103FFFFF;
    space SramCode : sram_code   @ 0x20000000..0x2000FFFF;
    space SramData : ram         @ 0x20010000..0x2007FFFF;
    space ScratchX : state_frame @ 0x20080000..0x200807FF;
    stack Msp                    @ 0x20080800..0x20080FFF;
    on_swap(ops: &const [LoadOp]) => on_swap(ops);
}

static mut A: [u32; 64];
static mut MODE: Fw;

fn on_swap(_ops: &const [LoadOp]) {}

#[inline(never)]
fn synth_work(i: u32) { A[i & 63u32] = A[(i +% 1u32) & 63u32] +% 1u32; }
#[inline(never)]
fn game_work(i: u32) { A[(i +% 7u32) & 63u32] = A[i & 63u32] ^ 3u32; }

machine Fw {
    #[swap_boundary(SramCode)]
    state Synth;
    #[swap_boundary(SramCode)]
    state Game;
    transitions {
        Synth -> Game;
        Game -> Synth;
    }
    on Synth {
        fn step(&mut self, i: u32) { synth_work(i); }
    }
    on Game {
        fn step(&mut self, i: u32) { game_work(i); }
    }
}

pub fn main() {
    MODE = Fw::new();
    for i in 0u32..4u32 {
        if (i & 1u32) != 0u32 { MODE.transit(Game); } else { MODE.transit(Synth); }
        MODE.step(i);
    }
}
"#;
    let prog = aun_front::compile_str(0, src).unwrap();
    let out = compile_arm(&prog, CompileOptions::release()).unwrap();
    let sym = |name: &str| out.symbols[name];
    let s0_vma = sym("__aun_overlay_m0_s0_vma");
    let s1_vma = sym("__aun_overlay_m0_s1_vma");
    let s0_size = sym("__aun_overlay_m0_s0_size");
    let s1_size = sym("__aun_overlay_m0_s1_size");
    assert_eq!(s0_vma, s1_vma);
    assert!(
        s0_size > 4,
        "Synth overlay should not be empty (got {s0_size})"
    );
    assert!(
        s1_size > 4,
        "Game overlay should not be empty (got {s1_size})"
    );
    assert!(
        out.symbols
            .iter()
            .any(|(k, &v)| k.starts_with("__synth_work_") && v >= s0_vma && v < s0_vma + s0_size),
        "synth_work should be placed in Synth overlay"
    );
    assert!(
        out.symbols
            .iter()
            .any(|(k, &v)| k.starts_with("__game_work_") && v >= s1_vma && v < s1_vma + s1_size),
        "game_work should be placed in Game overlay"
    );
    let mut vm = ThumbVm::new();
    vm.load_flash(&out.resident_bin);
    assert!(matches!(vm.run(100000), StopReason::HaltLoop(_)));
}

#[test]
fn issue693_multiple_sram_code_spaces_copy_execute_and_check_limits() {
    let src = r#"
target pico2 : arm(cortex_m33) {
    space XipFlash @ 0x10000000..0x103FFFFF;
    space SramCode : sram_code @ 0x20000000..0x2000DFFF;
    space SramData @ 0x20010000..0x2007FFFF;
    space ScratchX @ 0x20080000..0x20080FFF;
    space ScratchYCode : sram_code @ 0x20081400..0x20081DFF;
    stack Msp @ 0x20081E00..0x20081FFF;
}

static mut OUT: [u32; 3] @ 0x20011000;

#[space(SramCode)]
#[inline(never)]
pub fn core0_synth(x: u32) -> u32 {
    x +% 10u32
}

#[inline(never)]
fn core1_helper(x: u32) -> u32 {
    x +% 20u32
}

#[space(ScratchYCode, recursive)]
#[inline(never)]
pub fn core1_bus_loop(x: u32) -> u32 {
    core1_helper(x) +% 3u32
}

pub fn main() {
    OUT[0] = core0_synth(5u32);
    OUT[1] = core1_bus_loop(7u32);
    OUT[2] = 0x6930_0693u32;
}
"#;
    let prog = aun_front::compile_str(0, src).unwrap();
    let out = compile_arm(&prog, CompileOptions::release()).unwrap();

    let s0_vma = out.symbols["__aun_sram_code_vma"];
    let s0_end = out.symbols["__aun_sram_code_end"];
    let s1_vma = out.symbols["__aun_sram_code_1_vma"];
    let s1_end = out.symbols["__aun_sram_code_1_end"];
    assert_eq!(s0_vma, 0x2000_0000);
    assert_eq!(s1_vma, 0x2008_1400);
    assert!(s0_end > s0_vma && s0_end <= 0x2000_E000);
    assert!(s1_end > s1_vma && s1_end <= 0x2008_1E00);

    // core0_synth is placed in SramCode; core1_bus_loop and its recursive callee
    // core1_helper are placed in ScratchYCode.
    assert!(
        out.symbols
            .iter()
            .any(|(k, &v)| k.starts_with("__core0_synth_") && v >= s0_vma && v < s0_end),
        "core0_synth must be placed in SramCode"
    );
    assert!(
        out.symbols
            .iter()
            .any(|(k, &v)| k.starts_with("__core1_bus_loop_") && v >= s1_vma && v < s1_end),
        "core1_bus_loop must be placed in ScratchYCode"
    );
    assert!(
        out.symbols
            .iter()
            .any(|(k, &v)| k.starts_with("__core1_helper_") && v >= s1_vma && v < s1_end),
        "core1_helper must inherit ScratchYCode via recursive placement"
    );

    // Boot copy loops copy both SRAM code spaces from Flash to their respective VMAs and run.
    let mut vm = ThumbVm::new();
    vm.load_flash(&out.resident_bin);
    let stop = vm.run(100_000);
    assert!(matches!(stop, StopReason::HaltLoop(_)), "got {stop:?}");
    assert_eq!(vm.read32(0x2001_1000), 15);
    assert_eq!(vm.read32(0x2001_1004), 30);
    assert_eq!(vm.read32(0x2001_1008), 0x6930_0693);

    // Overflowing the second sram_code space must report ScratchYCode overflow.
    let tight = src.replace("0x20081DFF", "0x20081407");
    let prog_tight = aun_front::compile_str(0, &tight).unwrap();
    let err = compile_arm(&prog_tight, CompileOptions::release()).unwrap_err();
    assert!(
        err.contains("ScratchYCode overflow"),
        "expected ScratchYCode overflow error, got: {err}"
    );
}

#[test]
fn arm_e2e_issue702_direct_bl_between_nearby_sram_code_spaces() {
    let src = r#"
        target rp2350 : arm(cortex_m33) {
            space XipFlash @ 0x10000000..0x103FFFFF;
            space SramCode : sram_code @ 0x20000000..0x2000DFFF;
            space ScratchYCode : sram_code @ 0x20081600..0x20081DFF;
            space MainRam @ 0x20010000..0x2001FFFF;
        }

        static mut OUT: [u32; 2] @ 0x20011000;

        #[space(SramCode)]
        #[inline(never)]
        pub fn sram_helper(x: u32) -> u32 {
            (x +% 7u32) *% 3u32
        }

        #[space(ScratchYCode)]
        #[inline(never)]
        pub fn scratch_y_caller(v: u32) -> u32 {
            sram_helper(v) +% 1u32
        }

        pub fn main() {
            OUT[0] = scratch_y_caller(10u32);
            OUT[1] = sram_helper(20u32);
        }
    "#;
    let prog = aun_front::compile_str(0, src).unwrap();
    let out = compile_arm(&prog, CompileOptions::release()).unwrap();
    let asm = &out.asm_listing;

    // 1. Call from ScratchYCode (0x20081600) to SramCode (0x20000000) is ~518 KiB apart
    // (< +/-16 MiB), so it must use a direct `bl` instead of `movw`/`movt`/`orr`/`blx r12`.
    let caller_start = asm
        .find("\n__scratch_y_caller")
        .expect("scratch_y_caller def");
    let caller_end = asm[caller_start..]
        .find(".end_sram_code")
        .map_or(asm.len(), |o| caller_start + o);
    let caller_body = &asm[caller_start..caller_end];
    assert!(
        caller_body
            .lines()
            .any(|l| l.trim().starts_with("bl ") && l.contains("sram_helper")),
        "issue #702: expected direct `bl sram_helper` between ScratchYCode and SramCode:\n{caller_body}"
    );
    assert!(
        !caller_body.contains("blx r12"),
        "issue #702: unexpected long-call veneer `blx r12` between nearby sram_code spaces:\n{caller_body}"
    );

    // 2. Call from XipFlash (0x10000000) to ScratchYCode/SramCode (0x20000000+, 256 MiB apart)
    // must still use `blx r12`.
    let main_start = asm.find("\n__main_").expect("main");
    let main_end = asm[main_start + 1..]
        .find("\n.sram_code")
        .map_or(asm.len(), |o| main_start + 1 + o);
    let main_body = &asm[main_start..main_end];
    assert!(
        main_body.contains("blx r12"),
        "issue #702: XIP -> SRAM call (256 MiB apart) must still use long-call veneer:\n{main_body}"
    );

    // 3. Execute in the Thumb-2 VM to verify the PC-relative BL offset lands cleanly at SramCode.
    let mut vm = ThumbVm::new();
    vm.load_flash(&out.resident_bin);
    let stop = vm.run(100_000);
    assert!(matches!(stop, StopReason::HaltLoop(_)), "got {stop:?}");
    assert_eq!(vm.read32(0x2001_1000), (10 + 7) * 3 + 1);
    assert_eq!(vm.read32(0x2001_1004), (20 + 7) * 3);
}

/// A block that branches to a numeric address, such as a ROM routine, does not call the
/// address-taken function that may swap the image it runs from.
#[test]
fn issue1040_asm_call_to_external_address_keeps_overlay_placement() {
    let src = |call: &str| {
        format!(
            r#"
target rp2350 : arm(cortex_m33) {{
    space XipFlash : code        @ 0x10000000..0x103FFFFF;
    space SramCode : sram_code   @ 0x20000000..0x2000FFFF;
    space SramData : ram         @ 0x20010000..0x2007FFFF;
    space ScratchX : state_frame @ 0x20080000..0x200807FF;
    stack Msp                    @ 0x20080800..0x20080FFF;
    on_swap(ops: &const [LoadOp]) => do_swap(ops);
}}
static mut OUT: [u32; 4];
static mut ENTRY: u32 = 0u32;
static mut ROM: u32 = 0u32;
static mut FW: Fw;
fn do_swap(_ops: &const [LoadOp]) {{}}

#[inline(never)]
fn rom_call(entry: u32) {{
    unsafe {{ {call} }}
}}
#[inline(never)]
fn work(i: u32) {{ OUT[i & 3u32] = i; if ROM != 0u32 {{ rom_call(ROM); }} }}

machine Fw {{
    #[swap_boundary(SramCode)]
    state Synth;
    #[swap_boundary(SramCode)]
    state Game;
    transitions {{ Synth -> Game; Game -> Synth; }}
    on Synth {{ fn step(&mut self) {{ work(1u32); OUT[2] = 5u32; }} }}
    on Game {{ fn step(&mut self) {{ OUT[3] = 7u32; }} }}
}}

// Started by the boot ROM of the other core.
pub fn other_core() {{ FW.transit(Game); FW.step(); }}

pub fn main() {{
    ENTRY = addr_of(other_core) | 1u32;
    FW = Fw::new();
    FW.transit(Synth);
    FW.step();
}}
"#
        )
    };
    let compile = |call: &str| {
        let prog = aun_front::compile_str(0, &src(call)).unwrap();
        compile_arm(&prog, CompileOptions::release())
    };
    let out = compile(
        r#"asm!("push {{r4, lr}}\nblx r12\npop {{r4, lr}}", in("r12") entry, clobbers(r0, r1, r2, r3, r12));"#,
    )
    .unwrap();
    let start = out.symbols["__aun_overlay_m0_s0_vma"];
    let image = start..start + out.symbols["__aun_overlay_m0_s0_size"];
    assert!(
        out.symbols
            .iter()
            .any(|(k, v)| k.starts_with("__work_") && image.contains(v))
    );
    // A target that the block computes may be any function, here one that calls back into the
    // running state.
    let err = compile(
        r#"asm!("push {{r4, lr}}\nldr r12, [r12]\nblx r12\npop {{r4, lr}}", in("r12") entry, clobbers(r0, r1, r2, r3, r12));"#,
    )
    .unwrap_err();
    assert!(err.contains("recursive call"), "{err}");
}
