mod support;

use aun_pi32v2::{CompileOptions, StateModel, compile_pi32v2};
use std::path::Path;
use std::process::Command;
use support::pi32v2_vm::{Pi32v2Vm, Section};

fn compile(src: &str, state_model: StateModel, release: bool) -> aun_pi32v2::Pi32v2Output {
    let prog = aun_front::compile_str(0, src).expect("frontend compile failed");
    let mut opts = if release {
        CompileOptions::release()
    } else {
        CompileOptions::debug()
    };
    opts.state_model = state_model;
    opts.module_name = "test_mod".to_string();
    compile_pi32v2(&prog, opts).expect("pi32v2 codegen failed")
}

/// When `JIELI_TOOLCHAIN` is set (pointing at the JieLi Linux toolchain root containing
/// `pi32v2/bin/clang`), verify the emitted `.s` assembles cleanly under
/// `-target pi32v2 -mcpu=r3 -integrated-as -c`.
fn assert_assembles_with_jieli_clang(asm: &str) {
    let Ok(tc_root) = std::env::var("JIELI_TOOLCHAIN") else {
        return;
    };
    let clang = format!("{tc_root}/pi32v2/bin/clang");
    assert!(
        Path::new(&clang).exists(),
        "JIELI_TOOLCHAIN is set but `{clang}` does not exist"
    );
    let mut child = Command::new(&clang)
        .args([
            "-target",
            "pi32v2",
            "-mcpu=r3",
            "-integrated-as",
            "-x",
            "assembler",
            "-",
            "-c",
            "-o",
            "/dev/null",
        ])
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .expect("spawn jieli clang");
    use std::io::Write;
    child
        .stdin
        .as_mut()
        .unwrap()
        .write_all(asm.as_bytes())
        .unwrap();
    let out = child.wait_with_output().unwrap();
    assert!(
        out.status.success(),
        "JieLi clang failed to assemble:\n{}\n--- ASM ---\n{}",
        String::from_utf8_lossy(&out.stderr),
        asm
    );
}

#[test]
fn pi32v2_static_bss_synth_and_ram_text_recursive() {
    let src = r#"
target fm1 : pi32v2(r3) {
    space XipFlash : code @ 0x0200_0000..0x0210_0000;
    space SramCode : sram_code @ 0x01C0_0000..0x01C0_8000;
}

static WAVE: [i16; 8] = [0, 1000, 2000, 1000, 0, -1000, -2000, -1000];
static mut PHASE: u32 = 0;
static mut STEP: u32 = 1;
static mut GAIN: fixed<i32, 16> = 0.5;

#[cold]
fn cold_helper(x: i32) -> i32 {
    return x + 1;
}

fn osc_sample(p: u32) -> i16 {
    let idx: u32 = p & 7;
    return WAVE[idx];
}

#[space(SramCode, recursive)]
pub fn render_block(out: &mut [i16; 8]) -> i32 {
    let mut acc: i32 = 0;
    let mut i: u32 = 0;
    while i < 8 {
        let raw: i32 = osc_sample(PHASE) as i32;
        let scaled: fixed<i32, 16> = (raw as fixed<i32, 16>) * GAIN;
        let s: i16 = (scaled as i32) as i16;
        out[i] = s;
        acc = acc + (s as i32);
        PHASE = PHASE + STEP;
        i = i + 1;
    }
    return acc;
}

pub fn set_step(s: u32) -> i32 {
    STEP = s;
    return cold_helper(s as i32);
}
"#;

    let out = compile(src, StateModel::StaticBss, true);
    assert_assembles_with_jieli_clang(&out.asm_listing);
    assert!(
        out.c_header
            .contains("int32_t render_block(int16_t * out);")
    );
    assert!(out.c_header.contains("int32_t set_step(uint32_t s);"));
    assert!(
        out.asm_listing
            .contains(".section\t.ram_text,\"ax\",@progbits")
    );

    let mut vm = Pi32v2Vm::load(&out.asm_listing);
    // Verify section placement: render_block and its transitive helper live in .ram_text,
    // while set_step and #[cold] cold_helper stay in .text.
    assert_eq!(
        vm.label_sections.get("render_block"),
        Some(&Section::RamText)
    );
    assert_eq!(vm.label_sections.get("set_step"), Some(&Section::Text));
    for (lbl, sec) in &vm.label_sections {
        if lbl.contains("cold_helper") {
            assert_eq!(*sec, Section::Text, "{lbl} must stay in .text");
        }
        if lbl.contains("osc_sample") {
            assert_eq!(*sec, Section::RamText, "{lbl} must propagate to .ram_text");
        }
        if lbl == "__aun_mul64_shr_s" {
            assert_eq!(
                *sec,
                Section::RamText,
                "mul64 helper called from .ram_text must be in .ram_text"
            );
        }
    }

    // Call set_step(2) -> returns cold_helper(2) == 3
    assert_eq!(vm.call("set_step", &[2]), 3);

    // Call render_block(buf): WAVE[0,2,4,6,0,2,4,6] = [0,2000,0,-2000,0,2000,0,-2000]
    // scaled by 0.5 -> [0, 1000, 0, -1000, 0, 1000, 0, -1000], sum = 0.
    let buf = vm.alloc_host_buf(&[0u8; 16]);
    let sum = vm.call("render_block", &[buf]) as i32;
    assert_eq!(sum, 0);
    let samples: Vec<i16> = (0..8).map(|i| vm.read_u16(buf + i * 2) as i16).collect();
    assert_eq!(samples, vec![0, 1000, 0, -1000, 0, 1000, 0, -1000]);
}

#[test]
fn pi32v2_context_mode_multi_instance_and_stack_args() {
    let src = r#"
target fm1 : pi32v2 {}

static mut ACC: i32 = 10;

pub fn add5(a: i32, b: i32, c: i32, d: i32, e: i32) -> i32 {
    ACC = ACC + a + b + c + d + e;
    return ACC;
}

pub fn get_acc() -> i32 {
    return ACC;
}
"#;

    let out = compile(src, StateModel::Context, true);
    assert_assembles_with_jieli_clang(&out.asm_listing);
    assert!(out.c_header.contains("void aun_state_init(void *ctx);"));
    assert!(out.c_header.contains(
        "int32_t add5(void *ctx, int32_t a, int32_t b, int32_t c, int32_t d, int32_t e);"
    ));

    let mut vm = Pi32v2Vm::load(&out.asm_listing);
    let ctx_a = vm.alloc_host_buf(&vec![0xAA; out.state_size_bytes as usize]);
    let ctx_b = vm.alloc_host_buf(&vec![0xBB; out.state_size_bytes as usize]);

    vm.call("aun_state_init", &[ctx_a]);
    vm.call("aun_state_init", &[ctx_b]);

    assert_eq!(vm.call("get_acc", &[ctx_a]) as i32, 10);
    assert_eq!(vm.call("get_acc", &[ctx_b]) as i32, 10);

    // 5 user args + ctx => 6 args total (args d and e passed on stack!)
    assert_eq!(vm.call("add5", &[ctx_a, 1, 2, 3, 4, 5]) as i32, 25);
    assert_eq!(
        vm.call(
            "add5",
            &[
                ctx_b,
                (-1i32) as u32,
                (-2i32) as u32,
                (-3i32) as u32,
                (-4i32) as u32,
                (-5i32) as u32
            ]
        ) as i32,
        -5
    );
    assert_eq!(vm.call("get_acc", &[ctx_a]) as i32, 25);
    assert_eq!(vm.call("get_acc", &[ctx_b]) as i32, -5);
}

#[test]
fn pi32v2_state_machine_and_pool() {
    let src = r#"
target fm1 : pi32v2 {}

machine Env {
    level: i16,
    state Idle;
    state Attack;
    state Decay;

    transitions {
        Idle -> Attack;
        Attack -> Decay;
        Decay -> Idle;
    }

    on Idle {
        fn trigger(&mut self) {
            self.level = 0i16;
            goto Attack;
        }
        fn tick(&mut self) -> i16 { 0i16 }
    }
    on Attack {
        fn trigger(&mut self) {}
        fn tick(&mut self) -> i16 {
            self.level = self.level + 100i16;
            let v: i16 = self.level;
            if v >= 200i16 {
                goto Decay;
            }
            v
        }
    }
    on Decay {
        fn trigger(&mut self) {}
        fn tick(&mut self) -> i16 {
            self.level = self.level - 50i16;
            let v: i16 = self.level;
            if v <= 0i16 {
                goto Idle;
            }
            v
        }
    }
}

static mut ENV: Env = Env::Idle;

pub fn trigger() {
    ENV.trigger();
}

pub fn step_env() -> i16 {
    ENV.tick()
}
"#;

    let out = compile(src, StateModel::StaticBss, true);
    assert_assembles_with_jieli_clang(&out.asm_listing);

    let mut vm = Pi32v2Vm::load(&out.asm_listing);
    assert_eq!(vm.call("step_env", &[]) as i16, 0);
    vm.call("trigger", &[]);
    assert_eq!(vm.call("step_env", &[]) as i16, 100);
    // On reaching 200, `goto Decay;` exits the Attack handler (returns default 0) with level=200.
    assert_eq!(vm.call("step_env", &[]) as i16, 0);
    // Subsequent ticks run in Decay: 200 -> 150 -> 100 -> 50 -> 0 (goto Idle).
    assert_eq!(vm.call("step_env", &[]) as i16, 150);
    assert_eq!(vm.call("step_env", &[]) as i16, 100);
    assert_eq!(vm.call("step_env", &[]) as i16, 50);
    assert_eq!(vm.call("step_env", &[]) as i16, 0);
    assert_eq!(vm.call("step_env", &[]) as i16, 0);
}

#[test]
fn pi32v2_fixed32_div_inline_asm_critical_and_fn_ptr() {
    let src = r#"
target fm1 : pi32v2 {}

#[inline(never)]
fn add_two(a: i32, b: i32) -> i32 {
    a +% b
}

pub fn test_fixed32_div_s(a: fixed<i32, 16>, b: fixed<i32, 16>) -> fixed<i32, 16> {
    a / b
}

pub fn test_fixed32_div_u(a: fixed<u32, 16>, b: fixed<u32, 16>) -> fixed<u32, 16> {
    a / b
}

pub fn test_inline_asm_and_critical(x: i32, y: i32) -> i32 {
    let mut sum: i32 = 0i32;
    let mut diff: i32 = 0i32;
    let mut i: i32 = 0i32;
    critical {
        while i < 3i32 {
            let mut tmp: i32 = 0i32;
            unsafe {
                asm!(
                    "r4 = r0 + r1\nr0 = r4",
                    in("r0") x,
                    in("r1") y,
                    out("r0") tmp,
                    clobbers(r0, r4),
                );
            }
            sum = sum +% tmp;
            i = i +% 1i32;
        }
        unsafe {
            asm!(
                "r2 = r0 - r1",
                in("r0") x,
                in("r1") y,
                out("r0") sum,
                out("r2") diff,
                clobbers(r0, r2),
            );
        }
    }
    sum +% diff
}

pub fn test_fn_ptr() -> u32 {
    addr_of(add_two)
}
"#;

    let out = compile(src, StateModel::StaticBss, true);
    assert_assembles_with_jieli_clang(&out.asm_listing);
    assert!(out.asm_listing.contains("\tcli\n"));
    assert!(out.asm_listing.contains("\tcsync\n\tsti\n"));
    assert!(out.asm_listing.contains("__aun_div_fixed_s32:"));
    assert!(out.asm_listing.contains("__aun_div_fixed_u32:"));
    assert!(out.asm_listing.contains("__aun_thunk_"));

    let mut vm = Pi32v2Vm::load(&out.asm_listing);
    // Q16.16: 1.0 / 0.5 = 2.0 (0x20000), -3.0 / 1.5 = -2.0 (-0x20000)
    assert_eq!(
        vm.call("test_fixed32_div_s", &[0x1_0000, 0x0_8000]) as i32,
        0x2_0000
    );
    assert_eq!(
        vm.call("test_fixed32_div_s", &[(-0x3_0000i32) as u32, 0x1_8000]) as i32,
        -0x2_0000
    );
    assert_eq!(
        vm.call("test_fixed32_div_u", &[0x5_0000, 0x2_0000]),
        0x2_8000
    );

    // inline asm + critical: sum = 10, diff = 10 - 3 = 7 -> 17
    assert_eq!(vm.call("test_inline_asm_and_critical", &[10, 3]) as i32, 17);

    // AddrFn emits a C-ABI thunk `__aun_thunk_0` that forwards r0/r1 to Uchiguri param slots.
    assert_ne!(vm.call("test_fn_ptr", &[]), 0);
}

#[test]
fn pi32v2_issue433_div_fixed_u32_app_ram_and_cross_space_indirect_call() {
    let src = r#"
target fm1 : pi32v2(r3) {
    space XipFlash : code @ 0x0200_0000..0x0240_0000;
    space AppRam : sram_code @ 0x01C0_0000..0x01C2_0000;
}

#[inline(never)]
fn shared_helper(a: fixed<u32, 16>, b: fixed<u32, 16>) -> u32 {
    return (a / b).raw();
}

#[space(AppRam, recursive)]
pub fn hot_entry(a: fixed<u32, 16>, b: fixed<u32, 16>) -> u32 {
    return shared_helper(a, b);
}

pub fn cold_xip_caller(a: fixed<u32, 16>, b: fixed<u32, 16>) -> u32 {
    return shared_helper(a, b);
}
"#;
    let out = compile(src, StateModel::Context, true);
    assert_assembles_with_jieli_clang(&out.asm_listing);
    // 1. No invalid `(u)` suffix on logical right shifts in `__aun_div_fixed_u32`.
    assert!(
        !out.asm_listing.contains(">> r3 (u)") && !out.asm_listing.contains(">> 31 (u)"),
        "issue #433.1: logical right shift must not emit `(u)`:\n{}",
        out.asm_listing
    );
    // 2. `space AppRam: sram_code` emits `.section .app_ram,"ax",@progbits`.
    assert!(
        out.asm_listing
            .contains("\t.section\t.app_ram,\"ax\",@progbits\n"),
        "issue #433.2: expected `.app_ram` section for `AppRam` space:\n{}",
        out.asm_listing
    );
    // 3. Cold XIP caller invoking SRAM `shared_helper` uses indirect `r14 = ...; call r14`.
    let cold_body = out
        .asm_listing
        .split("__aun_fn_2_cold_xip_caller:\n")
        .nth(1)
        .expect("cold_xip_caller")
        .split(".size\t__aun_fn_2_cold_xip_caller")
        .next()
        .unwrap();
    assert!(
        cold_body.contains("r14 = __aun_fn_0_shared_helper\n\tcall r14"),
        "issue #433.3: cross-space XIP->SRAM call must use indirect `call r14`:\n{cold_body}"
    );
    // 4. Also verify explicit `CompileOptions::sram_section` override works.
    let prog = aun_front::compile_str(0, src).expect("front");
    let mut opts = CompileOptions::release();
    opts.state_model = StateModel::Context;
    opts.sram_section = Some(".custom_ram".to_string());
    let out_ov = compile_pi32v2(&prog, opts).expect("compile_pi32v2 override");
    assert!(
        out_ov
            .asm_listing
            .contains("\t.section\t.custom_ram,\"ax\",@progbits\n")
    );

    // 5. Execute both hot SRAM and cold XIP callers on the pi32v2 VM.
    let mut vm = Pi32v2Vm::load(&out.asm_listing);
    let ctx = vm.alloc_host_buf(&vec![0u8; out.state_size_bytes as usize]);
    assert_eq!(vm.call("hot_entry", &[ctx, 0x5_0000, 0x2_0000]), 0x2_8000);
    assert_eq!(
        vm.call("cold_xip_caller", &[ctx, 0x5_0000, 0x2_0000]),
        0x2_8000
    );
}

#[test]
fn pi32v2_issue434_hot_osc_loop_eliminates_r15_spills_and_coalesces_le16() {
    let src = r#"
target fm1 : pi32v2(r3) {
    space XipFlash : code @ 0x0200_0000..0x0240_0000;
    space AppRam : sram_code @ 0x01C0_0000..0x01C2_0000;
}

static PCM: [u8; 16] = [
    0x10, 0x01, 0x20, 0x02, 0x30, 0x03, 0x40, 0x04,
    0xF0, 0xFE, 0xE0, 0xFD, 0xD0, 0xFC, 0xC0, 0xFB,
];

#[space(AppRam, recursive)]
pub fn render_osc_fast(phase0: u32, step: u32, out: &mut [i32; 8]) -> i32 {
    let mut phase: u32 = phase0;
    let mut acc: i32 = 0;
    let mut i: u32 = 0;
    // Keep a partially unrolled loop to exercise immediate counter increments.
    #[unroll(85%)]
    while i < 8 {
        let idx: u32 = ((phase >> 17) & 7) << 1;
        let lo: u16 = PCM[idx] as u16;
        let hi: u16 = PCM[idx + 1] as u16;
        let sample: i32 = ((lo | (hi << 8)) as i16) as i32;
        out[i] = sample;
        acc = acc + sample;
        phase = phase + step;
        i = i + 1;
    }
    return acc;
}
"#;
    let out = compile(src, StateModel::Context, true);
    assert_assembles_with_jieli_clang(&out.asm_listing);

    let fn_body = out
        .asm_listing
        .split("__aun_fn_0_render_osc_fast:\n")
        .nth(1)
        .expect("render_osc_fast")
        .split(".size\t__aun_fn_0_render_osc_fast")
        .next()
        .unwrap();

    // 1. Hot loop body should have zero `[r15+` SSA temp spills/reloads (only prologue param loads).
    let loop_part = fn_body.split(".L_f0_bb1:").nth(1).unwrap_or(fn_body);
    assert!(
        !loop_part.contains("[r15+"),
        "issue #434: expected zero [r15+] spills inside hot render_osc_fast loop:\n{fn_body}"
    );
    // 2. 16-bit LE byte-pair load coalesced into `h[...] (s)`.
    assert!(
        fn_body.contains("h[") && fn_body.contains("(s)"),
        "issue #434: expected 16-bit LE load coalescing to `h[...]`:\n{fn_body}"
    );
    // 3. Immediate increment `+=` (OSR strided pointer / unrolled counter) used instead of `r1 = imm; r0 = r0 + r1`.
    assert!(
        fn_body.contains("+= "),
        "issue #434: expected immediate `+=` increment in loop:\n{fn_body}"
    );

    // 4. Verify exact execution on the pi32v2 VM.
    let mut vm = Pi32v2Vm::load(&out.asm_listing);
    let ctx = vm.alloc_host_buf(&vec![0u8; out.state_size_bytes as usize]);
    let out_buf = vm.alloc_host_buf(&[0u8; 32]);
    let acc = vm.call("render_osc_fast", &[ctx, 0, 1 << 17, out_buf]) as i32;
    // Samples: 0x0110 (272) + 0x0220 (544) + 0x0330 (816) + 0x0440 (1088)
    //        + 0xFEF0 (-272) + 0xFDE0 (-544) + 0xFCD0 (-816) + 0xFBC0 (-1088) = 0
    assert_eq!(acc, 0, "render_osc_fast acc mismatch (#434):\n{fn_body}");
    assert_eq!(vm.read_u32(out_buf) as i32, 0x0110);
    assert_eq!(vm.read_u32(out_buf + 16) as i32, -0x0110);
}

#[test]
fn pi32v2_issue438_inline_mul64_smin_smax_rmw_scaled_and_sroa() {
    let src = r#"
pub fn dsp_mul_clamp(a: fixed<i32, 15>, b: fixed<i32, 15>) -> fixed<i32, 15> {
    let prod: fixed<i32, 15> = a * b;
    let hi: fixed<i32, 15> = if prod > 1.0 { 1.0 } else { prod };
    let lo: fixed<i32, 15> = if hi < -1.0 { -1.0 } else { hi };
    return lo;
}

pub fn scaled_rmw_sum(table: &[i16; 8], acc: &mut [i32; 4], idx: i32) -> i32 {
    let s: i32 = table[idx & 7] as i32;
    let slot: i32 = idx & 3;
    acc[slot] = acc[slot] + s;
    return s;
}

pub fn sroa_unroll_mix(x: i32) -> i32 {
    let mut o: [i32; 8] = [0; 8];
    let mut i: u32 = 0;
    while i < 8 {
        o[i] = x + (i as i32);
        i = i + 1;
    }
    let mut sum: i32 = 0;
    let mut j: u32 = 0;
    while j < 8 {
        sum = sum + o[j];
        j = j + 1;
    }
    return sum;
}
"#;
    let out = compile(src, StateModel::Context, true);
    assert_assembles_with_jieli_clang(&out.asm_listing);

    let mul_body = out
        .asm_listing
        .split("__aun_fn_0_dsp_mul_clamp:\n")
        .nth(1)
        .expect("dsp_mul_clamp")
        .split(".size\t__aun_fn_0_dsp_mul_clamp")
        .next()
        .unwrap();
    // 1. Fixed-point multiply is inlined (`r1_r0 = rA * rB (s)` + `r1_r0 >>>= 15`), zero helper call.
    assert!(
        mul_body.contains("r1_r0 = r")
            && mul_body.contains(" * r")
            && mul_body.contains(" (s)\n")
            && mul_body.contains("r1_r0 >>>= 15"),
        "issue #438: expected inline mul64 + shift in dsp_mul_clamp:\n{mul_body}"
    );
    assert!(
        !mul_body.contains("call __aun_mul64_shr_s"),
        "issue #438: expected zero out-of-line mul64 call:\n{mul_body}"
    );
    // 2. Clamp uses branchless `rX = smin(rX, rY)` / `rX = smax(rX, rY)` (#439).
    assert!(
        mul_body.contains("= smin(") && mul_body.contains("= smax("),
        "issue #438/#439: expected branchless `rX = smin/smax(...)` in dsp_mul_clamp:\n{mul_body}"
    );

    let rmw_body = out
        .asm_listing
        .split("__aun_fn_1_scaled_rmw_sum:\n")
        .nth(1)
        .expect("scaled_rmw_sum")
        .split(".size\t__aun_fn_1_scaled_rmw_sum")
        .next()
        .unwrap();
    // 3. Scaled halfword load `h[r...+r...<<1] (s)` and 32-bit RMW `[r...+0] += r...`.
    assert!(
        rmw_body.contains("h[") && rmw_body.contains("<<1] (s)"),
        "issue #438: expected scaled halfword load in scaled_rmw_sum:\n{rmw_body}"
    );
    assert!(
        rmw_body.contains("+0] += "),
        "issue #438: expected 32-bit memory RMW `+=` in scaled_rmw_sum:\n{rmw_body}"
    );

    let sroa_body = out
        .asm_listing
        .split("__aun_fn_2_sroa_unroll_mix:\n")
        .nth(1)
        .expect("sroa_unroll_mix")
        .split(".size\t__aun_fn_2_sroa_unroll_mix")
        .next()
        .unwrap();
    // 4. Small local array `[i32; 8]` loops are unrolled (`+= 8`) and use 32-bit pointers
    //    (zero 16-bit `.l (u)` pointer truncation).
    //    #523: the 8-trip loop may also be fully unrolled into straight-line code.
    assert!(
        sroa_body.contains("+= 8") || !sroa_body.contains("goto"),
        "issue #438: expected unrolled loop in sroa_unroll_mix:\n{sroa_body}"
    );
    assert!(
        !sroa_body.contains(".l (u)"),
        "issue #438: expected 32-bit pointers with no `.l (u)` truncation:\n{sroa_body}"
    );

    // 5. Verify exact execution on the pi32v2 VM.
    let mut vm = Pi32v2Vm::load(&out.asm_listing);
    let ctx = vm.alloc_host_buf(&vec![0u8; out.state_size_bytes as usize]);
    // 1.5 (49152) * 0.5 (16384) = 0.75 (24576)
    assert_eq!(vm.call("dsp_mul_clamp", &[ctx, 49152, 16384]) as i32, 24576);
    // 2.0 (65536) * 2.0 (65536) = 4.0 (131072) -> clamped to 1.0 (32768)
    assert_eq!(vm.call("dsp_mul_clamp", &[ctx, 65536, 65536]) as i32, 32768);
    // -2.0 (-65536) * 2.0 (65536) = -4.0 (-131072) -> clamped to -1.0 (-32768)
    assert_eq!(
        vm.call("dsp_mul_clamp", &[ctx, (-65536i32) as u32, 65536]) as i32,
        -32768
    );

    let mut tbl_bytes = Vec::new();
    for v in [10i16, -20, 30, -40, 50, -60, 70, -80] {
        tbl_bytes.extend_from_slice(&v.to_le_bytes());
    }
    let tbl_addr = vm.alloc_host_buf(&tbl_bytes);
    let acc_addr = vm.alloc_host_buf(&[0u8; 16]);
    assert_eq!(
        vm.call("scaled_rmw_sum", &[ctx, tbl_addr, acc_addr, 2]) as i32,
        30
    );
    assert_eq!(
        vm.call("scaled_rmw_sum", &[ctx, tbl_addr, acc_addr, 6]) as i32,
        70
    );
    assert_eq!(vm.read_u32(acc_addr + 8) as i32, 100);

    // sum_{i=0..8} (10 + i) = 80 + 28 = 108
    assert_eq!(vm.call("sroa_unroll_mix", &[ctx, 10]) as i32, 108);
}

#[test]
fn pi32v2_issue440_select_does_not_clobber_false_val_or_cond() {
    let src = r#"
pub fn delay_tap_read(buf: &[i16; 16], pos: u16, tap: u16, len: u16) -> i32 {
    let idx: u16 = if pos >= tap { pos -% tap } else { (pos +% len) -% tap };
    return buf[idx & 15] as i32;
}
"#;
    let out = compile(src, StateModel::Context, true);
    assert_assembles_with_jieli_clang(&out.asm_listing);

    let mut buf_bytes = Vec::new();
    for i in 0i16..16 {
        buf_bytes.extend_from_slice(&((i + 1) * 100).to_le_bytes());
    }
    let mut vm = Pi32v2Vm::load(&out.asm_listing);
    let ctx = vm.alloc_host_buf(&vec![0u8; out.state_size_bytes as usize]);
    let buf_addr = vm.alloc_host_buf(&buf_bytes);

    // True branch: pos=10 >= tap=3 -> idx = 7 -> buf[7] = 800
    assert_eq!(
        vm.call("delay_tap_read", &[ctx, buf_addr, 10, 3, 16]) as i32,
        800
    );
    // False branch (wrap-around): pos=2 < tap=5 -> idx = (2 + 16) - 5 = 13 -> buf[13] = 1400
    assert_eq!(
        vm.call("delay_tap_read", &[ctx, buf_addr, 2, 5, 16]) as i32,
        1400
    );
    // Boundary: pos=0 < tap=1 -> idx = (0 + 16) - 1 = 15 -> buf[15] = 1600
    assert_eq!(
        vm.call("delay_tap_read", &[ctx, buf_addr, 0, 1, 16]) as i32,
        1600
    );

    // #447: `delay_tap_read` fuses Cmp+Select into 0-branch predicated `if (...) {` (zero `.L_cmp_`/`.L_sel_fl`).
    let tap_body = out
        .asm_listing
        .split("__aun_fn_0_delay_tap_read:\n")
        .nth(1)
        .expect("delay_tap_read")
        .split(".size\t__aun_fn_0_delay_tap_read")
        .next()
        .unwrap();
    assert!(
        tap_body.contains(") {\n"),
        "issue #447: expected 0-branch predicated `if (...) {{` in delay_tap_read:\n{tap_body}"
    );
    assert!(
        !tap_body.contains(".L_cmp_") && !tap_body.contains(".L_sel_fl"),
        "issue #447: expected zero cmp/select branches in delay_tap_read:\n{tap_body}"
    );
}

#[test]
fn pi32v2_issues446_and_448_sat16_smin_smax_and_bb_liveness_hole_reuse() {
    let src = r#"
pub fn sat16_cast(x: i32) -> i16 {
    return x as| i16;
}

pub fn hadamard_after_branch(flag: u32, a: i32, b: i32, c: i32, d: i32) -> i32 {
    let mut r: i32 = 0;
    if flag != 0 {
        let t0: i32 = a + 1;
        let t1: i32 = b + 2;
        let t2: i32 = c + 3;
        let t3: i32 = d + 4;
        let t4: i32 = t0 + t1;
        let t5: i32 = t2 + t3;
        let t6: i32 = t4 ^ t5;
        let t7: i32 = t6 + a;
        r = t7 + b + c + d;
    } else {
        // Compute-dense block where `flag` and the `then`-only temps are dead.
        let s0: i32 = a + b;
        let s1: i32 = a - b;
        let s2: i32 = c + d;
        let s3: i32 = c - d;
        let h0: i32 = s0 + s2;
        let h1: i32 = s1 + s3;
        let h2: i32 = s0 - s2;
        let h3: i32 = s1 - s3;
        r = (h0 ^ h1) + (h2 ^ h3);
    }
    return r;
}
"#;
    let out = compile(src, StateModel::Context, true);
    assert_assembles_with_jieli_clang(&out.asm_listing);

    let sat_body = out
        .asm_listing
        .split("__aun_fn_0_sat16_cast:\n")
        .nth(1)
        .expect("sat16_cast")
        .split(".size\t__aun_fn_0_sat16_cast")
        .next()
        .unwrap();
    // #446: `x as| i16` lowers to `= smin(` + `= smax(` with zero branches and zero `[r15+` spills.
    assert!(
        sat_body.contains("= smin(") && sat_body.contains("= smax("),
        "issue #446: expected smin+smax for `x as| i16`:\n{sat_body}"
    );
    assert!(
        !sat_body.contains("goto "),
        "issue #446: expected zero branches in sat16_cast:\n{sat_body}"
    );

    let mut vm = Pi32v2Vm::load(&out.asm_listing);
    let ctx = vm.alloc_host_buf(&vec![0u8; out.state_size_bytes as usize]);
    assert_eq!(vm.call("sat16_cast", &[ctx, 50000]) as i16, 32767);
    assert_eq!(
        vm.call("sat16_cast", &[ctx, (-50000i32) as u32]) as i16,
        -32768
    );
    assert_eq!(vm.call("sat16_cast", &[ctx, 1234]) as i16, 1234);
    assert_eq!(
        vm.call("sat16_cast", &[ctx, (-1234i32) as u32]) as i16,
        -1234
    );

    // Verify exact VM results for hadamard_after_branch on both paths:
    // flag=0: (22 ^ 12) + (4 ^ 2) = 26 + 6 = 32
    // flag=1: ((11 + 5) ^ (10 + 6)) + 10 + 3 + 7 + 2 = 22
    assert_eq!(
        vm.call("hadamard_after_branch", &[ctx, 0, 10, 3, 7, 2]) as i32,
        32
    );
    assert_eq!(
        vm.call("hadamard_after_branch", &[ctx, 1, 10, 3, 7, 2]) as i32,
        22
    );
}

#[test]
fn pi32v2_issues449_to_453_const_offset_pow2_mul_and_nonadj_rmw() {
    let src = r#"
pub fn const_off_sum(arr: &[i32; 8]) -> i32 {
    return arr[4] + arr[5] + arr[6];
}

pub fn pow2_mul_signed(a: i32, c: i32) -> i32 {
    return (a * 2) + (c * 4);
}

pub fn bus_rmw_fixed(bus: &mut [i32; 4], idx: u32, filt: fixed<i32, 16>, gain: fixed<i32, 16>) {
    let slot: u32 = idx & 3;
    bus[slot] = bus[slot] + ((filt * gain) as i32);
}
"#;
    let out = compile(src, StateModel::Context, true);
    assert_assembles_with_jieli_clang(&out.asm_listing);

    let off_body = out
        .asm_listing
        .split("__aun_fn_0_const_off_sum:\n")
        .nth(1)
        .expect("const_off_sum")
        .split(".size\t__aun_fn_0_const_off_sum")
        .next()
        .unwrap();
    // #450: Constant offsets fold directly into `[rBase+16]`, `[rBase+20]`, `[rBase+24]`.
    assert!(
        off_body.contains("+16]") && off_body.contains("+20]") && off_body.contains("+24]"),
        "issue #450: expected folded [rBase+16/+20/+24] loads:\n{off_body}"
    );

    let mul_body = out
        .asm_listing
        .split("__aun_fn_1_pow2_mul_signed:\n")
        .nth(1)
        .expect("pow2_mul_signed")
        .split(".size\t__aun_fn_1_pow2_mul_signed")
        .next()
        .unwrap();
    // #452: Signed power-of-2 multiplies emit `<< 1` / `<< 2` with zero `* r`.
    assert!(
        mul_body.contains("<< 1") && mul_body.contains("<< 2") && !mul_body.contains(" * "),
        "issue #452: expected shifts instead of `*` in pow2_mul_signed:\n{mul_body}"
    );

    let rmw_body = out
        .asm_listing
        .split("__aun_fn_2_bus_rmw_fixed:\n")
        .nth(1)
        .expect("bus_rmw_fixed")
        .split(".size\t__aun_fn_2_bus_rmw_fixed")
        .next()
        .unwrap();
    // #453: Non-adjacent `LoadPtr ... Mul(fixed) -> Add -> StorePtr` fuses into `[r...+0] += r...`.
    assert!(
        rmw_body.contains("+0] += "),
        "issue #453: expected `[rAddr+0] += rDelta` RMW in bus_rmw_fixed:\n{rmw_body}"
    );

    let mut vm = Pi32v2Vm::load(&out.asm_listing);
    let ctx = vm.alloc_host_buf(&vec![0u8; out.state_size_bytes as usize]);

    let mut arr_bytes = Vec::new();
    for v in [1i32, 2, 3, 4, 10, 20, 30, 40] {
        arr_bytes.extend_from_slice(&v.to_le_bytes());
    }
    let arr_addr = vm.alloc_host_buf(&arr_bytes);
    assert_eq!(vm.call("const_off_sum", &[ctx, arr_addr]) as i32, 60);

    assert_eq!(
        vm.call("pow2_mul_signed", &[ctx, (-7i32) as u32, 5]) as i32,
        6
    );

    let bus_addr = vm.alloc_host_buf(&[0u8; 16]);
    // 10.0 (10<<16) * 0.5 (1<<15) = 5.0 (5<<16); + 6.0 * 0.5 = 3.0 (3<<16) -> total 8.0 (8<<16)
    vm.call("bus_rmw_fixed", &[ctx, bus_addr, 2, 10 << 16, 1 << 15]);
    vm.call("bus_rmw_fixed", &[ctx, bus_addr, 2, 6 << 16, 1 << 15]);
    assert_eq!(vm.read_u32(bus_addr + 8) as i32, 8 << 16);
}

#[test]
fn pi32v2_issues455_to_457_direct_regs_ext_elision_shared_le16_and_r2() {
    let src = r#"
pub fn direct_mul64(a: fixed<i32, 15>, b: fixed<i32, 15>) -> i32 {
    return (a * b).raw();
}

pub fn reuse_u16_no_ext(buf: &[u16; 4], idx: u32) -> u32 {
    let v: u16 = buf[idx & 3];
    let mut acc: u32 = v as u32;
    if v > 100 {
        acc = acc + (v as u32) + ((v >> 2) as u32);
    } else {
        acc = acc + ((v << 1) as u32);
    }
    return acc;
}

pub fn four_tap_le16(pcm: &[u8; 32], pos: u32) -> i32 {
    let b0: u32 = (pos & 7) << 1;
    let s0: i32 = (((pcm[b0] as u16) | ((pcm[b0 + 1] as u16) << 8)) as i16) as i32;
    let s1: i32 = (((pcm[b0 + 2] as u16) | ((pcm[b0 + 3] as u16) << 8)) as i16) as i32;
    let s2: i32 = (((pcm[b0 + 4] as u16) | ((pcm[b0 + 5] as u16) << 8)) as i16) as i32;
    let s3: i32 = (((pcm[b0 + 6] as u16) | ((pcm[b0 + 7] as u16) << 8)) as i16) as i32;
    return s0 + s1 * 2 + s2 * 4 + s3;
}
"#;
    let out = compile(src, StateModel::Context, true);
    assert_assembles_with_jieli_clang(&out.asm_listing);

    let mul_body = out
        .asm_listing
        .split("__aun_fn_0_direct_mul64:\n")
        .nth(1)
        .expect("direct_mul64")
        .split(".size\t__aun_fn_0_direct_mul64")
        .next()
        .unwrap();
    // #455: Direct GPR multiply without `r0 = r...` / `r1 = r...` scratch copies before mul64.
    assert!(
        mul_body.contains("r1_r0 = r")
            && !mul_body.contains("r1_r0 = r0 * r1")
            && mul_body.contains("r1_r0 >>>= 15"),
        "issue #455: expected direct-reg mul64 without r0/r1 scratch copies:\n{mul_body}"
    );

    let ext_body = out
        .asm_listing
        .split("__aun_fn_1_reuse_u16_no_ext:\n")
        .nth(1)
        .expect("reuse_u16_no_ext")
        .split(".size\t__aun_fn_1_reuse_u16_no_ext")
        .next()
        .unwrap();
    // #456: Loaded u16 is already zero-extended by `h[...] (u)`; no redundant `.l (u)` on uses.
    assert!(
        !ext_body.contains(".l (u)"),
        "issue #456: expected zero redundant `.l (u)` extensions in reuse_u16_no_ext:\n{ext_body}"
    );

    let tap_body = out
        .asm_listing
        .split("__aun_fn_2_four_tap_le16:\n")
        .nth(1)
        .expect("four_tap_le16")
        .split(".size\t__aun_fn_2_four_tap_le16")
        .next()
        .unwrap();
    // #457: 4-tap le16 loads share one `r14 = rBase + rIdx` and use `h[r14+0/+2/+4/+6] (s)`.
    assert!(
        tap_body.contains("h[r14+0] (s)")
            && tap_body.contains("h[r14+2] (s)")
            && tap_body.contains("h[r14+4] (s)")
            && tap_body.contains("h[r14+6] (s)"),
        "issue #457: expected shared `r14` base for h[r14+0/+2/+4/+6] (s):\n{tap_body}"
    );

    let mut vm = Pi32v2Vm::load(&out.asm_listing);
    let ctx = vm.alloc_host_buf(&vec![0u8; out.state_size_bytes as usize]);

    // 1.5 (0xC000) * 2.0 (0x10000) in Q16.15 = 3.0 (0x18000)
    assert_eq!(
        vm.call("direct_mul64", &[ctx, 0xC000, 0x10000]) as i32,
        0x18000
    );

    let mut u16_bytes = Vec::new();
    for v in [40u16, 200u16, 0x8004u16, 5u16] {
        u16_bytes.extend_from_slice(&v.to_le_bytes());
    }
    let u16_addr = vm.alloc_host_buf(&u16_bytes);
    // idx=0: v=40 (<=100) -> 40 + 80 = 120
    assert_eq!(vm.call("reuse_u16_no_ext", &[ctx, u16_addr, 0]), 120);
    // idx=1: v=200 (>100) -> 200 + 200 + 50 = 450
    assert_eq!(vm.call("reuse_u16_no_ext", &[ctx, u16_addr, 1]), 450);
    // idx=2: v=0x8004 (>100, high bit set!) -> 32772 + 32772 + 8193 = 73737
    assert_eq!(vm.call("reuse_u16_no_ext", &[ctx, u16_addr, 2]), 73737);

    let mut pcm_bytes = Vec::new();
    for v in [
        10i16, -20, 30, -40, 100, 200, -300, 400, 1, 2, 3, 4, 5, 6, 7, 8,
    ] {
        pcm_bytes.extend_from_slice(&v.to_le_bytes());
    }
    let pcm_addr = vm.alloc_host_buf(&pcm_bytes);
    // pos=2 -> b0=4 -> samples [30, -40, 100, 200] -> 30 + (-80) + 400 + 200 = 550
    assert_eq!(vm.call("four_tap_le16", &[ctx, pcm_addr, 2]) as i32, 550);
}

#[test]
fn pi32v2_issues461_to_466_clamp_bool_shared_idx_const_off_reg_abi_and_const_track() {
    let src = r#"
pub fn two_sided_clamp(x: i32) -> i32 {
    let hi: i32 = if x > 1073741823 { 1073741823 } else { x };
    let res: i32 = if x < -1073741824 { -1073741824 } else { hi };
    return res;
}

pub fn carry_bool(pos_lo: u32, step: u32) -> u32 {
    let lo1: u32 = pos_lo +% step;
    let c: bool = lo1 < pos_lo;
    return c as u32;
}

pub fn four_tap_i16_direct(pcm: &[i16; 16], pos: u32) -> i32 {
    let b0: u32 = pos & 7;
    let s0: i32 = pcm[b0] as i32;
    let s1: i32 = pcm[b0 + 1] as i32;
    let s2: i32 = pcm[b0 + 2] as i32;
    let s3: i32 = pcm[b0 + 3] as i32;
    return s0 + s1 * 2 + s2 * 4 + s3;
}

#[inline(never)]
fn helper_4args(a: u8, b: i32, c: u32, d: u8) -> i32 {
    return (a as i32) + b + (c as i32) + (d as i32);
}

pub fn call_4args_reg_abi(a: u8, b: i32, c: u32, d: u8) -> i32 {
    return helper_4args(a, b, c, d) + helper_4args(d, c as i32, b as u32, a);
}

pub fn clear_quad(buf: &mut [i32; 8]) {
    buf[0] = 0;
    buf[2] = 0;
    buf[5] = 0;
    buf[7] = 0;
}
"#;
    let out = compile(src, StateModel::Context, true);
    assert_assembles_with_jieli_clang(&out.asm_listing);

    // #461: Two-sided clamp lowers to `smin` + `smax` with zero `ifs (` branches.
    let clamp_body = out
        .asm_listing
        .split("__aun_fn_0_two_sided_clamp:\n")
        .nth(1)
        .expect("two_sided_clamp")
        .split(".size\t__aun_fn_0_two_sided_clamp")
        .next()
        .unwrap();
    assert!(
        clamp_body.contains("= smin(")
            && clamp_body.contains("= smax(")
            && !clamp_body.contains("ifs ("),
        "issue #461: expected smin+smax with zero ifs in two_sided_clamp:\n{clamp_body}"
    );

    // #462: Standalone bool compare uses 0-branch predicated `if (...) { ... }`, no `.L_cmp_t`.
    let bool_body = out
        .asm_listing
        .split("__aun_fn_1_carry_bool:\n")
        .nth(1)
        .expect("carry_bool")
        .split(".size\t__aun_fn_1_carry_bool")
        .next()
        .unwrap();
    assert!(
        bool_body.contains("{\n") && !bool_body.contains(".L_cmp_t"),
        "issue #462: expected 0-branch predicated bool in carry_bool:\n{bool_body}"
    );

    // #463: Direct 16-bit 4-tap loads share `r14` base (`h[r14+0/+2/+4/+6] (s)`).
    let tap_body = out
        .asm_listing
        .split("__aun_fn_2_four_tap_i16_direct:\n")
        .nth(1)
        .expect("four_tap_i16_direct")
        .split(".size\t__aun_fn_2_four_tap_i16_direct")
        .next()
        .unwrap();
    assert!(
        tap_body.contains("h[r14+0] (s)")
            && tap_body.contains("h[r14+2] (s)")
            && tap_body.contains("h[r14+4] (s)")
            && tap_body.contains("h[r14+6] (s)"),
        "issue #463: expected shared r14 base for direct i16 loads:\n{tap_body}"
    );

    // #465: Internal 4-arg call passes args in r0..r3 with zero `[r15+...]` marshaling.
    let helper_body = out
        .asm_listing
        .split("__aun_fn_3_helper_4args:\n")
        .nth(1)
        .expect("helper_4args")
        .split(".size\t__aun_fn_3_helper_4args")
        .next()
        .unwrap();
    assert!(
        !helper_body.contains("[r15+"),
        "issue #465: expected zero [r15+] param loads in helper_4args:\n{helper_body}"
    );

    // #464 + #466: Constant offsets `[r...+0/+4/+8/+12]` and `r0 = 0` emitted only once.
    let clear_body = out
        .asm_listing
        .split("__aun_fn_5_clear_quad:\n")
        .nth(1)
        .expect("clear_quad")
        .split(".size\t__aun_fn_5_clear_quad")
        .next()
        .unwrap();
    assert_eq!(
        clear_body.matches("= 0\n").count(),
        1,
        "issue #466: expected single `= 0` load in clear_quad:\n{clear_body}"
    );
    assert!(
        clear_body.contains("+8]") && clear_body.contains("+20]") && clear_body.contains("+28]"),
        "issue #464: expected folded +8/+20/+28 stores in clear_quad:\n{clear_body}"
    );

    // VM functional verification for all functions.
    let mut vm = Pi32v2Vm::load(&out.asm_listing);
    let ctx = vm.alloc_host_buf(&vec![0u8; out.state_size_bytes as usize]);

    assert_eq!(vm.call("two_sided_clamp", &[ctx, 500]) as i32, 500);
    assert_eq!(
        vm.call("two_sided_clamp", &[ctx, 0x7FFF_0000]) as i32,
        1073741823
    );
    assert_eq!(
        vm.call("two_sided_clamp", &[ctx, (-2000000000i32) as u32]) as i32,
        -1073741824
    );

    assert_eq!(vm.call("carry_bool", &[ctx, 0xFFFF_FFF0, 0x20]), 1);
    assert_eq!(vm.call("carry_bool", &[ctx, 0x0000_0010, 0x20]), 0);

    let mut pcm_bytes = Vec::new();
    for v in [
        10i16, -20, 30, -40, 100, 200, -300, 400, 1, 2, 3, 4, 5, 6, 7, 8,
    ] {
        pcm_bytes.extend_from_slice(&v.to_le_bytes());
    }
    let pcm_addr = vm.alloc_host_buf(&pcm_bytes);
    assert_eq!(
        vm.call("four_tap_i16_direct", &[ctx, pcm_addr, 2]) as i32,
        550
    );

    assert_eq!(
        vm.call("call_4args_reg_abi", &[ctx, 10, 20, 30, 40]) as i32,
        200
    );

    let buf_addr = vm.alloc_host_buf(&[0xFFu8; 32]);
    vm.call("clear_quad", &[ctx, buf_addr]);
    for k in [0u32, 2, 5, 7] {
        assert_eq!(vm.read_u32(buf_addr + k * 4), 0);
    }
    assert_eq!(vm.read_u32(buf_addr + 4), 0xFFFF_FFFF);
}

#[test]
fn pi32v2_issues467_and_468_slot_alias_no_spill_and_shared_read_le16() {
    let src = r#"
target fm1 : pi32v2(r3) {
    space XipFlash : code @ 0x0200_0000..0x0240_0000;
}

#[inline(always)]
fn read_i16_le(buf: &[u8; 32], p: u32) -> i32 {
    let lo: u16 = buf[p] as u16;
    let hi: u16 = buf[p + 1] as u16;
    return ((lo | (hi << 8)) as i16) as i32;
}

pub fn osc_4tap_shared_le16(pcm: &[u8; 32], pos0: u32, n: u32) -> i32 {
    let mut pos: u32 = pos0;
    let mut acc: i32 = 0;
    let mut i: u32 = 0;
    while i < n {
        let b0: u32 = (pos & 7) << 1;
        let s0: i32 = read_i16_le(pcm, b0);
        let s1: i32 = read_i16_le(pcm, b0 + 2);
        let s2: i32 = read_i16_le(pcm, b0 + 4);
        let s3: i32 = read_i16_le(pcm, b0 + 6);
        acc = acc + s0 + s1 + s2 + s3;
        pos = pos + 1;
        i = i + 1;
    }
    return acc;
}

pub fn svf_no_slot_spill(x: i32, a1: i32, a2: i32, n: u32) -> i32 {
    let mut ic1eq: i32 = 10;
    let mut ic2eq: i32 = 20;
    let mut i: u32 = 0;
    while i < n {
        let v3: i32 = x - ic2eq;
        let mut t1: i32 = 0;
        unsafe {
            asm!(
                "r0 = r1 + r2",
                in("r1") ic1eq,
                in("r2") a1,
                out("r0") t1,
                clobbers(r0, r1, r2, r3),
            );
        }
        let v1: i32 = t1 + v3 + a2;
        ic1eq = v1 + ic1eq;
        ic2eq = ic2eq + ic1eq;
        i = i + 1;
    }
    return ic1eq + ic2eq;
}
"#;
    let out = compile(src, StateModel::Context, true);
    assert_assembles_with_jieli_clang(&out.asm_listing);

    // #467: 4-tap `read_i16_le(pcm, b0 + 0/2/4/6)` shares `r14 = rBase + rIdx` -> `h[r14+0/+2/+4/+6] (s)`.
    let osc_body = out
        .asm_listing
        .split("__aun_fn_1_osc_4tap_shared_le16:\n")
        .nth(1)
        .expect("osc_4tap_shared_le16")
        .split(".size\t__aun_fn_1_osc_4tap_shared_le16")
        .next()
        .unwrap();
    assert!(
        osc_body.contains("h[r14+0] (s)")
            && osc_body.contains("h[r14+2] (s)")
            && osc_body.contains("h[r14+4] (s)")
            && osc_body.contains("h[r14+6] (s)"),
        "issue #467: expected shared r14 base for read_i16_le(b0+0/2/4/6):\n{osc_body}"
    );

    // #468: `ic1eq`/`ic2eq` live in callee-saved regs with zero `[r15+...]` spills in loop body.
    let svf_body = out
        .asm_listing
        .split("__aun_fn_2_svf_no_slot_spill:\n")
        .nth(1)
        .expect("svf_no_slot_spill")
        .split(".size\t__aun_fn_2_svf_no_slot_spill")
        .next()
        .unwrap();
    assert!(
        !svf_body.contains("[r15+"),
        "issue #468: expected zero [r15+] spills for callee-saved locals in svf_no_slot_spill:\n{svf_body}"
    );

    let mut vm = Pi32v2Vm::load(&out.asm_listing);
    let ctx = vm.alloc_host_buf(&vec![0u8; out.state_size_bytes as usize]);

    let mut pcm_bytes = Vec::new();
    for v in [
        10i16, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 1, 2, 3, 4,
    ] {
        pcm_bytes.extend_from_slice(&v.to_le_bytes());
    }
    let pcm_addr = vm.alloc_host_buf(&pcm_bytes);
    // pos=0: 10+20+30+40=100; pos=1: 20+30+40+50=140 -> 240
    assert_eq!(
        vm.call("osc_4tap_shared_le16", &[ctx, pcm_addr, 0, 2]) as i32,
        240
    );

    // n=1: v3=100-20=80, t1=10+5=15, v1=15+80+3=98, ic1eq=108, ic2eq=128 -> 236
    assert_eq!(
        vm.call("svf_no_slot_spill", &[ctx, 100, 5, 3, 1]) as i32,
        236
    );
}

#[test]
fn pi32v2_issue470_array_zero_init_unrolled_word_stores_no_nested_loop() {
    let src = r#"
pub fn reverb_zero_init(x: i32, idx: u32) -> i32 {
    let mut o: [i32; 8] = [0; 8];
    o[idx & 7] = x;
    return o[0] + o[3] + o[7];
}
"#;
    let out = compile(src, StateModel::Context, true);
    assert_assembles_with_jieli_clang(&out.asm_listing);

    let body = out
        .asm_listing
        .split("__aun_fn_0_reverb_zero_init:\n")
        .nth(1)
        .expect("reverb_zero_init")
        .split(".size\t__aun_fn_0_reverb_zero_init")
        .next()
        .unwrap();
    // #470: `[0i32; 8]` must emit 0-branch unrolled word stores, not `.L_memfill_o` / `.L_memfill_i`.
    assert!(
        !body.contains("memfill_o") && !body.contains("memfill_i"),
        "issue #470: expected zero nested byte-copy loop for [0i32; 8]:\n{body}"
    );

    let mut vm = Pi32v2Vm::load(&out.asm_listing);
    let ctx = vm.alloc_host_buf(&vec![0u8; out.state_size_bytes as usize]);
    assert_eq!(vm.call("reverb_zero_init", &[ctx, 42, 3]) as i32, 42);
    assert_eq!(vm.call("reverb_zero_init", &[ctx, 99, 1]) as i32, 0);
}

#[test]
fn pi32v2_issue471_indexed_store_does_not_clobber_r2_base_ptr() {
    let src = r#"
static mut MIRROR: [u8; 16] = [0; 16];

pub fn update_voice_mirror_like(ch: u8, val: u8) -> u8 {
    let idx: u8 = ch & 15;
    MIRROR[idx] = val;
    return MIRROR[idx];
}
"#;
    let out = compile(src, StateModel::Context, true);
    assert_assembles_with_jieli_clang(&out.asm_listing);

    let body = out
        .asm_listing
        .split("__aun_fn_0_update_voice_mirror_like:\n")
        .nth(1)
        .expect("update_voice_mirror_like")
        .split(".size\t__aun_fn_0_update_voice_mirror_like")
        .next()
        .unwrap();
    // #471: Must NEVER emit `b[r2+r2] = ...` (base pointer in r2 clobbered by index load into r2).
    assert!(
        !body.contains("b[r2+r2]") && !body.contains("h[r2+r2") && !body.contains("[r2+r2"),
        "issue #471: indexed store clobbered base ptr in r2:\n{body}"
    );

    let mut vm = Pi32v2Vm::load(&out.asm_listing);
    let ctx = vm.alloc_host_buf(&vec![0u8; out.state_size_bytes as usize]);
    assert_eq!(vm.call("update_voice_mirror_like", &[ctx, 5, 0xAB]), 0xAB);
    assert_eq!(vm.call("update_voice_mirror_like", &[ctx, 13, 0x5C]), 0x5C);
}

#[test]
fn pi32v2_issues474_to_476_pcm8_sext_nonadj_scaled_u16_and_r14_temps() {
    let src = r#"
pub fn fetch_pcm8_signed(pcm: &[u8; 16], pos: u32) -> i32 {
    let s: i8 = pcm[pos & 15] as i8;
    return (s as i32) << 8;
}

pub fn consecutive_scaled_u16(
    d0: &[u16; 16],
    d1: &[u16; 16],
    d2: &[u16; 16],
    pos: u32,
) -> u32 {
    let idx: u32 = pos & 15;
    let a: u32 = d0[idx] as u32;
    let b: u32 = d1[idx] as u32;
    let c: u32 = d2[idx] as u32;
    return a + b + c;
}

pub fn catmull_temps_high_pressure(
    a: i32,
    b: i32,
    c: i32,
    d: i32,
    t0: i32,
    t1: i32,
    t2: i32,
    t3: i32,
) -> i32 {
    let c1: i32 = c - a;
    let c2: i32 = (a << 1) - (b * 5) + (c << 2) - d;
    return (c1 + t0 + t1) + (c2 + t2 + t3);
}
"#;
    let out = compile(src, StateModel::Context, true);
    assert_assembles_with_jieli_clang(&out.asm_listing);

    // #474: `pcm[pos & 15] as i8` fuses directly to `b[...] (s)` without `.b0 (s)` or `[r15]` chain.
    let pcm_body = out
        .asm_listing
        .split("__aun_fn_0_fetch_pcm8_signed:\n")
        .nth(1)
        .expect("fetch_pcm8_signed")
        .split(".size\t__aun_fn_0_fetch_pcm8_signed")
        .next()
        .unwrap();
    assert!(
        pcm_body.contains("(s)") && !pcm_body.contains(".b0 (s)"),
        "issue #474: expected direct b[...] (s) load without .b0 (s):\n{pcm_body}"
    );

    // #475: Consecutive `u16` loads emit `h[r...+r...<<1] (u)` without repeating `r1 = idx << 1`.
    let tap_body = out
        .asm_listing
        .split("__aun_fn_1_consecutive_scaled_u16:\n")
        .nth(1)
        .expect("consecutive_scaled_u16")
        .split(".size\t__aun_fn_1_consecutive_scaled_u16")
        .next()
        .unwrap();
    assert_eq!(
        tap_body.matches("<<1] (u)").count(),
        3,
        "issue #475: expected 3 fused h[base+idx<<1] (u) loads:\n{tap_body}"
    );

    let mut vm = Pi32v2Vm::load(&out.asm_listing);
    let ctx = vm.alloc_host_buf(&vec![0u8; out.state_size_bytes as usize]);

    let pcm_bytes: Vec<u8> = (0..16u8).map(|i| if i == 3 { 0xFE } else { i }).collect();
    let pcm_addr = vm.alloc_host_buf(&pcm_bytes);
    // 0xFE as i8 = -2, << 8 = -512
    assert_eq!(
        vm.call("fetch_pcm8_signed", &[ctx, pcm_addr, 3]) as i32,
        -512
    );
    assert_eq!(
        vm.call("fetch_pcm8_signed", &[ctx, pcm_addr, 5]) as i32,
        5 << 8
    );

    let mut d0 = Vec::new();
    let mut d1 = Vec::new();
    let mut d2 = Vec::new();
    for i in 0..16u16 {
        d0.extend_from_slice(&(100 + i).to_le_bytes());
        d1.extend_from_slice(&(200 + i).to_le_bytes());
        d2.extend_from_slice(&(300 + i).to_le_bytes());
    }
    let a0 = vm.alloc_host_buf(&d0);
    let a1 = vm.alloc_host_buf(&d1);
    let a2 = vm.alloc_host_buf(&d2);
    // idx = 4 -> 104 + 204 + 304 = 612
    assert_eq!(
        vm.call("consecutive_scaled_u16", &[ctx, a0, a1, a2, 4]),
        612
    );
}

#[test]
fn pi32v2_e2e_issue477_intra_block_r14_prologue() {
    // Regression for #477: high intra-block pressure spills into caller-saved `r14`,
    // which must not be included in `intra_max_callee` (r4..=r13 only).
    let src = r#"
pub fn high_pressure_intra(x: i32, y: i32) -> i32 {
    let t0: i32 = x + 1;
    let t1: i32 = y + 2;
    let t2: i32 = t0 + t1;
    let t3: i32 = t0 - t1;
    let t4: i32 = t2 ^ 3;
    let t5: i32 = t3 ^ 5;
    let t6: i32 = t4 + 7;
    let t7: i32 = t5 + 11;
    let t8: i32 = t6 ^ t0;
    let t9: i32 = t7 ^ t1;
    let t10: i32 = t8 + t2;
    let t11: i32 = t9 + t3;
    let t12: i32 = t10 ^ t4;
    let t13: i32 = t11 ^ t5;
    let t14: i32 = t12 + t6;
    let t15: i32 = t13 + t7;
    return t0 + t1 + t2 + t3 + t4 + t5 + t6 + t7 + t8 + t9 + t10 + t11 + t12 + t13 + t14 + t15;
}
"#;
    let out = compile(src, StateModel::Context, true);
    assert_assembles_with_jieli_clang(&out.asm_listing);
    assert!(
        !out.asm_listing.contains("r14-r4"),
        "issue #477: r14 must not appear in prologue/epilogue callee-save range:\n{}",
        out.asm_listing
    );

    let mut vm = Pi32v2Vm::load(&out.asm_listing);
    let ctx = vm.alloc_host_buf(&vec![0u8; out.state_size_bytes as usize]);
    let expected = |x: i32, y: i32| -> i32 {
        let t0 = x.wrapping_add(1);
        let t1 = y.wrapping_add(2);
        let t2 = t0.wrapping_add(t1);
        let t3 = t0.wrapping_sub(t1);
        let t4 = t2 ^ 3;
        let t5 = t3 ^ 5;
        let t6 = t4.wrapping_add(7);
        let t7 = t5.wrapping_add(11);
        let t8 = t6 ^ t0;
        let t9 = t7 ^ t1;
        let t10 = t8.wrapping_add(t2);
        let t11 = t9.wrapping_add(t3);
        let t12 = t10 ^ t4;
        let t13 = t11 ^ t5;
        let t14 = t12.wrapping_add(t6);
        let t15 = t13.wrapping_add(t7);
        [
            t0, t1, t2, t3, t4, t5, t6, t7, t8, t9, t10, t11, t12, t13, t14, t15,
        ]
        .into_iter()
        .fold(0i32, i32::wrapping_add)
    };
    assert_eq!(
        vm.call("high_pressure_intra", &[ctx, 10, 3]) as i32,
        expected(10, 3)
    );
    assert_eq!(
        vm.call("high_pressure_intra", &[ctx, (-7i32) as u32, 25]) as i32,
        expected(-7, 25)
    );
}

#[test]
fn pi32v2_issues478_to_481_shared_le16_wrap_and_post_inc_loop() {
    let src = r#"
pub fn fill_and_scale(out: &mut [i16; 16], n: u32, bias: i16) -> i32 {
    let mut acc: i32 = 0;
    let mut i: u32 = 0;
    #[unroll(0%)]
    while i < n {
        let v: i16 = (out[i] as i16) + bias;
        out[i] = v;
        acc = acc + (v as i32);
        i = i + 1;
    }
    return acc;
}

pub fn ring_wrap(pos: u16, len: u16) -> u16 {
    let next: u16 = pos + 1;
    if next >= len {
        return 0;
    }
    return next;
}
"#;
    let out = compile(src, StateModel::Context, true);
    assert_assembles_with_jieli_clang(&out.asm_listing);

    let fill_body = out
        .asm_listing
        .split("__aun_fn_0_fill_and_scale:\n")
        .nth(1)
        .expect("fill_and_scale")
        .split(".size\t__aun_fn_0_fill_and_scale")
        .next()
        .unwrap();
    assert!(
        fill_body.contains("++=2]"),
        "issue #481: expected post-increment h[r++=2] in fill_and_scale:\n{fill_body}"
    );
    assert!(
        fill_body.contains("if (") && fill_body.contains("goto .L_f0_bb"),
        "issue #481: expected rotated bottom-tested loop in fill_and_scale:\n{fill_body}"
    );

    let mut vm = Pi32v2Vm::load(&out.asm_listing);
    let ctx = vm.alloc_host_buf(&vec![0u8; out.state_size_bytes as usize]);
    let mut init_bytes = Vec::new();
    for i in 0..16i16 {
        init_bytes.extend_from_slice(&i.to_le_bytes());
    }
    let buf = vm.alloc_host_buf(&init_bytes);
    // sum_{i=0..8} (i + 10) = 10+11+...+17 = 108
    assert_eq!(vm.call("fill_and_scale", &[ctx, buf, 8, 10]) as i32, 108);
    assert_eq!(vm.call("fill_and_scale", &[ctx, buf, 0, 10]) as i32, 0);
    assert_eq!(vm.call("ring_wrap", &[ctx, 0, 10]), 1);
    assert_eq!(vm.call("ring_wrap", &[ctx, 9, 10]), 0);
    assert_eq!(vm.call("ring_wrap", &[ctx, 10, 10]), 0);
}

#[test]
fn pi32v2_issue486_hoist_loop_clamp_consts() {
    let src = r#"
pub fn clamp_loop(buf: &mut [i32; 16], n: u32) -> i32 {
    let mut acc: i32 = 0;
    let mut i: u32 = 0;
    while i < n {
        let mut x: i32 = buf[i];
        if x > 1073741823 { x = 1073741823; }
        if x < -1073741824 { x = -1073741824; }
        let mut y: i32 = x + 100;
        if y > 1073741823 { y = 1073741823; }
        if y < -1073741824 { y = -1073741824; }
        buf[i] = y;
        acc = acc + y;
        i = i + 1;
    }
    return acc;
}
"#;
    let out = compile(src, StateModel::Context, true);
    assert_assembles_with_jieli_clang(&out.asm_listing);
    assert_eq!(
        out.asm_listing.matches("1073741823").count(),
        1,
        "issue #486: expected 1073741823 hoisted out of loop (1 occurrence total):\n{}",
        out.asm_listing
    );

    let mut vm = Pi32v2Vm::load(&out.asm_listing);
    let ctx = vm.alloc_host_buf(&vec![0u8; out.state_size_bytes as usize]);
    let mut data = Vec::new();
    for v in [1073741820i32, -1073741824i32, 50, -50] {
        data.extend_from_slice(&v.to_le_bytes());
    }
    let buf = vm.alloc_host_buf(&data);
    // 1073741823 + (-1073741724) + 150 + 50 = 299
    assert_eq!(vm.call("clamp_loop", &[ctx, buf, 4]) as i32, 299);
}

#[test]
fn pi32v2_issues488_to_490_rmw_off_shift_imm_and_parallel_pack() {
    let src = r#"
pub fn mix_and_shift(buf: &mut [i32; 64], n: u32, x: u32) -> u32 {
    let mut i: u32 = 0;
    let mut acc: u32 = 0;
    while i < n {
        buf[32] = buf[32] + 3;
        acc = acc + (x >> 31) + ((x + i) >> 31);
        i = i + 1;
    }
    return acc;
}

pub fn rmw_at_offset_32(buf: &mut [i32; 64], delta: i32) {
    buf[31] = buf[31] + delta;
    buf[32] = buf[32] + delta;
}

pub fn sum_u32_words(buf: &const [u32; 16], n: u32) -> u32 {
    let mut acc: u32 = 0;
    let mut extra: u32 = 1;
    let mut i: u32 = 0;
    while i < n {
        let v: u32 = buf[i];
        extra = extra + 2;
        acc = acc + v + extra;
        i = i + 1;
    }
    return acc;
}
"#;
    let out = compile(src, StateModel::Context, true);
    assert_assembles_with_jieli_clang(&out.asm_listing);
    assert!(
        out.asm_listing.contains("+124] +=") && !out.asm_listing.contains("+128] +="),
        "issue #498: expected [rBase+124] += rDelta (max 124) and no +128] +=:\n{}",
        out.asm_listing
    );
    assert!(
        !out.asm_listing.contains("& 0x1F"),
        "issue #489: expected immediate shift >> 31 instead of & 0x1F:\n{}",
        out.asm_listing
    );
    assert!(
        out.asm_listing.contains(" # "),
        "issue #490: expected dual-issue # packing:\n{}",
        out.asm_listing
    );

    let mut vm = Pi32v2Vm::load(&out.asm_listing);
    let ctx = vm.alloc_host_buf(&vec![0u8; out.state_size_bytes as usize]);
    let buf = vm.alloc_host_buf(&vec![0u8; 64 * 4]);
    assert_eq!(vm.call("mix_and_shift", &[ctx, buf, 4, 0x8000_0000]), 8);
    vm.call("rmw_at_offset_32", &[ctx, buf, 5]);
}

#[test]
fn pi32v2_issues496_and_497_per_loop_spill_and_djnz() {
    let src = r#"
pub fn branch_loops(
    mode: u32,
    dst: &mut [i32; 32],
    src_a: &const [i32; 32],
    src_b: &const [i32; 32],
    n: u32,
    g0: i32,
    g1: i32,
    g2: i32,
    g3: i32,
    g4: i32,
    g5: i32,
) -> i32 {
    let mut acc: i32 = 0;
    if mode == 0 {
        let mut i: u32 = 0;
        while i < n {
            let v: i32 = src_a[i] + g0 + g1 + g2;
            dst[i] = v;
            acc = acc + v;
            i = i + 1;
        }
    } else {
        let mut i: u32 = 0;
        while i < n {
            let v: i32 = src_b[i] + g3 + g4 + g5;
            dst[i] = v;
            acc = acc + v;
            i = i + 1;
        }
    }
    return acc;
}
"#;
    let out = compile(src, StateModel::Context, true);
    assert_assembles_with_jieli_clang(&out.asm_listing);
    assert!(
        out.asm_listing.contains("if (--r"),
        "issue #496: expected 1-insn DJNZ loop latch `if (--rN != 0)`:\n{}",
        out.asm_listing
    );

    let mut vm = Pi32v2Vm::load(&out.asm_listing);
    let ctx = vm.alloc_host_buf(&vec![0u8; out.state_size_bytes as usize]);
    let dst = vm.alloc_host_buf(&[0u8; 32 * 4]);
    let mut a_bytes = Vec::new();
    let mut b_bytes = Vec::new();
    for i in 0..32i32 {
        a_bytes.extend_from_slice(&i.to_le_bytes());
        b_bytes.extend_from_slice(&(i * 2).to_le_bytes());
    }
    let sa = vm.alloc_host_buf(&a_bytes);
    let sb = vm.alloc_host_buf(&b_bytes);
    // mode=0, n=4: sum_{i=0..4} (i + 1 + 2 + 3) = (0+1+2+3) + 4*6 = 30
    assert_eq!(
        vm.call(
            "branch_loops",
            &[ctx, 0, dst, sa, sb, 4, 1, 2, 3, 10, 20, 30]
        ) as i32,
        30
    );
    // mode=1, n=4: sum_{i=0..4} (2i + 10 + 20 + 30) = 12 + 4*60 = 252
    assert_eq!(
        vm.call(
            "branch_loops",
            &[ctx, 1, dst, sa, sb, 4, 1, 2, 3, 10, 20, 30]
        ) as i32,
        252
    );
}

#[test]
fn issue500_loop_clamp_bounds_hoisted_and_fused_cmp_needs_no_register() {
    let src = r#"
pub fn clamp_loop(src: &[i32; 16], dst: &mut [i32; 16], n: u32, k: i32) -> i32 {
    let mut acc: i32 = 0;
    let mut i: u32 = 0;
    while i < n {
        let a: i32 = src[i] *% k;
        let b: i32 = a -% acc;
        let ca: i32 = if a > 1073741823 { 1073741823 } else { a };
        let ca2: i32 = if a < -1073741824 { -1073741824 } else { ca };
        let cb: i32 = if b > 1073741823 { 1073741823 } else { b };
        let cb2: i32 = if b < -1073741824 { -1073741824 } else { cb };
        dst[i] = ca2;
        acc = (acc >> 1) +% (cb2 >> 1);
        i = i + 1;
    }
    return acc;
}
"#;
    let out = compile(src, StateModel::Context, true);
    assert_assembles_with_jieli_clang(&out.asm_listing);
    let loads = out.asm_listing.matches("= 1073741823").count();
    assert!(
        loads <= 1,
        "issue #500: expected the 1073741823 clamp bound hoisted out of the loop ({loads} loads):\n{}",
        out.asm_listing
    );

    let mut vm = Pi32v2Vm::load(&out.asm_listing);
    let ctx = vm.alloc_host_buf(&vec![0u8; out.state_size_bytes as usize]);
    let vals: [i32; 4] = [3, -5, 1 << 29, -(1 << 29)];
    let mut bytes = Vec::new();
    for v in vals.iter().cycle().take(16) {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    let s = vm.alloc_host_buf(&bytes);
    let d = vm.alloc_host_buf(&[0u8; 16 * 4]);
    let model = |n: usize, k: i32| -> i32 {
        let mut acc: i32 = 0;
        for &x in vals.iter().cycle().take(n) {
            let a = x.wrapping_mul(k);
            let b = a.wrapping_sub(acc);
            let cb = b.clamp(-1073741824, 1073741823);
            acc = (acc >> 1).wrapping_add(cb >> 1);
        }
        acc
    };
    for &(n, k) in &[(4u32, 1i32), (8, 4), (16, -3)] {
        assert_eq!(
            vm.call("clamp_loop", &[ctx, s, d, n, k as u32]) as i32,
            model(n as usize, k),
            "n={n} k={k}"
        );
    }
}

#[test]
fn issue501_unrolled_mix_loop_keeps_invariants_in_freed_registers() {
    // A 2x-unrolled 4-bus mix: the fused `[rA+off] += rD` sums and folded `[rB+4]` addresses
    // need no register, so the gains move out of the loop instead of reloading from `[r15]`.
    let src = r#"
pub fn mix(src: &[i16; 32], a: &mut [i32; 32], b: &mut [i32; 32], c: &mut [i32; 32], d: &mut [i32; 32], n: u32, g0: i32, g1: i32, g2: i32, g3: i32) -> i32 {
    let mut i: u32 = 0;
    while i < n {
        let x0: i32 = src[i] as i32;
        a[i] = a[i] +% ((x0 *% g0) >> 16);
        b[i] = b[i] +% ((x0 *% g1) >> 16);
        c[i] = c[i] +% ((x0 *% g2) >> 16);
        d[i] = d[i] +% ((x0 *% g3) >> 16);
        let x1: i32 = src[i + 1] as i32;
        a[i + 1] = a[i + 1] +% ((x1 *% g0) >> 16);
        b[i + 1] = b[i + 1] +% ((x1 *% g1) >> 16);
        c[i + 1] = c[i + 1] +% ((x1 *% g2) >> 16);
        d[i + 1] = d[i + 1] +% ((x1 *% g3) >> 16);
        i = i + 2;
    }
    return a[0] +% b[1] +% c[2] +% d[3];
}
"#;
    let out = compile(src, StateModel::Context, true);
    assert_assembles_with_jieli_clang(&out.asm_listing);
    // The spilled bound reload in the header is duplicated so the loop is bottom-tested.
    let body = out
        .asm_listing
        .split("__aun_fn_0_mix:")
        .nth(1)
        .expect("mix body");
    assert!(
        !body.contains("goto .L_f0_bb1\n") && body.contains(") goto .L_f0_bb2"),
        "issue #501: expected a rotated bottom-tested loop:\n{body}"
    );

    let mut vm = Pi32v2Vm::load(&out.asm_listing);
    let ctx = vm.alloc_host_buf(&vec![0u8; out.state_size_bytes as usize]);
    let xs: Vec<i16> = (0..32).map(|k| (k * 1234 - 20000) as i16).collect();
    let bytes: Vec<u8> = xs.iter().flat_map(|v| v.to_le_bytes()).collect();
    let s = vm.alloc_host_buf(&bytes);
    let gains = [65536i32, 32768, -40000, 12345];
    for &n in &[0u32, 2, 8, 32] {
        let bufs: Vec<u32> = (0..4)
            .map(|k| {
                let init: Vec<u8> = (0..32i32).flat_map(|j| (j * 7 + k).to_le_bytes()).collect();
                vm.alloc_host_buf(&init)
            })
            .collect();
        let mut model = [[0i32; 32]; 4];
        for (k, m) in model.iter_mut().enumerate() {
            for (j, v) in m.iter_mut().enumerate() {
                *v = j as i32 * 7 + k as i32;
                if (j as u32) < n {
                    *v = v.wrapping_add((i32::from(xs[j])).wrapping_mul(gains[k]) >> 16);
                }
            }
        }
        let want = model[0][0]
            .wrapping_add(model[1][1])
            .wrapping_add(model[2][2])
            .wrapping_add(model[3][3]);
        let got = vm.call(
            "mix",
            &[
                ctx,
                s,
                bufs[0],
                bufs[1],
                bufs[2],
                bufs[3],
                n,
                gains[0] as u32,
                gains[1] as u32,
                gains[2] as u32,
                gains[3] as u32,
            ],
        ) as i32;
        assert_eq!(got, want, "n={n}");
        for (k, &buf) in bufs.iter().enumerate() {
            for (j, &want) in model[k].iter().enumerate() {
                let v = vm.read_u32(buf + j as u32 * 4) as i32;
                assert_eq!(v, want, "n={n} bus={k} j={j}");
            }
        }
    }
}

#[test]
fn issue510_loop_clamp_constant_lives_in_r14() {
    // Two values clamped to the same lower bound each sample. The planner's r4..r13 run out,
    // so the bound is reloaded per sample unless the loop keeps it in the untouched r14.
    let src = r#"
pub fn svf(src: &[i32; 16], dst: &mut [i16; 16], n: u32, k: i32, q: i32, g: i32) -> i32 {
    let mut lp: i32 = 0;
    let mut bp: i32 = 0;
    let mut np: i32 = 0;
    let mut i: u32 = 0;
    while i < n {
        let x: i32 = src[i];
        let hp: i32 = x -% lp -% ((bp >> 2) *% q);
        let b1: i32 = bp +% (hp >> 2) *% k;
        let l1: i32 = lp +% (b1 >> 2) *% k;
        let b2: i32 = if b1 > 1073741823 { 1073741823 } else { b1 };
        let b3: i32 = if b2 < -1073741824 { -1073741824 } else { b2 };
        let l2: i32 = if l1 > 1073741823 { 1073741823 } else { l1 };
        let l3: i32 = if l2 < -1073741824 { -1073741824 } else { l2 };
        np = np +% ((hp +% l3) >> 4) *% g;
        let y0: i32 = (l3 +% np) >> 12;
        let y1: i32 = if y0 > 32767 { 32767 } else { y0 };
        let y2: i32 = if y1 < -32768 { -32768 } else { y1 };
        bp = b3;
        lp = l3;
        dst[i] = y2 as i16;
        i = i + 1;
    }
    return lp +% bp +% np;
}
"#;
    let out = compile(src, StateModel::Context, true);
    assert_assembles_with_jieli_clang(&out.asm_listing);
    assert!(
        out.asm_listing.contains("r14 = 3221225472"),
        "issue #510: expected -1073741824 preloaded into r14:\n{}",
        out.asm_listing
    );

    let mut vm = Pi32v2Vm::load(&out.asm_listing);
    let ctx = vm.alloc_host_buf(&vec![0u8; out.state_size_bytes as usize]);
    let xs: Vec<i32> = (0..16)
        .map(|j: i32| (j * 0x0765_4321).wrapping_sub(0x3000_0000))
        .collect();
    let bytes: Vec<u8> = xs.iter().flat_map(|v| v.to_le_bytes()).collect();
    let s = vm.alloc_host_buf(&bytes);
    let d = vm.alloc_host_buf(&[0u8; 16 * 2]);
    let model = |n: usize, k: i32, q: i32, g: i32| -> (i32, Vec<i16>) {
        let (mut lp, mut bp, mut np) = (0i32, 0i32, 0i32);
        let mut outs = Vec::new();
        for &x in xs.iter().take(n) {
            let hp = x.wrapping_sub(lp).wrapping_sub((bp >> 2).wrapping_mul(q));
            let b1 = bp.wrapping_add((hp >> 2).wrapping_mul(k));
            let l1 = lp.wrapping_add((b1 >> 2).wrapping_mul(k));
            let b3 = b1.clamp(-1073741824, 1073741823);
            let l3 = l1.clamp(-1073741824, 1073741823);
            np = np.wrapping_add((hp.wrapping_add(l3) >> 4).wrapping_mul(g));
            let y = (l3.wrapping_add(np) >> 12).clamp(-32768, 32767);
            bp = b3;
            lp = l3;
            outs.push(y as i16);
        }
        (lp.wrapping_add(bp).wrapping_add(np), outs)
    };
    for &(n, k, q, g) in &[(1u32, 1i32, 1i32, 1i32), (7, 3, 2, -1), (16, -2, 5, 3)] {
        let (want, outs) = model(n as usize, k, q, g);
        assert_eq!(
            vm.call("svf", &[ctx, s, d, n, k as u32, q as u32, g as u32]) as i32,
            want,
            "n={n} k={k}"
        );
        for (j, &o) in outs.iter().enumerate() {
            assert_eq!(vm.read_u16(d + j as u32 * 2) as i16, o, "n={n} k={k} j={j}");
        }
    }
}

#[test]
fn end_pointer_iv_with_shared_site_displacement_runs_every_iteration() {
    // `MEM[8 + i]` gives every OSR site a +32-byte displacement; the end-pointer bound must
    // carry it too (rp2350b_fc's PIO SM1 program load was skipped entirely).
    let src = r#"
static SRC: [u32; 5] = [11, 22, 33, 44, 55];
static mut MEM: [u32; 16] = [0; 16];

pub fn load_and_sum() -> u32 {
    for i in 0u32..5u32 {
        MEM[8u32 +% i] = SRC[i];
    }
    let mut s: u32 = 0;
    for j in 0u32..16u32 {
        s = s +% MEM[j];
    }
    return s;
}
"#;
    let out = compile(src, StateModel::Context, true);
    assert_assembles_with_jieli_clang(&out.asm_listing);
    let mut vm = Pi32v2Vm::load(&out.asm_listing);
    let ctx = vm.alloc_host_buf(&vec![0u8; out.state_size_bytes as usize]);
    assert_eq!(vm.call("load_and_sum", &[ctx]), 165, "{}", out.asm_listing);
}

#[test]
fn issue508_register_class_asm_operands_use_home_registers() {
    let src = r#"
target fm1 : pi32v2 {}

#[inline(always)]
fn mac_shr28(a1: i32, b1: i32, a2: i32, b2: i32) -> i32 {
    let mut res: i32 = 0i32;
    unsafe {
        asm!(
            "r1_r0 = {0} * {1} (s)\nr1_r0 += {2} * {3} (s)\nr1_r0 >>>= 28",
            in(reg) a1, in(reg) b1, in(reg) a2, in(reg) b2,
            out("r0") res,
            clobbers(r0, r1)
        );
    }
    res
}

pub fn svf(x0: i32, f: i32, q: i32, n: u32) -> i32 {
    let mut lp: i32 = 0;
    let mut bp: i32 = 0;
    let mut acc: i32 = 0;
    let mut x: i32 = x0;
    let mut i: u32 = 0;
    while i < n {
        let hp: i32 = x - lp - mac_shr28(q, bp, 0, 0);
        bp = bp + mac_shr28(f, hp, f, bp >> 4);
        lp = lp + mac_shr28(f, bp, q, lp >> 4);
        acc = acc +% lp;
        x = 0 - x;
        i = i + 1;
    }
    return acc;
}

pub fn mixed(a: i32, b: i32) -> i32 {
    let mut out: i32 = 0i32;
    unsafe {
        asm!(
            "{2} = {0} - {1}",
            in("r1") a, in(reg) b,
            out(reg) out,
        );
    }
    out
}
"#;
    let out = compile(src, StateModel::Context, true);
    assert_assembles_with_jieli_clang(&out.asm_listing);
    let body = out
        .asm_listing
        .split("__aun_fn_1_svf:\n")
        .nth(1)
        .expect("svf")
        .split(".size\t__aun_fn_1_svf")
        .next()
        .unwrap();
    assert!(
        !body.contains("{%") && !body.contains("{0}") && body.matches("r1_r0 >>>= 28").count() == 3,
        "issue #508: expected three substituted MACs:\n{body}"
    );
    for line in body.lines().filter(|l| l.contains("r1_r0 = ")) {
        let ops = line.trim().trim_start_matches("r1_r0 = ");
        assert!(
            !ops.starts_with("r0 ") && !ops.starts_with("r1 "),
            "issue #508: register-class operand landed in a clobbered register: {line}\n{body}"
        );
    }

    // Reference model in i64 so the test checks the asm, not wrapping in Rust.
    let mac = |a1: i32, b1: i32, a2: i32, b2: i32| -> i32 {
        ((a1 as i64 * b1 as i64 + a2 as i64 * b2 as i64) >> 28) as i32
    };
    let svf_ref = |x0: i32, f: i32, q: i32, n: u32| -> i32 {
        let (mut lp, mut bp, mut acc, mut x) = (0i32, 0i32, 0i32, x0);
        for _ in 0..n {
            let hp = x.wrapping_sub(lp).wrapping_sub(mac(q, bp, 0, 0));
            bp = bp.wrapping_add(mac(f, hp, f, bp >> 4));
            lp = lp.wrapping_add(mac(f, bp, q, lp >> 4));
            acc = acc.wrapping_add(lp);
            x = 0i32.wrapping_sub(x);
        }
        acc
    };
    let mut vm = Pi32v2Vm::load(&out.asm_listing);
    let ctx = vm.alloc_host_buf(&vec![0u8; out.state_size_bytes as usize]);
    for &(x0, f, q, n) in &[
        (1 << 20, 0x0800_0000i32, 0x0C00_0000i32, 16u32),
        (-(3 << 18), 0x0300_0000, 0x0F00_0000, 40),
    ] {
        assert_eq!(
            vm.call("svf", &[ctx, x0 as u32, f as u32, q as u32, n]) as i32,
            svf_ref(x0, f, q, n)
        );
    }
    assert_eq!(vm.call("mixed", &[ctx, 10, 3]) as i32, 7);
}

#[test]
fn pi32v2_issue501_render_voice_mix_5_arrays_djnz_zero_reloads() {
    let src = r#"
static mut VOICE_OSC: [i16; 32] = [0i16; 32];
static mut BUS_L: [i32; 32] = [0i32; 32];
static mut BUS_R: [i32; 32] = [0i32; 32];
static mut BUS_M: [i32; 32] = [0i32; 32];
static mut BUS_S: [i32; 32] = [0i32; 32];

fn sat16(x: i32) -> i16 {
    x as| i16
}

pub fn set_osc(i: u32, v: i16) {
    VOICE_OSC[i] = v;
}

pub fn clear_buses() {
    for n in 0u32..32u32 {
        BUS_L[n] = 0i32;
        BUS_R[n] = 0i32;
        BUS_M[n] = 0i32;
        BUS_S[n] = 0i32;
    }
}

pub fn read_bus(which: u32, i: u32) -> i32 {
    if which == 0u32 {
        BUS_L[i]
    } else if which == 1u32 {
        BUS_R[i]
    } else if which == 2u32 {
        BUS_M[i]
    } else {
        BUS_S[i]
    }
}

#[hot]
pub fn mix_wet(len: u32, p_gm: i32, p_gl: i32, p_gr: i32, p_gs: i32) {
    for n in 0u32..len {
        let filt: i32 = VOICE_OSC[n] as i32;
        let y: i16 = sat16((filt *% p_gm) >> 16i32);
        BUS_L[n] = BUS_L[n] +% ((filt *% p_gl) >> 16i32);
        BUS_R[n] = BUS_R[n] +% ((filt *% p_gr) >> 16i32);
        BUS_M[n] = BUS_M[n] +% (y as i32);
        BUS_S[n] = BUS_S[n] +% ((filt *% p_gs) >> 16i32);
    }
}
"#;
    let out = compile(src, StateModel::Context, true);
    assert_assembles_with_jieli_clang(&out.asm_listing);

    let body = out
        .asm_listing
        .split("__aun_fn_4_mix_wet:\n")
        .nth(1)
        .expect("mix_wet")
        .split(".size\t__aun_fn_4_mix_wet")
        .next()
        .unwrap();
    // Locate the 2x-unrolled DJNZ loop block.
    let lines: Vec<&str> = body.lines().collect();
    let djnz_idx = lines
        .iter()
        .position(|l| l.trim().starts_with("if (--r") && l.trim().contains("!= 0) goto .L_f"))
        .unwrap_or_else(|| panic!("issue #501: expected 1-insn DJNZ latch in mix_wet:\n{body}"));
    let lbl = lines[djnz_idx]
        .trim()
        .rsplit_once("goto ")
        .unwrap()
        .1
        .trim();
    let loop_start = lines
        .iter()
        .position(|l| l.trim().strip_suffix(':') == Some(lbl))
        .expect("DJNZ target label");
    let loop_body = &lines[loop_start + 1..=djnz_idx];
    assert!(
        loop_body.iter().all(|l| !l.contains("[r15+")),
        "issue #501: expected zero [r15+] reloads inside 2x-unrolled 5-array DJNZ loop:\n{}",
        loop_body.join("\n")
    );

    // Execute all edge lengths (0, 1, 2, 3, 7, 32) on the pi32v2 VM and check bit-exactness.
    let mut vm = Pi32v2Vm::load(&out.asm_listing);
    let ctx = vm.alloc_host_buf(&vec![0u8; out.state_size_bytes as usize]);
    let osc: [i16; 32] = std::array::from_fn(|i| (i as i32 * 1337 - 20000) as i16);
    for (i, &s) in osc.iter().enumerate() {
        vm.call("set_osc", &[ctx, i as u32, s as u32]);
    }
    let (p_gm, p_gl, p_gr, p_gs) = (50000i32, 30000i32, 20000i32, 12000i32);
    for len in [0u32, 1, 2, 3, 7, 32] {
        vm.call("clear_buses", &[ctx]);
        vm.call(
            "mix_wet",
            &[ctx, len, p_gm as u32, p_gl as u32, p_gr as u32, p_gs as u32],
        );
        for (i, &sample) in osc.iter().enumerate() {
            let (exp_l, exp_r, exp_m, exp_s) = if (i as u32) < len {
                let filt = sample as i32;
                let y = ((filt.wrapping_mul(p_gm)) >> 16).clamp(-32768, 32767);
                (
                    filt.wrapping_mul(p_gl) >> 16,
                    filt.wrapping_mul(p_gr) >> 16,
                    y,
                    filt.wrapping_mul(p_gs) >> 16,
                )
            } else {
                (0, 0, 0, 0)
            };
            assert_eq!(
                vm.call("read_bus", &[ctx, 0, i as u32]) as i32,
                exp_l,
                "L[{i}] len={len}"
            );
            assert_eq!(
                vm.call("read_bus", &[ctx, 1, i as u32]) as i32,
                exp_r,
                "R[{i}] len={len}"
            );
            assert_eq!(
                vm.call("read_bus", &[ctx, 2, i as u32]) as i32,
                exp_m,
                "M[{i}] len={len}"
            );
            assert_eq!(
                vm.call("read_bus", &[ctx, 3, i as u32]) as i32,
                exp_s,
                "S[{i}] len={len}"
            );
        }
    }
}

#[test]
fn issue516_pcm_catmull_loop_has_no_temporary_spills() {
    let src = r#"
static mut PCM: [u8; 256];
static mut OUT: [i16; 32];
static mut HI: u32;
static mut LO: u32;
type Q16 = fixed<i32, 16>;
fn mul16(a: i32, b: i32) -> i32 {
    (Q16::from_raw(a) * Q16::from_raw(b)).raw()
}
fn load16(off: u32) -> i32 {
    (((PCM[off] as u16) | ((PCM[off +% 1u32] as u16) << 8u16)) as i16) as i32
}
pub fn set_byte(i: u32, x: u8) { PCM[i] = x; }
pub fn get_sample(i: u32) -> i16 { OUT[i] }
#[hot]
#[inline(never)]
pub fn render(pos_hi_in: u32, pos_lo_in: u32, inc_hi: u32, inc_lo: u32) {
    let mut pos_hi: u32 = pos_hi_in;
    let mut pos_lo: u32 = pos_lo_in;
    for n in 0u32..32u32 {
        let t: i32 = (pos_lo >> 17u32) as i32;
        let b0: u32 = (pos_hi -% 1u32) << 1u32;
        let a: i32 = load16(b0);
        let b: i32 = load16(b0 +% 2u32);
        let c: i32 = load16(b0 +% 4u32);
        let d: i32 = load16(b0 +% 6u32);
        let c1: i32 = c -% a;
        let c2: i32 = (a *% 2i32) -% (b *% 5i32) +% (c *% 4i32) -% d;
        let c3: i32 = (d -% a) +% ((b -% c) *% 3i32);
        let u0: i32 = mul16(c3 << 1i32, t);
        let u1: i32 = mul16((u0 +% c2) << 1i32, t);
        OUT[n] = (b +% mul16(u1 +% c1, t)) as| i16;
        let lo1: u32 = pos_lo +% inc_lo;
        let carry: u32 = if lo1 < pos_lo { 1u32 } else { 0u32 };
        pos_hi = pos_hi +% inc_hi +% carry;
        pos_lo = lo1;
    }
    HI = pos_hi;
    LO = pos_lo;
}
"#;
    let out = compile(src, StateModel::Context, true);
    assert_assembles_with_jieli_clang(&out.asm_listing);
    let body = out
        .asm_listing
        .split("_render:\n")
        .nth(1)
        .unwrap()
        .split(".size")
        .next()
        .unwrap();
    let loop_start = body.find("h[").expect("halfword loads");
    let loop_end = body.rfind("goto").expect("loop branch");
    let loop_body = &body[loop_start..loop_end];
    assert!(
        !loop_body.contains("[r15+"),
        "temporary spill in loop:\n{body}"
    );
    assert_eq!(loop_body.matches("r1_r0 =").count(), 3, "{body}");
    assert!(
        loop_body.contains("++=2]"),
        "post-increment output store:\n{body}"
    );
    let mut vm = Pi32v2Vm::load(&out.asm_listing);
    let ctx = vm.alloc_host_buf(&vec![0; out.state_size_bytes as usize]);
    let samples: Vec<i16> = (0..128)
        .map(|i| match i % 4 {
            0 => i16::MIN,
            1 => i16::MAX,
            _ => (i * 7919) as i16,
        })
        .collect();
    for (i, byte) in samples.iter().flat_map(|s| s.to_le_bytes()).enumerate() {
        vm.call("set_byte", &[ctx, i as u32, byte as u32]);
    }
    for (lo, inc) in [
        (0, 0),
        (0xffff_ffff, 0x6543_2100),
        (0x8000_0000, 0x8123_4567),
    ] {
        vm.call("render", &[ctx, 2, lo, 1, inc]);
        let mut hi = 2usize;
        let mut pos = lo;
        for n in 0..32 {
            let a = samples[hi - 1] as i64;
            let b = samples[hi] as i64;
            let c = samples[hi + 1] as i64;
            let d = samples[hi + 2] as i64;
            let t = (pos >> 17) as i64;
            let c2 = 2 * a - 5 * b + 4 * c - d;
            let c3 = d - a + 3 * (b - c);
            let u0 = ((c3 << 1) * t) >> 16;
            let u1 = (((u0 + c2) << 1) * t) >> 16;
            let expected = (b + (((u1 + c - a) * t) >> 16)).clamp(-32768, 32767) as i16;
            assert_eq!(
                vm.call("get_sample", &[ctx, n]) as i16,
                expected,
                "n={n}, lo={lo}, inc={inc}"
            );
            let (next, carry) = pos.overflowing_add(inc);
            hi += 1 + usize::from(carry);
            pos = next;
        }
    }
}

#[path = "regressions/issue515.rs"]
mod issue515;

#[test]
fn issue528_floor_division_avoids_predicated_decrement() {
    let out = compile(
        r#"
pub fn octave(p: i32) -> i32 {
    let a: i32 = p -% 17664i32;
    let q: i32 = a / 3072i32;
    let r: i32 = a -% q *% 3072i32;
    if r < 0i32 { q -% 1i32 } else { q }
}
"#,
        StateModel::Context,
        true,
    );
    let asm = &out.asm_listing;
    assert!(!asm.contains("ifs (") && asm.contains(">>> 31"), "{asm}");
    let mut vm = Pi32v2Vm::load(asm);
    let ctx = vm.alloc_host_buf(&vec![0; out.state_size_bytes as usize]);
    for p in [
        15777i32,
        16799,
        18078,
        18591,
        19360,
        19871,
        17663,
        17664,
        14592,
        20736,
        i32::MIN,
        i32::MAX,
    ] {
        assert_eq!(
            vm.call("octave", &[ctx, p as u32]) as i32,
            p.wrapping_sub(17664).div_euclid(3072)
        );
    }
}

#[test]
fn issue520_sibling_reference_and_early_loop_exit() {
    let out = compile(
        r#"
        #[inline(never)]
        fn set(p: &mut u32) { *p = 77u32; }
        pub fn phase(start: u32, n: u32, stop: u32) -> u32 {
            let mut pos: u32 = start;
            if n == 0u32 { set(&mut pos); }
            else {
                for i in 0u32..n {
                    if i == stop { break; }
                    pos = pos +% 3u32;
                }
            }
            pos
        }
    "#,
        StateModel::Context,
        true,
    );
    let mut vm = Pi32v2Vm::load(&out.asm_listing);
    let ctx = vm.alloc_host_buf(&vec![0; out.state_size_bytes as usize + 16]);
    for (n, stop, want) in [(0, 0, 77), (10, 3, 8), (10, 12, 29), (8, 0, u32::MAX)] {
        assert_eq!(vm.call("phase", &[ctx, u32::MAX, n, stop]), want);
    }
}

#[test]
fn issue528_inlined_octave_with_shared_decrement() {
    let out = compile(
        r#"
pub fn pitch(p: i32) -> i32 {
    let d = p -% 17664i32;
    let q = d / 3072i32;
    let r = d -% q *% 3072i32;
    let prev = q -% 1i32;
    let octave = if 0i32 > r { prev } else { q };
    (d -% octave *% 3072i32) +% prev
}
"#,
        StateModel::Context,
        true,
    );
    let asm = &out.asm_listing;
    // #552: when `prev = q -% 1` is shared outside the select, keep the original decrement
    // instead of introducing an extra `>>> 31` + add.
    assert!(!asm.contains(">>> 31"), "{asm}");
    let mut vm = Pi32v2Vm::load(asm);
    let ctx = vm.alloc_host_buf(&vec![0; out.state_size_bytes as usize]);
    for p in [
        15777i32, 16799, 18078, 18591, 19360, 19871, 14592, 17664, 20736,
    ] {
        let d = p - 17664;
        assert_eq!(
            vm.call("pitch", &[ctx, p as u32]) as i32,
            d.rem_euclid(3072) + d / 3072 - 1
        );
    }
}

#[test]
fn issue528_select_after_spilled_predicated_flag_preserves_condition() {
    let out = compile(
        r#"
static mut SINK: [i32; 8];

#[inline(never)]
fn touch(x: i32) -> i32 { x +% 1i32 }

pub fn pick_under_pressure(p: i32) -> i32 {
    let d = p -% 17664i32;
    let q = d / 3072i32;
    let r = d -% q *% 3072i32;
    let neg: bool = r < 0i32;
    let a = touch(q);
    let b = q -% 3i32;
    let c = q +% 5i32;
    SINK[0] = a;
    SINK[1] = b;
    SINK[2] = c;
    let chosen = if neg { b } else { c };
    chosen +% a +% SINK[0]
}
"#,
        StateModel::Context,
        true,
    );
    let mut vm = Pi32v2Vm::load(&out.asm_listing);
    let ctx = vm.alloc_host_buf(&vec![0; out.state_size_bytes as usize]);
    for p in [
        14592i32, 15777, 16799, 17664, 18078, 18591, 19360, 19871, 20736,
    ] {
        let d = p - 17664;
        let q = d / 3072;
        let r = d - q * 3072;
        let a = q.wrapping_add(1);
        let chosen = if r < 0 {
            q.wrapping_sub(3)
        } else {
            q.wrapping_add(5)
        };
        let want = chosen.wrapping_add(a).wrapping_add(a);
        assert_eq!(
            vm.call("pick_under_pressure", &[ctx, p as u32]) as i32,
            want,
            "p={p} d={d} q={q} r={r}"
        );
    }
}
