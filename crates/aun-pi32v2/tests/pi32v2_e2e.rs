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
