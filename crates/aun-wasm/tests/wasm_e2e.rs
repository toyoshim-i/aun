//! End-to-end WebAssembly (`wasm32`) backend tests executed on the built-in `WasmVm` (#284).

use aun_wasm::vm::WasmVm;
use aun_wasm::{CompileOptions, StateModel, WasmOutputFormat, compile_wasm};

#[test]
fn wasm32_e2e_dsp_fixed_point_slices_and_static_bss() {
    let src = r#"
        target web : wasm32 {}

        type Q16 = fixed<i32, 16>;

        static LUT: [i16; 4] = [-1000i16, 2000i16, -32768i16, 32767i16];
        static mut GAIN: Q16 = 0.5;
        static mut ACC: i32 = 100i32;

        #[export]
        pub fn process_block(out: &mut [i16], n: u32) -> i32 {
            let mut i: u32 = 0u32;
            let mut sum: i32 = 0i32;
            while i < n {
                let s: i32 = LUT[i & 3u32] as i32;
                let prod: Q16 = Q16::from_raw(s << 8i32) *% GAIN;
                let sample: i16 = (prod.raw() >> 8i32) as| i16;
                out[i] = sample;
                sum = sum +% (sample as i32);
                i = i +% 1u32;
            }
            ACC = ACC +% sum;
            ACC
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front-end compile wasm32 DSP");
    let out = compile_wasm(&prog, CompileOptions::release()).expect("compile_wasm release");
    assert!(out.wasm_bytes.starts_with(b"\x00asm\x01\x00\x00\x00"));
    assert!(out.wat_text.contains("(export \"process_block\")"));
    assert!(
        out.dts_text
            .contains("process_block(out_ptr: number, out_len: number, n: number): number;")
    );
    assert!(out.c_header.contains("int32_t process_block("));

    let mut vm = WasmVm::instantiate(&out.wasm_bytes).expect("instantiate wasm");
    let buf_ptr = 0x8000i32;
    let acc1 = vm
        .call_export("process_block", &[buf_ptr, 4, 4])
        .expect("call process_block")
        .expect("i32 result");
    // Expected samples: [-500, 1000, -16384, 16383], sum = 499, ACC = 100 + 499 = 599
    assert_eq!(vm.read_i16(0x8000), -500);
    assert_eq!(vm.read_i16(0x8002), 1000);
    assert_eq!(vm.read_i16(0x8004), -16384);
    assert_eq!(vm.read_i16(0x8006), 16383);
    assert_eq!(acc1, 599);

    // Second call accumulates in StaticBss ACC: 599 + 499 = 1098
    let acc2 = vm
        .call_export("process_block", &[buf_ptr, 4, 4])
        .expect("call process_block #2")
        .expect("i32 result");
    assert_eq!(acc2, 1098);
}

#[test]
fn wasm32_e2e_context_multi_instance_and_state_machine() {
    let src = r#"
        target web : wasm32 {}

        machine Synth {
            state Idle;
            state Playing { level: i32 }
            transitions {
                Idle -> Playing;
                Playing -> Idle;
            }
            on Idle {
                fn note_on(&mut self, v: i32) {
                    transit Playing { level: v };
                }
                fn step(&mut self) -> i32 { 0i32 }
            }
            on Playing {
                fn note_on(&mut self, v: i32) {
                    self.level = v;
                }
                fn step(&mut self) -> i32 {
                    self.level = self.level +% 10i32;
                    self.level
                }
            }
            initial Idle;
        }

        static mut G_SYNTH: Synth = Synth::new();
        static mut SEED: i32 = 42i32;

        #[export]
        pub fn trigger(v: i32) -> i32 {
            G_SYNTH.note_on(v +% SEED);
            G_SYNTH.step()
        }

        #[export]
        pub fn tick() -> i32 {
            G_SYNTH.step()
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front-end compile wasm32 context");
    let mut opts = CompileOptions::release();
    opts.state_model = StateModel::Context;
    let out = compile_wasm(&prog, opts).expect("compile_wasm context");

    assert!(out.dts_text.contains("aun_state_init(ctx: number): void;"));
    assert!(
        out.dts_text
            .contains("trigger(ctx: number, v: number): number;")
    );

    let mut vm = WasmVm::instantiate(&out.wasm_bytes).expect("instantiate context wasm");
    let ctx_a = 0x4000i32;
    let ctx_b = 0x5000i32;
    vm.call_export("aun_state_init", &[ctx_a]).unwrap();
    vm.call_export("aun_state_init", &[ctx_b]).unwrap();

    // Instance A triggers with 8 (+ SEED 42 = 50, then step -> 60); Instance B stays Idle (0).
    assert_eq!(vm.call_export("trigger", &[ctx_a, 8]).unwrap(), Some(60));
    assert_eq!(vm.call_export("tick", &[ctx_b]).unwrap(), Some(0));
    assert_eq!(vm.call_export("tick", &[ctx_a]).unwrap(), Some(70));
    assert_eq!(vm.call_export("tick", &[ctx_a]).unwrap(), Some(80));

    // Now Instance B triggers with 100 (+ SEED 42 = 142, then step -> 152); A is unaffected.
    assert_eq!(vm.call_export("trigger", &[ctx_b, 100]).unwrap(), Some(152));
    assert_eq!(vm.call_export("tick", &[ctx_b]).unwrap(), Some(162));
    assert_eq!(vm.call_export("tick", &[ctx_a]).unwrap(), Some(90));
}

#[test]
fn wasm32_e2e_host_extern_import_and_relocatable_obj() {
    let src = r#"
        target web : wasm32 {}

        extern "asm" {
            fn host_add(a: i32 in stack, b: i32 in stack) -> i32 in r0;
        }

        static BIAS: [i32; 2] = [10i32, 20i32];
        static mut COUNTER: i32 = 5i32;

        #[export]
        pub fn run_step(x: i32) -> i32 {
            COUNTER = host_add(COUNTER, x +% BIAS[1u32]);
            COUNTER
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front-end compile wasm32 extern");

    // 1. Standalone `.wasm` with host import execution on WasmVm.
    let standalone = compile_wasm(&prog, CompileOptions::release()).expect("standalone wasm");
    let mut vm = WasmVm::instantiate(&standalone.wasm_bytes).expect("instantiate standalone");
    vm.register_host_fn("host_add", |_mem, args| Some(args[0].wrapping_add(args[1])));
    assert_eq!(vm.call_export("run_step", &[7]).unwrap(), Some(5 + 7 + 20));
    assert_eq!(vm.call_export("run_step", &[3]).unwrap(), Some(32 + 3 + 20));

    // 2. Relocatable `.o` (`--format wasm-o`) with `linking` v2 + `reloc.CODE` + Rust FFI.
    let mut obj_opts = CompileOptions::release();
    obj_opts.format = WasmOutputFormat::RelocatableObj;
    let obj = compile_wasm(&prog, obj_opts).expect("relocatable wasm-o");
    assert!(obj.wasm_bytes.starts_with(b"\x00asm\x01\x00\x00\x00"));
    assert!(obj.wat_text.contains("(import \"env\" \"__linear_memory\""));
    assert!(obj.rust_ffi.contains("pub fn run_step(x: i32) -> i32;"));

    let parsed_obj = WasmVm::instantiate(&obj.wasm_bytes).expect("parse relocatable .o");
    assert!(
        parsed_obj.custom_sections.contains_key("linking"),
        "relocatable .o must contain `linking` v2 custom section"
    );
    assert!(
        parsed_obj.custom_sections.contains_key("reloc.CODE"),
        "relocatable .o must contain `reloc.CODE` custom section"
    );
    // Verify linking version == 2.
    assert_eq!(parsed_obj.custom_sections["linking"][0], 2);
}

fn validate_with_wabt_if_installed(wasm_bytes: &[u8], tag: &str) {
    let dir = std::env::temp_dir().join(format!("aun_wasm_val_{}_{}", std::process::id(), tag));
    let _ = std::fs::create_dir_all(&dir);
    let p = dir.join("mod.wasm");
    std::fs::write(&p, wasm_bytes).expect("write temp wasm");
    if let Ok(out) = std::process::Command::new("wasm-validate").arg(&p).output() {
        assert!(
            out.status.success(),
            "wasm-validate failed for {tag}:\n{}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
    let _ = std::fs::remove_dir_all(&dir);
}

fn find_rust_lld() -> Option<std::path::PathBuf> {
    if let Ok(out) = std::process::Command::new("rustc")
        .args(["--print", "sysroot"])
        .output()
        && out.status.success()
    {
        let sysroot = String::from_utf8_lossy(&out.stdout).trim().to_string();
        let lib_dir = std::path::PathBuf::from(sysroot).join("lib/rustlib");
        if let Ok(entries) = std::fs::read_dir(&lib_dir) {
            for ent in entries.flatten() {
                let cand = ent.path().join("bin/rust-lld");
                if cand.is_file() {
                    return Some(cand);
                }
            }
        }
    }
    None
}

#[test]
fn wasm32_e2e_pool_queue_and_wabt_validation() {
    let src = r#"
        target web : wasm32 {}

        struct Voice {
            pitch: i32,
            gain: i32,
        }

        static mut VOICES: Pool<Voice, 4>;
        static mut EVENTS: Queue<i32, 4>;

        #[export]
        pub fn push_event(v: i32) -> i32 {
            if EVENTS.push(v) { 1i32 } else { 0i32 }
        }

        #[export]
        pub fn pop_event() -> i32 {
            let mut out: i32 = 0i32;
            if EVENTS.pop(&mut out) {
                out
            } else {
                -1i32
            }
        }

        #[export]
        pub fn pool_roundtrip(p: i32, g: i32) -> i32 {
            let h: Handle<Voice> = VOICES.alloc(Voice { pitch: p, gain: g });
            let v: &mut Voice = VOICES.get_mut(h);
            let res: i32 = v.pitch +% v.gain;
            VOICES.free(h);
            res
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front-end compile wasm32 pool+queue");
    let out = compile_wasm(&prog, CompileOptions::release()).expect("compile_wasm pool+queue");
    validate_with_wabt_if_installed(&out.wasm_bytes, "pool_queue");

    let mut vm = WasmVm::instantiate(&out.wasm_bytes).expect("instantiate pool+queue");
    assert_eq!(vm.call_export("push_event", &[111]).unwrap(), Some(1));
    assert_eq!(vm.call_export("push_event", &[222]).unwrap(), Some(1));
    assert_eq!(vm.call_export("pop_event", &[]).unwrap(), Some(111));
    assert_eq!(vm.call_export("pop_event", &[]).unwrap(), Some(222));
    assert_eq!(vm.call_export("pop_event", &[]).unwrap(), Some(-1));
    assert_eq!(
        vm.call_export("pool_roundtrip", &[440, 100]).unwrap(),
        Some(540)
    );
    assert_eq!(
        vm.call_export("pool_roundtrip", &[880, 12]).unwrap(),
        Some(892)
    );
}

#[test]
fn wasm32_e2e_relocatable_obj_links_with_lld() {
    let src = r#"
        target web : wasm32 {}

        static TABLE: [i32; 4] = [10i32, 20i32, 30i32, 40i32];
        static mut ACC: i32 = 100i32;

        fn helper(x: i32) -> i32 {
            x +% TABLE[2u32]
        }

        #[export]
        pub fn accumulate(x: i32) -> i32 {
            ACC = ACC +% helper(x);
            ACC
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front-end compile wasm32 lld");
    let mut opts = CompileOptions::release();
    opts.format = WasmOutputFormat::RelocatableObj;
    let obj = compile_wasm(&prog, opts).expect("compile_wasm wasm-o");
    validate_with_wabt_if_installed(&obj.wasm_bytes, "reloc_obj");

    let Some(lld) = find_rust_lld() else {
        return;
    };
    let dir = std::env::temp_dir().join(format!("aun_wasm_lld_{}", std::process::id()));
    let _ = std::fs::create_dir_all(&dir);
    let obj_path = dir.join("dsp.o");
    let out_wasm = dir.join("dsp_linked.wasm");
    std::fs::write(&obj_path, &obj.wasm_bytes).expect("write dsp.o");

    let status = std::process::Command::new(&lld)
        .args(["-flavor", "wasm", "--no-entry", "--export=accumulate", "-o"])
        .arg(&out_wasm)
        .arg(&obj_path)
        .output()
        .expect("invoke rust-lld -flavor wasm");
    assert!(
        status.status.success(),
        "rust-lld failed:\nstderr: {}\nWAT:\n{}",
        String::from_utf8_lossy(&status.stderr),
        obj.wat_text
    );

    let linked_bytes = std::fs::read(&out_wasm).expect("read linked wasm");
    validate_with_wabt_if_installed(&linked_bytes, "lld_linked");

    let mut vm = WasmVm::instantiate(&linked_bytes).expect("instantiate lld-linked wasm");
    assert_eq!(
        vm.call_export("accumulate", &[5]).unwrap(),
        Some(100 + 5 + 30)
    );
    assert_eq!(
        vm.call_export("accumulate", &[15]).unwrap(),
        Some(135 + 15 + 30)
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn wasm32_e2e_example_synth_lib_structured_cfg_and_context() {
    let example_path =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/wasm_synth_lib.aun");
    let src = std::fs::read_to_string(&example_path).expect("read examples/wasm_synth_lib.aun");
    let prog = aun_front::compile_str(0, &src).expect("front-end compile wasm_synth_lib.aun");

    // 1. Standalone StaticBss build: structured CFG (no `br_table` in DSP loop) + WABT validation.
    let out = compile_wasm(&prog, CompileOptions::release()).expect("compile wasm_synth_lib");
    validate_with_wabt_if_installed(&out.wasm_bytes, "synth_lib_static");
    assert!(
        !out.wat_text.contains("br_table"),
        "reducible DSP synth should lower to structured Wasm loop/if without br_table:\n{}",
        out.wat_text
    );

    let mut vm = WasmVm::instantiate(&out.wasm_bytes).expect("instantiate synth_lib");
    let buf_ptr = 0x4000i32;
    // Before note_on: Idle envelope -> all zeros, peak == 0.
    let peak0 = vm
        .call_export("render_block", &[buf_ptr, 8])
        .unwrap()
        .unwrap();
    assert_eq!(peak0, 0);

    // Trigger with step=1, atk_rate=0.25q8_8 (raw 64).
    vm.call_export("note_on", &[1, 64]).unwrap();
    let peak1 = vm
        .call_export("render_block", &[buf_ptr, 8])
        .unwrap()
        .unwrap();
    assert!(
        peak1 > 0,
        "expected non-zero synth peak after note_on, got {peak1}"
    );
    // Sample 0 has phase=0 (WAVE_TRI[0] == 0), Sample 1 has phase=1 (WAVE_TRI[1] == 4096) * 0.5 == 2048.
    assert_eq!(vm.read_i16(buf_ptr as u32), 0);
    assert_eq!(vm.read_i16((buf_ptr + 2) as u32), 2048);

    // 2. Context mode: two independent synth instances in linear memory.
    let mut ctx_opts = CompileOptions::release();
    ctx_opts.state_model = StateModel::Context;
    let out_ctx = compile_wasm(&prog, ctx_opts).expect("compile wasm_synth_lib context");
    validate_with_wabt_if_installed(&out_ctx.wasm_bytes, "synth_lib_ctx");

    let mut cvm = WasmVm::instantiate(&out_ctx.wasm_bytes).expect("instantiate synth_lib ctx");
    let ctx_a = 0x2000i32;
    let ctx_b = 0x3000i32;
    cvm.call_export("aun_state_init", &[ctx_a]).unwrap();
    cvm.call_export("aun_state_init", &[ctx_b]).unwrap();
    cvm.call_export("note_on", &[ctx_a, 1, 64]).unwrap();

    let pa = cvm
        .call_export("render_block", &[ctx_a, buf_ptr, 8])
        .unwrap()
        .unwrap();
    let pb = cvm
        .call_export("render_block", &[ctx_b, buf_ptr + 64, 8])
        .unwrap()
        .unwrap();
    assert_eq!(pa, peak1);
    assert_eq!(pb, 0);
}

#[test]
fn wasm32_e2e_issues381_to_384_opts() {
    let src = r#"
target dsp : wasm32 {}

static PCM: [u8; 8] = [0x01, 0x02, 0xFE, 0xFF, 0x34, 0x12, 0x80, 0x7F];

#[export]
pub fn le16_and_shift(idx: u32, sh: u32) -> i32 {
    let lo: u16 = PCM[idx] as u16;
    let hi: u16 = PCM[idx +% 1u32] as u16;
    let s: i32 = ((lo | (hi << 8u16)) as i16) as i32;
    s >> (sh as i32)
}

#[export]
pub fn multi_exit_and_short_circuit(n: u32, limit: u32) -> u32 {
    let mut i: u32 = 0u32;
    let mut acc: u32 = 0u32;
    while i < n {
        if i == limit || acc > 100u32 {
            return acc +% 1000u32;
        }
        if (i & 1u32) == 0u32 && i > 0u32 {
            acc = acc +% i;
        } else {
            acc = acc +% 1u32;
        }
        i = i +% 1u32;
    }
    acc
}
"#;
    let prog = aun_front::compile_str(0, src).expect("compile_str issues381_to_384");
    let out =
        compile_wasm(&prog, CompileOptions::release()).expect("compile_wasm issues381_to_384");
    validate_with_wabt_if_installed(&out.wasm_bytes, "issues381_to_384");

    // #382: multi-exit loop + `||`/`&&` short-circuit must NOT fall back to `br_table`.
    assert!(
        !out.wat_text.contains("br_table"),
        "expected zero br_table via Stackifier:\n{}",
        out.wat_text
    );
    // #383: no redundant `i32.const 31; i32.and` before 32-bit shift, and no `i32.const 255; i32.and`.
    assert!(
        !out.wat_text.contains("i32.const 31\n    i32.and"),
        "unexpected redundant & 31 mask:\n{}",
        out.wat_text
    );
    assert!(
        !out.wat_text.contains("i32.const 255\n    i32.and"),
        "unexpected redundant & 255 bool mask:\n{}",
        out.wat_text
    );
    // #384: LE16 byte-pair coalesced to `i32.load16_s` with static PCM base folded into `offset=`.
    assert!(
        out.wat_text.contains("i32.load16_s offset="),
        "expected coalesced i32.load16_s with folded memarg offset:\n{}",
        out.wat_text
    );
    assert!(
        !out.wat_text.contains("i32.load16_s offset=0\n"),
        "expected non-zero folded PCM base offset:\n{}",
        out.wat_text
    );

    let mut vm = WasmVm::instantiate(&out.wasm_bytes).expect("instantiate issues381_to_384");
    // PCM[0..2] = 0x0201 = 513; 513 >> 1 = 256.
    assert_eq!(
        vm.call_export("le16_and_shift", &[0, 1]).unwrap(),
        Some(256)
    );
    // PCM[2..4] = 0xFFFE = -2; -2 >> 1 = -1.
    assert_eq!(vm.call_export("le16_and_shift", &[2, 1]).unwrap(), Some(-1));
    // PCM[4..6] = 0x1234 = 4660; 4660 >> 0 = 4660.
    assert_eq!(
        vm.call_export("le16_and_shift", &[4, 0]).unwrap(),
        Some(4660)
    );
    // multi_exit_and_short_circuit(6, 99):
    // i=0 -> +1 (1); i=1 -> +1 (2); i=2 -> +2 (4); i=3 -> +1 (5); i=4 -> +4 (9); i=5 -> +1 (10).
    assert_eq!(
        vm.call_export("multi_exit_and_short_circuit", &[6, 99])
            .unwrap(),
        Some(10)
    );
    // Early return at i == 3: acc=4 -> returns 1004.
    assert_eq!(
        vm.call_export("multi_exit_and_short_circuit", &[6, 3])
            .unwrap(),
        Some(1004)
    );
}

#[test]
fn wasm32_e2e_issue400_simd128_memory_soa_loops_and_target_features() {
    let body = r#"
static mut PHASE: [i32; 16] = [0; 16];
static mut STEP: [i32; 16] = [0; 16];
static mut OUT32: [i32; 16] = [0; 16];
static mut SAT16_A: [i16; 16] = [0; 16];
static mut SAT16_B: [i16; 16] = [0; 16];
static mut PCM16: [i16; 16] = [0; 16];

#[export]
pub fn seed_arrays() {
    for i in 0u32..16u32 {
        let s: i32 = ((i as i32) -% 7i32) *% 8000i32;
        PHASE[i] = s;
        STEP[i] = ((i as i32) +% 1i32) *% 300i32;
        SAT16_A[i] = ((i as i16) -% 8i16) *% 3000i16;
        SAT16_B[i] = 20000i16;
    }
}

#[inline(never)]
#[export]
pub fn step_voices(gain: i32) {
    for i in 0u32..16u32 {
        let p: i32 = PHASE[i] +% STEP[i];
        PHASE[i] = p;
        OUT32[i] = (p *% gain) >> 4;
    }
}

#[inline(never)]
#[export]
pub fn mix_i16() {
    for i in 0u32..16u32 {
        SAT16_A[i] = SAT16_A[i] +% SAT16_B[i];
    }
}

#[inline(never)]
#[export]
pub fn clamp_narrow_i32_to_i16() {
    for i in 0u32..16u32 {
        let x: i32 = OUT32[i];
        let c1: i32 = if x < -32768i32 { -32768i32 } else { x };
        let c2: i32 = if c1 > 32767i32 { 32767i32 } else { c1 };
        PCM16[i] = c2 as i16;
    }
}

#[inline(never)]
#[export]
pub fn copy_and_checksum() -> i32 {
    let copy_buf: [i32; 16] = OUT32;
    let mut sum: i32 = 0i32;
    for i in 0u32..16u32 {
        sum = sum +% copy_buf[i] +% (SAT16_A[i] as i32) +% (PCM16[i] as i32);
    }
    sum
}

#[export]
pub fn run_all() -> i32 {
    seed_arrays();
    step_voices(3i32);
    mix_i16();
    clamp_narrow_i32_to_i16();
    copy_and_checksum()
}
"#;
    let mvp_src = format!("target web : wasm32(mvp) {{}}\n{body}");
    let simd_src = format!("target web : wasm32(simd128) {{}}\n{body}");

    let prog_mvp = aun_front::compile_str(0, &mvp_src).expect("compile mvp");
    let prog_simd = aun_front::compile_str(0, &simd_src).expect("compile simd128");

    let mut opts = CompileOptions::release();
    opts.state_model = StateModel::Context;
    let out_mvp = compile_wasm(&prog_mvp, opts.clone()).expect("wasm mvp");
    let out_simd = compile_wasm(&prog_simd, opts).expect("wasm simd128");

    assert_eq!(out_mvp.variant, aun_ir::Wasm32Variant::Mvp);
    assert_eq!(out_simd.variant, aun_ir::Wasm32Variant::Simd128);
    assert!(
        !out_mvp.wat_text.contains("v128"),
        "MVP output must not contain v128 instructions:\n{}",
        out_mvp.wat_text
    );

    // Verify SIMD128 emitted vectorized memory ops & SoA loops.
    for op in [
        "v128.const",
        "v128.load",
        "v128.store",
        "i32x4.add",
        "i32x4.mul",
        "i32x4.shr_s",
        "i16x8.add",
        "i16x8.narrow_i32x4_s",
    ] {
        assert!(
            out_simd.wat_text.contains(op),
            "expected `{op}` in wasm32(simd128) WAT:\n{}",
            out_simd.wat_text
        );
    }

    validate_with_wabt_if_installed(&out_simd.wasm_bytes, "issue400_simd128");

    // Verify bit-for-bit identical execution between MVP and SIMD128 on WasmVm!
    let mut vm_mvp = WasmVm::instantiate(&out_mvp.wasm_bytes).expect("vm mvp");
    let mut vm_simd = WasmVm::instantiate(&out_simd.wasm_bytes).expect("vm simd128");
    vm_mvp.call_export("aun_state_init", &[1024]).unwrap();
    vm_simd.call_export("aun_state_init", &[1024]).unwrap();
    let res_mvp = vm_mvp.call_export("run_all", &[1024]).unwrap();
    let res_simd = vm_simd.call_export("run_all", &[1024]).unwrap();
    assert_eq!(
        res_simd, res_mvp,
        "SIMD128 execution result must match MVP bit-for-bit"
    );

    // Verify relocatable `.o` emits `target_features` custom section with `+simd128`.
    let mut obj_opts = CompileOptions::release();
    obj_opts.format = WasmOutputFormat::RelocatableObj;
    let out_obj = compile_wasm(&prog_simd, obj_opts).expect("wasm-o simd128");
    let tf_needle = b"target_features";
    assert!(
        out_obj
            .wasm_bytes
            .windows(tf_needle.len())
            .any(|w| w == tf_needle),
        "expected `target_features` custom section in relocatable simd128 `.o`"
    );
    let feat_bin = b"+\x07simd128";
    assert!(
        out_obj
            .wasm_bytes
            .windows(feat_bin.len())
            .any(|w| w == feat_bin),
        "expected `+simd128` entry in `target_features` section"
    );
}

#[test]
fn wasm32_e2e_issue418_memfill_simd_balanced_stack() {
    let src = r#"
target dsp : wasm32(simd128) {}

#[export]
pub fn test_memfill(seed: i32) -> i32 {
    let mut a: [i32; 8] = [seed; 8];
    let mut b: [i32; 8] = [0i32; 8];
    let mut s: i32 = 0i32;
    for i in 0u32..8u32 {
        b[i] = a[i] +% (i as i32);
        s = s +% b[i];
    }
    s
}
"#;
    let prog = aun_front::compile_str(0, src).expect("front #418");
    let out = compile_wasm(&prog, CompileOptions::release()).expect("wasm #418");
    validate_with_wabt_if_installed(&out.wasm_bytes, "issue418_memfill_simd");
    let mut vm = WasmVm::instantiate(&out.wasm_bytes).expect("vm #418");
    let res = vm.call_export("test_memfill", &[10]).unwrap().unwrap();
    // sum_{i=0..8} (10 + i) = 80 + 28 = 108
    assert_eq!(res, 108);
}

#[test]
fn wasm32_e2e_issue419_broadened_simd128_dsp_loops() {
    let body = r#"
type Q16 = fixed<i32, 16>;

static mut BUS_L: [i32; 32] = [0i32; 32];
static mut BUS_R: [i32; 32] = [0i32; 32];
static mut BUS_M: [i32; 32] = [0i32; 32];
static mut PREV_Y: [i16; 32] = [0i16; 32];
static mut VOICE_OSC: [i16; 32] = [0i16; 32];

fn sat16(x: i32) -> i16 {
    if x > 32767i32 {
        return 32767i16;
    }
    if x < -32768i32 {
        return (-32768i32) as i16;
    }
    x as i16
}

fn mul_shr16_i32(a: i32, b: i32) -> i32 {
    let qa: Q16 = Q16::from_raw(a);
    let qb: Q16 = Q16::from_raw(b);
    (qa *% qb).raw()
}

#[export]
pub fn clear_buses() {
    for n in 0u8..32u8 {
        BUS_L[n] = 0i32;
        BUS_R[n] = 0i32;
        BUS_M[n] = 0i32;
        PREV_Y[n] = 0i16;
    }
}

#[export]
pub fn mix_voice(len: u32, p_gl: i32, p_gr: i32, p_gm: i32) {
    let mut n: u32 = 0u32;
    while n < len {
        let filt: i32 = VOICE_OSC[n] as i32;
        let y: i16 = sat16(mul_shr16_i32(filt, p_gm));
        BUS_L[n] = BUS_L[n] +% mul_shr16_i32(filt, p_gl);
        BUS_R[n] = BUS_R[n] +% mul_shr16_i32(filt, p_gr);
        BUS_M[n] = BUS_M[n] +% (y as i32);
        n = n +% 1u32;
    }
}

#[export]
pub fn run_test(len: u32) -> i32 {
    clear_buses();
    for i in 0u8..32u8 {
        VOICE_OSC[i] = ((i as i16) -% 16i16) *% 1000i16;
    }
    mix_voice(len, 32768i32, 49152i32, 65536i32);
    let mut acc: i32 = 0i32;
    for i in 0u8..32u8 {
        acc = acc +% BUS_L[i] +% BUS_R[i] +% BUS_M[i] +% (PREV_Y[i] as i32);
    }
    acc
}
"#;
    let src_mvp = format!("target dsp : wasm32 {{}}\n{body}");
    let src_simd = format!("target dsp : wasm32(simd128) {{}}\n{body}");
    let prog_mvp = aun_front::compile_str(0, &src_mvp).expect("front mvp #419");
    let prog_simd = aun_front::compile_str(0, &src_simd).expect("front simd #419");
    let out_mvp = compile_wasm(&prog_mvp, CompileOptions::release()).expect("wasm mvp #419");
    let out_simd = compile_wasm(&prog_simd, CompileOptions::release()).expect("wasm simd #419");
    validate_with_wabt_if_installed(&out_simd.wasm_bytes, "issue419_simd128");

    // Verify all three #419 SIMD128 features + #421 LICM/CSE/offset-folding emitted real v128 ops.
    assert!(
        out_simd.wat_text.contains("v128.store offset=1040"),
        "expected mixed-width bus clear to fold constant base (1024+16=1040) into v128.store offset= (#419, #421):\n{}",
        out_simd.wat_text
    );
    let mix_wat = out_simd
        .wat_text
        .split("(func $mix_voice ")
        .nth(1)
        .expect("mix_voice wat")
        .split("\n  (func ")
        .next()
        .unwrap();
    let mix_loop_wat = mix_wat.split("loop\n").nth(1).expect("mix_voice loop wat");
    assert_eq!(
        mix_loop_wat.matches("v128.load16x4_s offset=").count(),
        1,
        "expected #421 CSE + offset folding to emit exactly 1 v128.load16x4_s offset= in mix_voice loop:\n{mix_wat}"
    );
    assert!(
        !mix_loop_wat.contains("i32x4.splat"),
        "expected #421 LICM to hoist all i32x4.splat out of mix_voice SIMD loop:\n{mix_wat}"
    );
    assert!(
        mix_wat.contains("i64x2.extmul_low_i32x4_s")
            && mix_wat.contains("i64x2.extmul_high_i32x4_s")
            && mix_wat.contains("i64x2.shr_s")
            && mix_wat.contains("i8x16.shuffle"),
        "expected widening fixed-point mul-shr to emit i64x2.extmul + shr_s + shuffle:\n{mix_wat}"
    );

    // Verify bit-for-bit parity between MVP and SIMD128 across multiple, non-multiple, and tiny lengths!
    for len in [0i32, 3, 4, 16, 19, 32] {
        let mut vm_mvp = WasmVm::instantiate(&out_mvp.wasm_bytes).expect("vm mvp #419");
        let mut vm_simd = WasmVm::instantiate(&out_simd.wasm_bytes).expect("vm simd #419");
        let r_mvp = vm_mvp.call_export("run_test", &[len]).unwrap().unwrap();
        let r_simd = vm_simd.call_export("run_test", &[len]).unwrap().unwrap();
        assert_eq!(r_simd, r_mvp, "SIMD128 vs MVP mismatch at len={len} (#419)");
    }
}

#[test]
fn issue511_signed_high_half_runtime_mix() {
    let src = r#"
static mut OSC: [i16; 32];
static mut BUS: [i32; 32];
static mut PREV: [i16; 32];

#[inline(never)]
#[export]
pub fn mix(len: u32, gain: i32, send: bool) {
    if send {
        for n in 0u32..len {
            let filt: i32 = OSC[n] as i32;
            let y: i16 = ((filt *% gain) >> 16i32) as i16;
            BUS[n] = BUS[n] +% (y as i32);
        }
    } else {
        for n in 0u32..len {
            PREV[n] = (((OSC[n] as i32) *% gain) >> 16i32) as i16;
        }
    }
}
#[export]
pub fn check(len: u32, gain: i32) -> i32 {
    for i in 0u32..32u32 {
        OSC[i] = ((i as i32) *% 2048i32 -% 32768i32) as i16;
        PREV[i] = 17i16;
        BUS[i] = 21i32;
    }
    mix(len,gain,true);
    mix(len,gain,false);
    let mut sum: i32 = 0i32;
    for i in 0u32..32u32 {
        sum = (sum *% 31i32) +% BUS[i] +% (PREV[i] as i32);
    }
    sum
}
"#;
    let compile = |arch: &str| {
        let prog = aun_front::compile_str(0, &format!("target dsp : {arch} {{}}\n{src}")).unwrap();
        compile_wasm(&prog, CompileOptions::release()).unwrap()
    };
    let scalar = compile("wasm32");
    let simd = compile("wasm32(simd128)");
    let mix = simd
        .wat_text
        .split("(func $mix ")
        .nth(1)
        .unwrap()
        .split("(func ")
        .next()
        .unwrap();
    assert!(
        mix.contains("i16x8.narrow_i32x4_s")
            && mix.contains("i32x4.add")
            && mix.contains("v128.load16x4_s"),
        "{mix}"
    );
    let mut a = WasmVm::instantiate(&scalar.wasm_bytes).unwrap();
    let mut b = WasmVm::instantiate(&simd.wasm_bytes).unwrap();
    for len in 0..=32 {
        for gain in [65536, -65001, i32::MAX] {
            let args = [len, gain];
            assert_eq!(
                a.call_export("check", &args).unwrap(),
                b.call_export("check", &args).unwrap(),
                "{args:?}"
            );
        }
    }
}

#[test]
fn target_independent_fn_ptr_executes_on_wasm_vm() {
    let src = r#"
        target dsp : wasm32 {}

        type TriOp = fn(u32, u32, u32) -> u32;

        fn sum3(a: u32, b: u32, c: u32) -> u32 { a +% b +% c }
        fn mul_add(a: u32, b: u32, c: u32) -> u32 { (a *% b) +% c }

        fn dispatch(sel: u8, a: u32, b: u32, c: u32) -> u32 {
            let f: TriOp = if sel == 0u8 { sum3 } else { mul_add };
            f(a, b, c)
        }

        #[export]
        pub fn run(sel: u8, a: u32, b: u32, c: u32) -> u32 {
            dispatch(sel, a, b, c)
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front wasm fn ptr");
    let out = compile_wasm(&prog, CompileOptions::release()).expect("wasm fn ptr");
    let mut vm = WasmVm::instantiate(&out.wasm_bytes).unwrap();
    assert_eq!(vm.call_export("run", &[0, 10, 20, 30]).unwrap(), Some(60));
    assert_eq!(vm.call_export("run", &[1, 6, 7, 5]).unwrap(), Some(47));
}

#[test]
fn level1_ref_return_executes_on_wasm_vm() {
    let src = r#"
        target dsp : wasm32 {}

        struct ByteVec4 {
            buf: [u8; 4],
            len: u8,
        }

        impl ByteVec4 {
            fn push(&mut self, v: u8) {
                if self.len < 4u8 {
                    self.buf[self.len] = v;
                    self.len = self.len +% 1u8;
                }
            }
            fn get_mut(&mut self, i: u8) -> &mut u8 {
                &mut self.buf[i]
            }
            fn as_mut_slice(&mut self) -> &mut [u8] {
                &mut self.buf[0..self.len]
            }
        }

        #[export]
        pub fn run(delta: u8) -> u32 {
            let mut v = ByteVec4 { .. };
            v.push(10u8);
            v.push(20u8);
            v.push(30u8);
            let p = v.get_mut(1u8);
            *p = *p +% delta;
            let sl = v.as_mut_slice();
            (sl[0] as u32) +% (sl[1] as u32) +% (sl[2] as u32)
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front wasm level1");
    let out = compile_wasm(&prog, CompileOptions::release()).expect("wasm level1");
    let mut vm = WasmVm::instantiate(&out.wasm_bytes).unwrap();
    assert_eq!(vm.call_export("run", &[7]).unwrap(), Some(67));
}

#[test]
fn step3a_primitives_and_struct_on_exit_execute_on_wasm_vm() {
    let src = r#"
        target dsp : wasm32 {}

        enum Color : u8 { Red = 0, Green = 1, Blue = 2 }

        static mut EXIT_COUNT: u32 = 0u32;

        struct Item {
            tag: u8,
        }

        impl Item {
            fn on_exit(&mut self) {
                EXIT_COUNT = EXIT_COUNT +% (self.tag as u32);
            }
        }

        struct MiniVec2 {
            buf: [Item; 2],
            len: u8,
        }

        impl MiniVec2 {
            fn on_exit(&mut self) {
                let n = self.len;
                for i in 0u8..n {
                    unsafe { exit_value(&mut self.buf[i]); }
                }
            }
        }

        #[export]
        pub fn test_bits(x: u8, y: u16) -> u32 {
            const_assert!(TARGET_PTR_BITS == 32 && TARGET_PTR_BYTES == 4);
            const_assert!(enum_count::<Color>() == 3);
            let a = ctz(x) as u32;
            let b = clz(x) as u32;
            let c = popcnt(y) as u32;
            let d = if const TARGET_PTR_BITS == 32 {
                sizeof::<Color>() as u32
            } else {
                invalid_dead_fn()
            };
            (a << 16u32) | (b << 8u32) | (c +% d)
        }

        #[export]
        pub fn test_exits() -> u32 {
            EXIT_COUNT = 0u32;
            let mut v: MiniVec2 = default::<MiniVec2>();
            v.buf[0].tag = 10u8;
            v.buf[1].tag = 99u8;
            // Only index 0 is live (`len == 1`); custom `on_exit` must skip index 1!
            v.len = 1u8;
            reset_value(&mut v);
            EXIT_COUNT
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front wasm step3a");
    let out = compile_wasm(&prog, CompileOptions::release()).expect("wasm step3a");
    let mut vm = WasmVm::instantiate(&out.wasm_bytes).unwrap();
    // x = 0x10 (0b0001_0000): ctz=4, clz=3; y = 0xA501 (popcnt=5) + sizeof::<Color>()=1 => 6
    assert_eq!(
        vm.call_export("test_bits", &[0x10, 0xA501]).unwrap(),
        Some((4 << 16) | (3 << 8) | 6)
    );
    // x = 0: ctz=8, clz=8; y = 0 (popcnt=0) + 1 => 1
    assert_eq!(
        vm.call_export("test_bits", &[0, 0]).unwrap(),
        Some((8 << 16) | (8 << 8) | 1)
    );
    // Custom struct on_exit exits only buf[0] (note=10), skipping buf[1] (note=99).
    assert_eq!(vm.call_export("test_exits", &[]).unwrap(), Some(10));
}

#[test]
fn step3b_generic_vec_bitset_and_duck_typing_execute_on_wasm_vm() {
    let src = r#"
        target dsp : wasm32 {}

        struct Vec<T, const N: u8> {
            buf: [T; N],
            len: u8 in 0..=N,
        }

        impl<T, const N: u8> Vec<T, N> {
            pub fn new() -> Self { Self { .. } }
            pub fn push(&mut self, v: T) -> bool {
                if self.len < N {
                    self.buf[self.len] = v;
                    self.len = (self.len +% 1u8) as! u8 in 0..=N;
                    true
                } else {
                    false
                }
            }
            pub fn get_mut(&mut self, i: u8) -> &mut T {
                assert!(i < self.len);
                &mut self.buf[i]
            }
            pub fn as_mut_slice(&mut self) -> &mut [T] {
                &mut self.buf[0..self.len]
            }
        }

        struct BitSet<const N: u8> {
            words: [u8; (N + 7) / 8],
        }

        impl<const N: u8> BitSet<N> {
            pub fn set(&mut self, i: u8) {
                let byte = i >> 3u8;
                let bit = i & 7u8;
                self.words[byte] = self.words[byte] | (1u8 << bit);
            }
            pub fn count_ones(&self) -> u8 {
                let mut total: u8 = 0u8;
                let nbytes: u8 = sizeof::<BitSet<N>>() as u8;
                for i in 0u8..nbytes {
                    total = total +% popcnt(self.words[i]);
                }
                total
            }
        }

        fn clamp<T>(x: T, lo: T, hi: T) -> T {
            if x < lo { lo } else if x > hi { hi } else { x }
        }

        fn push_pair<W>(w: &mut W, a: u32, b: u32) {
            let _ = w.push(a);
            let _ = w.push(b);
        }

        #[export]
        pub fn run(x: u32) -> u32 {
            let mut v: Vec<u32, 4> = Vec::<u32, 4>::new();
            push_pair(&mut v, clamp(x, 10u32, 50u32), 100u32);
            let p = v.get_mut(0u8);
            *p = *p +% 5u32;
            let sl = v.as_mut_slice();

            let mut bs: BitSet<16> = default::<BitSet<16>>();
            bs.set(1u8);
            bs.set(9u8);
            bs.set(15u8);
            sl[0] +% sl[1] +% (bs.count_ones() as u32)
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front wasm step3b");
    let out = compile_wasm(&prog, CompileOptions::release()).expect("wasm step3b");
    let mut vm = WasmVm::instantiate(&out.wasm_bytes).unwrap();
    // x = 5 -> clamped to 10, +5 = 15, +100 = 115, +3 bits = 118
    assert_eq!(vm.call_export("run", &[5]).unwrap(), Some(118));
    // x = 99 -> clamped to 50, +5 = 55, +100 = 155, +3 bits = 158
    assert_eq!(vm.call_export("run", &[99]).unwrap(), Some(158));
}

#[test]
fn step4_bundled_containers_and_iterable_execute_on_wasm_vm() {
    // Uses bundled Vec, Ring, BitSet, LinearMap, BinaryHeap, HashMap, and DisjointSet
    // with zero user-side container definitions (on-demand stdlib injection).
    let src = r#"
        target dsp : wasm32 {}

        #[export]
        pub fn test_vec_and_iterable() -> u32 {
            let mut v: Vec<u32, 8> = Vec::<u32, 8>::new();
            let _ = v.push(10u32);
            let _ = v.push(20u32);
            let _ = v.push(30u32);
            // Mutable #[iterable] loop
            for item in v.iter_mut() {
                *item = *item +% 1u32;
            }
            // Immutable #[iterable] loop with continue
            let mut sum: u32 = 0u32;
            for item in v {
                if *item == 21u32 {
                    continue;
                }
                sum = sum +% *item;
            }
            let mut popped: u32 = 0u32;
            let _ = v.pop_into(&mut popped);
            sum +% popped // (11 + 31) + 31 = 73
        }

        #[export]
        pub fn test_ring_and_bitset() -> u32 {
            // Power-of-two Ring<u32, 4>
            let mut r: Ring<u32, 4> = Ring::<u32, 4>::new();
            r.push_overwrite(1u32);
            r.push_overwrite(2u32);
            r.push_overwrite(3u32);
            r.push_overwrite(4u32);
            r.push_overwrite(5u32); // overwrites 1
            let latest: u32 = *r.get_ago(0u8); // 5
            let oldest: u32 = *r.get_ago(3u8); // 2

            // BitSet<16> with #[iterable] fast ctz traversal
            let mut bs: BitSet<16> = BitSet::<16>::new();
            bs.set(2u8);
            bs.set(7u8);
            bs.set(13u8);
            bs.clear_bit(7u8);
            let mut bit_sum: u32 = 0u32;
            for b in bs {
                bit_sum = bit_sum +% (b as u32);
            }
            latest +% oldest +% bit_sum // 5 + 2 + (2 + 13) = 22
        }

        #[export]
        pub fn test_maps_heap_and_dsu() -> u32 {
            // LinearMap
            let mut lm: LinearMap<u8, u32, 4> = LinearMap::<u8, u32, 4>::new();
            let _ = lm.insert(3u8, 30u32);
            let _ = lm.insert(9u8, 90u32);
            let _ = lm.remove(3u8);
            let lm_idx: u8 = lm.find_index(9u8);
            let lm_val: u32 = *lm.get_at(lm_idx); // 90

            // HashMap (power-of-two 8) with backward-shift deletion
            let mut hm: HashMap<u16, u32, 8> = HashMap::<u16, u32, 8>::new();
            let _ = hm.insert(100u16, 11u32);
            let _ = hm.insert(200u16, 22u32);
            let _ = hm.insert(300u16, 33u32);
            let _ = hm.remove(200u16);
            let s1: u8 = hm.find_slot(100u16);
            let s3: u8 = hm.find_slot(300u16);
            let hm_sum: u32 = *hm.get_slot(s1) +% *hm.get_slot(s3); // 44

            // BinaryHeap (min-heap)
            let mut hp: BinaryHeap<u8, u32, 8> = BinaryHeap::<u8, u32, 8>::new();
            let _ = hp.push(50u8, 500u32);
            let _ = hp.push(10u8, 100u32);
            let _ = hp.push(30u8, 300u32);
            let mut k1: u8 = 0u8;
            let mut v1: u32 = 0u32;
            let mut k2: u8 = 0u8;
            let mut v2: u32 = 0u32;
            let _ = hp.pop_into(&mut k1, &mut v1); // (10, 100)
            let _ = hp.pop_into(&mut k2, &mut v2); // (30, 300)

            // DisjointSet (Union-Find)
            let mut ds: DisjointSet<8> = DisjointSet::<8>::new();
            let _ = ds.union(0u8, 1u8);
            let _ = ds.union(1u8, 2u8);
            let same: u32 = if ds.find(0u8) == ds.find(2u8) { 1u32 } else { 0u32 };
            let diff: u32 = if ds.find(0u8) != ds.find(5u8) { 1u32 } else { 0u32 };

            lm_val +% hm_sum +% v1 +% v2 +% same +% diff // 90 + 44 + 100 + 300 + 1 + 1 = 536
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front wasm step4");
    let out = compile_wasm(&prog, CompileOptions::release()).expect("wasm step4");
    let mut vm = WasmVm::instantiate(&out.wasm_bytes).unwrap();
    assert_eq!(
        vm.call_export("test_vec_and_iterable", &[]).unwrap(),
        Some(73)
    );
    assert_eq!(
        vm.call_export("test_ring_and_bitset", &[]).unwrap(),
        Some(22)
    );
    assert_eq!(
        vm.call_export("test_maps_heap_and_dsu", &[]).unwrap(),
        Some(536)
    );
}

#[test]
fn step5_indexed_heap_sorted_map_and_fenwick_execute_on_wasm_vm() {
    let src = r#"
        target dsp : wasm32 {}

        #[export]
        pub fn run() -> u32 {
            // IndexedHeap: push, decrease_key, remove, pop_min_id
            let mut ih: IndexedHeap<u16, 8> = IndexedHeap::<u16, 8>::new();
            ih.push_or_update(0u8, 50u16);
            ih.push_or_update(1u8, 30u16);
            ih.push_or_update(2u8, 40u16);
            ih.push_or_update(0u8, 10u16); // decrease_key: id 0 becomes min
            let _ = ih.remove(1u8);        // remove id 1
            let mut id0: u8 = 0u8;
            let mut k0: u16 = 0u16;
            let mut id1: u8 = 0u8;
            let mut k1: u16 = 0u16;
            let _ = ih.pop_min_id(&mut id0, &mut k0); // (0, 10)
            let _ = ih.pop_min_id(&mut id1, &mut k1); // (2, 40)

            // SortedMap: out-of-order insert, O(log N) lookup, remove
            let mut sm: SortedMap<u8, u32, 8> = SortedMap::<u8, u32, 8>::new();
            let _ = sm.insert(20u8, 200u32);
            let _ = sm.insert(5u8, 50u32);
            let _ = sm.insert(15u8, 150u32);
            let _ = sm.remove(5u8);
            let sm_idx: u8 = sm.find_index(15u8);
            let sm_val: u32 = *sm.get_at(sm_idx); // 150

            // FenwickTree: point updates + O(log N) prefix sums
            let mut ft: FenwickTree<u32, 8> = FenwickTree::<u32, 8>::new();
            ft.add(0u8, 3u32);
            ft.add(2u8, 5u32);
            ft.add(5u8, 7u32);
            let p2: u32 = ft.prefix_sum(2u8); // 3 + 5 = 8
            let p7: u32 = ft.prefix_sum(7u8); // 3 + 5 + 7 = 15

            (k0 as u32) +% (k1 as u32) +% (id1 as u32) +% sm_val +% p2 +% p7
            // 10 + 40 + 2 + 150 + 8 + 15 = 225
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front wasm step5");
    let out = compile_wasm(&prog, CompileOptions::release()).expect("wasm step5");
    let mut vm = WasmVm::instantiate(&out.wasm_bytes).unwrap();
    assert_eq!(vm.call_export("run", &[]).unwrap(), Some(225));
}

#[test]
fn wasm_e2e_enum_map_and_enum_set() {
    let src = r#"
        target dsp : wasm32 {}

        enum Dir : u8 { North, East, South, West }

        #[export]
        pub fn run() -> u32 {
            let mut costs: EnumMap<Dir, u16> = EnumMap::<Dir, u16>::new();
            costs.set(Dir::North, 10u16);
            costs.set(Dir::East, 25u16);
            costs.set(Dir::West, 40u16);
            let p: &mut u16 = costs.get_mut(Dir::South);
            *p = 15u16;

            let mut active: EnumSet<Dir> = EnumSet::<Dir>::new();
            active.insert(Dir::North);
            active.insert(Dir::South);
            active.insert(Dir::West);
            active.remove(Dir::South);

            let mut sum: u32 = 0u32;
            for d in active {
                sum = sum +% (*costs.get(d) as u32);
            }
            // active = {North(10), West(40)}, count = 2, len = 4 -> 50 + 2 + 4 = 56
            sum +% (active.count() as u32) +% (costs.len() as u32)
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front wasm enum containers");
    let out = compile_wasm(&prog, CompileOptions::release()).expect("wasm enum containers");
    let mut vm = WasmVm::instantiate(&out.wasm_bytes).unwrap();
    assert_eq!(vm.call_export("run", &[]).unwrap(), Some(56));
}

#[test]
fn wasm_e2e_generic_vec_matches_concrete_size() {
    let concrete_src = r#"
        target dsp : wasm32 {}
        struct ConcreteVec { buf: [u8; 8], len: u8 in 0..=8 }
        impl ConcreteVec {
            pub fn new() -> Self { Self { .. } }
            pub fn push(&mut self, val: u8) -> bool {
                if self.len < 8u8 {
                    self.buf[self.len] = val;
                    self.len = (self.len +% 1u8) as! u8 in 0..=8;
                    true
                } else { false }
            }
            #[inline(always)]
            pub fn get(&self, i: u8) -> &u8 { assert!(i < self.len); &self.buf[i] }
        }
        #[export]
        pub fn run() -> u32 {
            let mut v: ConcreteVec = ConcreteVec::new();
            let _ = v.push(10u8);
            let _ = v.push(20u8);
            (*v.get(0u8) +% *v.get(1u8)) as u32
        }
    "#;
    let generic_src = r#"
        target dsp : wasm32 {}
        #[export]
        pub fn run() -> u32 {
            let mut v: Vec<u8, 8> = Vec::<u8, 8>::new();
            let _ = v.push(10u8);
            let _ = v.push(20u8);
            (*v.get(0u8) +% *v.get(1u8)) as u32
        }
    "#;
    let c_prog = aun_front::compile_str(0, concrete_src).expect("concrete front");
    let g_prog = aun_front::compile_str(0, generic_src).expect("generic front");
    let c_out = compile_wasm(&c_prog, CompileOptions::release()).expect("concrete wasm");
    let g_out = compile_wasm(&g_prog, CompileOptions::release()).expect("generic wasm");
    assert_eq!(
        c_out.wasm_bytes.len(),
        g_out.wasm_bytes.len(),
        "generic Vec<u8, 8> should match concrete ConcreteVec Wasm size (concrete={}B, generic={}B)",
        c_out.wasm_bytes.len(),
        g_out.wasm_bytes.len()
    );
    let mut vm = WasmVm::instantiate(&g_out.wasm_bytes).unwrap();
    assert_eq!(vm.call_export("run", &[]).unwrap(), Some(30));
}

#[test]
fn wasm_e2e_hash_set() {
    let src = r#"
        target dsp : wasm32 {}

        #[export]
        pub fn run() -> u32 {
            let mut s: HashSet<u16, 8> = HashSet::<u16, 8>::new();
            let _ = s.insert(10u16);
            let _ = s.insert(20u16);
            let _ = s.insert(30u16);
            let _ = s.insert(20u16); // duplicate
            let _ = s.remove(20u16);
            let mut sum: u32 = 0u32;
            for k in s {
                sum = sum +% (*k as u32);
            }
            // {10, 30} -> sum=40, len=2, contains(30)=1, !contains(20)=1 -> 44
            let c1: u32 = if s.contains(30u16) { 1u32 } else { 0u32 };
            let c2: u32 = if !s.contains(20u16) { 1u32 } else { 0u32 };
            sum +% (s.len() as u32) +% c1 +% c2
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front wasm hash_set");
    let out = compile_wasm(&prog, CompileOptions::release()).expect("wasm hash_set");
    let mut vm = WasmVm::instantiate(&out.wasm_bytes).unwrap();
    assert_eq!(vm.call_export("run", &[]).unwrap(), Some(44));
}

#[test]
fn wasm_e2e_hash_map_and_set_byte_array_keys() {
    let src = r#"
        target dsp : wasm32 {}

        #[export]
        pub fn run() -> u32 {
            let k1: [u8; 4] = [1u8, 2u8, 3u8, 4u8];
            let k2: [u8; 4] = [5u8, 6u8, 7u8, 8u8];
            let k3: [u8; 4] = [9u8, 10u8, 11u8, 12u8];

            let mut hm: HashMap<[u8; 4], u16, 8> = HashMap::<[u8; 4], u16, 8>::new();
            let _ = hm.insert(k1, 100u16);
            let _ = hm.insert(k2, 200u16);
            let _ = hm.insert(k3, 300u16);
            let _ = hm.insert(k2, 250u16); // overwrite existing [u8; 4] key
            let _ = hm.remove(k1);

            let s2: u8 = hm.find_slot(k2);
            let s3: u8 = hm.find_slot(k3);
            let miss: u8 = hm.find_slot(k1);
            let v2: u32 = *hm.get_slot(s2) as u32; // 250
            let v3: u32 = *hm.get_slot(s3) as u32; // 300

            let mut hs: HashSet<[u8; 4], 8> = HashSet::<[u8; 4], 8>::new();
            let _ = hs.insert(k1);
            let _ = hs.insert(k2);
            let _ = hs.insert(k1); // duplicate
            let _ = hs.remove(k1);
            let has2: u32 = if hs.contains(k2) { 1u32 } else { 0u32 };
            let no1: u32 = if !hs.contains(k1) { 1u32 } else { 0u32 };

            // 250 + 300 + 8 (miss==N) + 1 + 1 + 1 (hs.len) = 561
            v2 +% v3 +% (miss as u32) +% has2 +% no1 +% (hs.len() as u32)
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front wasm byte-array hash");
    let out = compile_wasm(&prog, CompileOptions::release()).expect("wasm byte-array hash");
    let mut vm = WasmVm::instantiate(&out.wasm_bytes).unwrap();
    assert_eq!(vm.call_export("run", &[]).unwrap(), Some(561));
}

#[test]
fn wasm_e2e_issue964_val_ext_offset_folding_and_local_slice_params() {
    let src = r#"
        target dsp : wasm32 {}

        struct Dev {
            hdr: [u8; 52],
            buf: [u8; 16],
            words: [u16; 4],
        }

        static mut DEV_A: Dev;
        static mut DEV_B: Dev;

        #[inline(never)]
        fn write_and_read_buf(d: &mut Dev, idx: u8, v: u8) -> u16 {
            d.buf[idx] = v;
            let b: u8 = d.buf[idx];
            let w: u16 = d.words[idx & 3u8];
            (b as u16) | w
        }

        #[inline(never)]
        #[export]
        pub fn sum_slice(s: &[u8]) -> u32 {
            let mut acc: u32 = 0u32;
            let mut i: u16 = 0u16;
            while i < s.len() {
                acc = acc +% (s[i] as u32);
                i = i +% 1u16;
            }
            acc
        }

        #[inline(never)]
        fn signed_and_bitwise(x: i8, y: u8) -> i32 {
            let nx: i8 = !x;
            let ny: u8 = !y;
            let sh: i8 = x >> 1i8;
            let q: u8 = y / 3u8;
            let r: u8 = y % 3u8;
            (nx as i32) +% (ny as i32) +% (sh as i32) +% (q as i32) +% (r as i32)
        }

        #[export]
        pub fn run() -> u32 {
            DEV_A.words[1] = 0x1200u16;
            DEV_B.words[2] = 0x3400u16;
            let r1: u16 = write_and_read_buf(&mut DEV_A, 1u8, 0x34u8); // 0x1234
            let r2: u16 = write_and_read_buf(&mut DEV_B, 2u8, 0x56u8); // 0x3456
            DEV_A.buf[0] = 10u8;
            DEV_A.buf[2] = 20u8;
            // DEV_A.buf has 10 + 0x34(52) + 20 = 82
            let s1: u32 = sum_slice(&DEV_A.buf[..]);
            // signed_and_bitwise(-6i8, 250u8):
            //   !(-6i8) = 5, !250u8 = 5, (-6i8 >> 1) = -3, 250/3 = 83, 250%3 = 1 -> 91
            let sb: i32 = signed_and_bitwise(-6i8, 250u8);
            (r1 as u32) +% (r2 as u32) +% s1 +% (sb as u32)
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front #964");
    let out = compile_wasm(&prog, CompileOptions::release()).expect("wasm #964");
    let wat = &out.wat_text;

    // Item #1 & #3: `write_and_read_buf` folds offset 52 into `i32.store8`/`i32.load8_u`,
    // folds offset 68 into `i32.load16_u`, and emits zero redundant `65535` masks after `i32.load16_u`.
    let wr_wat = wat
        .split("(func $write_and_read_buf")
        .nth(1)
        .expect("write_and_read_buf in wat")
        .split("\n  (func ")
        .next()
        .unwrap();
    assert!(
        wr_wat.contains("i32.store8 offset=52") && !wr_wat.contains("i32.const 52"),
        "issue #964 #3: expected struct field offset 52 folded into memarg:\n{wr_wat}"
    );
    assert!(
        wr_wat.contains("i32.load16_u offset=68") && !wr_wat.contains("i32.const 65535"),
        "issue #964 #1/#3: expected offset=68 and zero redundant 65535 mask:\n{wr_wat}"
    );

    // Item #4: `sum_slice` keeps non-escaping `(ptr, len)` params in Wasm locals with zero linear-memory spills.
    let ss_wat = wat
        .split("(func $sum_slice")
        .nth(1)
        .expect("sum_slice in wat")
        .split("\n  (func ")
        .next()
        .unwrap();
    assert!(
        !ss_wat.contains("i32.store"),
        "issue #964 #4: non-escaping slice param must not spill (ptr, len) to linear memory:\n{ss_wat}"
    );
    assert!(
        !ss_wat.contains("i32.const 255"),
        "issue #964 #1: i32.load8_u in sum_slice must not emit redundant 255 mask:\n{ss_wat}"
    );

    let mut vm = WasmVm::instantiate(&out.wasm_bytes).unwrap();
    let expected = (0x1234u32 + 0x3456u32 + 82u32 + 91u32) as i32;
    assert_eq!(vm.call_export("run", &[]).unwrap(), Some(expected));
}

#[test]
fn wasm_e2e_issue964_explicit_export_attribute_and_cross_module_dce() {
    // Mirrors a multi-unit Wasm build (`wasm.aun` + `controller.aun` + `hid_ds3.aun`) where
    // library modules expose `pub fn` helpers for cross-module Aun calls, while only
    // `#[export]` / `#[export("alias")]` symbols should be exported and kept alive.
    let wasm_unit = aun_front::parser::Parser::parse_str(
        0,
        r#"
            target web : wasm32 {}

            #[export]
            pub fn init(seed: u32) -> u32 {
                controller::controller_mix(seed)
            }

            #[export("step_alias")]
            pub fn step_internal(x: u32) -> u32 {
                controller::controller_mix(x +% 10u32)
            }

            #[export]
            fn private_exported() -> u32 {
                77u32
            }

            pub fn unexported_root_helper(x: u32) -> u32 {
                x +% 999u32
            }
        "#,
    )
    .expect("parse wasm unit");

    let controller_unit = aun_front::parser::Parser::parse_str(
        1,
        r#"
            pub fn controller_mix(x: u32) -> u32 {
                (x *% 3u32) +% 5u32
            }

            pub fn controller_unused_coin(x: u32) -> u32 {
                x +% 1234u32
            }
        "#,
    )
    .expect("parse controller unit");

    let hid_unit = aun_front::parser::Parser::parse_str(
        2,
        r#"
            pub static mut UNUSED_HID_BUF: [u8; 256];

            pub fn hid_ds3_unused(i: u8, v: u8) -> u32 {
                UNUSED_HID_BUF[i] = v;
                UNUSED_HID_BUF[i] as u32
            }
        "#,
    )
    .expect("parse hid unit");

    let merged = aun_front::resolve::resolve_units(vec![
        ("wasm".into(), wasm_unit),
        ("controller".into(), controller_unit),
        ("hid_ds3".into(), hid_unit),
    ])
    .expect("resolve_units");
    let prog = aun_front::check::Checker::check_and_lower(&merged).expect("check multi-unit");

    // 1. Standalone `.wasm`: only `#[export]` / `#[export("alias")]` are exported; unused
    // `pub fn` helpers and dead globals across linked modules are completely stripped by DCE.
    let out = compile_wasm(&prog, CompileOptions::release()).expect("compile wasm");
    validate_with_wabt_if_installed(&out.wasm_bytes, "issue964_explicit_export");

    for expected_export in [
        "(export \"init\"",
        "(export \"step_alias\"",
        "(export \"private_exported\"",
    ] {
        assert!(
            out.wat_text.contains(expected_export),
            "expected {expected_export} in wat:\n{}",
            out.wat_text
        );
    }
    for forbidden in [
        "unexported_root_helper",
        "controller_unused_coin",
        "hid_ds3_unused",
        "(export \"controller_mix\"",
        "(export \"step_internal\"",
    ] {
        assert!(
            !out.wat_text.contains(forbidden),
            "unexpected `{forbidden}` leaked into wat:\n{}",
            out.wat_text
        );
    }
    assert!(
        out.state_bytes < 256,
        "dead UNUSED_HID_BUF (256 B) should be stripped by DCE, got state_bytes={}",
        out.state_bytes
    );

    // Check `.d.ts` and `.h` match the exact explicit export set.
    for binding in [&out.dts_text, &out.c_header] {
        assert!(binding.contains("init("), "missing init in:\n{binding}");
        assert!(
            binding.contains("step_alias("),
            "missing step_alias in:\n{binding}"
        );
        assert!(
            binding.contains("private_exported("),
            "missing private_exported in:\n{binding}"
        );
        for forbidden in [
            "controller_mix",
            "controller_unused_coin",
            "hid_ds3_unused",
            "unexported_root_helper",
            "step_internal",
        ] {
            assert!(
                !binding.contains(forbidden),
                "unexpected `{forbidden}` in generated bindings:\n{binding}"
            );
        }
    }

    // Execute exported symbols on WasmVm and confirm non-exported symbols are unreachable.
    let mut vm = WasmVm::instantiate(&out.wasm_bytes).expect("instantiate");
    assert_eq!(vm.call_export("init", &[4]).unwrap(), Some(17));
    assert_eq!(vm.call_export("step_alias", &[4]).unwrap(), Some(47));
    assert_eq!(vm.call_export("private_exported", &[]).unwrap(), Some(77));
    assert!(vm.call_export("controller_mix", &[4]).is_err());
    assert!(vm.call_export("hid_ds3_unused", &[0, 1]).is_err());

    // 2. Relocatable `wasm-o`: `.rs` FFI also exposes only the explicit exports.
    let mut obj_opts = CompileOptions::release();
    obj_opts.format = WasmOutputFormat::RelocatableObj;
    let obj = compile_wasm(&prog, obj_opts).expect("compile wasm-o");
    assert!(obj.rust_ffi.contains("pub fn init("));
    assert!(obj.rust_ffi.contains("pub fn step_alias("));
    assert!(obj.rust_ffi.contains("pub fn private_exported("));
    assert!(!obj.rust_ffi.contains("controller_mix"));
    assert!(!obj.rust_ffi.contains("hid_ds3_unused"));
}
