//! Placement of overlay code and data in one or more address spaces.

use super::*;

#[test]
fn z80_e2e_issue132_multi_space_respills_after_resident_growth() {
    // Issue #132: With `overlay_load_align = 256`, if Resident grows slightly between the
    // initial probe (Pass 1) and the final layout (Pass 3), a multi-space state's usable
    // primary window `floor(budget / 256) * 256` can drop by a full 256 B step.
    // The linker must re-run multi-space spilling with the final Resident window whenever
    // secondary spaces still have room, rather than failing with E006.
    let ext_asm = aun_z80::ExternalAsm {
        name: "stub.s".to_string(),
        source: r#"
.area _CODE
copy_blob_stub::
    ld a, b
    or c
    ret z
    ldir
    ret
"#
        .to_string(),
        is_startup: false,
        owner_state: None,
    };

    let build_src = |main_ram_end: u16| -> String {
        format!(
            r#"
        target pc88_respill : z80 {{
            space MainRam : flat @ 0x0100..0x{main_ram_end:04X};
            space SecHigh : flat @ 0xD600..0xDDFF;
            stack MainStack @ 0xBF00..0xBFFF;
            on_swap(ops: &const [LoadOp]) => copy_swap(ops);
        }}

        extern "asm" {{
            fn copy_blob_stub(src: u16 in HL, dst: u16 in DE, len: u16 in BC);
        }}

        fn copy_swap(ops: &const [LoadOp]) {{
            let n: u16 = ops.len();
            let mut i: u16 = 0u16;
            while i < n {{
                let op: LoadOp = ops[i];
                let src: u16 = 0x7000u16 +% ((op.blob_id as u16) << 10u16);
                copy_blob_stub(src, op.dst, op.size);
                i = i +% 1u16;
            }}
        }}

        const LUT_A: [u8; 200] = [1u8; 200];
        const LUT_B: [u8; 200] = [2u8; 200];
        const LUT_C: [u8; 200] = [3u8; 200];
        const LUT_D: [u8; 200] = [4u8; 200];

        #[cold]
        fn work_a(k: u8) -> u8 {{ LUT_A[k as u16] +% LUT_B[k as u16] }}

        #[cold]
        fn work_b(k: u8) -> u8 {{ LUT_C[k as u16] +% LUT_D[k as u16] }}

        #[dispatch(patchable)]
        machine App {{
            initial Boot;
            state Boot;
            #[swap_boundary(MainRam, SecHigh)]
            state S1;
            #[swap_boundary(MainRam, SecHigh)]
            state S2;

            transitions {{
                Boot -> S1;
                Boot -> S2;
                S1 -> S2;
                S2 -> S1;
                S1 -> Boot;
                S2 -> Boot;
            }}

            on Boot {{
                fn step(&mut self, k: u8) -> u8 {{ k }}
                fn aux(&mut self, k: u8) -> u8 {{ k +% 1u8 }}
            }}

            on S1 {{
                fn step(&mut self, k: u8) -> u8 {{ work_a(k) }}
                fn aux(&mut self, k: u8) -> u8 {{ work_a(k +% 1u8) ^ 0x5Au8 }}
            }}

            on S2 {{
                fn step(&mut self, k: u8) -> u8 {{ work_b(k) }}
                fn aux(&mut self, k: u8) -> u8 {{ work_b(k +% 1u8) ^ 0xA5u8 }}
            }}
        }}

        static mut G_APP: App;

        pub fn main(sel: u8) -> u8 {{
            G_APP = App::new();
            if sel == 0u8 {{
                G_APP.transit(S1);
            }} else {{
                G_APP.transit(S2);
            }}
            G_APP.step(4u8) +% G_APP.aux(5u8)
        }}
    "#
        )
    };

    // First measure Resident end with plenty of room, then sweep `MainRam` end right across
    // the 256 B alignment boundary where Resident growth shrinks the primary window by 256 B.
    let probe_src = build_src(0x2FFF);
    let probe_prog = aun_front::compile_str(0, &probe_src).expect("probe compile");
    let probe_out = aun_z80::compile_z80_with_external_asms(
        &probe_prog,
        std::slice::from_ref(&ext_asm),
        CompileOptions {
            code_origin: 0x0100,
            ram_base: 0x6000,
            overlay_load_align: 256,
            ..CompileOptions::release()
        },
    )
    .expect("probe link");
    let res_end = 0x0100u16 + probe_out.resident_bin.len() as u16;
    // Place MainRam end so primary budget is around 512 B (2 * 256 B), straddling the
    // 256 B alignment step across +/- 24 B in 4 B increments.
    let boundary_end = res_end + 511;
    for delta in (-24i32..=24i32).step_by(4) {
        let end_addr = (boundary_end as i32 + delta) as u16;
        let src = build_src(end_addr);
        let prog = aun_front::compile_str(0, &src).expect("issue #132 source should compile");
        let out = aun_z80::compile_z80_with_external_asms(
            &prog,
            std::slice::from_ref(&ext_asm),
            CompileOptions {
                code_origin: 0x0100,
                ram_base: 0x6000,
                overlay_load_align: 256,
                ..CompileOptions::release()
            },
        )
        .unwrap_or_else(|e| {
            panic!("issue #132 failed at MainRam end 0x{end_addr:04X} (delta={delta}):\n{e}")
        });
        for ovl in &out.overlays {
            assert!(
                ovl.origin <= ovl.budget_end
                    && ovl.aligned_size <= (ovl.budget_end - ovl.origin) as usize + 1,
                "overlay {} in {} exceeded budget at MainRam end 0x{end_addr:04X}",
                ovl.state_name,
                ovl.space_name
            );
        }
    }
}

#[test]
fn issue803_overlay_calls_resident_private_jp_thunk() {
    let src = r#"
target t : z80 {
    space MainRam @ 0x0100..0x3FFF;
    stack MainStack @ 0xBF00..0xBFFF;
    on_swap(ops: &const [LoadOp]) => swap(ops);
}

fn swap(ops: &const [LoadOp]) { let _n: u16 = ops.len(); }

static mut RES_MUL: i16 = 0i16;
static mut OVL_MUL: i16 = 0i16;
static mut OVL_WRAP: u16 = 0u16;

#[fixed_rounding(trunc)]
#[inline(never)]
fn fmul_q88(a: i16, b: i16) -> i16 {
    (q8_8::from_raw(a) *% q8_8::from_raw(b)).raw()
}

#[inline(never)]
fn add_impl(a: u16, b: u16) -> u16 {
    a +% b +% 1u16
}

#[inline(never)]
fn add_wrap(a: u16, b: u16) -> u16 {
    add_impl(a, b)
}

impl M::A {
    #[inline(never)]
    fn ovl_compute(x: i16, y: i16) {
        OVL_MUL = fmul_q88(x, y);
        OVL_WRAP = add_wrap(x as u16, y as u16);
    }
}

machine M {
    #[swap_boundary]
    state A;
    #[swap_boundary]
    state B;
    transitions { A -> B; B -> A; }
    on A {
        fn step(&mut self, x: i16, y: i16) {
            ovl_compute(x, y);
        }
    }
    on B {
        fn step(&mut self, _x: i16, _y: i16) {}
    }
    initial A;
}

static mut G_M: M = M::new();

pub fn main() {
    RES_MUL = fmul_q88(0x0140i16, 0x0080i16);
    OVL_WRAP = add_wrap(10u16, 20u16);
    G_M.step(0x0200i16, 0x00C0i16);
}
"#;
    let prog = aun_front::compile_str(0, src).expect("front #803");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("z80 #803: overlay calling Resident private single-jp thunks must link");

    // Verify overlay blob directly calls `__aun_mulfix_s16_trunc` instead of `fmul_q88`.
    assert!(
        !out.overlays.is_empty(),
        "expected at least one overlay blob"
    );
    let ovl_a = out
        .overlays
        .iter()
        .find(|o| o.state_name == "A" || o.state_name == "M::A")
        .unwrap_or_else(|| {
            panic!(
                "M::A overlay not found; available: {:?}",
                out.overlays
                    .iter()
                    .map(|o| &o.state_name)
                    .collect::<Vec<_>>()
            )
        });
    assert!(
        ovl_a.asm_listing.contains("__aun_mulfix_s16_trunc")
            && !ovl_a.asm_listing.contains("call fmul_q88")
            && !ovl_a.asm_listing.contains("jp fmul_q88"),
        "issue #803: M::A overlay should bypass Resident `fmul_q88` thunk directly to `__aun_mulfix_s16_trunc`:\n{}",
        ovl_a.asm_listing
    );

    // Load Resident + M::A overlay into Z80 RAM and execute `main`.
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.ram[ovl_a.origin as usize..ovl_a.origin as usize + ovl_a.bin.len()]
        .copy_from_slice(&ovl_a.bin);
    cpu.call(&mut hal, out.symbols["__aun_start"], 0, 500_000);
    let read_i16 = |sym: &str| {
        let a = out.symbols[sym] as usize;
        i16::from_le_bytes([cpu.ram[a], cpu.ram[a + 1]])
    };
    let read_u16 = |sym: &str| {
        let a = out.symbols[sym] as usize;
        u16::from_le_bytes([cpu.ram[a], cpu.ram[a + 1]])
    };
    assert_eq!(read_i16("RES_MUL"), 0x00A0);
    assert_eq!(read_i16("OVL_MUL"), 0x0180);
    assert_eq!(read_u16("OVL_WRAP"), 0x0200 + 0x00C0 + 1);
}

#[test]
fn issue968_post_clone_overlay_helpers_specialize_and_inline_per_boundary() {
    let src = r#"
target ovl968 : z80 {
    space MainRam : flat @ 0x0100..0xBFFF;
    stack MainStack @ 0xBE00..0xBFFF;
    on_swap(ops: &const [LoadOp]) => app_swap(ops);
}

fn app_swap(ops: &const [LoadOp]) {
    let _ = ops.len();
}

struct PinState {
    cap: u8,
    cnt: u8,
}

static mut S4_PIN: PinState;
static mut S5_PIN: PinState;
const S4_LUT: [u8; 4] = [2u8, 4u8, 6u8, 8u8];
const S5_LUT: [u8; 6] = [1u8, 3u8, 5u8, 7u8, 9u8, 11u8];

// Unowned multi-boundary helper (#848): called from 2 sites in Stage4 with (S4_PIN, S4_LUT, 5)
// and 2 sites in Stage5 with (S5_PIN, S5_LUT, 8). After cloning, each clone should specialize
// away its invariant static ref, LUT slice ptr/len, and constant max_cnt!
#[inline(never)]
fn apply_pin_cap(p: &mut PinState, lut: &const [u8], max_cnt: u8, idx: u8) -> u8 {
    let i: u8 = if idx < (lut.len() as u8) { idx } else { (lut.len() as u8) -% 1u8 };
    let v: u8 = lut[i];
    p.cap = v;
    p.cnt = if p.cnt < max_cnt { p.cnt +% 1u8 } else { max_cnt };
    p.cap +% p.cnt
}

// Unowned single-caller-per-boundary helper: 1 site in Stage4, 1 site in Stage5 ->
// after cloning, each boundary clone has call_count == 1 and should inline into its caller!
fn single_caller_ramp(lut: &const [u8], bias: u8, idx: u8) -> u8 {
    let mut sum: u8 = bias;
    for k in 0u8..(lut.len() as u8) {
        if k <= idx {
            sum = sum +% lut[k];
        }
    }
    sum
}

#[dispatch(patchable)]
machine Game {
    state Boot;
    #[swap_boundary]
    state Stage4;
    #[swap_boundary]
    state Stage5;
    initial Boot;
    transitions {
        Boot -> Stage4 | Stage5;
        Stage4 -> Stage5;
    }
    on Boot {
        fn run(&mut self, idx: u8) -> u8 { idx }
    }
    on Stage4 {
        fn run(&mut self, idx: u8) -> u8 {
            let a: u8 = apply_pin_cap(&mut S4_PIN, &S4_LUT, 5u8, idx);
            let b: u8 = apply_pin_cap(&mut S4_PIN, &S4_LUT, 5u8, idx +% 1u8);
            let c: u8 = single_caller_ramp(&S4_LUT, 10u8, idx);
            a +% b +% c
        }
    }
    on Stage5 {
        fn run(&mut self, idx: u8) -> u8 {
            let a: u8 = apply_pin_cap(&mut S5_PIN, &S5_LUT, 8u8, idx);
            let b: u8 = apply_pin_cap(&mut S5_PIN, &S5_LUT, 8u8, idx +% 1u8);
            let c: u8 = single_caller_ramp(&S5_LUT, 20u8, idx);
            a +% b +% c
        }
    }
}

static mut G: Game = Game::Boot;

pub fn main() -> u8 {
    S4_PIN.cnt = 0u8;
    G.transit(Stage4);
    let r4: u8 = G.run(1u8);
    // Stage4: a: idx=1 -> lut[1]=4, cnt=1 -> 5; b: idx=2 -> lut[2]=6, cnt=2 -> 8;
    // ramp: bias=10 + lut[0](2) + lut[1](4) = 16 -> r4 = 5 + 8 + 16 = 29
    S5_PIN.cnt = 0u8;
    G.transit(Stage5);
    let r5: u8 = G.run(2u8);
    // Stage5: a: idx=2 -> lut[2]=5, cnt=1 -> 6; b: idx=3 -> lut[3]=7, cnt=2 -> 9;
    // ramp: bias=20 + lut[0](1) + lut[1](3) + lut[2](5) = 29 -> r5 = 6 + 9 + 29 = 44
    r4 +% r5 // 73
}
"#;
    let mut prog = aun_front::compile_str(0, src).expect("front #968");
    prog.opt_goal = aun_ir::OptGoal::Size;
    let prepared = aun_ir::pipeline::prepare(
        &prog,
        aun_ir::TargetArch::Z80,
        &aun_ir::pipeline::PrepareOptions::from_checks(
            true, false, false, false, false, false, false,
        ),
    );
    let opt = prepared.as_program();

    // 1. `single_caller_ramp` clones should be single-caller inlined into Stage4 and Stage5!
    let live_ramp_clones: Vec<_> = opt
        .functions
        .iter()
        .filter(|f| f.name.starts_with("single_caller_ramp__ovlclone_") && !f.blocks.is_empty())
        .collect();
    assert!(
        live_ramp_clones.is_empty(),
        "issue #968: single-caller __ovlclone_ helper must inline into each overlay boundary, left: {:?}",
        live_ramp_clones.iter().map(|f| &f.name).collect::<Vec<_>>()
    );

    // 2. `apply_pin_cap` clones (#[inline(never)]) should specialize away all 4 invariant
    // params (p, lut.ptr, lut.len, max_cnt), leaving ONLY the runtime `idx` parameter!
    let pin_clones: Vec<_> = opt
        .functions
        .iter()
        .filter(|f| f.name.starts_with("apply_pin_cap__ovlclone_") && !f.blocks.is_empty())
        .collect();
    assert_eq!(
        pin_clones.len(),
        2,
        "issue #968: expected 2 boundary clones of apply_pin_cap"
    );
    for clone in &pin_clones {
        assert_eq!(
            clone.param_count, 1,
            "issue #968: {} should specialize away invariant ref/slice/const params leaving only `idx` (1 param), got {}",
            clone.name, clone.param_count
        );
    }

    // 3. Full Z80 compilation + overlay assembly must succeed cleanly.
    let out = aun_z80::compile_z80_with_options(
        &prog,
        &[],
        CompileOptions {
            code_origin: 0x0100,
            ram_base: 0x8000,
            ..CompileOptions::release()
        },
    )
    .expect("z80 #968");
    assert!(
        !out.asm_listing.contains("apply_pin_cap:"),
        "issue #968: Resident must not retain original unowned apply_pin_cap"
    );
}

#[test]
fn z80_e2e_issue66_bndry256_gap_backfill_minimizes_padding() {
    let make_src = |extra_pad_bytes: usize| {
        let mut s = String::from(
            r#"
        extern "asm" {
            fn lut_read(idx: u8 in A) -> u8 in A clobbers(AF, HL);
        }

        const T1: [u8; 71] = [1u8; 71];
        const T2: [u8; 53] = [2u8; 53];
        const T3: [u8; 37] = [3u8; 37];
        const T4: [u8; 29] = [4u8; 29];
        const T5: [u8; 19] = [5u8; 19];
        const T6: [u8; 13] = [6u8; 13];
        const T7: [u8; 7] = [7u8; 7];
        const T8: [u8; 3] = [8u8; 3];
"#,
        );
        if extra_pad_bytes > 0 {
            s.push_str(&format!(
                "        const EXTRA: [u8; {extra_pad_bytes}] = [9u8; {extra_pad_bytes}];\n"
            ));
        }
        s.push_str(
            r#"
        pub fn helper_a(x: u8) -> u8 {
            T1[x as u16] +% T2[x as u16] +% T3[x as u16] +% T4[x as u16]
        }

        pub fn helper_b(x: u8) -> u8 {
            T5[x as u16] +% T6[x as u16] +% T7[x as u16] +% T8[x as u16]
        }

        pub fn main() -> u16 {
            let mut acc: u16 = 0u16;
            acc = acc +% (helper_a(1u8) as u16);
            acc = acc +% (helper_b(1u8) as u16);
            acc = acc +% (lut_read(0u8) as u16);
            acc = acc +% (lut_read(5u8) as u16);
            acc = acc +% (lut_read(255u8) as u16);
"#,
        );
        if extra_pad_bytes > 0 {
            s.push_str("            acc = acc +% (EXTRA[0] as u16);\n");
        }
        s.push_str(
            r#"            acc
        }
"#,
        );
        s
    };

    let mut lut_src = String::from(
        r#"
        .area _CODE
        .globl lut_read
        .globl _aligned_lut
        .bndry 256
    _aligned_lut:
"#,
    );
    for row in 0..16 {
        let vals: Vec<String> = (0..16)
            .map(|c| format!("0x{:02X}", ((row * 16 + c) & 0xFF) as u8))
            .collect();
        lut_src.push_str(&format!("        .db {}\n", vals.join(", ")));
    }
    lut_src.push_str(
        r#"    lut_read:
        ld h, #>_aligned_lut
        ld l, a
        ld a, (hl)
        ret
"#,
    );

    let ext = vec![aun_z80::ExternalAsm {
        name: "lut256.s".to_string(),
        source: lut_src,
        owner_state: None,
        is_startup: false,
    }];

    // Compile base version and +1B / +17B / +64B versions to verify smooth growth (no +256B jump!).
    let mut sizes = Vec::new();
    for extra in [0usize, 1, 17, 64] {
        let src = make_src(extra);
        let prog = aun_front::compile_str(0, &src).expect("front");
        let out = aun_z80::compile_z80_with_external_asms(&prog, &ext, CompileOptions::release())
            .expect("compile_z80_with_external_asms");

        let lut_addr = out.symbols["_aligned_lut"];
        assert_eq!(
            lut_addr & 0x00FF,
            0,
            "_aligned_lut must remain 256B-aligned (got 0x{lut_addr:04X})"
        );
        // Backfilling should place _aligned_lut at 0x0200 (after filling the 0x0106..0x0200 gap
        // with relocatable Aun chunks), NOT after all code!
        assert_eq!(
            lut_addr, 0x0200,
            "expected gap-backfilling to place _aligned_lut at 0x0200, got 0x{lut_addr:04X}"
        );
        sizes.push(out.resident_bin.len());

        // Execute on Z80 emulator and verify runtime correctness!
        let mut cpu = Z80::new();
        let mut hal = MockHal::default();
        cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
            .copy_from_slice(&out.resident_bin);
        cpu.sp = 0xF000;
        cpu.write8(0xFFFF, 0x76);
        cpu.push16(0xFFFF);
        cpu.pc = out.code_origin;
        cpu.halted = false;
        while !cpu.halted {
            assert!(cpu.steps < 50_000, "Z80 timeout on #66 (extra={extra})");
            cpu.step(&mut hal);
        }
        assert_eq!(cpu.sp, 0xF000);
        // helper_a = 1+2+3+4 = 10, helper_b = 5+6+7+8 = 26, lut(0)+lut(5)+lut(255) = 0+5+255 = 260
        // base = 296; with EXTRA[0]=9 => 305
        let expected = if extra == 0 { 296 } else { 305 };
        assert_eq!(cpu.hl(), expected);
    }

    // Adding 1 byte of data (+small load in main) must NEVER cause a +256B boundary jump!
    let delta_1 = sizes[1].abs_diff(sizes[0]);
    assert!(
        delta_1 < 32,
        "expected smooth size growth when adding 1B of data (no +256B jump), got sizes={sizes:?}"
    );
    let delta_64 = sizes[3].abs_diff(sizes[0]);
    assert!(
        delta_64 < 96,
        "expected smooth size growth when adding 64B of data, got sizes={sizes:?}"
    );
}

#[test]
fn z80_e2e_gap_backfill_works_after_a_startup_that_uses_org() {
    let make_src = |extra_pad_bytes: usize| {
        let mut s = String::from(
            r#"
        extern "asm" {
            fn lut_read(idx: u8 in A) -> u8 in A clobbers(AF, HL);
        }

        const T1: [u8; 71] = [1u8; 71];
        const T2: [u8; 53] = [2u8; 53];
        const T3: [u8; 37] = [3u8; 37];
        const T4: [u8; 29] = [4u8; 29];
        const T5: [u8; 19] = [5u8; 19];
        const T6: [u8; 13] = [6u8; 13];
        const T7: [u8; 7] = [7u8; 7];
        const T8: [u8; 3] = [8u8; 3];
"#,
        );
        if extra_pad_bytes > 0 {
            s.push_str(&format!(
                "        const EXTRA: [u8; {extra_pad_bytes}] = [9u8; {extra_pad_bytes}];\n"
            ));
        }
        s.push_str(
            r#"
        pub fn helper_a(x: u8) -> u8 {
            T1[x as u16] +% T2[x as u16] +% T3[x as u16] +% T4[x as u16]
        }

        pub fn helper_b(x: u8) -> u8 {
            T5[x as u16] +% T6[x as u16] +% T7[x as u16] +% T8[x as u16]
        }

        pub fn main() -> u16 {
            let mut acc: u16 = 0u16;
            acc = acc +% (helper_a(1u8) as u16);
            acc = acc +% (helper_b(1u8) as u16);
            acc = acc +% (lut_read(0u8) as u16);
            acc = acc +% (lut_read(5u8) as u16);
            acc = acc +% (lut_read(255u8) as u16);
"#,
        );
        if extra_pad_bytes > 0 {
            s.push_str("            acc = acc +% (EXTRA[0] as u16);\n");
        }
        s.push_str(
            r#"            acc
        }
"#,
        );
        s
    };

    let mut lut_src = String::from(
        r#"
        .area _CODE
        .globl lut_read
        .globl _aligned_lut
        .bndry 256
    _aligned_lut:
"#,
    );
    for row in 0..16 {
        let vals: Vec<String> = (0..16)
            .map(|c| format!("0x{:02X}", ((row * 16 + c) & 0xFF) as u8))
            .collect();
        lut_src.push_str(&format!("        .db {}\n", vals.join(", ")));
    }
    lut_src.push_str(
        r#"    lut_read:
        ld h, #>_aligned_lut
        ld l, a
        ld a, (hl)
        ret
"#,
    );

    let crt0 = r#"
        .globl _vectors
        .area _HEADER (ABS)
        .org 0x0100
    _start:
        jp _boot
        .org 0x0200
    _vectors:
        .dw 0, 0, 0, 0, 0, 0, 0, 0
        .area _CODE
    _boot:
        call __aun_startup_init
        jp main
"#;

    let ext = vec![
        aun_z80::ExternalAsm {
            name: "crt0.s".to_string(),
            source: crt0.to_string(),
            owner_state: None,
            is_startup: true,
        },
        aun_z80::ExternalAsm {
            name: "lut256.s".to_string(),
            source: lut_src,
            owner_state: None,
            is_startup: false,
        },
    ];

    // Compile base version and +1B / +17B / +64B versions to verify smooth growth (no +256B jump!).
    let mut sizes = Vec::new();
    for extra in [0usize, 1, 17, 64] {
        let src = make_src(extra);
        let prog = aun_front::compile_str(0, &src).expect("front");
        let out = aun_z80::compile_z80_with_external_asms(&prog, &ext, CompileOptions::release())
            .expect("compile_z80_with_external_asms");

        let lut_addr = out.symbols["_aligned_lut"];
        assert_eq!(
            lut_addr & 0x00FF,
            0,
            "_aligned_lut must remain 256B-aligned (got 0x{lut_addr:04X})"
        );
        // The startup ends past the vector table at 0x0210; relocatable chunks fill the rest of
        // that page, so the table lands on the very next boundary.
        assert_eq!(out.symbols["_vectors"], 0x0200);
        assert_eq!(
            lut_addr, 0x0300,
            "expected gap-backfilling to place _aligned_lut at 0x0300, got 0x{lut_addr:04X}"
        );
        sizes.push(out.resident_bin.len());

        // Execute on Z80 emulator and verify runtime correctness!
        let mut cpu = Z80::new();
        let mut hal = MockHal::default();
        cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
            .copy_from_slice(&out.resident_bin);
        cpu.sp = 0xF000;
        cpu.write8(0xFFFF, 0x76);
        cpu.push16(0xFFFF);
        cpu.pc = out.code_origin;
        cpu.halted = false;
        while !cpu.halted {
            assert!(
                cpu.steps < 50_000,
                "Z80 timeout with org startup (extra={extra})"
            );
            cpu.step(&mut hal);
        }
        assert_eq!(cpu.sp, 0xF000);
        // helper_a = 1+2+3+4 = 10, helper_b = 5+6+7+8 = 26, lut(0)+lut(5)+lut(255) = 0+5+255 = 260
        // base = 296; with EXTRA[0]=9 => 305
        let expected = if extra == 0 { 296 } else { 305 };
        assert_eq!(cpu.hl(), expected);
    }

    // Adding 1 byte of data (+small load in main) must NEVER cause a +256B boundary jump!
    let delta_1 = sizes[1].abs_diff(sizes[0]);
    assert!(
        delta_1 < 32,
        "expected smooth size growth when adding 1B of data (no +256B jump), got sizes={sizes:?}"
    );
    let delta_64 = sizes[3].abs_diff(sizes[0]);
    assert!(
        delta_64 < 96,
        "expected smooth size growth when adding 64B of data, got sizes={sizes:?}"
    );
}

#[test]
fn z80_e2e_issue75_overlay_ptr_in_ix_abi() {
    let src = r#"
        target ovl_ix : z80 {
            space MainRam : flat @ 0x0100..0xBFFF;
            stack MainStack @ 0xBF00..0xBFFF;
            on_swap(ops: &const [LoadOp]) => copy_swap(ops);
        }

        struct Ball {
            x: i16,
            y: i16,
            vx: i16,
            vy: i16,
            flags: u8,
            pad: [u8; 24],
        }
        static mut BALLS: [Ball; 3] = [Ball { x: 0i16, y: 0i16, vx: 0i16, vy: 0i16, flags: 0u8, pad: [0u8; 24] }; 3];

        fn copy_swap(ops: &const [LoadOp]) {
            let _ = ops.len();
        }

        #[inline(never)]
        fn resident_bump(bi: u16) -> i16 {
            BALLS[bi].x = BALLS[bi].x +% BALLS[bi].vx;
            BALLS[bi].y = BALLS[bi].y +% BALLS[bi].vy;
            BALLS[bi].x +% BALLS[bi].y
        }

        #[inline(never)]
        fn stage1_check_target(bi: u16) -> i16 {
            BALLS[bi].vx = BALLS[bi].vx +% 1i16;
            BALLS[bi].vy = BALLS[bi].vy +% 2i16;
            BALLS[bi].x +% BALLS[bi].vx +% BALLS[bi].vy
        }

        #[inline(never)]
        fn stage1_driver(bi: u16) -> i16 {
            let a: i16 = stage1_check_target(bi);
            let b: i16 = resident_bump(bi);
            BALLS[bi].x = BALLS[bi].x +% 1i16;
            a +% b
        }

        machine Game {
            state Idle;
            #[swap_boundary]
            state Stage1;
            transitions {
                Idle -> Stage1;
                Stage1 -> Idle;
            }
            on Idle {}
            on Stage1 {
                fn step_ball(&mut self, bi: u16) -> i16 {
                    stage1_driver(bi)
                }
            }
        }
        static mut G: Game = Game::Idle;

        pub fn init_ball(bi: u16, x: i16, y: i16, vx: i16, vy: i16) {
            BALLS[bi].x = x;
            BALLS[bi].y = y;
            BALLS[bi].vx = vx;
            BALLS[bi].vy = vy;
        }

        pub fn resident_use(bi: u16) -> i16 {
            resident_bump(bi)
        }

        pub fn run_step(bi: u16) -> i16 {
            G.transit(Stage1);
            G.step_ball(bi)
        }
    "#;

    let prog = aun_front::compile_str(0, src).expect("front");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("z80 release");
    let ovl = out
        .overlays
        .iter()
        .find(|o| o.state_name.contains("Stage1"))
        .expect("Stage1 overlay");
    // Overlay caller `step_ball` has `IX = &BALLS[bi]` (via static-elem hoisting or forwarding):
    // both overlay->resident (`resident_bump__ix`) and same-overlay (`stage1_check_target`)
    // must receive `IX` directly without recomputing `bi * 33`.
    assert!(
        ovl.asm_listing.contains("call resident_bump__ix"),
        "overlay should call resident_bump__ix:\nRES:\n{}\nOVL:\n{}",
        out.asm_listing,
        ovl.asm_listing
    );
    let check_body = ovl
        .asm_listing
        .split("stage1_check_target:")
        .nth(1)
        .unwrap_or("")
        .split("\n\n")
        .next()
        .unwrap_or("");
    assert!(
        !check_body.contains("push ix") && !check_body.contains("add a, a"),
        "same-overlay private stage1_check_target should use direct IX-only fast ABI:\n{}",
        ovl.asm_listing
    );
}

#[test]
fn z80_e2e_issue152_secondary_overlay_origin_excludes_sibling_state_buffers() {
    // #152: Mutually exclusive sibling states with differently sized state_buffers in a
    // shared secondary space must compute each state's secondary overlay origin from only
    // the globals simultaneously live with that state (not the global max across siblings).
    let src = r#"
        target pc88_i152 : z80 {
            space MainRam : flat @ 0x0100..0x03FF;
            space HighMainRam : flat @ 0xC000..0xEFFF;
            stack MainStack @ 0xBF00..0xBFFF;
            on_swap(ops: &const [LoadOp]) => noop_swap(ops);
        }

        fn noop_swap(ops: &const [LoadOp]) {
            let _ = ops.len();
        }

        const BIG_LUT: [u8; 768] = [42u8; 768];

        machine Game {
            state Play {
                #[swap_boundary]
                state Stage1 {
                    #[space(HighMainRam)]
                    static mut ANIM_PACK: [u8; 6656];
                }
                #[swap_boundary(MainRam, HighMainRam)]
                state Stage5A {
                    #[space(HighMainRam)]
                    static mut ANIM_PACK: [u8; 2560];
                }
                initial Stage1;
            }
            initial Play;

            on Play::Stage1 {
                fn tick(&mut self) -> u8 {
                    ANIM_PACK[0u16] = 1u8;
                    ANIM_PACK[0u16]
                }
            }

            on Play::Stage5A {
                fn tick(&mut self) -> u8 {
                    ANIM_PACK[0u16] = BIG_LUT[ANIM_PACK[1u16] as u16];
                    ANIM_PACK[0u16]
                }
            }
        }

        static mut G: Game;

        pub fn main_entry() -> u8 {
            G.transit(Play::Stage5A);
            G.tick()
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("compile_z80");
    let sec_blob = out
        .overlays
        .iter()
        .find(|b| b.state_name.contains("Stage5A") && b.space_name == "HighMainRam")
        .expect("Stage5A should spill into HighMainRam");
    assert_eq!(
        sec_blob.origin, 0xCA00,
        "Stage5A secondary overlay should start right after Stage5A::ANIM_PACK (0xC000 + 2560 = 0xCA00), not after sibling Stage1::ANIM_PACK (0xDA00); got 0x{:04X}",
        sec_blob.origin
    );
}

#[test]
fn z80_e2e_issue161_size_goal_shares_resident_memzero_across_overlays() {
    let src = r#"
        struct BigState {
            flag: u8 = 0u8,
            buf: [u8; 24],
            tail: u8 = 0u8,
        }
        static mut A_STATE: BigState;
        static mut B_STATE: BigState;
        static mut C_STATE: BigState;

        pub fn reset_a(v: u8) {
            A_STATE = BigState { flag: v, .. };
        }
        pub fn reset_b(v: u8) {
            B_STATE = BigState { flag: v, .. };
        }
        pub fn reset_c(v: u8) {
            C_STATE = BigState { flag: v, .. };
        }
        pub fn check() -> u8 {
            A_STATE.flag +% A_STATE.buf[12] +% B_STATE.flag +% B_STATE.buf[23] +% C_STATE.flag +% C_STATE.tail
        }
    "#;
    let mut prog_size = aun_front::compile_str(0, src).expect("front");
    prog_size.opt_goal = aun_ir::OptGoal::Size;
    let out_size = aun_z80::compile_z80_with_options(&prog_size, &[], CompileOptions::release())
        .expect("z80 size");

    let mut prog_speed = aun_front::compile_str(0, src).expect("front speed");
    prog_speed.opt_goal = aun_ir::OptGoal::Speed;
    let out_speed = aun_z80::compile_z80_with_options(&prog_speed, &[], CompileOptions::release())
        .expect("z80 speed");

    assert!(
        out_size.asm_listing.contains("__aun_memzero8"),
        "OptGoal::Size with 3 reset sites should emit shared __aun_memzero8:\n{}",
        out_size.asm_listing
    );
    assert!(
        !out_speed.asm_listing.contains("__aun_memzero8"),
        "OptGoal::Speed should keep inline ldir:\n{}",
        out_speed.asm_listing
    );
    assert!(
        out_size.resident_bin.len() <= out_speed.resident_bin.len(),
        "size mode ({} B) should be <= speed mode ({} B)",
        out_size.resident_bin.len(),
        out_speed.resident_bin.len()
    );

    // Execute on Z80 emulator: pre-fill RAM with 0xFF and verify all 3 resets zero the padding.
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out_size.code_origin as usize
        ..out_size.code_origin as usize + out_size.resident_bin.len()]
        .copy_from_slice(&out_size.resident_bin);
    for sym in ["A_STATE", "B_STATE", "C_STATE"] {
        let addr = out_size.symbols[sym] as usize;
        for b in &mut cpu.ram[addr..addr + 26] {
            *b = 0xFF;
        }
    }
    cpu.a = 3;
    cpu.call(&mut hal, out_size.symbols["reset_a"], 0, 20_000);
    cpu.a = 5;
    cpu.call(&mut hal, out_size.symbols["reset_b"], 0, 20_000);
    cpu.a = 7;
    cpu.call(&mut hal, out_size.symbols["reset_c"], 0, 20_000);
    cpu.call(&mut hal, out_size.symbols["check"], 0, 20_000);
    assert_eq!(cpu.a, 15);
}

#[test]
fn z80_e2e_issue179_overlay_pub_fn_called_only_from_linked_asm() {
    let ext_src = r#"
        .area _CODE
        .globl _a_step
_a_step::
        ld a, #1
        jp _a_on_hit
"#;
    {
        let extra_attr = "#[export(\"_a_on_hit\")]";
        let src = format!(
            r#"
            target t : z80 {{
                space MainRam @ 0x0100..0xBFFF;
                stack MainStack @ 0xBF80..0xBFFF;
                on_swap(ops: &const [LoadOp]) => swap(ops);
            }}
            fn swap(ops: &const [LoadOp]) {{ let _n: u16 = ops.len(); }}
            static mut HITS: u8 = 0u8;
            impl M::A {{
                #[no_callback]
                extern "asm" {{
                    fn _a_step() clobbers(A, B, C, D, E, H, L, F);
                }}
                fn a_helper() {{ HITS = HITS +% 1u8; }}
                {extra_attr}
                fn a_on_hit(k: u8) {{
                    HITS = HITS +% k;
                    a_helper();
                }}
            }}
            machine M {{
                #[swap_boundary]
                state A;
                #[swap_boundary]
                state B;
                transitions {{ A -> B; B -> A; }}
                on A {{ fn step(&mut self) {{ _a_step(); }} }}
                on B {{ fn step(&mut self) {{}} }}
                initial A;
            }}
            static mut G_M: M = M::new();
            pub fn main() {{
                loop {{ G_M.step(); }}
            }}
        "#
        );
        let mut prog = aun_front::compile_str(0, &src).expect("front compile #179");
        let ext_syms: std::collections::HashSet<String> = ext_src
            .split(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
            .filter(|s| !s.is_empty() && !s.as_bytes()[0].is_ascii_digit())
            .map(str::to_string)
            .collect();
        let elim = aun_ir::opt::eliminate_dead_whole_program_bin(&mut prog, &ext_syms, None);
        assert!(
            !elim.iter().any(|e| e.name == "a_on_hit"),
            "issue #179 ({extra_attr}): a_on_hit must not be eliminated by DCE: {elim:?}"
        );
        let ext = aun_z80::ExternalAsm {
            name: "a.s".to_string(),
            source: ext_src.to_string(),
            owner_state: Some("M::A".to_string()),
            is_startup: false,
        };
        let out = aun_z80::compile_z80_with_external_asms(&prog, &[ext], CompileOptions::release())
            .unwrap_or_else(|e| panic!("issue #179 ({extra_attr}) compile failed: {e}"));
        assert!(
            !out.symbols.contains_key("a_on_hit"),
            "issue #179 ({extra_attr}): #[overlay(M::A)] a_on_hit must be placed in M::A overlay, not Resident"
        );
    }
}

#[test]
fn z80_e2e_issue180_multi_space_spilled_fn_calls_primary_overlay_asm() {
    // Primary space `MainRam` is tightly sized so `enter_stage_asm` (which calls
    // `[overlay_asm]` symbol `_stage5a_phys_enter` residing in primary `MainRam`)
    // spills into secondary space `HighMainRam`.
    let src = r#"
        target t : z80 {
            space MainRam @ 0x0100..0x0228;
            space HighMainRam @ 0xD000..0xDFFF;
            stack MainStack @ 0xBF80..0xBFFF;
            on_swap(ops: &const [LoadOp]) => swap(ops);
        }
        fn swap(ops: &const [LoadOp]) { let _n: u16 = ops.len(); }

        static mut ACC: u8 = 0u8;

        impl Game::Stage5A {
            #[no_callback]
            extern "asm" {
                fn _stage5a_phys_enter() clobbers(A, H, L);
            }

            #[inline(never)]
            fn big_stage5a_helper(x: u8) -> u8 {
                _stage5a_phys_enter();
                let mut a: u8 = x +% 1u8;
            a = a +% 2u8;
            a = a +% 3u8;
            a = a +% 4u8;
            a = a +% 5u8;
            a = a +% 6u8;
            a = a +% 7u8;
            a = a +% 8u8;
            ACC = ACC +% a;
            a
        }
        }

        machine Game {
            #[swap_boundary(MainRam, HighMainRam)]
            state Stage5A;
            #[swap_boundary(MainRam, HighMainRam)]
            state Stage5B;
            transitions { Stage5A -> Stage5B; Stage5B -> Stage5A; }
            on Stage5A {
                fn enter_stage_asm(&mut self) {
                    _stage5a_phys_enter();
                    let _r: u8 = big_stage5a_helper(1u8);
                }
            }
            on Stage5B {
                fn enter_stage_asm(&mut self) {}
            }
            initial Stage5A;
        }

        static mut G_GAME: Game = Game::new();

        pub fn main() {
            loop { G_GAME.enter_stage_asm(); }
        }
    "#;
    // Pad the `[overlay_asm]` in `MainRam` so `MainRam` cannot hold both the `.s`
    // and `big_stage5a_helper`, forcing `big_stage5a_helper` (which calls `_stage5a_phys_enter`)
    // to spill into `HighMainRam`.
    let mut ext_src = String::from(
        "        .area _CODE\n        .globl _stage5a_phys_enter\n_stage5a_phys_enter::\n",
    );
    for _ in 0..240 {
        ext_src.push_str("        nop\n");
    }
    ext_src.push_str("        ret\n");

    let prog = aun_front::compile_str(0, src).expect("front compile #180");
    let ext = aun_z80::ExternalAsm {
        name: "stage5a_phys.s".to_string(),
        source: ext_src,
        owner_state: Some("Game::Stage5A".to_string()),
        is_startup: false,
    };
    let out = aun_z80::compile_z80_with_external_asms(
        &prog,
        &[ext],
        CompileOptions {
            ram_base: 0xC000,
            ..CompileOptions::release()
        },
    )
    .expect("issue #180: multi-space spilled fn calling primary [overlay_asm] must link cleanly");
    assert!(
        out.overlays
            .iter()
            .any(|ov| ov.space_name == "HighMainRam" && !ov.bin.is_empty()),
        "expected Stage5A to spill at least one fn into HighMainRam"
    );
}

#[test]
fn z80_e2e_issue179_probe_blob_emits_overlay_pub_fn_aliases() {
    // Regression for reopened #179: when a machine has a multi-space sibling state
    // (`#[swap_boundary(MainRam, HighMainRam)]`), `probe_blob` assembles overlay blobs
    // during multi-space spill sizing and must inject `ovl_fn_aliases` (`_name` and
    // `#[export]`) before assembling `[overlay_asm]`.
    let src = r#"
        target t : z80 {
            space MainRam     @ 0x0100..0x0600;
            space HighMainRam @ 0xD800..0xDFFF;
            stack MainStack   @ 0xBF80..0xBFFF;
            on_swap(ops: &const [LoadOp]) => swap(ops);
        }
        fn swap(ops: &const [LoadOp]) { let _n: u16 = ops.len(); }
        static mut HITS: u8 = 0u8;

        impl Game::Play::Stage1 {
            #[no_callback]
            extern "asm" {
                fn _s1_step() clobbers(A, B, C, D, E, H, L, F);
            }

            #[export("_stage1_asm_on_target_hit")]
            fn stage1_asm_on_target_hit(v: u8) {
                HITS = HITS +% v;
            }

            #[export("_stage1_exp_hit")]
            fn stage1_exp_hit_impl(v: u8) {
                HITS = HITS +% v;
            }
        }

        machine Game {
            state Boot;
            state Play {
                #[swap_boundary]
                state Stage1;
                #[swap_boundary(MainRam, HighMainRam)]
                state Stage5A;
            }
            transitions {
                Boot -> Play::Stage1;
                Boot -> Play::Stage5A;
                Play::Stage1 -> Play::Stage5A;
            }
            on Boot {
                fn go(&mut self) { transit Play::Stage1; }
                fn go5a(&mut self) { transit Play::Stage5A; }
                fn tick(&mut self) {}
            }
            on Play::Stage1 {
                fn go(&mut self) {}
                fn go5a(&mut self) { transit Play::Stage5A; }
                fn tick(&mut self) { unsafe { _s1_step(); } }
            }
            on Play::Stage5A {
                fn go(&mut self) {}
                fn go5a(&mut self) {}
                fn tick(&mut self) { HITS = HITS +% 1u8; }
            }
        }

        static mut G: Game = Game::Boot;
        pub fn main() -> u8 {
            G.go();
            G.tick();
            G.go5a();
            G.tick();
            HITS
        }
    "#;
    let ext = aun_z80::ExternalAsm {
        name: "stage1_phys.s".to_string(),
        source: r#"
            .area _CODE
            .globl _s1_step
        _s1_step::
            ld a, #3
            call _stage1_asm_on_target_hit
            ld a, #4
            jp _stage1_exp_hit
        "#
        .to_string(),
        owner_state: Some("Game::Play::Stage1".to_string()),
        is_startup: false,
    };
    let prog = aun_front::compile_str(0, src).expect("front compile #179 probe_blob");
    let out = aun_z80::compile_z80_with_external_asms(
        &prog,
        &[ext],
        CompileOptions {
            ram_base: 0xC000,
            ..CompileOptions::release()
        },
    )
    .expect("reopened #179: probe_blob must emit overlay pub fn and #[export] aliases");
    assert!(
        out.overlays
            .iter()
            .any(|ov| ov.state_name == "Play::Stage1"),
        "expected Play::Stage1 overlay"
    );
}

#[test]
fn z80_e2e_issue294_naked_overlay_stays_in_primary_and_spills_aun_fn() {
    // Regression test for #294: a multi-space overlay state with #[naked] functions
    // must keep #[naked] bodies exclusively in the primary space (MainRam) and spill
    // only bank-safe Aun functions into the secondary space (HighMainRam).
    let mut nops = String::new();
    for _ in 0..240 {
        nops.push_str("nop\n");
    }
    let src = format!(
        r#"
        target t : z80 {{
            space MainRam @ 0x0100..0x0238;
            space HighMainRam @ 0xD000..0xDFFF;
            stack MainStack @ 0xBF80..0xBFFF;
            on_swap(ops: &const [LoadOp]) => swap(ops);
        }}
        fn swap(ops: &const [LoadOp]) {{ let _n: u16 = ops.len(); }}

        static mut ACC: u8 = 0u8;

        impl Game::Stage3 {{
            #[naked]
            fn stage3_naked_gvram() clobbers(A, H, L) {{
                asm!("{nops}ret");
            }}

            #[inline(never)]
            fn s3_impulse_jiggle(x: u8) -> u8 {{
                stage3_naked_gvram();
                let mut a: u8 = x +% 1u8;
            a = a +% 2u8;
            a = a +% 3u8;
            a = a +% 4u8;
            a = a +% 5u8;
            a = a +% 6u8;
            a = a +% 7u8;
            a = a +% 8u8;
            ACC = ACC +% a;
            a
        }}
        }}

        machine Game {{
            #[swap_boundary(MainRam, HighMainRam)]
            state Stage3;
            #[swap_boundary(MainRam, HighMainRam)]
            state Stage4;
            transitions {{ Stage3 -> Stage4; Stage4 -> Stage3; }}
            on Stage3 {{
                fn tick(&mut self) {{
                    stage3_naked_gvram();
                    let _r: u8 = s3_impulse_jiggle(1u8);
                }}
            }}
            on Stage4 {{
                fn tick(&mut self) {{}}
            }}
            initial Stage3;
        }}

        static mut G_GAME: Game = Game::new();

        pub fn main() {{
            loop {{ G_GAME.tick(); }}
        }}
    "#
    );
    let prog = aun_front::compile_str(0, &src).expect("front compile #294");
    let out = aun_z80::compile_z80_with_external_asms(
        &prog,
        &[],
        CompileOptions {
            ram_base: 0xC000,
            ..CompileOptions::release()
        },
    )
    .expect("issue #294: multi-space Stage3 with #[naked] must spill pure Aun fn to HighMainRam");

    let primary_ov = out
        .overlays
        .iter()
        .find(|ov| ov.state_name.contains("Stage3") && ov.space_name == "MainRam")
        .expect("Stage3 primary MainRam overlay");
    let high_ov = out
        .overlays
        .iter()
        .find(|ov| ov.state_name.contains("Stage3") && ov.space_name == "HighMainRam")
        .expect("Stage3 should spill s3_impulse_jiggle into HighMainRam");
    assert!(
        !high_ov.bin.is_empty(),
        "HighMainRam overlay must contain spilled Aun function"
    );
    assert!(
        high_ov.bin.len() < 200,
        "HighMainRam overlay must NOT duplicate the 241-byte #[naked] function (got {} bytes)",
        high_ov.bin.len()
    );
    assert!(
        primary_ov.bin.len() >= 240,
        "primary MainRam overlay must keep the #[naked] function (got {} bytes)",
        primary_ov.bin.len()
    );
}

/// A parent overlay takes its children's addresses from the previous link pass, so the link has
/// to go on until they stop moving, also when no state is split over several spaces.
#[test]
fn issue1069_parent_overlay_calls_children_at_their_final_address() {
    let src = r#"
        target board : z80 {
            space MainRam : flat @ 0x0100..0x9FFF;
            stack MainStack @ 0xBF00..0xBFFF;
            on_swap(ops: &const [LoadOp]) => load(ops);
        }
        static mut SEEN: u16;
        fn load(ops: &const [LoadOp]) { SEEN = SEEN +% ops.len(); }

        machine Game {
            #[swap_boundary]
            state Play {
                n: u8,
                #[swap_boundary]
                state One { a: u8 };
                #[swap_boundary]
                state Two { b: u8 };
                initial One;
            }
            initial Play;
            on Play {
                fn run(&mut self, k: u8) -> u8 {
                    self.n = self.n +% k;
                    step_child(k) +% self.n
                }
            }
            on Play::One {
                #[inline(never)]
                fn step(&mut self, k: u8) -> u8 { self.a = self.a +% k; self.a *% 3u8 }
            }
            on Play::Two {
                #[inline(never)]
                fn step(&mut self, k: u8) -> u8 { self.b = self.b ^ k; self.b +% 9u8 }
            }
        }
        impl Game::Play {
            #[inline(never)]
            fn step_child(k: u8) -> u8 {
                match G {
                    Play::One(s) => s.step(k),
                    Play::Two(s) => s.step(k),
                    _ => 0u8,
                }
            }
        }
        static mut G: Game;
        pub fn main() -> u8 {
            let x: u8 = G.run(5u8);
            G.transit(Play::Two { n: 1u8, b: 2u8 });
            x +% G.run(7u8)
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front");
    for vmir_only in [false, true] {
        let opts = CompileOptions {
            vmir_only,
            ..CompileOptions::release()
        };
        let out = aun_z80::compile_z80_with_options(&prog, &[], opts).expect("compile_z80");
        let play = out
            .overlays
            .iter()
            .find(|o| o.state_name == "Play")
            .unwrap();
        for (child, op) in [("One", 0xCA), ("Two", 0xC3)] {
            let target = out
                .overlays
                .iter()
                .find_map(|o| o.symbols.get(&format!("Game__Play__{child}__step")))
                .unwrap();
            let jump = [op, *target as u8, (*target >> 8) as u8];
            assert!(
                play.bin.windows(3).any(|w| w == jump),
                "Play must jump to {child} at {target:04x} ({vmir_only}):\n{}",
                play.asm_listing
            );
        }
    }
}
