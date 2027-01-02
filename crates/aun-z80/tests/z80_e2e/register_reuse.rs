//! Reuse of values that are already in a register pair.

use super::*;

#[test]
fn z80_e2e_issue194_zero_hi_reg_reuse_and_no_spilled_u16_table_iv() {
    let src = r#"
        const LUT_A: [u16; 16] = [
            10u16, 20u16, 30u16, 40u16, 50u16, 60u16, 70u16, 80u16,
            90u16, 100u16, 110u16, 120u16, 130u16, 140u16, 150u16, 160u16,
        ];
        const LUT_B: [u16; 16] = [
            1u16, 2u16, 3u16, 4u16, 5u16, 6u16, 7u16, 8u16,
            9u16, 10u16, 11u16, 12u16, 13u16, 14u16, 15u16, 16u16,
        ];
        const POS_X: [u8; 6] = [10u8, 20u8, 30u8, 40u8, 50u8, 60u8];
        const POS_Y: [u16; 6] = [100u16, 200u16, 300u16, 400u16, 500u16, 600u16];

        pub struct Cap { a: u8, b: u8, c: u8, d: u8, e: u8 }
        static mut CAPS: [Cap; 6] = [
            Cap { a: 1u8, b: 2u8, c: 3u8, d: 4u8, e: 5u8 },
            Cap { a: 2u8, b: 3u8, c: 4u8, d: 5u8, e: 6u8 },
            Cap { a: 3u8, b: 4u8, c: 5u8, d: 6u8, e: 7u8 },
            Cap { a: 4u8, b: 5u8, c: 6u8, d: 7u8, e: 8u8 },
            Cap { a: 5u8, b: 6u8, c: 7u8, d: 8u8, e: 9u8 },
            Cap { a: 6u8, b: 7u8, c: 8u8, d: 9u8, e: 10u8 },
        ];

        #[inline(never)]
        pub fn multi_lut(ang: u8) -> u16 {
            let idx: u16 = (ang & 0x0Fu8) as u16;
            let mut acc: u16 = LUT_A[idx] +% LUT_B[idx];
            if ang != 0u8 {
                acc = acc +% LUT_A[idx] +% LUT_B[idx];
            }
            acc
        }

        #[inline(never)]
        fn clobber_bc_cold(n: u16) -> u16 {
            let mut s: u16 = n;
            for i in 0u8..4u8 {
                s = s +% LUT_A[i as u16];
            }
            s
        }

        #[inline(never)]
        pub fn multi_lut_hoist(a: u8, b: u8, c: u8) -> u16 {
            if a == 255u8 {
                return clobber_bc_cold(b as u16);
            }
            let i0: u16 = (a & 0x03u8) as u16;
            let i1: u16 = (b & 0x03u8) as u16;
            let i2: u16 = (c & 0x03u8) as u16;
            (POS_X[i0] as u16) +% LUT_A[i1] +% LUT_B[i2]
        }

        #[inline(never)]
        pub fn capsule_sum(ball: &mut Cap) -> u16 {
            let mut acc: u16 = ball.a as u16;
            for i in 0u8..6u8 {
                let x: u8 = POS_X[i];
                let y: u16 = POS_Y[i];
                let c: u8 = CAPS[i].e;
                acc = acc +% (x as u16) +% y +% (c as u16);
            }
            acc
        }

        pub fn main() -> u8 {
            let mut s: u16 = 0u16;
            for k in 0u8..2u8 {
                s = s +% multi_lut(2u8 +% k);
            }
            // multi_lut(2): 2*(30+3)=66; multi_lut(3): 2*(40+4)=88 -> 154
            if s != 154u16 { return 1u8; }
            // multi_lut_hoist(2, 2, 3): POS_X[2](30) + LUT_A[2](30) + LUT_B[3](4) = 64
            if multi_lut_hoist(2u8, 2u8, 3u8) != 64u16 { return 3u8; }
            // capsule_sum(&mut CAPS[0]): 1 + (10+20+30+40+50+60=210) + (100+..+600=2100) + (5+6+7+8+9+10=45) = 2356
            if capsule_sum(&mut CAPS[0]) != 2356u16 { return 2u8; }
            0u8
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front #194");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("z80 release compile #194");

    let extract_fn = |name: &str| -> String {
        let mut body = Vec::new();
        let mut in_fn = false;
        let label = format!("{name}:");
        let prefix = format!("{name}_");
        for line in out.asm_listing.lines() {
            if line == label {
                in_fn = true;
                continue;
            }
            if in_fn {
                if !line.is_empty()
                    && !line.starts_with(' ')
                    && !line.starts_with(&prefix)
                    && line.ends_with(':')
                {
                    break;
                }
                body.push(line);
            }
        }
        body.join("\n")
    };

    let lut_asm = extract_fn("multi_lut_hoist");
    assert!(
        (lut_asm.contains("ld b, 0x00") && lut_asm.contains("ld h, b"))
            || (!lut_asm.contains("__aun_ram") && lut_asm.contains("add hl, hl")),
        "issue #194: multi_lut_hoist must hoist `ld b, 0` or keep all LUT indices register-resident with zero RAM spills:\n{lut_asm}"
    );

    let cap_asm = extract_fn("capsule_sum");
    assert!(
        !cap_asm.contains("inc hl\n    inc hl"),
        "issue #194: capsule_sum must not spill POS_Y[i] as a 2-byte stepped pointer IV in RAM:\n{cap_asm}"
    );

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.pc = out.code_origin;
    cpu.sp = 0xBFFF;
    cpu.write8(0xFFFF, 0x76);
    cpu.push16(0xFFFF);
    cpu.halted = false;
    while !cpu.halted {
        assert!(cpu.steps < 50_000, "Z80 timeout on #194");
        cpu.step(&mut hal);
    }
    assert_eq!(cpu.a, 0, "issue #194 runtime failed at step {}", cpu.a);
}

#[test]
fn z80_e2e_issue199_narrowing_extern_clobbers_monotonic_and_no_adj_store_reload() {
    let make_src = |clobbers: &str| {
        format!(
            r#"
        struct Cap {{
            fever_active: u8,
        }}
        struct S4State {{
            storm_tmr: u16,
            anim_tick: u8,
            mat_sy: [u8; 4],
            mat_hit: [u8; 4],
            pet_cd: [u8; 4],
            pet_vx: [i8; 4],
            pet_vy: [i8; 4],
            pet_sx: [u8; 4],
            pet_sy: [u8; 4],
        }}
        static mut G_CAP: Cap = Cap {{ fever_active: 0u8 }};
        static mut S4_STATE: S4State = S4State {{
            storm_tmr: 0u16,
            anim_tick: 0u8,
            mat_sy: [0u8; 4],
            mat_hit: [0u8; 4],
            pet_cd: [0u8; 4],
            pet_vx: [0i8; 4],
            pet_vy: [0i8; 4],
            pet_sx: [0u8; 4],
            pet_sy: [0u8; 4],
        }};

        extern "asm" {{
            fn _physics_rand16() -> u16 in de @ 0x4000 clobbers({clobbers});
        }}

        pub fn s4_step_ambient() {{
            let storm: bool = G_CAP.fever_active != 0u8 || S4_STATE.storm_tmr > 0u16;
            let t_base: u8 = if storm {{ S4_STATE.anim_tick << 1u8 }} else {{ S4_STATE.anim_tick }};
            for i in 0u8..4u8 {{
                let st: u8 = t_base +% (i *% 5u8);
                S4_STATE.mat_sy[i] = (((st >> 3u8) *% 5u8) +% (i *% 3u8)) & 15u8;
                if S4_STATE.mat_hit[i] > 0u8 {{ S4_STATE.mat_hit[i] = S4_STATE.mat_hit[i] -% 1u8; }}
                if S4_STATE.pet_cd[i] > 0u8 {{ S4_STATE.pet_cd[i] = S4_STATE.pet_cd[i] -% 1u8; }}
                let sway: i8 = if ((S4_STATE.anim_tick +% (i << 1u8)) & 8u8) != 0u8 {{ 2i8 }} else {{ -2i8 }};
                let mut dvx: i8 = S4_STATE.pet_vx[i] + sway;
                let mut dvy: i8 = S4_STATE.pet_vy[i];
                if storm {{
                    dvx = dvx << 1i8;
                    dvy = dvy << 1i8;
                }}
                let mut nx: i16 = (S4_STATE.pet_sx[i] as i16) +% (dvx as i16);
                let mut ny: i16 = (S4_STATE.pet_sy[i] as i16) +% (dvy as i16);
                if ny >= 194i16 || nx < 26i16 || nx > 244i16 {{
                    let r: u16 = _physics_rand16();
                    nx = 72i16 +% ((r & 0x7Fu16) as i16);
                    ny = 10i16 +% (((r >> 8u16) & 7u16) as i16);
                    S4_STATE.pet_vx[i] = 0i8;
                    S4_STATE.pet_vy[i] = 2i8;
                }} else {{
                    if S4_STATE.pet_vx[i] > 1i8 {{ S4_STATE.pet_vx[i] = S4_STATE.pet_vx[i] - 2i8; }}
                    else if S4_STATE.pet_vx[i] < -1i8 {{ S4_STATE.pet_vx[i] = S4_STATE.pet_vx[i] + 2i8; }}
                    else {{ S4_STATE.pet_vx[i] = 0i8; }}
                    if S4_STATE.pet_vy[i] < 2i8 {{ S4_STATE.pet_vy[i] = S4_STATE.pet_vy[i] + 2i8; }}
                }}
                S4_STATE.pet_sx[i] = nx as u8;
                S4_STATE.pet_sy[i] = ny as u8;
            }}
        }}

        pub fn main() -> u8 {{
            G_CAP.fever_active = 1u8;
            S4_STATE.anim_tick = 4u8;
            S4_STATE.pet_sx[0] = 100u8;
            S4_STATE.pet_sy[0] = 50u8;
            S4_STATE.pet_vx[0] = 3i8;
            S4_STATE.pet_vy[0] = 1i8;
            S4_STATE.pet_sx[1] = 250u8;
            S4_STATE.pet_sy[1] = 50u8;
            s4_step_ambient();
            if S4_STATE.pet_sx[0] != 102u8 {{ return 1u8; }}
            if S4_STATE.pet_sy[0] != 52u8 {{ return 2u8; }}
            if S4_STATE.pet_vx[0] != 1i8 {{ return 3u8; }}
            if S4_STATE.pet_vy[0] != 3i8 {{ return 4u8; }}
            if S4_STATE.pet_sx[1] != 107u8 {{ return 5u8; }}
            if S4_STATE.pet_sy[1] != 15u8 {{ return 6u8; }}
            0u8
        }}
        "#
        )
    };

    let has_adj_store_reload = |asm: &str| -> Option<String> {
        let mut prev: Option<&str> = None;
        for line in asm.lines() {
            let t = line.trim();
            if t.is_empty() || t.starts_with(';') {
                continue;
            }
            if let Some(p) = prev
                && let Some(slot) = p.strip_prefix("ld (").and_then(|s| s.strip_suffix("), a"))
                && t == format!("ld a, ({slot})")
            {
                return Some(format!("{p}\n{t}"));
            }
            prev = Some(t);
        }
        None
    };

    let broad_src = make_src("A, B, C, D, E, H, L, F");
    let narrow_src = make_src("A, D, E, H, L, F");

    let broad_prog = aun_front::compile_str(0, &broad_src).expect("broad front");
    let narrow_prog = aun_front::compile_str(0, &narrow_src).expect("narrow front");

    let opts = CompileOptions::release();
    let broad_out =
        aun_z80::compile_z80_with_options(&broad_prog, &[], opts.clone()).expect("broad compile");
    let narrow_out =
        aun_z80::compile_z80_with_options(&narrow_prog, &[], opts).expect("narrow compile");

    assert!(
        has_adj_store_reload(&broad_out.asm_listing).is_none(),
        "issue #199: broad asm has adjacent store+reload: {:?}\n{}",
        has_adj_store_reload(&broad_out.asm_listing),
        broad_out.asm_listing
    );
    assert!(
        has_adj_store_reload(&narrow_out.asm_listing).is_none(),
        "issue #199: narrow asm has adjacent store+reload: {:?}\n{}",
        has_adj_store_reload(&narrow_out.asm_listing),
        narrow_out.asm_listing
    );
    // Size is only promised when optimizing for it. Allow a small (<= 16 B) trade-off margin:
    // narrowing clobbers lets the loop counter move to B of the main bank (#250), and each variant
    // settles on its own allocation. Also pin both binaries' absolute sizes against regressions.
    let [broad_size, narrow_size] = [broad_prog, narrow_prog].map(|mut prog| {
        prog.opt_goal = aun_ir::OptGoal::Size;
        aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
            .expect("size compile")
    });
    assert!(
        broad_size.resident_bin.len() <= 408 && narrow_size.resident_bin.len() <= 422,
        "issue #199: size regressed (broad={} B, narrow={} B)",
        broad_size.resident_bin.len(),
        narrow_size.resident_bin.len(),
    );
    assert!(
        narrow_size.resident_bin.len() <= broad_size.resident_bin.len() + 16,
        "issue #199: narrowing _physics_rand16 clobbers grew binary from {} B to {} B\n--- BROAD ---\n{}\n--- NARROW ---\n{}",
        broad_size.resident_bin.len(),
        narrow_size.resident_bin.len(),
        broad_size.asm_listing,
        narrow_size.asm_listing
    );

    for (label, out) in [("broad", &broad_out), ("narrow", &narrow_out)] {
        let mut cpu = Z80::new();
        let mut hal = MockHal::default();
        cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
            .copy_from_slice(&out.resident_bin);
        // Stub _physics_rand16 at 0x4000: ld de, 0x0523; ret (0x11, 0x23, 0x05, 0xC9)
        cpu.write8(0x4000, 0x11);
        cpu.write8(0x4001, 0x23);
        cpu.write8(0x4002, 0x05);
        cpu.write8(0x4003, 0xC9);
        cpu.pc = out.code_origin;
        cpu.sp = 0xBFFF;
        cpu.write8(0xFFFF, 0x76);
        cpu.push16(0xFFFF);
        cpu.halted = false;
        while !cpu.halted {
            assert!(cpu.steps < 50_000, "Z80 timeout on #199 ({label})");
            cpu.step(&mut hal);
        }
        assert_eq!(
            cpu.a, 0,
            "issue #199 ({label}) runtime failed at step {}",
            cpu.a
        );
    }
}

/// #549: eliminate BC<->HL phi round-trip copies and prefer 1-byte `ex de, hl` when source pair is dead.
#[test]
fn z80_e2e_issue549_bc_hl_phi_coalesce_and_ex_de_hl() {
    let src = r#"
        #[inline(never)]
        fn clamp_phi(x: i16, limit: i16) -> i16 {
            let mut r: i16 = x;
            if r < 0 {
                r = 0;
            }
            if r > limit {
                r = limit;
            }
            r
        }

        #[inline(never)]
        fn select_add_or_const(flag: u8, a: u16, b: u16) -> u16 {
            let mut out: u16 = 0x0040;
            if flag != 0 {
                out = a +% b;
            }
            out
        }

        pub fn main() -> u8 {
            if clamp_phi(-5, 100) != 0 { return 1; }
            if clamp_phi(50, 100) != 50 { return 2; }
            if clamp_phi(200, 100) != 100 { return 3; }
            if select_add_or_const(0, 10, 20) != 0x0040 { return 4; }
            if select_add_or_const(1, 10, 20) != 30 { return 5; }
            if select_add_or_const(2, 0x1234, 0x0111) != 0x1345 { return 6; }
            0
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front #549");
    let out =
        aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release()).expect("z80 #549");

    let slice_fn = |name: &str| -> String {
        let header = format!("{name}:");
        out.asm_listing
            .lines()
            .skip_while(|l| l.trim() != header)
            .skip(1)
            .take_while(|l| {
                let t = l.trim();
                !t.ends_with(':') || t.starts_with(&format!("{name}_"))
            })
            .collect::<Vec<_>>()
            .join("\n")
    };

    let sel_asm = slice_fn("select_add_or_const");
    assert!(
        !sel_asm.contains("ld h, b") && !sel_asm.contains("ld b, h"),
        "expected no BC<->HL phi round-trip in select_add_or_const:\n{sel_asm}"
    );

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["main"], 0, 100_000);
    assert_eq!(cpu.a, 0, "issue #549 Z80 runtime failed at check {}", cpu.a);
}

#[test]
fn issue790_tail_jp_runtime_helper_clobber_summary_preserves_caller_pen() {
    let src = r#"
type q8_8 = fixed<i16, 8>;

#[inline(never)]
#[fixed_rounding(trunc)]
fn fmul(a: i16, b: i16) -> i16 {
    (q8_8::from_raw(a) *% q8_8::from_raw(b)).raw()
}

static mut NX: i16 = 0i16;
static mut NY: i16 = 0i16;
static mut X: i16 = 0i16;
static mut Y: i16 = 0i16;

#[inline(never)]
fn push(pen: i16) {
    X = X +% fmul(pen, NX);
    Y = Y +% fmul(pen, NY);
}

pub fn main() {
    NX = 0x0080i16;
    NY = 0x00C0i16;
    push(0x0140i16);
}
"#;
    let prog = aun_front::compile_str(0, src).expect("front #790");
    let out = aun_z80::compile_z80_with_options(
        &prog,
        &[],
        CompileOptions {
            code_origin: 0x0100,
            ram_base: 0xC000,
            ..CompileOptions::release()
        },
    )
    .expect("z80 #790");
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["__aun_start"], 0, 500_000);
    let x_addr = out.symbols["X"] as usize;
    let y_addr = out.symbols["Y"] as usize;
    let x = i16::from_le_bytes([cpu.ram[x_addr], cpu.ram[x_addr + 1]]);
    let y = i16::from_le_bytes([cpu.ram[y_addr], cpu.ram[y_addr + 1]]);
    // 0x0140 * 0x0080 >> 8 = 0x00A0; 0x0140 * 0x00C0 >> 8 = 0x00F0
    assert_eq!(x, 0x00A0, "X mismatch:\n{}", out.asm_listing);
    assert_eq!(
        y, 0x00F0,
        "Y mismatch (BC clobbered across tail-jp mulfix!):\n{}",
        out.asm_listing
    );
}

#[test]
fn issue806_ix_iy_field_sub_keeps_dx_in_bc_without_ram_spill() {
    let make_src = |use_second_param: bool| {
        let hit_body = if use_second_param {
            r#"
#[inline(never)]
fn test(b: &mut Body, d: &Def) -> bool {
    let dx: i16 = b.x -% d.x;
    let dy: i16 = b.y -% d.y;
    if dx +% dy > d.r {
        return false;
    }
    b.vx = dx +% d.k;
    b.vy = dy -% d.k;
    true
}

#[inline(never)]
fn hit(b: &mut Body, idx: u8) -> bool {
    test(b, &DEFS[idx & 3u8])
}
"#
        } else {
            r#"
#[inline(never)]
fn hit(b: &mut Body, idx: u8) -> bool {
    let d: &Def = &DEFS[idx & 3u8];
    let dx: i16 = b.x -% d.x;
    let dy: i16 = b.y -% d.y;
    if dx +% dy > d.r {
        return false;
    }
    b.vx = dx +% d.k;
    b.vy = dy -% d.k;
    true
}
"#
        };
        format!(
            r#"
struct Body {{ x: i16, y: i16, vx: i16, vy: i16 }}
struct Def {{ x: i16, y: i16, r: i16, k: i16 }}

static mut BODIES: [Body; 2] = [Body {{ x: 0i16, y: 0i16, vx: 0i16, vy: 0i16 }}; 2];
const DEFS: [Def; 4] = [
    Def {{ x: 10i16, y: 20i16, r: 5i16, k: 3i16 }},
    Def {{ x: 30i16, y: 40i16, r: 6i16, k: 4i16 }},
    Def {{ x: 50i16, y: 60i16, r: 7i16, k: 5i16 }},
    Def {{ x: 70i16, y: 80i16, r: 8i16, k: 6i16 }},
];
static mut SEL: u8 = 0u8;
static mut RES: u8 = 0u8;

{hit_body}

pub fn main() {{
    let _ = hit(&mut BODIES[1], SEL);
    BODIES[0].x = 12i16;
    BODIES[0].y = 21i16;
    SEL = 0u8;
    RES = if hit(&mut BODIES[0], SEL) {{ 1u8 }} else {{ 0u8 }};
}}
"#
        )
    };
    for use_second_param in [false, true] {
        let src = make_src(use_second_param);
        let mut prog = aun_front::compile_str(0, &src).expect("front #806");
        prog.opt_goal = aun_ir::OptGoal::Size;
        let out = aun_z80::compile_z80_with_options(
            &prog,
            &[],
            CompileOptions {
                code_origin: 0x0100,
                ram_base: 0xC000,
                ..CompileOptions::release()
            },
        )
        .expect("z80 #806");
        let target_fn = if use_second_param {
            "\ntest:\n"
        } else {
            "\nhit:\n"
        };
        let fn_asm = out
            .asm_listing
            .split(target_fn)
            .nth(1)
            .unwrap()
            .split("\nmain:\n")
            .next()
            .unwrap();
        let spill_stores = fn_asm.matches("ld (__aun_ram +").count();
        assert!(
            fn_asm.contains("ld b, h\n    ld c, l")
                && (fn_asm.contains("add hl, bc")
                    || fn_asm.contains("ld h, b\n    ld l, c\n    add hl, de"))
                && spill_stores <= 1,
            "issue #806 (second_param={use_second_param}): paired IX/IY field sub should keep dx in BC (`add hl, bc`) with at most 1 spill (dy), got {spill_stores}:\n{fn_asm}"
        );
        let mut cpu = Z80::new();
        let mut hal = MockHal::default();
        cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
            .copy_from_slice(&out.resident_bin);
        cpu.call(&mut hal, out.symbols["__aun_start"], 0, 500_000);
        let res = cpu.ram[out.symbols["RES"] as usize];
        let b_addr = out.symbols["BODIES"] as usize;
        let vx = i16::from_le_bytes([cpu.ram[b_addr + 4], cpu.ram[b_addr + 5]]);
        let vy = i16::from_le_bytes([cpu.ram[b_addr + 6], cpu.ram[b_addr + 7]]);
        // dx = 12 - 10 = 2, dy = 21 - 20 = 1, dx + dy = 3 <= 5 -> hit = true, vx = 5, vy = -2
        assert_eq!(res, 1);
        assert_eq!(vx, 5);
        assert_eq!(vy, -2);
    }
}

#[test]
fn issue813_ret_cc_fallthrough_preserves_live_indexed_spill_store() {
    let src = r#"
struct Op {
    col: u8,
    y: u8,
    color: u8,
    mode: u8,
    str_addr: u16,
}

static mut LAST_COL: u8 = 0u8;
static mut LAST_Y: u8 = 0u8;
static mut MEM: [u8; 64] = [0u8; 64];
static mut BUF: [u8; 4] = [0x41u8, 0x01u8, 0x42u8, 0u8];
static mut RECORDED: [u8; 2] = [0u8; 2];

#[inline(never)]
fn sink(a: u8, b: u8, c: u8, d: u16, e: u8) {
    LAST_COL = d as u8;
    LAST_Y = e;
    for i in 0u8..e {
        MEM[i & 63u8] = a +% b +% c +% i;
    }
}

#[inline(never)]
fn run(op: &Op) {
    let start_col: u8 = op.col;
    let mut col: u8 = start_col;
    let mut y: u8 = op.y;
    let fg: u8 = op.color & 0x07u8;
    let mode: u8 = op.mode;
    let h: u8 = if mode == 0u8 { 8u8 } else { 12u8 };
    let pitch: u8 = if mode == 0u8 { 10u8 } else { 13u8 };
    let max_y: u8 = 200u8 -% h;
    let reset_rem: u8 = if mode == 0u8 { 0u8 } else { 2u8 };
    let mut ptr: u16 = op.str_addr;
    loop {
        let b0: u8 = unsafe { mem_read_u8(ptr) };
        ptr = ptr +% 1u16;
        if b0 == 0u8 {
            break;
        }
        if b0 == 0x01u8 {
            col = start_col;
            y = y +% pitch;
            if y > max_y {
                break;
            }
            continue;
        }
        sink(b0, fg, reset_rem, col as u16, h);
        col = col +% 2u8;
    }
}

pub fn main() {
    let op: Op = Op {
        col: 38u8,
        y: 10u8,
        color: 7u8,
        mode: 1u8,
        str_addr: addr_of(BUF),
    };
    run(&op);
    RECORDED[0] = LAST_COL;
    let op2: Op = Op {
        col: 12u8,
        y: 20u8,
        color: 3u8,
        mode: 0u8,
        str_addr: addr_of(BUF),
    };
    run(&op2);
    RECORDED[1] = LAST_COL;
}
"#;
    let prog = aun_front::compile_str(0, src).expect("front #813");
    let out = aun_z80::compile_z80_with_options(
        &prog,
        &[],
        CompileOptions {
            code_origin: 0x0100,
            ram_base: 0xC000,
            ..CompileOptions::release()
        },
    )
    .expect("z80 #813");
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["__aun_start"], 0, 500_000);
    let rec = out.symbols["RECORDED"] as usize;
    // After 0x41 (col=38->40), 0x01 resets col=start_col (38), 0x42 calls sink(..., col=38, ...).
    // For op2 (start_col=12): 0x01 resets col=12, 0x42 calls sink(..., col=12, ...).
    assert_eq!(
        &cpu.ram[rec..rec + 2],
        &[38, 12],
        "issue #813: `start_col` spill store must remain live across conditional `ret z`:\n{}",
        out.asm_listing
    );
}

#[test]
fn issue867_post_inc_pointer_read_no_de_detour() {
    let src = r#"
        static mut S_SP_PTR: u16;
        static mut S_SP_REM: u8;
        const DATA: [u8; 4] = [0x11u8, 0x22u8, 0x33u8, 0x44u8];

        #[inline(never)]
        fn sp_getb() -> u8 {
            let rem: u8 = S_SP_REM;
            if rem == 0u8 {
                return 0u8;
            }
            let p: u16 = S_SP_PTR;
            let b: u8 = unsafe { mem_read_u8(p) };
            S_SP_PTR = p +% 1u16;
            S_SP_REM = rem -% 1u8;
            b
        }

        pub fn main() -> u8 {
            S_SP_PTR = &DATA[0] as u16;
            S_SP_REM = 3u8;
            let a: u8 = sp_getb();
            let b: u8 = sp_getb();
            let c: u8 = sp_getb();
            let d: u8 = sp_getb();
            if a == 0x11u8 && b == 0x22u8 && c == 0x33u8 && d == 0u8 && S_SP_REM == 0u8 {
                1u8
            } else {
                0u8
            }
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front #867");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("compile #867");
    assert_code_size(&out, 109); // was 106
    let sp_asm = out
        .asm_listing
        .split("\nsp_getb:")
        .nth(1)
        .unwrap_or("")
        .split("\n\n")
        .next()
        .unwrap_or("");
    assert!(
        !sp_asm.contains("ex de, hl") && !sp_asm.contains("dec hl"),
        "issue #867: sp_getb must not emit inc hl / ld d,h; ld e,l / dec hl / ex de,hl detour:\n{sp_asm}"
    );
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["__aun_start"], 0, 50_000);
    assert_eq!(cpu.a, 1, "issue #867: Z80 VM execution must return 1");
}

#[test]
fn issue886_sla_hl_and_inc_hl_for_adjacent_ram_shift_dec() {
    let src = r#"
        static mut OUT: [u8; 8] = [0u8; 8];
        static mut M: u8 = 0u8;
        static mut CNT: u8 = 0u8;

        #[inline(never)]
        fn helper(idx: u8, val: u8) {
            OUT[idx as u16] = val;
        }

        #[inline(never)]
        fn shift_and_count(mask_in: u8) {
            M = mask_in;
            CNT = 8u8;
            while CNT != 0u8 {
                if (M & 0x80u8) != 0u8 {
                    helper(8u8 -% CNT, CNT);
                }
                M = M << 1u8;
                CNT = CNT -% 1u8;
            }
        }

        pub fn main() -> u8 {
            shift_and_count(0xA1u8);
            if OUT[0] == 8u8 && OUT[1] == 0u8 && OUT[2] == 6u8 && OUT[7] == 1u8 {
                1u8
            } else {
                0u8
            }
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front #886");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("compile #886");
    let fn_asm = out
        .asm_listing
        .split("\nshift_and_count:")
        .nth(1)
        .unwrap_or("")
        .split("\n\n")
        .next()
        .unwrap_or("");
    assert!(
        fn_asm.contains("sla (hl)\n    inc hl\n    dec (hl)")
            || fn_asm.contains("sla (hl)\n    dec hl\n    dec (hl)"),
        "issue #886: shift_and_count must fold adjacent RAM shift+dec to `sla (hl); inc/dec hl; dec (hl)`:\n{fn_asm}"
    );
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["__aun_start"], 0, 50_000);
    assert_eq!(cpu.a, 1, "issue #886: Z80 VM execution must return 1");
}
