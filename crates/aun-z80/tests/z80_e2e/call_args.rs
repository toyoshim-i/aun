//! Argument registers, function pointers and values that live across calls.

use super::*;

#[test]
fn z80_e2e_fourth_and_fifth_u8_params_use_b_and_d() {
    let src = r#"
        static mut LOG: [u8; 8] = [0u8; 8];
        const T: [u8; 4] = [11u8, 22u8, 33u8, 44u8];

        #[inline(never)]
        fn put(a: u8, b: u8, c: u8, d: u8, e: u8) {
            LOG[0u16] = a;
            LOG[1u16] = b;
            LOG[2u16] = c;
            LOG[3u16] = d;
            LOG[4u16] = e;
        }

        #[inline(never)]
        fn wide_first(p: u16, b: u8, c: u8, d: u8) {
            LOG[5u16] = (p as u8) +% b;
            LOG[6u16] = c;
            LOG[7u16] = d;
        }

        #[inline(never)]
        fn mix() -> u16 {
            let mut h: u16 = 0u16;
            for i in 0u8..8u8 {
                h = (h *% 31u16) +% (LOG[i as u16] as u16);
            }
            h
        }

        pub fn run(seed: u8) -> u16 {
            let mut h: u16 = 0u16;
            put(1u8, 2u8, 3u8, 4u8, 5u8);
            wide_first(0x1234u16, 1u8, 2u8, 3u8);
            h = h +% mix();
            put(6u8, 7u8, 8u8, 9u8, 10u8);
            wide_first(0x0102u16, 4u8, 5u8, 6u8);
            h = h +% mix();
            for i in 0u8..4u8 {
                let x: u8 = seed +% i;
                let y: u8 = x *% 3u8;
                put(i, x, y, y +% 1u8, T[i as u16]);
                wide_first(seed as u16, x, y, x ^ y);
                h = (h *% 7u16) +% mix() +% (x as u16) +% (y as u16);
            }
            put(1u8, 1u8, 1u8, 1u8, 1u8);
            put(2u8, 2u8, 2u8, 2u8, 2u8);
            h +% mix()
        }
    "#;
    let expected = |seed: u8| {
        let mix = |log: &[u8; 8]| {
            log.iter()
                .fold(0u16, |h, &v| h.wrapping_mul(31).wrapping_add(v.into()))
        };
        let mut log = [1, 2, 3, 4, 5, 0x35, 2, 3];
        let mut h = mix(&log);
        log = [6, 7, 8, 9, 10, 0x06, 5, 6];
        h = h.wrapping_add(mix(&log));
        for i in 0u8..4 {
            let x = seed.wrapping_add(i);
            let y = x.wrapping_mul(3);
            let t = [11, 22, 33, 44][usize::from(i)];
            log = [
                i,
                x,
                y,
                y.wrapping_add(1),
                t,
                seed.wrapping_add(x),
                y,
                x ^ y,
            ];
            h = h
                .wrapping_mul(7)
                .wrapping_add(mix(&log))
                .wrapping_add(x.into())
                .wrapping_add(y.into());
        }
        log[..5].fill(2);
        h.wrapping_add(mix(&log))
    };
    for (tag, opts) in [
        ("regarg_rel", CompileOptions::release()),
        ("regarg_dbg", CompileOptions::default()),
    ] {
        let (sdas, got) = run_seeds(tag, src, opts, &[0, 5, 200]);
        assert_eq!(got, [expected(0), expected(5), expected(200)], "{tag}");
        assert!(
            sdas.contains("ld b, #0x04") || sdas.contains("ld bc, #0x0403"),
            "{tag}:\n{sdas}"
        );
        assert!(
            sdas.contains("ld d, #0x05") || sdas.contains("ld de, #0x05"),
            "{tag}:\n{sdas}"
        );
        // #627: Computed 4th/5th arguments load directly into B/D without stack staging when
        // non-conflicting (in release mode `ex (sp), hl` is completely eliminated).
        if tag == "regarg_rel" {
            assert!(!sdas.contains("ex (sp), hl"), "{tag}:\n{sdas}");
        }
    }
}

#[test]
fn z80_e2e_byte_sized_u16_locals_and_entry_param_shuffles() {
    let src = r#"
        static mut LINE: [u8; 44] = [0u8; 44];

        #[inline(never)]
        fn put(pos_in: u8, s: &const [u8]) {
            let mut pos: u8 = pos_in;
            let n: u16 = s.len();
            let mut i: u16 = 0u16;
            while i < n && pos < 44u8 {
                let ch: u8 = s[i];
                if ch == 0u8 {
                    i = n;
                } else {
                    LINE[pos as u16] = ch;
                    pos = pos +% 1u8;
                    i = i +% 1u16;
                }
            }
        }

        #[inline(never)]
        fn pick(a: u8, b: u8) -> u16 {
            // A byte-valued `u16` copied into another local must stay 16-bit.
            let t: u16 = if a != 0u8 { 2u16 } else if b != 0u8 { 1u16 } else { 0u16 };
            let u: u16 = t;
            (u << 8u16) +% t
        }

        #[inline(never)]
        fn row(r: u8, s: &const [u8], x: u8) -> u16 {
            ((r as u16) << 8u16) +% s.len() +% (x as u16)
        }

        #[inline(never)]
        fn sum() -> u16 {
            let mut h: u16 = 0u16;
            for i in 0u8..44u8 {
                h = (h *% 3u16) +% (LINE[i as u16] as u16);
            }
            h
        }

        pub fn run(seed: u8) -> u16 {
            for i in 0u8..44u8 {
                LINE[i as u16] = 0u8;
            }
            put(seed, b"HELLO");
            put(40u8, b"WORLD");
            put(2u8, b"A\x00B");
            put(9u8, b"");
            sum() +% pick(seed & 1u8, seed & 2u8) +% row(seed, b"xyz", seed)
        }
    "#;
    let expected = |seed: u8| {
        let mut line = [0u8; 44];
        let mut put = |pos: u8, s: &[u8]| {
            for (k, &ch) in s.iter().enumerate() {
                let p = usize::from(pos) + k;
                if p >= 44 || ch == 0 {
                    break;
                }
                line[p] = ch;
            }
        };
        put(seed, b"HELLO");
        put(40, b"WORLD");
        put(2, b"A\0B");
        let sum = line
            .iter()
            .fold(0u16, |h, &v| h.wrapping_mul(3).wrapping_add(v.into()));
        let t: u16 = if seed & 1 != 0 {
            2
        } else if seed & 2 != 0 {
            1
        } else {
            0
        };
        let row = (u16::from(seed) << 8) + 3 + u16::from(seed);
        sum.wrapping_add((t << 8) + t).wrapping_add(row)
    };
    for (tag, opts) in [
        ("narrow_rel", CompileOptions::release()),
        ("narrow_dbg", CompileOptions::default()),
    ] {
        let seeds = [0u8, 1, 2, 3, 41, 43, 44, 200];
        let (sdas, got) = run_seeds(tag, src, opts, &seeds);
        let want: Vec<u16> = seeds.iter().map(|&s| expected(s)).collect();
        assert_eq!(got, want, "{tag}");
        if tag == "narrow_rel" {
            // The byte-sized length is compared as a byte.
            let put = sdas
                .split("\nput:")
                .nth(1)
                .unwrap()
                .split("\n\n")
                .next()
                .unwrap();
            assert!(!put.contains("sbc hl"), "{put}");
        }
    }
}

#[test]
fn z80_e2e_issue169_typed_fn_ptr_api_table_and_volatile_ref() {
    let src = r#"
        #[stack(16)]
        type SfxPlayFn = extern "asm" fn(id: u8 in A) clobbers(AF, BC, DE, HL);
        #[stack(16)]
        type ReadPtrFn = extern "asm" fn(p: &u8 in HL) -> u8 in A clobbers(AF, BC, DE, HL);

        struct ClearTallyApi {
            sfx_play: SfxPlayFn,
            read_ptr: ReadPtrFn,
            vblank: &volatile u8,
            ctrl: &mut volatile u8,
        }

        static mut SFX_ACC: u8 = 0u8;
        volatile static mut VBLANK_FLAG: u8 = 0u8;
        volatile static mut CTRL_REG: u8 = 0u8;
        static SAMPLE: u8 = 40u8;

        #[inline(never)]
        fn sfx_impl(id: u8) {
            SFX_ACC = SFX_ACC +% id;
        }

        #[inline(never)]
        fn read_ptr_impl(p: &u8) -> u8 {
            *p +% 2u8
        }

        #[inline(never)]
        fn run_tally(api: &ClearTallyApi, s: &u8) -> u8 {
            api.sfx_play(10u8);
            api.sfx_play(5u8);
            api.ctrl.write(0x22u8);
            let a: u8 = api.read_ptr(s);
            let b: u8 = api.vblank.read();
            a +% b +% SFX_ACC
        }

        pub fn main() -> u16 {
            SFX_ACC = 0u8;
            VBLANK_FLAG = 7u8;
            CTRL_REG = 0u8;
            let api: ClearTallyApi = ClearTallyApi {
                sfx_play: sfx_impl,
                read_ptr: read_ptr_impl,
                vblank: &VBLANK_FLAG,
                ctrl: &mut CTRL_REG,
            };
            let res: u8 = run_tally(&api, &SAMPLE);
            // res = (40 + 2) + 7 + 15 = 64 = 0x40; CTRL_REG = 0x22 -> 0x2240
            ((CTRL_REG as u16) << 8u16) | (res as u16)
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front");
    let out = aun_z80::compile_z80_with_options(
        &prog,
        &[],
        CompileOptions {
            code_origin: 0x0100,
            ram_base: 0x9000,
            ..CompileOptions::release()
        },
    )
    .expect("z80");
    assert!(
        out.max_stack_bytes.is_some(),
        "#[stack(16)] on FnPtr type alias should keep static stack depth bounded; unknowns={:?}\n{}",
        out.stack_analysis.unknowns,
        out.asm_listing
    );
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.sp = 0xBFFF;
    cpu.write8(0xFFFF, 0x76);
    cpu.push16(0xFFFF);
    cpu.pc = out.code_origin;
    cpu.halted = false;
    while !cpu.halted {
        assert!(
            cpu.steps < 50_000,
            "Z80 timeout on #169:\n{}",
            out.asm_listing
        );
        cpu.step(&mut hal);
    }
    assert_eq!(
        cpu.hl(),
        0x2240,
        "Z80 mismatch on #169:\n{}",
        out.asm_listing
    );
}

#[test]
fn z80_e2e_issue176_fn_ptr_stack_arg_no_spill() {
    let src = r#"
        pub type BlipFn = extern "asm" fn(
            ch: u8 in A,
            tp: u16 in DE,
            vol_ticks: u16 in stack
        ) -> u16 in HL clobbers(A, B, C, D, E, H, L, F);

        pub struct Api {
            pad: u16,
            blip: BlipFn,
        }

        extern "asm" {
            fn _blip(
                ch: u8 in A,
                tp: u16 in DE,
                vol_ticks: u16 in stack
            ) -> u16 in HL clobbers(A, B, C, D, E, H, L, F);
        }

        static mut API: Api;

        pub fn call_via_global(pct: u8) -> u16 {
            let tp: u16 = 340u16 -% ((pct as u16) << 1u16);
            API.blip(3u8, tp, 0x020Bu16)
        }

        pub fn main() -> u16 {
            API.blip = _blip;
            call_via_global(10u8)
        }
    "#;
    let ext_asm = r#"
        .globl _blip
        _blip:
            pop hl        ; ret_addr
            pop bc        ; vol_ticks = 0x020B
            push hl       ; restore ret_addr
            ; Return (A + DE + BC) in HL: 3 + (340 - 20) + 0x020B = 3 + 320 + 523 = 846 = 0x034E
            ld l, a
            ld h, 0
            add hl, de
            add hl, bc
            ret
    "#;
    let prog = aun_front::compile_str(0, src).expect("front compile #176");
    let opts = CompileOptions {
        check_bounds: false,
        check_overflow: false,
        ..CompileOptions::default()
    };
    let ext = aun_z80::ExternalAsm {
        name: "blip.s".to_string(),
        source: ext_asm.to_string(),
        owner_state: None,
        is_startup: false,
    };
    let out =
        aun_z80::compile_z80_with_external_asms(&prog, &[ext], opts).expect("z80 compile #176");

    // Extract `call_via_global` assembly and verify the fn pointer is NOT spilled to RAM.
    let fn_asm = out
        .asm_listing
        .split("call_via_global:")
        .nth(1)
        .and_then(|s| s.split("\nmain:").next())
        .expect("call_via_global in asm_listing");
    let hl_stores = fn_asm
        .lines()
        .filter(|l| l.trim().starts_with("ld (") && l.trim().ends_with(", hl"))
        .count();
    assert_eq!(
        hl_stores, 0,
        "issue #176: fn pointer must not be spilled to RAM in call_via_global:\n{fn_asm}"
    );

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.sp = 0xBFFF;
    cpu.write8(0xFFFF, 0x76);
    cpu.push16(0xFFFF);
    cpu.pc = out.code_origin;
    cpu.halted = false;
    while !cpu.halted {
        assert!(
            cpu.steps < 50_000,
            "Z80 timeout on #176:\n{}",
            out.asm_listing
        );
        cpu.step(&mut hal);
    }
    assert_eq!(
        cpu.hl(),
        0x034E,
        "Z80 mismatch on #176:\n{}",
        out.asm_listing
    );
}

#[test]
fn z80_e2e_issue585_loop_iv_in_a_across_non_const_extern_call() {
    // Reproduces #585 (`render_reticles` in bbb88):
    // 1. Loop IV `s` passed ONLY in `A` while `B` is RAM-sourced and `C, D, E` are `(ix + d)`
    //    struct fields. `s` must stay in a register (0 `__aun_ram` ops) AND eager scheduling of
    //    non-conflicting RAM args avoids `push af / pop af`.
    // 2. Loop IV `s` passed ONLY in `A` while ALL four non-A args (`B, C, D, E`) are RAM-sourced
    //    globals. `s` still stays in a register via `ld a, src_r; push af; ...; pop af` with
    //    exact Z80 runtime behavior when the extern clobbers `BC` and `DE`.
    let src = r#"
extern "asm" {
    fn _update_reticle_slot(
        slot: u8 in A,
        show: u8 in B,
        tidx: u8 in C,
        clr0: u8 in D,
        clr1: u8 in E,
    );
}

struct RetDef {
    tidx: u8,
    c1: u8,
    c2: u8,
}

const RET_DEFS: [RetDef; 6] = [
    RetDef { tidx: 1, c1: 2, c2: 3 },
    RetDef { tidx: 4, c1: 5, c2: 6 },
    RetDef { tidx: 7, c1: 8, c2: 9 },
    RetDef { tidx: 2, c1: 3, c2: 4 },
    RetDef { tidx: 5, c1: 6, c2: 7 },
    RetDef { tidx: 8, c1: 9, c2: 1 },
];

static mut G_LOG_SUM: u16 = 0;
static mut G_SHOW: u8 = 0;
static mut G_B: u8 = 0;
static mut G_C: u8 = 0;
static mut G_D: u8 = 0;
static mut G_E: u8 = 0;

#[inline(never)]
pub fn render_reticles_ix() {
    for s in 0u8..6u8 {
        let rd: &RetDef = &RET_DEFS[s];
        _update_reticle_slot(s, G_SHOW, rd.tidx, rd.c1, rd.c2);
    }
}

#[inline(never)]
pub fn render_reticles_all_ram() {
    for s in 0u8..6u8 {
        _update_reticle_slot(s, G_B, G_C, G_D, G_E);
    }
}

pub fn main() -> u8 {
    G_LOG_SUM = 0u16;
    G_SHOW = 3u8;
    render_reticles_ix();
    // Weighted sum: A + 2*B + 3*C + 4*D + 5*E
    // sum(s) = 15
    // sum(show) = 6*3 = 18 -> *2 = 36
    // sum(tidx) = 1+4+7+2+5+8 = 27 -> *3 = 81
    // sum(c1) = 2+5+8+3+6+9 = 33 -> *4 = 132
    // sum(c2) = 3+6+9+4+7+1 = 30 -> *5 = 150
    // total = 15 + 36 + 81 + 132 + 150 = 414
    if G_LOG_SUM != 414u16 {
        return 1u8;
    }

    G_LOG_SUM = 0u16;
    G_B = 2u8;
    G_C = 5u8;
    G_D = 7u8;
    G_E = 11u8;
    render_reticles_all_ram();
    // sum(s) = 15
    // per-iter non-A = 2*2 + 3*5 + 4*7 + 5*11 = 4 + 15 + 28 + 55 = 102
    // total = 15 + 6 * 102 = 627
    if G_LOG_SUM != 627u16 {
        return 2u8;
    }
    0u8
}
"#;
    let ext_asm = r#"
_update_reticle_slot:
    ; Accumulate A + 2*B + 3*C + 4*D + 5*E into G_LOG_SUM, and clobber BC/DE.
    push de
    ld h, 0x00
    ld l, a
    ld d, 0x00
    ld e, b
    add hl, de
    add hl, de
    ld e, c
    add hl, de
    add hl, de
    add hl, de
    pop bc          ; B = orig D, C = orig E
    ld e, b
    add hl, de
    add hl, de
    add hl, de
    add hl, de
    ld e, c
    add hl, de
    add hl, de
    add hl, de
    add hl, de
    add hl, de
    ex de, hl
    ld hl, (G_LOG_SUM)
    add hl, de
    ld (G_LOG_SUM), hl
    ld bc, 0xA55A
    ld de, 0x5AA5
    ret
"#;
    for goal in [aun_ir::OptGoal::Size, aun_ir::OptGoal::Speed] {
        let mut prog = aun_front::compile_str(0, src).expect("front #585");
        prog.opt_goal = goal;
        let cfg = aun_ir::opt::OptConfig::z80();
        aun_ir::opt::optimize_program_with_config(&mut prog, &cfg);
        aun_ir::opt::strip_disabled_asserts(&mut prog, &cfg, |_| false);
        let out = aun_z80::compile_z80_with_options(&prog, &[ext_asm], CompileOptions::release())
            .expect("z80 #585");

        let extract = |fn_name: &str| -> String {
            let label = format!("{fn_name}:");
            let prefix = format!("{fn_name}_");
            out.asm_listing
                .lines()
                .skip_while(|l| l.trim() != label)
                .skip(1)
                .take_while(|l| {
                    let t = l.trim();
                    !t.ends_with(':') || t.starts_with(&prefix)
                })
                .collect::<Vec<_>>()
                .join("\n")
        };

        let ix_body = extract("render_reticles_ix");
        // Only the 1 global read (`G_SHOW`) should touch `__aun_ram`; zero spills/stores of `s`!
        let ix_ram_stores = ix_body
            .lines()
            .filter(|l| l.trim().starts_with("ld (__aun_ram"))
            .count();
        let ix_ram_ops = ix_body.lines().filter(|l| l.contains("__aun_ram")).count();
        let ix_push_af = ix_body.lines().filter(|l| l.trim() == "push af").count();
        assert_eq!(
            ix_ram_stores, 0,
            "issue #585 ({goal:?}): expected 0 __aun_ram stores (spills) in render_reticles_ix:\n{ix_body}"
        );
        assert_eq!(
            ix_ram_ops, 1,
            "issue #585 ({goal:?}): expected only 1 __aun_ram access (G_SHOW) in render_reticles_ix:\n{ix_body}"
        );
        assert_eq!(
            ix_push_af, 0,
            "issue #585 ({goal:?}): expected 0 push af in render_reticles_ix:\n{ix_body}"
        );

        let all_ram_body = extract("render_reticles_all_ram");
        // Only the 4 global reads (`G_B`, `G_C`, `G_D`, `G_E`) should touch `__aun_ram`;
        // zero spills/stores of `s`!
        let all_ram_stores = all_ram_body
            .lines()
            .filter(|l| l.trim().starts_with("ld (__aun_ram"))
            .count();
        let all_ram_ops = all_ram_body
            .lines()
            .filter(|l| l.contains("__aun_ram"))
            .count();
        assert_eq!(
            all_ram_stores, 0,
            "issue #585 ({goal:?}): expected 0 __aun_ram stores (spills) in render_reticles_all_ram:\n{all_ram_body}"
        );
        assert!(
            all_ram_ops <= 4,
            "issue #585 ({goal:?}): expected at most 4 __aun_ram accesses (G_B..G_E, or fewer via #623 HL walk) in render_reticles_all_ram, got {all_ram_ops}:\n{all_ram_body}"
        );

        let mut cpu = Z80::new();
        let mut hal = MockHal::default();
        cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
            .copy_from_slice(&out.resident_bin);
        cpu.call(&mut hal, out.symbols["main"], 0, 100_000);
        assert_eq!(
            cpu.a, 0,
            "issue #585 ({goal:?}) Z80 runtime failed at check {}:\nix:\n{ix_body}\nall_ram:\n{all_ram_body}",
            cpu.a
        );
    }
}

#[test]
fn issue699_non_naked_in_stack_params_work_from_aun_and_asm() {
    let src = r#"
pub struct HitFlash {
    timer: u8,
    x_px: u8,
    y_px: u16,
    color: u8,
}
pub struct State {
    flash_next: u8,
    flashes: [HitFlash; 4],
}
static mut G_STATE: State @ 0xD000;
static mut MIX_RES: [u16; 2] @ 0xD100;

#[inline(never)]
#[export("_physics_add_flash")]
pub fn _physics_add_flash(x_px: u8 in stack, y_px: u16 in stack, color: u8 in stack) {
    let idx: u8 = G_STATE.flash_next;
    G_STATE.flash_next = (idx +% 1u8) & 3u8;
    let f: &mut HitFlash = &mut G_STATE.flashes[idx];
    f.timer = 2u8;
    f.x_px = x_px;
    f.y_px = y_px;
    f.color = color;
}

#[inline(never)]
#[export("_mix_add")]
pub fn _mix_add(a: u8 in A, b: u16 in stack, c: u8 in stack, d: u8 in stack) -> u16 in HL {
    (a as u16) +% b +% (c as u16) +% (d as u16)
}

#[export("_main")]
pub fn main() {
    // 1. Call all-stack fn from Aun
    _physics_add_flash(0x12u8, 0x3456u16, 0x78u8);
    // 2. Call all-stack fn from asm (push color, y_px, x_px right-to-left)
    asm!("
        ld a, 0xCD
        push af
        inc sp
        ld hl, 0x9ABC
        push hl
        ld a, 0xEF
        push af
        inc sp
        call _physics_add_flash
    ", clobbers(A, F, B, C, D, E, H, L));
    // 3. Call mixed reg+stack fn from Aun
    MIX_RES[0] = _mix_add(10u8, 0x1000u16, 20u8, 30u8);
    // 4. Call mixed reg+stack fn from asm (a=5 in A, b=0x2000, c=7, d=9 on stack)
    asm!("
        ld a, 9
        push af
        inc sp
        ld a, 7
        push af
        inc sp
        ld hl, 0x2000
        push hl
        ld a, 5
        call _mix_add
        ld (0xD102), hl
    ", clobbers(A, F, B, C, D, E, H, L));
}
"#;
    let prog = aun_front::compile_str(0, src).expect("issue #699 front-end should accept in stack");
    let out = aun_z80::compile_z80_with_options(
        &prog,
        &[],
        CompileOptions {
            ram_base: 0xC000,
            ..CompileOptions::release()
        },
    )
    .expect("issue #699 z80 codegen should succeed");

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.ix = 0x55AA;
    cpu.iy = 0xAA55;
    cpu.call(&mut hal, out.symbols["_main"], 0, 200_000);
    assert_eq!(cpu.sp, 0xF000, "SP must be balanced after callee-pop calls");
    assert_eq!(cpu.ix, 0x55AA, "IX must be preserved");
    assert_eq!(cpu.iy, 0xAA55, "IY must be preserved");

    // G_STATE.flash_next == 2
    assert_eq!(cpu.read8(0xD000), 2);
    // flashes[0] @ 0xD001: timer=2, x_px=0x12, y_px=0x3456, color=0x78
    assert_eq!(cpu.read8(0xD001), 2);
    assert_eq!(cpu.read8(0xD002), 0x12);
    assert_eq!(cpu.read16(0xD003), 0x3456);
    assert_eq!(cpu.read8(0xD005), 0x78);
    // flashes[1] @ 0xD006: timer=2, x_px=0xEF, y_px=0x9ABC, color=0xCD
    assert_eq!(cpu.read8(0xD006), 2);
    assert_eq!(cpu.read8(0xD007), 0xEF);
    assert_eq!(cpu.read16(0xD008), 0x9ABC);
    assert_eq!(cpu.read8(0xD00A), 0xCD);
    assert!(
        out.stack_analysis
            .function_bounds
            .contains_key("_physics_add_flash"),
        "expected static stack bound for _physics_add_flash, unknowns={:?}",
        out.stack_analysis.unknowns
    );
    assert!(
        out.stack_analysis.function_bounds.contains_key("_mix_add"),
        "expected static stack bound for _mix_add, unknowns={:?}",
        out.stack_analysis.unknowns
    );
    // MIX_RES[0] = 10 + 0x1000 + 20 + 30 = 0x103C
    assert_eq!(cpu.read16(0xD100), 0x103C);
    // MIX_RES[1] = 5 + 0x2000 + 7 + 9 = 0x2015
    assert_eq!(cpu.read16(0xD102), 0x2015);
}

#[test]
fn z80_e2e_slice_params_are_split_into_registers() {
    let src = format!(
        r#"
        static mut OUT: [u8; 8] = [0u8; 8];
        const LONG: [u8; 300] = [3u8; 300];

        #[inline(never)]
        fn sum_at(base: u8, s: &const [u8]) -> u16 {{
            let mut sum: u16 = base as u16;
            let mut i: u16 = 0u16;
            while i < s.len() {{
                sum = sum +% (s[i] as u16);
                i = i +% 1u16;
            }}
            sum
        }}

        #[inline(never)]
        fn forward(s: &const [u8], extra: u8) -> u16 {{
            sum_at(extra, s) +% s.len()
        }}

        #[inline(never)]
        fn wide(s: &const [u8]) -> u16 {{
            sum_at(0u8, s)
        }}

        #[inline(never)]
        fn fill(dst: &mut [u8], v: u8) {{
            let mut i: u16 = 0u16;
            while i < dst.len() {{
                dst[i] = v +% (i as u8);
                i = i +% 1u16;
            }}
        }}

        #[inline(never)]
        fn late(a: u8, b: u8, c: u8, s: &const [u8], d: u8) -> u16 {{
            sum_at(a +% b +% c, s) +% (d as u16)
        }}

        struct Holder {{
            text: &const [u8],
        }}

        #[inline(never)]
        pub fn public_len(s: &const [u8]) -> u16 {{
            s.len()
        }}

        #[inline(never)]
        fn identity(s: &const [u8]) -> &const [u8] {{
            s
        }}

        #[inline(never)]
        fn rebuilt(s: &const [u8]) -> u16 {{
            let h: Holder = Holder {{ text: s }};
            public_len(s) +% sum_at(0u8, h.text) +% sum_at(0u8, identity(s))
        }}

        pub fn run(seed: u8) -> u16 {{
            fill(&mut OUT, seed);
            let chosen: &const [u8] = if seed > 4u8 {{ b"{long}" }} else {{ b"xy" }};
            let mut acc: u16 = forward(b"ABC", seed) +% forward(b"", 7u8);
            acc = acc +% wide(&LONG) +% sum_at(1u8, chosen);
            acc = acc +% late(seed, 2u8, 3u8, b"hi", seed);
            acc = acc +% rebuilt(b"MN");
            acc +% sum_at(seed, &OUT)
        }}
    "#,
        long = "z".repeat(40)
    );
    let sum = |s: &[u8]| s.iter().map(|&b| u16::from(b)).sum::<u16>();
    let expected = |seed: u8| {
        let out: Vec<u8> = (0..8).map(|i| seed.wrapping_add(i)).collect();
        let chosen = if seed > 4 {
            "z".repeat(40)
        } else {
            "xy".into()
        };
        let forward = u16::from(seed) + sum(b"ABC") + 3 + 7;
        let late = u16::from(seed.wrapping_add(5)) + sum(b"hi") + u16::from(seed);
        forward
            + 900
            + 1
            + sum(chosen.as_bytes())
            + late
            + 2
            + 2 * sum(b"MN")
            + u16::from(seed)
            + sum(&out)
    };
    for (tag, opts) in [
        ("slice_rel", CompileOptions::release()),
        ("slice_dbg", CompileOptions::default()),
    ] {
        let (sdas, got) = run_seeds(tag, &src, opts, &[0, 9, 250]);
        assert_eq!(got, [expected(0), expected(9), expected(250)], "{tag}");
        // `forward(b"ABC", seed)`: pointer in HL, 8-bit length in E.
        assert!(sdas.contains("ld e, #0x03"), "{tag}:\n{sdas}");
    }
}

#[test]
fn z80_e2e_issue570_extern_call_reg_reuse_and_live_a_first() {
    let src = r#"
        extern "asm" {
            fn push_xor_line(
                x0: u8 in d,
                y0: u8 in e,
                x1: u8 in b,
                y1: u8 in c,
                color: u8 in a,
            ) @ 0x4000 clobbers(af, bc, de, hl);
        }
        static mut G_X: u8 = 0u8;
        static mut G_Y: u8 = 0u8;
        static mut G_RES: [u8; 5] @ 0xE000 = [0u8; 5];

        #[inline(never)]
        pub fn draw_cross(dx: u8) {
            let sx: u8 = G_X +% dx;
            let sy: u8 = G_Y +% 4u8;
            push_xor_line(sx -% 2u8, sy, sx +% 2u8, sy, 7u8);
        }

        pub fn main() -> u8 {
            G_X = 20u8;
            G_Y = 30u8;
            draw_cross(10u8);
            // sx = 30, sy = 34 -> D=28, E=34, B=32, C=34, A=7
            if G_RES[0] != 28u8 { return 1; }
            if G_RES[1] != 34u8 { return 2; }
            if G_RES[2] != 32u8 { return 3; }
            if G_RES[3] != 34u8 { return 4; }
            if G_RES[4] != 7u8 { return 5; }
            0u8
        }
    "#;
    let mut prog = aun_front::compile_str(0, src).expect("front #570");
    prog.opt_goal = aun_ir::OptGoal::Size;
    let out =
        aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::default()).expect("z80 #570");

    let fn_asm: String = out
        .asm_listing
        .lines()
        .skip_while(|l| l.trim() != "draw_cross:")
        .skip(1)
        .take_while(|l| {
            let t = l.trim();
            !t.ends_with(':') || t.starts_with("draw_cross_")
        })
        .collect::<Vec<_>>()
        .join("\n");
    // Must not stack-spill A via `push af` / `pop af` and must reuse `E` into `C` (`ld c, e`).
    assert!(
        !fn_asm.contains("push af") && !fn_asm.contains("pop af"),
        "issue #570: draw_cross must not emit push af / pop af shuffle:\n{fn_asm}"
    );
    assert!(
        fn_asm.contains("ld c, e") || fn_asm.contains("ld e, c"),
        "issue #570: draw_cross should reuse already-loaded sy register (`ld c, e`):\n{fn_asm}"
    );

    // Install Z80 stub at 0x4000: store D, E, B, C, A into 0xE000..0xE004 and ret.
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    let stub: [u8; 20] = [
        0x32, 0x04, 0xE0, // ld (0xE004), a
        0x7A, // ld a, d
        0x32, 0x00, 0xE0, // ld (0xE000), a
        0x7B, // ld a, e
        0x32, 0x01, 0xE0, // ld (0xE001), a
        0x78, // ld a, b
        0x32, 0x02, 0xE0, // ld (0xE002), a
        0x79, // ld a, c
        0x32, 0x03, 0xE0, // ld (0xE003), a
        0xC9, // ret
    ];
    cpu.ram[0x4000..0x4000 + stub.len()].copy_from_slice(&stub);
    cpu.call(&mut hal, out.symbols["main"], 0, 100_000);
    assert_eq!(cpu.a, 0, "issue #570 Z80 runtime failed at check {}", cpu.a);
}

#[test]
fn z80_e2e_issue581_loop_iv_in_reg_across_extern_call_reg_args() {
    // Reproduces `render_reticles` (#581):
    // 1. Disjoint loops passing `i` in BOTH `A` and `C` to an `extern "asm"` call taking all
    //    five 8-bit registers `A, B, C, D, E`.
    // 2. A loop passing `i` ONLY in `A` while `B, C, D, E` take constants.
    // Neither loop should spill `i` to `__aun_ram`.
    let src = r#"
extern "asm" {
    fn _update_reticle_slot(
        slot: u8 in A,
        show: u8 in B,
        tidx: u8 in C,
        clr0: u8 in D,
        clr1: u8 in E,
    );
}

static mut G_LOG_SUM: u16 = 0;

#[inline(never)]
pub fn render_reticles(mode: u8) {
    if mode == 0u8 {
        for i in 0u8..5u8 {
            _update_reticle_slot(i, 0u8, i, 4u8, 4u8);
        }
    } else {
        for j in 0u8..4u8 {
            _update_reticle_slot(j, 1u8, 2u8, 4u8, 4u8);
        }
    }
}

pub fn main() -> u8 {
    G_LOG_SUM = 0u16;
    render_reticles(0u8);
    // sum_{i=0..5} (i + 0 + i*2 + 4 + 4) = sum (3*i + 8) = 3*10 + 40 = 70
    if G_LOG_SUM != 70u16 {
        return 1u8;
    }
    G_LOG_SUM = 0u16;
    render_reticles(1u8);
    // sum_{j=0..4} (j + 1 + 2*2 + 4 + 4) = sum (j + 13) = 6 + 52 = 58
    if G_LOG_SUM != 58u16 {
        return 2u8;
    }
    return 0u8;
}
"#;
    let ext_asm = r#"
_update_reticle_slot:
    ; Accumulate A + B + 2*C + D + E into G_LOG_SUM, and clobber B, C, D, E to verify caller-save!
    add a, b
    add a, c
    add a, c
    add a, d
    add a, e
    ld hl, (G_LOG_SUM)
    ld e, a
    ld d, 0x00
    add hl, de
    ld (G_LOG_SUM), hl
    ld bc, 0xA55A
    ld de, 0x5AA5
    ret
"#;
    for goal in [aun_ir::OptGoal::Size, aun_ir::OptGoal::Speed] {
        let mut prog = aun_front::compile_str(0, src).expect("front #581");
        prog.opt_goal = goal;
        aun_ir::opt::optimize_program_with_config(&mut prog, &aun_ir::opt::OptConfig::z80());
        let out = aun_z80::compile_z80_with_options(
            &prog,
            &[ext_asm],
            aun_z80::CompileOptions::default(),
        )
        .expect("z80 #581");
        let body: String = out
            .asm_listing
            .lines()
            .skip_while(|l| l.trim() != "render_reticles:")
            .skip(1)
            .take_while(|l| {
                let t = l.trim();
                !t.ends_with(':') || t.starts_with("render_reticles_")
            })
            .collect::<Vec<_>>()
            .join("\n");
        let ram_ops = body.lines().filter(|l| l.contains("__aun_ram")).count();
        assert_eq!(
            ram_ops, 0,
            "issue #581 ({goal:?}): expected 0 __aun_ram spill ops in render_reticles, got {ram_ops}:\n{body}"
        );
        let mut cpu = Z80::new();
        let mut hal = MockHal::default();
        cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
            .copy_from_slice(&out.resident_bin);
        cpu.call(&mut hal, out.symbols["main"], 0, 100_000);
        assert_eq!(
            cpu.a, 0,
            "issue #581 ({goal:?}) Z80 runtime failed at check {}:\n{body}",
            cpu.a
        );
    }
}

/// #550: inline small multi-arg forwarding wrappers at all call sites and avoid 4-byte
/// `ld bc, (nn)` when reloading a 1-byte spilled `a2` argument into `C`.
#[test]
fn z80_e2e_issue550_multi_arg_wrapper_inlining_and_1b_arg_load() {
    let src = r#"
        static mut ACC: u16 = 0u16;

        #[inline(never)]
        fn sink_5(a: u8, b: u8, c: u8, d: u8, e: u8) {
            ACC = ACC +% (a as u16) +% ((b as u16) << 1) +% ((c as u16) << 2) +% (d as u16) +% (e as u16);
        }

        fn s1_reticle(slot: u8, tidx: u8, active: u8, hi: u8, lo: u8) {
            sink_5(slot, tidx, active, hi, lo);
        }

        #[inline(never)]
        fn render_6(base: u8, active: u8) {
            s1_reticle(0, base, active, 4, 4);
            s1_reticle(1, base +% 1, active, 4, 4);
            s1_reticle(2, base +% 2, active, 5, 5);
            s1_reticle(3, base +% 3, active, 5, 5);
            s1_reticle(4, base +% 4, active, 6, 6);
            s1_reticle(5, base +% 5, active, 6, 6);
        }

        #[inline(never)]
        fn spill_a2_caller(x: u8, y: u8) -> u8 {
            let mut s: u8 = x +% 3;
            let t: u8 = y +% 7;
            // Force `s` and `t` across calls so `a2` reloads from RAM while `a0` is a 1-byte arg.
            sink_5(1, y, s, 2, 3);
            sink_5(2, x, t, 4, 5);
            s = s +% t;
            s
        }

        pub fn main() -> u8 {
            ACC = 0;
            render_6(1, 1);
            // Each call adds slot + 2*(base+slot) + 4*1 + hi + lo:
            // slot 0: 0 + 2 + 4 + 8 = 14
            // slot 1: 1 + 4 + 4 + 8 = 17
            // slot 2: 2 + 6 + 4 + 10 = 22
            // slot 3: 3 + 8 + 4 + 10 = 25
            // slot 4: 4 + 10 + 4 + 12 = 30
            // slot 5: 5 + 12 + 4 + 12 = 33
            // total = 141
            if ACC != 141 { return 1; }
            let r: u8 = spill_a2_caller(10, 20);
            if r != 40 { return 2; }
            // sink_5(1,20,13,2,3) = 1+40+52+5 = 98
            // sink_5(2,10,27,4,5) = 2+20+108+9 = 139
            // total = 141 + 98 + 139 = 378
            if ACC != 378 { return 3; }
            0
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front #550");
    let out =
        aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release()).expect("z80 #550");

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

    let render_asm = slice_fn("render_6");
    assert!(
        !render_asm.contains("call s1_reticle"),
        "expected all 6 calls to s1_reticle wrapper to be inlined:\n{render_asm}"
    );
    assert!(
        !out.asm_listing.contains("\ns1_reticle:"),
        "expected dead private wrapper s1_reticle to be eliminated"
    );

    let caller_asm = slice_fn("spill_a2_caller");
    assert!(
        !caller_asm.contains("ld bc, (__aun_ram"),
        "expected 1-byte spilled arg2 to avoid 4-byte ld bc, (__aun_ram + ...):\n{caller_asm}"
    );

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["main"], 0, 100_000);
    assert_eq!(cpu.a, 0, "issue #550 Z80 runtime failed at check {}", cpu.a);
}

#[test]
fn z80_e2e_issue561_early_return_guard_no_prologue_spills() {
    let src = r#"
        struct State1 {
            time_left: u16,
            fever_timer: u16,
            combo: u8,
        }
        struct Cap {
            fever_gauge: u8,
        }
        struct HudCache {
            prev_tl: u16,
            prev_ft: u16,
            prev_cm: u8,
            prev_fg: u8,
            redraws: u8,
            last_sum: u16,
        }

        pub static mut G_STATE: State1 = State1 { time_left: 0, fever_timer: 0, combo: 0 };
        pub static mut G_CAP: Cap = Cap { fever_gauge: 0 };
        static mut G_HUD: HudCache = HudCache {
            prev_tl: 0,
            prev_ft: 0,
            prev_cm: 0,
            prev_fg: 0,
            redraws: 0,
            last_sum: 0,
        };

        #[inline(never)]
        fn clobber_and_draw(v: u16) {
            G_HUD.redraws = G_HUD.redraws +% 1u8;
            // Mutate G_STATE/G_CAP on the slow path to verify snapshot semantics!
            G_STATE.time_left = G_STATE.time_left +% 1u16;
            G_STATE.combo = G_STATE.combo +% 1u8;
            G_HUD.last_sum = v;
        }

        #[inline(never)]
        pub fn hud_update_time(force: bool) {
            let tl: u16 = G_STATE.time_left;
            let ft: u16 = G_STATE.fever_timer;
            let cm: u8 = G_STATE.combo;
            let fg: u8 = G_CAP.fever_gauge;
            if !force
                && tl == G_HUD.prev_tl
                && ft == G_HUD.prev_ft
                && cm == G_HUD.prev_cm
                && fg == G_HUD.prev_fg
            {
                return;
            }
            G_HUD.prev_tl = tl;
            G_HUD.prev_ft = ft;
            G_HUD.prev_cm = cm;
            G_HUD.prev_fg = fg;
            clobber_and_draw(tl +% ft);
            // Read snapshot values AFTER the mutating slow-path call: must reflect pre-call values!
            G_HUD.last_sum = G_HUD.last_sum +% tl +% (cm as u16) +% (fg as u16);
        }

        pub fn main() -> u8 {
            G_STATE.time_left = 100u16;
            G_STATE.fever_timer = 20u16;
            G_STATE.combo = 5u8;
            G_CAP.fever_gauge = 3u8;
            G_HUD.prev_tl = 100u16;
            G_HUD.prev_ft = 20u16;
            G_HUD.prev_cm = 5u8;
            G_HUD.prev_fg = 3u8;
            G_HUD.redraws = 0u8;
            // Fast path: nothing changed -> must early-return with 0 redraws
            hud_update_time(false);
            if G_HUD.redraws != 0u8 { return 1; }
            // Slow path: force=true -> clobber_and_draw mutates G_STATE, but post-call uses
            // must observe the pre-call snapshots (100+20) + 100 + 5 + 3 = 228.
            hud_update_time(true);
            if G_HUD.redraws != 1u8 { return 2; }
            if G_HUD.last_sum != 228u16 { return 3; }
            // G_STATE was mutated to 101 / 6; calling with force=false now takes slow path.
            hud_update_time(false);
            if G_HUD.redraws != 2u8 { return 4; }
            // (101+20) + 101 + 6 + 3 = 231
            if G_HUD.last_sum != 231u16 { return 5; }
            0
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front #561");
    let out =
        aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release()).expect("z80 #561");

    let fn_asm: String = out
        .asm_listing
        .lines()
        .skip_while(|l| l.trim() != "hud_update_time:")
        .skip(1)
        .take_while(|l| {
            let t = l.trim();
            !t.ends_with(':') || t.starts_with("hud_update_time_")
        })
        .collect::<Vec<_>>()
        .join("\n");
    // Entry block before the first branch must NOT eagerly spill `force` or the 4 static locals.
    let entry_before_branch: String = fn_asm
        .lines()
        .take_while(|l| {
            let t = l.trim();
            !t.starts_with("jr ") && !t.starts_with("jp ")
        })
        .collect::<Vec<_>>()
        .join("\n");
    assert!(
        !entry_before_branch.contains("ld (__aun_ram"),
        "issue #561: entry block before early-return guard must not spill to __aun_ram:\n{fn_asm}"
    );

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["main"], 0, 100_000);
    assert_eq!(cpu.a, 0, "issue #561 Z80 runtime failed at check {}", cpu.a);
}

#[test]
fn z80_e2e_issue620_no_hl_ram_pair_bounce_on_16bit_arg_and_lerp() {
    let src = r#"
        target test : z80 {
            space Rom @ 0x0000..0x3FFF;
            space Ram @ 0xC000..0xDFFF;
            stack Sp  @ 0xDF00..0xDFFF;
        }

        static mut OUT_LO: u8 @ 0xC100;
        static mut OUT_HI: u8 @ 0xC101;
        static mut ARG_A: u8 @ 0xC102;
        static mut ARG_E: u8 @ 0xC103;
        static mut ARG_X: u8 @ 0xC104;

        #[inline(never)]
        fn draw_spr16(a: u8, e: u8, addr: u16, x: u8) {
            OUT_LO = (addr as u8) +% a;
            OUT_HI = ((addr >> 8u16) as u8) +% e +% x;
        }

        #[inline(never)]
        fn caller_helper(base: u16, off: u16) {
            let ptr: u16 = base +% off;
            let a: u8 = ARG_A;
            let e: u8 = ARG_E;
            let x: u8 = ARG_X;
            draw_spr16(a, e, ptr, x);
        }

        pub fn main() {
            ARG_A = 3u8;
            ARG_E = 5u8;
            ARG_X = 7u8;
            caller_helper(0x1230u16, 0x0104u16);
        }
    "#;
    let mut prog = aun_front::compile_str(0, src).expect("front #620");
    prog.opt_goal = aun_ir::OptGoal::Size;
    let out =
        aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release()).expect("z80 #620");
    let asm = &out.asm_listing;
    let fn_start = asm.find("caller_helper:").expect("caller_helper");
    let rest = &asm[fn_start..];
    let fn_end = rest[1..].find("\n\n").map_or(rest.len(), |i| i + 1);
    let body = &rest[..fn_end];
    assert!(
        !body.contains("ld bc, (__aun_ram") && !body.contains("ld de, (__aun_ram"),
        "issue #620: expected no 16-bit __aun_ram spill bounce in caller_helper:\n{body}"
    );

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["main"], 0, 500_000);
    assert_eq!(cpu.ram[0xC100], 0x34u8.wrapping_add(3));
    assert_eq!(cpu.ram[0xC101], 0x13u8.wrapping_add(5).wrapping_add(7));
}

#[test]
fn z80_e2e_issue622_defer_a_call_arg_avoids_push_pop_af() {
    let src = r#"
        target test : z80 {
            space Rom @ 0x0000..0x3FFF;
            space Ram @ 0xC000..0xDFFF;
            stack Sp  @ 0xDF00..0xDFFF;
        }

        struct Slot {
            x0: u8,
            y0: u8,
            x1: u8,
            y1: u8,
            meta: u8,
        }

        static mut SLOT: Slot @ 0xC100;
        static mut SLOT2: Slot @ 0xC120;
        static mut OUT: [u8; 3] @ 0xC110;

        #[inline(never)]
        fn draw_line(col: u8, x0: u8, y0: u8, x1: u8, y1: u8) {
            OUT[0] = col;
            OUT[1] = x0 +% x1;
            OUT[2] = y0 +% y1;
        }

        #[inline(never)]
        fn tele_xor_dash(sl: &mut Slot, ax: u8, ay: u8, bx: u8, by: u8) {
            let col: u8 = sl.meta & 7u8;
            draw_line(col, ax, ay, bx, by);
        }

        pub fn main() {
            SLOT2.meta = 0x11u8;
            tele_xor_dash(&mut SLOT2, 1u8, 2u8, 3u8, 4u8);
            SLOT.meta = 0x55u8;
            tele_xor_dash(&mut SLOT, 10u8, 20u8, 30u8, 40u8);
        }
    "#;
    let mut prog = aun_front::compile_str(0, src).expect("front #622");
    prog.opt_goal = aun_ir::OptGoal::Size;
    let out =
        aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release()).expect("z80 #622");
    let asm = &out.asm_listing;
    let fn_start = asm.find("tele_xor_dash:").expect("tele_xor_dash");
    let rest = &asm[fn_start..];
    let fn_end = rest[1..].find("\n\n").map_or(rest.len(), |i| i + 1);
    let body = &rest[..fn_end];
    assert!(
        !body.contains("push af\n    ld a, (__aun_ram"),
        "issue #622: expected no push af around __aun_ram arg loads in tele_xor_dash:\n{body}"
    );

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["main"], 0, 500_000);
    assert_eq!(&cpu.ram[0xC110..0xC113], &[5, 40, 60]);
}

#[test]
fn z80_e2e_issue627_internal_abi_uses_free_b_d_with_ix_and_runtime_args() {
    let src = r#"
        target test : z80 {
            space Rom @ 0x0000..0x3FFF;
            space Ram @ 0xC000..0xDFFF;
            stack Sp  @ 0xDF00..0xDFFF;
        }

        const SPR: [u8; 4] = [10u8, 20u8, 30u8, 40u8];
        const SPR2: [u8; 4] = [10u8, 20u8, 30u8, 40u8];
        static mut SEC: [u8; 8] @ 0xC100;
        static mut OUT: [u8; 8] @ 0xC120;
        static mut ARGS: [u8; 6] @ 0xC130;

        // Example 1: (u8, u8, ptr, u8) -> A, E, BC, D (runtime color, zero __aun_ram arg spill!)
        #[inline(never)]
        fn draw_spr16(sx: u8, sy: u8, ptr: &const [u8; 4], color: u8) {
            OUT[0] = sx +% sy +% ptr[1] +% color;
        }

        // Example 2: (&mut u8, u8, u8, u8, u8) -> IX, E, C, B, D (zero __aun_ram arg spills!)
        #[inline(never)]
        fn tele_push_sec(sec: &mut u8, x0: u8, y0: u8, x1: u8, color: u8) {
            let idx: u8 = *sec;
            *sec = idx +% 1u8;
            OUT[1] = idx +% x0 +% y0;
            OUT[2] = x1 +% color;
        }

        // Example 3: (u8, u8, u8, u8, u8, u8) -> A, E, C, B, D + 1 spilled arg
        #[inline(never)]
        fn tele_step(slot: u8, x0: u8, y0: u8, x1: u8, y1: u8, color: u8) {
            OUT[3] = slot +% x0 +% y0;
            OUT[4] = x1 +% y1 +% color;
        }

        #[inline(never)]
        fn driver() {
            draw_spr16(ARGS[0], ARGS[1], &SPR2, ARGS[2]);
            draw_spr16(ARGS[0], ARGS[1], &SPR, ARGS[2]);
            tele_push_sec(&mut SEC[0], ARGS[0], ARGS[1], ARGS[2], ARGS[3]);
            tele_step(ARGS[0], ARGS[1], ARGS[2], ARGS[3], ARGS[4], ARGS[5]);
        }

        pub fn main() {
            SEC[0] = 2u8;
            ARGS[0] = 3u8;
            ARGS[1] = 5u8;
            ARGS[2] = 7u8;
            ARGS[3] = 11u8;
            ARGS[4] = 13u8;
            ARGS[5] = 17u8;
            driver();
        }
    "#;
    let mut prog = aun_front::compile_str(0, src).expect("front #627");
    prog.opt_goal = aun_ir::OptGoal::Size;
    let out =
        aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release()).expect("z80 #627");
    let asm = &out.asm_listing;
    let fn_start = asm.find("driver:").expect("driver");
    let rest = &asm[fn_start..];
    let fn_end = rest[1..].find("\n\n").map_or(rest.len(), |i| i + 1);
    let body = &rest[..fn_end];
    // Neither `draw_spr16` nor `tele_push_sec` should spill any argument to `__aun_ram`!
    // Only `tele_step`'s 6th argument (`color`) should write a single `__aun_ram` slot.
    let ram_arg_stores = body.matches("ld (__aun_ram").count();
    assert!(
        ram_arg_stores <= 1,
        "issue #627: expected at most 1 __aun_ram arg store across all 3 calls (only 6th arg of tele_step), got {ram_arg_stores}:\n{body}"
    );
    assert!(
        !body.contains("ex (sp), hl"),
        "issue #627: expected direct loading into B/D without stack staging:\n{body}"
    );

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["main"], 0, 500_000);
    assert_eq!(cpu.ram[0xC100], 3);
    assert_eq!(cpu.ram[0xC120], 3 + 5 + 20 + 7);
    assert_eq!(cpu.ram[0xC121], 2 + 3 + 5);
    assert_eq!(cpu.ram[0xC122], 7 + 11);
    assert_eq!(cpu.ram[0xC123], 3 + 5 + 7);
    assert_eq!(cpu.ram[0xC124], 11 + 13 + 17);
}

#[test]
fn z80_e2e_issue627_callee_keeps_untouched_d_and_tail_call_reg_args() {
    let src = r#"
        target test_t : z80 {
            space Rom : code @ 0x0000..0x7FFF;
            space Ram : ram  @ 0xC000..0xDFFF;
            stack Stack      @ 0xDF00..0xDFFF;
        }

        const SPR: [u8; 4] = [10u8, 20u8, 30u8, 40u8];
        const SPR2: [u8; 4] = [10u8, 20u8, 30u8, 40u8];
        static mut SEC: [u8; 2] @ 0xC100;
        static mut ARGS: [u8; 8] @ 0xC110;
        static mut OUT: [u8; 8] @ 0xC120;

        #[inline(never)]
        fn push_xor_mask(color: u8, col: u8, row: u8, ptr: &const [u8; 4]) {
            OUT[0] = color;
            OUT[1] = col;
            OUT[2] = row;
            OUT[3] = ptr[1];
        }

        // Mirrors `s5b_draw_spr16`: `color` arrives in `D` and is untouched until the tail call!
        #[inline(never)]
        fn draw_spr16(sx: u8, sy: u8, ptr: &const [u8; 4], color: u8) {
            if sx >= 200u8 || sy >= 200u8 {
                return;
            }
            let col: u8 = sx >> 3u8;
            let row: u8 = sy +% 4u8;
            push_xor_mask(color, col, row, ptr);
        }

        #[inline(never)]
        fn tele_step(slot: u8, x0: u8, y0: u8, x1: u8, y1: u8, color: u8) {
            OUT[4] = slot;
            OUT[5] = x0 +% y0;
            OUT[6] = x1 +% y1;
            OUT[7] = color;
        }

        // Mirrors `s5b_tele_push_sec`: early-return guard `if *sec >= 10 { return; }` + tail call
        // with incoming `(E, C, B, D)` already matching `tele_step`!
        #[inline(never)]
        fn tele_push_sec(sec: &mut u8, x0: u8, y0: u8, x1: u8, color: u8) {
            let s: u8 = *sec;
            if s >= 10u8 {
                return;
            }
            *sec = s +% 1u8;
            tele_step(s, x0, y0, x1, 0xA6u8, color);
        }

        #[inline(never)]
        fn driver() {
            draw_spr16(ARGS[0], ARGS[1], &SPR2, ARGS[2]);
            draw_spr16(ARGS[0], ARGS[1], &SPR, ARGS[2]);
            tele_push_sec(&mut SEC[0], ARGS[0], ARGS[1], ARGS[2], ARGS[3]);
            // Early-return path: SEC[1] == 10 must not overwrite OUT[4..8].
            tele_push_sec(&mut SEC[1], 99u8, 99u8, 99u8, 99u8);
        }

        pub fn main() {
            SEC[0] = 3u8;
            SEC[1] = 10u8;
            ARGS[0] = 24u8;
            ARGS[1] = 10u8;
            ARGS[2] = 7u8;
            ARGS[3] = 5u8;
            driver();
        }
    "#;
    let mut prog = aun_front::compile_str(0, src).expect("front #627 callee");
    prog.opt_goal = aun_ir::OptGoal::Size;
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("z80 #627 callee");
    let asm = &out.asm_listing;
    let slice_fn = |name: &str, next: &str| -> String {
        let needle = format!("{name}:\n");
        let start = asm
            .find(&needle)
            .unwrap_or_else(|| panic!("missing {name}"));
        let rest = &asm[start..];
        let end = rest
            .find(&format!("\n{next}:\n"))
            .or_else(|| rest[1..].find("\n\n").map(|i| i + 1))
            .unwrap_or(rest.len());
        rest[..end].to_string()
    };

    // 1. `draw_spr16`: `color` in `D` must NOT be spilled to `__aun_ram` at entry!
    let spr_body = slice_fn("draw_spr16", "tele_push_sec");
    let spr_u8_spills = spr_body
        .lines()
        .filter(|l| l.contains("ld (__aun_ram") && l.trim_end().ends_with(", a"))
        .count();
    assert_eq!(
        spr_u8_spills, 0,
        "issue #627: draw_spr16 must not spill D (u8) to __aun_ram:\n{spr_body}"
    );
    let d_clobbered_before_tail = spr_body
        .lines()
        .take_while(|l| l.trim() != "ld a, d")
        .any(|l| {
            let t = l.trim();
            t.starts_with("ld d,") || t.starts_with("ld de,") || t.starts_with("pop de")
        });
    assert!(
        spr_body.contains("ld a, d")
            && spr_body.contains("jp push_xor_mask")
            && !d_clobbered_before_tail,
        "issue #627: draw_spr16 should keep color in D untouched until tail call:\n{spr_body}"
    );

    // 2. `tele_push_sec`: ZERO spills before `ret nc`, NO stack gymnastics `ex (sp), hl`,
    // and only the single 6th-arg store for `tele_step`!
    let push_body = slice_fn("tele_push_sec", "tele_step");
    let ret_pos = push_body
        .find("ret nc")
        .unwrap_or_else(|| panic!("expected early-return `ret nc` in tele_push_sec:\n{push_body}"));
    let before_ret = &push_body[..ret_pos];
    assert!(
        !before_ret.contains("__aun_ram"),
        "issue #627: tele_push_sec must not spill reg args before early-return guard:\n{push_body}"
    );
    assert!(
        !push_body.contains("ex (sp), hl"),
        "issue #627: tele_push_sec must not use stack gymnastics for tail-call reg args:\n{push_body}"
    );
    let push_ram_stores = push_body.matches("ld (__aun_ram").count();
    assert!(
        push_ram_stores <= 1,
        "issue #627: tele_push_sec should only store tele_step's 6th arg to __aun_ram, got {push_ram_stores}:\n{push_body}"
    );

    // Runtime verification on Z80 emulator!
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["main"], 0, 500_000);
    assert_eq!(cpu.ram[0xC100], 4); // SEC[0] incremented 3 -> 4
    assert_eq!(cpu.ram[0xC101], 10); // SEC[1] unchanged (early return)
    assert_eq!(cpu.ram[0xC120], 7); // color
    assert_eq!(cpu.ram[0xC121], 3); // 24 >> 3
    assert_eq!(cpu.ram[0xC122], 14); // 10 + 4
    assert_eq!(cpu.ram[0xC123], 20); // SPR[1]
    assert_eq!(cpu.ram[0xC124], 3); // old_s = 3
    assert_eq!(cpu.ram[0xC125], 24 + 10); // x0 + y0
    assert_eq!(cpu.ram[0xC126], 7u8.wrapping_add(0xA6)); // x1 + 0xA6
    assert_eq!(cpu.ram[0xC127], 5); // color
}

#[test]
fn z80_e2e_issue642_direct_loads_and_stores_for_extern_asm_statics() {
    let ext_s = "\
    .area _DATA
    .globl _ext_x
    .globl _ext_b
    .globl _ext_pair
_ext_x::
    .ds 2
_ext_b::
    .ds 1
_ext_pair::
    .ds 4
";
    let src = r#"
struct Pair {
    lo: i16,
    hi: i16,
}

#[no_callback]
extern "asm" {
    static mut _ext_x: i16;
    static mut _ext_b: u8;
    static mut _ext_pair: Pair;
}

#[inline(never)]
pub fn read_ext16() -> i16 {
    _ext_x +% 1i16
}

#[inline(never)]
pub fn write_ext16(v: i16) {
    _ext_x = v;
}

#[inline(never)]
pub fn read_ext8() -> u8 {
    _ext_b +% 3u8
}

#[inline(never)]
pub fn write_ext8(v: u8) {
    _ext_b = v;
}

#[inline(never)]
pub fn read_ext_pair_hi() -> i16 {
    _ext_pair.hi
}

pub fn main() -> i16 {
    write_ext16(1000i16);
    write_ext8(40u8);
    _ext_pair.lo = 10i16;
    _ext_pair.hi = 250i16;
    read_ext16() +% (read_ext8() as i16) +% read_ext_pair_hi()
}
"#;
    let prog = aun_front::compile_str(0, src).expect("front #642");
    let (sdas, _, _) = aun_z80::compile_z80_sdasz80("issue642", &prog, CompileOptions::release())
        .expect("sdasz80 #642");
    assert!(
        sdas.contains("ld hl, (_ext_x)") && !sdas.contains("ld hl, #_ext_x"),
        "issue #642: sdasz80 must use direct `ld hl, (_ext_x)`:\n{sdas}"
    );
    assert!(
        sdas.contains("ld (_ext_x), hl"),
        "issue #642: sdasz80 must use direct `ld (_ext_x), hl`:\n{sdas}"
    );
    assert!(
        sdas.contains("ld a, (_ext_b)") && sdas.contains("ld (_ext_b), a"),
        "issue #642: sdasz80 must use direct 8-bit `ld a, (_ext_b)` / `ld (_ext_b), a`:\n{sdas}"
    );
    assert!(
        sdas.contains("ld hl, (_ext_pair + 2)"),
        "issue #642: sdasz80 must use direct offset load `ld hl, (_ext_pair + 2)`:\n{sdas}"
    );

    // Binary link + Z80 VM execution verification.
    let out = aun_z80::compile_z80_with_options(
        &prog,
        &[ext_s],
        CompileOptions {
            code_origin: 0x0100,
            ram_base: 0xC000,
            ..CompileOptions::release()
        },
    )
    .expect("bin link #642");
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["main"], 0, 500_000);
    assert_eq!(cpu.hl() as i16, 1001 + 43 + 250);
}

#[test]
fn issue812_in_stack_param_prologue_marks_bc_clobbered_in_ipra() {
    let src = r#"
static mut TBL: [u16; 4] = [10u16, 20u16, 30u16, 40u16];
static mut OUT: [u8; 3] = [0u8; 3];

#[inline(never)]
pub fn callee(idx: u8 in A, p1: &mut u8 in DE, p2: &mut u16 in stack) {
    if idx >= 4u8 {
        return;
    }
    let v: u16 = TBL[idx];
    *p1 = v as u8;
    *p2 = v +% 1u16;
}

#[inline(never)]
pub fn caller(slot: u8, idx: u8, c0: u8, c1: u8) -> u8 {
    let mut want: u8 = if slot == 0u8 { c0 } else { c1 };
    if want != 0u8 {
        let mut a: u8 = 0u8;
        let mut b: u16 = 0u16;
        callee(idx, &mut a, &mut b);
        if a == 99u8 {
            want = 0u8;
        }
    }
    want
}

pub fn main() {
    OUT[0] = caller(0u8, 1u8, 0x42u8, 0x77u8);
    OUT[1] = caller(1u8, 2u8, 0x42u8, 0x77u8);
    OUT[2] = caller(0u8, 0u8, 0u8, 0x77u8);
}
"#;
    let prog = aun_front::compile_str(0, src).expect("front #812");
    let out = aun_z80::compile_z80_with_options(
        &prog,
        &[],
        CompileOptions {
            code_origin: 0x0100,
            ram_base: 0xC000,
            ..CompileOptions::release()
        },
    )
    .expect("z80 #812");
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["__aun_start"], 0, 500_000);
    let out_addr = out.symbols["OUT"] as usize;
    assert_eq!(
        &cpu.ram[out_addr..out_addr + 3],
        &[0x42, 0x77, 0x00],
        "issue #812: caller's live `want` must survive `in stack` callee prologue:\n{}",
        out.asm_listing
    );
}

#[test]
fn issue819_wpo_abi_sequential_array_params_avoid_ix_iy_and_ram_spill() {
    let src = r#"
#[inline(never)]
fn set_pal_wpo(pal_rb: &[u8; 8], pal_g: &[u8; 8]) {
    let mut flags: u8 = if (pal_g[0u8] & 0x06u8) == 0x06u8 { 0x80u8 } else { 0u8 };
    for i in 0u8..8u8 {
        let port: u8 = 0x54u8 +% i;
        let rb: u8 = pal_rb[i];
        io_out(port, rb);
        let g: u8 = pal_g[i];
        io_out(port, g);
        flags |= (rb & 0x24u8) | (g & 0x04u8);
    }
    let hide: bool = (flags & 0x80u8) != 0u8 || flags == 0u8;
    io_out(0x53u8, hide as u8);
}

#[inline(never)]
pub fn set_pal_fixed(pal_rb: &[u8; 8] in HL, pal_g: &[u8; 8] in DE) {
    let mut flags: u8 = if (pal_g[0u8] & 0x06u8) == 0x06u8 { 0x80u8 } else { 0u8 };
    for i in 0u8..8u8 {
        let port: u8 = 0x54u8 +% i;
        let rb: u8 = pal_rb[i];
        io_out(port, rb);
        let g: u8 = pal_g[i];
        io_out(port, g);
        flags |= (rb & 0x24u8) | (g & 0x04u8);
    }
    let hide: bool = (flags & 0x80u8) != 0u8 || flags == 0u8;
    io_out(0x53u8, hide as u8);
}

const A: [u8; 8] = [0u8; 8];
const B: [u8; 8] = [1u8; 8];

pub fn main() {
    set_pal_wpo(&A, &B);
    set_pal_wpo(&B, &A);
    set_pal_fixed(&A, &B);
}
"#;
    let prog = aun_front::compile_str(0, src).expect("front #819");
    let out = aun_z80::compile_z80_with_options(
        &prog,
        &[],
        CompileOptions {
            code_origin: 0x0100,
            ram_base: 0x8000,
            ..CompileOptions::release()
        },
    )
    .expect("z80 #819");
    let wpo_asm = out
        .asm_listing
        .split("\nset_pal_wpo:\n")
        .nth(1)
        .unwrap()
        .split("\nset_pal_fixed:\n")
        .next()
        .unwrap();
    assert!(
        !wpo_asm.contains("push iy")
            && !wpo_asm.contains("push ix")
            && !wpo_asm.contains("__aun_ram"),
        "issue #819: set_pal_wpo must not use IX/IY or spill to __aun_ram:\n{wpo_asm}"
    );
}

#[test]
fn issue959_partial_ix_param_with_far_field_and_subfield_call() {
    let src = r#"
struct Sub {
    x: u8,
    y: u8,
}

struct BigState {
    a: u8,
    b: u8,
    c: u8,
    d: u8,
    sub: Sub,
    pad: [u8; 126],
    far_flag: u8,
}

#[inline(never)]
fn bump_sub(sub: &mut Sub) {
    sub.x = sub.x +% 3u8;
    sub.y = sub.y +% 5u8;
}

#[inline(never)]
pub fn step(s: &mut BigState) {
    if s.far_flag == 0u8 {
        s.a = s.a +% 1u8;
        s.b = s.b +% 1u8;
        s.c = s.c +% 1u8;
        s.d = s.d +% 1u8;
        bump_sub(&mut s.sub);
        s.far_flag = 1u8;
    }
}

static mut S0: BigState;
static mut S1: BigState;

pub fn main() -> u8 {
    S0.a = 10u8;
    S0.b = 20u8;
    S0.c = 30u8;
    S0.d = 40u8;
    S0.sub.x = 1u8;
    S0.sub.y = 2u8;
    S0.far_flag = 0u8;
    step(&mut S0);
    // Second call should be a no-op because `far_flag` is now 1.
    step(&mut S0);
    // Touch S1 so bump_sub is non-singleton as well.
    S1.far_flag = 0u8;
    step(&mut S1);
    let sum: u8 = S0.a +% S0.b +% S0.c +% S0.d +% S0.sub.x +% S0.sub.y +% S0.far_flag;
    // (11 + 21 + 31 + 41) + (4 + 7) + 1 = 104 + 11 + 1 = 116
    sum
}
"#;
    let mut prog = aun_front::compile_str(0, src).expect("front #959");
    prog.opt_goal = aun_ir::OptGoal::Size;
    let out = aun_z80::compile_z80_with_options(
        &prog,
        &[],
        CompileOptions {
            code_origin: 0x0100,
            ram_base: 0x8000,
            ..CompileOptions::release()
        },
    )
    .expect("z80 #959");

    let step_asm = out
        .asm_listing
        .split("\nstep:\n")
        .nth(1)
        .unwrap()
        .split("\nmain:\n")
        .next()
        .unwrap();
    assert!(
        (step_asm.contains("inc (ix + 0)")
            && step_asm.contains("inc (ix + 1)")
            && step_asm.contains("inc (ix + 2)")
            && step_asm.contains("(ix + 3)"))
            || step_asm.matches("inc (hl)\n    inc hl").count() == 4,
        "issue #959: in-range fields must share one pointer despite far_flag (> +124) and &mut s.sub call:\n{step_asm}"
    );

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["__aun_start"], 0, 100_000);
    assert_eq!(cpu.a, 116u8, "issue #959 runtime mismatch");
}

#[test]
fn repeated_register_input_survives_calls_that_destroy_its_pair() {
    let src = r#"
extern "asm" {
    fn consume(x: u8 in C) @ 0x4000 clobbers(af, bc, de, hl);
}

#[inline(never)]
pub fn repeat(n: u8, v: u8) {
    for _i in 0u8..n {
        consume(v);
        consume(v);
    }
}

pub fn main() {
    repeat(5u8, 7u8);
}
"#;
    let mut prog = aun_front::compile_str(0, src).unwrap();
    prog.opt_goal = aun_ir::OptGoal::Size;
    for no_shadow_regs in [true, false] {
        let opts = aun_z80::CompileOptions {
            no_shadow_regs,
            code_origin: 0x0100,
            ram_base: 0x8000,
            ..aun_z80::CompileOptions::release()
        };
        let out = aun_z80::compile_z80_with_options(&prog, &[], opts).unwrap();
        let mut cpu = Z80::new();
        let mut hal = MockHal::default();
        cpu.ram[0x100..0x100 + out.resident_bin.len()].copy_from_slice(&out.resident_bin);
        let stub = [
            0x3a, 0x00, 0xe0, // ld a, (0xe000)
            0x81, // add a, c
            0x32, 0x00, 0xe0, // ld (0xe000), a
            0x01, 0xaa, 0x55, // ld bc, 0x55aa
            0x11, 0x55, 0xaa, // ld de, 0xaa55
            0xc9,
        ];
        cpu.ram[0x4000..0x4000 + stub.len()].copy_from_slice(&stub);
        cpu.call(&mut hal, out.symbols["main"], 0, 100_000);
        assert_eq!(cpu.ram[0xe000], 70, "{}", out.asm_listing);
    }
}
