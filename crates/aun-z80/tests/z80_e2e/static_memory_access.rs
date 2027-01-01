//! Loads, stores and read-modify-write of statics.

use super::*;

#[test]
fn issue708_value_set_folding_ignores_stores_from_unreachable_functions() {
    let src = r#"
enum Cmd: u8 { None = 0u8, Play = 1u8, Stop = 2u8 }
static mut BGM_CMD: Cmd = Cmd::None;
static mut SE_CMD: Cmd = Cmd::None;
static mut ACC: u8 = 0u8;

fn play_bgm() { BGM_CMD = Cmd::Play; }
fn play_se() { SE_CMD = Cmd::Play; }

fn tick() {
    match BGM_CMD {
        Cmd::None => {}
        Cmd::Play => { BGM_CMD = Cmd::None; io_out(0x44u8, 0x26u8); io_out(0x45u8, ACC); ACC = ACC +% 7u8; }
        Cmd::Stop => { BGM_CMD = Cmd::None; io_out(0x44u8, 0x28u8); io_out(0x45u8, 0u8); }
    }
    match SE_CMD {
        Cmd::None => {}
        Cmd::Play => { SE_CMD = Cmd::None; io_out(0x44u8, 0x08u8); io_out(0x45u8, ACC); }
        Cmd::Stop => { SE_CMD = Cmd::None; io_out(0x44u8, 0x09u8); io_out(0x45u8, 0u8); }
    }
}

#[isr_entry]
#[export("_isr_tick")]
pub fn isr_tick() { tick(); }

fn main() {
    loop { play_se(); }
}
"#;
    let mut prog = aun_front::compile_str(0, src).unwrap();
    prog.opt_goal = aun_ir::OptGoal::Size;
    let (asm, _, _) = aun_z80::compile_z80_sdasz80(
        "issue708",
        &prog,
        CompileOptions {
            ram_base: 0xC000,
            ..CompileOptions::release()
        },
    )
    .unwrap();
    assert!(
        !asm.contains("#0x26") && !asm.contains("#0x28"),
        "issue #708: unreachable play_bgm() must not keep BGM_CMD Play/Stop arms alive:\n{asm}"
    );
    assert!(
        asm.contains("#0x08") && !asm.contains("#0x09"),
        "issue #708: reachable SE_CMD Play arm must remain while Stop arm folds:\n{asm}"
    );
}

#[test]
fn z80_e2e_issue424_u32_global_add_direct_store() {
    let src = r#"
        static mut G_SCORE: u32 @ 0xF04Fu16;
        static mut G_DELTA: u32 @ 0xF053u16;

        #[inline(never)]
        fn add_score() {
            G_SCORE = G_SCORE +% G_DELTA;
        }

        pub fn main() -> u16 {
            G_SCORE = 0x0001_FFFEu32;
            G_DELTA = 0x0002_0005u32;
            add_score();
            ((G_SCORE >> 16u32) as u16) +% (G_SCORE as u16)
        }
    "#;
    let mut prog = aun_front::compile_str(0, src).expect("front #424");
    prog.opt_goal = aun_ir::OptGoal::Size;
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("compile_z80 #424");

    let fn_asm = out
        .asm_listing
        .split("add_score:\n")
        .nth(1)
        .expect("add_score asm")
        .split("\n\n")
        .next()
        .unwrap();
    assert!(
        !fn_asm.contains("__aun_ram"),
        "expected #424 add_score to direct-store u32 add results without __aun_ram spills:\n{fn_asm}"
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
        assert!(cpu.steps < 50_000, "Z80 timeout on #424");
        cpu.step(&mut hal);
    }
    // 0x0001_FFFE + 0x0002_0005 = 0x0004_0003 -> hi (0x0004) + lo (0x0003) = 7
    assert_eq!(cpu.hl(), 7, "u32 global add mismatch (#424):\n{fn_asm}");
}

#[test]
fn z80_e2e_issue51_load_sinking_reordering_and_hl_walk() {
    let src = r#"
        pub struct Ball {
            active: u8,
            x: q10_6,
            y: q10_6,
            vx: q10_6,
            vy: q10_6,
            x_px: u8,
            y_px: u8,
            kind: u8,
            flag: u8,
        }

        static mut BALLS: [Ball; 4] = [
            Ball {
                active: 0u8,
                x: 0.0q10_6,
                y: 0.0q10_6,
                vx: 0.0q10_6,
                vy: 0.0q10_6,
                x_px: 0u8,
                y_px: 0u8,
                kind: 0u8,
                flag: 0u8,
            }; 4
        ];
        static mut DUMMY: Ball = Ball {
            active: 0u8,
            x: 0.0q10_6,
            y: 0.0q10_6,
            vx: 0.0q10_6,
            vy: 0.0q10_6,
            x_px: 0u8,
            y_px: 0u8,
            kind: 0u8,
            flag: 0u8,
        };
        static mut SNAP_X: u8 = 0u8;
        static mut SNAP_Y: u8 = 0u8;

        #[inline(never)]
        pub fn sync_ball_px(b: &mut Ball) {
            // Back-to-back field loads before consuming `x` and writing `x_px`:
            let bx: q10_6 = b.x;
            let by: q10_6 = b.y;
            b.x_px = bx.int() as u8;
            b.y_px = by.int() as u8;
        }

        #[inline(never)]
        pub fn step_ball_substep(b: &mut Ball) -> i16 {
            // Cold-only eager loads before fast early-exit guard `b.flag == 0`:
            let orig_x: q10_6 = b.x;
            let orig_y: q10_6 = b.y;
            if b.flag == 0u8 {
                return 0i16;
            }
            let sum: q10_6 = orig_x + orig_y;
            sum.raw()
        }

        #[inline(never)]
        pub fn stage1_step_ball_bi(bi: u8, dummy: &mut Ball) -> u16 {
            // `dummy` occupies IX so `&BALLS[bi]` spills and walks HL across adjacent fields.
            dummy.kind = 1u8;
            let b: &mut Ball = &mut BALLS[bi as u16];
            if b.active == 0u8 {
                return 0u16;
            }
            if b.flag == 0u8 {
                return 1u16;
            }
            SNAP_X = b.x_px;
            SNAP_Y = b.y_px;
            ((SNAP_X as u16) << 8) | (SNAP_Y as u16)
        }

        #[inline(never)]
        pub fn walk_16bit_sum_bi(bi: u8, dummy: &mut Ball) -> i16 {
            dummy.kind = 1u8;
            let b: &mut Ball = &mut BALLS[bi as u16];
            let rx: i16 = b.x.raw();
            let ry: i16 = b.y.raw();
            rx +% ry
        }

        #[inline(never)]
        pub fn alias_barrier_check(bi: u8, alias: &mut u8) -> u8 {
            let before: u8 = BALLS[bi as u16].x_px;
            *alias = 0x55u8;
            if BALLS[bi as u16].flag == 0u8 {
                return 0xAAu8;
            }
            before
        }

        pub fn main() -> u16 {
            BALLS[0].active = 1u8;
            BALLS[0].x = 12.25q10_6;
            BALLS[0].y = 34.50q10_6;
            BALLS[0].flag = 0u8;
            sync_ball_px(&mut BALLS[0]);
            if BALLS[0].x_px != 12u8 || BALLS[0].y_px != 34u8 {
                return 0xE101u16;
            }
            if step_ball_substep(&mut BALLS[0]) != 0i16 {
                return 0xE102u16;
            }
            if stage1_step_ball_bi(0u8, &mut DUMMY) != 1u16 {
                return 0xE103u16;
            }

            BALLS[1].active = 1u8;
            BALLS[1].x = 20.0q10_6;
            BALLS[1].y = 5.5q10_6;
            BALLS[1].flag = 1u8;
            sync_ball_px(&mut BALLS[1]);
            let sub: i16 = step_ball_substep(&mut BALLS[1]);
            // (20.0 + 5.5) * 64 = 1632
            if sub != 1632i16 {
                return 0xE104u16;
            }
            let px_pair: u16 = stage1_step_ball_bi(1u8, &mut DUMMY);
            if px_pair != 0x1405u16 {
                return 0xE105u16;
            }
            if walk_16bit_sum_bi(1u8, &mut DUMMY) != 1632i16 {
                return 0xE107u16;
            }

            // Alias barrier test: `before` must reflect value BEFORE `*alias = 0x55`!
            BALLS[2].x_px = 0x11u8;
            BALLS[2].flag = 1u8;
            let got: u8 = alias_barrier_check(2u8, &mut BALLS[2].x_px);
            if got != 0x11u8 || BALLS[2].x_px != 0x55u8 {
                return 0xE106u16;
            }
            0x7777u16
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front");
    aun_ir::verify::verify_program(&prog).expect("verify");

    for (is_release, opts) in [
        (false, CompileOptions::debug()),
        (true, CompileOptions::release()),
    ] {
        let out = aun_z80::compile_z80_with_options(&prog, &[], opts).expect("compile_z80");
        if is_release {
            let fn_slice = |name: &str| -> String {
                let start = out.asm_listing.find(&format!("{name}:")).expect(name);
                let rest = &out.asm_listing[start..];
                let end = rest[1..]
                    .find("\nstep_ball_substep:")
                    .or_else(|| rest[1..].find("\nstage1_step_ball_bi:"))
                    .or_else(|| rest[1..].find("\nwalk_16bit_sum_bi:"))
                    .or_else(|| rest[1..].find("\nalias_barrier_check:"))
                    .or_else(|| rest[1..].find("\nmain:"))
                    .map(|o| o + 1)
                    .unwrap_or(rest.len());
                rest[..end].to_string()
            };

            // Pattern 1: `sync_ball_px` must not round-trip `b.x`/`b.y` through `__aun_ram`.
            let sync_asm = fn_slice("sync_ball_px");
            assert!(
                !sync_asm.contains("__aun_ram"),
                "sync_ball_px should eliminate all __aun_ram spills/reloads:\n{sync_asm}"
            );

            // Pattern 2: `step_ball_substep` entry block before the `flag == 0` branch must not
            // load `(ix + 1)..(ix + 4)` (`orig_x` / `orig_y`) or spill to `__aun_ram`.
            let step_asm = fn_slice("step_ball_substep");
            let step_guard_end = step_asm
                .find("jr z,")
                .or_else(|| step_asm.find("jp z,"))
                .or_else(|| step_asm.find("jr nz,"))
                .or_else(|| step_asm.find("jp nz,"))
                .expect("branch in step_ball_substep");
            let step_guard = &step_asm[..step_guard_end];
            assert!(
                !step_guard.contains("__aun_ram")
                    && !step_guard.contains("(ix + 1)")
                    && !step_guard.contains("(ix + 2)")
                    && !step_guard.contains("(ix + 3)")
                    && !step_guard.contains("(ix + 4)"),
                "step_ball_substep guard block must sink orig_x/orig_y loads into cold path:\n{step_guard}\nfull:\n{step_asm}"
            );

            // Pattern 3: `stage1_step_ball_bi` must either promote `&BALLS[bi]` to `IY`
            // (`(iy + 9)` / `(iy + 10)`) or walk HL via `inc hl` for adjacent `y_px` (+10)
            // instead of reloading `&BALLS[bi]` and adding `#0x000A`.
            let stage1_asm = fn_slice("stage1_step_ball_bi");
            assert!(
                (stage1_asm.contains("inc hl")
                    || (stage1_asm.contains("(iy + 9)") && stage1_asm.contains("(iy + 10)"))
                    || (stage1_asm.contains("(ix + 9)") && stage1_asm.contains("(ix + 10)")))
                    && !stage1_asm.contains("0x000A"),
                "stage1_step_ball_bi should use (ix/iy + 9)/(ix/iy + 10) or walk HL via inc hl without 0x000A:\n{stage1_asm}"
            );
            let walk16_asm = fn_slice("walk_16bit_sum_bi");
            assert!(
                (walk16_asm.matches("inc hl").count() >= 2
                    || (walk16_asm.contains("(iy + 1)") && walk16_asm.contains("(iy + 3)"))
                    || (walk16_asm.contains("(ix + 1)") && walk16_asm.contains("(ix + 3)")))
                    && !walk16_asm.contains("0x0003"),
                "walk_16bit_sum_bi should use (ix/iy + 1)/(ix/iy + 3) or walk HL across 16-bit read (+1..+2 -> +3) without 0x0003:\n{walk16_asm}"
            );
        }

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
            assert!(cpu.steps < 500_000, "Z80 timeout on issue51 e2e");
            cpu.step(&mut hal);
        }
        assert_eq!(cpu.sp, 0xF000);
        assert_eq!(
            cpu.hl(),
            0x7777,
            "unexpected result 0x{:04X} (is_release={is_release})",
            cpu.hl()
        );
    }
}

#[test]
fn z80_e2e_issue567_static_max_update_forwards_reg_and_executes_correctly() {
    let src = r#"
static mut CUR_COMBO: u8 @ 0xEC89 = 0u8;
static mut MAX_COMBO: u8 @ 0xF02E = 0u8;
static mut MULT: u16 @ 0xF055 = 10u16;
static mut BONUS_ON: u8 @ 0xF057 = 0u8;

#[inline(never)]
pub fn bump_combo_and_score(base: u16, extra: u16) -> u16 {
    CUR_COMBO = CUR_COMBO +| 1u8;
    if CUR_COMBO > MAX_COMBO {
        MAX_COMBO = CUR_COMBO;
    }
    let mut s: u16 = base;
    if BONUS_ON != 0u8 {
        s = s +% extra;
    }
    s *% MULT
}

pub fn main() -> u8 {
    CUR_COMBO = 4u8;
    MAX_COMBO = 4u8;
    MULT = 3u16;
    BONUS_ON = 0u8;
    let r1 = bump_combo_and_score(10u16, 5u16);
    if CUR_COMBO != 5u8 || MAX_COMBO != 5u8 || r1 != 30u16 {
        return 1u8;
    }
    BONUS_ON = 1u8;
    let r2 = bump_combo_and_score(10u16, 5u16);
    if CUR_COMBO != 6u8 || MAX_COMBO != 6u8 || r2 != 45u16 {
        return 2u8;
    }
    MAX_COMBO = 20u8;
    let r3 = bump_combo_and_score(2u16, 3u16);
    if CUR_COMBO != 7u8 || MAX_COMBO != 20u8 || r3 != 15u16 {
        return 3u8;
    }
    0u8
}
"#;
    let mut prog = aun_front::compile_str(0, src).expect("front #567");
    prog.opt_goal = aun_ir::OptGoal::Size;
    let out =
        aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::default()).expect("z80 #567");
    let body: String = out
        .asm_listing
        .lines()
        .skip_while(|l| l.trim() != "bump_combo_and_score:")
        .skip(1)
        .take_while(|l| {
            let t = l.trim();
            !t.ends_with(':') || t.starts_with("bump_combo_and_score_")
        })
        .collect::<Vec<_>>()
        .join("\n");
    // Must not reload `(0xEC89)` a second time when already in a register after saturating inc.
    assert!(
        body.matches("ld a, (0xEC89)").count() <= 1,
        "issue #567: expected at most one ld a, (0xEC89) in bump_combo_and_score:\n{body}"
    );
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["main"], 0, 100_000);
    assert_eq!(
        cpu.a, 0,
        "issue #567 Z80 runtime failed at check {}:\n{body}",
        cpu.a
    );
}

#[test]
fn z80_e2e_issue577_shares_base_addr_across_offset_array_accesses() {
    let src = r#"
const LNT_INFO: [u8; 32] = [
    10u8, 20u8, 30u8, 0u8,
    11u8, 21u8, 31u8, 0u8,
    12u8, 22u8, 32u8, 0u8,
    13u8, 23u8, 33u8, 0u8,
    14u8, 24u8, 34u8, 0u8,
    15u8, 25u8, 35u8, 0u8,
    16u8, 26u8, 36u8, 0u8,
    17u8, 27u8, 37u8, 0u8,
];

static mut G_SUM: u8 = 0u8;

#[inline(never)]
pub fn read_lnt_triple(idx: u8) -> u8 {
    let base: u8 = idx << 2u8;
    let f2: u8 = LNT_INFO[base +% 2u8];
    let f0: u8 = LNT_INFO[base];
    let f1: u8 = LNT_INFO[base +% 1u8];
    f2 -% f0 +% f1
}

#[inline(never)]
pub fn sum_stole_segs(off: u8) -> u8 {
    let a: u8 = LNT_INFO[off];
    let b: u8 = LNT_INFO[off +% 1u8];
    let c: u8 = LNT_INFO[off +% 2u8];
    G_SUM = a +% b +% c;
    G_SUM
}

pub fn main() -> u8 {
    // idx=0: 30 - 10 + 20 = 40
    if read_lnt_triple(0u8) != 40u8 { return 1u8; }
    // idx=3: 33 - 13 + 23 = 43
    if read_lnt_triple(3u8) != 43u8 { return 2u8; }
    // idx=7: 37 - 17 + 27 = 47
    if read_lnt_triple(7u8) != 47u8 { return 3u8; }
    if sum_stole_segs(4u8) != 63u8 { return 4u8; }
    if sum_stole_segs(8u8) != 66u8 { return 5u8; }
    0u8
}
"#;
    let mut prog = aun_front::compile_str(0, src).expect("front #577");
    for goal in [aun_ir::OptGoal::Speed, aun_ir::OptGoal::Size] {
        prog.opt_goal = goal;
        let opts = CompileOptions {
            check_bounds: false,
            ..CompileOptions::default()
        };
        let out = aun_z80::compile_z80_with_options(&prog, &[], opts).expect("z80 #577");

        let extract = |name: &str| -> String {
            let header = format!("{name}:");
            let prefix = format!("{name}_");
            out.asm_listing
                .lines()
                .skip_while(|l| l.trim() != header)
                .skip(1)
                .take_while(|l| {
                    let t = l.trim();
                    !t.ends_with(':') || t.starts_with(&prefix)
                })
                .collect::<Vec<_>>()
                .join("\n")
        };

        let lnt_body = extract("read_lnt_triple");
        let seg_body = extract("sum_stole_segs");
        // Both functions must share one base address, indexed through IX or walked with HL (and
        // under Size the outliner may even share the base computation between the two functions,
        // leaving 0 inline refs).
        let indexed = lnt_body.contains("(ix + 2)") && lnt_body.contains("(ix + 1)");
        let steps = lnt_body.matches("inc hl").count() + lnt_body.matches("dec hl").count();
        let walked = lnt_body.matches("(hl)").count() == 3 && steps <= 3;
        assert!(
            indexed || walked,
            "issue #577 ({goal:?}): read_lnt_triple should step one shared base:\n{lnt_body}"
        );
        assert!(
            lnt_body.matches("LNT_INFO").count() <= 1,
            "issue #577 ({goal:?}): read_lnt_triple must compute &LNT_INFO[base] at most once:\n{lnt_body}"
        );
        assert!(
            seg_body.matches("LNT_INFO").count() <= 1,
            "issue #577 ({goal:?}): sum_stole_segs must compute &LNT_INFO[off] at most once:\n{seg_body}"
        );
        let total_lnt_refs = out
            .asm_listing
            .lines()
            .filter(|l| l.contains("LNT_INFO") && !l.trim().ends_with(':'))
            .count();
        assert!(
            total_lnt_refs <= 2,
            "issue #577 ({goal:?}): expected <= 2 LNT_INFO address loads total (was 6), got {total_lnt_refs}:\n{}",
            out.asm_listing
        );

        let mut cpu = Z80::new();
        let mut hal = MockHal::default();
        cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
            .copy_from_slice(&out.resident_bin);
        cpu.call(&mut hal, out.symbols["main"], 0, 100_000);
        assert_eq!(
            cpu.a, 0,
            "issue #577 ({goal:?}) Z80 runtime failed at check {}:\nlnt:\n{lnt_body}\nseg:\n{seg_body}",
            cpu.a
        );
    }
}

#[test]
fn z80_e2e_issue187_const_table_reads_load_immediately_without_addr_spill() {
    let src = r#"
        const SX: [u8; 9] = [10u8, 20u8, 30u8, 40u8, 50u8, 60u8, 70u8, 80u8, 90u8];
        const SY: [u8; 9] = [11u8, 21u8, 31u8, 41u8, 51u8, 61u8, 71u8, 81u8, 91u8];
        const TX: [u8; 9] = [12u8, 22u8, 32u8, 42u8, 52u8, 62u8, 72u8, 82u8, 92u8];

        static mut OUT: u8 = 0u8;

        #[inline(never)]
        fn aim(sx: u8, tx: u8, lim: i8) -> i8 {
            (((tx as i16) -% (sx as i16)) >> 5i16) as i8 +% lim
        }
        #[inline(never)]
        fn spawn(kind: u8, sx: u8, sy: u8, vx: i8, vy: i8, tmr: u8) {
            OUT = kind +% sx +% sy +% (vx as u8) +% (vy as u8) +% tmr;
        }

        pub fn spawn_sword(p_idx: u8, lock_f: u8) {
            let pi: u16 = p_idx as u16;
            let sx: u8 = SX[pi];
            let sy: u8 = SY[pi];
            spawn(2u8, sx, sy, aim(sx, TX[pi], 3i8), 3i8, lock_f);
        }

        pub fn main() -> u8 {
            spawn_sword(3u8, 7u8);
            OUT
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front compile #187");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("z80 release compile #187");

    // Extract spawn_sword body and verify no 16-bit address spill (`ld (__aun_ram + ...), hl`).
    let mut body = Vec::new();
    let mut in_fn = false;
    for line in out.asm_listing.lines() {
        if line == "spawn_sword:" {
            in_fn = true;
            continue;
        }
        if in_fn {
            if !line.is_empty()
                && !line.starts_with(' ')
                && !line.starts_with("spawn_sword_")
                && line.ends_with(':')
            {
                break;
            }
            body.push(line);
        }
    }
    let fn_asm = body.join("\n");
    let hl_spills = fn_asm
        .lines()
        .filter(|l| l.contains("ld (__aun_ram +") && l.ends_with(", hl"))
        .count();
    assert_eq!(
        hl_spills, 0,
        "issue #187: spawn_sword should not spill 16-bit index/element addresses to RAM:\n{fn_asm}"
    );

    // Runtime verification.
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
        assert!(cpu.steps < 50_000, "Z80 timeout on #187");
        cpu.step(&mut hal);
    }
    // SX[3]=40, SY[3]=41, TX[3]=42 -> aim(40,42,3) = ((42-40)>>5)+3 = 3 -> OUT = 2+40+41+3+3+7 = 96
    assert_eq!(cpu.a, 96, "issue #187 runtime mismatch");
}

#[test]
fn z80_e2e_issue579_sinks_post_call_global_snapshots_past_early_return() {
    let src = r#"
static mut G_TIME: u16 @ 0xEC8C = 0u16;
static mut G_FEVER: u16 @ 0xECAD = 0u16;
static mut G_PREV_TIME: u16 @ 0xF010 = 0u16;
static mut G_PREV_FEVER: u16 @ 0xF012 = 0u16;
static mut G_OUT: u16 @ 0xF014 = 0u16;
#[inline(never)]
pub fn hud_div60_range(v: u16) -> u16 {
    G_TIME = 999u16;
    G_FEVER = 888u16;
    return v >> 2u16;
}
#[inline(never)]
pub fn hud_update_time(force: u8) {
    let tl: u16 = G_TIME;
    let ft: u16 = G_FEVER;
    if force == 0u8 && tl == G_PREV_TIME && ft == G_PREV_FEVER { return; }
    let q: u16 = hud_div60_range(tl);
    if q != 0u16 { G_OUT = q; }
    G_PREV_TIME = tl;
    G_PREV_FEVER = ft;
}
pub fn main() -> u8 {
    G_TIME = 120u16; G_FEVER = 45u16;
    G_PREV_TIME = 120u16; G_PREV_FEVER = 45u16; G_OUT = 0u16;
    hud_update_time(0u8);
    if G_OUT != 0u16 || G_TIME != 120u16 { return 1; }
    hud_update_time(1u8);
    if G_OUT != 30u16 || G_PREV_TIME != 120u16 || G_PREV_FEVER != 45u16 { return 2; }
    0u8
}
"#;
    let mut prog = aun_front::compile_str(0, src).expect("front #579");
    aun_ir::opt::optimize_program_with_config(&mut prog, &aun_ir::opt::OptConfig::z80());
    let out =
        aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::default()).expect("z80 #579");
    let prologue: String = out
        .asm_listing
        .lines()
        .skip_while(|l| l.trim() != "hud_update_time:")
        .skip(1)
        .take_while(|l| !l.trim().ends_with(':'))
        .collect::<Vec<_>>()
        .join("\n");
    assert!(
        !prologue.contains("__aun_ram"),
        "issue #579: expected zero prologue __aun_ram spills before early-return guard:\n{prologue}"
    );
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["main"], 0, 100_000);
    assert_eq!(cpu.a, 0, "issue #579 Z80 runtime failed at check {}", cpu.a);
}

#[test]
fn z80_e2e_issue623_walks_consecutive_ram_arg_loads_via_hl() {
    let src = r#"
        target test : z80 {
            space Rom @ 0x0000..0x3FFF;
            space Ram @ 0xC000..0xDFFF;
            stack Sp  @ 0xDF00..0xDFFF;
        }

        static mut OUT: [u8; 4] @ 0xC100;
        static mut SEED: [u8; 4] @ 0xC110;

        #[inline(never)]
        fn clobber_all() {
            OUT[3] = OUT[3] +% 1u8;
            if OUT[3] == 99u8 {
                SEED[0] = 0u8;
                SEED[1] = 0u8;
                SEED[2] = 0u8;
                SEED[3] = 0u8;
            }
        }

        extern "asm" {
            fn take_bcde(b: u8 in b, c: u8 in c, d: u8 in d, e: u8 in e) clobbers(a, f, b, c, d, e, h, l);
        }

        #[inline(never)]
        fn dispatch_four(p0: u8, p1: u8, p2: u8, p3: u8, p4: u8, p5: u8) {
            let x0: u8 = p0 +% 1u8;
            let x1: u8 = p1 +% 2u8;
            let x2: u8 = p2 +% 3u8;
            let x3: u8 = p3 +% 4u8;
            take_bcde(x0, x1, x2, x3);
            if OUT[0] != 0u8 {
                clobber_all();
                take_bcde(x0, x1, x2, x3);
                take_bcde(p4, p5, x0, x1);
            }
            OUT[0] = p4 +% p5 +% x2 +% x3;
        }

        pub fn main() {
            SEED[0] = 10u8;
            SEED[1] = 20u8;
            SEED[2] = 30u8;
            SEED[3] = 40u8;
            dispatch_four(SEED[0], SEED[1], SEED[2], SEED[3], 5u8, 6u8);
        }
    "#;
    let ext_asm = r#"
take_bcde:
    ld a, b
    ld (0xC100), a
    ld a, c
    ld (0xC101), a
    ld a, d
    ld (0xC102), a
    ld a, e
    add a, 1
    ld (0xC103), a
    ret
"#;
    let mut prog = aun_front::compile_str(0, src).expect("front #623");
    prog.opt_goal = aun_ir::OptGoal::Size;
    let out = aun_z80::compile_z80_with_options(&prog, &[ext_asm], CompileOptions::release())
        .expect("z80 #623");
    let asm = &out.asm_listing;
    let fn_start = asm.find("dispatch_four:").expect("dispatch_four");
    let rest = &asm[fn_start..];
    let fn_end = rest[1..].find("\n\n").map_or(rest.len(), |i| i + 1);
    let body = &rest[..fn_end];
    assert!(
        body.contains("ld b, (hl)") || body.contains("ld c, (hl)") || body.contains("ld d, (hl)"),
        "issue #623: expected HL walk (ld r, (hl)) for 4 nearby __aun_ram arg loads:\n{body}"
    );

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["main"], 0, 500_000);
    assert_eq!(&cpu.ram[0xC100..0xC104], &[88, 6, 11, 23]);
}

#[test]
fn z80_e2e_issue619_remat_unmodified_static_across_no_cb_extern_and_ix_fields() {
    let src = r#"
        target test : z80 {
            space Rom @ 0x0000..0x3FFF;
            space Ram @ 0xC000..0xDFFF;
            stack Sp  @ 0xDF00..0xDFFF;
        }

        struct BossState {
            hp: u8,
            atk_mode: u8,
            timer: u8,
        }

        struct Proj {
            kind: u8,
            pad0: u8,
            pad1: u8,
            pad2: u8,
            sx: u8,
            sy: u8,
        }

        static mut BOSS: BossState;
        static mut OUT: [u8; 4] @ 0xC100;

        #[no_callback]
        extern "asm" {
            fn put_spr(x: u8 in a, y: u8 in e) clobbers(a, f, b, c, d, e, h, l);
        }

        #[inline(never)]
        fn render_boss_anim() {
            let am: u8 = BOSS.atk_mode;
            put_spr(1u8, am);
            if am == 2u8 {
                put_spr(2u8, BOSS.timer);
            } else {
                put_spr(3u8, am);
            }
            OUT[3] = am;
        }

        #[inline(never)]
        fn render_proj(p: &mut Proj) {
            let sx: u8 = p.sx;
            let sy: u8 = p.sy;
            if p.kind == 1u8 {
                OUT[0] = sx;
                OUT[1] = sy;
            } else {
                OUT[0] = sy;
                OUT[1] = sx;
            }
            OUT[2] = sx +% sy;
        }

        static mut PROJ: Proj @ 0xC120;

        pub fn main() {
            BOSS.hp = 10u8;
            BOSS.atk_mode = 3u8;
            BOSS.timer = 7u8;
            render_boss_anim();
            PROJ.kind = 1u8;
            PROJ.sx = 12u8;
            PROJ.sy = 34u8;
            render_proj(&mut PROJ);
        }
    "#;
    let ext_asm = r#"
put_spr:
    ld (0xC130), a
    ld a, e
    ld (0xC131), a
    ret
"#;
    let mut prog = aun_front::compile_str(0, src).expect("front #619");
    prog.opt_goal = aun_ir::OptGoal::Size;
    let out = aun_z80::compile_z80_with_options(&prog, &[ext_asm], CompileOptions::release())
        .expect("z80 #619");
    let asm = &out.asm_listing;
    let fn_start = asm.find("render_boss_anim:").expect("render_boss_anim");
    let rest = &asm[fn_start..];
    let fn_end = rest[1..].find("\n\n").map_or(rest.len(), |i| i + 1);
    let body = &rest[..fn_end];
    // `am` should be rematerialized directly from `BOSS.atk_mode`, not stored to a separate spill slot!
    assert!(
        !body.contains("ld (__aun_ram +"),
        "issue #619: expected unmodified private static BOSS.atk_mode rematerialized without __aun_ram spill:\n{body}"
    );

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["main"], 0, 500_000);
    assert_eq!(cpu.ram[0xC100], 12);
    assert_eq!(cpu.ram[0xC101], 34);
    assert_eq!(cpu.ram[0xC102], 46);
    assert_eq!(cpu.ram[0xC103], 3);
    assert_eq!(cpu.ram[0xC130], 3);
    assert_eq!(cpu.ram[0xC131], 3);
}

#[test]
fn z80_e2e_issue637_no_ram_to_ram_spill_shuffle_across_branch() {
    let src = r#"
target repro : z80 {
    space Rom : code @ 0x0000..0x7FFF;
    space Ram : ram  @ 0xC000..0xFFFF;
}

struct FlipperAngleEntry {
    cos_a: i16,
    sin_a: i16,
}

static mut WIDE_LV: u8 @ 0xC080;
static mut FLIP_L_IDX: u8 @ 0xC081;
static mut FLIP_R_IDX: u8 @ 0xC082;
static mut OUT_R0: u16 @ 0xC090;
static mut OUT_R1: u16 @ 0xC092;
static mut OUT_R2: u16 @ 0xC094;
static mut OUT_R3: u16 @ 0xC096;

static FLIPPER_L_LUT: [FlipperAngleEntry; 4] = [
    FlipperAngleEntry { cos_a: 256i16, sin_a: 0i16 },
    FlipperAngleEntry { cos_a: 240i16, sin_a: 88i16 },
    FlipperAngleEntry { cos_a: 200i16, sin_a: 160i16 },
    FlipperAngleEntry { cos_a: 128i16, sin_a: 222i16 },
];

static FLIPPER_R_LUT: [FlipperAngleEntry; 4] = [
    FlipperAngleEntry { cos_a: -256i16, sin_a: 0i16 },
    FlipperAngleEntry { cos_a: -240i16, sin_a: 88i16 },
    FlipperAngleEntry { cos_a: -200i16, sin_a: 160i16 },
    FlipperAngleEntry { cos_a: -128i16, sin_a: 222i16 },
];

#[inline(never)]
fn fmul_q88(a: i16, b: i16) -> i16 {
    ((a +% b) >> 1i16)
}

#[inline(never)]
fn oct_dist(dx: i16, dy: i16) -> u16 {
    let ax: i16 = if dx < 0i16 { 0i16 -% dx } else { dx };
    let ay: i16 = if dy < 0i16 { 0i16 -% dy } else { dy };
    (ax +% ay) as u16
}

#[inline(never)]
fn check_proj_flipper(px: u8, py: u16) -> u16 {
    if (py -% 328u16) >= 73u16 {
        return 0xFFFFu16;
    }
    let wlv: u8 = WIDE_LV as| u8 in 0..=2;
    let flen: u8 = (wlv *% 6u8) +% 34u8;
    let bound: u8 = flen +% 26u8;
    let dy: i16 = (py as i16) -% 365i16;

    for side in 0u8..2u8 {
        let dx_chk: u8 = if side == 0u8 { px -% 55u8 } else { 185u8 -% px };
        if dx_chk > bound {
            continue;
        }
        let piv_x: i16 = if side == 0u8 { 66i16 } else { 174i16 };
        let e: &FlipperAngleEntry = if side == 0u8 {
            &FLIPPER_L_LUT[(FLIP_L_IDX & 3u8) as! u8 in 0..=3]
        } else {
            &FLIPPER_R_LUT[(FLIP_R_IDX & 3u8) as! u8 in 0..=3]
        };
        let cos_a: i16 = e.cos_a;
        let sin_a: i16 = e.sin_a;
        let dx: i16 = (px as i16) -% piv_x;
        let proj: i16 = fmul_q88(dx, cos_a) +% fmul_q88(dy, sin_a);
        let shifted: u16 = (proj +% 13i16) as u16;
        if shifted > (bound as u16) {
            continue;
        }
        let t_raw: u8 = proj as| u8 in 0..=255;
        let t: u8 = if t_raw > flen { flen } else { t_raw };
        let dist: u16 = oct_dist(
            dx -% fmul_q88(t as i16, cos_a),
            dy -% fmul_q88(t as i16, sin_a),
        );
        if dist >= 13u16 {
            continue;
        }
        let max_t: u8 = flen -% 2u8;
        let ret_t: u8 = if t < 4u8 {
            4u8
        } else if t > max_t {
            max_t
        } else {
            t
        };
        return ((side as u16) << 8u16) | (ret_t as u16);
    }
    0xFFFFu16
}

pub fn main() {
    WIDE_LV = 1u8;
    FLIP_L_IDX = 1u8;
    FLIP_R_IDX = 2u8;
    OUT_R0 = check_proj_flipper(70u8, 300u16); // out of y range -> 0xFFFF
    OUT_R1 = check_proj_flipper(70u8, 365u16); // near left flipper
    OUT_R2 = check_proj_flipper(170u8, 365u16); // near right flipper
    WIDE_LV = 0u8;
    FLIP_L_IDX = 0u8;
    FLIP_R_IDX = 0u8;
    OUT_R3 = check_proj_flipper(120u8, 365u16); // middle miss
}
"#;
    let prog = aun_front::compile_str(0, src).expect("front #637");
    let out =
        aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release()).expect("z80 #637");

    let start = out
        .asm_listing
        .find("check_proj_flipper:")
        .expect("check_proj_flipper label");
    let rest = &out.asm_listing[start..];
    let end = rest.find("\nmain:").unwrap_or(rest.len());
    let body = &rest[..end];

    // Issue #637: no back-to-back RAM-to-RAM 16-bit spill-slot copies
    // (`ld hl, (__aun_ram + X)` immediately followed by `ld (__aun_ram + Y), hl`).
    let lines: Vec<&str> = body.lines().map(str::trim).collect();
    let ram_to_ram_copies: Vec<(&str, &str)> = lines
        .windows(2)
        .filter(|w| {
            w[0].starts_with("ld hl, (__aun_ram")
                && w[1].starts_with("ld (__aun_ram")
                && w[1].ends_with(", hl")
        })
        .map(|w| (w[0], w[1]))
        .collect();
    assert!(
        ram_to_ram_copies.is_empty(),
        "issue #637: check_proj_flipper must not emit RAM-to-RAM spill-slot copies, found {ram_to_ram_copies:?}:\n{body}"
    );

    // Runtime verification against Rust reference model.
    let fmul_q88 = |a: i16, b: i16| -> i16 { a.wrapping_add(b) >> 1 };
    let oct_dist = |dx: i16, dy: i16| -> u16 {
        let ax = if dx < 0 { 0i16.wrapping_sub(dx) } else { dx };
        let ay = if dy < 0 { 0i16.wrapping_sub(dy) } else { dy };
        ax.wrapping_add(ay) as u16
    };
    let l_lut: [(i16, i16); 4] = [(256, 0), (240, 88), (200, 160), (128, 222)];
    let r_lut: [(i16, i16); 4] = [(-256, 0), (-240, 88), (-200, 160), (-128, 222)];
    let ref_check = |px: u8, py: u16, wide_lv: u8, l_idx: u8, r_idx: u8| -> u16 {
        if py.wrapping_sub(328) >= 73 {
            return 0xFFFF;
        }
        let wlv = wide_lv.min(2);
        let flen = wlv.wrapping_mul(6).wrapping_add(34);
        let bound = flen.wrapping_add(26);
        let dy = (py as i16).wrapping_sub(365);
        for side in 0u8..2u8 {
            let dx_chk = if side == 0 {
                px.wrapping_sub(55)
            } else {
                185u8.wrapping_sub(px)
            };
            if dx_chk > bound {
                continue;
            }
            let piv_x = if side == 0 { 66i16 } else { 174i16 };
            let (cos_a, sin_a) = if side == 0 {
                l_lut[(l_idx & 3) as usize]
            } else {
                r_lut[(r_idx & 3) as usize]
            };
            let dx = (px as i16).wrapping_sub(piv_x);
            let proj = fmul_q88(dx, cos_a).wrapping_add(fmul_q88(dy, sin_a));
            let shifted = proj.wrapping_add(13) as u16;
            if shifted > bound as u16 {
                continue;
            }
            let t_raw = proj.clamp(0, 255) as u8;
            let t = t_raw.min(flen);
            let dist = oct_dist(
                dx.wrapping_sub(fmul_q88(t as i16, cos_a)),
                dy.wrapping_sub(fmul_q88(t as i16, sin_a)),
            );
            if dist >= 13 {
                continue;
            }
            let max_t = flen.wrapping_sub(2);
            let ret_t = if t < 4 {
                4
            } else if t > max_t {
                max_t
            } else {
                t
            };
            return ((side as u16) << 8) | (ret_t as u16);
        }
        0xFFFF
    };

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["main"], 0, 500_000);
    let read_u16 = |addr: usize| u16::from_le_bytes([cpu.ram[addr], cpu.ram[addr + 1]]);
    assert_eq!(read_u16(0xC090), ref_check(70, 300, 1, 1, 2));
    assert_eq!(read_u16(0xC092), ref_check(70, 365, 1, 1, 2));
    assert_eq!(read_u16(0xC094), ref_check(170, 365, 1, 1, 2));
    assert_eq!(read_u16(0xC096), ref_check(120, 365, 0, 0, 0));
}

#[test]
fn z80_e2e_issue640_peephole_mem_inc_dec_to_hl() {
    let src = r#"
target repro : z80 {
    space Rom : code @ 0x0000..0x7FFF;
    space Ram : ram  @ 0xC000..0xFFFF;
}

static mut BUF: [u8; 4] @ 0xC100;
static mut G_CNT: u8 @ 0xC110;
static mut G_DOWN: u8 @ 0xC111;

#[inline(never)]
pub fn bump_indirect(idx: u8) {
    let p: &mut u8 = &mut BUF[(idx & 3u8) as! u8 in 0..=3];
    *p = *p +% 1u8;
}

#[inline(never)]
pub fn bump_direct_pair() {
    G_CNT = G_CNT +% 1u8;
    G_DOWN = G_DOWN -% 1u8;
}

pub fn main() {
    BUF[0] = 10u8;
    BUF[1] = 20u8;
    G_CNT = 5u8;
    G_DOWN = 9u8;
    bump_indirect(0u8);
    bump_indirect(1u8);
    bump_direct_pair();
    bump_direct_pair();
}
"#;
    let prog = aun_front::compile_str(0, src).expect("front #640");
    let out =
        aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release()).expect("z80 #640");

    let slice_fn = |name: &str, next: &str| -> String {
        let start = out
            .asm_listing
            .find(&format!("{name}:"))
            .unwrap_or_else(|| panic!("missing {name}:"));
        let rest = &out.asm_listing[start..];
        let end = rest.find(&format!("\n{next}:")).unwrap_or(rest.len());
        rest[..end].to_string()
    };

    let ind_body = slice_fn("bump_indirect", "bump_direct_pair");
    assert!(
        ind_body.contains("inc (hl)") && !ind_body.contains("inc a"),
        "issue #640: bump_indirect must emit `inc (hl)` instead of `ld a, (hl); inc a; ld (hl), a`:\n{ind_body}"
    );

    let dir_body = slice_fn("bump_direct_pair", "main");
    assert!(
        dir_body.contains("inc (hl)")
            && dir_body.contains("dec (hl)")
            && !dir_body.contains("inc a")
            && !dir_body.contains("dec a"),
        "issue #640: bump_direct_pair must emit `inc (hl)` / `dec (hl)` (and share HL across adjacent statics):\n{dir_body}"
    );

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["main"], 0, 500_000);
    assert_eq!(cpu.ram[0xC100], 11);
    assert_eq!(cpu.ram[0xC101], 21);
    assert_eq!(cpu.ram[0xC110], 7);
    assert_eq!(cpu.ram[0xC111], 7);
}

#[test]
fn issue960_singleton_u16_uses_direct_abs_and_u8_singleton_uses_ix_base() {
    let src = r#"
struct U16Heavy {
    src: u16,
    ptr: u16,
    top: u16,
    col_top: u16,
    gv: u16,
    rem: u8,
}
static mut S_WIDE: U16Heavy;

impl U16Heavy {
    #[inline(never)]
    fn step(&mut self, n: u16) -> u16 {
        self.ptr = self.ptr +% n;
        self.gv = self.gv +% self.top;
        self.src = self.src +% self.col_top;
        self.ptr +% self.gv +% self.src
    }
}

struct U8Heavy {
    f0: u8, _p0: u8, f1: u8, _p1: u8, f2: u8, _p2: u8, f3: u8, _p3: u8,
    f4: u8, _p4: u8, f5: u8, _p5: u8, f6: u8, _p6: u8, f7: u8, _p7: u8,
    f8: u8, f9: u8,
    wide: u16,
}
static mut S_BYTE: U8Heavy;

#[inline(never)]
pub fn reset_bytes(k: u8) -> u16 {
    S_BYTE.f0 = 1u8;
    S_BYTE.f1 = 2u8;
    S_BYTE.f2 = 3u8;
    S_BYTE.f3 = 4u8;
    S_BYTE.f4 = 5u8;
    S_BYTE.f5 = 6u8;
    S_BYTE.f6 = 7u8;
    S_BYTE.f7 = 8u8;
    S_BYTE.f8 = S_BYTE.f8 +% 1u8;
    S_BYTE.f9 = S_BYTE.f9 +% 1u8;
    S_BYTE.wide = S_BYTE.wide +% (k as u16);
    S_BYTE.wide +% (S_BYTE.f0 as u16) +% (S_BYTE.f9 as u16)
}

pub fn main() -> u16 {
    S_WIDE.src = 10u16;
    S_WIDE.ptr = 20u16;
    S_WIDE.top = 3u16;
    S_WIDE.col_top = 4u16;
    S_WIDE.gv = 5u16;
    let a: u16 = S_WIDE.step(7u16); // ptr=27, gv=8, src=14 -> 49
    S_BYTE.f8 = 20u8;
    S_BYTE.f9 = 10u8;
    S_BYTE.wide = 100u16;
    let b: u16 = reset_bytes(5u8); // wide=105, f0=1, f9=11 -> 117
    a +% b +% (S_BYTE.f8 as u16) // 166 + 21 = 187
}
"#;
    let mut prog = aun_front::compile_str(0, src).expect("front #960");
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
    .expect("z80 #960");

    let step_asm = out
        .asm_listing
        .split("U16Heavy__step:\n")
        .nth(1)
        .unwrap()
        .split("\nreset_bytes:\n")
        .next()
        .unwrap();
    assert!(
        !step_asm.contains("(ix +") && !step_asm.contains("push ix"),
        "issue #960: u16-heavy singleton impl method must specialize to direct absolute loads:\n{step_asm}"
    );

    let reset_asm = out
        .asm_listing
        .split("\nreset_bytes:\n")
        .nth(1)
        .unwrap()
        .split("\nmain:\n")
        .next()
        .unwrap();
    assert!(
        reset_asm.contains("ld ix,")
            && reset_asm.contains("ld (ix + 0), 0x01")
            && reset_asm.contains("inc (ix + 16)"),
        "issue #960: u8-heavy singleton should promote static base to IX for 1-byte ops:\n{reset_asm}"
    );
    assert!(
        !reset_asm.contains("ld l, (ix + 18)") && !reset_asm.contains("ld h, (ix + 19)"),
        "issue #960: 2-byte field in u8-heavy singleton must remain on direct ld hl, (abs):\n{reset_asm}"
    );

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["__aun_start"], 0, 100_000);
    assert_eq!(cpu.hl(), 187u16, "issue #960 runtime mismatch");
}
