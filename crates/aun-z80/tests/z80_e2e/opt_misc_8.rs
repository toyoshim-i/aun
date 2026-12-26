use super::*;

#[test]
fn issue897_mem_coalesce_partial_subruns_and_loop_stepped_ptrs() {
    let src = r#"
struct SrcCarry {
    a0: u8,
    a1: u16,
    a2: u16,
    b0: u8,
    b1: u8,
    b2: u8,
    b3: u8,
}
struct DstState {
    a0: u8,
    a1: u16,
    a2: u16,
    gap: [u8; 8],
    b0: u8,
    b1: u8,
    b2: u8,
    b3: u8,
}
struct Ball {
    active: u8,
    x: q8_8,
    y: q8_8,
    vx: q8_8,
    vy: q8_8,
}
struct CarryBall {
    x: q8_8,
    y: q8_8,
    vx: q8_8,
    vy: q8_8,
}

static mut SRC: SrcCarry = SrcCarry { a0: 0, a1: 0, a2: 0, b0: 0, b1: 0, b2: 0, b3: 0 };
static mut DST: DstState = DstState { a0: 0, a1: 0, a2: 0, gap: [0; 8], b0: 0, b1: 0, b2: 0, b3: 0 };
static mut CBALLS: [CarryBall; 3] = [CarryBall { x: 0.0, y: 0.0, vx: 0.0, vy: 0.0 }; 3];
static mut BALLS: [Ball; 3] = [Ball { active: 0, x: 0.0, y: 0.0, vx: 0.0, vy: 0.0 }; 3];

#[inline(never)]
pub fn restore_carry(n: u8) {
    DST.a0 = SRC.a0;
    DST.a1 = SRC.a1;
    DST.a2 = SRC.a2;
    DST.b0 = SRC.b0;
    DST.b1 = SRC.b1;
    DST.b2 = SRC.b2;
    DST.b3 = SRC.b3;
    for i in 0u8..n {
        let c = &CBALLS[i];
        let b = &mut BALLS[i];
        b.active = 1u8;
        b.x = c.x;
        b.y = c.y;
        b.vx = c.vx;
        b.vy = c.vy;
    }
}

pub fn main() -> u8 {
    SRC = SrcCarry { a0: 7, a1: 0x1234, a2: 0x5678, b0: 11, b1: 22, b2: 33, b3: 44 };
    CBALLS[0] = CarryBall { x: 10.5, y: 20.25, vx: 1.5, vy: 2.0 };
    CBALLS[1] = CarryBall { x: 30.0, y: 40.5, vx: 2.5, vy: 3.0 };
    restore_carry(2u8);
    if DST.a0 == 7 && DST.a1 == 0x1234 && DST.a2 == 0x5678
        && DST.b0 == 11 && DST.b1 == 22 && DST.b2 == 33 && DST.b3 == 44
        && BALLS[0].active == 1 && BALLS[0].x == 10.5 && BALLS[0].vy == 2.0
        && BALLS[1].active == 1 && BALLS[1].x == 30.0 && BALLS[1].vy == 3.0
    {
        1u8
    } else {
        0u8
    }
}
"#;
    let mut prog = aun_front::compile_str(0, src).expect("front #897");
    prog.opt_goal = aun_ir::OptGoal::Size;
    let out =
        aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release()).expect("z80 #897");
    let fn_asm = out
        .asm_listing
        .split("\nrestore_carry:\n")
        .nth(1)
        .unwrap()
        .split("\n\n")
        .next()
        .unwrap();
    // Both gapped static sub-runs (5B and 4B) and the loop-stepped 8B Ball copy must coalesce to ldir.
    assert!(
        fn_asm.matches("    ldir\n").count() >= 3,
        "issue #897: expected >= 3 ldir (5B + 4B sub-runs + 8B loop copy):\n{fn_asm}"
    );
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["__aun_start"], 0, 50_000);
    assert_eq!(cpu.a, 1, "issue #897: Z80 VM execution must return 1");
}

#[test]
fn issue898_hoisted_global_load_preserves_cmp_branch_fusion_and_caches_reloads() {
    let src = r#"
static mut MODE: u8 = 0u8;
static mut STATE: u8 = 0u8;
static mut OUT: u8 = 0u8;

#[inline(never)]
pub fn classify() -> u8 {
    if STATE < 2u8 {
        if MODE == 2u8 {
            OUT = 10u8;
        } else {
            OUT = 20u8;
        }
    } else {
        if MODE == 3u8 {
            OUT = 30u8;
        } else {
            OUT = 40u8;
        }
    }
    OUT
}

pub fn main() -> u8 {
    STATE = 1u8;
    MODE = 2u8;
    let r1 = classify();
    STATE = 2u8;
    MODE = 3u8;
    let r2 = classify();
    if r1 == 10u8 && r2 == 30u8 { 1u8 } else { 0u8 }
}
"#;
    let mut prog = aun_front::compile_str(0, src).expect("front #898");
    prog.opt_goal = aun_ir::OptGoal::Size;
    let out =
        aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release()).expect("z80 #898");
    let fn_asm = out
        .asm_listing
        .split("\nclassify:\n")
        .nth(1)
        .unwrap()
        .split("\n\n")
        .next()
        .unwrap();
    // Hoisted global load must be placed before the `STATE < 2` Cmp so Cmp+Branch fuses
    // directly into `cp 0x02; jr nc/c` without materializing a boolean via `sbc a, a`.
    assert!(
        !fn_asm.contains("sbc a, a"),
        "issue #898: hoisted LoadPtr must not break Cmp+Branch fusion into sbc a, a:\n{fn_asm}"
    );
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["__aun_start"], 0, 50_000);
    assert_eq!(cpu.a, 1, "issue #898: Z80 VM execution must return 1");
}

#[test]
fn issue899_post_layout_adjacent_ldir_merge_and_2byte_word_copy() {
    let src = r#"
struct Tally {
    carry: bcd<10>,
    base: bcd<10>,
    bonus: bcd<10>,
}
struct PairSrc { a: u8, b: u8, c: u8 }
struct PairDst { x: u8, y: u8, z: u8 }

static mut RES: Tally = Tally {
    carry: 0,
    base: 0,
    bonus: 0,
};
static mut PS: PairSrc = PairSrc { a: 0, b: 0, c: 0 };
static mut PD: PairDst = PairDst { x: 0, y: 0, z: 0 };

#[inline(never)]
pub fn store_tally(v1: u16, v2: u16, v3: u16) {
    let c: bcd<10> = (v1 as u32) as bcd<10>;
    let b: bcd<10> = (v2 as u32) as bcd<10>;
    let n: bcd<10> = (v3 as u32) as bcd<10>;
    RES.carry = c;
    RES.base = b;
    RES.bonus = n;
}

#[inline(never)]
pub fn copy_pair() {
    PD.x = PS.a;
    PD.y = PS.b;
}

pub fn main() -> u8 {
    store_tally(12u16, 34u16, 56u16);
    PS.a = 0x5Au8;
    PS.b = 0xA5u8;
    copy_pair();
    if PD.x == 0x5Au8 && PD.y == 0xA5u8 { 1u8 } else { 0u8 }
}
"#;
    let mut prog = aun_front::compile_str(0, src).expect("front #899");
    prog.opt_goal = aun_ir::OptGoal::Size;
    let out =
        aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release()).expect("z80 #899");
    let tally_asm = out
        .asm_listing
        .split("\nstore_tally:\n")
        .nth(1)
        .unwrap()
        .split("\n\n")
        .next()
        .unwrap();
    assert!(
        tally_asm.contains("ld bc, 0x000F\n    ldir"),
        "issue #899: 3 contiguous 5B bcd<10> locals must merge into a single 15B ldir:\n{tally_asm}"
    );
    let pair_asm = out
        .asm_listing
        .split("\ncopy_pair:\n")
        .nth(1)
        .unwrap()
        .split("\n\n")
        .next()
        .unwrap();
    assert!(
        pair_asm.contains("ld hl, (") && pair_asm.contains(", hl"),
        "issue #899: adjacent 2-byte static copy must fold to ld hl, (S); ld (D), hl:\n{pair_asm}"
    );
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["__aun_start"], 0, 50_000);
    assert_eq!(cpu.a, 1, "issue #899: Z80 VM execution must return 1");
}

#[test]
fn issue933_u16_mul_u8_uses_8iter_mul16x8_helper() {
    let src = r#"
const FEV_GAUGE_K: [u8; 3] = [95u8, 78u8, 66u8];

#[inline(never)]
pub fn fever_pct(fever_timer: u16, fci: u8 in 0..=2) -> u8 {
    let q: u16 = fever_timer >> 1u16;
    let pct: u16 = (q *% (FEV_GAUGE_K[fci] as u16)) >> 8u16;
    pct as| u8 in 0..=100
}

#[inline(never)]
pub fn other_mul(a: u16, b: u8) -> u16 {
    a *% (b as u16)
}

pub fn main() -> u8 {
    let p0 = fever_pct(512u16, 0u8); // (256 * 95) >> 8 = 95
    let p1 = fever_pct(512u16, 1u8); // (256 * 78) >> 8 = 78
    let p2 = fever_pct(512u16, 2u8); // (256 * 66) >> 8 = 66
    let m = other_mul(300u16, 200u8); // 60000
    if p0 == 95u8 && p1 == 78u8 && p2 == 66u8 && m == 60000u16 {
        1u8
    } else {
        0u8
    }
}
"#;
    let mut prog = aun_front::compile_str(0, src).expect("front #933");
    prog.opt_goal = aun_ir::OptGoal::Size;
    let out =
        aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release()).expect("z80 #933");
    let fn_asm = out
        .asm_listing
        .split("\nfever_pct:\n")
        .nth(1)
        .unwrap()
        .split("\n\n")
        .next()
        .unwrap();
    assert!(
        fn_asm.contains("call __aun_mul16x8"),
        "issue #933: u16 * (u8 as u16) under Size should call 8-iter __aun_mul16x8:\n{fn_asm}"
    );
    assert!(
        !fn_asm.contains("call __aun_mul16\n"),
        "issue #933: must not call 16-iter __aun_mul16:\n{fn_asm}"
    );
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["__aun_start"], 0, 50_000);
    assert_eq!(cpu.a, 1, "issue #933: Z80 VM execution must return 1");
}

#[test]
fn issue932_inner_loops_execute_and_avoid_ptr_stride_spills() {
    let src = r#"
static mut VRAM: [u8; 64] = [0u8; 64];

#[inline(never)]
#[hot]
pub fn fill_horiz(off0: u16, col_diff: u8, fill: u8, rmask: u8) {
    let mut p: u16 = off0 +% 1u16;
    for _i in 1u8..col_diff {
        VRAM[p] = fill;
        p = p +% 1u16;
    }
    VRAM[p] = rmask;
}

#[inline(never)]
#[hot]
pub fn fill_vert_solid(off0: u16, dy: u8, sy: u16, mask0: u8) {
    let mut off: u16 = off0;
    let cnt: u8 = dy +% 1u8;
    for _i in 0u8..cnt {
        VRAM[off] = mask0;
        off = off +% sy;
    }
}

#[inline(never)]
#[hot]
pub fn fill_vert_dashed(off0: u16, dy: u8, sy: u16, mask0: u8, color: u8) {
    let mut off: u16 = off0;
    let mut cnt: u8 = dy +% 1u8;
    let phase_bit: u8 = if (color & 0x40u8) != 0u8 { 4u8 } else { 0u8 };
    while cnt != 0u8 {
        if (cnt & 4u8) == phase_bit {
            VRAM[off] = mask0;
        }
        off = off +% sy;
        cnt = cnt -% 1u8;
    }
}

pub fn main() -> u8 {
    fill_horiz(0u16, 4u8, 0xAAu8, 0x55u8);
    fill_vert_solid(10u16, 3u8, 4u16, 0x33u8);
    fill_vert_dashed(30u16, 5u8, 2u16, 0x77u8, 0x40u8);
    if VRAM[1] == 0xAAu8
        && VRAM[2] == 0xAAu8
        && VRAM[3] == 0xAAu8
        && VRAM[4] == 0x55u8
        && VRAM[10] == 0x33u8
        && VRAM[14] == 0x33u8
        && VRAM[18] == 0x33u8
        && VRAM[22] == 0x33u8
        && VRAM[30] == 0x77u8
        && VRAM[32] == 0x77u8
        && VRAM[34] == 0x77u8
        && VRAM[36] == 0x00u8
    {
        1u8
    } else {
        0u8
    }
}
"#;
    let prog = aun_front::compile_str(0, src).expect("front #932");
    let out =
        aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release()).expect("z80 #932");
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["__aun_start"], 0, 50_000);
    assert_eq!(cpu.a, 1, "issue #932: Z80 VM execution must return 1");
}

#[test]
fn issue935_u16_small_const_cmp_preserves_hl_without_sbc_spill() {
    let src = r#"
struct Ball {
    pad: [u8; 10],
    y_px: u16,
    hit: u8,
}

static mut BALL: Ball = Ball {
    pad: [0u8; 10],
    y_px: 0u16,
    hit: 0u8,
};

#[inline(never)]
pub fn collide_walls(b: &mut Ball) {
    let by: u16 = b.y_px;
    if by < 98u16 {
        return;
    }
    if (by -% 264u16) <= 87u16 {
        b.hit = 1u8;
        return;
    }
    if by >= 240u16 && (by -% 240u16) < 176u16 {
        b.hit = 2u8;
    }
}

pub fn main() -> u8 {
    BALL.y_px = 50u16;
    BALL.hit = 0u8;
    collide_walls(&mut BALL);
    let h0 = BALL.hit;

    BALL.y_px = 300u16;
    BALL.hit = 0u8;
    collide_walls(&mut BALL);
    let h1 = BALL.hit;

    BALL.y_px = 400u16;
    BALL.hit = 0u8;
    collide_walls(&mut BALL);
    let h2 = BALL.hit;

    BALL.y_px = 200u16;
    BALL.hit = 0u8;
    collide_walls(&mut BALL);
    let h3 = BALL.hit;

    if h0 == 0u8 && h1 == 1u8 && h2 == 2u8 && h3 == 0u8 {
        1u8
    } else {
        0u8
    }
}
"#;
    for goal in [aun_ir::OptGoal::Size, aun_ir::OptGoal::Speed] {
        let mut prog = aun_front::compile_str(0, src).expect("front #935");
        prog.opt_goal = goal;
        let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
            .expect("z80 #935");
        let fn_asm = out
            .asm_listing
            .split("\ncollide_walls:\n")
            .nth(1)
            .unwrap()
            .split("\n\n")
            .next()
            .unwrap();
        if goal == aun_ir::OptGoal::Speed {
            assert!(
                !fn_asm.contains("sbc hl, de"),
                "issue #935 (Speed): u16 < K (K < 256) should use non-destructive H==0 && L<K instead of sbc hl, de:\n{fn_asm}"
            );
        }
        assert!(
            !fn_asm.contains("__aun_ram"),
            "issue #935 ({goal:?}): by should stay live across compares without spilling to __aun_ram:\n{fn_asm}"
        );
        assert!(
            fn_asm.contains("cp 0x62") && fn_asm.contains("cp 0x58") && fn_asm.contains("cp 0xF0"),
            "issue #935 ({goal:?}): expected cp 0x62 (<98), cp 0x58 (<=87), and cp 0xF0 (>=240):\n{fn_asm}"
        );
        let mut cpu = Z80::new();
        let mut hal = MockHal::default();
        cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
            .copy_from_slice(&out.resident_bin);
        cpu.call(&mut hal, out.symbols["__aun_start"], 0, 50_000);
        assert_eq!(
            cpu.a, 1,
            "issue #935 ({goal:?}): Z80 VM execution must return 1"
        );
    }
}

#[test]
fn issue936_adjacent_io_port_uses_inc_c_instead_of_ram_reload() {
    let src = r#"
static mut GVRAM: [u8; 32] = [0u8; 32];

#[inline(never)]
pub fn read_kanji_rows(hi: u8, lo0: u8, h: u8, rem0: u8, reset_rem: u8) {
    let mut lo: u8 = lo0;
    let mut rem: u8 = rem0;
    let port: u8 = if (hi & 0x10u8) != 0u8 { 0xECu8 } else { 0xE8u8 };
    io_out(port +% 1u8, hi);
    let mut gv: u16 = 0u16;
    for _r in 0u8..h {
        io_out(port, lo);
        let mut right: u8 = io_in(port);
        let mut left: u8 = io_in(port +% 1u8);
        lo = lo +% 1u8;
        if rem == 0u8 {
            io_out(port, lo);
            right |= io_in(port);
            left |= io_in(port +% 1u8);
            lo = lo +% 1u8;
            rem = reset_rem;
        } else {
            rem = rem -% 1u8;
        }
        GVRAM[gv] = left;
        GVRAM[gv +% 1u16] = right;
        gv = gv +% 2u16;
    }
}

pub fn main() -> u8 {
    read_kanji_rows(0x12u8, 0x01u8, 2u8, 0u8, 1u8);
    if GVRAM[0] == 0xEDu8 && GVRAM[1] == 0xECu8 && GVRAM[2] == 0xEDu8 && GVRAM[3] == 0xECu8 {
        1u8
    } else {
        0u8
    }
}
"#;
    let prog = aun_front::compile_str(0, src).expect("front #936");
    let out =
        aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release()).expect("z80 #936");
    let fn_asm = out
        .asm_listing
        .split("\nread_kanji_rows:\n")
        .nth(1)
        .unwrap()
        .split("\n\n")
        .next()
        .unwrap();
    let inc_c_count = fn_asm.lines().filter(|l| l.trim() == "inc c").count();
    assert!(
        inc_c_count >= 2,
        "issue #936: expected at least 2 `inc c` transitions for adjacent `io_in(port +% 1u8)`:\n{fn_asm}"
    );
    assert!(
        !out.resident_bin.is_empty(),
        "issue #936: binary must assemble cleanly"
    );
}

#[test]
fn issue936_nested_outer_char_loop_still_uses_inc_c() {
    let src = r#"
static mut GVRAM: [u8; 64] = [0u8; 64];
static mut CHARS: [u8; 4] = [0x12u8, 0x02u8, 0x14u8, 0x04u8];

#[inline(never)]
pub fn draw_kanji_str(len: u8, h: u8, reset_rem: u8) {
    let mut gv: u16 = 0u16;
    for ci in 0u8..len {
        let hi: u8 = CHARS[ci];
        let mut lo: u8 = ci;
        let mut rem: u8 = 0u8;
        let port: u8 = if (hi & 0x10u8) != 0u8 { 0xECu8 } else { 0xE8u8 };
        io_out(port +% 1u8, hi);
        for _r in 0u8..h {
            io_out(port, lo);
            let mut right: u8 = io_in(port);
            let mut left: u8 = io_in(port +% 1u8);
            lo = lo +% 1u8;
            if rem == 0u8 {
                io_out(port, lo);
                right |= io_in(port);
                left |= io_in(port +% 1u8);
                lo = lo +% 1u8;
                rem = reset_rem;
            } else {
                rem = rem -% 1u8;
            }
            GVRAM[gv] = left;
            GVRAM[gv +% 1u16] = right;
            gv = gv +% 2u16;
        }
    }
}

pub fn main() -> u8 {
    draw_kanji_str(2u8, 2u8, 1u8);
    1u8
}
"#;
    let prog = aun_front::compile_str(0, src).expect("front #936 nested");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("z80 #936 nested");
    let fn_asm = out
        .asm_listing
        .split("\ndraw_kanji_str:\n")
        .nth(1)
        .unwrap()
        .split("\n\n")
        .next()
        .unwrap();
    let inc_c_count = fn_asm.lines().filter(|l| l.trim() == "inc c").count();
    assert!(
        inc_c_count >= 2,
        "issue #936 (nested outer char loop): expected >= 2 `inc c` for adjacent `io_in(port +% 1u8)`:\n{fn_asm}"
    );
}

#[test]
fn issue932_dashed_bresenham_xmajor_and_ymajor_de_sy_ix() {
    let src = r#"
volatile static mut GVRAM_ALU: [u8; 16000] @ 0xC000;

#[inline(never)]
#[requires(di)]
fn xl_xmajor_dash(off0: u16, mask0: u8, dx: u8, dy: u8, sy: u16, phase: u8) {
    let mut off: u16 = off0;
    let mut mask: u8 = mask0;
    let mut err: u8 = dx >> 1u8;
    let mut rem: u8 = dx;
    let mut step: u8 = phase;
    loop {
        if (step & 4u8) == 0u8 {
            GVRAM_ALU[off] = mask;
        }
        step = step +% 1u8;
        mask = (mask >> 1u8) | (mask << 7u8);
        if (mask & 0x80u8) != 0u8 {
            off = off +% 1u16;
        }
        if err < dy {
            err = (err -% dy) +% dx;
            off = off +% sy;
        } else {
            err = err -% dy;
        }
        if rem == 0u8 {
            break;
        }
        rem = rem -% 1u8;
    }
}

#[inline(never)]
#[requires(di)]
fn xl_ymajor_dash(off0: u16, mask0: u8, dx: u8, dy: u8, sy: u16, phase: u8) {
    let mut off: u16 = off0;
    let mut mask: u8 = mask0;
    let mut err: u8 = dy >> 1u8;
    let mut rem: u8 = dy;
    let mut step: u8 = phase;
    loop {
        if (step & 4u8) == 0u8 {
            GVRAM_ALU[off] = mask;
        }
        step = step +% 1u8;
        off = off +% sy;
        if err < dx {
            err = (err -% dx) +% dy;
            mask = (mask >> 1u8) | (mask << 7u8);
            if (mask & 0x80u8) != 0u8 {
                off = off +% 1u16;
            }
        } else {
            err = err -% dx;
        }
        if rem == 0u8 {
            break;
        }
        rem = rem -% 1u8;
    }
}

pub fn main() -> u8 {
    critical {
        xl_xmajor_dash(100u16, 0x80u8, 9u8, 3u8, 80u16, 0u8);
        xl_ymajor_dash(2000u16, 0x80u8, 3u8, 9u8, 80u16, 2u8);
    }
    GVRAM_ALU[100u16] +% GVRAM_ALU[2000u16]
}
"#;
    let mut prog = aun_front::compile_str(0, src).expect("front #932 dash");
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
    .expect("z80 #932 dash");

    let xm_asm = out
        .asm_listing
        .split("\nxl_xmajor_dash:\n")
        .nth(1)
        .unwrap()
        .split("\n\n")
        .next()
        .unwrap();
    let ym_asm = out
        .asm_listing
        .split("\nxl_ymajor_dash:\n")
        .nth(1)
        .unwrap()
        .split("\n\n")
        .next()
        .unwrap();

    assert!(
        xm_asm.contains("ld (hl), c")
            && xm_asm.contains("rrc c\n    jr nc,")
            && xm_asm.contains("sub (ix + 0)\n    jr nc,")
            && xm_asm.contains("add hl, de")
            && xm_asm.contains("bit 2, (ix ")
            && xm_asm.contains("inc (ix "),
        "issue #932: xl_xmajor_dash must use HL=off, DE=sy, C=mask, A=err, IX=&params + bit 2/inc (ix+d):\n{xm_asm}"
    );
    assert!(
        ym_asm.contains("ld (hl), c")
            && ym_asm.contains("add hl, de\n    sub (ix + 0)\n    jr nc,")
            && ym_asm.contains("rrc c\n    jr nc,")
            && ym_asm.contains("bit 2, (ix ")
            && ym_asm.contains("inc (ix ")
            && ym_asm.contains("djnz xl_ymajor_dash_"),
        "issue #932: xl_ymajor_dash must use HL=off, DE=sy, C=mask, A=err, IX=&params + bit 2/inc (ix+d):\n{ym_asm}"
    );

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["__aun_start"], 0, 500_000);

    // Verify X-major dashed (off=100, mask=0x80, dx=9, dy=3, sy=80, phase=0)
    let mut off: usize = 100;
    let mut mask: u8 = 0x80;
    let mut err: u8 = 9 >> 1;
    let mut step: u8 = 0;
    let mut expected_x = [0u8; 400];
    for _ in 0..=9 {
        if (step & 4) == 0 {
            expected_x[off - 100] = mask;
        }
        step = step.wrapping_add(1);
        mask = mask.rotate_right(1);
        if (mask & 0x80) != 0 {
            off += 1;
        }
        if err < 3 {
            err = err.wrapping_sub(3).wrapping_add(9);
            off += 80;
        } else {
            err = err.wrapping_sub(3);
        }
    }
    for (i, &exp) in expected_x.iter().enumerate() {
        assert_eq!(
            cpu.ram[0xC000 + 100 + i],
            exp,
            "X-major dash mismatch at +{i}"
        );
    }

    // Verify Y-major dashed (off=2000, mask=0x80, dx=3, dy=9, sy=80, phase=2)
    let mut off: usize = 2000;
    let mut mask: u8 = 0x80;
    let mut err: u8 = 9 >> 1;
    let mut step: u8 = 2;
    let mut expected_y = [0u8; 1000];
    for _ in 0..=9 {
        if (step & 4) == 0 {
            expected_y[off - 2000] = mask;
        }
        step = step.wrapping_add(1);
        off += 80;
        if err < 3 {
            err = err.wrapping_sub(3).wrapping_add(9);
            mask = mask.rotate_right(1);
            if (mask & 0x80) != 0 {
                off += 1;
            }
        } else {
            err = err.wrapping_sub(3);
        }
    }
    for (i, &exp) in expected_y.iter().enumerate() {
        assert_eq!(
            cpu.ram[0xC000 + 2000 + i],
            exp,
            "Y-major dash mismatch at +{i}"
        );
    }
}

#[test]
fn issue947_hot_u16_range_check_uses_h_zero_split_even_when_hl_dead() {
    let src = r#"
#[inline(never)]
#[hot]
fn in_band_hot(y: u16) -> u8 {
    let d: u16 = y -% 228u16;
    if d < 49u16 {
        return 1u8;
    }
    return 0u8;
}

#[inline(never)]
fn in_band_size(y: u16) -> u8 {
    let d: u16 = y -% 228u16;
    if d < 49u16 {
        return 1u8;
    }
    return 0u8;
}

pub fn main() -> u8 {
    let a: u8 = in_band_hot(227u16);
    let b: u8 = in_band_hot(228u16);
    let c: u8 = in_band_hot(276u16);
    let d: u8 = in_band_hot(277u16);
    let e: u8 = in_band_size(250u16);
    a +% (b << 1u8) +% (c << 2u8) +% (d << 3u8) +% (e << 4u8)
}
"#;
    let mut prog = aun_front::compile_str(0, src).expect("front #947");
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
    .expect("z80 #947");

    let hot_asm = out
        .asm_listing
        .split("\nin_band_hot:\n")
        .nth(1)
        .unwrap()
        .split("\n\n")
        .next()
        .unwrap();
    assert!(
        hot_asm.contains("ld a, h\n    or a")
            && hot_asm.contains("cp 0x31")
            && !hot_asm.contains("sbc hl, de"),
        "issue #947: #[hot] u16 < 49 must emit H==0 split compare even when HL is dead:\n{hot_asm}"
    );

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["__aun_start"], 0, 100_000);
    // a=0, b=1 (2), c=1 (4), d=0, e=1 (16) -> 22
    assert_eq!(cpu.a, 22u8);
}

#[test]
fn issue943_step_free_dashed_bresenham_uses_bit_k_b() {
    let src = r#"
volatile static mut GVRAM_ALU: [u8; 16000] @ 0xC000;

#[inline(never)]
#[hot]
#[requires(di)]
fn xl_xmajor_dash_b(off0: u16, mask0: u8, dx: u8, dy: u8, sy: u16) {
    let mut off: u16 = off0;
    let mut mask: u8 = mask0;
    let mut err: u8 = dx >> 1u8;
    let mut cnt: u8 = dx +% 1u8;
    loop {
        if (cnt & 4u8) == 0u8 {
            GVRAM_ALU[off] = mask;
        }
        mask = (mask >> 1u8) | (mask << 7u8);
        if (mask & 0x80u8) != 0u8 {
            off = off +% 1u16;
        }
        if err < dy {
            err = (err -% dy) +% dx;
            off = off +% sy;
        } else {
            err = err -% dy;
        }
        cnt = cnt -% 1u8;
        if cnt == 0u8 {
            break;
        }
    }
}

#[inline(never)]
#[hot]
#[requires(di)]
fn xl_ymajor_dash_b(off0: u16, mask0: u8, dx: u8, dy: u8, sy: u16) {
    let mut off: u16 = off0;
    let mut mask: u8 = mask0;
    let mut err: u8 = dy >> 1u8;
    let mut cnt: u8 = dy +% 1u8;
    loop {
        if (cnt & 4u8) != 0u8 {
            GVRAM_ALU[off] = mask;
        }
        off = off +% sy;
        if err < dx {
            err = (err -% dx) +% dy;
            mask = (mask >> 1u8) | (mask << 7u8);
            if (mask & 0x80u8) != 0u8 {
                off = off +% 1u16;
            }
        } else {
            err = err -% dx;
        }
        cnt = cnt -% 1u8;
        if cnt == 0u8 {
            break;
        }
    }
}

pub fn main() -> u8 {
    critical {
        xl_xmajor_dash_b(100u16, 0x80u8, 9u8, 3u8, 80u16);
        xl_ymajor_dash_b(2000u16, 0x80u8, 3u8, 9u8, 80u16);
    }
    GVRAM_ALU[100u16] +% GVRAM_ALU[2000u16]
}
"#;
    let mut prog = aun_front::compile_str(0, src).expect("front #943");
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
    .expect("z80 #943");

    let xm_asm = out
        .asm_listing
        .split("\nxl_xmajor_dash_b:\n")
        .nth(1)
        .unwrap()
        .split("\n\n")
        .next()
        .unwrap();
    let ym_asm = out
        .asm_listing
        .split("\nxl_ymajor_dash_b:\n")
        .nth(1)
        .unwrap()
        .split("\n\n")
        .next()
        .unwrap();

    assert!(
        xm_asm.contains("bit 2, b\n    jr nz,")
            && xm_asm.contains("ld (hl), c")
            && xm_asm.contains("rrc c\n    jr nc,")
            && xm_asm.contains("djnz xl_xmajor_dash_b_")
            && !xm_asm.contains("inc (ix"),
        "issue #943: xl_xmajor_dash_b must use step-free bit 2, b in IX kernel:\n{xm_asm}"
    );
    assert!(
        ym_asm.contains("bit 2, b\n    jr z,")
            && ym_asm.contains("ld (hl), c")
            && ym_asm.contains("add hl, de\n    sub (ix + 0)\n    jr nc,")
            && ym_asm.contains("djnz xl_ymajor_dash_b_")
            && !ym_asm.contains("inc (ix"),
        "issue #943: xl_ymajor_dash_b must use step-free bit 2, b in IX kernel:\n{ym_asm}"
    );

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["__aun_start"], 0, 500_000);

    let mut off: usize = 100;
    let mut mask: u8 = 0x80;
    let mut err: u8 = 9 >> 1;
    let mut cnt: u8 = 10;
    let mut expected_x = [0u8; 400];
    while cnt != 0 {
        if (cnt & 4) == 0 {
            expected_x[off - 100] = mask;
        }
        mask = mask.rotate_right(1);
        if (mask & 0x80) != 0 {
            off += 1;
        }
        if err < 3 {
            err = err.wrapping_sub(3).wrapping_add(9);
            off += 80;
        } else {
            err = err.wrapping_sub(3);
        }
        cnt -= 1;
    }
    for (i, &exp) in expected_x.iter().enumerate() {
        assert_eq!(
            cpu.ram[0xC000 + 100 + i],
            exp,
            "X-major step-free dash mismatch at +{i}"
        );
    }

    let mut off: usize = 2000;
    let mut mask: u8 = 0x80;
    let mut err: u8 = 9 >> 1;
    let mut cnt: u8 = 10;
    let mut expected_y = [0u8; 1000];
    while cnt != 0 {
        if (cnt & 4) != 0 {
            expected_y[off - 2000] = mask;
        }
        off += 80;
        if err < 3 {
            err = err.wrapping_sub(3).wrapping_add(9);
            mask = mask.rotate_right(1);
            if (mask & 0x80) != 0 {
                off += 1;
            }
        } else {
            err = err.wrapping_sub(3);
        }
        cnt -= 1;
    }
    for (i, &exp) in expected_y.iter().enumerate() {
        assert_eq!(
            cpu.ram[0xC000 + 2000 + i],
            exp,
            "Y-major step-free dash mismatch at +{i}"
        );
    }
}

#[test]
fn issue942_write_only_contiguous_struct_stores_walk_hl_without_ix() {
    let src = r#"
struct VfxLine {
    x0: u8,
    y0: u8,
    x1: u8,
    y1: u8,
    color: u8,
}

static mut S_VFX_CNT: u8 = 0u8;
static mut S_VFX_BUF: [VfxLine; 16] = [
    VfxLine { x0: 0u8, y0: 0u8, x1: 0u8, y1: 0u8, color: 0u8 }; 16
];

#[inline(never)]
fn push_xor_line(x0: u8, y0: u8, x1: u8, y1: u8, color: u8) {
    let cnt: u8 = S_VFX_CNT;
    if cnt < 16u8 {
        S_VFX_CNT = cnt +% 1u8;
        let v: &mut VfxLine = &mut S_VFX_BUF[cnt as u16];
        v.x0 = x0;
        v.y0 = y0;
        v.x1 = x1;
        v.y1 = y1;
        v.color = color;
    }
}

pub fn main() -> u8 {
    push_xor_line(11u8, 22u8, 33u8, 44u8, 55u8);
    push_xor_line(1u8, 2u8, 3u8, 4u8, 5u8);
    let a: &VfxLine = &S_VFX_BUF[0u16];
    let b: &VfxLine = &S_VFX_BUF[1u16];
    a.x0 +% a.y0 +% a.x1 +% a.y1 +% a.color +% b.x0 +% b.color
}
"#;
    let mut prog = aun_front::compile_str(0, src).expect("front #942");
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
    .expect("z80 #942");

    let push_asm = out
        .asm_listing
        .split("\npush_xor_line:\n")
        .nth(1)
        .unwrap()
        .split("\n\n")
        .next()
        .unwrap();
    assert!(
        !push_asm.contains("push ix") && !push_asm.contains("ld (ix"),
        "issue #942: write-only contiguous struct push must not allocate an IX frame:\n{push_asm}"
    );
    assert!(
        push_asm.contains("ld (hl),") && push_asm.contains("inc hl"),
        "issue #942: expected sequential HL walk (ld (hl), r; inc hl):\n{push_asm}"
    );

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["__aun_start"], 0, 100_000);
    // 11+22+33+44+55 + 1+5 = 171
    assert_eq!(cpu.a, 171u8);
}

#[test]
fn issue949_blit_1x5_avoids_ix_iy_double_index_overhead() {
    let src = r#"
volatile static mut GVRAM: [u8; 16000] @ 0xC000;
static mut SRC: [u8; 5] = [0x11u8, 0x22u8, 0x33u8, 0x44u8, 0x55u8];

#[inline(never)]
#[hot]
fn blit_1x5(dst_off: u16, src: &[u8; 5]) {
    let mut off: u16 = dst_off;
    let mut i: u8 = 0u8;
    while i < 5u8 {
        GVRAM[off] = src[i as u16];
        off = off +% 80u16;
        i = i +% 1u8;
    }
}

pub fn main() -> u8 {
    blit_1x5(10u16, &SRC);
    GVRAM[10u16] +% GVRAM[90u16] +% GVRAM[170u16] +% GVRAM[250u16] +% GVRAM[330u16]
}
"#;
    let mut prog = aun_front::compile_str(0, src).expect("front #949");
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
    .expect("z80 #949");

    let blit_asm = out
        .asm_listing
        .split("\nblit_1x5:\n")
        .nth(1)
        .unwrap()
        .split("\n\n")
        .next()
        .unwrap();
    assert!(
        !(blit_asm.contains("push ix") && blit_asm.contains("push iy")),
        "issue #949: blit_1x5 must not use both IX and IY:\n{blit_asm}"
    );

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["__aun_start"], 0, 100_000);
    // 0x11+0x22+0x33+0x44+0x55 = 0xFF
    assert_eq!(cpu.a, 0xFFu8);
}
