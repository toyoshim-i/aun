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
    let ym_legacy_ix = ym_asm.contains("ld (hl), c")
        && ym_asm.contains("add hl, de\n    sub (ix + 0)\n    jr nc,")
        && ym_asm.contains("rrc c\n    jr nc,")
        && ym_asm.contains("bit 2, (ix ")
        && ym_asm.contains("inc (ix ")
        && ym_asm.contains("djnz xl_ymajor_dash_");
    let ym_loop_body = ym_asm.split("xl_ymajor_dash_bb1:").nth(1).unwrap_or("");
    let ym_vmir_shadow = ym_loop_body.contains("ld (hl), a")
        && ym_loop_body.contains("add hl, de")
        && ym_loop_body.contains("bit 2, c")
        && ym_loop_body.contains("inc c")
        && ym_loop_body.contains("rrca")
        && ym_loop_body.contains("jr nc,")
        && ym_loop_body.contains("djnz xl_ymajor_dash_")
        && !ym_loop_body.contains("__aun_ram");
    assert!(
        ym_legacy_ix || ym_vmir_shadow,
        "issue #932: xl_ymajor_dash must use HL=off, DE=sy with zero loop RAM spills (IX or shadow-reg):\n{ym_asm}"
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

#[test]
fn issue952_flush_vfx_elides_redundant_zero_guard_and_uses_djnz_across_volatile() {
    let src = r#"
target pc88 : z80 {
    space MainRam @ 0x0100..0xBFFF;
    stack MainStack @ 0xBE00..0xBFFF;
    bank_group HighWindow @ 0xC000..0xFFFF {
        bank HighMainRam @ 0xC000..0xFFFF;
        bank VramAlu @ 0xC000..0xFFFF requires di;
        default HighMainRam;
        switch(to) {
            HighMainRam => { asm!("nop", clobbers(a)); }
            VramAlu     => { asm!("nop", clobbers(a)); }
        }
    }
    interrupt_controller Int {
        disable => asm!("di");
        enable => asm!("ei");
    }
}

struct Item { off: u8, v0: u8, flag: u8, v1: u8, pad: u8 }
struct Queue { n: u8, items: [Item; 8] }

static mut G_Q: Queue = Queue {
    n: 0u8,
    items: [Item { off: 0u8, v0: 0u8, flag: 0u8, v1: 0u8, pad: 0u8 }; 8],
};

#[space(VramAlu)]
volatile static mut GVRAM: [u8; 256] @ 0xC000;

#[inline(never)]
fn flush_queue() {
    let n: u8 = G_Q.n;
    if n == 0u8 {
        return;
    }
    G_Q.n = 0u8;
    with bank(VramAlu) {
        for i in 0u8..n {
            let off: u8 = G_Q.items[i].off;
            GVRAM[off as u16] = G_Q.items[i].v0;
            if G_Q.items[i].flag != 0u8 {
                GVRAM[(off +% 1u8) as u16] = G_Q.items[i].v1;
            }
        }
    }
}

pub fn main() -> u8 {
    G_Q.items[0].off = 4u8;
    G_Q.items[0].v0 = 0x11u8;
    G_Q.items[0].flag = 1u8;
    G_Q.items[0].v1 = 0x22u8;
    G_Q.items[1].off = 10u8;
    G_Q.items[1].v0 = 0x33u8;
    G_Q.items[1].flag = 0u8;
    G_Q.n = 2u8;
    flush_queue();
    let mut sum: u8 = 0u8;
    with bank(VramAlu) {
        sum = GVRAM[4u16] +% GVRAM[5u16] +% GVRAM[10u16];
    }
    sum +% G_Q.n
}
"#;
    let mut prog = aun_front::compile_str(0, src).expect("front #952 flush");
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
    .expect("z80 #952 flush");

    let flush_asm = out
        .asm_listing
        .split("\nflush_queue:\n")
        .nth(1)
        .unwrap()
        .split("\nmain:\n")
        .next()
        .unwrap();
    assert!(
        flush_asm.contains("djnz "),
        "issue #952: flush_queue must lower loop latch to djnz across volatile region:\n{flush_asm}"
    );
    assert!(
        !flush_asm.contains("dec b\n"),
        "issue #952: flush_queue must not leave dec b; jr nz:\n{flush_asm}"
    );
    // Only the initial `n == 0` guard and the inner `flag != 0` check should emit `or a` (not a
    // redundant third `or a` pre-loop zero-trip guard after `G_Q.n == 0` already returned).
    let or_a_count = flush_asm.matches("\n    or a\n").count();
    assert_eq!(
        or_a_count, 2,
        "issue #952: redundant pre-loop zero-trip guard must be elided (expected 2 `or a`, got {or_a_count}):\n{flush_asm}"
    );

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["__aun_start"], 0, 100_000);
    assert_eq!(cpu.a, 0x66u8);
}

#[test]
fn issue952_vertical_solid_and_dashed_loops_use_djnz_and_no_redundant_ex_de_hl() {
    let src = r#"
target pc88 : z80 {
    space MainRam @ 0x0100..0xBFFF;
    stack MainStack @ 0xBE00..0xBFFF;
    bank_group HighWindow @ 0xC000..0xFFFF {
        bank HighMainRam @ 0xC000..0xFFFF;
        bank VramAlu @ 0xC000..0xFFFF requires di;
        default HighMainRam;
        switch(to) {
            HighMainRam => { asm!("nop", clobbers(a)); }
            VramAlu     => { asm!("nop", clobbers(a)); }
        }
    }
    interrupt_controller Int {
        disable => asm!("di");
        enable => asm!("ei");
    }
}

#[space(VramAlu)]
volatile static mut GVRAM: [u8; 4096] @ 0xC000;

#[inline(never)]
fn draw_vert(off: u16, dashed: u8, mask0: u8, cnt: u8, sy: u16, phase_bit: u8) {
    with bank(VramAlu) {
        let mut cur: u16 = off;
        if dashed != 0u8 {
            let mut rem: u8 = cnt;
            while rem != 0u8 {
                if ((rem ^ phase_bit) & 4u8) == 0u8 {
                    GVRAM[cur] = mask0;
                }
                cur = cur +% sy;
                rem = rem -% 1u8;
            }
        } else {
            if cnt == 0u8 {
                return;
            }
            for _ in 0u8..cnt {
                GVRAM[cur] = mask0;
                cur = cur +% sy;
            }
        }
    }
}

pub fn main() -> u8 {
    draw_vert(0u16, 0u8, 0x10u8, 3u8, 80u16, 0u8);
    draw_vert(1u16, 1u8, 0x05u8, 6u8, 80u16, 0u8);
    let mut sum: u8 = 0u8;
    with bank(VramAlu) {
        // Solid: rows 0, 1, 2 -> 3 * 0x10 = 0x30
        sum = GVRAM[0u16] +% GVRAM[80u16] +% GVRAM[160u16];
        // Dashed (rem = 6,5,4,3,2,1; (rem & 4)==0 for rem=3,2,1 -> rows 3,4,5 -> 3 * 0x05 = 0x0F)
        sum = sum +% GVRAM[1u16] +% GVRAM[81u16] +% GVRAM[161u16]
            +% GVRAM[241u16] +% GVRAM[321u16] +% GVRAM[401u16];
    }
    sum
}
"#;
    let mut prog = aun_front::compile_str(0, src).expect("front #952 vert");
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
    .expect("z80 #952 vert");

    let draw_asm = out
        .asm_listing
        .split("\ndraw_vert:\n")
        .nth(1)
        .unwrap()
        .split("\nmain:\n")
        .next()
        .unwrap();
    let djnz_count = draw_asm.matches("djnz ").count();
    assert_eq!(
        djnz_count, 2,
        "issue #952: both vertical solid and dashed loops must use djnz (found {djnz_count}):\n{draw_asm}"
    );
    assert!(
        !draw_asm.contains("ex de, hl"),
        "issue #952: draw_vert must not emit redundant ex de, hl wrapper pairs:\n{draw_asm}"
    );

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["__aun_start"], 0, 100_000);
    assert_eq!(cpu.a, 0x3Fu8);
}

#[test]
fn issue951_leaf_overlap_loop_keeps_bound_and_y_in_regs_and_handles_page_cross() {
    let src = r#"
struct RndState { n_saved: u8, pad: u8 }

static mut G_RND: RndState = RndState { n_saved: 0u8, pad: 0u8 };
static mut BALL_COL: [u8; 3] = [0u8; 3];
static mut BALL_Y: [u8; 3] @ 0x80FE;

#[inline(never)]
fn balls_overlap_rect(col: u8, y: u8, w: u8, h: u8) -> bool {
    let n: u8 = G_RND.n_saved;
    if n == 0u8 {
        return false;
    }
    let x1: u8 = col +% w;
    let y1: u8 = y +% h;
    for i in 0u8..n {
        let bx: u8 = BALL_COL[i];
        if bx < x1 && col < bx +% 2u8 {
            let by: u8 = BALL_Y[i];
            if by < y1 && y < by +% 5u8 {
                return true;
            }
        }
    }
    return false;
}

pub fn main() -> u8 {
    let mut res: u8 = 0u8;
    // Case 0: n == 0 -> false
    G_RND.n_saved = 0u8;
    if balls_overlap_rect(10u8, 20u8, 4u8, 6u8) {
        res = res | 1u8;
    }
    // Populate 3 balls (BALL_Y crosses page 0x80FE..0x8100 to exercise carry indexing!)
    G_RND.n_saved = 3u8;
    BALL_COL[0] = 2u8;
    BALL_Y[0] = 5u8;
    BALL_COL[1] = 12u8;
    BALL_Y[1] = 22u8;
    BALL_COL[2] = 40u8;
    BALL_Y[2] = 50u8;
    // Case 1: overlaps ball 1 (col 12..14, y 22..27 vs rect 10..14, 20..26) -> true (+2)
    if balls_overlap_rect(10u8, 20u8, 4u8, 6u8) {
        res = res | 2u8;
    }
    // Case 2: overlaps ball 2 at BALL_Y[2] (@ 0x8100, crossed page boundary!) -> true (+4)
    if balls_overlap_rect(41u8, 52u8, 2u8, 2u8) {
        res = res | 4u8;
    }
    // Case 3: miss (x overlaps ball 1, y does not) -> false (+0)
    if balls_overlap_rect(10u8, 30u8, 4u8, 4u8) {
        res = res | 8u8;
    }
    res
}
"#;
    let mut prog = aun_front::compile_str(0, src).expect("front #951");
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
    .expect("z80 #951");

    let fn_asm = out
        .asm_listing
        .split("\nballs_overlap_rect:\n")
        .nth(1)
        .unwrap()
        .split("\nmain:\n")
        .next()
        .unwrap();
    // Loop bound `n` stays in `B` (not reloaded from G_RND.n_saved inside the loop) and the
    // loop is rotated so the latch tests `cp b; jr c` directly.
    assert!(
        fn_asm.contains("cp b\n    jr c, balls_overlap_rect_"),
        "issue #951: rotated loop latch must keep bound in B (`cp b; jr c`), got:\n{fn_asm}"
    );
    // Cross-page `BALL_Y[i]` index preserves `BC`/`DE` via carry propagation (`adc a, 0x80; sub l`),
    // keeping loop bounds/coords in registers (`ld a, e; cp d` or `cp d` + `cp c`).
    assert!(
        fn_asm.contains("adc a, 0x80\n    sub l")
            && (fn_asm.contains("ld a, e\n    cp d")
                || (fn_asm.contains("cp d\n") && fn_asm.contains("cp c\n"))),
        "issue #951: cross-page 1-byte static index must preserve BC/DE for loop regs:\n{fn_asm}"
    );

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["__aun_start"], 0, 100_000);
    assert_eq!(cpu.a, 6u8, "expected bits 1|2 (6), got {}", cpu.a);
}

#[test]
fn issue963_z80_native_bitcount_and_vrp_nonzero_lowering() {
    let src = r#"
#[inline(never)]
fn sum_bits_u8(m0: u8) -> u8 {
    let mut m: u8 = m0;
    let mut acc: u8 = 0u8;
    while m != 0u8 {
        let bit: u8 = ctz(m);
        acc = acc +% (bit +% 1u8);
        m = m & (m -% 1u8);
    }
    acc
}

#[inline(never)]
fn ctz8_any(x: u8) -> u8 { ctz(x) }
#[inline(never)]
fn clz8_any(x: u8) -> u8 { clz(x) }
#[inline(never)]
fn ctz16_any(x: u16) -> u8 { ctz(x) }
#[inline(never)]
fn clz16_any(x: u16) -> u8 { clz(x) }
#[inline(never)]
fn ctz16_nz(x: u16) -> u8 {
    if x != 0u16 { ctz(x) } else { 99u8 }
}
#[inline(never)]
fn clz16_nz(x: u16) -> u8 {
    if x != 0u16 { clz(x) } else { 99u8 }
}
#[inline(never)]
fn popcnt8_any(x: u8) -> u8 { popcnt(x) }
#[inline(never)]
fn ctz32_any(x: u32) -> u8 { ctz(x) }

pub fn main() -> u8 {
    let mut ok: u8 = 1u8;
    // sum_bits_u8: bits of 0xA5 (0,2,5,7) -> (1+3+6+8) = 18; 0 -> 0; 0x80 -> 8
    if sum_bits_u8(0u8) != 0u8 { ok = 0u8; }
    if sum_bits_u8(0x01u8) != 1u8 { ok = 0u8; }
    if sum_bits_u8(0x80u8) != 8u8 { ok = 0u8; }
    if sum_bits_u8(0xA5u8) != 18u8 { ok = 0u8; }
    if sum_bits_u8(0xFFu8) != 36u8 { ok = 0u8; }

    // u8 ctz / clz including 0
    if ctz8_any(0u8) != 8u8 || ctz8_any(1u8) != 0u8 || ctz8_any(0x80u8) != 7u8 || ctz8_any(0x18u8) != 3u8 { ok = 0u8; }
    if clz8_any(0u8) != 8u8 || clz8_any(0x80u8) != 0u8 || clz8_any(1u8) != 7u8 || clz8_any(0x18u8) != 3u8 { ok = 0u8; }

    // u16 ctz / clz including 0 and high/low byte boundaries
    if ctz16_any(0u16) != 16u8 || ctz16_any(1u16) != 0u8 || ctz16_any(0x0080u16) != 7u8 { ok = 0u8; }
    if ctz16_any(0x0100u16) != 8u8 || ctz16_any(0x8000u16) != 15u8 { ok = 0u8; }
    if clz16_any(0u16) != 16u8 || clz16_any(0x8000u16) != 0u8 || clz16_any(0x0100u16) != 7u8 { ok = 0u8; }
    if clz16_any(0x0080u16) != 8u8 || clz16_any(1u16) != 15u8 { ok = 0u8; }
    if ctz16_nz(0u16) != 99u8 || ctz16_nz(0x0400u16) != 10u8 || ctz16_nz(0x0008u16) != 3u8 { ok = 0u8; }
    if clz16_nz(0u16) != 99u8 || clz16_nz(0x0400u16) != 5u8 || clz16_nz(0x0008u16) != 12u8 { ok = 0u8; }

    // Portable fallback paths (popcnt8, ctz32)
    if popcnt8_any(0u8) != 0u8 || popcnt8_any(0xA5u8) != 4u8 || popcnt8_any(0xFFu8) != 8u8 { ok = 0u8; }
    if ctz32_any(0u32) != 32u8 || ctz32_any(0x0001_0000u32) != 16u8 { ok = 0u8; }

    ok
}
"#;
    let prog = aun_front::compile_str(0, src).expect("front #963");
    let out = aun_z80::compile_z80_with_options(
        &prog,
        &[],
        CompileOptions {
            code_origin: 0x0100,
            ram_base: 0x8000,
            ..CompileOptions::release()
        },
    )
    .expect("z80 #963");

    let sum_asm = out
        .asm_listing
        .split("\nsum_bits_u8:\n")
        .nth(1)
        .unwrap()
        .split("\nctz8_any:\n")
        .next()
        .unwrap();
    assert!(
        sum_asm.contains("rrca") && !sum_asm.contains("ld l, 8"),
        "issue #963: VRP-proven non-zero ctz(u8) must emit native rrca loop without zero guard:\n{sum_asm}"
    );

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["__aun_start"], 0, 200_000);
    assert_eq!(
        cpu.a, 1u8,
        "issue #963 runtime bitcount verification failed"
    );
}

#[test]
fn issue963_z80_size_mode_outlines_shared_bitcount_helpers() {
    let src = r#"
#[inline(never)]
fn f1(m0: u8) -> u8 {
    let mut m: u8 = m0;
    let mut s: u8 = 0u8;
    while m != 0u8 { s = s +% ctz(m); m = m & (m -% 1u8); }
    s
}
#[inline(never)]
fn f2(m0: u8) -> u8 {
    let mut m: u8 = m0;
    let mut s: u8 = 1u8;
    while m != 0u8 { s = s +% ctz(m); m = m & (m -% 1u8); }
    s
}
#[inline(never)]
fn f3(m0: u8) -> u8 {
    let mut m: u8 = m0;
    let mut s: u8 = 2u8;
    while m != 0u8 { s = s +% ctz(m); m = m & (m -% 1u8); }
    s
}
#[inline(never)]
fn g1(x: u16) -> u8 { ctz(x) }
#[inline(never)]
fn g2(x: u16) -> u8 { ctz(x) +% 1u8 }
#[inline(never)]
fn h1(x: u16) -> u8 { clz(x) }
#[inline(never)]
fn h2(x: u16) -> u8 { clz(x) +% 1u8 }

pub fn main() -> u8 {
    let mut ok: u8 = 1u8;
    if f1(0x0Au8) != 4u8 || f2(0x0Au8) != 5u8 || f3(0x0Au8) != 6u8 { ok = 0u8; }
    if g1(0u16) != 16u8 || g1(0x0200u16) != 9u8 || g2(0x0004u16) != 3u8 { ok = 0u8; }
    if h1(0u16) != 16u8 || h1(0x0200u16) != 6u8 || h2(0x0004u16) != 14u8 { ok = 0u8; }
    ok
}
"#;
    let mut prog = aun_front::compile_str(0, src).expect("front #963 size");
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
    .expect("z80 #963 size");

    assert!(
        out.asm_listing.contains("call __aun_ctz8_nz")
            && out.asm_listing.contains("__aun_ctz8_nz:"),
        "issue #963: size mode with 3+ non-zero ctz8 sites should outline __aun_ctz8_nz:\n{}",
        out.asm_listing
    );
    assert!(
        out.asm_listing.contains("call __aun_ctz16")
            && out.asm_listing.contains("call __aun_clz16"),
        "issue #963: size mode with 2+ u16 ctz/clz sites should outline __aun_ctz16/__aun_clz16:\n{}",
        out.asm_listing
    );

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["__aun_start"], 0, 100_000);
    assert_eq!(cpu.a, 1u8, "issue #963 size-mode bitcount runtime failed");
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
        step_asm.contains("inc (ix + 0)")
            && step_asm.contains("inc (ix + 1)")
            && step_asm.contains("inc (ix + 2)")
            && step_asm.contains("(ix + 3)"),
        "issue #959: in-range fields must stay on IX despite far_flag (> +124) and &mut s.sub call:\n{step_asm}"
    );

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["__aun_start"], 0, 100_000);
    assert_eq!(cpu.a, 116u8, "issue #959 runtime mismatch");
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
fn issue969_interprocedural_truthy_only_bool_elides_caller_canonicalization() {
    let src = r#"
static mut HP: [u8; 4] = [0u8, 1u8, 5u8, 0x80u8];
static mut OUT: [u8; 6] = [0u8; 6];

#[inline(never)]
fn leaf_truthy(slot: u8, show: bool) {
    if !show && OUT[slot] == 0u8 {
        return;
    }
    if show {
        OUT[slot] = OUT[slot] +% 10u8;
    } else {
        OUT[slot] = 0u8;
    }
}

#[inline(never)]
fn fwd_truthy(slot: u8, show: bool) {
    leaf_truthy(slot, show);
}

#[inline(never)]
fn needs_canonical(slot: u8, flag: bool) {
    // Cast to u8 observes canonical 0/1 -> NOT truthy-only!
    OUT[slot] = flag as u8;
}

#[inline(never)]
pub fn caller_truthy(i: u8) {
    leaf_truthy(0u8, HP[i] != 0u8);
    fwd_truthy(1u8, HP[i +% 1u8] != 0u8);
}

#[inline(never)]
pub fn caller_canonical(i: u8) {
    needs_canonical(2u8, HP[i] != 0u8);
}

pub fn main() -> u8 {
    OUT[0] = 0u8;
    OUT[1] = 0u8;
    caller_truthy(0u8); // HP[0]=0 -> skip (0); HP[1]=1 -> +10 (10)
    caller_truthy(2u8); // HP[2]=5 -> +10 (10); HP[3]=0x80 -> +10 (20)
    caller_canonical(2u8); // HP[2]=5 != 0 -> must store canonical 1, NOT 5!
    caller_canonical(3u8); // HP[3]=0x80 != 0 -> must store canonical 1, NOT 0x80!
    // Expect OUT[0] == 10, OUT[1] == 20, OUT[2] == 1 -> sum = 31
    OUT[0] +% OUT[1] +% OUT[2]
}
"#;
    let mut prog = aun_front::compile_str(0, src).expect("front #969");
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
    .expect("z80 #969");

    let truthy_asm = out
        .asm_listing
        .split("\ncaller_truthy:\n")
        .nth(1)
        .unwrap()
        .split("\ncaller_canonical:\n")
        .next()
        .unwrap();
    assert!(
        !truthy_asm.contains("add a, 0xFF") && !truthy_asm.contains("rla"),
        "issue #969: caller passing `!= 0` to truthy-only private bool params must skip 0/1 canonicalization:\n{truthy_asm}"
    );

    let canon_asm = out
        .asm_listing
        .split("\ncaller_canonical:\n")
        .nth(1)
        .unwrap()
        .split("\nmain:\n")
        .next()
        .unwrap();
    assert!(
        canon_asm.contains("rla")
            || canon_asm.contains("sbc a, a")
            || canon_asm.contains("ld a, 0x01"),
        "issue #969: caller passing `!= 0` to non-truthy bool param (`as u8`) must still canonicalize:\n{canon_asm}"
    );

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["__aun_start"], 0, 100_000);
    assert_eq!(cpu.a, 31u8, "issue #969 runtime mismatch");
}

#[test]
fn issue970_vrp_folds_one_shl_01_to_add_one_and_osr_reduces_geometric_bitmask() {
    let src = r#"
static mut MASK: u8 = 0u8;
static mut TBL: [u8; 7] = [3u8, 1u8, 4u8, 1u8, 5u8, 9u8, 2u8];

#[inline(never)]
pub fn set_pair_bit(ci: u8) -> bool {
    if ci >= 2u8 {
        return false;
    }
    let bit: u8 = 1u8 << ci;
    MASK = MASK | bit;
    true
}

#[inline(never)]
pub fn scan_seven(live: u8) -> u8 {
    let mut best: u8 = 0u8;
    for k in 0u8..7u8 {
        let bit: u8 = 1u8 << k;
        if (live & bit) != 0u8 {
            if TBL[k] > best {
                best = TBL[k];
            }
        }
    }
    best
}

pub fn main() -> u8 {
    MASK = 0u8;
    let mut ok: u8 = 0u8;
    if set_pair_bit(0u8) { ok = ok +% 1u8; } // MASK |= 1 -> 1
    if set_pair_bit(1u8) { ok = ok +% 1u8; } // MASK |= 2 -> 3
    if !set_pair_bit(2u8) { ok = ok +% 1u8; } // rejected -> ok = 3
    let b1: u8 = scan_seven(0b0010_0101u8); // bits 0(3), 2(4), 5(9) -> 9
    let b2: u8 = scan_seven(0b0100_1010u8); // bits 1(1), 3(1), 6(2) -> 2
    // Expect ok(3) + MASK(3) + b1(9) + b2(2) = 17
    ok +% MASK +% b1 +% b2
}
"#;
    let mut prog = aun_front::compile_str(0, src).expect("front #970");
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
    .expect("z80 #970");

    let pair_asm = out
        .asm_listing
        .split("\nset_pair_bit:\n")
        .nth(1)
        .unwrap()
        .split("\nscan_seven:\n")
        .next()
        .unwrap();
    assert!(
        pair_asm.contains("inc a") && !pair_asm.contains("djnz"),
        "issue #970: 1u8 << ci (ci in 0..=1) must fold to `ci +% 1` (`inc a`, no shift loop):\n{pair_asm}"
    );

    let scan_asm = out
        .asm_listing
        .split("\nscan_seven:\n")
        .nth(1)
        .unwrap()
        .split("\nmain:\n")
        .next()
        .unwrap();
    assert!(
        !scan_asm.contains("_shl"),
        "issue #970: `1u8 << k` in `for k in 0u8..7u8` must strength-reduce to geometric bit doubling without variable shift loop:\n{scan_asm}"
    );

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["__aun_start"], 0, 100_000);
    assert_eq!(cpu.a, 17u8, "issue #970 runtime mismatch");
}

#[test]
fn issue962_bitfield_rmw_coalescing_runtime_bool_and_fixed_addr_bit_ops() {
    let src = r#"
target pc88 : z80 {}

#[bits]
struct Flags {
    f0: bool,
    f1: bool,
    f2: bool,
    f3: bool,
    f4: bool,
    f5: bool,
}

struct Work {
    pad: u8,
    flags: Flags,
    count: u8,
}

static mut F: Flags;
static mut W1: Work;
static mut W2: Work;
static mut OUT: u8;

#[inline(never)]
pub fn update_global_mix() {
    F.f0 = true;
    F.f1 = false;
    F.f3 = true;
}

#[inline(never)]
pub fn update_global_runtime_only(cond: bool) {
    F.f5 = cond;
}

#[inline(never)]
pub fn update_ref_runtime_only(w: &mut Work, cond: bool) {
    w.flags.f5 = cond;
}

#[inline(never)]
pub fn test_and_clear_global() {
    if F.f0 {
        F.f0 = false;
        OUT = OUT +% 1u8;
    }
}

#[inline(never)]
pub fn update_ref_mix(w: &mut Work, cond: bool) {
    w.flags.f0 = false;
    w.flags.f1 = true;
    w.flags.f5 = cond;
}

#[inline(never)]
pub fn set_then_test_clear_global() {
    F.f2 = true;
    if F.f3 {
        F.f3 = false;
        OUT = OUT +% 10u8;
    }
}

pub fn main() -> u8 {
    F.f1 = true;
    update_global_mix();                // F = 0b00_1001 (f0=1, f1=0, f3=1)
    update_global_runtime_only(true);   // F = 0b10_1001 (f5=1)
    test_and_clear_global();            // f0=0, OUT += 1 -> OUT=1, F=0b10_1000
    set_then_test_clear_global();       // f2=1, f3=0, OUT += 10 -> OUT=11, F=0b10_0100
    update_global_runtime_only(false);  // f5=0 -> F=0b00_0100 (4)

    W1.flags.f0 = true;
    update_ref_mix(&mut W1, true);      // W1.flags = 0b10_0010 (34)
    update_ref_mix(&mut W2, false);     // W2.flags = 0b00_0010 (2)
    update_ref_runtime_only(&mut W1, false); // W1.flags = 0b00_0010 (2)
    update_ref_runtime_only(&mut W2, true);  // W2.flags = 0b10_0010 (34)

    let mut acc: u8 = OUT; // 11
    if F.f2 { acc = acc +% 4u8; }       // +4 = 15
    if F.f5 { acc = acc +% 100u8; }     // false
    if W1.flags.f1 { acc = acc +% 2u8; } // +2 = 17
    if W1.flags.f5 { acc = acc +% 100u8; } // false
    if W2.flags.f1 { acc = acc +% 2u8; } // +2 = 19
    if W2.flags.f5 { acc = acc +% 32u8; } // +32 = 51
    acc
}
"#;
    let prog = aun_front::compile_str(0, src).expect("front #962");
    let out = aun_z80::compile_z80_with_options(
        &prog,
        &[],
        CompileOptions {
            code_origin: 0x0100,
            ram_base: 0x8000,
            ..CompileOptions::release()
        },
    )
    .expect("z80 #962");

    let section = |name: &str| -> &str {
        let marker = format!("\n{name}:\n");
        let after = out
            .asm_listing
            .split(&marker)
            .nth(1)
            .unwrap_or_else(|| panic!("missing {name} in asm:\n{}", out.asm_listing));
        after.split("\n\n").next().unwrap_or(after)
    };

    // 1. Mixed affine bitfield RMW coalesces `or 0x01; and 0xFD; or 0x08` -> `and 0xFD; or 0x09`.
    let mix_asm = section("update_global_mix");
    assert!(
        mix_asm.contains("and 0xFD") && mix_asm.contains("or 0x09") && !mix_asm.contains("or 0x01"),
        "issue #962: expected coalesced mixed affine RMW:\n{mix_asm}"
    );

    // 2. Runtime bool single-bit global store lowers to `res 5, (hl); or a; jr z; set 5, (hl)`.
    let rt_glob = section("update_global_runtime_only");
    assert!(
        rt_glob.contains("res 5, (hl)")
            && rt_glob.contains("set 5, (hl)")
            && !rt_glob.contains("rrca"),
        "issue #962: expected res/set branch lowering for runtime bool global store:\n{rt_glob}"
    );

    // 3. Runtime bool single-bit IX store lowers to `res 5, (ix + 1); or a; jr z; set 5, (ix + 1)`.
    let rt_ref = section("update_ref_runtime_only");
    assert!(
        rt_ref.contains("res 5, (ix + 1)")
            && rt_ref.contains("set 5, (ix + 1)")
            && !rt_ref.contains("rrca"),
        "issue #962: expected res/set branch lowering for runtime bool IX store:\n{rt_ref}"
    );

    // 4. Fixed-address bit-test-then-RMW (#608/#962) lowers to `ld hl, ...; bit 0, (hl); jr z; res 0, (hl)`.
    let tac = section("test_and_clear_global");
    assert!(
        tac.contains("bit 0, (hl)") && tac.contains("res 0, (hl)"),
        "issue #962: expected fixed-address bit-test-then-RMW:\n{tac}"
    );

    // 5. Mixed ref RMW drops both `and 0xDF` and redundant `and 0xE0` after `rrca` x3 on bool.
    let ref_mix = section("update_ref_mix");
    assert!(
        ref_mix.contains("and 0xDE")
            && !ref_mix.contains("and 0xDF")
            && !ref_mix.contains("and 0xE0"),
        "issue #962: expected affine fold + mask-free bool shift in update_ref_mix:\n{ref_mix}"
    );

    // 6. Adjacent fixed-address `set` + `bit`/`res` reuses `HL` (only one `ld hl, __aun_ram`).
    let stc = section("set_then_test_clear_global");
    assert!(
        stc.contains("set 2, (hl)")
            && stc.contains("bit 3, (hl)")
            && stc.contains("res 3, (hl)")
            && stc.matches("ld hl, __aun_ram\n").count() == 1,
        "issue #962: expected shared `ld hl, __aun_ram` across set + bit + res:\n{stc}"
    );

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["__aun_start"], 0, 100_000);
    assert_eq!(cpu.a, 51u8, "issue #962 runtime mismatch");
}

#[test]
fn issue962_bits_struct_equality_unmasked_z80_codegen_and_runtime() {
    let src = r#"
#[bits]
struct Vis {
    tidx: u8 in 0..=15,
    blink: bool,
    active: bool,
}

#[bits]
struct WideBits {
    lo: u8 in 0..=7,
    flag: bool,
    hi: u8,
    tail: bool,
}

static mut CUR: Vis;
static mut OLD: Vis;
static mut W_A: WideBits;
static mut W_B: WideBits;

#[inline(never)]
pub fn same_vis(a: Vis, b: Vis) -> bool {
    a == b
}

#[inline(never)]
pub fn vis_changed() -> u8 {
    if CUR != OLD { 1u8 } else { 0u8 }
}

#[inline(never)]
pub fn same_wide(a: WideBits, b: WideBits) -> bool {
    a == b
}

pub fn main() -> u8 {
    let mut acc: u8 = 0u8;
    CUR = Vis { tidx: 5u8, blink: true, active: false };
    OLD = Vis { tidx: 5u8, blink: true, active: false };
    if same_vis(CUR, OLD) { acc = acc +% 1u8; }
    if vis_changed() == 0u8 { acc = acc +% 2u8; }
    CUR.active = true;
    if !same_vis(CUR, OLD) { acc = acc +% 4u8; }
    if vis_changed() == 1u8 { acc = acc +% 8u8; }
    if CUR == (Vis { tidx: 5u8, blink: true, active: true }) { acc = acc +% 16u8; }

    W_A = WideBits { lo: 3u8, flag: true, hi: 0xA5u8, tail: false };
    W_B = WideBits { lo: 3u8, flag: true, hi: 0xA5u8, tail: false };
    if same_wide(W_A, W_B) { acc = acc +% 32u8; }
    W_B.tail = true;
    if !same_wide(W_A, W_B) { acc = acc +% 64u8; }

    let arr1: [Vis; 2] = [OLD, CUR];
    let arr2: [Vis; 2] = [OLD, CUR];
    if arr1 == arr2 { acc = acc +% 128u8; }
    acc
}
"#;
    let prog = aun_front::compile_str(0, src).expect("front #962 bits eq");
    let out = aun_z80::compile_z80_with_options(
        &prog,
        &[],
        CompileOptions {
            code_origin: 0x0100,
            ram_base: 0x8000,
            ..CompileOptions::release()
        },
    )
    .expect("z80 #962 bits eq");

    let section = |name: &str| -> &str {
        let marker = format!("\n{name}:\n");
        let after = out
            .asm_listing
            .split(&marker)
            .nth(1)
            .unwrap_or_else(|| panic!("missing {name} in asm:\n{}", out.asm_listing));
        after.split("\n\n").next().unwrap_or(after)
    };
    let vc = section("vis_changed");
    assert!(
        vc.contains("cp ") && !vc.contains("and "),
        "issue #962: expected unmasked byte cp in vis_changed:\n{vc}"
    );
    let sv = section("same_vis");
    assert!(
        sv.contains("cp ") && !sv.contains("and "),
        "issue #962: expected unmasked byte cp in same_vis:\n{sv}"
    );

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["__aun_start"], 0, 100_000);
    assert_eq!(cpu.a, 255u8, "issue #962 bits eq runtime mismatch");
}
