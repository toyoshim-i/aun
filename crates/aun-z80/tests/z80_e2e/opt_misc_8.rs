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
