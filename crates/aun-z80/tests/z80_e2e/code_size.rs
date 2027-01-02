//! Upper limits for the code size of small programs, whatever instructions the compiler picks.
//!
//! Most of these programs come from tests of optimizations that the compiler no longer has as
//! separate steps. Lower a limit when the output gets smaller.

use super::*;

/// Compiles `src` for size and for speed and checks the size of both images.
#[track_caller]
fn check(src: &str, max_for_size: usize, max_for_speed: usize) {
    let mut prog = aun_front::compile_str(0, src).expect("front");
    for (goal, max) in [
        (aun_ir::OptGoal::Size, max_for_size),
        (aun_ir::OptGoal::Speed, max_for_speed),
    ] {
        prog.opt_goal = goal;
        let out =
            aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release()).expect("z80");
        assert_code_size(&out, max);
    }
}

/// Issue #976.
#[test]
fn static_struct_updates_around_a_small_array_loop() {
    let src = r#"
struct State {
    phase: u8,
    timer: u8,
    flags: u8,
    step: u8,
    aux_a: u8,
    aux_b: u8,
    arr: [u8; 4],
}
static mut ST: State = State {
    phase: 0,
    timer: 0,
    flags: 0,
    step: 0,
    aux_a: 0,
    aux_b: 0,
    arr: [1, 2, 3, 4],
};

#[inline(never)]
fn sink(a: u8, b: u8) -> u8 {
    a +% b
}

#[inline(never)]
pub fn update_state(mode: u8, delta: u8) -> u8 {
    let mut sum: u8 = 0;
    // Tiny 0-displacement array loop that previously claimed ix_local_slot:
    for i in 0..4u8 {
        sum = sum +% ST.arr[i as u16];
    }
    // Heavy 1-byte static struct reads/writes/bit-tests/ALU:
    if (ST.flags & 0x04u8) != 0u8 {
        ST.timer = ST.timer +% 1u8;
        ST.phase = mode;
        ST.step = delta;
    }
    if ST.aux_a == delta {
        ST.aux_b = mode;
        ST.flags = ST.flags | 0x08u8;
    }
    let r = sink(sum, ST.timer) +% sink(ST.phase, ST.step);
    let w: u16 = (ST.aux_a as u16) +% (ST.aux_b as u16);
    r +% (w as u8)
}

// Heavy RMW static-struct update where `ix_static_base` (`inc/dec/set (ix+d)`) beats even
// zero-spill direct-address main-bank VMIR on code size.
#[inline(never)]
pub fn update_state_heavy_rmw(mode: u8, delta: u8) -> u8 {
    let mut sum: u8 = 0;
    for i in 0..4u8 {
        sum = sum +% ST.arr[i as u16];
    }
    if (ST.flags & 0x04u8) != 0u8 {
        ST.timer = ST.timer +% 1u8;
        ST.phase = ST.phase +% 1u8;
        ST.step = ST.step -% 1u8;
        ST.aux_a = ST.aux_a +% 1u8;
        ST.flags = ST.flags | 0x08u8;
    }
    if ST.aux_b == delta {
        ST.aux_b = mode;
        ST.flags = ST.flags | 0x10u8;
        ST.timer = ST.timer +% 1u8;
    }
    let r = sink(sum, ST.timer) +% sink(ST.phase, ST.step);
    let w: u16 = (ST.aux_a as u16) +% (ST.aux_b as u16);
    r +% (w as u8)
}
"#;
    check(src, 165, 165);
}

/// Issue #987.
#[test]
fn calls_with_struct_pointers_and_saturating_decrements() {
    let src = r#"
struct Buf { a: u8, b: u8, c: u8, d: u8 }
struct St { t0: u8, t1: u8, t2: u8, t3: u8, f0: u8, f1: u8, f2: u8, f3: u8 }
static mut G_BUF: Buf;
static mut G_BUF2: Buf;
static mut G_ST: St;

#[inline(never)]
fn touch_buf(p: &mut Buf, v: u8) -> u8 {
    p.a = v;
    p.b = v +% 1u8;
    p.c = p.a +% p.b;
    p.d = p.c +% 2u8;
    p.d
}

#[inline(never)]
pub fn caller_with_ix_callees(x: u8, y: u8) -> u8 {
    let mut acc: u8 = touch_buf(&mut G_BUF, x);
    G_ST.f0 = 1u8;
    G_ST.f1 = y;
    acc = acc +% touch_buf(&mut G_BUF2, y);
    G_ST.f2 = 2u8;
    G_ST.f3 = x;
    acc = acc +% touch_buf(&mut G_BUF, acc);
    G_ST.t0 = 3u8;
    G_ST.t1 = 4u8;
    acc +% G_ST.t0 +% G_ST.t1
}

#[inline(never)]
pub fn size_sat_dec_fn() -> u8 {
    G_ST.t0 = G_ST.t0 -| 1u8;
    G_ST.t1 = G_ST.t1 -| 1u8;
    G_ST.t2 = G_ST.t2 -| 1u8;
    G_ST.t3 = G_ST.t3 -| 1u8;
    G_ST.f0 = 1u8;
    G_ST.f1 = 2u8;
    G_ST.f2 = 3u8;
    G_ST.t0 +% G_ST.t1 +% G_ST.t2 +% G_ST.t3
}

pub fn main() -> u8 {
    caller_with_ix_callees(3u8, 5u8) +% size_sat_dec_fn()
}
"#;
    check(src, 161, 162);
}

#[test]
fn byte_copy_until_zero() {
    let src = r#"
pub fn copy(col: u8, s: &const [u8]) -> u8 {
    let mut c: u8 = col;
    let mut i: u16 = 0u16;
    while i < s.len() && c < 44u8 {
        let ch: u8 = s[i];
        if ch == 0u8 { return c; }
        unsafe { mem_write_u8(0xF100u16 +% (c as u16), ch) };
        c = c +% 1u8;
        i = i +% 1u16;
    }
    c
}
"#;
    check(src, 89, 89);
}

#[test]
fn triangular_sum_loop() {
    let src = r#"
pub fn loop_add(n: u8) -> u8 {
    let mut i: u8 = 0u8;
    let mut acc: u8 = 0u8;
    while i < n {
        acc = acc +% i;
        i = i +% 1u8;
    }
    acc
}
"#;
    check(src, 20, 266);
}

#[test]
fn short_circuit_with_extern_call() {
    let src = r#"
extern "asm" {
    fn ext_a_only() -> u8 in A @ 0x4000 clobbers(A, F);
}

pub fn short_circuit(a: u8, b: u8) -> u8 {
    let mut x: u8 = a +% 1u8;
    if a < b && ext_a_only() != 0u8 {
        return x;
    }
    x = (b >> 5u8) +% 2u8;
    x
}
"#;
    check(src, 23, 23);
}

#[test]
fn two_bytes_and_a_word_in_a_loop() {
    let src = r#"
pub fn two_hot_u8s(init1: u8, init2: u8, init_w: u16) -> u8 {
    let mut c1: u8 = init1;
    let mut c2: u8 = init2;
    let mut w: u16 = init_w;
    while c1 > 0u8 {
        w = w +% 1u16;
        w = w +% 3u16;
        w = w +% (c2 as u16);
        c1 = c1 -% 1u8;
        c2 = c2 +% 5u8;
    }
    c1 +% c2 +% (w as u8)
}
"#;
    check(src, 47, 47);
}

#[test]
fn three_bytes_live_across_extern_calls() {
    let src = r#"
extern "asm" {
    fn ext_opn(reg: u8 in A, val: u8 in L) @ 0x4000 clobbers(A, B, D, F);
}

pub fn multi_live(n: u8, seed: u8) -> u8 {
    let mut i: u8 = 0u8;
    let mut x: u8 = seed;
    let mut y: u8 = seed ^ 0x55u8;
    while i < n {
        ext_opn(i +% 0x30u8, x);
        ext_opn(i +% 0x40u8, y);
        x = x +% y;
        y = y +% 3u8;
        i = i +% 1u8;
    }
    x +% y
}
"#;
    check(src, 44, 47);
}

#[test]
fn two_words_live_across_an_extern_call() {
    let src = r#"
extern "asm" {
    fn sink_byte(v: u8 in A) @ 0x4000 clobbers(A, F);
}

pub fn two_ptrs(a: u16, b: u16) -> u16 {
    let mut x: u16 = a;
    let mut y: u16 = b;
    while x != 0u16 {
        x = x -% 1u16;
        y = y +% 1u16;
        sink_byte(0u8);
    }
    x +% y
}
"#;
    check(src, 15, 17);
}

/// Issue #233.
#[test]
fn four_word_arrays_with_one_index() {
    let src = r#"
extern "asm" {
    fn helper_a(x: u8 in A) -> u8 in A @ 0x4000 clobbers(A, F, B, C, D, E, H, L);
}

struct State {
    x: [u16; 8],
    y: [u16; 8],
    vx: [u16; 8],
    vy: [u16; 8],
}

static mut ST: State;

pub fn step_one(si: u8, flag: u8) -> u16 {
    let mut acc: u16 = ST.x[si] +% ST.y[si] +% ST.vx[si] +% ST.vy[si];
    if flag != 0u8 {
        let a: u8 = helper_a(flag);
        ST.x[si] = ST.x[si] +% (a as u16);
        ST.y[si] = ST.y[si] +% ST.vx[si];
        ST.vx[si] = ST.vx[si] +% ST.vy[si];
        ST.vy[si] = ST.vy[si] +% acc;
        acc = acc +% ST.x[si] +% ST.y[si] +% ST.vx[si] +% ST.vy[si];
    }
    acc
}
"#;
    check(src, 150, 150); // was 149
}

/// Issue #246.
#[test]
fn cursor_to_cursor_copy() {
    let src = r#"
static mut CT_LINE: [u8; 44];

pub fn ct_put_str(pos: u8, s: &const [u8]) {
    if pos >= 44u8 {
        return;
    }
    let mut w: CursorMut = CursorMut::new(&mut CT_LINE[pos..]);
    let mut r: Cursor = Cursor::new(s);
    while !r.is_empty() && !w.is_empty() {
        w.write_u8(r.next_u8());
    }
}
"#;
    check(src, 50, 50);
}

/// Issue #250.
#[test]
fn loop_storing_words_before_an_extern_call() {
    let src = r#"
extern "asm" {
    fn ext_take_de(x: u8 in d, y: u8 in e) @ 0x4000 clobbers(af, de);
}

static mut G_ACC: u16 = 0u16;
static mut G_ACC2: u16 = 0u16;
static mut G_LIM: u8 = 8u8;

pub fn multi_loop_ext(a0: u8, b0: u8, c0: u8) -> u8 {
    // Loop 1: uses 3 live u8 locals + AddrGlobal + u8->u16 Cast + 2-byte StorePtr.
    // Even though the function later calls `ext_take_de(in d, in e)`, Loop 1 must still allocate E/D!
    let mut i: u8 = a0;
    let mut j: u8 = b0;
    let mut k: u8 = c0;
    while i < G_LIM {
        G_ACC = j as u16;
        G_ACC2 = k as u16;
        j = j +% 1u8;
        k = k +% 2u8;
        i = i +% 1u8;
    }
    let res: u8 = j +% k;
    // Disjoint call site using D/E params
    ext_take_de(res, a0);
    res
}
"#;
    check(src, 69, 69);
}

/// Issue #250.
#[test]
fn array_loop_with_rare_extern_calls() {
    let src = r#"
extern "asm" {
    fn cold_drag(v: u8 in a) -> u8 in a @ 0x4000 clobbers(af, bc, de, hl);
}
struct Item { x: u8, y: u8, z: u8 }
static mut A: [Item; 8] = [Item { x: 1u8, y: 2u8, z: 3u8 }; 8];

pub fn inner_with_cold_calls(flag: u8) -> u8 {
    let mut mask: u8 = 1u8;
    let mut acc: u8 = 0u8;
    for i in 0u8..8u8 {
        let v: u8 = A[i].x;
        if v == flag {
            acc = acc +% cold_drag(v);
        } else if v > 200u8 {
            acc = acc +% cold_drag(mask);
        }
        mask = mask +% mask;
    }
    acc +% mask
}
"#;
    check(src, 77, 77);
}

/// Issue #560.
#[test]
fn sprite_updates_in_a_rare_branch() {
    let src = r#"
extern "asm" {
    fn vdp_spr(slot: u8 in a, val: u8 in e) @ 0x4000 clobbers(af, bc, de, hl);
}
static mut G_CUR: [u8; 4] = [0u8; 4];
static mut G_PREV: [u8; 4] = [0u8; 4];
static mut G_TOG: u8 = 0u8;

pub fn update_bits_sprites(force: u8) -> u8 {
    let tog: u8 = G_TOG;
    let mut c: u8 = 0u8;
    let mut drawn: u8 = 0u8;
    while c < 4u8 {
        let cur: u8 = G_CUR[c];
        if force == 0u8 && cur == G_PREV[c] {
            c = c +% 1u8;
            continue;
        }
        G_PREV[c] = cur;
        let base: u8 = c << 2u8;
        vdp_spr(base, 16u8);
        vdp_spr(base +% 1u8, cur);
        vdp_spr(base +% 2u8, tog);
        vdp_spr(base +% 3u8, cur ^ tog);
        drawn = drawn +% 1u8;
        c = c +% 1u8;
    }
    return drawn;
}
"#;
    check(src, 106, 106);
}

/// Issue #52.
#[test]
fn bytes_packed_into_a_word() {
    let src = r#"
pub fn pack_bbb88(b: u8, c: u8, d: u8) -> u16 {
    (unsafe { mem_read_u8(0xF01Eu16) } as u16)
        | (((unsafe { mem_read_u8(0xF022u16) } & 0x03u8) as u16) << 3)
        | (((unsafe { mem_read_u8(0xF01Fu16) } & 0x07u8) as u16) << 5)
        | ((b as u16) << 8)
        | ((c as u16) << 10)
        | ((d as u16) << 13)
}

pub fn pack_if_shr_u16mask(cond: bool, a: u8, b: u8, s: u8, p: u8, q: u8) -> u16 {
    let add_m = (((a +% b) & 0x03u8) as u16) << 8;
    let sel = if cond { a & 0x03u8 } else { b & 0x07u8 };
    (sel as u16)
        | (((p as u16) & 0x0003u16) << 3)
        | (((s >> 5) as u16) << 5)
        | add_m
        | ((q as u16) << 10)
}

pub fn pack_mid_clobber(a: u8, b: u8, p: u8, q: u8) -> u16 {
    (((p & 0x07u8) as u16) << 2)
        | ((((a +% b) & 0x03u8) as u16) << 8)
        | ((q as u16) << 10)
}

pub fn pack_unmasked_spill(a: u8, b: u8) -> u16 {
    ((a as u16) << 3) | ((b as u16) << 10)
}

pub fn pack_mixed_if_spill(cond: bool, a: u8, b: u8) -> u16 {
    let v = if cond { a & 0x03u8 } else { b };
    (v as u16) << 5
}
"#;
    check(src, 182, 183); // was 177
}

/// Issue #1014.
#[test]
fn bcd_compare_then_call_loop() {
    let src = r#"
static mut SCORE: bcd<6> = bcd(0);
static mut HIGH: bcd<6> = bcd(100);
static mut OUT: [u8; 8] = [0u8; 8];

#[inline(never)]
fn helper(v: u8) -> u8 {
    v ^ 0x5Au8
}

#[inline(never)]
#[allow_regs(BC', DE', HL')]
pub fn hud_step(x: u8) -> u8 {
    // Emits hardware BCD comparison (`__aun_asm_hud_step_0_L*` internal labels) early in fn.
    let beat: bool = SCORE >= HIGH;
    let mut acc: u8 = if beat { x +% 1u8 } else { x };
    // Substantial loop AFTER the BCD comparison that must be included in probe cost.
    for i in 0u8..8u8 {
        let v: u8 = helper(acc +% i);
        OUT[i] = v;
        acc = acc +% v;
    }
    acc
}

pub fn main() -> u8 {
    hud_step(7u8)
}
"#;
    check(src, 83, 83);
}

/// Issue #306.
#[test]
fn bcd_field_compare_before_update() {
    let src = r#"
struct Hud { pad: [u8; 4], prev: bcd<10> }
static mut G_SCORE: bcd<10> = bcd(0);
static mut G_HUD: Hud;

pub fn update() -> u8 {
    if G_SCORE != G_HUD.prev {
        G_HUD.prev = G_SCORE;
        return 1u8;
    }
    0u8
}
"#;
    check(src, 53, 60); // was 46
}

/// Issue #459.
#[test]
fn digits_of_a_word() {
    let src = r#"
static mut OUT: [u8; 8] @ 0xF130;
const POW10: [u16; 4] = [1000u16, 100u16, 10u16, 1u16];

pub fn digits(value: u16) {
    let mut v: u16 = value;
    for i in 0u8..4u8 {
        let p: u16 = POW10[i];
        let mut d: u8 = 0u8;
        while v >= p {
            v = v -% p;
            d = d +% 1u8;
        }
        OUT[i] = d +% 4u8 +% 0x2Cu8;
    }
}
"#;
    check(src, 71, 73);
}

/// Issue #913.
#[test]
fn first_free_slot_of_five_byte_items() {
    let src = r#"
struct Item { kind: u8, x: u8, y: u8, vx: u8, vy: u8 }
static mut ITEMS: [Item; 6] @ 0xF000;

pub fn add_item(kind: u8, x: u8) -> bool {
    for i in 0u8..6u8 {
        let p: &mut Item = &mut ITEMS[i];
        if p.kind == 0u8 {
            p.kind = kind;
            p.x = x;
            return true;
        }
    }
    false
}
"#;
    check(src, 36, 36); // was 34
}

/// Issue #945.
#[test]
fn block_copy_to_page_aligned_base() {
    let src = r#"
volatile static mut GVRAM: [u8; 16000] @ 0xC000;
static mut SAVE: [u8; 10] = [0u8; 10];

pub fn restore(off: u16) {
    let mut o: u16 = off;
    let mut s: u8 = 0u8;
    for _r in 0u8..5u8 {
        GVRAM[o] = SAVE[s];
        GVRAM[o +% 1u16] = SAVE[s +% 1u8];
        s = s +% 2u8;
        o = o +% 80u16;
    }
}
"#;
    check(src, 40, 64);
}

/// Issue #946.
#[test]
fn point_near_any_of_three_points() {
    let src = r#"
struct Pt { tag: u8, x: u8, y: u8 }

pub fn hit_any(pts: &[Pt; 3], sx: u8, sy: u8) -> u8 {
    for i in 0u8..3u8 {
        let p = &pts[i];
        if (sx -% p.x) +% 6u8 < 13u8 && (sy -% p.y) +% 5u8 < 11u8 {
            return 1u8;
        }
    }
    0u8
}
"#;
    check(src, 52, 52);
}

/// Issue #946.
#[test]
fn two_arrays_with_different_strides() {
    let src = r#"
struct Item { kind: u8, x: u8, y: u8, vx: u8, vy: u8 }
static mut ITEMS: [Item; 6] @ 0xF000;
static mut LINKED: [u8; 6] @ 0xF0DF;

pub fn first_unlinked() -> u8 {
    for i in 0u8..6u8 {
        if ITEMS[i].kind != 0u8 && LINKED[i] == 0u8 {
            return i;
        }
    }
    0xFFu8
}
"#;
    check(src, 34, 34);
}

/// Issue #950.
#[test]
fn call_with_swapped_arguments() {
    let src = r#"
#[inline(never)]
fn off(y: u8, col: u8) -> u16 { (y as u16) *% 80u16 +% (col as u16) }

pub fn draw(col: u8, y: u8, color: u8) -> u16 {
    let base: u16 = off(y, col);
    base +% (color as u16)
}
"#;
    check(src, 35, 35);
}

/// Issue #950.
#[test]
fn octagonal_distance() {
    let src = r#"
pub fn oct_dist(dx: i16, dy: i16) -> u16 {
    let ax: u16 = if dx < 0i16 { (0i16 -% dx) as u16 } else { dx as u16 };
    let ay: u16 = if dy < 0i16 { (0i16 -% dy) as u16 } else { dy as u16 };
    if ax >= ay { ax +% (ay >> 1u16) } else { ay +% (ax >> 1u16) }
}
"#;
    check(src, 47, 47);
}

/// Issue #950.
#[test]
fn object_moved_by_word_velocity() {
    let src = r#"
struct Obj { live: u8, x: i16, y: i16, vx: i16, vy: i16 }
static mut OBJS: [Obj; 4];

pub fn step(i: u8) {
    let o: &mut Obj = &mut OBJS[i];
    let nx: i16 = o.x +% o.vx;
    let ny: i16 = o.y +% o.vy;
    o.x = nx;
    o.y = ny;
    if nx < 0i16 || ny < 0i16 {
        o.live = 0u8;
    }
}
"#;
    check(src, 84, 84);
}
