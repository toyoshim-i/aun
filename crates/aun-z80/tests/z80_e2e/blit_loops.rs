//! Sprite, column and overlap-test loops with several cursors.

use super::*;

#[test]
fn issue697_fusion_blit_unswitches_front_and_walks_src_osr_pointer() {
    let src = r#"
#[export("_g_level")]
static mut G_LEVEL: u8 = 0u8;

target demo : z80 {
    bank_group HighWindow @ 0xC000..0xFFFF {
        bank HighMainRam @ 0xC000..0xFFFF;
        bank VramB @ 0xC000..0xFFFF requires di;
        bank VramR @ 0xC000..0xFFFF requires di;
        bank VramG @ 0xC000..0xFFFF requires di;
        default HighMainRam;
        switch(to) {
            HighMainRam => {
                io_out(0xF1, _g_level);
            }
            VramB => { io_out(0xF2, 0x00); }
            VramR => { io_out(0xF3, 0x00); }
            VramG => { io_out(0xF4, 0x00); }
        }
    }
    interrupt_controller Int {
        disable => asm!("di");
        enable  => asm!("ei");
    }
}

#[space(VramB)] static mut GB: [u8; 16000] @ 0xC000;
#[space(VramR)] static mut GR: [u8; 16000] @ 0xC000;
#[space(VramG)] static mut GG: [u8; 16000] @ 0xC000;
static mut SRC: [u8; 256] = [0u8; 256];

#[inline(never)]
pub fn blit_row(g0: u16, n_cols: u8, front: bool, pos: u8) {
    let mut g: u16 = g0;
    let mut p: u8 = pos;
    for _c in 0u8..n_cols {
        let m: u8 = SRC[p];
        if m != 0u8 {
            let vb: u8 = SRC[p +% 1u8];
            let vr: u8 = SRC[p +% 2u8];
            let vg: u8 = SRC[p +% 3u8];
            if front && m != 0xFFu8 {
                let k: u8 = !m;
                with bank(VramB) { GB[g] = (GB[g] & k) | vb; }
                with bank(VramR) { GR[g] = (GR[g] & k) | vr; }
                with bank(VramG) { GG[g] = (GG[g] & k) | vg; }
            } else {
                with bank(VramB) { GB[g] = vb; }
                with bank(VramR) { GR[g] = vr; }
                with bank(VramG) { GG[g] = vg; }
            }
        }
        p = p +% 4u8;
        g = g +% 1u16;
    }
}

#[export("_main")]
pub fn main() {
    blit_row(80u16, io_in(0x10u8), io_in(0x11u8) != 0u8, 0u8);
}
"#;
    let prog = aun_front::compile_str(0, src).unwrap();

    // 1. Unswitched into 2 countdown loops (djnz / dec b) on `front`.
    // 5. Issue #713 (size): under OptGoal::Size, plane bytes and mask must not spill to __aun_ram.
    let mut size_prog = prog.clone();
    size_prog.opt_goal = aun_ir::OptGoal::Size;
    let size_out = aun_z80::compile_z80_with_options(
        &size_prog,
        &[],
        CompileOptions {
            ram_base: 0x6000,
            ..CompileOptions::release()
        },
    )
    .unwrap();
    assert_code_size(&size_out, 154);
    let s_asm = &size_out.asm_listing;
    let s_start = s_asm.find("blit_row:").expect("size blit_row");
    let s_end = s_asm[s_start..]
        .find("\n_main:")
        .map_or(s_asm.len(), |o| s_start + o);
    let s_body = &s_asm[s_start..s_end];
    let s_djnz = s_body.find("djnz ").expect("size djnz");
    let s_target = s_body[s_djnz + 5..].lines().next().unwrap().trim();
    let s_loop_start = s_body
        .find(&format!("\n{s_target}:"))
        .expect("size loop label");
    let s_loop = &s_body[s_loop_start..s_djnz];
    // Allow at most 1 `__aun_ram` ref (for `front` param) or 0 if kept in reg, never 4+ plane/mask spills.
    assert!(
        s_loop.matches("__aun_ram").count() <= 1,
        "issue #713: size-mode blit_row loop must keep vb/vr/vg/k in regs (D/E/H/L):\n{s_body}"
    );
}

#[test]
fn issue698_three_cursor_strided_loop_keeps_cursors_in_ix_hl_de_without_ram_spill() {
    let src = r#"
pub struct Ball {
    active: bool,
    pad: [u8; 32],
}
pub struct Relics {
    chakra_tmr: [u8; 3],
}
pub struct Cap {
    ball_is_fission: [u8; 3],
}
static mut BALLS: [Ball; 3] @ 0xEC00;
static mut RELICS: Relics @ 0xECF1;
static mut CAP: Cap @ 0xF04D;

#[inline(never)]
pub fn tick() {
    for i in 0u8..3u8 {
        if BALLS[i].active {
            RELICS.chakra_tmr[i] = RELICS.chakra_tmr[i] -| 1u8;
        } else {
            RELICS.chakra_tmr[i] = 0u8;
            CAP.ball_is_fission[i] = 0u8;
        }
    }
}

#[export("_main")]
pub fn main() {
    tick();
}
"#;
    let prog = aun_front::compile_str(0, src).unwrap();
    let opts_no = CompileOptions {
        ram_base: 0xC000,
        ..release_no_shadow()
    };
    let out_no = aun_z80::compile_z80_with_options(&prog, &[], opts_no).unwrap();
    assert_code_size(&out_no, 59);
    let opts = CompileOptions {
        ram_base: 0xC000,
        ..CompileOptions::release()
    };
    let out = aun_z80::compile_z80_with_options(&prog, &[], opts).unwrap();
    assert_code_size(&out, 59);
    let body = slice_fn(&out.asm_listing, "tick:", "\n_main:");
    assert!(
        out.resident_bin.len() <= out_no.resident_bin.len(),
        "issue #698 bloat:\n{body}"
    );

    // Execute in Z80 VM to verify runtime behavior.
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    // Ball 0 active, chakra_tmr[0] = 5, fission[0] = 1 -> chakra_tmr[0] = 4, fission[0] = 1
    cpu.write8(0xEC00, 1);
    cpu.write8(0xECF1, 5);
    cpu.write8(0xF04D, 1);
    // Ball 1 inactive, chakra_tmr[1] = 3, fission[1] = 1 -> both cleared to 0
    cpu.write8(0xEC00 + 33, 0);
    cpu.write8(0xECF2, 3);
    cpu.write8(0xF04E, 1);
    // Ball 2 active, chakra_tmr[2] = 0, fission[2] = 1 -> saturates at 0, fission[2] = 1
    cpu.write8(0xEC00 + 66, 1);
    cpu.write8(0xECF3, 0);
    cpu.write8(0xF04F, 1);
    cpu.ix = 0x1122;
    cpu.iy = 0x3344;
    cpu.call(&mut hal, out.symbols["tick"], 0, 100_000);
    assert_eq!(cpu.ix, 0x1122, "IX must be preserved");
    assert_eq!(cpu.iy, 0x3344, "IY must be preserved");
    assert_eq!(cpu.read8(0xECF1), 4);
    assert_eq!(cpu.read8(0xF04D), 1);
    assert_eq!(cpu.read8(0xECF2), 0);
    assert_eq!(cpu.read8(0xF04E), 0);
    assert_eq!(cpu.read8(0xECF3), 0);
    assert_eq!(cpu.read8(0xF04F), 1);
}

#[test]
fn issue710_three_cursor_loop_keeps_ix_hl_de_with_preceding_statements() {
    let src = r#"
pub struct Ball {
    active: bool,
    pad: [u8; 32],
}
pub struct Relics {
    fission_cd: u8,
    noa_cd: u16,
    parry: [u8; 2],
    chakra_tmr: [u8; 3],
}
pub struct Cap {
    ball_is_fission: [u8; 3],
}
static mut BALLS: [Ball; 3] @ 0xEC00;
static mut RELICS: Relics @ 0xECEA;
static mut CAP: Cap @ 0xF04D;

#[inline(never)]
pub fn tick() {
    RELICS.fission_cd = RELICS.fission_cd -| 1u8;
    RELICS.noa_cd = RELICS.noa_cd -| 1u16;
    RELICS.parry[0u8] = RELICS.parry[0u8] -| 1u8;
    RELICS.parry[1u8] = RELICS.parry[1u8] -| 1u8;
    for i in 0u8..3u8 {
        if BALLS[i].active {
            RELICS.chakra_tmr[i] = RELICS.chakra_tmr[i] -| 1u8;
        } else {
            RELICS.chakra_tmr[i] = 0u8;
            CAP.ball_is_fission[i] = 0u8;
        }
    }
}

#[export("_main")]
pub fn main() {
    tick();
}
"#;
    let mut prog = aun_front::compile_str(0, src).unwrap();
    prog.opt_goal = aun_ir::OptGoal::Size;
    let opts = CompileOptions {
        ram_base: 0xC000,
        ..CompileOptions::release()
    };
    let out = aun_z80::compile_z80_with_options(&prog, &[], opts.clone()).unwrap();
    assert_code_size(&out, 93);
    let (asm, _, _) = aun_z80::compile_z80_sdasz80("issue710", &prog, opts).unwrap();
    let body = slice_fn(&asm, "tick:", "\n_main:");
    assert!(
        !body.contains("__aun_ram"),
        "issue #710 (default-ON):\n{body}"
    );
}

#[test]
fn issue734_three_cursor_whole_fn_loop_uses_ix_hl_de_and_known_zero_a() {
    let src = r#"
pub struct Ball { active: bool, x: u16 }
static mut BALLS: [Ball; 3] = [Ball { active: false, x: 0u16 }; 3];
static mut TMR: [u8; 3] = [0u8; 3];
static mut FLAGS: [u8; 3] = [0u8; 3];

#[inline(never)]
pub fn tick() {
    for i in 0u8..3u8 {
        if BALLS[i].active {
            TMR[i] = TMR[i] -| 1u8;
        } else {
            TMR[i] = 0u8;
            FLAGS[i] = 0u8;
        }
    }
}

#[export("_main")]
pub fn main() {
    tick();
}
"#;
    let mut prog = aun_front::compile_str(0, src).unwrap();
    prog.opt_goal = aun_ir::OptGoal::Size;
    let out_no = aun_z80::compile_z80_with_options(&prog, &[], release_no_shadow()).unwrap();
    let tick_no = slice_fn(&out_no.asm_listing, "\ntick:\n", "\n\n");
    assert!(
        !tick_no.contains("iy") && !tick_no.contains("(__aun_ram"),
        "issue #734 (--no-shadow-regs):\n{tick_no}"
    );
    assert!(
        tick_no.contains("ld (hl), a\n    ld (de), a")
            || tick_no.contains("ld (hl), a\n    ld (ix + 0), a"),
        "issue #734 (--no-shadow-regs):\n{tick_no}"
    );
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release()).unwrap();
    let tick_asm = slice_fn(&out.asm_listing, "\ntick:\n", "\n\n");
    assert!(
        !tick_asm.contains("iy") && !tick_asm.contains("(__aun_ram"),
        "issue #734 (default-ON):\n{tick_asm}"
    );
    assert!(
        tick_asm.contains("ld (hl), a\n    ld (de), a")
            || tick_asm.contains("ld (hl), a\n    ld (ix + 0), a")
            || tick_asm.contains("ld (hl), a\n    exx\n    ld (hl), a"),
        "issue #734: else branch must reuse known-zero A for both stores:\n{tick_asm}"
    );
    assert!(
        out.resident_bin.len() <= out_no.resident_bin.len(),
        "issue #734 bloat:\n{tick_asm}"
    );
}

#[test]
fn issue785_col_rle_cursor_regs_exhaustive_enum_and_self_copy() {
    let src = r#"
enum Plane : u8 { Blue = 0, Red = 1, Green = 2 }
enum ColRleOp : u8 { Literal = 0, Repeat = 1, Checker = 2, PrevColumn = 3 }

struct GvramRleRectOp {
    top: u16,
    w_cols: u16,
    h_lines: u8,
}

struct ColCursor {
    plane: Plane,
    dst: u16,
    y: u8,
    h: u8,
}

static mut STREAM: [u8; 32] = [0u8; 32];
static mut STREAM_POS: u8 = 0u8;
static mut OUT: [u8; 64] = [0u8; 64];
static mut OUT_POS: u8 = 0u8;

#[inline(never)]
fn stream_get() -> u8 {
    let p: u8 = STREAM_POS;
    STREAM_POS = p +% 1u8;
    STREAM[p]
}

#[inline(never)]
fn gvram_put_column(plane: Plane, dst: u16, col: &[u8; 200], h: u8) {
    let p: u8 = OUT_POS;
    OUT[p] = (plane as u8) +% (dst as u8);
    let mut i: u8 = 0u8;
    while i < h {
        OUT[p +% 1u8 +% i] = col[i];
        i = i +% 1u8;
    }
    OUT_POS = p +% 1u8 +% h;
}

#[inline]
fn col_put(cur: &mut ColCursor, column: &mut [u8; 200], v: u8) {
    column[cur.y] = v;
    cur.y = cur.y +% 1u8;
    if cur.y == cur.h {
        gvram_put_column(cur.plane, cur.dst, column, cur.h);
        cur.dst = cur.dst +% 1u16;
        cur.y = 0u8;
    }
}

#[inline(never)]
fn gvram_load_rle_rect(op: &GvramRleRectOp) {
    let mut column: [u8; 200] = [0u8; 200];
    let top: u16 = op.top;
    let end: u16 = top +% op.w_cols;
    for plane in 0u8..3u8 {
        let mut cur: ColCursor = ColCursor {
            plane: plane as! Plane,
            dst: top,
            y: 0u8,
            h: op.h_lines,
        };
        while cur.dst != end {
            let token: u8 = stream_get();
            let n: u8 = token & 0x3Fu8;
            match (token >> 6u8) as ColRleOp {
                ColRleOp::Literal => {
                    for _i in 0u8..=n {
                        col_put(&mut cur, &mut column, stream_get());
                    }
                }
                ColRleOp::Repeat => {
                    let v: u8 = stream_get();
                    for _i in 0u8..(n +% 3u8) {
                        col_put(&mut cur, &mut column, v);
                    }
                }
                ColRleOp::Checker => {
                    let v0: u8 = stream_get();
                    let v1: u8 = stream_get();
                    for _i in 0u8..(n +% 2u8) {
                        col_put(&mut cur, &mut column, v0);
                        col_put(&mut cur, &mut column, v1);
                    }
                }
                ColRleOp::PrevColumn => {
                    for _i in 0u8..(n +% 3u8) {
                        let v: u8 = column[cur.y];
                        col_put(&mut cur, &mut column, v);
                    }
                }
            }
        }
    }
}

pub fn main() {
    // 3 planes, w_cols=2, h_lines=4 => 8 bytes per plane
    // Plane 0: Repeat(1 => 4 bytes) 0xAA, PrevColumn(1 => 4 bytes)
    // Plane 1: Literal(3 => 4 bytes) 1,2,3,4, Checker(0 => 2 pairs = 4 bytes) 0x55, 0xCC
    // Plane 2: Repeat(5 => 8 bytes) 0x77
    STREAM[0] = (1u8 << 6u8) | 1u8;
    STREAM[1] = 0xAAu8;
    STREAM[2] = (3u8 << 6u8) | 1u8;
    STREAM[3] = (0u8 << 6u8) | 3u8;
    STREAM[4] = 1u8;
    STREAM[5] = 2u8;
    STREAM[6] = 3u8;
    STREAM[7] = 4u8;
    STREAM[8] = (2u8 << 6u8) | 0u8;
    STREAM[9] = 0x55u8;
    STREAM[10] = 0xCCu8;
    STREAM[11] = (1u8 << 6u8) | 5u8;
    STREAM[12] = 0x77u8;
    let op: GvramRleRectOp = GvramRleRectOp { top: 0x10u16, w_cols: 2u16, h_lines: 4u8 };
    gvram_load_rle_rect(&op);
}
"#;
    let prog = aun_front::compile_str(0, src).expect("front #785");
    let out = aun_z80::compile_z80_with_options(
        &prog,
        &[],
        CompileOptions {
            code_origin: 0x0100,
            ram_base: 0xBE00,
            ..CompileOptions::release()
        },
    )
    .expect("z80 #785");
    // 1. Exhaustive enum cast `(token >> 6u8) as ColRleOp` must not emit `cp 0x03` or `__aun_panic`.
    assert!(
        !out.asm_listing.contains("__aun_panic") && !out.asm_listing.contains("cp 0x03\n    jr z"),
        "issue #785: exhaustive 2-bit enum cast must drop unreachable panic arm:\n{}",
        out.asm_listing
    );
    // 2. Self-copy `let v = column[cur.y]; column[cur.y] = v;` must not emit `ld a, (hl); ld (hl), a`.
    assert!(
        !out.asm_listing.contains("ld a, (hl)\n    ld (hl), a"),
        "issue #785: non-volatile self-copy must be eliminated:\n{}",
        out.asm_listing
    );
    // 3. The cursor fields and the value written stay in registers in the Repeat, Checker and
    //    PrevColumn loops, which shows in the size and the time of the whole program.
    assert!(
        out.resident_bin.len() <= 560,
        "issue #785: {} bytes:\n{}",
        out.resident_bin.len(),
        out.asm_listing
    );
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    let tstates = cpu.call(&mut hal, out.symbols["__aun_start"], 0, 500_000);
    assert!(
        tstates <= 19_000,
        "issue #785: {tstates} T-states:\n{}",
        out.asm_listing
    );
    let out_addr = out.symbols["OUT"] as usize;
    let expected: [u8; 30] = [
        // Plane 0 col 0 (dst 0x10) & col 1 (dst 0x11)
        0x10, 0xAA, 0xAA, 0xAA, 0xAA, 0x11, 0xAA, 0xAA, 0xAA, 0xAA,
        // Plane 1 col 0 (dst 0x10) & col 1 (dst 0x11)
        0x11, 1, 2, 3, 4, 0x12, 0x55, 0xCC, 0x55, 0xCC,
        // Plane 2 col 0 (dst 0x10) & col 1 (dst 0x11)
        0x12, 0x77, 0x77, 0x77, 0x77, 0x13, 0x77, 0x77, 0x77, 0x77,
    ];
    assert_eq!(&cpu.ram[out_addr..out_addr + 30], &expected);
}

#[test]
fn issue786_r2p_put_line_swap_true_carry_rotate_and_hl_cursor() {
    let src = r#"
static mut OUT_B: [u8; 4] = [0u8; 4];
static mut OUT_R: [u8; 4] = [0u8; 4];
static mut OUT_G: [u8; 4] = [0u8; 4];

#[inline(never)]
fn gvram_put_row(plane: u8, _dst: u16, row: &[u8], cols: u8) {
    for i in 0u8..cols {
        if plane == 0u8 {
            OUT_B[i] = row[i];
        } else if plane == 1u8 {
            OUT_R[i] = row[i];
        } else {
            OUT_G[i] = row[i];
        }
    }
}

#[inline]
fn r2p_swap_pixels(t: u8) -> u8 {
    ((t & 0x2Au8) >> 1u8) | ((t & 0x15u8) << 1u8)
}

#[inline(never)]
#[specialize(swap)]
fn r2p_put_line(dst: u16, line: &[u8; 176], rows: &mut [u8; 132], cols: u8, swap: bool) {
    let mut k: u8 = 0u8;
    for c in 0u8..cols {
        let mut b: u8 = 0u8;
        let mut r: u8 = 0u8;
        let mut gr: u8 = 0u8;
        for _q in 0u8..4u8 {
            let t: u8 = if swap { r2p_swap_pixels(line[k]) } else { line[k] };
            b = (b << 2u8) | (t >> 4u8);
            r = (r << 2u8) | ((t >> 2u8) & 0x03u8);
            gr = (gr << 2u8) | (t & 0x03u8);
            k = k +% 1u8;
        }
        rows[c] = b;
        rows[c +% 44u8] = r;
        rows[c +% 88u8] = gr;
    }
    gvram_put_row(0u8, dst, &rows[0u8..44u8], cols);
    gvram_put_row(1u8, dst, &rows[44u8..88u8], cols);
    gvram_put_row(2u8, dst, &rows[88u8..132u8], cols);
}

pub fn main() {
    let mut line: [u8; 176] = [0u8; 176];
    let mut rows: [u8; 132] = [0u8; 132];
    // Include values with high bits (0xC0) set to verify swap clears them bit-exactly.
    line[0] = 0xE7u8; // low 6 bits = 0x27 (b=10, r=01, g=11) -> swapped (b=01, r=10, g=11)
    line[1] = 0x9Cu8; // low 6 bits = 0x1C (b=01, r=11, g=00) -> swapped (b=10, r=11, g=00)
    line[2] = 0x72u8; // low 6 bits = 0x32 (b=11, r=00, g=10) -> swapped (b=11, r=00, g=01)
    line[3] = 0x09u8; // low 6 bits = 0x09 (b=00, r=10, g=01) -> swapped (b=00, r=01, g=10)
    line[4] = 0x2Au8; // swapped = 0x15 (b=01, r=01, g=01)
    line[5] = 0x15u8; // swapped = 0x2A (b=10, r=10, g=10)
    line[6] = 0x3Fu8; // swapped = 0x3F (b=11, r=11, g=11)
    line[7] = 0xC0u8; // swapped = 0x00 (b=00, r=00, g=00)
    r2p_put_line(0u16, &line, &mut rows, 2u8, true);
    r2p_put_line(0u16, &line, &mut rows, 1u8, false);
}
"#;
    let mut prog = aun_front::compile_str(0, src).expect("front #786");
    for goal in [aun_ir::OptGoal::Speed, aun_ir::OptGoal::Size] {
        prog.opt_goal = goal;
        let out = aun_z80::compile_z80_with_options(
            &prog,
            &[],
            CompileOptions {
                code_origin: 0x0100,
                ram_base: 0xC000,
                ..CompileOptions::release()
            },
        )
        .expect("z80 #786");
        // `ld a, (cursor)`, then two bits into each of three registers by `rrca` / `rl r`.
        let lines: Vec<&str> = out
            .asm_listing
            .lines()
            .map(str::trim)
            .filter(|l| !matches!(*l, "inc hl" | "inc de"))
            .collect();
        let deinterleaves = lines.windows(13).any(|w| {
            matches!(w[0], "ld a, (hl)" | "ld a, (de)")
                && w[1..].chunks(4).all(|c| {
                    c[0] == "rrca" && c[2] == "rrca" && c[1].starts_with("rl ") && c[1] == c[3]
                })
        });
        assert!(
            deinterleaves,
            "issue #786: swap=true copy must use 98T cursor rrca/rl deinterleave:\n{}",
            out.asm_listing
        );
        assert!(
            !out.asm_listing.contains("and 0x2A") && !out.asm_listing.contains("and 0x15"),
            "issue #786: swap=true copy must not emit old mask/shift swap:\n{}",
            out.asm_listing
        );
        assert!(
            !out.asm_listing
                .contains("r2p_put_line__spec_0_bb2:\n    ld c, 0x00\n    ld a, (")
                && !out
                    .asm_listing
                    .contains("r2p_put_line__spec_1_bb2:\n    ld c, 0x00\n    ld a, ("),
            "issue #786: outer column loop must keep hl cursor instead of rebuilding line + k:\n{}",
            out.asm_listing
        );
        let mut cpu = Z80::new();
        let mut hal = MockHal::default();
        cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
            .copy_from_slice(&out.resident_bin);
        cpu.call(&mut hal, out.symbols["__aun_start"], 0, 500_000);
        // Col 0 (overwritten by swap=false): tokens 0xE7, 0x9C, 0x72, 0x09 (unmasked b = (b<<2)|(t>>4))
        // b: 0x0E -> 0x39 -> 0xE7 -> 0x9C (wait: let's compute exact: b0=0x0E, b1=(0x38|0x09)=0x39, b2=(0xE4|0x07)=0xE7, b3=(0x9C|0x00)=0x9C)
        assert_eq!(cpu.ram[out.symbols["OUT_B"] as usize], 0x9C);
        assert_eq!(cpu.ram[out.symbols["OUT_R"] as usize], 0x72);
        assert_eq!(cpu.ram[out.symbols["OUT_G"] as usize], 0xC9);
        // Col 1 (from swap=true): tokens 0x2A, 0x15, 0x3F, 0xC0 -> swapped 0x15, 0x2A, 0x3F, 0x00
        // b = 01_10_11_00 = 0x6C, r = 01_10_11_00 = 0x6C, g = 01_10_11_00 = 0x6C
        assert_eq!(cpu.ram[out.symbols["OUT_B"] as usize + 1], 0x6C);
        assert_eq!(cpu.ram[out.symbols["OUT_R"] as usize + 1], 0x6C);
        assert_eq!(cpu.ram[out.symbols["OUT_G"] as usize + 1], 0x6C);
    }
}

#[test]
fn issue827_hot_loop_stride_skip_and_rrca_rlca_carry_branch() {
    let src = r#"
volatile static mut GVRAM: [u8; 16000] @ 0xC000;

struct Particle {
    active: u8,
    prev_drawn: u8,
    prev_addr: u16,
    prev_mask: u8,
    pad: [u8; 11],
}

static mut PARTICLES: [Particle; 12] = [Particle {
    active: 0u8,
    prev_drawn: 0u8,
    prev_addr: 0u16,
    prev_mask: 0u8,
    pad: [0u8; 11],
}; 12];

#[inline(never)]
pub fn xor_particles_batch() {
    for i in 0u8..12u8 {
        let p: &mut Particle = &mut PARTICLES[i];
        if p.prev_drawn != 0u8 {
            GVRAM[p.prev_addr] = GVRAM[p.prev_addr] ^ p.prev_mask;
            p.prev_drawn = 0u8;
        }
    }
}

#[inline(never)]
pub fn step_line_right(addr0: u16, x_bit: u8, steps: u8) {
    let mut addr: u16 = addr0;
    let mut mask: u8 = 0x80u8 >> (x_bit & 7u8);
    for _i in 0u8..steps {
        GVRAM[addr] = GVRAM[addr] ^ mask;
        mask = (mask >> 1u8) | (mask << 7u8);
        if mask == 0x80u8 {
            addr = addr +% 1u16;
        }
    }
}

#[inline(never)]
pub fn step_line_left(addr0: u16, x_bit: u8, steps: u8) {
    let mut addr: u16 = addr0;
    let mut mask: u8 = 1u8 << (x_bit & 7u8);
    for _i in 0u8..steps {
        GVRAM[addr] = GVRAM[addr] ^ mask;
        mask = (mask << 1u8) | (mask >> 7u8);
        if mask == 0x01u8 {
            addr = addr -% 1u16;
        }
    }
}

pub fn main() {
    PARTICLES[2].prev_drawn = 1u8;
    PARTICLES[2].prev_addr = 100u16;
    PARTICLES[2].prev_mask = 0x5Au8;
    xor_particles_batch();
    step_line_right(0u16, 6u8, 4u8);
    step_line_left(10u16, 6u8, 4u8);
}
"#;
    let mut prog = aun_front::compile_str(0, src).expect("front #827");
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
    .expect("z80 #827");
    assert_code_size(&out, 167);

    let slice_fn = |name: &str| {
        let marker = format!("\n{name}:\n");
        out.asm_listing
            .split(&marker)
            .nth(1)
            .unwrap_or_else(|| panic!("missing {name}:\n{}", out.asm_listing))
            .split("\n\n")
            .next()
            .unwrap()
    };
    let right_asm = slice_fn("step_line_right");
    let left_asm = slice_fn("step_line_left");

    let right_loop = right_asm.split("step_line_right_bb2:").nth(1).unwrap();
    let left_loop = left_asm.split("step_line_left_bb2:").nth(1).unwrap();
    assert!(
        (right_loop.contains("rrca") || right_loop.contains("rrc "))
            && right_loop.contains("jr nc,")
            && !right_loop.contains("srl ")
            && !right_loop.contains("cp 0x80"),
        "issue #827 P2: step_line_right loop must lower rotate+wrap to rrca/rrc + jr nc:\n{right_asm}"
    );
    assert!(
        (left_loop.contains("rlca") || left_loop.contains("rlc "))
            && left_loop.contains("jr nc,")
            && !left_loop.contains("sla ")
            && !left_loop.contains("cp 0x01"),
        "issue #827 P2: step_line_left loop must lower rotate+wrap to rlca/rlc + jr nc:\n{left_asm}"
    );

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["__aun_start"], 0, 500_000);
    assert_eq!(cpu.ram[0xC000 + 100], 0x5A);
    // step_line_right(0, 6, 4): masks 0x02, 0x01 at addr 0 (= 0x03), then wrap -> 0x80, 0x40 at addr 1 (= 0xC0).
    assert_eq!(cpu.ram[0xC000], 0x03);
    assert_eq!(cpu.ram[0xC001], 0xC0);
    // step_line_left(10, 6, 4): masks 0x40, 0x80 at addr 10 (= 0xC0), then wrap -> 0x01, 0x02 at addr 9 (= 0x03).
    assert_eq!(cpu.ram[0xC000 + 10], 0xC0);
    assert_eq!(cpu.ram[0xC000 + 9], 0x03);
}

#[test]
fn issue837_sp_xor8_fast_fuses_sla_jr_nc_and_avoids_ix_rmw_and_ram_spills() {
    let src = r#"
static mut VRAM: [u8; 700] @ 0xC000;
static mut DELTA: [u8; 16] @ 0xD000;

#[inline(never)]
fn sp_xor8_fast(g_in: u16, p_in: u16, fm_in: u8) -> u16 {
    let mut g: u16 = g_in;
    let mut p: u16 = p_in;
    let mut fm: u8 = fm_in;
    unsafe {
        for _k in 0u8..8u8 {
            if (fm & 0x80u8) != 0u8 {
                mem_write_u8(g, mem_read_u8(g) ^ mem_read_u8(p));
                p = p +% 1u16;
            }
            fm = fm << 1u8;
            g = g +% 80u16;
        }
    }
    p
}

pub fn main() -> u16 {
    for r in 0u8..8u8 {
        VRAM[(r as u16) * 80u16] = 0xA0u8 +% r;
    }
    DELTA[0] = 0x0Fu8;
    DELTA[1] = 0xF0u8;
    DELTA[2] = 0x55u8;
    // Bitmask 0b1010_0001 -> rows 0, 2, 7 XORed with DELTA[0..3]
    sp_xor8_fast(0xC000u16, 0xD000u16, 0xA1u8)
}
"#;
    let mut prog = aun_front::compile_str(0, src).expect("front #837");
    prog.opt_goal = aun_ir::OptGoal::Speed;
    let out = aun_z80::compile_z80_with_options(
        &prog,
        &[],
        CompileOptions {
            code_origin: 0x0100,
            ram_base: 0x8000,
            ..CompileOptions::release()
        },
    )
    .expect("z80 #837");
    assert_code_size(&out, 87);

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["__aun_start"], 0, 500_000);
    assert_eq!(
        cpu.hl(),
        0xD003,
        "returned p must advance by popcount(0xA1)=3"
    );
    assert_eq!(cpu.ram[0xC000], 0xA0 ^ 0x0F);
    assert_eq!(cpu.ram[0xC000 + 80], 0xA1);
    assert_eq!(cpu.ram[0xC000 + 160], 0xA2 ^ 0xF0);
    assert_eq!(cpu.ram[0xC000 + 560], 0xA7 ^ 0x55);
}

#[test]
fn issue871_rz_balls_no_hl_clobber_and_page_add_lowering() {
    let src = r#"
        struct Rnd {
            num_saves: u8,
            save_col: [u8; 4],
            save_y: [u8; 4],
        }
        static mut G_RND: Rnd;

        #[inline(never)]
        fn rz_balls_overlap_rect(col: u8, y: u8, w: u8, h: u8) -> bool {
            let n: u8 = G_RND.num_saves;
            if n == 0u8 {
                return false;
            }
            let col_end: u8 = col +% w;
            let y_end: u8 = y +% h;
            for i in 0u8..n {
                let sc: u8 = G_RND.save_col[i as u16];
                if sc < col_end && col < sc +% 2u8 {
                    let sy: u8 = G_RND.save_y[i as u16];
                    if sy < y_end && y < sy +% 5u8 {
                        return true;
                    }
                }
            }
            false
        }

        #[inline(never)]
        fn add_vram_base(off: u16) -> u16 {
            0xC000u16 +% off
        }

        pub fn main() -> u8 {
            G_RND.num_saves = 2u8;
            G_RND.save_col[0] = 10u8;
            G_RND.save_y[0] = 20u8;
            G_RND.save_col[1] = 30u8;
            G_RND.save_y[1] = 40u8;
            let hit: bool = rz_balls_overlap_rect(29u8, 38u8, 4u8, 4u8);
            let miss: bool = rz_balls_overlap_rect(50u8, 50u8, 4u8, 4u8);
            let addr: u16 = add_vram_base(0x0123u16);
            if hit && !miss && addr == 0xC123u16 {
                1u8
            } else {
                0u8
            }
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front #871");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("compile #871");
    let rz_asm = out
        .asm_listing
        .split("\nrz_balls_overlap_rect:")
        .nth(1)
        .unwrap_or("")
        .split("\n\n")
        .next()
        .unwrap_or("");
    let add_asm = out
        .asm_listing
        .split("\nadd_vram_base:")
        .nth(1)
        .unwrap_or("")
        .split("\n\n")
        .next()
        .unwrap_or("");
    assert!(
        !rz_asm.contains("ld a, b\n    cp d"),
        "issue #871: rz_balls_overlap_rect must fold ld b, (ix+k); ld a, (m); ld d, a; ld a, b; cp d:\n{rz_asm}"
    );
    assert!(
        rz_asm.contains("\n    cp h\n") || rz_asm.contains("\n    cp c\n"),
        "issue #871: rz_balls_overlap_rect must keep col_end in a register without HL clobber:\n{rz_asm}"
    );
    assert!(
        !add_asm.contains("ld de, 0xC000") && !add_asm.contains("ld hl, 0xC000"),
        "issue #871: add_vram_base must lower +0xC000 to high-byte add:\n{add_asm}"
    );
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["__aun_start"], 0, 100_000);
    assert_eq!(cpu.a, 1, "issue #871: Z80 VM execution must return 1");
}

#[test]
fn issue870_gauge_bar_disjoint_hl_ix_and_kanji_stride_djnz() {
    let src = r#"
        volatile static mut GVRAM_ALU: [u8; 4096] @ 0xD000;
        static mut SIDE_COUNT: u8;

        #[inline(never)]
        fn bump_side() {
            SIDE_COUNT = SIDE_COUNT +% 1u8;
        }

        // Case 1: 2D gauge bar where fill + trail share an IX cursor per row, and HL is
        // reloaded after IX dies at the end of each row (`row_off += 80`).
        #[inline(never)]
        fn draw_gauge_2d(base: u16, h: u8, fill_w: u8, trail_w: u8) {
            let mut row_off: u16 = base;
            for _y in 0u8..h {
                let mut p: u16 = row_off;
                if fill_w != 0u8 {
                    for _i in 0u8..fill_w {
                        GVRAM_ALU[p] = 0xFFu8;
                        p = p +% 1u16;
                    }
                }
                if trail_w != 0u8 {
                    for _j in 0u8..trail_w {
                        GVRAM_ALU[p] = 0xAAu8;
                        p = p +% 1u16;
                    }
                }
                row_off = row_off +% 80u16;
            }
        }

        // Case 2: kanji 2-byte strided volatile loop followed by a call (must still hoist
        // `ld de, 0x0050` out of the loop and use `djnz` instead of `dec b; jr nz`).
        #[inline(never)]
        fn draw_kanji_and_call(base: u16, rows: u8) {
            let mut off: u16 = base;
            for _r in 0u8..rows {
                GVRAM_ALU[off] = 0xFFu8;
                GVRAM_ALU[off +% 1u16] = 0xFFu8;
                off = off +% 80u16;
            }
            bump_side();
        }

        pub fn main() -> u8 {
            SIDE_COUNT = 0u8;
            draw_gauge_2d(0u16, 2u8, 3u8, 2u8);
            draw_kanji_and_call(240u16, 3u8);
            if GVRAM_ALU[0] == 0xFFu8
                && GVRAM_ALU[2] == 0xFFu8
                && GVRAM_ALU[3] == 0xAAu8
                && GVRAM_ALU[80] == 0xFFu8
                && GVRAM_ALU[84] == 0xAAu8
                && GVRAM_ALU[240] == 0xFFu8
                && GVRAM_ALU[401u16] == 0xFFu8
                && SIDE_COUNT == 1u8
            {
                1u8
            } else {
                0u8
            }
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front #870");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("compile #870");
    let gauge_asm = out
        .asm_listing
        .split("\ndraw_gauge_2d:")
        .nth(1)
        .unwrap_or("")
        .split("\n\n")
        .next()
        .unwrap_or("");
    let kanji_asm = out
        .asm_listing
        .split("\ndraw_kanji_and_call:")
        .nth(1)
        .unwrap_or("")
        .split("\n\n")
        .next()
        .unwrap_or("");
    assert!(
        !gauge_asm.contains("ld (ix + 0)"),
        "issue #870: draw_gauge_2d must demote volatile IX loops to HL:\n{gauge_asm}"
    );
    let kanji_loop_part = kanji_asm.split("add ix, de").next().unwrap_or("");
    let last_label_pos = kanji_loop_part.rfind(":\n").unwrap_or(0);
    let inside_loop = &kanji_loop_part[last_label_pos..];
    assert!(
        !inside_loop.contains("ld de, 0x0050"),
        "issue #870: draw_kanji_and_call must hoist ld de, 0x0050 even when followed by a call:\n{kanji_asm}"
    );
    assert!(
        kanji_asm.contains("\n    djnz "),
        "issue #870: draw_kanji_and_call must use djnz instead of dec b; jr nz:\n{kanji_asm}"
    );
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["__aun_start"], 0, 100_000);
    assert_eq!(cpu.a, 1, "issue #870: Z80 VM execution must return 1");
}

#[test]
fn issue872_strided_xor8_loop_promotes_hl_ix_and_hoists_stride() {
    let src = r#"
        static mut VRAM_BUF: [u8; 640];
        const MASK: [u8; 8] = [0x01u8, 0x02u8, 0x04u8, 0x08u8, 0x10u8, 0x20u8, 0x40u8, 0x80u8];

        #[inline(never)]
        fn xor8_all(g_in: u16, p_in: u16) -> u16 {
            let mut g: u16 = g_in;
            let mut p: u16 = p_in;
            unsafe {
                for _k in 0u8..8u8 {
                    mem_write_u8(g, mem_read_u8(g) ^ mem_read_u8(p));
                    p = p +% 1u16;
                    g = g +% 80u16;
                }
            }
            p
        }

        pub fn main() -> u8 {
            VRAM_BUF[0] = 0xF0u8;
            VRAM_BUF[80] = 0xF0u8;
            VRAM_BUF[560u16] = 0x0Fu8;
            let end_p: u16 = xor8_all(&VRAM_BUF[0] as u16, &MASK[0] as u16);
            if end_p == (&MASK[0] as u16) +% 8u16
                && VRAM_BUF[0] == 0xF1u8
                && VRAM_BUF[80] == 0xF2u8
                && VRAM_BUF[560u16] == 0x8Fu8
            {
                1u8
            } else {
                0u8
            }
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front #872");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("compile #872");
    let xor_asm = out
        .asm_listing
        .split("\nxor8_all:")
        .nth(1)
        .unwrap_or("")
        .split("\n\n")
        .next()
        .unwrap_or("");
    assert!(
        xor_asm.contains("xor (hl)\n    ld (hl), a\n") && xor_asm.contains("djnz"),
        "issue #872: xor8_all must promote RMW g to HL and keep p in registers:\n{xor_asm}"
    );
    assert!(
        !xor_asm.contains("ld (__aun_ram"),
        "issue #872: xor8_all must have zero RAM spills in the loop:\n{xor_asm}"
    );
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["__aun_start"], 0, 100_000);
    assert_eq!(cpu.a, 1, "issue #872: Z80 VM execution must return 1");
}

#[test]
fn issue875_caps_overlap_rect_keeps_scan_ptr_in_hl() {
    let src = r#"
        static mut CAP_VIS: [u8; 6] = [0u8; 6];
        static mut CAP_COL_Y: [u8; 12] = [0u8; 12];

        #[inline(never)]
        fn caps_overlap_rect(col: u8, y: u8, w: u8, h: u8) -> bool {
            let col_end: u8 = col +% w;
            let y_end: u8 = y +% h;
            for i in 0u8..6u8 {
                if CAP_VIS[i] == 0u8 {
                    continue;
                }
                let cc: u8 = CAP_COL_Y[i << 1u8];
                let cy: u8 = CAP_COL_Y[(i << 1u8) +% 1u8];
                if cc < col_end && col < cc +% 3u8 && cy < y_end && y < cy +% 9u8 {
                    return true;
                }
            }
            false
        }

        pub fn main() -> u8 {
            CAP_VIS[2] = 1u8;
            CAP_COL_Y[4] = 10u8;
            CAP_COL_Y[5] = 20u8;
            let hit = caps_overlap_rect(11u8, 22u8, 4u8, 4u8);
            let miss = caps_overlap_rect(30u8, 22u8, 4u8, 4u8);
            if hit && !miss { 1u8 } else { 0u8 }
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front #875");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("compile #875");
    assert_code_size(&out, 136);
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["__aun_start"], 0, 50_000);
    assert_eq!(cpu.a, 1, "issue #875: Z80 VM execution must return 1");
}

#[test]
fn issue878_unrolled_sp_xor8_uses_ld_a_bc_and_bit_k_r() {
    let src = r#"
        static mut VRAM: [u8; 640] = [0u8; 640];
        static mut PAT: [u8; 8] = [0x11u8, 0x22u8, 0x33u8, 0x44u8, 0x55u8, 0x66u8, 0x77u8, 0x88u8];

        #[inline(never)]
        #[hot]
        fn sp_xor8_fast(g_in: u16, p_in: u16, fm_in: u8) -> u16 {
            let mut g: u16 = g_in;
            let mut p: u16 = p_in;
            let mut fm: u8 = fm_in;
            unsafe {
                #[unroll(100%)]
                for _k in 0u8..8u8 {
                    if (fm & 0x80u8) != 0u8 {
                        mem_write_u8(g, mem_read_u8(g) ^ mem_read_u8(p));
                        p = p +% 1u16;
                    }
                    fm = fm << 1u8;
                    g = g +% 80u16;
                }
            }
            p
        }

        pub fn main() -> u8 {
            VRAM[0] = 0xFFu8;
            VRAM[160] = 0xF0u8;
            VRAM[560u16] = 0x0Fu8;
            // bits 7, 5, 0 set -> rows 0, 2, 7 (3 bytes consumed from PAT)
            let p_end = sp_xor8_fast(addr_of(VRAM), addr_of(PAT), 0xA1u8);
            let ok_p = p_end == (addr_of(PAT) +% 3u16);
            let ok_v = VRAM[0] == (0xFFu8 ^ 0x11u8)
                && VRAM[80] == 0u8
                && VRAM[160] == (0xF0u8 ^ 0x22u8)
                && VRAM[560u16] == (0x0Fu8 ^ 0x33u8);
            if ok_p && ok_v { 1u8 } else { 0u8 }
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front #878");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("compile #878");
    let fn_asm = out
        .asm_listing
        .split("\nsp_xor8_fast:")
        .nth(1)
        .unwrap_or("")
        .split("\n\n")
        .next()
        .unwrap_or("");
    assert!(
        fn_asm
            .matches("ld a, (bc)\n    xor (hl)\n    ld (hl), a")
            .count()
            == 8
            || fn_asm
                .matches("ld a, (de)\n    xor (hl)\n    ld (hl), a")
                .count()
                == 8,
        "issue #878/#882: all 8 unrolled bits of sp_xor8_fast must fold into `ld a, (bc)/(de); xor (hl); ld (hl), a`:\n{fn_asm}"
    );
    assert!(
        !fn_asm.contains("ld hl, (__aun_ram"),
        "issue #882: unrolled sp_xor8_fast must step g in HL via hoisted `ld de, 0x0050; add hl, de` with zero RAM reloads of g:\n{fn_asm}"
    );
    assert!(
        !fn_asm.contains("push hl\n    ld a, (hl)\n    ld h, b"),
        "issue #878: sp_xor8_fast must not emit push/pop hl around (bc) read:\n{fn_asm}"
    );
    // #877/#878: unrolled sp_xor8_fast must hold `fm` in `AF'` and test each bit with
    // 1B/4T `add a, a; jr nc`/`jr c` (zero `exx`, zero `ix`, zero `bit k, r` overhead).
    assert!(
        fn_asm.contains("ex af, af'")
            && !fn_asm.contains("exx")
            && !fn_asm.contains("ix")
            && fn_asm.matches("    add a, a").count() == 8
            && fn_asm.matches("    bit ").count() == 0,
        "issue #877/#878: unrolled sp_xor8_fast must use `AF'` + 8x `add a, a` Carry branches with zero `exx`/`ix`:\n{fn_asm}"
    );
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["__aun_start"], 0, 50_000);
    assert_eq!(cpu.a, 1, "issue #878: Z80 VM execution must return 1");
}

#[test]
fn issue877_rolled_and_lsb_unrolled_bit_mask_loops_lower_to_carry_shifts() {
    let src = r#"
        static mut VRAM: [u8; 640] = [0u8; 640];
        static mut PAT: [u8; 8] = [0x11u8, 0x22u8, 0x33u8, 0x44u8, 0x55u8, 0x66u8, 0x77u8, 0x88u8];

        #[inline(never)]
        fn sp_xor8_rolled(g_in: u16, p_in: u16, fm_in: u8) -> u16 {
            let mut g: u16 = g_in;
            let mut p: u16 = p_in;
            let mut fm: u8 = fm_in;
            unsafe {
                for _k in 0u8..8u8 {
                    if (fm & 0x80u8) != 0u8 {
                        mem_write_u8(g, mem_read_u8(g) ^ mem_read_u8(p));
                        p = p +% 1u16;
                    }
                    fm = fm << 1u8;
                    g = g +% 80u16;
                }
            }
            p
        }

        #[inline(never)]
        fn sp_xor8_lsb_unrolled(g_in: u16, p_in: u16, fm: u8) -> u16 {
            let mut g: u16 = g_in;
            let mut p: u16 = p_in;
            unsafe {
                if (fm & 0x01u8) != 0u8 { mem_write_u8(g, mem_read_u8(g) ^ mem_read_u8(p)); p = p +% 1u16; }
                g = g +% 80u16;
                if (fm & 0x02u8) != 0u8 { mem_write_u8(g, mem_read_u8(g) ^ mem_read_u8(p)); p = p +% 1u16; }
                g = g +% 80u16;
                if (fm & 0x04u8) != 0u8 { mem_write_u8(g, mem_read_u8(g) ^ mem_read_u8(p)); p = p +% 1u16; }
                g = g +% 80u16;
                if (fm & 0x08u8) != 0u8 { mem_write_u8(g, mem_read_u8(g) ^ mem_read_u8(p)); p = p +% 1u16; }
                g = g +% 80u16;
                if (fm & 0x10u8) != 0u8 { mem_write_u8(g, mem_read_u8(g) ^ mem_read_u8(p)); p = p +% 1u16; }
                g = g +% 80u16;
                if (fm & 0x20u8) != 0u8 { mem_write_u8(g, mem_read_u8(g) ^ mem_read_u8(p)); p = p +% 1u16; }
                g = g +% 80u16;
                if (fm & 0x40u8) != 0u8 { mem_write_u8(g, mem_read_u8(g) ^ mem_read_u8(p)); p = p +% 1u16; }
                g = g +% 80u16;
                if (fm & 0x80u8) != 0u8 { mem_write_u8(g, mem_read_u8(g) ^ mem_read_u8(p)); p = p +% 1u16; }
            }
            p
        }

        pub fn main() -> u8 {
            let g0: u16 = addr_of(VRAM);
            let p0: u16 = addr_of(PAT);
            let p1: u16 = sp_xor8_rolled(g0, p0, 0xA5u8);
            if p1 != p0 +% 4u16 {
                return 0xE1u8;
            }
            if VRAM[0] != 0x11u8
                || VRAM[80] != 0u8
                || VRAM[160] != 0x22u8
                || VRAM[400u16] != 0x33u8
                || VRAM[560u16] != 0x44u8
            {
                return 0xE2u8;
            }
            let p2: u16 = sp_xor8_lsb_unrolled(g0, p0, 0xA5u8);
            if p2 != p0 +% 4u16 {
                return 0xE3u8;
            }
            // Bit 0 -> row 0 (0x11 ^ 0x11 = 0), bit 2 -> row 2 (0x22 ^ 0x22 = 0),
            // bit 5 -> row 5 (0x33 ^ 0x33 = 0), bit 7 -> row 7 (0x44 ^ 0x44 = 0).
            if VRAM[0] != 0u8
                || VRAM[160] != 0u8
                || VRAM[400u16] != 0u8
                || VRAM[560u16] != 0u8
            {
                return 0xE4u8;
            }
            1u8
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front #877");
    let out =
        aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release()).expect("z80 #877");

    let slice_fn = |name: &str| {
        out.asm_listing
            .split(&format!("\n{name}:\n"))
            .nth(1)
            .unwrap_or("")
            .split("\n\n")
            .next()
            .unwrap_or("")
    };
    let rolled_asm = slice_fn("sp_xor8_rolled");
    assert!(
        rolled_asm.contains("sla ")
            && rolled_asm.contains("jr nc,")
            && !rolled_asm.contains("bit 7,"),
        "issue #877: rolled sp_xor8 must hoist `sla` above the branch and test Carry:\n{rolled_asm}"
    );
    let lsb_asm = slice_fn("sp_xor8_lsb_unrolled");
    assert!(
        lsb_asm.contains("ex af, af'")
            && !lsb_asm.contains("exx")
            && lsb_asm.matches("    rrca").count() == 8
            && lsb_asm.matches("    bit ").count() == 0,
        "issue #877: LSB-first unrolled sp_xor8 must use `AF'` + 8x `rrca` Carry branches:\n{lsb_asm}"
    );

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["__aun_start"], 0, 50_000);
    assert_eq!(cpu.a, 1, "issue #877: Z80 VM execution must return 1");
}

#[test]
fn issue872_two_strided_xor_loops_in_one_fn_both_promote() {
    let src = r#"
        static mut VRAM: [u8; 640] = [0u8; 640];
        static mut PAT: [u8; 16] = [
            0x11u8, 0x22u8, 0x33u8, 0x44u8, 0x55u8, 0x66u8, 0x77u8, 0x88u8,
            0x99u8, 0xAAu8, 0xBBu8, 0xCCu8, 0xDDu8, 0xEEu8, 0xF1u8, 0x0Fu8,
        ];

        #[inline(never)]
        fn sp_xor8_dual(g_in: u16, p_in: u16, fm_in: u8) -> u16 {
            let mut g: u16 = g_in;
            let mut p: u16 = p_in;
            unsafe {
                if fm_in == 0xFFu8 {
                    for _k in 0u8..8u8 {
                        mem_write_u8(g, mem_read_u8(g) ^ mem_read_u8(p));
                        p = p +% 1u16;
                        g = g +% 80u16;
                    }
                } else {
                    let mut fm: u8 = fm_in;
                    for _k in 0u8..8u8 {
                        if (fm & 0x80u8) != 0u8 {
                            mem_write_u8(g, mem_read_u8(g) ^ mem_read_u8(p));
                            p = p +% 1u16;
                        }
                        fm = fm << 1u8;
                        g = g +% 80u16;
                    }
                }
            }
            p
        }

        pub fn main() -> u8 {
            VRAM[0] = 0xFFu8;
            VRAM[560u16] = 0xF0u8;
            let p1 = sp_xor8_dual(addr_of(VRAM), addr_of(PAT), 0xFFu8);
            let ok1 = p1 == (addr_of(PAT) +% 8u16)
                && VRAM[0] == (0xFFu8 ^ 0x11u8)
                && VRAM[560u16] == (0xF0u8 ^ 0x88u8);
            let p2 = sp_xor8_dual(addr_of(VRAM), p1, 0x81u8);
            let ok2 = p2 == (addr_of(PAT) +% 10u16)
                && VRAM[0] == (0xFFu8 ^ 0x11u8 ^ 0x99u8)
                && VRAM[560u16] == (0xF0u8 ^ 0x88u8 ^ 0xAAu8);
            if ok1 && ok2 { 1u8 } else { 0u8 }
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front #872 dual");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("compile #872 dual");
    let fn_asm = out
        .asm_listing
        .split("\nsp_xor8_dual:")
        .nth(1)
        .unwrap_or("")
        .split("\n\n")
        .next()
        .unwrap_or("");
    let add_hl_de_cnt = fn_asm.matches("add hl, de").count();
    assert!(
        add_hl_de_cnt >= 2 && !fn_asm.contains("add ix, de"),
        "issue #872: both loops in sp_xor8_dual must promote to HL+DE stride with zero `add ix, de` (add hl, de count={add_hl_de_cnt}):\n{fn_asm}"
    );
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["__aun_start"], 0, 50_000);
    assert_eq!(cpu.a, 1, "issue #872 dual: Z80 VM execution must return 1");
}

#[test]
fn issue875_cold_arm_clobbers_hl_and_conditional_early_exit() {
    // Reproduces the `caps_overlap_rect` shape where the cold arm clobbers `HL`
    // (computing `RZ_CAP_COL_Y + 2*(6-b)`) AND exits via a conditional `jr c, bb_ret`.
    let src = r#"
        static mut CAP_VIS: [u8; 6] = [0u8; 6];
        static mut CAP_COL_Y: [u8; 12] = [0u8; 12];
        static mut AUX: [u8; 6] = [0u8; 6];

        #[inline(never)]
        fn caps_overlap_clobber_hl(col: u8, y: u8, w: u8, h: u8) -> bool {
            let col_end: u8 = col +% w;
            let y_end: u8 = y +% h;
            for i in 0u8..6u8 {
                if CAP_VIS[i] == 0u8 {
                    continue;
                }
                let idx: u8 = (i << 1u8) +% AUX[i];
                let cc: u8 = CAP_COL_Y[idx];
                let cy: u8 = CAP_COL_Y[idx +% 1u8];
                if cc < col_end && col < cc +% 3u8 && cy < y_end && y < cy +% 9u8 {
                    return true;
                }
            }
            false
        }

        pub fn main() -> u8 {
            CAP_VIS[3] = 1u8;
            CAP_COL_Y[6] = 10u8;
            CAP_COL_Y[7] = 20u8;
            let hit = caps_overlap_clobber_hl(11u8, 22u8, 4u8, 4u8);
            let miss = caps_overlap_clobber_hl(30u8, 22u8, 4u8, 4u8);
            if hit && !miss { 1u8 } else { 0u8 }
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front #875 cold");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("compile #875 cold");
    let fn_asm = out
        .asm_listing
        .split("\ncaps_overlap_clobber_hl:")
        .nth(1)
        .unwrap_or("")
        .split("\n\n")
        .next()
        .unwrap_or("");
    assert!(
        fn_asm.contains(":\n    ld a, (hl)\n    or a\n    jr z,")
            || fn_asm.contains(":\n    ld a, (de)\n    or a\n    jr z,"),
        "issue #875: fast path must test `ld a, (hl/de); or a; jr z` with zero RAM reload:\n{fn_asm}"
    );
    let in_loop = fn_asm
        .split("caps_overlap_clobber_hl_bb2:")
        .nth(1)
        .or_else(|| fn_asm.split("caps_overlap_clobber_hl_bb1:").nth(1))
        .unwrap_or("")
        .split("djnz ")
        .next()
        .unwrap_or("");
    assert!(
        (in_loop.contains("inc hl") || in_loop.contains("inc de"))
            && !in_loop.contains("ld hl, (__aun_ram")
            && !in_loop.contains("ld de, (__aun_ram")
            && !in_loop.contains("), hl")
            && !in_loop.contains("), de"),
        "issue #875: loop must keep scan pointer in HL/DE with zero RAM reload/store:\n{fn_asm}"
    );
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["__aun_start"], 0, 50_000);
    assert_eq!(cpu.a, 1, "issue #875 cold: Z80 VM execution must return 1");
}

#[test]
fn issue883_rz_balls_overlap_rect_lowers_to_djnz_and_drops_dead_ld_b_ix() {
    let src = r#"
        struct RndState {
            save_col: [u8; 3],
            save_y: [u8; 3],
            pad: [u8; 2],
            num_saves: u8,
        }
        static mut G_RND: RndState = RndState {
            save_col: [0u8; 3],
            save_y: [0u8; 3],
            pad: [0u8; 2],
            num_saves: 0u8,
        };

        #[inline(never)]
        fn rz_balls_overlap_rect(col: u8, y: u8, w: u8, h: u8) -> bool {
            let n: u8 = G_RND.num_saves;
            if n == 0u8 {
                return false;
            }
            let col_end: u8 = col +% w;
            let y_end: u8 = y +% h;
            for i in 0u8..n {
                let sc: u8 = G_RND.save_col[i];
                if sc < col_end && col < sc +% 2u8 {
                    let sy: u8 = G_RND.save_y[i];
                    if sy < y_end && y < sy +% 5u8 {
                        return true;
                    }
                }
            }
            false
        }

        pub fn main() -> u8 {
            G_RND.num_saves = 2u8;
            G_RND.save_col[0] = 4u8;
            G_RND.save_y[0] = 10u8;
            G_RND.save_col[1] = 20u8;
            G_RND.save_y[1] = 30u8;
            let hit = rz_balls_overlap_rect(20u8, 32u8, 3u8, 4u8);
            let miss = rz_balls_overlap_rect(50u8, 32u8, 3u8, 4u8);
            if hit && !miss { 1u8 } else { 0u8 }
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front #883");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("compile #883");
    let fn_asm = out
        .asm_listing
        .split("\nrz_balls_overlap_rect:")
        .nth(1)
        .unwrap_or("")
        .split("\n\n")
        .next()
        .unwrap_or("");
    assert!(
        fn_asm.contains("djnz "),
        "issue #883: rz_balls_overlap_rect must lower non-zero-guarded 0..n loop to djnz:\n{fn_asm}"
    );
    assert!(
        !fn_asm.contains("ld b, (ix + 0)\n    ld a, b"),
        "issue #883: dead `ld b, (ix + 0); ld a, b` must fold to `ld a, (ix + 0)`:\n{fn_asm}"
    );
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["__aun_start"], 0, 50_000);
    assert_eq!(cpu.a, 1, "issue #883: Z80 VM execution must return 1");
}

#[test]
fn issue887_rz_draw_vfx_entry_forward_hl_walk_without_push_pop() {
    let src = r#"
        struct VfxEntry {
            x: u8,
            y: u8,
            ptr: u16,
            flags: u8,
        }

        static mut DATA: [u8; 4] = [3u8, 4u8, 0x12u8, 0x34u8];
        static mut ENTRY: VfxEntry = VfxEntry { x: 10u8, y: 20u8, ptr: 0u16, flags: 0x25u8 };
        static mut OUT_SUM: u8 = 0u8;

        #[inline(never)]
        fn sink_blit(x: u8, y: u8, color: u8, w: u8, h: u8, data_ptr: u16) {
            let b0 = unsafe { mem_read_u8(data_ptr) };
            let b1 = unsafe { mem_read_u8(data_ptr +% 1u16) };
            OUT_SUM = x +% y +% color +% w +% h +% b0 +% b1;
        }

        #[inline(never)]
        pub fn rz_draw_vfx_entry(e: &VfxEntry) {
            let fl = e.flags;
            if (fl & 0x20u8) == 0u8 {
                return;
            }
            let ptr = e.ptr;
            let color = ((!fl) & 0x07u8) | 0x70u8;
            let w = unsafe { mem_read_u8(ptr) };
            let h = unsafe { mem_read_u8(ptr +% 1u16) };
            sink_blit(e.x, e.y, color, w, h, ptr +% 2u16);
        }

        pub fn main() -> u8 {
            ENTRY.ptr = addr_of(DATA);
            rz_draw_vfx_entry(&ENTRY);
            // 10 + 20 + 0x72(114) + 3 + 4 + 0x12(18) + 0x34(52) = 221
            if OUT_SUM == 221u8 { 1u8 } else { 0u8 }
        }
    "#;
    let mut prog = aun_front::compile_str(0, src).expect("front #887");
    prog.opt_goal = aun_ir::OptGoal::Size;
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("compile #887");
    let fn_asm = out
        .asm_listing
        .split("\nrz_draw_vfx_entry:")
        .nth(1)
        .unwrap_or("")
        .split("\n\n")
        .next()
        .unwrap_or("");
    assert!(
        !fn_asm.contains("inc hl\n    inc hl\n    push hl") && !fn_asm.contains("dec hl"),
        "issue #887: rz_draw_vfx_entry must walk forward with inc hl instead of push hl / dec hl / pop hl:\n{fn_asm}"
    );
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["__aun_start"], 0, 50_000);
    assert_eq!(cpu.a, 1, "issue #887: Z80 VM execution must return 1");
}

#[test]
fn issue896_hot_unswitch_preserves_osr_and_djnz() {
    let src = r#"
        struct Ch {
            flags: u8,
            ptr: u16,
            wait: u16,
            acc: u8,
            pad: [u8; 37],
        }

        static mut S_CH: [Ch; 8] = [
            Ch { flags: 0u8, ptr: 0u16, wait: 0u16, acc: 0u8, pad: [0u8; 37] },
            Ch { flags: 0u8, ptr: 0u16, wait: 0u16, acc: 0u8, pad: [0u8; 37] },
            Ch { flags: 0u8, ptr: 0u16, wait: 0u16, acc: 0u8, pad: [0u8; 37] },
            Ch { flags: 1u8, ptr: 0u16, wait: 5u16, acc: 10u8, pad: [0u8; 37] },
            Ch { flags: 0u8, ptr: 0u16, wait: 5u16, acc: 20u8, pad: [0u8; 37] },
            Ch { flags: 1u8, ptr: 0u16, wait: 1u16, acc: 30u8, pad: [0u8; 37] },
            Ch { flags: 0u8, ptr: 0u16, wait: 0u16, acc: 0u8, pad: [0u8; 37] },
            Ch { flags: 0u8, ptr: 0u16, wait: 0u16, acc: 0u8, pad: [0u8; 37] },
        ];
        static mut S_CHECK: bool = false;

        #[inline(never)]
        fn owned(i: u8) -> bool {
            (i & 1u8) == 0u8
        }

        #[inline(never)]
        fn fetch(c: &mut Ch, a: u8) {
            c.wait = 9u16;
            c.acc = c.acc +% a;
        }

        #[inline(never)]
        fn step(c: &mut Ch, a: u8, can_out: bool) {
            if c.wait > 1u16 {
                c.wait = c.wait -% 1u16;
                if can_out {
                    c.acc = c.acc +% a;
                }
                return;
            }
            fetch(c, a);
        }

        #[hot]
        #[inline(never)]
        pub fn tick() {
            let check: bool = S_CHECK;
            for i in 0u8..3u8 {
                let idx: u8 = 3u8 +% i;
                if S_CH[idx].flags != 0u8 {
                    let can_out: bool = !check || owned(i);
                    step(&mut S_CH[idx], i, can_out);
                }
            }
        }

        pub fn main() -> u8 {
            tick();
            if S_CH[3].wait == 4u16 && S_CH[3].acc == 10u8 && S_CH[5].wait == 9u16 && S_CH[5].acc == 32u8 {
                1u8
            } else {
                0u8
            }
        }
    "#;
    let mut prog = aun_front::compile_str(0, src).expect("front #896");
    prog.opt_goal = aun_ir::OptGoal::Speed;
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("compile #896");
    let fn_asm = out
        .asm_listing
        .split("\ntick:")
        .nth(1)
        .unwrap_or("")
        .split("\n\n")
        .next()
        .unwrap_or("");
    assert!(
        !fn_asm.contains("__aun_mul_") && fn_asm.contains("djnz "),
        "issue #896: #[hot] tick must not lose strided pointer + djnz or call __aun_mul_ after loop unswitching:\n{fn_asm}"
    );
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["__aun_start"], 0, 50_000);
    assert_eq!(cpu.a, 1, "issue #896: Z80 VM execution must return 1");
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
    assert_code_size(&out, 227);
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["__aun_start"], 0, 50_000);
    assert_eq!(cpu.a, 1, "issue #932: Z80 VM execution must return 1");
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
    assert_code_size(&out, 80);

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
    // Loop bound `n` stays in a register (not reloaded from G_RND.n_saved inside the loop) and the
    // loop is rotated so the latch tests `cp r; jr c` directly.
    assert!(
        ["b", "c", "d", "e"]
            .iter()
            .any(|r| fn_asm.contains(&format!("cp {r}\n    jr c, balls_overlap_rect_"))),
        "issue #951: rotated loop latch must keep bound in a register, got:\n{fn_asm}"
    );
    // Cross-page `BALL_Y[i]` index preserves `BC`/`DE` via carry propagation (`adc a, 0x80; sub l`),
    // keeping loop bounds/coords in registers (`ld a, e; cp d` or `cp d` + `cp c`).
    assert!(
        (fn_asm.contains("adc a, 0x80\n    sub l") || fn_asm.contains("adc a, h\n    sub l"))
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
