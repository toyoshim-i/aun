use super::*;

#[test]
fn issue839_bresenham_xmajor_and_ymajor_de_sy_ix_17byte_kernels() {
    let src = r#"
volatile static mut GVRAM_ALU: [u8; 16000] @ 0xC000;

#[inline(never)]
#[requires(di)]
fn xl_xmajor_solid(off0: u16, mask0: u8, dx: u8, dy: u8, sy: u16) {
    let mut off: u16 = off0;
    let mut mask: u8 = mask0;
    let mut err: u8 = dx >> 1u8;
    let mut rem: u8 = dx;
    loop {
        GVRAM_ALU[off] = mask;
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
fn xl_ymajor_solid(off0: u16, mask0: u8, dx: u8, dy: u8, sy: u16) {
    let mut off: u16 = off0;
    let mut mask: u8 = mask0;
    let mut err: u8 = dy >> 1u8;
    let mut rem: u8 = dy;
    loop {
        GVRAM_ALU[off] = mask;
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
        xl_xmajor_solid(100u16, 0x80u8, 9u8, 3u8, 80u16);
        xl_ymajor_solid(2000u16, 0x80u8, 3u8, 9u8, 80u16);
    }
    GVRAM_ALU[100u16] +% GVRAM_ALU[2000u16]
}
"#;
    let mut prog = aun_front::compile_str(0, src).expect("front #839");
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
    .expect("z80 #839");

    let xm_asm = out
        .asm_listing
        .split("\nxl_xmajor_solid:\n")
        .nth(1)
        .unwrap()
        .split("\n\n")
        .next()
        .unwrap();
    let ym_asm = out
        .asm_listing
        .split("\nxl_ymajor_solid:\n")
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
            && !xm_asm.contains("push de"),
        "issue #839: xl_xmajor_solid must use HL=off, DE=sy, C=mask, A=err, IX=&params without push/pop de:\n{xm_asm}"
    );
    assert!(
        ym_asm.contains("ld (hl), c")
            && ym_asm.contains("add hl, de\n    sub (ix + 0)\n    jr nc,")
            && ym_asm.contains("rrc c\n    jr nc,")
            && ym_asm.contains("djnz xl_ymajor_solid_"),
        "issue #839: xl_ymajor_solid must use HL=off, DE=sy, C=mask, A=err, IX=&params with djnz:\n{ym_asm}"
    );

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["__aun_start"], 0, 500_000);

    // Verify Y-major Bresenham (off=2000, mask=0x80, dx=3, dy=9, sy=80)
    let mut off: usize = 2000;
    let mut mask: u8 = 0x80;
    let mut err: u8 = 9 >> 1;
    let mut expected_y = [0u8; 1000];
    for _ in 0..=9 {
        expected_y[off - 2000] = mask;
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
        if exp != 0 {
            assert_eq!(cpu.ram[0xC000 + 2000 + i], exp, "Y-major mismatch at +{i}");
        }
    }
}

#[test]
fn issue856_post_loop_bitand_branch_diamonds_not_folded_to_constant() {
    let src = r#"
const S0: [u8; 4] = [1u8, 2u8, 3u8, 4u8];
const S1: [u8; 4] = [5u8, 6u8, 7u8, 8u8];

struct Pin { cnt: u8, sx: u8, sy: u8 }
struct St {
    anim_tick: u8,
    pin: [Pin; 2],
    cosmic_mode: u8,
    navel_mode: u8,
}
static mut ST: St = St {
    anim_tick: 0u8,
    pin: [Pin { cnt: 0u8, sx: 0u8, sy: 0u8 }; 2],
    cosmic_mode: 0u8,
    navel_mode: 0u8,
};
static mut OUT8: u8 = 0u8;
static mut OUT16: u16 = 0u16;

#[inline(never)]
fn draw_halo(x: u8, y: u8, c: u8) { OUT8 = x +% y +% c; }

#[inline(never)]
fn draw_spr(x: u8, y: u8, m: u16, c: u8) { OUT16 = m; OUT8 = x +% y +% c; }

#[inline(never)]
pub fn render_vfx() {
    let tick: u8 = ST.anim_tick;
    let pin_clr: u8 = if (tick & 1u8) == 0u8 { 5u8 } else { 7u8 };
    for s in 0u8..2u8 {
        let pn: &Pin = &ST.pin[s];
        if pn.cnt != 0u8 {
            draw_halo(pn.sx, pn.sy, pin_clr);
        }
    }
    if ST.cosmic_mode >= 3u8 {
        let smask: u16 = if (tick & 1u8) == 0u8 {
            addr_of(S0)
        } else {
            addr_of(S1)
        };
        draw_spr(1u8, 2u8, smask, 2u8);
    }
    let nm: u8 = ST.navel_mode;
    if nm == 1u8 {
        let nclr: u8 = if (tick & 1u8) == 0u8 { 4u8 } else { 2u8 };
        draw_halo(1u8, 2u8, nclr);
    } else if nm >= 2u8 && nm < 4u8 {
        let hclr: u8 = if (tick & 1u8) != 0u8 { 2u8 } else { 5u8 };
        draw_halo(1u8, 2u8, hclr);
    }
}

pub fn main() -> u8 {
    ST.cosmic_mode = 3u8;
    ST.navel_mode = 2u8;
    ST.anim_tick = 0u8;
    render_vfx();
    let even_out8: u8 = OUT8;
    let even_out16: u16 = OUT16;
    ST.anim_tick = 1u8;
    render_vfx();
    let odd_out8: u8 = OUT8;
    let odd_out16: u16 = OUT16;
    let mut ok: u8 = 0u8;
    if even_out8 == 8u8 { ok = ok | 1u8; }
    if odd_out8 == 5u8 { ok = ok | 2u8; }
    if even_out16 != odd_out16 { ok = ok | 4u8; }
    ok
}
"#;
    let prog = aun_front::compile_str(0, src).expect("front #856");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("compile #856");
    assert!(
        out.asm_listing.contains("S0") && out.asm_listing.contains("S1"),
        "issue #856: both S0 and S1 must be referenced:\n{}",
        out.asm_listing
    );
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["__aun_start"], 0, 100_000);
    assert_eq!(
        cpu.a, 7,
        "issue #856: even/odd tick branches must both work"
    );
}

#[test]
fn issue858_page_aligned_hl_add_uses_set_h_and_high_byte_add() {
    let src = r#"
volatile static mut GVRAM: [u8; 16384] @ 0xC000;
static mut G_OUT16: u16 = 0u16;

#[inline(never)]
pub fn write_gvram_pair(off: u16, m: u8) {
    GVRAM[off] = m;
    GVRAM[off +% 80u16] = m;
}

#[inline(never)]
pub fn add_page_general(x: u16) -> u8 {
    G_OUT16 = x +% 0xC000u16;
    1u8
}

pub fn main() -> u8 {
    write_gvram_pair(0x0123u16, 0x5Au8);
    let a: u8 = GVRAM[0x0123u16];
    let b: u8 = GVRAM[0x0173u16];
    let _ = add_page_general(0x1234u16);
    let c: u16 = G_OUT16;
    let mut ok: u8 = 0u8;
    if a == 0x5Au8 { ok = ok | 1u8; }
    if b == 0x5Au8 { ok = ok | 2u8; }
    if c == 0xD234u16 { ok = ok | 4u8; }
    ok
}
"#;
    let prog = aun_front::compile_str(0, src).expect("front #858");
    let opts = CompileOptions {
        code_origin: 0x0100,
        ram_base: 0x8000,
        ..CompileOptions::release()
    };
    let out = aun_z80::compile_z80_with_options(&prog, &[], opts).expect("compile #858");
    assert!(
        out.asm_listing.contains("set 7, h") && out.asm_listing.contains("set 6, h"),
        "issue #858: GVRAM[off] must lower +0xC000 to `set 7, h; set 6, h`:\n{}",
        out.asm_listing
    );
    assert!(
        !out.asm_listing.contains("ld de, 0xC000"),
        "issue #858: neither GVRAM[off] nor add_page_general should emit `ld de, 0xC000`:\n{}",
        out.asm_listing
    );
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["__aun_start"], 0, 100_000);
    assert_eq!(cpu.a, 7, "issue #858: Z80 VM execution must return 7");
}

#[test]
fn issue860_eliminates_redundant_ld_d_a_cp_d_swaps() {
    let src = r#"
static mut G_X: u8 = 0u8;
static mut G_PAD: [u8; 32] = [0u8; 32];
static mut G_Y: u8 = 0u8;
static mut G_OUT: u8 = 0u8;

#[inline(never)]
pub fn cmp_reg_vs_mem(c: u8) -> u8 {
    if c == G_X {
        11u8
    } else {
        22u8
    }
}

#[inline(never)]
pub fn cmp_mem_vs_mem() -> u8 {
    if G_X < G_Y {
        G_OUT = 1u8;
        1u8
    } else {
        G_OUT = 2u8;
        2u8
    }
}

pub fn main() -> u8 {
    G_X = 7u8;
    G_Y = 10u8;
    let a: u8 = cmp_reg_vs_mem(7u8);
    let b: u8 = cmp_reg_vs_mem(3u8);
    let c: u8 = cmp_mem_vs_mem();
    G_X = 12u8;
    let d: u8 = cmp_mem_vs_mem();
    let mut ok: u8 = 0u8;
    if a == 11u8 && b == 22u8 { ok = ok | 1u8; }
    if c == 1u8 && d == 2u8 { ok = ok | 2u8; }
    ok
}
"#;
    let prog = aun_front::compile_str(0, src).expect("front #860");
    let opts = CompileOptions {
        code_origin: 0x0100,
        ram_base: 0x8000,
        ..CompileOptions::release()
    };
    let out = aun_z80::compile_z80_with_options(&prog, &[], opts).expect("compile #860");
    assert!(
        !out.asm_listing.contains("cp d"),
        "issue #860: neither reg-vs-mem nor mem-vs-mem comparison should emit `ld d, a; ...; cp d`:\n{}",
        out.asm_listing
    );
    assert!(
        out.asm_listing.contains("cp (hl)"),
        "issue #860: mem-vs-mem comparison should use `ld hl, ...; ld a, (...); cp (hl)`:\n{}",
        out.asm_listing
    );
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["__aun_start"], 0, 100_000);
    assert_eq!(cpu.a, 3, "issue #860: Z80 VM execution must return 3");
}

#[test]
fn issue857_no_a_spill_or_push_af_across_volatile_store_and_hl_stride() {
    let src = r#"
volatile static mut GVRAM_ALU: [u8; 16384] @ 0xC000;

struct Particle {
    off: u16,
    mask: u8,
}

static mut PARTS: [Particle; 4] = [
    Particle { off: 0x0010u16, mask: 0xAAu8 },
    Particle { off: 0x0020u16, mask: 0x55u8 },
    Particle { off: 0x0030u16, mask: 0x33u8 },
    Particle { off: 0x0040u16, mask: 0xCCu8 },
];

#[inline(never)]
pub fn erase_particles() {
    for i in 0u8..4u8 {
        let p: &Particle = &PARTS[i];
        let off: u16 = p.off;
        let m: u8 = p.mask;
        GVRAM_ALU[off] = m;
        GVRAM_ALU[off +% 80u16] = m;
    }
}

pub fn main() -> u8 {
    erase_particles();
    let a: u8 = GVRAM_ALU[0x0010u16];
    let b: u8 = GVRAM_ALU[0x0060u16];
    let c: u8 = GVRAM_ALU[0x0040u16];
    let d: u8 = GVRAM_ALU[0x0090u16];
    let mut ok: u8 = 0u8;
    if a == 0xAAu8 && b == 0xAAu8 { ok = ok | 1u8; }
    if c == 0xCCu8 && d == 0xCCu8 { ok = ok | 2u8; }
    ok
}
"#;
    let prog = aun_front::compile_str(0, src).expect("front #857");
    let opts = CompileOptions {
        code_origin: 0x0100,
        ram_base: 0x8000,
        ..CompileOptions::release()
    };
    let out = aun_z80::compile_z80_with_options(&prog, &[], opts).expect("compile #857");
    let fn_asm = out
        .asm_listing
        .split("\nerase_particles:\n")
        .nth(1)
        .unwrap()
        .split("\n\n")
        .next()
        .unwrap();
    assert!(
        !fn_asm.contains("push af")
            && !fn_asm.contains("ld (__aun_ram")
            && !fn_asm.contains("ld a, (__aun_ram"),
        "issue #857: erase_particles must not spill/push A across ld (hl), a + add hl, de:\n{fn_asm}"
    );
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["__aun_start"], 0, 100_000);
    assert_eq!(cpu.a, 3, "issue #857: Z80 VM execution must return 3");
}

#[test]
fn issue859_2d_ldir_elides_zero_stride_hoists_const_sub_and_dedups_sldi() {
    let src = r#"
volatile static mut GVRAM: [u8; 4096] @ 0xC000;
static mut BUF1: [u8; 64] = [0u8; 64];
static mut BUF2: [u8; 64] = [0u8; 64];

#[inline(never)]
#[specialize(is_restore)]
fn copy_rect_2d_ldir(gv_in: u16, buf_in: u16, w: u8, h: u8, is_restore: bool) -> u16 {
    let mut src: u16 = if is_restore { buf_in } else { gv_in };
    let mut dst: u16 = if is_restore { gv_in } else { buf_in };
    let ss: u16 = if is_restore { w as u16 } else { 80u16 };
    let ds: u16 = if is_restore { 80u16 } else { w as u16 };
    if w != 0u8 {
        unsafe {
            for _r in 0u8..h {
                for x in 0u8..w {
                    mem_write_u8(dst +% (x as u16), mem_read_u8(src +% (x as u16)));
                }
                src = src +% ss;
                dst = dst +% ds;
            }
        }
    }
    if is_restore { src } else { dst }
}

#[inline(never)]
fn blit_2x_a(dst_off: u16, rows: u8) {
    let mut s: u16 = addr_of(BUF1);
    let mut d: u16 = 0xC000u16 +% dst_off;
    unsafe {
        for _r in 0u8..rows {
            mem_write_u8(d, mem_read_u8(s));
            mem_write_u8(d +% 1u16, mem_read_u8(s +% 1u16));
            s = s +% 2u16;
            d = d +% 80u16;
        }
    }
}

#[inline(never)]
fn blit_2x_b(dst_off: u16, rows: u8) {
    let mut s: u16 = addr_of(BUF2);
    let mut d: u16 = 0xC000u16 +% dst_off;
    unsafe {
        for _r in 0u8..rows {
            mem_write_u8(d, mem_read_u8(s));
            mem_write_u8(d +% 1u16, mem_read_u8(s +% 1u16));
            s = s +% 2u16;
            d = d +% 80u16;
        }
    }
}

pub fn main() -> u8 {
    GVRAM[0u16] = 0x11u8;
    GVRAM[1u16] = 0x22u8;
    GVRAM[80u16] = 0x33u8;
    GVRAM[81u16] = 0x44u8;
    let _ = copy_rect_2d_ldir(0xC000u16, addr_of(BUF1), 2u8, 2u8, false);
    let _ = copy_rect_2d_ldir(0xC100u16, addr_of(BUF1), 2u8, 2u8, true);
    BUF2[0] = 0x55u8;
    BUF2[1] = 0x66u8;
    BUF2[2] = 0x77u8;
    BUF2[3] = 0x88u8;
    blit_2x_a(0x0200u16, 2u8);
    blit_2x_b(0x0300u16, 2u8);
    let mut ok: u8 = 0u8;
    if GVRAM[0x0100u16] == 0x11u8 && GVRAM[0x0151u16] == 0x44u8 { ok = ok | 1u8; }
    if GVRAM[0x0200u16] == 0x11u8 && GVRAM[0x0251u16] == 0x44u8 { ok = ok | 2u8; }
    if GVRAM[0x0300u16] == 0x55u8 && GVRAM[0x0351u16] == 0x88u8 { ok = ok | 4u8; }
    ok
}
"#;
    let mut prog = aun_front::compile_str(0, src).expect("front #859");
    prog.opt_goal = aun_ir::OptGoal::Size;
    let opts = CompileOptions {
        code_origin: 0x0100,
        ram_base: 0x8000,
        ..CompileOptions::release()
    };
    let out = aun_z80::compile_z80_with_options(&prog, &[], opts).expect("compile #859");
    // Part 2: `blit_2x_a` and `blit_2x_b` share the exact same `w=2, d_stride=80` strided-LDI
    // loop, so `--opt size` must deduplicate them into one `__aun_out_sldi_0` helper.
    assert!(
        out.asm_listing.contains("__aun_out_sldi_0:"),
        "issue #859: identical __aun_sldi_* loops must be deduplicated under OptGoal::Size:\n{}",
        out.asm_listing
    );
    // Part 1: specialized `copy_rect_2d_ldir` (save, `is_restore=false`) has `ds == w`, so its
    // inner `ldir` loop must NOT contain `ex de, hl` or per-row `sbc a, a`.
    let spec_save = out
        .asm_listing
        .split("copy_rect_2d_ldir__spec_0:")
        .nth(1)
        .unwrap_or("")
        .split("\n\n")
        .next()
        .unwrap_or("");
    let spec_save_loop = spec_save
        .split("\n    ldir\n")
        .nth(1)
        .unwrap_or("")
        .split("\n    djnz ")
        .next()
        .unwrap_or("");
    assert!(
        !spec_save_loop.is_empty()
            && !spec_save_loop.contains("ex de, hl")
            && !spec_save_loop.contains("sub ")
            && !spec_save_loop.contains("sbc "),
        "issue #859: specialized save copy_rect_2d_ldir inner loop must elide zero dst stride and hoist const sub:\n{spec_save}"
    );
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["__aun_start"], 0, 200_000);
    assert_eq!(cpu.a, 7, "issue #859: Z80 VM execution must return 7");
}

#[test]
fn issue866_omit_dead_mulfix_s16_when_only_trunc_used() {
    let src = r#"
        #[fixed_rounding(trunc)]
        #[inline(never)]
        fn qmul(a: q8_8, b: q8_8) -> q8_8 {
            a * b
        }

        static mut G_A: q8_8;
        static mut G_B: q8_8;

        pub fn main() -> u8 {
            G_A = q8_8::from_raw(-384i16); // -1.5
            G_B = q8_8::from_raw(512i16);  //  2.0
            let r: q8_8 = qmul(G_A, G_B);  // -3.0 = -768
            if r.raw() == -768i16 { 1u8 } else { 0u8 }
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front #866");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("compile #866");
    assert!(
        out.asm_listing.contains("__aun_mulfix_s16_trunc:"),
        "issue #866: expected __aun_mulfix_s16_trunc helper:\n{}",
        out.asm_listing
    );
    assert!(
        out.asm_listing.contains("__aun_mulfix_u16:"),
        "issue #866: expected __aun_mulfix_u16 core helper:\n{}",
        out.asm_listing
    );
    assert!(
        !out.asm_listing.contains("__aun_mulfix_s16:"),
        "issue #866: dead __aun_mulfix_s16 must not be emitted when only trunc is called:\n{}",
        out.asm_listing
    );
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["__aun_start"], 0, 50_000);
    assert_eq!(cpu.a, 1, "issue #866: Z80 VM execution must return 1");
}

#[test]
fn issue861_folds_dyn_bank_store_and_shares_exit_ei_body() {
    let src = r#"
        target pc88 : z80 {
            space MainRam @ 0x0100..0xBFFF;
            stack MainStack @ 0xBE00..0xBFFF;
            bank_group HighWindow @ 0xC000..0xFFFF {
                bank HighMainRam @ 0xC000..0xFFFF;
                bank VramAlu @ 0xC000..0xFFFF requires di;
                default HighMainRam;
                switch(to) {
                    HighMainRam => { io_out(0x35, 0x00); io_out(0x5F, 0x00); }
                    VramAlu     => { io_out(0x35, 0x80); io_out(0x34, 0xFF); }
                }
            }
        }

        #[space(VramAlu)]
        static mut GVRAM: [u8; 64] @ 0xC000;

        #[inline(never)]
        #[requires(bank(HighMainRam | VramAlu))]
        fn poly_touch(i: u8) -> u8 {
            with bank(VramAlu) {
                GVRAM[i as u16] = i;
            }
            i
        }

        #[inline(never)]
        fn f1(i: u8) {
            with bank(VramAlu) {
                GVRAM[i as u16] = 0x11u8;
            }
        }

        #[inline(never)]
        fn f2(i: u8) {
            with bank(VramAlu) {
                GVRAM[i as u16] = 0x22u8;
            }
        }

        #[inline(never)]
        fn f3_di(i: u8) {
            critical {
                with bank(VramAlu) {
                    GVRAM[i as u16] = 0x33u8;
                }
            }
        }

        #[inline(never)]
        fn f4_di(i: u8) {
            critical {
                with bank(VramAlu) {
                    GVRAM[i as u16] = 0x44u8;
                }
            }
        }

        pub fn main() -> u8 {
            f1(0u8);
            f2(1u8);
            f3_di(2u8);
            f4_di(3u8);
            poly_touch(4u8)
        }
    "#;
    let mut prog = aun_front::compile_str(0, src).expect("front #861");
    prog.opt_goal = aun_ir::OptGoal::Size;
    let out = aun_z80::compile_z80_with_options(
        &prog,
        &[],
        CompileOptions {
            ram_base: 0x8000,
            ..CompileOptions::release()
        },
    )
    .expect("compile #861");
    let asm = &out.asm_listing;
    // 1. Both exit and exit_ei helpers are emitted (with folded dyn_bank store `_d0`), and
    //    exit_ei shares exit's body via `call`.
    let exit_ei = asm
        .split("__aun_bank_exit_HighWindow_HighMainRam_ei_d0:")
        .nth(1)
        .unwrap_or("")
        .split("\n\n")
        .next()
        .unwrap_or("");
    assert!(
        exit_ei.contains("call __aun_bank_exit_HighWindow_HighMainRam_d0")
            && exit_ei.contains("\n    ei\n"),
        "issue #861: exit_ei helper must share non-ei exit body via call + ei + ret:\n{asm}"
    );
    // 2. The `__aun_dyn_bank_HighWindow` store is folded inside both enter and exit helpers,
    //    NOT repeated at every `f1`/`f2`/`f3_di`/`f4_di` call site.
    let enter_d1 = asm
        .split("__aun_bank_enter_HighWindow_VramAlu_d1:")
        .nth(1)
        .unwrap_or("")
        .split("\n\n")
        .next()
        .unwrap_or("");
    let exit_plain = asm
        .split("__aun_bank_exit_HighWindow_HighMainRam_d0:")
        .nth(1)
        .unwrap_or("")
        .split("\n\n")
        .next()
        .unwrap_or("");
    assert!(
        asm.contains("__aun_bank_enter_HighWindow_VramAlu_di_d1:")
            && enter_d1.contains("ld (__aun_ram")
            && exit_plain.contains("ld (__aun_ram"),
        "issue #861: bank enter/exit helpers must fold __aun_dyn_bank store inside the helpers:\n{asm}"
    );
    let f1_asm = asm
        .split("\nf1:")
        .nth(1)
        .unwrap_or("")
        .split("\n\n")
        .next()
        .unwrap_or("");
    assert!(
        !f1_asm.is_empty() && !f1_asm.contains("__aun_ram"),
        "issue #861: f1 must not emit __aun_dyn_bank store at call site:\n{f1_asm}"
    );
}

#[test]
fn issue865_outlines_neg_hl_sat_dec_hl_and_folds_mem_dec() {
    let src = r#"
        static mut G_V: [i16; 4];
        static mut G_T: [u8; 5];
        static mut G_CNT: u8;

        #[inline(never)]
        fn neg_all() {
            G_V[0u16] = 0i16 -% G_V[0u16];
            G_V[1u16] = 0i16 -% G_V[1u16];
            G_V[2u16] = 0i16 -% G_V[2u16];
            G_V[3u16] = 0i16 -% G_V[3u16];
        }

        #[inline(never)]
        fn dec_timers() {
            G_T[0u16] = G_T[0u16] -| 1u8;
            G_T[1u16] = G_T[1u16] -| 1u8;
            G_T[2u16] = G_T[2u16] -| 1u8;
            G_T[3u16] = G_T[3u16] -| 1u8;
            G_T[4u16] = G_T[4u16] -| 1u8;
        }

        #[inline(never)]
        fn tick_cnt() -> u8 {
            G_CNT = G_CNT -% 1u8;
            if G_CNT == 0u8 { 1u8 } else { 0u8 }
        }

        pub fn main() -> u8 {
            G_V[0u16] = 10i16;
            G_V[1u16] = -20i16;
            G_V[2u16] = 30i16;
            G_V[3u16] = -40i16;
            neg_all();
            G_T[0u16] = 0u8;
            G_T[1u16] = 2u8;
            G_T[2u16] = 1u8;
            G_T[3u16] = 3u8;
            G_T[4u16] = 0u8;
            dec_timers();
            G_CNT = 1u8;
            let z: u8 = tick_cnt();
            if G_V[0u16] == -10i16 && G_V[1u16] == 20i16 && G_T[0u16] == 0u8 && G_T[1u16] == 1u8 && z == 1u8 {
                1u8
            } else {
                0u8
            }
        }
    "#;
    let mut prog = aun_front::compile_str(0, src).expect("front #865");
    prog.opt_goal = aun_ir::OptGoal::Size;
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("compile #865");
    let asm = &out.asm_listing;
    assert!(
        asm.contains("__aun_out_"),
        "issue #865: expected outlined neg_hl / sat_dec_hl helper under OptGoal::Size:\n{asm}"
    );
    let tick_asm = asm
        .split("\ntick_cnt:")
        .nth(1)
        .unwrap_or("")
        .split("\n\n")
        .next()
        .unwrap_or("");
    assert!(
        tick_asm.contains("dec (hl)"),
        "issue #865: tick_cnt should use `ld hl, nn; dec (hl)` instead of `ld a, (nn); dec a; ld (nn), a`:\n{tick_asm}"
    );
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["__aun_start"], 0, 50_000);
    assert_eq!(cpu.a, 1, "issue #865: Z80 VM execution must return 1");
}

#[test]
fn issue864_non_eq_cmp_mem_rhs_and_page_aligned_index_addr() {
    let src = r#"
        static mut G_LIM: u8;
        static mut G_SUM: u8;
        static mut GVRAM: [u8; 16384] @ 0xC000;

        #[inline(never)]
        fn count_below(n: u8) -> u8 {
            let mut i: u8 = 0u8;
            let mut acc: u8 = 0u8;
            while i < G_LIM {
                acc = acc +% n;
                i = i +% 1u8;
            }
            G_SUM = acc;
            acc
        }

        #[inline(never)]
        fn cmp_below_lim(x: u8) -> u8 { if x < G_LIM { 1u8 } else { 0u8 } }
        #[inline(never)]
        fn write_gvram_any(off: u16, v: u8) { GVRAM[off] = v; }
        pub fn main() -> u8 {
            G_LIM = 4u8;
            let s: u8 = count_below(3u8);
            let lt: u8 = cmp_below_lim(2u8);
            write_gvram_any(0x0042u16, 0xA5u8);
            let rd: u8 = GVRAM[0x0042u16];
            if s == 12u8 && lt == 1u8 && rd == 0xA5u8 { 1u8 } else { 0u8 }
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front #864");
    let out = aun_z80::compile_z80_with_options(
        &prog,
        &[],
        CompileOptions {
            ram_base: 0x8000,
            ..CompileOptions::release()
        },
    )
    .expect("compile #864");
    let fn_asm = |lbl: &str| {
        out.asm_listing
            .split(lbl)
            .nth(1)
            .unwrap_or("")
            .split("\n\n")
            .next()
            .unwrap_or("")
    };
    let (cnt_asm, cmp_asm, wr_asm) = (
        fn_asm("\ncount_below:"),
        fn_asm("\ncmp_below_lim:"),
        fn_asm("\nwrite_gvram_any:"),
    );
    assert!(
        cnt_asm.contains("djnz ") && !cnt_asm.contains("ld d, a"),
        "issue #864:\n{cnt_asm}"
    );
    assert!(
        cmp_asm.contains("cp (hl)") && !cmp_asm.contains("ld d, a"),
        "issue #864:\n{cmp_asm}"
    );
    assert!(!wr_asm.contains("ld de, 0xC000"), "issue #864:\n{wr_asm}");
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["__aun_start"], 0, 50_000);
    assert_eq!(cpu.a, 1, "issue #864: Z80 VM execution must return 1");
}
