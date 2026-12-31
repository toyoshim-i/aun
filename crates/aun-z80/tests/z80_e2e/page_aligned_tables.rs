//! Page-aligned tables and page-relative addresses.

use super::*;

#[test]
fn z80_e2e_issue425_aligned256_struct_subarray_low_byte_add() {
    let src = r#"
        struct HudWork {
            pad: [u8; 44],
            score_digits: [u8; 9],
        }
        static mut G_HUD: HudWork @ 0xF100u16;

        #[inline(never)]
        fn write_digit(idx: u8, val: u8) {
            G_HUD.score_digits[idx] = val;
        }

        #[inline(never)]
        fn read_digit(idx: u8) -> u8 {
            G_HUD.score_digits[idx]
        }

        pub fn main() -> u8 {
            write_digit(0u8, 3u8);
            write_digit(8u8, 9u8);
            read_digit(0u8) +% read_digit(8u8)
        }
    "#;
    let mut prog = aun_front::compile_str(0, src).expect("front #425");
    prog.opt_goal = aun_ir::OptGoal::Size;
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("compile_z80 #425");

    for name in ["write_digit", "read_digit"] {
        let marker = format!("{name}:\n");
        let fn_asm = out
            .asm_listing
            .split(&marker)
            .nth(1)
            .unwrap_or_else(|| panic!("missing {name}"))
            .split("\n\n")
            .next()
            .unwrap();
        assert!(
            fn_asm.contains("add a, 0x2C") && fn_asm.contains("ld h, 0xF1"),
            "expected #425 {name} to use 8-bit add a, 0x2C + ld h, 0xF1:\n{fn_asm}"
        );
        assert!(
            !fn_asm.contains("add hl, de") && !fn_asm.contains("0xF12C"),
            "expected #425 {name} not to emit 16-bit ld de, 0xF12C; add hl, de:\n{fn_asm}"
        );
    }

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
        assert!(cpu.steps < 50_000, "Z80 timeout on #425");
        cpu.step(&mut hal);
    }
    assert_eq!(cpu.a, 12, "aligned256 sub-array result mismatch (#425)");
}

#[test]
fn z80_e2e_issue621_u8_table_lookup_reorders_ld_de_and_outlines() {
    let src = r#"
        target test : z80 {
            space Rom @ 0x0000..0x3FFF;
            space Ram @ 0xC000..0xDFFF;
            stack Sp  @ 0xDF00..0xDFFF;
        }

        const T0: [u8; 7] = [3, 5, 7, 11, 13, 17, 19];
        const T1: [u8; 7] = [2, 4, 6, 8, 10, 12, 14];
        const T2: [u8; 7] = [1, 3, 5, 7, 9, 11, 13];
        const T3: [u8; 7] = [10, 20, 30, 40, 50, 60, 70];
        const T4: [u8; 7] = [9, 8, 7, 6, 5, 4, 3];

        static mut IDX: [u8; 5] @ 0xC100;
        static mut OUT: [u8; 5] @ 0xC110;

        #[inline(never)]
        fn lookup_all() {
            OUT[0] = T0[IDX[0] as! u8 in 0..=6];
            OUT[1] = T1[IDX[1] as! u8 in 0..=6];
            OUT[2] = T2[IDX[2] as! u8 in 0..=6];
            OUT[3] = T3[IDX[3] as! u8 in 0..=6];
            OUT[4] = T4[IDX[4] as! u8 in 0..=6];
        }

        pub fn main() {
            IDX[0] = 2u8;
            IDX[1] = 3u8;
            IDX[2] = 4u8;
            IDX[3] = 5u8;
            IDX[4] = 6u8;
            lookup_all();
        }
    "#;
    let mut prog = aun_front::compile_str(0, src).expect("front #621");
    prog.opt_goal = aun_ir::OptGoal::Size;
    let out =
        aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release()).expect("z80 #621");
    let asm = &out.asm_listing;
    assert!(
        !asm.contains("ld l, a\n    ld h, 0x00\n    ld de,"),
        "issue #621: ld de, SYM must precede ld l, a; ld h, 0x00:\n{asm}"
    );
    assert!(
        asm.contains("__aun_out_"),
        "issue #621: expected 5-byte u8 table lookup suffix to outline across 5 distinct tables in size mode:\n{asm}"
    );

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["main"], 0, 500_000);
    assert_eq!(&cpu.ram[0xC110..0xC115], &[7, 8, 9, 60, 3]);
}

#[test]
fn issue825_align256_rom_lut_and_paired_inc_h() {
    // Build a full 200-entry GVRAM Y-table (y * 80 + 0xC000).
    let lo_vals: Vec<String> = (0u16..200)
        .map(|y| format!("0x{:02X}u8", (0xC000u16 + y * 80) & 0xFF))
        .collect();
    let hi_vals: Vec<String> = (0u16..200)
        .map(|y| format!("0x{:02X}u8", (0xC000u16 + y * 80) >> 8))
        .collect();
    let src = format!(
        r#"
#[align(256)]
const GVRAM_Y_LO: [u8; 200] = [{}];
#[align(256)]
const GVRAM_Y_HI: [u8; 200] = [{}];

#[inline(never)]
pub fn lookup_one(y: u8 in 0..=199) -> u8 {{
    GVRAM_Y_LO[y]
}}

#[inline(never)]
pub fn calc_gvram_addr(y: u8 in 0..=199, col: u8) -> u16 {{
    let lo: u8 = GVRAM_Y_LO[y];
    let hi: u8 = GVRAM_Y_HI[y];
    (((hi as u16) << 8u16) | (lo as u16)) +% (col as u16)
}}

pub fn main() -> u16 {{
    let a = calc_gvram_addr(7u8, 5u8);
    let b = lookup_one(7u8) as u16;
    a +% b
}}
"#,
        lo_vals.join(", "),
        hi_vals.join(", ")
    );
    let mut prog = aun_front::compile_str(0, &src).expect("front #825");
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
    .expect("z80 #825");

    // Both tables must be 256-byte aligned and adjacent (+0x0100 apart).
    let lo_addr = out.symbols["GVRAM_Y_LO"];
    let hi_addr = out.symbols["GVRAM_Y_HI"];
    assert_eq!(lo_addr & 0xFF, 0, "GVRAM_Y_LO must be 256-byte aligned");
    assert_eq!(
        hi_addr,
        lo_addr + 0x0100,
        "paired #[align(256)] tables must sit on consecutive 256-byte pages"
    );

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
    let one_asm = slice_fn("lookup_one");
    let calc_asm = slice_fn("calc_gvram_addr");
    assert!(
        one_asm.contains("ld l, a")
            && one_asm.contains("ld h, >GVRAM_Y_LO")
            && !one_asm.contains("add hl, de"),
        "issue #825: lookup_one must use ld l, a; ld h, >GVRAM_Y_LO without add hl, de:\n{one_asm}"
    );
    assert!(
        calc_asm.contains("ld l, a")
            && calc_asm.contains("ld h, >GVRAM_Y_LO")
            && calc_asm.contains("inc h")
            && !calc_asm.contains("ld de, GVRAM_Y_")
            && !calc_asm.contains("0x80"),
        "issue #825: calc_gvram_addr must use ld h, >GVRAM_Y_LO + inc h with zero RAM spills:\n{calc_asm}"
    );

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["__aun_start"], 0, 500_000);
    let expected_addr = 0xC000u16 + 7 * 80 + 5;
    let expected_lo = (0xC000u16 + 7 * 80) & 0xFF;
    assert_eq!(cpu.hl(), expected_addr.wrapping_add(expected_lo));
}

#[test]
fn issue834_align256_lut_pair_no_ram_spill_and_rrca_carry_after_spill() {
    let src = r#"
#[align(256)]
const Y_LO: [u8; 200] = [
    0u8, 80u8, 160u8, 240u8, 64u8, 144u8, 224u8, 48u8, 128u8, 208u8,
    32u8, 112u8, 192u8, 16u8, 96u8, 176u8, 0u8, 80u8, 160u8, 240u8,
    64u8, 144u8, 224u8, 48u8, 128u8, 208u8, 32u8, 112u8, 192u8, 16u8,
    96u8, 176u8, 0u8, 80u8, 160u8, 240u8, 64u8, 144u8, 224u8, 48u8,
    128u8, 208u8, 32u8, 112u8, 192u8, 16u8, 96u8, 176u8, 0u8, 80u8,
    160u8, 240u8, 64u8, 144u8, 224u8, 48u8, 128u8, 208u8, 32u8, 112u8,
    192u8, 16u8, 96u8, 176u8, 0u8, 80u8, 160u8, 240u8, 64u8, 144u8,
    224u8, 48u8, 128u8, 208u8, 32u8, 112u8, 192u8, 16u8, 96u8, 176u8,
    0u8, 80u8, 160u8, 240u8, 64u8, 144u8, 224u8, 48u8, 128u8, 208u8,
    32u8, 112u8, 192u8, 16u8, 96u8, 176u8, 0u8, 80u8, 160u8, 240u8,
    64u8, 144u8, 224u8, 48u8, 128u8, 208u8, 32u8, 112u8, 192u8, 16u8,
    96u8, 176u8, 0u8, 80u8, 160u8, 240u8, 64u8, 144u8, 224u8, 48u8,
    128u8, 208u8, 32u8, 112u8, 192u8, 16u8, 96u8, 176u8, 0u8, 80u8,
    160u8, 240u8, 64u8, 144u8, 224u8, 48u8, 128u8, 208u8, 32u8, 112u8,
    192u8, 16u8, 96u8, 176u8, 0u8, 80u8, 160u8, 240u8, 64u8, 144u8,
    224u8, 48u8, 128u8, 208u8, 32u8, 112u8, 192u8, 16u8, 96u8, 176u8,
    0u8, 80u8, 160u8, 240u8, 64u8, 144u8, 224u8, 48u8, 128u8, 208u8,
    32u8, 112u8, 192u8, 16u8, 96u8, 176u8, 0u8, 80u8, 160u8, 240u8,
    64u8, 144u8, 224u8, 48u8, 128u8, 208u8, 32u8, 112u8, 192u8, 16u8,
    96u8, 176u8, 0u8, 80u8, 160u8, 240u8, 64u8, 144u8, 224u8, 48u8
];

#[align(256)]
const Y_HI: [u8; 200] = [
    0u8, 0u8, 0u8, 0u8, 1u8, 1u8, 1u8, 2u8, 2u8, 2u8,
    3u8, 3u8, 3u8, 4u8, 4u8, 4u8, 5u8, 5u8, 5u8, 5u8,
    6u8, 6u8, 6u8, 7u8, 7u8, 7u8, 8u8, 8u8, 8u8, 9u8,
    9u8, 9u8, 10u8, 10u8, 10u8, 10u8, 11u8, 11u8, 11u8, 12u8,
    12u8, 12u8, 13u8, 13u8, 13u8, 14u8, 14u8, 14u8, 15u8, 15u8,
    15u8, 15u8, 16u8, 16u8, 16u8, 17u8, 17u8, 17u8, 18u8, 18u8,
    18u8, 19u8, 19u8, 19u8, 20u8, 20u8, 20u8, 20u8, 21u8, 21u8,
    21u8, 22u8, 22u8, 22u8, 23u8, 23u8, 23u8, 24u8, 24u8, 24u8,
    25u8, 25u8, 25u8, 25u8, 26u8, 26u8, 26u8, 27u8, 27u8, 27u8,
    28u8, 28u8, 28u8, 29u8, 29u8, 29u8, 30u8, 30u8, 30u8, 30u8,
    31u8, 31u8, 31u8, 32u8, 32u8, 32u8, 33u8, 33u8, 33u8, 34u8,
    34u8, 34u8, 35u8, 35u8, 35u8, 35u8, 36u8, 36u8, 36u8, 37u8,
    37u8, 37u8, 38u8, 38u8, 38u8, 39u8, 39u8, 39u8, 40u8, 40u8,
    40u8, 40u8, 41u8, 41u8, 41u8, 42u8, 42u8, 42u8, 43u8, 43u8,
    43u8, 44u8, 44u8, 44u8, 45u8, 45u8, 45u8, 45u8, 46u8, 46u8,
    46u8, 47u8, 47u8, 47u8, 48u8, 48u8, 48u8, 49u8, 49u8, 49u8,
    50u8, 50u8, 50u8, 50u8, 51u8, 51u8, 51u8, 52u8, 52u8, 52u8,
    53u8, 53u8, 53u8, 54u8, 54u8, 54u8, 55u8, 55u8, 55u8, 55u8,
    56u8, 56u8, 56u8, 57u8, 57u8, 57u8, 58u8, 58u8, 58u8, 59u8,
    59u8, 59u8, 60u8, 60u8, 60u8, 60u8, 61u8, 61u8, 61u8, 62u8
];

static mut SINK_MASK: u8 = 0u8;

#[inline(never)]
pub fn gvram_off_lut(y: u8 in 0..=199, col: u8) -> u16 {
    let lo: u8 = Y_LO[y];
    let hi: u8 = Y_HI[y];
    (((hi as u16) << 8u16) | (lo as u16)) +% (col as u16)
}

#[inline(never)]
pub fn step_rot_wrap(mask0: u8, off0: u16, n: u8) -> u16 {
    let mut mask: u8 = mask0;
    let mut off: u16 = off0;
    for _i in 0u8..n {
        mask = (mask >> 1u8) | (mask << 7u8);
        SINK_MASK = mask;
        if (mask & 0x80u8) != 0u8 {
            off = off +% 1u16;
        }
    }
    off
}

pub fn main() -> u16 {
    let base = gvram_off_lut(4u8, 5u8);
    step_rot_wrap(0x01u8, base, 2u8)
}
"#;
    let mut prog = aun_front::compile_str(0, src).expect("front #834");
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
    .expect("z80 #834");

    let lut_asm = out
        .asm_listing
        .split("\ngvram_off_lut:\n")
        .nth(1)
        .unwrap()
        .split("\n\n")
        .next()
        .unwrap();
    assert!(
        !lut_asm.contains("__aun_ram") && lut_asm.contains("ld h, (hl)"),
        "issue #834: expected zero-spill aligned256 LUT pair assembly:\n{lut_asm}"
    );

    let rot_asm = out
        .asm_listing
        .split("\nstep_rot_wrap:\n")
        .nth(1)
        .unwrap()
        .split("\n\n")
        .next()
        .unwrap();
    assert!(
        (rot_asm.contains("rrca") || rot_asm.contains("rrc "))
            && !rot_asm.contains("and 0x80")
            && rot_asm.contains("jr nc"),
        "issue #834: expected rrca/rrc + jr nc without `and 0x80`:\n{rot_asm}"
    );

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["__aun_start"], 0, 100_000);
    // y=4 -> 320, col=5 -> 325; mask=0x01 -> rrca -> 0x80 (wrap +1 -> 326) -> rrca -> 0x40 (no wrap)
    assert_eq!(cpu.hl(), 326);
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
fn z80_e2e_issue286_align_on_immutable_rom_table_emits_bndry() {
    let src = r#"
        #[align(256)]
        #[export("_QSQ_LO0")]
        pub static QSQ_LUT: [u8; 16] = [
            0u8, 1u8, 4u8, 9u8, 16u8, 25u8, 36u8, 49u8,
            64u8, 81u8, 100u8, 121u8, 144u8, 169u8, 196u8, 225u8,
        ];

        pub fn main() -> u8 {
            QSQ_LUT[5]
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front compile #286");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("z80 compile #286");
    let addr = *out
        .symbols
        .get("_QSQ_LO0")
        .or_else(|| out.symbols.get("QSQ_LUT"))
        .expect("QSQ_LUT symbol must exist");
    assert_eq!(
        addr & 0xFF,
        0,
        "issue #286: #[align(256)] ROM table must resolve to 256-byte boundary, got 0x{addr:04X}\n{}",
        out.asm_listing
    );
    assert!(
        out.asm_listing.contains(".bndry 256"),
        "issue #286: Zilog listing must emit `.bndry 256`:\n{}",
        out.asm_listing
    );
}
