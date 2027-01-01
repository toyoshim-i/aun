//! Block copies and fills with `ldir` / `ldi`.

use super::*;

#[test]
fn z80_e2e_issue422_hud_put_str_ldir_no_ram_spills() {
    let src = r#"
        static mut LINE: [u8; 40] = [0x20u8; 40];
        static mut LINE_FIXED: [u8; 40] @ 0xF100u16;

        #[inline(never)]
        fn hud_put_str(pos: u8, s: &const [u8]) {
            let mut p: u8 = pos;
            let mut i: u8 = 0u8;
            while (i as u16) < s.len() {
                LINE[p] = s[i];
                p = p +% 1u8;
                i = i +% 1u8;
            }
        }

        #[inline(never)]
        fn hud_put_str_fixed(pos: u8, s: &const [u8]) {
            let mut p: u8 = pos;
            let mut i: u8 = 0u8;
            while (i as u16) < s.len() {
                LINE_FIXED[p] = s[i];
                p = p +% 1u8;
                i = i +% 1u8;
            }
        }

        pub fn main() -> u8 {
            hud_put_str(4u8, "HI!");
            hud_put_str(0u8, "");
            hud_put_str_fixed(4u8, "OK!");
            hud_put_str_fixed(0u8, "");
            LINE[4] +% LINE[5] +% LINE[6] +% LINE_FIXED[4] +% LINE_FIXED[5] +% LINE_FIXED[6]
        }
    "#;
    let mut prog = aun_front::compile_str(0, src).expect("front #422");
    prog.opt_goal = aun_ir::OptGoal::Size;
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("compile_z80 #422");

    let slice_fn = |name: &str| {
        let marker = format!("{name}:\n");
        out.asm_listing
            .split(&marker)
            .nth(1)
            .unwrap_or_else(|| panic!("missing {name} asm in:\n{}", out.asm_listing))
            .split("\n\n")
            .next()
            .unwrap()
    };

    let reloc_asm = slice_fn("hud_put_str");
    assert!(
        reloc_asm.contains("ldir"),
        "expected #422 hud_put_str to use ldir:\n{reloc_asm}"
    );
    assert!(
        !reloc_asm.contains("(__aun_ram"),
        "expected #422 hud_put_str to have zero RAM arg spills:\n{reloc_asm}"
    );

    let fixed_asm = slice_fn("hud_put_str_fixed");
    assert!(
        fixed_asm.contains("ldir") && fixed_asm.contains("ld h, 0xF1"),
        "expected #422 page-aligned hud_put_str_fixed to fold 0xF100+a via ld h, 0xF1 + ldir:\n{fixed_asm}"
    );
    assert!(
        !fixed_asm.contains("(__aun_ram") && !fixed_asm.contains("add hl, de"),
        "expected #422 hud_put_str_fixed to have zero RAM spills and no add hl, de:\n{fixed_asm}"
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
        assert!(cpu.steps < 50_000, "Z80 timeout on #422");
        cpu.step(&mut hal);
    }
    let expected = b'H'
        .wrapping_add(b'I')
        .wrapping_add(b'!')
        .wrapping_add(b'O')
        .wrapping_add(b'K')
        .wrapping_add(b'!');
    assert_eq!(
        cpu.a, expected,
        "hud_put_str result mismatch (#422):\n{reloc_asm}\n---\n{fixed_asm}"
    );
}

#[test]
fn issue787_vshift_runtime_stride_ldi_run_keeps_stride_and_cursors_in_regs() {
    let src = r#"
static mut BUF: [u8; 512] = [0u8; 512];

#[inline(never)]
pub fn vshift(d0: u16, w: u8 in 1..=8, h: u8, dir: i8) {
    let mut d: u16 = d0;
    let stride: u16 = if dir < 0i8 { 80u16 } else { 0u16 -% 80u16 };
    for _r in 1u8..h {
        let s: u16 = d +% stride;
        for i in 0u8..w {
            BUF[d +% (i as u16)] = BUF[s +% (i as u16)];
        }
        d = s;
    }
    for i in 0u8..w {
        BUF[d +% (i as u16)] = 0xFFu8;
    }
}

pub fn main() {
    // Fill 3 rows at 0, 80, 160 with distinct patterns (w=4)
    for i in 0u8..4u8 {
        BUF[i as u16] = 0x10u8 +% i;
        BUF[80u16 +% (i as u16)] = 0x20u8 +% i;
        BUF[160u16 +% (i as u16)] = 0x30u8 +% i;
    }
    // Shift up (dir = -1 -> stride = +80): row 0 <- row 1, row 1 <- row 2, row 2 <- 0xFF
    vshift(0u16, 4u8, 3u8, -1i8);
    // Shift down (dir = 1 -> stride = -80) on rows 3..5: row 5 <- row 4, row 4 <- row 3, row 3 <- 0xFF
    for i in 0u8..3u8 {
        BUF[240u16 +% (i as u16)] = 0x40u8 +% i;
        BUF[320u16 +% (i as u16)] = 0x50u8 +% i;
        BUF[400u16 +% (i as u16)] = 0x60u8 +% i;
    }
    vshift(400u16, 3u8, 3u8, 1i8);
}
"#;
    let prog = aun_front::compile_str(0, src).expect("front #787");
    let out = aun_z80::compile_z80_with_options(
        &prog,
        &[],
        CompileOptions {
            code_origin: 0x0100,
            ram_base: 0xC000,
            ..CompileOptions::release()
        },
    )
    .expect("z80 #787");
    let vshift_asm = out
        .asm_listing
        .split("\nmain:")
        .next()
        .unwrap_or(&out.asm_listing);
    assert!(
        vshift_asm.contains("add hl, bc\n    ex de, hl\n    add hl, bc\n    ex de, hl"),
        "issue #787: bounded ldi-run row loop must advance cursors in registers via bc = stride - w:\n{vshift_asm}"
    );
    assert!(
        !vshift_asm.contains("push hl") && !vshift_asm.contains("pop hl"),
        "issue #787: bounded ldi-run row loop must not push/pop cursors:\n{vshift_asm}"
    );
    assert!(
        !vshift_asm.contains("or a\n    jr z") && !vshift_asm.contains("add a, 0xFF"),
        "issue #787: final clear loop with w: u8 in 1..=8 must not keep a zero-trip guard:\n{vshift_asm}"
    );
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["__aun_start"], 0, 500_000);
    let buf = out.symbols["BUF"] as usize;
    assert_eq!(&cpu.ram[buf..buf + 4], &[0x20, 0x21, 0x22, 0x23]);
    assert_eq!(&cpu.ram[buf + 80..buf + 84], &[0x30, 0x31, 0x32, 0x33]);
    assert_eq!(&cpu.ram[buf + 160..buf + 164], &[0xFF, 0xFF, 0xFF, 0xFF]);
    assert_eq!(&cpu.ram[buf + 240..buf + 243], &[0xFF, 0xFF, 0xFF]);
    assert_eq!(&cpu.ram[buf + 320..buf + 323], &[0x40, 0x41, 0x42]);
    assert_eq!(&cpu.ram[buf + 400..buf + 403], &[0x50, 0x51, 0x52]);
}

#[test]
fn issue824_ram_and_ref_byte_copy_loops_lower_to_ldir() {
    let src = r#"
volatile static mut GVRAM_ALU: [u8; 16000] @ 0xC000;
static mut SRC: [u8; 32] = [0; 32];
static mut DST: [u8; 32] = [0; 32];

#[inline(never)]
pub fn copy_ram(d: u16, s: u16, w: u8) {
    for i in 0u8..w {
        DST[d +% (i as u16)] = SRC[s +% (i as u16)];
    }
}

#[inline(never)]
pub fn copy_refs(dst: &mut [u8; 32], src: &const [u8; 32], d: u16, s: u16, w: u8) {
    for i in 0u8..w {
        dst[d +% (i as u16)] = src[s +% (i as u16)];
    }
}

#[inline(never)]
pub fn copy_alu(d: u16, s: u16, w: u8) {
    for i in 0u8..w {
        GVRAM_ALU[d +% (i as u16)] = GVRAM_ALU[s +% (i as u16)];
    }
}

pub fn main() -> u8 {
    for i in 0u8..16u8 {
        SRC[i] = 0x10u8 +% i;
        GVRAM_ALU[i as u16] = 0xA0u8 +% i;
    }
    copy_ram(2u16, 1u16, 4u8);
    copy_ram(0u16, 0u16, 0u8);
    copy_refs(&mut DST, &SRC, 10u16, 5u16, 3u8);
    copy_alu(80u16, 2u16, 4u8);
    DST[2] +% DST[5] +% DST[10] +% DST[12] +% GVRAM_ALU[80] +% GVRAM_ALU[83]
}
"#;
    let mut prog = aun_front::compile_str(0, src).expect("front #824 ldir");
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
    .expect("z80 #824 ldir");
    let body = |lbl: &str| {
        let s = out.asm_listing.split(&format!("\n{lbl}:\n")).nth(1)?;
        s.split("\n\n").next()
    };
    for name in ["copy_ram", "copy_refs", "copy_alu"] {
        let fn_asm = body(name).unwrap_or_else(|| panic!("missing {name}:\n{}", out.asm_listing));
        let uses_ldir = fn_asm.contains("ldir")
            || fn_asm
                .lines()
                .filter_map(|l| l.trim().strip_prefix("jr "))
                .any(|t| {
                    t.contains("_tail")
                        && body(t).is_some_and(|b| b.contains("ldir") && !b.contains("djnz"))
                });
        assert!(
            uses_ldir && !fn_asm.contains("djnz"),
            "issue #824: {name} must lower to ldir instead of scalar djnz loop:\n{fn_asm}"
        );
    }
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["__aun_start"], 0, 500_000);
    let ret = cpu.a;
    // DST[2]=0x11, DST[5]=0x14, DST[10]=0x15, DST[12]=0x17, ALU[80]=0xA2, ALU[83]=0xA5
    let expected = 0x11u8
        .wrapping_add(0x14)
        .wrapping_add(0x15)
        .wrapping_add(0x17)
        .wrapping_add(0xA2)
        .wrapping_add(0xA5);
    assert_eq!(ret, expected);
    assert_eq!(
        &cpu.ram[0xC000 + 80..0xC000 + 84],
        &[0xA2, 0xA3, 0xA4, 0xA5]
    );
}

#[test]
fn issue824_strided_2d_blit_lowers_to_unrolled_ldi_with_bc_stride() {
    let src = r#"
volatile static mut GVRAM_ALU: [u8; 16000] @ 0xC000;
static mut SAVE_BUF: [u8; 32] = [0; 32];

#[inline(never)]
pub fn blit_2x5_save(src0: u16, dst0: u16) {
    let mut src: u16 = src0;
    let mut dst: u16 = dst0;
    for _r in 0u8..5u8 {
        SAVE_BUF[dst] = GVRAM_ALU[src];
        SAVE_BUF[dst +% 1u16] = GVRAM_ALU[src +% 1u16];
        src = src +% 80u16;
        dst = dst +% 2u16;
    }
}

#[inline(never)]
pub fn blit_2x5_restore(src0: u16, dst0: u16) {
    let mut src: u16 = src0;
    let mut dst: u16 = dst0;
    for _r in 0u8..5u8 {
        GVRAM_ALU[dst] = SAVE_BUF[src];
        GVRAM_ALU[dst +% 1u16] = SAVE_BUF[src +% 1u16];
        dst = dst +% 80u16;
        src = src +% 2u16;
    }
}

#[inline(never)]
pub fn blit_3x_vram(src0: u16, dst0: u16, h: u8) {
    let mut src: u16 = src0;
    let mut dst: u16 = dst0;
    for _r in 0u8..h {
        GVRAM_ALU[dst] = GVRAM_ALU[src];
        GVRAM_ALU[dst +% 1u16] = GVRAM_ALU[src +% 1u16];
        GVRAM_ALU[dst +% 2u16] = GVRAM_ALU[src +% 2u16];
        src = src +% 80u16;
        dst = dst +% 80u16;
    }
}

pub fn main() {
    for r in 0u8..5u8 {
        let row = (r as u16) * 80u16;
        GVRAM_ALU[row +% 4u16] = 0x10u8 +% r;
        GVRAM_ALU[row +% 5u16] = 0x20u8 +% r;
        GVRAM_ALU[row +% 6u16] = 0x30u8 +% r;
    }
    blit_2x5_save(4u16, 0u16);
    blit_2x5_restore(0u16, 20u16);
    blit_3x_vram(4u16, 40u16, 3u8);
    blit_3x_vram(4u16, 50u16, 0u8);
}
"#;
    for goal in [aun_ir::OptGoal::Size, aun_ir::OptGoal::Speed] {
        let mut prog = aun_front::compile_str(0, src).expect("front #824 strided ldi");
        prog.opt_goal = goal;
        let out = aun_z80::compile_z80_with_options(
            &prog,
            &[],
            CompileOptions {
                code_origin: 0x0100,
                ram_base: 0x8000,
                ..CompileOptions::release()
            },
        )
        .expect("z80 #824 strided ldi");

        let slice_fn = |name: &str| {
            let marker = format!("\n{name}:\n");
            out.asm_listing
                .split(&marker)
                .nth(1)
                .unwrap_or_else(|| panic!("missing {name} ({goal:?}):\n{}", out.asm_listing))
                .split("\n\n")
                .next()
                .unwrap()
        };
        let save_asm = slice_fn("blit_2x5_save");
        let restore_asm = slice_fn("blit_2x5_restore");
        let vram_asm = slice_fn("blit_3x_vram");

        assert!(
            save_asm.contains("ld bc, 0x0050")
                && save_asm.contains("ldi")
                && save_asm.contains("add hl, bc")
                && !save_asm.contains("push ix")
                && !save_asm.contains("push iy"),
            "issue #824 ({goal:?}): blit_2x5_save must use ld bc, 80 + ldi + add hl, bc without IX/IY:\n{save_asm}"
        );
        if goal == aun_ir::OptGoal::Speed {
            assert!(
                !save_asm.contains("jr nz") && !save_asm.contains("ld a, 0x05"),
                "issue #824 (Speed): blit_2x5_save should fully unroll without dead ld a, 5:\n{save_asm}"
            );
        } else {
            assert!(
                save_asm.contains("dec a") && save_asm.contains("jr nz"),
                "issue #824 (Size): blit_2x5_save should use compact dec a; jr nz loop:\n{save_asm}"
            );
        }
        assert!(
            restore_asm.contains("ld bc, 0x0050")
                && restore_asm.contains("ldi")
                && restore_asm.contains("ex de, hl")
                && restore_asm.contains("add hl, bc")
                && !restore_asm.contains("push ix"),
            "issue #824 ({goal:?}): blit_2x5_restore must use unrolled ldi + ex de, hl; add hl, bc:\n{restore_asm}"
        );
        assert!(
            vram_asm.contains("ld bc, 0x0050")
                && vram_asm.matches("ldi").count() >= 3
                && vram_asm.contains("dec a")
                && !vram_asm.contains("push ix"),
            "issue #824 ({goal:?}): blit_3x_vram must use 3x ldi + shared BC stride:\n{vram_asm}"
        );

        let mut cpu = Z80::new();
        let mut hal = MockHal::default();
        cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
            .copy_from_slice(&out.resident_bin);
        cpu.call(&mut hal, out.symbols["__aun_start"], 0, 500_000);
        for r in 0..5usize {
            let row = r * 80;
            assert_eq!(
                &cpu.ram[0xC000 + row + 20..0xC000 + row + 22],
                &[0x10 + r as u8, 0x20 + r as u8],
                "restore row {r} ({goal:?})"
            );
        }
        for r in 0..3usize {
            let row = r * 80;
            assert_eq!(
                &cpu.ram[0xC000 + row + 40..0xC000 + row + 43],
                &[0x10 + r as u8, 0x20 + r as u8, 0x30 + r as u8],
                "vram 3x row {r} ({goal:?})"
            );
        }
        assert_eq!(&cpu.ram[0xC000 + 50..0xC000 + 53], &[0, 0, 0]);
    }
}

#[test]
fn issue832_ldir_for_mixed_index_addr_mem_write_and_256b_copy() {
    let src = r#"
volatile static mut GVRAM_PLANE: [u8; 16000] @ 0xC000;

#[inline(never)]
pub fn save_rect(base: u16, dst: u16, w: u8, h: u8) {
    if w == 0u8 { return; }
    let mut row: u16 = base;
    let mut d: u16 = dst;
    for _r in 0u8..h {
        for x in 0u8..w {
            unsafe { mem_write_u8(d +% (x as u16), GVRAM_PLANE[row +% (x as u16)]); }
        }
        row = row +% 80u16;
        d = d +% (w as u16);
    }
}

#[inline(never)]
pub fn copy_256(src: u16, dst: u16) {
    for i in 0u16..256u16 {
        unsafe { mem_write_u8(dst +% i, mem_read_u8(src +% i)); }
    }
}

pub fn main() -> u8 {
    save_rect(0u16, 0x9000u16, 4u8, 2u8);
    copy_256(0x9000u16, 0x9100u16);
    unsafe { mem_read_u8(0x9105u16) }
}
"#;
    let mut prog = aun_front::compile_str(0, src).expect("front #832");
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
    .expect("z80 #832");

    let save_asm = out
        .asm_listing
        .split("\nsave_rect:\n")
        .nth(1)
        .unwrap()
        .split("\n\n")
        .next()
        .unwrap();
    assert!(
        save_asm.contains("ldir"),
        "issue #832: expected mixed IndexAddr + mem_write_u8 save_rect to lower to LDIR:\n{save_asm}"
    );

    let copy256_asm = out
        .asm_listing
        .split("\ncopy_256:\n")
        .nth(1)
        .unwrap()
        .split("\n\n")
        .next()
        .unwrap();
    assert!(
        copy256_asm.contains("ldir"),
        "issue #832: expected 0u16..256u16 copy_256 to lower to LDIR:\n{copy256_asm}"
    );

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    // Row 0 at 0xC000: 1, 2, 3, 4; Row 1 at 0xC050: 11, 12, 13, 14
    cpu.ram[0xC000..0xC004].copy_from_slice(&[1, 2, 3, 4]);
    cpu.ram[0xC050..0xC054].copy_from_slice(&[11, 12, 13, 14]);
    cpu.call(&mut hal, out.symbols["__aun_start"], 0, 500_000);
    assert_eq!(cpu.a, 12);
    assert_eq!(&cpu.ram[0x9100..0x9108], &[1, 2, 3, 4, 11, 12, 13, 14]);
}

#[test]
fn issue836_ldir_2d_rect_and_row_run_post_state_reuse() {
    let src = r#"
static mut VRAM: [u8; 320] @ 0xC000;
static mut BUF: [u8; 64] @ 0xD000;

#[inline(never)]
fn copy_rect_2d_ldir(gv_in: u16, buf_in: u16, w: u8, h: u8, is_restore: bool) -> u16 {
    if w == 0u8 || h == 0u8 {
        return if is_restore { buf_in } else { gv_in };
    }
    let mut src: u16 = if is_restore { buf_in } else { gv_in };
    let mut dst: u16 = if is_restore { gv_in } else { buf_in };
    let ss: u16 = if is_restore { w as u16 } else { 80u16 };
    let ds: u16 = if is_restore { 80u16 } else { w as u16 };
    unsafe {
        for _r in 0u8..h {
            for x in 0u8..w {
                mem_write_u8(dst +% (x as u16), mem_read_u8(src +% (x as u16)));
            }
            src = src +% ss;
            dst = dst +% ds;
        }
    }
    if is_restore { src } else { dst }
}

#[inline(never)]
fn blit_row_run_ldir(src_in: u16, dst_in: u16, cnt: u8) -> u16 {
    let mut src: u16 = src_in;
    let mut dst: u16 = dst_in;
    unsafe {
        for i in 0u8..cnt {
            mem_write_u8(dst +% (i as u16), mem_read_u8(src +% (i as u16)));
        }
        src = src +% (cnt as u16);
        dst = dst +% (cnt as u16);
    }
    src +% dst
}

pub fn main() -> u16 {
    for i in 0u8..4u8 {
        VRAM[i as u16] = 0x10u8 +% i;
        VRAM[80u16 +% (i as u16)] = 0x20u8 +% i;
        VRAM[160u16 +% (i as u16)] = 0x30u8 +% i;
    }
    let end_buf = copy_rect_2d_ldir(0xC000u16, 0xD000u16, 4u8, 3u8, false);
    // Restore to row 1 (offset 80 + 10)
    let end_src = copy_rect_2d_ldir(0xC00Au16, 0xD000u16, 4u8, 3u8, true);
    let run_sum = blit_row_run_ldir(0xD000u16, 0xC100u16, 4u8);
    end_buf +% end_src +% run_sum
}
"#;
    let mut prog = aun_front::compile_str(0, src).expect("front #836");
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
    .expect("z80 #836");

    let copy_asm = out
        .asm_listing
        .split("\ncopy_rect_2d_ldir:\n")
        .nth(1)
        .unwrap()
        .split("\n\n")
        .next()
        .unwrap();
    let run_asm = out
        .asm_listing
        .split("\nblit_row_run_ldir:\n")
        .nth(1)
        .unwrap()
        .split("\n\n")
        .next()
        .unwrap();

    // Check 2D rect loop: no dead pre-ldir `xor a`, keeps HL/DE/C live across `djnz`, uses `ld b, 0x00; ldir`.
    let loop_body = copy_asm
        .split("push bc\n    ld b, 0x00\n    ldir")
        .nth(1)
        .unwrap_or("")
        .split("djnz ")
        .next()
        .unwrap_or("");
    assert!(
        copy_asm.contains("push bc\n    ld b, 0x00\n    ldir")
            && !loop_body.contains("ld de, (__aun_ram")
            && !loop_body.contains("ld hl, (__aun_ram")
            && !loop_body.contains("xor a"),
        "issue #836: copy_rect_2d_ldir must keep HL/DE/C live across djnz without per-row src/dst reloads:\n{copy_asm}"
    );
    // Check row-run streaming: reuses post-LDIR HL/DE instead of reloading and adding cnt.
    assert!(
        run_asm.contains("ldir") && !run_asm.contains("add hl, de\n    ld (__aun_ram"),
        "issue #836: blit_row_run_ldir must reuse post-LDIR HL/DE:\n{run_asm}"
    );

    // Execute on Z80 emulator and verify exact memory & return value!
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["__aun_start"], 0, 500_000);
    // BUF should have the 3x4 saved rect:
    assert_eq!(
        &cpu.ram[0xD000..0xD00C],
        &[
            0x10, 0x11, 0x12, 0x13, 0x20, 0x21, 0x22, 0x23, 0x30, 0x31, 0x32, 0x33
        ]
    );
    // VRAM at 0xC00A, 0xC00A+80, 0xC00A+160 should have the restored 3x4 rect:
    assert_eq!(&cpu.ram[0xC00A..0xC00E], &[0x10, 0x11, 0x12, 0x13]);
    assert_eq!(
        &cpu.ram[0xC00A + 80..0xC00E + 80],
        &[0x20, 0x21, 0x22, 0x23]
    );
    assert_eq!(
        &cpu.ram[0xC00A + 160..0xC00E + 160],
        &[0x30, 0x31, 0x32, 0x33]
    );
    // blit_row_run_ldir copied 4 bytes from 0xD000 to 0xC100:
    assert_eq!(&cpu.ram[0xC100..0xC104], &[0x10, 0x11, 0x12, 0x13]);
    // Return value: end_buf (0xD00C) + end_src (0xD00C) + run_sum (0xD004 + 0xC104):
    let expected: u16 = 0xD00Cu16
        .wrapping_add(0xD00Cu16)
        .wrapping_add(0xD004u16.wrapping_add(0xC104u16));
    assert_eq!(cpu.hl(), expected, "return value mismatch");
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
fn issue862_1d_ldir_reuses_post_hl_de_and_drops_redundant_zero_guard() {
    let src = r#"
        static mut SRC_BUF: [u8; 32];
        static mut DST_BUF: [u8; 32];
        const CODES: [u8; 3] = [3u8, 2u8, 0u8];

        #[inline(never)]
        fn decode_runs(src0: u16, dst0: u16, codes: &const [u8]) -> u16 {
            let mut src: u16 = src0;
            let mut dst: u16 = dst0;
            let mut k: u8 = 0u8;
            while (k as u16) < (codes.len() as u16) {
                let cnt: u8 = codes[k as u16] & 0x0Fu8;
                if cnt == 0u8 {
                    break;
                }
                for i in 0u8..cnt {
                    unsafe {
                        mem_write_u8(dst +% (i as u16), mem_read_u8(src +% (i as u16)));
                    }
                }
                src = src +% (cnt as u16);
                dst = dst +% (cnt as u16);
                k = k +% 1u8;
            }
            dst
        }

        pub fn main() -> u8 {
            for i in 0u8..8u8 {
                SRC_BUF[i as u16] = i +% 10u8;
            }
            let _end: u16 = decode_runs(&SRC_BUF[0] as u16, &DST_BUF[0] as u16, &CODES);
            if DST_BUF[0] == 10u8 && DST_BUF[4] == 14u8 && DST_BUF[5] == 0u8 {
                1u8
            } else {
                0u8
            }
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front #862");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("compile #862");
    let dec_asm = out
        .asm_listing
        .split("\ndecode_runs:")
        .nth(1)
        .unwrap_or("")
        .split("\n\n")
        .next()
        .unwrap_or("");
    assert!(
        dec_asm.contains("\n    ldir\n"),
        "issue #862: decode_runs must lower to ldir:\n{dec_asm}"
    );
    // After `ldir`, `src += cnt` and `dst += cnt` must reuse post-`ldir` HL/DE without `add hl, de`.
    let after_ldir = dec_asm.split("\n    ldir\n").nth(1).unwrap_or("");
    assert!(
        !after_ldir.contains("add hl, de"),
        "issue #862: post-ldir ptr advances must reuse HL/DE instead of recomputing `add hl, de`:\n{dec_asm}"
    );
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["__aun_start"], 0, 100_000);
    assert_eq!(cpu.a, 1, "issue #862: Z80 VM execution must return 1");
}

#[test]
fn issue868_sldi_hoists_ld_bc_and_reloads_ld_c() {
    let src = r#"
        volatile static mut VRAM: [u8; 512] @ 0xD000;
        const TILE: [u8; 10] = [1u8, 2u8, 3u8, 4u8, 5u8, 6u8, 7u8, 8u8, 9u8, 10u8];

        #[inline(never)]
        fn blit_2x_rows(src0: u16, dst0: u16, rows: u8) {
            let mut src: u16 = src0;
            let mut dst: u16 = dst0;
            for _r in 0u8..rows {
                unsafe {
                    mem_write_u8(dst, mem_read_u8(src));
                    mem_write_u8(dst +% 1u16, mem_read_u8(src +% 1u16));
                }
                src = src +% 2u16;
                dst = dst +% 80u16;
            }
        }

        pub fn main() -> u8 {
            blit_2x_rows(&TILE[0] as u16, 0xD000u16, 4u8);
            if VRAM[0] == 1u8
                && VRAM[1] == 2u8
                && VRAM[80] == 3u8
                && VRAM[81] == 4u8
                && VRAM[240] == 7u8
                && VRAM[241] == 8u8
            {
                1u8
            } else {
                0u8
            }
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front #868");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("compile #868");
    let blit_asm = out
        .asm_listing
        .split("\nblit_2x_rows:")
        .nth(1)
        .unwrap_or("")
        .split("\n\n")
        .next()
        .unwrap_or("");
    assert!(
        blit_asm.contains("ld bc, 0x0050\n__aun_sldi_") && blit_asm.contains("\n    ld c, 0x50\n"),
        "issue #868: __aun_sldi_* must hoist ld bc, 0x0050 before loop and reload ld c, 0x50 inside:\n{blit_asm}"
    );
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["__aun_start"], 0, 50_000);
    assert_eq!(cpu.a, 1, "issue #868: Z80 VM execution must return 1");
}

#[test]
fn issue869_post_ldir_reuses_hl_de_with_stack_pushed_dst() {
    let src = r#"
        static mut SRC_BUF: [u8; 32];
        static mut DST_BUF: [u8; 32];
        const RUNS: [u8; 4] = [1u8, 3u8, 2u8, 2u8]; // (skip, len) pairs

        #[inline(never)]
        fn blit_runs(src0: u16, dst0: u16, count: u8) -> u16 {
            let mut src: u16 = src0;
            let mut dst: u16 = dst0;
            let mut k: u8 = 0u8;
            while k < count {
                let skip: u8 = RUNS[(k << 1u8) as u16];
                let len: u8 = RUNS[((k << 1u8) +% 1u8) as u16];
                if len != 0u8 {
                    let cur_dst: u16 = dst +% (skip as u16);
                    for i in 0u8..len {
                        unsafe {
                            mem_write_u8(cur_dst +% (i as u16), mem_read_u8(src +% (i as u16)));
                        }
                    }
                    dst = cur_dst +% (len as u16);
                    src = src +% (len as u16);
                }
                k = k +% 1u8;
            }
            dst
        }

        pub fn main() -> u8 {
            for i in 0u8..8u8 {
                SRC_BUF[i as u16] = i +% 0x20u8;
            }
            let _end: u16 = blit_runs(&SRC_BUF[0] as u16, &DST_BUF[0] as u16, 2u8);
            if DST_BUF[0] == 0u8
                && DST_BUF[1] == 0x20u8
                && DST_BUF[3] == 0x22u8
                && DST_BUF[4] == 0u8
                && DST_BUF[6] == 0x23u8
                && DST_BUF[7] == 0x24u8
            {
                1u8
            } else {
                0u8
            }
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front #869");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("compile #869");
    let blit_asm = out
        .asm_listing
        .split("\nblit_runs:")
        .nth(1)
        .unwrap_or("")
        .split("\n\n")
        .next()
        .unwrap_or("");
    assert!(
        blit_asm.contains("\n    ldir\n"),
        "issue #869: blit_runs must lower to ldir:\n{blit_asm}"
    );
    let after_ldir = blit_asm.split("\n    ldir\n").nth(1).unwrap_or("");
    assert!(
        !after_ldir.contains("add hl, de") && after_ldir.matches("pop hl").count() <= 2,
        "issue #869: post-ldir must reuse HL/DE without add hl, de:\n{blit_asm}"
    );
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["__aun_start"], 0, 100_000);
    assert_eq!(cpu.a, 1, "issue #869: Z80 VM execution must return 1");
}

#[test]
fn issue873_unroll_ldi8_slide_and_2d_ldir_8bit_stride() {
    let src = r#"
        static mut SRC: [u8; 256] = [0u8; 256];
        static mut DST: [u8; 256] = [0u8; 256];
        static mut SCR: [u8; 320] = [0u8; 320];

        #[inline(never)]
        #[hot]
        fn copy_256() {
            for i in 0u16..256u16 {
                DST[i] = SRC[i];
            }
        }

        #[inline(never)]
        fn copy_bytes_unroll(n: u8) {
            #[unroll(100%)]
            for i in 0u8..n {
                DST[i as u16] = SRC[i as u16];
            }
        }

        #[inline(never)]
        fn copy_rect_bounded(d_in: u16, s_in: u16, w: u8, h: u8) {
            if w == 0u8 || w > 80u8 || h == 0u8 {
                return;
            }
            let mut d = d_in;
            let mut s = s_in;
            let ss: u16 = w as u16;
            unsafe {
                for _y in 0u8..h {
                    for x in 0u8..w {
                        mem_write_u8(d +% (x as u16), mem_read_u8(s +% (x as u16)));
                    }
                    d = d +% 80u16;
                    s = s +% ss;
                }
            }
        }

        pub fn main() -> u8 {
            for i in 0u16..256u16 {
                SRC[i] = (i as u8) ^ 0x5Au8;
                DST[i] = 0u8;
            }
            copy_256();
            if DST[0] != 0x5Au8 || DST[255] != (255u8 ^ 0x5Au8) {
                return 0u8;
            }
            for i in 0u16..256u16 {
                DST[i] = 0u8;
            }
            copy_bytes_unroll(19u8);
            if DST[0] != 0x5Au8 || DST[18] != (18u8 ^ 0x5Au8) || DST[19] != 0u8 {
                return 0u8;
            }
            copy_rect_bounded(addr_of(SCR), addr_of(SRC), 5u8, 3u8);
            if SCR[0] != 0x5Au8 || SCR[80] != (5u8 ^ 0x5Au8) || SCR[164] != (14u8 ^ 0x5Au8) {
                return 0u8;
            }
            1u8
        }
    "#;
    let mut prog = aun_front::compile_str(0, src).expect("front #873");
    prog.opt_goal = aun_ir::OptGoal::Size;
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("compile #873");
    let c256_asm = out
        .asm_listing
        .split("\ncopy_256:")
        .nth(1)
        .unwrap_or("")
        .split("\n\n")
        .next()
        .unwrap_or("");
    let cbytes_asm = out
        .asm_listing
        .split("\ncopy_bytes_unroll:")
        .nth(1)
        .unwrap_or("")
        .split("\n\n")
        .next()
        .unwrap_or("");
    let crect_asm = out
        .asm_listing
        .split("\ncopy_rect_bounded:")
        .nth(1)
        .unwrap_or("")
        .split("\n\n")
        .next()
        .unwrap_or("");
    assert!(
        c256_asm.contains("jp pe,") && !c256_asm.contains("ldir"),
        "issue #873: copy_256 under #[hot] must emit 8x ldi + jp pe loop:\n{c256_asm}"
    );
    assert!(
        cbytes_asm.contains("jp (iy)")
            && cbytes_asm.contains("jp pe,")
            && !cbytes_asm.contains("ldir"),
        "issue #873: copy_bytes_unroll with #[unroll(100%)] must emit jp (iy) 8x ldi slide:\n{cbytes_asm}"
    );
    assert!(
        (crect_asm.contains("ld c, a") && crect_asm.contains("add hl, bc"))
            || (crect_asm.matches("sbc a, a").count() == 1
                && !crect_asm
                    .split("_bb7:")
                    .nth(1)
                    .unwrap_or("")
                    .contains("sub ")),
        "issue #873: copy_rect_bounded must keep 80-w in A or compute it before the loop:\n{crect_asm}"
    );
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["__aun_start"], 0, 200_000);
    assert_eq!(cpu.a, 1, "issue #873: Z80 VM execution must return 1");
}

#[test]
fn issue881_hot_and_unroll_preserve_ldi8_and_djnz_loops() {
    let src = r#"
        static mut SRC: [u8; 256] = [0u8; 256];
        static mut DST: [u8; 256] = [0u8; 256];
        volatile static mut GVRAM: [u8; 64] @ 0xC000;

        #[inline(never)]
        fn copy_256_unroll90() {
            #[unroll(90%)]
            for i in 0u16..256u16 {
                DST[i] = SRC[i];
            }
        }

        #[inline(never)]
        #[hot]
        fn fill_gauge_hot(full: u8) {
            for x in 0u8..full {
                GVRAM[x as u16] = 0xFFu8;
            }
        }

        pub fn main() -> u8 {
            for i in 0u16..256u16 {
                SRC[i] = i as u8;
            }
            copy_256_unroll90();
            fill_gauge_hot(8u8);
            if DST[0] == 0u8 && DST[255] == 255u8 && GVRAM[7] == 0xFFu8 {
                1u8
            } else {
                0u8
            }
        }
    "#;
    let mut prog = aun_front::compile_str(0, src).expect("front #881");
    prog.opt_goal = aun_ir::OptGoal::Size;
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("compile #881");
    let copy_asm = out
        .asm_listing
        .split("\ncopy_256_unroll90:")
        .nth(1)
        .unwrap_or("")
        .split("\n\n")
        .next()
        .unwrap_or("");
    let fill_asm = out
        .asm_listing
        .split("\nfill_gauge_hot:")
        .nth(1)
        .unwrap_or("")
        .split("\n\n")
        .next()
        .unwrap_or("");
    assert!(
        copy_asm.contains("jp pe,") && !copy_asm.contains("push hl"),
        "issue #881: #[unroll(90%)] on 256B copy must emit 8x ldi + jp pe, not 4x scalar unroll:\n{copy_asm}"
    );
    assert!(
        fill_asm.matches("ld (hl), 0xFF").count() == 1 && !fill_asm.contains("ld (ix + 1)"),
        "issue #881: #[hot] runtime volatile fill must keep single-step loop, not 2x scalar unroll:\n{fill_asm}"
    );
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["__aun_start"], 0, 200_000);
    assert_eq!(cpu.a, 1, "issue #881: Z80 VM execution must return 1");
}

#[test]
fn issue884_unrolled_strided_ldi_ld_c_and_c000_fold() {
    let src = r#"
        static mut BUF: [u8; 16] = [0u8; 16];
        volatile static mut GVRAM: [u8; 512] @ 0xC000;

        #[inline(never)]
        #[hot]
        fn restore_2x5(gv_off: u16) {
            let mut s: u16 = addr_of(BUF);
            let mut d: u16 = 0xC000u16 +% gv_off;
            unsafe {
                for _r in 0u8..5u8 {
                    mem_write_u8(d, mem_read_u8(s));
                    mem_write_u8(d +% 1u16, mem_read_u8(s +% 1u16));
                    s = s +% 2u16;
                    d = d +% 80u16;
                }
            }
        }

        pub fn main() -> u8 {
            for i in 0u8..10u8 {
                BUF[i as u16] = i +% 0x10u8;
            }
            restore_2x5(4u16);
            if GVRAM[4] == 0x10u8 && GVRAM[5] == 0x11u8 && GVRAM[324u16] == 0x18u8 && GVRAM[325u16] == 0x19u8 {
                1u8
            } else {
                0u8
            }
        }
    "#;
    let mut prog = aun_front::compile_str(0, src).expect("front #884");
    prog.opt_goal = aun_ir::OptGoal::Size;
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("compile #884");
    let fn_asm = out
        .asm_listing
        .split("\nrestore_2x5:")
        .nth(1)
        .unwrap_or("")
        .split("\n\n")
        .next()
        .unwrap_or("");
    assert_eq!(
        fn_asm.matches("ld bc, 0x0050").count(),
        1,
        "issue #884: unrolled 5-row strided ldi must emit `ld bc, 0x0050` once and `ld c, 0x50` on subsequent rows:\n{fn_asm}"
    );
    assert!(
        fn_asm.matches("ld c, 0x50").count() >= 3,
        "issue #884: subsequent rows must reload only `ld c, 0x50`:\n{fn_asm}"
    );
    assert!(
        !fn_asm.contains("ld de, 0xC000") && fn_asm.contains("add a, 0xC0"),
        "issue #884: +0xC000 before strided ldi must fold to `ld a, h; add a, 0xC0; ld h, a`:\n{fn_asm}"
    );
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["__aun_start"], 0, 50_000);
    assert_eq!(cpu.a, 1, "issue #884: Z80 VM execution must return 1");
}

#[test]
fn issue885_hot_2d_ldir_and_bounded_run_use_ldi8_slide() {
    let src = r#"
        static mut SRC_BUF: [u8; 64] = [0u8; 64];
        static mut DST_BUF: [u8; 64] = [0u8; 64];
        static mut CMDS: [u8; 4] = [0u8; 4];

        #[hot]
        #[inline(never)]
        pub fn copy_rect_2d(d_in: u16, s_in: u16, w: u8, h: u8, stride: u16) {
            if w == 0u8 || h == 0u8 {
                return;
            }
            let mut d = d_in;
            let mut s = s_in;
            let ss: u16 = w as u16;
            unsafe {
                for _row in 0u8..h {
                    for x in 0u8..w {
                        mem_write_u8(d +% (x as u16), mem_read_u8(s +% (x as u16)));
                    }
                    d = d +% stride;
                    s = s +% ss;
                }
            }
        }

        #[hot]
        #[inline(never)]
        pub fn copy_rect_2d_unroll(d_in: u16, s_in: u16, w: u8, h: u8, stride: u16) {
            if w == 0u8 || h == 0u8 {
                return;
            }
            let mut d = d_in;
            let mut s = s_in;
            let ss: u16 = w as u16;
            unsafe {
                #[unroll(100%)]
                for _row in 0u8..h {
                    for x in 0u8..w {
                        mem_write_u8(d +% (x as u16), mem_read_u8(s +% (x as u16)));
                    }
                    d = d +% stride;
                    s = s +% ss;
                }
            }
        }

        #[hot]
        #[inline(never)]
        pub fn blit_runs(dst_in: &mut [u8; 64], src_in: &[u8; 64], cmds: &[u8; 4], n: u8) {
            let mut d_off: u8 = 0u8;
            let mut s_off: u8 = 0u8;
            let mut i: u8 = 0u8;
            while i < n {
                let code: u8 = cmds[i];
                i = i +% 1u8;
                let cnt: u8 = code & 0x0Fu8;
                if cnt != 0u8 {
                    for k in 0u8..cnt {
                        dst_in[d_off +% k] = src_in[s_off +% k];
                    }
                    d_off = d_off +% cnt;
                    s_off = s_off +% cnt;
                }
            }
        }

        pub fn main() -> u8 {
            for i in 0u8..32u8 {
                SRC_BUF[i] = i +% 1u8;
                DST_BUF[i] = 0u8;
            }
            copy_rect_2d(addr_of(DST_BUF), addr_of(SRC_BUF), 5u8, 3u8, 8u16);
            let ok1 = DST_BUF[0] == 1u8
                && DST_BUF[4] == 5u8
                && DST_BUF[5] == 0u8
                && DST_BUF[8] == 6u8
                && DST_BUF[12] == 10u8
                && DST_BUF[16] == 11u8
                && DST_BUF[20] == 15u8;

            for i in 0u8..32u8 {
                DST_BUF[i] = 0u8;
            }
            copy_rect_2d_unroll(addr_of(DST_BUF), addr_of(SRC_BUF), 5u8, 3u8, 8u16);
            let ok1b = DST_BUF[0] == 1u8
                && DST_BUF[4] == 5u8
                && DST_BUF[5] == 0u8
                && DST_BUF[8] == 6u8
                && DST_BUF[12] == 10u8
                && DST_BUF[16] == 11u8
                && DST_BUF[20] == 15u8;

            for i in 0u8..32u8 {
                DST_BUF[i] = 0u8;
            }
            CMDS[0] = 0x13u8; // cnt = 3
            CMDS[1] = 0x20u8; // cnt = 0 (skip)
            CMDS[2] = 0x3Au8; // cnt = 10
            blit_runs(&mut DST_BUF, &SRC_BUF, &CMDS, 3u8);
            let ok2 = DST_BUF[0] == 1u8
                && DST_BUF[2] == 3u8
                && DST_BUF[3] == 4u8
                && DST_BUF[12] == 13u8
                && DST_BUF[13] == 0u8;

            if ok1 && ok1b && ok2 { 1u8 } else { 0u8 }
        }
    "#;
    let mut prog = aun_front::compile_str(0, src).expect("front #885");
    prog.opt_goal = aun_ir::OptGoal::Size;
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("compile #885");
    assert!(
        out.stack_analysis.max_stack_bytes.is_some(),
        "issue #885: stack depth must remain statically proven with __aun_ldi8_:\n{:?}",
        out.stack_analysis
    );
    let rect_asm = out
        .asm_listing
        .split("\ncopy_rect_2d:")
        .nth(1)
        .unwrap_or("")
        .split("\n\n")
        .next()
        .unwrap_or("");
    assert!(
        rect_asm.contains("    ldir") && !rect_asm.contains("__aun_ldi8_"),
        "issue #885: plain #[hot] dynamic-width copy_rect_2d without #[unroll] must keep compact ldir:\n{rect_asm}"
    );
    let rect_unroll_asm = out
        .asm_listing
        .split("\ncopy_rect_2d_unroll:")
        .nth(1)
        .unwrap_or("")
        .split("\n\n")
        .next()
        .unwrap_or("");
    assert!(
        rect_unroll_asm.contains("__aun_ldi8_2d_")
            && rect_unroll_asm.contains("jp (iy)")
            && !rect_unroll_asm.contains("    ldir"),
        "issue #885: #[unroll] 2D copy_rect_2d_unroll must hoist IY and lower inner ldir to 8x ldi slide:\n{rect_unroll_asm}"
    );
    let blit_asm = out
        .asm_listing
        .split("\nblit_runs:")
        .nth(1)
        .unwrap_or("")
        .split("\n\n")
        .next()
        .unwrap_or("");
    assert!(
        blit_asm.contains("    ldir") && !blit_asm.contains("__aun_ldi8_"),
        "issue #885: outer-loop 1..=15 blit_runs must keep ldir instead of 131T Duff's device:\n{blit_asm}"
    );
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["__aun_start"], 0, 100_000);
    assert_eq!(cpu.a, 1, "issue #885: Z80 VM execution must return 1");
}

#[test]
fn issue892_strided_ldi_recognizes_u8_indexed_static_array_src() {
    let src = r#"
        static mut S_FDD_SEC_BUF: [u8; 64] = [0u8; 64];
        static mut GVRAM_ALU: [u8; 512] = [0u8; 512];

        #[inline(never)]
        pub fn draw_bit_orb(gv_in: u16, src_in: u8, rows: u8) {
            if rows == 0u8 {
                return;
            }
            let mut gv = gv_in;
            let mut src_i = src_in;
            for _r in 0u8..rows {
                GVRAM_ALU[gv] = S_FDD_SEC_BUF[src_i];
                GVRAM_ALU[gv +% 1u16] = S_FDD_SEC_BUF[src_i +% 1u8];
                GVRAM_ALU[gv +% 2u16] = S_FDD_SEC_BUF[src_i +% 2u8];
                src_i = src_i +% 3u8;
                gv = gv +% 80u16;
            }
        }

        pub fn main() -> u8 {
            for i in 0u8..16u8 {
                S_FDD_SEC_BUF[i] = i +% 1u8;
            }
            draw_bit_orb(10u16, 3u8, 3u8);
            let ok = GVRAM_ALU[10] == 4u8
                && GVRAM_ALU[11] == 5u8
                && GVRAM_ALU[12] == 6u8
                && GVRAM_ALU[90] == 7u8
                && GVRAM_ALU[92] == 9u8
                && GVRAM_ALU[170] == 10u8
                && GVRAM_ALU[172] == 12u8;
            if ok { 1u8 } else { 0u8 }
        }
    "#;
    let mut prog = aun_front::compile_str(0, src).expect("front #892");
    prog.opt_goal = aun_ir::OptGoal::Size;
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("compile #892");
    let fn_asm = out
        .asm_listing
        .split("\ndraw_bit_orb:")
        .nth(1)
        .unwrap_or("")
        .split("\n\n")
        .next()
        .unwrap_or("");
    assert!(
        fn_asm.contains("__aun_sldi_") && fn_asm.contains("ldi\n    ldi\n    ldi"),
        "issue #892: draw_bit_orb must lower GVRAM_ALU[gv+0..3] = S_FDD_SEC_BUF[src_u8+0..3] to strided LDI:\n{fn_asm}"
    );
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["__aun_start"], 0, 50_000);
    assert_eq!(cpu.a, 1, "issue #892: Z80 VM execution must return 1");
}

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
