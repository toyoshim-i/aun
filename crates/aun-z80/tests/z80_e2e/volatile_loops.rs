//! Loops over volatile memory.

use super::*;

#[test]
fn issue690_volatile_store_loops_use_hl_and_continue_across_rows() {
    let p = aun_front::compile_str(
        0,
        r#"
        #[export("_g_level")]
        static mut G_LEVEL: u8 = 0u8;

        target demo : z80 {
            bank_group HighWindow @ 0xC000..0xFFFF {
                bank HighMainRam @ 0xC000..0xFFFF;
                bank VramAlu @ 0xC000..0xFFFF requires di;
                default HighMainRam;
                switch(to) {
                    HighMainRam => { io_out(0xF1, _g_level); }
                    VramAlu => { io_out(0xF1, 0x80); }
                }
            }
            interrupt_controller Int {
                disable => asm!("di");
                enable  => asm!("ei");
            }
        }

        #[space(VramAlu)] volatile static mut GA: [u8; 320] @ 0xC000;

        #[inline(never)]
        pub fn fill_vol() {
            with bank(VramAlu) {
                for i in 0u16..320u16 {
                    GA[i] = 0xFFu8;
                }
            }
        }

        #[inline(never)]
        pub fn fill_vol_rows() {
            with bank(VramAlu) {
                let mut o: u16 = 0u16;
                for _r in 0u8..4u8 {
                    for c in 0u8..80u8 {
                        GA[o +% (c as u16)] = 0xA5u8;
                    }
                    o = o +% 80u16;
                }
            }
        }

        #[export("_main")]
        pub fn main() {
            fill_vol();
            fill_vol_rows();
        }
    "#,
    )
    .unwrap();
    let out = aun_z80::compile_z80_with_options(&p, &[], CompileOptions::release()).unwrap();
    let asm = &out.asm_listing;
    for (name, next_lbl) in [
        ("fill_vol", "\nfill_vol_rows:"),
        ("fill_vol_rows", "\n_main:"),
    ] {
        let lbl = format!("{name}:");
        let start = asm.find(&lbl).unwrap_or_else(|| panic!("missing {name}"));
        let end = asm[start..].find(next_lbl).map_or(asm.len(), |o| start + o);
        let body = &asm[start..end];
        assert!(
            !body.contains("ix") && body.contains("ld (hl),"),
            "issue #690: {name} must use HL instead of IX for volatile stores:\n{body}"
        );
        if name == "fill_vol_rows" {
            assert!(
                !body.contains("__aun_ram"),
                "issue #690: fill_vol_rows must continue HL across rows without __aun_ram spill:\n{body}"
            );
        }
    }

    // Execute in Z80 emulator to verify all 320 bytes are written with 0xA5.
    let mut cpu = Z80::new();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    let mut hal = MockHal::default();
    cpu.call(&mut hal, out.symbols["_main"], 0, 50_000);
    for i in 0..320usize {
        assert_eq!(cpu.ram[0xC000 + i], 0xA5, "offset {i}");
    }
    assert_eq!(cpu.ram[0xC000 + 320], 0x00, "must not overwrite past 320");
}

#[test]
fn issue691_struct_field_loops_continue_hl_and_demote_two_store_attr_loop() {
    let p = aun_front::compile_str(
        0,
        r#"
        pub struct TvRow {
            left: [u8; 36],
            hud: [u8; 44],
            attr: [u8; 40],
        }
        pub static mut TVRAM: [TvRow; 25] @ 0xF3C8;

        #[inline(never)]
        pub fn clear_tv() {
            for row in 0u8..25u8 {
                let r: &mut TvRow = &mut TVRAM[row];
                for c in 0u8..36u8 {
                    r.left[c] = 0x20u8;
                }
                for c in 0u8..44u8 {
                    r.hud[c] = 0x20u8;
                }
                for a in 0u8..20u8 {
                    r.attr[a *% 2u8] = 0x50u8;
                    r.attr[(a *% 2u8) +% 1u8] = 0xE8u8;
                }
            }
        }

        #[export("_main")]
        pub fn main() {
            clear_tv();
        }
    "#,
    )
    .unwrap();
    let out = aun_z80::compile_z80_with_options(&p, &[], CompileOptions::release()).unwrap();
    let asm = &out.asm_listing;
    let start = asm.find("clear_tv:").expect("missing clear_tv");
    let end = asm[start..]
        .find("\n_main:")
        .map_or(asm.len(), |o| start + o);
    let body = &asm[start..end];
    assert!(
        !body.contains("ix") && !body.contains("__aun_ram") && !body.contains("xor a"),
        "issue #691: clear_tv must continue HL across all field loops without IX, __aun_ram, or dead xor a:\n{body}"
    );

    // Execute in Z80 emulator to verify all 25 rows x 120 bytes.
    let mut cpu = Z80::new();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    let mut hal = MockHal::default();
    cpu.call(&mut hal, out.symbols["_main"], 0, 200_000);
    for row in 0..25usize {
        let base = 0xF3C8 + row * 120;
        for c in 0..80usize {
            assert_eq!(cpu.ram[base + c], 0x20, "row {row} text col {c}");
        }
        for a in 0..20usize {
            assert_eq!(cpu.ram[base + 80 + a * 2], 0x50, "row {row} attr0 {a}");
            assert_eq!(cpu.ram[base + 80 + a * 2 + 1], 0xE8, "row {row} attr1 {a}");
        }
    }
}

#[test]
fn issue811_volatile_vshift_keeps_register_only_ldi_row_loop() {
    let src = r#"
volatile static mut BUF: [u8; 320] = [0u8; 320];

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
    // Seed 3 rows of 4 bytes at stride 80: row0=0x10..0x13, row1=0x20..0x23, row2=0x30..0x33
    for i in 0u8..4u8 {
        BUF[i as u16] = 0x10u8 +% i;
        BUF[80u16 +% (i as u16)] = 0x20u8 +% i;
        BUF[160u16 +% (i as u16)] = 0x30u8 +% i;
    }
    // Shift up (dir < 0 => stride = +80): row0 <- row1, row1 <- row2, row2 <- 0xFF
    vshift(0u16, 4u8, 3u8, -1i8);
}
"#;
    let mut prog = aun_front::compile_str(0, src).expect("front #811");
    prog.opt_goal = aun_ir::OptGoal::Speed;
    let out = aun_z80::compile_z80_with_options(
        &prog,
        &[],
        CompileOptions {
            code_origin: 0x0100,
            ram_base: 0xC000,
            ..CompileOptions::release()
        },
    )
    .expect("z80 #811");
    let vshift_asm = out
        .asm_listing
        .split("\nvshift:\n")
        .nth(1)
        .unwrap()
        .split("\nmain:\n")
        .next()
        .unwrap();
    assert!(
        vshift_asm.contains("jp (iy)")
            && vshift_asm.contains("add hl, bc")
            && !vshift_asm.contains("push bc"),
        "issue #811: volatile vshift must use register-only ldi row loop (`jp (iy)` + `add hl, bc`, no `push bc`):\n{vshift_asm}"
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
}

#[test]
fn issue816_fixed_base_volatile_array_walks_hl_across_strided_const_offsets() {
    let src = r#"
#[space(VramAlu)]
volatile static mut GVRAM_ALU: [u8; 16000] @ 0xC000;
static mut _g_p32_base: u8 = 0x10u8;
static mut _g_irq_level: u8 = 0x05u8;

target pc88sr : z80 {
    space MainRam @ 0x0100..0xBFFF;
    stack MainStack @ 0xBF80..0xBFFF;
    bank_group HighWindow @ 0xC000..0xFFFF {
        bank HighMainRam @ 0xC000..0xFFFF;
        bank VramAlu @ 0xC000..0xFFFF requires di;
        default HighMainRam;
        switch(to) {
            HighMainRam => { io_out(0xF5, 0x00); io_out(0xF1, _g_p32_base); }
            VramAlu => { io_out(0xF4, _g_p32_base | 0x40); }
        }
    }
    interrupt_controller Pc88Int {
        disable => asm!("di");
        enable => asm!("ei");
    }
}

#[inline]
fn gvram_off(col: u8, y: u8) -> u16 {
    ((y as u16) *% 80u16) +% (col as u16)
}

#[inline(never)]
pub fn cap_border(col: u8, y: u8) {
    let base: u16 = gvram_off(col, y);
    with bank(VramAlu) {
        io_out(0xF4u8, 0x70u8);
        GVRAM_ALU[base] = 0x0Fu8;
        GVRAM_ALU[base +% 1u16] = 0xFFu8;
        GVRAM_ALU[base +% 2u16] = 0xF0u8;
        let r1: u16 = base +% 80u16;
        GVRAM_ALU[r1] = 0x3Fu8;
        GVRAM_ALU[r1 +% 1u16] = 0xFFu8;
        GVRAM_ALU[r1 +% 2u16] = 0xFCu8;
        let r7: u16 = base +% 560u16;
        GVRAM_ALU[r7] = 0x3Fu8;
        GVRAM_ALU[r7 +% 1u16] = 0xFFu8;
        GVRAM_ALU[r7 +% 2u16] = 0xFCu8;
        let r8: u16 = base +% 640u16;
        GVRAM_ALU[r8] = 0x0Fu8;
        GVRAM_ALU[r8 +% 1u16] = 0xFFu8;
        GVRAM_ALU[r8 +% 2u16] = 0xF0u8;
    }
}

pub fn main() {
    cap_border(5u8, 2u8);
}
"#;
    let mut prog = aun_front::compile_str(0, src).expect("front #816");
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
    .expect("z80 #816");
    let cap_asm = out
        .asm_listing
        .split("\ncap_border:\n")
        .nth(1)
        .unwrap()
        .split("\nmain:\n")
        .next()
        .unwrap();
    assert!(
        cap_asm.matches("inc hl").count() >= 8
            && !cap_asm.contains("push ix")
            && !cap_asm.contains("__aun_out_"),
        "issue #816: cap_border should walk HL via `inc hl` and `add hl, de` without IX or outlined recomputation:\n{cap_asm}"
    );
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["__aun_start"], 0, 500_000);
    let base = 0xC000 + 2 * 80 + 5;
    assert_eq!(&cpu.ram[base..base + 3], &[0x0F, 0xFF, 0xF0]);
    assert_eq!(&cpu.ram[base + 80..base + 83], &[0x3F, 0xFF, 0xFC]);
    assert_eq!(&cpu.ram[base + 560..base + 563], &[0x3F, 0xFF, 0xFC]);
    assert_eq!(&cpu.ram[base + 640..base + 643], &[0x0F, 0xFF, 0xF0]);
}

#[test]
fn issue817_volatile_2d_fill_rect_keeps_inner_ptr_in_hl() {
    let src = r#"
#[space(VramAlu)]
volatile static mut GVRAM_ALU: [u8; 16000] @ 0xC000;
static mut _g_p32_base: u8 = 0x10u8;

target pc88sr : z80 {
    space MainRam @ 0x0100..0xBFFF;
    stack MainStack @ 0xBF80..0xBFFF;
    bank_group HighWindow @ 0xC000..0xFFFF {
        bank HighMainRam @ 0xC000..0xFFFF;
        bank VramAlu @ 0xC000..0xFFFF requires di;
        default HighMainRam;
        switch(to) {
            HighMainRam => { io_out(0xF5, 0x00); io_out(0xF1, _g_p32_base); }
            VramAlu => { io_out(0xF4, _g_p32_base | 0x40); }
        }
    }
    interrupt_controller Pc88Int {
        disable => asm!("di");
        enable => asm!("ei");
    }
}

pub struct FillOp {
    col: u8,
    y: u8,
    w: u8,
    h: u8,
    color: u8,
}

#[inline]
fn gvram_off(col: u8, y: u8) -> u16 {
    ((y as u16) *% 80u16) +% (col as u16)
}

#[inline(never)]
pub fn fill_rect(op: &FillOp) {
    let w: u8 = op.w;
    let h: u8 = op.h;
    if w == 0u8 || h == 0u8 {
        return;
    }
    let mut row: u16 = gvram_off(op.col, op.y);
    with bank(VramAlu) {
        io_out(0xF4u8, op.color);
        for _r in 0u8..h {
            for x in 0u8..w {
                GVRAM_ALU[row +% (x as u16)] = 0xFFu8;
            }
            row = row +% 80u16;
        }
    }
}

pub fn main() {
    let op: FillOp = FillOp { col: 4u8, y: 1u8, w: 3u8, h: 2u8, color: 0x07u8 };
    fill_rect(&op);
    let zero_op: FillOp = FillOp { col: 0u8, y: 0u8, w: 0u8, h: 2u8, color: 0x07u8 };
    fill_rect(&zero_op);
}
"#;
    let mut prog = aun_front::compile_str(0, src).expect("front #817");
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
    .expect("z80 #817");
    let fill_asm = out
        .asm_listing
        .split("\nfill_rect:\n")
        .nth(1)
        .unwrap()
        .split("\nmain:\n")
        .next()
        .unwrap();
    // Only the two early-return `jr z, fill_rect_bb1` guards should remain (no inner/outer loop zero-trip `jr z`).
    let jr_z_count = fill_asm.matches("jr z,").count();
    let outer_loop_body = fill_asm
        .split("fill_rect_bb6:\n")
        .nth(1)
        .unwrap_or("")
        .split("fill_rect_bb8:\n")
        .next()
        .unwrap_or("");
    assert!(
        !fill_asm.contains("ld l, e\n    ld h, d")
            && fill_asm.contains("inc hl\n    djnz")
            && !outer_loop_body.contains("0xC000")
            && jr_z_count <= 2,
        "issue #817: inner volatile fill loop must keep pointer in HL, hoist +0xC000 out of outer loop, and elide dominated loop zero-trip guards (jr_z={jr_z_count}):\n{fill_asm}"
    );
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["__aun_start"], 0, 500_000);
    assert_eq!(cpu.ram[0xC000], 0x00);
    assert_eq!(&cpu.ram[0xC000 + 84..0xC000 + 87], &[0xFF, 0xFF, 0xFF]);
    assert_eq!(&cpu.ram[0xC000 + 164..0xC000 + 167], &[0xFF, 0xFF, 0xFF]);
}

#[test]
fn issue817_volatile_2col_row_loop_hoists_base_and_walks_hl() {
    let src = r#"
volatile static mut GVRAM_ALU: [u8; 16000] @ 0xC000;

#[inline(never)]
pub fn clear_kanji_cell(col: u8, y: u8) {
    let mut row: u16 = ((y as u16) *% 80u16) +% (col as u16);
    for _r in 0u8..4u8 {
        GVRAM_ALU[row] = 0xFFu8;
        GVRAM_ALU[row +% 1u16] = 0xFFu8;
        row = row +% 80u16;
    }
}

pub fn main() {
    clear_kanji_cell(2u8, 1u8);
}
"#;
    let mut prog = aun_front::compile_str(0, src).expect("front #817 2col");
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
    .expect("z80 #817 2col");
    let fn_asm = out
        .asm_listing
        .split("\nclear_kanji_cell:\n")
        .nth(1)
        .unwrap()
        .split("\nmain:\n")
        .next()
        .unwrap();
    let loop_body = fn_asm.split("clear_kanji_cell_bb").nth(1).unwrap_or("");
    assert!(
        !loop_body.contains("0xC000")
            && !loop_body.contains("__aun_ram")
            && (loop_body.contains("inc hl") || loop_body.contains("ld (ix + 1)")),
        "issue #817: 2-column row loop must hoist +0xC000 before the loop and avoid per-row spills:\n{fn_asm}"
    );
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["__aun_start"], 0, 500_000);
    for r in 0usize..4usize {
        let base = 0xC000 + (1 + r) * 80 + 2;
        assert_eq!(cpu.ram[base], 0xFF, "row {r} col 0");
        assert_eq!(cpu.ram[base + 1], 0xFF, "row {r} col 1");
        assert_eq!(cpu.ram[base + 2], 0x00, "row {r} col 2");
    }
}

#[test]
fn issue823_if_guarded_sequential_volatile_inner_loops() {
    let src = r#"
static mut _g_p32_base: u8 = 0u8;

#[space(VramAlu)]
volatile static mut GVRAM_ALU: [u8; 16000] @ 0xC000;

target pc88sr : z80 {
    space MainRam @ 0x0100..0xBFFF;
    stack MainStack @ 0xBF80..0xBFFF;
    bank_group HighWindow @ 0xC000..0xFFFF {
        bank HighMainRam @ 0xC000..0xFFFF;
        bank VramAlu @ 0xC000..0xFFFF requires di;
        default HighMainRam;
        switch(to) {
            HighMainRam => { io_out(0xF5, 0x00); io_out(0xF1, _g_p32_base); }
            VramAlu => { io_out(0xF4, _g_p32_base | 0x40); }
        }
    }
    interrupt_controller Pc88Int {
        disable => asm!("di");
        enable => asm!("ei");
    }
}

#[inline(never)]
pub fn fill_split(row_init: u16, h: u8, full: u8, trail: u8) {
    let mut row: u16 = row_init;
    with bank(VramAlu) {
        for _r in 0u8..h {
            let mut p: u16 = row;
            if full != 0u8 {
                io_out(0xF4u8, 7u8);
                for x in 0u8..full {
                    GVRAM_ALU[p +% (x as u16)] = 0xFFu8;
                }
                p = p +% (full as u16);
            }
            if trail != 0u8 {
                io_out(0xF4u8, 0u8);
                for x in 0u8..trail {
                    GVRAM_ALU[p +% (x as u16)] = 0xAAu8;
                }
            }
            row = row +% 80u16;
        }
    }
}

pub fn main() {
    fill_split(82u16, 2u8, 3u8, 2u8);
}
"#;
    let mut prog = aun_front::compile_str(0, src).expect("front #823");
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
    .expect("z80 #823");
    let fn_asm = out
        .asm_listing
        .split("\nfill_split:\n")
        .nth(1)
        .unwrap()
        .split("\nmain:\n")
        .next()
        .unwrap();
    // 1. `+ 0xC000` must be hoisted before the outer row loop (at most once in the function).
    // 2. Inner loops must walk HL directly (`inc hl\n    djnz`), never `ld l, e\n    ld h, d`.
    // 3. Only 3 `jr z,` branches (outer `h == 0`, `full == 0`, `trail == 0`) — no redundant
    //    inner loop zero-trip guards!
    let c000_count = fn_asm.matches("0xC000").count();
    let jr_z_count = fn_asm.matches("jr z,").count();
    assert!(
        c000_count <= 1
            && !fn_asm.contains("ld l, e\n    ld h, d")
            && fn_asm.matches("inc hl\n    djnz").count() >= 2
            && jr_z_count <= 3,
        "issue #823: fill_split must hoist +0xC000 once, walk HL in both inner loops, and elide dominated 0-trip guards (0xC000={c000_count}, jr_z={jr_z_count}):\n{fn_asm}"
    );
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["__aun_start"], 0, 500_000);
    assert_eq!(
        &cpu.ram[0xC000 + 82..0xC000 + 87],
        &[0xFF, 0xFF, 0xFF, 0xAA, 0xAA]
    );
    assert_eq!(
        &cpu.ram[0xC000 + 162..0xC000 + 167],
        &[0xFF, 0xFF, 0xFF, 0xAA, 0xAA]
    );
}

#[test]
fn issue823_live_pointer_iv_stays_in_hl_across_volatile_loop() {
    let src = r#"
volatile static mut GVRAM_ALU: [u8; 16000] @ 0xC000;

#[inline(never)]
pub fn fill_split_live_ptr(row_init: u16, h: u8, full: u8, trail: u8) {
    let mut row: u16 = row_init;
    for _r in 0u8..h {
        let mut p: u16 = row;
        if full != 0u8 {
            for _x in 0u8..full {
                GVRAM_ALU[p] = 0xFFu8;
                p = p +% 1u16;
            }
        }
        GVRAM_ALU[p] = 0x55u8;
        p = p +% 1u16;
        if trail != 0u8 {
            for _x in 0u8..trail {
                GVRAM_ALU[p] = 0xAAu8;
                p = p +% 1u16;
            }
        }
        row = row +% 80u16;
    }
}

pub fn main() {
    fill_split_live_ptr(82u16, 2u8, 3u8, 2u8);
}
"#;
    let mut prog = aun_front::compile_str(0, src).expect("front #823 live ptr");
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
    .expect("z80 #823 live ptr");
    let fn_asm = out
        .asm_listing
        .split("\nfill_split_live_ptr:\n")
        .nth(1)
        .unwrap()
        .split("\nmain:\n")
        .next()
        .unwrap();
    let c000_count = fn_asm.matches("0xC000").count();
    assert!(
        c000_count <= 1
            && !fn_asm.contains("push ix")
            && !fn_asm.contains("push iy")
            && fn_asm.matches("inc hl\n    djnz").count() >= 2,
        "issue #823: live-pointer IV loops must hoist +0xC000 once and walk HL without IX/IY or per-iter RAM spill (0xC000={c000_count}):\n{fn_asm}"
    );
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["__aun_start"], 0, 500_000);
    assert_eq!(
        &cpu.ram[0xC000 + 82..0xC000 + 88],
        &[0xFF, 0xFF, 0xFF, 0x55, 0xAA, 0xAA]
    );
    assert_eq!(
        &cpu.ram[0xC000 + 162..0xC000 + 168],
        &[0xFF, 0xFF, 0xFF, 0x55, 0xAA, 0xAA]
    );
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
fn issue863_volatile_loop_prefers_hl_hoists_ix_stride_and_drops_zero_guard() {
    let src = r#"
        volatile static mut ALU_CTRL: u8 @ 0xCFFF;
        volatile static mut GVRAM_ALU: [u8; 4096] @ 0xD000;

        #[inline(never)]
        fn draw_gauge_bar(base: u16, h: u8, max_w: u8, raw_fill: u8, raw_trail: u8, color: u8) {
            let mut fill_w: u8 = raw_fill;
            if fill_w > max_w {
                fill_w = max_w;
            }
            let mut trail_w: u8 = raw_trail;
            if trail_w > max_w {
                trail_w = max_w;
            }
            if fill_w != 0u8 {
                let mut row_off: u16 = base;
                for _y in 0u8..h {
                    ALU_CTRL = color;
                    let mut off: u16 = row_off;
                    for _i in 0u8..fill_w {
                        GVRAM_ALU[off] = 0xFFu8;
                        off = off +% 1u16;
                    }
                    row_off = row_off +% 80u16;
                }
            }
            if trail_w != 0u8 {
                let mut row_off2: u16 = base +% (fill_w as u16);
                for _y2 in 0u8..h {
                    let mut off2: u16 = row_off2;
                    for _j in 0u8..trail_w {
                        GVRAM_ALU[off2] = 0xAAu8;
                        off2 = off2 +% 1u16;
                    }
                    row_off2 = row_off2 +% 80u16;
                }
            }
        }

        #[inline(never)]
        fn draw_kanji_rows(base: u16, rows: u8) {
            let mut off: u16 = base;
            for _r in 0u8..rows {
                GVRAM_ALU[off] = 0xFFu8;
                GVRAM_ALU[off +% 1u16] = 0xFFu8;
                off = off +% 80u16;
            }
        }

        #[inline(never)]
        fn draw_gauge_shared_off(base: u16, fill_w: u8, trail_w: u8) {
            let mut off: u16 = base;
            if fill_w != 0u8 {
                for _i in 0u8..fill_w {
                    GVRAM_ALU[off] = 0xFFu8;
                    off = off +% 1u16;
                }
            }
            if trail_w != 0u8 {
                for _j in 0u8..trail_w {
                    GVRAM_ALU[off] = 0xAAu8;
                    off = off +% 1u16;
                }
            }
        }

        pub fn main() -> u8 {
            draw_gauge_bar(0u16, 2u8, 8u8, 4u8, 2u8, 7u8);
            draw_kanji_rows(160u16, 3u8);
            draw_gauge_shared_off(400u16, 3u8, 2u8);
            let mut ok: u8 = 1u8;
            if GVRAM_ALU[0] != 0xFFu8 || GVRAM_ALU[3] != 0xFFu8 || GVRAM_ALU[80] != 0xFFu8 {
                ok = 0u8;
            }
            if GVRAM_ALU[4] != 0xAAu8 || GVRAM_ALU[5] != 0xAAu8 || GVRAM_ALU[84] != 0xAAu8 {
                ok = 0u8;
            }
            if GVRAM_ALU[160] != 0xFFu8 || GVRAM_ALU[161] != 0xFFu8 {
                ok = 0u8;
            }
            if GVRAM_ALU[320u16] != 0xFFu8 || GVRAM_ALU[321u16] != 0xFFu8 {
                ok = 0u8;
            }
            if GVRAM_ALU[400u16] != 0xFFu8
                || GVRAM_ALU[402u16] != 0xFFu8
                || GVRAM_ALU[403u16] != 0xAAu8
                || GVRAM_ALU[404u16] != 0xAAu8
            {
                ok = 0u8;
            }
            ok
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front #863");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("compile #863");
    let gauge_asm = out
        .asm_listing
        .split("\ndraw_gauge_bar:")
        .nth(1)
        .unwrap_or("")
        .split("\n\n")
        .next()
        .unwrap_or("");
    let kanji_asm = out
        .asm_listing
        .split("\ndraw_kanji_rows:")
        .nth(1)
        .unwrap_or("")
        .split("\n\n")
        .next()
        .unwrap_or("");
    let shared_asm = out
        .asm_listing
        .split("\ndraw_gauge_shared_off:")
        .nth(1)
        .unwrap_or("")
        .split("\n\n")
        .next()
        .unwrap_or("");
    assert!(
        !gauge_asm.contains("ld (ix + 0)"),
        "issue #863: draw_gauge_bar must prefer HL over IX:\n{gauge_asm}"
    );
    let after_ctrl = gauge_asm
        .split("0xCFFF")
        .nth(1)
        .unwrap_or("")
        .split("djnz")
        .next()
        .unwrap_or("");
    assert!(
        !after_ctrl.contains("or a\n    jr z,"),
        "issue #863: draw_gauge_bar must drop redundant inner zero-guard:\n{gauge_asm}"
    );
    assert!(
        !shared_asm.contains("ld (ix + 0)"),
        "issue #863: draw_gauge_shared_off must prefer HL over IX:\n{shared_asm}"
    );
    // Check kanji_asm has `ld de, 0x0050` hoisted before the loop label (not inside the loop).
    let kanji_loop_part = kanji_asm.split("add ix, de").next().unwrap_or("");
    let last_label_pos = kanji_loop_part.rfind(":\n").unwrap_or(0);
    let inside_loop = &kanji_loop_part[last_label_pos..];
    assert!(
        !inside_loop.contains("ld de, 0x0050") && !inside_loop.contains("ld de, 80"),
        "issue #863: draw_kanji_rows must hoist constant IX stride out of loop:\n{kanji_asm}"
    );
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["__aun_start"], 0, 100_000);
    assert_eq!(cpu.a, 1, "issue #863: Z80 VM execution must return 1");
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
