//! Line drawing loops.

use super::*;

#[test]
fn issue838_bresenham_xmajor_solid_sub_jr_nc_djnz_hl_cursor_and_no_mask_spill() {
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

pub fn main() -> u8 {
    critical {
        // Test 1: dx=0 (1 pixel) at off=10, mask=0x80
        xl_xmajor_solid(10u16, 0x80u8, 0u8, 0u8, 80u16);
        // Test 2: x-major slope dx=9, dy=3, sy=80 starting at off=100, mask=0x80
        xl_xmajor_solid(100u16, 0x80u8, 9u8, 3u8, 80u16);
        // Test 3: dx=255 (256 pixels = 32 bytes!) starting at off=500, mask=0x80
        xl_xmajor_solid(500u16, 0x80u8, 255u8, 0u8, 80u16);
    }
    GVRAM_ALU[10u16]
}
"#;
    let mut prog = aun_front::compile_str(0, src).expect("front #838");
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
    .expect("z80 #838");

    let fn_asm = out
        .asm_listing
        .split("\nxl_xmajor_solid:\n")
        .nth(1)
        .unwrap()
        .split("\n\n")
        .next()
        .unwrap();

    // Check all 4 opportunities:
    // (1) off kept in HL across the loop (`ld (hl), a` without reloading `off` from RAM)
    // (2) mask kept in E across `rrca` (`rrca\n    ld e, a` instead of post-rrca spill)
    // (3) single `sub d` + `jr nc` (no `cp d` followed by recomputed `sub d`)
    // (4) `djnz` loop tail instead of `ld a, b; or a; ret z; ... dec b; jr`
    assert!(
        fn_asm.contains("djnz xl_xmajor_solid_")
            && (fn_asm.contains("sub d\n    ld c, a\n    jr nc,")
                || fn_asm.contains("sub (ix + 0)\n    jr nc,")
                || fn_asm.contains("sub d\n    exx\n    jr nc,"))
            && !fn_asm.contains("cp d")
            && (fn_asm.contains("rrca\n    ld e, a")
                || fn_asm.contains("rrc c\n    jr nc,")
                || fn_asm.contains("rrc e\n    ld c, e\n    jr nc,"))
            && !fn_asm.contains("ld hl, (__aun_ram + 895)"),
        "issue #838: xl_xmajor_solid must use djnz, single sub + jr nc, HL cursor, and no post-rrca mask spill:\n{fn_asm}"
    );

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["__aun_start"], 0, 500_000);
    // Test 1: 1 pixel written at 0xC000 + 10
    assert_eq!(cpu.ram[0xC000 + 10], 0x80);
    // Test 2: simulate Bresenham (off=100, mask=0x80, dx=9, dy=3, sy=80)
    let mut off: usize = 100;
    let mut mask: u8 = 0x80;
    let mut err: u8 = 9 >> 1;
    let mut expected_last = [0u8; 400];
    for _ in 0..=9 {
        expected_last[off] = mask;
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
    for (i, &exp) in expected_last.iter().enumerate() {
        if exp != 0 {
            assert_eq!(cpu.ram[0xC000 + i], exp, "mismatch at offset {i}");
        }
    }
    // Test 3: dx=255 wrote 256 pixels = 32 bytes (500..532), each ending with mask 0x01, and did NOT touch byte 532!
    for i in 500..532 {
        assert_eq!(
            cpu.ram[0xC000 + i],
            0x01,
            "dx=255 (256 iters) must write byte {i}"
        );
    }
    assert_eq!(
        cpu.ram[0xC000 + 532],
        0x00,
        "dx=255 must not overrun byte 532"
    );
}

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
        xm_asm.contains("rrc ")
            && (xm_asm.contains("sub (ix + 0)\n    jr nc,")
                || xm_asm.contains("sub d\n    exx\n    jr nc,"))
            && xm_asm.contains("add hl, de")
            && !xm_asm.contains("push de"),
        "issue #839: xl_xmajor_solid must use HL=off, DE=sy, A=err and a register mask without push/pop de:\n{xm_asm}"
    );
    let ym_loop = ym_asm.split("ld (hl), c").nth(1).unwrap_or_default();
    assert!(
        ym_loop.contains("add hl, de")
            && ym_loop.contains("rrc c\n    jr nc,")
            && ym_loop.contains("djnz xl_ymajor_solid_")
            && !ym_loop.contains("push")
            && !ym_loop.contains("ld (__aun_ram"),
        "issue #839: xl_ymajor_solid must keep HL=off, C=mask, A=err in registers with djnz:\n{ym_asm}"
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
        && (ym_loop_body.contains("rrca") || ym_loop_body.contains("rrc a"))
        && (ym_loop_body.contains("jr nc,") || ym_loop_body.contains("jr c,"))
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
        ["b", "e"]
            .iter()
            .any(|r| xm_asm.contains(&format!("bit 2, {r}\n    jr nz,")))
            && ["c", "d"]
                .iter()
                .any(|r| xm_asm.contains(&format!("rrc {r}\n    jr nc,")))
            && !xm_asm.contains("inc (ix"),
        "issue #943: xl_xmajor_dash_b must test bit 2 of its countdown register:\n{xm_asm}"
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
