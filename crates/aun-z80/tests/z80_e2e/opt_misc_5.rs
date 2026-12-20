use super::*;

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
