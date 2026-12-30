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

#[test]
fn issue818_coalesce_single_use_spills_into_struct_literal_slots() {
    let src = r#"
pub struct Op {
    col: u8,
    y: u8,
    clr: u8,
    mode: u8,
    save_ptr: u16,
    body_ptr: u16,
    core_ptr: u16,
}

static mut LAST_OP: [u8; 10] = [0u8; 10];

#[inline(never)]
pub fn capture_op(op: &Op) {
    LAST_OP[0] = op.col;
    LAST_OP[1] = op.y;
    LAST_OP[2] = op.clr;
    LAST_OP[3] = op.mode;
    LAST_OP[4] = op.save_ptr as u8;
    LAST_OP[5] = (op.save_ptr >> 8u16) as u8;
    LAST_OP[6] = op.body_ptr as u8;
    LAST_OP[7] = (op.body_ptr >> 8u16) as u8;
    LAST_OP[8] = op.core_ptr as u8;
    LAST_OP[9] = (op.core_ptr >> 8u16) as u8;
}

static mut G_SAVE: u16 = 0xD000u16;
const TBL_A: [u8; 80] = [0u8; 80];
const TBL_B: [u8; 80] = [0u8; 80];
const TBL_C: [u8; 80] = [0u8; 80];

#[inline(never)]
pub fn build_and_draw(x_px: u8, y_px: u8, clr: u8, use_alt: bool) {
    let sx: u16 = (x_px as u16) +% 13u16;
    let col: u8 = (sx >> 3u16) as u8;
    let bit: u8 = (sx as u8) & 7u8;
    let save_ptr: u16 = G_SAVE;
    G_SAVE = save_ptr +% 10u16;
    let off: u16 = (bit as u16) *% 10u16;
    let body_ptr: u16 = (if use_alt { addr_of(TBL_B) } else { addr_of(TBL_A) }) +% off;
    let core_ptr: u16 = (if use_alt { addr_of(TBL_C) } else { addr_of(TBL_B) }) +% off;
    let op: Op = Op {
        col: col,
        y: y_px,
        clr: clr,
        mode: 1u8,
        save_ptr: save_ptr,
        body_ptr: body_ptr,
        core_ptr: core_ptr,
    };
    capture_op(&op);
}

pub fn main() {
    build_and_draw(20u8, 42u8, 0x05u8, true);
}
"#;
    let mut prog = aun_front::compile_str(0, src).expect("front #818");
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
    .expect("z80 #818");
    let fn_asm = out
        .asm_listing
        .split("\nbuild_and_draw:\n")
        .nth(1)
        .unwrap()
        .split("\nmain:\n")
        .next()
        .unwrap();
    // Single-use spilled locals (col, y_px, clr, save_ptr) must be written directly into `op`'s
    // struct-literal slots without RAM-to-RAM spill copies in `build_and_draw_bb6`.
    let bb6_asm = fn_asm
        .split("build_and_draw_bb6:\n")
        .nth(1)
        .unwrap_or(fn_asm);
    let ram_copy_pairs = bb6_asm
        .lines()
        .collect::<Vec<_>>()
        .windows(2)
        .filter(|w| {
            let l0 = w[0].trim();
            let l1 = w[1].trim();
            (l0.starts_with("ld hl, (__aun_ram")
                && l1.starts_with("ld (__aun_ram")
                && l1.ends_with(", hl"))
                || (l0.starts_with("ld a, (__aun_ram")
                    && (l1.starts_with("ld (__aun_ram") || l1.starts_with("ld hl, __aun_ram")))
        })
        .count();
    assert_eq!(
        ram_copy_pairs, 0,
        "issue #818: expected 0 RAM-to-RAM spill->struct copies in build_and_draw_bb6, got {ram_copy_pairs}:\n{fn_asm}"
    );
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["__aun_start"], 0, 500_000);
    let last_op = out.symbols["LAST_OP"] as usize;
    // x_px=20 -> sx=33 -> col=4, bit=1 -> off=10; y=42, clr=5, mode=1, save_ptr=0xD000
    assert_eq!(cpu.ram[last_op], 4);
    assert_eq!(cpu.ram[last_op + 1], 42);
    assert_eq!(cpu.ram[last_op + 2], 5);
    assert_eq!(cpu.ram[last_op + 3], 1);
    assert_eq!(
        u16::from_le_bytes([cpu.ram[last_op + 4], cpu.ram[last_op + 5]]),
        0xD000
    );
    let tbl_b = out.symbols["TBL_B"];
    let tbl_c = out.symbols["TBL_C"];
    assert_eq!(
        u16::from_le_bytes([cpu.ram[last_op + 6], cpu.ram[last_op + 7]]),
        tbl_b.wrapping_add(10)
    );
    assert_eq!(
        u16::from_le_bytes([cpu.ram[last_op + 8], cpu.ram[last_op + 9]]),
        tbl_c.wrapping_add(10)
    );
}

#[test]
fn issue821_swap_boundary_on_enter_preserves_static_stack_analysis() {
    let src = r#"
target pc88sr : z80 {
    space MainRam @ 0x0100..0xBFFF;
    stack MainStack @ 0xBF80..0xBFFF;
}

static mut ENTER_LOG: u8 = 0u8;

#[strict_transitions]
#[dispatch(patchable)]
machine Game {
    initial Boot;
    state Boot;
    #[swap_boundary(MainRam)]
    state Stage1;
    #[swap_boundary(MainRam)]
    state Stage2;

    transitions {
        Boot -> Stage1;
        Stage1 -> Stage2;
        Stage2 -> Boot;
    }

    on Boot {
        fn tick(&mut self) {}
    }

    on Stage1 {
        fn on_enter(&mut self) {
            ENTER_LOG = ENTER_LOG +% 1u8;
        }
        fn on_exit(&mut self) {
            ENTER_LOG = ENTER_LOG +% 10u8;
        }
        fn tick(&mut self) {}
    }

    on Stage2 {
        fn on_enter(&mut self) {
            ENTER_LOG = ENTER_LOG +% 2u8;
        }
        fn tick(&mut self) {}
    }
}

static mut G_GAME: Game = Game::new();

fn on_swap(_ops: &const [LoadOp]) {}

pub fn main() {
    match G_GAME {
        Boot(s) => s.transit(Stage1 {}),
        _ => {}
    }
    match G_GAME {
        Stage1(s) => s.transit(Stage2 {}),
        _ => {}
    }
    G_GAME.tick();
}
"#;
    let mut prog = aun_front::compile_str(0, src).expect("front #821");
    prog.opt_goal = aun_ir::OptGoal::Size;
    let out = aun_z80::compile_z80_with_options(
        &prog,
        &[],
        CompileOptions {
            code_origin: 0x0100,
            ram_base: 0xB000,
            ..CompileOptions::release()
        },
    )
    .expect("z80 #821");
    assert!(
        out.stack_analysis.unknowns.is_empty(),
        "issue #821: overlay on_enter/on_exit must resolve cleanly in static stack analysis, got unknowns: {:?}\nwarnings: {:?}",
        out.stack_analysis.unknowns,
        out.memory_report.layout_warnings
    );
    assert!(
        out.stack_analysis.max_stack_bytes.is_some(),
        "issue #821: expected statically verified max_stack_bytes, got None"
    );
    assert!(
        !out.memory_report
            .layout_warnings
            .iter()
            .any(|w| w.contains("outside the analyzed code") || w.contains("unknown")),
        "issue #821: unexpected stack warnings: {:?}",
        out.memory_report.layout_warnings
    );
}

#[test]
fn issue820_skip_patchable_dispatch_stubs_and_smc_entries_for_narrowed_methods() {
    let src = r#"
target pc88sr : z80 {
    space MainRam @ 0x0100..0xBFFF;
    stack MainStack @ 0xBF80..0xBFFF;
}

static mut LOG: u8 = 0u8;

#[strict_transitions]
#[dispatch(patchable)]
machine M {
    initial Boot;
    state Boot;
    #[swap_boundary(MainRam)]
    state A;
    #[swap_boundary(MainRam)]
    state B;

    transitions {
        Boot -> A;
        Boot -> B;
        A -> Boot;
        B -> Boot;
    }

    on Boot {
        fn common(&mut self) { LOG = LOG +% 1u8; }
        fn only_b(&mut self) {}
    }
    on A {
        fn common(&mut self) { LOG = LOG +% 2u8; }
    }
    on B {
        fn common(&mut self) { LOG = LOG +% 4u8; }
        fn only_b(&mut self) { LOG = LOG +% 8u8; }
    }
}

static mut G: M = M::new();

fn on_swap(_ops: &const [LoadOp]) {}

pub fn main() {
    match G {
        Boot(s) => s.transit(B {}),
        _ => {}
    }
    match G {
        B(s) => s.only_b(),
        _ => {}
    }
    G.common();
}
"#;
    let mut prog = aun_front::compile_str(0, src).expect("front #820");
    prog.opt_goal = aun_ir::OptGoal::Size;
    let out = aun_z80::compile_z80_with_options(
        &prog,
        &[],
        CompileOptions {
            code_origin: 0x0100,
            ram_base: 0xB000,
            ..CompileOptions::release()
        },
    )
    .expect("z80 #820");
    // `only_b` is only called through narrowed `B(s) => s.only_b()`, so `M_disp_only_b`
    // must be omitted while `M_disp_common` is still emitted.
    assert!(
        !out.symbols.contains_key("M_disp_only_b") && !out.asm_listing.contains("M_disp_only_b"),
        "issue #820: M_disp_only_b stub should be omitted:\n{}",
        out.asm_listing
    );
    assert!(
        out.symbols.contains_key("M_disp_common"),
        "issue #820: M_disp_common stub should still exist"
    );
    // And overlay A's SMC table (if emitted) should only have 1 entry (`common`), not 2!
    for ovl in &out.overlays {
        assert!(
            !ovl.asm_listing.contains("only_b") || ovl.state_name.contains('B'),
            "issue #820: sibling overlay {} should not reference `only_b`:\n{}",
            ovl.state_name,
            ovl.asm_listing
        );
    }
    // Static stack analysis must also stay clean (thanks to #821 resolving direct overlay calls).
    assert!(
        out.stack_analysis.unknowns.is_empty(),
        "issue #820: stack analysis should stay resolved: {:?}",
        out.stack_analysis.unknowns
    );
}

#[test]
fn issue819_wpo_abi_sequential_array_params_avoid_ix_iy_and_ram_spill() {
    let src = r#"
#[inline(never)]
fn set_pal_wpo(pal_rb: &[u8; 8], pal_g: &[u8; 8]) {
    let mut flags: u8 = if (pal_g[0u8] & 0x06u8) == 0x06u8 { 0x80u8 } else { 0u8 };
    for i in 0u8..8u8 {
        let port: u8 = 0x54u8 +% i;
        let rb: u8 = pal_rb[i];
        io_out(port, rb);
        let g: u8 = pal_g[i];
        io_out(port, g);
        flags |= (rb & 0x24u8) | (g & 0x04u8);
    }
    let hide: bool = (flags & 0x80u8) != 0u8 || flags == 0u8;
    io_out(0x53u8, hide as u8);
}

#[inline(never)]
pub fn set_pal_fixed(pal_rb: &[u8; 8] in HL, pal_g: &[u8; 8] in DE) {
    let mut flags: u8 = if (pal_g[0u8] & 0x06u8) == 0x06u8 { 0x80u8 } else { 0u8 };
    for i in 0u8..8u8 {
        let port: u8 = 0x54u8 +% i;
        let rb: u8 = pal_rb[i];
        io_out(port, rb);
        let g: u8 = pal_g[i];
        io_out(port, g);
        flags |= (rb & 0x24u8) | (g & 0x04u8);
    }
    let hide: bool = (flags & 0x80u8) != 0u8 || flags == 0u8;
    io_out(0x53u8, hide as u8);
}

const A: [u8; 8] = [0u8; 8];
const B: [u8; 8] = [1u8; 8];

pub fn main() {
    set_pal_wpo(&A, &B);
    set_pal_wpo(&B, &A);
    set_pal_fixed(&A, &B);
}
"#;
    let prog = aun_front::compile_str(0, src).expect("front #819");
    let out = aun_z80::compile_z80_with_options(
        &prog,
        &[],
        CompileOptions {
            code_origin: 0x0100,
            ram_base: 0x8000,
            ..CompileOptions::release()
        },
    )
    .expect("z80 #819");
    let wpo_asm = out
        .asm_listing
        .split("\nset_pal_wpo:\n")
        .nth(1)
        .unwrap()
        .split("\nset_pal_fixed:\n")
        .next()
        .unwrap();
    assert!(
        !wpo_asm.contains("push iy")
            && !wpo_asm.contains("push ix")
            && !wpo_asm.contains("__aun_ram"),
        "issue #819: set_pal_wpo must not use IX/IY or spill to __aun_ram:\n{wpo_asm}"
    );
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
    let batch_asm = slice_fn("xor_particles_batch");
    let right_asm = slice_fn("step_line_right");
    let left_asm = slice_fn("step_line_left");

    assert!(
        batch_asm.contains("ld a, (hl)")
            && batch_asm.contains("add hl, de")
            && batch_asm.contains("djnz"),
        "issue #827 P1: expected fixed-stride HL fast-skip loop:\n{batch_asm}"
    );
    let right_loop = right_asm.split("step_line_right_bb2:").nth(1).unwrap();
    let left_loop = left_asm.split("step_line_left_bb2:").nth(1).unwrap();
    assert!(
        right_loop.contains("rrca")
            && right_loop.contains("jr nc,")
            && !right_loop.contains("srl ")
            && !right_loop.contains("cp 0x80"),
        "issue #827 P2: step_line_right loop must lower rotate+wrap to rrca + jr nc:\n{right_asm}"
    );
    assert!(
        left_loop.contains("rlca")
            && left_loop.contains("jr nc,")
            && !left_loop.contains("sla ")
            && !left_loop.contains("cp 0x01"),
        "issue #827 P2: step_line_left loop must lower rotate+wrap to rlca + jr nc:\n{left_asm}"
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
fn issue827_allow_regs_vmir_shadow_register_promotion() {
    // E2E check on a 4-stream walking-pointer loop under opt-in target `allow_regs(...)`:
    // verify VMIR shadow-bank allocation promotes live 16-bit cursors to alternate registers
    // via `exx` (without requiring `#[requires(di)]` magic) and preserves exact Z80 VM output.
    let src = r#"
target pc88 : z80 {
    space MainRam @ 0x0100..0x7FFF;
    stack MainStack @ 0xF000..0xF0FF;
    allow_regs(AF', BC', DE', HL');
}
static mut A_BUF: [u8; 64] = [0; 64];
static mut B_BUF: [u8; 64] = [0; 64];
static mut C_BUF: [u8; 64] = [0; 64];
static mut OUT_BUF: [u8; 64] = [0; 64];

#[inline(never)]
pub fn mix_four_streams(n: u8) {
    let mut pa: u16 = 0u16;
    let mut pb: u16 = 0u16;
    let mut pc: u16 = 0u16;
    let mut po: u16 = 0u16;
    for _i in 0u8..n {
        let v = A_BUF[pa] ^ B_BUF[pb] ^ C_BUF[pc];
        OUT_BUF[po] = v;
        pa = pa +% 1u16;
        pb = pb +% 2u16;
        pc = pc +% 3u16;
        po = po +% 1u16;
    }
}

pub fn main() -> u8 {
    for i in 0u8..32u8 {
        A_BUF[i] = i +% 1u8;
        B_BUF[i] = i *% 3u8;
        C_BUF[i] = i ^ 0x55u8;
    }
    mix_four_streams(8u8);
    OUT_BUF[0] +% OUT_BUF[1] +% OUT_BUF[7]
}
"#;
    let mut prog = aun_front::compile_str(0, src).expect("front #827 exx");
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
    .expect("z80 #827 exx");

    let fn_asm = out
        .asm_listing
        .split("\nmix_four_streams:\n")
        .nth(1)
        .unwrap_or_else(|| panic!("missing mix_four_streams:\n{}", out.asm_listing))
        .split("\n\n")
        .next()
        .unwrap();
    assert!(
        fn_asm.contains("exx"),
        "issue #827: allow_regs four-stream cursor loop should promote to shadow regs via VMIR exx:\n{fn_asm}"
    );

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["__aun_start"], 0, 500_000);
    let calc = |k: u8| -> u8 {
        let a = k.wrapping_add(1);
        let b = (k.wrapping_mul(2)).wrapping_mul(3);
        let c = (k.wrapping_mul(3)) ^ 0x55;
        a ^ b ^ c
    };
    let expected = calc(0).wrapping_add(calc(1)).wrapping_add(calc(7));
    assert_eq!(cpu.a, expected);
}

#[test]
fn issue829_delay_cycles_emits_protected_nop_and_djnz_waits() {
    let src = r#"
volatile static mut REG_ADDR: u8 @ 0xC000;
volatile static mut REG_DATA: u8 @ 0xC001;

#[inline(never)]
pub fn opn_write(reg: u8, val: u8) -> u8 {
    REG_ADDR = reg;
    delay_cycles(17u16);
    REG_DATA = val;
    delay_cycles(80u16);
    reg +% val
}

pub fn main() -> u8 {
    opn_write(0x28u8, 0x05u8)
}
"#;
    let mut prog = aun_front::compile_str(0, src).expect("front #829 delay_cycles");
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
    .expect("z80 #829 delay_cycles");

    let fn_asm = out
        .asm_listing
        .split("\nopn_write:\n")
        .nth(1)
        .unwrap_or_else(|| panic!("missing opn_write:\n{}", out.asm_listing))
        .split("\n\n")
        .next()
        .unwrap();
    // 17 T-states -> 5 NOPs (20 T-states); 80 T-states -> push bc; ld b, 5; djnz .; pop bc (88 T-states).
    assert_eq!(
        fn_asm.matches("\n    nop").count(),
        5,
        "expected 5 NOPs for delay_cycles(17):\n{fn_asm}"
    );
    assert!(
        fn_asm.contains("djnz "),
        "expected compact djnz loop for delay_cycles(80):\n{fn_asm}"
    );

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["__aun_start"], 0, 500_000);
    assert_eq!(cpu.a, 0x2Du8);
}

#[test]
fn issue826_bank_family_loop_and_polymorphic_nested_restore() {
    let src = r#"
target pc88sr : z80 {
    space MainRam @ 0x0100..0xBFFF;
    stack MainStack @ 0xBF80..0xBFFF;
    bank_group High64K @ 0xC000..0xFFFF {
        bank HighMainRam @ 0xC000..0xFFFF;
        bank VramB @ 0xC000..0xFFFF requires di;
        bank VramR @ 0xC000..0xFFFF requires di;
        bank VramG @ 0xC000..0xFFFF requires di;
        default HighMainRam;
        switch(to) {
            HighMainRam => { io_out(0x5F, 0x00); }
            VramB => { io_out(0x5C, 0x00); }
            VramR => { io_out(0x5D, 0x00); }
            VramG => { io_out(0x5E, 0x00); }
        }
    }
}

volatile static mut VRAM_CELL: u8 @ 0xC000;
static mut PLANE_VALS: [u8; 3] = [0x11u8, 0x22u8, 0x33u8];
static mut STEP_IDX: u8 = 0u8;

#[inline(never)]
#[requires(bank(VramB | VramR | VramG), di)]
pub fn draw_one_plane() {
    let idx = STEP_IDX;
    let v = with bank(HighMainRam) {
        PLANE_VALS[idx]
    };
    VRAM_CELL = v;
    STEP_IDX = idx +% 1u8;
}

pub fn main() -> u8 {
    for plane in [VramB, VramR, VramG] {
        with bank(plane) {
            draw_one_plane();
        }
    }
    STEP_IDX
}
"#;
    let mut prog = aun_front::compile_str(0, src).expect("front #826");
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
    .expect("z80 #826");

    // 1. Single copy of `draw_one_plane` (not duplicated 3x per plane).
    assert_eq!(
        out.asm_listing.matches("\ndraw_one_plane:\n").count(),
        1,
        "expected single copy of draw_one_plane:\n{}",
        out.asm_listing
    );
    let draw_asm = out
        .asm_listing
        .split("\ndraw_one_plane:\n")
        .nth(1)
        .unwrap()
        .split("\n\n")
        .next()
        .unwrap();
    // 2. Nested `with bank(HighMainRam)` inside `draw_one_plane` must NOT emit `ei`!
    assert!(
        !draw_asm.contains("\n    ei"),
        "nested with bank(HighMainRam) inside di polymorphic fn must not emit ei:\n{draw_asm}"
    );
    // 3. `draw_one_plane` switches to HighMainRam (port 0x5F) and restores VramB/R/G via the
    //    shared outlined `__aun_bank_switch_High64K` helper (#826/#833).
    assert!(
        draw_asm.contains("out (0x5F), a") || draw_asm.contains("out (95), a"),
        "expected HighMainRam switch in draw_one_plane:\n{draw_asm}"
    );
    assert!(
        draw_asm.contains("call __aun_bank_switch_High64K"),
        "expected outlined __aun_bank_switch_High64K call in draw_one_plane:\n{draw_asm}"
    );
    let sw_asm = out
        .asm_listing
        .split("\n__aun_bank_switch_High64K:\n")
        .nth(1)
        .unwrap_or_else(|| panic!("missing __aun_bank_switch_High64K:\n{}", out.asm_listing))
        .split("\n\n")
        .next()
        .unwrap();
    assert!(
        (sw_asm.contains("out (0x5C), a") || sw_asm.contains("out (92), a"))
            && (sw_asm.contains("out (0x5D), a") || sw_asm.contains("out (93), a"))
            && (sw_asm.contains("out (0x5E), a") || sw_asm.contains("out (94), a")),
        "expected VramB/VramR/VramG switch arms in __aun_bank_switch_High64K:\n{sw_asm}"
    );
    // 4. #833: `main` hoists `di` before the `for plane in [...]` loop and restores HighMainRam + `ei` once after.
    let main_asm = out
        .asm_listing
        .split("\nmain:\n")
        .nth(1)
        .unwrap()
        .split("\n\n")
        .next()
        .unwrap();
    assert_eq!(
        main_asm.lines().filter(|l| l.trim() == "di").count(),
        1,
        "issue #833: expected single hoisted di in main:\n{main_asm}"
    );
    assert_eq!(
        main_asm.lines().filter(|l| l.trim() == "ei").count(),
        1,
        "issue #833: expected single hoisted ei in main:\n{main_asm}"
    );
    assert!(
        main_asm.contains("call __aun_bank_switch_High64K"),
        "issue #833: expected outlined dynamic switch call in main:\n{main_asm}"
    );
}

#[test]
fn issue828_vector_table_spurious_handler_and_dynamic_rearm() {
    let src = r#"
target pc88sr : z80 {
    space MainRam @ 0x0100..0xBFFF;
    stack MainStack @ 0xBF80..0xBFFF;
    interrupt_controller IrqCtrl {
        vector_table @ 0x0200, count = 8;
        rearm => { io_out(0xE4, G_IRQ_LEVEL); }
        source Vrtc @ im2(2);
    }
}

static mut G_IRQ_LEVEL: u8 = 0x08u8;
static mut VRTC_COUNT: u8 = 0u8;

#[interrupt(Vrtc)]
pub fn on_vrtc() {
    VRTC_COUNT = VRTC_COUNT +% 1u8;
}

pub fn main() -> u8 {
    VRTC_COUNT
}
"#;
    let prog = aun_front::compile_str(0, src).expect("front #828");
    let out = aun_z80::compile_z80_with_options(
        &prog,
        &[],
        CompileOptions {
            code_origin: 0x0100,
            ram_base: 0x8000,
            ..CompileOptions::release()
        },
    )
    .expect("z80 #828");

    assert_eq!(out.symbols["__aun_vector_table"], 0x0200);
    let on_vrtc_addr = out.symbols["on_vrtc"];
    let spurious_addr = out.symbols["__aun_spurious_isr"];
    let tbl_off = (0x0200 - out.code_origin) as usize;
    for slot in 0..8usize {
        let entry = u16::from_le_bytes([
            out.resident_bin[tbl_off + slot * 2],
            out.resident_bin[tbl_off + slot * 2 + 1],
        ]);
        let expected = if slot == 2 {
            on_vrtc_addr
        } else {
            spurious_addr
        };
        assert_eq!(
            entry, expected,
            "IM 2 vector slot {slot} mismatch (got 0x{entry:04X}, expected 0x{expected:04X})"
        );
    }

    // Check spurious handler emits push af / ld a, (G_IRQ_LEVEL) / out (0xE4), a / pop af / ei / reti
    let spurious_asm = out
        .asm_listing
        .split("\n__aun_spurious_isr:\n")
        .nth(1)
        .unwrap_or_else(|| panic!("missing __aun_spurious_isr:\n{}", out.asm_listing))
        .split("\n\n")
        .next()
        .unwrap();
    assert!(
        spurious_asm.contains("push af")
            && spurious_asm.contains("ld a, (G_IRQ_LEVEL)")
            && (spurious_asm.contains("out (0xE4), a") || spurious_asm.contains("out (228), a"))
            && spurious_asm.contains("pop af")
            && spurious_asm.contains("ei")
            && spurious_asm.contains("reti"),
        "unexpected __aun_spurious_isr:\n{spurious_asm}"
    );

    // Check on_vrtc inherits controller-level default rearm
    let vrtc_asm = out
        .asm_listing
        .split("\non_vrtc:\n")
        .nth(1)
        .unwrap()
        .split("\n\n")
        .next()
        .unwrap();
    assert!(
        vrtc_asm.contains("ld a, (G_IRQ_LEVEL)")
            && (vrtc_asm.contains("out (0xE4), a") || vrtc_asm.contains("out (228), a")),
        "expected on_vrtc to inherit controller-level rearm:\n{vrtc_asm}"
    );

    // Check __aun_startup_init loads I = 0x02 and enables IM 2
    let init_asm = out
        .asm_listing
        .split("\n__aun_startup_init:\n")
        .nth(1)
        .unwrap()
        .split("\n\n")
        .next()
        .unwrap();
    assert!(
        init_asm.contains("ld i, a") && init_asm.contains("im 2"),
        "expected IM 2 setup in __aun_startup_init:\n{init_asm}"
    );
}

#[test]
fn issue828_no_startup_pins_entry_at_code_origin_without_stub() {
    let src = r#"
volatile static mut OUT_BYTE: u8 @ 0xD000;

#[entry]
pub fn boot_ipl() -> u8 {
    OUT_BYTE = 0x5Au8;
    0x5Au8
}
"#;
    let prog = aun_front::compile_str(0, src).expect("front #828 no_startup");
    let out = aun_z80::compile_z80_with_options(
        &prog,
        &[],
        CompileOptions {
            code_origin: 0xC000,
            ram_base: 0xD000,
            no_startup: true,
            ..CompileOptions::release()
        },
    )
    .expect("z80 #828 no_startup");

    assert!(!out.symbols.contains_key("__aun_start"));
    assert!(!out.symbols.contains_key("__aun_startup_init"));
    assert_eq!(out.symbols["boot_ipl"], 0xC000);
    assert!(
        out.resident_bin.len() <= 256,
        "expected boot sector <= 256B, got {}B",
        out.resident_bin.len()
    );

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[0xC000..0xC000 + out.resident_bin.len()].copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, 0xC000, 0, 50_000);
    assert_eq!(cpu.a, 0x5Au8);
    assert_eq!(cpu.ram[0xD000], 0x5Au8);
}

#[test]
fn issue830_nested_swap_boundary_child_packs_at_parent_payload_end() {
    let src = r#"
target pc88sr : z80 {
    space MainRam @ 0x0100..0xBFFF;
    stack MainStack @ 0xBF80..0xBFFF;
    on_swap(ops: &const [LoadOp]) => app_swap(ops);
}

fn app_swap(_ops: &const [LoadOp]) {}

static mut RET: u8 = 0u8;

#[dispatch(patchable)]
machine App {
    initial OpEd;
    #[swap_boundary(MainRam)]
    state OpEd;
    #[swap_boundary(MainRam)]
    state Play {
        initial Stage1;
        #[swap_boundary(MainRam)]
        state Stage1;
        #[swap_boundary(MainRam)]
        state Stage2;
    }

    transitions {
        OpEd -> Play::Stage1;
        Play::Stage1 -> Play::Stage2;
    }

    on OpEd {
        fn tick(&mut self) {
            RET = 1u8;
            transit Play::Stage1;
        }
    }
    on Play {
        #[inline(never)]
        fn helper(&mut self, x: u8) -> u8 { x +% 2u8 }
    }
    on Play::Stage1 {
        fn tick(&mut self) {
            let v = self.helper(3u8);
            RET = v;
            transit Play::Stage2;
        }
    }
    on Play::Stage2 {
        fn tick(&mut self) {
            RET = self.helper(4u8);
        }
    }
}

static mut G_APP: App = App::new();

pub fn main() -> u8 {
    G_APP.tick();
    RET
}
"#;
    let prog = aun_front::compile_str(0, src).expect("front #830");
    let out = aun_z80::compile_z80_with_options(
        &prog,
        &[],
        CompileOptions {
            code_origin: 0x0100,
            ram_base: 0x8000,
            overlay_load_align: 256,
            ..CompileOptions::release()
        },
    )
    .expect("z80 #830");

    let play = out
        .overlays
        .iter()
        .find(|o| o.state_name == "Play")
        .expect("Play overlay");
    let stage1 = out
        .overlays
        .iter()
        .find(|o| o.state_name == "Play::Stage1")
        .expect("Play::Stage1 overlay");
    assert_eq!(play.aligned_size % 256, 0);
    assert_eq!(stage1.aligned_size % 256, 0);
    assert_eq!(
        stage1.origin,
        play.origin.wrapping_add(play.bin.len() as u16),
        "issue #830: child overlay should pack at parent.origin + parent.size (got 0x{:04X}, expected 0x{:04X})",
        stage1.origin,
        play.origin.wrapping_add(play.bin.len() as u16)
    );
}

#[test]
fn issue831_startup_di_sp_bss_zero_fill_and_target_hook_dce_roots() {
    let src = r#"
target pc88sr : z80 {
    space MainRam @ 0x0100..0xBFFF;
    stack MainStack @ 0xBF80..0xBFFF;
    bank_group High64K @ 0xC000..0xFFFF {
        bank HighMainRam @ 0xC000..0xFFFF;
        bank VramB @ 0xC000..0xFFFF requires di;
        default HighMainRam;
        switch(to) {
            HighMainRam => { io_out(0x32, _g_p32_base); }
            VramB => { io_out(0x5C, 0x00); }
        }
    }
    interrupt_controller IrqCtrl {
        vector_table @ 0x0200, count = 8;
        rearm => { io_out(0xE4, _g_irq_level); }
        source Vrtc @ im2(2);
    }
}

// Referenced ONLY by target bank_group/interrupt_controller hooks — must survive DCE (#831).
static mut _g_p32_base: u8 = 0x10u8;
static mut _g_irq_level: u8 = 0x08u8;
static mut BSS_BUF: [u8; 4] = [0u8; 4];

#[interrupt(Vrtc)]
pub fn on_vrtc() {}

pub fn main() -> u8 {
    BSS_BUF[0] +% BSS_BUF[3]
}
"#;
    let prog = aun_front::compile_str(0, src).expect("front #831");
    let out = aun_z80::compile_z80_with_options(
        &prog,
        &[],
        CompileOptions {
            code_origin: 0x0100,
            ram_base: 0x8000,
            ..CompileOptions::release()
        },
    )
    .expect("z80 #831");

    // 1. Target-hook globals survived whole-program DCE.
    assert!(out.symbols.contains_key("_g_p32_base"));
    assert!(out.symbols.contains_key("_g_irq_level"));

    // 2. __aun_start emits `di` and `ld sp, 0xC000`.
    let start_asm = out
        .asm_listing
        .split("__aun_start:\n")
        .nth(1)
        .unwrap()
        .split("\n\n")
        .next()
        .unwrap();
    assert!(
        start_asm.contains("di") && start_asm.contains("ld sp, 0xC000"),
        "expected di + ld sp, 0xC000 in __aun_start:\n{start_asm}"
    );

    // 3. __aun_startup_init zeroes BSS even when RAM is pre-dirtied (warm boot).
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    let bss_addr = out.symbols["BSS_BUF"] as usize;
    cpu.ram[bss_addr] = 0xDE;
    cpu.ram[bss_addr + 1] = 0xAD;
    cpu.ram[bss_addr + 2] = 0xBE;
    cpu.ram[bss_addr + 3] = 0xEF;
    cpu.call(&mut hal, out.symbols["__aun_start"], 0, 100_000);
    assert_eq!(cpu.a, 0x00, "BSS should be zeroed by __aun_startup_init");
    assert_eq!(&cpu.ram[bss_addr..bss_addr + 4], &[0, 0, 0, 0]);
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
        rot_asm.contains("rrca") && !rot_asm.contains("and 0x80") && rot_asm.contains("jr nc"),
        "issue #834: expected rrca + jr nc without `and 0x80`:\n{rot_asm}"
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
fn issue835_delay_cycles_nop_only_preserves_param_e_without_ram_spill() {
    let src = r#"
#[inline(never)]
pub fn opn_write_repro(reg: u8, val: u8) {
    for _i in 0u8..16u8 {
        if (unsafe { io_in(0x44u8) } & 0x80u8) == 0u8 {
            break;
        }
    }
    unsafe { io_out(0x44u8, reg); }
    delay_cycles(17u16);
    unsafe { io_out(0x45u8, val); }
}

pub fn main() {
    opn_write_repro(0x28u8, 0x05u8);
}
"#;
    let mut prog = aun_front::compile_str(0, src).expect("front #835");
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
    .expect("z80 #835");

    let fn_asm = out
        .asm_listing
        .split("\nopn_write_repro:\n")
        .nth(1)
        .unwrap()
        .split("\n\n")
        .next()
        .unwrap();
    assert_eq!(
        fn_asm.matches("\n    nop").count(),
        5,
        "issue #835: expected 5 NOPs for delay_cycles(17):\n{fn_asm}"
    );
    let after_reg_out = fn_asm.split("out (0x44), a").nth(1).unwrap_or(fn_asm);
    assert!(
        !after_reg_out.contains("__aun_ram"),
        "issue #835: NOP-only delay_cycles(17) must not spill/reload param `val` via __aun_ram:\n{fn_asm}"
    );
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

    let fn_asm = out
        .asm_listing
        .split("\nsp_xor8_fast:\n")
        .nth(1)
        .unwrap()
        .split("\n\n")
        .next()
        .unwrap();

    assert!(
        fn_asm.contains("sla c\n    jr nc,")
            && fn_asm.contains("xor (hl)\n    ld (hl), a")
            && fn_asm.contains("add hl, de\n    djnz")
            && !fn_asm.contains("__aun_ram")
            && !fn_asm.contains("add ix, de"),
        "issue #837: sp_xor8_fast must fuse sla c; jr nc, hoist DE=80, keep g in HL and p in IX with 0 RAM spills:\n{fn_asm}"
    );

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
                || fn_asm.contains("sub (ix + 0)\n    jr nc,"))
            && !fn_asm.contains("cp d")
            && (fn_asm.contains("rrca\n    ld e, a") || fn_asm.contains("rrc c\n    jr nc,"))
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
