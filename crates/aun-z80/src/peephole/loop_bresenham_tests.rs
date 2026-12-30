use super::*;
use crate::lir::LirItem;
use crate::lir::{LirLine, Reg8};

fn parse_lines(src: &str) -> Vec<LirLine> {
    src.lines().map(LirLine::from).collect()
}

fn format_lines(lines: &[LirLine]) -> String {
    lines
        .iter()
        .map(LirLine::render_zilog)
        .collect::<Vec<_>>()
        .join("\n")
}

#[test]
fn issue932_horizontal_fill_hoists_hl_ptr_and_invariant_ld_a_c() {
    let lines = parse_lines(
        "__aun_ram = 0xE000\n\
         draw_line:\n\
             ld b, 8\n\
         draw_line_bb29:\n\
             ld hl, (__aun_ram + 2)\n\
             ld a, c\n\
             ld (hl), a\n\
             inc hl\n\
             ld (__aun_ram + 2), hl\n\
             djnz draw_line_bb29\n\
             ld hl, (__aun_ram + 2)\n\
             ld (hl), d\n\
             ret",
    );
    let mut priv_ranges = HashMap::new();
    priv_ranges.insert("draw_line".to_string(), vec![(0xE000, 0xE010)]);
    let out = hoist_loop_carried_hl_ptr_and_de_stride(&lines, &priv_ranges);
    let asm = format_lines(&out);
    let body = asm
        .split("draw_line_bb29:\n")
        .nth(1)
        .unwrap()
        .split("djnz draw_line_bb29")
        .next()
        .unwrap();
    assert!(
        !body.contains("__aun_ram + 2"),
        "loop body should not reload/store p:\n{asm}"
    );
    assert!(
        !body.contains("ld a, c"),
        "loop body should hoist invariant `ld a, c`:\n{asm}"
    );
    assert!(
        asm.contains("    ld hl, (__aun_ram + 2)\n    ld a, c\ndraw_line_bb29:"),
        "preheader should hoist both ptr load and `ld a, c`:\n{asm}"
    );
    assert!(
        asm.contains("djnz draw_line_bb29\n    ld (__aun_ram + 2), hl"),
        "post-loop should store updated HL back because p is read after:\n{asm}"
    );
}

#[test]
fn issue932_vertical_solid_hoists_ex_de_hl_mem_stride_and_ld_a_b() {
    let mut lines = parse_lines(
        "__aun_ram = 0xE000\n\
         draw_line:\n\
             ld c, 10\n\
         draw_line_bb39:\n\
             ex de, hl\n\
             ld a, b\n\
             ld (hl), a\n\
             ld de, (__aun_ram + 7)\n\
             add hl, de\n\
             ex de, hl\n\
             dec c\n\
             jr nz, draw_line_bb39\n\
             ret",
    );
    lines.last_mut().unwrap().annotations.live = Some(vec![]);
    let mut priv_ranges = HashMap::new();
    priv_ranges.insert("draw_line".to_string(), vec![(0xE000, 0xE010)]);
    let out = hoist_loop_carried_hl_ptr_and_de_stride(&lines, &priv_ranges);
    let asm = format_lines(&out);
    let body = asm
        .split("draw_line_bb39:\n")
        .nth(1)
        .unwrap()
        .split("jr nz, draw_line_bb39")
        .next()
        .unwrap();
    assert!(
        !body.contains("ex de, hl") && !body.contains("__aun_ram + 7") && !body.contains("ld a, b"),
        "vertical solid loop body should contain only ld (hl), a / add hl, de / dec c:\n{asm}"
    );
    assert!(
        asm.contains("    ex de, hl\n    ld de, (__aun_ram + 7)\n    ld a, b\ndraw_line_bb39:"),
        "preheader should hoist ex de, hl, stride load, and ld a, b:\n{asm}"
    );
}

#[test]
fn issue932_vertical_dashed_hoists_hl_across_ret_z_and_uncond_jr() {
    let mut lines = parse_lines(
        "__aun_ram = 0xE000\n\
         draw_line:\n\
             ld c, 10\n\
         draw_line_bb45:\n\
             ld a, c\n\
             or a\n\
             ret z\n\
             and 0x04\n\
             ld e, a\n\
             ld a, (__aun_ram + 3)\n\
             cp e\n\
             jr nz, draw_line_bb50\n\
             ld hl, (__aun_ram + 9)\n\
             ld a, b\n\
             ld (hl), a\n\
         draw_line_bb50:\n\
             ld hl, (__aun_ram + 9)\n\
             ld de, (__aun_ram + 7)\n\
             add hl, de\n\
             ld (__aun_ram + 9), hl\n\
             dec c\n\
             jr draw_line_bb45",
    );
    for line in &mut lines {
        if matches!(line.item, LirItem::Inst(LirInst::Ret(Some(_)))) {
            line.annotations.live = Some(vec![]);
        }
    }
    let mut priv_ranges = HashMap::new();
    priv_ranges.insert("draw_line".to_string(), vec![(0xE000, 0xE010)]);
    let out = hoist_loop_carried_hl_ptr_and_de_stride(&lines, &priv_ranges);
    let asm = format_lines(&out);
    let body = asm.split("draw_line_bb45:\n").nth(1).unwrap();
    assert!(
        !body.contains("__aun_ram + 9"),
        "vertical dashed loop body should not reload or store off:\n{asm}"
    );
    assert!(
        asm.contains("    ld hl, (__aun_ram + 9)\ndraw_line_bb45:"),
        "preheader should hoist ld hl, (__aun_ram + 9):\n{asm}"
    );
}

#[test]
fn issue932_rejects_hl_live_on_ret_z_and_external_entry() {
    let mut lines = parse_lines(
        "__aun_ram = 0xE000\n\
         draw_line:\n\
             ld c, 10\n\
         draw_line_bb45:\n\
             ld a, c\n\
             or a\n\
             ret z\n\
             ld hl, (__aun_ram + 9)\n\
             ld (hl), b\n\
             inc hl\n\
             ld (__aun_ram + 9), hl\n\
             dec c\n\
             jr draw_line_bb45",
    );
    for line in &mut lines {
        if matches!(line.item, LirItem::Inst(LirInst::Ret(Some(_)))) {
            line.annotations.live = Some(vec![Reg8::H, Reg8::L]);
        }
    }
    let mut priv_ranges = HashMap::new();
    priv_ranges.insert("draw_line".to_string(), vec![(0xE000, 0xE010)]);
    let out = hoist_loop_carried_hl_ptr_and_de_stride(&lines, &priv_ranges);
    assert_eq!(format_lines(&out), format_lines(&lines));

    let lines_ext = parse_lines(
        "__aun_ram = 0xE000\n\
         draw_line:\n\
             jr z, draw_line_bb29\n\
             ld b, 8\n\
         draw_line_bb29:\n\
             ld hl, (__aun_ram + 2)\n\
             ld a, c\n\
             ld (hl), a\n\
             inc hl\n\
             ld (__aun_ram + 2), hl\n\
             djnz draw_line_bb29\n\
             ret",
    );
    let out_ext = hoist_loop_carried_hl_ptr_and_de_stride(&lines_ext, &priv_ranges);
    assert_eq!(format_lines(&out_ext), format_lines(&lines_ext));
}

#[test]
fn issue932_horizontal_fill_hoists_when_hl_live_into_post_loop_bb31() {
    let lines = parse_lines(
        "__aun_ram = 0xE000\n\
         draw_line:\n\
             or a\n\
             jr nz, draw_line_bb32\n\
             ld (__aun_ram + 2), hl\n\
             ld a, e\n\
             ld d, a\n\
             dec a\n\
             ld b, a\n\
             ld a, 0x01\n\
             cp d\n\
             jr nc, draw_line_bb31\n\
             ld a, c\n\
         draw_line_bb29:\n\
             ld hl, (__aun_ram + 2)\n\
             ld (hl), a\n\
             inc hl\n\
             ld (__aun_ram + 2), hl\n\
             djnz draw_line_bb29\n\
         draw_line_bb31:\n\
             ld a, (__aun_ram + 1)\n\
             ld (hl), a\n\
             ret\n\
         draw_line_bb32:\n\
             ld hl, __aun_ram + 2\n\
             inc (hl)\n\
             ret",
    );
    let mut priv_ranges = HashMap::new();
    priv_ranges.insert("draw_line".to_string(), vec![(0xE000, 0xE010)]);
    let out = hoist_loop_carried_hl_ptr_and_de_stride(&lines, &priv_ranges);
    let asm = format_lines(&out);
    let body = asm
        .split("draw_line_bb29:\n")
        .nth(1)
        .unwrap()
        .split("djnz draw_line_bb29")
        .next()
        .unwrap();
    assert!(
        !body.contains("__aun_ram + 2"),
        "bb29 should hoist HL even when bb31 reads (hl) and disjoint bb32 takes addr:\n{asm}"
    );
    let pre = asm
        .split("draw_line_bb29:\n")
        .next()
        .unwrap()
        .split("jr nc, draw_line_bb31\n")
        .nth(1)
        .unwrap();
    assert!(
        !pre.contains("ld hl, (__aun_ram + 2)"),
        "bb29 preheader should skip redundant reload when HL already holds __aun_ram + 2:\n{asm}"
    );
}

#[test]
fn issue932_vertical_dashed_hoists_both_hl_and_de_when_xor_frees_e() {
    let mut lines = parse_lines(
        "__aun_ram = 0xE000\n\
         draw_line:\n\
             ld c, 10\n\
         draw_line_bb45:\n\
             ld a, c\n\
             or a\n\
             ret z\n\
             ld a, (__aun_ram + 3)\n\
             xor c\n\
             and 0x04\n\
             jr nz, draw_line_bb50\n\
             ld hl, (__aun_ram + 9)\n\
             ld a, b\n\
             ld (hl), a\n\
         draw_line_bb50:\n\
             ld hl, (__aun_ram + 9)\n\
             ld de, (__aun_ram + 7)\n\
             add hl, de\n\
             ld (__aun_ram + 9), hl\n\
             dec c\n\
             jr draw_line_bb45",
    );
    for line in &mut lines {
        if matches!(line.item, LirItem::Inst(LirInst::Ret(Some(_)))) {
            line.annotations.live = Some(vec![]);
        }
    }
    let mut priv_ranges = HashMap::new();
    priv_ranges.insert("draw_line".to_string(), vec![(0xE000, 0xE010)]);
    let out = hoist_loop_carried_hl_ptr_and_de_stride(&lines, &priv_ranges);
    let asm = format_lines(&out);
    let body = asm.split("draw_line_bb45:\n").nth(1).unwrap();
    assert!(
        !body.contains("__aun_ram + 9") && !body.contains("__aun_ram + 7"),
        "vertical dashed loop should hoist both HL=off and DE=sy:\n{asm}"
    );
}

#[test]
fn issue932_non_escaping_prior_hl_walk_does_not_block_bb29_cursor_hoist() {
    let lines = parse_lines(
        "__aun_ram = 0xE000\n\
         draw_line:\n\
             ld hl, __aun_ram + 2\n\
             ld a, (hl)\n\
             inc hl\n\
             ld (hl), a\n\
             inc hl\n\
             ld (hl), d\n\
         draw_line_bb9:\n\
             ld h, b\n\
             ld l, c\n\
             ld (__aun_ram + 2), hl\n\
             ld a, e\n\
             ld d, a\n\
             dec a\n\
             ld b, a\n\
             ld a, 0x01\n\
             cp d\n\
             jr nc, draw_line_bb31\n\
             ld a, c\n\
         draw_line_bb29:\n\
             ld hl, (__aun_ram + 2)\n\
             ld (hl), a\n\
             inc hl\n\
             ld (__aun_ram + 2), hl\n\
             djnz draw_line_bb29\n\
         draw_line_bb31:\n\
             ld a, (__aun_ram + 1)\n\
             ld (hl), a\n\
             ret ; @live=-",
    );
    let mut priv_ranges = HashMap::new();
    priv_ranges.insert("draw_line".to_string(), vec![(0xE000, 0xE010)]);
    let out = hoist_loop_carried_hl_ptr_and_de_stride(&lines, &priv_ranges);
    let asm = format_lines(&out);
    let after_bb9 = asm.split("draw_line_bb9:\n").nth(1).unwrap();
    assert!(
        !after_bb9.contains("__aun_ram + 2"),
        "issue #932: non-escaping prior HL walk must not block bb29 hoist or dead preheader store elimination:\n{asm}"
    );
}

#[test]
fn multiblock_djnz_cursor_preserves_exit_store_for_backward_continuation_jump() {
    let lines = parse_lines(
        "__aun_ram = 0xC000\n\
         main:\n\
             ld hl, 0x0000\n\
             ld (__aun_ram + 3), hl\n\
             ld b, 0x04\n\
             jr main_bb29\n\
         main_bb15:\n\
             ld de, (__aun_ram + 3)\n\
             ld h, d\n\
             ld l, e\n\
             ret ; @live=h,l\n\
         main_bb29:\n\
             ld de, 0x04D2\n\
         main_bb14:\n\
             ld hl, (__aun_ram + 3)\n\
             add hl, de\n\
             ld (__aun_ram + 3), hl\n\
             djnz main_bb14\n\
             jr main_bb15",
    );
    let priv_ranges = HashMap::from([("main".to_string(), vec![(0xC000, 0xC010)])]);
    let out = keep_multiblock_djnz_cursor_in_hl(&lines, &priv_ranges, false);
    let asm = format_lines(&out);
    let after_djnz = asm.split("djnz main_bb14\n").nth(1).unwrap();
    assert!(
        !asm.split("main_bb14:\n")
            .nth(1)
            .unwrap()
            .split("djnz main_bb14")
            .next()
            .unwrap()
            .contains("__aun_ram + 3"),
        "expected loop body to hoist (__aun_ram + 3) into HL:\n{asm}"
    );
    assert!(
        after_djnz.contains("ld (__aun_ram + 3), hl"),
        "out-of-line djnz loop jumping backward to main_bb15 must keep exit store:\n{asm}"
    );
}
