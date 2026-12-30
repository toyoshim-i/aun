use super::super::buffer::LineBuffer;
use super::{fold_adjacent_hl_sym_addrs_final, optimize_lines};
use crate::lir::LirLine;

fn optimize_str(asm: &str) -> (String, bool) {
    let norm: Vec<String> = asm
        .lines()
        .map(|s| {
            if let Some((code, cmt)) = s.split_once(';')
                && (cmt.contains("@live=") || cmt.contains("@uses="))
            {
                let cmt = cmt
                    .replace("hl", "h,l")
                    .replace("de", "d,e")
                    .replace("bc", "b,c");
                format!("{code};{cmt}")
            } else {
                s.to_string()
            }
        })
        .collect();
    let mut lir = LirLine::parse_legacy_lines(&norm);
    let changed = optimize_lines(&mut lir, None);
    let buf = LineBuffer::from(lir);
    let (buf, changed_rmw) = super::super::opt_wave_ext::fold_mem_inc_dec_to_hl(&buf);
    let final_buf = fold_adjacent_hl_sym_addrs_final(&buf);
    let final_lines = LirLine::into_legacy_lines(final_buf.into_vec());
    let orig_lines: Vec<String> = asm.lines().map(String::from).collect();
    let changed_final = final_lines != orig_lines;
    (
        final_lines.join("\n"),
        changed || changed_rmw || changed_final,
    )
}

#[test]
fn issue459_add_imm_loop_spill_hl_bc_roundtrip_and_page_step() {
    let asm = [
        "hud_score_digits_add_u16_bb24:",
        "    ld a, b",
        "    dec a",
        "    ld (__aun_ram + 563), a",
        "    add a, 0x04",
        "    add a, 0x2C",
        "    ld l, a",
        "    ld h, 0xF1",
        "    ld (hl), 0x30",
        "    ld a, (__aun_ram + 563)",
        "    ld b, a",
        "    dec ix",
        "    or a",
        "    jr nz, hud_score_digits_add_u16_bb24",
        "    ret ; @live=",
        "hud_div60_range:",
        "    ld (__aun_ram + 555), bc",
        "    ld b, h",
        "    ld c, l",
        "    ld a, e",
        "    or a",
        "    jr nz, hud_div60_range_bb1",
        "    ld l, c",
        "    ld h, b",
        "    ld de, 0x001E",
        "    call __aun_udiv16 ; @live=hl,de",
        "    ret ; @live=hl",
        "hud_div60_range_bb1:",
        "    ld a, b",
        "    or c",
        "    jr z, hud_div60_range_bb4",
        "    ld h, b",
        "    ld l, c",
        "    ret ; @live=hl",
        "hud_div60_range_bb4:",
        "    ld hl, 0x0000",
        "    ret ; @live=hl",
        "hud_update_hand_bb36:",
        "    ld a, c",
        "    add a, 0x03",
        "    ld l, a",
        "    ld h, 0xF1",
        "    ld (hl), e",
        "    ld a, c",
        "    add a, 0x04",
        "    ld l, a",
        "    ld h, 0xF1",
        "    ld (hl), 0x5D",
        "    ret ; @live=",
    ]
    .join("\n");

    let (opt, changed) = optimize_str(&asm);
    assert!(changed);
    // #459.1a: `add a, 0x04; add a, 0x2C` -> `add a, 0x30`
    assert!(opt.contains("add a, 0x30"), "expected add a, 0x30:\n{opt}");
    assert!(
        !opt.contains("add a, 0x04"),
        "unexpected add a, 0x04:\n{opt}"
    );
    // #459.1b: `ld (__aun_ram + 563), a` eliminated via `dec b; ld a, b`
    assert!(
        opt.contains("dec b\n    ld a, b"),
        "expected dec b; ld a, b:\n{opt}"
    );
    assert!(
        !opt.contains("__aun_ram + 563"),
        "spill should be gone:\n{opt}"
    );
    // #459.2: `HL -> BC -> HL` round-trip eliminated
    assert!(!opt.contains("ld b, h"), "ld b, h should be gone:\n{opt}");
    assert!(!opt.contains("ld l, c"), "ld l, c should be gone:\n{opt}");
    assert!(
        opt.contains("ld a, h\n    or l"),
        "expected ld a, h; or l:\n{opt}"
    );
    // #459.3: `0xF100 + c + 4` -> `inc l`
    assert!(
        opt.contains("ld (hl), e\n    inc l\n    ld (hl), 0x5D"),
        "expected inc l:\n{opt}"
    );
}

#[test]
fn issue460_rmw_u32_store_hoist_hl_adjacent_hl_xor_and_ex_de_hl() {
    let asm = [
        "test_rmw:",
        "    ld a, (__aun_ram + 719)",
        "    inc a",
        "    ld (__aun_ram + 719), a",
        "    ret ; @live=",
        "test_u32:",
        "    ld hl, (__aun_ram + 558)",
        "    ld de, 0x93E0",
        "    add hl, de",
        "    push hl",
        "    ld hl, (__aun_ram + 560)",
        "    ld de, 0x0004",
        "    adc hl, de",
        "    ex de, hl",
        "    pop hl",
        "    ld (__aun_ram + 558), hl",
        "    ex de, hl",
        "    ld (__aun_ram + 560), hl",
        "    ret ; @live=",
        "test_hoist_and_adj:",
        "    ld a, (__aun_ram + 721)",
        "    and b",
        "    jr nz, test_hoist_and_adj_bb43",
        "    ld hl, __aun_ram + 721",
        "    ld a, (hl)",
        "    or b",
        "    ld (hl), a",
        "    ld hl, __aun_ram + 720",
        "    inc (hl)",
        "test_hoist_and_adj_bb43:",
        "    ret ; @live=",
        "test_dead_xor_and_ex:",
        "    xor a",
        "    ld (0xF021), hl",
        "    ld hl, 0xF024",
        "    ld a, (hl)",
        "    ld d, h",
        "    ld e, l",
        "    call hud_put_2ch ; @live=a,de",
        "    ret ; @live=",
    ]
    .join("\n");

    let (opt, changed) = optimize_str(&asm);
    assert!(changed);
    // #460.1
    assert!(
        opt.contains("ld hl, __aun_ram + 719\n    inc (hl)"),
        "expected ld hl, __aun_ram + 719; inc (hl):\n{opt}"
    );
    // #460.2
    assert!(
        opt.contains("add hl, de\n    ld (__aun_ram + 558), hl\n    ld hl, (__aun_ram + 560)"),
        "expected direct low-word store preserving carry:\n{opt}"
    );
    assert!(!opt.contains("push hl"), "push hl should be gone:\n{opt}");
    // #460.3
    assert!(
        opt.contains("ld hl, __aun_ram + 721\n    ld a, (hl)\n    and b"),
        "expected hoisted ld hl, __aun_ram + 721:\n{opt}"
    );
    assert!(
        opt.contains("ld (hl), a\n    dec hl\n    inc (hl)"),
        "expected dec hl instead of ld hl, __aun_ram + 720:\n{opt}"
    );
    // #460.4
    assert!(!opt.contains("xor a"), "dead xor a should be gone:\n{opt}");
    assert!(
        opt.contains("ex de, hl\n    call hud_put_2ch"),
        "expected ex de, hl before call:\n{opt}"
    );
}

#[test]
fn issue458_rematerialize_readonly_global_loads_without_ram_copy() {
    let src = r#"
static mut G_CUR_TIME: u16 @ 0xEC8C = 0;
static mut G_PREV_TIME: u16 @ 0xECAD = 0;
static mut G_FLAG: u8 @ 0xEC89 = 0;
static mut G_OUT: u16 @ 0xF024 = 0;

pub fn hud_update_time_like(force: u8) {
let cur: u16 = G_CUR_TIME;
let prev: u16 = G_PREV_TIME;
let flg: u8 = G_FLAG;
if force != 0 || cur != prev {
    G_OUT = cur +% (flg as u16);
    G_PREV_TIME = cur;
}
}
"#;
    let mut program = aun_front::compile_str(0, src).expect("compile_str");
    aun_ir::opt::optimize_program(&mut program);
    let out = crate::compile_z80(&program).expect("compile_z80");
    let asm = &out.asm_listing;
    // #458: Fixed-address globals must NOT be copied into `__aun_ram` spill slots at entry!
    assert!(
        !asm.contains("ld hl, (0xEC8C)\n    ld (__aun_ram")
            && !asm.contains("ld hl, (0xECAD)\n    ld (__aun_ram")
            && !asm.contains("ld a, (0xEC89)\n    ld (__aun_ram"),
        "issue #458: expected zero global-to-__aun_ram spill copies:\n{asm}"
    );
}

#[test]
fn issue469_rematerialize_global_across_disjoint_ptr_arg_call_and_sibling_field() {
    let src = r#"
struct State {
a: u16,
b: u16,
}
struct Win {
lo: u8,
hi: u8,
}
struct Hud {
win: Win,
out: u16,
}
static mut G_STATE: State @ 0xEC8C = State { a: 0, b: 0 };
static mut G_HUD: Hud @ 0xF020 = Hud { win: Win { lo: 0, hi: 0 }, out: 0 };

#[inline(never)]
fn write_win(v: u16, w: &mut Win) {
w.lo = (v & 0xFF) as u8;
w.hi = (v >> 8) as u8;
}

pub fn hud_update_time_469(force: u8) {
let cur: u16 = G_STATE.a;
if force != 0 || cur != G_STATE.b {
    write_win(cur, &mut G_HUD.win);
    G_STATE.b = cur;
    G_HUD.out = cur;
}
}
"#;
    let mut program = aun_front::compile_str(0, src).expect("compile_str");
    aun_ir::opt::optimize_program(&mut program);
    let out = crate::compile_z80(&program).expect("compile_z80");
    let asm = &out.asm_listing;
    assert!(
        !asm.contains("ld hl, (0xEC8C)\n    ld (__aun_ram"),
        "issue #469: expected G_STATE.a (0xEC8C) to rematerialize across write_win(&mut G_HUD.win) and G_STATE.b write:\n{asm}"
    );
}

#[test]
fn issue472_rematerialize_global_across_osr_and_index_calls() {
    let src = r#"
struct CampaignState {
fev_mult: u8,
}
struct HudWork {
line: [u8; 44],
}
static mut G_CAMPAIGN: CampaignState @ 0xF020 = CampaignState { fev_mult: 0 };
#[align(256)]
static mut G_HUD: HudWork = HudWork { line: [0; 44] };

#[inline(never)]
pub fn hud_fill_blank() {
G_HUD.line = [b' '; 44];
}

#[inline(never)]
pub fn hud_put_str(pos: u8, s: &const [u8]) {
let mut p: u8 = pos;
for i in 0u16..s.len() {
    G_HUD.line[p] = s[i];
    p = p +% 1u8;
}
}

#[inline(never)]
pub fn hud_put_2d(pos: u8, val: u8) {
let tens: u8 = (val / 10u8) +% b'0';
let ones: u8 = (val % 10u8) +% b'0';
G_HUD.line[pos] = tens;
G_HUD.line[pos +% 1u8] = ones;
}

pub fn hud_update_hand_472() -> u8 {
let fm: u8 = G_CAMPAIGN.fev_mult;
hud_fill_blank();
hud_put_str(1u8, b"FEVER x .0   s");
hud_put_2d(8u8, fm >> 1u8);
let half: u8 = if (fm & 1u8) != 0u8 { b'5' } else { b'0' };
return half;
}
"#;
    let mut program = aun_front::compile_str(0, src).expect("compile_str");
    aun_ir::opt::optimize_program(&mut program);
    let out = crate::compile_z80(&program).expect("compile_z80");
    let asm = &out.asm_listing;
    assert!(
        !asm.contains("ld a, (0xF020)\n    ld (__aun_ram"),
        "issue #472: expected G_CAMPAIGN.fev_mult (0xF020) to rematerialize without __aun_ram spill:\n{asm}"
    );
}

#[test]
fn issue560_coalesce_pop_push_pairs_positive_and_negative_soundness() {
    use super::{LineBuffer, LirLine, coalesce_pop_push_pairs};
    // Positive: consecutive calls with dead BC/DE in between collapse both pop/push pairs.
    let pos = "\
foo:
push de
push bc
call f1 ; @uses=a,e
pop bc
pop de
push de
ld e, 0x05
ld a, 0x0A
push bc
call f2 ; @uses=a,e
pop bc
pop de
ret ; @live=a
";
    let buf = LineBuffer::from(LirLine::parse_legacy_lines(
        &pos.lines().map(String::from).collect::<Vec<_>>(),
    ));
    let (out, changed) = coalesce_pop_push_pairs(&buf);
    assert!(
        changed,
        "expected nested DE and BC pop/push pairs to coalesce"
    );
    let text = LirLine::into_legacy_lines(out.to_vec()).join("\n");
    assert_eq!(
        text.matches("push bc").count(),
        1,
        "expected 1 push bc:\n{text}"
    );
    assert_eq!(
        text.matches("pop bc").count(),
        1,
        "expected 1 pop bc:\n{text}"
    );
    assert_eq!(
        text.matches("push de").count(),
        1,
        "expected 1 push de:\n{text}"
    );
    assert_eq!(
        text.matches("pop de").count(),
        1,
        "expected 1 pop de:\n{text}"
    );

    // Negative 1: middle instruction reads B -> must NOT drop pop bc / push bc.
    let neg_mid = "\
foo:
push bc
call f1 ; @uses=a
pop bc
ld a, b
push bc
call f2 ; @uses=a
pop bc
ret ; @live=a
";
    let buf = LineBuffer::from(LirLine::parse_legacy_lines(
        &neg_mid.lines().map(String::from).collect::<Vec<_>>(),
    ));
    let (_, changed) = coalesce_pop_push_pairs(&buf);
    assert!(!changed, "must not coalesce when middle reads B");

    // Negative 2: post-push call reads B via @uses=a,b -> must NOT drop pop bc / push bc.
    let neg_after = "\
foo:
push bc
call f1 ; @uses=a
pop bc
ld a, 0x01
push bc
call f2 ; @uses=a,b
pop bc
ret ; @live=a
";
    let buf = LineBuffer::from(LirLine::parse_legacy_lines(
        &neg_after.lines().map(String::from).collect::<Vec<_>>(),
    ));
    let (_, changed) = coalesce_pop_push_pairs(&buf);
    assert!(
        !changed,
        "must not coalesce when callee reads B after push bc"
    );

    // Negative 3: unbalanced stack depth between pop bc and push bc -> must NOT coalesce.
    let neg_sp = "\
foo:
push bc
call f1 ; @uses=a
pop bc
push de
push bc
call f2 ; @uses=a
pop bc
pop de
ret ; @live=a
";
    let buf = LineBuffer::from(LirLine::parse_legacy_lines(
        &neg_sp.lines().map(String::from).collect::<Vec<_>>(),
    ));
    let (_, changed) = coalesce_pop_push_pairs(&buf);
    assert!(!changed, "must not coalesce across unbalanced push de");
}

#[test]
fn issue597_eliminates_adjacent_noop_push_pop_pairs() {
    use super::{LineBuffer, LirLine, coalesce_pop_push_pairs};

    let pos = "\
foo:
ld a, (hl)
push bc
push af
pop af
pop bc
sub 0x01
ret
";
    let buf = LineBuffer::from(LirLine::parse_legacy_lines(
        &pos.lines().map(String::from).collect::<Vec<_>>(),
    ));
    let (out, changed) = coalesce_pop_push_pairs(&buf);
    assert!(changed);
    let text = LirLine::into_legacy_lines(out.to_vec()).join("\n");
    assert!(
        !text.contains("push") && !text.contains("pop"),
        "adjacent nested push/pop pairs must be eliminated:\n{text}"
    );

    let neg_mismatch = "\
foo:
push hl
pop de
ret
";
    let buf = LineBuffer::from(LirLine::parse_legacy_lines(
        &neg_mismatch.lines().map(String::from).collect::<Vec<_>>(),
    ));
    let (_, changed) = coalesce_pop_push_pairs(&buf);
    assert!(!changed, "mismatched push hl; pop de must not be dropped");

    let neg_label = "\
foo:
push af
mid:
pop af
ret
";
    let buf = LineBuffer::from(LirLine::parse_legacy_lines(
        &neg_label.lines().map(String::from).collect::<Vec<_>>(),
    ));
    let (_, changed) = coalesce_pop_push_pairs(&buf);
    assert!(!changed, "must not drop push/pop across a label");
}

#[test]
fn issue934_forward_spilled_reg_reloads_and_drop_self_copy() {
    use super::{LirLine, forward_spilled_reg_reloads};

    // Example 2 from #934: `ld a, b; ld (__aun_ram + 43), a; ...; ld a, (__aun_ram + 43); ld b, a`
    // -> `ld a, b` (dropping both the RAM reload and the self-copy `ld b, a`).
    let asm = "\
foo:
ld a, b
ld (__aun_ram + 43), a
ld a, h
add a, 0xC0
ld h, a
ld (__aun_ram + 39), hl
ld a, (__aun_ram + 43)
ld b, a
ret
";
    let mut lines = LirLine::parse_legacy_lines(&asm.lines().map(String::from).collect::<Vec<_>>());
    assert!(forward_spilled_reg_reloads(&mut lines));
    let text = LirLine::into_legacy_lines(lines).join("\n");
    assert!(
        !text.contains("ld a, (__aun_ram + 43)") && !text.contains("ld b, a"),
        "#934: reload and self-copy should fold to `ld a, b`:\n{text}"
    );
    assert!(
        text.contains("ld (__aun_ram + 39), hl\n    ld a, b\nret"),
        "#934: expected `ld a, b` in place of reload+copy:\n{text}"
    );

    // Negative: if both A and B are modified in between (`inc b; xor a`), must NOT forward.
    let neg = "\
foo:
ld a, b
ld (__aun_ram + 43), a
inc b
xor a
ld a, (__aun_ram + 43)
ret
";
    let mut lines = LirLine::parse_legacy_lines(&neg.lines().map(String::from).collect::<Vec<_>>());
    assert!(
        !forward_spilled_reg_reloads(&mut lines),
        "must not forward from clobbered register B"
    );
}

#[test]
fn rule5b_preserves_push_bc_stack_arg_for_bcd_and_annotated_calls() {
    let bcd = "\
cvi32:
    ld de, (__aun_ram + 1)
    ld hl, (__aun_ram + 3)
    ld bc, __aun_ram
    push bc
    call __aun_bcd_from_1_i32
    pop bc
    ret
";
    let got_bcd = crate::peephole::optimize_asm(bcd);
    assert!(
        got_bcd.contains("push bc")
            && got_bcd.contains("call __aun_bcd_from_1_i32")
            && got_bcd.contains("pop bc"),
        "Rule 5b must NOT strip stack argument push/pop around __aun_bcd_from_*_i32:\n{got_bcd}"
    );

    let stack_arg = "\
caller:
    ld bc, 0x1234
    push bc
    call custom_stack_callee ; @stack_args
    pop bc
    ret
";
    let got_sa = crate::peephole::optimize_asm(stack_arg);
    assert!(
        got_sa.contains("push bc")
            && got_sa.contains("call custom_stack_callee")
            && got_sa.contains("pop bc"),
        "Rule 5b must NOT strip push/pop around @stack_args call:\n{got_sa}"
    );
}
