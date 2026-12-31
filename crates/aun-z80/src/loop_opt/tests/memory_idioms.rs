//! Loops and store runs that become block operations.

use super::*;

#[test]
fn osr_byte_copy_loop_iv_bound_exit_and_256b_static_struct_field() {
    let src = r#"
const HUD_WIDTH: u8 = 44u8;

pub struct HudWork {
line: [u8; 44],
dirty: u8,
}

static mut G_HUD: HudWork @ 0xF100;

pub struct HudOffset {
pad: [u8; 256],
line: [u8; 44],
}

static mut G_HUD_OFF: HudOffset @ 0xF000;

#[align(256)]
static mut G_HUD_RAM: HudWork = HudWork { line: [0u8; 44], dirty: 0u8 };

static mut G_PLAIN_ARR: [u8; 44] @ 0xF300;

pub struct UnalignedHud {
pad: [u8; 4],
line: [u8; 44],
}

static mut G_HUD_UNALIGNED: UnalignedHud @ 0xF100;

pub fn put_str_hud(pos_in: u8, s: &const [u8]) {
let mut pos: u8 = pos_in;
let n: u16 = s.len();
let mut i: u16 = 0u16;
while i < n && pos < HUD_WIDTH {
    let ch: u8 = s[i];
    if ch == 0u8 {
        i = n;
    } else {
        G_HUD.line[pos as u16] = ch;
        pos = pos +% 1u8;
        i = i +% 1u16;
    }
}
}

pub fn put_str_offset256(pos_in: u8, s: &const [u8]) {
let mut pos: u8 = pos_in;
let n: u16 = s.len();
let mut i: u16 = 0u16;
while i < n && pos < HUD_WIDTH {
    let ch: u8 = s[i];
    if ch == 0u8 {
        i = n;
    } else {
        G_HUD_OFF.line[pos as u16] = ch;
        pos = pos +% 1u8;
        i = i +% 1u16;
    }
}
}

pub fn put_str_ram256(pos_in: u8, s: &const [u8]) {
let mut pos: u8 = pos_in;
let n: u16 = s.len();
let mut i: u16 = 0u16;
while i < n && pos < HUD_WIDTH {
    let ch: u8 = s[i];
    if ch == 0u8 {
        i = n;
    } else {
        G_HUD_RAM.line[pos as u16] = ch;
        pos = pos +% 1u8;
        i = i +% 1u16;
    }
}
}

pub fn put_str_plain_arr(pos_in: u8, s: &const [u8]) {
let mut pos: u8 = pos_in;
let n: u16 = s.len();
let mut i: u16 = 0u16;
while i < n && pos < HUD_WIDTH {
    let ch: u8 = s[i];
    if ch == 0u8 {
        i = n;
    } else {
        G_PLAIN_ARR[pos as u16] = ch;
        pos = pos +% 1u8;
        i = i +% 1u16;
    }
}
}

pub fn put_str_unaligned(pos_in: u8, s: &const [u8]) {
let mut pos: u8 = pos_in;
let n: u16 = s.len();
let mut i: u16 = 0u16;
while i < n && pos < HUD_WIDTH {
    let ch: u8 = s[i];
    if ch == 0u8 {
        i = n;
    } else {
        G_HUD_UNALIGNED.line[pos as u16] = ch;
        pos = pos +% 1u8;
        i = i +% 1u16;
    }
}
}

// Negative soundness tests: MUST NOT become ByteCopyLoop!
pub fn bad_wrong_bound_assign(pos_in: u8, s: &const [u8], m: u16) {
let mut pos: u8 = pos_in;
let n: u16 = s.len();
let mut i: u16 = 0u16;
while i < n && pos < HUD_WIDTH {
    let ch: u8 = s[i];
    if ch == 0u8 {
        i = m;
    } else {
        G_HUD.line[pos as u16] = ch;
        pos = pos +% 1u8;
        i = i +% 1u16;
    }
}
}

pub fn bad_iv_live_out(pos_in: u8, s: &const [u8]) -> u16 {
let mut pos: u8 = pos_in;
let n: u16 = s.len();
let mut i: u16 = 0u16;
while i < n && pos < HUD_WIDTH {
    let ch: u8 = s[i];
    if ch == 0u8 {
        i = n;
    } else {
        G_HUD.line[pos as u16] = ch;
        pos = pos +% 1u8;
        i = i +% 1u16;
    }
}
i
}

pub fn bad_inclusive_equal_exit(pos_in: u8, s: &const [u8]) {
let mut pos: u8 = pos_in;
let mut i: u16 = 0u16;
while i <= 10u16 && pos < HUD_WIDTH {
    let ch: u8 = s[i];
    if ch == 0u8 {
        i = 10u16;
    } else {
        G_HUD.line[pos as u16] = ch;
        pos = pos +% 1u8;
        i = i +% 1u16;
    }
}
}

pub fn bad_side_effect_in_early_arm(pos_in: u8, s: &const [u8]) -> u8 {
let mut pos: u8 = pos_in;
let n: u16 = s.len();
let mut i: u16 = 0u16;
while i < n && pos < HUD_WIDTH {
    let ch: u8 = s[i];
    if ch == 0u8 {
        pos = pos +% 1u8;
        i = n;
    } else {
        G_HUD.line[pos as u16] = ch;
        pos = pos +% 1u8;
        i = i +% 1u16;
    }
}
pos
}
"#;
    for is_release in [false, true] {
        let mut prog = aun_front::compile_str(0, src).expect("front compile");
        aun_ir::opt::optimize_program(&mut prog);
        optimize_z80_program(&mut prog, is_release);
        aun_ir::verify::verify_program(&prog).expect("optimized MIR must pass verifier");

        let analysis = crate::analysis::ProgramAnalysis::analyze(&prog);
        let get_fa = |name: &str| {
            let idx = prog.functions.iter().position(|f| f.name == name).unwrap();
            (&prog.functions[idx], &analysis.fns[idx])
        };

        let (f_hud, fa_hud) = get_fa("put_str_hud");
        assert_eq!(
            fa_hud.byte_copy_loops.len(),
            1,
            "put_str_hud (release={is_release}) should trigger ByteCopyLoop:\n{:?}",
            f_hud.blocks
        );
        let bcl_hud = &fa_hud.byte_copy_loops[0];
        assert!(bcl_hud.is_u8_cnt);
        assert!(matches!(bcl_hud.sentinel, Some((0, true))));
        assert!(bcl_hud.inc_e_fixed, "0xF100 + 0 is 256B-aligned fixed");
        assert!(!bcl_hud.dst_live_out);

        let (_, fa_off) = get_fa("put_str_offset256");
        assert_eq!(fa_off.byte_copy_loops.len(), 1);
        assert!(
            fa_off.byte_copy_loops[0].inc_e_fixed,
            "0xF000 + 256 is 256B-aligned fixed"
        );

        let (_, fa_ram) = get_fa("put_str_ram256");
        assert_eq!(fa_ram.byte_copy_loops.len(), 1);
        assert!(
            fa_ram.byte_copy_loops[0].inc_e_ram_global,
            "#[align(256)] G_HUD_RAM.line at offset 0 should set inc_e_ram_global"
        );

        let (_, fa_arr) = get_fa("put_str_plain_arr");
        assert_eq!(fa_arr.byte_copy_loops.len(), 1);
        assert!(
            fa_arr.byte_copy_loops[0].inc_e_fixed,
            "0xF300 plain static array should set inc_e_fixed"
        );

        let (_, fa_unaligned) = get_fa("put_str_unaligned");
        assert_eq!(fa_unaligned.byte_copy_loops.len(), 1);
        assert!(
            !fa_unaligned.byte_copy_loops[0].inc_e_fixed,
            "0xF100 + 4 is NOT 256B-aligned, must use inc de"
        );

        for bad in [
            "bad_wrong_bound_assign",
            "bad_iv_live_out",
            "bad_inclusive_equal_exit",
            "bad_side_effect_in_early_arm",
        ] {
            let (_, fa_bad) = get_fa(bad);
            assert!(
                fa_bad.byte_copy_loops.is_empty(),
                "{bad} (release={is_release}) must NOT trigger ByteCopyLoop"
            );
        }
    }
}

#[test]
fn ch_reset_multi_memset_and_span_coalesces() {
    let src = r#"
struct Ch {
active: u8,
ptr: u16,
base: u16,
voice_tbl: u16,
wait: u16,
gate: u16,
q: u8,
vol: u8,
f1: u8,
f2: u8,
f3: u8,
f4: u8,
f5: u8,
f6: u8,
f7: u8,
f8: u8,
ssg_nfreq: u8,
detune: i16,
sweep: i16,
cur_freq: u16,
cur_blk: u8,
fm_con: u8,
fm_tl: [u8; 4],
rep_sp: u8,
rep_cnt: [u8; 4],
lfo: [u8; 12],
}
pub fn ch_reset_test(c: &mut Ch, base: u16, vtbl: u16, off: u16) {
c.active = if off != 0u16 { 1u8 } else { 0u8 };
c.base = base;
c.ptr = base +% off;
c.voice_tbl = vtbl;
c.wait = 1u16;
c.gate = 0u16;
c.q = 7u8;
c.vol = 12u8;
c.f1 = 0u8;
c.f2 = 0u8;
c.f3 = 0u8;
c.f4 = 0u8;
c.f5 = 0u8;
c.f6 = 0u8;
c.f7 = 0u8;
c.f8 = 0u8;
c.ssg_nfreq = 12u8;
c.detune = 0i16;
c.sweep = 0i16;
c.cur_freq = 256u16;
c.cur_blk = 4u8;
c.fm_con = 4u8;
let mut i: u8 = 0u8;
while i < 4u8 {
    c.fm_tl[i] = 0u8;
    c.rep_cnt[i] = 0u8;
    i = i +% 1u8;
}
c.rep_sp = 0u8;
}
"#;
    let mut prog = aun_front::compile_str(0, src).unwrap();
    aun_ir::opt::optimize_program(&mut prog);
    optimize_z80_program(&mut prog, true);
    aun_ir::verify::verify_program(&prog).expect("ch_reset_test IR verifies");
    let f = &prog.functions[0];
    let memsets: Vec<_> = f
        .blocks
        .iter()
        .flat_map(|b| &b.insts)
        .filter(|i| matches!(i, IrInst::MemSet { .. }))
        .collect();
    assert!(
        memsets
            .iter()
            .any(|i| matches!(i, IrInst::MemSet { len, .. } if *len >= 30)),
        "blocks={:#?}",
        f.blocks
    );
}
