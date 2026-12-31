//! Inlining, outlining and per-function optimization goals.

use super::*;

#[test]
fn issue722_single_call_site_mut_helper_is_inlined_in_size_and_speed() {
    let src = r#"
struct Ball { active: bool, x: i16, y: i16, vx: i16, held: u8 }
struct Ride { step: u8, spd: u8, mask: u8 }
static mut BALLS: [Ball; 3] = [Ball { active: false, x: 0i16, y: 0i16, vx: 0i16, held: 0u8 }; 3];
static mut RIDE: [Ride; 3] = [Ride { step: 0u8, spd: 0u8, mask: 0u8 }; 3];
static mut RID: [u8; 3] = [0u8; 3];
static mut CD: [u8; 3] = [0u8; 3];
const TX: [i16; 32] = [0i16; 32];
const TY: [i16; 32] = [0i16; 32];
const NODE: [u8; 32] = [0u8; 32];

#[inline(never)]
fn ext(a: u8, d: i8) { CD[0] = a +% (d as u8); }
#[inline(never)]
fn mul(a: i16, b: i16) -> i16 { a +% b }

fn ride(b: &mut Ball, rr: &mut Ride, bi: u8 in 0..=2, rid: u8) {
    let base: u8 = if rid == 2u8 { 16u8 } else { 0u8 };
    let ns: u8 = rr.step +| rr.spd;
    let mut nx: i16 = 0i16;
    let mut ny: i16 = 0i16;
    if ns >= 240u8 {
        RID[bi] = 0u8;
        CD[bi] = 14u8;
        b.held = 0u8;
        nx = TX[base +% 15u8];
        ny = TY[base +% 15u8];
        b.vx = if rid == 1u8 { 422i16 } else { -422i16 };
    } else {
        rr.step = ns;
        let idx: u8 = base +% (ns >> 4u8);
        let f: i16 = ((ns & 0x0Fu8) as i16) << 4i16;
        nx = TX[idx] +% mul(TX[idx +% 1u8] -% TX[idx], f);
        ny = TY[idx] +% mul(TY[idx +% 1u8] -% TY[idx], f);
        let node: u8 = NODE[idx];
        if node < 5u8 {
            let nbit: u8 = 1u8 << node;
            if (rr.mask & nbit) == 0u8 {
                rr.mask = rr.mask | nbit;
                ext(node, if rid == 1u8 { -1i8 } else { 1i8 });
            }
        }
    }
    b.x = nx;
    b.y = ny;
}

pub fn main() {
    for bi in 0u8..3u8 {
        let rid: u8 = RID[bi];
        if rid == 0u8 { continue; }
        let b: &mut Ball = &mut BALLS[bi];
        if !b.active { RID[bi] = 0u8; continue; }
        ride(b, &mut RIDE[bi], bi, rid);
    }
}
"#;
    for goal in [aun_ir::OptGoal::Size, aun_ir::OptGoal::Speed] {
        let mut prog = aun_front::compile_str(0, src).unwrap();
        prog.opt_goal = goal;
        let (asm, _, _) = aun_z80::compile_z80_sdasz80(
            "issue722",
            &prog,
            CompileOptions {
                ram_base: 0xC000,
                ..CompileOptions::release()
            },
        )
        .unwrap();
        assert!(
            !asm.contains("call ride") && !asm.contains("\nride:\n"),
            "issue #722 ({goal:?}): single-call-site `&mut` helper `ride` should be inlined:\n{asm}"
        );
    }
}

#[test]
fn z80_e2e_issue648_no_6byte_outliner_stubs_in_s5a_dec3() {
    let src = r#"
static mut TIMERS: [u8; 6] = [3, 0, 5, 1, 2, 0];

#[inline(never)]
fn dec3(t: &mut [u8; 3]) {
    t[0] = t[0] -| 1u8;
    t[1] = t[1] -| 1u8;
    t[2] = t[2] -| 1u8;
}

#[inline(never)]
fn dec3_b(t: &mut [u8; 3]) {
    t[0] = t[0] -| 1u8;
    t[1] = t[1] -| 1u8;
    t[2] = t[2] -| 1u8;
}

pub fn main() -> u8 {
    let mut a: [u8; 3] = [3u8, 0u8, 5u8];
    let mut b: [u8; 3] = [1u8, 2u8, 0u8];
    dec3(&mut a);
    dec3_b(&mut b);
    TIMERS[0] = a[0];
    TIMERS[1] = a[1];
    TIMERS[2] = a[2];
    TIMERS[3] = b[0];
    TIMERS[4] = b[1];
    TIMERS[5] = b[2];
    TIMERS[0] +% TIMERS[1] +% TIMERS[2] +% TIMERS[3] +% TIMERS[4] +% TIMERS[5]
}
"#;
    for opt_goal in [aun_ir::OptGoal::Speed, aun_ir::OptGoal::Size] {
        let mut prog = aun_front::compile_str(0, src).expect("front #648");
        prog.opt_goal = opt_goal;
        let out = aun_z80::compile_z80_with_options(
            &prog,
            &[],
            CompileOptions {
                code_origin: 0x0100,
                ram_base: 0xC000,
                ..CompileOptions::release()
            },
        )
        .expect("bin #648");
        let dec3_start = out
            .asm_listing
            .find("dec3:\n")
            .expect("dec3 label in listing");
        let dec3_rest = &out.asm_listing[dec3_start..];
        let dec3_end = dec3_rest.find("\n\n").unwrap_or(dec3_rest.len());
        let dec3_asm = &dec3_rest[..dec3_end];
        assert!(
            !dec3_asm.contains("__aun_out_"),
            "issue #648: dec3 must not call 6-byte outlined stub (opt_goal={opt_goal:?}):\n{dec3_asm}"
        );
        let mut cpu = Z80::new();
        let mut hal = MockHal::default();
        cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
            .copy_from_slice(&out.resident_bin);
        cpu.call(&mut hal, out.symbols["main"], 0, 200_000);
        // [3,0,5,1,2,0] -> [2,0,4,0,1,0] -> sum = 7
        assert_eq!(cpu.a, 7, "opt_goal={opt_goal:?}");
    }
}

#[test]
fn issue815_size_mode_outlines_shared_bank_enter_exit_helpers() {
    let src = r#"
#[space(VramAlu)]
volatile static mut GVRAM_ALU: [u8; 256] @ 0xC000;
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
            HighMainRam => {
                io_out(0xF5, 0x00);
                io_out(0xF1, _g_p32_base);
                io_out(0xF5, 0x00);
                io_out(0xF2, _g_irq_level);
            }
            VramAlu => {
                io_out(0xF4, _g_p32_base | 0x40);
                io_out(0xF4, 0x80);
            }
        }
    }
    interrupt_controller Pc88Int {
        disable => asm!("di");
        enable => asm!("ei");
    }
}

#[inline(never)]
pub fn f1(off: u16) {
    with bank(VramAlu) {
        io_out(0xF4u8, 0x07u8);
        GVRAM_ALU[off] = 0xAAu8;
    }
}

#[inline(never)]
pub fn f2(off: u16) {
    with bank(VramAlu) {
        io_out(0xF4u8, 0x00u8);
        GVRAM_ALU[off] = 0x55u8;
    }
}

pub fn main() {
    f1(1u16);
    f2(2u16);
}
"#;
    let mut prog = aun_front::compile_str(0, src).expect("front #815");
    prog.opt_goal = aun_ir::OptGoal::Size;
    // Exercise VMIR directly even when the hybrid cost comparison selects legacy.
    for (goal, origin, shared) in [
        (aun_ir::OptGoal::Speed, 0x0100, false),
        (aun_ir::OptGoal::Size, 0xc000, false),
        (aun_ir::OptGoal::Size, 0x0100, true),
    ] {
        prog.opt_goal = goal;
        let analysis = aun_z80::analysis::ProgramAnalysis::analyze_with_options(
            &prog,
            &CompileOptions {
                code_origin: origin,
                ..CompileOptions::release()
            },
        );
        let f = prog.functions.iter().find(|f| f.name == "f1").unwrap();
        let vmir = aun_z80::vmir::isel::lower_mir_to_vmir(
            &prog,
            f,
            &analysis.fns[f.id as usize],
            &analysis.fns,
            &analysis.fn_clobbers,
            false,
            false,
        )
        .unwrap();
        let calls = vmir.blocks.iter().flat_map(|b| &b.insts).filter(|i|
            matches!(i, aun_z80::vmir::VmirInst::Call {target, ..} if target.starts_with("__aun_bank_"))
        ).count();
        assert_eq!(calls, if shared { 2 } else { 0 });
    }
    let out = aun_z80::compile_z80_with_options(
        &prog,
        &[],
        CompileOptions {
            code_origin: 0x0100,
            ram_base: 0x8000,
            ..CompileOptions::release()
        },
    )
    .expect("z80 #815");
    assert!(
        out.asm_listing
            .contains("__aun_bank_enter_HighWindow_VramAlu_di:")
            && out
                .asm_listing
                .contains("__aun_bank_exit_HighWindow_HighMainRam_ei:")
            && out
                .asm_listing
                .contains("call __aun_bank_enter_HighWindow_VramAlu_di")
            && out
                .asm_listing
                .contains("jp __aun_bank_exit_HighWindow_HighMainRam_ei"),
        "issue #815: size mode should share bank enter/exit helpers and tail-jump exit:\n{}",
        out.asm_listing
    );
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["__aun_start"], 0, 500_000);
    assert_eq!(cpu.ram[0xC001], 0xAA);
    assert_eq!(cpu.ram[0xC002], 0x55);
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
fn issue876_hot_caller_avoids_bank_exit_ei_call_sharing() {
    let src = r#"
        target pc88 : z80 {
            space MainRam @ 0x0100..0xBFFF;
            stack MainStack @ 0xBE00..0xBFFF;
            bank_group HighWindow @ 0xC000..0xFFFF {
                bank HighMainRam @ 0xC000..0xFFFF;
                bank VramAlu @ 0xC000..0xFFFF requires di;
                default HighMainRam;
                switch(to) {
                    HighMainRam => { io_out(0x35, 0x00); io_out(0x5F, 0x00); io_out(0x5E, 0x00); }
                    VramAlu     => { io_out(0x35, 0x80); io_out(0x34, 0xFF); }
                }
            }
        }

        #[space(VramAlu)]
        static mut GVRAM: [u8; 64] @ 0xC000;

        #[hot]
        #[inline(never)]
        fn hot_touch1(i: u8) {
            with bank(VramAlu) { GVRAM[i as u16] = 0x11u8; }
        }

        #[hot]
        #[inline(never)]
        fn hot_touch2(i: u8) {
            with bank(VramAlu) { GVRAM[i as u16] = 0x22u8; }
        }

        #[inline(never)]
        fn di_touch1(i: u8) {
            critical { with bank(VramAlu) { GVRAM[i as u16] = 0x33u8; } }
        }

        #[inline(never)]
        fn di_touch2(i: u8) {
            critical { with bank(VramAlu) { GVRAM[i as u16] = 0x44u8; } }
        }

        pub fn main() -> u8 {
            hot_touch1(0u8);
            hot_touch2(1u8);
            di_touch1(2u8);
            di_touch2(3u8);
            1u8
        }
    "#;
    let mut prog = aun_front::compile_str(0, src).expect("front #876");
    prog.opt_goal = aun_ir::OptGoal::Size;
    let opts = CompileOptions {
        code_origin: 0x0100,
        ram_base: 0x8000,
        ..CompileOptions::release()
    };
    let out = aun_z80::compile_z80_with_options(&prog, &[], opts).expect("compile #876");
    let ei_helper = out
        .asm_listing
        .split("\n__aun_bank_exit_HighWindow_HighMainRam_ei")
        .nth(1)
        .unwrap_or("")
        .split("\n\n")
        .next()
        .unwrap_or("");
    assert!(
        !ei_helper.is_empty() && !ei_helper.contains("call __aun_bank_exit_"),
        "issue #876: bank_exit_ei helper called from #[hot] must not pay +27 T call sharing:\n{ei_helper}"
    );
}

#[test]
fn issue879_hot_overrides_size_goal_locally() {
    let src = r#"
        static mut SRC: [u8; 16];
        static mut DST_HOT: [u8; 16];
        static mut DST_COLD: [u8; 16];

        #[hot]
        #[inline(never)]
        fn copy8_hot(src: u16, dst: u16) {
            unsafe {
                for i in 0u8..12u8 {
                    mem_write_u8(dst +% (i as u16), mem_read_u8(src +% (i as u16)));
                }
            }
        }

        #[inline(never)]
        fn copy8_size(src: u16, dst: u16) {
            unsafe {
                for i in 0u8..12u8 {
                    mem_write_u8(dst +% (i as u16), mem_read_u8(src +% (i as u16)));
                }
            }
        }

        pub fn main() -> u8 {
            for i in 0u8..12u8 {
                SRC[i as u16] = i +% 0x40u8;
            }
            copy8_hot(&SRC[0] as u16, &DST_HOT[0] as u16);
            copy8_size(&SRC[0] as u16, &DST_COLD[0] as u16);
            if DST_HOT[0] == 0x40u8
                && DST_HOT[11] == 0x4Bu8
                && DST_COLD[0] == 0x40u8
                && DST_COLD[11] == 0x4Bu8
            {
                1u8
            } else {
                0u8
            }
        }
    "#;
    let mut prog = aun_front::compile_str(0, src).expect("front #879");
    prog.opt_goal = aun_ir::OptGoal::Size;
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("compile #879");
    let hot_asm = out
        .asm_listing
        .split("\ncopy8_hot:")
        .nth(1)
        .unwrap_or("")
        .split("\n\n")
        .next()
        .unwrap_or("");
    let size_asm = out
        .asm_listing
        .split("\ncopy8_size:")
        .nth(1)
        .unwrap_or("")
        .split("\n\n")
        .next()
        .unwrap_or("");
    assert!(
        hot_asm.lines().filter(|l| l.trim() == "ldi").count() >= 12
            && !hot_asm.contains("\n    ldir\n"),
        "issue #879: #[hot] copy8_hot must unroll to 12x ldi even under OptGoal::Size:\n{hot_asm}"
    );
    assert!(
        size_asm.contains("\n    ldir\n"),
        "issue #879: non-hot copy8_size must remain compact ldir under OptGoal::Size:\n{size_asm}"
    );
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["__aun_start"], 0, 50_000);
    assert_eq!(cpu.a, 1, "issue #879: Z80 VM execution must return 1");
}

#[test]
fn issue894_hot_fn_skips_all_size_mode_outlining() {
    let src = r#"
        static mut TBL: [u16; 8] = [10u16, 20u16, 30u16, 40u16, 50u16, 60u16, 70u16, 80u16];
        static mut ACC: u16 = 0u16;

        #[hot]
        #[inline(never)]
        pub fn hot_step(a: u8, b: u8, c: u8) -> u16 {
            let x = TBL[a & 7u8] +% TBL[b & 7u8] +% 0x1234u16;
            ACC = x;
            let y = TBL[b & 7u8] +% TBL[c & 7u8] +% 0x1234u16;
            ACC = ACC +% y;
            let z = TBL[c & 7u8] +% TBL[a & 7u8] +% 0x1234u16;
            ACC = ACC +% z;
            ACC
        }

        #[inline(never)]
        pub fn cold_step(a: u8, b: u8, c: u8) -> u16 {
            let x = TBL[a & 7u8] +% TBL[b & 7u8] +% 0x1234u16;
            ACC = x;
            let y = TBL[b & 7u8] +% TBL[c & 7u8] +% 0x1234u16;
            ACC = ACC +% y;
            let z = TBL[c & 7u8] +% TBL[a & 7u8] +% 0x1234u16;
            ACC = ACC +% z;
            ACC
        }

        pub fn main() -> u8 {
            let r1 = hot_step(1u8, 2u8, 3u8);
            let r2 = cold_step(1u8, 2u8, 3u8);
            if r1 == r2 && r1 != 0u16 { 1u8 } else { 0u8 }
        }
    "#;
    let mut prog = aun_front::compile_str(0, src).expect("front #894");
    prog.opt_goal = aun_ir::OptGoal::Size;
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("compile #894");
    let hot_asm = out
        .asm_listing
        .split("\nhot_step:")
        .nth(1)
        .unwrap_or("")
        .split("\n\n")
        .next()
        .unwrap_or("");
    assert!(
        !hot_asm.contains("__aun_out_") && !hot_asm.contains("jp "),
        "issue #894: #[hot] function must skip all size-mode outlining and tail-merging:\n{hot_asm}"
    );
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["__aun_start"], 0, 50_000);
    assert_eq!(cpu.a, 1, "issue #894: Z80 VM execution must return 1");
}
