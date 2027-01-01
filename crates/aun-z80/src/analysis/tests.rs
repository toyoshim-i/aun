use super::*;

#[test]
fn locally_indexed_element_keeps_ix_across_inlined_alias() {
    for index_ty in ["u8", "u16"] {
        let src = format!(
            r#"
            struct Item {{ a: u16, b: u16, c: u16, d: u16 }}
            static mut ITEMS: [Item; 3];
            fn read(p: &Item) -> u16 {{ p.a +% p.b +% p.c +% p.d }}
            pub fn main(input: {index_ty}) -> u16 {{
                let index: {index_ty} = input +% 1{index_ty};
                let first: u16 = ITEMS[index].a;
                let middle: u16 = read(&ITEMS[index]);
                first +% middle +% ITEMS[index].d
            }}
        "#
        );
        let mut program = aun_front::compile_str(0, &src).unwrap();
        aun_ir::opt::optimize_program(&mut program);
        crate::loop_opt::optimize_z80_program(&mut program, true);
        let analysis = ProgramAnalysis::analyze(&program);
        let i = program
            .functions
            .iter()
            .position(|f| f.name == "main")
            .unwrap();
        let facts = &analysis.fns[i];
        let elem = facts
            .ix_static_elem
            .as_ref()
            .expect("keep element IX lifetime");
        assert!(elem.hoist_param.is_none(), "index is computed locally");
        assert!(
            !elem.alias_slots.is_empty(),
            "inlined reference shares element IX"
        );
        assert!(
            facts.ix_local_slot.is_none(),
            "alias must not displace its element"
        );
    }
}

#[test]
fn target_reserved_regs_iy_disables_iy_promotion() {
    let src = r#"
        target no_iy : z80 {
            space MainRam @ 0x0100..0x7FFF;
            reserved_regs(IY);
            allow_regs(AF', BC', DE', HL');
        }
        struct Pair { a: u8, b: u8, c: u8, d: u8 }
        pub fn sum_two(p: &Pair, q: &Pair) -> u8 {
            let mut s: u8 = p.a +% p.b +% p.c +% p.d;
            s = s +% q.a +% q.b +% q.c +% q.d;
            s
        }
    "#;
    let mut prog = aun_front::compile_str(0, src).unwrap();
    assert_eq!(
        prog.target.as_ref().unwrap().allow_regs,
        vec!["AF'", "BC'", "DE'", "HL'"]
    );
    assert_eq!(prog.target.as_ref().unwrap().reserved_regs, vec!["IY"]);
    aun_ir::opt::optimize_program(&mut prog);
    let an = ProgramAnalysis::analyze(&prog);
    let idx = prog
        .functions
        .iter()
        .position(|f| f.name == "sum_two")
        .unwrap();
    assert!(an.fns[idx].iy_bb_ptrs.is_empty());
    assert!(an.fns[idx].iy_stepped_slot.is_none());

    let conflict = r#"
        target bad : z80 {
            space MainRam @ 0x0100..0x7FFF;
            reserved_regs(IY);
            allow_regs(iy);
        }
        pub fn main() {}
    "#;
    assert!(aun_front::compile_str(0, conflict).is_err());
}

#[test]
fn issue250_disjoint_loops_reuse_ix_local_slots() {
    let src = r#"
        struct Pet { x: u8, y: u8, vx: u8, vy: u8, phase: u8 }
        struct Ball { active: u8, x: u8, y: u8, vx: u8, vy: u8, flags: u8 }
        static mut PETS: [Pet; 4] = [Pet { x: 1u8, y: 2u8, vx: 1u8, vy: 1u8, phase: 0u8 }; 4];
        static mut BALLS: [Ball; 3] = [Ball { active: 1u8, x: 10u8, y: 20u8, vx: 2u8, vy: 3u8, flags: 0u8 }; 3];

        pub fn step_both() -> u8 {
            let mut sum: u8 = 0u8;
            for i in 0u8..4u8 {
                let p = &mut PETS[i];
                p.x = p.x +% p.vx;
                p.y = p.y +% p.vy;
                p.phase = p.phase +% 1u8;
                sum = sum +% p.x +% p.y;
            }
            for bi in 0u8..3u8 {
                let b = &mut BALLS[bi];
                if b.active != 0u8 {
                    b.x = b.x +% b.vx;
                    b.y = b.y +% b.vy;
                    b.flags = b.flags ^ 1u8;
                    sum = sum +% b.x +% b.y;
                }
            }
            sum
        }
    "#;
    let mut prog = aun_front::compile_str(0, src).expect("should compile");
    aun_ir::opt::optimize_program(&mut prog);
    crate::loop_opt::optimize_z80_program(&mut prog, true);
    let an = ProgramAnalysis::analyze(&prog);
    let idx = prog
        .functions
        .iter()
        .position(|f| f.name == "step_both")
        .unwrap();
    assert!(
        an.fns[idx].ix_local_slot.is_some() && !an.fns[idx].ix_extra_local_slots.is_empty(),
        "expected disjoint loops to reuse IX via ix_extra_local_slots: primary={:?}, extras={:?}",
        an.fns[idx].ix_local_slot,
        an.fns[idx].ix_extra_local_slots
    );
    let out = crate::compile_z80_with_options(&prog, &[], crate::CompileOptions::release())
        .expect("release compile should succeed");
    assert!(
        out.asm_listing.matches("ld ix,").count() >= 2,
        "expected both loops to initialize IX:\n{}",
        out.asm_listing
    );
}

#[test]
fn issue251_disjoint_loops_reuse_iy_stepped_slots() {
    let src = r#"
        struct PairA { x: u8, y: u8, vx: u8, vy: u8, tag: u8 }
        struct PairB { x: u8, y: u8, dx: u8, dy: u8, mask: u8 }
        static mut A1: [PairA; 4] = [PairA { x: 1u8, y: 2u8, vx: 1u8, vy: 2u8, tag: 3u8 }; 4];
        static mut B1: [PairB; 4] = [PairB { x: 4u8, y: 5u8, dx: 2u8, dy: 1u8, mask: 7u8 }; 4];
        static mut A2: [PairA; 3] = [PairA { x: 3u8, y: 4u8, vx: 2u8, vy: 1u8, tag: 5u8 }; 3];
        static mut B2: [PairB; 3] = [PairB { x: 6u8, y: 7u8, dx: 1u8, dy: 2u8, mask: 9u8 }; 3];

        pub fn step_two_pairs() -> u8 {
            let mut sum: u8 = 0u8;
            for i in 0u8..4u8 {
                let a = &mut A1[i];
                let b = &mut B1[i];
                a.x = a.x +% a.vx +% b.dx;
                a.y = a.y +% a.vy +% b.dy;
                b.x = b.x +% b.dx +% a.tag;
                b.y = b.y +% b.dy +% b.mask;
                sum = sum +% a.x +% b.y;
            }
            for j in 0u8..3u8 {
                let a = &mut A2[j];
                let b = &mut B2[j];
                a.x = a.x +% a.vx +% b.dx;
                a.y = a.y +% a.vy +% b.dy;
                b.x = b.x +% b.dx +% a.tag;
                b.y = b.y +% b.dy +% b.mask;
                sum = sum +% a.x +% b.y;
            }
            sum
        }
    "#;
    let raw_prog = aun_front::compile_str(0, src).expect("should compile");
    let mut prog = raw_prog.clone();
    aun_ir::opt::optimize_program(&mut prog);
    crate::loop_opt::optimize_z80_program(&mut prog, true);
    let an = ProgramAnalysis::analyze(&prog);
    let idx = prog
        .functions
        .iter()
        .position(|f| f.name == "step_two_pairs")
        .unwrap();
    assert!(
        an.fns[idx].ix_local_slot.is_some() && !an.fns[idx].ix_extra_local_slots.is_empty(),
        "expected disjoint loops to reuse IX: primary={:?}, extras={:?}",
        an.fns[idx].ix_local_slot,
        an.fns[idx].ix_extra_local_slots
    );
    assert!(
        an.fns[idx].iy_stepped_slot.is_some() && !an.fns[idx].iy_extra_stepped_slots.is_empty(),
        "expected disjoint loops to reuse IY via iy_extra_stepped_slots: primary={:?}, extras={:?}",
        an.fns[idx].iy_stepped_slot,
        an.fns[idx].iy_extra_stepped_slots
    );
    let out = crate::compile_z80_with_options(&raw_prog, &[], crate::CompileOptions::release())
        .expect("release compile should succeed");
    assert!(
        out.asm_listing.matches("ld iy,").count() >= 2,
        "expected both loops to initialize IY:\n{}",
        out.asm_listing
    );
    assert_eq!(
        out.asm_listing.matches("push iy").count(),
        1,
        "expected single push iy per function:\n{}",
        out.asm_listing
    );
}

#[test]
fn issue396_tiny_2arg_readonly_ptr_helper_avoids_ix_abi_param() {
    let src = r#"
        static mut BUF: [u8; 40] = [0; 40];
        static PAIR: [u8; 2] = [0x41, 0x42];

        #[inline(never)]
        fn put_2ch(col: u8, s: &[u8; 2]) {
            BUF[col as u16] = s[0];
            BUF[(col +% 1u8) as u16] = s[1];
        }

        pub fn main() {
            put_2ch(4, &PAIR);
            put_2ch(8, &PAIR);
        }
    "#;
    let mut opt = aun_front::compile_str(0, src).expect("front");
    aun_ir::opt::optimize_program(&mut opt);
    crate::loop_opt::optimize_z80_program(&mut opt, true);
    let an = ProgramAnalysis::analyze(&opt);
    let idx = opt
        .functions
        .iter()
        .position(|f| f.name == "put_2ch")
        .expect("put_2ch");
    assert_eq!(
        an.fns[idx].ix_param_slot, None,
        "issue #396: tiny 2-arg read-only &[u8; 2] helper should pass ptr in DE/HL, not IX"
    );
}

#[test]
fn issues394_and_355_strided_and_decrementing_osr_and_compact_bcd_loop() {
    let src = r#"
        static mut TVRAM: [u8; 80] = [0; 80];
        static mut G_SCORE: bcd<10> = 0;

        #[inline(never)]
        pub fn fill_pairs(n: u8, ch: u8) {
            let mut p: u8 = 0;
            let mut i: u8 = 0;
            while i < n {
                TVRAM[p] = ch;
                TVRAM[p +% 1u8] = 0x5D;
                p = p +% 2u8;
                i = i +% 1u8;
            }
        }

        #[inline(never)]
        pub fn put_score(dst: &mut [u8; 9]) {
            let mut k: u8 = 8;
            for d in G_SCORE.digits_lsd() {
                dst[k] = 0x30 +% d;
                k = k -% 1u8;
            }
            while k > 0u8 {
                dst[k] = 0x20;
                k = k -% 1u8;
            }
        }
    "#;
    let mut opt = aun_front::compile_str(0, src).expect("front");
    aun_ir::opt::optimize_program(&mut opt);
    crate::loop_opt::optimize_z80_program(&mut opt, true);

    let fill_fn = opt
        .functions
        .iter()
        .find(|f| f.name == "fill_pairs")
        .unwrap();
    assert!(
        fill_fn
            .locals
            .iter()
            .any(|l| l.name.starts_with("__osr_ptr_")),
        "issue #394: expected strided p += 2 loop to promote TVRAM[p]/TVRAM[p+1] to __osr_ptr_*"
    );

    let score_fn = opt
        .functions
        .iter()
        .find(|f| f.name == "put_score")
        .unwrap();
    assert!(
        score_fn
            .locals
            .iter()
            .any(|l| l.name.starts_with("__osr_ptr_")),
        "issue #355: expected decrementing dst[k] (k -= 1) loop to promote to __osr_ptr_*"
    );
    assert!(
        !score_fn.locals.iter().any(|l| l.name == "__bcd_packed"
            || l.name == "__bcd_high"
            || l.name == "__bcd_cursor"),
        "issue #355: digits_lsd() should use single __bcd_idx instead of 4 spilled iterator locals"
    );
}

#[test]
fn issues401_402_404_405_ir_and_z80_fixes() {
    let src = r#"
        static mut DIGITS: [u8; 9] = [0; 9];

        #[inline(never)]
        pub fn bool_to_u8(x: u8) -> u8 {
            let b: bool = (x & 0x04u8) != 0u8;
            if b { 1u8 } else { 0u8 }
        }

        #[inline(never)]
        pub fn predec_fill() {
            let mut k: u8 = 4u8;
            while k > 0u8 {
                k = k -% 1u8;
                DIGITS[k] = 0x20u8;
            }
        }

        #[inline(never)]
        pub fn flush4(a: u8, b: u8, c: u8, d: u8) -> u8 {
            a +% b +% c +% d
        }

        pub fn main() -> u8 {
            predec_fill();
            let v: u8 = bool_to_u8(4u8);
            flush4(v, 1u8, 2u8, 3u8) +% flush4(v, 4u8, 5u8, 6u8)
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front");
    let out = crate::compile_z80_with_options(&prog, &[], crate::CompileOptions::release())
        .expect("compile_z80");
    let bool_start = out.asm_listing.find("bool_to_u8:").unwrap();
    let bool_end = out.asm_listing[bool_start..]
        .find("\npredec_fill:")
        .map(|o| bool_start + o)
        .unwrap();
    let bool_asm = &out.asm_listing[bool_start..bool_end];
    assert!(
        !bool_asm.contains("ld b, 0x01"),
        "issue #401: expected bool_to_u8 without redundant branch/1/0 materialization:\n{bool_asm}"
    );
    let pre_start = out.asm_listing.find("predec_fill:").unwrap();
    let pre_end = out.asm_listing[pre_start..]
        .find("\nflush4:")
        .map(|o| pre_start + o)
        .unwrap();
    let pre_asm = &out.asm_listing[pre_start..pre_end];
    assert!(
        !pre_asm.contains("jr z,") && !pre_asm.contains("jp z,"),
        "issue #402: expected dead k=4 > 0 pre-header guard eliminated:\n{pre_asm}"
    );

    let ov_src = r#"
        #[dispatch(patchable)]
        machine Game {
            state Boot;
            #[swap_boundary]
            state Stage {
                const S5_DATA: [u8; 4] = [1, 2, 3, 4];
            }
            transitions { Boot -> Stage; }
            on Stage {
                #[naked]
                fn draw_naked() clobbers(D, E) {
                    unsafe {
                        asm!(
                            "ld de, {S5_DATA}",
                            "ret",
                        );
                    }
                }
            }
            initial Boot;
        }

        pub fn main() {}
    "#;
    let ov_prog = aun_front::compile_str(0, ov_src).expect("ov front");
    let g = ov_prog
        .globals
        .iter()
        .find(|g| g.name.ends_with("S5_DATA"))
        .expect("S5_DATA");
    assert!(
        g.owner_state.is_some(),
        "issue #405: state-scoped const in swap_boundary state must record owner_state"
    );
    let part = aun_ir::overlay::partition_program(&ov_prog, &[]).expect("partition_program");
    let gid = ov_prog
        .globals
        .iter()
        .position(|g| g.name.ends_with("S5_DATA"))
        .unwrap();
    assert_ne!(
        part.rom_global_owner[gid],
        aun_ir::overlay::OverlayOwner::Resident,
        "issue #405: S5_DATA must be placed in Game::Stage overlay, not Resident"
    );
}

#[test]
fn issue976_static_base_broadened_cost_model_and_beats_tiny_local_loop() {
    let src = r#"
        struct State {
            phase: u8,
            timer: u8,
            flags: u8,
            step: u8,
            aux_a: u8,
            aux_b: u8,
            arr: [u8; 4],
        }
        static mut ST: State = State {
            phase: 0,
            timer: 0,
            flags: 0,
            step: 0,
            aux_a: 0,
            aux_b: 0,
            arr: [1, 2, 3, 4],
        };

        #[inline(never)]
        fn sink(a: u8, b: u8) -> u8 {
            a +% b
        }

        #[inline(never)]
        pub fn update_state(mode: u8, delta: u8) -> u8 {
            let mut sum: u8 = 0;
            // Tiny 0-displacement array loop that previously claimed ix_local_slot:
            for i in 0..4u8 {
                sum = sum +% ST.arr[i as u16];
            }
            // Heavy 1-byte static struct reads/writes/bit-tests/ALU:
            if (ST.flags & 0x04u8) != 0u8 {
                ST.timer = ST.timer +% 1u8;
                ST.phase = mode;
                ST.step = delta;
            }
            if ST.aux_a == delta {
                ST.aux_b = mode;
                ST.flags = ST.flags | 0x08u8;
            }
            let r = sink(sum, ST.timer) +% sink(ST.phase, ST.step);
            let w: u16 = (ST.aux_a as u16) +% (ST.aux_b as u16);
            r +% (w as u8)
        }

        // Heavy RMW static-struct update where `ix_static_base` (`inc/dec/set (ix+d)`) beats even
        // zero-spill direct-address main-bank VMIR on code size.
        #[inline(never)]
        pub fn update_state_heavy_rmw(mode: u8, delta: u8) -> u8 {
            let mut sum: u8 = 0;
            for i in 0..4u8 {
                sum = sum +% ST.arr[i as u16];
            }
            if (ST.flags & 0x04u8) != 0u8 {
                ST.timer = ST.timer +% 1u8;
                ST.phase = ST.phase +% 1u8;
                ST.step = ST.step -% 1u8;
                ST.aux_a = ST.aux_a +% 1u8;
                ST.flags = ST.flags | 0x08u8;
            }
            if ST.aux_b == delta {
                ST.aux_b = mode;
                ST.flags = ST.flags | 0x10u8;
                ST.timer = ST.timer +% 1u8;
            }
            let r = sink(sum, ST.timer) +% sink(ST.phase, ST.step);
            let w: u16 = (ST.aux_a as u16) +% (ST.aux_b as u16);
            r +% (w as u8)
        }
    "#;
    let raw_prog = aun_front::compile_str(0, src).expect("front #976");
    let prep = aun_ir::pipeline::prepare(
        &raw_prog,
        aun_ir::TargetArch::Z80,
        &aun_ir::pipeline::PrepareOptions::from_checks(
            true, false, false, false, false, false, false,
        ),
    );
    let mut prog = prep.as_program().clone();
    crate::loop_opt::optimize_z80_program(&mut prog, true);
    let an = ProgramAnalysis::analyze(&prog);
    let idx = prog
        .functions
        .iter()
        .position(|f| f.name == "update_state")
        .expect("update_state");
    assert!(
        an.fns[idx].ix_static_base.is_some(),
        "issue #976: expected broadened ix_static_base to claim IX over tiny 0-disp loop (ix_local_slot={:?})",
        an.fns[idx].ix_local_slot
    );
    assert!(
        an.fns[idx].ix_local_slot.is_none(),
        "issue #976: tiny 0-disp ix_local_slot should yield to function-wide ix_static_base"
    );

    let out = crate::compile_z80_with_options(&raw_prog, &[], crate::CompileOptions::release())
        .expect("release compile #976");
    let fn_asm = out
        .asm_listing
        .split("\nupdate_state_heavy_rmw:\n")
        .nth(1)
        .unwrap()
        .split("\n\n")
        .next()
        .unwrap();
    // Every counter update is one in-memory instruction, through IX or a walking HL.
    for op in ["inc", "dec"] {
        let want = if op == "inc" { 4 } else { 1 };
        let got = fn_asm.matches(&format!("{op} (hl)")).count()
            + fn_asm.matches(&format!("{op} (ix +")).count();
        assert_eq!(
            got, want,
            "issue #987: 1-byte RMW should fold to `{op} (mem)`:\n{fn_asm}"
        );
    }
}

#[test]
fn issue987_detect_ix_static_base_accounts_for_ix_in_reg_callees_and_size_sat_dec() {
    // 1. Caller invoking an `ix_in_reg` callee multiple times must pay +4B/call in `detect_ix_static_base`
    //    and avoid promoting a marginal static base.
    // 2. Under `goal = "size"`, saturating `x -| 1u8` decrements outline cleanly on direct addresses
    //    (`ld hl, abs; call __aun_out_*`, 6B) and must penalize `ix_static_base` (-4B each).
    let src = r#"
        struct Buf { a: u8, b: u8, c: u8, d: u8 }
        struct St { t0: u8, t1: u8, t2: u8, t3: u8, f0: u8, f1: u8, f2: u8, f3: u8 }
        static mut G_BUF: Buf;
        static mut G_BUF2: Buf;
        static mut G_ST: St;

        #[inline(never)]
        fn touch_buf(p: &mut Buf, v: u8) -> u8 {
            p.a = v;
            p.b = v +% 1u8;
            p.c = p.a +% p.b;
            p.d = p.c +% 2u8;
            p.d
        }

        #[inline(never)]
        pub fn caller_with_ix_callees(x: u8, y: u8) -> u8 {
            let mut acc: u8 = touch_buf(&mut G_BUF, x);
            G_ST.f0 = 1u8;
            G_ST.f1 = y;
            acc = acc +% touch_buf(&mut G_BUF2, y);
            G_ST.f2 = 2u8;
            G_ST.f3 = x;
            acc = acc +% touch_buf(&mut G_BUF, acc);
            G_ST.t0 = 3u8;
            G_ST.t1 = 4u8;
            acc +% G_ST.t0 +% G_ST.t1
        }

        #[inline(never)]
        pub fn size_sat_dec_fn() -> u8 {
            G_ST.t0 = G_ST.t0 -| 1u8;
            G_ST.t1 = G_ST.t1 -| 1u8;
            G_ST.t2 = G_ST.t2 -| 1u8;
            G_ST.t3 = G_ST.t3 -| 1u8;
            G_ST.f0 = 1u8;
            G_ST.f1 = 2u8;
            G_ST.f2 = 3u8;
            G_ST.t0 +% G_ST.t1 +% G_ST.t2 +% G_ST.t3
        }

        pub fn main() -> u8 {
            caller_with_ix_callees(3u8, 5u8) +% size_sat_dec_fn()
        }
    "#;
    let mut raw_prog = aun_front::compile_str(0, src).expect("front #987");
    raw_prog.opt_goal = OptGoal::Size;
    let prep = aun_ir::pipeline::prepare(
        &raw_prog,
        aun_ir::TargetArch::Z80,
        &aun_ir::pipeline::PrepareOptions::from_checks(
            true, false, false, false, false, false, false,
        ),
    );
    let mut prog = prep.as_program().clone();
    crate::loop_opt::optimize_z80_program(&mut prog, true);
    let an = ProgramAnalysis::analyze(&prog);

    let tb_idx = prog
        .functions
        .iter()
        .position(|f| f.name == "touch_buf")
        .expect("touch_buf");
    assert!(
        an.fns[tb_idx].ix_in_reg,
        "expected touch_buf to use ix_in_reg ABI"
    );

    let caller_idx = prog
        .functions
        .iter()
        .position(|f| f.name == "caller_with_ix_callees")
        .expect("caller_with_ix_callees");
    assert!(
        an.fns[caller_idx].ix_static_base.is_none(),
        "issue #987: caller with 3 ix_in_reg call sites must not over-fire ix_static_base: {:?}",
        an.fns[caller_idx].ix_static_base
    );

    let sat_idx = prog
        .functions
        .iter()
        .position(|f| f.name == "size_sat_dec_fn")
        .expect("size_sat_dec_fn");
    assert!(
        an.fns[sat_idx].ix_static_base.is_none(),
        "issue #987: goal=size saturating decrement function must not over-fire ix_static_base: {:?}",
        an.fns[sat_idx].ix_static_base
    );
}
