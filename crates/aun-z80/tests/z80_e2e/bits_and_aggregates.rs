//! Z80 E2E tests for `#[bits]` structs, small aggregates, and array repeat lowering.

use super::*;

#[test]
fn issue974_array_repeat_one_byte_bits_aggregate_fills_exact_byte_on_z80_vm() {
    // Tests both zero-initialized and non-zero 1-byte `#[bits]` struct array repeats with N >= 6,
    // verifying `MemSet` fills with the actual packed byte value rather than a pointer low byte,
    // and that constant repeat assignment writes directly into the destination without `ldir`.
    let src = r#"
        #[bits]
        pub struct RetVis {
            color: u8 in 0..=7,
            alt: bool,
        }

        struct RenderWork {
            pad: u8,
            ret_vis: [RetVis; 9],
            other: [RetVis; 8],
        }

        static mut G_RND: RenderWork = RenderWork {
            pad: 0u8,
            ret_vis: [RetVis { color: 7u8, alt: true }; 9],
            other: [RetVis { .. }; 8],
        };

        #[inline(never)]
        pub fn reset_ret_vis() {
            G_RND.ret_vis = [RetVis { .. }; 9];
        }

        #[inline(never)]
        pub fn fill_nonzero(c: u8 in 0..=7) {
            G_RND.other = [RetVis { color: c, alt: true }; 8];
        }

        pub fn main() -> u8 {
            reset_ret_vis();
            fill_nonzero(3u8);
            let mut ok: u8 = 1u8;
            for i in 0u8..9u8 {
                if G_RND.ret_vis[i].color != 0u8 || G_RND.ret_vis[i].alt {
                    ok = 0u8;
                }
            }
            for i in 0u8..8u8 {
                if G_RND.other[i].color != 3u8 || !G_RND.other[i].alt {
                    ok = 0u8;
                }
            }
            ok
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front #974");
    let out = aun_z80::compile_z80_with_options(
        &prog,
        &[],
        CompileOptions {
            code_origin: 0x0100,
            ram_base: 0x8000,
            ..CompileOptions::release()
        },
    )
    .expect("z80 #974");

    let reset_asm = out
        .asm_listing
        .split("\nreset_ret_vis:\n")
        .nth(1)
        .unwrap_or_else(|| panic!("missing reset_ret_vis:\n{}", out.asm_listing))
        .split("\n\n")
        .next()
        .unwrap();
    assert!(
        !reset_asm.contains("ldir"),
        "issue #974: constant 1-byte aggregate repeat assignment should zero-fill in place without ldir:\n{reset_asm}"
    );

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.code_origin, 0, 200_000);
    assert_eq!(
        cpu.a, 1,
        "issue #974: [RetVis; N] must fill exact byte values for both zero and runtime non-zero:\n{}",
        out.asm_listing
    );
}

#[test]
fn issue975_scalarizes_small_sret_and_field_addr_small_ref_params_on_z80_vm() {
    // Tests both interacting ABI gaps from #975 end-to-end on Z80 VM:
    // 1. Private function returning a 1-byte `#[bits]` struct (`make_meta`) and a 2-byte struct
    //    (`make_pair`) scalarize `__sret` into direct register returns (`A` / `HL`).
    // 2. Private consumer (`consume_meta`) taking `meta: OrbMeta` by value scalarizes even when
    //    called both with a struct-field `FieldAddr` (`o.drawn_meta`) and with the return value
    //    of `make_meta`, with zero RAM pointer indirection.
    let src = r#"
        #[bits]
        struct OrbMeta {
            sub4: bool,
            color: u8 in 0..=7,
        }

        struct SmallPair {
            lo: i8,
            hi: u8,
        }

        struct Orb {
            pad: u8,
            drawn_meta: OrbMeta,
        }

        static mut G_ORBS: [Orb; 2] = [
            Orb { pad: 0u8, drawn_meta: OrbMeta { sub4: false, color: 2u8 } },
            Orb { pad: 0u8, drawn_meta: OrbMeta { sub4: true, color: 5u8 } },
        ];
        static mut G_OUT: u8 = 0u8;

        #[inline(never)]
        fn make_meta(flag: bool, c: u8 in 0..=7) -> OrbMeta {
            OrbMeta { sub4: flag, color: c }
        }

        #[inline(never)]
        fn make_pair(a: i8, b: u8) -> SmallPair {
            SmallPair { lo: a, hi: b }
        }

        #[inline(never)]
        fn consume_meta(tag: u8, meta: OrbMeta) -> u8 {
            let bonus: u8 = if meta.sub4 { 16u8 } else { 0u8 };
            let r: u8 = tag +% meta.color +% bonus;
            G_OUT = r;
            r
        }

        pub fn main() -> u8 {
            let m0 = make_meta(true, 6u8);
            let r0 = consume_meta(1u8, m0);
            let r1 = consume_meta(2u8, G_ORBS[0].drawn_meta);
            let r2 = consume_meta(3u8, G_ORBS[1].drawn_meta);
            let p = make_pair(-3i8, 10u8);
            let psum: u8 = (p.lo as u8) +% p.hi;
            r0 +% r1 +% r2 +% psum
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front #975");
    let out = aun_z80::compile_z80_with_options(
        &prog,
        &[],
        CompileOptions {
            code_origin: 0x0100,
            ram_base: 0x8000,
            ..CompileOptions::release()
        },
    )
    .expect("z80 #975");

    let fn_asm = |name: &str| {
        out.asm_listing
            .split(&format!("\n{name}:\n"))
            .nth(1)
            .unwrap_or_else(|| panic!("missing {name}:\n{}", out.asm_listing))
            .split("\n\n")
            .next()
            .unwrap()
    };
    let meta_asm = fn_asm("make_meta");
    let pair_asm = fn_asm("make_pair");
    let cons_asm = fn_asm("consume_meta");
    assert!(
        !meta_asm.contains("(hl)"),
        "issue #975: make_meta must return 1B #[bits] struct in A without __sret (hl) store:\n{meta_asm}"
    );
    assert!(
        !pair_asm.contains("(hl)"),
        "issue #975: make_pair must return 2B struct in HL without __sret (hl) store:\n{pair_asm}"
    );
    assert!(
        !cons_asm.contains("(hl)"),
        "issue #975: consume_meta must accept 1B #[bits] param in register without (hl) load:\n{cons_asm}"
    );

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.code_origin, 0, 200_000);

    // r0 = 1 + 6 + 16 = 23
    // r1 = 2 + 2 + 0  = 4
    // r2 = 3 + 5 + 16 = 24
    // psum = (-3i8 as u8) +% 10 = 7
    // total = 23 + 4 + 24 + 7 = 58
    assert_eq!(
        cpu.a, 58,
        "issue #975: scalarized small sret & ref params must produce exact result 58:\n{}",
        out.asm_listing
    );
}

#[test]
fn issue975_alias_safety_and_de_bitpack_soundness_on_z80_vm() {
    let src = r#"
        #[bits]
        struct Tag {
            flag: bool,
            val: u8 in 0..=127,
        }

        static mut G_TAG: Tag = Tag { flag: false, val: 5u8 };

        // Mutates G_TAG before reading `t`: caller passes &G_TAG, so scalarization MUST NOT
        // eagerly hoist the read ahead of the write!
        #[inline(never)]
        fn write_then_read_tag(t: &Tag) -> u8 {
            G_TAG = Tag { flag: true, val: 20u8 };
            t.val +% (if t.flag { 1u8 } else { 0u8 })
        }

        // Exercises 3-term `u16` bit-packing where param `b` lives in `RegLoc::E`:
        // `bitpack_actions` must not clobber `E` before reading `b`.
        #[inline(never)]
        fn pack_with_e_param(a: i8, b: u8, c: u8) -> u16 {
            ((a as u8) as u16) | (((b & 0x0Fu8) as u16) << 8) | (((c & 0x0Fu8) as u16) << 12)
        }

        pub fn main() -> u8 {
            let t_res = write_then_read_tag(&G_TAG);
            let packed = pack_with_e_param(-3i8, 0x0Au8, 0x05u8);
            let lo = (packed & 0xFFu16) as u8;
            let hi = (packed >> 8u16) as u8;
            t_res +% lo +% hi
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front #975 soundness");
    let out = aun_z80::compile_z80_with_options(
        &prog,
        &[],
        CompileOptions {
            code_origin: 0x0100,
            ram_base: 0x8000,
            ..CompileOptions::release()
        },
    )
    .expect("z80 #975 soundness");

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.code_origin, 0, 200_000);

    // t_res = 20 + 1 = 21 (must see the updated G_TAG, NOT pre-call 5)
    // packed = 0x5AFD -> lo = 0xFD, hi = 0x5A -> 21 +% 0xFD +% 0x5A = 108
    assert_eq!(
        cpu.a, 108,
        "issue #975 alias & DE-bitpack soundness must yield 108:\n{}",
        out.asm_listing
    );
}

#[test]
fn z80_e2e_phase3_bits_packed_structs_emit_bit_set_res() {
    let src = r#"
        enum EnvPhase: u8 { Off = 0u8, Attack = 1u8, Decay = 2u8, Hold = 3u8 }

        #[bits]
        struct ChFlags {
            active: bool,     // bit 0
            key_on: bool,     // bit 1
            muted: bool,      // bit 2
            phase: EnvPhase,  // bits 3..4 (2b)
            vol: u8 in 0..=7, // bits 5..7 (3b) -> 1 byte total
        }

        struct Ch {
            flags: ChFlags,
            acc: u8,
        }

        static mut CHS: [Ch; 2] = [
            Ch {
                flags: ChFlags {
                    active: true,
                    key_on: false,
                    muted: true,
                    phase: EnvPhase::Attack,
                    vol: 5u8,
                },
                acc: 10u8,
            },
            Ch {
                flags: ChFlags {
                    active: false,
                    key_on: false,
                    muted: false,
                    phase: EnvPhase::Off,
                    vol: 0u8,
                },
                acc: 0u8,
            },
        ];

        #[inline(never)]
        fn set_key_on(ch: &mut Ch) -> u8 {
            ch.flags.key_on = true;
            ch.acc
        }

        #[inline(never)]
        fn clear_muted(ch: &mut Ch) -> u8 {
            ch.flags.muted = false;
            ch.acc
        }

        #[inline(never)]
        fn update_ch(ch: &mut Ch, new_vol: u8 in 0..=7) -> u8 {
            if ch.flags.active {
                ch.flags.vol = new_vol;
                ch.flags.phase = EnvPhase::Hold;
                let _ = set_key_on(ch);
                let _ = clear_muted(ch);
            }
            let mut res: u8 = ch.acc;
            if ch.flags.key_on && !ch.flags.muted {
                res = res +% ch.flags.vol;
            }
            if ch.flags.phase == EnvPhase::Hold {
                res = res +% 100u8;
            }
            res
        }

        pub fn run(idx: u8, v: u8) -> u8 {
            let rv: u8 in 0..=7 = v & 7u8;
            update_ch(&mut CHS[idx], rv)
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front");
    for (mode, opts) in [
        ("debug", CompileOptions::debug()),
        ("release", CompileOptions::release()),
    ] {
        let out = aun_z80::compile_z80_with_options(&prog, &[], opts)
            .unwrap_or_else(|e| panic!("[{mode}]: {e}"));
        if mode == "release" {
            let body = out
                .asm_listing
                .split("update_ch:\n")
                .nth(1)
                .expect("update_ch")
                .split("\n\n")
                .next()
                .unwrap();
            let set_body = out
                .asm_listing
                .split("set_key_on:\n")
                .nth(1)
                .expect("set_key_on")
                .split("\n\n")
                .next()
                .unwrap();
            let res_body = out
                .asm_listing
                .split("clear_muted:\n")
                .nth(1)
                .expect("clear_muted")
                .split("\n\n")
                .next()
                .unwrap();
            assert!(
                (["bit 0, (ix + 0)", "bit 0, a"]
                    .iter()
                    .any(|b| body.contains(b))
                    || (body.contains("(ix + 0)") && body.contains("and 0x01")))
                    && ["bit 1, (ix + 0)", "bit 1, a", "and 0x02"]
                        .iter()
                        .any(|b| body.contains(b))
                    && (set_body.contains("set 1, (ix + 0)") || set_body.contains("set 1, (hl)"))
                    && (res_body.contains("res 2, (ix + 0)") || res_body.contains("res 2, (hl)")),
                "expected bit/set/res on packed #[bits] struct:\n{body}\n---\n{set_body}\n---\n{res_body}"
            );
        }
        let mut cpu = Z80::new();
        let mut hal = MockHal::default();
        cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
            .copy_from_slice(&out.resident_bin);
        if let Some(&init) = out.symbols.get("__aun_startup_init") {
            cpu.call(&mut hal, init, 0, 50_000);
        }
        // CHS[0]: active=true -> key_on=true, muted=false, vol=6, phase=Hold
        // res = 10 + 6 + 100 = 116
        cpu.a = 0;
        cpu.e = 6;
        cpu.call(&mut hal, out.symbols["run"], 0, 100_000);
        assert_eq!(cpu.a, 116, "[{mode}] run(0, 6)");

        // CHS[1]: active=false -> unchanged (key_on=false, phase=Off, acc=0) -> 0
        cpu.a = 1;
        cpu.e = 7;
        cpu.call(&mut hal, out.symbols["run"], 0, 100_000);
        assert_eq!(cpu.a, 0, "[{mode}] run(1, 7)");
    }
}

/// #551: store-to-load forwarding for `(ix + d)` fields across `DE`-using updates, `srl a`
/// carry-bit extraction for `x >> 1` / `x & 1`, and dense `0..=7` `if/else` jump-table compression.
#[test]
fn z80_e2e_issue551_ix_store_forward_bit_extract_and_dense_jump_table() {
    let src = r#"
        struct Ball {
            active: u8,
            x: i16,
            y: i16,
            vx: i16,
            vy: i16,
        }

        static mut SCORE: u16 = 0u16;

        #[inline(never)]
        fn add_pts(v: u8, side: u8) {
            SCORE = SCORE +% (v as u16) +% ((side as u16) << 4);
        }

        #[inline(never)]
        fn on_target_hit(tidx: u8) {
            let pair: u8 = tidx >> 1;
            let side: u8 = tidx & 1;
            if pair == 0 {
                add_pts(1, side);
                add_pts(10, side);
            } else if pair == 1 {
                add_pts(2, side);
                add_pts(20, side);
            } else if pair == 2 {
                add_pts(3, side);
                add_pts(30, side);
            } else if pair == 3 {
                add_pts(4, side);
                add_pts(40, side);
            } else if pair == 4 {
                add_pts(5, side);
                add_pts(50, side);
            } else if pair == 5 {
                add_pts(6, side);
                add_pts(60, side);
            } else if pair == 6 {
                add_pts(7, side);
                add_pts(70, side);
            } else if pair == 7 {
                add_pts(8, side);
                add_pts(80, side);
            } else {
                add_pts(99, side);
            }
        }

        #[inline(never)]
        fn nudge_ball(b: &mut Ball, dvx: i16, dvy: i16) {
            b.vx = b.vx +% dvx;
            b.vy = b.vy +% dvy;
            if b.vx < -234 {
                b.vx = -234;
            } else if b.vx > 234 {
                b.vx = 234;
            }
            if b.vy < -234 {
                b.vy = -234;
            } else if b.vy > 234 {
                b.vy = 234;
            }
        }

        pub fn main() -> u8 {
            SCORE = 0;
            let mut t: u8 = 0;
            while t < 16 {
                on_target_hit(t);
                t = t +% 1;
            }
            // For each pair p in 0..8, two hits (side=0 and side=1):
            // each call does add_pts(p+1, side) + add_pts(10*(p+1), side) = 11*(p+1) + 32*side
            // sum over p=0..8, side=0..2: 2 * 11 * 36 + 8 * 32 = 792 + 256 = 1048
            if SCORE != 1048 { return 1; }

            let mut ball: Ball = Ball { active: 1, x: 0, y: 0, vx: 200, vy: -200 };
            nudge_ball(&mut ball, 100, -100);
            if ball.vx != 234 { return 2; }
            if ball.vy != -234 { return 3; }
            nudge_ball(&mut ball, -500, 300);
            if ball.vx != -234 { return 4; }
            if ball.vy != 66 { return 5; }
            0
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front #551");
    let out =
        aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release()).expect("z80 #551");

    let hit_asm: String = out
        .asm_listing
        .lines()
        .skip_while(|l| l.trim() != "on_target_hit:")
        .skip(1)
        .take_while(|l| !l.trim().ends_with(':') || l.trim().starts_with("on_target_hit_"))
        .collect::<Vec<_>>()
        .join("\n");
    assert!(
        ((hit_asm.contains("srl a") && hit_asm.contains("rla"))
            || ((hit_asm.contains("srl c") || hit_asm.contains("srl e"))
                && hit_asm.contains("and 0x01")))
            && !hit_asm.contains("__aun_ram"),
        "expected compact register bit extraction with zero RAM spills in on_target_hit:\n{hit_asm}"
    );
    assert!(
        hit_asm.contains("__aun_jt_0") && out.asm_listing.contains("__aun_jtbl_dispatch"),
        "expected dense 0..=7 if/else chain to compress into jump table:\n{hit_asm}"
    );
    assert!(
        !hit_asm.contains("cp 0x01"),
        "expected linear cp 0x01 chain to be replaced by jump table:\n{hit_asm}"
    );

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["main"], 0, 100_000);
    assert_eq!(cpu.a, 0, "issue #551 Z80 runtime failed at check {}", cpu.a);
}

#[test]
fn z80_e2e_issue625_consecutive_bits_field_writes_no_dead_ix_store() {
    let src = r#"
        target test : z80 {
            space Rom @ 0x0000..0x3FFF;
            space Ram @ 0xC000..0xDFFF;
            stack Sp  @ 0xDF00..0xDFFF;
        }

        #[bits]
        struct TeleMeta {
            color: u8 in 0..=7,
            seen: bool,
            phase: u8 in 0..=15,
        }

        struct TeleSlot {
            x: u8,
            y: u8,
            vx: u8,
            vy: u8,
            meta: TeleMeta,
        }

        static mut SLOT: TeleSlot @ 0xC100;
        static mut OUT_OLD_PH: u8 @ 0xC110;
        static mut OUT_META: u8 @ 0xC111;

        #[inline(never)]
        fn tele_step(sl: &mut TeleSlot, dx: u8) {
            sl.x = sl.x +% dx;
            let ph: u8 = sl.meta.phase;
            sl.meta.seen = true;
            sl.meta.phase = (ph +% 1u8) & 15u8;
            OUT_OLD_PH = ph;
        }

        pub fn main() {
            SLOT.x = 10u8;
            SLOT.y = 20u8;
            SLOT.vx = 1u8;
            SLOT.vy = 2u8;
            SLOT.meta.color = 5u8;
            SLOT.meta.seen = false;
            SLOT.meta.phase = 6u8;
            tele_step(&mut SLOT, 3u8);
            OUT_META = (SLOT.meta.color) | (if SLOT.meta.seen { 8u8 } else { 0u8 }) | (SLOT.meta.phase << 4u8);
        }
    "#;
    let mut prog = aun_front::compile_str(0, src).expect("front #625");
    prog.opt_goal = aun_ir::OptGoal::Size;
    let out =
        aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release()).expect("z80 #625");
    let asm = &out.asm_listing;
    let fn_start = asm.find("tele_step:").expect("tele_step");
    let rest = &asm[fn_start..];
    let fn_end = rest[1..].find("\n\n").map_or(rest.len(), |i| i + 1);
    let body = &rest[..fn_end];
    let store_count = body.matches("ld (ix + 4), ").count();
    assert!(
        store_count <= 1,
        "issue #625: expected at most one writeback to (ix + 4) on consecutive #[bits] writes, got {store_count}:\n{body}"
    );

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["main"], 0, 500_000);
    assert_eq!(cpu.ram[0xC100], 13);
    assert_eq!(cpu.ram[0xC110], 6);
    assert_eq!(cpu.ram[0xC111], 5 | 8 | (7 << 4));
}

#[test]
fn issue893_small_bits_and_struct_passed_by_register() {
    let src = r#"
        #[bits]
        struct StepFlags {
            is_fm: bool,
            is_se: bool,
            can_out: bool,
        }

        struct Ch {
            wait: u16,
            vol: u8,
        }

        static mut CH0: Ch = Ch { wait: 10u16, vol: 0u8 };

        #[inline(never)]
        fn step_channel(c: &mut Ch, hw_ch: u8, flags: StepFlags) -> u8 {
            let mut r: u8 = hw_ch;
            if flags.is_fm {
                r = r +% 0x10u8;
            }
            if flags.is_se {
                r = r +% 0x20u8;
            }
            if flags.can_out {
                c.vol = r;
            }
            r
        }

        pub fn main() -> u8 {
            let a = step_channel(
                &mut CH0,
                3u8,
                StepFlags { is_fm: true, is_se: false, can_out: true },
            );
            let b = step_channel(
                &mut CH0,
                5u8,
                StepFlags { is_fm: false, is_se: true, can_out: false },
            );
            if a == 0x13u8 && b == 0x25u8 && CH0.vol == 0x13u8 { 1u8 } else { 0u8 }
        }
    "#;
    let mut prog = aun_front::compile_str(0, src).expect("front #893");
    prog.opt_goal = aun_ir::OptGoal::Size;
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("compile #893");
    let fn_asm = out
        .asm_listing
        .split("\nstep_channel:")
        .nth(1)
        .unwrap_or("")
        .split("\n\n")
        .next()
        .unwrap_or("");
    assert!(
        !fn_asm.contains("ld h, b\n    ld l, c\n    ld a, (hl)"),
        "issue #893: 1-byte StepFlags must be passed by value in register instead of BC RAM pointer:\n{fn_asm}"
    );
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["__aun_start"], 0, 50_000);
    assert_eq!(cpu.a, 1, "issue #893: Z80 VM execution must return 1");
}

#[test]
fn issue962_bitfield_rmw_coalescing_runtime_bool_and_fixed_addr_bit_ops() {
    let src = r#"
target pc88 : z80 {}

#[bits]
struct Flags {
    f0: bool,
    f1: bool,
    f2: bool,
    f3: bool,
    f4: bool,
    f5: bool,
}

struct Work {
    pad: u8,
    flags: Flags,
    count: u8,
}

static mut F: Flags;
static mut W1: Work;
static mut W2: Work;
static mut OUT: u8;

#[inline(never)]
pub fn update_global_mix() {
    F.f0 = true;
    F.f1 = false;
    F.f3 = true;
}

#[inline(never)]
pub fn update_global_runtime_only(cond: bool) {
    F.f5 = cond;
}

#[inline(never)]
pub fn update_ref_runtime_only(w: &mut Work, cond: bool) {
    w.flags.f5 = cond;
}

#[inline(never)]
pub fn test_and_clear_global() {
    if F.f0 {
        F.f0 = false;
        OUT = OUT +% 1u8;
    }
}

#[inline(never)]
pub fn update_ref_mix(w: &mut Work, cond: bool) {
    w.flags.f0 = false;
    w.flags.f1 = true;
    w.flags.f5 = cond;
}

#[inline(never)]
pub fn set_then_test_clear_global() {
    F.f2 = true;
    if F.f3 {
        F.f3 = false;
        OUT = OUT +% 10u8;
    }
}

pub fn main() -> u8 {
    F.f1 = true;
    update_global_mix();                // F = 0b00_1001 (f0=1, f1=0, f3=1)
    update_global_runtime_only(true);   // F = 0b10_1001 (f5=1)
    test_and_clear_global();            // f0=0, OUT += 1 -> OUT=1, F=0b10_1000
    set_then_test_clear_global();       // f2=1, f3=0, OUT += 10 -> OUT=11, F=0b10_0100
    update_global_runtime_only(false);  // f5=0 -> F=0b00_0100 (4)

    W1.flags.f0 = true;
    update_ref_mix(&mut W1, true);      // W1.flags = 0b10_0010 (34)
    update_ref_mix(&mut W2, false);     // W2.flags = 0b00_0010 (2)
    update_ref_runtime_only(&mut W1, false); // W1.flags = 0b00_0010 (2)
    update_ref_runtime_only(&mut W2, true);  // W2.flags = 0b10_0010 (34)

    let mut acc: u8 = OUT; // 11
    if F.f2 { acc = acc +% 4u8; }       // +4 = 15
    if F.f5 { acc = acc +% 100u8; }     // false
    if W1.flags.f1 { acc = acc +% 2u8; } // +2 = 17
    if W1.flags.f5 { acc = acc +% 100u8; } // false
    if W2.flags.f1 { acc = acc +% 2u8; } // +2 = 19
    if W2.flags.f5 { acc = acc +% 32u8; } // +32 = 51
    acc
}
"#;
    let prog = aun_front::compile_str(0, src).expect("front #962");
    let out = aun_z80::compile_z80_with_options(
        &prog,
        &[],
        CompileOptions {
            code_origin: 0x0100,
            ram_base: 0x8000,
            ..CompileOptions::release()
        },
    )
    .expect("z80 #962");

    let section = |name: &str| -> &str {
        let marker = format!("\n{name}:\n");
        let after = out
            .asm_listing
            .split(&marker)
            .nth(1)
            .unwrap_or_else(|| panic!("missing {name} in asm:\n{}", out.asm_listing));
        after.split("\n\n").next().unwrap_or(after)
    };

    // 1. Mixed affine bitfield RMW coalesces `or 0x01; and 0xFD; or 0x08` -> `and 0xFD; or 0x09`.
    let mix_asm = section("update_global_mix");
    assert!(
        mix_asm.contains("and 0xFD") && mix_asm.contains("or 0x09") && !mix_asm.contains("or 0x01"),
        "issue #962: expected coalesced mixed affine RMW:\n{mix_asm}"
    );

    // 2. Runtime bool single-bit global store lowers to `res 5, (hl); or a; jr z; set 5, (hl)`.
    let rt_glob = section("update_global_runtime_only");
    assert!(
        rt_glob.contains("res 5, (hl)")
            && rt_glob.contains("set 5, (hl)")
            && !rt_glob.contains("rrca"),
        "issue #962: expected res/set branch lowering for runtime bool global store:\n{rt_glob}"
    );

    // 3. Runtime bool single-bit IX store lowers to `res 5, (ix + 1); or a; jr z; set 5, (ix + 1)`.
    let rt_ref = section("update_ref_runtime_only");
    assert!(
        rt_ref.contains("res 5, (ix + 1)")
            && rt_ref.contains("set 5, (ix + 1)")
            && !rt_ref.contains("rrca"),
        "issue #962: expected res/set branch lowering for runtime bool IX store:\n{rt_ref}"
    );

    // 4. Fixed-address bit-test-then-RMW (#608/#962) lowers to `ld hl, ...; bit 0, (hl); jr z; res 0, (hl)`.
    let tac = section("test_and_clear_global");
    assert!(
        tac.contains("bit 0, (hl)") && tac.contains("res 0, (hl)"),
        "issue #962: expected fixed-address bit-test-then-RMW:\n{tac}"
    );

    // 5. Mixed ref RMW drops both `and 0xDF` and redundant `and 0xE0` after `rrca` x3 on bool.
    let ref_mix = section("update_ref_mix");
    assert!(
        ref_mix.contains("and 0xDE")
            && !ref_mix.contains("and 0xDF")
            && !ref_mix.contains("and 0xE0"),
        "issue #962: expected affine fold + mask-free bool shift in update_ref_mix:\n{ref_mix}"
    );

    // 6. Adjacent fixed-address `set` + `bit`/`res` reuses `HL` (only one `ld hl, __aun_ram`).
    let stc = section("set_then_test_clear_global");
    assert!(
        stc.contains("set 2, (hl)")
            && stc.contains("bit 3, (hl)")
            && stc.contains("res 3, (hl)")
            && stc.matches("ld hl, __aun_ram\n").count() == 1,
        "issue #962: expected shared `ld hl, __aun_ram` across set + bit + res:\n{stc}"
    );

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["__aun_start"], 0, 100_000);
    assert_eq!(cpu.a, 51u8, "issue #962 runtime mismatch");

    // VMIR updates the tested byte in place, too.
    let opts = CompileOptions {
        ram_base: 0x8000,
        vmir_only: true,
        ..CompileOptions::release()
    };
    let out = aun_z80::compile_z80_with_options(&prog, &[], opts).expect("z80 #962 VMIR");
    let tac = slice_fn(&out.asm_listing, "\ntest_and_clear_global:", "\n\n");
    assert!(
        tac.contains("bit 0, (hl)") && tac.contains("res 0, (hl)"),
        "issue #962: expected fixed-address bit-test-then-RMW from VMIR:\n{tac}"
    );
    let mut cpu = Z80::new();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["__aun_start"], 0, 100_000);
    assert_eq!(cpu.a, 51u8, "issue #962 VMIR runtime mismatch");
}

#[test]
fn issue962_bits_struct_equality_unmasked_z80_codegen_and_runtime() {
    let src = r#"
#[bits]
struct Vis {
    tidx: u8 in 0..=15,
    blink: bool,
    active: bool,
}

#[bits]
struct WideBits {
    lo: u8 in 0..=7,
    flag: bool,
    hi: u8,
    tail: bool,
}

static mut CUR: Vis;
static mut OLD: Vis;
static mut W_A: WideBits;
static mut W_B: WideBits;

#[inline(never)]
pub fn same_vis(a: Vis, b: Vis) -> bool {
    a == b
}

#[inline(never)]
pub fn vis_changed() -> u8 {
    if CUR != OLD { 1u8 } else { 0u8 }
}

#[inline(never)]
pub fn same_wide(a: WideBits, b: WideBits) -> bool {
    a == b
}

pub fn main() -> u8 {
    let mut acc: u8 = 0u8;
    CUR = Vis { tidx: 5u8, blink: true, active: false };
    OLD = Vis { tidx: 5u8, blink: true, active: false };
    if same_vis(CUR, OLD) { acc = acc +% 1u8; }
    if vis_changed() == 0u8 { acc = acc +% 2u8; }
    CUR.active = true;
    if !same_vis(CUR, OLD) { acc = acc +% 4u8; }
    if vis_changed() == 1u8 { acc = acc +% 8u8; }
    if CUR == (Vis { tidx: 5u8, blink: true, active: true }) { acc = acc +% 16u8; }

    W_A = WideBits { lo: 3u8, flag: true, hi: 0xA5u8, tail: false };
    W_B = WideBits { lo: 3u8, flag: true, hi: 0xA5u8, tail: false };
    if same_wide(W_A, W_B) { acc = acc +% 32u8; }
    W_B.tail = true;
    if !same_wide(W_A, W_B) { acc = acc +% 64u8; }

    let arr1: [Vis; 2] = [OLD, CUR];
    let arr2: [Vis; 2] = [OLD, CUR];
    if arr1 == arr2 { acc = acc +% 128u8; }
    acc
}
"#;
    let prog = aun_front::compile_str(0, src).expect("front #962 bits eq");
    let out = aun_z80::compile_z80_with_options(
        &prog,
        &[],
        CompileOptions {
            code_origin: 0x0100,
            ram_base: 0x8000,
            ..CompileOptions::release()
        },
    )
    .expect("z80 #962 bits eq");

    let section = |name: &str| -> &str {
        let marker = format!("\n{name}:\n");
        let after = out
            .asm_listing
            .split(&marker)
            .nth(1)
            .unwrap_or_else(|| panic!("missing {name} in asm:\n{}", out.asm_listing));
        after.split("\n\n").next().unwrap_or(after)
    };
    let vc = section("vis_changed");
    assert!(
        vc.contains("cp ") && !vc.contains("and "),
        "issue #962: expected unmasked byte cp in vis_changed:\n{vc}"
    );
    let sv = section("same_vis");
    assert!(
        sv.contains("cp ") && !sv.contains("and "),
        "issue #962: expected unmasked byte cp in same_vis:\n{sv}"
    );

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["__aun_start"], 0, 100_000);
    assert_eq!(cpu.a, 255u8, "issue #962 bits eq runtime mismatch");
}
