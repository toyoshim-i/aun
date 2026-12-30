use super::*;

#[test]
fn issue663_named_bool_short_circuits_remove_dead_io() {
    let p = aun_front::compile_str(
        0,
        r#"
        const OFF: bool = false;
        const ON: bool = true;
        pub fn main() {
            if OFF { io_out(1u8, 2u8); }
            if OFF && io_in(3u8) != 0u8 { io_out(4u8, 5u8); }
            if ON || io_in(6u8) != 0u8 { io_out(7u8, 8u8); }
        }"#,
    )
    .unwrap();
    let out = aun_z80::compile_z80_with_options(&p, &[], CompileOptions::release()).unwrap();
    let asm = out.asm_listing;
    assert_eq!(asm.matches("out (").count(), 1, "{asm}");
    assert!(!asm.contains("in a, ("), "{asm}");
}

#[test]
fn issue661_dynamic_io_uses_allocated_values() {
    let p = aun_front::compile_str(
        0,
        r#"
        volatile static mut PORT: u8;
        volatile static mut DATA: u8;
        pub fn main() {
            PORT = 0xf0u8;
            DATA = 0x35u8;
            let p: u8 = PORT +% 1u8;
            let v: u8 = DATA +% 7u8;
            io_out(p, 0x40u8);
            io_out(p, v);
            let r: u8 = io_in(p);
            DATA = r;
        }"#,
    )
    .unwrap();
    let out = aun_z80::compile_z80_with_options(&p, &[], CompileOptions::release()).unwrap();
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["main"], 0, 500_000);
    assert_eq!(hal.last_tb, 0x3c, "{}", out.asm_listing);
}

pub(super) fn check_pack_effort(
    src: &str,
    compile: impl Fn(&aun_ir::IrProgram, bool) -> Result<aun_z80::LinkOutput, String>,
) {
    // #662: one byte of secondary capacity cannot hold an aligned image.
    let tight = aun_front::compile_str(0, &src.replace("0xD6FF", "0xD600")).unwrap();
    for max in [false, true] {
        let err = compile(&tight, max).expect_err("impossible overlay should fail");
        assert!(err.contains("exceeds"), "{err}");
        assert_eq!(err.contains("--pack-effort=max"), !max, "{err}");
    }
}

#[test]
fn issue664_volatile_word_truncation_preserves_width_without_spilling() {
    let p = aun_front::compile_str(
        0,
        r#"
        extern "asm" {
            volatile static mut _ticks: u16;
            fn _wait(t: u8 in A) clobbers(AF);
        }
        pub fn main() { let t: u8 = _ticks as u8; _wait(t); }
    "#,
    )
    .unwrap();
    let (asm, _, _) = compile_z80_sdasz80("ticks", &p, CompileOptions::release()).unwrap();
    let body = asm.split_once("main:").unwrap().1;
    assert!(
        body.contains("ld hl, (_ticks)")
            && body.contains("ld a, l")
            && !body.contains("push af")
            && !body.contains("__aun_ram"),
        "{asm}"
    );
}

#[test]
fn issue671_dynamic_port_loop_counter_stays_in_register() {
    let p = aun_front::compile_str(
        0,
        r#"
        #[inline(never)]
        pub fn read_keys(buf15: &mut [u8; 15] in HL) {
            for i in 0u8..15u8 {
                buf15[i] = !io_in(i);
            }
        }

        #[inline(never)]
        pub fn set_pal(pal_rb: &[u8; 8] in HL, pal_g: &[u8; 8] in DE) {
            for i in 0u8..8u8 {
                let port: u8 = 0x54u8 +% i;
                io_out(port, pal_rb[i]);
                io_out(port, pal_g[i]);
            }
        }

        static mut BUF: [u8; 15];
        static mut RB: [u8; 8];
        static mut G: [u8; 8];
        pub fn main() {
            read_keys(&mut BUF);
            set_pal(&RB, &G);
        }
    "#,
    )
    .unwrap();
    let out = aun_z80::compile_z80_with_options(&p, &[], CompileOptions::release()).unwrap();
    let asm = &out.asm_listing;
    let extract_fn = |name: &str| -> String {
        let hdr = format!("{name}:");
        let start = asm.find(&hdr).expect(name);
        let body = &asm[start..];
        let end = body.find("\n    ret\n").map_or(body.len(), |o| o + 9);
        body[..end].to_string()
    };
    let rk = extract_fn("read_keys");
    let sp = extract_fn("set_pal");
    assert!(
        !rk.contains("__aun_ram"),
        "issue #671: read_keys should keep loop counter in register without __aun_ram spills:\n{rk}"
    );
    assert!(
        !sp.contains("__aun_ram"),
        "issue #671: set_pal should keep loop counter/port in registers without __aun_ram spills:\n{sp}"
    );
}

#[test]
fn issue672_walk_array_params_in_hl_de_instead_of_ix_iy() {
    let p = aun_front::compile_str(
        0,
        r#"
        #[inline(never)]
        pub fn plain_loop(buf15: &mut [u8; 15] in HL) {
            for i in 0u8..15u8 {
                buf15[i] = !i;
            }
        }

        #[inline(never)]
        pub fn copy_two(a: &[u8; 8] in HL, b: &[u8; 8] in DE) {
            for i in 0u8..8u8 {
                io_out(0x54u8, a[i]);
                io_out(0x54u8, b[i]);
            }
        }

        #[inline(never)]
        pub fn set_pal(pal_rb: &[u8; 8] in HL, pal_g: &[u8; 8] in DE) {
            for i in 0u8..8u8 {
                let port: u8 = 0x54u8 +% i;
                io_out(port, pal_rb[i]);
                io_out(port, pal_g[i]);
            }
        }

        static mut BUF: [u8; 15];
        static mut RB: [u8; 8];
        static mut G: [u8; 8];
        pub fn main() {
            plain_loop(&mut BUF);
            copy_two(&RB, &G);
            set_pal(&RB, &G);
        }
    "#,
    )
    .unwrap();
    let out = aun_z80::compile_z80_with_options(&p, &[], CompileOptions::release()).unwrap();
    let asm = &out.asm_listing;
    let extract_fn = |name: &str| -> String {
        let hdr = format!("{name}:");
        let start = asm.find(&hdr).expect(name);
        let body = &asm[start..];
        let end = body.find("\n    ret\n").map_or(body.len(), |o| o + 9);
        body[..end].to_string()
    };
    for name in ["plain_loop", "copy_two", "set_pal"] {
        let body = extract_fn(name);
        assert!(
            !body.contains("ix") && !body.contains("iy"),
            "issue #672: {name} should walk HL/DE instead of IX/IY:\n{body}"
        );
    }
}

#[test]
fn issue673_coalesce_adjacent_and_loop_with_bank_regions() {
    let p = aun_front::compile_str(
        0,
        r#"
        #[export("_g_level")]
        static mut G_LEVEL: u8 = 0u8;

        target demo : z80 {
            bank_group HighWindow @ 0xC000..0xFFFF {
                bank HighMainRam @ 0xC000..0xFFFF;
                bank VramB @ 0xC000..0xFFFF requires di;
                bank VramR @ 0xC000..0xFFFF requires di;
                bank VramG @ 0xC000..0xFFFF requires di;
                default HighMainRam;
                switch(to) {
                    HighMainRam => {
                        io_out(0x5F, 0x00);
                        io_out(0xE4, _g_level);
                    }
                    VramB => { io_out(0x5C, 0x00); }
                    VramR => { io_out(0x5D, 0x00); }
                    VramG => { io_out(0x5E, 0x00); }
                }
            }
            interrupt_controller Int {
                disable => asm!("di");
                enable  => asm!("ei");
            }
        }

        #[inline(never)]
        pub fn straight() {
            with bank(VramB) { unsafe { mem_write_u8_volatile(0xC000u16, 0x11u8); } }
            with bank(VramR) { unsafe { mem_write_u8_volatile(0xC000u16, 0x22u8); } }
            with bank(VramG) { unsafe { mem_write_u8_volatile(0xC000u16, 0x33u8); } }
        }

        #[inline(never)]
        pub fn blit_cols(w: u8) {
            for x in 0u8..w {
                let addr: u16 = 0xC000u16 +% (x as u16);
                with bank(VramB) { unsafe { mem_write_u8_volatile(addr, 0x11u8); } }
                with bank(VramR) { unsafe { mem_write_u8_volatile(addr, 0x22u8); } }
                with bank(VramG) { unsafe { mem_write_u8_volatile(addr, 0x33u8); } }
            }
        }

        pub fn main() {
            straight();
            blit_cols(4u8);
        }
    "#,
    )
    .unwrap();
    let out = aun_z80::compile_z80_with_options(&p, &[], CompileOptions::release()).unwrap();
    let asm = &out.asm_listing;
    let body_asm = asm.split("\nstraight:\n").nth(1).unwrap_or(asm);
    // Across both `straight` and `blit_cols`, there must be exactly 2 `di`s (one per function)
    // and at most 2 default restores / `ei`s (1 if tail-merged).
    assert_eq!(
        body_asm.matches("\n    di\n").count() + usize::from(body_asm.starts_with("    di\n")),
        2,
        "issue #673: expected 1 `di` per function:\n{asm}"
    );
    assert!(
        (1..=2).contains(&asm.matches("\n    ei\n").count()),
        "issue #673: expected 1..=2 `ei`s total:\n{asm}"
    );
    assert!(
        (1..=2).contains(&asm.matches("out (0x5F), a").count()),
        "issue #673: expected 1..=2 default restores (0x5F) total:\n{asm}"
    );
    // In `blit_cols`, `di` must precede the loop back-branch and `out (0x5F), a` / `ei` must
    // follow the loop back-branch.
    let bc_start = asm.find("blit_cols:").expect("blit_cols");
    let bc_end = asm[bc_start..]
        .find("\n    ret\n")
        .map_or(asm.len(), |o| bc_start + o + 9);
    let bc = &asm[bc_start..bc_end];
    let di_pos = bc.find("\n    di\n").unwrap();
    let restore_pos = bc.find("out (0x5F), a").unwrap();
    let back_br = bc.rfind("jr ").or_else(|| bc.rfind("djnz ")).unwrap();
    assert!(
        di_pos < back_br && restore_pos > back_br,
        "issue #673: blit_cols should hoist di before loop and restore after loop:\n{bc}"
    );
}

#[test]
fn issue674_volatile_rmw_no_spills_or_push_pop_af() {
    let p = aun_front::compile_str(
        0,
        r#"
        volatile static mut M: u8 = 0x0Fu8;
        volatile static mut V: u8 = 0x05u8;

        #[inline(never)]
        pub fn rmw(gv: u16, m: u8, v: u8) {
            unsafe {
                mem_write_u8_volatile(gv, (mem_read_u8_volatile(gv) & !m) | v);
            }
        }

        pub fn main() {
            M = 0x0Fu8;
            V = 0x05u8;
            rmw(0xD000u16, M, V);
        }
    "#,
    )
    .unwrap();
    let out = aun_z80::compile_z80_with_options(&p, &[], CompileOptions::release()).unwrap();
    let asm = &out.asm_listing;
    let start = asm.find("rmw:").expect("rmw");
    let end = asm[start..]
        .find("\n    ret\n")
        .map_or(asm.len(), |o| start + o + 9);
    let body = &asm[start..end];
    assert!(
        !body.contains("__aun_ram") && !body.contains("push af") && !body.contains("pop af"),
        "issue #674: rmw should keep gv/m/v in registers without __aun_ram or push/pop af:\n{body}"
    );
    // Execute in Z80 emulator to verify exact result: (0xA3 & !0x0F) | 0x05 == 0xA5.
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.ram[0xD000] = 0xA3;
    cpu.call(&mut hal, out.symbols["main"], 0, 500_000);
    assert_eq!(cpu.ram[0xD000], 0xA5, "rmw result:\n{body}");
}

#[test]
fn issue676_retarget_trampoline_and_invert_branch() {
    let p = aun_front::compile_str(
        0,
        r#"
        static mut BROKEN_L: bool = false;
        static mut BROKEN_R: bool = false;
        static mut HP: [u8; 6] = [0u8; 6];

        #[inline(never)]
        pub fn hook(k: u8) {
            unsafe { asm!("nop"); }
        }

        #[inline(never)]
        pub fn check() -> u8 {
            let mut newly_l: bool = false;
            let mut newly_r: bool = false;
            if !BROKEN_L && HP[0u8] == 0u8 && HP[1u8] == 0u8 && HP[2u8] == 0u8 {
                BROKEN_L = true;
                hook(1u8);
                newly_l = true;
            }
            if !BROKEN_R && HP[3u8] == 0u8 && HP[4u8] == 0u8 && HP[5u8] == 0u8 {
                BROKEN_R = true;
                hook(2u8);
                newly_r = true;
            }
            (newly_l as u8) | ((newly_r as u8) << 1u8)
        }

        pub fn main() {
            hook(check());
        }
    "#,
    )
    .unwrap();
    let out = aun_z80::compile_z80_with_options(&p, &[], CompileOptions::release()).unwrap();
    let asm = &out.asm_listing;
    let start = asm.find("check:").expect("check");
    let end = asm[start..]
        .find("\n    ret\n")
        .map_or(asm.len(), |o| start + o + 9);
    let body = &asm[start..end];
    // Must not contain any jump-only `_bbN: jr check_tail...` trampoline!
    let lines: Vec<&str> = body.lines().map(str::trim).collect();
    for w in lines.windows(2) {
        if w[0].ends_with(':')
            && w[0].contains("_bb")
            && (w[1].starts_with("jr check_tail") || w[1].starts_with("jp check_tail"))
        {
            panic!(
                "issue #676: jump-only trampoline `{}` -> `{}` should be eliminated:\n{body}",
                w[0], w[1]
            );
        }
    }
}

#[test]
fn issue677_fold_bitwise_chains_and_known_zero_masks() {
    let p = aun_front::compile_str(
        0,
        r#"
        static mut PENDING: u8 = 0u8;
        const PATCH_A: u8 = 0x01u8;
        const PATCH_B: u8 = 0x04u8;

        #[inline(never)]
        pub fn mark() {
            PENDING = PENDING | PATCH_A | PATCH_B;
        }

        static mut BROKEN_L: bool = false;
        static mut BROKEN_R: bool = false;
        static mut HP: [u8; 6] = [0u8; 6];
        static mut OUT_R: u8 = 0u8;

        #[inline(never)]
        pub fn hook(k: u8) {
            unsafe { asm!("nop"); }
        }

        #[inline(never)]
        pub fn check() -> u8 {
            let mut newly_l: bool = false;
            let mut newly_r: bool = false;
            if !BROKEN_L && HP[0u8] == 0u8 && HP[1u8] == 0u8 && HP[2u8] == 0u8 {
                BROKEN_L = true;
                hook(1u8);
                newly_l = true;
            }
            if !BROKEN_R && HP[3u8] == 0u8 && HP[4u8] == 0u8 && HP[5u8] == 0u8 {
                BROKEN_R = true;
                hook(2u8);
                newly_r = true;
            }
            (newly_l as u8) | ((newly_r as u8) << 1u8)
        }

        pub fn main() {
            mark();
            OUT_R = check();
        }
    "#,
    )
    .unwrap();
    let out = aun_z80::compile_z80_with_options(&p, &[], CompileOptions::release()).unwrap();
    let asm = &out.asm_listing;

    // Repro 1: `PENDING | 0x01 | 0x04` must fold into a single `or 0x05`.
    let m_start = asm.find("mark:").expect("mark");
    let m_end = asm[m_start..]
        .find("\n    ret\n")
        .map_or(asm.len(), |o| m_start + o + 9);
    let mark_body = &asm[m_start..m_end];
    assert!(
        mark_body.contains("or 0x05")
            && !mark_body.contains("or 0x01")
            && !mark_body.contains("or 0x04"),
        "issue #677 repro 1: expected folded `or 0x05`:\n{mark_body}"
    );

    // Repro 2 & 3: `check()` must not emit `and 0xFE`, `and 0xFD`, `and 0x01`, `and 0x02`, or `or e`.
    let c_start = asm.find("check:").expect("check");
    let c_end = asm[c_start..]
        .find("\n    ret\n")
        .map_or(asm.len(), |o| c_start + o + 9);
    let check_body = &asm[c_start..c_end];
    for forbidden in ["and 0xFE", "and 0xFD", "and 0x01", "and 0x02", "or e"] {
        assert!(
            !check_body.contains(forbidden),
            "issue #677 repro 2/3: unexpected `{forbidden}` in check():\n{check_body}"
        );
    }

    // Verify execution in Z80 emulator: PENDING becomes 0x05, check() returns 0x03 (both L & R broken).
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["main"], 0, 500_000);
    let pending_addr = out.symbols["PENDING"] as usize;
    let out_r_addr = out.symbols["OUT_R"] as usize;
    assert_eq!(cpu.ram[pending_addr], 0x05, "PENDING:\n{mark_body}");
    assert_eq!(cpu.ram[out_r_addr], 0x03, "OUT_R:\n{check_body}");
}

#[test]
fn issue682_reuse_bank_array_element_addr_and_zero_a() {
    let p = aun_front::compile_str(
        0,
        r#"
        #[export("_g_level")]
        static mut G_LEVEL: u8 = 0u8;
        static mut G_G: u16 = 3u16;
        static mut G_V: [u8; 3] = [1u8, 2u8, 3u8];

        target demo : z80 {
            space MainRam @ 0x0100..0xBFFF;
            bank_group HighWindow @ 0xC000..0xFFFF {
                bank HighMainRam @ 0xC000..0xFFFF;
                bank VramB @ 0xC000..0xFFFF requires di;
                bank VramR @ 0xC000..0xFFFF requires di;
                bank VramG @ 0xC000..0xFFFF requires di;
                default HighMainRam;
                switch(to) {
                    HighMainRam => { io_out(0x5F, 0x00); io_out(0xE4, _g_level); }
                    VramB => { io_out(0x5C, 0x00); }
                    VramR => { io_out(0x5D, 0x00); }
                    VramG => { io_out(0x5E, 0x00); }
                }
            }
        }

        #[space(VramB)]
        static mut GV_B: [u8; 16000] @ 0xC000;
        #[space(VramR)]
        static mut GV_R: [u8; 16000] @ 0xC000;
        #[space(VramG)]
        static mut GV_G: [u8; 16000] @ 0xC000;

        #[inline(never)]
        pub fn put3(g: u16, vb: u8, vr: u8, vg: u8) {
            with bank(VramB) { GV_B[g] = vb; }
            with bank(VramR) { GV_R[g] = vr; }
            with bank(VramG) { GV_G[g] = vg; }
        }

        #[export("_main")]
        pub fn main() {
            put3(G_G, G_V[0u8], G_V[1u8], G_V[2u8]);
        }
    "#,
    )
    .unwrap();
    let out = aun_z80::compile_z80_with_options(
        &p,
        &[],
        CompileOptions {
            ram_base: 0x6000,
            ..CompileOptions::release()
        },
    )
    .unwrap();
    let asm = &out.asm_listing;
    let start = asm.find("put3:").expect("put3");
    let end = asm[start..]
        .find("\n    ret\n")
        .map_or(asm.len(), |o| start + o + 9);
    let body = &asm[start..end];
    assert!(
        !body.contains("__aun_ram"),
        "issue #682: put3 must not spill `g` to __aun_ram:\n{body}"
    );
    assert!(
        !body.contains("__aun_out_"),
        "issue #682: put3 must not call an outlined address-recompute helper:\n{body}"
    );
    let add_hl_count = body.matches("add hl, de").count() + body.matches("add a, 0xC0").count();
    assert_eq!(
        add_hl_count, 1,
        "issue #682: put3 must compute base+g exactly once (got {add_hl_count}):\n{body}"
    );
    let xor_a_count = body.matches("xor a").count();
    assert!(
        xor_a_count <= 2,
        "issue #682: put3 should reuse zeroed A across bank outs (got {xor_a_count} `xor a`):\n{body}"
    );
}

#[test]
fn issue684_byte_cursor_hl_across_call_and_outer_countdown() {
    let p = aun_front::compile_str(
        0,
        r#"
        static mut N: u8 = 3u8;

        #[inline(never)]
        fn get() -> u8 {
            io_in(0x10u8)
        }

        #[inline(never)]
        pub fn load(dst0: u16, nsec: u8) {
            let mut dst: u16 = dst0;
            for _s in 0u8..nsec {
                for _b in 0u16..256u16 {
                    unsafe { mem_write_u8(dst, get()); }
                    dst = dst +% 1u16;
                }
            }
        }

        #[export("_main")]
        pub fn main() {
            load(0x8000u16, N);
        }
    "#,
    )
    .unwrap();
    let out = aun_z80::compile_z80_with_options(&p, &[], CompileOptions::release()).unwrap();
    let body = slice_fn(&out.asm_listing, "load:", "\n_main:");
    assert!(
        !body.contains("ix"),
        "issue #684: load must demote byte cursor from IX to HL across HL-clean call:\n{body}"
    );
    let loop_body = &body[body.find("load_bb").expect("load loop")..];
    assert!(
        !loop_body.contains("__aun_ram"),
        "issue #684: load must count down nsec in a register without reloading bound inside loop:\n{body}"
    );
    assert!(
        body.contains("ld (hl), a") && body.contains("inc hl") && body.contains("djnz"),
        "issue #684: expected ld (hl), a; inc hl; djnz inner loop:\n{body}"
    );
}

#[test]
fn issue683_derived_iv_and_split_or_accumulators() {
    let p = aun_front::compile_str(
        0,
        r#"
        static mut PA: [u8; 8] = [0u8; 8];
        static mut PB: [u8; 8] = [0u8; 8];

        #[inline(never)]
        pub fn set_pal_flags(pal_rb: &[u8; 8] in HL, pal_g: &[u8; 8] in DE) -> u8 in A {
            let mut flags: u8 = 0u8;
            for i in 0u8..8u8 {
                let port: u8 = 0x54u8 +% i;
                let rb: u8 = pal_rb[i];
                io_out(port, rb);
                let g: u8 = pal_g[i];
                io_out(port, g);
                flags |= (rb & 0x24u8) | (g & 0x04u8);
            }
            flags
        }

        #[export("_main")]
        pub fn main() {
            io_out(0x53u8, set_pal_flags(&PA, &PB));
        }
    "#,
    )
    .unwrap();
    let out = aun_z80::compile_z80_with_options(&p, &[], CompileOptions::release()).unwrap();
    let asm = &out.asm_listing;
    let start = asm.find("set_pal_flags:").expect("set_pal_flags");
    let end = asm[start..]
        .find("\n_main:")
        .map_or(asm.len(), |o| start + o);
    let body = &asm[start..end];
    assert!(
        !body.contains("add a, 0x54"),
        "issue #683: derived IV `0x54 + i` must be shifted directly into the loop counter:\n{body}"
    );
    assert!(
        !body.contains("__aun_ram"),
        "issue #683: flags accumulator must stay in a register without RAM spills:\n{body}"
    );
    assert!(
        !body.contains("ix") && !body.contains("iy"),
        "issue #683: pal_rb/pal_g must stay in HL/DE without IX/IY:\n{body}"
    );
}

#[test]
fn issue686_nonconst_accumulator_init_keeps_hl_de_without_spills() {
    let p = aun_front::compile_str(
        0,
        r#"
        static mut PA: [u8; 8] = [0u8; 8];
        static mut PB: [u8; 8] = [0u8; 8];

        #[inline(never)]
        pub fn set_pal_flags(pal_rb: &[u8; 8] in HL, pal_g: &[u8; 8] in DE) -> u8 in A {
            let mut flags: u8 = pal_g[0u8] & 0x80u8;
            for i in 0u8..8u8 {
                let port: u8 = 0x54u8 +% i;
                let rb: u8 = pal_rb[i];
                io_out(port, rb);
                let g: u8 = pal_g[i];
                io_out(port, g);
                flags |= (rb & 0x24u8) | (g & 0x04u8);
            }
            flags
        }

        #[inline(never)]
        pub fn set_pal_flags_branch(pal_rb: &[u8; 8] in HL, pal_g: &[u8; 8] in DE) -> u8 in A {
            let mut flags: u8 = if io_in(0x40u8) == 0u8 { 0x80u8 } else { 0u8 };
            for i in 0u8..8u8 {
                let port: u8 = 0x54u8 +% i;
                let rb: u8 = pal_rb[i];
                io_out(port, rb);
                let g: u8 = pal_g[i];
                io_out(port, g);
                flags |= (rb & 0x24u8) | (g & 0x04u8);
            }
            flags
        }

        #[export("_main")]
        pub fn main() {
            io_out(0x53u8, set_pal_flags(&PA, &PB));
            io_out(0x53u8, set_pal_flags_branch(&PA, &PB));
        }
    "#,
    )
    .unwrap();
    let out = aun_z80::compile_z80_with_options(&p, &[], CompileOptions::release()).unwrap();
    let asm = &out.asm_listing;
    for (name, next_lbl) in [
        ("set_pal_flags", "\nset_pal_flags_branch:"),
        ("set_pal_flags_branch", "\n_main:"),
    ] {
        let lbl = format!("{name}:");
        let start = asm.find(&lbl).unwrap_or_else(|| panic!("missing {name}"));
        let end = asm[start..].find(next_lbl).map_or(asm.len(), |o| start + o);
        let body = &asm[start..end];
        assert!(
            !body.contains("ix") && !body.contains("iy"),
            "issue #686: {name} must keep pal_rb/pal_g in HL/DE without IX/IY:\n{body}"
        );
        assert!(
            !body.contains("__aun_ram"),
            "issue #686: {name} must not spill DE/HL/flags to __aun_ram:\n{body}"
        );
    }
}

#[test]
fn issue687_hoist_di_and_bank_restore_out_of_multi_plane_loop() {
    let p = aun_front::compile_str(
        0,
        r#"
        #[export("_g_level")]
        static mut G_LEVEL: u8 = 0u8;

        target demo : z80 {
            bank_group HighWindow @ 0xC000..0xFFFF {
                bank HighMainRam @ 0xC000..0xFFFF;
                bank VramB @ 0xC000..0xFFFF requires di;
                bank VramR @ 0xC000..0xFFFF requires di;
                bank VramG @ 0xC000..0xFFFF requires di;
                default HighMainRam;
                switch(to) {
                    HighMainRam => {
                        io_out(0x5F, 0x00);
                        io_out(0xE4, _g_level);
                    }
                    VramB => { io_out(0x5C, 0x00); }
                    VramR => { io_out(0x5D, 0x00); }
                    VramG => { io_out(0x5E, 0x00); }
                }
            }
            interrupt_controller Int {
                disable => asm!("di");
                enable  => asm!("ei");
            }
        }

        #[space(VramB)] static mut GB: [u8; 16000] @ 0xC000;
        #[space(VramR)] static mut GR: [u8; 16000] @ 0xC000;
        #[space(VramG)] static mut GG: [u8; 16000] @ 0xC000;
        static mut SRC: [u8; 64] = [0u8; 64];

        #[inline(never)]
        pub fn blit_row(g0: u16, n: u8) {
            let mut g: u16 = g0;
            let mut p: u8 = 0u8;
            for _c in 0u8..n {
                let vb: u8 = SRC[p];
                let vr: u8 = SRC[p +% 1u8];
                let vg: u8 = SRC[p +% 2u8];
                with bank(VramB) { GB[g] = vb; }
                with bank(VramR) { GR[g] = vr; }
                with bank(VramG) { GG[g] = vg; }
                p = p +% 3u8;
                g = g +% 1u16;
            }
        }

        #[inline(never)]
        pub fn blit_row_cond(g0: u16, n: u8) {
            let mut g: u16 = g0;
            let mut p: u8 = 0u8;
            for _c in 0u8..n {
                let vb: u8 = SRC[p];
                if vb != 0u8 {
                    let vr: u8 = SRC[p +% 1u8];
                    let vg: u8 = SRC[p +% 2u8];
                    with bank(VramB) { GB[g] = vb; }
                    with bank(VramR) { GR[g] = vr; }
                    with bank(VramG) { GG[g] = vg; }
                }
                p = p +% 3u8;
                g = g +% 1u16;
            }
        }

        #[export("_main")]
        pub fn main() {
            blit_row(80u16, 8u8);
            blit_row_cond(80u16, 8u8);
        }
    "#,
    )
    .unwrap();
    let out = aun_z80::compile_z80_with_options(&p, &[], CompileOptions::release()).unwrap();
    let asm = &out.asm_listing;
    for (name, next_lbl) in [
        ("blit_row", "\nblit_row_cond:"),
        ("blit_row_cond", "\n_main:"),
    ] {
        let lbl = format!("{name}:");
        let start = asm.find(&lbl).unwrap_or_else(|| panic!("missing {name}"));
        let end = asm[start..].find(next_lbl).map_or(asm.len(), |o| start + o);
        let body = &asm[start..end];
        // `di`, default-bank restore (`out (0x5F)` / `out (0xE4)` / `ei`), and `0xC000 + g`
        // base addition must all be hoisted out of the loop body.
        // Locate the actual loop backedge (`djnz <lbl>` or backward `jr nz/c, <lbl>`) and
        // slice `[label_pos..backedge_pos]` so out-of-line exit blocks placed before the loop
        // body are not misread as part of the loop.
        let (loop_start, loop_body_end) = ["djnz ", "jr nz, ", "jr c, "]
            .into_iter()
            .filter_map(|kw| {
                let mut search_end = body.len();
                while let Some(pos) = body[..search_end].rfind(kw) {
                    let tgt = body[pos + kw.len()..].lines().next().unwrap_or("").trim();
                    let def = format!("\n{tgt}:");
                    if let Some(lbl_pos) = body[..pos].find(&def) {
                        return Some((lbl_pos + 1, pos));
                    }
                    search_end = pos;
                }
                None
            })
            .next()
            .unwrap_or_else(|| panic!("missing loop backedge in {name}:\n{body}"));
        let loop_body = &body[loop_start..loop_body_end];
        assert!(
            !loop_body.contains("\n    di\n")
                && !loop_body.contains("\n    ei\n")
                && !loop_body.contains("out (0x5F)")
                && !loop_body.contains("out (0xE4)"),
            "issue #687: {name} must hoist di / default-bank restore out of loop:\n{body}"
        );
        assert!(
            !loop_body.contains("0xC000"),
            "issue #687: {name} must hoist 0xC000 + g into a stepped pointer across iterations:\n{body}"
        );
        if name == "blit_row" {
            assert!(
                !loop_body.contains("__aun_ram"),
                "issue #687: {name} loop body must not spill g or plane bytes to __aun_ram:\n{body}"
            );
        }
    }
}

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
fn issue694_hal_pc88_leftovers_dead_ix_iy_read_keys_wait_vsync_start() {
    let src = r#"
static mut PAL_A: [u8; 8] = [0u8; 8];
static mut PAL_B: [u8; 8] = [0u8; 8];
static mut KEYS: [u8; 15] = [0u8; 15];
#[export("_g_vrtc_ticks")]
volatile static mut G_TICKS: u16 = 0u16;

pub struct DiskRamOp {
    trk: u8,
    sec: u8,
    nsec: u8,
    dst_addr: u16,
}
static mut OP: DiskRamOp = DiskRamOp { trk: 1u8, sec: 2u8, nsec: 3u8, dst_addr: 0x8000u16 };

#[inline(never)]
pub fn set_pal_flags(a: &[u8; 8] in HL, b: &[u8; 8] in DE) -> u8 in A {
    let mut flags: u8 = if (b[0] & 0x06u8) == 0x06u8 { 0x80u8 } else { 0u8 };
    for i in 0u8..8u8 {
        let p: u8 = 0x54u8 +% i;
        let va: u8 = a[i];
        io_out(p, va);
        let vb: u8 = b[i];
        io_out(p, vb);
        flags = flags | ((va & 0x24u8) | (vb & 0x04u8));
    }
    flags
}

#[inline(never)]
pub fn read_keys(buf15: &mut [u8; 15] in HL) {
    for i in 0u8..15u8 {
        buf15[i] = !io_in(i);
    }
}

#[inline(never)]
pub fn wait_vsync(prev: u8 in A) -> u16 in HL {
    let mut spin: u16 = 0u16;
    while (G_TICKS as u8) == prev {
        spin = spin +% 1u16;
    }
    spin
}

#[inline(never)]
pub fn take(n: u8 in A, ts: u16 in DE) {
    io_out(n, (ts >> 8u16) as u8);
    io_out(n, ts as u8);
}

#[inline(never)]
pub fn start(op: &DiskRamOp) {
    take(op.nsec, ((op.trk as u16) << 8u16) | (op.sec as u16));
}

#[export("_main")]
pub fn main() {
    io_out(0x10u8, set_pal_flags(&PAL_A, &PAL_B));
    read_keys(&mut KEYS);
    io_out(0x10u8, wait_vsync(io_in(0x11u8)) as u8);
    start(&OP);
}
"#;
    let prog = aun_front::compile_str(0, src).unwrap();
    let out = aun_z80::compile_z80_with_options(
        &prog,
        &[],
        CompileOptions {
            ram_base: 0x6000,
            ..CompileOptions::release()
        },
    )
    .unwrap();
    let asm = &out.asm_listing;
    let slice_fn = |name: &str, next: &str| -> &str {
        let s = asm
            .find(&format!("\n{name}:"))
            .map(|p| p + 1)
            .or_else(|| asm.find(&format!("{name}:")))
            .expect(name);
        let e = asm[s..]
            .find(&format!("\n{next}:"))
            .map_or(asm.len(), |o| s + o);
        &asm[s..e]
    };

    // 1. set_pal_flags: no dead push/pop ix/iy, no __aun_ram DE spill, uses ld a, (de).
    let spf = slice_fn("set_pal_flags", "read_keys");
    assert!(
        !spf.contains("ix") && !spf.contains("iy") && !spf.contains("__aun_ram"),
        "issue #694.1: set_pal_flags must not emit dead IX/IY saves or __aun_ram DE spill:\n{spf}"
    );
    assert!(
        spf.contains("ld a, (de)"),
        "issue #694.1: set_pal_flags should read (de) directly without ex de, hl round trip:\n{spf}"
    );

    // 2. read_keys: stays in HL without IX or ld h, c detour.
    let rk = slice_fn("read_keys", "wait_vsync");
    assert!(
        !rk.contains("ix") && !rk.contains("ld h, c"),
        "issue #694.2: read_keys must keep cursor in HL without IX or ld h, c detour:\n{rk}"
    );

    // 3. wait_vsync: keeps prev in register without spilling prev to __aun_ram.
    let wv = slice_fn("wait_vsync", "_main");
    let ram_refs = wv.matches("__aun_ram").count();
    assert!(
        ram_refs <= 1,
        "issue #694.3: wait_vsync must only reference G_TICKS in __aun_ram, not spill prev:\n{wv}"
    );

    // 4. start: uses ld e, (hl) without push/pop hl or ex de, hl detour.
    let st = slice_fn("start", "take");
    assert!(
        st.contains("ld e, (hl)") && !st.contains("ex de, hl") && !st.contains("push hl"),
        "issue #694.4: start must fold u16 hi|lo build to ld d,(hl); inc hl; ld e,(hl); inc hl:\n{st}"
    );
}

#[test]
fn issue697_fusion_blit_unswitches_front_and_walks_src_osr_pointer() {
    let src = r#"
#[export("_g_level")]
static mut G_LEVEL: u8 = 0u8;

target demo : z80 {
    bank_group HighWindow @ 0xC000..0xFFFF {
        bank HighMainRam @ 0xC000..0xFFFF;
        bank VramB @ 0xC000..0xFFFF requires di;
        bank VramR @ 0xC000..0xFFFF requires di;
        bank VramG @ 0xC000..0xFFFF requires di;
        default HighMainRam;
        switch(to) {
            HighMainRam => {
                io_out(0xF1, _g_level);
            }
            VramB => { io_out(0xF2, 0x00); }
            VramR => { io_out(0xF3, 0x00); }
            VramG => { io_out(0xF4, 0x00); }
        }
    }
    interrupt_controller Int {
        disable => asm!("di");
        enable  => asm!("ei");
    }
}

#[space(VramB)] static mut GB: [u8; 16000] @ 0xC000;
#[space(VramR)] static mut GR: [u8; 16000] @ 0xC000;
#[space(VramG)] static mut GG: [u8; 16000] @ 0xC000;
static mut SRC: [u8; 256] = [0u8; 256];

#[inline(never)]
pub fn blit_row(g0: u16, n_cols: u8, front: bool, pos: u8) {
    let mut g: u16 = g0;
    let mut p: u8 = pos;
    for _c in 0u8..n_cols {
        let m: u8 = SRC[p];
        if m != 0u8 {
            let vb: u8 = SRC[p +% 1u8];
            let vr: u8 = SRC[p +% 2u8];
            let vg: u8 = SRC[p +% 3u8];
            if front && m != 0xFFu8 {
                let k: u8 = !m;
                with bank(VramB) { GB[g] = (GB[g] & k) | vb; }
                with bank(VramR) { GR[g] = (GR[g] & k) | vr; }
                with bank(VramG) { GG[g] = (GG[g] & k) | vg; }
            } else {
                with bank(VramB) { GB[g] = vb; }
                with bank(VramR) { GR[g] = vr; }
                with bank(VramG) { GG[g] = vg; }
            }
        }
        p = p +% 4u8;
        g = g +% 1u16;
    }
}

#[export("_main")]
pub fn main() {
    blit_row(80u16, io_in(0x10u8), io_in(0x11u8) != 0u8, 0u8);
}
"#;
    let prog = aun_front::compile_str(0, src).unwrap();
    let out = aun_z80::compile_z80_with_options(
        &prog,
        &[],
        CompileOptions {
            ram_base: 0x6000,
            ..CompileOptions::release()
        },
    )
    .unwrap();
    let asm = &out.asm_listing;
    let start = asm.find("blit_row:").expect("blit_row");
    let end = asm[start..]
        .find("\n_main:")
        .map_or(asm.len(), |o| start + o);
    let body = &asm[start..end];

    // 1. Unswitched into 2 countdown loops (djnz / dec b) on `front`.
    let countdown_count = body.matches("djnz ").count() + body.matches("dec b").count();
    assert!(
        countdown_count >= 2,
        "issue #697: blit_row must unswitch on `front` into 2 countdown loops:\n{body}"
    );
    // 2. SRC is walked via an OSR pointer (`+ 1`, `+ 2`, `+ 3`), not re-indexed from base inside the loop.
    assert!(
        body.contains("(ix + 1)") && body.contains("(ix + 2)") && body.contains("(ix + 3)"),
        "issue #697: SRC[p + 0..3] must use stepped OSR pointer instead of re-indexing:\n{body}"
    );
    // 3. Direct-store (front == false) loop has zero `__aun_ram` spills inside its body.
    let first_djnz = body.find("djnz ").expect("first djnz");
    let first_target = body[first_djnz + 5..].lines().next().unwrap().trim();
    let first_loop_start = body
        .find(&format!("\n{first_target}:"))
        .expect("first loop label");
    let first_loop = &body[first_loop_start..first_djnz];
    assert!(
        !first_loop.contains("__aun_ram"),
        "issue #697: direct-store unswitched loop must have zero __aun_ram spills:\n{body}"
    );
    // 4. Issue #713 (speed): masked (front == true) loop must also have zero `__aun_ram` spills.
    let second_djnz_rel = body[first_djnz + 5..].find("djnz ").expect("second djnz");
    let second_djnz = first_djnz + 5 + second_djnz_rel;
    let second_target = body[second_djnz + 5..].lines().next().unwrap().trim();
    let second_loop_start = body
        .find(&format!("\n{second_target}:"))
        .expect("second loop label");
    let second_loop = &body[second_loop_start..second_djnz];
    assert!(
        !second_loop.contains("__aun_ram"),
        "issue #713: masked front loop under speed must have zero __aun_ram spills:\n{body}"
    );
    // 5. Issue #713 (size): under OptGoal::Size, plane bytes and mask must not spill to __aun_ram.
    let mut size_prog = prog.clone();
    size_prog.opt_goal = aun_ir::OptGoal::Size;
    let size_out = aun_z80::compile_z80_with_options(
        &size_prog,
        &[],
        CompileOptions {
            ram_base: 0x6000,
            ..CompileOptions::release()
        },
    )
    .unwrap();
    let s_asm = &size_out.asm_listing;
    let s_start = s_asm.find("blit_row:").expect("size blit_row");
    let s_end = s_asm[s_start..]
        .find("\n_main:")
        .map_or(s_asm.len(), |o| s_start + o);
    let s_body = &s_asm[s_start..s_end];
    let s_djnz = s_body.find("djnz ").expect("size djnz");
    let s_target = s_body[s_djnz + 5..].lines().next().unwrap().trim();
    let s_loop_start = s_body
        .find(&format!("\n{s_target}:"))
        .expect("size loop label");
    let s_loop = &s_body[s_loop_start..s_djnz];
    // Allow at most 1 `__aun_ram` ref (for `front` param) or 0 if kept in reg, never 4+ plane/mask spills.
    assert!(
        s_loop.matches("__aun_ram").count() <= 1,
        "issue #713: size-mode blit_row loop must keep vb/vr/vg/k in regs (D/E/H/L):\n{s_body}"
    );
}

#[test]
fn issue701_fuses_same_target_zero_tests_and_const_sub16() {
    let src = r#"
pub struct Ball {
    active: bool,
    pad: [u8; 11],
    in_shooter: bool,
    pad2: [u8; 19],
    magnet_held: u8,
}
static mut BALLS: [Ball; 3] @ 0xEC00;
static mut RNG: u16 = 0x1234u16;
static mut OUT: i16 = 0i16;

#[inline(never)]
pub fn count_free() -> u8 {
    let mut n: u8 = 0u8;
    for i in 0u8..3u8 {
        let b: &Ball = &BALLS[i];
        if b.active && !b.in_shooter && b.magnet_held == 0u8 {
            n = n +% 1u8;
        }
    }
    n
}

#[inline(never)]
pub fn jitter() {
    OUT = ((RNG & 0x00FFu16) as i16) -% 128i16;
}

#[export("_main")]
pub fn main() {
    io_out(0x10u8, count_free());
    jitter();
}
"#;
    let prog = aun_front::compile_str(0, src).unwrap();
    let out = aun_z80::compile_z80_with_options(
        &prog,
        &[],
        CompileOptions {
            ram_base: 0xC000,
            ..CompileOptions::release()
        },
    )
    .unwrap();
    let asm = &out.asm_listing;
    assert!(
        asm.contains("or (ix + 32)"),
        "issue #701: expected `or (ix + 32)` fusion in count_free:\n{asm}"
    );
    assert!(
        asm.contains("ld de, 0xFF80") && asm.contains("add hl, de") && !asm.contains("sbc hl, de"),
        "issue #701: expected `ld de, 0xFF80; add hl, de` in jitter:\n{asm}"
    );

    // Execute both functions in the Z80 VM to verify runtime semantics.
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    // Ball 0: active=1, in_shooter=0, magnet_held=0 -> free (counted)
    cpu.write8(0xEC00, 1);
    cpu.write8(0xEC00 + 12, 0);
    cpu.write8(0xEC00 + 32, 0);
    // Ball 1: active=1, in_shooter=1, magnet_held=0 -> not free
    cpu.write8(0xEC00 + 33, 1);
    cpu.write8(0xEC00 + 33 + 12, 1);
    cpu.write8(0xEC00 + 33 + 32, 0);
    // Ball 2: active=1, in_shooter=0, magnet_held=2 -> not free
    cpu.write8(0xEC00 + 66, 1);
    cpu.write8(0xEC00 + 66 + 12, 0);
    cpu.write8(0xEC00 + 66 + 32, 2);
    cpu.call(&mut hal, out.symbols["count_free"], 0, 100_000);
    assert_eq!(cpu.a, 1, "count_free should count only ball 0");

    // Ball 2 becomes free too -> count == 2
    cpu.write8(0xEC00 + 66 + 32, 0);
    cpu.call(&mut hal, out.symbols["count_free"], 0, 100_000);
    assert_eq!(cpu.a, 2, "count_free should count balls 0 and 2");

    // Verify jitter: RNG = 0x1234 -> (0x34) - 128 = 52 - 128 = -76 = 0xFFB4
    let rng_addr = out.symbols["RNG"];
    let out_addr = out.symbols["OUT"];
    cpu.write16(rng_addr, 0x1234);
    cpu.call(&mut hal, out.symbols["jitter"], 0, 100_000);
    assert_eq!(
        cpu.read16(out_addr),
        (-76i16) as u16,
        "jitter should compute 52 - 128 = -76"
    );
}

#[test]
fn issue699_non_naked_in_stack_params_work_from_aun_and_asm() {
    let src = r#"
pub struct HitFlash {
    timer: u8,
    x_px: u8,
    y_px: u16,
    color: u8,
}
pub struct State {
    flash_next: u8,
    flashes: [HitFlash; 4],
}
static mut G_STATE: State @ 0xD000;
static mut MIX_RES: [u16; 2] @ 0xD100;

#[inline(never)]
#[export("_physics_add_flash")]
pub fn _physics_add_flash(x_px: u8 in stack, y_px: u16 in stack, color: u8 in stack) {
    let idx: u8 = G_STATE.flash_next;
    G_STATE.flash_next = (idx +% 1u8) & 3u8;
    let f: &mut HitFlash = &mut G_STATE.flashes[idx];
    f.timer = 2u8;
    f.x_px = x_px;
    f.y_px = y_px;
    f.color = color;
}

#[inline(never)]
#[export("_mix_add")]
pub fn _mix_add(a: u8 in A, b: u16 in stack, c: u8 in stack, d: u8 in stack) -> u16 in HL {
    (a as u16) +% b +% (c as u16) +% (d as u16)
}

#[export("_main")]
pub fn main() {
    // 1. Call all-stack fn from Aun
    _physics_add_flash(0x12u8, 0x3456u16, 0x78u8);
    // 2. Call all-stack fn from asm (push color, y_px, x_px right-to-left)
    asm!("
        ld a, 0xCD
        push af
        inc sp
        ld hl, 0x9ABC
        push hl
        ld a, 0xEF
        push af
        inc sp
        call _physics_add_flash
    ", clobbers(A, F, B, C, D, E, H, L));
    // 3. Call mixed reg+stack fn from Aun
    MIX_RES[0] = _mix_add(10u8, 0x1000u16, 20u8, 30u8);
    // 4. Call mixed reg+stack fn from asm (a=5 in A, b=0x2000, c=7, d=9 on stack)
    asm!("
        ld a, 9
        push af
        inc sp
        ld a, 7
        push af
        inc sp
        ld hl, 0x2000
        push hl
        ld a, 5
        call _mix_add
        ld (0xD102), hl
    ", clobbers(A, F, B, C, D, E, H, L));
}
"#;
    let prog = aun_front::compile_str(0, src).expect("issue #699 front-end should accept in stack");
    let out = aun_z80::compile_z80_with_options(
        &prog,
        &[],
        CompileOptions {
            ram_base: 0xC000,
            ..CompileOptions::release()
        },
    )
    .expect("issue #699 z80 codegen should succeed");

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.ix = 0x55AA;
    cpu.iy = 0xAA55;
    cpu.call(&mut hal, out.symbols["_main"], 0, 200_000);
    assert_eq!(cpu.sp, 0xF000, "SP must be balanced after callee-pop calls");
    assert_eq!(cpu.ix, 0x55AA, "IX must be preserved");
    assert_eq!(cpu.iy, 0xAA55, "IY must be preserved");

    // G_STATE.flash_next == 2
    assert_eq!(cpu.read8(0xD000), 2);
    // flashes[0] @ 0xD001: timer=2, x_px=0x12, y_px=0x3456, color=0x78
    assert_eq!(cpu.read8(0xD001), 2);
    assert_eq!(cpu.read8(0xD002), 0x12);
    assert_eq!(cpu.read16(0xD003), 0x3456);
    assert_eq!(cpu.read8(0xD005), 0x78);
    // flashes[1] @ 0xD006: timer=2, x_px=0xEF, y_px=0x9ABC, color=0xCD
    assert_eq!(cpu.read8(0xD006), 2);
    assert_eq!(cpu.read8(0xD007), 0xEF);
    assert_eq!(cpu.read16(0xD008), 0x9ABC);
    assert_eq!(cpu.read8(0xD00A), 0xCD);
    assert!(
        out.stack_analysis
            .function_bounds
            .contains_key("_physics_add_flash"),
        "expected static stack bound for _physics_add_flash, unknowns={:?}",
        out.stack_analysis.unknowns
    );
    assert!(
        out.stack_analysis.function_bounds.contains_key("_mix_add"),
        "expected static stack bound for _mix_add, unknowns={:?}",
        out.stack_analysis.unknowns
    );
    // MIX_RES[0] = 10 + 0x1000 + 20 + 30 = 0x103C
    assert_eq!(cpu.read16(0xD100), 0x103C);
    // MIX_RES[1] = 5 + 0x2000 + 7 + 9 = 0x2015
    assert_eq!(cpu.read16(0xD102), 0x2015);
}

#[test]
fn issue698_three_cursor_strided_loop_keeps_cursors_in_ix_hl_de_without_ram_spill() {
    let src = r#"
pub struct Ball {
    active: bool,
    pad: [u8; 32],
}
pub struct Relics {
    chakra_tmr: [u8; 3],
}
pub struct Cap {
    ball_is_fission: [u8; 3],
}
static mut BALLS: [Ball; 3] @ 0xEC00;
static mut RELICS: Relics @ 0xECF1;
static mut CAP: Cap @ 0xF04D;

#[inline(never)]
pub fn tick() {
    for i in 0u8..3u8 {
        if BALLS[i].active {
            RELICS.chakra_tmr[i] = RELICS.chakra_tmr[i] -| 1u8;
        } else {
            RELICS.chakra_tmr[i] = 0u8;
            CAP.ball_is_fission[i] = 0u8;
        }
    }
}

#[export("_main")]
pub fn main() {
    tick();
}
"#;
    let prog = aun_front::compile_str(0, src).unwrap();
    let opts_no = CompileOptions {
        ram_base: 0xC000,
        ..release_no_shadow()
    };
    let out_no = aun_z80::compile_z80_with_options(&prog, &[], opts_no).unwrap();
    let body_no = slice_fn(&out_no.asm_listing, "tick:", "\n_main:");
    assert!(
        !body_no.contains("__aun_ram")
            && !body_no.contains("push iy")
            && !body_no.contains("pop iy"),
        "issue #698 (--no-shadow-regs):\n{body_no}"
    );
    assert!(
        body_no.contains("add ix, bc") && body_no.contains("inc hl") && body_no.contains("inc de"),
        "issue #698 (--no-shadow-regs):\n{body_no}"
    );
    let opts = CompileOptions {
        ram_base: 0xC000,
        ..CompileOptions::release()
    };
    let out = aun_z80::compile_z80_with_options(&prog, &[], opts).unwrap();
    let body = slice_fn(&out.asm_listing, "tick:", "\n_main:");
    assert!(
        !body.contains("__aun_ram") && !body.contains("push iy") && !body.contains("pop iy"),
        "issue #698 (default-ON):\n{body}"
    );
    assert!(
        out.resident_bin.len() <= out_no.resident_bin.len(),
        "issue #698 bloat:\n{body}"
    );

    // Execute in Z80 VM to verify runtime behavior.
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    // Ball 0 active, chakra_tmr[0] = 5, fission[0] = 1 -> chakra_tmr[0] = 4, fission[0] = 1
    cpu.write8(0xEC00, 1);
    cpu.write8(0xECF1, 5);
    cpu.write8(0xF04D, 1);
    // Ball 1 inactive, chakra_tmr[1] = 3, fission[1] = 1 -> both cleared to 0
    cpu.write8(0xEC00 + 33, 0);
    cpu.write8(0xECF2, 3);
    cpu.write8(0xF04E, 1);
    // Ball 2 active, chakra_tmr[2] = 0, fission[2] = 1 -> saturates at 0, fission[2] = 1
    cpu.write8(0xEC00 + 66, 1);
    cpu.write8(0xECF3, 0);
    cpu.write8(0xF04F, 1);
    cpu.ix = 0x1122;
    cpu.iy = 0x3344;
    cpu.call(&mut hal, out.symbols["tick"], 0, 100_000);
    assert_eq!(cpu.ix, 0x1122, "IX must be preserved");
    assert_eq!(cpu.iy, 0x3344, "IY must be preserved");
    assert_eq!(cpu.read8(0xECF1), 4);
    assert_eq!(cpu.read8(0xF04D), 1);
    assert_eq!(cpu.read8(0xECF2), 0);
    assert_eq!(cpu.read8(0xF04E), 0);
    assert_eq!(cpu.read8(0xECF3), 0);
    assert_eq!(cpu.read8(0xF04F), 1);
}

#[test]
fn issue703_exhaustive_enum_match_in_private_struct_array_drops_panic() {
    // Tests both `#[bits]` enum field with multiple unrelated booleans AND non-inlined
    // `&mut Ch` helper + zero MemSet reset, matching mdxnt's `step_ssg_env`.
    let src = r#"
enum Phase: u8 { Off = 0u8, Atk = 1u8, Dec = 2u8, Sus = 3u8, Rel = 4u8 }
#[bits]
struct Flags {
    active: bool,
    key_on: bool,
    tie: bool,
    dirty: bool,
    phase: Phase,
}
struct Ch {
    flags: Flags,
    lvl: u8,
    a: u16,
    b: u16,
    c: u16,
    d: u16,
}
static mut CH: [Ch; 2];

#[inline(never)]
fn step(c: &mut Ch) {
    let ph: Phase = c.flags.phase;
    if ph == Phase::Off { return; }
    match ph {
        Phase::Off => { return; }
        Phase::Atk => { c.lvl = c.lvl +% 3u8; c.flags.phase = Phase::Dec; }
        Phase::Dec => { c.lvl = c.lvl -% 1u8; c.flags.phase = Phase::Sus; }
        Phase::Sus => { c.lvl = c.lvl -% 2u8; c.flags.phase = Phase::Rel; }
        Phase::Rel => { c.lvl = 0u8; c.flags.phase = Phase::Off; }
    }
}

pub fn trigger(idx: u8) {
    if idx < 2u8 {
        CH[idx].flags.active = true;
        CH[idx].flags.key_on = true;
        CH[idx].flags.tie = false;
        CH[idx].flags.dirty = true;
        CH[idx].flags.phase = Phase::Atk;
    }
}

pub fn main() {
    trigger(0u8);
    for i in 0u8..2u8 {
        step(&mut CH[i]);
    }
}
"#;
    let mut prog = aun_front::compile_str(0, src).unwrap();
    prog.opt_goal = aun_ir::OptGoal::Size;
    let out = aun_z80::compile_z80_with_options(
        &prog,
        &[],
        CompileOptions {
            ram_base: 0xC000,
            ..CompileOptions::release()
        },
    )
    .unwrap();
    assert!(
        !out.asm_listing.contains("__aun_panic"),
        "issue #703: exhaustive enum match on proven private struct-array bits field must not emit __aun_panic:\n{}",
        out.asm_listing
    );
    assert!(
        out.max_stack_bytes.is_some(),
        "issue #703: static stack analysis must succeed without __aun_panic: {:?}",
        out.stack_analysis.unknowns
    );
}

#[test]
fn issue704_slice_reads_at_const_offsets_fold_into_ix_disp_and_drop_ram_iv() {
    let src = r#"
const DATA: [u8; 64] = [
    0u8, 1u8, 2u8, 3u8, 4u8, 5u8, 6u8, 7u8,
    8u8, 9u8, 10u8, 11u8, 12u8, 13u8, 14u8, 15u8,
    16u8, 17u8, 18u8, 19u8, 20u8, 21u8, 22u8, 23u8,
    24u8, 25u8, 26u8, 27u8, 28u8, 29u8, 30u8, 31u8,
    32u8, 33u8, 34u8, 35u8, 36u8, 37u8, 38u8, 39u8,
    40u8, 41u8, 42u8, 43u8, 44u8, 45u8, 46u8, 47u8,
    48u8, 49u8, 50u8, 51u8, 52u8, 53u8, 54u8, 55u8,
    56u8, 57u8, 58u8, 59u8, 60u8, 61u8, 62u8, 63u8,
];
static mut TL: [u8; 4] @ 0xD000;
fn out(reg: u8, val: u8) { io_out(0xF0u8, reg); io_out(0xF1u8, val); }
#[inline(never)]
fn load(data: &const [u8], ch: u8, base: u16) {
    let mut p: u16 = base;
    for op in 0u8..4u8 {
        let off: u8 = (op << 2u8) +% ch;
        out(0x30u8 +% off, data[p]);
        TL[op] = data[p +% 4u16];
        out(0x50u8 +% off, data[p +% 8u16]);
        out(0x60u8 +% off, data[p +% 12u16]);
        out(0x70u8 +% off, data[p +% 16u16]);
        p = p +% 1u16;
    }
}
pub fn main() {
    load(&DATA, 1u8, 2u16);
    load(&DATA, 2u8, 7u16);
}
"#;
    let mut prog = aun_front::compile_str(0, src).unwrap();
    prog.opt_goal = aun_ir::OptGoal::Size;
    let out = aun_z80::compile_z80_with_options(
        &prog,
        &[],
        CompileOptions {
            ram_base: 0xC000,
            ..CompileOptions::release()
        },
    )
    .unwrap();
    let asm = &out.asm_listing;
    let start = asm.find("\nload:").expect("load");
    let end = asm[start + 1..]
        .find("\nmain:")
        .map_or(asm.len(), |o| start + 1 + o);
    let body = &asm[start..end];
    for disp in [0, 4, 8, 12, 16] {
        assert!(
            body.contains(&format!("(ix + {disp})")),
            "issue #704: expected (ix + {disp}) in load:\n{body}"
        );
    }
    assert!(
        !body.contains("ld de, 0x0008")
            && !body.contains("ld de, 0x000C")
            && !body.contains("ld de, 0x0010"),
        "issue #704: should not recompute p + 8/12/16 via 16-bit add:\n{body}"
    );
}

#[test]
fn issue705_frameless_reentrant_isr_helpers_fold_while_stateful_stay_cloned() {
    let src = r#"
static mut VOL: [u8; 3] = [10u8, 20u8, 30u8];
static mut OUT: [u8; 2];

#[reentrant]
#[inline(never)]
fn write_vol(ch: u8, v: u8) {
    io_out(0xF0u8, 8u8 +% ch);
    io_out(0xF3u8, v);
}

#[reentrant]
#[inline(never)]
fn write_vol_twice(ch: u8, v: u8) {
    write_vol(ch, v);
    write_vol(ch, v +% 1u8);
}

#[reentrant]
#[inline(never)]
fn stateful_mix(idx: u8, seed: u8) -> u8 {
    let mut buf: [u8; 4] = [seed, seed +% 1u8, seed +% 2u8, seed +% 3u8];
    let i: u8 = idx & 3u8;
    buf[i] = buf[i] +% 5u8;
    buf[0] +% buf[1] +% buf[2] +% buf[3]
}

#[isr_entry]
#[export("_isr_tick")]
pub fn isr_tick(k: u8) {
    for i in 0u8..3u8 {
        write_vol_twice(i, VOL[i]);
    }
    OUT[1] = stateful_mix(k, 10u8);
}

pub fn main_step(k: u8) -> u8 {
    write_vol_twice(1u8, 0u8);
    let r: u8 = stateful_mix(k, 20u8);
    OUT[0] = r;
    r
}
"#;
    let prog = aun_front::compile_str(0, src).unwrap();
    let out = aun_z80::compile_z80_with_options(
        &prog,
        &[],
        CompileOptions {
            code_origin: 0x0100,
            ram_base: 0xC000,
            ..CompileOptions::release()
        },
    )
    .unwrap();

    // Frameless helpers (and callers of frameless helpers) must fold to a single copy:
    assert!(out.symbols.contains_key("write_vol"));
    assert!(
        !out.symbols.contains_key("write_vol__isr_p0"),
        "issue #705: frameless write_vol should not emit write_vol__isr_p0:\n{}",
        out.asm_listing
    );
    assert!(out.symbols.contains_key("write_vol_twice"));
    assert!(
        !out.symbols.contains_key("write_vol_twice__isr_p0"),
        "issue #705: frameless write_vol_twice should fold once write_vol folds:\n{}",
        out.asm_listing
    );

    // Stateful helper with a real Uchiguri frame must keep its isolated ISR clone:
    assert!(out.symbols.contains_key("stateful_mix"));
    assert!(
        out.symbols.contains_key("stateful_mix__isr_p0"),
        "issue #705: stateful_mix uses a static frame and must keep its __isr_p0 clone:\n{}",
        out.asm_listing
    );

    // Also verify sdasz80 relocatable output folds frameless clones:
    let (s_asm, _, _) = aun_z80::compile_z80_sdasz80(
        "issue705",
        &prog,
        CompileOptions {
            ram_base: 0xC000,
            ..CompileOptions::release()
        },
    )
    .unwrap();
    assert!(
        !s_asm.contains("write_vol__isr_p0") && !s_asm.contains("write_vol_twice__isr_p0"),
        "issue #705: sdasz80 output must also fold frameless ISR clones:\n{s_asm}"
    );
    assert!(
        s_asm.contains("stateful_mix__isr_p0"),
        "issue #705: sdasz80 output must keep stateful_mix__isr_p0:\n{s_asm}"
    );

    // Execute both main_step(1) and isr_tick(2) on the Z80 emulator:
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);

    cpu.sp = 0xF000;
    cpu.write8(0xFFFF, 0x76);
    cpu.push16(0xFFFF);
    cpu.a = 1;
    cpu.pc = out.symbols["main_step"];
    cpu.halted = false;
    while !cpu.halted {
        assert!(cpu.steps < 50_000, "Z80 step timeout");
        cpu.step(&mut hal);
    }
    // 20 + 21 + 22 + 23 + 5 = 91
    assert_eq!(cpu.a, 91);

    cpu.sp = 0xF000;
    cpu.push16(0xFFFF);
    cpu.a = 2;
    cpu.pc = out.symbols["_isr_tick"];
    cpu.halted = false;
    while !cpu.halted {
        assert!(cpu.steps < 50_000, "Z80 step timeout");
        cpu.step(&mut hal);
    }
    let out_addr = out.globals.iter().find(|g| g.name == "OUT").unwrap().addr;
    // 10 + 11 + 12 + 13 + 5 = 51
    assert_eq!(cpu.read8(out_addr), 91);
    assert_eq!(cpu.read8(out_addr + 1), 51);
}

#[test]
fn issue706_indirect_call_does_not_make_addr_taken_isr_entry_main_reachable() {
    // Exact #706 scenario plus a same-signature VoidFn callback in main:
    // storing `isr_tick` into `ISR_PTR` and making indirect calls in `main`
    // must NOT mark `isr_tick` (or its private `helper`) as main-reachable.
    let src = r#"
pub type IsrFn = extern "asm" fn() clobbers(A, B, C, D, E, H, L, F);
pub type CbFn = extern "asm" fn(v: u8 in A) clobbers(A, B, C, D, E, H, L, F);
static mut ISR_PTR: IsrFn;
static mut ACC: u8 = 0u8;

fn helper(v: u8) { ACC = ACC +% v; }

#[isr_entry]
#[export("_isr_tick")]
pub fn isr_tick() { helper(1u8); }

#[export("_on_key")]
pub fn on_key(v: u8 in A) { ACC = v; }

#[export("_on_noop")]
pub fn on_noop() { ACC = ACC +% 4u8; }

fn main() {
    ISR_PTR = isr_tick;
    let cb: CbFn = on_key;
    let vcb: IsrFn = on_noop;
    loop {
        ACC = ACC +% 2u8;
        cb(3u8);
        vcb();
    }
}
"#;
    let mut prog = aun_front::compile_str(0, src).unwrap();
    prog.opt_goal = aun_ir::OptGoal::Size;
    aun_z80::compile_z80_sdasz80(
        "issue706",
        &prog,
        CompileOptions {
            ram_base: 0xC000,
            ..CompileOptions::release()
        },
    )
    .expect("issue #706: address-taken #[isr_entry] must not trigger main/ISR re-entrancy hazard");
    aun_z80::compile_z80_with_options(
        &prog,
        &[],
        CompileOptions {
            code_origin: 0x0100,
            ram_base: 0xC000,
            ..CompileOptions::release()
        },
    )
    .expect("issue #706: binary build should also succeed");

    // Negative check: a non-#[reentrant] non-ISR function that IS genuinely reachable
    // from both main and an ISR via matching-signature indirect calls must still be rejected.
    let bad_src = r#"
pub type CbFn = extern "asm" fn(v: u8 in A) clobbers(A, B, C, D, E, H, L, F);
static mut ACC: u8 = 0u8;

pub fn shared_cb(v: u8 in A) { ACC = ACC +% v; }

#[isr_entry]
pub fn isr_tick() {
    let cb: CbFn = shared_cb;
    cb(1u8);
}

fn main() {
    let cb: CbFn = shared_cb;
    loop { cb(2u8); }
}
"#;
    let bad_prog = aun_front::compile_str(0, bad_src).unwrap();
    let err = aun_z80::compile_z80_with_options(
        &bad_prog,
        &[],
        CompileOptions {
            code_origin: 0x0100,
            ram_base: 0xC000,
            ..CompileOptions::release()
        },
    )
    .expect_err("genuine shared indirect callback must still fail ISR isolation");
    assert!(
        err.contains("re-entrancy hazard"),
        "expected re-entrancy hazard error, got: {err}"
    );
}

#[test]
fn issue708_value_set_folding_ignores_stores_from_unreachable_functions() {
    let src = r#"
enum Cmd: u8 { None = 0u8, Play = 1u8, Stop = 2u8 }
static mut BGM_CMD: Cmd = Cmd::None;
static mut SE_CMD: Cmd = Cmd::None;
static mut ACC: u8 = 0u8;

fn play_bgm() { BGM_CMD = Cmd::Play; }
fn play_se() { SE_CMD = Cmd::Play; }

fn tick() {
    match BGM_CMD {
        Cmd::None => {}
        Cmd::Play => { BGM_CMD = Cmd::None; io_out(0x44u8, 0x26u8); io_out(0x45u8, ACC); ACC = ACC +% 7u8; }
        Cmd::Stop => { BGM_CMD = Cmd::None; io_out(0x44u8, 0x28u8); io_out(0x45u8, 0u8); }
    }
    match SE_CMD {
        Cmd::None => {}
        Cmd::Play => { SE_CMD = Cmd::None; io_out(0x44u8, 0x08u8); io_out(0x45u8, ACC); }
        Cmd::Stop => { SE_CMD = Cmd::None; io_out(0x44u8, 0x09u8); io_out(0x45u8, 0u8); }
    }
}

#[isr_entry]
#[export("_isr_tick")]
pub fn isr_tick() { tick(); }

fn main() {
    loop { play_se(); }
}
"#;
    let mut prog = aun_front::compile_str(0, src).unwrap();
    prog.opt_goal = aun_ir::OptGoal::Size;
    let (asm, _, _) = aun_z80::compile_z80_sdasz80(
        "issue708",
        &prog,
        CompileOptions {
            ram_base: 0xC000,
            ..CompileOptions::release()
        },
    )
    .unwrap();
    assert!(
        !asm.contains("#0x26") && !asm.contains("#0x28"),
        "issue #708: unreachable play_bgm() must not keep BGM_CMD Play/Stop arms alive:\n{asm}"
    );
    assert!(
        asm.contains("#0x08") && !asm.contains("#0x09"),
        "issue #708: reachable SE_CMD Play arm must remain while Stop arm folds:\n{asm}"
    );
}

#[test]
fn issue710_three_cursor_loop_keeps_ix_hl_de_with_preceding_statements() {
    let src = r#"
pub struct Ball {
    active: bool,
    pad: [u8; 32],
}
pub struct Relics {
    fission_cd: u8,
    noa_cd: u16,
    parry: [u8; 2],
    chakra_tmr: [u8; 3],
}
pub struct Cap {
    ball_is_fission: [u8; 3],
}
static mut BALLS: [Ball; 3] @ 0xEC00;
static mut RELICS: Relics @ 0xECEA;
static mut CAP: Cap @ 0xF04D;

#[inline(never)]
pub fn tick() {
    RELICS.fission_cd = RELICS.fission_cd -| 1u8;
    RELICS.noa_cd = RELICS.noa_cd -| 1u16;
    RELICS.parry[0u8] = RELICS.parry[0u8] -| 1u8;
    RELICS.parry[1u8] = RELICS.parry[1u8] -| 1u8;
    for i in 0u8..3u8 {
        if BALLS[i].active {
            RELICS.chakra_tmr[i] = RELICS.chakra_tmr[i] -| 1u8;
        } else {
            RELICS.chakra_tmr[i] = 0u8;
            CAP.ball_is_fission[i] = 0u8;
        }
    }
}

#[export("_main")]
pub fn main() {
    tick();
}
"#;
    let mut prog = aun_front::compile_str(0, src).unwrap();
    prog.opt_goal = aun_ir::OptGoal::Size;
    let opts_no = CompileOptions {
        ram_base: 0xC000,
        ..release_no_shadow()
    };
    let (asm_no, _, _) = aun_z80::compile_z80_sdasz80("issue710", &prog, opts_no).unwrap();
    let body_no = slice_fn(&asm_no, "tick:", "\n_main:");
    assert!(
        !body_no.contains("__aun_ram") && !body_no.contains("iy"),
        "issue #710 (--no-shadow-regs):\n{body_no}"
    );
    let opts = CompileOptions {
        ram_base: 0xC000,
        ..CompileOptions::release()
    };
    let (asm, _, _) = aun_z80::compile_z80_sdasz80("issue710", &prog, opts).unwrap();
    let body = slice_fn(&asm, "tick:", "\n_main:");
    assert!(
        !body.contains("__aun_ram"),
        "issue #710 (default-ON):\n{body}"
    );
}

#[test]
fn issue711_clamp_store_reuses_de_and_sub_const16_uses_add_hl_neg_k() {
    let src = r#"
pub struct Ball { active: bool, pad0: [u8; 2], y: i16, vx: i16, vy: i16, pad1: [u8; 3], in_shooter: bool, pad2: [u8; 19], magnet_held: u8 }
static mut BALLS: [Ball; 3] @ 0xEC00;
static mut SEED: u16 = 1u16;

#[inline(never)]
fn rand16() -> u16 { SEED = SEED *% 75u16 +% 74u16; SEED }

#[inline(never)]
pub fn lift() {
    for i in 0u8..3u8 {
        let b: &mut Ball = &mut BALLS[i];
        if b.active && !b.in_shooter && b.magnet_held == 0u8 && b.y >= 6981i16 {
            if b.vy >= -796i16 {
                b.vy = -796i16;
            }
            b.vx = b.vx +% (((rand16() & 0x00FFu16) as i16) -% 128i16);
        }
    }
}

#[export("_main")]
pub fn main() { lift(); }
"#;
    let mut prog = aun_front::compile_str(0, src).unwrap();
    prog.opt_goal = aun_ir::OptGoal::Size;
    let (asm, _, _) = aun_z80::compile_z80_sdasz80(
        "issue711",
        &prog,
        CompileOptions {
            ram_base: 0xC000,
            ..CompileOptions::release()
        },
    )
    .unwrap();
    let start = asm.find("lift:").expect("lift");
    let end = asm[start + 1..]
        .find("\n_main:")
        .map_or(asm.len(), |o| start + 1 + o);
    let body = &asm[start..end];
    assert!(
        (body.contains("ld 7(ix), e") && body.contains("ld 8(ix), d"))
            || (body.contains("ld 7(ix), #0xE4") && body.contains("ld 8(ix), #0xFC")),
        "issue #711: clamp store should reuse DE or emit immediate byte stores:\n{body}"
    );
    let bb13 = &body[body.find("call rand16").expect("call rand16")..];
    assert!(
        !bb13.contains("sbc hl, de") && bb13.contains("ld de, #0xFF80"),
        "issue #711: x - 128 should lower to ld de, #0xFF80; add hl, de instead of sbc hl, de:\n{bb13}"
    );
}

#[test]
fn issue714_hal_pc88_leftovers_fade_in_read_pad_load() {
    let src = r#"
#[export("_g_vrtc_ticks")]
volatile static mut G_TICKS: u16 = 0u16;
static mut PAL_RB: [u8; 8] = [0u8; 8];
static mut PAL_G: [u8; 8] = [0u8; 8];

#[inline(never)]
pub fn wait_vsync_now() {
    let prev: u8 = G_TICKS as u8;
    while (G_TICKS as u8) == prev {}
}

#[inline(never)]
fn scale(c: u8, step: u8) -> u8 {
    ((c *% step) +% 4u8) >> 3u8
}

#[inline(never)]
pub fn fade_in(pal_rb: &[u8; 8], pal_g: &[u8; 8]) {
    for step in 1u8..9u8 {
        wait_vsync_now();
        for i in 0u8..8u8 {
            let port: u8 = 0x54u8 +% i;
            let rb: u8 = pal_rb[i];
            let b_c: u8 = scale(rb & 0x07u8, step);
            let r_c: u8 = scale((rb >> 3u8) & 0x07u8, step);
            io_out(port, (r_c << 3u8) | b_c);
            io_out(port, scale(pal_g[i] & 0x07u8, step) | 0x40u8);
        }
    }
}

#[inline(never)]
fn opn_read(reg: u8) -> u16 {
    for _i in 0u8..16u8 {
        if (io_in(0x44u8) & 0x80u8) == 0u8 {
            io_out(0x44u8, reg);
            return io_in(0x45u8) as u16;
        }
    }
    0x0100u16
}

#[inline(never)]
pub fn read_pad() -> u8 in A {
    let r0: u16 = opn_read(0x0Eu8);
    if r0 < 256u16 {
        let r1: u16 = opn_read(0x0Fu8);
        if r1 < 256u16 {
            return ((!(r0 as u8)) & 0x0Fu8) | (((!(r1 as u8)) & 0x03u8) << 4u8);
        }
    }
    0u8
}

pub struct Op { trk: u8, sec: u8, nsec: u8, dst: u16 }
static mut OP: Op = Op { trk: 1u8, sec: 2u8, nsec: 2u8, dst: 0x8000u16 };

#[inline(never)]
fn stream_init(n: u8 in A, ts: u16 in DE) {
    io_out(0x10u8, n);
    io_out(0x11u8, ts as u8);
}
#[inline(never)]
fn stream_get() -> u8 in A { io_in(0x12u8) }

#[inline(never)]
pub fn load(op: &Op) {
    stream_init(op.nsec, ((op.trk as u16) << 8u16) | (op.sec as u16));
    let mut dst: u16 = op.dst;
    for _s in 0u8..op.nsec {
        let mut c: u8 = 0u8;
        loop {
            unsafe { mem_write_u8(dst, stream_get()); }
            dst = dst +% 1u16;
            c = c +% 1u8;
            if c == 0u8 { break; }
        }
    }
}

#[export("_main")]
pub fn main() {
    fade_in(&PAL_RB, &PAL_G);
    io_out(0x20u8, read_pad());
    load(&OP);
}
"#;
    let mut prog = aun_front::compile_str(0, src).unwrap();
    prog.opt_goal = aun_ir::OptGoal::Size;
    let (asm, _, _) = aun_z80::compile_z80_sdasz80(
        "issue714",
        &prog,
        CompileOptions {
            ram_base: 0xC000,
            ..CompileOptions::release()
        },
    )
    .unwrap();
    let fn_body = |name: &str| -> String {
        let marker = format!("\n{name}:\n");
        let start = asm
            .find(&marker)
            .unwrap_or_else(|| panic!("missing {name}"));
        let rest = &asm[start + marker.len()..];
        let mut end = rest.len();
        for (i, line) in rest.lines().enumerate() {
            if i > 0
                && !line.starts_with(' ')
                && !line.starts_with('\t')
                && line.ends_with(':')
                && !line.starts_with(&format!("{name}_"))
            {
                end = rest.find(&format!("\n{line}")).unwrap_or(rest.len());
                break;
            }
        }
        rest[..end].to_string()
    };

    let fade = fn_body("fade_in");
    let pad = fn_body("read_pad");
    let ld = fn_body("load");

    // A3: arg setup loads E before computing A (no `ld d, a; ld a, (...); ld e, a; ld a, d`).
    assert!(
        !fade.contains("ld a, d"),
        "issue #714 A3: fade_in should not round-trip byte arg through D:\n{fade}"
    );
    // A4: C survives `call scale`, so no `ld a, c; push af ... pop af; ld c, a`.
    assert!(
        !fade.contains("ld a, c\n        push af"),
        "issue #714 A4: fade_in should not push/pop C around `call scale`:\n{fade}"
    );
    // C1/C2/C3: `(trk << 8) | sec` loads directly into DE via sequential HL walk (no IX, no `ex de, hl`).
    assert!(
        (ld.contains("ld e, 1(ix)") || (ld.contains("ld d, (hl)") && ld.contains("ld e, (hl)")))
            && !ld.contains("ex de, hl"),
        "issue #714 C2: load should build DE directly without ex de, hl:\n{ld}"
    );
    // C4: `dst` stays in HL (`ld (hl), a; inc hl`), dropping `push iy`/`pop iy`.
    assert!(
        ld.contains("ld (hl), a") && !ld.contains("iy"),
        "issue #714 C4: load should keep dst in HL across stream_get without IY:\n{ld}"
    );
    // C5: inner u8 wrap-around test uses `inc c; jr nz` directly without `ld a, c; or a`.
    let ld_inner = &ld[ld.find("load_bb5:").expect("load_bb5")..];
    assert!(
        ld_inner.contains("inc c\n        jr nz, load_bb5") && !ld_inner.contains("ld a, c"),
        "issue #714 C5: load should branch directly on `inc c` Z flag:\n{ld}"
    );
    // B2: `read_pad` tests `ld a, h` directly without `ld b, h; ld c, l; ld a, b`.
    assert!(
        !pad.contains("ld b, h"),
        "issue #714 B2: read_pad should not copy H through B before testing:\n{pad}"
    );

    // #732: verify the exact same optimizations hold under `--format bin` (`compile_z80_with_options`)
    // where per-function parallel peephole splits functions into separate chunks.
    let bin_out = aun_z80::compile_z80_with_options(
        &prog,
        &[],
        CompileOptions {
            ram_base: 0xC000,
            ..CompileOptions::release()
        },
    )
    .unwrap();
    let bin_asm = &bin_out.asm_listing;
    let bin_fade = bin_asm
        .split("\nfade_in:\n")
        .nth(1)
        .unwrap()
        .split("\n\n")
        .next()
        .unwrap();
    assert!(
        !bin_fade.contains("ld a, c\n    ld (__aun_ram"),
        "issue #732 A4 (bin): fade_in must not spill port C across `call scale`:\n{bin_fade}"
    );
    let bin_load = bin_asm
        .split("\nload:\n")
        .nth(1)
        .unwrap()
        .split("\n\n")
        .next()
        .unwrap();
    assert!(
        bin_load.contains("ld (hl), a") && !bin_load.contains("iy"),
        "issue #732 C4 (bin): load must keep dst in HL across stream_get without IY:\n{bin_load}"
    );
    let bin_ld_inner = &bin_load[bin_load.find("load_bb5:").expect("load_bb5")..];
    assert!(
        bin_ld_inner.contains("inc c\n    jr nz, load_bb5") && !bin_ld_inner.contains("ld a, c"),
        "issue #732 C5 (bin): load must branch directly on `inc c` Z flag:\n{bin_load}"
    );
}

#[test]
fn issue721_u16_sat_dec_skips_store_on_zero_path_and_folds_ret_z() {
    let src = r#"
static mut T: u16 = 0u16;
static mut OUT: u16 = 0u16;

#[inline(never)]
fn tick() -> u16 {
    T = T -| 1u16;
    T
}

pub fn main() {
    OUT = tick();
}
"#;
    let mut prog = aun_front::compile_str(0, src).unwrap();
    prog.opt_goal = aun_ir::OptGoal::Size;
    let (asm, _, _) = aun_z80::compile_z80_sdasz80(
        "issue721",
        &prog,
        CompileOptions {
            ram_base: 0xC000,
            ..CompileOptions::release()
        },
    )
    .unwrap();
    let start = asm.find("\ntick:\n").expect("tick");
    let end = asm[start + 1..]
        .find("\nmain:")
        .map_or(asm.len(), |o| start + 1 + o);
    let body = &asm[start..end];
    assert!(
        body.contains("ret z") && !body.contains("jr z,"),
        "issue #721: saturated u16 -| 1 should skip store on zero path and fold to `ret z`:\n{body}"
    );
}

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
fn issue734_three_cursor_whole_fn_loop_uses_ix_hl_de_and_known_zero_a() {
    let src = r#"
pub struct Ball { active: bool, x: u16 }
static mut BALLS: [Ball; 3] = [Ball { active: false, x: 0u16 }; 3];
static mut TMR: [u8; 3] = [0u8; 3];
static mut FLAGS: [u8; 3] = [0u8; 3];

#[inline(never)]
pub fn tick() {
    for i in 0u8..3u8 {
        if BALLS[i].active {
            TMR[i] = TMR[i] -| 1u8;
        } else {
            TMR[i] = 0u8;
            FLAGS[i] = 0u8;
        }
    }
}

#[export("_main")]
pub fn main() {
    tick();
}
"#;
    let mut prog = aun_front::compile_str(0, src).unwrap();
    prog.opt_goal = aun_ir::OptGoal::Size;
    let out_no = aun_z80::compile_z80_with_options(&prog, &[], release_no_shadow()).unwrap();
    let tick_no = slice_fn(&out_no.asm_listing, "\ntick:\n", "\n\n");
    assert!(
        !tick_no.contains("iy") && !tick_no.contains("(__aun_ram"),
        "issue #734 (--no-shadow-regs):\n{tick_no}"
    );
    assert!(
        tick_no.contains("ld (hl), a\n    ld (de), a")
            || tick_no.contains("ld (hl), a\n    ld (ix + 0), a"),
        "issue #734 (--no-shadow-regs):\n{tick_no}"
    );
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release()).unwrap();
    let tick_asm = slice_fn(&out.asm_listing, "\ntick:\n", "\n\n");
    assert!(
        !tick_asm.contains("iy") && !tick_asm.contains("(__aun_ram"),
        "issue #734 (default-ON):\n{tick_asm}"
    );
    assert!(
        tick_asm.contains("ld (hl), a\n    ld (de), a")
            || tick_asm.contains("ld (hl), a\n    ld (ix + 0), a")
            || tick_asm.contains("ld (hl), a\n    exx\n    ld (hl), a"),
        "issue #734: else branch must reuse known-zero A for both stores:\n{tick_asm}"
    );
    assert!(
        out.resident_bin.len() <= out_no.resident_bin.len(),
        "issue #734 bloat:\n{tick_asm}"
    );
}
