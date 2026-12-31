//! Port I/O, volatile words, waits and bank switches.

use super::*;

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
fn issue861_folds_dyn_bank_store_and_shares_exit_ei_body() {
    let src = r#"
        target pc88 : z80 {
            space MainRam @ 0x0100..0xBFFF;
            stack MainStack @ 0xBE00..0xBFFF;
            bank_group HighWindow @ 0xC000..0xFFFF {
                bank HighMainRam @ 0xC000..0xFFFF;
                bank VramAlu @ 0xC000..0xFFFF requires di;
                default HighMainRam;
                switch(to) {
                    HighMainRam => { io_out(0x35, 0x00); io_out(0x5F, 0x00); }
                    VramAlu     => { io_out(0x35, 0x80); io_out(0x34, 0xFF); }
                }
            }
        }

        #[space(VramAlu)]
        static mut GVRAM: [u8; 64] @ 0xC000;

        #[inline(never)]
        #[requires(bank(HighMainRam | VramAlu))]
        fn poly_touch(i: u8) -> u8 {
            with bank(VramAlu) {
                GVRAM[i as u16] = i;
            }
            i
        }

        #[inline(never)]
        fn f1(i: u8) {
            with bank(VramAlu) {
                GVRAM[i as u16] = 0x11u8;
            }
        }

        #[inline(never)]
        fn f2(i: u8) {
            with bank(VramAlu) {
                GVRAM[i as u16] = 0x22u8;
            }
        }

        #[inline(never)]
        fn f3_di(i: u8) {
            critical {
                with bank(VramAlu) {
                    GVRAM[i as u16] = 0x33u8;
                }
            }
        }

        #[inline(never)]
        fn f4_di(i: u8) {
            critical {
                with bank(VramAlu) {
                    GVRAM[i as u16] = 0x44u8;
                }
            }
        }

        pub fn main() -> u8 {
            f1(0u8);
            f2(1u8);
            f3_di(2u8);
            f4_di(3u8);
            poly_touch(4u8)
        }
    "#;
    let mut prog = aun_front::compile_str(0, src).expect("front #861");
    prog.opt_goal = aun_ir::OptGoal::Size;
    let out = aun_z80::compile_z80_with_options(
        &prog,
        &[],
        CompileOptions {
            ram_base: 0x8000,
            ..CompileOptions::release()
        },
    )
    .expect("compile #861");
    let asm = &out.asm_listing;
    // 1. Both exit and exit_ei helpers are emitted (with folded dyn_bank store `_d0`), and
    //    exit_ei shares exit's body via `call`.
    let exit_ei = asm
        .split("__aun_bank_exit_HighWindow_HighMainRam_ei_d0:")
        .nth(1)
        .unwrap_or("")
        .split("\n\n")
        .next()
        .unwrap_or("");
    assert!(
        exit_ei.contains("call __aun_bank_exit_HighWindow_HighMainRam_d0")
            && exit_ei.contains("\n    ei\n"),
        "issue #861: exit_ei helper must share non-ei exit body via call + ei + ret:\n{asm}"
    );
    // 2. The `__aun_dyn_bank_HighWindow` store is folded inside both enter and exit helpers,
    //    NOT repeated at every `f1`/`f2`/`f3_di`/`f4_di` call site.
    let enter_d1 = asm
        .split("__aun_bank_enter_HighWindow_VramAlu_d1:")
        .nth(1)
        .unwrap_or("")
        .split("\n\n")
        .next()
        .unwrap_or("");
    let exit_plain = asm
        .split("__aun_bank_exit_HighWindow_HighMainRam_d0:")
        .nth(1)
        .unwrap_or("")
        .split("\n\n")
        .next()
        .unwrap_or("");
    assert!(
        asm.contains("__aun_bank_enter_HighWindow_VramAlu_di_d1:")
            && enter_d1.contains("ld (__aun_ram")
            && exit_plain.contains("ld (__aun_ram"),
        "issue #861: bank enter/exit helpers must fold __aun_dyn_bank store inside the helpers:\n{asm}"
    );
    let f1_asm = asm
        .split("\nf1:")
        .nth(1)
        .unwrap_or("")
        .split("\n\n")
        .next()
        .unwrap_or("");
    assert!(
        !f1_asm.is_empty() && !f1_asm.contains("__aun_ram"),
        "issue #861: f1 must not emit __aun_dyn_bank store at call site:\n{f1_asm}"
    );
}

#[test]
fn issue890_opn_write_keeps_args_in_regs_across_delay_cycles() {
    let src = r#"
        #[inline(never)]
        pub fn opn_write(reg: u8, val: u8) {
            for _i in 0u8..16u8 {
                if (unsafe { io_in(0x44u8) } & 0x80u8) == 0u8 {
                    break;
                }
            }
            unsafe { io_out(0x44u8, reg); }
            delay_cycles(17u16);
            unsafe { io_out(0x45u8, val); }
        }

        pub fn main() -> u8 {
            opn_write(0x28u8, 0x0Fu8);
            1u8
        }
    "#;
    let mut prog = aun_front::compile_str(0, src).expect("front #890");
    prog.opt_goal = aun_ir::OptGoal::Size;
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("compile #890");
    let fn_asm = out
        .asm_listing
        .split("\nopn_write:")
        .nth(1)
        .unwrap_or("")
        .split("\n\n")
        .next()
        .unwrap_or("");
    assert!(
        !fn_asm.contains("__aun_ram")
            && fn_asm.contains("ld d, a")
            && fn_asm.contains("ld a, d")
            && fn_asm.contains("ld a, e"),
        "issue #890: opn_write must keep reg/val in D/E across delay_cycles(17) with zero RAM spills:\n{fn_asm}"
    );
}

#[test]
fn issue936_adjacent_io_port_uses_inc_c_instead_of_ram_reload() {
    let src = r#"
static mut GVRAM: [u8; 32] = [0u8; 32];

#[inline(never)]
pub fn read_kanji_rows(hi: u8, lo0: u8, h: u8, rem0: u8, reset_rem: u8) {
    let mut lo: u8 = lo0;
    let mut rem: u8 = rem0;
    let port: u8 = if (hi & 0x10u8) != 0u8 { 0xECu8 } else { 0xE8u8 };
    io_out(port +% 1u8, hi);
    let mut gv: u16 = 0u16;
    for _r in 0u8..h {
        io_out(port, lo);
        let mut right: u8 = io_in(port);
        let mut left: u8 = io_in(port +% 1u8);
        lo = lo +% 1u8;
        if rem == 0u8 {
            io_out(port, lo);
            right |= io_in(port);
            left |= io_in(port +% 1u8);
            lo = lo +% 1u8;
            rem = reset_rem;
        } else {
            rem = rem -% 1u8;
        }
        GVRAM[gv] = left;
        GVRAM[gv +% 1u16] = right;
        gv = gv +% 2u16;
    }
}

pub fn main() -> u8 {
    read_kanji_rows(0x12u8, 0x01u8, 2u8, 0u8, 1u8);
    if GVRAM[0] == 0xEDu8 && GVRAM[1] == 0xECu8 && GVRAM[2] == 0xEDu8 && GVRAM[3] == 0xECu8 {
        1u8
    } else {
        0u8
    }
}
"#;
    let prog = aun_front::compile_str(0, src).expect("front #936");
    let out =
        aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release()).expect("z80 #936");
    let fn_asm = out
        .asm_listing
        .split("\nread_kanji_rows:\n")
        .nth(1)
        .unwrap()
        .split("\n\n")
        .next()
        .unwrap();
    let inc_c_count = fn_asm.lines().filter(|l| l.trim() == "inc c").count();
    assert!(
        inc_c_count >= 2,
        "issue #936: expected at least 2 `inc c` transitions for adjacent `io_in(port +% 1u8)`:\n{fn_asm}"
    );
    assert!(
        !out.resident_bin.is_empty(),
        "issue #936: binary must assemble cleanly"
    );
}

#[test]
fn issue936_nested_outer_char_loop_still_uses_inc_c() {
    let src = r#"
static mut GVRAM: [u8; 64] = [0u8; 64];
static mut CHARS: [u8; 4] = [0x12u8, 0x02u8, 0x14u8, 0x04u8];

#[inline(never)]
pub fn draw_kanji_str(len: u8, h: u8, reset_rem: u8) {
    let mut gv: u16 = 0u16;
    for ci in 0u8..len {
        let hi: u8 = CHARS[ci];
        let mut lo: u8 = ci;
        let mut rem: u8 = 0u8;
        let port: u8 = if (hi & 0x10u8) != 0u8 { 0xECu8 } else { 0xE8u8 };
        io_out(port +% 1u8, hi);
        for _r in 0u8..h {
            io_out(port, lo);
            let mut right: u8 = io_in(port);
            let mut left: u8 = io_in(port +% 1u8);
            lo = lo +% 1u8;
            if rem == 0u8 {
                io_out(port, lo);
                right |= io_in(port);
                left |= io_in(port +% 1u8);
                lo = lo +% 1u8;
                rem = reset_rem;
            } else {
                rem = rem -% 1u8;
            }
            GVRAM[gv] = left;
            GVRAM[gv +% 1u16] = right;
            gv = gv +% 2u16;
        }
    }
}

pub fn main() -> u8 {
    draw_kanji_str(2u8, 2u8, 1u8);
    1u8
}
"#;
    let prog = aun_front::compile_str(0, src).expect("front #936 nested");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("z80 #936 nested");
    let fn_asm = out
        .asm_listing
        .split("\ndraw_kanji_str:\n")
        .nth(1)
        .unwrap()
        .split("\n\n")
        .next()
        .unwrap();
    let inc_c_count = fn_asm.lines().filter(|l| l.trim() == "inc c").count();
    assert!(
        inc_c_count >= 2,
        "issue #936 (nested outer char loop): expected >= 2 `inc c` for adjacent `io_in(port +% 1u8)`:\n{fn_asm}"
    );
}
