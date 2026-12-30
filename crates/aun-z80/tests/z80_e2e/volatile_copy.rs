use super::*;

#[test]
fn issue666_banked_rows_keep_outer_loop_and_addresses_live() {
    let p = aun_front::compile_str(
        0,
        r#"
        target pc88 : z80 {
            space MainRam @ 0x0100..0xbfff;
            bank_group Window @ 0xc000..0xffff {
                bank HighRam @ 0xc000..0xffff;
                bank VramAlu @ 0xc000..0xffff requires di;
                default HighRam;
                switch(to) {
                    HighRam => { io_out(0xf1, 0); }
                    VramAlu => { io_out(0xf1, 0x90); }
                }
            }
        }
        volatile static mut WIDTH: u8 @ 0x8200;
        volatile static mut ROWS: u8 @ 0x8201;
        pub fn main() {
            let w: u8 = WIDTH;
            let rows: u8 = ROWS;
            let mut src: u16 = 0xc050u16;
            let mut dst: u16 = 0xc000u16;
            with bank(VramAlu) {
                for _r in 0u8..rows {
                    let mut sp: u16 = src;
                    let mut dp: u16 = dst;
                    for _c in 0u8..w {
                        unsafe {
                            let px: u8 = mem_read_u8_volatile(sp);
                            mem_write_u8_volatile(dp, px);
                        }
                        sp = sp +% 1u16;
                        dp = dp +% 1u16;
                    }
                    src = src +% 80u16;
                    dst = dst +% 80u16;
                }
            }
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
    assert!(out.asm_listing.contains("ldir"), "{}", out.asm_listing);
    let mut cpu = Z80::new();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.write8(0x8200, 65);
    cpu.write8(0x8201, 24);
    for i in 0..2000 {
        cpu.ram[0xc000 + i] = i as u8;
    }
    let mut hal = MockHal::default();
    cpu.call(&mut hal, out.symbols["main"], 0, 20000);
    for i in 0..1920 {
        let expected = if i % 80 < 65 { i + 80 } else { i };
        assert_eq!(
            cpu.ram[0xc000 + i],
            expected as u8,
            "offset {i}\n{}",
            out.asm_listing
        );
    }
    assert_eq!(hal.last_tb, 0);
}

#[test]
fn issue666_runtime_word_copy_keeps_zero_guard_and_forward_overlap() {
    let src = r#"
        volatile static mut LEN: u16 @ 0x8200;
        volatile static mut DST: u16 @ 0x8202;
        volatile static mut SRC: u16 @ 0x8204;
        pub fn main() {
            let w: u16 = LEN;
            let mut sp: u16 = SRC;
            let mut dp: u16 = DST;
            for _c in 0u16..w {
                unsafe {
                    let px: u8 = mem_read_u8_volatile(sp);
                    mem_write_u8_volatile(dp, px);
                }
                sp = sp +% 1u16;
                dp = dp +% 1u16;
            }
        }
    "#;
    let compile = |src: &str| {
        let p = aun_front::compile_str(0, src).unwrap();
        aun_z80::compile_z80_with_options(&p, &[], CompileOptions::release()).unwrap()
    };
    let out = compile(src);
    assert!(out.asm_listing.contains("ldir"), "{}", out.asm_listing);
    let mut cpu = Z80::new();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    let mut single = 0;
    for n in [0usize, 1, 2, 255, 256, 511] {
        cpu.write16(0x8200, n as u16);
        cpu.write16(0x8202, 0x9001);
        cpu.write16(0x8204, 0x9000);
        cpu.write8(0x9000, 0x5a);
        let cycles = cpu.call(&mut MockHal::default(), out.symbols["main"], 0, 5000);
        assert_eq!(&cpu.ram[0x9001..0x9001 + n], vec![0x5a; n]);
        assert_eq!(cpu.ram[0x9001 + n], 0);
        if n == 1 {
            single = cycles;
        }
        if n > 1 {
            assert_eq!(cycles - single, 21 * (n as u64 - 1));
        }
    }
    for other in [
        src.replace("dp +% 1u16", "dp +% 2u16"),
        src.replace("dp, px", "dp, px ^ 1u8"),
        src.replace("dp, px);", "dp, px); mem_write_u8_volatile(dp, px);"),
        src.replace(
            "            }\n        }",
            "            }\n            DST = dp;\n        }",
        ),
    ] {
        let out = compile(&other);
        let code_asm = out
            .asm_listing
            .split("__aun_startup_init:")
            .next()
            .unwrap_or(&out.asm_listing);
        assert!(!code_asm.contains("ldir"), "{other}");
    }
}

#[test]
fn issue680_nested_row_loop_selects_ldir() {
    let p = aun_front::compile_str(
        0,
        r#"
        static mut G_DP: u16 = 0x9000u16;
        static mut G_W: u8 = 8u8;
        static mut G_H: u8 = 4u8;

        #[inline(never)]
        pub fn rows_a(dp0: u16, stride: u16, w: u8, h: u8) {
            let mut dp: u16 = dp0;
            for _r in 1u8..h {
                let mut sp: u16 = dp +% stride;
                let mut d: u16 = dp;
                for _i in 0u8..w {
                    unsafe {
                        let px: u8 = mem_read_u8_volatile(sp);
                        mem_write_u8_volatile(d, px);
                    }
                    sp = sp +% 1u16;
                    d = d +% 1u16;
                }
                dp = dp +% stride;
            }
        }

        #[export("_main")]
        pub fn main() {
            rows_a(G_DP, 16u16, G_W, G_H);
        }
    "#,
    )
    .unwrap();
    let out = aun_z80::compile_z80_with_options(&p, &[], CompileOptions::release()).unwrap();
    let asm = &out.asm_listing;
    let start = asm.find("rows_a:").expect("rows_a");
    let end = asm[start..]
        .find("\n_main:")
        .map_or(asm.len(), |o| start + o);
    let body = &asm[start..end];
    assert!(
        body.contains("ldir"),
        "issue #680: expected ldir in nested row loop rows_a:\n{body}"
    );

    // Execute in Z80 emulator: 4 rows of stride 16, copy 8 bytes upward for 3 rows.
    let mut cpu = Z80::new();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.write16(out.symbols["G_DP"], 0x9000);
    cpu.write8(out.symbols["G_W"], 8);
    cpu.write8(out.symbols["G_H"], 4);
    for r in 0..4usize {
        for c in 0..16usize {
            cpu.ram[0x9000 + r * 16 + c] = (r * 16 + c) as u8;
        }
    }
    let mut hal = MockHal::default();
    cpu.call(&mut hal, out.symbols["_main"], 0, 50_000);
    for r in 0..3usize {
        for c in 0..16usize {
            let expected = if c < 8 { (r + 1) * 16 + c } else { r * 16 + c };
            assert_eq!(
                cpu.ram[0x9000 + r * 16 + c],
                expected as u8,
                "row {r} col {c}:\n{body}"
            );
        }
    }
    // Zero width must be a no-op (guard skips ldir).
    cpu.write8(out.symbols["G_W"], 0);
    for r in 0..4usize {
        for c in 0..16usize {
            cpu.ram[0x9000 + r * 16 + c] = (r * 16 + c) as u8;
        }
    }
    cpu.call(&mut hal, out.symbols["_main"], 0, 50_000);
    for r in 0..4usize {
        for c in 0..16usize {
            assert_eq!(cpu.ram[0x9000 + r * 16 + c], (r * 16 + c) as u8);
        }
    }
}

#[test]
fn issue678_volatile_copy_ldir_keeps_args_in_regs_and_matches_indexed() {
    let p = aun_front::compile_str(
        0,
        r#"
        static mut G_SRC: u16 = 0x9050u16;
        static mut G_DST: u16 = 0x9000u16;
        static mut G_W: u8 = 8u8;

        #[inline(never)]
        pub fn copy_a(src: u16, dst: u16, w: u8) {
            let n: u16 = w as u16;
            let mut sp: u16 = src;
            let mut dp: u16 = dst;
            for _i in 0u16..n {
                unsafe {
                    let px: u8 = mem_read_u8_volatile(sp);
                    mem_write_u8_volatile(dp, px);
                }
                sp = sp +% 1u16;
                dp = dp +% 1u16;
            }
        }

        #[inline(never)]
        pub fn copy_b(src: u16, dst: u16, w: u8) {
            let mut sp: u16 = src;
            let mut dp: u16 = dst;
            for _i in 0u8..w {
                unsafe {
                    let px: u8 = mem_read_u8_volatile(sp);
                    mem_write_u8_volatile(dp, px);
                }
                sp = sp +% 1u16;
                dp = dp +% 1u16;
            }
        }

        #[inline(never)]
        pub fn copy_c(src: u16, dst: u16, w: u8) {
            for i in 0u8..w {
                unsafe {
                    mem_write_u8_volatile(
                        dst +% (i as u16),
                        mem_read_u8_volatile(src +% (i as u16)),
                    );
                }
            }
        }

        #[export("_main")]
        pub fn main() {
            copy_a(G_SRC, G_DST, G_W);
            copy_b(G_SRC, G_DST +% 16u16, G_W);
            copy_c(G_SRC, G_DST +% 32u16, G_W);
        }
    "#,
    )
    .unwrap();
    let out = aun_z80::compile_z80_with_options(&p, &[], CompileOptions::release()).unwrap();
    let asm = &out.asm_listing;
    for name in ["copy_a", "copy_b", "copy_c"] {
        let lbl = format!("{name}:");
        let start = asm.find(&lbl).unwrap_or_else(|| panic!("missing {name}"));
        let rest = &asm[start..];
        // Find next top-level function label.
        let end = rest[lbl.len()..]
            .find("\ncopy_")
            .or_else(|| rest[lbl.len()..].find("\n_main:"))
            .map_or(asm.len(), |o| start + lbl.len() + o);
        let body = &asm[start..end];
        assert!(
            body.contains("ldir"),
            "issue #678: {name} must select ldir:\n{body}"
        );
        assert!(
            !body.contains("__aun_ram"),
            "issue #678: {name} must keep args in HL/DE/BC without RAM spills:\n{body}"
        );
        assert!(
            body.contains("or a"),
            "issue #678: {name} must use `or a` zero-count guard:\n{body}"
        );
    }

    // Verify all three in Z80 emulator.
    let mut cpu = Z80::new();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.write16(out.symbols["G_SRC"], 0x9050);
    cpu.write16(out.symbols["G_DST"], 0x9000);
    cpu.write8(out.symbols["G_W"], 8);
    for i in 0..8usize {
        cpu.ram[0x9050 + i] = (0xA0 + i) as u8;
    }
    let mut hal = MockHal::default();
    cpu.call(&mut hal, out.symbols["_main"], 0, 50_000);
    for base in [0x9000usize, 0x9010, 0x9020] {
        for i in 0..8usize {
            assert_eq!(cpu.ram[base + i], (0xA0 + i) as u8, "base {base:#x} +{i}");
        }
        assert_eq!(cpu.ram[base + 8], 0);
    }
}

#[test]
fn issue679_typed_volatile_array_copy_lowers_to_ldir_and_nonvolatile_walks_ptr() {
    let p = aun_front::compile_str(
        0,
        r#"
        #[export("_g_level")]
        static mut G_LEVEL: u8 = 0u8;
        static mut G_COL: u8 = 3u8;
        static mut G_W: u8 = 8u8;
        static mut PAT: [u8; 8] = [0x10u8, 0x20u8, 0x30u8, 0x40u8, 0x50u8, 0x60u8, 0x70u8, 0x80u8];

        target demo : z80 {
            space MainRam @ 0x0100..0xBFFF;
            bank_group HighWindow @ 0xC000..0xFFFF {
                bank HighMainRam @ 0xC000..0xFFFF;
                bank VramAlu @ 0xC000..0xFFFF requires di;
                bank VramB @ 0xC000..0xFFFF requires di;
                default HighMainRam;
                switch(to) {
                    HighMainRam => { io_out(0xF1, _g_level); }
                    VramAlu => { io_out(0xF1, 0x80); }
                    VramB => { io_out(0xF1, 0x40); }
                }
            }
        }

        #[space(VramAlu)]
        volatile static mut GVRAM: [u8; 16000] @ 0xC000;

        #[space(VramB)]
        static mut PLANE_B: [u8; 16000] @ 0xC000;

        #[inline(never)]
        pub fn row_copy(d: u16, s: u16, w: u8) {
            with bank(VramAlu) {
                for i in 0u8..w {
                    GVRAM[d +% (i as u16)] = GVRAM[s +% (i as u16)];
                }
            }
        }

        #[inline(never)]
        pub fn blit_masked(d: u16, w: u8, mask: u8) {
            with bank(VramB) {
                for i in 0u8..w {
                    let cur: u8 = PLANE_B[d +% (i as u16)];
                    PLANE_B[d +% (i as u16)] = (cur & mask) | PAT[i];
                }
            }
        }

        #[export("_main")]
        pub fn main() {
            row_copy(G_COL as u16, 80u16 +% (G_COL as u16), G_W);
            blit_masked(G_COL as u16, G_W, 0x0Fu8);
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

    // 1. Volatile typed array copy `row_copy` must select `ldir`.
    let rc_start = asm.find("row_copy:").expect("row_copy");
    let rc_end = asm[rc_start..]
        .find("\nblit_masked:")
        .map_or(asm.len(), |o| rc_start + o);
    let rc_body = &asm[rc_start..rc_end];
    assert!(
        rc_body.contains("ldir"),
        "issue #679: typed volatile GVRAM[d+i] = GVRAM[s+i] must select ldir:\n{rc_body}"
    );

    // 2. Non-volatile fixed-address array `blit_masked` must strength-reduce `d + i + 0xC000`
    //    out of the loop body (no `0xC000` inside the inner loop).
    let bm_start = asm.find("blit_masked:").expect("blit_masked");
    let bm_end = asm[bm_start..]
        .find("\n_main:")
        .map_or(asm.len(), |o| bm_start + o);
    let bm_body = &asm[bm_start..bm_end];
    let loop_start = bm_body.find("blit_masked_bb").expect("blit_masked loop");
    let loop_body = &bm_body[loop_start..];
    assert!(
        !loop_body.contains("0xC000") && !loop_body.contains("0xc000"),
        "issue #679: non-volatile PLANE_B[d+i] must hoist 0xC000+d out of the loop:\n{bm_body}"
    );

    // 3. Execute in Z80 emulator to verify both `row_copy` and `blit_masked`.
    let mut cpu = Z80::new();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.write8(out.symbols["G_COL"], 3);
    cpu.write8(out.symbols["G_W"], 8);
    for i in 0..8usize {
        cpu.ram[out.symbols["PAT"] as usize + i] = ((i + 1) * 0x10) as u8;
        cpu.ram[0xC000 + 80 + 3 + i] = (0xA0 + i) as u8;
    }
    let mut hal = MockHal::default();
    cpu.call(&mut hal, out.symbols["_main"], 0, 50_000);
    for i in 0..8usize {
        // row_copy copied 0xA0+i to C003+i, then blit_masked did (cur & 0x0F) | ((i+1)*0x10).
        let expected = ((0xA0 + i) & 0x0F) | ((i + 1) * 0x10);
        assert_eq!(
            cpu.ram[0xC000 + 3 + i],
            expected as u8,
            "offset {i}:\n{rc_body}\n{bm_body}"
        );
    }
}

#[test]
fn issue689_nested_ldir_row_loop_hoists_base_and_counts_down() {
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
                    HighMainRam => {
                        io_out(0xF1, _g_level);
                    }
                    VramAlu => { io_out(0xF1, 0x80); }
                }
            }
            interrupt_controller Int {
                disable => asm!("di");
                enable  => asm!("ei");
            }
        }

        #[space(VramAlu)] volatile static mut GA: [u8; 16000] @ 0xC000;
        static mut G_W: u8 = 0u8;
        static mut G_H: u8 = 0u8;

        #[inline(never)]
        pub fn copy_rows(d0: u16, w: u8, h: u8) {
            let mut d: u16 = d0;
            with bank(VramAlu) {
                for _r in 1u8..h {
                    let s: u16 = d +% 80u16;
                    let n: u16 = w as u16;
                    for i in 0u16..n {
                        GA[d +% i] = GA[s +% i];
                    }
                    d = s;
                }
            }
        }

        #[export("_main")]
        pub fn main() {
            copy_rows(80u16, G_W, G_H);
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
    let start = asm.find("copy_rows:").expect("copy_rows");
    let end = asm[start..]
        .find("\n_main:")
        .map_or(asm.len(), |o| start + o);
    let body = &asm[start..end];
    assert!(
        body.contains("ldir"),
        "issue #689: must select ldir:\n{body}"
    );
    let loop_start = body.find("\ncopy_rows_bb").expect("missing row loop label");
    let loop_end = body
        .rfind("djnz ")
        .or_else(|| body.rfind("jr nz,"))
        .expect("missing row loop backedge");
    let loop_body = &body[loop_start..loop_end];
    assert!(
        !loop_body.contains("0xC000") && !loop_body.contains("0xc000"),
        "issue #689: row loop must hoist 0xC000 array base out of loop:\n{body}"
    );
    assert!(
        !loop_body.contains("__aun_ram"),
        "issue #689: row loop must keep cursor and width in registers without __aun_ram spills:\n{body}"
    );
    assert!(
        body.contains("djnz "),
        "issue #689: outer 1u8..h row loop must count down with djnz:\n{body}"
    );

    // Execute in Z80 emulator:
    // Case 1: h=4 (3 row shifts: row1<-row2, row2<-row3, row3<-row4), w=6, d0=80.
    let run_case = |w: u8, h: u8| -> Vec<u8> {
        let mut cpu = Z80::new();
        cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
            .copy_from_slice(&out.resident_bin);
        for row in 0..6usize {
            for col in 0..8usize {
                cpu.ram[0xC000 + row * 80 + col] = ((row + 1) * 0x10 + col) as u8;
            }
        }
        cpu.write8(out.symbols["G_W"], w);
        cpu.write8(out.symbols["G_H"], h);
        let mut hal = MockHal::default();
        cpu.call(&mut hal, out.symbols["_main"], 0, 50_000);
        cpu.ram[0xC000..0xC000 + 6 * 80].to_vec()
    };

    let mem = run_case(6, 4);
    for col in 0..6usize {
        assert_eq!(mem[80 + col], (0x30 + col) as u8, "row1 col {col}");
        assert_eq!(mem[160 + col], (0x40 + col) as u8, "row2 col {col}");
        assert_eq!(mem[240 + col], (0x50 + col) as u8, "row3 col {col}");
        assert_eq!(
            mem[320 + col],
            (0x50 + col) as u8,
            "row4 unchanged col {col}"
        );
    }
    // Columns outside w=6 must be untouched.
    assert_eq!(mem[80 + 6], 0x26);
    assert_eq!(mem[160 + 6], 0x36);

    // Case 2: h=1 (0 rows) and w=0 (0 width) must leave VRAM untouched.
    for (w, h) in [(6, 1), (0, 4)] {
        let mem0 = run_case(w, h);
        for row in 0..5usize {
            assert_eq!(
                mem0[row * 80],
                ((row + 1) * 0x10) as u8,
                "w={w} h={h} row={row}"
            );
        }
    }
}

#[test]
fn issue695_volatile_store_loop_keeps_runtime_u8_countdown() {
    let src = r#"
#[export("_g_level")]
static mut G_LEVEL: u8 = 0u8;

target demo : z80 {
    bank_group HighWindow @ 0xC000..0xFFFF {
        bank HighMainRam @ 0xC000..0xFFFF;
        bank VramAlu @ 0xC000..0xFFFF requires di;
        default HighMainRam;
        switch(to) {
            HighMainRam => {
                io_out(0xF1, _g_level);
            }
            VramAlu => { io_out(0xF1, 0x80); }
        }
    }
    interrupt_controller Int {
        disable => asm!("di");
        enable  => asm!("ei");
    }
}

#[space(VramAlu)] volatile static mut GA: [u8; 16000] @ 0xC000;
static mut BUF: [u8; 256] = [0u8; 256];
const ROWS: [u8; 5] = [10u8, 8u8, 6u8, 5u8, 4u8];
const SKIP: [u8; 5] = [3u8, 6u8, 12u8, 15u8, 0u8];
const CLR: [u8; 5] = [0u8, 1u8, 6u8, 4u8, 7u8];

#[inline(never)]
pub fn orb(col: u8, y: u8) {
    let y16: u16 = y as u16;
    let mut gv_base: u16 = (((y16 << 2u16) +% y16) << 4u16) +% (col as u16);
    let mut src: u8 = 0u8;
    with bank(VramAlu) {
        for li in 0u8..5u8 {
            io_out(0x34u8, CLR[li]);
            let mut gv: u16 = gv_base;
            let rows: u8 = ROWS[li];
            for _r in 0u8..rows {
                GA[gv] = BUF[src];
                GA[gv +% 1u16] = BUF[src +% 1u8];
                GA[gv +% 2u16] = BUF[src +% 2u8];
                src = src +% 3u8;
                gv = gv +% 80u16;
            }
            src = src +% SKIP[li];
            if li == 0u8 {
                gv_base = gv_base +% 80u16;
            }
        }
    }
}

#[export("_main")]
pub fn main() {
    orb(io_in(0x10u8), io_in(0x11u8));
}
"#;
    let p = aun_front::compile_str(0, src).unwrap();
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
    let start = asm.find("orb:").expect("orb");
    let end = asm[start..]
        .find("\n_main:")
        .map_or(asm.len(), |o| start + o);
    let body = &asm[start..end];
    assert!(
        body.contains("dec b") || body.contains("djnz "),
        "issue #695: inner volatile-store loop must count down in B (dec b / djnz) without reloading bound from __aun_ram:\n{body}"
    );
}

#[test]
fn issue696_runtime_stride_nested_ldir_row_loop_hoists_base_and_keeps_hl_cursor() {
    let src = r#"
#[export("_g_level")]
static mut G_LEVEL: u8 = 0u8;
static mut G_W: u8 = 0u8;
static mut G_H: u8 = 0u8;
static mut G_UP: u8 = 0u8;
static mut G_D0: u16 = 0u16;

target demo : z80 {
    bank_group HighWindow @ 0xC000..0xFFFF {
        bank HighMainRam @ 0xC000..0xFFFF;
        bank VramAlu @ 0xC000..0xFFFF requires di;
        default HighMainRam;
        switch(to) {
            HighMainRam => {
                io_out(0xF1, _g_level);
            }
            VramAlu => { io_out(0xF1, 0x80); }
        }
    }
    interrupt_controller Int {
        disable => asm!("di");
        enable  => asm!("ei");
    }
}

#[space(VramAlu)] volatile static mut GA: [u8; 16000] @ 0xC000;

#[inline(never)]
pub fn copy_rows(d0: u16, w: u8, h: u8, up: bool) {
    let stride: u16 = if up { 80u16 } else { 0u16 -% 80u16 };
    let mut d: u16 = d0;
    with bank(VramAlu) {
        for _r in 1u8..h {
            let s: u16 = d +% stride;
            let n: u16 = w as u16;
            for i in 0u16..n {
                GA[d +% i] = GA[s +% i];
            }
            d = s;
        }
    }
}

#[export("_main")]
pub fn main() {
    copy_rows(G_D0, G_W, G_H, G_UP != 0u8);
}
"#;
    let p = aun_front::compile_str(0, src).unwrap();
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
    let start = asm.find("copy_rows:").expect("copy_rows");
    let end = asm[start..]
        .find("\n_main:")
        .map_or(asm.len(), |o| start + o);
    let body = &asm[start..end];
    assert!(
        body.contains("ldir"),
        "issue #696: must select ldir:\n{body}"
    );
    assert!(
        body.contains("djnz "),
        "issue #696: row loop must use djnz:\n{body}"
    );
    let djnz_pos = body.rfind("djnz ").expect("djnz");
    let target = body[djnz_pos + 5..].lines().next().unwrap().trim();
    let loop_start = body
        .find(&format!("\n{target}:"))
        .expect("missing row loop label");
    let loop_body = &body[loop_start..djnz_pos];
    assert!(
        !loop_body.contains("0xC000") && !loop_body.contains("0xc000"),
        "issue #696: row loop must hoist 0xC000 out of loop:\n{body}"
    );
    assert!(
        !loop_body.contains("ld (__aun_ram"),
        "issue #696: row loop must not spill cursor to __aun_ram:\n{body}"
    );
    assert!(
        !loop_body.contains("xor a"),
        "issue #696: row loop must not emit dead xor a before push bc:\n{body}"
    );

    let run_case = |d0: u16, w: u8, h: u8, up: u8| -> Vec<u8> {
        let mut cpu = Z80::new();
        cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
            .copy_from_slice(&out.resident_bin);
        for row in 0..6usize {
            for col in 0..8usize {
                cpu.ram[0xC000 + row * 80 + col] = ((row + 1) * 0x10 + col) as u8;
            }
        }
        cpu.write16(out.symbols["G_D0"], d0);
        cpu.write8(out.symbols["G_W"], w);
        cpu.write8(out.symbols["G_H"], h);
        cpu.write8(out.symbols["G_UP"], up);
        let mut hal = MockHal::default();
        cpu.call(&mut hal, out.symbols["_main"], 0, 50_000);
        cpu.ram[0xC000..0xC000 + 6 * 80].to_vec()
    };

    // Shift up (+80): row1<-row2, row2<-row3, row3<-row4.
    let up_mem = run_case(80, 6, 4, 1);
    for col in 0..6usize {
        assert_eq!(up_mem[80 + col], (0x30 + col) as u8);
        assert_eq!(up_mem[160 + col], (0x40 + col) as u8);
        assert_eq!(up_mem[240 + col], (0x50 + col) as u8);
    }
    // Shift down (-80): row4<-row3, row3<-row2, row2<-row1.
    let dn_mem = run_case(320, 6, 4, 0);
    for col in 0..6usize {
        assert_eq!(dn_mem[320 + col], (0x40 + col) as u8);
        assert_eq!(dn_mem[240 + col], (0x30 + col) as u8);
        assert_eq!(dn_mem[160 + col], (0x20 + col) as u8);
    }
}

#[test]
fn issue712_nested_ldir_row_loop_keeps_hl_cursor_when_d_used_after_loop() {
    let src = r#"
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

#[space(VramAlu)] volatile static mut GA: [u8; 16000] @ 0xC000;
static mut G_D0: u16 = 0u16;
static mut G_W: u8 = 0u8;
static mut G_H: u8 = 0u8;
static mut G_UP: u8 = 0u8;

#[inline(never)]
pub fn copy_rows(d0: u16, w: u8, h: u8, up: bool) {
    let stride: u16 = if up { 80u16 } else { 0u16 -% 80u16 };
    let mut d: u16 = d0;
    with bank(VramAlu) {
        for _r in 1u8..h {
            let s: u16 = d +% stride;
            let n: u16 = w as u16;
            for i in 0u16..n {
                GA[d +% i] = GA[s +% i];
            }
            d = s;
        }
        GA[d] = 0xFFu8;
    }
}

#[export("_main")]
pub fn main() {
    copy_rows(G_D0, G_W, G_H, G_UP != 0u8);
}
"#;
    let p = aun_front::compile_str(0, src).unwrap();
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
    let start = asm.find("copy_rows:").expect("copy_rows");
    let end = asm[start + 1..]
        .find("\nmain:")
        .map_or(asm.len(), |o| start + 1 + o);
    let body = &asm[start..end];
    assert!(
        body.contains("djnz ") && body.contains("ldir") && body.contains("pop de"),
        "issue #712: row loop must keep HL cursor + djnz even when d is used after loop:\n{body}"
    );

    let run_case = |d0: u16, w: u8, h: u8, up: u8| -> Vec<u8> {
        let mut cpu = Z80::new();
        cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
            .copy_from_slice(&out.resident_bin);
        for row in 0..6usize {
            for col in 0..8usize {
                cpu.ram[0xC000 + row * 80 + col] = ((row + 1) * 0x10 + col) as u8;
            }
        }
        cpu.write16(out.symbols["G_D0"], d0);
        cpu.write8(out.symbols["G_W"], w);
        cpu.write8(out.symbols["G_H"], h);
        cpu.write8(out.symbols["G_UP"], up);
        let mut hal = MockHal::default();
        cpu.call(&mut hal, out.symbols["_main"], 0, 50_000);
        cpu.ram[0xC000..0xC000 + 6 * 80].to_vec()
    };

    // w = 6, h = 4, up = 1: shifts rows 1..=3 from 2..=4, then writes 0xFF at row 4 (offset 320).
    let up_mem = run_case(80, 6, 4, 1);
    for col in 0..6usize {
        assert_eq!(up_mem[80 + col], (0x30 + col) as u8);
        assert_eq!(up_mem[160 + col], (0x40 + col) as u8);
        assert_eq!(up_mem[240 + col], (0x50 + col) as u8);
    }
    assert_eq!(up_mem[320], 0xFF);

    // w = 0, h = 4, up = 1: no LDIR copies, d still advances 3*80 to offset 320, writes 0xFF.
    let zero_w = run_case(80, 0, 4, 1);
    assert_eq!(zero_w[80], 0x20);
    assert_eq!(zero_w[320], 0xFF);
}

#[test]
fn issue733_early_nonzero_return_drops_inner_zero_guards_and_dead_ix_iy() {
    // 1. Plain RAM vshift repro from #733
    let src = r#"
static mut BUF: [u8; 4096] = [0u8; 4096];

#[inline(never)]
fn base(col: u8, y: u8) -> u16 {
    (y as u16) *% 80u16 +% (col as u16)
}

#[inline(never)]
pub fn vshift(col: u8, y: u8, w: u8, h: u8, dir: i8) {
    if w == 0u8 || h == 0u8 {
        return;
    }
    let y0: u8 = if dir < 0i8 { y } else { y +% h -% 1u8 };
    let mut d: u16 = base(col, y0);
    let stride: u16 = if dir < 0i8 { 80u16 } else { 0u16 -% 80u16 };
    let n: u16 = w as u16;
    for _r in 1u8..h {
        let s: u16 = d +% stride;
        for i in 0u16..n {
            BUF[d +% i] = BUF[s +% i];
        }
        d = s;
    }
    for i in 0u16..n {
        BUF[d +% i] = 0xFFu8;
    }
}

#[export("_main")]
pub fn main() {
    vshift(io_in(1u8), io_in(2u8), io_in(3u8), io_in(4u8), io_in(5u8) as i8);
}
"#;
    let mut p = aun_front::compile_str(0, src).unwrap();
    p.opt_goal = aun_ir::OptGoal::Size;
    let out = aun_z80::compile_z80_with_options(&p, &[], CompileOptions::release()).unwrap();
    let asm = &out.asm_listing;
    let vshift_asm = asm
        .split("vshift:\n")
        .nth(1)
        .unwrap()
        .split("\n\n")
        .next()
        .unwrap();
    assert!(
        !vshift_asm.contains("push ix") && !vshift_asm.contains("push iy"),
        "issue #733: vshift must not emit unused push ix/iy:\n{vshift_asm}"
    );
    // Only the two entry guards (`w == 0`, `h == 0`) should remain (as `or a; jr z,` or direct
    // `ret z`); both inner-loop zero-trip guards must be folded away using the dominating return.
    let or_jr_z_count = vshift_asm.matches("or a\n    jr z,").count();
    let ret_z_count = vshift_asm.matches("ret z").count();
    assert_eq!(
        or_jr_z_count + ret_z_count,
        2,
        "issue #733: inner loops must reuse dominating w != 0 guard (jr_z={or_jr_z_count}, ret_z={ret_z_count}):\n{vshift_asm}"
    );

    // 2. Volatile ALU variant with dominating `if w == 0 || h == 0 { return; }` must skip
    // emitting the duplicate `zero_count_bb` row loop.
    let alu_src = r#"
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

#[space(VramAlu)] volatile static mut GA: [u8; 16000] @ 0xC000;
static mut G_D0: u16 = 0u16;
static mut G_W: u8 = 0u8;
static mut G_H: u8 = 0u8;
static mut G_UP: u8 = 0u8;

#[inline(never)]
pub fn copy_rows_nz(d0: u16, w: u8, h: u8, up: bool) {
    if w == 0u8 || h == 0u8 {
        return;
    }
    let stride: u16 = if up { 80u16 } else { 0u16 -% 80u16 };
    let mut d: u16 = d0;
    with bank(VramAlu) {
        for _r in 1u8..h {
            let s: u16 = d +% stride;
            let n: u16 = w as u16;
            for i in 0u16..n {
                GA[d +% i] = GA[s +% i];
            }
            d = s;
        }
        GA[d] = 0xFFu8;
    }
}

#[export("_main")]
pub fn main() {
    copy_rows_nz(G_D0, G_W, G_H, G_UP != 0u8);
}
"#;
    let p_alu = aun_front::compile_str(0, alu_src).unwrap();
    let out_alu = aun_z80::compile_z80_with_options(
        &p_alu,
        &[],
        CompileOptions {
            ram_base: 0x6000,
            ..CompileOptions::release()
        },
    )
    .unwrap();
    let alu_body = out_alu
        .asm_listing
        .split("copy_rows_nz:\n")
        .nth(1)
        .unwrap()
        .split("\nmain:")
        .next()
        .unwrap();
    assert!(
        alu_body.contains("ldir") && alu_body.matches("djnz ").count() == 1,
        "issue #733: dominating w != 0 must eliminate duplicate zero_count_bb row loop:\n{alu_body}"
    );
}

#[test]
fn issue743_plain_ram_byte_copy_ldir_and_speed_bounded_ldi_run() {
    let src = r#"
target pc88 : z80 {
    space Rom @ 0x0000..0x7FFF;
    space Ram @ 0xC000..0xEFFF;
    stack Stack @ 0xF000..0xF0FF;
}

static mut BUF: [u8; 512] = [0u8; 512];
volatile static mut IN_W: u8 @ 0xE800;
volatile static mut IN_D0: u8 @ 0xE801;
volatile static mut IN_H: u8 @ 0xE802;
volatile static mut IN_D8: u8 @ 0xE803;

#[inline(never)]
pub fn shift_rows(d0: u16, w: u8 in 1..=8, h: u8) {
    let mut d: u16 = d0;
    let n: u16 = w as u16;
    for _r in 1u8..h {
        let s: u16 = d +% 80u16;
        for i in 0u16..n {
            BUF[d +% i] = BUF[s +% i];
        }
        d = s;
    }
}

#[inline(never)]
pub fn shift_rows8(d0: u16, h: u8) {
    let mut d: u16 = d0;
    for _r in 1u8..h {
        let s: u16 = d +% 80u16;
        for i in 0u16..8u16 {
            BUF[d +% i] = BUF[s +% i];
        }
        d = s;
    }
}

pub fn main() {
    let w: u8 in 1..=8 = (IN_W & 7u8) +% 1u8;
    shift_rows(IN_D0 as u16, w, IN_H);
    shift_rows8(IN_D8 as u16, IN_H);
}
"#;
    // 1. Size mode: plain RAM byte copies lower to `ldir` with zero IX/IY and no `or a; jr z`.
    let mut prog_sz = aun_front::compile_str(0, src).expect("front #743 size");
    prog_sz.opt_goal = aun_ir::OptGoal::Size;
    let out_sz = aun_z80::compile_z80_with_options(&prog_sz, &[], CompileOptions::release())
        .expect("z80 sz");
    let code_sz = out_sz
        .asm_listing
        .split("__aun_startup_init:")
        .next()
        .unwrap_or(&out_sz.asm_listing);
    assert!(
        code_sz.matches("ldir").count() == 2,
        "issue #743 (size): expected 2 ldir instructions:\n{}",
        out_sz.asm_listing
    );
    assert!(
        !out_sz.asm_listing.contains("ix") && !out_sz.asm_listing.contains("iy"),
        "issue #743 (size): must not use IX/IY for plain RAM ldir:\n{}",
        out_sz.asm_listing
    );
    assert!(
        out_sz.stack_analysis.max_stack_bytes.is_some(),
        "issue #743 (size): stack bound must be proven: {:?}",
        out_sz.stack_analysis.unknowns
    );

    // 2. Speed mode: constant 8 -> 8x ldi, bounded `u8 in 1..=8` -> preheader-hoisted `jp (iy)` + 8x ldi.
    let mut prog_sp = aun_front::compile_str(0, src).expect("front #743 speed");
    prog_sp.opt_goal = aun_ir::OptGoal::Speed;
    let out_sp = aun_z80::compile_z80_with_options(&prog_sp, &[], CompileOptions::release())
        .expect("z80 sp");
    assert!(
        out_sp.asm_listing.contains("jp (iy)")
            && out_sp.asm_listing.contains("__aun_ldi_run_")
            && out_sp.asm_listing.matches("    ldi\n").count() >= 16,
        "issue #743 (speed): expected computed-entry ldi run and unrolled 8x ldi:\n{}",
        out_sp.asm_listing
    );
    assert!(
        out_sp.stack_analysis.max_stack_bytes.is_some(),
        "issue #743 (speed): stack bound must be proven across __aun_ldi_run_ jp (iy): {:?}",
        out_sp.stack_analysis.unknowns
    );

    // 3. Execute BOTH Size and Speed binaries in Z80 emulator and verify bit-exact shifted bytes!
    for (label, out) in [("size", &out_sz), ("speed", &out_sp)] {
        let buf_addr = out.symbols["BUF"] as usize;
        for w in [1u8, 3, 5, 8] {
            let mut cpu = Z80::new();
            let mut hal = MockHal::default();
            cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
                .copy_from_slice(&out.resident_bin);
            // Populate rows 0..3 at offsets 0, 80, 160 (for shift_rows) and 240, 320, 400 (for shift_rows8).
            for row in 0..3usize {
                for col in 0..10usize {
                    cpu.ram[buf_addr + row * 80 + col] = ((row + 1) * 16 + col) as u8;
                    cpu.ram[buf_addr + 240 + row * 80 + col] = ((row + 5) * 16 + col) as u8;
                }
            }
            cpu.ram[0xE800] = w - 1;
            cpu.ram[0xE801] = 0;
            cpu.ram[0xE802] = 3;
            cpu.ram[0xE803] = 240;
            cpu.call(&mut hal, out.symbols["main"], 0, 200_000);

            // Check shift_rows: rows 0..2 got rows 1..3 for cols 0..w; cols w..10 untouched.
            for row in 0..2usize {
                for col in 0..10usize {
                    let expected = if col < w as usize {
                        ((row + 2) * 16 + col) as u8
                    } else {
                        ((row + 1) * 16 + col) as u8
                    };
                    assert_eq!(
                        cpu.ram[buf_addr + row * 80 + col],
                        expected,
                        "{label} shift_rows w={w} row={row} col={col} mismatch"
                    );
                }
            }
            // Check shift_rows8: rows 0..2 at +240 got rows 1..3 for cols 0..8; cols 8..10 untouched.
            for row in 0..2usize {
                for col in 0..10usize {
                    let expected = if col < 8 {
                        ((row + 6) * 16 + col) as u8
                    } else {
                        ((row + 5) * 16 + col) as u8
                    };
                    assert_eq!(
                        cpu.ram[buf_addr + 240 + row * 80 + col],
                        expected,
                        "{label} shift_rows8 w={w} row={row} col={col} mismatch"
                    );
                }
            }
        }
    }
}

/// Issue #742: #732 / #733 leftovers in default `--release` mode:
/// - `fade_in` A1: keeps `pal_rb`/`pal_g` in `IX`/`IY` via `push`/`pop` around the inner loop
///   instead of spilling to `__aun_ram` and reloading via `ld hl, (..); push hl; pop ix/iy`.
/// - `fade_in` A3: hoists `step` into `L` before the inner loop (`ld e, l`, zero `__aun_ram`
///   reads inside the inner loop).
/// - `load` C1/C3/C4: sequential `HL` struct walk (zero `IX`, single `nsec` load) and `push hl;
///   call stream_get; pop hl; ld (hl), a; inc hl` (zero `IY`) even when `stream_get` clobbers HL.
#[test]
fn issue742_hal_leftovers_fade_in_load_and_vshift() {
    let src = r#"
volatile static mut G_TICKS: u16 = 0u16;
static mut PAL_RB: [u8; 8] = [0x3Fu8, 0x15u8, 0x2Au8, 0x07u8, 0x38u8, 0x12u8, 0x24u8, 0x36u8];
static mut PAL_G: [u8; 8] = [0x07u8, 0x06u8, 0x05u8, 0x04u8, 0x03u8, 0x02u8, 0x01u8, 0x00u8];
pub struct Op { trk: u8, sec: u8, nsec: u8, dst: u16 }
static mut OP: Op = Op { trk: 1u8, sec: 2u8, nsec: 2u8, dst: 0xD800u16 };
static mut SEC: [u8; 256] = [0u8; 256];
static mut IDX: u8 = 0u8;

#[inline(never)]
pub fn wait_vsync_now() {
    let _p: u8 = G_TICKS as u8;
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

volatile static mut INIT_N: u8 @ 0xE800u16;
volatile static mut INIT_TS: u8 @ 0xE801u16;
volatile static mut RUN_FADE: u8 @ 0xE802u16;

#[inline(never)]
fn stream_init(n: u8 in A, ts: u16 in DE) {
    INIT_N = n;
    INIT_TS = ts as u8;
}

#[inline(never)]
fn stream_get() -> u8 in A {
    let i: u8 = IDX;
    IDX = i +% 1u8;
    SEC[i]
}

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
    for i in 0u16..256u16 {
        SEC[i] = (i as u8) ^ 0xA5u8;
    }
    if RUN_FADE != 0u8 {
        fade_in(&PAL_RB, &PAL_G);
    }
    load(&OP);
}
"#;

    let prog = aun_front::compile_str(0, src).expect("front #742");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("compile_z80 #742");
    let asm = &out.asm_listing;

    let fade_asm = asm
        .split("\nfade_in:\n")
        .nth(1)
        .expect("fade_in label")
        .split("\nstream_init:\n")
        .next()
        .unwrap();
    // A1: pal_rb / pal_g stay in IX / IY via push/pop around inner loop (no `ld hl, (__aun_ram` reload).
    assert!(
        !fade_asm.contains("ld hl, (__aun_ram"),
        "issue #742 A1: fade_in should not reload pal_rb/pal_g from __aun_ram:\n{fade_asm}"
    );
    // A3: step hoisted into a register before the inner loop (zero __aun_ram reads in inner loop).
    let fade_inner = fade_asm
        .split("fade_in_bb6:\n")
        .nth(1)
        .expect("fade_in_bb6")
        .split("jr c, fade_in_bb6")
        .next()
        .unwrap();
    assert!(
        !fade_inner.contains("__aun_ram"),
        "issue #742 A3: fade_in inner loop must not reload step from __aun_ram:\n{fade_asm}"
    );

    let load_asm = asm
        .split("\nload:\n")
        .nth(1)
        .expect("load label")
        .split("\n__aun_")
        .next()
        .unwrap();
    // C1/C3/C4: pure HL walk (zero IX, zero IY) with `push hl; call stream_get; pop hl; ld (hl), a`.
    assert!(
        !load_asm.contains("ix") && !load_asm.contains("iy"),
        "issue #742 C1/C4: load must not use IX or IY:\n{load_asm}"
    );
    assert!(
        load_asm.contains("push hl\n    call stream_get\n    pop hl\n    ld (hl), a"),
        "issue #742 C4: load should wrap HL-clobbering stream_get with push/pop hl:\n{load_asm}"
    );

    // Execute in Z80 emulator and verify balanced stack + 512-byte copy to 0xD800..0xDA00.
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["__aun_startup_init"], 0, 100_000);
    cpu.ram[0xE802] = 0;
    cpu.call(&mut hal, out.symbols["main"], 0, 500_000);
    assert_eq!(cpu.ram[0xE800], 2, "stream_init nsec");
    assert_eq!(cpu.ram[0xE801], 2, "stream_init sec");
    // Verify 512 bytes copied to 0xD800..0xDA00.
    for i in 0..512usize {
        assert_eq!(
            cpu.ram[0xD800 + i],
            ((i & 0xFF) as u8) ^ 0xA5,
            "load byte {i} mismatch"
        );
    }
}

/// Issue #749: `asm!` without `clobbers(...)` whose template contains only known
/// register-preserving instructions (`nop`, `di`, `ei`, `halt`) derives empty clobbers
/// automatically so live values stay in registers without spilling to `__aun_ram`.
#[test]
fn issue749_nop_only_asm_derives_empty_clobbers() {
    let src = r#"
#[inline(never)]
fn opn_write(reg: u8, val: u8) {
    for _i in 0u8..16u8 {
        if (io_in(0x44u8) & 0x80u8) == 0u8 { break; }
    }
    io_out(0x44u8, reg);
    asm!("nop\nnop\nnop\nnop\nnop");
    io_out(0x45u8, val);
}

#[inline(never)]
fn opn_write_c(reg: u8, val: u8) {
    for _i in 0u8..16u8 {
        if (io_in(0x44u8) & 0x80u8) == 0u8 { break; }
    }
    io_out(0x44u8, reg);
    asm!("nop\nnop\nnop\nnop\nnop", clobbers());
    io_out(0x45u8, val);
}

#[export("_main")]
pub fn main() {
    opn_write(io_in(1u8), io_in(2u8));
    opn_write_c(io_in(3u8), io_in(4u8));
}
"#;
    let prog = aun_front::compile_str(0, src).expect("front #749");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("compile_z80 #749");
    let opn_asm = out
        .asm_listing
        .split("\nopn_write:\n")
        .nth(1)
        .expect("opn_write label")
        .split("\nopn_write_c:\n")
        .next()
        .unwrap();
    assert!(
        !opn_asm.contains("__aun_ram"),
        "issue #749: nop-only asm! must not spill `val` to __aun_ram:\n{opn_asm}"
    );
}

/// Issue #748: call-free leaf functions with free registers (`fetch_u8` and `clamp_i16` from the
/// mdxnt driver) must keep their parameters in registers / stack rather than spilling to `__aun_ram`.
#[test]
fn issue748_leaf_fn_params_no_ram_spills() {
    let src = r#"
struct Ch {
    flags: u8,
    ptr: u16,
    pad: u8,
}

static mut CHS: [Ch; 4] = [
    Ch { flags: 0u8, ptr: 0u16, pad: 0u8 },
    Ch { flags: 0u8, ptr: 0u16, pad: 0u8 },
    Ch { flags: 0u8, ptr: 0u16, pad: 0u8 },
    Ch { flags: 0u8, ptr: 0u16, pad: 0u8 },
];

const SONG: [u8; 8] = [0x11u8, 0x22u8, 0x33u8, 0x44u8, 0x55u8, 0x66u8, 0x77u8, 0x88u8];

static mut IN_CH: u8 = 0u8;
static mut OUT_B0: u8 = 0u8;
static mut OUT_B1: u8 = 0u8;
static mut IN_V: i16 = 0i16;
static mut IN_LO: i16 = -100i16;
static mut IN_HI: i16 = 100i16;
static mut OUT_C: i16 = 0i16;

#[inline(never)]
fn fetch_u8(song: &[u8], c: &mut Ch) -> u8 {
    let p: u16 = c.ptr;
    c.ptr = p +% 1u16;
    song[p]
}

#[inline(never)]
fn clamp_i16(v: i16, lo: i16, hi: i16) -> i16 {
    if v < lo { lo } else if v > hi { hi } else { v }
}

#[export("_main")]
pub fn main() {
    let ch: u8 = IN_CH & 3u8;
    OUT_B0 = fetch_u8(&SONG, &mut CHS[ch]);
    OUT_B1 = fetch_u8(&SONG, &mut CHS[ch]);
    OUT_C = clamp_i16(IN_V, IN_LO, IN_HI);
}
"#;
    let prog = aun_front::compile_str(0, src).expect("front #748");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("compile_z80 #748");
    let asm = &out.asm_listing;

    let fetch_asm = asm
        .split("\nfetch_u8:\n")
        .nth(1)
        .expect("fetch_u8 label")
        .split("\nclamp_i16:\n")
        .next()
        .unwrap();
    assert!(
        !fetch_asm.contains("__aun_ram"),
        "issue #748: fetch_u8 must not spill parameters to __aun_ram:\n{fetch_asm}"
    );

    let clamp_asm = asm
        .split("\nclamp_i16:\n")
        .nth(1)
        .expect("clamp_i16 label")
        .split("\n_main:\n")
        .next()
        .unwrap();
    assert!(
        !clamp_asm.contains("__aun_ram"),
        "issue #748: clamp_i16 must not spill parameters to __aun_ram:\n{clamp_asm}"
    );

    // Execute in Z80 emulator to verify fetch_u8 pointer RMW + clamp_i16 (including signed overflow)
    // and balanced stack on every path.
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["__aun_startup_init"], 0, 100_000);

    let cases: &[(i16, i16, i16, i16)] = &[
        (-200, -100, 100, -100),         // v < lo
        (-100, -100, 100, -100),         // v == lo
        (42, -100, 100, 42),             // lo < v < hi
        (100, -100, 100, 100),           // v == hi
        (250, -100, 100, 100),           // v > hi
        (-30000, 10000, 20000, 10000),   // signed overflow on v - lo (v < lo)
        (30000, -20000, -10000, -10000), // signed overflow on hi - v (v > hi)
        (-32768, -32768, 32767, -32768),
        (32767, -32768, 32767, 32767),
    ];
    for (idx, &(v, lo, hi, expected)) in cases.iter().enumerate() {
        let ch = (idx % 4) as u8;
        cpu.write8(out.symbols["IN_CH"], ch);
        cpu.write16(out.symbols["IN_V"], v as u16);
        cpu.write16(out.symbols["IN_LO"], lo as u16);
        cpu.write16(out.symbols["IN_HI"], hi as u16);
        let sp_before = cpu.sp;
        cpu.call(&mut hal, out.symbols["_main"], 0, 100_000);
        assert_eq!(cpu.sp, sp_before, "stack imbalance for case {idx}");
        let got_c = cpu.read16(out.symbols["OUT_C"]) as i16;
        assert_eq!(
            got_c, expected,
            "clamp_i16({v}, {lo}, {hi}) expected {expected}, got {got_c}"
        );
        // First time channel `ch` is visited, ptr advances 0 -> 1 -> 2 returning 0x11, 0x22.
        if idx < 4 {
            assert_eq!(cpu.read8(out.symbols["OUT_B0"]), 0x11);
            assert_eq!(cpu.read8(out.symbols["OUT_B1"]), 0x22);
        } else if idx < 8 {
            assert_eq!(cpu.read8(out.symbols["OUT_B0"]), 0x33);
            assert_eq!(cpu.read8(out.symbols["OUT_B1"]), 0x44);
        }
    }
}

/// Issue #752: passing plain and `#[bits]` structs by value (both inline literals and `let`
/// bindings) must initialize and transmit the struct value properly in both debug and `--release`
/// Z80 codegen.
#[test]
fn issue752_by_value_struct_and_bits_inline_literal_args() {
    let src = r#"
#[bits]
struct StepFlags {
    is_fm: bool,
    is_se: bool,
    can_out: bool,
}

struct Plain {
    v: u8,
}

static mut OUT_BITS: u8 = 0u8;
static mut OUT_PLAIN: u8 = 0u8;

#[inline(never)]
fn consume(f: StepFlags) -> u8 {
    let mut r: u8 = 0u8;
    if f.is_fm { r = r | 1u8; }
    if f.is_se { r = r | 2u8; }
    if f.can_out { r = r | 4u8; }
    r
}

#[inline(never)]
fn take_plain(p: Plain) -> u8 {
    p.v
}

#[export("_main")]
pub fn main() {
    let a: u8 = consume(StepFlags { is_fm: true, is_se: false, can_out: true });
    let f: StepFlags = StepFlags { is_fm: false, is_se: true, can_out: true };
    let b: u8 = consume(f);
    OUT_BITS = (a << 4u8) | b;
    OUT_PLAIN = take_plain(Plain { v: 42u8 });
}
"#;
    let prog = aun_front::compile_str(0, src).expect("front #752");
    for (mode, opts) in [
        ("debug", CompileOptions::default()),
        ("release", CompileOptions::release()),
    ] {
        let out = aun_z80::compile_z80_with_options(&prog, &[], opts)
            .unwrap_or_else(|e| panic!("compile_z80 #752 ({mode}): {e}"));
        let mut cpu = Z80::new();
        let mut hal = MockHal::default();
        cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
            .copy_from_slice(&out.resident_bin);
        cpu.call(&mut hal, out.symbols["__aun_startup_init"], 0, 100_000);
        cpu.call(&mut hal, out.symbols["_main"], 0, 100_000);
        assert_eq!(
            cpu.read8(out.symbols["OUT_BITS"]),
            0x56,
            "issue #752 ({mode}): expected inline StepFlags=0x5 and let StepFlags=0x6:\n{}",
            out.asm_listing
        );
        assert_eq!(
            cpu.read8(out.symbols["OUT_PLAIN"]),
            42,
            "issue #752 ({mode}): expected inline Plain.v == 42:\n{}",
            out.asm_listing
        );
    }
}

/// Issue #754: a wildcard `_ => {}` arm on a private enum global must still trigger
/// finite-value dead-arm pruning (identical to naming the remaining variant explicitly).
#[test]
fn issue754_wildcard_match_on_private_enum_global_prunes_dead_arms() {
    let make_src = |noop_arm: &str| {
        format!(
            r#"
enum PendingCmd : u8 {{ None, Stop, Play }}
static mut S_BGM_CMD: PendingCmd = PendingCmd::None;
static mut S_SE_CMD: PendingCmd = PendingCmd::None;
static mut S_PENDING: bool = false;
static mut OUT: [u8; 8] = [0u8; 8];

#[inline(never)]
fn heavy(k: u8) {{
    for i in 0u8..8u8 {{
        OUT[i] = OUT[i] +% k;
        io_out(0x44u8, OUT[i]);
    }}
}}

#[inline(never)]
fn apply() {{
    S_PENDING = false;
    match S_BGM_CMD {{
        PendingCmd::Stop => {{ S_BGM_CMD = PendingCmd::None; heavy(1u8); heavy(2u8); }}
        PendingCmd::Play => {{ S_BGM_CMD = PendingCmd::None; heavy(3u8); heavy(4u8); heavy(5u8); }}
        {noop_arm} => {{}}
    }}
    match S_SE_CMD {{
        PendingCmd::Stop => {{ S_SE_CMD = PendingCmd::None; heavy(6u8); }}
        PendingCmd::Play => {{ S_SE_CMD = PendingCmd::None; heavy(7u8); }}
        {noop_arm} => {{}}
    }}
}}

pub fn play_bgm() {{ S_BGM_CMD = PendingCmd::Play; S_PENDING = true; }}
pub fn play_se() {{ S_SE_CMD = PendingCmd::Play; S_PENDING = true; }}

#[export("_main")]
pub fn main() {{
    play_se();
    loop {{ apply(); }}
}}
"#
        )
    };

    let p_explicit = aun_front::compile_str(0, &make_src("PendingCmd::None")).unwrap();
    let out_explicit =
        aun_z80::compile_z80_with_options(&p_explicit, &[], CompileOptions::release()).unwrap();

    let p_wild = aun_front::compile_str(0, &make_src("_")).unwrap();
    let out_wild =
        aun_z80::compile_z80_with_options(&p_wild, &[], CompileOptions::release()).unwrap();

    assert_eq!(
        out_wild.asm_listing.matches("call heavy").count(),
        out_explicit.asm_listing.matches("call heavy").count(),
        "issue #754: wildcard `_ => {{}}` must prune the same unreachable arms as explicit variant:\nwild:\n{}\nexplicit:\n{}",
        out_wild.asm_listing,
        out_explicit.asm_listing
    );
    assert_eq!(
        out_wild.resident_bin.len(),
        out_explicit.resident_bin.len(),
        "issue #754: wildcard `_ => {{}}` binary size must match explicit variant"
    );
}

#[test]
fn issue771_runtime_stride_vshift_u8_and_u16_ldi_run_and_zero_guard() {
    let make_src = |inner: &str| {
        format!(
            r#"
        target t : z80 {{
            space MainRam @ 0x0100..0xFFFF;
            stack MainStack @ 0xFE00..0xFFFF;
        }}
        static mut BUF: [u8; 512] @ 0xC000;

        #[inline(never)]
        pub fn vshift(d0: u16, w: u8 in 1..=8, h: u8 in 2..=6, dir: i8) {{
            let mut d: u16 = d0;
            let stride: u16 = if dir < 0i8 {{ 80u16 }} else {{ 0u16 -% 80u16 }};
            for _r in 1u8..h {{
                let s: u16 = d +% stride;
                {inner}
                d = s;
            }}
        }}

        static mut OUT_UP: u8 = 0u8;
        static mut OUT_DOWN: u8 = 0u8;

        #[export("_main")]
        pub fn main() {{
            let mut i: u16 = 0u16;
            while i < 320u16 {{
                BUF[i] = (i as u8) +% 1u8;
                i = i +% 1u16;
            }}
            vshift(0u16, 4u8, 4u8, -1i8);
            OUT_UP = BUF[0] +% BUF[80] +% BUF[160] +% BUF[3];

            i = 0u16;
            while i < 320u16 {{
                BUF[i] = (i as u8) +% 1u8;
                i = i +% 1u16;
            }}
            vshift(240u16, 4u8, 4u8, 1i8);
            OUT_DOWN = BUF[240] +% BUF[160] +% BUF[80] +% BUF[243];
        }}
    "#
        )
    };
    let u8_inner = "for i in 0u8..w { BUF[d +% (i as u16)] = BUF[s +% (i as u16)]; }";
    let u16_inner = "let n: u16 = w as u16; for i in 0u16..n { BUF[d +% i] = BUF[s +% i]; }";

    for (label, inner) in [("u8", u8_inner), ("u16", u16_inner)] {
        for goal in [aun_ir::OptGoal::Size, aun_ir::OptGoal::Speed] {
            let mut prog = aun_front::compile_str(0, &make_src(inner)).unwrap();
            prog.opt_goal = goal;
            let mut opts = CompileOptions::release();
            opts.ram_base = 0xD000;
            let out = aun_z80::compile_z80_with_options(&prog, &[], opts).unwrap();

            let fn_asm = out
                .asm_listing
                .split("vshift:")
                .nth(1)
                .expect("vshift label")
                .split("\n_main:")
                .next()
                .unwrap();

            if goal == aun_ir::OptGoal::Size {
                assert!(
                    fn_asm.contains("ldir"),
                    "issue #771 ({label}, size): expected ldir:\n{fn_asm}"
                );
            } else {
                assert!(
                    fn_asm.contains("jp (iy)") && fn_asm.contains("ldi"),
                    "issue #771 ({label}, speed): expected computed-entry ldi run:\n{fn_asm}"
                );
                assert!(
                    fn_asm.contains("ld c, 0xFF") || fn_asm.contains("ld c, 255"),
                    "issue #771 ({label}, speed): expected ld c, 0xFF instead of push/pop bc in HL-cursor loop:\n{fn_asm}"
                );
            }
            assert!(
                !fn_asm.contains("ret z"),
                "issue #771 ({label}, {goal:?}): must not emit w==0 ret z guard:\n{fn_asm}"
            );

            // Execute on Z80 emulator and verify exact shift results for both up and down:
            // Initial BUF[i] = (i as u8) + 1.
            // Up (dir=-1, d0=0, w=4, h=4):
            //   row 0 <- row 1 (81..84), row 1 <- row 2 (161..164), row 2 <- row 3 (241..244).
            //   BUF[0]+BUF[80]+BUF[160]+BUF[3] = 81 + 161 + 241 + 84 (mod 256).
            // Down (dir=1, d0=240, w=4, h=4):
            //   row 3 <- row 2 (161..164), row 2 <- row 1 (81..84), row 1 <- row 0 (1..4).
            //   BUF[240]+BUF[160]+BUF[80]+BUF[243] = 161 + 81 + 1 + 164 (mod 256).
            let mut cpu = Z80::new();
            let mut hal = MockHal::default();
            cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
                .copy_from_slice(&out.resident_bin);
            cpu.call(&mut hal, out.symbols["__aun_startup_init"], 0, 100_000);
            let sp_before = cpu.sp;
            cpu.call(&mut hal, out.symbols["_main"], 0, 200_000);
            assert_eq!(
                cpu.sp, sp_before,
                "issue #771 ({label}, {goal:?}) stack imbalance"
            );
            let expected_up = 81u8.wrapping_add(161).wrapping_add(241).wrapping_add(84);
            let expected_down = 161u8.wrapping_add(81).wrapping_add(1).wrapping_add(164);
            assert_eq!(
                cpu.read8(out.symbols["OUT_UP"]),
                expected_up,
                "issue #771 ({label}, {goal:?}) up shift mismatch"
            );
            assert_eq!(
                cpu.read8(out.symbols["OUT_DOWN"]),
                expected_down,
                "issue #771 ({label}, {goal:?}) down shift mismatch"
            );
        }
    }
}

/// Issue #773: inclusive `for` ranges ending at the type's maximum (`0u8..=255u8`, `-128i8..=127i8`,
/// runtime `a..=b` with `b == 255u8`) must terminate after the exact trip count instead of wrapping
/// into an infinite loop, and must not cause enclosing loops to be treated as unreachable.
#[test]
fn issue773_inclusive_max_range_terminates_on_z80() {
    let src = r#"
        static mut BUF: [u8; 256];
        static mut COUNT: u16;
        static mut SIGNED_COUNT: u16;
        static mut RT_COUNT: u16;

        #[inline(never)]
        pub fn fill() {
            for i in 0u8..=255u8 {
                BUF[i] = i;
                COUNT = COUNT +% 1u16;
            }
        }

        #[inline(never)]
        pub fn count_signed() {
            for _i in (-127i8 -% 1i8)..=127i8 {
                SIGNED_COUNT = SIGNED_COUNT +% 1u16;
            }
        }

        #[inline(never)]
        pub fn count_rt(lo: u8, hi: u8) -> u16 {
            let mut n: u16 = 0u16;
            for _i in lo..=hi {
                n = n +% 1u16;
            }
            n
        }

        #[export("_main")]
        pub fn main() {
            COUNT = 0u16;
            SIGNED_COUNT = 0u16;
            for _outer in 0u8..2u8 {
                fill();
            }
            count_signed();
            RT_COUNT = count_rt(250u8, 255u8) +% count_rt(255u8, 255u8) +% count_rt(10u8, 5u8);
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front #773");
    for (mode, opts) in [
        ("debug", CompileOptions::default()),
        ("release", CompileOptions::release()),
    ] {
        let out = aun_z80::compile_z80_with_options(&prog, &[], opts)
            .unwrap_or_else(|e| panic!("compile_z80 #773 ({mode}): {e}"));
        let mut cpu = Z80::new();
        let mut hal = MockHal::default();
        cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
            .copy_from_slice(&out.resident_bin);
        cpu.call(&mut hal, out.symbols["__aun_startup_init"], 0, 100_000);
        let sp_before = cpu.sp;
        cpu.call(&mut hal, out.symbols["_main"], 0, 200_000);
        assert_eq!(cpu.sp, sp_before, "issue #773 ({mode}) stack imbalance");
        assert_eq!(
            cpu.read16(out.symbols["COUNT"]),
            512,
            "issue #773 ({mode}): 2 * 256 iterations expected:\n{}",
            out.asm_listing
        );
        assert_eq!(
            cpu.read8(out.symbols["BUF"]),
            0,
            "issue #773 ({mode}): BUF[0]"
        );
        assert_eq!(
            cpu.read8(out.symbols["BUF"] + 255),
            255,
            "issue #773 ({mode}): BUF[255]"
        );
        assert_eq!(
            cpu.read16(out.symbols["SIGNED_COUNT"]),
            256,
            "issue #773 ({mode}): -128i8..=127i8 expected 256:\n{}",
            out.asm_listing
        );
        assert_eq!(
            cpu.read16(out.symbols["RT_COUNT"]),
            7,
            "issue #773 ({mode}): runtime 6 + 1 + 0 expected 7:\n{}",
            out.asm_listing
        );
    }
}

/// Issue #775: IPRA / callee clobber summary must not let a caller keep `HL` live across a call
/// to a callee whose final codegen/peephole uses `H` or `L` as a scratch register.
#[test]
fn issue775_caller_does_not_keep_hl_live_across_callee_using_l_scratch() {
    let src = r#"
        target t : z80 {
            space MainRam @ 0x0100..0xBFFF;
            stack MainStack @ 0xBE00..0xBFFF;
        }

        struct S { a: u8, b: u8, c: u8, d: u8 }
        static mut G: S;

        struct Op { x: u8, y: u8, n: u8, dst: u16 }

        #[inline(never)]
        #[export("_init")]
        pub fn init(n: u8 in A, xy: u16 in DE) {
            G.a = (xy >> 8u16) as u8;
            G.b = xy as u8;
            G.c = n;
            io_out(0xF3u8, 0u8);
        }

        #[inline(never)]
        pub fn run(op: &Op) -> u16 {
            init(op.n, ((op.x as u16) << 8u16) | (op.y as u16));
            op.dst
        }

        static mut OP: Op = Op { x: 1u8, y: 2u8, n: 3u8, dst: 0x1234u16 };
        static mut OUT: u16 = 0u16;

        #[export("_main")]
        pub fn main() {
            OUT = run(&OP);
        }
    "#;
    for goal in [aun_ir::OptGoal::Size, aun_ir::OptGoal::Speed] {
        let mut prog = aun_front::compile_str(0, src).expect("front #775");
        prog.opt_goal = goal;
        let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
            .unwrap_or_else(|e| panic!("compile_z80 #775 ({goal:?}): {e}"));
        let mut cpu = Z80::new();
        let mut hal = MockHal::default();
        cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
            .copy_from_slice(&out.resident_bin);
        cpu.call(&mut hal, out.symbols["__aun_startup_init"], 0, 100_000);
        let sp_before = cpu.sp;
        cpu.call(&mut hal, out.symbols["_main"], 0, 100_000);
        assert_eq!(cpu.sp, sp_before, "issue #775 ({goal:?}) stack imbalance");
        assert_eq!(
            cpu.read16(out.symbols["OUT"]),
            0x1234,
            "issue #775 ({goal:?}): expected run(&OP) == 0x1234:\n{}",
            out.asm_listing
        );
    }
}

/// Issue #777: strided store loop into a fixed-address array (`GVRAM_B[g] = src[y]; g = g +% 80u16`)
/// must fold the array base `0xC000` once before the loop and keep the destination cursor and source
/// pointer in registers (zero `__aun_ram` round-trips inside the loop).
#[test]
fn issue777_strided_column_store_folds_base_and_keeps_cursors_in_regs() {
    let src = r#"
        target t : z80 {
            space MainRam @ 0x0100..0xBFFF;
            stack MainStack @ 0xBF80..0xBFFF;
            bank_group HighWindow @ 0xC000..0xFFFF {
                bank HighMainRam @ 0xC000..0xFFFF;
                bank VramB @ 0xC000..0xFFFF requires di;
                default HighMainRam;
                switch(to) {
                    HighMainRam => { io_out(0xF5, 0x00); }
                    VramB => { io_out(0xF4, 0x00); }
                }
            }
        }

        #[space(VramB)]
        static mut GVRAM_B: [u8; 16000] @ 0xC000;

        #[inline(never)]
        pub fn put_column(dst: u16, src: &[u8; 200], h: u8) {
            let mut g: u16 = dst;
            with bank(VramB) {
                for y in 0u8..h { GVRAM_B[g] = src[y]; g = g +% 80u16; }
            }
        }

        static mut BUF: [u8; 200];

        #[export("_main")]
        pub fn main() {
            for i in 0u8..4u8 {
                BUF[i] = 0x11u8 +% i;
            }
            put_column(3u16, &BUF, 4u8);
        }
    "#;
    for goal in [aun_ir::OptGoal::Size, aun_ir::OptGoal::Speed] {
        let mut prog = aun_front::compile_str(0, src).expect("front #777");
        prog.opt_goal = goal;
        let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
            .unwrap_or_else(|e| panic!("compile_z80 #777 ({goal:?}): {e}"));
        let fn_asm = out
            .asm_listing
            .split("put_column:")
            .nth(1)
            .expect("put_column")
            .split("\n_main:")
            .next()
            .unwrap();
        // Extract loop body (between `put_column_bb2:` and `djnz`).
        let loop_body = fn_asm
            .split("put_column_bb2:")
            .nth(1)
            .expect("put_column_bb2")
            .split("djnz ")
            .next()
            .unwrap();
        assert!(
            !loop_body.contains("__aun_ram"),
            "issue #777 ({goal:?}): loop body must not spill cursor to __aun_ram:\n{fn_asm}"
        );
        assert!(
            !loop_body.contains("0xC000"),
            "issue #777 ({goal:?}): loop body must not re-add base 0xC000 every iteration:\n{fn_asm}"
        );

        let mut cpu = Z80::new();
        let mut hal = MockHal::default();
        cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
            .copy_from_slice(&out.resident_bin);
        cpu.call(&mut hal, out.symbols["__aun_startup_init"], 0, 100_000);
        let sp_before = cpu.sp;
        cpu.call(&mut hal, out.symbols["_main"], 0, 100_000);
        assert_eq!(cpu.sp, sp_before, "issue #777 ({goal:?}) stack imbalance");
        for row in 0u16..4u16 {
            assert_eq!(
                cpu.read8(0xC000 + 3 + row * 80),
                0x11 + row as u8,
                "issue #777 ({goal:?}): row {row} mismatch"
            );
        }
    }
}

/// Issue #779: inner loop with three `u8` accumulators (`b`, `r`, `g`) must keep all three
/// accumulators in registers (not `__aun_ram`) and load `(ix + 0)` once per iteration instead of 3x.
#[test]
fn issue779_three_u8_accumulators_and_single_token_load() {
    let src = r#"
        target t : z80 {
            space MainRam @ 0x0100..0xBFFF;
            stack MainStack @ 0xBF80..0xBFFF;
        }

        static mut OUT_B: [u8; 44];
        static mut OUT_R: [u8; 44];
        static mut OUT_G: [u8; 44];

        #[inline(never)]
        pub fn split_planes(line: &[u8; 176], cols: u8) {
            let mut k: u8 = 0u8;
            for c in 0u8..cols {
                let mut b: u8 = 0u8;
                let mut r: u8 = 0u8;
                let mut g: u8 = 0u8;
                for _q in 0u8..4u8 {
                    let t: u8 = line[k];
                    b = (b << 2u8) | (t >> 4u8);
                    r = (r << 2u8) | ((t >> 2u8) & 0x03u8);
                    g = (g << 2u8) | (t & 0x03u8);
                    k = k +% 1u8;
                }
                OUT_B[c] = b;
                OUT_R[c] = r;
                OUT_G[c] = g;
            }
        }

        static mut LINE: [u8; 176];

        #[export("_main")]
        pub fn main() {
            // 4 tokens for col 0:
            //   t0 = 0b10_01_11 = 0x27 -> b=10, r=01, g=11
            //   t1 = 0b01_11_00 = 0x1C -> b=01, r=11, g=00
            //   t2 = 0b11_00_10 = 0x32 -> b=11, r=00, g=10
            //   t3 = 0b00_10_01 = 0x09 -> b=00, r=10, g=01
            // Result col 0:
            //   b = 0b10_01_11_00 = 0x9C
            //   r = 0b01_11_00_10 = 0x72
            //   g = 0b11_00_10_01 = 0xC9
            LINE[0] = 0x27u8;
            LINE[1] = 0x1Cu8;
            LINE[2] = 0x32u8;
            LINE[3] = 0x09u8;
            LINE[4] = 0x3Fu8;
            LINE[5] = 0x00u8;
            LINE[6] = 0x3Fu8;
            LINE[7] = 0x00u8;
            split_planes(&LINE, 2u8);
        }
    "#;
    for goal in [aun_ir::OptGoal::Size, aun_ir::OptGoal::Speed] {
        let mut prog = aun_front::compile_str(0, src).expect("front #779");
        prog.opt_goal = goal;
        let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
            .unwrap_or_else(|e| panic!("compile_z80 #779 ({goal:?}): {e}"));
        let fn_asm = out
            .asm_listing
            .split("split_planes:")
            .nth(1)
            .expect("split_planes")
            .split("\n_main:")
            .next()
            .unwrap();
        let inner_body = fn_asm
            .split("split_planes_bb6:")
            .nth(1)
            .expect("split_planes_bb6")
            .split("djnz split_planes_bb6")
            .next()
            .expect("djnz split_planes_bb6");
        assert!(
            !inner_body.contains("__aun_ram"),
            "issue #779 ({goal:?}): inner loop must not access __aun_ram:\n{inner_body}"
        );
        let token_loads = inner_body.matches("(ix + 0)").count()
            + inner_body.matches("(de)").count()
            + inner_body.matches("(hl)").count();
        assert_eq!(
            token_loads, 1,
            "issue #779 ({goal:?}): inner loop must load token only once:\n{inner_body}"
        );

        let mut cpu = Z80::new();
        let mut hal = MockHal::default();
        cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
            .copy_from_slice(&out.resident_bin);
        cpu.call(&mut hal, out.symbols["__aun_startup_init"], 0, 100_000);
        let sp_before = cpu.sp;
        cpu.call(&mut hal, out.symbols["_main"], 0, 100_000);
        assert_eq!(cpu.sp, sp_before, "issue #779 ({goal:?}) stack imbalance");
        assert_eq!(cpu.read8(out.symbols["OUT_B"]), 0x9C, "OUT_B[0]");
        assert_eq!(cpu.read8(out.symbols["OUT_R"]), 0x72, "OUT_R[0]");
        assert_eq!(cpu.read8(out.symbols["OUT_G"]), 0xC9, "OUT_G[0]");
        assert_eq!(cpu.read8(out.symbols["OUT_B"] + 1), 0xCC, "OUT_B[1]");
        assert_eq!(cpu.read8(out.symbols["OUT_R"] + 1), 0xCC, "OUT_R[1]");
        assert_eq!(cpu.read8(out.symbols["OUT_G"] + 1), 0xCC, "OUT_G[1]");
    }
}

/// Issue #778: When code and RAM share the same space (`MainRam`), each `#[swap_boundary]`
/// state packs its own state-scoped `static mut` buffers and boundary-local Uchiguri function
/// frames downward from its own overlay window ceiling instead of inflating Resident `__aun_ram`.
#[test]
fn z80_e2e_issue778_per_boundary_ram_and_local_frame_packing() {
    let src = r#"
        target t : z80 {
            space MainRam @ 0x0100..0x3FFF;
            stack MainStack @ 0x3F00..0x3FFF;
            on_swap(ops: &const [LoadOp]) => swap_hook(ops);
        }

        static mut LAST_LOAD_ID: u8 = 0xFFu8;
        static mut OUT_SYS: u8 = 0u8;
        static mut OUT_ST1: u8 = 0u8;
        static mut OUT_SYS2: u8 = 0u8;

        fn swap_hook(ops: &const [LoadOp]) {
            for i in 0u8..(ops.len() as u8) {
                LAST_LOAD_ID = ops[i].blob_id;
            }
        }

        machine Game {
            #[swap_boundary]
            state Play {
                #[zero_on_enter]
                static mut PLAY_BUF: [u8; 64];

                #[swap_boundary]
                state System {
                    #[zero_on_enter]
                    static mut R2P_LINE: [u8; 176];
                };

                #[swap_boundary]
                state Stage1;

                initial System;
            }

            transitions {
                Play::System -> Play::Stage1;
                Play::Stage1 -> Play::System;
            }

            on Play {
                fn bump_play(&mut self, v: u8) -> u8 {
                    PLAY_BUF[0] = PLAY_BUF[0] +% v;
                    PLAY_BUF[63] = PLAY_BUF[63] +% 1u8;
                    PLAY_BUF[0] +% PLAY_BUF[63]
                }
            }

            on Play::System {
                fn tick(&mut self, seed: u8) {
                    let mut scratch: [u8; 128] = [0u8; 128];
                    let mut acc: u8 = R2P_LINE[0] +% R2P_LINE[175];
                    for i in 0u8..16u8 {
                        R2P_LINE[i] = seed +% i;
                        scratch[i] = R2P_LINE[i] +% 1u8;
                    }
                    acc = acc +% scratch[0] +% scratch[15];
                    acc = acc +% self.bump_play(10u8);
                    if seed == 5u8 {
                        OUT_SYS = acc;
                    } else {
                        OUT_SYS2 = acc;
                    }
                    transit Play::Stage1;
                }
            }

            on Play::Stage1 {
                fn tick(&mut self, seed: u8) {
                    OUT_ST1 = self.bump_play(seed);
                    transit Play::System;
                }
            }

            initial Play;
        }

        static mut G: Game = Game::new();

        #[export("_main")]
        pub fn main() {
            G = Game::new();
            G.tick(5u8);
            G.tick(7u8);
            G.tick(3u8);
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front #778");
    let opts = CompileOptions {
        code_origin: 0x0100,
        auto_ram_base: true,
        ..CompileOptions::release()
    };
    let out = aun_z80::compile_z80_with_external_asms(&prog, &[], opts).expect("z80 #778");

    let rep = &out.memory_report;
    let res_ram_base = rep.ram_base;
    let play_ov = rep
        .overlays
        .iter()
        .find(|o| o.state_name.ends_with("::Play"))
        .expect("Play overlay");
    let sys_ov = rep
        .overlays
        .iter()
        .find(|o| o.state_name.ends_with("::System"))
        .expect("System overlay");
    let st1_ov = rep
        .overlays
        .iter()
        .find(|o| o.state_name.ends_with("::Stage1"))
        .expect("Stage1 overlay");

    // 1. Resident RAM must stay small (excludes Play's 64B and System's 176B + 128B).
    assert!(
        rep.ram_bytes < 128,
        "issue #778: Resident RAM ({}B) must exclude boundary state buffers & frames",
        rep.ram_bytes
    );
    // 2. Play::PLAY_BUF sits below Resident ram_base; Play::System::R2P_LINE sits below PLAY_BUF.
    let play_buf_addr = out
        .symbols
        .iter()
        .find(|(k, _)| k.ends_with("PLAY_BUF"))
        .map(|(_, &v)| v)
        .expect("PLAY_BUF sym");
    let r2p_addr = out
        .symbols
        .iter()
        .find(|(k, _)| k.ends_with("R2P_LINE"))
        .map(|(_, &v)| v)
        .expect("R2P_LINE sym");
    assert!(
        play_buf_addr < res_ram_base,
        "issue #778: PLAY_BUF (0x{play_buf_addr:04X}) must sit below Resident ram_base (0x{res_ram_base:04X})"
    );
    assert!(
        r2p_addr < play_buf_addr,
        "issue #778: R2P_LINE (0x{r2p_addr:04X}) must sit below parent PLAY_BUF (0x{play_buf_addr:04X})"
    );
    // 3. Sibling Stage1's overlay window limit must NOT be shrunk by System's 176B + 128B RAM.
    assert!(
        st1_ov.limit >= sys_ov.limit.saturating_add(280),
        "issue #778: Stage1 limit (0x{:04X}) must exceed System limit (0x{:04X}) by >= 280B (Play limit 0x{:04X}, res_ram_base 0x{res_ram_base:04X})",
        st1_ov.limit,
        sys_ov.limit,
        play_ov.limit
    );

    // 4. Execute on Z80 VM: verify System -> Stage1 -> System round-trip, #[zero_on_enter]
    //    zeroing R2P_LINE on re-entry into System, local 128B scratch, and PLAY_BUF persistence.
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    let find_ov = |suffix: &str| {
        out.overlays
            .iter()
            .find(|o| o.state_name == suffix || o.state_name.ends_with(&format!("::{suffix}")))
            .expect(suffix)
    };
    let ov_play = find_ov("Play");
    let ov_sys = find_ov("System");
    let ov_st1 = find_ov("Stage1");
    cpu.ram[ov_play.origin as usize..ov_play.origin as usize + ov_play.bin.len()]
        .copy_from_slice(&ov_play.bin);
    cpu.ram[ov_sys.origin as usize..ov_sys.origin as usize + ov_sys.bin.len()]
        .copy_from_slice(&ov_sys.bin);
    cpu.call(&mut hal, out.symbols["__aun_startup_init"], 0, 100_000);
    cpu.write8(play_buf_addr, 0);
    cpu.write8(play_buf_addr + 63, 0);
    cpu.write8(r2p_addr, 0);
    cpu.write8(r2p_addr + 175, 0);

    let last_id_addr = out.symbols["LAST_LOAD_ID"];
    let mut prev_id = cpu.read8(last_id_addr);
    cpu.sp = 0x3FF0;
    let sp0 = cpu.sp;
    cpu.push16(0xFFFF);
    cpu.write8(0xFFFF, 0x76);
    cpu.pc = out.symbols["_main"];
    cpu.halted = false;
    while !cpu.halted {
        assert!(cpu.steps < 300_000, "Z80 step timeout");
        cpu.step(&mut hal);
        let cur_id = cpu.read8(last_id_addr);
        if cur_id != prev_id {
            prev_id = cur_id;
            if cur_id == ov_st1.id {
                cpu.ram[ov_st1.origin as usize..ov_st1.origin as usize + ov_st1.bin.len()]
                    .copy_from_slice(&ov_st1.bin);
            } else if cur_id == ov_sys.id {
                cpu.ram[ov_sys.origin as usize..ov_sys.origin as usize + ov_sys.bin.len()]
                    .copy_from_slice(&ov_sys.bin);
                // Dirty R2P_LINE before #[zero_on_enter] runs to prove re-entry zeroes it!
                cpu.write8(r2p_addr, 0xEE);
                cpu.write8(r2p_addr + 175, 0xDD);
            }
        }
    }
    assert_eq!(cpu.sp, sp0, "issue #778 stack imbalance");
    // 1st tick (System, seed=5): scratch[0]=6, scratch[15]=21, bump_play(10)=10+1=11 -> 38.
    assert_eq!(cpu.read8(out.symbols["OUT_SYS"]), 38, "OUT_SYS mismatch");
    // 2nd tick (Stage1, seed=7): PLAY_BUF[0]=10+7=17, PLAY_BUF[63]=2 -> 19.
    assert_eq!(cpu.read8(out.symbols["OUT_ST1"]), 19, "OUT_ST1 mismatch");
    // 3rd tick (System re-entered, seed=3): R2P_LINE zeroed by #[zero_on_enter] (0+0),
    // scratch[0]=4, scratch[15]=19, bump_play(10)=(17+10)+(2+1)=30 -> 53.
    assert_eq!(
        cpu.read8(out.symbols["OUT_SYS2"]),
        53,
        "OUT_SYS2 mismatch (#[zero_on_enter] on re-entry)"
    );
}

/// Issue #780: Outer loop with two induction variables (`c` steps by 1, `k` steps by 4 through
/// an inner 4-trip loop) must keep `c` and `k` in distinct slots after hoisting `k += 4`.
#[test]
fn issue780_two_iv_loop_k_and_c_stay_distinct() {
    let src = r#"
        target t : z80 {
            space MainRam @ 0x0100..0x3FFF;
            stack MainStack @ 0x3F00..0x3FFF;
            on_swap(ops: &const [LoadOp]) => swap_hook(ops);
        }

        static mut LAST_OP: u8 = 0xFFu8;
        static mut OUT_B: [u8; 4] = [0u8; 4];
        static mut OUT_R: [u8; 4] = [0u8; 4];
        static mut OUT_G: [u8; 4] = [0u8; 4];

        fn swap_hook(ops: &const [LoadOp]) {
            for i in 0u8..(ops.len() as u8) {
                LAST_OP = ops[i].blob_id;
            }
        }

        #[inline(never)]
        fn gvram_put_row(plane: u8, _dst: u16, src: &[u8], cols: u8) {
            for i in 0u8..cols {
                if plane == 0u8 {
                    OUT_B[i] = src[i];
                } else if plane == 1u8 {
                    OUT_R[i] = src[i];
                } else {
                    OUT_G[i] = src[i];
                }
            }
        }

        #[inline]
        fn r2p_swap_pixels(t: u8) -> u8 {
            ((t & 0x2Au8) >> 1u8) | ((t & 0x15u8) << 1u8)
        }

        #[inline(never)]
        #[specialize(swap)]
        fn r2p_put_line(dst: u16, line: &[u8; 176], rows: &mut [u8; 132], cols: u8, swap: bool) {
            let mut k: u8 = 0u8;
            for c in 0u8..cols {
                let mut b: u8 = 0u8;
                let mut r: u8 = 0u8;
                let mut gr: u8 = 0u8;
                for _q in 0u8..4u8 {
                    let t: u8 = if swap { r2p_swap_pixels(line[k]) } else { line[k] };
                    b = (b << 2u8) | (t >> 4u8);
                    r = (r << 2u8) | ((t >> 2u8) & 0x03u8);
                    gr = (gr << 2u8) | (t & 0x03u8);
                    k = k +% 1u8;
                }
                rows[c] = b;
                rows[c +% 44u8] = r;
                rows[c +% 88u8] = gr;
            }
            gvram_put_row(0u8, dst, &rows[0u8..44u8], cols);
            gvram_put_row(1u8, dst, &rows[44u8..88u8], cols);
            gvram_put_row(2u8, dst, &rows[88u8..132u8], cols);
        }

        machine Game {
            #[swap_boundary]
            state System;
            #[swap_boundary]
            state Other;
            transitions { System -> Other; Other -> System; }
            on System {
                fn run(&mut self) {
                    let mut line: [u8; 176] = [0u8; 176];
                    let mut rows: [u8; 132] = [0u8; 132];
                    line[0] = 0x27u8;
                    line[1] = 0x1Cu8;
                    line[2] = 0x32u8;
                    line[3] = 0x09u8;
                    line[4] = 0x3Fu8;
                    line[5] = 0x00u8;
                    line[6] = 0x3Fu8;
                    line[7] = 0x00u8;
                    line[8] = 0x15u8;
                    line[9] = 0x2Au8;
                    line[10] = 0x15u8;
                    line[11] = 0x2Au8;
                    r2p_put_line(0u16, &line, &mut rows, 3u8, false);
                }
            }
            on Other {
                fn run(&mut self) {}
            }
            initial System;
        }

        static mut G: Game = Game::new();

        #[export("_main")]
        pub fn main() {
            G = Game::new();
            G.run();
        }
    "#;
    let mut prog = aun_front::compile_str(0, src).expect("front #780");
    prog.opt_goal = aun_ir::OptGoal::Size;
    let opts = CompileOptions {
        code_origin: 0x0100,
        auto_ram_base: true,
        ..CompileOptions::release()
    };
    let out = aun_z80::compile_z80_with_external_asms(&prog, &[], opts).expect("z80 #780");
    let ov_sys = out
        .overlays
        .iter()
        .find(|o| o.state_name == "System" || o.state_name.ends_with("::System"))
        .expect("System overlay");

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.ram[ov_sys.origin as usize..ov_sys.origin as usize + ov_sys.bin.len()]
        .copy_from_slice(&ov_sys.bin);
    cpu.call(&mut hal, out.symbols["__aun_startup_init"], 0, 100_000);
    let sp0 = cpu.sp;
    cpu.call(&mut hal, out.symbols["_main"], 0, 200_000);
    assert_eq!(cpu.sp, sp0, "issue #780 stack imbalance");
    let ob = out.symbols["OUT_B"];
    let or = out.symbols["OUT_R"];
    let og = out.symbols["OUT_G"];
    assert_eq!(
        (cpu.read8(ob), cpu.read8(or), cpu.read8(og)),
        (0x9C, 0x72, 0xC9),
        "issue #780 col 0 mismatch:\n{}",
        ov_sys.asm_listing
    );
    assert_eq!(
        (cpu.read8(ob + 1), cpu.read8(or + 1), cpu.read8(og + 1)),
        (0xCC, 0xCC, 0xCC),
        "issue #780 col 1 mismatch:\n{}",
        ov_sys.asm_listing
    );
    assert_eq!(
        (cpu.read8(ob + 2), cpu.read8(or + 2), cpu.read8(og + 2)),
        (0x66, 0x66, 0x66),
        "issue #780 col 2 mismatch:\n{}",
        ov_sys.asm_listing
    );
    assert!(
        (ov_sys.asm_listing.contains("(ix + 44)") && ov_sys.asm_listing.contains("(ix + 88)"))
            || (ov_sys.asm_listing.contains("(iy + 44)")
                && ov_sys.asm_listing.contains("(iy + 88)")),
        "issue #784: expected rows[c+44]/rows[c+88] to use (ix/iy + 44)/(ix/iy + 88):\n{}",
        ov_sys.asm_listing
    );
    assert!(
        ov_sys.asm_listing.contains("ld a, (hl)") && ov_sys.asm_listing.contains("rl d"),
        "issue #784: expected hl cursor and carry-rotated bit deinterleave:\n{}",
        ov_sys.asm_listing
    );
}
