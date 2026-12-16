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
        assert!(!compile(&other).asm_listing.contains("ldir"), "{other}");
    }
}
