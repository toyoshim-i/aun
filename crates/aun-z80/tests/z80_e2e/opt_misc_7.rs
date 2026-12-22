use super::*;

#[test]
fn issue862_1d_ldir_reuses_post_hl_de_and_drops_redundant_zero_guard() {
    let src = r#"
        static mut SRC_BUF: [u8; 32];
        static mut DST_BUF: [u8; 32];
        const CODES: [u8; 3] = [3u8, 2u8, 0u8];

        #[inline(never)]
        fn decode_runs(src0: u16, dst0: u16, codes: &const [u8]) -> u16 {
            let mut src: u16 = src0;
            let mut dst: u16 = dst0;
            let mut k: u8 = 0u8;
            while (k as u16) < (codes.len() as u16) {
                let cnt: u8 = codes[k as u16] & 0x0Fu8;
                if cnt == 0u8 {
                    break;
                }
                for i in 0u8..cnt {
                    unsafe {
                        mem_write_u8(dst +% (i as u16), mem_read_u8(src +% (i as u16)));
                    }
                }
                src = src +% (cnt as u16);
                dst = dst +% (cnt as u16);
                k = k +% 1u8;
            }
            dst
        }

        pub fn main() -> u8 {
            for i in 0u8..8u8 {
                SRC_BUF[i as u16] = i +% 10u8;
            }
            let _end: u16 = decode_runs(&SRC_BUF[0] as u16, &DST_BUF[0] as u16, &CODES);
            if DST_BUF[0] == 10u8 && DST_BUF[4] == 14u8 && DST_BUF[5] == 0u8 {
                1u8
            } else {
                0u8
            }
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front #862");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("compile #862");
    let dec_asm = out
        .asm_listing
        .split("\ndecode_runs:")
        .nth(1)
        .unwrap_or("")
        .split("\n\n")
        .next()
        .unwrap_or("");
    assert!(
        dec_asm.contains("\n    ldir\n"),
        "issue #862: decode_runs must lower to ldir:\n{dec_asm}"
    );
    // After `ldir`, `src += cnt` and `dst += cnt` must reuse post-`ldir` HL/DE without `add hl, de`.
    let after_ldir = dec_asm.split("\n    ldir\n").nth(1).unwrap_or("");
    assert!(
        !after_ldir.contains("add hl, de"),
        "issue #862: post-ldir ptr advances must reuse HL/DE instead of recomputing `add hl, de`:\n{dec_asm}"
    );
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["__aun_start"], 0, 100_000);
    assert_eq!(cpu.a, 1, "issue #862: Z80 VM execution must return 1");
}
