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
