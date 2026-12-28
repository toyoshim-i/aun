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
