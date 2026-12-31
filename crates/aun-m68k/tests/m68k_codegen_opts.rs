mod support;

use aun_m68k::{CompileOptions, compile_m68k};
use support::m68k_vm::{M68kVm, StopReason};

#[test]
fn m68k_e2e_u16_loop_index_preserves_32bit_global_address() {
    // Regression for #1006: `aun-ir::loop_opt::bias_global_array_index_slots` must use
    // `pointer_bytes` (u32 on m68k) instead of hardcoding u16 when biasing a global array
    // base pointer into a loop-carried pointer slot.
    let src = r#"
        target x68000 : m68k {
            space Ram @ 0x000000..0x1FFFFF;
            stack UserStack @ 0x000000..0x003FFF;
        }

        static mut NIBBLE_BUF: [u8; 400] = [0u8; 400];
        static mut SRC_BUF: [u8; 256] = [0u8; 256];

        #[inline(never)]
        fn encode_sector(src: &[u8; 256]) {
            let mut out_idx: u16 = 0u16;
            let mut i: u16 = 0u16;
            while i < 256u16 {
                NIBBLE_BUF[out_idx] = src[i] ^ 0x5Au8;
                out_idx = out_idx +% 1u16;
                i = i +% 1u16;
            }
        }

        #[inline(never)]
        fn fill_tail(seed: u8) {
            let mut idx: u16 = 256u16;
            let mut cnt: u8 = 32u8;
            while cnt > 0u8 {
                NIBBLE_BUF[idx] = seed +% cnt;
                idx = idx +% 1u16;
                cnt = cnt -% 1u8;
            }
        }

        pub fn main() -> u16 {
            let mut i: u16 = 0u16;
            while i < 256u16 {
                SRC_BUF[i] = (i & 0xFFu16) as u8;
                i = i +% 1u16;
            }
            encode_sector(&SRC_BUF);
            fill_tail(0x10u8);

            let mut j: u16 = 0u16;
            while j < 256u16 {
                let expected: u8 = ((j & 0xFFu16) as u8) ^ 0x5Au8;
                if NIBBLE_BUF[j] != expected {
                    return 1u16 +% j;
                }
                j = j +% 1u16;
            }
            let mut k: u16 = 0u16;
            while k < 32u16 {
                let expected: u8 = 0x10u8 +% (32u8 -% (k as u8));
                if NIBBLE_BUF[256u16 +% k] != expected {
                    return 300u16 +% k;
                }
                k = k +% 1u16;
            }
            0u16
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front-end compile #1006");
    let mut opts = CompileOptions::release();
    opts.x68k_exec = true;
    opts.code_origin = 0;
    let out = compile_m68k(&prog, opts).expect("compile #1006");

    let enc_start = out.asm_listing.find("__fn_encode_sector:").unwrap();
    let enc_end = out.asm_listing.find("__fn_fill_tail:").unwrap();
    let enc_asm = &out.asm_listing[enc_start..enc_end];
    assert!(
        enc_asm.contains("addq.l #1,") || enc_asm.contains(")+"),
        "expected 32-bit pointer increment in encode_sector:\n{enc_asm}"
    );

    let x = out.x68k_x.as_ref().expect("x68k_x");
    // Load well above 0xFFFF so any 16-bit pointer truncation immediately corrupts RAM / faults.
    for load_base in [0x0001_0000u32, 0x0007_0000u32] {
        let mut vm = M68kVm::new();
        vm.load_x68k_x(x, load_base).expect("load #1006 .X");
        assert_eq!(
            vm.run(2_000_000),
            StopReason::DosExit(0),
            "#1006 relocated execution failed at load_base=0x{load_base:08X}:\n{enc_asm}"
        );
    }
}

#[test]
fn m68k_e2e_folded_field_addr_nested_struct_and_method_call() {
    // Regression for #1005: folded `FieldAddr` values passed as arguments across calls or
    // chained past 8 hops must materialize cleanly without panicking in `val_addr`.
    let src = r#"
        target x68000 : m68k {
            space Ram @ 0x000000..0x1FFFFF;
            stack UserStack @ 0x000000..0x003FFF;
        }

        struct L0 { v: u8 }
        struct L1 { pad: u8, n: L0 }
        struct L2 { pad: u8, n: L1 }
        struct L3 { pad: u8, n: L2 }
        struct L4 { pad: u8, n: L3 }
        struct L5 { pad: u8, n: L4 }
        struct L6 { pad: u8, n: L5 }
        struct L7 { pad: u8, n: L6 }
        struct L8 { pad: u8, n: L7 }
        struct L9 { pad: u8, n: L8 }

        struct DiskCtrl {
            latch: u8,
            track: u8,
            deep: L9,
        }

        struct Mmu {
            ram: [u8; 64],
            disk: DiskCtrl,
            page: u8,
        }

        static mut MMU: Mmu = Mmu {
            ram: [0u8; 64],
            disk: DiskCtrl {
                latch: 0u8,
                track: 0u8,
                deep: L9 { pad: 0u8, n: L8 { pad: 0u8, n: L7 { pad: 0u8, n: L6 { pad: 0u8,
                    n: L5 { pad: 0u8, n: L4 { pad: 0u8, n: L3 { pad: 0u8, n: L2 { pad: 0u8,
                    n: L1 { pad: 0u8, n: L0 { v: 0u8 } } } } } } } } } },
            },
            page: 0u8,
        };

        #[inline(never)]
        fn disk_io(d: &mut DiskCtrl, op: u8, val: u8) -> u8 {
            if op == 0u8 {
                d.latch = val;
                d.deep.n.n.n.n.n.n.n.n.n.v = val +% 1u8;
                d.track = d.track +% 1u8;
                return d.latch;
            }
            d.latch ^ d.deep.n.n.n.n.n.n.n.n.n.v
        }

        #[inline(never)]
        fn mmu_dispatch(m: &mut Mmu, addr: u16, val: u8, write: bool) -> u8 {
            if addr < 64u16 {
                if write {
                    m.ram[addr] = val;
                    return 0u8;
                }
                return m.ram[addr];
            }
            if addr == 0xC0E0u16 {
                m.page = val;
                let r: u8 = disk_io(&mut m.disk, 0u8, val);
                return r +% m.disk.deep.n.n.n.n.n.n.n.n.n.v;
            }
            // Tail-call forwarding a folded nested field pointer `&mut m.disk`.
            disk_io(&mut m.disk, 1u8, val)
        }

        pub fn main() -> u16 {
            let _ = mmu_dispatch(&mut MMU, 10u16, 0x42u8, true);
            if mmu_dispatch(&mut MMU, 10u16, 0u8, false) != 0x42u8 {
                return 1u16;
            }
            // latch = 0x20, deep.v = 0x21 -> returns 0x41
            if mmu_dispatch(&mut MMU, 0xC0E0u16, 0x20u8, true) != 0x41u8 {
                return 2u16;
            }
            // 0x20 ^ 0x21 = 0x01
            if mmu_dispatch(&mut MMU, 0xC0ECu16, 0u8, false) != 0x01u8 {
                return 3u16;
            }
            if MMU.disk.track != 1u8 || MMU.page != 0x20u8 {
                return 4u16;
            }
            0u16
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front-end compile #1005");
    for release in [false, true] {
        let mut opts = if release {
            CompileOptions::release()
        } else {
            CompileOptions::debug()
        };
        opts.x68k_exec = true;
        opts.code_origin = 0;
        let out = compile_m68k(&prog, opts).expect("compile #1005");
        let x = out.x68k_x.as_ref().expect("x68k_x");
        let mut vm = M68kVm::new();
        vm.load_x68k_x(x, 0x0003_0000).expect("load #1005 .X");
        assert_eq!(
            vm.run(500_000),
            StopReason::DosExit(0),
            "#1005 execution failed (release={release})"
        );
    }
}

#[test]
fn m68k_e2e_moveq_zext_narrow_alu_and_mmio_remat() {
    // Covers #996 (clr.l dN -> moveq #0, dN), #997 (zext without shuffle/pingpong),
    // #998 (narrow byte/word ALU without dead moveq #0), and #999 (const MMIO pointer remat).
    let src = r#"
        target md_board : m68k {
            space Rom @ 0x000000..0x03FFFF;
            space Ram @ 0xFF0000..0xFFF7FF;
            stack Ssp @ 0xFFF800..0xFFFFFE;
        }

        static mut SCRATCH: [u8; 16] @ 0xFF0500;
        static mut OUT16: [u16; 8] @ 0xFF0520;
        static mut OUT32: [u32; 4] @ 0xFF0540;

        #[inline(never)]
        fn fetch_u8(p: &u8) -> u8 {
            *p
        }

        #[inline(never)]
        fn fetch_u16_le(lo: &u8, hi: &u8) -> u16 {
            let l: u16 = fetch_u8(lo) as u16;
            let h: u16 = fetch_u8(hi) as u16;
            l | (h << 8u16)
        }

        #[inline(never)]
        fn narrow_alu(a: u8, b: u8) -> u8 {
            let s: u8 = a +% b;
            let x: u8 = s ^ 0x5Au8;
            x & 0x7Fu8
        }

        #[inline(never)]
        fn write_mmio_const(v: u16) {
            unsafe {
                mem_write_u16(0x00C00000u32, v);
            }
        }

        #[inline(never)]
        fn zero_and_sum(n: u16) -> u32 {
            let mut acc: u32 = 0u32;
            let mut i: u16 = 0u16;
            while i < n {
                acc = acc +% (i as u32);
                i = i +% 1u16;
            }
            acc
        }

        pub fn main() {
            SCRATCH[0] = 0xFEu8;
            SCRATCH[1] = 0x81u8;
            OUT16[0] = fetch_u16_le(&SCRATCH[0], &SCRATCH[1]); // 0x81FE
            OUT16[1] = narrow_alu(0xF0u8, 0x25u8) as u16;      // ((0x15)^0x5A)&0x7F = 0x4F
            write_mmio_const(0xCAFEu16);
            OUT32[0] = zero_and_sum(10u16);                    // 45
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front-end compile #996-#999");
    let mut opts = CompileOptions::release();
    opts.md_header = Some(aun_link::MdHeaderConfig::new("AUN M68K OPTS"));
    let out = compile_m68k(&prog, opts).expect("compile #996-#999");

    // #996: no `clr.l dN` anywhere in generated assembly.
    for reg in ["d0", "d1", "d2", "d3", "d4", "d5", "d6", "d7"] {
        assert!(
            !out.asm_listing.contains(&format!("clr.l {reg}")),
            "#996 unexpected clr.l {reg} in listing:\n{}",
            out.asm_listing
        );
    }

    // #997: fetch_u16_le should not emit redundant `andi.l #$000000FF` on zext'd return.
    let f16_start = out.asm_listing.find("__fn_fetch_u16_le:").unwrap();
    let f16_end = out.asm_listing.find("__fn_narrow_alu:").unwrap();
    let f16_asm = &out.asm_listing[f16_start..f16_end];
    assert!(
        !f16_asm.contains("andi.l #$000000FF"),
        "#997 redundant andi.l #$FF in fetch_u16_le:\n{f16_asm}"
    );

    // #998: narrow_alu should not waste `moveq #0` before pure `.b` ALU ops (only the ABI
    // return zero-extension `moveq #0, d0` is needed).
    let na_start = out.asm_listing.find("__fn_narrow_alu:").unwrap();
    let na_end = out.asm_listing.find("__fn_write_mmio_const:").unwrap();
    let na_asm = &out.asm_listing[na_start..na_end];
    assert!(
        !na_asm.contains("moveq #0, d2"),
        "#998 dead moveq #0, d2 before narrow ALU in narrow_alu:\n{na_asm}"
    );

    // #999: write_mmio_const loads #$00C00000 directly into aN without spilling to -N(a5).
    let mmio_start = out.asm_listing.find("__fn_write_mmio_const:").unwrap();
    let mmio_end = out.asm_listing.find("__fn_zero_and_sum:").unwrap();
    let mmio_asm = &out.asm_listing[mmio_start..mmio_end];
    assert!(
        mmio_asm.contains("movea.l #$00C00000") && !mmio_asm.contains("(a5)"),
        "#999 expected direct MMIO remat without a5 spill:\n{mmio_asm}"
    );

    let md = out.md_rom.as_ref().expect("md_rom");
    let mut vm = M68kVm::new();
    vm.load_rom(md).expect("load rom");
    assert!(matches!(vm.run(200_000), StopReason::HaltLoop(_)));
    assert_eq!(vm.read16(0xFF0520), 0x81FE);
    assert_eq!(vm.read16(0xFF0522), 0x004F);
    assert_eq!(vm.read32(0xFF0540), 45);
    assert!(
        vm.vdp_writes
            .iter()
            .any(|&(a, v, sz)| a == 0x00C00000 && v == 0xCAFE && sz == 2)
    );
}

#[test]
fn m68k_e2e_regalloc_bits_indexed_rmw_movem_and_tail_call() {
    // Covers #1000 (cross-block d3..d7), #1001 (tst+bmi/bpl & btst #k),
    // #1002 (indexed d8(An, dM.l/w) including u16 >= 0x8000!),
    // #1003 (memory RMW addq/subq/bset/bclr/bchg/ori & mem-to-mem move),
    // #1004 (movem.l for >= 3 saved regs & tail-call bra).
    let src = r#"
        target x68000 : m68k {
            space Ram @ 0x000000..0x1FFFFF;
            stack UserStack @ 0x000000..0x003FFF;
        }

        struct Dev {
            flags: u8,
            flags_clr: u8,
            flags_xor: u8,
            flags_or: u8,
            src_b: u8,
            dst_b: u8,
            count: u16,
            src_w: u16,
            dst_w: u16,
            cycles: u32,
            ram: [u8; 33000],
        }

        static mut DEV: Dev = Dev {
            flags: 0u8,
            flags_clr: 0u8,
            flags_xor: 0u8,
            flags_or: 0u8,
            src_b: 0u8,
            dst_b: 0u8,
            count: 0u16,
            src_w: 0u16,
            dst_w: 0u16,
            cycles: 0u32,
            ram: [0u8; 33000],
        };

        #[inline(never)]
        fn bit_branch_check(b: u8, w: u16, dev: &Dev) -> u8 {
            let mut score: u8 = 0u8;
            if (b & 0x80u8) != 0u8 {
                score = score +% 1u8;
            }
            if (b & 0x08u8) != 0u8 {
                score = score +% 2u8;
            }
            if (w & 0x8000u16) != 0u16 {
                score = score +% 4u8;
            }
            if (w & 0x0400u16) != 0u16 {
                score = score +% 8u8;
            }
            if (dev.flags & 0x04u8) != 0u8 {
                score = score +% 16u8;
            }
            if (b & 0x01u8) == 0u8 {
                score = score +% 32u8;
            }
            score
        }

        #[inline(never)]
        fn rmw_and_m2m(dev: &mut Dev) {
            dev.cycles = dev.cycles +% 3u32;
            dev.count = dev.count -% 1u16;
            dev.flags = dev.flags | 0x04u8;
            dev.flags_clr = dev.flags_clr & 0xFDu8;
            dev.flags_xor = dev.flags_xor ^ 0x10u8;
            dev.flags_or = dev.flags_or | 0x03u8;
            dev.dst_b = dev.src_b;
            dev.dst_w = dev.src_w;
        }

        #[inline(never)]
        fn io_fallback(dev: &mut Dev, addr: u16) -> u8 {
            dev.flags ^ ((addr & 0xFFu16) as u8)
        }

        #[inline(never)]
        fn dev_read(dev: &mut Dev, addr: u16) -> u8 {
            if addr < 33000u16 {
                return dev.ram[addr];
            }
            if addr == 0xC000u16 {
                return dev.flags;
            }
            // Tail call with saved registers restored prior to `bra`.
            io_fallback(dev, addr)
        }

        #[inline(never)]
        fn dev_write(dev: &mut Dev, addr: u16, val: u8) {
            if addr < 33000u16 {
                dev.ram[addr] = val;
                return;
            }
            dev.flags = val;
        }

        #[inline(never)]
        fn multi_live_helper(a: u16, b: u16, c: u16) -> u16 {
            let x: u16 = a +% 1u16;
            let y: u16 = b +% 2u16;
            let z: u16 = c +% 3u16;
            let w: u16 = dev_read(&mut DEV, x) as u16;
            let u: u16 = dev_read(&mut DEV, y) as u16;
            let v: u16 = dev_read(&mut DEV, z) as u16;
            a +% b +% c +% x +% y +% z +% w +% u +% v
        }

        #[inline(never)]
        fn tail_leaf_forward(a: u16, b: u16, c: u16) -> u16 {
            multi_live_helper(a, b, c)
        }

        pub fn main() -> u16 {
            // #1002: test unsigned u16 index >= 0x8000 (32769) so any .w sign-extension fails.
            dev_write(&mut DEV, 0x0010u16, 0x33u8);
            dev_write(&mut DEV, 0x8001u16, 0xA7u8);
            if dev_read(&mut DEV, 0x0010u16) != 0x33u8 { return 1u16; }
            if dev_read(&mut DEV, 0x8001u16) != 0xA7u8 { return 2u16; }

            // #1003: RMW + mem-to-mem move.
            DEV.cycles = 10u32;
            DEV.count = 5u16;
            DEV.flags = 0x01u8;
            DEV.flags_clr = 0xFFu8;
            DEV.flags_xor = 0x12u8;
            DEV.flags_or = 0x80u8;
            DEV.src_b = 0x7Eu8;
            DEV.src_w = 0x1357u16;
            rmw_and_m2m(&mut DEV);
            if DEV.cycles != 13u32
                || DEV.count != 4u16
                || DEV.flags != 0x05u8
                || DEV.flags_clr != 0xFDu8
                || DEV.flags_xor != 0x02u8
                || DEV.flags_or != 0x83u8
            {
                return 3u16;
            }
            if DEV.dst_b != 0x7Eu8 || DEV.dst_w != 0x1357u16 { return 4u16; }

            // #1001: single-bit branch checks (all combinations of true/false).
            // b=0x88 (bits 7,3 set; bit 0 clear -> +1+2+32=35), w=0x8400 (bits 15,10 -> +4+8=12), dev.flags=0x05 (bit 2 -> +16) => 63
            if bit_branch_check(0x88u8, 0x8400u16, &DEV) != 63u8 { return 5u16; }
            // b=0x01 (only bit 0 set -> 0), w=0x0000 -> 0, dev.flags=0x05 (bit 2 -> +16) => 16
            if bit_branch_check(0x01u8, 0x0000u16, &DEV) != 16u8 { return 6u16; }
            // b=0x81 (bit 7,0 -> +1), w=0x0400 (bit 10 -> +8), dev.flags bit 2 -> +16 => 25
            if bit_branch_check(0x81u8, 0x0400u16, &DEV) != 25u8 { return 7u16; }

            // #1004 tail call through dev_read -> io_fallback: flags(0x05) ^ 0x42 = 0x47
            if dev_read(&mut DEV, 0xD042u16) != 0x47u8 { return 8u16; }

            // #1004 movem.l + tail_leaf_forward
            dev_write(&mut DEV, 2u16, 10u8);
            dev_write(&mut DEV, 4u16, 20u8);
            dev_write(&mut DEV, 6u16, 30u8);
            // a=1, b=2, c=3, x=2, y=4, z=6, w=10, u=20, v=30 -> sum = 78
            if tail_leaf_forward(1u16, 2u16, 3u16) != 78u16 { return 9u16; }

            0u16
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front-end compile #1000-#1004");
    let mut opts = CompileOptions::release();
    opts.x68k_exec = true;
    opts.code_origin = 0;
    let out = compile_m68k(&prog, opts).expect("compile #1000-#1004");

    // #1001: check tst.{b,w}+bmi/bpl and btst #k in bit_branch_check.
    let bb_start = out.asm_listing.find("__fn_bit_branch_check:").unwrap();
    let bb_end = out.asm_listing.find("__fn_rmw_and_m2m:").unwrap();
    let bb_asm = &out.asm_listing[bb_start..bb_end];
    assert!(
        bb_asm.contains("bmi ") || bb_asm.contains("bpl "),
        "#1001 expected bmi/bpl for bit 7/15:\n{bb_asm}"
    );
    assert!(
        bb_asm.contains("btst #3,") && bb_asm.contains("btst #10,") && bb_asm.contains("btst #2,"),
        "#1001 expected btst #3/#10/#2:\n{bb_asm}"
    );

    // #1003: check memory RMW and mem-to-mem move in rmw_and_m2m.
    let rmw_start = out.asm_listing.find("__fn_rmw_and_m2m:").unwrap();
    let rmw_end = out.asm_listing.find("__fn_io_fallback:").unwrap();
    let rmw_asm = &out.asm_listing[rmw_start..rmw_end];
    assert!(
        rmw_asm.contains("addq.l #3,")
            && rmw_asm.contains("subq.w #1,")
            && rmw_asm.contains("bset #2,")
            && rmw_asm.contains("bclr #1,")
            && rmw_asm.contains("bchg #4,")
            && rmw_asm.contains("ori.b #$00000003,"),
        "#1003 expected in-place RMW ops:\n{rmw_asm}"
    );
    assert!(
        rmw_asm.contains("move.b 4(a") && rmw_asm.contains("move.w 8(a"),
        "#1003 expected direct mem-to-mem move:\n{rmw_asm}"
    );

    // #1002 & #1004: check indexed addressing (with `.l` for u16!) and tail-call `bra` in dev_read.
    let dr_start = out.asm_listing.find("__fn_dev_read:").unwrap();
    let dr_end = out.asm_listing.find("__fn_dev_write:").unwrap();
    let dr_asm = &out.asm_listing[dr_start..dr_end];
    assert!(
        dr_asm.contains(".l)"),
        "#1002 expected 68000 indexed addressing with .l index in dev_read:\n{dr_asm}"
    );
    assert!(
        dr_asm.contains("bra __fn_io_fallback"),
        "#1004 expected tail-call bra __fn_io_fallback in dev_read:\n{dr_asm}"
    );

    // #1004: movem.l in multi_live_helper and direct tail-call bra in tail_leaf_forward.
    let ml_start = out.asm_listing.find("__fn_multi_live_helper:").unwrap();
    let ml_end = out.asm_listing.find("__fn_tail_leaf_forward:").unwrap();
    let ml_asm = &out.asm_listing[ml_start..ml_end];
    assert!(
        ml_asm.contains("movem.l "),
        "#1004 expected movem.l save/restore in multi_live_helper:\n{ml_asm}"
    );
    let tf_start = out.asm_listing.find("__fn_tail_leaf_forward:").unwrap();
    let tf_rest = &out.asm_listing[tf_start..];
    let tf_end = tf_rest
        .find("\n    .align 2")
        .map(|off| tf_start + off)
        .unwrap_or(out.asm_listing.len());
    let tf_asm = &out.asm_listing[tf_start..tf_end];
    assert!(
        tf_asm.contains("bra __fn_multi_live_helper")
            && !tf_asm.contains("bsr __fn_multi_live_helper"),
        "#1004 expected tail-call bra in tail_leaf_forward:\n{tf_asm}"
    );

    let x = out.x68k_x.as_ref().expect("x68k_x");
    for load_base in [0x0001_0000u32, 0x0005_0000u32] {
        let mut vm = M68kVm::new();
        vm.load_x68k_x(x, load_base).expect("load #1000-#1004 .X");
        assert_eq!(
            vm.run(2_000_000),
            StopReason::DosExit(0),
            "#1000-#1004 execution failed at load_base=0x{load_base:08X}"
        );
    }
}

#[test]
fn m68k_e2e_big_endian_narrowing_cast_from_spill_slot() {
    // Regression for #1007: narrowing a spilled u16/u32 value into a register must read from
    // big-endian low-byte offset `from_sz - to_sz` (+1 for u16->u8, +3 for u32->u8, +2 for u32->u16),
    // not offset +0 (MSB).
    let src = r#"
        target x68000 : m68k {
            space Ram @ 0x000000..0x1FFFFF;
            stack UserStack @ 0x000000..0x003FFF;
        }

        static mut SINK: u32 = 0u32;

        #[inline(never)]
        fn make_u16(seed: u16) -> u16 {
            0x1E00u16 | (seed & 0x00FFu16)
        }

        #[inline(never)]
        fn make_u32(seed: u8) -> u32 {
            0x1234_5600u32 | (seed as u32)
        }

        #[inline(never)]
        fn clobber_call(x: u32) -> u32 {
            SINK = SINK +% x;
            x ^ 0x5Au32
        }

        #[inline(never)]
        fn narrow_spilled_values(a: u16, b: u8) -> u32 {
            // Keep >= 8 live values across calls so d3..d7 are saturated and spill slots are used.
            let k0: u16 = make_u16(a);
            let k1: u16 = make_u16(a +% 1u16);
            let k2: u16 = make_u16(a +% 2u16);
            let w0: u32 = make_u32(b);
            let w1: u32 = make_u32(b +% 1u8);
            let w2: u32 = make_u32(b +% 2u8);
            let m0: u16 = (k0 & 0x007Fu16);
            let _ = clobber_call(w0 +% w1 +% w2);

            // Case 1 (#1007): u16 -> u8 followed by division by 40 (reads low byte, not MSB 0x00).
            let row: u8 = (m0 as u8) / 40u8;
            // Case 2 (#1007): u16 -> u8 after masking / call spill (reads low byte, not scan MSB 0x1E).
            let ch0: u8 = (k0 & 0x00FFu16) as u8;
            let ch1: u8 = k1 as u8;
            let ch2: u8 = k2 as u8;
            // Case 3 (#1007): u32 -> u8 and u32 -> u16 from spilled u32 slots.
            let b0: u8 = w0 as u8;
            let b1: u8 = w1 as u8;
            let b2: u8 = w2 as u8;
            let lo16: u16 = w0 as u16;
            let lo16_2: u16 = w2 as u16;

            let _ = clobber_call((ch0 as u32) +% (b0 as u32));
            (row as u32)
                +% ((ch0 as u32) << 4u32)
                +% ((ch1 as u32) << 8u32)
                +% (ch2 as u32)
                +% (b0 as u32)
                +% (b1 as u32)
                +% (b2 as u32)
                +% (lo16 as u32)
                +% (lo16_2 as u32)
        }

        pub fn main() -> u16 {
            // a = 0x0050 (80):
            //   k0 = 0x1E50, m0 = 0x0050 -> row = 80 / 40 = 2
            //   ch0 = 0x50, ch1 = 0x51, ch2 = 0x52
            // b = 0x78:
            //   w0 = 0x12345678, w1 = 0x12345679, w2 = 0x1234567A
            //   b0 = 0x78, b1 = 0x79, b2 = 0x7A
            //   lo16 = 0x5678, lo16_2 = 0x567A
            let got: u32 = narrow_spilled_values(0x0050u16, 0x78u8);
            let expected: u32 = 2u32
                +% (0x50u32 << 4u32)
                +% (0x51u32 << 8u32)
                +% 0x52u32
                +% 0x78u32
                +% 0x79u32
                +% 0x7Au32
                +% 0x5678u32
                +% 0x567Au32;
            if got != expected {
                return 1u16;
            }
            0u16
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front-end compile #1007");
    for release in [false, true] {
        let mut opts = if release {
            CompileOptions::release()
        } else {
            CompileOptions::debug()
        };
        opts.x68k_exec = true;
        opts.code_origin = 0;
        let out = compile_m68k(&prog, opts).expect("compile #1007");
        if release {
            let fn_start = out.asm_listing.find("__fn_narrow_spilled_values:").unwrap();
            let fn_rest = &out.asm_listing[fn_start..];
            let fn_end = fn_rest
                .find("\n    .align 2")
                .map(|off| fn_start + off)
                .unwrap_or(out.asm_listing.len());
            let fn_asm = &out.asm_listing[fn_start..fn_end];
            // Ensure the test actually exercises spilled-slot narrowing loads from a5-relative RAM.
            assert!(
                fn_asm.contains("move.b -") && fn_asm.contains("(a5), d"),
                "#1007 test should exercise spill-slot narrowing loads:\n{fn_asm}"
            );
        }
        let x = out.x68k_x.as_ref().expect("x68k_x");
        let mut vm = M68kVm::new();
        vm.load_x68k_x(x, 0x0003_0000).expect("load #1007 .X");
        assert_eq!(
            vm.run(500_000),
            StopReason::DosExit(0),
            "#1007 narrowing from big-endian spill slot failed (release={release})"
        );
    }
}

#[test]
fn m68k_e2e_issue1008_inlines_small_leaf_and_hot_helpers_without_mir_outlining() {
    // Regression for #1008:
    // 1. Small multi-block `pub` leaf getters (`cur_half_track`) and `#[hot] pub` helpers
    //    (including non-leaf `fetch_u8` calling `read_u8`) inline under default Speed goal.
    // 2. Repeated fragments inside `#[hot]` / Speed functions are not MIR-outlined into
    //    `__aun_mir_out_*`.
    let src = r#"
        target x68000 : m68k {
            space Ram @ 0x000000..0x1FFFFF;
            stack UserStack @ 0x000000..0x003FFF;
        }

        pub struct DiskCtrl {
            drive: u8,
            track0: u8,
            track1: u8,
        }

        pub struct Bus {
            ram: [u8; 64],
            vram: [u16; 32],
            disk: DiskCtrl,
        }

        pub struct Cpu {
            pc: u16,
            a: u8,
            flags: u8,
        }

        static mut BUS: Bus = Bus {
            ram: [0u8; 64],
            vram: [0u16; 32],
            disk: DiskCtrl { drive: 0u8, track0: 12u8, track1: 34u8 },
        };
        static mut CPU: Cpu = Cpu { pc: 0u16, a: 0u8, flags: 0u8 };

        pub fn cur_half_track(d: &DiskCtrl) -> u8 {
            if d.drive == 0u8 {
                return d.track0;
            }
            d.track1
        }

        #[inline(never)]
        fn cold_io_read(addr: u16) -> u8 {
            ((addr ^ 0x5Au16) & 0xFFu16) as u8
        }

        #[hot]
        pub fn bus_read_u8(b: &Bus, addr: u16) -> u8 {
            if addr < 64u16 {
                return b.ram[addr];
            }
            cold_io_read(addr)
        }

        #[hot]
        pub fn cpu_fetch_u8(c: &mut Cpu, b: &Bus) -> u8 {
            let v: u8 = bus_read_u8(b, c.pc);
            c.pc = c.pc +% 1u16;
            v
        }

        #[hot]
        pub fn cpu_set_nz(c: &mut Cpu, val: u8) {
            let mut fl: u8 = c.flags & 0x7Du8;
            if val == 0u8 {
                fl = fl | 0x02u8;
            }
            if (val & 0x80u8) != 0u8 {
                fl = fl | 0x80u8;
            }
            c.flags = fl;
        }

        #[hot]
        #[inline(never)]
        pub fn bus_write_hires(b: &mut Bus, mode: u8, x: u16, y: u16) {
            if mode == 0u8 {
                let off: u16 = ((((x >> 8u16) << 3u16) | ((y >> 8u16) >> 2u16)) << 8u16)
                    | (x & 0xFFu16);
                b.vram[0] = off;
            } else if mode == 1u8 {
                let off: u16 = ((((x >> 8u16) << 3u16) | ((y >> 8u16) >> 2u16)) << 8u16)
                    | (x & 0xFFu16);
                b.vram[1] = off ^ 0x00FFu16;
            } else {
                let off: u16 = ((((x >> 8u16) << 3u16) | ((y >> 8u16) >> 2u16)) << 8u16)
                    | (x & 0xFFu16);
                b.vram[2] = off +% 1u16;
            }
        }

        #[inline(never)]
        pub fn step_once(c: &mut Cpu, b: &mut Bus) -> u8 {
            let op: u8 = cpu_fetch_u8(c, b);
            let trk: u8 = cur_half_track(&b.disk);
            c.a = op +% trk;
            cpu_set_nz(c, c.a);
            c.a
        }

        pub fn main() -> u16 {
            BUS.ram[0] = 0x10u8;
            BUS.ram[1] = 0x80u8;
            let r0: u8 = step_once(&mut CPU, &mut BUS); // 0x10 + 12 = 28 (0x1C)
            if r0 != 0x1Cu8 || CPU.flags != 0u8 {
                return 1u16;
            }
            BUS.disk.drive = 1u8;
            let r1: u8 = step_once(&mut CPU, &mut BUS); // 0x80 + 34 = 0xA2 (N flag = 0x80)
            if r1 != 0xA2u8 || CPU.flags != 0x80u8 {
                return 2u16;
            }
            bus_write_hires(&mut BUS, 0u8, 0x0325u16, 0x0800u16);
            bus_write_hires(&mut BUS, 1u8, 0x0325u16, 0x0800u16);
            bus_write_hires(&mut BUS, 2u8, 0x0325u16, 0x0800u16);
            // ((3 << 3) | (8 >> 2)) << 8 | 0x25 = ((24 | 2) << 8) | 0x25 = 0x1A25
            if BUS.vram[0] != 0x1A25u16
                || BUS.vram[1] != (0x1A25u16 ^ 0x00FFu16)
                || BUS.vram[2] != 0x1A26u16
            {
                return 3u16;
            }
            0u16
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front-end compile #1008");
    let mut opts = CompileOptions::release();
    opts.x68k_exec = true;
    opts.code_origin = 0;
    let out = compile_m68k(&prog, opts).expect("compile #1008");

    assert!(
        !out.asm_listing.contains("__aun_mir_out_"),
        "#1008 must not MIR-outline hot/Speed fragments on m68k:\n{}",
        out.asm_listing
    );
    let step_start = out.asm_listing.find("__fn_step_once:").unwrap();
    let step_rest = &out.asm_listing[step_start..];
    let step_end = step_rest
        .find("\n    .align 2")
        .map(|off| step_start + off)
        .unwrap_or(out.asm_listing.len());
    let step_asm = &out.asm_listing[step_start..step_end];
    for helper in [
        "__fn_cur_half_track",
        "__fn_cpu_fetch_u8",
        "__fn_bus_read_u8",
        "__fn_cpu_set_nz",
    ] {
        assert!(
            !step_asm.contains(helper),
            "#1008 expected `{helper}` to inline into `step_once`:\n{step_asm}"
        );
    }

    let x = out.x68k_x.as_ref().expect("x68k_x");
    let mut vm = M68kVm::new();
    vm.load_x68k_x(x, 0x0003_0000).expect("load #1008 .X");
    assert_eq!(vm.run(500_000), StopReason::DosExit(0));
}

#[test]
fn m68k_e2e_issue1009_propagates_even_alignment_onto_ref_params_and_protects_odd_callers() {
    // Regression for #1009:
    // 1. Even-aligned `&mut T` parameters (proven whole-program across callers or via
    //    `#[align(4)]` on address-taken functions) emit direct `move.l`/`or.l` accesses
    //    for `self.bitmap: u32` and `self.bitmap[word]: u32` with zero byte-copy loops.
    // 2. When a packed odd-offset struct field (`offset = 1`) is passed as `&mut T`,
    //    the interprocedural proof rejects evenness and falls back to byte copies without
    //    triggering a 68000 Address Error trap in `M68kVm`.
    let src = r#"
        target x68000 : m68k {
            space Ram @ 0x000000..0x1FFFFF;
            stack UserStack @ 0x000000..0x003FFF;
        }

        pub struct TextDirty {
            bitmap: u32,
            count: u16,
        }

        pub struct HiresDirty {
            bitmap: [u32; 8],
            count: u16,
        }

        pub struct OddHost {
            pad: u8,
            dirty: TextDirty,
        }

        #[align(4)]
        pub struct AlignedDirty {
            bitmap: u32,
        }

        static mut TEXT_DIRTY: TextDirty = TextDirty { bitmap: 0u32, count: 0u16 };
        static mut HIRES_DIRTY: HiresDirty = HiresDirty { bitmap: [0u32; 8], count: 0u16 };
        static mut ODD_HOST: OddHost = OddHost {
            pad: 0xAAu8,
            dirty: TextDirty { bitmap: 0u32, count: 0u16 },
        };
        static mut ALIGNED_DIRTY: AlignedDirty = AlignedDirty { bitmap: 0u32 };

        #[inline(never)]
        pub fn text_dirty_mark(d: &mut TextDirty, row: u8) {
            let bit: u32 = 1u32 << (row as u32);
            if (d.bitmap & bit) == 0u32 {
                d.bitmap = d.bitmap | bit;
                d.count = d.count +% 1u16;
            }
        }

        #[inline(never)]
        pub fn hires_dirty_mark(d: &mut HiresDirty, word: u8, bit: u32) {
            if (d.bitmap[word] & bit) == 0u32 {
                d.bitmap[word] = d.bitmap[word] | bit;
                d.count = d.count +% 1u16;
            }
        }

        #[inline(never)]
        pub fn odd_dirty_mark(d: &mut TextDirty, row: u8) {
            let bit: u32 = 1u32 << (row as u32);
            if (d.bitmap & bit) == 0u32 {
                d.bitmap = d.bitmap | bit;
                d.count = d.count +% 1u16;
            }
        }

        #[inline(never)]
        pub fn aligned_dirty_mark(d: &mut AlignedDirty, bit: u32) {
            d.bitmap = d.bitmap | bit;
        }

        pub fn main() -> u16 {
            text_dirty_mark(&mut TEXT_DIRTY, 3u8);
            text_dirty_mark(&mut TEXT_DIRTY, 3u8);
            text_dirty_mark(&mut TEXT_DIRTY, 17u8);
            if TEXT_DIRTY.bitmap != ((1u32 << 3u32) | (1u32 << 17u32)) || TEXT_DIRTY.count != 2u16 {
                return 1u16;
            }

            hires_dirty_mark(&mut HIRES_DIRTY, 2u8, 0x0001_0004u32);
            hires_dirty_mark(&mut HIRES_DIRTY, 2u8, 0x0001_0004u32);
            hires_dirty_mark(&mut HIRES_DIRTY, 5u8, 0x8000_0001u32);
            if HIRES_DIRTY.bitmap[2] != 0x0001_0004u32
                || HIRES_DIRTY.bitmap[5] != 0x8000_0001u32
                || HIRES_DIRTY.count != 2u16
            {
                return 2u16;
            }

            // Odd-aligned packed struct field must NOT fault on 68000!
            odd_dirty_mark(&mut ODD_HOST.dirty, 5u8);
            if ODD_HOST.pad != 0xAAu8 || ODD_HOST.dirty.bitmap != 32u32 || ODD_HOST.dirty.count != 1u16 {
                return 3u16;
            }

            // Address-taken indirect call on `#[align(4)]` struct still uses direct move.l/or.l!
            let f: fn(&mut AlignedDirty, u32) = aligned_dirty_mark;
            f(&mut ALIGNED_DIRTY, 0x1234_5678u32);
            if ALIGNED_DIRTY.bitmap != 0x1234_5678u32 {
                return 4u16;
            }
            0u16
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front-end compile #1009");
    let mut opts = CompileOptions::release();
    opts.x68k_exec = true;
    opts.code_origin = 0;
    let out = compile_m68k(&prog, opts).expect("compile #1009");

    let extract_fn = |name: &str| -> &str {
        let start = out.asm_listing.find(name).unwrap_or_else(|| {
            panic!("missing `{name}` in listing:\n{}", out.asm_listing);
        });
        let rest = &out.asm_listing[start..];
        let end = rest
            .find("\n    .align 2")
            .map(|off| start + off)
            .unwrap_or(out.asm_listing.len());
        &out.asm_listing[start..end]
    };

    for name in [
        "__fn_text_dirty_mark:",
        "__fn_hires_dirty_mark:",
        "__fn_aligned_dirty_mark:",
    ] {
        let body = extract_fn(name);
        assert!(
            !body.contains("move.b (a0)+, (a1)+") && !body.contains("move.b (a1)+, (a0)+"),
            "#1009 `{name}` should use direct 32-bit word/long accesses without byte-copy loops:\n{body}"
        );
    }
    let odd_body = extract_fn("__fn_odd_dirty_mark:");
    assert!(
        odd_body.contains("move.b (a0)+, (a1)+") || odd_body.contains("move.b (a1)+, (a0)+"),
        "#1009 odd-offset caller must keep safe byte-wise fallback in `odd_dirty_mark`:\n{odd_body}"
    );

    let x = out.x68k_x.as_ref().expect("x68k_x");
    for load_base in [0x0001_0000u32, 0x0004_0000u32] {
        let mut vm = M68kVm::new();
        vm.load_x68k_x(x, load_base).expect("load #1009 .X");
        assert_eq!(
            vm.run(500_000),
            StopReason::DosExit(0),
            "#1009 relocated execution failed at load_base=0x{load_base:08X}"
        );
    }
}

#[test]
fn m68k_e2e_issue1010_prefers_caller_saved_regs_and_shrink_wraps_cold_saves() {
    // Regression for #1010:
    // 1. Leaf multi-block functions (`leaf_half_track`) use caller-saved `a3`/`a2`/`d2` with
    //    zero prologue/epilogue stack traffic.
    // 2. Fast-path + tail-call slow-path functions (`fast_mmu_read`) keep non-call-crossing
    //    `&Mmu` and `addr` in caller-saved regs with zero `-(sp)` saves on the fast path.
    // 3. Fast-path + cold multi-call slow-path functions (`fast_mmu_write`) shrink-wrap cold-only
    //    callee-saved registers out of the entry prologue and fast-path exit while remaining
    //    100% stack-balanced across repeated alternating fast/slow calls.
    let src = r#"
        target x68000 : m68k {
            space Ram @ 0x000000..0x1FFFFF;
            stack UserStack @ 0x000000..0x003FFF;
        }

        pub struct MiniMmu {
            mode_lc: u8,
            mode_aux: u8,
            last_io: u16,
            vram_sum: u16,
            ram: [u8; 256],
        }

        static mut MINI_MMU: MiniMmu = MiniMmu {
            mode_lc: 0u8,
            mode_aux: 0u8,
            last_io: 0u16,
            vram_sum: 0u16,
            ram: [0u8; 256],
        };

        #[inline(never)]
        pub fn leaf_half_track(m: &MiniMmu, sel: u8) -> u8 {
            if sel == 0u8 {
                return m.mode_lc;
            }
            m.mode_aux +% m.ram[sel as u16]
        }

        #[inline(never)]
        fn slow_io_read(addr: u16) -> u8 {
            ((addr ^ 0xA5u16) & 0xFFu16) as u8
        }

        #[inline(never)]
        fn slow_aux_read(addr: u16) -> u8 {
            ((addr +% 0x11u16) & 0xFFu16) as u8
        }

        #[inline(never)]
        pub fn fast_mmu_read(addr: u16) -> u8 {
            if MINI_MMU.mode_lc != 0u8 {
                return slow_aux_read(addr);
            }
            if addr >= 0xC000u16 {
                return slow_io_read(addr);
            }
            if MINI_MMU.mode_aux != 0u8 {
                return slow_aux_read(addr +% 1u16);
            }
            MINI_MMU.ram[addr & 0xFFu16]
        }

        #[inline(never)]
        fn cold_video_step(x: u16, y: u16) -> u16 {
            (x ^ y) +% 7u16
        }

        #[inline(never)]
        pub fn fast_mmu_write(addr: u16, val: u8) {
            if addr < 256u16 && MINI_MMU.mode_lc == 0u8 {
                MINI_MMU.ram[addr] = val;
                return;
            }
            // Multi-block cold path (mirrors Mmu::write_u8 video/softswitch branches) with
            // cross-block live values across calls forcing callee-saved d4/d5/d7 that must be
            // shrink-wrapped off the fast path above.
            let a1: u16 = addr +% 3u16;
            let a2: u16 = addr ^ 0x0055u16;
            let v1: u16 = (val as u16) +% 11u16;
            let mut acc: u16 = cold_video_step(a1, v1);
            if (addr & 1u16) != 0u16 {
                acc = acc +% cold_video_step(a2, a1 +% v1);
            } else {
                acc = acc ^ cold_video_step(a1 +% a2, v1);
            }
            MINI_MMU.last_io = a1 +% a2 +% v1;
            MINI_MMU.vram_sum = MINI_MMU.vram_sum +% acc +% a1 +% a2;
        }

        pub fn main() -> u16 {
            MINI_MMU.mode_lc = 0u8;
            MINI_MMU.mode_aux = 0u8;
            fast_mmu_write(10u16, 0x42u8);
            fast_mmu_write(20u16, 0x99u8);
            if fast_mmu_read(10u16) != 0x42u8 || fast_mmu_read(20u16) != 0x99u8 {
                return 1u16;
            }
            if fast_mmu_read(0xC012u16) != ((0xC012u16 ^ 0xA5u16) & 0xFFu16) as u8 {
                return 2u16;
            }
            // Exercise cold path + fast path repeatedly to verify exact LIFO stack balance.
            fast_mmu_write(0xC010u16, 0x05u8);
            let expected_sum: u16 = MINI_MMU.vram_sum;
            fast_mmu_write(30u16, 0x77u8);
            fast_mmu_write(0xC010u16, 0x05u8);
            if MINI_MMU.ram[30] != 0x77u8 || MINI_MMU.vram_sum != expected_sum *% 2u16 {
                return 3u16;
            }
            MINI_MMU.mode_lc = 5u8;
            MINI_MMU.mode_aux = 2u8;
            if leaf_half_track(&MINI_MMU, 0u8) != 5u8
                || leaf_half_track(&MINI_MMU, 10u8) != (2u8 +% 0x42u8)
            {
                return 4u16;
            }
            0u16
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front-end compile #1010");
    let mut opts = CompileOptions::release();
    opts.x68k_exec = true;
    opts.code_origin = 0;
    let out = compile_m68k(&prog, opts).expect("compile #1010");

    let extract_fn = |name: &str| -> &str {
        let start = out.asm_listing.find(name).unwrap_or_else(|| {
            panic!("missing `{name}` in listing:\n{}", out.asm_listing);
        });
        let rest = &out.asm_listing[start..];
        let end = rest
            .find("\n    .align 2")
            .map(|off| start + off)
            .unwrap_or(out.asm_listing.len());
        &out.asm_listing[start..end]
    };

    // 1. Leaf function uses caller-saved regs only: zero `-(sp)` stack saves!
    let leaf_asm = extract_fn("__fn_leaf_half_track:");
    assert!(
        !leaf_asm.contains("-(sp)"),
        "#1010 leaf_half_track should use caller-saved regs with zero stack saves:\n{leaf_asm}"
    );

    // 2. Fast-path + tail-call slow-path `fast_mmu_read` has zero `-(sp)` saves!
    let read_asm = extract_fn("__fn_fast_mmu_read:");
    assert!(
        !read_asm.contains("-(sp)"),
        "#1010 fast_mmu_read should keep non-call-crossing regs in caller-saved regs:\n{read_asm}"
    );

    // 3. `fast_mmu_write`: entry prologue before `_bb0:` must NOT push cold-only callee-saved
    //    regs (they must be shrink-wrapped into the cold branch after the fast-path guard!).
    let write_asm = extract_fn("__fn_fast_mmu_write:");
    let bb0_pos = write_asm
        .find("__fn_fast_mmu_write_bb0:")
        .expect("bb0 label in fast_mmu_write");
    let entry_prologue = &write_asm[..bb0_pos];
    let rest_body = &write_asm[bb0_pos..];
    assert!(
        !entry_prologue.contains("movem.l"),
        "#1010 fast_mmu_write entry prologue should shrink-wrap cold movem.l off fast path:\n{write_asm}"
    );
    assert!(
        rest_body.contains("-(sp)"),
        "#1010 expected cold-path register save inside fast_mmu_write body:\n{write_asm}"
    );

    let x = out.x68k_x.as_ref().expect("x68k_x");
    for load_base in [0x0001_0000u32, 0x0005_0000u32] {
        let mut vm = M68kVm::new();
        vm.load_x68k_x(x, load_base).expect("load #1010 .X");
        assert_eq!(
            vm.run(1_000_000),
            StopReason::DosExit(0),
            "#1010 relocated execution failed at load_base=0x{load_base:08X}:\n{write_asm}"
        );
    }
}

#[test]
fn m68k_e2e_issue1011_cses_divu_rem_and_uses_direct_imm_mem_operands() {
    let src = r#"
        target x68000 : m68k {
            space Ram @ 0x000000..0x1FFFFF;
        }

        struct Decoded {
            col: u16,
            row: u8,
            pad: u8,
        }

        struct SignedOut {
            q: i16,
            r: i16,
        }

        struct DataBlock {
            bias: u16,
            factor: u16,
            flag: u8,
            mode: u8,
            hi: u8,
            pad: u8,
        }

        static mut DEC: Decoded = Decoded { col: 0u16, row: 0u8, pad: 0u8 };
        static mut SOUT: SignedOut = SignedOut { q: 0i16, r: 0i16 };
        static mut DATA: DataBlock = DataBlock {
            bias: 123u16,
            factor: 13u16,
            flag: 0u8,
            mode: 5u8,
            hi: 42u8,
            pad: 0u8,
        };

        #[inline(never)]
        pub fn decode_text_offset(addr: u16, out: &mut Decoded) {
            let off: u16 = addr & 0x007Fu16;
            let row: u8 = (off / 40u16) as u8;
            let col: u16 = off % 40u16;
            out.row = row;
            out.col = col;
        }

        #[inline(never)]
        pub fn signed_div_rem(x: i16, out: &mut SignedOut) {
            let q: i16 = x / 7i16;
            let r: i16 = x % 7i16;
            out.q = q;
            out.r = r;
        }

        #[inline(never)]
        pub fn runtime_div_rem(x: u16, d: u16, out: &mut Decoded) {
            let q: u16 = x / d;
            let r: u16 = x % d;
            out.row = q as u8;
            out.col = r;
        }

        #[inline(never)]
        pub fn scale_add_mem(s: &DataBlock, x: u16) -> u16 {
            let scaled: u16 = 40u16 *% x;
            scaled +% s.bias
        }

        #[inline(never)]
        pub fn mul_mem_factor(s: &DataBlock, x: u16) -> u16 {
            x *% s.factor
        }

        #[inline(never)]
        pub fn check_mem_cmp(s: &DataBlock, limit: u8) -> u8 {
            if s.flag == 0u8 {
                return 10u8;
            }
            if s.mode == 5u8 {
                return 20u8;
            }
            if limit < s.hi {
                return 30u8;
            }
            40u8
        }

        pub fn main() -> u16 {
            let mut a: u16 = 0u16;
            while a < 160u16 {
                decode_text_offset(a, &mut DEC);
                let off: u16 = a & 0x7Fu16;
                let exp_row: u8 = if off < 40u16 {
                    0u8
                } else if off < 80u16 {
                    1u8
                } else if off < 120u16 {
                    2u8
                } else {
                    3u8
                };
                let exp_col: u16 = off -% ((exp_row as u16) *% 40u16);
                if DEC.row != exp_row || DEC.col != exp_col {
                    return 1u16 +% a;
                }
                a = a +% 1u16;
            }

            signed_div_rem(-25i16, &mut SOUT);
            if SOUT.q != -3i16 || SOUT.r != -4i16 {
                return 200u16;
            }
            signed_div_rem(25i16, &mut SOUT);
            if SOUT.q != 3i16 || SOUT.r != 4i16 {
                return 201u16;
            }
            signed_div_rem(-7i16, &mut SOUT);
            if SOUT.q != -1i16 || SOUT.r != 0i16 {
                return 202u16;
            }

            runtime_div_rem(317u16, 19u16, &mut DEC);
            if DEC.row != 16u8 || DEC.col != 13u16 {
                return 203u16;
            }

            if scale_add_mem(&DATA, 12u16) != 603u16 {
                return 204u16;
            }
            if mul_mem_factor(&DATA, 9u16) != 117u16 {
                return 205u16;
            }

            DATA.flag = 0u8;
            if check_mem_cmp(&DATA, 10u8) != 10u8 {
                return 206u16;
            }
            DATA.flag = 1u8;
            DATA.mode = 5u8;
            if check_mem_cmp(&DATA, 10u8) != 20u8 {
                return 207u16;
            }
            DATA.mode = 2u8;
            if check_mem_cmp(&DATA, 10u8) != 30u8 || check_mem_cmp(&DATA, 42u8) != 40u8 {
                return 208u16;
            }
            0u16
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front-end compile #1011");

    let extract_fn = |asm: &str, name: &str| -> String {
        let start = asm.find(name).unwrap_or_else(|| {
            panic!("missing `{name}` in listing:\n{asm}");
        });
        let rest = &asm[start..];
        let end = rest
            .find("\n    .align 2")
            .map(|off| start + off)
            .unwrap_or(asm.len());
        asm[start..end].to_string()
    };

    for release in [true, false] {
        let mut opts = if release {
            CompileOptions::release()
        } else {
            CompileOptions::debug()
        };
        opts.x68k_exec = true;
        opts.code_origin = 0;
        let out = compile_m68k(&prog, opts)
            .unwrap_or_else(|e| panic!("compile #1011 (release={release}): {e}"));

        if release {
            // 1. VRP-narrowed u8/u16 `decode_text_offset` emits ONE `divu.w #40, d0` + `swap d0`.
            let dec_asm = extract_fn(&out.asm_listing, "__fn_decode_text_offset:");
            assert_eq!(
                dec_asm.matches("divu.w").count(),
                1,
                "#1011 decode_text_offset should fuse div+rem into one divu.w:\n{dec_asm}"
            );
            assert!(
                dec_asm.contains("divu.w #40, d0") && dec_asm.contains("swap d0"),
                "#1011 decode_text_offset should use direct immediate divu.w #40, d0 + swap d0:\n{dec_asm}"
            );

            // 2. Signed `signed_div_rem` emits ONE `divs.w` + `swap d0`.
            let sgn_asm = extract_fn(&out.asm_listing, "__fn_signed_div_rem:");
            assert_eq!(
                sgn_asm.matches("divs.w").count(),
                1,
                "#1011 signed_div_rem should fuse div+rem into one divs.w:\n{sgn_asm}"
            );
            assert!(
                sgn_asm.contains("divs.w #$0007, d0") && sgn_asm.contains("swap d0"),
                "#1011 signed_div_rem should use direct immediate divs.w + swap d0:\n{sgn_asm}"
            );

            // 3. Runtime divisor `runtime_div_rem` emits ONE `divu.w` + `swap d0`.
            let rt_asm = extract_fn(&out.asm_listing, "__fn_runtime_div_rem:");
            assert_eq!(
                rt_asm.matches("divu.w").count(),
                1,
                "#1011 runtime_div_rem should fuse div+rem into one divu.w:\n{rt_asm}"
            );
            assert!(
                rt_asm.contains("swap d0"),
                "#1011 runtime_div_rem should retrieve remainder via swap d0:\n{rt_asm}"
            );

            // 4. Direct immediate `mulu.w #40, d0` and memory-source `add.w` / `mulu.w`.
            let scale_asm = extract_fn(&out.asm_listing, "__fn_scale_add_mem:");
            assert!(
                scale_asm.contains("mulu.w #40, d0") && !scale_asm.contains("moveq #40, d1"),
                "#1011 scale_add_mem should use direct immediate mulu.w #40, d0:\n{scale_asm}"
            );
            assert!(
                scale_asm.contains("add.w (a"),
                "#1011 scale_add_mem should fold s.bias directly as memory-source add.w:\n{scale_asm}"
            );
            let mmul_asm = extract_fn(&out.asm_listing, "__fn_mul_mem_factor:");
            assert!(
                mmul_asm.contains("mulu.w 2(a"),
                "#1011 mul_mem_factor should use direct memory-source mulu.w 2(aN), d0:\n{mmul_asm}"
            );

            // 5. Direct memory-source comparisons (`tst.b`, `cmpi.b`, `cmp.b`).
            let cmp_asm = extract_fn(&out.asm_listing, "__fn_check_mem_cmp:");
            assert!(
                cmp_asm.contains("tst.b 4(a")
                    && cmp_asm.contains("cmpi.b #$00000005, 5(a")
                    && cmp_asm.contains("cmp.b 6(a"),
                "#1011 check_mem_cmp should fold LoadPtr into tst.b/cmpi.b/cmp.b:\n{cmp_asm}"
            );
        }

        let x = out.x68k_x.as_ref().expect("x68k_x");
        for load_base in [0x0001_0000u32, 0x0005_0000u32] {
            let mut vm = M68kVm::new();
            vm.load_x68k_x(x, load_base).expect("load #1011 .X");
            assert_eq!(
                vm.run(1_000_000),
                StopReason::DosExit(0),
                "#1011 relocated execution failed (release={release}, load_base=0x{load_base:08X})"
            );
        }
    }
}

#[test]
fn asm_input_preserves_callers_register_across_loop() {
    let src = r#"
        target x68000 : m68k {
            space Ram @ 0x000000..0x1FFFFF;
            stack UserStack @ 0x000000..0x003FFF;
        }
        volatile static mut COUNT: u16;
        #[inline(never)]
        fn touch(flags: u32) {
            unsafe { asm!("nop", in("d3") flags, clobbers(d3)); }
            COUNT = COUNT +% 1u16;
        }
        pub fn main() -> u16 {
            COUNT = 0u16;
            let mut i: u16 = 0u16;
            while i < 6u16 {
                touch(99u32);
                i = i +% 1u16;
            }
            COUNT -% 6u16
        }
    "#;
    let prog = aun_front::compile_str(0, src).unwrap();
    let mut opts = CompileOptions::release();
    opts.x68k_exec = true;
    opts.code_origin = 0;
    let out = compile_m68k(&prog, opts).unwrap();
    let mut vm = M68kVm::new();
    vm.load_x68k_x(out.x68k_x.as_ref().unwrap(), 0x10000)
        .unwrap();
    vm.d[3] = 0x12345678;
    assert_eq!(
        vm.run(100_000),
        StopReason::DosExit(0),
        "{}",
        out.asm_listing
    );
    assert_eq!(vm.d[3], 0x12345678, "{}", out.asm_listing);
}

#[test]
fn cold_external_call_preserves_implicit_clobbers() {
    let src = r#"
        target x68000 : m68k {
            space Ram @ 0x000000..0x1FFFFF;
            stack UserStack @ 0x000000..0x003FFF;
        }
        extern "asm" {
            fn external() @ 0x10100 clobbers(d4, a4, a6);
        }
        #[inline(never)]
        pub fn invoke(flag: u16) -> u16 {
            if flag != 0u16 { unsafe { external(); } }
            0u16
        }
        pub fn main() -> u16 { invoke(1u16) }
    "#;
    let prog = aun_front::compile_str(0, src).unwrap();
    let mut opts = CompileOptions::release();
    opts.x68k_exec = true;
    opts.code_origin = 0;
    let out = compile_m68k(&prog, opts).unwrap();
    let mut vm = M68kVm::new();
    vm.load_x68k_x(out.x68k_x.as_ref().unwrap(), 0x10000)
        .unwrap();
    // moveq #7,d4 / movea.l d4,a4 / movea.l d4,a6 / moveq #1,d1 / rts
    for (i, word) in [0x7807, 0x2844, 0x2c44, 0x7201, 0x4e75]
        .into_iter()
        .enumerate()
    {
        vm.write16(0x10100 + 2 * i as u32, word);
    }
    vm.d[4] = 11;
    vm.a[4] = 12;
    vm.a[6] = 13;
    assert_eq!(
        vm.run(100_000),
        StopReason::DosExit(0),
        "{}",
        out.asm_listing
    );
    assert_eq!(vm.d[1], 1);
    assert_eq!(
        (vm.d[4], vm.a[4], vm.a[6]),
        (11, 12, 13),
        "{}",
        out.asm_listing
    );
}

#[test]
fn reuse_dead_scalar_parameter_in_independent_arm() {
    let src = r#"
        target x68000 : m68k {
            space Ram @ 0x000000..0x1FFFFF;
            stack UserStack @ 0x000000..0x003FFF;
        }
        static mut N: u16 = 13u16;
        #[inline(never)]
        pub fn choose(x: u16) -> u16 {
            if x > 1000u16 { return x +% N; }
            if x == 0u16 { return (N +% 3u16) ^ 9u16; }
            x -% N
        }
        pub fn main() -> u16 {
            if choose(1100u16) != 1113u16 { return 1u16; }
            if choose(0u16) != 25u16 { return 2u16; }
            if choose(26u16) != 13u16 { return 3u16; }
            if choose(256u16) != 243u16 { return 4u16; }
            0u16
        }
    "#;
    let prog = aun_front::compile_str(0, src).unwrap();
    let mut opts = CompileOptions::release();
    opts.x68k_exec = true;
    opts.code_origin = 0;
    let out = compile_m68k(&prog, opts).unwrap();
    let body = out
        .asm_listing
        .split("__fn_choose:")
        .nth(1)
        .unwrap()
        .split(".align 2")
        .next()
        .unwrap();
    assert!(
        body.contains("addq.w #3, d2"),
        "dead parameter should make room for local arithmetic:\n{body}"
    );
    let mut vm = M68kVm::new();
    vm.load_x68k_x(out.x68k_x.as_ref().unwrap(), 0x10000)
        .unwrap();
    assert_eq!(vm.run(100_000), StopReason::DosExit(0), "{body}");
}

#[test]
fn pointer_induction_keeps_even_base_and_rejects_odd_base() {
    let src = r#"
 target x68000 : m68k { space Ram @ 0x000000..0x1FFFFF; stack UserStack @ 0x000000..0x003FFF; }
 pub struct Words { data: [u32; 6], }
 pub struct Packed { tag:u8, words: Words, }
 static mut EVEN: Words = Words { data:[0u32;6] };
 static mut ODD: Packed = Packed { tag:1u8, words: Words { data:[0u32;6] } };
 #[inline(never)]
 pub fn fill_even(d:&mut Words) {
    let mut w:u16=0u16;
    while w < 6u16 { d.data[w]=0xFFFFFFFFu32; w=w +% 1u16; }
 }
 #[inline(never)]
 pub fn fill_odd(d:&mut Words) {
    let mut w:u16=0u16;
    while w < 6u16 { d.data[w]=0x12345678u32; w=w +% 1u16; }
 }
 pub fn main()->u16{
    fill_even(&mut EVEN);
    fill_odd(&mut ODD.words);
    if EVEN.data[5]!=0xFFFFFFFFu32 || ODD.words.data[5]!=0x12345678u32 || ODD.tag!=1u8 { return 1u16; }
    0u16
 }
 "#;
    let prog = aun_front::compile_str(0, src).unwrap();
    let mut opts = CompileOptions::release();
    opts.x68k_exec = true;
    opts.code_origin = 0;
    let out = compile_m68k(&prog, opts).unwrap();
    for (name, odd) in [("fill_even", false), ("fill_odd", true)] {
        let body = out
            .asm_listing
            .split(&format!("__fn_{name}:"))
            .nth(1)
            .unwrap()
            .split(".align 2")
            .next()
            .unwrap();
        assert_eq!(body.contains("move.b (a1)+, (a0)+"), odd, "{body}");
        assert!(!body.contains("jsr __aun_mul32"), "{body}");
    }
    let mut vm = M68kVm::new();
    vm.load_x68k_x(out.x68k_x.as_ref().unwrap(), 0x10000)
        .unwrap();
    assert_eq!(
        vm.run(100_000),
        StopReason::DosExit(0),
        "{}",
        out.asm_listing
    );
}

#[test]
fn constant_long_mul_uses_short_shifts_with_wrapping_results() {
    let src = r#"
        target x68000 : m68k {
            space Ram @ 0x000000..0x1FFFFF;
            stack UserStack @ 0x000000..0x003FFF;
        }
        #[inline(never)]
        pub fn scaled(x: u32) -> u32 { (x *% 24u32) ^ (x *% 10u32) ^ (x *% 4u32) }
        pub fn main() -> u16 {
            if scaled(0x80000001u32) != 22u32 { return 1u16; }
            if scaled(0xFFFFFFFFu32) != 0xFFFFFFE2u32 { return 2u16; }
            0u16
        }
    "#;
    let prog = aun_front::compile_str(0, src).unwrap();
    let mut opts = CompileOptions::release();
    opts.x68k_exec = true;
    opts.code_origin = 0;
    let out = compile_m68k(&prog, opts).unwrap();
    assert!(
        !out.asm_listing.contains("jsr __aun_mul32"),
        "{}",
        out.asm_listing
    );
    let mut vm = M68kVm::new();
    vm.load_x68k_x(out.x68k_x.as_ref().unwrap(), 0x10000)
        .unwrap();
    assert_eq!(
        vm.run(100_000),
        StopReason::DosExit(0),
        "{}",
        out.asm_listing
    );
}

#[test]
fn ctz_and_boolean_branch_on_x68000() {
    let src = r#"
 target x68000 : m68k { space Ram @ 0x000000..0x1FFFFF; stack UserStack @ 0x000000..0x003FFF; }
 static mut ACTIVE:bool=false;
 #[inline(never)]
 pub fn count(x:u32)->u8 { if ACTIVE { return ctz(x); } 99u8 }
 pub fn main()->u16 {
   if count(8u32)!=99u8 {return 1u16;}
   ACTIVE=true;
   if count(0u32)!=32u8 {return 2u16;}
   let mut i:u8=0u8;
   while i<32u8 {
     if count(1u32 << (i as u32))!=i {return 3u16;}
     i=i +% 1u8;
   }
   0u16
 }
 "#;
    let prog = aun_front::compile_str(0, src).unwrap();
    let mut opts = CompileOptions::release();
    opts.x68k_exec = true;
    opts.code_origin = 0;
    let out = compile_m68k(&prog, opts).unwrap();
    assert!(
        out.asm_listing.contains("__ctz_scan"),
        "{}",
        out.asm_listing
    );
    let mut vm = M68kVm::new();
    vm.load_x68k_x(out.x68k_x.as_ref().unwrap(), 0x10000)
        .unwrap();
    assert_eq!(
        vm.run(100_000),
        StopReason::DosExit(0),
        "{}",
        out.asm_listing
    );
}

#[test]
fn asm_parameter_forwarding_and_big_endian_bit_updates() {
    let src = r#"
 target x68000 : m68k {
    space Ram @ 0x000000..0x1FFFFF;
    stack UserStack @ 0x000000..0x003FFF;
 }
 #[inline(never)]
 fn write_sum(a:u32,b:u32,c:u32,d:u32){
    unsafe { asm!("add.l d1, d0\nadd.l d2, d0\nadd.l d3, d0\nmove.l d0, $00FF8000",in("d0") a,in("d1") b,in("d2") c,in("d3") d,clobbers(d0)); }
 }
 #[inline(never)]
 fn update(p:&mut u32){ *p=*p | 0x80000000u32; *p=*p ^ 0x100u32; *p=*p & 0xFFFFFFFEu32; }
 #[inline(never)]
 fn flip(p:&mut u32){*p=*p ^ 0x100u32;}
 pub fn main()->u16{
    write_sum(1u32,2u32,3u32,4u32);
    let mut x:u32=3u32;
    update(&mut x);
    if x!=0x80000102u32{return 1u16;}
    flip(&mut x);
    if x!=0x80000002u32{return 2u16;}
    0u16
 }
 "#;
    let p = aun_front::compile_str(0, src).unwrap();
    let mut opts = CompileOptions::release();
    opts.x68k_exec = true;
    opts.code_origin = 0;
    let out = compile_m68k(&p, opts).unwrap();
    let w = out
        .asm_listing
        .split("__fn_write_sum:")
        .nth(1)
        .unwrap()
        .split("    rts")
        .next()
        .unwrap();
    assert_eq!(w.matches("(a5)").count(), 1, "{w}");
    assert!(
        w.contains("move.l d3, -(sp)") && w.contains("move.l (sp)+, d3"),
        "{w}"
    );
    let a = &out.asm_listing;
    assert!(
        a.contains("bset #31,") && a.contains("bchg #0, 2(") && a.contains("bclr #0,"),
        "{a}"
    );
    let mut vm = M68kVm::new();
    vm.load_x68k_x(out.x68k_x.as_ref().unwrap(), 0x10000)
        .unwrap();
    assert_eq!(vm.run(100000), StopReason::DosExit(0));
    assert_eq!(vm.read32(0xff8000), 10);
}

#[test]
fn large_function_uses_wide_jump_table() {
    let arms: String = (0..8)
        .map(|i| format!("{i}u8 => {{ T = {}u16; }}\n", i * 7 + 3))
        .collect();
    let program = |pad: &str| {
        format!(
            r#"
            target x68000 : m68k {{ space Ram @ 0x000000..0x1FFFFF; }}
            static mut T: u16 = 0u16;
            #[inline(never)]
            fn pick(op: u8) -> u16 {{
                T = 0u16;
                match op {{
                    {arms}
                    _ => {{ T = 1u16; }}
                }}
                {pad}
                T
            }}
            pub fn main() -> u16 {{
                let mut i: u8 = 0u8;
                while i < 8u8 {{
                    if pick(i) != (i as u16) *% 7u16 +% 3u16 {{ return 1u16; }}
                    i = i +% 1u8;
                }}
                pick(9u8) -% 1u16
            }}
            "#
        )
    };
    let pad = r#"asm!("bra __pad_end\n .res 40000\n__pad_end:");"#;
    for (pad, load) in [
        ("", "move.w (a0, d0.w), d0"),
        (pad, "movea.l (a0, d0.w), a0"),
    ] {
        let prog = aun_front::compile_str(0, &program(pad)).expect("front-end");
        let mut opts = CompileOptions::release();
        opts.x68k_exec = true;
        opts.code_origin = 0;
        let out = compile_m68k(&prog, opts).expect("compile");
        assert!(out.asm_listing.contains(load), "missing `{load}`");
        let mut vm = M68kVm::new();
        vm.load_x68k_x(out.x68k_x.as_ref().unwrap(), 0x10000)
            .expect("load");
        assert_eq!(vm.run(1_000_000), StopReason::DosExit(0));
    }
}

#[test]
fn forward_slice_and_poll_volatile_byte() {
    let src = r#"
 target x68000 : m68k { space Ram @ 0x000000..0x1FFFFF; stack UserStack @ 0x000000..0x003FFF; }
 volatile static mut PORT: u8 @ 0xE80000;
 #[inline(never)] fn get(i:u16,s:&[u8])->u8 { s[i] }
 #[export] #[inline(never)] pub fn forward(s:&[u8])->u8 { get(1u16,s) }
 #[export] pub fn poll(n:u16)->bool {
 let mut rem=n;
 while (PORT & 0x20u8)!=0u8 { if rem==0u16 {return false;} rem=rem -% 1u16; }
 true
 }
 pub fn main()->u16 { if poll(2u16) { return forward("ab") as u16; } 0u16 }
 "#;
    let prog = aun_front::compile_str(0, src).unwrap();
    let mut opts = CompileOptions::release();
    opts.x68k_exec = true;
    opts.code_origin = 0;
    let out = compile_m68k(&prog, opts).unwrap();
    let asm = &out.asm_listing;

    let forward = asm
        .split_once("forward_bb0:")
        .unwrap()
        .1
        .split_once("bra ")
        .unwrap()
        .0;
    assert_eq!(forward.matches("move.l ").count(), 2, "{forward}");
    assert!(!forward.contains("move.b"), "{forward}");
    assert_eq!(asm.matches("btst #5, (a").count(), 1, "{asm}");
}
