//! Self-contained MCS-51 / CH559 E2E tests running compiled ELF32 outputs on the built-in `mcs51_vm`.

#[path = "support/mcs51_vm.rs"]
mod mcs51_vm;

use aun_mcs51::{CompileOptions, compile_mcs51};
use mcs51_vm::{Mcs51Vm, StopReason};

fn run_elf_on_vm(src: &str, release: bool) -> Mcs51Vm {
    let prog = aun_front::compile_str(0, src).expect("front-end compile");
    let opts = if release {
        CompileOptions::release()
    } else {
        CompileOptions::debug()
    };
    let out = compile_mcs51(&prog, opts).expect("mcs51 compile");
    let mut vm = Mcs51Vm::new();
    vm.load_elf(&out.elf_bytes)
        .expect("load ELF32 into mcs51_vm");
    // Poison IRAM and XRAM before boot to mirror uninitialized real CH559 RAM (#965).
    vm.iram.fill(0xA5);
    vm.xram[..0x1800].fill(0xA5);
    let stop = vm.run(200_000);
    assert!(
        matches!(stop, StopReason::HaltLoop(_)),
        "expected HaltLoop, got {stop:?}\nasm:\n{}",
        out.asm_listing
    );
    vm
}

#[test]
fn mcs51_vm_e2e_variant_ch559_arithmetic_loops_and_bcd() {
    let src = r#"
        target board : mcs51(ch559) {
            space Data  : data  @ 0x08..0x7F;
            space IData : idata @ 0x80..0xFF;
            space XData : xdata @ 0x0000..0x17FF;
            stack IStack @ 0x80..0xFF;
        }

        #[space(XData)] static mut OUT_X: [u8; 8] @ 0x0100;

        fn sum_to(n: u8) -> u16 {
            let mut acc: u16 = 0u16;
            let mut i: u8 = 1u8;
            while i <= n {
                acc = acc +% (i as u16);
                i = i +% 1u8;
            }
            acc
        }

        pub fn main() {
            let m: u8 = 13u8 *% 17u8; // 221
            let s: u16 = sum_to(10u8); // 55
            OUT_X[0] = m;
            OUT_X[1] = m / 10u8; // 22
            OUT_X[2] = m % 10u8; // 1
            OUT_X[3] = (s & 0xFFu16) as u8; // 55
            OUT_X[4] = (s >> 8u16) as u8;   // 0
        }
    "#;
    for release in [false, true] {
        let vm = run_elf_on_vm(src, release);
        assert_eq!(vm.xram[0x0100], 221, "release={release}");
        assert_eq!(vm.xram[0x0101], 22, "release={release}");
        assert_eq!(vm.xram[0x0102], 1, "release={release}");
        assert_eq!(vm.xram[0x0103], 55, "release={release}");
        assert_eq!(vm.xram[0x0104], 0, "release={release}");
    }
}

#[test]
fn mcs51_vm_e2e_machine_pool_and_mixed_slices() {
    let src = r#"
        target board : mcs51(ch559) {
            space Data  : data  @ 0x08..0x7F;
            space IData : idata @ 0x80..0xFF;
            space XData : xdata @ 0x0000..0x17FF;
            stack IStack @ 0x80..0xFF;
        }

        #[space(XData)] static mut OUT_X: [u8; 4] @ 0x0120;

        fn sum_bytes(s: &const [u8]) -> u8 {
            let mut acc: u8 = 0u8;
            let mut i: u16 = 0u16;
            while i < s.len() {
                acc = acc +% s[i];
                i = i +% 1u16;
            }
            acc
        }

        pub fn main() {
            #[space(XData)]
            let mut buf: [u8; 3] = [10u8, 20u8, 30u8];
            let rom_s: &const [u8] = b"\x01\x02\x03\x04";
            OUT_X[0] = sum_bytes(rom_s);
            OUT_X[1] = sum_bytes(&buf);
        }
    "#;
    for release in [false, true] {
        let vm = run_elf_on_vm(src, release);
        assert_eq!(vm.xram[0x0120], 10, "release={release}");
        assert_eq!(vm.xram[0x0121], 60, "release={release}");
    }
}

/// Locals read after later stores, swapped, passed through calls, and used past loop exits must
/// survive every split of the frames across Data, IData, and XData.
#[test]
fn mcs51_vm_e2e_frames_survive_data_and_idata_pressure() {
    let body = r#"
        #[space(XData)] static mut OUT_X: [u8; 24] @ 0x0100;
        #[space(XData)] static mut SEED: [u8; 4] = [7u8, 3u8, 5u8, 9u8];

        fn put32(at: u8, v: u32) {
            OUT_X[at] = v as% u8;
            OUT_X[at +% 1u8] = (v >> 8u32) as% u8;
            OUT_X[at +% 2u8] = (v >> 16u32) as% u8;
            OUT_X[at +% 3u8] = (v >> 24u32) as% u8;
        }
        #[inline(never)]
        fn mix(a: u8, b: u16, c: u8, d: u32) -> u32 {
            let mut acc: u32 = d;
            let mut i: u8 = a;
            let mut x: u16 = b;
            while i != 0u8 {
                let old: u16 = x;
                x = x +% (c as u16);
                acc = (acc << 1u32) ^ (old as u32) ^ (x as u32);
                i = i -% 1u8;
            }
            acc
        }
        // `s` is read before `t` is stored; both are only passed on.
        #[inline(never)]
        fn args(k: u8) -> u32 {
            let mut s: u8 = k;
            let mut t: u8 = SEED[1];
            if k > 100u8 { s = 1u8; t = 2u8; }
            let first: u8 = s;
            s = t;
            t = first +% 1u8;
            mix(first, (s as u16) *% 300u16, t, 1u32)
        }
        // The exit edge observes the counter before its last decrement.
        #[inline(never)]
        fn countdown(n: u8) -> u8 {
            let mut i: u8 = n;
            let mut seen: u8 = 0u8;
            loop {
                seen = seen +% i;
                let next: u8 = i -% 1u8;
                if next == 0u8 { break; }
                i = next;
            }
            (seen << 1u8) +% i
        }
        #[inline(never)]
        fn outer(p: u8, q: u16, r: u32) -> u32 {
            let mut lo: u32 = r;
            let mut hi: u32 = (q as u32) *% 65537u32;
            let mut n: u8 = p;
            while n != 0u8 {
                let tmp: u32 = lo;
                lo = hi;
                hi = tmp +% mix(n, q +% (n as u16), p, lo);
                n = n -% 1u8;
            }
            lo ^ hi ^ (p as u32) ^ ((q as u32) << 8u32) ^ r
        }
        pub fn main() {
            put32(0u8, mix(SEED[0], 1000u16, SEED[2], 77u32));
            put32(4u8, args(SEED[0]));
            put32(8u8, args(200u8));
            put32(12u8, outer(SEED[2], 513u16, 0x01020304u32));
            OUT_X[16] = countdown(SEED[3]);
        }
    "#;
    fn mix(a: u8, b: u16, c: u8, d: u32) -> u32 {
        let (mut acc, mut x) = (d, b);
        for _ in 0..a {
            let old = x;
            x = x.wrapping_add(c.into());
            acc = (acc << 1) ^ u32::from(old) ^ u32::from(x);
        }
        acc
    }
    let outer = |p: u8, q: u16, r: u32| {
        let (mut lo, mut hi) = (r, u32::from(q).wrapping_mul(65537));
        for n in (1..=p).rev() {
            let tmp = lo;
            lo = hi;
            hi = tmp.wrapping_add(mix(n, q + u16::from(n), p, lo));
        }
        lo ^ hi ^ u32::from(p) ^ (u32::from(q) << 8) ^ r
    };
    let expected = [
        mix(7, 1000, 5, 77),
        mix(7, 900, 8, 1),
        mix(1, 600, 2, 1),
        outer(5, 513, 0x0102_0304),
    ];
    for (data, idata) in [(0x08, 0x80), (0x60, 0xC0), (0x70, 0xD0), (0x7C, 0xD0)] {
        let src = format!(
            "target board : mcs51(ch559) {{
                space Data  : data  @ 0x{data:02X}..0x7F;
                space IData : idata @ 0x{idata:02X}..0xFF;
                space XData : xdata @ 0x0000..0x17FF;
                stack IStack @ 0x{idata:02X}..0xFF;
            }}\n{body}"
        );
        for release in [false, true] {
            let vm = run_elf_on_vm(&src, release);
            for (i, want) in expected.iter().enumerate() {
                let at = 0x0100 + i * 4;
                let got = u32::from_le_bytes(vm.xram[at..at + 4].try_into().unwrap());
                assert_eq!(got, *want, "item {i}, data=0x{data:02X}, release={release}");
            }
            assert_eq!(vm.xram[0x0110], 91, "data=0x{data:02X}, release={release}");
        }
    }
}

#[test]
fn bank_switches_are_rejected() {
    let src = r#"
        target board : mcs51(ch559) {
            space Data  : data  @ 0x08..0x7F;
            space XData : xdata @ 0x0000..0x17FF;
            stack IStack @ 0x80..0xFF;
            bank_group W @ 0x4000..0x5FFF {
                bank B0 @ 0x4000..0x5FFF;
                bank B1 @ 0x4000..0x5FFF;
                switch(to) {
                    B0 => io_out(0x20, 0x00);
                    B1 => io_out(0x20, 0x01);
                }
            }
        }
        #[space(B1)] static mut V: u8;
        fn main() {
            with bank(B1) { V = 5u8; }
            loop {}
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front-end compile");
    for opts in [CompileOptions::debug(), CompileOptions::release()] {
        let err = compile_mcs51(&prog, opts).expect_err("must be rejected");
        assert!(err.contains("bank group `W`"), "{err}");
    }
}
