//! End-to-end Cortex-M33 DSP lowering tests (`smulwb` / `smlawb` selection) on `ThumbVm`.

#[path = "support/thumb_vm.rs"]
#[allow(dead_code)]
mod thumb_vm;

use aun_arm::{CompileOptions, compile_arm};
use thumb_vm::{StopReason, ThumbVm};

#[test]
fn rp2350_e2e_issue503_ranged_wrapping_mul_shr16_lowers_to_smulwb_smlawb() {
    let src = r#"
        target pico2 : arm(cortex_m33) {
            space XipFlash @ 0x10000000..0x103FFFFF;
            space SramData @ 0x20000000..0x2007FFFF;
            space ScratchX @ 0x20080000..0x20080FFF;
            stack Msp      @ 0x20081000..0x20081FFF;
        }

        static mut OUT: [u32; 8] @ 0x20011900;

        // `g` is range-annotated, so `x * g` provably fits in i32: wrapping == exact.
        #[inline(never)]
        fn ranged_mul(x: i16, g: i32 in 0..=65536) -> i32 {
            ((x as i32) *% g) >> 16i32
        }

        #[inline(never)]
        fn ranged_mac(acc: i32, x: i16, g: i32 in 0..=65536) -> i32 {
            acc +% (((x as i32) *% g) >> 16i32)
        }

        // No range on `g`: the 32-bit product may wrap and must keep wrapping semantics.
        #[inline(never)]
        fn wrapping_mul(x: i16, g: i32) -> i32 {
            ((x as i32) *% g) >> 16i32
        }

        pub fn main() {
            OUT[0] = ranged_mul(-32767i16, 65536i32) as u32;
            OUT[1] = ranged_mul(12345i16, 40000i32) as u32;
            OUT[2] = ranged_mac(1000i32, -20000i16, 65536i32) as u32;
            OUT[3] = wrapping_mul(30000i16, 0x7FFF_FFFFi32) as u32;
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front-end compile #503");
    let out = compile_arm(&prog, CompileOptions::release()).expect("compile_arm #503");
    let asm = &out.asm_listing;
    let body = |name: &str| -> String {
        let start = asm.find(&format!("// fn {name}")).expect(name);
        let rest = &asm[start + 1..];
        let end = rest.find("// fn ").unwrap_or(rest.len());
        rest[..end].to_string()
    };
    assert!(
        body("ranged_mul").contains("smulwb "),
        "issue #503: expected `smulwb` for ranged (x *% g) >> 16:\n{asm}"
    );
    assert!(
        body("ranged_mac").contains("smlawb "),
        "issue #503: expected `smlawb` for acc + ranged (x *% g) >> 16:\n{asm}"
    );
    assert!(
        !body("wrapping_mul").contains("smulwb "),
        "issue #503: unranged (x *% g) >> 16 must keep 32-bit wrapping semantics:\n{asm}"
    );

    let mut vm = ThumbVm::new();
    vm.load_flash(&out.resident_bin);
    let stop = vm.run(200_000);
    assert!(matches!(stop, StopReason::HaltLoop(_)), "got {stop:?}");
    assert_eq!(vm.read32(0x2001_1900) as i32, -32767);
    assert_eq!(
        vm.read32(0x2001_1904) as i32,
        ((12345i64 * 40000) >> 16) as i32
    );
    assert_eq!(vm.read32(0x2001_1908) as i32, 1000 - 20000);
    assert_eq!(
        vm.read32(0x2001_190C) as i32,
        30000i32.wrapping_mul(0x7FFF_FFFF) >> 16
    );
}
