//! End-to-end Cortex-M33 synth/DSP hot-loop optimization tests (`#755`, `#759`, `#756`, `#757`)
//! verified on `ThumbVm`.

#[path = "support/thumb_vm.rs"]
#[allow(dead_code)]
mod thumb_vm;

use aun_arm::{CompileOptions, compile_arm};
use thumb_vm::{StopReason, ThumbVm};

const ISSUE755_SRC: &str = r#"
    target repro : arm(cortex_m33) {
        space XipFlash : code        @ 0x10000000..0x103FFFFF;
        space SramCode : sram_code   @ 0x20000000..0x2000FFFF;
        space SramData : ram         @ 0x20010000..0x2007FFFF;
        space ScratchX : state_frame @ 0x20080000..0x200807FF;
        stack Msp                    @ 0x20080800..0x20080FFF;
    }

    static mut PCM: [i16; 64] @ 0x20010000;
    static mut OUT: [i16; 32] @ 0x20010100;
    volatile static mut RES: u32 @ 0x20010200;

    #[inline(never)]
    #[hot]
    fn render_osc_16bit_fast(
        pos_hi_in: u32,
        pos_lo_in: u32,
        inc_hi: u32,
        inc_lo: u32,
    ) -> u32 {
        let mut pos_hi: u32 = pos_hi_in;
        let mut pos_lo: u32 = pos_lo_in;
        for n in 0u32..32u32 {
            let b0: u32 = pos_hi -% 1u32;
            let s0: i32 = PCM[b0] as i32;
            let s1: i32 = PCM[b0 +% 1u32] as i32;
            let s2: i32 = PCM[b0 +% 2u32] as i32;
            let s3: i32 = PCM[b0 +% 3u32] as i32;

            let f: i32 = (pos_lo >> 17u32) as i32;
            let c1: i32 = (s2 -% s0) >> 1i32;
            let c2: i32 = s0 -% ((s1 *% 5i32) >> 1i32) +% (s2 << 1i32) -% (s3 >> 1i32);
            let c3: i32 = (((s1 -% s2) *% 3i32) +% s3 -% s0) >> 1i32;
            let t1: i32 = ((c3 *% f) >> 15i32) +% c2;
            let t2: i32 = ((t1 *% f) >> 15i32) +% c1;
            let y: i32 = ((t2 *% f) >> 15i32) +% s1;
            let clamped: i32 = if y > 32767i32 {
                32767i32
            } else if y < -32768i32 {
                -32768i32
            } else {
                y
            };
            OUT[n] = clamped as i16;

            let next_lo: u32 = pos_lo +% inc_lo;
            let carry: u32 = if next_lo < pos_lo { 1u32 } else { 0u32 };
            pos_lo = next_lo;
            pos_hi = pos_hi +% inc_hi +% carry;
        }
        pos_hi
    }

    pub fn main() {
        for i in 0u32..64u32 {
            PCM[i] = ((i as i32) *% 512i32 -% 16000i32) as i16;
        }
        let end_hi = render_osc_16bit_fast(2u32, 0x4000_0000u32, 1u32, 0x8000_0000u32);
        let mut sum: u32 = end_hi;
        for i in 0u32..32u32 {
            sum = sum +% ((OUT[i] as i32) as u32);
        }
        RES = sum;
    }
"#;

#[test]
fn arm_e2e_issue755_catmull_rom_bias_hoist_adc_and_unroll() {
    let prog = aun_front::compile_str(0, ISSUE755_SRC).expect("frontend");
    let out = compile_arm(&prog, CompileOptions::release()).expect("arm compile");

    let fn_asm = out
        .asm_listing
        .split("// fn render_osc_16bit_fast ")
        .nth(1)
        .expect("render_osc_16bit_fast label")
        .split("\n.align 2\n")
        .next()
        .unwrap();

    // 1. Efficiency-based auto-unroll on `#[hot]` 32-iter loop must emit multiple `strh` stores per iteration,
    //    and `adc` must not be preceded by a redundant `mov` copy.
    let strh_count = fn_asm.matches("strh ").count();
    assert!(
        strh_count >= 2,
        "expected #[hot] 32-iter Catmull-Rom loop to unroll >= 2x (got {strh_count} strh):\n{fn_asm}"
    );
    assert!(
        fn_asm.contains("adc "),
        "expected 64-bit phase accumulator `adc` (#755):\n{fn_asm}"
    );
    assert!(
        !fn_asm.contains("mov r1, r0\n    adc "),
        "expected no redundant `mov` before `adc` (#755):\n{fn_asm}"
    );

    // 3. Execute on ThumbVm and verify bit-exact result against Rust reference.
    let mut vm = ThumbVm::new();
    vm.load_flash(&out.resident_bin);
    let stop = vm.run(200_000);
    assert!(
        matches!(stop, StopReason::HaltLoop(_)),
        "VM failed: {stop:?}"
    );

    let mut pcm = [0i16; 64];
    for (i, slot) in pcm.iter_mut().enumerate() {
        *slot = ((i as i32).wrapping_mul(512).wrapping_sub(16000)) as i16;
    }
    let mut pos_hi = 2u32;
    let mut pos_lo = 0x4000_0000u32;
    let inc_hi = 1u32;
    let inc_lo = 0x8000_0000u32;
    let mut expected_out = [0i16; 32];
    for slot in &mut expected_out {
        let b0 = pos_hi.wrapping_sub(1) as usize;
        let s0 = pcm[b0] as i32;
        let s1 = pcm[b0 + 1] as i32;
        let s2 = pcm[b0 + 2] as i32;
        let s3 = pcm[b0 + 3] as i32;
        let f = (pos_lo >> 17) as i32;
        let c1 = (s2.wrapping_sub(s0)) >> 1;
        let c2 = s0
            .wrapping_sub(s1.wrapping_mul(5) >> 1)
            .wrapping_add(s2 << 1)
            .wrapping_sub(s3 >> 1);
        let c3 = ((s1.wrapping_sub(s2))
            .wrapping_mul(3)
            .wrapping_add(s3)
            .wrapping_sub(s0))
            >> 1;
        let t1 = ((c3.wrapping_mul(f)) >> 15).wrapping_add(c2);
        let t2 = ((t1.wrapping_mul(f)) >> 15).wrapping_add(c1);
        let y = ((t2.wrapping_mul(f)) >> 15).wrapping_add(s1);
        *slot = y.clamp(-32768, 32767) as i16;
        let (next_lo, carry) = pos_lo.overflowing_add(inc_lo);
        pos_lo = next_lo;
        pos_hi = pos_hi.wrapping_add(inc_hi).wrapping_add(u32::from(carry));
    }
    let mut expected_sum = pos_hi;
    for &v in &expected_out {
        expected_sum = expected_sum.wrapping_add((v as i32) as u32);
    }
    assert_eq!(
        vm.read32(0x2001_0200),
        expected_sum,
        "Catmull-Rom VM output mismatch"
    );
}
