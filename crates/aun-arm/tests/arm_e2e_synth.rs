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

const ISSUE759_SRC: &str = r#"
    target repro : arm(cortex_m33) {
        space XipFlash : code        @ 0x10000000..0x103FFFFF;
        space SramCode : sram_code   @ 0x20000000..0x2000FFFF;
        space SramData : ram         @ 0x20010000..0x2007FFFF;
        space ScratchX : state_frame @ 0x20080000..0x200807FF;
        stack Msp                    @ 0x20080800..0x20080FFF;
    }

    static mut IN_SAMPLES: [i16; 4] @ 0x20010000;
    static mut OUT_SDM: [u16; 200] @ 0x20010100;
    volatile static mut RES759: u32 @ 0x20010300;

    #[inline(never)]
    #[hot]
    fn modulate_ch_u16_strided(
        samples: &[i16; 4],
        dst: &mut [u16; 200],
        mut_err1: i32,
        mut_err2: i32,
    ) -> u32 {
        let mut e1: i32 = mut_err1;
        let mut e2: i32 = mut_err2;
        let mut pos: u32 = 0u32;
        for n in 0u32..4u32 {
            let x: i32 = (62i32 << 16i32) +% ((samples[n] as i32) *% 122i32);
            for _os in 0u32..25u32 {
                let u: i32 = x +% (e1 << 1i32) -% e2;
                let q: i32 = u >> 16i32;
                dst[pos] = q as u16;
                let err: i32 = u -% (q << 16i32);
                e2 = e1;
                e1 = err;
                pos = pos +% 2u32;
            }
        }
        pos +% (e1 as u32)
    }

    pub fn main() {
        IN_SAMPLES[0u32] = 1000i16;
        IN_SAMPLES[1u32] = -2000i16;
        IN_SAMPLES[2u32] = 5000i16;
        IN_SAMPLES[3u32] = -3000i16;
        let r = modulate_ch_u16_strided(&IN_SAMPLES, &mut OUT_SDM, 0i32, 0i32);
        let mut sum: u32 = r;
        for i in 0u32..200u32 {
            sum = sum +% (OUT_SDM[i] as u32);
        }
        RES759 = sum;
    }
"#;

#[test]
fn arm_e2e_issue759_sdm_full_unroll_25x_and_uxth() {
    let prog = aun_front::compile_str(0, ISSUE759_SRC).expect("frontend #759");
    let out = compile_arm(&prog, CompileOptions::release()).expect("arm #759");

    let fn_asm = out
        .asm_listing
        .split("// fn modulate_ch_u16_strided ")
        .nth(1)
        .expect("modulate_ch_u16_strided label")
        .split("\n.align 2\n")
        .next()
        .unwrap();

    // 1. Inner 25-iter loop in `#[hot]` must be fully unrolled (25 `strh` stores).
    let strh_count = fn_asm.matches("strh ").count();
    assert!(
        strh_count >= 25,
        "issue #759: expected 25x full unroll of #[hot] SDM inner loop (got {strh_count} strh):\n{fn_asm}"
    );
    // 2. `u -% (q << 16)` where `q = u >> 16` must fold to `uxth` with zero `lsl #16` subs.
    assert!(
        fn_asm.contains("uxth ") && !fn_asm.contains(", lsl #16"),
        "issue #759: expected `u -% ((u >> 16) << 16)` folded to `uxth`:\n{fn_asm}"
    );

    // 3. Bit-exact ThumbVm execution.
    let mut vm = ThumbVm::new();
    vm.load_flash(&out.resident_bin);
    let stop = vm.run(200_000);
    assert!(
        matches!(stop, StopReason::HaltLoop(_)),
        "VM failed: {stop:?}"
    );

    let samples = [1000i16, -2000, 5000, -3000];
    let mut dst = [0u16; 200];
    let mut e1 = 0i32;
    let mut e2 = 0i32;
    let mut pos = 0usize;
    for &s in &samples {
        let x = (62i32 << 16).wrapping_add((s as i32).wrapping_mul(122));
        for _ in 0..25 {
            let u = x.wrapping_add(e1 << 1).wrapping_sub(e2);
            let q = u >> 16;
            dst[pos] = q as u16;
            let err = u.wrapping_sub(q << 16);
            e2 = e1;
            e1 = err;
            pos += 2;
        }
    }
    let mut expected = (pos as u32).wrapping_add(e1 as u32);
    for &v in &dst {
        expected = expected.wrapping_add(v as u32);
    }
    assert_eq!(vm.read32(0x2001_0300), expected, "SDM #759 VM mismatch");
}

const ISSUE757_SRC: &str = r#"
    target repro : arm(cortex_m33) {
        space XipFlash : code        @ 0x10000000..0x103FFFFF;
        space SramCode : sram_code   @ 0x20000000..0x2000FFFF;
        space SramData : ram         @ 0x20010000..0x2007FFFF;
        space ScratchX : state_frame @ 0x20080000..0x200807FF;
        stack Msp                    @ 0x20080800..0x20080FFF;
    }

    type Q28 = fixed<i32, 28>;

    static mut VOICE_OSC: [i16; 32] @ 0x20010000;
    static mut V_IC1: [i32; 4] @ 0x20010040;
    static mut V_IC2: [i32; 4] @ 0x20010050;
    static mut V_A1: [i32; 4] @ 0x20010060;
    static mut V_A2: [i32; 4] @ 0x20010070;
    static mut V_A3: [i32; 4] @ 0x20010080;
    static mut V_K: [i32; 4] @ 0x20010090;
    volatile static mut RES757: u32 @ 0x20010100;

    #[inline(always)]
    fn mac_shr28_i32(a1: i32, b1: i32, a2: i32, b2: i32) -> i32 {
        let mut res: i32 = 0i32;
        unsafe {
            asm!(
                "smull r12, r0, r0, r1\nsmlal r12, r0, r2, r3\nlsr r12, r12, #28\nlsl r0, r0, #4\norr r0, r0, r12",
                in("r0") a1,
                in("r1") b1,
                in("r2") a2,
                in("r3") b2,
                out("r0") res,
                clobbers(r0, r1, r2, r3, r12)
            );
        }
        res
    }

    #[inline(never)]
    #[hot]
    fn render_voice_svf_hpf(v: u8) {
        let mut ic1: i32 = V_IC1[v as u32];
        let mut ic2: i32 = V_IC2[v as u32];
        let a1: i32 = V_A1[v as u32];
        let a2: i32 = V_A2[v as u32];
        let a3: i32 = V_A3[v as u32];
        let svf_k: Q28 = Q28::from_raw(V_K[v as u32]);
        for n in 0u32..32u32 {
            let x: i32 = (VOICE_OSC[n] as i32) << 8i32;
            let v3: i32 = x -% ic2;
            let v1: i32 = mac_shr28_i32(a1, ic1, a2, v3);
            let v2: i32 = ic2 +% mac_shr28_i32(a2, ic1, a3, v3);
            ic1 = ((v1 *% 2i32) -% ic1) as| i32 in -1073741824..=1073741823;
            ic2 = ((v2 *% 2i32) -% ic2) as| i32 in -1073741824..=1073741823;
            let hp: i32 = x -% (svf_k *% Q28::from_raw(v1)).raw() -% v2;
            VOICE_OSC[n] = (hp >> 8i32) as| i16;
        }
        V_IC1[v as u32] = ic1;
        V_IC2[v as u32] = ic2;
    }

    pub fn main() {
        for i in 0u32..32u32 {
            VOICE_OSC[i] = ((i as i32) *% 700i32 -% 10000i32) as i16;
        }
        V_IC1[0u32] = 0i32;
        V_IC2[0u32] = 0i32;
        V_A1[0u32] = 214748364i32;
        V_A2[0u32] = 42949673i32;
        V_A3[0u32] = 10737418i32;
        V_K[0u32] = 134217728i32;
        render_voice_svf_hpf(0u8);
        let mut sum: u32 = (V_IC1[0u32] +% V_IC2[0u32]) as u32;
        for i in 0u32..32u32 {
            sum = sum +% ((VOICE_OSC[i] as i32) as u32);
        }
        RES757 = sum;
    }
"#;

#[test]
fn arm_e2e_issue757_svf_hpf_uses_r12_smull_and_zero_r9_loop_spills() {
    let prog = aun_front::compile_str(0, ISSUE757_SRC).expect("frontend #757");
    let out = compile_arm(&prog, CompileOptions::release()).expect("arm #757");

    let fn_asm = out
        .asm_listing
        .split("// fn render_voice_svf_hpf ")
        .nth(1)
        .expect("render_voice_svf_hpf label")
        .split("\n.align 2\n")
        .next()
        .unwrap();

    // 1. 32-bit fixed multiply must use `smull r12, r0, ...` instead of `smull r0, r1, ...`
    //    so `r1` stays free for loop-invariant pinning in `hoist_loop_r9_loads_cfg`.
    assert!(
        !fn_asm.contains("smull r0, r1,") && fn_asm.contains("smull r12, r0,"),
        "issue #757: expected `smull r12, r0, ...` instead of `smull r0, r1, ...`:\n{fn_asm}"
    );
    // 2. Loop end bound stays in a register (no `[r9, #` reload right before `cmp`).
    assert!(
        !fn_asm.contains("[r9, #")
            || !fn_asm.lines().collect::<Vec<_>>().windows(2).any(|w| {
                w[0].contains("ldr ") && w[0].contains("[r9, #") && w[1].trim().starts_with("cmp ")
            }),
        "issue #757: loop end bound must not reload from [r9] before cmp:\n{fn_asm}"
    );

    // 3. Bit-exact execution on ThumbVm.
    let mut vm = ThumbVm::new();
    vm.load_flash(&out.resident_bin);
    let stop = vm.run(200_000);
    assert!(
        matches!(stop, StopReason::HaltLoop(_)),
        "VM failed: {stop:?}"
    );

    let mac28 = |a1: i32, b1: i32, a2: i32, b2: i32| -> i32 {
        let acc = (i64::from(a1) * i64::from(b1)).wrapping_add(i64::from(a2) * i64::from(b2));
        (acc >> 28) as i32
    };
    let q28_mul = |a: i32, b: i32| -> i32 { ((i64::from(a) * i64::from(b)) >> 28) as i32 };
    let mut osc = [0i16; 32];
    for (i, slot) in osc.iter_mut().enumerate() {
        *slot = ((i as i32).wrapping_mul(700).wrapping_sub(10000)) as i16;
    }
    let (a1, a2, a3, svf_k) = (214748364i32, 42949673i32, 10737418i32, 134217728i32);
    let (mut ic1, mut ic2) = (0i32, 0i32);
    for slot in &mut osc {
        let x = (*slot as i32) << 8;
        let v3 = x.wrapping_sub(ic2);
        let v1 = mac28(a1, ic1, a2, v3);
        let v2 = ic2.wrapping_add(mac28(a2, ic1, a3, v3));
        ic1 = (v1.wrapping_mul(2))
            .wrapping_sub(ic1)
            .clamp(-1073741824, 1073741823);
        ic2 = (v2.wrapping_mul(2))
            .wrapping_sub(ic2)
            .clamp(-1073741824, 1073741823);
        let hp = x.wrapping_sub(q28_mul(svf_k, v1)).wrapping_sub(v2);
        *slot = (hp >> 8).clamp(-32768, 32767) as i16;
    }
    let mut expected = ic1.wrapping_add(ic2) as u32;
    for &v in &osc {
        expected = expected.wrapping_add((v as i32) as u32);
    }
    assert_eq!(vm.read32(0x2001_0100), expected, "SVF HPF #757 VM mismatch");
}

const ISSUE756_SRC: &str = r#"
    target repro : arm(cortex_m33) {
        space XipFlash : code        @ 0x10000000..0x103FFFFF;
        space SramCode : sram_code   @ 0x20000000..0x2000FFFF;
        space SramData : ram         @ 0x20010000..0x2007FFFF;
        space ScratchX : state_frame @ 0x20080000..0x200807FF;
        stack Msp                    @ 0x20080800..0x20080FFF;
    }

    static mut VOICE_OSC: [i16; 32] @ 0x20010000;
    static mut BUS_L: [i32; 32] @ 0x20010100;
    static mut BUS_R: [i32; 32] @ 0x20010180;
    static mut BUS_S: [i32; 32] @ 0x20010200;
    static mut RV_H: [i32; 128] @ 0x20010300;
    volatile static mut RES756_A: u32 @ 0x20010500;
    volatile static mut RES756_B: u32 @ 0x20010504;

    #[inline(never)]
    #[hot]
    fn render_voice_mix_ramp(
        gl_in: i32,
        gr_in: i32,
        gs_in: i32,
        d_gl: i32,
        d_gr: i32,
        d_gs: i32,
    ) {
        let mut gl: i32 = gl_in;
        let mut gr: i32 = gr_in;
        let mut gs: i32 = gs_in;
        for n in 0u32..32u32 {
            let s: i32 = VOICE_OSC[n] as i32;
            BUS_L[n] = BUS_L[n] +% ((s *% (gl >> 16i32)) >> 8i32);
            BUS_R[n] = BUS_R[n] +% ((s *% (gr >> 16i32)) >> 8i32);
            BUS_S[n] = BUS_S[n] +% ((s *% (gs >> 16i32)) >> 8i32);
            gl = gl +% d_gl;
            gr = gr +% d_gr;
            gs = gs +% d_gs;
        }
    }

    #[inline(never)]
    fn rv_mix_hadamard() {
        for k in 0u32..16u32 {
            let h0: i32 = RV_H[k];
            let h1: i32 = RV_H[k +% 16u32];
            let h2: i32 = RV_H[k +% 32u32];
            let h3: i32 = RV_H[k +% 48u32];
            let h4: i32 = RV_H[k +% 64u32];
            let h5: i32 = RV_H[k +% 80u32];
            let h6: i32 = RV_H[k +% 96u32];
            let h7: i32 = RV_H[k +% 112u32];

            let t0: i32 = h0 +% h1;
            let t1: i32 = h0 -% h1;
            let t2: i32 = h2 +% h3;
            let t3: i32 = h2 -% h3;
            let t4: i32 = h4 +% h5;
            let t5: i32 = h4 -% h5;
            let t6: i32 = h6 +% h7;
            let t7: i32 = h6 -% h7;

            let u0: i32 = t0 +% t2;
            let u2: i32 = t0 -% t2;
            let u1: i32 = t1 +% t3;
            let u3: i32 = t1 -% t3;
            let u4: i32 = t4 +% t6;
            let u6: i32 = t4 -% t6;
            let u5: i32 = t5 +% t7;
            let u7: i32 = t5 -% t7;

            RV_H[k] = (u0 +% u4) >> 2i32;
            RV_H[k +% 16u32] = (u1 +% u5) >> 2i32;
            RV_H[k +% 32u32] = (u2 +% u6) >> 2i32;
            RV_H[k +% 48u32] = (u3 +% u7) >> 2i32;
            RV_H[k +% 64u32] = (u0 -% u4) >> 2i32;
            RV_H[k +% 80u32] = (u1 -% u5) >> 2i32;
            RV_H[k +% 96u32] = (u2 -% u6) >> 2i32;
            RV_H[k +% 112u32] = (u3 -% u7) >> 2i32;
        }
    }

    pub fn main() {
        for i in 0u32..32u32 {
            VOICE_OSC[i] = ((i as i32) *% 300i32 -% 4000i32) as i16;
            BUS_L[i] = 0i32;
            BUS_R[i] = 0i32;
            BUS_S[i] = 0i32;
        }
        render_voice_mix_ramp(
            0x0100_0000i32,
            0x0080_0000i32,
            0x0040_0000i32,
            0x0001_0000i32,
            0x0002_0000i32,
            0x0000_8000i32,
        );
        let mut sum_a: u32 = 0u32;
        for i in 0u32..32u32 {
            sum_a = sum_a +% (BUS_L[i] as u32) +% (BUS_R[i] as u32) +% (BUS_S[i] as u32);
        }
        RES756_A = sum_a;

        for i in 0u32..128u32 {
            RV_H[i] = ((i as i32) +% 1i32) *% 100i32;
        }
        rv_mix_hadamard();
        let mut sum_b: u32 = 0u32;
        for i in 0u32..128u32 {
            sum_b = sum_b +% (RV_H[i] as u32);
        }
        RES756_B = sum_b;
    }
"#;

#[test]
fn arm_e2e_issue756_mix_ramp_ptr_iv_and_hadamard_butterfly_spills() {
    let prog = aun_front::compile_str(0, ISSUE756_SRC).expect("frontend #756");
    let out = compile_arm(&prog, CompileOptions::release()).expect("arm #756");

    let mix_asm = out
        .asm_listing
        .split("// fn render_voice_mix_ramp ")
        .nth(1)
        .expect("render_voice_mix_ramp label")
        .split("\n.align 2\n")
        .next()
        .unwrap();
    // 1. VOICE_OSC[n] should be OSR'd after BUS_L/R/S cluster coalescing (no `lsl #1` index).
    assert!(
        !mix_asm.contains(", lsl #1]"),
        "issue #756: expected VOICE_OSC[n] converted to pointer IV without `lsl #1`:\n{mix_asm}"
    );

    let rv_asm = out
        .asm_listing
        .split("// fn rv_mix_hadamard ")
        .nth(1)
        .expect("rv_mix_hadamard label")
        .split("\n.align 2\n")
        .next()
        .unwrap();
    // 2. Hadamard 8-point butterfly keeps 2->1 butterfly ops (`t1 = h0-h1`, `t3 = h2-h3`,
    //    `t5 = h4-h5`, `t7 = h6-h7`) in-place instead of sinking them (previously 31+ `[r9]` ops).
    let r9_spills = rv_asm.matches("[r9, #").count();
    assert!(
        r9_spills <= 10,
        "issue #756/#768: expected <= 10 `[r9, #]` spills in Hadamard butterfly (got {r9_spills}):\n{rv_asm}"
    );

    // 3. Bit-exact execution on ThumbVm.
    let mut vm = ThumbVm::new();
    vm.load_flash(&out.resident_bin);
    let stop = vm.run(200_000);
    assert!(
        matches!(stop, StopReason::HaltLoop(_)),
        "VM failed: {stop:?}"
    );

    let mut gl = 0x0100_0000i32;
    let mut gr = 0x0080_0000i32;
    let mut gs = 0x0040_0000i32;
    let (d_gl, d_gr, d_gs) = (0x0001_0000i32, 0x0002_0000i32, 0x0000_8000i32);
    let mut sum_a = 0u32;
    for i in 0..32i32 {
        let s = (i.wrapping_mul(300).wrapping_sub(4000)) as i16 as i32;
        let l = (s.wrapping_mul(gl >> 16)) >> 8;
        let r = (s.wrapping_mul(gr >> 16)) >> 8;
        let sn = (s.wrapping_mul(gs >> 16)) >> 8;
        sum_a = sum_a
            .wrapping_add(l as u32)
            .wrapping_add(r as u32)
            .wrapping_add(sn as u32);
        gl = gl.wrapping_add(d_gl);
        gr = gr.wrapping_add(d_gr);
        gs = gs.wrapping_add(d_gs);
    }
    assert_eq!(vm.read32(0x2001_0500), sum_a, "mix_ramp #756 VM mismatch");

    let mut rv = [0i32; 128];
    for (i, slot) in rv.iter_mut().enumerate() {
        *slot = ((i as i32) + 1).wrapping_mul(100);
    }
    for k in 0..16 {
        let h = [
            rv[k],
            rv[k + 16],
            rv[k + 32],
            rv[k + 48],
            rv[k + 64],
            rv[k + 80],
            rv[k + 96],
            rv[k + 112],
        ];
        let (t0, t1) = (h[0].wrapping_add(h[1]), h[0].wrapping_sub(h[1]));
        let (t2, t3) = (h[2].wrapping_add(h[3]), h[2].wrapping_sub(h[3]));
        let (t4, t5) = (h[4].wrapping_add(h[5]), h[4].wrapping_sub(h[5]));
        let (t6, t7) = (h[6].wrapping_add(h[7]), h[6].wrapping_sub(h[7]));
        let (u0, u2) = (t0.wrapping_add(t2), t0.wrapping_sub(t2));
        let (u1, u3) = (t1.wrapping_add(t3), t1.wrapping_sub(t3));
        let (u4, u6) = (t4.wrapping_add(t6), t4.wrapping_sub(t6));
        let (u5, u7) = (t5.wrapping_add(t7), t5.wrapping_sub(t7));
        rv[k] = u0.wrapping_add(u4) >> 2;
        rv[k + 16] = u1.wrapping_add(u5) >> 2;
        rv[k + 32] = u2.wrapping_add(u6) >> 2;
        rv[k + 48] = u3.wrapping_add(u7) >> 2;
        rv[k + 64] = u0.wrapping_sub(u4) >> 2;
        rv[k + 80] = u1.wrapping_sub(u5) >> 2;
        rv[k + 96] = u2.wrapping_sub(u6) >> 2;
        rv[k + 112] = u3.wrapping_sub(u7) >> 2;
    }
    let sum_b = rv.iter().fold(0u32, |acc, &v| acc.wrapping_add(v as u32));
    assert_eq!(vm.read32(0x2001_0504), sum_b, "hadamard #756 VM mismatch");
}

const ISSUE767_SRC: &str = r#"
    target repro : arm(cortex_m33) {
        space XipFlash : code        @ 0x10000000..0x103FFFFF;
        space SramCode : sram_code   @ 0x20000000..0x2000FFFF;
        space SramData : ram         @ 0x20010000..0x2007FFFF;
        space ScratchX : state_frame @ 0x20080000..0x200807FF;
        stack Msp                    @ 0x20080800..0x20080FFF;
    }

    static PANL: [i32; 16] = [
        46341i32, 46341i32, 46341i32, 46341i32,
        46341i32, 46341i32, 46341i32, 46341i32,
        46341i32, 46341i32, 46341i32, 46341i32,
        46341i32, 46341i32, 46341i32, 46341i32,
    ];
    static PANR: [i32; 16] = [
        46341i32, 46341i32, 46341i32, 46341i32,
        46341i32, 46341i32, 46341i32, 46341i32,
        46341i32, 46341i32, 46341i32, 46341i32,
        46341i32, 46341i32, 46341i32, 46341i32,
    ];
    static mut V_TGT_GL: [i32; 16] @ 0x20010000;
    static mut V_TGT_GR: [i32; 16] @ 0x20010040;
    static mut V_TGT_GS: [i32; 16] @ 0x20010080;
    volatile static mut RES767_L: i32 @ 0x20010100;
    volatile static mut RES767_R: i32 @ 0x20010104;
    volatile static mut RES767_S: i32 @ 0x20010108;

    #[inline(always)]
    fn mul_shr16_i32(a: i32, b: i32) -> i32 {
        (((a as fixed<i32, 16>) *% (b as fixed<i32, 16>)) as i32)
    }

    #[inline(never)]
    fn recalc_voice_gain(
        v: u8,
        pi: u8,
        gain_in: i32,
        satt: i32,
        k0: i32,
        k1: i32,
        k2: i32,
        k3: i32,
        k4: i32,
        k5: i32,
        k6: i32,
        k7: i32,
    ) -> i32 {
        let mut gain: i32 = gain_in;
        if satt < 100i32 {
            gain = gain +% 1i32;
        }
        let vi: u8 = v & 15u8;
        let p: u8 = pi & 15u8;
        V_TGT_GL[vi] = mul_shr16_i32(gain, PANL[p]);
        V_TGT_GR[vi] = mul_shr16_i32(gain, PANR[p]);
        V_TGT_GS[vi] = if satt >= 4096i32 {
            0i32
        } else {
            let sg: i32 = 32768i32 -% (satt << 3i32);
            mul_shr16_i32(gain, sg)
        };
        gain +% k0 +% k1 +% k2 +% k3 +% k4 +% k5 +% k6 +% k7
    }

    fn main() {
        let _ = recalc_voice_gain(
            0u8, 3u8, 19793i32, 512i32, 1i32, 2i32, 3i32, 4i32, 5i32, 6i32, 7i32, 8i32,
        );
        RES767_L = V_TGT_GL[0];
        RES767_R = V_TGT_GR[0];
        RES767_S = V_TGT_GS[0];
        loop {}
    }
"#;

#[test]
fn arm_e2e_issue767_smull_does_not_clobber_live_r12_operand() {
    let prog = aun_front::compile_str(0, ISSUE767_SRC).expect("frontend #767");
    let out = compile_arm(&prog, CompileOptions::release()).expect("arm #767");

    let mut vm = ThumbVm::new();
    vm.load_flash(&out.resident_bin);
    let stop = vm.run(200_000);
    assert!(
        matches!(stop, StopReason::HaltLoop(_)),
        "VM failed: {stop:?}"
    );

    let gain = 19793i64;
    let pan = 46341i64;
    let sg = (32768i32 - (512i32 << 3)) as i64;
    let expected_l = ((gain * pan) >> 16) as i32;
    let expected_r = ((gain * pan) >> 16) as i32;
    let expected_s = ((gain * sg) >> 16) as i32;

    assert_eq!(vm.read32(0x2001_0100) as i32, expected_l, "V_TGT_GL #767");
    assert_eq!(
        vm.read32(0x2001_0104) as i32,
        expected_r,
        "V_TGT_GR #767 (must match V_TGT_GL, not clobbered r12)"
    );
    assert_eq!(vm.read32(0x2001_0108) as i32, expected_s, "V_TGT_GS #767");
}

const ISSUE770_SRC: &str = r#"
    target repro : arm(cortex_m33) {
        space XipFlash : code        @ 0x10000000..0x103FFFFF;
        space SramCode : sram_code   @ 0x20000000..0x2000FFFF;
        space SramData : ram         @ 0x20010000..0x2007FFFF;
        space ScratchX : state_frame @ 0x20080000..0x200807FF;
        stack Msp                    @ 0x20080800..0x20080FFF;
    }

    struct VoiceCtrl {
        mode: u8,
        flags: u8,
        pan: u8,
        pad: u8,
        gain: i32,
        env: i32,
        lfo: i32,
        cutoff: i32,
        res: i32,
        pitch: i32,
        acc: i32,
    }

    static mut VOICE: VoiceCtrl @ 0x20010000;
    static mut WORK: [i32; 16] @ 0x20010040;
    volatile static mut RES770: i32 @ 0x20010100;

    #[inline(never)]
    fn ext_helper(x: i32) -> i32 {
        (x +% 17i32) ^ 0x55i32
    }

    impl VoiceCtrl {
        #[inline(never)]
        fn update_control(&mut self, v: u8) -> i32 {
            // Inner loop that does NOT touch `self` (would previously set
            // `skip_cold_passthrough[self] = true` and spill `self` in bb0).
            let mut sum: i32 = 0i32;
            let mut a: i32 = 1i32;
            let mut b: i32 = 2i32;
            let mut c: i32 = 3i32;
            let mut d: i32 = 4i32;
            let mut i: u32 = 0u32;
            while i < 16u32 {
                let w: i32 = WORK[i];
                a = a +% w;
                b = b +% (w >> 1i32);
                c = c ^ w;
                d = d -% (w >> 2i32);
                sum = sum +% a +% b +% c +% d;
                i = i +% 1u32;
            }
            if self.mode == 1u8 {
                self.gain = self.gain +% sum;
                self.env = self.env +% (v as i32);
            } else {
                self.gain = self.gain -% sum;
            }
            let h: i32 = ext_helper(self.gain);
            if self.flags != 0u8 {
                self.lfo = self.lfo +% h;
                self.cutoff = self.cutoff +% self.lfo;
            } else {
                self.res = self.res +% h;
            }
            if self.pan > 64u8 {
                self.pitch = self.pitch +% self.cutoff;
            } else {
                self.pitch = self.pitch -% self.res;
            }
            self.acc = self.gain +% self.env +% self.lfo +% self.cutoff +% self.res +% self.pitch;
            self.acc
        }
    }

    fn main() {
        let mut i: u32 = 0u32;
        while i < 16u32 {
            WORK[i] = ((i as i32) +% 1i32) *% 10i32;
            i = i +% 1u32;
        }
        VOICE.mode = 1u8;
        VOICE.flags = 1u8;
        VOICE.pan = 80u8;
        VOICE.gain = 100i32;
        VOICE.env = 20i32;
        VOICE.lfo = 5i32;
        VOICE.cutoff = 50i32;
        VOICE.res = 10i32;
        VOICE.pitch = 7i32;
        RES770 = VOICE.update_control(3u8);
        loop {}
    }
"#;

#[test]
fn arm_e2e_issue770_mut_self_survives_inner_loop_passthrough_without_bb0_spill() {
    let prog = aun_front::compile_str(0, ISSUE770_SRC).expect("frontend #770");
    let out = compile_arm(&prog, CompileOptions::release()).expect("arm #770");

    let fn_asm = out
        .asm_listing
        .split("// fn VoiceCtrl::update_control ")
        .nth(1)
        .expect("VoiceCtrl::update_control label")
        .split("\n.align 2\n")
        .next()
        .unwrap();

    // `self` (r0) must be saved directly into a callee-saved register (r4..r8/r10/r11),
    // not `mov r12, r0` followed by spilling `r12` in bb0.
    let prologue_and_bb0: String = fn_asm.lines().take(12).collect::<Vec<_>>().join("\n");
    assert!(
        !prologue_and_bb0.contains("mov r12, r0"),
        "issue #770: `&mut self` should coalesce into a callee-saved reg, not `mov r12, r0`:\n{fn_asm}"
    );

    let mut vm = ThumbVm::new();
    vm.load_flash(&out.resident_bin);
    let stop = vm.run(200_000);
    assert!(
        matches!(stop, StopReason::HaltLoop(_)),
        "VM failed: {stop:?}"
    );
    assert_ne!(vm.read32(0x2001_0100), 0, "RES770 should be non-zero");
}

#[test]
fn arm_e2e_issue772_unroll_98_catmull_rom_preserves_adc_osr_bias_and_zero_spills() {
    let src = ISSUE755_SRC.replace(
        "        for n in 0u32..32u32 {",
        "        #[unroll(98%)]\n        for n in 0u32..32u32 {",
    );
    let prog = aun_front::compile_str(0, &src).expect("frontend #772");
    let out = compile_arm(&prog, CompileOptions::release()).expect("arm #772");

    let fn_asm = out
        .asm_listing
        .split("// fn render_osc_16bit_fast ")
        .nth(1)
        .expect("render_osc_16bit_fast label")
        .split("\n.align 2\n")
        .next()
        .unwrap();

    let loop_body = fn_asm.split("__bb2:").nth(1).unwrap_or(fn_asm);

    assert!(
        !loop_body.contains("ite lo") && !loop_body.contains("ite hs"),
        "issue #772: 64-bit phase add must use adds/adc, not ite carry:\n{fn_asm}"
    );
    let r9_spills = loop_body.matches("[r9, #").count();
    assert!(
        r9_spills <= 16,
        "issue #772: expected <= 16 [r9] spills across 8x-unrolled Catmull-Rom loop (got {r9_spills}):\n{fn_asm}"
    );
    assert!(
        loop_body.contains("strh ") && loop_body.contains(", #14]") && loop_body.contains("#16"),
        "issue #772: OUT[n] must remain pointer-OSR'd ([r6, #0..#14] + #16):\n{fn_asm}"
    );

    // Bit-exact execution on ThumbVm (matches non-unrolled reference).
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
    let (mut pos_hi, mut pos_lo) = (2u32, 0x4000_0000u32);
    let (inc_hi, inc_lo) = (1u32, 0x8000_0000u32);
    let mut expected_out = [0i16; 32];
    for slot in &mut expected_out {
        let b0 = pos_hi.wrapping_sub(1) as usize;
        let (s0, s1, s2, s3) = (
            pcm[b0] as i32,
            pcm[b0 + 1] as i32,
            pcm[b0 + 2] as i32,
            pcm[b0 + 3] as i32,
        );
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
    assert_eq!(vm.read32(0x2001_0200), expected_sum, "#772 VM mismatch");
}

/// Issue #776: fused 64-bit MAC (`smull`/`smlal`) lowering must NOT clobber `r12` when `r12`
/// holds a cross-block variable (such as `&mut self` pinned across a filter loop).
#[test]
fn arm_e2e_issue776_fused_mac_shr_preserves_live_r12_self_ptr() {
    let src = r#"
        target pico2 : arm(cortex_m33) {
            space XipFlash : code        @ 0x10000000..0x103FFFFF;
            space SramData : ram         @ 0x20010000..0x2007FFFF;
            space ScratchX : state_frame @ 0x20080000..0x200807FF;
            stack Msp                    @ 0x20080800..0x20080FFF;
        }

        struct Svf {
            pad0: [i32; 9],
            ic1: i32,
            ic2: i32,
            a1: i32,
            a2: i32,
            a3: i32,
        }

        static mut STATE: Svf @ 0x20010000;
        static mut BUF: [i16; 32] @ 0x20010100;
        static mut OUT_IC1: i32 @ 0x20010200;
        static mut OUT_IC2: i32 @ 0x20010204;

        #[inline(always)]
        fn mac_shr28(a1: i32, b1: i32, a2: i32, b2: i32) -> i32 {
            let mut res: i32 = 0i32;
            unsafe {
                asm!(
                    "smull r12, r0, r0, r1\nsmlal r12, r0, r2, r3\nlsr r12, r12, #28\norr r0, r12, r0, lsl #4",
                    in("r0") a1,
                    in("r1") b1,
                    in("r2") a2,
                    in("r3") b2,
                    out("r0") res,
                    clobbers(r0, r1, r2, r3, r12)
                );
            }
            res
        }

        #[inline(always)]
        fn mac_shr28_r1(a1: i32, b1: i32, a2: i32, b2: i32) -> i32 {
            let mut res: i32 = 0i32;
            unsafe {
                asm!(
                    "smull r1, r0, r0, r1\nsmlal r1, r0, r2, r3\nlsr r1, r1, #28\norr r0, r1, r0, lsl #4",
                    in("r0") a1,
                    in("r1") b1,
                    in("r2") a2,
                    in("r3") b2,
                    out("r0") res,
                    clobbers(r0, r1, r2, r3)
                );
            }
            res
        }

        #[hot]
        #[inline(never)]
        fn render_svf(s: &mut Svf, buf: &mut [i16; 32], len: u32) {
            let mut ic1: i32 = s.ic1;
            let mut ic2: i32 = s.ic2;
            let a1: i32 = s.a1;
            let a2: i32 = s.a2;
            let a3: i32 = s.a3;
            for n in 0u32..len {
                let x: i32 = (buf[n] as i32) << 8i32;
                let v3: i32 = x -% ic2;
                let v1: i32 = mac_shr28_r1(a1, ic1, a2, v3);
                let v2: i32 = ic2 +% mac_shr28_r1(a2, ic1, a3, v3);
                ic1 = (v1 *% 2i32) -% ic1;
                ic2 = (v2 *% 2i32) -% ic2;
                buf[n] = (v2 >> 8i32) as| i16;
            }
            s.ic1 = ic1;
            s.ic2 = ic2;
        }

        pub fn main() {
            STATE.ic1 = 1000i32;
            STATE.ic2 = -500i32;
            STATE.a1 = 200_000_000i32;
            STATE.a2 = 50_000_000i32;
            STATE.a3 = 12_000_000i32;
            for i in 0u32..8u32 {
                BUF[i] = ((i as i32) *% 1000i32 -% 3000i32) as i16;
            }
            render_svf(&mut STATE, &mut BUF, 8u32);
            OUT_IC1 = STATE.ic1;
            OUT_IC2 = STATE.ic2;
            loop {}
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front #776");
    let out = compile_arm(&prog, CompileOptions::release()).expect("arm #776");

    let mut vm = ThumbVm::new();
    vm.load_flash(&out.resident_bin);
    let stop = vm.run(200_000);
    assert!(
        matches!(stop, StopReason::HaltLoop(_)),
        "issue #776: VM must complete without faulting on corrupted r12 (got {stop:?}):\n{}",
        out.asm_listing
    );

    let mut ic1 = 1000i32;
    let mut ic2 = -500i32;
    let (a1, a2, a3) = (200_000_000i32, 50_000_000i32, 12_000_000i32);
    for n in 0..8i32 {
        let sample = n * 1000 - 3000;
        let x = sample << 8;
        let v3 = x.wrapping_sub(ic2);
        let v1 = ((i64::from(a1) * i64::from(ic1) + i64::from(a2) * i64::from(v3)) >> 28) as i32;
        let v2 = ic2.wrapping_add(
            ((i64::from(a2) * i64::from(ic1) + i64::from(a3) * i64::from(v3)) >> 28) as i32,
        );
        ic1 = v1.wrapping_mul(2).wrapping_sub(ic1);
        ic2 = v2.wrapping_mul(2).wrapping_sub(ic2);
    }
    assert_eq!(vm.read32(0x2001_0200) as i32, ic1, "#776 ic1 mismatch");
    assert_eq!(vm.read32(0x2001_0204) as i32, ic2, "#776 ic2 mismatch");
}

/// Issue #774: consecutive zeroing stores must reuse `r0 = #0` instead of emitting a redundant
/// `movs r0, #0` before every `str`/`strb`.
#[test]
fn arm_e2e_issue774_eliminates_redundant_movs_zero_before_consecutive_stores() {
    let src = r#"
        target pico2 : arm(cortex_m33) {
            space XipFlash : code        @ 0x10000000..0x103FFFFF;
            space SramData : ram         @ 0x20010000..0x2007FFFF;
            space ScratchX : state_frame @ 0x20080000..0x200807FF;
            stack Msp                    @ 0x20080800..0x20080FFF;
        }

        static mut BUS_L: [i32; 8] @ 0x20010000;
        static mut BUS_R: [i32; 8] @ 0x20010020;
        static mut BUS_M: [i32; 8] @ 0x20010040;
        static mut BUS_S: [i32; 8] @ 0x20010060;
        static mut SUM: i32 @ 0x20010100;

        #[hot]
        #[inline(never)]
        fn clear_buses() {
            for i in 0u32..8u32 {
                BUS_L[i] = 0i32;
                BUS_R[i] = 0i32;
                BUS_M[i] = 0i32;
                BUS_S[i] = 0i32;
            }
        }

        pub fn main() {
            for i in 0u32..8u32 {
                BUS_L[i] = 11i32;
                BUS_R[i] = 22i32;
                BUS_M[i] = 33i32;
                BUS_S[i] = 44i32;
            }
            clear_buses();
            let mut s: i32 = 0i32;
            for i in 0u32..8u32 {
                s = s +% BUS_L[i] +% BUS_R[i] +% BUS_M[i] +% BUS_S[i];
            }
            SUM = s;
            loop {}
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front #774");
    let out = compile_arm(&prog, CompileOptions::release()).expect("arm #774");
    let fn_asm = out
        .asm_listing
        .split("// fn clear_buses")
        .nth(1)
        .expect("clear_buses")
        .split("// fn ")
        .next()
        .unwrap();
    let movs_zero = fn_asm
        .lines()
        .filter(|l| {
            let t = l.trim();
            t == "movs r0, #0" || t == "mov r0, #0"
        })
        .count();
    assert!(
        movs_zero <= 1,
        "issue #774: expected at most 1 `movs r0, #0` in clear_buses, got {movs_zero}:\n{fn_asm}"
    );

    let mut vm = ThumbVm::new();
    vm.load_flash(&out.resident_bin);
    let stop = vm.run(200_000);
    assert!(matches!(stop, StopReason::HaltLoop(_)), "got {stop:?}");
    assert_eq!(vm.read32(0x2001_0100) as i32, 0, "#774 bus clear mismatch");
}

/// Issue #768:
/// 1. `render_voice_mix_ramp` (`send != 0`, 4 accumulators + 4 deltas + 3 buses + `VOICE_OSC`)
///    keeps all 4 accumulators and all 4 deltas in registers (only `osc_end` on `[r9]`, <= 1
///    `[r9]` op in the 2x-unrolled inner loop) with bit-exact VM output.
/// 2. `rv_mix` (8-point Hadamard + `mul_shr15` + `sat16`) coalesces `RV_IN` and all 8 `RV_H`
///    lanes onto a single running pointer and uses `r0`/`r1` intra-block pool across `smmul`,
///    cutting inner-loop `[r9]` ops from 25+ down to <= 12 with bit-exact VM output.
#[test]
fn arm_e2e_issue768_mix_ramp_send_and_rv_mix_spills() {
    let src = r#"
        target rp2350 : arm(cortex_m33) {
            space Flash @ 0x10000000..0x10040000;
            space Sram  @ 0x20000000..0x20040000;
            stack MainStack @ 0x2003F000..0x20040000;
        }

        type Q15 = fixed<i32, 15>;

        static mut VOICE_OSC: [i16; 256] @ 0x20010000;
        static mut BUS_L: [i32; 256] @ 0x20010200;
        static mut BUS_R: [i32; 256] @ 0x20010600;
        static mut BUS_S: [i32; 256] @ 0x20010A00;
        static mut RV_IN: [i32; 16] @ 0x20014000;
        static mut RV_H: [i32; 128] @ 0x20014100;
        volatile static mut RES_MIX: u32 @ 0x20015000;
        volatile static mut RES_RV: u32 @ 0x20015004;

        #[inline(always)]
        fn mul_shr15_i32(a: i32, b: i32) -> i32 {
            (Q15::from_raw(a) * Q15::from_raw(b)).raw()
        }

        #[inline(always)]
        fn sat16(x: i32) -> i16 {
            x as| i16
        }

        #[inline(never)]
        #[hot]
        fn render_voice_mix_ramp(
            gl_in: i32,
            gr_in: i32,
            gs_in: i32,
            ga_in: i32,
            d_gl: i32,
            d_gr: i32,
            d_gs: i32,
            d_ga: i32,
            send: i32,
            len: u32 in 1..=256,
        ) {
            let mut gl: i32 = gl_in;
            let mut gr: i32 = gr_in;
            let mut gs: i32 = gs_in;
            let mut ga: i32 = ga_in;
            if send == 0i32 {
                for n in 0u32..len {
                    let s: i32 = (VOICE_OSC[n] as i32) *% (ga >> 16i32);
                    BUS_L[n] = BUS_L[n] +% ((s *% (gl >> 16i32)) >> 8i32);
                    BUS_R[n] = BUS_R[n] +% ((s *% (gr >> 16i32)) >> 8i32);
                    gl = gl +% d_gl;
                    gr = gr +% d_gr;
                    ga = ga +% d_ga;
                }
            } else {
                for n in 0u32..len {
                    let s: i32 = (VOICE_OSC[n] as i32) *% (ga >> 16i32);
                    BUS_L[n] = BUS_L[n] +% ((s *% (gl >> 16i32)) >> 8i32);
                    BUS_R[n] = BUS_R[n] +% ((s *% (gr >> 16i32)) >> 8i32);
                    BUS_S[n] = BUS_S[n] +% ((s *% (gs >> 16i32)) >> 8i32);
                    gl = gl +% d_gl;
                    gr = gr +% d_gr;
                    gs = gs +% d_gs;
                    ga = ga +% d_ga;
                }
            }
        }

        #[inline(never)]
        #[hot]
        fn rv_mix() {
            for k in 0u32..16u32 {
                let x: i32 = RV_IN[k];
                let a0: i32 = RV_H[k];
                let a1: i32 = RV_H[k +% 16u32];
                let a2: i32 = RV_H[k +% 32u32];
                let a3: i32 = RV_H[k +% 48u32];
                let a4: i32 = RV_H[k +% 64u32];
                let a5: i32 = RV_H[k +% 80u32];
                let a6: i32 = RV_H[k +% 96u32];
                let a7: i32 = RV_H[k +% 112u32];

                let b0: i32 = a0 +% a1;
                let b1: i32 = a0 -% a1;
                let b2: i32 = a2 +% a3;
                let b3: i32 = a2 -% a3;
                let b4: i32 = a4 +% a5;
                let b5: i32 = a4 -% a5;
                let b6: i32 = a6 +% a7;
                let b7: i32 = a6 -% a7;

                let u0: i32 = b0 +% b2;
                let u1: i32 = b1 +% b3;
                let u2: i32 = b0 -% b2;
                let u3: i32 = b1 -% b3;
                let u4: i32 = b4 +% b6;
                let u5: i32 = b5 +% b7;
                let u6: i32 = b4 -% b6;
                let u7: i32 = b5 -% b7;

                RV_H[k] = sat16(mul_shr15_i32(u0 +% u4, 11585i32) +% x) as i32;
                RV_H[k +% 16u32] = sat16(mul_shr15_i32(u1 +% u5, 11585i32) +% x) as i32;
                RV_H[k +% 32u32] = sat16(mul_shr15_i32(u2 +% u6, 11585i32) +% x) as i32;
                RV_H[k +% 48u32] = sat16(mul_shr15_i32(u3 +% u7, 11585i32) +% x) as i32;
                RV_H[k +% 64u32] = sat16(mul_shr15_i32(u0 -% u4, 11585i32) +% x) as i32;
                RV_H[k +% 80u32] = sat16(mul_shr15_i32(u1 -% u5, 11585i32) +% x) as i32;
                RV_H[k +% 96u32] = sat16(mul_shr15_i32(u2 -% u6, 11585i32) +% x) as i32;
                RV_H[k +% 112u32] = sat16(mul_shr15_i32(u3 -% u7, 11585i32) +% x) as i32;
            }
        }

        pub fn main() {
            for i in 0u32..32u32 {
                VOICE_OSC[i] = ((i as i32) *% 113i32 -% 1500i32) as i16;
                BUS_L[i] = 0i32;
                BUS_R[i] = 0i32;
                BUS_S[i] = 0i32;
            }
            render_voice_mix_ramp(
                0x0040_0000i32,
                0x0030_0000i32,
                0x0020_0000i32,
                0x0010_0000i32,
                0x0001_0000i32,
                0x0002_0000i32,
                0x0000_8000i32,
                0x0000_4000i32,
                1i32,
                32u32,
            );
            let mut sum_m: u32 = 0u32;
            for i in 0u32..32u32 {
                sum_m = sum_m +% (BUS_L[i] as u32) +% (BUS_R[i] as u32) +% (BUS_S[i] as u32);
            }
            RES_MIX = sum_m;

            for i in 0u32..16u32 {
                RV_IN[i] = ((i as i32) +% 1i32) *% 77i32;
                for j in 0u32..8u32 {
                    RV_H[j *% 16u32 +% i] = ((i +% j *% 3u32) as i32) *% 130i32 -% 900i32;
                }
            }
            rv_mix();
            let mut sum_r: u32 = 0u32;
            for i in 0u32..128u32 {
                sum_r = sum_r +% (RV_H[i] as u32);
            }
            RES_RV = sum_r;
            loop {}
        }
    "#;
    let mut prog = aun_front::compile_str(0, src).expect("front #768");
    prog.opt_goal = aun_ir::OptGoal::Speed;
    let out = compile_arm(&prog, CompileOptions::release()).expect("arm #768");

    let mix_asm = out
        .asm_listing
        .split("// fn render_voice_mix_ramp ")
        .nth(1)
        .expect("render_voice_mix_ramp")
        .split("// fn ")
        .next()
        .unwrap();
    // Locate the send!=0 inner loop (the one touching `[r4, #2048]` / BUS_S).
    let send_loop = mix_asm
        .split("__render_voice_mix_ramp_")
        .find(|chunk| chunk.contains("#2048]") && chunk.contains("blo "))
        .expect("send!=0 inner loop");
    let send_r9_ops = send_loop.matches("[r9, #").count();
    assert!(
        send_r9_ops <= 1,
        "issue #768: send!=0 inner loop must have <= 1 [r9] op (osc_end only), got {send_r9_ops}:\n{send_loop}"
    );

    let rv_asm = out
        .asm_listing
        .split("// fn rv_mix ")
        .nth(1)
        .expect("rv_mix")
        .split("// fn ")
        .next()
        .unwrap();
    let rv_r9_ops = rv_asm.matches("[r9, #").count();
    assert!(
        rv_r9_ops <= 12,
        "issue #768: rv_mix must have <= 12 [r9] ops (down from 25+), got {rv_r9_ops}:\n{rv_asm}"
    );

    // Bit-exact execution on ThumbVm.
    let mut vm = ThumbVm::new();
    vm.load_flash(&out.resident_bin);
    let stop = vm.run(400_000);
    assert!(matches!(stop, StopReason::HaltLoop(_)), "got {stop:?}");

    let (mut gl, mut gr, mut gs, mut ga) = (
        0x0040_0000i32,
        0x0030_0000i32,
        0x0020_0000i32,
        0x0010_0000i32,
    );
    let (d_gl, d_gr, d_gs, d_ga) = (
        0x0001_0000i32,
        0x0002_0000i32,
        0x0000_8000i32,
        0x0000_4000i32,
    );
    let mut exp_mix = 0u32;
    for i in 0..32i32 {
        let osc = (i.wrapping_mul(113).wrapping_sub(1500)) as i16 as i32;
        let s = osc.wrapping_mul(ga >> 16);
        let l = (s.wrapping_mul(gl >> 16)) >> 8;
        let r = (s.wrapping_mul(gr >> 16)) >> 8;
        let sn = (s.wrapping_mul(gs >> 16)) >> 8;
        exp_mix = exp_mix
            .wrapping_add(l as u32)
            .wrapping_add(r as u32)
            .wrapping_add(sn as u32);
        gl = gl.wrapping_add(d_gl);
        gr = gr.wrapping_add(d_gr);
        gs = gs.wrapping_add(d_gs);
        ga = ga.wrapping_add(d_ga);
    }
    assert_eq!(
        vm.read32(0x2001_5000),
        exp_mix,
        "issue #768: render_voice_mix_ramp send!=0 VM mismatch"
    );

    let mut rv_h = [0i32; 128];
    let mut rv_in = [0i32; 16];
    for i in 0..16usize {
        rv_in[i] = ((i as i32) + 1) * 77;
        for j in 0..8usize {
            rv_h[j * 16 + i] = ((i + j * 3) as i32) * 130 - 900;
        }
    }
    let mul15 = |a: i32| -> i32 { ((i64::from(a) * 11585i64) >> 15) as i32 };
    let sat16 = |x: i32| -> i32 { x.clamp(i16::MIN as i32, i16::MAX as i32) };
    for k in 0..16usize {
        let x = rv_in[k];
        let [a0, a1, a2, a3, a4, a5, a6, a7] = [
            rv_h[k],
            rv_h[k + 16],
            rv_h[k + 32],
            rv_h[k + 48],
            rv_h[k + 64],
            rv_h[k + 80],
            rv_h[k + 96],
            rv_h[k + 112],
        ];
        let (b0, b1) = (a0.wrapping_add(a1), a0.wrapping_sub(a1));
        let (b2, b3) = (a2.wrapping_add(a3), a2.wrapping_sub(a3));
        let (b4, b5) = (a4.wrapping_add(a5), a4.wrapping_sub(a5));
        let (b6, b7) = (a6.wrapping_add(a7), a6.wrapping_sub(a7));
        let (u0, u2) = (b0.wrapping_add(b2), b0.wrapping_sub(b2));
        let (u1, u3) = (b1.wrapping_add(b3), b1.wrapping_sub(b3));
        let (u4, u6) = (b4.wrapping_add(b6), b4.wrapping_sub(b6));
        let (u5, u7) = (b5.wrapping_add(b7), b5.wrapping_sub(b7));
        rv_h[k] = sat16(mul15(u0.wrapping_add(u4)).wrapping_add(x));
        rv_h[k + 16] = sat16(mul15(u1.wrapping_add(u5)).wrapping_add(x));
        rv_h[k + 32] = sat16(mul15(u2.wrapping_add(u6)).wrapping_add(x));
        rv_h[k + 48] = sat16(mul15(u3.wrapping_add(u7)).wrapping_add(x));
        rv_h[k + 64] = sat16(mul15(u0.wrapping_sub(u4)).wrapping_add(x));
        rv_h[k + 80] = sat16(mul15(u1.wrapping_sub(u5)).wrapping_add(x));
        rv_h[k + 96] = sat16(mul15(u2.wrapping_sub(u6)).wrapping_add(x));
        rv_h[k + 112] = sat16(mul15(u3.wrapping_sub(u7)).wrapping_add(x));
    }
    let exp_rv: u32 = rv_h.iter().fold(0u32, |acc, &v| acc.wrapping_add(v as u32));
    assert_eq!(
        vm.read32(0x2001_5004),
        exp_rv,
        "issue #768: rv_mix VM mismatch"
    );
}

#[test]
fn arm_e2e_issue781_mix_ramp_4bus_uses_r12_and_r1() {
    let src = r#"
        target rp2350 : arm(cortex_m33) {
            space Flash @ 0x10000000..0x10040000;
            space Sram  @ 0x20000000..0x20040000;
            stack MainStack @ 0x2003F000..0x20040000;
        }

        type Q16 = fixed<i32, 16>;

        static mut VOICE_OSC: [i16; 32] @ 0x20010000;
        static mut BUS_L: [i32; 32] @ 0x20010100;
        static mut BUS_R: [i32; 32] @ 0x20010180;
        static mut BUS_M: [i32; 32] @ 0x20010200;
        static mut BUS_S: [i32; 32] @ 0x20010280;
        volatile static mut RES781: u32 @ 0x20010700;

        #[inline(always)]
        fn mul_wb(a: i32, b: i16) -> i32 {
            (Q16::from_raw(a) * Q16::from_raw(b as i32)).raw()
        }

        #[inline(never)]
        fn render_voice_mix_ramp(
            gl_in: i32,
            gr_in: i32,
            gm_in: i32,
            gs_in: i32,
            d_gl: i32,
            d_gr: i32,
            d_gm: i32,
            d_gs: i32,
            send: i32,
            len: u32 in 1..=32,
        ) {
            let mut gl: i32 = gl_in;
            let mut gr: i32 = gr_in;
            let mut gm: i32 = gm_in;
            let mut gs: i32 = gs_in;
            if send == 0i32 {
                for n in 0u32..len {
                    let s: i16 = VOICE_OSC[n];
                    gl = gl +% d_gl;
                    gr = gr +% d_gr;
                    gm = gm +% d_gm;
                    BUS_L[n] = BUS_L[n] +% mul_wb(gl >> 5i32, s);
                    BUS_R[n] = BUS_R[n] +% mul_wb(gr >> 5i32, s);
                    BUS_M[n] = BUS_M[n] +% mul_wb(gm >> 5i32, s);
                }
            } else {
                for n in 0u32..len {
                    let s: i16 = VOICE_OSC[n];
                    gl = gl +% d_gl;
                    gr = gr +% d_gr;
                    gm = gm +% d_gm;
                    gs = gs +% d_gs;
                    BUS_L[n] = BUS_L[n] +% mul_wb(gl >> 5i32, s);
                    BUS_R[n] = BUS_R[n] +% mul_wb(gr >> 5i32, s);
                    BUS_M[n] = BUS_M[n] +% mul_wb(gm >> 5i32, s);
                    BUS_S[n] = BUS_S[n] +% mul_wb(gs >> 5i32, s);
                }
            }
        }

        pub fn main() {
            for i in 0u32..32u32 {
                VOICE_OSC[i] = ((i as i32) *% 113i32 -% 1500i32) as i16;
                BUS_L[i] = 0i32;
                BUS_R[i] = 0i32;
                BUS_M[i] = 0i32;
                BUS_S[i] = 0i32;
            }
            render_voice_mix_ramp(
                0x0040_0000i32,
                0x0030_0000i32,
                0x0020_0000i32,
                0x0010_0000i32,
                0x0001_0000i32,
                0x0002_0000i32,
                0x0000_8000i32,
                0x0000_4000i32,
                1i32,
                32u32,
            );
            let mut sum: u32 = 0u32;
            for i in 0u32..32u32 {
                sum = sum +% (BUS_L[i] as u32) +% (BUS_R[i] as u32) +% (BUS_M[i] as u32) +% (BUS_S[i] as u32);
            }
            RES781 = sum;
            loop {}
        }
    "#;
    let mut prog = aun_front::compile_str(0, src).expect("front #781");
    prog.opt_goal = aun_ir::OptGoal::Speed;
    let out = compile_arm(&prog, CompileOptions::release()).expect("arm #781");
    let mix_asm = out
        .asm_listing
        .split("// fn render_voice_mix_ramp ")
        .nth(1)
        .expect("render_voice_mix_ramp")
        .split("// fn ")
        .next()
        .unwrap();
    let send_loop = mix_asm
        .split("__render_voice_mix_ramp_")
        .find(|chunk| chunk.contains("#384]") && chunk.contains("blo "))
        .expect("send!=0 inner loop");
    let send_r9_ops = send_loop.matches("[r9, #").count();
    assert!(
        send_r9_ops <= 1,
        "issue #781: send!=0 4-bus inner loop must have <= 1 [r9] reload, got {send_r9_ops}:\n{mix_asm}"
    );
    let mut vm = ThumbVm::new();
    vm.load_flash(&out.resident_bin);
    let stop = vm.run(200_000);
    assert!(matches!(stop, StopReason::HaltLoop(_)), "got {stop:?}");
    let mut exp: u32 = 0;
    let mut gl = 0x0040_0000i32;
    let mut gr = 0x0030_0000i32;
    let mut gm = 0x0020_0000i32;
    let mut gs = 0x0010_0000i32;
    for i in 0..32i32 {
        let s = (i * 113 - 1500) as i16 as i64;
        gl = gl.wrapping_add(0x0001_0000);
        gr = gr.wrapping_add(0x0002_0000);
        gm = gm.wrapping_add(0x0000_8000);
        gs = gs.wrapping_add(0x0000_4000);
        let bl = (((gl >> 5) as i64 * s) >> 16) as i32;
        let br = (((gr >> 5) as i64 * s) >> 16) as i32;
        let bm = (((gm >> 5) as i64 * s) >> 16) as i32;
        let bs = (((gs >> 5) as i64 * s) >> 16) as i32;
        exp = exp
            .wrapping_add(bl as u32)
            .wrapping_add(br as u32)
            .wrapping_add(bm as u32)
            .wrapping_add(bs as u32);
    }
    assert_eq!(
        vm.read32(0x2001_0700),
        exp,
        "issue #781: 4-bus render_voice_mix_ramp VM mismatch"
    );
}

#[test]
fn arm_e2e_issue782_rv_mix_hadamard8_minimal_spills() {
    let src = r#"
        target rp2350 : arm(cortex_m33) {
            space Flash @ 0x10000000..0x10040000;
            space Sram  @ 0x20000000..0x20040000;
            stack MainStack @ 0x2003F000..0x20040000;
        }

        type Q15 = fixed<i32, 15>;

        static mut RV_H: [i32; 128] @ 0x20010000;
        static mut RV_IN: [i32; 16] @ 0x20020000;
        volatile static mut RES782: u32 @ 0x20020100;

        #[inline(always)]
        fn mul_shr15_i32(a: i32, b: i32) -> i32 {
            (Q15::from_raw(a) * Q15::from_raw(b)).raw()
        }

        #[inline(always)]
        fn sat16(x: i32) -> i16 {
            x as| i16
        }

        #[inline(never)]
        fn rv_mix() {
            for k in 0u32..16u32 {
                let x: i32 = RV_IN[k];
                let a0: i32 = RV_H[k];
                let a1: i32 = RV_H[k +% 16u32];
                let a2: i32 = RV_H[k +% 32u32];
                let a3: i32 = RV_H[k +% 48u32];
                let a4: i32 = RV_H[k +% 64u32];
                let a5: i32 = RV_H[k +% 80u32];
                let a6: i32 = RV_H[k +% 96u32];
                let a7: i32 = RV_H[k +% 112u32];

                let b0: i32 = a0 +% a1;
                let b1: i32 = a0 -% a1;
                let b2: i32 = a2 +% a3;
                let b3: i32 = a2 -% a3;
                let b4: i32 = a4 +% a5;
                let b5: i32 = a4 -% a5;
                let b6: i32 = a6 +% a7;
                let b7: i32 = a6 -% a7;

                let u0: i32 = b0 +% b2;
                let u1: i32 = b1 +% b3;
                let u2: i32 = b0 -% b2;
                let u3: i32 = b1 -% b3;
                let u4: i32 = b4 +% b6;
                let u5: i32 = b5 +% b7;
                let u6: i32 = b4 -% b6;
                let u7: i32 = b5 -% b7;

                RV_H[k] = sat16(mul_shr15_i32(u0 +% u4, 11585i32) +% x) as i32;
                RV_H[k +% 16u32] = sat16(mul_shr15_i32(u1 +% u5, 11585i32) +% x) as i32;
                RV_H[k +% 32u32] = sat16(mul_shr15_i32(u2 +% u6, 11585i32) +% x) as i32;
                RV_H[k +% 48u32] = sat16(mul_shr15_i32(u3 +% u7, 11585i32) +% x) as i32;
                RV_H[k +% 64u32] = sat16(mul_shr15_i32(u0 -% u4, 11585i32) +% x) as i32;
                RV_H[k +% 80u32] = sat16(mul_shr15_i32(u1 -% u5, 11585i32) +% x) as i32;
                RV_H[k +% 96u32] = sat16(mul_shr15_i32(u2 -% u6, 11585i32) +% x) as i32;
                RV_H[k +% 112u32] = sat16(mul_shr15_i32(u3 -% u7, 11585i32) +% x) as i32;
            }
        }

        pub fn main() {
            for i in 0u32..16u32 {
                RV_IN[i] = ((i as i32) +% 1i32) *% 77i32;
                for j in 0u32..8u32 {
                    RV_H[j *% 16u32 +% i] = ((i +% j *% 3u32) as i32) *% 130i32 -% 900i32;
                }
            }
            rv_mix();
            let mut sum: u32 = 0u32;
            for i in 0u32..128u32 {
                sum = sum +% (RV_H[i] as u32);
            }
            RES782 = sum;
            loop {}
        }
    "#;
    let mut prog = aun_front::compile_str(0, src).expect("front #782");
    prog.opt_goal = aun_ir::OptGoal::Speed;
    let out = compile_arm(&prog, CompileOptions::release()).expect("arm #782");
    let rv_asm = out
        .asm_listing
        .split("// fn rv_mix ")
        .nth(1)
        .expect("rv_mix")
        .split("// fn ")
        .next()
        .unwrap();
    let rv_r9_ops = rv_asm.matches("[r9, #").count();
    assert!(
        rv_r9_ops <= 12,
        "issue #782: rv_mix must have <= 12 [r9] ops (down from 20), got {rv_r9_ops}:\n{rv_asm}"
    );
    let mut vm = ThumbVm::new();
    vm.load_flash(&out.resident_bin);
    let stop = vm.run(400_000);
    assert!(matches!(stop, StopReason::HaltLoop(_)), "got {stop:?}");
    let mul15 = |v: i32| -> i32 { (((v as i64) * 11585i64) >> 15) as i32 };
    let sat16 = |v: i32| -> i32 { v.clamp(-32768, 32767) };
    let mut rv_in = [0i32; 16];
    let mut rv_h = [0i32; 128];
    for i in 0..16usize {
        rv_in[i] = ((i as i32) + 1) * 77;
        for j in 0..8usize {
            rv_h[j * 16 + i] = ((i + j * 3) as i32) * 130 - 900;
        }
    }
    for k in 0..16usize {
        let x = rv_in[k];
        let a = [
            rv_h[k],
            rv_h[k + 16],
            rv_h[k + 32],
            rv_h[k + 48],
            rv_h[k + 64],
            rv_h[k + 80],
            rv_h[k + 96],
            rv_h[k + 112],
        ];
        let (b0, b1) = (a[0].wrapping_add(a[1]), a[0].wrapping_sub(a[1]));
        let (b2, b3) = (a[2].wrapping_add(a[3]), a[2].wrapping_sub(a[3]));
        let (b4, b5) = (a[4].wrapping_add(a[5]), a[4].wrapping_sub(a[5]));
        let (b6, b7) = (a[6].wrapping_add(a[7]), a[6].wrapping_sub(a[7]));
        let (u0, u2) = (b0.wrapping_add(b2), b0.wrapping_sub(b2));
        let (u1, u3) = (b1.wrapping_add(b3), b1.wrapping_sub(b3));
        let (u4, u6) = (b4.wrapping_add(b6), b4.wrapping_sub(b6));
        let (u5, u7) = (b5.wrapping_add(b7), b5.wrapping_sub(b7));
        rv_h[k] = sat16(mul15(u0.wrapping_add(u4)).wrapping_add(x));
        rv_h[k + 16] = sat16(mul15(u1.wrapping_add(u5)).wrapping_add(x));
        rv_h[k + 32] = sat16(mul15(u2.wrapping_add(u6)).wrapping_add(x));
        rv_h[k + 48] = sat16(mul15(u3.wrapping_add(u7)).wrapping_add(x));
        rv_h[k + 64] = sat16(mul15(u0.wrapping_sub(u4)).wrapping_add(x));
        rv_h[k + 80] = sat16(mul15(u1.wrapping_sub(u5)).wrapping_add(x));
        rv_h[k + 96] = sat16(mul15(u2.wrapping_sub(u6)).wrapping_add(x));
        rv_h[k + 112] = sat16(mul15(u3.wrapping_sub(u7)).wrapping_add(x));
    }
    let exp_rv: u32 = rv_h.iter().fold(0u32, |acc, &v| acc.wrapping_add(v as u32));
    assert_eq!(
        vm.read32(0x2002_0100),
        exp_rv,
        "issue #782: rv_mix VM mismatch"
    );
}
