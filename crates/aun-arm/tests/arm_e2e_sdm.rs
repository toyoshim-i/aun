//! End-to-end Cortex-M33 sigma-delta modulator (SDM) register-allocation and
//! latency-scheduling tests (`#631`, `#632`) on `ThumbVm`.

#[path = "support/thumb_vm.rs"]
#[allow(dead_code)]
mod thumb_vm;

use aun_arm::{CompileOptions, compile_arm};
use thumb_vm::{StopReason, ThumbVm};

const ISSUE631_SRC: &str = r#"
    target repro : arm(cortex_m33) {
        space XipFlash : code        @ 0x10000000..0x103FFFFF;
        space SramCode : sram_code   @ 0x20000000..0x2000FFFF;
        space SramData : ram         @ 0x20010000..0x2007FFFF;
        space ScratchX : state_frame @ 0x20080000..0x200807FF;
        stack Msp                    @ 0x20080800..0x20080FFF;
    }

    static mut L: [i16; 32] @ 0x20010000;
    static mut R: [i16; 32] @ 0x20010040;
    static mut OUT: [u32; 800] @ 0x20010100;
    static mut ST: [i32; 4] @ 0x20010E00;

    #[space(SramCode)]
    #[hot]
    fn swap_lr_sram(l: &[i16; 32], r: &[i16; 32], dst: &mut [u32; 800], st: &mut [i32; 4]) {
        let mut la: i32 = st[0u32] +% 32768i32;
        let mut lb: i32 = st[1u32] +% 32768i32;
        let mut ra: i32 = st[2u32] +% 32768i32;
        let mut rb: i32 = st[3u32] +% 32768i32;
        let mut pos: u32 = 0u32;
        let mut odd: bool = false;
        for n in 0u32..32u32 {
            let xl: i32 = (62i32 << 16i32) +% ((l[n] as i32) *% 122i32);
            let xr: i32 = (62i32 << 16i32) +% ((r[n] as i32) *% 122i32);
            if odd {
                let ul: i32 = xl +% (lb << 1i32) -% la;
                let ur: i32 = xr +% (rb << 1i32) -% ra;
                let ql: i32 = (ul >> 16i32) as| i32 in 0..=127;
                let qr: i32 = (ur >> 16i32) as| i32 in 0..=127;
                la = ul -% (ql << 16i32);
                ra = ur -% (qr << 16i32);
                dst[pos] = (ql as u32) | ((qr as u32) << 16u32);
                pos = pos +% 1u32;
            }
            for _k in 0u32..12u32 {
                let ul0: i32 = xl +% (la << 1i32) -% lb;
                let ur0: i32 = xr +% (ra << 1i32) -% rb;
                let ql0: i32 = (ul0 >> 16i32) as| i32 in 0..=127;
                let qr0: i32 = (ur0 >> 16i32) as| i32 in 0..=127;
                lb = ul0 -% (ql0 << 16i32);
                rb = ur0 -% (qr0 << 16i32);
                dst[pos] = (ql0 as u32) | ((qr0 as u32) << 16u32);
                let ul1: i32 = xl +% (lb << 1i32) -% la;
                let ur1: i32 = xr +% (rb << 1i32) -% ra;
                let ql1: i32 = (ul1 >> 16i32) as| i32 in 0..=127;
                let qr1: i32 = (ur1 >> 16i32) as| i32 in 0..=127;
                la = ul1 -% (ql1 << 16i32);
                ra = ur1 -% (qr1 << 16i32);
                dst[pos +% 1u32] = (ql1 as u32) | ((qr1 as u32) << 16u32);
                pos = pos +% 2u32;
            }
            if !odd {
                let ul: i32 = xl +% (la << 1i32) -% lb;
                let ur: i32 = xr +% (ra << 1i32) -% rb;
                let ql: i32 = (ul >> 16i32) as| i32 in 0..=127;
                let qr: i32 = (ur >> 16i32) as| i32 in 0..=127;
                lb = ul -% (ql << 16i32);
                rb = ur -% (qr << 16i32);
                dst[pos] = (ql as u32) | ((qr as u32) << 16u32);
                pos = pos +% 1u32;
            }
            odd = !odd;
        }
        st[0u32] = la -% 32768i32;
        st[1u32] = lb -% 32768i32;
        st[2u32] = ra -% 32768i32;
        st[3u32] = rb -% 32768i32;
    }

    pub fn main() {
        for i in 0u32..32u32 {
            L[i] = ((i as i32) *% 1700i32 -% 26000i32) as i16;
            R[i] = (24000i32 -% (i as i32) *% 1500i32) as i16;
        }
        ST[0u32] = 1234i32;
        ST[1u32] = -2345i32;
        ST[2u32] = 3456i32;
        ST[3u32] = -4567i32;
        swap_lr_sram(&L, &R, &mut OUT, &mut ST);
    }
"#;

fn reference_swap_lr_sram(l: &[i16; 32], r: &[i16; 32], st: &mut [i32; 4]) -> [u32; 800] {
    let mut out = [0u32; 800];
    let mut la = st[0].wrapping_add(32768);
    let mut lb = st[1].wrapping_add(32768);
    let mut ra = st[2].wrapping_add(32768);
    let mut rb = st[3].wrapping_add(32768);
    let mut pos = 0usize;
    let mut odd = false;
    for n in 0..32 {
        let xl = (62i32 << 16).wrapping_add((l[n] as i32).wrapping_mul(122));
        let xr = (62i32 << 16).wrapping_add((r[n] as i32).wrapping_mul(122));
        if odd {
            let ul = xl.wrapping_add(lb.wrapping_shl(1)).wrapping_sub(la);
            let ur = xr.wrapping_add(rb.wrapping_shl(1)).wrapping_sub(ra);
            let ql = (ul >> 16).clamp(0, 127);
            let qr = (ur >> 16).clamp(0, 127);
            la = ul.wrapping_sub(ql.wrapping_shl(16));
            ra = ur.wrapping_sub(qr.wrapping_shl(16));
            out[pos] = (ql as u32) | ((qr as u32) << 16);
            pos += 1;
        }
        for _ in 0..12 {
            let ul0 = xl.wrapping_add(la.wrapping_shl(1)).wrapping_sub(lb);
            let ur0 = xr.wrapping_add(ra.wrapping_shl(1)).wrapping_sub(rb);
            let ql0 = (ul0 >> 16).clamp(0, 127);
            let qr0 = (ur0 >> 16).clamp(0, 127);
            lb = ul0.wrapping_sub(ql0.wrapping_shl(16));
            rb = ur0.wrapping_sub(qr0.wrapping_shl(16));
            out[pos] = (ql0 as u32) | ((qr0 as u32) << 16);
            let ul1 = xl.wrapping_add(lb.wrapping_shl(1)).wrapping_sub(la);
            let ur1 = xr.wrapping_add(rb.wrapping_shl(1)).wrapping_sub(ra);
            let ql1 = (ul1 >> 16).clamp(0, 127);
            let qr1 = (ur1 >> 16).clamp(0, 127);
            la = ul1.wrapping_sub(ql1.wrapping_shl(16));
            ra = ur1.wrapping_sub(qr1.wrapping_shl(16));
            out[pos + 1] = (ql1 as u32) | ((qr1 as u32) << 16);
            pos += 2;
        }
        if !odd {
            let ul = xl.wrapping_add(la.wrapping_shl(1)).wrapping_sub(lb);
            let ur = xr.wrapping_add(ra.wrapping_shl(1)).wrapping_sub(rb);
            let ql = (ul >> 16).clamp(0, 127);
            let qr = (ur >> 16).clamp(0, 127);
            lb = ul.wrapping_sub(ql.wrapping_shl(16));
            rb = ur.wrapping_sub(qr.wrapping_shl(16));
            out[pos] = (ql as u32) | ((qr as u32) << 16);
            pos += 1;
        }
        odd = !odd;
    }
    st[0] = la.wrapping_sub(32768);
    st[1] = lb.wrapping_sub(32768);
    st[2] = ra.wrapping_sub(32768);
    st[3] = rb.wrapping_sub(32768);
    out
}

#[test]
fn arm_e2e_issue631_dual_recurrence_sdm_zero_r9_spills_and_zero_movs() {
    let prog = aun_front::compile_str(0, ISSUE631_SRC).expect("front-end compile #631");
    let out = compile_arm(&prog, CompileOptions::release()).expect("compile_arm #631");
    let asm = &out.asm_listing;

    let fn_start = asm
        .find("// fn swap_lr_sram")
        .expect("swap_lr_sram in listing");
    let fn_body = &asm[fn_start..];
    let loop_start = fn_body
        .find("__swap_lr_sram_0__bb18:")
        .expect("inner loop header __bb18");
    let loop_rest = &fn_body[loop_start..];
    let loop_end = loop_rest
        .find("blo __swap_lr_sram_0__bb18")
        .expect("inner loop backedge blo");
    let inner_loop = &loop_rest[..loop_end + "blo __swap_lr_sram_0__bb18".len()];

    let r9_accesses = inner_loop.lines().filter(|l| l.contains("[r9")).count();
    let mov_count = inner_loop
        .lines()
        .filter(|l| l.trim_start().starts_with("mov "))
        .count();
    let insn_count = inner_loop
        .lines()
        .filter(|l| {
            let t = l.trim();
            !t.is_empty() && !t.ends_with(':')
        })
        .count();
    assert_eq!(
        r9_accesses, 0,
        "issue #631: inner SDM loop must have 0 [r9] spills/reloads:\n{inner_loop}"
    );
    assert_eq!(
        mov_count, 0,
        "issue #631: inner SDM loop must have 0 back-edge MOV shuffles:\n{inner_loop}"
    );
    assert!(
        insn_count <= 25,
        "issue #631: expected <= 25 instructions for 2-tick inner loop, got {insn_count}:\n{inner_loop}"
    );
    // Issue #632: verify no back-to-back producer -> shift>=4/asr stall pairs remain.
    let loop_insns: Vec<&str> = inner_loop
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !l.ends_with(':'))
        .collect();
    for pair in loop_insns.windows(2) {
        let prev_dst = pair[0]
            .split_once(' ')
            .and_then(|(_, ops)| ops.split(',').next())
            .map(str::trim)
            .unwrap_or("");
        let has_heavy_shift = pair[1].contains("lsl #16") || pair[1].contains("asr #16");
        if has_heavy_shift && !prev_dst.is_empty() {
            let rhs_uses = pair[1].split_once(',').map(|(_, r)| r).unwrap_or("");
            assert!(
                !rhs_uses
                    .split(|c: char| !c.is_ascii_alphanumeric())
                    .any(|w| w == prev_dst),
                "issue #632: back-to-back RP2350 shift>=4 stall between `{}` and `{}`:\n{inner_loop}",
                pair[0],
                pair[1]
            );
        }
    }

    // Execute on ThumbVm and verify all 800 OUT words and 4 ST words bit-for-bit.
    let mut vm = ThumbVm::new();
    vm.load_flash(&out.resident_bin);
    let stop = vm.run(2_000_000);
    assert!(matches!(stop, StopReason::HaltLoop(_)), "got {stop:?}");

    let mut l_in = [0i16; 32];
    let mut r_in = [0i16; 32];
    for i in 0..32 {
        l_in[i] = ((i as i32).wrapping_mul(1700).wrapping_sub(26000)) as i16;
        r_in[i] = (24000i32.wrapping_sub((i as i32).wrapping_mul(1500))) as i16;
    }
    let mut exp_st = [1234i32, -2345, 3456, -4567];
    let exp_out = reference_swap_lr_sram(&l_in, &r_in, &mut exp_st);

    for (i, &exp) in exp_out.iter().enumerate() {
        let got = vm.read32(0x2001_0100 + (i as u32) * 4);
        assert_eq!(
            got, exp,
            "OUT[{i}] mismatch (got {got:#010x}, exp {exp:#010x})"
        );
    }
    for (i, &exp) in exp_st.iter().enumerate() {
        let got = vm.read32(0x2001_0E00 + (i as u32) * 4) as i32;
        assert_eq!(got, exp, "ST[{i}] mismatch (got {got}, exp {exp})");
    }
}

#[test]
fn arm_e2e_issue632_single_channel_sdm_fills_usat_to_lsl16_shadow() {
    let src = r#"
        target pico2 : arm(cortex_m33) {
            space XipFlash : code        @ 0x10000000..0x103FFFFF;
            space SramCode : sram_code   @ 0x20000000..0x2000FFFF;
            space SramData : ram         @ 0x20010000..0x2007FFFF;
            space ScratchX : state_frame @ 0x20080000..0x200807FF;
            stack Msp                    @ 0x20080800..0x20080FFF;
        }

        static mut OUT1: [u16; 48] @ 0x20010200;
        static mut ST1: [i32; 2] @ 0x20010300;

        #[space(SramCode)]
        #[hot]
        #[inline(never)]
        fn sdm_1ch(x: i32, dst: &mut [u16; 48], st: &mut [i32; 2]) {
            let mut e1: i32 = st[0u32];
            let mut e2: i32 = st[1u32];
            for i in 0u32..48u32 {
                let u: i32 = x +% (e1 << 1i32) -% e2;
                let q: i32 = (u >> 16i32) as| i32 in 0..=127;
                e2 = e1;
                e1 = u -% (q << 16i32);
                dst[i] = q as u16;
            }
            st[0u32] = e1;
            st[1u32] = e2;
        }

        pub fn main() {
            ST1[0u32] = 10000i32;
            ST1[1u32] = -5000i32;
            sdm_1ch((62i32 << 16i32) +% 900000i32, &mut OUT1, &mut ST1);
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front-end compile #632 1ch");
    let out = compile_arm(&prog, CompileOptions::release()).expect("compile_arm #632 1ch");
    let asm = &out.asm_listing;
    let fn_start = asm.find("// fn sdm_1ch").expect("sdm_1ch in listing");
    let fn_body = &asm[fn_start..];
    let fn_end = fn_body[1..]
        .find("// fn ")
        .map(|o| o + 1)
        .unwrap_or(fn_body.len());
    let sdm_asm = &fn_body[..fn_end];

    let insns: Vec<&str> = sdm_asm
        .lines()
        .map(str::trim)
        .filter(|l| {
            !l.is_empty() && !l.ends_with(':') && !l.starts_with("//") && !l.starts_with('.')
        })
        .collect();
    let usat_idx = insns
        .iter()
        .position(|l| l.starts_with("usat "))
        .expect("expected usat in sdm_1ch");
    let usat_dst = insns[usat_idx]
        .split_once(' ')
        .and_then(|(_, ops)| ops.split(',').next())
        .map(str::trim)
        .unwrap();
    let next = insns[usat_idx + 1];
    assert!(
        !(next.contains("lsl #16") && next.contains(usat_dst)),
        "issue #632: `usat {usat_dst}` must not be immediately followed by `{next}`:\n{sdm_asm}"
    );

    // Execute on ThumbVm and verify all 48 outputs and final states bit-for-bit.
    let mut vm = ThumbVm::new();
    vm.load_flash(&out.resident_bin);
    let stop = vm.run(200_000);
    assert!(matches!(stop, StopReason::HaltLoop(_)), "got {stop:?}");

    let x = (62i32 << 16).wrapping_add(900000);
    let mut e1 = 10000i32;
    let mut e2 = -5000i32;
    for i in 0..48u32 {
        let u = x.wrapping_add(e1.wrapping_shl(1)).wrapping_sub(e2);
        let q = (u >> 16).clamp(0, 127);
        e2 = e1;
        e1 = u.wrapping_sub(q.wrapping_shl(16));
        let got = vm.read16(0x2001_0200 + i * 2);
        assert_eq!(got, q as u16, "OUT1[{i}] mismatch");
    }
    assert_eq!(vm.read32(0x2001_0300) as i32, e1, "ST1[0] mismatch");
    assert_eq!(vm.read32(0x2001_0304) as i32, e2, "ST1[1] mismatch");
}

#[test]
fn arm_e2e_issue633_inline_asm_preserves_repeated_lsl_verbatim() {
    let src = r#"
        target repro : arm(cortex_m33) {
            space XipFlash : code        @ 0x10000000..0x103FFFFF;
            space SramCode : sram_code   @ 0x20000000..0x2000FFFF;
            space SramData : ram         @ 0x20010000..0x2007FFFF;
            stack Msp                    @ 0x20080800..0x20080FFF;
        }

        #[space(SramCode)]
        #[inline(never)]
        fn narrow_lsl() {
            unsafe {
                asm!(
                    "lsl r0, r1, #4\nadds r3, r1, r2\nlsl r0, r1, #4\nadds r3, r1, r2\nlsl r0, r1, #4\nadds r3, r1, r2\nlsl r0, r1, #4\nadds r3, r1, r2",
                    clobbers(r0, r1, r2, r3)
                );
            }
        }

        #[space(SramCode)]
        #[inline(never)]
        fn wide_lsl() {
            unsafe {
                asm!(
                    "lsl.w r0, r1, #4\nadds r3, r1, r2\nlsl.w r0, r1, #4\nadds r3, r1, r2\nlsl.w r0, r1, #4\nadds r3, r1, r2\nlsl.w r0, r1, #4\nadds r3, r1, r2",
                    clobbers(r0, r1, r2, r3)
                );
            }
        }

        pub fn main() {
            narrow_lsl();
            wide_lsl();
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front-end compile #633");
    let out = compile_arm(&prog, CompileOptions::release()).expect("compile_arm #633");
    let asm = &out.asm_listing;

    let body = |name: &str| -> String {
        let start = asm.find(&format!("// fn {name}")).expect(name);
        let rest = &asm[start + 1..];
        let end = rest.find("// fn ").unwrap_or(rest.len());
        rest[..end].to_string()
    };
    let narrow = body("narrow_lsl");
    let wide = body("wide_lsl");
    assert_eq!(
        narrow
            .matches("    lsl r0, r1, #4\n    adds r3, r1, r2\n")
            .count(),
        4,
        "issue #633: all 4 repeated `lsl r0, r1, #4` + `adds` pairs must be emitted verbatim:\n{narrow}"
    );
    assert_eq!(
        wide.matches("    lsl.w r0, r1, #4\n    adds r3, r1, r2\n")
            .count(),
        4,
        "issue #633: all 4 repeated `lsl.w` pairs must be emitted verbatim:\n{wide}"
    );
    assert!(
        !asm.contains(".aun_inline_asm") && !asm.contains("__AUN_INLINE_ASM_"),
        "issue #633: internal inline-asm markers must not leak into final listing:\n{asm}"
    );
}
