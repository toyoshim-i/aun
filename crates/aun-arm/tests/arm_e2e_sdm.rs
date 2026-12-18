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

#[test]
fn arm_e2e_issue634_delay_line_loop_zero_r9_spills_and_exact_vm_results() {
    let src = r#"
        target repro : arm(cortex_m33) {
            space XipFlash : code        @ 0x10000000..0x103FFFFF;
            space SramCode : sram_code   @ 0x20000000..0x2000FFFF;
            space SramData : ram         @ 0x20010000..0x2007FFFF;
            space ScratchX : state_frame @ 0x20080000..0x200807FF;
            stack Msp                    @ 0x20080800..0x20080FFF;
        }

        static mut LINE: [i16; 256] @ 0x20010000;
        static mut OFF: [u16; 8]    @ 0x20010400;
        static mut CAP: [u16; 8]    @ 0x20010420;
        static mut RD: [u16; 8]     @ 0x20010440;
        static mut LP: [i32; 8]     @ 0x20010460;
        static mut SUM: [i32; 32]   @ 0x20010500;
        static mut H: [i32; 128]    @ 0x20010600;

        #[space(SramCode)]
        #[inline(never)]
        fn line_read(j: u8 in 0..=7, damp: i32, decay: i32) {
            let off: u32 = OFF[j] as u32;
            let end: u32 = off +% (CAP[j] as u32);
            let mut r: u32 = off +% (RD[j] as u32);
            let hb: u32 = (j as u32) << 4u32;
            let sb: u32 = ((j as u32) & 1u32) << 4u32;
            let mut lp: i32 = LP[j];
            for k in 0u32..16u32 {
                let o: i32 = LINE[r] as i32;
                r = r +% 1u32;
                if r >= end { r = off; }
                SUM[sb +% k] = SUM[sb +% k] +% o;
                lp = lp +% (((o -% lp) *% damp) >> 15i32);
                H[hb +% k] = (lp *% decay) >> 15i32;
            }
            LP[j] = lp;
        }

        pub fn main() {
            for i in 0u32..256u32 {
                let s: i32 = ((i *% 313u32) as i32) -% 20000i32;
                LINE[i] = s as i16;
            }
            for j in 0u8..8u8 {
                let ju: u32 = j as u32;
                OFF[j] = (ju *% 32u32) as u16;
                CAP[j] = (20u32 +% ju) as u16;
                RD[j] = (10u32 +% ju) as u16;
                LP[j] = (ju as i32) *% 100i32 -% 300i32;
            }
            for k in 0u32..32u32 {
                SUM[k] = (k as i32) *% 7i32;
            }
            for j in 0u8..8u8 {
                line_read(j, 20000i32, 30000i32);
            }
        }
    "#;

    let prog = aun_front::compile_str(0, src).expect("front-end compile #634");
    let out = compile_arm(&prog, CompileOptions::release()).expect("compile_arm #634");
    let asm = &out.asm_listing;

    let fn_start = asm.find("// fn line_read").expect("line_read function");
    let fn_rest = &asm[fn_start + 1..];
    let fn_end = fn_rest.find("// fn ").unwrap_or(fn_rest.len());
    let fn_asm = &fn_rest[..fn_end];

    // Extract the loop body between the loop header label and its conditional back-edge `blo`.
    let loop_lines: Vec<&str> = fn_asm.lines().collect();
    let back_idx = loop_lines
        .iter()
        .position(|l| l.trim().starts_with("blo "))
        .expect("expected rotated `blo` loop back-edge in line_read");
    let target_lbl = loop_lines[back_idx]
        .trim()
        .strip_prefix("blo ")
        .unwrap()
        .trim();
    let hdr_idx = loop_lines
        .iter()
        .position(|l| l.trim().strip_suffix(':') == Some(target_lbl))
        .expect("expected loop header label");
    let loop_body = loop_lines[hdr_idx..=back_idx].join("\n");

    assert!(
        !loop_body.contains("[r9,"),
        "issue #634: expected zero [r9] loads/stores inside line_read loop body:\n{loop_body}"
    );
    assert!(
        loop_body.contains("r14"),
        "issue #634: expected saved lr (r14) used to hold a loop invariant:\n{loop_body}"
    );
    assert!(
        loop_body.contains("it hs") || loop_body.contains("ite hs"),
        "issue #634: expected branchless IT wrap-around (`if r >= end`) in loop body:\n{loop_body}"
    );

    // Execute on ThumbVm and verify bit-exact agreement with Rust reference across all 8 lines.
    let mut vm = ThumbVm::new();
    vm.load_flash(&out.resident_bin);
    let stop = vm.run(2_000_000);
    assert!(matches!(stop, StopReason::HaltLoop(_)), "got {stop:?}");

    let mut line = [0i16; 256];
    for (i, slot) in line.iter_mut().enumerate() {
        *slot = ((i as u32).wrapping_mul(313) as i32).wrapping_sub(20000) as i16;
    }
    let mut off = [0u16; 8];
    let mut cap = [0u16; 8];
    let mut rd = [0u16; 8];
    let mut lp = [0i32; 8];
    for j in 0..8usize {
        off[j] = (j * 32) as u16;
        cap[j] = (20 + j) as u16;
        rd[j] = (10 + j) as u16;
        lp[j] = (j as i32) * 100 - 300;
    }
    let mut sum = [0i32; 32];
    for (k, slot) in sum.iter_mut().enumerate() {
        *slot = (k as i32) * 7;
    }
    let mut h = [0i32; 128];
    for j in 0..8usize {
        let o0 = off[j] as u32;
        let end = o0.wrapping_add(cap[j] as u32);
        let mut r = o0.wrapping_add(rd[j] as u32);
        let hb = j << 4;
        let sb = (j & 1) << 4;
        let mut cur_lp = lp[j];
        for k in 0..16usize {
            let o = line[r as usize] as i32;
            r = r.wrapping_add(1);
            if r >= end {
                r = o0;
            }
            sum[sb + k] = sum[sb + k].wrapping_add(o);
            cur_lp = cur_lp.wrapping_add((o.wrapping_sub(cur_lp).wrapping_mul(20000)) >> 15);
            h[hb + k] = (cur_lp.wrapping_mul(30000)) >> 15;
        }
        lp[j] = cur_lp;
    }

    for (j, &exp) in lp.iter().enumerate() {
        assert_eq!(
            vm.read32(0x2001_0460 + (j as u32) * 4) as i32,
            exp,
            "LP[{j}]"
        );
    }
    for (k, &exp) in sum.iter().enumerate() {
        assert_eq!(
            vm.read32(0x2001_0500 + (k as u32) * 4) as i32,
            exp,
            "SUM[{k}]"
        );
    }
    for (k, &exp) in h.iter().enumerate() {
        assert_eq!(
            vm.read32(0x2001_0600 + (k as u32) * 4) as i32,
            exp,
            "H[{k}]"
        );
    }
}

/// Issue #645: `emit_select` / `emit_select_cmp` inside an active `SharedPtrPlan` cluster
/// must never select a `cluster_pin_mask` register (`r3`/`r2`) as a scratch register and
/// clobber the shared base pointer before a later clustered store (`RAMP_R[i] = r`).
#[test]
fn arm_e2e_issue645_select_preserves_cluster_pinned_base_reg() {
    let src = r#"
target issue645 : arm(cortex_m33) {
    space XipFlash : code @ 0x10000000..0x100FFFFF;
    space Sram     : ram  @ 0x20000000..0x2007FFFF;
}

static mut RAMP_V:  [u32; 64] @ 0x20010000;
static mut RAMP_R:  [u32; 64] @ 0x20010240;
static mut RAMP_DR: [u32; 64] @ 0x20010340;
static mut RAMP_DQ: [u16; 64] @ 0x20010440;
static mut RAMP_NEG:[u8; 64]  @ 0x200104C0;
static mut OUT_SUM: u32       @ 0x20010500;

#[inline(always)]
fn ramp_step(i: u8, total: u32) -> i32 {
    let idx: u32 = i as u32;
    let mut r: u32 = RAMP_R[idx] +% RAMP_DR[idx];
    let mut dq: u32 = RAMP_DQ[idx] as u32;
    if r >= total {
        r = r -% total;
        dq = dq +% 1u32;
    }
    RAMP_R[idx] = r;
    let delta: i32 = if RAMP_NEG[idx] != 0u8 {
        0i32 -% (dq as i32)
    } else {
        dq as i32
    };
    RAMP_V[idx] = RAMP_V[idx] +% (delta as u32);
    delta
}

#[inline(never)]
fn step_all(total: u32) -> u32 {
    let mut acc: u32 = 0u32;
    for i in 0u8..8u8 {
        let d: i32 = ramp_step(i, total);
        acc = acc +% (d as u32) +% RAMP_V[i as u32];
    }
    acc
}

pub fn main() {
    for i in 0u8..8u8 {
        let idx: u32 = i as u32;
        RAMP_V[idx] = (idx +% 1u32) *% 10u32;
        RAMP_R[idx] = idx *% 30u32;
        RAMP_DR[idx] = 50u32 +% idx *% 7u32;
        RAMP_DQ[idx] = (idx as u16) +% 2u16;
        RAMP_NEG[idx] = i & 1u8;
    }
    let s1: u32 = step_all(100u32);
    let s2: u32 = step_all(100u32);
    OUT_SUM = s1 +% s2;
}
"#;
    let prog = aun_front::compile_str(0, src).expect("front #645");
    let out = compile_arm(&prog, CompileOptions::release()).expect("arm #645");
    let mut vm = ThumbVm::new();
    vm.load_flash(&out.resident_bin);
    let stop = vm.run(500_000);
    assert!(matches!(stop, StopReason::HaltLoop(_)), "got {stop:?}");

    let mut rv = [0u32; 8];
    let mut rr = [0u32; 8];
    let mut rdr = [0u32; 8];
    let mut rdq = [0u16; 8];
    let mut rneg = [0u8; 8];
    for i in 0..8usize {
        rv[i] = ((i + 1) * 10) as u32;
        rr[i] = (i * 30) as u32;
        rdr[i] = (50 + i * 7) as u32;
        rdq[i] = (i + 2) as u16;
        rneg[i] = (i & 1) as u8;
    }
    let mut total_acc = 0u32;
    for _ in 0..2 {
        let mut acc = 0u32;
        for i in 0..8usize {
            let mut r = rr[i].wrapping_add(rdr[i]);
            let mut dq = rdq[i] as u32;
            if r >= 100 {
                r = r.wrapping_sub(100);
                dq = dq.wrapping_add(1);
            }
            rr[i] = r;
            let delta = if rneg[i] != 0 {
                0i32.wrapping_sub(dq as i32)
            } else {
                dq as i32
            };
            rv[i] = rv[i].wrapping_add(delta as u32);
            acc = acc.wrapping_add(delta as u32).wrapping_add(rv[i]);
        }
        total_acc = total_acc.wrapping_add(acc);
    }
    assert_eq!(vm.read32(0x2001_0500), total_acc);
    for (i, &exp_r) in rr.iter().enumerate() {
        assert_eq!(
            vm.read32(0x2001_0240 + (i as u32) * 4),
            exp_r,
            "RAMP_R[{i}]"
        );
    }
}

/// Issue #646: `read_val_reg` emitting a zero/sign extension (`uxth`) into a pool scratch
/// register (`r2`/`r3`) for `emit_select_cmp` must evict any live value in that register
/// (e.g. a loaded delay-line tap `a = REV_L[off + idx0]`) and never clobber it with `w + 1`.
#[test]
fn arm_e2e_issue646_rv_line_read_mod_preserves_loaded_tap_across_wrap_select() {
    let src = r#"
target issue646 : arm(cortex_m33) {
    space XipFlash : code @ 0x10000000..0x100FFFFF;
    space Sram     : ram  @ 0x20000000..0x2007FFFF;
}

static mut REV_L: [i16; 256] @ 0x20010000;
static mut SIN:   [i16; 256] @ 0x20010200;
static mut RV_S:  [i32; 16]  @ 0x20010400;
static mut RV_H:  [i32; 16]  @ 0x20010440;
static mut RV_W:  [u16; 2]   @ 0x20010480;
static mut RV_LP: [i32; 2]   @ 0x20010488;
static mut RV_OUT:[i32; 16]  @ 0x20010490;

#[inline(never)]
fn rv_line_read_mod(j: u8, off: u32, cap: u16, base_d: i32, lfo_inc: u32, lp_c: i32, fb: i32) {
    let mut w: u16 = RV_W[j as u32];
    let mut lp: i32 = RV_LP[j as u32];
    let mut ph: u32 = 0u32;
    let cap_m1: u16 = cap -% 1u16;
    for k in 0u32..16u32 {
        ph = ph +% lfo_inc;
        let s: i32 = SIN[(ph >> 24u32) as u32] as i32;
        let d256: i32 = base_d +% ((s *% 8i32) >> 7i32);
        let d_int: u16 = ((d256 >> 8i32) as u16) -% 1u16;
        let frac: i32 = (d256 & 255i32) as i32;
        let idx0: u16 = if w >= d_int {
            w -% d_int
        } else {
            (w +% cap) -% d_int
        };
        let idx1: u16 = if idx0 == 0u16 { cap_m1 } else { idx0 -% 1u16 };
        let a: i32 = REV_L[off +% (idx0 as u32)] as i32;
        let b: i32 = REV_L[off +% (idx1 as u32)] as i32;
        w = w +% 1u16;
        if w >= cap {
            w = 0u16;
        }
        let oj: i32 = ((a *% (256i32 -% frac)) +% (b *% frac)) >> 8i32;
        RV_S[k] = RV_S[k] +% oj;
        lp = lp +% (((oj -% lp) *% lp_c) >> 15i32);
        RV_H[k] = (lp *% fb) >> 15i32;
    }
    RV_W[j as u32] = w;
    RV_LP[j as u32] = lp;
}

pub fn main() {
    for i in 0u32..256u32 {
        SIN[i] = (((i as i32) -% 128i32) *% 16i32) as i16;
        REV_L[i] = 0i16;
    }
    RV_W[0] = 0u16;
    RV_LP[0] = 0i32;
    for k in 0u32..16u32 {
        RV_S[k] = 0i32;
    }
    // Zero delay buffer must keep RV_S[*] == 0 (never polluted with w + 1 = 1, 2, 3, ...).
    rv_line_read_mod(0u8, 0u32, 64u16, 4096i32, 0x0500_0000u32, 20000i32, 24000i32);
    for k in 0u32..16u32 {
        RV_OUT[k] = RV_S[k];
    }
    // Non-zero delay buffer verifies exact linear interpolation of both taps.
    for i in 0u32..64u32 {
        REV_L[i] = ((i as i32) *% 37i32 -% 500i32) as i16;
    }
    RV_W[1] = 10u16;
    RV_LP[1] = 0i32;
    rv_line_read_mod(1u8, 0u32, 64u16, 4096i32, 0x0500_0000u32, 20000i32, 24000i32);
}
"#;
    let prog = aun_front::compile_str(0, src).expect("front #646");
    let out = compile_arm(&prog, CompileOptions::release()).expect("arm #646");
    let mut vm = ThumbVm::new();
    vm.load_flash(&out.resident_bin);
    let stop = vm.run(1_000_000);
    assert!(matches!(stop, StopReason::HaltLoop(_)), "got {stop:?}");

    // First call with zero REV_L must leave RV_OUT[0..16] all 0!
    for k in 0..16u32 {
        assert_eq!(
            vm.read32(0x2001_0490 + k * 4) as i32,
            0,
            "zero-buffer RV_OUT[{k}] must be 0 (not w + 1)"
        );
    }

    // Rust reference for second call with non-zero REV_L.
    let mut sin = [0i16; 256];
    let mut rev = [0i16; 256];
    for (i, slot) in sin.iter_mut().enumerate() {
        *slot = ((i as i32 - 128).wrapping_mul(16)) as i16;
    }
    for (i, slot) in rev.iter_mut().take(64).enumerate() {
        *slot = ((i as i32).wrapping_mul(37).wrapping_sub(500)) as i16;
    }
    let mut w = 10u16;
    let mut lp = 0i32;
    let mut ph = 0u32;
    let mut rv_s = [0i32; 16];
    let mut rv_h = [0i32; 16];
    for k in 0..16usize {
        ph = ph.wrapping_add(0x0500_0000);
        let s = sin[(ph >> 24) as usize] as i32;
        let d256 = 4096i32.wrapping_add((s.wrapping_mul(8)) >> 7);
        let d_int = ((d256 >> 8) as u16).wrapping_sub(1);
        let frac = d256 & 255;
        let idx0 = if w >= d_int {
            w.wrapping_sub(d_int)
        } else {
            w.wrapping_add(64).wrapping_sub(d_int)
        };
        let idx1 = if idx0 == 0 { 63 } else { idx0.wrapping_sub(1) };
        let a = rev[idx0 as usize] as i32;
        let b = rev[idx1 as usize] as i32;
        w = w.wrapping_add(1);
        if w >= 64 {
            w = 0;
        }
        let oj = (a
            .wrapping_mul(256 - frac)
            .wrapping_add(b.wrapping_mul(frac)))
            >> 8;
        rv_s[k] = rv_s[k].wrapping_add(oj);
        lp = lp.wrapping_add((oj.wrapping_sub(lp).wrapping_mul(20000)) >> 15);
        rv_h[k] = (lp.wrapping_mul(24000)) >> 15;
    }
    for (k, (&exp_s, &exp_h)) in rv_s.iter().zip(rv_h.iter()).enumerate() {
        assert_eq!(
            vm.read32(0x2001_0400 + (k as u32) * 4) as i32,
            exp_s,
            "RV_S[{k}]"
        );
        assert_eq!(
            vm.read32(0x2001_0440 + (k as u32) * 4) as i32,
            exp_h,
            "RV_H[{k}]"
        );
    }
}

/// Issue #647: in non-release builds, dead block-local `AddrGlobal` values whose sole
/// consumers were skipped by `SharedPtrPlan` must never be spilled by `flush_caller_saved_regs`
/// into a `[r9]` frame slot already reused by `frame_alloc` for a later live call argument.
#[test]
fn arm_e2e_issue647_non_release_call_arg_not_overwritten_by_dead_addr_spill() {
    let src = r#"
target issue647 : arm(cortex_m33) {
    space XipFlash : code @ 0x10000000..0x100FFFFF;
    space Sram     : ram  @ 0x20000000..0x2007FFFF;
}

const EGT: [u32; 8] = [10u32, 24u32, 48u32, 96u32, 192u32, 384u32, 768u32, 1536u32];
static mut V_PG:      [i32; 16] @ 0x20010000;
static mut V_P_N:     [u32; 16] @ 0x20010040;
static mut V_P_TOTAL: [u32; 16] @ 0x20010080;
static mut V_PITCH:   [u16; 16] @ 0x200100C0;
static mut OUT_ARGS:  [u32; 3]  @ 0x20010100;

#[inline(never)]
fn ramp_start(idx: u8, delta: i32, total: u32) {
    OUT_ARGS[0] = idx as u32;
    OUT_ARGS[1] = delta as u32;
    OUT_ARGS[2] = total;
}

#[inline(never)]
fn start_portamento(v: u8, pt: u8) {
    let vi: u32 = v as u32;
    let pi: u32 = pt as u32;
    V_P_TOTAL[vi] = EGT[pi];
    V_P_N[vi] = 0u32;
    ramp_start(48u8 +% v, (V_PITCH[vi] as i32) -% V_PG[vi], EGT[pi]);
}

pub fn main() {
    V_PG[5] = 1000i32;
    V_PITCH[5] = 1420u16;
    V_P_N[5] = 77u32;
    V_P_TOTAL[5] = 0u32;
    start_portamento(5u8, 3u8);
}
"#;
    let prog = aun_front::compile_str(0, src).expect("front #647");
    for (label, opts) in [
        ("non-release", CompileOptions::debug()),
        ("release", CompileOptions::release()),
    ] {
        let out = compile_arm(&prog, opts).expect("arm #647");
        let mut vm = ThumbVm::new();
        vm.load_flash(&out.resident_bin);
        let stop = vm.run(500_000);
        assert!(
            matches!(stop, StopReason::HaltLoop(_)),
            "{label}: got {stop:?}"
        );
        assert_eq!(
            vm.read32(0x2001_0100),
            53,
            "{label}: ramp_start arg0 (48 + v)"
        );
        assert_eq!(
            vm.read32(0x2001_0104) as i32,
            420,
            "{label}: ramp_start arg1 (pitch - pg)"
        );
        assert_eq!(
            vm.read32(0x2001_0108),
            96,
            "{label}: ramp_start arg2 must be EGT[3] == 96, not a RAM address"
        );
        assert_eq!(vm.read32(0x2001_0080 + 5 * 4), 96, "{label}: V_P_TOTAL[5]");
        assert_eq!(vm.read32(0x2001_0040 + 5 * 4), 0, "{label}: V_P_N[5]");
    }
}

#[test]
fn arm_e2e_issue653_update_voice_mirror_param_ext_sat_and_tbb() {
    let src = r#"
target test : arm(cortex_m33) {
    space Flash : code        @ 0x10000000..0x1003FFFF;
    space Ram   : ram         @ 0x20000000..0x2007FFFF;
    space Frame : state_frame @ 0x20080000..0x200807FF;
    stack Msp                 @ 0x20080800..0x20080FFF;
}

static mut V_MIRROR: [u8; 256] @ 0x20010000;
static mut CASES: [u8; 8] = [0u8, 63u8, 64u8, 127u8, 128u8, 191u8, 192u8, 255u8];

#[inline(never)]
fn update_voice_mirror(v: u8 in 0..=15, field: u8, value: u8) {
    if field > 12u8 {
        return;
    }
    let m: u8 = match field {
        1u8 => value as| u8 in 0..=63,
        4u8 => value as| u8 in 0..=127,
        7u8 => value as| u8 in 0..=127,
        5u8 => ((value as i8) as| i8 in -64..=63) as u8,
        6u8 => ((value as i8) as| i8 in -64..=63) as u8,
        12u8 => if v == 0u8 { 0u8 } else { value & 1u8 },
        _ => value,
    };
    let idx: u16 = ((v as u16) << 4u16) +% (field as u16);
    V_MIRROR[idx] = m;
}

pub fn main() {
    for i in 0u32..256u32 {
        V_MIRROR[i] = 0xAAu8;
    }
    // Exercise every field 0..=15 across v=0..=7 with distinct test values.
    for v in 0u8..8u8 {
        let val: u8 = CASES[v as u32];
        for f in 0u8..16u8 {
            update_voice_mirror(v as! _, f, val);
        }
    }
    // Also check v=15 with field=12 and odd value.
    update_voice_mirror(15u8, 12u8, 0xFFu8);
    update_voice_mirror(15u8, 13u8, 0x11u8);
}
"#;
    let prog = aun_front::compile_str(0, src).expect("front #653");
    let out = compile_arm(&prog, CompileOptions::release()).expect("arm #653");
    let asm = &out.asm_listing;
    let fn_start = asm
        .find("// fn update_voice_mirror")
        .expect("update_voice_mirror");
    let body = &asm[fn_start..];
    let fn_end = body[1..].find("// fn ").map_or(body.len(), |i| i + 1);
    let fn_asm = &body[..fn_end];
    let uxtb_count = fn_asm
        .lines()
        .filter(|l| l.trim().starts_with("uxtb "))
        .count();
    assert!(
        uxtb_count <= 4,
        "issue #653: expected <= 4 uxtb instructions (prologue + idx), got {uxtb_count}:\n{fn_asm}"
    );
    assert!(
        fn_asm.contains("usat ") && fn_asm.contains("ssat "),
        "issue #653: expected usat/ssat saturating clamps:\n{fn_asm}"
    );
    assert!(
        fn_asm.contains("tbb [pc,"),
        "issue #653: expected tbb [pc, rN] jump table dispatch:\n{fn_asm}"
    );

    let mut vm = ThumbVm::new();
    vm.load_flash(&out.resident_bin);
    let stop = vm.run(500_000);
    assert!(matches!(stop, StopReason::HaltLoop(_)), "got {stop:?}");

    let cases: [u8; 8] = [0, 63, 64, 127, 128, 191, 192, 255];
    for (v, &val) in cases.iter().enumerate() {
        for f in 0u8..16u8 {
            let got = vm.read8(0x2001_0000 + ((v as u32) << 4) + u32::from(f));
            let expected = if f > 12 {
                0xAAu8
            } else {
                match f {
                    1 => val.min(63),
                    4 | 7 => val.min(127),
                    5 | 6 => (val as i8).clamp(-64, 63) as u8,
                    12 => {
                        if v == 0 {
                            0
                        } else {
                            val & 1
                        }
                    }
                    _ => val,
                }
            };
            assert_eq!(got, expected, "V_MIRROR[v={v}, f={f}] (val={val})");
        }
    }
    assert_eq!(vm.read8(0x2001_0000 + (15 << 4) + 12), 1);
    assert_eq!(vm.read8(0x2001_0000 + (15 << 4) + 13), 0xAA);
}

#[test]
fn arm_e2e_issue667_mmc1_hot_loop_mmio_base_sharing_r12_and_select_cmp_fusion() {
    let src = r#"
target test : arm(cortex_m33) {
    space Flash : code        @ 0x10000000..0x1003FFFF;
    space Ram   : ram         @ 0x20000000..0x2007FFFF;
    space Frame : state_frame @ 0x20080000..0x200807FF;
    stack Msp                 @ 0x20080800..0x20080FFF;
}

// Three nearby MMIO-style registers at +0, +16, +28 bytes (mirroring PIO0_FSTAT/TXF1/RXF0).
volatile static mut IO_STAT: u32 @ 0x20020004;
volatile static mut IO_TX: u32 @ 0x20020014;
volatile static mut IO_RX: u32 @ 0x20020020;

static mut REGS: [u8; 4] @ 0x20020100;
static mut NEXT_MAP: [u32; 4] @ 0x20020110;
static mut PCM: [u8; 16] @ 0x20020140;
static mut BUS_SEQ: [u32; 16] @ 0x20020180;
static mut SEQ_IDX: u32 @ 0x200201C0;
static mut OUT_LOG: [u32; 4] @ 0x200201D0;

#[inline(never)]
fn cold_helper(x: u32) {
    OUT_LOG[2u32] = OUT_LOG[2u32] +% x +% 1u32;
}

#[inline(never)]
fn mmc1_hot_loop() {
    REGS[0u32] = 12u8;
    REGS[1u32] = 0u8;
    REGS[2u32] = 0u8;
    REGS[3u32] = 0u8;
    let mut pages: u32 = NEXT_MAP[0u32];
    let mut shift: u32 = 16u32;
    let mut inhibit: bool = false;
    let mut pending: u32 = 0u32;
    let mut ram_page: u32 = 0xE000u32;
    loop {
        while (IO_STAT & 256u32) != 0u32 {}
        let bus: u32 = IO_RX;
        if SEQ_IDX >= 11u32 {
            break;
        }
        IO_RX = BUS_SEQ[SEQ_IDX];
        SEQ_IDX = SEQ_IDX +% 1u32;
        if likely((bus & 0x8000u32) == 0u32) {
            if likely((bus & 0x0100_0000u32) != 0u32) {
                let ofs: u32 = (bus & pages & 15u32) | (pages >> 16u32);
                IO_TX = PCM[ofs & 15u32] as u32;
            } else {
                if (bus & 0x0080_0000u32) != 0u32 {
                    shift = 16u32;
                    REGS[0u32] = REGS[0u32] | 12u8;
                    inhibit = true;
                    continue;
                }
                if inhibit {
                    continue;
                }
                inhibit = true;
                let next: u32 = (shift >> 1u32) | ((bus >> 12u32) & 16u32);
                if (shift & 1u32) == 0u32 {
                    shift = next;
                    if (next & 1u32) != 0u32 {
                        pending = 5u32;
                    }
                    continue;
                }
                shift = 16u32;
                let reg: u32 = (bus >> 13u32) & 3u32;
                REGS[reg] = next as u8;
                pages = NEXT_MAP[reg];
                if likely(reg == 3u32) {
                    ram_page = 0xE000u32 | (next & 16u32);
                }
                pending = 3u32;
                continue;
            }
        }
        inhibit = false;
        if pending != 0u32 {
            if pending == 3u32 {
                cold_helper(shift);
                pending = 0u32;
            } else {
                pending = pending -% 1u32;
            }
        }
    }
    OUT_LOG[0u32] = ram_page;
    OUT_LOG[1u32] = pages;
    OUT_LOG[3u32] = shift;
}

pub fn main() {
    IO_STAT = 0u32;
    NEXT_MAP[0] = 0x0000_000Fu32;
    NEXT_MAP[1] = 0x0000_0007u32;
    NEXT_MAP[2] = 0x0000_0003u32;
    NEXT_MAP[3] = 0x0000_000Au32;
    PCM[0] = 0x5Au8;
    // Feed 5 serial writes targeting reg=3 (bits 14:13 = 3 => 0x6000) with data bit 16 set on bit 4
    // (producing next = 0x10 -> ram_page = 0xE010), separated by reads to clear inhibit.
    // bus: bit15=0, bit24=0 (write), bit23=0 (no reset), bit16=data bit, bits14:13=reg.
    IO_RX = 0x0000_6000u32; // write bit 0 = 0
    BUS_SEQ[0] = 0x0100_0000u32; // read -> clears inhibit
    BUS_SEQ[1] = 0x0000_6000u32; // write bit 1 = 0
    BUS_SEQ[2] = 0x0100_0000u32;
    BUS_SEQ[3] = 0x0000_6000u32; // write bit 2 = 0
    BUS_SEQ[4] = 0x0100_0000u32;
    BUS_SEQ[5] = 0x0000_6000u32; // write bit 3 = 0
    BUS_SEQ[6] = 0x0100_0000u32;
    BUS_SEQ[7] = 0x0001_6000u32; // write bit 4 = 1 -> next = 0x10, reg = 3!
    BUS_SEQ[8] = 0x0100_0000u32; // read -> triggers cold_helper(16)
    BUS_SEQ[9] = 0x0100_0000u32;
    SEQ_IDX = 0u32;
    OUT_LOG[2] = 0u32;
    mmc1_hot_loop();
}
"#;
    let prog = aun_front::compile_str(0, src).expect("front #667");
    let out = compile_arm(&prog, CompileOptions::release()).expect("arm #667");
    let asm = &out.asm_listing;
    let fn_start = asm.find("// fn mmc1_hot_loop").expect("mmc1_hot_loop");
    let body = &asm[fn_start..];
    let fn_end = body[1..].find("// fn ").map_or(body.len(), |i| i + 1);
    let fn_asm = &body[..fn_end];
    // 1. Nearby MMIO IO_RX (+28) and IO_TX (+16) must fold onto IO_STAT's base register.
    assert!(
        fn_asm.contains(", #28]") && fn_asm.contains(", #16]"),
        "issue #667: expected nearby MMIO offsets #28 and #16 off shared base reg:\n{fn_asm}"
    );
    // 2. `if likely(reg == 3)` must fuse cmp+select directly without materializing 0/1 bool.
    assert!(
        !(fn_asm.contains("ite eq\n    moveq ") && fn_asm.contains(", #1\n    movne ")),
        "issue #667: reg == 3 select must not materialize a 0/1 boolean:\n{fn_asm}"
    );

    let mut vm = ThumbVm::new();
    vm.load_flash(&out.resident_bin);
    let stop = vm.run(500_000);
    assert!(matches!(stop, StopReason::HaltLoop(_)), "got {stop:?}");
    // Verify serial writes, reg=3 ram_page update, pages update, and cold_helper call!
    assert_eq!(vm.read8(0x2002_0103), 0x10, "REGS[3] == 0x10");
    assert_eq!(vm.read32(0x2002_01D0), 0xE010, "ram_page == 0xE010");
    assert_eq!(vm.read32(0x2002_01D4), 0x0000_000A, "pages == NEXT_MAP[3]");
    assert_eq!(vm.read32(0x2002_01D8), 17, "cold_helper(16) ran once");
    assert_eq!(vm.read32(0x2002_01DC), 16, "shift reset to 16");
}

#[test]
fn arm_e2e_issue669_render_voice_svf_hot_loop_no_mov_or_r9_reload() {
    let src = r#"
        target pico2 : arm(cortex_m33) {
            space XipFlash @ 0x10000000..0x103FFFFF;
            space SramData @ 0x20040000..0x2007FFFF;
            space ScratchX @ 0x20080000..0x20080FFF;
            stack Msp      @ 0x20081000..0x20081FFF;
        }

        static mut VOICE_OSC: [i16; 32] @ 0x20040100;
        static mut V_IC1: [i32; 16] @ 0x20040200;
        static mut V_IC2: [i32; 16] @ 0x20040240;
        static mut V_SVF_A1: [i32; 16] @ 0x20040280;
        static mut V_SVF_A2: [i32; 16] @ 0x200402C0;
        static mut V_SVF_A3: [i32; 16] @ 0x20040300;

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
        fn render_voice_svf_lp(v: u8, fmode: u8, len: u32) {
            let mut ic1: i32 = V_IC1[v as u32];
            let mut ic2: i32 = V_IC2[v as u32];
            let svf_a1: i32 = V_SVF_A1[v as u32];
            let svf_a2: i32 = V_SVF_A2[v as u32];
            let svf_a3: i32 = V_SVF_A3[v as u32];
            if fmode == 1u8 {
                for n in 0u32..len {
                    let x: i32 = (VOICE_OSC[n] as i32) << 8i32;
                    let v3: i32 = x -% ic2;
                    let v1: i32 = mac_shr28_i32(svf_a1, ic1, svf_a2, v3);
                    let v2: i32 = ic2 +% mac_shr28_i32(svf_a2, ic1, svf_a3, v3);
                    ic1 = ((v1 *% 2i32) -% ic1) as| i32 in -1073741824..=1073741823;
                    ic2 = ((v2 *% 2i32) -% ic2) as| i32 in -1073741824..=1073741823;
                    VOICE_OSC[n] = (v2 >> 8i32) as| i16;
                }
            } else {
                for n in 0u32..len {
                    let x: i32 = (VOICE_OSC[n] as i32) << 8i32;
                    let v3: i32 = x -% ic2;
                    let v1: i32 = mac_shr28_i32(svf_a1, ic1, svf_a2, v3);
                    let v2: i32 = ic2 +% mac_shr28_i32(svf_a2, ic1, svf_a3, v3);
                    ic1 = ((v1 *% 2i32) -% ic1) as| i32 in -1073741824..=1073741823;
                    ic2 = ((v2 *% 2i32) -% ic2) as| i32 in -1073741824..=1073741823;
                    VOICE_OSC[n] = (v1 >> 8i32) as| i16;
                }
            }
            V_IC1[v as u32] = ic1;
            V_IC2[v as u32] = ic2;
        }

        pub fn main() {
            V_IC1[0] = 10000i32;
            V_IC2[0] = -20000i32;
            V_SVF_A1[0] = 214748364i32;
            V_SVF_A2[0] = 42949673i32;
            V_SVF_A3[0] = 10737418i32;
            VOICE_OSC[0] = 16000i16;
            VOICE_OSC[1] = -12000i16;
            VOICE_OSC[2] = 24000i16;
            VOICE_OSC[3] = -28000i16;
            VOICE_OSC[4] = 8000i16;
            VOICE_OSC[5] = 4000i16;
            VOICE_OSC[6] = -16000i16;
            VOICE_OSC[7] = 12000i16;
            render_voice_svf_lp(0u8, 1u8, 8u32);
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front #669");
    let out = compile_arm(&prog, CompileOptions::release()).expect("arm #669");
    let asm = &out.asm_listing;
    let start = asm
        .find("// fn render_voice_svf_lp")
        .expect("render_voice_svf_lp");
    let rest = &asm[start + 1..];
    let end = rest.find("// fn ").unwrap_or(rest.len());
    let body = &rest[..end];

    let smull_pos = body.find("smull ").expect("smull in loop");
    let loop_hdr = body[..smull_pos].rfind(':').expect("loop label");
    let loop_hdr_line_start = body[..loop_hdr].rfind('\n').map_or(0, |i| i + 1);
    let loop_tail = body[smull_pos..]
        .find("\n    b")
        .map(|o| {
            body[smull_pos + o + 1..]
                .find('\n')
                .map_or(body.len(), |e| smull_pos + o + 1 + e)
        })
        .expect("loop back-branch");
    let loop_body = &body[loop_hdr_line_start..loop_tail];

    let mov_count = loop_body
        .lines()
        .filter(|l| l.trim_start().starts_with("mov "))
        .count();
    let r9_load_count = loop_body
        .lines()
        .filter(|l| l.trim_start().starts_with("ldr ") && l.contains("[r9,"))
        .count();
    let lsl_count = loop_body
        .lines()
        .filter(|l| l.trim_start().starts_with("lsl "))
        .count();
    assert_eq!(
        mov_count, 0,
        "issue #669: expected 0 mov instructions in SVF hot loop:\n{loop_body}"
    );
    assert_eq!(
        r9_load_count, 0,
        "issue #669: expected 0 [r9] reloads in SVF hot loop:\n{loop_body}"
    );
    assert_eq!(
        lsl_count, 0,
        "issue #669: expected fused `orr ..., lsl #4` with 0 standalone `lsl`:\n{loop_body}"
    );

    let mut vm = ThumbVm::new();
    vm.load_flash(&out.resident_bin);
    let stop = vm.run(200_000);
    assert!(matches!(stop, StopReason::HaltLoop(_)), "got {stop:?}");

    let input: [i16; 8] = [16000, -12000, 24000, -28000, 8000, 4000, -16000, 12000];
    let mut ic1: i32 = 10000;
    let mut ic2: i32 = -20000;
    let (a1, a2, a3) = (214748364i64, 42949673i64, 10737418i64);
    for (i, &s) in input.iter().enumerate() {
        let x = (s as i32) << 8;
        let v3 = x.wrapping_sub(ic2);
        let v1 = ((a1 * ic1 as i64 + a2 * v3 as i64) >> 28) as i32;
        let v2 = ic2.wrapping_add(((a2 * ic1 as i64 + a3 * v3 as i64) >> 28) as i32);
        ic1 = v1
            .wrapping_mul(2)
            .wrapping_sub(ic1)
            .clamp(-1073741824, 1073741823);
        ic2 = v2
            .wrapping_mul(2)
            .wrapping_sub(ic2)
            .clamp(-1073741824, 1073741823);
        let expected = (v2 >> 8).clamp(i16::MIN as i32, i16::MAX as i32) as i16;
        let got = vm.read16(0x20040100 + (i as u32) * 2) as i16;
        assert_eq!(got, expected, "sample {i}");
    }
    assert_eq!(vm.read32(0x20040200) as i32, ic1, "ic1");
    assert_eq!(vm.read32(0x20040240) as i32, ic2, "ic2");
}

#[test]
fn arm_e2e_issue670_shared_base_not_read_before_init() {
    let src = r#"
        target pico2 : arm(cortex_m33) {
            space XipFlash : code        @ 0x10000000..0x103FFFFF;
            space SramCode : sram_code   @ 0x20000000..0x2000FFFF;
            space SramData : ram         @ 0x20010000..0x2007FFFF;
            space ScratchX : state_frame @ 0x20080000..0x200807FF;
            stack Msp                    @ 0x20080800..0x20080FFF;
        }

        static mut SPSC_OFF: [u16; 256] @ 0x2007_CED8;
        static mut SPSC_VAL: [u8; 256]  @ 0x2007_D0D8;
        static mut SPSC_HEAD: u32       @ 0x2007_D1D8;
        static mut SPSC_TAIL: u32       @ 0x2007_D1DC;
        static mut ACC: u32             @ 0x2007_D200;

        #[inline(never)]
        fn queued_head() -> u32 {
            SPSC_HEAD
        }

        #[inline(never)]
        fn chip_write_reg(off: u16, val: u8) {
            ACC = ACC +% ((off as u32) << 8u32) +% (val as u32);
        }

        #[hot]
        #[inline(never)]
        pub fn spsc_drain_to_core() {
            let mut tail: u32 = SPSC_TAIL;
            let head: u32 = queued_head();
            while tail != head {
                let idx: u8 = (tail & 255u32) as u8;
                chip_write_reg(SPSC_OFF[idx], SPSC_VAL[idx]);
                tail = tail +% 1u32;
            }
            SPSC_TAIL = tail;
        }

        pub fn main() {
            SPSC_OFF[0] = 0x12u16;
            SPSC_VAL[0] = 0x34u8;
            SPSC_OFF[1] = 0x56u16;
            SPSC_VAL[1] = 0x78u8;
            SPSC_TAIL = 0u32;
            SPSC_HEAD = 2u32;
            ACC = 0u32;
            // Poison r6 before calling spsc_drain_to_core so reading uninitialized r6 faults/fails.
            unsafe {
                asm!(
                    "movw r6, #0xDEAD\nmovt r6, #0xBEEF",
                    clobbers(r6)
                );
            }
            spsc_drain_to_core();
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front #670");
    let out = compile_arm(&prog, CompileOptions::release()).expect("arm #670");
    let mut vm = ThumbVm::new();
    vm.load_flash(&out.resident_bin);
    let stop = vm.run(200_000);
    assert!(matches!(stop, StopReason::HaltLoop(_)), "got {stop:?}");
    assert_eq!(vm.read32(0x2007_D1DC), 2, "SPSC_TAIL updated to 2");
    assert_eq!(
        vm.read32(0x2007_D200),
        0x1234 + 0x5678,
        "ACC matches drained items"
    );
}

#[test]
fn arm_e2e_issue675_rv_mix_smmla_const_cse_and_hoist() {
    let src = r#"
        target pico2 : arm(cortex_m33) {
            space XipFlash : code        @ 0x10000000..0x103FFFFF;
            space SramCode : sram_code   @ 0x20000000..0x2000FFFF;
            space SramData : ram         @ 0x20010000..0x2007FFFF;
            space ScratchX : state_frame @ 0x20080000..0x200807FF;
            stack Msp                    @ 0x20080800..0x20080FFF;
        }

        type Q15 = fixed<i32, 15>;

        static mut RV_H: [i32; 128] @ 0x2001_0000;
        static mut RV_IN: [i32; 16] @ 0x2001_0400;

        #[inline(always)]
        fn mul_shr15_i32(a: i32, b: i32) -> i32 {
            (Q15::from_raw(a) * Q15::from_raw(b)).raw()
        }

        #[inline(always)]
        fn sat16(x: i32) -> i16 {
            x as| i16
        }

        #[space(SramCode)]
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
                RV_IN[i] = (i as i32) *% 100i32;
                for j in 0u32..8u32 {
                    RV_H[j *% 16u32 +% i] = ((i +% j) as i32) *% 250i32;
                }
            }
            rv_mix();
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front #675");
    let out = compile_arm(&prog, CompileOptions::release()).expect("arm #675");
    let asm = &out.asm_listing;
    let start = asm.find("// fn rv_mix").expect("rv_mix");
    let rest = &asm[start + 1..];
    let end = rest.find("// fn ").unwrap_or(rest.len());
    let body = &rest[..end];

    let movt_5a82_count = body.matches("#0x5A82").count();
    let mul_count = body.matches("smmla ").count() + body.matches("smmul ").count();
    assert_eq!(mul_count, 8, "expected 8 smmul/smmla instructions:\n{body}");
    assert_eq!(
        movt_5a82_count, 1,
        "issue #675: expected 0x5A82_0000 hoisted once before loop (got {movt_5a82_count}):\n{body}"
    );

    let mut vm = ThumbVm::new();
    vm.load_flash(&out.resident_bin);
    let stop = vm.run(500_000);
    assert!(matches!(stop, StopReason::HaltLoop(_)), "got {stop:?}");
    // Verify k = 0: x = 0, a = [0, 250, 500, 750, 1000, 1250, 1500, 1750]
    // sum(a) = 7000; (7000 * 11585) >> 15 = 2474.
    assert_eq!(vm.read32(0x2001_0000) as i32, 2474, "RV_H[0]");
}

#[test]
fn arm_e2e_issue681_loop_acc_across_call_not_in_r12() {
    let src = r#"
        target pico2 : arm(cortex_m33) {
            space XipFlash : code        @ 0x10000000..0x103FFFFF;
            space SramCode : sram_code   @ 0x20000000..0x2000FFFF;
            space SramData : ram         @ 0x20010000..0x2007FFFF;
            space ScratchX : state_frame @ 0x20080000..0x200807FF;
            stack Msp                    @ 0x20080800..0x20080FFF;
        }

        static mut DATA: [u8; 16] @ 0x2001_0000;
        static mut POS: u32       @ 0x2001_0020;
        static mut OUT: u32       @ 0x2001_0024;

        #[inline(never)]
        fn get(i: u32) -> u8 {
            // Clobber r12 (AAPCS caller-saved) just like Flash streaming path in #681!
            unsafe {
                asm!(
                    "movw r12, #0xDEAD\nmovt r12, #0xBEEF",
                    clobbers(r12)
                );
            }
            DATA[i & 15u32]
        }

        #[inline(always)]
        fn be(i: u32, n: u32) -> u32 {
            let mut v: u32 = 0u32;
            for k in 0u32..n {
                v = (v << 8u32) | (get(i +% k) as u32);
            }
            v
        }

        #[inline(never)]
        pub fn header() -> u32 {
            let p: u32 = POS;
            let magic: u32 = be(p, 4u32);
            POS = p +% 4u32;
            magic
        }

        pub fn main() {
            DATA[0] = 0x4Du8; // 'M'
            DATA[1] = 0x54u8; // 'T'
            DATA[2] = 0x68u8; // 'h'
            DATA[3] = 0x64u8; // 'd'
            POS = 0u32;
            OUT = header();
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front #681");
    let out = compile_arm(&prog, CompileOptions::release()).expect("arm #681");
    let mut vm = ThumbVm::new();
    vm.load_flash(&out.resident_bin);
    let stop = vm.run(200_000);
    assert!(matches!(stop, StopReason::HaltLoop(_)), "got {stop:?}");
    assert_eq!(
        vm.read32(0x2001_0024),
        0x4D54_6864,
        "issue #681: header() must read MThd (0x4D546864) even when get() clobbers r12:\n{}",
        out.asm_listing
    );
}

#[test]
fn arm_e2e_issue685_phi_slot_mul64_in_join_block() {
    let src = r#"
        target pico2 : arm(cortex_m33) {
            space XipFlash : code        @ 0x10000000..0x103FFFFF;
            space SramCode : sram_code   @ 0x20000000..0x2000FFFF;
            space SramData : ram         @ 0x20010000..0x2007FFFF;
            space ScratchX : state_frame @ 0x20080000..0x200807FF;
            stack Msp                    @ 0x20080800..0x20080FFF;
        }

        static mut SEQ_DATA: [u8; 16]  @ 0x2001_0000;
        static mut CACHE:    [u32; 256] @ 0x2001_0100;
        static mut FLASH:    bool      @ 0x2001_0600;
        static mut EDGE:     u32       @ 0x2001_0604;
        static mut FIRST:    u32       @ 0x2001_0608;
        static mut SECOND:   u32       @ 0x2001_060C;
        static mut OUT_A:    u32       @ 0x2001_0610;
        static mut OUT_B:    u32       @ 0x2001_0614;

        #[inline(never)]
        fn get(i: u32) -> u8 {
            if !FLASH { return SEQ_DATA[i]; }
            let slot: u32 = if i < EDGE { FIRST } else { SECOND };
            let w: u32 = CACHE[slot *% 64u32 +% ((i & 255u32) >> 2u32)];
            (w >> ((i & 3u32) << 3u32)) as u8
        }

        pub fn main() {
            FLASH = true;
            EDGE = 10u32;
            FIRST = 1u32;
            SECOND = 2u32;
            CACHE[0] = 0x0000_0000u32;
            CACHE[64 + 1] = 0xDDCC_BBAAu32;
            CACHE[128 + 3] = 0x4433_2211u32;
            OUT_A = get(5u32) as u32;  // slot=1 -> CACHE[64 + 1] byte 1 = 0xBB
            OUT_B = get(14u32) as u32; // slot=2 -> CACHE[128 + 3] byte 2 = 0x33
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front #685");
    let out = compile_arm(&prog, CompileOptions::release()).expect("arm #685");
    let mut vm = ThumbVm::new();
    vm.load_flash(&out.resident_bin);
    let stop = vm.run(200_000);
    assert!(matches!(stop, StopReason::HaltLoop(_)), "got {stop:?}");
    assert_eq!(
        vm.read32(0x2001_0610),
        0xBB,
        "issue #685: OUT_A (slot=FIRST=1) must be 0xBB:\n{}",
        out.asm_listing
    );
    assert_eq!(
        vm.read32(0x2001_0614),
        0x33,
        "issue #685: OUT_B (slot=SECOND=2) must be 0x33:\n{}",
        out.asm_listing
    );
}

#[test]
fn arm_e2e_issue745_const_div_rem_uses_hw_sdiv_udiv() {
    let src = r#"
        target pico2 : arm(cortex_m33) {
            space XipFlash @ 0x10000000..0x103FFFFF;
            space SramData @ 0x20000000..0x2007FFFF;
            space ScratchX @ 0x20080000..0x20080FFF;
            stack Msp      @ 0x20081000..0x20081FFF;
        }

        volatile static mut IN_S: i32 @ 0x20010000;
        volatile static mut IN_U: u32 @ 0x20010004;
        volatile static mut OUT_S: [i32; 7] @ 0x20010010;
        volatile static mut OUT_U: [u32; 6] @ 0x20010040;

        #[inline(never)]
        fn run_signed(x: i32) {
            OUT_S[0] = x / 16129i32;
            OUT_S[1] = x / 32512i32;
            OUT_S[2] = x / 129032i32;
            OUT_S[3] = x / 6i32;
            OUT_S[4] = x / 7i32;
            OUT_S[5] = x / -7i32;
            OUT_S[6] = x % 16129i32;
        }

        #[inline(never)]
        fn run_unsigned(x: u32) {
            OUT_U[0] = x / 16129u32;
            OUT_U[1] = x / 32512u32;
            OUT_U[2] = x / 129032u32;
            OUT_U[3] = x / 6u32;
            OUT_U[4] = x / 7u32;
            OUT_U[5] = x % 7u32;
        }

        pub fn main() {
            run_signed(IN_S);
            run_unsigned(IN_U);
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front #745");
    let out = compile_arm(&prog, CompileOptions::release()).expect("arm #745 speed");

    // #745: Cortex-M33 uses hardware sdiv/udiv (early termination) instead of unhoisted GM multiply.
    assert!(
        out.asm_listing.contains("sdiv ") && out.asm_listing.contains("udiv "),
        "issue #745: Cortex-M33 Speed mode should use hardware sdiv/udiv:\n{}",
        out.asm_listing
    );
    assert!(
        !out.asm_listing.contains("smmul ")
            && !out.asm_listing.contains("smmla ")
            && !out.asm_listing.contains("umull "),
        "issue #745: Cortex-M33 should not emit unhoisted GM multiply sequences:\n{}",
        out.asm_listing
    );

    let signed_inputs: [i32; 10] = [
        0,
        1,
        -1,
        16128,
        16129,
        -16129,
        -16130,
        129032 * 5 + 3,
        i32::MAX,
        i32::MIN,
    ];
    let unsigned_inputs: [u32; 10] = [
        0,
        1,
        6,
        7,
        16128,
        16129,
        32512 * 3 + 5,
        129032 * 5 + 3,
        0x8000_0000,
        u32::MAX,
    ];
    for (&s, &u) in signed_inputs.iter().zip(unsigned_inputs.iter()) {
        let mut vm = ThumbVm::new();
        vm.load_flash(&out.resident_bin);
        vm.write32(0x2001_0000, s as u32);
        vm.write32(0x2001_0004, u);
        let stop = vm.run(200_000);
        assert!(matches!(stop, StopReason::HaltLoop(_)), "got {stop:?}");

        let exp_s = [
            s / 16129,
            s / 32512,
            s / 129032,
            s / 6,
            s / 7,
            s / -7,
            s % 16129,
        ];
        for (i, &e) in exp_s.iter().enumerate() {
            let got = vm.read32(0x2001_0010 + (i as u32) * 4) as i32;
            assert_eq!(got, e, "signed case {i} mismatch for x={s}");
        }
        let exp_u = [u / 16129, u / 32512, u / 129032, u / 6, u / 7, u % 7];
        for (i, &e) in exp_u.iter().enumerate() {
            let got = vm.read32(0x2001_0040 + (i as u32) * 4);
            assert_eq!(got, e, "unsigned case {i} mismatch for x={u}");
        }
    }

    // Size mode must still use compact hardware sdiv/udiv.
    let mut size_prog = aun_front::compile_str(0, src).expect("front #737 size");
    size_prog.opt_goal = aun_ir::OptGoal::Size;
    let out_size = compile_arm(&size_prog, CompileOptions::release()).expect("arm #737 size");
    assert!(
        out_size.asm_listing.contains("sdiv ") && out_size.asm_listing.contains("udiv "),
        "issue #737: Size mode should retain hardware sdiv/udiv:\n{}",
        out_size.asm_listing
    );
}

#[test]
fn arm_e2e_issue741_const_udiv_preserves_cluster_pinned_base_reg() {
    // Mirrors rp2350_midi::scaled_velocity (#741): two live indexed table pointers
    // across an unsigned `/ 16129u32` (add_indicator=true -> umull + sub + add lsr #1).
    // The shared-pointer cluster base in r2 must remain intact for the post-division load.
    let src = r#"
        target pico2 : arm(cortex_m33) {
            space XipFlash @ 0x10000000..0x103FFFFF;
            space SramData @ 0x20000000..0x2007FFFF;
            space ScratchX @ 0x20080000..0x20080FFF;
            stack Msp      @ 0x20081000..0x20081FFF;
        }

        static mut CH_VOL:  [u8; 16] @ 0x20010000;
        static mut CH_EXPR: [u8; 16] @ 0x20010010;
        static mut VOICE_VEL:   [u8; 84] @ 0x20010100;
        static mut VOICE_EXTRA: [u8; 84] @ 0x20010154;
        volatile static mut IN_V: u32 @ 0x20010200;
        volatile static mut IN_C: u32 @ 0x20010204;
        volatile static mut OUT_Q: u32 @ 0x20010210;
        volatile static mut OUT_E: u32 @ 0x20010214;

        #[inline(never)]
        fn scaled_velocity(v: u32, ch: u32) -> u32 {
            let vel = VOICE_VEL[v] as u32;
            let vol = CH_VOL[ch] as u32;
            let expr = CH_EXPR[ch] as u32;
            let prod = (vel * vol) * expr;
            let q = prod / 16129u32;
            let extra = VOICE_EXTRA[v] as u32;
            OUT_E = extra;
            q + extra
        }

        pub fn main() {
            VOICE_VEL[3u32] = 127u8;
            VOICE_EXTRA[3u32] = 42u8;
            CH_VOL[5u32] = 100u8;
            CH_EXPR[5u32] = 127u8;
            OUT_Q = scaled_velocity(IN_V, IN_C);
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front #741");
    let out = compile_arm(&prog, CompileOptions::release()).expect("arm #741");
    assert!(
        out.asm_listing.contains("udiv "),
        "issue #745/#741: expected hardware udiv for / 16129u32:\n{}",
        out.asm_listing
    );
    let mut vm = ThumbVm::new();
    vm.load_flash(&out.resident_bin);
    vm.write32(0x2001_0200, 3);
    vm.write32(0x2001_0204, 5);
    let stop = vm.run(200_000);
    assert!(
        matches!(stop, StopReason::HaltLoop(_)),
        "issue #741: VM must not crash with unmapped read, got {stop:?}:\n{}",
        out.asm_listing
    );
    let expected_q = (127u32 * 100 * 127) / 16129; // = 100
    assert_eq!(vm.read32(0x2001_0214), 42, "VOICE_EXTRA[3] must be 42");
    assert_eq!(
        vm.read32(0x2001_0210),
        expected_q + 42,
        "scaled_velocity result mismatch"
    );
}

#[test]
fn arm_e2e_issue750_751_mut_self_reg_pinning_and_pow2_stride() {
    // #750: `&mut self` must stay in a callee-saved register (`mov rX, r0`) without storing to
    // its static param slot and reloading via movw/movt/ldr, and derived `self.field` addresses
    // must fold directly into `[rSelf, #imm]` without spilling to `[r9]`.
    // #751: Indexing a 64-byte power-of-2 struct array (`VOICE_CTRL[v]`) must emit a single
    // shifted-add (`add ..., lsl #6`) instead of `movs #64; mul; adds`.
    let src = r#"
        target pico2 : arm(cortex_m33) {
            space XipFlash @ 0x10000000..0x103FFFFF;
            space SramData @ 0x20000000..0x2007FFFF;
            space ScratchX @ 0x20080000..0x20080FFF;
            stack Msp      @ 0x20081000..0x20081FFF;
        }

        struct VoiceCtrl {
            active: u8,
            note: u8,
            vel: u8,
            gate: u8,
            phase: u32,
            inc: u32,
            env: u32,
            env_rate: u32,
            lfo_phase: u32,
            lfo_depth: u32,
            cutoff: u32,
            pad0: u32,
            pad1: u32,
            pad2: u32,
            pad3: u32,
            pad4: u32,
            pad5: u32,
            pad6: u32,
            pad7: u32,
        }

        static mut VOICE_CTRL: [VoiceCtrl; 16] @ 0x20010000;
        volatile static mut OUT_SUM: u32 @ 0x20011000;

        impl VoiceCtrl {
            #[inline(never)]
            fn update_control(&mut self, v: u8) {
                if self.active == 0u8 {
                    return;
                }
                self.phase = self.phase +% self.inc;
                if self.gate != 0u8 {
                    self.env = self.env +% self.env_rate;
                } else if self.env > self.env_rate {
                    self.env = self.env -% self.env_rate;
                } else {
                    self.env = 0u32;
                    self.active = 0u8;
                }
                self.lfo_phase = self.lfo_phase +% self.lfo_depth;
                self.cutoff = self.cutoff +% (v as u32);
                OUT_SUM = OUT_SUM +% self.phase +% self.env +% self.cutoff +% self.lfo_phase;
            }
        }

        pub fn main() {
            OUT_SUM = 0u32;
            VOICE_CTRL[3u8].active = 1u8;
            VOICE_CTRL[3u8].gate = 1u8;
            VOICE_CTRL[3u8].phase = 10u32;
            VOICE_CTRL[3u8].inc = 5u32;
            VOICE_CTRL[3u8].env = 100u32;
            VOICE_CTRL[3u8].env_rate = 20u32;
            VOICE_CTRL[3u8].lfo_phase = 7u32;
            VOICE_CTRL[3u8].lfo_depth = 3u32;
            VOICE_CTRL[3u8].cutoff = 50u32;

            VOICE_CTRL[11u8].active = 1u8;
            VOICE_CTRL[11u8].gate = 0u8;
            VOICE_CTRL[11u8].phase = 1u32;
            VOICE_CTRL[11u8].inc = 2u32;
            VOICE_CTRL[11u8].env = 30u32;
            VOICE_CTRL[11u8].env_rate = 10u32;
            VOICE_CTRL[11u8].lfo_phase = 4u32;
            VOICE_CTRL[11u8].lfo_depth = 6u32;
            VOICE_CTRL[11u8].cutoff = 9u32;

            for v in 0u8..16u8 {
                VOICE_CTRL[v].update_control(v);
            }
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front #750/#751");
    let out = compile_arm(&prog, CompileOptions::release()).expect("arm #750/#751");
    let asm = &out.asm_listing;

    // #750: `update_control` must not spill `&mut self` or derived field addresses to `[r9]`.
    let update_asm = asm
        .split("__VoiceCtrl__update_control_0:\n")
        .nth(1)
        .expect("update_control label")
        .split("\n.align 2\n")
        .next()
        .unwrap();
    assert!(
        !update_asm.contains("[r9"),
        "issue #750: update_control must not spill &mut self or field pointers to [r9]:\n{update_asm}"
    );
    assert!(
        update_asm.contains("    mov r4, r0\n") || update_asm.contains("    mov r5, r0\n"),
        "issue #750: update_control should keep &mut self in a callee-saved reg:\n{update_asm}"
    );

    // #751: `main` must index 64B `VOICE_CTRL[v]` via shifted-add `lsl #6`, with zero `mul`.
    let main_asm = asm.split("__main_1:\n").nth(1).expect("main label");
    assert!(
        main_asm.contains("lsl #6"),
        "issue #751: expected `add ..., lsl #6` for 64B struct array stride:\n{main_asm}"
    );
    assert!(
        !main_asm.contains("    mul "),
        "issue #751: power-of-2 struct stride must not emit `mul`:\n{main_asm}"
    );

    // Execute in ThumbVm and verify exact output.
    let mut vm = ThumbVm::new();
    vm.load_flash(&out.resident_bin);
    let stop = vm.run(200_000);
    assert!(
        matches!(stop, StopReason::HaltLoop(_)),
        "VM halted unexpectedly: {stop:?}\n{asm}"
    );
    // Voice 3: phase=15, env=120, cutoff=53, lfo=10 -> 198
    // Voice 11: phase=3, env=20, cutoff=20, lfo=10 -> 53
    // Total = 251
    assert_eq!(vm.read32(0x2001_1000), 198 + 53, "OUT_SUM mismatch");
}

#[test]
fn arm_e2e_issue753_spilled_mut_self_short_circuit_fallthrough_preserves_r1() {
    // #753: When `&mut self` is spilled to `[r9, #off]` under high register pressure and read
    // across short-circuit `||` fallthrough blocks, `cse_frame_loads` keeps the cached pointer
    // in `r1` across fallthrough-only `__bb` labels. `is_reg_dead_after` must not treat
    // conditional branches or `__bb` labels as killing `r0..r3`, or `elide_ping_pong_and_dead_movs`
    // deletes `mov r1, r3` while the fallthrough block still executes `mov r3, r1` (null deref).
    let src = r#"
        target pico2 : arm(cortex_m33) {
            space XipFlash @ 0x10000000..0x103FFFFF;
            space SramData @ 0x20000000..0x2007FFFF;
            space ScratchX @ 0x20080000..0x20080FFF;
            stack Msp      @ 0x20081000..0x20081FFF;
        }

        struct VoiceCtrl {
            f0: u32,
            f1: u32,
            f2: u32,
            f3: u32,
            f4: u32,
            f5: u32,
            p_n: u32,
            p_total: u32,
            pg: i32,
            pitch: u16,
            prev_pitch: u16,
            f10: u32,
            f11: u32,
            f12: u32,
            f13: u32,
            f14: u32,
            pend_on: bool,
            active: u8,
            pad0: u8,
            pad1: u8,
        }

        static mut VOICE_CTRL: [VoiceCtrl; 4] @ 0x20010000;
        volatile static mut OUT_PORTA: u32 @ 0x20011000;
        volatile static mut OUT_SUM: u32 @ 0x20011004;
        volatile static mut IN0: u32 @ 0x20011008;

        impl VoiceCtrl {
            #[inline(never)]
            fn update_portamento(&mut self, v: u8, pbase: u32) {
                OUT_PORTA = OUT_PORTA +% (self.p_n +% self.p_total) +% pbase +% (v as u32);
            }

            #[inline(never)]
            fn update_control(&mut self, v: u8, is_sfx: bool, pbase: u32) {
                let mut a0: u32 = IN0;
                let mut a1: u32 = IN0 +% 1u32;
                let mut a2: u32 = IN0 +% 2u32;
                let mut a3: u32 = IN0 +% 3u32;
                let mut a4: u32 = IN0 +% 4u32;
                let mut a5: u32 = IN0 +% 5u32;
                let mut a6: u32 = IN0 +% 6u32;
                let mut a7: u32 = IN0 +% 7u32;
                let mut a8: u32 = IN0 +% 8u32;
                for _i in 0u8..4u8 {
                    a0 = a0 +% 1u32;
                    a1 = a1 +% 2u32;
                    a2 = a2 +% 3u32;
                    a3 = a3 +% 4u32;
                    a4 = a4 +% 5u32;
                    a5 = a5 +% 6u32;
                    a6 = a6 +% 7u32;
                    a7 = a7 +% 8u32;
                    a8 = a8 +% 9u32;
                }
                if self.active == 0u8 {
                    OUT_SUM = a0 +% a1 +% a2 +% a3 +% a4 +% a5 +% a6 +% a7 +% a8;
                    return;
                }
                if is_sfx {
                    self.pg = self.pitch as i32;
                    self.p_n = 0u32;
                    self.p_total = 0u32;
                } else if self.pitch != self.prev_pitch || self.pend_on || self.p_n < self.p_total {
                    self.update_portamento(v, pbase);
                }
                for _j in 0u8..4u8 {
                    a0 = a0 +% 1u32;
                    a1 = a1 +% 2u32;
                    a2 = a2 +% 3u32;
                    a3 = a3 +% 4u32;
                    a4 = a4 +% 5u32;
                    a5 = a5 +% 6u32;
                    a6 = a6 +% 7u32;
                    a7 = a7 +% 8u32;
                }
                OUT_SUM = a0 +% a1 +% a2 +% a3 +% a4 +% a5 +% a6 +% a7 +% a8 +% (self.pg as u32);
            }
        }

        pub fn main() {
            OUT_PORTA = 0u32;
            IN0 = 1u32;
            // Voice 0: pitch == prev_pitch, pend_on == false, p_n < p_total -> falls through BOTH
            // short-circuit branches into the 3rd arm (`self.p_n < self.p_total`).
            VOICE_CTRL[0u8].active = 1u8;
            VOICE_CTRL[0u8].pitch = 0x4500u16;
            VOICE_CTRL[0u8].prev_pitch = 0x4500u16;
            VOICE_CTRL[0u8].pend_on = false;
            VOICE_CTRL[0u8].p_n = 2u32;
            VOICE_CTRL[0u8].p_total = 5u32;

            // Voice 1: all three conditions false -> falls through all 3 arms without calling.
            VOICE_CTRL[1u8].active = 1u8;
            VOICE_CTRL[1u8].pitch = 0x4500u16;
            VOICE_CTRL[1u8].prev_pitch = 0x4500u16;
            VOICE_CTRL[1u8].pend_on = false;
            VOICE_CTRL[1u8].p_n = 5u32;
            VOICE_CTRL[1u8].p_total = 5u32;

            VOICE_CTRL[0u8].update_control(0u8, false, 100u32);
            VOICE_CTRL[1u8].update_control(1u8, false, 100u32);
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front #753");
    let out = compile_arm(&prog, CompileOptions::release()).expect("arm #753");

    let mut vm = ThumbVm::new();
    vm.load_flash(&out.resident_bin);
    let stop = vm.run(200_000);
    assert!(
        matches!(stop, StopReason::HaltLoop(_)),
        "issue #753: VM crashed (likely null deref on spilled &mut self):\n{stop:?}\n{}",
        out.asm_listing
    );
    // Voice 0 triggers update_portamento: 2 + 5 + 100 + 0 = 107; Voice 1 does not.
    assert_eq!(vm.read32(0x2001_1000), 107, "OUT_PORTA mismatch");
}

#[test]
fn arm_e2e_issue760_large_mut_self_method_pins_self_in_callee_saved_reg() {
    // #760: In a large `&mut self` method with many competing cross-block temporaries and a
    // call (mirroring `VoiceCtrl::update_control`), `&mut self` with 10+ field accesses across
    // multiple blocks must outrank short-lived temps and stay pinned in a callee-saved register
    // (`mov r4..r11, r0`) instead of taking `r12` and immediately spilling to `[r9]`.
    let src = r#"
        target pico2 : arm(cortex_m33) {
            space XipFlash @ 0x10000000..0x103FFFFF;
            space SramData @ 0x20000000..0x2007FFFF;
            space ScratchX @ 0x20080000..0x20080FFF;
            stack Msp      @ 0x20081000..0x20081FFF;
        }

        struct VoiceCtrl {
            active: u8,
            gate: u8,
            pend_on: bool,
            mode: u8,
            phase: u32,
            inc: u32,
            env: u32,
            env_rate: u32,
            lfo: u32,
            lfo_rate: u32,
            p_n: u32,
            p_total: u32,
            pg: i32,
            pitch: u16,
            prev_pitch: u16,
            cutoff: u32,
        }

        static mut VOICE_CTRL: [VoiceCtrl; 4] @ 0x20010000;
        volatile static mut IN0: u32 @ 0x20011000;
        volatile static mut OUT_SUM: u32 @ 0x20011004;

        impl VoiceCtrl {
            #[inline(never)]
            fn helper(&mut self, v: u8) {
                self.cutoff = self.cutoff +% (v as u32);
            }

            #[inline(never)]
            fn update_control(&mut self, v: u8) {
                let t0: u32 = IN0 +% 1u32;
                let t1: u32 = IN0 +% 2u32;
                let t2: u32 = IN0 +% 3u32;
                let t3: u32 = IN0 +% 4u32;
                let t4: u32 = IN0 +% 5u32;
                let t5: u32 = IN0 +% 6u32;
                let t6: u32 = IN0 +% 7u32;
                let t7: u32 = IN0 +% 8u32;
                if self.active == 0u8 {
                    OUT_SUM = t0 +% t1 +% t2 +% t3 +% t4 +% t5 +% t6 +% t7;
                    return;
                }
                self.phase = self.phase +% self.inc;
                if self.gate != 0u8 {
                    self.env = self.env +% self.env_rate;
                } else if self.env > self.env_rate {
                    self.env = self.env -% self.env_rate;
                } else {
                    self.env = 0u32;
                    self.active = 0u8;
                }
                self.lfo = self.lfo +% self.lfo_rate;
                if self.pitch != self.prev_pitch || self.pend_on || self.p_n < self.p_total {
                    self.helper(v);
                }
                OUT_SUM = t0 +% t1 +% t2 +% t3 +% t4 +% t5 +% t6 +% t7
                    +% self.phase +% self.env +% self.lfo +% self.cutoff;
            }
        }

        pub fn main() {
            IN0 = 1u32;
            VOICE_CTRL[0u8].active = 1u8;
            VOICE_CTRL[0u8].gate = 1u8;
            VOICE_CTRL[0u8].phase = 10u32;
            VOICE_CTRL[0u8].inc = 5u32;
            VOICE_CTRL[0u8].env = 20u32;
            VOICE_CTRL[0u8].env_rate = 3u32;
            VOICE_CTRL[0u8].lfo = 7u32;
            VOICE_CTRL[0u8].lfo_rate = 2u32;
            VOICE_CTRL[0u8].p_n = 1u32;
            VOICE_CTRL[0u8].p_total = 4u32;
            VOICE_CTRL[0u8].cutoff = 50u32;
            VOICE_CTRL[0u8].update_control(3u8);
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front #760");
    let out = compile_arm(&prog, CompileOptions::release()).expect("arm #760");
    let update_asm = out
        .asm_listing
        .split("__VoiceCtrl__update_control_1:\n")
        .nth(1)
        .expect("update_control label")
        .split("\n.align 2\n")
        .next()
        .unwrap();
    // Prologue must pin `r0` (`&mut self`) into a callee-saved register (`r4..r8, r10, r11`),
    // NOT `mov r12, r0` or `str r0, [r9, ...]`.
    let prologue = update_asm
        .split("__VoiceCtrl__update_control_1__bb0:\n")
        .next()
        .unwrap();
    let pinned_callee_saved = ["r4", "r5", "r6", "r7", "r8", "r10", "r11"]
        .iter()
        .any(|r| prologue.contains(&format!("    mov {r}, r0\n")));
    assert!(
        pinned_callee_saved,
        "issue #760: &mut self must be pinned in a callee-saved reg in prologue:\n{update_asm}"
    );

    let mut vm = ThumbVm::new();
    vm.load_flash(&out.resident_bin);
    let stop = vm.run(200_000);
    assert!(matches!(stop, StopReason::HaltLoop(_)), "got {stop:?}");
    // t0..t7 = 2+3+4+5+6+7+8+9 = 44; phase=15, env=23, lfo=9, cutoff=53 -> 144.
    assert_eq!(vm.read32(0x2001_1004), 144, "OUT_SUM mismatch");
}

#[test]
fn arm_e2e_issue758_fixed_u32_32_umul_hi_and_newton_raphson_div_pow56() {
    // #758: `fixed<u32, 32>` (UQ0.32) lowers `*%` directly to a single 1-cycle `umull`
    // returning the high 32 bits of the 32x32->64 unsigned product, enabling pure-Aun
    // Newton-Raphson `(1 << 56) / d` with 1 `udiv`.
    let src = r#"
        target pico2 : arm(cortex_m33) {
            space XipFlash @ 0x10000000..0x103FFFFF;
            space SramData @ 0x20000000..0x2007FFFF;
            space ScratchX @ 0x20080000..0x20080FFF;
            stack Msp      @ 0x20081000..0x20081FFF;
        }

        volatile static mut IN_D: u32 @ 0x20010000;
        volatile static mut OUT_Q: u32 @ 0x20010004;
        volatile static mut OUT_HI: u32 @ 0x20010008;

        type Uq32 = fixed<u32, 32>;
        type Uq31 = fixed<u32, 31>;

        #[inline(always)]
        fn umul_hi(a: u32, b: u32) -> u32 {
            (Uq32::from_raw(a) *% Uq32::from_raw(b)).raw()
        }

        #[inline(never)]
        fn div_pow56_u32(d: u32) -> u32 {
            let dh: u32 = (d >> 13u32) +% 1u32;
            let q0: u32 = 0x8000_0000u32 / dh;
            // rem44 = (1 << 44) - d * q0 (fits in u32)
            let prod0_lo: u32 = d *% q0;
            let prod0_hi: u32 = umul_hi(d, q0);
            let borrow0: u32 = if prod0_lo != 0u32 { 1u32 } else { 0u32 };
            let rem_hi: u32 = 0x1000u32 -% prod0_hi -% borrow0;
            let rem_lo: u32 = 0u32 -% prod0_lo;
            // rem44 >> 1 fits in u32: (rem_hi << 31) | (rem_lo >> 1)
            let rem_half: u32 = (rem_hi << 31u32) | (rem_lo >> 1u32);
            let dq: u32 = (Uq31::from_raw(rem_half) *% Uq31::from_raw(q0)).raw();
            let mut q: u32 = (q0 << 12u32) +% dq;
            // Exact <= 1-step correction: if (1 << 56) - d * q >= d { q += 1; }
            let p_lo: u32 = d *% q;
            let p_hi: u32 = umul_hi(d, q);
            let b1: u32 = if p_lo != 0u32 { 1u32 } else { 0u32 };
            let r_hi: u32 = 0x0100_0000u32 -% p_hi -% b1;
            let r_lo: u32 = 0u32 -% p_lo;
            if r_hi != 0u32 || r_lo >= d {
                q = q +% 1u32;
            }
            q
        }

        pub fn main() {
            let d: u32 = IN_D;
            OUT_HI = umul_hi(0xFFFF_FFFFu32, 0xFFFF_FFFFu32);
            OUT_Q = div_pow56_u32(d);
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front #758");
    let out = compile_arm(&prog, CompileOptions::release()).expect("arm #758");
    let div_asm = out
        .asm_listing
        .split("// fn div_pow56_u32 ")
        .nth(1)
        .expect("div_pow56_u32 label")
        .split("\n.align 2\n")
        .next()
        .unwrap();
    assert!(
        div_asm.contains("umull "),
        "issue #758: fixed<u32, 32> multiply must lower to single `umull`:\n{div_asm}"
    );
    assert_eq!(
        div_asm.matches("udiv ").count(),
        1,
        "issue #758: Newton-Raphson div_pow56_u32 should use exactly 1 udiv:\n{div_asm}"
    );

    let cases: [u32; 7] = [
        1u32 << 28,
        (1u32 << 28) + 1,
        0x1234_5678,
        0x4000_0000,
        0x8000_0001,
        0xDEAD_BEEF,
        0xFFFF_FFFF,
    ];
    for d in cases {
        let mut vm = ThumbVm::new();
        vm.load_flash(&out.resident_bin);
        vm.write32(0x2001_0000, d);
        let stop = vm.run(200_000);
        assert!(
            matches!(stop, StopReason::HaltLoop(_)),
            "d={d:#x}: {stop:?}"
        );
        assert_eq!(
            vm.read32(0x2001_0008),
            0xFFFF_FFFE,
            "umul_hi(u32::MAX, u32::MAX) mismatch"
        );
        let expected = ((1u128 << 56) / u128::from(d)) as u32;
        assert_eq!(
            vm.read32(0x2001_0004),
            expected,
            "div_pow56_u32({d:#x}) mismatch"
        );
    }
}
