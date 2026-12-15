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
