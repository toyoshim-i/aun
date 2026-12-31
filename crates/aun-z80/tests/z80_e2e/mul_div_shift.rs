//! Multiplication, division, shifts, bit counting and bitwise chains.

use super::*;

#[test]
fn z80_e2e_issue606_ranged_u8_widened_to_u16_avoids_mul16() {
    let src = r#"
#[inline(never)]
pub fn s5b_tele_lerp_pair(p0: u8, p1: u8, k: u8 in 0..=7) -> u16 {
    let neg: bool = p1 < p0;
    let diff: u16 = (if neg { p0 -% p1 } else { p1 -% p0 }) as u16;
    let prod0: u16 = diff *% (k as u16);
    let q: u16 = prod0 >> 3u16;
    if neg {
        (p0 as u16) -% q
    } else {
        (p0 as u16) +% q
    }
}

#[inline(never)]
pub fn mul_u16_by_ranged_u8_15(x: u16, k: u8 in 0..=15) -> u16 {
    x *% (k as u16)
}

pub fn main() -> u8 {
    let mut k: u8 in 0..=7 = 0u8;
    loop {
        let a = s5b_tele_lerp_pair(20u8, 180u8, k);
        let exp_a: u16 = 20u16 +% ((160u16 *% (k as u16)) >> 3u16);
        if a != exp_a {
            return 1u8;
        }
        let b = s5b_tele_lerp_pair(220u8, 60u8, k);
        let exp_b: u16 = 220u16 -% ((160u16 *% (k as u16)) >> 3u16);
        if b != exp_b {
            return 2u8;
        }
        if k == 7u8 {
            break;
        }
        k = (k +% 1u8) as| u8 in 0..=7;
    }
    if mul_u16_by_ranged_u8_15(1234u16, 13u8) != 16042u16 {
        return 3u8;
    }
    if mul_u16_by_ranged_u8_15(1234u16, 0u8) != 0u16 {
        return 4u8;
    }
    0u8
}
"#;
    let mut prog = aun_front::compile_str(0, src).expect("front #606");
    for goal in [aun_ir::OptGoal::Size, aun_ir::OptGoal::Speed] {
        prog.opt_goal = goal;
        let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
            .expect("z80 #606");
        let fn_body = |name: &str| {
            out.asm_listing
                .lines()
                .skip_while(|l| l.trim() != format!("{name}:"))
                .skip(1)
                .take_while(|l| {
                    !l.trim().ends_with(':') || l.trim().starts_with(&format!("{name}_"))
                })
                .collect::<Vec<_>>()
                .join("\n")
        };
        let b1 = fn_body("s5b_tele_lerp_pair");
        let b2 = fn_body("mul_u16_by_ranged_u8_15");
        assert!(
            !b1.contains("__aun_mul16"),
            "issue #606 ({goal:?}): s5b_tele_lerp_pair must avoid __aun_mul16:\n{b1}"
        );
        assert!(
            !b2.contains("__aun_mul16"),
            "issue #606 ({goal:?}): mul_u16_by_ranged_u8_15 must avoid __aun_mul16:\n{b2}"
        );
        let mut cpu = Z80::new();
        let mut hal = MockHal::default();
        cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
            .copy_from_slice(&out.resident_bin);
        cpu.call(&mut hal, out.symbols["main"], 0, 200_000);
        assert_eq!(
            cpu.a, 0,
            "issue #606 ({goal:?}) runtime failed at check {}",
            cpu.a
        );
    }
}

/// Cross-checks the superoptimizer's instruction semantics (`aun_z80::superopt::exec`), which its
/// exhaustive equivalence proofs rely on, against this file's reference Z80 emulator for every
/// modeled instruction form on random register/flag states (documented flag bits only).
#[test]
fn z80_e2e_superopt_semantics_match_reference_emulator() {
    use aun_z80::lir::{LirItem, parse_zilog_to_lir};
    use aun_z80::superopt::{F_DOCUMENTED, State, exec, is_supported};

    let regs = ["a", "b", "c", "d", "e", "h", "l"];
    let imms = ["0x00", "0x01", "0x0F", "0x7F", "0x80", "0xFF", "0x3C"];
    let mut texts: Vec<String> = Vec::new();
    for d in regs {
        for s in regs {
            texts.push(format!("ld {d}, {s}"));
        }
        for n in imms {
            texts.push(format!("ld {d}, {n}"));
        }
        for op in ["inc", "dec", "sla", "sra", "srl", "rl", "rr"] {
            texts.push(format!("{op} {d}"));
        }
        for b in [0, 3, 7] {
            texts.push(format!("set {b}, {d}"));
            texts.push(format!("res {b}, {d}"));
        }
    }
    for op in [
        "add a,", "adc a,", "sub", "sbc a,", "and", "xor", "or", "cp",
    ] {
        for s in regs.iter().chain(imms.iter()) {
            texts.push(format!("{op} {s}"));
        }
    }
    for t in [
        "neg",
        "cpl",
        "rla",
        "rra",
        "rlca",
        "rrca",
        "scf",
        "ccf",
        "nop",
        "ex de, hl",
    ] {
        texts.push(t.to_string());
    }
    for rr in ["bc", "de", "hl"] {
        texts.push(format!("add hl, {rr}"));
        texts.push(format!("adc hl, {rr}"));
        texts.push(format!("sbc hl, {rr}"));
        texts.push(format!("inc {rr}"));
        texts.push(format!("dec {rr}"));
        texts.push(format!("ld {rr}, 0x8001"));
    }

    let mut seed: u64 = 0x2545_F491_4F6C_DD1D;
    let mut next = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let mut checked = 0usize;
    for text in &texts {
        let inst = parse_zilog_to_lir(&format!("    {text}\n"))
            .into_iter()
            .find_map(|it| match it {
                LirItem::Inst(i) => Some(i),
                _ => None,
            })
            .unwrap_or_else(|| panic!("`{text}` did not parse"));
        assert!(is_supported(&inst), "`{text}` should be modeled");
        let effects = inst.effects();
        let code =
            aun_z80::asm::assemble_z80(&format!("    {}\n    halt\n", inst.format_zilog()), 0)
                .unwrap_or_else(|e| panic!("assemble `{text}`: {e}"));
        for _ in 0..400 {
            let r = next().to_le_bytes();
            let init = State { r };
            let mut model = init;
            assert!(exec(&inst, &mut model), "`{text}`");

            let mut cpu = Z80::new();
            let mut hal = MockHal::default();
            cpu.ram[..code.bytes.len()].copy_from_slice(&code.bytes);
            [cpu.a, cpu.f, cpu.b, cpu.c, cpu.d, cpu.e, cpu.h, cpu.l] = r;
            cpu.pc = 0;
            while !cpu.halted {
                cpu.step(&mut hal);
            }
            let got = [cpu.a, cpu.f, cpu.b, cpu.c, cpu.d, cpu.e, cpu.h, cpu.l];
            // Verify the shared effect description against actual machine-code
            // execution, independently of the instruction match in effects().
            for i in 0..8 {
                let written = if i == 1 {
                    effects.flags_written.bits()
                } else if effects.writes.bits() & (1 << i) != 0 {
                    0xff
                } else {
                    0
                };
                let relevant = if i == 1 { F_DOCUMENTED } else { 0xff };
                assert_eq!(
                    (r[i] ^ got[i]) & relevant & !written,
                    0,
                    "undeclared write by `{text}` to register {i}"
                );
                // A non-input bit must not influence any declared output.
                // exec's semantics are cross-checked against the emulator below.
                for bit in 0..8 {
                    let read = if i == 1 {
                        effects.flags_read.bits() & (1 << bit) != 0
                    } else {
                        effects.reads.bits() & (1 << i) != 0
                    };
                    if read || (i == 1 && F_DOCUMENTED & (1 << bit) == 0) {
                        continue;
                    }
                    let mut alternate = init;
                    alternate.r[i] ^= 1 << bit;
                    assert!(exec(&inst, &mut alternate));
                    for j in 0..8 {
                        let output = if j == 1 {
                            effects.flags_written.bits()
                        } else if effects.writes.bits() & (1 << j) != 0 {
                            0xff
                        } else {
                            0
                        };
                        assert_eq!(
                            (alternate.r[j] ^ model.r[j]) & output,
                            0,
                            "undeclared input to `{text}`: register {i}, bit {bit}, output {j}"
                        );
                    }
                }
            }
            for i in 0..8 {
                let mask = if i == 1 { F_DOCUMENTED } else { 0xFF };
                assert_eq!(
                    model.r[i] & mask,
                    got[i] & mask,
                    "`{text}` reg #{i} from {init:?}: model {:?} vs emulator {got:?}",
                    model.r
                );
            }
            checked += 1;
        }
    }
    assert!(checked > 100_000, "checked {checked} cases");
}

#[test]
fn z80_e2e_issue151_u16_div_rem_fuses_to_single_udivmod16() {
    // #151: `x / k` and `x % k` on the same u16 operands (even across an intervening call)
    // must fuse into a single `__aun_udivmod16` call instead of calling `__aun_udiv16` + `__aun_urem16`.
    let src = r#"
        static mut T: u16 = 0u16;
        static mut LINE: [u8; 4] = [0u8; 4];

        #[inline(never)]
        fn put(pos: u8, v: u8) {
            LINE[pos] = v;
        }

        pub fn show(secs: u16) -> u16 {
            T = secs;
            let s: u16 = T;
            put(0u8, (s / 60u16) as u8);
            put(1u8, (s % 60u16) as u8);
            ((LINE[0u8] as u16) << 8u16) | (LINE[1u8] as u16)
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front");
    for (mode, opts) in [
        ("debug", CompileOptions::debug()),
        ("release", CompileOptions::release()),
    ] {
        let out = aun_z80::compile_z80_with_options(&prog, &[], opts)
            .unwrap_or_else(|e| panic!("[{mode}]: {e}"));
        if mode == "release" {
            let body = out
                .asm_listing
                .split("show:\n")
                .nth(1)
                .expect("show")
                .split("\n\n")
                .next()
                .unwrap();
            assert!(
                body.contains("call __aun_udivmod16")
                    && !body.contains("call __aun_udiv16")
                    && !body.contains("call __aun_urem16"),
                "expected single __aun_udivmod16 call in show:\n{body}"
            );
        }
        let mut cpu = Z80::new();
        let mut hal = MockHal::default();
        cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
            .copy_from_slice(&out.resident_bin);
        if let Some(&init) = out.symbols.get("__aun_startup_init") {
            cpu.call(&mut hal, init, 0, 50_000);
        }
        for secs in [0u16, 59, 60, 125, 3599, 5999] {
            cpu.call(&mut hal, out.symbols["show"], secs, 100_000);
            let want = (((secs / 60) as u8 as u16) << 8) | ((secs % 60) as u8 as u16);
            assert_eq!(cpu.hl(), want, "[{mode}] show({secs})");
        }
    }
}

#[test]
fn z80_e2e_issue158_size_goal_keeps_16bit_shift_and_cmp_helpers_out_of_line() {
    let src = r#"
        struct Spring { dx: i16, dy: i16, vx: i16, vy: i16 }
        static mut S: Spring = Spring { dx: 0i16, dy: 0i16, vx: 0i16, vy: 0i16 };

        fn step_v(d: i16, v: i16) -> i16 {
            let nv: i16 = v -% (d >> 2i16);
            nv -% (nv >> 3i16)
        }

        fn clamp_d(d: i16) -> i16 {
            if d > 1024i16 { 1024i16 } else if d < -1024i16 { -1024i16 } else { d }
        }

        fn step(sp: &mut Spring) {
            let nvx: i16 = step_v(sp.dx, sp.vx);
            let ndx: i16 = clamp_d(sp.dx +% nvx);
            let nvy: i16 = step_v(sp.dy, sp.vy);
            let ndy: i16 = clamp_d(sp.dy +% nvy);
            sp.dx = ndx; sp.dy = ndy; sp.vx = nvx; sp.vy = nvy;
        }

        pub fn main() {
            step(&mut S);
        }
    "#;
    let mut prog = aun_front::compile_str(0, src).expect("front");
    prog.opt_goal = aun_ir::OptGoal::Size;
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("compile_z80");
    assert!(
        out.symbols.contains_key("step_v") && out.symbols.contains_key("clamp_d"),
        "step_v and clamp_d should remain out-of-line under OptGoal::Size:\n{}",
        out.asm_listing
    );
    assert!(
        out.resident_bin.len() <= 160,
        "expected compact size <= 160 B, got {} B:\n{}",
        out.resident_bin.len(),
        out.asm_listing
    );
}

#[test]
fn z80_e2e_issue198_abs_i16_leaf_preserves_bc_and_uses_hl_directly() {
    let src = r#"
        static mut OUT: [i16; 4] = [0i16, 0i16, 0i16, 0i16];

        #[inline(never)]
        fn abs_i16(v: i16) -> i16 {
            if v < 0i16 { 0i16 -% v } else { v }
        }

        #[inline(never)]
        pub fn dists(ax: i16, ay: i16, n: u8) {
            for i in 0u8..n {
                OUT[i] = abs_i16(ax -% (i as i16)) +% abs_i16(ay);
            }
        }

        pub fn main() -> u8 {
            dists(1i16, -10i16, 4u8);
            // i=0: |1|+|-10|=11, i=1: |0|+10=10, i=2: |-1|+10=11, i=3: |-2|+10=12
            if OUT[0] != 11i16 { return 1u8; }
            if OUT[1] != 10i16 { return 2u8; }
            if OUT[2] != 11i16 { return 3u8; }
            if OUT[3] != 12i16 { return 4u8; }
            0u8
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front #198");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("z80 release compile #198");

    let extract_fn = |name: &str| -> String {
        let mut body = Vec::new();
        let mut in_fn = false;
        let label = format!("{name}:");
        let prefix = format!("{name}_");
        for line in out.asm_listing.lines() {
            if line == label {
                in_fn = true;
                continue;
            }
            if in_fn {
                if !line.is_empty()
                    && !line.starts_with(' ')
                    && !line.starts_with(&prefix)
                    && line.ends_with(':')
                {
                    break;
                }
                body.push(line);
            }
        }
        body.join("\n")
    };

    let abs_asm = extract_fn("abs_i16");
    assert!(
        abs_asm.contains("bit 7, h")
            && abs_asm.contains("ret z")
            && !abs_asm.contains("ld b, h")
            && !abs_asm.contains("ld c, l"),
        "issue #198: abs_i16 must operate directly on HL without copying through BC:\n{abs_asm}"
    );
    let dists_asm = extract_fn("dists");
    assert!(
        !dists_asm.contains("push bc"),
        "issue #198: caller dists must not push/pop BC around abs_i16:\n{dists_asm}"
    );

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.pc = out.code_origin;
    cpu.sp = 0xBFFF;
    cpu.write8(0xFFFF, 0x76);
    cpu.push16(0xFFFF);
    cpu.halted = false;
    while !cpu.halted {
        assert!(cpu.steps < 50_000, "Z80 timeout on #198");
        cpu.step(&mut hal);
    }
    assert_eq!(cpu.a, 0, "issue #198 runtime failed at step {}", cpu.a);
}

#[test]
fn z80_e2e_issue206_signed_pow2_div_and_rem() {
    let src = r#"
        #[inline(never)] fn q2(n: i16) -> i16 { n / 2i16 }
        #[inline(never)] fn r2(n: i16) -> i16 { n % 2i16 }
        #[inline(never)] fn q8(n: i16) -> i16 { n / 8i16 }
        #[inline(never)] fn r8(n: i16) -> i16 { n % 8i16 }
        #[inline(never)] fn q256(n: i16) -> i16 { n / 256i16 }
        #[inline(never)] fn r256(n: i16) -> i16 { n % 256i16 }
        #[inline(never)] fn q512(n: i16) -> i16 { n / 512i16 }
        #[inline(never)] fn r512(n: i16) -> i16 { n % 512i16 }
        #[inline(never)] fn q16384(n: i16) -> i16 { n / 16384i16 }
        #[inline(never)] fn r16384(n: i16) -> i16 { n % 16384i16 }

        pub fn main() -> u8 {
            let min_i16: i16 = -32767i16 -% 1i16;
            if q2(min_i16) != -16384i16 || r2(min_i16) != 0i16 { return 1u8; }
            if q2(-3i16) != -1i16 || r2(-3i16) != -1i16 { return 2u8; }
            if q2(-1i16) != 0i16 || r2(-1i16) != -1i16 { return 3u8; }
            if q2(3i16) != 1i16 || r2(3i16) != 1i16 { return 4u8; }

            if q8(min_i16) != -4096i16 || r8(min_i16) != 0i16 { return 5u8; }
            if q8(-9i16) != -1i16 || r8(-9i16) != -1i16 { return 6u8; }
            if q8(-8i16) != -1i16 || r8(-8i16) != 0i16 { return 7u8; }
            if q8(-7i16) != 0i16 || r8(-7i16) != -7i16 { return 8u8; }
            if q8(-1i16) != 0i16 || r8(-1i16) != -1i16 { return 9u8; }
            if q8(0i16) != 0i16 || r8(0i16) != 0i16 { return 10u8; }
            if q8(9i16) != 1i16 || r8(9i16) != 1i16 { return 11u8; }
            if q8(32767i16) != 4095i16 || r8(32767i16) != 7i16 { return 12u8; }

            if q256(min_i16) != -128i16 || r256(min_i16) != 0i16 { return 13u8; }
            if q256(-257i16) != -1i16 || r256(-257i16) != -1i16 { return 14u8; }
            if q256(-256i16) != -1i16 || r256(-256i16) != 0i16 { return 15u8; }
            if q256(-1i16) != 0i16 || r256(-1i16) != -1i16 { return 16u8; }
            if q256(257i16) != 1i16 || r256(257i16) != 1i16 { return 17u8; }

            if q512(min_i16) != -64i16 || r512(min_i16) != 0i16 { return 18u8; }
            if q512(-513i16) != -1i16 || r512(-513i16) != -1i16 { return 19u8; }
            if q512(-512i16) != -1i16 || r512(-512i16) != 0i16 { return 20u8; }
            if q512(-1i16) != 0i16 || r512(-1i16) != -1i16 { return 21u8; }
            if q512(513i16) != 1i16 || r512(513i16) != 1i16 { return 22u8; }

            if q16384(min_i16) != -2i16 || r16384(min_i16) != 0i16 { return 23u8; }
            if q16384(-16385i16) != -1i16 || r16384(-16385i16) != -1i16 { return 24u8; }
            if q16384(-16384i16) != -1i16 || r16384(-16384i16) != 0i16 { return 25u8; }
            if q16384(-1i16) != 0i16 || r16384(-1i16) != -1i16 { return 26u8; }
            if q16384(32767i16) != 1i16 || r16384(32767i16) != 16383i16 { return 27u8; }
            0u8
        }
    "#;
    let mut prog = aun_front::compile_str(0, src).unwrap();
    prog.opt_goal = aun_ir::OptGoal::Speed;
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release()).unwrap();
    assert!(
        !out.asm_listing.contains("__aun_sdiv16") && !out.asm_listing.contains("__aun_srem16"),
        "issue #206: speed mode must not call generic divider for signed pow2:\n{}",
        out.asm_listing
    );

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.pc = out.code_origin;
    cpu.sp = 0xBFFF;
    cpu.write8(0xFFFF, 0x76);
    cpu.push16(0xFFFF);
    cpu.halted = false;
    while !cpu.halted {
        assert!(cpu.steps < 50_000, "Z80 timeout on #206");
        cpu.step(&mut hal);
    }
    assert_eq!(cpu.a, 0, "issue #206 runtime failed at step {}", cpu.a);

    // Size mode: small pow2-only program avoids pulling in __aun_sdiv16 runtime.
    let small_src = r#"
        #[inline(never)] pub fn quotient(n: i16) -> i16 { n / 8i16 }
        #[inline(never)] pub fn remainder(n: i16) -> i16 { n % 8i16 }
    "#;
    let mut small_prog = aun_front::compile_str(0, small_src).unwrap();
    small_prog.opt_goal = aun_ir::OptGoal::Size;
    let (small_sdas, _, _) =
        aun_z80::compile_z80_sdasz80("divpow", &small_prog, CompileOptions::release()).unwrap();
    assert!(
        !small_sdas.contains("__aun_sdiv16") && !small_sdas.contains("__aun_srem16"),
        "issue #206: size mode without general sdiv16 should omit divider runtime:\n{small_sdas}"
    );

    // Size mode: when a general signed divider is already required, reuse the 6 B call.
    let mixed_src = r#"
        #[inline(never)] pub fn general(n: i16, d: i16) -> i16 { n / d }
        #[inline(never)] pub fn quotient(n: i16) -> i16 { n / 8i16 }
    "#;
    let mut mixed_prog = aun_front::compile_str(0, mixed_src).unwrap();
    mixed_prog.opt_goal = aun_ir::OptGoal::Size;
    let (mixed_sdas, _, _) =
        aun_z80::compile_z80_sdasz80("divmix", &mixed_prog, CompileOptions::release()).unwrap();
    assert!(
        mixed_sdas.contains("jp __aun_sdiv16") || mixed_sdas.contains("call __aun_sdiv16"),
        "issue #206: size mode with general sdiv16 should share runtime:\n{mixed_sdas}"
    );
}

#[test]
fn z80_e2e_issue202_narrow_byte_product_multiplies() {
    let src = r#"
        #[inline(never)] fn mul8wide(a: u8, b: u8) -> u16 { (a as u16) *% (b as u16) }
        #[inline(never)] fn mul16x8_r(a: u16, b: u8) -> u16 { a *% (b as u16) }
        #[inline(never)] fn mul16x8_l(a: u8, b: u16) -> u16 { (a as u16) *% b }
        #[inline(never)] fn lowmul(a: u16, b: u16) -> u8 { (a *% b) as u8 }
        #[inline(never)] fn sat_lowmul(a: u16, b: u16) -> u8 { (a *| b) as u8 }

        pub fn main() -> u8 {
            if mul8wide(0u8, 255u8) != 0u16 { return 1u8; }
            if mul8wide(255u8, 255u8) != 65025u16 { return 2u8; }
            if mul8wide(17u8, 19u8) != 323u16 { return 3u8; }

            if mul16x8_r(0x1234u16, 0x56u8) != (0x1234u16 *% 0x0056u16) { return 4u8; }
            if mul16x8_l(0x56u8, 0x1234u16) != (0x0056u16 *% 0x1234u16) { return 5u8; }
            if mul16x8_r(0xFFFFu16, 0xFFu8) != 0xFF01u16 { return 6u8; }
            if mul16x8_l(0xFFu8, 0xFFFFu16) != 0xFF01u16 { return 7u8; }

            if lowmul(0xA503u16, 0x5A07u16) != 21u8 { return 8u8; }
            if lowmul(0xA5FFu16, 0x5AFFu16) != 1u8 { return 9u8; }
            if lowmul(0x1234u16, 0x5678u16) != ((0x34u8) *% (0x78u8)) { return 10u8; }

            // Saturating multiply must NOT be narrowed to u8: 300 *| 300 = 65535, low byte 0xFF
            // (whereas (300 as u8) *% (300 as u8) = 44 * 44 = 1936 -> 0x90).
            if sat_lowmul(300u16, 300u16) != 0xFFu8 { return 11u8; }
            0u8
        }
    "#;
    // #429 shares __aun_mul16 even in speed mode for cold functions.
    // Exercise both the original cold calls and the hot inline path.
    let hot_src = src.replace("#[inline(never)]", "#[hot] #[inline(never)]");
    for (source, hot) in [(src, false), (hot_src.as_str(), true)] {
        let mut prog = aun_front::compile_str(0, source).unwrap();
        prog.opt_goal = aun_ir::OptGoal::Speed;
        let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release()).unwrap();
        if hot {
            assert!(
                out.asm_listing.contains("mul16x8_lp"),
                "issue #202: mul8wide/mul16x8 must use 8-iteration mul16x8 loop:\n{}",
                out.asm_listing
            );
            assert!(
                !out.asm_listing.contains("mul8wide_mul16_lp")
                    && !out.asm_listing.contains("mul16x8_r_mul16_lp")
                    && !out.asm_listing.contains("mul16x8_l_mul16_lp")
                    && !out.asm_listing.contains("lowmul_mul16_lp"),
                "issue #202: byte-product multiplies must not emit 16-iteration mul16_lp:\n{}",
                out.asm_listing
            );
        } else {
            assert!(
                out.asm_listing.contains("__aun_mul16x8:"),
                "issue #429 / #933: cold narrow multiplies should share __aun_mul16x8:\n{}",
                out.asm_listing
            );
        }
        let mut cpu = Z80::new();
        let mut hal = MockHal::default();
        cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
            .copy_from_slice(&out.resident_bin);
        cpu.pc = out.code_origin;
        cpu.sp = 0xBFFF;
        cpu.write8(0xFFFF, 0x76);
        cpu.push16(0xFFFF);
        cpu.halted = false;
        while !cpu.halted {
            assert!(cpu.steps < 50_000, "Z80 timeout on #202");
            cpu.step(&mut hal);
        }
        assert_eq!(
            cpu.a, 0,
            "issue #202 runtime failed (hot={hot}) at step {}",
            cpu.a
        );
    }
}

#[test]
fn issue677_fold_bitwise_chains_and_known_zero_masks() {
    let p = aun_front::compile_str(
        0,
        r#"
        static mut PENDING: u8 = 0u8;
        const PATCH_A: u8 = 0x01u8;
        const PATCH_B: u8 = 0x04u8;

        #[inline(never)]
        pub fn mark() {
            PENDING = PENDING | PATCH_A | PATCH_B;
        }

        static mut BROKEN_L: bool = false;
        static mut BROKEN_R: bool = false;
        static mut HP: [u8; 6] = [0u8; 6];
        static mut OUT_R: u8 = 0u8;

        #[inline(never)]
        pub fn hook(k: u8) {
            unsafe { asm!("nop"); }
        }

        #[inline(never)]
        pub fn check() -> u8 {
            let mut newly_l: bool = false;
            let mut newly_r: bool = false;
            if !BROKEN_L && HP[0u8] == 0u8 && HP[1u8] == 0u8 && HP[2u8] == 0u8 {
                BROKEN_L = true;
                hook(1u8);
                newly_l = true;
            }
            if !BROKEN_R && HP[3u8] == 0u8 && HP[4u8] == 0u8 && HP[5u8] == 0u8 {
                BROKEN_R = true;
                hook(2u8);
                newly_r = true;
            }
            (newly_l as u8) | ((newly_r as u8) << 1u8)
        }

        pub fn main() {
            mark();
            OUT_R = check();
        }
    "#,
    )
    .unwrap();
    let out = aun_z80::compile_z80_with_options(&p, &[], CompileOptions::release()).unwrap();
    let asm = &out.asm_listing;

    // Repro 1: `PENDING | 0x01 | 0x04` must fold into a single `or 0x05`.
    let m_start = asm.find("mark:").expect("mark");
    let m_end = asm[m_start..]
        .find("\n    ret\n")
        .map_or(asm.len(), |o| m_start + o + 9);
    let mark_body = &asm[m_start..m_end];
    assert!(
        mark_body.contains("or 0x05")
            && !mark_body.contains("or 0x01")
            && !mark_body.contains("or 0x04"),
        "issue #677 repro 1: expected folded `or 0x05`:\n{mark_body}"
    );

    // Repro 2 & 3: `check()` must not emit `and 0xFE`, `and 0xFD`, `and 0x01`, `and 0x02`, or `or e`.
    let c_start = asm.find("check:").expect("check");
    let c_end = asm[c_start..]
        .find("\n    ret\n")
        .map_or(asm.len(), |o| c_start + o + 9);
    let check_body = &asm[c_start..c_end];
    for forbidden in ["and 0xFE", "and 0xFD", "and 0x01", "and 0x02", "or e"] {
        assert!(
            !check_body.contains(forbidden),
            "issue #677 repro 2/3: unexpected `{forbidden}` in check():\n{check_body}"
        );
    }

    // Verify execution in Z80 emulator: PENDING becomes 0x05, check() returns 0x03 (both L & R broken).
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["main"], 0, 500_000);
    let pending_addr = out.symbols["PENDING"] as usize;
    let out_r_addr = out.symbols["OUT_R"] as usize;
    assert_eq!(cpu.ram[pending_addr], 0x05, "PENDING:\n{mark_body}");
    assert_eq!(cpu.ram[out_r_addr], 0x03, "OUT_R:\n{check_body}");
}

#[test]
fn z80_e2e_issue423_mul16_outlines_shared_helper_under_size() {
    let src = r#"
        #[inline(never)]
        fn mul_a(x: u16, y: u16) -> u16 { x *% y }
        #[inline(never)]
        fn mul_b(x: u16, y: u8) -> u16 { x *% (y as u16) }
        #[inline(never)]
        fn mul_c(x: u16, y: u16) -> u16 { (x +% 1u16) *% y }

        pub fn main() -> u16 {
            mul_a(300u16, 45u16) +% mul_b(1234u16, 17u8) +% mul_c(200u16, 19u16)
        }
    "#;
    let mut prog = aun_front::compile_str(0, src).expect("front #423");
    prog.opt_goal = aun_ir::OptGoal::Size;
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("compile_z80 #423");

    assert!(
        out.asm_listing.contains("__aun_mul16:")
            && (out.asm_listing.contains("call __aun_mul16")
                || out.asm_listing.contains("jp __aun_mul16")),
        "expected #423 --opt=size to outline mul16/mul16x8 to shared __aun_mul16:\n{}",
        out.asm_listing
    );
    assert!(
        !out.asm_listing.contains("_mul16_lp_") && !out.asm_listing.contains("_mul16x8_lp_"),
        "expected #423 zero inline mul16/mul16x8 loops under --opt=size:\n{}",
        out.asm_listing
    );

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.sp = 0xBFFF;
    cpu.write8(0xFFFF, 0x76);
    cpu.push16(0xFFFF);
    cpu.pc = out.code_origin;
    cpu.halted = false;
    while !cpu.halted {
        assert!(cpu.steps < 50_000, "Z80 timeout on #423");
        cpu.step(&mut hal);
    }
    let expected = 300u16
        .wrapping_mul(45)
        .wrapping_add(1234u16.wrapping_mul(17))
        .wrapping_add(201u16.wrapping_mul(19));
    assert_eq!(cpu.hl(), expected, "mul16 helper result mismatch (#423)");
}

#[test]
fn z80_e2e_issue67_5_adc0_and_redundant_xor_a() {
    let src = r#"
        static mut R0: u8 = 1u8;
        static mut R1: u8 = 2u8;
        static mut R2: u8 = 3u8;
        static mut R3: u8 = 4u8;
        static mut R4: u8 = 5u8;
        static mut ACC: u32 = 0x0001FFFEu32;

        pub fn stop_all() {
            R0 = 0u8;
            R1 = 0u8;
            R2 = 0u8;
            R3 = 0u8;
            R4 = 0u8;
        }

        pub fn bump_acc() -> u32 {
            ACC = ACC +% 5u32;
            ACC
        }

        pub fn main() -> u16 {
            stop_all();
            let v: u32 = bump_acc();
            let sum_r: u16 = (R0 as u16) +% (R1 as u16) +% (R2 as u16) +% (R3 as u16) +% (R4 as u16);
            // v = 0x00020003 => (v >> 16) + (v & 0xFFFF) + sum_r = 2 + 3 + 0 = 5
            ((v >> 16) as u16) +% (v as u16) +% sum_r
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("compile_z80");

    // 1. stop_all must emit at most ONE `xor a` across all 5 zero stores!
    let s_start = out.asm_listing.find("stop_all:").expect("missing stop_all");
    let s_rest = &out.asm_listing[s_start..];
    let s_end = s_rest.find("\nbump_acc:").unwrap_or(s_rest.len());
    let stop_body = &s_rest[..s_end];
    let xor_count = stop_body.lines().filter(|l| l.trim() == "xor a").count();
    assert_eq!(
        xor_count, 1,
        "expected exactly 1 `xor a` in stop_all, got {xor_count}:\n{stop_body}"
    );

    // 2. bump_acc must use `jr nc, ...; inc hl` instead of `ld de, 0x0000; adc hl, de`!
    let b_start = out.asm_listing.find("bump_acc:").expect("missing bump_acc");
    let b_rest = &out.asm_listing[b_start..];
    let b_end = b_rest.find("\nmain:").unwrap_or(b_rest.len());
    let bump_body = &b_rest[..b_end];
    assert!(
        !bump_body.contains("adc hl, de"),
        "expected 32-bit +5 carry to use `jr nc; inc hl` instead of `adc hl, de`:\n{bump_body}"
    );
    assert!(
        bump_body.contains("inc hl"),
        "expected `inc hl` for 32-bit carry propagation in bump_acc:\n{bump_body}"
    );

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.sp = 0xF000;
    cpu.write8(0xFFFF, 0x76);
    cpu.push16(0xFFFF);
    cpu.pc = out.code_origin;
    cpu.halted = false;
    while !cpu.halted {
        assert!(cpu.steps < 50_000, "Z80 timeout on #67-5");
        cpu.step(&mut hal);
    }
    assert_eq!(cpu.hl(), 5);
}

#[test]
fn z80_e2e_issue590_u8_shr2_shr3_use_rrca_and() {
    let src = r#"
#[inline(never)] pub fn shr2(x: u8) -> u8 { x >> 2u8 }
#[inline(never)] pub fn shr3(x: u8) -> u8 { x >> 3u8 }
#[inline(never)] pub fn shr3_s(x: i8) -> i8 { x >> 3i8 }
pub fn main() -> u8 {
    for i in 0u16..256u16 {
        let x: u8 = i as u8;
        if shr2(x) != (i >> 2u16) as u8 { return 1u8; }
        if shr3(x) != (i >> 3u16) as u8 { return 2u8; }
    }
    if shr3_s(-16i8) != -2i8 || shr3_s(24i8) != 3i8 { return 3u8; }
    0u8
}
"#;
    let mut prog = aun_front::compile_str(0, src).expect("front #590");
    prog.opt_goal = aun_ir::OptGoal::Size;
    let cfg = aun_ir::opt::OptConfig::z80();
    aun_ir::opt::optimize_program_with_config(&mut prog, &cfg);
    aun_ir::opt::strip_disabled_asserts(&mut prog, &cfg, |_| false);
    let out =
        aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release()).expect("z80 #590");
    assert!(
        out.asm_listing.contains("rrca") && out.asm_listing.contains("and 0x1F"),
        "issue #590: u8 >> 3 should use rrca x3 + and 0x1F:\n{}",
        out.asm_listing
    );
    assert!(
        out.asm_listing.contains("and 0x3F"),
        "issue #590: u8 >> 2 should use rrca x2 + and 0x3F:\n{}",
        out.asm_listing
    );
    assert!(
        !out.asm_listing.contains("srl a"),
        "issue #590: unsigned u8 >> 2/3 must not emit srl a:\n{}",
        out.asm_listing
    );
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["main"], 0, 200_000);
    assert_eq!(cpu.a, 0, "issue #590 Z80 runtime failed at check {}", cpu.a);
}

#[test]
fn z80_e2e_issue556_byte_pack_u16_direct_hl() {
    let src = r#"
        static mut ACC: u16 = 0;

        #[inline(never)]
        fn record(p0: u16, p1: u16) {
            ACC = ACC +% p0 ^ p1;
        }

        #[inline(never)]
        pub fn pack_pair(cx: u8, cy: u8, r: u8) -> u16 {
            let x0: u8 = cx -% r;
            let y0: u8 = cy -% r;
            ((x0 as u16) << 8u16) | (y0 as u16)
        }

        #[inline(never)]
        pub fn draw_ret_x(x0: u8, y0: u8, x1: u8, y1: u8) {
            record(((x0 as u16) << 8u16) | (y0 as u16), ((x1 as u16) << 8u16) | (y1 as u16));
            record(((x0 as u16) << 8u16) | (y1 as u16), ((x1 as u16) << 8u16) | (y0 as u16));
        }

        pub fn main() -> u8 {
            let p: u16 = pack_pair(0x55, 0x33, 0x11);
            if p != 0x4422 { return 1; }
            ACC = 0;
            draw_ret_x(0x12, 0x34, 0x56, 0x78);
            let e1: u16 = 0x1234u16 ^ 0x5678u16;
            let e2: u16 = (e1 +% 0x1278u16) ^ 0x5634u16;
            if ACC != e2 { return 2; }
            0
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front #556");
    let out =
        aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release()).expect("z80 #556");

    let slice_fn = |name: &str| -> String {
        let header = format!("{name}:");
        out.asm_listing
            .lines()
            .skip_while(|l| l.trim() != header)
            .skip(1)
            .take_while(|l| {
                let t = l.trim();
                !t.ends_with(':') || t.starts_with(&format!("{name}_"))
            })
            .collect::<Vec<_>>()
            .join("\n")
    };

    let pack_asm = slice_fn("pack_pair");
    assert!(
        !pack_asm.contains("or l") && !pack_asm.contains("or h"),
        "expected direct H/L composition without OR in pack_pair:\n{pack_asm}"
    );
    let ret_asm = slice_fn("draw_ret_x");
    assert!(
        !ret_asm.contains("or l") && !ret_asm.contains("or h"),
        "expected direct H/L composition without OR in draw_ret_x:\n{ret_asm}"
    );
    assert!(
        !ret_asm.contains("ld l, 0x00") && !ret_asm.contains("ld h, 0x00"),
        "expected no zero-padded 16-bit half materialization in draw_ret_x:\n{ret_asm}"
    );

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["main"], 0, 100_000);
    assert_eq!(cpu.a, 0, "issue #556 Z80 runtime failed at check {}", cpu.a);
}

#[test]
fn z80_e2e_issue558_truncated_shr16_as_u8() {
    let src = r#"
        #[inline(never)]
        pub fn shr6_u8(x: i16) -> u8 {
            ((x >> 6i16) as u8) +% 16u8
        }

        #[inline(never)]
        pub fn shr7_u8(x: i16) -> u8 {
            (x >> 7i16) as u8
        }

        #[inline(never)]
        pub fn shr9_i16_u8(x: i16) -> u8 {
            (x >> 9i16) as u8
        }

        pub fn main() -> u8 {
            // 0x1234 >> 6 = 0x48 = 72; +16 = 88
            if shr6_u8(0x1234i16) != 88u8 { return 1; }
            // -64 >> 6 = -1 (0xFF); +16 = 15
            if shr6_u8(-64i16) != 15u8 { return 2; }
            // -1024 >> 6 = -16 (0xF0); +16 = 0
            if shr6_u8(-1024i16) != 0u8 { return 3; }
            // 0x1280 >> 7 = 0x25 = 37
            if shr7_u8(0x1280i16) != 37u8 { return 4; }
            // -128 >> 7 = -1 (0xFF)
            if shr7_u8(-128i16) != 0xFFu8 { return 5; }
            // -1024 >> 9 = -2 (0xFE)
            if shr9_i16_u8(-1024i16) != 0xFEu8 { return 6; }
            // 0x1400 >> 9 = 10
            if shr9_i16_u8(0x1400i16) != 10u8 { return 7; }
            0
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front #558");
    let out =
        aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release()).expect("z80 #558");

    let slice_fn = |name: &str| -> String {
        let header = format!("{name}:");
        out.asm_listing
            .lines()
            .skip_while(|l| l.trim() != header)
            .skip(1)
            .take_while(|l| {
                let t = l.trim();
                !t.ends_with(':') || t.starts_with(&format!("{name}_"))
            })
            .collect::<Vec<_>>()
            .join("\n")
    };

    let s6 = slice_fn("shr6_u8");
    assert!(
        !s6.contains("sbc a, a") && !s6.contains("rla") && !s6.contains("__aun_ram"),
        "expected no sign-extension or RAM spill in shr6_u8:\n{s6}"
    );
    let s7 = slice_fn("shr7_u8");
    assert!(
        !s7.contains("sbc a, a") && !s7.contains("rla") && !s7.contains("__aun_ram"),
        "expected no sign-extension or RAM spill in shr7_u8:\n{s7}"
    );
    let s9 = slice_fn("shr9_i16_u8");
    assert!(
        s9.contains("sra a") && !s9.contains("sbc a, a") && !s9.contains("__aun_ram"),
        "expected direct high-byte sra a in shr9_i16_u8:\n{s9}"
    );

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["main"], 0, 100_000);
    assert_eq!(cpu.a, 0, "issue #558 Z80 runtime failed at check {}", cpu.a);
}

#[test]
fn z80_e2e_issue562_div_rem_fusion_across_promoted_slots() {
    let src = r#"
        static mut OUT_M: u8 = 0;
        static mut OUT_S: u8 = 0;

        #[inline(never)]
        fn sink(v: u8) {
            OUT_M = OUT_M +% v;
        }

        #[inline(never)]
        pub fn format_time(rem_sec: u16) {
            let mins: u8 = (rem_sec / 60u16) as u8;
            let secs: u8 = (rem_sec -% (mins as u16) *% 60u16) as u8;
            sink(mins);
            sink(secs);
            OUT_S = mins +% secs;
        }

        pub fn main() -> u8 {
            OUT_M = 0;
            OUT_S = 0;
            format_time(185u16); // mins=3, secs=5
            if OUT_M != 8u8 { return 1; }
            if OUT_S != 8u8 { return 2; }
            format_time(659u16); // mins=10, secs=59
            if OUT_S != 69u8 { return 3; }
            0
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front #562");
    let out =
        aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release()).expect("z80 #562");

    let fn_asm: String = out
        .asm_listing
        .lines()
        .skip_while(|l| l.trim() != "format_time:")
        .skip(1)
        .take_while(|l| {
            let t = l.trim();
            !t.ends_with(':') || t.starts_with("format_time_")
        })
        .collect::<Vec<_>>()
        .join("\n");
    assert_eq!(
        fn_asm.matches("call __aun_udivmod16").count(),
        1,
        "issue #562: expected single fused __aun_udivmod16 call in format_time:\n{fn_asm}"
    );
    assert!(
        !fn_asm.contains("call __aun_udiv16") && !fn_asm.contains("call __aun_urem16"),
        "issue #562: expected no separate __aun_udiv16 / __aun_urem16 calls:\n{fn_asm}"
    );

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["main"], 0, 100_000);
    assert_eq!(cpu.a, 0, "issue #562 Z80 runtime failed at check {}", cpu.a);
}

#[test]
fn z80_e2e_issue761_mixed_sign_right_shift_fusion_on_truncation() {
    let src = r#"
        static mut OUT: [u8; 8] @ 0xC000;
        static mut OUT16: [u16; 2] @ 0xC010;

        #[inline(never)]
        pub fn split(y: i16) -> u8 {
            (((y >> 6i16) as u16) >> 1u16) as u8
        }

        #[inline(never)]
        pub fn fused(y: i16) -> u8 {
            (y >> 7i16) as u8
        }

        // Fill bit IS observable here (6 + 3 + 8 = 17 > 16): must NOT fuse to signed `>> 9`.
        #[inline(never)]
        pub fn observable_fill(y: i16) -> u8 {
            (((y >> 6i16) as u16) >> 3u16) as u8
        }

        // Wider u16 result observes the unsigned zero-fill bit 15: must NOT fuse to `>> 7i16`.
        #[inline(never)]
        pub fn wide_u16(y: i16) -> u16 {
            ((y >> 6i16) as u16) >> 1u16
        }

        pub fn main() {
            OUT[0] = split(-128i16);
            OUT[1] = fused(-128i16);
            OUT[2] = split(0x7F80i16);
            OUT[3] = fused(0x7F80i16);
            OUT[4] = split(-32767i16 -% 1i16);
            OUT[5] = fused(-32767i16 -% 1i16);
            OUT[6] = observable_fill(-1i16);
            OUT[7] = observable_fill(0x7FFFi16);
            OUT16[0] = wide_u16(-1i16);
            OUT16[1] = wide_u16(0x7F80i16);
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front #761");
    let out = aun_z80::compile_z80_with_options(
        &prog,
        &[],
        CompileOptions {
            code_origin: 0x0100,
            ram_base: 0xC100,
            ..CompileOptions::release()
        },
    )
    .expect("z80 #761");

    let split_bytes = fn_span_bytes(&out, "split");
    let fused_bytes = fn_span_bytes(&out, "fused");
    assert_eq!(
        split_bytes, fused_bytes,
        "issue #761: split ({split_bytes}B) must match fused ({fused_bytes}B):\n{}",
        out.asm_listing
    );
    assert!(
        split_bytes <= 4,
        "issue #761: expected split <= 4B (got {split_bytes}B):\n{}",
        out.asm_listing
    );

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["main"], 0, 200_000);

    for (idx, y) in [(0usize, -128i16), (2, 0x7F80i16), (4, i16::MIN)] {
        let exp = (((y >> 6) as u16) >> 1) as u8;
        assert_eq!(cpu.ram[0xC000 + idx], exp, "split({y}) mismatch");
        assert_eq!(cpu.ram[0xC000 + idx + 1], exp, "fused({y}) mismatch");
    }
    assert_eq!(cpu.ram[0xC006], ((((-1i16) >> 6) as u16) >> 3) as u8);
    assert_eq!(cpu.ram[0xC007], (((0x7FFFi16 >> 6) as u16) >> 3) as u8);
    let w0 = u16::from_le_bytes([cpu.ram[0xC010], cpu.ram[0xC011]]);
    let w1 = u16::from_le_bytes([cpu.ram[0xC012], cpu.ram[0xC013]]);
    assert_eq!(w0, (((-1i16) >> 6) as u16) >> 1);
    assert_eq!(w1, ((0x7F80i16 >> 6) as u16) >> 1);
}

#[test]
fn z80_e2e_issue762_widened_u8_floor_average_uses_carry() {
    let src = r#"
        static mut OUT: [u8; 6] @ 0xC000;

        #[inline(never)]
        pub fn mean(a: u8, b: u8) -> u8 {
            (((a as u16) +% (b as u16)) >> 1u16) as u8
        }

        pub fn main() {
            OUT[0] = mean(255u8, 255u8);
            OUT[1] = mean(0u8, 1u8);
            OUT[2] = mean(255u8, 0u8);
            OUT[3] = mean(128u8, 128u8);
            OUT[4] = mean(100u8, 200u8);
            OUT[5] = mean(0u8, 0u8);
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front #762");
    let out = aun_z80::compile_z80_with_options(
        &prog,
        &[],
        CompileOptions {
            code_origin: 0x0100,
            ram_base: 0xC100,
            ..CompileOptions::release()
        },
    )
    .expect("z80 #762");

    let mean_bytes = fn_span_bytes(&out, "mean");
    assert!(
        mean_bytes <= 4,
        "issue #762: expected mean(a, b) <= 4B (`add a, e; rra; ret` = 3B, got {mean_bytes}B):\n{}",
        out.asm_listing
    );

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["main"], 0, 200_000);

    assert_eq!(cpu.ram[0xC000], 255);
    assert_eq!(cpu.ram[0xC001], 0);
    assert_eq!(cpu.ram[0xC002], 127);
    assert_eq!(cpu.ram[0xC003], 128);
    assert_eq!(cpu.ram[0xC004], 150);
    assert_eq!(cpu.ram[0xC005], 0);
}

#[test]
fn issue808_q8_8_shift_add_sinks_hl_spill_to_de_in_high_arm() {
    let src = r#"
static mut MODE: u8 = 0u8;
static mut V: q8_8 = q8_8::from_raw(0i16);
static mut OUT: [i16; 6] = [0i16; 6];

#[inline(never)]
fn scale(v: q8_8) -> q8_8 {
    let fs: u8 = MODE;
    if fs == 0u8 {
        return v;
    }
    let q: q8_8 = v *% 0.25;
    if fs >= 3u8 {
        return v +% (q +% (q *% 0.25));
    }
    let base: q8_8 = if fs == 1u8 { q *% 0.5 } else { q };
    v +% (base -% (base *% 0.125))
}

pub fn main() {
    let vals: [i16; 2] = [0x0400i16, -0x0400i16];
    MODE = 0u8; OUT[0] = scale(q8_8::from_raw(vals[0])).raw();
    MODE = 1u8; OUT[1] = scale(q8_8::from_raw(vals[0])).raw();
    MODE = 2u8; OUT[2] = scale(q8_8::from_raw(vals[0])).raw();
    MODE = 3u8; OUT[3] = scale(q8_8::from_raw(vals[0])).raw();
    MODE = 3u8; OUT[4] = scale(q8_8::from_raw(vals[1])).raw();
    MODE = 1u8; OUT[5] = scale(q8_8::from_raw(vals[1])).raw();
}
"#;
    let mut prog = aun_front::compile_str(0, src).expect("front #808");
    prog.opt_goal = aun_ir::OptGoal::Size;
    let out = aun_z80::compile_z80_with_options(
        &prog,
        &[],
        CompileOptions {
            code_origin: 0x0100,
            ram_base: 0xC000,
            ..CompileOptions::release()
        },
    )
    .expect("z80 #808");
    let scale_asm = out
        .asm_listing
        .split("\nscale:\n")
        .nth(1)
        .unwrap()
        .split("\nmain:\n")
        .next()
        .unwrap();
    assert!(
        !scale_asm.contains("ld (__aun_ram +") && scale_asm.contains("ld d, h"),
        "issue #808: `scale` must sink HL spill into high arm using DE without RAM store:\n{scale_asm}"
    );
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["__aun_start"], 0, 500_000);
    let out_addr = out.symbols["OUT"] as usize;
    let got: Vec<i16> = (0..6)
        .map(|i| i16::from_le_bytes([cpu.ram[out_addr + i * 2], cpu.ram[out_addr + i * 2 + 1]]))
        .collect();
    // 0x0400 = 1024:
    // mode 0: 1024
    // mode 1: q=256, base=128, 1024 + (128 - 16) = 1136
    // mode 2: q=256, base=256, 1024 + (256 - 32) = 1248
    // mode 3: q=256, 1024 + (256 + 64) = 1344
    // -1024 mode 3: q=-256, -1024 + (-256 + -64) = -1344
    // -1024 mode 1: q=-256, base=-128, -1024 + (-128 - -16) = -1136
    assert_eq!(got, vec![1024, 1136, 1248, 1344, -1344, -1136]);
}

#[test]
fn issue874_hoists_hl_stride_and_folds_shift_mask_shift() {
    let src = r#"
        static mut GRID: [u8; 40];
        static mut MASK_ROW: [u8; 8];

        #[inline(never)]
        fn or_strided_hl(n: u8) -> u8 {
            let mut acc: u8 = 0u8;
            let mut p: u16 = &GRID[0] as u16;
            for i in 0u8..n {
                acc = acc | MASK_ROW[i as u16] | unsafe { mem_read_u8(p) };
                p = p +% 5u16;
            }
            acc
        }

        #[inline(never)]
        fn bit3_to_bit4(x: u8) -> u8 {
            ((x >> 3u8) & 1u8) << 4u8
        }

        pub fn main() -> u8 {
            GRID[0] = 0x01u8;
            GRID[5] = 0x02u8;
            GRID[10] = 0x04u8;
            MASK_ROW[0] = 0x10u8;
            MASK_ROW[1] = 0x20u8;
            MASK_ROW[2] = 0x00u8;
            let s: u8 = or_strided_hl(3u8);
            let b0: u8 = bit3_to_bit4(0x00u8);
            let b1: u8 = bit3_to_bit4(0x08u8);
            let b2: u8 = bit3_to_bit4(0xF7u8);
            if s == 0x37u8 && b0 == 0x00u8 && b1 == 0x10u8 && b2 == 0x00u8 {
                1u8
            } else {
                0u8
            }
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front #874");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("compile #874");
    let or_asm = out
        .asm_listing
        .split("\nor_strided_hl:")
        .nth(1)
        .unwrap_or("")
        .split("\n\n")
        .next()
        .unwrap_or("");
    let sh_asm = out
        .asm_listing
        .split("\nbit3_to_bit4:")
        .nth(1)
        .unwrap_or("")
        .split("\n\n")
        .next()
        .unwrap_or("");
    let loop_part = or_asm.split("add hl, de").next().unwrap_or("");
    let last_lbl = loop_part.rfind(":\n").unwrap_or(0);
    let inside = &loop_part[last_lbl..];
    assert!(
        !inside.contains("ld de, 0x0005"),
        "issue #874: or_strided_hl must hoist ld de, 0x0005 out of add hl, de loop:\n{or_asm}"
    );
    assert!(
        !sh_asm.contains("rrca") && sh_asm.contains("add a, a") && sh_asm.contains("and 0x10"),
        "issue #874: bit3_to_bit4 must simplify (((x >> 3) & 1) << 4) to `add a, a; and 0x10`:\n{sh_asm}"
    );
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["__aun_start"], 0, 50_000);
    assert_eq!(cpu.a, 1, "issue #874: Z80 VM execution must return 1");
}

#[test]
fn issue888_u16_shr_13_to_15_uses_rlca_and_mask() {
    let src = r#"
        #[inline(never)]
        pub fn top2(r: u16) -> u8 {
            ((r >> 14u16) as u8) +% 2u8
        }

        #[inline(never)]
        pub fn top3(r: u16) -> u8 {
            (r >> 13u16) as u8
        }

        #[inline(never)]
        pub fn top1(r: u16) -> u8 {
            (r >> 15u16) as u8
        }

        pub fn main() -> u8 {
            let ok1 = top2(0x0000u16) == 2u8
                && top2(0x4000u16) == 3u8
                && top2(0x8000u16) == 4u8
                && top2(0xFFFFu16) == 5u8;
            let ok2 = top3(0xA000u16) == 5u8 && top3(0xE000u16) == 7u8;
            let ok3 = top1(0x7FFFu16) == 0u8 && top1(0x8000u16) == 1u8;
            if ok1 && ok2 && ok3 { 1u8 } else { 0u8 }
        }
    "#;
    let mut prog = aun_front::compile_str(0, src).expect("front #888");
    prog.opt_goal = aun_ir::OptGoal::Size;
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("compile #888");
    for (name, mask) in [
        ("top2", "and 0x03"),
        ("top3", "and 0x07"),
        ("top1", "and 0x01"),
    ] {
        let fn_asm = out
            .asm_listing
            .split(&format!("\n{name}:"))
            .nth(1)
            .unwrap_or("")
            .split("\n\n")
            .next()
            .unwrap_or("");
        assert!(
            fn_asm.contains("rlca") && fn_asm.contains(mask) && !fn_asm.contains("srl l"),
            "issue #888: {name} must lower u16 >> 13..=15 to rlca + {mask} without srl l:\n{fn_asm}"
        );
    }
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["__aun_start"], 0, 50_000);
    assert_eq!(cpu.a, 1, "issue #888: Z80 VM execution must return 1");
}

#[test]
fn issue933_u16_mul_u8_uses_8iter_mul16x8_helper() {
    let src = r#"
const FEV_GAUGE_K: [u8; 3] = [95u8, 78u8, 66u8];

#[inline(never)]
pub fn fever_pct(fever_timer: u16, fci: u8 in 0..=2) -> u8 {
    let q: u16 = fever_timer >> 1u16;
    let pct: u16 = (q *% (FEV_GAUGE_K[fci] as u16)) >> 8u16;
    pct as| u8 in 0..=100
}

#[inline(never)]
pub fn other_mul(a: u16, b: u8) -> u16 {
    a *% (b as u16)
}

pub fn main() -> u8 {
    let p0 = fever_pct(512u16, 0u8); // (256 * 95) >> 8 = 95
    let p1 = fever_pct(512u16, 1u8); // (256 * 78) >> 8 = 78
    let p2 = fever_pct(512u16, 2u8); // (256 * 66) >> 8 = 66
    let m = other_mul(300u16, 200u8); // 60000
    if p0 == 95u8 && p1 == 78u8 && p2 == 66u8 && m == 60000u16 {
        1u8
    } else {
        0u8
    }
}
"#;
    let mut prog = aun_front::compile_str(0, src).expect("front #933");
    prog.opt_goal = aun_ir::OptGoal::Size;
    let out =
        aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release()).expect("z80 #933");
    let fn_asm = out
        .asm_listing
        .split("\nfever_pct:\n")
        .nth(1)
        .unwrap()
        .split("\n\n")
        .next()
        .unwrap();
    assert!(
        fn_asm.contains("call __aun_mul16x8"),
        "issue #933: u16 * (u8 as u16) under Size should call 8-iter __aun_mul16x8:\n{fn_asm}"
    );
    assert!(
        !fn_asm.contains("call __aun_mul16\n"),
        "issue #933: must not call 16-iter __aun_mul16:\n{fn_asm}"
    );
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["__aun_start"], 0, 50_000);
    assert_eq!(cpu.a, 1, "issue #933: Z80 VM execution must return 1");
}

#[test]
fn issue963_z80_native_bitcount_and_vrp_nonzero_lowering() {
    let src = r#"
#[inline(never)]
fn sum_bits_u8(m0: u8) -> u8 {
    let mut m: u8 = m0;
    let mut acc: u8 = 0u8;
    while m != 0u8 {
        let bit: u8 = ctz(m);
        acc = acc +% (bit +% 1u8);
        m = m & (m -% 1u8);
    }
    acc
}

#[inline(never)]
fn ctz8_any(x: u8) -> u8 { ctz(x) }
#[inline(never)]
fn clz8_any(x: u8) -> u8 { clz(x) }
#[inline(never)]
fn ctz16_any(x: u16) -> u8 { ctz(x) }
#[inline(never)]
fn clz16_any(x: u16) -> u8 { clz(x) }
#[inline(never)]
fn ctz16_nz(x: u16) -> u8 {
    if x != 0u16 { ctz(x) } else { 99u8 }
}
#[inline(never)]
fn clz16_nz(x: u16) -> u8 {
    if x != 0u16 { clz(x) } else { 99u8 }
}
#[inline(never)]
fn popcnt8_any(x: u8) -> u8 { popcnt(x) }
#[inline(never)]
fn ctz32_any(x: u32) -> u8 { ctz(x) }

pub fn main() -> u8 {
    let mut ok: u8 = 1u8;
    // sum_bits_u8: bits of 0xA5 (0,2,5,7) -> (1+3+6+8) = 18; 0 -> 0; 0x80 -> 8
    if sum_bits_u8(0u8) != 0u8 { ok = 0u8; }
    if sum_bits_u8(0x01u8) != 1u8 { ok = 0u8; }
    if sum_bits_u8(0x80u8) != 8u8 { ok = 0u8; }
    if sum_bits_u8(0xA5u8) != 18u8 { ok = 0u8; }
    if sum_bits_u8(0xFFu8) != 36u8 { ok = 0u8; }

    // u8 ctz / clz including 0
    if ctz8_any(0u8) != 8u8 || ctz8_any(1u8) != 0u8 || ctz8_any(0x80u8) != 7u8 || ctz8_any(0x18u8) != 3u8 { ok = 0u8; }
    if clz8_any(0u8) != 8u8 || clz8_any(0x80u8) != 0u8 || clz8_any(1u8) != 7u8 || clz8_any(0x18u8) != 3u8 { ok = 0u8; }

    // u16 ctz / clz including 0 and high/low byte boundaries
    if ctz16_any(0u16) != 16u8 || ctz16_any(1u16) != 0u8 || ctz16_any(0x0080u16) != 7u8 { ok = 0u8; }
    if ctz16_any(0x0100u16) != 8u8 || ctz16_any(0x8000u16) != 15u8 { ok = 0u8; }
    if clz16_any(0u16) != 16u8 || clz16_any(0x8000u16) != 0u8 || clz16_any(0x0100u16) != 7u8 { ok = 0u8; }
    if clz16_any(0x0080u16) != 8u8 || clz16_any(1u16) != 15u8 { ok = 0u8; }
    if ctz16_nz(0u16) != 99u8 || ctz16_nz(0x0400u16) != 10u8 || ctz16_nz(0x0008u16) != 3u8 { ok = 0u8; }
    if clz16_nz(0u16) != 99u8 || clz16_nz(0x0400u16) != 5u8 || clz16_nz(0x0008u16) != 12u8 { ok = 0u8; }

    // Portable fallback paths (popcnt8, ctz32)
    if popcnt8_any(0u8) != 0u8 || popcnt8_any(0xA5u8) != 4u8 || popcnt8_any(0xFFu8) != 8u8 { ok = 0u8; }
    if ctz32_any(0u32) != 32u8 || ctz32_any(0x0001_0000u32) != 16u8 { ok = 0u8; }

    ok
}
"#;
    let prog = aun_front::compile_str(0, src).expect("front #963");
    let out = aun_z80::compile_z80_with_options(
        &prog,
        &[],
        CompileOptions {
            code_origin: 0x0100,
            ram_base: 0x8000,
            ..CompileOptions::release()
        },
    )
    .expect("z80 #963");

    let sum_asm = out
        .asm_listing
        .split("\nsum_bits_u8:\n")
        .nth(1)
        .unwrap()
        .split("\nctz8_any:\n")
        .next()
        .unwrap();
    assert!(
        sum_asm.contains("rrca") && !sum_asm.contains("ld l, 8"),
        "issue #963: VRP-proven non-zero ctz(u8) must emit native rrca loop without zero guard:\n{sum_asm}"
    );

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["__aun_start"], 0, 200_000);
    assert_eq!(
        cpu.a, 1u8,
        "issue #963 runtime bitcount verification failed"
    );
}

#[test]
fn issue963_z80_size_mode_outlines_shared_bitcount_helpers() {
    let src = r#"
#[inline(never)]
fn f1(m0: u8) -> u8 {
    let mut m: u8 = m0;
    let mut s: u8 = 0u8;
    while m != 0u8 { s = s +% ctz(m); m = m & (m -% 1u8); }
    s
}
#[inline(never)]
fn f2(m0: u8) -> u8 {
    let mut m: u8 = m0;
    let mut s: u8 = 1u8;
    while m != 0u8 { s = s +% ctz(m); m = m & (m -% 1u8); }
    s
}
#[inline(never)]
fn f3(m0: u8) -> u8 {
    let mut m: u8 = m0;
    let mut s: u8 = 2u8;
    while m != 0u8 { s = s +% ctz(m); m = m & (m -% 1u8); }
    s
}
#[inline(never)]
fn g1(x: u16) -> u8 { ctz(x) }
#[inline(never)]
fn g2(x: u16) -> u8 { ctz(x) +% 1u8 }
#[inline(never)]
fn h1(x: u16) -> u8 { clz(x) }
#[inline(never)]
fn h2(x: u16) -> u8 { clz(x) +% 1u8 }

pub fn main() -> u8 {
    let mut ok: u8 = 1u8;
    if f1(0x0Au8) != 4u8 || f2(0x0Au8) != 5u8 || f3(0x0Au8) != 6u8 { ok = 0u8; }
    if g1(0u16) != 16u8 || g1(0x0200u16) != 9u8 || g2(0x0004u16) != 3u8 { ok = 0u8; }
    if h1(0u16) != 16u8 || h1(0x0200u16) != 6u8 || h2(0x0004u16) != 14u8 { ok = 0u8; }
    ok
}
"#;
    let mut prog = aun_front::compile_str(0, src).expect("front #963 size");
    prog.opt_goal = aun_ir::OptGoal::Size;
    let out = aun_z80::compile_z80_with_options(
        &prog,
        &[],
        CompileOptions {
            code_origin: 0x0100,
            ram_base: 0x8000,
            ..CompileOptions::release()
        },
    )
    .expect("z80 #963 size");

    assert!(
        out.asm_listing.contains("call __aun_ctz8_nz")
            && out.asm_listing.contains("__aun_ctz8_nz:"),
        "issue #963: size mode with 3+ non-zero ctz8 sites should outline __aun_ctz8_nz:\n{}",
        out.asm_listing
    );
    assert!(
        out.asm_listing.contains("call __aun_ctz16")
            && out.asm_listing.contains("call __aun_clz16"),
        "issue #963: size mode with 2+ u16 ctz/clz sites should outline __aun_ctz16/__aun_clz16:\n{}",
        out.asm_listing
    );

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["__aun_start"], 0, 100_000);
    assert_eq!(cpu.a, 1u8, "issue #963 size-mode bitcount runtime failed");
}

#[test]
fn issue970_vrp_folds_one_shl_01_to_add_one_and_osr_reduces_geometric_bitmask() {
    let src = r#"
static mut MASK: u8 = 0u8;
static mut TBL: [u8; 7] = [3u8, 1u8, 4u8, 1u8, 5u8, 9u8, 2u8];

#[inline(never)]
pub fn set_pair_bit(ci: u8) -> bool {
    if ci >= 2u8 {
        return false;
    }
    let bit: u8 = 1u8 << ci;
    MASK = MASK | bit;
    true
}

#[inline(never)]
pub fn scan_seven(live: u8) -> u8 {
    let mut best: u8 = 0u8;
    for k in 0u8..7u8 {
        let bit: u8 = 1u8 << k;
        if (live & bit) != 0u8 {
            if TBL[k] > best {
                best = TBL[k];
            }
        }
    }
    best
}

pub fn main() -> u8 {
    MASK = 0u8;
    let mut ok: u8 = 0u8;
    if set_pair_bit(0u8) { ok = ok +% 1u8; } // MASK |= 1 -> 1
    if set_pair_bit(1u8) { ok = ok +% 1u8; } // MASK |= 2 -> 3
    if !set_pair_bit(2u8) { ok = ok +% 1u8; } // rejected -> ok = 3
    let b1: u8 = scan_seven(0b0010_0101u8); // bits 0(3), 2(4), 5(9) -> 9
    let b2: u8 = scan_seven(0b0100_1010u8); // bits 1(1), 3(1), 6(2) -> 2
    // Expect ok(3) + MASK(3) + b1(9) + b2(2) = 17
    ok +% MASK +% b1 +% b2
}
"#;
    let mut prog = aun_front::compile_str(0, src).expect("front #970");
    prog.opt_goal = aun_ir::OptGoal::Size;
    let out = aun_z80::compile_z80_with_options(
        &prog,
        &[],
        CompileOptions {
            code_origin: 0x0100,
            ram_base: 0x8000,
            ..CompileOptions::release()
        },
    )
    .expect("z80 #970");

    let pair_asm = out
        .asm_listing
        .split("\nset_pair_bit:\n")
        .nth(1)
        .unwrap()
        .split("\nscan_seven:\n")
        .next()
        .unwrap();
    assert!(
        pair_asm.contains("inc a") && !pair_asm.contains("djnz"),
        "issue #970: 1u8 << ci (ci in 0..=1) must fold to `ci +% 1` (`inc a`, no shift loop):\n{pair_asm}"
    );

    let scan_asm = out
        .asm_listing
        .split("\nscan_seven:\n")
        .nth(1)
        .unwrap()
        .split("\nmain:\n")
        .next()
        .unwrap();
    assert!(
        !scan_asm.contains("_shl"),
        "issue #970: `1u8 << k` in `for k in 0u8..7u8` must strength-reduce to geometric bit doubling without variable shift loop:\n{scan_asm}"
    );

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["__aun_start"], 0, 100_000);
    assert_eq!(cpu.a, 17u8, "issue #970 runtime mismatch");
}
