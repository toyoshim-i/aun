use super::*;

fn extract_fn_asm(listing: &str, label: &str) -> String {
    let hdr = format!("{label}:");
    let mut out = String::new();
    let mut active = false;
    for line in listing.lines() {
        let trimmed = line.trim();
        if trimmed == hdr {
            active = true;
            out.push_str(line);
            out.push('\n');
            continue;
        }
        if active {
            if !trimmed.is_empty()
                && !line.starts_with(' ')
                && !line.starts_with('\t')
                && !trimmed.starts_with(';')
                && !trimmed.starts_with('.')
                && trimmed.ends_with(':')
                && !trimmed.starts_with(&format!("{label}_"))
            {
                break;
            }
            out.push_str(line);
            out.push('\n');
        }
    }
    out
}

#[test]
fn using_shadow_isr_executes_with_zero_main_stack_pushes_and_preserves_main_regs() {
    let src = r#"
        target pc88 : z80 {
            space MainRam @ 0x0100..0x7FFF;
            stack MainStack @ 0xF000..0xF0FF;
            interrupt_controller Ic {
                source Vrtc @ im2(0xF302) { rearm => io_out(0xF3, 0x05); }
            }
        }
        static mut TICK: u8 = 0u8;
        static mut EXT_VAL: u8 = 0u8;
        extern "asm" {
            #[stack(0)]
            fn ext_bump(v: u8 in A) -> u8 in A clobbers(AF, BC, DE, HL);
        }
        #[inline(never)]
        fn helper_step(v: u8) -> u8 {
            ext_bump(v) +% 3u8
        }
        #[interrupt(Vrtc, using(shadow))]
        fn on_vrtc() {
            let n: u8 = helper_step(TICK);
            TICK = n;
            EXT_VAL = n ^ 0x5Au8;
        }
        pub fn main() -> u8 { TICK }
    "#;
    let ext_s = r#"
        .area _CODE
        ext_bump::
            ld b, #0x11
            ld c, #0x22
            ld d, #0x33
            ld e, #0x44
            ld h, #0x55
            ld l, #0x66
            add a, #7
            ret
    "#;
    let prog = aun_front::compile_str(0, src).expect("front using(shadow)");
    let out = aun_z80::compile_z80_with_options(&prog, &[ext_s], CompileOptions::release())
        .expect("z80 using(shadow)");

    let isr_asm = extract_fn_asm(&out.asm_listing, "on_vrtc");
    assert!(
        isr_asm.contains("ex af, af'") && isr_asm.contains("exx"),
        "using(shadow) ISR must emit `ex af, af'` and `exx`:\n{isr_asm}"
    );
    for forbidden in [
        "push af", "push bc", "push de", "push hl", "push ix", "push iy",
    ] {
        assert!(
            !isr_asm.contains(forbidden),
            "using(shadow) ISR without IX/IY clobber must not emit `{forbidden}`:\n{isr_asm}"
        );
    }

    // Execute the ISR on the Z80 VM and verify every main register survives untouched.
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.a = 0x42;
    cpu.f = 0xA5;
    cpu.set_bc(0x1234);
    cpu.set_de(0x5678);
    cpu.set_hl(0x9ABC);
    cpu.ix = 0xDEAD;
    cpu.iy = 0xBEEF;
    cpu.call(&mut hal, out.symbols["on_vrtc"], 0x9ABC, 100_000);

    assert_eq!(cpu.a, 0x42, "main A must be preserved by using(shadow) ISR");
    assert_eq!(cpu.f, 0xA5, "main F must be preserved by using(shadow) ISR");
    assert_eq!(cpu.bc(), 0x1234, "main BC must be preserved");
    assert_eq!(cpu.de(), 0x5678, "main DE must be preserved");
    assert_eq!(cpu.hl(), 0x9ABC, "main HL must be preserved");
    assert_eq!(cpu.ix, 0xDEAD, "IX must be preserved");
    assert_eq!(cpu.iy, 0xBEEF, "IY must be preserved");

    let tick_addr = out.globals.iter().find(|g| g.name == "TICK").unwrap().addr as usize;
    let ext_addr = out
        .globals
        .iter()
        .find(|g| g.name == "EXT_VAL")
        .unwrap()
        .addr as usize;
    assert_eq!(cpu.ram[tick_addr], 10, "TICK = 0 + 7 + 3 = 10");
    assert_eq!(cpu.ram[ext_addr], 10 ^ 0x5A);
    assert_eq!(
        hal.ack_count, 1,
        "rearm port write 0xF3 <- 0x05 must execute once before reti"
    );
}

#[test]
fn using_shadow_isr_saves_ix_or_iy_only_when_clobbered() {
    // Case A: callee clobbers IX only -> ISR pushes/pops IX, NOT IY or AF/BC/DE/HL.
    let src_ix = r#"
        target pc88 : z80 {
            space MainRam @ 0x0100..0x7FFF;
            stack MainStack @ 0xF000..0xF0FF;
            interrupt_controller Ic { source Vrtc @ im2(0xF302) {} }
        }
        extern "asm" {
            #[stack(0)]
            fn touch_ix() clobbers(AF, IX);
        }
        #[interrupt(Vrtc, using(shadow))]
        fn on_vrtc() { touch_ix(); }
        pub fn main() {}
    "#;
    let ext_ix = ".area _CODE\ntouch_ix::\n    ld ix, #0xCAFE\n    ret\n";
    let prog_ix = aun_front::compile_str(0, src_ix).unwrap();
    let out_ix =
        aun_z80::compile_z80_with_options(&prog_ix, &[ext_ix], CompileOptions::release()).unwrap();
    let asm_ix = extract_fn_asm(&out_ix.asm_listing, "on_vrtc");
    assert!(
        asm_ix.contains("push ix") && asm_ix.contains("pop ix"),
        "{asm_ix}"
    );
    assert!(
        !asm_ix.contains("push iy") && !asm_ix.contains("push af"),
        "{asm_ix}"
    );

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out_ix.code_origin as usize..out_ix.code_origin as usize + out_ix.resident_bin.len()]
        .copy_from_slice(&out_ix.resident_bin);
    cpu.ix = 0x1111;
    cpu.iy = 0x2222;
    cpu.a = 0x77;
    cpu.call(&mut hal, out_ix.symbols["on_vrtc"], 0xF0FE, 100_000);
    assert_eq!(
        cpu.ix, 0x1111,
        "IX must be saved and restored by using(shadow) ISR"
    );
    assert_eq!(cpu.iy, 0x2222);
    assert_eq!(cpu.a, 0x77);

    // Case B: callee clobbers IY only -> ISR pushes/pops IY, NOT IX.
    let src_iy = r#"
        target pc88 : z80 {
            space MainRam @ 0x0100..0x7FFF;
            stack MainStack @ 0xF000..0xF0FF;
            interrupt_controller Ic { source Vrtc @ im2(0xF302) {} }
        }
        extern "asm" {
            #[stack(0)]
            fn touch_iy() clobbers(AF, IY);
        }
        #[interrupt(Vrtc, using(shadow))]
        fn on_vrtc() { touch_iy(); }
        pub fn main() {}
    "#;
    let ext_iy = ".area _CODE\ntouch_iy::\n    ld iy, #0xBABE\n    ret\n";
    let prog_iy = aun_front::compile_str(0, src_iy).unwrap();
    let out_iy =
        aun_z80::compile_z80_with_options(&prog_iy, &[ext_iy], CompileOptions::release()).unwrap();
    let asm_iy = extract_fn_asm(&out_iy.asm_listing, "on_vrtc");
    assert!(
        asm_iy.contains("push iy") && asm_iy.contains("pop iy"),
        "{asm_iy}"
    );
    assert!(
        !asm_iy.contains("push ix") && !asm_iy.contains("push af"),
        "{asm_iy}"
    );

    let mut cpu = Z80::new();
    cpu.ram[out_iy.code_origin as usize..out_iy.code_origin as usize + out_iy.resident_bin.len()]
        .copy_from_slice(&out_iy.resident_bin);
    cpu.ix = 0x3333;
    cpu.iy = 0x4444;
    cpu.call(&mut hal, out_iy.symbols["on_vrtc"], 0xF0FE, 100_000);
    assert_eq!(cpu.ix, 0x3333);
    assert_eq!(
        cpu.iy, 0x4444,
        "IY must be saved and restored by using(shadow) ISR"
    );
}

#[test]
fn using_shadow_isr_rejects_shadow_clobbers_and_omitted_clobbers() {
    for (label, src) in [
        (
            "explicit shadow clobber in extern asm",
            r#"
                target pc88 : z80 {
                    space MainRam @ 0x0100..0x7FFF;
                    interrupt_controller Ic { source Vrtc @ im2(0xF302) {} }
                }
                extern "asm" { fn clob_alt() @ 0x8000 clobbers(AF'); }
                #[interrupt(Vrtc, using(shadow))]
                fn on_vrtc() { clob_alt(); }
                pub fn main() {}
            "#,
        ),
        (
            "omitted clobbers on extern asm (conservative F2 clobbers shadow)",
            r#"
                target pc88 : z80 {
                    space MainRam @ 0x0100..0x7FFF;
                    interrupt_controller Ic { source Vrtc @ im2(0xF302) {} }
                }
                extern "asm" { fn opaque_ext() @ 0x8000; }
                #[interrupt(Vrtc, using(shadow))]
                fn on_vrtc() { opaque_ext(); }
                pub fn main() {}
            "#,
        ),
        (
            "omitted clobbers on non-trivial inline asm",
            r#"
                target pc88 : z80 {
                    space MainRam @ 0x0100..0x7FFF;
                    interrupt_controller Ic { source Vrtc @ im2(0xF302) {} }
                }
                #[interrupt(Vrtc, using(shadow))]
                fn on_vrtc() { unsafe { asm!("ld a, 1\n"); } }
                pub fn main() {}
            "#,
        ),
    ] {
        let prog = aun_front::compile_str(0, src).expect(label);
        let err = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
            .expect_err(&format!("expected compile error for `{label}`"));
        assert!(
            err.contains("using(shadow)") && err.contains("shadow"),
            "`{label}` unexpected error: {err}"
        );
    }

    // Known clobber-free `asm!("nop")` inside `using(shadow)` ISR succeeds cleanly.
    let ok_src = r#"
        target pc88 : z80 {
            space MainRam @ 0x0100..0x7FFF;
            interrupt_controller Ic { source Vrtc @ im2(0xF302) {} }
        }
        #[interrupt(Vrtc, using(shadow))]
        fn on_vrtc() { unsafe { asm!("nop\n"); } }
        pub fn main() {}
    "#;
    let prog = aun_front::compile_str(0, ok_src).unwrap();
    aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("clobber-free nop asm! in using(shadow) must succeed");
}

#[test]
fn normal_isr_emits_minimal_shadow_save_and_restores_all_shadow_regs() {
    // 1. Transitive callee clobbers AF' and BC' -> normal ISR saves ONLY AF' and BC' (not DE'/HL').
    let src = r#"
        target pc88 : z80 {
            space MainRam @ 0x0100..0x7FFF;
            stack MainStack @ 0xF000..0xF0FF;
            interrupt_controller Ic { source Vrtc @ im2(0xF302) {} }
        }
        extern "asm" {
            #[stack(0)]
            fn ext_shadow_af_bc() clobbers(AF, AF', BC');
        }
        #[inline(never)]
        fn helper() {
            ext_shadow_af_bc();
        }
        #[interrupt(Vrtc)]
        fn on_vrtc() {
            helper();
        }
        pub fn main() {}
    "#;
    let ext_s = r#"
        .area _CODE
        ext_shadow_af_bc::
            ex af, af'
            ld a, #0xEE
            or a
            ex af, af'
            exx
            ld bc, #0x7777
            exx
            ret
    "#;
    let prog = aun_front::compile_str(0, src).unwrap();
    let out =
        aun_z80::compile_z80_with_options(&prog, &[ext_s], CompileOptions::release()).unwrap();
    let isr_asm = extract_fn_asm(&out.asm_listing, "on_vrtc");

    // Verify exact prologue/epilogue: AF' and BC' saved, DE' and HL' NOT saved inside exx,
    // and untouched main BC/DE/IX/IY are pruned (#979)!
    assert_eq!(
        isr_asm.matches("ex af, af'").count(),
        4,
        "expected 2 prologue + 2 epilogue `ex af, af'`:\n{isr_asm}"
    );
    assert_eq!(
        isr_asm.matches("exx").count(),
        4,
        "expected 2 prologue + 2 epilogue `exx`:\n{isr_asm}"
    );
    assert_eq!(
        isr_asm.matches("push bc").count(),
        1,
        "expected only shadow `push bc` (main BC untouched, #979):\n{isr_asm}"
    );
    assert_eq!(
        isr_asm.matches("push de").count(),
        0,
        "DE and DE' untouched -> 0 `push de` (#979):\n{isr_asm}"
    );
    assert_eq!(
        isr_asm.matches("push hl").count(),
        0,
        "HL and HL' untouched (helper inlined, ext only clobbers AF/AF'/BC') -> 0 `push hl` (#979):\n{isr_asm}"
    );
    assert_eq!(
        isr_asm.matches("push ix").count() + isr_asm.matches("push iy").count(),
        0,
        "IX and IY untouched -> 0 index pushes (#979):\n{isr_asm}"
    );

    // Execute on Z80 VM with sentinels in EVERY main AND shadow register.
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.a = 0x11;
    cpu.f = 0x22;
    cpu.set_bc(0x3344);
    cpu.set_de(0x5566);
    cpu.set_hl(0x7788);
    cpu.ix = 0x99AA;
    cpu.iy = 0xBBCC;
    cpu.a_alt = 0xA1;
    cpu.f_alt = 0x55;
    cpu.b_alt = 0xB2;
    cpu.c_alt = 0xC3;
    cpu.d_alt = 0xD4;
    cpu.e_alt = 0xE5;
    cpu.h_alt = 0xF6;
    cpu.l_alt = 0x07;

    cpu.call(&mut hal, out.symbols["on_vrtc"], 0x7788, 100_000);

    assert_eq!((cpu.a, cpu.f), (0x11, 0x22), "main AF preserved");
    assert_eq!(cpu.bc(), 0x3344, "main BC preserved");
    assert_eq!(cpu.de(), 0x5566, "main DE preserved");
    assert_eq!(cpu.hl(), 0x7788, "main HL preserved");
    assert_eq!((cpu.ix, cpu.iy), (0x99AA, 0xBBCC), "IX/IY preserved");
    assert_eq!((cpu.a_alt, cpu.f_alt), (0xA1, 0x55), "shadow AF' restored");
    assert_eq!((cpu.b_alt, cpu.c_alt), (0xB2, 0xC3), "shadow BC' restored");
    assert_eq!((cpu.d_alt, cpu.e_alt), (0xD4, 0xE5), "shadow DE' untouched");
    assert_eq!((cpu.h_alt, cpu.l_alt), (0xF6, 0x07), "shadow HL' untouched");

    // 2. Explicit F2 `clobbers(AF, BC)` without shadow regs -> ZERO `ex af, af'` or `exx`.
    let clean_src = r#"
        target pc88 : z80 {
            space MainRam @ 0x0100..0x7FFF;
            interrupt_controller Ic { source Vrtc @ im2(0xF302) {} }
        }
        extern "asm" { fn main_only() @ 0x8000 clobbers(AF, BC); }
        #[interrupt(Vrtc)]
        fn on_vrtc() { main_only(); }
        pub fn main() {}
    "#;
    let clean_prog = aun_front::compile_str(0, clean_src).unwrap();
    let clean_out =
        aun_z80::compile_z80_with_options(&clean_prog, &[], CompileOptions::release()).unwrap();
    let clean_asm = extract_fn_asm(&clean_out.asm_listing, "on_vrtc");
    assert!(
        !clean_asm.contains("ex af, af'") && !clean_asm.contains("exx"),
        "F2 explicit main-only clobbers must emit zero shadow save overhead:\n{clean_asm}"
    );
}

#[test]
fn no_shadow_regs_default_precedence_and_local_overrides_on_z80_vm() {
    // 1. Omitted-clobbers extern in normal ISR under `--no-shadow-regs` emits ZERO shadow saves.
    let src_opaque = r#"
        target pc88 : z80 {
            space MainRam @ 0x0100..0x7FFF;
            interrupt_controller Ic { source Vrtc @ im2(0xF302) {} }
        }
        extern "asm" { fn legacy_ext() @ 0x8000; }
        #[interrupt(Vrtc)]
        fn on_vrtc() { legacy_ext(); }
        pub fn main() {}
    "#;
    let prog = aun_front::compile_str(0, src_opaque).unwrap();
    let mut no_shadow = CompileOptions::release();
    no_shadow.no_shadow_regs = true;
    let out = aun_z80::compile_z80_with_options(&prog, &[], no_shadow.clone()).unwrap();
    let isr_asm = extract_fn_asm(&out.asm_listing, "on_vrtc");
    assert!(
        !isr_asm.contains("ex af, af'") && !isr_asm.contains("exx"),
        "--no-shadow-regs must suppress shadow save/restore:\n{isr_asm}"
    );

    // 2. Under `--no-shadow-regs`, normal code without local overrides emits ZERO `exx`.
    let src_di = r#"
        static mut A: [u8; 32] = [0u8; 32];
        static mut B: [u8; 32] = [0u8; 32];
        static mut C: [u8; 32] = [0u8; 32];
        #[requires(di)]
        #[inline(never)]
        pub fn mix(n: u8) -> u8 {
            let mut s: u8 = 0u8;
            let mut i: u8 = 0u8;
            while i < n {
                let x: u8 = A[i];
                let y: u8 = B[i];
                C[i] = x ^ y;
                s = s +% x +% y;
                i = i +% 1u8;
            }
            s
        }
        pub fn main() -> u8 { critical { mix(16u8) } }
    "#;
    let prog_di = aun_front::compile_str(0, src_di).unwrap();
    let out_di = aun_z80::compile_z80_with_options(&prog_di, &[], no_shadow.clone()).unwrap();
    assert!(
        !out_di.asm_listing.contains("exx"),
        "--no-shadow-regs must emit zero exx:\n{}",
        out_di.asm_listing
    );

    // 3. Local overrides (`target allow_regs`, per-fn `#[allow_regs]`, and `using(shadow)`)
    //    succeed and take precedence locally even when `--no-shadow-regs` sets default main-only!
    let src_allow = r#"
        target pc88 : z80 {
            space MainRam @ 0x0100..0x7FFF;
            allow_regs(AF');
        }
        pub fn main() {}
    "#;
    let prog_allow = aun_front::compile_str(0, src_allow).unwrap();
    aun_z80::compile_z80_with_options(&prog_allow, &[], no_shadow.clone())
        .expect("target allow_regs overrides --no-shadow-regs");

    let src_isr = r#"
        target pc88 : z80 {
            space MainRam @ 0x0100..0x7FFF;
            interrupt_controller Ic { source Vrtc @ im2(0xF302) {} }
        }
        #[interrupt(Vrtc, using(shadow))]
        fn on_vrtc() {}
        pub fn main() {}
    "#;
    let prog_isr = aun_front::compile_str(0, src_isr).unwrap();
    let out_isr = aun_z80::compile_z80_with_options(&prog_isr, &[], no_shadow.clone())
        .expect("using(shadow) overrides --no-shadow-regs");
    let isr_shadow_asm = extract_fn_asm(&out_isr.asm_listing, "on_vrtc");
    assert!(
        isr_shadow_asm.contains("exx") && isr_shadow_asm.contains("ex af, af'"),
        "using(shadow) under --no-shadow-regs must still emit shadow bank swap:\n{isr_shadow_asm}"
    );

    // 4. Per-function and module `#[allow_regs(AF', BC', DE', HL')]` override `--no-shadow-regs`
    //    locally while unannotated siblings stay main-bank only; in default mode (shadow-ON),
    //    unannotated high-pressure loops also automatically adopt shadow registers!
    let src_per_fn = r#"
        target pc88 : z80 {
            space MainRam @ 0x0100..0x7FFF;
        }

        #[inline(never)]
        #[allow_regs(AF', BC', DE', HL')]
        fn hot_allowed(n: u8) -> u8 {
            let mut a: u8 = 1u8;
            let mut b: u8 = 3u8;
            let mut c: u8 = 5u8;
            let mut d: u8 = 7u8;
            let mut e: u8 = 11u8;
            let mut f: u8 = 13u8;
            let mut acc: u8 = 0u8;
            let mut i: u8 = 0u8;
            while i < n {
                a = a +% 1u8;
                b = b +% 2u8;
                c = c +% 3u8;
                d = d +% 4u8;
                e = e +% 5u8;
                f = f +% 6u8;
                acc = acc +% (a ^ b) +% (c ^ d) +% (e ^ f);
                i = i +% 1u8;
            }
            acc
        }

        #[allow_regs(AF', BC', DE', HL')]
        mod shadow_mod {
            #[inline(never)]
            pub fn mod_allowed(n: u8) -> u8 {
                let mut a: u8 = 1u8;
                let mut b: u8 = 3u8;
                let mut c: u8 = 5u8;
                let mut d: u8 = 7u8;
                let mut e: u8 = 11u8;
                let mut f: u8 = 13u8;
                let mut acc: u8 = 0u8;
                let mut i: u8 = 0u8;
                while i < n {
                    a = a +% 1u8;
                    b = b +% 2u8;
                    c = c +% 3u8;
                    d = d +% 4u8;
                    e = e +% 5u8;
                    f = f +% 6u8;
                    acc = acc +% (a ^ b) +% (c ^ d) +% (e ^ f);
                    i = i +% 1u8;
                }
                acc
            }
        }

        #[inline(never)]
        fn plain_main_only(n: u8) -> u8 {
            let mut a: u8 = 1u8;
            let mut b: u8 = 3u8;
            let mut c: u8 = 5u8;
            let mut d: u8 = 7u8;
            let mut e: u8 = 11u8;
            let mut f: u8 = 13u8;
            let mut acc: u8 = 0u8;
            let mut i: u8 = 0u8;
            while i < n {
                a = a +% 1u8;
                b = b +% 2u8;
                c = c +% 3u8;
                d = d +% 4u8;
                e = e +% 5u8;
                f = f +% 6u8;
                acc = acc +% (a ^ b) +% (c ^ d) +% (e ^ f);
                i = i +% 1u8;
            }
            acc
        }

        pub fn main() -> u8 {
            let r0 = hot_allowed(8u8);
            let r1 = shadow_mod::mod_allowed(8u8);
            let r2 = plain_main_only(8u8);
            if r0 == r1 && r1 == r2 { r0 } else { 0xFFu8 }
        }
    "#;
    let prog_per_fn = aun_front::compile_str(0, src_per_fn).unwrap();
    let out_per_fn = aun_z80::compile_z80_with_options(
        &prog_per_fn,
        &[],
        CompileOptions {
            code_origin: 0x0100,
            ram_base: 0x8000,
            no_shadow_regs: true,
            ..CompileOptions::release()
        },
    )
    .expect("per-fn #[allow_regs] under --no-shadow-regs");
    let hot_asm = extract_fn_asm(&out_per_fn.asm_listing, "hot_allowed");
    let mod_asm = extract_fn_asm(&out_per_fn.asm_listing, "shadow_mod__mod_allowed");
    let plain_asm = extract_fn_asm(&out_per_fn.asm_listing, "plain_main_only");
    assert!(
        hot_asm.contains("exx") || hot_asm.contains("ex af, af'"),
        "per-fn #[allow_regs] must override --no-shadow-regs:\n{hot_asm}"
    );
    assert!(
        mod_asm.contains("exx") || mod_asm.contains("ex af, af'"),
        "module #[allow_regs] must propagate and override --no-shadow-regs:\n{mod_asm}"
    );
    assert!(
        !plain_asm.contains("exx") && !plain_asm.contains("ex af, af'"),
        "unannotated sibling under --no-shadow-regs must remain main-bank only:\n{plain_asm}"
    );

    // Default build (no --no-shadow-regs): plain_main_only also automatically benefits from shadow regs!
    let out_default = aun_z80::compile_z80_with_options(
        &prog_per_fn,
        &[],
        CompileOptions {
            code_origin: 0x0100,
            ram_base: 0x8000,
            ..CompileOptions::release()
        },
    )
    .expect("default shadow-ON build");
    let plain_default_asm = extract_fn_asm(&out_default.asm_listing, "plain_main_only");
    assert!(
        plain_default_asm.contains("exx") || plain_default_asm.contains("ex af, af'"),
        "default shadow-ON build should automatically use shadow regs on high-pressure loop:\n{plain_default_asm}"
    );

    // Execute both builds on Z80 VM and verify exact identical output.
    let mut expected: u8 = 0;
    let (mut a, mut b, mut c, mut d, mut e, mut f) = (1u8, 3u8, 5u8, 7u8, 11u8, 13u8);
    for _ in 0..8 {
        a = a.wrapping_add(1);
        b = b.wrapping_add(2);
        c = c.wrapping_add(3);
        d = d.wrapping_add(4);
        e = e.wrapping_add(5);
        f = f.wrapping_add(6);
        expected = expected
            .wrapping_add(a ^ b)
            .wrapping_add(c ^ d)
            .wrapping_add(e ^ f);
    }
    for (label, out) in [
        ("--no-shadow-regs + #[allow_regs]", &out_per_fn),
        ("default shadow-ON", &out_default),
    ] {
        let mut cpu = Z80::new();
        let mut hal = MockHal::default();
        cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
            .copy_from_slice(&out.resident_bin);
        cpu.call(&mut hal, out.code_origin, 0, 200_000);
        assert_eq!(
            cpu.a, expected,
            "{label}: Z80 VM result mismatch:\n{}",
            out.asm_listing
        );
    }
}

#[test]
fn vmir_shadow_bank_executes_identically_and_reduces_spills_and_tstates_on_z80_vm() {
    use aun_z80::lir::{AluOp8, LirEmission, SymExpr};
    use aun_z80::regalloc::RegMask;
    use aun_z80::vmir::regalloc::RegAllocConfig;
    use aun_z80::vmir::{
        FrameSlotId, PhysLoc, PhysReg8, RegClass, VBlockId, VOp8, VmirBlock, VmirFunction,
        VmirInst, VmirTerm, liveness, lower, shadow_bank,
    };
    use std::collections::HashMap;

    // Build a high-pressure loop kernel: load 8 live 8-bit inputs (exceeding Z80's 6 non-A GPRs
    // while keeping a djnz counter in B and accumulator in A), then loop 16 iterations adding all
    // 8 inputs into an accumulator and returning the final 8-bit sum in A.
    let build_kernel = || {
        let mut f = VmirFunction::new(0, "vm_kernel", "vm_kernel");
        let mut vs = Vec::new();
        let mut pre_insts = Vec::new();
        for i in 0..8u8 {
            let acc = f.new_vreg(RegClass::Acc8);
            let mixed = f.new_vreg(RegClass::Acc8);
            let v = f.new_vreg(RegClass::Any8);
            pre_insts.push(VmirInst::LoadMem8 {
                dst: acc,
                addr: SymExpr::Addr(0xD000 + i as u16),
            });
            // Non-rematerializable transform so main-only genuinely exercises RAM spilling.
            pre_insts.push(VmirInst::Alu8 {
                op: AluOp8::Add,
                dst: Some(mixed),
                lhs: acc,
                rhs: VOp8::Imm(1),
            });
            pre_insts.push(VmirInst::Mov8 { dst: v, src: mixed });
            vs.push(v);
        }
        let v_cnt = f.new_vreg(RegClass::B8);
        pre_insts.push(VmirInst::Const8 {
            dst: v_cnt,
            val: 16,
        });
        let v_sum = f.new_vreg(RegClass::Acc8);
        pre_insts.push(VmirInst::Const8 { dst: v_sum, val: 0 });

        let mut loop_insts = Vec::new();
        for &v in &vs {
            loop_insts.push(VmirInst::Alu8 {
                op: AluOp8::Add,
                dst: Some(v_sum),
                lhs: v_sum,
                rhs: VOp8::VReg(v),
            });
        }

        f.blocks = vec![
            VmirBlock {
                id: VBlockId(0),
                label: None,
                insts: pre_insts,
                term: VmirTerm::Jump(VBlockId(1)),
            },
            VmirBlock {
                id: VBlockId(1),
                label: None,
                insts: loop_insts,
                term: VmirTerm::Djnz {
                    counter_in: v_cnt,
                    counter_out: v_cnt,
                    target: VBlockId(1),
                    fallthrough: VBlockId(2),
                },
            },
            VmirBlock {
                id: VBlockId(2),
                label: None,
                insts: Vec::new(),
                term: VmirTerm::Ret {
                    cond: None,
                    vals: vec![(v_sum, PhysLoc::Reg8(PhysReg8::A))],
                },
            },
        ];
        f
    };

    let run_variant = |cfg: RegAllocConfig| -> (u8, u64, u32, u16, usize, RegMask, String) {
        let mut f = build_kernel();
        let (astats, _) = shadow_bank::allocate_and_switch(&mut f, &cfg).expect("alloc+switch");
        let (offs, ram_bytes) = liveness::pack_live_frame_slots(&f);
        let frame_addrs: HashMap<FrameSlotId, SymExpr> = offs
            .into_iter()
            .map(|(sid, off)| (sid, SymExpr::SymOffset("__aun_ram".into(), off as i16)))
            .collect();
        let mut lir = LirEmission::new();
        lower::lower_vmir_to_lir(&f, &frame_addrs, &mut lir).expect("lower");
        let text = lir.into_text();
        let asm_src = format!("__aun_ram equ 0xC000\n{text}");
        let out = aun_z80::asm::assemble_z80(&asm_src, 0x0100).expect("assemble");

        let mut cpu = Z80::new();
        let mut hal = MockHal::default();
        cpu.ram[0x0100..0x0100 + out.bytes.len()].copy_from_slice(&out.bytes);
        let inputs: [u8; 8] = [3, 5, 7, 11, 13, 17, 19, 23];
        for (i, &b) in inputs.iter().enumerate() {
            cpu.ram[0xD000 + i] = b;
        }
        // Seed shadow sentinels so partial allow_regs checks can inspect untouched shadow regs.
        cpu.b_alt = 0x5A;
        cpu.c_alt = 0xA5;
        let t0 = cpu.tstates;
        cpu.call(&mut hal, 0x0100, 0, 100_000);
        let dt = cpu.tstates - t0;
        (
            cpu.a,
            dt,
            astats.spills,
            ram_bytes,
            out.bytes.len(),
            f.clobber_mask,
            text,
        )
    };

    let expected: u8 = [3u8, 5, 7, 11, 13, 17, 19, 23]
        .iter()
        .fold(0u8, |acc, &x| acc.wrapping_add(x.wrapping_add(1)))
        .wrapping_mul(16);

    // 1. Main-only mode: spills excess values to RAM, zero shadow clobbers.
    let (res_main, ts_main, spills_main, ram_main, bytes_main, clob_main, asm_main) =
        run_variant(RegAllocConfig::main_only(true, false));
    assert_eq!(res_main, expected, "main-only wrong result:\n{asm_main}");
    assert!(
        spills_main >= 2 && ram_main >= 2,
        "expected RAM spills in main-only mode (spills={spills_main}, ram={ram_main})"
    );
    assert!(!clob_main.intersects(RegMask::SHADOW_ALL));

    // 2. Shadow-enabled mode (`AF', BC', DE', HL'`): 0 spills, 0 spill RAM, faster T-states!
    let (res_sh, ts_sh, spills_sh, ram_sh, bytes_sh, clob_sh, asm_sh) =
        run_variant(RegAllocConfig {
            has_index_regs: true,
            reserved_ix: false,
            save_ix_if_used: false,
            reserved_iy: false,
            save_iy_if_used: false,
            allowed_shadow_mask: RegMask::SHADOW_ALL,
            strategy: aun_z80::vmir::regalloc::AllocStrategy::default(),
        });
    assert_eq!(res_sh, expected, "shadow-mode wrong result:\n{asm_sh}");
    assert_eq!(
        spills_sh, 0,
        "shadow mode must eliminate all spills:\n{asm_sh}"
    );
    assert_eq!(ram_sh, 0, "shadow mode must use 0 bytes of spill RAM");
    assert!(clob_sh.intersects(RegMask::SHADOW_ALL));
    assert!(
        ts_sh < ts_main,
        "shadow mode must run faster than main-only ({ts_sh}T vs {ts_main}T)\nmain:\n{asm_main}\nshadow:\n{asm_sh}"
    );
    assert!(
        bytes_sh <= bytes_main,
        "shadow mode should not bloat code size ({bytes_sh}B vs {bytes_main}B)\nmain:\n{asm_main}\nshadow:\n{asm_sh}"
    );
}

#[test]
fn aun_allow_regs_shadow_improves_high_pressure_loop_over_non_shadow_on_z80_vm() {
    let body = r#"
        static mut IN: [u8; 8] = [3u8, 5u8, 7u8, 11u8, 13u8, 17u8, 19u8, 23u8];
        #[inline(never)]
        pub fn mix_loop(iters: u8) -> u8 {
            // XOR with `iters` so `a0..a7` are genuine non-rematerializable loop-invariant
            // values (pure read-only `IN[0..7]` now achieves 0B frame even in main-bank VMIR!).
            let a0: u8 = IN[0] ^ iters;
            let a1: u8 = IN[1] ^ iters;
            let a2: u8 = IN[2] ^ iters;
            let a3: u8 = IN[3] ^ iters;
            let a4: u8 = IN[4] ^ iters;
            let a5: u8 = IN[5] ^ iters;
            let a6: u8 = IN[6] ^ iters;
            let a7: u8 = IN[7] ^ iters;
            let mut acc: u8 = 0u8;
            let mut i: u8 = iters;
            while i > 0u8 {
                acc = acc +% a0 +% a1 +% a2 +% a3 +% a4 +% a5 +% a6 +% a7;
                i = i -% 1u8;
            }
            acc
        }
        pub fn main() -> u8 { mix_loop(16u8) }
    "#;

    let src_main = format!(
        "target pc88 : z80 {{ space MainRam @ 0x0100..0x7FFF; stack MainStack @ 0xF000..0xF0FF; }}\n{body}"
    );
    let src_shadow = format!(
        "target pc88 : z80 {{ space MainRam @ 0x0100..0x7FFF; stack MainStack @ 0xF000..0xF0FF; allow_regs(AF', BC', DE', HL'); }}\n{body}"
    );

    let prog_main = aun_front::compile_str(0, &src_main).expect("front main");
    let out_main = aun_z80::compile_z80_with_options(
        &prog_main,
        &[],
        CompileOptions {
            no_shadow_regs: true,
            ..CompileOptions::release()
        },
    )
    .expect("z80 main");
    let prog_sh = aun_front::compile_str(0, &src_shadow).expect("front shadow");
    let out_sh = aun_z80::compile_z80_with_options(&prog_sh, &[], CompileOptions::release())
        .expect("z80 shadow");

    let asm_main = extract_fn_asm(&out_main.asm_listing, "mix_loop");
    let asm_sh = extract_fn_asm(&out_sh.asm_listing, "mix_loop");
    assert!(
        !asm_main.contains("exx") && !asm_main.contains("ex af, af'"),
        "non-shadow build must not emit shadow switches:\n{asm_main}"
    );
    assert!(
        asm_sh.contains("exx") || asm_sh.contains("ex af, af'"),
        "shadow build must allocate shadow registers via VMIR:\n{asm_sh}"
    );
    assert!(
        asm_sh.contains("djnz"),
        "VMIR countdown fusion must emit `djnz` for mix_loop:\n{asm_sh}"
    );

    let frame_main = out_main
        .fn_frames
        .iter()
        .find(|f| f.name == "mix_loop")
        .map(|f| f.locals_size + f.scratch_size)
        .unwrap_or(0);
    let frame_sh = out_sh
        .fn_frames
        .iter()
        .find(|f| f.name == "mix_loop")
        .map(|f| f.locals_size + f.scratch_size)
        .unwrap_or(0);

    let run = |out: &aun_z80::LinkOutput| -> (u8, u64) {
        let mut cpu = Z80::new();
        let mut hal = MockHal::default();
        cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
            .copy_from_slice(&out.resident_bin);
        // Initialize static RAM via startup stub / direct copy: call `main` via entry startup.
        // Run entry at `code_origin` which initializes globals and calls `main`.
        let t0 = cpu.tstates;
        cpu.call(&mut hal, out.code_origin, 0, 200_000);
        let dt = cpu.tstates - t0;
        (cpu.a, dt)
    };

    let expected: u8 = [3u8, 5, 7, 11, 13, 17, 19, 23]
        .iter()
        .fold(0u8, |a, &x| a.wrapping_add(x ^ 16))
        .wrapping_mul(16);

    let (res_main, ts_main) = run(&out_main);
    let (res_sh, ts_sh) = run(&out_sh);
    assert_eq!(res_main, expected, "main-only wrong result:\n{asm_main}");
    assert_eq!(res_sh, expected, "shadow-mode wrong result:\n{asm_sh}");
    assert!(
        frame_sh < frame_main,
        "post-regalloc Uchiguri must reduce RAM frame for mix_loop ({frame_sh}B vs {frame_main}B)\nmain:\n{asm_main}\nshadow:\n{asm_sh}"
    );
    assert!(
        ts_sh < ts_main,
        "allow_regs shadow build must run faster than non-shadow ({ts_sh}T vs {ts_main}T)\nmain:\n{asm_main}\nshadow:\n{asm_sh}"
    );
}

#[test]
fn aun_vmir_shadow_propagates_exact_16bit_ipra_to_normal_isr_on_z80_vm() {
    // Target opts into ONLY `AF', HL'` (leaving `BC'` and `DE'` untouched!).
    // A normal `#[interrupt(Vrtc)]` ISR calls a high-pressure VMIR function `mix_step` that
    // uses `HL'` -> 16-bit WPO-IPRA must propagate `HL'` to `on_vrtc` so `on_vrtc` saves ONLY
    // the touched shadow register(s) (never `BC'` or `DE'`) and preserves ALL main & shadow regs!
    let src = r#"
        target pc88 : z80 {
            space MainRam @ 0x0100..0x7FFF;
            stack MainStack @ 0xF000..0xF0FF;
            allow_regs(AF', HL');
            interrupt_controller Ic { source Vrtc @ im2(0xF302) {} }
        }
        static mut IN: [u8; 8] = [1u8, 2u8, 3u8, 4u8, 5u8, 6u8, 7u8, 8u8];
        static mut OUT_SUM: u8 = 0u8;
        #[inline(never)]
        fn mix_step(iters: u8) -> u8 {
            let a0: u8 = IN[0] ^ iters;
            let mut a1: u8 = IN[1] ^ iters;
            let a2: u8 = IN[2] ^ iters;
            let mut a3: u8 = IN[3] ^ iters;
            let a4: u8 = IN[4] ^ iters;
            let mut a5: u8 = IN[5] ^ iters;
            let mut acc: u8 = 0u8;
            let mut i: u8 = iters;
            while i > 0u8 {
                acc = acc +% a0;
                a1 = a1 ^ acc;
                acc = acc +% a1 +% a2;
                a3 = a3 ^ acc;
                acc = acc +% a3 +% a4;
                a5 = a5 ^ acc;
                acc = acc +% a5;
                i = i -% 1u8;
            }
            acc
        }
        #[interrupt(Vrtc)]
        fn on_vrtc() {
            OUT_SUM = mix_step(4u8);
        }
        pub fn main() -> u8 { OUT_SUM }
    "#;

    let prog = aun_front::compile_str(0, src).expect("front");
    let out =
        aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release()).expect("z80");

    let mix_asm = extract_fn_asm(&out.asm_listing, "mix_step");
    let isr_asm = extract_fn_asm(&out.asm_listing, "on_vrtc");
    assert!(
        mix_asm.contains("exx"),
        "mix_step must use HL' via VMIR:\n{mix_asm}"
    );
    // Normal ISR must save shadow HL' (2x `push hl`: 1 main + 1 shadow), NOT BC' or DE' (only 1 each)!
    assert_eq!(
        isr_asm.matches("push hl").count(),
        2,
        "on_vrtc must save main HL + shadow HL' via 16-bit VMIR IPRA:\n{isr_asm}"
    );
    assert_eq!(
        isr_asm.matches("push bc").count(),
        1,
        "on_vrtc must NOT save untouched BC':\n{isr_asm}"
    );
    assert_eq!(
        isr_asm.matches("push de").count(),
        1,
        "on_vrtc must NOT save untouched DE':\n{isr_asm}"
    );

    // An early return makes the same callee conditional. Its loop must
    // not impose a new shadow save on every interrupt.
    let conditional = src.replace(
        "OUT_SUM = mix_step",
        "if IN[0] == 0u8 { return; } OUT_SUM = mix_step",
    );
    let conditional = aun_front::compile_str(0, &conditional).unwrap();
    let conditional =
        aun_z80::compile_z80_with_options(&conditional, &[], CompileOptions::release()).unwrap();
    let handler = extract_fn_asm(&conditional.asm_listing, "on_vrtc");
    assert!(!handler.contains("exx"), "{handler}");

    // Execute startup + ISR on Z80 VM with sentinels in EVERY main & shadow register.
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    // Run startup once to initialize `IN` in RAM.
    cpu.call(&mut hal, out.code_origin, 0, 100_000);

    cpu.a = 0x11;
    cpu.f = 0x22;
    cpu.set_bc(0x3344);
    cpu.set_de(0x5566);
    cpu.set_hl(0x7788);
    cpu.ix = 0x99AA;
    cpu.iy = 0xBBCC;
    cpu.a_alt = 0xA1;
    cpu.f_alt = 0x55;
    cpu.b_alt = 0xB2;
    cpu.c_alt = 0xC3;
    cpu.d_alt = 0xD4;
    cpu.e_alt = 0xE5;
    cpu.h_alt = 0xF6;
    cpu.l_alt = 0x07;

    cpu.call(&mut hal, out.symbols["on_vrtc"], 0x7788, 200_000);

    assert_eq!((cpu.a, cpu.f), (0x11, 0x22), "main AF preserved");
    assert_eq!(cpu.bc(), 0x3344, "main BC preserved");
    assert_eq!(cpu.de(), 0x5566, "main DE preserved");
    assert_eq!(cpu.hl(), 0x7788, "main HL preserved");
    assert_eq!((cpu.ix, cpu.iy), (0x99AA, 0xBBCC), "IX/IY preserved");
    assert_eq!((cpu.a_alt, cpu.f_alt), (0xA1, 0x55), "shadow AF' preserved");
    assert_eq!((cpu.b_alt, cpu.c_alt), (0xB2, 0xC3), "shadow BC' untouched");
    assert_eq!((cpu.d_alt, cpu.e_alt), (0xD4, 0xE5), "shadow DE' untouched");
    assert_eq!((cpu.h_alt, cpu.l_alt), (0xF6, 0x07), "shadow HL' preserved");

    let out_addr = out
        .globals
        .iter()
        .find(|g| g.name == "OUT_SUM")
        .unwrap()
        .addr as usize;
    let mut a = [1u8, 2, 3, 4, 5, 6, 7, 8].map(|x| x ^ 4);
    let mut expected = 0u8;
    for _ in 0..4 {
        expected = expected.wrapping_add(a[0]);
        for k in [1, 3, 5] {
            a[k] ^= expected;
            expected = expected.wrapping_add(a[k]);
            if k < 5 {
                expected = expected.wrapping_add(a[k + 1]);
            }
        }
    }
    assert_eq!(
        cpu.ram[out_addr], expected,
        "OUT_SUM mismatch\nmix_step:\n{mix_asm}\nisr:\n{isr_asm}"
    );
}

#[test]
fn aun_vmir_shadow_four_streams_beats_non_shadow_on_z80_vm() {
    // 4 simultaneous walking 16-bit stream pointers (`pa`, `pb`, `pc`, `po`) + loop counter:
    // verify VMIR with `allow_regs(AF', BC', DE', HL')` eliminates RAM pointer spills,
    // executes identically to non-shadow on Z80 VM, and runs measurably faster in T-states.
    let body = r#"
        static mut A_BUF: [u8; 64] = [0; 64];
        static mut B_BUF: [u8; 64] = [0; 64];
        static mut C_BUF: [u8; 64] = [0; 64];
        static mut OUT_BUF: [u8; 64] = [0; 64];

        #[inline(never)]
        pub fn mix_four_streams(n: u8) {
            let mut pa: u16 = 0u16;
            let mut pb: u16 = 0u16;
            let mut pc: u16 = 0u16;
            let mut po: u16 = 0u16;
            for _i in 0u8..n {
                let v = A_BUF[pa] ^ B_BUF[pb] ^ C_BUF[pc];
                OUT_BUF[po] = v;
                pa = pa +% 1u16;
                pb = pb +% 2u16;
                pc = pc +% 3u16;
                po = po +% 1u16;
            }
        }

        pub fn main() -> u8 {
            for i in 0u8..64u8 {
                A_BUF[i] = i +% 1u8;
                B_BUF[i] = i *% 3u8;
                C_BUF[i] = i ^ 0x55u8;
            }
            mix_four_streams(20u8);
            OUT_BUF[0] +% OUT_BUF[1] +% OUT_BUF[19]
        }
    "#;
    let src_main = format!(
        "target pc88 : z80 {{ space MainRam @ 0x0100..0x7FFF; stack MainStack @ 0xF000..0xF0FF; }}\n{body}"
    );
    let src_sh = format!(
        "target pc88 : z80 {{ space MainRam @ 0x0100..0x7FFF; stack MainStack @ 0xF000..0xF0FF; allow_regs(AF', BC', DE', HL'); }}\n{body}"
    );

    let prog_main = aun_front::compile_str(0, &src_main).expect("front main");
    let prog_sh = aun_front::compile_str(0, &src_sh).expect("front shadow");
    let opts = CompileOptions {
        code_origin: 0x0100,
        ram_base: 0x8000,
        ..CompileOptions::release()
    };
    let out_main = aun_z80::compile_z80_with_options(
        &prog_main,
        &[],
        CompileOptions {
            no_shadow_regs: true,
            ..opts.clone()
        },
    )
    .expect("main");
    let out_sh = aun_z80::compile_z80_with_options(&prog_sh, &[], opts).expect("shadow");

    let asm_main = extract_fn_asm(&out_main.asm_listing, "mix_four_streams");
    let asm_sh = extract_fn_asm(&out_sh.asm_listing, "mix_four_streams");
    assert!(
        !asm_main.contains("exx"),
        "non-shadow must not emit exx:\n{asm_main}"
    );
    assert!(
        asm_sh.contains("exx"),
        "allow_regs four-stream loop must use shadow regs:\n{asm_sh}"
    );
    let loop_exx_sh = asm_sh
        .split("mix_four_streams_bb2:")
        .nth(1)
        .unwrap_or("")
        .lines()
        .take_while(|l| !l.trim().starts_with("djnz"))
        .filter(|l| l.trim() == "exx")
        .count();
    assert!(
        loop_exx_sh <= 4,
        "bank-sticky scheduler must cut mix_four_streams loop exx from 6 to <= 4 (got {loop_exx_sh}):\n{asm_sh}"
    );

    let frame_main = out_main
        .fn_frames
        .iter()
        .find(|f| f.name == "mix_four_streams")
        .map(|f| f.locals_size + f.scratch_size)
        .unwrap_or(0);
    let frame_sh = out_sh
        .fn_frames
        .iter()
        .find(|f| f.name == "mix_four_streams")
        .map(|f| f.locals_size + f.scratch_size)
        .unwrap_or(0);

    let run = |out: &aun_z80::LinkOutput| -> (u8, u64) {
        let mut cpu = Z80::new();
        let mut hal = MockHal::default();
        cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
            .copy_from_slice(&out.resident_bin);
        // Run `main` once to populate `A_BUF`/`B_BUF`/`C_BUF`, then measure `mix_four_streams(20)`
        // directly so the T-state comparison isolates the 4-stream kernel.
        cpu.call(&mut hal, out.code_origin, 0, 500_000);
        let res = cpu.a;
        let t0 = cpu.tstates;
        cpu.a = 20;
        cpu.call(&mut hal, out.symbols["mix_four_streams"], 0, 500_000);
        (res, cpu.tstates - t0)
    };

    let calc = |k: u8| -> u8 {
        let a = k.wrapping_add(1);
        let b = (k.wrapping_mul(2)).wrapping_mul(3);
        let c = (k.wrapping_mul(3)) ^ 0x55;
        a ^ b ^ c
    };
    let expected = calc(0).wrapping_add(calc(1)).wrapping_add(calc(19));

    let (res_main, ts_main) = run(&out_main);
    let (res_sh, ts_sh) = run(&out_sh);
    assert_eq!(res_main, expected, "main wrong result:\n{asm_main}");
    assert_eq!(res_sh, expected, "shadow wrong result:\n{asm_sh}");
    // Main-bank VMIR (Step 4) already holds all 4 pointers in {HL, DE, IX, IY} with 0B RAM frame;
    // shadow-bank VMIR still beats it on BOTH code size (no push/pop IX/IY + (ix+0)/(iy+0) prefix
    // overhead) and runtime T-states!
    assert_eq!(
        frame_main, 0,
        "main-bank VMIR four-stream frame ({frame_main}B) should achieve 0B RAM spills\nmain:\n{asm_main}"
    );
    assert_eq!(
        frame_sh, 0,
        "shadow four-stream frame ({frame_sh}B) should achieve 0B RAM spills\nshadow:\n{asm_sh}"
    );
    assert!(
        out_sh.resident_bin.len() < out_main.resident_bin.len(),
        "shadow four-stream code ({}B) must be smaller than main ({}B)\nmain:\n{asm_main}\nshadow:\n{asm_sh}",
        out_sh.resident_bin.len(),
        out_main.resident_bin.len()
    );
    assert!(
        ts_sh < ts_main,
        "shadow four-stream must run faster ({ts_sh}T vs {ts_main}T)\nmain:\n{asm_main}\nshadow:\n{asm_sh}"
    );
}

#[test]
fn aun_vmir_shadow_five_streams_shrinks_frame_vs_main_vmir_on_z80_vm() {
    // 5 simultaneous 16-bit stream pointers exceed main-bank capacity ({HL, DE, IX, IY} when `B`
    // holds the `djnz` counter and `C` holds the accumulator temp), so `--no-shadow-regs` must
    // spill while shadow registers keep all 5 streams in registers with 0B RAM frame.
    let body = r#"
        static mut A_BUF: [u8; 64] = [0; 64];
        static mut B_BUF: [u8; 64] = [0; 64];
        static mut C_BUF: [u8; 64] = [0; 64];
        static mut D_BUF: [u8; 64] = [0; 64];
        static mut OUT_BUF: [u8; 64] = [0; 64];

        #[inline(never)]
        pub fn mix_five_streams(n: u8) {
            let mut pa: u16 = 0u16;
            let mut pb: u16 = 0u16;
            let mut pc: u16 = 0u16;
            let mut pd: u16 = 0u16;
            let mut po: u16 = 0u16;
            for _i in 0u8..n {
                let v = A_BUF[pa] ^ B_BUF[pb] ^ C_BUF[pc] ^ D_BUF[pd];
                OUT_BUF[po] = v;
                pa = pa +% 1u16;
                pb = pb +% 2u16;
                pc = pc +% 3u16;
                pd = pd +% 1u16;
                po = po +% 1u16;
            }
        }

        pub fn main() -> u8 {
            for i in 0u8..64u8 {
                A_BUF[i] = i +% 1u8;
                B_BUF[i] = i *% 3u8;
                C_BUF[i] = i ^ 0x55u8;
                D_BUF[i] = i +% 7u8;
            }
            mix_five_streams(16u8);
            OUT_BUF[0] +% OUT_BUF[1] +% OUT_BUF[15]
        }
    "#;
    let src_main = format!(
        "target pc88 : z80 {{ space MainRam @ 0x0100..0x7FFF; stack MainStack @ 0xF000..0xF0FF; }}\n{body}"
    );
    let src_sh = format!(
        "target pc88 : z80 {{ space MainRam @ 0x0100..0x7FFF; stack MainStack @ 0xF000..0xF0FF; allow_regs(AF', BC', DE', HL'); }}\n{body}"
    );

    let prog_main = aun_front::compile_str(0, &src_main).expect("front main 5-stream");
    let prog_sh = aun_front::compile_str(0, &src_sh).expect("front shadow 5-stream");
    let opts = CompileOptions {
        code_origin: 0x0100,
        ram_base: 0x8000,
        ..CompileOptions::release()
    };
    let out_main = aun_z80::compile_z80_with_options(
        &prog_main,
        &[],
        CompileOptions {
            no_shadow_regs: true,
            ..opts.clone()
        },
    )
    .expect("main 5-stream");
    let out_sh = aun_z80::compile_z80_with_options(&prog_sh, &[], opts).expect("shadow 5-stream");

    let asm_main = extract_fn_asm(&out_main.asm_listing, "mix_five_streams");
    let asm_sh = extract_fn_asm(&out_sh.asm_listing, "mix_five_streams");
    assert!(
        !asm_main.contains("exx"),
        "non-shadow must not emit exx:\n{asm_main}"
    );
    assert!(
        asm_sh.contains("exx"),
        "shadow 5-stream must use shadow regs:\n{asm_sh}"
    );

    let frame_main = out_main
        .fn_frames
        .iter()
        .find(|f| f.name == "mix_five_streams")
        .map(|f| f.locals_size + f.scratch_size)
        .unwrap_or(0);
    let frame_sh = out_sh
        .fn_frames
        .iter()
        .find(|f| f.name == "mix_five_streams")
        .map(|f| f.locals_size + f.scratch_size)
        .unwrap_or(0);

    let run = |out: &aun_z80::LinkOutput| -> (u8, u64) {
        let mut cpu = Z80::new();
        let mut hal = MockHal::default();
        cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
            .copy_from_slice(&out.resident_bin);
        cpu.call(&mut hal, out.code_origin, 0, 500_000);
        let res = cpu.a;
        let t0 = cpu.tstates;
        cpu.a = 16;
        cpu.call(&mut hal, out.symbols["mix_five_streams"], 0, 500_000);
        (res, cpu.tstates - t0)
    };
    let calc = |k: u8| -> u8 {
        let a = k.wrapping_add(1);
        let b = (k.wrapping_mul(2)).wrapping_mul(3);
        let c = (k.wrapping_mul(3)) ^ 0x55;
        let d = k.wrapping_add(7);
        a ^ b ^ c ^ d
    };
    let expected = calc(0).wrapping_add(calc(1)).wrapping_add(calc(15));
    let (res_main, ts_main) = run(&out_main);
    let (res_sh, ts_sh) = run(&out_sh);
    assert_eq!(
        res_main, expected,
        "main 5-stream wrong result:\n{asm_main}"
    );
    assert_eq!(res_sh, expected, "shadow 5-stream wrong result:\n{asm_sh}");
    assert!(
        frame_sh < frame_main,
        "shadow 5-stream frame ({frame_sh}B) must shrink vs main ({frame_main}B)\nmain:\n{asm_main}\nshadow:\n{asm_sh}"
    );
    assert!(
        ts_sh < ts_main,
        "shadow 5-stream must run faster ({ts_sh}T vs {ts_main}T)\nmain:\n{asm_main}\nshadow:\n{asm_sh}"
    );
}

#[test]
fn aun_vmir_state_dispatch_canonical_param_slots_on_z80_vm() {
    // Regression test: VMIR-lowered multi-state `StateDispatch` methods MUST read their memory
    // parameters from Uchiguri's authoritative `layout.slot_addrs` (canonical shared param slots),
    // not `locals_base + rel_off`, in both shadow-enabled and `--no-shadow-regs` builds!
    let src = r#"
        static mut LAST_TAG: u8 = 0u8;
        static mut LAST_VAL: u16 = 0u16;

        #[dispatch(patchable)]
        machine Mode {
            state Alpha { bias: u8 };
            state Beta { bias: u8 };

            transitions {
                Alpha -> Beta;
                Beta -> Alpha;
            }

            on Alpha {
                #[allow_regs(BC', DE', HL')]
                fn apply(&mut self, tag: u8, base: u16) -> u16 {
                    LAST_TAG = tag;
                    LAST_VAL = base;
                    let mut acc: u16 = base;
                    let mut i: u8 = 0u8;
                    while i < 4u8 {
                        acc = acc +% (tag as u16) +% (self.bias as u16);
                        i = i +% 1u8;
                    }
                    acc
                }
            }

            on Beta {
                #[allow_regs(BC', DE', HL')]
                fn apply(&mut self, tag: u8, base: u16) -> u16 {
                    LAST_TAG = tag;
                    LAST_VAL = base;
                    let mut acc: u16 = base;
                    let mut i: u8 = 0u8;
                    while i < 3u8 {
                        acc = acc +% ((tag as u16) << 1u16) +% (self.bias as u16);
                        i = i +% 1u8;
                    }
                    acc
                }
            }
        }

        static mut G_MODE: Mode;

        pub fn main() -> u16 {
            G_MODE = Mode::new();
            G_MODE.transit(Alpha { bias: 2u8 });
            let r0: u16 = G_MODE.apply(5u8, 0x1000u16);
            if LAST_TAG != 5u8 || LAST_VAL != 0x1000u16 || r0 != 0x101Cu16 {
                return 1u16;
            }
            G_MODE.transit(Beta { bias: 3u8 });
            let r1: u16 = G_MODE.apply(6u8, 0x2000u16);
            if LAST_TAG != 6u8 || LAST_VAL != 0x2000u16 || r1 != 0x202Du16 {
                return 2u16;
            }
            0u16
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front state dispatch vmir");
    for no_shadow_regs in [false, true] {
        let out = aun_z80::compile_z80_with_options(
            &prog,
            &[],
            CompileOptions {
                no_shadow_regs,
                ..CompileOptions::release()
            },
        )
        .expect("compile state dispatch vmir");
        let mut cpu = Z80::new();
        let mut hal = MockHal::default();
        cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
            .copy_from_slice(&out.resident_bin);
        cpu.call(&mut hal, out.symbols["main"], 0, 500_000);
        assert_eq!(
            cpu.hl(),
            0,
            "state dispatch canonical param slot failed (no_shadow_regs={no_shadow_regs}) at check {}:\n{}",
            cpu.hl(),
            out.asm_listing
        );
    }
}

#[test]
fn aun_vmir_shadow_interprocedural_call_tree_preserves_caller_shadow_on_z80_vm() {
    // Bottom-up 16-bit WPO-IPRA: `leaf_mix` touches only main registers (`AF/BC/DE/HL`),
    // so `caller_loop` can keep its high-pressure live values in shadow registers (`BC'/DE'/HL'`)
    // straight across `call leaf_mix` with zero RAM reloads!
    let src = r#"
        target pc88 : z80 {
            space MainRam @ 0x0100..0x7FFF;
            stack MainStack @ 0xF000..0xF0FF;
            allow_regs(AF', BC', DE', HL');
        }
        static mut IN: [u8; 8] = [2u8, 3, 5, 7, 11, 13, 17, 19];

        #[inline(never)]
        fn leaf_mix(x: u8, y: u8) -> u8 {
            // Touch `IN[0]` so LICM/sinking cannot re-load `IN[0..7]` inside the caller's loop;
            // `leaf_mix` still touches ONLY main registers (zero shadow regs!).
            let old = IN[0];
            IN[0] = old;
            (x ^ y) +% 1u8
        }

        #[inline(never)]
        pub fn caller_loop(iters: u8) -> u8 {
            let a0: u8 = IN[0] +% iters;
            let a1: u8 = IN[1] +% iters;
            let a2: u8 = IN[2] +% iters;
            let a3: u8 = IN[3] +% iters;
            let a4: u8 = IN[4] +% iters;
            let a5: u8 = IN[5] +% iters;
            let a6: u8 = IN[6] +% iters;
            let a7: u8 = IN[7] +% iters;
            let mut acc: u8 = 0u8;
            let mut i: u8 = iters;
            while i > 0u8 {
                acc = leaf_mix(acc, a0);
                acc = acc +% a1 +% a2 +% a3 +% a4 +% a5 +% a6 +% a7;
                i = i -% 1u8;
            }
            acc
        }

        pub fn main() -> u8 {
            caller_loop(10u8)
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front");
    let out =
        aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release()).expect("z80");

    let caller_asm = extract_fn_asm(&out.asm_listing, "caller_loop");
    assert!(
        caller_asm.contains("exx"),
        "caller_loop should keep live loop values in shadow regs across call leaf_mix:\n{caller_asm}"
    );
    assert!(
        caller_asm.contains("call leaf_mix"),
        "caller_loop must still invoke leaf_mix:\n{caller_asm}"
    );
    let caller_frame = out
        .fn_frames
        .iter()
        .find(|f| f.name == "caller_loop")
        .map(|f| f.locals_size + f.scratch_size)
        .unwrap_or(0);
    assert!(
        caller_frame <= 4,
        "16-bit WPO-IPRA should keep caller_loop frame tiny ({caller_frame}B) across leaf_mix:\n{caller_asm}"
    );

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.code_origin, 0, 200_000);

    let mut expected: u8 = 0;
    let a0 = 2u8.wrapping_add(10);
    let rest: u8 = [3u8, 5, 7, 11, 13, 17, 19]
        .iter()
        .fold(0u8, |s, &x| s.wrapping_add(x.wrapping_add(10)));
    for _ in 0..10 {
        expected = (expected ^ a0).wrapping_add(1).wrapping_add(rest);
    }
    assert_eq!(
        cpu.a, expected,
        "interprocedural shadow call-tree wrong result:\n{caller_asm}"
    );
}

#[test]
fn aun_vmir_struct_fields_bit_set_res_signed_cmp_and_port_io_on_z80_vm() {
    // Exercises expanded VMIR isel coverage end-to-end on Z80 VM:
    // - `&mut State` struct fields via `(ix+d)` / `(iy+d)` (1B and 2B fields)
    // - 8-bit `Bit` fused branch (`(flags & 0x08) != 0`), `Set` (`| 0x04`), `Res` (`& !0x01`)
    // - Signed `i8` `< 0` (`bit 7`) and general `i8` `<` comparisons
    // - `u16` right shift (`>> 2`) and power-of-2 multiply (`* 4`)
    // - Constant port `out` (`0xF1` recorded in `MockHal::last_tb`)
    let src = r#"
        target pc88 : z80 {
            space MainRam @ 0x0100..0x7FFF;
            stack MainStack @ 0xF000..0xF0FF;
            allow_regs(AF', BC', DE', HL');
        }
        struct State {
            flags: u8,
            delta: i8,
            limit: i8,
            accum: u16,
        }
        static mut S: State = State { flags: 0x09u8, delta: -5i8, limit: -2i8, accum: 12u16 };
        static mut K: [u8; 8] = [1u8, 2, 3, 4, 5, 6, 7, 8];

        #[inline(never)]
        pub fn step_state(st: &mut State, iters: u8) -> u8 {
            let k0: u8 = K[0];
            let k1: u8 = K[1];
            let k2: u8 = K[2];
            let k3: u8 = K[3];
            let k4: u8 = K[4];
            let k5: u8 = K[5];
            let k6: u8 = K[6];
            let k7: u8 = K[7];
            let mut sum: u8 = 0u8;
            let mut i: u8 = iters;
            while i > 0u8 {
                sum = sum +% k0 +% k1 +% k2 +% k3 +% k4 +% k5 +% k6 +% k7;
                i = i -% 1u8;
            }
            if (st.flags & 0x08u8) != 0u8 {
                st.flags = (st.flags | 0x04u8) & 0xFEu8;
            }
            if st.delta < 0i8 {
                sum = sum +% 10u8;
            }
            if st.delta < st.limit {
                let w: u16 = ((st.accum *% 4u16) >> 2u16) +% 3u16;
                st.accum = w;
                sum = sum +% (w as u8);
            }
            unsafe {
                io_out(0xF1u8, st.flags);
            }
            sum
        }

        pub fn main() -> u8 {
            step_state(&mut S, 2u8)
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front");
    let out =
        aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release()).expect("z80");

    let fn_asm = extract_fn_asm(&out.asm_listing, "step_state");
    assert!(
        fn_asm.contains("exx"),
        "step_state must compile via VMIR shadow path:\n{fn_asm}"
    );
    assert!(
        ["(ix +", "(iy +", "(hl)"]
            .iter()
            .any(|m| fn_asm.contains(m)),
        "step_state should access struct fields through its pointer:\n{fn_asm}"
    );
    assert!(
        fn_asm.contains("bit 3,") && fn_asm.contains("bit 7,"),
        "step_state should fuse bit tests into `bit 3` and signed `< 0` into `bit 7`:\n{fn_asm}"
    );
    assert!(
        fn_asm.contains("set 2,") && fn_asm.contains("res 0,"),
        "step_state should lower single-bit or/and to `set`/`res`:\n{fn_asm}"
    );
    assert!(
        fn_asm.contains("out (0xF1), a") || fn_asm.contains("out (241), a"),
        "step_state should lower constant port_out:\n{fn_asm}"
    );

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.code_origin, 0, 200_000);

    // sum = 2*(1..=8=36) + 10 (delta < 0) + ((12*4 >> 2) + 3 = 15) = 72 + 10 + 15 = 97.
    // flags = (0x09 | 0x04) & 0xFE = 0x0C.
    assert_eq!(cpu.a, 97, "step_state wrong sum:\n{fn_asm}");
    assert_eq!(hal.last_tb, 0x0C, "port_out(0xF1) wrong flags:\n{fn_asm}");
}

#[test]
fn issue979_normal_isr_prunes_unused_main_register_saves_on_z80_vm() {
    // A minimal VSync ISR touching only `HL` (16-bit volatile tick increment) and `AF`
    // (port_out rearm) must save ONLY `AF` and `HL` (dropping `BC`, `DE`, `IX`, `IY`),
    // while preserving ALL 6 main and ALL 4 shadow registers on the Z80 VM.
    let src = r#"
        target pc88 : z80 {
            space MainRam @ 0x0100..0x7FFF;
            stack MainStack @ 0xF000..0xF0FF;
            interrupt_controller Ic { source Vrtc @ im2(0xF302) {} }
        }
        #[owned_by(Vrtc)]
        volatile static mut TICK: u16 = 0u16;
        #[owned_by(Vrtc)]
        static mut IRQ_LVL: u8 = 0x5Au8;

        #[interrupt(Vrtc)]
        fn vrtc_isr() {
            TICK = TICK +% 1u16;
            unsafe {
                io_out(0xF1u8, IRQ_LVL);
            }
        }

        pub fn main() -> u8 { 0u8 }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front #979");
    let out =
        aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release()).expect("z80 #979");

    let isr_asm = extract_fn_asm(&out.asm_listing, "vrtc_isr");
    assert!(
        isr_asm.contains("push af") && isr_asm.contains("push hl"),
        "vrtc_isr must save touched AF and HL:\n{isr_asm}"
    );
    assert!(
        !isr_asm.contains("push bc")
            && !isr_asm.contains("push de")
            && !isr_asm.contains("push ix")
            && !isr_asm.contains("push iy"),
        "vrtc_isr must prune untouched BC/DE/IX/IY saves (#979):\n{isr_asm}"
    );

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.code_origin, 0, 100_000);

    cpu.a = 0x11;
    cpu.f = 0x22;
    cpu.set_bc(0x3344);
    cpu.set_de(0x5566);
    cpu.set_hl(0x7788);
    cpu.ix = 0x99AA;
    cpu.iy = 0xBBCC;
    cpu.a_alt = 0xA1;
    cpu.f_alt = 0x55;
    cpu.b_alt = 0xB2;
    cpu.c_alt = 0xC3;
    cpu.d_alt = 0xD4;
    cpu.e_alt = 0xE5;
    cpu.h_alt = 0xF6;
    cpu.l_alt = 0x07;

    cpu.call(&mut hal, out.symbols["vrtc_isr"], 0x7788, 100_000);

    assert_eq!((cpu.a, cpu.f), (0x11, 0x22), "main AF preserved");
    assert_eq!(cpu.bc(), 0x3344, "main BC preserved");
    assert_eq!(cpu.de(), 0x5566, "main DE preserved");
    assert_eq!(cpu.hl(), 0x7788, "main HL preserved");
    assert_eq!((cpu.ix, cpu.iy), (0x99AA, 0xBBCC), "IX/IY preserved");
    assert_eq!((cpu.a_alt, cpu.f_alt), (0xA1, 0x55), "shadow AF' preserved");
    assert_eq!((cpu.b_alt, cpu.c_alt), (0xB2, 0xC3), "shadow BC' preserved");
    assert_eq!((cpu.d_alt, cpu.e_alt), (0xD4, 0xE5), "shadow DE' preserved");
    assert_eq!((cpu.h_alt, cpu.l_alt), (0xF6, 0x07), "shadow HL' preserved");
    assert_eq!(hal.last_tb, 0x5A, "IRQ_LVL written to port 0xF1");
    let tick_addr = out.globals.iter().find(|g| g.name == "TICK").unwrap().addr as usize;
    let tick = u16::from_le_bytes([cpu.ram[tick_addr], cpu.ram[tick_addr + 1]]);
    assert_eq!(tick, 1, "TICK must increment to 1:\n{isr_asm}");
}

#[test]
fn issue990_default_on_adopts_ix_iy_hot_loop_and_beats_legacy_on_z80_vm() {
    // Issue #990: default-ON shadow regs (NO explicit `allow_regs` anywhere) must NOT
    // blanket-skip functions that use `IX`/`IY` struct-field accesses, and must beat
    // `--no-shadow-regs` on T-states without bloating code size on the Z80 VM.
    let src = r#"
        target pc88 : z80 {
            space MainRam @ 0x0100..0x7FFF;
            stack MainStack @ 0xF000..0xF0FF;
        }
        struct Actor {
            x: u8,
            y: u8,
            vx: u8,
            vy: u8,
            hp: u8,
            flags: u8,
        }
        static mut ACTORS: [Actor; 6] = [
            Actor { x: 1u8, y: 2u8, vx: 3u8, vy: 4u8, hp: 5u8, flags: 1u8 },
            Actor { x: 6u8, y: 7u8, vx: 8u8, vy: 9u8, hp: 10u8, flags: 2u8 },
            Actor { x: 11u8, y: 12u8, vx: 13u8, vy: 14u8, hp: 15u8, flags: 3u8 },
            Actor { x: 16u8, y: 17u8, vx: 18u8, vy: 19u8, hp: 20u8, flags: 4u8 },
            Actor { x: 21u8, y: 22u8, vx: 23u8, vy: 24u8, hp: 25u8, flags: 5u8 },
            Actor { x: 26u8, y: 27u8, vx: 28u8, vy: 29u8, hp: 30u8, flags: 6u8 },
        ];
        static mut MASK_LUT: [u8; 6] = [0x11u8, 0x22, 0x33, 0x44, 0x55, 0x66];

        #[inline(never)]
        pub fn step_actors(a: &mut Actor, n: u8, bias: u8) -> u8 {
            let k0: u8 = MASK_LUT[0] +% bias;
            let k1: u8 = MASK_LUT[1] +% bias;
            let k2: u8 = MASK_LUT[2] +% bias;
            let k3: u8 = MASK_LUT[3] +% bias;
            let k4: u8 = MASK_LUT[4] +% bias;
            let k5: u8 = MASK_LUT[5] +% bias;
            let mut acc: u8 = 0u8;
            let mut i: u8 = n;
            while i > 0u8 {
                a.x = a.x +% a.vx +% k0;
                a.y = a.y +% a.vy +% k1;
                a.hp = a.hp ^ k2;
                a.flags = a.flags +% k3;
                acc = acc +% a.x +% a.y +% a.hp +% a.flags +% k4 +% k5;
                i = i -% 1u8;
            }
            acc
        }

        pub fn main() -> u8 {
            step_actors(&mut ACTORS[0], 8u8, 3u8)
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front #990 default-on ix");
    let opts_def = CompileOptions {
        code_origin: 0x0100,
        ram_base: 0x8000,
        ..CompileOptions::release()
    };
    let opts_no_sh = CompileOptions {
        no_shadow_regs: true,
        ..opts_def.clone()
    };
    let out_def = aun_z80::compile_z80_with_options(&prog, &[], opts_def).expect("default-on");
    let out_no = aun_z80::compile_z80_with_options(&prog, &[], opts_no_sh).expect("no-shadow");

    let asm_def = extract_fn_asm(&out_def.asm_listing, "step_actors");
    let asm_no = extract_fn_asm(&out_no.asm_listing, "step_actors");
    assert!(
        !asm_no.contains("exx"),
        "--no-shadow-regs must not emit exx:\n{asm_no}"
    );
    assert!(
        asm_def.contains("exx"),
        "default-ON shadow regs must adopt IX/IY hot loop `step_actors` (#990):\n{asm_def}"
    );
    assert!(
        !asm_def.contains("_tr_"),
        "step_actors must not emit Alt-bank djnz trampolines:\n{asm_def}"
    );

    let run = |out: &aun_z80::LinkOutput| -> (u8, u64) {
        let mut cpu = Z80::new();
        let mut hal = MockHal::default();
        cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
            .copy_from_slice(&out.resident_bin);
        let t0 = cpu.tstates;
        cpu.call(&mut hal, out.code_origin, 0, 500_000);
        (cpu.a, cpu.tstates - t0)
    };
    let (res_no, ts_no) = run(&out_no);
    let (res_def, ts_def) = run(&out_def);
    assert_eq!(
        res_def, res_no,
        "default-ON must match --no-shadow-regs result:\n{asm_def}"
    );
    assert!(
        ts_def < ts_no,
        "default-ON IX loop must run faster than --no-shadow-regs ({ts_def}T vs {ts_no}T)\nno-shadow:\n{asm_no}\ndefault-on:\n{asm_def}"
    );
}

#[test]
fn issue990_target_allow_regs_does_not_bloat_blitter_or_size_goal_on_z80_vm() {
    // Issue #990 Cases A & B + OptGoal::Size:
    // `target { allow_regs(AF', BC', DE', HL'); }` must NEVER blindly force VMIR when Legacy
    // is smaller/better (sp_xor8-like blitter, restore_reticles-like helper loop, or #[opt(size)]).
    let body = r#"
        static mut VRAM: [u8; 640] = [0u8; 640];
        static mut GLYPH: [u8; 8] = [0x18u8, 0x3C, 0x7E, 0xFF, 0xFF, 0x7E, 0x3C, 0x18];
        static mut RETICLES: [u8; 4] = [1u8, 0u8, 1u8, 1u8];
        static mut RESTORED: u8 = 0u8;

        #[inline(never)]
        pub fn sp_xor8_like(base: u16) {
            let mut off: u16 = base;
            for row in 0u8..8u8 {
                let g: u8 = GLYPH[row];
                VRAM[off] = VRAM[off] ^ g;
                off = off +% 80u16;
            }
        }

        #[inline(never)]
        fn restore_one(idx: u8) {
            if RETICLES[idx] != 0u8 {
                RESTORED = RESTORED +% idx +% 1u8;
                RETICLES[idx] = 0u8;
            }
        }

        #[inline(never)]
        pub fn restore_all_like() {
            for i in 0u8..4u8 {
                restore_one(i);
            }
        }

        #[inline(never)]
        pub fn size_guarded_mix(n: u8) -> u8 {
            let mut s: u8 = 0u8;
            let mut i: u8 = n;
            while i > 0u8 {
                s = s +% GLYPH[i & 7u8] ^ (i +% 3u8);
                i = i -% 1u8;
            }
            s
        }

        pub fn main() -> u8 {
            sp_xor8_like(3u16);
            restore_all_like();
            VRAM[3] ^ VRAM[243] ^ RESTORED ^ size_guarded_mix(12u8)
        }
    "#;
    let src_allow = format!(
        "target pc88 : z80 {{ space MainRam @ 0x0100..0x7FFF; stack MainStack @ 0xF000..0xF0FF; allow_regs(AF', BC', DE', HL'); }}\n{body}"
    );
    let src_plain = format!(
        "target pc88 : z80 {{ space MainRam @ 0x0100..0x7FFF; stack MainStack @ 0xF000..0xF0FF; }}\n{body}"
    );
    let prog_allow = aun_front::compile_str(0, &src_allow).expect("front allow");
    let prog_plain = aun_front::compile_str(0, &src_plain).expect("front plain");
    let opts = CompileOptions {
        code_origin: 0x0100,
        ram_base: 0x8000,
        ..CompileOptions::release()
    };
    let out_allow =
        aun_z80::compile_z80_with_options(&prog_allow, &[], opts.clone()).expect("allow");
    let out_no = aun_z80::compile_z80_with_options(
        &prog_plain,
        &[],
        CompileOptions {
            no_shadow_regs: true,
            ..opts.clone()
        },
    )
    .expect("no-shadow");

    // Resident code binary must NOT bloat wildly under target-level allow_regs!
    assert!(
        out_allow.resident_bin.len() <= out_no.resident_bin.len() + 4,
        "target allow_regs bloated resident binary ({}B vs {}B)\nallow:\n{}\nno-shadow:\n{}",
        out_allow.resident_bin.len(),
        out_no.resident_bin.len(),
        out_allow.asm_listing,
        out_no.asm_listing
    );

    // Under OptGoal::Size, target-level allow_regs must guarantee ZERO code-size bloat!
    let mut prog_allow_sz = prog_allow.clone();
    prog_allow_sz.opt_goal = aun_ir::OptGoal::Size;
    let mut prog_plain_sz = prog_plain.clone();
    prog_plain_sz.opt_goal = aun_ir::OptGoal::Size;
    let out_allow_sz =
        aun_z80::compile_z80_with_options(&prog_allow_sz, &[], opts.clone()).expect("allow size");
    let out_no_sz = aun_z80::compile_z80_with_options(
        &prog_plain_sz,
        &[],
        CompileOptions {
            no_shadow_regs: true,
            ..opts
        },
    )
    .expect("no-shadow size");
    assert!(
        out_allow_sz.resident_bin.len() <= out_no_sz.resident_bin.len(),
        "OptGoal::Size target allow_regs must have ZERO byte bloat ({}B vs {}B)\nallow:\n{}\nno-shadow:\n{}",
        out_allow_sz.resident_bin.len(),
        out_no_sz.resident_bin.len(),
        out_allow_sz.asm_listing,
        out_no_sz.asm_listing
    );

    let run = |out: &aun_z80::LinkOutput| -> u8 {
        let mut cpu = Z80::new();
        let mut hal = MockHal::default();
        cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
            .copy_from_slice(&out.resident_bin);
        cpu.call(&mut hal, out.code_origin, 0, 500_000);
        cpu.a
    };
    let expected = run(&out_no);
    assert_eq!(run(&out_allow), expected);
    assert_eq!(run(&out_allow_sz), expected);
    assert_eq!(run(&out_no_sz), expected);
}

#[test]
fn issue990_vmir_executes_ix_in_reg_switch_mem_params_extern_memcpy_and_asm_on_z80_vm() {
    // End-to-end Z80 VM verification of all expanded VMIR isel constructs (Step 3 of #990):
    // - `ix_in_reg` struct pointer + callee-saved `IX` preservation across calls
    // - `Terminator::Switch` (`match` with 4 arms)
    // - 5-argument call with memory-passed arguments
    // - `MemSet` / `MemCopy` (`ldir`)
    // - `InlineAsm` (`nop`)
    // - 16-bit materialized comparisons (`<`, `==`, `!=`)
    let src = r#"
        target pc88 : z80 {
            space MainRam @ 0x0100..0x7FFF;
            stack MainStack @ 0xF000..0xF0FF;
        }
        struct Rec {
            tag: u8,
            a: u16,
            b: u16,
        }
        static mut SRC: [u8; 4] = [10u8, 20u8, 30u8, 40u8];
        static mut DST: [u8; 4] = [0u8; 4];
        static mut K: [u8; 6] = [1u8, 2u8, 3u8, 4u8, 5u8, 6u8];
        static mut R: Rec = Rec { tag: 2u8, a: 300u16, b: 500u16 };

        #[inline(never)]
        pub fn sum6(a: u8, b: u8, c: u8, d: u8, e: u8, f: u8) -> u8 {
            a +% b +% c +% d +% e +% f
        }

        #[inline(never)]
        #[allow_regs(AF', BC', DE', HL')]
        pub fn run_all(r: &mut Rec, n: u8) -> u8 {
            let k0: u8 = K[0] +% n;
            let k1: u8 = K[1] +% n;
            let k2: u8 = K[2] +% n;
            let k3: u8 = K[3] +% n;
            let k4: u8 = K[4] +% n;
            let k5: u8 = K[5] +% n;
            let is_lt: bool = r.a < r.b;
            let is_eq: bool = r.a == 300u16;
            let mut acc: u8 = if is_lt && is_eq { 7u8 } else { 0u8 };
            let mut i: u8 = n;
            while i > 0u8 {
                let step: u8 = match r.tag {
                    0u8 => k0,
                    1u8 => k1,
                    2u8 => sum6(k0, k1, k2, k3, k4, k5),
                    _ => k5,
                };
                acc = acc +% step +% k0 +% k1 +% k2 +% k3 +% k4 +% k5;
                i = i -% 1u8;
            }
            DST = SRC;
            unsafe {
                asm!("nop", clobbers());
            }
            acc +% DST[0] +% DST[3]
        }

        pub fn main() -> u8 {
            run_all(&mut R, 3u8)
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front #990 isel e2e");
    let opts = CompileOptions {
        code_origin: 0x0100,
        ram_base: 0x8000,
        ..CompileOptions::release()
    };
    let out_vmir = aun_z80::compile_z80_with_options(&prog, &[], opts.clone()).expect("vmir");
    let out_no = aun_z80::compile_z80_with_options(
        &prog,
        &[],
        CompileOptions {
            no_shadow_regs: true,
            ..opts
        },
    )
    .expect("no-shadow");

    let run = |out: &aun_z80::LinkOutput| -> (u8, u16) {
        let mut cpu = Z80::new();
        let mut hal = MockHal::default();
        cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
            .copy_from_slice(&out.resident_bin);
        cpu.ix = 0xCAFE;
        cpu.call(&mut hal, out.code_origin, 0, 500_000);
        (cpu.a, cpu.ix)
    };
    let (res_no, _) = run(&out_no);
    let (res_vmir, ix_after) = run(&out_vmir);
    let run_all_asm = extract_fn_asm(&out_vmir.asm_listing, "run_all");
    assert!(
        run_all_asm.contains("exx"),
        "run_all must compile via VMIR shadow path:\n{run_all_asm}"
    );
    // k0..k5 = 4,5,6,7,8,9 (sum=39); sum6 = 39; 3 * (39 + 39) = 234; + 7 (lt && eq) + 10 + 40 = 35 (mod 256).
    let expected: u8 = 7u8
        .wrapping_add(3u8.wrapping_mul(39u8.wrapping_add(39u8)))
        .wrapping_add(10u8)
        .wrapping_add(40u8);
    assert_eq!(res_no, expected, "legacy baseline wrong");
    assert_eq!(
        res_vmir, expected,
        "VMIR run_all wrong result:\n{run_all_asm}"
    );
    assert_eq!(
        ix_after, 0xCAFE,
        "callee-saved IX must be preserved across VMIR run_all:\n{run_all_asm}"
    );
}

#[test]
fn issue994_release_saturating_ops_do_not_wrap_under_vmir_on_z80_vm() {
    // Issue #994: in `--release` (`check_overflow == false`), Z80 keeps `ArithMode::Saturating`
    // in MIR (`has_native_saturating = true`). VMIR isel must NEVER compile `+|`, `-|`, `*|`,
    // `<<|`, unary `-|`, or saturating countdowns as wrapping arithmetic.
    let src = r#"
        target pc88 : z80 {
            space MainRam @ 0x0100..0x7FFF;
            stack MainStack @ 0xF000..0xF0FF;
        }

        static mut TMR8: u8 = 0u8;
        static mut TMR16: u16 = 0u16;
        static mut VOL: u8 = 250u8;

        #[inline(never)]
        #[allow_regs(AF', BC', DE', HL')]
        fn tick_timers() -> u8 {
            TMR8 = TMR8 -| 1u8;
            TMR16 = TMR16 -| 1u16;
            VOL = VOL +| 20u8;
            TMR8
        }

        #[inline(never)]
        #[allow_regs(AF', BC', DE', HL')]
        fn sat_u8_ops(a: u8, b: u8) -> u8 {
            let s1: u8 = a -| b;         // 0 -| 20 = 0
            let s2: u8 = 250u8 +| b;     // 250 +| 20 = 255
            let s3: u8 = 20u8 *| b;      // 20 *| 20 = 255
            if s1 == 0u8 && s2 == 255u8 && s3 == 255u8 { 1u8 } else { 0u8 }
        }

        #[inline(never)]
        #[allow_regs(AF', BC', DE', HL')]
        fn sat_u16_ops(a: u16, b: u16) -> u8 {
            let s1: u16 = a -| b;        // 0 -| 10 = 0
            let s2: u16 = 65530u16 +| b; // 65530 +| 10 = 65535
            let s3: u16 = 10000u16 *| b; // 10000 *| 10 = 65535
            if s1 == 0u16 && s2 == 65535u16 && s3 == 65535u16 { 1u8 } else { 0u8 }
        }

        #[inline(never)]
        #[allow_regs(AF', BC', DE', HL')]
        fn sat_signed_ops(x8: i8, x16: i16) -> u8 {
            let d8: i8 = x8 -| 10i8;          // -128 -| 10 = -128
            let a8: i8 = 120i8 +| 20i8;       // 127
            let m8: i8 = 40i8 *| 10i8;        // 127
            let d16: i16 = x16 -| 10i16;      // -32768 -| 10 = -32768
            let a16: i16 = 32760i16 +| 20i16; // 32767
            if d8 == (-127i8 -% 1i8)
                && a8 == 127i8
                && m8 == 127i8
                && d16 == (-32767i16 -% 1i16)
                && a16 == 32767i16
            {
                1u8
            } else {
                0u8
            }
        }

        #[inline(never)]
        #[allow_regs(AF', BC', DE', HL')]
        fn sat_countdown_sum(n: u8) -> u8 {
            let mut rem: u8 = n;
            let mut iters: u8 = 0u8;
            while iters < 4u8 {
                rem = rem -| 1u8;
                iters = iters +% 1u8;
            }
            rem
        }

        pub fn main() -> u8 {
            let t = tick_timers();
            if t != 0u8 || TMR8 != 0u8 || TMR16 != 0u16 || VOL != 255u8 { return 1u8; }
            if sat_u8_ops(0u8, 20u8) != 1u8 { return 2u8; }
            if sat_u16_ops(0u16, 10u16) != 1u8 { return 3u8; }
            if sat_signed_ops(-127i8 -% 1i8, -32767i16 -% 1i16) != 1u8 { return 4u8; }
            if sat_countdown_sum(2u8) != 0u8 { return 5u8; }
            0u8
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front #994");
    let opts_def = CompileOptions {
        code_origin: 0x0100,
        ram_base: 0x8000,
        ..CompileOptions::release()
    };
    let opts_no = CompileOptions {
        no_shadow_regs: true,
        ..opts_def.clone()
    };
    let out_def = aun_z80::compile_z80_with_options(&prog, &[], opts_def).expect("release def");
    let out_no = aun_z80::compile_z80_with_options(&prog, &[], opts_no).expect("release no-sh");

    for (tag, out) in [("default-ON", &out_def), ("--no-shadow-regs", &out_no)] {
        let mut cpu = Z80::new();
        let mut hal = MockHal::default();
        cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
            .copy_from_slice(&out.resident_bin);
        cpu.call(&mut hal, out.code_origin, 0, 500_000);
        assert_eq!(
            cpu.a, 0,
            "#994 saturating ops failed under {tag} (code={}):\n{}",
            cpu.a, out.asm_listing
        );
    }
}

#[test]
fn issue995_high_ram_base_many_fns_and_normal_isr_do_not_bloat_on_z80_vm() {
    // Issue #995:
    // 1. With high `ram_base = 0xBB57` and hundreds of functions, VmirCostProbe must NEVER wrap
    //    `u16` RAM addresses (which previously disabled `__aun_ram` private-RAM peepholes on
    //    Legacy probes and caused OptGoal::Size functions to bloat).
    // 2. A normal (non-`using(shadow)`) `#[interrupt]` ISR calling helper functions must account
    //    for the exact Resident shadow save/restore overhead (+6..+16 B) before adopting VMIR.
    let mut src = String::from(
        r#"
        target pc88 : z80 {
            space MainRam @ 0x0100..0x7FFF;
            stack MainStack @ 0xF000..0xF0FF;
            interrupt_controller Ic {
                source Sound @ im2(0xF304) { rearm => io_out(0xF3, 0x04); }
            }
        }

        static mut VRAM_BUF: [u8; 64] = [0u8; 64];
        static mut SPR_DATA: [u8; 16] = [
            0x11u8, 0x22u8, 0x33u8, 0x44u8, 0x55u8, 0x66u8, 0x77u8, 0x88u8,
            0x99u8, 0xAAu8, 0xBBu8, 0xCCu8, 0xDDu8, 0xEEu8, 0xF1u8, 0x0Fu8,
        ];
        static mut CH_VOL: [u8; 4] = [10u8, 20u8, 30u8, 40u8];
        static mut CH_OUT: [u8; 4] = [0u8; 4];

        #[inline(never)]
        fn xor_blit_row(dst_off: u8, src_off: u8, mask: u8) -> u8 {
            let mut d: u8 = dst_off;
            let mut s: u8 = src_off;
            let mut acc: u8 = 0u8;
            let mut row: u8 = 0u8;
            while row < 4u8 {
                let p0: u8 = SPR_DATA[s] & mask;
                let p1: u8 = SPR_DATA[s +% 1u8] & mask;
                VRAM_BUF[d] = VRAM_BUF[d] ^ p0;
                VRAM_BUF[d +% 1u8] = VRAM_BUF[d +% 1u8] ^ p1;
                acc = acc ^ VRAM_BUF[d] ^ VRAM_BUF[d +% 1u8];
                d = d +% 8u8;
                s = s +% 2u8;
                row = row +% 1u8;
            }
            acc
        }

        #[inline(never)]
        fn isr_apply_vol(ch: u8, delta: u8) -> u8 {
            let mut v: u8 = CH_VOL[ch];
            let mut s: u8 = 0u8;
            let mut i: u8 = 0u8;
            while i < 4u8 {
                v = (v +% delta) ^ (i +% ch);
                s = s +% v;
                i = i +% 1u8;
            }
            CH_OUT[ch] = s;
            s
        }

        #[interrupt(Sound)]
        fn sound_isr() {
            let _a = isr_apply_vol(0u8, 3u8);
            let _b = isr_apply_vol(1u8, 5u8);
        }
    "#,
    );
    // Emit 260 live helper functions with 72-byte local arrays (> 18,720 B sequential, exceeding
    // 0xFFFF - 0xBB57 = 17,576 B if VmirCostProbe laid out all functions sequentially!).
    for i in 0..260u32 {
        src.push_str(&format!(
            "#[inline(never)]\nfn pad_fn_{i}(x: u8) -> u8 {{ let mut buf: [u8; 72] = [0u8; 72]; buf[0] = x +% {m}u8; buf[0] }}\n",
            m = (i % 13) + 1
        ));
    }
    src.push_str(
        r#"
        pub fn main() -> u8 {
            let mut r: u8 = xor_blit_row(0u8, 0u8, 0xF0u8);
            r = r ^ pad_fn_0(1u8) ^ pad_fn_259(2u8);
            r
        }
    "#,
    );

    let mut prog = aun_front::compile_str(0, &src).expect("front #995");
    prog.opt_goal = aun_ir::OptGoal::Size;
    let opts_def = CompileOptions {
        code_origin: 0x0100,
        ram_base: 0xBB57,
        ..CompileOptions::release()
    };
    let opts_no = CompileOptions {
        no_shadow_regs: true,
        ..opts_def.clone()
    };
    let out_def = aun_z80::compile_z80_with_options(&prog, &[], opts_def).expect("release def");
    let out_no = aun_z80::compile_z80_with_options(&prog, &[], opts_no).expect("release no-sh");

    assert!(
        out_def.resident_bin.len() <= out_no.resident_bin.len() + 2,
        "#995 OptGoal::Size bloated Resident code: default={}B > no-shadow={}B",
        out_def.resident_bin.len(),
        out_no.resident_bin.len()
    );
    let isr_def = extract_fn_asm(&out_def.asm_listing, "sound_isr");
    let isr_no = extract_fn_asm(&out_no.asm_listing, "sound_isr");
    assert!(
        !isr_def.contains("exx") && !isr_def.contains("ex af, af'"),
        "#995 normal sound_isr must not incur shadow save/restore bloat:\ndef:\n{isr_def}\nno-sh:\n{isr_no}"
    );

    let run = |out: &aun_z80::LinkOutput| -> u8 {
        let mut cpu = Z80::new();
        let mut hal = MockHal::default();
        cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
            .copy_from_slice(&out.resident_bin);
        cpu.call(&mut hal, out.code_origin, 0, 500_000);
        cpu.a
    };
    assert_eq!(run(&out_def), run(&out_no), "#995 runtime mismatch");
}

#[test]
fn aun_vmir_nested_2d_loop_partitions_outer_into_shadow_with_zero_inner_exx_on_z80_vm() {
    // Real nested 2D loop under default-ON shadow regs (no explicit `allow_regs` needed):
    // Outer loop maintains row counter + 3 row pointers passively across a busy inner loop.
    // Loop-partitioning coloring + bank-sticky scheduling must park outer state in Shadow GPRs,
    // keep the hot inner loop completely free of `exx`, and beat `--no-shadow-regs` on Z80 VM!
    let src = r#"
        target pc88 : z80 {
            space MainRam @ 0x0100..0x7FFF;
            stack MainStack @ 0xF000..0xF0FF;
        }
        static mut SRC_A: [u8; 64] = [0u8; 64];
        static mut SRC_B: [u8; 64] = [0u8; 64];
        static mut DST: [u8; 64] = [0u8; 64];

        #[inline(never)]
        pub fn blend_grid(rows: u8, cols: u8, mask: u8) -> u8 {
            let mut row_a: u16 = 0u16;
            let mut row_b: u16 = 0u16;
            let mut row_d: u16 = 0u16;
            let mut total: u8 = 0u8;
            let mut r: u8 = rows;
            while r > 0u8 {
                let mut pa: u16 = row_a;
                let mut pb: u16 = row_b;
                let mut pd: u16 = row_d;
                let mut c: u8 = cols;
                while c > 0u8 {
                    let v: u8 = (SRC_A[pa] ^ SRC_B[pb]) +% mask;
                    DST[pd] = v;
                    total = total +% v;
                    pa = pa +% 1u16;
                    pb = pb +% 1u16;
                    pd = pd +% 1u16;
                    c = c -% 1u8;
                }
                row_a = row_a +% 16u16;
                row_b = row_b +% 16u16;
                row_d = row_d +% 16u16;
                r = r -% 1u8;
            }
            total
        }

        pub fn main() -> u8 {
            for i in 0u8..64u8 {
                SRC_A[i] = i +% 3u8;
                SRC_B[i] = (i *% 5u8) ^ 0x2Au8;
            }
            blend_grid(4u8, 12u8, 7u8) +% DST[0] +% DST[19] +% DST[59]
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front nested 2d");
    let opts_def = CompileOptions {
        code_origin: 0x0100,
        ram_base: 0x8000,
        ..CompileOptions::release()
    };
    let opts_no = CompileOptions {
        no_shadow_regs: true,
        ..opts_def.clone()
    };
    let out_def = aun_z80::compile_z80_with_options(&prog, &[], opts_def).expect("default-on");
    let out_no = aun_z80::compile_z80_with_options(&prog, &[], opts_no).expect("no-shadow");

    let asm_def = extract_fn_asm(&out_def.asm_listing, "blend_grid");
    let asm_no = extract_fn_asm(&out_no.asm_listing, "blend_grid");
    assert!(
        !asm_no.contains("exx"),
        "--no-shadow-regs must not emit exx:\n{asm_no}"
    );
    assert!(
        asm_def.contains("exx"),
        "default-ON nested 2D loop must adopt shadow regs for outer/inner partitioning:\n{asm_def}"
    );

    let run = |out: &aun_z80::LinkOutput| -> (u8, u64) {
        let mut cpu = Z80::new();
        let mut hal = MockHal::default();
        cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
            .copy_from_slice(&out.resident_bin);
        let t0 = cpu.tstates;
        cpu.call(&mut hal, out.code_origin, 0, 500_000);
        (cpu.a, cpu.tstates - t0)
    };
    let (res_no, ts_no) = run(&out_no);
    let (res_def, ts_def) = run(&out_def);
    assert_eq!(res_def, res_no, "nested 2D result mismatch:\n{asm_def}");
    assert!(
        ts_def < ts_no,
        "default-ON nested 2D loop must beat --no-shadow-regs ({ts_def}T vs {ts_no}T)\nno-sh:\n{asm_no}\ndef:\n{asm_def}"
    );
}

#[test]
fn issue827_allow_regs_vmir_shadow_register_promotion() {
    // E2E check on a 4-stream walking-pointer loop under opt-in target `allow_regs(...)`:
    // verify VMIR shadow-bank allocation promotes live 16-bit cursors to alternate registers
    // via `exx` (without requiring `#[requires(di)]` magic) and preserves exact Z80 VM output.
    let src = r#"
target pc88 : z80 {
    space MainRam @ 0x0100..0x7FFF;
    stack MainStack @ 0xF000..0xF0FF;
    allow_regs(AF', BC', DE', HL');
}
static mut A_BUF: [u8; 64] = [0; 64];
static mut B_BUF: [u8; 64] = [0; 64];
static mut C_BUF: [u8; 64] = [0; 64];
static mut OUT_BUF: [u8; 64] = [0; 64];

#[inline(never)]
pub fn mix_four_streams(n: u8) {
    let mut pa: u16 = 0u16;
    let mut pb: u16 = 0u16;
    let mut pc: u16 = 0u16;
    let mut po: u16 = 0u16;
    for _i in 0u8..n {
        let v = A_BUF[pa] ^ B_BUF[pb] ^ C_BUF[pc];
        OUT_BUF[po] = v;
        pa = pa +% 1u16;
        pb = pb +% 2u16;
        pc = pc +% 3u16;
        po = po +% 1u16;
    }
}

pub fn main() -> u8 {
    for i in 0u8..32u8 {
        A_BUF[i] = i +% 1u8;
        B_BUF[i] = i *% 3u8;
        C_BUF[i] = i ^ 0x55u8;
    }
    mix_four_streams(8u8);
    OUT_BUF[0] +% OUT_BUF[1] +% OUT_BUF[7]
}
"#;
    let mut prog = aun_front::compile_str(0, src).expect("front #827 exx");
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
    .expect("z80 #827 exx");

    let fn_asm = out
        .asm_listing
        .split("\nmix_four_streams:\n")
        .nth(1)
        .unwrap_or_else(|| panic!("missing mix_four_streams:\n{}", out.asm_listing))
        .split("\n\n")
        .next()
        .unwrap();
    assert!(
        fn_asm.contains("exx"),
        "issue #827: allow_regs four-stream cursor loop should promote to shadow regs via VMIR exx:\n{fn_asm}"
    );

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["__aun_start"], 0, 500_000);
    let calc = |k: u8| -> u8 {
        let a = k.wrapping_add(1);
        let b = (k.wrapping_mul(2)).wrapping_mul(3);
        let c = (k.wrapping_mul(3)) ^ 0x55;
        a ^ b ^ c
    };
    let expected = calc(0).wrapping_add(calc(1)).wrapping_add(calc(7));
    assert_eq!(cpu.a, expected);
}
