use super::*;

#[test]
fn z80_e2e_u32_and_i32_ops_and_sdcccall1_abi() {
    let src = r#"
struct ScoreBox {
    lo: u8,
    total: u32,
    delta: i16,
}

static mut G_BOX: ScoreBox;

pub fn ret_const_u32() -> u32 {
    0x12345678u32
}

pub fn score_accum(cur: u32, bonus: u32) -> u32 {
    let mut s: u32 = cur +% bonus;
    if s > 999999999u32 {
        s = 999999999u32;
    }
    s
}

pub fn arg_u8_u32(a: u8, b: u32) -> u32 {
    b +% (a as u32)
}

pub fn arg_u8_u8_u32(a: u8, b: u8, c: u32) -> u32 {
    c +% (a as u32) +% (b as u32)
}

pub fn arg_u32_u8(a: u32, b: u8) -> u32 {
    a -% (b as u32)
}

pub fn bit_and_shift_u32(x: u32, sh: u8) -> u32 {
    let masked: u32 = (x & 0x0FF0F00Fu32) | 0x00010000u32;
    let moved: u32 = ((x << 4u32) >> (sh as u32)) >> 16u32;
    masked ^ (moved << 16u32)
}

pub fn mul_div_rem_u32(a: u32, b: u32) -> u32 {
    ((a *% 1000u32) / b) +% (a % b)
}

pub fn signed_i32_ops(a: i32, b: i32) -> i32 {
    let mut r: i32 = -a;
    if a < b && b >= -100i32 {
        r = (a / b) +% (a % b);
    }
    let q: i32 = r >> 2i32;
    q -% 1i32
}

fn add_box(boxp: &mut ScoreBox, add: u16, neg8: i8) -> u32 {
    boxp.total = boxp.total +% (add as u32) +% ((neg8 as i32) as u32);
    boxp.total
}

pub fn run_box_test(init_v: u32, add: u16, neg8: i8) -> u32 {
    G_BOX.lo = 7u8;
    G_BOX.total = init_v;
    G_BOX.delta = neg8 as i16;
    add_box(&mut G_BOX, add, neg8)
}
"#;

    let prog = aun_front::compile_str(0, src).expect("32-bit aun_front compile should succeed");
    // 1. Verify built-in assembler encodes every emitted 32-bit instruction cleanly.
    let built_in =
        compile_z80(&prog).expect("built-in compile_z80 should assemble all u32/i32 code");
    assert!(built_in.symbols.contains_key("ret_const_u32"));
    assert!(built_in.symbols.contains_key("__aun_mul32"));
    assert!(built_in.symbols.contains_key("__aun_udiv32"));
    assert!(built_in.symbols.contains_key("__aun_sdiv32"));

    // 2. Compile via sdasz80 + sdldz80 and execute in Z80 emulator under sdcccall(1).
    let (sdas, _ram_bytes, _max_stack) = compile_z80_sdasz80(
        "u32_test",
        &prog,
        CompileOptions {
            ram_base: 0xC000,
            ..CompileOptions::release()
        },
    )
    .expect("compile_z80_sdasz80 failed");

    let tmp = TempDirGuard::new("u32");
    let hal_s = tmp.path.join("mock_hal.s");
    let hal_rel = tmp.path.join("mock_hal.rel");
    fs::write(&hal_s, MOCK_HAL_ASM).expect("write mock_hal.s");
    assemble_sdasz80(&hal_s, &hal_rel);

    let asm_path = tmp.path.join("u32_test.s");
    let rel_path = tmp.path.join("u32_test.rel");
    fs::write(&asm_path, &sdas).expect("write u32_test.s");
    assemble_sdasz80(&asm_path, &rel_path);
    let img = link_sdldz80(
        &tmp.path.join("u32_img"),
        &[hal_rel.as_path(), rel_path.as_path()],
    );

    #[derive(Clone, Copy)]
    enum StackArg {
        U8(u8),
        U16(u16),
        U32(u32),
    }

    let mut vm = DriverVm::from_image(img);
    let call32 = |vm: &mut DriverVm,
                  sym: &str,
                  setup: &dyn Fn(&mut Z80),
                  stack_args_rtl: &[StackArg]|
     -> u32 {
        let addr = vm.sym(sym);
        vm.cpu.sp = 0xF000;
        for &arg in stack_args_rtl {
            match arg {
                StackArg::U8(b) => {
                    vm.cpu.sp = vm.cpu.sp.wrapping_sub(1);
                    vm.cpu.write8(vm.cpu.sp, b);
                }
                StackArg::U16(w) => vm.cpu.push16(w),
                StackArg::U32(d) => {
                    vm.cpu.push16((d >> 16) as u16);
                    vm.cpu.push16(d as u16);
                }
            }
        }
        vm.cpu.write8(0xFFFF, 0x76);
        vm.cpu.push16(0xFFFF);
        setup(&mut vm.cpu);
        vm.cpu.pc = addr;
        vm.cpu.halted = false;
        while !vm.cpu.halted {
            assert!(vm.cpu.steps < 5_000_000, "Z80 step timeout calling {sym}");
            vm.cpu.step(&mut vm.hal);
        }
        assert_eq!(
            vm.cpu.sp, 0xF000,
            "sdcccall(1) stack cleanup mismatch on {sym}"
        );
        ((vm.cpu.hl() as u32) << 16) | (vm.cpu.de() as u32)
    };
    let set_hlde = |cpu: &mut Z80, v: u32| {
        cpu.set_de(v as u16);
        cpu.set_hl((v >> 16) as u16);
    };

    assert_eq!(call32(&mut vm, "_ret_const_u32", &|_| {}, &[]), 0x1234_5678);

    // 9-digit score math + clamping (HLDE + 4-byte stacked bonus)
    let r1 = call32(
        &mut vm,
        "_score_accum",
        &|c| set_hlde(c, 123_456_789),
        &[StackArg::U32(70_000)],
    );
    assert_eq!(r1, 123_526_789);
    let r_clamp = call32(
        &mut vm,
        "_score_accum",
        &|c| set_hlde(c, 999_999_000),
        &[StackArg::U32(5_000)],
    );
    assert_eq!(r_clamp, 999_999_999);

    // Mixed arg ABIs: (u8, u32), (u8, u8, u32), (u32, u8)
    assert_eq!(
        call32(
            &mut vm,
            "_arg_u8_u32",
            &|c| c.a = 42,
            &[StackArg::U32(0x1234_5670)],
        ),
        0x1234_5670 + 42
    );
    assert_eq!(
        call32(
            &mut vm,
            "_arg_u8_u8_u32",
            &|c| {
                c.a = 10;
                c.e = 25;
            },
            &[StackArg::U32(0x0001_FFF0)],
        ),
        0x0001_FFF0 + 35
    );
    assert_eq!(
        call32(
            &mut vm,
            "_arg_u32_u8",
            &|c| set_hlde(c, 0x0001_0005),
            &[StackArg::U8(10)],
        ),
        0x0000_FFFB
    );

    // Bitwise & shifts
    let x = 0xABCDEF12u32;
    let sh = 5u8;
    let exp_bit = ((x & 0x0FF0_F00F) | 0x0001_0000) ^ ((((x << 4) >> sh) >> 16) << 16);
    assert_eq!(
        call32(
            &mut vm,
            "_bit_and_shift_u32",
            &|c| set_hlde(c, x),
            &[StackArg::U8(sh)],
        ),
        exp_bit
    );

    // 32-bit unsigned mul / div / rem
    let ma = 123_456u32;
    let mb = 789u32;
    assert_eq!(
        call32(
            &mut vm,
            "_mul_div_rem_u32",
            &|c| set_hlde(c, ma),
            &[StackArg::U32(mb)],
        ),
        (ma.wrapping_mul(1000) / mb).wrapping_add(ma % mb)
    );

    // Signed i32: negative comparisons, div, rem, arith shr, neg
    let sa: i32 = -123_457;
    let sb: i32 = -17;
    let exp_s1 = ((sa / sb).wrapping_add(sa % sb) >> 2).wrapping_sub(1) as u32;
    assert_eq!(
        call32(
            &mut vm,
            "_signed_i32_ops",
            &|c| set_hlde(c, sa as u32),
            &[StackArg::U32(sb as u32)],
        ),
        exp_s1
    );
    let sa2: i32 = 1000;
    let sb2: i32 = -200;
    let exp_s2 = ((-sa2) >> 2).wrapping_sub(1) as u32;
    assert_eq!(
        call32(
            &mut vm,
            "_signed_i32_ops",
            &|c| set_hlde(c, sa2 as u32),
            &[StackArg::U32(sb2 as u32)],
        ),
        exp_s2
    );

    // 4-byte struct fields via IX + sign/zero-extending casts
    let exp_box = 1_000_000u32
        .wrapping_add(500)
        .wrapping_add((-7i8 as i32) as u32);
    assert_eq!(
        call32(
            &mut vm,
            "_run_box_test",
            &|c| set_hlde(c, 1_000_000),
            &[StackArg::U8(-7i8 as u8), StackArg::U16(500)],
        ),
        exp_box
    );
}

#[test]
fn z80_e2e_direct_aggregate_memset_shadowing_and_mul16() {
    let ext_asm = r#"
        .module issue11_ext
        .optsdcc -mz80 sdcccall(1)
        .area   _DATA
        .area   _INITIALIZED
        .area   _INITIALIZER
        .area   _CODE
        .globl  _sum_pair_ptrs
_sum_pair_ptrs::
        ld      a, (hl)
        inc     hl
        ld      b, (hl)
        ex      de, hl
        add     a, (hl)
        ld      e, a
        ld      d, #0
        ld      l, b
        ld      h, #0
        add     hl, de
        ex      de, hl
        ret
"#;
    let src = r#"
        const LUT_A: [u8; 4] = [3u8, 7u8, 11u8, 13u8];
        const LUT_B: [u8; 4] = [5u8, 9u8, 15u8, 19u8];

        struct Pair11 {
            x: u16,
            y: u16,
        }

        extern "asm" {
            fn _sum_pair_ptrs(a: u16 in hl, b: u16 in de) -> u16 in de;
        }

        pub fn check_issue11(row: u16, idx: u16) -> u16 {
            let mut line: [u8; 44] = [b' '; 44];
            let words: [u16; 8] = [0x0102u16; 8];
            let s = Pair11 { x: 10u16, y: 20u16 };
            let s = Pair11 { x: s.y +% 1u16, y: s.x +% 2u16 };
            line[idx] = 10u8;
            let psum = _sum_pair_ptrs(addr_of(LUT_A), addr_of(LUT_B));
            (row *% 120u16)
                +% (line[0] as u16)
                +% (line[43] as u16)
                +% (line[idx] as u16)
                +% words[7]
                +% s.x
                +% s.y
                +% psum
        }
"#;
    let prog = aun_front::compile_str(0, src).expect("Issue #11 front compile");
    let (sdas, ram_bytes, _max_stack) = compile_z80_sdasz80(
        "issue11_e2e",
        &prog,
        CompileOptions {
            ram_base: 0xC000,
            ..CompileOptions::release()
        },
    )
    .expect("compile_z80_sdasz80 should succeed");

    // 44B line + 16B words + 8B shadowed Pair11 structs = 68B + tiny scratch (< 100B)
    assert!(
        ram_bytes < 100,
        "expected no double-allocated [u8; 44] buffer (got {ram_bytes}B):\n{sdas}"
    );
    assert!(
        !sdas.contains("0x0078"),
        "expected folded row *% 120u16 without 0x0078 literal:\n{sdas}"
    );

    let tmp = TempDirGuard::new("aun_e2e_issue11");
    let ext_s = tmp.path.join("ext11.s");
    let ext_rel = tmp.path.join("ext11.rel");
    fs::write(&ext_s, ext_asm).unwrap();
    assemble_sdasz80(&ext_s, &ext_rel);

    let aun_s = tmp.path.join("issue11_e2e.s");
    let aun_rel = tmp.path.join("issue11_e2e.rel");
    fs::write(&aun_s, &sdas).unwrap();
    assemble_sdasz80(&aun_s, &aun_rel);

    let img = link_sdldz80(
        &tmp.path.join("issue11_img"),
        &[ext_rel.as_path(), aun_rel.as_path()],
    );
    let mut vm = DriverVm::from_image(img);
    let fn_addr = vm.sym("_check_issue11");

    vm.cpu.sp = 0xF000;
    vm.cpu.write8(0xFFFF, 0x76);
    vm.cpu.push16(0xFFFF);
    vm.cpu.set_hl(3);
    vm.cpu.set_de(5);
    vm.cpu.pc = fn_addr;
    vm.cpu.halted = false;
    while !vm.cpu.halted {
        assert!(vm.cpu.steps < 1_000_000);
        vm.cpu.step(&mut vm.hal);
    }
    assert_eq!(vm.cpu.sp, 0xF000);
    // 3 * 120 = 360; line[0]=32, line[43]=32, line[5]=10 -> 74; words[7]=0x0102=258;
    // s.x=21, s.y=12 -> 33; psum = 3 + 7 + 5 = 15. Total = 360 + 74 + 258 + 33 + 15 = 740
    assert_eq!(vm.cpu.de(), 740);
}

#[test]
fn z80_e2e_if_else_struct_copy() {
    let ext_asm = r#"
        .module issue15_ext
        .optsdcc -mz80 sdcccall(1)
        .area   _DATA
        .area   _INITIALIZED
        .area   _INITIALIZER
        .area   _CODE
"#;
    let aun_src = r#"
        struct Pair {
            a: i16,
            b: i16,
        }

        struct SoftSpring2D {
            x: i16,
            y: i16,
            vx: i16,
            vy: i16,
        }

        struct State {
            left: Pair,
            right: Pair,
            spring_l: SoftSpring2D,
            spring_r: SoftSpring2D,
        }

        static mut G: State @ 0xEC00;

        pub fn init_issue15() {
            G.left.a = 10i16;
            G.left.b = 20i16;
            G.right.a = 30i16;
            G.right.b = 40i16;
            G.spring_l.x = 100i16;
            G.spring_l.y = 200i16;
            G.spring_l.vx = 3i16;
            G.spring_l.vy = 4i16;
            G.spring_r.x = 500i16;
            G.spring_r.y = 600i16;
            G.spring_r.vx = 7i16;
            G.spring_r.vy = 8i16;
        }

        pub fn pick_pair(flag: bool) -> i16 {
            let p: Pair = if flag { G.right } else { G.left };
            let sp: SoftSpring2D = if flag { G.spring_r } else { G.spring_l };
            (p.a +% p.b) +% (sp.x +% sp.y +% sp.vx +% sp.vy)
        }
"#;
    let prog = aun_front::compile_str(0, aun_src).expect("Issue #15 front compile");
    let (sdas, _ram_bytes, _max_stack) = compile_z80_sdasz80(
        "issue15_e2e",
        &prog,
        CompileOptions {
            ram_base: 0xC000,
            ..CompileOptions::release()
        },
    )
    .expect("compile_z80_sdasz80 should succeed");

    let tmp = TempDirGuard::new("aun_e2e_issue15");
    let ext_s = tmp.path.join("ext15.s");
    let ext_rel = tmp.path.join("ext15.rel");
    fs::write(&ext_s, ext_asm).unwrap();
    assemble_sdasz80(&ext_s, &ext_rel);

    let aun_s = tmp.path.join("issue15_e2e.s");
    let aun_rel = tmp.path.join("issue15_e2e.rel");
    fs::write(&aun_s, &sdas).unwrap();
    assemble_sdasz80(&aun_s, &aun_rel);

    let img = link_sdldz80(
        &tmp.path.join("issue15_img"),
        &[ext_rel.as_path(), aun_rel.as_path()],
    );
    let mut vm = DriverVm::from_image(img);

    let init_addr = vm.sym("_init_issue15");
    vm.cpu.sp = 0xF000;
    vm.cpu.write8(0xFFFF, 0x76);
    vm.cpu.push16(0xFFFF);
    vm.cpu.pc = init_addr;
    vm.cpu.halted = false;
    while !vm.cpu.halted {
        assert!(vm.cpu.steps < 100_000);
        vm.cpu.step(&mut vm.hal);
    }

    let pick_addr = vm.sym("_pick_pair");
    vm.cpu.sp = 0xF000;
    vm.cpu.write8(0xFFFF, 0x76);
    vm.cpu.push16(0xFFFF);
    vm.cpu.a = 0; // false
    vm.cpu.pc = pick_addr;
    vm.cpu.halted = false;
    while !vm.cpu.halted {
        assert!(vm.cpu.steps < 100_000);
        vm.cpu.step(&mut vm.hal);
    }
    assert_eq!(vm.cpu.sp, 0xF000);
    // (10 + 20) + (100 + 200 + 3 + 4) = 337
    assert_eq!(vm.cpu.de(), 337);

    vm.cpu.sp = 0xF000;
    vm.cpu.write8(0xFFFF, 0x76);
    vm.cpu.push16(0xFFFF);
    vm.cpu.a = 1; // true
    vm.cpu.pc = pick_addr;
    vm.cpu.halted = false;
    while !vm.cpu.halted {
        assert!(vm.cpu.steps < 100_000);
        vm.cpu.step(&mut vm.hal);
    }
    assert_eq!(vm.cpu.sp, 0xF000);
    // (30 + 40) + (500 + 600 + 7 + 8) = 1185
    assert_eq!(vm.cpu.de(), 1185);
}

#[test]
fn z80_e2e_bin_format_runs_outliner_and_reports_unknown_external_stack() {
    let ext_s = r#"
        .module ext_out_sink
        .optsdcc -mz80 sdcccall(1)
        .area   _DATA
_SINK_BUF::
        .ds     16
        .area   _CODE
        .globl  _emit_row
_emit_row::
        out     (0xF0), a
        ret
"#;
    let aun_src = r#"
        extern "asm" {
            fn _emit_row(port: u8 in a, val: u8 in l) clobbers(F);
        }

        const TABLE: [u8; 8] = [10u8, 20u8, 30u8, 40u8, 50u8, 60u8, 70u8, 80u8];

        pub fn emit_all(bias: u8) -> u16 {
            let mut acc: u16 = 0u16;
            _emit_row(0x10u8, TABLE[0] +% bias);
            _emit_row(0x11u8, TABLE[1] +% bias);
            _emit_row(0x12u8, TABLE[2] +% bias);
            acc = acc +% (TABLE[0] as u16) +% (TABLE[1] as u16) +% (TABLE[2] as u16);

            _emit_row(0x10u8, TABLE[0] +% bias);
            _emit_row(0x11u8, TABLE[1] +% bias);
            _emit_row(0x12u8, TABLE[2] +% bias);
            acc = acc +% (TABLE[3] as u16) +% (TABLE[4] as u16) +% (TABLE[5] as u16);

            _emit_row(0x10u8, TABLE[0] +% bias);
            _emit_row(0x11u8, TABLE[1] +% bias);
            _emit_row(0x12u8, TABLE[2] +% bias);
            acc +% (TABLE[6] as u16) +% (TABLE[7] as u16) +% (bias as u16)
        }
"#;
    let prog = aun_front::compile_str(0, aun_src).expect("front compile");
    let out = aun_z80::compile_z80_with_options(
        &prog,
        &[ext_s],
        CompileOptions {
            code_origin: 0x0100,
            ram_base: 0xC000,
            ..CompileOptions::release()
        },
    )
    .expect("compile_z80_with_options should succeed");

    assert!(
        out.symbols.keys().any(|k| k.starts_with("__aun_out_")),
        "expected outline_lir to emit __aun_out_* helpers in --format bin:\n{}",
        out.asm_listing
    );
    // Linked external `.s` body (`_emit_row: out (0xF0), a; ret`) is analyzed for stack (#133).
    assert!(out.max_stack_bytes.is_some());
    assert!(out.stack_analysis.unknowns.is_empty());

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    let fn_addr = *out.symbols.get("emit_all").expect("emit_all sym");

    cpu.sp = 0xF000;
    cpu.write8(0xFFFF, 0x76);
    cpu.push16(0xFFFF);
    cpu.a = 3;
    cpu.pc = fn_addr;
    cpu.halted = false;
    while !cpu.halted {
        assert!(cpu.steps < 100_000, "Z80 step timeout");
        cpu.step(&mut hal);
    }
    assert_eq!(cpu.sp, 0xF000);
    // sum(10..=80) = 360, + bias(3) = 363
    assert_eq!(cpu.hl(), 363);
    assert_eq!(hal.opn_writes.len(), 9);
    assert_eq!(hal.opn_writes[0], (0x10, 13));
    assert_eq!(hal.opn_writes[8], (0x12, 33));
}

#[test]
fn z80_e2e_isr_entry_and_reentrant_helper_isolation() {
    let src = r#"
        static mut G_LOG: [u8; 4];

        #[reentrant]
        fn shared_accum(seed: u8, add: u8) -> u8 {
            let mut local_tmp: u8 = seed +% 1u8;
            if add > 15u8 {
                local_tmp = local_tmp +% add;
            } else {
                local_tmp = local_tmp +% (add *% 2u8);
            }
            local_tmp
        }

        pub fn api_tick(x: u8) -> u8 {
            let mut mloc: u8 = x +% 2u8;
            let r: u8 = shared_accum(mloc, 10u8);
            G_LOG[0] = r;
            r
        }

        #[isr_entry]
        pub fn on_irq(v: u8) {
            let mut iloc: u8 = v +% 3u8;
            G_LOG[1] = shared_accum(iloc, 20u8);
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front compile");
    let out = aun_z80::compile_z80_with_options(
        &prog,
        &[],
        CompileOptions {
            code_origin: 0x0100,
            ram_base: 0xC000,
            ..CompileOptions::release()
        },
    )
    .expect("compile_z80_with_options should succeed");

    // `shared_accum` lives purely in registers (no Uchiguri frame), so #705 folds
    // `shared_accum__isr_p0` back into `shared_accum`; caller frames stay disjoint:
    assert!(out.symbols.contains_key("shared_accum"));
    assert!(!out.symbols.contains_key("shared_accum__isr_p0"));
    let api_f = out.fn_frames.iter().find(|f| f.name == "api_tick").unwrap();
    let isr_f = out.fn_frames.iter().find(|f| f.name == "on_irq").unwrap();
    assert!(
        isr_f.locals_base >= api_f.locals_base + api_f.locals_size + api_f.scratch_size,
        "#[isr_entry] locals must not overlap pub fn locals in library mode"
    );

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);

    // Call api_tick(5) -> mloc = 7 -> local_tmp = 8 + (10*2) = 28
    cpu.sp = 0xF000;
    cpu.write8(0xFFFF, 0x76);
    cpu.push16(0xFFFF);
    cpu.a = 5;
    cpu.pc = out.symbols["api_tick"];
    cpu.halted = false;
    while !cpu.halted {
        assert!(cpu.steps < 50_000, "Z80 step timeout");
        cpu.step(&mut hal);
    }
    assert_eq!(cpu.a, 28);

    // Call on_irq(9) -> iloc = 12 -> local_tmp = 13 + 20 = 33
    cpu.sp = 0xF000;
    cpu.push16(0xFFFF);
    cpu.a = 9;
    cpu.pc = out.symbols["on_irq"];
    cpu.halted = false;
    while !cpu.halted {
        assert!(cpu.steps < 50_000, "Z80 step timeout");
        cpu.step(&mut hal);
    }
    let g_log = out.globals.iter().find(|g| g.name == "G_LOG").unwrap().addr;
    assert_eq!(cpu.read8(g_log), 28);
    assert_eq!(cpu.read8(g_log + 1), 33);
}

#[test]
fn z80_e2e_critical_owned_by_and_spsc_queue() {
    let src = r#"
        target pc88sr : z80 {
            space MainRam @ 0x0100..0x7FFF;
            stack MainStack @ 0x7E00..0x7FFF;
            interrupt_controller Pic {
                disable => asm!("di");
                enable  => asm!("ei");
                source Vrtc @ im2(0x7D00);
            }
        }

        struct Event {
            kind: u8,
            arg: u16,
        }

        #[owned_by(Vrtc)]
        static mut VRTC_COUNTER: u16 = 0u16;

        static mut BYTE_Q: Queue<u8, 4>;
        static mut EV_Q: Queue<Event, 4>;
        static EMPTY_EV_Q: Queue<Event, 4>;
        static mut LOG: [u16; 8];
        static mut LOG_LEN: u8 = 0u8;

        fn push_log(v: u16) {
            let idx: u8 = LOG_LEN;
            if idx < 8u8 {
                LOG[idx] = v;
                LOG_LEN = idx +% 1u8;
            }
        }

        #[interrupt(Vrtc)]
        fn on_vrtc() {
            VRTC_COUNTER = VRTC_COUNTER +% 1u16;
            // Nested `critical` inside ISR must NOT emit `ei` before `reti`!
            critical {
                let _ = EV_Q.push(Event { kind: 0xAAu8, arg: VRTC_COUNTER });
            }
        }

        // Also exercise runtime `&mut Queue<Event, 4>` pointer path
        fn pop_event_ref(q: &mut Queue<Event, 4>, out: &mut Event) -> bool {
            q.pop(out)
        }

        pub fn main() -> u16 {
            // 1. `critical { ... }` around #[owned_by(Vrtc)] emits `di`/`ei` (no duplicate for nested)
            let snap: u16 = critical {
                VRTC_COUNTER = VRTC_COUNTER +% 10u16;
                critical { VRTC_COUNTER }
            };
            push_log(snap); // 10

            // 2. Wrap-around FIFO on `Queue<u8, 4>` (usable capacity = 3)
            let mut ok: bool = BYTE_Q.is_empty();
            push_log(if ok { 1u16 } else { 0u16 }); // 1
            let _ = BYTE_Q.push(10u8);
            let _ = BYTE_Q.push(20u8);
            let _ = BYTE_Q.push(30u8);
            let full_push: bool = BYTE_Q.push(40u8);
            push_log(if full_push { 1u16 } else { 0u16 }); // 0
            push_log(BYTE_Q.len() as u16); // 3

            let mut b: u8 = 0u8;
            let _ = BYTE_Q.pop(&mut b);
            push_log(b as u16); // 10
            let _ = BYTE_Q.push(40u8); // wraps tail to 0!
            let _ = BYTE_Q.pop(&mut b);
            push_log(b as u16); // 20
            let _ = BYTE_Q.pop(&mut b);
            push_log(b as u16); // 30
            let _ = BYTE_Q.pop(&mut b);
            push_log(b as u16); // 40
            let empty_pop: bool = BYTE_Q.pop(&mut b);
            push_log(if empty_pop { 1u16 } else { 0u16 }); // 0

            // 3. Wrap-around FIFO on `Queue<Event, 4>` (3-byte struct!)
            let mut ev: Event = Event { kind: 0u8, arg: 0u16 };
            if snap == 10u16 {
                assert!(EV_Q.is_empty());
            }
            // Push 3 via main? Wait: on_vrtc pushes to EV_Q, so let's trigger ISR or test local Queue<Event, 4>!
            let mut ev2: Event = Event { kind: 0u8, arg: 0u16 };
            let mut local_q: Queue<Event, 4> = EMPTY_EV_Q; // zero-initialized local Queue<Event, 4>
            assert!(local_q.push(Event { kind: 1u8, arg: 0x1111u16 }));
            assert!(local_q.push(Event { kind: 2u8, arg: 0x2222u16 }));
            assert!(local_q.push(Event { kind: 3u8, arg: 0x3333u16 }));
            assert!(!local_q.push(Event { kind: 4u8, arg: 0x4444u16 }));
            assert!(local_q.len() == 3u8);
            assert!(pop_event_ref(&mut local_q, &mut ev2) && ev2.kind == 1u8 && ev2.arg == 0x1111u16);
            assert!(local_q.push(Event { kind: 4u8, arg: 0x4444u16 }));
            assert!(pop_event_ref(&mut local_q, &mut ev2) && ev2.kind == 2u8 && ev2.arg == 0x2222u16);
            assert!(pop_event_ref(&mut local_q, &mut ev2) && ev2.kind == 3u8 && ev2.arg == 0x3333u16);
            assert!(pop_event_ref(&mut local_q, &mut ev2) && ev2.kind == 4u8 && ev2.arg == 0x4444u16);
            assert!(!pop_event_ref(&mut local_q, &mut ev2));
            assert!(local_q.is_empty());

            // Return 0 if EV_Q is still empty before ISR fires (ev unused unless ISR runs)
            if EV_Q.pop(&mut ev) {
                ev.arg
            } else {
                snap
            }
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front compile");
    let out = aun_z80::compile_z80_with_external_asms(
        &prog,
        &[],
        CompileOptions {
            code_origin: 0x0100,
            ram_base: 0x8000,
            ..CompileOptions::debug()
        },
    )
    .expect("Z80 compile");

    let fn_asm = |label: &str| -> String {
        let mut out_lines = Vec::new();
        let mut in_fn = false;
        let prefix = format!("{label}_");
        for line in out.asm_listing.lines() {
            let trimmed = line.trim();
            if trimmed == format!("{label}:") {
                in_fn = true;
                continue;
            }
            if in_fn {
                if let Some(lbl) = trimmed.strip_suffix(':')
                    && !lbl.contains(' ')
                    && !lbl.starts_with(&prefix)
                {
                    break;
                }
                out_lines.push(line);
            }
        }
        out_lines.join("\n")
    };

    // Verify `main` emits `di` and `ei` (exactly once for the nested critical block)
    let main_asm = fn_asm("main");
    let di_count = main_asm.lines().filter(|l| l.trim() == "di").count();
    let ei_count = main_asm.lines().filter(|l| l.trim() == "ei").count();
    assert_eq!(di_count, 1, "expected exactly 1 `di` in main:\n{main_asm}");
    assert_eq!(ei_count, 1, "expected exactly 1 `ei` in main:\n{main_asm}");

    // Verify `on_vrtc` does NOT emit `di`, and only emits `ei` once right before `reti`
    let isr_asm = fn_asm("on_vrtc");
    assert_eq!(
        isr_asm.lines().filter(|l| l.trim() == "di").count(),
        0,
        "ISR must not emit `di` for nested critical:\n{isr_asm}"
    );
    assert_eq!(
        isr_asm.lines().filter(|l| l.trim() == "ei").count(),
        1,
        "ISR must only emit `ei` once before `reti`:\n{isr_asm}"
    );

    // Run `main` on Z80 CPU emulator
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.sp = 0x7FFF;
    cpu.write8(0xFFFF, 0x76);
    cpu.push16(0xFFFF);
    cpu.pc = out.symbols["main"];
    cpu.halted = false;
    while !cpu.halted {
        assert!(cpu.steps < 50_000, "Z80 timeout in main");
        cpu.step(&mut hal);
    }
    assert_eq!(cpu.hl(), 10);
    assert!(
        cpu.iff1,
        "critical exit must have re-enabled interrupts (iff1 == true)"
    );

    let log_addr = out.globals.iter().find(|g| g.name == "LOG").unwrap().addr as usize;
    let logs: Vec<u16> = (0..8)
        .map(|i| u16::from_le_bytes([cpu.ram[log_addr + i * 2], cpu.ram[log_addr + i * 2 + 1]]))
        .collect();
    assert_eq!(logs, vec![10, 1, 0, 3, 10, 20, 30, 40]);

    // Also run `on_vrtc` ISR directly and verify it pushes Event { kind: 0xAA, arg: 11 } to EV_Q!
    cpu.sp = 0x7FFF;
    cpu.push16(0xFFFF);
    cpu.pc = out.symbols["on_vrtc"];
    cpu.halted = false;
    while !cpu.halted {
        assert!(cpu.steps < 60_000, "Z80 timeout in on_vrtc");
        cpu.step(&mut hal);
    }
    let vrtc_cnt_addr = out
        .globals
        .iter()
        .find(|g| g.name == "VRTC_COUNTER")
        .unwrap()
        .addr as usize;
    let vrtc_cnt = u16::from_le_bytes([cpu.ram[vrtc_cnt_addr], cpu.ram[vrtc_cnt_addr + 1]]);
    assert_eq!(vrtc_cnt, 11);

    // Now run `main` again: EV_Q now has Event(0xAA, 11) so `EV_Q.pop(&mut ev)` succeeds and returns 11!
    cpu.sp = 0x7FFF;
    cpu.push16(0xFFFF);
    cpu.pc = out.symbols["main"];
    cpu.halted = false;
    while !cpu.halted {
        assert!(cpu.steps < 100_000, "Z80 timeout in second main");
        cpu.step(&mut hal);
    }
    assert_eq!(cpu.hl(), 11);
    assert!(cpu.iff1, "second main must exit cleanly without panic");
}

#[test]
fn z80_e2e_default_startup_init_and_reentrant_main() {
    let src = r#"
pub static mut X: u16 = 0x1000u16;
pub static mut Z: u8 = 0u8;

pub fn main() -> u16 {
    X = X + 1u16;
    Z = Z + 1u8;
    X + (Z as u16)
}
"#;
    let file = aun_front::Parser::parse_str(0, src).expect("parse");
    let prog = aun_front::Checker::check_and_lower(&file).expect("check");
    let out = compile_z80(&prog).expect("compile_z80");
    assert!(out.symbols.contains_key("__aun_start"));
    assert!(out.symbols.contains_key("__aun_startup_init"));

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);

    // 1st invocation from code_origin runs __aun_start -> __aun_startup_init -> main.
    cpu.sp = 0xF000;
    cpu.write8(0xFFFF, 0x76);
    cpu.push16(0xFFFF);
    cpu.pc = out.code_origin;
    cpu.halted = false;
    while !cpu.halted {
        assert!(cpu.steps < 100_000);
        cpu.step(&mut hal);
    }
    assert_eq!(cpu.hl(), 0x1002);

    // 2nd invocation directly at `main` must preserve mutated RAM state (not re-init globals).
    cpu.sp = 0xF000;
    cpu.write8(0xFFFF, 0x76);
    cpu.push16(0xFFFF);
    cpu.pc = out.symbols["main"];
    cpu.halted = false;
    while !cpu.halted {
        assert!(cpu.steps < 100_000);
        cpu.step(&mut hal);
    }
    assert_eq!(cpu.hl(), 0x1004);
}

#[test]
fn z80_e2e_issue38_stack_arg_extern_call_not_outlined() {
    let aun_src = r#"
        extern "asm" {
            fn _callee_stack_u8(ptr: u16 in HL, val: u8 in stack) clobbers(A, B, C, D, E, H, L, F);
        }

        static mut FLAG: u8 = 0u8;
        static mut LOG: u16 = 0u16;

        pub fn stage_hit(kind: u8) -> u8 {
            if kind == 1u8 {
                _callee_stack_u8(0xC800u16, 5u8);
                if FLAG != 0u8 { return 1u8; }
            } else {
                _callee_stack_u8(0xC800u16, 5u8);
                if FLAG != 0u8 { return 2u8; }
            }
            0u8
        }

        pub fn main() -> u16 {
            let r1: u8 = stage_hit(1u8);
            let a1: u16 = LOG;
            let r2: u8 = stage_hit(2u8);
            let a2: u16 = LOG;
            a1 + a2 + (r1 as u16) + (r2 as u16)
        }
    "#;
    // Exact SDCC --sdcccall(1) 1-byte stack arg callee-cleanup:
    // Before `call`: caller executed `push af; inc sp` -> SP decreases by 1, arg byte at [SP+0].
    // After `call`: return address at [SP+0..+1], arg byte at [SP+2].
    // Callee pops return addr (hl), reads arg byte + pops 1 byte (`dec sp; pop af`), jumps `(hl)`.
    let ext_s_exact = r#"
        .area _CODE
        .globl _callee_stack_u8
    _callee_stack_u8:
        ex de, hl       ; ptr in DE
        pop hl          ; return addr in HL
        dec sp          ; align so high byte of AF is the 1-byte stack arg
        pop af          ; A = stack arg, SP += 2 -> net SP += 1 (callee cleaned 1B arg)
        xor e
        xor d
        ld (LOG), a
        ld a, #1
        ld (FLAG), a
        jp (hl)
    "#;
    let prog = aun_front::compile_str(0, aun_src).expect("front");

    // 1. Verify `--format sdasz80` never places `_callee_stack_u8` inside `__aun_out_*`.
    let (sdas_txt, _, _) =
        aun_z80::compile_z80_sdasz80("issue38", &prog, CompileOptions::release()).expect("sdasz80");
    if let Some(pos) = sdas_txt.find("__aun_out_") {
        assert!(
            !sdas_txt[pos..].contains("_callee_stack_u8"),
            "outlined helper must never call stack-arg extern `_callee_stack_u8`:\n{sdas_txt}"
        );
    }

    // 2. Verify `--format bin` + Z80 execution preserves SP & return address cleanly.
    let ext = vec![aun_z80::ExternalAsm {
        name: "callee.s".to_string(),
        source: ext_s_exact.to_string(),
        owner_state: None,
        is_startup: false,
    }];
    let out = aun_z80::compile_z80_with_external_asms(&prog, &ext, CompileOptions::release())
        .expect("bin");
    if let Some(pos) = out.asm_listing.find("__aun_out_") {
        assert!(
            !out.asm_listing[pos..].contains("_callee_stack_u8"),
            "outlined helper in bin mode must never call `_callee_stack_u8`:\n{}",
            out.asm_listing
        );
    }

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
        assert!(cpu.steps < 50_000, "Z80 timeout/corrupt return on #38");
        cpu.step(&mut hal);
    }
    assert_eq!(
        cpu.sp, 0xF000,
        "SP must remain balanced across stack-arg calls"
    );
    // A = 5 ^ 0x00 ^ 0xC8 = 205; a1=205, a2=205, r1=1, r2=2 => 413
    assert_eq!(cpu.hl(), 413);
}

#[test]
fn z80_e2e_issue47_aggregate_by_value_returns() {
    let src = r#"
        struct S1 { a: u8 }
        struct S2 { a: u8, b: u8 }
        struct S3 { a: u8, b: u16 }
        struct S4 { a: u16, b: u16 }
        struct DiskOp {
            drv: u8,
            flags: u8,
            lba: u16,
            count: u16,
        }

        machine Loader {
            seq: u8,
            state Idle;
            state Ready { bias: u16 };
            initial Idle;
            transitions {
                Idle -> Ready;
            }

            on Idle {
                fn next_op(&mut self, lba: u16) -> DiskOp {
                    self.seq = self.seq +% 1u8;
                    DiskOp { drv: 0u8, flags: self.seq, lba: lba, count: 3u16 }
                }
            }
            on Ready {
                fn next_op(&mut self, lba: u16) -> DiskOp {
                    self.seq = self.seq +% 2u8;
                    DiskOp { drv: 1u8, flags: self.seq, lba: lba +% self.bias, count: 5u16 }
                }
            }
        }

        pub fn make_s1(v: u8) -> S1 { S1 { a: v } }
        pub fn make_s2(a: u8, b: u8) -> S2 { S2 { a: a, b: b } }
        pub fn make_s3(a: u8, b: u16) -> S3 { S3 { a: a, b: b } }
        pub fn make_s4(a: u16, b: u16) -> S4 { S4 { a: a, b: b } }

        pub fn make_op(drv: u8, lba: u16) -> DiskOp {
            if drv == 0u8 {
                return DiskOp { drv: 0u8, flags: 0x11u8, lba: lba, count: 1u16 };
            }
            DiskOp { drv: drv, flags: 0x22u8, lba: lba +% 10u16, count: 4u16 }
        }

        fn chain_op(drv: u8, lba: u16) -> DiskOp {
            return make_op(drv, lba);
        }

        pub fn make_op_cond(flag: bool) -> DiskOp {
            if flag {
                make_op(0u8, 0x0100u16)
            } else {
                make_op(2u8, 0x0200u16)
            }
        }

        pub fn make_arr3(x: u8) -> [u8; 3] {
            [x, x +% 1u8, x +% 2u8]
        }

        pub fn make_arr5(x: u8) -> [u8; 5] {
            [x, x +% 1u8, x +% 2u8, x +% 3u8, x +% 4u8]
        }

        pub fn main() -> u16 {
            let s1: S1 = make_s1(0x5Au8);
            if s1.a != 0x5Au8 { return 0xEE01u16; }

            let s2: S2 = make_s2(0x12u8, 0x34u8);
            if s2.a != 0x12u8 || s2.b != 0x34u8 { return 0xEE02u16; }

            let s3: S3 = make_s3(0x77u8, 0xCAFEu16);
            if s3.a != 0x77u8 || s3.b != 0xCAFEu16 { return 0xEE03u16; }

            let s4: S4 = make_s4(0x1122u16, 0x3344u16);
            if s4.a != 0x1122u16 || s4.b != 0x3344u16 { return 0xEE04u16; }

            let op0: DiskOp = make_op(0u8, 0x1234u16);
            if op0.drv != 0u8 || op0.flags != 0x11u8 || op0.lba != 0x1234u16 || op0.count != 1u16 {
                return 0xEE05u16;
            }

            let op1: DiskOp = chain_op(3u8, 0x0100u16);
            if op1.drv != 3u8 || op1.flags != 0x22u8 || op1.lba != 0x010Au16 || op1.count != 4u16 {
                return 0xEE06u16;
            }

            let opc: DiskOp = make_op_cond(false);
            if opc.drv != 2u8 || opc.lba != 0x020Au16 || opc.count != 4u16 {
                return 0xEE07u16;
            }

            if make_op(1u8, 50u16).lba != 60u16 {
                return 0xEE08u16;
            }

            let a3: [u8; 3] = make_arr3(10u8);
            let a5: [u8; 5] = make_arr5(20u8);
            if a3[0] != 10u8 || a3[2] != 12u8 || a5[0] != 20u8 || a5[4] != 24u8 {
                return 0xEE09u16;
            }

            let mut ldr: Loader = Loader::new();
            let m0: DiskOp = ldr.next_op(0x2000u16);
            if m0.drv != 0u8 || m0.flags != 1u8 || m0.lba != 0x2000u16 || m0.count != 3u16 {
                return 0xEE0Au16;
            }
            ldr.transit(Ready { bias: 0x0040u16 });
            let m1: DiskOp = ldr.next_op(0x2000u16);
            if m1.drv != 1u8 || m1.flags != 3u8 || m1.lba != 0x2040u16 || m1.count != 5u16 {
                return 0xEE0Bu16;
            }
            0x4747u16
        }
    "#;

    let prog = aun_front::compile_str(0, src).expect("front");
    aun_ir::verify::verify_program(&prog).expect("verify");

    for opts in [CompileOptions::debug(), CompileOptions::release()] {
        let out = aun_z80::compile_z80_with_options(&prog, &[], opts.clone()).expect("compile_z80");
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
            assert!(cpu.steps < 500_000, "Z80 timeout on #47");
            cpu.step(&mut hal);
        }
        assert_eq!(cpu.sp, 0xF000);
        assert_eq!(
            cpu.hl(),
            0x4747,
            "unexpected result 0x{:04X} (err code mismatch)",
            cpu.hl()
        );

        let (sdas, _, _) =
            compile_z80_sdasz80("issue47", &prog, opts).expect("compile_z80_sdasz80");
        assert!(
            sdas.contains("_make_op::"),
            "missing _make_op:: in sdasz80:\n{sdas}"
        );
        assert!(
            sdas.contains("_make_s4::"),
            "missing _make_s4:: in sdasz80:\n{sdas}"
        );
    }
}

#[test]
fn z80_e2e_issue59_reg_param2_and_peephole_spills() {
    let src = r#"
        static mut LOG: [u16; 8] = [0u16; 8];

        #[inline(never)]
        fn mix3_u8(a: u8, b: u8, c: u8) -> u16 {
            ((a as u16) * 3u16) +% ((b as u16) * 5u16) +% ((c as u16) * 7u16)
        }

        #[inline(never)]
        fn mix3_u16(a: u8, b: u16, c: u16) -> u16 {
            ((a as u16) +% b) ^ c
        }

        #[inline(never)]
        fn mix4_mixed(a: u8, b: u8, c: u16, d: u8) -> u16 {
            let t: u16 = mix3_u8(c as u8, b, d);
            t +% (a as u16) +% c
        }

        pub fn main() -> u16 {
            let mut acc: u16 = 0u16;
            let mut k: u8 = 1u8;
            while k <= 3u8 {
                let r1: u16 = mix3_u8(k, k +% 1u8, k +% 2u8);
                let r2: u16 = mix3_u16(k, r1, 0x00A5u16);
                let r3: u16 = mix4_mixed(k, k +% 3u8, r2, k +% 4u8);
                LOG[k as u16] = r3;
                acc = acc +% r1 +% r2 +% r3;
                k = k +% 1u8;
            }
            acc
        }
    "#;

    let prog = aun_front::compile_str(0, src).expect("front");
    let mut results = Vec::new();
    for (is_release, base_opts) in [
        (false, CompileOptions::debug()),
        (true, CompileOptions::release()),
    ] {
        let out = aun_z80::compile_z80_with_options(
            &prog,
            &[],
            CompileOptions {
                code_origin: 0x0100,
                ram_base: 0x9000,
                ..base_opts
            },
        )
        .expect("compile_z80");

        if is_release {
            // `mix3_u8` and `mix3_u16` have 3 register params (A/E/C or A/DE/BC) -> 0 RAM arg stores!
            let main_start = out.asm_listing.find("main:").unwrap();
            let main_asm = &out.asm_listing[main_start..];
            assert!(
                main_asm.contains("ld c,") || main_asm.contains("ld bc,"),
                "main should pass 3rd args in C/BC:\n{main_asm}"
            );
        }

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
            assert!(
                cpu.steps < 100_000,
                "Z80 timeout on #59 (release={is_release})"
            );
            cpu.step(&mut hal);
        }
        assert_eq!(cpu.sp, 0xBFFF);
        results.push(cpu.hl());
    }
    assert_eq!(results[0], results[1], "debug/release mismatch on #59");
}

#[test]
fn z80_e2e_saturating_mul_helpers_stay_within_static_stack_depth() {
    for ty in ["u8", "i8", "u16", "i16", "u32", "i32"] {
        let src = format!(
            "static mut A: {ty} = 0{ty};\nstatic mut B: {ty} = 0{ty};\n\
             pub fn main() {{ A = A *| B; }}\n"
        );
        let prog = aun_front::compile_str(0, &src).expect("front");
        let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
            .expect("compile_z80");
        let mut cpu = Z80::new();
        let mut hal = MockHal::default();
        cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
            .copy_from_slice(&out.resident_bin);
        // All-ones operands (-1 when signed) take the sign-negating paths of the helpers.
        for g in &out.globals {
            for i in 0..g.size {
                cpu.write8(g.addr + i, 0xFF);
            }
        }
        cpu.sp = 0xF000;
        cpu.write8(0xFFFF, 0x76);
        cpu.push16(0xFFFF);
        cpu.pc = *out.symbols.get("main").expect("main");
        let mut min_sp = cpu.sp;
        while !cpu.halted {
            assert!(cpu.steps < 100_000, "timeout ({ty})");
            cpu.step(&mut hal);
            if !cpu.halted {
                min_sp = min_sp.min(cpu.sp);
            }
        }
        let used = 0xF000 - min_sp;
        assert!(
            used <= out
                .max_stack_bytes
                .expect("complete final-code stack bound"),
            "{ty}: `*|` used {used} stack bytes, static bound is {}",
            out.max_stack_bytes
                .expect("complete final-code stack bound")
        );
    }
}

#[test]
fn z80_e2e_issue81_bc_pointer_survives_third_argument_load() {
    // HI sums to 6 and LO to 15; each callee also adds its integer arguments into `S`.
    let head = "struct Sp { trk: u8, sec: u8, nsec: u8 }\n\
        struct Cfg { col: u8, row: u16 }\n\
        const HI: Sp = Sp { trk: 1u8, sec: 2u8, nsec: 3u8 };\n\
        const LO: Sp = Sp { trk: 4u8, sec: 5u8, nsec: 6u8 };\n\
        const ARR: [Sp; 2] = [Sp { trk: 1u8, sec: 2u8, nsec: 3u8 }, Sp { trk: 4u8, sec: 5u8, nsec: 6u8 }];\n\
        static mut S: u16 = 0u16;\n\
        static mut F: u8 = 0u8;\n\
        static mut CFG: Cfg = Cfg { col: 0u8, row: 0u16 };\n\
        static mut CFG2: Cfg = Cfg { col: 0u8, row: 0u16 };\n\
        fn sum(p: &Sp) -> u16 { (p.trk as u16) +% (p.sec as u16) +% (p.nsec as u16) }\n";
    // (label, program body, `S` for F = 1, `S` for F = 0)
    let cases: &[(&str, &str, u16, u16)] = &[
        (
            "ref, u8, u8",
            "#[inline(never)] fn f(p: &Sp, a: u8, b: u8) { S = sum(p) +% (a as u16) +% (b as u16); }\n\
             pub fn main() { let c: bool = F != 0u8; f(if c { &HI } else { &LO }, 2u8, 20u8); }",
            28,
            37,
        ),
        (
            "ref, u8, u16",
            "#[inline(never)] fn f(p: &Sp, a: u8, b: u16) { S = sum(p) +% (a as u16) +% b; }\n\
             pub fn main() { let c: bool = F != 0u8; f(if c { &HI } else { &LO }, 2u8, 20u16); }",
            28,
            37,
        ),
        (
            "u8, ref, u8",
            "#[inline(never)] fn f(a: u8, p: &Sp, b: u8) { S = sum(p) +% (a as u16) +% (b as u16); }\n\
             pub fn main() { let c: bool = F != 0u8; f(2u8, if c { &HI } else { &LO }, 20u8); }",
            28,
            37,
        ),
        (
            "loop element pointer",
            "#[inline(never)] fn f(p: &Sp, a: u8, b: u8) { S = S +% sum(p) +% (a as u16) +% (b as u16); }\n\
             pub fn main() { S = 0u16; for i in 0u16..2u16 { let p: &Sp = &ARR[i]; f(p, 2u8, 20u8); f(p, 0u8, F); } }",
            88,
            86,
        ),
        (
            "caller holds its own pointer in IX",
            "#[inline(never)] fn f(p: &Sp, a: u8, b: u8) { S = S +% sum(p) +% (a as u16) +% (b as u16); }\n\
             #[inline(never)] fn g(cfg: &Cfg) { let c: bool = F != 0u8; f(if c { &HI } else { &LO }, 2u8, cfg.col); S = S +% cfg.row; }\n\
             pub fn main() { S = 0u16; CFG.col = 20u8; CFG.row = 100u16; CFG2.col = 20u8; CFG2.row = 100u16; g(if F != 0u8 { &CFG } else { &CFG2 }); }",
            128,
            137,
        ),
    ];

    for &(label, body, want_set, want_clear) in cases {
        let prog = aun_front::compile_str(0, &format!("{head}{body}")).expect("front");
        for (mode, opts) in [
            ("debug", CompileOptions::debug()),
            ("release", CompileOptions::release()),
        ] {
            let out = aun_z80::compile_z80_with_options(&prog, &[], opts).expect("compile_z80");
            let addr = |name: &str| out.globals.iter().find(|g| g.name == name).unwrap().addr;
            // A caller with its own `IX` must exchange, not reload, to keep it on the stack.
            if label == "caller holds its own pointer in IX" {
                assert!(
                    out.asm_listing.contains("ex (sp), ix"),
                    "expected `ex (sp), ix` [{mode}]\n{}",
                    out.asm_listing
                );
            }
            for (flag, want) in [(1u8, want_set), (0u8, want_clear)] {
                let mut cpu = Z80::new();
                let mut hal = MockHal::default();
                cpu.ram
                    [out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
                    .copy_from_slice(&out.resident_bin);
                cpu.write8(addr("F"), flag);
                cpu.sp = 0xF000;
                cpu.write8(0xFFFF, 0x76);
                cpu.push16(0xFFFF);
                cpu.pc = out.symbols["main"];
                while !cpu.halted {
                    assert!(cpu.steps < 100_000, "timeout: {label} [{mode}]");
                    cpu.step(&mut hal);
                }
                assert_eq!(cpu.sp, 0xF000, "stack imbalance: {label} [{mode}]");
                let s = addr("S") as usize;
                let got = u16::from_le_bytes([cpu.ram[s], cpu.ram[s + 1]]);
                assert_eq!(got, want, "{label} [{mode}] F={flag}\n{}", out.asm_listing);
            }
        }
    }
}

#[test]
fn z80_e2e_issue85_runtime_arithmetic_stays_within_static_stack_depth() {
    let mut cases = Vec::new();
    for ty in ["u8", "i8", "u16", "i16", "u32", "i32"] {
        for op in ["*%", "/", "%"] {
            cases.push((ty.to_string(), format!("0{ty}"), format!("A {op} B")));
        }
    }
    for ty in [
        "fixed<u8, 4>",
        "fixed<i8, 4>",
        "fixed<u16, 8>",
        "fixed<i16, 8>",
    ] {
        for op in ["*%", "/"] {
            cases.push((ty.to_string(), "0.0".to_string(), format!("A {op} B")));
        }
    }
    for ty in ["u16", "i16"] {
        let wide = if ty == "u16" { "u32" } else { "i32" };
        cases.push((
            ty.to_string(),
            format!("0{ty}"),
            format!("((A as {wide}) *% (B as {wide})) as {ty}"),
        ));
    }
    for (ty, zero, expression) in cases {
        let src = format!(
            "static mut A: {ty} = {zero}; static mut B: {ty} = {zero}; pub fn main() {{ A = {expression}; }}"
        );
        let prog = aun_front::compile_str(0, &src).expect("front");
        for opts in [CompileOptions::debug(), CompileOptions::release()] {
            let out = aun_z80::compile_z80_with_options(&prog, &[], opts).expect("z80");
            let mut cpu = Z80::new();
            let mut hal = MockHal::default();
            cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
                .copy_from_slice(&out.resident_bin);
            for g in &out.globals {
                for i in 0..g.size {
                    cpu.write8(g.addr + i, 0xFF);
                }
            }
            cpu.sp = 0xF000;
            cpu.write8(0xFFFF, 0x76);
            cpu.push16(0xFFFF);
            cpu.pc = out.symbols["main"];
            let mut min_sp = cpu.sp;
            while !cpu.halted {
                assert!(cpu.steps < 100_000, "{ty}: {expression} timed out");
                cpu.step(&mut hal);
                if !cpu.halted {
                    min_sp = min_sp.min(cpu.sp);
                }
            }
            let used = 0xF000 - min_sp;
            assert!(
                used <= out
                    .max_stack_bytes
                    .expect("complete final-code stack bound"),
                "{ty}: {expression} used {used} bytes, bound {}",
                out.max_stack_bytes
                    .expect("complete final-code stack bound")
            );
        }
    }
}

#[test]
fn z80_e2e_issue85_helper_stack_overflow_is_rejected_in_both_formats() {
    let src = r#"
        target t : z80 {
            space MainRam @ 0x0100..0x7FFF;
            stack MainStack @ 0x7FF8..0x7FFF;
        }
        static mut A: u32 = 0u32;
        static mut B: u32 = 0u32;
        pub fn main() { A = A *% B; }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front");
    let bin_err =
        aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release()).unwrap_err();
    let sdas_err = compile_z80_sdasz80("stack", &prog, CompileOptions::release()).unwrap_err();
    for err in [bin_err, sdas_err] {
        assert!(
            err.contains("exceeds stack `MainStack` budget (8 bytes)"),
            "{err}"
        );
    }
}

#[test]
fn z80_e2e_issue90_pool_iteration_none_and_alloc_or_panic() {
    // Capacities on both sides of the single-byte bitmap specialization.
    for cap in [3u8, 8, 9, 20] {
        let src = format!(
            r#"
            struct E {{ v: u8, w: u16 }}
            static mut P: Pool<E, {cap}>;
            static mut FULL: u8;
            static mut SUM: u16;
            static mut ORDER: u16;
            pub fn main() {{
                for i in 0u8..{cap}u8 {{ P.alloc_or_panic(E {{ v: i, w: i as u16 }}); }}
                FULL = if P.alloc(E {{ v: 0u8, w: 0u16 }}) == Handle::NONE {{ 1u8 }} else {{ 0u8 }};
                for h in P.iter_handles() {{
                    if P.get(h).v % 3u8 == 0u8 {{ P.free(h); }}
                }}
                for item in P.iter_mut() {{ item.w = item.w +% 100u16; }}
                SUM = 0u16;
                ORDER = 0u16;
                for h in P.iter_handles() {{
                    SUM = SUM +% P.get(h).w;
                    ORDER = ORDER *% 31u16 +% (P.get(h).v as u16);
                }}
            }}
            pub fn overfill() {{
                for i in 0u8..={cap}u8 {{ P.alloc_or_panic(E {{ v: i, w: 0u16 }}); }}
            }}
        "#
        );
        let live = || (0..u16::from(cap)).filter(|i| i % 3 != 0);
        let sum = live().fold(0u16, |a, i| a.wrapping_add(i + 100));
        let order = live().fold(0u16, |a, i| a.wrapping_mul(31).wrapping_add(i));
        let p = aun_front::compile_str(0, &src).expect("front");
        for (mode, opts) in [
            ("debug", CompileOptions::debug()),
            ("release", CompileOptions::release()),
        ] {
            let out = aun_z80::compile_z80_with_options(&p, &[], opts)
                .unwrap_or_else(|e| panic!("cap {cap} [{mode}]: {e}"));
            let mut cpu = Z80::new();
            let mut hal = MockHal::default();
            cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
                .copy_from_slice(&out.resident_bin);
            let addr = |name: &str| out.globals.iter().find(|g| g.name == name).unwrap().addr;
            cpu.call(&mut hal, out.symbols["main"], 0, 200_000);
            let read16 = |cpu: &Z80, a: u16| u16::from_le_bytes([cpu.read8(a), cpu.read8(a + 1)]);
            assert_eq!(cpu.read8(addr("FULL")), 1, "cap {cap} [{mode}]");
            assert_eq!(read16(&cpu, addr("SUM")), sum, "cap {cap} [{mode}]");
            assert_eq!(read16(&cpu, addr("ORDER")), order, "cap {cap} [{mode}]");

            // `alloc_or_panic` on a full pool traps in debug and release alike.
            let pool = addr("P");
            for byte in 0..u16::from(cap).div_ceil(8) {
                cpu.write8(pool + u16::from(cap) * 3 + byte, 0);
            }
            cpu.halted = false;
            cpu.sp = 0xF000;
            cpu.write8(0xFFFF, 0x76);
            cpu.push16(0xFFFF);
            cpu.pc = out.symbols["overfill"];
            while !cpu.halted && cpu.pc != out.symbols["__aun_panic"] {
                assert!(cpu.steps < 500_000, "timeout: cap {cap} [{mode}]");
                cpu.step(&mut hal);
            }
            assert!(!cpu.halted, "overfill must trap: cap {cap} [{mode}]");
            assert_eq!(cpu.a, 2, "InvalidHandle: cap {cap} [{mode}]");
        }
    }
}

#[test]
fn z80_e2e_issue102_pool_free_runs_on_exit() {
    let src = r#"
        static mut TRACE: [u16; 4];
        static mut LOG: u16;
        machine M {
            state Idle { x: u8 };
            state Busy {
                y: u8,
                state Working { z: u8 };
                state Waiting { w: u8 };
                initial Working;
            };
            state Quiet { q: u8 };
            initial Idle;
            transitions { Idle -> Busy::Working; Idle -> Busy::Waiting; Idle -> Quiet; }
            on Idle { fn on_exit(&mut self) { LOG = LOG *% 10u16 +% 9u16; } }
            on Busy { fn on_exit(&mut self) { LOG = LOG *% 10u16 +% 3u16; } }
            on Busy::Working { fn on_exit(&mut self) { LOG = LOG *% 10u16 +% (self.z as u16); } }
        }
        static mut P: Pool<M, 4>;
        static mut IDS: [u8; 4];
        fn setup() {
            for i in 0u8..4u8 { P.alloc_or_panic(M::new()); }
            let mut n: u8 = 0u8;
            for h in P.iter_handles() {
                if n == 1u8 { P.get_mut(h).transit(Busy::Working { y: 1u8, z: 2u8 }); }
                if n == 2u8 { P.get_mut(h).transit(Busy::Waiting { y: 1u8, w: 4u8 }); }
                if n == 3u8 { P.get_mut(h).transit(Quiet { q: 5u8 }); }
                n = n +% 1u8;
            }
        }
        pub fn main() {
            setup();
            let mut n: u8 = 0u8;
            for h in P.iter_handles() {
                LOG = 0u16;
                P.free(h);
                TRACE[n] = LOG;
                n = n +% 1u8;
            }
        }
        pub fn double_free() {
            let h = P.alloc_or_panic(M::new());
            P.free(h);
            LOG = 0u16;
            P.free(h);
        }
    "#;
    let p = aun_front::compile_str(0, src).expect("front");
    for (mode, opts) in [
        ("debug", CompileOptions::debug()),
        ("release", CompileOptions::release()),
    ] {
        let out = aun_z80::compile_z80_with_options(&p, &[], opts)
            .unwrap_or_else(|e| panic!("[{mode}]: {e}"));
        let mut cpu = Z80::new();
        let mut hal = MockHal::default();
        cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
            .copy_from_slice(&out.resident_bin);
        let addr = |name: &str| out.globals.iter().find(|g| g.name == name).unwrap().addr;
        let read16 = |cpu: &Z80, a: u16| u16::from_le_bytes([cpu.read8(a), cpu.read8(a + 1)]);
        cpu.call(&mut hal, out.symbols["main"], 0, 100_000);
        let trace: Vec<u16> = (0..4)
            .map(|i| read16(&cpu, addr("TRACE") + i * 2))
            .collect();
        assert_eq!(trace, [9, 23, 3, 0], "[{mode}]");

        if mode == "debug" {
            cpu.halted = false;
            cpu.sp = 0xF000;
            cpu.write8(0xFFFF, 0x76);
            cpu.push16(0xFFFF);
            cpu.pc = out.symbols["double_free"];
            while !cpu.halted && cpu.pc != out.symbols["__aun_panic"] {
                assert!(cpu.steps < 200_000, "timeout [{mode}]");
                cpu.step(&mut hal);
            }
            assert!(!cpu.halted, "double free must trap [{mode}]");
            assert_eq!(cpu.a, 2, "InvalidHandle [{mode}]");
            assert_eq!(
                read16(&cpu, addr("LOG")),
                0,
                "no hook runs for a freed slot [{mode}]"
            );
        }
    }
}

#[test]
fn z80_e2e_issue109_proven_enum_values_remove_only_impossible_fallbacks() {
    let source = r#"
        enum Scene: u8 { A = 0, B = 2, C = 5, D = 9 }
        static mut SC: Scene = Scene::A;
        pub fn set_scene(n: u8) {
            if n == 0u8 { SC = Scene::A; }
            else if n == 1u8 { SC = Scene::B; }
            else if n == 2u8 { SC = Scene::C; }
            else { SC = Scene::D; }
        }
        pub fn known() -> u16 {
            match SC { Scene::A => 10u16, Scene::B => 20u16, Scene::C => 30u16, Scene::D => 40u16 }
        }
        pub fn selected(n: u8) -> u16 {
            let s: Scene = if n == 0u8 { Scene::B } else { Scene::D };
            match s { Scene::A => 10u16, Scene::B => 20u16, Scene::C => 30u16, Scene::D => 40u16 }
        }
        pub fn guarded(n: u8) -> u16 {
            if n != 0u8 && n != 2u8 && n != 5u8 && n != 9u8 { return 99u16; }
            match (n as Scene) { Scene::A => 10u16, Scene::B => 20u16, Scene::C => 30u16, Scene::D => 40u16 }
        }
        pub fn untrusted(n: u8) -> u16 {
            match (n as Scene) { Scene::A => 10u16, Scene::B => 20u16, Scene::C => 30u16, Scene::D => 40u16 }
        }
    "#;
    let p = aun_front::compile_str(0, source).expect("front");
    let mut optimized = p.clone();
    aun_ir::opt::optimize_program(&mut optimized);
    aun_ir::verify::verify_program(&optimized).expect("optimized MIR");
    for name in ["known", "selected", "guarded", "untrusted"] {
        let f = optimized.functions.iter().find(|f| f.name == name).unwrap();
        let traps = f.blocks.iter().flat_map(|b| &b.insts).any(|i| {
            matches!(
                i,
                aun_ir::IrInst::Panic {
                    code: aun_ir::PanicCode::InvalidEnum,
                    ..
                }
            )
        });
        assert_eq!(traps, name == "untrusted", "{name}: {f:#?}");
    }
    for opts in [CompileOptions::debug(), CompileOptions::release()] {
        let out = aun_z80::compile_z80_with_options(&p, &[], opts).unwrap();
        let mut cpu = Z80::new();
        let mut hal = MockHal::default();
        cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
            .copy_from_slice(&out.resident_bin);
        for n in 0..=255u16 {
            cpu.a = n as u8;
            cpu.call(&mut hal, out.symbols["set_scene"], 0, 100_000);
            cpu.call(&mut hal, out.symbols["known"], 0, 100_000);
            assert_eq!(
                cpu.hl(),
                match n {
                    0 => 10,
                    1 => 20,
                    2 => 30,
                    _ => 40,
                }
            );
            cpu.a = n as u8;
            cpu.call(&mut hal, out.symbols["selected"], 0, 100_000);
            assert_eq!(cpu.hl(), if n == 0 { 20 } else { 40 });
            cpu.a = n as u8;
            cpu.call(&mut hal, out.symbols["guarded"], 0, 100_000);
            assert_eq!(
                cpu.hl(),
                match n {
                    0 => 10,
                    2 => 20,
                    5 => 30,
                    9 => 40,
                    _ => 99,
                }
            );
        }
    }
}

#[test]
fn z80_e2e_issue109_invalid_enum_calls_user_panic_handler_in_release_too() {
    let src = r#"
        enum Scene: u8 { A = 2, B = 9 }
        extern "asm" {
            fn __aun_panic(code: u8 in A, site: u16 in HL) clobbers();
        }
        pub fn dispatch(raw: u8) -> u16 {
            match (raw as Scene) { Scene::A => 10u16, Scene::B => 20u16 }
        }
        pub fn looped(raw: u8) -> u16 {
            let mut value: u8 = 0u8;
            for i in 0u16..(raw as u16) { value = value +% 1u8; }
            match (value as Scene) { Scene::A => 10u16, Scene::B => 20u16 }
        }
    "#;
    // Terminal test handler: save the ABI arguments and finish at the harness
    // sentinel. A real handler may report the fault, reset or stop the machine.
    let handler = "__aun_panic:\n ld (0x9000), a\n ld (0x9001), hl\n jp 0xFFFF\n";
    let p = aun_front::compile_str(0, src).unwrap();
    let site_for = |entry: &str| {
        p.functions
            .iter()
            .filter(|f| f.name == entry)
            .flat_map(|f| &f.blocks)
            .flat_map(|b| &b.insts)
            .find_map(|i| {
                if let aun_ir::IrInst::Panic {
                    code: aun_ir::PanicCode::InvalidEnum,
                    site_id,
                } = i
                {
                    Some(*site_id)
                } else {
                    None
                }
            })
            .unwrap()
    };
    for opts in [CompileOptions::debug(), CompileOptions::release()] {
        let out = aun_z80::compile_z80_with_options(&p, &[handler], opts).unwrap();
        for entry in ["dispatch", "looped"] {
            for raw in 0..=255u16 {
                let mut cpu = Z80::new();
                let mut hal = MockHal::default();
                cpu.ram
                    [out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
                    .copy_from_slice(&out.resident_bin);
                cpu.a = raw as u8;
                cpu.call(&mut hal, out.symbols[entry], 0, 100_000);
                if raw == 2 || raw == 9 {
                    assert_eq!(cpu.hl(), if raw == 2 { 10 } else { 20 });
                    assert_eq!(cpu.read8(0x9000), 0);
                } else {
                    assert_eq!(cpu.read8(0x9000), aun_ir::PanicCode::InvalidEnum as u8);
                    let reported = u16::from_le_bytes([cpu.read8(0x9001), cpu.read8(0x9002)]);
                    assert_eq!(reported, site_for(entry));
                }
            }
        }
    }
}

#[test]
fn z80_e2e_issue596_global_struct_lit_with_array_in_place_no_temp_ram() {
    let src = r#"
        struct Big {
            a: u8,
            pad: [u8; 60],
            b: [u8; 6],
            c: u8,
        }
        static mut G: Big;

        pub fn init_in_place() {
            G = Big { a: 1u8, b: [1u8, 2u8, 3u8, 4u8, 5u8, 6u8], c: 9u8, .. };
        }

        pub fn init_ptr_in_place(p: &mut Big) {
            *p = Big { a: 2u8, b: [10u8, 20u8, 30u8, 40u8, 50u8, 60u8], c: 7u8, .. };
        }

        pub fn self_ref_uses_temp() {
            // Non-scalar field `b` reads `G.a`, so must preserve old `G.a` before zeroing `G`.
            G = Big { a: G.c, b: [G.a, 2u8, 3u8, 4u8, 5u8, 6u8], c: 11u8, .. };
        }

        pub fn test_all() -> u16 {
            G.pad[30] = 0xAAu8;
            init_in_place();
            let s1: u16 = (G.a as u16)
                + (G.pad[30] as u16)
                + (G.b[0] as u16)
                + (G.b[5] as u16)
                + (G.c as u16);
            // s1 = 1 + 0 + 1 + 6 + 9 = 17
            self_ref_uses_temp();
            // After self_ref_uses_temp: a = old c (9), b[0] = old a (1), c = 11
            let s2: u16 = (G.a as u16) + (G.b[0] as u16) + (G.c as u16);
            // s2 = 9 + 1 + 11 = 21
            G.pad[10] = 0x55u8;
            init_ptr_in_place(&mut G);
            let s3: u16 = (G.a as u16)
                + (G.pad[10] as u16)
                + (G.b[0] as u16)
                + (G.b[5] as u16)
                + (G.c as u16);
            // s3 = 2 + 0 + 10 + 60 + 7 = 79
            s1 + s2 * 100u16 + s3 * 10u16
        }
    "#;
    let p = aun_front::compile_str(0, src).expect("compile_str should succeed");
    let out = aun_z80::compile_z80_with_options(&p, &[], CompileOptions::release())
        .expect("compile_z80_with_options should succeed");

    let f_init = out
        .fn_frames
        .iter()
        .find(|f| f.name == "init_in_place")
        .expect("init_in_place frame");
    assert_eq!(
        f_init.locals_size, 0,
        "issue #596: init_in_place must not allocate a 68-byte struct temp in Uchiguri RAM; got {}B\nasm:\n{}",
        f_init.locals_size, out.asm_listing
    );
    let f_ptr = out
        .fn_frames
        .iter()
        .find(|f| f.name == "init_ptr_in_place")
        .expect("init_ptr_in_place frame");
    assert!(
        f_ptr.locals_size < 68,
        "issue #596: init_ptr_in_place must not allocate a 68-byte struct temp in Uchiguri RAM; got {}B\nasm:\n{}",
        f_ptr.locals_size,
        out.asm_listing
    );

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["test_all"], 0, 200_000);
    assert_eq!(cpu.hl(), 17 + 21 * 100 + 79 * 10);
}

#[test]
fn z80_e2e_issue594_same_overlay_private_reg_param2_extra_and_ix_in_reg() {
    let src = r#"
        target ovl594 : z80 {
            space MainRam : flat @ 0x0100..0xBFFF;
            stack MainStack @ 0xBF00..0xBFFF;
            on_swap(ops: &const [LoadOp]) => noop_swap(ops);
        }

        struct Obj {
            x: u8,
            y: u8,
            vx: u8,
            vy: u8,
            flags: u8,
        }
        static mut OBJ: Obj = Obj { x: 1u8, y: 2u8, vx: 3u8, vy: 4u8, flags: 0u8 };
        static mut OBJ2: Obj = Obj { x: 1u8, y: 2u8, vx: 3u8, vy: 4u8, flags: 0u8 };
        static mut ACC: u8 = 0u8;

        fn noop_swap(ops: &const [LoadOp]) {
            let _ = ops.len();
        }

        impl Game::StageA {
            #[inline(never)]
            fn ovl_five_args(a: u8, b: u8, c: u8, d: u8, e: u8) -> u8 {
                ACC = ACC +% a +% b +% c +% d +% e;
                ACC
            }

            #[inline(never)]
            fn ovl_mut_obj(p: &mut Obj, k: u8) -> u8 {
                p.x = p.x +% k;
                p.y = p.y +% p.vx;
                p.vx = p.vx +% 1u8;
                p.vy = p.vy +% k;
                p.flags = p.flags ^ k;
                p.x +% p.y +% p.vx +% p.vy +% p.flags
            }

            #[inline(never)]
            #[export("ovl_pub_three")]
            fn ovl_pub_three(a: u8, b: u8, c: u8) -> u8 {
                a +% b +% c
            }
        }

        machine Game {
            state Idle;
            #[swap_boundary]
            state StageA;
            transitions {
                Idle -> StageA;
                StageA -> Idle;
            }
            on Idle {}
            on StageA {
                fn tick(&mut self, seed: u8) -> u8 {
                    let r1: u8 = ovl_five_args(seed, 10u8, 20u8, 30u8, 40u8);
                    let r2: u8 = ovl_five_args(r1, 1u8, 2u8, 3u8, 4u8);
                    let r3: u8 = ovl_five_args(r2, 5u8, 6u8, 7u8, 8u8);
                    let r4: u8 = ovl_mut_obj(if seed == 255u8 { &mut OBJ2 } else { &mut OBJ }, 2u8);
                    let r5: u8 = ovl_pub_three(1u8, 2u8, 3u8);
                    r3 +% r4 +% r5
                }
            }
        }
        static mut GAME: Game = Game::Idle;

        pub fn run(seed: u8) -> u8 {
            GAME.transit(StageA);
            GAME.tick(seed)
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front");
    let opt = aun_ir::pipeline::prepare(
        &prog,
        aun_ir::TargetArch::Z80,
        &aun_ir::pipeline::PrepareOptions::from_checks(
            true, false, false, false, false, false, false,
        ),
    )
    .into_program();
    let analysis = aun_z80::analysis::ProgramAnalysis::analyze(&opt);

    let find_fa = |name: &str| {
        let idx = opt
            .functions
            .iter()
            .position(|f| f.name == name || f.name.ends_with(&format!("::{name}")))
            .unwrap_or_else(|| panic!("missing fn {name}"));
        &analysis.fns[idx]
    };

    let fa_five = find_fa("ovl_five_args");
    assert!(
        fa_five.uses_reg_param2,
        "issue #594: private same-overlay ovl_five_args must enable uses_reg_param2"
    );
    assert!(
        !fa_five.extra_reg_params.is_empty(),
        "issue #594: private same-overlay ovl_five_args must enable extra_reg_params"
    );

    let fa_obj = find_fa("ovl_mut_obj");
    assert!(
        fa_obj.ix_in_reg,
        "issue #594: private same-overlay ovl_mut_obj must pass &mut Obj in IX"
    );

    let fa_pub = find_fa("ovl_pub_three");
    assert!(
        !fa_pub.uses_reg_param2,
        "public overlay fn ovl_pub_three must keep standard ABI (uses_reg_param2 == false)"
    );

    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("z80 release");
    let ovl = out
        .overlays
        .iter()
        .find(|o| o.state_name.contains("StageA"))
        .expect("StageA overlay");

    // Verify runtime execution on Z80 with StageA overlay loaded into RAM.
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.ram[ovl.origin as usize..ovl.origin as usize + ovl.bin.len()].copy_from_slice(&ovl.bin);
    if let Some(&init_addr) = out.symbols.get("__aun_startup_init") {
        cpu.call(&mut hal, init_addr, 0, 50_000);
    }
    cpu.a = 5;
    cpu.call(&mut hal, out.symbols["run"], 0, 200_000);
    // ACC after r1: 5+10+20+30+40 = 105
    // ACC after r2: 105 + 105 + 1+2+3+4 = 220
    // ACC after r3: 220 + 220 + 5+6+7+8 = 466 & 0xFF = 210
    // OBJ after ovl_mut_obj(2): x=3, y=5, vx=4, vy=6, flags=2 -> r4 = 20
    // r5 = 1+2+3 = 6
    // total = (210 + 20 + 6) & 0xFF = 236
    assert_eq!(
        cpu.a, 236,
        "issue #594 runtime mismatch!\nOVL:\n{}",
        ovl.asm_listing
    );
}

#[test]
fn z80_e2e_issue597_no_dead_push_pop_and_clean_sequential_hl_walk() {
    let src = r#"
        target test597 : z80 {
            space MainRam : flat @ 0x0100..0xBFFF;
            stack MainStack @ 0xBF00..0xBFFF;
        }
        static mut A: [u8; 3] = [10u8, 0u8, 5u8];
        #[inline(never)]
        pub fn s5a_dec3(a: &mut [u8; 3]) {
            a[0] = a[0] -| 1u8;
            a[1] = a[1] -| 1u8;
            a[2] = a[2] -| 1u8;
        }
        pub fn main() -> u8 {
            s5a_dec3(&mut A);
            A[0] +% A[1] +% A[2]
        }
    "#;
    for goal in [aun_ir::OptGoal::Size, aun_ir::OptGoal::Speed] {
        let mut prog = aun_front::compile_str(0, src).expect("front #597");
        prog.opt_goal = goal;
        let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
            .expect("z80 #597");
        let body: String = out
            .asm_listing
            .lines()
            .skip_while(|l| l.trim() != "s5a_dec3:")
            .skip(1)
            .take_while(|l| !l.trim().ends_with(':') || l.trim().starts_with("s5a_dec3_"))
            .collect::<Vec<_>>()
            .join("\n");
        assert!(
            !body.contains("push") && !body.contains("pop") && !body.contains("__aun_ram"),
            "issue #597 ({goal:?}): s5a_dec3 must walk (hl) with inc hl without push/pop or RAM traffic:\n{body}"
        );
        assert_eq!(
            body.matches("inc hl").count(),
            2,
            "issue #597 ({goal:?}): expected exactly 2 inc hl steps in 3-element walk:\n{body}"
        );
        let mut cpu = Z80::new();
        let mut hal = MockHal::default();
        cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
            .copy_from_slice(&out.resident_bin);
        if let Some(&init_addr) = out.symbols.get("__aun_startup_init") {
            cpu.call(&mut hal, init_addr, 0, 50_000);
        }
        cpu.call(&mut hal, out.symbols["main"], 0, 100_000);
        assert_eq!(
            cpu.a, 13,
            "issue #597 ({goal:?}) runtime mismatch (expected 9+0+4=13):\n{body}"
        );
    }
}

#[test]
fn z80_e2e_issue599_fold_addr_of_fixed_global_plus_const() {
    let src = r#"
        target test599 : z80 {
            space MainRam : flat @ 0x0100..0xBFFF;
            stack MainStack @ 0xBF00..0xBFFF;
        }
        static mut ANIM_PACK: [u8; 8192] @ 0xD100;
        const SUBFLIP_OFF: u16 = 0x1040u16;

        #[inline(never)]
        pub fn compute_src(idx: u8) -> u16 {
            addr_of(ANIM_PACK) +% SUBFLIP_OFF +% ((idx as u16) << 1u16)
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front #599");
    let out =
        aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release()).expect("z80 #599");
    let body: String = out
        .asm_listing
        .lines()
        .skip_while(|l| l.trim() != "compute_src:")
        .skip(1)
        .take_while(|l| !l.trim().ends_with(':') || l.trim().starts_with("compute_src_"))
        .collect::<Vec<_>>()
        .join("\n");
    assert!(
        body.contains("0xE140"),
        "issue #599: addr_of(0xD100) +% 0x1040 must constant-fold to 0xE140:\n{body}"
    );
    assert!(
        !body.contains("0xD100") && !body.contains("0x1040") && !body.contains("__aun_ram"),
        "issue #599: must not emit runtime 0xD100 + 0x1040 or __aun_ram spill:\n{body}"
    );
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.a = 5;
    cpu.call(&mut hal, out.symbols["compute_src"], 0, 50_000);
    assert_eq!(cpu.hl(), 0xE140 + 10);
}

#[test]
fn z80_e2e_issue604_zero_one_select_to_add_imm() {
    let src = r#"
        #[inline(never)]
        pub fn sel_k_plus_1(x: u8) -> u8 {
            let is_s4: bool = ((x >> 2u8) & 1u8) != 0u8;
            if is_s4 { 3u8 } else { 2u8 }
        }

        #[inline(never)]
        pub fn sel_k_inv(flag: bool) -> u8 {
            if flag { 2u8 } else { 3u8 }
        }

        #[inline(never)]
        pub fn sel_k_plus_2(flag: bool) -> u8 {
            if flag { 4u8 } else { 2u8 }
        }

        #[inline(never)]
        pub fn sel_phi_k_plus_1(x: u8, y: u8) -> u8 {
            let is_s4: bool = ((x >> 2u8) & 1u8) != 0u8;
            let w: u8 = if is_s4 { 3u8 } else { 2u8 };
            w +% y
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front #604");
    let out =
        aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release()).expect("z80 #604");
    let fn_body = |name: &str| {
        out.asm_listing
            .lines()
            .skip_while(|l| l.trim() != format!("{name}:"))
            .skip(1)
            .take_while(|l| !l.trim().ends_with(':') || l.trim().starts_with(&format!("{name}_")))
            .collect::<Vec<_>>()
            .join("\n")
    };
    let b1 = fn_body("sel_k_plus_1");
    let b2 = fn_body("sel_k_inv");
    let b3 = fn_body("sel_k_plus_2");
    let b4 = fn_body("sel_phi_k_plus_1");
    let has_add2 = |b: &str| b.contains("add a, 0x02") || b.matches("inc a").count() >= 2;
    assert!(
        has_add2(&b1) && !b1.contains("jr ") && !b1.contains("jp "),
        "issue #604: sel_k_plus_1 must lower to branchless +2:\n{b1}"
    );
    assert!(
        b2.contains("xor 0x01") && has_add2(&b2) && !b2.contains("jr ") && !b2.contains("jp "),
        "issue #604: sel_k_inv must lower to branchless xor 0x01; +2:\n{b2}"
    );
    assert!(
        b3.contains("add a, a") && has_add2(&b3) && !b3.contains("jr ") && !b3.contains("jp "),
        "issue #604: sel_k_plus_2 must lower to branchless add a, a; +2:\n{b3}"
    );
    assert!(
        has_add2(&b4) && !b4.contains("jr ") && !b4.contains("jp "),
        "issue #604: sel_phi_k_plus_1 must lower to branchless +2:\n{b4}"
    );

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    for x in 0..16u8 {
        cpu.a = x;
        cpu.call(&mut hal, out.symbols["sel_k_plus_1"], 0, 50_000);
        assert_eq!(cpu.a, if ((x >> 2) & 1) != 0 { 3 } else { 2 });

        cpu.a = x;
        cpu.e = 10;
        cpu.call(&mut hal, out.symbols["sel_phi_k_plus_1"], 0, 50_000);
        assert_eq!(
            cpu.a,
            (if ((x >> 2) & 1) != 0 { 3u8 } else { 2u8 }).wrapping_add(10)
        );
    }
    for flag in [0u8, 1u8] {
        cpu.a = flag;
        cpu.call(&mut hal, out.symbols["sel_k_inv"], 0, 50_000);
        assert_eq!(cpu.a, if flag != 0 { 2 } else { 3 });

        cpu.a = flag;
        cpu.call(&mut hal, out.symbols["sel_k_plus_2"], 0, 50_000);
        assert_eq!(cpu.a, if flag != 0 { 4 } else { 2 });
    }
}

#[test]
fn z80_e2e_issue608_bits_bool_write_emits_res_set_ix() {
    let src = r#"
#[bits]
struct TeleMeta {
    color: u8 in 0..=7,
    seen: bool,
    step: u8 in 0..=15,
}
struct TeleSlot {
    x: u8,
    y: u8,
    vx: u8,
    vy: u8,
    meta: TeleMeta,
    mask: u8,
}
static mut SLOTS: [TeleSlot; 6] = [TeleSlot {
    x: 0u8,
    y: 0u8,
    vx: 0u8,
    vy: 0u8,
    meta: TeleMeta { color: 0u8, seen: false, step: 0u8 },
    mask: 0u8,
}; 6];

#[inline(never)]
pub fn sweep_clear(erase_all: bool) {
    let mut i: u8 = 0u8;
    while i < 6u8 {
        if !erase_all && SLOTS[i].meta.seen {
            SLOTS[i].meta.seen = false;
        }
        i = i +% 1u8;
    }
}

#[inline(never)]
pub fn mark_seen(idx: u8 in 0..=5) {
    SLOTS[idx].meta.seen = true;
}

pub fn main() -> u8 {
    SLOTS[1u8].meta = TeleMeta { color: 5u8, seen: true, step: 9u8 };
    SLOTS[4u8].meta = TeleMeta { color: 2u8, seen: false, step: 3u8 };
    sweep_clear(false);
    if SLOTS[1u8].meta.seen || SLOTS[1u8].meta.color != 5u8 || SLOTS[1u8].meta.step != 9u8 {
        return 1u8;
    }
    mark_seen(4u8);
    if !SLOTS[4u8].meta.seen || SLOTS[4u8].meta.color != 2u8 || SLOTS[4u8].meta.step != 3u8 {
        return 2u8;
    }
    0u8
}
"#;
    let prog = aun_front::compile_str(0, src).expect("front #608");
    for vmir_only in [false, true] {
        let out = aun_z80::compile_z80_with_options(
            &prog,
            &[],
            CompileOptions {
                vmir_only,
                ..CompileOptions::release()
            },
        )
        .expect("z80 #608");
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
        let b_clear = fn_body("sweep_clear");
        assert!(
            b_clear.contains("res 3, (ix + 4)") || b_clear.contains("res 3, (hl)"),
            "issue #608: sweep_clear must emit res 3, (ix + 4) / (hl):\n{b_clear}"
        );
        assert!(
            b_clear.contains("bit 3, (ix + 4)") || b_clear.contains("bit 3, (hl)"),
            "issue #608: sweep_clear must emit bit 3, (ix + 4) / (hl):\n{b_clear}"
        );
        let b_mark = fn_body("mark_seen");
        assert!(
            b_mark.contains("set 3, (hl)") || b_mark.contains("set 3, (ix + 4)"),
            "issue #608: mark_seen must emit set 3, (hl) / (ix + 4):\n{b_mark}"
        );
        let mut cpu = Z80::new();
        let mut hal = MockHal::default();
        cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
            .copy_from_slice(&out.resident_bin);
        cpu.call(&mut hal, out.symbols["main"], 0, 200_000);
        assert_eq!(cpu.a, 0, "issue #608 runtime failed at check {}", cpu.a);
    }
}

#[test]
fn target_independent_fn_ptr_executes_on_z80_vm() {
    let src = r#"
        target pc88 : z80 {
            space MainRam @ 0x0100..0xBFFF;
            stack MainStack @ 0xBE00..0xBFFF;
        }

        #[stack(16)]
        type BinOp = fn(u8, u8) -> u8;

        fn add_op(a: u8, b: u8) -> u8 {
            let tmp: u8 = a +% b;
            tmp
        }

        fn sub_op(a: u8, b: u8) -> u8 {
            let tmp: u8 = a -% b;
            tmp
        }

        fn apply(op: BinOp, a: u8, b: u8) -> u8 {
            let saved: u8 = a +% 1u8;
            let res: u8 = op(a, b);
            res +% (saved -% a)
        }

        pub fn main() -> u16 {
            let r1: u8 = apply(add_op, 10u8, 5u8);
            let r2: u8 = apply(sub_op, 20u8, 7u8);
            ((r1 as u16) << 8u16) | (r2 as u16)
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front fn ptr z80");
    let out = aun_z80::compile_z80_with_options(
        &prog,
        &[],
        CompileOptions {
            code_origin: 0x0100,
            ram_base: 0x9000,
            ..CompileOptions::release()
        },
    )
    .expect("z80 fn ptr");
    assert!(
        out.max_stack_bytes.is_some(),
        "#[stack(16)] on target-independent fn ptr should keep static stack bounded: {:?}",
        out.stack_analysis.unknowns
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
        assert!(cpu.steps < 50_000, "Z80 timeout:\n{}", out.asm_listing);
        cpu.step(&mut hal);
    }
    assert_eq!(cpu.hl(), (16u16 << 8) | 14u16);
}

#[test]
fn level1_ref_return_executes_on_z80_vm() {
    let src = r#"
        target pc88 : z80 {
            space MainRam @ 0x0100..0xBFFF;
            stack MainStack @ 0xBE00..0xBFFF;
        }

        struct ByteVec4 {
            buf: [u8; 4],
            len: u8,
        }

        impl ByteVec4 {
            fn push(&mut self, v: u8) {
                if self.len < 4u8 {
                    self.buf[self.len] = v;
                    self.len = self.len +% 1u8;
                }
            }
            fn get_mut(&mut self, i: u8) -> &mut u8 {
                &mut self.buf[i]
            }
            fn as_mut_slice(&mut self) -> &mut [u8] {
                &mut self.buf[0..self.len]
            }
        }

        pub fn main() -> u8 {
            let mut v = ByteVec4 { .. };
            v.push(10u8);
            v.push(20u8);
            v.push(30u8);
            let p = v.get_mut(1u8);
            *p = *p +% 5u8;
            let sl = v.as_mut_slice();
            let mut sum: u8 = 0u8;
            for i in 0u8..3u8 {
                sum = sum +% sl[i];
            }
            sum
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front level1 z80");
    let out = aun_z80::compile_z80_with_options(
        &prog,
        &[],
        CompileOptions {
            code_origin: 0x0100,
            ram_base: 0x9000,
            ..CompileOptions::release()
        },
    )
    .expect("z80 level1");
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
        assert!(cpu.steps < 50_000, "Z80 timeout:\n{}", out.asm_listing);
        cpu.step(&mut hal);
    }
    assert_eq!(cpu.a, 65u8);
}
