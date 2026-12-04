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

    // Both copies must exist and have distinct Uchiguri frames:
    assert!(out.symbols.contains_key("shared_accum"));
    assert!(out.symbols.contains_key("shared_accum__isr_p0"));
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
            ldr.goto(Ready { bias: 0x0040u16 });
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
             pub fn main() { S = 0u16; CFG.col = 20u8; CFG.row = 100u16; g(&CFG); }",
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
                if n == 1u8 { P.get_mut(h).goto(Busy::Working { y: 1u8, z: 2u8 }); }
                if n == 2u8 { P.get_mut(h).goto(Busy::Waiting { y: 1u8, w: 4u8 }); }
                if n == 3u8 { P.get_mut(h).goto(Quiet { q: 5u8 }); }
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
fn z80_e2e_issue96_assert_facts_require_retained_checks() {
    let src = r#"
        static mut TOUCH:u8;
        pub fn masked(x:u16)->u16 { assert!(x < 16u16); x & 15u16 }
        pub fn across(x:u16)->u16 {
            assert!(x < 16u16);
            if (x & 1u16) == 0u16 { TOUCH=TOUCH+%1u8; }
            x % 16u16
        }
        pub fn changed(x:u16)->u16 {
            let mut y:u16=x;
            assert!(y < 16u16);
            y=y+%32u16;
            y & 15u16
        }
        pub fn before(x:u16)->u16 {
            let prior:u16=x & 15u16;
            assert!(x < 16u16);
            prior
        }
    "#;
    let p = aun_front::compile_str(0, src).unwrap();
    for enabled in [false, true] {
        let mut opt = p.clone();
        let mut config = aun_ir::opt::OptConfig::z80();
        config.assertions_enabled = enabled;
        aun_ir::opt::optimize_program_with_config(&mut opt, &config);
        aun_ir::verify::verify_program(&opt).unwrap();
        for name in ["masked", "across", "changed", "before"] {
            let f = opt.functions.iter().find(|f| f.name == name).unwrap();
            let consts: std::collections::HashMap<_, _> = f
                .blocks
                .iter()
                .flat_map(|b| &b.insts)
                .filter_map(|i| {
                    if let aun_ir::IrInst::ConstInt { dst, val, .. } = i {
                        Some((*dst, *val))
                    } else {
                        None
                    }
                })
                .collect();
            let mask = f.blocks.iter().flat_map(|b| &b.insts).any(|i| match i {
                aun_ir::IrInst::BinOp {
                    op: aun_ir::IrBinOp::BitAnd,
                    lhs,
                    rhs,
                    ..
                } => consts.get(lhs) == Some(&15) || consts.get(rhs) == Some(&15),
                aun_ir::IrInst::BinOp {
                    op: aun_ir::IrBinOp::Rem,
                    rhs,
                    ..
                } => consts.get(rhs) == Some(&16),
                _ => false,
            });
            // `across` still has its unrelated parity mask. `changed` refers to
            // a new value, and `before` precedes the assertion in the same BB.
            if name == "masked" || name == "across" {
                assert_eq!(mask, !enabled);
            }
            if name == "changed" || name == "before" {
                assert!(mask, "{name}: {f:#?}");
            }
            assert!(
                f.blocks
                    .iter()
                    .flat_map(|b| &b.insts)
                    .any(|i| matches!(i, aun_ir::IrInst::Assert { .. }))
            );
        }
    }
    let mut debug_no_checks = CompileOptions::debug();
    debug_no_checks.check_bounds = false;
    debug_no_checks.check_overflow = false;
    let mut release_overflow = CompileOptions::release();
    release_overflow.check_overflow = true;
    let single = aun_front::compile_str(
        0,
        "pub fn masked(x:u16)->u16 { assert!(x < 16u16); x & 15u16 }",
    )
    .unwrap();
    for opts in [
        CompileOptions::debug(),
        debug_no_checks,
        CompileOptions::release(),
        release_overflow,
    ] {
        let checks = !opts.release;
        let out = aun_z80::compile_z80_with_options(&p, &[], opts.clone()).unwrap();
        let (sdas, _, _) = aun_z80::compile_z80_sdasz80("assert_facts", &single, opts).unwrap();
        let masked = &sdas[sdas.find("\nmasked:").unwrap()..];
        let masked = &masked[..masked.find("\n\n").unwrap_or(masked.len())];
        assert!(
            !masked.contains("and #0x0F"),
            "assert!(x < 16u16) must fold x & 15u16 in both debug and release (checks={checks}):\n{masked}"
        );
        for name in ["masked", "across", "changed", "before"] {
            for x in (0..=255u16).chain([256, 1023, 32767, 65535]) {
                let mut cpu = Z80::new();
                let mut hal = MockHal::default();
                cpu.ram
                    [out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
                    .copy_from_slice(&out.resident_bin);
                if checks && x >= 16 {
                    cpu.sp = 0xF000;
                    cpu.push16(0xFFFF);
                    cpu.set_hl(x);
                    cpu.pc = out.symbols[name];
                    while !cpu.halted && cpu.pc != out.symbols["__aun_panic"] {
                        assert!(cpu.steps < 100_000);
                        cpu.step(&mut hal);
                    }
                    assert!(!cpu.halted, "{name}({x}) must trap");
                    assert_eq!(cpu.a, aun_ir::PanicCode::AssertionFailed as u8);
                } else if !checks && x >= 16 && (name == "masked" || name == "across") {
                    // Release treats `assert!(x < 16u16)` as an optimization assumption;
                    // out-of-contract inputs are outside the asserted domain.
                    continue;
                } else {
                    cpu.call(&mut hal, out.symbols[name], x, 100_000);
                    assert_eq!(cpu.hl(), x & 15, "{name}({x}) checks={checks}");
                }
            }
        }
    }
}

#[test]
fn z80_e2e_fourth_and_fifth_u8_params_use_b_and_d() {
    let src = r#"
        static mut LOG: [u8; 8] = [0u8; 8];
        const T: [u8; 4] = [11u8, 22u8, 33u8, 44u8];

        #[inline(never)]
        fn put(a: u8, b: u8, c: u8, d: u8, e: u8) {
            LOG[0u16] = a;
            LOG[1u16] = b;
            LOG[2u16] = c;
            LOG[3u16] = d;
            LOG[4u16] = e;
        }

        #[inline(never)]
        fn wide_first(p: u16, b: u8, c: u8, d: u8) {
            LOG[5u16] = (p as u8) +% b;
            LOG[6u16] = c;
            LOG[7u16] = d;
        }

        #[inline(never)]
        fn mix() -> u16 {
            let mut h: u16 = 0u16;
            for i in 0u8..8u8 {
                h = (h *% 31u16) +% (LOG[i as u16] as u16);
            }
            h
        }

        pub fn run(seed: u8) -> u16 {
            let mut h: u16 = 0u16;
            put(1u8, 2u8, 3u8, 4u8, 5u8);
            wide_first(0x1234u16, 1u8, 2u8, 3u8);
            h = h +% mix();
            put(6u8, 7u8, 8u8, 9u8, 10u8);
            wide_first(0x0102u16, 4u8, 5u8, 6u8);
            h = h +% mix();
            for i in 0u8..4u8 {
                let x: u8 = seed +% i;
                let y: u8 = x *% 3u8;
                put(i, x, y, y +% 1u8, T[i as u16]);
                wide_first(seed as u16, x, y, x ^ y);
                h = (h *% 7u16) +% mix() +% (x as u16) +% (y as u16);
            }
            put(1u8, 1u8, 1u8, 1u8, 1u8);
            put(2u8, 2u8, 2u8, 2u8, 2u8);
            h +% mix()
        }
    "#;
    let expected = |seed: u8| {
        let mix = |log: &[u8; 8]| {
            log.iter()
                .fold(0u16, |h, &v| h.wrapping_mul(31).wrapping_add(v.into()))
        };
        let mut log = [1, 2, 3, 4, 5, 0x35, 2, 3];
        let mut h = mix(&log);
        log = [6, 7, 8, 9, 10, 0x06, 5, 6];
        h = h.wrapping_add(mix(&log));
        for i in 0u8..4 {
            let x = seed.wrapping_add(i);
            let y = x.wrapping_mul(3);
            let t = [11, 22, 33, 44][usize::from(i)];
            log = [
                i,
                x,
                y,
                y.wrapping_add(1),
                t,
                seed.wrapping_add(x),
                y,
                x ^ y,
            ];
            h = h
                .wrapping_mul(7)
                .wrapping_add(mix(&log))
                .wrapping_add(x.into())
                .wrapping_add(y.into());
        }
        log[..5].fill(2);
        h.wrapping_add(mix(&log))
    };
    for (tag, opts) in [
        ("regarg_rel", CompileOptions::release()),
        ("regarg_dbg", CompileOptions::default()),
    ] {
        let (sdas, got) = run_seeds(tag, src, opts, &[0, 5, 200]);
        assert_eq!(got, [expected(0), expected(5), expected(200)], "{tag}");
        assert!(sdas.contains("ld b, #0x04"), "{tag}:\n{sdas}");
        assert!(sdas.contains("ld d, #0x05"), "{tag}:\n{sdas}");
        // A computed fourth argument waits on the stack until the first three are placed.
        assert!(sdas.contains("ex (sp), hl"), "{tag}:\n{sdas}");
    }
}

#[test]
fn z80_e2e_byte_sized_u16_locals_and_entry_param_shuffles() {
    let src = r#"
        static mut LINE: [u8; 44] = [0u8; 44];

        #[inline(never)]
        fn put(pos_in: u8, s: &const [u8]) {
            let mut pos: u8 = pos_in;
            let n: u16 = s.len();
            let mut i: u16 = 0u16;
            while i < n && pos < 44u8 {
                let ch: u8 = s[i];
                if ch == 0u8 {
                    i = n;
                } else {
                    LINE[pos as u16] = ch;
                    pos = pos +% 1u8;
                    i = i +% 1u16;
                }
            }
        }

        #[inline(never)]
        fn pick(a: u8, b: u8) -> u16 {
            // A byte-valued `u16` copied into another local must stay 16-bit.
            let t: u16 = if a != 0u8 { 2u16 } else if b != 0u8 { 1u16 } else { 0u16 };
            let u: u16 = t;
            (u << 8u16) +% t
        }

        #[inline(never)]
        fn row(r: u8, s: &const [u8], x: u8) -> u16 {
            ((r as u16) << 8u16) +% s.len() +% (x as u16)
        }

        #[inline(never)]
        fn sum() -> u16 {
            let mut h: u16 = 0u16;
            for i in 0u8..44u8 {
                h = (h *% 3u16) +% (LINE[i as u16] as u16);
            }
            h
        }

        pub fn run(seed: u8) -> u16 {
            for i in 0u8..44u8 {
                LINE[i as u16] = 0u8;
            }
            put(seed, b"HELLO");
            put(40u8, b"WORLD");
            put(2u8, b"A\x00B");
            put(9u8, b"");
            sum() +% pick(seed & 1u8, seed & 2u8) +% row(seed, b"xyz", seed)
        }
    "#;
    let expected = |seed: u8| {
        let mut line = [0u8; 44];
        let mut put = |pos: u8, s: &[u8]| {
            for (k, &ch) in s.iter().enumerate() {
                let p = usize::from(pos) + k;
                if p >= 44 || ch == 0 {
                    break;
                }
                line[p] = ch;
            }
        };
        put(seed, b"HELLO");
        put(40, b"WORLD");
        put(2, b"A\0B");
        let sum = line
            .iter()
            .fold(0u16, |h, &v| h.wrapping_mul(3).wrapping_add(v.into()));
        let t: u16 = if seed & 1 != 0 {
            2
        } else if seed & 2 != 0 {
            1
        } else {
            0
        };
        let row = (u16::from(seed) << 8) + 3 + u16::from(seed);
        sum.wrapping_add((t << 8) + t).wrapping_add(row)
    };
    for (tag, opts) in [
        ("narrow_rel", CompileOptions::release()),
        ("narrow_dbg", CompileOptions::default()),
    ] {
        let seeds = [0u8, 1, 2, 3, 41, 43, 44, 200];
        let (sdas, got) = run_seeds(tag, src, opts, &seeds);
        let want: Vec<u16> = seeds.iter().map(|&s| expected(s)).collect();
        assert_eq!(got, want, "{tag}");
        if tag == "narrow_rel" {
            // The byte-sized length is compared as a byte.
            let put = sdas
                .split("\nput:")
                .nth(1)
                .unwrap()
                .split("\n\n")
                .next()
                .unwrap();
            assert!(!put.contains("sbc hl"), "{put}");
        }
    }
}

#[test]
fn z80_e2e_issue104_child_machine_on_exit_and_pool_free() {
    let src = r#"
        static mut TRACE: [u16; 32];
        static mut LEN: u8;

        fn log(code: u16) {
            let i: u8 = LEN;
            TRACE[i as u16] = code;
            LEN = i +% 1u8;
        }

        machine Child {
            id: u8,
            state A;
            state B { v: u8 };
            initial A;
            transitions { A -> B; B -> A; }
            on A {
                fn on_enter(&mut self) { log(10u16 +% (self.id as u16)); }
                fn on_exit(&mut self) { log(20u16 +% (self.id as u16)); }
            }
            on B {
                fn on_exit(&mut self) { log(30u16 +% (self.id as u16) +% (self.v as u16)); }
            }
        }

        fn mk_child(id: u8) -> Child {
            let mut c: Child = Child::new();
            c.id = id;
            c
        }

        struct Wrapper {
            mid: Child,
            arr: [Child; 2],
        }

        machine Parent {
            shared_c: Child,
            state Idle;
            state Busy {
                first: Child,
                wrap: Wrapper,
            };
            state InGame {
                hud: Child,
                state Stage1 { boss: Child };
                state Stage2;
                initial Stage1;
            };
            initial Idle;
            transitions {
                Idle -> Busy;
                Busy -> Idle;
                Idle -> InGame::Stage1;
                InGame::Stage1 -> InGame::Stage2;
                InGame -> Idle;
            }
            on Busy {
                fn on_exit(&mut self) { log(900u16); }
            }
            on InGame {
                fn on_exit(&mut self) { log(901u16); }
            }
            on InGame::Stage1 {
                fn on_exit(&mut self) { log(902u16); }
                fn next(&mut self) { goto InGame::Stage2; }
            }
            on InGame::Stage2 {
                fn on_exit(&mut self) { log(903u16); }
            }
        }

        static mut P_PARENT: Pool<Parent, 2>;
        static mut P_WRAP: Pool<Wrapper, 2>;

        pub fn main() {
            let mut p: Parent = Parent::new();
            p.shared_c = mk_child(9u8);
            p.goto(Busy {
                first: mk_child(1u8),
                wrap: Wrapper {
                    mid: mk_child(2u8),
                    arr: [mk_child(3u8), mk_child(4u8)],
                },
            });
            LEN = 0u8;
            // Transition Busy -> Idle: first(21), mid(22), arr[0](23), arr[1](24), Busy(900)
            p.goto(Idle);
            // HSM LCA preservation: Stage1 -> Stage2 exits boss(26), Stage1(902) only
            p.goto(InGame::Stage1 {
                hud: mk_child(5u8),
                boss: mk_child(6u8),
            });
            // Skip constructor logs by recording only from here:
            p.next();
            // Stage2 -> Idle exits Stage2(903), hud(25), InGame(901)
            p.goto(Idle);

            // Pool<Parent, 2> free: exits Busy children + Busy(900) BEFORE shared_c(27)
            let mut pm: Parent = Parent::new();
            pm.shared_c = mk_child(7u8);
            let h = P_PARENT.alloc_or_panic(pm);
            P_PARENT.get_mut(h).goto(Busy {
                first: mk_child(8u8),
                wrap: Wrapper {
                    mid: mk_child(1u8),
                    arr: [mk_child(2u8), mk_child(3u8)],
                },
            });
            P_PARENT.free(h);

            // Pool<Wrapper, 2> free: exits mid(24), arr[0](25), arr[1](26)
            let hw = P_WRAP.alloc_or_panic(Wrapper {
                mid: mk_child(4u8),
                arr: [mk_child(5u8), mk_child(6u8)],
            });
            P_WRAP.free(hw);
        }
    "#;
    let p = aun_front::compile_str(0, src).expect("front");
    aun_ir::verify::verify_program(&p).expect("verify");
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
        cpu.call(&mut hal, out.code_origin, 0, 400_000);
        let len = cpu.read8(addr("LEN")) as usize;
        let trace: Vec<u16> = (0..len)
            .map(|i| read16(&cpu, addr("TRACE") + (i as u16) * 2))
            .collect();
        // Filter out Child::new() on_enter(10) logs to check exact exit sequence:
        let exits: Vec<u16> = trace.iter().copied().filter(|&v| v != 10).collect();
        assert_eq!(
            exits,
            vec![
                // Busy -> Idle
                21, 22, 23, 24, 900, // InGame::Stage1 -> InGame::Stage2
                26, 902, // InGame::Stage2 -> Idle
                903, 25, 901, // P_PARENT.free (Busy -> shared_c)
                28, 21, 22, 23, 900, 27, // P_WRAP.free
                24, 25, 26,
            ],
            "[{mode}] full trace={trace:?}"
        );
    }
}

#[test]
fn z80_e2e_issue104_swap_boundary_child_machine_on_exit() {
    let src = r#"
        target pc88sr : z80 {
            space MainRam   @ 0x0100..0x9FFF;
            stack MainStack @ 0x9E00..0x9FFF;
            on_swap(ops: &const [LoadOp]) => mock_swap(ops);
        }
        static mut TRACE: [u16; 8];
        static mut TRACE_LEN: u8;

        extern "asm" {
            fn hal_copy_blob(blob_id: u8 in A, dst: u16 in DE) clobbers(AF, BC, DE, HL);
            fn hal_set_copy_len(len: u16 in HL) clobbers(HL);
        }

        fn log_step(v: u16) {
            let idx: u8 = TRACE_LEN;
            TRACE[idx as u16] = v;
            TRACE_LEN = idx +% 1u8;
        }

        fn mock_swap(ops: &const [LoadOp]) {
            let n: u16 = ops.len();
            let mut i: u16 = 0u16;
            while i < n {
                let op: LoadOp = ops[i];
                hal_set_copy_len(op.size);
                hal_copy_blob(op.blob_id, op.dst);
                i = i +% 1u16;
            }
        }

        machine Sub {
            state Active { tag: u8 };
            initial Active;
            on Active {
                fn on_exit(&mut self) { log_step(200u16 +% (self.tag as u16)); }
            }
        }

        machine App {
            state Home;
            #[swap_boundary]
            state Screen { sub: Sub };
            initial Home;
            transitions {
                Home -> Screen;
                Screen -> Home;
            }
            on Screen {
                fn on_enter(&mut self) { log_step(100u16); }
                fn on_exit(&mut self) { log_step(900u16); }
            }
        }

        pub fn main() {
            let mut app: App = App::new();
            let mut s: Sub = Sub::new();
            s.goto(Active { tag: 7u8 });
            app.goto(Screen { sub: s });
            app.goto(Home);
        }
    "#;
    let hal_res_s = r#"
__mock_copy_len:
    .dw 0
hal_set_copy_len:
    ld (__mock_copy_len), hl
    ret
hal_copy_blob:
    add a, a
    add a, a
    add a, 0xA0
    ld h, a
    ld l, 0
    ld bc, (__mock_copy_len)
    ld a, b
    or c
    ret z
    ldir
    ret
"#;
    let prog = aun_front::compile_str(0, src).expect("front");
    aun_ir::verify::verify_program(&prog).expect("verify");
    let ext_asms = vec![aun_z80::ExternalAsm {
        name: "hal_disk.s".to_string(),
        source: hal_res_s.to_string(),
        owner_state: None,
        is_startup: false,
    }];
    let out = aun_z80::compile_z80_with_external_asms(&prog, &ext_asms, CompileOptions::release())
        .expect("z80 overlay compile");
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    for ovl in &out.overlays {
        let disk_addr = 0xA000usize + (ovl.id as usize) * 0x0400;
        cpu.ram[disk_addr..disk_addr + ovl.bin.len()].copy_from_slice(&ovl.bin);
    }
    cpu.sp = 0x9FFF;
    cpu.write8(0xFFFF, 0x76);
    cpu.push16(0xFFFF);
    cpu.pc = out.symbols["main"];
    cpu.halted = false;
    while !cpu.halted {
        assert!(cpu.steps < 100_000, "Z80 timeout");
        cpu.step(&mut hal);
    }
    let addr = |name: &str| out.globals.iter().find(|g| g.name == name).unwrap().addr;
    let read16 = |a: u16| u16::from_le_bytes([cpu.read8(a), cpu.read8(a + 1)]);
    let len = cpu.read8(addr("TRACE_LEN")) as usize;
    let trace: Vec<u16> = (0..len)
        .map(|i| read16(addr("TRACE") + (i as u16) * 2))
        .collect();
    // 200: s.goto(Active { tag: 7 }) self-exits initial Active(tag=0)
    // 100: App::Screen::on_enter
    // 207: Sub::Active::on_exit (tag=7) inside Screen before overlay swap
    // 900: App::Screen::on_exit
    assert_eq!(trace, vec![200, 100, 207, 900]);
}

#[test]
fn z80_e2e_phase3_bits_packed_structs_emit_bit_set_res() {
    let src = r#"
        enum EnvPhase: u8 { Off = 0u8, Attack = 1u8, Decay = 2u8, Hold = 3u8 }

        #[bits]
        struct ChFlags {
            active: bool,     // bit 0
            key_on: bool,     // bit 1
            muted: bool,      // bit 2
            phase: EnvPhase,  // bits 3..4 (2b)
            vol: u8 in 0..=7, // bits 5..7 (3b) -> 1 byte total
        }

        struct Ch {
            flags: ChFlags,
            acc: u8,
        }

        static mut CHS: [Ch; 2] = [
            Ch {
                flags: ChFlags {
                    active: true,
                    key_on: false,
                    muted: true,
                    phase: EnvPhase::Attack,
                    vol: 5u8,
                },
                acc: 10u8,
            },
            Ch {
                flags: ChFlags {
                    active: false,
                    key_on: false,
                    muted: false,
                    phase: EnvPhase::Off,
                    vol: 0u8,
                },
                acc: 0u8,
            },
        ];

        #[inline(never)]
        fn set_key_on(ch: &mut Ch) -> u8 {
            ch.flags.key_on = true;
            ch.acc
        }

        #[inline(never)]
        fn clear_muted(ch: &mut Ch) -> u8 {
            ch.flags.muted = false;
            ch.acc
        }

        #[inline(never)]
        fn update_ch(ch: &mut Ch, new_vol: u8 in 0..=7) -> u8 {
            if ch.flags.active {
                ch.flags.vol = new_vol;
                ch.flags.phase = EnvPhase::Hold;
                let _ = set_key_on(ch);
                let _ = clear_muted(ch);
            }
            let mut res: u8 = ch.acc;
            if ch.flags.key_on && !ch.flags.muted {
                res = res +% ch.flags.vol;
            }
            if ch.flags.phase == EnvPhase::Hold {
                res = res +% 100u8;
            }
            res
        }

        pub fn run(idx: u8, v: u8) -> u8 {
            let rv: u8 in 0..=7 = v & 7u8;
            update_ch(&mut CHS[idx], rv)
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
                .split("update_ch:\n")
                .nth(1)
                .expect("update_ch")
                .split("\n\n")
                .next()
                .unwrap();
            let set_body = out
                .asm_listing
                .split("set_key_on:\n")
                .nth(1)
                .expect("set_key_on")
                .split("\n\n")
                .next()
                .unwrap();
            let res_body = out
                .asm_listing
                .split("clear_muted:\n")
                .nth(1)
                .expect("clear_muted")
                .split("\n\n")
                .next()
                .unwrap();
            assert!(
                body.contains("bit 0, (ix + 0)")
                    && body.contains("bit 1, (ix + 0)")
                    && (set_body.contains("set 1, (ix + 0)") || set_body.contains("set 1, (hl)"))
                    && (res_body.contains("res 2, (ix + 0)") || res_body.contains("res 2, (hl)")),
                "expected bit/set/res on packed #[bits] struct:\n{body}\n---\n{set_body}\n---\n{res_body}"
            );
        }
        let mut cpu = Z80::new();
        let mut hal = MockHal::default();
        cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
            .copy_from_slice(&out.resident_bin);
        if let Some(&init) = out.symbols.get("__aun_startup_init") {
            cpu.call(&mut hal, init, 0, 50_000);
        }
        // CHS[0]: active=true -> key_on=true, muted=false, vol=6, phase=Hold
        // res = 10 + 6 + 100 = 116
        cpu.a = 0;
        cpu.e = 6;
        cpu.call(&mut hal, out.symbols["run"], 0, 100_000);
        assert_eq!(cpu.a, 116, "[{mode}] run(0, 6)");

        // CHS[1]: active=false -> unchanged (key_on=false, phase=Off, acc=0) -> 0
        cpu.a = 1;
        cpu.e = 7;
        cpu.call(&mut hal, out.symbols["run"], 0, 100_000);
        assert_eq!(cpu.a, 0, "[{mode}] run(1, 7)");
    }
}

#[test]
fn z80_e2e_issue149_4th_arg_enum_match_and_select() {
    // #149:
    // 1. 4th u8 arg of a function with `ix_static_elem` is passed in `B` instead of RAM at every call site.
    // 2. Exhaustive match on a private struct-field enum proves domain and drops `__aun_panic`.
    // 3. Redundant `or a; jr z` after `or a; ret z; ld c, a` is eliminated.
    // 4. Constant select diamond folds to `ld r, k2; jr <cc>, L2; ld r, k1`.
    let src = r#"
        struct Row { hud: [u8; 8], attr: [u8; 6] }
        static mut ROWS: [Row; 4] @ 0xD100u16;
        static mut LINE: [u8; 8] = [1u8; 8];

        #[inline(never)]
        fn flush(row: u8, a_main: u8, split: u8, a_split: u8) {
            let r: &mut Row = &mut ROWS[row];
            r.hud = LINE;
            r.attr[1u8] = a_main;
            r.attr[2u8] = split;
            r.attr[3u8] = a_split;
        }

        pub fn draw() -> u8 {
            flush(0u8, 0xE8u8, 40u8, 0xC8u8);
            flush(1u8, 0xA8u8, 41u8, 0x68u8);
            flush(2u8, 0x48u8, 42u8, 0xE8u8);
            ROWS[0u8].attr[3u8] +% ROWS[1u8].attr[3u8] +% ROWS[2u8].attr[3u8]
        }

        enum Step : u8 { Idle, Clear, Line1, Line2 }
        struct Hud { pad: u8, step: Step, evt: u8, acc: u8 }
        static mut H: Hud = Hud { pad: 0u8, step: Step::Idle, evt: 0u8, acc: 0u8 };

        #[inline(never)]
        fn draw_line(col: u8, y: u8) {
            H.acc = H.acc +% col +% y;
        }

        fn step() {
            let idx: u8 = H.evt;
            match H.step {
                Step::Idle => {}
                Step::Clear => { H.acc = H.acc +% 1u8; H.step = Step::Line1; }
                Step::Line1 => {
                    let c: u8 = if idx == 3u8 { 2u8 } else { 7u8 };
                    draw_line(c, idx);
                    H.step = Step::Line2;
                }
                Step::Line2 => { draw_line(7u8, idx); H.step = Step::Idle; }
            }
        }

        pub fn tick(e: u8) -> u8 {
            H.acc = 0u8;
            H.evt = e;
            H.step = Step::Clear;
            while H.step != Step::Idle { step(); }
            H.acc
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("compile_z80");

    // 1. draw passes 4th arg in B (`ld b, 0xC8` / `ld b, 0x68` / `ld b, 0xE8`)
    let draw_body = out
        .asm_listing
        .split("draw:\n")
        .nth(1)
        .expect("draw")
        .split("\n\n")
        .next()
        .unwrap();
    assert!(
        draw_body.contains("ld b, 0xC8") && draw_body.contains("ld b, 0x68"),
        "expected 4th arg passed in B in draw:\n{draw_body}"
    );

    // 2. tick drops __aun_panic on exhaustive private struct-field enum match
    let tick_body = out
        .asm_listing
        .split("tick:\n")
        .nth(1)
        .expect("tick")
        .split("\n\n")
        .next()
        .unwrap();
    assert!(
        !tick_body.contains("__aun_panic"),
        "exhaustive match on private struct-field enum must not keep __aun_panic:\n{tick_body}"
    );

    // Runtime verification
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    if let Some(&init) = out.symbols.get("__aun_startup_init") {
        cpu.call(&mut hal, init, 0, 50_000);
    }
    cpu.call(&mut hal, out.symbols["draw"], 0, 100_000);
    assert_eq!(cpu.a, 0xC8u8.wrapping_add(0x68).wrapping_add(0xE8));

    // tick(3): Clear(+1) -> Line1(c=2, +2+3) -> Line2(+7+3) = 16
    cpu.a = 3;
    cpu.call(&mut hal, out.symbols["tick"], 0, 100_000);
    assert_eq!(cpu.a, 16);
    // tick(1): Clear(+1) -> Line1(c=7, +7+1) -> Line2(+7+1) = 17
    cpu.a = 1;
    cpu.call(&mut hal, out.symbols["tick"], 0, 100_000);
    assert_eq!(cpu.a, 17);
}

#[test]
fn z80_e2e_issue153_two_consecutive_clamps_on_extern_return() {
    // #153: VRP must not drop the second of two consecutive clamps on an extern "asm"
    // return value (whose SSA value has TOP/unknown interval before the Phi).
    let src = r#"
        static mut OUT_I: i16 = 0i16;
        static mut OUT_U: u16 = 0u16;
        #[no_callback]
        extern "asm" {
            fn ext_i(a: i16 in HL) -> i16 in DE clobbers(A, B, C, D, E, H, L, F);
            fn ext_u(a: u16 in HL) -> u16 in DE clobbers(A, B, C, D, E, H, L, F);
        }
        pub fn run_i(a: i16) {
            let mut x: i16 = ext_i(a);
            if x > 100i16 { x = 100i16; }
            if x < -100i16 { x = -100i16; }
            OUT_I = x;
        }
        pub fn run_u(a: u16) {
            let mut x: u16 = ext_u(a);
            if x < 10u16 { x = 10u16; }
            if x > 200u16 { x = 200u16; }
            OUT_U = x;
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front");
    let ext_asm = "ext_i:\n    ex de, hl\n    ret\next_u:\n    ex de, hl\n    ret\n";
    let out = aun_z80::compile_z80_with_options(&prog, &[ext_asm], CompileOptions::release())
        .expect("compile_z80");

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    if let Some(&init) = out.symbols.get("__aun_startup_init") {
        cpu.call(&mut hal, init, 0, 50_000);
    }

    let out_i_addr = out.symbols["OUT_I"] as usize;
    for &(input, expected) in &[
        (250i16, 100i16),
        (42i16, 42i16),
        (-42i16, -42i16),
        (-250i16, -100i16),
    ] {
        cpu.call(&mut hal, out.symbols["run_i"], input as u16, 50_000);
        let got = i16::from_le_bytes([cpu.ram[out_i_addr], cpu.ram[out_i_addr + 1]]);
        assert_eq!(got, expected, "run_i({input})\n{}", out.asm_listing);
    }

    let out_u_addr = out.symbols["OUT_U"] as usize;
    for &(input, expected) in &[(0u16, 10u16), (50u16, 50u16), (500u16, 200u16)] {
        cpu.call(&mut hal, out.symbols["run_u"], input, 50_000);
        let got = u16::from_le_bytes([cpu.ram[out_u_addr], cpu.ram[out_u_addr + 1]]);
        assert_eq!(got, expected, "run_u({input})\n{}", out.asm_listing);
    }
}

#[test]
fn z80_e2e_phase3_struct_defaults_update_and_compact_reset() {
    // Phase 3-4 / #131:
    // 1. Resetting a large mostly-zero struct (`STATE = BigState { hp: 10u8, .. };`)
    //    lowers to a single compact `ldir` zero-fill + non-zero patch stores.
    // 2. Struct update syntax (`p = Pair { a: p.b, b: p.a, ..p }`) evaluates scalar
    //    overrides before overwriting `p`.
    // 3. `#[zero_on_enter]` state buffers apply non-zero declared struct field defaults.
    let src = r#"
        enum Mode: u8 { Normal = 3, Hard = 7 }

        struct BigState {
            mode: Mode,
            hp: u8 = 5u8,
            buf: [u8; 40],
        }

        struct Pair { a: u8 = 10u8, b: u8 = 20u8, c: u8 = 30u8 }

        static mut STATE: BigState;
        static mut PAIR: Pair;

        #[inline(never)]
        pub fn reset_state() {
            STATE = BigState { hp: 12u8, .. };
        }

        #[inline(never)]
        pub fn swap_pair() -> u8 {
            PAIR = Pair { a: PAIR.b, b: PAIR.a, ..PAIR };
            PAIR.a +% PAIR.c
        }

        machine M {
            state A {};
            state B {
                #[zero_on_enter]
                static mut S: BigState;
            };
            initial A;
            transitions { A -> B; B -> A; }
            on A { fn enter_b(&mut self) { goto B; } }
            on B {
                fn read_and_dirty(&mut self) -> u8 {
                    let sum: u8 = (S.mode as u8) +% S.hp +% S.buf[39u8];
                    S.hp = 99u8;
                    S.buf[39u8] = 77u8;
                    sum
                }
                fn leave_b(&mut self) { goto A; }
            }
        }

        static mut G_M: M;

        pub fn run_machine() -> u8 {
            G_M = M::new();
            G_M.enter_b();
            let r1: u8 = G_M.read_and_dirty();
            G_M.leave_b();
            G_M.enter_b();
            let r2: u8 = G_M.read_and_dirty();
            r1 +% r2
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("compile_z80");

    let reset_body = out
        .asm_listing
        .split("reset_state:\n")
        .nth(1)
        .expect("reset_state")
        .split("\n\n")
        .next()
        .unwrap();
    assert!(
        reset_body.contains("ldir"),
        "reset_state should lower mostly-zero BigState reset to compact `ldir`:\n{reset_body}"
    );

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    if let Some(&init) = out.symbols.get("__aun_startup_init") {
        cpu.call(&mut hal, init, 0, 50_000);
    }

    // Dirty STATE, then reset_state()
    let st_addr = out.symbols["STATE"] as usize;
    for i in 0..42 {
        cpu.ram[st_addr + i] = 0xAA;
    }
    cpu.call(&mut hal, out.symbols["reset_state"], 0, 50_000);
    assert_eq!(cpu.ram[st_addr], 3); // Mode::Normal default
    assert_eq!(cpu.ram[st_addr + 1], 12); // explicit hp override
    assert_eq!(cpu.ram[st_addr + 2], 0);
    assert_eq!(cpu.ram[st_addr + 41], 0);

    // swap_pair: initial PAIR = {10, 20, 30} -> after swap {20, 10, 30}, returns 20 + 30 = 50
    cpu.call(&mut hal, out.symbols["swap_pair"], 0, 50_000);
    assert_eq!(cpu.a, 50);
    let pair_addr = out.symbols["PAIR"] as usize;
    assert_eq!(cpu.ram[pair_addr], 20);
    assert_eq!(cpu.ram[pair_addr + 1], 10);
    assert_eq!(cpu.ram[pair_addr + 2], 30);

    // run_machine: enter B twice -> both times S.mode(3) + S.hp(5) + S.buf[39](0) = 8 -> 16
    cpu.call(&mut hal, out.symbols["run_machine"], 0, 100_000);
    assert_eq!(cpu.a, 16);
}

#[test]
fn z80_e2e_issue136_proven_enum_params_drop_invalid_enum_trap() {
    let proven_src = r#"
        pub enum Tier : u8 { Minor = 0, Major = 1, Rare = 2 }
        static mut OUT: u8 = 0u8;

        #[inline(never)]
        fn reward(tier: Tier, v: u8) {
            let k: u8 = match tier {
                Tier::Rare => 7u8,
                Tier::Major => v & 1u8,
                Tier::Minor => 0u8,
            };
            OUT = OUT +% k;
        }

        #[inline(never)]
        fn mid(tier: Tier, v: u8) {
            reward(tier, v);
        }

        pub fn a(v: u8) { reward(Tier::Minor, v); }
        pub fn b(v: u8) { mid(Tier::Major, v); }
        pub fn c(v: u8) { mid(Tier::Rare, v); }
        pub fn main() -> u8 {
            OUT = 0u8;
            a(1u8);
            b(3u8);
            c(2u8);
            OUT
        }
    "#;
    let prog = aun_front::compile_str(0, proven_src).expect("front");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("compile_z80");
    assert!(
        !out.asm_listing.contains("__aun_panic"),
        "private enum param proven across all callers should drop InvalidEnum trap:\n{}",
        out.asm_listing
    );

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    if let Some(&init) = out.symbols.get("__aun_startup_init") {
        cpu.call(&mut hal, init, 0, 50_000);
    }
    cpu.call(&mut hal, out.symbols["main"], 0, 50_000);
    // 0 + (3 & 1) + 7 = 8
    assert_eq!(cpu.a, 8);

    // A public callee (or a private callee passed an unproven value) must keep the trap.
    let unproven_src = r#"
        pub enum Tier : u8 { Minor = 0, Major = 1, Rare = 2 }
        static mut OUT: u8 = 0u8;

        #[inline(never)]
        pub fn reward_pub(tier: Tier, v: u8) {
            let k: u8 = match tier {
                Tier::Rare => 7u8,
                Tier::Major => v & 1u8,
                Tier::Minor => 0u8,
            };
            OUT = OUT +% k;
        }

        pub fn main() {
            reward_pub(Tier::Minor, 1u8);
        }
    "#;
    let prog2 = aun_front::compile_str(0, unproven_src).expect("front2");
    let out2 = aun_z80::compile_z80_with_options(&prog2, &[], CompileOptions::release())
        .expect("compile_z80 2");
    assert!(
        out2.asm_listing.contains("__aun_panic"),
        "public enum param must retain InvalidEnum trap:\n{}",
        out2.asm_listing
    );
}

#[test]
fn z80_e2e_issue164_unaliased_struct_lit_stores_fields_directly() {
    let src = r#"
        struct Span { trk: u8, sec: u8, nsec: u8 }
        struct Op { trk: u8, sec: u8, nsec: u8, dst: u16 }

        const SPANS: [Span; 2] = [
            Span { trk: 1u8, sec: 2u8, nsec: 3u8 },
            Span { trk: 4u8, sec: 5u8, nsec: 6u8 },
        ];

        extern "asm" {
            fn _load(op: u16 in HL) clobbers(A, B, C, D, E, H, L, F);
        }

        #[inline(never)]
        fn load(sp: &Span, dst: u16) {
            let op: Op = Op { trk: sp.trk, sec: sp.sec, nsec: sp.nsec, dst: dst };
            _load(addr_of(op));
        }

        pub fn main() {
            load(&SPANS[0], 0xC000u16);
            load(&SPANS[1], 0xD000u16);
        }
    "#;
    let mut prog = aun_front::compile_str(0, src).expect("front");
    prog.opt_goal = aun_ir::OptGoal::Size;
    let (sdas, ram_bytes, _) =
        aun_z80::compile_z80_sdasz80("issue164", &prog, CompileOptions::release())
            .expect("sdasz80");
    // Unaliased fresh local `op` (5 B) must not allocate extra RAM staging temporaries.
    assert!(
        ram_bytes <= 7,
        "expected RAM <= 7 B without staging temporaries, got {ram_bytes} B:\n{sdas}"
    );
    // Count loads from `__aun_ram` inside `load:`: there should be none (only stores into `op`).
    let load_body = sdas.split("load:\n").nth(1).unwrap_or("");
    let load_fn = load_body.split("\n\n").next().unwrap_or(load_body);
    assert!(
        !load_fn.contains("ld a, (__aun_ram"),
        "fresh struct literal should not reload staged temporaries from __aun_ram:\n{load_fn}"
    );
}

#[test]
fn z80_e2e_issue173_struct_lit_keeps_self_field_and_zeroes_only_tail() {
    let src = r#"
        struct Relics {
            counts: [u8; 10],
            hits: u8,
            cd: u8,
            warp: u8,
            icd: u16,
            bx: u8,
            by: u16,
            chakra: [u8; 3],
            parry: [u8; 2],
            draft: u8,
            last: u8,
            active: u8,
            deck: u8,
            pend: u8,
        }
        static mut R: Relics;

        #[inline(never)]
        fn reset_keep_counts() {
            R = Relics { counts: R.counts, .. };
            R.active = 0xFFu8;
        }

        pub fn main() -> u16 {
            R.counts = [1u8, 2u8, 3u8, 4u8, 5u8, 6u8, 7u8, 8u8, 9u8, 10u8];
            R.hits = 5u8;
            R.last = 9u8;
            R.pend = 4u8;
            reset_keep_counts();
            if R.counts[0] != 1u8 || R.counts[5] != 6u8 || R.counts[9] != 10u8 {
                return 0xFF01u16;
            }
            if R.hits != 0u8 || R.last != 0u8 || R.pend != 0u8 || R.active != 0xFFu8 {
                return 0xFF02u16;
            }
            0x0073u16
        }
    "#;
    let mut prog = aun_front::compile_str(0, src).expect("front");
    prog.opt_goal = aun_ir::OptGoal::Size;
    let out = aun_z80::compile_z80_with_options(
        &prog,
        &[],
        CompileOptions {
            code_origin: 0x0100,
            ram_base: 0x9000,
            ..CompileOptions::release()
        },
    )
    .expect("compile_z80");

    // `reset_keep_counts` must zero only the 18-byte tail (R + 10..R + 28, bc = 17), not all 28 bytes (bc = 27).
    let fn_body = out
        .asm_listing
        .split("reset_keep_counts:\n")
        .nth(1)
        .unwrap_or("");
    let fn_body = fn_body.split("\n\n").next().unwrap_or(fn_body);
    assert!(
        !fn_body.contains("0x001B") && !fn_body.contains("27"),
        "reset_keep_counts must not zero all 28 bytes:\n{fn_body}"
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
        assert!(cpu.steps < 50_000, "Z80 timeout on #173");
        cpu.step(&mut hal);
    }
    assert_eq!(
        cpu.hl(),
        0x0073,
        "Z80 mismatch on #173:\n{}",
        out.asm_listing
    );
}

#[test]
fn z80_e2e_issue165_exhaustive_machine_match_elides_invalid_enum_panic() {
    let src = r#"
        machine Game {
            state Boot {
                x: u8,
            }
            state Play {
                state System {}
                state Stage1 { s: u8 }
                state Stage2 { s: u8 }
                initial System;
            }
            initial Boot;
            transitions {
                Boot -> Play::System;
                Play::Stage1 -> Play::System;
                Play::Stage2 -> Play::System;
            }
        }
        static mut G: Game;

        #[inline(never)]
        fn go_system() {
            match G {
                Boot(s) => s.goto(Play::System {}),
                Play::System(_) => {}
                Play::Stage1(s) => s.goto(Play::System {}),
                Play::Stage2(s) => s.goto(Play::System {}),
            }
        }

        pub fn main() -> u16 {
            G = Game::new();
            go_system();
            if is_state!(G, Game::Play::System) { 0x0065u16 } else { 0u16 }
        }
    "#;
    let mut prog = aun_front::compile_str(0, src).expect("front");
    prog.opt_goal = aun_ir::OptGoal::Size;
    let out = aun_z80::compile_z80_with_options(
        &prog,
        &[],
        CompileOptions {
            code_origin: 0x0100,
            ram_base: 0x9000,
            ..CompileOptions::release()
        },
    )
    .expect("compile_z80");

    assert!(
        !out.asm_listing.contains("__aun_panic"),
        "exhaustive machine match in release build must not emit __aun_panic:\n{}",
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
        assert!(cpu.steps < 50_000, "Z80 timeout on #165");
        cpu.step(&mut hal);
    }
    assert_eq!(
        cpu.hl(),
        0x0065,
        "Z80 mismatch on #165:\n{}",
        out.asm_listing
    );
}

#[test]
fn z80_e2e_issue169_typed_fn_ptr_api_table_and_volatile_ref() {
    let src = r#"
        #[stack(16)]
        type SfxPlayFn = extern "asm" fn(id: u8 in A) clobbers(AF, BC, DE, HL);
        #[stack(16)]
        type ReadPtrFn = extern "asm" fn(p: &u8 in HL) -> u8 in A clobbers(AF, BC, DE, HL);

        struct ClearTallyApi {
            sfx_play: SfxPlayFn,
            read_ptr: ReadPtrFn,
            vblank: &volatile u8,
            ctrl: &mut volatile u8,
        }

        static mut SFX_ACC: u8 = 0u8;
        static volatile mut VBLANK_FLAG: u8 = 0u8;
        static volatile mut CTRL_REG: u8 = 0u8;
        static SAMPLE: u8 = 40u8;

        #[inline(never)]
        fn sfx_impl(id: u8) {
            SFX_ACC = SFX_ACC +% id;
        }

        #[inline(never)]
        fn read_ptr_impl(p: &u8) -> u8 {
            *p +% 2u8
        }

        #[inline(never)]
        fn run_tally(api: &ClearTallyApi, s: &u8) -> u8 {
            api.sfx_play(10u8);
            api.sfx_play(5u8);
            api.ctrl.write(0x22u8);
            let a: u8 = api.read_ptr(s);
            let b: u8 = api.vblank.read();
            a +% b +% SFX_ACC
        }

        pub fn main() -> u16 {
            SFX_ACC = 0u8;
            VBLANK_FLAG = 7u8;
            CTRL_REG = 0u8;
            let api: ClearTallyApi = ClearTallyApi {
                sfx_play: sfx_impl,
                read_ptr: read_ptr_impl,
                vblank: &VBLANK_FLAG,
                ctrl: &mut CTRL_REG,
            };
            let res: u8 = run_tally(&api, &SAMPLE);
            // res = (40 + 2) + 7 + 15 = 64 = 0x40; CTRL_REG = 0x22 -> 0x2240
            ((CTRL_REG as u16) << 8u16) | (res as u16)
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front");
    let out = aun_z80::compile_z80_with_options(
        &prog,
        &[],
        CompileOptions {
            code_origin: 0x0100,
            ram_base: 0x9000,
            ..CompileOptions::release()
        },
    )
    .expect("z80");
    assert!(
        out.max_stack_bytes.is_some(),
        "#[stack(16)] on FnPtr type alias should keep static stack depth bounded; unknowns={:?}\n{}",
        out.stack_analysis.unknowns,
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
        assert!(
            cpu.steps < 50_000,
            "Z80 timeout on #169:\n{}",
            out.asm_listing
        );
        cpu.step(&mut hal);
    }
    assert_eq!(
        cpu.hl(),
        0x2240,
        "Z80 mismatch on #169:\n{}",
        out.asm_listing
    );
}

#[test]
fn z80_e2e_issue130_enforced_recursion_budget_and_partial_stack_analysis() {
    // 1. Enforced recursion budget: proves a finite stack bound with zero unknowns/assumptions
    //    and enforces max_depth at runtime on Z80.
    let bounded_src = r#"
        static mut ACC: u8 = 0u8;

        #[reentrant(max_depth = 4)]
        fn step_down(n: u8) -> u8 {
            if !recursion_budget_ok() {
                return 0xEEu8;
            }
            if n == 0u8 {
                return ACC;
            }
            ACC = ACC +% 1u8;
            step_down(n -% 1u8)
        }

        pub fn main() -> u16 {
            ACC = 0u8;
            let a: u8 = step_down(3u8);
            let b: u8 = step_down(6u8);
            ACC = 10u8;
            let c: u8 = step_down(2u8);
            // a == 3 (fits in depth 4), b == 0xEE (rejected at depth 5), c == 12 (counter unwound)
            if b != 0xEEu8 {
                return 0xBAD0u16;
            }
            return ((a as u16) << 8u16) | (c as u16);
        }
    "#;
    let prog = aun_front::compile_str(0, bounded_src).expect("front compile bounded");
    let out = compile_z80(&prog).expect("z80 compile bounded");
    assert!(
        out.stack_analysis.max_stack_bytes.is_some(),
        "enforced #[reentrant(max_depth = 4)] must yield a proven stack bound, unknowns: {:?}",
        out.stack_analysis.unknowns
    );
    assert!(
        out.stack_analysis.assumptions.is_empty(),
        "enforced recursion budget is compiler-enforced, not an unchecked assumption: {:?}",
        out.stack_analysis.assumptions
    );
    assert!(
        out.stack_analysis
            .enforced_recursions
            .iter()
            .any(|r| r.symbol == "step_down" && r.max_depth == 4 && r.per_frame_bytes >= 2),
        "expected enforced recursion record for step_down, got: {:?}",
        out.stack_analysis.enforced_recursions
    );
    assert!(
        out.stack_analysis
            .function_local_bounds
            .contains_key("step_down"),
        "expected local stack bound for step_down"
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
        assert!(
            cpu.steps < 50_000,
            "Z80 timeout on #130:\n{}",
            out.asm_listing
        );
        cpu.step(&mut hal);
    }
    assert_eq!(
        cpu.hl(),
        0x030C,
        "Z80 mismatch on #130:\n{}",
        out.asm_listing
    );

    // 2. Unbounded recursion: remains unknown, but partial stack analysis still reports
    //    per-function local max stack bytes.
    let unbounded_src = r#"
        #[reentrant]
        fn walk_unbounded(n: u8) -> u8 {
            if n == 0u8 {
                return 0u8;
            }
            walk_unbounded(n -% 1u8) +% 1u8
        }

        pub fn main() -> u8 {
            walk_unbounded(3u8)
        }
    "#;
    let uprog = aun_front::compile_str(0, unbounded_src).expect("front compile unbounded");
    let uout = compile_z80(&uprog).expect("z80 compile unbounded");
    assert!(uout.stack_analysis.max_stack_bytes.is_none());
    assert!(
        uout.stack_analysis
            .unknowns
            .iter()
            .any(|u| u.symbol == "walk_unbounded" && u.reason.contains("recursively")),
        "expected recursion unknown, got: {:?}",
        uout.stack_analysis.unknowns
    );
    assert!(
        uout.stack_analysis
            .function_local_bounds
            .contains_key("walk_unbounded"),
        "partial stack analysis must still report local bound for walk_unbounded"
    );
}

#[test]
fn z80_e2e_issue176_fn_ptr_stack_arg_no_spill() {
    let src = r#"
        pub type BlipFn = extern "asm" fn(
            ch: u8 in A,
            tp: u16 in DE,
            vol_ticks: u16 in stack
        ) -> u16 in HL clobbers(A, B, C, D, E, H, L, F);

        pub struct Api {
            pad: u16,
            blip: BlipFn,
        }

        extern "asm" {
            fn _blip(
                ch: u8 in A,
                tp: u16 in DE,
                vol_ticks: u16 in stack
            ) -> u16 in HL clobbers(A, B, C, D, E, H, L, F);
        }

        static mut API: Api;

        pub fn call_via_global(pct: u8) -> u16 {
            let tp: u16 = 340u16 -% ((pct as u16) << 1u16);
            API.blip(3u8, tp, 0x020Bu16)
        }

        pub fn main() -> u16 {
            API.blip = _blip;
            call_via_global(10u8)
        }
    "#;
    let ext_asm = r#"
        .globl _blip
        _blip:
            pop hl        ; ret_addr
            pop bc        ; vol_ticks = 0x020B
            push hl       ; restore ret_addr
            ; Return (A + DE + BC) in HL: 3 + (340 - 20) + 0x020B = 3 + 320 + 523 = 846 = 0x034E
            ld l, a
            ld h, 0
            add hl, de
            add hl, bc
            ret
    "#;
    let prog = aun_front::compile_str(0, src).expect("front compile #176");
    let opts = CompileOptions {
        check_bounds: false,
        check_overflow: false,
        ..CompileOptions::default()
    };
    let ext = aun_z80::ExternalAsm {
        name: "blip.s".to_string(),
        source: ext_asm.to_string(),
        owner_state: None,
        is_startup: false,
    };
    let out =
        aun_z80::compile_z80_with_external_asms(&prog, &[ext], opts).expect("z80 compile #176");

    // Extract `call_via_global` assembly and verify the fn pointer is NOT spilled to RAM.
    let fn_asm = out
        .asm_listing
        .split("call_via_global:")
        .nth(1)
        .and_then(|s| s.split("\nmain:").next())
        .expect("call_via_global in asm_listing");
    let hl_stores = fn_asm
        .lines()
        .filter(|l| l.trim().starts_with("ld (") && l.trim().ends_with(", hl"))
        .count();
    assert_eq!(
        hl_stores, 0,
        "issue #176: fn pointer must not be spilled to RAM in call_via_global:\n{fn_asm}"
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
        assert!(
            cpu.steps < 50_000,
            "Z80 timeout on #176:\n{}",
            out.asm_listing
        );
        cpu.step(&mut hal);
    }
    assert_eq!(
        cpu.hl(),
        0x034E,
        "Z80 mismatch on #176:\n{}",
        out.asm_listing
    );
}

#[test]
fn z80_e2e_issue177_phase_b_naked_fn_abi_fn_ptr_and_inline_data() {
    let src = r#"
        struct Ball {
            x: u8,
            y: u8,
            vx: u8,
        }

        #[stack(4)]
        pub type StepFn = extern "asm" fn(b: &mut Ball in HL, k: u8 in A) -> u8 in A clobbers(A, B, C, H, L, F);

        #[naked]
        #[stack(4)]
        #[wcet(120T)]
        pub fn step_ball(b: &mut Ball in HL, k: u8 in A) -> u8 in A clobbers(A, B, C, H, L, F) {
            asm!(
                "ld b, a\n",
                "push hl\n",
                "ld c, {offset_of(Ball, vx)}\n",
                "ld a, l\n",
                "add a, c\n",
                "ld l, a\n",
                "jr nc, 1$\n",
                "inc h\n",
                "1$:\n",
                "ld c, (hl)\n",
                "pop hl\n",
                "ld a, (hl)\n",
                "2$:\n",
                "add a, c\n",
                "djnz 2$\n",
                "ld c, a\n",
                "ld a, (.Lbonus)\n",
                "add a, c\n",
                "ld (hl), a\n",
                "ret\n",
                ".Lbonus:\n",
                ".db 0x05\n",
            );
        }

        static mut G_BALL: Ball;

        pub fn main() -> u16 {
            G_BALL.x = 10u8;
            G_BALL.y = 20u8;
            G_BALL.vx = 3u8;
            // Direct call: x = 10 + 3*2 + 5 = 21 (0x15)
            let r1: u8 = step_ball(&mut G_BALL, 2u8);
            // Indirect call via typed fn ptr (#169): x = 21 + 3*3 + 5 = 35 (0x23)
            let fp: StepFn = step_ball;
            let r2: u8 = fp(&mut G_BALL, 3u8);
            ((r1 as u16) << 8u16) | (r2 as u16)
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front compile #177 Phase B");
    let out = compile_z80(&prog).expect("z80 compile #177 Phase B");
    assert!(
        out.stack_analysis.max_stack_bytes.is_some(),
        "#[naked] with #[stack(4)] must keep stack depth bounded, unknowns={:?}",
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
        assert!(
            cpu.steps < 50_000,
            "Z80 timeout on #177 Phase B:\n{}",
            out.asm_listing
        );
        cpu.step(&mut hal);
    }
    assert_eq!(
        cpu.hl(),
        0x1523,
        "Z80 mismatch on #177 Phase B:\n{}",
        out.asm_listing
    );
}

#[test]
fn z80_e2e_issue182_release_strips_dead_param_range_check() {
    let src = r#"
        static mut ARR: [u8; 3] = [0u8, 0u8, 0u8];
        pub fn hit(tidx: u8, bi: u8 in 0..=2) {
            if bi < 3u8 {
                ARR[bi] = tidx;
            }
        }
        pub fn noop(_tidx: u8, _bi: u8 in 0..=2) {}
        pub fn main() -> u8 {
            hit(0x42u8, 1u8);
            noop(0u8, 2u8);
            ARR[1]
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front compile #182");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("z80 release compile #182");

    // Extract asm bodies of `hit` and `noop`.
    let extract_fn = |name: &str| -> String {
        let mut body = Vec::new();
        let mut in_fn = false;
        for line in out.asm_listing.lines() {
            if line == format!("{name}:") {
                in_fn = true;
                continue;
            }
            if in_fn {
                if !line.is_empty()
                    && !line.starts_with(' ')
                    && !line.starts_with(&format!("{name}_"))
                    && line.ends_with(':')
                {
                    break;
                }
                body.push(line);
            }
        }
        body.join("\n")
    };

    let hit_asm = extract_fn("hit");
    assert!(
        !hit_asm.contains("cp 0x03") && !hit_asm.contains("cp 3"),
        "issue #182: release build should not emit dead `cp 0x03` range check in `hit`:\n{hit_asm}"
    );
    let noop_asm = extract_fn("noop");
    let noop_insts: Vec<&str> = noop_asm
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .collect();
    assert_eq!(
        noop_insts,
        vec!["ret"],
        "issue #182: empty fn with ranged param should compile to just `ret` in release:\n{noop_asm}"
    );

    // Runtime verification.
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    let main_addr = *out.symbols.get("main").expect("main symbol");
    cpu.pc = main_addr;
    cpu.sp = 0xBFFF;
    cpu.write8(0xFFFF, 0x76); // HALT return
    cpu.push16(0xFFFF);
    cpu.halted = false;
    while !cpu.halted {
        assert!(cpu.steps < 10_000, "Z80 timeout on #182");
        cpu.step(&mut hal);
    }
    assert_eq!(cpu.a, 0x42, "hit(0x42, 1) must write ARR[1]");
}

#[test]
fn z80_e2e_issue183_smc_singleton_methods_drop_self_and_use_reg_args() {
    let src = r#"
        static mut HITS: u8 = 0u8;

        #[dispatch(patchable)]
        machine M {
            acc: u8,
            state A;
            state B;
            transitions { A -> B; B -> A; }
            on A {
                fn nudge(&mut self, dir: u8) { HITS = HITS +% dir; }
                fn tick(&mut self) { HITS = HITS +% 1u8; }
                fn add2(&mut self, x: u8, y: u8) {
                    self.acc = self.acc +% x +% y;
                }
                fn flip(&mut self) { goto B; }
            }
            on B {
                fn nudge(&mut self, dir: u8) { HITS = HITS -% dir; }
                fn tick(&mut self) {}
                fn add2(&mut self, x: u8, y: u8) {
                    self.acc = self.acc -% x +% y;
                }
                fn flip(&mut self) { goto A; }
            }
            initial A;
        }

        static mut G_M: M = M::new();

        #[inline(never)]
        pub fn asm_nudge(dir: u8) { G_M.nudge(dir); }
        #[inline(never)]
        pub fn asm_tick() { G_M.tick(); }
        #[inline(never)]
        pub fn asm_add2(x: u8, y: u8) { G_M.add2(x, y); }

        pub fn main() -> u8 {
            asm_tick();           // A: HITS = 1
            asm_nudge(10u8);      // A: HITS = 11
            asm_add2(4u8, 7u8);   // A: acc = 11
            G_M.flip();           // A -> B
            asm_tick();           // B: HITS = 11
            asm_nudge(3u8);       // B: HITS = 8
            asm_add2(2u8, 5u8);   // B: acc = 11 - 2 + 5 = 14
            if HITS != 8u8 { return 1u8; }
            if G_M.acc != 14u8 { return 2u8; }
            0u8
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front #183");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("z80 release compile #183");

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
                if !line.trim().is_empty() {
                    body.push(line.trim());
                }
            }
        }
        body.join("\n")
    };

    let nudge_asm = extract_fn("asm_nudge");
    let tick_asm = extract_fn("asm_tick");
    assert_eq!(
        nudge_asm, "jp M_disp_nudge",
        "issue #183: asm_nudge must tail-call directly without self load or arg spill:\n{nudge_asm}"
    );
    assert_eq!(
        tick_asm, "jp M_disp_tick",
        "issue #183: asm_tick must tail-call directly without self load:\n{tick_asm}"
    );

    // Runtime verification.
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
        assert!(cpu.steps < 50_000, "Z80 timeout on #183");
        cpu.step(&mut hal);
    }
    assert_eq!(cpu.a, 0, "issue #183 runtime failed at step {}", cpu.a);
}
