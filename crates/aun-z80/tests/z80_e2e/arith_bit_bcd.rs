use super::*;

#[test]
fn z80_e2e_div_rem_u8_i8_u16_i16() {
    let src = r#"
        pub fn div_u16(a: u16, b: u16) -> u16 { a / b }
        pub fn rem_u16(a: u16, b: u16) -> u16 { a % b }
        pub fn div_i16(a: i16, b: i16) -> i16 { a / b }
        pub fn rem_i16(a: i16, b: i16) -> i16 { a % b }
        pub fn div_u8(a: u8, b: u8) -> u8 { a / b }
        pub fn rem_u8(a: u8, b: u8) -> u8 { a % b }
        pub fn div_i8(a: i8, b: i8) -> i8 { a / b }
        pub fn rem_i8(a: i8, b: i8) -> i8 { a % b }

        pub fn loop_live_bc(n: u8, x: u16, d: u16) -> u16 {
            let mut acc: u16 = 0u16;
            let mut i: u8 = 0u8;
            while i < n {
                let q: u16 = (x +% (i as u16)) / d;
                let r: u16 = (x +% (i as u16)) % (d as u8 as u16 +% 1u16);
                let q8: u8 = (i +% 10u8) / 3u8;
                let r8: u8 = (i +% 10u8) % 3u8;
                acc = acc +% q +% r +% (q8 as u16) +% (r8 as u16);
                i = i +% 1u8;
            }
            acc
        }
    "#;

    let prog = aun_front::compile_str(0, src).expect("compile should succeed");
    let (sdas, _ram, _stack) = compile_z80_sdasz80(
        "div_rem_e2e",
        &prog,
        CompileOptions {
            ram_base: 0xC000,
            ..CompileOptions::release()
        },
    )
    .expect("compile_z80_sdasz80 should succeed");

    let stub_asm = r#"
        .module issue7_stub
        .optsdcc -mz80 sdcccall(1)
        .area   _DATA
        .area   _INITIALIZED
        .area   _INITIALIZER
        .area   _CODE
"#;
    let tmp = TempDirGuard::new("issue7_div_rem");
    let stub_s = tmp.path.join("stub.s");
    let stub_rel = tmp.path.join("stub.rel");
    fs::write(&stub_s, stub_asm).unwrap();
    assemble_sdasz80(&stub_s, &stub_rel);

    let aun_s = tmp.path.join("div_rem_e2e.s");
    let aun_rel = tmp.path.join("div_rem_e2e.rel");
    fs::write(&aun_s, &sdas).unwrap();
    assemble_sdasz80(&aun_s, &aun_rel);
    let img = link_sdldz80(
        &tmp.path.join("issue7_img"),
        &[stub_rel.as_path(), aun_rel.as_path()],
    );
    let mut vm = DriverVm::from_image(img);

    let call16 = |vm: &mut DriverVm, sym: &str, a: u16, b: u16| -> u16 {
        let addr = vm.sym(sym);
        vm.cpu.sp = 0xF000;
        vm.cpu.write8(0xFFFF, 0x76);
        vm.cpu.push16(0xFFFF);
        vm.cpu.set_hl(a);
        vm.cpu.set_de(b);
        vm.cpu.pc = addr;
        vm.cpu.halted = false;
        while !vm.cpu.halted {
            assert!(vm.cpu.steps < 1_000_000, "infinite loop in {sym}");
            vm.cpu.step(&mut vm.hal);
        }
        assert_eq!(vm.cpu.sp, 0xF000);
        vm.cpu.de()
    };

    let call8 = |vm: &mut DriverVm, sym: &str, a: u8, b: u8| -> u8 {
        let addr = vm.sym(sym);
        vm.cpu.sp = 0xF000;
        vm.cpu.write8(0xFFFF, 0x76);
        vm.cpu.push16(0xFFFF);
        vm.cpu.a = a;
        vm.cpu.e = b;
        vm.cpu.pc = addr;
        vm.cpu.halted = false;
        while !vm.cpu.halted {
            assert!(vm.cpu.steps < 1_000_000, "infinite loop in {sym}");
            vm.cpu.step(&mut vm.hal);
        }
        assert_eq!(vm.cpu.sp, 0xF000);
        vm.cpu.a
    };

    for (a, b) in [
        (0u16, 1u16),
        (1000, 10),
        (65535, 1),
        (65535, 32768),
        (65535, 65535),
        (12345, 97),
        (10, 100),
    ] {
        assert_eq!(call16(&mut vm, "_div_u16", a, b), a / b, "u16 {a}/{b}");
        assert_eq!(call16(&mut vm, "_rem_u16", a, b), a % b, "u16 {a}%{b}");
    }

    for (a, b) in [
        (1000i16, 7i16),
        (-1000, 7),
        (1000, -7),
        (-1000, -7),
        (-32768, 2),
        (-32768, -2),
        (-32768, 3),
        (-32768, -32768),
        (100, -32768),
    ] {
        assert_eq!(
            call16(&mut vm, "_div_i16", a as u16, b as u16) as i16,
            a / b,
            "i16 {a}/{b}"
        );
        assert_eq!(
            call16(&mut vm, "_rem_i16", a as u16, b as u16) as i16,
            a % b,
            "i16 {a}%{b}"
        );
    }

    for (a, b) in [
        (0u8, 1u8),
        (255, 1),
        (255, 128),
        (255, 255),
        (200, 13),
        (7, 20),
    ] {
        assert_eq!(call8(&mut vm, "_div_u8", a, b), a / b, "u8 {a}/{b}");
        assert_eq!(call8(&mut vm, "_rem_u8", a, b), a % b, "u8 {a}%{b}");
    }

    for (a, b) in [
        (100i8, 7i8),
        (-100, 7),
        (100, -7),
        (-100, -7),
        (-128, 2),
        (-128, -2),
        (-128, 3),
        (-128, -128),
    ] {
        assert_eq!(
            call8(&mut vm, "_div_i8", a as u8, b as u8) as i8,
            a / b,
            "i8 {a}/{b}"
        );
        assert_eq!(
            call8(&mut vm, "_rem_i8", a as u8, b as u8) as i8,
            a % b,
            "i8 {a}%{b}"
        );
    }

    // Check loop with live u8/u16 variables across div/rem calls (BC survival check)
    let addr = vm.sym("_loop_live_bc");
    let n: u8 = 5;
    let x: u16 = 1234;
    let d: u16 = 17;
    vm.cpu.sp = 0xF000;
    vm.cpu.write8(0xFFFF, 0x76);
    vm.cpu.a = n;
    vm.cpu.set_de(x);
    vm.cpu.push16(d);
    vm.cpu.push16(0xFFFF);
    vm.cpu.pc = addr;
    vm.cpu.halted = false;
    while !vm.cpu.halted {
        assert!(vm.cpu.steps < 1_000_000);
        vm.cpu.step(&mut vm.hal);
    }
    assert_eq!(vm.cpu.sp, 0xF000);
    let mut expected: u16 = 0;
    for i in 0..n {
        let xi = x.wrapping_add(i as u16);
        let q = xi / d;
        let r = xi % ((d as u8 as u16).wrapping_add(1));
        let q8 = i.wrapping_add(10) / 3;
        let r8 = i.wrapping_add(10) % 3;
        expected = expected
            .wrapping_add(q)
            .wrapping_add(r)
            .wrapping_add(q8 as u16)
            .wrapping_add(r8 as u16);
    }
    assert_eq!(vm.cpu.de(), expected, "loop_live_bc mismatch");
}

#[test]
fn z80_e2e_multi_file_mod_use_and_whole_program_lto() {
    let ext_asm = r#"
        .module mod_lto_ext
        .optsdcc -mz80 sdcccall(1)
        .area   _DATA
        .area   _INITIALIZED
        .area   _INITIALIZER
        .area   _CODE
        .globl  _ext_mul2
_ext_mul2::
        add     a, a
        ret
"#;
    let tmp = TempDirGuard::new("aun_e2e_mod_lto");
    fs::write(
        tmp.path.join("utils.aun"),
        r#"
pub struct Pair {
    a: u8,
    b: u8,
}

pub fn pair_sum(p: &Pair) -> u16 {
    (p.a as u16) +% (p.b as u16)
}
"#,
    )
    .unwrap();
    fs::write(
        tmp.path.join("audio.aun"),
        r#"
static mut BIAS: u8;

extern "asm" {
    fn _ext_mul2(v: u8 in a) -> u8 in a clobbers(A, F);
}

fn helper(v: u8) -> u16 {
    (_ext_mul2(v) +% BIAS) as u16
}

pub fn audio_init() {
    BIAS = 5u8;
}

pub fn audio_add(v: u8) -> u16 {
    helper(v) +% 10u16
}
"#,
    )
    .unwrap();
    fs::write(
        tmp.path.join("main.aun"),
        r#"
mod utils;
use utils::{Pair, pair_sum};
use audio::{audio_add, audio_init};

extern "asm" {
    fn _ext_mul2(v: u8 in a) -> u8 in a clobbers(A, F);
}

fn helper(v: u8) -> u16 {
    (_ext_mul2(v) as u16) +% 100u16
}

pub fn main_run(x: u8) -> u16 {
    audio_init();
    let p = Pair { a: x, b: x +% 2u8 };
    pair_sum(&p) +% helper(x) +% audio_add(3u8)
}
"#,
    )
    .unwrap();

    let main_p = tmp.path.join("main.aun");
    let audio_p = tmp.path.join("audio.aun");
    let (_, prog) = aun_front::compile_files(&[main_p.as_path(), audio_p.as_path()])
        .expect("multi-file mod/use LTO front compile");
    let (sdas, _ram_bytes, _max_stack) = compile_z80_sdasz80(
        "mod_lto_e2e",
        &prog,
        CompileOptions {
            ram_base: 0xC000,
            ..CompileOptions::release()
        },
    )
    .expect("compile_z80_sdasz80 should succeed");

    // Both top-level units' `pub fn`s are exported as C ABI wrappers, while submodule `pair_sum` is internal.
    assert!(sdas.contains(".globl  _main_run"));
    assert!(sdas.contains(".globl  _audio_add"));
    assert!(!sdas.contains(".globl  _pair_sum"));

    let ext_s = tmp.path.join("ext_mod.s");
    let ext_rel = tmp.path.join("ext_mod.rel");
    fs::write(&ext_s, ext_asm).unwrap();
    assemble_sdasz80(&ext_s, &ext_rel);

    let aun_s = tmp.path.join("mod_lto_e2e.s");
    let aun_rel = tmp.path.join("mod_lto_e2e.rel");
    fs::write(&aun_s, &sdas).unwrap();
    assemble_sdasz80(&aun_s, &aun_rel);

    let img = link_sdldz80(
        &tmp.path.join("mod_lto_img"),
        &[ext_rel.as_path(), aun_rel.as_path()],
    );
    let mut vm = DriverVm::from_image(img);

    let main_addr = vm.sym("_main_run");
    vm.cpu.sp = 0xF000;
    vm.cpu.write8(0xFFFF, 0x76);
    vm.cpu.push16(0xFFFF);
    vm.cpu.a = 7;
    vm.cpu.pc = main_addr;
    vm.cpu.halted = false;
    while !vm.cpu.halted {
        assert!(vm.cpu.steps < 1_000_000);
        vm.cpu.step(&mut vm.hal);
    }
    assert_eq!(vm.cpu.sp, 0xF000);
    // pair_sum(7, 9) = 16; main::helper(7) = 14 + 100 = 114; audio_add(3) = (6 + 5) + 10 = 21. Total = 151.
    assert_eq!(vm.cpu.de(), 151);

    // Verify `_audio_add` is also directly callable from C/ASM.
    let audio_addr = vm.sym("_audio_add");
    vm.cpu.sp = 0xF000;
    vm.cpu.write8(0xFFFF, 0x76);
    vm.cpu.push16(0xFFFF);
    vm.cpu.a = 4;
    vm.cpu.pc = audio_addr;
    vm.cpu.halted = false;
    while !vm.cpu.halted {
        assert!(vm.cpu.steps < 1_000_000);
        vm.cpu.step(&mut vm.hal);
    }
    assert_eq!(vm.cpu.sp, 0xF000);
    // (4*2 + 5) + 10 = 23
    assert_eq!(vm.cpu.de(), 23);
}

#[test]
fn z80_e2e_const_shifts_and_widening_mul16_to_32() {
    let src = r#"
        static mut IN_U16: u16 = 0u16;
        static mut IN_I16: i16 = 0i16;
        static mut IN_U32: u32 = 0u32;
        static mut IN_I32: i32 = 0i32;
        static mut IN_A: u16 = 0u16;
        static mut IN_B: u16 = 0u16;
        static mut IN_SA: i16 = 0i16;
        static mut IN_SB: i16 = 0i16;
        static mut OUT_U16: [u16; 12] = [0u16; 12];
        static mut OUT_I16: [i16; 12] = [0i16; 12];
        static mut OUT_U32: [u32; 16] = [0u32; 16];
        static mut OUT_I32: [i32; 16] = [0i32; 16];

        pub fn run_all() {
            test_shifts_and_mul(IN_U16, IN_I16, IN_U32, IN_I32, IN_A, IN_B, IN_SA, IN_SB);
        }

        fn test_shifts_and_mul(u: u16, s: i16, u32v: u32, s32v: i32, a: u16, b: u16, sa: i16, sb: i16) {
            let min_i16: i16 = 0x8000u16 as i16;
            OUT_U16[0] = u << 5u16;
            OUT_U16[1] = u << 6u16;
            OUT_U16[2] = u << 7u16;
            OUT_U16[3] = u << 11u16;
            OUT_U16[4] = u >> 4u16;
            OUT_U16[5] = u >> 5u16;
            OUT_U16[6] = u >> 6u16;
            OUT_U16[7] = u >> 7u16;
            OUT_U16[8] = u >> 11u16;
            OUT_U16[9] = u >> 15u16;
            OUT_U16[10] = u << 0u16;
            OUT_U16[11] = u >> 15u16;

            OUT_I16[0] = s << 5i16;
            OUT_I16[1] = s << 6i16;
            OUT_I16[2] = s >> 4i16;
            OUT_I16[3] = s >> 5i16;
            OUT_I16[4] = s >> 6i16;
            OUT_I16[5] = s >> 7i16;
            OUT_I16[6] = s >> 8i16;
            OUT_I16[7] = s >> 9i16;
            OUT_I16[8] = s >> 14i16;
            OUT_I16[9] = s >> 15i16;
            OUT_I16[10] = s >> 1i16;
            OUT_I16[11] = s << 9i16;

            OUT_U32[0] = u32v << 1u32;
            OUT_U32[1] = u32v << 4u32;
            OUT_U32[2] = u32v << 8u32;
            OUT_U32[3] = u32v << 9u32;
            OUT_U32[4] = u32v << 12u32;
            OUT_U32[5] = u32v << 20u32;
            OUT_U32[6] = u32v << 24u32;
            OUT_U32[7] = u32v << 29u32;
            OUT_U32[8] = u32v >> 1u32;
            OUT_U32[9] = u32v >> 4u32;
            OUT_U32[10] = u32v >> 8u32;
            OUT_U32[11] = u32v >> 10u32;
            OUT_U32[12] = u32v >> 13u32;
            OUT_U32[13] = u32v >> 20u32;
            OUT_U32[14] = u32v >> 24u32;
            OUT_U32[15] = u32v >> 30u32;

            OUT_I32[0] = s32v >> 1i32;
            OUT_I32[1] = s32v >> 4i32;
            OUT_I32[2] = s32v >> 8i32;
            OUT_I32[3] = s32v >> 10i32;
            OUT_I32[4] = s32v >> 13i32;
            OUT_I32[5] = s32v >> 16i32;
            OUT_I32[6] = s32v >> 20i32;
            OUT_I32[7] = s32v >> 24i32;
            OUT_I32[8] = s32v >> 27i32;
            OUT_I32[9] = s32v >> 30i32;
            OUT_I32[10] = s32v >> 31i32;
            OUT_I32[11] = ((0x8000u16 as u32) *% (b as u32)) as i32;
            OUT_I32[12] = ((a as u32) *% (b as u32)) as i32;
            OUT_I32[13] = (sa as i32) *% (sb as i32);
            OUT_I32[14] = (sa as i32) *% 300i32;
            OUT_I32[15] = (min_i16 as i32) *% (min_i16 as i32);
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front compile");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("compile_z80_with_options should succeed");

    assert!(
        !out.symbols.contains_key("__aun_mul32"),
        "widening 16x16->32 multiply must use __aun_mulu16_32 / __aun_muls16_32 instead of __aun_mul32:\n{}",
        out.asm_listing
    );
    assert!(out.symbols.contains_key("__aun_mulu16_32"));
    assert!(out.symbols.contains_key("__aun_muls16_32"));

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);

    let addr = |name: &str| out.globals.iter().find(|g| g.name == name).unwrap().addr;
    let u_val: u16 = 0xB35A;
    let s_val: i16 = -0x4CA6; // 0xB35A signed
    let u32_val: u32 = 0x9E37_79B9;
    let s32_val: i32 = -0x61C8_8647; // 0x9E37_79B9 signed
    let a_val: u16 = 0xFFFF;
    let b_val: u16 = 0xF00D;
    let sa_val: i16 = -12345;
    let sb_val: i16 = 23456;

    let write_u32 = |cpu: &mut Z80, a: u16, v: u32| {
        cpu.write16(a, (v & 0xFFFF) as u16);
        cpu.write16(a + 2, (v >> 16) as u16);
    };
    cpu.write16(addr("IN_U16"), u_val);
    cpu.write16(addr("IN_I16"), s_val as u16);
    write_u32(&mut cpu, addr("IN_U32"), u32_val);
    write_u32(&mut cpu, addr("IN_I32"), s32_val as u32);
    cpu.write16(addr("IN_A"), a_val);
    cpu.write16(addr("IN_B"), b_val);
    cpu.write16(addr("IN_SA"), sa_val as u16);
    cpu.write16(addr("IN_SB"), sb_val as u16);

    cpu.sp = 0xF000;
    cpu.write8(0xFFFF, 0x76);
    cpu.push16(0xFFFF);
    cpu.pc = out.symbols["run_all"];
    cpu.halted = false;
    while !cpu.halted {
        assert!(cpu.steps < 50_000, "Z80 step timeout");
        cpu.step(&mut hal);
    }

    let read_u32 = |cpu: &Z80, base: u16, idx: u16| -> u32 {
        let lo = cpu.read16(base + idx * 4) as u32;
        let hi = cpu.read16(base + idx * 4 + 2) as u32;
        lo | (hi << 16)
    };

    let ou16 = addr("OUT_U16");
    assert_eq!(cpu.read16(ou16), u_val << 5);
    assert_eq!(cpu.read16(ou16 + 2), u_val << 6);
    assert_eq!(cpu.read16(ou16 + 4), u_val << 7);
    assert_eq!(cpu.read16(ou16 + 6), u_val << 11);
    assert_eq!(cpu.read16(ou16 + 8), u_val >> 4);
    assert_eq!(cpu.read16(ou16 + 10), u_val >> 5);
    assert_eq!(cpu.read16(ou16 + 12), u_val >> 6);
    assert_eq!(cpu.read16(ou16 + 14), u_val >> 7);
    assert_eq!(cpu.read16(ou16 + 16), u_val >> 11);
    assert_eq!(cpu.read16(ou16 + 18), u_val >> 15);
    assert_eq!(cpu.read16(ou16 + 20), u_val);

    let oi16 = addr("OUT_I16");
    assert_eq!(cpu.read16(oi16) as i16, s_val << 5);
    assert_eq!(cpu.read16(oi16 + 2) as i16, s_val << 6);
    assert_eq!(cpu.read16(oi16 + 4) as i16, s_val >> 4);
    assert_eq!(cpu.read16(oi16 + 6) as i16, s_val >> 5);
    assert_eq!(cpu.read16(oi16 + 8) as i16, s_val >> 6);
    assert_eq!(cpu.read16(oi16 + 10) as i16, s_val >> 7);
    assert_eq!(cpu.read16(oi16 + 12) as i16, s_val >> 8);
    assert_eq!(cpu.read16(oi16 + 14) as i16, s_val >> 9);
    assert_eq!(cpu.read16(oi16 + 16) as i16, s_val >> 14);
    assert_eq!(cpu.read16(oi16 + 18) as i16, s_val >> 15);
    assert_eq!(cpu.read16(oi16 + 20) as i16, s_val >> 1);
    assert_eq!(cpu.read16(oi16 + 22) as i16, s_val << 9);

    let ou32 = addr("OUT_U32");
    assert_eq!(read_u32(&cpu, ou32, 0), u32_val << 1);
    assert_eq!(read_u32(&cpu, ou32, 1), u32_val << 4);
    assert_eq!(read_u32(&cpu, ou32, 2), u32_val << 8);
    assert_eq!(read_u32(&cpu, ou32, 3), u32_val << 9);
    assert_eq!(read_u32(&cpu, ou32, 4), u32_val << 12);
    assert_eq!(read_u32(&cpu, ou32, 5), u32_val << 20);
    assert_eq!(read_u32(&cpu, ou32, 6), u32_val << 24);
    assert_eq!(read_u32(&cpu, ou32, 7), u32_val << 29);
    assert_eq!(read_u32(&cpu, ou32, 8), u32_val >> 1);
    assert_eq!(read_u32(&cpu, ou32, 9), u32_val >> 4);
    assert_eq!(read_u32(&cpu, ou32, 10), u32_val >> 8);
    assert_eq!(read_u32(&cpu, ou32, 11), u32_val >> 10);
    assert_eq!(read_u32(&cpu, ou32, 12), u32_val >> 13);
    assert_eq!(read_u32(&cpu, ou32, 13), u32_val >> 20);
    assert_eq!(read_u32(&cpu, ou32, 14), u32_val >> 24);
    assert_eq!(read_u32(&cpu, ou32, 15), u32_val >> 30);

    let oi32 = addr("OUT_I32");
    assert_eq!(read_u32(&cpu, oi32, 0) as i32, s32_val >> 1);
    assert_eq!(read_u32(&cpu, oi32, 1) as i32, s32_val >> 4);
    assert_eq!(read_u32(&cpu, oi32, 2) as i32, s32_val >> 8);
    assert_eq!(read_u32(&cpu, oi32, 3) as i32, s32_val >> 10);
    assert_eq!(read_u32(&cpu, oi32, 4) as i32, s32_val >> 13);
    assert_eq!(read_u32(&cpu, oi32, 5) as i32, s32_val >> 16);
    assert_eq!(read_u32(&cpu, oi32, 6) as i32, s32_val >> 20);
    assert_eq!(read_u32(&cpu, oi32, 7) as i32, s32_val >> 24);
    assert_eq!(read_u32(&cpu, oi32, 8) as i32, s32_val >> 27);
    assert_eq!(read_u32(&cpu, oi32, 9) as i32, s32_val >> 30);
    assert_eq!(read_u32(&cpu, oi32, 10) as i32, s32_val >> 31);
    assert_eq!(
        read_u32(&cpu, oi32, 11),
        (0x8000u32).wrapping_mul(b_val as u32)
    );
    assert_eq!(
        read_u32(&cpu, oi32, 12),
        (a_val as u32).wrapping_mul(b_val as u32)
    );
    assert_eq!(
        read_u32(&cpu, oi32, 13) as i32,
        (sa_val as i32).wrapping_mul(sb_val as i32)
    );
    assert_eq!(
        read_u32(&cpu, oi32, 14) as i32,
        (sa_val as i32).wrapping_mul(300)
    );
    assert_eq!(
        read_u32(&cpu, oi32, 15) as i32,
        (-32768i32).wrapping_mul(-32768i32)
    );
}

#[test]
fn z80_e2e_fast_udivrem32_8_mul8_and_cmp16_idioms() {
    let src = r#"
        static mut SINK: u32 = 0u32;
        fn sink(x: u32) {
            SINK = SINK +% x;
        }

        pub fn div32_u8_cases(x: u32, d: u8) -> u32 {
            sink(0u32 / 10u32);
            sink(0u32 % 10u32);
            let q = x / 10u32;
            let r = x % 10u32;
            sink(q);
            sink(r);
            let qmax = 0xFFFF_FFFFu32 / 255u32;
            let rmax = 0xFFFF_FFFFu32 % 255u32;
            let q1 = 42u32 / 1u32;
            let q200 = 0x8000_0000u32 / 200u32;
            let r200 = 0x8000_0000u32 % 200u32;
            let dv = d as u32;
            let qd = x / dv;
            let rd = x % dv;
            qmax +% rmax +% q1 +% q200 +% r200 +% qd +% rd
        }

        pub fn mul8_cases(x: u8, y: u8) -> u8 {
            let a = x *% 0u8;
            let b = x *% 1u8;
            let c = x *% 3u8;
            let d = x *% 6u8;
            let e = x *% 10u8;
            let f = x *% 128u8;
            let g = x *% 255u8;
            let h = x *% y;
            a +% b +% c +% d +% e +% f +% g +% h
        }

        pub fn cmp16_cases(v: u16) -> u8 {
            let mut acc: u8 = 0u8;
            if v < 1u16 { acc = acc +% 1u8; }
            if v >= 1u16 { acc = acc +% 2u8; }
            if v == 1u16 { acc = acc +% 4u8; }
            if v != 1u16 { acc = acc +% 8u8; }
            if v < 256u16 { acc = acc +% 16u8; }
            if v >= 256u16 { acc = acc +% 32u8; }
            if v <= 255u16 { acc = acc +% 64u8; }
            if v > 255u16 { acc = acc +% 128u8; }
            acc
        }

        pub fn test_div32(x: u32) -> u32 {
            SINK = 0u32;
            div32_u8_cases(x, 17u8) +% (x / 10u32) +% (x % 10u32) +% SINK
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front compile");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("compile_z80_with_options");

    assert!(
        out.asm_listing.contains("__aun_udivrem32_8"),
        "expected fast u32/u8 divider:\n{}",
        out.asm_listing
    );
    assert!(
        !out.symbols.contains_key("__aun_udiv32"),
        "full 32-bit divider should not be linked when divisor fits u8:\n{}",
        out.asm_listing
    );
    assert!(
        out.asm_listing.contains("__aun_mul8"),
        "expected shared __aun_mul8 for dynamic u8 multiply:\n{}",
        out.asm_listing
    );

    let run_fn = |name: &str, hl: u16, de: u16, a: u8| -> (u16, u16, u8) {
        let mut cpu = Z80::new();
        let mut hal = MockHal::default();
        cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
            .copy_from_slice(&out.resident_bin);
        cpu.sp = 0xF000;
        cpu.write8(0xFFFF, 0x76);
        cpu.push16(0xFFFF);
        cpu.set_hl(hl);
        cpu.set_de(de);
        cpu.a = a;
        cpu.pc = out.symbols[name];
        cpu.halted = false;
        while !cpu.halted {
            assert!(cpu.steps < 50_000, "Z80 timeout in {name}");
            cpu.step(&mut hal);
        }
        (cpu.hl(), cpu.de(), cpu.a)
    };

    for &x in &[0u32, 123_456_789u32, 0xFFFF_FFFFu32] {
        let (rhl, rde, _) = run_fn("test_div32", (x >> 16) as u16, x as u16, 0);
        let got32 = ((rhl as u32) << 16) | (rde as u32);
        let expected32 = (x / 10)
            .wrapping_add(x % 10)
            .wrapping_add(0xFFFF_FFFFu32 / 255)
            .wrapping_add(0xFFFF_FFFFu32 % 255)
            .wrapping_add(42)
            .wrapping_add(0x8000_0000u32 / 200)
            .wrapping_add(0x8000_0000u32 % 200)
            .wrapping_add(x / 17)
            .wrapping_add(x % 17)
            .wrapping_add(x / 10)
            .wrapping_add(x % 10);
        assert_eq!(got32, expected32, "u32/u8 mismatch for x={x:#x}");
    }

    for &(vx, vy) in &[(0u8, 0u8), (7, 13), (0xFF, 0xFF), (129, 5)] {
        let (_, _, got8) = run_fn("mul8_cases", 0, vy as u16, vx);
        let expected8 = vx
            .wrapping_mul(0)
            .wrapping_add(vx.wrapping_mul(1))
            .wrapping_add(vx.wrapping_mul(3))
            .wrapping_add(vx.wrapping_mul(6))
            .wrapping_add(vx.wrapping_mul(10))
            .wrapping_add(vx.wrapping_mul(128))
            .wrapping_add(vx.wrapping_mul(255))
            .wrapping_add(vx.wrapping_mul(vy));
        assert_eq!(got8, expected8, "mul8 mismatch for x={vx}, y={vy}");
    }

    for &v in &[0u16, 1, 2, 255, 256, 65535] {
        let (_, _, got_cmp) = run_fn("cmp16_cases", v, 0, 0);
        let mut expected_cmp = 0u8;
        if v < 1 {
            expected_cmp |= 1;
        }
        if v >= 1 {
            expected_cmp |= 2;
        }
        if v == 1 {
            expected_cmp |= 4;
        }
        if v != 1 {
            expected_cmp |= 8;
        }
        if v < 256 {
            expected_cmp |= 16;
        }
        if v >= 256 {
            expected_cmp |= 32;
        }
        if v <= 255 {
            expected_cmp |= 64;
        }
        if v > 255 {
            expected_cmp |= 128;
        }
        assert_eq!(got_cmp, expected_cmp, "cmp16 mismatch for v={v}");
    }
}

#[test]
fn z80_e2e_u32_eq_avoids_aun_ram_copies() {
    // 1. Minimal module comparing two u32 globals in control flow and bool expressions:
    //    only the 8 bytes for G_A + G_B should exist in __aun_ram (0 bytes of scratch copies).
    let minimal_src = r#"
static mut G_A: u32 = 0u32;
static mut G_B: u32 = 0u32;

pub fn cmp_ne_branch() -> u8 {
    if G_A != G_B {
        1u8
    } else {
        0u8
    }
}

pub fn cmp_eq_bool() -> bool {
    G_A == G_B
}
"#;
    let min_prog = aun_front::compile_str(0, minimal_src).expect("front");
    let min_out = aun_z80::compile_z80_with_options(
        &min_prog,
        &[],
        CompileOptions {
            code_origin: 0x0100,
            ram_base: 0x8000,
            ..CompileOptions::release()
        },
    )
    .expect("Z80 compile minimal u32 eq");
    assert!(
        !min_out.asm_listing.contains("ld (0x800")
            && !min_out.asm_listing.contains("ld (__aun_ram"),
        "expected zero scratch stores to __aun_ram for u32 ==/!=:\n{}",
        min_out.asm_listing
    );

    let min_sdas = aun_z80::compile_z80_sdasz80("u32_eq_min", &min_prog, CompileOptions::release())
        .expect("sdasz80 compile minimal u32 eq");
    assert!(
        min_sdas.0.contains("ld de, (__aun_ram"),
        "expected direct global load into DE in sdasz80:\n{}",
        min_sdas.0
    );
    assert!(
        !min_sdas.0.contains("__aun_ram + 8") && !min_sdas.0.contains("ld (__aun_ram"),
        "expected zero scratch copies to __aun_ram for u32 ==/!=:\n{}",
        min_sdas.0
    );

    // 2. Comprehensive u32 / i32 equality and inequality E2E tests across globals,
    //    constants, IX struct fields, aliasing (same ptr), and runtime array slots.
    let src = r#"
struct Pair32 {
    x: u32,
    y: u32,
}

static mut G_A: u32 = 0u32;
static mut G_B: u32 = 0u32;
static mut G_IA: i32 = 0i32;
static mut G_IB: i32 = 0i32;
static mut G_P1: Pair32 = Pair32 { x: 0u32, y: 0u32 };
static mut G_P2: Pair32 = Pair32 { x: 0u32, y: 0u32 };
static mut G_KEY: u32 = 0u32;
static mut G_IDX: u8 = 0u8;
static mut G_ARR: [u32; 2] = [0u32, 0u32];

fn check_ix_vs_arg(p: &Pair32, k: u32) -> u8 {
    let mut mask: u8 = 0u8;
    if p.x == k {
        mask = mask | 0x01u8;
    }
    if p.y != 0xABCD_0000u32 {
        mask = mask | 0x02u8;
    }
    if p.x == p.y {
        mask = mask | 0x04u8;
    }
    if p.x == p.x {
        mask = mask | 0x08u8;
    }
    mask
}

fn check_ix_alias(p: &Pair32, q: &Pair32) -> bool {
    p.x == q.x
}

pub fn run_u32_eq_suite() -> u16 {
    let mut res: u16 = 0u16;
    if G_A != G_B {
        res = res | 0x0001u16;
    }
    if G_A == G_B {
        res = res | 0x0002u16;
    }
    if G_A == 0u32 {
        res = res | 0x0004u16;
    }
    if 0x1234_0000u32 == G_B {
        res = res | 0x0008u16;
    }
    if G_IA == -1i32 {
        res = res | 0x0010u16;
    }
    if G_IA != G_IB {
        res = res | 0x0020u16;
    }
    let b_eq: bool = G_A == G_B;
    if b_eq {
        res = res | 0x0040u16;
    }
    let ix_bits: u8 = check_ix_vs_arg(&G_P1, G_KEY);
    res = res | ((ix_bits as u16) << 8u16);
    if check_ix_alias(&G_P1, &G_P2) {
        res = res | 0x0080u16;
    }
    if check_ix_alias(&G_P1, &G_P1) && (G_ARR[G_IDX] == G_KEY) {
        res = res | 0x1000u16;
    }
    res
}
"#;
    let prog = aun_front::compile_str(0, src).expect("front");
    let out = aun_z80::compile_z80_with_options(
        &prog,
        &[],
        CompileOptions {
            code_origin: 0x0100,
            ram_base: 0x8000,
            ..CompileOptions::release()
        },
    )
    .expect("Z80 compile u32 eq suite");

    let sdas = aun_z80::compile_z80_sdasz80("u32_eq_suite", &prog, CompileOptions::release())
        .expect("sdasz80 compile u32 eq suite");
    assert!(sdas.0.contains("run_u32_eq_suite"));

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);

    let g_addr = |name: &str| -> usize {
        out.globals.iter().find(|g| g.name == name).unwrap().addr as usize
    };
    let write_u32 = |cpu: &mut Z80, addr: usize, v: u32| {
        let b = v.to_le_bytes();
        cpu.ram[addr..addr + 4].copy_from_slice(&b);
    };

    type Case = (u32, u32, i32, i32, u32, u32, u32, u32, u32, u8, u32, u32);
    let cases: &[Case] = &[
        // Matching both halves
        (
            0x1234_5678,
            0x1234_5678,
            -1,
            -1,
            0x9999_0001,
            0xABCD_0000,
            0x9999_0001,
            0x0,
            0x9999_0001,
            0,
            0x9999_0001,
            0,
        ),
        // Low half differs, high half equal
        (
            0x1234_5678,
            0x1234_5679,
            -1,
            0,
            0x1111_2222,
            0x1111_2223,
            0x1111_2222,
            0,
            0x1111_2222,
            1,
            0,
            0x1111_2222,
        ),
        // Low half equal, high half differs
        (
            0x1234_5678,
            0x1235_5678,
            0x7FFF_0000,
            -0x7FFF_0000,
            0xAAAA_5555,
            0xAAAA_5555,
            0xBBBB_5555,
            0,
            0xAAAA_5555,
            1,
            0,
            0xFFFF_FFFF,
        ),
        // Zero and high-word const checks
        (
            0,
            0x1234_0000,
            -0x8000_0000,
            -0x8000_0000,
            0x0000_0001,
            0xABCD_0000,
            0x0000_0002,
            0,
            0x0000_0001,
            0,
            0,
            0,
        ),
    ];

    for &(ga, gb, gia, gib, p1x, p1y, p2x, p2y, key, idx, a0, a1) in cases {
        write_u32(&mut cpu, g_addr("G_A"), ga);
        write_u32(&mut cpu, g_addr("G_B"), gb);
        write_u32(&mut cpu, g_addr("G_IA"), gia as u32);
        write_u32(&mut cpu, g_addr("G_IB"), gib as u32);
        write_u32(&mut cpu, g_addr("G_P1"), p1x);
        write_u32(&mut cpu, g_addr("G_P1") + 4, p1y);
        write_u32(&mut cpu, g_addr("G_P2"), p2x);
        write_u32(&mut cpu, g_addr("G_P2") + 4, p2y);
        write_u32(&mut cpu, g_addr("G_KEY"), key);
        cpu.ram[g_addr("G_IDX")] = idx;
        write_u32(&mut cpu, g_addr("G_ARR"), a0);
        write_u32(&mut cpu, g_addr("G_ARR") + 4, a1);

        cpu.sp = 0x7FFF;
        cpu.write8(0xFFFF, 0x76);
        cpu.push16(0xFFFF);
        cpu.pc = out.symbols["run_u32_eq_suite"];
        cpu.halted = false;
        while !cpu.halted {
            assert!(cpu.steps < 50_000, "Z80 timeout in run_u32_eq_suite");
            cpu.step(&mut hal);
        }

        let mut expected: u16 = 0;
        if ga != gb {
            expected |= 0x0001;
        }
        if ga == gb {
            expected |= 0x0002 | 0x0040;
        }
        if ga == 0 {
            expected |= 0x0004;
        }
        if gb == 0x1234_0000 {
            expected |= 0x0008;
        }
        if gia == -1 {
            expected |= 0x0010;
        }
        if gia != gib {
            expected |= 0x0020;
        }
        if p1x == p2x {
            expected |= 0x0080;
        }
        let mut ix_bits: u16 = 0;
        if p1x == key {
            ix_bits |= 0x01;
        }
        if p1y != 0xABCD_0000 {
            ix_bits |= 0x02;
        }
        if p1x == p1y {
            ix_bits |= 0x04;
        }
        ix_bits |= 0x08;
        expected |= ix_bits << 8;
        let arr_val = if idx == 0 { a0 } else { a1 };
        if arr_val == key {
            expected |= 0x1000;
        }
        assert_eq!(
            cpu.hl(),
            expected,
            "mismatch for case ga={ga:#x} gb={gb:#x} p1=({p1x:#x},{p1y:#x}) key={key:#x}"
        );
    }
}

#[test]
fn z80_e2e_mulu16_32_and_muls16_32_8x16_fast_path() {
    let src = r#"
static mut IN_UA: u16 = 0u16;
static mut IN_UB: u16 = 0u16;
static mut OUT_U: u32 = 0u32;
static mut IN_SA: i16 = 0i16;
static mut IN_SB: i16 = 0i16;
static mut OUT_S: i32 = 0i32;

pub fn mul_u16_32() -> u32 {
    let r: u32 = (IN_UA as u32) * (IN_UB as u32);
    OUT_U = r;
    r
}

pub fn mul_s16_32() -> i32 {
    let r: i32 = (IN_SA as i32) * (IN_SB as i32);
    OUT_S = r;
    r
}
"#;
    let prog = aun_front::compile_str(0, src).expect("front");
    let out = aun_z80::compile_z80_with_options(
        &prog,
        &[],
        CompileOptions {
            code_origin: 0x0100,
            ram_base: 0x8000,
            ..CompileOptions::release()
        },
    )
    .expect("Z80 compile mul16->32 fast path");

    // WCET must remain finitely boundable through __aun_mulu16_32 / __aun_muls16_32.
    let wcet_dbg =
        aun_z80::wcet::compute_wcet(&prog, &out.asm_listing, &out.symbols, &out.overlays);
    assert!(
        out.fn_wcet_tstates.get("mul_u16_32").copied().unwrap_or(0) > 0,
        "expected finite WCET for mul_u16_32: bounds={:?}",
        wcet_dbg.fn_bounds
    );
    assert!(
        out.fn_wcet_tstates.get("mul_s16_32").copied().unwrap_or(0) > 0,
        "expected finite WCET for mul_s16_32: bounds={:?}",
        wcet_dbg.fn_bounds
    );

    let sdas = aun_z80::compile_z80_sdasz80("mul16_32", &prog, CompileOptions::release())
        .expect("sdasz80 compile mul16->32");
    assert!(sdas.0.contains("__aun_mulu16_32_8lp"));

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    let g = |name: &str| -> usize {
        out.globals.iter().find(|g| g.name == name).unwrap().addr as usize
    };

    let run_u = |cpu: &mut Z80, hal: &mut MockHal, a: u16, b: u16| -> (u32, u64) {
        cpu.ram[g("IN_UA")..g("IN_UA") + 2].copy_from_slice(&a.to_le_bytes());
        cpu.ram[g("IN_UB")..g("IN_UB") + 2].copy_from_slice(&b.to_le_bytes());
        cpu.sp = 0x7FFF;
        cpu.write8(0xFFFF, 0x76);
        cpu.push16(0xFFFF);
        cpu.pc = out.symbols["mul_u16_32"];
        cpu.halted = false;
        cpu.steps = 0;
        let t0 = cpu.tstates;
        while !cpu.halted {
            assert!(cpu.steps < 5_000, "Z80 timeout in mul_u16_32({a}, {b})");
            cpu.step(hal);
        }
        let elapsed = cpu.tstates - t0;
        let out_addr = g("OUT_U");
        let mem_val = u32::from_le_bytes([
            cpu.ram[out_addr],
            cpu.ram[out_addr + 1],
            cpu.ram[out_addr + 2],
            cpu.ram[out_addr + 3],
        ]);
        let reg_val = ((cpu.hl() as u32) << 16) | (cpu.de() as u32);
        assert_eq!(mem_val, reg_val, "OUT_U != HL:DE for {a:#x} * {b:#x}");
        (mem_val, elapsed)
    };

    let run_s = |cpu: &mut Z80, hal: &mut MockHal, a: i16, b: i16| -> (i32, u64) {
        cpu.ram[g("IN_SA")..g("IN_SA") + 2].copy_from_slice(&a.to_le_bytes());
        cpu.ram[g("IN_SB")..g("IN_SB") + 2].copy_from_slice(&b.to_le_bytes());
        cpu.sp = 0x7FFF;
        cpu.write8(0xFFFF, 0x76);
        cpu.push16(0xFFFF);
        cpu.pc = out.symbols["mul_s16_32"];
        cpu.halted = false;
        cpu.steps = 0;
        let t0 = cpu.tstates;
        while !cpu.halted {
            assert!(cpu.steps < 5_000, "Z80 timeout in mul_s16_32({a}, {b})");
            cpu.step(hal);
        }
        let elapsed = cpu.tstates - t0;
        let out_addr = g("OUT_S");
        let mem_val = i32::from_le_bytes([
            cpu.ram[out_addr],
            cpu.ram[out_addr + 1],
            cpu.ram[out_addr + 2],
            cpu.ram[out_addr + 3],
        ]);
        let reg_val = (((cpu.hl() as u32) << 16) | (cpu.de() as u32)) as i32;
        assert_eq!(mem_val, reg_val, "OUT_S != HL:DE for {a} * {b}");
        (mem_val, elapsed)
    };

    let u_edge: &[u16] = &[
        0, 1, 2, 0x00FF, 0x0100, 0x0101, 0x7FFF, 0x8000, 0x8001, 0xFFFF,
    ];
    for &a in u_edge {
        for &b in u_edge {
            let (got, _) = run_u(&mut cpu, &mut hal, a, b);
            assert_eq!(
                got,
                (a as u32) * (b as u32),
                "u16*u16 failed: {a:#x} * {b:#x}"
            );
        }
    }

    let s_edge: &[i16] = &[
        0, 1, -1, 127, -128, 255, -255, 256, -256, 0x7FFF, -0x7FFF, -32768,
    ];
    for &a in s_edge {
        for &b in s_edge {
            let (got, _) = run_s(&mut cpu, &mut hal, a, b);
            assert_eq!(got, (a as i32) * (b as i32), "i16*i16 failed: {a} * {b}");
        }
    }

    // Verify 8x16 fast path triggers on either operand having high byte == 0 and saves T-states.
    let (v_lhs8, t_lhs8) = run_u(&mut cpu, &mut hal, 0x00FF, 0xFFFF);
    let (v_rhs8, t_rhs8) = run_u(&mut cpu, &mut hal, 0xFFFF, 0x00FF);
    let (v_full, t_full) = run_u(&mut cpu, &mut hal, 0x01FF, 0xFFFF);
    assert_eq!(v_lhs8, 0x00FF * 0xFFFF);
    assert_eq!(v_rhs8, 0xFFFF * 0x00FF);
    assert_eq!(v_full, 0x01FF * 0xFFFF);
    assert!(
        t_lhs8 + 150 < t_full,
        "expected LHS hi==0 fast path to save >=150 T-states (lhs8={t_lhs8}, full16={t_full})"
    );
    assert!(
        t_rhs8 + 150 < t_full,
        "expected RHS hi==0 fast path to save >=150 T-states (rhs8={t_rhs8}, full16={t_full})"
    );

    let (vs_fast, ts_fast) = run_s(&mut cpu, &mut hal, -255, 0x7FFF);
    let (vs_full, ts_full) = run_s(&mut cpu, &mut hal, -257, 0x7FFF);
    assert_eq!(vs_fast, -255 * 0x7FFF);
    assert_eq!(vs_full, -257 * 0x7FFF);
    assert!(
        ts_fast + 150 < ts_full,
        "expected signed abs-hi==0 fast path to save >=150 T-states (fast={ts_fast}, full={ts_full})"
    );
}

#[test]
fn z80_e2e_issue52_u16_bitpack_8bit_de_accumulators_and_spillover_soundness() {
    let src = r#"
        pub fn pack_bbb88(b: u8, c: u8, d: u8) -> u16 {
            (unsafe { mem_read_u8(0xF01Eu16) } as u16)
                | (((unsafe { mem_read_u8(0xF022u16) } & 0x03u8) as u16) << 3)
                | (((unsafe { mem_read_u8(0xF01Fu16) } & 0x07u8) as u16) << 5)
                | ((b as u16) << 8)
                | ((c as u16) << 10)
                | ((d as u16) << 13)
        }

        pub fn pack_if_shr_u16mask(cond: bool, a: u8, b: u8, s: u8, p: u8, q: u8) -> u16 {
            let add_m = (((a +% b) & 0x03u8) as u16) << 8;
            let sel = if cond { a & 0x03u8 } else { b & 0x07u8 };
            let m16 = ((p as u16) & 0x0003u16) << 3;
            let shr5 = ((s >> 5) as u16) << 5;
            (sel as u16) | m16 | shr5 | add_m | ((q as u16) << 10)
        }

        pub fn pack_mid_clobber(a: u8, b: u8, p: u8, q: u8) -> u16 {
            (((p & 0x07u8) as u16) << 2)
                | ((((a +% b) & 0x03u8) as u16) << 8)
                | ((q as u16) << 10)
        }

        pub fn pack_tree_with_const(a: u8, b: u8, c: u8, d: u8) -> u16 {
            (((a & 0x07u8) as u16) | (((b & 0x0Fu8) as u16) << 3))
                | (0x0400u16 | ((c as u16) << 11) | ((d as u16) << 14))
        }

        pub fn pack_low_only(a: u8, b: u8) -> u16 {
            ((a & 0x07u8) as u16) | (((b & 0x0Fu8) as u16) << 3)
        }

        pub fn pack_high_only(a: u8, b: u8) -> u16 {
            ((a as u16) << 8) | ((b as u16) << 12)
        }

        fn helper_add1(x: u8) -> u8 {
            x +% 1u8
        }

        pub fn pack_with_call_and_bc(n: u8, x: u8, y: u8) -> u16 {
            let mut acc: u16 = 0u16;
            let mut i: u8 = 0u8;
            while i < n {
                let lo = (x +% i) & 0x07u8;
                let hi = helper_add1(y +% i);
                acc = acc ^ ((lo as u16) | (((y & 0x03u8) as u16) << 3) | ((hi as u16) << 8));
                i = i +% 1u8;
            }
            acc
        }

        pub fn pack_unmasked_spillover(a: u8, b: u8, c: u8) -> u16 {
            ((a as u16) << 3) | ((b as u16) << 5) | ((c as u16) << 10)
        }

        pub fn pack_if_mixed_unmasked(cond: bool, a: u8, b: u8) -> u16 {
            let v = if cond { a & 0x03u8 } else { b };
            (v as u16) << 5
        }

        pub fn main() -> u16 {
            unsafe { mem_write_u8(0xF01Eu16, 0x05u8) };
            unsafe { mem_write_u8(0xF022u16, 0xFEu8) }; // & 0x03 = 2 -> << 3 = 0x0010
            unsafe { mem_write_u8(0xF01Fu16, 0xABu8) }; // & 0x07 = 3 -> << 5 = 0x0060
            // low = 0x05 | 0x10 | 0x60 = 0x75
            // high: b=0x03 -> 0x0300, c=0x05 -> 0x1400, d=0x06 -> 0xC000 => 0xD700
            let r1 = pack_bbb88(0x03u8, 0x05u8, 0x06u8);
            if r1 != 0xD775u16 {
                return 0xE001u16;
            }

            // Test cond=true (a&3=1) and cond=false (b&7=6)
            // true: sel=1, m16=(0xFD&3)<<3=0x08, shr5=(0xE0>>5)<<5=0xE0 => lo=0xE9
            //       add_m=((37+6)&3)<<8 = 0x0300, q=0x0B<<10 = 0x2C00 => hi=0x2F00
            let r2 = pack_if_shr_u16mask(true, 37u8, 6u8, 0xE0u8, 0xFDu8, 0x0Bu8);
            if r2 != 0x2FE9u16 {
                return 0xE002u16;
            }
            // false: sel=7, m16=0x18, shr5=0xA0 => lo=0xBF, add_m=0x0100, q=0x15<<10=0x5400 => hi=0x5500
            let r3 = pack_if_shr_u16mask(false, 0x02u8, 0xFFu8, 0xA3u8, 0x03u8, 0x15u8);
            if r3 != 0x55BFu16 {
                return 0xE003u16;
            }
            if pack_mid_clobber(37u8, 6u8, 0xFDu8, 0x0Bu8) != (0x14u16 | 0x0300u16 | 0x2C00u16) {
                return 0xE00Eu16;
            }

            // Tree with const
            // (0xF3&7)=3 | ((0xAA&0xF)=0xA << 3 = 0x50) = 0x53
            // 0x0400 | (0x05 << 11 = 0x2800) | (0x02 << 14 = 0x8000) = 0xAC00
            let r4 = pack_tree_with_const(0xF3u8, 0xAAu8, 0x05u8, 0x02u8);
            if r4 != 0xAC53u16 {
                return 0xE004u16;
            }

            if pack_low_only(0xF5u8, 0xF9u8) != (0x05u16 | (0x09u16 << 3)) {
                return 0xE005u16;
            }
            if pack_high_only(0x3Au8, 0x0Cu8) != 0xFA00u16 {
                return 0xE006u16;
            }

            // Loop with BC live locals + helper call inside bit-pack
            // i=0: lo=1, y&3<<3=0x10 => 0x11; hi=helper(2+0)=3 => 0x0311
            // i=1: lo=2, y&3<<3=0x10 => 0x12; hi=helper(2+1)=4 => 0x0412
            // 0x0311 ^ 0x0412 = 0x0703
            let r5 = pack_with_call_and_bc(2u8, 1u8, 2u8);
            if r5 != 0x0703u16 {
                return 0xE007u16;
            }

            // CRITICAL SOUNDNESS: arbitrary/unmasked u8 spillover above bit 7 MUST NEVER be dropped!
            if pack_unmasked_spillover(0xFFu8, 0x00u8, 0x00u8) != 0x07F8u16 {
                return 0xE008u16;
            }
            if pack_unmasked_spillover(0x00u8, 0xFFu8, 0x00u8) != 0x1FE0u16 {
                return 0xE009u16;
            }
            if pack_unmasked_spillover(0x00u8, 0x00u8, 0xFFu8) != 0xFC00u16 {
                return 0xE00Au16;
            }
            if pack_unmasked_spillover(0xA5u8, 0x5Au8, 0x3Cu8) != 0xFF68u16 {
                return 0xE00Bu16;
            }
            if pack_if_mixed_unmasked(true, 0xFFu8, 0xFFu8) != 0x0060u16 {
                return 0xE00Cu16;
            }
            if pack_if_mixed_unmasked(false, 0x01u8, 0xFFu8) != 0x1FE0u16 {
                return 0xE00Du16;
            }

            0x5252u16
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front");
    aun_ir::verify::verify_program(&prog).expect("verify");

    for (is_release, opts) in [
        (false, CompileOptions::debug()),
        (true, CompileOptions::release()),
    ] {
        let out = aun_z80::compile_z80_with_options(&prog, &[], opts).expect("compile_z80");
        if is_release {
            let fn_asm = |label: &str| -> String {
                let mut inside = false;
                let mut lines = Vec::new();
                for line in out.asm_listing.lines() {
                    let trimmed = line.trim();
                    if trimmed == format!("{label}:") {
                        inside = true;
                    } else if inside
                        && trimmed.ends_with(':')
                        && !trimmed.starts_with(&format!("{label}_"))
                    {
                        break;
                    }
                    if inside {
                        lines.push(line);
                    }
                }
                lines.join("\n")
            };

            for name in [
                "pack_bbb88",
                "pack_if_shr_u16mask",
                "pack_tree_with_const",
                "pack_low_only",
                "pack_high_only",
            ] {
                let asm = fn_asm(name);
                assert!(
                    !asm.contains("add hl, hl"),
                    "{name} must not emit add hl, hl widening:\n{asm}"
                );
                assert!(
                    !asm.contains(", hl") && !asm.contains("hl, (__aun_ram"),
                    "{name} must not emit intermediate HL stores/loads in __aun_ram:\n{asm}"
                );
            }
            let bbb_asm = fn_asm("pack_bbb88");
            assert!(
                !bbb_asm.contains("ld h, 0x00") && !bbb_asm.contains("ld h, 0"),
                "pack_bbb88 must not zero-extend intermediate terms with ld h, 0:\n{bbb_asm}"
            );
            assert!(
                bbb_asm.contains("or e") && bbb_asm.contains("or d"),
                "pack_bbb88 should accumulate low/high bytes in E and D:\n{bbb_asm}"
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
            assert!(cpu.steps < 200_000, "Z80 timeout on #52");
            cpu.step(&mut hal);
        }
        assert_eq!(cpu.sp, 0xF000);
        assert_eq!(
            cpu.hl(),
            0x5252,
            "unexpected result 0x{:04X} (is_release={is_release})",
            cpu.hl()
        );
    }
}

#[test]
fn z80_e2e_issue60_dce_cmp_s16_and_cold_outliner() {
    let src = r#"
        #[inline(always)]
        fn sync_ball_px_dead(x: i16) -> u8 {
            ((x >> 6) & 0x00FF) as u8
        }

        // >= 3 cold signed i16 ordered compares trigger shared `__aun_cmp_s16` helper for cold blocks,
        // while keeping hot-loop signed i16 compares inline (`_cmp_ovf_`).
        #[inline(never)]
        fn cold_cmp_classify(a: i16, b: i16) -> u8 {
            let mut m: u8 = 0u8;
            if a < b { m = m | 1u8; }
            if a <= b { m = m | 2u8; }
            if a > b { m = m | 4u8; }
            if a >= b { m = m | 8u8; }
            m
        }

        #[inline(never)]
        fn hot_loop_cmp(arr: &[i16], lim: i16) -> u8 {
            let mut cnt: u8 = 0u8;
            let mut i: u16 = 0u16;
            while i < arr.len() {
                if arr[i] < lim {
                    cnt = cnt +% 1u8;
                }
                i = i +% 1u16;
            }
            cnt +% sync_ball_px_dead(lim)
        }

        static mut SAMPLES: [i16; 6] = [-32767i16, -257i16, -1i16, 0i16, 257i16, 32767i16];

        pub fn main() -> u16 {
            let mut checksum: u16 = 0u16;
            let i16_min: i16 = -32767i16 -% 1i16;
            // Exercise edge-case pairs including i16 overflow (MIN vs MAX, -1 vs 32767, etc.)
            let m0: u8 = cold_cmp_classify(i16_min, 32767i16);
            let m1: u8 = cold_cmp_classify(32767i16, i16_min);
            let m2: u8 = cold_cmp_classify(-1i16, -1i16);
            let m3: u8 = cold_cmp_classify(-20000i16, 20000i16);
            let m4: u8 = cold_cmp_classify(20000i16, -20000i16);
            // Expect m0==3 (<,<=), m1==12 (>,>=), m2==10 (<=,>=), m3==3, m4==12
            if m0 != 3u8 || m1 != 12u8 || m2 != 10u8 || m3 != 3u8 || m4 != 12u8 {
                return 0xDEADu16;
            }
            let hc: u8 = hot_loop_cmp(&SAMPLES, 100i16);
            checksum = (m0 as u16) +% ((m1 as u16) << 4) +% ((m2 as u16) << 8) +% (hc as u16);
            checksum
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

        assert!(
            !out.symbols.contains_key("sync_ball_px_dead"),
            "fully inlined non-pub function must be DCE'd before codegen (release={is_release})"
        );
        assert!(
            out.asm_listing.contains("call __aun_cmp_s16"),
            "cold signed i16 compares should call __aun_cmp_s16 (release={is_release})"
        );
        let hot_start = out.asm_listing.find("hot_loop_cmp:").unwrap();
        let hot_end = out.asm_listing[hot_start..]
            .find("\nmain:")
            .map(|o| hot_start + o)
            .unwrap_or(out.asm_listing.len());
        let hot_asm = &out.asm_listing[hot_start..hot_end];
        assert!(
            !hot_asm.contains("call __aun_cmp_s16"),
            "hot loop signed i16 compare must stay inline, not call __aun_cmp_s16:\n{hot_asm}"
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
                cpu.steps < 100_000,
                "Z80 timeout on #60 (release={is_release})"
            );
            cpu.step(&mut hal);
        }
        assert_eq!(cpu.sp, 0xBFFF);
        assert_ne!(
            cpu.hl(),
            0xDEAD,
            "cold_cmp_classify failed (release={is_release}):\n{}",
            out.asm_listing
        );
        results.push(cpu.hl());
    }
    assert_eq!(results[0], results[1], "debug/release mismatch on #60");
    assert_ne!(results[0], 0xDEAD);
}

#[test]
fn z80_e2e_issue67_1_no_dead_zext_before_mulu16_32() {
    let src = r#"
        static mut MULT: u16 = 12u16;
        static mut SCORE: u32 = 0u32;

        pub fn add_score_raw(base_pts_10: u16) -> u32 {
            let pts: u32 = ((base_pts_10 as u32) *% (MULT as u32) +% 5u32) / 10u32;
            SCORE = SCORE +% pts;
            SCORE
        }

        pub fn main() -> u16 {
            let s1: u32 = add_score_raw(25u16);
            let s2: u32 = add_score_raw(100u16);
            (s1 +% s2) as u16
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("compile_z80");

    // Extract add_score_raw body before `call __aun_mulu16_32` and verify no dead zero-extension!
    let start = out
        .asm_listing
        .find("add_score_raw:")
        .expect("missing add_score_raw");
    let rest = &out.asm_listing[start..];
    let mul_pos = rest
        .find("call __aun_mulu16_32")
        .expect("expected call __aun_mulu16_32");
    let before_mul = &rest[..mul_pos];
    assert!(
        !before_mul.contains("xor a"),
        "expected dead u16->u32 zero-extension eliminated before __aun_mulu16_32:\n{before_mul}"
    );
    assert!(
        !before_mul.contains("push de"),
        "expected direct BC/DE load without push de/pop bc shuffle:\n{before_mul}"
    );

    // Execute on Z80 emulator:
    // s1 = (25 * 12 + 5) / 10 = 305 / 10 = 30
    // s2 = 30 + (100 * 12 + 5) / 10 = 30 + 120 = 150
    // s1 + s2 = 180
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
        assert!(cpu.steps < 50_000, "Z80 timeout on #67-1");
        cpu.step(&mut hal);
    }
    assert_eq!(cpu.hl(), 180);
}

#[test]
fn z80_e2e_issue69_multi_space_swap_boundary_bidirectional_and_bank_safe() {
    // Issue #69: A single `#[swap_boundary(MainRam, Stage3High)]` state spans
    // two disjoint code spaces:
    //  - `MainRam` has a tight budget after Resident so Stage3 cannot fit in MainRam alone.
    //  - `Stage3High` lives inside `HighWindow` (`0xC000..0xFFFF`), which overlaps a
    //    switchable bank (`VramAlu`).
    //  - Bank-switching functions (`requires bank(VramAlu)`) MUST stay pinned in `MainRam`.
    //  - Pure functions and bank-safe `const` tables spill automatically into `Stage3High`.
    //  - Bidirectional calls (`MainRam` -> `Stage3High` -> `MainRam`) link cleanly without E005.
    //  - `on_swap` receives both co-resident `LoadOp` entries on a single `transit(Stage3)`.
    let src = r#"
        target pc88_multi : z80 {
            space MainRam : flat @ 0x0100..0x035F;
            space Stage3High : flat @ 0xD600..0xDF7F;
            bank_group HighWindow @ 0xC000..0xFFFF {
                bank MainHigh @ 0xC000..0xEFFF;
                bank VramAlu @ 0xC000..0xFFFF;
                default MainHigh;
                switch(to) {
                    MainHigh => { io_out(0xF0u8, 0x00u8); }
                    VramAlu  => { io_out(0xF0u8, 0x80u8); }
                }
            }
            stack MainStack @ 0xBF00..0xBFFF;
            on_swap(ops: &const [LoadOp]) => copy_swap(ops);
        }

        static mut SWAP_COUNT: u8 = 0u8;
        static mut BANK_TOUCHED: u8 = 0u8;

        extern "asm" {
            fn copy_blob_stub(src: u16 in HL, dst: u16 in DE, len: u16 in BC);
        }

        fn copy_swap(ops: &const [LoadOp]) {
            let n: u16 = ops.len();
            SWAP_COUNT = n as u8;
            let mut i: u16 = 0u16;
            while i < n {
                let op: LoadOp = ops[i];
                let src: u16 = 0x7000u16 +% ((op.blob_id as u16) << 11u16);
                copy_blob_stub(src, op.dst, op.size);
                i = i +% 1u16;
            }
        }

        // Large Stage3-only ROM table (> 256B) so MainRam alone overflows and spills to Stage3High.
        const STAGE3_LUT: [u8; 320] = [
            1u8, 2u8, 3u8, 4u8, 5u8, 6u8, 7u8, 8u8, 9u8, 10u8, 11u8, 12u8, 13u8, 14u8, 15u8, 16u8,
            17u8, 18u8, 19u8, 20u8, 21u8, 22u8, 23u8, 24u8, 25u8, 26u8, 27u8, 28u8, 29u8, 30u8, 31u8, 32u8,
            1u8, 2u8, 3u8, 4u8, 5u8, 6u8, 7u8, 8u8, 9u8, 10u8, 11u8, 12u8, 13u8, 14u8, 15u8, 16u8,
            17u8, 18u8, 19u8, 20u8, 21u8, 22u8, 23u8, 24u8, 25u8, 26u8, 27u8, 28u8, 29u8, 30u8, 31u8, 32u8,
            1u8, 2u8, 3u8, 4u8, 5u8, 6u8, 7u8, 8u8, 9u8, 10u8, 11u8, 12u8, 13u8, 14u8, 15u8, 16u8,
            17u8, 18u8, 19u8, 20u8, 21u8, 22u8, 23u8, 24u8, 25u8, 26u8, 27u8, 28u8, 29u8, 30u8, 31u8, 32u8,
            1u8, 2u8, 3u8, 4u8, 5u8, 6u8, 7u8, 8u8, 9u8, 10u8, 11u8, 12u8, 13u8, 14u8, 15u8, 16u8,
            17u8, 18u8, 19u8, 20u8, 21u8, 22u8, 23u8, 24u8, 25u8, 26u8, 27u8, 28u8, 29u8, 30u8, 31u8, 32u8,
            1u8, 2u8, 3u8, 4u8, 5u8, 6u8, 7u8, 8u8, 9u8, 10u8, 11u8, 12u8, 13u8, 14u8, 15u8, 16u8,
            17u8, 18u8, 19u8, 20u8, 21u8, 22u8, 23u8, 24u8, 25u8, 26u8, 27u8, 28u8, 29u8, 30u8, 31u8, 32u8,
            1u8, 2u8, 3u8, 4u8, 5u8, 6u8, 7u8, 8u8, 9u8, 10u8, 11u8, 12u8, 13u8, 14u8, 15u8, 16u8,
            17u8, 18u8, 19u8, 20u8, 21u8, 22u8, 23u8, 24u8, 25u8, 26u8, 27u8, 28u8, 29u8, 30u8, 31u8, 32u8,
            1u8, 2u8, 3u8, 4u8, 5u8, 6u8, 7u8, 8u8, 9u8, 10u8, 11u8, 12u8, 13u8, 14u8, 15u8, 16u8,
            17u8, 18u8, 19u8, 20u8, 21u8, 22u8, 23u8, 24u8, 25u8, 26u8, 27u8, 28u8, 29u8, 30u8, 31u8, 32u8,
            1u8, 2u8, 3u8, 4u8, 5u8, 6u8, 7u8, 8u8, 9u8, 10u8, 11u8, 12u8, 13u8, 14u8, 15u8, 16u8,
            17u8, 18u8, 19u8, 20u8, 21u8, 22u8, 23u8, 24u8, 25u8, 26u8, 27u8, 28u8, 29u8, 30u8, 31u8, 32u8,
            1u8, 2u8, 3u8, 4u8, 5u8, 6u8, 7u8, 8u8, 9u8, 10u8, 11u8, 12u8, 13u8, 14u8, 15u8, 16u8,
            17u8, 18u8, 19u8, 20u8, 21u8, 22u8, 23u8, 24u8, 25u8, 26u8, 27u8, 28u8, 29u8, 30u8, 31u8, 32u8,
            1u8, 2u8, 3u8, 4u8, 5u8, 6u8, 7u8, 8u8, 9u8, 10u8, 11u8, 12u8, 13u8, 14u8, 15u8, 16u8,
            17u8, 18u8, 19u8, 20u8, 21u8, 22u8, 23u8, 24u8, 25u8, 26u8, 27u8, 28u8, 29u8, 30u8, 31u8, 32u8
        ];

        // Bank-switching helper: MUST remain pinned in MainRam (spaces[0])!
        #[cold]
        #[requires(bank(VramAlu))]
        fn stage3_vram_blit(v: u8) -> u8 {
            BANK_TOUCHED = BANK_TOUCHED +% 1u8;
            v +% 7u8
        }

        // Pure helper: calls back into MainRam (`stage3_vram_blit` via `stage3_blit_bridge`)
        // AND reads `STAGE3_LUT` — exercises bidirectional calls across co-resident spaces!
        #[cold]
        fn stage3_blit_bridge(v: u8) -> u8 {
            with bank(VramAlu) {
                stage3_vram_blit(v)
            }
        }

        #[cold]
        fn stage3_pure_heavy(k: u8) -> u16 {
            let mut acc: u16 = 0u16;
            if k == 0u8 { acc = acc +% (STAGE3_LUT[0u16] as u16); }
            if k == 1u8 { acc = acc +% (STAGE3_LUT[1u16] as u16); }
            if k == 2u8 { acc = acc +% (STAGE3_LUT[2u16] as u16); }
            if k == 3u8 { acc = acc +% (STAGE3_LUT[3u16] as u16); }
            if k == 4u8 { acc = acc +% (STAGE3_LUT[4u16] as u16); }
            if k == 5u8 { acc = acc +% (STAGE3_LUT[5u16] as u16); }
            if k == 6u8 { acc = acc +% (STAGE3_LUT[6u16] as u16); }
            if k == 7u8 { acc = acc +% (STAGE3_LUT[7u16] as u16); }
            if k == 8u8 { acc = acc +% (STAGE3_LUT[8u16] as u16); }
            if k == 9u8 { acc = acc +% (STAGE3_LUT[9u16] as u16); }
            if k == 10u8 { acc = acc +% (STAGE3_LUT[10u16] as u16); }
            if k == 11u8 { acc = acc +% (STAGE3_LUT[11u16] as u16); }
            if k == 12u8 { acc = acc +% (STAGE3_LUT[12u16] as u16); }
            if k == 13u8 { acc = acc +% (STAGE3_LUT[13u16] as u16); }
            if k == 14u8 { acc = acc +% (STAGE3_LUT[14u16] as u16); }
            if k == 15u8 { acc = acc +% (STAGE3_LUT[15u16] as u16); }
            if k == 16u8 { acc = acc +% (STAGE3_LUT[16u16] as u16); }
            if k == 17u8 { acc = acc +% (STAGE3_LUT[17u16] as u16); }
            if k == 18u8 { acc = acc +% (STAGE3_LUT[18u16] as u16); }
            if k == 19u8 { acc = acc +% (STAGE3_LUT[19u16] as u16); }
            if k == 20u8 { acc = acc +% (STAGE3_LUT[20u16] as u16); }
            if k == 21u8 { acc = acc +% (STAGE3_LUT[21u16] as u16); }
            if k == 22u8 { acc = acc +% (STAGE3_LUT[22u16] as u16); } if k == 23u8 { acc = acc +% (STAGE3_LUT[23u16] as u16); } if k == 24u8 { acc = acc +% (STAGE3_LUT[24u16] as u16); } if k == 25u8 { acc = acc +% (STAGE3_LUT[25u16] as u16); } if k == 26u8 { acc = acc +% (STAGE3_LUT[26u16] as u16); }
            if k == 27u8 { acc = acc +% (STAGE3_LUT[27u16] as u16); } if k == 28u8 { acc = acc +% (STAGE3_LUT[28u16] as u16); } if k == 29u8 { acc = acc +% (STAGE3_LUT[29u16] as u16); } if k == 30u8 { acc = acc +% (STAGE3_LUT[30u16] as u16); } if k == 31u8 { acc = acc +% (STAGE3_LUT[31u16] as u16); }
            let lut_v: u8 = STAGE3_LUT[k as u16];
            let blitted: u8 = stage3_blit_bridge(lut_v);
            acc +% (blitted as u16)
        }

        #[dispatch(patchable)]
        machine Game {
            initial Boot;
            state Boot;
            #[swap_boundary(MainRam, Stage3High)]
            state Stage3 { bonus: u8 }

            transitions {
                Boot -> Stage3;
                Stage3 -> Boot;
            }

            on Boot {
                fn step(&mut self, k: u8) -> u16 {
                    k as u16
                }
            }

            on Stage3 {
                fn step(&mut self, k: u8) -> u16 {
                    let h: u16 = stage3_pure_heavy(k);
                    h +% (self.bonus as u16)
                }
            }
        }

        static mut G_GAME: Game;

        pub fn main() -> u16 {
            G_GAME = Game::new();
            G_GAME.transit(Stage3 { bonus: 10u8 });
            let r1: u16 = G_GAME.step(4u8); // STAGE3_LUT[4]=5 -> acc=5, blitted=5+7=12, +bonus 10 = 27
            let r2: u16 = G_GAME.step(9u8); // STAGE3_LUT[9]=10 -> acc=10, blitted=10+7=17, +bonus 10 = 37
            r1 +% r2 +% ((SWAP_COUNT as u16) *% 100u16) +% ((BANK_TOUCHED as u16) *% 1000u16)
        }
    "#;

    let copy_stub_asm = aun_z80::ExternalAsm {
        name: "copy_stub.s".to_string(),
        source: r#"
.area _CODE
copy_blob_stub::
    ld a, b
    or c
    ret z
    ldir
    ret
"#
        .to_string(),
        is_startup: false,
        owner_state: None,
    };

    let prog = aun_front::compile_str(0, src).expect("front compile #69");
    let out = aun_z80::compile_z80_with_external_asms(
        &prog,
        &[copy_stub_asm],
        CompileOptions {
            code_origin: 0x0100,
            ram_base: 0x6000,
            overlay_load_align: 256,
            ..CompileOptions::release()
        },
    )
    .expect("compile_z80 #69 multi-space swap_boundary");

    // Verify Stage3 produced two co-resident blobs: one in MainRam and one in Stage3High
    let stage3_blobs: Vec<_> = out
        .overlays
        .iter()
        .filter(|o| o.state_name == "Stage3")
        .collect();
    assert_eq!(
        stage3_blobs.len(),
        2,
        "expected 2 co-resident blobs for Stage3 (MainRam + Stage3High), got: {:?}",
        stage3_blobs
            .iter()
            .map(|o| (&o.space_name, o.origin, o.bin.len()))
            .collect::<Vec<_>>()
    );
    let main_blob = stage3_blobs
        .iter()
        .find(|o| o.space_name == "MainRam")
        .expect("MainRam blob");
    let high_blob = stage3_blobs
        .iter()
        .find(|o| o.space_name == "Stage3High")
        .expect("Stage3High blob");
    assert!(
        main_blob.origin >= 0x0100 && main_blob.origin < 0x0800,
        "MainRam blob origin 0x{:04X} out of MainRam",
        main_blob.origin
    );
    assert!(
        high_blob.origin >= 0xD600 && high_blob.origin <= 0xDF7F,
        "Stage3High blob origin 0x{:04X} out of Stage3High",
        high_blob.origin
    );
    assert!(
        !main_blob.bin.is_empty() && !high_blob.bin.is_empty(),
        "both co-resident blobs must be non-empty"
    );
    // Bank-switching functions MUST be pinned in MainRam, never in Stage3High!
    assert!(
        main_blob.asm_listing.contains("stage3_vram_blit:"),
        "bank-switching stage3_vram_blit must stay pinned in MainRam"
    );
    assert!(
        !high_blob.asm_listing.contains("stage3_vram_blit:"),
        "bank-switching stage3_vram_blit must NOT spill into Stage3High"
    );
    assert!(
        main_blob.asm_listing.contains("stage3_blit_bridge:"),
        "BankEnter caller stage3_blit_bridge must stay pinned in MainRam"
    );
    // Verify Stage3High received BOTH spilled code (`stage3_pure_heavy`) and spilled LUT
    assert!(
        high_blob.asm_listing.contains("stage3_pure_heavy:")
            && high_blob.asm_listing.contains("STAGE3_LUT"),
        "expected both pure code and LUT to spill into Stage3High"
    );

    // Execute end-to-end on the Z80 emulator!
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    for ovl in &out.overlays {
        let stage_addr = 0x7000usize + ((ovl.id as usize) << 11);
        cpu.ram[stage_addr..stage_addr + ovl.bin.len()].copy_from_slice(&ovl.bin);
    }
    cpu.sp = 0xBFFF;
    cpu.write8(0xFFFF, 0x76);
    cpu.push16(0xFFFF);
    cpu.pc = out.code_origin;
    cpu.halted = false;
    let mut high_pc_hits = 0usize;
    let mut prev_writes = 0usize;
    let mut vram_active = false;
    while !cpu.halted {
        assert!(cpu.steps < 50_000, "Z80 timeout on #69");
        if cpu.pc >= 0xD600 && cpu.pc <= 0xDF7F {
            assert!(
                !vram_active,
                "PC executed Stage3High (0x{:04X}) while VramAlu bank was active!",
                cpu.pc
            );
            high_pc_hits += 1;
        }
        cpu.step(&mut hal);
        while prev_writes < hal.opn_writes.len() {
            vram_active = hal.opn_writes[prev_writes].0 == 0x80;
            prev_writes += 1;
        }
    }
    assert_eq!(cpu.sp, 0xBFFF);
    assert!(
        !vram_active && hal.opn_writes.len() == 4,
        "expected 2 bank enter/exit pairs, got {:?}",
        hal.opn_writes
    );
    assert!(
        high_pc_hits > 0,
        "expected Z80 to actually execute spilled code in Stage3High"
    );
    // Expected: r1(27) + r2(37) + SWAP_COUNT(2)*100 + BANK_TOUCHED(2)*1000 = 2264
    assert_eq!(
        cpu.hl(),
        2264,
        "expected 2264 (r1=27, r2=37, swap_ops=2, bank_calls=2), got {}",
        cpu.hl()
    );
}

#[test]
fn z80_e2e_issue70_multi_space_bin_packer_probes_secondary_and_best_fit() {
    // Issue #70: With `overlay_load_align = 256` and a tight secondary space (`SecHigh`, 256 B),
    // when the primary overlay only slightly exceeds its aligned budget:
    //  - Moving the largest candidate (`BIG_LUT`, 248 B) into `SecHigh` would overflow 256 B
    //    once secondary blob overhead (SMC table / glue) is included.
    //  - The bin-packer must probe the real assembled secondary blob size, roll back any
    //    overspill, and prefer a smaller best-fit candidate (`small_helper`) so both spaces fit.
    let src = r#"
        target pc88_tight : z80 {
            space MainRam : flat @ 0x0100..0x03FF;
            space SecHigh : flat @ 0xD600..0xD6FF;
            stack MainStack @ 0xBF00..0xBFFF;
            on_swap(ops: &const [LoadOp]) => copy_swap(ops);
        }

        extern "asm" {
            fn copy_blob_stub(src: u16 in HL, dst: u16 in DE, len: u16 in BC);
        }

        fn copy_swap(ops: &const [LoadOp]) {
            let n: u16 = ops.len();
            let mut i: u16 = 0u16;
            while i < n {
                let op: LoadOp = ops[i];
                let src: u16 = 0x7000u16 +% ((op.blob_id as u16) << 10u16);
                copy_blob_stub(src, op.dst, op.size);
                i = i +% 1u16;
            }
        }

        // 248 B table: fits raw (248 <= 256), but exceeds 256 B once secondary SMC/glue is added
        // if paired with code or when primary only needs a small spill.
        const BIG_LUT: [u8; 248] = [
            1u8, 2u8, 3u8, 4u8, 5u8, 6u8, 7u8, 8u8,
            9u8, 10u8, 11u8, 12u8, 13u8, 14u8, 15u8, 16u8,
            1u8, 2u8, 3u8, 4u8, 5u8, 6u8, 7u8, 8u8,
            9u8, 10u8, 11u8, 12u8, 13u8, 14u8, 15u8, 16u8,
            1u8, 2u8, 3u8, 4u8, 5u8, 6u8, 7u8, 8u8,
            9u8, 10u8, 11u8, 12u8, 13u8, 14u8, 15u8, 16u8,
            1u8, 2u8, 3u8, 4u8, 5u8, 6u8, 7u8, 8u8,
            9u8, 10u8, 11u8, 12u8, 13u8, 14u8, 15u8, 16u8,
            1u8, 2u8, 3u8, 4u8, 5u8, 6u8, 7u8, 8u8,
            9u8, 10u8, 11u8, 12u8, 13u8, 14u8, 15u8, 16u8,
            1u8, 2u8, 3u8, 4u8, 5u8, 6u8, 7u8, 8u8,
            9u8, 10u8, 11u8, 12u8, 13u8, 14u8, 15u8, 16u8,
            1u8, 2u8, 3u8, 4u8, 5u8, 6u8, 7u8, 8u8,
            9u8, 10u8, 11u8, 12u8, 13u8, 14u8, 15u8, 16u8,
            1u8, 2u8, 3u8, 4u8, 5u8, 6u8, 7u8, 8u8,
            9u8, 10u8, 11u8, 12u8, 13u8, 14u8, 15u8, 16u8,
            1u8, 2u8, 3u8, 4u8, 5u8, 6u8, 7u8, 8u8,
            9u8, 10u8, 11u8, 12u8, 13u8, 14u8, 15u8, 16u8,
            1u8, 2u8, 3u8, 4u8, 5u8, 6u8, 7u8, 8u8,
            9u8, 10u8, 11u8, 12u8, 13u8, 14u8, 15u8, 16u8,
            1u8, 2u8, 3u8, 4u8, 5u8, 6u8, 7u8, 8u8,
            9u8, 10u8, 11u8, 12u8, 13u8, 14u8, 15u8, 16u8,
            1u8, 2u8, 3u8, 4u8, 5u8, 6u8, 7u8, 8u8,
            9u8, 10u8, 11u8, 12u8, 13u8, 14u8, 15u8, 16u8,
            1u8, 2u8, 3u8, 4u8, 5u8, 6u8, 7u8, 8u8,
            9u8, 10u8, 11u8, 12u8, 13u8, 14u8, 15u8, 16u8,
            1u8, 2u8, 3u8, 4u8, 5u8, 6u8, 7u8, 8u8,
            9u8, 10u8, 11u8, 12u8, 13u8, 14u8, 15u8, 16u8,
            1u8, 2u8, 3u8, 4u8, 5u8, 6u8, 7u8, 8u8,
            9u8, 10u8, 11u8, 12u8, 13u8, 14u8, 15u8, 16u8,
            1u8, 2u8, 3u8, 4u8, 5u8, 6u8, 7u8, 8u8
        ];

        const MID_LUT: [u8; 224] = [2u8; 224];

        #[cold]
        fn small_helper(x: u8) -> u8 {
            let a: u8 = x +% 3u8;
            let b: u8 = a ^ 0x15u8;
            b +% 1u8
        }

        #[cold]
        fn mid_helper(k: u8) -> u8 {
            let mut s: u8 = BIG_LUT[k as u16];
            s = s +% MID_LUT[k as u16];
            s = s +% small_helper(k);
            s
        }

        #[dispatch(patchable)]
        machine App {
            initial Boot;
            state Boot;
            #[swap_boundary(MainRam, SecHigh)]
            state Work;

            transitions {
                Boot -> Work;
                Work -> Boot;
            }

            on Boot {
                fn step(&mut self, k: u8) -> u8 {
                    k
                }
            }

            on Work {
                fn step(&mut self, k: u8) -> u8 {
                    mid_helper(k)
                }
            }
        }

        static mut G_APP: App;

        pub fn main() -> u8 {
            G_APP = App::new();
            G_APP.transit(Work);
            G_APP.step(4u8)
        }
    "#;
    let ext_asm = aun_z80::ExternalAsm {
        name: "stub.s".to_string(),
        source: r#"
.area _CODE
copy_blob_stub::
    ld a, b
    or c
    ret z
    ldir
    ret
"#
        .to_string(),
        is_startup: false,
        owner_state: None,
    };
    let prog = aun_front::compile_str(0, src).expect("issue #70 source should compile");
    let compile = |program: &aun_ir::IrProgram, max_pack_effort| {
        aun_z80::compile_z80_with_external_asms(
            program,
            std::slice::from_ref(&ext_asm),
            CompileOptions {
                code_origin: 0x0100,
                ram_base: 0x6000,
                overlay_load_align: 256,
                max_pack_effort,
                ..CompileOptions::release()
            },
        )
    };
    super::check_pack_effort(src, compile);
    let out = compile(&prog, false)
        .expect("issue #70 tight multi-space overlay should pack without E006");
    let main_blob = out
        .overlays
        .iter()
        .find(|o| o.space_name == "MainRam")
        .expect("expected MainRam overlay blob");
    let sec_blob = out
        .overlays
        .iter()
        .find(|o| o.space_name == "SecHigh")
        .expect("expected a spilled SecHigh overlay blob");
    assert!(
        main_blob.bin.len() <= 512,
        "MainRam blob ({} B) must fit within 512 B aligned budget",
        main_blob.bin.len()
    );
    assert!(
        sec_blob.bin.len() <= 256,
        "SecHigh blob ({} B) must fit within 256 B budget",
        sec_blob.bin.len()
    );
    assert!(
        !sec_blob.asm_listing.contains("BIG_LUT:")
            && !sec_blob.asm_listing.contains("MID_LUT:")
            && sec_blob.bin.len() < 100,
        "best-fit spill should move a small function rather than overspilling BIG_LUT/MID_LUT:\n{}",
        sec_blob.asm_listing
    );
}

#[test]
fn z80_e2e_issue546_lo0_signed_i16_cmp_and_speed_s16_helper_threshold() {
    // Issue #546 Part 1: symmetric `lo == 0x00` signed 16-bit constant compares (`x > 0x0400`,
    // `0x0400 < x`, `x <= 0x0400`, `x >= 0x0401`, `x > -0x0400`, `x <= 0x7F00`, `x > -32768`)
    // lower to the 9-byte branchless byte-level sequence without `_cmp_ovf_` stubs, and match
    // exact i16 semantics at every boundary.
    let lo0_src = r#"
        const I16_MIN: i16 = -32767i16 -% 1i16;
        struct Vec2 {
            x: i16,
            y: i16,
        }
        static mut V: Vec2 = Vec2 { x: 0i16, y: 0i16 };
        static mut V2: Vec2 = Vec2 { x: 0i16, y: 0i16 };

        #[inline(never)]
        #[hot]
        fn check_lo0_branches(x: i16) -> u8 {
            let mut m: u8 = 0u8;
            if 0x0400i16 < x { m = m | 1u8; }
            if x <= 0x0400i16 { m = m | 2u8; }
            if x >= 0x0401i16 { m = m | 4u8; }
            if x < 0x0401i16 { m = m | 8u8; }
            if x > -1024i16 { m = m | 16u8; }
            if x <= -1024i16 { m = m | 32u8; }
            if x > I16_MIN { m = m | 64u8; }
            if x <= 0x7F00i16 { m = m | 128u8; }
            m
        }

        #[inline(never)]
        #[hot]
        fn check_lo0_ix_and_bool(v: &Vec2) -> u8 {
            let mut m: u8 = 0u8;
            if v.x > 0x0400i16 { m = m | 1u8; }
            if v.y <= -1024i16 { m = m | 2u8; }
            let b: bool = v.x > 0x0400i16;
            if b { m = m | 4u8; }
            m
        }

        const CASES: [i16; 14] = [
            I16_MIN, -32767i16, -1025i16, -1024i16, -1023i16,
            -1i16, 0i16, 1i16,
            1023i16, 1024i16, 1025i16,
            32512i16, 32513i16, 32767i16,
        ];
        const EXPECTED: [u8; 14] = [
            // b0:(>1024) b1:(<=1024) b2:(>=1025) b3:(<1025) b4:(>-1024) b5:(<=-1024) b6:(>-32768) b7:(<=32512)
            0xAAu8, // -32768: b1,b3,b5,b7
            0xEAu8, // -32767: b1,b3,b5,b6,b7
            0xEAu8, // -1025:  b1,b3,b5,b6,b7
            0xEAu8, // -1024:  b1,b3,b5,b6,b7
            0xDAu8, // -1023:  b1,b3,b4,b6,b7
            0xDAu8, // -1:     b1,b3,b4,b6,b7
            0xDAu8, // 0:      b1,b3,b4,b6,b7
            0xDAu8, // 1:      b1,b3,b4,b6,b7
            0xDAu8, // 1023:   b1,b3,b4,b6,b7
            0xDAu8, // 1024:   b1,b3,b4,b6,b7
            0xD5u8, // 1025:   b0,b2,b4,b6,b7
            0xD5u8, // 32512:  b0,b2,b4,b6,b7
            0x55u8, // 32513:  b0,b2,b4,b6
            0x55u8, // 32767:  b0,b2,b4,b6
        ];

        pub fn main() -> u8 {
            for i in 0u8..14u8 {
                let x: i16 = CASES[i];
                if check_lo0_branches(x) != EXPECTED[i] {
                    return i +% 1u8;
                }
            }
            V.x = 1024i16;
            V.y = -1024i16;
            if check_lo0_ix_and_bool(&V) != 2u8 { return 30u8; }
            V2.x = 1025i16;
            V2.y = -1023i16;
            if check_lo0_ix_and_bool(&V2) != 5u8 { return 31u8; }
            0u8
        }
    "#;
    let prog = aun_front::compile_str(0, lo0_src).expect("front lo0");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("compile lo0");
    // In `check_lo0_branches` and `check_lo0_ix_and_bool` (`#[hot]`), every `lo == 0` compare
    // must take the 9-byte branchless `xor 0x80; ld h, a; xor a; sub lo; ld a, cb; sbc a, h`
    // fast path — zero `_cmp_ovf_` stubs and zero `__aun_cmp_s16` calls.
    assert!(
        !out.asm_listing.contains("_cmp_ovf_")
            && !out.asm_listing.contains("call __aun_cmp_s16")
            && out.asm_listing.contains("sbc a, h")
            && out.asm_listing.contains("sub (ix"),
        "issue #546: #[hot] lo==0 signed constant compares should emit branchless sub/sbc a,h fast path:\n{}",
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
        assert!(cpu.steps < 200_000, "Z80 timeout on #546 part 1");
        cpu.step(&mut hal);
    }
    assert_eq!(cpu.a, 0, "issue #546 part 1 failed at case {}", cpu.a);

    // Issue #546 Part 2: under OptGoal::Speed, loop-hot functions with many general s16 compares
    // (>= 6 outside loops, >= 10 everywhere) share `__aun_cmp_s16`, while `#[hot]` and small
    // loop-hot helpers (<= 5 compares) stay inline.
    let policy_src = r#"
        static mut X: [i16; 12] = [0i16; 12];
        static mut ACC: u8 = 0u8;

        #[inline(never)]
        fn many_cmps_loop_hot(n: u8) {
            for i in 0u8..n {
                let v: i16 = X[i];
                if v < 11i16 { ACC = ACC +% 1u8; }
                if v > 22i16 { ACC = ACC +% 1u8; }
                if v <= 33i16 { ACC = ACC +% 1u8; }
                if v >= 44i16 { ACC = ACC +% 1u8; }
                if v < 55i16 { ACC = ACC +% 1u8; }
                if v > 66i16 { ACC = ACC +% 1u8; }
                if v <= 77i16 { ACC = ACC +% 1u8; }
                if v >= 88i16 { ACC = ACC +% 1u8; }
                if v < 99i16 { ACC = ACC +% 1u8; }
                if v > 111i16 { ACC = ACC +% 1u8; }
            }
        }

        #[inline(never)]
        fn med_cmps_loop_hot(v: i16) {
            if v < 11i16 { ACC = ACC +% 1u8; }
            if v > 22i16 { ACC = ACC +% 1u8; }
            if v <= 33i16 { ACC = ACC +% 1u8; }
            if v >= 44i16 { ACC = ACC +% 1u8; }
            if v < 55i16 { ACC = ACC +% 1u8; }
            if v > 66i16 { ACC = ACC +% 1u8; }
        }

        #[inline(never)]
        #[hot]
        fn hot_explicit(v: i16) {
            if v < 11i16 { ACC = ACC +% 1u8; }
            if v > 22i16 { ACC = ACC +% 1u8; }
            if v <= 33i16 { ACC = ACC +% 1u8; }
            if v >= 44i16 { ACC = ACC +% 1u8; }
            if v < 55i16 { ACC = ACC +% 1u8; }
            if v > 66i16 { ACC = ACC +% 1u8; }
        }

        #[inline(never)]
        fn small_loop_hot(v: i16) {
            if v < 11i16 { ACC = ACC +% 1u8; }
            if v > 22i16 { ACC = ACC +% 1u8; }
            if v <= 33i16 { ACC = ACC +% 1u8; }
        }

        pub fn main() -> u8 {
            ACC = 0u8;
            X[0] = 50i16;
            X[1] = 10i16;
            for i in 0u8..2u8 {
                med_cmps_loop_hot(X[i]);
                hot_explicit(X[i]);
                small_loop_hot(X[i]);
            }
            many_cmps_loop_hot(2u8);
            ACC
        }
    "#;
    let mut prog2 = aun_front::compile_str(0, policy_src).expect("front policy");
    prog2.opt_goal = aun_ir::OptGoal::Speed;
    let out2 = aun_z80::compile_z80_with_options(&prog2, &[], CompileOptions::release())
        .expect("compile policy");

    let extract = |name: &str| -> &str {
        let needle = format!("{name}:");
        let start = out2.asm_listing.find(&needle).expect(&needle);
        let tail = &out2.asm_listing[start..];
        let mut end = tail.len();
        for (idx, line) in tail.lines().enumerate().skip(1) {
            let trimmed = line.trim();
            if !trimmed.is_empty()
                && !trimmed.starts_with('.')
                && !trimmed.starts_with(';')
                && !line.starts_with(' ')
                && !line.starts_with('\t')
                && trimmed.ends_with(':')
                && !trimmed.starts_with(&format!("{name}_"))
            {
                end = tail
                    .lines()
                    .take(idx)
                    .map(|l| l.len() + 1)
                    .sum::<usize>()
                    .min(tail.len());
                break;
            }
        }
        &tail[..end]
    };

    let many_asm = extract("many_cmps_loop_hot");
    assert!(
        many_asm.contains("call __aun_cmp_s16") && !many_asm.contains("_cmp_ovf_"),
        "issue #546: >=10 s16 compares under Speed must use __aun_cmp_s16 even in loops:\n{many_asm}"
    );
    let med_asm = extract("med_cmps_loop_hot");
    assert!(
        med_asm.contains("call __aun_cmp_s16") && !med_asm.contains("_cmp_ovf_"),
        "issue #546: >=6 non-loop s16 compares in loop-hot fn under Speed must use __aun_cmp_s16:\n{med_asm}"
    );
    let hot_asm = extract("hot_explicit");
    assert!(
        !hot_asm.contains("call __aun_cmp_s16")
            && (hot_asm.contains("_cmp_ovf_") || hot_asm.contains("sbc hl, de")),
        "issue #546: #[hot] fn must keep inline s16 compares:\n{hot_asm}"
    );
    let small_asm = extract("small_loop_hot");
    assert!(
        !small_asm.contains("call __aun_cmp_s16")
            && (small_asm.contains("_cmp_ovf_") || small_asm.contains("sbc hl, de")),
        "issue #546: small (<=5) loop-hot resident helper must keep inline s16 compares:\n{small_asm}"
    );

    // Execute Part 2 on Z80 to confirm exact runtime sum:
    // X[0]=50: med(4: >22,>=44,<55? yes: >22(1),>=44(1),<55(1) = 3), hot(3), small(1: >22) -> 7
    // X[1]=10: med(3: <11,<=33,<55), hot(3), small(2: <11,<=33) -> 8
    // many(50): >22,>=44,<55,<=77,<99 = 5; many(10): <11,<=33,<55,<=77,<99 = 5 -> 10
    // Total = 7 + 8 + 10 = 25.
    let mut cpu2 = Z80::new();
    let mut hal2 = MockHal::default();
    cpu2.ram[out2.code_origin as usize..out2.code_origin as usize + out2.resident_bin.len()]
        .copy_from_slice(&out2.resident_bin);
    cpu2.pc = out2.code_origin;
    cpu2.sp = 0xBFFF;
    cpu2.write8(0xFFFF, 0x76);
    cpu2.push16(0xFFFF);
    cpu2.halted = false;
    while !cpu2.halted {
        assert!(cpu2.steps < 200_000, "Z80 timeout on #546 part 2");
        cpu2.step(&mut hal2);
    }
    assert_eq!(cpu2.a, 25, "issue #546 part 2 runtime sum mismatch");
}

#[test]
fn z80_e2e_issue565_clamp_spring_d_branchless_lo0_cmp() {
    // Issue #565: non-#[hot] / Size-mode `d > 1024i16` (`0x0400 < d`) and `d <= 1024i16`
    // must use the 9-byte branchless `lo == 0` sequence instead of calling `__aun_cmp_s16`.
    let src = r#"
        const I16_MIN: i16 = -32767i16 -% 1i16;

        #[inline(never)]
        pub fn stage_common_clamp_spring_d(d: i16) -> i16 {
            if d > 1024i16 {
                1024i16
            } else if d < -1024i16 {
                -1024i16
            } else {
                d
            }
        }

        const INPUTS: [i16; 9] = [
            I16_MIN, -1025i16, -1024i16, -1023i16, 0i16, 1023i16, 1024i16, 1025i16, 32767i16,
        ];
        const EXPECTED: [i16; 9] = [
            -1024i16, -1024i16, -1024i16, -1023i16, 0i16, 1023i16, 1024i16, 1024i16, 1024i16,
        ];

        pub fn main() -> u8 {
            for i in 0u8..9u8 {
                if stage_common_clamp_spring_d(INPUTS[i]) != EXPECTED[i] {
                    return i +% 1u8;
                }
            }
            0u8
        }
    "#;
    for (label, goal, opts) in [
        ("size", aun_ir::OptGoal::Size, CompileOptions::default()),
        ("speed", aun_ir::OptGoal::Speed, CompileOptions::release()),
    ] {
        let mut prog = aun_front::compile_str(0, src).expect("front #565");
        prog.opt_goal = goal;
        let out = aun_z80::compile_z80_with_options(&prog, &[], opts).expect("z80 #565");
        assert!(
            !out.asm_listing.contains("call __aun_cmp_s16") && out.asm_listing.contains("sbc a, "),
            "issue #565 ({label}): stage_common_clamp_spring_d must not call __aun_cmp_s16:\n{}",
            out.asm_listing
        );
        let mut cpu = Z80::new();
        let mut hal = MockHal::default();
        cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
            .copy_from_slice(&out.resident_bin);
        cpu.call(&mut hal, out.symbols["main"], 0, 100_000);
        assert_eq!(
            cpu.a, 0,
            "issue #565 ({label}) Z80 runtime failed at case {}",
            cpu.a
        );
    }
}

#[test]
fn z80_e2e_issue584_narrow_range_u16_mul_avoids_mul16_helper() {
    let src = r#"
#[inline(never)]
pub fn s5a_lerp_pair(p0: u8, p1: u8, k: u8 in 0..=7) -> u16 {
    let diff: u16 = (if p1 < p0 { p0 -% p1 } else { p1 -% p0 }) as u16;
    return diff *% (k as u16);
}

#[inline(never)]
pub fn mul_4bit(v: u16, k: u8 in 0..=15) -> u16 {
    return v *% (k as u16);
}

#[inline(never)]
pub fn mul_2bit(v: u16, k: u8 in 0..=3) -> u16 {
    return v *% (k as u16);
}

#[inline(never)]
pub fn mul_1bit(v: u16, k: u8 in 0..=1) -> u16 {
    return v *% (k as u16);
}

pub fn main() -> u8 {
    // Exhaustive over k=0..=7 for s5a_lerp_pair (|100 - 37| = 63)
    for k in 0u8..8u8 {
        let mut expected: u16 = 0u16;
        for _ in 0u8..k {
            expected = expected +% 63u16;
        }
        if s5a_lerp_pair(100u8, 37u8, k as! u8 in 0..=7) != expected {
            return 1u8;
        }
        if s5a_lerp_pair(37u8, 100u8, k as! u8 in 0..=7) != expected {
            return 2u8;
        }
    }
    // Exhaustive over k=0..=15 for mul_4bit (v = 1234)
    for k in 0u8..16u8 {
        let mut expected: u16 = 0u16;
        for _ in 0u8..k {
            expected = expected +% 1234u16;
        }
        if mul_4bit(1234u16, k as! u8 in 0..=15) != expected {
            return 3u8;
        }
    }
    // Exhaustive over k=0..=3 for mul_2bit (v = 777)
    for k in 0u8..4u8 {
        let mut expected: u16 = 0u16;
        for _ in 0u8..k {
            expected = expected +% 777u16;
        }
        if mul_2bit(777u16, k as! u8 in 0..=3) != expected {
            return 4u8;
        }
    }
    if mul_1bit(4321u16, 0u8 as! u8 in 0..=1) != 0u16 { return 5u8; }
    if mul_1bit(4321u16, 1u8 as! u8 in 0..=1) != 4321u16 { return 6u8; }
    0u8
}
"#;
    for goal in [aun_ir::OptGoal::Size, aun_ir::OptGoal::Speed] {
        let mut prog = aun_front::compile_str(0, src).expect("front #584");
        prog.opt_goal = goal;
        let cfg = aun_ir::opt::OptConfig::z80();
        aun_ir::opt::optimize_program_with_config(&mut prog, &cfg);
        aun_ir::opt::strip_disabled_asserts(&mut prog, &cfg, |_| false);
        let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
            .expect("z80 #584");
        assert!(
            !out.asm_listing.contains("call __aun_mul16"),
            "issue #584 ({goal:?}): narrow-range u16 multiplies must not call __aun_mul16:\n{}",
            out.asm_listing
        );
        let mut cpu = Z80::new();
        let mut hal = MockHal::default();
        cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
            .copy_from_slice(&out.resident_bin);
        cpu.call(&mut hal, out.symbols["main"], 0, 200_000);
        assert_eq!(
            cpu.a, 0,
            "issue #584 ({goal:?}) Z80 runtime failed at check {}:\n{}",
            cpu.a, out.asm_listing
        );
    }
}

#[test]
fn z80_e2e_issue589_vrp_dead_shift_dce_and_shr4_u8() {
    let src = r#"
#[inline(never)]
pub fn cross_idx12(ang: u8) -> u8 in 0..=11 {
    let a: u16 = ang as u16;
    let k: u8 = ((((a << 1u16) +% a) << 3u16) >> 8u16) as u8;
    (if k >= 12u8 { k -% 12u8 } else { k }) as! u8 in 0..=11
}
#[inline(never)]
pub fn shr4_u8(x: u16) -> u8 {
    (x >> 4u16) as u8
}
pub fn main() -> u8 {
    if cross_idx12(0u8) != 0u8 || cross_idx12(100u8) != 9u8 || cross_idx12(255u8) != 11u8 {
        return 1u8;
    }
    if shr4_u8(0xABCDu16) != 0xBCu8 || shr4_u8(0x0010u16) != 0x01u8 {
        return 2u8;
    }
    0u8
}
"#;
    let mut prog = aun_front::compile_str(0, src).expect("front #589");
    let cfg = aun_ir::opt::OptConfig::z80();
    aun_ir::opt::optimize_program_with_config(&mut prog, &cfg);
    aun_ir::opt::strip_disabled_asserts(&mut prog, &cfg, |_| false);
    let out =
        aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release()).expect("z80 #589");
    let extract = |name: &str| -> String {
        let lbl = format!("{name}:");
        out.asm_listing
            .lines()
            .skip_while(|l| l.trim() != lbl)
            .skip(1)
            .take_while(|l| !l.trim().ends_with(':') || l.trim().starts_with(&format!("{name}_")))
            .collect::<Vec<_>>()
            .join("\n")
    };
    let cross_asm = extract("cross_idx12");
    assert!(
        !cross_asm.contains("ex de, hl"),
        "issue #589: dead (v1 << 3) must be eliminated by DCE:\n{cross_asm}"
    );
    let shr4_asm = extract("shr4_u8");
    assert!(
        !shr4_asm.contains("rla"),
        "issue #589: (x >> 4) as u8 should fuse without rla:\n{shr4_asm}"
    );
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["main"], 0, 100_000);
    assert_eq!(cpu.a, 0, "issue #589 Z80 runtime failed at check {}", cpu.a);
}
