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
    //  - `on_swap` receives both co-resident `LoadOp` entries on a single `goto(Stage3)`.
    let src = r#"
        target pc88_multi : z80 {
            space MainRam : flat @ 0x0100..0x032F;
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
            G_GAME.goto(Stage3 { bonus: 10u8 });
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
            G_APP.goto(Work);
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
    let out = aun_z80::compile_z80_with_external_asms(
        &prog,
        &[ext_asm],
        CompileOptions {
            code_origin: 0x0100,
            ram_base: 0x6000,
            overlay_load_align: 256,
            ..CompileOptions::release()
        },
    )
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
fn z80_e2e_issue132_multi_space_respills_after_resident_growth() {
    // Issue #132: With `overlay_load_align = 256`, if Resident grows slightly between the
    // initial probe (Pass 1) and the final layout (Pass 3), a multi-space state's usable
    // primary window `floor(budget / 256) * 256` can drop by a full 256 B step.
    // The linker must re-run multi-space spilling with the final Resident window whenever
    // secondary spaces still have room, rather than failing with E006.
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

    let build_src = |main_ram_end: u16| -> String {
        format!(
            r#"
        target pc88_respill : z80 {{
            space MainRam : flat @ 0x0100..0x{main_ram_end:04X};
            space SecHigh : flat @ 0xD600..0xDDFF;
            stack MainStack @ 0xBF00..0xBFFF;
            on_swap(ops: &const [LoadOp]) => copy_swap(ops);
        }}

        extern "asm" {{
            fn copy_blob_stub(src: u16 in HL, dst: u16 in DE, len: u16 in BC);
        }}

        fn copy_swap(ops: &const [LoadOp]) {{
            let n: u16 = ops.len();
            let mut i: u16 = 0u16;
            while i < n {{
                let op: LoadOp = ops[i];
                let src: u16 = 0x7000u16 +% ((op.blob_id as u16) << 10u16);
                copy_blob_stub(src, op.dst, op.size);
                i = i +% 1u16;
            }}
        }}

        const LUT_A: [u8; 200] = [1u8; 200];
        const LUT_B: [u8; 200] = [2u8; 200];
        const LUT_C: [u8; 200] = [3u8; 200];
        const LUT_D: [u8; 200] = [4u8; 200];

        #[cold]
        fn work_a(k: u8) -> u8 {{ LUT_A[k as u16] +% LUT_B[k as u16] }}

        #[cold]
        fn work_b(k: u8) -> u8 {{ LUT_C[k as u16] +% LUT_D[k as u16] }}

        #[dispatch(patchable)]
        machine App {{
            initial Boot;
            state Boot;
            #[swap_boundary(MainRam, SecHigh)]
            state S1;
            #[swap_boundary(MainRam, SecHigh)]
            state S2;

            transitions {{
                Boot -> S1;
                Boot -> S2;
                S1 -> S2;
                S2 -> S1;
                S1 -> Boot;
                S2 -> Boot;
            }}

            on Boot {{
                fn step(&mut self, k: u8) -> u8 {{ k }}
                fn aux(&mut self, k: u8) -> u8 {{ k +% 1u8 }}
            }}

            on S1 {{
                fn step(&mut self, k: u8) -> u8 {{ work_a(k) }}
                fn aux(&mut self, k: u8) -> u8 {{ work_a(k +% 1u8) ^ 0x5Au8 }}
            }}

            on S2 {{
                fn step(&mut self, k: u8) -> u8 {{ work_b(k) }}
                fn aux(&mut self, k: u8) -> u8 {{ work_b(k +% 1u8) ^ 0xA5u8 }}
            }}
        }}

        static mut G_APP: App;

        pub fn main(sel: u8) -> u8 {{
            G_APP = App::new();
            if sel == 0u8 {{
                G_APP.goto(S1);
            }} else {{
                G_APP.goto(S2);
            }}
            G_APP.step(4u8) +% G_APP.aux(5u8)
        }}
    "#
        )
    };

    // First measure Resident end with plenty of room, then sweep `MainRam` end right across
    // the 256 B alignment boundary where Resident growth shrinks the primary window by 256 B.
    let probe_src = build_src(0x2FFF);
    let probe_prog = aun_front::compile_str(0, &probe_src).expect("probe compile");
    let probe_out = aun_z80::compile_z80_with_external_asms(
        &probe_prog,
        std::slice::from_ref(&ext_asm),
        CompileOptions {
            code_origin: 0x0100,
            ram_base: 0x6000,
            overlay_load_align: 256,
            ..CompileOptions::release()
        },
    )
    .expect("probe link");
    let res_end = 0x0100u16 + probe_out.resident_bin.len() as u16;
    // Place MainRam end so primary budget is around 512 B (2 * 256 B), straddling the
    // 256 B alignment step across +/- 24 B in 4 B increments.
    let boundary_end = res_end + 511;
    for delta in (-24i32..=24i32).step_by(4) {
        let end_addr = (boundary_end as i32 + delta) as u16;
        let src = build_src(end_addr);
        let prog = aun_front::compile_str(0, &src).expect("issue #132 source should compile");
        let out = aun_z80::compile_z80_with_external_asms(
            &prog,
            std::slice::from_ref(&ext_asm),
            CompileOptions {
                code_origin: 0x0100,
                ram_base: 0x6000,
                overlay_load_align: 256,
                ..CompileOptions::release()
            },
        )
        .unwrap_or_else(|e| {
            panic!("issue #132 failed at MainRam end 0x{end_addr:04X} (delta={delta}):\n{e}")
        });
        for ovl in &out.overlays {
            assert!(
                ovl.origin <= ovl.budget_end
                    && ovl.aligned_size <= (ovl.budget_end - ovl.origin) as usize + 1,
                "overlay {} in {} exceeded budget at MainRam end 0x{end_addr:04X}",
                ovl.state_name,
                ovl.space_name
            );
        }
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
fn z80_e2e_issue76_saturating_ops_clamp_on_every_width() {
    // (aun type, zero literal, bytes, signed, fraction bits)
    const TYPES: &[(&str, &str, usize, bool, u32)] = &[
        ("u8", "0u8", 1, false, 0),
        ("i8", "0i8", 1, true, 0),
        ("u16", "0u16", 2, false, 0),
        ("i16", "0i16", 2, true, 0),
        ("u32", "0u32", 4, false, 0),
        ("i32", "0i32", 4, true, 0),
        ("fixed<u8, 4>", "0.0", 1, false, 4),
        ("fixed<i8, 4>", "0.0", 1, true, 4),
        ("fixed<u16, 8>", "0.0", 2, false, 8),
        ("q8_8", "0.0q8_8", 2, true, 8),
        ("q10_6", "0.0q10_6", 2, true, 6),
        ("fixed<u32, 16>", "0.0", 4, false, 16),
        ("fixed<i32, 16>", "0.0", 4, true, 16),
    ];
    const OPS: &[&str] = &["+|", "-|", "*|"];

    // Constant right-hand sides: (type index, literal, raw value)
    const CONSTS: &[(usize, &str, i64)] = &[
        (0, "1u8", 1),
        (0, "7u8", 7),
        (1, "3i8", 3),
        (1, "-5i8", -5),
        (2, "1u16", 1),
        (2, "1000u16", 1000),
        (3, "3i16", 3),
        (3, "-300i16", -300),
        (4, "300u32", 300),
        (4, "100000u32", 100_000),
        (5, "300i32", 300),
        (5, "-100000i32", -100_000),
        (9, "1.5q8_8", 384),
        (9, "-3.0q8_8", -768),
        (10, "4.0q10_6", 256),
    ];

    let expected = |ti: usize, op: &str, a: i64, b: i64| -> i64 {
        let (_, _, bytes, signed, frac) = TYPES[ti];
        let bits = 8 * bytes as u32;
        let (min, max) = if signed {
            (-(1i128 << (bits - 1)), (1i128 << (bits - 1)) - 1)
        } else {
            (0, (1i128 << bits) - 1)
        };
        let raw = match op {
            "+|" => a as i128 + b as i128,
            "-|" => a as i128 - b as i128,
            _ => (a as i128 * b as i128) >> frac,
        };
        raw.clamp(min, max) as i64
    };

    let mut src = String::new();
    let mut main_body = String::new();
    // (function name, type index, op, constant rhs)
    let mut cases: Vec<(String, usize, &str, Option<i64>)> = Vec::new();
    for (ti, &(ty, zero, ..)) in TYPES.iter().enumerate() {
        for g in ["A", "B", "R", "R2", "RA", "RB"] {
            src.push_str(&format!("static mut {g}{ti}: {ty} = {zero};\n"));
        }
        for (oi, &op) in OPS.iter().enumerate() {
            // Nonzero-fraction fixed32 multiplication is explicitly unsupported on Z80.
            if op == "*|" && TYPES[ti].2 == 4 && TYPES[ti].4 > 0 {
                continue;
            }
            let name = format!("op{ti}_{oi}");
            src.push_str(&format!(
                "pub fn {name}() {{ R{ti} = A{ti} {op} B{ti}; }}\n"
            ));
            main_body.push_str(&format!("{name}();\n"));
            cases.push((name, ti, op, None));

            // Operands stay live across the operation and a surrounding loop counter.
            let name = format!("live{ti}_{oi}");
            src.push_str(&format!(
                "pub fn {name}() {{ let a: {ty} = A{ti}; let b: {ty} = B{ti}; \
                 for _i in 0u8..3u8 {{ R{ti} = a {op} b; R2{ti} = a {op} b; }} \
                 RA{ti} = a; RB{ti} = b; }}\n"
            ));
            main_body.push_str(&format!("{name}();\n"));
            cases.push((name, ti, op, None));
        }
    }
    for (ci, &(ti, lit, raw)) in CONSTS.iter().enumerate() {
        for (oi, &op) in OPS.iter().enumerate() {
            let name = format!("k{ci}_{oi}");
            src.push_str(&format!(
                "pub fn {name}() {{ R{ti} = A{ti} {op} {lit}; }}\n"
            ));
            main_body.push_str(&format!("{name}();\n"));
            cases.push((name, ti, op, Some(raw)));
        }
    }
    src.push_str(&format!("pub fn main() {{\n{main_body}}}\n"));

    let prog = aun_front::compile_str(0, &src).expect("front");
    aun_ir::verify::verify_program(&prog).expect("verify");

    let values = |ti: usize| -> Vec<i64> {
        let (_, _, bytes, signed, _) = TYPES[ti];
        let bits = 8 * bytes as u32;
        let mask = (1u64 << bits) - 1;
        let mut raw: Vec<u64> = vec![
            0,
            1,
            2,
            3,
            15,
            16,
            100,
            127,
            128,
            181,
            182,
            255,
            256,
            300,
            0x7FFF,
            0x8000,
            0xFFFF,
            0x1_0000,
            100_000,
            46_340,
            46_341,
            0x7FFF_FFFF,
            0x8000_0000,
            0x8000_0001,
            0xFFFF_0000,
            0xFFFF_FFFF,
        ];
        raw.extend([1u64, 3, 300, 100_000].map(|v| 0u64.wrapping_sub(v)));
        raw.push(1u64 << (bits - 1));
        raw.push((1u64 << (bits - 1)) - 1);
        let mut out: Vec<i64> = raw
            .into_iter()
            .map(|v| {
                let v = v & mask;
                if signed && (v >> (bits - 1)) != 0 {
                    v as i64 - (1i64 << bits)
                } else {
                    v as i64
                }
            })
            .collect();
        out.sort_unstable();
        out.dedup();
        out
    };

    for (label, opts) in [
        ("debug", CompileOptions::debug()),
        ("release", CompileOptions::release()),
    ] {
        let out = aun_z80::compile_z80_with_options(&prog, &[], opts).expect("compile_z80");
        let addr_of = |name: String| -> u16 {
            out.globals
                .iter()
                .find(|g| g.name == name)
                .unwrap_or_else(|| panic!("missing global {name}"))
                .addr
        };
        let mut cpu = Z80::new();
        let mut hal = MockHal::default();
        cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
            .copy_from_slice(&out.resident_bin);

        let mut failures: Vec<String> = Vec::new();
        for (name, ti, op, konst) in &cases {
            let (ty, _, bytes, signed, _) = TYPES[*ti];
            let entry = *out
                .symbols
                .get(name.as_str())
                .unwrap_or_else(|| panic!("missing {name}"));
            let write = |cpu: &mut Z80, addr: u16, v: i64| {
                for i in 0..bytes {
                    cpu.write8(addr + i as u16, (v >> (8 * i)) as u8);
                }
            };
            let read = |cpu: &Z80, addr: u16| -> i64 {
                let mut v = 0i64;
                for i in 0..bytes {
                    v |= (cpu.ram[addr as usize + i] as i64) << (8 * i);
                }
                if signed && (v >> (8 * bytes - 1)) != 0 {
                    v -= 1i64 << (8 * bytes);
                }
                v
            };
            let rhs_values = konst.map_or_else(|| values(*ti), |k| vec![k]);
            'pairs: for a in values(*ti) {
                for &b in &rhs_values {
                    write(&mut cpu, addr_of(format!("A{ti}")), a);
                    write(&mut cpu, addr_of(format!("B{ti}")), b);
                    cpu.sp = 0xF000;
                    cpu.write8(0xFFFF, 0x76);
                    cpu.push16(0xFFFF);
                    cpu.pc = entry;
                    cpu.halted = false;
                    cpu.steps = 0;
                    while !cpu.halted {
                        assert!(cpu.steps < 100_000, "timeout in {name}");
                        cpu.step(&mut hal);
                    }
                    assert_eq!(cpu.sp, 0xF000, "stack imbalance in {name}");
                    let want = expected(*ti, op, a, b);
                    let mut got = vec![("R", read(&cpu, addr_of(format!("R{ti}"))), want)];
                    if name.starts_with("live") {
                        got.push(("R2", read(&cpu, addr_of(format!("R2{ti}"))), want));
                        got.push(("RA", read(&cpu, addr_of(format!("RA{ti}"))), a));
                        got.push(("RB", read(&cpu, addr_of(format!("RB{ti}"))), b));
                    }
                    if let Some((which, g, w)) = got.into_iter().find(|(_, g, w)| g != w) {
                        failures.push(format!(
                            "{name} [{ty}] {a} {op} {b}: {which} = {g}, want {w}"
                        ));
                        break 'pairs;
                    }
                }
            }
        }
        assert!(
            failures.is_empty(),
            "{label} mismatches:\n{}",
            failures.join("\n")
        );
    }
}

#[test]
fn z80_e2e_bcd_odd_even_arithmetic_and_decimal_shifts() {
    for digits in [1u8, 2, 3, 4, 15, 16] {
        let src = format!(
            r#"
            static mut A:bcd<{digits}>;static mut B:bcd<{digits}>;
            static mut SUM:bcd<{digits}>;static mut DIFF:bcd<{digits}>;
            static mut SAT:bcd<{digits}>;static mut LEFT:bcd<{digits}>;static mut RIGHT:bcd<{digits}>;
            static mut TEXT:[u8;{digits}];
            pub fn main(){{SUM=A+%B;DIFF=A-%B;SAT=A+|B;LEFT=A<<1u8;RIGHT=A>>1u8;A.to_ascii(&mut TEXT);}}
        "#
        );
        let p = aun_front::compile_str(0, &src).unwrap_or_else(|e| panic!("{e:#?}"));
        let out = aun_z80::compile_z80_with_options(&p, &[], CompileOptions::release()).unwrap();
        assert!(out.asm_listing.contains("daa"));
        assert!(out.asm_listing.contains("rld"));
        if digits > 1 {
            assert!(out.asm_listing.contains("rrd"));
        }
        let addr = |name: &str| out.globals.iter().find(|g| g.name == name).unwrap().addr;
        let mut cpu = Z80::new();
        let mut hal = MockHal::default();
        cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
            .copy_from_slice(&out.resident_bin);
        let modulus = aun_ir::bcd::modulus(digits);
        let n = usize::from(digits).div_ceil(2);
        for (a, b) in [
            (0, 1),
            (9, 1),
            (modulus - 1, 1),
            (modulus / 2, modulus / 2),
            (modulus - 1, modulus - 1),
            (modulus / 3, modulus / 7),
        ] {
            for (name, v) in [("A", a), ("B", b)] {
                for (i, byte) in aun_ir::bcd::pack(v as i64, digits).iter().enumerate() {
                    cpu.write8(addr(name) + i as u16, *byte);
                }
            }
            cpu.sp = 0xf000;
            cpu.write8(0xffff, 0x76);
            cpu.push16(0xffff);
            cpu.pc = out.symbols["main"];
            cpu.halted = false;
            let start = cpu.steps;
            let mut min_sp = cpu.sp;
            while !cpu.halted {
                assert!(cpu.steps - start < 200000);
                cpu.step(&mut hal);
                if !cpu.halted {
                    min_sp = min_sp.min(cpu.sp);
                }
            }
            assert_eq!(cpu.sp, 0xf000);
            assert!(
                0xf000 - min_sp
                    <= out
                        .max_stack_bytes
                        .expect("complete final-code stack bound"),
                "digits={digits}: used {}, bound {}",
                0xf000 - min_sp,
                out.max_stack_bytes
                    .expect("complete final-code stack bound")
            );
            for (name, v) in [
                ("SUM", (a + b) % modulus),
                ("DIFF", (a + modulus - b) % modulus),
                ("SAT", (a + b).min(modulus - 1)),
                ("LEFT", a * 10 % modulus),
                ("RIGHT", a / 10),
            ] {
                let got: Vec<_> = (0..n).map(|i| cpu.read8(addr(name) + i as u16)).collect();
                assert_eq!(
                    got,
                    aun_ir::bcd::pack(v as i64, digits),
                    "{name} digits={digits} a={a} b={b}"
                );
            }
            let got: Vec<_> = (0..digits)
                .map(|i| cpu.read8(addr("TEXT") + u16::from(i)))
                .collect();
            assert_eq!(
                got,
                format!("{a:0width$}", width = usize::from(digits)).as_bytes()
            );
        }
    }
}

#[test]
fn z80_e2e_bcd_decimal_byte_carry_and_borrow_exhaustive() {
    let src = "static mut A:u8;static mut B:u8;static mut C:u8;static mut R:u16;pub fn add(){R=__aun_bcd_byte_add(A,B,C);}pub fn sub(){R=__aun_bcd_byte_sub(A,B,C);}";
    let p = aun_front::compile_str(0, src).unwrap();
    let out = aun_z80::compile_z80_with_options(&p, &[], CompileOptions::release()).unwrap();
    let addr = |name: &str| out.globals.iter().find(|g| g.name == name).unwrap().addr;
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    for a in 0..100 {
        for b in 0..100 {
            for c in 0..=1 {
                for subtract in [false, true] {
                    let a = aun_ir::bcd::pack(a, 2)[0];
                    let b = aun_ir::bcd::pack(b, 2)[0];
                    cpu.write8(addr("A"), a);
                    cpu.write8(addr("B"), b);
                    cpu.write8(addr("C"), c);
                    cpu.call(
                        &mut hal,
                        out.symbols[if subtract { "sub" } else { "add" }],
                        0,
                        2000,
                    );
                    let got = u16::from_le_bytes([cpu.read8(addr("R")), cpu.read8(addr("R") + 1)]);
                    assert_eq!(
                        got,
                        aun_ir::bcd::byte_arithmetic(a, b, c, subtract).unwrap(),
                        "{a:02x} {b:02x} {c} subtract={subtract}"
                    );
                }
            }
        }
    }
}

#[test]
fn z80_e2e_bcd_runtime_integer_conversion_and_checks() {
    let source = r#"
        static mut INPUT:u32;static mut SIGNED:i16;static mut VALUE:bcd<16>;static mut NEG:bcd<5>;
        static mut RESULT:u32;static mut SHIFT:u8;static mut PACKED:[u8;8] @ 0x9400;
        pub fn convert(){VALUE=INPUT as bcd<16>;RESULT=VALUE as u32;NEG=SIGNED as bcd<5>;}
        pub fn checked(){let a:bcd<3>=999;let b:bcd<3>=1;let c:bcd<3>=a+b;RESULT=c as u32;}
        pub fn invalid(){let value:bcd<16>=bcd<16>::from(&PACKED);RESULT=value as u32;}
        pub fn shift(){VALUE=VALUE>>SHIFT;RESULT=VALUE as u32;}
    "#;
    let p = aun_front::compile_str(0, source).unwrap();
    for opts in [CompileOptions::debug(), CompileOptions::release()] {
        let release = opts.release;
        let out = aun_z80::compile_z80_with_options(&p, &[], opts).unwrap();
        let addr = |name: &str| out.globals.iter().find(|g| g.name == name).unwrap().addr;
        let mut cpu = Z80::new();
        let mut hal = MockHal::default();
        cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
            .copy_from_slice(&out.resident_bin);
        for value in [0u32, 1, 255, 65535, 123456789, u32::MAX] {
            for (i, byte) in value.to_le_bytes().iter().enumerate() {
                cpu.write8(addr("INPUT") + i as u16, *byte);
            }
            cpu.write8(addr("SIGNED"), 0);
            cpu.write8(addr("SIGNED") + 1, 0x80);
            cpu.call(&mut hal, out.symbols["convert"], 0, 500000);
            let got: u32 = u32::from_le_bytes(std::array::from_fn(|i| {
                cpu.read8(addr("RESULT") + i as u16)
            }));
            assert_eq!(got, value, "release={release}");
            let neg: Vec<_> = (0..3).map(|i| cpu.read8(addr("NEG") + i)).collect();
            assert_eq!(neg, aun_ir::bcd::pack(-32768, 5));
        }
        for count in [0u8, 1, 2, 15, 16, 255] {
            let value = 9_876_543_210_123_456u64;
            for (i, byte) in aun_ir::bcd::pack(value as i64, 16).iter().enumerate() {
                cpu.write8(addr("VALUE") + i as u16, *byte);
            }
            cpu.write8(addr("SHIFT"), count);
            cpu.call(&mut hal, out.symbols["shift"], 0, 500000);
            let got = u32::from_le_bytes(std::array::from_fn(|i| {
                cpu.read8(addr("RESULT") + i as u16)
            }));
            let want = if count >= 16 {
                0
            } else {
                value / 10u64.pow(u32::from(count))
            };
            assert_eq!(got, want as u32, "dynamic count={count} release={release}");
        }
        for (entry, expected) in [
            (
                "checked",
                if release {
                    None
                } else {
                    Some(aun_ir::PanicCode::Overflow)
                },
            ),
            ("invalid", Some(aun_ir::PanicCode::InvalidBcd)),
        ] {
            cpu.write8(addr("PACKED"), 0xfa);
            cpu.sp = 0xf000;
            cpu.push16(0xffff);
            cpu.pc = out.symbols[entry];
            cpu.halted = false;
            let start = cpu.steps;
            while !cpu.halted && cpu.pc != out.symbols["__aun_panic"] {
                assert!(cpu.steps - start < 100000);
                cpu.step(&mut hal);
            }
            if let Some(code) = expected {
                assert_eq!(cpu.pc, out.symbols["__aun_panic"]);
                assert_eq!(cpu.a, code as u8);
                let site = p.sites[usize::from(cpu.hl())];
                assert_eq!(site.file_id, 0, "trap must report the caller source");
            } else {
                assert!(cpu.halted);
                assert_eq!(cpu.read8(addr("RESULT")), 0);
            }
        }
    }
}

#[test]
fn z80_e2e_bcd_digit_traversal_cost_and_directions() {
    for n in [3u8, 8] {
        let source = format!(
            r#"
            static mut VALUE:bcd<{n}>;static mut OUT:[u8;{n}] @ 0x9000;static mut COUNT:u8 @ 0x9100;
            pub fn sig_lsd(){{let mut i:u8=0u8;for d in VALUE.digits_lsd(){{OUT[i]=d;i=i+%1u8;}}COUNT=i;}}
            pub fn sig_msd(){{let mut i:u8=0u8;for d in VALUE.digits_msd(){{OUT[i]=d;i=i+%1u8;}}COUNT=i;}}
            pub fn baseline(){{let mut i:u8=0u8;while i<{n}u8{{OUT[i]=VALUE.digit(i);i=i+%1u8;}}}}
            pub fn lsd(){{let mut i:u8=0u8;for d in VALUE.digits_lsd_padded(){{OUT[i]=d;i=i+%1u8;}}}}
            pub fn msd(){{let mut i:u8=0u8;for d in VALUE.digits_msd_padded(){{OUT[i]=d;i=i+%1u8;}}}}
        "#
        );
        let p = aun_front::compile_str(0, &source).unwrap();
        for opts in [CompileOptions::debug(), CompileOptions::release()] {
            let release = opts.release;
            let out = aun_z80::compile_z80_with_options(&p, &[], opts).unwrap();
            let addr = out.globals.iter().find(|g| g.name == "VALUE").unwrap().addr;
            let mut cpu = Z80::new();
            let mut hal = MockHal::default();
            cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
                .copy_from_slice(&out.resident_bin);
            let value = 12345678u64 % aun_ir::bcd::modulus(n);
            for (i, byte) in aun_ir::bcd::pack(value as i64, n).iter().enumerate() {
                cpu.write8(addr + i as u16, *byte);
            }
            let baseline = cpu.call(&mut hal, out.symbols["baseline"], 0, 200000);
            let expected: Vec<_> = (0..n).map(|i| cpu.read8(0x9000 + u16::from(i))).collect();
            let lsd = cpu.call(&mut hal, out.symbols["lsd"], 0, 200000);
            assert_eq!(
                (0..n)
                    .map(|i| cpu.read8(0x9000 + u16::from(i)))
                    .collect::<Vec<_>>(),
                expected
            );
            let msd = cpu.call(&mut hal, out.symbols["msd"], 0, 200000);
            assert_eq!(
                (0..n)
                    .rev()
                    .map(|i| cpu.read8(0x9000 + u16::from(i)))
                    .collect::<Vec<_>>(),
                expected
            );
            eprintln!(
                "digits={n}: baseline={baseline}, lsd={lsd}, msd={msd}, bytes={}",
                out.resident_bin.len()
            );
            // Both paths improved when implicit validity checks were removed.
            // Keep absolute ceilings as well as requiring a win over current digit().
            assert!(lsd <= baseline && msd <= baseline);
            let budget = match (n, release) {
                (3, false) => 1100,
                (3, true) => 800,
                (8, false) => 2800,
                _ => 1900,
            };
            assert!(lsd <= budget, "LSD {lsd} exceeds {budget}");
            assert!(msd <= budget, "MSD {msd} exceeds {budget}");
            assert!(out.resident_bin.len() <= 900);
            assert!(
                out.max_stack_bytes
                    .expect("complete final-code stack bound")
                    <= 32
            );
            for value in [0u64, 12, 123] {
                for (i, byte) in aun_ir::bcd::pack(value as i64, n).iter().enumerate() {
                    cpu.write8(addr + i as u16, *byte);
                }
                for (entry, reverse) in [("sig_msd", false), ("sig_lsd", true)] {
                    cpu.call(&mut hal, out.symbols[entry], 0, 200000);
                    let mut expected: Vec<_> =
                        value.to_string().bytes().map(|b| b - b'0').collect();
                    if reverse {
                        expected.reverse();
                    }
                    assert_eq!(cpu.read8(0x9100) as usize, expected.len());
                    assert_eq!(
                        (0..expected.len())
                            .map(|i| cpu.read8(0x9000 + i as u16))
                            .collect::<Vec<_>>(),
                        expected
                    );
                }
            }
        }
    }
}

#[test]
fn z80_e2e_bcd_add_chain_costs() {
    for n in [3u8, 8, 16] {
        for op in ["+%", "-%", "+|", "-|"] {
            let source = format!(
                "static mut A:bcd<{n}>;static mut B:bcd<{n}>;static mut R:bcd<{n}>;pub fn main(){{R=A{op}B;}}"
            );
            let p = aun_front::compile_str(0, &source).unwrap();
            let out =
                aun_z80::compile_z80_with_options(&p, &[], CompileOptions::release()).unwrap();
            let addr = |name: &str| out.globals.iter().find(|g| g.name == name).unwrap().addr;
            let modulus = aun_ir::bcd::modulus(n);
            let mut cpu = Z80::new();
            let mut hal = MockHal::default();
            cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
                .copy_from_slice(&out.resident_bin);
            let mut pairs = vec![
                (12, 3),
                (modulus - 1, 1),
                (0, 1),
                (modulus - 1, modulus - 1),
            ];
            let mut seed = 0x13ab_1247_90ff_0021u64;
            for _ in 0..32 {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                let a = seed % modulus;
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                pairs.push((a, seed % modulus));
            }
            for (case, (a, b)) in pairs.into_iter().enumerate() {
                for (name, value) in [("A", a), ("B", b)] {
                    for (i, byte) in aun_ir::bcd::pack(value as i64, n).iter().enumerate() {
                        cpu.write8(addr(name) + i as u16, *byte);
                    }
                }
                cpu.sp = 0xf000;
                cpu.write8(0xffff, 0x76);
                cpu.push16(0xffff);
                cpu.set_hl(0);
                cpu.pc = out.symbols["main"];
                cpu.halted = false;
                let start = cpu.tstates;
                let start_steps = cpu.steps;
                let mut min_sp = cpu.sp;
                while !cpu.halted {
                    assert!(cpu.steps - start_steps < 100000);
                    cpu.step(&mut hal);
                    if !cpu.halted {
                        min_sp = min_sp.min(cpu.sp);
                    }
                    if n % 2 == 1 {
                        assert!(
                            cpu.read8(addr("R") + u16::from(n / 2)) <= 9,
                            "odd padding must remain canonical at every visible store"
                        );
                    }
                }
                assert_eq!(cpu.sp, 0xf000);
                assert!(
                    0xf000 - min_sp
                        <= out
                            .max_stack_bytes
                            .expect("complete final-code stack bound")
                );
                let cycles = cpu.tstates - start;
                let budget = match (n, op.contains('|')) {
                    (3, false) => 1150,
                    (3, true) => 1300,
                    (8, false) => 2900,
                    (8, true) => 3000,
                    (_, false) => 5800,
                    _ => 6000,
                };
                assert!(
                    cycles <= budget,
                    "n={n} op={op} cycles={cycles}, budget={budget}"
                );
                assert!(
                    out.resident_bin.len()
                        <= match n {
                            3 => 330,
                            8 => 500,
                            _ => 920,
                        }
                );
                assert!(
                    out.max_stack_bytes
                        .expect("complete final-code stack bound")
                        <= 12
                );
                let expected = match op {
                    "+%" => (a + b) % modulus,
                    "-%" => (a + modulus - b) % modulus,
                    "+|" => (a + b).min(modulus - 1),
                    _ => (a as i64 - b as i64).max(0) as u64,
                };
                let actual: Vec<_> = (0..n.div_ceil(2))
                    .map(|i| cpu.read8(addr("R") + u16::from(i)))
                    .collect();
                assert_eq!(actual, aun_ir::bcd::pack(expected as i64, n));
                if case < 4 {
                    eprintln!(
                        "BCD n={n} op={op} a={a} b={b}: cycles={cycles} bytes={} stack={}",
                        out.resident_bin.len(),
                        out.max_stack_bytes
                            .expect("complete final-code stack bound")
                    );
                }
            }
        }
    }
}

#[test]
fn z80_e2e_bcd_chain_preserves_checked_failures_and_aliases() {
    for n in [3u8, 8] {
        let src = format!(
            r#"
            static mut A:bcd<{n}>;static mut B:bcd<{n}>;static mut R:bcd<{n}>;static mut RAW:[u8;{bytes}] @ 0x9400;
            pub fn checked(){{R=A+B;}}
            pub fn sat(){{let a:bcd<{n}>=bcd<{n}>::from(&RAW);R=a+|B;}}
            fn mutate()->bcd<{n}>{{R=2;3 as bcd<{n}>}}
            pub fn alias(){{R=R+%mutate();}}
        "#,
            bytes = n.div_ceil(2)
        );
        let p = aun_front::compile_str(0, &src).unwrap();
        for opts in [CompileOptions::debug(), CompileOptions::release()] {
            let release = opts.release;
            let out = aun_z80::compile_z80_with_options(&p, &[], opts).unwrap();
            let addr = |name: &str| out.globals.iter().find(|g| g.name == name).unwrap().addr;
            let mut cpu = Z80::new();
            let mut hal = MockHal::default();
            cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
                .copy_from_slice(&out.resident_bin);
            let write = |cpu: &mut Z80, name: &str, value: u64| {
                for (i, b) in aun_ir::bcd::pack(value as i64, n).iter().enumerate() {
                    cpu.write8(addr(name) + i as u16, *b);
                }
            };
            write(&mut cpu, "R", 1);
            cpu.call(&mut hal, out.symbols["alias"], 0, 100000);
            assert_eq!(cpu.read8(addr("R")), 4);
            for (entry, bad) in [("checked", false), ("sat", true)] {
                write(&mut cpu, "A", aun_ir::bcd::modulus(n) - 1);
                write(&mut cpu, "B", 1);
                write(&mut cpu, "R", 42);
                if bad {
                    cpu.write8(addr("RAW"), 0xfa);
                }
                cpu.sp = 0xf000;
                cpu.write8(0xffff, 0x76);
                cpu.push16(0xffff);
                cpu.pc = out.symbols[entry];
                cpu.halted = false;
                let start = cpu.steps;
                while !cpu.halted && cpu.pc != out.symbols["__aun_panic"] {
                    assert!(cpu.steps - start < 100000);
                    cpu.step(&mut hal);
                }
                if bad || !release {
                    assert_eq!(cpu.pc, out.symbols["__aun_panic"]);
                    assert_eq!(
                        cpu.a,
                        if bad {
                            aun_ir::PanicCode::InvalidBcd
                        } else {
                            aun_ir::PanicCode::Overflow
                        } as u8
                    );
                    let got: Vec<_> = (0..n.div_ceil(2))
                        .map(|i| cpu.read8(addr("R") + u16::from(i)))
                        .collect();
                    assert_eq!(
                        got,
                        aun_ir::bcd::pack(42, n),
                        "destination changed before a failed check"
                    );
                } else {
                    assert!(cpu.halted);
                    assert_eq!(cpu.read8(addr("R")), 0);
                }
            }
        }
    }
}

#[test]
fn z80_e2e_bcd_fast_integer_conversion_all_widths() {
    for n in [1u8, 2, 3, 4, 5, 8, 9, 10, 15, 16] {
        let mut src = format!("static mut R:bcd<{n}>;");
        for ty in ["i8", "u8", "i16", "u16", "i32", "u32"] {
            src.push_str(&format!(
                "static mut V{ty}:{ty};pub fn cv{ty}(){{R=V{ty} as bcd<{n}>;}}"
            ));
        }
        let p = aun_front::compile_str(0, &src).unwrap();
        let out = aun_z80::compile_z80_with_options(&p, &[], CompileOptions::release()).unwrap();
        let addr = |name: &str| out.globals.iter().find(|g| g.name == name).unwrap().addr;
        let mut cpu = Z80::new();
        let mut hal = MockHal::default();
        cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
            .copy_from_slice(&out.resident_bin);
        for ty in ["i8", "u8", "i16", "u16", "i32", "u32"] {
            let len = if ty.ends_with('8') {
                1
            } else if ty.ends_with("16") {
                2
            } else {
                4
            };
            let mut values = vec![
                0u32,
                1,
                9,
                10,
                99,
                100,
                255,
                256,
                32767,
                32768,
                65535,
                65536,
                0x7fff_ffff,
                0x8000_0000,
                u32::MAX,
            ];
            if len == 1 {
                values = (0..=255).collect();
            } else {
                let mut seed = 0x9876ab12u32;
                for _ in 0..32 {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    values.push(seed);
                }
            }
            for bits in values {
                for (i, b) in bits.to_le_bytes().iter().take(len).enumerate() {
                    cpu.write8(addr(&format!("V{ty}")) + i as u16, *b);
                }
                cpu.sp = 0xf000;
                cpu.write8(0xffff, 0x76);
                cpu.push16(0xffff);
                cpu.pc = out.symbols[&format!("cv{ty}")];
                cpu.halted = false;
                let start = cpu.steps;
                let mut min = cpu.sp;
                while !cpu.halted {
                    assert!(cpu.steps - start < 100000);
                    cpu.step(&mut hal);
                    if !cpu.halted {
                        min = min.min(cpu.sp);
                    }
                }
                assert_eq!(cpu.sp, 0xf000);
                assert!(
                    0xf000 - min
                        <= out
                            .max_stack_bytes
                            .expect("complete final-code stack bound"),
                    "{ty} n={n}: used {}, bound {}",
                    0xf000 - min,
                    out.max_stack_bytes
                        .expect("complete final-code stack bound")
                );
                let value = match ty {
                    "i8" => bits as i8 as i64,
                    "u8" => bits as u8 as i64,
                    "i16" => bits as i16 as i64,
                    "u16" => bits as u16 as i64,
                    "i32" => bits as i32 as i64,
                    _ => i64::from(bits),
                };
                let got: Vec<_> = (0..n.div_ceil(2))
                    .map(|i| cpu.read8(addr("R") + u16::from(i)))
                    .collect();
                assert_eq!(got, aun_ir::bcd::pack(value, n), "{ty} n={n} bits={bits:x}");
            }
        }
    }
}

#[test]
fn z80_e2e_bcd_issue121_whole_score_path() {
    let source = r#"
        static mut BASE:u16;static mut MULT:u16;static mut BUFF:u16;static mut LIL:u8;
        static mut SCORE:u32;static mut PEAK:u32;static mut BSCORE:bcd<10>;static mut BPEAK:bcd<10>;
        static mut LINE:[u8;9] @ 0x9000;
        const POW:[u32;9]=[100000000u32,10000000u32,1000000u32,100000u32,10000u32,1000u32,100u32,10u32,1u32];
        fn pts_u32()->u32{
            let mut pts:u32=((BASE as u32)*(MULT as u32)+5u32)/10u32;
            if BUFF>10u16{pts=(pts*(BUFF as u32)+5u32)/10u32;}
            if LIL>0u8{pts=(pts*7u32)/10u32;}pts
        }
        pub fn cur_add(){SCORE=SCORE+pts_u32();if SCORE>PEAK{PEAK=SCORE;}}
        pub fn bcd_add(){let pts:u32=pts_u32();BSCORE=BSCORE+|(pts as bcd<10>);if BSCORE>BPEAK{BPEAK=BSCORE;}}
        pub fn cur_hud(){
            let mut value:u32=SCORE;let mut seen:bool=false;
            for i in 0u8..9u8{
                let pow:u32=POW[i];let mut digit:u8=0u8;
                #[max_iters(9)] while value>=pow{value=value-%pow;digit=digit+%1u8;}
                if digit!=0u8||seen||i==8u8{LINE[i]=b'0'+%digit;seen=true;}else{LINE[i]=b' ';}
            }
        }
        pub fn bcd_hud(){let mut k:u8=8u8;for digit in BSCORE.digits_lsd(){LINE[k]=b'0'+%digit;k=k-%1u8;}while k!=255u8{LINE[k]=b' ';k=k-%1u8;}}
    "#;
    let p = aun_front::compile_str(0, source).unwrap();
    let out = aun_z80::compile_z80_with_options(&p, &[], CompileOptions::release()).unwrap();
    let addr = |name: &str| out.globals.iter().find(|g| g.name == name).unwrap().addr;
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    let mut total_old = 0;
    let mut total_bcd = 0;
    for (base, mult, buff, lil) in [
        (1200u16, 10u16, 10u16, 0u8),
        (1200, 10, 25, 0),
        (1200, 25, 35, 1),
        (0, 10, 10, 0),
        (65535, 65535, 10, 0),
    ] {
        for score in [123456u32, 98765432] {
            for (name, v, len) in [
                ("BASE", u32::from(base), 2),
                ("MULT", u32::from(mult), 2),
                ("BUFF", u32::from(buff), 2),
                ("LIL", u32::from(lil), 1),
                ("SCORE", score, 4),
                ("PEAK", score + 500, 4),
            ] {
                for (i, b) in v.to_le_bytes().iter().take(len).enumerate() {
                    cpu.write8(addr(name) + i as u16, *b);
                }
            }
            for (name, v) in [("BSCORE", score), ("BPEAK", score + 500)] {
                for (i, b) in aun_ir::bcd::pack(i64::from(v), 10).iter().enumerate() {
                    cpu.write8(addr(name) + i as u16, *b);
                }
            }
            let add_old = cpu.call(&mut hal, out.symbols["cur_add"], 0, 1_000_000);
            let hud_old = cpu.call(&mut hal, out.symbols["cur_hud"], 0, 1_000_000);
            let old_line: Vec<_> = (0..9).map(|i| cpu.read8(0x9000 + i)).collect();
            let add_bcd = cpu.call(&mut hal, out.symbols["bcd_add"], 0, 1_000_000);
            let hud_bcd = cpu.call(&mut hal, out.symbols["bcd_hud"], 0, 1_000_000);
            let bcd_line: Vec<_> = (0..9).map(|i| cpu.read8(0x9000 + i)).collect();
            assert_eq!(bcd_line, old_line);
            for (binary, decimal) in [("SCORE", "BSCORE"), ("PEAK", "BPEAK")] {
                let value =
                    u32::from_le_bytes(std::array::from_fn(|i| cpu.read8(addr(binary) + i as u16)));
                let packed: Vec<_> = (0..5).map(|i| cpu.read8(addr(decimal) + i)).collect();
                assert_eq!(aun_ir::bcd::unpack(&packed, 10), Some(u64::from(value)));
                if binary == "SCORE" {
                    assert_eq!(old_line, format!("{value:>9}").as_bytes());
                }
            }
            let old = add_old + hud_old;
            let new = add_bcd + hud_bcd;
            total_old += old;
            total_bcd += new;
            eprintln!(
                "SCOREPATH base={base} mult={mult} buff={buff} lil={lil} score={score}: u32={add_old}+{hud_old}={old}, bcd={add_bcd}+{hud_bcd}={new}"
            );
            assert!(new < old, "whole path regressed: {new} >= {old}");
        }
    }
    eprintln!(
        "SCOREPATH total: u32={total_old} bcd={total_bcd}, code={} stack={}",
        out.resident_bin.len(),
        out.max_stack_bytes
            .expect("complete final-code stack bound")
    );
}

#[test]
fn z80_e2e_bcd_fast_comparison_all_relations() {
    for n in [1u8, 2, 3, 8, 16] {
        let src = format!(
            r#"static mut A:bcd<{n}>;static mut B:bcd<{n}>;static mut R:u8;
        pub fn main(){{let mut r:u8=0u8;if A==B{{r=r|1u8;}}if A!=B{{r=r|2u8;}}if A<B{{r=r|4u8;}}if A<=B{{r=r|8u8;}}if A>B{{r=r|16u8;}}if A>=B{{r=r|32u8;}}R=r;}}"#
        );
        let p = aun_front::compile_str(0, &src).unwrap();
        let out = aun_z80::compile_z80_with_options(&p, &[], CompileOptions::release()).unwrap();
        let addr = |name: &str| out.globals.iter().find(|g| g.name == name).unwrap().addr;
        let mut cpu = Z80::new();
        let mut hal = MockHal::default();
        cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
            .copy_from_slice(&out.resident_bin);
        let modulus = aun_ir::bcd::modulus(n);
        let mut values = vec![0, 1, modulus - 1, modulus / 2];
        for x in [9, 10, 99, 100, 999, 1000] {
            if x < modulus {
                values.push(x);
            }
        }
        for &a in &values {
            for &b in &values {
                for (name, value) in [("A", a), ("B", b)] {
                    for (i, byte) in aun_ir::bcd::pack(value as i64, n).iter().enumerate() {
                        cpu.write8(addr(name) + i as u16, *byte);
                    }
                }
                cpu.call(&mut hal, out.symbols["main"], 0, 100000);
                let expected = if a == b {
                    1 | 8 | 32
                } else if a < b {
                    2 | 4 | 8
                } else {
                    2 | 16 | 32
                };
                assert_eq!(cpu.read8(addr("R")), expected, "n={n}: {a} vs {b}");
            }
        }
    }
}

#[test]
fn z80_e2e_bcd_issue139_to_ascii_and_digits_lsd() {
    let src = r#"
        static mut BSCORE10: bcd<10> = 0;
        static mut DIG: [u8; 10] = [0u8; 10];
        static mut LINE: [u8; 16] @ 0x9000;
        pub fn d10_native_lsd() {
            let mut k: u8 = 9u8;
            for d in BSCORE10.digits_lsd() {
                LINE[k as u16] = b'0' +% d;
                k = k -% 1u8;
            }
            while k != 0xFFu8 {
                LINE[k as u16] = b' ';
                k = k -% 1u8;
            }
        }
        pub fn d10_to_ascii() {
            BSCORE10.to_ascii(&mut DIG);
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front compile");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("z80 release compile");
    assert!(
        !out.asm_listing.contains("ldir"),
        "neither d10_to_ascii nor d10_native_lsd should emit ldir operand snapshots:\n{}",
        out.asm_listing
    );
    let addr = |name: &str| out.globals.iter().find(|g| g.name == name).unwrap().addr;
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    for &val in &[0u64, 123456, 98765432, 9_999_999_999] {
        for (i, b) in aun_ir::bcd::pack(val as i64, 10).iter().enumerate() {
            cpu.write8(addr("BSCORE10") + i as u16, *b);
        }
        let t_ascii = cpu.call(&mut hal, out.symbols["d10_to_ascii"], 0, 100_000);
        let got_ascii: Vec<u8> = (0..10).map(|i| cpu.read8(addr("DIG") + i)).collect();
        assert_eq!(got_ascii, format!("{val:010}").as_bytes());
        assert!(
            t_ascii <= 620,
            "bcd<10> to_ascii should be ~570 T (was 1,137 T), got {t_ascii} T"
        );

        let t_lsd = cpu.call(&mut hal, out.symbols["d10_native_lsd"], 0, 100_000);
        let got_line: Vec<u8> = (0..10).map(|i| cpu.read8(0x9000 + i)).collect();
        assert_eq!(got_line, format!("{val:>10}").as_bytes());
        eprintln!("issue139 val={val}: to_ascii={t_ascii} T, digits_lsd={t_lsd} T");
    }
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
        out.resident_bin.len() <= 145,
        "expected compact size <= 145 B, got {} B:\n{}",
        out.resident_bin.len(),
        out.asm_listing
    );
}

#[test]
fn z80_e2e_issue160_saturating_clamp_single_branch_and_both_bounds() {
    let as_sat_src = r#"
        static mut S_LEN: u8 = 0u8;
        pub fn clamp_u8() -> u8 {
            let n: u8 = S_LEN as| u8 in 0..=8;
            n
        }
        pub fn clamp_i16(x: i16) -> i16 {
            x as| i16 in -100..=100
        }
    "#;
    let manual_if_src = r#"
        static mut S_LEN: u8 = 0u8;
        pub fn clamp_u8() -> u8 {
            let n: u8 = if S_LEN < 8u8 { S_LEN } else { 8u8 };
            n
        }
        pub fn clamp_i16(x: i16) -> i16 {
            if x < -100i16 { -100i16 } else if x > 100i16 { 100i16 } else { x }
        }
    "#;
    let mut p_sat = aun_front::compile_str(0, as_sat_src).expect("front sat");
    p_sat.opt_goal = aun_ir::OptGoal::Size;
    let out_sat =
        aun_z80::compile_z80_with_options(&p_sat, &[], CompileOptions::release()).expect("z80 sat");

    let mut p_if = aun_front::compile_str(0, manual_if_src).expect("front if");
    p_if.opt_goal = aun_ir::OptGoal::Size;
    let out_if =
        aun_z80::compile_z80_with_options(&p_if, &[], CompileOptions::release()).expect("z80 if");

    assert!(
        out_sat.resident_bin.len() <= out_if.resident_bin.len(),
        "as| clamp ({} B) should be <= manual if clamp ({} B)\n--- as| ---\n{}\n--- if ---\n{}",
        out_sat.resident_bin.len(),
        out_if.resident_bin.len(),
        out_sat.asm_listing,
        out_if.asm_listing
    );

    // Execute boundary inputs on Z80 emulator to verify exact semantics.
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram
        [out_sat.code_origin as usize..out_sat.code_origin as usize + out_sat.resident_bin.len()]
        .copy_from_slice(&out_sat.resident_bin);
    let len_addr = out_sat.symbols["S_LEN"] as usize;
    let fn_u8 = out_sat.symbols["clamp_u8"];
    let fn_i16 = out_sat.symbols["clamp_i16"];

    for (inp, exp) in [(0u8, 0u8), (5, 5), (8, 8), (9, 8), (255, 8)] {
        cpu.ram[len_addr] = inp;
        cpu.call(&mut hal, fn_u8, 0, 10_000);
        assert_eq!(cpu.a, exp, "clamp_u8({inp})");
    }
    for (inp, exp) in [
        (-500i16, -100i16),
        (-100, -100),
        (0, 0),
        (100, 100),
        (500, 100),
    ] {
        cpu.call(&mut hal, fn_i16, inp as u16, 10_000);
        assert_eq!(cpu.hl() as i16, exp, "clamp_i16({inp})");
    }
}

#[test]
fn z80_e2e_issue138_disjoint_if_else_bools_not_bitpacked_and_keep_u8_in_reg() {
    let src = r#"
        struct Capsule {
            active: u8,
            cat: u8,
            sub_id: u8,
        }
        static mut CAPS: [Capsule; 4];
        static mut HAND_ID: [u8; 4] = [0xFFu8; 4];
        static mut HAND_TIER: [u8; 4] = [0u8; 4];
        static mut SCORE: u16 = 0u16;
        static mut LOG: u8 = 0u8;

        #[inline(never)]
        fn fx_a(x: u8) { LOG = LOG +% x; }
        #[inline(never)]
        fn fx_b(x: u8) { LOG = LOG ^ x; }

        #[inline(never)]
        pub fn collect_capsule(slot: u8) {
            let cat: u8 = CAPS[slot as u16].cat;
            let sub_id: u8 = CAPS[slot as u16].sub_id;
            CAPS[slot as u16].active = 0u8;
            fx_a(1u8);
            fx_b(2u8);
            if cat == 0u8 {
                let mut applied: bool = false;
                if sub_id == 1u8 {
                    SCORE = SCORE +% 10u16;
                    applied = true;
                } else if sub_id == 2u8 {
                    SCORE = SCORE +% 20u16;
                    applied = true;
                }
                if !applied {
                    SCORE = SCORE +% 50u16;
                }
            } else {
                let mut done: bool = false;
                for k in 0u8..4u8 {
                    let ki: u16 = k as u16;
                    if HAND_ID[ki] == sub_id && HAND_TIER[ki] < 3u8 {
                        HAND_TIER[ki] = HAND_TIER[ki] +% 1u8;
                        done = true;
                        break;
                    }
                }
                if !done {
                    for k in 0u8..4u8 {
                        let ki: u16 = k as u16;
                        if HAND_ID[ki] == 0xFFu8 {
                            HAND_ID[ki] = sub_id;
                            HAND_TIER[ki] = 1u8;
                            done = true;
                            break;
                        }
                    }
                }
            }
        }

        pub fn main() -> u16 {
            CAPS[0] = Capsule { active: 1u8, cat: 0u8, sub_id: 2u8 };
            CAPS[1] = Capsule { active: 1u8, cat: 1u8, sub_id: 7u8 };
            CAPS[2] = Capsule { active: 1u8, cat: 1u8, sub_id: 7u8 };
            collect_capsule(0u8);
            collect_capsule(1u8);
            collect_capsule(2u8);
            // SCORE = 20, HAND_ID[0] = 7, HAND_TIER[0] = 2 -> 20 + 7 + 2 = 29 (0x001D)
            SCORE +% (HAND_ID[0] as u16) +% (HAND_TIER[0] as u16)
        }
    "#;
    let mut prog = aun_front::compile_str(0, src).expect("front");
    aun_ir::opt::optimize_program(&mut prog);
    let cc = prog
        .functions
        .iter()
        .find(|f| f.name == "collect_capsule")
        .unwrap();
    assert!(
        !cc.locals
            .iter()
            .any(|l| l.name.starts_with("__aun_bool_pack_")),
        "disjoint `applied` and `done` bools in `collect_capsule` must not be bit-packed"
    );

    let prog2 = aun_front::compile_str(0, src).expect("front");
    let out = aun_z80::compile_z80_with_options(
        &prog2,
        &[],
        CompileOptions {
            code_origin: 0x0100,
            ram_base: 0x9000,
            ..CompileOptions::release()
        },
    )
    .expect("z80");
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
            "Z80 timeout on #138:\n{}",
            out.asm_listing
        );
        cpu.step(&mut hal);
    }
    assert_eq!(
        cpu.hl(),
        0x001D,
        "Z80 mismatch on #138:\n{}",
        out.asm_listing
    );
}

#[test]
fn z80_e2e_issue120_bcd_small_const_updates_and_checked_direct_dest() {
    // 1. Small constant updates: in-place (+% 1, -% 1, += 1) and out-of-place (R = A +% 1)
    //    across odd (3) and even (8) digit widths.
    for n in [3u8, 8u8] {
        let modulus = aun_ir::bcd::modulus(n);
        let src = format!(
            r#"
            static mut A: bcd<{n}>;
            static mut R: bcd<{n}>;
            pub fn inc_in_place() {{ A = A +% 1; }}
            pub fn dec_in_place() {{ A = A -% 1; }}
            pub fn inc_out_of_place() {{ R = A +% 1; }}
            pub fn checked_add_assign_1() {{ A += 1; }}
            pub fn main() {{ inc_in_place(); }}
            "#
        );
        let prog = aun_front::compile_str(0, &src).expect("front");
        let out =
            aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release()).expect("z80");
        assert!(
            !out.asm_listing.contains("__aun_bcd_add_"),
            "n={n} small const updates should lower to BcdChainConst without calling helper:\n{}",
            out.asm_listing
        );
        assert!(
            !out.asm_listing.contains("ldir"),
            "n={n} release `A += 1` must eliminate staging MemCopy:\n{}",
            out.asm_listing
        );
        let addr_a = out.globals.iter().find(|g| g.name == "A").unwrap().addr;
        let addr_r = out.globals.iter().find(|g| g.name == "R").unwrap().addr;
        let mut cpu = Z80::new();
        let mut hal = MockHal::default();
        cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
            .copy_from_slice(&out.resident_bin);
        let run_fn =
            |cpu: &mut Z80, hal: &mut MockHal, sym: &str, init_a: u64| -> (u64, u64, u64) {
                for (i, b) in aun_ir::bcd::pack(init_a as i64, n).iter().enumerate() {
                    cpu.write8(addr_a + i as u16, *b);
                }
                for i in 0..u16::from(n.div_ceil(2)) {
                    cpu.write8(addr_r + i, 0);
                }
                cpu.sp = 0xF000;
                cpu.write8(0xFFFF, 0x76);
                cpu.push16(0xFFFF);
                cpu.pc = out.symbols[sym];
                cpu.halted = false;
                let start = cpu.tstates;
                while !cpu.halted {
                    assert!(cpu.steps < 50_000);
                    cpu.step(hal);
                    if n % 2 == 1 {
                        assert!(cpu.read8(addr_a + u16::from(n / 2)) <= 9);
                        assert!(cpu.read8(addr_r + u16::from(n / 2)) <= 9);
                    }
                }
                let cycles = cpu.tstates - start;
                let a_bytes: Vec<u8> = (0..u16::from(n.div_ceil(2)))
                    .map(|i| cpu.read8(addr_a + i))
                    .collect();
                let r_bytes: Vec<u8> = (0..u16::from(n.div_ceil(2)))
                    .map(|i| cpu.read8(addr_r + i))
                    .collect();
                (
                    aun_ir::bcd::unpack(&a_bytes, n).unwrap(),
                    aun_ir::bcd::unpack(&r_bytes, n).unwrap(),
                    cycles,
                )
            };
        // Ordinary case vs all-nine worst case for in-place +1
        let (a1, _, cyc_ord) = run_fn(&mut cpu, &mut hal, "inc_in_place", 123);
        assert_eq!(a1, 124);
        let (a2, _, cyc_nine) = run_fn(&mut cpu, &mut hal, "inc_in_place", modulus - 1);
        assert_eq!(a2, 0);
        assert!(
            cyc_ord < cyc_nine,
            "n={n}: expected early exit on ordinary +1 ({cyc_ord}T) < all-nine ({cyc_nine}T)\n{}",
            out.asm_listing
        );
        // In-place -1: ordinary and full-borrow (0 -> modulus - 1)
        let (a3, _, _) = run_fn(&mut cpu, &mut hal, "dec_in_place", 120);
        assert_eq!(a3, 119);
        let (a4, _, _) = run_fn(&mut cpu, &mut hal, "dec_in_place", 0);
        assert_eq!(a4, modulus - 1);
        // Out-of-place R = A +% 1: upper bytes must be copied accurately!
        let (a5, r5, _) = run_fn(&mut cpu, &mut hal, "inc_out_of_place", modulus - 10);
        assert_eq!(a5, modulus - 10);
        assert_eq!(r5, modulus - 9);
        // Release `A += 1`: works in-place!
        let (a6, _, _) = run_fn(&mut cpu, &mut hal, "checked_add_assign_1", 99);
        assert_eq!(a6, 100);
    }

    // 2. Checked `R = A + B` and `A += B`:
    //    - release (`check_overflow = false`) elides staging `MemCopy`
    //    - debug (`check_overflow = true`) retains staging so overflow trap leaves `A` untouched!
    let checked_src = r#"
        static mut A: bcd<4>;
        static mut B: bcd<4>;
        static mut R: bcd<4>;
        pub fn add_checked() { R = A + B; }
        pub fn add_assign_checked() { A += B; }
        pub fn main() { add_assign_checked(); }
    "#;
    let prog_c = aun_front::compile_str(0, checked_src).expect("front");
    let out_rel = aun_z80::compile_z80_with_options(&prog_c, &[], CompileOptions::release())
        .expect("z80 release");
    assert!(
        !out_rel.asm_listing.contains("ldir"),
        "release checked BCD add / += must elide staging ldir:\n{}",
        out_rel.asm_listing
    );
    let out_dbg = aun_z80::compile_z80_with_options(&prog_c, &[], CompileOptions::debug())
        .expect("z80 debug");
    let addr_a_dbg = out_dbg.globals.iter().find(|g| g.name == "A").unwrap().addr;
    let addr_b_dbg = out_dbg.globals.iter().find(|g| g.name == "B").unwrap().addr;
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram
        [out_dbg.code_origin as usize..out_dbg.code_origin as usize + out_dbg.resident_bin.len()]
        .copy_from_slice(&out_dbg.resident_bin);
    // Set A = 9999, B = 1 -> overflow trap in debug mode MUST leave A == 9999!
    for (i, b) in aun_ir::bcd::pack(9999, 4).iter().enumerate() {
        cpu.write8(addr_a_dbg + i as u16, *b);
    }
    for (i, b) in aun_ir::bcd::pack(1, 4).iter().enumerate() {
        cpu.write8(addr_b_dbg + i as u16, *b);
    }
    cpu.sp = 0xF000;
    cpu.write8(0xFFFF, 0x76);
    cpu.push16(0xFFFF);
    cpu.pc = out_dbg.symbols["main"];
    cpu.halted = false;
    while !cpu.halted {
        assert!(cpu.steps < 50_000);
        cpu.step(&mut hal);
    }
    assert_ne!(cpu.pc, 0x0000, "debug overflow should trap in __aun_panic");
    let a_after: Vec<u8> = (0..2).map(|i| cpu.read8(addr_a_dbg + i)).collect();
    assert_eq!(
        aun_ir::bcd::unpack(&a_after, 4),
        Some(9999),
        "debug overflow trap must preserve original destination A"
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
fn z80_e2e_issue205_u16_byte_boundary_bool_comparisons() {
    let src = r#"
        #[inline(never)] fn lt256(x: u16) -> bool { x < 256u16 }
        #[inline(never)] fn le255(x: u16) -> bool { x <= 255u16 }
        #[inline(never)] fn ge256(x: u16) -> bool { x >= 256u16 }
        #[inline(never)] fn gt255(x: u16) -> bool { x > 255u16 }
        #[inline(never)] fn lt512(x: u16) -> bool { x < 512u16 }
        #[inline(never)] fn ge512(x: u16) -> bool { x >= 512u16 }
        #[inline(never)] fn flipped_le(x: u16) -> bool { 256u16 <= x }

        pub fn main() -> u8 {
            if !lt256(0u16) { return 1u8; }
            if !lt256(255u16) { return 2u8; }
            if lt256(256u16) { return 3u8; }
            if lt256(65535u16) { return 4u8; }

            if !le255(255u16) { return 5u8; }
            if le255(256u16) { return 6u8; }

            if ge256(0u16) { return 7u8; }
            if ge256(255u16) { return 8u8; }
            if !ge256(256u16) { return 9u8; }
            if !ge256(65535u16) { return 10u8; }

            if gt255(255u16) { return 11u8; }
            if !gt255(256u16) { return 12u8; }

            if !lt512(511u16) { return 13u8; }
            if lt512(512u16) { return 14u8; }

            if ge512(511u16) { return 15u8; }
            if !ge512(512u16) { return 16u8; }
            if !ge512(65535u16) { return 17u8; }

            if flipped_le(255u16) { return 18u8; }
            if !flipped_le(256u16) { return 19u8; }
            0u8
        }
    "#;
    let prog = aun_front::compile_str(0, src).unwrap();
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release()).unwrap();
    assert!(
        !out.asm_listing.contains("sbc hl, de"),
        "issue #205: u16 byte-boundary bool comparisons must not emit 16-bit sbc hl, de:\n{}",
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
        assert!(cpu.steps < 50_000, "Z80 timeout on #205");
        cpu.step(&mut hal);
    }
    assert_eq!(cpu.a, 0, "issue #205 runtime failed at step {}", cpu.a);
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
    let prog = aun_front::compile_str(0, src).unwrap();
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release()).unwrap();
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
    assert_eq!(cpu.a, 0, "issue #202 runtime failed at step {}", cpu.a);
}
