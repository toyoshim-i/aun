use super::*;

#[test]
fn z80_e2e_rom_strings_byte_strings_and_array_ref_slices() {
    let src = r#"
        const HEADER: [u8; 4] = b"AUN!";

        fn fill_from_str(dst: &mut [u8; 6], tag: &const [u8]) {
            let n: u16 = tag.len();
            let mut i: u16 = 0u16;
            while i < n && i < dst.len() {
                dst[i] = tag[i];
                i = i +% 1u16;
            }
            dst[4] = HEADER[0];
            dst[5] = b"\x21"[0];
        }

        fn sum_bytes(s: &[u8]) -> u16 {
            let mut sum: u16 = 0u16;
            let mut i: u16 = 0u16;
            while i < s.len() {
                sum = sum +% (s[i] as u16);
                i = i +% 1u16;
            }
            sum
        }

        pub fn check_strings(flag: u8) -> u16 {
            let mut buf: [u8; 6] = [0u8; 6];
            if flag != 0u8 {
                fill_from_str(&mut buf, "ABCD");
            } else {
                fill_from_str(&mut buf, b"WXYZ");
            }
            sum_bytes(&buf) +% ("OK".len() *% 100u16) +% ("OK"[1] as u16)
        }
    "#;

    let prog = aun_front::compile_str(0, src).expect("compile should succeed");
    let (sdas, _ram, _stack) = compile_z80_sdasz80(
        "str_slice_e2e",
        &prog,
        CompileOptions {
            ram_base: 0xC000,
            ..CompileOptions::release()
        },
    )
    .expect("compile_z80_sdasz80 should succeed");

    let stub_asm = r#"
        .module issue9_stub
        .optsdcc -mz80 sdcccall(1)
        .area   _DATA
        .area   _INITIALIZED
        .area   _INITIALIZER
        .area   _CODE
"#;
    let tmp = TempDirGuard::new("issue9_strings");
    let stub_s = tmp.path.join("stub.s");
    let stub_rel = tmp.path.join("stub.rel");
    fs::write(&stub_s, stub_asm).unwrap();
    assemble_sdasz80(&stub_s, &stub_rel);

    let aun_s = tmp.path.join("str_slice_e2e.s");
    let aun_rel = tmp.path.join("str_slice_e2e.rel");
    fs::write(&aun_s, &sdas).unwrap();
    assemble_sdasz80(&aun_s, &aun_rel);
    let img = link_sdldz80(
        &tmp.path.join("issue9_img"),
        &[stub_rel.as_path(), aun_rel.as_path()],
    );
    let mut vm = DriverVm::from_image(img);
    let fn_addr = vm.sym("_check_strings");

    for flag in [1u8, 0u8] {
        vm.cpu.sp = 0xF000;
        vm.cpu.write8(0xFFFF, 0x76);
        vm.cpu.push16(0xFFFF);
        vm.cpu.a = flag;
        vm.cpu.pc = fn_addr;
        vm.cpu.halted = false;
        while !vm.cpu.halted {
            assert!(vm.cpu.steps < 1_000_000);
            vm.cpu.step(&mut vm.hal);
        }
        assert_eq!(vm.cpu.sp, 0xF000);
        let tag = if flag != 0 { b"ABCD" } else { b"WXYZ" };
        let expected: u16 = tag.iter().map(|&b| b as u16).sum::<u16>()
            + (b'A' as u16)
            + 0x21
            + 2 * 100
            + (b'K' as u16);
        assert_eq!(vm.cpu.de(), expected, "flag={flag}");
    }
}

#[test]
fn z80_e2e_addr_of_fn_fixed_indirect_call_sdcccall_stack_and_volatile() {
    let ext_c = r#"
#include <stdint.h>
uint16_t ext_stack_calc(uint8_t a, uint8_t b, uint8_t c_stack, uint16_t d_stack) {
    return (uint16_t)a + ((uint16_t)b << 1) + ((uint16_t)c_stack * 3u) + d_stack;
}
"#;
    let ext_asm = r#"
        .module issue10_ext
        .optsdcc -mz80 sdcccall(1)
        .area   _DATA
_VDP_TICK::
        .ds     1
        .area   _CODE
        .globl  _ext_cb
_ext_cb::
        add     a, #10
        ld      (0xF201), a
        ret
"#;
    let src = r#"
        struct Pair {
            a: u16,
            b: u16,
        }

        volatile static mut ISR_ACC: u8 @ 0xF208;

        extern "asm" {
            volatile static mut _VDP_TICK: u8;
            fn _ext_cb(x: u8 in a);
            fn _bios_poke(v: u8 in a) @ 0x4000;
            fn _ext_stack_calc(a: u8 in a, b: u8 in l, c: u8 in stack, d: u16 in stack) -> u16 in de;
        }
        extern "asm" {
            const _ext_cb: u8;
        }

        fn bump_pair(p: &mut Pair) {
            p.a = p.a +% 5u16;
            p.b = p.b +% (ISR_ACC as u16);
        }

        fn helper_u16(v: u16) {
            unsafe { mem_write_u16_volatile(0xF202u16, v +% (_VDP_TICK as u16)) };
        }

        pub fn check_issue10(flag: u8) -> u16 {
            _bios_poke(0x42u8);
            let poke_addr: u16 = addr_of(_bios_poke);
            unsafe { call_u16(poke_addr, 0x77u8) };

            let cb_addr: u16 = addr_of(_ext_cb);
            unsafe { call_u16(cb_addr, 5u8) };

            let h_addr: u16 = addr_of(helper_u16);
            unsafe { call_u16(h_addr, 0x1200u16) };

            let mut p = Pair { a: 10u16, b: 20u16 };
            let bp_addr: u16 = addr_of(bump_pair);
            unsafe { call_u16(bp_addr, &mut p) };

            let mut acc: u16 = 0u16;
            let mut i: u8 = 0u8;
            while i < 3u8 {
                acc = acc +% _ext_stack_calc(1u8, i, flag, 0x0100u16);
                i = i +% 1u8;
            }
            let r1 = unsafe { mem_read_u8_volatile(0xF210u16) };
            let r2 = unsafe { mem_read_u8_volatile(0xF210u16) };
            acc +% p.a +% p.b +% (r1 as u16) +% (r2 as u16)
        }
"#;
    let prog = aun_front::compile_str(0, src).expect("Issue #10 front compile");
    let (sdas, _ram_bytes, _max_stack) = compile_z80_sdasz80(
        "issue10_e2e",
        &prog,
        CompileOptions {
            ram_base: 0xC000,
            ..CompileOptions::release()
        },
    )
    .expect("compile_z80_sdasz80 should succeed");

    // 1. Fixed-addr extern fn does NOT emit `.globl`, duplicate `_ext_cb` `.globl` deduplicates to 1.
    assert!(
        !sdas.contains(".globl  _bios_poke") && sdas.contains("0x4000"),
        "expected fixed address call 0x4000 without `.globl _bios_poke`:\n{sdas}"
    );
    assert_eq!(
        sdas.lines()
            .filter(|l| l.trim() == ".globl  _ext_cb")
            .count(),
        1,
        "expected deduplicated `.globl _ext_cb`:\n{sdas}"
    );
    // 2. Both consecutive volatile reads from 0xF210 are preserved in final assembly!
    assert_eq!(
        sdas.matches("ld\ta, (0xF210)").count() + sdas.matches("ld      a, (0xF210)").count() + sdas.matches("ld a, (0xF210)").count(),
        2,
        "both consecutive volatile reads must survive optimization:\n{sdas}"
    );

    let tmp = TempDirGuard::new("aun_e2e_issue10");
    let c_path = tmp.path.join("ext.c");
    let c_rel = tmp.path.join("ext.rel");
    fs::write(&c_path, ext_c).unwrap();
    let sdcc_out = Command::new("sdcc")
        .args(["-mz80", "--sdcccall", "1", "-c"])
        .arg(&c_path)
        .arg("-o")
        .arg(&c_rel)
        .output()
        .expect("run sdcc");
    assert!(
        sdcc_out.status.success(),
        "sdcc failed: {}",
        String::from_utf8_lossy(&sdcc_out.stderr)
    );

    let ext_s = tmp.path.join("ext_asm.s");
    let ext_rel = tmp.path.join("ext_asm.rel");
    fs::write(&ext_s, ext_asm).unwrap();
    assemble_sdasz80(&ext_s, &ext_rel);

    let aun_s = tmp.path.join("issue10_e2e.s");
    let aun_rel = tmp.path.join("issue10_e2e.rel");
    fs::write(&aun_s, &sdas).unwrap();
    assemble_sdasz80(&aun_s, &aun_rel);

    let img = link_sdldz80(
        &tmp.path.join("issue10_img"),
        &[c_rel.as_path(), ext_rel.as_path(), aun_rel.as_path()],
    );
    let mut vm = DriverVm::from_image(img);
    let fn_addr = vm.sym("_check_issue10");
    let vdp_addr = vm.sym("_VDP_TICK");

    // Place fixed-address routine at 0x4000: `ld (0xF200), a; ret`
    vm.cpu.write8(0x4000, 0x32);
    vm.cpu.write8(0x4001, 0x00);
    vm.cpu.write8(0x4002, 0xF2);
    vm.cpu.write8(0x4003, 0xC9);
    vm.cpu.write8(vdp_addr, 0x07);
    vm.cpu.write8(0xF208, 3);
    vm.cpu.write8(0xF210, 0x11);

    vm.cpu.sp = 0xF000;
    vm.cpu.write8(0xFFFF, 0x76);
    vm.cpu.push16(0xFFFF);
    vm.cpu.a = 4; // flag = 4
    vm.cpu.pc = fn_addr;
    vm.cpu.halted = false;
    while !vm.cpu.halted {
        assert!(vm.cpu.steps < 1_000_000, "Z80 step timeout");
        vm.cpu.step(&mut vm.hal);
    }
    assert_eq!(vm.cpu.sp, 0xF000);
    assert_eq!(vm.cpu.read8(0xF200), 0x77);
    assert_eq!(vm.cpu.read8(0xF201), 15);
    assert_eq!(vm.cpu.read16(0xF202), 0x1207);
    // acc = sum_{i=0..3} (1 + 2*i + 3*4 + 0x0100) = 269 + 271 + 273 = 813
    // p.a = 10 + 5 = 15, p.b = 20 + 3 = 23, r1 + r2 = 0x11 + 0x11 = 34
    assert_eq!(vm.cpu.de(), 813 + 15 + 23 + 34);
}

#[test]
fn z80_e2e_wave2_divrem_mul16x8_osr_and_countdown() {
    let aun_src = r#"
        extern "asm" {
            fn _emit_row(reg: u8 in A, val: u8 in C);
        }

        struct Item { a: u8, b: u16 }
        static mut ITEMS: [Item; 8];

        fn helper_mul(x: u16, y: u8) -> u32 {
            (x as u32) *% (y as u32)
        }

        pub fn run_wave2(mult: u8, base_val: u16) -> u32 {
            let mut i: u8 = 0u8;
            while i < 8u8 {
                ITEMS[i as u16].a = i +% 1u8;
                ITEMS[i as u16].b = base_val +% ((i as u16) *% 10u16);
                i = i +% 1u8;
            }
            let mut sum_b: u16 = 0u16;
            let mut j: u8 = 0u8;
            while j < 8u8 {
                sum_b = sum_b +% ITEMS[j as u16].b;
                j = j +% 1u8;
            }
            let prod: u32 = helper_mul(sum_b, mult);
            let mut s: u32 = prod;
            let mut k: u8 = 0u8;
            while k < 4u8 {
                let d: u8 = (s % 10u32) as u8;
                _emit_row(k, d);
                s = s / 10u32;
                k = k +% 1u8;
            }
            prod
        }
    "#;
    let ext_s = r#"
        .globl _emit_row
_emit_row:
        ld l, c
        out (0xF0), a
        ret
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

    // 1. Single-caller helper_mul inlined & eliminated; u16*u8 avoids __aun_mul32; Div/Rem fused.
    assert!(!out.symbols.contains_key("helper_mul"));
    assert!(
        !out.symbols.contains_key("__aun_mul32"),
        "u16 * u8 -> u32 must use inline 16x8->32 loop instead of __aun_mul32"
    );
    assert!(
        out.asm_listing.contains("__aun_udivrem32"),
        "adjacent % 10 / 10 must fuse to __aun_udivrem32:\n{}",
        out.asm_listing
    );
    assert!(
        out.asm_listing.contains("djnz ") || out.asm_listing.contains("dec b"),
        "expected djnz or dec b countdown in:\n{}",
        out.asm_listing
    );

    // 2. Verify runtime execution on Z80 emulator:
    // base_val = 100, mult = 250 -> items.b = [100,110,120,130,140,150,160,170], sum_b = 1080
    // prod = 1080 * 250 = 270000 (0x00041EB0 -> HL=0x0004, DE=0x1EB0)
    // low 4 decimal digits of 270000 emitted via _emit_row: 0, 0, 0, 0 (next would be 7, 2)
    // Try base_val = 123, mult = 19 -> items.b sum = 8*123 + 280 = 1264, prod = 1264 * 19 = 24016
    // digits from LSB: 6, 1, 0, 4
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    let fn_addr = *out.symbols.get("run_wave2").expect("run_wave2 sym");

    cpu.sp = 0xF000;
    cpu.write8(0xFFFF, 0x76);
    cpu.push16(0xFFFF);
    cpu.a = 19;
    cpu.set_de(123);
    cpu.pc = fn_addr;
    cpu.halted = false;
    while !cpu.halted {
        assert!(cpu.steps < 500_000, "Z80 step timeout");
        cpu.step(&mut hal);
    }
    assert_eq!(cpu.sp, 0xF000);
    let ret32 = ((cpu.hl() as u32) << 16) | (cpu.de() as u32);
    assert_eq!(ret32, 1264 * 19);
    // 1264 * 19 = 24016 -> low 4 decimal digits emitted: 6, 1, 0, 4
    assert_eq!(hal.opn_writes, vec![(0, 6), (1, 1), (2, 0), (3, 4)]);
}

#[test]
fn z80_e2e_const_slice_passing_and_iteration() {
    let ext_s = r#"
        .module ext_putch
        .area   _CODE
        .globl  _ext_putch
_ext_putch::
        ld      l, a
        xor     a
        out     (0xF0), a
        ret
"#;
    let src = r#"
        extern "asm" {
            #[no_callback]
            fn _ext_putch(c: u8 in a) clobbers(F, L);
        }

        fn put_str(s: &const [u8]) {
            let mut i: u16 = 0u16;
            while i < s.len() {
                _ext_putch(s[i]);
                i = i +% 1u16;
            }
        }

        pub fn main() {
            put_str("HELLO");
            _ext_putch(0x0Au8);
            put_str("AUN");
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front compile");
    let out = aun_z80::compile_z80_with_options(&prog, &[ext_s], CompileOptions::release())
        .expect("compile_z80_with_options should succeed");

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.sp = 0xF000;
    cpu.write8(0xFFFF, 0x76);
    cpu.push16(0xFFFF);
    cpu.pc = out.symbols["main"];
    cpu.halted = false;
    while !cpu.halted {
        assert!(cpu.steps < 50_000, "Z80 step timeout");
        cpu.step(&mut hal);
    }

    let emitted: Vec<u8> = hal.opn_writes.iter().map(|(_, v)| *v).collect();
    assert_eq!(emitted, b"HELLO\nAUN");
    assert!(
        !out.asm_listing.contains("__aun_ram + 14"),
        "slice passing/iteration should not spill redundant MakeSlice/SlicePtr scratch chains:\n{}",
        out.asm_listing
    );
}

#[test]
fn z80_e2e_aligned256_index_ldir_loops_and_index_cse() {
    let src = r#"
        struct Pair {
            a: u8,
            b: u8,
        }

        static mut VRAM: [u8; 256] @ 0xD000 = [0u8; 256];
        static mut FILL_BUF: [u8; 64] = [0u8; 64];
        static mut COPY_DST: [u8; 32] = [0u8; 32];
        static mut PAIRS: [Pair; 8] = [Pair { a: 0u8, b: 0u8 }; 8];

        pub fn run(idx: u8, branch_flag: u8) -> u8 {
            VRAM[idx] = 0x5Au8;
            let mut i: u8 = 0u8;
            while i < 64u8 {
                FILL_BUF[i] = 0x3Cu8;
                i = i +% 1u8;
            }
            let mut j: u8 = 0u8;
            while j < 32u8 {
                COPY_DST[j] = FILL_BUF[j] +% j;
                j = j +% 1u8;
            }
            let mut k: u8 = 0u8;
            while k < 32u8 {
                COPY_DST[k] = FILL_BUF[k];
                k = k +% 1u8;
            }
            PAIRS[idx].a = 0x11u8;
            if branch_flag != 0u8 {
                PAIRS[idx].b = PAIRS[idx].a +% 0x22u8;
            } else {
                PAIRS[idx].b = PAIRS[idx].a +% 0x44u8;
            }
            VRAM[idx] +% COPY_DST[31] +% PAIRS[idx].b
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front compile");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("compile_z80_with_options should succeed");

    // 1. 256B-aligned fixed address 0xD000 folds into `ld h, 0xD0` without `add hl, de` / `ld de, 0xD000`.
    assert!(
        out.asm_listing.contains("ld h, 0xD0"),
        "expected 256B-aligned VRAM index to emit `ld h, 0xD0`:\n{}",
        out.asm_listing
    );
    assert!(
        !out.asm_listing.contains("ld de, 0xD000"),
        "256B-aligned VRAM index should not add 0xD000 via DE:\n{}",
        out.asm_listing
    );
    // 2. Both the constant fill loop (len=64 >= 16) and copy loop (len=32) lower to `ldir`.
    assert!(
        out.asm_listing.matches("    ldir").count() >= 2,
        "expected >= 2 `ldir` instructions from fill64 + copy32 loops:\n{}",
        out.asm_listing
    );

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.a = 3;
    cpu.e = 1;
    cpu.sp = 0xF000;
    cpu.write8(0xFFFF, 0x76);
    cpu.push16(0xFFFF);
    cpu.pc = out.symbols["run"];
    cpu.halted = false;
    while !cpu.halted {
        assert!(cpu.steps < 50_000, "Z80 step timeout");
        cpu.step(&mut hal);
    }

    assert_eq!(cpu.read8(0xD003), 0x5A);
    let fill_addr = out.globals.iter().find(|g| g.name == "FILL_BUF").unwrap().addr;
    let copy_addr = out.globals.iter().find(|g| g.name == "COPY_DST").unwrap().addr;
    assert_eq!(&cpu.ram[fill_addr as usize..fill_addr as usize + 64], &[0x3Cu8; 64]);
    assert_eq!(&cpu.ram[copy_addr as usize..copy_addr as usize + 32], &[0x3Cu8; 32]);
    assert_eq!(cpu.a, 0x5Au8.wrapping_add(0x3C).wrapping_add(0x33));
}

#[test]
fn z80_e2e_local_osr_struct_ptr_ix_promotion() {
    let src = r#"
        struct Entity {
            x: u8,
            y: u8,
            hp: u8,
            flags: u8,
        }

        static mut ENTITIES: [Entity; 8] = [Entity { x: 0u8, y: 0u8, hp: 0u8, flags: 0u8 }; 8];
        static mut EXTRA_ENTITY: Entity = Entity { x: 0u8, y: 0u8, hp: 0u8, flags: 0u8 };

        pub fn update_entities() -> u16 {
            let mut sum: u16 = 0u16;
            let mut i: u8 = 0u8;
            while i < 8u8 {
                let base: u8 = i *% 3u8;
                ENTITIES[i as u16].x = ENTITIES[i as u16].x +% base +% 1u8;
                ENTITIES[i as u16].y = ENTITIES[i as u16].y +% base +% 2u8;
                ENTITIES[i as u16].hp = ENTITIES[i as u16].hp +% 5u8;
                ENTITIES[i as u16].flags = ENTITIES[i as u16].flags ^ 0x0Fu8;
                sum = sum
                    +% (ENTITIES[i as u16].x as u16)
                    +% (ENTITIES[i as u16].y as u16)
                    +% (ENTITIES[i as u16].hp as u16)
                    +% (ENTITIES[i as u16].flags as u16);
                i = i +% 1u8;
            }
            sum
        }

        fn touch_entity_and_update(e: &mut Entity) -> u16 {
            e.x = e.x +% 10u8;
            e.y = e.y +% 20u8;
            let s: u16 = update_entities();
            s +% (e.x as u16) +% (e.y as u16) +% (e.hp as u16) +% (e.flags as u16)
        }

        pub fn test_caller_ix_preserved() -> u16 {
            EXTRA_ENTITY.x = 3u8;
            EXTRA_ENTITY.y = 4u8;
            EXTRA_ENTITY.hp = 5u8;
            EXTRA_ENTITY.flags = 6u8;
            let a: u16 = touch_entity_and_update(&mut EXTRA_ENTITY);
            let b: u16 = touch_entity_and_update(&mut EXTRA_ENTITY);
            a +% b
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front compile");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("compile_z80_with_options should succeed");

    let update_start = out
        .asm_listing
        .find("\nupdate_entities:")
        .expect("update_entities label in asm");
    let update_rest = &out.asm_listing[update_start + 1..];
    let update_end = update_rest
        .find("\n\n")
        .or_else(|| update_rest.find("\ntouch_entity_and_update:"))
        .or_else(|| update_rest.find("\ntest_caller_ix_preserved:"))
        .unwrap_or(update_rest.len());
    let update_asm = &update_rest[..update_end];

    assert!(
        update_asm.contains("(ix + "),
        "expected update_entities to access Entity fields via (ix + d):\n{update_asm}"
    );
    assert!(
        update_asm.contains("add ix, de") || update_asm.contains("inc ix"),
        "expected update_entities to advance promoted IX pointer in-place:\n{update_asm}"
    );

    let run_fn = |cpu: &mut Z80, name: &str| -> u16 {
        let mut hal = MockHal::default();
        cpu.sp = 0xF000;
        cpu.write8(0xFFFF, 0x76);
        cpu.push16(0xFFFF);
        cpu.pc = out.symbols[name];
        cpu.halted = false;
        while !cpu.halted {
            assert!(cpu.steps < 50_000, "Z80 timeout in {name}");
            cpu.step(&mut hal);
        }
        cpu.hl()
    };

    let mut cpu = Z80::new();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    assert_eq!(run_fn(&mut cpu, "update_entities"), 352);
    assert_eq!(run_fn(&mut cpu, "update_entities"), 464);

    let mut cpu2 = Z80::new();
    cpu2.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    assert_eq!(run_fn(&mut cpu2, "test_caller_ix_preserved"), 942);
}

#[test]
fn z80_e2e_inc_ix_stride1_and_2_bin_format() {
    let src = r#"
        struct Pair {
            lo: u8,
            hi: u8,
        }

        static mut PAIRS: [Pair; 6] = [Pair { lo: 1u8, hi: 2u8 }; 6];
        static mut BYTES: [u8; 6] = [10u8, 20u8, 30u8, 40u8, 50u8, 60u8];

        pub fn step_pairs() -> u16 {
            let mut sum: u16 = 0u16;
            let mut i: u8 = 0u8;
            while i < 6u8 {
                PAIRS[i as u16].lo = PAIRS[i as u16].lo +% i;
                PAIRS[i as u16].hi = PAIRS[i as u16].hi +% (i *% 2u8);
                sum = sum +% (PAIRS[i as u16].lo as u16) +% (PAIRS[i as u16].hi as u16);
                i = i +% 1u8;
            }
            sum
        }

        pub fn step_bytes() -> u16 {
            let mut acc: u16 = 0u16;
            let mut i: u8 = 0u8;
            while i < 6u8 {
                let v: u8 = BYTES[i as u16];
                BYTES[i as u16] = v +% 3u8;
                let doubled: u8 = BYTES[i as u16] +% v;
                BYTES[i as u16] = doubled;
                acc = acc +% (BYTES[i as u16] as u16);
                i = i +% 1u8;
            }
            acc
        }
        pub fn main() -> u16 {
            let mut k: u8 = 0u8;
            while k < 6u8 {
                PAIRS[k as u16].lo = 1u8;
                PAIRS[k as u16].hi = 2u8;
                BYTES[k as u16] = (k +% 1u8) *% 10u8;
                k = k +% 1u8;
            }
            let a: u16 = step_pairs();
            let b: u16 = step_bytes();
            a +% b
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front compile");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("compile_z80_with_options (--format bin) should assemble inc ix cleanly");

    assert!(
        out.asm_listing.contains("    inc ix"),
        "expected promoted IX pointer step of 1 or 2 to emit `inc ix`:\n{}",
        out.asm_listing
    );

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.sp = 0xF000;
    cpu.write8(0xFFFF, 0x76);
    cpu.push16(0xFFFF);
    cpu.pc = out.symbols["main"];
    cpu.halted = false;
    while !cpu.halted {
        assert!(cpu.steps < 50_000, "Z80 timeout in main");
        cpu.step(&mut hal);
    }
    // Pairs: sum += (1+i) + (2+2i) = 63; Bytes: sum = 2*210 + 18 = 438; total = 501
    assert_eq!(cpu.hl(), 63 + 438);
}

#[test]
fn z80_e2e_wcet_path_sensitive_loops_budgets_and_machine_dispatch() {
    // (a) if/else takes max(then, else) instead of sum
    let if_src = r#"
        static mut OUT_A: u8 = 0u8;
        pub fn branch_cmp(flag: bool, x: u8) -> u8 {
            if flag {
                let a = x +% 1u8;
                let b = a +% 2u8;
                let c = b +% 3u8;
                OUT_A = c;
                c
            } else {
                1u8
            }
        }
    "#;
    let if_prog = aun_front::compile_str(0, if_src).expect("if_src front");
    let if_out = aun_z80::compile_z80_with_options(&if_prog, &[], CompileOptions::release())
        .expect("if_src z80");
    let flat_ts = *if_out.fn_tstates.get("branch_cmp").expect("branch_cmp fn_tstates");
    let wcet_ts = *if_out.fn_wcet_tstates.get("branch_cmp").expect("branch_cmp wcet");
    assert!(
        wcet_ts < flat_ts,
        "path-sensitive WCET ({wcet_ts}T) must be strictly less than flat sum ({flat_ts}T) for if/else"
    );

    // (b) `for i in 0u8..8u8` automatically multiplies body WCET by 8 (and `0u8..=7u8` matches)
    let for_src = r#"
        static mut ACC: u8 = 0u8;
        #[budget(1000T)]
        pub fn sum_eight() -> u8 {
            let mut s: u8 = 0u8;
            for i in 0u8..8u8 {
                s = s +% i;
            }
            ACC = s;
            s
        }
        #[budget(1000T)]
        pub fn sum_eight_incl() -> u8 {
            let mut s: u8 = 0u8;
            for i in 0u8..=7u8 {
                s = s +% i;
            }
            ACC = s;
            s
        }
    "#;
    let for_prog = aun_front::compile_str(0, for_src).expect("for_src front");
    assert_eq!(for_prog.functions[0].loop_bounds.values().copied().collect::<Vec<_>>(), vec![8]);
    assert_eq!(for_prog.functions[1].loop_bounds.values().copied().collect::<Vec<_>>(), vec![8]);
    let for_out = aun_z80::compile_z80_with_options(&for_prog, &[], CompileOptions::release())
        .expect("for_src under 1000T budget");
    let sum8_wcet = *for_out.fn_wcet_tstates.get("sum_eight").unwrap();
    let sum8_flat = *for_out.fn_tstates.get("sum_eight").unwrap();
    assert!(
        sum8_wcet > sum8_flat * 3,
        "for 0u8..8u8 WCET ({sum8_wcet}T) should reflect 8x loop iterations vs flat code ({sum8_flat}T)"
    );

    // (c) `#[max_iters(16)] while ...` multiplies body by 16
    let while_src = r#"
        #[budget(4000T)]
        pub fn wait_loop(n_in: u8) -> u8 {
            let mut n: u8 = n_in;
            let mut acc: u8 = 0u8;
            #[max_iters(16)]
            while n > 0u8 {
                acc = acc +% n;
                n = n -% 1u8;
            }
            acc
        }
        pub fn wait_loop_1(n_in: u8) -> u8 {
            let mut n: u8 = n_in;
            let mut acc: u8 = 0u8;
            #[max_iters(1)]
            while n > 0u8 {
                acc = acc +% n;
                n = n -% 1u8;
            }
            acc
        }
    "#;
    let mut while_prog = aun_front::compile_str(0, while_src).expect("while_src front");
    // Keep the pure loops intact to test #[max_iters] WCET scaling (speed mode tabulates pure u8->u8 loops).
    while_prog.opt_goal = aun_ir::OptGoal::Size;
    let while_out = aun_z80::compile_z80_with_options(&while_prog, &[], CompileOptions::release())
        .expect("while_src under 4000T budget");
    let wait_wcet = *while_out.fn_wcet_tstates.get("wait_loop").unwrap();
    let wait1_wcet = *while_out.fn_wcet_tstates.get("wait_loop_1").unwrap();
    assert!(wait_wcet > wait1_wcet);
    assert_eq!(
        (wait_wcet - wait1_wcet) % 15,
        0,
        "#[max_iters(16)] ({wait_wcet}T) - #[max_iters(1)] ({wait1_wcet}T) must be 15x body WCET"
    );

    // (d) `#[budget(500T)]` passes when under limit and rejects when over limit
    let tight_ok = r#"
        #[budget(500T)]
        pub fn fast_fn(x: u8) -> u8 {
            x +% 1u8
        }
    "#;
    let ok_prog = aun_front::compile_str(0, tight_ok).expect("tight_ok front");
    let ok_out = aun_z80::compile_z80_with_options(&ok_prog, &[], CompileOptions::release())
        .expect("fast_fn should fit under 500T");
    assert!(*ok_out.fn_wcet_tstates.get("fast_fn").unwrap() <= 500);

    let tight_fail = r#"
        #[budget(vblank = 100T)]
        pub fn slow_fn() -> u8 {
            let mut s: u8 = 0u8;
            for i in 0u8..8u8 {
                s = s +% i;
            }
            s
        }
    "#;
    let fail_prog = aun_front::compile_str(0, tight_fail).expect("tight_fail front");
    let fail_err = aun_z80::compile_z80_with_options(&fail_prog, &[], CompileOptions::release())
        .unwrap_err();
    assert!(
        fail_err.contains("slow_fn") && fail_err.contains("vblank") && fail_err.contains("100"),
        "expected cycle budget exceeded error, got: {fail_err}"
    );

    // (e) Unbounded `while` inside `#[budget(...)]` rejects requesting `#[max_iters(N)]`
    let unb_src = r#"
        #[budget(5000)]
        pub fn unb_fn(x_in: u8) -> u8 {
            let mut x: u8 = x_in;
            while x > 0u8 {
                x = x -% 1u8;
            }
            x
        }
    "#;
    let unb_prog = aun_front::compile_str(0, unb_src).expect("unb_src front");
    let unb_err = aun_z80::compile_z80_with_options(&unb_prog, &[], CompileOptions::release())
        .unwrap_err();
    assert!(
        unb_err.contains("unb_fn") && unb_err.contains("#[max_iters(N)]"),
        "expected unbounded loop error asking for #[max_iters(N)], got: {unb_err}"
    );

    // (f) Dispatched `machine` method takes `max` across state handlers (both #[smc] and vtable)
    let mach_src = r#"
        #[smc]
        machine Actor {
            initial Idle;
            state Idle { x: u8 }
            state Heavy { x: u8 }
            transitions {
                Idle -> Heavy;
                Heavy -> Idle;
            }
            on Idle {
                fn step(&mut self) -> u8 {
                    1u8
                }
            }
            on Heavy {
                fn step(&mut self) -> u8 {
                    let mut s: u8 = 0u8;
                    for i in 0u8..8u8 {
                        s = s +% i;
                    }
                    self.x = s;
                    s
                }
            }
        }

        pub fn drive(a: &mut Actor) -> u8 {
            a.step()
        }
    "#;
    let mach_prog = aun_front::compile_str(0, mach_src).expect("mach_src front");
    let mach_out = aun_z80::compile_z80_with_options(&mach_prog, &[], CompileOptions::release())
        .expect("mach_src z80");
    let idle_wcet = *mach_out.fn_wcet_tstates.get("Actor::Idle::step").unwrap();
    let heavy_wcet = *mach_out.fn_wcet_tstates.get("Actor::Heavy::step").unwrap();
    let disp_wcet = *mach_out.fn_wcet_tstates.get("Actor_disp_step").unwrap();
    let drive_wcet = *mach_out.fn_wcet_tstates.get("drive").unwrap();
    assert!(heavy_wcet > idle_wcet);
    assert!(
        disp_wcet >= heavy_wcet,
        "dispatcher WCET ({disp_wcet}T) must be >= max state handler Heavy::step ({heavy_wcet}T)"
    );
    assert!(
        disp_wcet < heavy_wcet + idle_wcet,
        "dispatcher WCET ({disp_wcet}T) must take max, not sum ({}T)",
        heavy_wcet + idle_wcet
    );
    assert!(drive_wcet >= disp_wcet);
}

#[test]
fn z80_e2e_issue33_hot_inlining_and_outliner_loop_suppression() {
    let aun_src = r#"
        extern "asm" {
            fn _hw_tick(tag: u8 in A, val: u8 in L) clobbers(F);
        }

        struct Ball {
            x: u16,
            y: u16,
            vx: i16,
            vy: i16,
            px: u8,
            py: u8,
            active: bool,
        }

        struct State {
            balls: [Ball; 4],
            bounces: u16,
            scratch_sum: u16,
        }

        static mut G_STATE: State;

        fn sync_ball_px(bi: u8) {
            G_STATE.balls[bi as u16].px = (G_STATE.balls[bi as u16].x >> 4u16) as u8;
            G_STATE.balls[bi as u16].py = (G_STATE.balls[bi as u16].y >> 4u16) as u8;
        }

        fn guard_right_divider(bi: u8) {
            if G_STATE.balls[bi as u16].x > 1600u16 && G_STATE.balls[bi as u16].vx > 0i16 {
                G_STATE.balls[bi as u16].x = 1600u16;
                G_STATE.balls[bi as u16].vx = -G_STATE.balls[bi as u16].vx;
                G_STATE.bounces = G_STATE.bounces +% 1u16;
            }
        }

        // Larger loop-hot callee (> 100B, calls extern so not a tiny leaf) containing repeated
        // patterns that must NOT be outlined because it is reachable from physics_step_frame's loop.
        fn collide_hull(bi: u8) {
            if G_STATE.balls[bi as u16].y > 1200u16 {
                G_STATE.balls[bi as u16].y = 1200u16;
                G_STATE.balls[bi as u16].vy = -G_STATE.balls[bi as u16].vy;
                _hw_tick(1u8, G_STATE.balls[bi as u16].px);
                _hw_tick(2u8, G_STATE.balls[bi as u16].py);
                _hw_tick(3u8, bi);
                G_STATE.scratch_sum = G_STATE.scratch_sum +% G_STATE.balls[bi as u16].x;
            } else {
                _hw_tick(1u8, G_STATE.balls[bi as u16].px);
                _hw_tick(2u8, G_STATE.balls[bi as u16].py);
                _hw_tick(3u8, bi);
                G_STATE.scratch_sum = G_STATE.scratch_sum +% G_STATE.balls[bi as u16].y;
            }
            if G_STATE.balls[bi as u16].x < 16u16 {
                G_STATE.balls[bi as u16].x = 16u16;
                _hw_tick(1u8, G_STATE.balls[bi as u16].px);
                _hw_tick(2u8, G_STATE.balls[bi as u16].py);
                _hw_tick(3u8, bi);
            }
        }

        fn step_ball_substep(bi: u8) {
            G_STATE.balls[bi as u16].x = G_STATE.balls[bi as u16].x +% (G_STATE.balls[bi as u16].vx as u16);
            G_STATE.balls[bi as u16].y = G_STATE.balls[bi as u16].y +% (G_STATE.balls[bi as u16].vy as u16);
            guard_right_divider(bi);
            sync_ball_px(bi);
        }

        pub fn init_balls() {
            let mut bi: u8 = 0u8;
            while bi < 4u8 {
                G_STATE.balls[bi as u16].x = 1580u16 +% ((bi as u16) *% 16u16);
                G_STATE.balls[bi as u16].y = 1180u16 +% ((bi as u16) *% 16u16);
                G_STATE.balls[bi as u16].vx = 32i16;
                G_STATE.balls[bi as u16].vy = 32i16;
                G_STATE.balls[bi as u16].active = true;
                sync_ball_px(bi);
                bi = bi +% 1u8;
            }
            G_STATE.bounces = 0u16;
            G_STATE.scratch_sum = 0u16;
        }

        pub fn physics_step_frame() -> u16 {
            let mut bi: u8 = 0u8;
            while bi < 4u8 {
                if G_STATE.balls[bi as u16].active {
                    step_ball_substep(bi);
                    step_ball_substep(bi);
                    collide_hull(bi);
                }
                bi = bi +% 1u8;
            }
            let mut total: u16 = G_STATE.bounces;
            let mut j: u8 = 0u8;
            while j < 4u8 {
                total = total +% (G_STATE.balls[j as u16].px as u16) +% (G_STATE.balls[j as u16].py as u16);
                j = j +% 1u8;
            }
            total
        }

        // Cold functions outside any loop with repeated >= 10B blocks must still outline.
        pub fn cold_stage_a() {
            _hw_tick(0x10u8, 0x21u8);
            _hw_tick(0x11u8, 0x22u8);
            _hw_tick(0x12u8, 0x23u8);
            _hw_tick(0x13u8, 0x24u8);
        }

        pub fn cold_stage_b() {
            _hw_tick(0x10u8, 0x21u8);
            _hw_tick(0x11u8, 0x22u8);
            _hw_tick(0x12u8, 0x23u8);
            _hw_tick(0x13u8, 0x24u8);
            _hw_tick(0x14u8, 0x25u8);
        }
    "#;
    let ext_s = r#"
        .module hw_tick
        .optsdcc -mz80 sdcccall(1)
        .area   _CODE
        .globl  _hw_tick
_hw_tick::
        out     (0xF0), a
        ret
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

    // 1. Small private helpers called in hot physics path must inline & vanish.
    assert!(
        !out.symbols.contains_key("guard_right_divider"),
        "guard_right_divider must inline into step_ball_substep:\n{}",
        out.asm_listing
    );
    assert!(
        !out.asm_listing.contains("call sync_ball_px"),
        "sync_ball_px must inline inside hot callers:\n{}",
        out.asm_listing
    );
    // All pub fn exports remain intact.
    for pub_sym in ["init_balls", "physics_step_frame", "cold_stage_a", "cold_stage_b"] {
        assert!(out.symbols.contains_key(pub_sym), "missing pub fn {pub_sym}");
    }

    // 2. Outliner must NOT extract __aun_out_* calls inside physics_step_frame or its loop-hot callees,
    // while cold_stage_a / cold_stage_b still outline cleanly.
    let extract_fn_body = |label: &str| -> String {
        let mut body = Vec::new();
        let mut active = false;
        let prefix = format!("{label}_");
        for line in out.asm_listing.lines() {
            let t = line.trim();
            if t == format!("{label}:") {
                active = true;
                continue;
            }
            if active {
                if let Some(lbl) = t.strip_suffix(':')
                    && !lbl.contains(' ')
                    && !lbl.starts_with(&prefix)
                {
                    break;
                }
                body.push(line);
            }
        }
        body.join("\n")
    };
    for hot_fn in ["physics_step_frame", "step_ball_substep", "collide_hull"] {
        if out.symbols.contains_key(hot_fn) {
            let body = extract_fn_body(hot_fn);
            assert!(
                !body.contains("__aun_out_") && !body.contains("__aun_mir_out_"),
                "loop-hot function {hot_fn} must not call outlined helpers:\n{body}"
            );
        }
    }
    assert!(
        out.symbols
            .keys()
            .any(|k| k.starts_with("__aun_out_") || k.starts_with("__aun_mir_out_")),
        "cold_stage_a/b should still emit an outlined helper:\n{}",
        out.asm_listing
    );

    // 3. Also verify sdasz80 preserves all pub fn exports.
    let (sdas, _, _) =
        compile_z80_sdasz80("issue33_phys", &prog, CompileOptions::release()).expect("sdasz80");
    for c_sym in ["_init_balls::", "_physics_step_frame::", "_cold_stage_a::", "_cold_stage_b::"] {
        assert!(sdas.contains(c_sym), "sdasz80 missing {c_sym}");
    }

    // 4. Execute on Z80 emulator and verify correctness + cycle count.
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);

    cpu.sp = 0xF000;
    cpu.write8(0xFFFF, 0x76);
    cpu.push16(0xFFFF);
    cpu.pc = out.symbols["init_balls"];
    cpu.halted = false;
    while !cpu.halted {
        assert!(cpu.steps < 100_000, "Z80 timeout in init_balls");
        cpu.step(&mut hal);
    }

    let t0 = cpu.tstates;
    cpu.sp = 0xF000;
    cpu.push16(0xFFFF);
    cpu.pc = out.symbols["physics_step_frame"];
    cpu.halted = false;
    while !cpu.halted {
        assert!(cpu.steps < 200_000, "Z80 timeout in physics_step_frame");
        cpu.step(&mut hal);
    }
    let step_tstates = cpu.tstates - t0;
    assert_eq!(cpu.sp, 0xF000);
    // Initial:
    // b0: x=1580, y=1180 -> +2*32 -> x=1644 (>1600 -> 1600, vx=-32, bounce #1), then 1600-32=1568 (px=98); y=1244 (py=77, collide_hull clamps y=1200)
    // b1: x=1596, y=1196 -> +32 -> 1628 (>1600 -> 1600, vx=-32, bounce #2) -> -32 -> 1568 (px=98); y=1260 (py=78)
    // b2: x=1612, y=1212 -> +32 -> 1644 (>1600 -> 1600, vx=-32, bounce #3) -> -32 -> 1568 (px=98); y=1276 (py=79)
    // b3: x=1628, y=1228 -> +32 -> 1660 (>1600 -> 1600, vx=-32, bounce #4) -> -32 -> 1568 (px=98); y=1292 (py=80)
    // total = 4 bounces + 4*98 + (77 + 78 + 79 + 80) = 4 + 392 + 314 = 710
    assert_eq!(cpu.hl(), 710, "unexpected physics_step_frame return value");
    eprintln!("[z80_e2e] issue33 physics_step_frame T-states = {step_tstates}");
}

#[test]
fn z80_e2e_loop_phi_reg_no_ram_roundtrip_and_swap_cycles() {
    // 1. put_2d-style loop: register-allocated loop variables must not round-trip to __aun_ram.
    let put_2d_src = r#"
pub fn put_2d(v_in: u8) -> u16 {
    let mut v: u8 = v_in;
    let mut d: u8 = 0u8;
    while v >= 10u8 {
        v = v -% 10u8;
        d = d +% 1u8;
    }
    ((d as u16) << 8u16) | (v as u16)
}
"#;
    let put_prog = aun_front::compile_str(0, put_2d_src).expect("front");
    let put_out = aun_z80::compile_z80_with_options(
        &put_prog,
        &[],
        CompileOptions {
            code_origin: 0x0100,
            ram_base: 0x8000,
            ..CompileOptions::release()
        },
    )
    .expect("Z80 compile put_2d");
    assert!(
        !put_out.asm_listing.contains("(0x800"),
        "put_2d loop should not access __aun_ram:\n{}",
        put_out.asm_listing
    );

    let put_sdas = aun_z80::compile_z80_sdasz80("put_2d", &put_prog, CompileOptions::release())
        .expect("sdasz80 compile put_2d");
    assert!(
        !put_sdas.0.contains("__aun_ram"),
        "put_2d must not access __aun_ram per iteration:\n{}",
        put_sdas.0
    );

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[put_out.code_origin as usize..put_out.code_origin as usize + put_out.resident_bin.len()]
        .copy_from_slice(&put_out.resident_bin);
    for v_in in [0u8, 1, 9, 10, 11, 19, 42, 99, 100, 200, 255] {
        cpu.sp = 0x7FFF;
        cpu.write8(0xFFFF, 0x76);
        cpu.push16(0xFFFF);
        cpu.a = v_in;
        cpu.pc = put_out.symbols["put_2d"];
        cpu.halted = false;
        while !cpu.halted {
            assert!(cpu.steps < 5_000, "Z80 timeout in put_2d({v_in})");
            cpu.step(&mut hal);
        }
        let expected = (((v_in / 10) as u16) << 8) | ((v_in % 10) as u16);
        assert_eq!(cpu.hl(), expected, "put_2d({v_in}) failed");
    }

    // 2. Swap cycle (a, b = b, a) and 3-way rotation cycle (a, b, c = b, c, a) + u16 Phi accumulators.
    let cycle_src = r#"
static mut C_A: u8 = 0u8;
static mut C_B: u8 = 0u8;
static mut C_C: u8 = 0u8;
static mut C_N: u8 = 0u8;
static mut C_STEP: u16 = 0u16;

pub fn run_swap2() -> u16 {
    let mut a: u8 = C_A;
    let mut b: u8 = C_B;
    let mut n: u8 = C_N;
    while n > 0u8 {
        let t: u8 = a;
        a = b;
        b = t;
        n = n -% 1u8;
    }
    ((a as u16) << 8u16) | (b as u16)
}

pub fn run_rot3() -> u16 {
    let mut a: u8 = C_A;
    let mut b: u8 = C_B;
    let mut c: u8 = C_C;
    let mut n: u8 = C_N;
    while n > 0u8 {
        let t: u8 = a;
        a = b;
        b = c;
        c = t;
        n = n -% 1u8;
    }
    ((a as u16) << 8u16) | ((b as u16) << 4u16) | (c as u16)
}

pub fn run_accum16() -> u16 {
    let mut acc: u16 = 0x1000u16;
    let step: u16 = C_STEP;
    let mut n: u8 = C_N;
    while n > 0u8 {
        acc = acc +% step;
        n = n -% 1u8;
    }
    acc
}
"#;
    let cyc_prog = aun_front::compile_str(0, cycle_src).expect("front");
    let cyc_out = aun_z80::compile_z80_with_options(
        &cyc_prog,
        &[],
        CompileOptions {
            code_origin: 0x0100,
            ram_base: 0x8000,
            ..CompileOptions::release()
        },
    )
    .expect("Z80 compile phi cycle tests");

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[cyc_out.code_origin as usize..cyc_out.code_origin as usize + cyc_out.resident_bin.len()]
        .copy_from_slice(&cyc_out.resident_bin);
    let g = |name: &str| -> usize {
        cyc_out.globals.iter().find(|g| g.name == name).unwrap().addr as usize
    };

    for n in 0u8..=5 {
        cpu.ram[g("C_A")] = 0x12;
        cpu.ram[g("C_B")] = 0xA7;
        cpu.ram[g("C_N")] = n;
        cpu.sp = 0x7FFF;
        cpu.write8(0xFFFF, 0x76);
        cpu.push16(0xFFFF);
        cpu.pc = cyc_out.symbols["run_swap2"];
        cpu.halted = false;
        while !cpu.halted {
            assert!(cpu.steps < 5_000, "Z80 timeout in run_swap2({n})");
            cpu.step(&mut hal);
        }
        let exp2 = if n % 2 == 0 { 0x12A7u16 } else { 0xA712u16 };
        assert_eq!(cpu.hl(), exp2, "run_swap2(n={n}) failed");

        cpu.ram[g("C_A")] = 1;
        cpu.ram[g("C_B")] = 2;
        cpu.ram[g("C_C")] = 3;
        cpu.ram[g("C_N")] = n;
        cpu.sp = 0x7FFF;
        cpu.push16(0xFFFF);
        cpu.pc = cyc_out.symbols["run_rot3"];
        cpu.halted = false;
        while !cpu.halted {
            assert!(cpu.steps < 5_000, "Z80 timeout in run_rot3({n})");
            cpu.step(&mut hal);
        }
        let exp3 = match n % 3 {
            0 => (1 << 8) | (2 << 4) | 3,
            1 => (2 << 8) | (3 << 4) | 1,
            _ => (3 << 8) | (1 << 4) | 2,
        };
        assert_eq!(cpu.hl(), exp3, "run_rot3(n={n}) failed");

        let step = 0x0123u16;
        cpu.ram[g("C_STEP")..g("C_STEP") + 2].copy_from_slice(&step.to_le_bytes());
        cpu.ram[g("C_N")] = n;
        cpu.sp = 0x7FFF;
        cpu.push16(0xFFFF);
        cpu.pc = cyc_out.symbols["run_accum16"];
        cpu.halted = false;
        while !cpu.halted {
            assert!(cpu.steps < 5_000, "Z80 timeout in run_accum16({n})");
            cpu.step(&mut hal);
        }
        assert_eq!(
            cpu.hl(),
            0x1000u16.wrapping_add(step.wrapping_mul(n as u16)),
            "run_accum16(n={n}) failed"
        );
    }
}

#[test]
fn z80_e2e_hud_mem_write_ldir_slice_osr_and_aligned256_store() {
    let src = r#"
        struct Hud {
            line: [u8; 44],
        }

        // Force G_HUD onto the next 256B page (0xC100 under default ram_base 0xC000)
        // to test non-zero high-byte folding (`ld h, 0xC1`).
        static mut PAD_BEFORE: [u8; 7] = [0u8; 7];
        #[align(256)]
        static mut G_HUD: Hud = Hud { line: [0u8; 44] };

        pub fn tvram_flush(dst: u16) {
            let col0: u16 = 2u16;
            for i in 0u8..44u8 {
                unsafe { mem_write_u8(dst +% col0 +% (i as u16), G_HUD.line[i as u16]) };
            }
        }

        pub fn put_str(col: u8, s: &const [u8]) {
            let mut c: u8 = col;
            let mut i: u16 = 0u16;
            while i < s.len() {
                G_HUD.line[c as u16] = s[i];
                c = c +% 1u8;
                i = i +% 1u16;
            }
        }

        pub fn put_str_for(col: u8, s: &const [u8]) {
            let mut c: u8 = col;
            for i in 0u16..s.len() {
                G_HUD.line[c as u16] = s[i];
                c = c +% 1u8;
            }
        }

        pub fn read_vram_loop(src: u16) {
            for i in 0u8..44u8 {
                G_HUD.line[i as u16] = unsafe { mem_read_u8(src +% (i as u16)) };
            }
        }

        pub fn fill_vram_loop(dst: u16) {
            for i in 0u8..20u8 {
                unsafe { mem_write_u8(dst +% (i as u16), 0x20u8) };
            }
        }

        pub fn run() -> u8 {
            PAD_BEFORE[0] = 0xAAu8;
            put_str(0u8, "SCORE");
            put_str_for(6u8, "0042");
            tvram_flush(0xD800u16);
            fill_vram_loop(0xDA00u16);
            PAD_BEFORE[0]
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front compile");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("compile_z80_with_options should succeed");

    let fn_asm = |label: &str| -> String {
        let mut inside = false;
        let mut lines = Vec::new();
        for line in out.asm_listing.lines() {
            let trimmed = line.trim();
            if trimmed == format!("{label}:") {
                inside = true;
            } else if inside && trimmed.ends_with(':') && !trimmed.starts_with(&format!("{label}_")) {
                break;
            }
            if inside {
                lines.push(line);
            }
        }
        // Follow a final jump into a tail shared with another function (`_tail<N>`).
        if let Some(tail) = lines.iter().rev().find(|l| !l.trim().is_empty()).and_then(|l| {
            let t = l.trim();
            t.strip_prefix("jr ").or_else(|| t.strip_prefix("jp ")).filter(|x| x.contains("_tail"))
        }) {
            let tail_lbl = format!("{tail}:");
            let mut in_tail = false;
            for line in out.asm_listing.lines() {
                if line.trim() == tail_lbl {
                    in_tail = true;
                } else if in_tail {
                    lines.push(line);
                    if line.trim() == "ret" {
                        break;
                    }
                }
            }
        }
        lines.join("\n")
    };

    let flush_asm = fn_asm("tvram_flush");
    assert!(
        flush_asm.contains("    ldir"),
        "tvram_flush should lower mem_write_u8 copy loop to ldir:\n{flush_asm}"
    );
    let read_asm = fn_asm("read_vram_loop");
    assert!(
        read_asm.contains("    ldir"),
        "read_vram_loop should lower mem_read_u8 copy loop to ldir:\n{read_asm}"
    );
    let fill_asm = fn_asm("fill_vram_loop");
    assert!(
        fill_asm.contains("    ldir"),
        "fill_vram_loop should lower mem_write_u8 fill loop (len=20) to overlapping ldir:\n{fill_asm}"
    );

    let hud_addr = out.globals.iter().find(|g| g.name == "G_HUD").unwrap().addr;
    assert_eq!(hud_addr & 0x00FF, 0, "G_HUD must be 256B-aligned: {hud_addr:#06x}");
    assert_eq!(hud_addr, 0xC100, "G_HUD expected at 0xC100 after PAD_BEFORE");

    for fname in ["put_str", "put_str_for"] {
        let asm = fn_asm(fname);
        assert!(
            asm.contains("ld h, 0xC1"),
            "{fname} should fold 256B-aligned G_HUD.line[c] store into `ld h, 0xC1`:\n{asm}"
        );
        assert!(
            !asm.contains("add hl, de"),
            "{fname} should not emit `add hl, de` for either slice OSR or 256B-aligned store:\n{asm}"
        );
        assert!(
            asm.contains("inc ix") && asm.contains("dec bc"),
            "{fname} should walk slice via OSR IX pointer + BC countdown:\n{asm}"
        );
    }

    // Check sdasz80 mode preserves relocatable `#__aun_ram` (does not hardcode fixed `ld h, #0xC1`).
    let (sdas, _ram_bytes, _max_stack) =
        compile_z80_sdasz80("hud_e2e", &prog, CompileOptions::release())
            .expect("compile_z80_sdasz80 should succeed");
    assert!(
        !sdas.contains("ld h, #0xC1"),
        "sdasz80 must not hardcode fixed 256B page high byte for relocatable __aun_ram:\n{sdas}"
    );
    assert!(
        sdas.contains("ld de, #(__aun_ram + 256)")
            && sdas.contains("ldir")
            && sdas.contains("inc ix"),
        "sdasz80 should still emit ldir and slice OSR `inc ix` while keeping #(__aun_ram + 256) relocatable:\n{sdas}"
    );

    // Execute on Z80 emulator and verify runtime output!
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.sp = 0xF000;
    cpu.write8(0xFFFF, 0x76);
    cpu.push16(0xFFFF);
    cpu.pc = out.symbols["run"];
    cpu.halted = false;
    while !cpu.halted {
        assert!(cpu.steps < 50_000, "Z80 step timeout in run");
        cpu.step(&mut hal);
    }
    assert_eq!(cpu.a, 0xAA);
    assert_eq!(&cpu.ram[0xD802..0xD807], b"SCORE");
    assert_eq!(cpu.ram[0xD807], 0);
    assert_eq!(&cpu.ram[0xD808..0xD80C], b"0042");
    assert_eq!(&cpu.ram[0xD80C..0xD82E], &[0u8; 34]);
    assert_eq!(&cpu.ram[0xDA00..0xDA14], &[0x20u8; 20]);

    // Also test read_vram_loop(0xD900) copies 44 bytes into G_HUD.line
    let pattern: Vec<u8> = (0u8..44u8).map(|i| i ^ 0x5A).collect();
    cpu.ram[0xD900..0xD92C].copy_from_slice(&pattern);
    cpu.sp = 0xF000;
    cpu.push16(0xFFFF);
    cpu.set_hl(0xD900);
    cpu.pc = out.symbols["read_vram_loop"];
    cpu.halted = false;
    while !cpu.halted {
        assert!(cpu.steps < 50_000, "Z80 step timeout in read_vram_loop");
        cpu.step(&mut hal);
    }
    assert_eq!(&cpu.ram[hud_addr as usize..hud_addr as usize + 44], &pattern[..]);
}

#[test]
fn z80_e2e_issue39_main_event_loop_retains_cold_outlining() {
    // Standalone `main() { loop { ... } }` event loops call every scene/menu handler in the
    // binary; transitive `loop_hot` must NOT suppress cold outlining across those handlers, while
    // running inside Z80 emulation with exact semantics.
    let src = r#"
        extern "asm" {
            fn _hw_sync(tick: u8 in A) clobbers(A, B, C, D, E, H, L, F);
        }

        static mut ACC: u16 = 0u16;
        static mut DONE: u8 = 0u8;
        static mut SX: u16 = 10u16;
        static mut SY: u16 = 20u16;
        static mut SZ: u16 = 30u16;

        pub fn scene_cold_a(x: u16, y: u16, z: u16) {
            ACC = ACC + (x ^ 0x13u16) + (y ^ 0x29u16) + (z ^ 0x37u16) + 7u16;
        }

        pub fn scene_cold_b(x: u16, y: u16, z: u16) {
            ACC = ACC + (x ^ 0x13u16) + (y ^ 0x29u16) + (z ^ 0x37u16) + 9u16;
        }

        pub fn scene_cold_c(x: u16, y: u16, z: u16) {
            ACC = ACC + (x ^ 0x13u16) + (y ^ 0x29u16) + (z ^ 0x37u16) + 11u16;
        }

        pub fn main() -> u16 {
            let mut phase: u8 = 0u8;
            loop {
                _hw_sync(phase);
                if phase == 0u8 {
                    scene_cold_a(SX, SY, SZ);
                } else if phase == 1u8 {
                    scene_cold_b(SX, SY, SZ);
                } else if phase == 2u8 {
                    scene_cold_c(SX, SY, SZ);
                } else {
                    DONE = 1u8;
                    break;
                }
                phase = phase + 1u8;
            }
            ACC
        }
    "#;
    let ext_s = r#"
        .area _CODE
        .globl _hw_sync
    _hw_sync:
        ret
    "#;
    let prog = aun_front::compile_str(0, src).expect("front");

    let (sdas_txt, _, _) =
        aun_z80::compile_z80_sdasz80("issue39", &prog, CompileOptions::release())
            .expect("sdasz80");
    assert!(
        sdas_txt.contains("__aun_out_"),
        "cold handlers called from main() event loop must still emit `__aun_out_*` helpers:\n{sdas_txt}"
    );

    let ext = vec![aun_z80::ExternalAsm {
        name: "sync.s".to_string(),
        source: ext_s.to_string(),
        owner_state: None,
        is_startup: false,
    }];
    let out = aun_z80::compile_z80_with_external_asms(&prog, &ext, CompileOptions::release())
        .expect("bin");
    assert!(
        out.asm_listing.contains("__aun_out_"),
        "bin mode must also emit `__aun_out_*` helpers under main() event loop:\n{}",
        out.asm_listing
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
        assert!(cpu.steps < 50_000, "Z80 timeout on #39");
        cpu.step(&mut hal);
    }
    // (10^0x13) + (20^0x29) + (30^0x37) = 25 + 61 + 41 = 127
    // phase 0: 127 + 7 = 134; phase 1: 127 + 9 = 136; phase 2: 127 + 11 = 138 => total 408
    assert_eq!(cpu.sp, 0xF000);
    assert_eq!(cpu.hl(), 408);
}

#[test]
fn z80_e2e_issue40_phi_inlining_and_small_array_u8_mul() {
    // 33-byte struct matching `[Ball; 3]` (`3 * 33 = 99 <= 255`):
    // 2 + 2 + 1 + 1 + 1 + 26 = 33 bytes
    let src = r#"
        struct Struct33 {
            x: i16,
            y: i16,
            vx: i8,
            vy: i8,
            active: u8,
            pad: [u8; 26],
        }

        static mut ITEMS: [Struct33; 3] = [
            Struct33 { x: -5i16, y: 10i16, vx: 2i8, vy: 0i8, active: 1u8, pad: [1u8; 26] },
            Struct33 { x: 40i16, y: 250i16, vx: 0i8, vy: 3i8, active: 1u8, pad: [2u8; 26] },
            Struct33 { x: 15i16, y: 20i16, vx: 4i8, vy: 5i8, active: 0u8, pad: [3u8; 26] },
        ];

        // Multi-caller hot helper with if/else + &&/|| branches (Phi nodes in SSA).
        fn clamp_u8(v: i16) -> u8 {
            if v < 0i16 {
                0u8
            } else if v > 200i16 {
                200u8
            } else {
                v as u8
            }
        }

        fn is_moving(b: &Struct33) -> bool {
            b.active != 0u8 && (b.vx > 1i8 || b.vy > 1i8)
        }

        pub fn cold_helper_probe(v: i16) -> u8 {
            clamp_u8(v)
        }

        pub fn cold_moving_probe(idx: u8) -> u8 {
            if is_moving(&ITEMS[idx]) { 1u8 } else { 0u8 }
        }

        fn step_one(bi: u8) -> u16 {
            let cx: u8 = clamp_u8(ITEMS[bi].x);
            let cy: u8 = clamp_u8(ITEMS[bi].y);
            let mut bonus: u16 = 0u16;
            if is_moving(&ITEMS[bi]) {
                bonus = 7u16;
            }
            let total: u16 = (cx as u16) +% (cy as u16) +% (ITEMS[bi].pad[3] as u16) +% bonus;
            total
        }

        pub fn main() -> u16 {
            let mut sum: u16 = 0u16;
            let mut i: u8 = 0u8;
            while i < 3u8 {
                sum = sum +% step_one(i);
                i = i +% 1u8;
            }
            sum
        }
    "#;

    let prog = aun_front::compile_str(0, src).expect("front");

    let (sdas_txt, _, _) =
        compile_z80_sdasz80("issue40", &prog, CompileOptions::release()).expect("sdasz80");
    assert!(
        !sdas_txt.contains("call __aun_mul_hl_33") && !sdas_txt.contains("call __aun_mul_a_33"),
        "release sdasz80 must not emit call __aun_mul_hl_33 / __aun_mul_a_33:\n{sdas_txt}"
    );
    assert!(
        !sdas_txt.contains("__aun_mul_hl_33:") && !sdas_txt.contains("__aun_mul_a_33:"),
        "release sdasz80 must not define unused __aun_mul_*_33 helper:\n{sdas_txt}"
    );

    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("release bin");
    assert!(
        !out.asm_listing.contains("call __aun_mul_hl_33")
            && !out.asm_listing.contains("call __aun_mul_a_33"),
        "release bin must not emit call __aun_mul_hl_33 / __aun_mul_a_33:\n{}",
        out.asm_listing
    );
    assert!(
        !out.asm_listing.contains("call step_one"),
        "single-caller hot loop helper step_one must be inlined:\n{}",
        out.asm_listing
    );
    // Extract main() body before next top-level label to confirm clamp_u8/is_moving inlined into hot loop.
    let main_pos = out
        .asm_listing
        .find("\nmain:\n")
        .expect("main label in listing");
    let main_tail = &out.asm_listing[main_pos + 1..];
    let main_end = main_tail
        .find("\ncold_")
        .unwrap_or(main_tail.len());
    let main_asm = &main_tail[..main_end];
    assert!(
        !main_asm.contains("call clamp_u8") && !main_asm.contains("call is_moving"),
        "hot Phi-bearing helpers clamp_u8 and is_moving must inline into main loop:\n{main_asm}"
    );

    // Run both Release and Debug binaries in Z80 emulator and verify exact checksum:
    // bi=0: clamp(-5)=0, clamp(10)=10, pad[3]=1, active=1 && vx=2>1 => bonus=7 => 18
    // bi=1: clamp(40)=40, clamp(250)=200, pad[3]=2, active=1 && vy=3>1 => bonus=7 => 249
    // bi=2: clamp(15)=15, clamp(20)=20, pad[3]=3, active=0 => bonus=0 => 38
    // total = 18 + 249 + 38 = 305
    for (mode_name, opts) in [
        ("release", CompileOptions::release()),
        ("debug", CompileOptions::debug()),
    ] {
        let bin_out = aun_z80::compile_z80_with_options(&prog, &[], opts).expect(mode_name);
        let mut cpu = Z80::new();
        let mut hal = MockHal::default();
        cpu.ram[bin_out.code_origin as usize..bin_out.code_origin as usize + bin_out.resident_bin.len()]
            .copy_from_slice(&bin_out.resident_bin);
        cpu.sp = 0xF000;
        cpu.write8(0xFFFF, 0x76);
        cpu.push16(0xFFFF);
        cpu.pc = bin_out.code_origin;
        cpu.halted = false;
        while !cpu.halted {
            assert!(cpu.steps < 50_000, "Z80 timeout on #40 ({mode_name})");
            cpu.step(&mut hal);
        }
        assert_eq!(cpu.sp, 0xF000, "SP mismatch ({mode_name})");
        assert_eq!(cpu.hl(), 305, "checksum mismatch ({mode_name})");
    }
}

#[test]
fn z80_e2e_issue41_slice_copy_loop_no_dead_len_and_reg_osr() {
    let src = r#"
        pub fn read_at(a: u16, s: &const [u8], idx: u16) -> u8 {
            s[idx] +% (a as u8)
        }

        pub fn put_str(col: u8, s: &const [u8]) -> u8 {
            let mut c: u8 = col;
            let mut i: u16 = 0u16;
            while i < s.len() && c < 44u8 {
                let ch: u8 = s[i];
                if ch == 0u8 {
                    return c;
                }
                unsafe { mem_write_u8(0xF100u16 +% (c as u16), ch) };
                c = c +% 1u8;
                i = i +% 1u16;
            }
            c
        }

        pub fn main() -> u16 {
            let r1: u8 = put_str(2u8, b"HELLO");
            let r2: u8 = put_str(10u8, b"AB\x00XYZ");
            let r3: u8 = put_str(40u8, b"0123456789");
            let r4: u8 = put_str(44u8, b"SKIP");
            let v1: u8 = read_at(1u16, b"WXYZ", 2u16);
            let v2: u8 = read_at(2u16, b"PQRS", 1u16);
            (r1 as u16) +% ((r2 as u16) << 4) +% (r3 as u16) +% (r4 as u16) +% (v1 as u16) +% (v2 as u16)
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front");
    let out =
        aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release()).expect("z80");
    let asm = &out.asm_listing;

    let fn_slice = |name: &str| -> &str {
        let needle = format!("{name}:\n");
        let start = if asm.starts_with(&needle) {
            0
        } else {
            asm.find(&format!("\n{needle}"))
                .map(|p| p + 1)
                .unwrap_or_else(|| panic!("missing function label `{name}:` in:\n{asm}"))
        };
        let rest = &asm[start + needle.len()..];
        let end = rest
            .lines()
            .scan(start + needle.len(), |off, line| {
                let cur = *off;
                *off += line.len() + 1;
                Some((cur, line))
            })
            .find(|(_, line)| {
                !line.is_empty()
                    && !line.starts_with(' ')
                    && !line.starts_with('.')
                    && !line.starts_with(';')
                    && !line.starts_with(&format!("{name}_"))
                    && line.ends_with(':')
            })
            .map(|(cur, _)| cur)
            .unwrap_or(asm.len());
        &asm[start..end]
    };

    let read_at_asm = fn_slice("read_at");
    assert!(
        !read_at_asm.contains("ld d, h")
            && !read_at_asm.contains("ld e, l")
            && !read_at_asm.contains("(ix+8)"),
        "read_at must not reload/copy dead slice .len in release mode:\n{read_at_asm}"
    );

    let put_str_asm = fn_slice("put_str");
    let loop_start = put_str_asm
        .find("ld a, (hl)")
        .unwrap_or_else(|| panic!("expected walking-pointer OSR `ld a, (hl)` in put_str:\n{put_str_asm}"));
    let loop_end = put_str_asm[loop_start..]
        .find("djnz")
        .map(|o| loop_start + o + 4)
        .unwrap_or_else(|| panic!("expected `djnz` countdown in put_str:\n{put_str_asm}"));
    let loop_body = &put_str_asm[loop_start..loop_end];
    assert!(
        loop_body.contains("or a")
            && loop_body.contains("ld (de), a")
            && loop_body.contains("inc hl")
            && loop_body.contains("inc e"),
        "expected tight walking-pointer loop in put_str:\n{loop_body}"
    );
    assert!(
        !loop_body.contains("__aun_ram")
            && !loop_body.contains("ex de, hl")
            && !loop_body.contains("add hl, de"),
        "hot copy loop body must not reload fat-ptr len or spill to __aun_ram:\n{loop_body}"
    );

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    // Sentinel values in VRAM around write ranges to catch overruns.
    for addr in 0xF100u16..=0xF135u16 {
        cpu.ram[addr as usize] = 0xAA;
    }
    cpu.sp = 0xF000;
    cpu.write8(0xFFFF, 0x76);
    cpu.push16(0xFFFF);
    cpu.pc = out.code_origin;
    cpu.halted = false;
    while !cpu.halted {
        assert!(cpu.steps < 50_000, "Z80 timeout on #41");
        cpu.step(&mut hal);
    }

    assert_eq!(cpu.sp, 0xF000);
    // r1 = 7, r2 = 12, r3 = 44, r4 = 44, v1 = b'Y' + 1 = 90, v2 = b'Q' + 2 = 83
    // -> 7 + (12 << 4) + 44 + 44 + 90 + 83 = 7 + 192 + 44 + 44 + 90 + 83 = 460
    assert_eq!(
        cpu.hl(),
        460,
        "mismatch: hl={}, vram_02={:?}, vram_0a={:?}, vram_28={:?}\nput_str:\n{put_str_asm}\nread_at:\n{read_at_asm}",
        cpu.hl(),
        &cpu.ram[0xF102..0xF108],
        &cpu.ram[0xF10A..0xF10E],
        &cpu.ram[0xF128..0xF12E],
    );
    assert_eq!(&cpu.ram[0xF102..0xF107], b"HELLO");
    assert_eq!(cpu.ram[0xF107], 0xAA);
    assert_eq!(&cpu.ram[0xF10A..0xF10C], b"AB");
    assert_eq!(cpu.ram[0xF10C], 0xAA);
    assert_eq!(&cpu.ram[0xF128..0xF12C], b"0123");
    assert_eq!(cpu.ram[0xF12C], 0xAA);
}

#[test]
fn z80_e2e_issue42_u8_rot_shifts_u16_bitpack_and_ldir_memset() {
    let src = r#"
        struct PackInput {
            f0: u8,
            f1: u8,
            f2: u8,
            f3: u8,
            f4: u8,
            f5: u8,
            f6: u8,
            f7: u8,
        }

        static mut INPUT: PackInput = PackInput {
            f0: 0u8,
            f1: 0u8,
            f2: 0u8,
            f3: 0u8,
            f4: 0u8,
            f5: 0u8,
            f6: 0u8,
            f7: 0u8,
        };
        static mut GUARD_PRE: u8 = 0xAAu8;
        static mut BUF44: [u8; 44] = [0u8; 44];
        static mut GUARD_POST: u8 = 0x55u8;
        static mut BUF8: [u8; 8] = [0u8; 8];
        static mut SHIFT_OUT: [u8; 9] = [0u8; 9];

        pub fn run_u8_shifts(u: u8, s: i8) {
            SHIFT_OUT[0] = u << 5;
            SHIFT_OUT[1] = u << 6;
            SHIFT_OUT[2] = u << 7;
            SHIFT_OUT[3] = u >> 5;
            SHIFT_OUT[4] = u >> 6;
            SHIFT_OUT[5] = u >> 7;
            SHIFT_OUT[6] = (s >> 5) as u8;
            SHIFT_OUT[7] = (s >> 6) as u8;
            SHIFT_OUT[8] = (s >> 7) as u8;
        }

        pub fn pack_u16_key(p: &PackInput) -> u16 {
            ((p.f0 as u16))
                | (((p.f1 & 0x07u8) as u16) << 2)
                | ((p.f2 as u16) << 5)
                | ((p.f3 as u16) << 6)
                | ((p.f4 as u16) << 7)
                | ((p.f5 as u16) << 8)
                | ((p.f6 as u16) << 12)
                | ((p.f7 as u16) << 15)
        }

        pub fn fill_buffers(v44: u8, v8: u8) {
            let mut i: u8 = 0u8;
            while i < 44u8 {
                BUF44[i] = v44;
                i = i +% 1u8;
            }
            let mut j: u8 = 0u8;
            while j < 8u8 {
                BUF8[j] = v8;
                j = j +% 1u8;
            }
        }

        pub fn main() -> u16 {
            // Test edge values for u8 << 5..7, u8 >> 5..7, and i8 >> 5..7
            let vals: [u8; 6] = [0x00u8, 0xFFu8, 0xA5u8, 0x81u8, 0x5Au8, 0x01u8];
            let mut idx: u8 = 0u8;
            while idx < 6u8 {
                let v = vals[idx];
                let sv = v as i8;
                run_u8_shifts(v, sv);
                if SHIFT_OUT[0] != (v << 5)
                    || SHIFT_OUT[1] != (v << 6)
                    || SHIFT_OUT[2] != (v << 7)
                    || SHIFT_OUT[3] != (v >> 5)
                    || SHIFT_OUT[4] != (v >> 6)
                    || SHIFT_OUT[5] != (v >> 7)
                    || SHIFT_OUT[6] != ((sv >> 5) as u8)
                    || SHIFT_OUT[7] != ((sv >> 6) as u8)
                    || SHIFT_OUT[8] != ((sv >> 7) as u8)
                {
                    return 0xEE00u16 +% (idx as u16);
                }
                idx = idx +% 1u8;
            }

            // Test 44-byte LDIR memset and 8-byte short memset without buffer overrun
            fill_buffers(0x3Cu8, 0x7Eu8);
            if GUARD_PRE != 0xAAu8 || GUARD_POST != 0x55u8 {
                return 0xEE10u16;
            }
            let mut k: u8 = 0u8;
            while k < 44u8 {
                if BUF44[k] != 0x3Cu8 {
                    return 0xEE20u16 +% (k as u16);
                }
                k = k +% 1u8;
            }
            let mut m: u8 = 0u8;
            while m < 8u8 {
                if BUF8[m] != 0x7Eu8 {
                    return 0xEE30u16 +% (m as u16);
                }
                m = m +% 1u8;
            }

            // Test bit-packed u16 key across edge inputs
            INPUT.f0 = 0x03u8;
            INPUT.f1 = 0x05u8; // (0x05 & 7) << 2 = 0x0014
            INPUT.f2 = 0x02u8; // << 5 = 0x0040
            INPUT.f3 = 0x03u8; // << 6 = 0x00C0
            INPUT.f4 = 0x05u8; // << 7 = 0x0280
            INPUT.f5 = 0x0Au8; // << 8 = 0x0A00
            INPUT.f6 = 0x06u8; // << 12 = 0x6000
            INPUT.f7 = 0x01u8; // << 15 = 0x8000
            // 0x0003 | 0x0014 | 0x0040 | 0x00C0 | 0x0280 | 0x0A00 | 0x6000 | 0x8000 = 0xEAD7
            let p1 = pack_u16_key(&INPUT);
            if p1 != 0xEAD7u16 {
                return p1;
            }

            INPUT.f0 = 0x00u8;
            INPUT.f1 = 0xFFu8; // &7 << 2 = 0x001C
            INPUT.f2 = 0xA5u8; // << 5 = 0x14A0
            INPUT.f3 = 0x81u8; // << 6 = 0x2040
            INPUT.f4 = 0xFFu8; // << 7 = 0x7F80
            INPUT.f5 = 0x01u8; // << 8 = 0x0100
            INPUT.f6 = 0x02u8; // << 12 = 0x2000
            INPUT.f7 = 0x00u8;
            // 0x001C | 0x14A0 | 0x2040 | 0x7F80 | 0x0100 | 0x2000 = 0x7FFC
            pack_u16_key(&INPUT)
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("compile_z80_with_options");

    let fn_asm = |label: &str| -> String {
        let mut inside = false;
        let mut lines = Vec::new();
        for line in out.asm_listing.lines() {
            let trimmed = line.trim();
            if trimmed == format!("{label}:") {
                inside = true;
            } else if inside && trimmed.ends_with(':') && !trimmed.starts_with(&format!("{label}_")) {
                break;
            }
            if inside {
                lines.push(line);
            }
        }
        lines.join("\n")
    };

    let sh_asm = fn_asm("run_u8_shifts");
    assert!(
        sh_asm.contains("rrca") && sh_asm.contains("rlca"),
        "run_u8_shifts must use rrca/rlca for u8 << 5..7 and >> 5..7:\n{sh_asm}"
    );
    assert!(
        sh_asm.contains("sra a"),
        "run_u8_shifts must preserve exact sra a for signed i8 >> 5..7:\n{sh_asm}"
    );

    let fill_asm = fn_asm("fill_buffers");
    assert!(
        fill_asm.contains("    ldir"),
        "fill_buffers must lower 44-byte memset to overlapping ldir:\n{fill_asm}"
    );
    assert!(
        fill_asm.contains("djnz fill_buffers_memset_"),
        "fill_buffers must preserve djnz for 8-byte short memset:\n{fill_asm}"
    );

    let pack_asm = fn_asm("pack_u16_key");
    let pack_body = pack_asm
        .split_once("pop ix")
        .map(|(_, rest)| rest)
        .unwrap_or(&pack_asm);
    assert!(
        !pack_body.contains("push hl") && !pack_body.contains("pop hl"),
        "pack_u16_key must not emit push hl / pop hl across bit-pack chain:\n{pack_asm}"
    );
    assert!(
        pack_body.contains("ex de, hl")
            && (pack_body.contains("or e") || pack_body.contains("or l"))
            && (pack_body.contains("or d") || pack_body.contains("or h"))
            && !pack_body.contains("__aun_ram"),
        "pack_u16_key should use DE/HL half-word ORs without __aun_ram:\n{pack_asm}"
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
        assert!(cpu.steps < 100_000, "Z80 timeout on #42");
        cpu.step(&mut hal);
    }
    assert_eq!(cpu.sp, 0xF000);
    assert_eq!(cpu.hl(), 0x7FFC);

    // Explicitly verify every shift result in SHIFT_OUT for the last iteration (v = 0x01, s = 1)
    let out_addr = out.globals.iter().find(|g| g.name == "SHIFT_OUT").unwrap().addr;
    assert_eq!(cpu.read8(out_addr), 0x01u8 << 5);
    assert_eq!(cpu.read8(out_addr + 1), 0x01u8 << 6);
    assert_eq!(cpu.read8(out_addr + 2), 0x01u8 << 7);
    assert_eq!(cpu.read8(out_addr + 3), 0x01u8 >> 5);
    assert_eq!(cpu.read8(out_addr + 4), 0x01u8 >> 6);
    assert_eq!(cpu.read8(out_addr + 5), 0x01u8 >> 7);

    // Explicitly verify all 44 bytes of BUF44 and the pre/post guard bytes in emulator RAM
    let guard_pre = out.globals.iter().find(|g| g.name == "GUARD_PRE").unwrap().addr;
    let buf44 = out.globals.iter().find(|g| g.name == "BUF44").unwrap().addr;
    let guard_post = out.globals.iter().find(|g| g.name == "GUARD_POST").unwrap().addr;
    assert_eq!(cpu.read8(guard_pre), 0xAA);
    for i in 0..44u16 {
        assert_eq!(cpu.read8(buf44 + i), 0x3C, "BUF44[{i}] mismatch");
    }
    assert_eq!(cpu.read8(guard_post), 0x55);
}

#[test]
fn z80_e2e_issue43_signed_cmp_fallthrough_high_byte_spills_and_scan() {
    let src = r#"
        struct Ball {
            pad0: u8,
            active: u8,
            x: i16,
            vx: i16,
            ticks: u8,
            last_idx: u8,
        }

        static mut BALLS: [Ball; 6] = [
            Ball { pad0: 0u8, active: 0u8, x: 0i16, vx: 0i16, ticks: 0u8, last_idx: 0u8 }; 6
        ];

        struct Node {
            f0: u16,
            f1: u16,
        }

        pub fn branch_masks(x: i16, y: i16) -> u16 {
            let mut m: u16 = 0u16;
            if x < y { m = m | 0x0001u16; }
            if x <= y { m = m | 0x0002u16; }
            if x > y { m = m | 0x0004u16; }
            if x >= y { m = m | 0x0008u16; }
            if x < 0x0400i16 { m = m | 0x0010u16; }
            if x >= 0x0400i16 { m = m | 0x0020u16; }
            if x <= 0x03FFi16 { m = m | 0x0040u16; }
            if x > 0x03FFi16 { m = m | 0x0080u16; }
            if x < -1024i16 { m = m | 0x0100u16; }
            if x >= -1024i16 { m = m | 0x0200u16; }
            if x <= -1025i16 { m = m | 0x0400u16; }
            if x > -1025i16 { m = m | 0x0800u16; }
            if x <= 0x0400i16 { m = m | 0x1000u16; }
            if x > 0x0400i16 { m = m | 0x2000u16; }
            if x < 0i16 { m = m | 0x4000u16; }
            if x >= -1i16 { m = m | 0x8000u16; }
            m
        }

        pub fn bool_masks(x: i16, y: i16) -> u16 {
            let c0: bool = x < y;
            let c1: bool = x <= y;
            let c2: bool = x > y;
            let c3: bool = x >= y;
            let c4: bool = x < 0x0400i16;
            let c5: bool = x >= 0x0400i16;
            let c6: bool = x <= 0x03FFi16;
            let c7: bool = x > 0x03FFi16;
            let c8: bool = x < -1024i16;
            let c9: bool = x >= -1024i16;
            let c10: bool = x <= -1025i16;
            let c11: bool = x > -1025i16;
            let c12: bool = x <= 0x0400i16;
            let c13: bool = x > 0x0400i16;
            let c14: bool = x < 0i16;
            let c15: bool = x >= -1i16;
            (c0 as u16)
                | ((c1 as u16) << 1)
                | ((c2 as u16) << 2)
                | ((c3 as u16) << 3)
                | ((c4 as u16) << 4)
                | ((c5 as u16) << 5)
                | ((c6 as u16) << 6)
                | ((c7 as u16) << 7)
                | ((c8 as u16) << 8)
                | ((c9 as u16) << 9)
                | ((c10 as u16) << 10)
                | ((c11 as u16) << 11)
                | ((c12 as u16) << 12)
                | ((c13 as u16) << 13)
                | ((c14 as u16) << 14)
                | ((c15 as u16) << 15)
        }

        pub fn ref_masks(n: &mut Node, delta: i16) -> u16 {
            let v: u16 = n.f0 +% n.f1;
            let s1: u16 = n.f0 >> 1;
            n.f1 = v +% (delta as u16);
            s1 +% n.f1
        }

        pub fn step_balls() {
            for k in 0u8..6u8 {
                let ki: u16 = k as u16;
                if BALLS[ki].active != 0u8 {
                    let next_x: i16 = BALLS[ki].x +% BALLS[ki].vx;
                    if next_x < -1024i16 || next_x >= 0x0400i16 {
                        BALLS[ki].vx = 0i16 -% BALLS[ki].vx;
                    } else {
                        BALLS[ki].x = next_x;
                    }
                    BALLS[ki].ticks = BALLS[ki].ticks +% 1u8;
                    BALLS[ki].last_idx = k;
                }
            }
        }

        pub fn verify_signed_cmps() -> u16 {
            let xs: [i16; 10] = [
                (-32767i16 -% 1i16), -1025i16, -1024i16, -1023i16, -1i16,
                0i16, 1023i16, 1024i16, 1025i16, 32767i16,
            ];
            let ys: [i16; 7] = [
                (-32767i16 -% 1i16), -30000i16, -1024i16, -1i16, 0i16, 1024i16, 32767i16,
            ];
            let mut errs: u16 = 0u16;
            for i in 0u8..10u8 {
                let x: i16 = xs[i as u16];
                for j in 0u8..7u8 {
                    let y: i16 = ys[j as u16];
                    let bm: u16 = branch_masks(x, y);
                    let lm: u16 = bool_masks(x, y);
                    if bm != lm {
                        errs = errs +% 1u16;
                    }
                    // Verify exact partitioning invariants:
                    if ((bm & 0x0010u16) ^ ((bm & 0x0020u16) >> 1)) != 0x0010u16 { errs = errs +% 1u16; }
                    if ((bm & 0x0040u16) ^ ((bm & 0x0080u16) >> 1)) != 0x0040u16 { errs = errs +% 1u16; }
                    if ((bm & 0x0100u16) ^ ((bm & 0x0200u16) >> 1)) != 0x0100u16 { errs = errs +% 1u16; }
                    if ((bm & 0x0400u16) ^ ((bm & 0x0800u16) >> 1)) != 0x0400u16 { errs = errs +% 1u16; }
                    if ((bm & 0x1000u16) ^ ((bm & 0x2000u16) >> 1)) != 0x1000u16 { errs = errs +% 1u16; }
                    // Verify 0x0400 <= vs < consistency (< 1024 == <= 1023, and 1025 fails <= 0x0400)
                    if (bm & 0x0010u16) != ((bm & 0x0040u16) >> 2) { errs = errs +% 1u16; }
                    if (bm & 0x0100u16) != ((bm & 0x0400u16) >> 2) { errs = errs +% 1u16; }
                }
            }
            // Also spot-check exact bitmasks on edge inputs via runtime reference
            if branch_masks(1024i16, (-32767i16 -% 1i16)) != 0x9AACu16 { errs = errs +% 100u16; }
            if branch_masks(1025i16, 1025i16) != 0xAAAAu16 { errs = errs +% 1000u16; }
            if branch_masks(1023i16, 1024i16) != 0x9A53u16 { errs = errs +% 10000u16; }
            errs
        }

        pub fn main() -> u16 {
            let cmp_errs: u16 = verify_signed_cmps();
            if cmp_errs != 0u16 {
                return cmp_errs;
            }
            // Specific boundary sanity check for overflow + aligned constants:
            if !(branch_masks((-32767i16 -% 1i16), 30000i16) == 0x5553u16) {
                return 0xEE01u16;
            }
            if !(branch_masks(32767i16, -30000i16) == 0xAAACu16) {
                return 0xEE02u16;
            }
            if !(branch_masks(-1025i16, -1024i16) == 0x5553u16) {
                return 0xEE03u16;
            }
            if !(branch_masks(-1024i16, -1024i16) == 0x5A5Au16) {
                return 0xEE04u16;
            }

            let mut nd: Node = Node { f0: 20u16, f1: 7u16 };
            let r_sum: u16 = ref_masks(&mut nd, -3i16);
            // s1 = 10, n.f1 = 27 - 3 = 24, r_sum = 34
            if r_sum != 34u16 || nd.f1 != 24u16 {
                return 0xEE05u16;
            }

            // Initialize active balls at index 0, 2, 5; indices 1, 3, 4 remain inactive.
            BALLS[0].active = 1u8;
            BALLS[0].x = 1020i16;
            BALLS[0].vx = 5i16;   // bounces at >= 0x0400 (1025 >= 1024)
            BALLS[2].active = 1u8;
            BALLS[2].x = -1020i16;
            BALLS[2].vx = -4i16;  // hits -1024 (>= -1024): moves to -1024
            BALLS[5].active = 1u8;
            BALLS[5].x = -1024i16;
            BALLS[5].vx = -1i16;  // bounces at < -1024 (-1025 < -1024)

            step_balls();

            if BALLS[0].vx != -5i16 || BALLS[0].x != 1020i16 || BALLS[0].ticks != 1u8 || BALLS[0].last_idx != 0u8 {
                return 0xEE06u16;
            }
            if BALLS[1].ticks != 0u8 || BALLS[3].ticks != 0u8 || BALLS[4].ticks != 0u8 {
                return 0xEE07u16;
            }
            if BALLS[2].x != -1024i16 || BALLS[2].vx != -4i16 || BALLS[2].ticks != 1u8 || BALLS[2].last_idx != 2u8 {
                return 0xEE08u16;
            }
            if BALLS[5].vx != 1i16 || BALLS[5].x != -1024i16 || BALLS[5].ticks != 1u8 || BALLS[5].last_idx != 5u8 {
                return 0xEE09u16;
            }
            0x4343u16
        }
    "#;

    let prog = aun_front::compile_str(0, src).expect("front");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("compile_z80");

    assert!(
        out.asm_listing.contains("_cmp_ovf_") || out.asm_listing.contains("__aun_cmp_s16"),
        "expected out-of-line _cmp_ovf_ stubs or cold __aun_cmp_s16 helper in listing:\n{}",
        out.asm_listing
    );
    assert!(
        out.asm_listing.contains("ld a, (hl)") && out.asm_listing.contains("djnz "),
        "expected HL + djnz scan loop lowering for step_balls:\n{}",
        out.asm_listing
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
        assert!(cpu.steps < 500_000, "Z80 timeout on #43");
        cpu.step(&mut hal);
    }
    assert_eq!(cpu.sp, 0xF000);
    assert_eq!(
        cpu.hl(),
        0x4343,
        "unexpected result 0x{:04X} (err code or checksum mismatch)",
        cpu.hl()
    );
}

#[test]
fn z80_e2e_issue48_countdown_early_exit_iv_rewrite() {
    let src = r#"
        struct Slot { active: u8, val: u8 }
        static mut SLOTS3: [Slot; 3] = [Slot { active: 0u8, val: 0u8 }; 3];
        static mut GUARD3: [u8; 4] = [0xA5u8; 4];
        static mut FOUND: u8 = 0xFFu8;

        static mut SLOTS6: [Slot; 6] = [Slot { active: 0u8, val: 0u8 }; 6];
        static mut CAPS: [u8; 4] = [0u8; 4];
        static mut CAPS_OUT: [u8; 4] = [0u8; 4];
        static mut CAPS_GUARD: [u8; 4] = [0x5Au8; 4];

        pub fn find_return(v: u8) {
            for i in 0u8..3u8 {
                let ii: u16 = i as u16;
                if SLOTS3[ii].active == 0u8 {
                    SLOTS3[ii].active = 1u8;
                    SLOTS3[ii].val = v;
                    FOUND = i;
                    return;
                }
            }
        }

        pub fn find_break() -> u8 {
            let mut found: u8 = 0xFFu8;
            for i in 0u8..6u8 {
                let ii: u16 = i as u16;
                if SLOTS6[ii].active == 0u8 {
                    found = i;
                    break;
                }
            }
            found
        }

        pub fn collect_capsule() {
            for i in 0u8..4u8 {
                let ii: u16 = i as u16;
                if CAPS[ii] == 0u8 {
                    CAPS[ii] = 1u8;
                    CAPS_OUT[ii] = i +% 10u8;
                    break;
                }
            }
        }

        pub fn find_u16_return(n: u16, want: u16) -> u16 {
            for i in 0u16..n {
                if i == want {
                    return i;
                }
            }
            0xFFFFu16
        }

        pub fn find_u16_break(n: u16, want: u16) -> u16 {
            let mut out: u16 = 0xFFFFu16;
            for i in 0u16..n {
                if i == want {
                    out = i +% 100u16;
                    break;
                }
            }
            out
        }

        pub fn reuse_iv_after_break(stop: u8) -> u8 {
            let mut i: u8 = 0u8;
            while i < 3u8 {
                if i == stop {
                    break;
                }
                i = i +% 1u8;
            }
            while i < 5u8 {
                i = i +% 1u8;
            }
            i
        }

        pub fn main() -> u16 {
            // 1. Sequential find_return: fills slots 0, 1, 2 in order without touching GUARD3.
            find_return(0x11u8);
            if FOUND != 0u8 || SLOTS3[0].active != 1u8 || SLOTS3[0].val != 0x11u8 || SLOTS3[1].active != 0u8 {
                return 0xEE01u16;
            }
            find_return(0x22u8);
            if FOUND != 1u8 || SLOTS3[1].active != 1u8 || SLOTS3[1].val != 0x22u8 || SLOTS3[2].active != 0u8 {
                return 0xEE02u16;
            }
            find_return(0x33u8);
            if FOUND != 2u8 || SLOTS3[2].active != 1u8 || SLOTS3[2].val != 0x33u8 {
                return 0xEE03u16;
            }
            FOUND = 0xFFu8;
            find_return(0x44u8);
            if FOUND != 0xFFu8 || GUARD3[0] != 0xA5u8 || GUARD3[3] != 0xA5u8 {
                return 0xEE04u16;
            }

            // 2. find_break: returns first free index 0..5 or 0xFF.
            if find_break() != 0u8 { return 0xEE05u16; }
            SLOTS6[0].active = 1u8;
            SLOTS6[1].active = 1u8;
            if find_break() != 2u8 { return 0xEE06u16; }
            SLOTS6[2].active = 1u8;
            SLOTS6[3].active = 1u8;
            SLOTS6[4].active = 1u8;
            if find_break() != 5u8 { return 0xEE07u16; }
            SLOTS6[5].active = 1u8;
            if find_break() != 0xFFu8 { return 0xEE08u16; }

            // 3. collect_capsule: writes ascending index into CAPS_OUT[ii] inside break arm.
            collect_capsule();
            collect_capsule();
            if CAPS_OUT[0] != 10u8 || CAPS_OUT[1] != 11u8 || CAPS_OUT[2] != 0u8 || CAPS_GUARD[0] != 0x5Au8 {
                return 0xEE09u16;
            }

            // 4. u16 early return/break & post-loop i reuse.
            if find_u16_return(5u16, 1u16) != 1u16 || find_u16_return(5u16, 9u16) != 0xFFFFu16 {
                return 0xEE0Au16;
            }
            if find_u16_break(6u16, 2u16) != 102u16 || find_u16_break(6u16, 8u16) != 0xFFFFu16 {
                return 0xEE0Bu16;
            }
            if reuse_iv_after_break(1u8) != 5u8 || reuse_iv_after_break(9u8) != 5u8 {
                return 0xEE0Cu16;
            }
            0x4848u16
        }
    "#;

    let prog = aun_front::compile_str(0, src).expect("front");
    aun_ir::verify::verify_program(&prog).expect("verify");

    for (is_release, opts) in [(false, CompileOptions::debug()), (true, CompileOptions::release())] {
        let out = aun_z80::compile_z80_with_options(&prog, &[], opts).expect("compile_z80");
        if is_release {
            assert!(
                out.asm_listing.contains("djnz "),
                "expected scan loops with early exit to still use djnz in release:\n{}",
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
            assert!(cpu.steps < 500_000, "Z80 timeout on #48");
            cpu.step(&mut hal);
        }
        assert_eq!(cpu.sp, 0xF000);
        assert_eq!(
            cpu.hl(),
            0x4848,
            "unexpected result 0x{:04X} (is_release={is_release})",
            cpu.hl()
        );
    }
}

#[test]
fn z80_e2e_sat16_and_fixed_cast_and_entity_pool() {
    let ep_src = include_str!("../../../../bench/suite/entity_pool.aun");
    let driver = r#"
        pub fn sat_u16_add(a: u16, b: u16) -> u16 { a +| b }
        pub fn sat_u16_sub(a: u16, b: u16) -> u16 { a -| b }
        pub fn sat_i16_add(a: i16, b: i16) -> i16 { a +| b }
        pub fn sat_i16_sub(a: i16, b: i16) -> i16 { a -| b }
        pub fn sat_zero_sub(b: i16) -> i16 { 0i16 -| b }
        pub fn sat_small_const(a: i16) -> i16 { a +| 1i16 }

        pub fn fx_mul_half(x: q8_8) -> q8_8 { x *% 0.50q8_8 }
        pub fn fx_mul_qtr(x: q8_8) -> q8_8 { x *% 0.25q8_8 }
        pub fn fx_mul_rt(a: q8_8, b: q8_8) -> q8_8 { a *% b }
        pub fn fx_mul_q10_6(a: q10_6, b: q10_6) -> q10_6 { a *% b }
        pub fn fx_div_q8_8(a: q8_8, b: q8_8) -> q8_8 { a / b }
        pub fn fx_div_q10_6(a: q10_6, b: q10_6) -> q10_6 { a / b }
        pub fn fx_mul_u4_4(a: fixed<u8, 4>, b: fixed<u8, 4>) -> fixed<u8, 4> { a *% b }
        pub fn fx_div_u4_4(a: fixed<u8, 4>, b: fixed<u8, 4>) -> fixed<u8, 4> { a / b }

        pub fn main() -> u16 {
            // 16-bit saturating unsigned +| / -|
            if sat_u16_add(60000u16, 10000u16) != 0xFFFFu16 { return 0xE001u16; }
            if sat_u16_add(100u16, 200u16) != 300u16 { return 0xE002u16; }
            if sat_u16_sub(10u16, 50u16) != 0u16 { return 0xE003u16; }
            if sat_u16_sub(500u16, 123u16) != 377u16 { return 0xE004u16; }

            // 16-bit saturating signed +| / -| (including 0 -| i16::MIN and small const)
            let i16_min: i16 = -32767i16 -% 1i16;
            if sat_i16_add(30000i16, 5000i16) != 32767i16 { return 0xE005u16; }
            if sat_i16_add(-30000i16, -5000i16) != i16_min { return 0xE006u16; }
            if sat_i16_add(1200i16, -500i16) != 700i16 { return 0xE007u16; }
            if sat_i16_sub(30000i16, -5000i16) != 32767i16 { return 0xE008u16; }
            if sat_i16_sub(-30000i16, 5000i16) != i16_min { return 0xE009u16; }
            if sat_zero_sub(i16_min) != 32767i16 { return 0xE00Au16; }
            if sat_small_const(32767i16) != 32767i16 { return 0xE00Bu16; }

            // Fixed-point Cast scaling checks
            let q_u: q8_8 = 5u8 as q8_8;
            let q_i: q10_6 = (-3i8) as q10_6;
            let q_w: q8_8 = q_i as q8_8;
            let q_n: q10_6 = q_u as q10_6;
            let q_int: i16 = (-2.25q8_8) as i16;
            let q_i8: i8 = (-2.25q8_8) as i8;
            if q_u.raw() != 0x0500i16 || q_i.raw() != -192i16 { return 0xE00Cu16; }
            if q_w.raw() != -0x0300i16 || q_n.raw() != 320i16 { return 0xE00Du16; }
            if q_int != -3i16 || q_i8 != -3i8 { return 0xE00Eu16; }

            // Fixed-point Mul & Div scaling checks (pow2 const, runtime signed/unsigned, 8/16-bit)
            if fx_mul_half(-3.00q8_8) != -1.50q8_8 { return 0xE013u16; }
            if fx_mul_qtr(12.00q8_8) != 3.00q8_8 { return 0xE014u16; }
            if fx_mul_rt(1.50q8_8, -2.25q8_8) != -3.375q8_8 { return 0xE015u16; }
            if fx_mul_q10_6(-4.50q10_6, 3.00q10_6) != -13.50q10_6 { return 0xE016u16; }
            if fx_div_q8_8(3.00q8_8, 1.50q8_8) != 2.00q8_8 { return 0xE017u16; }
            if fx_div_q8_8(-3.00q8_8, 2.00q8_8) != -1.50q8_8 { return 0xE018u16; }
            if fx_div_q10_6(-9.00q10_6, -1.50q10_6) != 6.00q10_6 { return 0xE019u16; }
            let u4_25: fixed<u8, 4> = 2.5;
            let u4_15: fixed<u8, 4> = 1.5;
            let u4_30: fixed<u8, 4> = 3.0;
            if fx_mul_u4_4(u4_25, u4_15).raw() != 0x3Cu8 { return 0xE01Au16; }
            if fx_div_u4_4(u4_30, u4_15).raw() != 0x20u8 { return 0xE01Bu16; }

            // Execute entity_pool.aun simulation directly on Z80
            entity_pool_reset();
            if entity_pool_spawn(0u8, 20u8, 100u8, 4u8) != 1u8 || LIVE_MASK != 1u8 {
                return 0xE00Fu16;
            }
            let y1: u16 = entity_pool_step_all(0i8);
            if y1 != 100u16 { return 0xE010u16; }
            let y2: u16 = entity_pool_step_all(0i8);
            if y2 != 98u16 { return 0xE011u16; }
            for _t in 0u8..5u8 {
                let _y: u16 = entity_pool_step_all(0i8);
            }
            if LIVE_MASK != 0u8 { return 0xE012u16; }
            0x5A5Au16
        }
    "#;
    let combined = format!("{ep_src}\n{driver}");
    let prog = aun_front::compile_str(0, &combined).expect("front");
    aun_ir::verify::verify_program(&prog).expect("verify");

    for (is_release, opts) in [(false, CompileOptions::debug()), (true, CompileOptions::release())] {
        let out = aun_z80::compile_z80_with_options(&prog, &[], opts).expect("compile_z80");
        if is_release {
            let active_sec = out
                .asm_listing
                .split("Actor__Active__step:")
                .nth(1)
                .and_then(|s| s.split("entity_pool_reset:").next())
                .expect("Actor__Active__step in listing");
            assert!(
                active_sec.contains("(ix + "),
                "expected IX self-promotion in Actor__Active__step:\n{active_sec}"
            );
            assert!(
                out.asm_listing.contains("ld bc, 0x0100"),
                "expected 1-byte bitmap PoolAlloc specialization in release asm"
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
            assert!(cpu.steps < 500_000, "Z80 timeout on sat16/fixed/entity_pool");
            cpu.step(&mut hal);
        }
        assert_eq!(cpu.sp, 0xF000);
        assert_eq!(
            cpu.hl(),
            0x5A5A,
            "unexpected result 0x{:04X} (is_release={is_release})",
            cpu.hl()
        );
    }
}

#[test]
fn z80_e2e_issue49_selective_hot_inlining_and_post_inline_static_ix() {
    let src = r#"
        struct Ball {
            x: i16,
            y: i16,
            vx: i16,
            vy: i16,
            px: u8,
            py: u8,
            active: u8,
            in_shooter: u8,
            pad: [u8; 21],
        }

        static mut BALLS: [Ball; 3] = [
            Ball { x: 0i16, y: 0i16, vx: 0i16, vy: 0i16, px: 0u8, py: 0u8, active: 0u8, in_shooter: 0u8, pad: [0u8; 21] },
            Ball { x: 0i16, y: 0i16, vx: 0i16, vy: 0i16, px: 0u8, py: 0u8, active: 0u8, in_shooter: 0u8, pad: [0u8; 21] },
            Ball { x: 0i16, y: 0i16, vx: 0i16, vy: 0i16, px: 0u8, py: 0u8, active: 0u8, in_shooter: 0u8, pad: [0u8; 21] },
        ];
        static mut BOUNCES: u16 = 0u16;
        static mut SCORE: u16 = 0u16;

        // 9 total call sites: 5 cold (physics_init_game + physics_spawn_ball) + 4 hot
        fn sync_ball_px(bi: u8) {
            let b: &mut Ball = &mut BALLS[bi as u16];
            let mut sx: i16 = b.x >> 4i16;
            if sx < 0i16 { sx = 0i16; }
            if sx > 255i16 { sx = 255i16; }
            let mut sy: i16 = b.y >> 4i16;
            if sy < 0i16 { sy = 0i16; }
            if sy > 255i16 { sy = 255i16; }
            b.px = sx as u8;
            b.py = sy as u8;
        }

        // 2 hot call sites (> 40 IR insts)
        fn guard_right_divider(bi: u8) {
            let b: &mut Ball = &mut BALLS[bi as u16];
            if b.in_shooter == 0u8 && b.y > 400i16 && b.x > 1600i16 {
                b.x = 1600i16;
                if b.vx > 0i16 {
                    b.vx = -b.vx;
                    BOUNCES = BOUNCES +% 1u16;
                }
                if b.vy > 200i16 {
                    b.vy = b.vy -% 16i16;
                }
            }
        }

        // 1 hot call site (> 96 IR insts)
        fn clamp_ball_speed(bi: u8) {
            let b: &mut Ball = &mut BALLS[bi as u16];
            if b.vx > 96i16 { b.vx = 96i16; } else if b.vx < -96i16 { b.vx = -96i16; }
            if b.vy > 96i16 { b.vy = 96i16; } else if b.vy < -96i16 { b.vy = -96i16; }
            let ax: i16 = if b.vx < 0i16 { -b.vx } else { b.vx };
            let ay: i16 = if b.vy < 0i16 { -b.vy } else { b.vy };
            if ax +% ay > 150i16 {
                b.vx = b.vx -% (b.vx >> 2i16);
                b.vy = b.vy -% (b.vy >> 2i16);
            }
            if b.x < 16i16 {
                b.x = 16i16;
                if b.vx < 0i16 { b.vx = -b.vx; }
            }
            if b.y < 16i16 {
                b.y = 16i16;
                if b.vy < 0i16 { b.vy = -b.vy; }
            }
        }

        // > 200 IR insts across shooter + playfield paths, calling guard_right_divider, clamp_ball_speed, sync_ball_px
        fn step_ball_substep(bi: u8) {
            if BALLS[bi as u16].active == 0u8 {
                return;
            }
            if BALLS[bi as u16].in_shooter != 0u8 {
                let b: &mut Ball = &mut BALLS[bi as u16];
                b.vy = b.vy +% 4i16;
                b.x = b.x +% b.vx;
                b.y = b.y +% b.vy;
                if b.y < 200i16 {
                    b.in_shooter = 0u8;
                    b.vx = -48i16;
                    SCORE = SCORE +% 10u16;
                }
                if b.x > 1800i16 {
                    b.x = 1800i16;
                    b.vx = -b.vx;
                }
                if b.y > 1800i16 {
                    b.y = 1800i16;
                    b.vy = -b.vy;
                }
                sync_ball_px(bi);
            } else {
                let b: &mut Ball = &mut BALLS[bi as u16];
                b.vy = b.vy +% 6i16;
                b.x = b.x +% b.vx;
                b.y = b.y +% b.vy;
                if b.y > 1900i16 {
                    b.y = 1900i16;
                    b.vy = -b.vy;
                    BOUNCES = BOUNCES +% 1u16;
                }
                if b.x < 32i16 {
                    b.x = 32i16;
                    if b.vx < 0i16 { b.vx = -b.vx; }
                    SCORE = SCORE +% 5u16;
                }
                guard_right_divider(bi);
                clamp_ball_speed(bi);
                sync_ball_px(bi);
            }
        }

        fn collide_walls(bi: u8) {
            if BALLS[bi as u16].active == 0u8 {
                return;
            }
            guard_right_divider(bi);
            if BALLS[bi as u16].y > 1600i16 {
                BALLS[bi as u16].y = 1600i16;
                BALLS[bi as u16].vy = -BALLS[bi as u16].vy;
                SCORE = SCORE +% 2u16;
            }
            sync_ball_px(bi);
        }

        fn collide_flipper_one(bi: u8, fy: i16) {
            let b: &mut Ball = &mut BALLS[bi as u16];
            if b.active != 0u8 && b.y > fy && b.y < fy +% 48i16 {
                b.vy = -64i16;
                SCORE = SCORE +% 25u16;
                sync_ball_px(bi);
            }
        }

        pub fn physics_init_game() {
            BALLS[0].x = 1700i16; BALLS[0].y = 500i16; BALLS[0].vx = 60i16; BALLS[0].vy = 20i16; BALLS[0].active = 1u8; BALLS[0].in_shooter = 0u8;
            BALLS[1].x = 1750i16; BALLS[1].y = 220i16; BALLS[1].vx = 10i16; BALLS[1].vy = -30i16; BALLS[1].active = 1u8; BALLS[1].in_shooter = 1u8;
            BALLS[2].x = 100i16; BALLS[2].y = 100i16; BALLS[2].vx = 0i16; BALLS[2].vy = 0i16; BALLS[2].active = 0u8; BALLS[2].in_shooter = 0u8;
            sync_ball_px(0u8);
            sync_ball_px(1u8);
            sync_ball_px(2u8);
            BOUNCES = 0u16;
            SCORE = 0u16;
        }

        pub fn physics_spawn_ball(slot: u8, sx: i16, sy: i16) {
            BALLS[slot as u16].x = sx;
            BALLS[slot as u16].y = sy;
            BALLS[slot as u16].vx = 120i16;
            BALLS[slot as u16].vy = 110i16;
            BALLS[slot as u16].active = 1u8;
            BALLS[slot as u16].in_shooter = 0u8;
            sync_ball_px(slot);
            if slot == 2u8 {
                BALLS[2].pad[0] = 1u8;
                sync_ball_px(2u8);
            }
        }

        pub fn physics_step_frame() {
            let mut bi: u8 = 0u8;
            while bi < 3u8 {
                if BALLS[bi as u16].active != 0u8 {
                    step_ball_substep(bi);
                    step_ball_substep(bi);
                    collide_walls(bi);
                    collide_flipper_one(bi, 1500i16);
                }
                bi = bi +% 1u8;
            }
        }

        pub fn main() -> u16 {
            physics_init_game();
            physics_spawn_ball(2u8, 1650i16, 480i16);
            let mut frame: u8 = 0u8;
            while frame < 4u8 {
                physics_step_frame();
                frame = frame +% 1u8;
            }
            let mut acc: u16 = BOUNCES +% SCORE;
            let mut i: u8 = 0u8;
            while i < 3u8 {
                acc = acc +% (BALLS[i as u16].px as u16) +% (BALLS[i as u16].py as u16) +% (BALLS[i as u16].x as u16);
                i = i +% 1u8;
            }
            acc
        }
    "#;

    let prog = aun_front::compile_str(0, src).expect("front compile");
    let extract_fn_body = |listing: &str, label: &str| -> String {
        let mut body = Vec::new();
        let mut active = false;
        let prefix = format!("{label}_");
        for line in listing.lines() {
            let t = line.trim();
            if t == format!("{label}:") {
                active = true;
                continue;
            }
            if active {
                if let Some(lbl) = t.strip_suffix(':')
                    && !lbl.contains(' ')
                    && !lbl.starts_with(&prefix)
                {
                    break;
                }
                body.push(line);
            }
        }
        body.join("\n")
    };

    let mut results = Vec::new();
    for (is_release, opts) in [(false, CompileOptions::debug()), (true, CompileOptions::release())] {
        let out = aun_z80::compile_z80_with_options(&prog, &[], opts).expect("compile_z80");
        if is_release {
            assert!(
                out.symbols.contains_key("sync_ball_px"),
                "sync_ball_px must remain defined for cold callers:\n{}",
                out.asm_listing
            );
            assert!(
                !out.symbols.contains_key("guard_right_divider")
                    && !out.symbols.contains_key("clamp_ball_speed"),
                "guard_right_divider and clamp_ball_speed must be fully inlined and eliminated:\n{}",
                out.asm_listing
            );
            let step_body = extract_fn_body(&out.asm_listing, "step_ball_substep");
            assert!(
                !step_body.is_empty(),
                "step_ball_substep should exist:\n{}",
                out.asm_listing
            );
            for helper in ["sync_ball_px", "guard_right_divider", "clamp_ball_speed"] {
                assert!(
                    !step_body.contains(&format!("call {helper}")),
                    "step_ball_substep must inline {helper}:\n{step_body}"
                );
            }
            let ix_loads = step_body.matches("push hl\n    pop ix").count();
            assert_eq!(
                ix_loads, 1,
                "step_ball_substep must compute static-IX base once in prologue (got {ix_loads}):\n{step_body}"
            );
            assert_eq!(
                step_body.matches("ld de, __aun_ram").count(),
                1,
                "step_ball_substep must add __aun_ram base once in prologue:\n{step_body}"
            );
            assert!(
                !step_body.contains("__aun_mul_"),
                "step_ball_substep must not emit shared multiply calls for [Ball; 3]:\n{step_body}"
            );
            let init_body = extract_fn_body(&out.asm_listing, "physics_init_game");
            let spawn_body = extract_fn_body(&out.asm_listing, "physics_spawn_ball");
            assert!(
                init_body.contains("call sync_ball_px") && spawn_body.contains("call sync_ball_px"),
                "cold callers must keep out-of-line calls to sync_ball_px"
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
            assert!(cpu.steps < 500_000, "Z80 timeout on issue49 (is_release={is_release})");
            cpu.step(&mut hal);
        }
        assert_eq!(cpu.sp, 0xF000);
        results.push(cpu.hl());
    }
    assert_eq!(
        results[0], results[1],
        "debug (0x{:04X}) and release (0x{:04X}) results must match",
        results[0], results[1]
    );
}

#[test]
fn z80_e2e_issue50_put_str_iv_bound_exit_and_aligned_static_struct_array() {
    let src = r#"
        const HUD_WIDTH: u8 = 44u8;

        struct HudWork {
            line: [u8; 44],
            pad: [u8; 4],
        }

        static mut G_HUD: HudWork @ 0xF100;
        static mut G_HUD2: HudWork @ 0xF200;

        fn put_str(pos_in: u8, s: &const [u8]) {
            let mut pos: u8 = pos_in;
            let n: u16 = s.len();
            let mut i: u16 = 0u16;
            while i < n && pos < HUD_WIDTH {
                let ch: u8 = s[i];
                if ch == 0u8 {
                    i = n;
                } else {
                    G_HUD.line[pos as u16] = ch;
                    pos = pos +% 1u8;
                    i = i +% 1u16;
                }
            }
        }

        // Soundness check: when `i` is live-out after `i = n`, OSR must preserve exact `i`.
        fn put_str_count_out(pos_in: u8, s: &const [u8]) -> u16 {
            let mut pos: u8 = pos_in;
            let n: u16 = s.len();
            let mut i: u16 = 0u16;
            while i < n && pos < HUD_WIDTH {
                let ch: u8 = s[i];
                if ch == 0u8 {
                    i = n;
                } else {
                    G_HUD2.line[pos as u16] = ch;
                    pos = pos +% 1u8;
                    i = i +% 1u16;
                }
            }
            i
        }

        pub fn main() -> u16 {
            // 1. Normal slice copy (no NUL) at offset 2
            put_str(2u8, b"HELLO");
            // 2. Early NUL termination via `i = n` at offset 10
            put_str(10u8, b"AB\x00XYZ");
            // 3. Truncation at pos == HUD_WIDTH (40 + 4 = 44)
            put_str(40u8, b"0123456789");
            // 4. pos_in == HUD_WIDTH (44): writes nothing
            put_str(44u8, b"SKIP");
            // 5. pos_in > HUD_WIDTH (255 wrap edge): writes nothing
            put_str(255u8, b"WRAP");
            // 6. Empty slice and immediate NUL at offset 20
            put_str(20u8, b"");
            put_str(20u8, b"\x00Z");
            // 7. `i` live-out check: early `i = n` returns `n = 5`, normal truncation returns `4`.
            let c1: u16 = put_str_count_out(30u8, b"Q\x00RST");
            let c2: u16 = put_str_count_out(42u8, b"WXYZ");
            if c1 != 5u16 { return 0xE001u16; }
            if c2 != 2u16 { return 0xE002u16; }
            0x5050u16
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front");
    aun_ir::verify::verify_program(&prog).expect("verify");

    for (is_release, opts) in [(false, CompileOptions::debug()), (true, CompileOptions::release())] {
        let out = aun_z80::compile_z80_with_options(&prog, &[], opts).expect("z80");
        let asm = &out.asm_listing;

        if is_release {
            let needle = "put_str:\n";
            let start = asm
                .find(&format!("\n{needle}"))
                .map(|p| p + 1)
                .or_else(|| asm.starts_with(needle).then_some(0))
                .unwrap_or_else(|| panic!("missing `put_str:` in:\n{asm}"));
            let rest = &asm[start + needle.len()..];
            let end = rest
                .lines()
                .scan(start + needle.len(), |off, line| {
                    let cur = *off;
                    *off += line.len() + 1;
                    Some((cur, line))
                })
                .find(|(_, line)| {
                    !line.is_empty()
                        && !line.starts_with(' ')
                        && !line.starts_with('.')
                        && !line.starts_with(';')
                        && !line.starts_with("put_str_")
                        && line.ends_with(':')
                })
                .map(|(cur, _)| cur)
                .unwrap_or(asm.len());
            let put_str_asm = &asm[start..end];

            let loop_start = put_str_asm.find("ld a, (hl)").unwrap_or_else(|| {
                panic!("expected walking-pointer OSR `ld a, (hl)` in put_str:\n{put_str_asm}")
            });
            let loop_end = put_str_asm[loop_start..]
                .find("djnz")
                .map(|o| loop_start + o + 4)
                .unwrap_or_else(|| {
                    panic!("expected `djnz` countdown in put_str:\n{put_str_asm}")
                });
            let loop_body = &put_str_asm[loop_start..loop_end];
            assert!(
                loop_body.contains("or a")
                    && loop_body.contains("ld (de), a")
                    && loop_body.contains("inc hl")
                    && loop_body.contains("inc e"),
                "expected tight walking-pointer loop in put_str:\n{loop_body}"
            );
            assert!(
                !loop_body.contains("__aun_ram")
                    && !loop_body.contains("ex de, hl")
                    && !loop_body.contains("add hl, de"),
                "hot copy loop body must not spill pos/ch to __aun_ram:\n{loop_body}"
            );
        }

        let mut cpu = Z80::new();
        let mut hal = MockHal::default();
        cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
            .copy_from_slice(&out.resident_bin);
        for addr in 0xF100u16..=0xF138u16 {
            cpu.ram[addr as usize] = 0xAA;
        }
        for addr in 0xF200u16..=0xF238u16 {
            cpu.ram[addr as usize] = 0xAA;
        }
        cpu.sp = 0xF000;
        cpu.write8(0xFFFF, 0x76);
        cpu.push16(0xFFFF);
        cpu.pc = out.code_origin;
        cpu.halted = false;
        while !cpu.halted {
            assert!(cpu.steps < 50_000, "Z80 timeout on #50 (release={is_release})");
            cpu.step(&mut hal);
        }

        assert_eq!(cpu.sp, 0xF000);
        assert_eq!(cpu.hl(), 0x5050, "unexpected return 0x{:04X} (release={is_release})", cpu.hl());
        assert_eq!(&cpu.ram[0xF102..0xF107], b"HELLO");
        assert_eq!(cpu.ram[0xF107], 0xAA);
        assert_eq!(&cpu.ram[0xF10A..0xF10C], b"AB");
        assert_eq!(cpu.ram[0xF10C], 0xAA);
        assert_eq!(cpu.ram[0xF114], 0xAA, "empty/NUL string at 20 must not write");
        assert_eq!(&cpu.ram[0xF128..0xF12C], b"0123");
        for addr in 0xF12Cu16..=0xF138u16 {
            assert_eq!(
                cpu.ram[addr as usize], 0xAA,
                "out-of-bounds write past HUD_WIDTH at {addr:#06X} (release={is_release})"
            );
        }
        assert_eq!(cpu.ram[0xF21E], b'Q');
        assert_eq!(cpu.ram[0xF21F], 0xAA);
        assert_eq!(&cpu.ram[0xF22A..0xF22C], b"WX");
        assert_eq!(cpu.ram[0xF22C], 0xAA);
        // Check wrap at pos_in = 255 did not touch 0xF1FF or 0xF100
        assert_eq!(cpu.ram[0xF100], 0xAA);
    }
}

#[test]
fn z80_e2e_issue55_ix_static_ptr_in_ix_abi_debug_and_release() {
    let src = r#"
        struct Ball {
            x: i16,
            y: i16,
            vx: i16,
            vy: i16,
            px: u8,
            py: u8,
            active: u8,
            pad: [u8; 22],
        }
        struct GameState {
            balls: [Ball; 4],
        }
        static mut G_STATE: GameState = GameState {
            balls: [
                Ball { x: 256, y: 512, vx: 32, vy: 64, px: 0, py: 0, active: 1, pad: [0u8; 22] },
                Ball { x: 768, y: 1024, vx: -16, vy: 48, px: 0, py: 0, active: 1, pad: [0u8; 22] },
                Ball { x: 1280, y: 1536, vx: 64, vy: -32, px: 0, py: 0, active: 0, pad: [0u8; 22] },
                Ball { x: 0, y: 0, vx: 0, vy: 0, px: 0, py: 0, active: 0, pad: [0u8; 22] },
            ],
        };

        fn leaf_only_fast(bi: u8) {
            if G_STATE.balls[bi].active != 0u8 {
                G_STATE.balls[bi].x = G_STATE.balls[bi].x +% G_STATE.balls[bi].vx;
                G_STATE.balls[bi].y = G_STATE.balls[bi].y +% G_STATE.balls[bi].vy;
                G_STATE.balls[bi].pad[0] = G_STATE.balls[bi].pad[0] +% 1u8;
                G_STATE.balls[bi].pad[1] = G_STATE.balls[bi].pad[1] +% 2u8;
                G_STATE.balls[bi].pad[2] = G_STATE.balls[bi].pad[2] +% 3u8;
                G_STATE.balls[bi].pad[3] = G_STATE.balls[bi].pad[3] +% 4u8;
                G_STATE.balls[bi].pad[4] = G_STATE.balls[bi].pad[4] +% 5u8;
                G_STATE.balls[bi].pad[5] = G_STATE.balls[bi].pad[5] +% 6u8;
            }
        }

        fn dual_sync_px(bi: u8) {
            G_STATE.balls[bi].px = (G_STATE.balls[bi].x >> 8) as u8;
            G_STATE.balls[bi].py = (G_STATE.balls[bi].y >> 8) as u8;
            G_STATE.balls[bi].pad[6] = G_STATE.balls[bi].pad[6] +% 1u8;
            G_STATE.balls[bi].pad[7] = G_STATE.balls[bi].pad[7] +% 2u8;
            G_STATE.balls[bi].pad[8] = G_STATE.balls[bi].pad[8] +% 3u8;
            G_STATE.balls[bi].pad[9] = G_STATE.balls[bi].pad[9] +% 4u8;
            G_STATE.balls[bi].pad[10] = G_STATE.balls[bi].pad[10] +% 5u8;
            G_STATE.balls[bi].pad[11] = G_STATE.balls[bi].pad[11] +% 6u8;
        }

        fn accum_live_idx(delta: i16, bi: u8) -> i16 {
            let bonus: i16 = if G_STATE.balls[bi].active != 0u8 {
                (G_STATE.balls[bi].px as i16) +% (G_STATE.balls[bi].py as i16)
            } else {
                0
            };
            G_STATE.balls[bi].pad[12] = G_STATE.balls[bi].pad[12] +% 1u8;
            G_STATE.balls[bi].pad[13] = G_STATE.balls[bi].pad[13] +% 2u8;
            G_STATE.balls[bi].pad[14] = G_STATE.balls[bi].pad[14] +% 3u8;
            G_STATE.balls[bi].pad[15] = G_STATE.balls[bi].pad[15] +% 4u8;
            G_STATE.balls[bi].pad[16] = G_STATE.balls[bi].pad[16] +% 5u8;
            G_STATE.balls[bi].pad[17] = G_STATE.balls[bi].pad[17] +% 6u8;
            G_STATE.balls[bi].vx +% G_STATE.balls[bi].vy +% delta +% bonus +% (bi as i16)
        }

        fn step_ball(bi: u8) -> i16 {
            if G_STATE.balls[bi].active == 0u8 {
                return 0;
            }
            leaf_only_fast(bi);
            dual_sync_px(bi);
            let r: i16 = accum_live_idx(10, bi);
            G_STATE.balls[bi].x
                +% G_STATE.balls[bi].y
                +% (G_STATE.balls[bi].px as i16)
                +% (G_STATE.balls[bi].py as i16)
                +% r
        }

        fn step_pair(bi: u8, other_bi: u8) -> i16 {
            G_STATE.balls[bi].x = G_STATE.balls[bi].x +% 256;
            leaf_only_fast(bi);
            dual_sync_px(other_bi);
            G_STATE.balls[bi].x +% G_STATE.balls[bi].y +% G_STATE.balls[bi].vx
        }

        pub fn main() -> i16 {
            let r0: i16 = step_ball(0u8);
            let r1: i16 = step_ball(1u8);
            let mut rp: i16 = step_pair(1u8, 0u8);
            if rp == -9999 {
                rp = rp +% step_pair(0u8, 1u8);
            }
            dual_sync_px(2u8);
            let r2: i16 = accum_live_idx(7, 2u8);
            r0 +% r1 +% rp +% r2 +% (G_STATE.balls[2].px as i16) +% (G_STATE.balls[2].py as i16)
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
        .expect("compile_z80_with_options");
        if is_release {
            assert!(
                out.asm_listing.contains("dual_sync_px__ix:"),
                "release must emit dual_sync_px__ix"
            );
            assert!(
                out.asm_listing.contains("accum_live_idx__ix:"),
                "release must emit accum_live_idx__ix"
            );
            assert!(
                !out.asm_listing.contains("leaf_only_fast__ix:"),
                "all-fast leaf_only_fast must omit redundant wrapper"
            );
        }
        let mut cpu = Z80::new();
        let mut hal = MockHal::default();
        cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
            .copy_from_slice(&out.resident_bin);
        cpu.sp = 0xBF80;
        cpu.write8(0xFFFF, 0x76);
        cpu.push16(0xFFFF);
        cpu.pc = out.code_origin;
        cpu.halted = false;
        while !cpu.halted {
            assert!(cpu.steps < 100_000, "Z80 timeout on #55 (release={is_release})");
            cpu.step(&mut hal);
        }
        assert_eq!(cpu.sp, 0xBF80);
        results.push(cpu.hl());
    }

    assert_eq!(results[0], 5003, "unexpected debug result: {}", results[0]);
    assert_eq!(results[1], 5003, "unexpected release result: {}", results[1]);
}

#[test]
fn z80_e2e_issue61_ptr_in_ix_inner_loop_and_outer_loop_propagation() {
    let src = r#"
        struct Ball {
            x: i16,
            y: i16,
            vx: i16,
            vy: i16,
            flags: u8,
            active: u8,
            kind: u8,
            pad: [u8; 22],
        }

        struct Wall {
            x0: i16,
            x1: i16,
            active: u8,
            tag: u8,
        }

        static mut BALLS: [Ball; 4] = [
            Ball {
                x: 0i16,
                y: 0i16,
                vx: 0i16,
                vy: 0i16,
                flags: 0u8,
                active: 0u8,
                kind: 0u8,
                pad: [0u8; 22],
            };
            4
        ];

        static mut WALLS: [Wall; 3] = [
            Wall { x0: 100i16, x1: 120i16, active: 1u8, tag: 0x10u8 },
            Wall { x0: 200i16, x1: 230i16, active: 0u8, tag: 0x20u8 },
            Wall { x0: 50i16, x1: 80i16, active: 1u8, tag: 0x40u8 },
        ];

        #[inline(never)]
        fn mix_vel(vx_ref: &i16, bias: u8) -> u16 {
            ((*vx_ref) as u16) +% (bias as u16)
        }

        // Low access count (2 accesses) — must be promoted via interprocedural caller context (#61).
        #[inline(never)]
        fn apply_gravity(bi: u8) {
            let idx: u16 = bi as u16;
            BALLS[idx].vy = BALLS[idx].vy +% 2i16;
            BALLS[idx].y = BALLS[idx].y +% BALLS[idx].vy;
        }

        // Uses outer `BALLS[bi]` before & after an inner `WALLS` loop (`IxInnerRegion`, #61),
        // plus passes `FieldAddr` `&BALLS[idx].vx` (disp != 0) to `mix_vel`.
        #[inline(never)]
        fn collide_walls(bi: u8) -> u16 {
            let idx: u16 = bi as u16;
            if BALLS[idx].active == 0u8 {
                return 0u16;
            }
            let bx: i16 = BALLS[idx].x +% BALLS[idx].vx;
            let mut hit_mask: u8 = 0u8;
            for wi in 0u8..3u8 {
                let widx: u16 = wi as u16;
                if WALLS[widx].active != 0u8 && bx >= WALLS[widx].x0 && bx <= WALLS[widx].x1 {
                    hit_mask = hit_mask | WALLS[widx].tag;
                }
            }
            BALLS[idx].x = bx;
            if hit_mask != 0u8 {
                BALLS[idx].vx = 0i16 -% BALLS[idx].vx;
                BALLS[idx].flags = BALLS[idx].flags | hit_mask;
            }
            mix_vel(&BALLS[idx].vx, BALLS[idx].flags)
        }

        // Forwarding-only helper: accesses 0 `BALLS` fields directly, forwards `bi` to multiple callees (#61).
        #[inline(never)]
        fn step_substep(bi: u8) -> u16 {
            apply_gravity(bi);
            collide_walls(bi)
        }

        #[inline(never)]
        fn step_all_balls() -> u16 {
            let mut sum: u16 = 0u16;
            for bi in 0u8..4u8 {
                if BALLS[bi as u16].active != 0u8 {
                    sum = sum +% step_substep(bi);
                }
            }
            sum
        }

        pub fn main() -> u16 {
            BALLS[0].active = 1u8;
            BALLS[0].x = 55i16;
            BALLS[0].vx = 10i16;
            BALLS[0].y = 10i16;
            BALLS[0].vy = 3i16;

            BALLS[2].active = 1u8;
            BALLS[2].x = 205i16;
            BALLS[2].vx = 5i16;
            BALLS[2].y = 20i16;
            BALLS[2].vy = 1i16;

            BALLS[3].active = 1u8;
            BALLS[3].x = 95i16;
            BALLS[3].vx = 10i16;
            BALLS[3].y = 0i16;
            BALLS[3].vy = 0i16;

            let s0: u16 = step_all_balls();
            let s1: u16 = step_all_balls();
            s0 +% (s1 << 1)
                +% (BALLS[0].flags as u16)
                +% (BALLS[3].flags as u16)
                +% (BALLS[0].y as u16)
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
            for fname in ["step_substep:", "apply_gravity:", "collide_walls:"] {
                let start = out.asm_listing.find(fname).unwrap_or_else(|| {
                    panic!("missing {fname} in listing:\n{}", out.asm_listing)
                });
                let rest = &out.asm_listing[start + fname.len()..];
                let end = rest
                    .find("\napply_gravity:")
                    .or_else(|| rest.find("\ncollide_walls:"))
                    .or_else(|| rest.find("\nstep_substep:"))
                    .or_else(|| rest.find("\nstep_all_balls:"))
                    .or_else(|| rest.find("\nmain:"))
                    .unwrap_or(rest.len());
                let body = &rest[..end];
                assert!(
                    !body.contains("__aun_mul_a_33") && !body.contains("__aun_mul_hl_33"),
                    "{fname} should receive IX in reg without bi*33 multiply:\n{body}"
                );
            }
            let cw_start = out.asm_listing.find("collide_walls:").unwrap();
            let cw_rest = &out.asm_listing[cw_start..];
            let cw_end = cw_rest.find("\nstep_substep:").unwrap_or(cw_rest.len());
            let cw_body = &cw_rest[..cw_end];
            assert!(
                cw_body.contains("push ix") && cw_body.contains("pop ix"),
                "collide_walls should push/pop outer IX around inner WALLS loop:\n{cw_body}"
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
            assert!(cpu.steps < 200_000, "Z80 timeout on #61 (release={is_release})");
            cpu.step(&mut hal);
        }
        assert_eq!(cpu.sp, 0xBFFF);
        results.push(cpu.hl());
    }
    assert_eq!(results[0], results[1], "debug/release mismatch on #61");
    assert_ne!(results[0], 0);
}

#[test]
fn z80_e2e_issue62_loop_hot_cmp_s16_and_test_root_dce() {
    let src = r#"
        fn test_only_helper(x: i16) -> i16 {
            x +% 17i16
        }

        #[test]
        fn unit_only_test() {
            let v: i16 = test_only_helper(5i16);
            assert!(v == 22i16);
        }

        #[inline(never)]
        fn hot_cmp_helper(a: i16, b: i16) -> u8 {
            let mut m: u8 = 0u8;
            if a < b { m = m | 1u8; }
            if a <= b { m = m | 2u8; }
            if a > b { m = m | 4u8; }
            if a >= b { m = m | 8u8; }
            m
        }

        #[inline(never)]
        fn cold_cmp_helper(a: i16, b: i16) -> u8 {
            let mut m: u8 = 0u8;
            if a < b { m = m | 1u8; }
            if a <= b { m = m | 2u8; }
            if a > b { m = m | 4u8; }
            if a >= b { m = m | 8u8; }
            m
        }

        pub fn main() -> u16 {
            let mut acc: u16 = cold_cmp_helper(-10i16, 20i16) as u16;
            for i in 0u8..4u8 {
                let a: i16 = ((i as i16) -% 2i16) *% 10000i16;
                let b: i16 = 5000i16 -% ((i as i16) *% 4000i16);
                acc = acc +% (hot_cmp_helper(a, b) as u16);
            }
            acc +% (cold_cmp_helper(30000i16, -30000i16) as u16)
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
            !out.symbols.contains_key("unit_only_test")
                && !out.symbols.contains_key("test_only_helper"),
            "non-test build must drop #[test] roots and test-only helpers (release={is_release})"
        );
        let extract_fn = |name: &str| -> &str {
            let start = out.asm_listing.find(name).unwrap_or_else(|| {
                panic!("missing {name} in listing:\n{}", out.asm_listing)
            });
            let rest = &out.asm_listing[start..];
            let end = rest
                .find("\nhot_cmp_helper:")
                .or_else(|| rest.find("\ncold_cmp_helper:"))
                .or_else(|| rest.find("\nmain:"))
                .filter(|&e| e > 0)
                .unwrap_or(rest.len());
            &rest[..end]
        };
        assert!(
            !extract_fn("hot_cmp_helper:").contains("call __aun_cmp_s16"),
            "loop-reachable hot_cmp_helper must keep i16 compares inline:\n{}",
            extract_fn("hot_cmp_helper:")
        );
        assert!(
            extract_fn("cold_cmp_helper:").contains("call __aun_cmp_s16"),
            "cold_cmp_helper must still share __aun_cmp_s16:\n{}",
            extract_fn("cold_cmp_helper:")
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
            assert!(cpu.steps < 100_000, "Z80 timeout on #62 (release={is_release})");
            cpu.step(&mut hal);
        }
        assert_eq!(cpu.sp, 0xBFFF);
        results.push(cpu.hl());
    }
    assert_eq!(results[0], results[1], "debug/release mismatch on #62");
    assert_ne!(results[0], 0);
}

#[test]
fn z80_e2e_issue63_physics_ball_loop_chain_ptr_in_ix() {
    let src = r#"
        struct Ball {
            x: i16,
            y: i16,
            vx: i16,
            vy: i16,
            flags: u8,
            active: u8,
            kind: u8,
            pad: [u8; 22],
        }

        struct GState {
            cooldown: [u8; 15],
            ball_count: u8,
            balls: [Ball; 3],
        }

        struct WallSeg {
            x0: i16,
            x1: i16,
            y0: i16,
            y1: i16,
            active: u8,
            tag: u8,
        }

        struct Target {
            tx: i16,
            ty: i16,
            kind: u8,
            pts: u8,
        }

        static mut G_STATE: GState = GState {
            cooldown: [0u8; 15],
            ball_count: 0u8,
            balls: [
                Ball {
                    x: 0i16,
                    y: 0i16,
                    vx: 0i16,
                    vy: 0i16,
                    flags: 0u8,
                    active: 0u8,
                    kind: 0u8,
                    pad: [0u8; 22],
                };
                3
            ],
        };

        static mut WALL_SEGS: [WallSeg; 3] = [
            WallSeg { x0: 90i16, x1: 120i16, y0: 0i16, y1: 100i16, active: 1u8, tag: 0x04u8 },
            WallSeg { x0: 200i16, x1: 240i16, y0: 10i16, y1: 90i16, active: 0u8, tag: 0x08u8 },
            WallSeg { x0: 40i16, x1: 80i16, y0: 0i16, y1: 150i16, active: 1u8, tag: 0x10u8 },
        ];

        static mut TARGETS: [Target; 3] = [
            Target { tx: 60i16, ty: 20i16, kind: 1u8, pts: 5u8 },
            Target { tx: 100i16, ty: 40i16, kind: 2u8, pts: 9u8 },
            Target { tx: 220i16, ty: 50i16, kind: 1u8, pts: 3u8 },
        ];

        #[inline(never)]
        fn push_and_reflect(b: &mut Ball, tag: u8) {
            b.vx = 0i16 -% b.vx;
            b.vy = b.vy +% 1i16;
            b.flags = b.flags | tag;
        }

        #[inline(never)]
        fn damp_field(v: &mut i16) {
            if *v > 2i16 {
                *v = *v -% 1i16;
            }
        }

        // Low-count (2 accesses) on `G_STATE.balls[bi]`
        #[inline(never)]
        fn apply_crotch_gravity_bi(bi: u8) {
            let idx: u16 = bi as u16;
            G_STATE.balls[idx].vy = G_STATE.balls[idx].vy +% 2i16;
            G_STATE.balls[idx].y = G_STATE.balls[idx].y +% G_STATE.balls[idx].vy;
        }

        // Dual index `(bi, ti)` accessing `TARGETS[ti]` and `G_STATE.balls[bi]`
        #[inline(never)]
        fn hit_tgt_kind(bi: u8, ti: u8) -> u8 {
            let bidx: u16 = bi as u16;
            let tidx: u16 = ti as u16;
            if TARGETS[tidx].kind != 0u8 && G_STATE.balls[bidx].x >= TARGETS[tidx].tx {
                G_STATE.balls[bidx].flags = G_STATE.balls[bidx].flags | TARGETS[tidx].pts;
                return TARGETS[tidx].kind;
            }
            0u8
        }

        #[inline(never)]
        fn stage1_step_ball_bi(bi: u8) -> u16 {
            apply_crotch_gravity_bi(bi);
            let mut sum: u16 = 0u16;
            for ti in 0u8..3u8 {
                sum = sum +% (hit_tgt_kind(bi, ti) as u16);
            }
            sum
        }

        // Outer `G_STATE.balls[bi]` interleaved with inner `WALL_SEGS[wi]` `ix_static_elem`,
        // plus `&mut` whole-struct (`push_and_reflect`) and derived-field (`damp_field`) calls.
        #[inline(never)]
        fn collide_walls(bi: u8) -> u16 {
            let bidx: u16 = bi as u16;
            if G_STATE.balls[bidx].active == 0u8 {
                return 0u16;
            }
            G_STATE.balls[bidx].x = G_STATE.balls[bidx].x +% G_STATE.balls[bidx].vx;
            let mut hit_any: u8 = 0u8;
            for wi in 0u8..3u8 {
                let widx: u16 = wi as u16;
                if WALL_SEGS[widx].active != 0u8
                    && G_STATE.balls[bidx].x >= WALL_SEGS[widx].x0
                    && G_STATE.balls[bidx].x <= WALL_SEGS[widx].x1
                    && G_STATE.balls[bidx].y >= WALL_SEGS[widx].y0
                    && G_STATE.balls[bidx].y <= WALL_SEGS[widx].y1
                {
                    hit_any = hit_any | WALL_SEGS[widx].tag;
                }
            }
            if hit_any != 0u8 {
                push_and_reflect(&mut G_STATE.balls[bidx], hit_any);
            } else {
                damp_field(&mut G_STATE.balls[bidx].vx);
            }
            let out: u16 = (G_STATE.balls[bidx].x as u16) +% (G_STATE.balls[bidx].flags as u16);
            out
        }

        // Forwarding-only helper along the ball-loop chain
        #[inline(never)]
        fn step_ball_substep(bi: u8) -> u16 {
            let s: u16 = stage1_step_ball_bi(bi);
            s +% collide_walls(bi)
        }

        #[inline(never)]
        fn physics_step_frame() -> u16 {
            // 15-iteration cooldown loop walking `[u8; 15]` (disp == 0) that must NOT steal IX
            // away from the outer ball loop calling `step_ball_substep(bi)`.
            for ci in 0u8..15u8 {
                if G_STATE.cooldown[ci as u16] > 0u8 {
                    G_STATE.cooldown[ci as u16] = G_STATE.cooldown[ci as u16] -% 1u8;
                }
            }
            // Dynamic-bound outer ball loop
            let mut acc: u16 = 0u16;
            for bi in 0u8..G_STATE.ball_count {
                if G_STATE.balls[bi as u16].active != 0u8 {
                    acc = acc +% step_ball_substep(bi);
                }
            }
            acc
        }

        pub fn main() -> u16 {
            G_STATE.cooldown[1] = 3u8;
            G_STATE.cooldown[14] = 2u8;
            G_STATE.ball_count = 3u8;

            G_STATE.balls[0].active = 1u8;
            G_STATE.balls[0].x = 55i16;
            G_STATE.balls[0].y = 10i16;
            G_STATE.balls[0].vx = 10i16;
            G_STATE.balls[0].vy = 3i16;

            G_STATE.balls[1].active = 1u8;
            G_STATE.balls[1].x = 92i16;
            G_STATE.balls[1].y = 25i16;
            G_STATE.balls[1].vx = 6i16;
            G_STATE.balls[1].vy = -1i16;

            G_STATE.balls[2].active = 0u8;

            let r0: u16 = physics_step_frame();
            let r1: u16 = physics_step_frame();
            r0 +% (r1 << 1)
                +% (G_STATE.cooldown[1] as u16)
                +% (G_STATE.cooldown[14] as u16)
                +% (G_STATE.balls[0].flags as u16)
                +% (G_STATE.balls[1].flags as u16)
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
            let all_labels: Vec<&str> = [
                "push_and_reflect",
                "damp_field",
                "apply_crotch_gravity_bi",
                "hit_tgt_kind",
                "stage1_step_ball_bi",
                "collide_walls",
                "step_ball_substep",
                "physics_step_frame",
                "main",
                "__aun_startup_init",
            ]
            .into_iter()
            .collect();
            let slice_body = |fname: &str| -> String {
                let lbl = format!("{fname}:");
                let start = out
                    .asm_listing
                    .find(&lbl)
                    .unwrap_or_else(|| panic!("missing {lbl} in listing:\n{}", out.asm_listing));
                let rest = &out.asm_listing[start + lbl.len()..];
                let end = all_labels
                    .iter()
                    .filter(|&&other| other != fname)
                    .filter_map(|other| rest.find(&format!("\n{other}:")))
                    .min()
                    .unwrap_or(rest.len());
                rest[..end].to_string()
            };
            let hot_fns = [
                "step_ball_substep",
                "collide_walls",
                "stage1_step_ball_bi",
                "apply_crotch_gravity_bi",
                "hit_tgt_kind",
                "push_and_reflect",
            ];
            for fname in hot_fns {
                let body = slice_body(fname);
                assert!(
                    !body.contains("__aun_mul_a_33")
                        && !body.contains("__aun_mul_hl_33")
                        && !body.contains("ld de, __aun_ram + 64"),
                    "{fname} must avoid bi*33 base recomputation via ptr_in_ix:\n{body}"
                );
            }
            for ix_leaf_or_chain in [
                "step_ball_substep",
                "stage1_step_ball_bi",
                "apply_crotch_gravity_bi",
                "hit_tgt_kind",
            ] {
                let body = slice_body(ix_leaf_or_chain);
                assert!(
                    !body.contains("push ix") && !body.contains("pop ix"),
                    "{ix_leaf_or_chain} must inherit IX directly without push/pop ix:\n{body}"
                );
            }
            let cw_body = slice_body("collide_walls");
            assert!(
                cw_body.contains("push iy")
                    && cw_body.contains("ld iy, __aun_ram")
                    && cw_body.contains("pop iy")
                    && !cw_body.contains(", ix")
                    && cw_body.contains("call push_and_reflect")
                    && cw_body.contains("call damp_field"),
                "collide_walls must promote inner WALL_SEGS loop to IY while keeping outer IX live without RAM spills:\n{cw_body}"
            );
            let psf_body = slice_body("physics_step_frame");
            assert!(
                psf_body.contains("ld ix, __aun_ram + 64")
                    && psf_body.contains("ld de, 0x0021")
                    && psf_body.contains("add ix, de")
                    && psf_body.contains("call step_ball_substep"),
                "physics_step_frame must walk G_STATE.balls in IX and call step_ball_substep:\n{psf_body}"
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
                cpu.steps < 250_000,
                "Z80 timeout on #63 (release={is_release})"
            );
            cpu.step(&mut hal);
        }
        assert_eq!(cpu.sp, 0xBFFF);
        results.push(cpu.hl());
    }
    assert_eq!(results[0], results[1], "debug/release mismatch on #63");
    assert_eq!(results[0], 562);
}

#[test]
fn z80_e2e_issue64_inner_static_elem_multi_bb_no_outer_ix_spill_clobber() {
    let src = r#"
        struct Ball {
            x: i16,
            y: i16,
            vx: i16,
            vy: i16,
            flags: u8,
            active: u8,
            pad: [u8; 23],
        }

        struct GState {
            ball_count: u8,
            balls: [Ball; 2],
        }

        struct WallSeg {
            x0: i16,
            x1: i16,
            y0: i16,
            y1: i16,
            active: u8,
            tag: u8,
            bonus: u8,
        }

        static mut G_STATE: GState = GState {
            ball_count: 2u8,
            balls: [
                Ball {
                    x: 0i16,
                    y: 0i16,
                    vx: 0i16,
                    vy: 0i16,
                    flags: 0u8,
                    active: 0u8,
                    pad: [0u8; 23],
                };
                2
            ],
        };

        static mut WALL_SEGS: [WallSeg; 3] = [
            WallSeg { x0: 90i16, x1: 120i16, y0: 0i16, y1: 100i16, active: 1u8, tag: 0x04u8, bonus: 11u8 },
            WallSeg { x0: 200i16, x1: 240i16, y0: 10i16, y1: 90i16, active: 0u8, tag: 0x08u8, bonus: 22u8 },
            WallSeg { x0: 40i16, x1: 80i16, y0: 0i16, y1: 50i16, active: 1u8, tag: 0x10u8, bonus: 7u8 },
        ];

        static mut SEG_ORDER: [u8; 4] = [2u8, 0u8, 1u8, 0u8];

        #[inline(never)]
        fn push_and_reflect(b: &mut Ball, tag: u8) {
            b.vx = 0i16 -% b.vx;
            b.vy = b.vy +% 1i16;
            b.flags = b.flags | tag;
        }

        #[inline(never)]
        fn damp_field(v: &mut i16) {
            if *v > 2i16 {
                *v = *v -% 1i16;
            }
        }

        #[inline(never)]
        fn collide_walls_static_inner(bi: u8) -> u16 {
            let bidx: u16 = bi as u16;
            if G_STATE.balls[bidx].active == 0u8 {
                return 0u16;
            }
            G_STATE.balls[bidx].x = G_STATE.balls[bidx].x +% G_STATE.balls[bidx].vx;
            let mut bonus_acc: u16 = 0u16;
            for wi in 0u8..4u8 {
                let si: u16 = SEG_ORDER[wi as u16] as u16;
                if WALL_SEGS[si].active != 0u8 {
                    if G_STATE.balls[bidx].x >= WALL_SEGS[si].x0
                        && G_STATE.balls[bidx].x <= WALL_SEGS[si].x1
                    {
                        if G_STATE.balls[bidx].y >= WALL_SEGS[si].y0
                            && G_STATE.balls[bidx].y <= WALL_SEGS[si].y1
                        {
                            push_and_reflect(&mut G_STATE.balls[bidx], WALL_SEGS[si].tag);
                            bonus_acc = bonus_acc +% (WALL_SEGS[si].bonus as u16);
                        } else {
                            damp_field(&mut G_STATE.balls[bidx].vx);
                        }
                    }
                }
            }
            let out: u16 = bonus_acc
                +% (G_STATE.balls[bidx].x as u16)
                +% (G_STATE.balls[bidx].vx as u16)
                +% (G_STATE.balls[bidx].flags as u16);
            out
        }

        #[inline(never)]
        fn step_all() -> u16 {
            let mut acc: u16 = 0u16;
            for bi in 0u8..G_STATE.ball_count {
                if G_STATE.balls[bi as u16].active != 0u8 {
                    acc = acc +% collide_walls_static_inner(bi);
                }
            }
            acc
        }

        pub fn main() -> u16 {
            G_STATE.balls[0].active = 1u8;
            G_STATE.balls[0].x = 55i16;
            G_STATE.balls[0].y = 20i16;
            G_STATE.balls[0].vx = 10i16;
            G_STATE.balls[0].vy = 3i16;

            G_STATE.balls[1].active = 1u8;
            G_STATE.balls[1].x = 92i16;
            G_STATE.balls[1].y = 120i16;
            G_STATE.balls[1].vx = 8i16;
            G_STATE.balls[1].vy = -1i16;

            let r0: u16 = step_all();
            let r1: u16 = step_all();
            let total: u16 = r0 +% (r1 << 1);
            total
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
            let start = out
                .asm_listing
                .find("collide_walls_static_inner:")
                .expect("missing collide_walls_static_inner");
            let rest = &out.asm_listing[start..];
            let end = rest
                .find("\nstep_all:")
                .or_else(|| rest.find("\nmain:"))
                .unwrap_or(rest.len());
            let body = &rest[..end];
            // With #74, the inner WALL_SEGS pointer is promoted to IY so outer IX stays live
            // without any RAM spill (`ld (...), ix`) or extra `push ix` around the loop.
            assert!(
                body.contains("push iy") && body.contains("pop iy") && !body.contains(", ix"),
                "expected inner IY promotion without outer IX RAM spill in collide_walls_static_inner:\n{body}"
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
                cpu.steps < 250_000,
                "Z80 timeout on #64 (release={is_release})"
            );
            cpu.step(&mut hal);
        }
        assert_eq!(cpu.sp, 0xBFFF);
        results.push(cpu.hl());
    }
    assert_eq!(results[0], results[1], "debug/release mismatch on #64");
    assert_eq!(results[0], 580);
}

#[test]
fn z80_e2e_issue67_3_bitor_zero_chain_and_ix_de_hl() {
    let src = r#"
        struct Spring {
            dx: i16,
            dy: i16,
            vx: i16,
            vy: i16,
        }

        static mut SP_A: Spring = Spring { dx: 0i16, dy: 0i16, vx: 0i16, vy: 0i16 };
        static mut SP_B: Spring = Spring { dx: 4i16, dy: -2i16, vx: 3i16, vy: 1i16 };

        fn combine(a: i16, b: i16) -> i16 {
            a +% b +% b
        }

        pub fn step_spring(s: &mut Spring) -> i16 {
            if (s.dx | s.dy | s.vx | s.vy) == 0i16 {
                return 0i16;
            }
            let r: i16 = combine(s.dx, s.vx);
            s.dx = r;
            r +% s.dy +% s.vy
        }

        pub fn main() -> u16 {
            let r0: i16 = step_spring(&mut SP_A);
            let r1: i16 = step_spring(&mut SP_B);
            (r0 +% r1) as u16
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("compile_z80");

    let start = out
        .asm_listing
        .find("step_spring:")
        .expect("missing step_spring");
    let rest = &out.asm_listing[start..];
    let end = rest.find("\nmain:").unwrap_or(rest.len());
    let body = &rest[..end];

    // Verify 4-way i16 OR-zero check folds directly into `ld a, (ix+0); or (ix+1); ... or (ix+7)`!
    assert!(
        body.contains("ld a, (ix + 0)")
            && body.contains("or (ix + 1)")
            && body.contains("or (ix + 7)"),
        "expected direct 8-byte IX OR-chain in step_spring:\n{body}"
    );
    assert!(
        !body.contains("ex de, hl"),
        "expected zero redundant `ex de, hl` round-trips in step_spring:\n{body}"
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
        assert!(cpu.steps < 50_000, "Z80 timeout on #67-3");
        cpu.step(&mut hal);
    }
    // SP_A: all zero => 0
    // SP_B: combine(4, 3) = 4 + 3 + 3 = 10; 10 + (-2) + 1 = 9
    assert_eq!(cpu.hl(), 9);
}

#[test]
fn z80_e2e_issue87_budget_bounds_compiler_generated_loops() {
    // (label, per-site declarations, body). `@` is the site number. With four identical sites
    // the outliner moves the loop counter setup into a shared helper; a single site keeps it.
    let cases: &[(&str, &str, &str)] = &[
        ("u16 mul", "static mut A@: u16 = 0u16; static mut B@: u16 = 0u16;", "A@ = A@ *% B@;"),
        ("u16 x u8 mul", "static mut A@: u16 = 0u16; static mut B@: u8 = 0u8; static mut R@: u32 = 0u32;",
         "R@ = (A@ as u32) *% (B@ as u32);"),
        ("fixed div, frac 5", "static mut A@: fixed<i16, 5> = 1.0;", "A@ = A@ / A@;"),
        ("fixed div, frac 11", "static mut A@: fixed<i16, 11> = 1.0;", "A@ = A@ / A@;"),
        ("u32 shl 13", "static mut A@: u32 = 0u32;", "A@ = A@ << 13u32;"),
        ("u8 shl variable", "static mut A@: u8 = 0u8; static mut N@: u8 = 0u8;", "A@ = A@ << N@;"),
        ("u16 shr variable", "static mut A@: u16 = 0u16; static mut N@: u16 = 0u16;", "A@ = A@ >> N@;"),
        ("u32 shl variable", "static mut A@: u32 = 0u32; static mut N@: u32 = 0u32;", "A@ = A@ << N@;"),
    ];
    let source = |decls: &str, body: &str, sites: usize| -> String {
        let mut src = String::new();
        for i in 1..=sites {
            src.push_str(&format!(
                "{}\n#[inline(never)]\n#[budget(60000T)]\nfn f{i}() {{ {} }}\n",
                decls.replace('@', &i.to_string()),
                body.replace('@', &i.to_string())
            ));
        }
        let calls: String = (1..=sites).map(|i| format!("f{i}(); ")).collect();
        src.push_str(&format!("pub fn main() {{ {calls}}}\n"));
        src
    };
    for &(label, decls, body) in cases {
        let prog = aun_front::compile_str(0, &source(decls, body, 4)).expect("front");
        let single = aun_front::compile_str(0, &source(decls, body, 1)).expect("front");
        for (mode, opts) in [("debug", CompileOptions::debug()), ("release", CompileOptions::release())] {
            let out = aun_z80::compile_z80_with_options(&prog, &[], opts)
                .unwrap_or_else(|e| panic!("{label} [{mode}]: {e}"));
            let mut cpu = Z80::new();
            let mut hal = MockHal::default();
            cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
                .copy_from_slice(&out.resident_bin);
            // All-ones operands: every multiplier bit set, and the largest shift count.
            for g in &out.globals {
                for i in 0..g.size {
                    cpu.write8(g.addr + i, 0xFF);
                }
            }
            cpu.sp = 0xF000;
            cpu.write8(0xFFFF, 0x76);
            cpu.push16(0xFFFF);
            cpu.pc = out.symbols["f1"];
            while !cpu.halted {
                assert!(cpu.steps < 100_000, "timeout: {label} [{mode}]");
                cpu.step(&mut hal);
            }
            // The trailing HALT sentinel is not part of `f1`.
            let measured = cpu.tstates - 4;
            let bound = u64::from(out.fn_wcet_tstates["f1"]);
            assert!(measured <= bound, "{label} [{mode}]: measured {measured} T > bound {bound} T");
            // Outlining may only add its own call and return overhead to the bound.
            let (_, single_opts) = [
                ("debug", CompileOptions::debug()),
                ("release", CompileOptions::release()),
            ]
            .into_iter()
            .find(|(m, _)| *m == mode)
            .unwrap();
            let one = aun_z80::compile_z80_with_options(&single, &[], single_opts)
                .unwrap_or_else(|e| panic!("{label} [{mode}] single: {e}"));
            let one_bound = u64::from(one.fn_wcet_tstates["f1"]);
            // Debug arithmetic guards add further outlining opportunities and calls.
            let outline_allowance = if mode == "debug" { 600 } else { 120 };
            assert!(
                bound >= one_bound && bound <= one_bound + outline_allowance,
                "{label} [{mode}]: bound {bound} T with shared helpers, {one_bound} T without"
            );
        }
    }
}

#[test]
fn z80_e2e_issue87_budget_bounds_pool_scan_loops() {
    // Capacities on both sides of the single-byte bitmap specialization.
    for cap in [4u16, 8, 16, 20] {
        let src = format!(
            "struct E {{ v: u8 }}\nstatic mut P: Pool<E, {cap}>;\n\
             #[inline(never)]\n#[budget(60000T)]\n\
             fn f() {{ let h: Handle<E> = P.alloc(E {{ v: 1u8 }}); {{ let e: &mut E = P.get_mut(h); e.v = 2u8; }} P.free(h); }}\n\
             pub fn main() {{ f(); }}\n"
        );
        let prog = aun_front::compile_str(0, &src).expect("front");
        for (mode, opts) in [("debug", CompileOptions::debug()), ("release", CompileOptions::release())] {
            let out = aun_z80::compile_z80_with_options(&prog, &[], opts)
                .unwrap_or_else(|e| panic!("cap {cap} [{mode}]: {e}"));
            let mut cpu = Z80::new();
            let mut hal = MockHal::default();
            cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
                .copy_from_slice(&out.resident_bin);
            // Every slot but the last is taken, so the scan runs its full length. The alive
            // bitmap follows the `cap` one-byte elements.
            let pool = out.globals.iter().find(|g| g.name == "P").unwrap().addr;
            for slot in 0..cap - 1 {
                let byte = pool + cap + slot / 8;
                let v = cpu.ram[byte as usize] | (1 << (slot % 8));
                cpu.write8(byte, v);
            }
            cpu.sp = 0xF000;
            cpu.write8(0xFFFF, 0x76);
            cpu.push16(0xFFFF);
            cpu.pc = out.symbols["f"];
            while !cpu.halted {
                assert!(cpu.steps < 100_000, "timeout: cap {cap} [{mode}]");
                cpu.step(&mut hal);
            }
            assert_eq!(cpu.sp, 0xF000, "stack imbalance: cap {cap} [{mode}]");
            assert_eq!(cpu.ram[(pool + cap - 1) as usize], 2, "last slot not used: cap {cap} [{mode}]");
            let measured = cpu.tstates - 4;
            let bound = u64::from(out.fn_wcet_tstates["f"]);
            assert!(measured <= bound, "cap {cap} [{mode}]: measured {measured} T > bound {bound} T");
            // Loose upper limit: catches a scan bounded far above the capacity.
            assert!(
                bound <= measured * 2,
                "cap {cap} [{mode}]: bound {bound} T is far above the measured {measured} T"
            );
        }
    }
}

#[test]
fn z80_e2e_issue84_interrupt_preserves_iy() {
    for (ty, zero, op, helper, a, b, expected) in [
        ("u32", "0u32", "*%", "__aun_mul32", 7u32, 9u32, 63u32),
        ("u32", "0u32", "/", "__aun_udiv32", 81, 9, 9),
        ("i32", "0i32", "/", "__aun_sdiv32", (-81i32) as u32, 9, (-9i32) as u32),
    ] {
        let src = format!(r#"
            target t : z80 {{
                space MainRam @ 0x0100..0x7FFF;
                stack MainStack @ 0x7E00..0x7FFF;
                interrupt_controller Pic {{
                    disable => asm!("di");
                    enable => asm!("ei");
                    source Vrtc @ im2(0x7D00);
                }}
            }}
            #[owned_by(Vrtc)] static mut A: {ty} = {zero};
            #[owned_by(Vrtc)] static mut B: {ty} = {zero};
            #[owned_by(Vrtc)] static mut R: {ty} = {zero};
            #[interrupt(Vrtc)] fn on_vrtc() {{ R = A {op} B; }}
            pub fn main() {{}}
        "#);
        let prog = aun_front::compile_str(0, &src).expect("front");
        for opts in [CompileOptions::debug(), CompileOptions::release()] {
            let out = aun_z80::compile_z80_with_options(&prog, &[], opts).expect("z80");
            assert!(out.asm_listing.contains(&format!("call {helper}")));
            let mut cpu = Z80::new();
            let mut hal = MockHal::default();
            cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
                .copy_from_slice(&out.resident_bin);
            let addr = |name: &str| out.globals.iter().find(|g| g.name == name).unwrap().addr as usize;
            cpu.ram[addr("A")..addr("A") + 4].copy_from_slice(&a.to_le_bytes());
            cpu.ram[addr("B")..addr("B") + 4].copy_from_slice(&b.to_le_bytes());
            cpu.iy = 0x1234;
            cpu.ix = 0x5678;
            cpu.set_bc(0xABCD);
            cpu.set_de(0x9876);
            cpu.a = 0x42;
            cpu.f = 0xA5;
            cpu.call(&mut hal, out.symbols["on_vrtc"], 0xFEDC, 100_000);
            assert_eq!(cpu.iy, 0x1234, "{ty} {op}: ISR must restore IY");
            assert_eq!(cpu.ix, 0x5678);
            assert_eq!(cpu.bc(), 0xABCD);
            assert_eq!(cpu.de(), 0x9876);
            assert_eq!(cpu.hl(), 0xFEDC);
            assert_eq!(cpu.a, 0x42);
            assert_eq!(cpu.f, 0xA5);
            assert_eq!(cpu.sp, 0xF000);
            assert!(cpu.iff1);
            assert_eq!(&cpu.ram[addr("R")..addr("R") + 4], &expected.to_le_bytes());
        }
    }
}

#[test]
fn z80_e2e_issue82_rejects_unimplemented_fixed32_mul_and_div() {
    for base in ["i32", "u32"] {
        for frac in [1, 16, 31] {
            for op in ["*", "*%", "*|", "/"] {
                for rhs in ["B", "0.0"] {
                    let src = format!("static mut A: fixed<{base}, {frac}> = 0.0; static mut B: fixed<{base}, {frac}> = 0.0; pub fn main() {{ A = A {op} {rhs}; }}");
                    let prog = aun_front::compile_str(0, &src).expect("front");
                    for opts in [CompileOptions::debug(), CompileOptions::release()] {
                        let bin_err = aun_z80::compile_z80_with_options(&prog, &[], opts.clone()).unwrap_err();
                        let sdas_err = compile_z80_sdasz80("fixed32", &prog, opts).unwrap_err();
                        for err in [bin_err, sdas_err] {
                            assert!(err.contains("64-bit intermediate is required"), "{err}");
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn z80_e2e_issue78_fixed_multiply_matches_the_widened_product() {
    // Values around every byte boundary and both signs, plus a pseudo-random spread.
    let mut values = vec![
        0u16, 1, 2, 0x007F, 0x0080, 0x00FF, 0x0100, 0x0101, 0x0180, 0x0200, 0x7F00, 0x7FFF,
        0x8000, 0x8001, 0xFE00, 0xFF00, 0xFF01, 0xFF7F, 0xFF80, 0xFFFF,
    ];
    let mut seed = 0x1234u16;
    for _ in 0..24 {
        seed = seed.wrapping_mul(25173).wrapping_add(13849);
        values.push(seed);
    }
    for frac in 1u32..=8 {
        for signed in [false, true] {
            let ty = format!("fixed<{}, {frac}>", if signed { "i16" } else { "u16" });
            let src = format!(
                "static mut A: {ty};\nstatic mut B: {ty};\nstatic mut R: {ty};\n\
                 pub fn main() {{ R = A *% B; }}\n"
            );
            let p = aun_front::compile_str(0, &src).expect("front");
            let out = aun_z80::compile_z80_with_options(&p, &[], CompileOptions::release())
                .expect("z80");
            assert!(out.asm_listing.contains("call __aun_mulfix_"));
            assert!(!out.asm_listing.contains("__aun_mulu16_32"), "wide helper still linked");
            let mut cpu = Z80::new();
            let mut hal = MockHal::default();
            cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
                .copy_from_slice(&out.resident_bin);
            let addr = |name: &str| out.globals.iter().find(|g| g.name == name).unwrap().addr;
            let bound = u64::from(out.fn_wcet_tstates["main"]);
            for &a in &values {
                for &b in &values {
                    for (name, v) in [("A", a), ("B", b)] {
                        cpu.write8(addr(name), v as u8);
                        cpu.write8(addr(name) + 1, (v >> 8) as u8);
                    }
                    cpu.halted = false;
                    let before = cpu.tstates;
                    cpu.call(&mut hal, out.symbols["main"], 0, 10_000);
                    assert!(cpu.tstates - before <= bound + 4, "{ty}: {a:04X} * {b:04X}");
                    let got = u16::from_le_bytes([cpu.read8(addr("R")), cpu.read8(addr("R") + 1)]);
                    let want = if signed {
                        ((i64::from(a as i16) * i64::from(b as i16)) >> frac) as u16
                    } else {
                        ((u64::from(a) * u64::from(b)) >> frac) as u16
                    };
                    assert_eq!(got, want, "{ty}: {a:04X} * {b:04X}");
                }
            }
        }
    }
}

#[test]
fn z80_e2e_issue72_loop_carried_values_survive_slot_coalescing() {
    // Shapes where merging a header slot with a latch slot would be wrong if the live
    // ranges were judged badly: swaps, uses of the previous value after an update,
    // several `continue`s, `break`, and nesting.
    let src = r#"
        static mut DATA: [u8; 16];
        static mut OUT: [u16; 13];
        #[inline(never)]
        fn walk(n: u8, seed: u16) {
            let mut a: u16 = seed;
            let mut b: u16 = 3u16;
            let mut last: u8 = 0u8;
            let mut prev: u8 = 7u8;
            let mut best: u8 = 0u8;
            let mut trail: u16 = 0u16;
            for i in 0u8..n {
                let v: u8 = DATA[i];
                if v & 1u8 == 0u8 { continue; }
                if v > 200u8 { let t: u16 = a; a = b; b = t; continue; }
                if v == 99u8 { break; }
                prev = last;
                last = v;
                if v > best { best = v; }
                trail = trail *% 3u16 +% (prev as u16);
                let old: u16 = a;
                a = a +% (v as u16);
                b = b ^ old;
            }
            OUT[0] = a;
            OUT[1] = b;
            OUT[2] = last as u16;
            OUT[3] = prev as u16;
            OUT[4] = best as u16;
            OUT[5] = trail;
        }
        #[inline(never)]
        fn nested(n: u8) {
            let mut sum: u16 = 0u16;
            let mut keep: u16 = 1u16;
            for i in 0u8..n {
                for j in 0u8..n {
                    if DATA[j] < DATA[i] { continue; }
                    keep = keep +% sum;
                    sum = sum +% (DATA[j] as u16);
                }
                if DATA[i] & 2u8 == 0u8 { continue; }
                keep = keep ^ (i as u16);
            }
            OUT[6] = sum;
            OUT[7] = keep;
        }
        // Header slots copied into each other that are live at the same time.
        #[inline(never)]
        fn swaps(n: u8, p0: u16, q0: u16) {
            let mut p: u16 = p0;
            let mut q: u16 = q0;
            let mut r: u16 = 5u16;
            for i in 0u8..n {
                let t: u16 = p;
                p = q;
                q = r;
                r = t;
            }
            OUT[8] = p;
            OUT[9] = q;
            OUT[10] = r;
            let mut lag: u16 = 0u16;
            let mut x: u16 = p0;
            let mut k: u8 = 0u8;
            while k < n {
                let t: u16 = lag;
                lag = x;
                x = t +% 1u16;
                k = k +% 1u8;
            }
            OUT[11] = lag;
            OUT[12] = x;
        }
        pub fn main() {
            swaps(DATA[0] & 15u8, 100u16, 200u16);
            walk(16u8, 11u16);
            nested(16u8);
        }
    "#;
    let p = aun_front::compile_str(0, src).expect("front");
    for (mode, opts) in [("debug", CompileOptions::debug()), ("release", CompileOptions::release())] {
        let out = aun_z80::compile_z80_with_options(&p, &[], opts)
            .unwrap_or_else(|e| panic!("[{mode}]: {e}"));
        let addr = |name: &str| out.globals.iter().find(|g| g.name == name).unwrap().addr;
        let mut seed = 0x35u8;
        for round in 0..200 {
            let mut data = [0u8; 16];
            for v in &mut data {
                seed = seed.wrapping_mul(141).wrapping_add(29);
                *v = if seed % 31 == 0 { 99 } else { seed.rotate_left(3) };
            }
            let mut a = 11u16;
            let (mut b, mut last, mut prev, mut best, mut trail) = (3u16, 0u8, 7u8, 0u8, 0u16);
            for &v in &data {
                if v & 1 == 0 { continue; }
                if v > 200 { std::mem::swap(&mut a, &mut b); continue; }
                if v == 99 { break; }
                prev = last;
                last = v;
                best = best.max(v);
                trail = trail.wrapping_mul(3).wrapping_add(u16::from(prev));
                let old = a;
                a = a.wrapping_add(u16::from(v));
                b ^= old;
            }
            let (mut sum, mut keep) = (0u16, 1u16);
            for i in 0..16 {
                for j in 0..16 {
                    if data[j] < data[i] { continue; }
                    keep = keep.wrapping_add(sum);
                    sum = sum.wrapping_add(u16::from(data[j]));
                }
                if data[i] & 2 == 0 { continue; }
                keep ^= i as u16;
            }
            let n = data[0] & 15;
            let (mut p_, mut q, mut r) = (100u16, 200u16, 5u16);
            let (mut lag, mut x) = (0u16, 100u16);
            for _ in 0..n {
                (p_, q, r) = (q, r, p_);
                (lag, x) = (x, lag.wrapping_add(1));
            }
            let want = [
                a, b, u16::from(last), u16::from(prev), u16::from(best), trail, sum, keep,
                p_, q, r, lag, x,
            ];

            let mut cpu = Z80::new();
            let mut hal = MockHal::default();
            cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
                .copy_from_slice(&out.resident_bin);
            let base = addr("DATA") as usize;
            cpu.ram[base..base + 16].copy_from_slice(&data);
            cpu.call(&mut hal, out.symbols["main"], 0, 500_000);
            for (i, w) in want.iter().enumerate() {
                let at = addr("OUT") + 2 * i as u16;
                let got = u16::from_le_bytes([cpu.read8(at), cpu.read8(at + 1)]);
                assert_eq!(got, *w, "[{mode}] round {round} OUT[{i}] data {data:?}");
            }
        }
    }
}

#[test]
fn z80_e2e_issue73_constant_countdowns_use_a_byte_counter() {
    for n in [0u16, 1, 2, 4, 100, 254, 255, 256, 257, 600] {
        let src = format!(
            r#"
            static mut CALLS: u16;
            static mut PLAIN: u16;
            static mut NESTED: u16;
            #[inline(never)]
            fn tick() {{ CALLS = CALLS +% 1u16; }}
            #[inline(never)]
            fn with_call() {{ for i in 0u16..{n}u16 {{ tick(); }} }}
            #[inline(never)]
            fn without_call() {{ for i in 0u16..{n}u16 {{ PLAIN = PLAIN +% 3u16; }} }}
            #[inline(never)]
            fn nested() {{
                for i in 0u16..5u16 {{
                    for j in 0u16..{n}u16 {{ NESTED = NESTED +% 1u16; }}
                    tick();
                }}
            }}
            pub fn main() {{
                CALLS = 0u16;
                PLAIN = 0u16;
                NESTED = 0u16;
                with_call();
                without_call();
                nested();
            }}
        "#
        );
        let p = aun_front::compile_str(0, &src).expect("front");
        for (mode, opts) in [("debug", CompileOptions::debug()), ("release", CompileOptions::release())] {
            let out = aun_z80::compile_z80_with_options(&p, &[], opts)
                .unwrap_or_else(|e| panic!("n={n} [{mode}]: {e}"));
            if mode == "release" && (1..=256).contains(&n) {
                let listing = &out.asm_listing;
                let body = &listing[listing.find("with_call:").expect("with_call")..];
                let body = &body[..body.find("\n\n").unwrap_or(body.len())];
                assert!(!body.contains("dec bc"), "n={n}: byte counter expected:\n{body}");
                if n == 256 {
                    assert!(
                        body.contains("dec b") || body.contains("dec c") || body.contains("djnz"),
                        "256 iterations must use a byte counter too:\n{body}"
                    );
                    assert!(!body.contains("0x0100"), "encode 256 as zero:\n{body}");
                }
            }
            let mut cpu = Z80::new();
            let mut hal = MockHal::default();
            cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
                .copy_from_slice(&out.resident_bin);
            let addr = |name: &str| out.globals.iter().find(|g| g.name == name).unwrap().addr;
            cpu.call(&mut hal, out.symbols["main"], 0, 2_000_000);
            let read16 = |a: u16| u16::from_le_bytes([cpu.read8(a), cpu.read8(a + 1)]);
            assert_eq!(read16(addr("CALLS")), n.wrapping_add(5), "n={n} [{mode}]");
            assert_eq!(read16(addr("PLAIN")), n.wrapping_mul(3), "n={n} [{mode}]");
            assert_eq!(read16(addr("NESTED")), n.wrapping_mul(5), "n={n} [{mode}]");
        }
    }
}

#[test]
fn z80_e2e_issue80_inlined_reference_parameters_use_ix() {
    let src = r#"
        struct Ball { active: u8, x: u16, y: u16, vx: u16, vy: u16, tag: u8 }
        static mut BALLS: [Ball; 3];
        static mut OTHER: [Ball; 3];
        fn step(b: &mut Ball) {
            b.vy = b.vy +% 64u16;
            b.y = b.y +% (b.vy >> 2u16);
        }
        fn blend(a: &mut Ball, c: &Ball) {
            a.x = a.x +% c.vx;
            if c.active == 1u8 { a.tag = a.tag +% c.tag; } else { a.vx = a.vx +% 7u16; }
        }
        fn outer(b: &mut Ball) { step(b); b.x = b.x ^ b.y; }
        pub fn step_all() { for i in 0u16..3u16 { step(&mut BALLS[i]); } }
        pub fn main() {
            step_all();
            for i in 0u16..3u16 { blend(&mut BALLS[i], &OTHER[i]); }
            for i in 0u16..3u16 { outer(&mut BALLS[i]); }
        }
    "#;
    let p = aun_front::compile_str(0, src).expect("front");
    for (mode, opts) in [("debug", CompileOptions::debug()), ("release", CompileOptions::release())] {
        let out = aun_z80::compile_z80_with_options(&p, &[], opts)
            .unwrap_or_else(|e| panic!("[{mode}]: {e}"));
        if mode == "release" {
            let listing = &out.asm_listing;
            let body = &listing[listing.find("step_all:").expect("step_all")..];
            let body = &body[..body.find("\n\n").unwrap_or(body.len())];
            assert!(body.contains("(ix + 7)"), "inlined `&mut` field access through IX:\n{body}");
        }
        let mut cpu = Z80::new();
        let mut hal = MockHal::default();
        cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
            .copy_from_slice(&out.resident_bin);
        let addr = |name: &str| out.globals.iter().find(|g| g.name == name).unwrap().addr;
        // Ball is 10 bytes: active, x, y, vx, vy, tag.
        let (balls, other) = (addr("BALLS"), addr("OTHER"));
        let put16 = |cpu: &mut Z80, a: u16, v: u16| {
            cpu.write8(a, v as u8);
            cpu.write8(a + 1, (v >> 8) as u8);
        };
        let mut want = Vec::new();
        for i in 0..3u16 {
            let (x, y, vx, vy, tag) = (100 * i, 900 + i, 5 + i, 0xFF00 + i, 3 + i as u8);
            let (active, ovx, otag) = ((i % 2) as u8, 11 * (i + 1), 40 + i as u8);
            let b = balls + 10 * i;
            put16(&mut cpu, b + 1, x);
            put16(&mut cpu, b + 3, y);
            put16(&mut cpu, b + 5, vx);
            put16(&mut cpu, b + 7, vy);
            cpu.write8(b + 9, tag);
            cpu.write8(other + 10 * i, active);
            put16(&mut cpu, other + 10 * i + 5, ovx);
            cpu.write8(other + 10 * i + 9, otag);

            let mut vy = vy.wrapping_add(64);
            let mut y = y.wrapping_add(vy >> 2);
            let mut x = x.wrapping_add(ovx);
            let (mut tag, mut vx) = (tag, vx);
            if active == 1 { tag = tag.wrapping_add(otag); } else { vx = vx.wrapping_add(7); }
            vy = vy.wrapping_add(64);
            y = y.wrapping_add(vy >> 2);
            x ^= y;
            want.push((x, y, vx, vy, tag));
        }
        cpu.call(&mut hal, out.symbols["main"], 0, 100_000);
        let read16 = |a: u16| u16::from_le_bytes([cpu.read8(a), cpu.read8(a + 1)]);
        for (i, w) in want.iter().enumerate() {
            let b = balls + 10 * i as u16;
            let got = (read16(b + 1), read16(b + 3), read16(b + 5), read16(b + 7), cpu.read8(b + 9));
            assert_eq!(got, *w, "[{mode}] ball {i}");
        }
    }
}

#[test]
fn z80_e2e_issue78_fixed_multiply_fast_path_costs() {
    let source = "static mut A:q8_8; static mut B:q8_8; static mut R:q8_8; pub fn main(){R=A*%B;}";
    let p = aun_front::compile_str(0, source).unwrap();
    let out = aun_z80::compile_z80_with_options(&p, &[], CompileOptions::release()).unwrap();
    // Helper includes unrolled 8x8 and 8x16 fast paths (~275 B once), trading a one-time
    // helper cost for 4-7 B saved at every call site (HL/DE -> HL ABI).
    assert!(out.resident_bin.len() <= 305, "helper code-size regression: {}", out.resident_bin.len());
    assert!(out.fn_wcet_tstates["main"] <= 1300);
    assert!(out.max_stack_bytes.expect("complete final-code stack bound") <= 8);
    let addr = |name: &str| out.globals.iter().find(|g| g.name == name).unwrap().addr;
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    let mut run = |a: u16, b: u16| {
        for (name, v) in [("A", a), ("B", b)] {
            cpu.write8(addr(name), v as u8);
            cpu.write8(addr(name) + 1, (v >> 8) as u8);
        }
        let cycles = cpu.call(&mut hal, out.symbols["main"], 0, 10000);
        let got = u16::from_le_bytes([cpu.read8(addr("R")), cpu.read8(addr("R") + 1)]);
        let want = ((i64::from(a as i16) * i64::from(b as i16)) >> 8) as u16;
        assert_eq!(got, want, "{a:04x} * {b:04x}");
        cycles
    };
    for (a, b) in [
        (0, 0x180),
        (0x80, 0x180),
        (0x100, 0x180),
        (0xff00, 0x180),
        (0xffff, 0x180),
        (0x7fff, 0x7fff),
        (0x8000, 0x8000),
        (0x101, 0x101),
        (0xff, 0xff),
    ] {
        let old_wide = match (a, b) {
            (0, _) => 686,
            (0x80, _) => 699,
            (0x100, _) => 1172,
            (0xff00, _) => 1252,
            (0xffff, _) => 779,
            (0x7fff, _) => 1438,
            (0x8000, _) => 1210,
            (0x101, _) => 1190,
            (0xff, _) => 790,
            _ => unreachable!(),
        };
        let cycles = run(a, b);
        assert!(
            cycles <= old_wide,
            "{a:04x} * {b:04x}: {cycles} > {old_wide}"
        );
    }
    let small = [
        0, 1, 0x20, 0x40, 0x80, 0xc0, 0x100, 0x180, 0x200, 0x300, 0x3ff, 0xffe0, 0xff80, 0xff00,
        0xfe80, 0xfe00, 0xfd00, 0xfc01,
    ];
    let (mut total, mut worst) = (0, 0);
    for a in small {
        for b in small {
            let c = run(a, b);
            total += c;
            worst = worst.max(c);
        }
    }
    assert!(
        total <= 160_000,
        "small-value total {total} exceeds fast-path 24-bit helper budget"
    );
    assert!(worst <= 900, "small-value worst {worst} exceeds budget");
}

#[test]
fn z80_e2e_issue78_fixed_multiply_const_shift_add_and_call_site_abi() {
    // Verify inline shift/add for negative powers of two and two-term power-of-two constants
    // matches exact floor rounding across boundary and signed/unsigned inputs, without calling
    // `__aun_mulfix_*`.
    let cases: &[(&str, bool, u32, &str, i64)] = &[
        ("q8_8", true, 8, "-1.0q8_8", -256),
        ("q8_8", true, 8, "-0.5q8_8", -128),
        ("q8_8", true, 8, "-2.0q8_8", -512),
        ("q8_8", true, 8, "0.75q8_8", 192),
        ("q8_8", true, 8, "-0.75q8_8", -192),
        ("q8_8", true, 8, "0.875q8_8", 224),
        ("q8_8", true, 8, "1.25q8_8", 320),
        ("q8_8", true, 8, "1.5q8_8", 384),
        ("q8_8", true, 8, "-1.5q8_8", -384),
        ("q8_8", true, 8, "3.0q8_8", 768),
        ("q8_8", true, 8, "-3.0q8_8", -768),
        ("fixed<u16, 8>", false, 8, "0.75", 192),
        ("fixed<u16, 8>", false, 8, "1.5", 384),
        ("fixed<u16, 8>", false, 8, "3.0", 768),
        ("q10_6", true, 6, "0.75q10_6", 48),
        ("q10_6", true, 6, "-0.5q10_6", -32),
    ];
    let inputs: &[u16] = &[
        0x0000, 0x0001, 0x0002, 0x007F, 0x0080, 0x00FF, 0x0100, 0x0180, 0x1234, 0x7FFF, 0x8000,
        0x8001, 0xFE80, 0xFF00, 0xFF80, 0xFFFE, 0xFFFF,
    ];
    for &(ty, signed, frac, lit, raw_c) in cases {
        let src = format!(
            "const K: {ty} = {lit};\nstatic mut X: {ty};\nstatic mut R: {ty};\n\
             pub fn main() {{ R = X *% K; }}\n"
        );
        let p = aun_front::compile_str(0, &src).expect("front");
        let out = aun_z80::compile_z80_with_options(&p, &[], CompileOptions::release()).expect("z80");
        assert!(
            !out.asm_listing.contains("__aun_mulfix_"),
            "{ty} * {lit} should inline shift/add:\n{}",
            out.asm_listing
        );
        let addr = |name: &str| out.globals.iter().find(|g| g.name == name).unwrap().addr;
        let mut cpu = Z80::new();
        let mut hal = MockHal::default();
        cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
            .copy_from_slice(&out.resident_bin);
        for &x in inputs {
            cpu.write8(addr("X"), x as u8);
            cpu.write8(addr("X") + 1, (x >> 8) as u8);
            cpu.call(&mut hal, out.symbols["main"], 0, 10_000);
            let got = u16::from_le_bytes([cpu.read8(addr("R")), cpu.read8(addr("R") + 1)]);
            let want = if signed {
                ((i64::from(x as i16) * raw_c) >> frac) as u16
            } else {
                ((u64::from(x) * (raw_c as u64)) >> frac) as u16
            };
            assert_eq!(got, want, "{ty}: {x:04X} * {lit}");
        }
    }

    // Verify call-site ABI uses HL/DE directly without `push hl; pop bc` or `ld h, l; ld l, d`.
    let chain_src = r#"
        static mut A: q8_8;
        static mut B: q8_8;
        static mut C: q8_8;
        static mut R: q8_8;
        pub fn main() {
            R = (A *% B) *% C;
        }
    "#;
    let p = aun_front::compile_str(0, chain_src).expect("front");
    let out = aun_z80::compile_z80_with_options(&p, &[], CompileOptions::release()).expect("z80");
    let main_asm = out
        .asm_listing
        .split("__aun_mulfix_s16:")
        .next()
        .unwrap_or(&out.asm_listing);
    assert!(
        !main_asm.contains("pop bc"),
        "q8_8 call site should not stage via push/pop bc:\n{main_asm}"
    );
    assert!(
        !main_asm.contains("ld l, d"),
        "q8_8 call site should receive result directly in HL:\n{main_asm}"
    );
}

#[test]
fn z80_e2e_issue74_second_struct_ptr_in_iy_loop_and_cross_block() {
    let src = r#"
        struct Ball { x: i16, y: i16, x_px: u8, y_px: u16, pad: [u8; 26] }
        struct Seg { min_x: u8, max_x: u8, min_y: u16, nx: i16, pad: [u8; 6] }
        struct Target { tag: u8, pad0: [u8; 5], x_px: u8, y_px: u16, r_px: u8, score: u16 }

        static mut BALLS: [Ball; 3] = [Ball { x: 0i16, y: 0i16, x_px: 0u8, y_px: 0u16, pad: [0u8; 26] }; 3];
        const SEGS: [Seg; 4] = [
            Seg { min_x: 10u8, max_x: 50u8, min_y: 20u16, nx: 3i16, pad: [0u8; 6] },
            Seg { min_x: 60u8, max_x: 90u8, min_y: 10u16, nx: 5i16, pad: [0u8; 6] },
            Seg { min_x: 10u8, max_x: 80u8, min_y: 5u16, nx: 7i16, pad: [0u8; 6] },
            Seg { min_x: 0u8, max_x: 200u8, min_y: 100u16, nx: 11i16, pad: [0u8; 6] },
        ];
        const TARGETS: [Target; 4] = [
            Target { tag: 1u8, pad0: [0u8; 5], x_px: 20u8, y_px: 30u16, r_px: 6u8, score: 100u16 },
            Target { tag: 2u8, pad0: [0u8; 5], x_px: 40u8, y_px: 50u16, r_px: 8u8, score: 250u16 },
            Target { tag: 3u8, pad0: [0u8; 5], x_px: 60u8, y_px: 70u16, r_px: 4u8, score: 500u16 },
            Target { tag: 4u8, pad0: [0u8; 5], x_px: 80u8, y_px: 90u16, r_px: 5u8, score: 900u16 },
        ];

        pub fn init_ball(bi: u16, x: i16, x_px: u8, y_px: u16) {
            BALLS[bi].x = x;
            BALLS[bi].x_px = x_px;
            BALLS[bi].y_px = y_px;
        }

        // Case 1 (#74): Ball in IX + ROM wall table in IY across loop (no outer IX spill / double push ix).
        pub fn loop_e(bi: u16) -> i16 {
            let bx: u8 = BALLS[bi].x_px;
            let by: u16 = BALLS[bi].y_px;
            for wi in 0u16..4u16 {
                if bx < SEGS[wi].min_x || bx > SEGS[wi].max_x || by < SEGS[wi].min_y {
                    continue;
                }
                BALLS[bi].x = BALLS[bi].x +% SEGS[wi].nx;
            }
            BALLS[bi].x
        }

        // Case 2 (#74): Ball in IX + ROM target element in IY across branches (no loop).
        pub fn check_target_hit(bi: u16, ti: u16) -> u16 {
            let bx: u8 = BALLS[bi].x_px;
            let by: u16 = BALLS[bi].y_px;
            let tx: u8 = TARGETS[ti].x_px;
            let r: u8 = TARGETS[ti].r_px;
            if bx < tx {
                if tx -% bx > r { return 0u16; }
            } else {
                if bx -% tx > r { return 0u16; }
            }
            let ty: u16 = TARGETS[ti].y_px;
            if by < ty {
                if ty -% by > (r as u16) { return 0u16; }
            }
            BALLS[bi].x = BALLS[bi].x +% (TARGETS[ti].score as i16);
            TARGETS[ti].score
        }
    "#;

    let prog = aun_front::compile_str(0, src).expect("front");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("z80 release");
    let slice_fn = |name: &str| {
        let marker = format!("{name}:\n");
        let rest = out
            .asm_listing
            .split(&marker)
            .nth(1)
            .unwrap_or_else(|| panic!("missing {name} in:\n{}", out.asm_listing));
        rest.split("\n\n").next().unwrap_or(rest).to_string()
    };

    let loop_e_body = slice_fn("loop_e");
    assert!(
        loop_e_body.contains("push iy")
            && loop_e_body.contains("ld iy, SEGS")
            && loop_e_body.contains("(iy +")
            && !loop_e_body.contains(", ix"),
        "loop_e must keep Ball in IX and SEGS in IY with no outer IX spill:\n{loop_e_body}"
    );
    assert_eq!(
        loop_e_body.matches("push ix").count(),
        1,
        "loop_e must not double-push IX:\n{loop_e_body}"
    );

    let hit_body = slice_fn("check_target_hit");
    assert!(
        hit_body.contains("push iy") && hit_body.contains("(iy +"),
        "check_target_hit must keep TARGETS[ti] in IY across branches:\n{hit_body}"
    );

    // Execute both functions on Z80 emulator to verify exact semantics.
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    // init_ball(1, 100, 22, 30)
    let init_addr = out.symbols["init_ball"];
    // Call loop_e(1) and check_target_hit(1, 0) via direct RAM init or call.
    // Use stack args for init_ball(bi=1 in HL, x=100 in DE, x_px=22, y_px=30).
    let balls_addr = out.globals.iter().find(|g| g.name == "BALLS").unwrap().addr;
    let b1 = balls_addr + 33;
    cpu.write16(b1, 100);
    cpu.write8(b1 + 4, 22); // x_px
    cpu.write16(b1 + 5, 30); // y_px
    let _ = init_addr;

    cpu.call(&mut hal, out.symbols["loop_e"], 1, 100_000);
    // Matches SEGS[0] (+3) and SEGS[2] (+7) => 100 + 3 + 7 = 110.
    assert_eq!(cpu.hl(), 110);

    cpu.set_de(0);
    cpu.call(&mut hal, out.symbols["check_target_hit"], 1, 100_000);
    // bx=22, tx=20, r=6 (|22-20|<=6), by=30, ty=30 => hit! score=100, x=210.
    assert_eq!(cpu.hl(), 100);
    assert_eq!(cpu.read16(b1), 210);
}

#[test]
fn z80_e2e_issue111_runtime_bound_countdowns_narrow_to_u8() {
    let src = r#"
        static mut BUF: [u8; 256] = [1u8; 256];

        pub fn sum_u8_len(n: u8) -> u16 {
            let mut acc: u16 = 0u16;
            for i in 0u16..(n as u16) {
                acc = acc +% (BUF[i] as u16);
            }
            acc
        }

        pub fn sum_start_to_256(start: u8) -> u16 {
            let mut acc: u16 = 0u16;
            for i in (start as u16)..256u16 {
                acc = acc +% (BUF[i] as u16);
            }
            acc
        }

        pub fn sum_range_u8(start: u8, end: u8) -> u16 {
            let mut acc: u16 = 0u16;
            for i in (start as u16)..(end as u16) {
                acc = acc +% (BUF[i] as u16);
            }
            acc
        }

        pub fn count_unbounded_u16(n: u16) -> u16 {
            let mut acc: u16 = 0u16;
            for _i in 0u16..n {
                acc = acc +% 1u16;
            }
            acc
        }
    "#;

    let prog = aun_front::compile_str(0, src).expect("front");
    for opts in [CompileOptions::debug(), CompileOptions::release()] {
        let is_release = opts.release;
        let out = aun_z80::compile_z80_with_options(&prog, &[], opts).expect("z80");
        let slice_fn = |name: &str| {
            let marker = format!("{name}:\n");
            let rest = out
                .asm_listing
                .split(&marker)
                .nth(1)
                .unwrap_or_else(|| panic!("missing {name} in:\n{}", out.asm_listing));
            rest.split("\n\n").next().unwrap_or(rest).to_string()
        };

        if is_release {
            for name in ["sum_u8_len", "sum_start_to_256", "sum_range_u8"] {
                let body = slice_fn(name);
                assert!(
                    !body.contains("dec bc") && !body.contains("inc bc") && body.contains("djnz "),
                    "{name} should OSR and narrow runtime countdown to djnz:\n{body}"
                );
            }
        }

        let mut cpu = Z80::new();
        let mut hal = MockHal::default();
        cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
            .copy_from_slice(&out.resident_bin);
        // Initialize BUF[0..256] = 1
        let buf_addr = out.globals.iter().find(|g| g.name == "BUF").unwrap().addr;
        for k in 0..256u16 {
            cpu.write8(buf_addr + k, 1);
        }

        // sum_u8_len: 0, 1, 5, 255
        for n in [0u8, 1, 5, 255] {
            cpu.a = n;
            cpu.call(&mut hal, out.symbols["sum_u8_len"], 0, 200_000);
            assert_eq!(cpu.hl(), n as u16, "sum_u8_len({n})");
        }

        // sum_start_to_256: 0 (256 iters!), 1 (255 iters), 250 (6 iters), 255 (1 iter)
        for start in [0u8, 1, 250, 255] {
            cpu.a = start;
            cpu.call(&mut hal, out.symbols["sum_start_to_256"], 0, 200_000);
            assert_eq!(cpu.hl(), 256u16 - start as u16, "sum_start_to_256({start})");
        }

        // sum_range_u8: empty (0..0, 10..10, 20..5) and non-empty (3..10, 0..255)
        for (s, e) in [(0u8, 0u8), (10, 10), (20, 5), (3, 10), (0, 255)] {
            cpu.a = s;
            cpu.e = e;
            cpu.call(&mut hal, out.symbols["sum_range_u8"], e as u16, 200_000);
            let expected = if s < e { (e - s) as u16 } else { 0 };
            assert_eq!(cpu.hl(), expected, "sum_range_u8({s}, {e})");
        }

        // count_unbounded_u16: must still handle 0, 256, 257 accurately.
        for n in [0u16, 1, 256, 257] {
            cpu.call(&mut hal, out.symbols["count_unbounded_u16"], n, 200_000);
            assert_eq!(cpu.hl(), n, "count_unbounded_u16({n})");
        }
    }
}

#[test]
fn z80_e2e_issue116_two_level_indexing_hoist_and_osr() {
    let src = r#"
        struct Pal { pal_rb: [u8; 8], pal_g: [u8; 8] }
        const PALS: [Pal; 2] = [
            Pal {
                pal_rb: [0x00u8, 0x09u8, 0x12u8, 0x1Bu8, 0x24u8, 0x2Du8, 0x36u8, 0x3Fu8],
                pal_g:  [0x40u8, 0x41u8, 0x42u8, 0x43u8, 0x44u8, 0x45u8, 0x46u8, 0x47u8],
            },
            Pal {
                pal_rb: [0x38u8, 0x31u8, 0x2Au8, 0x23u8, 0x1Cu8, 0x15u8, 0x0Eu8, 0x07u8],
                pal_g:  [0x47u8, 0x46u8, 0x45u8, 0x44u8, 0x43u8, 0x42u8, 0x41u8, 0x40u8],
            },
        ];
        static mut RB: [u8; 8] = [0u8; 8];
        static mut G: [u8; 8] = [0u8; 8];

        pub fn fade_a(pal_idx: u8, lv: u8) -> u16 {
            let base: u16 = addr_of(PALS) +% ((pal_idx as u16) << 4u16);
            for i in 0u8..8u8 {
                let prb: u8 = unsafe { mem_read_u8(base +% (i as u16)) };
                let pg: u8 = unsafe { mem_read_u8(base +% 8u16 +% (i as u16)) };
                RB[i as u16] = ((((prb >> 3u8) & 7u8) *% lv / 7u8) << 3u8) | ((prb & 7u8) *% lv / 7u8);
                G[i as u16] = 0x40u8 | ((pg & 7u8) *% lv / 7u8);
            }
            let mut h: u16 = 0u16;
            for i in 0u16..8u16 {
                h = (h *% 31u16) +% (RB[i] as u16) +% (G[i] as u16);
            }
            h
        }

        pub fn fade_b(pal_idx: u8, lv: u8) -> u16 {
            let p: u16 = pal_idx as u16;
            for i in 0u8..8u8 {
                let prb: u8 = PALS[p].pal_rb[i as u16];
                let pg: u8 = PALS[p].pal_g[i as u16];
                RB[i as u16] = ((((prb >> 3u8) & 7u8) *% lv / 7u8) << 3u8) | ((prb & 7u8) *% lv / 7u8);
                G[i as u16] = 0x40u8 | ((pg & 7u8) *% lv / 7u8);
            }
            let mut h: u16 = 0u16;
            for i in 0u16..8u16 {
                h = (h *% 31u16) +% (RB[i] as u16) +% (G[i] as u16);
            }
            h
        }

        pub fn fade_c(pal_idx: u8, lv: u8) -> u16 {
            let pal: &Pal = &PALS[pal_idx as u16];
            for i in 0u8..8u8 {
                let prb: u8 = pal.pal_rb[i as u16];
                let pg: u8 = pal.pal_g[i as u16];
                RB[i as u16] = ((((prb >> 3u8) & 7u8) *% lv / 7u8) << 3u8) | ((prb & 7u8) *% lv / 7u8);
                G[i as u16] = 0x40u8 | ((pg & 7u8) *% lv / 7u8);
            }
            let mut h: u16 = 0u16;
            for i in 0u16..8u16 {
                h = (h *% 31u16) +% (RB[i] as u16) +% (G[i] as u16);
            }
            h
        }
    "#;

    let prog = aun_front::compile_str(0, src).expect("front");
    for opts in [CompileOptions::debug(), CompileOptions::release()] {
        let is_release = opts.release;
        let out = aun_z80::compile_z80_with_options(&prog, &[], opts).expect("z80");
        let slice_fn = |name: &str| {
            let marker = format!("{name}:\n");
            let rest = out
                .asm_listing
                .split(&marker)
                .nth(1)
                .unwrap_or_else(|| panic!("missing {name} in:\n{}", out.asm_listing));
            rest.split("\n\n").next().unwrap_or(rest).to_string()
        };

        if is_release {
            for name in ["fade_b", "fade_c"] {
                let body = slice_fn(name);
                assert!(
                    body.contains("(ix + 0)")
                        && body.contains("(ix + 8)")
                        && body.contains("inc ix"),
                    "{name} should share one IX stepped pointer for pal_rb[i] and pal_g[i]:\n{body}"
                );
            }
        }

        let mut cpu = Z80::new();
        let mut hal = MockHal::default();
        cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
            .copy_from_slice(&out.resident_bin);
        if let Some(&init_addr) = out.symbols.get("__aun_startup_init") {
            cpu.call(&mut hal, init_addr, 0, 100_000);
        }

        for pal_idx in [0u8, 1u8] {
            for lv in [0u8, 3u8, 7u8] {
                cpu.a = pal_idx;
                cpu.e = lv;
                cpu.call(&mut hal, out.symbols["fade_a"], lv as u16, 200_000);
                let ha = cpu.hl();

                cpu.a = pal_idx;
                cpu.e = lv;
                cpu.call(&mut hal, out.symbols["fade_b"], lv as u16, 200_000);
                let hb = cpu.hl();

                cpu.a = pal_idx;
                cpu.e = lv;
                cpu.call(&mut hal, out.symbols["fade_c"], lv as u16, 200_000);
                let hc = cpu.hl();

                assert_eq!(hb, ha, "fade_b({pal_idx}, {lv}) != fade_a");
                assert_eq!(hc, ha, "fade_c({pal_idx}, {lv}) != fade_a");
            }
        }
    }
}

#[test]
fn z80_e2e_issue110_loop_carried_phi_coalescing_and_reg_retention() {
    let src = r#"
        struct Ball { x: i16, y: i16, x_px: u8, y_px: u16, pad: [u8; 26] }
        struct Seg { min_x: u8, max_x: u8, min_y: u16, max_y: u16, dx: u8, dy: u16 }

        static mut BALLS: [Ball; 3] = [Ball { x: 0i16, y: 0i16, x_px: 0u8, y_px: 0u16, pad: [0u8; 26] }; 3];
        const SEGS: [Seg; 4] = [
            Seg { min_x: 10u8, max_x: 50u8, min_y: 20u16, max_y: 80u16, dx: 2u8, dy: 5u16 },
            Seg { min_x: 60u8, max_x: 90u8, min_y: 10u16, max_y: 40u16, dx: 1u8, dy: 3u16 },
            Seg { min_x: 10u8, max_x: 80u8, min_y: 5u16, max_y: 100u16, dx: 4u8, dy: 7u16 },
            Seg { min_x: 0u8, max_x: 200u8, min_y: 200u16, max_y: 300u16, dx: 9u8, dy: 11u16 },
        ];

        pub fn collide_multi_continue(bi: u16) -> u16 {
            let mut bx: u8 = BALLS[bi].x_px;
            let mut by: u16 = BALLS[bi].y_px;
            for wi in 0u16..4u16 {
                if bx < SEGS[wi].min_x { continue; }
                if bx > SEGS[wi].max_x { continue; }
                if by < SEGS[wi].min_y { continue; }
                if by > SEGS[wi].max_y { continue; }
                bx = bx +% SEGS[wi].dx;
                by = by +% SEGS[wi].dy;
            }
            BALLS[bi].x_px = bx;
            BALLS[bi].y_px = by;
            by +% (bx as u16)
        }
    "#;

    let prog = aun_front::compile_str(0, src).expect("front");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("z80 release");

    // Verify exact runtime results on Z80 emulator across hit and continue paths.
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    let balls_addr = out.globals.iter().find(|g| g.name == "BALLS").unwrap().addr;
    let b0 = balls_addr;
    // Start at bx=20, by=30:
    // wi=0: 10<=20<=50, 20<=30<=80 -> hit: bx=22, by=35
    // wi=1: 22<60 -> continue
    // wi=2: 10<=22<=80, 5<=35<=100 -> hit: bx=26, by=42
    // wi=3: 42<200 -> continue
    // Final: bx=26, by=42, ret=68
    cpu.write8(b0 + 4, 20);
    cpu.write16(b0 + 5, 30);
    cpu.call(&mut hal, out.symbols["collide_multi_continue"], 0, 100_000);
    assert_eq!(cpu.hl(), 68);
    assert_eq!(cpu.read8(b0 + 4), 26);
    assert_eq!(cpu.read16(b0 + 5), 42);
}

#[test]
fn z80_e2e_slice_params_are_split_into_registers() {
    let src = format!(
        r#"
        static mut OUT: [u8; 8] = [0u8; 8];
        const LONG: [u8; 300] = [3u8; 300];

        #[inline(never)]
        fn sum_at(base: u8, s: &const [u8]) -> u16 {{
            let mut sum: u16 = base as u16;
            let mut i: u16 = 0u16;
            while i < s.len() {{
                sum = sum +% (s[i] as u16);
                i = i +% 1u16;
            }}
            sum
        }}

        #[inline(never)]
        fn forward(s: &const [u8], extra: u8) -> u16 {{
            sum_at(extra, s) +% s.len()
        }}

        #[inline(never)]
        fn wide(s: &const [u8]) -> u16 {{
            sum_at(0u8, s)
        }}

        #[inline(never)]
        fn fill(dst: &mut [u8], v: u8) {{
            let mut i: u16 = 0u16;
            while i < dst.len() {{
                dst[i] = v +% (i as u8);
                i = i +% 1u16;
            }}
        }}

        #[inline(never)]
        fn late(a: u8, b: u8, c: u8, s: &const [u8], d: u8) -> u16 {{
            sum_at(a +% b +% c, s) +% (d as u16)
        }}

        struct Holder {{
            text: &const [u8],
        }}

        #[inline(never)]
        pub fn public_len(s: &const [u8]) -> u16 {{
            s.len()
        }}

        #[inline(never)]
        fn identity(s: &const [u8]) -> &const [u8] {{
            s
        }}

        #[inline(never)]
        fn rebuilt(s: &const [u8]) -> u16 {{
            let h: Holder = Holder {{ text: s }};
            public_len(s) +% sum_at(0u8, h.text) +% sum_at(0u8, identity(s))
        }}

        pub fn run(seed: u8) -> u16 {{
            fill(&mut OUT, seed);
            let chosen: &const [u8] = if seed > 4u8 {{ b"{long}" }} else {{ b"xy" }};
            let mut acc: u16 = forward(b"ABC", seed) +% forward(b"", 7u8);
            acc = acc +% wide(&LONG) +% sum_at(1u8, chosen);
            acc = acc +% late(seed, 2u8, 3u8, b"hi", seed);
            acc = acc +% rebuilt(b"MN");
            acc +% sum_at(seed, &OUT)
        }}
    "#,
        long = "z".repeat(40)
    );
    let sum = |s: &[u8]| s.iter().map(|&b| u16::from(b)).sum::<u16>();
    let expected = |seed: u8| {
        let out: Vec<u8> = (0..8).map(|i| seed.wrapping_add(i)).collect();
        let chosen = if seed > 4 { "z".repeat(40) } else { "xy".into() };
        let forward = u16::from(seed) + sum(b"ABC") + 3 + 7;
        let late = u16::from(seed.wrapping_add(5)) + sum(b"hi") + u16::from(seed);
        forward
            + 900
            + 1
            + sum(chosen.as_bytes())
            + late
            + 2
            + 2 * sum(b"MN")
            + u16::from(seed)
            + sum(&out)
    };
    for (tag, opts) in [
        ("slice_rel", CompileOptions::release()),
        ("slice_dbg", CompileOptions::default()),
    ] {
        let (sdas, got) = run_seeds(tag, &src, opts, &[0, 9, 250]);
        assert_eq!(got, [expected(0), expected(9), expected(250)], "{tag}");
        // `forward(b"ABC", seed)`: pointer in HL, 8-bit length in E.
        assert!(sdas.contains("ld e, #0x03"), "{tag}:\n{sdas}");
    }
}

#[test]
fn z80_e2e_iy_pointer_survives_32bit_mul_div_helpers() {
    // `SEGS[wi]` lives in `IY` across 32-bit helpers that use `IY` as their frame pointer.
    let src = r#"
        struct Seg { lo: u8, k: i16, m: u32, q: q8_8 }
        const SEGS: [Seg; 4] = [
            Seg { lo: 1u8, k: 3i16, m: 100003u32, q: 2.0q8_8 },
            Seg { lo: 2u8, k: -7i16, m: 7u32, q: -2.0q8_8 },
            Seg { lo: 0u8, k: 300i16, m: 65537u32, q: 0.5q8_8 },
            Seg { lo: 5u8, k: -1i16, m: 3u32, q: 4.0q8_8 },
        ];
        struct Ball { x: i16, y: i16, px: u8, acc: u32, sat: u32, s: u32, f: q8_8 }
        static mut BALLS: [Ball; 2] = [Ball { x: 0i16, y: 0i16, px: 0u8, acc: 0u32, sat: 0u32, s: 0u32, f: 0.0q8_8 }; 2];

        #[inline(never)]
        fn step(bi: u16) {
            let px: u8 = BALLS[bi].px;
            for wi in 0u16..4u16 {
                if px < SEGS[wi].lo { continue; }
                BALLS[bi].x = (((BALLS[bi].y as i32) *% (SEGS[wi].k as i32)) >> 4i32) as i16;
                BALLS[bi].acc = BALLS[bi].acc *% SEGS[wi].m;
                BALLS[bi].sat = BALLS[bi].sat *| SEGS[wi].m;
                let a: u32 = BALLS[bi].acc;
                let d: u32 = SEGS[wi].m +% 3u32;
                BALLS[bi].s = BALLS[bi].s +% (a / d) +% (a % d);
                BALLS[bi].f = BALLS[bi].f / SEGS[wi].q;
            }
        }

        pub fn run(seed: u8) -> u16 {
            BALLS[1u16].x = 0i16;
            BALLS[1u16].y = (seed as i16) -% 50i16;
            BALLS[1u16].px = seed & 7u8;
            BALLS[1u16].acc = (seed as u32) *% 12345u32 +% 1u32;
            BALLS[1u16].sat = (seed as u32) +% 2u32;
            BALLS[1u16].s = 0u32;
            BALLS[1u16].f = 3.0q8_8;
            step(1u16);
            let b: u32 = BALLS[1u16].acc ^ BALLS[1u16].sat ^ BALLS[1u16].s;
            (BALLS[1u16].x as u16) ^ (b as u16) ^ ((b >> 16u32) as u16) ^ (BALLS[1u16].f.raw() as u16)
        }
    "#;
    let segs: [(u8, i16, u32, i32); 4] =
        [(1, 3, 100003, 512), (2, -7, 7, -512), (0, 300, 65537, 128), (5, -1, 3, 1024)];
    let expected = |seed: u8| {
        let px = seed & 7;
        let y = i16::from(seed).wrapping_sub(50);
        let (mut x, mut acc, mut sat, mut s, mut f) = (
            0i16,
            u32::from(seed).wrapping_mul(12345).wrapping_add(1),
            u32::from(seed) + 2,
            0u32,
            3 * 256i32,
        );
        for &(lo, k, m, q) in &segs {
            if px < lo {
                continue;
            }
            x = ((i32::from(y) * i32::from(k)) >> 4) as i16;
            acc = acc.wrapping_mul(m);
            sat = sat.saturating_mul(m);
            let d = m.wrapping_add(3);
            s = s.wrapping_add(acc / d).wrapping_add(acc % d);
            assert_eq!((f << 8) % q, 0, "test values must divide exactly");
            f = (f << 8) / q;
        }
        let b = acc ^ sat ^ s;
        (x as u16) ^ (b as u16) ^ ((b >> 16) as u16) ^ (f as i16 as u16)
    };
    for (tag, opts) in [
        ("iy32_rel", CompileOptions::release()),
        ("iy32_dbg", CompileOptions::default()),
    ] {
        let seeds = [0u8, 1, 2, 5, 7, 63, 200, 255];
        let (sdas, got) = run_seeds(tag, src, opts, &seeds);
        let want: Vec<u16> = seeds.iter().map(|&s| expected(s)).collect();
        assert_eq!(got, want, "{tag}");
        let step = sdas.split("\nstep:").nth(1).unwrap().split("\n\n").next().unwrap();
        assert!(step.contains("(iy)"), "{tag}: SEGS should stay in IY:\n{step}");
        assert!(step.contains("call __aun_mul32"), "{tag}:\n{step}");
    }
}

#[test]
fn z80_e2e_issue111_runtime_start_countdowns_use_byte_latches() {
    // The `collide_walls` shapes from #111: runtime or Phi starts and ends, an IX-strided
    // element and `continue`. Each should count down in one byte register.
    let src = r#"
        struct Seg { min_x: u8, max_x: u8, min_y: u16, max_y: u16, x1: i16, y1: i16, nx: i16, ny: i16, pad: [u8; 11] }
        const SEGS: [Seg; 4] = [
            Seg { min_x: 1u8, max_x: 9u8, min_y: 2u16, max_y: 3u16, x1: 1i16, y1: 2i16, nx: 3i16, ny: 4i16, pad: [0u8; 11] },
            Seg { min_x: 5u8, max_x: 9u8, min_y: 2u16, max_y: 3u16, x1: 1i16, y1: 2i16, nx: 30i16, ny: 4i16, pad: [0u8; 11] },
            Seg { min_x: 50u8, max_x: 9u8, min_y: 2u16, max_y: 3u16, x1: 1i16, y1: 2i16, nx: 300i16, ny: 4i16, pad: [0u8; 11] },
            Seg { min_x: 0u8, max_x: 9u8, min_y: 2u16, max_y: 3u16, x1: 1i16, y1: 2i16, nx: 3000i16, ny: 4i16, pad: [0u8; 11] },
        ];
        static mut HIT: u16 = 0u16;
        static mut BIG: [u8; 300] = [1u8; 300];

        #[inline(never)]
        fn t3(start: u8, bx: u8) { for wi in (start as u16)..4u16 { if bx < SEGS[wi].min_x { continue; } HIT = HIT +% (SEGS[wi].nx as u16); } }
        #[inline(never)]
        fn t4(bx: u8) { let ws: u16 = if bx < 10u8 { 2u16 } else { 0u16 }; for wi in ws..4u16 { if bx < SEGS[wi].min_x { continue; } HIT = HIT +% (SEGS[wi].nx as u16); } }
        #[inline(never)]
        fn t5(bx: u8) { let we: u16 = if bx < 10u8 { 2u16 } else { 4u16 }; for wi in 0u16..we { if bx < SEGS[wi].min_x { continue; } HIT = HIT +% (SEGS[wi].nx as u16); } }
        #[inline(never)]
        fn t6(bx: u8, by: u16) {
            let mut ws: u16 = 0u16; let mut we: u16 = 0u16;
            if by < 161u16 { ws = 0u16; we = 1u16; }
            else if by < 246u16 { ws = if bx < 20u8 { 2u16 } else { 0u16 }; we = 4u16; }
            else { ws = if bx < 120u8 { 1u16 } else { 0u16 }; we = 4u16; }
            for wi in ws..we { if bx < SEGS[wi].min_x { continue; } HIT = HIT +% (SEGS[wi].nx as u16); }
        }
        // More than 255 iterations: stays a 16-bit count.
        #[inline(never)]
        fn wide(start: u16) { for i in start..300u16 { HIT = HIT +% (BIG[i] as u16); } }

        pub fn run(seed: u8) -> u16 {
            HIT = 0u16;
            t3(seed & 7u8, seed);
            t4(seed);
            t5(seed);
            t6(seed, (seed as u16) *% 2u16);
            wide((seed as u16) *% 3u16);
            HIT
        }
    "#;
    let segs: [(u8, u16); 4] = [(1, 3), (5, 30), (50, 300), (0, 3000)];
    let walk = |hit: &mut u16, bx: u8, ws: u16, we: u16| {
        for wi in ws..we {
            let (min_x, nx) = segs[wi as usize];
            if bx >= min_x {
                *hit = hit.wrapping_add(nx);
            }
        }
    };
    let expected = |seed: u8| {
        let mut hit = 0u16;
        walk(&mut hit, seed, u16::from(seed & 7), 4);
        walk(&mut hit, seed, if seed < 10 { 2 } else { 0 }, 4);
        walk(&mut hit, seed, 0, if seed < 10 { 2 } else { 4 });
        let by = u16::from(seed) * 2;
        let (ws, we) = if by < 161 {
            (0, 1)
        } else if by < 246 {
            (if seed < 20 { 2 } else { 0 }, 4)
        } else {
            (if seed < 120 { 1 } else { 0 }, 4)
        };
        walk(&mut hit, seed, ws, we);
        hit.wrapping_add(300u16.saturating_sub(u16::from(seed) * 3))
    };
    for (tag, opts) in [
        ("i111_rel", CompileOptions::release()),
        ("i111_dbg", CompileOptions::default()),
    ] {
        let seeds = [0u8, 1, 3, 4, 5, 7, 9, 10, 60, 81, 100, 123, 130, 200, 255];
        let (sdas, got) = run_seeds(tag, src, opts, &seeds);
        let want: Vec<u16> = seeds.iter().map(|&s| expected(s)).collect();
        assert_eq!(got, want, "{tag}");
        if tag == "i111_rel" {
            for name in ["t3", "t4", "t5", "t6"] {
                let body = sdas
                    .split(&format!("\n{name}:"))
                    .nth(1)
                    .unwrap()
                    .split("\n\n")
                    .next()
                    .unwrap();
                assert!(!body.contains("inc bc") && !body.contains("dec bc"), "{name}:\n{body}");
                assert!(body.contains("dec b\n") || body.contains("djnz"), "{name}:\n{body}");
            }
        }
    }
}

#[test]
fn z80_e2e_loop_carried_copies_skip_continue_edges() {
    // #110: `bx` / `by` change only on the hit path. The continue edges must not copy `by`
    // back to its own slot.
    let src = r#"
        struct Seg { min_x: u8, max_x: u8, min_y: u16, nx: i16 }
        const SEGS: [Seg; 4] = [
            Seg { min_x: 1u8, max_x: 9u8, min_y: 2u16, nx: 3i16 },
            Seg { min_x: 5u8, max_x: 200u8, min_y: 300u16, nx: 30i16 },
            Seg { min_x: 0u8, max_x: 90u8, min_y: 0u16, nx: 300i16 },
            Seg { min_x: 20u8, max_x: 255u8, min_y: 100u16, nx: 3000i16 },
        ];
        static mut HIT: i16 = 0i16;
        static mut BX: u8 = 0u8;
        static mut BY: u16 = 0u16;

        #[inline(never)]
        fn loop_d(bx0: u8, by0: u16) {
            let mut bx: u8 = bx0;
            let mut by: u16 = by0;
            for wi in 0u16..4u16 {
                if bx < SEGS[wi].min_x || bx > SEGS[wi].max_x || by < SEGS[wi].min_y { continue; }
                HIT = HIT +% SEGS[wi].nx +% (by as i16);
                bx = BX; by = BY;
            }
        }

        pub fn run(seed: u8) -> u16 {
            HIT = 0i16;
            BX = seed >> 1u8;
            BY = (seed as u16) *% 3u16;
            loop_d(seed, (seed as u16) *% 5u16);
            HIT as u16
        }
    "#;
    let segs: [(u8, u8, u16, i16); 4] = [(1, 9, 2, 3), (5, 200, 300, 30), (0, 90, 0, 300), (20, 255, 100, 3000)];
    let expected = |seed: u8| {
        let (mut bx, mut by, mut hit) = (seed, u16::from(seed) * 5, 0i16);
        for &(min_x, max_x, min_y, nx) in &segs {
            if bx < min_x || bx > max_x || by < min_y {
                continue;
            }
            hit = hit.wrapping_add(nx).wrapping_add(by as i16);
            bx = seed >> 1;
            by = u16::from(seed) * 3;
        }
        hit as u16
    };
    for (tag, opts) in [
        ("i110_rel", CompileOptions::release()),
        ("i110_dbg", CompileOptions::default()),
    ] {
        let seeds = [0u8, 1, 2, 5, 9, 10, 40, 60, 61, 80, 100, 150, 255];
        let (sdas, got) = run_seeds(tag, src, opts, &seeds);
        let want: Vec<u16> = seeds.iter().map(|&s| expected(s)).collect();
        assert_eq!(got, want, "{tag}");
        if tag == "i110_rel" {
            let body = sdas.split("\nloop_d:").nth(1).unwrap().split("\n\n").next().unwrap();
            // No `ld hl, (m)` that is stored straight back to `m` (labels in between allowed).
            let insts: Vec<&str> =
                body.lines().map(str::trim).filter(|l| !l.is_empty() && !l.ends_with(':')).collect();
            for w in insts.windows(2) {
                if let Some(m) = w[0].strip_prefix("ld hl, ") {
                    assert_ne!(w[1], format!("ld {m}, hl"), "{body}");
                }
            }
        }
    }
}

#[test]
fn z80_e2e_loop_element_pointer_passes_ix_to_index_callee() {
    // #75: a loop over `BALLS[bi]` keeps the element pointer in `IX` and calls a callee that
    // takes `bi` through its `IX` entry, also when an inner loop walks a field array of the
    // same element.
    let src = r#"
        struct Ball { x: i16, y: i16, vx: i16, vy: i16, active: u8, cd: [u8; 4], pad: [u8; 20] }
        static mut BALLS: [Ball; 3] = [Ball { x: 0i16, y: 0i16, vx: 0i16, vy: 0i16, active: 0u8, cd: [0u8; 4], pad: [0u8; 20] }; 3];
        static mut T: u16 = 0u16;

        #[inline(never)]
        fn step(bi: u16, sh: u8) -> u8 {
            BALLS[bi].vy = BALLS[bi].vy +% 3i16;
            BALLS[bi].x = BALLS[bi].x +% (BALLS[bi].vx >> (sh as i16));
            BALLS[bi].y = BALLS[bi].y +% (BALLS[bi].vy >> (sh as i16));
            if BALLS[bi].y > 100i16 { 0u8 } else { 1u8 }
        }

        #[inline(never)]
        fn frame_a() {
            for bi in 0u16..3u16 {
                if BALLS[bi].active == 0u8 { continue; }
                for _k in 0u8..2u8 { if step(bi, 1u8) == 0u8 { break; } }
                if BALLS[bi].vx > 10i16 { T = T +% 1u16; }
            }
        }

        #[inline(never)]
        fn frame_b() {
            for bi in 0u16..3u16 {
                if BALLS[bi].active == 0u8 { continue; }
                for s in 0u16..4u16 { if BALLS[bi].cd[s] > 0u8 { BALLS[bi].cd[s] = BALLS[bi].cd[s] -% 1u8; } }
                for _k in 0u8..2u8 { if step(bi, 1u8) == 0u8 { break; } }
                if BALLS[bi].vx > 10i16 { T = T +% 1u16; }
            }
        }

        pub fn run(seed: u8) -> u16 {
            T = 0u16;
            for i in 0u16..3u16 {
                let k: u8 = seed +% (i as u8);
                BALLS[i].x = (k as i16) *% 3i16;
                BALLS[i].y = (k as i16) -% 60i16;
                BALLS[i].vx = ((k & 31u8) as i16) -% 8i16;
                BALLS[i].vy = (k >> 3u8) as i16;
                BALLS[i].active = k & 1u8;
                for s in 0u16..4u16 { BALLS[i].cd[s] = (k >> (s as u8)) & 3u8; }
            }
            frame_a();
            frame_b();
            let mut h: u16 = T;
            for i in 0u16..3u16 {
                h = (h *% 31u16) +% (BALLS[i].x as u16) +% (BALLS[i].y as u16) *% 7u16 +% (BALLS[i].vy as u16);
                for s in 0u16..4u16 { h = (h *% 3u16) +% (BALLS[i].cd[s] as u16); }
            }
            h
        }
    "#;
    #[derive(Clone, Copy)]
    struct B {
        x: i16,
        y: i16,
        vx: i16,
        vy: i16,
        active: u8,
        cd: [u8; 4],
    }
    let expected = |seed: u8| {
        let mut balls = [B { x: 0, y: 0, vx: 0, vy: 0, active: 0, cd: [0; 4] }; 3];
        for (i, b) in balls.iter_mut().enumerate() {
            let k = seed.wrapping_add(i as u8);
            b.x = i16::from(k).wrapping_mul(3);
            b.y = i16::from(k).wrapping_sub(60);
            b.vx = i16::from(k & 31) - 8;
            b.vy = i16::from(k >> 3);
            b.active = k & 1;
            for s in 0..4 {
                b.cd[s] = (k >> s) & 3;
            }
        }
        let step = |b: &mut B| {
            b.vy = b.vy.wrapping_add(3);
            b.x = b.x.wrapping_add(b.vx >> 1);
            b.y = b.y.wrapping_add(b.vy >> 1);
            if b.y > 100 { 0 } else { 1 }
        };
        let mut t = 0u16;
        for inner in [false, true] {
            for b in balls.iter_mut() {
                if b.active == 0 {
                    continue;
                }
                if inner {
                    for c in b.cd.iter_mut() {
                        *c = c.saturating_sub(1);
                    }
                }
                for _ in 0..2 {
                    if step(b) == 0 {
                        break;
                    }
                }
                if b.vx > 10 {
                    t = t.wrapping_add(1);
                }
            }
        }
        let mut h = t;
        for b in &balls {
            h = h
                .wrapping_mul(31)
                .wrapping_add(b.x as u16)
                .wrapping_add((b.y as u16).wrapping_mul(7))
                .wrapping_add(b.vy as u16);
            for &c in &b.cd {
                h = h.wrapping_mul(3).wrapping_add(c.into());
            }
        }
        h
    };
    for (tag, opts) in [
        ("i75_rel", CompileOptions::release()),
        ("i75_dbg", CompileOptions::default()),
    ] {
        let seeds = [0u8, 1, 7, 33, 64, 99, 128, 200, 255];
        let (sdas, got) = run_seeds(tag, src, opts, &seeds);
        let want: Vec<u16> = seeds.iter().map(|&s| expected(s)).collect();
        assert_eq!(got, want, "{tag}");
        if tag == "i75_rel" {
            // Neither caller rebuilds the element pointer from `bi` for `step`: it is entered
            // with `IX` already pointing at the element.
            let step = sdas.split("\nstep:").nth(1).unwrap().split("\n\n").next().unwrap();
            assert!(!step.lines().take(4).any(|l| l.contains("pop ix")), "{step}");
            for name in ["frame_a", "frame_b"] {
                let body = sdas.split(&format!("\n{name}:")).nth(1).unwrap().split("\n\n").next().unwrap();
                assert!(body.contains("add ix, de"), "{name}:\n{body}");
            }
        }
    }
}

#[test]
fn z80_e2e_issue123_4byte_ix_iy_disp_124_and_125() {
    let src = r#"
        struct Big128 {
            pad: [u8; 124],
            val: u32,
        }
        struct ArrAt125 {
            pad: u8,
            arr: [u32; 32],
            tail_u8: u8,
        }
        struct OuterBox {
            acc: u32,
            px: u8,
            py: u16,
        }
        struct Pad125Val {
            pad: [u8; 125],
            val: u32,
        }
        static mut BIGS: [Big128; 2] = [
            Big128 { pad: [0u8; 124], val: 0x11223344u32 },
            Big128 { pad: [0u8; 124], val: 0x55667788u32 },
        ];
        static mut OUTERS: [OuterBox; 2] = [
            OuterBox { acc: 0u32, px: 1u8, py: 2u16 },
            OuterBox { acc: 0u32, px: 3u8, py: 4u16 },
        ];
        static mut ARR_ITEM: ArrAt125 = ArrAt125 { pad: 7u8, arr: [0u32; 32], tail_u8: 9u8 };
        static mut INNER_125: [Pad125Val; 2] = [
            Pad125Val { pad: [10u8; 125], val: 100u32 },
            Pad125Val { pad: [12u8; 125], val: 200u32 },
        ];
        static mut OUT_A: u32;
        static mut OUT_B: u32;
        static mut OUT_C: u32;
        static mut OUT_D: u32;

        #[inline(never)]
        fn bump_param_arr125(s: &mut ArrAt125, delta: u32) -> u32 {
            // `s` is promoted to IX; `s.arr` has disp=1, `s.arr[31]` folds to disp=125!
            let cur: u32 = s.arr[31u16];
            let next: u32 = cur +% delta;
            s.arr[31u16] = next;
            s.pad = s.pad +% 1u8;
            s.arr[0u16] = s.arr[0u16] +% 1u32;
            s.arr[31u16]
        }

        #[inline(never)]
        fn inner_iy_and_outer_ix(bi: u16, add_v: u32) -> u32 {
            // `OUTERS[bi]` hoisted to IX; `BIGS[j]` promoted to IY with 4-byte `val` at disp=124.
            let p_init: u8 = OUTERS[bi].px;
            let py_init: u16 = OUTERS[bi].py;
            for j in 0u16..2u16 {
                BIGS[j].val = BIGS[j].val +% add_v;
                OUTERS[bi].acc =
                    OUTERS[bi].acc +% BIGS[j].val +% (BIGS[j].pad[0u16] as u32);
                BIGS[j].pad[0u16] = BIGS[j].pad[0u16] +% 1u8;
            }
            OUTERS[bi].px = p_init +% 1u8;
            OUTERS[bi].py = py_init +% 1u16;
            OUTERS[bi].acc
        }

        #[inline(never)]
        fn inner_iy_disp125(bi: u16, delta: u32) -> u32 {
            // `OUTERS[bi]` hoisted to IX; `INNER_125[j]` promoted to IY with 4-byte `val` at disp=125.
            let p_init: u8 = OUTERS[bi].px;
            let py_init: u16 = OUTERS[bi].py;
            for j in 0u16..2u16 {
                INNER_125[j].val = INNER_125[j].val +% delta;
                OUTERS[bi].acc =
                    OUTERS[bi].acc +% INNER_125[j].val +% (INNER_125[j].pad[0u16] as u32);
                INNER_125[j].pad[0u16] = INNER_125[j].pad[0u16] +% 1u8;
            }
            OUTERS[bi].px = p_init +% 1u8;
            OUTERS[bi].py = py_init +% 1u16;
            OUTERS[bi].acc
        }

        pub fn main() {
            ARR_ITEM.arr[31u16] = 0x12345678u32;
            OUT_A = bump_param_arr125(&mut ARR_ITEM, 0x01020304u32);
            OUT_B = ARR_ITEM.arr[31u16];
            OUTERS[0u16].acc = 10u32;
            OUTERS[1u16].acc = 20u32;
            OUT_C = inner_iy_and_outer_ix(0u16, 1u32) ^ inner_iy_and_outer_ix(1u16, 1u32);
            OUT_D = inner_iy_disp125(0u16, 5u32);
        }
    "#;
    let p = aun_front::compile_str(0, src).expect("front");
    for (mode, opts) in [("debug", CompileOptions::debug()), ("release", CompileOptions::release())] {
        let out = aun_z80::compile_z80_with_options(&p, &[], opts)
            .unwrap_or_else(|e| panic!("[{mode}]: {e}"));
        let slice_fn = |name: &str| -> String {
            let marker = format!("{name}:\n");
            let rest = out
                .asm_listing
                .split(&marker)
                .nth(1)
                .unwrap_or_else(|| panic!("missing {name} in:\n{}", out.asm_listing));
            rest.split("\n\n").next().unwrap_or(rest).to_string()
        };
        assert!(
            !out.asm_listing.contains("128)"),
            "[{mode}] displacement must never wrap to -128:\n{}",
            out.asm_listing
        );
        for fname in ["bump_param_arr125", "inner_iy_disp125"] {
            let body = slice_fn(fname);
            assert!(
                !body.contains("(ix + 125)") && !body.contains("(iy + 125)"),
                "[{mode}] {fname} must fall back to HL instead of (ix/iy + 125):\n{body}"
            );
        }
        if mode == "release" {
            let iy124_fn = slice_fn("inner_iy_and_outer_ix");
            assert!(
                iy124_fn.contains("(iy + 127)") && iy124_fn.contains("(iy + 124)"),
                "[release] inner_iy_and_outer_ix should use IY at disp=124..127:\n{iy124_fn}"
            );
            let iy125_fn = slice_fn("inner_iy_disp125");
            assert!(
                iy125_fn.contains("iy") && iy125_fn.contains("0x007D"),
                "[release] inner_iy_disp125 should use IY for small offsets and HL+0x007D fallback at disp=125:\n{iy125_fn}"
            );
        }
        let mut cpu = Z80::new();
        let mut hal = MockHal::default();
        cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
            .copy_from_slice(&out.resident_bin);
        let addr = |name: &str| out.globals.iter().find(|g| g.name == name).unwrap().addr;
        let read32 = |cpu: &Z80, a: u16| {
            u32::from_le_bytes([
                cpu.read8(a),
                cpu.read8(a + 1),
                cpu.read8(a + 2),
                cpu.read8(a + 3),
            ])
        };
        cpu.call(&mut hal, out.code_origin, 0, 200_000);
        assert_eq!(read32(&cpu, addr("OUT_A")), 0x1336597Cu32, "[{mode}] OUT_A");
        assert_eq!(read32(&cpu, addr("OUT_B")), 0x1336597Cu32, "[{mode}] OUT_B");
        let sum0 = 10u32.wrapping_add(0x11223345).wrapping_add(0x55667789);
        let sum1 = 20u32
            .wrapping_add(0x11223346 + 1)
            .wrapping_add(0x5566778A + 1);
        assert_eq!(
            read32(&cpu, addr("OUT_C")),
            sum0 ^ sum1,
            "[{mode}] OUT_C"
        );
        // OUT_D = sum0 + (100 + 5 + 10) + (200 + 5 + 12) = sum0 + 332
        assert_eq!(
            read32(&cpu, addr("OUT_D")),
            sum0.wrapping_add(332),
            "[{mode}] OUT_D"
        );
    }
}

#[test]
fn z80_e2e_issue127_scan_loops_avoid_unnecessary_ix_promotion() {
    let src = r#"
        struct Line { active: u8, x: u8, y: u8, len: u8, pat: u8 }
        static mut LINES: [Line; 4] = [Line { active: 0u8, x: 0u8, y: 0u8, len: 0u8, pat: 0u8 }; 4];
        static mut MASK: u8 = 0u8;

        #[inline(never)]
        fn toggle(idx: u8) {
            MASK = MASK | (1u8 << idx);
        }

        pub fn clear_lines() {
            for i in 0u8..4u8 {
                if LINES[i].active != 0u8 {
                    toggle(i);
                    LINES[i].active = 0u8;
                }
            }
        }

        struct Sh { act: [u8; 4], x: [i16; 4], y: [i16; 4] }
        static mut ST: Sh = Sh { act: [0u8; 4], x: [0i16; 4], y: [0i16; 4] };

        #[inline(never)]
        pub fn spawn(x: i16, y: i16, parried: bool, clr: u8) {
            for i in 0u8..4u8 {
                if ST.act[i] == 0u8 {
                    let mut flags: u8 = 0x01u8 | ((clr & 0x07u8) << 4u8);
                    if parried { flags = flags | 0x02u8; }
                    ST.act[i] = flags;
                    ST.x[i] = x;
                    ST.y[i] = y;
                    return;
                }
            }
        }

        pub fn run_spawn() {
            spawn(120i16, -40i16, true, 5u8);
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("z80 release");
    let slice_fn = |name: &str| {
        let marker = format!("\n{name}:\n");
        out.asm_listing
            .split(&marker)
            .nth(1)
            .unwrap_or_else(|| panic!("missing {name}"))
            .split("\n\n")
            .next()
            .unwrap()
            .to_string()
    };
    let cl = slice_fn("clear_lines");
    assert!(
        !cl.contains("push ix") && !cl.contains("ld b, 0x00"),
        "clear_lines should keep HL without IX plumbing or dead ld b, 0:\n{cl}"
    );
    assert!(
        cl.contains("push hl") && cl.contains("pop hl") && cl.contains("ld (hl), 0x00"),
        "clear_lines should save HL on stack around call and write (hl):\n{cl}"
    );
    let sp = slice_fn("spawn");
    assert!(
        !sp.contains("push ix") && !sp.contains("ld b, 0x00") && sp.contains("ld (hl), a"),
        "spawn should keep HL directly without IX plumbing:\n{sp}"
    );

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    let addr = |name: &str| out.globals.iter().find(|g| g.name == name).unwrap().addr;
    // Mark LINES[1] and LINES[3] active.
    cpu.write8(addr("LINES") + 5, 1);
    cpu.write8(addr("LINES") + 15, 1);
    cpu.call(&mut hal, out.symbols["clear_lines"], 0, 20_000);
    assert_eq!(cpu.read8(addr("MASK")), 0b1010);
    for i in 0..4u16 {
        assert_eq!(cpu.read8(addr("LINES") + i * 5), 0);
    }
    // Pre-fill ST.act[0] = 1 so spawn picks slot 1.
    cpu.write8(addr("ST"), 1);
    cpu.call(&mut hal, out.symbols["run_spawn"], 0, 20_000);
    assert_eq!(cpu.read8(addr("ST") + 1), 0x53);
    assert_eq!(
        u16::from_le_bytes([cpu.read8(addr("ST") + 4 + 2), cpu.read8(addr("ST") + 4 + 3)]),
        120
    );
    assert_eq!(
        u16::from_le_bytes([cpu.read8(addr("ST") + 12 + 2), cpu.read8(addr("ST") + 12 + 3)]),
        (-40i16) as u16
    );
}

#[test]
fn z80_e2e_issue124_collide_walls_loop_carried_ptr_in_iy() {
    let src = r#"
        struct Orb { x: i16, y: i16, vx: i16, vy: i16, x_px: u8, y_px: u16 }
        struct Seg {
            x1: i16, y1: i16, x2: i16, y2: i16,
            dx: i16, dy: i16, nx: i16, ny: i16,
            min_x: u8, max_x: u8, min_y: u16, max_y: u16,
            kind: u8,
        }
        const SEGS: [Seg; 4] = [
            Seg { x1: 10i16, y1: 10i16, x2: 50i16, y2: 50i16, dx: 40i16, dy: 40i16, nx: 3i16, ny: -2i16, min_x: 5u8, max_x: 80u8, min_y: 5u16, max_y: 120u16, kind: 1u8 },
            Seg { x1: 20i16, y1: 20i16, x2: 60i16, y2: 60i16, dx: 40i16, dy: 40i16, nx: 7i16, ny: 4i16, min_x: 5u8, max_x: 80u8, min_y: 5u16, max_y: 120u16, kind: 2u8 },
            Seg { x1: 30i16, y1: 30i16, x2: 70i16, y2: 70i16, dx: 40i16, dy: 40i16, nx: -5i16, ny: 6i16, min_x: 90u8, max_x: 120u8, min_y: 5u16, max_y: 120u16, kind: 1u8 },
            Seg { x1: 15i16, y1: 15i16, x2: 55i16, y2: 55i16, dx: 40i16, dy: 40i16, nx: 11i16, ny: -3i16, min_x: 5u8, max_x: 80u8, min_y: 5u16, max_y: 120u16, kind: 2u8 },
        ];
        static mut ORBS: [Orb; 2] = [
            Orb { x: 25i16, y: 25i16, vx: 0i16, vy: 0i16, x_px: 40u8, y_px: 40u16 },
            Orb { x: 25i16, y: 25i16, vx: 0i16, vy: 0i16, x_px: 40u8, y_px: 40u16 },
        ];
        static mut HITS: u16 = 0u16;

        #[inline(never)]
        fn nudge(orb: &mut Orb, seg: &Seg) {
            orb.vx = orb.vx +% seg.nx;
            orb.vy = orb.vy +% seg.ny;
            HITS = HITS +% (seg.kind as u16);
        }

        #[inline(never)]
        fn collide_ref(orb: &mut Orb, ws: u16, we: u16) {
            let bx_px: u8 = orb.x_px;
            let by_px: u16 = orb.y_px;
            for wi in ws..we {
                if bx_px < SEGS[wi].min_x || bx_px > SEGS[wi].max_x || by_px < SEGS[wi].min_y || by_px > SEGS[wi].max_y {
                    continue;
                }
                orb.x = orb.x +% SEGS[wi].nx;
                orb.y = orb.y +% SEGS[wi].ny;
                if SEGS[wi].kind == 2u8 {
                    nudge(orb, &SEGS[wi]);
                }
                HITS = HITS +% (SEGS[wi].kind as u16);
            }
        }

        pub fn run(ws: u16) -> u16 {
            HITS = 0u16;
            collide_ref(&mut ORBS[0], ws, 4u16);
            (ORBS[0].x as u16) +% (ORBS[0].vx as u16) +% HITS
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front");
    for (mode, opts) in [("debug", CompileOptions::debug()), ("release", CompileOptions::release())] {
        let out = aun_z80::compile_z80_with_options(&prog, &[], opts)
            .unwrap_or_else(|e| panic!("[{mode}]: {e}"));
        if mode == "release" {
            let body = out
                .asm_listing
                .split("collide_ref:\n")
                .nth(1)
                .expect("collide_ref")
                .split("\n\n")
                .next()
                .unwrap();
            assert!(
                body.contains("push iy")
                    && body.contains("add iy, de")
                    && body.contains("(iy + 20)")
                    && body.contains("(iy + 22)"),
                "collide_ref should promote loop-carried wall pointer to IY:\n{body}"
            );
        }
        let mut cpu = Z80::new();
        let mut hal = MockHal::default();
        cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
            .copy_from_slice(&out.resident_bin);
        if let Some(&init) = out.symbols.get("__aun_startup_init") {
            cpu.call(&mut hal, init, 0, 50_000);
        }
        // ws=0: seg0 (x+=3, HITS+=1), seg1 (x+=7, vx+=7, HITS+=4), seg2 skip, seg3 (x+=11, vx+=11, HITS+=4)
        // x = 25 + 3 + 7 + 11 = 46, vx = 7 + 11 = 18, HITS = 1 + 4 + 4 = 9 => 73
        cpu.call(&mut hal, out.symbols["run"], 0, 50_000);
        assert_eq!(cpu.hl(), 73, "[{mode}]");
    }
}

#[test]
fn z80_e2e_issue145_iy_preserved_across_32bit_helpers_and_call_indirect() {
    // #145: A caller holding a stepped struct-array pointer in `IY` across calls to
    // non-inlined functions that invoke 32-bit mul/div/rem helpers (or indirect calls)
    // must resume with `IY` intact.
    let src = r#"
        struct Seg { lo: i16, k: u16, n: i16 }
        struct Ball { x: i16, acc: i16 }
        const SEGS: [Seg; 4] = [
            Seg { lo: 0i16, k: 300u16, n: 1i16 },
            Seg { lo: 10i16, k: 500u16, n: 2i16 },
            Seg { lo: 20i16, k: 700u16, n: 3i16 },
            Seg { lo: 30i16, k: 900u16, n: 4i16 },
        ];
        static mut G_BALLS: [Ball; 2] = [
            Ball { x: 25i16, acc: 0i16 },
            Ball { x: 35i16, acc: 0i16 },
        ];

        #[inline(never)]
        fn proj_mul32(x: i16, wi: u16) -> i16 {
            let d: u32 = (x as u32) *% (SEGS[wi].k as u32);
            (d >> 8u32) as i16
        }

        #[inline(never)]
        fn proj_umulsat32(x: i16, wi: u16) -> i16 {
            let d: u32 = (x as u32) *| (SEGS[wi].k as u32);
            (d >> 8u32) as i16
        }

        #[inline(never)]
        fn proj_smulsat32(x: i16, wi: u16) -> i16 {
            let d: i32 = (x as i32) *| (SEGS[wi].k as i32);
            (d >> 8i32) as i16
        }

        #[inline(never)]
        fn proj_udivrem32(x: i16, wi: u16) -> i16 {
            let num: u32 = ((x as u32) << 12u32) +% (SEGS[wi].k as u32);
            let den: u32 = (SEGS[wi].k as u32) +% 17u32;
            let q: u32 = num / den;
            let r: u32 = num % den;
            ((q +% r) & 0xFFu32) as i16
        }

        #[inline(never)]
        fn proj_sdivrem32(x: i16, wi: u16) -> i16 {
            let num: i32 = -(((x as i32) << 12i32) +% (SEGS[wi].k as i32));
            let den: i32 = (SEGS[wi].k as i32) +% 19i32;
            let q: i32 = num / den;
            let r: i32 = num % den;
            ((q +% r) as i16)
        }

        #[inline(never)]
        fn walk_mul32(b: &mut Ball) {
            for wi in 0u16..4u16 {
                if b.x < SEGS[wi].lo {
                    continue;
                }
                b.acc = b.acc +% proj_mul32(b.x, wi) +% SEGS[wi].n;
            }
        }

        #[inline(never)]
        fn walk_all(b: &mut Ball) {
            for wi in 0u16..4u16 {
                if b.x < SEGS[wi].lo {
                    continue;
                }
                let t0: i16 = proj_umulsat32(b.x, wi);
                let t1: i16 = proj_smulsat32(b.x, wi);
                let t2: i16 = proj_udivrem32(b.x, wi);
                let t3: i16 = proj_sdivrem32(b.x, wi);
                b.acc = b.acc +% t0 +% t1 +% t2 +% t3 +% SEGS[wi].n;
            }
        }

        pub fn run_mul32(i: u8) -> i16 {
            G_BALLS[i].acc = 0i16;
            walk_mul32(&mut G_BALLS[i]);
            G_BALLS[i].acc
        }

        pub fn run_all(i: u8) -> i16 {
            G_BALLS[i].acc = 0i16;
            walk_all(&mut G_BALLS[i]);
            G_BALLS[i].acc
        }
    "#;
    let segs: [(i16, u16, i16); 4] = [(0, 300, 1), (10, 500, 2), (20, 700, 3), (30, 900, 4)];
    let expected_all = |x: i16| -> i16 {
        let mut acc: i16 = 0;
        for &(lo, k, n) in &segs {
            if x < lo {
                continue;
            }
            let t0 = (((x as u32).saturating_mul(k as u32)) >> 8) as i16;
            let t1 = (((x as i32).saturating_mul(k as i32)) >> 8) as i16;
            let unum = ((x as u32) << 12).wrapping_add(k as u32);
            let uden = (k as u32).wrapping_add(17);
            let t2 = ((unum / uden).wrapping_add(unum % uden) & 0xFF) as i16;
            let snum = -(((x as i32) << 12).wrapping_add(k as i32));
            let sden = (k as i32).wrapping_add(19);
            let t3 = (snum / sden).wrapping_add(snum % sden) as i16;
            acc = acc
                .wrapping_add(t0)
                .wrapping_add(t1)
                .wrapping_add(t2)
                .wrapping_add(t3)
                .wrapping_add(n);
        }
        acc
    };
    let prog_speed = aun_front::compile_str(0, src).expect("front");
    let mut prog_size = prog_speed.clone();
    prog_size.opt_goal = aun_ir::OptGoal::Size;
    for (mode, prog, opts) in [
        ("debug", &prog_speed, CompileOptions::debug()),
        ("release_speed", &prog_speed, CompileOptions::release()),
        ("release_size", &prog_size, CompileOptions::release()),
    ] {
        let out = aun_z80::compile_z80_with_options(prog, &[], opts)
            .unwrap_or_else(|e| panic!("[{mode}]: {e}"));
        if mode != "debug" {
            let body = out
                .asm_listing
                .split("walk_mul32:\n")
                .nth(1)
                .expect("walk_mul32")
                .split("\n\n")
                .next()
                .unwrap();
            assert!(
                body.contains("push iy") && body.contains("add iy, de"),
                "[{mode}] walk_mul32 should keep SEGS pointer in IY across call:\n{body}"
            );
        }
        let mut cpu = Z80::new();
        let mut hal = MockHal::default();
        cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
            .copy_from_slice(&out.resident_bin);
        if let Some(&init) = out.symbols.get("__aun_startup_init") {
            cpu.call(&mut hal, init, 0, 50_000);
        }
        cpu.a = 0;
        cpu.call(&mut hal, out.symbols["run_mul32"], 0, 100_000);
        assert_eq!(cpu.hl() as i16, 151, "[{mode}] run_mul32(0)");
        cpu.a = 1;
        cpu.call(&mut hal, out.symbols["run_mul32"], 1, 100_000);
        assert_eq!(cpu.hl() as i16, 337, "[{mode}] run_mul32(1)");

        cpu.a = 0;
        cpu.call(&mut hal, out.symbols["run_all"], 0, 200_000);
        assert_eq!(cpu.hl() as i16, expected_all(25), "[{mode}] run_all(0)");
        cpu.a = 1;
        cpu.call(&mut hal, out.symbols["run_all"], 1, 200_000);
        assert_eq!(cpu.hl() as i16, expected_all(35), "[{mode}] run_all(1)");
    }
}

#[test]
fn z80_e2e_phase3_impl_receiver_methods_pin_ix_across_subtree() {
    let src = r#"
        enum EnvPhase: u8 { Attack = 0u8, Decay = 1u8, Hold = 2u8 }
        impl EnvPhase {
            fn is_active(self) -> bool { self != Self::Hold }
            fn next(self) -> Self {
                if self == Self::Attack { Self::Decay }
                else if self == Self::Decay { Self::Hold }
                else { Self::Hold }
            }
        }

        struct Ch {
            vol: u8 in 0..=15,
            acc: u16,
            phase: EnvPhase,
            step_cnt: u8,
        }

        impl Ch {
            fn new(vol: u8 in 0..=15) -> Self {
                Self { vol: vol, acc: 0u16, phase: EnvPhase::Attack, step_cnt: 0u8 }
            }

            #[inline(never)]
            fn advance_env(&mut self, delta: u8) {
                if self.phase.is_active() {
                    self.acc = self.acc +% (delta as u16) +% (self.vol as u16);
                    self.phase = self.phase.next();
                }
                self.step_cnt = self.step_cnt +% 1u8;
            }

            #[inline(never)]
            fn tick(&mut self, delta: u8) -> u16 {
                self.advance_env(delta);
                self.acc +% (self.step_cnt as u16)
            }
        }

        static mut CHANNELS: [Ch; 2] = [
            Ch { vol: 5u8, acc: 10u16, phase: EnvPhase::Attack, step_cnt: 0u8 },
            Ch { vol: 12u8, acc: 20u16, phase: EnvPhase::Decay, step_cnt: 0u8 },
        ];

        pub fn run(idx: u8, delta: u8) -> u16 {
            let mut tmp = Ch::new(delta & 15u8);
            let t0 = tmp.tick(3u8);
            let t1 = CHANNELS[idx].tick(delta);
            t0 +% t1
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
            // Verify `Ch::tick` and `Ch::advance_env` pin `&mut self` in `IX` across the call subtree.
            let tick_body = out
                .asm_listing
                .split("Ch__tick:\n")
                .nth(1)
                .expect("Ch__tick label")
                .split("\n\n")
                .next()
                .unwrap();
            let adv_body = out
                .asm_listing
                .split("Ch__advance_env:\n")
                .nth(1)
                .expect("Ch__advance_env label")
                .split("\n\n")
                .next()
                .unwrap();
            assert!(
                tick_body.contains("call Ch__advance_env")
                    && adv_body.contains("(ix + "),
                "expected IX-pinned receiver call subtree:\n{tick_body}\n---\n{adv_body}"
            );
        }
        let mut cpu = Z80::new();
        let mut hal = MockHal::default();
        cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
            .copy_from_slice(&out.resident_bin);
        if let Some(&init) = out.symbols.get("__aun_startup_init") {
            cpu.call(&mut hal, init, 0, 50_000);
        }
        // idx=0, delta=7:
        // tmp: vol=7, acc=0 -> advance_env(3): acc=0+3+7=10, step_cnt=1 -> t0 = 11
        // CHANNELS[0]: vol=5, acc=10, Attack -> advance_env(7): acc=10+7+5=22, step_cnt=1 -> t1 = 23
        // total = 34
        cpu.a = 0;
        cpu.e = 7;
        cpu.call(&mut hal, out.symbols["run"], 0, 100_000);
        assert_eq!(cpu.hl(), 34, "[{mode}] run(0, 7)");

        // Second call idx=0, delta=4 (CHANNELS[0] is now Decay, acc=22, step_cnt=1):
        // tmp: vol=4, acc=0 -> advance_env(3): acc=7, step_cnt=1 -> t0 = 8
        // CHANNELS[0]: Decay -> acc=22+4+5=31, phase=Hold, step_cnt=2 -> t1 = 33
        // total = 41
        cpu.a = 0;
        cpu.e = 4;
        cpu.call(&mut hal, out.symbols["run"], 0, 100_000);
        assert_eq!(cpu.hl(), 41, "[{mode}] run(0, 4)");

        // Third call idx=0, delta=9 (CHANNELS[0] is now Hold, acc=31, step_cnt=2):
        // tmp: vol=9 -> acc=12, step_cnt=1 -> t0 = 13
        // CHANNELS[0]: Hold -> inactive, acc stays 31, step_cnt=3 -> t1 = 34
        // total = 47
        cpu.a = 0;
        cpu.e = 9;
        cpu.call(&mut hal, out.symbols["run"], 0, 100_000);
        assert_eq!(cpu.hl(), 47, "[{mode}] run(0, 9)");
    }
}

#[test]
fn z80_e2e_issue147_bcd_const_digit_loop_cmp_and_single_ldir_copy() {
    // #147:
    // 1. `m.digit(const k)` reads the nibble in place (no snapshot, no `__aun_bcd_digit_*` helper).
    // 2. BCD `!=` on multi-byte BCD uses a compact `djnz` loop instead of unrolling 5x.
    // 3. `PREV = SC` between non-overlapping statics emits a single `ldir` (no temp snapshot).
    let src = r#"
        static mut SC: bcd<10> = 1234567890u32 as bcd<10>;
        static mut PREV: bcd<10> = 0u32 as bcd<10>;
        static mut LINE: [u8; 4] = [0u8; 4];

        pub fn show_mult(raw: u16) -> u16 {
            let m: bcd<4> = raw as bcd<4>;
            LINE[0u8] = b'0' +% m.digit(3u8);
            LINE[1u8] = b'0' +% m.digit(2u8);
            LINE[2u8] = b'0' +% m.digit(1u8);
            LINE[3u8] = b'0' +% m.digit(0u8);
            ((LINE[0u8] as u16) << 8u16) | (LINE[3u8] as u16)
        }

        pub fn score_changed() -> u8 {
            if SC != PREV {
                PREV = SC;
                return 1u8;
            }
            0u8
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("compile_z80");

    let mult_body = out
        .asm_listing
        .split("show_mult:\n")
        .nth(1)
        .expect("show_mult")
        .split("\n\n")
        .next()
        .unwrap();
    assert!(
        !mult_body.contains("__aun_bcd_digit_"),
        "constant m.digit(k) must not call __aun_bcd_digit_*:\n{mult_body}"
    );

    let sc_body = out
        .asm_listing
        .split("score_changed:\n")
        .nth(1)
        .expect("score_changed")
        .split("\n\n")
        .next()
        .unwrap();
    assert!(
        sc_body.contains("djnz"),
        "bcd<10> != should use compact djnz loop:\n{sc_body}"
    );
    assert_eq!(
        sc_body.matches("ldir").count(),
        1,
        "PREV = SC between disjoint statics should use a single ldir:\n{sc_body}"
    );

    // Runtime verification
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    if let Some(&init) = out.symbols.get("__aun_startup_init") {
        cpu.call(&mut hal, init, 0, 50_000);
    }
    cpu.call(&mut hal, out.symbols["show_mult"], 4729, 100_000);
    assert_eq!(cpu.hl(), ((b'4' as u16) << 8) | (b'9' as u16));

    cpu.call(&mut hal, out.symbols["score_changed"], 0, 100_000);
    assert_eq!(cpu.a, 1);
    cpu.call(&mut hal, out.symbols["score_changed"], 0, 100_000);
    assert_eq!(cpu.a, 0);
}

#[test]
fn z80_e2e_issue148_fixed_static_locals_rematerialize_across_calls() {
    // #148: Locals loaded from a fixed-address static that is not written by intervening
    // calls must be rematerialized directly from the static instead of spilled to Uchiguri RAM.
    let src = r#"
        struct St { a: u8, b: u8, c: u8, d: u8 }
        static mut G: St @ 0xD200u16;
        static mut LINE: [u8; 8] = [0u8; 8];

        #[inline(never)]
        fn put(pos: u8, v: u8) {
            LINE[pos] = v;
        }

        #[inline(never)]
        fn clobber_g(v: u8) {
            G.c = v;
        }

        pub fn draw() -> u8 {
            let a: u8 = G.a;
            let b: u8 = G.b;
            let c: u8 = G.c;
            put(0u8, a);
            put(1u8, b);
            put(2u8, c);
            put(3u8, a +% b +% c);
            LINE[3u8]
        }

        pub fn draw_clobbered() -> u8 {
            let a: u8 = G.a;
            let b: u8 = G.b;
            let c: u8 = G.c;
            clobber_g(99u8);
            put(0u8, a);
            put(1u8, b);
            put(2u8, c);
            put(3u8, a +% b +% c);
            LINE[3u8]
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("compile_z80");

    let draw_body = out
        .asm_listing
        .split("draw:\n")
        .nth(1)
        .expect("draw")
        .split("\n\n")
        .next()
        .unwrap();
    // No spill stores to __aun_ram inside `draw` (a, b, c reload directly from 0xD200..0xD202).
    assert!(
        !draw_body.contains("ld (__aun_ram"),
        "draw should rematerialize G.a/b/c from 0xD200..0xD202 instead of spilling to __aun_ram:\n{draw_body}"
    );
    assert!(
        draw_body.contains("ld a, (0xD202)"),
        "draw should reload G.c directly from 0xD202:\n{draw_body}"
    );

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    if let Some(&init) = out.symbols.get("__aun_startup_init") {
        cpu.call(&mut hal, init, 0, 50_000);
    }
    cpu.ram[0xD200] = 10;
    cpu.ram[0xD201] = 20;
    cpu.ram[0xD202] = 30;
    cpu.call(&mut hal, out.symbols["draw"], 0, 100_000);
    assert_eq!(cpu.a, 60);

    // Soundness: when a callee mutates G.c, `c` must keep its snapshot (30, not 99).
    cpu.ram[0xD200] = 10;
    cpu.ram[0xD201] = 20;
    cpu.ram[0xD202] = 30;
    cpu.call(&mut hal, out.symbols["draw_clobbered"], 0, 100_000);
    assert_eq!(cpu.a, 60);
    assert_eq!(cpu.ram[0xD202], 99);
}

#[test]
fn z80_e2e_issue150_leaf_helpers_entry_params_osr_and_bcd_unroll() {
    // #150:
    // 1. Entry register args move directly via register moves (`ld b, c` / `ld c, a`)
    //    and store straight into struct literal fields without Uchiguri round-trips.
    // 2. `LINE[p] = s[i]; p = p +% 1u8;` strength-reduces `LINE[p]` to a running pointer.
    // 3. `(val as bcd<2>).digits_msd_padded()` unrolls to straight-line nibble extracts.
    let src = r#"
        struct FillOp { col: u8, y: u8, w: u8, h: u8, color: u8 }
        static mut LINE: [u8; 44] = [0u8; 44];
        static mut LAST_SUM: u8 = 0u8;

        #[inline(never)]
        fn sink_op(op: &FillOp) {
            LAST_SUM = op.col +% op.y +% op.w +% op.h +% op.color;
        }

        #[inline(never)]
        fn put_str(pos: u8, s: &const [u8]) {
            let mut p: u8 = pos;
            for i in 0u16..s.len() {
                LINE[p] = s[i];
                p = p +% 1u8;
            }
        }

        #[inline(never)]
        fn put_2d(pos: u8, val: u8) {
            let mut p: u8 = pos;
            for d in (val as bcd<2>).digits_msd_padded() {
                LINE[p] = b'0' +% d;
                p = p +% 1u8;
            }
        }

        #[inline(never)]
        fn fill_box(col: u8, y: u8, w: u8, h: u8, color: u8) {
            let op: FillOp = FillOp { col: col, y: y, w: w, h: h, color: color };
            sink_op(&op);
        }

        pub fn run() -> u8 {
            put_str(0u8, b"HI");
            put_2d(4u8, 42u8);
            fill_box(1u8, 2u8, 3u8, 4u8, 5u8);
            fill_box(1u8, 2u8, 3u8, 4u8, 5u8);
            fill_box(1u8, 2u8, 3u8, 4u8, 5u8);
            LAST_SUM
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("compile_z80");

    let fn_body = |name: &str| -> &str {
        out.asm_listing
            .split(&format!("{name}:\n"))
            .nth(1)
            .unwrap_or_else(|| panic!("missing {name}"))
            .split("\n\n")
            .next()
            .unwrap()
    };

    // 1. put_str: direct `ld b, c` + `ld c, a` (no param spill), and running pointer in loop
    let put_str_body = fn_body("put_str");
    assert!(
        put_str_body.contains("ld b, c"),
        "put_str should move len directly with `ld b, c`:\n{put_str_body}"
    );
    assert!(
        !put_str_body.contains("ld (__aun_ram"),
        "put_str should not spill entry reg params to __aun_ram:\n{put_str_body}"
    );
    let put_str_loop = put_str_body.split("put_str_bb2:\n").nth(1).unwrap_or("");
    assert!(
        !put_str_loop.contains("add hl, de"),
        "put_str loop should use a running pointer instead of recomputing &LINE[p]:\n{put_str_body}"
    );

    // 2. put_2d: unrolled bcd<2> digits_msd_padded() with zero branches
    let put_2d_body = fn_body("put_2d");
    assert!(
        !put_2d_body.contains("jr ") && !put_2d_body.contains("jp "),
        "put_2d should unroll bcd<2>.digits_msd_padded() without loop branches:\n{put_2d_body}"
    );

    // 3. fill_box: all 5 register params stored straight into FillOp (exact 5 stores, no param spills)
    let fill_box_body = fn_body("fill_box");
    let store_count = fill_box_body.matches("ld (__aun_ram").count();
    assert_eq!(
        store_count, 5,
        "fill_box should store 5 reg params straight into FillOp (got {store_count} stores):\n{fill_box_body}"
    );

    // Runtime verification
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    if let Some(&init) = out.symbols.get("__aun_startup_init") {
        cpu.call(&mut hal, init, 0, 50_000);
    }
    cpu.call(&mut hal, out.symbols["run"], 0, 100_000);
    assert_eq!(cpu.a, 15);
    let line_addr = out.symbols["LINE"] as usize;
    assert_eq!(cpu.ram[line_addr], b'H');
    assert_eq!(cpu.ram[line_addr + 1], b'I');
    assert_eq!(cpu.ram[line_addr + 4], b'4');
    assert_eq!(cpu.ram[line_addr + 5], b'2');
}

#[test]
fn z80_e2e_issue154_size_goal_uses_cmp_s16_helper_in_loop_hot_fn() {
    // #154: Under OptGoal::Size, loop-hot functions (and loops) should use __aun_cmp_s16
    // instead of expanding 15-byte inline `jp pe, *_cmp_ovf_*` stubs, while OptGoal::Speed
    // keeps the inline form in loop-hot code.
    let src = r#"
        static mut A: i16 = 0i16;
        static mut B: i16 = 0i16;
        static mut C: i16 = 0i16;
        static mut ACC: u8 = 0u8;

        #[inline(never)]
        fn step_hot() {
            if A < 123i16 { ACC = ACC +% 1u8; }
            if B > -45i16 { ACC = ACC +% 2u8; }
            if C <= 77i16 { ACC = ACC +% 4u8; }
        }

        pub fn main() -> u8 {
            ACC = 0u8;
            for _ in 0u8..3u8 {
                step_hot();
            }
            ACC
        }
    "#;
    let mut prog_size = aun_front::compile_str(0, src).expect("front");
    prog_size.opt_goal = aun_ir::OptGoal::Size;
    let out_size = aun_z80::compile_z80_with_options(&prog_size, &[], CompileOptions::release())
        .expect("compile_z80 size");

    let mut prog_speed = aun_front::compile_str(0, src).expect("front");
    prog_speed.opt_goal = aun_ir::OptGoal::Speed;
    let out_speed = aun_z80::compile_z80_with_options(&prog_speed, &[], CompileOptions::release())
        .expect("compile_z80 speed");

    let step_size = out_size
        .asm_listing
        .split("step_hot:\n")
        .nth(1)
        .expect("step_hot size")
        .split("\n\n")
        .next()
        .unwrap();
    assert!(
        step_size.contains("call __aun_cmp_s16"),
        "OptGoal::Size should use __aun_cmp_s16 in loop-hot step_hot:\n{step_size}"
    );
    assert!(
        !step_size.contains("_cmp_ovf_"),
        "OptGoal::Size should not emit inline _cmp_ovf_ stubs in step_hot:\n{step_size}"
    );

    let step_speed = out_speed
        .asm_listing
        .split("step_hot:\n")
        .nth(1)
        .expect("step_hot speed")
        .split("\n\n")
        .next()
        .unwrap();
    assert!(
        !step_speed.contains("call __aun_cmp_s16"),
        "OptGoal::Speed should keep inline signed i16 compares in loop-hot step_hot:\n{step_speed}"
    );

    // Runtime verification under OptGoal::Size
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out_size.code_origin as usize..out_size.code_origin as usize + out_size.resident_bin.len()]
        .copy_from_slice(&out_size.resident_bin);
    if let Some(&init) = out_size.symbols.get("__aun_startup_init") {
        cpu.call(&mut hal, init, 0, 50_000);
    }
    let write_i16 = |cpu: &mut Z80, sym: &str, v: i16| {
        let a = out_size.symbols[sym] as usize;
        let b = v.to_le_bytes();
        cpu.ram[a] = b[0];
        cpu.ram[a + 1] = b[1];
    };
    write_i16(&mut cpu, "A", 10);
    write_i16(&mut cpu, "B", -10);
    write_i16(&mut cpu, "C", 100);
    cpu.call(&mut hal, out_size.symbols["main"], 0, 50_000);
    // 3 iterations * (1 + 2 + 0) = 9
    assert_eq!(cpu.a, 9);
}

#[test]
fn z80_e2e_issue155_call_u16_uses_jp_hl_without_iy_save() {
    // #155: `call_u16(fp, u8_arg)` (0 args or 1-byte arg in A) has HL free and should
    // dispatch through `__aun_jp_hl` (`jp (hl)`) with zero `push iy` / `pop iy` overhead.
    let src = r#"
        static mut FP: u16 = 0u16;
        static mut V: u8 = 0u8;
        static mut ACC: u8 = 0u8;

        #[inline(never)]
        pub fn callee(x: u8) {
            ACC = ACC +% x;
        }

        pub fn run() -> u8 {
            unsafe { call_u16(FP, V) };
            unsafe { call_u16(FP, V +% 1u8) };
            ACC
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("compile_z80");

    assert!(
        out.asm_listing.contains("__aun_jp_hl"),
        "expected __aun_jp_hl trampoline:\n{}",
        out.asm_listing
    );
    assert!(
        !out.asm_listing.contains("push iy"),
        "call_u16(fp, u8) should not emit push iy:\n{}",
        out.asm_listing
    );

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    if let Some(&init) = out.symbols.get("__aun_startup_init") {
        cpu.call(&mut hal, init, 0, 50_000);
    }
    let fp_addr = out.symbols["FP"] as usize;
    let callee_addr = out.symbols["callee"];
    let [lo, hi] = callee_addr.to_le_bytes();
    cpu.ram[fp_addr] = lo;
    cpu.ram[fp_addr + 1] = hi;
    cpu.ram[out.symbols["V"] as usize] = 10;
    cpu.call(&mut hal, out.symbols["run"], 0, 50_000);
    // callee(10) + callee(11) = 21
    assert_eq!(cpu.a, 21);
}

#[test]
fn z80_e2e_issue170_mut_array_param_loop_cursor_initialized() {
    let src = r#"
        struct St { pad: u8, ramp_cd: [u8; 3], fuma_cd: [u8; 3], tail: u8 }
        static mut S: St;

        #[inline(never)]
        fn dec3(cd: &mut [u8; 3]) {
            for i in 0u8..3u8 {
                if cd[i] > 0u8 {
                    cd[i] = cd[i] -% 1u8;
                }
            }
        }

        pub fn main() -> u16 {
            S.pad = 0xAAu8;
            S.ramp_cd = [3u8, 0u8, 1u8];
            S.fuma_cd = [2u8, 2u8, 0u8];
            S.tail = 0x55u8;
            dec3(&mut S.ramp_cd);
            dec3(&mut S.fuma_cd);
            if S.pad != 0xAAu8 || S.tail != 0x55u8 {
                return 0xFF00u16;
            }
            if S.ramp_cd[0] != 2u8 || S.ramp_cd[1] != 0u8 || S.ramp_cd[2] != 0u8 {
                return 0xFF01u16;
            }
            if S.fuma_cd[0] != 1u8 || S.fuma_cd[1] != 1u8 || S.fuma_cd[2] != 0u8 {
                return 0xFF02u16;
            }
            0x0042u16
        }
    "#;
    for (label, base_opts, opt_goal) in [
        ("debug/speed", CompileOptions::debug(), aun_ir::OptGoal::Speed),
        ("release/speed", CompileOptions::release(), aun_ir::OptGoal::Speed),
        ("release/size", CompileOptions::release(), aun_ir::OptGoal::Size),
    ] {
        let mut prog = aun_front::compile_str(0, src).expect("front");
        prog.opt_goal = opt_goal;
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

        let mut cpu = Z80::new();
        let mut hal = MockHal::default();
        cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
            .copy_from_slice(&out.resident_bin);
        cpu.sp = 0xBFFF;
        cpu.write8(0xFFFF, 0x76);
        cpu.push16(0xFFFF);
        // Poison DE with a stray RAM address before calling main so any uninitialized DE cursor fails loudly.
        cpu.d = 0x90;
        cpu.e = 0x00;
        cpu.pc = out.code_origin;
        cpu.halted = false;
        while !cpu.halted {
            assert!(cpu.steps < 50_000, "Z80 timeout on #170 ({label})");
            cpu.step(&mut hal);
        }
        assert_eq!(cpu.sp, 0xBFFF, "SP mismatch ({label})");
        assert_eq!(
            cpu.hl(),
            0x0042,
            "wrong result on #170 ({label}):\n{}",
            out.asm_listing
        );
    }
}

#[test]
fn z80_e2e_issue168_array_equality_compares_contents_in_interp_and_z80() {
    let src = r#"
        static mut M: [u8; 4] = [0x42u8, 0x38u8, 0x38u8, 0x54u8];
        static mut BIG_A: [u8; 12] = [1u8, 2u8, 3u8, 4u8, 5u8, 6u8, 7u8, 8u8, 9u8, 10u8, 11u8, 12u8];
        static mut BIG_B: [u8; 12] = [1u8, 2u8, 3u8, 4u8, 5u8, 6u8, 7u8, 8u8, 9u8, 10u8, 11u8, 12u8];

        #[inline(never)]
        fn check_lit() -> u8 {
            if M == [0x42u8, 0x38u8, 0x38u8, 0x54u8] { 1u8 } else { 0u8 }
        }

        #[inline(never)]
        fn check_ne() -> u8 {
            if M != [0x42u8, 0x38u8, 0x38u8, 0x00u8] { 1u8 } else { 0u8 }
        }

        #[inline(never)]
        fn check_big() -> u8 {
            if BIG_A == BIG_B { 1u8 } else { 0u8 }
        }

        pub fn main() -> u16 {
            let mut r: u8 = 0u8;
            if check_lit() == 1u8 { r = r | 1u8; }
            if check_ne() == 1u8 { r = r | 2u8; }
            if check_big() == 1u8 { r = r | 4u8; }
            M[2] = 0x99u8;
            if check_lit() == 0u8 { r = r | 8u8; }
            BIG_B[11] = 99u8;
            if check_big() == 0u8 { r = r | 16u8; }
            let eq_val: bool = M == [0x42u8, 0x38u8, 0x99u8, 0x54u8];
            if eq_val { r = r | 32u8; }
            r as u16
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front");

    // Verify Z80 execution in debug and release.
    for (label, base_opts) in [
        ("debug", CompileOptions::debug()),
        ("release", CompileOptions::release()),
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
            assert!(cpu.steps < 50_000, "Z80 timeout on #168 ({label})");
            cpu.step(&mut hal);
        }
        assert_eq!(cpu.hl(), 63, "Z80 mismatch on #168 ({label}):\n{}", out.asm_listing);
    }
}

#[test]
fn z80_e2e_issue115_subslice_const_fold_and_runtime() {
    let src = r#"
        const MSG: [u8; 8] = [72u8, 69u8, 76u8, 76u8, 79u8, 33u8, 33u8, 0u8];
        static mut BUF: [u8; 6];

        #[inline(never)]
        fn sum(s: &const [u8]) -> u16 {
            let mut acc: u16 = 0u16;
            let n: u8 = s.len() as u8;
            for i in 0u8..n {
                acc = acc +% (s[i as u16] as u16);
            }
            acc
        }

        #[inline(never)]
        fn fill(s: &mut [u8], v: u8) {
            let n: u8 = s.len() as u8;
            for i in 0u8..n {
                s[i as u16] = v;
            }
        }

        pub fn main() -> u16 {
            let a: u16 = sum(&MSG[2..5]);      // 76 + 76 + 79 = 231
            let b: u16 = sum(&MSG[..2]);       // 72 + 69 = 141
            let c: u16 = sum(&MSG[5..]);       // 33 + 33 + 0 = 66
            let sub: &const [u8] = &MSG[1..6];
            let d: u16 = sum(&sub[1..4]);      // 76 + 76 + 79 = 231
            fill(&mut BUF[1..4], 5u8);
            let e: u16 = (BUF[0] as u16) +% (BUF[1] as u16) +% (BUF[3] as u16) +% (BUF[4] as u16); // 10
            a +% b +% c +% d +% e              // 231 + 141 + 66 + 231 + 10 = 679
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front");
    for (label, base_opts) in [
        ("debug", CompileOptions::debug()),
        ("release", CompileOptions::release()),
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
        if label == "release" {
            // Constant sub-slice `&MSG[2..5]` folds to `MSG + 2`.
            assert!(
                out.asm_listing.contains("MSG + 2"),
                "expected constant sub-slice `&MSG[2..5]` to fold to `MSG + 2`:\n{}",
                out.asm_listing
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
            assert!(cpu.steps < 50_000, "Z80 timeout on #115 ({label})");
            cpu.step(&mut hal);
        }
        assert_eq!(cpu.hl(), 679, "Z80 mismatch on #115 ({label}):\n{}", out.asm_listing);
    }
}

#[test]
fn z80_e2e_issue172_iy_loop_ptr_passed_as_ix_arg() {
    let src = r#"
        struct InputState { flip_l: u8, flip_r: u8, plunger: u8, nudge_dir: i8 }
        struct Ball { active: u8, x: i16, y: i16, vx: i16, vy: i16, flags: u8 }

        static mut INP: InputState;
        static mut BALLS: [Ball; 4];

        #[inline(never)]
        fn step_ball_substep(b: &mut Ball, boost: u8, ndg: i8) {
            b.vx = b.vx +% (ndg as i16);
            b.x = b.x +% b.vx +% (boost as i16);
            b.y = b.y +% b.vy;
            b.flags = b.flags | 1u8;
        }

        #[inline(never)]
        pub fn physics_step_frame(_gs: u16, inp: &InputState) {
            let fl: u8 = inp.flip_l;
            let fr: u8 = inp.flip_r;
            let pl: u8 = inp.plunger;
            let ndg: i8 = inp.nudge_dir;
            let boost: u8 = fl +% fr +% pl;
            for i in 0u8..4u8 {
                let b = &mut BALLS[i as u16];
                if b.active != 0u8 {
                    b.vy = b.vy +% 1i16;
                    step_ball_substep(b, boost, ndg);
                }
            }
        }

        pub fn main() -> u16 {
            INP = InputState { flip_l: 2u8, flip_r: 3u8, plunger: 1u8, nudge_dir: 4i8 };
            BALLS[0] = Ball { active: 1u8, x: 100i16, y: 200i16, vx: 5i16, vy: 10i16, flags: 0u8 };
            BALLS[2] = Ball { active: 1u8, x: 300i16, y: 400i16, vx: 1i16, vy: 2i16, flags: 0u8 };
            physics_step_frame(0u16, &INP);
            // BALLS[0]: vx = 9, vy = 11, x = 100 + 9 + 6 = 115, y = 211, flags = 1
            // BALLS[2]: vx = 5, vy = 3, x = 300 + 5 + 6 = 311, y = 403, flags = 1
            if BALLS[0].x != 115i16 || BALLS[0].y != 211i16 || BALLS[0].flags != 1u8 {
                return 0xFF01u16;
            }
            if BALLS[2].x != 311i16 || BALLS[2].y != 403i16 || BALLS[2].flags != 1u8 {
                return 0xFF02u16;
            }
            if BALLS[1].active != 0u8 || BALLS[3].active != 0u8 {
                return 0xFF03u16;
            }
            0x0072u16
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front");
    for (label, base_opts) in [
        ("debug", CompileOptions::debug()),
        ("release", CompileOptions::release()),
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
            assert!(cpu.steps < 50_000, "Z80 timeout on #172 ({label})");
            cpu.step(&mut hal);
        }
        assert_eq!(
            cpu.hl(),
            0x0072,
            "Z80 mismatch on #172 ({label}):\n{}",
            out.asm_listing
        );
    }
}

#[test]
fn z80_e2e_issue175_cold_ref_param_yields_ix_to_hot_loop_pointer() {
    let src = r#"
        struct InputState {
            flip_l: u8,
            flip_r: u8,
            plunger: u8,
            nudge_dir: i8,
        }
        struct Ball {
            active: u8,
            x: u16,
            y: u16,
            vx: u8,
            vy: u8,
            flags: u8,
            spin: u8,
            timer: u8,
            pad0: u8,
            pad1: u8,
            pad2: u8,
            score_mul: u8,
        }
        static mut BALLS: [Ball; 4];
        static mut INP: InputState = InputState {
            flip_l: 1u8,
            flip_r: 2u8,
            plunger: 3u8,
            nudge_dir: 4i8,
        };

        #[inline(never)]
        pub fn read_input_pair(inp: &InputState) -> u8 {
            inp.flip_l +% inp.flip_r
        }

        #[inline(never)]
        pub fn physics_step_frame(_gs: u16, inp: &InputState) -> u8 {
            let fl: u8 = inp.flip_l;
            let fr: u8 = inp.flip_r;
            let pl: u8 = inp.plunger;
            let nd: u8 = inp.nudge_dir as u8;
            let boost: u8 = fl +% fr +% pl +% nd;
            let mut acc: u8 = 0u8;
            for i in 0u8..4u8 {
                let bi: u16 = i as u16;
                if BALLS[bi].active != 0u8 {
                    BALLS[bi].vx = BALLS[bi].vx +% boost;
                    BALLS[bi].vy = BALLS[bi].vy +% 1u8;
                    BALLS[bi].score_mul = BALLS[bi].score_mul +% BALLS[bi].vx +% BALLS[bi].vy;
                    acc = acc +% BALLS[bi].score_mul;
                }
            }
            acc
        }

        pub fn main() -> u16 {
            BALLS[0].active = 1u8;
            BALLS[0].vx = 2u8;
            BALLS[0].vy = 3u8;
            BALLS[0].score_mul = 5u8;
            BALLS[2].active = 1u8;
            BALLS[2].vx = 1u8;
            BALLS[2].vy = 4u8;
            BALLS[2].score_mul = 7u8;
            let p: u8 = read_input_pair(&INP);
            let s: u8 = physics_step_frame(0u16, &INP);
            // boost = 1+2+3+4 = 10
            // ball 0: vx=12, vy=4, score_mul=5+12+4=21
            // ball 2: vx=11, vy=5, score_mul=7+11+5=23
            // s = 44 (0x2C), p = 3 (0x03) -> 0x032C
            ((p as u16) << 8u16) | (s as u16)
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

    let start_pair = out.asm_listing.find("read_input_pair:").unwrap();
    let end_pair = out.asm_listing[start_pair + 1..]
        .find("\nphysics_step_frame:")
        .unwrap();
    let pair_body = &out.asm_listing[start_pair..start_pair + 1 + end_pair];
    assert!(
        !pair_body.contains("push ix"),
        "short read-only entry prefix `read_input_pair` must not bind IX:\n{pair_body}"
    );

    let start_phys = out.asm_listing.find("physics_step_frame:").unwrap();
    let end_phys = out.asm_listing[start_phys + 1..]
        .find("\nmain:")
        .unwrap_or(out.asm_listing.len() - start_phys - 1);
    let phys_body = &out.asm_listing[start_phys..start_phys + 1 + end_phys];
    assert!(
        phys_body.contains("(ix +") && !phys_body.contains("(iy +"),
        "hot ball loop in `physics_step_frame` must get IX instead of being pushed to IY:\n{phys_body}"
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
        assert!(cpu.steps < 50_000, "Z80 timeout on #175:\n{}", out.asm_listing);
        cpu.step(&mut hal);
    }
    assert_eq!(cpu.hl(), 0x032C, "Z80 mismatch on #175:\n{}", out.asm_listing);
}

#[test]
fn z80_e2e_issue114_fixed_mul_hook_and_trunc_rounding() {
    // 1. Built-in #[fixed_rounding(trunc)] vs default floor on Z80 (both q8_8 and q10_6).
    let src = r#"
        #[inline(never)]
        fn mul_q88_floor(a: q8_8, b: q8_8) -> q8_8 {
            a *% b
        }

        #[inline(never)]
        #[fixed_rounding(trunc)]
        fn mul_q88_trunc(a: q8_8, b: q8_8) -> q8_8 {
            a *% b
        }

        #[inline(never)]
        fn mul_q106_floor(a: q10_6, b: q10_6) -> q10_6 {
            a *% b
        }

        #[inline(never)]
        #[fixed_rounding(trunc)]
        fn mul_q106_trunc(a: q10_6, b: q10_6) -> q10_6 {
            a *% b
        }

        pub fn main() -> u16 {
            // q8_8: -0.5 (-128) * 0.004 (1) = -128/256 -> floor = -1, trunc = 0
            let f8: i16 = mul_q88_floor(-0.5q8_8, 0.004q8_8).raw();
            let t8: i16 = mul_q88_trunc(-0.5q8_8, 0.004q8_8).raw();
            // q8_8 exact: -1.5 (-384) * 0.5 (128) = -49152/256 = -192 (exact in both!)
            let e8: i16 = mul_q88_trunc(-1.5q8_8, 0.5q8_8).raw();
            // q10_6: -0.5 (-32) * 0.016 (1) = -32/64 -> floor = -1, trunc = 0
            let f6: i16 = mul_q106_floor(-0.5q10_6, 0.016q10_6).raw();
            let t6: i16 = mul_q106_trunc(-0.5q10_6, 0.016q10_6).raw();
            // Check all 5 values and pack result bits: expect 0x001F
            let mut ok: u16 = 0u16;
            if f8 == -1i16 { ok = ok | 1u16; }
            if t8 == 0i16 { ok = ok | 2u16; }
            if e8 == -192i16 { ok = ok | 4u16; }
            if f6 == -1i16 { ok = ok | 8u16; }
            if t6 == 0i16 { ok = ok | 16u16; }
            ok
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
        out.asm_listing.contains("__aun_mulfix_s16_trunc"),
        "expected __aun_mulfix_s16_trunc helper:\n{}",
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
        assert!(cpu.steps < 50_000, "Z80 timeout on #114");
        cpu.step(&mut hal);
    }
    assert_eq!(cpu.hl(), 0x001F, "Z80 mismatch on #114:\n{}", out.asm_listing);

    // 2. Custom #[fixed_mul(q8_8)] extern "asm" hook linked with external ASM routine.
    let hook_src = r#"
        extern "asm" {
            #[fixed_mul(q8_8)]
            #[wcet(50T)]
            fn custom_fmul_q88(a: q8_8 in HL, b: q8_8 in DE) -> q8_8 in HL clobbers(AF, HL);
        }

        pub fn main() -> u16 {
            let r: q8_8 = 1.0q8_8 *% 2.0q8_8;
            r.raw() as u16
        }
    "#;
    let ext_asm = aun_z80::ExternalAsm {
        name: "custom_fmul.s".to_string(),
        source: r#"
.area _CODE
custom_fmul_q88::
    add hl, de
    ret
"#
        .to_string(),
        is_startup: false,
        owner_state: None,
    };
    let prog_h = aun_front::compile_str(0, hook_src).expect("front hook");
    let out_h = aun_z80::compile_z80_with_external_asms(
        &prog_h,
        &[ext_asm],
        CompileOptions {
            code_origin: 0x0100,
            ram_base: 0x9000,
            ..CompileOptions::release()
        },
    )
    .expect("z80 hook");
    assert!(
        out_h.asm_listing.contains("call custom_fmul_q88")
            || out_h.asm_listing.contains("jp custom_fmul_q88"),
        "#[fixed_mul(q8_8)] must emit call/tail-jump to bound extern even for constant operands:\n{}",
        out_h.asm_listing
    );
    let mut cpu2 = Z80::new();
    let mut hal2 = MockHal::default();
    cpu2.ram[out_h.code_origin as usize..out_h.code_origin as usize + out_h.resident_bin.len()]
        .copy_from_slice(&out_h.resident_bin);
    cpu2.sp = 0xBFFF;
    cpu2.write8(0xFFFF, 0x76);
    cpu2.push16(0xFFFF);
    cpu2.pc = out_h.code_origin;
    cpu2.halted = false;
    while !cpu2.halted {
        assert!(cpu2.steps < 50_000, "Z80 timeout on #114 hook");
        cpu2.step(&mut hal2);
    }
    // custom_fmul_q88 returns HL + DE = 0x0100 + 0x0200 = 0x0300 (proving the custom hook ran!)
    assert_eq!(cpu2.hl(), 0x0300, "Z80 hook mismatch on #114:\n{}", out_h.asm_listing);
}

#[test]
fn z80_e2e_issue103_soa_pool_aligned_field_arrays() {
    let src = r#"
        struct Bullet {
            x: u8,
            y: u8,
            vx: u8,
        }

        #[layout(soa, align(256))]
        static mut BULLETS: Pool<Bullet, 8>;

        pub fn main() -> u16 {
            let h0: Handle<Bullet> = BULLETS.alloc_or_panic(Bullet { x: 10u8, y: 20u8, vx: 3u8 });
            let h1: Handle<Bullet> = BULLETS.alloc_or_panic(Bullet { x: 40u8, y: 50u8, vx: 5u8 });
            for b in BULLETS.iter_mut() {
                b.x = b.x +% b.vx;
            }
            BULLETS.get_mut(h0).y = 77u8;
            let a: u8 = BULLETS.get(h0).x +% BULLETS.get(h0).y; // 13 + 77 = 90 (0x5A)
            BULLETS.free(h0);
            let mut bsum: u8 = 0u8;
            for h in BULLETS.iter_handles() {
                bsum = bsum +% BULLETS.get(h).x; // 45 (0x2D)
            }
            ((a as u16) << 8u16) | (bsum as u16)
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
    // Verify per-field arrays exist and are 256-byte aligned!
    for fname in ["__soa_BULLETS_x", "__soa_BULLETS_y", "__soa_BULLETS_vx"] {
        let g = out
            .globals
            .iter()
            .find(|g| g.name == fname)
            .unwrap_or_else(|| panic!("missing SoA field global `{fname}`"));
        assert_eq!(
            g.addr & 0xFF,
            0,
            "SoA field global `{fname}` at 0x{:04X} must be 256-byte aligned",
            g.addr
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
        assert!(cpu.steps < 50_000, "Z80 timeout on #103:\n{}", out.asm_listing);
        cpu.step(&mut hal);
    }
    assert_eq!(cpu.hl(), 0x5A2D, "Z80 mismatch on #103:\n{}", out.asm_listing);
}

#[test]
fn z80_e2e_issue186_loop_struct_ref_across_calls_uses_ix() {
    let src = r#"
        pub struct Ball {
            active: bool,
            x: i16,
            y: i16,
            vx: i16,
            vy: i16,
            x_px: u8,
            y_px: u16,
            in_shooter: bool,
            magnet_held: u8,
        }
        static mut BALLS: [Ball; 3] = [
            Ball { active: true, x: 0i16, y: 0i16, vx: 1i16, vy: 2i16, x_px: 50u8, y_px: 80u16, in_shooter: false, magnet_held: 0u8 },
            Ball { active: false, x: 0i16, y: 0i16, vx: 3i16, vy: 4i16, x_px: 50u8, y_px: 80u16, in_shooter: false, magnet_held: 0u8 },
            Ball { active: true, x: 0i16, y: 0i16, vx: 5i16, vy: 6i16, x_px: 55u8, y_px: 84u16, in_shooter: false, magnet_held: 0u8 },
        ];

        #[inline(never)]
        fn dist(a: u8, b: u8) -> u8 {
            if a > b { a -% b } else { b -% a }
        }

        pub fn swat(hx: u8, hsy: u8, nvx: i16, nvy: i16) -> bool {
            let mut hit: bool = false;
            for bi in 0u8..3u8 {
                let b: &mut Ball = &mut BALLS[bi];
                if b.active && !b.in_shooter && b.magnet_held == 0u8 {
                    if dist(b.x_px, hx) < 12u8 && dist((b.y_px >> 1u16) as u8, hsy) < 10u8 {
                        b.vx = nvx;
                        b.vy = nvy;
                        hit = true;
                    }
                }
            }
            hit
        }

        pub fn main() -> u8 {
            let ok: bool = swat(52u8, 41u8, 123i16, -45i16);
            if !ok { return 1u8; }
            if BALLS[0].vx != 123i16 || BALLS[0].vy != -45i16 { return 2u8; }
            if BALLS[1].vx != 3i16 || BALLS[1].vy != 4i16 { return 3u8; }
            if BALLS[2].vx != 123i16 || BALLS[2].vy != -45i16 { return 4u8; }
            0u8
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front compile #186");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("z80 release compile #186");

    let mut body = Vec::new();
    let mut in_fn = false;
    for line in out.asm_listing.lines() {
        if line == "swat:" {
            in_fn = true;
            continue;
        }
        if in_fn {
            if !line.is_empty()
                && !line.starts_with(' ')
                && !line.starts_with("swat_")
                && line.ends_with(':')
            {
                break;
            }
            body.push(line);
        }
    }
    let fn_asm = body.join("\n");
    assert!(
        fn_asm.contains("(ix +") && fn_asm.contains("add ix, de"),
        "issue #186: swat must promote loop &mut Ball to IX with (ix + d) field accesses and `add ix, de`:\n{fn_asm}"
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
        assert!(cpu.steps < 50_000, "Z80 timeout on #186");
        cpu.step(&mut hal);
    }
    assert_eq!(cpu.a, 0, "issue #186 runtime failed at step {}", cpu.a);
}

#[test]
fn z80_e2e_issue185_soa_struct_arrays_share_single_ix_base() {
    let src = r#"
        pub struct Proj {
            kind: [u8; 6],
            st: [u8; 6],
            tmr: [u8; 6],
            sx: [u8; 6],
            sy: [u8; 6],
            vx: [i8; 6],
            vy: [i8; 6],
        }
        static mut P: Proj = Proj {
            kind: [1u8, 0u8, 1u8, 1u8, 0u8, 0u8],
            st: [1u8, 0u8, 0u8, 1u8, 0u8, 0u8],
            tmr: [10u8, 0u8, 20u8, 30u8, 0u8, 0u8],
            sx: [50u8, 0u8, 15u8, 80u8, 0u8, 0u8],
            sy: [95u8, 0u8, 40u8, 98u8, 0u8, 0u8],
            vx: [3i8, 0i8, 2i8, -2i8, 0i8, 0i8],
            vy: [2i8, 0i8, 1i8, 5i8, 0i8, 0i8],
        };
        static mut HIT_MASK: u8 = 0u8;

        #[inline(never)]
        fn hit(pi: u8) {
            HIT_MASK = HIT_MASK | (1u8 << pi);
        }

        #[inline(never)]
        pub fn step() {
            for pi in 0u8..6u8 {
                let kind: u8 = P.kind[pi];
                if kind == 0u8 { continue; }
                let mut sx: u8 = P.sx[pi];
                let mut sy: u8 = P.sy[pi];
                let vx: i8 = P.vx[pi];
                let vy: i8 = P.vy[pi];
                if P.st[pi] == 1u8 { P.tmr[pi] = P.tmr[pi] +% 1u8; }
                sx = sx +% (vx as u8);
                sy = sy +% (vy as u8);
                if (sx -% 20u8) > 228u8 { P.kind[pi] = 0u8; continue; }
                P.sx[pi] = sx;
                P.sy[pi] = sy;
                if sy > 100u8 { hit(pi); }
            }
        }

        pub fn main() -> u8 {
            step();
            // slot 0: kind=1, st=1 -> tmr=11, sx=53, sy=97 (<=100, no hit)
            if P.tmr[0] != 11u8 { return 1u8; }
            if P.sx[0] != 53u8 { return 2u8; }
            if P.sy[0] != 97u8 { return 3u8; }
            // slot 2: kind=1, st=0 -> tmr=20, sx=17 -> (17 -% 20) = 253 > 228 -> kind=0, sx unchanged
            if P.kind[2] != 0u8 { return 4u8; }
            if P.sx[2] != 15u8 { return 5u8; }
            // slot 3: kind=1, st=1 -> tmr=31, sx=78, sy=103 (>100 -> hit(3))
            if P.tmr[3] != 31u8 { return 6u8; }
            if P.sx[3] != 78u8 { return 7u8; }
            if P.sy[3] != 103u8 { return 8u8; }
            if HIT_MASK != 8u8 { return 9u8; }
            0u8
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front #185");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("z80 release compile #185");

    let mut body = Vec::new();
    let mut in_fn = false;
    for line in out.asm_listing.lines() {
        if line == "step:" {
            in_fn = true;
            continue;
        }
        if in_fn {
            if !line.is_empty()
                && !line.starts_with(' ')
                && !line.starts_with("step_")
                && line.ends_with(':')
            {
                break;
            }
            body.push(line);
        }
    }
    let fn_asm = body.join("\n");
    assert!(
        fn_asm.contains("(ix + 0)")
            && fn_asm.contains("(ix + 6)")
            && fn_asm.contains("(ix + 12)")
            && fn_asm.contains("(ix + 18)")
            && fn_asm.contains("(ix + 24)")
            && fn_asm.contains("(ix + 30)")
            && fn_asm.contains("(ix + 36)")
            && fn_asm.contains("inc ix"),
        "issue #185: step must share a single IX base pointer with displacements and `inc ix`:\n{fn_asm}"
    );
    assert!(
        !fn_asm.contains("add hl, de"),
        "issue #185: step must not recompute array element addresses with `add hl, de`:\n{fn_asm}"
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
        assert!(cpu.steps < 50_000, "Z80 timeout on #185");
        cpu.step(&mut hal);
    }
    assert_eq!(cpu.a, 0, "issue #185 runtime failed at step {}", cpu.a);
}

#[test]
fn z80_e2e_issue195_single_static_array_loop_uses_ptr_iv_and_djnz() {
    let src = r#"
        pub struct St { a: u8, cd: [u8; 3], flash: [u8; 5] }
        static mut ST: St = St {
            a: 9u8,
            cd: [0u8, 1u8, 5u8],
            flash: [0u8, 3u8, 0u8, 2u8, 1u8],
        };

        #[inline(never)]
        pub fn tick() {
            for bi in 0u8..3u8 {
                ST.cd[bi] = ST.cd[bi] -| 1u8;
            }
            for i in 0u8..5u8 {
                if ST.flash[i] > 0u8 { ST.flash[i] = ST.flash[i] -% 1u8; }
            }
        }

        pub fn main() -> u8 {
            tick();
            if ST.cd[0] != 0u8 { return 1u8; }
            if ST.cd[1] != 0u8 { return 2u8; }
            if ST.cd[2] != 4u8 { return 3u8; }
            if ST.flash[0] != 0u8 { return 4u8; }
            if ST.flash[1] != 2u8 { return 5u8; }
            if ST.flash[2] != 0u8 { return 6u8; }
            if ST.flash[3] != 1u8 { return 7u8; }
            if ST.flash[4] != 0u8 { return 8u8; }
            0u8
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front #195");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("z80 release compile #195");

    let mut body = Vec::new();
    let mut in_fn = false;
    for line in out.asm_listing.lines() {
        if line == "tick:" {
            in_fn = true;
            continue;
        }
        if in_fn {
            if !line.is_empty()
                && !line.starts_with(' ')
                && !line.starts_with("tick_")
                && line.ends_with(':')
            {
                break;
            }
            body.push(line);
        }
    }
    let fn_asm = body.join("\n");
    assert_eq!(
        fn_asm.matches("djnz ").count(),
        2,
        "issue #195: both single-array constant-trip loops must use djnz:\n{fn_asm}"
    );
    assert!(
        !fn_asm.contains("add hl, de"),
        "issue #195: single-array loops must use a pointer IV instead of recomputing &ARR[i] with add hl, de:\n{fn_asm}"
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
        assert!(cpu.steps < 50_000, "Z80 timeout on #195");
        cpu.step(&mut hal);
    }
    assert_eq!(cpu.a, 0, "issue #195 runtime failed at step {}", cpu.a);
}

#[test]
fn z80_e2e_issue196_non_loop_mixed_size_sibling_arrays_share_ix() {
    let src = r#"
        pub struct Shuriken {
            act: [u8; 4],
            x: [i16; 4],
            y: [i16; 4],
            vx: [i16; 4],
            vy: [i16; 4],
        }
        static mut SH: Shuriken = Shuriken {
            act: [1u8, 0u8, 1u8, 0u8],
            x: [100i16, 0i16, 200i16, 0i16],
            y: [16000i16, 0i16, 17200i16, 0i16],
            vx: [28i16, 0i16, -64i16, 0i16],
            vy: [64i16, 0i16, 128i16, 0i16],
        };
        static mut HIT_CNT: u8 = 0u8;

        #[inline(never)]
        fn shr6(v: i16) -> i16 { v >> 6i16 }
        #[inline(never)]
        fn hit(_px: u8, _py: u16) -> u8 {
            HIT_CNT = HIT_CNT +% 1u8;
            1u8
        }

        #[inline(never)]
        pub fn step_one(si: u8) {
            let act: u8 = SH.act[si];
            if (act & 1u8) == 0u8 { return; }
            let sx: i16 = SH.x[si] + SH.vx[si];
            let sy: i16 = SH.y[si] + SH.vy[si];
            SH.x[si] = sx;
            SH.y[si] = sy;
            let px: u8 = if sx < 0i16 { 0u8 } else { shr6(sx) as u8 };
            let py: u16 = if sy < 0i16 { 0u16 } else { shr6(sy) as u16 };
            if py > 267u16 && hit(px, py) != 0u8 { SH.act[si] = 0u8; }
        }

        pub fn main() -> u8 {
            step_one(1u8); // inactive
            step_one(0u8); // x=128, y=16064 -> py=251 (<=267, no hit)
            step_one(2u8); // x=136, y=17328 -> py=270 (>267, hit -> act[2]=0)
            if SH.x[0] != 128i16 { return 1u8; }
            if SH.y[0] != 16064i16 { return 2u8; }
            if SH.act[0] != 1u8 { return 3u8; }
            if SH.x[2] != 136i16 { return 4u8; }
            if SH.y[2] != 17328i16 { return 5u8; }
            if SH.act[2] != 0u8 { return 6u8; }
            if HIT_CNT != 1u8 { return 7u8; }
            0u8
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front #196");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("z80 release compile #196");

    let mut body = Vec::new();
    let mut in_fn = false;
    for line in out.asm_listing.lines() {
        if line == "step_one:" {
            in_fn = true;
            continue;
        }
        if in_fn {
            if !line.is_empty()
                && !line.starts_with(' ')
                && !line.starts_with("step_one_")
                && line.ends_with(':')
            {
                break;
            }
            body.push(line);
        }
    }
    let fn_asm = body.join("\n");
    assert!(
        fn_asm.contains("(ix + 0)")
            && fn_asm.contains("(ix + 8)")
            && fn_asm.contains("(ix + 16)")
            && fn_asm.contains("(ix + 24)"),
        "issue #196: step_one must coalesce sibling i16 arrays onto one IX base with displacements 0/8/16/24:\n{fn_asm}"
    );
    assert!(
        fn_asm.matches("add hl, hl").count() <= 1,
        "issue #196: step_one must compute si*2 at most once:\n{fn_asm}"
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
        assert!(cpu.steps < 50_000, "Z80 timeout on #196");
        cpu.step(&mut hal);
    }
    assert_eq!(cpu.a, 0, "issue #196 runtime failed at step {}", cpu.a);
}
