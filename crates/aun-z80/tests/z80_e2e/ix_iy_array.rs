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
    let out_no =
        aun_z80::compile_z80_with_options(&prog, &[], release_no_shadow()).expect("no-shadow");
    let update_no = slice_fn(&out_no.asm_listing, "\nupdate_entities:", "\n\n");
    assert!(
        update_no.contains("(ix + "),
        "expected (ix + d) (--no-shadow-regs):\n{update_no}"
    );
    assert!(
        update_no.contains("add ix, de") || update_no.contains("inc ix"),
        "expected IX step:\n{update_no}"
    );
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("default-on");
    let update_asm = slice_fn(&out.asm_listing, "\nupdate_entities:", "\n\n");
    assert!(
        update_asm.contains("(ix + ") || update_asm.contains("(iy + "),
        "expected (ix/iy + d):\n{update_asm}"
    );
    // Keeping the stride in the shadow bank costs a few bytes of `exx` over main-only codegen.
    assert!(
        out.resident_bin.len() <= out_no.resident_bin.len() + 16,
        "default-on bloat: {} B > {} B\n{update_asm}\n{update_no}",
        out.resident_bin.len(),
        out_no.resident_bin.len()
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
        ["ix", "hl", "de"].iter().any(|r| out
            .asm_listing
            .split("step_bytes_")
            .nth(1)
            .is_some_and(|l| l.contains(&format!("    inc {r}")))),
        "expected the promoted pointer to step with `inc`:\n{}",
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
            } else if inside && trimmed.ends_with(':') && !trimmed.starts_with(&format!("{label}_"))
            {
                break;
            }
            if inside {
                lines.push(line);
            }
        }
        // Follow a final jump into a tail shared with another function (`_tail<N>`).
        if let Some(tail) = lines
            .iter()
            .rev()
            .find(|l| !l.trim().is_empty())
            .and_then(|l| {
                let t = l.trim();
                t.strip_prefix("jr ")
                    .or_else(|| t.strip_prefix("jp "))
                    .filter(|x| x.contains("_tail"))
            })
        {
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
    assert_eq!(
        hud_addr & 0x00FF,
        0,
        "G_HUD must be 256B-aligned: {hud_addr:#06x}"
    );
    assert_eq!(
        hud_addr, 0xC100,
        "G_HUD expected at 0xC100 after PAD_BEFORE"
    );

    for fname in ["put_str", "put_str_for"] {
        let asm = fn_asm(fname);
        assert!(
            asm.contains("ldir")
                || (asm.contains("__aun_out_") && out.asm_listing.contains("ldir"))
                || asm.contains("ld h, 0xC1"),
            "{fname} should lower to `ldir` (#412) or 256B-aligned `ld h, 0xC1`:\n{asm}"
        );
        assert!(
            !asm.contains("add hl, de"),
            "{fname} should not emit `add hl, de` for either slice OSR or 256B-aligned store:\n{asm}"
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
        sdas.contains("ld de, #(__aun_ram + 256)") && sdas.contains("ldir"),
        "sdasz80 should emit ldir while keeping #(__aun_ram + 256) relocatable:\n{sdas}"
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
    assert_eq!(
        &cpu.ram[hud_addr as usize..hud_addr as usize + 44],
        &pattern[..]
    );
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
    let main_end = main_tail.find("\ncold_").unwrap_or(main_tail.len());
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
        cpu.ram[bin_out.code_origin as usize
            ..bin_out.code_origin as usize + bin_out.resident_bin.len()]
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
        .or_else(|| put_str_asm.find("ld a, (de)"))
        .unwrap_or_else(|| {
            panic!("expected walking-pointer OSR `ld a, (rr)` in put_str:\n{put_str_asm}")
        });
    let loop_end = put_str_asm[loop_start..]
        .find("djnz")
        .map(|o| loop_start + o + 4)
        .unwrap_or_else(|| panic!("expected `djnz` countdown in put_str:\n{put_str_asm}"));
    let loop_body = &put_str_asm[loop_start..loop_end];
    assert!(
        loop_body.contains("or a")
            && (loop_body.contains("ld (de), a") || loop_body.contains("ld (hl), a"))
            && loop_body.contains("inc hl")
            && (loop_body.contains("inc e") || loop_body.contains("inc de")),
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
    for (is_release, opts) in [
        (false, CompileOptions::debug()),
        (true, CompileOptions::release()),
    ] {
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
            let ix_loads = step_body.matches("push hl\n    pop ix").count()
                + step_body.matches("add ix, de").count();
            assert_eq!(
                ix_loads, 1,
                "step_ball_substep must compute static-IX base once in prologue (got {ix_loads}):\n{step_body}"
            );
            assert_eq!(
                step_body.matches("ld de, __aun_ram\n").count()
                    + step_body.matches("ld ix, __aun_ram\n").count(),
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
            assert!(
                cpu.steps < 500_000,
                "Z80 timeout on issue49 (is_release={is_release})"
            );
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

    for (is_release, opts) in [
        (false, CompileOptions::debug()),
        (true, CompileOptions::release()),
    ] {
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
            assert!(
                cpu.steps < 50_000,
                "Z80 timeout on #50 (release={is_release})"
            );
            cpu.step(&mut hal);
        }

        assert_eq!(cpu.sp, 0xF000);
        assert_eq!(
            cpu.hl(),
            0x5050,
            "unexpected return 0x{:04X} (release={is_release})",
            cpu.hl()
        );
        assert_eq!(&cpu.ram[0xF102..0xF107], b"HELLO");
        assert_eq!(cpu.ram[0xF107], 0xAA);
        assert_eq!(&cpu.ram[0xF10A..0xF10C], b"AB");
        assert_eq!(cpu.ram[0xF10C], 0xAA);
        assert_eq!(
            cpu.ram[0xF114], 0xAA,
            "empty/NUL string at 20 must not write"
        );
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
            assert!(
                cpu.steps < 100_000,
                "Z80 timeout on #55 (release={is_release})"
            );
            cpu.step(&mut hal);
        }
        assert_eq!(cpu.sp, 0xBF80);
        results.push(cpu.hl());
    }

    assert_eq!(results[0], 5003, "unexpected debug result: {}", results[0]);
    assert_eq!(
        results[1], 5003,
        "unexpected release result: {}",
        results[1]
    );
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
                let start = out
                    .asm_listing
                    .find(fname)
                    .unwrap_or_else(|| panic!("missing {fname} in listing:\n{}", out.asm_listing));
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
            assert!(
                cpu.steps < 200_000,
                "Z80 timeout on #61 (release={is_release})"
            );
            cpu.step(&mut hal);
        }
        assert_eq!(cpu.sp, 0xBFFF);
        results.push(cpu.hl());
    }
    assert_eq!(results[0], results[1], "debug/release mismatch on #61");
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
            let has_stride_step = (psf_body.contains("ld de, 0x0021")
                && psf_body.contains("add ix, de"))
                || (psf_body.contains("ld bc, 0x0021") && psf_body.contains("add ix, bc"));
            assert!(
                psf_body.contains("ld ix, __aun_ram + 64")
                    && has_stride_step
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
            // With #74, the inner WALL_SEGS pointer is promoted to IY. The incoming IX is stored at
            // most once, so that calls inside can use the register.
            let ix_stores = body.matches("), ix").count();
            assert!(
                body.contains("push iy") && body.contains("pop iy") && ix_stores <= 1,
                "expected inner IY promotion without repeated outer IX spills in collide_walls_static_inner:\n{body}"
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

    // The 4-way i16 OR-zero check is one chain; a word used later may already be in registers.
    assert!(
        body.matches("\n    or ").count() == 7
            && body.contains("or (ix + 7)")
            && body.matches("jr z,").count() == 1,
        "expected one 8-byte OR-chain in step_spring:\n{body}"
    );
    assert!(
        body.matches("ex de, hl").count() <= 1,
        "expected no `ex de, hl` round-trips in step_spring:\n{body}"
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
fn z80_e2e_issue84_interrupt_preserves_iy() {
    for (ty, zero, op, helper, a, b, expected) in [
        ("u32", "0u32", "*%", "__aun_mul32", 7u32, 9u32, 63u32),
        ("u32", "0u32", "/", "__aun_udiv32", 81, 9, 9),
        (
            "i32",
            "0i32",
            "/",
            "__aun_sdiv32",
            (-81i32) as u32,
            9,
            (-9i32) as u32,
        ),
    ] {
        let src = format!(
            r#"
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
        "#
        );
        let prog = aun_front::compile_str(0, &src).expect("front");
        for opts in [CompileOptions::debug(), CompileOptions::release()] {
            let out = aun_z80::compile_z80_with_options(&prog, &[], opts).expect("z80");
            assert!(out.asm_listing.contains(&format!("call {helper}")));
            let mut cpu = Z80::new();
            let mut hal = MockHal::default();
            cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
                .copy_from_slice(&out.resident_bin);
            let addr =
                |name: &str| out.globals.iter().find(|g| g.name == name).unwrap().addr as usize;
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
fn z80_e2e_issue583_two_element_array_select_no_multiply() {
    let src = r#"
const FRAMES: [[u8; 38]; 2] = [
    [0x11u8; 38],
    [0x22u8; 38],
];

#[inline(never)]
pub fn get_frame_ranged(f_tick: u8 in 0..=1) -> u8 {
    let f: &[u8; 38] = &FRAMES[f_tick];
    return f[0] +% f[37];
}

#[inline(never)]
pub fn get_frame_masked(tick: u8) -> u8 {
    let idx: u8 = tick & 1u8;
    let f: &[u8; 38] = &FRAMES[idx];
    return f[0];
}

pub fn main() -> u8 {
    if get_frame_ranged(0u8) != 0x22u8 { return 1; }
    if get_frame_ranged(1u8) != 0x44u8 { return 2; }
    if get_frame_masked(4u8) != 0x11u8 { return 3; }
    if get_frame_masked(5u8) != 0x22u8 { return 4; }
    0u8
}
"#;
    let mut prog = aun_front::compile_str(0, src).expect("front #583");
    prog.opt_goal = aun_ir::OptGoal::Size;
    let cfg = aun_ir::opt::OptConfig::z80();
    aun_ir::opt::optimize_program_with_config(&mut prog, &cfg);
    aun_ir::opt::strip_disabled_asserts(&mut prog, &cfg, |_| false);
    let opts = CompileOptions::release();
    let out = aun_z80::compile_z80_with_options(&prog, &[], opts).expect("z80 #583");
    let extract = |name: &str| -> String {
        let hdr = format!("{name}:");
        let pfx = format!("{name}_");
        out.asm_listing
            .lines()
            .skip_while(|l| l.trim() != hdr)
            .skip(1)
            .take_while(|l| {
                let t = l.trim();
                !t.ends_with(':') || t.starts_with(&pfx)
            })
            .collect::<Vec<_>>()
            .join("\n")
    };
    for fname in ["get_frame_ranged", "get_frame_masked"] {
        let body = extract(fname);
        assert!(
            !body.contains("add a, a") && !body.contains("__aun_mul_"),
            "issue #583: {fname} must lower 2-element index to select, not multiply:\n{body}"
        );
        assert!(
            body.contains("FRAMES + 38"),
            "issue #583: {fname} should select between FRAMES and FRAMES + 38:\n{body}"
        );
    }

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["main"], 0, 100_000);
    assert_eq!(cpu.a, 0, "issue #583 Z80 runtime failed at check {}", cpu.a);
}

#[test]
fn z80_e2e_issue591_sequential_hl_leaf_ptr_no_ix() {
    let src = r#"
static mut G_ARR: [u8; 3] = [10u8, 0u8, 5u8];

#[inline(never)]
pub fn s5a_dec3(a: &mut [u8; 3]) {
    a[0u8] = a[0u8] -| 1u8;
    a[1u8] = a[1u8] -| 1u8;
    a[2u8] = a[2u8] -| 1u8;
}

pub fn main() -> u8 {
    G_ARR[0u8] = 10u8;
    G_ARR[1u8] = 0u8;
    G_ARR[2u8] = 5u8;
    s5a_dec3(&mut G_ARR);
    if G_ARR[0u8] != 9u8 || G_ARR[1u8] != 0u8 || G_ARR[2u8] != 4u8 {
        return 1u8;
    }
    0u8
}
"#;
    for goal in [aun_ir::OptGoal::Size, aun_ir::OptGoal::Speed] {
        let mut prog = aun_front::compile_str(0, src).expect("front #591");
        prog.opt_goal = goal;
        let cfg = aun_ir::opt::OptConfig::z80();
        aun_ir::opt::optimize_program_with_config(&mut prog, &cfg);
        aun_ir::opt::strip_disabled_asserts(&mut prog, &cfg, |_| false);
        let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
            .expect("z80 #591");
        let body: String = out
            .asm_listing
            .lines()
            .skip_while(|l| l.trim() != "s5a_dec3:")
            .skip(1)
            .take_while(|l| !l.trim().ends_with(':') || l.trim().starts_with("s5a_dec3_"))
            .collect::<Vec<_>>()
            .join("\n");
        assert!(
            !body.contains("ix") && body.contains("inc hl") && body.contains("ld a, (hl)"),
            "issue #591 ({goal:?}): s5a_dec3 must walk HL directly without IX:\n{body}"
        );
        assert!(
            !body.contains("__aun_ram"),
            "issue #591 ({goal:?}): s5a_dec3 must not spill HL to __aun_ram:\n{body}"
        );
        let mut cpu = Z80::new();
        let mut hal = MockHal::default();
        cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
            .copy_from_slice(&out.resident_bin);
        cpu.call(&mut hal, out.symbols["main"], 0, 100_000);
        assert_eq!(
            cpu.a, 0,
            "issue #591 ({goal:?}) Z80 runtime failed at check {}:\n{body}",
            cpu.a
        );
    }
}

#[test]
fn z80_e2e_issue593_inlined_ref_helper_preserves_ix_local_no_spill() {
    // #593: inlined `&S5bProj` helper inside IX loop must use `(ix + 6)/(ix + 7)` with no IX spill.
    let src = r#"
extern "asm" { fn _draw_stub(x: u8 in A, y: u8 in B, st: u8 in C, f: u8 in D); }
struct S5bProj { kind: u8, st: u8, a: u8, b: u8, x: u8, y: u8, vx: i8, vy: i8 }
static mut G_PROJ: [S5bProj; 6] = [S5bProj { .. }; 6];
static mut G_SUM: u8 = 0;
#[inline(always)]
fn s5b_sword_frame(p: &S5bProj) -> u8 in 0..=5 {
    let mut f: u8 = if p.vx >= -1i8 && p.vx <= 1i8 { 1u8 }
        else if p.vx < 0i8 { 2u8 } else { 0u8 };
    if p.vy < 0i8 { f = f +% 3u8; }
    f as! u8 in 0..=5
}
#[inline(never)]
pub fn render_vfx() {
    for i in 0u8..6u8 {
        let p: &S5bProj = &G_PROJ[i];
        let k: u8 = p.kind;
        if k == 0u8 { continue; }
        let px: u8 = p.x;
        let py: u8 = p.y;
        let st: u8 = p.st;
        if k == 2u8 {
            let f: u8 = s5b_sword_frame(p);
            _draw_stub(px, py, st, f);
        } else {
            _draw_stub(px, py, st, k);
        }
    }
}
pub fn main() -> u8 {
    G_SUM = 0u8;
    for i in 0u8..6u8 { G_PROJ[i] = S5bProj { .. }; }
    G_PROJ[0u8] = S5bProj { kind: 2u8, st: 2u8, a: 0u8, b: 0u8, x: 10u8, y: 20u8, vx: 0i8, vy: 1i8 };
    G_PROJ[2u8] = S5bProj { kind: 2u8, st: 3u8, a: 0u8, b: 0u8, x: 4u8, y: 5u8, vx: -5i8, vy: -2i8 };
    G_PROJ[5u8] = S5bProj { kind: 1u8, st: 1u8, a: 0u8, b: 0u8, x: 7u8, y: 8u8, vx: 4i8, vy: -1i8 };
    render_vfx();
    if G_SUM != 67u8 { return 1u8; }
    0u8
}
"#;
    let ext_asm = "_draw_stub:\n    add a, b\n    add a, c\n    add a, d\n    ld hl, G_SUM\n    add a, (hl)\n    ld (hl), a\n    ret\n";
    for goal in [aun_ir::OptGoal::Size, aun_ir::OptGoal::Speed] {
        let mut prog = aun_front::compile_str(0, src).expect("front #593");
        prog.opt_goal = goal;
        let cfg = aun_ir::opt::OptConfig::z80();
        aun_ir::opt::optimize_program_with_config(&mut prog, &cfg);
        aun_ir::opt::strip_disabled_asserts(&mut prog, &cfg, |_| false);
        let out = aun_z80::compile_z80_with_options(&prog, &[ext_asm], CompileOptions::release())
            .expect("z80 #593");
        let body: String = out
            .asm_listing
            .lines()
            .skip_while(|l| l.trim() != "render_vfx:")
            .skip(1)
            .take_while(|l| {
                let t = l.trim();
                !t.ends_with(':') || t.starts_with("render_vfx_") || t.contains("render_vfx")
            })
            .collect::<Vec<_>>()
            .join("\n");
        assert!(
            body.contains("(ix + 6)") && body.contains("(ix + 7)"),
            "issue #593 ({goal:?}): inlined helper fields must use (ix + 6)/(ix + 7):\n{body}"
        );
        assert!(
            !body.contains("pop hl"),
            "issue #593 ({goal:?}): must not spill IX via push ix; pop hl:\n{body}"
        );
        let mut cpu = Z80::new();
        let mut hal = MockHal::default();
        cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
            .copy_from_slice(&out.resident_bin);
        cpu.call(&mut hal, out.symbols["main"], 0, 200_000);
        assert_eq!(
            cpu.a, 0,
            "issue #593 ({goal:?}) Z80 runtime failed at check {}:\n{body}",
            cpu.a
        );
    }
}
