use super::*;

#[test]
fn z80_e2e_include_and_extern_rom_const() {
    let ext_asm = r#"
        .module ext_rom_data
        .optsdcc -mz80 sdcccall(1)
        .area   _DATA
        .area   _INITIALIZED
        .area   _INITIALIZER
        .area   _CODE
_EXT_LUT::
        .db     0x10, 0x20, 0x30, 0x40
"#;

    let tmp = TempDirGuard::new("issue3_include");
    let data_dir = tmp.path.join("gen");
    fs::create_dir_all(&data_dir).unwrap();
    fs::write(
        data_dir.join("table_data.aun"),
        "const LOCAL_BIAS: u8 = 5u8;\nconst STAGE_LUT: [u8; 4] = [1u8, 3u8, 7u8, 9u8];\n",
    )
    .unwrap();
    let main_aun = tmp.path.join("main.aun");
    fs::write(
        &main_aun,
        r#"
            include!("gen/table_data.aun");

            extern "asm" {
                const _EXT_LUT: [u8; 4];
            }

            pub fn sample_tables(idx: u8) -> u8 {
                STAGE_LUT[idx] +% _EXT_LUT[idx] +% LOCAL_BIAS
            }
        "#,
    )
    .unwrap();

    let (_src, prog) = aun_front::compile_file(&main_aun).expect("compile_file should succeed");
    let (sdas, _ram_bytes, _max_stack) = compile_z80_sdasz80(
        "inc_test",
        &prog,
        CompileOptions {
            ram_base: 0xC000,
            ..CompileOptions::release()
        },
    )
    .expect("compile_z80_sdasz80 should succeed");

    assert!(sdas.contains(".globl  _EXT_LUT"));
    assert!(sdas.contains("STAGE_LUT:"));
    assert!(!sdas.contains("_EXT_LUT:"));

    let ext_s = tmp.path.join("ext_rom.s");
    let ext_rel = tmp.path.join("ext_rom.rel");
    fs::write(&ext_s, ext_asm).unwrap();
    assemble_sdasz80(&ext_s, &ext_rel);

    let aun_s = tmp.path.join("inc_test.s");
    let aun_rel = tmp.path.join("inc_test.rel");
    fs::write(&aun_s, &sdas).unwrap();
    assemble_sdasz80(&aun_s, &aun_rel);

    let img = link_sdldz80(
        &tmp.path.join("issue3_img"),
        &[ext_rel.as_path(), aun_rel.as_path()],
    );

    let mut vm = DriverVm::from_image(img);
    let fn_addr = vm.sym("_sample_tables");
    for (idx, expected) in [
        (0u8, 1 + 0x10 + 5),
        (1, 3 + 0x20 + 5),
        (2, 7 + 0x30 + 5),
        (3, 9 + 0x40 + 5),
    ] {
        vm.cpu.sp = 0xF000;
        vm.cpu.write8(0xFFFF, 0x76);
        vm.cpu.push16(0xFFFF);
        vm.cpu.a = idx;
        vm.cpu.pc = fn_addr;
        vm.cpu.halted = false;
        while !vm.cpu.halted {
            assert!(vm.cpu.steps < 1_000_000);
            vm.cpu.step(&mut vm.hal);
        }
        assert_eq!(vm.cpu.sp, 0xF000);
        assert_eq!(vm.cpu.a, expected, "mismatch for idx={idx}");
    }
}

#[test]
fn z80_e2e_signed_i16_compares_exhaustive_no_xor80() {
    let src = r#"
        pub fn cmp_branches(a: i16, b: i16) -> u16 {
            let mut r: u16 = 0u16;
            if a < b  { r = r | 0x0001u16; }
            if a <= b { r = r | 0x0002u16; }
            if a > b  { r = r | 0x0004u16; }
            if a >= b { r = r | 0x0008u16; }
            if a == b { r = r | 0x0010u16; }
            if a != b { r = r | 0x0020u16; }
            if a < 0i16  { r = r | 0x0040u16; }
            if a <= 0i16 { r = r | 0x0080u16; }
            if a > 0i16  { r = r | 0x0100u16; }
            if a >= 0i16 { r = r | 0x0200u16; }
            if a == 0i16 { r = r | 0x0400u16; }
            if a != 0i16 { r = r | 0x0800u16; }
            if 0i16 < a  { r = r | 0x1000u16; }
            if 0i16 >= a { r = r | 0x2000u16; }
            r
        }

        pub fn cmp_bools(a: i16, b: i16) -> u16 {
            let c0: bool = a < b;
            let c1: bool = a <= b;
            let c2: bool = a > b;
            let c3: bool = a >= b;
            let c4: bool = a == b;
            let c5: bool = a != b;
            let c6: bool = a < 0i16;
            let c7: bool = a <= 0i16;
            let c8: bool = a > 0i16;
            let c9: bool = a >= 0i16;
            let c10: bool = a == 0i16;
            let c11: bool = a != 0i16;
            let c12: bool = 0i16 < a;
            let c13: bool = 0i16 >= a;
            let mut r: u16 = 0u16;
            if c0  { r = r | 0x0001u16; }
            if c1  { r = r | 0x0002u16; }
            if c2  { r = r | 0x0004u16; }
            if c3  { r = r | 0x0008u16; }
            if c4  { r = r | 0x0010u16; }
            if c5  { r = r | 0x0020u16; }
            if c6  { r = r | 0x0040u16; }
            if c7  { r = r | 0x0080u16; }
            if c8  { r = r | 0x0100u16; }
            if c9  { r = r | 0x0200u16; }
            if c10 { r = r | 0x0400u16; }
            if c11 { r = r | 0x0800u16; }
            if c12 { r = r | 0x1000u16; }
            if c13 { r = r | 0x2000u16; }
            r
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front compile");
    let out_rel = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("compile release");
    let out_dbg = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::debug())
        .expect("compile debug");
    let (sdas, _, _) =
        compile_z80_sdasz80("cmp_i16", &prog, CompileOptions::release()).expect("compile sdasz80");

    for (label, text) in [
        ("release", &out_rel.asm_listing),
        ("debug", &out_dbg.asm_listing),
        ("sdasz80", &sdas),
    ] {
        assert!(
            !text.contains("xor 0x80") && !text.contains("xor #0x80"),
            "no xor 0x80 should be emitted in {label}:\n{text}"
        );
    }

    let vals: &[i16] = &[-32768, -32767, -2, -1, 0, 1, 2, 32766, 32767];
    for (mode_name, compiled) in [("release", &out_rel), ("debug", &out_dbg)] {
        let mut cpu = Z80::new();
        let mut hal = MockHal::default();
        cpu.ram[compiled.code_origin as usize
            ..compiled.code_origin as usize + compiled.resident_bin.len()]
            .copy_from_slice(&compiled.resident_bin);

        for &a in vals {
            for &b in vals {
                let mut expected: u16 = 0;
                if a < b {
                    expected |= 0x0001;
                }
                if a <= b {
                    expected |= 0x0002;
                }
                if a > b {
                    expected |= 0x0004;
                }
                if a >= b {
                    expected |= 0x0008;
                }
                if a == b {
                    expected |= 0x0010;
                }
                if a != b {
                    expected |= 0x0020;
                }
                if a < 0 {
                    expected |= 0x0040;
                }
                if a <= 0 {
                    expected |= 0x0080;
                }
                if a > 0 {
                    expected |= 0x0100;
                }
                if a >= 0 {
                    expected |= 0x0200;
                }
                if a == 0 {
                    expected |= 0x0400;
                }
                if a != 0 {
                    expected |= 0x0800;
                }
                if 0 < a {
                    expected |= 0x1000;
                }
                if 0 >= a {
                    expected |= 0x2000;
                }

                for fn_name in ["cmp_branches", "cmp_bools"] {
                    cpu.sp = 0xF000;
                    cpu.write8(0xFFFF, 0x76);
                    cpu.push16(0xFFFF);
                    cpu.set_hl(a as u16);
                    cpu.set_de(b as u16);
                    cpu.pc = compiled.symbols[fn_name];
                    cpu.halted = false;
                    while !cpu.halted {
                        assert!(cpu.steps < 50_000, "Z80 timeout in {fn_name}");
                        cpu.step(&mut hal);
                    }
                    assert_eq!(
                        cpu.hl(),
                        expected,
                        "{mode_name} {fn_name} mismatch for a={a}, b={b}: got 0x{:04X}, expected 0x{expected:04X}",
                        cpu.hl()
                    );
                }
            }
        }
    }
}

#[test]
fn z80_e2e_static_mut_nonzero_init_with_crt0_and_gsinit() {
    let src = r#"
pub static mut COUNTER: u16 = 0x1234u16;
pub static mut BYTE_INIT: u8 = 0x5Au8;
pub static mut TABLE: [u8; 4] = [0x11u8, 0x22u8, 0x33u8, 0x44u8];
pub static mut ZERO_VAL: u16 = 0u16;
pub static mut UNINIT_BUF: [u8; 4];

pub fn main() -> u16 {
    if ZERO_VAL != 0u16 || UNINIT_BUF[0] != 0u8 {
        return 0xDEADu16;
    }
    COUNTER = COUNTER + 1u16;
    COUNTER + (BYTE_INIT as u16) + (TABLE[2] as u16)
}
"#;
    let crt0 = r#"
    .area _CODE
_crt0_entry::
    ; Zero-fill s__DATA .. s__DATA + l__DATA (gsinit pattern)
    ld hl, #s__DATA
    ld bc, #l__DATA
_gs_zero_loop:
    ld a, b
    or c
    jr z, _gs_zero_done
    ld (hl), #0
    inc hl
    dec bc
    jr _gs_zero_loop
_gs_zero_done:
    ; Copy s__INITIALIZER -> s__INITIALIZED (l__INITIALIZER bytes)
    ld hl, #s__INITIALIZER
    ld de, #s__INITIALIZED
    ld bc, #l__INITIALIZER
    ld a, b
    or c
    jr z, _gs_init_done
    ldir
_gs_init_done:
    call _main
    ret
"#;
    let file = aun_front::Parser::parse_str(0, src).expect("parse");
    let prog = aun_front::Checker::check_and_lower(&file).expect("check");
    let mut opts = CompileOptions::release();
    opts.symbol_prefix = Some("_".to_string());
    let ext = vec![aun_z80::ExternalAsm {
        name: "crt0.s".to_string(),
        source: crt0.to_string(),
        owner_state: None,
        is_startup: true,
    }];
    let out = aun_z80::compile_z80_with_external_asms(&prog, &ext, opts)
        .expect("compile_z80_with_external_asms");

    let s_init = out.symbols["s__INITIALIZED"];
    let l_init = out.symbols["l__INITIALIZER"];
    let s_data = out.symbols["s__DATA"];
    assert!(l_init >= 7, "expected >= 7 initialized bytes, got {l_init}");
    assert_eq!(s_data, s_init + l_init);

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    // Pre-poison RAM so we verify gsinit zeroes s__DATA without clobbering s__INITIALIZED.
    for b in &mut cpu.ram[0xC000..0xC080] {
        *b = 0xAA;
    }
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.sp = 0xF000;
    cpu.write8(0xFFFF, 0x76);
    cpu.push16(0xFFFF);
    cpu.pc = out.code_origin;
    cpu.halted = false;
    while !cpu.halted {
        assert!(cpu.steps < 100_000, "Z80 timeout in gsinit e2e");
        cpu.step(&mut hal);
    }
    // 0x1235 + 0x5A + 0x33 = 0x12C2
    assert_eq!(cpu.hl(), 0x12C2);
    let table_addr = out.symbols["_TABLE"] as usize;
    assert_eq!(
        &cpu.ram[table_addr..table_addr + 4],
        &[0x11, 0x22, 0x33, 0x44]
    );
    let zero_addr = out.symbols["_ZERO_VAL"] as usize;
    assert_eq!(&cpu.ram[zero_addr..zero_addr + 2], &[0x00, 0x00]);
}

#[test]
fn z80_e2e_issue51_load_sinking_reordering_and_hl_walk() {
    let src = r#"
        pub struct Ball {
            active: u8,
            x: q10_6,
            y: q10_6,
            vx: q10_6,
            vy: q10_6,
            x_px: u8,
            y_px: u8,
            kind: u8,
            flag: u8,
        }

        static mut BALLS: [Ball; 4] = [
            Ball {
                active: 0u8,
                x: 0.0q10_6,
                y: 0.0q10_6,
                vx: 0.0q10_6,
                vy: 0.0q10_6,
                x_px: 0u8,
                y_px: 0u8,
                kind: 0u8,
                flag: 0u8,
            }; 4
        ];
        static mut DUMMY: Ball = Ball {
            active: 0u8,
            x: 0.0q10_6,
            y: 0.0q10_6,
            vx: 0.0q10_6,
            vy: 0.0q10_6,
            x_px: 0u8,
            y_px: 0u8,
            kind: 0u8,
            flag: 0u8,
        };
        static mut SNAP_X: u8 = 0u8;
        static mut SNAP_Y: u8 = 0u8;

        #[inline(never)]
        pub fn sync_ball_px(b: &mut Ball) {
            // Back-to-back field loads before consuming `x` and writing `x_px`:
            let bx: q10_6 = b.x;
            let by: q10_6 = b.y;
            b.x_px = bx.int() as u8;
            b.y_px = by.int() as u8;
        }

        #[inline(never)]
        pub fn step_ball_substep(b: &mut Ball) -> i16 {
            // Cold-only eager loads before fast early-exit guard `b.flag == 0`:
            let orig_x: q10_6 = b.x;
            let orig_y: q10_6 = b.y;
            if b.flag == 0u8 {
                return 0i16;
            }
            let sum: q10_6 = orig_x + orig_y;
            sum.raw()
        }

        #[inline(never)]
        pub fn stage1_step_ball_bi(bi: u8, dummy: &mut Ball) -> u16 {
            // `dummy` occupies IX so `&BALLS[bi]` spills and walks HL across adjacent fields.
            dummy.kind = 1u8;
            let b: &mut Ball = &mut BALLS[bi as u16];
            if b.active == 0u8 {
                return 0u16;
            }
            if b.flag == 0u8 {
                return 1u16;
            }
            SNAP_X = b.x_px;
            SNAP_Y = b.y_px;
            ((SNAP_X as u16) << 8) | (SNAP_Y as u16)
        }

        #[inline(never)]
        pub fn walk_16bit_sum_bi(bi: u8, dummy: &mut Ball) -> i16 {
            dummy.kind = 1u8;
            let b: &mut Ball = &mut BALLS[bi as u16];
            let rx: i16 = b.x.raw();
            let ry: i16 = b.y.raw();
            rx +% ry
        }

        #[inline(never)]
        pub fn alias_barrier_check(b: &mut Ball, alias: &mut u8) -> u8 {
            let before: u8 = b.x_px;
            *alias = 0x55u8;
            if b.flag == 0u8 {
                return 0xAAu8;
            }
            before
        }

        pub fn main() -> u16 {
            BALLS[0].active = 1u8;
            BALLS[0].x = 12.25q10_6;
            BALLS[0].y = 34.50q10_6;
            BALLS[0].flag = 0u8;
            sync_ball_px(&mut BALLS[0]);
            if BALLS[0].x_px != 12u8 || BALLS[0].y_px != 34u8 {
                return 0xE101u16;
            }
            if step_ball_substep(&mut BALLS[0]) != 0i16 {
                return 0xE102u16;
            }
            if stage1_step_ball_bi(0u8, &mut DUMMY) != 1u16 {
                return 0xE103u16;
            }

            BALLS[1].active = 1u8;
            BALLS[1].x = 20.0q10_6;
            BALLS[1].y = 5.5q10_6;
            BALLS[1].flag = 1u8;
            sync_ball_px(&mut BALLS[1]);
            let sub: i16 = step_ball_substep(&mut BALLS[1]);
            // (20.0 + 5.5) * 64 = 1632
            if sub != 1632i16 {
                return 0xE104u16;
            }
            let px_pair: u16 = stage1_step_ball_bi(1u8, &mut DUMMY);
            if px_pair != 0x1405u16 {
                return 0xE105u16;
            }
            if walk_16bit_sum_bi(1u8, &mut DUMMY) != 1632i16 {
                return 0xE107u16;
            }

            // Alias barrier test: `before` must reflect value BEFORE `*alias = 0x55`!
            BALLS[2].x_px = 0x11u8;
            BALLS[2].flag = 1u8;
            let got: u8 = alias_barrier_check(&mut BALLS[2], &mut BALLS[2].x_px);
            if got != 0x11u8 || BALLS[2].x_px != 0x55u8 {
                return 0xE106u16;
            }
            0x7777u16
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
            let fn_slice = |name: &str| -> String {
                let start = out.asm_listing.find(&format!("{name}:")).expect(name);
                let rest = &out.asm_listing[start..];
                let end = rest[1..]
                    .find("\nstep_ball_substep:")
                    .or_else(|| rest[1..].find("\nstage1_step_ball_bi:"))
                    .or_else(|| rest[1..].find("\nwalk_16bit_sum_bi:"))
                    .or_else(|| rest[1..].find("\nalias_barrier_check:"))
                    .or_else(|| rest[1..].find("\nmain:"))
                    .map(|o| o + 1)
                    .unwrap_or(rest.len());
                rest[..end].to_string()
            };

            // Pattern 1: `sync_ball_px` must not round-trip `b.x`/`b.y` through `__aun_ram`.
            let sync_asm = fn_slice("sync_ball_px");
            assert!(
                !sync_asm.contains("__aun_ram"),
                "sync_ball_px should eliminate all __aun_ram spills/reloads:\n{sync_asm}"
            );

            // Pattern 2: `step_ball_substep` entry block before the `flag == 0` branch must not
            // load `(ix + 1)..(ix + 4)` (`orig_x` / `orig_y`) or spill to `__aun_ram`.
            let step_asm = fn_slice("step_ball_substep");
            let step_guard_end = step_asm
                .find("jr z,")
                .or_else(|| step_asm.find("jp z,"))
                .or_else(|| step_asm.find("jr nz,"))
                .or_else(|| step_asm.find("jp nz,"))
                .expect("branch in step_ball_substep");
            let step_guard = &step_asm[..step_guard_end];
            assert!(
                !step_guard.contains("__aun_ram")
                    && !step_guard.contains("(ix + 1)")
                    && !step_guard.contains("(ix + 2)")
                    && !step_guard.contains("(ix + 3)")
                    && !step_guard.contains("(ix + 4)"),
                "step_ball_substep guard block must sink orig_x/orig_y loads into cold path:\n{step_guard}\nfull:\n{step_asm}"
            );

            // Pattern 3: `stage1_step_ball_bi` must walk HL via `inc hl` for adjacent `y_px` (+10)
            // instead of reloading `&BALLS[bi]` and adding `#0x000A`.
            let stage1_asm = fn_slice("stage1_step_ball_bi");
            assert!(
                stage1_asm.contains("inc hl") && !stage1_asm.contains("0x000A"),
                "stage1_step_ball_bi should walk HL from +9 to +10 via inc hl without 0x000A:\n{stage1_asm}"
            );
            let walk16_asm = fn_slice("walk_16bit_sum_bi");
            assert!(
                walk16_asm.matches("inc hl").count() >= 2 && !walk16_asm.contains("0x0003"),
                "walk_16bit_sum_bi should walk HL across 16-bit read (+1..+2 -> +3) without 0x0003:\n{walk16_asm}"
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
            assert!(cpu.steps < 500_000, "Z80 timeout on issue51 e2e");
            cpu.step(&mut hal);
        }
        assert_eq!(cpu.sp, 0xF000);
        assert_eq!(
            cpu.hl(),
            0x7777,
            "unexpected result 0x{:04X} (is_release={is_release})",
            cpu.hl()
        );
    }
}

#[test]
fn z80_e2e_issue67_2_saturating_u8_imm_no_reg_hop() {
    let src = r#"
        static mut COMBO: u8 = 254u8;
        static mut TIMER: u8 = 1u8;
        static mut SVAL: i8 = 126i8;

        pub fn step_sat() -> u8 {
            COMBO = COMBO +| 1u8;
            TIMER = TIMER -| 1u8;
            SVAL = SVAL +| 3i8;
            COMBO ^ TIMER ^ (SVAL as u8)
        }

        pub fn main() -> u16 {
            let a: u8 = step_sat();
            let b: u8 = step_sat();
            ((a as u16) << 8) | (b as u16)
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("compile_z80");

    let start = out.asm_listing.find("step_sat:").expect("missing step_sat");
    let rest = &out.asm_listing[start..];
    let end = rest.find("\nmain:").unwrap_or(rest.len());
    let body = &rest[..end];
    // The signed `+| 3i8` still branches; the unsigned steps by one before it do not.
    let sat_part = &body[..body.find("step_sat_sat_0:").expect("missing sat_0")];
    assert!(
        sat_part.contains("add a, 0x01")
            && sat_part.contains("sub 0x01")
            && sat_part.contains("add a, 0x03"),
        "expected direct immediate saturating ALU ops in step_sat:\n{sat_part}"
    );
    assert!(
        !sat_part.contains("ld e, a"),
        "expected zero `ld e, a` reg hops for immediate saturating u8/i8 ops:\n{sat_part}"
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
        assert!(cpu.steps < 50_000, "Z80 timeout on #67-2");
        cpu.step(&mut hal);
    }
    // 1st call: COMBO=255, TIMER=0, SVAL=127 => 255 ^ 0 ^ 127 = 128 (0x80)
    // 2nd call: COMBO=255, TIMER=0, SVAL=127 => 255 ^ 0 ^ 127 = 128 (0x80)
    assert_eq!(cpu.hl(), 0x8080);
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
fn z80_e2e_issue89_arithmetic_traps_match_wide_integer_model() {
    // Exercise dynamic operands so neither constant folding nor host evaluation
    // can hide target checks. Record traps before running the panic handler.
    for (ty, zero, bytes, signed, frac) in [
        ("u8", "0u8", 1usize, false, 0u32),
        ("i8", "0i8", 1, true, 0),
        ("u16", "0u16", 2, false, 0),
        ("i16", "0i16", 2, true, 0),
        ("u32", "0u32", 4, false, 0),
        ("i32", "0i32", 4, true, 0),
        ("fixed<u8, 4>", "0.0", 1, false, 4),
        ("fixed<i8, 4>", "0.0", 1, true, 4),
        ("fixed<u16, 8>", "0.0", 2, false, 8),
        ("fixed<i16, 8>", "0.0", 2, true, 8),
        ("fixed<u32, 16>", "0.0", 4, false, 16),
        ("fixed<i32, 16>", "0.0", 4, true, 16),
    ] {
        let bits = bytes * 8;
        let min = if signed { -(1i64 << (bits - 1)) } else { 0 };
        let max = if signed {
            (1i64 << (bits - 1)) - 1
        } else {
            (1i64 << bits) - 1
        };
        let mut values = vec![
            min,
            min + 1,
            max,
            max - 1,
            0,
            1,
            2,
            3,
            7,
            8,
            15,
            16,
            31,
            32,
            63,
            64,
            100,
        ];
        if bytes > 1 {
            values.extend([255, 256, 257]);
        }
        if signed {
            values.extend([-1, -2, -3, -7, -16]);
        }
        values.retain(|&v| v >= min && v <= max);
        values.sort_unstable();
        values.dedup();
        let mut ops = vec!["+", "-", "*", "/", "%", "<<", ">>"];
        if bytes == 4 && frac > 0 {
            ops.retain(|op| !["*", "/"].contains(op));
        }
        // Fixed-point shift counts are not part of the source language.
        if frac > 0 {
            ops.retain(|op| !["<<", ">>", "%"].contains(op));
        }
        let mut src = format!(
            "static mut A: {ty} = {zero}; static mut B: {ty} = {zero}; static mut R: {ty} = {zero};\n"
        );
        for (i, op) in ops.iter().enumerate() {
            src.push_str(&format!("pub fn op{i}() {{ R = A {op} B; }}\n"));
        }
        if signed {
            src.push_str("pub fn neg() { R = -A; }\n");
        }
        let prog = aun_front::compile_str(0, &src).expect("front");
        for opts in [
            CompileOptions::debug(),
            CompileOptions {
                check_overflow: true,
                ..CompileOptions::release()
            },
        ] {
            let out = aun_z80::compile_z80_with_options(&prog, &[], opts)
                .unwrap_or_else(|e| panic!("{ty}: {e}"));
            let addr = |name: &str| out.globals.iter().find(|g| g.name == name).unwrap().addr;
            let mut cpu = Z80::new();
            let mut hal = MockHal::default();
            cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
                .copy_from_slice(&out.resident_bin);
            let mut run = |entry: &str, a: i64, b: i64| -> (Option<u8>, i64) {
                for (name, value) in [("A", a), ("B", b)] {
                    for i in 0..bytes {
                        cpu.write8(addr(name) + i as u16, (value >> (i * 8)) as u8);
                    }
                }
                cpu.sp = 0xF000;
                cpu.write8(0xFFFF, 0x76);
                cpu.push16(0xFFFF);
                cpu.pc = out.symbols[entry];
                cpu.halted = false;
                let start = cpu.steps;
                let mut min_sp = cpu.sp;
                while !cpu.halted && cpu.pc != out.symbols["__aun_panic"] {
                    assert!(cpu.steps - start < 100_000, "{ty} {entry} timeout");
                    cpu.step(&mut hal);
                    if !cpu.halted {
                        min_sp = min_sp.min(cpu.sp);
                    }
                }
                assert!(
                    0xF000 - min_sp
                        <= out
                            .max_stack_bytes
                            .expect("complete final-code stack bound"),
                    "{ty} {entry}: checks exceed static stack bound"
                );
                let trap = (!cpu.halted).then_some(cpu.a);
                if trap.is_some() {
                    let f = prog.functions.iter().find(|f| f.name == entry).unwrap();
                    let site = f
                        .blocks
                        .iter()
                        .flat_map(|b| &b.insts)
                        .find_map(|i| match i {
                            aun_ir::IrInst::BinOp { site_id, .. }
                            | aun_ir::IrInst::UnOp { site_id, .. } => Some(*site_id),
                            _ => None,
                        })
                        .unwrap();
                    assert_eq!(cpu.hl(), site, "{ty} {entry}: panic site");
                }
                let mut result = 0i64;
                for i in 0..bytes {
                    result |= i64::from(cpu.read8(addr("R") + i as u16)) << (8 * i);
                }
                if signed && result & (1i64 << (bits - 1)) != 0 {
                    result -= 1i64 << bits;
                }
                (trap, result)
            };
            for (i, &op) in ops.iter().enumerate() {
                for &a in &values {
                    for &b in &values {
                        let raw = match op {
                            "+" => Some(a as i128 + b as i128),
                            "-" => Some(a as i128 - b as i128),
                            "*" => Some((a as i128 * b as i128) >> frac),
                            "/" if b != 0 => Some(((a as i128) << frac) / b as i128),
                            "%" if b != 0 => Some(a as i128 % b as i128),
                            _ => None,
                        };
                        let trap = if ["/", "%"].contains(&op) && b == 0 {
                            Some(5)
                        } else if ["<<", ">>"].contains(&op) {
                            if b < 0 || b >= bits as i64 {
                                Some(4)
                            } else {
                                None
                            }
                        } else if raw.is_some_and(|r| r < min as i128 || r > max as i128) {
                            Some(4)
                        } else {
                            None
                        };
                        let (actual, result) = run(&format!("op{i}"), a, b);
                        assert_eq!(actual, trap, "{ty}: {a} {op} {b}");
                        if trap.is_none() {
                            let r = raw.unwrap_or_else(|| {
                                if op == "<<" {
                                    (a as i128) << b
                                } else {
                                    (a as i128) >> b
                                }
                            });
                            let mut expected = (r & ((1i128 << bits) - 1)) as i64;
                            if signed && expected & (1i64 << (bits - 1)) != 0 {
                                expected -= 1i64 << bits;
                            }
                            assert_eq!(result, expected, "{ty}: {a} {op} {b}\n{}", out.asm_listing);
                        }
                    }
                }
            }
            if signed {
                for &a in &values {
                    let (actual, result) = run("neg", a, 0);
                    assert_eq!(
                        actual,
                        if a == min { Some(4) } else { None },
                        "{ty}: -({a})"
                    );
                    if a != min {
                        assert_eq!(result, -a);
                    }
                }
            }
        }
    }
}

#[test]
fn z80_e2e_issue89_constant_operands_and_wrapping_modes() {
    for (ty, min, max, bytes, signed) in [
        ("u8", 0i64, 255i64, 1, false),
        ("i8", -128, 127, 1, true),
        ("u16", 0, 65535, 2, false),
        ("i16", -32768, 32767, 2, true),
        ("u32", 0, 4294967295, 4, false),
        ("i32", -2147483648, 2147483647, 4, true),
    ] {
        let source = format!(
            r#"
            static mut A: {ty} = 0{ty}; static mut R: {ty} = 0{ty};
            pub fn inc() {{ R = A + 1{ty}; }}
            pub fn dec() {{ R = A - 1{ty}; }}
            pub fn mul() {{ R = A * 2{ty}; }}
            pub fn zero_div() {{ R = A / 0{ty}; }}
            pub fn shift() {{ R = A << {bits}{ty}; }}
            pub fn constant_shift() {{ R = 1{ty} << {bits}{ty}; }}
            pub fn wrap() {{ R = A +% 1{ty}; }}
            pub fn sat() {{ R = A +| 1{ty}; }}
        "#,
            bits = bytes * 8
        );
        let prog = aun_front::compile_str(0, &source).expect("front");
        for (checks, opts) in [
            (true, CompileOptions::debug()),
            (false, CompileOptions::release()),
        ] {
            let out = aun_z80::compile_z80_with_options(&prog, &[], opts).expect("z80");
            let a_addr = out.globals.iter().find(|g| g.name == "A").unwrap().addr;
            let mut cpu = Z80::new();
            let mut hal = MockHal::default();
            cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
                .copy_from_slice(&out.resident_bin);
            for (name, value, expected) in [
                ("inc", max, 4),
                ("dec", min, 4),
                ("mul", max, 4),
                ("zero_div", 1, 5),
                ("shift", 1, 4),
                ("constant_shift", 1, 4),
                ("wrap", max, 0),
                ("sat", max, 0),
            ] {
                for i in 0..bytes {
                    cpu.write8(a_addr + i as u16, (value >> (8 * i)) as u8);
                }
                cpu.sp = 0xF000;
                cpu.write8(0xFFFF, 0x76);
                cpu.push16(0xFFFF);
                cpu.pc = out.symbols[name];
                cpu.halted = false;
                let start = cpu.steps;
                while !cpu.halted && Some(&cpu.pc) != out.symbols.get("__aun_panic") {
                    assert!(cpu.steps - start < 100_000, "{ty} {name}");
                    cpu.step(&mut hal);
                }
                let actual = if cpu.halted { 0 } else { cpu.a };
                assert_eq!(
                    actual,
                    if checks { expected } else { 0 },
                    "{ty} {name}, checks={checks}, signed={signed}"
                );
            }
        }
    }
}

#[test]
fn z80_e2e_issue89_guard_spill_survives_failure_edge() {
    // A value copied from BB scratch into a persistent slot must remain live
    // on the guard's success edge, even when the failure block terminates.
    let src = r#"
        .org 0x0100
        __aun_ram = 0xC000
        guard:
            ld hl, (0x8000)
            ld (__aun_ram + 2), hl
            ld hl, (__aun_ram + 2)
            ld (__aun_ram), hl
            ld hl, (__aun_ram)
            ld (__aun_ram + 2), hl
            ld hl, (__aun_ram + 2)
            ld de, 0x8000
            or a
            sbc hl, de
            jp nz, guard_bb2
        guard_bb1:
            halt
        guard_bb2:
            ld hl, (__aun_ram)
            ret
    "#;
    let private = HashMap::from([("guard".to_string(), vec![(0xC000, 0xC004)])]);
    let sb = HashMap::from([("guard".to_string(), (0xC002, 0xC004))]);
    let asm = aun_z80::peephole::optimize_asm_full(src, &private, &sb, &Default::default());
    let out = aun_z80::asm::assemble_z80(&asm, 0x0100).expect("assemble");
    for value in [0x0200u16, 0x1234, 0xDEAD] {
        let mut cpu = Z80::new();
        let mut hal = MockHal::default();
        cpu.ram[0x0100..0x0100 + out.bytes.len()].copy_from_slice(&out.bytes);
        cpu.write8(0x8000, value as u8);
        cpu.write8(0x8001, (value >> 8) as u8);
        cpu.call(&mut hal, out.symbols["guard"], 0, 1000);
        assert_eq!(cpu.hl(), value, "{asm}");
    }
}

#[test]
fn z80_e2e_issue77_match_dispatch_values_and_narrowed_transitions() {
    let src = r#"
        enum Scene: u8 { A = 0, B = 1, C = 2, D = 3, E = 4 }
        volatile static mut SC: Scene;
        static mut COUNT: u8;
        struct Pair { a: u8, b: u16 }
        #[strict_transitions]
        machine Actor {
            state Idle { x: u8 }; state Active { y: u8 };
            transitions { Idle -> Active; Active -> Idle; }
        }
        fn next() -> Scene { COUNT = COUNT +% 1u8; SC }
        fn step(a: &mut Actor) {
            match a {
                Idle(s) => goto Active { y: s.x +% 1u8 },
                Active(s) => s.goto(Idle { x: s.y +% 1u8 }),
            }
        }
        pub fn main() -> u16 {
            COUNT = 0u8;
            let score: u16 = match next() {
                Scene::A => 10u16, Scene::B => 20u16, Scene::C => 30u16,
                Scene::D => 40u16, Scene::E => 50u16,
            };
            let mut a = Actor::new();
            step(&mut a);
            let y: u16 = match a { Active(s) => s.y as u16, _ => 0u16 };
            step(&mut a);
            let x: u16 = match a { Idle(s) => s.x as u16, _ => 0u16 };
            let p: Pair = match true {
                true => Pair { a: 7u8, b: 258u16 },
                false => Pair { a: 0u8, b: 0u16 },
            };
            score +% x +% y +% (COUNT as u16) +% (p.a as u16) +% p.b
        }
    "#;
    let p = aun_front::compile_str(0, src).expect("front");
    for opts in [CompileOptions::debug(), CompileOptions::release()] {
        let out = aun_z80::compile_z80_with_options(&p, &[], opts).expect("z80");
        for sc in [0u8, 1, 2, 3, 4, 255] {
            let mut cpu = Z80::new();
            let mut hal = MockHal::default();
            cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
                .copy_from_slice(&out.resident_bin);
            let addr = |name: &str| out.globals.iter().find(|g| g.name == name).unwrap().addr;
            cpu.write8(addr("SC"), sc);
            if sc != 255 {
                cpu.call(&mut hal, out.symbols["main"], 0, 100_000);
                assert_eq!(cpu.hl(), 279 + u16::from(sc) * 10, "scene {sc}");
            } else {
                cpu.sp = 0xF000;
                cpu.write8(0xFFFF, 0x76);
                cpu.push16(0xFFFF);
                cpu.pc = out.symbols["main"];
                while !cpu.halted && cpu.pc != out.symbols["__aun_panic"] {
                    assert!(cpu.steps < 100_000);
                    cpu.step(&mut hal);
                }
                assert!(!cpu.halted, "invalid discriminant must trap");
                assert_eq!(cpu.a, aun_ir::PanicCode::InvalidEnum as u8);
            }
            assert_eq!(cpu.read8(addr("COUNT")), 1, "scrutinee evaluated once");
        }
    }
}

#[test]
fn z80_e2e_issue79_saturating_steps_by_one() {
    let src = r#"
        static mut A8: u8;
        static mut A16: u16;
        static mut I8: u8;
        static mut D8: u8;
        static mut I16: u16;
        static mut D16: u16;
        static mut C8: u8;
        static mut C16: u16;
        static mut CD: [u8; 4];
        pub fn values() {
            I8 = A8 +| 1u8;
            D8 = A8 -| 1u8;
            I16 = A16 +| 1u16;
            D16 = A16 -| 1u16;
        }
        pub fn commuted() {
            I8 = 1u8 +| A8;
            I16 = 1u16 +| A16;
        }
        pub fn in_place() {
            C8 = C8 -| 1u8;
            C16 = C16 -| 1u16;
        }
        pub fn arr_sat() {
            for i in 0u8..4u8 {
                CD[i as u16] = CD[i as u16] -| 1u8;
            }
        }
    "#;
    let p = aun_front::compile_str(0, src).expect("front");
    for (mode, opts) in [
        ("debug", CompileOptions::debug()),
        ("release", CompileOptions::release()),
    ] {
        let out = aun_z80::compile_z80_with_options(&p, &[], opts)
            .unwrap_or_else(|e| panic!("[{mode}]: {e}"));
        if mode == "release" {
            assert!(
                out.asm_listing.contains("adc a, 0x00"),
                "branchless u8 decrement"
            );
            assert!(
                !out.asm_listing.contains("ld de, 0x0001"),
                "u16 step loads no constant"
            );
            let arr_asm = out
                .asm_listing
                .split("arr_sat:\n")
                .nth(1)
                .expect("arr_sat")
                .split("\n\n")
                .next()
                .unwrap();
            assert!(
                arr_asm.contains("ld a, (ix + 0)") && !arr_asm.contains("ld e, (ix + 0)"),
                "arr_sat should load (ix + 0) directly into A without hopping through E:\n{arr_asm}"
            );
        }
        let mut cpu = Z80::new();
        let mut hal = MockHal::default();
        cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
            .copy_from_slice(&out.resident_bin);
        let addr = |name: &str| out.globals.iter().find(|g| g.name == name).unwrap().addr;
        let read16 = |cpu: &Z80, a: u16| u16::from_le_bytes([cpu.read8(a), cpu.read8(a + 1)]);
        let write16 = |cpu: &mut Z80, a: u16, v: u16| {
            cpu.write8(a, v as u8);
            cpu.write8(a + 1, (v >> 8) as u8);
        };
        let mut run = |cpu: &mut Z80, name: &str| {
            cpu.halted = false;
            cpu.call(&mut hal, out.symbols[name], 0, 10_000);
        };
        let wide = [
            0u16, 1, 2, 0x00FF, 0x0100, 0x0101, 0x7FFF, 0x8000, 0xFF00, 0xFFFE, 0xFFFF,
        ];
        for v in 0u16..=255 {
            let a8 = v as u8;
            let a16 = wide[usize::from(v) % wide.len()];
            cpu.write8(addr("A8"), a8);
            write16(&mut cpu, addr("A16"), a16);
            run(&mut cpu, "values");
            assert_eq!(
                cpu.read8(addr("I8")),
                a8.saturating_add(1),
                "[{mode}] {a8} +| 1"
            );
            assert_eq!(
                cpu.read8(addr("D8")),
                a8.saturating_sub(1),
                "[{mode}] {a8} -| 1"
            );
            assert_eq!(
                read16(&cpu, addr("I16")),
                a16.saturating_add(1),
                "[{mode}] {a16} +| 1"
            );
            assert_eq!(
                read16(&cpu, addr("D16")),
                a16.saturating_sub(1),
                "[{mode}] {a16} -| 1"
            );
            cpu.write8(addr("I8"), 0);
            write16(&mut cpu, addr("I16"), 0);
            run(&mut cpu, "commuted");
            assert_eq!(
                cpu.read8(addr("I8")),
                a8.saturating_add(1),
                "[{mode}] 1 +| {a8}"
            );
            assert_eq!(
                read16(&cpu, addr("I16")),
                a16.saturating_add(1),
                "[{mode}] 1 +| {a16}"
            );
            cpu.write8(addr("C8"), a8);
            write16(&mut cpu, addr("C16"), a16);
            run(&mut cpu, "in_place");
            assert_eq!(cpu.read8(addr("C8")), a8.saturating_sub(1), "[{mode}]");
            assert_eq!(read16(&cpu, addr("C16")), a16.saturating_sub(1), "[{mode}]");
        }
    }
}

#[test]
fn z80_e2e_issue71_strength_reduction_with_a_runtime_start() {
    let src = r#"
        struct Seg { min_x: u8, nx: u16, pad: [u8; 22] }
        static mut SEGS: [Seg; 6];
        static mut WS: u16;
        static mut WE: u16;
        static mut BX: u8;
        static mut HIT: u16;
        static mut HIT8: u16;
        #[inline(never)]
        fn from_param(bx: u8, ws: u16) {
            for wi in ws..6u16 {
                if bx < SEGS[wi].min_x { continue; }
                HIT = HIT +% SEGS[wi].nx;
            }
        }
        #[inline(never)]
        fn byte_index(ws: u8, we: u8) {
            for wi in ws..we {
                HIT8 = HIT8 +% SEGS[wi].nx +% (SEGS[wi].min_x as u16);
            }
        }
        pub fn main() {
            HIT = 0u16;
            HIT8 = 0u16;
            from_param(BX, WS);
            byte_index(WS as u8, WE as u8);
        }
    "#;
    let p = aun_front::compile_str(0, src).expect("front");
    for (mode, opts) in [
        ("debug", CompileOptions::debug()),
        ("release", CompileOptions::release()),
    ] {
        let out = aun_z80::compile_z80_with_options(&p, &[], opts)
            .unwrap_or_else(|e| panic!("[{mode}]: {e}"));
        if mode == "release" {
            let listing = &out.asm_listing;
            let body = &listing[listing.find("from_param:").expect("from_param")..];
            let body = &body[..body.find("\n\n").unwrap_or(body.len())];
            assert!(
                body.contains("add ix, de"),
                "pointer is stepped, not recomputed:\n{body}"
            );
        }
        let addr = |name: &str| out.globals.iter().find(|g| g.name == name).unwrap().addr;
        for ws in 0u16..=7 {
            for we in 0u16..=6 {
                for bx in [0u8, 25, 255] {
                    let mut cpu = Z80::new();
                    let mut hal = MockHal::default();
                    cpu.ram[out.code_origin as usize
                        ..out.code_origin as usize + out.resident_bin.len()]
                        .copy_from_slice(&out.resident_bin);
                    for i in 0..6u16 {
                        let seg = addr("SEGS") + i * 25;
                        cpu.write8(seg, (i * 10) as u8);
                        cpu.write8(seg + 1, (100 + i) as u8);
                        cpu.write8(seg + 2, i as u8);
                    }
                    for (name, v) in [("WS", ws), ("WE", we)] {
                        cpu.write8(addr(name), v as u8);
                        cpu.write8(addr(name) + 1, 0);
                    }
                    cpu.write8(addr("BX"), bx);
                    cpu.call(&mut hal, out.symbols["main"], 0, 100_000);
                    let read16 = |a: u16| u16::from_le_bytes([cpu.read8(a), cpu.read8(a + 1)]);
                    let nx = |i: u16| 100 + i + (i << 8);
                    let hit: u16 = (ws..6)
                        .filter(|i| u16::from(bx) >= i * 10)
                        .map(nx)
                        .fold(0, u16::wrapping_add);
                    let hit8: u16 = (ws..we).map(|i| nx(i) + i * 10).fold(0, u16::wrapping_add);
                    assert_eq!(read16(addr("HIT")), hit, "[{mode}] ws={ws} we={we} bx={bx}");
                    assert_eq!(
                        read16(addr("HIT8")),
                        hit8,
                        "[{mode}] ws={ws} we={we} bx={bx}"
                    );
                }
            }
        }
    }
}

#[test]
fn z80_e2e_issue109_linked_assembly_invalidates_only_referenced_private_globals() {
    let src = r#"
        enum E:u8 { A=0, B=2 }
        static mut SC:E=E::A;
        pub fn dispatch()->u8 { match SC { E::A=>1u8, E::B=>2u8 } }
    "#;
    let p = aun_front::compile_str(0, src).unwrap();

    // Unrelated external assembly cannot name private `SC`, so the proof holds
    // and `__aun_panic` is not linked.
    let unrelated_asm = ".area _CODE\n_LUT::\n .ds 4\n";
    for opts in [CompileOptions::debug(), CompileOptions::release()] {
        let out = aun_z80::compile_z80_with_options(&p, &[unrelated_asm], opts).unwrap();
        assert!(
            !out.symbols.contains_key("__aun_panic"),
            "unrelated external asm should not pull in __aun_panic"
        );
    }

    // External assembly referencing `__aun_ram` (or the global's exported alias)
    // can overwrite private RAM, so the InvalidEnum fallback must be retained.
    let ram_touch_asm = "corrupt_ram:\n ld a, #255\n ld (__aun_ram), a\n ret\n";
    for opts in [CompileOptions::debug(), CompileOptions::release()] {
        let out = aun_z80::compile_z80_with_options(&p, &[ram_touch_asm], opts).unwrap();
        let sc = out.globals.iter().find(|g| g.name == "SC").unwrap().addr;
        let mut cpu = Z80::new();
        let mut hal = MockHal::default();
        cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
            .copy_from_slice(&out.resident_bin);
        cpu.write8(sc, 255);
        cpu.sp = 0xF000;
        cpu.push16(0xFFFF);
        cpu.pc = out.symbols["dispatch"];
        while !cpu.halted && cpu.pc != out.symbols["__aun_panic"] {
            assert!(cpu.steps < 100_000);
            cpu.step(&mut hal);
        }
        assert!(!cpu.halted);
        assert_eq!(cpu.a, aun_ir::PanicCode::InvalidEnum as u8);
    }

    // External assembly referencing `_SC` under `--symbol-prefix _` invalidates `SC`.
    let sym_touch_asm = "corrupt_sc:\n ld a, #255\n ld (_SC), a\n ret\n";
    let mut opts = CompileOptions::release();
    opts.symbol_prefix = Some("_".to_string());
    let out = aun_z80::compile_z80_with_options(&p, &[sym_touch_asm], opts).unwrap();
    assert!(
        out.symbols.contains_key("__aun_panic"),
        "external asm referencing _SC must retain __aun_panic"
    );
}

#[test]
fn z80_e2e_issue125_djnz_and_live_iv_narrowing() {
    let src = r#"
        struct Seg { lo: u8, hi: u8, v: u16, pad: [u8; 12] }
        const SEGS: [Seg; 4] = [
            Seg { lo: 1u8, hi: 50u8, v: 3u16, pad: [0u8; 12] },
            Seg { lo: 10u8, hi: 60u8, v: 5u16, pad: [0u8; 12] },
            Seg { lo: 20u8, hi: 70u8, v: 7u16, pad: [0u8; 12] },
            Seg { lo: 30u8, hi: 80u8, v: 11u16, pad: [0u8; 12] },
        ];
        static mut BUF: [u8; 256] = [2u8; 256];

        pub fn scan_segs(bx: u8) -> u16 {
            let ws: u16 = if bx < 15u8 { 1u16 } else { 0u16 };
            let mut acc: u16 = 0u16;
            for wi in ws..4u16 {
                if bx < SEGS[wi].lo || bx > SEGS[wi].hi { continue; }
                acc = acc +% SEGS[wi].v;
            }
            acc
        }

        pub fn weighted_range_u8(start: u8, end: u8) -> u16 {
            let mut acc: u16 = 0u16;
            for i in (start as u16)..(end as u16) {
                acc = acc +% (BUF[i] as u16) +% i;
            }
            acc
        }

        pub fn weighted_to_256(start: u8) -> u16 {
            let mut acc: u16 = 0u16;
            for i in (start as u16)..256u16 {
                acc = acc +% (BUF[i] as u16) +% i;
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
            let scan_body = slice_fn("scan_segs");
            assert!(
                scan_body.contains("djnz ") && !scan_body.contains("dec b\n"),
                "scan_segs should fuse dec b; jr nz into djnz:\n{scan_body}"
            );
            for name in ["weighted_range_u8", "weighted_to_256"] {
                let body = slice_fn(name);
                assert!(
                    body.contains("djnz ") && !body.contains("inc bc"),
                    "{name} should narrow live u16 IV to byte countdown djnz:\n{body}"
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

        // scan_segs: bx=12 (ws=1, matches seg1=5), bx=25 (ws=0, matches seg0+seg1+seg2=15)
        cpu.a = 12;
        cpu.call(&mut hal, out.symbols["scan_segs"], 0, 50_000);
        assert_eq!(cpu.hl(), 5);
        cpu.a = 25;
        cpu.call(&mut hal, out.symbols["scan_segs"], 0, 50_000);
        assert_eq!(cpu.hl(), 15);

        // weighted_range_u8: empty and non-empty ranges
        for (s, e) in [(0u8, 0u8), (10, 10), (20, 5), (3, 10), (0, 255)] {
            cpu.a = s;
            cpu.e = e;
            cpu.call(
                &mut hal,
                out.symbols["weighted_range_u8"],
                e as u16,
                300_000,
            );
            let expected: u16 = (s as u16..e as u16).fold(0u16, |acc, i| acc.wrapping_add(2 + i));
            assert_eq!(cpu.hl(), expected, "weighted_range_u8({s}, {e})");
        }

        // weighted_to_256: 0 (256 iters!), 1, 250, 255
        for s in [0u8, 1, 250, 255] {
            cpu.a = s;
            cpu.call(&mut hal, out.symbols["weighted_to_256"], 0, 300_000);
            let expected: u16 = (s as u16..256u16).fold(0u16, |acc, i| acc.wrapping_add(2 + i));
            assert_eq!(cpu.hl(), expected, "weighted_to_256({s})");
        }
    }
}

#[test]
fn z80_e2e_phase3_range_annotations_casts_and_vrp() {
    let src = r#"
        type Vol = u8 in 0..=15;
        pub fn clamp_vol(x: u16) -> u8 {
            let v: Vol = x as| _;
            v
        }
        pub fn wrap_pow2(x: u8) -> u8 {
            let v: Vol = x as% _;
            v
        }
        pub fn wrap_ten(x: u8) -> u8 {
            let v: u8 in 0..=9 = x as% _;
            v
        }
        pub fn wrap_signed(x: i8) -> i8 {
            let v: i8 in -3..=3 = x as% _;
            v
        }
        pub fn checked_vol(x: u8) -> u8 {
            let v: Vol = x as! _;
            v & 15u8
        }
        pub fn ranged_param_vrp(v: Vol) -> u8 {
            v & 15u8
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front compile");
    let out_rel = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("z80 release compile");
    // In release, ranged_param_vrp receives a callee-entry assert that VRP uses to fold `v & 15u8`!
    let rpv = out_rel
        .asm_listing
        .split("\nranged_param_vrp:\n")
        .nth(1)
        .unwrap()
        .split("\n\n")
        .next()
        .unwrap();
    assert!(
        !rpv.contains("and 0x0F") && !rpv.contains("and 15"),
        "ranged_param_vrp should fold redundant `v & 15u8` via VRP in release:\n{rpv}"
    );
    // Power-of-two `as% Vol` should lower to `and 0x0F` without division/remainder!
    let wp2 = out_rel
        .asm_listing
        .split("\nwrap_pow2:\n")
        .nth(1)
        .unwrap()
        .split("\n\n")
        .next()
        .unwrap();
    assert!(
        !wp2.contains("__aun_udiv"),
        "wrap_pow2 must use bitwise mask, not division:\n{wp2}"
    );

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram
        [out_rel.code_origin as usize..out_rel.code_origin as usize + out_rel.resident_bin.len()]
        .copy_from_slice(&out_rel.resident_bin);
    for &(x, exp) in &[
        (0u16, 0u8),
        (7, 7),
        (15, 15),
        (16, 15),
        (300, 15),
        (65535, 15),
    ] {
        cpu.call(&mut hal, out_rel.symbols["clamp_vol"], x, 100_000);
        assert_eq!(cpu.a, exp, "clamp_vol({x})");
    }
    for x in [0u8, 1, 15, 16, 31, 255] {
        cpu.a = x;
        cpu.call(
            &mut hal,
            out_rel.symbols["wrap_pow2"],
            u16::from(x),
            100_000,
        );
        assert_eq!(cpu.a, x & 15, "wrap_pow2({x})");
        cpu.a = x;
        cpu.call(&mut hal, out_rel.symbols["wrap_ten"], u16::from(x), 100_000);
        assert_eq!(cpu.a, x % 10, "wrap_ten({x})");
    }
    for x in [-10i8, -4, -3, -1, 0, 1, 3, 4, 10] {
        cpu.a = x as u8;
        cpu.call(
            &mut hal,
            out_rel.symbols["wrap_signed"],
            u16::from(x as u8),
            100_000,
        );
        let expected = ((i16::from(x) + 3).rem_euclid(7) - 3) as i8;
        assert_eq!(cpu.a as i8, expected, "wrap_signed({x})");
    }
    for x in 0u8..=15 {
        cpu.a = x;
        cpu.call(
            &mut hal,
            out_rel.symbols["checked_vol"],
            u16::from(x),
            100_000,
        );
        assert_eq!(cpu.a, x, "checked_vol({x})");
        cpu.a = x;
        cpu.call(
            &mut hal,
            out_rel.symbols["ranged_param_vrp"],
            u16::from(x),
            100_000,
        );
        assert_eq!(cpu.a, x, "ranged_param_vrp({x})");
    }

    // In debug mode, out-of-range inputs to `checked_vol` and `ranged_param_vrp` must trap!
    let out_dbg = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::debug())
        .expect("z80 debug compile");
    for name in ["checked_vol", "ranged_param_vrp"] {
        let mut cpu = Z80::new();
        cpu.ram[out_dbg.code_origin as usize
            ..out_dbg.code_origin as usize + out_dbg.resident_bin.len()]
            .copy_from_slice(&out_dbg.resident_bin);
        cpu.sp = 0xF000;
        cpu.push16(0xFFFF);
        cpu.a = 16;
        cpu.pc = out_dbg.symbols[name];
        while !cpu.halted && cpu.pc != out_dbg.symbols["__aun_panic"] {
            assert!(cpu.steps < 100_000);
            cpu.step(&mut hal);
        }
        assert!(!cpu.halted, "debug {name}(16) must trap");
        assert_eq!(cpu.a, aun_ir::PanicCode::AssertionFailed as u8);
    }
}

#[test]
fn z80_e2e_issue144_repeat_literal_inline_always_and_const_field_index() {
    // #144:
    // 1. `V.line = [b' '; 44]` fills `V.line` in place (single ldir, no 44-byte temp).
    // 2. `#[inline(always)]` is honored even inside a large caller.
    // 3. `TVRAM[row].attr[0u8] = 36u8` folds the constant index into the `+0x50` field offset.
    let mut big_body = String::new();
    for k in 0..45u16 {
        big_body.push_str(&format!(
            "acc = acc +% (if outside(v +% {k}u16, &WIN) {{ 1u16 }} else {{ 2u16 }});\n"
        ));
    }
    let src = format!(
        r#"
        struct View {{ line: [u8; 44], x: u8 }}
        static mut V: View;

        struct TimerWin {{ lo: u16, hi: u16 }}
        const WIN: TimerWin = TimerWin {{ lo: 10u16, hi: 20u16 }};

        struct TvRow {{ left: [u8; 36], hud: [u8; 44], attr: [u8; 40] }}
        static mut TVRAM: [TvRow; 4] @ 0xD000u16;

        pub fn blank_rep() -> u8 {{
            V.line = [b' '; 44];
            V.line[0u8] +% V.line[43u8]
        }}

        #[inline(always)]
        fn outside(v: u16, w: &TimerWin) -> bool {{
            v < w.lo || v > w.hi
        }}

        pub fn big_caller(v: u16) -> u16 {{
            let mut acc: u16 = 0u16;
            {big_body}
            acc
        }}

        pub fn flush_attr(row: u8) -> u8 {{
            TVRAM[row].attr[0u8] = 36u8;
            TVRAM[row].attr[0u8]
        }}
    "#
    );
    let prog = aun_front::compile_str(0, &src).expect("front");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("compile_z80");

    // 1. blank_rep: only 1 ldir (in-place fill), no 44-byte temp copy
    let blank_body = out
        .asm_listing
        .split("blank_rep:\n")
        .nth(1)
        .expect("blank_rep")
        .split("\n\n")
        .next()
        .unwrap();
    assert_eq!(
        blank_body.matches("ldir").count(),
        1,
        "blank_rep should fill V.line in place with 1 ldir:\n{blank_body}"
    );

    // 2. big_caller: `outside` is inlined everywhere (no `call outside`)
    let big_body_asm = out
        .asm_listing
        .split("big_caller:\n")
        .nth(1)
        .expect("big_caller")
        .split("\n\n")
        .next()
        .unwrap();
    assert!(
        !big_body_asm.contains("call outside"),
        "#[inline(always)] must be honored in large callers:\n{big_body_asm}"
    );

    // 3. flush_attr: constant attr[0] folds into +0x50 with no runtime zero-index add
    let flush_body = out
        .asm_listing
        .split("flush_attr:\n")
        .nth(1)
        .expect("flush_attr")
        .split("\n\n")
        .next()
        .unwrap();
    assert!(
        !flush_body.contains("ld h, 0x00\n    add hl, de"),
        "TVRAM[row].attr[0] should fold constant index into field offset:\n{flush_body}"
    );

    // Runtime verification
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    if let Some(&init) = out.symbols.get("__aun_startup_init") {
        cpu.call(&mut hal, init, 0, 50_000);
    }
    cpu.call(&mut hal, out.symbols["blank_rep"], 0, 50_000);
    assert_eq!(cpu.a, b' '.wrapping_add(b' '));
    cpu.a = 2;
    cpu.call(&mut hal, out.symbols["flush_attr"], 0, 50_000);
    assert_eq!(cpu.a, 36);
    assert_eq!(cpu.ram[0xD000 + 2 * 120 + 80], 36);
}

#[test]
fn z80_e2e_issue166_inlined_bool_and_chain_threads_to_short_circuit_branches() {
    let helper_src = r#"
        struct Toc { magic: [u8; 4], n: u8 }
        static mut TOC: Toc @ 0xC000;
        static mut OUT: u8;

        #[inline]
        fn valid() -> bool {
            TOC.magic[0] == 0x42u8
                && TOC.magic[1] == 0x38u8
                && TOC.magic[2] == 0x38u8
                && TOC.magic[3] == 0x54u8
        }

        pub fn main() {
            if valid() {
                OUT = TOC.n;
            }
        }
    "#;
    let inline_src = r#"
        struct Toc { magic: [u8; 4], n: u8 }
        static mut TOC: Toc @ 0xC000;
        static mut OUT: u8;

        pub fn main() {
            if TOC.magic[0] == 0x42u8
                && TOC.magic[1] == 0x38u8
                && TOC.magic[2] == 0x38u8
                && TOC.magic[3] == 0x54u8
            {
                OUT = TOC.n;
            }
        }
    "#;
    let mut helper_prog = aun_front::compile_str(0, helper_src).expect("helper front");
    helper_prog.opt_goal = aun_ir::OptGoal::Size;
    let mut inline_prog = aun_front::compile_str(0, inline_src).expect("inline front");
    inline_prog.opt_goal = aun_ir::OptGoal::Size;

    let helper_out = aun_z80::compile_z80_with_options(
        &helper_prog,
        &[],
        CompileOptions {
            code_origin: 0x0100,
            ram_base: 0x9000,
            ..CompileOptions::release()
        },
    )
    .expect("helper compile");
    let inline_out = aun_z80::compile_z80_with_options(
        &inline_prog,
        &[],
        CompileOptions {
            code_origin: 0x0100,
            ram_base: 0x9000,
            ..CompileOptions::release()
        },
    )
    .expect("inline compile");

    assert_eq!(
        helper_out.resident_bin.len(),
        inline_out.resident_bin.len(),
        "inlined bool && helper ({} B) should match inline condition ({} B):\n--- helper ---\n{}\n--- inline ---\n{}",
        helper_out.resident_bin.len(),
        inline_out.resident_bin.len(),
        helper_out.asm_listing,
        inline_out.asm_listing
    );
    assert!(
        !helper_out.asm_listing.contains("or a"),
        "inlined bool && helper must not materialize/re-test 0/1 flags:\n{}",
        helper_out.asm_listing
    );

    // Also verify `if !valid()` and array `==` inside `#[inline] fn valid() -> bool` (#166 + #168).
    let arr_helper_src = r#"
        struct Toc { magic: [u8; 4], n: u8 }
        static mut TOC: Toc @ 0xC000;
        static mut OUT: u8;

        #[inline]
        fn valid() -> bool {
            TOC.magic == [0x42u8, 0x38u8, 0x38u8, 0x54u8]
        }

        pub fn main() {
            if valid() {
                OUT = TOC.n;
            }
        }
    "#;
    let mut arr_prog = aun_front::compile_str(0, arr_helper_src).expect("arr helper front");
    arr_prog.opt_goal = aun_ir::OptGoal::Size;
    let arr_out = aun_z80::compile_z80_with_options(
        &arr_prog,
        &[],
        CompileOptions {
            code_origin: 0x0100,
            ram_base: 0x9000,
            ..CompileOptions::release()
        },
    )
    .expect("arr helper compile");
    assert_eq!(
        arr_out.resident_bin.len(),
        inline_out.resident_bin.len(),
        "inlined array == helper ({} B) should match inline condition ({} B):\n{}",
        arr_out.resident_bin.len(),
        inline_out.resident_bin.len(),
        arr_out.asm_listing
    );
}

#[test]
fn z80_e2e_issue96_u16_small_const_fast_path_split_in_speed_mode() {
    let src = r#"
        #[inline(never)]
        pub fn check_wait(wait: u16) -> u8 {
            let mut bits: u8 = 0u8;
            if wait > 1u16 { bits = bits | 1u8; }
            if wait <= 1u16 { bits = bits | 2u8; }
            if wait >= 255u16 { bits = bits | 4u8; }
            if wait < 255u16 { bits = bits | 8u8; }
            bits
        }

        pub fn main() -> u16 {
            let mut acc: u16 = 0u16;
            // 0: <=1 (2) | <255 (8) = 10
            acc = acc +% (check_wait(0u16) as u16);
            // 1: <=1 (2) | <255 (8) = 10
            acc = acc +% ((check_wait(1u16) as u16) << 4u16);
            // 2: >1 (1) | <255 (8) = 9
            acc = acc +% ((check_wait(2u16) as u16) << 8u16);
            // 255: >1 (1) | >=255 (4) = 5; 256: >1 (1) | >=255 (4) = 5; 0xFFFF: 5
            let hi_sum: u8 = check_wait(255u16) +% check_wait(256u16) +% check_wait(0xFFFFu16);
            // hi_sum = 15 (0xF); acc = 0x09AA + 0xF000 = 0xF9AA
            acc +% ((hi_sum as u16) << 12u16)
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
    let start = out.asm_listing.find("check_wait:").unwrap();
    let end = out.asm_listing[start + 1..].find("\nmain:").unwrap();
    let body = &out.asm_listing[start..start + 1 + end];
    assert!(
        !body.contains("sbc hl, de") && body.contains("cp 0x02") && body.contains("cp 0xFF"),
        "speed mode should split u16 small-const compares into hi-byte `or a` + low-byte `cp`:\n{body}"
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
            "Z80 timeout on #96:\n{}",
            out.asm_listing
        );
        cpu.step(&mut hal);
    }
    assert_eq!(
        cpu.hl(),
        0xF9AA,
        "Z80 mismatch on #96:\n{}",
        out.asm_listing
    );
}

#[test]
fn z80_e2e_issue178_saturating_cast_matches_if_chain_size() {
    let src = r#"
        struct Ball {
            vx: i16,
            vy: i16,
        }
        static mut N: u8 = 0u8;
        static mut T: u16 = 0u16;
        static mut V: i16 = 0i16;
        static mut B: Ball = Ball { vx: 0i16, vy: 0i16 };

        pub fn s_if() -> u8 {
            let s: u8 = N;
            if s >= 6u8 { 5u8 } else if s > 0u8 { s } else { 1u8 }
        }
        pub fn s_as() -> u8 in 1..=5 {
            N as| u8 in 1..=5
        }

        pub fn p_if() -> u8 {
            let r: u16 = T / 60u16;
            if r >= 100u16 { 100u8 } else { r as u8 }
        }
        pub fn p_as() -> u8 {
            let r: u16 = T / 60u16;
            let p: u8 in 0..=100 = r as| u8 in 0..=100;
            p
        }

        pub fn v_if() {
            if V > 310i16 { V = 310i16; }
        }
        pub fn v_as() {
            V = V as| i16 in -32768..=310;
        }

        pub fn b_if(b: &mut Ball) {
            if b.vy > 310i16 { b.vy = 310i16; }
        }
        pub fn b_as(b: &mut Ball) {
            b.vy = b.vy as| i16 in -32768..=310;
        }

        pub fn main() -> u8 {
            // Exercise all functions so none are DCE'd.
            N = 0u8;
            if s_as() != s_if() || s_as() != 1u8 { return 1u8; }
            N = 3u8;
            if s_as() != s_if() || s_as() != 3u8 { return 2u8; }
            N = 9u8;
            if s_as() != s_if() || s_as() != 5u8 { return 3u8; }

            T = 5940u16; // 99
            if p_as() != p_if() || p_as() != 99u8 { return 4u8; }
            T = 6000u16; // 100
            if p_as() != p_if() || p_as() != 100u8 { return 5u8; }
            T = 9000u16; // 150 -> 100
            if p_as() != p_if() || p_as() != 100u8 { return 6u8; }

            V = 309i16; v_as();
            if V != 309i16 { return 7u8; }
            V = 311i16; v_as();
            if V != 310i16 { return 8u8; }
            V = -1000i16; v_if();
            if V != -1000i16 { return 9u8; }

            B.vy = 309i16; b_as(&mut B);
            if B.vy != 309i16 { return 10u8; }
            B.vy = 500i16; b_as(&mut B);
            if B.vy != 310i16 { return 11u8; }
            B.vy = 500i16; b_if(&mut B);
            if B.vy != 310i16 { return 12u8; }

            0u8
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front compile #178");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("z80 release compile #178");

    let code_end = out.code_origin as usize + out.resident_bin.len();
    let mut fn_starts: Vec<(usize, String)> = out
        .symbols
        .iter()
        .filter(|(k, v)| {
            let a = **v as usize;
            a >= out.code_origin as usize
                && a < code_end
                && !k.contains("_bb")
                && !k.contains("_cmp_")
                && !k.contains("_tail")
        })
        .map(|(k, v)| (*v as usize, k.clone()))
        .collect();
    fn_starts.sort_by_key(|(addr, _)| *addr);
    let fn_size = |name: &str| -> usize {
        let idx = fn_starts
            .iter()
            .position(|(_, k)| k == name)
            .unwrap_or_else(|| panic!("missing symbol {name}"));
        let start = fn_starts[idx].0;
        let end = fn_starts
            .iter()
            .skip(idx + 1)
            .find(|(a, _)| *a > start)
            .map(|(a, _)| *a)
            .unwrap_or(code_end);
        end - start
    };
    let s_if_sz = fn_size("s_if");
    let s_as_sz = fn_size("s_as");
    let p_if_sz = fn_size("p_if");
    let p_as_sz = fn_size("p_as");
    let v_if_sz = fn_size("v_if");
    let v_as_sz = fn_size("v_as");
    let b_if_sz = fn_size("b_if");
    let b_as_sz = fn_size("b_as");

    assert!(
        s_as_sz <= s_if_sz,
        "issue #178 (1): s_as ({s_as_sz} B) should be <= s_if ({s_if_sz} B):\n{}",
        out.asm_listing
    );
    assert!(
        p_as_sz <= p_if_sz,
        "issue #178 (2): p_as ({p_as_sz} B) should be <= p_if ({p_if_sz} B):\n{}",
        out.asm_listing
    );
    assert!(
        v_as_sz <= v_if_sz,
        "issue #178 (3a): v_as ({v_as_sz} B) should be <= v_if ({v_if_sz} B):\n{}",
        out.asm_listing
    );
    assert!(
        b_as_sz <= b_if_sz,
        "issue #178 (3b): b_as ({b_as_sz} B) should be <= b_if ({b_if_sz} B):\n{}",
        out.asm_listing
    );

    // Runtime verification on Z80.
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
        assert!(cpu.steps < 50_000, "Z80 timeout on #178");
        cpu.step(&mut hal);
    }
    assert_eq!(
        cpu.a, 0,
        "issue #178 runtime check failed at step {}",
        cpu.a
    );
}

#[test]
fn z80_e2e_granular_assert_and_range_checks_in_release() {
    let src = r#"
        pub fn check_user(x: u8) -> u8 {
            assert!(x < 10u8);
            x
        }
        pub fn check_ranged(x: u8 in 0..=2) -> u8 {
            x
        }
        pub fn main() -> u8 {
            check_user(1u8) + check_ranged(2u8)
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front compile granular checks");

    let extract_fn = |asm: &str, name: &str| -> String {
        let mut body = Vec::new();
        let mut in_fn = false;
        for line in asm.lines() {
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

    // 1. --release default: both stripped.
    let out_none = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("release default");
    assert!(!extract_fn(&out_none.asm_listing, "check_user").contains("__aun_panic"));
    assert!(!extract_fn(&out_none.asm_listing, "check_ranged").contains("__aun_panic"));

    // 2. --release + check_asserts only: user assert kept, range check stripped.
    let out_assert = aun_z80::compile_z80_with_options(
        &prog,
        &[],
        CompileOptions {
            check_asserts: true,
            ..CompileOptions::release()
        },
    )
    .expect("release + check_asserts");
    assert!(extract_fn(&out_assert.asm_listing, "check_user").contains("__aun_panic"));
    assert!(!extract_fn(&out_assert.asm_listing, "check_ranged").contains("__aun_panic"));

    // 3. --release + check_range only: range check kept, user assert stripped.
    let out_range = aun_z80::compile_z80_with_options(
        &prog,
        &[],
        CompileOptions {
            check_range: true,
            ..CompileOptions::release()
        },
    )
    .expect("release + check_range");
    assert!(!extract_fn(&out_range.asm_listing, "check_user").contains("__aun_panic"));
    assert!(extract_fn(&out_range.asm_listing, "check_ranged").contains("__aun_panic"));

    // 4. --release + both: both kept.
    let out_both = aun_z80::compile_z80_with_options(
        &prog,
        &[],
        CompileOptions {
            check_asserts: true,
            check_range: true,
            ..CompileOptions::release()
        },
    )
    .expect("release + check_asserts + check_range");
    assert!(extract_fn(&out_both.asm_listing, "check_user").contains("__aun_panic"));
    assert!(extract_fn(&out_both.asm_listing, "check_ranged").contains("__aun_panic"));
}

#[test]
fn z80_e2e_issue187_const_table_reads_load_immediately_without_addr_spill() {
    let src = r#"
        const SX: [u8; 9] = [10u8, 20u8, 30u8, 40u8, 50u8, 60u8, 70u8, 80u8, 90u8];
        const SY: [u8; 9] = [11u8, 21u8, 31u8, 41u8, 51u8, 61u8, 71u8, 81u8, 91u8];
        const TX: [u8; 9] = [12u8, 22u8, 32u8, 42u8, 52u8, 62u8, 72u8, 82u8, 92u8];

        static mut OUT: u8 = 0u8;

        #[inline(never)]
        fn aim(sx: u8, tx: u8, lim: i8) -> i8 {
            (((tx as i16) -% (sx as i16)) >> 5i16) as i8 +% lim
        }
        #[inline(never)]
        fn spawn(kind: u8, sx: u8, sy: u8, vx: i8, vy: i8, tmr: u8) {
            OUT = kind +% sx +% sy +% (vx as u8) +% (vy as u8) +% tmr;
        }

        pub fn spawn_sword(p_idx: u8, lock_f: u8) {
            let pi: u16 = p_idx as u16;
            let sx: u8 = SX[pi];
            let sy: u8 = SY[pi];
            spawn(2u8, sx, sy, aim(sx, TX[pi], 3i8), 3i8, lock_f);
        }

        pub fn main() -> u8 {
            spawn_sword(3u8, 7u8);
            OUT
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front compile #187");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("z80 release compile #187");

    // Extract spawn_sword body and verify no 16-bit address spill (`ld (__aun_ram + ...), hl`).
    let mut body = Vec::new();
    let mut in_fn = false;
    for line in out.asm_listing.lines() {
        if line == "spawn_sword:" {
            in_fn = true;
            continue;
        }
        if in_fn {
            if !line.is_empty()
                && !line.starts_with(' ')
                && !line.starts_with("spawn_sword_")
                && line.ends_with(':')
            {
                break;
            }
            body.push(line);
        }
    }
    let fn_asm = body.join("\n");
    let hl_spills = fn_asm
        .lines()
        .filter(|l| l.contains("ld (__aun_ram +") && l.ends_with(", hl"))
        .count();
    assert_eq!(
        hl_spills, 0,
        "issue #187: spawn_sword should not spill 16-bit index/element addresses to RAM:\n{fn_asm}"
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
        assert!(cpu.steps < 50_000, "Z80 timeout on #187");
        cpu.step(&mut hal);
    }
    // SX[3]=40, SY[3]=41, TX[3]=42 -> aim(40,42,3) = ((42-40)>>5)+3 = 3 -> OUT = 2+40+41+3+3+7 = 96
    assert_eq!(cpu.a, 96, "issue #187 runtime mismatch");
}

#[test]
fn z80_e2e_issue194_zero_hi_reg_reuse_and_no_spilled_u16_table_iv() {
    let src = r#"
        const LUT_A: [u16; 16] = [
            10u16, 20u16, 30u16, 40u16, 50u16, 60u16, 70u16, 80u16,
            90u16, 100u16, 110u16, 120u16, 130u16, 140u16, 150u16, 160u16,
        ];
        const LUT_B: [u16; 16] = [
            1u16, 2u16, 3u16, 4u16, 5u16, 6u16, 7u16, 8u16,
            9u16, 10u16, 11u16, 12u16, 13u16, 14u16, 15u16, 16u16,
        ];
        const POS_X: [u8; 6] = [10u8, 20u8, 30u8, 40u8, 50u8, 60u8];
        const POS_Y: [u16; 6] = [100u16, 200u16, 300u16, 400u16, 500u16, 600u16];

        pub struct Cap { a: u8, b: u8, c: u8, d: u8, e: u8 }
        static mut CAPS: [Cap; 6] = [
            Cap { a: 1u8, b: 2u8, c: 3u8, d: 4u8, e: 5u8 },
            Cap { a: 2u8, b: 3u8, c: 4u8, d: 5u8, e: 6u8 },
            Cap { a: 3u8, b: 4u8, c: 5u8, d: 6u8, e: 7u8 },
            Cap { a: 4u8, b: 5u8, c: 6u8, d: 7u8, e: 8u8 },
            Cap { a: 5u8, b: 6u8, c: 7u8, d: 8u8, e: 9u8 },
            Cap { a: 6u8, b: 7u8, c: 8u8, d: 9u8, e: 10u8 },
        ];

        #[inline(never)]
        pub fn multi_lut(ang: u8) -> u16 {
            let idx: u16 = (ang & 0x0Fu8) as u16;
            let mut acc: u16 = LUT_A[idx] +% LUT_B[idx];
            if ang != 0u8 {
                acc = acc +% LUT_A[idx] +% LUT_B[idx];
            }
            acc
        }

        #[inline(never)]
        pub fn capsule_sum(ball: &mut Cap) -> u16 {
            let mut acc: u16 = ball.a as u16;
            for i in 0u8..6u8 {
                let x: u8 = POS_X[i];
                let y: u16 = POS_Y[i];
                let c: u8 = CAPS[i].e;
                acc = acc +% (x as u16) +% y +% (c as u16);
            }
            acc
        }

        pub fn main() -> u8 {
            let mut s: u16 = 0u16;
            for k in 0u8..2u8 {
                s = s +% multi_lut(2u8 +% k);
            }
            // multi_lut(2): 2*(30+3)=66; multi_lut(3): 2*(40+4)=88 -> 154
            if s != 154u16 { return 1u8; }
            // capsule_sum(&mut CAPS[0]): 1 + (10+20+30+40+50+60=210) + (100+..+600=2100) + (5+6+7+8+9+10=45) = 2356
            if capsule_sum(&mut CAPS[0]) != 2356u16 { return 2u8; }
            0u8
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front #194");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("z80 release compile #194");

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

    let lut_asm = extract_fn("multi_lut");
    assert!(
        lut_asm.contains("ld h, b"),
        "issue #194: multi_lut must hoist `ld b, 0` and reuse `ld h, b` for narrowed LUT indices:\n{lut_asm}"
    );

    let cap_asm = extract_fn("capsule_sum");
    assert!(
        !cap_asm.contains("inc hl\n    inc hl"),
        "issue #194: capsule_sum must not spill POS_Y[i] as a 2-byte stepped pointer IV in RAM:\n{cap_asm}"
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
        assert!(cpu.steps < 50_000, "Z80 timeout on #194");
        cpu.step(&mut hal);
    }
    assert_eq!(cpu.a, 0, "issue #194 runtime failed at step {}", cpu.a);
}

#[test]
fn z80_e2e_issue197_bool_and_chain_head_fuses_branch() {
    let src = r#"
        pub struct St {
            armor_broken: u8,
            core_grace: u8,
            orbs: u8,
            unlocked: bool,
            elle: u8,
            noel: u8,
            last: u8,
        }
        static mut S: St = St {
            armor_broken: 0u8,
            core_grace: 0u8,
            orbs: 0u8,
            unlocked: false,
            elle: 0u8,
            noel: 0u8,
            last: 0u8,
        };

        #[inline(never)]
        fn orbs_alive() -> bool { S.orbs != 0u8 }

        #[inline(never)]
        pub fn sync_unlock() {
            S.unlocked = S.armor_broken != 0u8 && S.core_grace == 0u8 && !orbs_alive();
        }

        #[inline(never)]
        pub fn damage(force: u8, side: u8) -> u8 {
            let both: bool = S.elle == 0u8 && S.noel == 0u8;
            let synchro: bool = force == 0u8 && both && S.last != 0u8 && S.last != side;
            if force > 0u8 { force } else if synchro { 2u8 } else { 1u8 }
        }

        pub fn main() -> u8 {
            // Case 1: armor_broken = 0 -> unlocked = false
            sync_unlock();
            if S.unlocked { return 1u8; }
            // Case 2: armor_broken = 1, core_grace = 0, orbs = 0 -> unlocked = true
            S.armor_broken = 1u8;
            sync_unlock();
            if !S.unlocked { return 2u8; }
            // Case 3: orbs = 2 -> unlocked = false
            S.orbs = 2u8;
            sync_unlock();
            if S.unlocked { return 3u8; }
            // Case 4: damage with force=5 -> 5
            if damage(5u8, 1u8) != 5u8 { return 4u8; }
            // Case 5: damage with force=0, elle=0, noel=0, last=2, side=1 -> synchro=true -> 2
            S.last = 2u8;
            if damage(0u8, 1u8) != 2u8 { return 5u8; }
            // Case 6: damage with side == last -> synchro=false -> 1
            if damage(0u8, 2u8) != 1u8 { return 6u8; }
            0u8
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front #197");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("z80 release compile #197");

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

    let sync_asm = extract_fn("sync_unlock");
    assert!(
        !sync_asm.contains("_cmp_"),
        "issue #197: sync_unlock must not materialize 0/1 and re-test in && chain:\n{sync_asm}"
    );
    let dmg_asm = extract_fn("damage");
    assert!(
        !dmg_asm.contains("damage_cmp_0:\n    or a")
            && !dmg_asm.contains("damage_cmp_1:\n    or a")
            && !dmg_asm.contains("damage_cmp_2:\n    or a"),
        "issue #197: damage must not materialize 0/1 and immediately re-test in && chain:\n{dmg_asm}"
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
        assert!(cpu.steps < 50_000, "Z80 timeout on #197");
        cpu.step(&mut hal);
    }
    assert_eq!(cpu.a, 0, "issue #197 runtime failed at step {}", cpu.a);
}

#[test]
fn z80_e2e_issue199_narrowing_extern_clobbers_monotonic_and_no_adj_store_reload() {
    let make_src = |clobbers: &str| {
        format!(
            r#"
        struct Cap {{
            fever_active: u8,
        }}
        struct S4State {{
            storm_tmr: u16,
            anim_tick: u8,
            mat_sy: [u8; 4],
            mat_hit: [u8; 4],
            pet_cd: [u8; 4],
            pet_vx: [i8; 4],
            pet_vy: [i8; 4],
            pet_sx: [u8; 4],
            pet_sy: [u8; 4],
        }}
        static mut G_CAP: Cap = Cap {{ fever_active: 0u8 }};
        static mut S4_STATE: S4State = S4State {{
            storm_tmr: 0u16,
            anim_tick: 0u8,
            mat_sy: [0u8; 4],
            mat_hit: [0u8; 4],
            pet_cd: [0u8; 4],
            pet_vx: [0i8; 4],
            pet_vy: [0i8; 4],
            pet_sx: [0u8; 4],
            pet_sy: [0u8; 4],
        }};

        extern "asm" {{
            fn _physics_rand16() -> u16 in de @ 0x4000 clobbers({clobbers});
        }}

        pub fn s4_step_ambient() {{
            let storm: bool = G_CAP.fever_active != 0u8 || S4_STATE.storm_tmr > 0u16;
            let t_base: u8 = if storm {{ S4_STATE.anim_tick << 1u8 }} else {{ S4_STATE.anim_tick }};
            for i in 0u8..4u8 {{
                let st: u8 = t_base +% (i *% 5u8);
                S4_STATE.mat_sy[i] = (((st >> 3u8) *% 5u8) +% (i *% 3u8)) & 15u8;
                if S4_STATE.mat_hit[i] > 0u8 {{ S4_STATE.mat_hit[i] = S4_STATE.mat_hit[i] -% 1u8; }}
                if S4_STATE.pet_cd[i] > 0u8 {{ S4_STATE.pet_cd[i] = S4_STATE.pet_cd[i] -% 1u8; }}
                let sway: i8 = if ((S4_STATE.anim_tick +% (i << 1u8)) & 8u8) != 0u8 {{ 2i8 }} else {{ -2i8 }};
                let mut dvx: i8 = S4_STATE.pet_vx[i] + sway;
                let mut dvy: i8 = S4_STATE.pet_vy[i];
                if storm {{
                    dvx = dvx << 1i8;
                    dvy = dvy << 1i8;
                }}
                let mut nx: i16 = (S4_STATE.pet_sx[i] as i16) +% (dvx as i16);
                let mut ny: i16 = (S4_STATE.pet_sy[i] as i16) +% (dvy as i16);
                if ny >= 194i16 || nx < 26i16 || nx > 244i16 {{
                    let r: u16 = _physics_rand16();
                    nx = 72i16 +% ((r & 0x7Fu16) as i16);
                    ny = 10i16 +% (((r >> 8u16) & 7u16) as i16);
                    S4_STATE.pet_vx[i] = 0i8;
                    S4_STATE.pet_vy[i] = 2i8;
                }} else {{
                    if S4_STATE.pet_vx[i] > 1i8 {{ S4_STATE.pet_vx[i] = S4_STATE.pet_vx[i] - 2i8; }}
                    else if S4_STATE.pet_vx[i] < -1i8 {{ S4_STATE.pet_vx[i] = S4_STATE.pet_vx[i] + 2i8; }}
                    else {{ S4_STATE.pet_vx[i] = 0i8; }}
                    if S4_STATE.pet_vy[i] < 2i8 {{ S4_STATE.pet_vy[i] = S4_STATE.pet_vy[i] + 2i8; }}
                }}
                S4_STATE.pet_sx[i] = nx as u8;
                S4_STATE.pet_sy[i] = ny as u8;
            }}
        }}

        pub fn main() -> u8 {{
            G_CAP.fever_active = 1u8;
            S4_STATE.anim_tick = 4u8;
            S4_STATE.pet_sx[0] = 100u8;
            S4_STATE.pet_sy[0] = 50u8;
            S4_STATE.pet_vx[0] = 3i8;
            S4_STATE.pet_vy[0] = 1i8;
            S4_STATE.pet_sx[1] = 250u8;
            S4_STATE.pet_sy[1] = 50u8;
            s4_step_ambient();
            if S4_STATE.pet_sx[0] != 102u8 {{ return 1u8; }}
            if S4_STATE.pet_sy[0] != 52u8 {{ return 2u8; }}
            if S4_STATE.pet_vx[0] != 1i8 {{ return 3u8; }}
            if S4_STATE.pet_vy[0] != 3i8 {{ return 4u8; }}
            if S4_STATE.pet_sx[1] != 107u8 {{ return 5u8; }}
            if S4_STATE.pet_sy[1] != 15u8 {{ return 6u8; }}
            0u8
        }}
        "#
        )
    };

    let has_adj_store_reload = |asm: &str| -> Option<String> {
        let mut prev: Option<&str> = None;
        for line in asm.lines() {
            let t = line.trim();
            if t.is_empty() || t.starts_with(';') {
                continue;
            }
            if let Some(p) = prev
                && let Some(slot) = p.strip_prefix("ld (").and_then(|s| s.strip_suffix("), a"))
                && t == format!("ld a, ({slot})")
            {
                return Some(format!("{p}\n{t}"));
            }
            prev = Some(t);
        }
        None
    };

    let broad_src = make_src("A, B, C, D, E, H, L, F");
    let narrow_src = make_src("A, D, E, H, L, F");

    let broad_prog = aun_front::compile_str(0, &broad_src).expect("broad front");
    let narrow_prog = aun_front::compile_str(0, &narrow_src).expect("narrow front");

    let opts = CompileOptions::release();
    let broad_out =
        aun_z80::compile_z80_with_options(&broad_prog, &[], opts.clone()).expect("broad compile");
    let narrow_out =
        aun_z80::compile_z80_with_options(&narrow_prog, &[], opts).expect("narrow compile");

    assert!(
        has_adj_store_reload(&broad_out.asm_listing).is_none(),
        "issue #199: broad asm has adjacent store+reload: {:?}\n{}",
        has_adj_store_reload(&broad_out.asm_listing),
        broad_out.asm_listing
    );
    assert!(
        has_adj_store_reload(&narrow_out.asm_listing).is_none(),
        "issue #199: narrow asm has adjacent store+reload: {:?}\n{}",
        has_adj_store_reload(&narrow_out.asm_listing),
        narrow_out.asm_listing
    );
    assert!(
        narrow_out.resident_bin.len() <= broad_out.resident_bin.len(),
        "issue #199: narrowing _physics_rand16 clobbers grew binary from {} B to {} B\n--- BROAD ---\n{}\n--- NARROW ---\n{}",
        broad_out.resident_bin.len(),
        narrow_out.resident_bin.len(),
        broad_out.asm_listing,
        narrow_out.asm_listing
    );

    for (label, out) in [("broad", &broad_out), ("narrow", &narrow_out)] {
        let mut cpu = Z80::new();
        let mut hal = MockHal::default();
        cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
            .copy_from_slice(&out.resident_bin);
        // Stub _physics_rand16 at 0x4000: ld de, 0x0523; ret (0x11, 0x23, 0x05, 0xC9)
        cpu.write8(0x4000, 0x11);
        cpu.write8(0x4001, 0x23);
        cpu.write8(0x4002, 0x05);
        cpu.write8(0x4003, 0xC9);
        cpu.pc = out.code_origin;
        cpu.sp = 0xBFFF;
        cpu.write8(0xFFFF, 0x76);
        cpu.push16(0xFFFF);
        cpu.halted = false;
        while !cpu.halted {
            assert!(cpu.steps < 50_000, "Z80 timeout on #199 ({label})");
            cpu.step(&mut hal);
        }
        assert_eq!(
            cpu.a, 0,
            "issue #199 ({label}) runtime failed at step {}",
            cpu.a
        );
    }
}

#[test]
fn z80_e2e_issue190_hot_attr_and_likely_unlikely_branch_layout() {
    let src = r#"
        #[inline(never)] fn cold_err(x: u8) -> u8 { x +% 100u8 }
        #[inline(never)] fn fast_work(x: u8) -> u8 { x +% 1u8 }

        #[inline(never)]
        pub fn test_unlikely(x: u8) -> u8 {
            let mut acc: u8 = x;
            if unlikely(x == 0u8) {
                acc = cold_err(acc);
            }
            fast_work(acc)
        }

        #[inline(never)]
        pub fn test_likely(x: u8) -> u8 {
            if likely(x != 0u8) {
                fast_work(x)
            } else {
                cold_err(x)
            }
        }

        fn small_helper(x: u8) -> u8 {
            let a: u8 = x +% 3u8;
            let b: u8 = a ^ 0x55u8;
            let c: u8 = b +% 7u8;
            c ^ 0xAAu8
        }

        #[hot]
        #[inline(never)]
        pub fn hot_caller(x: u8) -> u8 {
            small_helper(x) +% small_helper(x +% 1u8)
        }

        #[inline(never)]
        pub fn cold_caller(x: u8) -> u8 {
            small_helper(x) +% small_helper(x +% 2u8)
        }

        pub fn main() -> u8 {
            if test_unlikely(5u8) != 6u8 { return 1u8; }
            if test_unlikely(0u8) != 101u8 { return 2u8; }
            if test_likely(5u8) != 6u8 { return 3u8; }
            if test_likely(0u8) != 100u8 { return 4u8; }
            if hot_caller(1u8) != (small_helper(1u8) +% small_helper(2u8)) { return 5u8; }
            if cold_caller(1u8) != (small_helper(1u8) +% small_helper(3u8)) { return 6u8; }
            0u8
        }
    "#;
    let mut prog = aun_front::compile_str(0, src).expect("front compile #190");
    prog.opt_goal = aun_ir::OptGoal::Speed;
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("z80 compile #190");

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

    // In both test_unlikely and test_likely, fast_work must appear before cold_err
    // so the hot path falls straight through and the cold arm sinks to the tail.
    for fname in ["test_unlikely", "test_likely"] {
        let asm = extract_fn(fname);
        let fast_pos = asm
            .find("fast_work")
            .unwrap_or_else(|| panic!("{fname} missing fast_work:\n{asm}"));
        let cold_pos = asm
            .find("cold_err")
            .unwrap_or_else(|| panic!("{fname} missing cold_err:\n{asm}"));
        assert!(
            fast_pos < cold_pos,
            "issue #190: {fname} must place hot fast_work before sunk cold_err:\n{asm}"
        );
    }

    // #[hot] hot_caller under Speed mode must inline small_helper.
    let hot_asm = extract_fn("hot_caller");
    assert!(
        !hot_asm.contains("call small_helper"),
        "issue #190: #[hot] caller under Speed mode should inline small_helper:\n{hot_asm}"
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
        assert!(cpu.steps < 50_000, "Z80 timeout on #190");
        cpu.step(&mut hal);
    }
    assert_eq!(cpu.a, 0, "issue #190 runtime failed at step {}", cpu.a);
}

#[test]
fn z80_e2e_issue189_byte_stream_cursor() {
    let src = r#"
        const STREAM: [u8; 8] = [0x10u8, 0x20u8, 0x99u8, 0xAAu8, 0x30u8, 0x40u8, 0x50u8, 0x60u8];
        static mut OUT_BUF: [u8; 8] = [0u8; 8];

        #[inline(never)]
        fn sum_stream(s: &const [u8]) -> u8 {
            let mut r: Cursor = Cursor::new(s);
            let mut acc: u8 = 0u8;
            while !r.is_empty() {
                acc = acc +% r.next_u8();
            }
            acc
        }

        pub fn main() -> u8 {
            let mut r: Cursor = Cursor::new(&STREAM);
            let mut w: CursorMut = CursorMut::new(&mut OUT_BUF);
            let p0: u8 = r.peek_u8();
            let b0: u8 = r.next_u8();
            let b1: u8 = r.next_u8();
            r.skip(2u8);
            let b2: u8 = r.next_u8();
            let b3: u8 = r.next_u8();
            w.write_u8(p0);
            w.write_u8(b0);
            w.write_u8(b1);
            w.write_u8(b2);
            w.write_u8(b3);
            w.write_u8(r.remaining() as u8);
            w.write_u8(if r.is_empty() { 1u8 } else { 0u8 });
            r.skip(2u16);
            w.write_u8(if r.is_empty() { 1u8 } else { 0u8 });
            if OUT_BUF[0] != 0x10u8 { return 1u8; }
            if OUT_BUF[1] != 0x10u8 { return 2u8; }
            if OUT_BUF[2] != 0x20u8 { return 3u8; }
            if OUT_BUF[3] != 0x30u8 { return 4u8; }
            if OUT_BUF[4] != 0x40u8 { return 5u8; }
            if OUT_BUF[5] != 2u8    { return 6u8; }
            if OUT_BUF[6] != 0u8    { return 7u8; }
            if OUT_BUF[7] != 1u8    { return 8u8; }
            if sum_stream(&STREAM[..]) != 0x93u8 { return 9u8; }
            0u8
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front #189");
    for opts in [CompileOptions::debug(), CompileOptions::release()] {
        let out = aun_z80::compile_z80_with_options(&prog, &[], opts).expect("z80 #189");
        assert!(
            out.asm_listing.contains("inc hl")
                || out.asm_listing.contains("inc de")
                || out.asm_listing.contains("inc bc"),
            "expected sequential pointer increment in Z80 asm:\n{}",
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
            assert!(cpu.steps < 50_000, "Z80 timeout on #189");
            cpu.step(&mut hal);
        }
        assert_eq!(cpu.a, 0, "issue #189 Z80 runtime failed at step {}", cpu.a);
    }
}
