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
        pub fn alias_barrier_check(bi: u8, alias: &mut u8) -> u8 {
            let before: u8 = BALLS[bi as u16].x_px;
            *alias = 0x55u8;
            if BALLS[bi as u16].flag == 0u8 {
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
            let got: u8 = alias_barrier_check(2u8, &mut BALLS[2].x_px);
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

            // Pattern 3: `stage1_step_ball_bi` must either promote `&BALLS[bi]` to `IY`
            // (`(iy + 9)` / `(iy + 10)`) or walk HL via `inc hl` for adjacent `y_px` (+10)
            // instead of reloading `&BALLS[bi]` and adding `#0x000A`.
            let stage1_asm = fn_slice("stage1_step_ball_bi");
            assert!(
                (stage1_asm.contains("inc hl")
                    || (stage1_asm.contains("(iy + 9)") && stage1_asm.contains("(iy + 10)"))
                    || (stage1_asm.contains("(ix + 9)") && stage1_asm.contains("(ix + 10)")))
                    && !stage1_asm.contains("0x000A"),
                "stage1_step_ball_bi should use (ix/iy + 9)/(ix/iy + 10) or walk HL via inc hl without 0x000A:\n{stage1_asm}"
            );
            let walk16_asm = fn_slice("walk_16bit_sum_bi");
            assert!(
                (walk16_asm.matches("inc hl").count() >= 2
                    || (walk16_asm.contains("(iy + 1)") && walk16_asm.contains("(iy + 3)"))
                    || (walk16_asm.contains("(ix + 1)") && walk16_asm.contains("(ix + 3)")))
                    && !walk16_asm.contains("0x0003"),
                "walk_16bit_sum_bi should use (ix/iy + 1)/(ix/iy + 3) or walk HL across 16-bit read (+1..+2 -> +3) without 0x0003:\n{walk16_asm}"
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
                Idle(s) => transit Active { y: s.x +% 1u8 },
                Active(s) => s.transit(Idle { x: s.y +% 1u8 }),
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
                (arr_asm.contains("ld a, (hl)") || arr_asm.contains("ld a, (ix + 0)"))
                    && !arr_asm.contains("ld e, (ix + 0)")
                    && !arr_asm.contains("ld e, (hl)"),
                "arr_sat should load element directly into A without hopping through E:\n{arr_asm}"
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
fn z80_e2e_issue566_bcd_dead_site_store_and_static_msb_fold() {
    let src = r#"
        struct Campaign {
            score: bcd<10>,
            pad: [u8; 13],
            peak_score: bcd<10>,
        }
        static mut G_CAMPAIGN: Campaign @ 0xF050 = Campaign {
            score: 0,
            pad: [0u8; 13],
            peak_score: 0,
        };

        #[inline(never)]
        pub fn add_score_raw(pts: u16) -> u8 {
            let mut delta: bcd<10> = pts as bcd<10>;
            delta = delta << 1u8;
            G_CAMPAIGN.score = G_CAMPAIGN.score +| delta;
            if G_CAMPAIGN.score > G_CAMPAIGN.peak_score {
                G_CAMPAIGN.peak_score = G_CAMPAIGN.score;
                return 1u8;
            }
            0u8
        }

        pub fn main() -> u8 {
            G_CAMPAIGN.score = 100;
            G_CAMPAIGN.peak_score = 250;
            // 100 + (50 << 1) = 100 + 500 = 600 > 250 -> returns 1, peak = 600
            if add_score_raw(50u16) != 1u8 { return 1; }
            if G_CAMPAIGN.score != (600u16 as bcd<10>) { return 2; }
            if G_CAMPAIGN.peak_score != (600u16 as bcd<10>) { return 3; }
            // Reset score below peak, add small delta -> no new peak
            G_CAMPAIGN.score = 10;
            if add_score_raw(5u16) != 0u8 { return 4; }
            if G_CAMPAIGN.score != (60u16 as bcd<10>) { return 5; }
            if G_CAMPAIGN.peak_score != (600u16 as bcd<10>) { return 6; }
            0u8
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front #566");
    let out =
        aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release()).expect("z80 #566");

    let fn_asm: String = out
        .asm_listing
        .lines()
        .skip_while(|l| l.trim() != "add_score_raw:")
        .skip(1)
        .take_while(|l| {
            let t = l.trim();
            !t.ends_with(':') || t.starts_with("add_score_raw_")
        })
        .collect::<Vec<_>>()
        .join("\n");
    // Static bcd<10> MSB comparison must fold 0xF050 + 4 = 0xF054 and 0xF062 + 4 = 0xF066
    // directly into immediate loads (no runtime `ld bc, 0x0004; add hl, bc`).
    assert!(
        fn_asm.contains("0xF054") && fn_asm.contains("0xF066") && !fn_asm.contains("ld bc, 0x0004"),
        "issue #566: expected folded static BCD MSB addresses 0xF054 and 0xF066:\n{fn_asm}"
    );
    // Dead `site: u16` stores into callee param slot before `__aun_bcd_add_10_sat` /
    // `__aun_bcd_shl_10_1` must be elided (no `ld hl, 0x00..; ld (__aun_ram + ...), hl` right before call).
    let lines: Vec<&str> = fn_asm.lines().map(|l| l.trim()).collect();
    for (idx, &line) in lines.iter().enumerate() {
        if line.starts_with("call __aun_bcd_add_10_sat")
            || line.starts_with("call __aun_bcd_shl_10_1")
        {
            let window = &lines[idx.saturating_sub(6)..idx];
            assert!(
                !window.iter().any(|l| l.starts_with("ld (__aun_ram +")),
                "issue #566: unexpected dead RAM param store before {line}:\n{fn_asm}"
            );
        }
    }

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["main"], 0, 200_000);
    assert_eq!(cpu.a, 0, "issue #566 Z80 runtime failed at check {}", cpu.a);
}

#[test]
fn z80_e2e_issue571_compact_a_u8_clamp_and_dead_ld_c_a() {
    let src = r#"
        static mut G_OUT: u8 = 0u8;

        #[inline(never)]
        fn sink_u8(v: u8) {
            G_OUT = v;
        }

        #[inline(never)]
        pub fn draw_clamp(x: u8) {
            let cx: u8 = x as| u8 in 16u8..=238u8;
            sink_u8(cx);
        }

        #[inline(never)]
        pub fn return_clamp(x: u8) -> u8 {
            let sx: u8 = x +% 16u8;
            return sx as| u8 in 22u8..=252u8;
        }

        pub fn main() -> u8 {
            let mut i: u8 = 0u8;
            loop {
                draw_clamp(i);
                let exp_d: u8 = if i < 16u8 { 16u8 } else if i > 238u8 { 238u8 } else { i };
                if G_OUT != exp_d { return 1u8; }

                let sx: u8 = i +% 16u8;
                let exp_r: u8 = if sx < 22u8 { 22u8 } else if sx > 252u8 { 252u8 } else { sx };
                if return_clamp(i) != exp_r { return 2u8; }

                if i == 255u8 { break; }
                i = i +% 1u8;
            }
            0u8
        }
    "#;
    let mut prog = aun_front::compile_str(0, src).expect("front #571");
    prog.opt_goal = aun_ir::OptGoal::Size;
    let out =
        aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::default()).expect("z80 #571");

    let extract = |name: &str| -> String {
        let lbl = format!("{name}:");
        let pfx = format!("{name}_");
        out.asm_listing
            .lines()
            .skip_while(|l| l.trim() != lbl)
            .skip(1)
            .take_while(|l| {
                let t = l.trim();
                !t.ends_with(':') || t.starts_with(&pfx)
            })
            .collect::<Vec<_>>()
            .join("\n")
    };
    let draw_asm = extract("draw_clamp");
    assert!(
        !draw_asm.contains("ld c, a") && !draw_asm.contains("ld a, c"),
        "issue #571: draw_clamp should emit compact A-register clamp without C bounce:\n{draw_asm}"
    );
    let ret_asm = extract("return_clamp");
    assert!(
        !ret_asm.contains("ld c, a"),
        "issue #571: return_clamp must eliminate dead ld c, a before cp:\n{ret_asm}"
    );

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["main"], 0, 500_000);
    assert_eq!(cpu.a, 0, "issue #571 Z80 runtime failed at check {}", cpu.a);
}

#[test]
fn z80_e2e_issue572_elide_redundant_bool_normalization() {
    let src = r#"
        static mut G_FRAME: u16 = 0u16;
        static mut G_FLAG_BYTE: u8 = 0u8;
        static mut G_OUT: u8 = 0u8;

        #[inline(never)]
        fn bump(v: u8) {
            G_OUT = G_OUT +% v;
        }

        // Case 1: (x & 1u16) != 0u16 already yields 0/1 -> no `add a, 0xFF; ld a, 0x00; rla`
        // even when returned / cast to u8.
        #[inline(never)]
        pub fn bit0_is_odd() -> u8 {
            let odd: bool = (G_FRAME & 1u16) != 0u16;
            odd as u8
        }

        // Case 2: branch-only bool local `flag = G_FLAG_BYTE != 0u8` tested across calls
        // must not normalize with `add a, 0xFF; ld a, 0x00; rla`.
        #[inline(never)]
        pub fn branch_only_bool() -> u8 {
            let flag: bool = G_FLAG_BYTE != 0u8;
            if flag {
                bump(3u8);
            }
            if flag {
                bump(5u8);
                return 1u8;
            }
            0u8
        }

        // Negative case: `!flag` and `flag as u8` still require exact 0/1 normalization!
        #[inline(never)]
        pub fn normalized_bool_needed(v: u8) -> u8 {
            let f: bool = v != 0u8;
            let nf: bool = !f;
            (f as u8) +% ((nf as u8) << 1u8)
        }

        pub fn main() -> u8 {
            G_FRAME = 0x1234u16;
            if bit0_is_odd() != 0u8 { return 1; }
            G_FRAME = 0x1235u16;
            if bit0_is_odd() != 1u8 { return 2; }

            G_OUT = 0u8;
            G_FLAG_BYTE = 0u8;
            if branch_only_bool() != 0u8 { return 3; }
            if G_OUT != 0u8 { return 4; }
            G_FLAG_BYTE = 0x80u8; // non-zero high bit (not 1!)
            if branch_only_bool() != 1u8 { return 5; }
            if G_OUT != 8u8 { return 6; }

            // Negative case: v=0x42 -> f=true(1), nf=false(0) -> 1; v=0 -> f=false(0), nf=true(1) -> 2
            if normalized_bool_needed(0x42u8) != 1u8 { return 7; }
            if normalized_bool_needed(0u8) != 2u8 { return 8; }
            0u8
        }
    "#;
    let mut prog = aun_front::compile_str(0, src).expect("front #572");
    prog.opt_goal = aun_ir::OptGoal::Size;
    let out =
        aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::default()).expect("z80 #572");

    let extract = |name: &str| -> String {
        let lbl = format!("{name}:");
        let pfx = format!("{name}_");
        out.asm_listing
            .lines()
            .skip_while(|l| l.trim() != lbl)
            .skip(1)
            .take_while(|l| {
                let t = l.trim();
                !t.ends_with(':') || t.starts_with(&pfx)
            })
            .collect::<Vec<_>>()
            .join("\n")
    };
    let bit0_asm = extract("bit0_is_odd");
    assert!(
        !bit0_asm.contains("add a, 0xFF") && !bit0_asm.contains("rla"),
        "issue #572: bit0_is_odd should not emit 0/1 normalization after `and 0x01`:\n{bit0_asm}"
    );
    let br_asm = extract("branch_only_bool");
    assert!(
        !br_asm.contains("add a, 0xFF") && !br_asm.contains("rla"),
        "issue #572: branch_only_bool should not emit 0/1 normalization for branch-only bool:\n{br_asm}"
    );

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["main"], 0, 100_000);
    assert_eq!(cpu.a, 0, "issue #572 Z80 runtime failed at check {}", cpu.a);
}

#[test]
fn z80_e2e_issue570_extern_call_reg_reuse_and_live_a_first() {
    let src = r#"
        extern "asm" {
            fn push_xor_line(
                x0: u8 in d,
                y0: u8 in e,
                x1: u8 in b,
                y1: u8 in c,
                color: u8 in a,
            ) @ 0x4000 clobbers(af, bc, de, hl);
        }
        static mut G_X: u8 = 0u8;
        static mut G_Y: u8 = 0u8;
        static mut G_RES: [u8; 5] @ 0xE000 = [0u8; 5];

        #[inline(never)]
        pub fn draw_cross(dx: u8) {
            let sx: u8 = G_X +% dx;
            let sy: u8 = G_Y +% 4u8;
            push_xor_line(sx -% 2u8, sy, sx +% 2u8, sy, 7u8);
        }

        pub fn main() -> u8 {
            G_X = 20u8;
            G_Y = 30u8;
            draw_cross(10u8);
            // sx = 30, sy = 34 -> D=28, E=34, B=32, C=34, A=7
            if G_RES[0] != 28u8 { return 1; }
            if G_RES[1] != 34u8 { return 2; }
            if G_RES[2] != 32u8 { return 3; }
            if G_RES[3] != 34u8 { return 4; }
            if G_RES[4] != 7u8 { return 5; }
            0u8
        }
    "#;
    let mut prog = aun_front::compile_str(0, src).expect("front #570");
    prog.opt_goal = aun_ir::OptGoal::Size;
    let out =
        aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::default()).expect("z80 #570");

    let fn_asm: String = out
        .asm_listing
        .lines()
        .skip_while(|l| l.trim() != "draw_cross:")
        .skip(1)
        .take_while(|l| {
            let t = l.trim();
            !t.ends_with(':') || t.starts_with("draw_cross_")
        })
        .collect::<Vec<_>>()
        .join("\n");
    // Must not stack-spill A via `push af` / `pop af` and must reuse `E` into `C` (`ld c, e`).
    assert!(
        !fn_asm.contains("push af") && !fn_asm.contains("pop af"),
        "issue #570: draw_cross must not emit push af / pop af shuffle:\n{fn_asm}"
    );
    assert!(
        fn_asm.contains("ld c, e") || fn_asm.contains("ld e, c"),
        "issue #570: draw_cross should reuse already-loaded sy register (`ld c, e`):\n{fn_asm}"
    );

    // Install Z80 stub at 0x4000: store D, E, B, C, A into 0xE000..0xE004 and ret.
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    let stub: [u8; 20] = [
        0x32, 0x04, 0xE0, // ld (0xE004), a
        0x7A, // ld a, d
        0x32, 0x00, 0xE0, // ld (0xE000), a
        0x7B, // ld a, e
        0x32, 0x01, 0xE0, // ld (0xE001), a
        0x78, // ld a, b
        0x32, 0x02, 0xE0, // ld (0xE002), a
        0x79, // ld a, c
        0x32, 0x03, 0xE0, // ld (0xE003), a
        0xC9, // ret
    ];
    cpu.ram[0x4000..0x4000 + stub.len()].copy_from_slice(&stub);
    cpu.call(&mut hal, out.symbols["main"], 0, 100_000);
    assert_eq!(cpu.a, 0, "issue #570 Z80 runtime failed at check {}", cpu.a);
}

#[test]
fn z80_e2e_issue567_static_max_update_forwards_reg_and_executes_correctly() {
    let src = r#"
static mut CUR_COMBO: u8 @ 0xEC89 = 0u8;
static mut MAX_COMBO: u8 @ 0xF02E = 0u8;
static mut MULT: u16 @ 0xF055 = 10u16;
static mut BONUS_ON: u8 @ 0xF057 = 0u8;

#[inline(never)]
pub fn bump_combo_and_score(base: u16, extra: u16) -> u16 {
    CUR_COMBO = CUR_COMBO +| 1u8;
    if CUR_COMBO > MAX_COMBO {
        MAX_COMBO = CUR_COMBO;
    }
    let mut s: u16 = base;
    if BONUS_ON != 0u8 {
        s = s +% extra;
    }
    s *% MULT
}

pub fn main() -> u8 {
    CUR_COMBO = 4u8;
    MAX_COMBO = 4u8;
    MULT = 3u16;
    BONUS_ON = 0u8;
    let r1 = bump_combo_and_score(10u16, 5u16);
    if CUR_COMBO != 5u8 || MAX_COMBO != 5u8 || r1 != 30u16 {
        return 1u8;
    }
    BONUS_ON = 1u8;
    let r2 = bump_combo_and_score(10u16, 5u16);
    if CUR_COMBO != 6u8 || MAX_COMBO != 6u8 || r2 != 45u16 {
        return 2u8;
    }
    MAX_COMBO = 20u8;
    let r3 = bump_combo_and_score(2u16, 3u16);
    if CUR_COMBO != 7u8 || MAX_COMBO != 20u8 || r3 != 15u16 {
        return 3u8;
    }
    0u8
}
"#;
    let mut prog = aun_front::compile_str(0, src).expect("front #567");
    prog.opt_goal = aun_ir::OptGoal::Size;
    let out =
        aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::default()).expect("z80 #567");
    let body: String = out
        .asm_listing
        .lines()
        .skip_while(|l| l.trim() != "bump_combo_and_score:")
        .skip(1)
        .take_while(|l| {
            let t = l.trim();
            !t.ends_with(':') || t.starts_with("bump_combo_and_score_")
        })
        .collect::<Vec<_>>()
        .join("\n");
    // Must not reload `(0xEC89)` a second time when already in a register after saturating inc.
    assert!(
        body.matches("ld a, (0xEC89)").count() <= 1,
        "issue #567: expected at most one ld a, (0xEC89) in bump_combo_and_score:\n{body}"
    );
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["main"], 0, 100_000);
    assert_eq!(
        cpu.a, 0,
        "issue #567 Z80 runtime failed at check {}:\n{body}",
        cpu.a
    );
}

#[test]
fn z80_e2e_issue568_licm_avoids_hoisting_widening_cast_and_branch_local_u8_spills() {
    let src = r#"
static mut G_ACC: i16 = 0i16;

#[inline(never)]
pub fn sink_side(side: u8, d: u8, x: i16) {
    G_ACC = G_ACC +% ((side as i16) +% (d as i16) +% x);
}

#[inline(never)]
pub fn check_proj_flipper(px: u8, flen: u8, bound: u8) {
    let mut side: u8 = 0u8;
    while side < 2u8 {
        let dist: u8 = if side == 0u8 {
            px -% 55u8
        } else {
            185u8 -% px
        };
        let x: i16 = (px as i16) +% (flen as i16) -% (bound as i16);
        sink_side(side, dist, x);
        side = side +% 1u8;
    }
}

pub fn main() -> u8 {
    G_ACC = 0i16;
    check_proj_flipper(100u8, 20u8, 30u8);
    // side 0: dist=45, x=90 -> 0+45+90 = 135
    // side 1: dist=85, x=90 -> 1+85+90 = 176
    // total = 311
    if G_ACC != 311i16 {
        return 1u8;
    }
    0u8
}
"#;
    let mut prog = aun_front::compile_str(0, src).expect("front #568");
    prog.opt_goal = aun_ir::OptGoal::Size;
    let out =
        aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::default()).expect("z80 #568");
    let body: String = out
        .asm_listing
        .lines()
        .skip_while(|l| l.trim() != "check_proj_flipper:")
        .skip(1)
        .take_while(|l| {
            let t = l.trim();
            !t.ends_with(':') || t.starts_with("check_proj_flipper_")
        })
        .collect::<Vec<_>>()
        .join("\n");
    // Before the loop label, we must NOT hoist 2-byte zero-extension spills (`ld (__aun_ram + N), hl`)
    // for `px as i16` / `flen as i16` / `bound as i16` or both arms of `px -% 55` / `185 -% px`.
    let preheader = body.split("check_proj_flipper_bb").next().unwrap_or("");
    let preheader_hl_spills = preheader
        .lines()
        .filter(|l| l.contains("ld (__aun_ram") && l.ends_with(", hl"))
        .count();
    assert!(
        preheader_hl_spills <= 1,
        "issue #568: LICM should not hoist widening u8->i16 casts into preheader spills:\n{body}"
    );
    assert!(
        !preheader.contains("sub 0x37") && !preheader.contains("ld a, 0xB9"),
        "issue #568: LICM should not hoist branch-local u8 immediate ops into preheader:\n{body}"
    );

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["main"], 0, 100_000);
    assert_eq!(cpu.a, 0, "issue #568 Z80 runtime failed:\n{body}");
}

#[test]
fn z80_e2e_issue573_fuses_adjacent_same_cond_diamonds_and_ladders() {
    let src = r#"
static mut G_FUMA_ACT: u8 = 0u8;
static mut G_OUT: [u8; 5] = [0u8; 5];

#[inline(never)]
pub fn s4_lnt_dims(is_sm: bool) {
    let w: u8 = if is_sm { 3u8 } else { 4u8 };
    let h: u8 = if is_sm { 20u8 } else { 28u8 };
    let stride: u8 = if is_sm { 60u8 } else { 112u8 };
    G_OUT[0] = w;
    G_OUT[1] = h;
    G_OUT[2] = stride;
}

#[inline(never)]
pub fn boss_slots(chest_purged: bool, seal_broken: bool) {
    let bslot: u8 = if chest_purged {
        1u8
    } else if seal_broken {
        2u8
    } else {
        3u8
    };
    let hslot: u8 = if chest_purged {
        10u8
    } else if seal_broken {
        20u8
    } else {
        30u8
    };
    G_OUT[3] = bslot;
    G_OUT[4] = hslot;
}

#[inline(never)]
pub fn vfx_fuma_pair() -> u8 {
    let start_c: u8 = if G_FUMA_ACT != 0u8 { 5u8 } else { 1u8 };
    let cnt: u8 = if G_FUMA_ACT != 0u8 { 9u8 } else { 2u8 };
    start_c +% cnt
}

pub fn main() -> u8 {
    s4_lnt_dims(true);
    if G_OUT[0] != 3u8 || G_OUT[1] != 20u8 || G_OUT[2] != 60u8 { return 1u8; }
    s4_lnt_dims(false);
    if G_OUT[0] != 4u8 || G_OUT[1] != 28u8 || G_OUT[2] != 112u8 { return 2u8; }

    boss_slots(true, false);
    if G_OUT[3] != 1u8 || G_OUT[4] != 10u8 { return 3u8; }
    boss_slots(false, true);
    if G_OUT[3] != 2u8 || G_OUT[4] != 20u8 { return 4u8; }
    boss_slots(false, false);
    if G_OUT[3] != 3u8 || G_OUT[4] != 30u8 { return 5u8; }

    G_FUMA_ACT = 0u8;
    if vfx_fuma_pair() != 3u8 { return 6u8; }
    G_FUMA_ACT = 1u8;
    if vfx_fuma_pair() != 14u8 { return 7u8; }
    0u8
}
"#;
    let mut prog = aun_front::compile_str(0, src).expect("front #573");
    prog.opt_goal = aun_ir::OptGoal::Size;
    let out =
        aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::default()).expect("z80 #573");

    let extract = |name: &str| -> String {
        let header = format!("{name}:");
        let prefix = format!("{name}_");
        out.asm_listing
            .lines()
            .skip_while(|l| l.trim() != header)
            .skip(1)
            .take_while(|l| {
                let t = l.trim();
                !t.ends_with(':') || t.starts_with(&prefix)
            })
            .collect::<Vec<_>>()
            .join("\n")
    };
    let count_cond_branches = |body: &str| -> usize {
        body.lines()
            .filter(|l| {
                let t = l.trim();
                (t.starts_with("jr ") || t.starts_with("jp ")) && t.contains(',')
            })
            .count()
    };

    let lnt_body = extract("s4_lnt_dims");
    assert_eq!(
        count_cond_branches(&lnt_body),
        1,
        "issue #573: 3 consecutive same-cond selects in s4_lnt_dims must fuse to 1 branch:\n{lnt_body}"
    );
    let boss_body = extract("boss_slots");
    assert!(
        count_cond_branches(&boss_body) <= 2,
        "issue #573: repeated if/else-if/else ladder in boss_slots must fuse to <=2 branches:\n{boss_body}"
    );
    let fuma_body = extract("vfx_fuma_pair");
    assert_eq!(
        count_cond_branches(&fuma_body),
        1,
        "issue #573: repeated G_FUMA_ACT != 0 selects must fuse to 1 branch:\n{fuma_body}"
    );

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["main"], 0, 100_000);
    assert_eq!(cpu.a, 0, "issue #573 Z80 runtime failed at check {}", cpu.a);
}

#[test]
fn z80_e2e_issue574_call_free_diamond_spill_and_multi_loop_iv_reg() {
    let src = r#"
extern "asm" {
    fn ext_push_mask(col: u8 in a, x: u8 in d, y: u8 in e, tag: u8 in c) @ 0x4000 clobbers(af, bc, de, hl);
    fn ext_update_reticle(slot: u8 in a, x: u8 in d, y: u8 in e, kind: u8 in c) @ 0x4020 clobbers(af, bc, de, hl);
}

static mut G_FLAG: u8 = 0u8;
static mut G_BOB_SEED: u8 = 10u8;
static mut G_LOG: [u8; 4] @ 0xE000 = [0u8; 4];
static mut G_RET_SUM: u16 @ 0xE010 = 0u16;

#[inline(never)]
pub fn clone_bob() -> u8 {
    G_BOB_SEED +% 3u8
}

#[inline(never)]
pub fn render_vfx_bob() {
    let sy: u8 = clone_bob();
    let col: u8 = if G_FLAG != 0u8 { 7u8 } else { 4u8 };
    ext_push_mask(col, 8u8, sy, 1u8);
}

#[inline(never)]
pub fn render_reticles() {
    let mut i: u8 = 0u8;
    while i < 4u8 {
        ext_update_reticle(i, 10u8, 20u8, 1u8);
        i = i +% 1u8;
    }
    let mut j: u8 = 0u8;
    while j < 3u8 {
        ext_update_reticle(j, 30u8, 40u8, 2u8);
        j = j +% 1u8;
    }
    let mut k: u8 = 0u8;
    while k < 2u8 {
        ext_update_reticle(k, 50u8, 60u8, 3u8);
        k = k +% 1u8;
    }
    let mut m: u8 = 0u8;
    while m < 4u8 {
        ext_update_reticle(m, 70u8, 80u8, 4u8);
        m = m +% 1u8;
    }
}

pub fn main() -> u8 {
    G_FLAG = 1u8;
    G_BOB_SEED = 20u8;
    render_vfx_bob();
    if G_LOG[0] != 7u8 || G_LOG[1] != 8u8 || G_LOG[2] != 23u8 || G_LOG[3] != 1u8 {
        return 1u8;
    }
    G_FLAG = 0u8;
    G_BOB_SEED = 40u8;
    render_vfx_bob();
    if G_LOG[0] != 4u8 || G_LOG[1] != 8u8 || G_LOG[2] != 43u8 || G_LOG[3] != 1u8 {
        return 2u8;
    }
    G_RET_SUM = 0u16;
    render_reticles();
    // loop 1: i=0..4, kind=1 -> sum(i+kind) = (1+2+3+4) = 10
    // loop 2: j=0..3, kind=2 -> (2+3+4) = 9
    // loop 3: k=0..2, kind=3 -> (3+4) = 7
    // loop 4: m=0..4, kind=4 -> (4+5+6+7) = 22
    // total = 48
    if G_RET_SUM != 48u16 {
        return 3u8;
    }
    0u8
}
"#;
    let mut prog = aun_front::compile_str(0, src).expect("front #574");
    prog.opt_goal = aun_ir::OptGoal::Size;
    let out =
        aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::default()).expect("z80 #574");

    let extract = |name: &str| -> String {
        let header = format!("{name}:");
        let prefix = format!("{name}_");
        out.asm_listing
            .lines()
            .skip_while(|l| l.trim() != header)
            .skip(1)
            .take_while(|l| {
                let t = l.trim();
                !t.ends_with(':') || t.starts_with(&prefix)
            })
            .collect::<Vec<_>>()
            .join("\n")
    };

    let vfx_body = extract("render_vfx_bob");
    assert!(
        !vfx_body.contains("ld (__aun_ram"),
        "issue #574: call-free short-lived sy across 2-block diamond must not spill to __aun_ram:\n{vfx_body}"
    );

    let ret_body = extract("render_reticles");
    assert!(
        !ret_body.contains("__aun_ram"),
        "issue #574: 4 disjoint loops calling extern with C param must keep IV in reg + push/pop bc, not __aun_ram:\n{ret_body}"
    );
    assert!(
        ret_body.contains("push bc") && ret_body.contains("pop bc"),
        "issue #574: expected push bc / pop bc for loop IV across extern call:\n{ret_body}"
    );

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    // Stub @ 0x4000: store A, D, E, C into 0xE000..0xE003 and clobber B, C, D, E, HL.
    let stub_mask: [u8; 25] = [
        0x32, 0x00, 0xE0, // ld (0xE000), a
        0x7A, // ld a, d
        0x32, 0x01, 0xE0, // ld (0xE001), a
        0x7B, // ld a, e
        0x32, 0x02, 0xE0, // ld (0xE002), a
        0x79, // ld a, c
        0x32, 0x03, 0xE0, // ld (0xE003), a
        0x01, 0xAA, 0xBB, // ld bc, 0xBBAA (clobber!)
        0x11, 0xCC, 0xDD, // ld de, 0xDDCC (clobber!)
        0x21, 0xEE, 0xFF, // ld hl, 0xFFEE (clobber!)
        0xC9, // ret
    ];
    cpu.ram[0x4000..0x4000 + stub_mask.len()].copy_from_slice(&stub_mask);

    // Stub @ 0x4020: G_RET_SUM (0xE010) += (A + C); clobber A, BC, DE, HL.
    let stub_ret: [u8; 22] = [
        0x81, // add a, c
        0x5F, // ld e, a
        0x16, 0x00, // ld d, 0
        0x2A, 0x10, 0xE0, // ld hl, (0xE010)
        0x19, // add hl, de
        0x22, 0x10, 0xE0, // ld (0xE010), hl
        0x01, 0x55, 0x66, // ld bc, 0x6655 (clobber!)
        0x11, 0x77, 0x88, // ld de, 0x8877 (clobber!)
        0x21, 0x99, 0xAA, // ld hl, 0xAA99 (clobber!)
        0x3E, 0xEE, // ld a, 0xEE
    ];
    cpu.ram[0x4020..0x4020 + stub_ret.len()].copy_from_slice(&stub_ret);
    cpu.ram[0x4020 + stub_ret.len()] = 0xC9; // ret

    cpu.call(&mut hal, out.symbols["main"], 0, 200_000);
    assert_eq!(
        cpu.a,
        0,
        "issue #574 Z80 runtime failed at check {} (G_RET_SUM={}):\nvfx:\n{vfx_body}\nret:\n{ret_body}",
        cpu.a,
        u16::from_le_bytes([cpu.ram[0xE010], cpu.ram[0xE011]])
    );
}

#[test]
fn z80_e2e_issue577_shares_base_addr_across_offset_array_accesses() {
    let src = r#"
const LNT_INFO: [u8; 32] = [
    10u8, 20u8, 30u8, 0u8,
    11u8, 21u8, 31u8, 0u8,
    12u8, 22u8, 32u8, 0u8,
    13u8, 23u8, 33u8, 0u8,
    14u8, 24u8, 34u8, 0u8,
    15u8, 25u8, 35u8, 0u8,
    16u8, 26u8, 36u8, 0u8,
    17u8, 27u8, 37u8, 0u8,
];

static mut G_SUM: u8 = 0u8;

#[inline(never)]
pub fn read_lnt_triple(idx: u8) -> u8 {
    let base: u8 = idx << 2u8;
    let f2: u8 = LNT_INFO[base +% 2u8];
    let f0: u8 = LNT_INFO[base];
    let f1: u8 = LNT_INFO[base +% 1u8];
    f2 -% f0 +% f1
}

#[inline(never)]
pub fn sum_stole_segs(off: u8) -> u8 {
    let a: u8 = LNT_INFO[off];
    let b: u8 = LNT_INFO[off +% 1u8];
    let c: u8 = LNT_INFO[off +% 2u8];
    G_SUM = a +% b +% c;
    G_SUM
}

pub fn main() -> u8 {
    // idx=0: 30 - 10 + 20 = 40
    if read_lnt_triple(0u8) != 40u8 { return 1u8; }
    // idx=3: 33 - 13 + 23 = 43
    if read_lnt_triple(3u8) != 43u8 { return 2u8; }
    // idx=7: 37 - 17 + 27 = 47
    if read_lnt_triple(7u8) != 47u8 { return 3u8; }
    if sum_stole_segs(4u8) != 63u8 { return 4u8; }
    if sum_stole_segs(8u8) != 66u8 { return 5u8; }
    0u8
}
"#;
    let mut prog = aun_front::compile_str(0, src).expect("front #577");
    for goal in [aun_ir::OptGoal::Speed, aun_ir::OptGoal::Size] {
        prog.opt_goal = goal;
        let opts = CompileOptions {
            check_bounds: false,
            ..CompileOptions::default()
        };
        let out = aun_z80::compile_z80_with_options(&prog, &[], opts).expect("z80 #577");

        let extract = |name: &str| -> String {
            let header = format!("{name}:");
            let prefix = format!("{name}_");
            out.asm_listing
                .lines()
                .skip_while(|l| l.trim() != header)
                .skip(1)
                .take_while(|l| {
                    let t = l.trim();
                    !t.ends_with(':') || t.starts_with(&prefix)
                })
                .collect::<Vec<_>>()
                .join("\n")
        };

        let lnt_body = extract("read_lnt_triple");
        let seg_body = extract("sum_stole_segs");
        // Both functions must share one base address into IX (and under Size the outliner may
        // even share the base computation between the two functions, leaving 0 inline refs).
        assert!(
            lnt_body.contains("(ix + 2)") && lnt_body.contains("(ix + 1)"),
            "issue #577 ({goal:?}): read_lnt_triple should use indexed displacements on shared base:\n{lnt_body}"
        );
        assert!(
            lnt_body.matches("LNT_INFO").count() <= 1,
            "issue #577 ({goal:?}): read_lnt_triple must compute &LNT_INFO[base] at most once:\n{lnt_body}"
        );
        assert!(
            seg_body.matches("LNT_INFO").count() <= 1,
            "issue #577 ({goal:?}): sum_stole_segs must compute &LNT_INFO[off] at most once:\n{seg_body}"
        );
        let total_lnt_refs = out
            .asm_listing
            .lines()
            .filter(|l| l.contains("LNT_INFO") && !l.trim().ends_with(':'))
            .count();
        assert!(
            total_lnt_refs <= 2,
            "issue #577 ({goal:?}): expected <= 2 LNT_INFO address loads total (was 6), got {total_lnt_refs}:\n{}",
            out.asm_listing
        );

        let mut cpu = Z80::new();
        let mut hal = MockHal::default();
        cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
            .copy_from_slice(&out.resident_bin);
        cpu.call(&mut hal, out.symbols["main"], 0, 100_000);
        assert_eq!(
            cpu.a, 0,
            "issue #577 ({goal:?}) Z80 runtime failed at check {}:\nlnt:\n{lnt_body}\nseg:\n{seg_body}",
            cpu.a
        );
    }
}

#[test]
fn z80_e2e_issue581_loop_iv_in_reg_across_extern_call_reg_args() {
    // Reproduces `render_reticles` (#581):
    // 1. Disjoint loops passing `i` in BOTH `A` and `C` to an `extern "asm"` call taking all
    //    five 8-bit registers `A, B, C, D, E`.
    // 2. A loop passing `i` ONLY in `A` while `B, C, D, E` take constants.
    // Neither loop should spill `i` to `__aun_ram`.
    let src = r#"
extern "asm" {
    fn _update_reticle_slot(
        slot: u8 in A,
        show: u8 in B,
        tidx: u8 in C,
        clr0: u8 in D,
        clr1: u8 in E,
    );
}

static mut G_LOG_SUM: u16 = 0;

#[inline(never)]
pub fn render_reticles(mode: u8) {
    if mode == 0u8 {
        for i in 0u8..5u8 {
            _update_reticle_slot(i, 0u8, i, 4u8, 4u8);
        }
    } else {
        for j in 0u8..4u8 {
            _update_reticle_slot(j, 1u8, 2u8, 4u8, 4u8);
        }
    }
}

pub fn main() -> u8 {
    G_LOG_SUM = 0u16;
    render_reticles(0u8);
    // sum_{i=0..5} (i + 0 + i*2 + 4 + 4) = sum (3*i + 8) = 3*10 + 40 = 70
    if G_LOG_SUM != 70u16 {
        return 1u8;
    }
    G_LOG_SUM = 0u16;
    render_reticles(1u8);
    // sum_{j=0..4} (j + 1 + 2*2 + 4 + 4) = sum (j + 13) = 6 + 52 = 58
    if G_LOG_SUM != 58u16 {
        return 2u8;
    }
    return 0u8;
}
"#;
    let ext_asm = r#"
_update_reticle_slot:
    ; Accumulate A + B + 2*C + D + E into G_LOG_SUM, and clobber B, C, D, E to verify caller-save!
    add a, b
    add a, c
    add a, c
    add a, d
    add a, e
    ld hl, (G_LOG_SUM)
    ld e, a
    ld d, 0x00
    add hl, de
    ld (G_LOG_SUM), hl
    ld bc, 0xA55A
    ld de, 0x5AA5
    ret
"#;
    for goal in [aun_ir::OptGoal::Size, aun_ir::OptGoal::Speed] {
        let mut prog = aun_front::compile_str(0, src).expect("front #581");
        prog.opt_goal = goal;
        aun_ir::opt::optimize_program_with_config(&mut prog, &aun_ir::opt::OptConfig::z80());
        let out = aun_z80::compile_z80_with_options(
            &prog,
            &[ext_asm],
            aun_z80::CompileOptions::default(),
        )
        .expect("z80 #581");
        let body: String = out
            .asm_listing
            .lines()
            .skip_while(|l| l.trim() != "render_reticles:")
            .skip(1)
            .take_while(|l| {
                let t = l.trim();
                !t.ends_with(':') || t.starts_with("render_reticles_")
            })
            .collect::<Vec<_>>()
            .join("\n");
        let ram_ops = body.lines().filter(|l| l.contains("__aun_ram")).count();
        assert_eq!(
            ram_ops, 0,
            "issue #581 ({goal:?}): expected 0 __aun_ram spill ops in render_reticles, got {ram_ops}:\n{body}"
        );
        let mut cpu = Z80::new();
        let mut hal = MockHal::default();
        cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
            .copy_from_slice(&out.resident_bin);
        cpu.call(&mut hal, out.symbols["main"], 0, 100_000);
        assert_eq!(
            cpu.a, 0,
            "issue #581 ({goal:?}) Z80 runtime failed at check {}:\n{body}",
            cpu.a
        );
    }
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
