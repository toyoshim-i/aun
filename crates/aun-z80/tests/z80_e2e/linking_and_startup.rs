//! Linked assembly, exported symbols, entry point and startup code.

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
fn issue828_no_startup_pins_entry_at_code_origin_without_stub() {
    let src = r#"
volatile static mut OUT_BYTE: u8 @ 0xD000;

#[entry]
pub fn boot_ipl() -> u8 {
    OUT_BYTE = 0x5Au8;
    0x5Au8
}
"#;
    let prog = aun_front::compile_str(0, src).expect("front #828 no_startup");
    let out = aun_z80::compile_z80_with_options(
        &prog,
        &[],
        CompileOptions {
            code_origin: 0xC000,
            ram_base: 0xD000,
            no_startup: true,
            ..CompileOptions::release()
        },
    )
    .expect("z80 #828 no_startup");

    assert!(!out.symbols.contains_key("__aun_start"));
    assert!(!out.symbols.contains_key("__aun_startup_init"));
    assert_eq!(out.symbols["boot_ipl"], 0xC000);
    assert!(
        out.resident_bin.len() <= 256,
        "expected boot sector <= 256B, got {}B",
        out.resident_bin.len()
    );

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[0xC000..0xC000 + out.resident_bin.len()].copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, 0xC000, 0, 50_000);
    assert_eq!(cpu.a, 0x5Au8);
    assert_eq!(cpu.ram[0xD000], 0x5Au8);
}

#[test]
fn issue831_startup_di_sp_bss_zero_fill_and_target_hook_dce_roots() {
    let src = r#"
target pc88sr : z80 {
    space MainRam @ 0x0100..0xBFFF;
    stack MainStack @ 0xBF80..0xBFFF;
    bank_group High64K @ 0xC000..0xFFFF {
        bank HighMainRam @ 0xC000..0xFFFF;
        bank VramB @ 0xC000..0xFFFF requires di;
        default HighMainRam;
        switch(to) {
            HighMainRam => { io_out(0x32, _g_p32_base); }
            VramB => { io_out(0x5C, 0x00); }
        }
    }
    interrupt_controller IrqCtrl {
        vector_table @ 0x0200, count = 8;
        rearm => { io_out(0xE4, _g_irq_level); }
        source Vrtc @ im2(2);
    }
}

// Referenced ONLY by target bank_group/interrupt_controller hooks — must survive DCE (#831).
static mut _g_p32_base: u8 = 0x10u8;
static mut _g_irq_level: u8 = 0x08u8;
static mut BSS_BUF: [u8; 4] = [0u8; 4];

#[interrupt(Vrtc)]
pub fn on_vrtc() {}

pub fn main() -> u8 {
    BSS_BUF[0] +% BSS_BUF[3]
}
"#;
    let prog = aun_front::compile_str(0, src).expect("front #831");
    let out = aun_z80::compile_z80_with_options(
        &prog,
        &[],
        CompileOptions {
            code_origin: 0x0100,
            ram_base: 0x8000,
            ..CompileOptions::release()
        },
    )
    .expect("z80 #831");

    // 1. Target-hook globals survived whole-program DCE.
    assert!(out.symbols.contains_key("_g_p32_base"));
    assert!(out.symbols.contains_key("_g_irq_level"));

    // 2. __aun_start emits `di` and `ld sp, 0xC000`.
    let start_asm = out
        .asm_listing
        .split("__aun_start:\n")
        .nth(1)
        .unwrap()
        .split("\n\n")
        .next()
        .unwrap();
    assert!(
        start_asm.contains("di") && start_asm.contains("ld sp, 0xC000"),
        "expected di + ld sp, 0xC000 in __aun_start:\n{start_asm}"
    );

    // 3. __aun_startup_init zeroes BSS even when RAM is pre-dirtied (warm boot).
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    let bss_addr = out.symbols["BSS_BUF"] as usize;
    cpu.ram[bss_addr] = 0xDE;
    cpu.ram[bss_addr + 1] = 0xAD;
    cpu.ram[bss_addr + 2] = 0xBE;
    cpu.ram[bss_addr + 3] = 0xEF;
    cpu.call(&mut hal, out.symbols["__aun_start"], 0, 100_000);
    assert_eq!(cpu.a, 0x00, "BSS should be zeroed by __aun_startup_init");
    assert_eq!(&cpu.ram[bss_addr..bss_addr + 4], &[0, 0, 0, 0]);
}

#[test]
fn z80_e2e_issue159_cross_unit_extern_static_exports_global_in_sdasz80() {
    let owner_src = r#"
        target Demo : z80 {
            space MainRam @ 0xC000..0xFFFF;
            space HighMainRam @ 0xC600..0xCFFF;
        }
        #[export_asm_layout]
        #[space(HighMainRam)]
        static mut STAGE_TEXT_BUF: [u8; 16];
        pub static mut PUB_RAM: u8 = 0u8;
        pub const PUB_LUT: [u8; 4] = [10u8, 20u8, 30u8, 40u8];

        pub fn owner_init() {
            STAGE_TEXT_BUF[0] = 1u8;
        }
    "#;
    let owner_prog = aun_front::compile_str(0, owner_src).expect("owner front");
    let (owner_sdas, owner_ram, _) =
        aun_z80::compile_z80_sdasz80("owner", &owner_prog, CompileOptions::release())
            .expect("owner sdasz80");

    assert!(
        owner_sdas.contains(".globl  STAGE_TEXT_BUF"),
        "owner must export .globl STAGE_TEXT_BUF:\n{owner_sdas}"
    );
    assert!(
        owner_sdas.contains("STAGE_TEXT_BUF == 0xC600"),
        "owner must emit global equate STAGE_TEXT_BUF == 0xC600:\n{owner_sdas}"
    );
    assert!(
        !owner_sdas.contains("STAGE_TEXT_BUF = 0xC600"),
        "owner must not emit conflicting local equate STAGE_TEXT_BUF = 0xC600:\n{owner_sdas}"
    );
    assert!(
        owner_sdas.contains(".globl  PUB_RAM")
            && owner_sdas.contains("PUB_RAM == __aun_ram + 0x0000"),
        "owner must export relocatable pub static PUB_RAM:\n{owner_sdas}"
    );
    assert!(
        owner_ram >= 1,
        "unreferenced pub static in _DATA must stay live (owner_ram={owner_ram})"
    );
    assert!(
        owner_sdas.contains(".globl  PUB_LUT") && owner_sdas.contains("\nPUB_LUT::\n"),
        "owner must export pub const ROM table PUB_LUT:\n{owner_sdas}"
    );

    let consumer_src = r#"
        target Demo : z80 {
            space MainRam @ 0xC000..0xFFFF;
            space HighMainRam @ 0xC600..0xCFFF;
        }
        extern {
            #[space(HighMainRam)]
        static mut STAGE_TEXT_BUF: [u8; 16];
            static mut PUB_RAM: u8;
            const PUB_LUT: [u8; 4];
        }

        pub fn consumer_step(i: u8) -> u8 {
            if i < 16u8 {
                STAGE_TEXT_BUF[i as u16] = PUB_RAM;
            }
            PUB_LUT[(i & 3u8) as u16]
        }
    "#;
    let consumer_prog = aun_front::compile_str(0, consumer_src).expect("consumer front");
    let (consumer_sdas, _, _) =
        aun_z80::compile_z80_sdasz80("consumer", &consumer_prog, CompileOptions::release())
            .expect("consumer sdasz80");

    for sym in ["STAGE_TEXT_BUF", "PUB_RAM", "PUB_LUT"] {
        assert!(
            consumer_sdas.contains(&format!(".globl  {sym}")),
            "consumer must import .globl {sym}:\n{consumer_sdas}"
        );
    }
    assert!(
        consumer_sdas.contains("STAGE_TEXT_BUF"),
        "consumer must reference STAGE_TEXT_BUF:\n{consumer_sdas}"
    );
}

#[test]
fn z80_e2e_issue171_entry_attr_pins_function_at_code_origin() {
    let src = r#"
        #[inline(never)]
        fn helper_above(x: u8) -> u8 {
            x +% 10u8
        }

        #[entry]
        pub fn scene_entry(x: u8) -> u8 {
            helper_above(x) +% 2u8
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front");
    let out = aun_z80::compile_z80_with_options(
        &prog,
        &[],
        CompileOptions {
            code_origin: 0xC000,
            ram_base: 0xD000,
            ..CompileOptions::release()
        },
    )
    .expect("compile_z80");
    assert_eq!(
        out.symbols.get("scene_entry").copied(),
        Some(0xC000),
        "#[entry] must pin scene_entry at code_origin 0xC000:\n{}",
        out.asm_listing
    );
    assert_ne!(
        out.symbols.get("helper_above").copied(),
        Some(0xC000),
        "helper_above must not displace scene_entry at 0xC000"
    );

    // Execute starting directly at 0xC000 with A = 5 -> expects A = 17.
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[0xC000..0xC000 + out.resident_bin.len()].copy_from_slice(&out.resident_bin);
    cpu.sp = 0xEFFF;
    cpu.write8(0xFFFF, 0x76);
    cpu.push16(0xFFFF);
    cpu.a = 5;
    cpu.pc = 0xC000;
    cpu.halted = false;
    while !cpu.halted {
        assert!(cpu.steps < 10_000);
        cpu.step(&mut hal);
    }
    assert_eq!(cpu.a, 17);
}

#[test]
fn z80_e2e_issue174_pub_crate_fn_and_static_not_exported_in_sdasz80() {
    let src = r#"
        #[inline]
        pub(crate) fn disk_toc_valid(x: u8) -> bool {
            x == 0x42u8
        }
        pub(crate) static mut INTERNAL_STATE: u8 = 0u8;

        pub fn unit_entry(x: u8) -> u8 {
            if disk_toc_valid(x) {
                INTERNAL_STATE = 1u8;
                1u8
            } else {
                0u8
            }
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front");
    let (sdas, _, _) =
        aun_z80::compile_z80_sdasz80("unit_a", &prog, CompileOptions::release()).expect("sdasz80");
    assert!(
        sdas.contains(".globl  _unit_entry"),
        "pub fn must still be exported:\n{sdas}"
    );
    assert!(
        !sdas.contains("_disk_toc_valid") && !sdas.contains(".globl  disk_toc_valid"),
        "pub(crate) fn must not export a linker symbol:\n{sdas}"
    );
    assert!(
        !sdas.contains(".globl  INTERNAL_STATE"),
        "pub(crate) static must not export a linker symbol:\n{sdas}"
    );
}
