use super::*;

#[test]
fn z80_e2e_aun_mdxnt_driver_matches_mock_and_hand_asm() {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let repo_root = manifest_dir.join("..").join("..");
    let aun_src_path = repo_root.join("bench/suite/mdxnt_drv.aun");
    let hand_rel_path = repo_root.join("bench/mdxnt/build/mdxnt_drv_z80.rel");

    let aun_src = fs::read_to_string(&aun_src_path)
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", aun_src_path.display()));
    let prog = aun_front::compile_str(0, &aun_src)
        .unwrap_or_else(|errs| panic!("aun_front compile failed: {errs:?}"));

    let (sdas, ram_bytes, max_stack) = compile_z80_sdasz80(
        "mdxnt_drv",
        &prog,
        CompileOptions {
            ram_base: 0xC000,
            ..CompileOptions::release()
        },
    )
    .expect("compile_z80_sdasz80 failed");

    let tmp = TempDirGuard::new("mdxnt");
    let hal_s = tmp.path.join("mock_hal.s");
    let hal_rel = tmp.path.join("mock_hal.rel");
    fs::write(&hal_s, MOCK_HAL_ASM).expect("write mock_hal.s");
    assemble_sdasz80(&hal_s, &hal_rel);

    // 1. Freshly compiled Aun Z80 machine code
    let aun_s = tmp.path.join("mdxnt_drv_aun.s");
    let aun_rel = tmp.path.join("mdxnt_drv_aun.rel");
    fs::write(&aun_s, &sdas).expect("write mdxnt_drv_aun.s");
    assemble_sdasz80(&aun_s, &aun_rel);

    // Quality budgets from the pre-#80 baseline. Inlined aliases must not
    // shorten the existing static-element IX lifetime in ssg_restore_channel.
    let rel = fs::read_to_string(&aun_rel).expect("read assembled MDXNT object");
    let code_bytes = rel
        .lines()
        .find_map(|line| {
            let fields: Vec<_> = line.split_whitespace().collect();
            (fields.len() >= 4 && fields[..3] == ["A", "_CODE", "size"])
                .then(|| usize::from_str_radix(fields[3], 16).expect("CODE size"))
        })
        .expect("MDXNT CODE area");
    assert!(
        code_bytes <= 5342,
        "MDXNT CODE regression: {code_bytes} bytes"
    );
    assert!(ram_bytes <= 481, "MDXNT RAM regression: {ram_bytes} bytes");

    let aun_img = link_sdldz80(
        &tmp.path.join("aun_test"),
        &[hal_rel.as_path(), aun_rel.as_path()],
    );
    let mut aun_vm = DriverVm::from_image(aun_img);
    let aun_snap = run_both_scenarios(&mut aun_vm);

    assert!(
        aun_snap.total_cycles <= 90749,
        "MDXNT basic-path cycle regression: {}",
        aun_snap.total_cycles
    );

    eprintln!(
        "[z80_e2e] Aun mdxnt_drv: RAM={ram_bytes}B, max_stack={max_stack}B, total_cycles={}",
        aun_snap.total_cycles
    );

    // 2. Compare against hand-written Z80 ASM reference if present
    if hand_rel_path.exists() {
        let hand_img = link_sdldz80(
            &tmp.path.join("hand_test"),
            &[hal_rel.as_path(), hand_rel_path.as_path()],
        );
        let mut hand_vm = DriverVm::from_image(hand_img);
        let hand_snap = run_both_scenarios(&mut hand_vm);

        eprintln!(
            "[z80_e2e] Hand Z80 ASM mdxnt_drv_z80: total_cycles={}",
            hand_snap.total_cycles
        );

        assert_eq!(
            aun_snap.regs_after_fm, hand_snap.regs_after_fm,
            "FM final OPN register state differs between Aun and hand Z80 ASM"
        );
        assert_eq!(
            aun_snap.ticks_ssg_regs, hand_snap.ticks_ssg_regs,
            "Per-tick SSG OPN register snapshots differ between Aun and hand Z80 ASM"
        );
        assert_eq!(
            aun_snap.writes_fm, hand_snap.writes_fm,
            "FM OPN write sequence differs between Aun and hand Z80 ASM"
        );
        assert_eq!(
            aun_snap.writes_ssg, hand_snap.writes_ssg,
            "SSG OPN write sequence differs between Aun and hand Z80 ASM"
        );
    }
}

#[test]
fn z80_e2e_mem_write_fixed_addr_and_extern_statics() {
    let ext_asm = r#"
        .module ext_data
        .optsdcc -mz80 sdcccall(1)
        .area   _DATA
_EXT_U16::
        .ds     2
_EXT_STRUCT::
        .ds     4
        .area   _INITIALIZED
        .area   _INITIALIZER
        .area   _CODE
"#;

    let src = r#"
        struct CapsuleState {
            x: u8,
            y: u8,
            score: u16,
        }

        struct ExtPair {
            lo: u8,
            hi: u8,
            w: u16,
        }

        static mut G_STATE: CapsuleState @ 0xEC00;

        extern "asm" {
            static mut _EXT_U16: u16;
            static mut _EXT_STRUCT: ExtPair;
        }

        pub fn run_io_and_shared(tag: u8, tvram_word: u16) -> u16 {
            G_STATE.x = tag;
            G_STATE.y = unsafe { mem_read_u8(0xEC10) } +% 3u8;
            G_STATE.score = unsafe { mem_read_u16(0xEC12) } +% tvram_word;

            _EXT_U16 = _EXT_U16 +% 0x0102u16;
            _EXT_STRUCT.lo = G_STATE.x;
            _EXT_STRUCT.hi = G_STATE.y;
            _EXT_STRUCT.w = _EXT_U16;

            unsafe { mem_write_u8(0xF3C8, G_STATE.y) };
            unsafe { mem_write_u16(0xF3CA, G_STATE.score) };

            G_STATE.score
        }
    "#;

    let prog = aun_front::compile_str(0, src).expect("aun_front compile should succeed");
    let layout = aun_z80::uchiguri::allocate_uchiguri(&prog, 0xC000).expect("layout succeeds");
    assert_eq!(
        layout.overlay_base, layout.ram_base,
        "fixed-address and extern statics must consume 0B of __aun_ram globals"
    );
    let (sdas, _ram_bytes, _max_stack) = compile_z80_sdasz80(
        "io_shared",
        &prog,
        CompileOptions {
            ram_base: 0xC000,
            ..CompileOptions::release()
        },
    )
    .expect("compile_z80_sdasz80 should succeed");

    // Emitted instructions access 0xEC00 / _EXT_* directly without touching __aun_ram
    assert!(
        !sdas.contains("(__aun_ram"),
        "expected no instruction references to __aun_ram:\n{sdas}"
    );
    assert!(sdas.contains(".globl  _EXT_U16"));
    assert!(sdas.contains(".globl  _EXT_STRUCT"));

    let tmp = TempDirGuard::new("issue2_sdas");
    let ext_s = tmp.path.join("ext_data.s");
    let ext_rel = tmp.path.join("ext_data.rel");
    fs::write(&ext_s, ext_asm).unwrap();
    assemble_sdasz80(&ext_s, &ext_rel);

    let aun_s = tmp.path.join("io_shared.s");
    let aun_rel = tmp.path.join("io_shared.rel");
    fs::write(&aun_s, &sdas).unwrap();
    assemble_sdasz80(&aun_s, &aun_rel);

    let img = link_sdldz80(
        &tmp.path.join("issue2_img"),
        &[ext_rel.as_path(), aun_rel.as_path()],
    );

    let mut vm = DriverVm::from_image(img);
    let ext_u16_addr = vm.sym("_EXT_U16");
    let ext_struct_addr = vm.sym("_EXT_STRUCT");
    let fn_addr = vm.sym("_run_io_and_shared");

    // Seed input memory & extern global before calling
    vm.cpu.write8(0xEC10, 0x20);
    vm.cpu.write16(0xEC12, 0x1000);
    vm.cpu.write16(ext_u16_addr, 0x0304);

    // Call `run_io_and_shared(0x7A, 0x0055)` under sdcccall(1): A = u8, DE = u16
    vm.cpu.sp = 0xF000;
    vm.cpu.write8(0xFFFF, 0x76);
    vm.cpu.push16(0xFFFF);
    vm.cpu.a = 0x7A;
    vm.cpu.set_de(0x0055);
    vm.cpu.pc = fn_addr;
    vm.cpu.halted = false;
    while !vm.cpu.halted {
        assert!(vm.cpu.steps < 1_000_000);
        vm.cpu.step(&mut vm.hal);
    }
    assert_eq!(vm.cpu.sp, 0xF000);
    // 16-bit sdcccall(1) return in DE
    assert_eq!(vm.cpu.de(), 0x1055);

    // Verify fixed-address struct @ 0xEC00
    assert_eq!(vm.cpu.read8(0xEC00), 0x7A);
    assert_eq!(vm.cpu.read8(0xEC01), 0x23);
    assert_eq!(vm.cpu.read16(0xEC02), 0x1055);

    // Verify mem_write_u8 / mem_write_u16 targets (TVRAM 0xF3C8 / 0xF3CA)
    assert_eq!(vm.cpu.read8(0xF3C8), 0x23);
    assert_eq!(vm.cpu.read16(0xF3CA), 0x1055);

    // Verify extern "asm" statics (_EXT_U16 and _EXT_STRUCT)
    assert_eq!(vm.cpu.read16(ext_u16_addr), 0x0406);
    assert_eq!(vm.cpu.read8(ext_struct_addr), 0x7A);
    assert_eq!(vm.cpu.read8(ext_struct_addr + 1), 0x23);
    assert_eq!(vm.cpu.read16(ext_struct_addr + 2), 0x0406);
}

#[test]
fn z80_e2e_bin_links_external_sdasz80_files() {
    let ext_s1 = r#"
        .module ext_data_and_math
        .optsdcc -mz80 sdcccall(1)
        .area   _DATA
_EXT_STATE::
        .ds     1
        .area   _CODE
        .globl  _ext_step
_ext_step::
        ld      hl, #_EXT_STATE
        add     a, (hl)
1$:
        inc     a
        dec     l
        jr      z, 1$
        ld      (_EXT_STATE), a
        ret
"#;
    let ext_s2 = r#"
        .module ext_helper2
        .area   _CODE
        .globl  _ext_double_de
_ext_double_de::
        ex      de, hl
        add     hl, hl
        ex      de, hl
        ret
"#;
    let aun_src = r#"
        extern "asm" {
            static mut _EXT_STATE: u8;
            fn _ext_step(delta: u8 in a) -> u8 in a clobbers(A, H, L, F);
            fn _ext_double_de(val: u16 in de) -> u16 in de clobbers(D, E, H, L, F);
        }

        pub fn main_bin_link(x: u8) -> u16 {
            _EXT_STATE = 10u8;
            let a = _ext_step(x);
            let b = _ext_step(2u8);
            _ext_double_de(((a as u16) +% (b as u16)) +% (_EXT_STATE as u16))
        }
"#;
    let prog = aun_front::compile_str(0, aun_src).expect("front compile");
    let out = aun_z80::compile_z80_with_options(
        &prog,
        &[ext_s1, ext_s2],
        CompileOptions {
            code_origin: 0x0100,
            ram_base: 0xC000,
            ..CompileOptions::release()
        },
    )
    .expect("compile_z80_with_options should link external .s files");

    let ext_state_addr = *out.symbols.get("_EXT_STATE").expect("_EXT_STATE symbol");
    assert!(ext_state_addr >= out.ram_base);
    assert!(out.ram_end > ext_state_addr);
    assert!(out.symbols.contains_key("_ext_step"));
    assert!(out.symbols.contains_key("_ext_double_de"));
    assert!(out.fn_tstates.contains_key("_ext_step"));

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    let fn_addr = *out.symbols.get("main_bin_link").expect("main_bin_link sym");

    cpu.sp = 0xF000;
    cpu.write8(0xFFFF, 0x76);
    cpu.push16(0xFFFF);
    cpu.a = 5;
    cpu.pc = fn_addr;
    cpu.halted = false;
    while !cpu.halted {
        assert!(cpu.steps < 100_000, "Z80 step timeout");
        cpu.step(&mut hal);
    }
    assert_eq!(cpu.sp, 0xF000);
    // _EXT_STATE=10 -> _ext_step(5)=10+5+1=16 -> _EXT_STATE=16 -> _ext_step(2)=16+2+1=19 -> _EXT_STATE=19
    // (16 + 19 + 19) * 2 = 108
    assert_eq!(cpu.read8(ext_state_addr), 19);
    assert_eq!(cpu.hl(), 108);
}

#[test]
fn z80_e2e_sdcccall1_u16_u8_and_extern_callback_uchiguri() {
    let ext_c = r#"
#include <stdint.h>
typedef struct {
    uint16_t score;
    uint8_t fever;
} GameState;

extern uint16_t add_fever(GameState *gs, uint8_t amt);

uint16_t c_call_add_fever(GameState *gs, uint8_t amt) {
    return add_fever(gs, amt) + add_fever(gs, 3);
}
"#;
    let ext_asm = r#"
        .module issue14_ext
        .optsdcc -mz80 sdcccall(1)
        .area   _DATA
_G_ASM_GS::
        .ds     3
        .area   _CODE
        .globl  _add_fever
        .globl  _asm_call_u16_u8
        .globl  _asm_step_with_cb
_asm_call_u16_u8::
        ld      hl, #_G_ASM_GS
        ld      (hl), #0x0A
        inc     hl
        ld      (hl), #0x00
        inc     hl
        ld      (hl), #0x01
        ld      a, #2
        push    af
        inc     sp
        ld      hl, #_G_ASM_GS
        call    _add_fever
        ret
_asm_step_with_cb::
        ; Call back into Aun `pub fn add_fever(gs, amt)` while caller `main_with_cb` has live locals!
        push    af
        inc     sp
        call    _add_fever
        ret
"#;
    let aun_src = r#"
        struct GameState {
            score: u16,
            fever: u8,
        }

        extern "asm" {
            static mut _G_ASM_GS: GameState;
            fn _asm_step_with_cb(gs: &mut GameState in hl, amt: u8 in a) -> u16 in de
                clobbers(AF, BC, DE, HL);
        }

        pub fn add_fever(gs: &mut GameState, amt: u8) -> u16 {
            let mut bonus: u16 = (amt as u16) *% 10u16;
            let mut next_f: u8 = gs.fever +% amt;
            let mut extra: u16 = (next_f as u16) +% bonus;
            gs.fever = next_f;
            gs.score = gs.score +% extra;
            gs.score
        }

        pub fn main_with_cb(amt: u8) -> u16 {
            let mut gs = GameState { score: 100u16, fever: 4u8 };
            let mut saved_a: u16 = (amt as u16) +% 11u16;
            let mut saved_b: u16 = saved_a *% 3u16;
            let mut saved_c: u16 = saved_b +% 7u16;
            let ret_cb = _asm_step_with_cb(&mut gs, amt);
            // If Uchiguri overlapped `main_with_cb` and `add_fever`, saved_a/b/c or gs would corrupt!
            ret_cb +% saved_a +% saved_b +% saved_c +% (gs.fever as u16)
        }
"#;
    let prog = aun_front::compile_str(0, aun_src).expect("Issue #14 front compile");
    let (sdas, _ram_bytes, _max_stack) = compile_z80_sdasz80(
        "issue14_e2e",
        &prog,
        CompileOptions {
            ram_base: 0xC000,
            ..CompileOptions::release()
        },
    )
    .expect("compile_z80_sdasz80 should succeed");

    let tmp = TempDirGuard::new("aun_e2e_issue14");
    let c_path = tmp.path.join("ext14.c");
    let c_rel = tmp.path.join("ext14.rel");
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

    let ext_s = tmp.path.join("ext14_asm.s");
    let ext_rel = tmp.path.join("ext14_asm.rel");
    fs::write(&ext_s, ext_asm).unwrap();
    assemble_sdasz80(&ext_s, &ext_rel);

    let aun_s = tmp.path.join("issue14_e2e.s");
    let aun_rel = tmp.path.join("issue14_e2e.rel");
    fs::write(&aun_s, &sdas).unwrap();
    assemble_sdasz80(&aun_s, &aun_rel);

    let img = link_sdldz80(
        &tmp.path.join("issue14_img"),
        &[c_rel.as_path(), ext_rel.as_path(), aun_rel.as_path()],
    );
    let mut vm = DriverVm::from_image(img);

    // 1. Hand-written Z80 asm calling `_add_fever` with `--sdcccall 1` `(HL, stack 1B)`
    let asm_caller = vm.sym("_asm_call_u16_u8");
    vm.cpu.sp = 0xF000;
    vm.cpu.write8(0xFFFF, 0x76);
    vm.cpu.push16(0xFFFF);
    vm.cpu.pc = asm_caller;
    vm.cpu.halted = false;
    while !vm.cpu.halted {
        assert!(vm.cpu.steps < 100_000);
        vm.cpu.step(&mut vm.hal);
    }
    assert_eq!(vm.cpu.sp, 0xF000, "callee must clean 1-byte stack arg");
    // score=10, fever=1, amt=2 -> next_f=3, bonus=20, extra=23 -> score=33
    assert_eq!(vm.cpu.de(), 33);

    // 2. SDCC C calling `_add_fever(&gs, 5)` then `_add_fever(&gs, 3)`
    let gs_addr = vm.sym("_G_ASM_GS");
    vm.cpu.write16(gs_addr, 100);
    vm.cpu.write8(gs_addr + 2, 1);
    let c_caller = vm.sym("_c_call_add_fever");
    vm.cpu.sp = 0xF000;
    vm.cpu.sp = vm.cpu.sp.wrapping_sub(1);
    vm.cpu.write8(vm.cpu.sp, 5);
    vm.cpu.write8(0xFFFF, 0x76);
    vm.cpu.push16(0xFFFF);
    vm.cpu.set_hl(gs_addr);
    vm.cpu.pc = c_caller;
    vm.cpu.halted = false;
    while !vm.cpu.halted {
        assert!(vm.cpu.steps < 100_000);
        vm.cpu.step(&mut vm.hal);
    }
    // call1(5): next_f=6, bonus=50, extra=56 -> score=156
    // call2(3): next_f=9, bonus=30, extra=39 -> score=195
    // total = 156 + 195 = 351
    assert_eq!(vm.cpu.de(), 351);
    assert_eq!(vm.cpu.read16(gs_addr), 195);
    assert_eq!(vm.cpu.read8(gs_addr + 2), 9);

    // 3. `main_with_cb(2)` calls extern `_asm_step_with_cb` which calls back into `add_fever`
    let main_cb = vm.sym("_main_with_cb");
    vm.cpu.sp = 0xF000;
    vm.cpu.write8(0xFFFF, 0x76);
    vm.cpu.push16(0xFFFF);
    vm.cpu.a = 2;
    vm.cpu.pc = main_cb;
    vm.cpu.halted = false;
    while !vm.cpu.halted {
        assert!(vm.cpu.steps < 100_000);
        vm.cpu.step(&mut vm.hal);
    }
    assert_eq!(vm.cpu.sp, 0xF000);
    // amt=2, gs={100,4}: cb -> next_f=6, bonus=20, extra=26 -> score=126
    // saved_a=13, saved_b=39, saved_c=46, gs.fever=6 -> 126+13+39+46+6 = 230
    assert_eq!(vm.cpu.de(), 230);
}

#[test]
fn z80_e2e_state_transition_writes_u32_and_array_payloads() {
    let aun_src = r#"
        extern "asm" {
            fn _log_u8(ch: u8 in A, v: u8 in C);
        }

        static mut OUT_SCORE: u32;

        machine Tracker {
            state A { seed: u32 };
            state B { score: u32, tag: [u8; 3] };
            transitions {
                A -> B;
            }
            on A {
                fn advance(&mut self) {
                    goto B {
                        score: self.seed +% 100000u32,
                        tag: [0x11u8, 0x22u8, 0x33u8],
                    };
                }
                fn report(&mut self) {}
            }
            on B {
                fn advance(&mut self) {}
                fn report(&mut self) {
                    OUT_SCORE = self.score;
                    _log_u8(0u8, self.tag[0]);
                    _log_u8(1u8, self.tag[1]);
                    _log_u8(2u8, self.tag[2]);
                }
            }
        }

        pub fn run_transition(seed_init: u32) -> u32 {
            let mut tr: Tracker = Tracker::new();
            tr.goto(A { seed: seed_init });
            tr.advance();
            tr.report();
            OUT_SCORE
        }
    "#;
    let ext_s = r#"
        .globl _log_u8
_log_u8:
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

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    let fn_addr = *out
        .symbols
        .get("run_transition")
        .expect("run_transition sym");

    // Pass u32 `0x0001_E240` (123456) in HLDE
    cpu.sp = 0xF000;
    cpu.write8(0xFFFF, 0x76);
    cpu.push16(0xFFFF);
    cpu.set_de(0xE240);
    cpu.set_hl(0x0001);
    cpu.pc = fn_addr;
    cpu.halted = false;
    while !cpu.halted {
        assert!(cpu.steps < 50_000, "Z80 step timeout");
        cpu.step(&mut hal);
    }
    assert_eq!(cpu.sp, 0xF000);
    let ret32 = ((cpu.hl() as u32) << 16) | (cpu.de() as u32);
    assert_eq!(ret32, 123_456 + 100_000);
    assert_eq!(hal.opn_writes, vec![(0, 0x11), (1, 0x22), (2, 0x33)]);
}

#[test]
fn z80_e2e_sdasz80_nonzero_static_mut_initializers() {
    let src = r#"
        static mut S_RNG: u16 = 0x5A3Cu16;
        static mut S_TAG: [u8; 4] = [b'A', b'U', b'N', 1u8];
        static mut S_ZERO: u16;

        pub fn step_rng() -> u16 {
            let cur: u16 = S_RNG;
            S_RNG = cur +% 0x0101u16;
            cur +% (S_TAG[3] as u16) +% S_ZERO
        }

        pub fn tag_sum() -> u16 {
            (S_TAG[0] as u16) +% (S_TAG[1] as u16) +% (S_TAG[2] as u16) +% (S_TAG[3] as u16)
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front compile");
    let (sdas, ram_bytes, _max_stack) = compile_z80_sdasz80(
        "nz_init",
        &prog,
        CompileOptions {
            ram_base: 0xC000,
            ..CompileOptions::release()
        },
    )
    .expect("compile_z80_sdasz80 failed");

    assert!(
        sdas.contains(".area _INITIALIZED"),
        "missing _INITIALIZED:\n{sdas}"
    );
    assert!(
        sdas.contains(".area _INITIALIZER"),
        "missing _INITIALIZER:\n{sdas}"
    );
    assert!(sdas.contains("__aun_init:"), "missing __aun_init:\n{sdas}");
    assert!(
        ram_bytes >= 6,
        "expected >= 6 initialized bytes, got {ram_bytes}"
    );

    let tmp = TempDirGuard::new("nz_init");
    let hal_s = tmp.path.join("mock_hal.s");
    let hal_rel = tmp.path.join("mock_hal.rel");
    fs::write(&hal_s, MOCK_HAL_ASM).expect("write mock_hal.s");
    assemble_sdasz80(&hal_s, &hal_rel);

    let asm_path = tmp.path.join("nz_init.s");
    let rel_path = tmp.path.join("nz_init.rel");
    fs::write(&asm_path, &sdas).expect("write nz_init.s");
    assemble_sdasz80(&asm_path, &rel_path);
    let img = link_sdldz80(
        &tmp.path.join("nz_init_img"),
        &[hal_rel.as_path(), rel_path.as_path()],
    );

    let mut vm = DriverVm::from_image(img);
    let call_u16 = |vm: &mut DriverVm, sym: &str| -> u16 {
        let addr = vm.sym(sym);
        vm.cpu.sp = 0xF000;
        vm.cpu.write8(0xFFFF, 0x76);
        vm.cpu.push16(0xFFFF);
        vm.cpu.pc = addr;
        vm.cpu.halted = false;
        while !vm.cpu.halted {
            assert!(vm.cpu.steps < 100_000, "Z80 step timeout");
            vm.cpu.step(&mut vm.hal);
        }
        vm.cpu.de()
    };

    assert_eq!(call_u16(&mut vm, "_tag_sum"), 65 + 85 + 78 + 1);
    assert_eq!(call_u16(&mut vm, "_step_rng"), 0x5A3D);
    assert_eq!(call_u16(&mut vm, "_step_rng"), 0x5B3E);
}

#[test]
fn z80_e2e_hsm_auto_uchiguri_overlays_and_loadop_swap() {
    let src = r#"
        target pc88sr : z80 {
            space MainRam   @ 0x0100..0x9FFF;
            stack MainStack @ 0x9E00..0x9FFF;

            bank_group HighWindow @ 0xC000..0xFFFF {
                bank HighMainRam @ 0xC000..0xEFFF;
                default HighMainRam;
            }

            on_swap(ops: &const [LoadOp]) => mock_swap(ops);
        }

        static mut SWAP_TOTAL_OPS: u8;
        static mut SWAP_CALLS: u8;
        static mut OP_LOG: [u8; 8];
        static mut TRACE: [u16; 8];
        static mut TRACE_LEN: u8;

        extern "asm" {
            // Copies `len` bytes from mock ROM/disk slot (0xA000 + blob_id * 0x0400) to `dst`.
            fn hal_copy_blob(blob_id: u8 in A, dst: u16 in DE) clobbers(AF, BC, DE, HL);
            fn hal_set_copy_len(len: u16 in HL) clobbers(HL);
        }

        #[overlay(App::InGame)]
        extern "asm" {
            fn ext_ingame_bonus() -> u8 in A clobbers(AF);
        }

        fn log_step(v: u16) {
            let idx: u8 = TRACE_LEN;
            TRACE[idx as u16] = v;
            TRACE_LEN = idx +% 1u8;
        }

        fn mock_swap(ops: &const [LoadOp]) {
            let c: u8 = SWAP_CALLS;
            SWAP_CALLS = c +% 1u8;
            let n: u16 = ops.len();
            let mut i: u16 = 0u16;
            while i < n {
                let op: LoadOp = ops[i];
                if op.space != SPACE_MainRam {
                    return;
                }
                let tot: u8 = SWAP_TOTAL_OPS;
                OP_LOG[tot as u16] = op.blob_id;
                SWAP_TOTAL_OPS = tot +% 1u8;
                hal_set_copy_len(op.size);
                hal_copy_blob(op.blob_id, op.dst);
                i = i +% 1u16;
            }
        }

        // Private sub-machine only called inside Stage1 -> auto-partitioned into Stage1 blob!
        machine BossAi {
            state Idle { ticks: u8 };
            state Attack { dmg: u8 };
            transitions {
                Idle -> Attack;
                Attack -> Idle;
            }
            on Idle {
                fn tick(&mut self) -> u8 {
                    let next: u8 = self.ticks +% 5u8;
                    goto Attack { dmg: next };
                    next
                }
            }
            on Attack {
                fn tick(&mut self) -> u8 {
                    self.dmg
                }
            }
        }

        machine App {
            state Title { cursor: u8 };

            #[swap_boundary]
            state InGame {
                score: u16,
                static mut INGAME_BUF: [u8; 4] in HighMainRam;

                #[swap_boundary]
                state Stage1 {
                    hp: u8,
                    static mut S1_BUF: [u8; 4] in HighMainRam;
                };
                #[swap_boundary]
                state Stage2 {
                    wave: u8,
                    static mut S2_BUF: [u8; 4] in HighMainRam;
                };

                initial Stage1;
            }

            transitions {
                Title -> InGame;
                InGame::Stage1 -> InGame::Stage2;
                InGame -> Title;
            }

            on InGame {
                fn on_enter(&mut self) {
                    INGAME_BUF[0] = 0x10u8;
                    log_step(100u16 +% self.score);
                }
                fn on_exit(&mut self) {
                    log_step(900u16);
                }
                fn add_shared(&mut self, pts: u16) {
                    self.score = self.score +% pts;
                }
            }

            on InGame::Stage1 {
                fn on_enter(&mut self) {
                    S1_BUF[0] = self.hp;
                    log_step(200u16 +% (self.hp as u16));
                }
                fn on_exit(&mut self) {
                    log_step(299u16);
                }
                fn update(&mut self) {
                    let mut boss: BossAi = BossAi::new();
                    let b: u8 = boss.tick();
                    let bonus: u8 = ext_ingame_bonus();
                    self.add_shared((b as u16) +% (bonus as u16));
                    log_step(210u16 +% (INGAME_BUF[0] as u16) +% (S1_BUF[0] as u16));
                    goto InGame::Stage2 { wave: 7u8 };
                }
            }

            on InGame::Stage2 {
                fn on_enter(&mut self) {
                    S2_BUF[0] = self.wave;
                    log_step(300u16 +% (self.wave as u16));
                }
                fn update(&mut self) {
                    let bonus: u8 = ext_ingame_bonus();
                    self.add_shared(bonus as u16);
                    log_step(310u16 +% self.score +% (INGAME_BUF[0] as u16) +% (S2_BUF[0] as u16));
                }
            }
        }

        pub fn main() -> u16 {
            let mut app: App = App::new();
            // 1. Title -> InGame::Stage1 (loads [InGame, Stage1])
            app.goto(InGame::Stage1 { score: 20u16, hp: 3u8 });
            // 2. Stage1::update calls BossAi + ext_ingame_bonus, then tail-jumps to Stage2!
            app.update();
            // 3. Now in Stage2: run Stage2::update, then return to Title!
            app.update();
            app.goto(Title { cursor: 1u8 });
            TRACE_LEN as u16
        }
    "#;

    let hal_res_s = r#"
__mock_copy_len:
    .dw 0
hal_set_copy_len:
    ld (__mock_copy_len), hl
    ret
hal_copy_blob:
    ; A = blob_id, DE = dst; src = 0xA000 + blob_id * 0x0400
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
    let ext_ingame_s = r#"
ext_ingame_bonus:
    ld a, 11
    ret
"#;

    let prog = aun_front::compile_str(0, src).expect("HSM frontend should succeed");
    let ext_asms = vec![
        aun_z80::ExternalAsm {
            name: "hal_disk.s".to_string(),
            source: hal_res_s.to_string(),
            owner_state: None,
            is_startup: false,
        },
        aun_z80::ExternalAsm {
            name: "ingame.s".to_string(),
            source: ext_ingame_s.to_string(),
            owner_state: Some("App::InGame".to_string()),
            is_startup: false,
        },
    ];
    let out = aun_z80::compile_z80_with_external_asms(
        &prog,
        &ext_asms,
        CompileOptions {
            code_origin: 0x0100,
            ram_base: 0x8000,
            ..CompileOptions::debug()
        },
    )
    .expect("HSM auto Uchiguri overlay compile should succeed");

    // 1. Verify overlay tree structure, automatic addresses, and auto-partitioning
    assert_eq!(
        out.overlays.len(),
        3,
        "expected InGame, Stage1, Stage2 blobs"
    );
    let res_end = 0x0100u16 + out.resident_bin.len() as u16;
    assert_eq!(out.overlays[0].state_name, "InGame");
    assert_eq!(out.overlays[0].parent_state, None);
    assert_eq!(out.overlays[0].origin, res_end);
    assert_eq!(out.overlays[0].asm_files, vec!["ingame.s".to_string()]);

    let s1 = &out.overlays[1];
    let s2 = &out.overlays[2];
    assert_eq!(s1.state_name, "InGame::Stage1");
    assert_eq!(s1.parent_state.as_deref(), Some("App::InGame"));
    assert_eq!(s2.state_name, "InGame::Stage2");
    assert_eq!(s2.parent_state.as_deref(), Some("App::InGame"));
    let expected_child_origin = res_end + out.overlays[0].bin.len() as u16;
    assert_eq!(s1.origin, expected_child_origin);
    assert_eq!(
        s2.origin, expected_child_origin,
        "sibling Stage1/Stage2 share origin"
    );
    assert!(
        s1.asm_listing.contains("BossAi__"),
        "BossAi methods should be auto-partitioned into Stage1 blob:\n{}",
        s1.asm_listing
    );
    assert!(!out.symbols.contains_key("ext_ingame_bonus"));
    assert!(!out.symbols.contains_key("App__InGame__Stage1__update"));

    // 2. Verify sibling state buffers in HighMainRam share exact addresses after parent's buffer
    let gb_ig = out
        .globals
        .iter()
        .find(|g| g.name.ends_with("INGAME_BUF"))
        .unwrap();
    let gb_s1 = out
        .globals
        .iter()
        .find(|g| g.name.ends_with("S1_BUF"))
        .unwrap();
    let gb_s2 = out
        .globals
        .iter()
        .find(|g| g.name.ends_with("S2_BUF"))
        .unwrap();
    assert!((0xC000..=0xEFFF).contains(&gb_ig.addr));
    assert_eq!(gb_s1.addr, gb_ig.addr + 4);
    assert_eq!(gb_s2.addr, gb_ig.addr + 4);

    // 3. Execute on Z80 with overlay memory initially zeroed & blobs staged at 0xA000 + id * 0x0400!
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
        assert!(cpu.steps < 100_000, "Z80 timeout in HSM overlay test");
        cpu.step(&mut hal);
    }

    let read_global_u8 = |name: &str| -> u8 {
        let addr = out.globals.iter().find(|g| g.name == name).unwrap().addr;
        cpu.ram[addr as usize]
    };
    let read_global_u16 = |name: &str, idx: usize| -> u16 {
        let addr = out.globals.iter().find(|g| g.name == name).unwrap().addr as usize + idx * 2;
        u16::from_le_bytes([cpu.ram[addr], cpu.ram[addr + 1]])
    };

    assert_eq!(
        read_global_u8("SWAP_CALLS"),
        2,
        "two boundary swaps (Title->Stage1, Stage1->Stage2)"
    );
    assert_eq!(
        read_global_u8("SWAP_TOTAL_OPS"),
        3,
        "total 3 LoadOps ([0, 1] then [2])"
    );
    let op_log_addr = out
        .globals
        .iter()
        .find(|g| g.name == "OP_LOG")
        .unwrap()
        .addr as usize;
    assert_eq!(&cpu.ram[op_log_addr..op_log_addr + 3], &[0, 1, 2]);

    // Trace events:
    // 0: InGame::on_enter -> 100 + 20 = 120
    // 1: Stage1::on_enter -> 200 + 3 = 203
    // 2: Stage1::update -> 210 + INGAME_BUF[0](0x10=16) + S1_BUF[0](3) = 229
    // 3: Stage1::on_exit -> 299 (NO InGame::on_exit!)
    // 4: Stage2::on_enter -> 300 + 7 = 307 (NO InGame::on_enter!)
    // 5: Stage2::update -> 310 + score(20 + 5 + 11 + 11 = 47) + INGAME_BUF[0](16) + S2_BUF[0](7) = 380
    // 6: InGame::on_exit -> 900
    assert_eq!(cpu.hl(), 7);
    let traces: Vec<u16> = (0..7).map(|i| read_global_u16("TRACE", i)).collect();
    assert_eq!(traces, vec![120, 203, 229, 299, 307, 380, 900]);
}

#[test]
fn z80_rejects_cross_overlay_direct_call() {
    let src = r#"
        target pc88sr : z80 {
            space MainRam @ 0x0100..0xBFFF;
            on_swap(ops: &const [LoadOp]) => noop_swap(ops);
        }
        fn noop_swap(_ops: &const [LoadOp]) {}

        #[overlay(App::Stage1)]
        extern "asm" {
            fn s1_only() -> u8 in A clobbers(AF);
        }

        machine App {
            initial Stage1;
            #[swap_boundary] state Stage1 { a: u8 };
            #[swap_boundary] state Stage2 { b: u8 };
            transitions {
                Stage1 -> Stage2;
                Stage2 -> Stage1;
            }
            on Stage1 {
                fn run(&mut self) -> u8 { s1_only() }
            }
            on Stage2 {
                fn run(&mut self) -> u8 { s1_only() }
            }
        }

        pub fn main() -> u8 {
            let mut app: App = App::new();
            app.run()
        }
    "#;
    let ext = aun_z80::ExternalAsm {
        name: "s1.s".to_string(),
        source: "s1_only:\n    ld a, 1\n    ret\n".to_string(),
        owner_state: Some("App::Stage1".to_string()),
        is_startup: false,
    };
    let prog = aun_front::compile_str(0, src).expect("front");
    let err = aun_z80::compile_z80_with_external_asms(&prog, &[ext], CompileOptions::debug())
        .unwrap_err();
    assert!(
        err.contains("illegal cross-overlay"),
        "expected illegal cross-overlay error, got: {err}"
    );
}

#[test]
fn z80_e2e_static_struct_array_ix_promotion_bin_and_sdasz80() {
    let src = r#"
        struct Ball {
            x: i16,
            y: i16,
            vx: i16,
            vy: i16,
            active: u8,
            hp: u8,
            flags: u8,
        }

        struct GameState {
            score: u16,
            balls: [Ball; 4],
        }

        static mut G_STATE: GameState = GameState {
            score: 0u16,
            balls: [Ball {
                x: 0i16,
                y: 0i16,
                vx: 0i16,
                vy: 0i16,
                active: 0u8,
                hp: 0u8,
                flags: 0u8,
            }; 4],
        };
        static mut G_CUR: u8 = 0u8;
        static mut OTHER_BALLS: [Ball; 2] = [Ball {
            x: 0i16,
            y: 0i16,
            vx: 0i16,
            vy: 0i16,
            active: 0u8,
            hp: 0u8,
            flags: 0u8,
        }; 2];

        fn helper_bump(b: &mut Ball) {
            b.flags = b.flags +% 1u8;
        }

        fn nested_ix_callee(b: &mut Ball) {
            b.x = b.x +% 1i16;
            b.y = b.y -% 1i16;
            b.flags = b.flags +% 2u8;
        }

        fn nested_other_ix(oi: u8) -> i16 {
            OTHER_BALLS[oi].x = OTHER_BALLS[oi].x +% OTHER_BALLS[oi].vx;
            OTHER_BALLS[oi].y = OTHER_BALLS[oi].y +% OTHER_BALLS[oi].vy;
            OTHER_BALLS[oi].hp = OTHER_BALLS[oi].hp +% 1u8;
            OTHER_BALLS[oi].x +% OTHER_BALLS[oi].y
        }

        fn clobber_cur() {
            G_CUR = 2u8;
        }

        pub fn init_balls() {
            let mut i: u8 = 0u8;
            while i < 4u8 {
                G_STATE.balls[i].x = (i as i16) *% 10i16 -% 15i16;
                G_STATE.balls[i].y = (i as i16) *% 5i16;
                G_STATE.balls[i].vx = 3i16 -% (i as i16);
                G_STATE.balls[i].vy = -2i16;
                G_STATE.balls[i].active = if i == 0u8 { 0u8 } else { 1u8 };
                G_STATE.balls[i].hp = 10u8 +% i;
                G_STATE.balls[i].flags = i;
                i = i +% 1u8;
            }
            G_CUR = 1u8;
            let mut j: u8 = 0u8;
            while j < 2u8 {
                OTHER_BALLS[j].x = 100i16;
                OTHER_BALLS[j].y = 200i16;
                OTHER_BALLS[j].vx = 1i16;
                OTHER_BALLS[j].vy = 2i16;
                OTHER_BALLS[j].active = 1u8;
                OTHER_BALLS[j].hp = 5u8;
                OTHER_BALLS[j].flags = 0u8;
                j = j +% 1u8;
            }
        }

        pub fn step_ball(bi: u8) -> i16 {
            if G_STATE.balls[bi].active == 0u8 {
                return -1i16;
            }
            G_STATE.balls[bi].x = G_STATE.balls[bi].x +% G_STATE.balls[bi].vx;
            G_STATE.balls[bi].y = G_STATE.balls[bi].y +% G_STATE.balls[bi].vy;
            if G_STATE.balls[bi].x < 0i16 {
                G_STATE.balls[bi].vx = -G_STATE.balls[bi].vx;
            }
            G_STATE.balls[bi].hp = G_STATE.balls[bi].hp -% 1u8;
            helper_bump(&mut G_STATE.balls[bi]);
            G_STATE.balls[bi].x +% G_STATE.balls[bi].y +% (G_STATE.balls[bi].hp as i16) +% (G_STATE.balls[bi].flags as i16)
        }

        pub fn sum_ball_in_loop(bi: u8) -> i16 {
            let mut i: u8 = 0u8;
            let mut acc: i16 = 0i16;
            while i < 3u8 {
                acc = acc +% G_STATE.balls[bi].x +% G_STATE.balls[bi].y +% G_STATE.balls[bi].vx;
                i = i +% 1u8;
            }
            acc
        }

        pub fn mutated_idx_soundness(bi: u8) -> i16 {
            let mut idx: u8 = bi;
            let x0: i16 = G_STATE.balls[idx].x;
            idx = idx +% 1u8;
            let y1: i16 = G_STATE.balls[idx].y;
            let vx1: i16 = G_STATE.balls[idx].vx;
            let hp1: i16 = G_STATE.balls[idx].hp as i16;
            x0 +% y1 +% vx1 +% hp1
        }

        pub fn aliasing_call_soundness() -> i16 {
            let a: i16 = G_STATE.balls[G_CUR].x +% G_STATE.balls[G_CUR].y +% G_STATE.balls[G_CUR].vx;
            clobber_cur();
            let b: i16 = G_STATE.balls[G_CUR].x +% G_STATE.balls[G_CUR].y +% G_STATE.balls[G_CUR].vx;
            a +% b
        }

        pub fn nested_ix_calls(bi: u8) -> i16 {
            G_STATE.balls[bi].x = G_STATE.balls[bi].x +% 10i16;
            G_STATE.balls[bi].y = G_STATE.balls[bi].y +% 20i16;
            nested_ix_callee(&mut G_STATE.balls[bi]);
            let o: i16 = nested_other_ix(0u8);
            G_STATE.balls[bi].x +% G_STATE.balls[bi].y +% (G_STATE.balls[bi].flags as i16) +% o
        }

        pub fn touch_nested_twice() -> i16 {
            let mut tmp: Ball = Ball {
                x: 1i16,
                y: 2i16,
                vx: 3i16,
                vy: 4i16,
                active: 1u8,
                hp: 5u8,
                flags: 6u8,
            };
            nested_ix_callee(&mut tmp);
            let o: i16 = nested_other_ix(1u8);
            tmp.x +% tmp.y +% (tmp.flags as i16) +% o
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front compile");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("compile_z80_with_options release");
    let out_dbg = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::debug())
        .expect("compile_z80_with_options debug");
    let (sdas, _, _) = compile_z80_sdasz80("balls_ix", &prog, CompileOptions::release())
        .expect("compile_z80_sdasz80");

    let extract_fn = |listing: &str, name: &str| -> String {
        let mut lines = Vec::new();
        let mut inside = false;
        let prefix = format!("{name}_");
        for line in listing.lines() {
            let t = line.trim();
            if t == format!("{name}:") {
                inside = true;
                continue;
            }
            if inside {
                if let Some(lbl) = t.strip_suffix(':')
                    && !lbl.contains(' ')
                    && !lbl.starts_with(&prefix)
                {
                    break;
                }
                lines.push(line);
            }
        }
        lines.join("\n")
    };

    let step_asm = extract_fn(&out.asm_listing, "step_ball");
    assert!(
        step_asm.contains("(ix + "),
        "expected step_ball to access Ball fields via (ix + d):\n{step_asm}"
    );
    assert!(
        step_asm.contains("dec (ix + ") || step_asm.contains("inc (ix + "),
        "expected step_ball to emit inc/dec (ix + d) for hp/flags:\n{step_asm}"
    );
    assert!(
        !step_asm.contains("(__aun_ram + "),
        "expected step_ball not to spill struct-array element pointer to __aun_ram:\n{step_asm}"
    );
    for field_off in ["0x0002", "0x0004", "0x0006", "0x0008", "0x0009", "0x000A"] {
        assert!(
            !step_asm.contains(&format!("ld de, {field_off}")),
            "expected no field offset `ld de, {field_off}` recomputation in step_ball:\n{step_asm}"
        );
    }

    let loop_asm = extract_fn(&out.asm_listing, "sum_ball_in_loop");
    let loop_body = loop_asm
        .split_once("sum_ball_in_loop_bb2:")
        .map(|(_, b)| b)
        .unwrap_or(&loop_asm);
    assert!(
        loop_body.contains("(ix + ")
            && !loop_body.contains("call ")
            && !loop_body.contains("ld de,"),
        "expected sum_ball_in_loop loop body to use (ix + d) with IX hoisted out of the loop:\n{loop_asm}"
    );

    let sdas_step = extract_fn(&sdas, "step_ball");
    assert!(
        sdas_step.contains("(ix)") && !sdas_step.contains("(ix + "),
        "expected SDASZ80 syntax d(ix) in step_ball:\n{sdas_step}"
    );

    for (mode_name, compiled) in [("release", &out), ("debug", &out_dbg)] {
        let mut cpu = Z80::new();
        let mut hal = MockHal::default();
        cpu.ram[compiled.code_origin as usize
            ..compiled.code_origin as usize + compiled.resident_bin.len()]
            .copy_from_slice(&compiled.resident_bin);

        let mut call_fn = |cpu: &mut Z80, name: &str, a: u8| -> i16 {
            cpu.sp = 0xF000;
            cpu.write8(0xFFFF, 0x76);
            cpu.push16(0xFFFF);
            cpu.a = a;
            cpu.ix = 0xBEEF;
            cpu.pc = compiled.symbols[name];
            cpu.halted = false;
            while !cpu.halted {
                assert!(cpu.steps < 50_000, "Z80 timeout in {name} ({mode_name})");
                cpu.step(&mut hal);
            }
            assert_eq!(
                cpu.ix, 0xBEEF,
                "{name} ({mode_name}) must preserve caller IX"
            );
            cpu.hl() as i16
        };

        call_fn(&mut cpu, "init_balls", 0);
        // bi = 0: active == 0 -> -1
        assert_eq!(call_fn(&mut cpu, "step_ball", 0), -1, "{mode_name}");
        // bi = 1: x=-5+2=-3 (<0 -> vx=2->-2), y=5-2=3, hp=11-1=10, flags=1+1=2 => -3+3+10+2 = 12
        assert_eq!(call_fn(&mut cpu, "step_ball", 1), 12, "{mode_name}");
        // bi = 2: x=5+1=6, y=10-2=8, hp=12-1=11, flags=2+1=3 => 6+8+11+3 = 28
        assert_eq!(call_fn(&mut cpu, "step_ball", 2), 28, "{mode_name}");
        // bi = 1 in loop: x=-3, y=3, vx=-2 => (-3+3-2)*3 = -6
        assert_eq!(call_fn(&mut cpu, "sum_ball_in_loop", 1), -6, "{mode_name}");
        // mutated_idx_soundness(1): balls[1].x (-3) + balls[2].y (8) + balls[2].vx (1) + balls[2].hp (11) = 17
        assert_eq!(
            call_fn(&mut cpu, "mutated_idx_soundness", 1),
            17,
            "{mode_name}"
        );
        // aliasing_call_soundness(): G_CUR starts at 1 (-3+3-2 = -2), clobber_cur sets G_CUR=2 (6+8+1 = 15) => 13
        assert_eq!(
            call_fn(&mut cpu, "aliasing_call_soundness", 0),
            13,
            "{mode_name}"
        );
        // nested_ix_calls(1): balls[1] starts x=-3, y=3, flags=2 -> +10/+20 -> +1/-1, flags+2=4 -> x=8, y=22, flags=4
        // nested_other_ix(0): OTHER_BALLS[0] x=100+1=101, y=200+2=202 -> o=303 => 8+22+4+303 = 337
        assert_eq!(call_fn(&mut cpu, "nested_ix_calls", 1), 337, "{mode_name}");
        // touch_nested_twice(): tmp=(2,1,flags=8)->11, OTHER_BALLS[1] x=101, y=202 -> 303 => 314
        assert_eq!(
            call_fn(&mut cpu, "touch_nested_twice", 0),
            314,
            "{mode_name}"
        );
    }
}

#[test]
fn z80_e2e_external_asm_private_label_scoping_and_symbol_prefix() {
    let src = r#"
#[export_name = "_custom_state"]
pub static mut STATE: u8 = 0x05u8;
pub static mut BASE_VAL: u16 = 0x0100u16;

#[export_name("_stage1_on_target_hit")]
pub fn hit_bonus() -> u16 {
    BASE_VAL + 7u16
}

pub fn main() -> u16 {
    BASE_VAL = BASE_VAL + (STATE as u16);
    BASE_VAL
}
"#;
    let mod_a = r#"
    .area _CODE
ITER = 3
_mod_a_sum::
    ld b, #ITER
    xor a
_psp_loop:
    add a, #0x10
    djnz _psp_loop
    jr 1$
    nop
1$:
    push af
    call _shared_bonus
    ld c, a
    pop af
    add a, c
    ret
_priv_ref:
    .dw _psp_loop
"#;
    let mod_b = r#"
    .area _CODE
ITER = 4
_mod_b_sum::
    ld b, #ITER
    xor a
_psp_loop:
    inc a
    djnz _psp_loop
    jr 1$
    nop
1$:
    push af
    call _shared_bonus
    ld c, a
    pop af
    add a, c
    ret
    .globl _shared_bonus
_shared_bonus:
    ld a, #2
    ret
_priv_ref:
    .dw _psp_loop
"#;
    let crt0 = r#"
    .area _CODE
_crt0_entry::
    call __aun_startup_init
    call _mod_a_sum
    ld e, a
    call _mod_b_sum
    add a, e
    ld e, a
    ld d, #0
    push de
    call _stage1_on_target_hit
    pop de
    add hl, de
    push hl
    call _main
    pop de
    add hl, de
    ld a, (_custom_state)
    ld e, a
    ld d, #0
    add hl, de
    ret
"#;
    let file = aun_front::Parser::parse_str(0, src).expect("parse");
    let prog = aun_front::Checker::check_and_lower(&file).expect("check");
    let mut opts = CompileOptions::release();
    opts.symbol_prefix = Some("_".to_string());
    let ext = vec![
        aun_z80::ExternalAsm {
            name: "crt0.s".to_string(),
            source: crt0.to_string(),
            owner_state: None,
            is_startup: true,
        },
        aun_z80::ExternalAsm {
            name: "mod_a.s".to_string(),
            source: mod_a.to_string(),
            owner_state: None,
            is_startup: false,
        },
        aun_z80::ExternalAsm {
            name: "mod_b.s".to_string(),
            source: mod_b.to_string(),
            owner_state: None,
            is_startup: false,
        },
    ];
    let out = aun_z80::compile_z80_with_external_asms(&prog, &ext, opts)
        .expect("compile_z80_with_external_asms");
    assert!(out.symbols.contains_key("_main"));
    assert!(out.symbols.contains_key("_stage1_on_target_hit"));
    assert!(out.symbols.contains_key("_custom_state"));
    assert!(out.symbols.contains_key("_BASE_VAL"));
    assert!(!out.symbols.contains_key("_psp_loop"));
    assert!(!out.symbols.contains_key("_priv_ref"));
    assert!(!out.symbols.contains_key("ITER"));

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
        assert!(cpu.steps < 100_000, "Z80 timeout in multi-ext scoping e2e");
        cpu.step(&mut hal);
    }
    // mod_a_sum = 3*0x10 + 2 = 0x32 (50)
    // mod_b_sum = 4*1 + 2 = 6
    // stage1_on_target_hit = 0x0100 + 7 = 0x0107 (263)
    // main = 0x0100 + 5 = 0x0105 (261)
    // _custom_state = 5
    // total = 50 + 6 + 263 + 261 + 5 = 585 (0x0249)
    assert_eq!(cpu.hl(), 585);
}

#[test]
fn z80_e2e_issue53_overlay_lir_outliner_jumptable_and_ext_asm() {
    let src = r#"
        target hsm_lir : z80 {
            space MainRam : flat @ 0x0100..0xBFFF;
            stack MainStack @ 0xBF00..0xBFFF;
            on_swap(ops: &const [LoadOp]) => copy_swap(ops);
        }

        static mut LAST: u16 = 0u16;
        static mut SUM: u16 = 0u16;

        extern "asm" {
            fn ovl_ext_bias() -> u8 in A;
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

        pub fn res_dispatch(k: u8) -> u8 {
            if k == 0u8 { return 10u8; }
            if k == 1u8 { return 20u8; }
            if k == 2u8 { return 30u8; }
            if k == 3u8 { return 40u8; }
            if k == 4u8 { return 50u8; }
            if k == 5u8 { return 60u8; }
            if k == 6u8 { return 70u8; }
            if k == 7u8 { return 80u8; }
            if k == 8u8 { return 90u8; }
            if k == 9u8 { return 100u8; }
            if k == 10u8 { return 110u8; }
            if k == 11u8 { return 120u8; }
            if k == 12u8 { return 130u8; }
            if k == 13u8 { return 140u8; }
            1u8
        }

        machine Runner {
            state Ready;
            #[swap_boundary]
            state Active {
                #[swap_boundary]
                state Sub1;
                #[swap_boundary]
                state Sub2;
                initial Sub1;
            }
            transitions {
                Ready -> Active;
                Active::Sub1 -> Active::Sub2;
                Active -> Ready;
            }
            on Ready {}
            on Active {
                fn helper_step(&mut self, x: u8) -> u16 {
                    let b: u16 = ovl_ext_bias() as u16;
                    if x == 0u8 { return 100u16 +% b; }
                    if x == 1u8 { return 200u16 +% b; }
                    if x == 2u8 { return 300u16 +% b; }
                    if x == 3u8 { return 400u16 +% b; }
                    if x == 4u8 { return 500u16 +% b; }
                    if x == 5u8 { return 600u16 +% b; }
                    if x == 6u8 { return 700u16 +% b; }
                    if x == 7u8 { return 800u16 +% b; }
                    if x == 8u8 { return 900u16 +% b; }
                    if x == 9u8 { return 1000u16 +% b; }
                    if x == 10u8 { return 1100u16 +% b; }
                    if x == 11u8 { return 1200u16 +% b; }
                    if x == 12u8 { return 1300u16 +% b; }
                    if x == 13u8 { return 1400u16 +% b; }
                    999u16 +% b
                }
            }
            on Active::Sub1 {
                fn eval(&mut self, x: u8) -> u16 {
                    // Repeated 3-statement block to trigger overlay outliner + dense jump table
                    let a: u16 = ((x as u16) *% 3u16) +% 11u16;
                    SUM = (SUM +% a) ^ 0x0055u16;
                    if x == 0u8 { return self.helper_step(0u8) +% SUM; }
                    SUM = (SUM +% a) ^ 0x0055u16;
                    if x == 1u8 { return self.helper_step(1u8) +% SUM; }
                    SUM = (SUM +% a) ^ 0x0055u16;
                    if x == 2u8 { return self.helper_step(2u8) +% SUM; }
                    SUM = (SUM +% a) ^ 0x0055u16;
                    if x == 3u8 { return self.helper_step(3u8) +% SUM; }
                    SUM = (SUM +% a) ^ 0x0055u16;
                    if x == 4u8 { return self.helper_step(4u8) +% SUM; }
                    SUM = (SUM +% a) ^ 0x0055u16;
                    self.helper_step(x) +% SUM
                }
            }
            on Active::Sub2 {
                fn eval(&mut self, x: u8) -> u16 {
                    if x == 0u8 { return 1u16; }
                    if x == 1u8 { return 2u16; }
                    if x == 2u8 { return 3u16; }
                    if x == 3u8 { return 4u16; }
                    if x == 4u8 { return 5u16; }
                    if x == 5u8 { return 6u16; }
                    if x == 6u8 { return 7u16; }
                    if x == 7u8 { return 8u16; }
                    if x == 8u8 { return 9u16; }
                    if x == 9u8 { return 10u16; }
                    if x == 10u8 { return 11u16; }
                    if x == 11u8 { return 12u16; }
                    if x == 12u8 { return 13u16; }
                    if x == 13u8 { return 14u16; }
                    99u16
                }
            }
        }

        pub fn main() -> u16 {
            SUM = 0u16;
            LAST = res_dispatch(3u8) as u16;
            let mut m: Runner = Runner::new();
            m.goto(Active::Sub1 {});
            let r1: u16 = m.eval(2u8);
            let r2: u16 = m.eval(4u8);
            m.goto(Active::Sub2 {});
            let r3: u16 = m.eval(5u8);
            m.goto(Ready {});
            LAST +% r1 +% r2 +% r3
        }
    "#;

    let ext_res = aun_z80::ExternalAsm {
        name: "res_copy.s".to_string(),
        source: "copy_blob_stub:\n    ldir\n    ret\n".to_string(),
        owner_state: None,
        is_startup: false,
    };
    let ext_ovl = aun_z80::ExternalAsm {
        name: "ovl_bias.s".to_string(),
        source: "ovl_ext_bias:\n    ld a, #0x07\n    ret\n".to_string(),
        owner_state: Some("Runner::Active".to_string()),
        is_startup: false,
    };

    let prog = aun_front::compile_str(0, src).expect("front");
    let mut results = Vec::new();
    for (is_release, base_opts) in [
        (false, CompileOptions::debug()),
        (true, CompileOptions::release()),
    ] {
        let out = aun_z80::compile_z80_with_external_asms(
            &prog,
            &[ext_res.clone(), ext_ovl.clone()],
            CompileOptions {
                code_origin: 0x0100,
                ram_base: 0x9000,
                ..base_opts
            },
        )
        .expect("compile_z80_with_external_asms");

        if is_release {
            assert_eq!(out.overlays.len(), 3);
            assert!(out.symbols.contains_key("__aun_jtbl_dispatch"));
            for ovl in &out.overlays {
                assert!(
                    !ovl.asm_listing.contains("__aun_jtbl_dispatch:"),
                    "overlay {} must reuse Resident __aun_jtbl_dispatch",
                    ovl.state_name
                );
            }
            assert!(
                out.overlays[0].asm_listing.contains("__aun_jt_ovl0_0:"),
                "Active overlay should emit namespaced jump table:\n{}",
                out.overlays[0].asm_listing
            );
            assert!(
                out.overlays[1].asm_listing.contains("__aun_out_ovl1_0:"),
                "Sub1 overlay should emit namespaced outliner helper:\n{}",
                out.overlays[1].asm_listing
            );
            assert!(
                out.overlays[2].asm_listing.contains("__aun_jt_ovl2_0:"),
                "Sub2 overlay should emit namespaced jump table:\n{}",
                out.overlays[2].asm_listing
            );
        }

        let mut cpu = Z80::new();
        let mut hal = MockHal::default();
        cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
            .copy_from_slice(&out.resident_bin);
        for ovl in &out.overlays {
            let disk = 0x7000usize + (ovl.id as usize) * 1024;
            cpu.ram[disk..disk + ovl.bin.len()].copy_from_slice(&ovl.bin);
        }
        cpu.sp = 0xBF80;
        cpu.write8(0xFFFF, 0x76);
        cpu.push16(0xFFFF);
        cpu.pc = out.code_origin;
        cpu.halted = false;
        while !cpu.halted {
            assert!(
                cpu.steps < 200_000,
                "Z80 timeout on #53 (is_release={is_release})"
            );
            cpu.step(&mut hal);
        }
        assert_eq!(cpu.sp, 0xBF80);
        results.push(cpu.hl());
    }

    assert_eq!(
        results[0], 1062,
        "unexpected checksum in debug: {}",
        results[0]
    );
    assert_eq!(
        results[0], results[1],
        "debug and release overlay execution must match"
    );
}

#[test]
fn z80_e2e_issue56_state_buffers_high_space_zero_on_enter_and_asm_layout() {
    let src = r#"
        target pc88sr : z80 {
            space MainRam @ 0x0100..0xEBFF;
            space HighMainRam @ 0xED00..0xF0FF;
            stack MainStack @ 0xDE00..0xDFFF;
            on_swap(ops: &const [LoadOp]) => mock_swap(ops);
        }

        struct Stage1State {
            buf: [u8; 8],
        }

        struct Stage2State {
            boss_hp: u8,
            timer: u16,
            flags: u8,
        }

        extern "asm" {
            fn hal_copy_blob(blob_id: u8 in A, dst: u16 in DE) clobbers(AF, BC, DE, HL);
            fn hal_set_copy_len(len: u16 in HL) clobbers(HL);
        }

        #[overlay(Game::Stage2)]
        extern "asm" {
            fn _s2_asm_touch() clobbers(AF, HL);
        }

        static mut OBS_BEFORE_ENTER: u16 = 0xFFFFu16;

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

        machine Game {
            initial Stage1;

            #[swap_boundary]
            state Stage1 {
                dummy: u8,
                static mut S1_STATE: Stage1State in HighMainRam;
            }

            #[swap_boundary]
            state Stage2 {
                #[zero_on_enter]
                #[export_asm_layout]
                static mut S2_STATE: Stage2State in HighMainRam;
            }

            transitions {
                Stage1 -> Stage2;
                Stage2 -> Stage1;
            }

            on Stage1 {
                fn dirty_high_ram(&mut self) {
                    for i in 0u8..8u8 {
                        S1_STATE.buf[i] = 0xAAu8;
                    }
                }
            }

            on Stage2 {
                fn on_enter(&mut self) {
                    OBS_BEFORE_ENTER = (S2_STATE.boss_hp as u16)
                        +% S2_STATE.timer
                        +% (S2_STATE.flags as u16);
                    S2_STATE.boss_hp = 42u8;
                }

                fn touch_and_sum(&mut self) -> u16 {
                    _s2_asm_touch();
                    (S2_STATE.boss_hp as u16)
                        +% S2_STATE.timer
                        +% (S2_STATE.flags as u16)
                }
            }
        }

        static mut GAME: Game = Game::new();

        pub fn main() -> u16 {
            GAME.goto(Stage2 {});
            let obs0: u16 = OBS_BEFORE_ENTER;
            let sum1: u16 = GAME.touch_and_sum();

            GAME.goto(Stage1 { dummy: 1u8 });
            GAME.dirty_high_ram();

            OBS_BEFORE_ENTER = 0x7777u16;
            GAME.goto(Stage2 {});
            let obs1: u16 = OBS_BEFORE_ENTER;
            let sum2: u16 = GAME.touch_and_sum();

            // Must observe 0 before each Stage2 on_enter, and _s2_asm_touch sees boss_hp=42 -> 42+0x0102+7
            if obs0 == 0u16 && obs1 == 0u16 && sum1 == sum2 {
                sum2
            } else {
                0xBAD0u16 +% obs0 +% obs1
            }
        }
    "#;

    let hal_res_s = r#"
__s56_copy_len:
    .dw 0
hal_set_copy_len:
    ld (__s56_copy_len), hl
    ret
hal_copy_blob:
    add a, a
    add a, a
    add a, 0xA0
    ld h, a
    ld l, 0
    ld bc, (__s56_copy_len)
    ld a, b
    or c
    ret z
    ldir
    ret
"#;

    let ovl_s = r#"
_s2_asm_touch:
    ld hl, S2_STATE + STAGE2STATE_OFF_TIMER
    ld (hl), 0x02
    inc hl
    ld (hl), 0x01
    ld a, 0x07
    ld (S2_STATE + STAGE2STATE_OFF_FLAGS), a
    ret
"#;

    let prog = aun_front::compile_str(0, src).expect("front");
    let exts = vec![
        aun_z80::ExternalAsm {
            name: "hal_disk.s".to_string(),
            source: hal_res_s.to_string(),
            owner_state: None,
            is_startup: false,
        },
        aun_z80::ExternalAsm {
            name: "stage2_asm.s".to_string(),
            source: ovl_s.to_string(),
            owner_state: Some("Game::Stage2".to_string()),
            is_startup: false,
        },
    ];

    for (is_release, base_opts) in [
        (false, CompileOptions::debug()),
        (true, CompileOptions::release()),
    ] {
        let out = aun_z80::compile_z80_with_external_asms(
            &prog,
            &exts,
            CompileOptions {
                code_origin: 0x0100,
                ram_base: 0xC000,
                ..base_opts
            },
        )
        .expect("compile_z80");

        let s1_g = out
            .globals
            .iter()
            .find(|g| g.name == "Game__Stage1__S1_STATE")
            .expect("S1_STATE global entry");
        let s2_g = out
            .globals
            .iter()
            .find(|g| g.name == "Game__Stage2__S2_STATE")
            .expect("S2_STATE global entry");
        assert_eq!(s1_g.addr, 0xED00);
        assert_eq!(
            s2_g.addr, 0xED00,
            "sibling state buffers must overlap in HighMainRam"
        );
        assert!(
            out.asm_layout_equates
                .contains(&("S2_STATE".to_string(), 0xED00))
        );
        assert!(
            out.asm_layout_equates
                .contains(&("STAGE2STATE_SIZE".to_string(), 4))
        );
        assert!(
            out.asm_layout_equates
                .contains(&("STAGE2STATE_OFF_BOSS_HP".to_string(), 0))
        );
        assert!(
            out.asm_layout_equates
                .contains(&("STAGE2STATE_OFF_TIMER".to_string(), 1))
        );
        assert!(
            out.asm_layout_equates
                .contains(&("STAGE2STATE_OFF_FLAGS".to_string(), 3))
        );

        let mut cpu = Z80::new();
        let mut hal = MockHal::default();
        cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
            .copy_from_slice(&out.resident_bin);
        for ovl in &out.overlays {
            let disk_addr = 0xA000usize + (ovl.id as usize) * 0x0400;
            cpu.ram[disk_addr..disk_addr + ovl.bin.len()].copy_from_slice(&ovl.bin);
        }
        cpu.sp = 0xDFF0;
        cpu.write8(0xFFFF, 0x76);
        cpu.push16(0xFFFF);
        cpu.pc = out.code_origin;
        cpu.halted = false;
        while !cpu.halted {
            assert!(
                cpu.steps < 100_000,
                "Z80 timeout on #56 (release={is_release})"
            );
            cpu.step(&mut hal);
        }
        assert_eq!(cpu.sp, 0xDFF0);
        // 42 + 0x0102 (258) + 7 = 307
        assert_eq!(cpu.hl(), 307, "issue #56 mismatch (release={is_release})");
    }
}

#[test]
fn z80_e2e_issue65_smc_overlay_tables_no_vtbl_and_clean_prologue() {
    let src = r#"
        target pc88sr : z80 {
            space MainRam   @ 0x0100..0x9FFF;
            stack MainStack @ 0x9E00..0x9FFF;

            on_swap(ops: &const [LoadOp]) => mock_swap(ops);
        }

        extern "asm" {
            fn hal_copy_blob(blob_id: u8 in A, dst: u16 in DE) clobbers(AF, BC, DE, HL);
            fn hal_set_copy_len(len: u16 in HL) clobbers(HL);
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

        #[dispatch(patchable)]
        machine Game {
            state Title { cursor: u8 };
            #[swap_boundary]
            state Stage1 { hp: u8 };
            #[swap_boundary]
            state Stage2 { wave: u8 };

            transitions {
                Title -> Stage1;
                Stage1 -> Stage2;
                Stage2 -> Title;
            }

            on Title {
                fn init(&mut self) -> u8 { 1u8 }
                fn tick(&mut self) -> u8 { self.cursor +% 10u8 }
                fn draw(&mut self) -> u8 { 2u8 }
                fn hit(&mut self) -> u8 { 3u8 }
                fn bonus(&mut self) { }
            }

            on Stage1 {
                fn init(&mut self) -> u8 { 11u8 }
                fn tick(&mut self) -> u8 { self.hp +% 20u8 }
                fn draw(&mut self) -> u8 { 12u8 }
                fn hit(&mut self) -> u8 { 13u8 }
                fn bonus(&mut self) {
                    goto Stage2 { wave: 7u8 };
                }
            }

            on Stage2 {
                fn init(&mut self) -> u8 { 21u8 }
                fn tick(&mut self) -> u8 { self.wave +% 30u8 }
                fn draw(&mut self) -> u8 { 22u8 }
                fn hit(&mut self) -> u8 { 23u8 }
                fn bonus(&mut self) {
                    goto Title { cursor: 9u8 };
                }
            }
        }

        pub fn main() -> u16 {
            let mut g: Game = Game::new();
            let mut sum: u16 = 0u16;
            // Title (initial)
            sum = sum +% (g.init() as u16) +% (g.tick() as u16) +% (g.draw() as u16)
                +% (g.hit() as u16);
            g.bonus();
            // Dynamic transition Title -> Stage1
            g.goto(Stage1 { hp: 5u8 });
            sum = sum +% (g.init() as u16) +% (g.tick() as u16) +% (g.draw() as u16)
                +% (g.hit() as u16);
            // Static transition Stage1 -> Stage2 (tail-exiting Stage1 overlay)
            g.bonus();
            // Now in Stage2
            sum = sum +% (g.init() as u16) +% (g.tick() as u16) +% (g.draw() as u16)
                +% (g.hit() as u16);
            // Static transition Stage2 -> Title (tail-exiting Stage2 overlay)
            g.bonus();
            sum = sum +% (g.tick() as u16);
            sum
        }
    "#;

    let hal_asm = r#"
        .area _CODE
        .globl hal_set_copy_len
        .globl hal_copy_blob
    hal_set_copy_len:
        ld (_copy_len), hl
        ret
    hal_copy_blob:
        ; src = 0xA000 + blob_id * 0x0400
        ld l, #0
        add a, a
        add a, a
        add a, #0xA0
        ld h, a
        ld bc, (_copy_len)
        ld a, b
        or c
        ret z
        ldir
        ret
        .area _DATA
    _copy_len:
        .ds 2
    "#;

    let prog = aun_front::compile_str(0, src).expect("front compile");
    let ext = vec![aun_z80::ExternalAsm {
        name: "hal.s".to_string(),
        source: hal_asm.to_string(),
        owner_state: None,
        is_startup: false,
    }];
    let out = aun_z80::compile_z80_with_external_asms(&prog, &ext, CompileOptions::release())
        .expect("compile_z80_with_external_asms");

    // 1. No unused *_vtbl_* emitted for #[dispatch(patchable)] machine!
    assert!(
        !out.symbols.keys().any(|k| k.contains("_vtbl_")),
        "expected zero *_vtbl_* symbols for #[dispatch(patchable)] machine, found: {:?}",
        out.symbols
            .keys()
            .filter(|k| k.contains("_vtbl_"))
            .collect::<Vec<_>>()
    );
    assert!(!out.asm_listing.contains("_vtbl_"));

    // 2. Contiguous Game_disp_base + Game_disp_* slots (3-byte stride) and shared binder!
    assert!(out.symbols.contains_key("Game_disp_base"));
    assert!(out.symbols.contains_key("__aun_smc_bind_Game"));
    let base = out.symbols["Game_disp_base"];
    let mut disp_addrs: Vec<u16> = ["bonus", "draw", "hit", "init", "tick"]
        .iter()
        .map(|m| out.symbols[&format!("Game_disp_{m}")])
        .collect();
    disp_addrs.sort_unstable();
    assert_eq!(disp_addrs[0], base);
    for w in disp_addrs.windows(2) {
        assert_eq!(
            w[1] - w[0],
            3,
            "SMC dispatch slots must be contiguous 3B JPs"
        );
    }

    // 3. Per-state SMC tables for Stage1 & Stage2 live in their overlay blobs, NOT Resident!
    assert!(
        out.symbols.contains_key("Game_smc_tbl_s0"),
        "Title (Resident) SMC table should live in Resident"
    );
    assert!(
        !out.symbols.contains_key("Game_smc_tbl_s1"),
        "Stage1 (overlay) SMC table must NOT live in Resident"
    );
    assert!(
        !out.symbols.contains_key("Game_smc_tbl_s2"),
        "Stage2 (overlay) SMC table must NOT live in Resident"
    );
    let has_s1_ovl = out
        .overlays
        .iter()
        .any(|o| o.symbols.contains_key("Game_smc_tbl_s1"));
    let has_s2_ovl = out
        .overlays
        .iter()
        .any(|o| o.symbols.contains_key("Game_smc_tbl_s2"));
    assert!(has_s1_ovl, "expected Game_smc_tbl_s1 inside Stage1 overlay");
    assert!(has_s2_ovl, "expected Game_smc_tbl_s2 inside Stage2 overlay");
    assert!(
        !out.asm_listing.contains("+1), hl"),
        "Resident should use __aun_smc_bind_Game instead of inline ld (disp+1), hl chains"
    );

    // 4. Dynamic transition prologue without on_exit should NOT emit redundant stack shuffles!
    assert!(
        !out.asm_listing
            .contains("pop de\n    pop af\n    push af\n    push de"),
        "redundant old_state reload should be omitted when machine has no on_exit"
    );

    // 5. Execute on Z80 emulator with mock overlay loader and verify exact results!
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    for ovl in &out.overlays {
        let src_slot = 0xA000 + (ovl.id as usize) * 0x0400;
        cpu.ram[src_slot..src_slot + ovl.bin.len()].copy_from_slice(&ovl.bin);
    }
    cpu.sp = 0x9FFF;
    cpu.write8(0xFFFF, 0x76);
    cpu.push16(0xFFFF);
    cpu.pc = out.code_origin;
    cpu.halted = false;
    while !cpu.halted {
        assert!(cpu.steps < 100_000, "Z80 timeout on #65");
        cpu.step(&mut hal);
    }
    assert_eq!(cpu.sp, 0x9FFF);
    // Title: 1 + (0+10) + 2 + 3 = 16
    // Stage1 (hp=5): 11 + 25 + 12 + 13 = 61
    // Stage2 (wave=7): 21 + 37 + 22 + 23 = 103
    // Title (cursor=9): tick = 19
    // Total = 16 + 61 + 103 + 19 = 199
    assert_eq!(cpu.hl(), 199);
}

#[test]
fn z80_e2e_issue66_bndry256_gap_backfill_minimizes_padding() {
    let make_src = |extra_pad_bytes: usize| {
        let mut s = String::from(
            r#"
        extern "asm" {
            fn lut_read(idx: u8 in A) -> u8 in A clobbers(AF, HL);
        }

        const T1: [u8; 71] = [1u8; 71];
        const T2: [u8; 53] = [2u8; 53];
        const T3: [u8; 37] = [3u8; 37];
        const T4: [u8; 29] = [4u8; 29];
        const T5: [u8; 19] = [5u8; 19];
        const T6: [u8; 13] = [6u8; 13];
        const T7: [u8; 7] = [7u8; 7];
        const T8: [u8; 3] = [8u8; 3];
"#,
        );
        if extra_pad_bytes > 0 {
            s.push_str(&format!(
                "        const EXTRA: [u8; {extra_pad_bytes}] = [9u8; {extra_pad_bytes}];\n"
            ));
        }
        s.push_str(
            r#"
        pub fn helper_a(x: u8) -> u8 {
            T1[x as u16] +% T2[x as u16] +% T3[x as u16] +% T4[x as u16]
        }

        pub fn helper_b(x: u8) -> u8 {
            T5[x as u16] +% T6[x as u16] +% T7[x as u16] +% T8[x as u16]
        }

        pub fn main() -> u16 {
            let mut acc: u16 = 0u16;
            acc = acc +% (helper_a(1u8) as u16);
            acc = acc +% (helper_b(1u8) as u16);
            acc = acc +% (lut_read(0u8) as u16);
            acc = acc +% (lut_read(5u8) as u16);
            acc = acc +% (lut_read(255u8) as u16);
"#,
        );
        if extra_pad_bytes > 0 {
            s.push_str("            acc = acc +% (EXTRA[0] as u16);\n");
        }
        s.push_str(
            r#"            acc
        }
"#,
        );
        s
    };

    let mut lut_src = String::from(
        r#"
        .area _CODE
        .globl lut_read
        .globl _aligned_lut
        .bndry 256
    _aligned_lut:
"#,
    );
    for row in 0..16 {
        let vals: Vec<String> = (0..16)
            .map(|c| format!("0x{:02X}", ((row * 16 + c) & 0xFF) as u8))
            .collect();
        lut_src.push_str(&format!("        .db {}\n", vals.join(", ")));
    }
    lut_src.push_str(
        r#"    lut_read:
        ld h, #>_aligned_lut
        ld l, a
        ld a, (hl)
        ret
"#,
    );

    let ext = vec![aun_z80::ExternalAsm {
        name: "lut256.s".to_string(),
        source: lut_src,
        owner_state: None,
        is_startup: false,
    }];

    // Compile base version and +1B / +17B / +64B versions to verify smooth growth (no +256B jump!).
    let mut sizes = Vec::new();
    for extra in [0usize, 1, 17, 64] {
        let src = make_src(extra);
        let prog = aun_front::compile_str(0, &src).expect("front");
        let out = aun_z80::compile_z80_with_external_asms(&prog, &ext, CompileOptions::release())
            .expect("compile_z80_with_external_asms");

        let lut_addr = out.symbols["_aligned_lut"];
        assert_eq!(
            lut_addr & 0x00FF,
            0,
            "_aligned_lut must remain 256B-aligned (got 0x{lut_addr:04X})"
        );
        // Backfilling should place _aligned_lut at 0x0200 (after filling the 0x0106..0x0200 gap
        // with relocatable Aun chunks), NOT after all code!
        assert_eq!(
            lut_addr, 0x0200,
            "expected gap-backfilling to place _aligned_lut at 0x0200, got 0x{lut_addr:04X}"
        );
        sizes.push(out.resident_bin.len());

        // Execute on Z80 emulator and verify runtime correctness!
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
            assert!(cpu.steps < 50_000, "Z80 timeout on #66 (extra={extra})");
            cpu.step(&mut hal);
        }
        assert_eq!(cpu.sp, 0xF000);
        // helper_a = 1+2+3+4 = 10, helper_b = 5+6+7+8 = 26, lut(0)+lut(5)+lut(255) = 0+5+255 = 260
        // base = 296; with EXTRA[0]=9 => 305
        let expected = if extra == 0 { 296 } else { 305 };
        assert_eq!(cpu.hl(), expected);
    }

    // Adding 1 byte of data (+small load in main) must NEVER cause a +256B boundary jump!
    let delta_1 = sizes[1].abs_diff(sizes[0]);
    assert!(
        delta_1 < 32,
        "expected smooth size growth when adding 1B of data (no +256B jump), got sizes={sizes:?}"
    );
    let delta_64 = sizes[3].abs_diff(sizes[0]);
    assert!(
        delta_64 < 96,
        "expected smooth size growth when adding 64B of data, got sizes={sizes:?}"
    );
}

#[test]
fn z80_e2e_gap_backfill_works_after_a_startup_that_uses_org() {
    let make_src = |extra_pad_bytes: usize| {
        let mut s = String::from(
            r#"
        extern "asm" {
            fn lut_read(idx: u8 in A) -> u8 in A clobbers(AF, HL);
        }

        const T1: [u8; 71] = [1u8; 71];
        const T2: [u8; 53] = [2u8; 53];
        const T3: [u8; 37] = [3u8; 37];
        const T4: [u8; 29] = [4u8; 29];
        const T5: [u8; 19] = [5u8; 19];
        const T6: [u8; 13] = [6u8; 13];
        const T7: [u8; 7] = [7u8; 7];
        const T8: [u8; 3] = [8u8; 3];
"#,
        );
        if extra_pad_bytes > 0 {
            s.push_str(&format!(
                "        const EXTRA: [u8; {extra_pad_bytes}] = [9u8; {extra_pad_bytes}];\n"
            ));
        }
        s.push_str(
            r#"
        pub fn helper_a(x: u8) -> u8 {
            T1[x as u16] +% T2[x as u16] +% T3[x as u16] +% T4[x as u16]
        }

        pub fn helper_b(x: u8) -> u8 {
            T5[x as u16] +% T6[x as u16] +% T7[x as u16] +% T8[x as u16]
        }

        pub fn main() -> u16 {
            let mut acc: u16 = 0u16;
            acc = acc +% (helper_a(1u8) as u16);
            acc = acc +% (helper_b(1u8) as u16);
            acc = acc +% (lut_read(0u8) as u16);
            acc = acc +% (lut_read(5u8) as u16);
            acc = acc +% (lut_read(255u8) as u16);
"#,
        );
        if extra_pad_bytes > 0 {
            s.push_str("            acc = acc +% (EXTRA[0] as u16);\n");
        }
        s.push_str(
            r#"            acc
        }
"#,
        );
        s
    };

    let mut lut_src = String::from(
        r#"
        .area _CODE
        .globl lut_read
        .globl _aligned_lut
        .bndry 256
    _aligned_lut:
"#,
    );
    for row in 0..16 {
        let vals: Vec<String> = (0..16)
            .map(|c| format!("0x{:02X}", ((row * 16 + c) & 0xFF) as u8))
            .collect();
        lut_src.push_str(&format!("        .db {}\n", vals.join(", ")));
    }
    lut_src.push_str(
        r#"    lut_read:
        ld h, #>_aligned_lut
        ld l, a
        ld a, (hl)
        ret
"#,
    );

    let crt0 = r#"
        .globl _vectors
        .area _HEADER (ABS)
        .org 0x0100
    _start:
        jp _boot
        .org 0x0200
    _vectors:
        .dw 0, 0, 0, 0, 0, 0, 0, 0
        .area _CODE
    _boot:
        call __aun_startup_init
        jp main
"#;

    let ext = vec![
        aun_z80::ExternalAsm {
            name: "crt0.s".to_string(),
            source: crt0.to_string(),
            owner_state: None,
            is_startup: true,
        },
        aun_z80::ExternalAsm {
            name: "lut256.s".to_string(),
            source: lut_src,
            owner_state: None,
            is_startup: false,
        },
    ];

    // Compile base version and +1B / +17B / +64B versions to verify smooth growth (no +256B jump!).
    let mut sizes = Vec::new();
    for extra in [0usize, 1, 17, 64] {
        let src = make_src(extra);
        let prog = aun_front::compile_str(0, &src).expect("front");
        let out = aun_z80::compile_z80_with_external_asms(&prog, &ext, CompileOptions::release())
            .expect("compile_z80_with_external_asms");

        let lut_addr = out.symbols["_aligned_lut"];
        assert_eq!(
            lut_addr & 0x00FF,
            0,
            "_aligned_lut must remain 256B-aligned (got 0x{lut_addr:04X})"
        );
        // The startup ends past the vector table at 0x0210; relocatable chunks fill the rest of
        // that page, so the table lands on the very next boundary.
        assert_eq!(out.symbols["_vectors"], 0x0200);
        assert_eq!(
            lut_addr, 0x0300,
            "expected gap-backfilling to place _aligned_lut at 0x0300, got 0x{lut_addr:04X}"
        );
        sizes.push(out.resident_bin.len());

        // Execute on Z80 emulator and verify runtime correctness!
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
                cpu.steps < 50_000,
                "Z80 timeout with org startup (extra={extra})"
            );
            cpu.step(&mut hal);
        }
        assert_eq!(cpu.sp, 0xF000);
        // helper_a = 1+2+3+4 = 10, helper_b = 5+6+7+8 = 26, lut(0)+lut(5)+lut(255) = 0+5+255 = 260
        // base = 296; with EXTRA[0]=9 => 305
        let expected = if extra == 0 { 296 } else { 305 };
        assert_eq!(cpu.hl(), expected);
    }

    // Adding 1 byte of data (+small load in main) must NEVER cause a +256B boundary jump!
    let delta_1 = sizes[1].abs_diff(sizes[0]);
    assert!(
        delta_1 < 32,
        "expected smooth size growth when adding 1B of data (no +256B jump), got sizes={sizes:?}"
    );
    let delta_64 = sizes[3].abs_diff(sizes[0]);
    assert!(
        delta_64 < 96,
        "expected smooth size growth when adding 64B of data, got sizes={sizes:?}"
    );
}

#[test]
fn z80_e2e_issue68_state_dispatch_canonical_param_slots_no_clobber() {
    let src = r#"
        static mut LAST_TIDX: u8 = 0u8;
        static mut LAST_PTR: u16 = 0u16;

        fn pad_s1(a: u16, b: u16) -> u16 { a +% b }
        fn pad_s2(a: u16) -> u16 { a +% 1u16 }

        #[dispatch(patchable)]
        machine Game {
            state Boot { x: u8 };
            state Stage1 { hp: u8 };
            state Stage2 { wave: u8 };
            state Stage3 { boss: u8 };

            transitions {
                Boot -> Stage1;
                Stage1 -> Stage2;
                Stage2 -> Stage3;
                Stage3 -> Boot;
            }

            on Boot {
                fn on_target_hit(&mut self, tidx: u8, b_addr: u16) -> u16 {
                    LAST_TIDX = tidx;
                    LAST_PTR = b_addr;
                    (tidx as u16) +% b_addr
                }
            }

            on Stage1 {
                fn on_target_hit(&mut self, tidx: u8, b_addr: u16) -> u16 {
                    let t: u16 = pad_s1(b_addr, self.hp as u16);
                    LAST_TIDX = tidx;
                    LAST_PTR = b_addr;
                    t +% (tidx as u16)
                }
            }

            on Stage2 {
                fn on_target_hit(&mut self, tidx: u8, b_addr: u16) -> u16 {
                    let t: u16 = pad_s2(b_addr);
                    LAST_TIDX = tidx;
                    LAST_PTR = b_addr;
                    t +% (tidx as u16) +% (self.wave as u16)
                }
            }

            on Stage3 {
                fn on_target_hit(&mut self, tidx: u8, b_addr: u16) -> u16 {
                    LAST_TIDX = tidx;
                    LAST_PTR = b_addr;
                    (tidx as u16) +% b_addr +% (self.boss as u16)
                }
            }
        }

        static mut G_GAME: Game;

        pub fn dispatch_hit(tidx: u8, b_addr: u16) -> u16 {
            G_GAME.on_target_hit(tidx, b_addr)
        }

        pub fn main() -> u16 {
            G_GAME = Game::new();
            let mut ok: u16 = 0u16;
            // Boot
            let r0: u16 = dispatch_hit(1u8, 0xEC00u16);
            if LAST_TIDX == 1u8 && LAST_PTR == 0xEC00u16 && r0 == 0xEC01u16 { ok = ok +% 1u16; }
            // Stage1
            G_GAME.goto(Stage1 { hp: 3u8 });
            let r1: u16 = dispatch_hit(2u8, 0xEC00u16);
            if LAST_TIDX == 2u8 && LAST_PTR == 0xEC00u16 && r1 == 0xEC05u16 { ok = ok +% 1u16; }
            // Stage2 (exact scenario from #68 where Stage3's b_addr high byte 0xEC clobbered Stage2's tidx!)
            G_GAME.goto(Stage2 { wave: 4u8 });
            let r2: u16 = dispatch_hit(3u8, 0xEC00u16);
            if LAST_TIDX == 3u8 && LAST_PTR == 0xEC00u16 && r2 == 0xEC08u16 { ok = ok +% 1u16; }
            // Stage3
            G_GAME.goto(Stage3 { boss: 5u8 });
            let r3: u16 = dispatch_hit(4u8, 0xEC00u16);
            if LAST_TIDX == 4u8 && LAST_PTR == 0xEC00u16 && r3 == 0xEC09u16 { ok = ok +% 1u16; }
            ok
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("compile_z80");

    // Verify dispatch_hit writes each argument ONCE (canonical shared param slots), not 4 times!
    let start = out
        .asm_listing
        .find("dispatch_hit:")
        .expect("missing dispatch_hit");
    let rest = &out.asm_listing[start..];
    let end = rest.find("\nmain:").unwrap_or(rest.len());
    let body = &rest[..end];
    let store_a_cnt = body
        .lines()
        .filter(|l| l.trim().starts_with("ld (") && l.trim().ends_with(", a"))
        .count();
    let store_hl_cnt = body
        .lines()
        .filter(|l| {
            let l = l.trim();
            l.starts_with("ld (") && (l.ends_with(", hl") || l.ends_with(", de"))
        })
        .count();
    assert_eq!(
        store_a_cnt, 1,
        "expected exactly 1 store for arg0 (u8) in dispatch_hit, got {store_a_cnt}:\n{body}"
    );
    assert_eq!(
        store_hl_cnt, 1,
        "expected exactly 1 store for arg1 (u16) in dispatch_hit, got {store_hl_cnt}:\n{body}"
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
        assert!(cpu.steps < 50_000, "Z80 timeout on #68");
        cpu.step(&mut hal);
    }
    assert_eq!(cpu.sp, 0xF000);
    assert_eq!(
        cpu.hl(),
        4,
        "all 4 state dispatches must receive exact unclobbered (tidx, 0xEC00)"
    );
}

#[test]
fn z80_e2e_issue88_sdasz80_enforces_cycle_and_stack_budgets() {
    let cycles = r#"
        static mut A: u16 = 0u16;
        #[budget(10T)]
        pub fn f() { A = A +% 1u16; A = A +% A; }
        pub fn main() { f(); }
    "#;
    let unbounded = r#"
        static mut A: u8 = 0u8;
        #[budget(10000T)]
        pub fn f() { while A != 0u8 { A = A -% 1u8; } }
        pub fn main() { f(); }
    "#;
    let stack = r#"
        target t : z80 {
            space MainRam @ 0x0100..0x7FFF;
            stack MainStack @ 0x7FFC..0x7FFF;
        }
        static mut A: u8 = 0u8;
        #[inline(never)] fn d() { A = A +% 1u8; }
        #[inline(never)] fn c() { d(); d(); A = A +% 1u8; }
        #[inline(never)] fn b() { c(); c(); A = A +% 1u8; }
        #[inline(never)] fn a() { b(); b(); A = A +% 1u8; }
        pub fn main() { a(); }
    "#;
    for (src, diagnostic) in [
        (cycles, "exceeds cycle budget"),
        (unbounded, "contains unbounded loop"),
        (stack, "exceeds stack `MainStack` budget (4 bytes)"),
    ] {
        let prog = aun_front::compile_str(0, src).expect("front");
        for opts in [CompileOptions::debug(), CompileOptions::release()] {
            let bin_err = aun_z80::compile_z80_with_options(&prog, &[], opts.clone()).unwrap_err();
            assert!(bin_err.contains(diagnostic), "bin: {bin_err}");
            let err = compile_z80_sdasz80("budget", &prog, opts).unwrap_err();
            assert!(err.contains(diagnostic), "sdasz80: {err}");
        }
    }
    // Accept sufficiently large limits as well as rejecting small ones.
    for src in [
        cycles.replace("10T", "10000T"),
        stack.replace("0x7FFC", "0x7F00"),
    ] {
        let prog = aun_front::compile_str(0, &src).expect("front");
        compile_z80_sdasz80("budget_ok", &prog, CompileOptions::release())
            .expect("adequate budget");
    }
}

#[test]
fn z80_e2e_issue88_sdasz80_requires_external_budget_contracts() {
    let source = |attr: &str, budget: u32| {
        format!(
            r#"
        extern "asm" {{ {attr} fn ext(); }}
        #[budget({budget}T)] pub fn f() {{ ext(); }}
        pub fn main() {{ f(); }}
    "#
        )
    };
    for attr in ["", "#[max_iters(8)]"] {
        let prog = aun_front::compile_str(0, &source(attr, 10000)).expect("front");
        let err = compile_z80_sdasz80("unknown", &prog, CompileOptions::release()).unwrap_err();
        assert!(err.contains("supply #[wcet(...)]"), "{err}");
    }
    let prog = aun_front::compile_str(0, &source("#[wcet(1200T)]", 100)).expect("front");
    let err = compile_z80_sdasz80("tight", &prog, CompileOptions::release()).unwrap_err();
    assert!(err.contains("exceeds cycle budget"), "{err}");
    let prog = aun_front::compile_str(0, &source("#[wcet(1200T)]", 2000)).expect("front");
    compile_z80_sdasz80("contract", &prog, CompileOptions::release()).expect("WCET contract");
    // An unavailable external body must not make a declared stack limit look verified.
    let src = format!(
        r#"
        target t : z80 {{
            space MainRam @ 0x0100..0x7FFF;
            stack MainStack @ 0x7E00..0x7FFF;
        }}
        {}
    "#,
        source("#[wcet(1200T)]", 2000)
    );
    let prog = aun_front::compile_str(0, &src).expect("front");
    let (_, _, stack) =
        compile_z80_sdasz80("unknown_stack", &prog, CompileOptions::release()).unwrap();
    assert!(stack.max_stack_bytes.is_none());
    assert!(stack.unknowns.iter().any(|unknown| unknown.symbol == "ext"));
    // Without a declared budget, external assembly remains usable without a contract.
    let prog = aun_front::compile_str(0, "extern \"asm\" { fn ext(); } pub fn main() { ext(); }")
        .expect("front");
    compile_z80_sdasz80("no_budget", &prog, CompileOptions::release()).expect("no budget");
}

#[test]
fn z80_e2e_issue86_nominal_enums_keep_integer_layout_and_asm_abi() {
    let src = r#"
        enum Sfx: u8 { None = 0, Flip = 7 }
        enum Code: u16 { Start = 257, Next = 258 }
        struct Packet { tag: Sfx, code: Code }
        static INIT: Packet = Packet { tag: Sfx::Flip, code: Code::Next };
        static mut RESULT: u16;
        extern "asm" { fn _echo(v: Sfx in A) -> Sfx in A; }
        fn get_code() -> Code { INIT.code }
        pub fn main() {
            let s: Sfx = _echo(INIT.tag);
            RESULT = (get_code() as u16) +% (s as u16);
        }
    "#;
    let p = aun_front::compile_str(0, src).expect("front");
    for opts in [CompileOptions::debug(), CompileOptions::release()] {
        let out = aun_z80::compile_z80_with_options(&p, &["_echo:\n ret\n"], opts).expect("z80");
        let mut cpu = Z80::new();
        let mut hal = MockHal::default();
        cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
            .copy_from_slice(&out.resident_bin);
        for g in &p.globals {
            if let Some(loc) = out.globals.iter().find(|o| o.name == g.name) {
                cpu.ram[loc.addr as usize..loc.addr as usize + g.init.len()]
                    .copy_from_slice(&g.init);
            }
        }
        cpu.call(&mut hal, out.symbols["main"], 0, 10000);
        let r = out
            .globals
            .iter()
            .find(|g| g.name == "RESULT")
            .unwrap()
            .addr;
        assert_eq!(u16::from_le_bytes([cpu.read8(r), cpu.read8(r + 1)]), 265);
    }
}

#[test]
fn z80_e2e_issue75_overlay_ptr_in_ix_abi() {
    let src = r#"
        target ovl_ix : z80 {
            space MainRam : flat @ 0x0100..0xBFFF;
            stack MainStack @ 0xBF00..0xBFFF;
            on_swap(ops: &const [LoadOp]) => copy_swap(ops);
        }

        struct Ball {
            x: i16,
            y: i16,
            vx: i16,
            vy: i16,
            flags: u8,
            pad: [u8; 24],
        }
        static mut BALLS: [Ball; 3] = [Ball { x: 0i16, y: 0i16, vx: 0i16, vy: 0i16, flags: 0u8, pad: [0u8; 24] }; 3];

        fn copy_swap(ops: &const [LoadOp]) {
            let _ = ops.len();
        }

        #[inline(never)]
        fn resident_bump(bi: u16) -> i16 {
            BALLS[bi].x = BALLS[bi].x +% BALLS[bi].vx;
            BALLS[bi].y = BALLS[bi].y +% BALLS[bi].vy;
            BALLS[bi].x +% BALLS[bi].y
        }

        #[inline(never)]
        fn stage1_check_target(bi: u16) -> i16 {
            BALLS[bi].vx = BALLS[bi].vx +% 1i16;
            BALLS[bi].vy = BALLS[bi].vy +% 2i16;
            BALLS[bi].x +% BALLS[bi].vx +% BALLS[bi].vy
        }

        #[inline(never)]
        fn stage1_driver(bi: u16) -> i16 {
            let a: i16 = stage1_check_target(bi);
            let b: i16 = resident_bump(bi);
            BALLS[bi].x = BALLS[bi].x +% 1i16;
            a +% b
        }

        machine Game {
            state Idle;
            #[swap_boundary]
            state Stage1;
            transitions {
                Idle -> Stage1;
                Stage1 -> Idle;
            }
            on Idle {}
            on Stage1 {
                fn step_ball(&mut self, bi: u16) -> i16 {
                    stage1_driver(bi)
                }
            }
        }
        static mut G: Game = Game::Idle;

        pub fn init_ball(bi: u16, x: i16, y: i16, vx: i16, vy: i16) {
            BALLS[bi].x = x;
            BALLS[bi].y = y;
            BALLS[bi].vx = vx;
            BALLS[bi].vy = vy;
        }

        pub fn resident_use(bi: u16) -> i16 {
            resident_bump(bi)
        }

        pub fn run_step(bi: u16) -> i16 {
            G.goto(Stage1);
            G.step_ball(bi)
        }
    "#;

    let prog = aun_front::compile_str(0, src).expect("front");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("z80 release");
    let ovl = out
        .overlays
        .iter()
        .find(|o| o.state_name.contains("Stage1"))
        .expect("Stage1 overlay");
    // Overlay caller `step_ball` has `IX = &BALLS[bi]` (via static-elem hoisting or forwarding):
    // both overlay->resident (`resident_bump__ix`) and same-overlay (`stage1_check_target`)
    // must receive `IX` directly without recomputing `bi * 33`.
    assert!(
        ovl.asm_listing.contains("call resident_bump__ix"),
        "overlay should call resident_bump__ix:\nRES:\n{}\nOVL:\n{}",
        out.asm_listing,
        ovl.asm_listing
    );
    let check_body = ovl
        .asm_listing
        .split("stage1_check_target:")
        .nth(1)
        .unwrap_or("")
        .split("\n\n")
        .next()
        .unwrap_or("");
    assert!(
        !check_body.contains("push ix") && !check_body.contains("add a, a"),
        "same-overlay private stage1_check_target should use direct IX-only fast ABI:\n{}",
        ovl.asm_listing
    );
}

#[test]
fn z80_e2e_issue152_secondary_overlay_origin_excludes_sibling_state_buffers() {
    // #152: Mutually exclusive sibling states with differently sized state_buffers in a
    // shared secondary space must compute each state's secondary overlay origin from only
    // the globals simultaneously live with that state (not the global max across siblings).
    let src = r#"
        target pc88_i152 : z80 {
            space MainRam : flat @ 0x0100..0x03FF;
            space HighMainRam : flat @ 0xC000..0xEFFF;
            stack MainStack @ 0xBF00..0xBFFF;
            on_swap(ops: &const [LoadOp]) => noop_swap(ops);
        }

        fn noop_swap(ops: &const [LoadOp]) {
            let _ = ops.len();
        }

        const BIG_LUT: [u8; 768] = [42u8; 768];

        machine Game {
            state Play {
                #[swap_boundary]
                state Stage1 {
                    static mut ANIM_PACK: [u8; 6656] in HighMainRam;
                }
                #[swap_boundary(MainRam, HighMainRam)]
                state Stage5A {
                    static mut ANIM_PACK: [u8; 2560] in HighMainRam;
                }
                initial Stage1;
            }
            initial Play;

            on Play::Stage1 {
                fn tick(&mut self) -> u8 {
                    ANIM_PACK[0u16] = 1u8;
                    ANIM_PACK[0u16]
                }
            }

            on Play::Stage5A {
                fn tick(&mut self) -> u8 {
                    ANIM_PACK[0u16] = BIG_LUT[0u16];
                    ANIM_PACK[0u16]
                }
            }
        }

        static mut G: Game;

        pub fn main_entry() -> u8 {
            G.goto(Play::Stage5A);
            G.tick()
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("compile_z80");
    let sec_blob = out
        .overlays
        .iter()
        .find(|b| b.state_name.contains("Stage5A") && b.space_name == "HighMainRam")
        .expect("Stage5A should spill into HighMainRam");
    assert_eq!(
        sec_blob.origin, 0xCA00,
        "Stage5A secondary overlay should start right after Stage5A::ANIM_PACK (0xC000 + 2560 = 0xCA00), not after sibling Stage1::ANIM_PACK (0xDA00); got 0x{:04X}",
        sec_blob.origin
    );
}

#[test]
fn z80_e2e_issue161_size_goal_shares_resident_memzero_across_overlays() {
    let src = r#"
        struct BigState {
            flag: u8 = 0u8,
            buf: [u8; 24],
            tail: u8 = 0u8,
        }
        static mut A_STATE: BigState;
        static mut B_STATE: BigState;
        static mut C_STATE: BigState;

        pub fn reset_a(v: u8) {
            A_STATE = BigState { flag: v, .. };
        }
        pub fn reset_b(v: u8) {
            B_STATE = BigState { flag: v, .. };
        }
        pub fn reset_c(v: u8) {
            C_STATE = BigState { flag: v, .. };
        }
        pub fn check() -> u8 {
            A_STATE.flag +% A_STATE.buf[12] +% B_STATE.flag +% B_STATE.buf[23] +% C_STATE.flag +% C_STATE.tail
        }
    "#;
    let mut prog_size = aun_front::compile_str(0, src).expect("front");
    prog_size.opt_goal = aun_ir::OptGoal::Size;
    let out_size = aun_z80::compile_z80_with_options(&prog_size, &[], CompileOptions::release())
        .expect("z80 size");

    let mut prog_speed = aun_front::compile_str(0, src).expect("front speed");
    prog_speed.opt_goal = aun_ir::OptGoal::Speed;
    let out_speed = aun_z80::compile_z80_with_options(&prog_speed, &[], CompileOptions::release())
        .expect("z80 speed");

    assert!(
        out_size.asm_listing.contains("__aun_memzero8"),
        "OptGoal::Size with 3 reset sites should emit shared __aun_memzero8:\n{}",
        out_size.asm_listing
    );
    assert!(
        !out_speed.asm_listing.contains("__aun_memzero8"),
        "OptGoal::Speed should keep inline ldir:\n{}",
        out_speed.asm_listing
    );
    assert!(
        out_size.resident_bin.len() <= out_speed.resident_bin.len(),
        "size mode ({} B) should be <= speed mode ({} B)",
        out_size.resident_bin.len(),
        out_speed.resident_bin.len()
    );

    // Execute on Z80 emulator: pre-fill RAM with 0xFF and verify all 3 resets zero the padding.
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out_size.code_origin as usize
        ..out_size.code_origin as usize + out_size.resident_bin.len()]
        .copy_from_slice(&out_size.resident_bin);
    for sym in ["A_STATE", "B_STATE", "C_STATE"] {
        let addr = out_size.symbols[sym] as usize;
        for b in &mut cpu.ram[addr..addr + 26] {
            *b = 0xFF;
        }
    }
    cpu.a = 3;
    cpu.call(&mut hal, out_size.symbols["reset_a"], 0, 20_000);
    cpu.a = 5;
    cpu.call(&mut hal, out_size.symbols["reset_b"], 0, 20_000);
    cpu.a = 7;
    cpu.call(&mut hal, out_size.symbols["reset_c"], 0, 20_000);
    cpu.call(&mut hal, out_size.symbols["check"], 0, 20_000);
    assert_eq!(cpu.a, 15);
}

#[test]
fn z80_e2e_issue159_cross_unit_extern_static_exports_global_in_sdasz80() {
    let owner_src = r#"
        target Demo : z80 {
            space MainRam @ 0xC000..0xFFFF;
            space HighMainRam @ 0xC600..0xCFFF;
        }
        #[export_asm_layout]
        static mut STAGE_TEXT_BUF: [u8; 16] in HighMainRam;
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
            static mut STAGE_TEXT_BUF: [u8; 16] in HighMainRam;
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

#[test]
fn z80_e2e_issue177_phase_a_asm_operands_labels_and_interpolation() {
    let src = r#"
        struct Ball {
            x: u8,
            y: u8,
            vx: u8,
        }

        const STEP_BONUS: u8 = 5u8;

        static mut G_BALL: Ball;

        pub fn main() -> u16 {
            G_BALL.x = 10u8;
            G_BALL.y = 20u8;
            G_BALL.vx = 4u8;
            let k: u8 = 3u8;
            let mut out_a: u8 = 0u8;
            let mut out_sz: u8 = 0u8;
            unsafe {
                asm!(
                    "; add vx + STEP_BONUS k times into A\n",
                    "ld b, a\n",
                    "ld a, ({G_BALL.vx})\n",
                    "ld c, a\n",
                    "xor a\n",
                    "1$:\n",
                    "add a, c\n",
                    "djnz 1$\n",
                    "add a, {STEP_BONUS}\n",
                    "ld l, {offset_of(Ball, vx)}\n",
                    "add a, l\n",
                    "ld l, {sizeof(Ball)}\n",
                    "jr .Ldone\n",
                    ".Ldone:\n",
                    in("a") k,
                    out("a") out_a,
                    out("l") out_sz,
                    clobbers(B, C, L, F),
                );
            }
            // out_a = 4 * 3 + 5 + offset_of(Ball, vx)=2 = 19 (0x13)
            // out_sz = sizeof(Ball) = 3 (0x03)
            return ((out_sz as u16) << 8u16) | (out_a as u16);
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front compile #177 Phase A");
    let out = compile_z80(&prog).expect("z80 compile #177 Phase A");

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
            "Z80 timeout on #177 Phase A:\n{}",
            out.asm_listing
        );
        cpu.step(&mut hal);
    }
    assert_eq!(
        cpu.hl(),
        0x0313,
        "Z80 mismatch on #177 Phase A:\n{}",
        out.asm_listing
    );
}

#[test]
fn z80_e2e_issue177_phase_c_naked_state_method_direct_dispatch() {
    let src = r#"
        struct Ball {
            x: u8,
            vx: u8,
        }

        #[dispatch(patchable)]
        machine Game {
            state Stage1;
            state Stage2;
            transitions {
                Stage1 -> Stage2;
            }
            on Stage1 {
                #[naked]
                #[stack(2)]
                #[wcet(60T)]
                fn step_ball_fast(b: &mut Ball in HL) -> u8 in A clobbers(A, C, H, L, F) {
                    asm!(
                        "ld c, (hl)\n",
                        "inc hl\n",
                        "ld a, (hl)\n",
                        "add a, c\n",
                        "dec hl\n",
                        "ld (hl), a\n",
                        "ret\n",
                    );
                }
            }
            on Stage2 {
                #[naked]
                #[stack(2)]
                #[wcet(60T)]
                fn step_ball_fast(b: &mut Ball in HL) -> u8 in A clobbers(A, C, H, L, F) {
                    asm!(
                        "ld c, (hl)\n",
                        "inc hl\n",
                        "ld a, (hl)\n",
                        "add a, a\n",
                        "add a, c\n",
                        "dec hl\n",
                        "ld (hl), a\n",
                        "ret\n",
                    );
                }
            }
        }

        static mut G_GAME: Game;
        static mut G_BALL: Ball;

        pub fn main() -> u16 {
            G_GAME = Game::new();
            G_BALL.x = 10u8;
            G_BALL.vx = 4u8;
            // Stage1: x = 10 + 4 = 14 (0x0E)
            let r1: u8 = G_GAME.step_ball_fast(&mut G_BALL);
            G_GAME.goto(Stage2);
            // Stage2: x = 14 + 2*4 = 22 (0x16)
            let r2: u8 = G_GAME.step_ball_fast(&mut G_BALL);
            ((r1 as u16) << 8u16) | (r2 as u16)
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front compile #177 Phase C");
    let out = compile_z80(&prog).expect("z80 compile #177 Phase C");
    assert!(
        out.asm_listing
            .contains("Game_disp_step_ball_fast:\n    jp Game__Stage1__step_ball_fast"),
        "SMC dispatch vector must jump directly to #[naked] state impl:\n{}",
        out.asm_listing
    );
    assert!(
        out.stack_analysis.max_stack_bytes.is_some(),
        "#[naked] state method with #[stack(2)] must remain stack-bounded, unknowns={:?}",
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
            "Z80 timeout on #177 Phase C:\n{}",
            out.asm_listing
        );
        cpu.step(&mut hal);
    }
    assert_eq!(
        cpu.hl(),
        0x0E16,
        "Z80 mismatch on #177 Phase C:\n{}",
        out.asm_listing
    );
}

#[test]
fn z80_e2e_issue179_overlay_pub_fn_called_only_from_linked_asm() {
    let ext_src = r#"
        .area _CODE
        .globl _a_step
_a_step::
        ld a, #1
        jp _a_on_hit
"#;
    for extra_attr in ["", "#[export_name(\"_a_on_hit\")]"] {
        let src = format!(
            r#"
            target t : z80 {{
                space MainRam @ 0x0100..0xBFFF;
                stack MainStack @ 0xBF80..0xBFFF;
                on_swap(ops: &const [LoadOp]) => swap(ops);
            }}
            fn swap(ops: &const [LoadOp]) {{ let _n: u16 = ops.len(); }}
            static mut HITS: u8 = 0u8;
            #[no_callback]
            extern "asm" {{
                #[overlay(M::A)]
                fn _a_step() clobbers(A, B, C, D, E, H, L, F);
            }}
            #[overlay(M::A)]
            fn a_helper() {{ HITS = HITS +% 1u8; }}
            #[overlay(M::A)]
            {extra_attr}
            pub fn a_on_hit(k: u8) {{
                HITS = HITS +% k;
                a_helper();
            }}
            machine M {{
                #[swap_boundary]
                state A;
                #[swap_boundary]
                state B;
                transitions {{ A -> B; B -> A; }}
                on A {{ fn step(&mut self) {{ _a_step(); }} }}
                on B {{ fn step(&mut self) {{}} }}
                initial A;
            }}
            static mut G_M: M = M::new();
            pub fn main() {{
                loop {{ G_M.step(); }}
            }}
        "#
        );
        let mut prog = aun_front::compile_str(0, &src).expect("front compile #179");
        let ext_syms: std::collections::HashSet<String> = ext_src
            .split(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
            .filter(|s| !s.is_empty() && !s.as_bytes()[0].is_ascii_digit())
            .map(str::to_string)
            .collect();
        let elim = aun_ir::opt::eliminate_dead_whole_program_bin(&mut prog, &ext_syms, None);
        assert!(
            !elim.iter().any(|e| e.name == "a_on_hit"),
            "issue #179 ({extra_attr}): a_on_hit must not be eliminated by DCE: {elim:?}"
        );
        let ext = aun_z80::ExternalAsm {
            name: "a.s".to_string(),
            source: ext_src.to_string(),
            owner_state: Some("M::A".to_string()),
            is_startup: false,
        };
        let out = aun_z80::compile_z80_with_external_asms(&prog, &[ext], CompileOptions::release())
            .unwrap_or_else(|e| panic!("issue #179 ({extra_attr}) compile failed: {e}"));
        assert!(
            !out.symbols.contains_key("a_on_hit"),
            "issue #179 ({extra_attr}): #[overlay(M::A)] a_on_hit must be placed in M::A overlay, not Resident"
        );
    }
}

#[test]
fn z80_e2e_issue180_multi_space_spilled_fn_calls_primary_overlay_asm() {
    // Primary space `MainRam` is tightly sized so `enter_stage_asm` (which calls
    // `[overlay_asm]` symbol `_stage5a_phys_enter` residing in primary `MainRam`)
    // spills into secondary space `HighMainRam`.
    let src = r#"
        target t : z80 {
            space MainRam @ 0x0100..0x0228;
            space HighMainRam @ 0xD000..0xDFFF;
            stack MainStack @ 0xBF80..0xBFFF;
            on_swap(ops: &const [LoadOp]) => swap(ops);
        }
        fn swap(ops: &const [LoadOp]) { let _n: u16 = ops.len(); }

        static mut ACC: u8 = 0u8;

        #[no_callback]
        extern "asm" {
            #[overlay(Game::Stage5A)]
            fn _stage5a_phys_enter() clobbers(A, H, L);
        }

        #[overlay(Game::Stage5A)]
        #[inline(never)]
        fn big_stage5a_helper(x: u8) -> u8 {
            _stage5a_phys_enter();
            let mut a: u8 = x +% 1u8;
            a = a +% 2u8;
            a = a +% 3u8;
            a = a +% 4u8;
            a = a +% 5u8;
            a = a +% 6u8;
            a = a +% 7u8;
            a = a +% 8u8;
            ACC = ACC +% a;
            a
        }

        machine Game {
            #[swap_boundary(MainRam, HighMainRam)]
            state Stage5A;
            #[swap_boundary(MainRam, HighMainRam)]
            state Stage5B;
            transitions { Stage5A -> Stage5B; Stage5B -> Stage5A; }
            on Stage5A {
                fn enter_stage_asm(&mut self) {
                    _stage5a_phys_enter();
                    let _r: u8 = big_stage5a_helper(1u8);
                }
            }
            on Stage5B {
                fn enter_stage_asm(&mut self) {}
            }
            initial Stage5A;
        }

        static mut G_GAME: Game = Game::new();

        pub fn main() {
            loop { G_GAME.enter_stage_asm(); }
        }
    "#;
    // Pad the `[overlay_asm]` in `MainRam` so `MainRam` cannot hold both the `.s`
    // and `big_stage5a_helper`, forcing `big_stage5a_helper` (which calls `_stage5a_phys_enter`)
    // to spill into `HighMainRam`.
    let mut ext_src = String::from(
        "        .area _CODE\n        .globl _stage5a_phys_enter\n_stage5a_phys_enter::\n",
    );
    for _ in 0..240 {
        ext_src.push_str("        nop\n");
    }
    ext_src.push_str("        ret\n");

    let prog = aun_front::compile_str(0, src).expect("front compile #180");
    let ext = aun_z80::ExternalAsm {
        name: "stage5a_phys.s".to_string(),
        source: ext_src,
        owner_state: Some("Game::Stage5A".to_string()),
        is_startup: false,
    };
    let out = aun_z80::compile_z80_with_external_asms(
        &prog,
        &[ext],
        CompileOptions {
            ram_base: 0xC000,
            ..CompileOptions::release()
        },
    )
    .expect("issue #180: multi-space spilled fn calling primary [overlay_asm] must link cleanly");
    assert!(
        out.overlays
            .iter()
            .any(|ov| ov.space_name == "HighMainRam" && !ov.bin.is_empty()),
        "expected Stage5A to spill at least one fn into HighMainRam"
    );
}

#[test]
fn z80_e2e_issue179_probe_blob_emits_overlay_pub_fn_aliases() {
    // Regression for reopened #179: when a machine has a multi-space sibling state
    // (`#[swap_boundary(MainRam, HighMainRam)]`), `probe_blob` assembles overlay blobs
    // during multi-space spill sizing and must inject `ovl_fn_aliases` (`_name` and
    // `#[export_name]`) before assembling `[overlay_asm]`.
    let src = r#"
        target t : z80 {
            space MainRam     @ 0x0100..0x0600;
            space HighMainRam @ 0xD800..0xDFFF;
            stack MainStack   @ 0xBF80..0xBFFF;
            on_swap(ops: &const [LoadOp]) => swap(ops);
        }
        fn swap(ops: &const [LoadOp]) { let _n: u16 = ops.len(); }
        static mut HITS: u8 = 0u8;

        #[no_callback]
        extern "asm" {
            #[overlay(Game::Play::Stage1)]
            fn _s1_step() clobbers(A, B, C, D, E, H, L, F);
        }

        #[overlay(Game::Play::Stage1)]
        pub fn stage1_asm_on_target_hit(v: u8) {
            HITS = HITS +% v;
        }

        #[overlay(Game::Play::Stage1)]
        #[export_name("_stage1_exp_hit")]
        pub fn stage1_exp_hit_impl(v: u8) {
            HITS = HITS +% v;
        }

        machine Game {
            state Boot;
            state Play {
                #[swap_boundary]
                state Stage1;
                #[swap_boundary(MainRam, HighMainRam)]
                state Stage5A;
            }
            transitions {
                Boot -> Play::Stage1;
                Boot -> Play::Stage5A;
                Play::Stage1 -> Play::Stage5A;
            }
            on Boot {
                fn go(&mut self) { goto Play::Stage1; }
                fn go5a(&mut self) { goto Play::Stage5A; }
                fn tick(&mut self) {}
            }
            on Play::Stage1 {
                fn go(&mut self) {}
                fn go5a(&mut self) { goto Play::Stage5A; }
                fn tick(&mut self) { unsafe { _s1_step(); } }
            }
            on Play::Stage5A {
                fn go(&mut self) {}
                fn go5a(&mut self) {}
                fn tick(&mut self) { HITS = HITS +% 1u8; }
            }
        }

        static mut G: Game = Game::Boot;
        pub fn main() -> u8 {
            G.go();
            G.tick();
            G.go5a();
            G.tick();
            HITS
        }
    "#;
    let ext = aun_z80::ExternalAsm {
        name: "stage1_phys.s".to_string(),
        source: r#"
            .area _CODE
            .globl _s1_step
        _s1_step::
            ld a, #3
            call _stage1_asm_on_target_hit
            ld a, #4
            jp _stage1_exp_hit
        "#
        .to_string(),
        owner_state: Some("Game::Play::Stage1".to_string()),
        is_startup: false,
    };
    let prog = aun_front::compile_str(0, src).expect("front compile #179 probe_blob");
    let out = aun_z80::compile_z80_with_external_asms(
        &prog,
        &[ext],
        CompileOptions {
            ram_base: 0xC000,
            ..CompileOptions::release()
        },
    )
    .expect("reopened #179: probe_blob must emit overlay pub fn and #[export_name] aliases");
    assert!(
        out.overlays
            .iter()
            .any(|ov| ov.state_name == "Play::Stage1"),
        "expected Play::Stage1 overlay"
    );
}

#[test]
fn z80_e2e_issue193_smc_dispatch_binds_directly_to_tail_called_extern_asm() {
    let src = r#"
        extern "asm" {
            #[stack(2)]
            #[wcet(20T)]
            fn _asm_step_s1(x: u8 in A) -> u8 in A clobbers(A, F);
            #[stack(2)]
            #[wcet(20T)]
            fn _asm_step_s2(x: u8 in A) -> u8 in A clobbers(A, F);
        }

        #[dispatch(patchable)]
        machine Stage {
            state S1;
            state S2;
            transitions {
                S1 -> S2;
                S2 -> S1;
            }
            on S1 {
                fn step(&mut self, x: u8) -> u8 {
                    _asm_step_s1(x)
                }
            }
            on S2 {
                #[naked]
                #[stack(2)]
                #[wcet(20T)]
                fn step(x: u8 in A) -> u8 in A clobbers(A, F) {
                    asm!("jp {_asm_step_s2}\n");
                }
            }
        }

        static mut G_STAGE: Stage;

        pub fn main() -> u8 {
            G_STAGE = Stage::new();
            let a: u8 = G_STAGE.step(10u8); // S1: 10 + 1 = 11
            if a != 11u8 { return 1u8; }
            G_STAGE.goto(S2);
            let b: u8 = G_STAGE.step(10u8); // S2: 10 + 5 = 15
            if b != 15u8 { return 2u8; }
            G_STAGE.goto(S1);
            let c: u8 = G_STAGE.step(20u8); // S1: 20 + 1 = 21
            if c != 21u8 { return 3u8; }
            0u8
        }
    "#;
    let ext = aun_z80::ExternalAsm {
        name: "stage_ext.s".to_string(),
        source: r#"
            .area _CODE
            .globl _asm_step_s1
            .globl _asm_step_s2
        _asm_step_s1::
            inc a
            ret
        _asm_step_s2::
            add a, #5
            ret
        "#
        .to_string(),
        owner_state: None,
        is_startup: false,
    };
    let prog = aun_front::compile_str(0, src).expect("front compile #193");
    let out = aun_z80::compile_z80_with_external_asms(&prog, &[ext], CompileOptions::release())
        .expect("z80 compile #193");
    assert!(
        out.asm_listing
            .contains("Stage_disp_step:\n    jp _asm_step_s1"),
        "issue #193: initial SMC dispatch vector must jump directly to _asm_step_s1:\n{}",
        out.asm_listing
    );
    assert!(
        !out.asm_listing.contains("Stage__S1__step:")
            && !out.asm_listing.contains("Stage__S2__step:"),
        "issue #193: redundant 3-byte forwarding stubs must be omitted:\n{}",
        out.asm_listing
    );
    assert!(
        out.asm_listing.contains("_asm_step_s2"),
        "issue #193: SMC transition/table must reference _asm_step_s2 directly:\n{}",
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
        assert!(cpu.steps < 50_000, "Z80 timeout on #193");
        cpu.step(&mut hal);
    }
    assert_eq!(cpu.a, 0, "issue #193 runtime failed at step {}", cpu.a);
}
