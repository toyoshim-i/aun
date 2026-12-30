use super::*;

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
                    transit B {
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
            tr.transit(A { seed: seed_init });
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

        impl App::InGame {
            extern "asm" {
                fn ext_ingame_bonus() -> u8 in A clobbers(AF);
            }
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
                fn tick(&mut self) {
                    transit Attack { dmg: self.ticks +% 5u8 };
                }
                fn damage(&self) -> u8 { 0u8 }
            }
            on Attack {
                fn tick(&mut self) {}
                fn damage(&self) -> u8 {
                    self.dmg
                }
            }
        }

        machine App {
            state Title { cursor: u8 };

            #[swap_boundary]
            state InGame {
                score: u16,
                #[space(HighMainRam)]
                static mut INGAME_BUF: [u8; 4];

                #[swap_boundary]
                state Stage1 {
                    hp: u8,
                    #[space(HighMainRam)]
                    static mut S1_BUF: [u8; 4];
                };
                #[swap_boundary]
                state Stage2 {
                    wave: u8,
                    #[space(HighMainRam)]
                    static mut S2_BUF: [u8; 4];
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
                    boss.tick();
                    let b: u8 = boss.damage();
                    let bonus: u8 = ext_ingame_bonus();
                    self.add_shared((b as u16) +% (bonus as u16));
                    log_step(210u16 +% (INGAME_BUF[0] as u16) +% (S1_BUF[0] as u16));
                    transit InGame::Stage2 { wave: 7u8 };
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
            app.transit(InGame::Stage1 { score: 20u16, hp: 3u8 });
            // 2. Stage1::update calls BossAi + ext_ingame_bonus, then tail-jumps to Stage2!
            app.update();
            // 3. Now in Stage2: run Stage2::update, then return to Title!
            app.update();
            app.transit(Title { cursor: 1u8 });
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
        .or_else(|| loop_asm.split_once("sum_ball_in_loop_bb1:"))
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
#[export("_custom_state")]
pub static mut STATE: u8 = 0x05u8;
pub static mut BASE_VAL: u16 = 0x0100u16;

#[export("_stage1_on_target_hit")]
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
            m.transit(Active::Sub1 {});
            let r1: u16 = m.eval(2u8);
            let r2: u16 = m.eval(4u8);
            m.transit(Active::Sub2 {});
            let r3: u16 = m.eval(5u8);
            m.transit(Ready {});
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

        impl Game::Stage2 {
            extern "asm" {
                fn _s2_asm_touch() clobbers(AF, HL);
            }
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
                #[space(HighMainRam)]
                static mut S1_STATE: Stage1State;
            }

            #[swap_boundary]
            state Stage2 {
                #[zero_on_enter]
                #[export_asm_layout]
                #[space(HighMainRam)]
                static mut S2_STATE: Stage2State;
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
            GAME.transit(Stage2 {});
            let obs0: u16 = OBS_BEFORE_ENTER;
            let sum1: u16 = GAME.touch_and_sum();

            GAME.transit(Stage1 { dummy: 1u8 });
            GAME.dirty_high_ram();

            OBS_BEFORE_ENTER = 0x7777u16;
            GAME.transit(Stage2 {});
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
fn z80_e2e_issue482_and_483_naked_overlay_const_and_state_static_interp() {
    let src = r#"
        target t : z80 {
            space MainRam   @ 0x0100..0x9FFF;
            stack MainStack @ 0x9E00..0x9FFF;
            on_swap(ops: &const [LoadOp]) => app_swap(ops);
        }
        fn app_swap(ops: &const [LoadOp]) {}

        struct St { a: u8, b: u16 }
        const ASM_ONLY_LUT: [u8; 64] = [7u8; 64];
        const AUN_USED_LUT: [u8; 64] = [9u8; 64];

        impl App::Stage1 {
            #[naked]
            fn stage1_lookup(i: u8 in A) -> u8 in A clobbers(A, D, E, H, L, F) {
                unsafe {
                    asm!(
                        "ld hl, {ASM_ONLY_LUT}",
                        "ld e, a",
                        "ld d, #0",
                        "add hl, de",
                        "ld a, ({App::Stage1::S1.b})",
                        "ld a, ({S1.b})",
                        "ld a, (hl)",
                        "ret",
                    );
                }
            }
        }

        machine App {
            state Title;
            #[swap_boundary]
            state Stage1 { static mut S1: St; }
            #[swap_boundary]
            state Stage2;
            transitions { Title -> Stage1; Stage1 -> Stage2; Stage2 -> Title; }
            on Stage1 {
                fn step(&mut self, i: u8) -> u8 {
                    S1.b = 0x1234u16;
                    stage1_lookup(i) +% AUN_USED_LUT[i]
                }
            }
            on Stage2 { fn step(&mut self, i: u8) -> u8 { i } }
            on Title { fn step(&mut self, i: u8) -> u8 { i } }
        }

        static mut G_APP: App = App::Title;
        pub fn main() {
            let mut i: u8 = 0u8;
            loop {
                i = G_APP.step(i);
                G_APP.transit(Stage1);
            }
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front compile #482/#483");
    let out = aun_z80::compile_z80_with_external_asms(
        &prog,
        &[],
        CompileOptions {
            ram_base: 0xC000,
            ..CompileOptions::release()
        },
    )
    .expect("z80 compile #482/#483");
    let report = &out.memory_report;
    let res_has_asm_lut = report.resident_all.iter().any(|s| s.name == "ASM_ONLY_LUT");
    assert!(
        !res_has_asm_lut,
        "issue #482: ASM_ONLY_LUT must not be placed in Resident:\n{}",
        aun_z80::format_memory_report(report)
    );
    let stage1 = report
        .overlays
        .iter()
        .find(|o| o.state_name == "App::Stage1")
        .expect("App::Stage1 overlay");
    assert!(
        stage1.all_symbols.iter().any(|s| s.name == "ASM_ONLY_LUT"),
        "issue #482: ASM_ONLY_LUT must be placed in App::Stage1 overlay:\n{}",
        aun_z80::format_memory_report(report)
    );
}

#[test]
fn z80_e2e_issue541_external_impl_machine_on_blocks_overlays_and_execution() {
    let src = r#"
        target t : z80 {
            space MainRam @ 0x0100..0xBFFF;
            stack MainStack @ 0xBF80..0xBFFF;
            on_swap(ops: &const [LoadOp]) => swap(ops);
        }
        fn swap(ops: &const [LoadOp]) { let _n: u16 = ops.len(); }

        mod game {
            #[dispatch(patchable)]
            pub machine Game {
                acc: u16,
                state Title;
                state Play {
                    #[swap_boundary]
                    state Stage1;
                    #[swap_boundary]
                    state Stage2;
                    initial Stage1;
                }
                transitions {
                    Title -> Play::Stage1;
                    Play::Stage1 -> Play::Stage2;
                    Play::Stage2 -> Title;
                }
                on Title {
                    fn step(&mut self) -> u16 { self.acc }
                }
                initial Title;
            }
        }

        mod stage1_a {
            use super::game::Game;
            impl Game {
                on Play::Stage1 {
                    fn step(&mut self) -> u16 {
                        self.acc = self.acc +% 10u16;
                        self.bonus()
                    }
                }
            }
        }

        mod stage1_b {
            use super::game::Game;
            impl Game {
                on Play::Stage1 {
                    fn bonus(&mut self) -> u16 {
                        self.acc +% 5u16
                    }
                }
            }
        }

        mod stage2 {
            use super::game::Game;
            impl Game {
                on Play::Stage2 {
                    fn step(&mut self) -> u16 {
                        self.acc = self.acc +% 100u16;
                        self.acc
                    }
                    fn bonus(&mut self) -> u16 { 0u16 }
                }
                on Title {
                    fn bonus(&mut self) -> u16 { 0u16 }
                }
            }
        }

        static mut G: game::Game = game::Game::Title;

        pub fn main() -> u16 {
            let r0: u16 = G.step();
            G.transit(Play::Stage1);
            let r1: u16 = G.step();
            G.transit(Play::Stage2);
            let r2: u16 = G.step();
            r0 +% r1 +% r2
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front compile #541");
    let out = aun_z80::compile_z80_with_external_asms(
        &prog,
        &[],
        CompileOptions {
            ram_base: 0xC000,
            ..CompileOptions::release()
        },
    )
    .expect("z80 compile #541");
    let report = &out.memory_report;
    let s1 = report
        .overlays
        .iter()
        .find(|o| o.state_name == "game__Game::Play::Stage1")
        .expect("Play::Stage1 overlay");
    assert!(
        s1.all_symbols
            .iter()
            .any(|s| s.name == "game__Game__Play__Stage1__step"),
        "stage1_a step must be placed in Play::Stage1 overlay:\n{}",
        aun_z80::format_memory_report(report)
    );
    assert!(
        s1.all_symbols
            .iter()
            .any(|s| s.name == "game__Game__Play__Stage1__bonus"),
        "stage1_b bonus must be placed in Play::Stage1 overlay:\n{}",
        aun_z80::format_memory_report(report)
    );
    let s2 = report
        .overlays
        .iter()
        .find(|o| o.state_name == "game__Game::Play::Stage2")
        .expect("Play::Stage2 overlay");
    assert!(
        s2.all_symbols
            .iter()
            .any(|s| s.name == "game__Game__Play__Stage2__step"),
        "stage2 step must be placed in Play::Stage2 overlay:\n{}",
        aun_z80::format_memory_report(report)
    );

    // Also verify end-to-end execution without swap_boundary overlays on the Z80 emulator!
    let exec_src = src.replace("#[swap_boundary]", "");
    let exec_prog = aun_front::compile_str(0, &exec_src).expect("front compile #541 exec");
    let exec_out = aun_z80::compile_z80_with_external_asms(
        &exec_prog,
        &[],
        CompileOptions {
            code_origin: 0x0100,
            ram_base: 0xC000,
            ..CompileOptions::release()
        },
    )
    .expect("z80 compile #541 exec");
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[exec_out.code_origin as usize
        ..exec_out.code_origin as usize + exec_out.resident_bin.len()]
        .copy_from_slice(&exec_out.resident_bin);
    let main_addr = *exec_out.symbols.get("main").expect("main sym");
    cpu.sp = 0xF000;
    cpu.write8(0xFFFF, 0x76);
    cpu.push16(0xFFFF);
    cpu.pc = main_addr;
    cpu.halted = false;
    while !cpu.halted {
        assert!(cpu.steps < 50_000, "Z80 step timeout");
        cpu.step(&mut hal);
    }
    // r0 = 0, Stage1: acc=10, bonus=15 -> r1=15, Stage2: acc=110 -> r2=110. Total = 125.
    assert_eq!(
        cpu.hl(),
        125,
        "expected 0 + 15 + 110 = 125, got {}",
        cpu.hl()
    );
}

#[test]
fn z80_e2e_issue542_asm_machine_method_dispatch_executes_and_retains_slot() {
    // Verbatim #542 scenario (no Aun calls to G.step — only `asm!("call {M::step}")`),
    // plus cross-module `impl Machine` (#541) with both `#[naked]` and 0-arg void handlers.
    let src = r#"
        target t : z80 {
            space MainRam @ 0x0100..0xBFFF;
            stack MainStack @ 0xBF80..0xBFFF;
        }

        static mut ACC: u8 = 0u8;

        mod game {
            #[dispatch(patchable)]
            pub machine Game {
                state A;
                state B;
                transitions { A -> B; B -> A; }
                initial A;
            }
        }

        mod handlers_a {
            use super::game::Game;
            impl Game {
                on A {
                    #[naked]
                    fn step(x: u16 in HL) -> u16 in HL {
                        asm!("inc hl", "ret")
                    }
                    fn bump() {
                        super::ACC = super::ACC +% 10u8;
                    }
                }
            }
        }

        mod handlers_b {
            use super::game::Game;
            impl Game {
                on B {
                    #[naked]
                    fn step(x: u16 in HL) -> u16 in HL {
                        asm!("dec hl", "ret")
                    }
                    fn bump() {
                        super::ACC = super::ACC +% 20u8;
                    }
                }
            }
        }

        mod asm_caller {
            use super::game::Game;
            #[naked]
            pub fn call_step() -> u16 in HL {
                asm!("ld hl, 3", "call {Game::step}", "ret")
            }
            pub fn call_bump() {
                unsafe {
                    asm!("call {Game::bump}", clobbers(AF, BC, DE, HL, IX, IY));
                }
            }
        }

        static mut G: game::Game = game::Game::A;

        pub fn main() -> u16 {
            asm_caller::call_bump();
            let a: u16 = asm_caller::call_step();
            G.transit(B);
            asm_caller::call_bump();
            let b: u16 = asm_caller::call_step();
            a +% b +% (ACC as u16)
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front compile #542");
    let out = aun_z80::compile_z80_with_external_asms(
        &prog,
        &[],
        CompileOptions {
            code_origin: 0x0100,
            ram_base: 0xC000,
            ..CompileOptions::release()
        },
    )
    .expect("z80 compile #542");
    assert!(
        out.symbols.contains_key("game__Game_disp_step"),
        "expected game__Game_disp_step symbol in output"
    );
    assert!(
        out.symbols.contains_key("game__Game_disp_bump"),
        "expected game__Game_disp_bump symbol in output"
    );

    // Also verify sdasz80 backend emission succeeds cleanly.
    let (s_asm, _, _) = aun_z80::compile_z80_sdasz80("issue542", &prog, CompileOptions::release())
        .expect("sdasz80 compile #542");
    assert!(
        s_asm.contains("call game__Game_disp_step") && s_asm.contains("game__Game_disp_step:"),
        "expected dispatch call and label in sdasz80 output"
    );

    // Execute on Z80 emulator:
    // State A: bump (+10), step(3) = 4.
    // transit(B) patches dispatch stubs.
    // State B: bump (+20 -> ACC=30), step(3) = 2.
    // Total: 4 + 2 + 30 = 36.
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    let main_addr = *out.symbols.get("main").expect("main sym");
    cpu.sp = 0xF000;
    cpu.write8(0xFFFF, 0x76);
    cpu.push16(0xFFFF);
    cpu.pc = main_addr;
    cpu.halted = false;
    while !cpu.halted {
        assert!(cpu.steps < 50_000, "Z80 step timeout");
        cpu.step(&mut hal);
    }
    assert_eq!(cpu.hl(), 36, "expected 4 + 2 + 30 = 36, got {}", cpu.hl());
}

#[test]
fn z80_e2e_issue543_non_naked_register_abi_machine_method_from_asm() {
    // Tests #543:
    // 1. Verbatim `on_nudge(dir: i8 in A)` called from BOTH Aun (`G.on_nudge`) and `asm!`.
    // 2. 2-arg non-void `calc(a: u16 in HL, b: u8 in E) -> u16 in HL` called ONLY from `asm!`
    //    (0 Aun call sites, verifying `smc_self_dropped` and `uses_reg_param1` stay pinned).
    // 3. Pointer param `touch(p: &mut u8 in HL)` called ONLY from `asm!`
    //    (verifying `ix_in_reg` is NOT hijacked to `IX`).
    let src = r#"
        target t : z80 {
            space MainRam @ 0x0100..0xBFFF;
            stack MainStack @ 0xBF80..0xBFFF;
        }

        static mut NUDGE_ACC: u8 = 0u8;
        static mut CELL: u8 = 0u8;

        #[dispatch(patchable)]
        machine M {
            state A;
            state B;
            initial A;
            transitions { A -> B; B -> A; }
            on A {
                fn on_nudge(_dir: i8 in A) {}
                fn calc(a: u16 in HL, b: u8 in E) -> u16 in HL {
                    a +% (b as u16)
                }
                fn touch(p: &mut u8 in HL) {
                    *p = *p +% 2u8;
                }
            }
            on B {
                fn on_nudge(dir: i8 in A) {
                    if dir > 0i8 {
                        NUDGE_ACC = NUDGE_ACC +% (dir as u8);
                    } else if dir < 0i8 {
                        NUDGE_ACC = NUDGE_ACC +% 10u8;
                    }
                }
                fn calc(a: u16 in HL, b: u8 in E) -> u16 in HL {
                    a -% (b as u16)
                }
                fn touch(p: &mut u8 in HL) {
                    *p = *p +% 5u8;
                }
            }
        }

        static mut G: M = M::A;

        #[naked]
        pub fn asm_nudge(dir: i8 in A) clobbers(A, B, C, D, E, H, L, IX, IY, F) {
            asm!("call {M::on_nudge}", "ret")
        }

        #[naked]
        pub fn asm_calc(a: u16 in HL, b: u8 in E) -> u16 in HL
            clobbers(A, B, C, D, E, H, L, IX, IY, F)
        {
            asm!("call {M::calc}", "ret")
        }

        #[naked]
        pub fn asm_touch() clobbers(A, B, C, D, E, H, L, IX, IY, F) {
            asm!("ld hl, {CELL}", "call {M::touch}", "ret")
        }

        pub fn main() -> u16 {
            CELL = 1u8;
            // State A: on_nudge is no-op, calc(20, 4) = 24, touch: CELL = 1 + 2 = 3.
            G.on_nudge(3i8);
            asm_nudge(5i8);
            let r0: u16 = asm_calc(20u16, 4u8);
            asm_touch();

            // Transition A -> B: patches M_disp_on_nudge, M_disp_calc, M_disp_touch.
            G.transit(B);

            // State B: G.on_nudge(2) -> +2, asm_nudge(-1) -> +10 => NUDGE_ACC = 12.
            // calc(20, 4) = 16, touch: CELL = 3 + 5 = 8.
            G.on_nudge(2i8);
            asm_nudge(-1i8);
            let r1: u16 = asm_calc(20u16, 4u8);
            asm_touch();

            // Expected: r0 (24) + r1 (16) + NUDGE_ACC (12) + CELL (8) = 60.
            r0 +% r1 +% (NUDGE_ACC as u16) +% (CELL as u16)
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front compile #543");
    let out = aun_z80::compile_z80_with_external_asms(
        &prog,
        &[],
        CompileOptions {
            code_origin: 0x0100,
            ram_base: 0xC000,
            ..CompileOptions::release()
        },
    )
    .expect("z80 compile #543");

    // Verify sdasz80 backend emission as well.
    let (s_asm, _, _) = aun_z80::compile_z80_sdasz80("issue543", &prog, CompileOptions::release())
        .expect("sdasz80 compile #543");
    assert!(
        s_asm.contains("call M_disp_on_nudge") && s_asm.contains("call M_disp_calc"),
        "expected dispatch calls in sdasz80 output"
    );

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    let main_addr = *out.symbols.get("main").expect("main sym");
    cpu.sp = 0xF000;
    cpu.write8(0xFFFF, 0x76);
    cpu.push16(0xFFFF);
    cpu.pc = main_addr;
    cpu.halted = false;
    while !cpu.halted {
        assert!(cpu.steps < 50_000, "Z80 step timeout");
        cpu.step(&mut hal);
    }
    assert_eq!(
        cpu.hl(),
        60,
        "expected 24 + 16 + 12 + 8 = 60, got {}",
        cpu.hl()
    );
}

#[test]
fn issue971_hsm_dispatch_return_state_helper_and_export_asm_layout_finite_proofs() {
    let src = r#"
enum AppMode : u8 { Oped = 0, AnimTest = 1, Play = 2 }
enum AtkMode : u8 { Idle = 0, Fire = 1, Cooldown = 2 }

struct StageState {
    atk_mode: AtkMode,
    ticks: u8,
}

#[dispatch(patchable)]
machine Game {
    state Oped;
    state AnimTest;
    state Play {
        #[zero_on_enter]
        #[export_asm_layout("S5B")]
        static mut S5B_STATE: StageState;
    }
    transitions {
        Oped -> Play; Oped -> AnimTest;
        AnimTest -> Oped; AnimTest -> Play;
        Play -> Oped; Play -> AnimTest;
    }
    on Oped { fn app_run(&mut self) -> AppMode { AppMode::Play } }
    on AnimTest { fn app_run(&mut self) -> AppMode { AppMode::Oped } }
    on Play {
        fn app_run(&mut self) -> AppMode {
            if step_primary(&mut S5B_STATE) == 10u8 { AppMode::AnimTest } else { AppMode::Oped }
        }
    }
    initial Oped;
}

impl Game::Play {
    #[inline(never)]
    fn step_primary(s: &mut StageState) -> u8 {
        if s.ticks == 0u8 { s.atk_mode = AtkMode::Fire; s.ticks = 1u8; }
        match s.atk_mode {
            AtkMode::Idle => 1u8,
            AtkMode::Fire => 10u8,
            AtkMode::Cooldown => 20u8,
        }
    }
}

static mut G_GAME: Game = Game::new();
static mut ACC: u8 = 0u8;

#[inline(never)]
fn go_app_mode(m: AppMode) {
    match m {
        AppMode::Oped => {
            ACC = ACC +% 1u8;
            match G_GAME { Oped => {} AnimTest => { G_GAME.transit(Oped); } Play => { G_GAME.transit(Oped); } }
        }
        AppMode::AnimTest => {
            ACC = ACC +% 2u8;
            match G_GAME { Oped => { G_GAME.transit(AnimTest); } AnimTest => {} Play => { G_GAME.transit(AnimTest); } }
        }
        AppMode::Play => {
            ACC = ACC +% 4u8;
            match G_GAME { Oped => { G_GAME.transit(Play); } AnimTest => { G_GAME.transit(Play); } Play => {} }
        }
    }
}

pub fn main() -> u8 {
    let mut mode: AppMode = AppMode::Oped;
    let mut i: u8 = 0u8;
    while i < 3u8 {
        go_app_mode(mode);
        mode = G_GAME.app_run();
        i = i +% 1u8;
    }
    ACC
}
"#;
    let prog = aun_front::compile_str(0, src).expect("front compile #971");
    let opts = CompileOptions {
        code_origin: 0x0100,
        ram_base: 0xC000,
        ..CompileOptions::release()
    };

    // 1. Pure-Aun whole-program bin: HSM dispatch return union + state helper + unreferenced
    // #[export_asm_layout] global eliminate every InvalidEnum panic call.
    let out_pure =
        aun_z80::compile_z80_with_external_asms(&prog, &[], opts.clone()).expect("z80 #971 pure");
    assert!(
        !out_pure.asm_listing.contains("call __aun_panic"),
        "issue #971: expected zero InvalidEnum panic calls in pure-Aun release bin:\n{}",
        out_pure.asm_listing
    );

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out_pure.code_origin as usize
        ..out_pure.code_origin as usize + out_pure.resident_bin.len()]
        .copy_from_slice(&out_pure.resident_bin);
    cpu.call(&mut hal, out_pure.symbols["__aun_start"], 0, 100_000);
    // Iter 0: Oped (+1) -> app_run returns Play
    // Iter 1: Play (+4) -> app_run calls step_primary (Fire -> 10) -> returns AnimTest
    // Iter 2: AnimTest (+2) -> total = 7
    assert_eq!(cpu.a, 7u8, "issue #971 runtime mismatch");

    // 2. Whole-program bin with an external `.s` referencing `S5B_OFF_ATK_MODE` must keep the
    // trap on `S5B_STATE.atk_mode` (soundness against external asm mutation).
    let ext = aun_z80::ExternalAsm {
        name: "mutator.s".into(),
        source: "ext_touch:\n    ld hl, S5B_STATE + S5B_OFF_ATK_MODE\n    ret\n".into(),
        is_startup: false,
        owner_state: None,
    };
    let out_ext =
        aun_z80::compile_z80_with_external_asms(&prog, &[ext], opts).expect("z80 #971 ext");
    assert!(
        out_ext.asm_listing.contains("call __aun_panic"),
        "issue #971: external .s touching S5B_STATE must preserve InvalidEnum trap:\n{}",
        out_ext.asm_listing
    );

    // 3. Separate-compilation `--format sdasz80` cannot inspect external `.s` units, so
    // `#[export_asm_layout]` globals remain conservatively excluded.
    let (s_asm, _, _) = aun_z80::compile_z80_sdasz80("issue971", &prog, CompileOptions::release())
        .expect("sdasz80 #971");
    assert!(
        s_asm.contains("call __aun_panic"),
        "issue #971: sdasz80 separate build must conservatively preserve trap on #[export_asm_layout] global:\n{s_asm}"
    );
}
