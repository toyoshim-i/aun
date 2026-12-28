use super::*;
use crate::memory::{SparseMemory, TargetMemConfig, Val};

#[test]
fn arm_high_fixed_mmio_and_large_array_use_sparse_memory() {
    let src = r#"
        target pico2 : arm {
            space Flash @ 0x10000000..0x100FFFFF;
            space Sram  @ 0x20000000..0x2007FFFF;
        }

        static mut BIG_BUF: [u8; 262144];
        volatile static mut GPIO_OUT: u32 @ 0x40000010;
        static mut SRAM_WORD: u32 @ 0x20000100 = 0x12345678u32;
        static mut SRAM_ARR: [u8; 4] @ 0x20000200 = [10u8, 20u8, 30u8, 40u8];

        fn sum_slice(s: &[u8]) -> u32 {
            let mut acc: u32 = 0u32;
            let mut i: u16 = 0u16;
            while i < s.len() {
                acc = acc +% (s[i] as u32);
                i = i +% 1u16;
            }
            acc
        }

        #[test]
        fn test_arm_sparse_and_32bit_slice() {
            assert!(SRAM_WORD == 0x12345678u32);
            GPIO_OUT = 0xDEAD_BEEFu32;
            assert!(GPIO_OUT == 0xDEAD_BEEFu32);

            BIG_BUF[0u32] = 11u8;
            BIG_BUF[131072u32] = 22u8;
            BIG_BUF[262143u32] = 33u8;

            // Slice pointer is 0x2000_0200 (well above 16-bit 0xFFFF) — must not truncate!
            let sram_slice: &[u8] = &SRAM_ARR[1u16..4u16];
            assert!(sram_slice.len() == 3u16);
            assert!(sum_slice(sram_slice) == 90u32);
            assert!(BIG_BUF[0u32] == 11u8 && BIG_BUF[131072u32] == 22u8 && BIG_BUF[262143u32] == 33u8);
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("arm compile");
    let results = Interpreter::new().run_tests(&prog);
    assert_eq!(results.len(), 1);
    assert_eq!(results[0].1, TestOutcome::Passed, "{:?}", results);
}

#[test]
fn m68k_big_endian_init_scalar_aliasing_and_lsb_bcd() {
    let src = r#"
        target md : m68k {
            space Rom @ 0x000000..0x0FFFFF;
            space Ram @ 0xFF0000..0xFFFFFF;
        }

        struct Pair {
            hi_word: u16,
            full: u32,
        }

        static mut INIT_WORD: u16 @ 0xFF0100 = 0x1234u16;
        static mut INIT_PAIR: Pair @ 0xFF0110 = Pair {
            hi_word: 0xCAFEu16,
            full: 0x01020304u32,
        };
        static mut SCORE: bcd<4> @ 0xFF0120 = 1234 as bcd<4>;

        #[test]
        fn test_m68k_big_endian_bytes_and_bcd() {
            assert!(INIT_WORD == 0x1234u16);
            assert!(INIT_PAIR.hi_word == 0xCAFEu16);
            assert!(INIT_PAIR.full == 0x01020304u32);

            // Big-endian byte layout at 0xFF0100: [0x12, 0x34]
            assert!(unsafe { mem_read_u8(0xFF0100u32) } == 0x12u8);
            assert!(unsafe { mem_read_u8(0xFF0101u32) } == 0x34u8);

            // Runtime u32 write at 0xFF0200 must store MSB first: [0xDE, 0xAD, 0xBE, 0xEF]
            unsafe { mem_write_u32(0xFF0200u32, 0xDEAD_BEEFu32) };
            assert!(unsafe { mem_read_u8(0xFF0200u32) } == 0xDEu8);
            assert!(unsafe { mem_read_u8(0xFF0201u32) } == 0xADu8);
            assert!(unsafe { mem_read_u8(0xFF0202u32) } == 0xBEu8);
            assert!(unsafe { mem_read_u8(0xFF0203u32) } == 0xEFu8);
            assert!(unsafe { mem_read_u16(0xFF0200u32) } == 0xDEADu16);
            assert!(unsafe { mem_read_u16(0xFF0202u32) } == 0xBEEFu16);

            // Packed BCD stays LSB-first even on big-endian M68k: 1234 -> [0x34, 0x12]
            assert!(unsafe { mem_read_u8(0xFF0120u32) } == 0x34u8);
            assert!(unsafe { mem_read_u8(0xFF0121u32) } == 0x12u8);
            SCORE = SCORE + (56 as bcd<4>);
            assert!((SCORE as u16) == 1290u16);
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("m68k compile");
    let results = Interpreter::new().run_tests(&prog);
    assert_eq!(results.len(), 1);
    assert_eq!(results[0].1, TestOutcome::Passed, "{:?}", results);
}

#[test]
fn aarch64_64bit_slices_pass_across_calls_and_memory() {
    let src = r#"
        target host64 : aarch64 {
            space Code @ 0x0000..0xFFFF;
            space Ram  @ 0x10000..0xFFFFF;
        }

        // Push BIG past 0x10000 so its 64-bit slice base pointer exceeds 16-bit!
        static mut PAD: [u8; 70000];
        static mut BIG: [u16; 40000];

        fn make_sub(arr: &[u16], start: u16, end: u16) -> &[u16] {
            &arr[start..end]
        }

        #[test]
        fn test_aarch64_slice_roundtrip() {
            PAD[0u32] = 1u8;
            BIG[35000u16] = 0x4242u16;
            BIG[35001u16] = 0x1111u16;
            let full: &[u16] = &BIG[..];
            let sub: &[u16] = make_sub(full, 35000u16, 35002u16);
            assert!(sub.len() == 2u16);
            assert!(sub[0u16] == 0x4242u16);
            assert!(sub[1u16] == 0x1111u16);
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("aarch64 compile");
    let results = Interpreter::new().run_tests(&prog);
    assert_eq!(results.len(), 1);
    assert_eq!(results[0].1, TestOutcome::Passed, "{:?}", results);
}

#[test]
fn fn_ptr_handles_never_collide_with_large_ram_frames() {
    let src = r#"
        type OpFn = extern "asm" fn(x: u8 in A) -> u8 in A clobbers(AF, BC, DE, HL);

        // Large buffer extending past old hard-coded 0x1000 and 0x9000 fake fn_ptr ranges!
        static mut PAD: [u8; 40000];

        fn add_one(x: u8) -> u8 {
            x +% 1u8
        }

        fn add_ten(x: u8) -> u8 {
            x +% 10u8
        }

        #[test]
        fn test_fn_ptr_no_collision() {
            PAD[0u16] = 0xAAu8;
            PAD[39999u16] = 0x55u8;
            let f1: OpFn = add_one;
            let f2: OpFn = add_ten;
            assert!(f1(5u8) == 6u8);
            assert!(f2(5u8) == 15u8);
            assert!(PAD[0u16] == 0xAAu8 && PAD[39999u16] == 0x55u8);
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("z80 fn_ptr compile");
    let results = Interpreter::new().run_tests(&prog);
    assert_eq!(results.len(), 1);
    assert_eq!(results[0].1, TestOutcome::Passed, "{:?}", results);
}

#[test]
fn oob_memory_access_traps_without_host_panic() {
    // Construct a minimal Z80 program that loads a u32 at 0xFFFE (crosses 16-bit 0xFFFF limit).
    let mut prog = IrProgram::default();
    let func = IrFunction {
        id: 0,
        name: "oob_read".into(),
        blocks: vec![BasicBlock {
            id: 0,
            insts: vec![
                IrInst::ConstInt {
                    dst: 0,
                    ty: IrType::Int(IntType::U16),
                    val: 0xFFFE,
                },
                IrInst::LoadPtr {
                    dst: 1,
                    addr: 0,
                    ty: IrType::Int(IntType::U32),
                    volatile: false,
                },
            ],
            term: Terminator::Return(Some(1)),
        }],
        next_val: 2,
        ret_ty: IrType::Int(IntType::U32),
        ..IrFunction::default()
    };
    prog.functions.push(func);

    let err = Interpreter::new()
        .exec_function(&prog, 0, &[])
        .expect_err("crossing 0xFFFF on 16-bit target must trap with Bounds");
    assert_eq!(err.code, PanicCode::Bounds);

    // SparseMemory check: writing at 0x4000_0000 on ARM allocates only 1 page (4 KiB), not 1 GiB.
    let arm_prog = IrProgram {
        target: Some(TargetDef {
            name: "pico2".into(),
            arch: "arm".into(),
            variant: None,
            spaces: Vec::new(),
            stacks: Vec::new(),
            bank_groups: Vec::new(),
            interrupt_controllers: Vec::new(),
            overlay_slots: Vec::new(),
            on_swap_fn: None,
            reserved_regs: Vec::new(),
            allow_regs: Vec::new(),
        }),
        ..IrProgram::default()
    };
    let cfg = TargetMemConfig::from_program(&arm_prog);
    let mut mem = SparseMemory::new(cfg);
    mem.write_val(
        0x4000_0010,
        &IrType::Int(IntType::U32),
        Val::Int(0x1234_5678),
        0,
    )
    .expect("ARM MMIO write");
    assert_eq!(mem.allocated_pages(), 1);
    assert_eq!(
        mem.read_val(0x4000_0010, &IrType::Int(IntType::U32), 0)
            .expect("ARM MMIO read"),
        Val::Int(0x1234_5678)
    );
}

#[test]
fn interpreter_executes_terminator_switch_and_portable_lowering_agrees() {
    use aun_ir::{BasicBlock, IrFunction, IrInst, LocalSlot, SwitchTerm, Terminator};

    let build_prog = || {
        let func = IrFunction {
            id: 0,
            name: "dispatch".to_string(),
            param_count: 1,
            ret_ty: IrType::Int(IntType::U8),
            locals: vec![LocalSlot::new(
                0,
                "x".to_string(),
                IrType::Int(IntType::U8),
                false,
            )],
            next_val: 6,
            blocks: vec![
                BasicBlock {
                    id: 0,
                    insts: vec![IrInst::LoadLocal {
                        dst: 0,
                        slot: 0,
                        ty: IrType::Int(IntType::U8),
                    }],
                    term: Terminator::Switch(Box::new(SwitchTerm {
                        discr: 0,
                        ty: IrType::Int(IntType::U8),
                        cases: vec![(0, 1), (2, 2), (5, 3)],
                        default_bb: 4,
                    })),
                },
                BasicBlock {
                    id: 1,
                    insts: vec![IrInst::ConstInt {
                        dst: 1,
                        ty: IrType::Int(IntType::U8),
                        val: 10,
                    }],
                    term: Terminator::Return(Some(1)),
                },
                BasicBlock {
                    id: 2,
                    insts: vec![IrInst::ConstInt {
                        dst: 2,
                        ty: IrType::Int(IntType::U8),
                        val: 20,
                    }],
                    term: Terminator::Return(Some(2)),
                },
                BasicBlock {
                    id: 3,
                    insts: vec![IrInst::ConstInt {
                        dst: 3,
                        ty: IrType::Int(IntType::U8),
                        val: 50,
                    }],
                    term: Terminator::Return(Some(3)),
                },
                BasicBlock {
                    id: 4,
                    insts: vec![IrInst::ConstInt {
                        dst: 4,
                        ty: IrType::Int(IntType::U8),
                        val: 99,
                    }],
                    term: Terminator::Return(Some(4)),
                },
            ],
            ..IrFunction::default()
        };
        let mut prog = IrProgram::default();
        prog.functions.push(func);
        prog
    };

    let switch_prog = build_prog();
    aun_ir::verify::verify_program(&switch_prog).expect("Switch IR verifies");

    let mut lowered_prog = build_prog();
    assert!(aun_ir::switch_detect::lower_switches_to_branches(
        &mut lowered_prog
    ));
    aun_ir::verify::verify_program(&lowered_prog).expect("lowered Switch IR verifies");

    for (input, expected) in [(0u8, 10), (1, 99), (2, 20), (4, 99), (5, 50), (255, 99)] {
        let got_switch = Interpreter::new()
            .exec_function(&switch_prog, 0, &[i64::from(input)])
            .expect("switch exec");
        let got_lowered = Interpreter::new()
            .exec_function(&lowered_prog, 0, &[i64::from(input)])
            .expect("lowered exec");
        assert_eq!(got_switch, Some(expected));
        assert_eq!(got_lowered, Some(expected));
    }
}

#[test]
fn issue983_m68k_32bit_globals_exceeding_64kib_run_cleanly_in_interp() {
    let src = r#"
        target x68000 : m68k {
            space Ram @ 0x040000..0x1FEFFF;
            stack UserStack @ 0x1FF000..0x1FFFFE;
        }

        // Apple IIe scale RAM layout (~140 KiB of static mut arrays, well beyond 64 KiB)
        static mut MAIN_RAM: [u8; 65536];
        static mut AUX_RAM: [u8; 65536];
        static mut MAIN_LC_B1: [u8; 4096];
        static mut ROM_IMG: [u8; 12288];
        volatile static mut CRTC_REG: u16 @ 0xE80000;

        #[test]
        fn test_large_m68k_arrays_past_64kib() {
            MAIN_RAM[0u32] = 0x11u8;
            MAIN_RAM[65535u32] = 0x22u8;
            AUX_RAM[0u32] = 0x33u8;
            AUX_RAM[65535u32] = 0x44u8;
            MAIN_LC_B1[4095u16] = 0x55u8;
            ROM_IMG[12287u16] = 0x66u8;
            CRTC_REG = 0xBEEFu16;

            assert!(MAIN_RAM[0u32] == 0x11u8);
            assert!(MAIN_RAM[65535u32] == 0x22u8);
            assert!(AUX_RAM[0u32] == 0x33u8);
            assert!(AUX_RAM[65535u32] == 0x44u8);
            assert!(MAIN_LC_B1[4095u16] == 0x55u8);
            assert!(ROM_IMG[12287u16] == 0x66u8);
            assert!(CRTC_REG == 0xBEEFu16);
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("m68k >64KB compile");
    let results = Interpreter::new().run_tests(&prog);
    assert_eq!(results.len(), 1);
    assert_eq!(results[0].1, TestOutcome::Passed, "{:?}", results);
}
