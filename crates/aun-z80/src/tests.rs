use super::*;
use crate::loop_opt;
use aun_ir::*;

#[test]
fn compile_and_link_with_external_sdasz80_ffi() {
    // Build a tiny IR program calling an extern "asm" routine `hal_out_fe(v: u8 in A)`
    let mut prog = IrProgram::default();
    prog.externs.push(IrExternFn {
        name: "hal_out_fe".into(),
        params: vec![("v".into(), IrType::Int(IntType::U8), "A".into())],
        ret: None,
        clobbers: Some(vec!["F".into()]),
        requires_di: false,
        requires_banks: vec![],
        fixed_addr: None,
        no_callback: false,
        owner_state: None,
        wcet_tstates: None,
        stack_bytes: None,
        max_iters: None,
        loop_bounds: HashMap::new(),
    });
    prog.functions.push(IrFunction {
        id: 0,
        name: "main".into(),
        param_count: 0,
        is_pub: false,
        inline_hint: Default::default(),
        is_hot: false,
        branch_hints: Default::default(),
        unroll_hints: Default::default(),
        locals: vec![],
        ret_ty: IrType::Unit,
        is_test: false,
        expected_panic: None,
        is_reentrant: false,
        interrupt_source: None,
        isr_using: None,
        allow_regs: Vec::new(),
        requires_banks: vec![],
        requires_di: false,
        overlay_state: None,
        owner_state: None,
        mock_target: None,
        export_name: None,
        cycle_budget: None,
        loop_bounds: HashMap::new(),
        blocks: vec![BasicBlock {
            id: 0,
            insts: vec![
                IrInst::ConstInt {
                    dst: 0,
                    ty: IrType::Int(IntType::U8),
                    val: 0x55,
                },
                IrInst::ExternCall {
                    dst: None,
                    extern_fn: 0,
                    args: vec![0],
                },
            ],
            term: Terminator::Return(None),
        }],
        next_val: 1,
        ..Default::default()
    });

    let hal_s = r#"
        .area _CODE
        .globl hal_out_fe
    hal_out_fe:
        out (0xFE), a
        ret
    "#;

    let out = compile_z80_with_asm(&prog, &[hal_s], 0x0100, 0xC000)
        .expect("Z80 compile + link should succeed");
    assert!(out.symbols.contains_key("main"));
    assert!(out.symbols.contains_key("hal_out_fe"));
    assert!(!out.resident_bin.is_empty());
    assert!(out.total_tstates > 0);
    // Peephole should optimize `call hal_out_fe; ret` -> `jp hal_out_fe`
    assert!(out.asm_listing.contains("jp hal_out_fe"));
    // Linked external `.s` body (`out (0xFE), a; ret`) is analyzed for stack (#133).
    assert_eq!(out.max_stack_bytes, Some(2));
    assert!(out.stack_analysis.unknowns.is_empty());
}

#[test]
fn codegen_phase1_edge_cases_assemble_cleanly() {
    // Exercises UnOp, Cast, IndexAddr, Assert, comparisons (8/16, signed/unsigned),
    // q8_8::int(), q10_6::int(), and multi-arg function calls.
    let mut prog = IrProgram::default();
    prog.globals.push(IrGlobal {
        name: "ARR".into(),
        ty: IrType::Array {
            elem: Box::new(IrType::Int(IntType::U16)),
            len: 8,
        },
        is_pub: false,
        mutable: true,
        in_rom: false,
        volatile: false,
        fixed_addr: None,
        is_extern: false,
        align: 1,
        soa: false,
        space: None,
        owner_state: None,
        owned_by_irq: None,
        export_name: None,
        zero_on_enter: false,
        export_asm_layout: None,
        init: vec![],
    });

    // fn add2(a: u8, b: u8) -> u8
    prog.functions.push(IrFunction {
        id: 0,
        name: "add2".into(),
        param_count: 2,
        is_pub: true,
        inline_hint: Default::default(),
        is_hot: false,
        branch_hints: Default::default(),
        unroll_hints: Default::default(),
        locals: vec![
            LocalSlot::new(0, "a".into(), IrType::Int(IntType::U8), false),
            LocalSlot::new(1, "b".into(), IrType::Int(IntType::U8), false),
        ],
        ret_ty: IrType::Int(IntType::U8),
        is_test: false,
        expected_panic: None,
        is_reentrant: false,
        interrupt_source: None,
        isr_using: None,
        allow_regs: Vec::new(),
        requires_banks: vec![],
        requires_di: false,
        overlay_state: None,
        owner_state: None,
        mock_target: None,
        export_name: None,
        cycle_budget: None,
        loop_bounds: HashMap::new(),
        blocks: vec![BasicBlock {
            id: 0,
            insts: vec![
                IrInst::LoadLocal {
                    dst: 0,
                    slot: 0,
                    ty: IrType::Int(IntType::U8),
                },
                IrInst::LoadLocal {
                    dst: 1,
                    slot: 1,
                    ty: IrType::Int(IntType::U8),
                },
                IrInst::BinOp {
                    dst: 2,
                    op: IrBinOp::Add,
                    mode: ArithMode::Wrapping,
                    ty: IrType::Int(IntType::U8),
                    lhs: 0,
                    rhs: 1,
                    site_id: 0,
                },
            ],
            term: Terminator::Return(Some(2)),
        }],
        next_val: 3,
        ..Default::default()
    });

    // fn main()
    prog.functions.push(IrFunction {
        id: 1,
        name: "main".into(),
        param_count: 0,
        is_pub: false,
        inline_hint: Default::default(),
        is_hot: false,
        branch_hints: Default::default(),
        unroll_hints: Default::default(),
        locals: vec![],
        ret_ty: IrType::Unit,
        is_test: false,
        expected_panic: None,
        is_reentrant: false,
        interrupt_source: None,
        isr_using: None,
        allow_regs: Vec::new(),
        requires_banks: vec![],
        requires_di: false,
        overlay_state: None,
        owner_state: None,
        mock_target: None,
        export_name: None,
        cycle_budget: None,
        loop_bounds: HashMap::new(),
        blocks: vec![BasicBlock {
            id: 0,
            insts: vec![
                IrInst::ConstInt {
                    dst: 0,
                    ty: IrType::Int(IntType::I8),
                    val: -5,
                },
                IrInst::UnOp {
                    dst: 1,
                    op: IrUnOp::Neg,
                    mode: ArithMode::Wrapping,
                    ty: IrType::Int(IntType::I8),
                    val: 0,
                    site_id: 0,
                },
                IrInst::Cast {
                    dst: 2,
                    val: 1,
                    from_ty: IrType::Int(IntType::I8),
                    to_ty: IrType::Int(IntType::I16),
                },
                IrInst::FixedInt {
                    dst: 3,
                    val: 2,
                    base: IntType::I16,
                    frac_bits: 6, // q10_6::int()
                },
                IrInst::FixedInt {
                    dst: 4,
                    val: 2,
                    base: IntType::I16,
                    frac_bits: 8, // q8_8::int()
                },
                IrInst::BinOp {
                    dst: 5,
                    op: IrBinOp::Lt,
                    mode: ArithMode::Checked,
                    ty: IrType::Int(IntType::I16),
                    lhs: 3,
                    rhs: 4,
                    site_id: 0,
                },
                IrInst::UnOp {
                    dst: 6,
                    op: IrUnOp::Not,
                    mode: ArithMode::Wrapping,
                    ty: IrType::Bool,
                    val: 5,
                    site_id: 0,
                },
                IrInst::Assert {
                    cond: 6,
                    site_id: 1,
                    kind: aun_ir::AssertKind::User,
                },
                IrInst::AddrGlobal { dst: 7, global: 0 },
                IrInst::ConstInt {
                    dst: 8,
                    ty: IrType::Int(IntType::U8),
                    val: 3,
                },
                IrInst::IndexAddr {
                    dst: 9,
                    base: 7,
                    index: 8,
                    elem_size: 2,
                    len: 8,
                    site_id: 2,
                },
                IrInst::LoadPtr {
                    dst: 10,
                    addr: 9,
                    ty: IrType::Int(IntType::U16),
                    volatile: false,
                },
                IrInst::Call {
                    dst: Some(11),
                    func: 0,
                    args: vec![8, 8],
                    site_id: None,
                },
            ],
            term: Terminator::Return(None),
        }],
        next_val: 12,
        ..Default::default()
    });

    let out = compile_z80(&prog).expect("Phase 1 edge cases should compile and assemble");
    assert!(out.symbols.contains_key("main"));
    assert!(out.symbols.contains_key("add2"));
    assert!(out.symbols.contains_key("__aun_panic"));
    assert!(out.fn_tstates.get("main").copied().unwrap_or(0) > 0);
    assert!(out.fn_tstates.get("add2").copied().unwrap_or(0) > 0);
}

#[test]
fn e2e_phase2_state_machine_smc_and_pool_to_z80() {
    let src = r#"
        #[dispatch(patchable)]
        machine GamePhase {
            state Title;
            state Playing { frames: u16 };
            transitions {
                Title   -> Playing;
                Playing -> Title;
            }
            on Title {
                fn tick(&mut self) { transit Playing { frames: 0u16 }; }
            }
            on Playing {
                fn tick(&mut self) { self.frames = self.frames +% 1u16; }
            }
        }

        machine Ball {
            x: q8_8,
            state Inactive;
            state InShooter { power: u8 };
            state InPlay { vx: q8_8 };
            transitions {
                Inactive  -> InShooter;
                InShooter -> InPlay | Inactive;
                InPlay    -> Inactive;
            }
            on InShooter {
                fn on_enter(&mut self) { self.x = 1.0q8_8; }
                fn step(&mut self) {
                    transit InPlay { vx: 2.0q8_8 };
                }
            }
            on InPlay {
                fn step(&mut self) {
                    self.x = self.x + self.vx;
                }
            }
        }

        // TODO(#103): restore `#[layout(soa)] #[align(256)]` once SoA pools are implemented.
        #[align(256)]
        static mut BALLS: Pool<Ball, 4>;

        fn main() {
            let mut g: GamePhase = GamePhase::new();
            g.tick();

            let h: Handle<Ball> = BALLS.alloc(Ball::new());
            let b: &mut Ball = BALLS.get_mut(h);
            b.transit(InShooter { power: 8u8 });
            b.step();
            b.step();
            BALLS.free(h);
        }
    "#;

    let prog = aun_front::compile_str(0, src).expect("Phase 2 frontend should succeed");
    let out = compile_z80(&prog).expect("Phase 2 Z80 compile & assemble should succeed");

    assert!(out.symbols.contains_key("main"));
    assert!(out.symbols.contains_key("GamePhase_disp_tick"));
    assert!(out.symbols.contains_key("Ball_disp_step"));
    assert!(out.symbols.contains_key("Ball__InShooter__step"));
    assert!(out.symbols.contains_key("Ball__InPlay__step"));
    // Verify 256-byte page alignment on BALLS Pool global
    let balls = out.globals.iter().find(|g| g.name == "BALLS").unwrap();
    assert_eq!(balls.addr & 0x00FF, 0, "BALLS must be 256B aligned");
    // Verify SMC direct JP patching emitted for singleton GamePhase, vtable for pooled Ball
    assert!(
        out.asm_listing.contains("ld (GamePhase_disp_tick+1), hl")
            || out.asm_listing.contains("ld (GamePhase_disp_tick + 1), hl"),
        "expected SMC JP patch in:\n{}",
        out.asm_listing
    );
    assert!(!out.resident_bin.is_empty());
    assert!(out.total_tstates > 0);
}

#[test]
fn e2e_phase3_pc88_target_banks_isr_and_overlays() {
    let src = r#"
        target pc88sr : z80 {
            space MainRam   @ 0x0100..0xBFFF;
            stack MainStack @ 0xBE00..0xBFFF;

            bank_group HighWindow @ 0xC000..0xFFFF {
                bank HighMainRam @ 0xC000..0xEFFF;
                bank VramAlu     @ 0xC000..0xFFFF requires di;
                default HighMainRam;
                switch(to) {
                    HighMainRam => { io_out(0x35, 0x00); io_out(0x5F, 0x00); }
                    VramAlu     => { io_out(0x35, 0x80); }
                }
            }

            interrupt_controller Pc88Int {
                disable => asm!("di");
                enable  => asm!("ei");
                source Vrtc @ im2(0xF302) { rearm => io_out(0xE4, 0x07); }
            }

            on_swap(ops: &const [LoadOp]) => hal_load_overlay(ops);
        }

        #[space(HighMainRam)]
        static mut FRAME_COUNT: u8;

        extern "asm" {
            fn gfx_clear_alu(col: u8 in A) requires bank(VramAlu), di clobbers(AF);
        }

        fn hal_load_overlay(_ops: &const [LoadOp]) {}

        #[interrupt(Vrtc)]
        fn on_vrtc() {
            FRAME_COUNT = FRAME_COUNT +% 1u8;
        }

        machine App {
            #[swap_boundary] state Title { cursor: u8 };
            #[swap_boundary] state Stage1 { lives: u8 };
            transitions {
                Title  -> Stage1;
                Stage1 -> Title;
            }
            on Title {
                fn update(&mut self) {
                    self.cursor = self.cursor +% 1u8;
                }
            }
            on Stage1 {
                fn update(&mut self) {
                    self.lives = self.lives -| 1u8;
                }
            }
        }

        fn main() {
            let mut app: App = App::new();
            app.update();
            app.transit(Stage1 { lives: 3u8 });
            app.update();
            with bank(VramAlu) {
                gfx_clear_alu(0u8);
            }
        }
    "#;

    let hal_s = "gfx_clear_alu:\n    ret\nhal_load_overlay:\n    ret\n";
    let prog = aun_front::compile_str(0, src).expect("Phase 3 frontend should succeed");
    let out = compile_z80_with_asm(&prog, &[hal_s], 0x0100, 0xC000)
        .expect("Phase 3 Z80 compile + overlay link should succeed");

    // Banked global sits in HighMainRam (0xC000..0xEFFF), while unbanked Uchiguri RAM sits
    // strictly below HighWindow (0xC000) and MainStack (0xBE00) so VramAlu never unmaps locals!
    let fc = out
        .globals
        .iter()
        .find(|g| g.name == "FRAME_COUNT")
        .unwrap();
    assert!((0xC000..=0xEFFF).contains(&fc.addr));
    assert!(
        out.ram_end <= 0xBE00,
        "Uchiguri RAM must stay below MainStack & HighWindow"
    );

    assert!(
        out.asm_listing
            .contains("di\n    ld a, 0x80\n    out (0x35), a")
    );
    assert!(out.asm_listing.contains("reti"));
    // Transition to overlay state invokes hal_load_overlay from resident code
    assert!(out.asm_listing.contains("call hal_load_overlay"));
    // Overlay methods must NOT be in resident_bin; they live in their own overlay binaries
    assert!(!out.symbols.contains_key("App__Title__update"));
    assert!(!out.symbols.contains_key("App__Stage1__update"));
    assert_eq!(out.overlays.len(), 2);
    assert_eq!(out.overlays[0].state_name, "Title");
    let ov_origin = out.overlays[0].origin;
    assert!(
        ov_origin >= 0x0100 + out.resident_bin.len() as u16 && ov_origin < 0xBE00,
        "overlay origin 0x{ov_origin:04X} must sit after resident code and below MainStack"
    );
    assert!(
        out.overlays[0].bin.len() > 4,
        "Title overlay must contain real method code"
    );
    assert!(out.overlays[0].asm_listing.contains("App__Title__update:"));
    assert_eq!(out.overlays[1].state_name, "Stage1");
    assert_eq!(out.overlays[1].origin, ov_origin);
    assert!(
        out.overlays[1].bin.len() > 4,
        "Stage1 overlay must contain real method code"
    );
    assert!(out.overlays[1].asm_listing.contains("App__Stage1__update:"));
}

#[test]
fn mem_write_fixed_addr_and_extern_static_sdasz80() {
    let src = r#"
        struct GameState {
            lives: u8,
            score: u16,
        }

        static mut G_STATE: GameState @ 0xEC00;

        extern "asm" {
            static mut _EXT_VAL: u16;
        }

        pub fn update_hw(v: u8, w: u16) {
            G_STATE.lives = v;
            G_STATE.score = w;
            _EXT_VAL = _EXT_VAL +% 1u16;
            unsafe { mem_write_u8(0xF3C8, v) };
            unsafe { mem_write_u16(0xF3CA, w) };
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("compile should succeed");
    let layout = uchiguri::allocate_uchiguri(&prog, 0xC000).expect("layout should succeed");
    assert_eq!(
        layout.overlay_base, layout.ram_base,
        "fixed-address and extern statics must consume 0 bytes of __aun_ram globals"
    );
    assert!(
        layout
            .global_entries
            .iter()
            .any(|g| g.name == "G_STATE" && g.addr == 0xEC00)
    );
    assert!(!layout.global_entries.iter().any(|g| g.name == "_EXT_VAL"));

    let (sdas, _ram_bytes, _max_stack) = compile_z80_sdasz80(
        "hw_test",
        &prog,
        CompileOptions {
            ram_base: 0xC000,
            ..CompileOptions::release()
        },
    )
    .expect("compile_z80_sdasz80 should succeed");

    assert!(
        sdas.contains(".globl  _EXT_VAL"),
        "missing .globl _EXT_VAL:\n{sdas}"
    );
    assert!(
        sdas.contains("(0xEC00)"),
        "expected direct access to 0xEC00:\n{sdas}"
    );
    assert!(
        sdas.contains("(0xF3C8)"),
        "expected direct write to 0xF3C8:\n{sdas}"
    );
    assert!(
        sdas.contains("(0xF3CA)"),
        "expected direct write to 0xF3CA:\n{sdas}"
    );
}

#[test]
fn trims_unused_aun_ram_tail_and_omits_empty_data_area() {
    // 1. All locals register-promoted + fixed address: __aun_ram completely omitted!
    let src_zero = r#"
        static mut HW: u8 @ 0xF3C8;
        pub fn bump(v: u8) {
            HW = v +% 1u8;
        }
    "#;
    let prog0 = aun_front::compile_str(0, src_zero).unwrap();
    let (sdas0, ram0, _) = compile_z80_sdasz80("trim0", &prog0, CompileOptions::release()).unwrap();
    assert_eq!(ram0, 0, "expected 0 trimmed RAM bytes:\n{sdas0}");
    assert!(
        !sdas0.contains("__aun_ram:"),
        "unexpected __aun_ram in:\n{sdas0}"
    );

    // 2. Global + unused scratch tail: only live offsets retained; array base Ld16Imm preserves array len
    let src_arr = r#"
        static mut ARR: [u8; 4] = [0u8; 4];
        pub fn write_idx(i: u8, val: u8) {
            ARR[i] = val;
        }
    "#;
    let prog1 = aun_front::compile_str(0, src_arr).unwrap();
    let (sdas1, ram1, _) =
        compile_z80_sdasz80("trim_arr", &prog1, CompileOptions::release()).unwrap();
    assert!(
        ram1 >= 4,
        "array bounds must be preserved by Ld16Imm scan (got {ram1}):\n{sdas1}"
    );
}

#[test]
fn folds_rom_addr_const_return_direct_u8_to_u16_cast_and_branchless_cmp() {
    let src = r#"
        const TBL: [u8; 4] = [10u8, 20u8, 30u8, 40u8];
        extern "asm" {
            fn use_ptr(p: u16 in HL) clobbers(AF, HL);
        }

        pub fn fold_addr_and_cast(idx: u8, off: u16) -> u8 {
            let mut i: u8 = idx;
            i = i +% 1u8;
            let base_plus: u16 = addr_of(TBL) +% off;
            use_ptr(base_plus);
            i = i +% 1u8;
            let mut s: u8 = 0u8;
            while s < 2u8 {
                let wide: u16 = (i as u16) +% off;
                let lt_flag: bool = i < 3u8;
                let ge_flag: bool = wide >= 10u16;
                if lt_flag && ge_flag {
                    return i;
                }
                s = s +% 1u8;
                i = i +% 1u8;
            }
            0u8
        }
    "#;
    let prog = aun_front::compile_str(0, src).unwrap();
    let (sdas, _ram, _) = compile_z80_sdasz80("fold3", &prog, CompileOptions::release()).unwrap();
    assert!(
        sdas.contains("ld l, c\n        ld h, #0x00")
            || sdas.contains("ld h, #0x00\n        ld l, c")
            || sdas.contains("ld l, b\n        ld h, #0x00")
            || sdas.contains("ld h, #0x00\n        ld l, b"),
        "unsigned u8->u16 cast should read reg directly without A:\n{sdas}"
    );
    assert!(
        !sdas.contains("xor a\n        xor a"),
        "constant return 0 must not emit double xor a:\n{sdas}"
    );
    assert!(
        sdas.contains("rla")
            || (sdas.contains("sbc a, a\n        and #0x01")
                && sdas.contains("sbc a, a\n        inc a")),
        "non-fused < / >= comparison should emit branchless rla or sbc a, a:\n{sdas}"
    );
}

#[test]
fn keeps_raw_u16_literals_distinct_from_aun_ram_in_sdasz80() {
    let src = r#"
        static mut ACC: u16 = 0u16;
        struct Cmd { addr: u16, val: u8 }
        extern "asm" {
            fn send_cmd(addr: u16 in HL, val: u8 in A) clobbers(AF, HL);
        }

        pub fn run_raw_and_ram(v: u8) -> u16 {
            let c: Cmd = Cmd { addr: 0xC000u16, val: v };
            ACC = ACC +% (c.val as u16);
            send_cmd(c.addr, c.val);
            unsafe { mem_write_u8(0xC002u16, v) };
            ACC
        }
    "#;
    let prog = aun_front::compile_str(0, src).unwrap();
    let (sdas, ram_bytes, _) = compile_z80_sdasz80(
        "raw_u16",
        &prog,
        CompileOptions {
            ram_base: 0xC000,
            ..CompileOptions::release()
        },
    )
    .expect("compile_z80_sdasz80 should succeed");
    assert!(
        ram_bytes >= 2,
        "expected ACC in __aun_ram, got {ram_bytes}:\n{sdas}"
    );
    assert!(
        sdas.contains("#0xC000"),
        "raw literal 0xC000 inside [ram_base, ram_end) must remain #0xC000:\n{sdas}"
    );
    assert!(
        sdas.contains("(0xC002)"),
        "raw MMIO address 0xC002 must remain (0xC002):\n{sdas}"
    );
    assert!(
        sdas.contains("__aun_ram"),
        "static ACC / locals must still use __aun_ram:\n{sdas}"
    );
    assert!(
        !sdas.contains("#__aun_ram"),
        "user literal 0xC000 must not be rewritten to #__aun_ram:\n{sdas}"
    );
}

#[test]
fn preserves_inline_asm_tail_call_after_push() {
    let src = r#"
        extern "asm" {
            fn _callee();
        }

        pub fn wrapper(x: u16) {
            asm!("push hl; call _callee");
        }
    "#;
    let prog = aun_front::compile_str(0, src).unwrap();
    let (sdas, _, _) = compile_z80_sdasz80("issue8", &prog, CompileOptions::release())
        .expect("compile_z80_sdasz80 should succeed");
    assert!(
        sdas.contains("call") && sdas.contains("_callee") && sdas.contains("ret"),
        "inline asm `push hl; call _callee` before ret must stay `call _callee` + `ret`:\n{sdas}"
    );
    assert!(
        !sdas.contains("jp _callee") && !sdas.contains("jp      _callee"),
        "inline asm call after push hl must NOT be tail-called to jp:\n{sdas}"
    );
}

#[test]
fn direct_aggregate_init_memset_const_mul16_and_addr_folding() {
    let src = r#"
        const LUT_A: [u8; 4] = [10u8, 20u8, 30u8, 40u8];
        const LUT_B: [u8; 4] = [1u8, 2u8, 3u8, 4u8];

        extern "asm" {
            fn _take2(a: u16 in hl, b: u16 in de);
        }

        pub fn init_line_and_mul(row: u16, idx: u8) -> u16 {
            let mut line: [u8; 44] = [b' '; 44];
            line[idx] = LUT_A[0];
            _take2(addr_of(LUT_A), addr_of(LUT_B));
            row *% 120u16 +% (line[idx] as u16)
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("Issue #11 sample should compile");
    let (sdas, ram_bytes, _max_stack) =
        compile_z80_sdasz80("issue11", &prog, CompileOptions::release())
            .expect("compile_z80_sdasz80 should succeed");
    // Single 44-byte allocation (not 88 bytes double-allocated!)
    assert!(
        ram_bytes <= 56,
        "expected single-allocated 44B array without double temp buffer (got {ram_bytes}B):\n{sdas}"
    );
    // Overlapping LDIR memset for [b' '; 44]
    assert!(
        sdas.contains("ldir"),
        "expected overlapping ldir memset for [b' '; 44]:\n{sdas}"
    );
    // No dead `ld hl, #0x0078` spill in constant 16-bit multiply
    assert!(
        !sdas.contains("0x0078"),
        "const 120u16 in row *% 120u16 should fold directly to shift-add:\n{sdas}"
    );
}

#[test]
fn static_struct_array_ix_promotion_analysis_and_soundness() {
    let src = r#"
        struct Ball {
            x: i16,
            y: i16,
            vx: i16,
            vy: i16,
            hp: u8,
            flags: u8,
        }

        struct GameState {
            score: u16,
            balls: [Ball; 4],
        }

        struct BigElem {
            pad: [u8; 126],
            a: u8,
            b: u8,
            c: u8,
        }

        static mut G_STATE: GameState = GameState {
            score: 0u16,
            balls: [Ball { x: 0i16, y: 0i16, vx: 0i16, vy: 0i16, hp: 0u8, flags: 0u8 }; 4],
        };
        static mut BIG_ARR: [BigElem; 2] = [BigElem { pad: [0u8; 126], a: 0u8, b: 0u8, c: 0u8 }; 2];

        pub fn promoted_ball(bi: u8) -> i16 {
            G_STATE.balls[bi].x = G_STATE.balls[bi].x +% G_STATE.balls[bi].vx;
            G_STATE.balls[bi].y = G_STATE.balls[bi].y +% G_STATE.balls[bi].vy;
            G_STATE.balls[bi].hp = G_STATE.balls[bi].hp -% 1u8;
            G_STATE.balls[bi].x +% G_STATE.balls[bi].y
        }

        pub fn few_accesses(bi: u8) -> i16 {
            G_STATE.balls[bi].x +% G_STATE.balls[bi].y
        }

        pub fn mutated_index(bi: u8) -> i16 {
            let mut idx: u8 = bi;
            let a: i16 = G_STATE.balls[idx].x;
            idx = idx +% 1u8;
            let b: i16 = G_STATE.balls[idx].y;
            let c: i16 = G_STATE.balls[idx].vx;
            a +% b +% c
        }

        pub fn disp_out_of_range(i: u8) -> u8 {
            BIG_ARR[i].a +% BIG_ARR[i].b +% BIG_ARR[i].c
        }

        pub fn ix_param_priority(b: &mut Ball, idx: u8) -> i16 {
            b.x = b.x +% 1i16;
            G_STATE.balls[idx].x +% G_STATE.balls[idx].y +% G_STATE.balls[idx].vx
        }

        fn helper_bump(b: &mut Ball) {
            b.flags = b.flags +% 1u8;
        }

        pub fn step_ball_test(bi: u8) -> i16 {
            if G_STATE.balls[bi].hp == 0u8 {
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
    "#;
    let mut prog = aun_front::compile_str(0, src).expect("front compile");
    aun_ir::opt::optimize_program(&mut prog);
    loop_opt::optimize_z80_program(&mut prog, true);
    let analysis = crate::analysis::ProgramAnalysis::analyze(&prog);
    let fa_of = |name: &str| {
        let idx = prog.functions.iter().position(|f| f.name == name).unwrap();
        &analysis.fns[idx]
    };
    assert!(
        fa_of("step_ball_test")
            .ix_static_elem
            .as_ref()
            .is_some_and(|ise| ise.hoist_param == Some(0)),
        "expected step_ball_test (with inlined &mut helper) to promote static elem ptr to IX"
    );

    assert!(
        fa_of("promoted_ball")
            .ix_static_elem
            .as_ref()
            .is_some_and(|ise| ise.hoist_param == Some(0)),
        "expected promoted_ball to hoist static struct-array elem ptr to IX"
    );
    assert!(
        fa_of("few_accesses").ix_static_elem.is_none(),
        "fewer than 3 accesses should not promote to IX"
    );
    assert!(
        fa_of("mutated_index")
            .ix_static_elem
            .as_ref()
            .is_none_or(|ise| ise.hoist_param.is_none()),
        "mutated index must never be hoisted to prologue"
    );
    assert!(
        fa_of("disp_out_of_range").ix_static_elem.is_none(),
        "field displacement > 124 must not promote to IX"
    );
    assert!(
        fa_of("ix_param_priority").ix_param_slot == Some(0)
            && fa_of("ix_param_priority").ix_static_elem.is_none(),
        "existing ix_param_slot must take priority over ix_static_elem"
    );
}

#[test]
fn post_inline_static_ix_base_cse_with_branches_and_ref_aliases() {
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

        static mut BALLS: [Ball; 3] = [Ball {
            x: 0i16, y: 0i16, vx: 0i16, vy: 0i16, px: 0u8, py: 0u8, active: 0u8, pad: [0u8; 22],
        }; 3];

        fn bump_ref(b: &mut Ball) {
            b.x = b.x +% 1i16;
        }

        fn sync_ball_px(bi: u8) {
            let b: &mut Ball = &mut BALLS[bi as u16];
            b.px = (b.x >> 4i16) as u8;
            b.py = (b.y >> 4i16) as u8;
        }

        fn guard_right_divider(bi: u8) {
            let b: &mut Ball = &mut BALLS[bi as u16];
            if b.x > 1600i16 && b.vx > 0i16 {
                b.x = 1600i16;
                b.vx = -b.vx;
            }
        }

        pub fn step_ball_post_inline(bi: u8, mode: u8) -> i16 {
            let b: &mut Ball = if mode == 0u8 {
                let s: &mut Ball = &mut BALLS[bi as u16];
                s.y = s.y +% 2i16;
                s
            } else {
                let p: &mut Ball = &mut BALLS[bi as u16];
                p.x = p.x +% p.vx;
                guard_right_divider(bi);
                p
            };
            bump_ref(b);
            sync_ball_px(bi);
            b.x +% b.y +% (b.px as i16) +% (b.py as i16)
        }

        pub fn cold_a(bi: u8) { sync_ball_px(bi); }
        pub fn cold_b(bi: u8) { sync_ball_px(bi); }
        pub fn hot_driver() {
            let mut i: u8 = 0u8;
            while i < 3u8 {
                let _r: i16 = step_ball_post_inline(i, i & 1u8);
                i = i +% 1u8;
            }
        }
    "#;
    let mut prog = aun_front::compile_str(0, src).expect("front compile");
    aun_ir::opt::optimize_program(&mut prog);
    loop_opt::optimize_z80_program(&mut prog, true);
    let analysis = crate::analysis::ProgramAnalysis::analyze(&prog);
    let fn_idx = prog
        .functions
        .iter()
        .position(|f| f.name == "step_ball_post_inline")
        .unwrap();
    let func = &prog.functions[fn_idx];
    let fa = &analysis.fns[fn_idx];

    let total_index_addrs: usize = func
        .blocks
        .iter()
        .flat_map(|b| &b.insts)
        .filter(|i| matches!(i, aun_ir::IrInst::IndexAddr { .. }))
        .count();
    let ise = fa
        .ix_static_elem
        .as_ref()
        .expect("step_ball_post_inline must promote BALLS[bi] to IX");
    assert_eq!(
        ise.hoist_param,
        Some(0),
        "must hoist bi (slot 0) to prologue"
    );
    assert!(
        fa.ix_local_slot.is_none(),
        "hoisted static IX must take priority over local __phi slot"
    );
    assert_eq!(
        ise.index_vals.len(),
        total_index_addrs,
        "all {total_index_addrs} IndexAddrs across branches/inlined helpers must be captured in ise.index_vals (got {})",
        ise.index_vals.len()
    );
}

#[test]
fn signed_i16_cmp_avoids_xor_0x80_in_bin_and_sdasz80() {
    let src = r#"
        pub fn branch_cmps(a: i16, b: i16) -> u8 {
            let mut m: u8 = 0u8;
            if a < b { m = m | 1u8; }
            if a <= b { m = m | 2u8; }
            if a > b { m = m | 4u8; }
            if a >= b { m = m | 8u8; }
            if a < 0i16 { m = m | 16u8; }
            if a >= 0i16 { m = m | 32u8; }
            if a > 0i16 { m = m | 64u8; }
            if a <= 0i16 { m = m | 128u8; }
            m
        }

        pub fn bool_cmps(a: i16, b: i16) -> u8 {
            let c0: bool = a < b;
            let c1: bool = a <= b;
            let c2: bool = a > b;
            let c3: bool = a >= b;
            let c4: bool = a < 0i16;
            let c5: bool = a >= 0i16;
            let c6: bool = a > 0i16;
            let c7: bool = a <= 0i16;
            (c0 as u8) +% ((c1 as u8) << 1) +% ((c2 as u8) << 2) +% ((c3 as u8) << 3)
                +% ((c4 as u8) << 4) +% ((c5 as u8) << 5) +% ((c6 as u8) << 6) +% ((c7 as u8) << 7)
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front compile");
    let bin_out = compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("compile_z80_with_options");
    let (sdas, _, _) = compile_z80_sdasz80("cmp_i16", &prog, CompileOptions::release())
        .expect("compile_z80_sdasz80");

    for (label, text) in [("bin", &bin_out.asm_listing), ("sdasz80", &sdas)] {
        assert!(
            !text.contains("xor 0x80")
                && !text.contains("xor #0x80")
                && !text.contains("xor\t0x80"),
            "signed i16 compares must not emit xor 0x80 in {label}:\n{text}"
        );
        assert!(
            text.contains("sbc hl, de")
                && (text.contains("jp pe,") || text.contains("__aun_cmp_s16"))
                && text.contains("bit 7, h"),
            "expected native sbc hl, de + jp pe/__aun_cmp_s16 + bit 7, h in {label}:\n{text}"
        );
    }
}

#[test]
fn small_array_u8_mul_avoids_mul_hl_helper_and_respects_bounds() {
    let src = r#"
        struct Item33 {
            a: u8,
            b: u16,
            pad: [u8; 30],
        }

        static mut SMALL_ARR: [Item33; 3] = [
            Item33 { a: 1u8, b: 10u16, pad: [0u8; 30] },
            Item33 { a: 2u8, b: 20u16, pad: [0u8; 30] },
            Item33 { a: 3u8, b: 30u16, pad: [0u8; 30] },
        ];
        static mut BIG_ARR: [Item33; 9] = [
            Item33 { a: 0u8, b: 0u16, pad: [0u8; 30] },
            Item33 { a: 0u8, b: 0u16, pad: [0u8; 30] },
            Item33 { a: 0u8, b: 0u16, pad: [0u8; 30] },
            Item33 { a: 0u8, b: 0u16, pad: [0u8; 30] },
            Item33 { a: 0u8, b: 0u16, pad: [0u8; 30] },
            Item33 { a: 0u8, b: 0u16, pad: [0u8; 30] },
            Item33 { a: 0u8, b: 0u16, pad: [0u8; 30] },
            Item33 { a: 0u8, b: 0u16, pad: [0u8; 30] },
            Item33 { a: 0u8, b: 0u16, pad: [0u8; 30] },
        ];

        pub fn read_small_u8(i: u8) -> u16 {
            let mut acc: u16 = 0u16;
            acc = acc +% (SMALL_ARR[i].a as u16);
            acc = acc +% SMALL_ARR[i].b;
            acc = acc +% (SMALL_ARR[i].pad[0] as u16);
            acc
        }

        pub fn read_small_u16(i: u16) -> u16 {
            SMALL_ARR[i].b
        }

        pub fn read_big_u8(i: u8, j: u8) -> u16 {
            BIG_ARR[i].b +% BIG_ARR[j].b
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front compile");

    // Debug mode: bounds checks must still be emitted, while 8-bit inline mul handles SMALL_ARR.
    let dbg_out =
        compile_z80_with_options(&prog, &[], CompileOptions::debug()).expect("debug compile");
    assert!(
        dbg_out.asm_listing.contains("__aun_panic"),
        "debug mode must keep bounds checks on small array"
    );
    assert!(
        dbg_out.asm_listing.contains("call __aun_mul_hl_33"),
        "large array [Item33; 9] (8*33=264 > 255) should still use __aun_mul_hl_33 in debug:\n{}",
        dbg_out.asm_listing
    );

    // Compile SMALL_ARR-only program in release and debug to assert zero __aun_mul_*_33 emission.
    let small_only_src = r#"
        struct Item33 {
            a: u8,
            b: u16,
            pad: [u8; 30],
        }
        static mut SMALL_ARR: [Item33; 3] = [
            Item33 { a: 1u8, b: 10u16, pad: [0u8; 30] },
            Item33 { a: 2u8, b: 20u16, pad: [0u8; 30] },
            Item33 { a: 3u8, b: 30u16, pad: [0u8; 30] },
        ];
        pub fn read_small_hoisted(i: u8) -> u16 {
            let mut acc: u16 = 0u16;
            acc = acc +% (SMALL_ARR[i].a as u16);
            acc = acc +% SMALL_ARR[i].b;
            acc = acc +% (SMALL_ARR[i].pad[0] as u16);
            acc
        }
        pub fn read_small_u16(i: u16) -> u16 {
            SMALL_ARR[i].b
        }
    "#;
    let small_prog = aun_front::compile_str(0, small_only_src).expect("small front");
    let rel_out = compile_z80_with_options(&small_prog, &[], CompileOptions::release())
        .expect("release compile");
    let (rel_sdas, _, _) = compile_z80_sdasz80("small_mul", &small_prog, CompileOptions::release())
        .expect("release sdasz80");
    let dbg_small = compile_z80_with_options(&small_prog, &[], CompileOptions::debug())
        .expect("debug small compile");

    for (label, text) in [
        ("release bin", &rel_out.asm_listing),
        ("release sdasz80", &rel_sdas),
        ("debug bin", &dbg_small.asm_listing),
    ] {
        assert!(
            !text.contains("__aun_mul_hl_33") && !text.contains("__aun_mul_a_33"),
            "{label} must not reference or emit __aun_mul_hl_33/__aun_mul_a_33 for [Item33; 3]:\n{text}"
        );
        assert!(
            text.contains("add a, a"),
            "{label} must emit 8-bit shift-add multiply:\n{text}"
        );
    }
}

#[test]
fn slice_index_release_eliminates_dead_len_reload() {
    let src = r#"
        pub fn read_pair(a: u16, s: &const [u8], i: u16, j: u16) -> u8 {
            let x: u8 = s[i];
            let y: u8 = s[j];
            x +% y +% (a as u8)
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front compile");
    let bin_out = compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("compile_z80_with_options");
    let (sdas, _, _) = compile_z80_sdasz80("slice_idx_len", &prog, CompileOptions::release())
        .expect("compile_z80_sdasz80");

    for (label, text) in [("bin", &bin_out.asm_listing), ("sdasz80", &sdas)] {
        assert!(
            !text.contains("ld d, h") && !text.contains("ld e, l"),
            "release slice indexing must not copy unused fat-ptr .len into DE in {label}:\n{text}"
        );
        // Stack slice param `s` is at IX+6 (ptr at +6/+7, len at +8/+9): .len must never be loaded.
        assert!(
            !text.contains("(ix+8)") && !text.contains("(ix + 8)") && !text.contains("8 (ix)"),
            "release slice indexing must not load unused fat-ptr .len from IX+8 in {label}:\n{text}"
        );
    }
}

#[test]
fn issue42_u8_rot_shifts_u16_bitpack_and_ldir_memset_codegen() {
    let src = r#"
        struct KeyFields {
            a: u8,
            b: u8,
            c: u8,
            d: u8,
            flag: bool,
            arr: [u8; 4],
        }

        pub fn u8_shifts(x: u8, s: i8) -> u16 {
            let s5 = x << 5;
            let s6 = x << 6;
            let s7 = x << 7;
            let r5 = x >> 5;
            let r6 = x >> 6;
            let r7 = x >> 7;
            let sr5 = (s >> 5) as u8;
            ((s5 ^ s6 ^ s7 ^ r5 ^ r6 ^ r7) as u16) | ((sr5 as u16) << 8)
        }

        pub fn pack_key(k: &KeyFields) -> u16 {
            let v0 = k.arr[1];
            let v1 = k.arr[2];
            ((k.a as u16))
                | (((k.flag as u16) << 5))
                | (((k.b & 0x07u8) as u16) << 2)
                | ((v0 as u16) << 8)
                | ((v1 as u16) << 12)
                | ((k.c as u16) << 15)
        }

        pub fn memset_short_and_long() -> u8 {
            let mut short_buf: [u8; 8] = [0x11u8; 8];
            let mut long_buf: [u8; 44] = [0x20u8; 44];
            short_buf[0] +% long_buf[43]
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front compile");
    let (sdas, _, _) = compile_z80_sdasz80("issue42_unit", &prog, CompileOptions::release())
        .expect("compile_z80_sdasz80");

    let fn_body = |name: &str| -> String {
        let mut out = String::new();
        let mut in_fn = false;
        for line in sdas.lines() {
            let t = line.trim();
            if t == format!("{name}:") {
                in_fn = true;
            } else if in_fn
                && t.ends_with(':')
                && !t.starts_with(&format!("{name}_"))
                && !t.starts_with(&format!("{name}::"))
            {
                break;
            }
            if in_fn {
                out.push_str(line);
                out.push('\n');
            }
        }
        out
    };

    let sh_asm = fn_body("u8_shifts");
    assert!(
        sh_asm.contains("rrca") && sh_asm.contains("#0xE0"),
        "expected rrca + #0xE0:\n{sh_asm}"
    );
    assert!(
        sh_asm.contains("rlca") && sh_asm.contains("#0x07"),
        "expected rlca + #0x07:\n{sh_asm}"
    );
    assert!(
        sh_asm.contains("sra\ta")
            || sh_asm.contains("sra a")
            || sh_asm.contains("sra\te")
            || sh_asm.contains("sra e"),
        "expected exact sra a/e for i8 >> 5:\n{sh_asm}"
    );

    let pack_asm = fn_body("pack_key");
    let pack_after_prologue = pack_asm
        .split_once("pop\tix")
        .or_else(|| pack_asm.split_once("pop ix"))
        .map(|(_, rest)| rest)
        .unwrap_or(&pack_asm);
    assert!(
        !pack_after_prologue.contains("push\thl") && !pack_after_prologue.contains("push hl"),
        "pack_key body should not push hl:\n{pack_asm}"
    );
    assert!(
        !pack_after_prologue.contains("pop\thl") && !pack_after_prologue.contains("pop hl"),
        "pack_key body should not pop hl:\n{pack_asm}"
    );
    assert!(
        !pack_asm.contains("add\thl")
            && !pack_asm.contains("add hl")
            && !pack_asm.contains("ex\tde")
            && !pack_asm.contains("ex de")
            && !pack_asm.contains("__aun_ram")
            && !pack_asm.contains("ld\th, #0")
            && !pack_asm.contains("ld h, 0"),
        "pack_key should accumulate bytes in D/E without HL widening or __aun_ram:\n{pack_asm}"
    );
    assert!(
        (pack_asm.contains("or\te") || pack_asm.contains("or e"))
            && (pack_asm.contains("or\td") || pack_asm.contains("or d")),
        "pack_key should use 8-bit or e / or d accumulators:\n{pack_asm}"
    );

    let ms_asm = fn_body("memset_short_and_long");
    assert!(
        ms_asm.contains("djnz"),
        "short 8-byte memset should keep djnz:\n{ms_asm}"
    );
    assert!(
        ms_asm.contains("ldir"),
        "long 44-byte memset should use overlapping ldir:\n{ms_asm}"
    );
}

#[test]
fn issue43_signed_i16_fallthrough_ovf_tail_and_high_byte_cmps() {
    let src = r#"
        pub fn gen_cmp(a: i16, b: i16) -> u8 {
            if a < b { 1u8 } else { 2u8 }
        }

        pub fn aligned_cmps(x: i16) -> u8 {
            let mut m: u8 = 0u8;
            if x < 0x0400i16 { m = m | 1u8; }
            if x >= -1024i16 { m = m | 2u8; }
            if x <= 0x03FFi16 { m = m | 4u8; }
            if x > -1025i16 { m = m | 8u8; }
            m
        }

        pub fn unaligned_le(x: i16) -> u8 {
            if x <= 0x0400i16 { 1u8 } else { 0u8 }
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front compile");
    let bin_out = compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("compile_z80_with_options");
    let (sdas, _, _) = compile_z80_sdasz80("issue43_cmp", &prog, CompileOptions::release())
        .expect("compile_z80_sdasz80");

    for (label, text) in [("bin", &bin_out.asm_listing), ("sdasz80", &sdas)] {
        // Signed i16 compare avoids inline double-branch bloat: either Legacy's out-of-line
        // `_cmp_ovf_` tail stub or VMIR's branchless sign-bias (`xor 0x80; sbc hl, de; jr c`).
        let fn_gen_start = text.find("gen_cmp:").expect("gen_cmp: label");
        let fn_gen_end = text[fn_gen_start..]
            .find("\naligned_cmps:")
            .map(|o| fn_gen_start + o)
            .unwrap_or(text.len());
        let gen_slice = &text[fn_gen_start..fn_gen_end];
        assert!(
            text.contains("_cmp_ovf_")
                || ((gen_slice.contains("xor 0x80") || gen_slice.contains("xor #0x80"))
                    && gen_slice.contains("sbc hl, de")
                    && !gen_slice.contains("jp pe,")),
            "expected compact signed i16 compare (_cmp_ovf_ tail stub or branchless xor 0x80) in {label}:\n{text}"
        );
        // Aligned high-byte compares (`aligned_cmps`) avoid `sbc hl, de`.
        let fn_aligned_start = text.find("aligned_cmps:").expect("aligned_cmps: label");
        let fn_aligned_end = text[fn_aligned_start..]
            .find("\nunaligned_le:")
            .map(|o| fn_aligned_start + o)
            .unwrap_or(text.len());
        let aligned_slice = &text[fn_aligned_start..fn_aligned_end];
        assert!(
            !aligned_slice.contains("sbc hl, de")
                && (aligned_slice.contains("xor 0x80") || aligned_slice.contains("xor #0x80"))
                && (aligned_slice.contains("cp 0x84") || aligned_slice.contains("cp #0x84")),
            "256B-aligned compares should lower via high-byte H without sbc hl, de in {label}:\n{aligned_slice}"
        );
        // `x <= 0x0400` is NOT equivalent to high-byte-only compare; it must inspect both `l`
        // and `h` (either via the 9-byte `sub l; sbc a, h` fast path (#546) or 16-bit `sbc hl, de`).
        let unaligned_slice = &text[fn_aligned_end..];
        assert!(
            unaligned_slice.contains("sbc hl, de")
                || (unaligned_slice.contains("sub l") && unaligned_slice.contains("sbc a, h")),
            "unaligned x <= 0x0400 must still test both low and high bytes in {label}:\n{unaligned_slice}"
        );
    }
}

#[test]
fn issue51_codegen_hl_walk_and_invalidation_negative_cases() {
    let src = r#"
        pub struct Item {
            tag: u8,
            pad: [u8; 8],
            x_px: u8,
            y_px: u8,
            w16: u16,
            w2: u16,
        }
        static mut ITEMS: [Item; 4] = [
            Item { tag: 0u8, pad: [0u8; 8], x_px: 0u8, y_px: 0u8, w16: 0u16, w2: 0u16 }; 4
        ];
        static mut OUT_X: u8 = 0u8;
        static mut OUT_Y: u8 = 0u8;

        #[inline(never)]
        fn touch_extern() {
            asm!("nop");
        }

        pub fn walk_adjacent(bi: u8, dummy: &mut Item) -> u8 {
            // Passing `dummy` claims IX, forcing `&ITEMS[bi]` to live as a spilled HL pointer.
            dummy.tag = 1u8;
            let b: &mut Item = &mut ITEMS[bi as u16];
            OUT_X = b.x_px;
            OUT_Y = b.y_px;
            OUT_X +% OUT_Y
        }

        pub fn walk_invalidate_on_call(bi: u8, dummy: &mut Item) -> u8 {
            dummy.tag = 1u8;
            let b: &mut Item = &mut ITEMS[bi as u16];
            let x: u8 = b.x_px;
            touch_extern();
            let y: u8 = b.y_px;
            x +% y
        }

        pub fn walk_after_16bit_read(bi: u8, dummy: &mut Item) -> u16 {
            dummy.tag = 1u8;
            let b: &mut Item = &mut ITEMS[bi as u16];
            let w1: u16 = b.w16;
            let w2: u16 = b.w2;
            w1 +% w2
        }

        pub fn walk_across_branch(bi: u8, dummy: &mut Item) -> u8 {
            dummy.tag = 1u8;
            let b: &mut Item = &mut ITEMS[bi as u16];
            let x: u8 = b.x_px;
            if x != 0u8 {
                OUT_Y = b.y_px;
            }
            x
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front compile");
    let out = compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("compile_z80_with_options");
    let fn_body = |name: &str| -> String {
        let start = out.asm_listing.find(&format!("{name}:")).expect(name);
        let rest = &out.asm_listing[start..];
        let end = rest[1..]
            .find("\nwalk_")
            .or_else(|| rest[1..].find("\ntouch_"))
            .or_else(|| rest[1..].find("\n;"))
            .map(|o| o + 1)
            .unwrap_or(rest.len());
        rest[..end].to_string()
    };

    let adj = fn_body("walk_adjacent");
    assert!(
        adj.contains("inc hl"),
        "walk_adjacent should walk HL from +9 to +10 via inc hl:\n{adj}"
    );
    assert!(
        !adj.contains("0x000A"),
        "walk_adjacent must not emit ld de, 0x000A; add hl, de:\n{adj}"
    );

    let inv = fn_body("walk_invalidate_on_call");
    assert!(
        inv.contains("call touch_extern")
            && (inv.contains("0x000A")
                || inv.contains("inc bc\n    ld h, b")
                || inv.contains("(ix + 10)")
                || inv.contains("(iy + 10)")),
        "walk_invalidate_on_call must invalidate HL across call (reload +10) or keep base in preserved IX/IY:\n{inv}"
    );

    let w16 = fn_body("walk_after_16bit_read");
    assert!(
        !w16.contains("0x000D")
            && (w16.matches("inc hl").count() >= 2
                || (w16.contains("(iy + 11)") && w16.contains("(iy + 13)"))
                || (w16.contains("(ix + 11)") && w16.contains("(ix + 13)"))),
        "walk_after_16bit_read should use (ix/iy + 11)/(ix/iy + 13) or update HL offset after 16-bit read (+11..+12 -> +13 via inc hl without 0x000D add):\n{w16}"
    );

    let cross_bb = fn_body("walk_across_branch");
    assert!(
        (cross_bb.contains("inc hl")
            || cross_bb.contains("(iy + 10)")
            || cross_bb.contains("(ix + 10)"))
            && !cross_bb.contains("0x000A"),
        "walk_across_branch should use (ix/iy + 10) or propagate HL across BB boundary and walk +9 -> +10 via inc hl:\n{cross_bb}"
    );
}

#[test]
fn issue52_u16_bitpack_8bit_de_accumulators_and_soundness() {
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
            (sel as u16)
                | (((p as u16) & 0x0003u16) << 3)
                | (((s >> 5) as u16) << 5)
                | add_m
                | ((q as u16) << 10)
        }

        pub fn pack_mid_clobber(a: u8, b: u8, p: u8, q: u8) -> u16 {
            (((p & 0x07u8) as u16) << 2)
                | ((((a +% b) & 0x03u8) as u16) << 8)
                | ((q as u16) << 10)
        }

        pub fn pack_unmasked_spill(a: u8, b: u8) -> u16 {
            ((a as u16) << 3) | ((b as u16) << 10)
        }

        pub fn pack_mixed_if_spill(cond: bool, a: u8, b: u8) -> u16 {
            let v = if cond { a & 0x03u8 } else { b };
            (v as u16) << 5
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front compile");
    let (sdas, _, _) = compile_z80_sdasz80("issue52_unit", &prog, CompileOptions::release())
        .expect("compile_z80_sdasz80");

    let fn_body = |name: &str| -> String {
        let mut out = String::new();
        let mut in_fn = false;
        for line in sdas.lines() {
            let t = line.trim();
            if t == format!("{name}:") {
                in_fn = true;
            } else if in_fn
                && t.ends_with(':')
                && !t.starts_with(&format!("{name}_"))
                && !t.starts_with(&format!("{name}::"))
            {
                break;
            }
            if in_fn {
                out.push_str(line);
                out.push('\n');
            }
        }
        out
    };

    for name in ["pack_bbb88", "pack_if_shr_u16mask"] {
        let asm = fn_body(name);
        assert!(
            !asm.contains("add\thl") && !asm.contains("add hl"),
            "{name} must not widen byte-contained shifts to add hl, hl:\n{asm}"
        );
        assert!(
            !asm.contains(", hl")
                && !asm.contains("hl, (__aun_ram")
                && !asm.contains("ld\th, #0")
                && !asm.contains("ld h, 0"),
            "{name} must not spill/reload HL in __aun_ram or zero-extend ld h, 0:\n{asm}"
        );
        assert!(
            (asm.contains("or\te") || asm.contains("or e"))
                && (asm.contains("or\td")
                    || asm.contains("or d")
                    || asm.contains("or\th")
                    || asm.contains("or h")),
            "{name} should accumulate low/high bytes in E and D/H:\n{asm}"
        );
    }

    let mid_asm = fn_body("pack_mid_clobber");
    assert!(
        !mid_asm.contains("add\thl") && !mid_asm.contains("add hl"),
        "pack_mid_clobber must keep byte-contained shifts 8-bit even across E-clobbering add:\n{mid_asm}"
    );

    let spill_asm = fn_body("pack_unmasked_spill");
    assert!(
        spill_asm.contains("add\thl, hl") || spill_asm.contains("add hl, hl"),
        "pack_unmasked_spill must preserve upper-byte spillover of unmasked u8 << 3:\n{spill_asm}"
    );

    let mixed_asm = fn_body("pack_mixed_if_spill");
    assert!(
        mixed_asm.contains("rrca")
            && (mixed_asm.contains("ld\th, a") || mixed_asm.contains("ld h, a")),
        "pack_mixed_if_spill must preserve upper-byte spillover when one if-arm is unmasked:\n{mixed_asm}"
    );
}

#[test]
fn issue53_overlay_blobs_run_lir_passes_without_symbol_collisions_and_track_stack() {
    let make_src = |resident_jtbl: bool| -> String {
        let res_dispatch = if resident_jtbl {
            r#"
            pub fn res_dispatch(k: u8) -> u8 {
                if k == 0u8 { return 11u8; }
                if k == 1u8 { return 22u8; }
                if k == 2u8 { return 33u8; }
                if k == 3u8 { return 44u8; }
                if k == 4u8 { return 55u8; }
                if k == 5u8 { return 66u8; }
                if k == 6u8 { return 77u8; }
                if k == 7u8 { return 88u8; }
                if k == 8u8 { return 99u8; }
                if k == 9u8 { return 110u8; }
                if k == 10u8 { return 121u8; }
                if k == 11u8 { return 132u8; }
                if k == 12u8 { return 143u8; }
                if k == 13u8 { return 154u8; }
                0u8
            }
            "#
        } else {
            ""
        };
        format!(
            r#"
            target test_ovl : z80 {{
                space MainRam : flat @ 0x0100..0xBFFF;
                stack MainStack @ 0xBF00..0xBFFF;
                on_swap(ops: &const [LoadOp]) => noop_swap(ops);
            }}

            static mut OUT_VAL: u16 = 0u16;
            extern "asm" {{
                fn ovl_ext_tag() -> u8 in A;
            }}
            fn noop_swap(_ops: &const [LoadOp]) {{}}

            {res_dispatch}

            machine Scene {{
                state Idle;
                #[swap_boundary]
                state Parent {{
                    #[swap_boundary]
                    state ChildA;
                    #[swap_boundary]
                    state ChildB;
                    initial ChildA;
                }}
                transitions {{
                    Idle -> Parent;
                    Parent::ChildA -> Parent::ChildB;
                    Parent -> Idle;
                }}
                on Idle {{}}
                on Parent {{
                    fn parent_dispatch(&mut self, x: u8) -> u16 {{
                        let b: u16 = ovl_ext_tag() as u16;
                        if x == 0u8 {{ return 0x101u16 +% b; }}
                        if x == 1u8 {{ return 0x102u16 +% b; }}
                        if x == 2u8 {{ return 0x103u16 +% b; }}
                        if x == 3u8 {{ return 0x104u16 +% b; }}
                        if x == 4u8 {{ return 0x105u16 +% b; }}
                        if x == 5u8 {{ return 0x106u16 +% b; }}
                        if x == 6u8 {{ return 0x107u16 +% b; }}
                        if x == 7u8 {{ return 0x108u16 +% b; }}
                        if x == 8u8 {{ return 0x109u16 +% b; }}
                        if x == 9u8 {{ return 0x10Au16 +% b; }}
                        if x == 10u8 {{ return 0x10Bu16 +% b; }}
                        if x == 11u8 {{ return 0x10Cu16 +% b; }}
                        if x == 12u8 {{ return 0x10Du16 +% b; }}
                        if x == 13u8 {{ return 0x10Eu16 +% b; }}
                        0x199u16
                    }}
                }}
                on Parent::ChildA {{
                    fn compute(&mut self, x: u8) -> u16 {{
                        let a: u16 = ((x as u16) *% 3u16) +% 11u16;
                        OUT_VAL = (OUT_VAL +% a) ^ 0x0055u16;
                        if x == 0u8 {{ return self.parent_dispatch(0u8) +% OUT_VAL; }}
                        OUT_VAL = (OUT_VAL +% a) ^ 0x0055u16;
                        if x == 1u8 {{ return self.parent_dispatch(1u8) +% OUT_VAL; }}
                        OUT_VAL = (OUT_VAL +% a) ^ 0x0055u16;
                        if x == 2u8 {{ return self.parent_dispatch(2u8) +% OUT_VAL; }}
                        OUT_VAL = (OUT_VAL +% a) ^ 0x0055u16;
                        if x == 3u8 {{ return self.parent_dispatch(3u8) +% OUT_VAL; }}
                        OUT_VAL = (OUT_VAL +% a) ^ 0x0055u16;
                        if x == 4u8 {{ return self.parent_dispatch(4u8) +% OUT_VAL; }}
                        OUT_VAL = (OUT_VAL +% a) ^ 0x0055u16;
                        self.parent_dispatch(x) +% OUT_VAL
                    }}
                }}
                on Parent::ChildB {{
                    fn compute(&mut self, x: u8) -> u16 {{
                        if x == 0u8 {{ return 1u16; }}
                        if x == 1u8 {{ return 2u16; }}
                        if x == 2u8 {{ return 3u16; }}
                        if x == 3u8 {{ return 4u16; }}
                        if x == 4u8 {{ return 5u16; }}
                        if x == 5u8 {{ return 6u16; }}
                        if x == 6u8 {{ return 7u16; }}
                        if x == 7u8 {{ return 8u16; }}
                        if x == 8u8 {{ return 9u16; }}
                        if x == 9u8 {{ return 10u16; }}
                        if x == 10u8 {{ return 11u16; }}
                        if x == 11u8 {{ return 12u16; }}
                        if x == 12u8 {{ return 13u16; }}
                        if x == 13u8 {{ return 14u16; }}
                        99u16
                    }}
                }}
            }}

            pub fn main(mode: u8, x: u8) -> u16 {{
                let mut m: Scene = Scene::new();
                let _res: u8 = if mode == 0u8 {{
                    {}
                }} else {{
                    0u8
                }};
                // Repeated Resident sequence for outliner when resident_jtbl == true
                if x == 250u8 {{
                    OUT_VAL = (OUT_VAL *% 3u16) +% 7u16 +% (mode as u16);
                }} else if x == 251u8 {{
                    OUT_VAL = (OUT_VAL *% 3u16) +% 7u16 +% (mode as u16);
                }}
                if mode == 1u8 {{
                    m.transit(Parent::ChildA {{}});
                }} else {{
                    m.transit(Parent::ChildB {{}});
                }}
                let r: u16 = m.compute(x);
                m.transit(Idle {{}});
                r
            }}
        "#,
            if resident_jtbl {
                "res_dispatch(x)"
            } else {
                "0u8"
            }
        )
    };

    let ext_s = ExternalAsm {
        name: "ovl_ext.s".to_string(),
        source: "ovl_ext_tag:\n    ld a, #0x2A\n    ld h, h ; untouchable-ext\n    ret\n"
            .to_string(),
        owner_state: Some("Scene::Parent".to_string()),
        is_startup: false,
    };

    for resident_jtbl in [true, false] {
        let src = make_src(resident_jtbl);
        let prog = aun_front::compile_str(0, &src).expect("front compile");
        let out = compile_z80_with_external_asms(
            &prog,
            std::slice::from_ref(&ext_s),
            CompileOptions {
                code_origin: 0x0100,
                ram_base: 0x9000,
                ..CompileOptions::release()
            },
        )
        .expect("compile_z80_with_external_asms");
        assert_eq!(out.overlays.len(), 3, "Parent, ChildA, ChildB");

        let parent = &out.overlays[0];
        let child_a = &out.overlays[1];
        let child_b = &out.overlays[2];

        // 1. Namespaced jump tables and reused `__aun_jtbl_dispatch`
        assert!(
            parent.asm_listing.contains("__aun_jt_ovl0_0:"),
            "parent overlay should run jumptable compression:\n{}",
            parent.asm_listing
        );
        assert!(
            child_b.asm_listing.contains("__aun_jt_ovl2_0:"),
            "child B overlay should use ovl2-prefixed jump table:\n{}",
            child_b.asm_listing
        );
        if resident_jtbl {
            assert!(
                out.symbols.contains_key("__aun_jtbl_dispatch"),
                "Resident should define __aun_jtbl_dispatch"
            );
            assert!(
                !parent.asm_listing.contains("__aun_jtbl_dispatch:")
                    && !child_a.asm_listing.contains("__aun_jtbl_dispatch:")
                    && !child_b.asm_listing.contains("__aun_jtbl_dispatch:"),
                "overlays must reuse Resident __aun_jtbl_dispatch without redefining it"
            );
        } else {
            assert!(
                parent.asm_listing.contains("__aun_jtbl_dispatch:"),
                "parent overlay should emit __aun_jtbl_dispatch when Resident has none:\n{}",
                parent.asm_listing
            );
            assert!(
                !child_a.asm_listing.contains("__aun_jtbl_dispatch:")
                    && !child_b.asm_listing.contains("__aun_jtbl_dispatch:"),
                "child overlays must reuse parent __aun_jtbl_dispatch without redefining it"
            );
        }

        // 2. Resident __aun_out_* must not leak as `.equ` into overlays
        assert!(
            !parent.asm_listing.contains("__aun_out_0 =")
                && !child_a.asm_listing.contains("__aun_out_0 ="),
            "internal LIR symbols must not leak into overlay equ headers"
        );

        // 3. Parent's external .s block appended verbatim after LIR passes
        assert!(
            parent.asm_listing.contains("; untouchable-ext")
                && parent.asm_listing.contains("ovl_ext_tag:"),
            "parent external .s must remain untouched after LIR"
        );

        // 4. Overlay outlined helpers use per-blob namespacing and contribute to `max_stack_bytes`
        let total_ovl_outlined: usize = out
            .overlays
            .iter()
            .filter(|o| o.asm_listing.contains(&format!("__aun_out_ovl{}_", o.id)))
            .count();
        assert!(
            total_ovl_outlined >= 1,
            "expected at least one overlay to emit namespaced __aun_out_ovl<id>_* helpers"
        );

        // Absolute overlay targets and external bodies must remain explicit
        // unknowns until target sets/contracts are provided.
        assert!(out.max_stack_bytes.is_none());
        assert!(!out.stack_analysis.unknowns.is_empty());
    }
}

#[test]
fn issue54_ram_stack_bounds_overlay_alignment_and_auto_ram_base() {
    // 1. RAM-vs-stack overlap (via external .s _BSS pushing final_ram_end past stack.start)
    let stack_src = r#"
        target pc88_bounds : z80 {
            space MainRam   @ 0x0100..0xBFFF;
            stack MainStack @ 0xBF00..0xBFFF;
        }
        static mut WORK: [u8; 32] = [0u8; 32];
        pub fn main() -> u8 { WORK[0] }
    "#;
    let prog = aun_front::compile_str(0, stack_src).expect("front");
    let big_ext = ExternalAsm {
        name: "ext_bss.s".to_string(),
        source: "        .area _BSS\next_big_buf: .ds 300\n        .area _CODE\n".to_string(),
        owner_state: None,
        is_startup: false,
    };
    let err = compile_z80_with_external_asms(
        &prog,
        std::slice::from_ref(&big_ext),
        CompileOptions {
            code_origin: 0x0100,
            ram_base: 0xBE00,
            ..CompileOptions::release()
        },
    )
    .expect_err("expected RAM + ext .s _BSS > stack.start error");
    assert!(
        err.contains("overlaps stack `MainStack`"),
        "unexpected stack overlap error: {err}"
    );

    // 2. RAM upper space bound check (and allow separate space above stack)
    let upper_src = r#"
        target upper_bounds : z80 {
            space LowRam @ 0x0100..0x8FFF;
            stack Stk    @ 0x8F00..0x8FFF;
            space HiRam  @ 0xC000..0xC03F;
        }
        static mut BIG: [u8; 80] = [0u8; 80];
        pub fn main() -> u8 { BIG[0] }
    "#;
    let upper_prog = aun_front::compile_str(0, upper_src).expect("front");
    let err_hi = compile_z80_with_options(
        &upper_prog,
        &[],
        CompileOptions {
            code_origin: 0x0100,
            ram_base: 0xC000,
            ..CompileOptions::release()
        },
    )
    .expect_err("expected RAM exceeding HiRam end 0xC03F error");
    assert!(
        err_hi.contains("exceeds space `HiRam`"),
        "unexpected upper space error: {err_hi}"
    );

    // 3. Auto ram_base packs RAM + aligned globals + external .s _BSS cleanly below MainStack
    let auto_src = r#"
        target auto_ram : z80 {
            space MainRam   @ 0x0100..0xBFFF;
            stack MainStack @ 0xBF00..0xBFFF;
        }
        #[align(256)]
        static mut ALIGNED_TBL: [u8; 16] = [1u8; 16];
        static mut COUNTER: u16 = 0u16;
        pub fn main() -> u16 {
            COUNTER = COUNTER +% (ALIGNED_TBL[0] as u16);
            COUNTER
        }
    "#;
    let auto_prog = aun_front::compile_str(0, auto_src).expect("front");
    let auto_out = compile_z80_with_external_asms(
        &auto_prog,
        &[big_ext],
        CompileOptions {
            code_origin: 0x0100,
            auto_ram_base: true,
            ..CompileOptions::release()
        },
    )
    .expect("auto ram_base should converge cleanly");
    assert_eq!(
        auto_out.ram_base & 0x00FF,
        0,
        "ram_base respects #[align(256)]"
    );
    assert!(
        auto_out.ram_end <= 0xBF00,
        "auto ram_end 0x{:04X} must not overlap stack @ 0xBF00",
        auto_out.ram_end
    );
    assert!(
        0xBF00 - auto_out.ram_end < 256,
        "auto ram_base should pack within one alignment unit below stack (ram_base=0x{:04X}, ram_end=0x{:04X})",
        auto_out.ram_base,
        auto_out.ram_end
    );

    // 4. Overlay load alignment enforcement (256B sector granularity + parent/child origin alignment)
    let ovl_src = r#"
        target ovl_align : z80 {
            space MainRam   @ 0x0100..0xBFFF;
            stack MainStack @ 0xBF00..0xBFFF;
            on_swap(ops: &const [LoadOp]) => do_swap(ops);
        }
        fn do_swap(_ops: &const [LoadOp]) {}
        machine M {
            state Idle;
            #[swap_boundary]
            state Parent {
                #[swap_boundary]
                state Child;
                initial Child;
            }
            transitions {
                Idle -> Parent;
                Parent -> Idle;
            }
            on Idle {}
            on Parent {
                fn p_step(&mut self, x: u8) -> u8 { x +% 1u8 }
            }
            on Parent::Child {
                fn c_step(&mut self, x: u8) -> u8 { self.p_step(x) +% 2u8 }
            }
        }
        pub fn main() -> u8 {
            let mut m: M = M::new();
            m.transit(Parent::Child {});
            m.c_step(5u8)
        }
    "#;
    let ovl_prog = aun_front::compile_str(0, ovl_src).expect("front");
    let base_out = compile_z80_with_options(
        &ovl_prog,
        &[],
        CompileOptions {
            code_origin: 0x0100,
            ram_base: 0x8000,
            overlay_load_align: 1,
            ..CompileOptions::release()
        },
    )
    .expect("baseline compile");
    let p_origin = base_out.overlays[0].origin;
    let p_raw_size = base_out.overlays[0].bin.len();
    let c_raw_size = base_out.overlays[1].bin.len();
    assert!(p_raw_size < 256 && p_raw_size > 0);

    // Set ram_base so Parent + Child raw sizes fit, yet 256B-aligned load
    // (`p_origin + 256`) overlaps `tight_ram`.
    let tight_ram = p_origin + (p_raw_size as u16) + (c_raw_size as u16) + 16;
    assert!(
        tight_ram < p_origin + 256,
        "expected gap between raw end and 256B aligned end"
    );
    // Byte-exact passes:
    compile_z80_with_options(
        &ovl_prog,
        &[],
        CompileOptions {
            code_origin: 0x0100,
            ram_base: tight_ram,
            overlay_load_align: 1,
            ..CompileOptions::release()
        },
    )
    .expect("byte-exact fit succeeds");
    // 256B sector-aligned rejects:
    let align_err = compile_z80_with_options(
        &ovl_prog,
        &[],
        CompileOptions {
            code_origin: 0x0100,
            ram_base: tight_ram,
            overlay_load_align: 256,
            ..CompileOptions::release()
        },
    )
    .expect_err("256B aligned overlay load must reject overlap with tight_ram");
    assert!(
        align_err.contains("aligned 256 bytes to 256B"),
        "unexpected aligned overlay error: {align_err}"
    );

    // When plenty of room exists, Child origin packs directly after Parent's payload (#830)
    // while both Parent and Child still have 256B-aligned load sizes.
    let aligned_ok = compile_z80_with_options(
        &ovl_prog,
        &[],
        CompileOptions {
            code_origin: 0x0100,
            auto_ram_base: true,
            overlay_load_align: 256,
            ..CompileOptions::release()
        },
    )
    .expect("aligned overlays + auto_ram_base succeed");
    assert_eq!(aligned_ok.overlays[0].aligned_size, 256);
    assert_eq!(aligned_ok.overlays[1].aligned_size, 256);
    assert_eq!(
        aligned_ok.overlays[1].origin,
        aligned_ok.overlays[0].origin + (aligned_ok.overlays[0].bin.len() as u16),
        "child overlay must pack directly after parent's payload (#830)"
    );
}

#[test]
fn issue55_ix_static_fast_entry_single_and_dual_entry_codegen() {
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
                Ball { x: 0, y: 0, vx: 0, vy: 0, px: 0, py: 0, active: 0, pad: [0u8; 22] },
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

        fn helper_dual(bi: u8) {
            G_STATE.balls[bi].px = (G_STATE.balls[bi].x >> 8) as u8;
            G_STATE.balls[bi].py = (G_STATE.balls[bi].y >> 8) as u8;
            G_STATE.balls[bi].pad[6] = G_STATE.balls[bi].pad[6] +% 1u8;
            G_STATE.balls[bi].pad[7] = G_STATE.balls[bi].pad[7] +% 2u8;
            G_STATE.balls[bi].pad[8] = G_STATE.balls[bi].pad[8] +% 3u8;
            G_STATE.balls[bi].pad[9] = G_STATE.balls[bi].pad[9] +% 4u8;
            G_STATE.balls[bi].pad[10] = G_STATE.balls[bi].pad[10] +% 5u8;
            G_STATE.balls[bi].pad[11] = G_STATE.balls[bi].pad[11] +% 6u8;
        }

        pub fn step_fast(bi: u8) -> i16 {
            if G_STATE.balls[bi].active == 0u8 {
                return 0;
            }
            leaf_only_fast(bi);
            helper_dual(bi);
            G_STATE.balls[bi].x +% G_STATE.balls[bi].y +% (G_STATE.balls[bi].px as i16)
        }

        pub fn step_other(bi: u8, other_bi: u8) -> i16 {
            leaf_only_fast(bi);
            helper_dual(other_bi);
            G_STATE.balls[bi].x +% G_STATE.balls[bi].y +% (G_STATE.balls[bi].py as i16)
        }

        pub fn cold_caller() {
            helper_dual(0u8);
        }
    "#;

    let prog = aun_front::compile_str(0, src).expect("front");
    let out = compile_z80_with_options(
        &prog,
        &[],
        CompileOptions {
            code_origin: 0x0100,
            ram_base: 0xC000,
            ..CompileOptions::release()
        },
    )
    .expect("release compile");

    let slice_fn = |asm: &str, label: &str| -> String {
        let pat = format!("\n{label}:\n");
        let start = asm
            .find(&pat)
            .unwrap_or_else(|| panic!("missing label `{label}` in:\n{asm}"))
            + pat.len();
        let rest = &asm[start..];
        let end = rest
            .find("\n__aun_")
            .into_iter()
            .chain(rest.lines().enumerate().skip(1).find_map(|(li, l)| {
                if !l.is_empty()
                    && !l.starts_with(' ')
                    && !l.starts_with('\t')
                    && !l.starts_with(';')
                    && l.ends_with(':')
                    && !crate::peephole::is_intra_fn_label(l.trim_end_matches(':'), Some(label))
                {
                    let offset = rest.lines().take(li).map(|x| x.len() + 1).sum::<usize>();
                    Some(offset)
                } else {
                    None
                }
            }))
            .min()
            .unwrap_or(rest.len());
        rest[..end].to_string()
    };

    let only_fast_body = slice_fn(&out.asm_listing, "leaf_only_fast");
    assert!(
        !only_fast_body.contains("push ix") && !only_fast_body.contains("pop ix"),
        "all-fast leaf_only_fast must omit push/pop ix:\n{only_fast_body}"
    );
    assert!(
        !only_fast_body.contains("__aun_mul"),
        "all-fast leaf_only_fast must not recompute index * 33:\n{only_fast_body}"
    );

    let dual_fast_body = slice_fn(&out.asm_listing, "helper_dual__ix");
    assert!(
        !dual_fast_body.contains("push ix") && !dual_fast_body.contains("pop ix"),
        "helper_dual__ix must omit push/pop ix:\n{dual_fast_body}"
    );
    assert!(
        !dual_fast_body.contains("__aun_mul"),
        "helper_dual__ix must not recompute index * 33:\n{dual_fast_body}"
    );

    let step_fast_body = slice_fn(&out.asm_listing, "step_fast");
    assert!(
        step_fast_body.contains("call leaf_only_fast"),
        "step_fast must call leaf_only_fast directly:\n{step_fast_body}"
    );
    assert!(
        step_fast_body.contains("call helper_dual__ix"),
        "step_fast must call helper_dual__ix for matching bi:\n{step_fast_body}"
    );
    assert!(
        !step_fast_body.contains("call helper_dual\n"),
        "step_fast must not call normal entry helper_dual:\n{step_fast_body}"
    );

    let step_other_body = slice_fn(&out.asm_listing, "step_other");
    assert!(
        step_other_body.contains("call helper_dual\n")
            || step_other_body.contains("call helper_dual\r\n"),
        "step_other with mismatched other_bi must use normal helper_dual:\n{step_other_body}"
    );

    let (sdas, _, _) = compile_z80_sdasz80("m", &prog, CompileOptions::release())
        .expect("sdasz80 release compile");
    assert!(
        sdas.contains("helper_dual__ix:"),
        "sdasz80 output must emit dual-entry label helper_dual__ix:\n{sdas}"
    );
}

#[test]
fn issue137_mir_outliner_skips_fixed_addr_u16_decrements() {
    let src = r#"
        target pc88 : z80 {
            space MainRam @ 0x0100..0xBFFF;
            stack MainStack @ 0xBF80..0xBFFF;
            bank_group HighWindow @ 0xC000..0xFFFF {
                bank HighWorkRam @ 0xEC00..0xEFFF;
                default HighWorkRam;
                switch(to) { HighWorkRam => { io_out(0x35, 0x00); } }
            }
        }

        struct Timers {
            fever: u16,
            burst: u16,
            combo: u16,
            event: u16,
            magnet: u16,
            hud: u8,
            combo_n: u8,
        }
        #[space(HighWorkRam)]
        static mut T: Timers;

        pub fn tick() {
            if T.combo > 0u16 { T.combo = T.combo -% 1u16; if T.combo == 0u16 { T.combo_n = 0u8; } }
            if T.event > 0u16 { T.event = T.event -% 1u16; if T.event == 0u16 { T.hud = T.hud +% 1u8; } }
            if T.fever > 0u16 { T.fever = T.fever -% 1u16; if T.fever == 0u16 { T.hud = T.hud +% 2u8; } }
            if T.burst > 0u16 { T.burst = T.burst -% 1u16; if T.burst == 0u16 { T.hud = T.hud +% 3u8; } }
            if T.magnet > 0u16 { T.magnet = T.magnet -% 1u16; if T.magnet == 0u16 { T.hud = T.hud +% 4u8; } }
        }
        pub fn main() { tick(); }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front compile");
    let out = compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("z80 release compile");
    assert!(
        !out.asm_listing.contains("__aun_mir_out_"),
        "fixed-address u16 decrements must not be outlined into an IX helper:\n{}",
        out.asm_listing
    );
    assert!(
        out.resident_bin.len() <= 128,
        "expected compact inline binary (<= 128 B), got {} B:\n{}",
        out.resident_bin.len(),
        out.asm_listing
    );
}

#[test]
fn issue126_bcd_in_place_no_ldir_snapshots() {
    let src = r#"
        static mut BSCORE10: bcd<10> = 0;
        static mut BPTS10: bcd<10> = 0;
        static mut BPEAK: bcd<10> = 0;
        static mut FLAG: u8 = 0u8;

        pub fn i_add_bcd() { BSCORE10 = BSCORE10 +| BPTS10; }
        pub fn cmp_gt() { if BSCORE10 > BPEAK { FLAG = 1u8; } }
        pub fn shr1() { BSCORE10 = BSCORE10 >> 1u8; }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front compile");
    let (sdas, _, _) = compile_z80_sdasz80("bcd126", &prog, CompileOptions::release())
        .expect("sdasz80 release compile");
    assert!(
        !sdas.contains("ldir"),
        "BCD add/compare/shr1 on non-overlapping globals must not emit ldir operand copies:\n{sdas}"
    );
    assert!(
        sdas.contains("rrd"),
        "shr1 should emit in-place rrd:\n{sdas}"
    );
}

#[test]
fn issue135_export_asm_layout_on_enums_and_struct_types() {
    let src = r#"
        #[export_asm_layout("SFX")]
        pub enum Sfx : u8 {
            Flip = 1u8,
            Sling = 3u8,
            Launch = 14u8,
        }

        #[export_asm_layout]
        pub enum StageEvt : u8 {
            StageClear = 10u8,
            BallLost,
        }

        #[export_asm_layout("B")]
        pub struct Ball {
            active: u8,
            x: i16,
            y: i16,
        }

        extern "asm" {
            fn read_equates() -> u16 in HL clobbers(A, F, HL);
        }

        pub fn main() -> u16 {
            read_equates()
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front compile");

    // 1. sdasz80 layout equates (used for .layout.inc)
    let eqs = collect_sdasz80_layout_equates(&prog, &CompileOptions::release())
        .expect("sdasz80 layout equates");
    let eq_map: HashMap<String, u16> = eqs.into_iter().collect();
    assert_eq!(eq_map.get("SFX_FLIP"), Some(&1));
    assert_eq!(eq_map.get("SFX_SLING"), Some(&3));
    assert_eq!(eq_map.get("SFX_LAUNCH"), Some(&14));
    assert_eq!(eq_map.get("STAGE_EVT_STAGE_CLEAR"), Some(&10));
    assert_eq!(eq_map.get("STAGE_EVT_BALL_LOST"), Some(&11));
    assert_eq!(eq_map.get("B_SIZE"), Some(&5));
    assert_eq!(eq_map.get("B_OFF_ACTIVE"), Some(&0));
    assert_eq!(eq_map.get("B_OFF_X"), Some(&1));
    assert_eq!(eq_map.get("B_OFF_Y"), Some(&3));

    // 2. --format bin external .s assembly receives the same injected equates
    let ext_s = r#"
        .area _CODE
    read_equates:
        ld hl, #(SFX_LAUNCH + STAGE_EVT_STAGE_CLEAR + B_OFF_Y + B_SIZE)
        ret
    "#;
    let out = compile_z80_with_options(&prog, &[ext_s], CompileOptions::release())
        .expect("bin compile with injected enum/struct equates");
    assert!(out.symbols.contains_key("read_equates"));
}

#[test]
fn issue141_cross_bb_hl_ptr_does_not_drop_sb_spill_store() {
    let src = r#"
        struct S { a: u8, pad: [u8; 30], blush: u8, b: u8 }
        static mut G: S;
        static mut PREV: u8 = 0u8;
        static mut X: u8 = 0u8;
        #[no_callback]
        extern "asm" {
            fn ext(x: u8 in A) clobbers(A, B, C, D, E, H, L, F);
        }
        pub fn upd_ptr(s: &S) {
            if s.blush != PREV {
                ext(if s.blush >= 100u8 { 1u8 } else { 0u8 });
                ext(s.blush);
                ext(2u8);
                PREV = s.blush;
            }
            if s.b != X { ext(s.b); X = s.b; }
        }
        pub fn upd() {
            let s: &S = &G;
            if s.blush != PREV {
                ext(if s.blush >= 100u8 { 1u8 } else { 0u8 });
                ext(s.blush);
                ext(2u8);
                PREV = s.blush;
            }
            if s.b != X { ext(s.b); X = s.b; }
        }
        fn main() { upd(); upd_ptr(&G); }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front compile");
    let (sdas, _, _) = compile_z80_sdasz80("repro141", &prog, CompileOptions::release())
        .expect("sdasz80 release compile");
    // Every 16-bit load `ld hl, (__aun_ram + N)` from an Uchiguri scratch/local slot
    // must have a corresponding store `ld (__aun_ram + N), hl` (or be promoted to push/pop).
    for line in sdas.lines() {
        let t = line.trim();
        if let Some(rest) = t.strip_prefix("ld hl, (")
            && let Some(slot) = rest.strip_suffix(')')
            && slot.starts_with("__aun_ram")
        {
            let store = format!("ld ({slot}), hl");
            assert!(
                sdas.contains(&store),
                "loaded `{slot}` into HL without any matching store `{store}`:\n{sdas}"
            );
        }
    }
}

#[test]
fn issue142_local_static_ref_and_const_index_fold_directly() {
    let src = r#"
        struct C { score: u32, hand_id: [u8; 4], hand_tier: [u8; 4] }
        static mut G: C;
        static mut R: u16 = 0u16;
        pub fn via_ref() {
            let ids: &[u8; 4] = &G.hand_id;
            let t: &[u8; 4] = &G.hand_tier;
            R = (ids[0u8] as u16)
                | ((t[0u8] as u16) << 3u16)
                | ((ids[1u8] as u16) << 5u16)
                | ((t[1u8] as u16) << 8u16);
        }

        struct Row { text: [u8; 8], attr: [u8; 4] }
        static mut TVRAM: [Row; 4];
        pub fn set_attr(row: u8, v0: u8, v1: u8) {
            let r: &mut Row = &mut TVRAM[row];
            r.attr[0u8] = v0;
            r.attr[1u8] = v1;
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front compile");
    let (sdas, _, _) = compile_z80_sdasz80("repro142", &prog, CompileOptions::release())
        .expect("sdasz80 release compile");
    let fn_slice = |label: &str| -> &str {
        let needle = format!("\n{label}\n");
        let start = sdas
            .find(&needle)
            .unwrap_or_else(|| panic!("missing {label}:\n{sdas}"))
            + 1;
        let rest = &sdas[start + label.len()..];
        let end = rest
            .find("\n\n")
            .map(|p| start + label.len() + p)
            .unwrap_or(sdas.len());
        &sdas[start..end]
    };
    let via_ref_asm = fn_slice("via_ref:");
    assert!(
        !via_ref_asm.contains("add hl, de"),
        "via_ref must fold static ref & const indexes without runtime add hl, de:\n{via_ref_asm}"
    );
    assert!(
        via_ref_asm.contains("(__aun_ram + 4)") && via_ref_asm.contains("(__aun_ram + 8)"),
        "via_ref should load static elements directly:\n{via_ref_asm}"
    );
    let set_attr_asm = fn_slice("set_attr:");
    assert!(
        !set_attr_asm.contains("xor a\n        ld l, a"),
        "set_attr must fold r.attr[0u8] to displacement/walk without zero-index add:\n{set_attr_asm}"
    );
}

#[test]
fn issue143_bcd_from_int_shared_helper_and_snapshot_elision() {
    let src = r#"
        static mut SC: bcd<10> = 0;
        static mut PK: bcd<10> = 0;
        static mut PTS: u32 = 0u32;
        static mut D: u32 = 0u32;
        static mut Z: bool = false;
        pub fn add() { SC = SC + (PTS as bcd<10>); if SC > PK { PK = SC; } }
        pub fn drain() { D = 500u32 +% ((SC as u32) >> 12u32); SC = SC -| (D as bcd<10>); Z = SC == 0; }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front compile");
    let (sdas, _, _) = compile_z80_sdasz80("repro143", &prog, CompileOptions::release())
        .expect("sdasz80 release compile");
    assert_eq!(
        sdas.matches("call __aun_bcd_from_10_u32").count(),
        2,
        "both add and drain must call the shared __aun_bcd_from_10_u32 helper:\n{sdas}"
    );
    assert!(
        sdas.contains("__aun_bcd_from_10_u32:"),
        "shared __aun_bcd_from_10_u32 helper must be emitted once:\n{sdas}"
    );
    // Neither add() before __aun_bcd_from_10_u32 nor drain() before __aun_bcd_to_10_u32
    // should emit an ldir snapshot of SC.
    let add_pos = sdas.find("\nadd:\n").expect("add label");
    let add_call = sdas[add_pos..]
        .find("call __aun_bcd_from_10_u32")
        .expect("add call");
    assert!(
        !sdas[add_pos..add_pos + add_call].contains("ldir"),
        "add() must not snapshot SC with ldir before int->BCD conversion:\n{}",
        &sdas[add_pos..add_pos + add_call]
    );
    let drain_pos = sdas.find("\ndrain:\n").expect("drain label");
    let drain_to = sdas[drain_pos..]
        .find("call __aun_bcd_to_10_u32")
        .expect("drain bcd_to call");
    assert!(
        !sdas[drain_pos..drain_pos + drain_to].contains("ldir"),
        "drain() must not snapshot SC with ldir before BCD->u32 conversion:\n{}",
        &sdas[drain_pos..drain_pos + drain_to]
    );
}
