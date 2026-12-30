use super::*;
use crate::uchiguri::RamLayout;
use aun_ir::{IntType, IrGlobal, IrProgram, IrType};

fn dummy_global(
    name: &str,
    in_rom: bool,
    fixed_addr: Option<u32>,
    space: Option<&str>,
) -> IrGlobal {
    IrGlobal {
        name: name.into(),
        ty: IrType::Int(IntType::U8),
        mutable: !in_rom,
        in_rom,
        init: Vec::new(),
        fixed_addr,
        volatile: false,
        space: space.map(str::to_string),
        owner_state: None,
        zero_on_enter: false,
        is_extern: false,
        align: 1,
        is_pub: false,
        export_name: None,
        soa: false,
        owned_by_irq: None,
        export_asm_layout: None,
    }
}

#[test]
fn issue988_emit_vmir_keeps_fixed_space_and_high_globals_absolute() {
    let mut program = IrProgram::default();
    // g0: normal Uchiguri RAM global inside ram_base..ram_end (0x7010)
    program
        .globals
        .push(dummy_global("UCHI_G", false, None, None));
    // g1: fixed #[space(HighWorkRam)] global well above ram_end (0xEF00)
    program.globals.push(dummy_global(
        "HIGH_WORK_G",
        false,
        None,
        Some("HighWorkRam"),
    ));
    // g2: fixed-address MMIO global above ram_base + 0x8000 (0xF800 vs ram_base 0x7000)
    program
        .globals
        .push(dummy_global("HIGH_MMIO_G", false, Some(0xF800), None));
    // g3: ROM global
    program
        .globals
        .push(dummy_global("ROM_TBL", true, None, None));

    let mut vmir = VmirFunction::new(0, "test_fn", "test_fn");
    let v_a = vmir.new_vreg(RegClass::Acc8);
    let v_hl0 = vmir.new_vreg(RegClass::Hl16);
    let v_hl1 = vmir.new_vreg(RegClass::Hl16);
    let v_hl2 = vmir.new_vreg(RegClass::Hl16);
    vmir.allocated.insert(v_a, PhysLoc::Reg8(PhysReg8::A));
    vmir.allocated.insert(v_hl0, PhysLoc::Reg16(PhysReg16::HL));
    vmir.allocated.insert(v_hl1, PhysLoc::Reg16(PhysReg16::HL));
    vmir.allocated.insert(v_hl2, PhysLoc::Reg16(PhysReg16::HL));
    vmir.blocks.push(VmirBlock {
        id: VBlockId(0),
        label: None,
        insts: vec![
            VmirInst::LoadMem8 {
                dst: v_a,
                addr: SymExpr::SymOffset("__aun_vmir_g0".into(), 2),
            },
            VmirInst::LoadMem8 {
                dst: v_a,
                addr: SymExpr::SymOffset("__aun_vmir_g1".into(), 0x10),
            },
            VmirInst::Const16 {
                dst: v_hl0,
                val: SymExpr::Sym("__aun_vmir_g1".into()),
            },
            VmirInst::Const16 {
                dst: v_hl1,
                val: SymExpr::Sym("__aun_vmir_g2".into()),
            },
            VmirInst::Const16 {
                dst: v_hl2,
                val: SymExpr::SymOffset("__aun_vmir_g3".into(), 4),
            },
        ],
        term: VmirTerm::Ret {
            cond: None,
            vals: Vec::new(),
        },
    });

    let compiled = super::super::isel::VmirCompiledFn {
        vmir,
        slot_offsets: HashMap::new(),
        frame_bytes: 0,
        clobber_mask: crate::regalloc::RegMask(0),
    };
    let mut global_addrs = HashMap::new();
    global_addrs.insert(0, 0x7010);
    global_addrs.insert(1, 0xEF00);
    global_addrs.insert(2, 0xF800);
    let layout = RamLayout {
        ram_base: 0x7000,
        init_ram_end: 0x7000,
        overlay_base: 0x7020,
        ram_end: 0x7100,
        init_bytes: Vec::new(),
        global_addrs: std::sync::Arc::new(global_addrs),
        slot_addrs: HashMap::new(),
        fn_scratch_bases: HashMap::new(),
        fn_sb_scratch_ranges: HashMap::new(),
        fn_outer_ix_spill_addrs: HashMap::new(),
        fn_val_offsets: HashMap::new(),
        global_entries: Vec::new(),
        fn_frames: Vec::new(),
        machine_stage_addr: None,
        boundary_ram_regions: HashMap::new(),
    };

    let mut asm = LirEmission::new();
    emit_vmir_compiled_fn(&program, &compiled, &layout, &mut asm).expect("emit vmir");
    let text: String = asm
        .lines()
        .iter()
        .map(|l| l.render_zilog().into_owned())
        .collect::<Vec<_>>()
        .join("\n");
    // g0 (Uchiguri inside ram_base..ram_end): __aun_ram + 18 (0x7012 - 0x7000)
    assert!(
        text.contains("(__aun_ram + 18)"),
        "expected Uchiguri global relative to __aun_ram:\n{text}"
    );
    // g1 (HighWorkRam above ram_end) & g2 (fixed MMIO > ram_base + 0x8000): absolute addresses!
    assert!(
        text.contains("(0xEF10)") && text.contains("0xEF00") && text.contains("0xF800"),
        "expected fixed-space/MMIO globals as absolute addresses, never __aun_ram + delta:\n{text}"
    );
    assert!(
        !text.contains("__aun_ram + 32512") && !text.contains("__aun_ram - "),
        "must never emit __aun_ram offset for fixed-space or i16-wrapping globals:\n{text}"
    );
    // g3 (ROM): named symbol + offset
    assert!(
        text.contains("ROM_TBL + 4"),
        "expected ROM global as symbolic offset:\n{text}"
    );
}

#[test]
fn vmir_lower_inline_asm_expands_templates_annotations_and_keeps_ldir_fast_path() {
    let mut program = IrProgram::default();
    program
        .globals
        .push(dummy_global("ROM_TBL", true, None, None));

    let mut vmir = VmirFunction::new(0, "asm_test", "asm_test");
    let v_a = vmir.new_vreg(RegClass::Fixed8(PhysReg8::A));
    let v_hl = vmir.new_vreg(RegClass::Fixed16(PhysReg16::HL));
    let v_de = vmir.new_vreg(RegClass::Fixed16(PhysReg16::DE));
    let v_bc = vmir.new_vreg(RegClass::Fixed16(PhysReg16::BC));
    vmir.allocated.insert(v_a, PhysLoc::Reg8(PhysReg8::A));
    vmir.allocated.insert(v_hl, PhysLoc::Reg16(PhysReg16::HL));
    vmir.allocated.insert(v_de, PhysLoc::Reg16(PhysReg16::DE));
    vmir.allocated.insert(v_bc, PhysLoc::Reg16(PhysReg16::BC));

    vmir.blocks.push(VmirBlock {
        id: VBlockId(0),
        label: None,
        insts: vec![
            VmirInst::InlineAsm {
                template: "ldir".to_string(),
                uses: vec![
                    (v_hl, PhysLoc::Reg16(PhysReg16::HL)),
                    (v_de, PhysLoc::Reg16(PhysReg16::DE)),
                    (v_bc, PhysLoc::Reg16(PhysReg16::BC)),
                ],
                defs: Vec::new(),
                clobbers: RegMask::BC.union(RegMask::DE).union(RegMask::HL),
            },
            VmirInst::InlineAsm {
                template: "1$:\n    ld hl, @aun_sym(ROM_TBL)\n    im 2\n    djnz 1$".to_string(),
                uses: vec![(v_a, PhysLoc::Reg8(PhysReg8::A))],
                defs: vec![(v_hl, PhysLoc::Reg16(PhysReg16::HL))],
                clobbers: RegMask::B,
            },
            VmirInst::InlineAsm {
                template: "1$:\n    nop\n    jr 1$".to_string(),
                uses: Vec::new(),
                defs: Vec::new(),
                clobbers: RegMask::NONE,
            },
            VmirInst::InlineAsm {
                template: "di; nop".to_string(),
                uses: Vec::new(),
                defs: Vec::new(),
                clobbers: RegMask::NONE,
            },
        ],
        term: VmirTerm::Ret {
            cond: None,
            vals: Vec::new(),
        },
    });

    let mut asm = LirEmission::new();
    lower_vmir_to_lir_with_program(Some(&program), &vmir, &HashMap::new(), &mut asm)
        .expect("lower inline asm");

    // Built-in `ldir` emits bare LirInst::Ldir before the first AsmBegin.
    assert_eq!(asm.lines()[2].item, LirItem::Inst(LirInst::Ldir));
    assert!(!asm.lines()[2].inline_asm);

    let text = asm.into_text();
    assert!(
        text.contains("; @aun:asm_begin @uses=a @clobbers=h,l,b\n__aun_asm_asm_test_0_L1:\n    ld hl, ROM_TBL\n    im 2\n    djnz __aun_asm_asm_test_0_L1\n; @aun:asm_end"),
        "unexpected expanded multi-line inline asm:\n{text}"
    );
    assert!(
        text.contains("__aun_asm_asm_test_1_L1:\n    nop\n    jr __aun_asm_asm_test_1_L1"),
        "expected unique uid=1 label mangling:\n{text}"
    );
    assert!(
        text.contains("; @aun:asm_begin @uses=- @clobbers=-\n    di\n    nop\n; @aun:asm_end"),
        "expected single-line semicolon-split inline asm:\n{text}"
    );
}

#[test]
fn vmir_lower_call_ind_validates_hl_and_iy_targets() {
    let mut vmir = VmirFunction::new(0, "ind_ok", "ind_ok");
    let v_hl = vmir.new_vreg(RegClass::Fixed16(PhysReg16::HL));
    let v_iy = vmir.new_vreg(RegClass::Fixed16(PhysReg16::IY));
    let v_de = vmir.new_vreg(RegClass::Fixed16(PhysReg16::DE));
    vmir.allocated.insert(v_hl, PhysLoc::Reg16(PhysReg16::HL));
    vmir.allocated.insert(v_iy, PhysLoc::Reg16(PhysReg16::IY));
    vmir.allocated.insert(v_de, PhysLoc::Reg16(PhysReg16::DE));
    vmir.blocks.push(VmirBlock {
        id: VBlockId(0),
        label: None,
        insts: vec![
            VmirInst::CallInd {
                target: v_hl,
                helper: "__aun_jp_hl".to_string(),
                args: Vec::new(),
                rets: Vec::new(),
                clobbers: RegMask::MAIN_CALLER_SAVED,
            },
            VmirInst::CallInd {
                target: v_iy,
                helper: "__aun_jp_iy_sig0".to_string(),
                args: Vec::new(),
                rets: Vec::new(),
                clobbers: RegMask::MAIN_CALLER_SAVED,
            },
        ],
        term: VmirTerm::Ret {
            cond: None,
            vals: Vec::new(),
        },
    });
    let mut asm = LirEmission::new();
    lower_vmir_to_lir(&vmir, &HashMap::new(), &mut asm).expect("CallInd HL and IY");
    let text = asm.into_text();
    assert!(text.contains("call __aun_jp_hl"), "{text}");
    assert!(text.contains("call __aun_jp_iy_sig0"), "{text}");

    vmir.blocks[0].insts = vec![VmirInst::CallInd {
        target: v_de,
        helper: "__aun_jp_hl".to_string(),
        args: Vec::new(),
        rets: Vec::new(),
        clobbers: RegMask::MAIN_CALLER_SAVED,
    }];
    let err = lower_vmir_to_lir(&vmir, &HashMap::new(), &mut LirEmission::new())
        .expect_err("must reject DE for __aun_jp_hl");
    assert!(err.contains("requires target in HL"), "{err}");

    vmir.blocks[0].insts = vec![VmirInst::CallInd {
        target: v_hl,
        helper: "__aun_jp_iy".to_string(),
        args: Vec::new(),
        rets: Vec::new(),
        clobbers: RegMask::MAIN_CALLER_SAVED,
    }];
    let err = lower_vmir_to_lir(&vmir, &HashMap::new(), &mut LirEmission::new())
        .expect_err("must reject HL for __aun_jp_iy");
    assert!(err.contains("requires target in IY"), "{err}");
}

#[test]
fn interprocedural_must_preserve_iy_drops_only_when_provably_unobserved() {
    let src = r#"
        static mut BUF: [u8; 8] = [0u8; 8];
        #[inline(never)] fn private_leaf() { BUF[0u8] = 1u8; }
        #[inline(never)] fn live_caller_leaf() { BUF[1u8] = 2u8; }
        #[inline(never)] pub fn exported_leaf() { BUF[2u8] = 3u8; }
        #[inline(never)] fn indirect_leaf() { BUF[3u8] = 4u8; }
        #[inline(never)] fn call_with_live_u16(p: u16) -> u16 {
            live_caller_leaf();
            p +% 1u16
        }
        fn main() -> u8 {
            private_leaf();
            let _fp: fn() = indirect_leaf;
            let _ = call_with_live_u16(10u16);
            exported_leaf();
            0u8
        }
    "#;
    let mut prog = aun_front::compile_str(0, src).expect("front");
    // Mark `main` private (`#[entry]`-style bare-metal root) to test non-pub call chain.
    if let Some(m) = prog.functions.iter_mut().find(|f| f.name == "main") {
        m.is_pub = false;
    }
    let fid = |name: &str| prog.functions.iter().find(|f| f.name == name).unwrap().id;
    assert!(!fn_must_preserve_iy(&prog, fid("main")));
    assert!(!fn_must_preserve_iy(&prog, fid("private_leaf")));
    assert!(fn_must_preserve_iy(&prog, fid("live_caller_leaf")));
    assert!(fn_must_preserve_iy(&prog, fid("exported_leaf")));
    assert!(fn_must_preserve_iy(&prog, fid("indirect_leaf")));

    // Verify lower_vmir_to_lir_with_program drops push/pop iy for private_leaf,
    // while keeping them for exported_leaf and live_caller_leaf.
    let lower_save_iy = |name: &str| -> String {
        let mut vmir = VmirFunction::new(fid(name), name, name);
        vmir.save_iy = true;
        let v_iy = vmir.new_vreg(RegClass::Fixed16(PhysReg16::IY));
        vmir.allocated.insert(v_iy, PhysLoc::Reg16(PhysReg16::IY));
        vmir.blocks.push(VmirBlock {
            id: VBlockId(0),
            label: None,
            insts: vec![VmirInst::Const16 {
                dst: v_iy,
                val: SymExpr::Addr(0x1234),
            }],
            term: VmirTerm::Ret {
                cond: None,
                vals: Vec::new(),
            },
        });
        let mut asm = LirEmission::new();
        lower_vmir_to_lir_with_program(Some(&prog), &vmir, &HashMap::new(), &mut asm)
            .expect("lower ok");
        asm.into_text()
    };
    let priv_asm = lower_save_iy("private_leaf");
    assert!(
        !priv_asm.contains("push iy") && !priv_asm.contains("pop iy"),
        "{priv_asm}"
    );
    let exp_asm = lower_save_iy("exported_leaf");
    assert!(
        exp_asm.contains("push iy") && exp_asm.contains("pop iy"),
        "{exp_asm}"
    );
    let live_asm = lower_save_iy("live_caller_leaf");
    assert!(
        live_asm.contains("push iy") && live_asm.contains("pop iy"),
        "{live_asm}"
    );
}
