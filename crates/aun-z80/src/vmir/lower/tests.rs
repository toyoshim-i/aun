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

#[test]
fn ptr16_load_and_store_ind16_ix_and_hl_live_dead() {
    // 1. IX base at disp==0 allows HL src and emits zero inc/dec.
    let mut v_ix = VmirFunction::new(0, "ind16_ix", "ind16_ix");
    let p_ix = v_ix.new_vreg(RegClass::Index16);
    let val_de = v_ix.new_vreg(RegClass::Gpr16);
    let val_hl = v_ix.new_vreg(RegClass::Gpr16);
    v_ix.allocated.insert(p_ix, PhysLoc::Reg16(PhysReg16::IX));
    v_ix.allocated.insert(val_de, PhysLoc::Reg16(PhysReg16::DE));
    v_ix.allocated.insert(val_hl, PhysLoc::Reg16(PhysReg16::HL));
    v_ix.entry_params
        .push((p_ix, PhysLoc::Reg16(PhysReg16::IX)));
    v_ix.entry_params
        .push((val_hl, PhysLoc::Reg16(PhysReg16::HL)));
    v_ix.blocks.push(VmirBlock {
        id: VBlockId(0),
        label: None,
        insts: vec![
            VmirInst::LoadInd16 {
                dst: val_de,
                base: p_ix,
                disp: 0,
            },
            VmirInst::StoreInd16 {
                base: p_ix,
                disp: 0,
                src: val_hl,
            },
        ],
        term: VmirTerm::Ret {
            cond: None,
            vals: vec![(val_de, PhysLoc::Reg16(PhysReg16::DE))],
        },
    });
    let mut asm = LirEmission::new();
    lower_vmir_to_lir(&v_ix, &HashMap::new(), &mut asm).expect("IX disp==0 ok");
    let text = asm.into_text();
    assert!(
        text.contains("ld e, (ix + 0)")
            && text.contains("ld d, (ix + 1)")
            && text.contains("ld (ix + 0), l")
            && text.contains("ld (ix + 1), h"),
        "{text}"
    );
    assert!(!text.contains("inc ") && !text.contains("dec "), "{text}");

    // 2. HL base live-after restores HL with `dec hl`, while dead-after omits `dec hl`.
    let mut v_hl = VmirFunction::new(1, "ind16_hl", "ind16_hl");
    let p_hl = v_hl.new_vreg(RegClass::Ptr16);
    let loaded = v_hl.new_vreg(RegClass::Gpr16);
    let src_bc = v_hl.new_vreg(RegClass::BcDe16);
    v_hl.allocated.insert(p_hl, PhysLoc::Reg16(PhysReg16::HL));
    v_hl.allocated.insert(loaded, PhysLoc::Reg16(PhysReg16::DE));
    v_hl.allocated.insert(src_bc, PhysLoc::Reg16(PhysReg16::BC));
    v_hl.entry_params
        .push((p_hl, PhysLoc::Reg16(PhysReg16::HL)));
    v_hl.entry_params
        .push((src_bc, PhysLoc::Reg16(PhysReg16::BC)));
    v_hl.blocks.push(VmirBlock {
        id: VBlockId(0),
        label: None,
        insts: vec![
            // `p_hl` is live after LoadInd16 -> MUST emit `dec hl`.
            VmirInst::LoadInd16 {
                dst: loaded,
                base: p_hl,
                disp: 0,
            },
            // `p_hl` is dead after StoreInd16 -> MUST omit `dec hl`.
            VmirInst::StoreInd16 {
                base: p_hl,
                disp: 0,
                src: src_bc,
            },
        ],
        term: VmirTerm::Ret {
            cond: None,
            vals: vec![(loaded, PhysLoc::Reg16(PhysReg16::DE))],
        },
    });
    let mut asm = LirEmission::new();
    lower_vmir_to_lir(&v_hl, &HashMap::new(), &mut asm).expect("HL disp==0 ok");
    let text = asm.into_text();
    assert!(
        text.contains("ld e, (hl)\n    inc hl\n    ld d, (hl)\n    dec hl"),
        "expected dec hl when base live-after:\n{text}"
    );
    assert!(
        text.contains("ld (hl), c\n    inc hl\n    ld (hl), b\n    ret"),
        "expected no dec hl when base dead-after:\n{text}"
    );

    // 3. Verifier rejects HL with disp != 0 and HL StoreInd16 with src == HL.
    v_hl.blocks[0].insts = vec![VmirInst::LoadInd16 {
        dst: loaded,
        base: p_hl,
        disp: 2,
    }];
    let err = verify::verify_vmir(&v_hl, true).expect_err("reject HL disp!=0");
    assert!(err.iter().any(|e| e.contains("non-zero disp")), "{err:?}");

    v_hl.blocks[0].insts = vec![VmirInst::StoreInd16 {
        base: p_hl,
        disp: 0,
        src: p_hl,
    }];
    let err = verify::verify_vmir(&v_hl, true).expect_err("reject HL StoreInd16 src==base");
    assert!(err.iter().any(|e| e.contains("same pair")), "{err:?}");
}

#[test]
fn ptr16_load_ind16_hl_self_load_uses_dead_a_or_preserves_live_a() {
    // Case A: A is dead and in clobber_mask -> emits 4B `ld a, (hl); inc hl; ld h, (hl); ld l, a`.
    let make_self_load = |keep_a_live: bool, clobber_mask: RegMask| -> String {
        let mut f = VmirFunction::new(0, "self_load", "self_load");
        f.clobber_mask = clobber_mask;
        f.bank_switched = true;
        let p = f.new_vreg(RegClass::Ptr16);
        let out = f.new_vreg(RegClass::Gpr16);
        let a_v = f.new_vreg(RegClass::Acc8);
        f.allocated.insert(p, PhysLoc::Reg16(PhysReg16::HL));
        f.allocated.insert(out, PhysLoc::Reg16(PhysReg16::HL));
        f.allocated.insert(a_v, PhysLoc::Reg8(PhysReg8::A));
        f.entry_params.push((p, PhysLoc::Reg16(PhysReg16::HL)));
        if keep_a_live {
            f.entry_params.push((a_v, PhysLoc::Reg8(PhysReg8::A)));
        }
        let mut ret_vals = vec![(out, PhysLoc::Reg16(PhysReg16::HL))];
        if keep_a_live {
            ret_vals.push((a_v, PhysLoc::Reg8(PhysReg8::A)));
        }
        f.blocks.push(VmirBlock {
            id: VBlockId(0),
            label: None,
            insts: vec![VmirInst::LoadInd16 {
                dst: out,
                base: p,
                disp: 0,
            }],
            term: VmirTerm::Ret {
                cond: None,
                vals: ret_vals,
            },
        });
        let mut asm = LirEmission::new();
        lower_vmir_to_lir(&f, &HashMap::new(), &mut asm).expect("lower self_load");
        asm.into_text()
    };

    let dead_a = make_self_load(false, RegMask::A.union(RegMask::HL));
    assert!(
        dead_a.contains("ld a, (hl)\n    inc hl\n    ld h, (hl)\n    ld l, a"),
        "{dead_a}"
    );
    assert!(
        !dead_a.contains("push af") && !dead_a.contains("dec hl"),
        "{dead_a}"
    );

    // Case B: A is live across self-load (and no other clobbered GPR) -> wraps `push af`/`pop af`.
    let live_a = make_self_load(true, RegMask::A.union(RegMask::HL));
    assert!(
        live_a.contains(
            "push af\n    ld a, (hl)\n    inc hl\n    ld h, (hl)\n    ld l, a\n    pop af"
        ),
        "{live_a}"
    );

    // Case C: A is dead locally, but NOT in clobber_mask (IPRA-preserved) -> wraps `push af`/`pop af`.
    let ipra_keep_a = make_self_load(false, RegMask::HL);
    assert!(
        ipra_keep_a.contains(
            "push af\n    ld a, (hl)\n    inc hl\n    ld h, (hl)\n    ld l, a\n    pop af"
        ),
        "{ipra_keep_a}"
    );
}

#[test]
fn normalize_disp0_ind16_allows_ptr16_and_decouples_store_self_or_hl_src() {
    let mut f = VmirFunction::new(0, "norm_ind16", "norm_ind16");
    let p = f.new_vreg(RegClass::Any16);
    let loaded = f.new_vreg(RegClass::Any16);
    f.entry_params.push((p, PhysLoc::Reg16(PhysReg16::HL)));
    f.blocks.push(VmirBlock {
        id: VBlockId(0),
        label: None,
        insts: vec![
            VmirInst::LoadInd16 {
                dst: loaded,
                base: p,
                disp: 0,
            },
            // Storing `p` into `*(p)` must decouple `src` into `BcDe16` so base and src never collide in HL.
            VmirInst::StoreInd16 {
                base: p,
                disp: 0,
                src: p,
            },
        ],
        term: VmirTerm::Ret {
            cond: None,
            vals: vec![(loaded, PhysLoc::Reg16(PhysReg16::HL))],
        },
    });
    let cfg = crate::vmir::regalloc::RegAllocConfig::main_only(true, false);
    crate::vmir::shadow_bank::allocate_and_switch(&mut f, &cfg).expect("regalloc disp==0 ind16");
    let mut asm = LirEmission::new();
    lower_vmir_to_lir(&f, &HashMap::new(), &mut asm).expect("lower disp==0 ind16");
    let text = asm.into_text();
    assert!(text.contains("ret ; @live="), "{text}");
}

#[test]
fn ret_live_annotations_match_return_vals_and_ipra_preserved_regs() {
    let lower_ret = |ret_loc: Option<PhysLoc>, clobbers: RegMask| -> (Option<Vec<Reg8>>, String) {
        let mut f = VmirFunction::new(0, "ret_annot", "ret_annot");
        f.bank_switched = true;
        f.clobber_mask = clobbers;
        let mut vals = Vec::new();
        if let Some(loc) = ret_loc {
            let v = match loc {
                PhysLoc::Reg8(r) => f.new_vreg(RegClass::Fixed8(r)),
                PhysLoc::Reg16(r) => f.new_vreg(RegClass::Fixed16(r)),
                PhysLoc::Frame(_) => unreachable!(),
            };
            f.allocated.insert(v, loc);
            f.entry_params.push((v, loc));
            vals.push((v, loc));
        }
        f.blocks.push(VmirBlock {
            id: VBlockId(0),
            label: None,
            insts: Vec::new(),
            term: VmirTerm::Ret { cond: None, vals },
        });
        let mut asm = LirEmission::new();
        lower_vmir_to_lir(&f, &HashMap::new(), &mut asm).expect("lower ret");
        let live = asm.lines().last().unwrap().annotations.live.clone();
        (live, asm.into_text())
    };

    let (live_void, text_void) = lower_ret(None, RegMask::MAIN_CALLER_SAVED);
    assert_eq!(live_void, Some(Vec::new()));
    assert!(text_void.contains("ret ; @live=-"), "{text_void}");

    let (live_a, text_a) = lower_ret(Some(PhysLoc::Reg8(PhysReg8::A)), RegMask::MAIN_CALLER_SAVED);
    assert_eq!(live_a, Some(vec![Reg8::A]));
    assert!(text_a.contains("ret ; @live=a"), "{text_a}");

    let (live_hl, text_hl) = lower_ret(
        Some(PhysLoc::Reg16(PhysReg16::HL)),
        RegMask::MAIN_CALLER_SAVED,
    );
    assert_eq!(live_hl, Some(vec![Reg8::H, Reg8::L]));
    assert!(text_hl.contains("ret ; @live=h,l"), "{text_hl}");

    // Partial clobber mask (only A|L clobbered) must keep IPRA-preserved B,C,D,E,H in @live=.
    let (live_ipra, text_ipra) = lower_ret(
        Some(PhysLoc::Reg8(PhysReg8::A)),
        RegMask::A.union(RegMask::L),
    );
    assert_eq!(
        live_ipra,
        Some(vec![Reg8::A, Reg8::B, Reg8::C, Reg8::D, Reg8::E, Reg8::H])
    );
    assert!(text_ipra.contains("ret ; @live=a,b,c,d,e,h"), "{text_ipra}");
}

#[test]
fn loop_aware_emit_order_keeps_loop_body_contiguous_and_sinks_traps() {
    let mut f = VmirFunction::new(0, "loop_order", "loop_order");
    // bb0 -> bb1 (loop header)
    // bb1 -> CondJump { then_bb: bb2 (in-loop body), else_bb: bb4 (loop exit, depth 0) }
    // bb2 -> CondJump { then_bb: bb5 (trap Unreachable, depth 0), else_bb: bb3 (in-loop latch) }
    // bb3 -> Jump(bb1)
    // bb4 -> Ret
    // bb5 -> Unreachable
    f.blocks = vec![
        VmirBlock {
            id: VBlockId(0),
            label: None,
            insts: Vec::new(),
            term: VmirTerm::Jump(VBlockId(1)),
        },
        VmirBlock {
            id: VBlockId(1),
            label: None,
            insts: Vec::new(),
            term: VmirTerm::CondJump {
                cond: Cond::NZ,
                then_bb: VBlockId(2),
                else_bb: VBlockId(4),
            },
        },
        VmirBlock {
            id: VBlockId(2),
            label: None,
            insts: Vec::new(),
            term: VmirTerm::CondJump {
                cond: Cond::C,
                then_bb: VBlockId(5),
                else_bb: VBlockId(3),
            },
        },
        VmirBlock {
            id: VBlockId(3),
            label: None,
            insts: Vec::new(),
            term: VmirTerm::Jump(VBlockId(1)),
        },
        VmirBlock {
            id: VBlockId(4),
            label: None,
            insts: Vec::new(),
            term: VmirTerm::Ret {
                cond: None,
                vals: Vec::new(),
            },
        },
        VmirBlock {
            id: VBlockId(5),
            label: None,
            insts: Vec::new(),
            term: VmirTerm::Unreachable,
        },
    ];
    let vcfg = VmirCfg::build(&f);
    let order = compute_vmir_emit_order(&f, &vcfg);
    // Entry -> header -> in-loop body -> in-loop latch BEFORE exit (4), with trap (5) last!
    assert_eq!(order, vec![0, 1, 2, 3, 4, 5]);
}

#[test]
fn const8_zero_to_a_lowers_to_xor_a_only_when_flags_dead() {
    // 1. Dead flags before `ret` -> `xor a`.
    let mut f_dead = VmirFunction::new(0, "zero_dead", "zero_dead");
    let a = f_dead.new_vreg(RegClass::Acc8);
    f_dead.allocated.insert(a, PhysLoc::Reg8(PhysReg8::A));
    f_dead.blocks.push(VmirBlock {
        id: VBlockId(0),
        label: None,
        insts: vec![VmirInst::Const8 { dst: a, val: 0 }],
        term: VmirTerm::Ret {
            cond: None,
            vals: vec![(a, PhysLoc::Reg8(PhysReg8::A))],
        },
    });
    let mut asm = LirEmission::new();
    lower_vmir_to_lir(&f_dead, &HashMap::new(), &mut asm).expect("lower xor a");
    let text = asm.into_text();
    assert!(text.contains("xor a"), "{text}");
    assert!(!text.contains("ld a, 0"), "{text}");

    // 2. Live carry consumed by `adc a, 0` -> MUST emit `ld a, 0x00` to preserve C flag.
    let mut f_live = VmirFunction::new(1, "zero_live_c", "zero_live_c");
    let a0 = f_live.new_vreg(RegClass::Acc8);
    let a1 = f_live.new_vreg(RegClass::Acc8);
    f_live.allocated.insert(a0, PhysLoc::Reg8(PhysReg8::A));
    f_live.allocated.insert(a1, PhysLoc::Reg8(PhysReg8::A));
    f_live.blocks.push(VmirBlock {
        id: VBlockId(0),
        label: None,
        insts: vec![
            VmirInst::Const8 { dst: a0, val: 0 },
            VmirInst::Alu8 {
                op: AluOp8::Adc,
                dst: Some(a1),
                lhs: a0,
                rhs: VOp8::Imm(0),
            },
        ],
        term: VmirTerm::Ret {
            cond: None,
            vals: vec![(a1, PhysLoc::Reg8(PhysReg8::A))],
        },
    });
    let mut asm = LirEmission::new();
    lower_vmir_to_lir(&f_live, &HashMap::new(), &mut asm).expect("lower ld a, 0");
    let text = asm.into_text();
    assert!(
        text.contains("ld a, 0x00") || text.contains("ld a, 0"),
        "{text}"
    );
    assert!(!text.contains("xor a"), "{text}");
}

#[test]
fn isel_non_escaping_addr_local_const16_store_ind_and_lazy_mem_param() {
    let src = r#"
        struct Pair {
            a: u16,
            b: u16,
        }
        #[inline(never)]
        pub fn update_pair(p: &mut Pair, flag: u8, bonus: u8) -> u8 {
            if flag == 0u8 {
                return 0u8;
            }
            p.b = 0x1234u16;
            bonus
        }
        fn main() -> u8 {
            let mut pr = Pair { a: 1u16, b: 2u16 };
            update_pair(&mut pr, 1u8, 7u8)
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front");
    let analysis = crate::analysis::ProgramAnalysis::analyze_with_options(
        &prog,
        &crate::CompileOptions::release(),
    );
    let func = prog
        .functions
        .iter()
        .find(|f| f.name == "update_pair")
        .expect("update_pair");
    let fa = &analysis.fns[func.id as usize];
    let cfg = crate::vmir::regalloc::RegAllocConfig::main_only(true, false);
    let (compiled, _, _) = crate::vmir::isel::compile_mir_fn_via_vmir(
        &prog,
        func,
        fa,
        &analysis.fns,
        &analysis.fn_clobbers,
        &cfg,
        false,
        false,
    )
    .expect("compile ok")
    .expect("vmir lowered");

    // 1. `&mut Pair` param `p` must NOT be pinned to a RAM frame slot (non-escaping AddrLocal).
    assert!(
        !compiled
            .vmir
            .frame_slots
            .iter()
            .any(|s| s.kind == FrameSlotKind::Local(0) && s.addr_taken),
        "param `p` should not be pinned addr_taken: {:?}",
        compiled.vmir.frame_slots
    );

    // 2. `p.b = 0x1234u16` on IndexedPtr emits two immediate StoreInd8 ops (no StoreInd16).
    let has_imm_lo = compiled.vmir.blocks.iter().any(|bb| {
        bb.insts.iter().any(|i| {
            matches!(
                i,
                VmirInst::StoreInd8 {
                    disp: 2,
                    src: VOp8::Imm(0x34),
                    ..
                }
            )
        })
    });
    let has_imm_hi = compiled.vmir.blocks.iter().any(|bb| {
        bb.insts.iter().any(|i| {
            matches!(
                i,
                VmirInst::StoreInd8 {
                    disp: 3,
                    src: VOp8::Imm(0x12),
                    ..
                }
            )
        })
    });
    assert!(
        has_imm_lo && has_imm_hi,
        "expected immediate StoreInd8 byte pair for p.b = 0x1234:\n{:?}",
        compiled.vmir.blocks
    );

    // 3. Immutable memory-passed param `bonus` (slot 2) is NOT eagerly loaded in bb0 before `if flag == 0`.
    let bb0_loads_bonus = compiled.vmir.blocks[0].insts.iter().any(|i| {
        matches!(
            i,
            VmirInst::LoadFrame8 { slot, .. }
                if compiled.vmir.frame_slots[slot.0 as usize].kind == FrameSlotKind::Local(2)
        )
    });
    assert!(
        !bb0_loads_bonus,
        "bonus should be lazy-loaded after early-return check, not in bb0:\n{:?}",
        compiled.vmir.blocks[0].insts
    );
}

#[test]
fn phys_liveness_omits_dead_dec_hl_and_emit_order_inlines_if_body() {
    // 1. After `eliminate_redundant_moves` deletes a same-register `Mov16`, an orphaned `v_alias`
    //    allocated to `HL` used in `bb1` must NOT poison `LoadInd16` in `bb0` into emitting a
    //    dead `dec hl` when `bb0` overwrites `HL` immediately afterwards.
    let mut f = VmirFunction::new(201, "phys_live", "phys_live");
    let ptr = f.new_vreg(RegClass::Hl16);
    let val = f.new_vreg(RegClass::Gpr16);
    let dead_alias = f.new_vreg(RegClass::Hl16); // simulates deleted same-reg Mov16 dst
    let next_hl = f.new_vreg(RegClass::Hl16);
    let acc0 = f.new_vreg(RegClass::Acc8);
    let shift_lo = f.new_vreg(RegClass::Gpr8);
    f.allocated.insert(ptr, PhysLoc::Reg16(PhysReg16::HL));
    f.allocated.insert(val, PhysLoc::Reg16(PhysReg16::DE));
    f.allocated
        .insert(dead_alias, PhysLoc::Reg16(PhysReg16::HL));
    f.allocated.insert(next_hl, PhysLoc::Reg16(PhysReg16::HL));
    f.allocated.insert(acc0, PhysLoc::Reg8(PhysReg8::A));
    f.allocated.insert(shift_lo, PhysLoc::Reg8(PhysReg8::C));
    f.blocks = vec![
        VmirBlock {
            id: VBlockId(0),
            label: None,
            insts: vec![
                VmirInst::Const16 {
                    dst: ptr,
                    val: SymExpr::Addr(0xC000),
                },
                VmirInst::LoadInd16 {
                    dst: val,
                    base: ptr,
                    disp: 0,
                },
                // Overwrites HL immediately; also verifies `Const8(A, 0)` -> `xor a` across Add16; Rla; Sla.
                VmirInst::Const16 {
                    dst: next_hl,
                    val: SymExpr::Addr(0xC010),
                },
                VmirInst::Const8 { dst: acc0, val: 0 },
                VmirInst::Add16 {
                    dst: next_hl,
                    lhs: next_hl,
                    rhs: next_hl,
                },
                VmirInst::Rla {
                    dst: acc0,
                    src: acc0,
                },
                VmirInst::Shift8 {
                    op: ShiftOp::Sla,
                    dst: shift_lo,
                    src: shift_lo,
                },
            ],
            term: VmirTerm::Jump(VBlockId(1)),
        },
        VmirBlock {
            id: VBlockId(1),
            label: None,
            insts: vec![],
            term: VmirTerm::Ret {
                cond: None,
                vals: vec![(dead_alias, PhysLoc::Reg16(PhysReg16::HL))],
            },
        },
    ];
    let mut asm = LirEmission::new();
    lower_vmir_to_lir(&f, &HashMap::new(), &mut asm).expect("lower");
    let text = asm.into_text();
    assert!(
        !text.contains("dec hl"),
        "dead HL across LoadInd16 must not emit dec hl even with orphaned same-reg alias:\n{text}"
    );
    assert!(
        text.contains("xor a"),
        "Const8(A, 0) before Add16; Rla; Sla must lower to xor a:\n{text}"
    );

    // 2. Single-arm `if (cond) { body } merge`: `compute_vmir_emit_order` must place `body`
    //    (forward in-degree 1 -> 0 after entry) before `merge` (in-degree 2 -> 1).
    let mut g = VmirFunction::new(202, "if_order", "if_order");
    let a = g.new_vreg(RegClass::Acc8);
    g.blocks = vec![
        VmirBlock {
            id: VBlockId(0),
            label: None,
            insts: vec![],
            term: VmirTerm::CondJump {
                cond: Cond::NZ,
                then_bb: VBlockId(1),
                else_bb: VBlockId(2),
            },
        },
        VmirBlock {
            id: VBlockId(1),
            label: None,
            insts: vec![VmirInst::Const8 { dst: a, val: 1 }],
            term: VmirTerm::Jump(VBlockId(2)),
        },
        VmirBlock {
            id: VBlockId(2),
            label: None,
            insts: vec![],
            term: VmirTerm::Ret {
                cond: None,
                vals: vec![],
            },
        },
    ];
    let vcfg = VmirCfg::build(&g);
    let order = compute_vmir_emit_order(&g, &vcfg);
    assert_eq!(
        order,
        vec![0, 1, 2],
        "single-arm if body must precede merge"
    );
}
