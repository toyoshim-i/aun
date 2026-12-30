use super::*;

#[test]
fn main_only_gate_enforces_strict_pareto_dominance() {
    let legacy = FnLirCost {
        bytes: 100,
        weighted_tstates: 1000,
        frame_bytes: 4,
        shadow_switches: 0,
    };
    let tie = FnLirCost {
        bytes: 100,
        weighted_tstates: 1000,
        frame_bytes: 0,
        shadow_switches: 0,
    };
    assert!(!should_adopt_vmir_main_only(legacy, tie, OptGoal::Size));
    assert!(!should_adopt_vmir_main_only(legacy, tie, OptGoal::Speed));

    // Faster but larger: rejected in BOTH modes (strict Pareto, zero bloat).
    let faster_larger = FnLirCost {
        bytes: 101,
        weighted_tstates: 600,
        frame_bytes: 0,
        shadow_switches: 0,
    };
    assert!(!should_adopt_vmir_main_only(
        legacy,
        faster_larger,
        OptGoal::Size
    ));
    assert!(!should_adopt_vmir_main_only(
        legacy,
        faster_larger,
        OptGoal::Speed
    ));

    // Smaller but slower: rejected in BOTH modes (zero loop speed regression).
    let smaller_slower = FnLirCost {
        bytes: 90,
        weighted_tstates: 1001,
        frame_bytes: 0,
        shadow_switches: 0,
    };
    assert!(!should_adopt_vmir_main_only(
        legacy,
        smaller_slower,
        OptGoal::Size
    ));
    assert!(!should_adopt_vmir_main_only(
        legacy,
        smaller_slower,
        OptGoal::Speed
    ));

    // Equal bytes, strictly faster: accepted in Speed, rejected in Size.
    let same_bytes_faster = FnLirCost {
        bytes: 100,
        weighted_tstates: 950,
        frame_bytes: 0,
        shadow_switches: 0,
    };
    assert!(!should_adopt_vmir_main_only(
        legacy,
        same_bytes_faster,
        OptGoal::Size
    ));
    assert!(should_adopt_vmir_main_only(
        legacy,
        same_bytes_faster,
        OptGoal::Speed
    ));

    // Strictly smaller, equal or faster T-states: accepted in BOTH modes.
    let smaller_same_ts = FnLirCost {
        bytes: 98,
        weighted_tstates: 1000,
        frame_bytes: 0,
        shadow_switches: 0,
    };
    assert!(should_adopt_vmir_main_only(
        legacy,
        smaller_same_ts,
        OptGoal::Size
    ));
    assert!(should_adopt_vmir_main_only(
        legacy,
        smaller_same_ts,
        OptGoal::Speed
    ));
}

#[test]
fn size_goal_never_permits_code_bloat_under_any_scope() {
    let legacy = FnLirCost {
        bytes: 100,
        weighted_tstates: 2000,
        frame_bytes: 8,
        shadow_switches: 0,
    };
    let bloated = FnLirCost {
        bytes: 101,
        weighted_tstates: 1200,
        frame_bytes: 0,
        shadow_switches: 2,
    };
    for scope in [
        ShadowOptIn::Default,
        ShadowOptIn::Target,
        ShadowOptIn::Function,
    ] {
        assert!(!should_adopt_vmir(legacy, bloated, OptGoal::Size, scope));
    }
    let smaller = FnLirCost {
        bytes: 98,
        weighted_tstates: 1950,
        frame_bytes: 4,
        shadow_switches: 2,
    };
    assert!(should_adopt_vmir(
        legacy,
        smaller,
        OptGoal::Size,
        ShadowOptIn::Default
    ));
    let slow_tiny_save = FnLirCost {
        bytes: 98,
        weighted_tstates: 3500,
        frame_bytes: 4,
        shadow_switches: 2,
    };
    assert!(!should_adopt_vmir(
        legacy,
        slow_tiny_save,
        OptGoal::Size,
        ShadowOptIn::Default
    ));
    // #995: scattered `exx`/`ex af, af'` switches fragment cross-function outlining under
    // OptGoal::Size, so tiny local byte savings must be rejected while large wins pass.
    let fragmented_tiny_save = FnLirCost {
        bytes: 96,
        weighted_tstates: 1800,
        frame_bytes: 0,
        shadow_switches: 16,
    };
    assert!(!should_adopt_vmir(
        legacy,
        fragmented_tiny_save,
        OptGoal::Size,
        ShadowOptIn::Default
    ));
    let genuine_large_save = FnLirCost {
        bytes: 86,
        weighted_tstates: 1800,
        frame_bytes: 0,
        shadow_switches: 16,
    };
    assert!(should_adopt_vmir(
        legacy,
        genuine_large_save,
        OptGoal::Size,
        ShadowOptIn::Default
    ));
}

#[test]
fn speed_goal_rejects_bloated_target_allow_regs_and_accepts_real_loop_wins() {
    // Case A (#990): sp_xor8_fast-like bloat (+77B) must be rejected even under Target scope.
    let legacy_a = FnLirCost {
        bytes: 104,
        weighted_tstates: 1200,
        frame_bytes: 4,
        shadow_switches: 0,
    };
    let vmir_a = FnLirCost {
        bytes: 181,
        weighted_tstates: 1150,
        frame_bytes: 0,
        shadow_switches: 36,
    };
    assert!(!should_adopt_vmir(
        legacy_a,
        vmir_a,
        OptGoal::Speed,
        ShadowOptIn::Target
    ));
    assert!(!should_adopt_vmir(
        legacy_a,
        vmir_a,
        OptGoal::Speed,
        ShadowOptIn::Function
    ));

    // Hot loop win: +4B for 35% fewer loop T-states is accepted under Default and Target.
    let legacy_hot = FnLirCost {
        bytes: 80,
        weighted_tstates: 2000,
        frame_bytes: 6,
        shadow_switches: 0,
    };
    let vmir_hot = FnLirCost {
        bytes: 84,
        weighted_tstates: 1300,
        frame_bytes: 0,
        shadow_switches: 2,
    };
    assert!(should_adopt_vmir(
        legacy_hot,
        vmir_hot,
        OptGoal::Speed,
        ShadowOptIn::Default
    ));
    assert!(should_adopt_vmir(
        legacy_hot,
        vmir_hot,
        OptGoal::Speed,
        ShadowOptIn::Target
    ));
}

#[test]
fn isr_shadow_save_cost_matches_exact_z80_frame_encoding() {
    assert_eq!(isr_shadow_save_cost(RegMask::NONE), (0, 0));
    assert_eq!(isr_shadow_save_cost(RegMask::A_ALT), (6, 37));
    assert_eq!(isr_shadow_save_cost(RegMask::SHADOW_AF), (6, 37));
    // Single 8-bit shadow GPR still requires full `exx; push rr; ...; pop rr; exx`.
    assert_eq!(isr_shadow_save_cost(RegMask::B_ALT), (6, 37));
    assert_eq!(
        isr_shadow_save_cost(
            RegMask::BC_ALT
                .union(RegMask::DE_ALT)
                .union(RegMask::HL_ALT)
        ),
        (10, 79)
    );
    assert_eq!(isr_shadow_save_cost(RegMask::SHADOW_ALL), (16, 116));
}

#[test]
fn probe_layout_never_wraps_u16_with_high_ram_base_and_hundreds_of_functions() {
    use aun_ir::{IntType, IrGlobal, IrType, LocalSlot};

    let mut program = aun_front::compile_str(
        0,
        r#"
            static mut VRAM: [u8; 4096] @ 0xC000 = [0u8; 4096];
            pub fn main() -> u8 { VRAM[0] }
            "#,
    )
    .expect("front");
    for gi in 0..8u32 {
        program.globals.push(IrGlobal {
            name: format!("G{gi}"),
            ty: IrType::Array {
                elem: Box::new(IrType::Int(IntType::U8)),
                len: 64,
            },
            mutable: true,
            in_rom: false,
            init: Vec::new(),
            fixed_addr: None,
            volatile: false,
            space: None,
            owner_state: None,
            zero_on_enter: false,
            is_extern: false,
            align: 2,
            is_pub: false,
            export_name: None,
            soa: false,
            owned_by_irq: None,
            export_asm_layout: None,
        });
    }
    // 900 functions with 32 bytes of locals each (> 28,800 B sequential, which wrapped u16
    // from opts.ram_base = 0xBB57 in #995!).
    let template = program.functions[0].clone();
    for fi in 1..900u32 {
        let mut f = template.clone();
        f.id = fi;
        f.name = format!("f_{fi}");
        f.is_pub = false;
        f.locals = vec![LocalSlot::new(
            0,
            "buf".into(),
            IrType::Array {
                elem: Box::new(IrType::Int(IntType::U8)),
                len: 32,
            },
            true,
        )];
        program.functions.push(f);
    }
    let opts = CompileOptions {
        ram_base: 0xBB57,
        release: true,
        ..CompileOptions::default()
    };
    let analysis = ProgramAnalysis::analyze(&program);
    let probe = VmirCostProbe::new(&program, &analysis, &opts);
    let rb = probe.layout.ram_base;
    assert!(probe.probe_fn_base >= rb);
    assert!(probe.probe_fn_base < probe.callee_dummy_base);
    assert!(probe.callee_dummy_base.wrapping_sub(rb) < 0x8000);
    for (&(fid, sid), &addr) in &probe.layout.slot_addrs {
        assert!(
            addr >= rb && addr.wrapping_sub(rb) < 0x8000,
            "slot ({fid}, {sid}) wrapped out of positive __aun_ram range: addr={addr:#06X}, ram_base={rb:#06X}"
        );
        assert!(
            addr >= probe.callee_dummy_base,
            "callee dummy slot ({fid}, {sid}) collided with probe_fn_base: addr={addr:#06X}"
        );
    }
    for (&gid, &addr) in &*probe.layout.global_addrs {
        if program.globals[gid as usize].fixed_addr.is_none() {
            assert!(
                addr >= rb && addr.wrapping_sub(rb) < 0x8000,
                "global {gid} out of positive __aun_ram range: addr={addr:#06X}, ram_base={rb:#06X}"
            );
            assert!(
                !(0xC000..0xD000).contains(&addr),
                "global {gid} collided with fixed VRAM global: addr={addr:#06X}"
            );
        }
    }
}

#[test]
fn issue1014_extract_keeps_body_past_aun_asm_and_sldi_labels_until_callee_stub() {
    use crate::lir::{Cond, LirInst, LirRegion, Op8, Reg8, Reg16, SymExpr};

    let mut em = LirEmission::new();
    em.emit_item(LirItem::Equ("__aun_ram".into(), 0xC000))
        .unwrap();
    em.emit_item(LirItem::Label("demo".into())).unwrap();
    // Small prefix before synthetic internal labels (2 bytes).
    em.emit_instruction(LirInst::Ld8 {
        dst: Reg8::B,
        src: Op8::Imm(4),
    })
    .unwrap();
    // Hardware BCD / inline asm block with `__aun_asm_*` label.
    em.emit_item(LirItem::Region(LirRegion::AsmBegin)).unwrap();
    em.emit_item(LirItem::Label("__aun_asm_demo_0_L3".into()))
        .unwrap();
    em.emit_instruction(LirInst::Inc8(Op8::Reg(Reg8::A)))
        .unwrap();
    em.emit_item(LirItem::Region(LirRegion::AsmEnd)).unwrap();
    // Strided LDI loop with `__aun_sldi_*` label.
    em.emit_item(LirItem::Region(LirRegion::AsmBegin)).unwrap();
    em.emit_item(LirItem::Label("__aun_sldi_155_5".into()))
        .unwrap();
    em.emit_instruction(LirInst::Ldi).unwrap();
    em.emit_instruction(LirInst::Dec8(Op8::Reg(Reg8::A)))
        .unwrap();
    em.emit_instruction(LirInst::Jr {
        cond: Some(Cond::NZ),
        target: "__aun_sldi_155_5".into(),
    })
    .unwrap();
    em.emit_item(LirItem::Region(LirRegion::AsmEnd)).unwrap();
    // Trailing inner loop after both synthetic labels (must be included & loop-weighted!).
    em.emit_item(LirItem::Label("demo_bb12".into())).unwrap();
    em.emit_instruction(LirInst::Push(Reg16::IX)).unwrap();
    em.emit_instruction(LirInst::Pop(Reg16::IX)).unwrap();
    em.emit_instruction(LirInst::Djnz("demo_bb12".into()))
        .unwrap();
    em.emit_instruction(LirInst::Call {
        cond: None,
        target: "callee_stub".into(),
    })
    .unwrap();
    em.emit_instruction(LirInst::Ret(None)).unwrap();
    // Trailing appended callee stub — must be dropped!
    em.emit_item(LirItem::Label("callee_stub".into())).unwrap();
    em.emit_instruction(LirInst::Ld16Imm {
        dst: Reg16::HL,
        val: SymExpr::Addr(0x1234),
    })
    .unwrap();
    em.emit_instruction(LirInst::Ret(None)).unwrap();

    let callee_labels: HashSet<String> = ["callee_stub".to_string()].into_iter().collect();
    let items = extract_and_superopt_fn_items("demo", &callee_labels, em, false);
    let cost = measure_lir_cost(&items, 0);

    // Must NOT contain trailing callee stub (`ld hl, 0x1234` = 3B + `ret` = 1B).
    assert!(
        !items
            .iter()
            .any(|it| matches!(it, LirItem::Label(l) if l == "callee_stub")),
        "callee stub must be excluded"
    );
    // Verify `peephole::is_intra_fn_label` also classifies every synthetic prefix as intra-fn.
    for lbl in [
        "__aun_asm_demo_0_L3",
        "__aun_sldi_155_5",
        "__aun_ldi_run_155_7",
        "__aun_ldi8_155_9",
        "__scan_cold_save_demo_1",
        "__scan_reenter_demo_1",
    ] {
        assert!(
            crate::peephole::is_intra_fn_label(lbl, Some("demo")),
            "{lbl} must be recognized as an intra-function label"
        );
    }
    assert!(!crate::peephole::is_intra_fn_label(
        "callee_stub",
        Some("demo")
    ));

    // Full body of `demo`:
    // ld b,4 (2) + inc a (1) + ldi (2) + dec a (1) + jr nz (2)
    // + push ix (2) + pop ix (2) + djnz (2) + call (3) + ret (1) = 18 bytes.
    assert_eq!(
        cost.bytes, 18,
        "cost truncated at __aun_asm_ / __aun_sldi_ label: {items:?}"
    );
    // Both loops (`__aun_sldi_155_5` and `demo_bb12`) must receive 10x natural-loop weight:
    // `push ix` (15T) + `pop ix` (14T) + `djnz` (13T) = 42T * 10 = 420T alone!
    assert!(
        cost.weighted_tstates >= 600,
        "inner loops after synthetic labels lost loop weighting: ts={}",
        cost.weighted_tstates
    );
}

#[test]
fn issue1014_compare_fn_measures_full_bcd_function_past_aun_asm_label() {
    let src = r#"
static mut SCORE: bcd<6> = bcd(0);
static mut HIGH: bcd<6> = bcd(100);
static mut OUT: [u8; 8] = [0u8; 8];

#[inline(never)]
fn helper(v: u8) -> u8 {
    v ^ 0x5Au8
}

#[inline(never)]
#[allow_regs(BC', DE', HL')]
pub fn hud_step(x: u8) -> u8 {
    // Emits hardware BCD comparison (`__aun_asm_hud_step_0_L*` internal labels) early in fn.
    let beat: bool = SCORE >= HIGH;
    let mut acc: u8 = if beat { x +% 1u8 } else { x };
    // Substantial loop AFTER the BCD comparison that must be included in probe cost.
    for i in 0u8..8u8 {
        let v: u8 = helper(acc +% i);
        OUT[i] = v;
        acc = acc +% v;
    }
    acc
}

pub fn main() -> u8 {
    hud_step(7u8)
}
"#;
    let mut prog = aun_front::compile_str(0, src).expect("front compile");
    prog.opt_goal = OptGoal::Size;
    let opts = CompileOptions::release();
    let analysis = ProgramAnalysis::analyze_with_options(&prog, &opts);
    let fi = prog
        .functions
        .iter()
        .position(|f| f.name == "hud_step")
        .expect("hud_step");
    let features = crate::features::Z80FeatureSet::resolve(&prog, &opts).unwrap();
    let cfg = crate::vmir::regalloc::RegAllocConfig::from_features_for_fn(
        features,
        &prog.functions[fi],
        false,
        false,
        false,
    );
    let call_clobbers: Vec<RegMask> = analysis
        .fn_clobbers
        .iter()
        .map(|&m| m.union(RegMask::A).union(RegMask::HL))
        .collect();
    let compiled = crate::vmir::isel::compile_mir_fn_via_vmir(
        &prog,
        &prog.functions[fi],
        &analysis.fns[fi],
        &analysis.fns,
        &call_clobbers,
        &cfg,
        false,
        false,
    )
    .expect("vmir ok")
    .expect("vmir compiled")
    .0;
    let probe = VmirCostProbe::new(&prog, &analysis, &opts);
    let (legacy_cost, vmir_cost) = probe
        .compare_fn(&prog, &analysis, &opts, fi, &compiled)
        .expect("probe compared");
    // Before #1014 fix, VMIR broke at `__aun_asm_hud_step_0_*` with ~10-20B and no loop weight.
    assert!(
        legacy_cost.bytes >= 40 && vmir_cost.bytes >= 40,
        "full function after BCD __aun_asm_ label must be measured: legacy={legacy_cost:?} vmir={vmir_cost:?}"
    );
    assert!(
        vmir_cost.weighted_tstates >= 400,
        "post-BCD loop must contribute weighted T-states: legacy={legacy_cost:?} vmir={vmir_cost:?}"
    );
}

#[test]
fn issue1016_partition_bottom_up_waves_handles_dags_and_cycles() {
    // 0 is leaf, 1 and 2 call 0 (parallel wave), 3 calls 1 & 2, 4 <-> 5 cycle calling 0.
    let callees = vec![
        vec![],     // 0
        vec![0],    // 1
        vec![0],    // 2
        vec![1, 2], // 3
        vec![0, 5], // 4
        vec![4],    // 5
    ];
    let waves = partition_bottom_up_waves(&callees);
    assert_eq!(waves, vec![vec![0], vec![1, 2], vec![4], vec![5], vec![3]]);
}

#[test]
fn issue1016_parallel_wave_probing_matches_single_threaded_output() {
    let src = r#"
static mut A: [u8; 16] = [0u8; 16];
static mut B: [u8; 16] = [0u8; 16];
static mut C: [u8; 16] = [0u8; 16];
static mut D: [u8; 16] = [0u8; 16];

#[inline(never)]
fn leaf_mix(k: u8) -> u8 {
    let mut acc: u8 = 0u8;
    for i in 0u8..16u8 {
        acc = acc +% ((A[i] ^ B[i]) +% (C[i] ^ D[i]) +% k);
    }
    acc
}

#[inline(never)]
fn leaf_xor(k: u8) -> u8 {
    let mut acc: u8 = 0u8;
    for i in 0u8..16u8 {
        let v: u8 = (A[i] +% C[i]) ^ (B[i] +% D[i]);
        A[i] = v ^ k;
        acc = acc +% v;
    }
    acc
}

pub fn main() -> u8 {
    leaf_mix(3u8) +% leaf_xor(5u8)
}
"#;
    let prog = aun_front::compile_str(0, src).expect("front compile #1016");
    let opts = CompileOptions::release();
    struct ResetJobs;
    impl Drop for ResetJobs {
        fn drop(&mut self) {
            aun_ir::parallel::set_jobs(0);
        }
    }
    let _guard = ResetJobs;
    aun_ir::parallel::set_jobs(1);
    let out_j1 = crate::compile_z80_with_options(&prog, &[], opts.clone()).expect("jobs=1");
    aun_ir::parallel::set_jobs(4);
    let out_j4 = crate::compile_z80_with_options(&prog, &[], opts.clone()).expect("jobs=4");
    assert_eq!(
        out_j1.resident_bin, out_j4.resident_bin,
        "wave-parallel VMIR probing must be bit-for-bit deterministic across --jobs 1 and 4"
    );
}

#[test]
fn computed_ldi_entry_preserves_loop_depth() {
    use crate::lir::Reg16;
    for (reg, label, weight) in [
        (Reg16::IY, "__aun_ldi_run_1_2", 10),
        (Reg16::IY, "__aun_ldi8_1", 10),
        (Reg16::HL, "__aun_ldi_run_1_2", 1),
        (Reg16::IY, "external", 1),
    ] {
        let items = [
            LirItem::Label("head".into()),
            LirItem::Inst(LirInst::JpInd(reg)),
            LirItem::Label(label.into()),
            LirItem::Inst(LirInst::Ldi),
            LirItem::Inst(LirInst::Djnz("head".into())),
            LirItem::Inst(LirInst::Ret(None)),
        ];
        let weights = compute_lir_loop_weights(&items);
        assert_eq!(weights[1], weight);
        assert_eq!(weights[4], weight);
        assert_eq!(weights[5], 1);
    }
}
