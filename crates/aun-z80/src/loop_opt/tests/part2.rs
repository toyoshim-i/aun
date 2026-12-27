use super::*;

#[test]
fn osr_byte_copy_loop_iv_bound_exit_and_256b_static_struct_field() {
    let src = r#"
const HUD_WIDTH: u8 = 44u8;

pub struct HudWork {
line: [u8; 44],
dirty: u8,
}

static mut G_HUD: HudWork @ 0xF100;

pub struct HudOffset {
pad: [u8; 256],
line: [u8; 44],
}

static mut G_HUD_OFF: HudOffset @ 0xF000;

#[align(256)]
static mut G_HUD_RAM: HudWork = HudWork { line: [0u8; 44], dirty: 0u8 };

static mut G_PLAIN_ARR: [u8; 44] @ 0xF300;

pub struct UnalignedHud {
pad: [u8; 4],
line: [u8; 44],
}

static mut G_HUD_UNALIGNED: UnalignedHud @ 0xF100;

pub fn put_str_hud(pos_in: u8, s: &const [u8]) {
let mut pos: u8 = pos_in;
let n: u16 = s.len();
let mut i: u16 = 0u16;
while i < n && pos < HUD_WIDTH {
    let ch: u8 = s[i];
    if ch == 0u8 {
        i = n;
    } else {
        G_HUD.line[pos as u16] = ch;
        pos = pos +% 1u8;
        i = i +% 1u16;
    }
}
}

pub fn put_str_offset256(pos_in: u8, s: &const [u8]) {
let mut pos: u8 = pos_in;
let n: u16 = s.len();
let mut i: u16 = 0u16;
while i < n && pos < HUD_WIDTH {
    let ch: u8 = s[i];
    if ch == 0u8 {
        i = n;
    } else {
        G_HUD_OFF.line[pos as u16] = ch;
        pos = pos +% 1u8;
        i = i +% 1u16;
    }
}
}

pub fn put_str_ram256(pos_in: u8, s: &const [u8]) {
let mut pos: u8 = pos_in;
let n: u16 = s.len();
let mut i: u16 = 0u16;
while i < n && pos < HUD_WIDTH {
    let ch: u8 = s[i];
    if ch == 0u8 {
        i = n;
    } else {
        G_HUD_RAM.line[pos as u16] = ch;
        pos = pos +% 1u8;
        i = i +% 1u16;
    }
}
}

pub fn put_str_plain_arr(pos_in: u8, s: &const [u8]) {
let mut pos: u8 = pos_in;
let n: u16 = s.len();
let mut i: u16 = 0u16;
while i < n && pos < HUD_WIDTH {
    let ch: u8 = s[i];
    if ch == 0u8 {
        i = n;
    } else {
        G_PLAIN_ARR[pos as u16] = ch;
        pos = pos +% 1u8;
        i = i +% 1u16;
    }
}
}

pub fn put_str_unaligned(pos_in: u8, s: &const [u8]) {
let mut pos: u8 = pos_in;
let n: u16 = s.len();
let mut i: u16 = 0u16;
while i < n && pos < HUD_WIDTH {
    let ch: u8 = s[i];
    if ch == 0u8 {
        i = n;
    } else {
        G_HUD_UNALIGNED.line[pos as u16] = ch;
        pos = pos +% 1u8;
        i = i +% 1u16;
    }
}
}

// Negative soundness tests: MUST NOT become ByteCopyLoop!
pub fn bad_wrong_bound_assign(pos_in: u8, s: &const [u8], m: u16) {
let mut pos: u8 = pos_in;
let n: u16 = s.len();
let mut i: u16 = 0u16;
while i < n && pos < HUD_WIDTH {
    let ch: u8 = s[i];
    if ch == 0u8 {
        i = m;
    } else {
        G_HUD.line[pos as u16] = ch;
        pos = pos +% 1u8;
        i = i +% 1u16;
    }
}
}

pub fn bad_iv_live_out(pos_in: u8, s: &const [u8]) -> u16 {
let mut pos: u8 = pos_in;
let n: u16 = s.len();
let mut i: u16 = 0u16;
while i < n && pos < HUD_WIDTH {
    let ch: u8 = s[i];
    if ch == 0u8 {
        i = n;
    } else {
        G_HUD.line[pos as u16] = ch;
        pos = pos +% 1u8;
        i = i +% 1u16;
    }
}
i
}

pub fn bad_inclusive_equal_exit(pos_in: u8, s: &const [u8]) {
let mut pos: u8 = pos_in;
let mut i: u16 = 0u16;
while i <= 10u16 && pos < HUD_WIDTH {
    let ch: u8 = s[i];
    if ch == 0u8 {
        i = 10u16;
    } else {
        G_HUD.line[pos as u16] = ch;
        pos = pos +% 1u8;
        i = i +% 1u16;
    }
}
}

pub fn bad_side_effect_in_early_arm(pos_in: u8, s: &const [u8]) -> u8 {
let mut pos: u8 = pos_in;
let n: u16 = s.len();
let mut i: u16 = 0u16;
while i < n && pos < HUD_WIDTH {
    let ch: u8 = s[i];
    if ch == 0u8 {
        pos = pos +% 1u8;
        i = n;
    } else {
        G_HUD.line[pos as u16] = ch;
        pos = pos +% 1u8;
        i = i +% 1u16;
    }
}
pos
}
"#;
    for is_release in [false, true] {
        let mut prog = aun_front::compile_str(0, src).expect("front compile");
        aun_ir::opt::optimize_program(&mut prog);
        optimize_z80_program(&mut prog, is_release);
        aun_ir::verify::verify_program(&prog).expect("optimized MIR must pass verifier");

        let analysis = crate::analysis::ProgramAnalysis::analyze(&prog);
        let get_fa = |name: &str| {
            let idx = prog.functions.iter().position(|f| f.name == name).unwrap();
            (&prog.functions[idx], &analysis.fns[idx])
        };

        let (f_hud, fa_hud) = get_fa("put_str_hud");
        assert_eq!(
            fa_hud.byte_copy_loops.len(),
            1,
            "put_str_hud (release={is_release}) should trigger ByteCopyLoop:\n{:?}",
            f_hud.blocks
        );
        let bcl_hud = &fa_hud.byte_copy_loops[0];
        assert!(bcl_hud.is_u8_cnt);
        assert!(matches!(bcl_hud.sentinel, Some((0, true))));
        assert!(bcl_hud.inc_e_fixed, "0xF100 + 0 is 256B-aligned fixed");
        assert!(!bcl_hud.dst_live_out);

        let (_, fa_off) = get_fa("put_str_offset256");
        assert_eq!(fa_off.byte_copy_loops.len(), 1);
        assert!(
            fa_off.byte_copy_loops[0].inc_e_fixed,
            "0xF000 + 256 is 256B-aligned fixed"
        );

        let (_, fa_ram) = get_fa("put_str_ram256");
        assert_eq!(fa_ram.byte_copy_loops.len(), 1);
        assert!(
            fa_ram.byte_copy_loops[0].inc_e_ram_global,
            "#[align(256)] G_HUD_RAM.line at offset 0 should set inc_e_ram_global"
        );

        let (_, fa_arr) = get_fa("put_str_plain_arr");
        assert_eq!(fa_arr.byte_copy_loops.len(), 1);
        assert!(
            fa_arr.byte_copy_loops[0].inc_e_fixed,
            "0xF300 plain static array should set inc_e_fixed"
        );

        let (_, fa_unaligned) = get_fa("put_str_unaligned");
        assert_eq!(fa_unaligned.byte_copy_loops.len(), 1);
        assert!(
            !fa_unaligned.byte_copy_loops[0].inc_e_fixed,
            "0xF100 + 4 is NOT 256B-aligned, must use inc de"
        );

        for bad in [
            "bad_wrong_bound_assign",
            "bad_iv_live_out",
            "bad_inclusive_equal_exit",
            "bad_side_effect_in_early_arm",
        ] {
            let (_, fa_bad) = get_fa(bad);
            assert!(
                fa_bad.byte_copy_loops.is_empty(),
                "{bad} (release={is_release}) must NOT trigger ByteCopyLoop"
            );
        }
    }
}

#[test]
fn sinks_cold_guard_spills_and_allows_guarded_iv_in_djnz_loop() {
    let src = r#"
pub struct Slot {
active: u8,
timer: u8,
tag: u8,
pad: u8,
}

static mut SLOTS: [Slot; 6] = [
Slot { active: 0u8, timer: 0u8, tag: 0u8, pad: 0u8 }; 6
];
static mut OUT: [u8; 6] = [0u8; 6];

pub fn step_slots() {
for k in 0u8..6u8 {
    let ki: u16 = k as u16;
    if SLOTS[ki].active != 0u8 {
        SLOTS[ki].timer = SLOTS[ki].timer +% 1u8;
        OUT[k as u16] = k +% SLOTS[ki].timer;
    }
}
}
"#;
    let mut prog = aun_front::compile_str(0, src).expect("front compile");
    aun_ir::opt::optimize_program(&mut prog);
    optimize_z80_program(&mut prog, true);
    aun_ir::verify::verify_program(&prog).expect("optimized MIR must pass verifier");

    let f = prog
        .functions
        .iter()
        .find(|f| f.name == "step_slots")
        .unwrap();
    // Loop header (branch testing `active != 0`) should NOT contain Cast(u8 -> u16) for cold indexing.
    let header_bb = f
        .blocks
        .iter()
        .find(|b| {
            matches!(b.term, Terminator::Branch { .. })
                && b.insts.iter().any(|i| matches!(i, IrInst::LoadPtr { .. }))
        })
        .expect("expected guard header block");
    assert!(
        !header_bb
            .insts
            .iter()
            .any(|i| matches!(i, IrInst::Cast { .. })),
        "cold cast `k as u16` should be sunk out of hot guard header:\n{header_bb:?}"
    );
    // Loop latch should be converted to countdown (`Sub 1`, `Ne 0`) despite cold block using `k`.
    assert!(
        f.blocks.iter().any(|b| {
            matches!(b.term, Terminator::Branch { .. })
                && b.insts.iter().any(|i| {
                    matches!(
                        i,
                        IrInst::BinOp {
                            op: IrBinOp::Sub,
                            ..
                        }
                    )
                })
                && b.insts.iter().any(|i| {
                    matches!(
                        i,
                        IrInst::BinOp {
                            op: IrBinOp::Ne,
                            ..
                        }
                    )
                })
        }),
        "guarded use of `k` should still convert loop to countdown:\n{f:?}"
    );
}

#[test]
fn rewrites_or_aborts_countdown_on_early_exit_iv_uses() {
    let src = r#"
struct Slot { active: u8, val: u8 }
static mut SLOTS: [Slot; 3] = [Slot { active: 0u8, val: 0u8 }; 3];
static mut FOUND: u8 = 0xFFu8;

pub fn find_return(v: u8) {
for i in 0u8..3u8 {
    let ii: u16 = i as u16;
    if SLOTS[ii].active == 0u8 {
        SLOTS[ii].active = 1u8;
        SLOTS[ii].val = v;
        FOUND = i;
        return;
    }
}
}

pub fn reuse_after_break(stop: u8) -> u8 {
let mut i: u8 = 0u8;
while i < 4u8 {
    if i == stop {
        break;
    }
    i = i +% 1u8;
}
while i < 6u8 {
    i = i +% 1u8;
}
i
}

pub fn find_u16_return(n: u16, want: u16) -> u16 {
for i in 0u16..n {
    if i == want {
        return i;
    }
}
0xFFFFu16
}
"#;
    let mut prog = aun_front::compile_str(0, src).expect("front compile");
    aun_ir::opt::optimize_program(&mut prog);
    optimize_z80_program(&mut prog, true);
    aun_ir::verify::verify_program(&prog).expect("optimized MIR must pass verifier");

    // 1. `find_return` converts to countdown AND rewrites early-exit LoadLocal(iv) to `3 - rem` (never raw `rem`).
    let f_ret = prog
        .functions
        .iter()
        .find(|f| f.name == "find_return")
        .unwrap();
    assert!(
        f_ret.blocks.iter().any(|b| {
            matches!(b.term, Terminator::Branch { .. })
                && b.insts.iter().any(|i| {
                    matches!(
                        i,
                        IrInst::BinOp {
                            op: IrBinOp::Sub,
                            ..
                        }
                    )
                })
                && b.insts.iter().any(|i| {
                    matches!(
                        i,
                        IrInst::BinOp {
                            op: IrBinOp::Ne,
                            ..
                        }
                    )
                })
        }),
        "find_return should still convert to countdown:\n{f_ret:?}"
    );
    let has_3_sub = f_ret.blocks.iter().any(|b| {
        matches!(b.term, Terminator::Return(_))
            && b.insts.iter().any(|i| {
                matches!(
                    i,
                    IrInst::BinOp {
                        op: IrBinOp::Sub,
                        ..
                    }
                )
            })
    });
    assert!(
        has_3_sub,
        "find_return early-exit block must compute `3 - rem`:\n{f_ret:?}"
    );

    // 2. `reuse_after_break` must NOT convert loop 1 (first `i < 4u8` loop) to countdown
    // because `i` is later read & mutated by the second loop!
    let f_reuse = prog
        .functions
        .iter()
        .find(|f| f.name == "reuse_after_break")
        .unwrap();
    assert!(
        !f_reuse.blocks.iter().any(|b| {
            matches!(b.term, Terminator::Branch { .. })
                && b.insts.iter().any(|i| {
                    matches!(
                        i,
                        IrInst::BinOp {
                            op: IrBinOp::Sub,
                            ..
                        }
                    )
                })
                && b.insts.iter().any(|i| {
                    matches!(
                        i,
                        IrInst::BinOp {
                            op: IrBinOp::Ne,
                            ..
                        }
                    )
                })
        }),
        "reuse_after_break must abort countdown conversion when `i` is live & mutated after break:\n{f_reuse:?}"
    );

    // 3. `find_u16_return` must NOT convert `u16` loop to countdown because early-return reads `i`.
    let f_u16 = prog
        .functions
        .iter()
        .find(|f| f.name == "find_u16_return")
        .unwrap();
    assert!(
        !f_u16.blocks.iter().any(|b| {
            matches!(b.term, Terminator::Branch { .. })
                && b.insts.iter().any(|i| {
                    matches!(
                        i,
                        IrInst::BinOp {
                            op: IrBinOp::Ne,
                            ty: IrType::Int(IntType::U16),
                            ..
                        }
                    )
                })
        }),
        "find_u16_return must abort u16 countdown conversion when early return reads `i`:\n{f_u16:?}"
    );
}

fn make_ball_struct() -> StructDef {
    StructDef {
        name: "Ball".into(),
        fields: vec![
            ("active".into(), IrType::Int(IntType::U8), 0),
            (
                "x".into(),
                IrType::Fixed {
                    base: IntType::I16,
                    frac_bits: 6,
                },
                1,
            ),
            (
                "y".into(),
                IrType::Fixed {
                    base: IntType::I16,
                    frac_bits: 6,
                },
                3,
            ),
            ("x_px".into(), IrType::Int(IntType::U8), 9),
            ("y_px".into(), IrType::Int(IntType::U8), 10),
            ("flag".into(), IrType::Int(IntType::U8), 12),
        ],
        size: 13,
        export_asm_layout: None,
    }
}

fn make_test_fn(
    name: &str,
    param_count: usize,
    locals: Vec<LocalSlot>,
    ret_ty: IrType,
    blocks: Vec<BasicBlock>,
    next_val: ValueId,
) -> IrFunction {
    IrFunction {
        id: 0,
        name: name.into(),
        is_pub: true,
        inline_hint: Default::default(),
        is_hot: false,
        branch_hints: Default::default(),
        unroll_hints: Default::default(),
        param_count,
        locals,
        ret_ty,
        is_test: false,
        expected_panic: None,
        is_reentrant: false,
        interrupt_source: None,
        isr_using: None,
        requires_banks: Vec::new(),
        requires_di: false,
        overlay_state: None,
        owner_state: None,
        mock_target: None,
        export_name: None,
        cycle_budget: None,
        loop_bounds: HashMap::new(),
        blocks,
        next_val,
    }
}

#[test]
fn issue51_sink_cold_loads_and_guard_spills_respects_soundness_barriers() {
    let u8t = IrType::Int(IntType::U8);
    let q10_6 = IrType::Fixed {
        base: IntType::I16,
        frac_bits: 6,
    };
    let ref_ball = IrType::Ref {
        mutable: true,
        inner: Box::new(IrType::Struct(0)),
    };
    let structs = vec![make_ball_struct()];

    // 1. Positive: cold-only LoadPtrs (`orig_x`, `orig_y`) before `if b.flag == 0 { return 0; }`
    //    must sink out of bb0 into bb2 (the cold target).
    let mut f_pos = make_test_fn(
        "step_cold",
        1,
        vec![
            LocalSlot {
                id: 0,
                name: "b".into(),
                ty: ref_ball.clone(),
                mutable: false,
            },
            LocalSlot {
                id: 1,
                name: "orig_x".into(),
                ty: q10_6.clone(),
                mutable: false,
            },
        ],
        IrType::Int(IntType::I16),
        vec![
            BasicBlock {
                id: 0,
                insts: vec![
                    IrInst::LoadLocal {
                        dst: 0,
                        slot: 0,
                        ty: ref_ball.clone(),
                    },
                    IrInst::FieldAddr {
                        dst: 1,
                        base: 0,
                        byte_offset: 1,
                    },
                    IrInst::LoadPtr {
                        dst: 2,
                        addr: 1,
                        ty: q10_6.clone(),
                        volatile: false,
                    },
                    IrInst::StoreLocal {
                        slot: 1,
                        val: 2,
                        ty: q10_6.clone(),
                    },
                    IrInst::FieldAddr {
                        dst: 3,
                        base: 0,
                        byte_offset: 3,
                    },
                    IrInst::LoadPtr {
                        dst: 4,
                        addr: 3,
                        ty: q10_6.clone(),
                        volatile: false,
                    },
                    IrInst::FieldAddr {
                        dst: 5,
                        base: 0,
                        byte_offset: 12,
                    },
                    IrInst::LoadPtr {
                        dst: 6,
                        addr: 5,
                        ty: u8t.clone(),
                        volatile: false,
                    },
                    IrInst::ConstInt {
                        dst: 7,
                        ty: u8t.clone(),
                        val: 0,
                    },
                    IrInst::BinOp {
                        dst: 8,
                        op: IrBinOp::Eq,
                        mode: ArithMode::Wrapping,
                        ty: u8t.clone(),
                        lhs: 6,
                        rhs: 7,
                        site_id: 0,
                    },
                ],
                term: Terminator::Branch {
                    cond: 8,
                    then_bb: 1,
                    else_bb: 2,
                },
            },
            BasicBlock {
                id: 1,
                insts: vec![IrInst::ConstInt {
                    dst: 9,
                    ty: IrType::Int(IntType::I16),
                    val: 0,
                }],
                term: Terminator::Return(Some(9)),
            },
            BasicBlock {
                id: 2,
                insts: vec![
                    IrInst::LoadLocal {
                        dst: 10,
                        slot: 1,
                        ty: q10_6.clone(),
                    },
                    IrInst::BinOp {
                        dst: 11,
                        op: IrBinOp::Add,
                        mode: ArithMode::Wrapping,
                        ty: q10_6.clone(),
                        lhs: 10,
                        rhs: 4,
                        site_id: 0,
                    },
                    IrInst::Cast {
                        dst: 12,
                        val: 11,
                        from_ty: q10_6.clone(),
                        to_ty: IrType::Int(IntType::I16),
                    },
                ],
                term: Terminator::Return(Some(12)),
            },
        ],
        13,
    );
    assert!(sink_cold_guard_spills_with_context(
        &mut f_pos,
        &structs,
        &[],
        &[]
    ));
    assert_eq!(
        f_pos.blocks[0]
            .insts
            .iter()
            .filter(|i| matches!(i, IrInst::LoadPtr { .. }))
            .count(),
        1,
        "bb0 should only keep the guard LoadPtr (`flag`), sinking `orig_x` and `orig_y`:\n{:?}",
        f_pos.blocks[0]
    );
    assert_eq!(
        f_pos.blocks[2]
            .insts
            .iter()
            .filter(|i| matches!(i, IrInst::LoadPtr { .. }))
            .count(),
        2,
        "bb2 should receive both sunk LoadPtrs:\n{:?}",
        f_pos.blocks[2]
    );

    // 2. Positive multi-hop LCA: diamond bb0 -> (bb1 | bb2) -> bb3 (cold merge) -> LoadPtr in bb0
    //    only used in bb3 sinks to bb3 when paths are memory-invariant.
    let mut f_lca = make_test_fn(
        "lca_sink",
        2,
        vec![
            LocalSlot {
                id: 0,
                name: "b".into(),
                ty: ref_ball.clone(),
                mutable: false,
            },
            LocalSlot {
                id: 1,
                name: "c".into(),
                ty: u8t.clone(),
                mutable: false,
            },
        ],
        u8t.clone(),
        vec![
            BasicBlock {
                id: 0,
                insts: vec![
                    IrInst::LoadLocal {
                        dst: 0,
                        slot: 0,
                        ty: ref_ball.clone(),
                    },
                    IrInst::FieldAddr {
                        dst: 1,
                        base: 0,
                        byte_offset: 9,
                    },
                    IrInst::LoadPtr {
                        dst: 2,
                        addr: 1,
                        ty: u8t.clone(),
                        volatile: false,
                    },
                    IrInst::LoadLocal {
                        dst: 3,
                        slot: 1,
                        ty: u8t.clone(),
                    },
                    IrInst::ConstInt {
                        dst: 4,
                        ty: u8t.clone(),
                        val: 0,
                    },
                    IrInst::BinOp {
                        dst: 5,
                        op: IrBinOp::Eq,
                        mode: ArithMode::Wrapping,
                        ty: u8t.clone(),
                        lhs: 3,
                        rhs: 4,
                        site_id: 0,
                    },
                ],
                term: Terminator::Branch {
                    cond: 5,
                    then_bb: 1,
                    else_bb: 2,
                },
            },
            BasicBlock {
                id: 1,
                insts: vec![],
                term: Terminator::Goto(3),
            },
            BasicBlock {
                id: 2,
                insts: vec![],
                term: Terminator::Goto(3),
            },
            BasicBlock {
                id: 3,
                insts: vec![],
                term: Terminator::Return(Some(2)),
            },
        ],
        6,
    );
    assert!(sink_cold_loads_with_context(&mut f_lca, &structs, &[], &[]));
    assert!(
        !f_lca.blocks[0]
            .insts
            .iter()
            .any(|i| matches!(i, IrInst::LoadPtr { .. })),
        "bb0 should sink LoadPtr across diamond to bb3:\n{:?}",
        f_lca.blocks[0]
    );
    assert!(
        f_lca.blocks[3]
            .insts
            .iter()
            .any(|i| matches!(i, IrInst::LoadPtr { dst: 2, .. })),
        "bb3 should contain sunk LoadPtr:\n{:?}",
        f_lca.blocks[3]
    );

    // 3. Negative soundness tests: aliasing StorePtr, Call, MemSet, PoolAlloc, QueuePush,
    //    StateTransition, InlineAsm, volatile LoadPtr.
    let ptr_u8 = IrType::Ref {
        mutable: true,
        inner: Box::new(u8t.clone()),
    };
    for (label, barrier) in [
        (
            "unknown_store_ptr",
            IrInst::StorePtr {
                addr: 20,
                val: 21,
                ty: u8t.clone(),
                volatile: false,
            },
        ),
        (
            "memset",
            IrInst::MemSet {
                dst_addr: 20,
                val: 21,
                len: 4,
            },
        ),
        (
            "call",
            IrInst::Call {
                dst: None,
                func: 1,
                args: vec![],
                site_id: None,
            },
        ),
        (
            "pool_alloc",
            IrInst::PoolAlloc {
                dst: 22,
                pool_addr: 20,
                init_addr: 20,
                elem_size: 4,
                capacity: 2,
            },
        ),
        (
            "queue_push",
            IrInst::QueuePush {
                dst: 22,
                queue_addr: 20,
                val: 21,
                elem_ty: u8t.clone(),
                capacity: 2,
            },
        ),
        (
            "state_transition",
            IrInst::StateTransition {
                machine_addr: 20,
                machine_id: 0,
                from_state: Some(0),
                to_state: 1,
                field_vals: Vec::new(),
                site_id: 0,
            },
        ),
        (
            "inline_asm",
            IrInst::InlineAsm(Box::new(InlineAsmInst {
                template: "nop".into(),
                inputs: Vec::new(),
                outputs: Vec::new(),
                dst: None,
                clobbers: None,
            })),
        ),
        (
            "volatile_load",
            IrInst::LoadPtr {
                dst: 22,
                addr: 20,
                ty: u8t.clone(),
                volatile: true,
            },
        ),
    ] {
        let mut f_neg = make_test_fn(
            &format!("neg_{label}"),
            2,
            vec![
                LocalSlot {
                    id: 0,
                    name: "b".into(),
                    ty: ref_ball.clone(),
                    mutable: false,
                },
                LocalSlot {
                    id: 1,
                    name: "unk".into(),
                    ty: ptr_u8.clone(),
                    mutable: false,
                },
            ],
            u8t.clone(),
            vec![
                BasicBlock {
                    id: 0,
                    insts: vec![
                        IrInst::LoadLocal {
                            dst: 0,
                            slot: 0,
                            ty: ref_ball.clone(),
                        },
                        IrInst::LoadLocal {
                            dst: 20,
                            slot: 1,
                            ty: ptr_u8.clone(),
                        },
                        IrInst::ConstInt {
                            dst: 21,
                            ty: u8t.clone(),
                            val: 7,
                        },
                        IrInst::FieldAddr {
                            dst: 1,
                            base: 0,
                            byte_offset: 9,
                        },
                        IrInst::LoadPtr {
                            dst: 2,
                            addr: 1,
                            ty: u8t.clone(),
                            volatile: false,
                        },
                        barrier,
                        IrInst::FieldAddr {
                            dst: 3,
                            base: 0,
                            byte_offset: 12,
                        },
                        IrInst::LoadPtr {
                            dst: 4,
                            addr: 3,
                            ty: u8t.clone(),
                            volatile: false,
                        },
                        IrInst::ConstInt {
                            dst: 5,
                            ty: u8t.clone(),
                            val: 0,
                        },
                        IrInst::BinOp {
                            dst: 6,
                            op: IrBinOp::Eq,
                            mode: ArithMode::Wrapping,
                            ty: u8t.clone(),
                            lhs: 4,
                            rhs: 5,
                            site_id: 0,
                        },
                    ],
                    term: Terminator::Branch {
                        cond: 6,
                        then_bb: 1,
                        else_bb: 2,
                    },
                },
                BasicBlock {
                    id: 1,
                    insts: vec![IrInst::ConstInt {
                        dst: 7,
                        ty: u8t.clone(),
                        val: 0,
                    }],
                    term: Terminator::Return(Some(7)),
                },
                BasicBlock {
                    id: 2,
                    insts: vec![],
                    term: Terminator::Return(Some(2)),
                },
            ],
            25,
        );
        sink_cold_guard_spills_with_context(&mut f_neg, &structs, &[], &[]);
        sink_cold_loads_with_context(&mut f_neg, &structs, &[], &[]);
        assert!(
            f_neg.blocks[0]
                .insts
                .iter()
                .any(|i| matches!(i, IrInst::LoadPtr { dst: 2, .. })),
            "{label}: LoadPtr dst=2 MUST NOT sink past barrier:\n{:?}",
            f_neg.blocks[0]
        );
    }

    // 4. Negative: volatile LoadPtr itself must NEVER sink even with no barriers.
    let mut f_vol = make_test_fn(
        "neg_vol_self",
        1,
        vec![LocalSlot {
            id: 0,
            name: "b".into(),
            ty: ref_ball.clone(),
            mutable: false,
        }],
        u8t.clone(),
        vec![
            BasicBlock {
                id: 0,
                insts: vec![
                    IrInst::LoadLocal {
                        dst: 0,
                        slot: 0,
                        ty: ref_ball.clone(),
                    },
                    IrInst::FieldAddr {
                        dst: 1,
                        base: 0,
                        byte_offset: 9,
                    },
                    IrInst::LoadPtr {
                        dst: 2,
                        addr: 1,
                        ty: u8t.clone(),
                        volatile: true,
                    },
                    IrInst::FieldAddr {
                        dst: 3,
                        base: 0,
                        byte_offset: 12,
                    },
                    IrInst::LoadPtr {
                        dst: 4,
                        addr: 3,
                        ty: u8t.clone(),
                        volatile: false,
                    },
                    IrInst::ConstInt {
                        dst: 5,
                        ty: u8t.clone(),
                        val: 0,
                    },
                    IrInst::BinOp {
                        dst: 6,
                        op: IrBinOp::Eq,
                        mode: ArithMode::Wrapping,
                        ty: u8t.clone(),
                        lhs: 4,
                        rhs: 5,
                        site_id: 0,
                    },
                ],
                term: Terminator::Branch {
                    cond: 6,
                    then_bb: 1,
                    else_bb: 2,
                },
            },
            BasicBlock {
                id: 1,
                insts: vec![IrInst::ConstInt {
                    dst: 7,
                    ty: u8t.clone(),
                    val: 0,
                }],
                term: Terminator::Return(Some(7)),
            },
            BasicBlock {
                id: 2,
                insts: vec![],
                term: Terminator::Return(Some(2)),
            },
        ],
        8,
    );
    sink_cold_guard_spills_with_context(&mut f_vol, &structs, &[], &[]);
    sink_cold_loads_with_context(&mut f_vol, &structs, &[], &[]);
    assert!(
        f_vol.blocks[0].insts.iter().any(|i| matches!(
            i,
            IrInst::LoadPtr {
                dst: 2,
                volatile: true,
                ..
            }
        )),
        "volatile LoadPtr must never sink"
    );

    // 5. Negative: LoadPtr outside a loop must NOT sink into the loop header/body.
    let mut f_loop = make_test_fn(
        "neg_into_loop",
        1,
        vec![LocalSlot {
            id: 0,
            name: "b".into(),
            ty: ref_ball.clone(),
            mutable: false,
        }],
        u8t.clone(),
        vec![
            BasicBlock {
                id: 0,
                insts: vec![
                    IrInst::LoadLocal {
                        dst: 0,
                        slot: 0,
                        ty: ref_ball.clone(),
                    },
                    IrInst::FieldAddr {
                        dst: 1,
                        base: 0,
                        byte_offset: 9,
                    },
                    IrInst::LoadPtr {
                        dst: 2,
                        addr: 1,
                        ty: u8t.clone(),
                        volatile: false,
                    },
                ],
                term: Terminator::Goto(1),
            },
            BasicBlock {
                id: 1,
                insts: vec![
                    IrInst::ConstInt {
                        dst: 3,
                        ty: u8t.clone(),
                        val: 0,
                    },
                    IrInst::BinOp {
                        dst: 4,
                        op: IrBinOp::Eq,
                        mode: ArithMode::Wrapping,
                        ty: u8t.clone(),
                        lhs: 2,
                        rhs: 3,
                        site_id: 0,
                    },
                ],
                term: Terminator::Branch {
                    cond: 4,
                    then_bb: 1,
                    else_bb: 2,
                },
            },
            BasicBlock {
                id: 2,
                insts: vec![],
                term: Terminator::Return(Some(2)),
            },
        ],
        5,
    );
    assert!(!sink_cold_loads_with_context(
        &mut f_loop,
        &structs,
        &[],
        &[]
    ));
    assert!(
        f_loop.blocks[0]
            .insts
            .iter()
            .any(|i| matches!(i, IrInst::LoadPtr { dst: 2, .. })),
        "loop-invariant LoadPtr in preheader must NOT sink into loop header"
    );
}

#[test]
fn issue51_schedule_loads_near_use_reorders_independent_and_respects_aliasing() {
    let u8t = IrType::Int(IntType::U8);
    let q10_6 = IrType::Fixed {
        base: IntType::I16,
        frac_bits: 6,
    };
    let ref_ball = IrType::Ref {
        mutable: true,
        inner: Box::new(IrType::Struct(0)),
    };
    let ptr_u8 = IrType::Ref {
        mutable: true,
        inner: Box::new(u8t.clone()),
    };
    let structs = vec![make_ball_struct()];

    // 1. Positive: `b.x` (+1, 2B) and `b.y` (+3, 2B) loaded back-to-back, then `b.x` is
    //    converted & written to `b.x_px` (+9, 1B) before `b.y` is converted & written to `+10`.
    //    `LoadPtr(b.y)` must move after `StorePtr(b.x_px)`.
    let mut f_pos = make_test_fn(
        "sync_px",
        1,
        vec![LocalSlot {
            id: 0,
            name: "b".into(),
            ty: ref_ball.clone(),
            mutable: false,
        }],
        IrType::Unit,
        vec![BasicBlock {
            id: 0,
            insts: vec![
                IrInst::LoadLocal {
                    dst: 0,
                    slot: 0,
                    ty: ref_ball.clone(),
                },
                IrInst::FieldAddr {
                    dst: 1,
                    base: 0,
                    byte_offset: 1,
                },
                IrInst::LoadPtr {
                    dst: 2,
                    addr: 1,
                    ty: q10_6.clone(),
                    volatile: false,
                },
                IrInst::FieldAddr {
                    dst: 3,
                    base: 0,
                    byte_offset: 3,
                },
                IrInst::LoadPtr {
                    dst: 4,
                    addr: 3,
                    ty: q10_6.clone(),
                    volatile: false,
                },
                IrInst::FixedInt {
                    dst: 5,
                    val: 2,
                    base: IntType::I16,
                    frac_bits: 6,
                },
                IrInst::Cast {
                    dst: 6,
                    val: 5,
                    from_ty: IrType::Int(IntType::I16),
                    to_ty: u8t.clone(),
                },
                IrInst::FieldAddr {
                    dst: 7,
                    base: 0,
                    byte_offset: 9,
                },
                IrInst::StorePtr {
                    addr: 7,
                    val: 6,
                    ty: u8t.clone(),
                    volatile: false,
                },
                IrInst::FixedInt {
                    dst: 8,
                    val: 4,
                    base: IntType::I16,
                    frac_bits: 6,
                },
                IrInst::Cast {
                    dst: 9,
                    val: 8,
                    from_ty: IrType::Int(IntType::I16),
                    to_ty: u8t.clone(),
                },
                IrInst::FieldAddr {
                    dst: 10,
                    base: 0,
                    byte_offset: 10,
                },
                IrInst::StorePtr {
                    addr: 10,
                    val: 9,
                    ty: u8t.clone(),
                    volatile: false,
                },
            ],
            term: Terminator::Return(None),
        }],
        11,
    );
    assert!(schedule_loads_near_use_with_context(
        &mut f_pos,
        &structs,
        &[],
        &[],
        &[]
    ));
    let pos_store_xpx = f_pos.blocks[0]
        .insts
        .iter()
        .position(|i| matches!(i, IrInst::StorePtr { addr: 7, .. }))
        .unwrap();
    let pos_load_y = f_pos.blocks[0]
        .insts
        .iter()
        .position(|i| matches!(i, IrInst::LoadPtr { dst: 4, .. }))
        .unwrap();
    assert!(
        pos_load_y > pos_store_xpx,
        "independent LoadPtr(b.y) must be scheduled after disjoint StorePtr(b.x_px):\n{:?}",
        f_pos.blocks[0].insts
    );

    // 2. Negative: StorePtr to an unknown pointer blocks LoadPtr(b.y) from moving past it.
    let mut f_neg = make_test_fn(
        "neg_alias_sched",
        2,
        vec![
            LocalSlot {
                id: 0,
                name: "b".into(),
                ty: ref_ball.clone(),
                mutable: false,
            },
            LocalSlot {
                id: 1,
                name: "unk".into(),
                ty: ptr_u8.clone(),
                mutable: false,
            },
        ],
        u8t.clone(),
        vec![BasicBlock {
            id: 0,
            insts: vec![
                IrInst::LoadLocal {
                    dst: 0,
                    slot: 0,
                    ty: ref_ball.clone(),
                },
                IrInst::FieldAddr {
                    dst: 1,
                    base: 0,
                    byte_offset: 9,
                },
                IrInst::LoadPtr {
                    dst: 2,
                    addr: 1,
                    ty: u8t.clone(),
                    volatile: false,
                },
                IrInst::LoadLocal {
                    dst: 3,
                    slot: 1,
                    ty: ptr_u8.clone(),
                },
                IrInst::ConstInt {
                    dst: 4,
                    ty: u8t.clone(),
                    val: 99,
                },
                IrInst::StorePtr {
                    addr: 3,
                    val: 4,
                    ty: u8t.clone(),
                    volatile: false,
                },
            ],
            term: Terminator::Return(Some(2)),
        }],
        5,
    );
    schedule_loads_near_use_with_context(&mut f_neg, &structs, &[], &[], &[]);
    let pos_load = f_neg.blocks[0]
        .insts
        .iter()
        .position(|i| matches!(i, IrInst::LoadPtr { dst: 2, .. }))
        .unwrap();
    let pos_store = f_neg.blocks[0]
        .insts
        .iter()
        .position(|i| matches!(i, IrInst::StorePtr { addr: 3, .. }))
        .unwrap();
    assert!(
        pos_load < pos_store,
        "LoadPtr MUST NOT move past potentially aliasing StorePtr:\n{:?}",
        f_neg.blocks[0].insts
    );
}

#[test]
fn schedule_loads_sinks_extern_in_a_arg_past_sibling_load() {
    let u8t = IrType::Int(IntType::U8);
    let u16t = IrType::Int(IntType::U16);
    let externs = vec![IrExternFn {
        name: "opn_write".into(),
        params: vec![
            ("reg".into(), u8t.clone(), "A".into()),
            ("val".into(), u8t.clone(), "L".into()),
        ],
        ret: None,
        clobbers: Some(vec!["A".into(), "F".into()]),
        requires_di: false,
        requires_banks: Vec::new(),
        fixed_addr: None,
        no_callback: true,
        owner_state: None,
        wcet_tstates: None,
        stack_bytes: None,
        max_iters: None,
        loop_bounds: HashMap::new(),
    }];
    let mut f = make_test_fn(
        "ext_sink",
        2,
        vec![
            LocalSlot {
                id: 0,
                name: "off".into(),
                ty: u8t.clone(),
                mutable: false,
            },
            LocalSlot {
                id: 1,
                name: "vp".into(),
                ty: u16t.clone(),
                mutable: false,
            },
        ],
        IrType::Unit,
        vec![BasicBlock {
            id: 0,
            insts: vec![
                IrInst::LoadLocal {
                    dst: 0,
                    slot: 0,
                    ty: u8t.clone(),
                },
                IrInst::ConstInt {
                    dst: 1,
                    ty: u8t.clone(),
                    val: 0x50,
                },
                IrInst::BinOp {
                    dst: 2,
                    op: IrBinOp::Add,
                    mode: ArithMode::Wrapping,
                    ty: u8t.clone(),
                    lhs: 0,
                    rhs: 1,
                    site_id: 0,
                },
                IrInst::LoadLocal {
                    dst: 3,
                    slot: 1,
                    ty: u16t.clone(),
                },
                IrInst::LoadPtr {
                    dst: 4,
                    addr: 3,
                    ty: u8t.clone(),
                    volatile: false,
                },
                IrInst::ExternCall {
                    dst: None,
                    extern_fn: 0,
                    args: vec![2, 4],
                },
            ],
            term: Terminator::Return(None),
        }],
        5,
    );
    assert!(schedule_loads_near_use_with_context(
        &mut f,
        &[],
        &[],
        &[],
        &externs
    ));
    let pos_add = f.blocks[0]
        .insts
        .iter()
        .position(|i| matches!(i, IrInst::BinOp { dst: 2, .. }))
        .unwrap();
    let pos_load = f.blocks[0]
        .insts
        .iter()
        .position(|i| matches!(i, IrInst::LoadPtr { dst: 4, .. }))
        .unwrap();
    assert!(
        pos_load < pos_add,
        "in-A arg computation must sink past sibling LoadPtr:\n{:?}",
        f.blocks[0].insts
    );
}

#[test]
fn ch_reset_multi_memset_and_span_coalesces() {
    let src = r#"
struct Ch {
active: u8,
ptr: u16,
base: u16,
voice_tbl: u16,
wait: u16,
gate: u16,
q: u8,
vol: u8,
f1: u8,
f2: u8,
f3: u8,
f4: u8,
f5: u8,
f6: u8,
f7: u8,
f8: u8,
ssg_nfreq: u8,
detune: i16,
sweep: i16,
cur_freq: u16,
cur_blk: u8,
fm_con: u8,
fm_tl: [u8; 4],
rep_sp: u8,
rep_cnt: [u8; 4],
lfo: [u8; 12],
}
pub fn ch_reset_test(c: &mut Ch, base: u16, vtbl: u16, off: u16) {
c.active = if off != 0u16 { 1u8 } else { 0u8 };
c.base = base;
c.ptr = base +% off;
c.voice_tbl = vtbl;
c.wait = 1u16;
c.gate = 0u16;
c.q = 7u8;
c.vol = 12u8;
c.f1 = 0u8;
c.f2 = 0u8;
c.f3 = 0u8;
c.f4 = 0u8;
c.f5 = 0u8;
c.f6 = 0u8;
c.f7 = 0u8;
c.f8 = 0u8;
c.ssg_nfreq = 12u8;
c.detune = 0i16;
c.sweep = 0i16;
c.cur_freq = 256u16;
c.cur_blk = 4u8;
c.fm_con = 4u8;
let mut i: u8 = 0u8;
while i < 4u8 {
    c.fm_tl[i] = 0u8;
    c.rep_cnt[i] = 0u8;
    i = i +% 1u8;
}
c.rep_sp = 0u8;
}
"#;
    let mut prog = aun_front::compile_str(0, src).unwrap();
    aun_ir::opt::optimize_program(&mut prog);
    optimize_z80_program(&mut prog, true);
    aun_ir::verify::verify_program(&prog).expect("ch_reset_test IR verifies");
    let f = &prog.functions[0];
    let memsets: Vec<_> = f
        .blocks
        .iter()
        .flat_map(|b| &b.insts)
        .filter(|i| matches!(i, IrInst::MemSet { .. }))
        .collect();
    assert!(
        memsets
            .iter()
            .any(|i| matches!(i, IrInst::MemSet { len, .. } if *len >= 30)),
        "blocks={:#?}",
        f.blocks
    );
}

#[test]
fn reassociate_base_disp_folds_hoisted_offsets() {
    let src = r#"
pub fn sum_cols(base: u16) -> u8 {
let p4: u16 = base +% 4u16;
let p8: u16 = base +% 8u16;
let mut acc: u8 = 0u8;
let mut i: u8 = 0u8;
while i < 4u8 {
    let i16: u16 = i as u16;
    acc = acc +% unsafe { mem_read_u8(base +% i16) };
    acc = acc +% unsafe { mem_read_u8(p4 +% i16) };
    acc = acc +% unsafe { mem_read_u8(p8 +% i16) };
    i = i +% 1u8;
}
acc
}
"#;
    let mut prog = aun_front::compile_str(0, src).unwrap();
    aun_ir::opt::optimize_program(&mut prog);
    optimize_z80_program(&mut prog, true);
    aun_ir::verify::verify_program(&prog).expect("reassociated IR verifies");
    let f = &prog.functions[0];
    let fa_offs: Vec<u16> = f
        .blocks
        .iter()
        .flat_map(|b| &b.insts)
        .filter_map(|i| match i {
            IrInst::FieldAddr { byte_offset, .. } if *byte_offset > 0 => Some(*byte_offset),
            _ => None,
        })
        .collect();
    assert!(
        fa_offs.contains(&4) && fa_offs.contains(&8),
        "expected FieldAddr(+4, +8), got {fa_offs:?} in {:?}",
        f.blocks
    );
}

#[test]
fn issue72_phi_copy_coalescing_respects_interference() {
    let u8t = IrType::Int(IntType::U8);
    let slot = |id: u32, name: &str| LocalSlot {
        id,
        name: name.into(),
        ty: u8t.clone(),
        mutable: true,
    };
    let konst = |dst, val| IrInst::ConstInt {
        dst,
        ty: u8t.clone(),
        val,
    };
    let load = |dst, slot| IrInst::LoadLocal {
        dst,
        slot,
        ty: u8t.clone(),
    };
    let store = |slot, val| IrInst::StoreLocal {
        slot,
        val,
        ty: u8t.clone(),
    };
    // bb0 initialises the header slot 0; bb1 copies it to the join slot 1, which bb2
    // copies back, as destructed SSA does around a `continue`. `extra` runs in bb1
    // after the first copy.
    let build = |extra: Vec<IrInst>| {
        let mut body = vec![load(1, 0), store(1, 1)];
        body.extend(extra);
        make_test_fn(
            "f",
            0,
            vec![slot(0, "x"), slot(1, "__phi_9"), slot(2, "out")],
            IrType::Unit,
            vec![
                BasicBlock {
                    id: 0,
                    insts: vec![konst(0, 1), store(0, 0)],
                    term: Terminator::Goto(1),
                },
                BasicBlock {
                    id: 1,
                    insts: body,
                    term: Terminator::Goto(2),
                },
                BasicBlock {
                    id: 2,
                    insts: vec![load(2, 1), store(0, 2)],
                    term: Terminator::Goto(3),
                },
                BasicBlock {
                    id: 3,
                    insts: vec![load(3, 0), store(2, 3)],
                    term: Terminator::Return(None),
                },
            ],
            16,
        )
    };

    let mut plain = build(vec![]);
    assert!(coalesce_phi_copies(&mut plain));
    assert!(
        !plain.blocks.iter().flat_map(|b| &b.insts).any(|i| matches!(
            i,
            IrInst::LoadLocal { slot: 1, .. } | IrInst::StoreLocal { slot: 1, .. }
        )),
        "join slot merged into the header slot: {:?}",
        plain.blocks
    );
    assert!(plain.blocks[1].insts.is_empty() && plain.blocks[2].insts.is_empty());

    // The header slot is overwritten while the join slot still holds the old value.
    let mut written = build(vec![konst(4, 7), store(0, 4)]);
    assert!(!coalesce_phi_copies(&mut written), "{:?}", written.blocks);

    // A value read from the header slot is used after the join slot is overwritten.
    let mut lazy = build(vec![load(5, 0), konst(6, 7), store(1, 6), store(2, 5)]);
    assert!(!coalesce_phi_copies(&mut lazy), "{:?}", lazy.blocks);
}
