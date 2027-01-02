use super::super::{RegAllocConfig, allocate_vregs};
use super::*;

#[test]
fn heterogeneous_briggs_coalesces_index16_add16_despite_gpr_neighbors() {
    // An `Index16` pointer stepped by `Add16(p, stride)` in a loop interferes with 8-bit
    // GPRs/Acc8 and `BcDe16` stride. Generalized Briggs must NOT count those disjoint classes
    // against `Index16`'s `avail = 2`, so `p` and `p_next` coalesce into the same index reg!
    let mut f = VmirFunction::new(100, "idx_step", "idx_step");
    let p_phi = f.new_vreg(RegClass::Index16);
    let p_next = f.new_vreg(RegClass::Ptr16);
    let stride = f.new_vreg(RegClass::BcDe16);
    let cnt = f.new_vreg(RegClass::B8);
    let acc = f.new_vreg(RegClass::Gpr8);
    let byte0 = f.new_vreg(RegClass::Acc8);
    let sum0 = f.new_vreg(RegClass::Acc8);
    let ret = f.new_vreg(RegClass::Fixed8(PhysReg8::A));

    f.blocks = vec![
        VmirBlock {
            id: VBlockId(0),
            label: None,
            insts: vec![
                VmirInst::Const16 {
                    dst: p_phi,
                    val: SymExpr::Addr(0x8000),
                },
                VmirInst::Const16 {
                    dst: stride,
                    val: SymExpr::Addr(6),
                },
                VmirInst::Const8 { dst: cnt, val: 8 },
                VmirInst::Const8 { dst: acc, val: 0 },
            ],
            term: VmirTerm::Jump(VBlockId(1)),
        },
        VmirBlock {
            id: VBlockId(1),
            label: None,
            insts: vec![
                VmirInst::LoadInd8 {
                    dst: byte0,
                    base: p_phi,
                    disp: 2,
                },
                VmirInst::Alu8 {
                    op: AluOp8::Add,
                    dst: Some(sum0),
                    lhs: byte0,
                    rhs: VOp8::VReg(acc),
                },
                VmirInst::Mov8 {
                    dst: acc,
                    src: sum0,
                },
                VmirInst::Mov16 {
                    dst: p_next,
                    src: p_phi,
                },
                VmirInst::Add16 {
                    dst: p_next,
                    lhs: p_next,
                    rhs: stride,
                },
                VmirInst::Mov16 {
                    dst: p_phi,
                    src: p_next,
                },
            ],
            term: VmirTerm::Djnz {
                counter_in: cnt,
                counter_out: cnt,
                target: VBlockId(1),
                fallthrough: VBlockId(2),
            },
        },
        VmirBlock {
            id: VBlockId(2),
            label: None,
            insts: vec![VmirInst::Mov8 { dst: ret, src: acc }],
            term: VmirTerm::Ret {
                cond: None,
                vals: vec![(ret, PhysLoc::Reg8(PhysReg8::A))],
            },
        },
    ];

    let stats = allocate_vregs(&mut f, &RegAllocConfig::main_only(true, false)).expect("alloc");
    assert_eq!(stats.spills, 0);
    assert_eq!(
        f.allocated[&p_phi], f.allocated[&p_next],
        "Index16 loop cursor and Add16 step must coalesce into the same index register"
    );
    assert!(matches!(
        f.allocated[&p_phi],
        PhysLoc::Reg16(PhysReg16::IX | PhysReg16::IY)
    ));
}

#[test]
fn no_shadow_preserves_b_and_prefers_hl_for_direct_mem16() {
    // Depth-0 leaf using two `Gpr8` temps and a direct `LoadMem16`/`StoreMem16`:
    // - `Gpr8` temps pack into `E`/`D`, preserving `B` (DJNZ) in `clobber_mask`.
    // - Direct 16-bit memory bundle prefers `HL` (16T/3B) over `DE` (20T/4B).
    let mut f = VmirFunction::new(101, "leaf_b_hl", "leaf_b_hl");
    let t0 = f.new_vreg(RegClass::Gpr8);
    let t1 = f.new_vreg(RegClass::Gpr8);
    let mem16 = f.new_vreg(RegClass::Any16);
    let acc = f.new_vreg(RegClass::Acc8);
    let sum = f.new_vreg(RegClass::Acc8);
    f.blocks = vec![VmirBlock {
        id: VBlockId(0),
        label: None,
        insts: vec![
            VmirInst::LoadMem16 {
                dst: mem16,
                addr: SymExpr::Addr(0xC010),
            },
            VmirInst::StoreMem16 {
                addr: SymExpr::Addr(0xC012),
                src: mem16,
            },
            VmirInst::Const8 { dst: t0, val: 3 },
            VmirInst::Const8 { dst: t1, val: 5 },
            VmirInst::Mov8 { dst: acc, src: t0 },
            VmirInst::Alu8 {
                op: AluOp8::Add,
                dst: Some(sum),
                lhs: acc,
                rhs: VOp8::VReg(t1),
            },
        ],
        term: VmirTerm::Ret {
            cond: None,
            vals: vec![(sum, PhysLoc::Reg8(PhysReg8::A))],
        },
    }];

    let stats = allocate_vregs(&mut f, &RegAllocConfig::main_only(true, false)).expect("alloc");
    assert_eq!(stats.spills, 0);
    assert_eq!(
        f.allocated[&mem16],
        PhysLoc::Reg16(PhysReg16::HL),
        "LoadMem16/StoreMem16 bundle must prefer HL over ED-prefixed DE/BC"
    );
    assert!(
        !f.clobber_mask.contains(RegMask::B),
        "leaf callee with 2 Gpr8 temps must preserve B for callers' DJNZ: {:?}",
        f.clobber_mask
    );
}

#[test]
fn non_pointer_any16_scalar_never_steals_ix_or_iy_in_loop() {
    // 4 live 16-bit non-pointer scalars in a loop with GPR16 round-trip copies (`SbcHl`):
    // exceeds 3 GPR16 pairs (`BC`, `DE`, `HL`), so the excess scalar MUST spill to RAM
    // rather than stealing `IX`/`IY` (50T/iter `push; pop` > 32T/iter RAM spill).
    let mut f = VmirFunction::new(102, "no_ix_theft", "no_ix_theft");
    let s0 = f.new_vreg(RegClass::Any16);
    let s1 = f.new_vreg(RegClass::Any16);
    let s2 = f.new_vreg(RegClass::Any16);
    let s3 = f.new_vreg(RegClass::Any16);
    let cnt = f.new_vreg(RegClass::B8);
    let hl0 = f.new_vreg(RegClass::Hl16);
    let rhs0 = f.new_vreg(RegClass::BcDe16);
    let hl1 = f.new_vreg(RegClass::Hl16);
    let rhs1 = f.new_vreg(RegClass::BcDe16);
    let ret = f.new_vreg(RegClass::Fixed16(PhysReg16::HL));

    f.blocks = vec![
        VmirBlock {
            id: VBlockId(0),
            label: None,
            insts: vec![
                VmirInst::LoadMem16 {
                    dst: s0,
                    addr: SymExpr::Addr(0xC000),
                },
                VmirInst::LoadMem16 {
                    dst: s1,
                    addr: SymExpr::Addr(0xC002),
                },
                VmirInst::LoadMem16 {
                    dst: s2,
                    addr: SymExpr::Addr(0xC004),
                },
                VmirInst::LoadMem16 {
                    dst: s3,
                    addr: SymExpr::Addr(0xC006),
                },
                VmirInst::Const8 { dst: cnt, val: 4 },
            ],
            term: VmirTerm::Jump(VBlockId(1)),
        },
        VmirBlock {
            id: VBlockId(1),
            label: None,
            insts: vec![
                VmirInst::Mov16 { dst: hl0, src: s0 },
                VmirInst::Mov16 { dst: rhs0, src: s1 },
                VmirInst::ClearCarry,
                VmirInst::SbcHl {
                    dst: hl0,
                    lhs: hl0,
                    rhs: rhs0,
                },
                VmirInst::Mov16 { dst: s0, src: hl0 },
                VmirInst::Mov16 { dst: hl1, src: s2 },
                VmirInst::Mov16 { dst: rhs1, src: s3 },
                VmirInst::ClearCarry,
                VmirInst::SbcHl {
                    dst: hl1,
                    lhs: hl1,
                    rhs: rhs1,
                },
                VmirInst::Mov16 { dst: s2, src: hl1 },
            ],
            term: VmirTerm::Djnz {
                counter_in: cnt,
                counter_out: cnt,
                target: VBlockId(1),
                fallthrough: VBlockId(2),
            },
        },
        VmirBlock {
            id: VBlockId(2),
            label: None,
            insts: vec![
                VmirInst::StoreMem16 {
                    addr: SymExpr::Addr(0xC008),
                    src: s1,
                },
                VmirInst::StoreMem16 {
                    addr: SymExpr::Addr(0xC00A),
                    src: s2,
                },
                VmirInst::StoreMem16 {
                    addr: SymExpr::Addr(0xC00C),
                    src: s3,
                },
                VmirInst::Mov16 { dst: ret, src: s0 },
            ],
            term: VmirTerm::Ret {
                cond: None,
                vals: vec![(ret, PhysLoc::Reg16(PhysReg16::HL))],
            },
        },
    ];

    let cfg = RegAllocConfig {
        has_index_regs: true,
        reserved_ix: false,
        save_ix_if_used: true,
        reserved_iy: false,
        save_iy_if_used: true,
        allowed_shadow_mask: RegMask::NONE,
        strategy: crate::vmir::regalloc::AllocStrategy::default(),
    };
    let stats = allocate_vregs(&mut f, &cfg).expect("alloc");
    assert!(
        stats.spills >= 1,
        "excess non-pointer Any16 must spill to RAM"
    );
    assert!(
        !f.clobber_mask.intersects(RegMask::IX.union(RegMask::IY)) && !f.save_ix && !f.save_iy,
        "non-pointer Any16 scalars must never steal IX/IY (save_ix={}, save_iy={}, clob={:?})",
        f.save_ix,
        f.save_iy,
        f.clobber_mask
    );
}

#[test]
fn shadow_temporal_gpr_aff_keeps_any8_in_zero_copy_a() {
    // Under `SHADOW_ALL`, an `Any8` temporary copied from `Acc8` and immediately read by
    // `Alu8` surrounded by Main-GPR ops must stay in `A` instead of being pulled into `B`/`C`
    // by `temporal_gpr_aff`.
    let mut f = VmirFunction::new(103, "keep_in_a", "keep_in_a");
    let ptr = f.new_vreg(RegClass::Hl16);
    let cnt = f.new_vreg(RegClass::B8);
    let acc0 = f.new_vreg(RegClass::Acc8);
    let tmp = f.new_vreg(RegClass::Any8);
    let acc1 = f.new_vreg(RegClass::Acc8);
    let ret = f.new_vreg(RegClass::Fixed8(PhysReg8::A));

    f.blocks = vec![
        VmirBlock {
            id: VBlockId(0),
            label: None,
            insts: vec![
                VmirInst::Const16 {
                    dst: ptr,
                    val: SymExpr::Addr(0xC000),
                },
                VmirInst::Const8 { dst: cnt, val: 4 },
            ],
            term: VmirTerm::Jump(VBlockId(1)),
        },
        VmirBlock {
            id: VBlockId(1),
            label: None,
            insts: vec![
                VmirInst::LoadInd8 {
                    dst: acc0,
                    base: ptr,
                    disp: 0,
                },
                VmirInst::Mov8 {
                    dst: tmp,
                    src: acc0,
                },
                VmirInst::Inc16 { dst: ptr, src: ptr },
                VmirInst::Mov8 {
                    dst: acc1,
                    src: tmp,
                },
                VmirInst::Alu8 {
                    op: AluOp8::Xor,
                    dst: Some(acc1),
                    lhs: acc1,
                    rhs: VOp8::Imm(0x55),
                },
                VmirInst::StoreInd8 {
                    base: ptr,
                    disp: 0,
                    src: VOp8::VReg(acc1),
                },
            ],
            term: VmirTerm::Djnz {
                counter_in: cnt,
                counter_out: cnt,
                target: VBlockId(1),
                fallthrough: VBlockId(2),
            },
        },
        VmirBlock {
            id: VBlockId(2),
            label: None,
            insts: vec![VmirInst::Mov8 {
                dst: ret,
                src: acc1,
            }],
            term: VmirTerm::Ret {
                cond: None,
                vals: vec![(ret, PhysLoc::Reg8(PhysReg8::A))],
            },
        },
    ];

    let cfg = RegAllocConfig {
        has_index_regs: true,
        reserved_ix: false,
        save_ix_if_used: false,
        reserved_iy: false,
        save_iy_if_used: false,
        allowed_shadow_mask: RegMask::SHADOW_ALL,
        strategy: crate::vmir::regalloc::AllocStrategy::default(),
    };
    let stats = allocate_vregs(&mut f, &cfg).expect("alloc");
    assert_eq!(stats.spills, 0);
    assert_eq!(
        f.allocated[&tmp],
        PhysLoc::Reg8(PhysReg8::A),
        "Any8 temporary with zero-copy A affinity must stay in A, got {:?}",
        f.allocated[&tmp]
    );
}

#[test]
fn gpr8_avoids_stealing_sole_surviving_pair_of_uncolored_bcde16() {
    // Reproduces the 16-bit DJNZ multiply-loop interference graph: `hl` in `HL`, `cnt` in `B`,
    // `nb_hi` in `A`, `de` (`BcDe16`) with `BC` blocked by `cnt`, and `nb_lo` (`Gpr8`) with
    // entry copy affinity to `E` (from `src_e`). `nb_lo` has higher loop weight than `de` so
    // it colors first; `fatal_for_uncolored_16` must steer `nb_lo` into `C` so `de` keeps `DE`
    // with zero spills.
    let mut f = VmirFunction::new(105, "djnz_mul_guard", "djnz_mul_guard");
    let src_e = f.new_vreg(RegClass::Fixed8(PhysReg8::E));
    let wide_in = f.new_vreg(RegClass::Fixed16(PhysReg16::HL));
    let de = f.new_vreg(RegClass::BcDe16);
    let nb_hi = f.new_vreg(RegClass::Fixed8(PhysReg8::A));
    let nb_lo = f.new_vreg(RegClass::Gpr8);
    let hl = f.new_vreg(RegClass::Hl16);
    let cnt = f.new_vreg(RegClass::B8);
    let ret = f.new_vreg(RegClass::Fixed16(PhysReg16::HL));
    f.entry_params = vec![
        (wide_in, PhysLoc::Reg16(PhysReg16::HL)),
        (src_e, PhysLoc::Reg8(PhysReg8::E)),
    ];
    f.blocks = vec![
        VmirBlock {
            id: VBlockId(0),
            label: None,
            insts: vec![
                VmirInst::Mov8 {
                    dst: nb_lo,
                    src: src_e,
                },
                VmirInst::Const8 { dst: nb_hi, val: 1 },
                VmirInst::Mov16 {
                    dst: de,
                    src: wide_in,
                },
                VmirInst::Const16 {
                    dst: hl,
                    val: SymExpr::Addr(0),
                },
                VmirInst::Const8 { dst: cnt, val: 16 },
            ],
            term: VmirTerm::Jump(VBlockId(1)),
        },
        VmirBlock {
            id: VBlockId(1),
            label: None,
            insts: vec![
                VmirInst::Add16 {
                    dst: hl,
                    lhs: hl,
                    rhs: hl,
                },
                VmirInst::Shift8 {
                    op: ShiftOp::Sla,
                    dst: nb_lo,
                    src: nb_lo,
                },
                VmirInst::Rla {
                    dst: nb_hi,
                    src: nb_hi,
                },
            ],
            term: VmirTerm::CondJump {
                cond: Cond::NC,
                then_bb: VBlockId(3),
                else_bb: VBlockId(2),
            },
        },
        VmirBlock {
            id: VBlockId(2),
            label: None,
            insts: vec![VmirInst::Add16 {
                dst: hl,
                lhs: hl,
                rhs: de,
            }],
            term: VmirTerm::Jump(VBlockId(3)),
        },
        VmirBlock {
            id: VBlockId(3),
            label: None,
            insts: vec![],
            term: VmirTerm::Djnz {
                counter_in: cnt,
                counter_out: cnt,
                target: VBlockId(1),
                fallthrough: VBlockId(4),
            },
        },
        VmirBlock {
            id: VBlockId(4),
            label: None,
            insts: vec![VmirInst::Mov16 { dst: ret, src: hl }],
            term: VmirTerm::Ret {
                cond: None,
                vals: vec![(ret, PhysLoc::Reg16(PhysReg16::HL))],
            },
        },
    ];
    let cfg = RegAllocConfig {
        has_index_regs: true,
        reserved_ix: false,
        save_ix_if_used: false,
        reserved_iy: false,
        save_iy_if_used: false,
        allowed_shadow_mask: RegMask::NONE,
        strategy: crate::vmir::regalloc::AllocStrategy::default(),
    };
    let stats = allocate_vregs(&mut f, &cfg).expect("alloc");
    assert_eq!(stats.spills, 0, "must keep full 16-bit loop spill-free");
    assert_eq!(f.allocated[&de], PhysLoc::Reg16(PhysReg16::DE));
    assert_eq!(f.allocated[&nb_lo], PhysLoc::Reg8(PhysReg8::C));
}

#[test]
fn gpr8_avoids_hl_for_ptr16_and_aligns_pair_halves() {
    // 1. Loop-carried 8-bit counter interfering with `DE` and `Ptr16` must choose `C`/`B`
    //    rather than stealing `H`/`L` and pushing the `Ptr16` store into `IX`.
    let mut f = VmirFunction::new(106, "hl_protect", "hl_protect");
    let iv = f.new_vreg(RegClass::Gpr8);
    let base = f.new_vreg(RegClass::BcDe16);
    let ptr = f.new_vreg(RegClass::Ptr16);
    let val = f.new_vreg(RegClass::Acc8);
    let ret = f.new_vreg(RegClass::Fixed8(PhysReg8::A));
    f.blocks = vec![
        VmirBlock {
            id: VBlockId(0),
            label: None,
            insts: vec![
                VmirInst::Const8 { dst: iv, val: 0 },
                VmirInst::Const16 {
                    dst: base,
                    val: SymExpr::Addr(0xC000),
                },
            ],
            term: VmirTerm::Jump(VBlockId(1)),
        },
        VmirBlock {
            id: VBlockId(1),
            label: None,
            insts: vec![
                VmirInst::Const16 {
                    dst: ptr,
                    val: SymExpr::Addr(0xC010),
                },
                VmirInst::Add16 {
                    dst: ptr,
                    lhs: ptr,
                    rhs: base,
                },
                VmirInst::Mov8 { dst: val, src: iv },
                VmirInst::StoreInd8 {
                    base: ptr,
                    disp: 0,
                    src: VOp8::VReg(val),
                },
                VmirInst::Inc8 { dst: iv, src: iv },
                VmirInst::Alu8 {
                    op: AluOp8::Cp,
                    dst: None,
                    lhs: val,
                    rhs: VOp8::Imm(4),
                },
            ],
            term: VmirTerm::CondJump {
                cond: Cond::C,
                then_bb: VBlockId(1),
                else_bb: VBlockId(2),
            },
        },
        VmirBlock {
            id: VBlockId(2),
            label: None,
            insts: vec![VmirInst::Mov8 { dst: ret, src: iv }],
            term: VmirTerm::Ret {
                cond: None,
                vals: vec![(ret, PhysLoc::Reg8(PhysReg8::A))],
            },
        },
    ];
    let cfg = RegAllocConfig {
        has_index_regs: true,
        reserved_ix: false,
        save_ix_if_used: true,
        reserved_iy: false,
        save_iy_if_used: true,
        allowed_shadow_mask: RegMask::NONE,
        strategy: crate::vmir::regalloc::AllocStrategy::default(),
    };
    let stats = allocate_vregs(&mut f, &cfg).expect("alloc");
    assert_eq!(stats.spills, 0);
    assert_eq!(
        f.allocated[&ptr],
        PhysLoc::Reg16(PhysReg16::HL),
        "Ptr16 must stay in HL, got {:?} (iv={:?}, base={:?})",
        f.allocated[&ptr],
        f.allocated[&iv],
        f.allocated[&base]
    );

    // 2. PairSplit -> Shift8 -> PairJoin must align `hi`/`lo` to a legal `(hi, lo)` pair
    //    (e.g. `(D, E)`), never reversed `(E, D)` which forbids `DE` and touches `BC`.
    let mut g = VmirFunction::new(107, "pair_align", "pair_align");
    let x_in = g.new_vreg(RegClass::Any16);
    let hi = g.new_vreg(RegClass::Gpr8);
    let lo = g.new_vreg(RegClass::Gpr8);
    let out = g.new_vreg(RegClass::Gpr16);
    g.entry_params = vec![(x_in, PhysLoc::Reg16(PhysReg16::DE))];
    g.blocks = vec![VmirBlock {
        id: VBlockId(0),
        label: None,
        insts: vec![
            VmirInst::PairSplit { hi, lo, src: x_in },
            VmirInst::Shift8 {
                op: ShiftOp::Sra,
                dst: hi,
                src: hi,
            },
            VmirInst::Shift8 {
                op: ShiftOp::Rr,
                dst: lo,
                src: lo,
            },
            VmirInst::Shift8 {
                op: ShiftOp::Sra,
                dst: hi,
                src: hi,
            },
            VmirInst::Shift8 {
                op: ShiftOp::Rr,
                dst: lo,
                src: lo,
            },
            VmirInst::PairJoin { dst: out, hi, lo },
            VmirInst::StoreMem16 {
                addr: SymExpr::Addr(0xC000),
                src: out,
            },
        ],
        term: VmirTerm::Ret {
            cond: None,
            vals: vec![],
        },
    }];
    let stats2 = allocate_vregs(&mut g, &cfg).expect("alloc pair_align");
    assert_eq!(stats2.spills, 0);
    assert_eq!(g.allocated[&hi], PhysLoc::Reg8(PhysReg8::D));
    assert_eq!(g.allocated[&lo], PhysLoc::Reg8(PhysReg8::E));
    assert_eq!(g.allocated[&out], PhysLoc::Reg16(PhysReg16::DE));
}

#[test]
fn nested_djnz_spills_outer_b8_and_keeps_inner_b8_in_b() {
    // 3-deep nested `Djnz` loops under `--no-shadow-regs`: colder outer/middle `B8` counters
    // MUST spill themselves rather than evicting the hotter innermost `B8` counter out of `B`.
    let mut f = VmirFunction::new(108, "nested_djnz_b8", "nested_djnz_b8");
    let cnt_outer = f.new_vreg(RegClass::B8);
    let cnt_mid = f.new_vreg(RegClass::B8);
    let cnt_inner = f.new_vreg(RegClass::B8);
    let acc = f.new_vreg(RegClass::Acc8);
    let ret = f.new_vreg(RegClass::Fixed8(PhysReg8::A));

    f.blocks = vec![
        VmirBlock {
            id: VBlockId(0),
            label: None,
            insts: vec![
                VmirInst::Const8 { dst: acc, val: 0 },
                VmirInst::Const8 {
                    dst: cnt_outer,
                    val: 3,
                },
            ],
            term: VmirTerm::Jump(VBlockId(1)),
        },
        VmirBlock {
            id: VBlockId(1),
            label: None,
            insts: vec![VmirInst::Const8 {
                dst: cnt_mid,
                val: 4,
            }],
            term: VmirTerm::Jump(VBlockId(2)),
        },
        VmirBlock {
            id: VBlockId(2),
            label: None,
            insts: vec![VmirInst::Const8 {
                dst: cnt_inner,
                val: 8,
            }],
            term: VmirTerm::Jump(VBlockId(3)),
        },
        VmirBlock {
            id: VBlockId(3),
            label: None,
            insts: vec![VmirInst::Alu8 {
                op: AluOp8::Add,
                dst: Some(acc),
                lhs: acc,
                rhs: VOp8::Imm(1),
            }],
            term: VmirTerm::Djnz {
                counter_in: cnt_inner,
                counter_out: cnt_inner,
                target: VBlockId(3),
                fallthrough: VBlockId(4),
            },
        },
        VmirBlock {
            id: VBlockId(4),
            label: None,
            insts: vec![],
            term: VmirTerm::Djnz {
                counter_in: cnt_mid,
                counter_out: cnt_mid,
                target: VBlockId(2),
                fallthrough: VBlockId(5),
            },
        },
        VmirBlock {
            id: VBlockId(5),
            label: None,
            insts: vec![],
            term: VmirTerm::Djnz {
                counter_in: cnt_outer,
                counter_out: cnt_outer,
                target: VBlockId(1),
                fallthrough: VBlockId(6),
            },
        },
        VmirBlock {
            id: VBlockId(6),
            label: None,
            insts: vec![VmirInst::Mov8 { dst: ret, src: acc }],
            term: VmirTerm::Ret {
                cond: None,
                vals: vec![(ret, PhysLoc::Reg8(PhysReg8::A))],
            },
        },
    ];

    let cfg = RegAllocConfig {
        has_index_regs: true,
        reserved_ix: false,
        save_ix_if_used: true,
        reserved_iy: false,
        save_iy_if_used: true,
        allowed_shadow_mask: RegMask::NONE,
        strategy: crate::vmir::regalloc::AllocStrategy::default(),
    };
    let stats = allocate_vregs(&mut f, &cfg).expect("alloc nested_djnz_b8");
    assert!(
        stats.spills >= 2,
        "outer and middle B8 counters must spill under --no-shadow-regs"
    );
    match &f.blocks[3].term {
        VmirTerm::Djnz {
            counter_in,
            counter_out,
            ..
        } => {
            assert_eq!(
                f.allocated[counter_in],
                PhysLoc::Reg8(PhysReg8::B),
                "innermost loop counter must stay in B"
            );
            assert_eq!(f.allocated[counter_out], PhysLoc::Reg8(PhysReg8::B));
        }
        other => panic!("innermost loop must preserve Djnz terminator, got {other:?}"),
    }
    assert!(
        matches!(f.blocks[4].term, VmirTerm::CondJump { cond: Cond::NZ, .. }),
        "middle loop Djnz must be the one spilled, got {:?}",
        f.blocks[4].term
    );
    assert!(
        matches!(f.blocks[5].term, VmirTerm::CondJump { cond: Cond::NZ, .. }),
        "outer loop Djnz must be the one spilled, got {:?}",
        f.blocks[5].term
    );
}

#[test]
fn unspillable_ptr16_avoids_evicting_live_hl16_in_loop() {
    // An unspillable `Ptr16` temporary (as inserted by `spill.rs` when `hl_busy`) interfering
    // with a live loop-carried `Hl16` must pick free `IX`/`IY` rather than stealing `HL` and
    // forcing the live `Hl16` to spill.
    let build_fn = || {
        let mut f = VmirFunction::new(109, "unsp_ptr16_hl", "unsp_ptr16_hl");
        let slot = f.new_frame_slot(1, FrameSlotKind::Spill, "s", false);
        let hl_acc = f.new_vreg(RegClass::Hl16);
        let step = f.new_vreg(RegClass::BcDe16);
        let cnt = f.new_vreg(RegClass::B8);
        let sp_ptr = f.new_unspillable_vreg(RegClass::Ptr16);
        let ret = f.new_vreg(RegClass::Fixed16(PhysReg16::HL));
        f.blocks = vec![
            VmirBlock {
                id: VBlockId(0),
                label: None,
                insts: vec![
                    VmirInst::Const16 {
                        dst: hl_acc,
                        val: SymExpr::Addr(0),
                    },
                    VmirInst::Const16 {
                        dst: step,
                        val: SymExpr::Addr(3),
                    },
                    VmirInst::Const8 { dst: cnt, val: 8 },
                ],
                term: VmirTerm::Jump(VBlockId(1)),
            },
            VmirBlock {
                id: VBlockId(1),
                label: None,
                insts: vec![
                    VmirInst::FrameAddr {
                        dst: sp_ptr,
                        slot,
                        offset: 0,
                    },
                    VmirInst::StoreInd8 {
                        base: sp_ptr,
                        disp: 0,
                        src: VOp8::Imm(7),
                    },
                    VmirInst::Add16 {
                        dst: hl_acc,
                        lhs: hl_acc,
                        rhs: step,
                    },
                ],
                term: VmirTerm::Djnz {
                    counter_in: cnt,
                    counter_out: cnt,
                    target: VBlockId(1),
                    fallthrough: VBlockId(2),
                },
            },
            VmirBlock {
                id: VBlockId(2),
                label: None,
                insts: vec![VmirInst::Mov16 {
                    dst: ret,
                    src: hl_acc,
                }],
                term: VmirTerm::Ret {
                    cond: None,
                    vals: vec![(ret, PhysLoc::Reg16(PhysReg16::HL))],
                },
            },
        ];
        (f, hl_acc, sp_ptr)
    };

    // 1. With IX/IY available (even when callee-saved), `sp_ptr` picks IX/IY and `hl_acc` keeps HL
    //    with zero spills.
    let (mut f, hl_acc, sp_ptr) = build_fn();
    let cfg = RegAllocConfig {
        has_index_regs: true,
        reserved_ix: false,
        save_ix_if_used: true,
        reserved_iy: false,
        save_iy_if_used: true,
        allowed_shadow_mask: RegMask::NONE,
        strategy: crate::vmir::regalloc::AllocStrategy::default(),
    };
    let stats = allocate_vregs(&mut f, &cfg).expect("alloc with IX/IY");
    assert_eq!(stats.spills, 0, "live Hl16 in loop must not be evicted");
    assert_eq!(f.allocated[&hl_acc], PhysLoc::Reg16(PhysReg16::HL));
    assert!(
        matches!(
            f.allocated[&sp_ptr],
            PhysLoc::Reg16(PhysReg16::IX | PhysReg16::IY)
        ),
        "unspillable Ptr16 temp must pick IX/IY over HL, got {:?}",
        f.allocated[&sp_ptr]
    );

    // 2. When neither IX nor IY is available, HL remains legal and allocation still succeeds.
    let (mut f_no_idx, _, sp_ptr2) = build_fn();
    let cfg_no_idx = RegAllocConfig {
        has_index_regs: true,
        reserved_ix: true,
        save_ix_if_used: false,
        reserved_iy: true,
        save_iy_if_used: false,
        allowed_shadow_mask: RegMask::NONE,
        strategy: crate::vmir::regalloc::AllocStrategy::default(),
    };
    allocate_vregs(&mut f_no_idx, &cfg_no_idx).expect("alloc fallback to HL when IX/IY reserved");
    assert_eq!(f_no_idx.allocated[&sp_ptr2], PhysLoc::Reg16(PhysReg16::HL));
}

#[test]
fn caller_save_bc_retains_loop_b8_and_gpr8_across_clobbering_call() {
    // A loop-carried `B8` DJNZ counter and `Gpr8` accumulator cross a `Call` clobbering
    // `AF, BC, DE, HL` (passing `A` and `E` only). Under `--no-shadow-regs`, Fix 2.3 must
    // caller-save `BC` around the call, allocate `cnt` -> `B` and `acc` -> `C` with 0 spills,
    // pass `verify_vmir`, and lower to `push bc; call ...; pop bc` with `@uses=[a, e]`.
    let mut f = VmirFunction::new(110, "caller_save_bc_loop", "caller_save_bc_loop");
    f.size_mode = true;
    let cnt = f.new_vreg(RegClass::B8);
    let acc = f.new_vreg(RegClass::Gpr8);
    let arg_a = f.new_vreg(RegClass::Any8);
    let arg_e = f.new_vreg(RegClass::Any8);
    let call_res = f.new_vreg(RegClass::Any8);
    let sum_a = f.new_vreg(RegClass::Acc8);
    let ret_a = f.new_vreg(RegClass::Fixed8(PhysReg8::A));

    f.blocks = vec![
        VmirBlock {
            id: VBlockId(0),
            label: None,
            insts: vec![
                VmirInst::Const8 { dst: cnt, val: 8 },
                VmirInst::Const8 { dst: acc, val: 0 },
            ],
            term: VmirTerm::Jump(VBlockId(1)),
        },
        VmirBlock {
            id: VBlockId(1),
            label: None,
            insts: vec![
                VmirInst::Const8 { dst: arg_a, val: 1 },
                VmirInst::Mov8 {
                    dst: arg_e,
                    src: acc,
                },
                VmirInst::Call {
                    target: "step_fn".into(),
                    args: vec![
                        (arg_a, PhysLoc::Reg8(PhysReg8::A)),
                        (arg_e, PhysLoc::Reg8(PhysReg8::E)),
                    ],
                    rets: vec![(call_res, PhysLoc::Reg8(PhysReg8::A))],
                    clobbers: RegMask::MAIN_CALLER_SAVED,
                    caller_save: RegMask::NONE,
                },
                VmirInst::Mov8 {
                    dst: sum_a,
                    src: call_res,
                },
                VmirInst::Alu8 {
                    op: AluOp8::Add,
                    dst: Some(sum_a),
                    lhs: sum_a,
                    rhs: VOp8::VReg(acc),
                },
                VmirInst::Mov8 {
                    dst: acc,
                    src: sum_a,
                },
            ],
            term: VmirTerm::Djnz {
                counter_in: cnt,
                counter_out: cnt,
                target: VBlockId(1),
                fallthrough: VBlockId(2),
            },
        },
        VmirBlock {
            id: VBlockId(2),
            label: None,
            insts: vec![VmirInst::Mov8 {
                dst: ret_a,
                src: acc,
            }],
            term: VmirTerm::Ret {
                cond: None,
                vals: vec![(ret_a, PhysLoc::Reg8(PhysReg8::A))],
            },
        },
    ];

    let cfg = RegAllocConfig::main_only(true, false);
    let stats = allocate_vregs(&mut f, &cfg).expect("alloc caller_save_bc_loop");
    assert_eq!(
        stats.spills, 0,
        "B8 + Gpr8 should avoid RAM spills via BC caller-save"
    );
    assert_eq!(f.allocated[&cnt], PhysLoc::Reg8(PhysReg8::B));
    assert_eq!(f.allocated[&acc], PhysLoc::Reg8(PhysReg8::C));
    assert!(f.live_frame_slots().is_empty(), "expected 0 RAM slots");

    let call_inst = f.blocks[1]
        .insts
        .iter()
        .find(|i| matches!(i, VmirInst::Call { .. }))
        .expect("call present");
    match call_inst {
        VmirInst::Call {
            caller_save,
            clobbers,
            ..
        } => {
            assert_eq!(*caller_save, RegMask::BC);
            assert!(!clobbers.intersects(RegMask::BC));
        }
        _ => unreachable!(),
    }
    super::super::super::verify::verify_vmir(&f, true).expect("verify_vmir");

    let mut asm = crate::lir::LirEmission::new();
    super::super::super::lower::lower_vmir_to_lir(&f, &HashMap::new(), &mut asm)
        .expect("lower_vmir_to_lir");
    let call_line = asm
        .lines()
        .iter()
        .find(|l| {
            matches!(
                l.item,
                crate::lir::LirItem::Inst(crate::lir::LirInst::Call { .. })
            )
        })
        .expect("lowered call line");
    assert_eq!(
        call_line.annotations.uses.as_deref(),
        Some(&[Reg8::A, Reg8::E][..])
    );
    let text = asm.into_text();
    let push_pos = text.find("push bc").expect("missing push bc");
    let call_pos = text.find("call step_fn").expect("missing call step_fn");
    let pop_pos = text.find("pop bc").expect("missing pop bc");
    assert!(
        push_pos < call_pos && call_pos < pop_pos,
        "expected push bc; call step_fn; pop bc:\n{text}"
    );
}

#[test]
fn caller_save_distinguishes_stack_arguments_register_inputs_and_results() {
    let cfg = RegAllocConfig::main_only(true, false);

    // Case 1: Call preceded by `Push16` stack argument must NOT caller-save `BC`.
    let mut f_stack = VmirFunction::new(111, "skip_stack_arg", "skip_stack_arg");
    f_stack.size_mode = true;
    let cnt1 = f_stack.new_vreg(RegClass::B8);
    let acc1 = f_stack.new_vreg(RegClass::Gpr8);
    let st_arg = f_stack.new_vreg(RegClass::Any16);
    let sum1 = f_stack.new_vreg(RegClass::Acc8);
    let ret1 = f_stack.new_vreg(RegClass::Fixed8(PhysReg8::A));
    f_stack.blocks = vec![
        VmirBlock {
            id: VBlockId(0),
            label: None,
            insts: vec![
                VmirInst::Const8 { dst: cnt1, val: 8 },
                VmirInst::Const8 { dst: acc1, val: 1 },
            ],
            term: VmirTerm::Jump(VBlockId(1)),
        },
        VmirBlock {
            id: VBlockId(1),
            label: None,
            insts: vec![
                VmirInst::Const16 {
                    dst: st_arg,
                    val: SymExpr::Addr(0x1234),
                },
                VmirInst::Push16(st_arg),
                VmirInst::Call {
                    target: "stack_callee".into(),
                    args: vec![],
                    rets: vec![],
                    clobbers: RegMask::MAIN_CALLER_SAVED,
                    caller_save: RegMask::NONE,
                },
                VmirInst::Mov8 {
                    dst: sum1,
                    src: acc1,
                },
                VmirInst::Inc8 {
                    dst: sum1,
                    src: sum1,
                },
                VmirInst::Mov8 {
                    dst: acc1,
                    src: sum1,
                },
            ],
            term: VmirTerm::Djnz {
                counter_in: cnt1,
                counter_out: cnt1,
                target: VBlockId(1),
                fallthrough: VBlockId(2),
            },
        },
        VmirBlock {
            id: VBlockId(2),
            label: None,
            insts: vec![VmirInst::Mov8 {
                dst: ret1,
                src: acc1,
            }],
            term: VmirTerm::Ret {
                cond: None,
                vals: vec![(ret1, PhysLoc::Reg8(PhysReg8::A))],
            },
        },
    ];
    allocate_vregs(&mut f_stack, &cfg).expect("alloc skip_stack_arg");
    for inst in &f_stack.blocks[1].insts {
        if let VmirInst::Call { caller_save, .. } = inst {
            assert_eq!(
                *caller_save,
                RegMask::NONE,
                "stack-arg call must never emit BC/DE caller_save"
            );
        }
    }

    // Case 2: PUSH BC after setting C preserves the live DJNZ counter in B.
    let mut f_bc_arg = VmirFunction::new(112, "save_bc_arg", "save_bc_arg");
    f_bc_arg.size_mode = true;
    let cnt2 = f_bc_arg.new_vreg(RegClass::B8);
    let c_arg = f_bc_arg.new_vreg(RegClass::Any8);
    let ret2 = f_bc_arg.new_vreg(RegClass::Fixed8(PhysReg8::A));
    let zero2 = f_bc_arg.new_vreg(RegClass::Acc8);
    f_bc_arg.blocks = vec![
        VmirBlock {
            id: VBlockId(0),
            label: None,
            insts: vec![VmirInst::Const8 { dst: cnt2, val: 8 }],
            term: VmirTerm::Jump(VBlockId(1)),
        },
        VmirBlock {
            id: VBlockId(1),
            label: None,
            insts: vec![
                VmirInst::Const8 { dst: c_arg, val: 5 },
                VmirInst::Call {
                    target: "uses_c_callee".into(),
                    args: vec![(c_arg, PhysLoc::Reg8(PhysReg8::C))],
                    rets: vec![],
                    clobbers: RegMask::MAIN_CALLER_SAVED,
                    caller_save: RegMask::NONE,
                },
            ],
            term: VmirTerm::Djnz {
                counter_in: cnt2,
                counter_out: cnt2,
                target: VBlockId(1),
                fallthrough: VBlockId(2),
            },
        },
        VmirBlock {
            id: VBlockId(2),
            label: None,
            insts: vec![
                VmirInst::Const8 { dst: zero2, val: 0 },
                VmirInst::Mov8 {
                    dst: ret2,
                    src: zero2,
                },
            ],
            term: VmirTerm::Ret {
                cond: None,
                vals: vec![(ret2, PhysLoc::Reg8(PhysReg8::A))],
            },
        },
    ];
    // Consecutive calls reading C require a restore between calls even
    // when no instructions separate the calls.
    let mut adjacent = f_bc_arg.clone();
    let second = adjacent.blocks[1].insts[1].clone();
    adjacent.blocks[1].insts.push(second);
    let vcfg = VmirCfg::build(&adjacent);
    let sites = [(1, 1), (1, 2)].into_iter().collect();
    assert_eq!(
        super::super::compute_caller_save_cost(&adjacent, &vcfg, RegMask::BC, &[], &sites),
        (4, 42 * vcfg.block_weight(1))
    );

    let mut f_ret = f_bc_arg.clone();
    allocate_vregs(&mut f_bc_arg, &cfg).expect("alloc save_bc_arg");
    assert!(f_bc_arg.blocks[1].insts.iter().any(|inst| matches!(
        inst, VmirInst::Call { caller_save, .. } if caller_save.contains(RegMask::BC)
    )));
    assert_eq!(f_bc_arg.allocated[&cnt2], PhysLoc::Reg8(PhysReg8::B));

    // Case 3: POP BC would destroy a result in C, even if B is live.
    let result = f_ret.new_vreg(RegClass::Fixed8(PhysReg8::C));
    let VmirInst::Call { rets, .. } = &mut f_ret.blocks[1].insts[1] else {
        unreachable!()
    };
    rets.push((result, PhysLoc::Reg8(PhysReg8::C)));
    allocate_vregs(&mut f_ret, &cfg).expect("alloc with C result");
    assert!(f_ret.blocks[1].insts.iter().any(|inst| matches!(
        inst, VmirInst::Call { caller_save, .. } if !caller_save.intersects(RegMask::BC)
    )));
}

#[test]
fn trim_unused_call_caller_saves_clears_unneeded_pair_and_restores_clobbers() {
    let mut f = VmirFunction::new(113, "trim_cs", "trim_cs");
    let v_ix = f.new_vreg(RegClass::Fixed16(PhysReg16::IX));
    let v_ret = f.new_vreg(RegClass::Fixed16(PhysReg16::HL));
    f.entry_params.push((v_ix, PhysLoc::Reg16(PhysReg16::IX)));
    f.blocks = vec![VmirBlock {
        id: VBlockId(0),
        label: None,
        insts: vec![
            VmirInst::Call {
                target: "work".into(),
                args: vec![],
                rets: vec![],
                clobbers: RegMask::A.union(RegMask::HL),
                caller_save: RegMask::BC.union(RegMask::DE),
            },
            VmirInst::Mov16 {
                dst: v_ret,
                src: v_ix,
            },
        ],
        term: VmirTerm::Ret {
            cond: None,
            vals: vec![(v_ret, PhysLoc::Reg16(PhysReg16::HL))],
        },
    }];

    let vcfg = VmirCfg::build(&f);
    let liveness = VmirLiveness::compute(&f, &vcfg);
    let mut coloring = HashMap::new();
    coloring.insert(v_ix, PhysLoc::Reg16(PhysReg16::IX));
    coloring.insert(v_ret, PhysLoc::Reg16(PhysReg16::HL));

    super::super::trim_unused_call_caller_saves(&mut f, &vcfg, &liveness, &coloring);
    match &f.blocks[0].insts[0] {
        VmirInst::Call {
            caller_save,
            clobbers,
            ..
        } => {
            assert_eq!(*caller_save, RegMask::NONE);
            assert!(clobbers.contains(RegMask::BC));
            assert!(clobbers.contains(RegMask::DE));
        }
        other => panic!("expected Call, got {other:?}"),
    }
    f.allocated = coloring;
    super::super::super::verify::verify_vmir(&f, true).expect("verify_vmir after trim");
}

#[test]
fn bytes_parked_together_take_the_halves_of_one_pair() {
    let mut f = VmirFunction::new(0, "halves", "halves");
    let [b, e, v] = std::array::from_fn(|_| f.new_vreg(RegClass::Gpr8));
    f.entry_params = vec![
        (b, PhysLoc::Reg8(PhysReg8::B)),
        (e, PhysLoc::Reg8(PhysReg8::E)),
    ];
    f.blocks = vec![VmirBlock {
        id: VBlockId(0),
        label: None,
        insts: vec![
            VmirInst::Mov8 { dst: v, src: e },
            VmirInst::SaveByte(b),
            VmirInst::SaveByte(v),
            VmirInst::RestoreByte(v),
            VmirInst::RestoreByte(b),
        ],
        term: VmirTerm::Ret {
            cond: None,
            vals: vec![
                (b, PhysLoc::Reg8(PhysReg8::B)),
                (v, PhysLoc::Reg8(PhysReg8::C)),
            ],
        },
    }];
    let mut cfg = RegAllocConfig::main_only(true, false);
    cfg.strategy.coalesce = false;
    allocate_vregs(&mut f, &cfg).unwrap();
    let saved: Vec<_> = f.blocks[0]
        .insts
        .iter()
        .filter_map(|i| match i {
            VmirInst::SaveByte(v) => f.allocated.get(v).copied(),
            _ => None,
        })
        .collect();
    let halves = [PhysReg8::B, PhysReg8::C].map(PhysLoc::Reg8);
    assert_eq!(saved, halves, "{:#?}", f.blocks[0].insts);
}

#[test]
fn a_parked_value_can_get_a_ram_home_with_and_without_saved_pairs() {
    let mut cfg = RegAllocConfig::main_only(true, false);
    let tried = |c: &RegAllocConfig| (c.strategy.never_park[0], c.strategy.caller_save);
    let v = VReg(3);
    let next: Vec<_> = cfg.unparked(v).iter().map(tried).collect();
    assert_eq!(next, [(Some(v), true), (Some(v), false)]);
    cfg.strategy.never_park.fill(Some(v));
    assert!(cfg.unparked(VReg(7)).is_empty());
}

#[test]
fn a_stepped_pointer_is_copied_out_of_the_index_register_it_arrives_in() {
    for steps in [0, 4] {
        let mut f = VmirFunction::new(0, "arrive", "arrive");
        let param = f.new_vreg(RegClass::Ptr16);
        let ptr = f.new_vreg(RegClass::Ptr16);
        let byte = f.new_vreg(RegClass::Acc8);
        f.entry_params = vec![(param, PhysLoc::Reg16(PhysReg16::IX))];
        let mut insts = vec![VmirInst::Mov16 {
            dst: ptr,
            src: param,
        }];
        for _ in 0..steps {
            insts.push(VmirInst::StoreInd8 {
                base: ptr,
                disp: 0,
                src: VOp8::VReg(byte),
            });
            insts.push(VmirInst::Inc16 { dst: ptr, src: ptr });
        }
        f.blocks = vec![VmirBlock {
            id: VBlockId(0),
            label: None,
            insts,
            term: VmirTerm::Ret {
                cond: None,
                vals: vec![],
            },
        }];
        let vcfg = VmirCfg::build(&f);
        let kept = copies_outside_ix(&f, &vcfg, &[(ptr, param, 1)], false);
        assert_eq!(kept.is_empty(), steps > 0, "{steps} steps");
    }
}

#[test]
fn a_reload_leaves_a_word_the_last_pair_that_fixed_operands_spare() {
    // `BC` is taken below the reload, so `ptr` can only live in `DE`.
    let mut f = VmirFunction::new(0, "spare", "spare");
    let ptr = f.new_vreg(RegClass::Any16);
    let sum = f.new_vreg(RegClass::Fixed16(PhysReg16::HL));
    let stride = f.new_unspillable_vreg(RegClass::BcDe16);
    let count = f.new_vreg(RegClass::Fixed16(PhysReg16::BC));
    let c16 = |dst, addr| VmirInst::Const16 {
        dst,
        val: SymExpr::Addr(addr),
    };
    f.blocks = vec![VmirBlock {
        id: VBlockId(0),
        label: None,
        insts: vec![
            VmirInst::LoadMem16 {
                dst: ptr,
                addr: SymExpr::Addr(0x8000),
            },
            c16(sum, 0x9000),
            c16(stride, 80),
            VmirInst::Add16 {
                dst: sum,
                lhs: sum,
                rhs: stride,
            },
            c16(count, 8),
        ],
        term: VmirTerm::Ret {
            cond: None,
            vals: vec![
                (ptr, PhysLoc::Reg16(PhysReg16::DE)),
                (sum, PhysLoc::Reg16(PhysReg16::HL)),
                (count, PhysLoc::Reg16(PhysReg16::BC)),
            ],
        },
    }];
    let vcfg = VmirCfg::build(&f);
    let live = VmirLiveness::compute(&f, &vcfg);
    let graph = InterferenceGraph::build(&f, &vcfg, &live);
    for spare in [true, false] {
        let mut cfg = RegAllocConfig::main_only(false, false);
        cfg.strategy.spare_last_pair = spare;
        let (colors, spilled, _, _) = color_graph(&f, &vcfg, &live, &graph, &cfg).unwrap();
        assert_eq!(spilled.is_empty(), spare);
        if spare {
            assert_eq!(colors[&stride], PhysLoc::Reg16(PhysReg16::BC));
            assert_eq!(colors[&ptr], PhysLoc::Reg16(PhysReg16::DE));
        }
    }
}

#[test]
fn a_loop_that_overwrites_b_counts_in_a_register_it_spares() {
    let copy = RegMask::BC.union(RegMask::DE).union(RegMask::HL);
    // What the code in front of the loop overwrites makes no difference.
    for (before, clobbers, kept) in [
        (RegMask::NONE, copy, true),
        (RegMask::A, copy, true),
        (RegMask::A, RegMask::MAIN_CALLER_SAVED, false),
    ] {
        let mut f = VmirFunction::new(0, "count", "count");
        let count = f.new_vreg(RegClass::B8);
        let overwrites = |clobbers| VmirInst::InlineAsm {
            template: "nop".into(),
            uses: vec![],
            defs: vec![],
            clobbers,
        };
        f.blocks = vec![
            VmirBlock {
                id: VBlockId(0),
                label: None,
                insts: vec![VmirInst::Const8 { dst: count, val: 8 }, overwrites(before)],
                term: VmirTerm::Jump(VBlockId(1)),
            },
            VmirBlock {
                id: VBlockId(1),
                label: None,
                insts: vec![overwrites(clobbers)],
                term: VmirTerm::Djnz {
                    counter_in: count,
                    counter_out: count,
                    target: VBlockId(1),
                    fallthrough: VBlockId(2),
                },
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
        let mut cfg = RegAllocConfig::main_only(false, false);
        (cfg.strategy.stack_split, cfg.strategy.caller_save) = (false, false);
        let stats = allocate_vregs(&mut f, &cfg).unwrap();
        assert_eq!(stats.spills == 0, kept);
        let counted = f.blocks[1].insts.iter().find_map(|i| match i {
            VmirInst::Dec8 { dst, .. } => f.allocated.get(dst),
            _ => None,
        });
        assert_eq!(counted, Some(&PhysLoc::Reg8(PhysReg8::A)));
        assert!(matches!(
            f.blocks[1].term,
            VmirTerm::CondJump { cond: Cond::NZ, .. }
        ));
    }
}

#[test]
fn shadow_call_bridge_prefers_stack_split_over_cross_bank_moves() {
    // Depth-0 parameter forwarded across a shadow-clean call via Main GPR moves (`C -> v -> C`):
    // `push bc; call; pop bc` (2B / 21T) beats cross-bank moves to `B'`..`L'` / `A'` (8-12B).
    let mut f = VmirFunction::new(0, "bridge", "bridge");
    f.size_mode = true;
    let p_in = f.new_vreg(RegClass::Fixed8(PhysReg8::C));
    let p_keep = f.new_vreg(RegClass::Gpr8);
    let arg1 = f.new_vreg(RegClass::Fixed8(PhysReg8::A));
    let arg2 = f.new_vreg(RegClass::Fixed8(PhysReg8::C));
    f.entry_params.push((p_in, PhysLoc::Reg8(PhysReg8::C)));
    f.blocks = vec![VmirBlock {
        id: VBlockId(0),
        label: None,
        insts: vec![
            VmirInst::Mov8 {
                dst: p_keep,
                src: p_in,
            },
            VmirInst::Const8 { dst: arg1, val: 1 },
            VmirInst::Call {
                target: "step1".into(),
                args: vec![(arg1, PhysLoc::Reg8(PhysReg8::A))],
                rets: vec![],
                clobbers: RegMask::MAIN_CALLER_SAVED,
                caller_save: RegMask::NONE,
            },
            VmirInst::Mov8 {
                dst: arg2,
                src: p_keep,
            },
            VmirInst::Call {
                target: "step2".into(),
                args: vec![(arg2, PhysLoc::Reg8(PhysReg8::C))],
                rets: vec![],
                clobbers: RegMask::MAIN_CALLER_SAVED,
                caller_save: RegMask::NONE,
            },
        ],
        term: VmirTerm::Ret {
            cond: None,
            vals: vec![],
        },
    }];

    let mut cfg = RegAllocConfig::main_only(true, false);
    cfg.allowed_shadow_mask = RegMask::SHADOW_ALL;
    let stats = allocate_vregs(&mut f, &cfg).expect("alloc bridge");
    assert_eq!(
        stats.shadow_assigned, 0,
        "copy-dominated depth-0 call bridge must stay on Main stack_split instead of shadow bank"
    );
    assert!(
        stats.stack_splits > 0 || stats.offloads > 0,
        "expected stack_split or caller_save to bridge the call, got {stats:?}"
    );
}

#[test]
fn shadow_const16_crossing_call_vetoes_cross_bank_mov16() {
    // A rematerializable `Const16` copied to Main `HL` after a shadow-clean call must veto
    // shadow GPRs (`push rr'; exx; pop hl; exx` = 4B/29T) so `ld hl, imm16` (3B/10T) wins.
    let mut f = VmirFunction::new(0, "const_call", "const_call");
    let c = f.new_vreg(RegClass::Any16);
    let arg = f.new_vreg(RegClass::Fixed16(PhysReg16::HL));
    f.blocks = vec![VmirBlock {
        id: VBlockId(0),
        label: None,
        insts: vec![
            VmirInst::Const16 {
                dst: c,
                val: SymExpr::Addr(0x1234),
            },
            VmirInst::Call {
                target: "clob".into(),
                args: vec![],
                rets: vec![],
                clobbers: RegMask::MAIN_CALLER_SAVED,
                caller_save: RegMask::NONE,
            },
            VmirInst::Mov16 { dst: arg, src: c },
            VmirInst::Call {
                target: "sink".into(),
                args: vec![(arg, PhysLoc::Reg16(PhysReg16::HL))],
                rets: vec![],
                clobbers: RegMask::MAIN_CALLER_SAVED,
                caller_save: RegMask::NONE,
            },
        ],
        term: VmirTerm::Ret {
            cond: None,
            vals: vec![],
        },
    }];

    let mut cfg = RegAllocConfig::main_only(true, false);
    cfg.allowed_shadow_mask = RegMask::SHADOW_ALL;
    let stats = allocate_vregs(&mut f, &cfg).expect("alloc const_call");
    assert_eq!(
        stats.shadow_assigned, 0,
        "rematerializable Const16 crossing a call should rematerialize instead of using shadow bank"
    );
}

#[test]
fn shadow_influenced_tracks_pure_main_vs_shadow_usage() {
    // 1. Trivial pure-Main leaf function: `shadow_influenced` stays `false` even when
    //    `allowed_shadow_mask = SHADOW_ALL`, allowing `compile_best` to skip main-only comparison.
    let mut leaf = VmirFunction::new(0, "leaf", "leaf");
    let a = leaf.new_vreg(RegClass::Fixed8(PhysReg8::A));
    let b = leaf.new_vreg(RegClass::Any8);
    leaf.entry_params.push((a, PhysLoc::Reg8(PhysReg8::A)));
    leaf.blocks = vec![VmirBlock {
        id: VBlockId(0),
        label: None,
        insts: vec![VmirInst::Alu8 {
            op: AluOp8::Add,
            dst: Some(b),
            lhs: a,
            rhs: VOp8::Imm(1),
        }],
        term: VmirTerm::Ret {
            cond: None,
            vals: vec![(b, PhysLoc::Reg8(PhysReg8::A))],
        },
    }];
    let mut cfg = RegAllocConfig::main_only(true, false);
    cfg.allowed_shadow_mask = RegMask::SHADOW_ALL;
    let leaf_stats = allocate_vregs(&mut leaf, &cfg).expect("alloc leaf");
    assert!(!leaf_stats.shadow_influenced);
    assert_eq!(leaf_stats.shadow_assigned, 0);

    // 2. Multi-call `A -> A'` bridge in default (speed) mode: `A'` is allowed (`access_cnt > 3`)
    //    and sets `shadow_influenced = true` and `shadow_assigned > 0`.
    let mut a_bridge = VmirFunction::new(1, "a_bridge", "a_bridge");
    let pin = a_bridge.new_vreg(RegClass::Fixed8(PhysReg8::A));
    let kept = a_bridge.new_vreg(RegClass::Any8);
    let u1 = a_bridge.new_vreg(RegClass::Fixed8(PhysReg8::A));
    let u2 = a_bridge.new_vreg(RegClass::Fixed8(PhysReg8::A));
    let ret = a_bridge.new_vreg(RegClass::Fixed8(PhysReg8::A));
    a_bridge
        .entry_params
        .push((pin, PhysLoc::Reg8(PhysReg8::A)));
    a_bridge.blocks = vec![VmirBlock {
        id: VBlockId(0),
        label: None,
        insts: vec![
            VmirInst::Mov8 {
                dst: kept,
                src: pin,
            },
            VmirInst::Mov8 { dst: u1, src: kept },
            VmirInst::Call {
                target: "leaf_a".into(),
                args: vec![(u1, PhysLoc::Reg8(PhysReg8::A))],
                rets: vec![],
                clobbers: RegMask::MAIN_CALLER_SAVED,
                caller_save: RegMask::NONE,
            },
            VmirInst::Mov8 { dst: u2, src: kept },
            VmirInst::Call {
                target: "leaf_b".into(),
                args: vec![(u2, PhysLoc::Reg8(PhysReg8::A))],
                rets: vec![],
                clobbers: RegMask::MAIN_CALLER_SAVED,
                caller_save: RegMask::NONE,
            },
            VmirInst::Mov8 {
                dst: ret,
                src: kept,
            },
        ],
        term: VmirTerm::Ret {
            cond: None,
            vals: vec![(ret, PhysLoc::Reg8(PhysReg8::A))],
        },
    }];
    let br_stats = allocate_vregs(&mut a_bridge, &cfg).expect("alloc a_bridge");
    assert!(br_stats.shadow_influenced);
    assert!(br_stats.shadow_assigned > 0);

    // 3. `ShadowScope::LoopsOnly` and `shadow_over_calls = false` both forbid shadow allocation
    //    for this depth-0 call-crossing bridge while keeping allocation valid.
    for (scope, over_calls) in [
        (ShadowScope::LoopsOnly, true),
        (ShadowScope::OuterOnly, true),
        (ShadowScope::All, false),
    ] {
        let mut restricted = VmirFunction::new(2, "a_bridge_r", "a_bridge_r");
        let pin = restricted.new_vreg(RegClass::Fixed8(PhysReg8::A));
        let kept = restricted.new_vreg(RegClass::Any8);
        let u1 = restricted.new_vreg(RegClass::Fixed8(PhysReg8::A));
        let u2 = restricted.new_vreg(RegClass::Fixed8(PhysReg8::A));
        let ret = restricted.new_vreg(RegClass::Fixed8(PhysReg8::A));
        restricted
            .entry_params
            .push((pin, PhysLoc::Reg8(PhysReg8::A)));
        restricted.blocks = vec![VmirBlock {
            id: VBlockId(0),
            label: None,
            insts: vec![
                VmirInst::Mov8 {
                    dst: kept,
                    src: pin,
                },
                VmirInst::Mov8 { dst: u1, src: kept },
                VmirInst::Call {
                    target: "leaf_a".into(),
                    args: vec![(u1, PhysLoc::Reg8(PhysReg8::A))],
                    rets: vec![],
                    clobbers: RegMask::MAIN_CALLER_SAVED,
                    caller_save: RegMask::NONE,
                },
                VmirInst::Mov8 { dst: u2, src: kept },
                VmirInst::Call {
                    target: "leaf_b".into(),
                    args: vec![(u2, PhysLoc::Reg8(PhysReg8::A))],
                    rets: vec![],
                    clobbers: RegMask::MAIN_CALLER_SAVED,
                    caller_save: RegMask::NONE,
                },
                VmirInst::Mov8 {
                    dst: ret,
                    src: kept,
                },
            ],
            term: VmirTerm::Ret {
                cond: None,
                vals: vec![(ret, PhysLoc::Reg8(PhysReg8::A))],
            },
        }];
        let mut rcfg = cfg;
        rcfg.strategy.shadow_scope = scope;
        rcfg.strategy.shadow_over_calls = over_calls;
        let rstats = allocate_vregs(&mut restricted, &rcfg).expect("alloc restricted");
        assert_eq!(
            rstats.shadow_assigned, 0,
            "scope={scope:?}, over_calls={over_calls} must block depth-0 call shadow"
        );
    }
}

#[test]
fn raw_clobber_mask_preserves_caller_save_for_bank_plan() {
    let mut f = VmirFunction::new(0, "raw_clob", "raw_clob");
    let v = f.new_vreg(RegClass::Any8);
    let ret = f.new_vreg(RegClass::Fixed8(PhysReg8::A));
    f.entry_params.push((v, PhysLoc::Reg8(PhysReg8::B)));
    f.blocks.push(VmirBlock {
        id: VBlockId(0),
        label: None,
        insts: vec![
            VmirInst::Call {
                target: "callee".into(),
                args: vec![],
                rets: vec![],
                clobbers: RegMask(RegMask::MAIN_CALLER_SAVED.0 & !RegMask::BC.0),
                caller_save: RegMask::BC,
            },
            VmirInst::Mov8 { dst: ret, src: v },
        ],
        term: VmirTerm::Ret {
            cond: None,
            vals: vec![(ret, PhysLoc::Reg8(PhysReg8::A))],
        },
    });
    let vcfg = VmirCfg::build(&f);
    let liveness = VmirLiveness::compute(&f, &vcfg);
    let graph = InterferenceGraph::build(&f, &vcfg, &liveness);
    assert!(
        !graph.clobber_mask[v.0 as usize].intersects(RegMask::BC),
        "BC is saved by caller_save, so clobber_mask excludes BC"
    );
    assert!(
        graph.raw_clobber_mask[v.0 as usize].contains(RegMask::MAIN_CALLER_SAVED),
        "raw_clobber_mask must still retain BC so BankPlan recognizes call-clobbered values"
    );
}

#[test]
fn neighbor_shadow_coalesce_and_depth0_loops_only_fire_appropriately() {
    use super::super::RegAllocStats;
    let mut cfg = RegAllocConfig::main_only(true, false);
    cfg.allowed_shadow_mask = RegMask::SHADOW_ALL;

    // Depth-0-only shadow (no loop shadow) must still trigger `neighbor(15)` (`LoopsOnly`).
    let d0_only = RegAllocStats {
        shadow_assigned: 1,
        shadow_influenced: true,
        has_depth0_shadow: true,
        has_loop_shadow: false,
        ..RegAllocStats::default()
    };
    let n15 = cfg
        .neighbor(15, &d0_only)
        .expect("LoopsOnly must fire for depth-0-only shadow");
    assert_eq!(n15.strategy.shadow_scope, ShadowScope::LoopsOnly);

    // `shadow_assigned == 0 && shadow_influenced` triggers `neighbor(20)` with Main-width
    // coalescing (`shadow_coalesce = false`) + `LoopsOnly`.
    let ass0_inf = RegAllocStats {
        shadow_assigned: 0,
        shadow_influenced: true,
        ..RegAllocStats::default()
    };
    let n20 = cfg
        .neighbor(20, &ass0_inf)
        .expect("neighbor(20) must fire when shadow influenced an ass==0 allocation");
    assert!(!n20.strategy.shadow_coalesce);
    assert_eq!(n20.strategy.shadow_scope, ShadowScope::LoopsOnly);
}
