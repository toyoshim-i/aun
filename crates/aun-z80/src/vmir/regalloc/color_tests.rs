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
