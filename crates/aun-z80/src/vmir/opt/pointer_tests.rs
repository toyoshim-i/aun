//! Unit tests for the pointer and field rewrites.

use super::*;

fn access(base: VReg, disp: i8) -> VmirInst {
    VmirInst::StoreInd8 {
        base,
        disp,
        src: VOp8::Imm(1),
    }
}

fn add_const(dst: VReg, src: VReg, k: VReg, val: u16) -> [VmirInst; 3] {
    [
        VmirInst::Mov16 { dst, src },
        VmirInst::Const16 {
            dst: k,
            val: SymExpr::Addr(val),
        },
        VmirInst::Add16 {
            dst,
            lhs: dst,
            rhs: k,
        },
    ]
}

fn block(id: u32, insts: Vec<VmirInst>, term: VmirTerm) -> VmirBlock {
    VmirBlock {
        id: VBlockId(id),
        label: None,
        insts,
        term,
    }
}

const RET: VmirTerm = VmirTerm::Ret {
    cond: None,
    vals: vec![],
};

fn disps(func: &VmirFunction) -> Vec<i8> {
    func.blocks
        .iter()
        .flat_map(|bb| &bb.insts)
        .filter_map(|i| match i {
            VmirInst::StoreInd8 { disp, .. } => Some(*disp),
            _ => None,
        })
        .collect()
}

fn count(func: &VmirFunction, f: impl Fn(&VmirInst) -> bool) -> usize {
    func.blocks
        .iter()
        .flat_map(|bb| &bb.insts)
        .filter(|i| f(i))
        .count()
}

#[test]
fn cursor_walks_fields_and_far_derived_pointers() {
    let mut f = VmirFunction::new(0, "walk", "walk");
    let p = f.new_vreg(RegClass::Any16);
    let q = f.new_vreg(RegClass::Ptr16);
    let k = f.new_vreg(RegClass::BcDe16);
    f.entry_params.push((p, PhysLoc::Reg16(PhysReg16::HL)));
    let mut insts = vec![access(p, 0), access(p, 1)];
    insts.extend(add_const(q, p, k, 300));
    insts.extend([access(q, 0), access(q, 1), access(q, 2)]);
    f.blocks = vec![block(0, insts, RET)];
    pointer::walk_fields_with_cursor(&mut f);
    assert_eq!(disps(&f), [0; 5]);
    assert_eq!(count(&f, |i| matches!(i, VmirInst::Inc16 { .. })), 3);
    // One far step of 300 - 1 replaces the separate pointer.
    assert_eq!(
        count(&f, |i| matches!(
            i,
            VmirInst::Const16 {
                val: SymExpr::Addr(299),
                ..
            }
        )),
        1
    );
}

#[test]
fn cursor_continues_only_into_blocks_with_one_predecessor() {
    let build = |second_pred: bool| {
        let mut f = VmirFunction::new(0, "tree", "tree");
        let p = f.new_vreg(RegClass::Any16);
        let c = f.new_vreg(RegClass::Any8);
        f.entry_params.push((p, PhysLoc::Reg16(PhysReg16::HL)));
        f.entry_params.push((c, PhysLoc::Reg8(PhysReg8::E)));
        let test = |v| VmirInst::Bit {
            bit: 0,
            target: VOp8::VReg(v),
        };
        let branch = |then_bb: u32, else_bb: u32| VmirTerm::CondJump {
            cond: Cond::NZ,
            then_bb: VBlockId(then_bb),
            else_bb: VBlockId(else_bb),
        };
        f.blocks = vec![
            block(0, vec![access(p, 1), test(c)], branch(1, 2)),
            block(
                1,
                vec![access(p, 2)],
                if second_pred {
                    VmirTerm::Jump(VBlockId(2))
                } else {
                    RET
                },
            ),
            block(2, vec![access(p, 3)], RET),
        ];
        pointer::walk_fields_with_cursor(&mut f);
        disps(&f)
    };
    assert_eq!(build(false), [0, 0, 0]);
    assert_eq!(build(true), [1, 2, 3]);
}

#[test]
fn cursor_leaves_pointers_with_other_uses_alone() {
    let mut f = VmirFunction::new(0, "escape", "escape");
    let p = f.new_vreg(RegClass::Any16);
    f.entry_params.push((p, PhysLoc::Reg16(PhysReg16::HL)));
    f.blocks = vec![block(
        0,
        vec![access(p, 0), access(p, 1)],
        VmirTerm::Ret {
            cond: None,
            vals: vec![(p, PhysLoc::Reg16(PhysReg16::HL))],
        },
    )];
    pointer::walk_fields_with_cursor(&mut f);
    assert_eq!(disps(&f), [0, 1]);
}

#[test]
fn private_fields_become_registers_unless_the_address_escapes() {
    let build = |escapes: bool| {
        let mut f = VmirFunction::new(0, "fields", "fields");
        let s = f.new_frame_slot(2, FrameSlotKind::Local(0), "s", true);
        let [a, b] = std::array::from_fn(|_| f.new_vreg(RegClass::Acc8));
        let addr = f.new_vreg(RegClass::Any16);
        let mut insts = vec![
            VmirInst::Const8 { dst: a, val: 7 },
            VmirInst::StoreFrame8 {
                slot: s,
                offset: 1,
                src: a,
            },
        ];
        if escapes {
            insts.push(VmirInst::FrameAddr {
                dst: addr,
                slot: s,
                offset: 0,
            });
        }
        insts.push(VmirInst::LoadFrame8 {
            dst: b,
            slot: s,
            offset: 1,
        });
        f.blocks = vec![block(
            0,
            insts,
            VmirTerm::Ret {
                cond: None,
                vals: vec![(b, PhysLoc::Reg8(PhysReg8::A))],
            },
        )];
        fields::promote_private_frame_fields(&mut f);
        count(&f, |i| i.referenced_frame_slot().is_some())
    };
    assert_eq!(build(false), 0);
    assert_eq!(build(true), 3);
}

#[test]
fn incoming_memory_params_stay_in_their_slot() {
    let mut f = VmirFunction::new(0, "param", "param");
    let s = f.new_frame_slot(1, FrameSlotKind::Local(0), "s", true);
    let v = f.new_vreg(RegClass::Acc8);
    f.blocks = vec![block(
        0,
        vec![VmirInst::LoadFrame8 {
            dst: v,
            slot: s,
            offset: 0,
        }],
        VmirTerm::Ret {
            cond: None,
            vals: vec![(v, PhysLoc::Reg8(PhysReg8::A))],
        },
    )];
    fields::promote_private_frame_fields(&mut f);
    assert_eq!(count(&f, |i| matches!(i, VmirInst::LoadFrame8 { .. })), 1);
}

#[test]
fn absolute_difference_negates_one_subtraction() {
    let mut f = VmirFunction::new(0, "dist", "dist");
    let [x, y] = std::array::from_fn(|_| f.new_vreg(RegClass::Any8));
    let [c, a1, d1, a2, d2] = std::array::from_fn(|_| f.new_vreg(RegClass::Acc8));
    f.entry_params.push((x, PhysLoc::Reg8(PhysReg8::A)));
    f.entry_params.push((y, PhysLoc::Reg8(PhysReg8::E)));
    let sub = |t, l, r, d| {
        vec![
            VmirInst::Mov8 { dst: t, src: l },
            VmirInst::Alu8 {
                op: AluOp8::Sub,
                dst: Some(d),
                lhs: t,
                rhs: VOp8::VReg(r),
            },
        ]
    };
    let ret = |v| VmirTerm::Ret {
        cond: None,
        vals: vec![(v, PhysLoc::Reg8(PhysReg8::A))],
    };
    f.blocks = vec![
        block(
            0,
            vec![
                VmirInst::Mov8 { dst: c, src: x },
                VmirInst::Alu8 {
                    op: AluOp8::Cp,
                    dst: None,
                    lhs: c,
                    rhs: VOp8::VReg(y),
                },
            ],
            VmirTerm::CondJump {
                cond: Cond::NC,
                then_bb: VBlockId(1),
                else_bb: VBlockId(2),
            },
        ),
        block(1, sub(a1, x, y, d1), ret(d1)),
        block(2, sub(a2, y, x, d2), ret(d2)),
    ];
    cfg::fold_cmp_sub_carry_branch(&mut f);
    let subs = |i: &VmirInst| {
        matches!(
            i,
            VmirInst::Alu8 {
                op: AluOp8::Sub | AluOp8::Cp,
                ..
            }
        )
    };
    assert_eq!(count(&f, subs), 1);
    assert!(matches!(
        f.blocks[2].insts.last(),
        Some(VmirInst::Neg { .. })
    ));
}

#[test]
fn constant_arm_moves_above_its_branch_but_loop_preheaders_stay() {
    let build = |is_loop: bool| {
        let mut f = VmirFunction::new(0, "arm", "arm");
        let [x, y] = std::array::from_fn(|_| f.new_vreg(RegClass::Any8));
        f.entry_params.push((y, PhysLoc::Reg8(PhysReg8::E)));
        let join = VmirTerm::Jump(VBlockId(3));
        f.blocks = vec![
            block(
                0,
                vec![VmirInst::Bit {
                    bit: 0,
                    target: VOp8::VReg(y),
                }],
                VmirTerm::CondJump {
                    cond: Cond::Z,
                    then_bb: VBlockId(1),
                    else_bb: VBlockId(2),
                },
            ),
            block(1, vec![VmirInst::Const8 { dst: x, val: 1 }], join.clone()),
            block(
                2,
                vec![VmirInst::Inc8 { dst: x, src: y }],
                if is_loop { RET } else { join },
            ),
            block(
                3,
                vec![VmirInst::Inc8 { dst: x, src: x }],
                if is_loop {
                    VmirTerm::CondJump {
                        cond: Cond::NZ,
                        then_bb: VBlockId(3),
                        else_bb: VBlockId(4),
                    }
                } else {
                    VmirTerm::Jump(VBlockId(4))
                },
            ),
            block(
                4,
                vec![],
                VmirTerm::Ret {
                    cond: None,
                    vals: vec![(x, PhysLoc::Reg8(PhysReg8::A))],
                },
            ),
        ];
        cfg::hoist_const_arm(&mut f);
        matches!(f.blocks[0].insts.last(), Some(VmirInst::Const8 { .. }))
    };
    assert!(build(false));
    assert!(!build(true));
}

#[test]
fn arms_passing_the_address_of_a_loaded_global_share_one_pointer() {
    let build = |second: &str| {
        let mut f = VmirFunction::new(0, "arms", "arms");
        let x = f.new_vreg(RegClass::Any8);
        let sym = |s: &str| SymExpr::Sym(s.into());
        let mut arm = |id, s: &str| {
            let p = f.new_vreg(RegClass::Any16);
            let insts = vec![
                VmirInst::Const16 {
                    dst: p,
                    val: sym(s),
                },
                VmirInst::Call {
                    target: "g".into(),
                    args: vec![(p, PhysLoc::Reg16(PhysReg16::HL))],
                    rets: vec![],
                    clobbers: RegMask::HL,
                    caller_save: RegMask::NONE,
                },
            ];
            block(id, insts, RET)
        };
        let arms = [arm(1, "a"), arm(2, second)];
        let head = vec![
            VmirInst::LoadMem8 {
                dst: x,
                addr: sym("a"),
            },
            VmirInst::Inc8 { dst: x, src: x },
        ];
        f.blocks = vec![block(
            0,
            head,
            VmirTerm::CondJump {
                cond: Cond::NZ,
                then_bb: VBlockId(1),
                else_bb: VBlockId(2),
            },
        )];
        f.blocks.extend(arms);
        pointer::share_static_pointer(&mut f);
        count(&f, |i| matches!(i, VmirInst::Const16 { .. }))
    };
    assert_eq!(build("a"), 1);
    assert_eq!(build("b"), 2);
}

#[test]
fn repeated_pair_splits_copy_the_halves_until_one_changes() {
    let build = |clobber: bool| {
        let mut f = VmirFunction::new(0, "split", "split");
        let p = f.new_vreg(RegClass::Any16);
        let r: Vec<_> = (0..4).map(|_| f.new_vreg(RegClass::Any8)).collect();
        let split = |hi, lo| VmirInst::PairSplit { hi, lo, src: p };
        let mut insts = vec![split(r[0], r[1])];
        if clobber {
            insts.push(VmirInst::Inc8 {
                dst: r[1],
                src: r[1],
            });
        }
        insts.push(split(r[2], r[3]));
        f.blocks = vec![block(0, insts, RET)];
        local::share_pair_splits(&mut f);
        count(&f, |i| matches!(i, VmirInst::PairSplit { .. }))
    };
    assert_eq!(build(false), 1);
    assert_eq!(build(true), 2);
}

#[test]
fn a_joined_pointer_gets_a_copy_only_if_a_call_runs_between_its_accesses() {
    for calls in [false, true] {
        let mut f = VmirFunction::new(0, "joined", "joined");
        let [hi, lo] = std::array::from_fn(|_| f.new_vreg(RegClass::Gpr8));
        let byte = f.new_vreg(RegClass::Acc8);
        let p = f.new_vreg(RegClass::Gpr16);
        let load = VmirInst::LoadInd8 {
            dst: byte,
            base: p,
            disp: 0,
        };
        let between = if calls {
            VmirInst::Call {
                target: "g".into(),
                args: vec![],
                rets: vec![],
                clobbers: RegMask::HL,
                caller_save: RegMask::NONE,
            }
        } else {
            VmirInst::Nop
        };
        let insts = vec![
            VmirInst::PairJoin { dst: p, hi, lo },
            load.clone(),
            between,
            load,
        ];
        f.blocks = vec![block(0, insts, RET)];
        let copied = pointer::copy_joined_pointers_over_calls(&f);
        assert_eq!(copied.is_some(), calls);
        if let Some(f) = copied {
            let VmirInst::Mov16 { dst, src } = f.blocks[0].insts[1] else {
                panic!("{:#?}", f.blocks[0].insts);
            };
            assert_eq!((src, f.vregs[dst.0 as usize].class), (p, RegClass::Ptr16));
            assert_eq!(
                count(&f, |i| pointer::mem_base(i).is_some_and(|(b, _)| b == dst)),
                2
            );
        }
    }
}
