//! Countdown conversion, address reassociation and phi coalescing.

use super::*;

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
    let slot = |id: u32, name: &str| LocalSlot::new(id, name.into(), u8t.clone(), true);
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
