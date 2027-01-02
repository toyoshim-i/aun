use super::*;

const B: PhysLoc = PhysLoc::Reg8(PhysReg8::B);
const L: PhysLoc = PhysLoc::Reg8(PhysReg8::L);

fn addr(a: u16) -> SymExpr {
    SymExpr::Addr(a)
}

/// One block over values that already sit in `locs`, returning `ret`.
fn allocated(
    locs: &[PhysLoc],
    insts: impl FnOnce(&[VReg]) -> Vec<VmirInst>,
    ret: &[usize],
) -> VmirFunction {
    let mut f = VmirFunction::new(0, "refined", "refined");
    let regs: Vec<VReg> = locs
        .iter()
        .map(|&loc| {
            let class = match loc {
                PhysLoc::Reg8(_) => RegClass::Any8,
                _ => RegClass::Any16,
            };
            let v = f.new_vreg(class);
            f.allocated.insert(v, loc);
            v
        })
        .collect();
    f.blocks = vec![VmirBlock {
        id: VBlockId(0),
        label: None,
        insts: insts(&regs),
        term: VmirTerm::Ret {
            cond: None,
            vals: ret.iter().map(|&i| (regs[i], locs[i])).collect(),
        },
    }];
    f
}

fn refined(mut f: VmirFunction) -> Vec<VmirInst> {
    let vcfg = VmirCfg::build(&f);
    refine_allocated(&mut f, &vcfg);
    drop_dead_writes(&mut f, &vcfg);
    std::mem::take(&mut f.blocks[0].insts)
}

#[test]
fn a_stepped_pointer_is_known_at_its_new_address() {
    // Both reads are one past the held pointer, which steps only for the first.
    let insts = refined(allocated(
        &[HL, A, B],
        |v| {
            vec![
                VmirInst::Const16 {
                    dst: v[0],
                    val: addr(0x8000),
                },
                VmirInst::LoadInd8 {
                    dst: v[1],
                    base: v[0],
                    disp: 0,
                },
                VmirInst::Mov8 {
                    dst: v[2],
                    src: v[1],
                },
                VmirInst::LoadMem8 {
                    dst: v[1],
                    addr: addr(0x8001),
                },
                VmirInst::Mov8 {
                    dst: v[2],
                    src: v[1],
                },
                VmirInst::LoadMem8 {
                    dst: v[1],
                    addr: addr(0x8001),
                },
            ]
        },
        &[1, 2],
    ));
    let steps = insts
        .iter()
        .filter(|i| matches!(i, VmirInst::Inc16 { .. }))
        .count();
    assert_eq!(steps, 1, "{insts:?}");
    assert!(
        !insts.iter().any(|i| matches!(i, VmirInst::LoadMem8 { .. })),
        "{insts:?}"
    );
}

#[test]
fn stepping_keeps_a_byte_stored_from_the_pointer() {
    let insts = refined(allocated(
        &[HL, L],
        |v| {
            vec![
                VmirInst::Const16 {
                    dst: v[0],
                    val: addr(0x8000),
                },
                VmirInst::StoreMem8 {
                    addr: addr(0x8001),
                    src: v[1],
                },
            ]
        },
        &[],
    ));
    assert!(
        !insts.iter().any(|i| matches!(i, VmirInst::Inc16 { .. })),
        "{insts:?}"
    );
}

#[test]
fn a_neighboring_constant_steps_the_pair_that_holds_one() {
    let insts = refined(allocated(
        &[HL, A],
        |v| {
            vec![
                VmirInst::Const16 {
                    dst: v[0],
                    val: addr(0x8001),
                },
                VmirInst::LoadInd8 {
                    dst: v[1],
                    base: v[0],
                    disp: 0,
                },
                VmirInst::Const16 {
                    dst: v[0],
                    val: addr(0x8000),
                },
            ]
        },
        &[0, 1],
    ));
    assert!(
        matches!(insts.last(), Some(VmirInst::Dec16 { .. })),
        "{insts:?}"
    );
}

#[test]
fn values_no_one_reads_are_not_written() {
    let insts = refined(allocated(
        &[A, B],
        |v| {
            vec![
                VmirInst::Const8 { dst: v[1], val: 3 },
                VmirInst::Const8 { dst: v[0], val: 7 },
            ]
        },
        &[0],
    ));
    assert_eq!(insts.len(), 1, "{insts:?}");
}

/// `op` on a copy of `B` and the byte at 0x8000, returning the registers in `ret`.
fn copy_and_byte(op: AluOp8, ret: &[usize]) -> Vec<VmirInst> {
    refined(allocated(
        &[A, B, HL],
        |v| {
            vec![
                VmirInst::Mov8 {
                    dst: v[0],
                    src: v[1],
                },
                VmirInst::Const16 {
                    dst: v[2],
                    val: addr(0x8000),
                },
                VmirInst::Alu8 {
                    op,
                    dst: Some(v[0]),
                    lhs: v[0],
                    rhs: VOp8::Ind {
                        base: v[2],
                        disp: 0,
                    },
                },
            ]
        },
        ret,
    ))
}

#[test]
fn a_commutative_operation_starts_from_its_byte_in_memory() {
    let insts = copy_and_byte(AluOp8::Xor, &[0]);
    assert!(
        matches!(
            insts[..],
            [
                VmirInst::LoadMem8 { .. },
                VmirInst::Alu8 {
                    rhs: VOp8::VReg(_),
                    ..
                }
            ]
        ),
        "{insts:?}"
    );
}

#[test]
fn a_pointer_someone_still_reads_or_a_fixed_order_keeps_the_memory_operand() {
    for insts in [
        copy_and_byte(AluOp8::Xor, &[0, 2]),
        copy_and_byte(AluOp8::Sub, &[0]),
    ] {
        assert_eq!(insts.len(), 3, "{insts:?}");
    }
}
