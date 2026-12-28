use super::*;
use crate::lir::LirEmission;

#[test]
fn vmir_verify_and_lower_shadow_bank_loop_to_pure_typed_lir_and_assemble() {
    // Build a small function that keeps an 8-bit accumulator in A', loops with djnz in B,
    // reads from an abstract FrameSlotId via explicit FrameAddr + LoadInd8 (zero hidden clobbers),
    // and returns in A (in Main bank).
    let mut f = VmirFunction::new(0, "sum_shadow", "sum_shadow");
    let slot_x = f.new_frame_slot(1, FrameSlotKind::Local(0), "x", false);
    let slot_dead = f.new_frame_slot(2, FrameSlotKind::Spill, "unused", false);
    let _ = slot_dead;

    let v_cnt0 = f.new_vreg(RegClass::Fixed8(PhysReg8::B));
    let v_cnt1 = f.new_vreg(RegClass::Fixed8(PhysReg8::B));
    let v_addr = f.new_vreg(RegClass::Fixed16(PhysReg16::HL));
    let v_alt0 = f.new_vreg(RegClass::Fixed8(PhysReg8::AAlt));
    let v_alt1 = f.new_vreg(RegClass::Fixed8(PhysReg8::AAlt));
    let v_tmp = f.new_vreg(RegClass::Fixed8(PhysReg8::C));
    let v_ret = f.new_vreg(RegClass::Fixed8(PhysReg8::A));

    f.blocks = vec![
        VmirBlock {
            id: VBlockId(0),
            label: None,
            insts: vec![
                VmirInst::Const8 {
                    dst: v_cnt0,
                    val: 5,
                },
                VmirInst::FrameAddr {
                    dst: v_addr,
                    slot: slot_x,
                    offset: 0,
                },
                VmirInst::LoadInd8 {
                    dst: v_tmp,
                    base: v_addr,
                    disp: 0,
                },
                VmirInst::ExAf,
                VmirInst::Const8 {
                    dst: v_alt0,
                    val: 0,
                },
                VmirInst::ExAf,
            ],
            term: VmirTerm::Jump(VBlockId(1)),
        },
        VmirBlock {
            id: VBlockId(1),
            label: None,
            insts: vec![
                VmirInst::ExAf,
                VmirInst::Alu8 {
                    op: AluOp8::Add,
                    dst: Some(v_alt1),
                    lhs: v_alt0,
                    rhs: VOp8::VReg(v_tmp),
                },
                VmirInst::ExAf,
            ],
            term: VmirTerm::Djnz {
                counter_in: v_cnt0,
                counter_out: v_cnt1,
                target: VBlockId(1),
                fallthrough: VBlockId(2),
            },
        },
        VmirBlock {
            id: VBlockId(2),
            label: None,
            insts: vec![
                VmirInst::ExAf,
                VmirInst::Mov8 {
                    dst: v_tmp,
                    src: v_alt1,
                },
                VmirInst::ExAf,
                VmirInst::Mov8 {
                    dst: v_ret,
                    src: v_tmp,
                },
            ],
            term: VmirTerm::Ret {
                cond: None,
                vals: vec![(v_ret, PhysLoc::Reg8(PhysReg8::A))],
            },
        },
    ];

    // Pre-allocation structural verification must pass.
    verify::verify_vmir(&f, false).expect("pre-alloc verify");

    // Assign physical registers and mark bank-switched.
    f.allocated.insert(v_cnt0, PhysLoc::Reg8(PhysReg8::B));
    f.allocated.insert(v_cnt1, PhysLoc::Reg8(PhysReg8::B));
    f.allocated.insert(v_addr, PhysLoc::Reg16(PhysReg16::HL));
    f.allocated.insert(v_alt0, PhysLoc::Reg8(PhysReg8::AAlt));
    f.allocated.insert(v_alt1, PhysLoc::Reg8(PhysReg8::AAlt));
    f.allocated.insert(v_tmp, PhysLoc::Reg8(PhysReg8::C));
    f.allocated.insert(v_ret, PhysLoc::Reg8(PhysReg8::A));
    f.bank_switched = true;

    // Only `slot_x` is live; `slot_dead` is excluded from Uchiguri RAM!
    assert_eq!(f.live_frame_slots(), vec![slot_x]);

    // Exact 16-bit clobbers reflect A', A, B, C, HL (no DE/IX/IY/shadow GPRs!).
    let clob = f.compute_allocated_clobbers();
    assert!(clob.contains(RegMask::SHADOW_AF));
    assert!(clob.contains(RegMask::A));
    assert!(clob.contains(RegMask::BC));
    assert!(clob.contains(RegMask::HL));
    assert!(!clob.intersects(RegMask::DE));
    assert!(!clob.intersects(RegMask::SHADOW_GPR));
    assert!(!clob.intersects(RegMask::IX.union(RegMask::IY)));

    // Lower to pure typed LIR with concrete Uchiguri slot address.
    let mut frame_addrs = HashMap::new();
    frame_addrs.insert(slot_x, SymExpr::SymOffset("__aun_ram".into(), 12));
    let mut asm = LirEmission::new();
    lower::lower_vmir_to_lir(&f, &frame_addrs, &mut asm).expect("lower to LIR");

    // Verify pure typed LIR (zero Raw instructions!).
    assert!(
        !asm.lines().iter().any(|l| matches!(
            l.item,
            crate::lir::LirItem::Inst(crate::lir::LirInst::Raw(_))
        )),
        "lowered VMIR must emit zero LirInst::Raw"
    );

    let text = asm.into_text();
    assert!(text.contains("ex af, af'"), "{text}");
    assert!(text.contains("djnz sum_shadow_vbb1"), "{text}");
    assert!(text.contains("ld hl, __aun_ram + 12"), "{text}");
    assert!(text.contains("ld c, (hl)"), "{text}");
    assert!(text.contains("add a, c"), "{text}");

    // Assemble through the built-in Z80 assembler and verify opcodes (`0x08` ex af,af', `0x10` djnz).
    let full_src = format!("__aun_ram equ 0xC000\n{text}");
    let out = crate::asm::assemble_z80(&full_src, 0x0100).expect("assemble lowered VMIR");
    assert!(
        out.bytes.contains(&0x08),
        "must encode `ex af, af'` (0x08): {:02X?}",
        out.bytes
    );
    assert!(
        out.bytes.contains(&0x10),
        "must encode `djnz` (0x10): {:02X?}",
        out.bytes
    );
    assert!(
        out.bytes.contains(&0xC9),
        "must encode `ret` (0xC9): {:02X?}",
        out.bytes
    );
}

#[test]
fn vmir_verifier_catches_bank_mismatch_and_hidden_clobber_violations() {
    let mut f = VmirFunction::new(0, "bad_bank", "bad_bank");
    let v_alt = f.new_vreg(RegClass::Fixed8(PhysReg8::AAlt));
    f.blocks = vec![VmirBlock {
        id: VBlockId(0),
        label: None,
        insts: vec![VmirInst::Const8 { dst: v_alt, val: 1 }],
        term: VmirTerm::Ret {
            cond: None,
            vals: vec![],
        },
    }];
    f.allocated.insert(v_alt, PhysLoc::Reg8(PhysReg8::AAlt));
    f.bank_switched = true;

    let errs = verify::verify_vmir(&f, true).expect_err("must reject AAlt accessed in Main bank");
    assert!(
        errs.iter().any(|e| e.contains("AF bank is Main")),
        "unexpected errors: {errs:?}"
    );

    // Also reject returning while still in Alt bank.
    f.blocks[0].insts.insert(0, VmirInst::ExAf);
    let errs2 = verify::verify_vmir(&f, true).expect_err("must reject Ret in Alt bank");
    assert!(
        errs2.iter().any(|e| e.contains("return terminator")),
        "unexpected errors: {errs2:?}"
    );

    // Reject direct LoadFrame8 into non-accumulator register (prevents hidden HL clobbers).
    let mut f2 = VmirFunction::new(1, "bad_load8", "bad_load8");
    let slot = f2.new_frame_slot(1, FrameSlotKind::Spill, "s", false);
    let v_c = f2.new_vreg(RegClass::Fixed8(PhysReg8::C));
    f2.blocks = vec![VmirBlock {
        id: VBlockId(0),
        label: None,
        insts: vec![VmirInst::LoadFrame8 {
            dst: v_c,
            slot,
            offset: 0,
        }],
        term: VmirTerm::Ret {
            cond: None,
            vals: vec![],
        },
    }];
    f2.allocated.insert(v_c, PhysLoc::Reg8(PhysReg8::C));
    let errs3 = verify::verify_vmir(&f2, true).expect_err("must reject non-A LoadFrame8");
    assert!(
        errs3.iter().any(|e| e.contains("must be in A/A'")),
        "unexpected errors: {errs3:?}"
    );
}
