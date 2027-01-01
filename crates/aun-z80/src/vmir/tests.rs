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

    verify::verify_vmir(&f, false).expect("pre-alloc verify");

    f.allocated.insert(v_cnt0, PhysLoc::Reg8(PhysReg8::B));
    f.allocated.insert(v_cnt1, PhysLoc::Reg8(PhysReg8::B));
    f.allocated.insert(v_addr, PhysLoc::Reg16(PhysReg16::HL));
    f.allocated.insert(v_alt0, PhysLoc::Reg8(PhysReg8::AAlt));
    f.allocated.insert(v_alt1, PhysLoc::Reg8(PhysReg8::AAlt));
    f.allocated.insert(v_tmp, PhysLoc::Reg8(PhysReg8::C));
    f.allocated.insert(v_ret, PhysLoc::Reg8(PhysReg8::A));
    f.bank_switched = true;

    assert_eq!(f.live_frame_slots(), vec![slot_x]);

    let clob = f.compute_allocated_clobbers();
    assert!(clob.contains(RegMask::SHADOW_AF));
    assert!(clob.contains(RegMask::A));
    assert!(clob.contains(RegMask::BC));
    assert!(clob.contains(RegMask::HL));
    assert!(!clob.intersects(RegMask::DE));
    assert!(!clob.intersects(RegMask::SHADOW_GPR));
    assert!(!clob.intersects(RegMask::IX.union(RegMask::IY)));

    let mut frame_addrs = HashMap::new();
    frame_addrs.insert(slot_x, SymExpr::SymOffset("__aun_ram".into(), 12));
    let mut asm = LirEmission::new();
    lower::lower_vmir_to_lir(&f, &frame_addrs, &mut asm).expect("lower to LIR");

    assert!(
        !asm.lines().iter().any(|l| matches!(
            l.item,
            crate::lir::LirItem::Inst(crate::lir::LirInst::Raw(_))
        )),
        "lowered VMIR must emit zero LirInst::Raw"
    );

    let text = asm.into_text();
    assert!(text.contains("ex af, af'"), "{text}");
    assert!(text.contains("djnz sum_shadow_bb1"), "{text}");
    assert!(text.contains("ld hl, __aun_ram + 12"), "{text}");
    assert!(text.contains("ld c, (hl)"), "{text}");
    assert!(text.contains("add a, c"), "{text}");

    let full_src = format!("__aun_ram equ 0xC000\n{text}");
    let out = crate::asm::assemble_z80(&full_src, 0x0100).expect("assemble lowered VMIR");
    assert!(out.bytes.contains(&0x08), "{:02X?}", out.bytes);
    assert!(out.bytes.contains(&0x10), "{:02X?}", out.bytes);
    assert!(out.bytes.contains(&0xC9), "{:02X?}", out.bytes);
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

    f.blocks[0].insts.insert(0, VmirInst::ExAf);
    let errs2 = verify::verify_vmir(&f, true).expect_err("must reject Ret in Alt bank");
    assert!(
        errs2.iter().any(|e| e.contains("return terminator")),
        "unexpected errors: {errs2:?}"
    );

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

#[test]
fn vmir_regalloc_subreg_interference_coalescing_and_zero_ram_spills() {
    // A 16-bit pair (param in HL) lives across an 8-bit computation and PairSplit:
    // unified regalloc must prevent 8-bit regs from colliding with the live 16-bit pair's halves,
    // coalesce PairSplit halves where possible, and need 0 RAM frame slots.
    let mut f = VmirFunction::new(0, "subreg_sum", "subreg_sum");
    let v_p = f.new_vreg(RegClass::Any16);
    let v_hi = f.new_vreg(RegClass::Any8);
    let v_lo = f.new_vreg(RegClass::Any8);
    let v_acc = f.new_vreg(RegClass::Acc8);
    let v_sum = f.new_vreg(RegClass::Acc8);
    f.entry_params.push((v_p, PhysLoc::Reg16(PhysReg16::HL)));

    f.blocks = vec![VmirBlock {
        id: VBlockId(0),
        label: None,
        insts: vec![
            VmirInst::PairSplit {
                hi: v_hi,
                lo: v_lo,
                src: v_p,
            },
            VmirInst::Mov8 {
                dst: v_acc,
                src: v_lo,
            },
            VmirInst::Alu8 {
                op: AluOp8::Add,
                dst: Some(v_sum),
                lhs: v_acc,
                rhs: VOp8::VReg(v_hi),
            },
        ],
        term: VmirTerm::Ret {
            cond: None,
            vals: vec![(v_sum, PhysLoc::Reg8(PhysReg8::A))],
        },
    }];

    let cfg = regalloc::RegAllocConfig::main_only(true, false);
    let stats = regalloc::allocate_vregs(&mut f, &cfg).expect("allocate_vregs");
    assert_eq!(stats.spills, 0);
    assert!(f.live_frame_slots().is_empty());
    assert_eq!(f.allocated[&v_p], PhysLoc::Reg16(PhysReg16::HL));
    assert_eq!(f.allocated[&v_sum], PhysLoc::Reg8(PhysReg8::A));
    assert_ne!(f.allocated[&v_hi], f.allocated[&v_lo]);

    let mut asm = LirEmission::new();
    lower::lower_vmir_to_lir(&f, &HashMap::new(), &mut asm).expect("lower");
    let text = asm.into_text();
    let out = crate::asm::assemble_z80(&text, 0x0100).expect("assemble");
    assert!(!out.bytes.is_empty(), "{text}");
}

#[test]
fn vmir_regalloc_respects_call_clobbers_reserved_iy_and_sm83() {
    // 16-bit value `v_live` lives across a call that clobbers AF, BC, DE, HL (leaving IX, IY).
    let build = || {
        let mut f = VmirFunction::new(1, "across_call", "across_call");
        let v_live = f.new_vreg(RegClass::Any16);
        let v_arg = f.new_vreg(RegClass::Any16);
        f.entry_params.push((v_live, PhysLoc::Reg16(PhysReg16::HL)));
        f.blocks = vec![VmirBlock {
            id: VBlockId(0),
            label: None,
            insts: vec![
                VmirInst::Const16 {
                    dst: v_arg,
                    val: SymExpr::Addr(42),
                },
                VmirInst::Call {
                    target: "helper".into(),
                    args: vec![(v_arg, PhysLoc::Reg16(PhysReg16::HL))],
                    rets: vec![],
                    clobbers: RegMask::MAIN_CALLER_SAVED,
                    caller_save: RegMask::NONE,
                },
            ],
            term: VmirTerm::Ret {
                cond: None,
                vals: vec![(v_live, PhysLoc::Reg16(PhysReg16::HL))],
            },
        }];
        (f, v_live)
    };

    // Case A: Standard Z80 with IY reserved -> v_live lands in IX (0 spills, no IY!).
    let (mut f_std, v_live) = build();
    let stats_std =
        regalloc::allocate_vregs(&mut f_std, &regalloc::RegAllocConfig::main_only(true, true))
            .expect("std z80 alloc");
    assert_eq!(stats_std.spills, 0);
    assert_eq!(f_std.allocated[&v_live], PhysLoc::Reg16(PhysReg16::IX));
    assert!(!f_std.clobber_mask.intersects(RegMask::IY));

    // Case B: SM83 (`has_index_regs = false`) -> no IX/IY available, so v_live is saved on the stack across the call.
    let (mut f_sm83, _) = build();
    let stats_sm83 = regalloc::allocate_vregs(
        &mut f_sm83,
        &regalloc::RegAllocConfig::main_only(false, false),
    )
    .expect("sm83 alloc");
    assert!(stats_sm83.spills >= 1);
    assert!(
        !f_sm83
            .clobber_mask
            .intersects(RegMask::IX.union(RegMask::IY))
    );
    let (slot_offs, ram_bytes) = liveness::pack_live_frame_slots(&f_sm83);
    assert_eq!(ram_bytes, 0);
    let frame_addrs: HashMap<FrameSlotId, SymExpr> = slot_offs
        .into_iter()
        .map(|(sid, off)| (sid, SymExpr::SymOffset("__aun_ram".into(), off as i16)))
        .collect();
    let mut asm = LirEmission::new();
    lower::lower_vmir_to_lir(&f_sm83, &frame_addrs, &mut asm).expect("lower sm83");
    let text = asm.into_text();
    assert!(!text.contains("ix") && !text.contains("iy"), "{text}");
    assert!(text.contains("push ") && text.contains("pop hl"), "{text}");
}

#[test]
fn vmir_regalloc_high_pressure_8bit_spills_fold_alu_and_pack_frame_slots() {
    // 9 simultaneously live non-constant 8-bit values exceed Z80's 7 main 8-bit registers!
    // Allocator must spill the excess cleanly, fold `Alu8` spills into `(hl)` when `A` is busy,
    // verify post-alloc invariants, and assemble cleanly.
    let mut f = VmirFunction::new(2, "pressure9", "pressure9");
    let mut vs = Vec::new();
    let mut insts = Vec::new();
    for i in 0..9u8 {
        let v = f.new_vreg(RegClass::Any8);
        // Compute non-rematerializable values so excess values must spill to frame RAM.
        let acc = f.new_vreg(RegClass::Acc8);
        insts.push(VmirInst::LoadMem8 {
            dst: acc,
            addr: SymExpr::Addr(0xD000 + i as u16),
        });
        let mixed = f.new_vreg(RegClass::Acc8);
        insts.push(VmirInst::Alu8 {
            op: AluOp8::Xor,
            dst: Some(mixed),
            lhs: acc,
            rhs: VOp8::Imm(i + 1),
        });
        insts.push(VmirInst::Mov8 { dst: v, src: mixed });
        vs.push(v);
    }
    let mut cur = f.new_vreg(RegClass::Acc8);
    insts.push(VmirInst::Mov8 {
        dst: cur,
        src: vs[0],
    });
    for &v in &vs[1..] {
        let next = f.new_vreg(RegClass::Acc8);
        insts.push(VmirInst::Alu8 {
            op: AluOp8::Add,
            dst: Some(next),
            lhs: cur,
            rhs: VOp8::VReg(v),
        });
        cur = next;
    }

    f.blocks = vec![VmirBlock {
        id: VBlockId(0),
        label: None,
        insts,
        term: VmirTerm::Ret {
            cond: None,
            vals: vec![(cur, PhysLoc::Reg8(PhysReg8::A))],
        },
    }];

    let cfg = regalloc::RegAllocConfig::main_only(true, false);
    let stats = regalloc::allocate_vregs(&mut f, &cfg).expect("high-pressure 8-bit alloc");
    assert!(
        stats.spills >= 2,
        "expected >= 2 spills for 9 live 8-bit values, got {stats:?}"
    );
    assert!(!f.clobber_mask.intersects(RegMask::SHADOW_ALL));

    let (slot_offs, ram_bytes) = liveness::pack_live_frame_slots(&f);
    assert!(ram_bytes >= 2, "expected packed spill RAM, got {ram_bytes}");
    let frame_addrs: HashMap<FrameSlotId, SymExpr> = slot_offs
        .into_iter()
        .map(|(sid, off)| (sid, SymExpr::SymOffset("__aun_ram".into(), off as i16)))
        .collect();
    let mut asm = LirEmission::new();
    lower::lower_vmir_to_lir(&f, &frame_addrs, &mut asm).expect("lower high pressure");
    let text = asm.into_text();
    let full = format!("__aun_ram equ 0xC000\n{text}");
    let out = crate::asm::assemble_z80(&full, 0x0100).expect("assemble high pressure");
    assert!(!out.bytes.is_empty(), "{text}");
}

#[test]
fn vmir_regalloc_two_address_live_past_add16_inserts_copy_without_clobber() {
    // `v_sum = v_x + v_y`, and `v_x` is ALSO used again afterwards -> two-address normalization
    // must preserve `v_x` instead of clobbering it in-place.
    let mut f = VmirFunction::new(3, "add16_keep", "add16_keep");
    let v_x = f.new_vreg(RegClass::Any16);
    let v_y = f.new_vreg(RegClass::Any16);
    let v_sum = f.new_vreg(RegClass::Any16);
    let v_out = f.new_vreg(RegClass::Any16);
    f.entry_params.push((v_x, PhysLoc::Reg16(PhysReg16::HL)));
    f.entry_params.push((v_y, PhysLoc::Reg16(PhysReg16::DE)));

    f.blocks = vec![VmirBlock {
        id: VBlockId(0),
        label: None,
        insts: vec![
            VmirInst::Add16 {
                dst: v_sum,
                lhs: v_x,
                rhs: v_y,
            },
            VmirInst::Add16 {
                dst: v_out,
                lhs: v_sum,
                rhs: v_x,
            },
        ],
        term: VmirTerm::Ret {
            cond: None,
            vals: vec![(v_out, PhysLoc::Reg16(PhysReg16::HL))],
        },
    }];

    let stats = regalloc::allocate_vregs(&mut f, &regalloc::RegAllocConfig::main_only(true, false))
        .expect("two-addr add16 alloc");
    assert_eq!(stats.spills, 0);

    let mut asm = LirEmission::new();
    lower::lower_vmir_to_lir(&f, &HashMap::new(), &mut asm).expect("lower add16");
    let text = asm.into_text();
    let out = crate::asm::assemble_z80(&text, 0x0100).expect("assemble add16");
    assert!(!out.bytes.is_empty(), "{text}");
}

#[test]
fn vmir_shadow_bank_eliminates_spills_and_respects_partial_allow_regs() {
    // Same 9-simultaneous-live-8bit workload:
    // - Main-only mode: spills >= 2 values to RAM, emits 0 ex af,af'/exx, 0 shadow clobbers.
    // - Full shadow opt-in (`SHADOW_ALL`): 0 RAM spills, 0 spill RAM bytes, clean bank switching!
    // - Partial shadow opt-in (`AF' | HL'`): NEVER touches BC' or DE'!
    let build = || {
        let mut f = VmirFunction::new(4, "pressure9_shadow", "pressure9_shadow");
        let mut vs = Vec::new();
        let mut insts = Vec::new();
        for i in 0..9u8 {
            let v = f.new_vreg(RegClass::Any8);
            let acc = f.new_vreg(RegClass::Acc8);
            insts.push(VmirInst::LoadMem8 {
                dst: acc,
                addr: SymExpr::Addr(0xD000 + i as u16),
            });
            let mixed = f.new_vreg(RegClass::Acc8);
            insts.push(VmirInst::Alu8 {
                op: AluOp8::Xor,
                dst: Some(mixed),
                lhs: acc,
                rhs: VOp8::Imm(i + 1),
            });
            insts.push(VmirInst::Mov8 { dst: v, src: mixed });
            vs.push(v);
        }
        let mut cur = f.new_vreg(RegClass::Acc8);
        insts.push(VmirInst::Mov8 {
            dst: cur,
            src: vs[0],
        });
        for &v in &vs[1..] {
            let next = f.new_vreg(RegClass::Acc8);
            insts.push(VmirInst::Alu8 {
                op: AluOp8::Add,
                dst: Some(next),
                lhs: cur,
                rhs: VOp8::VReg(v),
            });
            cur = next;
        }
        f.blocks = vec![VmirBlock {
            id: VBlockId(0),
            label: None,
            insts,
            term: VmirTerm::Ret {
                cond: None,
                vals: vec![(cur, PhysLoc::Reg8(PhysReg8::A))],
            },
        }];
        f
    };

    // 1. Main-only mode: zero shadow overhead.
    let mut f_main = build();
    let (a_main, s_main) = shadow_bank::allocate_and_switch(
        &mut f_main,
        &regalloc::RegAllocConfig::main_only(true, false),
    )
    .expect("main alloc");
    assert!(a_main.spills >= 2);
    assert_eq!(s_main.ex_af_inserted, 0);
    assert_eq!(s_main.exx_inserted, 0);
    assert!(!f_main.clobber_mask.intersects(RegMask::SHADOW_ALL));

    // 2. Full shadow mode: ZERO RAM spills!
    let mut f_sh = build();
    let cfg_all = regalloc::RegAllocConfig {
        has_index_regs: true,
        reserved_ix: false,
        save_ix_if_used: false,
        reserved_iy: false,
        save_iy_if_used: false,
        allowed_shadow_mask: RegMask::SHADOW_ALL,
        strategy: crate::vmir::regalloc::AllocStrategy::default(),
    };
    let (a_sh, s_sh) = shadow_bank::allocate_and_switch(&mut f_sh, &cfg_all).expect("shadow alloc");
    assert_eq!(a_sh.spills, 0, "shadow regs must eliminate all RAM spills");
    assert!(f_sh.live_frame_slots().is_empty(), "0 bytes of spill RAM");
    assert!(a_sh.shadow_assigned > 0);
    assert!(s_sh.ex_af_inserted + s_sh.exx_inserted > 0);
    assert!(f_sh.clobber_mask.intersects(RegMask::SHADOW_ALL));

    let mut asm_sh = LirEmission::new();
    lower::lower_vmir_to_lir(&f_sh, &HashMap::new(), &mut asm_sh).expect("lower shadow");
    let text_sh = asm_sh.into_text();
    let out_sh = crate::asm::assemble_z80(&text_sh, 0x0100).expect("assemble shadow");
    assert!(!out_sh.bytes.is_empty(), "{text_sh}");

    // 3. Partial shadow opt-in (`AF' | HL'` only): BC' and DE' MUST NOT be touched!
    let mut f_part = build();
    let allowed_part = RegMask::SHADOW_AF.union(RegMask::HL_ALT);
    let cfg_part = regalloc::RegAllocConfig {
        has_index_regs: true,
        reserved_ix: false,
        save_ix_if_used: false,
        reserved_iy: false,
        save_iy_if_used: false,
        allowed_shadow_mask: allowed_part,
        strategy: crate::vmir::regalloc::AllocStrategy::default(),
    };
    let (a_part, _) =
        shadow_bank::allocate_and_switch(&mut f_part, &cfg_part).expect("partial shadow alloc");
    assert_eq!(a_part.spills, 0, "AF' + H' + L' gives 3 extra 8-bit regs");
    assert!(
        !f_part
            .clobber_mask
            .intersects(RegMask::BC_ALT.union(RegMask::DE_ALT)),
        "partial allow_regs(AF', HL') must never clobber BC'/DE': {:?}",
        f_part.clobber_mask
    );
}

#[test]
fn vmir_shadow_bank_hoists_switches_out_of_pure_alt_loop_and_preserves_condjump_flags() {
    // Loop whose body accumulates in A' with counter in B and branches on CondJump:
    // verify `ex af, af'` is hoisted into preheader and exit trampoline, NEVER placed before CondJump.
    let mut f = VmirFunction::new(5, "alt_loop_flags", "alt_loop_flags");
    let v_acc = f.new_vreg(RegClass::Fixed8(PhysReg8::AAlt));
    let v_step = f.new_vreg(RegClass::Fixed8(PhysReg8::C));
    let v_cnt = f.new_vreg(RegClass::Fixed8(PhysReg8::B));
    let v_ret = f.new_vreg(RegClass::Fixed8(PhysReg8::A));

    f.blocks = vec![
        VmirBlock {
            id: VBlockId(0),
            label: None,
            insts: vec![
                VmirInst::Const8 { dst: v_cnt, val: 4 },
                VmirInst::Const8 {
                    dst: v_step,
                    val: 3,
                },
                VmirInst::Const8 { dst: v_acc, val: 0 },
            ],
            term: VmirTerm::Jump(VBlockId(1)),
        },
        VmirBlock {
            id: VBlockId(1),
            label: None,
            insts: vec![
                VmirInst::Alu8 {
                    op: AluOp8::Add,
                    dst: Some(v_acc),
                    lhs: v_acc,
                    rhs: VOp8::VReg(v_step),
                },
                VmirInst::Dec8 {
                    dst: v_cnt,
                    src: v_cnt,
                },
            ],
            term: VmirTerm::CondJump {
                cond: Cond::NZ,
                then_bb: VBlockId(1),
                else_bb: VBlockId(2),
            },
        },
        VmirBlock {
            id: VBlockId(2),
            label: None,
            insts: vec![VmirInst::Mov8 {
                dst: v_ret,
                src: v_acc,
            }],
            term: VmirTerm::Ret {
                cond: None,
                vals: vec![(v_ret, PhysLoc::Reg8(PhysReg8::A))],
            },
        },
    ];

    let cfg = regalloc::RegAllocConfig {
        has_index_regs: true,
        reserved_ix: false,
        save_ix_if_used: false,
        reserved_iy: false,
        save_iy_if_used: false,
        allowed_shadow_mask: RegMask::SHADOW_AF,
        strategy: crate::vmir::regalloc::AllocStrategy::default(),
    };
    let (_, sw) = shadow_bank::allocate_and_switch(&mut f, &cfg).expect("alt loop switch");
    // Loop block (bb1) itself must contain ZERO ExAf instructions!
    let loop_bb = f.blocks.iter().find(|b| b.id == VBlockId(1)).unwrap();
    assert!(
        !loop_bb.insts.iter().any(|i| matches!(i, VmirInst::ExAf)),
        "ExAf must be hoisted out of pure-Alt loop bb1: {:?}",
        loop_bb.insts
    );
    // Because bb2 begins by reading `A'` (`ld b, a`), weighted CFG entry-state optimization enters
    // bb2 in Alt AF directly: zero ExAf before CondJump, zero split-edge trampolines, and only 2
    // total ExAf switches (preheader entry + exit restore before `ret`)!
    assert_eq!(
        sw.split_edges, 0,
        "Alt-AF exit block reading A' needs zero trampoline splits: {sw:?}"
    );
    assert_eq!(
        sw.ex_af_inserted, 2,
        "expected exactly 2 ExAf switches (preheader + bb2 exit): {sw:?}"
    );

    let mut asm = LirEmission::new();
    lower::lower_vmir_to_lir(&f, &HashMap::new(), &mut asm).expect("lower alt loop");
    let text = asm.into_text();
    let out = crate::asm::assemble_z80(&text, 0x0100).expect("assemble alt loop");
    assert!(!out.bytes.is_empty(), "{text}");
}

#[test]
fn vmir_isel_lowers_real_aun_high_pressure_loop_in_both_modes() {
    let src = r#"
        target pc88 : z80 {
            space MainRam @ 0x0100..0x7FFF;
            allow_regs(AF', BC', DE', HL');
        }
        static mut IN: [u8; 8] = [3u8, 5u8, 7u8, 11u8, 13u8, 17u8, 19u8, 23u8];
        #[inline(never)]
        pub fn mix_loop(iters: u8) -> u8 {
            let a0: u8 = IN[0];
            let a1: u8 = IN[1];
            let a2: u8 = IN[2];
            let a3: u8 = IN[3];
            let a4: u8 = IN[4];
            let a5: u8 = IN[5];
            let a6: u8 = IN[6];
            let a7: u8 = IN[7];
            let mut acc: u8 = 0u8;
            let mut i: u8 = iters;
            while i > 0u8 {
                acc = acc +% a0 +% a1 +% a2 +% a3 +% a4 +% a5 +% a6 +% a7;
                i = i -% 1u8;
            }
            acc
        }
        pub fn main() -> u8 { mix_loop(16u8) }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front");
    let mut prep = aun_ir::pipeline::PrepareOptions::from_checks(
        true, false, false, false, false, false, false,
    );
    prep.internalize_whole_program_pub_fns = true;
    let prepared = aun_ir::pipeline::prepare(&prog, aun_ir::TargetArch::Z80, &prep);
    let opt_prog = prepared.as_program();
    let fi = opt_prog
        .functions
        .iter()
        .position(|f| f.name == "mix_loop")
        .expect("mix_loop");
    let func = &opt_prog.functions[fi];
    let analysis = crate::analysis::ProgramAnalysis::analyze_with_options(
        opt_prog,
        &crate::CompileOptions {
            no_shadow_regs: true,
            ..crate::CompileOptions::release()
        },
    );
    let lowered = isel::lower_mir_to_vmir(
        opt_prog,
        func,
        &analysis.fns[fi],
        &analysis.fns,
        &analysis.fn_clobbers,
        false,
        false,
    );
    assert!(
        lowered.is_some(),
        "lower_mir_to_vmir returned None for mix_loop!"
    );
    let mut v_sh = lowered.clone().unwrap();
    let (ash, _) = shadow_bank::allocate_and_switch(
        &mut v_sh,
        &regalloc::RegAllocConfig {
            has_index_regs: true,
            reserved_ix: false,
            save_ix_if_used: false,
            reserved_iy: false,
            save_iy_if_used: false,
            allowed_shadow_mask: RegMask::SHADOW_ALL,
            strategy: crate::vmir::regalloc::AllocStrategy::default(),
        },
    )
    .expect("shadow alloc on mix_loop");
    let mut v_main = lowered.unwrap();
    let (am, _) = shadow_bank::allocate_and_switch(
        &mut v_main,
        &regalloc::RegAllocConfig::main_only(true, false),
    )
    .expect("main-only alloc on mix_loop");
    assert!(
        ash.spills + ash.remats < am.spills + am.remats,
        "shadow alloc must eliminate spills/remats vs main-only ({ash:?} vs {am:?})"
    );
    assert_eq!(ash.spills, 0, "shadow alloc must have 0 spills: {ash:?}");
    assert_eq!(ash.remats, 0, "shadow alloc must have 0 remats: {ash:?}");
    assert!(
        am.remats >= 4 && am.spills == 0,
        "pure-read main-only should rematerialize LoadMem8 values without frame spills: {am:?}"
    );
    assert!(v_sh.clobber_mask.intersects(RegMask::SHADOW_ALL));
}

#[test]
fn vmir_isel_lowers_indexed_fields_bit_ops_signed_cmp_u16_shr_and_port_in() {
    let src = r#"
        struct Pair {
            flags: u8,
            signed_v: i8,
            word: u16,
        }
        #[inline(never)]
        pub fn inspect(p: &mut Pair, limit: i8) -> u16 {
            let mut acc: u16 = (p.word *% 4u16) >> 2u16;
            if (p.flags & 0x10u8) != 0u8 {
                p.flags = (p.flags | 0x02u8) & 0xFBu8;
                acc = acc +% 1u16;
            }
            if p.signed_v < limit {
                let b: u8 = unsafe { io_in(0x40u8) };
                acc = acc +% (b as u16);
            }
            p.word = acc;
            acc
        }
        pub fn main() -> u16 {
            let mut x = Pair { flags: 0x14u8, signed_v: -3i8, word: 7u16 };
            inspect(&mut x, 2i8)
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front");
    let mut prep = aun_ir::pipeline::PrepareOptions::from_checks(
        true, false, false, false, false, false, false,
    );
    prep.internalize_whole_program_pub_fns = true;
    let prepared = aun_ir::pipeline::prepare(&prog, aun_ir::TargetArch::Z80, &prep);
    let opt_prog = prepared.as_program();
    let fi = opt_prog
        .functions
        .iter()
        .position(|f| f.name == "inspect")
        .expect("inspect");
    let func = &opt_prog.functions[fi];
    let analysis = crate::analysis::ProgramAnalysis::analyze_with_options(
        opt_prog,
        &crate::CompileOptions::release(),
    );
    let (compiled, _, _) = isel::compile_mir_fn_via_vmir(
        opt_prog,
        func,
        &analysis.fns[fi],
        &analysis.fns,
        &analysis.fn_clobbers,
        &regalloc::RegAllocConfig::main_only(true, false),
        false,
        false,
    )
    .expect("compile_mir_fn_via_vmir err")
    .expect("inspect must lower via VMIR");

    let mut frame_addrs = HashMap::new();
    for (&sid, &off) in &compiled.slot_offsets {
        frame_addrs.insert(sid, SymExpr::SymOffset("__aun_ram".into(), off as i16));
    }
    let mut asm = LirEmission::new();
    lower::lower_vmir_to_lir(&compiled.vmir, &frame_addrs, &mut asm).expect("lower");
    let text = asm.into_text();
    assert!(
        text.contains("(ix +") || text.contains("(iy +"),
        "expected indexed field ops:\n{text}"
    );
    assert!(text.contains("bit 4,"), "expected fused bit 4:\n{text}");
    assert!(
        text.contains("set 1,") || text.contains("or 0x02"),
        "expected set 1 or dead-flag or 0x02:\n{text}"
    );
    assert!(
        text.contains("res 2,") || text.contains("and 0xFB"),
        "expected res 2 or dead-flag and 0xFB:\n{text}"
    );
    assert!(
        text.contains("srl ") && text.contains("rr "),
        "expected u16 shr via srl+rr:\n{text}"
    );
    assert!(
        text.contains("in a, (0x40)") || text.contains("in a, (64)"),
        "expected constant port_in:\n{text}"
    );
}

#[test]
fn issue977_and_978_vmir_uses_bb_labels_and_avoids_out_of_range_forward_djnz() {
    let mut f = VmirFunction::new(0, "far_djnz", "far_djnz");
    let v_b = f.new_vreg(RegClass::Fixed8(PhysReg8::B));
    f.entry_params.push((v_b, PhysLoc::Reg8(PhysReg8::B)));
    f.blocks.push(VmirBlock {
        id: VBlockId(0),
        label: None,
        insts: vec![],
        term: VmirTerm::Djnz {
            counter_in: v_b,
            counter_out: v_b,
            target: VBlockId(2),
            fallthrough: VBlockId(1),
        },
    });
    f.blocks.push(VmirBlock {
        id: VBlockId(1),
        label: None,
        insts: vec![VmirInst::Nop; 200],
        term: VmirTerm::Ret {
            cond: None,
            vals: vec![],
        },
    });
    f.blocks.push(VmirBlock {
        id: VBlockId(2),
        label: None,
        insts: vec![],
        term: VmirTerm::Ret {
            cond: None,
            vals: vec![],
        },
    });

    assert_eq!(f.block_label(VBlockId(2)), "far_djnz_bb2");
    assert!(crate::lir::is_bb_label(&f.block_label(VBlockId(2))));

    let cfg = regalloc::RegAllocConfig::main_only(true, false);
    shadow_bank::allocate_and_switch(&mut f, &cfg).expect("alloc");
    let mut asm = LirEmission::new();
    lower::lower_vmir_to_lir(&f, &HashMap::new(), &mut asm).expect("lower");
    let text = asm.into_text();
    assert!(
        !text.contains("    djnz "),
        "forward VmirTerm::Djnz must lower to dec b; jp nz, target:\n{text}"
    );
    assert!(text.contains("dec b") && text.contains("jp nz, far_djnz_bb2"));
    crate::asm::assemble_z80(&text, 0x0100).expect("assemble long forward djnz");
}

#[test]
fn issue990_vmir_eliminates_dead_stores_and_avoids_alt_djnz_trampolines() {
    // Models #990 Case B (`restore_all_reticles`):
    // - Loop counter in B' surviving a Main-bank call inside a conditional branch
    // - Dead pure Const8 store never read anywhere
    // Verifies:
    // 1. Zero dead spill stores / zero frame bytes allocated for the dead constant.
    // 2. Zero split-edge trampolines (`exx; dec b; exx; jp nz, loop` falls straight into `ret`).
    let mut f = VmirFunction::new(0, "reticle_like", "reticle_like");
    let v_ptr = f.new_vreg(RegClass::Index16);
    let v_cnt = f.new_vreg(RegClass::B8);
    let v_flag = f.new_vreg(RegClass::Any8);
    let v_dead = f.new_vreg(RegClass::Any8);
    let v_cmp = f.new_vreg(RegClass::Acc8);
    let v_arg_a = f.new_vreg(RegClass::Acc8);
    let v_arg_e = f.new_vreg(RegClass::Any8);

    f.blocks.push(VmirBlock {
        id: VBlockId(0),
        label: None,
        insts: vec![
            VmirInst::Const16 {
                dst: v_ptr,
                val: SymExpr::Addr(0xF0B9),
            },
            VmirInst::Const8 { dst: v_cnt, val: 9 },
        ],
        term: VmirTerm::Jump(VBlockId(1)),
    });
    f.blocks.push(VmirBlock {
        id: VBlockId(1),
        label: None,
        insts: vec![
            VmirInst::LoadInd8 {
                dst: v_flag,
                base: v_ptr,
                disp: 18,
            },
            // Dead constant definition that must be eliminated before coloring/spilling!
            VmirInst::Const8 {
                dst: v_dead,
                val: 0,
            },
            VmirInst::Mov8 {
                dst: v_cmp,
                src: v_flag,
            },
            VmirInst::Alu8 {
                op: AluOp8::Or,
                dst: None,
                lhs: v_cmp,
                rhs: VOp8::VReg(v_cmp),
            },
        ],
        term: VmirTerm::CondJump {
            cond: Cond::NZ,
            then_bb: VBlockId(3),
            else_bb: VBlockId(2),
        },
    });
    f.blocks.push(VmirBlock {
        id: VBlockId(2),
        label: None,
        insts: vec![VmirInst::Inc16 {
            dst: v_ptr,
            src: v_ptr,
        }],
        term: VmirTerm::Djnz {
            counter_in: v_cnt,
            counter_out: v_cnt,
            target: VBlockId(1),
            fallthrough: VBlockId(4),
        },
    });
    f.blocks.push(VmirBlock {
        id: VBlockId(3),
        label: None,
        insts: vec![
            VmirInst::StoreInd8 {
                base: v_ptr,
                disp: 18,
                src: VOp8::Imm(0),
            },
            VmirInst::LoadInd8 {
                dst: v_arg_a,
                base: v_ptr,
                disp: 0,
            },
            VmirInst::LoadInd8 {
                dst: v_arg_e,
                base: v_ptr,
                disp: 9,
            },
            VmirInst::Call {
                target: "blit_stub".into(),
                args: vec![
                    (v_arg_a, PhysLoc::Reg8(PhysReg8::A)),
                    (v_arg_e, PhysLoc::Reg8(PhysReg8::E)),
                    (v_flag, PhysLoc::Reg8(PhysReg8::C)),
                ],
                rets: vec![],
                clobbers: RegMask::A
                    .union(RegMask::BC)
                    .union(RegMask::DE)
                    .union(RegMask::HL),
                caller_save: RegMask::NONE,
            },
        ],
        term: VmirTerm::Jump(VBlockId(2)),
    });
    f.blocks.push(VmirBlock {
        id: VBlockId(4),
        label: None,
        insts: vec![],
        term: VmirTerm::Ret {
            cond: None,
            vals: vec![],
        },
    });

    let cfg = regalloc::RegAllocConfig {
        has_index_regs: true,
        reserved_ix: true,
        save_ix_if_used: false,
        reserved_iy: false,
        save_iy_if_used: false,
        allowed_shadow_mask: RegMask::SHADOW_ALL,
        strategy: crate::vmir::regalloc::AllocStrategy::default(),
    };
    let (astats, sstats) = shadow_bank::allocate_and_switch(&mut f, &cfg).expect("alloc+switch");
    assert_eq!(astats.spills, 0, "no spills expected when B' holds counter");
    assert_eq!(
        sstats.split_edges, 0,
        "Alt-bank Djnz in Main-bank loop must emit 0 trampoline split edges, got {sstats:?}"
    );
    assert!(
        f.live_frame_slots().is_empty(),
        "dead Const8 must not allocate any frame slot"
    );

    let mut asm = LirEmission::new();
    lower::lower_vmir_to_lir(&f, &HashMap::new(), &mut asm).expect("lower");
    let text = asm.into_text();
    assert!(
        text.contains("exx\n    djnz reticle_like_bb1")
            || text.contains("exx\n    dec b\n    exx\n    jp nz, reticle_like_bb1"),
        "expected compact zero-trampoline Alt-counter latch:\n{text}"
    );
    assert!(
        !text.contains("__aun_ram"),
        "expected zero RAM traffic:\n{text}"
    );
}

#[test]
fn issue990_vmir_isel_covers_switch_mem_params_extern_call_memset_memcpy_and_inline_asm() {
    let src = r#"
        target pc88 : z80 {
            space MainRam @ 0x0100..0x7FFF;
            stack MainStack @ 0xF000..0xF0FF;
            allow_regs(AF', BC', DE', HL');
        }
        extern "asm" {
            #[stack(0)]
            fn ext_add(a: u8 in A, b: u8 in E) -> u8 in A clobbers(AF);
        }
        static mut BUF1: [u8; 16] = [0u8; 16];
        static mut BUF2: [u8; 16] = [0u8; 16];

        #[inline(never)]
        pub fn wide_callee(a: u8, b: u8, c: u8, d: u8, e: u16) -> u8 {
            a +% b +% c +% d +% (e as u8)
        }

        #[inline(never)]
        pub fn dispatch_and_copy(tag: u8, iters: u8) -> u8 {
            BUF1 = [0x11u8; 16];
            BUF2 = BUF1;
            let mut acc: u8 = BUF2[3];
            let mut i: u8 = iters;
            while i > 0u8 {
                let k: u8 = (acc ^ tag) & 7u8;
                let step: u8 = match k {
                    0u8 => ext_add(acc, 1u8),
                    1u8 => ext_add(acc, 2u8),
                    2u8 => ext_add(acc, 3u8),
                    3u8 => ext_add(acc, 4u8),
                    4u8 => wide_callee(acc, 1u8, 2u8, 3u8, 4u16),
                    _ => acc +% 5u8,
                };
                unsafe {
                    asm!("nop", clobbers());
                }
                acc = step;
                i = i -% 1u8;
            }
            acc
        }

        pub fn main() -> u8 { dispatch_and_copy(4u8, 2u8) }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front");
    let mut prep = aun_ir::pipeline::PrepareOptions::from_checks(
        true, false, false, false, false, false, false,
    );
    prep.internalize_whole_program_pub_fns = true;
    let prepared = aun_ir::pipeline::prepare(&prog, aun_ir::TargetArch::Z80, &prep);
    let opt_prog = prepared.as_program();
    let fi = opt_prog
        .functions
        .iter()
        .position(|f| f.name == "dispatch_and_copy")
        .expect("dispatch_and_copy");
    let func = &opt_prog.functions[fi];
    let analysis = crate::analysis::ProgramAnalysis::analyze_with_options(
        opt_prog,
        &crate::CompileOptions {
            no_shadow_regs: true,
            ..crate::CompileOptions::release()
        },
    );
    let compiled_opt = isel::compile_mir_fn_via_vmir(
        opt_prog,
        func,
        &analysis.fns[fi],
        &analysis.fns,
        &analysis.fn_clobbers,
        &regalloc::RegAllocConfig {
            has_index_regs: true,
            reserved_ix: false,
            save_ix_if_used: true,
            reserved_iy: false,
            save_iy_if_used: false,
            allowed_shadow_mask: RegMask::SHADOW_ALL,
            strategy: crate::vmir::regalloc::AllocStrategy::default(),
        },
        false,
        false,
    )
    .expect("compile_mir_fn_via_vmir err");
    let (compiled, _, _) = compiled_opt.unwrap_or_else(|| {
        panic!(
            "dispatch_and_copy bailed out! fa.ix_in_reg={} has_fast={} blocks={:#?}",
            analysis.fns[fi].ix_in_reg, analysis.fns[fi].has_ix_static_fast_entry, func.blocks
        )
    });
    assert!(
        !compiled.vmir.blocks.is_empty(),
        "expected lowered VMIR blocks"
    );
}

#[test]
fn vmir_bank_sticky_scheduler_batches_interleaved_alt_increments() {
    // Interleaved `inc de'` (Alt), `inc hl; inc de` (Main), `inc bc'` (Alt) followed by Main
    // `djnz` previously emitted 6 `exx` in the loop body; the bank-sticky DAG scheduler must
    // batch `inc bc'` right after `inc de'` and cut loop-body `exx` to at most 4!
    let mut f = VmirFunction::new(20, "batch_inc", "batch_inc");
    let p_a = f.new_vreg(RegClass::Fixed16(PhysReg16::DEAlt));
    let p_b = f.new_vreg(RegClass::Fixed16(PhysReg16::HL));
    let p_c = f.new_vreg(RegClass::Fixed16(PhysReg16::DE));
    let p_o = f.new_vreg(RegClass::Fixed16(PhysReg16::BCAlt));
    let v_cnt = f.new_vreg(RegClass::Fixed8(PhysReg8::B));
    let v_tmp = f.new_vreg(RegClass::Fixed8(PhysReg8::C));
    let v_a0 = f.new_vreg(RegClass::Fixed8(PhysReg8::A));
    let v_a1 = f.new_vreg(RegClass::Fixed8(PhysReg8::A));
    let v_a2 = f.new_vreg(RegClass::Fixed8(PhysReg8::A));
    f.entry_params = vec![(v_cnt, PhysLoc::Reg8(PhysReg8::B))];

    f.blocks = vec![
        VmirBlock {
            id: VBlockId(0),
            label: None,
            insts: vec![
                VmirInst::Const16 {
                    dst: p_a,
                    val: SymExpr::Addr(0x8000),
                },
                VmirInst::Const16 {
                    dst: p_b,
                    val: SymExpr::Addr(0x8040),
                },
                VmirInst::Const16 {
                    dst: p_c,
                    val: SymExpr::Addr(0x8080),
                },
                VmirInst::Const16 {
                    dst: p_o,
                    val: SymExpr::Addr(0x80C0),
                },
            ],
            term: VmirTerm::Jump(VBlockId(1)),
        },
        VmirBlock {
            id: VBlockId(1),
            label: None,
            insts: vec![
                VmirInst::LoadInd8 {
                    dst: v_a0,
                    base: p_a,
                    disp: 0,
                },
                VmirInst::Mov8 {
                    dst: v_tmp,
                    src: v_a0,
                },
                VmirInst::LoadInd8 {
                    dst: v_a1,
                    base: p_b,
                    disp: 0,
                },
                VmirInst::Alu8 {
                    op: AluOp8::Xor,
                    dst: Some(v_a2),
                    lhs: v_a1,
                    rhs: VOp8::VReg(v_tmp),
                },
                VmirInst::StoreInd8 {
                    base: p_o,
                    disp: 0,
                    src: VOp8::VReg(v_a2),
                },
                // Interleaved independent pointer increments (Alt, Main, Main, Alt):
                VmirInst::Inc16 { dst: p_a, src: p_a },
                VmirInst::Inc16 { dst: p_b, src: p_b },
                VmirInst::Inc16 { dst: p_c, src: p_c },
                VmirInst::Inc16 { dst: p_o, src: p_o },
            ],
            term: VmirTerm::Djnz {
                counter_in: v_cnt,
                counter_out: v_cnt,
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

    let cfg = regalloc::RegAllocConfig {
        has_index_regs: true,
        reserved_ix: false,
        save_ix_if_used: false,
        reserved_iy: false,
        save_iy_if_used: false,
        allowed_shadow_mask: RegMask::SHADOW_ALL,
        strategy: crate::vmir::regalloc::AllocStrategy::default(),
    };
    shadow_bank::allocate_and_switch(&mut f, &cfg).expect("alloc+switch");
    let loop_exx = f
        .blocks
        .iter()
        .find(|b| b.id == VBlockId(1))
        .unwrap()
        .insts
        .iter()
        .filter(|i| matches!(i, VmirInst::Exx))
        .count();
    assert!(
        loop_exx <= 4,
        "bank-sticky scheduler must batch Alt increments and emit <= 4 Exx in loop (got {loop_exx}): {:?}",
        f.blocks[1].insts
    );
}

#[test]
fn vmir_outer_loop_carried_state_parks_in_shadow_with_zero_inner_exx() {
    // Nested loop: outer depth-1 holds `outer_cnt` (B8) + `outer_ptr` (Any16) passively across a
    // GPR-saturated depth-2 inner loop (`in_p0`, `in_p1`, `in_cnt`, `in_acc` -> >6 GPR byte-slots).
    // Loop-partitioning coloring must park outer state in Shadow GPRs so the inner loop runs with
    // ZERO RAM spills AND ZERO `exx` instructions!
    let mut f = VmirFunction::new(21, "nested_part", "nested_part");
    let outer_cnt = f.new_vreg(RegClass::B8);
    let outer_ptr = f.new_vreg(RegClass::Any16);
    let inner_cnt = f.new_vreg(RegClass::B8);
    let inner_p0 = f.new_vreg(RegClass::Ptr16);
    let inner_p1 = f.new_vreg(RegClass::Any16);
    let inner_acc = f.new_vreg(RegClass::Gpr8);
    let v_ld0 = f.new_vreg(RegClass::Acc8);
    let v_ld1 = f.new_vreg(RegClass::Acc8);
    let v_sum = f.new_vreg(RegClass::Acc8);
    let v_ret = f.new_vreg(RegClass::Fixed8(PhysReg8::A));

    f.blocks = vec![
        VmirBlock {
            id: VBlockId(0),
            label: None,
            insts: vec![
                VmirInst::Const8 {
                    dst: outer_cnt,
                    val: 4,
                },
                VmirInst::Const16 {
                    dst: outer_ptr,
                    val: SymExpr::Addr(0x8000),
                },
                VmirInst::Const8 {
                    dst: inner_acc,
                    val: 0,
                },
            ],
            term: VmirTerm::Jump(VBlockId(1)),
        },
        // Outer loop header (depth 1): initialize inner loop pointers & counter.
        VmirBlock {
            id: VBlockId(1),
            label: None,
            insts: vec![
                VmirInst::Const16 {
                    dst: inner_p0,
                    val: SymExpr::Addr(0x8100),
                },
                VmirInst::Const16 {
                    dst: inner_p1,
                    val: SymExpr::Addr(0x8200),
                },
                VmirInst::Const8 {
                    dst: inner_cnt,
                    val: 8,
                },
            ],
            term: VmirTerm::Jump(VBlockId(2)),
        },
        // Inner loop body (depth 2): `outer_cnt` and `outer_ptr` are live-through untouched!
        VmirBlock {
            id: VBlockId(2),
            label: None,
            insts: vec![
                VmirInst::LoadInd8 {
                    dst: v_ld0,
                    base: inner_p0,
                    disp: 0,
                },
                VmirInst::Alu8 {
                    op: AluOp8::Add,
                    dst: Some(v_ld1),
                    lhs: v_ld0,
                    rhs: VOp8::VReg(inner_acc),
                },
                VmirInst::StoreInd8 {
                    base: inner_p1,
                    disp: 0,
                    src: VOp8::VReg(v_ld1),
                },
                VmirInst::Mov8 {
                    dst: inner_acc,
                    src: v_ld1,
                },
                VmirInst::Inc16 {
                    dst: inner_p0,
                    src: inner_p0,
                },
                VmirInst::Inc16 {
                    dst: inner_p1,
                    src: inner_p1,
                },
            ],
            term: VmirTerm::Djnz {
                counter_in: inner_cnt,
                counter_out: inner_cnt,
                target: VBlockId(2),
                fallthrough: VBlockId(3),
            },
        },
        // Outer loop latch (depth 1): uses `outer_ptr` and `outer_cnt`.
        VmirBlock {
            id: VBlockId(3),
            label: None,
            insts: vec![
                VmirInst::Mov8 {
                    dst: v_sum,
                    src: inner_acc,
                },
                VmirInst::StoreInd8 {
                    base: outer_ptr,
                    disp: 0,
                    src: VOp8::VReg(v_sum),
                },
                VmirInst::Inc16 {
                    dst: outer_ptr,
                    src: outer_ptr,
                },
            ],
            term: VmirTerm::Djnz {
                counter_in: outer_cnt,
                counter_out: outer_cnt,
                target: VBlockId(1),
                fallthrough: VBlockId(4),
            },
        },
        VmirBlock {
            id: VBlockId(4),
            label: None,
            insts: vec![VmirInst::Mov8 {
                dst: v_ret,
                src: inner_acc,
            }],
            term: VmirTerm::Ret {
                cond: None,
                vals: vec![(v_ret, PhysLoc::Reg8(PhysReg8::A))],
            },
        },
    ];

    let cfg = regalloc::RegAllocConfig {
        has_index_regs: true,
        reserved_ix: false,
        save_ix_if_used: true,
        reserved_iy: false,
        save_iy_if_used: true,
        allowed_shadow_mask: RegMask::SHADOW_ALL,
        strategy: crate::vmir::regalloc::AllocStrategy::default(),
    };
    let (astats, _) = shadow_bank::allocate_and_switch(&mut f, &cfg).expect("nested alloc");
    assert_eq!(astats.spills, 0, "expected 0 spills in nested loop");
    assert_eq!(
        f.allocated[&outer_cnt].gpr_bank(),
        Some(RegBank::Alt),
        "outer_cnt must park in Shadow B': {:?}",
        f.allocated[&outer_cnt]
    );
    assert_eq!(
        f.allocated[&outer_ptr].gpr_bank(),
        Some(RegBank::Alt),
        "outer_ptr must park in Shadow GPR pair: {:?}",
        f.allocated[&outer_ptr]
    );
    let inner_bb = f.blocks.iter().find(|b| b.id == VBlockId(2)).unwrap();
    let inner_switches = inner_bb
        .insts
        .iter()
        .filter(|i| matches!(i, VmirInst::Exx | VmirInst::ExAf))
        .count();
    assert_eq!(
        inner_switches, 0,
        "inner loop bb2 must execute 100% in Main bank with ZERO exx/ex af: {:?}",
        inner_bb.insts
    );
}

#[test]
fn vmir_weighted_cfg_entry_state_keeps_mixed_alt_loop_entry_in_alt() {
    // Mixed loop block starting AND ending in `Alt` GPR with a `Main` op in the middle:
    // weighted CFG entry-state optimization must enter `bb1` in `Alt`, emitting only 2 `Exx`
    // inside the loop (not 4!).
    let mut f = VmirFunction::new(22, "mixed_alt_hdr", "mixed_alt_hdr");
    let alt_p = f.new_vreg(RegClass::Fixed16(PhysReg16::DEAlt));
    let alt_c = f.new_vreg(RegClass::Fixed8(PhysReg8::BAlt));
    let main_p = f.new_vreg(RegClass::Fixed16(PhysReg16::HL));
    let v_a = f.new_vreg(RegClass::Fixed8(PhysReg8::A));

    f.blocks = vec![
        VmirBlock {
            id: VBlockId(0),
            label: None,
            insts: vec![
                VmirInst::Const16 {
                    dst: alt_p,
                    val: SymExpr::Addr(0x8000),
                },
                VmirInst::Const16 {
                    dst: main_p,
                    val: SymExpr::Addr(0x8100),
                },
                VmirInst::Const8 { dst: alt_c, val: 8 },
            ],
            term: VmirTerm::Jump(VBlockId(1)),
        },
        VmirBlock {
            id: VBlockId(1),
            label: None,
            insts: vec![
                VmirInst::LoadInd8 {
                    dst: v_a,
                    base: alt_p,
                    disp: 0,
                },
                VmirInst::StoreInd8 {
                    base: main_p,
                    disp: 0,
                    src: VOp8::VReg(v_a),
                },
                VmirInst::Inc16 {
                    dst: main_p,
                    src: main_p,
                },
                VmirInst::Inc16 {
                    dst: alt_p,
                    src: alt_p,
                },
                VmirInst::Dec8 {
                    dst: alt_c,
                    src: alt_c,
                },
            ],
            term: VmirTerm::CondJump {
                cond: Cond::NZ,
                then_bb: VBlockId(1),
                else_bb: VBlockId(2),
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

    let cfg = regalloc::RegAllocConfig {
        has_index_regs: true,
        reserved_ix: false,
        save_ix_if_used: false,
        reserved_iy: false,
        save_iy_if_used: false,
        allowed_shadow_mask: RegMask::SHADOW_ALL,
        strategy: crate::vmir::regalloc::AllocStrategy::default(),
    };
    shadow_bank::allocate_and_switch(&mut f, &cfg).expect("mixed alt hdr");
    let loop_exx = f
        .blocks
        .iter()
        .find(|b| b.id == VBlockId(1))
        .unwrap()
        .insts
        .iter()
        .filter(|i| matches!(i, VmirInst::Exx))
        .count();
    assert_eq!(
        loop_exx, 2,
        "mixed Alt-entry/Alt-exit loop must enter in Alt and emit only 2 Exx (not 4): {:?}",
        f.blocks[1].insts
    );
}

#[test]
fn an_escaping_slot_that_nothing_mentions_takes_no_ram() {
    let mut f = VmirFunction::new(0, "gaps", "gaps");
    let slots =
        ["a", "gone", "b"].map(|name| f.new_frame_slot(5, FrameSlotKind::Spill, name, true));
    let ptr = f.new_vreg(RegClass::Gpr16);
    let addr_of = |slot| VmirInst::FrameAddr {
        dst: ptr,
        slot,
        offset: 0,
    };
    f.blocks = vec![VmirBlock {
        id: VBlockId(0),
        label: None,
        insts: vec![addr_of(slots[0]), addr_of(slots[2])],
        term: VmirTerm::Ret {
            cond: None,
            vals: vec![],
        },
    }];
    let (offsets, bytes) = liveness::pack_live_frame_slots(&f);
    assert_eq!((offsets[&slots[2]], bytes), (5, 10));
    assert!(!offsets.contains_key(&slots[1]));
}

#[test]
fn a_slot_read_through_its_address_shares_no_ram() {
    let mut f = VmirFunction::new(0, "pointed", "pointed");
    let [early, late] =
        ["early", "late"].map(|name| f.new_frame_slot(1, FrameSlotKind::Spill, name, false));
    let byte = f.new_vreg(RegClass::Acc8);
    let ptr = f.new_vreg(RegClass::Hl16);
    let store = |slot| VmirInst::StoreFrame8 {
        slot,
        offset: 0,
        src: byte,
    };
    f.blocks = vec![VmirBlock {
        id: VBlockId(0),
        label: None,
        insts: vec![
            store(early),
            VmirInst::FrameAddr {
                dst: ptr,
                slot: early,
                offset: 0,
            },
            store(late),
            VmirInst::LoadInd8 {
                dst: byte,
                base: ptr,
                disp: 0,
            },
        ],
        term: VmirTerm::Ret {
            cond: None,
            vals: vec![],
        },
    }];
    let (offsets, bytes) = liveness::pack_live_frame_slots(&f);
    assert_ne!(offsets[&early], offsets[&late]);
    assert_eq!(bytes, 2);
}
