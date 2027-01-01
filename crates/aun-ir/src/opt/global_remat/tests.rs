use super::*;
use crate::opt::{OptConfig, optimize_program_with_config};
use crate::{ArithMode, BasicBlock, IntType, IrBinOp, IrGlobal, IrType, LocalSlot};

fn make_u8_global(name: &str) -> IrGlobal {
    IrGlobal {
        name: name.into(),
        ty: IrType::Int(IntType::U8),
        is_pub: false,
        mutable: true,
        in_rom: false,
        volatile: false,
        fixed_addr: None,
        is_extern: false,
        align: 1,
        soa: false,
        space: None,
        owner_state: None,
        owned_by_irq: None,
        export_name: None,
        zero_on_enter: false,
        export_asm_layout: None,
        init: Vec::new(),
    }
}

fn make_fn(id: u32, name: &str, ret_ty: IrType) -> IrFunction {
    IrFunction {
        id,
        name: name.into(),
        is_pub: true,
        inline_hint: Default::default(),
        is_hot: false,
        branch_hints: Default::default(),
        unroll_hints: Default::default(),
        param_count: 0,
        locals: Vec::new(),
        ret_ty,
        is_test: false,
        expected_panic: None,
        is_reentrant: false,
        interrupt_source: None,
        isr_using: None,
        allow_regs: Vec::new(),
        requires_banks: Vec::new(),
        requires_di: false,
        overlay_state: None,
        owner_state: None,
        mock_target: None,
        export_name: None,
        cycle_budget: None,
        loop_bounds: HashMap::new(),
        blocks: Vec::new(),
        next_val: 0,
        ..Default::default()
    }
}

#[test]
fn issue303_rematerializes_unmodified_global_and_skips_modified_global() {
    let mut prog = IrProgram::default();
    prog.globals.push(make_u8_global("G_FORCE"));
    prog.globals.push(make_u8_global("G_MUT"));

    let mut f_touch = make_fn(0, "touch_g1", IrType::Unit);
    f_touch.blocks.push(BasicBlock {
        id: 0,
        insts: vec![
            IrInst::AddrGlobal { dst: 0, global: 1 },
            IrInst::ConstInt {
                dst: 1,
                val: 7,
                ty: IrType::Int(IntType::U8),
            },
            IrInst::StorePtr {
                addr: 0,
                val: 1,
                ty: IrType::Int(IntType::U8),
                volatile: false,
            },
        ],
        term: Terminator::Return(None),
    });
    f_touch.next_val = 2;

    let mut f_main = make_fn(1, "main", IrType::Int(IntType::U8));
    f_main.locals = vec![
        LocalSlot::new(0, "s_force".into(), IrType::Int(IntType::U8), false),
        LocalSlot::new(1, "s_mut".into(), IrType::Int(IntType::U8), false),
    ];
    f_main.blocks.push(BasicBlock {
        id: 0,
        insts: vec![
            IrInst::AddrGlobal { dst: 0, global: 0 },
            IrInst::LoadPtr {
                dst: 1,
                addr: 0,
                ty: IrType::Int(IntType::U8),
                volatile: false,
            },
            IrInst::StoreLocal {
                slot: 0,
                val: 1,
                ty: IrType::Int(IntType::U8),
            },
            IrInst::AddrGlobal { dst: 2, global: 1 },
            IrInst::LoadPtr {
                dst: 3,
                addr: 2,
                ty: IrType::Int(IntType::U8),
                volatile: false,
            },
            IrInst::StoreLocal {
                slot: 1,
                val: 3,
                ty: IrType::Int(IntType::U8),
            },
            IrInst::Call {
                dst: None,
                func: 0,
                args: vec![],
                site_id: None,
            },
        ],
        term: Terminator::Goto(1),
    });
    f_main.blocks.push(BasicBlock {
        id: 1,
        insts: vec![
            IrInst::LoadLocal {
                dst: 4,
                slot: 0,
                ty: IrType::Int(IntType::U8),
            },
            IrInst::LoadLocal {
                dst: 5,
                slot: 1,
                ty: IrType::Int(IntType::U8),
            },
            IrInst::BinOp {
                dst: 6,
                op: IrBinOp::Add,
                ty: IrType::Int(IntType::U8),
                lhs: 4,
                rhs: 5,
                mode: ArithMode::Wrapping,
                site_id: 0,
            },
            IrInst::AddrGlobal { dst: 7, global: 0 },
            IrInst::ConstInt {
                dst: 8,
                val: 0,
                ty: IrType::Int(IntType::U8),
            },
            IrInst::StorePtr {
                addr: 7,
                val: 8,
                ty: IrType::Int(IntType::U8),
                volatile: false,
            },
        ],
        term: Terminator::Return(Some(6)),
    });
    f_main.next_val = 9;

    prog.functions.push(f_touch);
    prog.functions.push(f_main);

    let changed = rematerialize_unmodified_global_locals(&mut prog);
    assert!(changed, "expected G_FORCE slot 0 to be rematerialized");
    let main_fn = &prog.functions[1];
    let has_slot0_load = main_fn.blocks.iter().any(|b| {
        b.insts
            .iter()
            .any(|i| matches!(i, IrInst::LoadLocal { slot: 0, .. }))
    });
    let has_slot1_load = main_fn.blocks.iter().any(|b| {
        b.insts
            .iter()
            .any(|i| matches!(i, IrInst::LoadLocal { slot: 1, .. }))
    });
    assert!(!has_slot0_load, "G_FORCE slot 0 should be rematerialized");
    assert!(
        has_slot1_load,
        "G_MUT slot 1 must NOT be rematerialized across call to touch_g1"
    );
}

#[test]
fn issue303_coalesces_multi_read_spill_to_spill_copy() {
    let mut prog = IrProgram::default();
    let mut f = make_fn(0, "f", IrType::Int(IntType::U8));
    f.param_count = 1;
    f.locals = vec![
        LocalSlot::new(0, "p".into(), IrType::Int(IntType::U8), false),
        LocalSlot::new(1, "s_copy".into(), IrType::Int(IntType::U8), false),
    ];
    f.blocks.push(BasicBlock {
        id: 0,
        insts: vec![
            IrInst::LoadLocal {
                dst: 0,
                slot: 0,
                ty: IrType::Int(IntType::U8),
            },
            IrInst::StoreLocal {
                slot: 1,
                val: 0,
                ty: IrType::Int(IntType::U8),
            },
        ],
        term: Terminator::Goto(1),
    });
    f.blocks.push(BasicBlock {
        id: 1,
        insts: vec![
            IrInst::LoadLocal {
                dst: 1,
                slot: 0,
                ty: IrType::Int(IntType::U8),
            },
            IrInst::LoadLocal {
                dst: 2,
                slot: 1,
                ty: IrType::Int(IntType::U8),
            },
            IrInst::BinOp {
                dst: 3,
                op: IrBinOp::Add,
                ty: IrType::Int(IntType::U8),
                lhs: 1,
                rhs: 2,
                mode: ArithMode::Wrapping,
                site_id: 0,
            },
        ],
        term: Terminator::Return(Some(3)),
    });
    f.next_val = 4;
    prog.functions.push(f);

    optimize_program_with_config(&mut prog, &OptConfig::z80());
    let has_slot1_store = prog.functions[0].blocks.iter().any(|b| {
        b.insts
            .iter()
            .any(|i| matches!(i, IrInst::StoreLocal { slot: 1, .. }))
    });
    assert!(
        !has_slot1_store,
        "multi-read spill-to-spill copy into slot 1 should be coalesced"
    );
}

#[test]
fn issue324_rematerializes_struct_field_written_at_exit_with_sibling_field_writes() {
    // Simulates `G_HUD` (struct with `force_all` at offset 0 and `prev_score` at offset 1)
    // plus a separate array global `G_TVRAM` written with dynamic index:
    // - bb0 loads `G_HUD.force_all` into local slot 0 (`force`) and branches
    // - bb1 writes `G_HUD.prev_score` (offset 1, disjoint!) and `G_TVRAM[i]` (different global!)
    //   then reads `force` again
    // - bb2 clears `G_HUD.force_all = 0` AFTER the last read of `force` and returns
    // Slot 0 must be rematerialized directly from `G_HUD + 0`!
    let mut prog = IrProgram::default();
    let mut g_hud = make_u8_global("G_HUD");
    g_hud.ty = IrType::Array {
        elem: Box::new(IrType::Int(IntType::U8)),
        len: 4,
    };
    prog.globals.push(g_hud);
    let mut g_tvram = make_u8_global("G_TVRAM");
    g_tvram.ty = IrType::Array {
        elem: Box::new(IrType::Int(IntType::U8)),
        len: 16,
    };
    prog.globals.push(g_tvram);

    let mut f = make_fn(0, "tvram_update", IrType::Int(IntType::U8));
    f.param_count = 1;
    f.locals.push(LocalSlot::new(
        0,
        "idx".into(),
        IrType::Int(IntType::U8),
        false,
    ));
    f.locals.push(LocalSlot::new(
        1,
        "force".into(),
        IrType::Int(IntType::U8),
        false,
    ));
    // bb0: load G_HUD.force_all (off 0) -> slot 1, branch to bb1
    f.blocks.push(BasicBlock {
        id: 0,
        insts: vec![
            IrInst::AddrGlobal { dst: 0, global: 0 },
            IrInst::LoadPtr {
                dst: 1,
                addr: 0,
                ty: IrType::Int(IntType::U8),
                volatile: false,
            },
            IrInst::StoreLocal {
                slot: 1,
                val: 1,
                ty: IrType::Int(IntType::U8),
            },
        ],
        term: Terminator::Goto(1),
    });
    // bb1: write G_HUD+1 (sibling field) and G_TVRAM[idx] (dynamic other global), then read slot 1
    f.blocks.push(BasicBlock {
        id: 1,
        insts: vec![
            IrInst::AddrGlobal { dst: 2, global: 0 },
            IrInst::FieldAddr {
                dst: 3,
                base: 2,
                byte_offset: 1,
            },
            IrInst::ConstInt {
                dst: 4,
                val: 7,
                ty: IrType::Int(IntType::U8),
            },
            IrInst::StorePtr {
                addr: 3,
                val: 4,
                ty: IrType::Int(IntType::U8),
                volatile: false,
            },
            IrInst::AddrGlobal { dst: 5, global: 1 },
            IrInst::LoadLocal {
                dst: 6,
                slot: 0,
                ty: IrType::Int(IntType::U8),
            },
            IrInst::IndexAddr {
                dst: 7,
                base: 5,
                index: 6,
                elem_size: 1,
                len: 16,
                site_id: 0,
            },
            IrInst::StorePtr {
                addr: 7,
                val: 4,
                ty: IrType::Int(IntType::U8),
                volatile: false,
            },
            IrInst::LoadLocal {
                dst: 8,
                slot: 1,
                ty: IrType::Int(IntType::U8),
            },
            IrInst::StoreLocal {
                slot: 0,
                val: 8,
                ty: IrType::Int(IntType::U8),
            },
        ],
        term: Terminator::Goto(2),
    });
    // bb2: clear G_HUD.force_all (off 0) = 0 AFTER last read of slot 1, then return
    f.blocks.push(BasicBlock {
        id: 2,
        insts: vec![
            IrInst::AddrGlobal { dst: 9, global: 0 },
            IrInst::ConstInt {
                dst: 10,
                val: 0,
                ty: IrType::Int(IntType::U8),
            },
            IrInst::StorePtr {
                addr: 9,
                val: 10,
                ty: IrType::Int(IntType::U8),
                volatile: false,
            },
            IrInst::LoadLocal {
                dst: 11,
                slot: 0,
                ty: IrType::Int(IntType::U8),
            },
        ],
        term: Terminator::Return(Some(11)),
    });
    f.next_val = 12;
    prog.functions.push(f);

    let changed = rematerialize_unmodified_global_locals(&mut prog);
    assert!(
        changed,
        "issue #324: G_HUD.force_all should be rematerialized despite sibling-field write, other-global dynamic write, and trailing clear at exit"
    );
    let has_slot1_store = prog.functions[0].blocks.iter().any(|b| {
        b.insts
            .iter()
            .any(|i| matches!(i, IrInst::StoreLocal { slot: 1, .. }))
    });
    assert!(
        !has_slot1_store,
        "issue #324: entry spill store into slot 1 should be eliminated"
    );
}

#[test]
fn issue340_rematerializes_private_global_across_no_callback_extern_call() {
    let mut prog = IrProgram::default();
    prog.globals.push(make_u8_global("G_HUD_PRIV"));
    prog.externs.push(crate::IrExternFn {
        name: "_gfx_draw_gauge".into(),
        params: Vec::new(),
        ret: None,
        clobbers: None,
        requires_di: false,
        requires_banks: Vec::new(),
        fixed_addr: None,
        no_callback: true,
        owner_state: None,
        wcet_tstates: None,
        stack_bytes: None,
        max_iters: None,
        loop_bounds: HashMap::new(),
    });

    let mut f = make_fn(0, "tvram_update", IrType::Int(IntType::U8));
    f.locals.push(LocalSlot::new(
        0,
        "force".into(),
        IrType::Int(IntType::U8),
        false,
    ));
    f.blocks.push(BasicBlock {
        id: 0,
        insts: vec![
            IrInst::AddrGlobal { dst: 0, global: 0 },
            IrInst::LoadPtr {
                dst: 1,
                addr: 0,
                ty: IrType::Int(IntType::U8),
                volatile: false,
            },
            IrInst::StoreLocal {
                slot: 0,
                val: 1,
                ty: IrType::Int(IntType::U8),
            },
        ],
        term: Terminator::Goto(1),
    });
    f.blocks.push(BasicBlock {
        id: 1,
        insts: vec![
            IrInst::ExternCall {
                dst: None,
                extern_fn: 0,
                args: Vec::new(),
            },
            IrInst::LoadLocal {
                dst: 2,
                slot: 0,
                ty: IrType::Int(IntType::U8),
            },
        ],
        term: Terminator::Return(Some(2)),
    });
    f.next_val = 3;
    prog.functions.push(f);

    assert!(
        rematerialize_unmodified_global_locals(&mut prog),
        "issue #340: private internal global should rematerialize across #[no_callback] extern call"
    );
}

#[test]
fn issue347_rematerializes_non_escaping_global_across_callee_ptr_store() {
    let mut prog = IrProgram::default();
    prog.globals.push(make_u8_global("G_HUD"));

    // Callee 0: writes through a pointer parameter (like `put_str` / `tvram_flush`).
    let mut callee = make_fn(0, "put_str", IrType::Unit);
    callee.param_count = 1;
    callee.locals.push(LocalSlot::new(
        0,
        "dst".into(),
        IrType::Ref {
            inner: Box::new(IrType::Int(IntType::U8)),
            mutable: true,
        },
        false,
    ));
    callee.blocks.push(BasicBlock {
        id: 0,
        insts: vec![
            IrInst::LoadLocal {
                dst: 0,
                slot: 0,
                ty: IrType::Ref {
                    inner: Box::new(IrType::Int(IntType::U8)),
                    mutable: true,
                },
            },
            IrInst::ConstInt {
                dst: 1,
                val: 0x41,
                ty: IrType::Int(IntType::U8),
            },
            IrInst::StorePtr {
                addr: 0,
                val: 1,
                ty: IrType::Int(IntType::U8),
                volatile: false,
            },
        ],
        term: Terminator::Return(None),
    });
    callee.next_val = 2;
    prog.functions.push(callee);

    // Caller 1: loads non-escaping G_HUD, calls put_str with a local buffer, then reloads slot.
    let mut caller = make_fn(1, "tvram_update", IrType::Int(IntType::U8));
    caller.locals.push(LocalSlot::new(
        0,
        "force".into(),
        IrType::Int(IntType::U8),
        false,
    ));
    caller.locals.push(LocalSlot::new(
        1,
        "buf".into(),
        IrType::Int(IntType::U8),
        true,
    ));
    caller.blocks.push(BasicBlock {
        id: 0,
        insts: vec![
            IrInst::AddrGlobal { dst: 0, global: 0 },
            IrInst::LoadPtr {
                dst: 1,
                addr: 0,
                ty: IrType::Int(IntType::U8),
                volatile: false,
            },
            IrInst::StoreLocal {
                slot: 0,
                val: 1,
                ty: IrType::Int(IntType::U8),
            },
        ],
        term: Terminator::Goto(1),
    });
    caller.blocks.push(BasicBlock {
        id: 1,
        insts: vec![
            IrInst::AddrLocal { dst: 2, slot: 1 },
            IrInst::Call {
                dst: None,
                func: 0,
                args: vec![2],
                site_id: None,
            },
            IrInst::LoadLocal {
                dst: 3,
                slot: 0,
                ty: IrType::Int(IntType::U8),
            },
        ],
        term: Terminator::Return(Some(3)),
    });
    caller.next_val = 4;
    prog.functions.push(caller);

    assert!(
        rematerialize_unmodified_global_locals(&mut prog),
        "issue #347: non-escaping global should rematerialize across callee unknown-pointer store"
    );
}

#[test]
fn issue406_rematerializes_fixed_addr_global_across_pure_callee_ptr_store() {
    let mut prog = IrProgram::default();
    let mut g_time = make_u8_global("G_TIME");
    g_time.fixed_addr = Some(0xEC8C);
    prog.globals.push(g_time);

    // Pure Aun callee writing through a pointer param (e.g. hud_put_2d writing to TVRAM).
    let mut callee = make_fn(0, "hud_put_2d", IrType::Unit);
    callee.param_count = 1;
    callee.locals.push(LocalSlot::new(
        0,
        "dst".into(),
        IrType::Ref {
            inner: Box::new(IrType::Int(IntType::U8)),
            mutable: true,
        },
        false,
    ));
    callee.blocks.push(BasicBlock {
        id: 0,
        insts: vec![
            IrInst::LoadLocal {
                dst: 0,
                slot: 0,
                ty: IrType::Ref {
                    inner: Box::new(IrType::Int(IntType::U8)),
                    mutable: true,
                },
            },
            IrInst::ConstInt {
                dst: 1,
                val: 0x30,
                ty: IrType::Int(IntType::U8),
            },
            IrInst::StorePtr {
                addr: 0,
                val: 1,
                ty: IrType::Int(IntType::U8),
                volatile: false,
            },
        ],
        term: Terminator::Return(None),
    });
    callee.next_val = 2;
    prog.functions.push(callee);

    let mut caller = make_fn(1, "hud_update_time", IrType::Int(IntType::U8));
    caller.locals.push(LocalSlot::new(
        0,
        "t".into(),
        IrType::Int(IntType::U8),
        false,
    ));
    caller.locals.push(LocalSlot::new(
        1,
        "buf".into(),
        IrType::Int(IntType::U8),
        true,
    ));
    caller.blocks.push(BasicBlock {
        id: 0,
        insts: vec![
            IrInst::AddrGlobal { dst: 0, global: 0 },
            IrInst::LoadPtr {
                dst: 1,
                addr: 0,
                ty: IrType::Int(IntType::U8),
                volatile: false,
            },
            IrInst::StoreLocal {
                slot: 0,
                val: 1,
                ty: IrType::Int(IntType::U8),
            },
        ],
        term: Terminator::Goto(1),
    });
    caller.blocks.push(BasicBlock {
        id: 1,
        insts: vec![
            IrInst::AddrLocal { dst: 2, slot: 1 },
            IrInst::Call {
                dst: None,
                func: 0,
                args: vec![2],
                site_id: None,
            },
            IrInst::LoadLocal {
                dst: 3,
                slot: 0,
                ty: IrType::Int(IntType::U8),
            },
        ],
        term: Terminator::Return(Some(3)),
    });
    caller.next_val = 4;
    prog.functions.push(caller);

    assert!(
        rematerialize_unmodified_global_locals(&mut prog),
        "issue #406: non-escaping fixed-addr global should rematerialize across pure callee ptr store"
    );
}

#[test]
fn issue579_sinks_snapshot_store_to_dominator_above_post_call_read_lca() {
    // Reproduces #579 (`hud_update_time`):
    // - bb0 loads global 0 -> slot 1 (`tl`), branches on `force` (slot 0) to bb3 or bb1.
    // - bb1 reads slot 1 (`tl`), branches to bb3 or bb2 (early return).
    // - bb3 calls `clobber_g0` (which writes global 0) and branches to bb4 / bb5.
    // - bb4 (dominated by bb3, below the modifying call) reads slot 1 (`tl`).
    // The LCA of remaining reads is bb4 (modified on path from bb0 via bb3), so the pass
    // must walk up the dominator tree to bb3 and sink `LoadPtr + StoreLocal(slot 1)` there!
    let mut prog = IrProgram::default();
    prog.globals.push(make_u8_global("G_TIME"));

    let mut clobber = make_fn(0, "clobber_g0", IrType::Unit);
    clobber.blocks.push(BasicBlock {
        id: 0,
        insts: vec![
            IrInst::AddrGlobal { dst: 0, global: 0 },
            IrInst::ConstInt {
                dst: 1,
                val: 99,
                ty: IrType::Int(IntType::U8),
            },
            IrInst::StorePtr {
                addr: 0,
                val: 1,
                ty: IrType::Int(IntType::U8),
                volatile: false,
            },
        ],
        term: Terminator::Return(None),
    });
    clobber.next_val = 2;
    prog.functions.push(clobber);

    let mut f = make_fn(1, "hud_update_time", IrType::Int(IntType::U8));
    f.param_count = 1;
    f.locals.push(LocalSlot::new(
        0,
        "force".into(),
        IrType::Int(IntType::U8),
        false,
    ));
    f.locals.push(LocalSlot::new(
        1,
        "tl".into(),
        IrType::Int(IntType::U8),
        false,
    ));
    // bb0: load G_TIME -> slot 1; if force != 0 -> bb3 else bb1
    f.blocks.push(BasicBlock {
        id: 0,
        insts: vec![
            IrInst::AddrGlobal { dst: 0, global: 0 },
            IrInst::LoadPtr {
                dst: 1,
                addr: 0,
                ty: IrType::Int(IntType::U8),
                volatile: false,
            },
            IrInst::StoreLocal {
                slot: 1,
                val: 1,
                ty: IrType::Int(IntType::U8),
            },
            IrInst::LoadLocal {
                dst: 2,
                slot: 0,
                ty: IrType::Int(IntType::U8),
            },
            IrInst::ConstInt {
                dst: 3,
                val: 0,
                ty: IrType::Int(IntType::U8),
            },
            IrInst::BinOp {
                dst: 4,
                op: IrBinOp::Ne,
                ty: IrType::Bool,
                lhs: 2,
                rhs: 3,
                mode: ArithMode::Wrapping,
                site_id: 0,
            },
        ],
        term: Terminator::Branch {
            cond: 4,
            then_bb: 3,
            else_bb: 1,
        },
    });
    // bb1: guard reads slot 1; if != 0 -> bb3 else bb2 (early return)
    f.blocks.push(BasicBlock {
        id: 1,
        insts: vec![
            IrInst::LoadLocal {
                dst: 5,
                slot: 1,
                ty: IrType::Int(IntType::U8),
            },
            IrInst::BinOp {
                dst: 6,
                op: IrBinOp::Ne,
                ty: IrType::Bool,
                lhs: 5,
                rhs: 3,
                mode: ArithMode::Wrapping,
                site_id: 0,
            },
        ],
        term: Terminator::Branch {
            cond: 6,
            then_bb: 3,
            else_bb: 2,
        },
    });
    // bb2: early return
    f.blocks.push(BasicBlock {
        id: 2,
        insts: vec![],
        term: Terminator::Return(Some(3)),
    });
    // bb3: calls clobber_g0, then branches to bb4
    f.blocks.push(BasicBlock {
        id: 3,
        insts: vec![IrInst::Call {
            dst: None,
            func: 0,
            args: vec![],
            site_id: None,
        }],
        term: Terminator::Goto(4),
    });
    // bb4: post-call read of slot 1 (LCA = bb4, below clobber_g0 in bb3!)
    f.blocks.push(BasicBlock {
        id: 4,
        insts: vec![IrInst::LoadLocal {
            dst: 7,
            slot: 1,
            ty: IrType::Int(IntType::U8),
        }],
        term: Terminator::Return(Some(7)),
    });
    f.next_val = 8;
    prog.functions.push(f);

    assert!(rematerialize_unmodified_global_locals(&mut prog));
    let func = &prog.functions[1];
    let bb0_has_store = func.blocks[0]
        .insts
        .iter()
        .any(|i| matches!(i, IrInst::StoreLocal { slot: 1, .. }));
    let bb3_has_store_before_call = {
        let store_pos = func.blocks[3]
            .insts
            .iter()
            .position(|i| matches!(i, IrInst::StoreLocal { slot: 1, .. }));
        let call_pos = func.blocks[3]
            .insts
            .iter()
            .position(|i| matches!(i, IrInst::Call { .. }));
        matches!((store_pos, call_pos), (Some(s), Some(c)) if s < c)
    };
    assert!(
        !bb0_has_store,
        "issue #579: bb0 must not eagerly spill slot 1 before early-return guard"
    );
    assert!(
        bb3_has_store_before_call,
        "issue #579: snapshot store of slot 1 must sink into bb3 before modifying call"
    );
}

#[test]
fn issue603_does_not_sink_snapshot_to_postdominator_when_load_still_used_in_entry() {
    // Reproduces #603 Example 1 (`render_vfx`):
    // - bb0 loads global 0 -> val 1, stores val 1 to slot 0, and ALSO uses val 1 in bb0
    //   (`val 1 & 1` branching to bb1 or bb2).
    // - bb1 jumps to bb2; bb2 post-dominates bb0 (no early-return bypass!), calls clobber_g0,
    //   then reads slot 0 in bb3.
    // Sinking StoreLocal(slot 0) into bb2 would duplicate LoadPtr(global 0) on 100% of paths.
    let mut prog = IrProgram::default();
    prog.globals.push(make_u8_global("G_TICK"));

    let mut clobber = make_fn(0, "clobber_g0", IrType::Unit);
    clobber.blocks.push(BasicBlock {
        id: 0,
        insts: vec![
            IrInst::AddrGlobal { dst: 0, global: 0 },
            IrInst::ConstInt {
                dst: 1,
                val: 0,
                ty: IrType::Int(IntType::U8),
            },
            IrInst::StorePtr {
                addr: 0,
                val: 1,
                ty: IrType::Int(IntType::U8),
                volatile: false,
            },
        ],
        term: Terminator::Return(None),
    });
    clobber.next_val = 2;
    prog.functions.push(clobber);

    let mut f = make_fn(1, "render_vfx", IrType::Int(IntType::U8));
    f.locals.push(LocalSlot::new(
        0,
        "tick".into(),
        IrType::Int(IntType::U8),
        false,
    ));
    f.blocks.push(BasicBlock {
        id: 0,
        insts: vec![
            IrInst::AddrGlobal { dst: 0, global: 0 },
            IrInst::LoadPtr {
                dst: 1,
                addr: 0,
                ty: IrType::Int(IntType::U8),
                volatile: false,
            },
            IrInst::StoreLocal {
                slot: 0,
                val: 1,
                ty: IrType::Int(IntType::U8),
            },
            IrInst::ConstInt {
                dst: 2,
                val: 1,
                ty: IrType::Int(IntType::U8),
            },
            IrInst::BinOp {
                dst: 3,
                op: IrBinOp::BitAnd,
                lhs: 1,
                rhs: 2,
                ty: IrType::Int(IntType::U8),
                mode: ArithMode::Wrapping,
                site_id: 0,
            },
            IrInst::ConstInt {
                dst: 4,
                val: 0,
                ty: IrType::Int(IntType::U8),
            },
            IrInst::BinOp {
                dst: 5,
                op: IrBinOp::Ne,
                lhs: 3,
                rhs: 4,
                ty: IrType::Bool,
                mode: ArithMode::Wrapping,
                site_id: 0,
            },
        ],
        term: Terminator::Branch {
            cond: 5,
            then_bb: 1,
            else_bb: 2,
        },
    });
    f.blocks.push(BasicBlock {
        id: 1,
        insts: vec![],
        term: Terminator::Goto(2),
    });
    f.blocks.push(BasicBlock {
        id: 2,
        insts: vec![IrInst::Call {
            dst: None,
            func: 0,
            args: vec![],
            site_id: None,
        }],
        term: Terminator::Goto(3),
    });
    f.blocks.push(BasicBlock {
        id: 3,
        insts: vec![IrInst::LoadLocal {
            dst: 6,
            slot: 0,
            ty: IrType::Int(IntType::U8),
        }],
        term: Terminator::Return(Some(6)),
    });
    f.next_val = 7;
    prog.functions.push(f);

    assert!(!rematerialize_unmodified_global_locals(&mut prog));
    let func = &prog.functions[1];
    assert!(
        func.blocks[0]
            .insts
            .iter()
            .any(|i| matches!(i, IrInst::StoreLocal { slot: 0, .. })),
        "issue #603: StoreLocal must remain in bb0 instead of duplicating LoadPtr in post-dominator bb2"
    );
    assert!(
        !func.blocks[2]
            .insts
            .iter()
            .any(|i| matches!(i, IrInst::LoadPtr { .. })),
        "issue #603: bb2 must not get a duplicate LoadPtr"
    );
}

#[test]
fn issue951_skips_full_remat_into_call_free_loop() {
    let mut prog = IrProgram::default();
    prog.globals.push(make_u8_global("G_N"));
    let u8t = IrType::Int(IntType::U8);
    let mut f = make_fn(0, "leaf_loop", u8t.clone());
    f.locals
        .push(LocalSlot::new(0, "n".into(), u8t.clone(), false));
    f.locals
        .push(LocalSlot::new(1, "i".into(), u8t.clone(), true));
    f.blocks.push(BasicBlock {
        id: 0,
        insts: vec![
            IrInst::AddrGlobal { dst: 0, global: 0 },
            IrInst::LoadPtr {
                dst: 1,
                addr: 0,
                ty: u8t.clone(),
                volatile: false,
            },
            IrInst::StoreLocal {
                slot: 0,
                val: 1,
                ty: u8t.clone(),
            },
            IrInst::ConstInt {
                dst: 2,
                ty: u8t.clone(),
                val: 0,
            },
            IrInst::StoreLocal {
                slot: 1,
                val: 2,
                ty: u8t.clone(),
            },
        ],
        term: Terminator::Goto(1),
    });
    f.blocks.push(BasicBlock {
        id: 1,
        insts: vec![
            IrInst::LoadLocal {
                dst: 3,
                slot: 1,
                ty: u8t.clone(),
            },
            IrInst::LoadLocal {
                dst: 4,
                slot: 0,
                ty: u8t.clone(),
            },
            IrInst::BinOp {
                dst: 5,
                op: IrBinOp::Lt,
                mode: ArithMode::Wrapping,
                ty: u8t.clone(),
                lhs: 3,
                rhs: 4,
                site_id: 0,
            },
        ],
        term: Terminator::Branch {
            cond: 5,
            then_bb: 2,
            else_bb: 3,
        },
    });
    f.blocks.push(BasicBlock {
        id: 2,
        insts: vec![
            IrInst::LoadLocal {
                dst: 6,
                slot: 1,
                ty: u8t.clone(),
            },
            IrInst::ConstInt {
                dst: 7,
                ty: u8t.clone(),
                val: 1,
            },
            IrInst::BinOp {
                dst: 8,
                op: IrBinOp::Add,
                mode: ArithMode::Wrapping,
                ty: u8t.clone(),
                lhs: 6,
                rhs: 7,
                site_id: 0,
            },
            IrInst::StoreLocal {
                slot: 1,
                val: 8,
                ty: u8t.clone(),
            },
        ],
        term: Terminator::Goto(1),
    });
    f.blocks.push(BasicBlock {
        id: 3,
        insts: vec![IrInst::LoadLocal {
            dst: 9,
            slot: 1,
            ty: u8t,
        }],
        term: Terminator::Return(Some(9)),
    });
    f.next_val = 10;
    prog.functions.push(f);

    assert!(!rematerialize_unmodified_global_locals(&mut prog));
    assert!(
        !prog.functions[0].blocks[1]
            .insts
            .iter()
            .any(|i| matches!(i, IrInst::LoadPtr { .. })),
        "issue #951: call-free loop header must not receive a rematerialized global LoadPtr"
    );
}

#[test]
fn a_global_is_read_after_a_call_that_does_not_write_it() {
    let u8t = IrType::Int(IntType::U8);
    for (read, pinned, late) in [(0, false, true), (1, false, false), (0, true, false)] {
        let mut prog = IrProgram::default();
        prog.globals.push(make_u8_global("G_SUM"));
        prog.globals.push(make_u8_global("G_OTHER"));
        let mut step = make_fn(0, "step", u8t.clone());
        step.blocks.push(BasicBlock {
            id: 0,
            insts: vec![
                IrInst::AddrGlobal { dst: 0, global: 1 },
                IrInst::ConstInt {
                    dst: 1,
                    val: 7,
                    ty: u8t.clone(),
                },
                IrInst::StorePtr {
                    addr: 0,
                    val: 1,
                    ty: u8t.clone(),
                    volatile: false,
                },
            ],
            term: Terminator::Return(Some(1)),
        });
        step.next_val = 2;
        prog.functions.push(step);
        let mut main = make_fn(1, "main", u8t.clone());
        let mut insts = vec![
            IrInst::AddrGlobal {
                dst: 0,
                global: read,
            },
            IrInst::LoadPtr {
                dst: 1,
                addr: 0,
                ty: u8t.clone(),
                volatile: false,
            },
            IrInst::Call {
                dst: Some(2),
                func: 0,
                args: vec![],
                site_id: None,
            },
            IrInst::BinOp {
                dst: 3,
                op: IrBinOp::Add,
                mode: ArithMode::Wrapping,
                ty: u8t.clone(),
                lhs: 1,
                rhs: 2,
                site_id: 0,
            },
        ];
        if pinned {
            insts.insert(2, IrInst::CriticalExit);
        }
        main.blocks.push(BasicBlock {
            id: 0,
            insts,
            term: Terminator::Return(Some(3)),
        });
        main.next_val = 4;
        prog.functions.push(main);

        assert_eq!(rematerialize_unmodified_global_locals(&mut prog), late);
        let insts = &prog.functions[1].blocks[0].insts;
        let at = |f: fn(&IrInst) -> bool| insts.iter().position(f);
        assert_eq!(
            at(|i| matches!(i, IrInst::LoadPtr { .. })) > at(|i| matches!(i, IrInst::Call { .. })),
            late,
            "{insts:?}"
        );
    }
}
