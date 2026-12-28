use super::*;

fn make_struct_scan_fn(multi_field: bool) -> IrFunction {
    let u8t = IrType::Int(IntType::U8);
    let mut f = IrFunction {
        id: 0,
        name: "scan".into(),
        locals: vec![
            LocalSlot::new(0, "i".into(), u8t.clone(), true),
            LocalSlot::new(1, "acc".into(), u8t.clone(), true),
        ],
        ret_ty: u8t.clone(),
        is_pub: true,
        ..IrFunction::default()
    };
    let mut nv = 0u32;
    let mut v = || {
        let id = nv;
        nv += 1;
        id
    };
    let c0 = v();
    let c0_acc = v();
    let bb0 = BasicBlock {
        id: 0,
        insts: vec![
            IrInst::ConstInt {
                dst: c0,
                ty: u8t.clone(),
                val: 0,
            },
            IrInst::StoreLocal {
                slot: 0,
                val: c0,
                ty: u8t.clone(),
            },
            IrInst::ConstInt {
                dst: c0_acc,
                ty: u8t.clone(),
                val: 0,
            },
            IrInst::StoreLocal {
                slot: 1,
                val: c0_acc,
                ty: u8t.clone(),
            },
        ],
        term: Terminator::Goto(1),
    };
    let i_hdr = v();
    let c10 = v();
    let cmp = v();
    let bb1 = BasicBlock {
        id: 1,
        insts: vec![
            IrInst::LoadLocal {
                dst: i_hdr,
                slot: 0,
                ty: u8t.clone(),
            },
            IrInst::ConstInt {
                dst: c10,
                ty: u8t.clone(),
                val: 10,
            },
            IrInst::BinOp {
                dst: cmp,
                op: IrBinOp::Lt,
                mode: ArithMode::Wrapping,
                ty: u8t.clone(),
                lhs: i_hdr,
                rhs: c10,
                site_id: 0,
            },
        ],
        term: Terminator::Branch {
            cond: cmp,
            then_bb: 2,
            else_bb: 3,
        },
    };
    let gaddr = v();
    let i_body = v();
    let elem = v();
    let f5 = v();
    let ld5 = v();
    let acc_ld = v();
    let mut body_insts = vec![
        IrInst::AddrGlobal {
            dst: gaddr,
            global: 0,
        },
        IrInst::LoadLocal {
            dst: i_body,
            slot: 0,
            ty: u8t.clone(),
        },
        IrInst::IndexAddr {
            dst: elem,
            base: gaddr,
            index: i_body,
            elem_size: 6,
            len: 10,
            site_id: 0,
        },
        IrInst::FieldAddr {
            dst: f5,
            base: elem,
            byte_offset: 5,
        },
        IrInst::LoadPtr {
            dst: ld5,
            addr: f5,
            ty: u8t.clone(),
            volatile: false,
        },
        IrInst::LoadLocal {
            dst: acc_ld,
            slot: 1,
            ty: u8t.clone(),
        },
    ];
    let mut combined = ld5;
    if multi_field {
        let f2 = v();
        let ld2 = v();
        let or1 = v();
        body_insts.push(IrInst::FieldAddr {
            dst: f2,
            base: elem,
            byte_offset: 2,
        });
        body_insts.push(IrInst::LoadPtr {
            dst: ld2,
            addr: f2,
            ty: u8t.clone(),
            volatile: false,
        });
        body_insts.push(IrInst::BinOp {
            dst: or1,
            op: IrBinOp::BitOr,
            mode: ArithMode::Wrapping,
            ty: u8t.clone(),
            lhs: ld5,
            rhs: ld2,
            site_id: 0,
        });
        combined = or1;
    }
    let acc_new = v();
    let c1 = v();
    let i_next = v();
    body_insts.extend([
        IrInst::BinOp {
            dst: acc_new,
            op: IrBinOp::BitOr,
            mode: ArithMode::Wrapping,
            ty: u8t.clone(),
            lhs: acc_ld,
            rhs: combined,
            site_id: 0,
        },
        IrInst::StoreLocal {
            slot: 1,
            val: acc_new,
            ty: u8t.clone(),
        },
        IrInst::ConstInt {
            dst: c1,
            ty: u8t.clone(),
            val: 1,
        },
        IrInst::BinOp {
            dst: i_next,
            op: IrBinOp::Add,
            mode: ArithMode::Wrapping,
            ty: u8t.clone(),
            lhs: i_body,
            rhs: c1,
            site_id: 0,
        },
        IrInst::StoreLocal {
            slot: 0,
            val: i_next,
            ty: u8t.clone(),
        },
    ]);
    let bb2 = BasicBlock {
        id: 2,
        insts: body_insts,
        term: Terminator::Goto(1),
    };
    let ret_v = v();
    let bb3 = BasicBlock {
        id: 3,
        insts: vec![IrInst::LoadLocal {
            dst: ret_v,
            slot: 1,
            ty: u8t,
        }],
        term: Terminator::Return(Some(ret_v)),
    };
    f.blocks = vec![bb0, bb1, bb2, bb3];
    f.next_val = nv;
    f
}

#[test]
fn osr_biases_single_post_index_field_offset_into_preheader() {
    let mut f = make_struct_scan_fn(false);
    assert!(reduce_loop_index_addrs(&mut f, true));
    // Preheader (bb0) must bias the stepped pointer by +5.
    assert!(
        f.blocks[0]
            .insts
            .iter()
            .any(|i| matches!(i, IrInst::FieldAddr { byte_offset: 5, .. })),
        "expected preheader FieldAddr(+5), got: {:?}",
        f.blocks[0].insts
    );
    // Loop body (bb2) must have zero FieldAddr instructions left!
    assert!(
        !f.blocks[2]
            .insts
            .iter()
            .any(|i| matches!(i, IrInst::FieldAddr { .. })),
        "expected zero in-loop FieldAddr after single-field OSR biasing, got: {:?}",
        f.blocks[2].insts
    );

    // Multi-field loop (offsets +5 and +2) must keep in-loop FieldAddrs untouched so
    // struct base alignment and multi-field indexed addressing are preserved.
    let mut mf = make_struct_scan_fn(true);
    assert!(reduce_loop_index_addrs(&mut mf, true));
    let in_loop_fields: Vec<u16> = mf.blocks[2]
        .insts
        .iter()
        .filter_map(|i| match i {
            IrInst::FieldAddr { byte_offset, .. } => Some(*byte_offset),
            _ => None,
        })
        .collect();
    assert_eq!(in_loop_fields, vec![5, 2]);
}
