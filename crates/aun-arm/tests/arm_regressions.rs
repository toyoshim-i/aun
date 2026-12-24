use aun_arm::{CompileOptions, compile_arm};

#[test]
fn issue910_hot_byte_copy_is_unrolled() {
    let src = r#"
        target pico2 : arm(cortex_m33) {
            space XipFlash @ 0x10000000..0x103FFFFF;
            space SramCode @ 0x20000000..0x2003FFFF;
            space SramData @ 0x20040000..0x2007FFFF;
            stack Msp      @ 0x20081000..0x20081FFF;
        }
        static mut BUF: [u8; 64];
        #[hot]
        #[inline(never)]
        fn shift_scope() {
            for i in 0u8..48u8 { BUF[i] = BUF[i +% 16u8]; }
        }
        pub fn main() { shift_scope(); }
    "#;
    let prog = aun_front::compile_str(0, src).unwrap();
    let out = compile_arm(&prog, CompileOptions::release()).unwrap();
    let body = out.asm_listing.split("// fn shift_scope").nth(1).unwrap();
    let body = body.split("// fn ").next().unwrap();
    assert!(body.matches("    str").count() >= 4, "{body}");
}

#[test]
fn issue911_avoid_materializing_shifted_mask() {
    let src = r#"
        target pico2 : arm(cortex_m33) {
            space XipFlash @ 0x10000000..0x103FFFFF;
            space SramCode @ 0x20000000..0x2003FFFF;
            space SramData @ 0x20040000..0x2007FFFF;
            stack Msp      @ 0x20081000..0x20081FFF;
        }
        volatile static mut OUT: u32 @ 0x20040100;
        #[inline(never)]
        pub fn pack(x: u32) {
            OUT = 0x007F5304u32 | (((x >> 8u32) & 0xFFu32) << 24u32);
        }
        pub fn main() { pack(OUT); }
    "#;
    let prog = aun_front::compile_str(0, src).unwrap();
    let out = compile_arm(&prog, CompileOptions::release()).unwrap();
    let body = out
        .asm_listing
        .split("// fn pack")
        .nth(1)
        .unwrap()
        .split("// fn ")
        .next()
        .unwrap();
    assert!(!body.contains("0xFF00") && body.contains("lsl"), "{body}");
}

#[allow(dead_code)]
#[path = "support/thumb_vm.rs"]
mod thumb_vm;

#[test]
fn issue915_predicate_wrapping_negate_for_abs() {
    let src = r#"
        target pico2 : arm(cortex_m33) {
            space XipFlash @ 0x10000000..0x103FFFFF;
            space SramCode @ 0x20000000..0x2003FFFF;
            space SramData @ 0x20040000..0x2007FFFF;
            stack Msp      @ 0x20081000..0x20081FFF;
        }
        volatile static mut IN: i32 @ 0x20040100;
        volatile static mut OUT: [i32;4] @ 0x20040200;
        #[inline(never)]
        pub fn magnitude(x:i32)->i32 { let a = if x < 0i32 {0i32 -% x} else {x}; IN = a; a }
        pub fn main() {
            IN = -23i32;
            OUT[0] = magnitude(IN);
            IN = 17i32;
            OUT[1] = magnitude(IN);
            IN = 0i32;
            OUT[2] = magnitude(IN);
            IN = 0x80000000u32 as i32;
            OUT[3] = magnitude(IN);
        }
    "#;
    let prog = aun_front::compile_str(0, src).unwrap();
    let out = compile_arm(&prog, CompileOptions::release()).unwrap();
    let body = out
        .asm_listing
        .split("// fn magnitude")
        .nth(1)
        .unwrap()
        .split("// fn ")
        .next()
        .unwrap();
    assert!(body.contains("it lt\n    rsblt"), "{body}");
    let mut vm = thumb_vm::ThumbVm::new();
    vm.load_flash(&out.resident_bin);
    assert!(matches!(vm.run(100000), thumb_vm::StopReason::HaltLoop(_)));
    for (i, v) in [23, 17, 0, 0x80000000].into_iter().enumerate() {
        assert_eq!(vm.read32(0x20040200 + i as u32 * 4), v);
    }
}

#[test]
fn issue927_spin_header_does_not_make_request_base_cold() {
    use aun_ir::{BasicBlock, IntType, IrInst, IrType, Terminator};
    let mut p = aun_front::compile_str(
        0,
        r#"
        target pico2 : arm(cortex_m33) {
            space XipFlash @ 0x10000000..0x103FFFFF;
            space SramCode @ 0x20000000..0x2003FFFF;
            space SramData @ 0x20040000..0x2007FFFF;
            stack Msp @ 0x20081000..0x20081FFF;
        }
        static mut DATA: u32;
        pub fn main() {}
    "#,
    )
    .unwrap();
    // One free register. The buffer base is used twice per request, the
    // captured value once. Neither is accessed while waiting for the FIFO.
    let ty = IrType::Int(IntType::U32);
    let load = |dst| IrInst::LoadPtr {
        dst,
        addr: 0,
        ty: ty.clone(),
        volatile: true,
    };
    let f = &mut p.functions[0];
    f.next_val = 5;
    f.blocks = vec![
        BasicBlock {
            id: 0,
            insts: vec![IrInst::AddrGlobal { dst: 0, global: 0 }, load(1)],
            term: Terminator::Goto(1),
        },
        BasicBlock {
            id: 1,
            insts: vec![IrInst::ConstBool { dst: 2, val: false }],
            term: Terminator::Branch {
                cond: 2,
                then_bb: 1,
                else_bb: 2,
            },
        },
        BasicBlock {
            id: 2,
            insts: vec![
                load(3),
                IrInst::StorePtr {
                    addr: 0,
                    val: 1,
                    ty,
                    volatile: true,
                },
            ],
            term: Terminator::Goto(1),
        },
    ];
    let alloc = aun_ir::regalloc::allocate_cross_block_regs(
        &p,
        &p.functions[0],
        &[(0, 4), (1, 4), (2, 1), (3, 4)].into(),
        4,
        1,
    );
    assert_eq!(alloc.val_regs.get(&0), Some(&0), "{alloc:?}");
}

#[test]
fn unroll_goal_and_local_overrides() {
    use aun_ir::OptGoal::{Size, Speed};
    let stores = |goal, file_goal: Option<aun_ir::OptGoal>, attr: &str, hint: &str| {
        let src = format!(
            r#"
            target pico2 : arm(cortex_m33) {{
                space XipFlash @ 0x10000000..0x103FFFFF;
                space SramCode @ 0x20000000..0x2003FFFF;
                space SramData @ 0x20040000..0x2007FFFF;
                stack Msp @ 0x20081000..0x20081FFF;
            }}
            static mut BUF: [u32; 64];
            {attr}
            #[inline(never)]
            pub fn shift_scope() {{
                {hint}
                for i in 0u32..25u32 {{ BUF[i] = BUF[i +% 25u32] ^ i; }}
            }}
            pub fn main() {{ shift_scope(); }}
        "#
        );
        let mut prog = aun_front::compile_str(0, &src).unwrap();
        prog.opt_goal = goal;
        if let Some(g) = file_goal {
            prog.fn_opt_goals.insert(
                prog.functions
                    .iter()
                    .find(|f| f.name == "shift_scope")
                    .unwrap()
                    .id,
                g,
            );
        }
        let out = compile_arm(&prog, CompileOptions::release()).unwrap();
        let body = out
            .asm_listing
            .split("// fn shift_scope")
            .nth(1)
            .unwrap()
            .split("// fn ")
            .next()
            .unwrap();
        body.matches("    str").count()
    };
    let speed = stores(Speed, None, "", "");
    let size = stores(Size, None, "", "");
    assert!(speed > size, "speed={speed}, size={size}");
    assert_eq!(stores(Size, None, "#[hot]", ""), speed);
    assert_eq!(stores(Speed, Some(Size), "", ""), size);
    assert_eq!(stores(Size, Some(Speed), "", ""), speed);
    assert_eq!(stores(Size, None, "", "#[unroll(95%)]"), speed);
    assert_eq!(stores(Size, None, "#[hot]", "#[unroll(0%)]"), size);
}
