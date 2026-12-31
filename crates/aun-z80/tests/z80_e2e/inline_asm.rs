//! Inline assembly operands and naked functions.

use super::*;

#[test]
fn z80_e2e_issue177_phase_b_naked_fn_abi_fn_ptr_and_inline_data() {
    let src = r#"
        struct Ball {
            x: u8,
            y: u8,
            vx: u8,
        }

        #[stack(4)]
        pub type StepFn = extern "asm" fn(b: &mut Ball in HL, k: u8 in A) -> u8 in A clobbers(A, B, C, H, L, F);

        #[naked]
        #[stack(4)]
        #[wcet(120T)]
        pub fn step_ball(b: &mut Ball in HL, k: u8 in A) -> u8 in A clobbers(A, B, C, H, L, F) {
            asm!(
                "ld b, a\n",
                "push hl\n",
                "ld c, {offset_of(Ball, vx)}\n",
                "ld a, l\n",
                "add a, c\n",
                "ld l, a\n",
                "jr nc, 1$\n",
                "inc h\n",
                "1$:\n",
                "ld c, (hl)\n",
                "pop hl\n",
                "ld a, (hl)\n",
                "2$:\n",
                "add a, c\n",
                "djnz 2$\n",
                "ld c, a\n",
                "ld a, (.Lbonus)\n",
                "add a, c\n",
                "ld (hl), a\n",
                "ret\n",
                ".Lbonus:\n",
                ".db 0x05\n",
            );
        }

        static mut G_BALL: Ball;

        pub fn main() -> u16 {
            G_BALL.x = 10u8;
            G_BALL.y = 20u8;
            G_BALL.vx = 3u8;
            // Direct call: x = 10 + 3*2 + 5 = 21 (0x15)
            let r1: u8 = step_ball(&mut G_BALL, 2u8);
            // Indirect call via typed fn ptr (#169): x = 21 + 3*3 + 5 = 35 (0x23)
            let fp: StepFn = step_ball;
            let r2: u8 = fp(&mut G_BALL, 3u8);
            ((r1 as u16) << 8u16) | (r2 as u16)
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front compile #177 Phase B");
    let out = compile_z80(&prog).expect("z80 compile #177 Phase B");
    assert!(
        out.stack_analysis.max_stack_bytes.is_some(),
        "#[naked] with #[stack(4)] must keep stack depth bounded, unknowns={:?}",
        out.stack_analysis.unknowns
    );
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.sp = 0xBFFF;
    cpu.write8(0xFFFF, 0x76);
    cpu.push16(0xFFFF);
    cpu.pc = out.code_origin;
    cpu.halted = false;
    while !cpu.halted {
        assert!(
            cpu.steps < 50_000,
            "Z80 timeout on #177 Phase B:\n{}",
            out.asm_listing
        );
        cpu.step(&mut hal);
    }
    assert_eq!(
        cpu.hl(),
        0x1523,
        "Z80 mismatch on #177 Phase B:\n{}",
        out.asm_listing
    );
}

#[test]
fn z80_e2e_issue177_phase_a_asm_operands_labels_and_interpolation() {
    let src = r#"
        struct Ball {
            x: u8,
            y: u8,
            vx: u8,
        }

        const STEP_BONUS: u8 = 5u8;

        static mut G_BALL: Ball;

        pub fn main() -> u16 {
            G_BALL.x = 10u8;
            G_BALL.y = 20u8;
            G_BALL.vx = 4u8;
            let k: u8 = 3u8;
            let mut out_a: u8 = 0u8;
            let mut out_sz: u8 = 0u8;
            unsafe {
                asm!(
                    "; add vx + STEP_BONUS k times into A\n",
                    "ld b, a\n",
                    "ld a, ({G_BALL.vx})\n",
                    "ld c, a\n",
                    "xor a\n",
                    "1$:\n",
                    "add a, c\n",
                    "djnz 1$\n",
                    "add a, {STEP_BONUS}\n",
                    "ld l, {offset_of(Ball, vx)}\n",
                    "add a, l\n",
                    "ld l, {sizeof(Ball)}\n",
                    "jr .Ldone\n",
                    ".Ldone:\n",
                    in("a") k,
                    out("a") out_a,
                    out("l") out_sz,
                    clobbers(B, C, L, F),
                );
            }
            // out_a = 4 * 3 + 5 + offset_of(Ball, vx)=2 = 19 (0x13)
            // out_sz = sizeof(Ball) = 3 (0x03)
            return ((out_sz as u16) << 8u16) | (out_a as u16);
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front compile #177 Phase A");
    let out = compile_z80(&prog).expect("z80 compile #177 Phase A");

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.sp = 0xBFFF;
    cpu.write8(0xFFFF, 0x76);
    cpu.push16(0xFFFF);
    cpu.pc = out.code_origin;
    cpu.halted = false;
    while !cpu.halted {
        assert!(
            cpu.steps < 50_000,
            "Z80 timeout on #177 Phase A:\n{}",
            out.asm_listing
        );
        cpu.step(&mut hal);
    }
    assert_eq!(
        cpu.hl(),
        0x0313,
        "Z80 mismatch on #177 Phase A:\n{}",
        out.asm_listing
    );
}

#[test]
fn z80_e2e_issue269_inline_asm_inlining_and_clobber_aware_regalloc() {
    let src = r#"
        struct Node {
            a: u8,
            b: u8,
            c: u8,
            d: u8,
        }
        static mut NODES: [Node; 4] = [
            Node { a: 0x84u8, b: 0x05u8, c: 0u8, d: 0u8 }; 4
        ];

        #[inline]
        fn rrca_labeled(x: u8) -> u8 {
            let mut r: u8 = 0u8;
            asm!(
                "or a\n jr z, 1$\n rrca\n1$:",
                in("a") x,
                out("a") r,
                clobbers(F),
            );
            r
        }

        #[inline]
        fn add_bc_asm(x: u8, y: u8) -> u8 {
            let mut r: u8 = 0u8;
            asm!(
                "ld a, b\n add a, c",
                in("b") x,
                in("c") y,
                out("a") r,
                clobbers(A, F),
            );
            r
        }

        #[inline(never)]
        pub fn run_precise(n: &mut Node) -> u8 {
            let x: u8 = rrca_labeled(n.a);
            let y: u8 = rrca_labeled(n.b);
            n.c = x;
            n.d = y;
            add_bc_asm(x, y)
        }

        #[inline(never)]
        pub fn run_conservative(n: &mut Node) -> u8 {
            let x: u8 = n.a;
            // Exercise the conservative fallback, not the register-preserving nop whitelist.
            asm!("ld ix, 0x1234");
            let y: u8 = n.b;
            x +% y
        }

        pub fn main() -> u8 {
            NODES[0u16].a = 0x84u8;
            NODES[0u16].b = 0x05u8;
            let r1: u8 = run_precise(&mut NODES[0u16]);
            let r2: u8 = run_conservative(&mut NODES[0u16]);
            r1 ^ r2
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front #269");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("z80 compile #269");

    // 1. #[inline] asm! helpers are inlined at both sites (no `call rrca_labeled` / `call add_bc_asm`).
    assert!(
        !out.asm_listing.contains("call rrca_labeled")
            && !out.asm_listing.contains("call add_bc_asm"),
        "issue #269: #[inline] asm! helpers must be inlined:\n{}",
        out.asm_listing
    );

    // 2. `run_precise` retains IX promotion for `n: &mut Node` despite explicit `clobbers(F)` / `clobbers(A, F)`.
    let precise_body = out
        .asm_listing
        .split("run_precise:")
        .nth(1)
        .unwrap_or("")
        .split("\nrun_conservative:")
        .next()
        .unwrap_or("");
    assert!(
        precise_body.contains("(ix"),
        "issue #269: run_precise should preserve IX promotion across explicit-clobber asm!:\n{precise_body}"
    );

    // 3. The assembly destroys IX. The VM check below must observe the same
    // pointer after it, whether restored, rematerialized or kept elsewhere.
    assert!(out.asm_listing.contains("ld ix, 0x1234"));

    // 4. Execute on Z80 VM and verify exact runtime result.
    // 0x84 rrca = 0x42; 0x05 rrca = 0x82; r1 = 0x42 + 0x82 = 0xC4; r2 = 0x84 + 0x05 = 0x89; r1 ^ r2 = 0x4D.
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["main"], 0, 10_000);
    assert_eq!(cpu.a, 0x4D, "issue #269 runtime mismatch");
}

#[test]
fn z80_e2e_issue274_inline_asm_no_dead_spills_or_reloads() {
    let src = r#"
        struct Vec2 {
            x: i16,
            y: i16,
            vx: i16,
        }
        static mut VEC: Vec2 = Vec2 { x: 10i16, y: 20i16, vx: 0i16 };

        #[inline]
        fn rrca_u8(x: u8) -> u8 {
            let mut r: u8 = 0u8;
            unsafe {
                asm!("rrca", in("a") x, out("a") r, clobbers(A, F));
            }
            r
        }

        #[inline]
        fn oct_add(x: i16, y: i16) -> u16 {
            let mut d: u16 = 0u16;
            unsafe {
                asm!(
                    "add hl, de",
                    in("hl") x,
                    in("de") y,
                    out("hl") d,
                    clobbers(H, L, F),
                );
            }
            d
        }

        #[inline]
        fn combine_al(f: u8, i: u8) -> u8 {
            let mut r: u8 = 0u8;
            unsafe {
                asm!("add a, l", in("a") f, in("l") i, out("a") r, clobbers(A, L, F));
            }
            r
        }

        #[inline(never)]
        pub fn test_rrca(x: u8) -> u8 {
            rrca_u8(x)
        }

        #[inline(never)]
        pub fn test_oct(b: &mut Vec2) -> u16 {
            let d: u16 = oct_add(b.x, b.y);
            b.vx = d as i16;
            d
        }

        #[inline(never)]
        pub fn test_loop_reg_in(base: u8) -> u8 {
            let mut acc: u8 = base;
            let mut i: u8 = 0u8;
            while i < 4u8 {
                acc = combine_al(acc, i);
                i = i +% 1u8;
            }
            acc
        }

        pub fn main() -> u16 {
            VEC.x = 10i16;
            VEC.y = 20i16;
            let r1: u8 = test_rrca(0x84u8);
            let r2: u16 = test_oct(&mut VEC);
            let r3: u8 = test_loop_reg_in(10u8);
            (r1 as u16) +% r2 +% (r3 as u16)
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front #274");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("z80 compile #274");

    // 1. `test_rrca` must not spill `a` to `__aun_ram` before/after `rrca`.
    let rrca_body = out
        .asm_listing
        .split("test_rrca:")
        .nth(1)
        .unwrap_or("")
        .split("\ntest_oct:")
        .next()
        .unwrap_or("");
    assert!(
        !rrca_body.contains("__aun_ram"),
        "issue #274: test_rrca must have zero RAM spills:\n{rrca_body}"
    );

    // 2. `test_oct` must load `b.x`/`b.y` directly from `(ix + disp)` into HL/DE and keep `d` in HL with zero `__aun_ram` spills/reloads.
    let oct_body = out
        .asm_listing
        .split("test_oct:")
        .nth(1)
        .unwrap_or("")
        .split("\ntest_loop_reg_in:")
        .next()
        .unwrap_or("");
    assert!(
        !oct_body.contains("__aun_ram"),
        "issue #274: test_oct must have zero RAM spills/reloads:\n{oct_body}"
    );
    assert!(
        oct_body.contains("ld e, (ix") && oct_body.contains("ld d, (ix"),
        "issue #274: test_oct must load DE directly from (ix + disp):\n{oct_body}"
    );

    // 3. `test_loop_reg_in` must pass loop counter directly into `l` without spilling to `__aun_ram`.
    let loop_body = out
        .asm_listing
        .split("test_loop_reg_in:")
        .nth(1)
        .unwrap_or("")
        .split("\nmain:")
        .next()
        .unwrap_or("");
    assert!(
        !loop_body.contains("__aun_ram"),
        "issue #274: test_loop_reg_in must have zero RAM spills:\n{loop_body}"
    );

    // 4. Execute on Z80 VM and verify exact runtime result.
    // r1 = 0x84 rrca = 0x42 (66); r2 = 10 + 20 = 30; r3 = 10 + 0 + 1 + 2 + 3 = 16; total = 112.
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["main"], 0, 10_000);
    assert_eq!(cpu.hl(), 112, "issue #274 runtime mismatch");
}

#[test]
fn z80_e2e_issue277_asm_local_label_preserves_live_prologue_store_and_drops_trailing_dead_stores() {
    let src = r#"
        #[inline]
        fn count_down_asm(n: u8) -> u16 {
            let mut spins: u16 = 0u16;
            unsafe {
                asm!(
                    "ld c, a",
                    "ld de, 0",
                    "1$:",
                    "inc de",
                    "dec c",
                    "jr nz, 1$",
                    in("a") n,
                    out("de") spins,
                    clobbers(A, C, D, E, F),
                );
            }
            spins
        }

        #[inline(never)]
        pub fn test_caller_two_asm(p1: u8, p2: u8) -> u16 {
            let a: u16 = count_down_asm(p1);
            let b: u16 = count_down_asm(p2);
            a +% b
        }

        pub fn main() -> u16 {
            test_caller_two_asm(3u8, 5u8)
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front #277");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("z80 compile #277");

    // Verify on Z80 VM that `p2 = 5` survives the first `asm!` block with local label `1$:`:
    // a = 3, b = 5 -> a +% b = 8.
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["main"], 0, 10_000);
    assert_eq!(
        cpu.hl(),
        8,
        "issue #277: p2 must survive first asm! block with local label:\n{}",
        out.asm_listing
    );

    // Verify trailing dead store right before `ret` in `test_caller_two_asm` is eliminated.
    let fn_body = out
        .asm_listing
        .split("test_caller_two_asm:")
        .nth(1)
        .unwrap_or("")
        .split("\nmain:")
        .next()
        .unwrap_or("");
    let insts: Vec<&str> = fn_body
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !l.starts_with(';'))
        .collect();
    if let Some(ret_idx) = insts.iter().position(|&l| l == "ret")
        && ret_idx > 0
    {
        assert!(
            !insts[ret_idx - 1].starts_with("ld (__aun_ram"),
            "issue #277: trailing dead store before ret should be eliminated:\n{fn_body}"
        );
    }
}

#[test]
fn z80_e2e_issue283_static_field_interpolation_no_outer_parens() {
    let src = r#"
        struct State {
            pad: [u8; 4],
            val: u8,
        }
        static mut S: State = State { pad: [1u8, 2u8, 3u8, 4u8], val: 0x5Au8 };

        #[inline(never)]
        fn read_via_imm_addr() -> u8 {
            let mut out: u8 = 0u8;
            unsafe {
                asm!(
                    "ld hl, {S.val}",
                    "ld a, (hl)",
                    out("a") out,
                    clobbers(a, hl)
                );
            }
            out
        }

        #[inline(never)]
        fn read_via_indirect() -> u8 {
            let mut out: u8 = 0u8;
            unsafe {
                asm!(
                    "ld a, ({S.val})",
                    out("a") out,
                    clobbers(a)
                );
            }
            out
        }

        pub fn main() -> u8 {
            S.val = 0x42u8;
            let a: u8 = read_via_imm_addr();
            let b: u8 = read_via_indirect();
            if a == 0x42u8 && b == 0x42u8 { 1u8 } else { 0u8 }
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front compile #283");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("z80 compile #283");
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["main"], 0, 10_000);
    assert_eq!(
        cpu.a, 1,
        "issue #283: both `ld hl, {{S.val}}` and `ld a, ({{S.val}})` must read 0x42:\n{}",
        out.asm_listing
    );
}

#[test]
fn z80_e2e_issue288_naked_asm_callback_preserves_caller_uchiguri_locals() {
    let src = r#"
        static mut LOG: u16 = 0u16;

        #[inline(never)]
        #[export("_on_hit_cb")]
        pub fn on_hit_cb(x: u8) {
            // Multiple locals that would overwrite caller's Uchiguri frame if callback edge is missed.
            let mut a: u16 = (x as u16) +% 0x1111u16;
            let mut b: u16 = a +% 0x2222u16;
            let mut c: u16 = b +% 0x3333u16;
            LOG = LOG +% a +% b +% c;
        }

        #[naked]
        pub fn naked_runner(v: u8 in a) clobbers(af, de, hl) {
            unsafe {
                asm!(
                    "push bc",
                    "call _on_hit_cb",
                    "pop bc",
                    "ret"
                );
            }
        }

        #[inline(never)]
        fn caller_with_locals(seed: u16) -> u16 {
            let mut acc: u16 = seed;
            let mut prev: u16 = seed +% 0x100u16;
            for i in 0u8..4u8 {
                naked_runner(i);
                acc = acc +% prev +% (i as u16);
                prev = prev +% 1u16;
            }
            acc
        }

        pub fn main() -> u16 {
            caller_with_locals(0x0010u16)
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front compile #288");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("z80 compile #288");
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["main"], 0, 50_000);
    // Expected: acc = 0x10 + (0x110+0) + (0x111+1) + (0x112+2) + (0x113+3) = 0x10 + 0x446 + 6 = 0x45C.
    assert_eq!(
        cpu.hl(),
        0x045C,
        "issue #288: caller locals must not be corrupted by callback invoked from #[naked] asm!\n{}",
        out.asm_listing
    );
}

#[test]
fn z80_e2e_issue295_naked_body_bypasses_lir_optimizers() {
    // Regression test for #295: #[naked] function bodies must bypass peephole, outliner,
    // superopt, and jp->jr relaxation (appended as opaque raw assembly like external .s files).
    // Here we emit repeated `ld a, #0` + `jp .done` sequences that peephole/outliner/relax
    // would otherwise rewrite or spend quadratic time scanning.
    let mut body = String::new();
    for i in 0..40 {
        body.push_str(&format!(
            "    ld a, #0\n    ld b, #0\n    ld c, #0\n    inc a\n    inc b\n    inc c\n    jp __bn_l{i}\n__bn_l{i}:\n"
        ));
    }
    body.push_str("    ld hl, #0x1234\n    ret\n");
    let src = format!(
        r#"
        target t : z80 {{}}

        #[naked]
        fn big_naked() -> u16 in HL clobbers(A, B, C) {{
            asm!("{body}");
        }}

        pub fn main() -> u16 {{
            big_naked()
        }}
    "#
    );
    let prog = aun_front::compile_str(0, &src).expect("front compile #295");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("z80 compile #295");

    // Peephole must NOT have rewritten `ld a, #0` -> `xor a` inside #[naked],
    // outliner must NOT have created `__aun_out_` calls from #[naked],
    // and relax_jp_to_jr must NOT have rewritten `jp __bn_l0` -> `jr __bn_l0`.
    assert!(
        out.asm_listing.contains("ld a, #0"),
        "issue #295: #[naked] body must not be rewritten by peephole:\n{}",
        out.asm_listing
    );
    assert!(
        out.asm_listing.contains("jp __bn_l0"),
        "issue #295: #[naked] body must not be rewritten by relax_jp_to_jr:\n{}",
        out.asm_listing
    );
    assert!(
        !out.asm_listing.contains("__aun_out_"),
        "issue #295: #[naked] body must not be processed by outliner:\n{}",
        out.asm_listing
    );

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["main"], 0, 50_000);
    assert_eq!(cpu.hl(), 0x1234);
}
