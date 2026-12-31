//! References, receivers, function pointers, pools and generic containers.

#[test]
fn issue90_pool_none_requires_a_handle_context_and_allocates_checked() {
    let prefix = "struct E { v: u8 } struct F { v: u8 } static mut P: Pool<E, 2>;";
    for body in [
        "fn bad() { let x = Handle::NONE; }",
        "const BAD: u8 = Handle::NONE;",
        "fn bad() { let x: u8 = Handle::NONE; }",
        "fn bad(h: Handle<F>) { P.free(h); }",
        "fn bad(p: &Pool<E, 2>) { p.alloc_or_panic(E { v: 1u8 }); }",
    ] {
        assert!(
            crate::compile_str(0, &format!("{prefix} {body}")).is_err(),
            "accepted {body}"
        );
    }
    let src = format!(
        r#"{prefix}
            const N: Handle<E> = Handle::NONE;
            static H: Handle<E> = Handle::NONE;
            fn go() -> Handle<E> {{
                let h = P.alloc_or_panic(E {{ v: 1u8 }});
                if Handle::NONE == h {{ return N; }}
                h
            }}
        "#
    );
    let p = crate::compile_str(0, &src).expect("typed NONE and checked alloc");
    assert_eq!(
        p.globals.iter().find(|g| g.name == "H").unwrap().init,
        [255]
    );
    aun_ir::verify::verify_program(&p).expect("valid checked allocation CFG");
}

#[test]
fn issue90_pool_iteration_rejects_misuse() {
    let prefix = "struct E { v: u8 } static mut P: Pool<E, 2>; static mut A: [u8; 2];";
    for body in [
        "fn bad() { for h in A.iter_handles() {} }",
        "fn bad() { for h in P.iter() {} }",
        "fn bad() { for h in P.iter_handles(1u8) {} }",
        "fn bad(p: &Pool<E, 2>) { for e in p.iter_mut() {} }",
        "fn bad() { for h in P.iter_handles() {} let x = h; }",
        "fn bad() { for h in P.iter_handles() { let x: u8 = h; } }",
        "fn bad() { for h in P.iter_handles() { h = Handle::NONE; } }",
        "fn bad() { for e in P.iter_mut() { e.v = true; } }",
    ] {
        assert!(
            crate::compile_str(0, &format!("{prefix} {body}")).is_err(),
            "accepted {body}"
        );
    }
    let src = format!(
        "{prefix} fn ok(p: &Pool<E, 2>) {{ #[max_iters(2)] for h in p.iter_handles() {{ let v = p.get(h).v; }} }}"
    );
    crate::compile_str(0, &src).expect("iteration over an immutable pool");
}

#[test]
fn methods_on_returned_references_keep_mutability() {
    let prefix = "machine M { state A { x: u8 }; state B { y: u8 }; initial A; transitions { A -> B; } } static mut P: Pool<M, 2>;";
    crate::compile_str(
        0,
        &format!("{prefix} fn ok(h: Handle<M>) {{ P.get_mut(h).transit(B {{ y: 1u8 }}); }}"),
    )
    .expect("method call on a returned mutable reference");
    let bad = format!("{prefix} fn bad(h: Handle<M>) {{ P.get(h).transit(B {{ y: 1u8 }}); }}");
    assert!(
        crate::compile_str(0, &bad).is_err(),
        "accepted a transition through `get`"
    );
}

#[test]
fn phase3_impl_receiver_methods_and_rejections() {
    let ok_src = r#"
        mod audio {
            pub enum Mode: u8 { Off = 0u8, On = 1u8 }
            impl Mode {
                pub fn is_on(self) -> bool { self == Self::On }
                pub fn toggle(&mut self) {
                    if *self == Self::Off { *self = Self::On; } else { *self = Self::Off; }
                }
            }

            pub struct Ch {
                vol: u8 in 0..=15,
                acc: u16,
                mode: Mode,
            }
            impl Ch {
                pub fn new(v: u8 in 0..=15) -> Self {
                    Self { vol: v, acc: 0u16, mode: Mode::On }
                }
                pub fn peek(&self) -> u16 {
                    self.acc +% (self.vol as u16)
                }
                fn bump(&mut self, d: u16) {
                    self.acc = self.acc +% d;
                }
            }
            impl Ch {
                pub fn step(&mut self, d: u16) -> u16 {
                    if self.mode.is_on() {
                        self.bump(d);
                    }
                    self.mode.toggle();
                    self.peek()
                }
            }
        }

        pub fn run(x: u8) -> u16 {
            let mut ch = audio::Ch::new(x & 15u8);
            let a = ch.step(10u16);
            let b = ch.step(20u16);
            a +% b
        }
    "#;
    let prog = crate::compile_str(0, ok_src).expect("impl methods should compile");
    aun_ir::verify::verify_program(&prog).expect("impl IR must verify");

    // Rejections:
    let base = r#"
        struct S { x: u8 }
        impl S {
            fn make(v: u8) -> Self { Self { x: v } }
            fn inc(&mut self) { self.x = self.x +% 1u8; }
        }
    "#;
    for bad in [
        "fn f(s: &S) { s.inc(); }",
        "fn f(s: &mut S) { s.make(1u8); }",
        "fn f() { S::make(1u8).inc(); }",
        "pub impl S { fn g(&self) {} }",
        "impl u8 { fn g(self) {} }",
        "impl S { fn inc(&mut self) {} }",
        "fn f(x: Self) {}",
    ] {
        assert!(
            crate::compile_str(0, &format!("{base}\n{bad}")).is_err(),
            "expected error for: {bad}"
        );
    }
}

#[test]
fn issue169_typed_fn_ptr_and_volatile_ref_typecheck() {
    let src = r#"
        #[stack(16)]
        #[wcet(200T)]
        type SfxPlayFn = extern "asm" fn(id: u8 in A) clobbers(AF, BC, DE, HL);
        type ReadByteFn = extern "asm" fn(p: &u8 in HL) -> u8 in A clobbers(AF, BC, DE, HL);
        type VolatileU8Ptr = &volatile u8;
        type VolatileMutU8Ptr = &mut volatile u8;

        struct Api {
            sfx_play: SfxPlayFn,
            read_byte: ReadByteFn,
            vblank: VolatileU8Ptr,
            ctrl: VolatileMutU8Ptr,
        }

        volatile static mut VBLANK_FLAG: u8 = 0u8;
        volatile static mut CTRL_REG: u8 = 0u8;

        extern "asm" {
            fn rom_sfx(id: u8 in A) @ 0x8000 clobbers(AF, HL);
        }

        fn read_u8_impl(p: &u8) -> u8 {
            *p
        }

        pub fn use_api(api: &Api, b: &u8) -> u8 {
            api.sfx_play(3u8);
            let f: SfxPlayFn = api.sfx_play;
            f(4u8);
            let _a: u16 = f.addr();
            let _va: u16 = api.vblank.addr();
            api.ctrl.write(0x55u8);
            api.read_byte(b) +% api.vblank.read()
        }

        pub fn build_api() -> Api {
            let raw_fn: SfxPlayFn = unsafe { SfxPlayFn::from_raw(0x8000u16) };
            let _ = raw_fn;
            let raw_vp: VolatileU8Ptr = unsafe { VolatileU8Ptr::from_raw(0xF000u16) };
            let _ = raw_vp;
            Api {
                sfx_play: rom_sfx,
                read_byte: read_u8_impl,
                vblank: &VBLANK_FLAG,
                ctrl: &mut CTRL_REG,
            }
        }
    "#;
    let prog = crate::compile_str(0, src).expect("typed fn ptr & volatile ref should compile");
    let api_struct = prog.structs.iter().find(|s| s.name == "Api").unwrap();
    assert_eq!(
        api_struct.size, 8,
        "each FnPtr / VolatileRef field is 2 bytes"
    );
    assert!(
        prog.fn_ptr_sigs
            .iter()
            .any(|s| s.stack_bytes == Some(16) && s.wcet_tstates == Some(200)),
        "#[stack] and #[wcet] must attach to FnPtr signature"
    );

    // Reject from_raw outside unsafe.
    let err_from_raw = crate::compile_str(
        0,
        r#"
            type F = extern "asm" fn() clobbers(AF, BC, DE, HL);
            pub fn bad() -> F { F::from_raw(0x1000u16) }
        "#,
    )
    .expect_err("from_raw without unsafe must fail");
    assert!(err_from_raw.iter().any(|e| e.message.contains("unsafe")));

    // Reject writing through immutable &volatile u8.
    let err_imm_write = crate::compile_str(
        0,
        r#"
            volatile static mut V: u8 = 0u8;
            pub fn bad() {
                let p: &volatile u8 = &V;
                p.write(1u8);
            }
        "#,
    )
    .expect_err("immutable &volatile .write() must fail");
    assert!(
        err_imm_write
            .iter()
            .any(|e| e.message.contains("immutable"))
    );

    // Reject clobbers mismatch when coercing extern "asm" fn to narrower FnPtr.
    let err_clob = crate::compile_str(
        0,
        r#"
            type NarrowFn = extern "asm" fn(x: u8 in A) clobbers(AF);
            extern "asm" {
                fn wide_fn(x: u8 in A) @ 0x8000 clobbers(AF, BC, DE, HL);
            }
            pub fn bad() -> NarrowFn { wide_fn }
        "#,
    )
    .expect_err("wider clobbers must be rejected");
    assert!(err_clob.iter().any(|e| e.message.contains("clobbers")));
}

#[test]
fn target_independent_fn_ptr_typecheck_and_spsc_regression() {
    // 1. Z80 target-independent fn(...) pointers: 0/1/2 args, named/unnamed params,
    //    ranged params (`u8 in 0..=15`), explicit `-> ()`, `requires di`, `#[stack]`/`#[wcet]`,
    //    struct fields, and direct/field calls.
    let ok_z80 = r#"
        #[stack(12)]
        #[wcet(120T)]
        type ByteOp = fn(u8, u8) -> u8;
        type NamedOp = fn(x: u8 in 0..=15) -> u8;
        type VoidCb = fn(u8) -> ();
        type DiCb = fn() requires di;

        struct Ops {
            combine: ByteOp,
            clamp: NamedOp,
            notify: VoidCb,
            on_di: DiCb,
        }

        fn add_u8(a: u8, b: u8) -> u8 { a +% b }
        fn id_ranged(x: u8) -> u8 { x }
        fn nop_u8(_x: u8) {}
        #[requires(di)]
        fn di_work() {}

        pub fn run(x: u8, y: u8) -> u8 {
            let ops = Ops {
                combine: add_u8,
                clamp: id_ranged,
                notify: nop_u8,
                on_di: di_work,
            };
            let cb: ByteOp = add_u8;
            let s = cb(x, y);
            ops.notify(s);
            ops.combine(ops.clamp(s & 0x0Fu8), 1u8)
        }
    "#;
    let prog = crate::compile_str(0, ok_z80).expect("target-independent fn ptr should compile");
    assert!(
        prog.fn_ptr_sigs
            .iter()
            .any(|s| s.stack_bytes == Some(12) && s.wcet_tstates == Some(120)),
        "#[stack] and #[wcet] must attach to target-independent fn ptr"
    );

    // 2. Non-Z80 target (wasm32): 3+ parameters work seamlessly.
    let ok_wasm = r#"
        target mod_w : wasm32 {}
        type TriFn = fn(u32, u32, u32) -> u32;
        fn sum3(a: u32, b: u32, c: u32) -> u32 { a +% b +% c }
        pub fn run(a: u32, b: u32, c: u32) -> u32 {
            let f: TriFn = sum3;
            f(a, b, c)
        }
    "#;
    crate::compile_str(0, ok_wasm).expect("3-arg fn ptr should compile on wasm32");

    // 3. Reject `in <REG>` on plain `fn(...)` pointers.
    let err_reg = crate::compile_str(
        0,
        r#"
            type Bad = fn(x: u8 in A) -> u8;
            pub fn main() {}
        "#,
    )
    .expect_err("register binding on plain fn(...) must be rejected");
    assert!(err_reg.iter().any(|e| e.message.contains("extern \"asm\"")));

    // 4. Reject >2 parameters on Z80 plain `fn(...)`.
    let err_z80_3 = crate::compile_str(
        0,
        r#"
            type Bad3 = fn(u8, u8, u8) -> u8;
            pub fn main() {}
        "#,
    )
    .expect_err("3-arg fn(...) on z80 must be rejected");
    assert!(
        err_z80_3
            .iter()
            .any(|e| e.message.contains("at most 2 register parameters"))
    );

    // 5. Reject coercing `requires di` fn to `fn()` without `requires di`.
    let err_di = crate::compile_str(
        0,
        r#"
            type Plain = fn();
            #[requires(di)]
            fn needs_di() {}
            pub fn bad() -> Plain { needs_di }
        "#,
    )
    .expect_err("requires di mismatch must be rejected");
    assert!(err_di.iter().any(|e| e.message.contains("requires di")));

    // 6. SPSC regression with plain `fn()`: indirect ISR push + main push must fail.
    let err_spsc = crate::compile_str(
        0,
        r#"
            target pc88 : z80 {
                space MainRam @ 0x0100..0xBFFF;
                stack MainStack @ 0xBE00..0xBFFF;
                interrupt_controller Pic {
                    disable => asm!("di");
                    enable => asm!("ei");
                    source Vrtc @ im2(0xF302) { rearm => {} }
                }
            }
            type F = fn();
            static mut Q: Queue<u8, 4>;
            fn send() { let _ = Q.push(1u8); }
            #[interrupt(Vrtc)]
            fn isr() { let cb: F = send; cb(); }
            pub fn main() { let _ = Q.push(2u8); }
        "#,
    )
    .expect_err("SPSC dual-producer via plain fn() in ISR must be rejected");
    assert!(
        err_spsc
            .iter()
            .any(|e| e.message.contains("SPSC") || e.message.contains("Queue"))
    );

    // 7. Positive SPSC control: single producer via plain `fn()` in ISR + main consumer.
    let ok_spsc = r#"
        target pc88 : z80 {
            space MainRam @ 0x0100..0xBFFF;
            stack MainStack @ 0xBE00..0xBFFF;
            interrupt_controller Pic {
                disable => asm!("di");
                enable => asm!("ei");
                source Vrtc @ im2(0xF302) { rearm => {} }
            }
        }
        type F = fn();
        static mut Q: Queue<u8, 4>;
        fn send() { let _ = Q.push(1u8); }
        #[interrupt(Vrtc)]
        fn isr() { let cb: F = send; cb(); }
        pub fn main() -> u8 {
            let mut v: u8 = 0u8;
            let _ = Q.pop(&mut v);
            v
        }
    "#;
    crate::compile_str(0, ok_spsc).expect("single-producer SPSC via plain fn() should compile");
}

#[test]
fn level1_reference_returns_and_active_borrow_tracking() {
    // 1. Positive cases: get / get_mut / as_slice / as_mut_slice, chained returns,
    //    &mut -> & narrowing, shared immutable borrows, and reuse after last use.
    let ok_src = r#"
        struct ByteVec8 {
            buf: [u8; 8],
            len: u8,
        }

        impl ByteVec8 {
            pub fn push(&mut self, v: u8) {
                if self.len < 8u8 {
                    self.buf[self.len] = v;
                    self.len = self.len +% 1u8;
                }
            }
            pub fn get(&self, i: u8) -> &u8 {
                assert!(i < self.len);
                &self.buf[i]
            }
            pub fn get_mut(&mut self, i: u8) -> &mut u8 {
                assert!(i < self.len);
                &mut self.buf[i]
            }
            pub fn as_slice(&self) -> &[u8] {
                &self.buf[0..self.len]
            }
            pub fn as_mut_slice(&mut self) -> &mut [u8] {
                &mut self.buf[0..self.len]
            }
            pub fn first_const(&mut self) -> &u8 {
                &mut self.buf[0]
            }
        }

        fn first_mut(v: &mut ByteVec8) -> &mut u8 {
            v.get_mut(0u8)
        }

        pub fn run() -> u8 {
            let mut v = ByteVec8 { .. };
            v.push(10u8);
            v.push(20u8);
            let r = first_mut(&mut v);
            *r = 30u8;
            // `r` is no longer used below, so mutating `v` is allowed again.
            v.push(5u8);
            let a = v.get(0u8);
            let b = v.get(1u8);
            let sum = *a +% *b;
            let sl = v.as_mut_slice();
            sl[0] = sl[0] +% 1u8;
            let csl = v.as_slice();
            let c0 = csl[0];
            let f = v.first_const();
            sum +% c0 +% *f
        }
    "#;
    crate::compile_str(0, ok_src).expect("valid Level-1 reference returns should compile");

    // 2. Negative cases: signature, provenance, and active-borrow violations.
    for (label, bad_src, expected_substr) in [
        (
            "0 ref params",
            r#"
                static mut G: u8 = 0u8;
                fn bad() -> &u8 { &G }
                pub fn main() {}
            "#,
            "requires exactly one reference parameter",
        ),
        (
            "2 ref params",
            r#"
                fn bad(a: &u8, _b: &u8) -> &u8 { a }
                pub fn main() {}
            "#,
            "requires exactly one reference parameter",
        ),
        (
            "immutable input returning mutable ref",
            r#"
                struct Box1 { v: u8 }
                impl Box1 {
                    fn bad(&self) -> &mut u8 { &mut self.v }
                }
                pub fn main() {}
            "#,
            "cannot return a mutable reference/slice from an immutable input reference",
        ),
        (
            "public C ABI export returning ref",
            r#"
                pub fn bad(x: &u8) -> &u8 { x }
            "#,
            "public/hardware ABI boundary",
        ),
        (
            "dangling local return",
            r#"
                fn bad(_x: &u8) -> &u8 {
                    let y: u8 = 1u8;
                    &y
                }
                pub fn main() {}
            "#,
            "dangling reference",
        ),
        (
            "aliasing two Level-1 mutable returns in one call",
            r#"
                struct ByteVec8 { buf: [u8; 8], len: u8 }
                impl ByteVec8 {
                    fn get_mut(&mut self, i: u8) -> &mut u8 { &mut self.buf[i] }
                }
                fn swap(a: &mut u8, b: &mut u8) { let t = *a; *a = *b; *b = t; }
                pub fn main() {
                    let mut v = ByteVec8 { .. };
                    swap(v.get_mut(0u8), v.get_mut(1u8));
                }
            "#,
            "aliasing violation",
        ),
        (
            "aliasing local Level-1 ref with another Level-1 call",
            r#"
                struct ByteVec8 { buf: [u8; 8], len: u8 }
                impl ByteVec8 {
                    fn get_mut(&mut self, i: u8) -> &mut u8 { &mut self.buf[i] }
                }
                fn swap(a: &mut u8, b: &mut u8) { let t = *a; *a = *b; *b = t; }
                pub fn main() {
                    let mut v = ByteVec8 { .. };
                    let r = v.get_mut(0u8);
                    swap(r, v.get_mut(1u8));
                }
            "#,
            "aliasing violation",
        ),
        (
            "mutating container via method while active Level-1 ref is live",
            r#"
                struct ByteVec8 { buf: [u8; 8], len: u8 }
                impl ByteVec8 {
                    fn push(&mut self, x: u8) { self.buf[0] = x; }
                    fn get_mut(&mut self, i: u8) -> &mut u8 { &mut self.buf[i] }
                }
                pub fn main() {
                    let mut v = ByteVec8 { .. };
                    let r = v.get_mut(0u8);
                    v.push(10u8);
                    *r = 20u8;
                }
            "#,
            "aliasing violation",
        ),
        (
            "assigning variable while active mutable ref is live",
            r#"
                pub fn main() {
                    let mut a: u8 = 1u8;
                    let r = &mut a;
                    a = 2u8;
                    *r = 3u8;
                }
            "#,
            "aliasing violation",
        ),
        (
            "mutating across loop back-edge while active ref is used in loop",
            r#"
                pub fn main() {
                    let mut a: u8 = 1u8;
                    let r = &mut a;
                    let mut i: u8 = 0u8;
                    while i < 3u8 {
                        a = 2u8;
                        let _ = *r;
                        i = i +% 1u8;
                    }
                }
            "#,
            "aliasing violation",
        ),
    ] {
        let errs =
            crate::compile_str(0, bad_src).expect_err(&format!("case `{label}` must be rejected"));
        assert!(
            errs.iter().any(|e| e.message.contains(expected_substr)),
            "case `{label}` expected `{expected_substr}`, got: {errs:?}"
        );
    }
}

#[test]
fn step3a_core_primitives_typecheck_and_rejections() {
    // 1. const_assert!, if const (dead branch skipped), TARGET_PTR_BITS/BYTES,
    //    sizeof, enum_count, default, reset_value, unsafe exit_value, struct on_exit, ctz/clz/popcnt.
    let ok_src = r#"
        enum Dir : u8 { Up = 0, Down = 1, Left = 2, Right = 3 }

        struct Item {
            x: u8 = 7u8,
            y: u16 = 300u16,
        }

        static mut EXITS: u8 = 0u8;

        struct CustomBox {
            count: u8,
        }

        impl CustomBox {
            fn on_exit(&mut self) {
                EXITS = EXITS +% self.count;
            }
        }

        pub fn run(v: u8, w: u16) -> u16 {
            const_assert!(sizeof::<Item>() == 3 && enum_count::<Dir>() == 4, "layout check");
            const_assert!(TARGET_PTR_BITS == 16 && TARGET_PTR_BYTES == 2);

            let picked: u16 = if const TARGET_PTR_BITS == 16 {
                sizeof::<Item>() +% enum_count::<Dir>()
            } else {
                // Dead branch: intentionally invalid call must not be typechecked.
                nonexistent_dead_branch_fn(123u8)
            };

            let mut it: Item = default::<Item>();
            reset_value(&mut it);

            let mut cb = CustomBox { count: 3u8 };
            unsafe { exit_value(&mut cb); }
            reset_value(&mut cb);

            let b: u8 = ctz(v) +% clz(v) +% popcnt(w);
            picked +% (b as u16) +% (it.x as u16) +% it.y
        }
    "#;
    crate::compile_str(0, ok_src).expect("Step 3a primitives should compile");

    // 2. Failing const_assert! reports custom message.
    let err_ca = crate::compile_str(
        0,
        r#"
            pub fn main() {
                const_assert!(1 == 2, "must fail");
            }
        "#,
    )
    .expect_err("false const_assert! must fail");
    assert!(err_ca.iter().any(|e| e.message.contains("must fail")));

    // 3. exit_value outside unsafe is rejected (E009).
    let err_exit = crate::compile_str(
        0,
        r#"
            pub fn main() {
                let mut x: u8 = 1u8;
                exit_value(&mut x);
            }
        "#,
    )
    .expect_err("exit_value outside unsafe must fail");
    assert!(err_exit.iter().any(|e| e.message.contains("unsafe")));

    // 4. ctz/clz/popcnt reject signed integers.
    let err_bit = crate::compile_str(
        0,
        r#"
            pub fn main(x: i8) -> u8 { ctz(x) }
        "#,
    )
    .expect_err("ctz on signed integer must fail");
    assert!(
        err_bit
            .iter()
            .any(|e| e.message.contains("unsigned integer"))
    );
}

#[test]
fn step3b_traitless_ast_generics_monomorphization_and_rejections() {
    let ok_src = r#"
        struct Vec<T, const N: u8> {
            buf: [T; N],
            len: u8 in 0..=N,
        }

        impl<T, const N: u8> Vec<T, N> {
            pub fn new() -> Self {
                Self { .. }
            }
            pub fn push(&mut self, val: T) -> bool {
                if self.len < N {
                    self.buf[self.len] = val;
                    self.len = (self.len +% 1u8) as! u8 in 0..=N;
                    true
                } else {
                    false
                }
            }
            pub fn get_mut(&mut self, i: u8) -> &mut T {
                assert!(i < self.len);
                &mut self.buf[i]
            }
            pub fn as_mut_slice(&mut self) -> &mut [T] {
                &mut self.buf[0..self.len]
            }
        }

        struct BitSet<const N: u8> {
            words: [u8; (N + 7) / 8],
        }

        type SmallVec<T> = Vec<T, 4>;

        fn clamp<T>(x: T, lo: T, hi: T) -> T {
            if x < lo {
                lo
            } else if x > hi {
                hi
            } else {
                x
            }
        }

        fn push_two<W>(w: &mut W, a: u8, b: u8) {
            let _ = w.push(a);
            let _ = w.push(b);
        }

        pub fn run(x: u8, q: q8_8) -> u8 {
            let mut v: SmallVec<u8> = Vec::<u8, 4>::new();
            push_two(&mut v, 10u8, 20u8);
            let p = v.get_mut(0u8);
            *p = clamp(x, 1u8, 50u8);
            let _q2: q8_8 = clamp(q, 0.0q8_8, 10.0q8_8);
            let mut rv: Vec<u8 in 0..=15, 4> = Vec::<u8 in 0..=15, 4>::new();
            let _ = rv.push(7u8);
            let bs: BitSet<12> = default::<BitSet<12>>();
            const_assert!(sizeof::<BitSet<12>>() == 2);
            let sl = v.as_mut_slice();
            sl[0] +% sl[1] +% bs.words[0]
        }
    "#;
    crate::compile_str(0, ok_src).expect("Step 3b generics should compile");

    let err_pub = crate::compile_str(
        0,
        r#"
            pub fn id<T>(x: T) -> T { x }
        "#,
    )
    .expect_err("generic pub fn must be rejected");
    assert!(err_pub.iter().any(|e| e.message.contains("C-ABI export")));

    let err_layout = crate::compile_str(
        0,
        r#"
            #[export_asm_layout]
            struct Box<T> { v: T }
            pub fn main() {}
        "#,
    )
    .expect_err("export_asm_layout on generic struct must be rejected");
    assert!(
        err_layout
            .iter()
            .any(|e| e.message.contains("export_asm_layout"))
    );

    let err_inf = crate::compile_str(
        0,
        r#"
            struct Inf<T> { x: Inf<Inf<T>> }
            pub fn main() {
                let _a: Inf<u8> = default::<Inf<u8>>();
            }
        "#,
    )
    .expect_err("infinite generic recursion must be rejected");
    assert!(
        err_inf
            .iter()
            .any(|e| e.message.contains("instantiation depth limit"))
    );
}

#[test]
fn step4_bundled_containers_and_iterable_rejections() {
    // 1. Non-power-of-two HashMap capacity triggers const_assert! at instantiation.
    let err_hm = crate::compile_str(
        0,
        r#"
            pub fn main() {
                let _m: HashMap<u8, u8, 6> = HashMap::<u8, u8, 6>::new();
            }
        "#,
    )
    .expect_err("non-power-of-two HashMap must fail const_assert!");
    assert!(err_hm.iter().any(|e| e.message.contains("power of two")));

    // 2. Iterating over a struct without #[iterable] is rejected.
    let err_iter = crate::compile_str(
        0,
        r#"
            struct NotIter { x: u8 }
            pub fn main() {
                let s = NotIter { x: 1u8 };
                for _v in s {}
            }
        "#,
    )
    .expect_err("for loop over non-#[iterable] struct must fail");
    assert!(err_iter.iter().any(|e| e.message.contains("#[iterable]")));

    // 3. EnumMap / EnumSet reject sparse and nonzero-based enums at compile time.
    let err_sparse = crate::compile_str(
        0,
        r#"
            enum Sparse : u8 { A = 0, B = 2 }
            pub fn main() {
                let _m: EnumMap<Sparse, u8> = EnumMap::<Sparse, u8>::new();
            }
        "#,
    )
    .expect_err("sparse enum must be rejected by EnumMap");
    assert!(
        err_sparse
            .iter()
            .any(|e| e.message.contains("dense, zero-based"))
    );

    let err_nonzero = crate::compile_str(
        0,
        r#"
            enum OneBased : u8 { A = 1, B = 2 }
            pub fn main() {
                let _s: EnumSet<OneBased> = EnumSet::<OneBased>::new();
            }
        "#,
    )
    .expect_err("nonzero-based enum must be rejected by EnumSet");
    assert!(
        err_nonzero
            .iter()
            .any(|e| e.message.contains("dense, zero-based"))
    );
}
