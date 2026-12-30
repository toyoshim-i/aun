//! End-to-end AArch64 linkable module tests (Darwin Mach-O & Linux ELF, StaticBss & Context).

#[path = "support/aarch64_vm.rs"]
mod aarch64_vm;

use aarch64_vm::Aarch64Vm;
use aun_aarch64::{AsmDialect, CompileOptions, StateModel, compile_aarch64};

const MODULE_SRC: &str = r#"
    target mac_mod : aarch64 {}

    struct Vec2 { x: q8_8, y: q8_8 }

    machine Player {
        score: bcd<4>,
        state Idle;
        state Running { speed: u32 }

        transitions {
            Idle -> Running;
            Running -> Idle;
        }

        on Idle {
            fn start(&mut self, spd: u32) {
                transit Running { speed: spd };
            }
            fn tick(&mut self) -> u32 {
                0u32
            }
            fn on_exit(&mut self) {
                HOOK_SUM = HOOK_SUM +% 10u32;
            }
        }
        on Running {
            fn start(&mut self, _spd: u32) {}
            fn tick(&mut self) -> u32 {
                self.score = self.score +% (15 as bcd<4>);
                self.speed
            }
            fn on_enter(&mut self) {
                HOOK_SUM = HOOK_SUM +% 5u32;
            }
        }
    }

    static mut ACCUM: u32 = 100u32;
    static mut HOOK_SUM: u32 = 0u32;
    static mut PLAYER: Player = Player::Idle;

    #[fixed_rounding(trunc)]
    fn mul_trunc(a: q8_8, b: q8_8) -> q8_8 {
        a * b
    }

    pub fn add_accum(delta: u32) -> u32 {
        ACCUM = ACCUM +% delta;
        ACCUM
    }

    pub fn run_physics(out: &mut [u32; 6]) -> u32 {
        // 1. State machine transition + hooks + BCD<4> with 64-bit pointers
        PLAYER.start(42u32);
        let s1: u32 = PLAYER.tick();
        let s2: u32 = PLAYER.tick();
        out[0] = s1 +% s2;                  // 84
        out[1] = HOOK_SUM;                  // 15
        out[2] = (PLAYER.score as u16) as u32; // 30

        // 2. Fixed-point q8_8 Mul, MulFixedTrunc, Div
        let p: q8_8 = 2.5q8_8 * 3.0q8_8;    // 7.5 = 1920
        let q: q8_8 = p / 2.0q8_8;          // 3.75 = 960
        let nt: q8_8 = mul_trunc(-1.5q8_8, 0.5q8_8); // -0.75 = -192
        out[3] = ((p.raw() as u16) as u32) | (((q.raw() as u16) as u32) << 16u32);
        out[4] = (nt.raw() as i32) as u32;

        // 3. Saturating ops + signed div/rem
        let sat: u8 = 250u8 +| 20u8;        // 255
        let sn: i32 = -1007i32;
        let rem: i32 = sn % 100i32;         // -7
        out[5] = ((sat as u32) << 8u32) | (((rem as i8) as u8) as u32);
        ACCUM
    }
"#;

#[test]
fn aarch64_e2e_static_bss_darwin_and_elf() {
    let prog = aun_front::compile_str(0, MODULE_SRC).expect("front-end compile aarch64");

    for dialect in [AsmDialect::Darwin, AsmDialect::Elf] {
        for release in [false, true] {
            let mut opts = if release {
                CompileOptions::release()
            } else {
                CompileOptions::debug()
            };
            opts.dialect = dialect;
            opts.state_model = StateModel::StaticBss;
            opts.module_name = "mac_mod".to_string();

            let out = compile_aarch64(&prog, opts).expect("compile_aarch64");
            assert!(out.c_header.contains("uint32_t add_accum(uint32_t delta);"));
            assert!(
                out.c_header
                    .contains("uint32_t run_physics(uint32_t * out);")
            );
            assert!(!out.c_header.contains("aun_state_init"));

            let prefix = if dialect == AsmDialect::Darwin {
                "_"
            } else {
                ""
            };
            let mut vm = Aarch64Vm::new();
            vm.load_asm(&out.asm_listing);

            // Verify non-zero static mut ACCUM starts at 100 and persists across calls.
            assert_eq!(vm.call(&format!("{prefix}add_accum"), &[23]), 123);
            assert_eq!(vm.call(&format!("{prefix}add_accum"), &[7]), 130);

            // Pass a 64-bit host buffer above 4 GiB into run_physics(out).
            let host_buf = 0x0000_0001_0030_0000u64;
            vm.poison_region(host_buf, 24, 0xCC);
            let ret = vm.call(&format!("{prefix}run_physics"), &[host_buf]);
            assert_eq!(ret, 130);
            assert_eq!(vm.read32(host_buf), 84);
            assert_eq!(vm.read32(host_buf + 4), 15);
            assert_eq!(vm.read32(host_buf + 8), 30);
            assert_eq!(vm.read32(host_buf + 12), (960u32 << 16) | 1920u32);
            assert_eq!(vm.read32(host_buf + 16), (-192i32) as u32);
            assert_eq!(vm.read32(host_buf + 20), 0x0000_FFF9);
        }
    }
}

#[test]
fn aarch64_e2e_context_mode_multi_instance_isolation() {
    let prog = aun_front::compile_str(0, MODULE_SRC).expect("front-end compile aarch64");

    for dialect in [AsmDialect::Darwin, AsmDialect::Elf] {
        let mut opts = CompileOptions::release();
        opts.dialect = dialect;
        opts.state_model = StateModel::Context;
        opts.module_name = "mac_mod".to_string();

        let out = compile_aarch64(&prog, opts).expect("compile_aarch64 context");
        assert!(out.c_header.contains("void aun_state_init(void *ctx);"));
        assert!(
            out.c_header
                .contains("uint32_t add_accum(void *ctx, uint32_t delta);")
        );
        // Context mode must NOT emit a static __aun_ram buffer.
        assert!(!out.asm_listing.contains("__aun_ram"));

        let prefix = if dialect == AsmDialect::Darwin {
            "_"
        } else {
            ""
        };
        let mut vm = Aarch64Vm::new();
        vm.load_asm(&out.asm_listing);

        // Two caller-owned state instances above 4 GiB, poisoned with 0xA5 before init.
        let ctx_a = 0x0000_0001_0031_0000u64;
        let ctx_b = 0x0000_0001_0032_0000u64;
        let sz = u64::from(out.state_size_bytes);
        vm.poison_region(ctx_a, sz, 0xA5);
        vm.poison_region(ctx_b, sz, 0xA5);

        vm.call(&format!("{prefix}aun_state_init"), &[ctx_a]);
        vm.call(&format!("{prefix}aun_state_init"), &[ctx_b]);

        // Interleave calls across both instances and verify complete isolation.
        assert_eq!(vm.call(&format!("{prefix}add_accum"), &[ctx_a, 10]), 110);
        assert_eq!(vm.call(&format!("{prefix}add_accum"), &[ctx_b, 500]), 600);
        assert_eq!(vm.call(&format!("{prefix}add_accum"), &[ctx_a, 5]), 115);
        assert_eq!(vm.call(&format!("{prefix}add_accum"), &[ctx_b, 1]), 601);
    }
}

#[test]
fn aarch64_e2e_reassoc_shift_memfill_and_uchiguri_offset_zero() {
    // Regression test for #254 (reassoc_shift on u16 index), #256 (MemFill repeat literals),
    // and #257 (Uchiguri local frame placed at offset 0 before large static mut arrays).
    let src = r#"
        target mac_mod : aarch64 {}

        static mut BIG_BUF: [u8; 32768] = [0u8; 32768];
        static mut V_PBUF: [u8; 128] = [0u8; 128];

        pub fn fill_and_sum(seed: i32) -> i32 {
            let mut o: [i32; 8] = [seed; 8];
            let mut acc: i32 = 0i32;
            let mut i: u8 = 0u8;
            while i < 8u8 {
                acc = acc +% o[i];
                i = i +% 1u8;
            }
            acc
        }

        pub fn scan_pairs(pbase: u16) -> i32 {
            let mut si: u8 = 0u8;
            while si < 8u8 {
                let idx0: u16 = pbase +% 49u16 +% ((si as u16) << 1u16);
                let idx1: u16 = pbase +% 50u16 +% ((si as u16) << 1u16);
                V_PBUF[idx0] = si +% 1u8;
                V_PBUF[idx1] = (si +% 10u8);
                si = si +% 1u8;
            }
            let mut total: i32 = 0i32;
            let mut ri: u8 = 0u8;
            while ri < 8u8 {
                let dst: u8 = V_PBUF[pbase +% 49u16 +% ((ri as u16) << 1u16)];
                let dep: i8 = V_PBUF[pbase +% 50u16 +% ((ri as u16) << 1u16)] as i8;
                total = total +% (dst as i32) +% (dep as i32);
                ri = ri +% 1u8;
            }
            // Touch BIG_BUF so it stays live.
            BIG_BUF[0] = (total & 0xFFi32) as u8;
            total
        }
    "#;

    let prog = aun_front::compile_str(0, src).expect("front-end compile");
    let mut opts = CompileOptions::release();
    opts.dialect = AsmDialect::Darwin;
    opts.state_model = StateModel::Context;
    opts.module_name = "reassoc_test".to_string();

    let out = compile_aarch64(&prog, opts).expect("compile_aarch64");

    // #257: `fill_and_sum` only accesses locals (no BIG_BUF), so its body should use direct
    // `[x19, #imm]` loads/stores with zero `movk x16` large-offset materializations.
    let fill_start = out
        .asm_listing
        .find("__aun_fn_0_fill_and_sum:")
        .expect("fill_and_sum fn");
    let fill_end = out.asm_listing[fill_start..]
        .find("__aun_fn_1_scan_pairs:")
        .map(|d| fill_start + d)
        .unwrap_or(out.asm_listing.len());
    let fill_asm = &out.asm_listing[fill_start..fill_end];
    assert!(
        !fill_asm.contains("movk x16"),
        "Uchiguri locals in fill_and_sum should sit near offset 0 without large-offset movk:\n{fill_asm}"
    );

    let mut vm = Aarch64Vm::new();
    vm.load_asm(&out.asm_listing);
    let ctx = 0x0000_0001_0040_0000u64;
    vm.poison_region(ctx, u64::from(out.state_size_bytes), 0xA5);
    vm.call("_aun_state_init", &[ctx]);

    // #256: MemFill repeat literal `[seed; 8]`
    assert_eq!(vm.call("_fill_and_sum", &[ctx, 123]) as i32, 123 * 8);
    assert_eq!(
        vm.call("_fill_and_sum", &[ctx, (-7i32) as u32 as u64]) as i32,
        -56
    );

    // #254: sum_{i=0..8} ((i+1) + (i+10)) = 36 + 108 = 144
    assert_eq!(vm.call("_scan_pairs", &[ctx, 4]) as i32, 144);
}

#[test]
fn aarch64_e2e_256kib_array_in_context_mode() {
    let src = r#"
        target mac_mod : aarch64 {}

        static mut PCM: [u8; 262144] = [0u8; 262144];

        pub fn pcm_len() -> u32 {
            PCM.len()
        }

        pub fn pcm_write_read(idx: u32, v: u8) -> u8 {
            PCM[idx] = v;
            PCM[idx]
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front-end compile 256 KiB AArch64 array");
    let mut opts = CompileOptions::release();
    opts.dialect = AsmDialect::Darwin;
    opts.state_model = StateModel::Context;
    opts.module_name = "pcm256k".to_string();

    let out = compile_aarch64(&prog, opts).expect("compile_aarch64 256 KiB");
    assert!(out.state_size_bytes >= 262_144);

    let mut vm = Aarch64Vm::new();
    vm.load_asm(&out.asm_listing);
    let ctx = 0x0000_0001_0050_0000u64;
    vm.call("_aun_state_init", &[ctx]);

    assert_eq!(vm.call("_pcm_len", &[ctx]), 262_144);
    assert_eq!(vm.call("_pcm_write_read", &[ctx, 200_000, 0x5A]), 0x5A);
    assert_eq!(vm.call("_pcm_write_read", &[ctx, 262_143, 0xC3]), 0xC3);
}

#[test]
fn aarch64_e2e_inline_asm_64bit_mac_operands() {
    let src = r#"
        target mac_mod : aarch64 {}

        pub fn mac_shr28(a1: i32, b1: i32, a2: i32, b2: i32) -> i32 {
            let mut res: i32 = 0i32;
            unsafe {
                asm!(
                    "smull x0, w0, w1\nsmaddl x0, w2, w3, x0\nasr x0, x0, #28",
                    in("w0") a1,
                    in("w1") b1,
                    in("w2") a2,
                    in("w3") b2,
                    out("w0") res,
                    clobbers(x0, x1, x2, x3)
                );
            }
            res
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front-end compile AArch64 inline asm");
    let mut opts = CompileOptions::release();
    opts.dialect = AsmDialect::Darwin;
    opts.state_model = StateModel::Context;
    opts.module_name = "mac_asm".to_string();

    let out = compile_aarch64(&prog, opts).expect("compile_aarch64 inline asm");
    let mut vm = Aarch64Vm::new();
    vm.load_asm(&out.asm_listing);
    let ctx = 0x0000_0001_0060_0000u64;
    vm.call("_aun_state_init", &[ctx]);

    // ((1<<28)*3 + (1<<28)*(-1)) >> 28 = 2
    let one_q28 = (1u64 << 28) as u32 as u64;
    let neg_one = (-1i32) as u32 as u64;
    assert_eq!(
        vm.call("_mac_shr28", &[ctx, one_q28, 3, one_q28, neg_one]) as i32,
        2
    );
}

#[test]
fn aarch64_e2e_issue272_load_local_alias_not_clobbered_by_shared_callee_reg() {
    let src = r#"
        target host : aarch64 {}

        static mut V_START: [u32; 16] = [0u32; 16];
        static mut V_LSTART: [u32; 16] = [0u32; 16];
        static mut V_LEND: [u32; 16] = [0u32; 16];
        static mut V_FLAGS: [u8; 16] = [0u8; 16];

        pub fn init_voice(v: u8, s: u32, ls: u32, le: u32, fl: u8) {
            let i: u16 = v as u16;
            V_START[i] = s;
            V_LSTART[i] = ls;
            V_LEND[i] = le;
            V_FLAGS[i] = fl;
        }

        pub fn fetch_sample(v: u8, pos: u32) -> u32 {
            let s: u32 = V_START[v as u16];
            let ls: u32 = V_LSTART[v as u16];
            let le: u32 = V_LEND[v as u16];
            let fl: u8 = V_FLAGS[v as u16];
            if (fl & 1u8) != 0u8 && pos >= le {
                s +% ls
            } else {
                s +% pos
            }
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front #272");
    let out = compile_aarch64(
        &prog,
        CompileOptions {
            dialect: AsmDialect::Darwin,
            state_model: StateModel::Context,
            ..CompileOptions::release()
        },
    )
    .expect("compile_aarch64 #272");

    let mut vm = Aarch64Vm::new();
    vm.load_asm(&out.asm_listing);
    let ctx = 0x0000_0001_0070_0000u64;
    vm.call("_aun_state_init", &[ctx]);
    vm.call("_init_voice", &[ctx, 3, 1000, 200, 500, 1]);
    // Voice 3 with flags=1, pos=600 >= le=500 -> s + ls = 1200
    assert_eq!(vm.call("_fetch_sample", &[ctx, 3, 600]) as u32, 1200);
    // Voice 3 with flags=1, pos=100 < le=500 -> s + pos = 1100
    assert_eq!(vm.call("_fetch_sample", &[ctx, 3, 100]) as u32, 1100);
}
