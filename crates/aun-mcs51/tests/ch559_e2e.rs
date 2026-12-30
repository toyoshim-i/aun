//! End-to-end CH559 / E8051 simulator tests verifying Aun -> MCS-51 codegen on `sim559`.

use aun_mcs51::{CompileOptions, Mcs51Output, compile_mcs51};
use sim559::sim::{RunConfig, Simulator, StopReason};

fn compile_and_run_ch559(src: &str, max_cycles: u64, release: bool) -> (Mcs51Output, Simulator) {
    let prog = aun_front::compile_str(0, src).expect("front-end compile should succeed");
    let opts = if release {
        CompileOptions::release()
    } else {
        CompileOptions::debug()
    };
    let out = compile_mcs51(&prog, opts).expect("mcs51 compile should succeed");
    let mut sim = Simulator::new();
    sim.load_intel_hex(&out.intel_hex, true)
        .expect("load intel hex into sim559");
    // Poison IRAM and XRAM before boot to mirror uninitialized real CH559 RAM (#965).
    sim.memory.iram.fill(0xA5);
    sim.memory.xram[..0x1800].fill(0xA5);
    let outcome = sim.run(RunConfig {
        max_cycles: Some(max_cycles),
        stop_on_halt: true,
        ..Default::default()
    });
    assert!(
        matches!(outcome.stop_reason, StopReason::HaltLoop { .. }),
        "expected HaltLoop on sim559, got {:?} after {} cycles\nasm:\n{}",
        outcome.stop_reason,
        outcome.cycles_executed,
        out.asm_listing
    );
    (out, sim)
}

#[test]
fn ch559_e2e_arithmetic_control_flow_and_loops() {
    let src = r#"
        target ch559 : mcs51 {
            space Data  : data  @ 0x08..0x7F;
            space IData : idata @ 0x80..0xFF;
            space XData : xdata @ 0x0000..0x17FF;
            stack IStack @ 0x80..0xFF;
        }

        #[space(XData)] static mut OUT_X: [u8; 16] @ 0x0100;

        fn add_mul_acc(a: u16, b: u16) -> u16 {
            (a *% b) +% 7u16
        }

        fn sum_loop(n: u8) -> u16 {
            let mut acc: u16 = 0u16;
            let mut i: u8 = 1u8;
            while i <= n {
                acc = acc +% (i as u16);
                i = i +% 1u8;
            }
            acc
        }

        pub fn main() {
            // u8 hardware mul/div/rem
            let m8: u8 = 13u8 *% 17u8; // 221
            let q8: u8 = m8 / 10u8;    // 22
            let r8: u8 = m8 % 10u8;    // 1
            OUT_X[0] = m8;
            OUT_X[1] = q8;
            OUT_X[2] = r8;

            // i8 signed mul/div/rem & shifts
            let neg_q: i8 = (-25i8) / 4i8; // -6 = 0xFA
            let neg_r: i8 = (-25i8) % 4i8; // -1 = 0xFF
            let sh: i8 = (-16i8) >> 2i8;   // -4 = 0xFC
            OUT_X[3] = neg_q as u8;
            OUT_X[4] = neg_r as u8;
            OUT_X[5] = sh as u8;

            // u16 call, loop, div/rem
            let r16: u16 = add_mul_acc(123u16, 45u16); // 5535 + 7 = 5542 (0x15A6)
            let s16: u16 = sum_loop(10u8);             // 55
            let d16: u16 = r16 / s16;                  // 5542 / 55 = 100
            let rem16: u16 = r16 % s16;                // 5542 % 55 = 42
            OUT_X[6] = (r16 & 0xFFu16) as u8;
            OUT_X[7] = (r16 >> 8u16) as u8;
            OUT_X[8] = d16 as u8;
            OUT_X[9] = rem16 as u8;

            // Signed i16 compares including boundaries
            let a: i16 = (-32767i16) -% 1i16;
            let b: i16 = 100i16;
            let c: i16 = -50i16;
            let cmp_bits: u8 = (if a < b { 1u8 } else { 0u8 })
                | (if b > c { 2u8 } else { 0u8 })
                | (if c >= a { 4u8 } else { 0u8 })
                | (if b <= c { 8u8 } else { 0u8 });
            OUT_X[10] = cmp_bits; // 1 | 2 | 4 = 7

            // u32 add/sub/eq
            let u0: u32 = 0x0001_00FFu32;
            let u1: u32 = u0 +% 5u32; // 0x0001_0104
            OUT_X[11] = if u1 == 0x0001_0104u32 { 1u8 } else { 0u8 };
            OUT_X[12] = if u1 != u0 { 1u8 } else { 0u8 };
        }
    "#;

    for release in [false, true] {
        let (_out, sim) = compile_and_run_ch559(src, 200_000, release);
        assert_eq!(sim.memory.xram[0x0100], 221);
        assert_eq!(sim.memory.xram[0x0101], 22);
        assert_eq!(sim.memory.xram[0x0102], 1);
        assert_eq!(sim.memory.xram[0x0103], (-6i8) as u8);
        assert_eq!(sim.memory.xram[0x0104], (-1i8) as u8);
        assert_eq!(sim.memory.xram[0x0105], (-4i8) as u8);
        assert_eq!(sim.memory.xram[0x0106], 0xA6);
        assert_eq!(sim.memory.xram[0x0107], 0x15);
        assert_eq!(sim.memory.xram[0x0108], 100);
        assert_eq!(sim.memory.xram[0x0109], 42);
        assert_eq!(sim.memory.xram[0x010A], 7);
        assert_eq!(sim.memory.xram[0x010B], 1);
        assert_eq!(sim.memory.xram[0x010C], 1);
    }
}

#[test]
fn ch559_e2e_sfr_bit_timer0_isr_using_bank1_and_spsc_queue() {
    let src = r#"
        target ch559 : mcs51 {
            space Data  : data  @ 0x08..0x7F;
            space IData : idata @ 0x80..0xFF;
            space XData : xdata @ 0x0000..0x17FF;
            stack IStack @ 0x80..0xFF;

            interrupt_controller Ch559Int {
                disable => asm!("clr EA");
                enable  => asm!("setb EA");
                source Timer0 @ irq(1);
            }
        }

        const TMOD: u8 = 0x89u8;
        const TL0: u8  = 0x8Au8;
        const TH0: u8  = 0x8Cu8;
        const P1: u8   = 0x90u8;
        const TCON: u8 = 0x88u8;
        const IE: u8   = 0xA8u8;

        const LUT: [u8; 4] = [0x11u8, 0x22u8, 0x33u8, 0x44u8];

        #[owned_by(Timer0)]
        static mut IRQ_SEQ: u8 = 0u8;

        static mut EV_Q: Queue<u8, 4>;
        #[space(XData)]
        static mut OUT_BUF: [u8; 8] @ 0x0200;

        #[interrupt(Timer0, using(bank1))]
        fn timer0_isr() {
            let val: u8 = LUT[(IRQ_SEQ & 3u8) as u16];
            let _ok: bool = EV_Q.push(val);
            IRQ_SEQ = IRQ_SEQ +% 1u8;
            io_out(P1, IRQ_SEQ);
        }

        pub fn main() {
            // Configure Timer0 Mode 2 (8-bit auto-reload every 32 cycles)
            io_out(TMOD, 0x02u8);
            io_out(TH0, 0xE0u8);
            io_out(TL0, 0xE0u8);
            io_bit_out(IE, 1u8, true);
            io_bit_out(IE, 7u8, true);
            io_bit_out(TCON, 4u8, true);

            let mut received: u8 = 0u8;
            let mut sum: u8 = 0u8;
            while received < 3u8 {
                let mut ev: u8 = 0u8;
                if EV_Q.pop(&mut ev) {
                    OUT_BUF[received as u16] = ev;
                    sum = sum +% ev;
                    received = received +% 1u8;
                }
            }

            io_bit_out(TCON, 4u8, false);
            io_bit_out(IE, 7u8, false);

            let snap: u8 = critical { IRQ_SEQ };
            OUT_BUF[3] = sum;
            OUT_BUF[4] = if snap >= 3u8 { 1u8 } else { 0u8 };
        }
    "#;

    let (_out, sim) = compile_and_run_ch559(src, 200_000, false);
    assert_eq!(sim.memory.xram[0x0200], 0x11);
    assert_eq!(sim.memory.xram[0x0201], 0x22);
    assert_eq!(sim.memory.xram[0x0202], 0x33);
    assert_eq!(sim.memory.xram[0x0203], 0x11 + 0x22 + 0x33);
    assert_eq!(sim.memory.xram[0x0204], 1);
    assert!(sim.peripherals.gpio.read_port_latch(1) >= 3);
}

#[test]
fn ch559_e2e_machine_pool_nonzero_init_and_mixed_slices() {
    let src = r#"
        target ch559 : mcs51 {
            space Data  : data  @ 0x08..0x7F;
            space IData : idata @ 0x80..0xFF;
            space XData : xdata @ 0x0000..0x17FF;
            stack IStack @ 0x80..0xFF;
        }

        struct Bullet {
            x: u8,
            y: u8,
        }

        machine App {
            state Boot;
            state Active { count: u8 };
            transitions {
                Boot -> Active;
            }
            on Boot {
                fn step(&mut self, inc: u8) {
                    if inc == 0u8 {
                        return;
                    }
                    transit Active { count: inc +% G_SEED };
                }
                fn total(&self) -> u8 { 0u8 }
            }
            on Active {
                fn on_enter(&mut self) {
                    G_LOG[0] = G_LOG[0] +% 10u8;
                }
                fn step(&mut self, inc: u8) {
                    self.count = self.count +% inc;
                }
                fn total(&self) -> u8 { self.count }
            }
        }

        #[space(Data)] static mut G_SEED: u8 = 40u8;
        static mut G_LOG: [u8; 5] = [5u8, 0u8, 0u8, 0u8, 0u8];
        static mut G_APP: App;
        static mut G_POOL: Pool<Bullet, 4>;
        #[space(XData)] static mut OUT_R: [u8; 8] @ 0x0300;

        fn sum_bytes(s: &const [u8]) -> u8 {
            let mut acc: u8 = 0u8;
            for i in 0u16..s.len() {
                acc = acc +% s[i];
            }
            acc
        }

        pub fn main() {
            // Non-zero Data & XData init verification
            OUT_R[0] = G_SEED;   // 40
            OUT_R[1] = G_LOG[0]; // 5

            // Machine transitions + on_enter hook + method dispatch
            G_APP.step(0u8);                    // stays in Boot
            let r0: u8 = G_APP.total();         // 0
            G_APP.step(2u8);                    // Boot -> Active(42), on_enter sets G_LOG[0] = 15
            G_APP.step(8u8);                    // Active count = 50
            let r1: u8 = G_APP.total();
            OUT_R[2] = r0;
            OUT_R[3] = r1;
            OUT_R[4] = G_LOG[0]; // 15

            // Pool<Bullet, 4>
            let h0: Handle<Bullet> = G_POOL.alloc(Bullet { x: 11u8, y: 22u8 });
            let h1: Handle<Bullet> = G_POOL.alloc(Bullet { x: 33u8, y: 44u8 });
            G_POOL.free(h0);
            let h2: Handle<Bullet> = G_POOL.alloc(Bullet { x: 7u8, y: 9u8 });
            let b1: &Bullet = G_POOL.get(h1);
            let b2: &Bullet = G_POOL.get(h2);
            OUT_R[5] = b1.x +% b2.y; // 33 + 9 = 42

            // Mixed ConstSlice (ROM string literal + local RAM byte array)
            let local_arr: [u8; 3] = [1u8, 2u8, 3u8];
            let s_rom: u8 = sum_bytes(b"\x0A\x14\x1E"); // 60
            let s_ram: u8 = sum_bytes(&local_arr);      // 6
            OUT_R[6] = s_rom +% s_ram; // 66
        }
    "#;

    let (_out, sim) = compile_and_run_ch559(src, 200_000, false);
    assert_eq!(sim.memory.xram[0x0300], 40);
    assert_eq!(sim.memory.xram[0x0301], 5);
    assert_eq!(sim.memory.xram[0x0302], 0);
    assert_eq!(sim.memory.xram[0x0303], 50);
    assert_eq!(sim.memory.xram[0x0304], 15);
    assert_eq!(sim.memory.xram[0x0305], 42);
    assert_eq!(sim.memory.xram[0x0306], 66);
}

#[test]
fn ch559_e2e_issue47_aggregate_by_value_returns() {
    let src = r#"
        target ch559 : mcs51 {
            space Data  : data  @ 0x08..0x7F;
            space IData : idata @ 0x80..0xFF;
            space XData : xdata @ 0x0000..0x17FF;
            stack IStack @ 0x80..0xFF;
        }

        struct DiskOp {
            drv: u8,
            flags: u8,
            lba: u16,
            count: u16,
        }

        #[space(XData)] static mut OUT_R: [u8; 16] @ 0x0400;

        pub fn make_op(drv: u8, lba: u16) -> DiskOp {
            if drv == 0u8 {
                return DiskOp { drv: 0u8, flags: 0x11u8, lba: lba, count: 1u16 };
            }
            DiskOp { drv: drv, flags: 0x22u8, lba: lba +% 10u16, count: 4u16 }
        }

        pub fn make_arr5(x: u8) -> [u8; 5] {
            [x, x +% 1u8, x +% 2u8, x +% 3u8, x +% 4u8]
        }

        pub fn main() {
            let op0: DiskOp = make_op(0u8, 0x1234u16);
            let op1: DiskOp = make_op(3u8, 0x0100u16);
            let a5: [u8; 5] = make_arr5(20u8);

            OUT_R[0] = op0.drv;
            OUT_R[1] = op0.flags;
            OUT_R[2] = (op0.lba & 0xFFu16) as u8;
            OUT_R[3] = (op0.lba >> 8u16) as u8;
            OUT_R[4] = op1.drv;
            OUT_R[5] = op1.flags;
            OUT_R[6] = (op1.lba & 0xFFu16) as u8;
            OUT_R[7] = (op1.lba >> 8u16) as u8;
            OUT_R[8] = op1.count as u8;
            OUT_R[9] = a5[0];
            OUT_R[10] = a5[4];
            OUT_R[11] = make_op(2u8, 50u16).lba as u8;
        }
    "#;

    for release in [false, true] {
        let (_out, sim) = compile_and_run_ch559(src, 200_000, release);
        assert_eq!(sim.memory.xram[0x0400], 0);
        assert_eq!(sim.memory.xram[0x0401], 0x11);
        assert_eq!(sim.memory.xram[0x0402], 0x34);
        assert_eq!(sim.memory.xram[0x0403], 0x12);
        assert_eq!(sim.memory.xram[0x0404], 3);
        assert_eq!(sim.memory.xram[0x0405], 0x22);
        assert_eq!(sim.memory.xram[0x0406], 0x0A);
        assert_eq!(sim.memory.xram[0x0407], 0x01);
        assert_eq!(sim.memory.xram[0x0408], 4);
        assert_eq!(sim.memory.xram[0x0409], 20);
        assert_eq!(sim.memory.xram[0x040A], 24);
        assert_eq!(sim.memory.xram[0x040B], 60);
    }
}

#[test]
fn ch559_e2e_fixed_cast_scaling() {
    let src = r#"
        target ch559 : mcs51 {
            space Data  : data  @ 0x08..0x7F;
            space IData : idata @ 0x80..0xFF;
            space XData : xdata @ 0x0000..0x17FF;
            stack IStack @ 0x80..0xFF;
        }

        #[space(XData)] static mut OUT_X: [u8; 16] @ 0x0500;

        fn mul_q8(a: q8_8, b: q8_8) -> q8_8 { a *% b }
        fn mul_q10(a: q10_6, b: q10_6) -> q10_6 { a *% b }
        fn div_q8(a: q8_8, b: q8_8) -> q8_8 { a / b }
        fn div_q10(a: q10_6, b: q10_6) -> q10_6 { a / b }
        fn mul_u4(a: fixed<u8, 4>, b: fixed<u8, 4>) -> fixed<u8, 4> { a *% b }
        fn div_u4(a: fixed<u8, 4>, b: fixed<u8, 4>) -> fixed<u8, 4> { a / b }

        pub fn main() {
            let q_u: q8_8 = 5u8 as q8_8;
            let q_i: q10_6 = (-3i8) as q10_6;
            let q_w: q8_8 = q_i as q8_8;
            let q_n: q10_6 = q_u as q10_6;
            let q_int: i8 = (-2.25q8_8) as i8;

            OUT_X[0] = (q_u.raw() == 0x0500i16) as u8;
            OUT_X[1] = (q_i.raw() == -192i16) as u8;
            OUT_X[2] = (q_w.raw() == -0x0300i16) as u8;
            OUT_X[3] = (q_n.raw() == 320i16) as u8;
            OUT_X[4] = (q_int == -3i8) as u8;
            OUT_X[5] = (mul_q8(1.50q8_8, -2.25q8_8) == -3.375q8_8) as u8;
            OUT_X[6] = (mul_q10(-4.50q10_6, 3.00q10_6) == -13.50q10_6) as u8;
            OUT_X[7] = (div_q8(3.00q8_8, 1.50q8_8) == 2.00q8_8) as u8;
            OUT_X[8] = (div_q8(-3.00q8_8, 2.00q8_8) == -1.50q8_8) as u8;
            OUT_X[9] = (div_q10(-9.00q10_6, -1.50q10_6) == 6.00q10_6) as u8;
            let u4_25: fixed<u8, 4> = 2.5;
            let u4_15: fixed<u8, 4> = 1.5;
            let u4_30: fixed<u8, 4> = 3.0;
            OUT_X[10] = (mul_u4(u4_25, u4_15).raw() == 0x3Cu8) as u8;
            OUT_X[11] = (div_u4(u4_30, u4_15).raw() == 0x20u8) as u8;
        }
    "#;

    for release in [false, true] {
        let (_out, sim) = compile_and_run_ch559(src, 200_000, release);
        for i in 0..12 {
            assert_eq!(
                sim.memory.xram[0x0500 + i],
                1,
                "mismatch at {i} (release={release})"
            );
        }
    }
}

#[test]
fn ch559_e2e_bcd_portable_arithmetic_and_display() {
    let src = r#"
        target ch559:mcs51 {
            space Data:data @ 0x08..0x7F;space IData:idata @ 0x80..0xFF;
            space XData:xdata @ 0x0000..0x17FF;stack IStack @ 0x80..0xFF;
        }
        #[space(XData)] static mut OUT:[u8;16] @ 0x0100;
        #[space(XData)] static mut A:bcd<3> @ 0x0110;
        #[space(XData)] static mut B:bcd<3> @ 0x0112;#[space(XData)] static mut PTS:u16 @ 0x0114;
        pub fn main(){
            A=999;B=1;let sum:bcd<3>=A+%B;let diff:bcd<3>=B-%A;
            OUT[0u8]=sum as u8;OUT[1u8]=diff as u8;
            let sat:bcd<3>=A+|B;OUT[2u8]=sat.digit(2u8);
            let shifted:bcd<3>=A>>2u8;OUT[3u8]=shifted as u8;
            let mut text:[u8;3]=[0u8;3];A.to_ascii(&mut text);OUT[4u8]=text[0u8];OUT[5u8]=text[2u8];
            A=123;let mut i:u8=6u8;for d in A.digits_lsd(){OUT[i]=d;i=i+%1u8;}for d in A.digits_msd(){OUT[i]=d;i=i+%1u8;}
            PTS=65535u16;let big:bcd<5>=PTS as bcd<5>;OUT[12u8]=big as u8;OUT[13u8]=big.digit(4u8);
            let raw:[u8;2]=[35u8,1u8];let imported:bcd<3>=bcd<3>::from(&raw);OUT[14u8]=imported as u8;OUT[15u8]=if big>(10000 as bcd<5>){1u8}else{0u8};
        }
    "#;
    for release in [false, true] {
        let (out, sim) = compile_and_run_ch559(src, 2_000_000, release);
        assert_eq!(
            &sim.memory.xram[0x100..0x110],
            &[0, 2, 9, 9, 57, 57, 3, 2, 1, 1, 2, 3, 255, 6, 123, 1]
        );
        assert!(!out.asm_listing.contains("daa"));
    }
}

#[test]
fn ch559_e2e_issue104_child_machine_on_exit_and_pool_free() {
    let src = r#"
        target ch559 : mcs51 {
            space Data  : data  @ 0x08..0x7F;
            space IData : idata @ 0x80..0xFF;
            space XData : xdata @ 0x0000..0x17FF;
            stack IStack @ 0x80..0xFF;
        }

        #[space(XData)] static mut OUT: [u8; 24] @ 0x0600;
        #[space(XData)] static mut OUT_LEN: u8 @ 0x0620;

        fn log(code: u8) {
            let i: u8 = OUT_LEN;
            OUT[i as u16] = code;
            OUT_LEN = i +% 1u8;
        }

        machine Child {
            id: u8,
            state A;
            state B;
            initial A;
            transitions { A -> B; B -> A; }
            on A {
                fn on_exit(&mut self) { log(20u8 +% self.id); }
            }
            on B {
                fn on_exit(&mut self) { log(30u8 +% self.id); }
            }
        }

        fn mk_child(id: u8) -> Child {
            let mut c: Child = Child::new();
            c.id = id;
            c
        }

        struct Wrap {
            c: Child,
            pair: [Child; 2],
        }

        machine Parent {
            shared_c: Child,
            state Idle;
            state Busy {
                first: Child,
                wrap: Wrap,
            };
            state InGame {
                hud: Child,
                state Stage1 { boss: Child };
                state Stage2;
                initial Stage1;
            };
            initial Idle;
            transitions {
                Idle -> Busy;
                Busy -> Idle;
                Idle -> InGame::Stage1;
                InGame::Stage1 -> InGame::Stage2;
                InGame -> Idle;
            }
            on Busy {
                fn on_exit(&mut self) { log(90u8); }
            }
            on InGame {
                fn on_exit(&mut self) { log(91u8); }
            }
            on InGame::Stage1 {
                fn on_exit(&mut self) { log(92u8); }
                fn next(&mut self) { transit InGame::Stage2; }
            }
            on InGame::Stage2 {
                fn on_exit(&mut self) { log(93u8); }
            }
        }

        #[space(XData)] static mut P_PARENT: Pool<Parent, 2>;
        #[space(XData)] static mut P_WRAP: Pool<Wrap, 2>;

        pub fn main() {
            OUT_LEN = 0u8;
            let mut p: Parent = Parent::new();
            p.shared_c = mk_child(9u8);
            p.transit(Busy {
                first: mk_child(1u8),
                wrap: Wrap {
                    c: mk_child(2u8),
                    pair: [mk_child(3u8), mk_child(4u8)],
                },
            });
            // Busy -> Idle: 21, 22, 23, 24, 90
            p.transit(Idle);
            // HSM LCA: Stage1 -> Stage2 (26, 92), then Stage2 -> Idle (93, 25, 91)
            p.transit(InGame::Stage1 {
                hud: mk_child(5u8),
                boss: mk_child(6u8),
            });
            p.next();
            p.transit(Idle);

            // Pool<Parent, 2>: Busy exits (28, 21, 22, 23, 90) BEFORE shared_c (27)
            let mut pm: Parent = Parent::new();
            pm.shared_c = mk_child(7u8);
            let h = P_PARENT.alloc_or_panic(pm);
            P_PARENT.get_mut(h).transit(Busy {
                first: mk_child(8u8),
                wrap: Wrap {
                    c: mk_child(1u8),
                    pair: [mk_child(2u8), mk_child(3u8)],
                },
            });
            P_PARENT.free(h);

            // Pool<Wrap, 2>: 24, 25, 26
            let hw = P_WRAP.alloc_or_panic(Wrap {
                c: mk_child(4u8),
                pair: [mk_child(5u8), mk_child(6u8)],
            });
            P_WRAP.free(hw);
        }
    "#;
    for release in [false, true] {
        let (_out, sim) = compile_and_run_ch559(src, 2_000_000, release);
        let len = sim.memory.xram[0x0620] as usize;
        assert_eq!(
            &sim.memory.xram[0x0600..0x0600 + len],
            &[
                21, 22, 23, 24, 90, 26, 92, 93, 25, 91, 28, 21, 22, 23, 90, 27, 24, 25, 26,
            ],
            "ch559 issue104 mismatch (release={release})"
        );
    }
}

#[test]
fn ch559_e2e_issue83_saturating_arithmetic() {
    let src = r#"
        target ch559 : mcs51 {
            space Data  : data  @ 0x08..0x7F;
            space IData : idata @ 0x80..0xFF;
            space XData : xdata @ 0x0000..0x17FF;
            stack IStack @ 0x80..0xFF;
        }
        #[space(XData)] volatile static mut IN_X: [u8; 16] @ 0x0200;
        #[space(XData)] static mut OUT_X: [u8; 32] @ 0x0100;

        pub fn main() {
            // Runtime inputs loaded from XData so constant folding cannot hide bugs.
            let a: u8 = IN_X[0]; // 200
            let b: u8 = IN_X[1]; // 100
            let c: u8 = IN_X[2]; // 10
            let d: u8 = IN_X[3]; // 20

            // u8 +|, -|, *|
            OUT_X[0] = a +| b;       // 255
            OUT_X[1] = c -| d;       // 0
            OUT_X[2] = d *| d;       // 255
            OUT_X[3] = c *| d;       // 200 (in-range)

            // i8 +|, -|, *|
            let sa: i8 = b as i8;        // 100
            let sb: i8 = 50i8;
            let sc: i8 = (-100i8) +% (IN_X[4] as i8); // -100
            let sd: i8 = d as i8;        // 20
            let smin: i8 = (-127i8 -% 1i8) +% (IN_X[4] as i8); // -128
            let m1: i8 = (-1i8) +% (IN_X[4] as i8);     // -1
            OUT_X[4] = (sa +| sb) as u8;     // 127
            OUT_X[5] = (sc +| (-sb)) as u8;  // -128 (0x80)
            OUT_X[6] = (sa -| (-sb)) as u8;  // 127
            OUT_X[7] = (sc -| sb) as u8;     // -128 (0x80)
            OUT_X[8] = (sd *| sd) as u8;     // 127
            OUT_X[9] = ((-sd) *| sd) as u8;  // -128 (0x80)
            OUT_X[10] = (smin *| m1) as u8;  // 127
            OUT_X[11] = (5i8 *| (-(IN_X[5] as i8))) as u8; // 5 * -6 = -30 (0xE2)

            // u16 +|, -|, *|
            let w: u16 = (a as u16) *% 300u16; // 60000
            let u16_add: u16 = w +| ((b as u16) *% 100u16); // 65535
            let u16_sub: u16 = (c as u16) -| (d as u16);    // 0
            let u16_mul: u16 = ((a as u16) +% 100u16) *| 300u16; // 90000 -> 65535
            let u16_ok: u16 = (a as u16) *| (a as u16);     // 40000 (0x9C40)
            OUT_X[12] = if u16_add == 65535u16 { 1u8 } else { 0u8 };
            OUT_X[13] = if u16_sub == 0u16 { 1u8 } else { 0u8 };
            OUT_X[14] = if u16_mul == 65535u16 { 1u8 } else { 0u8 };
            OUT_X[15] = if u16_ok == 40000u16 { 1u8 } else { 0u8 };

            // i16 +|, -|, *|
            let i16_p: i16 = (a as i16) *% 150i16; // 30000
            let i16_n: i16 = -i16_p;               // -30000
            let i16_add: i16 = i16_p +| 10000i16;  // 32767
            let i16_sub: i16 = i16_n -| 10000i16;  // -32768
            let i16_mp: i16 = ((a as i16) +% 100i16) *| 300i16;  // 32767
            let i16_mn: i16 = (-((a as i16) +% 100i16)) *| 300i16; // -32768
            let i16_ok: i16 = (-(b as i16)) *| (a as i16); // -20000
            let i16_min: i16 = -32767i16 -% 1i16;
            OUT_X[16] = if i16_add == 32767i16 { 1u8 } else { 0u8 };
            OUT_X[17] = if i16_sub == i16_min { 1u8 } else { 0u8 };
            OUT_X[18] = if i16_mp == 32767i16 { 1u8 } else { 0u8 };
            OUT_X[19] = if i16_mn == i16_min { 1u8 } else { 0u8 };
            OUT_X[20] = if i16_ok == -20000i16 { 1u8 } else { 0u8 };

            // u32 / i32 +|, -|
            let u32_hi: u32 = 0xFFFF_FFF0u32 +% (IN_X[4] as u32);
            let i32_hi: i32 = 0x7FFF_FFF0i32 +% (IN_X[4] as i32);
            let i32_lo: i32 = -0x7FFF_FFF0i32 +% (IN_X[4] as i32);
            OUT_X[21] = if (u32_hi +| 0x20u32) == 0xFFFF_FFFFu32 { 1u8 } else { 0u8 };
            OUT_X[22] = if ((c as u32) -| (d as u32)) == 0u32 { 1u8 } else { 0u8 };
            OUT_X[23] = if (i32_hi +| 0x20i32) == 0x7FFF_FFFFi32 { 1u8 } else { 0u8 };
            OUT_X[24] = if (i32_lo -| 0x20i32) == -0x7FFF_FFFFi32 -% 1i32 { 1u8 } else { 0u8 };

            // Fixed-point q8_8 *|
            let fx: q8_8 = q8_8::from_raw((d as i16) << 8i16); // 20.0
            let fmul: q8_8 = fx *| fx; // 400.0 -> saturates to max (0x7FFF)
            let fnmul: q8_8 = (-fx) *| fx; // -400.0 -> saturates to min (-32768)
            OUT_X[25] = if fmul.raw() == 32767i16 { 1u8 } else { 0u8 };
            OUT_X[26] = if fnmul.raw() == i16_min { 1u8 } else { 0u8 };
        }
    "#;

    for release in [false, true] {
        let prog = aun_front::compile_str(0, src).expect("front compile #83");
        let opts = if release {
            aun_mcs51::CompileOptions::release()
        } else {
            aun_mcs51::CompileOptions::debug()
        };
        let out = aun_mcs51::compile_mcs51(&prog, opts).expect("mcs51 compile #83");
        let mut sim = Simulator::new();
        sim.load_intel_hex(&out.intel_hex, true)
            .expect("load intel hex into sim559");
        sim.memory.xram[0x0200] = 200;
        sim.memory.xram[0x0201] = 100;
        sim.memory.xram[0x0202] = 10;
        sim.memory.xram[0x0203] = 20;
        sim.memory.xram[0x0204] = 0;
        sim.memory.xram[0x0205] = 6;
        let outcome = sim.run(RunConfig {
            max_cycles: Some(500_000),
            stop_on_halt: true,
            ..Default::default()
        });
        assert!(
            matches!(outcome.stop_reason, StopReason::HaltLoop { .. }),
            "expected HaltLoop on sim559, got {:?}\nasm:\n{}",
            outcome.stop_reason,
            out.asm_listing
        );

        let x = &sim.memory.xram[0x0100..0x011B];
        assert_eq!(x[0], 255, "u8 200 +| 100 (release={release})");
        assert_eq!(x[1], 0, "u8 10 -| 20 (release={release})");
        assert_eq!(x[2], 255, "u8 20 *| 20 (release={release})");
        assert_eq!(x[3], 200, "u8 10 *| 20 (release={release})");
        assert_eq!(x[4], 127, "i8 100 +| 50 (release={release})");
        assert_eq!(x[5], 0x80, "i8 -100 +| -50 (release={release})");
        assert_eq!(x[6], 127, "i8 100 -| -50 (release={release})");
        assert_eq!(x[7], 0x80, "i8 -100 -| 50 (release={release})");
        assert_eq!(x[8], 127, "i8 20 *| 20 (release={release})");
        assert_eq!(x[9], 0x80, "i8 -20 *| 20 (release={release})");
        assert_eq!(x[10], 127, "i8 -128 *| -1 (release={release})");
        assert_eq!(x[11], (-30i8) as u8, "i8 5 *| -6 (release={release})");
        for (idx, &val) in x.iter().enumerate().take(27).skip(12) {
            assert_eq!(val, 1, "check OUT_X[{idx}] failed (release={release})");
        }
    }
}

#[test]
fn ch559_e2e_issue44_xdata_init_and_32bit_mul_div() {
    let src = r#"
        target ch559 : mcs51 {
            space Data  : data  @ 0x08..0x7F;
            space IData : idata @ 0x80..0xFF;
            space XData : xdata @ 0x0000..0x17FF;
            stack IStack @ 0x80..0xFF;
        }

        #[space(XData)] static mut XCFG: [u8; 4] = [0x11, 0x22, 0x33, 0x44];
        #[space(XData)] static mut XVAL: u16 = 0xBEEFu16;
        #[space(XData)] static mut IN_U32: [u32; 4] = [48_000_000u32, 115_200u32, 0x0001_2345u32, 0x0000_0067u32];
        #[space(XData)] static mut OUT_X: [u8; 16] @ 0x0100;

        pub fn main() {
            // 1. Resident XData non-zero static mut initializers
            OUT_X[0] = XCFG[0];
            OUT_X[1] = XCFG[3];
            OUT_X[2] = (XVAL & 0xFFu16) as u8;
            OUT_X[3] = (XVAL >> 8u16) as u8;

            // 2. Unsigned 32-bit div/rem (FREQ_SYS / baud)
            let freq: u32 = IN_U32[0];
            let baud: u32 = IN_U32[1];
            let q_uart: u32 = freq / baud; // 416 = 0x01A0
            let r_uart: u32 = freq % baud; // 76800 = 0x0001_2C00
            OUT_X[4] = if q_uart == 416u32 { 1u8 } else { 0u8 };
            OUT_X[5] = if r_uart == 76_800u32 { 1u8 } else { 0u8 };

            // 3. Unsigned 32-bit mul (runtime operands so not constant-folded)
            let prod: u32 = IN_U32[2] *% IN_U32[3]; // 0x0075_30C3
            OUT_X[6] = if prod == 0x0075_30C3u32 { 1u8 } else { 0u8 };

            // 4. Unsigned 32-bit div/rem with MSB-set divisor
            let z_u32: u32 = (XCFG[0] -% 0x11u8) as u32;
            let big: u32 = 0xFFFF_FFFFu32 -% z_u32;
            let msb_div: u32 = 0x8000_0001u32 +% z_u32;
            OUT_X[7] = if (big / msb_div) == 1u32 { 1u8 } else { 0u8 };
            OUT_X[8] = if (big % msb_div) == 0x7FFF_FFFEu32 { 1u8 } else { 0u8 };

            // 5. Signed 32-bit div/rem across all 4 sign combinations
            let zero: i32 = (XCFG[0] -% 0x11u8) as i32;
            let pos_n: i32 = 1_000_000i32 +% zero;
            let neg_n: i32 = -1_000_000i32 +% zero;
            let pos_d: i32 = 333i32 +% zero;
            let neg_d: i32 = -333i32 +% zero;
            OUT_X[9]  = if (neg_n / pos_d) == -3003i32 { 1u8 } else { 0u8 };
            OUT_X[10] = if (neg_n % pos_d) == -1i32    { 1u8 } else { 0u8 };
            OUT_X[11] = if (pos_n / neg_d) == -3003i32 { 1u8 } else { 0u8 };
            OUT_X[12] = if (pos_n % neg_d) == 1i32     { 1u8 } else { 0u8 };
            OUT_X[13] = if (neg_n / neg_d) == 3003i32  { 1u8 } else { 0u8 };
            OUT_X[14] = if (neg_n % neg_d) == -1i32    { 1u8 } else { 0u8 };
        }
    "#;

    for release in [false, true] {
        let (_out, sim) = compile_and_run_ch559(src, 500_000, release);
        let x = &sim.memory.xram[0x0100..0x010F];
        assert_eq!(x[0], 0x11, "XCFG[0] (release={release})");
        assert_eq!(x[1], 0x44, "XCFG[3] (release={release})");
        assert_eq!(x[2], 0xEF, "XVAL lo (release={release})");
        assert_eq!(x[3], 0xBE, "XVAL hi (release={release})");
        for (idx, &val) in x.iter().enumerate().take(15).skip(4) {
            assert_eq!(val, 1, "OUT_X[{idx}] failed (release={release})");
        }
    }
}

#[test]
fn ch559_e2e_issue44_call_indirect_and_multi_arg_extern() {
    let src = r#"
        target ch559 : mcs51 {
            space Data  : data  @ 0x08..0x7F;
            space IData : idata @ 0x80..0xFF;
            space XData : xdata @ 0x0000..0x17FF;
            stack IStack @ 0x80..0xFF;
        }

        type CombineFn = extern "asm" fn(a_in: u8 in a, p_in: u16 in dptr, k_in: u8 in r7) -> u16 in dptr;

        extern "asm" {
            fn combine_regs(a_in: u8 in a, p_in: u16 in dptr, k_in: u8 in r7) -> u16 in dptr;
            fn add_u32_ext(v: u32 in r2r3r4r5, inc_v: u8 in a) -> u32 in r2r3r4r5;
        }

        // Provide the asm targets via inline assembly in naked exported wrappers.
        #[export("_combine_regs")]
        #[naked]
        pub unsafe fn asm_combine_regs() {
            asm!(
                "add a, dpl",
                "mov dpl, a",
                "mov a, dph",
                "addc a, #0x00",
                "mov dph, a",
                "mov a, dpl",
                "add a, r7",
                "mov dpl, a",
                "mov a, dph",
                "addc a, #0x00",
                "mov dph, a",
                "ret"
            );
        }

        #[export("_add_u32_ext")]
        #[naked]
        pub unsafe fn asm_add_u32_ext() {
            asm!(
                "add a, r2",
                "mov r2, a",
                "mov a, r3",
                "addc a, #0x00",
                "mov r3, a",
                "mov a, r4",
                "addc a, #0x00",
                "mov r4, a",
                "mov a, r5",
                "addc a, #0x00",
                "mov r5, a",
                "ret"
            );
        }

        #[space(XData)] static mut XARGS_U8: [u8; 4] = [0x30, 0x05, 0x07, 0x00];
        #[space(XData)] static mut XARG_U16: u16 = 0x12F0u16;
        #[space(XData)] static mut XARG_U32: u32 = 0x0001_FFFEu32;
        #[space(XData)] static mut OUT_X: [u8; 8] @ 0x0100;

        pub fn main() {
            // 1. Direct multi-arg ExternCall: (0x30 + 0x12F0 + 0x05) = 0x1325
            let r1: u16 = unsafe { combine_regs(XARGS_U8[0], XARG_U16, XARGS_U8[1]) };
            OUT_X[0] = (r1 & 0xFFu16) as u8;
            OUT_X[1] = (r1 >> 8u16) as u8;

            // 2. Typed FnPtr CallIndirect to the same multi-arg routine: (0x07 + 0x12F0 + 0x05) = 0x12FC
            let fp: CombineFn = combine_regs;
            let r2: u16 = unsafe { fp(XARGS_U8[2], XARG_U16, XARGS_U8[1]) };
            OUT_X[2] = (r2 & 0xFFu16) as u8;
            OUT_X[3] = (r2 >> 8u16) as u8;

            // 3. Multi-arg ExternCall with u32 in r2r3r4r5 + u8 in a: 0x0001_FFFE + 5 = 0x0002_0003
            let r3: u32 = unsafe { add_u32_ext(XARG_U32, XARGS_U8[1]) };
            OUT_X[4] = if r3 == 0x0002_0003u32 { 1u8 } else { 0u8 };
        }
    "#;

    for release in [false, true] {
        let (_out, sim) = compile_and_run_ch559(src, 200_000, release);
        let x = &sim.memory.xram[0x0100..0x0105];
        assert_eq!(
            u16::from_le_bytes([x[0], x[1]]),
            0x1325,
            "direct extern call (release={release})"
        );
        assert_eq!(
            u16::from_le_bytes([x[2], x[3]]),
            0x12FC,
            "indirect fn ptr call (release={release})"
        );
        assert_eq!(x[4], 1, "u32 extern call (release={release})");
    }
}

#[test]
fn ch559_e2e_issue44_reentrant_recursion_and_isr_sharing() {
    let src = r#"
        target ch559 : mcs51 {
            space Data  : data  @ 0x08..0x7F;
            space IData : idata @ 0x80..0xFF;
            space XData : xdata @ 0x0000..0x17FF;
            stack IStack @ 0x80..0xFF;
            interrupt_controller Ch559Int {
                disable => asm!("clr EA");
                enable  => asm!("setb EA");
                source Timer0 @ irq(1);
            }
        }

        const TMOD: u8 = 0x89u8;
        const TL0: u8 = 0x8Au8;
        const TH0: u8 = 0x8Cu8;
        const TCON: u8 = 0x88u8;
        const IE: u8 = 0xA8u8;

        #[space(Data)]
        static mut ISR_VAL: u8 = 0u8;
        #[space(XData)]
        static mut OUT_X: [u8; 8] @ 0x0100;

        #[reentrant(max_depth = 8)]
        fn fib(n: u8) -> u16 {
            if n <= 1u8 {
                n as u16
            } else {
                fib(n -% 1u8) +% fib(n -% 2u8)
            }
        }

        #[reentrant(max_depth = 2)]
        fn shared_step(x: u8) -> u8 {
            let t: u8 = x *% 3u8;
            t +% 1u8
        }

        #[interrupt(Timer0, using(bank1))]
        fn on_timer0() {
            io_bit_out(TCON, 4u8, false);
            ISR_VAL = shared_step(9u8); // 28
        }

        pub fn main() {
            // 1. Double recursion via IStack reentrant frames
            let f6: u16 = fib(6u8); // 8
            let f7: u16 = fib(7u8); // 13
            OUT_X[0] = f6 as u8;
            OUT_X[1] = f7 as u8;

            // 2. Shared reentrant function between main and Timer0 ISR
            io_out(TMOD, 0x01u8);
            io_out(TH0, 0xFFu8);
            io_out(TL0, 0xD0u8);
            io_bit_out(IE, 1u8, true);
            io_bit_out(TCON, 4u8, true);
            io_bit_out(IE, 7u8, true);

            let mut acc: u8 = 0u8;
            let mut i: u8 = 0u8;
            while i < 10u8 {
                acc = shared_step(i);
                i = i +% 1u8;
            }
            io_bit_out(IE, 7u8, false);
            OUT_X[2] = acc;     // shared_step(9) = 28
            OUT_X[3] = ISR_VAL; // 28
        }
    "#;

    for release in [false, true] {
        let (_out, sim) = compile_and_run_ch559(src, 400_000, release);
        let x = &sim.memory.xram[0x0100..0x0104];
        assert_eq!(x[0], 8, "fib(6) (release={release})");
        assert_eq!(x[1], 13, "fib(7) (release={release})");
        assert_eq!(x[2], 28, "main shared_step(9) (release={release})");
        assert_eq!(x[3], 28, "ISR shared_step(9) (release={release})");
    }
}

#[test]
fn ch559_e2e_issue45_slot_coloring_imm_folding_and_native_bit_sfr_djnz() {
    let src = r#"
        target ch559 : mcs51 {
            space Data  : data  @ 0x08..0x7F;
            space IData : idata @ 0x80..0xFF;
            space XData : xdata @ 0x0000..0x17FF;
            stack IStack @ 0x80..0xFF;
        }

        const TL0: u8 = 0x8Au8;
        const TCON: u8 = 0x88u8;
        #[space(XData)]
        static mut OUT_X: [u8; 8] @ 0x0100;

        pub fn main() {
            // 1. Direct SFR immediate store + RMW (`orl`/`anl`/`xrl direct, #imm`)
            io_out(TL0, 0x10u8);
            io_out(TL0, io_in(TL0) | 0x05u8); // 0x15
            io_out(TL0, io_in(TL0) & 0xFEu8); // 0x14
            io_out(TL0, io_in(TL0) ^ 0x02u8); // 0x16
            OUT_X[0] = io_in(TL0);

            // 2. Direct Bit `setb`/`clr` + native `jb`/`jnb` branches
            io_bit_out(TCON, 4u8, true);
            let mut bres: u8 = 0u8;
            if io_bit_in(TCON, 4u8) {
                bres = bres | 1u8;
            }
            io_bit_out(TCON, 4u8, false);
            if !io_bit_in(TCON, 4u8) {
                bres = bres | 2u8;
            }
            OUT_X[1] = bres; // 3

            // 3. Countdown loop lowered to `djnz direct, label`
            let mut n: u8 = 10u8;
            let mut sum: u8 = 0u8;
            loop {
                sum = sum +% n;
                n = n -% 1u8;
                if n == 0u8 {
                    break;
                }
            }
            OUT_X[2] = sum; // 55

            // 4. Many sequential temporaries fit cleanly in Data via SSA liveness coloring
            let mut acc: u16 = 1u16;
            acc = (acc +% 3u16) ^ 0x0010u16;
            acc = (acc +% 5u16) & 0x00FFu16;
            acc = acc +% 7u16;
            OUT_X[3] = (acc & 0xFFu16) as u8; // ((4 ^ 16) + 5) & 0xFF + 7 = 20 + 5 + 7 = 32
        }
    "#;

    for release in [false, true] {
        let (out, sim) = compile_and_run_ch559(src, 200_000, release);
        let x = &sim.memory.xram[0x0100..0x0104];
        assert_eq!(x[0], 0x16, "SFR RMW P1 (release={release})");
        assert_eq!(x[1], 3, "Bit branch (release={release})");
        assert_eq!(x[2], 55, "djnz countdown sum (release={release})");
        assert_eq!(x[3], 32, "imm folded arithmetic (release={release})");

        // Verify native 8051 instruction selection
        assert!(
            out.asm_listing.contains("orl 0x8A, #0x05"),
            "expected `orl 0x8A, #0x05`:\n{}",
            out.asm_listing
        );
        assert!(
            out.asm_listing.contains("anl 0x8A, #0xFE"),
            "expected `anl 0x8A, #0xFE`:\n{}",
            out.asm_listing
        );
        assert!(
            out.asm_listing.contains("xrl 0x8A, #0x02"),
            "expected `xrl 0x8A, #0x02`:\n{}",
            out.asm_listing
        );
        assert!(
            out.asm_listing.contains("jnb 0x8C,") || out.asm_listing.contains("jb 0x8C,"),
            "expected `jb`/`jnb 0x8C`:\n{}",
            out.asm_listing
        );
        assert!(
            out.asm_listing.contains("djnz 0x"),
            "expected `djnz direct`:\n{}",
            out.asm_listing
        );
        // Function frame stays in IRAM Data, not overflowing to XData
        assert!(
            out.data_bytes > 0 && out.data_bytes < 48,
            "expected compact Data frame, got {} B",
            out.data_bytes
        );
    }
}

#[test]
fn ch559_e2e_issue46_lir_peephole_relaxation_dual_dptr_and_timing() {
    let src = r#"
        target ch559 : mcs51 {
            space Data  : data  @ 0x08..0x7F;
            space IData : idata @ 0x80..0xFF;
            space XData : xdata @ 0x0000..0x17FF;
            stack IStack @ 0x80..0xFF;
        }

        #[space(XData)] static mut SRC_X: [u8; 32] = [
            1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16,
            17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32
        ];
        #[space(XData)] static mut DST_X: [u8; 32] @ 0x0140;
        #[space(XData)] static mut OUT_X: [u8; 8] @ 0x0100;

        fn leaf_mix(a: u8, b: u8) -> u8 {
            (a +% b) ^ 0x5Au8
        }

        pub fn main() {
            // Bulk XData -> XData struct/array copy via CH559 dual-DPTR (`movx @dptr1++, a`)
            DST_X = SRC_X;
            OUT_X[0] = DST_X[0];
            OUT_X[1] = DST_X[15];
            OUT_X[2] = DST_X[31];
            OUT_X[3] = leaf_mix(DST_X[4], DST_X[9]); // (5 + 10) ^ 0x5A = 15 ^ 0x5A = 0x55
        }
    "#;

    let (dbg_out, dbg_sim) = compile_and_run_ch559(src, 200_000, false);
    let (rel_out, rel_sim) = compile_and_run_ch559(src, 200_000, true);

    for (label, sim) in [("debug", &dbg_sim), ("release", &rel_sim)] {
        let x = &sim.memory.xram[0x0100..0x0104];
        assert_eq!(x[0], 1, "{label} DST_X[0]");
        assert_eq!(x[1], 16, "{label} DST_X[15]");
        assert_eq!(x[2], 32, "{label} DST_X[31]");
        assert_eq!(x[3], 0x55, "{label} leaf_mix");
        for i in 0..32 {
            assert_eq!(
                sim.memory.xram[0x0140 + i],
                (i + 1) as u8,
                "{label} DST_X[{i}]"
            );
        }
    }

    // Dual-DPTR fast copy instruction emitted
    assert!(
        rel_out.asm_listing.contains("movx @dptr1++, a"),
        "expected CH559 dual-DPTR `movx @dptr1++, a`:\n{}",
        rel_out.asm_listing
    );
    // Release LIR peephole + branch/call relaxation shrinks ROM vs debug
    assert!(
        rel_out.resident_bin.len() < dbg_out.resident_bin.len(),
        "expected release ROM ({} B) < debug ROM ({} B)",
        rel_out.resident_bin.len(),
        dbg_out.resident_bin.len()
    );
    assert!(
        rel_out.asm_listing.contains("acall ") || rel_out.asm_listing.contains("sjmp "),
        "expected relaxed `acall`/`sjmp` in release:\n{}",
        rel_out.asm_listing
    );
    // 1T E8051 cycle and WCET estimation populated
    assert!(
        rel_out.fn_cycles.get("main").copied().unwrap_or(0) > 0,
        "expected non-zero 1T static cycles for main"
    );
    assert!(
        rel_out.fn_wcet_cycles.get("main").copied().unwrap_or(0) > 0,
        "expected non-zero 1T WCET cycles for acyclic main"
    );
}

#[test]
fn ch559_e2e_issue108_mir_policy_preserves_native_mul_div_and_compact_frames() {
    let cfg_mcs51 = aun_mcs51::codegen::mcs51_opt_config();
    let cfg_z80 = aun_ir::opt::OptConfig::z80();
    assert!(!cfg_mcs51.reduce_u8_pow2_mul_div);
    assert!(!cfg_mcs51.enable_osr_u8);
    assert_ne!(cfg_mcs51.inline_policy, cfg_z80.inline_policy);

    let src = r#"
        target ch559 : mcs51 {
            space Data  : data  @ 0x08..0x7F;
            space IData : idata @ 0x80..0xFF;
            space XData : xdata @ 0x0000..0x17FF;
            stack IStack @ 0x80..0xFF;
        }

        #[space(XData)] static mut IN_X: [u8; 4] = [19u8, 72u8, 4u8, 8u8];
        #[space(XData)] static mut OUT_X: [u8; 4] @ 0x0100;

        pub fn main() {
            // Power-of-two u8 mul/div must keep hardware `mul ab` / `div ab` on MCS-51 (#108).
            let a: u8 = IN_X[0];
            let b: u8 = IN_X[1];
            OUT_X[0] = a *% 4u8; // 76
            OUT_X[1] = b / 8u8;  // 9
            OUT_X[2] = b % 8u8;  // 0
        }
    "#;

    let (out, sim) = compile_and_run_ch559(src, 200_000, true);
    assert_eq!(sim.memory.xram[0x0100], 76);
    assert_eq!(sim.memory.xram[0x0101], 9);
    assert_eq!(sim.memory.xram[0x0102], 0);
    assert!(
        out.asm_listing.contains("mul ab"),
        "expected native `mul ab` preserved for u8 * 4:\n{}",
        out.asm_listing
    );
    assert!(
        out.asm_listing.contains("div ab"),
        "expected native `div ab` preserved for u8 / 8:\n{}",
        out.asm_listing
    );
    assert!(
        out.data_bytes < 32,
        "expected compact IRAM Data frame, got {} B",
        out.data_bytes
    );
}

#[test]
fn ch559_e2e_issue189_byte_stream_cursor_read_and_write() {
    let src = r#"
        target ch559 : mcs51 {
            space Data  : data  @ 0x08..0x7F;
            space IData : idata @ 0x80..0xFF;
            space XData : xdata @ 0x0000..0x17FF;
            stack IStack @ 0x80..0xFF;
        }

        const MML_STREAM: [u8; 8] = [0x11u8, 0x22u8, 0x99u8, 0xAAu8, 0x33u8, 0x44u8, 0x55u8, 0x66u8];
        #[space(XData)] static mut OUT_X: [u8; 8] @ 0x0100;

        pub fn main() {
            let mut r: Cursor = Cursor::new(&MML_STREAM);
            let mut w: CursorMut = CursorMut::new(&mut OUT_X);
            let p0: u8 = r.peek_u8(); // 0x11
            let b0: u8 = r.next_u8(); // 0x11
            let b1: u8 = r.next_u8(); // 0x22
            r.skip(2u8);              // skip 0x99, 0xAA
            let b2: u8 = r.next_u8(); // 0x33
            let b3: u8 = r.next_u8(); // 0x44
            w.write_u8(p0);
            w.write_u8(b0);
            w.write_u8(b1);
            w.write_u8(b2);
            w.write_u8(b3);
            w.write_u8(r.remaining() as u8); // 2
            w.write_u8(if r.is_empty() { 1u8 } else { 0u8 }); // 0
            r.skip(2u16);
            w.write_u8(if r.is_empty() { 1u8 } else { 0u8 }); // 1
        }
    "#;

    for release in [false, true] {
        let (_out, sim) = compile_and_run_ch559(src, 200_000, release);
        let x = &sim.memory.xram[0x0100..0x0108];
        assert_eq!(
            x,
            &[0x11, 0x11, 0x22, 0x33, 0x44, 2, 0, 1],
            "Cursor/CursorMut decode mismatch (release={release})"
        );
    }
}

#[test]
fn ch559_e2e_issue212_dead_function_elimination() {
    let src = r#"
        target ch559 : mcs51 {
            space Data  : data  @ 0x08..0x7F;
            space IData : idata @ 0x80..0xFF;
            space XData : xdata @ 0x0000..0x17FF;
            stack IStack @ 0x80..0xFF;
        }

        #[space(XData)] static mut OUT_X: [u8; 4] @ 0x0100;

        // Dead pub fn that pulls in __aun_udiv16 if not eliminated.
        pub fn unused_div_helper(a: u16, b: u16) -> u16 {
            a / b
        }

        // Specialized pub fn: only the specialized clone is called.
        #[specialize(mode)]
        pub fn compute_mode(mode: u8, x: u8) -> u8 {
            if mode == 0u8 {
                x +% 10u8
            } else if mode == 1u8 {
                x +% 20u8
            } else {
                x +% 30u8
            }
        }

        // Tiny private helper that gets inlined into main; must not leave an empty label.
        fn tiny_add(x: u8) -> u8 {
            x +% 1u8
        }

        pub fn main() {
            OUT_X[0] = compute_mode(0u8, 5u8);
            OUT_X[1] = tiny_add(41u8);
        }
    "#;

    let (out, sim) = compile_and_run_ch559(src, 50_000, true);
    assert_eq!(sim.memory.xram[0x0100], 15);
    assert_eq!(sim.memory.xram[0x0101], 42);
    assert!(
        !out.asm_listing.contains("__fn_unused_div_helper"),
        "expected unreachable pub fn eliminated:\n{}",
        out.asm_listing
    );
    assert!(
        !out.asm_listing.contains("__aun_udiv16"),
        "expected runtime helper referenced only by dead fn eliminated:\n{}",
        out.asm_listing
    );
    assert!(
        !out.asm_listing.contains("__fn_compute_mode:"),
        "expected unspecialized original eliminated when all calls are specialized:\n{}",
        out.asm_listing
    );
    assert!(
        !out.asm_listing.contains("__fn_tiny_add:"),
        "expected fully-inlined private fn not to leave an empty label:\n{}",
        out.asm_listing
    );
}

#[test]
fn ch559_e2e_issue213_direct_sfr_and_data_statics() {
    let src = r#"
        target ch559 : mcs51 {
            space Data  : data  @ 0x08..0x7F;
            space IData : idata @ 0x80..0xFF;
            space XData : xdata @ 0x0000..0x17FF;
            stack IStack @ 0x80..0xFF;
        }

        const P1: u8 = 0x90u8;
        const SAFE_MOD: u8 = 0xA1u8;
        #[space(Data)]
        static mut COUNTER: u16 @ 0x10;
        #[space(Data)]
        static mut FLAGS: u8 @ 0x12;
        #[space(XData)]
        static mut OUT_X: [u8; 4] @ 0x0100;

        fn touch_sfr_and_data() {
            io_out(SAFE_MOD, 0x55u8);
            io_out(SAFE_MOD, 0xAAu8);
            io_out(P1, io_in(P1) & 0xDFu8);
            COUNTER = COUNTER +% 1u16;
            FLAGS = FLAGS | 0x04u8;
        }

        pub fn main() {
            COUNTER = 0x00FFu16;
            FLAGS = 0x01u8;
            touch_sfr_and_data();
            OUT_X[0] = (COUNTER & 0xFFu16) as u8;
            OUT_X[1] = (COUNTER >> 8u16) as u8;
            OUT_X[2] = FLAGS;
        }
    "#;

    let (out, sim) = compile_and_run_ch559(src, 50_000, true);
    assert_eq!(sim.memory.xram[0x0100], 0x00);
    assert_eq!(sim.memory.xram[0x0101], 0x01);
    assert_eq!(sim.memory.xram[0x0102], 0x05);

    let body = &out.asm_listing;
    assert!(
        !body.contains("#0xA1") && !body.contains("#0x90"),
        "expected no dead GlobalAddr IRAM stores for SFRs:\n{body}"
    );
    assert!(
        !body.contains("@r0"),
        "expected direct addressing (no @r0 indirection) for Data statics:\n{body}"
    );
    assert!(
        body.contains("inc 0x10") && body.contains("inc 0x11"),
        "expected 16-bit Data static increment via direct `inc`:\n{body}"
    );
    assert!(
        body.contains("orl 0x12, #0x04"),
        "expected 8-bit Data static RMW via direct `orl`:\n{body}"
    );
}

#[test]
fn ch559_e2e_issue211_slice_indexing_direct_dptr() {
    let src = r#"
        target ch559 : mcs51 {
            space Data  : data  @ 0x08..0x7F;
            space IData : idata @ 0x80..0xFF;
            space XData : xdata @ 0x0000..0x17FF;
            stack IStack @ 0x80..0xFF;
        }

        const SBOX: [u8; 16] = [
            0x63u8, 0x7Cu8, 0x77u8, 0x7Bu8, 0xF2u8, 0x6Bu8, 0x6Fu8, 0xC5u8,
            0x30u8, 0x01u8, 0x67u8, 0x2Bu8, 0xFEu8, 0xD7u8, 0xABu8, 0x76u8,
        ];
        #[space(XData)] static mut STATE: [u8; 16] @ 0x0100;

        #[export("shift_and_sub")]
        pub fn shift_and_sub(s: &mut [u8]) {
            let t: u8 = s[1];
            s[1] = s[5];
            s[5] = s[9];
            s[9] = s[13];
            s[13] = t;
            let mut i: u8 = 0u8;
            while i < 16u8 {
                let b: u8 = s[i];
                s[i] = SBOX[b & 0x0Fu8];
                i = i +% 1u8;
            }
        }

        pub fn main() {
            let mut i: u8 = 0u8;
            while i < 16u8 {
                STATE[i] = i;
                i = i +% 1u8;
            }
            shift_and_sub(&mut STATE);
        }
    "#;

    let expected: [u8; 16] = [
        0x63, 0x6B, 0x77, 0x7B, 0xF2, 0x01, 0x6F, 0xC5, 0x30, 0xD7, 0x67, 0x2B, 0xFE, 0x7C, 0xAB,
        0x76,
    ];
    for release in [false, true] {
        let (out, sim) = compile_and_run_ch559(src, 100_000, release);
        assert_eq!(
            &sim.memory.xram[0x0100..0x0110],
            &expected,
            "shift_and_sub mismatch (release={release})"
        );
        if release {
            let fn_start = out
                .asm_listing
                .find("shift_and_sub:")
                .expect("shift_and_sub label should exist");
            let fn_asm = &out.asm_listing[fn_start..];
            let fn_end = fn_asm
                .find("\nmain:")
                .or_else(|| fn_asm.find("\n__g_"))
                .unwrap_or(fn_asm.len());
            let body = &fn_asm[..fn_end];
            assert!(
                !body.contains("@r0"),
                "expected no @r0 fat-pointer indirection in shift_and_sub:\n{body}"
            );
            assert!(
                body.contains("movc a, @a+dptr"),
                "expected direct ROM table lookup `movc a, @a+dptr`:\n{body}"
            );
        }
    }
}

#[test]
fn ch559_e2e_issue214_fused_cjne_branch() {
    let src = r#"
        target ch559 : mcs51 {
            space Data  : data  @ 0x08..0x7F;
            space IData : idata @ 0x80..0xFF;
            space XData : xdata @ 0x0000..0x17FF;
            stack IStack @ 0x80..0xFF;
        }

        #[space(XData)] static mut OUT_X: [u8; 4] @ 0x0100;

        #[export("classify_level")]
        pub fn classify_level(v: u8, cmp: u8) -> u8 {
            if v == 1u8 {
                10u8
            } else if v == 2u8 {
                20u8
            } else if v == cmp {
                30u8
            } else if v != 0u8 {
                40u8
            } else {
                50u8
            }
        }

        pub fn main() {
            OUT_X[0] = classify_level(1u8, 9u8);
            OUT_X[1] = classify_level(2u8, 9u8);
            OUT_X[2] = classify_level(7u8, 7u8);
            OUT_X[3] = classify_level(0u8, 9u8);
        }
    "#;

    for release in [false, true] {
        let (out, sim) = compile_and_run_ch559(src, 50_000, release);
        assert_eq!(
            &sim.memory.xram[0x0100..0x0104],
            &[10, 20, 30, 50],
            "classify_level mismatch (release={release})"
        );
        if release {
            let fn_start = out
                .asm_listing
                .find("classify_level:")
                .expect("classify_level label should exist");
            let fn_asm = &out.asm_listing[fn_start..];
            let fn_end = fn_asm.find("\nmain:").unwrap_or(fn_asm.len());
            let body = &fn_asm[..fn_end];
            assert!(
                !body.contains("__eq_ne_") && !body.contains("__eq_d_"),
                "expected no materialized bool comparison labels:\n{body}"
            );
            assert!(
                body.contains("cjne a, #0x01,") && body.contains("cjne a, #0x02,"),
                "expected direct fused `cjne` branches:\n{body}"
            );
        }
    }
}

#[test]
fn ch559_e2e_issue215_isr_omits_unused_reg_saves() {
    let src = r#"
        target ch559 : mcs51 {
            space Data  : data  @ 0x08..0x7F;
            space IData : idata @ 0x80..0xFF;
            space XData : xdata @ 0x0000..0x17FF;
            stack IStack @ 0x80..0xFF;

            interrupt_controller Ch559Int {
                disable => asm!("clr EA");
                enable  => asm!("setb EA");
                source Timer0 @ irq(1);
            }
        }

        const TMOD: u8 = 0x89u8;
        const TL0: u8 = 0x8Au8;
        const TH0: u8 = 0x8Cu8;
        const TCON: u8 = 0x88u8;
        const IE: u8 = 0xA8u8;

        #[space(Data)]
        volatile static mut TICKS: u16 @ 0x10;
        #[space(XData)]
        static mut OUT_X: [u8; 4] @ 0x0100;

        #[interrupt(Timer0, using(bank1))]
        fn timer0_isr() {
            TICKS = TICKS +% 1u16;
        }

        pub fn main() {
            TICKS = 0u16;
            io_out(TMOD, 0x02u8);
            io_out(TH0, 0xF0u8);
            io_out(TL0, 0xF0u8);
            io_bit_out(IE, 1u8, true);
            io_bit_out(IE, 7u8, true);
            io_bit_out(TCON, 4u8, true);

            while TICKS < 5u16 {}

            io_bit_out(TCON, 4u8, false);
            io_bit_out(IE, 7u8, false);
            OUT_X[0] = (TICKS & 0xFFu16) as u8;
            OUT_X[1] = (TICKS >> 8u16) as u8;
        }
    "#;

    let (out, sim) = compile_and_run_ch559(src, 100_000, true);
    assert!(
        sim.memory.xram[0x0100] >= 5,
        "expected timer0_isr to increment TICKS at least 5 times, got {}",
        sim.memory.xram[0x0100]
    );
    let fn_start = out
        .asm_listing
        .find("__fn_timer0_isr:")
        .expect("timer0_isr label should exist");
    let fn_asm = &out.asm_listing[fn_start..];
    let fn_end = fn_asm
        .find("\nmain:")
        .or_else(|| fn_asm.find("\n__fn_"))
        .unwrap_or(fn_asm.len());
    let body = &fn_asm[..fn_end];
    assert!(
        !body.contains("push b") && !body.contains("pop b"),
        "expected unused `b` save/restore omitted in timer0_isr:\n{body}"
    );
    assert!(
        !body.contains("push dpl")
            && !body.contains("push dph")
            && !body.contains("pop dpl")
            && !body.contains("pop dph"),
        "expected unused `dpl`/`dph` save/restore omitted in timer0_isr:\n{body}"
    );
    assert!(
        body.contains("push psw") && body.contains("pop psw"),
        "expected `psw` save/restore preserved in timer0_isr:\n{body}"
    );
}

#[test]
fn ch559_e2e_issue216_match_or_pattern_const_idents() {
    let src = r#"
        target ch559 : mcs51 {
            space Data  : data  @ 0x08..0x7F;
            space IData : idata @ 0x80..0xFF;
            space XData : xdata @ 0x0000..0x17FF;
            stack IStack @ 0x80..0xFF;
        }

        const USB_CLEAR_FEATURE: u8 = 0x01u8;
        const USB_SET_FEATURE: u8   = 0x03u8;
        const USB_SET_ADDRESS: u8   = 0x05u8;

        enum Kind : u8 { A = 0, B = 1, C = 2 }

        #[space(XData)] static mut OUT_X: [u8; 6] @ 0x0100;

        #[export("handle_req")]
        pub fn handle_req(req: u8) -> u8 {
            match req {
                USB_CLEAR_FEATURE | USB_SET_FEATURE | USB_SET_ADDRESS => 1u8,
                _ => 0u8,
            }
        }

        pub fn classify_kind(k: Kind) -> u8 {
            match k {
                Kind::A | Kind::C => 10u8,
                Kind::B => 20u8,
            }
        }

        pub fn main() {
            OUT_X[0] = handle_req(0x01u8); // 1
            OUT_X[1] = handle_req(0x03u8); // 1
            OUT_X[2] = handle_req(0x05u8); // 1
            OUT_X[3] = handle_req(0x07u8); // 0 (must NOT match bitwise OR 0x01|0x03|0x05)
            OUT_X[4] = classify_kind(Kind::C); // 10
            OUT_X[5] = classify_kind(Kind::B); // 20
        }
    "#;

    for release in [false, true] {
        let (_out, sim) = compile_and_run_ch559(src, 50_000, release);
        assert_eq!(
            &sim.memory.xram[0x0100..0x0106],
            &[1, 1, 1, 0, 10, 20],
            "match OR-pattern mismatch (release={release})"
        );
    }
}

#[test]
fn ch559_e2e_issue217_multi_xdata_spaces_and_fixed_mmio() {
    // Case 1: Dedicated XMmio : xdata space alongside general XData : xdata space.
    let src_multi = r#"
        target ch559 : mcs51 {
            space Data  : data  @ 0x08..0x7F;
            space IData : idata @ 0x80..0xFF;
            space XData : xdata @ 0x0000..0x17FF;
            space XMmio : xdata @ 0x2440..0x24FF;
            stack IStack @ 0x80..0xFF;
        }

        // Larger than XMmio (192 B), so this overflows if XMmio overwrote XData's range.
        #[space(XData)] static mut BIG_BUF: [u8; 256];
        #[space(XMmio)] volatile static mut UEP4_1_MOD: u8 @ 0x2446;

        pub fn main() {
            BIG_BUF[0] = 0x5Au8;
            BIG_BUF[255] = 0xA5u8;
            UEP4_1_MOD = 0x40u8;
        }
    "#;

    let (out1, _sim1) = compile_and_run_ch559(src_multi, 50_000, true);
    assert!(
        out1.xdata_bytes >= 256 && out1.xdata_bytes < 512,
        "expected xdata_bytes to reflect ~256 B RAM (not inflated by XMmio @ 0x2446), got {}",
        out1.xdata_bytes
    );

    // Case 2: Fixed volatile MMIO inside an expanded XData space must not inflate xdata_bytes.
    let src_expanded = r#"
        target ch559 : mcs51 {
            space Data  : data  @ 0x08..0x7F;
            space IData : idata @ 0x80..0xFF;
            space XData : xdata @ 0x0000..0x24FF;
            stack IStack @ 0x80..0xFF;
        }

        #[space(XData)] static mut SMALL_BUF: [u8; 32];
        #[space(XData)] volatile static mut UEP4_1_MOD: u8 @ 0x2446;

        pub fn main() {
            SMALL_BUF[0] = 0x11u8;
            UEP4_1_MOD = 0x40u8;
        }
    "#;

    let (out2, _sim2) = compile_and_run_ch559(src_expanded, 50_000, true);
    assert!(
        out2.xdata_bytes >= 32 && out2.xdata_bytes < 128,
        "expected fixed volatile MMIO @ 0x2446 not to inflate xdata_bytes, got {}",
        out2.xdata_bytes
    );
}

#[test]
fn ch559_e2e_issue218_reentrant_inline_always_and_empty_frame() {
    let src = r#"
        target ch559 : mcs51 {
            space Data  : data  @ 0x08..0x7F;
            space IData : idata @ 0x80..0xFF;
            space XData : xdata @ 0x0000..0x17FF;
            stack IStack @ 0x80..0xFF;

            interrupt_controller Ch559Int {
                disable => asm!("clr EA");
                enable  => asm!("setb EA");
                source Timer0 @ irq(1);
            }
        }

        const P1_DIR: u8 = 0xBAu8;

        #[reentrant]
        #[inline(always)]
        fn sda_dir_in() {
            io_out(P1_DIR, io_in(P1_DIR) & 0xFEu8);
        }

        #[reentrant]
        #[inline(never)]
        fn scl_dir_in() {
            io_out(P1_DIR, io_in(P1_DIR) & 0xFBu8);
        }

        #[interrupt(Timer0, using(bank1))]
        fn t0_isr() {
            sda_dir_in();
            scl_dir_in();
        }

        pub fn main() {
            io_out(P1_DIR, 0xFFu8);
            sda_dir_in();
            scl_dir_in();
        }
    "#;

    let (out, _sim) = compile_and_run_ch559(src, 50_000, true);
    assert!(
        !out.asm_listing.contains("__fn_sda_dir_in:"),
        "expected #[reentrant] #[inline(always)] helper to be inlined and DCE'd:\n{}",
        out.asm_listing
    );
    assert!(
        out.asm_listing.contains("__fn_scl_dir_in:"),
        "expected #[reentrant] #[inline(never)] helper to remain out-of-line:\n{}",
        out.asm_listing
    );
    assert!(
        !out.asm_listing.contains("__reent_sd_") && !out.asm_listing.contains("__reent_rd_"),
        "expected empty reentrant frame save/restore loops omitted:\n{}",
        out.asm_listing
    );
}

#[test]
fn ch559_e2e_issue219_dense_u8_match_jump_table() {
    let src = r#"
        target ch559 : mcs51 {
            space Data  : data  @ 0x08..0x7F;
            space IData : idata @ 0x80..0xFF;
            space XData : xdata @ 0x0000..0x17FF;
            stack IStack @ 0x80..0xFF;
        }

        #[space(XData)] static mut OUT_X: [u8; 18] @ 0x0100;

        #[export("dispatch_phase")]
        pub fn dispatch_phase(p: u8) -> u8 {
            match p {
                0u8 => 0x10u8,
                1u8 => 0x21u8,
                2u8 => 0x32u8,
                3u8 => 0x43u8,
                4u8 => 0x54u8,
                5u8 => 0x65u8,
                6u8 => 0x76u8,
                7u8 => 0x87u8,
                8u8 => 0x98u8,
                9u8 => 0xA9u8,
                10u8 => 0xBAu8,
                11u8 => 0xCBu8,
                12u8 => 0xDCu8,
                13u8 => 0xEDu8,
                14u8 => 0xFEu8,
                15u8 => 0x0Fu8,
                _ => 0xFFu8,
            }
        }

        pub fn main() {
            let mut i: u8 = 0u8;
            while i < 18u8 {
                OUT_X[i] = dispatch_phase(i);
                i = i +% 1u8;
            }
        }
    "#;

    let expected: [u8; 18] = [
        0x10, 0x21, 0x32, 0x43, 0x54, 0x65, 0x76, 0x87, 0x98, 0xA9, 0xBA, 0xCB, 0xDC, 0xED, 0xFE,
        0x0F, 0xFF, 0xFF,
    ];
    for release in [false, true] {
        let (out, sim) = compile_and_run_ch559(src, 100_000, release);
        assert_eq!(
            &sim.memory.xram[0x0100..0x0112],
            &expected,
            "dense u8 jump table dispatch mismatch (release={release})"
        );
        if release {
            assert!(
                out.asm_listing.contains("jmp @a+dptr"),
                "expected O(1) `jmp @a+dptr` jump table in dispatch_phase:\n{}",
                out.asm_listing
            );
        }
    }
}

#[test]
fn ch559_e2e_issue221_spilled_xdata_slice_codegen_compact() {
    let src = r#"
        target ch559 : mcs51 {
            space Data  : data  @ 0x08..0x7F;
            space IData : idata @ 0x80..0xFF;
            space XData : xdata @ 0x0000..0x17FF;
            stack IStack @ 0x80..0xFF;
        }

        // Fill Data IRAM so helper frames spill completely into XData.
        #[space(Data)] static mut IRAM_FILL: [u8; 118];
        #[space(XData)] static mut BUF: [u8; 8] @ 0x0100;
        #[space(XData)] static mut OUT_X: [u8; 4] @ 0x0110;

        #[export("read_u16_le")]
        pub fn read_u16_le(buf: &[u8], off: u8) -> u16 {
            (buf[off] as u16) | ((buf[off +% 1u8] as u16) << 8u16)
        }

        #[export("write_u16_le")]
        pub fn write_u16_le(buf: &mut [u8], off: u8, val: u16) {
            buf[off] = (val & 0xFFu16) as u8;
            buf[off +% 1u8] = (val >> 8u16) as u8;
        }

        pub fn main() {
            IRAM_FILL[0] = 1u8;
            write_u16_le(&mut BUF, 2u8, 0xBEEFu16);
            let v: u16 = read_u16_le(&BUF, 2u8);
            OUT_X[0] = (v & 0xFFu16) as u8;
            OUT_X[1] = (v >> 8u16) as u8;
            OUT_X[2] = BUF[2];
            OUT_X[3] = BUF[3];
        }
    "#;

    for release in [false, true] {
        let (out, sim) = compile_and_run_ch559(src, 100_000, release);
        assert_eq!(
            &sim.memory.xram[0x0110..0x0114],
            &[0xEF, 0xBE, 0xEF, 0xBE],
            "spilled XData read_u16_le/write_u16_le mismatch (release={release})"
        );
        if release {
            let r_addr = out.symbols["read_u16_le"];
            let w_addr = out.symbols["write_u16_le"];
            let next_after = |a: u16| -> u16 {
                out.symbols
                    .iter()
                    .filter(|(k, v)| **v > a && !k.contains("_bb") && !k.starts_with("__"))
                    .map(|(_, v)| *v)
                    .min()
                    .unwrap_or(out.resident_bin.len() as u16)
            };
            let r_sz = next_after(r_addr).saturating_sub(r_addr);
            let w_sz = next_after(w_addr).saturating_sub(w_addr);
            assert!(
                r_sz < 170,
                "expected compact spilled read_u16_le (< 170 B, was 348 B), got {r_sz} B:\n{}",
                out.asm_listing
            );
            assert!(
                w_sz < 170,
                "expected compact spilled write_u16_le (< 170 B, was 330 B), got {w_sz} B:\n{}",
                out.asm_listing
            );
        }
    }
}

#[test]
fn ch559_e2e_issue222_spare_idata_spill_and_leaf_first_priority() {
    let src = r#"
        target ch559 : mcs51 {
            space Data  : data  @ 0x08..0x7F;
            space IData : idata @ 0x80..0xFF;
            space XData : xdata @ 0x0000..0x17FF;
            stack IStack @ 0x80..0xFF;
        }

        #[space(Data)] static mut IRAM_FILL: [u8; 118];
        #[space(XData)] static mut OUT_X: [u8; 4] @ 0x0100;

        #[export("leaf_sum")]
        pub fn leaf_sum(a: u8, b: u8, c: u8) -> u8 {
            let t: u8 = a +% b;
            t +% c
        }

        pub fn main() {
            IRAM_FILL[0] = 5u8;
            let x: u8 = IRAM_FILL[0];
            let y: u8 = leaf_sum(x, 10u8, 27u8);
            OUT_X[0] = y;
        }
    "#;

    for release in [false, true] {
        let (out, sim) = compile_and_run_ch559(src, 50_000, release);
        assert_eq!(
            sim.memory.xram[0x0100], 42,
            "IDATA-spilled frame execution mismatch (release={release})"
        );
        if release {
            assert!(
                out.sp_init >= 0x80,
                "expected call-graph overflow to utilize spare IDATA (>= 0x80), got SP=0x{:02X}",
                out.sp_init
            );
            assert!(
                out.xdata_bytes <= 0x0104,
                "expected no XData frame spill while spare IDATA is available, got xdata_bytes={}",
                out.xdata_bytes
            );
        }
    }
}

#[test]
fn ch559_e2e_issue224_fused_lt_ge_and_idata_eq_branch() {
    let src = r#"
        target ch559 : mcs51 {
            space Data  : data  @ 0x08..0x7F;
            space IData : idata @ 0x80..0xFF;
            space XData : xdata @ 0x0000..0x17FF;
            stack IStack @ 0x80..0xFF;
        }

        #[space(Data)] static mut IRAM_FILL: [u8; 118];
        #[space(XData)] static mut OUT_X: [u8; 6] @ 0x0100;

        #[export("check_bounds")]
        pub fn check_bounds(a: u8, b: u8) -> u8 {
            if a == b {
                1u8
            } else if a < 5u8 {
                2u8
            } else if a >= b {
                3u8
            } else {
                4u8
            }
        }

        pub fn main() {
            IRAM_FILL[0] = 0u8;
            OUT_X[0] = check_bounds(7u8, 7u8); // 1 (eq)
            OUT_X[1] = check_bounds(3u8, 9u8); // 2 (lt 5)
            OUT_X[2] = check_bounds(9u8, 6u8); // 3 (ge)
            OUT_X[3] = check_bounds(6u8, 9u8); // 4 (else)
            OUT_X[4] = check_bounds(5u8, 9u8); // 4 (5 is not < 5, and 5 < 9)
            OUT_X[5] = check_bounds(0u8, 1u8); // 2 (0 < 5)
        }
    "#;

    for release in [false, true] {
        let (out, sim) = compile_and_run_ch559(src, 50_000, release);
        assert_eq!(
            &sim.memory.xram[0x0100..0x0106],
            &[1, 2, 3, 4, 4, 2],
            "fused Lt/Ge/IData Eq branch mismatch (release={release})"
        );
        if release {
            let fn_start = out
                .asm_listing
                .find("check_bounds:")
                .expect("check_bounds label should exist");
            let fn_asm = &out.asm_listing[fn_start..];
            let fn_end = fn_asm.find("\nmain:").unwrap_or(fn_asm.len());
            let body = &fn_asm[..fn_end];
            assert!(
                !body.contains("rlc a") && !body.contains("__eq_t_"),
                "expected no bool materialization in check_bounds:\n{body}"
            );
            assert!(
                body.contains("jc ") || body.contains("jnc "),
                "expected direct jc/jnc branch in check_bounds:\n{body}"
            );
        }
    }
}

#[test]
fn ch559_e2e_issue225_pow2_stride_shift_no_mul16() {
    let src = r#"
        target ch559 : mcs51 {
            space Data  : data  @ 0x08..0x7F;
            space IData : idata @ 0x80..0xFF;
            space XData : xdata @ 0x0000..0x17FF;
            stack IStack @ 0x80..0xFF;
        }

        struct Attr {
            a: u16,
            b: u16,
            c: u32,
        }

        #[space(XData)] static mut WORDS: [u16; 8] @ 0x0100;
        #[space(XData)] static mut ATTRS: [Attr; 4] @ 0x0120;
        #[space(XData)] static mut OUT_X: [u8; 4] @ 0x0160;

        #[export("sum_strides")]
        pub fn sum_strides(i: u8) -> u16 {
            WORDS[i] +% ATTRS[i & 3u8].a
        }

        pub fn main() {
            let mut i: u8 = 0u8;
            while i < 8u8 {
                WORDS[i] = (i as u16) *% 10u16;
                i = i +% 1u8;
            }
            let mut j: u8 = 0u8;
            while j < 4u8 {
                ATTRS[j].a = (j as u16) +% 100u16;
                j = j +% 1u8;
            }
            let s: u16 = sum_strides(3u8); // 30 + 103 = 133 (0x0085)
            OUT_X[0] = (s & 0xFFu16) as u8;
            OUT_X[1] = (s >> 8u16) as u8;
        }
    "#;

    let (out, sim) = compile_and_run_ch559(src, 100_000, true);
    assert_eq!(sim.memory.xram[0x0160], 133);
    assert_eq!(sim.memory.xram[0x0161], 0);
    // sum_strides only indexes 2-byte and 8-byte elements — must not call __aun_mul16.
    let fn_start = out.asm_listing.find("sum_strides:").unwrap();
    let fn_asm = &out.asm_listing[fn_start..];
    let fn_end = fn_asm.find("\nmain:").unwrap_or(fn_asm.len());
    let body = &fn_asm[..fn_end];
    assert!(
        !body.contains("__aun_mul16"),
        "expected power-of-2 stride indexing without __aun_mul16:\n{body}"
    );
}

#[test]
fn ch559_e2e_issue226_shared_isr_epilogue() {
    let src = r#"
        target ch559 : mcs51 {
            space Data  : data  @ 0x08..0x7F;
            space IData : idata @ 0x80..0xFF;
            space XData : xdata @ 0x0000..0x17FF;
            stack IStack @ 0x80..0xFF;

            interrupt_controller Ch559Int {
                disable => asm!("clr EA");
                enable  => asm!("setb EA");
                source Timer0 @ irq(1);
            }
        }

        const TMOD: u8 = 0x89u8;
        const TL0: u8 = 0x8Au8;
        const TH0: u8 = 0x8Cu8;
        const TCON: u8 = 0x88u8;
        const IE: u8 = 0xA8u8;
        #[space(Data)]
        volatile static mut STATE: u8 @ 0x10;
        #[space(Data)]
        volatile static mut ACC_OUT: u8 @ 0x11;
        #[space(XData)]
        static mut OUT_X: [u8; 2] @ 0x0100;

        #[interrupt(Timer0, using(bank1))]
        fn t0_multi_ret_isr() {
            let s: u8 = STATE;
            STATE = s +% 1u8;
            if s == 0u8 {
                ACC_OUT = ACC_OUT +% 1u8;
                return;
            }
            if s == 1u8 {
                ACC_OUT = ACC_OUT +% 2u8;
                return;
            }
            if s == 2u8 {
                ACC_OUT = ACC_OUT +% 4u8;
                return;
            }
            ACC_OUT = ACC_OUT +% 8u8;
        }

        pub fn main() {
            STATE = 0u8;
            ACC_OUT = 0u8;
            io_out(TMOD, 0x02u8);
            io_out(TH0, 0xF0u8);
            io_out(TL0, 0xF0u8);
            io_bit_out(IE, 1u8, true);
            io_bit_out(IE, 7u8, true);
            io_bit_out(TCON, 4u8, true);
            while STATE < 4u8 {}
            io_bit_out(TCON, 4u8, false);
            io_bit_out(IE, 7u8, false);
            OUT_X[0] = ACC_OUT;
        }
    "#;

    let (out, sim) = compile_and_run_ch559(src, 100_000, true);
    assert!(
        sim.memory.xram[0x0100] >= 15,
        "expected >= 15 (1+2+4+8), got {}",
        sim.memory.xram[0x0100]
    );
    let reti_count = out.asm_listing.matches("    reti\n").count();
    assert_eq!(
        reti_count, 1,
        "expected single shared ISR epilogue (1 reti), got {reti_count}:\n{}",
        out.asm_listing
    );
}

#[test]
fn ch559_e2e_issue227_outlined_queue_push_pop() {
    let src = r#"
        target ch559 : mcs51 {
            space Data  : data  @ 0x08..0x7F;
            space IData : idata @ 0x80..0xFF;
            space XData : xdata @ 0x0000..0x17FF;
            stack IStack @ 0x80..0xFF;
        }

        #[space(XData)] static mut Q_X: Queue<u16, 4> @ 0x0080;
        #[space(Data)] static mut Q_D: Queue<u8, 4>;
        #[space(XData)] static mut OUT_X: [u8; 16] @ 0x0100;

        pub fn main() {
            // Multiple XData Queue<u16, 4>::push sites (capacity 4 -> max 3 items).
            let ok0: bool = Q_X.push(0x1122u16);
            let ok1: bool = Q_X.push(0x3344u16);
            let ok2: bool = Q_X.push(0x5566u16);
            let full: bool = Q_X.push(0x7788u16);

            let mut v0: u16 = 0u16;
            let mut v1: u16 = 0u16;
            let mut v2: u16 = 0u16;
            let mut v3: u16 = 0u16;
            let p0: bool = Q_X.pop(&mut v0);
            let p1: bool = Q_X.pop(&mut v1);
            // Push again to exercise wrap-around.
            let ok3: bool = Q_X.push(0x99AAu16);
            let p2: bool = Q_X.pop(&mut v2);
            let p3: bool = Q_X.pop(&mut v3);
            let mut v_emp: u16 = 0u16;
            let emp: bool = Q_X.pop(&mut v_emp);

            // Multiple Data Queue<u8, 4>::push sites.
            let d0: bool = Q_D.push(0xA1u8);
            let d1: bool = Q_D.push(0xB2u8);
            let d2: bool = Q_D.push(0xC3u8);
            let dfull: bool = Q_D.push(0xD4u8);

            OUT_X[0] = (ok0 as u8) | ((ok1 as u8) << 1u8) | ((ok2 as u8) << 2u8) | ((full as u8) << 3u8);
            OUT_X[1] = (p0 as u8) | ((p1 as u8) << 1u8) | ((p2 as u8) << 2u8) | ((p3 as u8) << 3u8) | ((emp as u8) << 4u8) | ((ok3 as u8) << 5u8);
            OUT_X[2] = (v0 & 0xFFu16) as u8;
            OUT_X[3] = (v0 >> 8u16) as u8;
            OUT_X[4] = (v1 & 0xFFu16) as u8;
            OUT_X[5] = (v1 >> 8u16) as u8;
            OUT_X[6] = (v2 & 0xFFu16) as u8;
            OUT_X[7] = (v2 >> 8u16) as u8;
            OUT_X[8] = (v3 & 0xFFu16) as u8;
            OUT_X[9] = (v3 >> 8u16) as u8;
            OUT_X[10] = (d0 as u8) | ((d1 as u8) << 1u8) | ((d2 as u8) << 2u8) | ((dfull as u8) << 3u8);
        }
    "#;

    for release in [false, true] {
        let (out, sim) = compile_and_run_ch559(src, 100_000, release);
        assert_eq!(
            &sim.memory.xram[0x0100..0x010B],
            &[
                0b0111,    // ok0=1, ok1=1, ok2=1, full=0
                0b10_1111, // p0..p3=1, emp=0, ok3=1
                0x22, 0x11, // v0
                0x44, 0x33, // v1
                0x66, 0x55, // v2
                0xAA, 0x99,   // v3 (wrapped!)
                0b0111, // d0=1, d1=1, d2=1, dfull=0
            ],
            "outlined queue push/pop mismatch (release={release}):\n{}",
            out.asm_listing
        );
        if release {
            assert!(
                out.asm_listing.contains("__aun_qpush_x_2_4:"),
                "expected outlined __aun_qpush_x_2_4 helper:\n{}",
                out.asm_listing
            );
            assert!(
                out.asm_listing.contains("__aun_qpush_i_1_4:"),
                "expected outlined __aun_qpush_i_1_4 helper:\n{}",
                out.asm_listing
            );
            assert!(
                out.asm_listing.contains("__aun_qpop_xx_2_4:"),
                "expected outlined __aun_qpop_xx_2_4 helper:\n{}",
                out.asm_listing
            );
        }
    }
}

#[test]
fn ch559_e2e_issue228_direct_const_and_slice_call_args() {
    let src = r#"
        target ch559 : mcs51 {
            space Data  : data  @ 0x08..0x7F;
            space IData : idata @ 0x80..0xFF;
            space XData : xdata @ 0x0000..0x17FF;
            stack IStack @ 0x80..0xFF;
        }

        const V_GAP: [u8; 2] = [0x00u8, 0x18u8];
        const V_GATT: [u8; 2] = [0x01u8, 0x18u8];
        #[space(XData)] static mut ACC: [u8; 8] @ 0x0100;

        #[export("add_attr")]
        pub fn add_attr(handle: u16, uuid: u16, data: &[u8], flags: u8) {
            let idx: u8 = flags;
            ACC[idx] = (handle & 0xFFu16) as u8;
            ACC[idx +% 1u8] = (uuid >> 8u16) as u8;
            ACC[idx +% 2u8] = data[0];
            ACC[idx +% 3u8] = data[1];
        }

        #[export("setup_attrs")]
        pub fn setup_attrs() {
            add_attr(0x0001u16, 0x2800u16, &V_GAP, 0u8);
            add_attr(0x0002u16, 0x2803u16, &V_GATT, 4u8);
        }

        pub fn main() {
            setup_attrs();
        }
    "#;

    for release in [false, true] {
        let (out, sim) = compile_and_run_ch559(src, 100_000, release);
        assert_eq!(
            &sim.memory.xram[0x0100..0x0108],
            &[0x01, 0x28, 0x00, 0x18, 0x02, 0x28, 0x01, 0x18],
            "direct const/slice call args mismatch (release={release}):\n{}",
            out.asm_listing
        );
        if release {
            let setup_addr = out.symbols["setup_attrs"];
            let next_after = out
                .symbols
                .iter()
                .filter(|(k, v)| **v > setup_addr && !k.contains("_bb") && !k.starts_with("__"))
                .map(|(_, v)| *v)
                .min()
                .unwrap_or(out.resident_bin.len() as u16);
            let setup_sz = next_after.saturating_sub(setup_addr);
            assert!(
                setup_sz < 80,
                "expected compact setup_attrs (< 80 B for 2 calls, was ~240 B), got {setup_sz} B:\n{}",
                out.asm_listing
            );
        }
    }
}

#[test]
fn ch559_e2e_issue229_xdata_global_array_base_imm_fold() {
    let src = r#"
        target ch559 : mcs51 {
            space Data  : data  @ 0x08..0x7F;
            space IData : idata @ 0x80..0xFF;
            space XData : xdata @ 0x0000..0x17FF;
            stack IStack @ 0x80..0xFF;
        }

        #[space(XData)] static mut HUB_ST: [u8; 8] @ 0x046E;
        #[space(XData)] static mut HUB_U16: [u16; 8] @ 0x0480;
        #[space(XData)] static mut OUT_X: [u8; 4] @ 0x0100;

        #[export("step_hub_read")]
        pub fn step_hub_read(hub: u8) -> u8 {
            HUB_ST[hub]
        }

        #[export("step_hub_u16_rw")]
        pub fn step_hub_u16_rw(hub: u8, v: u16) -> u16 {
            HUB_U16[hub] = v;
            HUB_U16[hub]
        }

        pub fn main() {
            HUB_ST[3] = 0x5Au8;
            OUT_X[0] = step_hub_read(3u8);
            let w: u16 = step_hub_u16_rw(2u8, 0xCAFEu16);
            OUT_X[1] = (w & 0xFFu16) as u8;
            OUT_X[2] = (w >> 8u16) as u8;
        }
    "#;

    for release in [false, true] {
        let (out, sim) = compile_and_run_ch559(src, 100_000, release);
        assert_eq!(
            &sim.memory.xram[0x0100..0x0103],
            &[0x5A, 0xFE, 0xCA],
            "XData global array base fold mismatch (release={release}):\n{}",
            out.asm_listing
        );
        if release {
            assert!(
                out.asm_listing.contains("add a, #0x6E")
                    && out.asm_listing.contains("addc a, #0x04"),
                "expected folded XData base immediate 0x046E in add/addc:\n{}",
                out.asm_listing
            );
            let r_addr = out.symbols["step_hub_read"];
            let next_after = out
                .symbols
                .iter()
                .filter(|(k, v)| **v > r_addr && !k.contains("_bb") && !k.starts_with("__"))
                .map(|(_, v)| *v)
                .min()
                .unwrap_or(out.resident_bin.len() as u16);
            let r_sz = next_after.saturating_sub(r_addr);
            assert!(
                r_sz <= 22,
                "expected compact step_hub_read (<= 22 B including param+ret, was ~42 B), got {r_sz} B:\n{}",
                out.asm_listing
            );
        }
    }
}

#[test]
fn ch559_rejects_non_reentrant_helper_shared_across_multiple_isrs() {
    let src = r#"
        target ch559 : mcs51 {
            space Code  @ 0x0000..0xEFFF;
            space Data  @ 0x00..0x7F;
            space IData @ 0x80..0xFF;
            space XData @ 0x0000..0x17FF;
            stack IStack @ 0x80..0xFF;
            interrupt_controller IntCtrl {
                disable => asm!("clr ea");
                enable  => asm!("setb ea");
                source Timer0 @ vector(0x000B);
                source Timer1 @ vector(0x001B);
            }
        }
        #[space(Data)]
        static mut COUNT: u8 = 0u8;
        fn bump(x: u8) -> u8 { x +% 1u8 }
        #[interrupt(Timer0, prio = 0)]
        fn on_t0() { COUNT = bump(COUNT); }
        #[interrupt(Timer1, prio = 1)]
        fn on_t1() { COUNT = bump(COUNT); }
        pub fn main() {}
    "#;
    let prog = aun_front::compile_str(0, src).expect("front-end compile");
    let err = aun_mcs51::compile_mcs51(&prog, aun_mcs51::CompileOptions::debug())
        .expect_err("cross-priority multi-ISR non-reentrant sharing must be rejected");
    assert!(err.contains("bump"), "unexpected error: {err}");
}

#[test]
fn ch559_issue921_reentrant_helper_shared_by_main_and_same_priority_isrs_in_debug() {
    let src = r#"
        target ch559 : mcs51 {
            space Code  @ 0x0000..0xEFFF;
            space Data  @ 0x00..0x7F;
            space IData @ 0x80..0xFF;
            space XData @ 0x0000..0x17FF;
            stack IStack @ 0x80..0xFF;
            interrupt_controller IntCtrl {
                disable => asm!("clr ea");
                enable  => asm!("setb ea");
                source Timer0 @ vector(0x000B);
                source Timer1 @ vector(0x001B);
            }
        }
        #[space(Data)]
        static mut COUNT: u8 = 0u8;
        #[reentrant]
        fn helper(x: u8) -> u8 {
            let y = x +% 1u8;
            y ^ 0x5Au8
        }
        #[interrupt(Timer0, using(bank2))]
        fn isr_tmr0() {
            COUNT = helper(COUNT);
        }
        #[interrupt(Timer1, using(bank3))]
        fn isr_gpio() {
            COUNT = helper(COUNT);
        }
        pub fn main() {
            COUNT = helper(COUNT);
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front-end compile");
    let out = aun_mcs51::compile_mcs51(&prog, aun_mcs51::CompileOptions::debug())
        .expect("#921: same-priority ISRs sharing __isr_p0 clone must compile in debug mode");
    assert!(
        out.asm_listing.contains("__fn_helper__isr_p0:"),
        "expected __isr_p0 clone in debug listing:\n{}",
        out.asm_listing
    );
}
