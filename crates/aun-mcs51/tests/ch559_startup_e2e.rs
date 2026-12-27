//! CH559 / MCS-51 startup and BSS initialization E2E tests on `sim559`.

use aun_mcs51::{CompileOptions, compile_mcs51};
use sim559::sim::{RunConfig, Simulator, StopReason};

#[test]
fn ch559_e2e_issue965_bss_zero_init_with_poisoned_ram() {
    let src = r#"
        target ch559 : mcs51 {
            space Data   : data  @ 0x08..0x7F;
            space IData  : idata @ 0x80..0xFF;
            space XData  : xdata @ 0x0000..0x17FF;
            space DmaRam : xdata @ 0x1000..0x10FF;
            stack IStack @ 0x80..0xFF;
        }

        // Fixed-address volatile MMIO / external input buffer must NOT be zeroed at startup.
        #[space(XData)] volatile static mut FIXED_MMIO: [u8; 4] @ 0x0200;
        // Fixed-address non-volatile Queue IS owned by Aun and must be zero-initialized.
        #[space(XData)] static mut FIXED_QUEUE: Queue<u8, 4> @ 0x0080;
        #[space(XData)] static mut OUT_X: [u8; 16] @ 0x0100;

        // Interleaved zero- and non-zero-initialized Data globals.
        #[space(Data)] static mut D_ZERO_A: u8 = 0u8;
        #[space(Data)] static mut D_INIT_1: u8 = 0x5Au8;
        #[space(Data)] static mut D_ZERO_B: u16 = 0u16;
        #[space(Data)] static mut D_ZERO_FLAG: bool = false;
        #[space(Data)] static mut D_INIT_2: u16 = 0x1234u16;

        // Interleaved zero- and non-zero-initialized XData globals (including Queue<u8, 8>).
        #[space(XData)] static mut X_ZERO_ARR: [u8; 16];
        #[space(XData)] static mut X_INIT_VAL: u16 = 0xBEEFu16;
        #[space(XData)] static mut TX_QUEUE: Queue<u8, 8>;
        #[space(XData)] static mut X_ZERO_TAIL: u8 = 0u8;

        // Zero-initialized global in a separate named XData space.
        #[space(DmaRam)] static mut DMA_BUF: [u8; 8];

        pub fn main() {
            // Verify Data BSS + non-zero init.
            OUT_X[0] = D_ZERO_A;
            OUT_X[1] = D_INIT_1;
            OUT_X[2] = (D_ZERO_B & 0xFFu16) as u8;
            OUT_X[3] = (D_ZERO_B >> 8u16) as u8;
            OUT_X[4] = if D_ZERO_FLAG { 1u8 } else { 0u8 };
            OUT_X[5] = (D_INIT_2 & 0xFFu16) as u8;
            OUT_X[6] = (D_INIT_2 >> 8u16) as u8;

            // Verify XData BSS array, non-zero init, Queue<u8, 8>, and named XData space.
            let mut sum: u8 = 0u8;
            let mut i: u8 = 0u8;
            while i < 16u8 {
                sum = sum | X_ZERO_ARR[i];
                i = i +% 1u8;
            }
            OUT_X[7] = sum;
            OUT_X[8] = (X_INIT_VAL & 0xFFu16) as u8;
            OUT_X[9] = (X_INIT_VAL >> 8u16) as u8;

            let was_empty: u8 = if TX_QUEUE.is_empty() { 1u8 } else { 0u8 };
            let _ = TX_QUEUE.push(0x42u8);
            let mut popped: u8 = 0xFFu8;
            let _ = TX_QUEUE.pop(&mut popped);
            OUT_X[10] = was_empty;
            OUT_X[11] = popped;
            OUT_X[12] = X_ZERO_TAIL;

            let mut dma_or: u8 = 0u8;
            let mut j: u8 = 0u8;
            while j < 8u8 {
                dma_or = dma_or | DMA_BUF[j];
                j = j +% 1u8;
            }
            OUT_X[13] = dma_or;

            // Verify fixed-address volatile buffer was preserved and fixed-address Queue was zeroed.
            let fq_empty: u8 = if FIXED_QUEUE.is_empty() { 1u8 } else { 0u8 };
            OUT_X[14] = FIXED_MMIO[0];
            OUT_X[15] = if fq_empty == 1u8 { FIXED_MMIO[3] } else { 0u8 };
        }
    "#;

    let prog = aun_front::compile_str(0, src).expect("front-end compile #965");
    for release in [false, true] {
        let opts = if release {
            CompileOptions::release()
        } else {
            CompileOptions::debug()
        };
        let out = compile_mcs51(&prog, opts).expect("mcs51 compile #965");
        let mut sim = Simulator::new();
        sim.load_intel_hex(&out.intel_hex, true)
            .expect("load intel hex into sim559");
        // Poison all of IRAM and CH559 XRAM with non-zero bytes before boot.
        sim.memory.iram.fill(0xA5);
        sim.memory.xram[..0x1800].fill(0x5A);
        sim.memory.xram[0x0200] = 0x77;
        sim.memory.xram[0x0203] = 0x99;

        let outcome = sim.run(RunConfig {
            max_cycles: Some(200_000),
            stop_on_halt: true,
            ..Default::default()
        });
        assert!(
            matches!(outcome.stop_reason, StopReason::HaltLoop { .. }),
            "expected HaltLoop (release={release}), got {:?}\nasm:\n{}",
            outcome.stop_reason,
            out.asm_listing
        );

        let expected: [u8; 16] = [
            0x00, // D_ZERO_A
            0x5A, // D_INIT_1
            0x00, // D_ZERO_B lo
            0x00, // D_ZERO_B hi
            0x00, // D_ZERO_FLAG
            0x34, // D_INIT_2 lo
            0x12, // D_INIT_2 hi
            0x00, // OR of X_ZERO_ARR
            0xEF, // X_INIT_VAL lo
            0xBE, // X_INIT_VAL hi
            0x01, // TX_QUEUE.is_empty() before push
            0x42, // TX_QUEUE.pop()
            0x00, // X_ZERO_TAIL
            0x00, // OR of DMA_BUF (named XData space)
            0x77, // FIXED_IN[0] preserved
            0x99, // FIXED_IN[3] preserved
        ];
        assert_eq!(
            &sim.memory.xram[0x0100..0x0110],
            &expected,
            "issue #965 BSS/init mismatch (release={release}):\n{}",
            out.asm_listing
        );
    }
}

#[test]
fn ch559_e2e_issue957_out_param_local_mutation_not_const_folded() {
    let src = r#"
        target ch559 : mcs51 {
            space Data  : data  @ 0x08..0x7F;
            space IData : idata @ 0x80..0xFF;
            space XData : xdata @ 0x0000..0x17FF;
            stack IStack @ 0x80..0xFF;
        }

        enum St : u8 { A = 0, B = 1, C = 2 }

        #[space(XData)] volatile static mut IN_SEQ: [u8; 2] @ 0x0200;
        #[space(XData)] static mut OUT_X: [u8; 4] @ 0x0100;
        static mut IDX: u8 = 0u8;
        static mut STATE: St = St::A;

        #[inline(never)]
        fn read_out(out: &mut u8) -> bool {
            let i: u8 = IDX;
            IDX = i +% 1u8;
            let v: u8 = IN_SEQ[i];
            if v == 0u8 {
                return false;
            }
            *out = v;
            true
        }

        pub fn marker_a(x: u8) { OUT_X[0] = x; }
        pub fn marker_b(x: u8) { OUT_X[1] = x +% 1u8; }

        fn step() {
            let mut len: u8 = 0u8;
            match STATE {
                St::A => {
                    if !read_out(&mut len) { return; }
                    if len != 2u8 { STATE = St::C; return; }
                    marker_a(0x42u8);
                    STATE = St::B;
                }
                St::B => {
                    if !read_out(&mut len) { return; }
                    if len != 3u8 { STATE = St::C; return; }
                    marker_b(0x55u8);
                    STATE = St::A;
                }
                St::C => {
                    OUT_X[2] = 0xEEu8;
                    STATE = St::A;
                }
            }
        }

        pub fn main() {
            step();
            step();
            OUT_X[3] = 0x99u8;
        }
    "#;

    let prog = aun_front::compile_str(0, src).expect("front-end compile #957");
    for release in [false, true] {
        let opts = if release {
            CompileOptions::release()
        } else {
            CompileOptions::debug()
        };
        let out = compile_mcs51(&prog, opts).expect("mcs51 compile #957");
        let mut sim = Simulator::new();
        sim.load_intel_hex(&out.intel_hex, true)
            .expect("load intel hex into sim559");
        sim.memory.iram.fill(0xA5);
        sim.memory.xram[..0x1800].fill(0x5A);
        sim.memory.xram[0x0200] = 2;
        sim.memory.xram[0x0201] = 3;

        let outcome = sim.run(RunConfig {
            max_cycles: Some(200_000),
            stop_on_halt: true,
            ..Default::default()
        });
        assert!(
            matches!(outcome.stop_reason, StopReason::HaltLoop { .. }),
            "expected HaltLoop (release={release}), got {:?}\nasm:\n{}",
            outcome.stop_reason,
            out.asm_listing
        );
        assert_eq!(
            &sim.memory.xram[0x0100..0x0104],
            &[0x42, 0x56, 0x00, 0x99],
            "issue #957 out-param mutation must preserve both marker_a and marker_b (release={release}):\n{}",
            out.asm_listing
        );
    }
}
