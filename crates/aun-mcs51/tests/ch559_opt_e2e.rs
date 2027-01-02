//! Additional CH559 / E8051 simulator optimization E2E tests (`#230`+).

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
fn ch559_e2e_issue230_direct_load_local_call_args() {
    let src = r#"
        target ch559 : mcs51 {
            space Data  : data  @ 0x08..0x7F;
            space IData : idata @ 0x80..0xFF;
            space XData : xdata @ 0x0000..0x17FF;
            stack IStack @ 0x80..0xFF;
        }

        #[space(XData)]
        static mut REQ: [u8; 8] @ 0x0080;
        #[space(XData)]
        static mut OUT_X: [u8; 8] @ 0x0100;

        #[inline(never)]
        #[export("read_u16_le")]
        pub fn read_u16_le(buf: &[u8], off: u8) -> u16 {
            (buf[off] as u16) | ((buf[off +% 1u8] as u16) << 8u16)
        }

        #[inline(never)]
        #[export("dispatch_fwd")]
        pub fn dispatch_fwd(req: &[u8], start: u8) -> u16 {
            let mut off: u8 = start;
            let a: u16 = read_u16_le(req, off);
            off = off +% 2u8;
            let b: u16 = read_u16_le(req, off);
            off = off +% 2u8;
            let c: u16 = read_u16_le(req, off);
            a +% b +% c
        }

        pub fn main() {
            REQ[0] = 0x10u8;
            REQ[1] = 0x01u8; // 0x0110
            REQ[2] = 0x20u8;
            REQ[3] = 0x02u8; // 0x0220
            REQ[4] = 0x30u8;
            REQ[5] = 0x03u8; // 0x0330
            let sum: u16 = dispatch_fwd(&REQ, 0u8);
            OUT_X[0] = (sum & 0xFFu16) as u8;
            OUT_X[1] = (sum >> 8u16) as u8;
        }
    "#;

    for release in [false, true] {
        let (out, sim) = compile_and_run_ch559(src, 100_000, release);
        assert_eq!(
            &sim.memory.xram[0x0100..0x0102],
            &[0x60, 0x06], // 0x0110 + 0x0220 + 0x0330 = 0x0660
            "direct LoadLocal call-arg forwarding mismatch (release={release}):\n{}",
            out.asm_listing
        );
        if release {
            let fn_addr = out.symbols["dispatch_fwd"];
            let next_after = out
                .symbols
                .iter()
                .filter(|(k, v)| **v > fn_addr && !k.contains("_bb") && !k.starts_with("__"))
                .map(|(_, v)| *v)
                .min()
                .unwrap_or(out.resident_bin.len() as u16);
            let fn_sz = next_after.saturating_sub(fn_addr);
            assert!(
                fn_sz < 120,
                "expected compact dispatch_fwd (< 120 B, without fat-ptr temp copies), got {fn_sz} B:\n{}",
                out.asm_listing
            );
        }
    }
}

#[test]
fn ch559_e2e_issue231_struct_array_slice_gep_cse() {
    let src = r#"
        target ch559 : mcs51 {
            space Data  : data  @ 0x08..0x7F;
            space IData : idata @ 0x80..0xFF;
            space XData : xdata @ 0x0000..0x17FF;
            stack IStack @ 0x80..0xFF;
        }

        struct BleAttr {
            handle: u16,
            type_uuid: u16,
            val_off: u16,
            val_len: u8,
            flags: u8,
        }

        #[space(XData)]
        static mut DB: [BleAttr; 4] @ 0x0080;
        #[space(XData)]
        static mut OUT_X: [u8; 8] @ 0x0100;

        #[inline(never)]
        #[export("sum_attr_fields")]
        pub fn sum_attr_fields(db: &[BleAttr], count: u8, want_uuid: u16) -> u16 {
            let mut acc: u16 = 0u16;
            let mut i: u8 = 0u8;
            while i < count {
                if db[i as u16].type_uuid == want_uuid {
                    acc = acc +% db[i as u16].handle;
                    acc = acc +% db[i as u16].val_off;
                    acc = acc +% (db[i as u16].val_len as u16);
                    acc = acc +% (db[i as u16].flags as u16);
                }
                i = i +% 1u8;
            }
            acc
        }

        pub fn main() {
            DB[0] = BleAttr { handle: 1u16, type_uuid: 0x2800u16, val_off: 10u16, val_len: 2u8, flags: 1u8 };
            DB[1] = BleAttr { handle: 2u16, type_uuid: 0x2803u16, val_off: 20u16, val_len: 3u8, flags: 2u8 };
            DB[2] = BleAttr { handle: 3u16, type_uuid: 0x2800u16, val_off: 30u16, val_len: 4u8, flags: 3u8 };
            let s: u16 = sum_attr_fields(&DB, 3u8, 0x2800u16);
            OUT_X[0] = (s & 0xFFu16) as u8;
            OUT_X[1] = (s >> 8u16) as u8;
        }
    "#;

    for release in [false, true] {
        let (out, sim) = compile_and_run_ch559(src, 100_000, release);
        // Matches DB[0] (1+10+2+1=14) and DB[2] (3+30+4+3=40) -> 54 = 0x0036.
        assert_eq!(
            &sim.memory.xram[0x0100..0x0102],
            &[54, 0],
            "struct-array slice GEP CSE mismatch (release={release}):\n{}",
            out.asm_listing
        );
        if release {
            let fn_start = out
                .asm_listing
                .find("sum_attr_fields:")
                .expect("sum_attr_fields label");
            let fn_end = out.asm_listing[fn_start + 16..]
                .find("\nmain:")
                .map_or(out.asm_listing.len(), |p| fn_start + 16 + p);
            let fn_asm = &out.asm_listing[fn_start..fn_end];
            // 5 field accesses on db[i as u16] should share a single `i << 3` (3 `rlc a` shifts),
            // not 5 * 3 = 15 shifts.
            let rlc_count = fn_asm.matches("    rlc a").count();
            assert!(
                rlc_count <= 4,
                "expected db[i] element address CSE (<= 4 rlc shifts, not 15), got {rlc_count}:\n{fn_asm}"
            );
        }
    }
}

#[test]
fn ch559_e2e_issue232_cse_slice_ptr_dptr_fusion() {
    let src = r#"
        target ch559 : mcs51 {
            space Data  : data  @ 0x08..0x7F;
            space IData : idata @ 0x80..0xFF;
            space XData : xdata @ 0x0000..0x17FF;
            stack IStack @ 0x80..0xFF;
        }

        #[space(XData)]
        static mut STATE: [u8; 16] @ 0x0080;
        #[space(XData)]
        static mut OUT_X: [u8; 16] @ 0x0100;

        #[inline(never)]
        #[export("shift_rows")]
        pub fn shift_rows(s: &mut [u8]) {
            let t1: u8 = s[1];
            s[1] = s[5];
            s[5] = s[9];
            s[9] = s[13];
            s[13] = t1;
        }

        pub fn main() {
            let mut i: u8 = 0u8;
            while i < 16u8 {
                STATE[i] = i;
                i = i +% 1u8;
            }
            shift_rows(&mut STATE);
            let mut j: u8 = 0u8;
            while j < 16u8 {
                OUT_X[j] = STATE[j];
                j = j +% 1u8;
            }
        }
    "#;

    for release in [false, true] {
        let (out, sim) = compile_and_run_ch559(src, 100_000, release);
        assert_eq!(
            &sim.memory.xram[0x0100..0x0110],
            &[0, 5, 2, 3, 4, 9, 6, 7, 8, 13, 10, 11, 12, 1, 14, 15],
            "shift_rows DPTR fusion mismatch (release={release}):\n{}",
            out.asm_listing
        );
        if release {
            let fn_start = out
                .asm_listing
                .find("shift_rows:")
                .expect("shift_rows label");
            let fn_end = out.asm_listing[fn_start + 11..]
                .find("\nmain:")
                .map_or(out.asm_listing.len(), |p| fn_start + 11 + p);
            let fn_asm = &out.asm_listing[fn_start..fn_end];
            assert!(
                !fn_asm.contains("mov r2,"),
                "expected shift_rows to fuse slice offsets directly into DPTR without r2:r3 spills:\n{fn_asm}"
            );
        }
    }
}

#[test]
fn ch559_e2e_issue241_local_in_xdata_and_scalar_data_priority() {
    let src = r#"
        target ch559 : mcs51 {
            space Data  : data  @ 0x08..0x7F;
            space IData : idata @ 0x80..0xFF;
            space XData : xdata @ 0x0000..0x17FF;
            stack IStack @ 0x80..0xFF;
        }

        #[space(XData)]
        static mut OUT_X: [u8; 4] @ 0x0100;

        #[inline(never)]
        fn fill_and_sum(seed: u8) -> u8 {
            #[space(XData)]
            let mut tmp: [u8; 16] = [0u8; 16];
            #[space(XData)]
            let mut tag: u8 = seed +% 1u8;
            let mut i: u8 = 0u8;
            while i < 16u8 {
                tmp[i] = seed +% i;
                i = i +% 1u8;
            }
            tmp[0] +% tmp[15] +% tag
        }

        pub fn main() {
            OUT_X[0] = fill_and_sum(10u8);
        }
    "#;

    for release in [false, true] {
        let (_out, sim) = compile_and_run_ch559(src, 100_000, release);
        // 10 + 25 + 11 = 46
        assert_eq!(
            sim.memory.xram[0x0100], 46,
            "local in XData mismatch (release={release})"
        );
    }

    // Reject unknown space on local binding.
    let bad = r#"
        target ch559 : mcs51 {
            space Data  : data  @ 0x08..0x7F;
            space XData : xdata @ 0x0000..0x17FF;
            stack IStack @ 0x80..0xFF;
        }
        pub fn main() {
            #[space(Bogus)]
            let x: u8 = 1u8;
            let _ = x;
        }
    "#;
    let errs = aun_front::compile_str(0, bad).expect_err("unknown local space must fail");
    assert!(
        errs.iter()
            .any(|d| d.message.contains("unknown target space `Bogus`")),
        "unexpected diagnostics: {errs:?}"
    );
}

#[test]
fn ch559_e2e_issue239_u8_indexing_and_u16_for_iv_narrowing() {
    let src = r#"
        target ch559 : mcs51 {
            space Data  : data  @ 0x08..0x7F;
            space IData : idata @ 0x80..0xFF;
            space XData : xdata @ 0x0000..0x17FF;
            stack IStack @ 0x80..0xFF;
        }

        #[space(XData)]
        static mut IN_BUF: [u8; 16] @ 0x0080;
        #[space(XData)]
        static mut OUT_U8: [u8; 16] @ 0x0100;
        #[space(XData)]
        static mut OUT_U16: [u8; 16] @ 0x0110;

        #[inline(never)]
        #[export("xor_u8_idx")]
        pub fn xor_u8_idx(dst: &mut [u8], src: &[u8]) {
            for i in 0u8..16u8 {
                dst[i] = src[i] ^ 0x5Au8;
            }
        }

        #[inline(never)]
        #[export("xor_u16_loop")]
        pub fn xor_u16_loop(dst: &mut [u8], src: &[u8]) {
            for i in 0u16..16u16 {
                dst[i] = src[i] ^ 0xA5u8;
            }
        }

        pub fn main() {
            for i in 0u8..16u8 {
                IN_BUF[i] = i +% 1u8;
            }
            xor_u8_idx(&mut OUT_U8, &IN_BUF);
            xor_u16_loop(&mut OUT_U16, &IN_BUF);
        }
    "#;

    for release in [false, true] {
        let (out, sim) = compile_and_run_ch559(src, 100_000, release);
        for i in 0..16usize {
            let v = (i as u8).wrapping_add(1);
            assert_eq!(sim.memory.xram[0x0100 + i], v ^ 0x5A);
            assert_eq!(sim.memory.xram[0x0110 + i], v ^ 0xA5);
        }
        if release {
            let fn_start = out
                .asm_listing
                .find("xor_u16_loop:")
                .expect("xor_u16_loop label");
            let fn_end = out.asm_listing[fn_start + 13..]
                .find("\nmain:")
                .map_or(out.asm_listing.len(), |p| fn_start + 13 + p);
            let fn_asm = &out.asm_listing[fn_start..fn_end];
            assert!(
                !fn_asm.contains("subb a, #0x00") && fn_asm.contains("jc xor_u16_loop_bb"),
                "expected xor_u16_loop to narrow u16 IV to u8 (8-bit fused jc, no 16-bit high-byte subb):\n{fn_asm}"
            );
        }
    }
}

#[test]
fn ch559_e2e_issue240_code_sinking_into_sparse_switch_arms() {
    let src = r#"
        target ch559 : mcs51 {
            space Data  : data  @ 0x08..0x7F;
            space IData : idata @ 0x80..0xFF;
            space XData : xdata @ 0x0000..0x17FF;
            stack IStack @ 0x80..0xFF;
        }

        #[space(Data)]
        static mut HOST_STATE: u8 = 0u8;
        #[space(XData)]
        static mut OUT_X: [u8; 4] @ 0x0100;

        #[inline(never)]
        #[export("dispatch_state")]
        pub fn dispatch_state() -> u8 {
            let is_read: bool = (HOST_STATE & 0x80u8) != 0u8;
            match HOST_STATE & 0x7Fu8 {
                0u8 => 10u8,
                1u8 => 20u8,
                2u8 => 30u8,
                3u8 => 40u8,
                4u8 => if is_read { 51u8 } else { 50u8 },
                5u8 => if is_read { 61u8 } else { 60u8 },
                _ => 99u8,
            }
        }

        pub fn main() {
            HOST_STATE = 2u8;
            OUT_X[0] = dispatch_state();
            HOST_STATE = 0x84u8;
            OUT_X[1] = dispatch_state();
            HOST_STATE = 0x04u8;
            OUT_X[2] = dispatch_state();
            HOST_STATE = 0x85u8;
            OUT_X[3] = dispatch_state();
        }
    "#;

    for release in [false, true] {
        let (out, sim) = compile_and_run_ch559(src, 100_000, release);
        assert_eq!(
            &sim.memory.xram[0x0100..0x0104],
            &[30, 51, 50, 61],
            "dispatch_state mismatch (release={release}):\n{}",
            out.asm_listing
        );
        if release {
            let bb0_start = out
                .asm_listing
                .find("dispatch_state_bb0:")
                .expect("dispatch_state_bb0 label");
            let bb0_end = out.asm_listing[bb0_start + 19..]
                .find("dispatch_state_bb")
                .map_or(out.asm_listing.len(), |p| bb0_start + 19 + p);
            let bb0_asm = &out.asm_listing[bb0_start..bb0_end];
            assert!(
                !bb0_asm.contains("#0x80"),
                "expected `(HOST_STATE & 0x80) != 0` to be sunk out of dispatch_state_bb0:\n{bb0_asm}\nFull:\n{}",
                out.asm_listing
            );
        }
    }
}

#[test]
fn ch559_e2e_issue242_enum_from_u8_and_bits_struct_enum_queue() {
    let src = r#"
        target ch559 : mcs51 {
            space Data  : data  @ 0x08..0x7F;
            space IData : idata @ 0x80..0xFF;
            space XData : xdata @ 0x0000..0x17FF;
            stack IStack @ 0x80..0xFF;
        }

        enum I2cEventKind : u8 {
            Start = 0,
            Data = 1,
            Stop = 2,
        }

        #[bits]
        struct I2cEvent {
            payload: u8,
            kind: I2cEventKind,
        }

        #[space(XData)]
        static mut OUT_X: [u8; 4] @ 0x0100;

        pub fn main() {
            let k0: I2cEventKind = I2cEventKind::from_u8(1u8);
            let k1: I2cEventKind = 99u8 as| I2cEventKind; // saturates to Stop (2)
            let ev = I2cEvent { payload: 0x34u8, kind: k0 };
            OUT_X[0] = ev.payload;
            OUT_X[1] = ev.kind as u8;
            OUT_X[2] = k1 as u8;
            OUT_X[3] = match ev.kind {
                I2cEventKind::Start => 10u8,
                I2cEventKind::Data => 20u8,
                I2cEventKind::Stop => 30u8,
            };
        }
    "#;

    for release in [false, true] {
        let (_out, sim) = compile_and_run_ch559(src, 100_000, release);
        assert_eq!(
            &sim.memory.xram[0x0100..0x0104],
            &[0x34, 1, 2, 20],
            "enum from_u8 / bits struct mismatch (release={release})"
        );
    }
}

#[test]
fn ch559_e2e_issue237_machine_dispatch_const_fold_singleton_and_inline_switch() {
    let src = r#"
        target ch559 : mcs51 {
            space Data  : data  @ 0x08..0x7F;
            space IData : idata @ 0x80..0xFF;
            space XData : xdata @ 0x0000..0x17FF;
            stack IStack @ 0x80..0xFF;
        }

        machine BleTransport {
            ticks: u8,
            last: u8,
            state Disconnected;
            state Detected;
            state SendHci;
            state SendAcl;
            state PollEvent;
            state PollAcl;
            transitions {
                Disconnected -> Detected;
                Detected -> PollEvent;
                PollEvent -> PollAcl;
            }

            on PollEvent | PollAcl {
                fn can_stage(&self) -> bool { true }
            }
            on _ {
                fn can_stage(&self) -> bool { false }
            }

            on Disconnected {
                fn step_idle(&mut self) {
                    self.ticks = self.ticks +% 1u8;
                    self.last = 1u8;
                    self.transit(Detected {});
                }
            }
            on Detected {
                fn step_idle(&mut self) {
                    self.ticks = self.ticks +% 2u8;
                    self.last = 2u8;
                    self.transit(PollEvent {});
                }
            }
            on SendHci {
                fn step_idle(&mut self) { self.last = 3u8; }
            }
            on SendAcl {
                fn step_idle(&mut self) { self.last = 4u8; }
            }
            on PollEvent {
                fn step_idle(&mut self) {
                    self.ticks = self.ticks +% 4u8;
                    self.last = 5u8;
                    self.transit(PollAcl {});
                }
            }
            on PollAcl {
                fn step_idle(&mut self) {
                    self.ticks = self.ticks +% 8u8;
                    self.last = 6u8;
                }
            }
        }

        #[space(Data)]
        static mut BLE_TX: BleTransport;
        #[space(XData)]
        static mut OUT_X: [u8; 6] @ 0x0100;

        #[inline(never)]
        #[export("poll_once")]
        pub fn poll_once() -> u8 {
            let c: u8 = if BLE_TX.can_stage() { 0x80u8 } else { 0u8 };
            BLE_TX.step_idle();
            c | BLE_TX.last
        }

        pub fn main() {
            BLE_TX = BleTransport::new();
            OUT_X[0] = poll_once(); // Disconnected -> Detected: 0x00 | 1
            OUT_X[1] = poll_once(); // Detected -> PollEvent:   0x00 | 2
            OUT_X[2] = poll_once(); // PollEvent -> PollAcl:    0x80 | 5
            OUT_X[3] = poll_once(); // PollAcl -> PollAcl:      0x80 | 6
            OUT_X[4] = BLE_TX.ticks; // 1 + 2 + 4 + 8 = 15
            OUT_X[5] = if BLE_TX.can_stage() { 1u8 } else { 0u8 }; // 1
        }
    "#;

    for release in [false, true] {
        let (out, sim) = compile_and_run_ch559(src, 100_000, release);
        assert_eq!(
            &sim.memory.xram[0x0100..0x0106],
            &[1, 2, 0x85, 0x86, 15, 1],
            "BleTransport machine dispatch mismatch (release={release}):\n{}",
            out.asm_listing
        );
        if release {
            assert!(
                !out.asm_listing.contains("can_stage:"),
                "expected all const-return `can_stage` handlers to be folded and eliminated:\n{}",
                out.asm_listing
            );
            assert!(
                !out.asm_listing.contains("step_idle:"),
                "expected single-caller `step_idle` handlers to be inlined into switch and eliminated:\n{}",
                out.asm_listing
            );
        }
    }
}

#[test]
fn ch559_e2e_issue922_conditional_local_slice_binding_no_xdata_spill() {
    let src = r#"
        target ch559 : mcs51 {
            space Code  @ 0x0000..0xEFFF;
            space Data  @ 0x00..0x7F;
            space IData @ 0x80..0xFF;
            space XData @ 0x0000..0x17FF;
            stack IStack @ 0x80..0xFF;
        }

        struct SmpSession {
            mrand: [u8; 16],
            srand: [u8; 16],
            pres: [u8; 7],
            preq: [u8; 7],
            rat: u8,
            iat: u8,
        }

        #[space(XData)]
        static mut SESS: SmpSession @ 0x0200;
        #[space(XData)]
        static mut SMP_TMP_BLK: [u8; 16] @ 0x0100;
        #[space(XData)]
        static mut SMP_OUT_2: [u8; 16] @ 0x0110;

        #[inline(never)]
        #[export("smp_c1")]
        pub fn smp_c1(s: &SmpSession, use_mrand: bool) {
            let r_msb: &[u8] = if use_mrand { &s.mrand } else { &s.srand };
            for i in 0u16..7u16 {
                SMP_TMP_BLK[i] = s.pres[i] ^ r_msb[i];
                SMP_TMP_BLK[7u16 +% i] = s.preq[i] ^ r_msb[7u16 +% i];
            }
            SMP_TMP_BLK[14] = s.rat ^ r_msb[14];
            SMP_TMP_BLK[15] = s.iat ^ r_msb[15];
        }

        pub fn main() {
            // Force `demote_non_scalars = true` in Uchiguri layout via a large local array
            // (matching real `ble_example` IRAM pressure from #922).
            let mut pad: [u8; 240] = [0u8; 240];
            pad[0] = 1u8;
            for i in 0u16..16u16 {
                SESS.mrand[i] = (0x10u8 +% (i as u8));
                SESS.srand[i] = (0x80u8 +% (i as u8));
            }
            for i in 0u16..7u16 {
                SESS.pres[i] = (0x01u8 +% (i as u8));
                SESS.preq[i] = (0x20u8 +% (i as u8));
            }
            SESS.rat = 0x55u8;
            SESS.iat = 0xAAu8;

            smp_c1(&SESS, true);
            for i in 0u16..16u16 {
                SMP_OUT_2[i] = SMP_TMP_BLK[i];
            }
            smp_c1(&SESS, false);
            // Keep `pad` live past calls.
            SMP_TMP_BLK[0] = SMP_TMP_BLK[0] ^ (pad[0] & 0u8);
        }
    "#;

    for release in [false, true] {
        let (out, sim) = compile_and_run_ch559(src, 200_000, release);
        // Verify mrand run (SMP_OUT_2 @ 0x0110) and srand run (SMP_TMP_BLK @ 0x0100).
        for i in 0..7usize {
            let pres = 0x01u8.wrapping_add(i as u8);
            let preq = 0x20u8.wrapping_add(i as u8);
            assert_eq!(
                sim.memory.xram[0x0110 + i],
                pres ^ (0x10u8 + i as u8),
                "mrand low mismatch at {i} (release={release})"
            );
            assert_eq!(
                sim.memory.xram[0x0110 + 7 + i],
                preq ^ (0x10u8 + 7 + i as u8),
                "mrand high mismatch at {i} (release={release})"
            );
            assert_eq!(
                sim.memory.xram[0x0100 + i],
                pres ^ (0x80u8 + i as u8),
                "srand low mismatch at {i} (release={release})"
            );
            assert_eq!(
                sim.memory.xram[0x0100 + 7 + i],
                preq ^ (0x80u8 + 7 + i as u8),
                "srand high mismatch at {i} (release={release})"
            );
        }
        assert_eq!(sim.memory.xram[0x0110 + 14], 0x55 ^ (0x10 + 14));
        assert_eq!(sim.memory.xram[0x0110 + 15], 0xAA ^ (0x10 + 15));
        assert_eq!(sim.memory.xram[0x0100 + 14], 0x55 ^ (0x80 + 14));
        assert_eq!(sim.memory.xram[0x0100 + 15], 0xAA ^ (0x80 + 15));

        if release {
            // Extract `smp_c1` assembly block and verify compact codegen without XData spills.
            let smp_start = out
                .asm_listing
                .find("\nsmp_c1:\n")
                .expect("smp_c1 label in listing");
            let smp_rest = &out.asm_listing[smp_start + 1..];
            let smp_end = smp_rest.find("\nmain:\n").unwrap_or(smp_rest.len());
            let smp_asm = &smp_rest[..smp_end];
            // Only the 4 writes to SMP_TMP_BLK and 8 reads from SESS/r_msb should use `movx`
            // (zero XData spills or reloads of `r_msb`).
            let movx_stores = smp_asm.matches("movx @dptr, a").count();
            let movx_loads = smp_asm.matches("movx a, @dptr").count();
            assert!(
                movx_stores <= 4,
                "expected <= 4 movx stores in smp_c1 (only SMP_TMP_BLK writes, no XData slice spill), got {movx_stores}:\n{smp_asm}"
            );
            assert!(
                movx_loads <= 8,
                "expected <= 8 movx loads in smp_c1 (only SESS/r_msb data reads, no XData slice reload), got {movx_loads}:\n{smp_asm}"
            );
            let smp_addr = out.symbols["smp_c1"];
            let main_addr = out.symbols["main"];
            let smp_size = main_addr.saturating_sub(smp_addr);
            assert!(
                smp_size <= 350,
                "expected compact smp_c1 (<= 350 B), got {smp_size} B:\n{smp_asm}"
            );
        }
    }
}

#[test]
fn issue925_optional_usb_hook() {
    let src = r#"
        target ch559 : mcs51 {
            space Data  : data  @ 0x08..0x7F;
            space IData : idata @ 0x80..0xFF;
            space XData : xdata @ 0x0000..0x17FF;
            stack IStack @ 0x80..0xFF;
        }
        #[space(XData)]
        static mut REQ: [u8; 8] @ 0x0080;
        #[space(XData)]
        static mut OUT_X: [u8; 8] @ 0x0100;
        #[weak]
        pub fn usb_log(ep: u8, buf: &[u8]) {}
        pub fn main() {
            REQ[0] = 17u8;
            usb_log(3u8, &REQ);
        }
    "#;
    let (empty, _) = compile_and_run_ch559(src, 100_000, true);
    let (baseline, _) =
        compile_and_run_ch559(&src.replace("usb_log(3u8, &REQ);", ""), 100_000, true);
    assert_eq!(empty.intel_hex, baseline.intel_hex);
    assert!(!empty.asm_listing.contains("usb_log:"));
    let logger = format!("{src}\npub fn usb_log(ep:u8, buf:&[u8]) {{ OUT_X[0] = ep +% buf[0]; }}");
    for release in [false, true] {
        let (_, sim) = compile_and_run_ch559(&logger, 100_000, release);
        assert_eq!(sim.memory.xram[0x0100], 20);
    }
}

#[test]
fn issue956_mcs51_return_store_cjne_and_xdata_offset_folding() {
    let src = r#"
        target ch559 : mcs51 {
            space Data  : data  @ 0x08..0x7F;
            space IData : idata @ 0x80..0xFF;
            space XData : xdata @ 0x0000..0x17FF;
            stack IStack @ 0x80..0xFF;
        }

        #[space(XData)]
        static mut RX_BUF: [u8; 16] @ 0x0101;
        #[space(XData)]
        static mut OUT_RES: [u8; 8] @ 0x0120;

        #[inline(never)]
        pub fn classify_and_store(cmd: u8, out_size: &mut u8) -> u8 {
            match cmd {
                0xF1u8 => {
                    *out_size = 2u8;
                    1u8
                }
                0x10u8 => {
                    *out_size = 4u8;
                    2u8
                }
                0x20u8 => {
                    *out_size = 6u8;
                    3u8
                }
                _ => {
                    *out_size = 0u8;
                    0u8
                }
            }
        }

        #[inline(never)]
        pub fn read_plus_one(base: u8) -> u8 {
            RX_BUF[(base as u16) +% 1u16]
        }

        pub fn main() {
            RX_BUF[1] = 0x42u8;
            RX_BUF[4] = 0x99u8;
            OUT_RES[0] = classify_and_store(0xF1u8, &mut OUT_RES[1]);
            OUT_RES[2] = classify_and_store(0x10u8, &mut OUT_RES[3]);
            OUT_RES[4] = classify_and_store(0x20u8, &mut OUT_RES[5]);
            OUT_RES[6] = read_plus_one(0u8);
            OUT_RES[7] = read_plus_one(3u8);
        }
    "#;

    for release in [false, true] {
        let (out, sim) = compile_and_run_ch559(src, 100_000, release);
        assert_eq!(sim.memory.xram[0x0120], 1, "release={release}");
        assert_eq!(sim.memory.xram[0x0121], 2, "release={release}");
        assert_eq!(sim.memory.xram[0x0122], 2, "release={release}");
        assert_eq!(sim.memory.xram[0x0123], 4, "release={release}");
        assert_eq!(sim.memory.xram[0x0124], 3, "release={release}");
        assert_eq!(sim.memory.xram[0x0125], 6, "release={release}");
        assert_eq!(sim.memory.xram[0x0126], 0x42, "release={release}");
        assert_eq!(sim.memory.xram[0x0127], 0x99, "release={release}");

        if release {
            let cs_start = out
                .asm_listing
                .find("\n__fn_classify_and_store:\n")
                .unwrap_or_else(|| {
                    panic!(
                        "__fn_classify_and_store label missing:\n{}",
                        out.asm_listing
                    )
                });
            let cs_rest = &out.asm_listing[cs_start + 1..];
            let cs_end = cs_rest
                .find("\n__fn_read_plus_one:\n")
                .unwrap_or(cs_rest.len());
            let cs_asm = &cs_rest[..cs_end];

            // 1. Direct `mov a, #imm; ret` without `mov r2, ...; mov a, r2`.
            assert!(
                !cs_asm.contains("mov a, r2"),
                "expected direct `mov a, #imm; ret` without `mov a, r2`:\n{cs_asm}"
            );
            // 2. Direct `*out_size = const` without pointer temp copy or dead immediate store.
            assert!(
                cs_asm.matches("mov 0x").count() <= 1,
                "expected no redundant pointer copy or dead immediate store:\n{cs_asm}"
            );
            // 3. `cjne` chain loads `cmd` into A once, not before every `cjne`.
            let cjne_count = cs_asm.matches("cjne a, #").count();
            let mov_a_slot_count = cs_asm
                .lines()
                .filter(|l| l.trim().starts_with("mov a, 0x"))
                .count();
            assert_eq!(cjne_count, 3, "expected 3 cjne arms:\n{cs_asm}");
            assert_eq!(
                mov_a_slot_count, 1,
                "expected cmd loaded into A only once across 3 cjne arms:\n{cs_asm}"
            );

            // 4. `read_plus_one`: folds +1 into static base 0x0101 -> 0x0102 directly.
            let rp_start = out
                .asm_listing
                .find("\n__fn_read_plus_one:\n")
                .expect("__fn_read_plus_one label");
            let rp_rest = &out.asm_listing[rp_start + 1..];
            let rp_end = rp_rest.find("\nmain:\n").unwrap_or(rp_rest.len());
            let rp_asm = &rp_rest[..rp_end];
            assert!(
                rp_asm.contains("add a, #0x02") && rp_asm.contains("addc a, #0x01"),
                "expected +1 folded into static XData base 0x0101 -> 0x0102:\n{rp_asm}"
            );
            assert!(
                !rp_asm.contains("add a, #0x01\n"),
                "expected no separate +1 add before base add:\n{rp_asm}"
            );
        }
    }
}

#[test]
fn issue967_mcs51_mul32_and_widening_mul16x16_use_hardware_mul_ab() {
    let src = r#"
        target ch559 : mcs51 {
            space Data  : data  @ 0x08..0x7F;
            space IData : idata @ 0x80..0xFF;
            space XData : xdata @ 0x0000..0x17FF;
            stack IStack @ 0x80..0xFF;
        }

        #[space(XData)]
        static mut OUT_U32: [u32; 8] @ 0x0140;

        #[inline(never)]
        pub fn mul32_full(a: u32, b: u32) -> u32 {
            a *% b
        }

        #[inline(never)]
        pub fn mul_widen(x: u16, scale: u16) -> u32 {
            (x as u32) *% (scale as u32)
        }

        pub fn main() {
            OUT_U32[0] = mul32_full(0xFFFF_FFFFu32, 0xFFFF_FFFFu32);
            OUT_U32[1] = mul32_full(0x1234_5678u32, 0x9ABC_DEF0u32);
            OUT_U32[2] = mul32_full(0x00FF_00FFu32, 0x00FF_00FFu32);
            OUT_U32[3] = mul32_full(0x8000_0001u32, 0x0001_0003u32);
            OUT_U32[4] = mul_widen(0xFFFFu16, 0xFFFFu16);
            OUT_U32[5] = mul_widen(0x01FFu16, 0x01FFu16);
            OUT_U32[6] = mul_widen(12345u16, 54321u16);
            OUT_U32[7] = mul_widen(0u16, 0xFFFFu16);
        }
    "#;

    let expected: [u32; 8] = [
        0xFFFF_FFFFu32.wrapping_mul(0xFFFF_FFFFu32),
        0x1234_5678u32.wrapping_mul(0x9ABC_DEF0u32),
        0x00FF_00FFu32.wrapping_mul(0x00FF_00FFu32),
        0x8000_0001u32.wrapping_mul(0x0001_0003u32),
        0xFFFFu32 * 0xFFFFu32,
        0x01FFu32 * 0x01FFu32,
        12345u32 * 54321u32,
        0u32,
    ];

    for release in [false, true] {
        let (out, sim) = compile_and_run_ch559(src, 100_000, release);
        for (i, &exp) in expected.iter().enumerate() {
            let base = 0x0140 + i * 4;
            let got = u32::from_le_bytes([
                sim.memory.xram[base],
                sim.memory.xram[base + 1],
                sim.memory.xram[base + 2],
                sim.memory.xram[base + 3],
            ]);
            assert_eq!(got, exp, "OUT_U32[{i}] mismatch (release={release})");
        }
        assert!(
            out.asm_listing.contains("__aun_mul32:")
                && out.asm_listing.contains("__aun_mul16x16_u32:")
                && !out.asm_listing.contains("__m32_lp:"),
            "expected hardware MUL AB helpers without shift-and-add loop:\n{}",
            out.asm_listing
        );
    }
}

#[test]
fn issue1065_eliminates_dead_clock_cfg_iram_frame_spills() {
    let src = r#"
        target ch559 : mcs51 {
            space Data  : data  @ 0x08..0x7F;
            space IData : idata @ 0x80..0xFF;
            space XData : xdata @ 0x0000..0x17FF;
            stack IStack @ 0x80..0xFF;
        }

        const SAFE_MOD: u8 = 0xA1u8;
        const CLOCK_CFG: u8 = 0xB3u8;
        const MASK_SYS_CK_DIV: u8 = 0x1Fu8;

        #[space(XData)]
        static mut OUT_CLK: u8 @ 0x0160;

        #[inline(never)]
        pub fn set_clock_div6() {
            io_out(SAFE_MOD, 0x55u8);
            io_out(SAFE_MOD, 0xAAu8);
            let next_clk: u8 = (io_in(CLOCK_CFG) & (MASK_SYS_CK_DIV ^ 0xFFu8)) | 6u8;
            io_out(CLOCK_CFG, next_clk);
            io_out(SAFE_MOD, 0x00u8);
        }

        pub fn main() {
            set_clock_div6();
            OUT_CLK = io_in(CLOCK_CFG);
        }
    "#;

    // In release mode, eliminating the 3 dead `mov 0xXX, a` frame spills keeps the `CLOCK_CFG`
    // write well inside CH559's hardware SAFE_MOD window so `sim559` latches the new divider (6).
    let (out, sim) = compile_and_run_ch559(src, 100_000, true);
    assert_eq!(
        sim.memory.xram[0x0160] & 0x1F,
        6,
        "expected CLOCK_CFG divider 6 latched inside SAFE_MOD window; got 0x{:02X}\n{}",
        sim.memory.xram[0x0160],
        out.asm_listing
    );

    let fn_start = out
        .asm_listing
        .find("\n__fn_set_clock_div6:\n")
        .expect("__fn_set_clock_div6 label missing");
    let rest = &out.asm_listing[fn_start + 1..];
    let fn_end = rest.find("\nmain:\n").unwrap_or(rest.len());
    let fn_asm = &rest[..fn_end];
    // Must contain zero dead IRAM frame spills (`mov 0x08..0x7F, a`).
    let has_iram_spill = fn_asm.lines().any(|l| {
        let t = l.trim();
        t.starts_with("mov 0x")
            && t.ends_with(", a")
            && u8::from_str_radix(&t[6..8], 16).is_ok_and(|a| a < 0x80)
    });
    assert!(
        !has_iram_spill,
        "issue #1065: unexpected dead IRAM frame spill in set_clock_div6:\n{fn_asm}"
    );
    assert!(
        fn_asm.contains("mov a, 0xB3")
            && fn_asm.contains("anl a, #0xE0")
            && fn_asm.contains("orl a, #0x06")
            && fn_asm.contains("mov 0xB3, a"),
        "expected tight 4-instruction SFR RMW sequence:\n{fn_asm}"
    );
}
