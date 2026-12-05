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
            space Sfr   : sfr   @ 0x80..0xFF;
            space Bit   : bit   @ 0x80..0xFF;
            stack IStack @ 0x80..0xFF;
        }

        static mut REQ: [u8; 8] in XData @ 0x0080;
        static mut OUT_X: [u8; 8] in XData @ 0x0100;

        #[inline(never)]
        #[export_name = "read_u16_le"]
        pub fn read_u16_le(buf: &[u8], off: u8) -> u16 {
            (buf[off] as u16) | ((buf[off +% 1u8] as u16) << 8u16)
        }

        #[inline(never)]
        #[export_name = "dispatch_fwd"]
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
