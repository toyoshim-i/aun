mod support;

use aun_m68k::{CompileOptions, compile_m68k};
use support::m68k_vm::{M68kVm, StopReason};

fn compile_x68k(src: &str) -> aun_m68k::M68kOutput {
    let prog = aun_front::compile_str(0, src).expect("front-end compile failed");
    let mut opts = CompileOptions::release();
    opts.x68k_exec = true;
    opts.code_origin = 0;
    compile_m68k(&prog, opts).expect("m68k codegen failed")
}

#[test]
fn m68k_naked_fn_direct_call_and_fn_ptr_e2e() {
    let src = r#"
target x68000 : m68k {
    space Ram @ 0x000000..0x1FFFFF;
    stack UserStack @ 0x000000..0x003FFF;
}

static mut COUNTER: u32 = 10u32;

#[naked]
pub fn add_and_bump(x: u32 in d0, y: u32 in d1) -> u32 in d0 clobbers(d0, d1, a0) {
    asm!(
        "add.l d1, d0\n",
        "lea {COUNTER}, a0\n",
        "addq.l #1, (a0)\n",
        "rts\n",
    );
}

#[naked]
#[export]
pub fn naked_stub() clobbers() {
    asm!("rts\n");
}

pub fn main() -> u16 {
    let sum: u32 = unsafe { add_and_bump(15u32, 27u32) };
    if sum != 42u32 {
        return 1u16;
    }
    if COUNTER != 11u32 {
        return 2u16;
    }
    let f: extern "asm" fn() = naked_stub;
    if f.addr() == 0u32 {
        return 3u16;
    }
    0u16
}
"#;

    let out = compile_x68k(src);
    let x = out.x68k_x.as_ref().expect("x68k_x output");

    for load_base in [0x0004_0000u32, 0x0008_8000u32] {
        let mut vm = M68kVm::new();
        vm.load_x68k_x(x, load_base).expect("load .X");
        assert_eq!(
            vm.run(500_000),
            StopReason::DosExit(0),
            "load_base=0x{load_base:08X}\n{}",
            out.asm_listing
        );
    }
}

#[test]
fn m68k_x68k_dual_mode_device_driver_header_and_bss_end_e2e() {
    let src = r#"
target x68000 : m68k {
    space Ram @ 0x000000..0x1FFFFF;
    stack UserStack @ 0x000000..0x003FFF;
}

static mut REQ_HDR: u32 = 0xFFFF_FFFFu32;
static mut BSS_BUF: [u8; 32];

fn bss_end() -> u32 {
    let mut addr: u32 = 0u32;
    unsafe {
        asm!("lea __aun_bss_end, a0", out("a0") addr, clobbers(a0));
    }
    addr
}

#[naked]
#[export("__aun_x68k_header")]
pub fn devheader() clobbers() {
    asm!(
        ".long $FFFFFFFF\n",
        ".word $8000\n",
        ".long {dev_strategy}\n",
        ".long {dev_interrupt}\n",
        ".byte $2F, $64, $65, $76, $2F, $65, $6E, $30\n",
        ".byte $45, $74, $68, $44, $42, $53, $44, $72\n",
    );
}

#[export]
fn dev_strategy(req: u32 in a5) {
    REQ_HDR = req;
}

#[isr_entry]
fn dev_interrupt() {
    // Clear .bss using registers only (Uchiguri locals live in .bss, so a loop using
    // RAM locals would zero itself while running under CONFIG.SYS DEVICE=).
    unsafe {
        asm!(
            "lea __aun_bss_base, a0\nlea __aun_bss_end, a1\n__test_bss_lp:\ncmpa.l a1, a0\nbcc __test_bss_done\nclr.b (a0)+\nbra __test_bss_lp\n__test_bss_done:",
            clobbers(a0, a1)
        );
    }
    // Write resident end address (__aun_bss_end) to req->addr (+0x0E) and 0 error (+0x03/+0x04).
    let end: u32 = bss_end();
    let req: u32 = REQ_HDR;
    unsafe {
        asm!(
            "move.l d0, 14(a0)\nmove.b #0, 3(a0)\nmove.b #0, 4(a0)",
            in("a0") req,
            in("d0") end,
            clobbers(a0, d0)
        );
    }
}

pub fn main() {
    let hdr_fn: extern "asm" fn() = devheader;
    let size: u32 = bss_end() -% hdr_fn.addr();
    // Touch BSS_BUF so it is retained.
    BSS_BUF[0u16] = 1u8;
    unsafe {
        asm!(
            "move.w #0, -(sp)\nmove.l d1, -(sp)\n.word $FF31",
            in("d1") size,
            clobbers(d0, d1)
        );
    }
}
"#;

    let out = compile_x68k(src);
    let x = out.x68k_x.as_ref().expect("x68k_x output");

    for load_base in [0x0004_0000u32, 0x0009_2000u32] {
        // Mode 1: Command-line .X execution -> enters at non-zero __aun_start -> _KEEPPR(size, 0).
        let mut vm = M68kVm::new();
        let info = vm.load_x68k_x(x, load_base).expect("load .X");
        assert_eq!(info.entry_addr, 30, "entry_addr should follow 30B header");
        let expected_size = info.text_size + info.data_size + info.bss_size;
        assert_eq!(out.symbols["__aun_bss_end"], expected_size);

        // Verify device driver header at offset 0 is relocated properly.
        assert_eq!(vm.read32(load_base), 0xFFFF_FFFF);
        assert_eq!(vm.read16(load_base + 4), 0x8000);
        let strat_addr = vm.read32(load_base + 6);
        let intr_addr = vm.read32(load_base + 10);
        assert_eq!(strat_addr, load_base + out.symbols["dev_strategy"]);
        assert_eq!(intr_addr, load_base + out.symbols["__fn_dev_interrupt"]);
        let mut sig = [0u8; 16];
        for (i, b) in sig.iter_mut().enumerate() {
            *b = vm.read8(load_base + 14 + i as u32);
        }
        assert_eq!(&sig, b"/dev/en0EthDBSDr");

        assert_eq!(
            vm.run(500_000),
            StopReason::DosKeeppr(expected_size, 0),
            "load_base=0x{load_base:08X}\n{}",
            out.asm_listing
        );

        // Mode 2: CONFIG.SYS DEVICE= simulation (skip __aun_start; call strategy(a5=req) then interrupt).
        let mut vm2 = M68kVm::new();
        let info2 = vm2.load_x68k_x(x, load_base).expect("load .X");
        let req_ptr = load_base + info2.text_size + info2.data_size + info2.bss_size + 0x100;
        // Pre-fill error bytes with non-zero to verify dev_interrupt clears them.
        vm2.write8(req_ptr + 3, 0x70);
        vm2.write8(req_ptr + 4, 0x0D);
        // Call strategy(a5 = req_ptr) with sentinel return PC.
        let sentinel = 0x0000_0004u32;
        vm2.a[5] = req_ptr;
        vm2.push32(sentinel);
        vm2.pc = vm2.read32(load_base + 6);
        for _ in 0..10_000 {
            if vm2.pc == sentinel {
                break;
            }
            let _ = vm2.run(1);
        }
        assert_eq!(vm2.pc, sentinel, "dev_strategy did not return");
        // Call interrupt() with foreign a5.
        vm2.a[5] = 0xDEAD_BEEF;
        vm2.push32(sentinel);
        vm2.pc = vm2.read32(load_base + 10);
        for _ in 0..100_000 {
            if vm2.pc == sentinel {
                break;
            }
            let _ = vm2.run(1);
        }
        assert_eq!(vm2.pc, sentinel, "dev_interrupt did not return");
        assert_eq!(vm2.a[5], 0xDEAD_BEEF, "dev_interrupt must preserve a5");
        assert_eq!(vm2.read8(req_ptr + 3), 0);
        assert_eq!(vm2.read8(req_ptr + 4), 0);
        let reported_end = vm2.read32(req_ptr + 14);
        assert_eq!(
            reported_end,
            load_base + info2.text_size + info2.data_size + info2.bss_size
        );
    }
}

#[test]
fn m68k_register_bound_trap_and_external_strategy_e2e() {
    let src = r#"
target x68000 : m68k {
    space Ram @ 0x000000..0x1FFFFF;
    stack UserStack @ 0x000000..0x003FFF;
}

static mut LAST_CMD: i32 = 0i32;
static mut LAST_ARG: u32 = 0u32;
static mut REQ_HDR: u32 = 0xFFFF_FFFFu32;

#[interrupt]
fn trap_entry(cmd: i32 in d0, args: u32 in a0) -> i32 in d0 {
    LAST_CMD = cmd;
    LAST_ARG = args;
    if cmd == 0i32 {
        return 0x100i32;
    }
    cmd +% (args as i32)
}

#[export]
fn dev_strategy(req: u32 in a5) {
    REQ_HDR = req;
}

fn dos_intvcs(vec: u16, handler: u32) {
    unsafe {
        asm!(
            "move.l d2, -(sp)\nmove.w d1, -(sp)\n.word $FF25\naddq.l #6, sp",
            in("d1") vec,
            in("d2") handler,
            clobbers(d0, d1, d2)
        );
    }
}

pub fn main() -> u16 {
    let h_trap: fn(i32, u32) -> i32 = trap_entry;
    dos_intvcs(0x0020u16, h_trap.addr());

    // Invoke `trap #0` with caller a5 clobbered to a foreign value and verify d0 return + a5/a0 preservation.
    let mut res: i32 = 0i32;
    let mut saved_a5: u32 = 0u32;
    let mut saved_a0: u32 = 0u32;
    unsafe {
        asm!(
            "trap #0",
            in("d0") 4i32,
            in("a0") 0x0000_0026u32,
            in("a5") 0xCAFE_BABEu32,
            out("d0") res,
            out("a5") saved_a5,
            out("a0") saved_a0,
            clobbers(d0, a0, a5)
        );
    }
    if res != 0x2Ai32 {
        return 1u16;
    }
    if saved_a5 != 0xCAFE_BABEu32 || saved_a0 != 0x0000_0026u32 {
        return 2u16;
    }
    if LAST_CMD != 4i32 || LAST_ARG != 0x0000_0026u32 {
        return 3u16;
    }

    // Invoke `dev_strategy(req in a5)` as an OS callback with foreign `a5` and verify `REQ_HDR` + `a5` preservation.
    let h_strat: fn(u32) = dev_strategy;
    let mut strat_a5: u32 = 0u32;
    unsafe {
        asm!(
            "jsr (a0)",
            in("a0") h_strat.addr(),
            in("a5") 0x0005_4320u32,
            out("a5") strat_a5,
            clobbers(a0, a5)
        );
    }
    if strat_a5 != 0x0005_4320u32 {
        return 4u16;
    }
    if REQ_HDR != 0x0005_4320u32 {
        return 5u16;
    }
    0u16
}
"#;

    let out = compile_x68k(src);
    let x = out.x68k_x.as_ref().expect("x68k_x output");

    for load_base in [0x0004_0000u32, 0x0008_8000u32] {
        let mut vm = M68kVm::new();
        vm.load_x68k_x(x, load_base).expect("load .X");
        assert_eq!(
            vm.run(500_000),
            StopReason::DosExit(0),
            "load_base=0x{load_base:08X}\n{}",
            out.asm_listing
        );
    }
}

#[test]
fn bare_vector_enters_bound_handler_without_a_second_save_frame() {
    let src = r#"
 target device : m68k {
     space Rom @ 0x000000..0x03FFFF;
     space Ram @ 0xFF0000..0xFFF7FF;
     stack Ssp @ 0xFFF800..0xFFFFFE;
     interrupt_controller Int {
         disable => asm!("ori.w #$0700, sr");
         enable => asm!("andi.w #$F8FF, sr");
         source VBlank @ vector(0x0078);
     }
 }
 #[interrupt(VBlank)]
 fn vblank(x:u32 in a5)->u32 in d3 { x }
 pub fn main() {}
 "#;
    let prog = aun_front::compile_str(0, src).unwrap();
    let out = compile_m68k(&prog, CompileOptions::release()).unwrap();
    assert!(
        out.asm_listing.contains("__aun_irq6:\n    jmp __fn_vblank"),
        "{}",
        out.asm_listing
    );
    let body = out
        .asm_listing
        .split_once("__fn_vblank:")
        .unwrap()
        .1
        .split_once("    rte")
        .unwrap()
        .0;
    assert!(
        body.contains("d0-d2/d4-d7/a0-a6") && body.contains("move.l d0, d3"),
        "{body}"
    );
}

#[test]
fn custom_export_has_a_separate_stack_and_frame_context() {
    let src = r#"
 target x68000 : m68k {space Ram @ 0x000000..0x1FFFFF;}
 static mut G:u32;
 #[inline(never)]
 fn shared(a:u32)->u32 {a +% 1}
 #[export]
 fn callback(x:u32 in a5) { G=shared(x); }
 pub fn main() { G=shared(G); }
 "#;
    let prog = aun_front::compile_str(0, src).unwrap();
    let mut opts = CompileOptions::debug();
    opts.x68k_exec = true;
    opts.code_origin = 0;
    let err = compile_m68k(&prog, opts).unwrap_err();
    assert!(err.contains("shared"), "{err}");
}
