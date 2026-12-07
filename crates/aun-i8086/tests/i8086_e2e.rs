mod support;

use aun_i8086::{CompileOptions, compile_i8086};
use support::i8086_vm::I8086Vm;

fn compile_src(src: &str, release: bool) -> aun_i8086::I8086Output {
    let ir = aun_front::compile_str(0, src).expect("front-end compile i8086");
    let mut opts = if release {
        CompileOptions::release()
    } else {
        CompileOptions::debug()
    };
    opts.emit_dos_com = true;
    compile_i8086(&ir, opts).expect("compile_i8086 failed")
}

#[test]
fn i8086_e2e_hw_mul_div_far_vram_es_bcd_and_dos_exit() {
    let src = r#"
target dos : i8086 {
    space Code @ 0x0100..0x7FFF;
    space Ram  @ 0x8000..0xEFFF;
    stack Main @ 0xF000..0xFFFE;
}

volatile static mut VGA: [u8; 64000] @ 0xA0000;
static mut OUT: [u16; 4] @ 0x8000;

fn main() {
    let a: u16 = 320;
    let b: u16 = 12;
    OUT[0] = a *% b; // 3840
    OUT[1] = 1000u16 / 7u16; // 142
    OUT[2] = 1000u16 % 7u16; // 6

    let mut score: bcd<4> = 195;
    score = score +% (9 as bcd<4>);
    OUT[3] = score as u16; // 204

    // Far-segment VGA write via automatic `ES = 0xA000` override.
    let idx: u16 = 320u16 *% 10u16 +% 42u16;
    VGA[idx] = 0x2A;
    VGA[0] = 0x0F;

    // x86 I/O port write (e.g., VGA DAC write index 0x03C8).
    io_out(0x03C8u16, 0x01u8);
}
"#;

    let out = compile_src(src, true);
    assert!(
        out.asm_listing.contains("mov ax, 0xA000"),
        "expected automatic ES far segment `0xA000` in listing:\n{}",
        out.asm_listing
    );

    let com = out.dos_com.as_ref().expect("expected DOS .COM output");
    let mut vm = I8086Vm::new_dos_com(com);
    vm.run(100_000).expect("VM execution failed");

    assert_eq!(vm.dos_exit_code, Some(0), "expected clean DOS exit code 0");
    assert_eq!(vm.ram[0xA0000], 0x0F, "expected VGA[0] == 0x0F at 0xA0000");
    assert_eq!(
        vm.ram[0xA0000 + 320 * 10 + 42],
        0x2A,
        "expected VGA[3242] == 0x2A at 0xA0CAA"
    );
    assert!(
        vm.port_writes.contains(&(0x03C8, 0x01)),
        "expected OUT 0x03C8, 0x01 in {:?}",
        vm.port_writes
    );

    assert_eq!(vm.read16(0x1000, 0x8000), 3840);
    assert_eq!(vm.read16(0x1000, 0x8002), 142);
    assert_eq!(vm.read16(0x1000, 0x8004), 6);
    assert_eq!(vm.read16(0x1000, 0x8006), 204);
}

#[test]
fn i8086_e2e_example_dos_vga_sets_mode13h_draws_pixels_and_exits() {
    let src = include_str!("../../../examples/dos_vga.aun");
    let out = compile_src(src, true);
    let com = out.dos_com.as_ref().expect("expected DOS .COM output");
    assert!(com.len() < 4096, "unexpectedly large .COM: {} B", com.len());

    let mut vm = I8086Vm::new_dos_com(com);
    // 320x200 = 64,000 pixels; allow enough steps for full Mode 13h framebuffer render.
    vm.run(15_000_000).expect("dos_vga.com execution failed");

    assert_eq!(
        vm.video_modes,
        vec![0x13, 0x03],
        "expected Mode 13h -> Mode 03h"
    );
    assert_eq!(vm.int16_calls, 1, "expected INT 16h keypress wait");
    assert_eq!(vm.dos_exit_code, Some(0), "expected clean DOS exit code 0");
    // Verify border pixels (bright white = 15) and interior XOR pattern pixels in 0xA0000..0xAF9FF.
    assert_eq!(vm.ram[0xA0000], 15, "top-left border pixel");
    assert_eq!(
        vm.ram[0xA0000 + 199 * 320 + 319],
        15,
        "bottom-right border pixel"
    );
    assert_eq!(
        vm.ram[0xA0000 + 16 * 320 + 16],
        32,
        "interior pixel (16, 16)"
    );
    assert_eq!(
        vm.ram[0xA0000 + 16 * 320 + 20],
        33,
        "interior pixel (20, 16)"
    );
}

#[test]
fn i8086_e2e_saturating_arith_large_and_3byte_returns_and_check() {
    let src = r#"
target dos : i8086 {
    space Code @ 0x0100..0x7FFF;
    space Ram  @ 0x8000..0xEFFF;
    stack Main @ 0xF000..0xFFFE;
}

struct Tri { a: u8, b: u8, c: u8 }
struct Big6 { a: u16, b: u16, c: u16 }

static mut OUT: [u8; 16] @ 0x8100;

fn make_tri(x: u8) -> Tri {
    Tri { a: x, b: x +% 1u8, c: x +% 2u8 }
}

fn make_big(x: u16) -> Big6 {
    Big6 { a: x, b: x +% 0x0100u16, c: x +% 0x0200u16 }
}

fn main() {
    let s1: u8 = 250u8 +| 20u8;      // 255
    let s2: u8 = 5u8 -| 20u8;        // 0
    let s3: u8 = 20u8 *| 20u8;       // 255
    let s4: i8 = 100i8 +| 50i8;      // 127
    let s5: i8 = -100i8 -| 50i8;     // -128
    OUT[0] = s1;
    OUT[1] = s2;
    OUT[2] = s3;
    OUT[3] = s4 as u8;
    OUT[4] = s5 as u8;

    let t: Tri = make_tri(0x40u8);
    OUT[5] = t.a;
    OUT[6] = t.b;
    OUT[7] = t.c;

    let b: Big6 = make_big(0x1234u16);
    OUT[8] = (b.a & 0xFFu16) as u8;
    OUT[9] = (b.a >> 8u16) as u8;
    OUT[10] = (b.b & 0xFFu16) as u8;
    OUT[11] = (b.b >> 8u16) as u8;
    OUT[12] = (b.c & 0xFFu16) as u8;
    OUT[13] = (b.c >> 8u16) as u8;

    assert!(s1 == 255u8);
    OUT[14] = 0x55u8;
}
"#;
    for release in [false, true] {
        let out = compile_src(src, release);
        let com = out.dos_com.as_ref().expect("expected DOS .COM output");
        let mut vm = I8086Vm::new_dos_com(com);
        vm.run(200_000).expect("VM execution failed");
        assert_eq!(vm.dos_exit_code, Some(0), "release={release}");
        let base = 0x10000 + 0x8100;
        assert_eq!(vm.ram[base], 255, "release={release}");
        assert_eq!(vm.ram[base + 1], 0, "release={release}");
        assert_eq!(vm.ram[base + 2], 255, "release={release}");
        assert_eq!(vm.ram[base + 3], 127, "release={release}");
        assert_eq!(vm.ram[base + 4], 0x80, "release={release}");
        assert_eq!(vm.ram[base + 5], 0x40, "release={release}");
        assert_eq!(vm.ram[base + 6], 0x41, "release={release}");
        assert_eq!(vm.ram[base + 7], 0x42, "release={release}");
        assert_eq!(vm.ram[base + 8], 0x34, "release={release}");
        assert_eq!(vm.ram[base + 9], 0x12, "release={release}");
        assert_eq!(vm.ram[base + 10], 0x34, "release={release}");
        assert_eq!(vm.ram[base + 11], 0x13, "release={release}");
        assert_eq!(vm.ram[base + 12], 0x34, "release={release}");
        assert_eq!(vm.ram[base + 13], 0x14, "release={release}");
        assert_eq!(vm.ram[base + 14], 0x55, "release={release}");
    }
}

#[test]
fn i8086_e2e_shift_mask_and_isr_iret() {
    let src = r#"
target dos : i8086 {
    space Code @ 0x0100..0x7FFF;
    space Ram  @ 0x8000..0xEFFF;
    stack Main @ 0xF000..0xFFFE;
    interrupt_controller Pic {
        disable => asm!("cli");
        enable  => asm!("sti");
        source Timer @ vector(0x0020);
    }
}

static mut OUT: [u16; 4] @ 0x8200;

#[interrupt(Timer)]
fn on_timer() {
    OUT[3] = OUT[3] +% 1u16;
}

fn shift_u16(x: u16, s: u8) -> u16 {
    x << (s as u16)
}

fn main() {
    OUT[0] = shift_u16(1u16, 4u8);  // 16
    OUT[1] = shift_u16(1u16, 20u8); // masked: 20 & 15 = 4 -> 16
}
"#;
    let out = compile_src(src, true);
    assert!(
        out.asm_listing.contains("iret") && out.asm_listing.contains("push es"),
        "expected ISR to save registers/ES and return via iret:\n{}",
        out.asm_listing
    );
    let com = out.dos_com.as_ref().expect("expected DOS .COM output");
    let mut vm = I8086Vm::new_dos_com(com);
    vm.run(100_000).expect("VM execution failed");
    assert_eq!(vm.dos_exit_code, Some(0));
    assert_eq!(vm.read16(0x1000, 0x8200), 16);
    assert_eq!(vm.read16(0x1000, 0x8202), 16);
}
