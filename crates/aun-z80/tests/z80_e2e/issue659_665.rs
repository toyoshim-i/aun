use super::*;

#[test]
fn issue663_named_bool_short_circuits_remove_dead_io() {
    let p = aun_front::compile_str(
        0,
        r#"
        const OFF: bool = false;
        const ON: bool = true;
        pub fn main() {
            if OFF { io_out(1u8, 2u8); }
            if OFF && io_in(3u8) != 0u8 { io_out(4u8, 5u8); }
            if ON || io_in(6u8) != 0u8 { io_out(7u8, 8u8); }
        }"#,
    )
    .unwrap();
    let out = aun_z80::compile_z80_with_options(&p, &[], CompileOptions::release()).unwrap();
    let asm = out.asm_listing;
    assert_eq!(asm.matches("out (").count(), 1, "{asm}");
    assert!(!asm.contains("in a, ("), "{asm}");
}

#[test]
fn issue661_dynamic_io_uses_allocated_values() {
    let p = aun_front::compile_str(
        0,
        r#"
        volatile static mut PORT: u8;
        volatile static mut DATA: u8;
        pub fn main() {
            PORT = 0xf0u8;
            DATA = 0x35u8;
            let p: u8 = PORT +% 1u8;
            let v: u8 = DATA +% 7u8;
            io_out(p, 0x40u8);
            io_out(p, v);
            let r: u8 = io_in(p);
            DATA = r;
        }"#,
    )
    .unwrap();
    let out = aun_z80::compile_z80_with_options(&p, &[], CompileOptions::release()).unwrap();
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["main"], 0, 500_000);
    assert_eq!(hal.last_tb, 0x3c, "{}", out.asm_listing);
}

pub(super) fn check_pack_effort(
    src: &str,
    compile: impl Fn(&aun_ir::IrProgram, bool) -> Result<aun_z80::LinkOutput, String>,
) {
    // #662: one byte of secondary capacity cannot hold an aligned image.
    let tight = aun_front::compile_str(0, &src.replace("0xD6FF", "0xD600")).unwrap();
    for max in [false, true] {
        let err = compile(&tight, max).expect_err("impossible overlay should fail");
        assert!(err.contains("exceeds"), "{err}");
        assert_eq!(err.contains("--pack-effort=max"), !max, "{err}");
    }
}

#[test]
fn issue664_volatile_word_truncation_preserves_width_without_spilling() {
    let p = aun_front::compile_str(
        0,
        r#"
        extern "asm" {
            volatile static mut _ticks: u16;
            fn _wait(t: u8 in A) clobbers(AF);
        }
        pub fn main() { let t: u8 = _ticks as u8; _wait(t); }
    "#,
    )
    .unwrap();
    let (asm, _, _) = compile_z80_sdasz80("ticks", &p, CompileOptions::release()).unwrap();
    let body = asm.split_once("main:").unwrap().1;
    assert!(
        body.contains("ld hl, (_ticks)")
            && body.contains("ld a, l")
            && !body.contains("push af")
            && !body.contains("__aun_ram"),
        "{asm}"
    );
}
