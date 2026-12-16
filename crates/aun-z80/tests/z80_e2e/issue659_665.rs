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
