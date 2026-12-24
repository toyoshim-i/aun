use aun_z80::{CompileOptions, compile_z80_with_options};

#[test]
fn issue900_scalar_leaf_keeps_hl_and_preserves_bc() {
    let src = r#"
        volatile static mut INPUT: u16 @ 0xE000;
        #[inline(never)]
        pub fn ja_str(off: u16) -> u16 { 0x4321u16 +% off }
        #[inline(never)]
        pub fn shr6(v: i16) -> i16 { v >> 6i16 }
        pub fn main() -> u16 { ja_str(INPUT) +% (shr6(INPUT as i16) as u16) }
    "#;
    let prog = aun_front::compile_str(0, src).unwrap();
    let out = compile_z80_with_options(&prog, &[], CompileOptions::release()).unwrap();
    for name in ["ja_str", "shr6"] {
        let body = out
            .asm_listing
            .split(&format!("\n{name}:"))
            .nth(1)
            .unwrap()
            .split("\n\n")
            .next()
            .unwrap();
        assert!(
            !body.contains("ld b, h") && !body.contains("ld c, l") && !body.contains("__aun_ram"),
            "{body}"
        );
    }
}
