//! Automatic signed lane selection and interpolation regression tests (#658).
#[path = "support/thumb_vm.rs"]
#[allow(dead_code)]
mod thumb_vm;
use aun_arm::{CompileOptions, compile_arm};
use thumb_vm::{StopReason, ThumbVm};

const TARGET: &str = r#"
target pico : arm(cortex_m33) {
    space XipFlash : code @ 0x10000000..0x103FFFFF;
    space SramData : ram @ 0x20010000..0x2007FFFF;
    space ScratchX : state_frame @ 0x20080000..0x200807FF;
    stack Msp @ 0x20080800..0x20080FFF;
}
volatile static mut I: [i32;4] @ 0x20070000;
static mut OUT: [i32;4] @ 0x20071000;
"#;

fn run(bin: &[u8], input: [i32; 4]) -> [i32; 4] {
    let mut vm = ThumbVm::new();
    vm.load_flash(bin);
    for (n, v) in input.into_iter().enumerate() {
        vm.write32(0x20070000 + 4 * n as u32, v as u32);
    }
    assert!(matches!(vm.run(50000), StopReason::HaltLoop(_)));
    std::array::from_fn(|n| vm.read32(0x20071000 + 4 * n as u32) as i32)
}

#[test]
fn dual_signed_products_wrap_and_accumulate() {
    let src = TARGET.to_owned()
        + r#"
    #[inline(never)]
    fn dot(x:i32,y:i32)->i32{
        ((x as i16) as i32) *% ((y as i16) as i32) +% (x >> 16i32) *% (y >> 16i32)
    }
    #[inline(never)]
    fn mac(x:i32,y:i32,z:i32)->i32{
        ((x as i16) as i32) *% ((y as i16) as i32) +% (x >> 16i32) *% (y >> 16i32) +% z
    }
    pub fn main(){
        OUT[0]=dot(I[0],I[1]);
        OUT[1]=mac(I[0],I[1],I[2]);
    }
    "#;
    let prog = aun_front::compile_str(0, &src).unwrap();
    let out = compile_arm(&prog, CompileOptions::release()).unwrap();
    for mnemonic in ["smuad ", "smlad "] {
        assert!(out.asm_listing.contains(mnemonic), "{}", out.asm_listing);
    }
    for (x, y, z) in [
        (0x80008000u32 as i32, 0x80008000u32 as i32, -1),
        (0x7fff8000, -32767, i32::MAX),
        (-1, 0x12345678, i32::MIN),
    ] {
        let dot = ((x as i16 as i32) * (y as i16 as i32)).wrapping_add((x >> 16) * (y >> 16));
        assert_eq!(
            &run(&out.resident_bin, [x, y, z, 0])[..2],
            &[dot, dot.wrapping_add(z)]
        );
    }
}

#[test]
fn cubic_coefficients_match_wrapping_scalar_reference() {
    let src = TARGET.to_owned()
        + r#"
    pub fn main(){
        let a=I[0]; let b=I[1]; let c=I[2]; let d=I[3];
        let c2=a *% 2i32 -% b *% 5i32 +% c *% 4i32 -% d;
        let c3=(d -% a) +% (b -% c) *% 3i32;
        OUT[0]=c2; OUT[1]=c3;
    }
    "#;
    let prog = aun_front::compile_str(0, &src).unwrap();
    let out = compile_arm(&prog, CompileOptions::release()).unwrap();
    assert!(!out.asm_listing.contains("lsl #2"), "{}", out.asm_listing);
    for input in [
        [-32768, 32767, 100, -5],
        [i32::MIN, 0, i32::MAX, 42],
        [0, i32::MAX, i32::MIN, -1],
    ] {
        let [a, b, c, d] = input.map(i64::from);
        assert_eq!(
            &run(&out.resident_bin, input)[..2],
            &[
                (2 * a - 5 * b + 4 * c - d) as i32,
                (d - a + 3 * (b - c)) as i32
            ]
        );
    }
}

#[test]
fn adjacent_halfword_mac_preserves_signed_values() {
    let src = TARGET.to_owned()
        + r#"
    static mut X:[i16;128];
    static mut Y:[i16;128];
    #[inline(never)]
    fn mac(z:i32)->i32 {
        let a=X[0u32] as i32;
        let b=X[1u32] as i32;
        let c=Y[0u32] as i32;
        let d=Y[1u32] as i32;
        a *% c +% b *% d +% z
    }
    pub fn main(){
        X[0]=I[0] as i16;
        X[1]=I[1] as i16;
        Y[0]=I[2] as i16;
        Y[1]=I[3] as i16;
        OUT[0]=mac(I[0]);
    }
    "#;
    let prog = aun_front::compile_str(0, &src).unwrap();
    let out = compile_arm(&prog, CompileOptions::release()).unwrap();
    assert!(out.asm_listing.contains("smlad "), "{}", out.asm_listing);
    for input in [[-32768, 32767, 100, -5], [-32768; 4], [1, -1, -200, 300]] {
        let [a, b, c, d] = input.map(i64::from);
        assert_eq!(run(&out.resident_bin, input)[0], (a * c + b * d + a) as i32);
    }
}

#[test]
fn packed_signed_bytes_ignore_the_other_two_lanes() {
    let src = TARGET.to_owned()
        + r#"
    #[inline(never)]
    fn dot(x:i32,y:i32)->i32{
        ((x as i8) as i32) *% ((y as i8) as i32)
         +% (((x >> 16i32) as i8) as i32) *% (((y >> 16i32) as i8) as i32)
    }
    pub fn main(){OUT[0]=dot(I[0],I[1]);}
    "#;
    let prog = aun_front::compile_str(0, &src).unwrap();
    let out = compile_arm(&prog, CompileOptions::release()).unwrap();
    assert_eq!(
        out.asm_listing.matches("sxtb16 ").count(),
        2,
        "{}",
        out.asm_listing
    );
    assert_eq!(
        run(&out.resident_bin, [0x71ff2380, 0x1280ab7f, 0, 0])[0],
        -128 * 127 + 128
    );
}
