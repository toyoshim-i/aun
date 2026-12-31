//! `u1`, bit concatenation, carry sums and rotates, with the program all backends share.

use super::*;

const CONCAT: &str = include_str!("../../../aun-ir/testdata/concat.aun");

const TARGET: &str = r#"
target board : z80 {
    space MainRam   @ 0x0100..0x9FFF;
    stack MainStack @ 0x9E00..0x9FFF;
}
"#;

fn check(entry: &str, expected: u16) {
    let src = format!("{TARGET}{CONCAT}\npub fn main() -> u16 {{ {entry}() }}\n");
    for goal in [aun_ir::OptGoal::Speed, aun_ir::OptGoal::Size] {
        let mut prog = aun_front::compile_str(0, &src).expect("front compile");
        prog.opt_goal = goal;
        for mut opts in [CompileOptions::debug(), CompileOptions::release()] {
            for no_shadow_regs in [false, true] {
                opts.no_shadow_regs = no_shadow_regs;
                let out = aun_z80::compile_z80_with_options(&prog, &[], opts.clone())
                    .expect("z80 compile");
                let mut cpu = Z80::new();
                let mut hal = MockHal::default();
                let start = out.code_origin as usize;
                cpu.ram[start..start + out.resident_bin.len()].copy_from_slice(&out.resident_bin);
                if let Some(&init) = out.symbols.get("__aun_startup_init") {
                    cpu.call(&mut hal, init, 0, 500_000);
                }
                cpu.call(&mut hal, out.symbols["main"], 0, 4_000_000);
                assert_eq!(cpu.hl(), expected, "{entry} {goal:?} {no_shadow_regs}");
            }
        }
    }
}

#[test]
fn carry_sums_match_the_interpreter() {
    check("run_carry_sums", 57550);
}

#[test]
fn rotates_match_the_interpreter() {
    check("run_rotates", 26995);
    check("run_rotate_counts", 11932);
    check("run_carry_chains", 63554);
}

#[test]
fn concatenated_places_match_the_interpreter() {
    check("run_concat_places", 26625);
}

/// A carry passed along array bytes uses one `adc`/`sbc` per byte, not two wrapped additions.
#[test]
fn byte_chains_use_the_carry_flag() {
    let src = format!(
        r#"{TARGET}
static mut X: [u8; 4] = [0xF0u8, 0xFFu8, 0x34u8, 0x12u8];
static mut Y: [u8; 4] = [0x20u8, 0x00u8, 0xF0u8, 0x01u8];
#[inline(never)] fn add_all() -> u1 {{
    let mut c: u1 = 0;
    let mut i: u8 = 0;
    while i < 4 {{ {{c, X[i]}} = X[i] + Y[i] + c; i += 1; }}
    c
}}
#[inline(never)] fn sub_all() -> u1 {{
    let mut c: u1 = 0;
    let mut i: u8 = 0;
    while i < 4 {{ {{c, X[i]}} = Y[i] - X[i] - c; i += 1; }}
    c
}}
pub fn main() -> u16 {{
    let a: u1 = add_all();
    let mut r: u16 = (X[0] as u16) ^ ((X[1] as u16) << 4) ^ ((X[2] as u16) << 6) ^ ((X[3] as u16) << 8) ^ ((a as u16) << 15);
    let b: u1 = sub_all();
    r = r ^ (X[0] as u16) ^ ((X[1] as u16) << 4) ^ ((X[2] as u16) << 6) ^ ((X[3] as u16) << 8);
    r ^ ((b as u16) << 14)
}}
"#
    );
    // 0x1234FFF0 + 0x01F00020 = 0x14250010; 0x01F00020 - 0x14250010 = 0xEDCB0010 with a borrow.
    let mix = |v: u32| {
        let b = v.to_le_bytes().map(u16::from);
        b[0] ^ (b[1] << 4) ^ (b[2] << 6) ^ (b[3] << 8)
    };
    let expected = mix(0x1425_0010) ^ mix(0xEDCB_0010) ^ (1 << 14);
    let prog = aun_front::compile_str(0, &src).expect("front compile");
    for opts in [CompileOptions::debug(), CompileOptions::release()] {
        let release = opts.release;
        let out = aun_z80::compile_z80_with_options(&prog, &[], opts).expect("z80 compile");
        if release {
            assert!(out.asm_listing.contains("adc a,"), "{}", out.asm_listing);
            assert!(out.asm_listing.contains("sbc a, d"), "{}", out.asm_listing);
        }
        let mut cpu = Z80::new();
        let mut hal = MockHal::default();
        let start = out.code_origin as usize;
        cpu.ram[start..start + out.resident_bin.len()].copy_from_slice(&out.resident_bin);
        if let Some(&init) = out.symbols.get("__aun_startup_init") {
            cpu.call(&mut hal, init, 0, 500_000);
        }
        cpu.call(&mut hal, out.symbols["main"], 0, 4_000_000);
        assert_eq!(cpu.hl(), expected, "release: {release}");
    }
}

#[test]
fn chained_byte_shifts_feed_carry_into_independent_registers() {
    let src = [
        TARGET,
        r#"
 #[export]
 pub fn pack(line: &[u8; 4], rows: &mut [u8; 3]) {
     let mut x=0u8; let mut y=0u8; let mut z=0u8;
     for k in 0u8..4u8 {
         let mut t: u8 = line[k] << 2u8;
         {x,t} <<= 2; {y,t} <<= 2; {z,t} <<= 2;
     }
     rows[0]=x; rows[1]=y; rows[2]=z;
 }
 fn main() {}
 "#,
    ]
    .concat();
    let mut prog = aun_front::compile_str(0, &src).unwrap();
    prog.opt_goal = aun_ir::OptGoal::Size;
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release()).unwrap();
    let mut cpu = Z80::new();
    let start = out.code_origin as usize;
    cpu.ram[start..start + out.resident_bin.len()].copy_from_slice(&out.resident_bin);
    for seed in 0u8..=255 {
        let input = [seed, !seed, seed.rotate_left(3), seed.wrapping_add(1)];
        cpu.ram[0xa000..0xa004].copy_from_slice(&input);
        cpu.set_de(0xa100);
        cpu.call(&mut MockHal::default(), out.symbols["pack"], 0xa000, 5000);
        let expected = [4, 2, 0].map(|n| input.iter().fold(0u8, |x, t| (x << 2) | ((t >> n) & 3)));
        assert_eq!(cpu.ram[0xa100..0xa103], expected);
    }
    assert!(out.asm_listing.contains("    rl "), "{}", out.asm_listing);
}

#[test]
fn branch_on_unsigned_carry_and_borrow_reuses_flags() {
    let src = [
        TARGET,
        r#"
#[export] #[inline(never)]
pub fn borrow(x:u8, dx:u8, y:u8)->u8 {
    let {b:u1, mut e:u8} = x - y;
    if b == 1 { e = e +% dx; }
    e
}
#[export] #[inline(never)]
pub fn carry(x:u8, dx:u8, y:u8)->u8 {
    let {c:u1, mut e:u8} = x + y;
    if c == 1 { e = e +% dx; }
    e
}
#[export] #[inline(never)]
pub fn pair(w:u16)->u16 {
    let {hi:u8,lo:u8} = w;
    {lo,hi} << 4u16
}
pub fn main()->u16 {
    if borrow(0,5,1)!=4 || borrow(7,5,1)!=6 {return 1;}
    if carry(255,5,1)!=5 || carry(7,5,1)!=8 {return 2;}
    pair(0x3412u16)
}
"#,
    ]
    .concat();
    let mut prog = aun_front::compile_str(0, &src).unwrap();
    prog.opt_goal = aun_ir::OptGoal::Size;
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release()).unwrap();
    let mut cpu = Z80::new();
    let start = out.code_origin as usize;
    cpu.ram[start..start + out.resident_bin.len()].copy_from_slice(&out.resident_bin);
    cpu.call(&mut MockHal::default(), out.symbols["main"], 0, 50000);
    assert_eq!(cpu.hl(), 0x2340, "{}", out.asm_listing);
    for name in ["borrow", "carry"] {
        let body = out
            .asm_listing
            .split_once(&format!("\n{name}:"))
            .unwrap()
            .1
            .split("\n\n")
            .next()
            .unwrap();
        assert!(!body.contains("    cp "), "{body}");
    }
}
