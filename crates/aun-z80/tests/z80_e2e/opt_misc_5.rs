use super::*;

#[test]
fn issue816_fixed_base_volatile_array_walks_hl_across_strided_const_offsets() {
    let src = r#"
#[space(VramAlu)]
volatile static mut GVRAM_ALU: [u8; 16000] @ 0xC000;
static mut _g_p32_base: u8 = 0x10u8;
static mut _g_irq_level: u8 = 0x05u8;

target pc88sr : z80 {
    space MainRam @ 0x0100..0xBFFF;
    stack MainStack @ 0xBF80..0xBFFF;
    bank_group HighWindow @ 0xC000..0xFFFF {
        bank HighMainRam @ 0xC000..0xFFFF;
        bank VramAlu @ 0xC000..0xFFFF requires di;
        default HighMainRam;
        switch(to) {
            HighMainRam => { io_out(0xF5, 0x00); io_out(0xF1, _g_p32_base); }
            VramAlu => { io_out(0xF4, _g_p32_base | 0x40); }
        }
    }
    interrupt_controller Pc88Int {
        disable => asm!("di");
        enable => asm!("ei");
    }
}

#[inline]
fn gvram_off(col: u8, y: u8) -> u16 {
    ((y as u16) *% 80u16) +% (col as u16)
}

#[inline(never)]
pub fn cap_border(col: u8, y: u8) {
    let base: u16 = gvram_off(col, y);
    with bank(VramAlu) {
        io_out(0xF4u8, 0x70u8);
        GVRAM_ALU[base] = 0x0Fu8;
        GVRAM_ALU[base +% 1u16] = 0xFFu8;
        GVRAM_ALU[base +% 2u16] = 0xF0u8;
        let r1: u16 = base +% 80u16;
        GVRAM_ALU[r1] = 0x3Fu8;
        GVRAM_ALU[r1 +% 1u16] = 0xFFu8;
        GVRAM_ALU[r1 +% 2u16] = 0xFCu8;
        let r7: u16 = base +% 560u16;
        GVRAM_ALU[r7] = 0x3Fu8;
        GVRAM_ALU[r7 +% 1u16] = 0xFFu8;
        GVRAM_ALU[r7 +% 2u16] = 0xFCu8;
        let r8: u16 = base +% 640u16;
        GVRAM_ALU[r8] = 0x0Fu8;
        GVRAM_ALU[r8 +% 1u16] = 0xFFu8;
        GVRAM_ALU[r8 +% 2u16] = 0xF0u8;
    }
}

pub fn main() {
    cap_border(5u8, 2u8);
}
"#;
    let mut prog = aun_front::compile_str(0, src).expect("front #816");
    prog.opt_goal = aun_ir::OptGoal::Size;
    let out = aun_z80::compile_z80_with_options(
        &prog,
        &[],
        CompileOptions {
            code_origin: 0x0100,
            ram_base: 0x8000,
            ..CompileOptions::release()
        },
    )
    .expect("z80 #816");
    let cap_asm = out
        .asm_listing
        .split("\ncap_border:\n")
        .nth(1)
        .unwrap()
        .split("\nmain:\n")
        .next()
        .unwrap();
    assert!(
        cap_asm.matches("inc hl").count() >= 8
            && !cap_asm.contains("push ix")
            && !cap_asm.contains("__aun_out_"),
        "issue #816: cap_border should walk HL via `inc hl` and `add hl, de` without IX or outlined recomputation:\n{cap_asm}"
    );
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["__aun_start"], 0, 500_000);
    let base = 0xC000 + 2 * 80 + 5;
    assert_eq!(&cpu.ram[base..base + 3], &[0x0F, 0xFF, 0xF0]);
    assert_eq!(&cpu.ram[base + 80..base + 83], &[0x3F, 0xFF, 0xFC]);
    assert_eq!(&cpu.ram[base + 560..base + 563], &[0x3F, 0xFF, 0xFC]);
    assert_eq!(&cpu.ram[base + 640..base + 643], &[0x0F, 0xFF, 0xF0]);
}
