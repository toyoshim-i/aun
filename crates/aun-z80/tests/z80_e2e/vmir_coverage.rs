//! Phase 5.2 VMIR instruction-selection coverage & runtime verification tests on the Z80 VM.
//!
//! Exercises high-frequency MIR constructs lowered through VMIR (with explicit shadow opt-in,
//! default-ON shadow regs, and `--no-shadow-regs` parity):
//! - `#877` `sp_xor8_fast` with `#[requires(bank(...), di)]` and volatile/fixed-address MMIO
//! - `fixed<i16, 8>` / `fixed<u16, 8>` / `fixed<i8, 4>` arithmetic, casts, and signed 16-bit compares
//! - Saturating `+|` / `-|` / `*|` across `u8`/`i8`/`u16`/`i16`, `Select`, `i8 -> i16` sext, `-> bool`
//! - Non-power-of-two `Mul`/`Div`/`Rem` (verifying `RuntimeNeeds::record_vmir_fn`), extended const
//!   and runtime `Djnz` shifts, and 16-bit `Neg`/`Not`
//! - `byte_copy_loops -> ldir`, short/long `MemSet`, `MemFill`, `BitCount` (`ctz`/`clz`),
//!   `StateTag`, dynamic `PortIn`/`PortOut` (`in a, (c)` / `out (c), a`), and `ExAf` `F`-flag safety.

use super::*;

fn run_z80_main(out: &aun_z80::LinkOutput) -> (Z80, MockHal) {
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    let entry = out
        .symbols
        .get("__aun_start")
        .or_else(|| out.symbols.get("main"))
        .copied()
        .expect("entry symbol");
    cpu.call(&mut hal, entry, 0, 500_000);
    (cpu, hal)
}

#[test]
fn vmir_phase52_sp_xor8_fast_with_bank_di_and_volatile_mmio_parity() {
    let src = r#"
target pc88 : z80 {
    space MainRam @ 0x0100..0x7FFF;
    stack MainStack @ 0x8F00..0x8FFF;
    bank_group HighWin @ 0xC000..0xFFFF {
        bank HighMainRam @ 0xC000..0xFFFF;
        bank VramAlu @ 0xC000..0xFFFF requires di;
        default HighMainRam;
        switch(to) {
            HighMainRam => { io_out(0xF5, 0x00); }
            VramAlu => { io_out(0xF4, 0x01); }
        }
    }
}

static mut VRAM: [u8; 700] @ 0xC000;
static mut DELTA: [u8; 16] @ 0x9000;

#[inline(never)]
#[allow_regs(AF', BC', DE', HL')]
#[requires(bank(VramAlu), di)]
fn sp_xor8_fast(g_in: u16, p_in: u16, fm_in: u8) -> u16 {
    let mut g: u16 = g_in;
    let mut p: u16 = p_in;
    let mut fm: u8 = fm_in;
    unsafe {
        for _k in 0u8..8u8 {
            if (fm & 0x80u8) != 0u8 {
                let cur: u8 = mem_read_u8(g);
                let pat: u8 = mem_read_u8(p);
                mem_write_u8(g, cur ^ pat);
                p = p +% 1u16;
            }
            fm = fm << 1u8;
            g = g +% 80u16;
        }
    }
    p
}

pub fn main() -> u16 {
    for r in 0u8..8u8 {
        VRAM[(r as u16) * 80u16] = 0xA0u8 +% r;
    }
    DELTA[0] = 0x0Fu8;
    DELTA[1] = 0xF0u8;
    DELTA[2] = 0x55u8;
    let mut p_end: u16 = 0u16;
    with bank(VramAlu) {
        p_end = sp_xor8_fast(0xC000u16, 0x9000u16, 0xA1u8);
    }
    p_end
}
"#;
    let mut prog = aun_front::compile_str(0, src).expect("front #877 sp_xor8_fast");
    prog.opt_goal = aun_ir::OptGoal::Speed;
    let opts_def = CompileOptions {
        code_origin: 0x0100,
        ram_base: 0x8000,
        ..CompileOptions::release()
    };
    let out_def =
        aun_z80::compile_z80_with_options(&prog, &[], opts_def.clone()).expect("z80 default");
    let opts_no = CompileOptions {
        no_shadow_regs: true,
        ..opts_def
    };
    let out_no = aun_z80::compile_z80_with_options(&prog, &[], opts_no).expect("z80 no-shadow");

    for (tag, out) in [("default", &out_def), ("no-shadow", &out_no)] {
        let (cpu, hal) = run_z80_main(out);
        assert_eq!(cpu.hl(), 0x9003, "{tag}: p_end mismatch");
        assert!(
            !hal.in_crit,
            "{tag}: BankExit must restore HighMainRam (port 0xF5)"
        );
        // Rows 0, 2, 7 XORed with DELTA[0..3]; other rows unchanged.
        assert_eq!(cpu.ram[0xC000], 0xA0 ^ 0x0F, "{tag}: row 0");
        assert_eq!(cpu.ram[0xC000 + 80], 0xA1, "{tag}: row 1");
        assert_eq!(cpu.ram[0xC000 + 160], 0xA2 ^ 0xF0, "{tag}: row 2");
        assert_eq!(cpu.ram[0xC000 + 560], 0xA7 ^ 0x55, "{tag}: row 7");
    }
}

#[test]
fn vmir_phase52_fixed_point_and_signed16_compares_execute_exact() {
    let src = r#"
static mut POS: [fixed<i16, 8>; 4] = [0.0; 4];
static mut VEL: [fixed<i16, 8>; 4] = [0.0; 4];
static mut SCALE: [fixed<i8, 4>; 4] = [0.0; 4];

#[inline(never)]
#[allow_regs(AF', BC', DE', HL')]
fn step_physics(n: u8, drag: fixed<i16, 8>, lo_lim: i16, hi_lim: i16) -> i16 {
    let mut sum_int: i16 = 0i16;
    for i in 0u8..n {
        let mut p: fixed<i16, 8> = POS[i];
        let mut v: fixed<i16, 8> = VEL[i];
        let s: fixed<i8, 4> = SCALE[i];
        // Fixed * Fixed (Q8.8) + Fixed<i8,4> -> Fixed<i16,8> cast + signed compares
        let v_damped: fixed<i16, 8> = v * drag;
        let boost: fixed<i16, 8> = s as fixed<i16, 8>;
        v = v_damped +% boost;
        p = p +% v;
        let pi: i16 = p as i16;
        if pi < lo_lim {
            p = lo_lim as fixed<i16, 8>;
            v = 0.0 -% v;
        } else if pi >= hi_lim {
            p = hi_lim as fixed<i16, 8>;
            v = 0.0 -% v;
        }
        // Aligned high-byte and zero signed 16-bit compares
        let raw_p: i16 = p as i16;
        if raw_p < 0i16 {
            sum_int = sum_int -% 1i16;
        }
        if raw_p >= 4i16 {
            sum_int = sum_int +% 2i16;
        }
        POS[i] = p;
        VEL[i] = v;
        sum_int = sum_int +% (p as i16);
    }
    sum_int
}

pub fn main() -> i16 {
    POS[0] = 1.5;
    VEL[0] = 2.0;
    SCALE[0] = 0.5;
    POS[1] = -2.0;
    VEL[1] = -1.0;
    SCALE[1] = -0.5;
    POS[2] = 5.0;
    VEL[2] = 1.0;
    SCALE[2] = 0.25;
    step_physics(3u8, 0.5, -2i16, 5i16)
}
"#;
    let prog = aun_front::compile_str(0, src).expect("front fixed physics");
    let opts_def = CompileOptions {
        code_origin: 0x0100,
        ram_base: 0x8000,
        ..CompileOptions::release()
    };
    let out_def =
        aun_z80::compile_z80_with_options(&prog, &[], opts_def.clone()).expect("z80 default");
    let out_no = aun_z80::compile_z80_with_options(
        &prog,
        &[],
        CompileOptions {
            no_shadow_regs: true,
            ..opts_def
        },
    )
    .expect("z80 no-shadow");

    // Expected exact Q8.8 arithmetic:
    // i=0: v = 2.0*0.5 + 0.5 = 1.5; p = 1.5 + 1.5 = 3.0 -> pi=3; raw_p=3 (<0? no, >=4? no) -> sum += 3
    // i=1: v = -1.0*0.5 + (-0.5) = -1.0; p = -2.0 + (-1.0) = -3.0 -> pi=-3 < -2 => p=-2.0; raw_p=-2 (<0 => -1) -> sum += -3
    // i=2: v = 1.0*0.5 + 0.25 = 0.75; p = 5.0 + 0.75 = 5.75 -> pi=5 >= 5 => p=5.0; raw_p=5 (>=4 => +2) -> sum += 7
    // Total sum_int = 3 - 3 + 7 = 7
    for (tag, out) in [("default", &out_def), ("no-shadow", &out_no)] {
        let (cpu, _) = run_z80_main(out);
        assert_eq!(
            cpu.hl() as i16,
            7i16,
            "{tag}: fixed physics sum_int mismatch"
        );
    }
}

#[test]
fn vmir_phase52_saturating_select_sext_and_bool_cast_execute_exact() {
    let src = r#"
static mut A8: [u8; 4] = [250u8, 10u8, 0u8, 200u8];
static mut B8: [u8; 4] = [20u8, 25u8, 5u8, 100u8];
static mut S8: [i8; 4] = [120i8, -120i8, -5i8, 40i8];
static mut T8: [i8; 4] = [30i8, -30i8, 10i8, -120i8];
static mut A16: [u16; 4] = [65530u16, 5u16, 1000u16, 0xFFFFu16];
static mut B16: [u16; 4] = [100u16, 20u16, 1000u16, 1u16];
static mut S16: [i16; 4] = [32700i16, -32700i16, 500i16, -1000i16];
static mut T16: [i16; 4] = [200i16, -200i16, -600i16, 32700i16];

#[inline(never)]
#[allow_regs(AF', BC', DE', HL')]
fn verify_all() -> u8 {
    let mut ok: u8 = 1u8;
    // u8 saturating +|, -|, *|
    if (A8[0] +| B8[0]) != 255u8 { ok = 0u8; }
    if (A8[1] -| B8[1]) != 0u8 { ok = 0u8; }
    if (A8[3] *| B8[3]) != 255u8 { ok = 0u8; }
    if (A8[1] *| B8[2]) != 50u8 { ok = 0u8; }

    // i8 saturating +|, -|, *| and i8 -> i16 sign extension
    let i8_min: i8 = -127i8 -% 1i8;
    if (S8[0] +| T8[0]) != 127i8 { ok = 0u8; }
    if (S8[1] +| T8[1]) != i8_min { ok = 0u8; }
    if (S8[0] -| T8[1]) != 127i8 { ok = 0u8; }
    if (S8[1] -| T8[0]) != i8_min { ok = 0u8; }
    if (S8[0] *| T8[0]) != 127i8 { ok = 0u8; }
    if (S8[0] *| T8[1]) != i8_min { ok = 0u8; }
    let ext_neg: i16 = S8[2] as i16;
    if ext_neg != -5i16 { ok = 0u8; }

    // u16 saturating +|, -|, *|
    if (A16[0] +| B16[0]) != 65535u16 { ok = 0u8; }
    if (A16[1] -| B16[1]) != 0u16 { ok = 0u8; }
    if (A16[2] *| B16[2]) != 65535u16 { ok = 0u8; }
    if (A16[1] *| B16[1]) != 100u16 { ok = 0u8; }

    // i16 saturating +|, -|, *|
    let i16_min: i16 = -32767i16 -% 1i16;
    if (S16[0] +| T16[0]) != 32767i16 { ok = 0u8; }
    if (S16[1] +| T16[1]) != i16_min { ok = 0u8; }
    if (S16[0] -| T16[1]) != 32767i16 { ok = 0u8; }
    if (S16[1] -| T16[0]) != i16_min { ok = 0u8; }
    if (S16[2] *| T16[2]) != i16_min { ok = 0u8; }

    // -> bool conversions on non-zero/zero u8 and u16 + branchless Select pattern
    let mut bool_sum: u8 = 0u8;
    for i in 0u8..4u8 {
        let b8: bool = A8[i] != 0u8;
        let b16: bool = A16[i] != 0u16;
        let pick: u8 = if b8 && b16 { 3u8 } else { 1u8 };
        bool_sum = bool_sum +% pick;
    }
    // i=0,1,3: both nz (3*3=9); i=2: A8[2]==0 (1) => 10
    if bool_sum != 10u8 { ok = 0u8; }
    ok
}

pub fn main() -> u8 {
    verify_all()
}
"#;
    let prog = aun_front::compile_str(0, src).expect("front saturating/sext/bool");
    let opts = CompileOptions {
        code_origin: 0x0100,
        ram_base: 0x8000,
        ..CompileOptions::release()
    };
    let out = aun_z80::compile_z80_with_options(&prog, &[], opts).expect("z80 compile");
    let (cpu, _) = run_z80_main(&out);
    assert_eq!(
        cpu.a, 1u8,
        "saturating/sext/bool verification failed:\n{}",
        out.asm_listing
    );
}

#[test]
fn vmir_phase52_mul_div_rem_shifts_neg16_and_runtime_needs_emit_helpers() {
    let src = r#"
static mut X8: [u8; 4] = [37u8, 13u8, 250u8, 7u8];
static mut Y8: [u8; 4] = [5u8, 3u8, 11u8, 9u8];
static mut SX8: [i8; 4] = [-37i8, 42i8, -100i8, 19i8];
static mut SY8: [i8; 4] = [5i8, -6i8, -7i8, 4i8];
static mut X16: [u16; 4] = [1234u16, 0x1234u16, 50000u16, 300u16];
static mut Y16: [u16; 4] = [17u16, 23u16, 97u16, 13u16];
static mut SX16: [i16; 4] = [-1234i16, 4096i16, -25600i16, 777i16];
static mut SY16: [i16; 4] = [17i16, -13i16, -33i16, 11i16];
static mut SH: [u8; 4] = [0u8, 3u8, 7u8, 11u8];

#[inline(never)]
#[allow_regs(AF', BC', DE', HL')]
fn check_arith_and_shifts() -> u8 {
    let mut ok: u8 = 1u8;
    // Runtime Mul / Div / Rem (8-bit and 16-bit, signed and unsigned)
    if (X8[0] *% Y8[0]) != 185u8 { ok = 0u8; }
    if (X8[0] / Y8[0]) != 7u8 || (X8[0] % Y8[0]) != 2u8 { ok = 0u8; }
    if (SX8[0] / SY8[0]) != -7i8 || (SX8[0] % SY8[0]) != -2i8 { ok = 0u8; }
    if (SX8[2] / SY8[2]) != 14i8 || (SX8[2] % SY8[2]) != -2i8 { ok = 0u8; }
    if (X16[0] *% Y16[0]) != 20978u16 { ok = 0u8; }
    if (X16[0] / Y16[0]) != 72u16 || (X16[0] % Y16[0]) != 10u16 { ok = 0u8; }
    if (SX16[0] / SY16[0]) != -72i16 || (SX16[0] % SY16[0]) != -10i16 { ok = 0u8; }

    // 16-bit Neg / Not
    let neg_v: i16 = -SX16[0];
    if neg_v != 1234i16 { ok = 0u8; }
    let not_v: u16 = !X16[1];
    if not_v != 0xEDCB_u16 { ok = 0u8; }

    // Extended constant 16-bit shifts (<< 7, << 8, << 12, >> 5, >> 7, >> 9, signed >> 5, >> 12)
    let v: u16 = X16[1]; // 0x1234
    if (v << 7u16) != (0x1234u16 << 7u16) { ok = 0u8; }
    if (v << 8u16) != 0x3400u16 { ok = 0u8; }
    if (v << 12u16) != 0x4000u16 { ok = 0u8; }
    if (v >> 5u16) != (0x1234u16 >> 5u16) { ok = 0u8; }
    if (v >> 7u16) != (0x1234u16 >> 7u16) { ok = 0u8; }
    if (v >> 9u16) != (0x1234u16 >> 9u16) { ok = 0u8; }
    let sv: i16 = SX16[2]; // -25600
    if (sv >> 5i16) != (-25600i16 >> 5i16) { ok = 0u8; }
    if (sv >> 12i16) != (-25600i16 >> 12i16) { ok = 0u8; }

    // Runtime Djnz shifts (u8 and u16, including shift == 0!)
    let mut r_acc: u16 = 0u16;
    for i in 0u8..4u8 {
        let s: u8 = SH[i];
        let u8_s: u8 = X8[1] << (s & 7u8);
        let u16_l: u16 = X16[1] << (s as u16);
        let u16_r: u16 = X16[1] >> (s as u16);
        r_acc = r_acc ^ (u8_s as u16) ^ u16_l ^ u16_r;
    }
    // Reference XOR computed across s = 0, 3, 7, 11:
    // s=0: 13 ^ 0x1234 ^ 0x1234 = 13
    // s=3: (13<<3=104) ^ (0x1234<<3=0x91A0) ^ (0x1234>>3=0x0246) = 0x938E
    // s=7: (13<<7=0x80) ^ (0x1234<<7=0x1A00) ^ (0x1234>>7=0x0024) = 0x1AA4
    // s=11 (s&7=3): (13<<3=104) ^ (0x1234<<11=0xA000) ^ (0x1234>>11=0x0002) = 0xA06A
    let exp_acc: u16 = 13u16 ^ 0x938Eu16 ^ 0x1AA4u16 ^ 0xA06Au16;
    if r_acc != exp_acc { ok = 0u8; }
    ok
}

pub fn main() -> u8 {
    check_arith_and_shifts()
}
"#;
    let prog = aun_front::compile_str(0, src).expect("front mul/div/shifts");
    let opts = CompileOptions {
        code_origin: 0x0100,
        ram_base: 0x8000,
        ..CompileOptions::release()
    };
    let out = aun_z80::compile_z80_with_options(&prog, &[], opts).expect("z80 compile");
    let (cpu, _) = run_z80_main(&out);
    assert_eq!(
        cpu.a, 1u8,
        "mul/div/rem/shift runtime check failed:\n{}",
        out.asm_listing
    );
}

#[test]
fn vmir_phase52_ldir_copy_memset_bitcount_state_tag_and_dynamic_ports() {
    let src = r#"
static mut SRC_BUF: [u8; 24] = [0u8; 24];
static mut DST_BUF: [u8; 24] = [0u8; 24];
static mut SMALL_BUF: [u8; 8] = [0u8; 8];
static mut BIG_BUF: [u8; 20] = [0u8; 20];
static mut PORT_NUM: u8 = 0xF1u8;

machine Mode {
    state Idle {}
    state Active {}
    initial Idle;
    transitions {
        Idle -> Active;
        Active -> Idle;
    }
}
static mut M: Mode;

#[inline(never)]
fn toggle_mode() {
    match M {
        Idle(s) => s.transit(Active {}),
        Active(s) => s.transit(Idle {}),
    }
}

#[inline(never)]
#[allow_regs(AF', BC', DE', HL')]
fn exercise_ops(port: u8, mask: u8, mask16: u16) -> u8 {
    // Byte-copy loop -> LDIR
    for i in 0u8..24u8 {
        DST_BUF[i] = SRC_BUF[i];
    }
    // Short MemSet (< 16B -> djnz) and long MemSet (>= 16B -> ldir)
    SMALL_BUF = [0x3Cu8; 8];
    BIG_BUF = [0xA5u8; 20];
    // Dynamic PortOut / PortIn (`out (c), a` / `in a, (c)`)
    let mut dummy_in: u8 = 0u8;
    unsafe {
        io_out(port, 0x42u8);
        dummy_in = io_in(port);
    }
    // BitCount (ctz/clz u8 & u16) + StateTag
    let c1: u8 = ctz(mask);
    let c2: u8 = clz(mask16);
    let tag: u8 = if is_state!(M, Mode::Active) { 10u8 } else { 20u8 };
    c1 +% c2 +% tag +% dummy_in
}

pub fn main() -> u8 {
    M = Mode::new();
    for i in 0u8..24u8 {
        SRC_BUF[i] = 0x10u8 +% i;
    }
    toggle_mode();
    let res: u8 = exercise_ops(PORT_NUM, 0x18u8, 0x0200u16);
    // ctz(0x18) = 3, clz(0x0200) = 6, M is Active => tag=10, dummy_in=0 => res = 19
    if res != 19u8 { return 0u8; }
    if DST_BUF[0] != 0x10u8 || DST_BUF[23] != 0x27u8 { return 0u8; }
    if SMALL_BUF[0] != 0x3Cu8 || SMALL_BUF[7] != 0x3Cu8 { return 0u8; }
    if BIG_BUF[0] != 0xA5u8 || BIG_BUF[19] != 0xA5u8 { return 0u8; }
    1u8
}
"#;
    let prog = aun_front::compile_str(0, src).expect("front ops");
    let opts = CompileOptions {
        code_origin: 0x0100,
        ram_base: 0x8000,
        ..CompileOptions::release()
    };
    let out = aun_z80::compile_z80_with_options(&prog, &[], opts).expect("z80 compile");
    assert!(
        out.asm_listing.contains("out (c), a") && out.asm_listing.contains("in a, (c)"),
        "expected dynamic port `out (c), a` and `in a, (c)`:\n{}",
        out.asm_listing
    );
    assert!(
        out.asm_listing.contains("ldir"),
        "expected `ldir` for byte copy / long memset:\n{}",
        out.asm_listing
    );
    let (cpu, hal) = run_z80_main(&out);
    assert_eq!(cpu.a, 1u8, "ops runtime check failed:\n{}", out.asm_listing);
    assert_eq!(
        hal.last_tb, 0x42,
        "dynamic out (c), a to port 0xF1 must deliver 0x42 to MockHal"
    );
    assert!(hal.irq_enabled, "MockHal port 0xF1 must mark irq_enabled");
}

#[test]
fn vmir_phase52_ex_af_preserves_producer_flags_across_shadow_moves_and_condjump() {
    // Regression test for shadow_bank.rs F-flag bank tracking:
    // A loop that rotates 3 live 8-bit values (one in A') while decrementing a counter in Main A
    // must never test F' after `ex af, af'` when the loop condition was computed in Main F.
    let src = r#"
static mut R_A: u8 = 0u8;
static mut R_B: u8 = 0u8;
static mut R_C: u8 = 0u8;
static mut R_N: u8 = 0u8;

#[inline(never)]
#[allow_regs(AF', BC', DE', HL')]
fn rot3_loop() -> u16 {
    let mut a: u8 = R_A;
    let mut b: u8 = R_B;
    let mut c: u8 = R_C;
    let mut n: u8 = R_N;
    while n > 0u8 {
        let t: u8 = a;
        a = b;
        b = c;
        c = t;
        n = n -% 1u8;
    }
    ((a as u16) << 8u16) | ((b as u16) << 4u16) | (c as u16)
}

pub fn main() -> u8 {
    for n in 0u8..=6u8 {
        R_A = 1u8;
        R_B = 2u8;
        R_C = 3u8;
        R_N = n;
        let got: u16 = rot3_loop();
        let m: u8 = n % 3u8;
        let exp: u16 = if m == 0u8 {
            0x0123u16
        } else if m == 1u8 {
            0x0231u16
        } else {
            0x0312u16
        };
        if got != exp {
            return 0u8;
        }
    }
    1u8
}
"#;
    let prog = aun_front::compile_str(0, src).expect("front rot3");
    let opts = CompileOptions {
        code_origin: 0x0100,
        ram_base: 0x8000,
        ..CompileOptions::release()
    };
    let out = aun_z80::compile_z80_with_options(&prog, &[], opts).expect("z80 rot3");
    let (cpu, _) = run_z80_main(&out);
    assert_eq!(
        cpu.a, 1u8,
        "ExAf F-flag preservation failed:\n{}",
        out.asm_listing
    );
}

#[test]
fn issue1012_vmir_resident_to_overlay_direct_call_resolves_overlay_address() {
    // Regression test for #1012: a Resident VMIR-compiled function calling a child overlay
    // function directly must resolve the target via resolved_overlay_syms / pass1_placeholders
    // rather than emitting an unresolved overlay symbol into the Resident binary.
    let src = r#"
target pc88 : z80 {
    space MainRam @ 0x0100..0x7FFF;
    stack MainStack @ 0xF000..0xF0FF;
    on_swap(ops: &const [LoadOp]) => app_swap(ops);
}

fn app_swap(_ops: &const [LoadOp]) {}
static mut RES_ACC: u8 = 0u8;
static mut RET: u8 = 0u8;

#[dispatch(patchable)]
machine Game {
    initial Boot;
    state Boot;
    state Play {
        initial System;
        #[swap_boundary(MainRam)]
        state System;
    }
    transitions {
        Boot -> Play::System;
        Play::System -> Boot;
    }

    on Boot {
        fn tick(&mut self) {
            RET = 0u8;
            transit Play::System;
        }
    }
    on Play::System {
        #[inline(never)]
        fn sys_stage_end(&mut self, val: u8) -> u8 {
            val +% 7u8
        }
        fn tick(&mut self) {
            RET = self.sys_stage_end(1u8);
        }
    }
    on Play {
        #[inline(never)]
        #[allow_regs(AF', BC', DE', HL')]
        fn resident_dispatch(&mut self, n: u8, seed: u8) -> u8 {
            let mut acc: u8 = seed;
            for i in 0u8..n {
                acc = acc +% (i ^ 0x05u8);
            }
            let out: u8 = match *self {
                Play::System(s) => s.sys_stage_end(acc),
                _ => 0u8,
            };
            RES_ACC = out;
            out
        }
    }
}

static mut G: Game = Game::new();

pub fn main() -> u8 {
    G.tick();
    match G {
        Play(p) => p.resident_dispatch(4u8, 10u8),
        _ => 0u8,
    }
}
"#;
    let prog = aun_front::compile_str(0, src).expect("front #1012");
    for (tag, no_shadow) in [("default", false), ("no-shadow", true)] {
        let opts = CompileOptions {
            code_origin: 0x0100,
            ram_base: 0xC000,
            no_shadow_regs: no_shadow,
            ..CompileOptions::release()
        };
        let out = aun_z80::compile_z80_with_options(&prog, &[], opts)
            .unwrap_or_else(|e| panic!("issue #1012 ({tag}): bin compile failed: {e}"));
        let disp_asm = slice_fn(
            &out.asm_listing,
            "\nGame__Play__resident_dispatch:\n",
            "\n\n",
        );
        assert!(
            !disp_asm.contains("Game__Play__System__sys_stage_end"),
            "issue #1012 ({tag}): Resident VMIR fn must resolve overlay call to hex addr:\n{disp_asm}"
        );
        let ovl = out
            .overlays
            .iter()
            .find(|o| o.state_name.contains("System"))
            .expect("System overlay");
        let stage_end_addr = ovl
            .symbols
            .get("Game__Play__System__sys_stage_end")
            .copied()
            .expect("sys_stage_end overlay symbol");
        let hex_addr = format!("0x{stage_end_addr:04X}");
        assert!(
            disp_asm.contains(&hex_addr),
            "issue #1012 ({tag}): expected resolved overlay call {hex_addr}:\n{disp_asm}"
        );
    }
}

#[test]
fn issue1013_legacy_caller_preserves_live_reg_across_vmir_readonly_reg_param_callee() {
    // Regression test for #1013: when a VMIR-compiled callee receives read-only register
    // parameters (e.g. `p1` in `E`, `p2` in `C`, `p3` in `B`, `p4` in `D`), `fn_clobbers`
    // must still include those setup registers so legacy callers do not allocate a live local
    // to `E`/`C`/`B`/`D` without saving it across the call site.
    let src = r#"
pub struct Sprite {
    x: u8,
    y: u8,
    drawn_key: u8,
}

static mut SPRITES: [Sprite; 4] = [
    Sprite { x: 10u8, y: 20u8, drawn_key: 0u8 },
    Sprite { x: 30u8, y: 40u8, drawn_key: 0u8 },
    Sprite { x: 50u8, y: 60u8, drawn_key: 0u8 },
    Sprite { x: 70u8, y: 80u8, drawn_key: 0u8 },
];
static mut HITS: u8 = 0u8;
static mut TICK_U32: u32 = 0u32;

// Multi-branch callee compiled by VMIR whose params `y` (E), `w` (C), `h` (B), `lim` (D)
// are read-only inside the body.
#[inline(never)]
#[allow_regs(AF', BC', DE', HL')]
fn overlap_rect(x: u8, y: u8, w: u8, h: u8, lim: u8) -> u8 {
    if x >= lim {
        return 0u8;
    }
    if y >= lim {
        return 0u8;
    }
    if (x +% w) < 25u8 {
        return 0u8;
    }
    if (y +% h) < 35u8 {
        return 0u8;
    }
    1u8
}

// Legacy caller (uses u32 counter) keeping `key` live across `overlap_rect(...)`.
#[inline(never)]
pub fn update_sprites(phase: u8) -> u8 {
    let mut sum: u8 = 0u8;
    for i in 0u8..4u8 {
        let sp: &mut Sprite = &mut SPRITES[i];
        let key: u8 = ((i +% 1u8) << 4u8) | (phase & 0x0Fu8);
        let hit: u8 = overlap_rect(sp.x, sp.y, 16u8, 16u8, 60u8);
        if hit != 0u8 {
            HITS = HITS +% 1u8;
        }
        // `key` must survive untouched across `overlap_rect`!
        sp.drawn_key = key;
        sum = sum +% key;
        TICK_U32 = TICK_U32 +% 1u32;
    }
    sum
}

pub fn main() -> u8 {
    let s: u8 = update_sprites(0x0Au8);
    // Expected keys: 0x1A, 0x2A, 0x3A, 0x4A => sum = 0xC8; hits for sprites 0 (10,20) and 1 (30,40)
    // and sprite 2 (50,60 -> y>=60 => 0) => hits == 2.
    if SPRITES[0].drawn_key != 0x1Au8 { return 1u8; }
    if SPRITES[1].drawn_key != 0x2Au8 { return 2u8; }
    if SPRITES[2].drawn_key != 0x3Au8 { return 3u8; }
    if SPRITES[3].drawn_key != 0x4Au8 { return 4u8; }
    if HITS != 2u8 { return 5u8; }
    if s != (0x1Au8 +% 0x2Au8 +% 0x3Au8 +% 0x4Au8) { return 6u8; }
    0u8
}
"#;
    let prog = aun_front::compile_str(0, src).expect("front #1013");
    for (tag, no_shadow) in [("default", false), ("no-shadow", true)] {
        let opts = CompileOptions {
            code_origin: 0x0100,
            ram_base: 0x8000,
            no_shadow_regs: no_shadow,
            ..CompileOptions::release()
        };
        let out = aun_z80::compile_z80_with_options(&prog, &[], opts).expect("z80 #1013");
        let (cpu, _) = run_z80_main(&out);
        assert_eq!(
            cpu.a, 0u8,
            "issue #1013 ({tag}): live local corrupted across VMIR callee (code {}):\n{}",
            cpu.a, out.asm_listing
        );
    }
}

/// Offsets beyond an `i16` are added to the address instead of becoming part of the symbol.
#[test]
fn an_index_range_that_starts_far_into_an_array_is_compiled() {
    let src = r#"
static mut BUF: [u8; 40000] @ 0x4000;

#[inline(never)]
fn sum() -> u16 {
    let mut s: u16 = 0u16;
    for i in 0x9000u16..0x9040u16 {
        s = s +% (BUF[i] as u16);
    }
    BUF[0x9010u16] = 1u8;
    s +% (BUF[0x9010u16] as u16)
}

pub fn main() -> u16 {
    for i in 0x9000u16..0x9040u16 {
        BUF[i] = (i & 0xFFu16) as u8;
    }
    sum()
}
"#;
    let prog = aun_front::compile_str(0, src).expect("front");
    for release in [false, true] {
        let base = if release {
            CompileOptions::release()
        } else {
            CompileOptions::debug()
        };
        let opts = CompileOptions { ..base };
        let out = aun_z80::compile_z80_with_options(&prog, &[], opts).expect("z80");
        let mut cpu = Z80::new();
        let mut hal = MockHal::default();
        cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
            .copy_from_slice(&out.resident_bin);
        cpu.call(&mut hal, out.symbols["main"], 0, 2_000_000);
        let got = u16::from_be_bytes([cpu.h, cpu.l]);
        assert_eq!(got, (0..0x40).sum::<u16>() + 1, "release={release}");
    }
}
