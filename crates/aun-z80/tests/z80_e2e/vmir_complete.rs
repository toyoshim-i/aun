//! Phase 5.3 complete VMIR instruction-selection coverage & Z80 VM execution tests.
//!
//! Exercises every construct added across Waves 5.3A, 5.3B, and 5.3C on the real Z80 VM
//! in both default-ON shadow-register mode and `--no-shadow-regs`, and asserts zero VMIR
//! lowering bail-outs across every function spanning all MIR opcodes and ABIs:
//! - 32-bit scalars (`u32`, `i32`, saturating `+|`/`-|`/`*|`, shifts, comparisons,
//!   `__aun_udivrem32_8`, general 32-bit mul/div/rem) and 4-byte slices (`&[u8]`)
//! - `assert!`, bounds checks, `delay_cycles`, `InlineAsm` labels + 1B/2B/4B outputs,
//!   and `CallIndirect` (`__aun_jp_hl` / `__aun_jp_iy` + devirtualization)
//! - Hardware `bcd<6>` (`from_u32`, `add`, `sub`, `compare`), `Pool<T, 8>`, and `Queue<u32, 4>`
//! - `machine` (`StateDispatch`, `StateTransition`, `#[dispatch(patchable)]` SMC,
//!   `on_enter`/`on_exit`, `#[zero_on_enter]` buffers)
//! - Normal `#[interrupt]` with rearm port write, `in stack` (`fixed_abi_stack_params`)
//!   direct + indirect calls, `abs_i16` leaf, and `#[interrupt(..., using(shadow))]`.

use super::*;

fn run_main_u16(out: &aun_z80::LinkOutput) -> (u16, Z80, MockHal) {
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    if let Some(&init) = out.symbols.get("__aun_startup_init") {
        cpu.call(&mut hal, init, 0, 500_000);
    }
    let entry = out.symbols.get("main").copied().expect("main symbol");
    cpu.call(&mut hal, entry, 0, 1_000_000);
    (cpu.hl(), cpu, hal)
}

pub(super) fn compile_both_modes(
    src: &str,
    opts_base: CompileOptions,
) -> (aun_z80::LinkOutput, aun_z80::LinkOutput) {
    let mut prog = aun_front::compile_str(0, src).expect("front compile");
    prog.opt_goal = aun_ir::OptGoal::Speed;
    let out_def = aun_z80::compile_z80_with_options(&prog, &[], opts_base.clone())
        .expect("z80 default-on compile");
    let opts_ns = CompileOptions {
        no_shadow_regs: true,
        ..opts_base
    };
    let out_ns =
        aun_z80::compile_z80_with_options(&prog, &[], opts_ns).expect("z80 no-shadow compile");
    (out_def, out_ns)
}

/// Verifies every non-`__aun_bcd_*` function in `prog` lowers cleanly through VMIR without
/// bailing out to legacy codegen.
fn assert_zero_vmir_bailouts(prog: &aun_ir::IrProgram, opts: &CompileOptions) {
    let analysis = aun_z80::analysis::ProgramAnalysis::analyze_with_options(prog, opts);
    let features = aun_z80::features::Z80FeatureSet::resolve(prog, opts).expect("resolve features");
    let machine_has_boundaries: Vec<bool> = prog
        .machines
        .iter()
        .map(|m| {
            m.states
                .iter()
                .any(|s| s.swap_boundary || s.overlay_slot.is_some())
        })
        .collect();
    let isel_opts = aun_z80::vmir::isel::VmirIselOpts {
        check_bounds: opts.check_bounds,
        check_overflow: opts.check_overflow,
        check_transitions: opts.check_transitions,
        check_asserts: opts.check_asserts,
        check_range: opts.check_range,
        check_bank: opts.check_bank,
        smc_self_dropped: &analysis.smc_self_dropped,
        truthy_only_params: None,
        machine_has_boundaries: &machine_has_boundaries,
        use_memzero_helper: false,
        use_cmp_s16_helper: false,
        swap_callee_clobbers: None,
        static_global_addrs: None,
        globals_placed_at_emission: false,
        shared_muls: &std::collections::BTreeSet::new(),
    };
    let call_clobbers: Vec<aun_z80::regalloc::RegMask> = analysis
        .fn_clobbers
        .iter()
        .map(|&m| {
            m.union(aun_z80::regalloc::RegMask::A)
                .union(aun_z80::regalloc::RegMask::HL)
        })
        .collect();

    for (fi, func) in prog.functions.iter().enumerate() {
        if func.is_test
            || prog.naked_bodies.contains_key(&func.id)
            || func.blocks.is_empty()
            || func.name.starts_with("__aun_bcd_")
        {
            continue;
        }
        let mut cfg = aun_z80::vmir::regalloc::RegAllocConfig::from_features_for_fn(
            features, func, false, false, false,
        );
        if func.isr_using == Some(aun_ir::ISR_USING_SHADOW) {
            cfg.allowed_shadow_mask = aun_z80::regalloc::RegMask::NONE;
        }
        let res = aun_z80::vmir::isel::compile_mir_fn_via_vmir_with_opts(
            prog,
            func,
            &analysis.fns[fi],
            &analysis.fns,
            &call_clobbers,
            &cfg,
            isel_opts,
        )
        .unwrap_or_else(|e| panic!("VMIR error on `{}`: {e}", func.name));
        assert!(
            res.is_some(),
            "Phase 5.3 expected zero VMIR bail-out on `{}`",
            func.name
        );
    }
}

#[test]
fn vmir_phase53_u32_i32_slices_and_helpers_on_z80_vm() {
    let src = r#"
static mut DATA: [u8; 8] = [10u8, 20u8, 30u8, 40u8, 50u8, 60u8, 70u8, 80u8];

#[inline(never)]
#[allow_regs(AF', BC', DE', HL')]
fn slice_weighted_sum(s: &[u8], bias: u32) -> u32 {
    let mut acc: u32 = bias;
    let n: u16 = s.len();
    let mut i: u16 = 0u16;
    while i < n {
        let v: u32 = s[i] as u32;
        acc = acc +% (v *% ((i as u32) +% 1u32));
        i = i +% 1u16;
    }
    acc
}

#[inline(never)]
#[allow_regs(BC', DE', HL')]
fn sat_and_shift_i32(x: i32, sh: u8) -> u16 {
    let hi_sat: i32 = 0x7FFF_FFF0i32 +| 100i32;
    let lo_sat: i32 = (-0x7FFF_FFF0i32) -| 100i32;
    let min_val: i32 = -2147483647i32 -| 1i32;
    let neg_min: i32 = 0i32 -| min_val;
    let mut ok: u16 = 0u16;
    if hi_sat == 0x7FFF_FFFFi32 { ok = ok +% 1u16; }
    if lo_sat == min_val { ok = ok +% 2u16; }
    if neg_min == 0x7FFF_FFFFi32 { ok = ok +% 4u16; }
    let s1: i32 = x >> (sh as i32);
    let s2: i32 = s1 << 2i32;
    if s2 < 0i32 && s1 == -256i32 { ok = ok +% 8u16; }
    let q: u32 = 123456u32 / 10u32;
    let r: u32 = 123456u32 % 10u32;
    if q == 12345u32 && r == 6u32 { ok = ok +% 16u16; }
    let d: u32 = 1_000_000u32 / 333u32;
    let m: u32 = 1_000_000u32 % 333u32;
    if d == 3003u32 && m == 1u32 { ok = ok +% 32u16; }
    ok
}

pub fn main() -> u16 {
    let sum: u32 = slice_weighted_sum(&DATA, 1000u32);
    // 1000 + (10*1 + 20*2 + 30*3 + 40*4 + 50*5 + 60*6 + 70*7 + 80*8) = 1000 + 2040 = 3040
    let ok: u16 = sat_and_shift_i32(-4096i32, 4u8);
    if sum == 3040u32 { ok +% 64u16 } else { 0u16 }
}
"#;
    let opts = CompileOptions {
        code_origin: 0x0100,
        ram_base: 0x8000,
        ..CompileOptions::release()
    };
    let prog = aun_front::compile_str(0, src).expect("front 32-bit");
    assert_zero_vmir_bailouts(&prog, &opts);

    let (out_def, out_ns) = compile_both_modes(src, opts);
    let (hl_def, _, _) = run_main_u16(&out_def);
    let (hl_ns, _, _) = run_main_u16(&out_ns);
    assert_eq!(
        hl_def, 127,
        "default-ON 32-bit+slice mismatch:\n{}",
        out_def.asm_listing
    );
    assert_eq!(
        hl_ns, 127,
        "no-shadow 32-bit+slice mismatch:\n{}",
        out_ns.asm_listing
    );
}

#[test]
fn vmir_phase53_panic_assert_bounds_delay_asm_and_call_indirect() {
    let src = r#"
type BinOpFn = extern "asm" fn(a: u16 in HL, b: u16 in DE) -> u16 in HL clobbers(A, B, C, D, E, H, L, F);

#[inline(never)]
fn add_op(a: u16 in HL, b: u16 in DE) -> u16 in HL {
    a +% b
}

#[inline(never)]
fn sub_op(a: u16 in HL, b: u16 in DE) -> u16 in HL {
    a -% b
}

static mut OPS: [BinOpFn; 2];

#[inline(never)]
#[allow_regs(BC', DE', HL')]
fn run_special_ops(idx: u8, x: u16, y: u16) -> u16 {
    assert!(idx < 2u8);
    delay_cycles(20u16);
    delay_cycles(80u16);
    let f: BinOpFn = OPS[idx];
    let mut r: u16 = f(x, y);
    let mut out_byte: u8 = 0u8;
    let mut out_pair: u32 = 0u32;
    unsafe {
        asm!(
            "ld b, 3",
            "1$:",
            "inc hl",
            "djnz 1$",
            "ld a, l",
            "ld de, 0x0002",
            in(hl) r,
            out(a) out_byte,
            out(hlde) out_pair,
            clobbers(a, b, de, hl, f),
        );
    }
    r = (out_pair >> 16u32) as u16;
    r +% (out_byte as u16) +% ((out_pair & 0xFFFFu32) as u16)
}

pub fn main() -> u16 {
    OPS[0] = add_op;
    OPS[1] = sub_op;
    // add_op(100, 25) = 125 -> +3 in asm loop = 128 -> out_byte = 128, out_pair = (128<<16) | 2 -> 258
    let a: u16 = run_special_ops(0u8, 100u16, 25u16);
    // sub_op(50, 10) = 40 -> +3 = 43 -> out_byte = 43, out_pair = (43<<16) | 2 -> 88
    let b: u16 = run_special_ops(1u8, 50u16, 10u16);
    a +% b
}
"#;
    let opts = CompileOptions {
        code_origin: 0x0100,
        ram_base: 0x8000,
        check_bounds: true,
        ..CompileOptions::release()
    };
    let prog = aun_front::compile_str(0, src).expect("front special ops");
    assert_zero_vmir_bailouts(&prog, &opts);

    let (out_def, out_ns) = compile_both_modes(src, opts);
    let (hl_def, _, _) = run_main_u16(&out_def);
    let (hl_ns, _, _) = run_main_u16(&out_ns);
    assert_eq!(
        hl_def, 346,
        "default-ON special ops mismatch:\n{}",
        out_def.asm_listing
    );
    assert_eq!(
        hl_ns, 346,
        "no-shadow special ops mismatch:\n{}",
        out_ns.asm_listing
    );
}

#[test]
fn vmir_phase53_bcd_pool_and_queue_with_u32_on_z80_vm() {
    let src = r#"
struct Node {
    val: u16,
    tag: u8,
}

static mut POOL: Pool<Node, 8>;
static mut Q32: Queue<u32, 4>;
static mut SCORE: bcd<6>;

#[inline(never)]
#[allow_regs(BC', DE', HL')]
fn exercise_containers() -> u16 {
    let h0: Handle<Node> = POOL.alloc(Node { val: 111u16, tag: 1u8 });
    let h1: Handle<Node> = POOL.alloc(Node { val: 222u16, tag: 2u8 });
    let mut sum: u16 = POOL.get(h0).val +% POOL.get(h1).val;
    POOL.free(h0);
    let h2: Handle<Node> = POOL.alloc(Node { val: 333u16, tag: 3u8 });
    sum = sum +% POOL.get(h2).val;
    POOL.free(h1);
    POOL.free(h2);

    let p0: bool = Q32.push(0x0001_0005u32);
    let p1: bool = Q32.push(0x0002_000Au32);
    let qlen: u8 = Q32.len();
    let mut qsum: u32 = 0u32;
    let mut tmp: u32 = 0u32;
    if Q32.pop(&mut tmp) {
        qsum = qsum +% tmp;
    }
    if Q32.pop(&mut tmp) {
        qsum = qsum +% tmp;
    }
    let empty_now: bool = Q32.is_empty();

    SCORE = 123456u32 as bcd<6>;
    let bonus: bcd<6> = 544u32 as bcd<6>;
    SCORE = SCORE +| bonus; // 124000
    let ok_bcd: bool = SCORE == (124000u32 as bcd<6>);

    if p0 && p1 && qlen == 2u8 && empty_now && qsum == 0x0003_000Fu32 && ok_bcd {
        sum // 111 + 222 + 333 = 666
    } else {
        0u16
    }
}

pub fn main() -> u16 {
    exercise_containers()
}
"#;
    let opts = CompileOptions {
        code_origin: 0x0100,
        ram_base: 0x8000,
        ..CompileOptions::release()
    };
    let prog = aun_front::compile_str(0, src).expect("front bcd/pool/queue");
    assert_zero_vmir_bailouts(&prog, &opts);

    let (out_def, out_ns) = compile_both_modes(src, opts);
    let (hl_def, _, _) = run_main_u16(&out_def);
    let (hl_ns, _, _) = run_main_u16(&out_ns);
    assert_eq!(
        hl_def, 666,
        "default-ON bcd/pool/queue mismatch:\n{}",
        out_def.asm_listing
    );
    assert_eq!(
        hl_ns, 666,
        "no-shadow bcd/pool/queue mismatch:\n{}",
        out_ns.asm_listing
    );
}

#[test]
fn vmir_phase53_hsm_dispatch_transition_smc_and_zero_on_enter() {
    let src = r#"
static mut TRACE: u16 = 0u16;
static mut LAST_OUT: u16 = 0u16;

#[dispatch(patchable)]
machine Mode {
    state Idle;
    state Active {
        accum: u16,
        #[zero_on_enter]
        static mut SCRATCH: [u8; 8];
    }

    transitions {
        Idle -> Active;
    }

    on Idle {
        fn on_enter(&mut self) {
            TRACE = TRACE +% 1u16;
        }
        fn on_exit(&mut self) {
            TRACE = TRACE +% 10u16;
        }
        fn step(&mut self, delta: u8) {
            LAST_OUT = 100u16;
            transit Active { accum: delta as u16 };
        }
    }

    on Active {
        fn on_enter(&mut self) {
            TRACE = TRACE +% 2u16;
        }
        fn on_exit(&mut self) {
            TRACE = TRACE +% 20u16;
        }
        fn step(&mut self, delta: u8) {
            let prev: u8 = SCRATCH[3];
            SCRATCH[3] = delta;
            let cur: u16 = self.accum +% (delta as u16) +% (prev as u16);
            self.accum = cur;
            LAST_OUT = LAST_OUT +% cur;
        }
    }
}

static mut M: Mode = Mode::Idle;

#[inline(never)]
#[allow_regs(BC', DE', HL')]
fn drive_hsm() -> u16 {
    M.step(5u8);  // Idle -> Active{accum: 5}, TRACE += 10 + 2 = 12, LAST_OUT = 100
    M.step(7u8);  // SCRATCH[3]==0 -> 7, cur = 5+7+0 = 12, LAST_OUT = 112
    M.step(3u8);  // SCRATCH[3]==7 -> 3, cur = 12+3+7 = 22, LAST_OUT = 134
    LAST_OUT +% TRACE // 134 + 12 = 146
}

pub fn main() -> u16 {
    drive_hsm()
}
"#;
    let opts = CompileOptions {
        code_origin: 0x0100,
        ram_base: 0x8000,
        ..CompileOptions::release()
    };
    let prog = aun_front::compile_str(0, src).expect("front hsm");
    assert_zero_vmir_bailouts(&prog, &opts);

    let (out_def, out_ns) = compile_both_modes(src, opts);
    let (hl_def, _, _) = run_main_u16(&out_def);
    let (hl_ns, _, _) = run_main_u16(&out_ns);
    assert_eq!(
        hl_def, 146,
        "default-ON HSM mismatch:\n{}",
        out_def.asm_listing
    );
    assert_eq!(
        hl_ns, 146,
        "no-shadow HSM mismatch:\n{}",
        out_ns.asm_listing
    );
}

#[test]
fn vmir_phase53_normal_isr_stack_params_and_abs_i16_leaf() {
    let src = r#"
target test_z80 : z80 {
    space MainRam @ 0x0100..0x7FFF;
    stack MainStack @ 0x8E00..0x8FFF;
    interrupt_controller Pic {
        disable => asm!("di");
        enable  => asm!("ei");
        source Timer @ im2(0x8D02) {
            rearm => { io_out(0xF1, 0x42); }
        }
    }
}

static mut TIMER_HITS: u16 = 0u16;

#[interrupt(Timer)]
#[allow_regs(BC', DE', HL')]
fn on_timer() {
    let mut s: u16 = TIMER_HITS;
    for i in 1u8..5u8 {
        s = s +% (i as u16);
    }
    TIMER_HITS = s;
}

type StackCbFn = extern "asm" fn(
    a: u8 in A,
    c: u16 in stack,
) -> u16 in HL clobbers(A, B, C, D, E, H, L, F);

#[inline(never)]
#[allow_regs(BC', DE', HL')]
pub fn stack_sum(
    a: u8 in A,
    b: u8 in stack,
    c: u16 in stack,
    d: u32 in stack,
) -> u16 in HL {
    (a as u16) +% (b as u16) +% c +% (d as u16) +% ((d >> 16u32) as u16)
}

#[naked]
fn stack_cb(a: u8 in A, c: u16 in stack) -> u16 in HL clobbers(A, B, C, D, E, H, L, F) {
    unsafe {
        asm!(
            "pop de",
            "pop hl",
            "push de",
            "ld c, a",
            "ld b, 0",
            "add hl, bc",
            "ret",
        );
    }
}

#[inline(never)]
fn my_abs_i16(x: i16) -> i16 {
    if x < 0i16 { 0i16 -% x } else { x }
}

static mut FP: StackCbFn;

pub fn main() -> u16 {
    FP = stack_cb;
    let direct: u16 = stack_sum(1u8, 2u8, 30u16, 0x0004_0050u32); // 1+2+30+80+4 = 117
    let indirect: u16 = FP(10u8, 300u16);                          // 10+300 = 310
    let abs_a: u16 = my_abs_i16(-123i16) as u16;
    let abs_b: u16 = my_abs_i16(45i16) as u16;
    direct +% indirect +% abs_a +% abs_b // 117 + 310 + 123 + 45 = 595
}
"#;
    let opts = CompileOptions {
        code_origin: 0x0100,
        ram_base: 0x8000,
        ..CompileOptions::release()
    };
    let prog = aun_front::compile_str(0, src).expect("front normal isr/stack/abs");
    assert_zero_vmir_bailouts(&prog, &opts);

    let (out_def, out_ns) = compile_both_modes(src, opts);
    for (label, out) in [("default-ON", &out_def), ("no-shadow", &out_ns)] {
        let (hl, mut cpu, mut hal) = run_main_u16(out);
        assert_eq!(
            hl, 595,
            "{label} main stack/abs mismatch:\n{}",
            out.asm_listing
        );

        let tm = out.symbols["on_timer"];
        cpu.a = 0x12;
        cpu.b = 0x34;
        cpu.c = 0x56;
        cpu.d = 0x78;
        cpu.e = 0x9A;
        cpu.h = 0xBC;
        cpu.l = 0xDE;
        cpu.call(&mut hal, tm, 0xBCDE, 50_000);
        assert_eq!(
            (cpu.a, cpu.b, cpu.c, cpu.d, cpu.e, cpu.h, cpu.l),
            (0x12, 0x34, 0x56, 0x78, 0x9A, 0xBC, 0xDE),
            "{label} normal ISR clobbered main regs"
        );
        assert_eq!(hal.last_tb, 0x42, "{label} missing Timer rearm write");
    }
}

#[test]
fn vmir_phase53_using_shadow_isr_on_z80_vm() {
    let src = r#"
target test_z80 : z80 {
    space MainRam @ 0x0100..0x7FFF;
    stack MainStack @ 0x8E00..0x8FFF;
    interrupt_controller Pic {
        disable => asm!("di");
        enable  => asm!("ei");
        source VBlank @ im2(0x8D00) {
            rearm => { io_out(0xF3, 0x01); }
        }
    }
}

static mut VBLANK_HITS: u16 = 0u16;

#[interrupt(VBlank, using(shadow))]
fn on_vblank() {
    let mut acc: u16 = VBLANK_HITS;
    for i in 1u8..6u8 {
        acc = acc +% (i as u16);
    }
    VBLANK_HITS = acc;
}

pub fn main() -> u16 {
    VBLANK_HITS
}
"#;
    let opts = CompileOptions {
        code_origin: 0x0100,
        ram_base: 0x8000,
        ..CompileOptions::release()
    };
    let prog = aun_front::compile_str(0, src).expect("front using(shadow) isr");
    assert_zero_vmir_bailouts(&prog, &opts);

    let (out_def, out_ns) = compile_both_modes(src, opts);
    for (label, out) in [("default-ON", &out_def), ("no-shadow", &out_ns)] {
        let (_, mut cpu, mut hal) = run_main_u16(out);
        let vb = out.symbols["on_vblank"];
        cpu.a = 0x12;
        cpu.b = 0x34;
        cpu.c = 0x56;
        cpu.d = 0x78;
        cpu.e = 0x9A;
        cpu.h = 0xBC;
        cpu.l = 0xDE;
        cpu.call(&mut hal, vb, 0xBCDE, 50_000);
        assert_eq!(
            (cpu.a, cpu.b, cpu.c, cpu.d, cpu.e, cpu.h, cpu.l),
            (0x12, 0x34, 0x56, 0x78, 0x9A, 0xBC, 0xDE),
            "{label} using(shadow) ISR clobbered main regs"
        );
        assert_eq!(hal.ack_count, 1, "{label} missing VBlank rearm write");
        let hits_addr = out
            .globals
            .iter()
            .find(|g| g.name == "VBLANK_HITS")
            .unwrap()
            .addr;
        let hits =
            u16::from_le_bytes([cpu.ram[hits_addr as usize], cpu.ram[hits_addr as usize + 1]]);
        assert_eq!(
            hits, 15,
            "{label} VBLANK_HITS mismatch:\n{}",
            out.asm_listing
        );
    }
}

#[test]
fn issue1015_escaped_local_array_stores_survive_when_reg_locals_omitted_from_slot_addrs() {
    let src = r#"
target pc88sr : z80 {
    space MainRam @ 0x0100..0xBFFF;
    stack MainStack @ 0xBF00..0xBFFF;
}
static mut COND: u8 = 1u8;
static mut OUT: u8 = 0u8;

#[inline(never)]
fn pick(r4: u8) {
    let mut cand: [u8; 4] = [0u8; 4];
    let mut n: u8 = 0u8;
    if COND < 2u8 {
        cand[n] = 7u8;
        n = n +% 1u8;
    }
    if n > 0u8 {
        let mut idx: u8 = r4;
        while idx >= n { idx = idx -% n; }
        OUT = cand[idx];
    }
}
pub fn main() -> u16 {
    pick(0u8);
    OUT as u16
}
"#;
    let opts = CompileOptions {
        code_origin: 0x0100,
        ram_base: 0xC000,
        ..CompileOptions::release()
    };
    let (out_def, out_ns) = compile_both_modes(src, opts);
    for (label, out) in [("default-ON", &out_def), ("no-shadow", &out_ns)] {
        let mut cpu = Z80::new();
        let mut hal = MockHal::default();
        // Poison Uchiguri RAM with non-zero garbage so any elided store to `cand[0]` fails loudly.
        for b in &mut cpu.ram[0xC000..0xC040] {
            *b = 0xA5;
        }
        cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
            .copy_from_slice(&out.resident_bin);
        if let Some(&init) = out.symbols.get("__aun_startup_init") {
            cpu.call(&mut hal, init, 0, 500_000);
        }
        let entry = out.symbols["main"];
        cpu.call(&mut hal, entry, 0, 500_000);
        assert_eq!(
            cpu.hl(),
            7,
            "{label} #1015 cand[0] store was miscompiled/deleted:\n{}",
            out.asm_listing
        );
    }
}

/// Values that live through a call while the argument setup needs their registers are parked on
/// the stack, and element scaling by one size shares a helper.
#[test]
fn values_survive_calls_and_scaling_helpers_are_shared() {
    let src = r#"
        struct Item { a: u8, b: u8, c: u8, d: u8, e: u8, f: u8, g: u8 }
        static mut ITEMS: [Item; 40] = [Item { a: 1u8, b: 2u8, c: 3u8, d: 4u8, e: 5u8, f: 6u8, g: 7u8 }; 40];
        static mut ACC: u16 = 0u16;

        #[inline(never)]
        fn plot(x: u8, y: u8, w: u8) -> u8 {
            ACC = ACC *% 3u16 +% (x as u16) +% ((y as u16) << 4u16) +% ((w as u16) << 8u16);
            x ^ y
        }

        #[inline(never)]
        fn frame(x: u8, y: u8, w: u8) -> u8 {
            let p: u8 = plot(x, y, w);
            let q: u8 = plot(x +% w, y, 1u8);
            let r: u8 = plot(x, y +% w, 2u8);
            p +% q +% r +% x +% y
        }

        #[inline(never)]
        fn bump(i: u16) {
            ITEMS[i].c = ITEMS[i].c +% 9u8;
        }

        #[inline(never)]
        fn total(i: u16, j: u16) -> u8 {
            ITEMS[i].c +% ITEMS[j].e
        }

        pub fn main() -> u16 {
            let r: u8 = frame(5u8, 11u8, 3u8);
            bump(37u16);
            ACC +% ((total(37u16, 2u16) +% r) as u16)
        }
    "#;
    let mut acc = 0u16;
    let mut plot = |x: u8, y: u8, w: u8| {
        acc = acc
            .wrapping_mul(3)
            .wrapping_add(x.into())
            .wrapping_add(u16::from(y) << 4)
            .wrapping_add(u16::from(w) << 8);
        x ^ y
    };
    let r = plot(5, 11, 3)
        .wrapping_add(plot(8, 11, 1))
        .wrapping_add(plot(5, 14, 2))
        .wrapping_add(16);
    let want = acc.wrapping_add((12u8 + 5).wrapping_add(r).into());
    let (def, no_shadow) = compile_both_modes(src, CompileOptions::release());
    for out in [&def, &no_shadow] {
        assert_eq!(run_main_u16(out).0, want, "{}", out.asm_listing);
    }
    let frame = no_shadow.asm_listing.split("\nframe:\n").nth(1).unwrap();
    let frame = frame.split("\n\n").next().unwrap();
    assert!(
        frame.contains("push") && !frame.contains("__aun_ram"),
        "{frame}"
    );
}

/// Memory walks, zero tests of several words, bit tests, bit routing and copies that continue
/// where the last one ended all keep their meaning in both register modes.
#[test]
fn memory_walks_bit_tests_and_chained_copies_keep_their_meaning() {
    let src = r#"
        static mut SRC: [u8; 32] = [0u8; 32];
        static mut DST: [u8; 32] = [0u8; 32];
        static mut WORDS: [u16; 4] = [0u16; 4];
        static mut S0: u8 = 9u8;
        static mut S1: u8 = 8u8;
        static mut S2: u8 = 7u8;
        static mut HASH: u16 = 1u16;

        #[inline(never)]
        fn mix(v: u8) { HASH = HASH *% 5u16 +% (v as u16); }

        #[inline(never)]
        fn idle(w: &[u16; 4]) -> u8 {
            if (w[0] | w[1] | w[2] | w[3]) == 0u16 { 1u8 } else { 0u8 }
        }

        #[inline(never)]
        fn spread(x: u8) -> u8 {
            ((x & 1u8) << 3u8) | ((x & 2u8) << 1u8) | ((x & 4u8) >> 1u8) | ((x & 8u8) >> 3u8)
        }

        #[inline(never)]
        fn classify(x: u8) -> u8 {
            let mut r: u8 = 0u8;
            if (x & 1u8) != 0u8 { r = r +% 1u8; }
            if (x & 0x80u8) != 0u8 { r = r +% 2u8; }
            if (x & 0x10u8) == 0u8 { r = r +% 4u8; }
            r +% x
        }

        #[inline(never)]
        fn globals(k: u8) -> u8 {
            S0 = S0 +% k;
            S1 = S1 ^ S0;
            S2 = S2 +% S1;
            S0 = S2 -% S0;
            S1 +% S0
        }

        #[inline(never)]
        fn rows(n: u8) {
            let mut i: u8 = 0u8;
            while i < n {
                DST[i] = SRC[i] +% 1u8;
                DST[i +% 8u8] = SRC[i +% 1u8] ^ i;
                DST[i +% 16u8] = SRC[i +% 2u8] -% i;
                i = i +% 1u8;
            }
        }

        #[inline(never)]
        fn copies() {
            for i in 0u8..8u8 { DST[i] = SRC[i]; }
            for i in 0u8..8u8 { DST[i +% 8u8] = SRC[i +% 8u8]; }
        }

        #[inline(never)]
        fn digest() { for i in 0u8..32u8 { mix(DST[i]); } }

        pub fn main() -> u16 {
            for i in 0u8..32u8 { SRC[i] = i *% 37u8 +% 11u8; }
            for i in 0u8..4u8 {
                mix(idle(&WORDS));
                WORDS[3u8 -% i] = (i as u16) << 8u16;
            }
            mix(idle(&WORDS));
            for i in 0u8..32u8 {
                mix(spread(i));
                mix(classify(SRC[i]));
                mix(globals(i));
            }
            rows(8u8);
            digest();
            copies();
            digest();
            HASH
        }
    "#;
    let mut hash = 1u16;
    let mut mix = |v: u8| hash = hash.wrapping_mul(5).wrapping_add(v.into());
    let bytes: [u8; 32] = std::array::from_fn(|i| (i as u8).wrapping_mul(37).wrapping_add(11));
    for idle in [1, 1, 0, 0, 0] {
        mix(idle);
    }
    let [mut s0, mut s1, mut s2] = [9u8, 8, 7];
    for (i, &x) in (0u8..).zip(&bytes) {
        mix((i & 1) << 3 | (i & 2) << 1 | (i & 4) >> 1 | (i & 8) >> 3);
        mix(x
            .wrapping_add(x & 1)
            .wrapping_add((x >> 7) * 2)
            .wrapping_add(if x & 0x10 == 0 { 4 } else { 0 }));
        s0 = s0.wrapping_add(i);
        s1 ^= s0;
        s2 = s2.wrapping_add(s1);
        s0 = s2.wrapping_sub(s0);
        mix(s1.wrapping_add(s0));
    }
    let mut dst = [0u8; 32];
    for i in 0..8 {
        dst[i] = bytes[i].wrapping_add(1);
        dst[i + 8] = bytes[i + 1] ^ i as u8;
        dst[i + 16] = bytes[i + 2].wrapping_sub(i as u8);
    }
    dst.iter().for_each(|&v| mix(v));
    dst[..16].copy_from_slice(&bytes[..16]);
    dst.iter().for_each(|&v| mix(v));
    let (def, no_shadow) = compile_both_modes(src, CompileOptions::release());
    for out in [&def, &no_shadow] {
        assert_eq!(run_main_u16(out).0, hash, "{}", out.asm_listing);
    }
}
