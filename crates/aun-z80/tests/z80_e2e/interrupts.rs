//! Interrupt handlers and the functions they share with the main program.

use super::*;

#[test]
fn issue705_frameless_reentrant_isr_helpers_fold_while_stateful_stay_cloned() {
    let src = r#"
static mut VOL: [u8; 3] = [10u8, 20u8, 30u8];
static mut OUT: [u8; 2];

#[reentrant]
#[inline(never)]
fn write_vol(ch: u8, v: u8) {
    io_out(0xF0u8, 8u8 +% ch);
    io_out(0xF3u8, v);
}

#[reentrant]
#[inline(never)]
fn write_vol_twice(ch: u8, v: u8) {
    write_vol(ch, v);
    write_vol(ch, v +% 1u8);
}

#[reentrant]
#[inline(never)]
fn stateful_mix(idx: u8, seed: u8) -> u8 {
    let mut buf: [u8; 4] = [seed, seed +% 1u8, seed +% 2u8, seed +% 3u8];
    let i: u8 = idx & 3u8;
    buf[i] = buf[i] +% 5u8;
    buf[0] +% buf[1] +% buf[2] +% buf[3]
}

#[isr_entry]
#[export("_isr_tick")]
pub fn isr_tick(k: u8) {
    for i in 0u8..3u8 {
        write_vol_twice(i, VOL[i]);
    }
    OUT[1] = stateful_mix(k, 10u8);
}

pub fn main_step(k: u8) -> u8 {
    write_vol_twice(1u8, 0u8);
    let r: u8 = stateful_mix(k, 20u8);
    OUT[0] = r;
    r
}
"#;
    let prog = aun_front::compile_str(0, src).unwrap();
    let out = aun_z80::compile_z80_with_options(
        &prog,
        &[],
        CompileOptions {
            code_origin: 0x0100,
            ram_base: 0xC000,
            ..CompileOptions::release()
        },
    )
    .unwrap();

    // Frameless helpers (and callers of frameless helpers) must fold to a single copy:
    assert!(out.symbols.contains_key("write_vol"));
    assert!(
        !out.symbols.contains_key("write_vol__isr_p0"),
        "issue #705: frameless write_vol should not emit write_vol__isr_p0:\n{}",
        out.asm_listing
    );
    assert!(out.symbols.contains_key("write_vol_twice"));
    assert!(
        !out.symbols.contains_key("write_vol_twice__isr_p0"),
        "issue #705: frameless write_vol_twice should fold once write_vol folds:\n{}",
        out.asm_listing
    );

    // Stateful helper with a real Uchiguri frame must keep its isolated ISR clone:
    assert!(out.symbols.contains_key("stateful_mix"));
    assert!(
        out.symbols.contains_key("stateful_mix__isr_p0"),
        "issue #705: stateful_mix uses a static frame and must keep its __isr_p0 clone:\n{}",
        out.asm_listing
    );

    // Also verify sdasz80 relocatable output folds frameless clones:
    let (s_asm, _, _) = aun_z80::compile_z80_sdasz80(
        "issue705",
        &prog,
        CompileOptions {
            ram_base: 0xC000,
            ..CompileOptions::release()
        },
    )
    .unwrap();
    assert!(
        !s_asm.contains("write_vol__isr_p0") && !s_asm.contains("write_vol_twice__isr_p0"),
        "issue #705: sdasz80 output must also fold frameless ISR clones:\n{s_asm}"
    );
    assert!(
        s_asm.contains("stateful_mix__isr_p0"),
        "issue #705: sdasz80 output must keep stateful_mix__isr_p0:\n{s_asm}"
    );

    // Execute both main_step(1) and isr_tick(2) on the Z80 emulator:
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);

    cpu.sp = 0xF000;
    cpu.write8(0xFFFF, 0x76);
    cpu.push16(0xFFFF);
    cpu.a = 1;
    cpu.pc = out.symbols["main_step"];
    cpu.halted = false;
    while !cpu.halted {
        assert!(cpu.steps < 50_000, "Z80 step timeout");
        cpu.step(&mut hal);
    }
    // 20 + 21 + 22 + 23 + 5 = 91
    assert_eq!(cpu.a, 91);

    cpu.sp = 0xF000;
    cpu.push16(0xFFFF);
    cpu.a = 2;
    cpu.pc = out.symbols["_isr_tick"];
    cpu.halted = false;
    while !cpu.halted {
        assert!(cpu.steps < 50_000, "Z80 step timeout");
        cpu.step(&mut hal);
    }
    let out_addr = out.globals.iter().find(|g| g.name == "OUT").unwrap().addr;
    // 10 + 11 + 12 + 13 + 5 = 51
    assert_eq!(cpu.read8(out_addr), 91);
    assert_eq!(cpu.read8(out_addr + 1), 51);
}

#[test]
fn issue706_indirect_call_does_not_make_addr_taken_isr_entry_main_reachable() {
    // Exact #706 scenario plus a same-signature VoidFn callback in main:
    // storing `isr_tick` into `ISR_PTR` and making indirect calls in `main`
    // must NOT mark `isr_tick` (or its private `helper`) as main-reachable.
    let src = r#"
pub type IsrFn = extern "asm" fn() clobbers(A, B, C, D, E, H, L, F);
pub type CbFn = extern "asm" fn(v: u8 in A) clobbers(A, B, C, D, E, H, L, F);
static mut ISR_PTR: IsrFn;
static mut ACC: u8 = 0u8;

fn helper(v: u8) { ACC = ACC +% v; }

#[isr_entry]
#[export("_isr_tick")]
pub fn isr_tick() { helper(1u8); }

#[export("_on_key")]
pub fn on_key(v: u8 in A) { ACC = v; }

#[export("_on_noop")]
pub fn on_noop() { ACC = ACC +% 4u8; }

fn main() {
    ISR_PTR = isr_tick;
    let cb: CbFn = on_key;
    let vcb: IsrFn = on_noop;
    loop {
        ACC = ACC +% 2u8;
        cb(3u8);
        vcb();
    }
}
"#;
    let mut prog = aun_front::compile_str(0, src).unwrap();
    prog.opt_goal = aun_ir::OptGoal::Size;
    aun_z80::compile_z80_sdasz80(
        "issue706",
        &prog,
        CompileOptions {
            ram_base: 0xC000,
            ..CompileOptions::release()
        },
    )
    .expect("issue #706: address-taken #[isr_entry] must not trigger main/ISR re-entrancy hazard");
    aun_z80::compile_z80_with_options(
        &prog,
        &[],
        CompileOptions {
            code_origin: 0x0100,
            ram_base: 0xC000,
            ..CompileOptions::release()
        },
    )
    .expect("issue #706: binary build should also succeed");

    // Negative check: a non-#[reentrant] non-ISR function that IS genuinely reachable
    // from both main and an ISR via matching-signature indirect calls must still be rejected.
    let bad_src = r#"
pub type CbFn = extern "asm" fn(v: u8 in A) clobbers(A, B, C, D, E, H, L, F);
static mut ACC: u8 = 0u8;

pub fn shared_cb(v: u8 in A) { ACC = ACC +% v; }

#[isr_entry]
pub fn isr_tick() {
    let cb: CbFn = shared_cb;
    cb(1u8);
}

fn main() {
    let cb: CbFn = shared_cb;
    loop { cb(2u8); }
}
"#;
    let bad_prog = aun_front::compile_str(0, bad_src).unwrap();
    let err = aun_z80::compile_z80_with_options(
        &bad_prog,
        &[],
        CompileOptions {
            code_origin: 0x0100,
            ram_base: 0xC000,
            ..CompileOptions::release()
        },
    )
    .expect_err("genuine shared indirect callback must still fail ISR isolation");
    assert!(
        err.contains("re-entrancy hazard"),
        "expected re-entrancy hazard error, got: {err}"
    );
}

#[test]
fn issue828_vector_table_spurious_handler_and_dynamic_rearm() {
    let src = r#"
target pc88sr : z80 {
    space MainRam @ 0x0100..0xBFFF;
    stack MainStack @ 0xBF80..0xBFFF;
    interrupt_controller IrqCtrl {
        vector_table @ 0x0200, count = 8;
        rearm => { io_out(0xE4, G_IRQ_LEVEL); }
        source Vrtc @ im2(2);
    }
}

static mut G_IRQ_LEVEL: u8 = 0x08u8;
static mut VRTC_COUNT: u8 = 0u8;

#[interrupt(Vrtc)]
pub fn on_vrtc() {
    VRTC_COUNT = VRTC_COUNT +% 1u8;
}

pub fn main() -> u8 {
    VRTC_COUNT
}
"#;
    let prog = aun_front::compile_str(0, src).expect("front #828");
    let out = aun_z80::compile_z80_with_options(
        &prog,
        &[],
        CompileOptions {
            code_origin: 0x0100,
            ram_base: 0x8000,
            ..CompileOptions::release()
        },
    )
    .expect("z80 #828");
    assert_code_size(&out, 333);

    assert_eq!(out.symbols["__aun_vector_table"], 0x0200);
    let on_vrtc_addr = out.symbols["on_vrtc"];
    let spurious_addr = out.symbols["__aun_spurious_isr"];
    let tbl_off = (0x0200 - out.code_origin) as usize;
    for slot in 0..8usize {
        let entry = u16::from_le_bytes([
            out.resident_bin[tbl_off + slot * 2],
            out.resident_bin[tbl_off + slot * 2 + 1],
        ]);
        let expected = if slot == 2 {
            on_vrtc_addr
        } else {
            spurious_addr
        };
        assert_eq!(
            entry, expected,
            "IM 2 vector slot {slot} mismatch (got 0x{entry:04X}, expected 0x{expected:04X})"
        );
    }

    // Check spurious handler emits push af / ld a, (G_IRQ_LEVEL) / out (0xE4), a / pop af / ei / reti
    let spurious_asm = out
        .asm_listing
        .split("\n__aun_spurious_isr:\n")
        .nth(1)
        .unwrap_or_else(|| panic!("missing __aun_spurious_isr:\n{}", out.asm_listing))
        .split("\n\n")
        .next()
        .unwrap();
    assert!(
        spurious_asm.contains("push af")
            && spurious_asm.contains("ld a, (G_IRQ_LEVEL)")
            && (spurious_asm.contains("out (0xE4), a") || spurious_asm.contains("out (228), a"))
            && spurious_asm.contains("pop af")
            && spurious_asm.contains("ei")
            && spurious_asm.contains("reti"),
        "unexpected __aun_spurious_isr:\n{spurious_asm}"
    );

    // Check on_vrtc inherits controller-level default rearm
    let vrtc_asm = out
        .asm_listing
        .split("\non_vrtc:\n")
        .nth(1)
        .unwrap()
        .split("\n\n")
        .next()
        .unwrap();
    assert!(
        vrtc_asm.contains("ld a, (__aun_ram)")
            && (vrtc_asm.contains("out (0xE4), a") || vrtc_asm.contains("out (228), a")),
        "expected on_vrtc to inherit controller-level rearm:\n{vrtc_asm}"
    );

    // Check __aun_startup_init loads I = 0x02 and enables IM 2
    let init_asm = out
        .asm_listing
        .split("\n__aun_startup_init:\n")
        .nth(1)
        .unwrap()
        .split("\n\n")
        .next()
        .unwrap();
    assert!(
        init_asm.contains("ld i, a") && init_asm.contains("im 2"),
        "expected IM 2 setup in __aun_startup_init:\n{init_asm}"
    );
}
