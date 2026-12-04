use super::*;
use crate::parser::Parser;

#[test]
fn reject_ref_in_struct() {
    let src = "struct Bad { r: &u8 }";
    let file = Parser::parse_str(0, src).unwrap();
    let errs = Checker::check_and_lower(&file).unwrap_err();
    assert!(errs.iter().any(|d| d.message.contains("second-class")));
}

#[test]
fn reject_mixed_width_arithmetic() {
    let src = "fn f(a: u8, b: u16) -> u16 { a + b }";
    let file = Parser::parse_str(0, src).unwrap();
    let errs = Checker::check_and_lower(&file).unwrap_err();
    assert!(
        errs.iter()
            .any(|d| d.message.contains("strict type mismatch"))
    );
}

#[test]
fn reject_mutable_aliasing_allow_disjoint_fields() {
    let src = r#"
            struct Pair { a: u8, b: u8 }
            fn swap(x: &mut u8, y: &mut u8) { let t: u8 = *x; *x = *y; *y = t; }
            fn ok() {
                let mut p: Pair = Pair { a: 1, b: 2 };
                swap(&mut p.a, &mut p.b);
            }
        "#;
    let file = Parser::parse_str(0, src).unwrap();
    Checker::check_and_lower(&file).expect("disjoint field borrows should pass");

    let bad_src = r#"
            fn swap(x: &mut u8, y: &mut u8) {}
            fn bad() {
                let mut a: u8 = 1;
                swap(&mut a, &mut a);
            }
        "#;
    let bad_file = Parser::parse_str(0, bad_src).unwrap();
    let errs = Checker::check_and_lower(&bad_file).unwrap_err();
    assert!(
        errs.iter()
            .any(|d| d.message.contains("aliasing violation"))
    );
}

#[test]
fn reject_forbidden_static_transition_and_strict_dynamic_goto() {
    let bad_static = r#"
            machine Ball {
                state Inactive;
                state InShooter { power: u8 };
                state MagnetHeld;
                transitions {
                    Inactive -> InShooter;
                }
                on InShooter {
                    fn step(&mut self) {
                        goto MagnetHeld;
                    }
                }
            }
        "#;
    let file = Parser::parse_str(0, bad_static).unwrap();
    let errs = Checker::check_and_lower(&file).unwrap_err();
    assert!(
        errs.iter()
            .any(|d| d.message.contains("forbidden static state transition"))
    );

    let bad_strict = r#"
            #[strict_transitions]
            machine Door {
                state Closed;
                state Open;
                transitions { Closed -> Open; }
            }
            fn f() {
                let mut d: Door = Door::new();
                d.goto(Open);
            }
        "#;
    let file2 = Parser::parse_str(0, bad_strict).unwrap();
    let errs2 = Checker::check_and_lower(&file2).unwrap_err();
    assert!(
        errs2
            .iter()
            .any(|d| d.message.contains("strict_transitions"))
    );
}

#[test]
fn static_bank_conflict_and_di_checking() {
    let base_target = r#"
            target pc88sr : z80 {
                space MainRam @ 0x0100..0xBFFF;
                stack MainStack @ 0xBE00..0xBFFF;
                bank_group HighWindow @ 0xC000..0xFFFF {
                    bank HighMainRam @ 0xC000..0xEFFF;
                    bank VramAlu @ 0xC000..0xFFFF requires di;
                    default HighMainRam;
                    switch(to) {
                        HighMainRam => { io_out(0x35, 0x00); }
                        VramAlu     => { io_out(0x35, 0x80); }
                    }
                }
            }
            static mut SCORE: u8 in HighMainRam;
            extern "asm" {
                fn gfx_fill(c: u8 in A) requires bank(VramAlu), di clobbers(AF);
            }
        "#;

    // OK: calling gfx_fill inside `with bank(VramAlu)`
    let ok_src = format!(
        "{base_target}\nfn draw() {{ let s: u8 = SCORE; with bank(VramAlu) {{ gfx_fill(s); }} }}"
    );
    let ok_file = Parser::parse_str(0, &ok_src).unwrap();
    Checker::check_and_lower(&ok_file).expect("valid bank usage should pass");

    // Error: accessing `SCORE in HighMainRam` while `VramAlu` is mapped!
    let bad_conflict =
        format!("{base_target}\nfn bad() {{ with bank(VramAlu) {{ gfx_fill(SCORE); }} }}");
    let bad_file = Parser::parse_str(0, &bad_conflict).unwrap();
    let errs = Checker::check_and_lower(&bad_file).unwrap_err();
    assert!(errs.iter().any(|d| d.message.contains("bank conflict")));

    // Error: calling `gfx_fill` without `with bank(VramAlu)`
    let bad_precond = format!("{base_target}\nfn bad2() {{ gfx_fill(1u8); }}");
    let bad_file2 = Parser::parse_str(0, &bad_precond).unwrap();
    let errs2 = Checker::check_and_lower(&bad_file2).unwrap_err();
    assert!(errs2.iter().any(|d| d.message.contains("bank conflict")));
    assert!(errs2.iter().any(|d| d.message.contains("requires `di`")));
}

#[test]
fn mem_write_fixed_addr_and_extern_static_lowering() {
    let src = r#"
            struct GameState {
                score: u16,
                lives: u8,
            }

            static mut G_STATE: GameState @ 0xEC00;

            extern "asm" {
                static mut _EXT_COUNT: u16;
                static _EXT_FLAGS: u8;
            }

            pub fn tick(v: u8) {
                G_STATE.lives = v;
                G_STATE.score = 1234u16;
                _EXT_COUNT = _EXT_COUNT +% 1u16;
                unsafe { mem_write_u8(0xF3C8, _EXT_FLAGS +% v) };
                unsafe { mem_write_u16(0xF3CA, G_STATE.score) };
            }
        "#;
    let prog = crate::compile_str(0, src).expect("should compile");
    assert_eq!(prog.globals.len(), 3);
    assert_eq!(prog.globals[0].fixed_addr, Some(0xEC00));
    assert!(!prog.globals[0].is_extern);
    assert_eq!(prog.globals[1].fixed_addr, None);
    assert!(prog.globals[1].is_extern);
    assert!(prog.globals[1].mutable);
    assert!(prog.globals[2].is_extern);
    assert!(!prog.globals[2].mutable);

    let bad = r#"
            extern "asm" {
                static _EXT_RO: u8;
            }
            fn write_ro() {
                _EXT_RO = 1u8;
            }
        "#;
    let errs = crate::compile_str(0, bad).unwrap_err();
    assert!(
        errs.iter().any(|d| d.message.contains("immutable")),
        "expected immutability error, got {errs:?}"
    );
}

#[test]
fn include_directive_and_extern_rom_const_lowering() {
    let dir = std::env::temp_dir().join(format!("aun_front_inc_test_{}", std::process::id()));
    let sub = dir.join("sub");
    std::fs::create_dir_all(&sub).unwrap();

    let main_path = dir.join("main.aun");
    let sub_path = sub.join("tables.aun");
    let leaf_path = sub.join("leaf.aun");

    std::fs::write(
        &leaf_path,
        "const BASE_OFFSET: u8 = 10u8;\nconst ROM_TBL: [u8; 4] = [1u8, 2u8, 3u8, 4u8];\n",
    )
    .unwrap();
    std::fs::write(&sub_path, "include!(\"leaf.aun\");\n").unwrap();
    std::fs::write(
        &main_path,
        r#"
                include!("sub/tables.aun");

                extern "asm" {
                    const _EXT_LUT: [u8; 4];
                }

                pub fn lookup(i: u8) -> u8 {
                    ROM_TBL[i] +% _EXT_LUT[i] +% BASE_OFFSET
                }
            "#,
    )
    .unwrap();

    let (_src, prog) = crate::compile_file(&main_path).expect("compile_file should succeed");
    assert_eq!(prog.globals.len(), 2);
    assert!(prog.globals[0].in_rom && !prog.globals[0].is_extern);
    assert_eq!(prog.globals[1].name, "_EXT_LUT");
    assert!(prog.globals[1].in_rom && prog.globals[1].is_extern && !prog.globals[1].mutable);

    // Cyclic include must error cleanly
    let cyc_a = dir.join("cyc_a.aun");
    let cyc_b = dir.join("cyc_b.aun");
    std::fs::write(&cyc_a, "include!(\"cyc_b.aun\");\n").unwrap();
    std::fs::write(&cyc_b, "include!(\"cyc_a.aun\");\n").unwrap();
    let cyc_errs = crate::compile_file(&cyc_a).unwrap_err();
    assert!(
        cyc_errs
            .iter()
            .any(|d| d.message.contains("cyclic include")),
        "expected cyclic include error, got {cyc_errs:?}"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn lowers_deduped_rom_strings_byte_strings_and_array_ref_slices() {
    let src = r#"
            const GREET: [u8; 5] = b"HELLO";

            fn sum_slice(s: &const [u8]) -> u16 {
                let mut total: u16 = s.len();
                let mut i: u16 = 0u16;
                while i < s.len() {
                    total = total +% (s[i] as u16);
                    i = i +% 1u16;
                }
                total
            }

            fn write_ref_arr(buf: &mut [u8; 4], s: &[u8]) {
                buf[0] = s[0];
                buf[1] = "XYZ"[2u8];
                buf[2] = (buf.len() as u8);
            }

            pub fn run() -> u16 {
                let mut local_arr: [u8; 4] = b"ABCD";
                write_ref_arr(&mut local_arr, "HI");
                let r_arr: &[u8; 4] = &local_arr;
                sum_slice(r_arr) +% sum_slice("AB") +% sum_slice(b"AB") +% (GREET[0] as u16)
            }
        "#;
    let prog = crate::compile_str(0, src).expect("Issue #9 sample should compile");
    let rom_str_globals: Vec<_> = prog
        .globals
        .iter()
        .filter(|g| g.name.starts_with("__aun_str_"))
        .collect();
    // `"AB"` and `b"AB"` must deduplicate into one ROM global!
    assert_eq!(
        rom_str_globals.iter().filter(|g| g.init == b"AB").count(),
        1,
        "expected deduplicated `__aun_str_*` for \"AB\": {rom_str_globals:?}"
    );
    assert!(rom_str_globals.iter().all(|g| g.in_rom && !g.mutable));
    assert_eq!(prog.globals[0].init, b"HELLO");

    // Immutable slice write must be rejected
    let bad = r#"
            fn bad_write(buf: &[u8; 4], s: &const [u8]) {
                buf[0] = s[0];
            }
        "#;
    let errs = crate::compile_str(0, bad).unwrap_err();
    assert!(
        errs.iter().any(|d| d.message.contains("immutable")),
        "expected immutability error on `&[u8; 4]`, got {errs:?}"
    );
}

#[test]
fn lowers_addr_of_fn_fixed_calls_stack_args_and_volatile() {
    let src = r#"
            volatile static mut LOCAL_TICK: u8 = 0u8;

            extern "asm" {
                volatile static mut _g_vrtc_ticks: u8;
                fn _bios_chput(c: u8 in a) @ 0x00A2;
                fn _ext_cb(x: u8 in a);
                fn _c_stack_fn(a: u8 in a, b: u8 in l, c: u8 in stack, d: u16 in stack) -> u16 in de;
            }

            fn my_fn() {}

            pub fn entry(f: u8) -> u16 {
                let p0: u16 = addr_of(my_fn);
                let p1: u16 = addr_of(_ext_cb);
                let p2: u16 = addr_of(_bios_chput);
                _bios_chput(0x41u8);
                unsafe { call_u16(p0) };
                unsafe { call_u16(p1, 7u8) };
                let v1 = _g_vrtc_ticks +% LOCAL_TICK;
                let v2 = unsafe { mem_read_u8_volatile(0x0099u16) };
                unsafe { mem_write_u16_volatile(0xF000u16, p2) };
                _c_stack_fn(1u8, f, v1 +% v2, 0x1234u16)
            }
        "#;
    let prog = crate::compile_str(0, src).expect("Issue #10 sample should compile");
    assert!(prog.globals[0].volatile);
    assert!(prog.globals[1].volatile);
    assert_eq!(prog.externs[0].fixed_addr, Some(0x00A2));
    assert_eq!(prog.externs[2].params[2].2, "stack");
    assert_eq!(prog.externs[2].params[3].2, "stack");

    let entry = prog.functions.iter().find(|f| f.name == "entry").unwrap();
    let all_insts: Vec<_> = entry.blocks.iter().flat_map(|b| &b.insts).collect();
    assert!(all_insts.iter().any(|i| matches!(
        i,
        aun_ir::IrInst::AddrFn {
            target: aun_ir::IrFnTarget::Fn(_),
            ..
        }
    )));
    assert!(all_insts.iter().any(|i| matches!(
        i,
        aun_ir::IrInst::AddrFn {
            target: aun_ir::IrFnTarget::Extern(1),
            ..
        }
    )));
    assert!(
        all_insts
            .iter()
            .any(|i| matches!(i, aun_ir::IrInst::ConstInt { val: 0x00A2, .. }))
    );
    assert!(
        all_insts
            .iter()
            .any(|i| matches!(i, aun_ir::IrInst::CallIndirect { .. }))
    );
    assert!(
        all_insts
            .iter()
            .filter(|i| matches!(i, aun_ir::IrInst::LoadPtr { volatile: true, .. }))
            .count()
            >= 3
    );
    assert!(
        all_insts
            .iter()
            .any(|i| matches!(i, aun_ir::IrInst::StorePtr { volatile: true, .. }))
    );
}

#[test]
fn resolves_inline_mod_use_pub_and_qualified_paths() {
    let src = r#"
            mod math {
                pub const BIAS: u8 = 10u8;
                pub enum Mode: u8 { Fast = 1, Slow = 2 }
                pub struct Vec2 { x: u8, y: u8 }
                fn secret_val() -> u8 { 99u8 }
                pub fn add(v: &Vec2, m: Mode) -> u8 {
                    v.x +% v.y +% (m as u8)
                }
                pub mod inner {
                    pub fn delta(x: u8) -> u8 {
                        super::secret_val() -% x
                    }
                }
            }

            use math::{Vec2, Mode, add as m_add};
            use math::inner::*;

            pub fn run() -> u8 {
                let a = Vec2 { x: 3u8, y: 4u8 };
                let b = math::Vec2 { x: math::BIAS, y: 1u8 };
                m_add(&a, Mode::Fast) +% math::add(&b, math::Mode::Slow) +% delta(9u8)
            }
        "#;
    let prog = crate::compile_str(0, src).expect("inline mod/use should compile");
    assert!(prog.functions.iter().any(|f| f.name == "run" && f.is_pub));
    assert!(
        prog.functions
            .iter()
            .any(|f| f.name == "math__add" && !f.is_pub)
    );
    assert!(
        prog.functions
            .iter()
            .any(|f| f.name == "math__inner__delta" && !f.is_pub)
    );
}

#[test]
fn rejects_private_module_and_private_items() {
    let priv_fn = r#"
            mod secret {
                fn hidden() -> u8 { 1u8 }
            }
            pub fn main() -> u8 { secret::hidden() }
        "#;
    let errs = crate::compile_str(0, priv_fn).unwrap_err();
    assert!(
        errs.iter().any(|d| d.message.contains("private")),
        "expected privacy error, got: {errs:?}"
    );

    let priv_submod = r#"
            mod outer {
                mod priv_inner {
                    pub fn f() -> u8 { 2u8 }
                }
            }
            use outer::priv_inner::f;
            pub fn main() -> u8 { f() }
        "#;
    let errs2 = crate::compile_str(0, priv_submod).unwrap_err();
    assert!(
        errs2.iter().any(|d| d.message.contains("private")),
        "expected submodule privacy error, got: {errs2:?}"
    );
}

#[test]
fn compile_file_resolves_external_mod_tree_and_multi_unit_lto() {
    let tmp = std::env::temp_dir().join(format!("aun_front_mod_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(tmp.join("audio")).unwrap();
    std::fs::create_dir_all(tmp.join("ui")).unwrap();

    std::fs::write(
        tmp.join("main.aun"),
        r#"
mod audio;
mod ui;
use audio::{Tone, sfx::blip};
use ui::badge;

fn helper() -> u8 { 5u8 }

extern "asm" {
    fn _hal_ping(v: u8 in a) clobbers(A);
}

pub fn entry() -> u8 {
    let t = Tone { pitch: 12u8 };
    _hal_ping(t.pitch);
    helper() +% t.pitch +% blip() +% badge()
}
"#,
    )
    .unwrap();

    std::fs::write(
        tmp.join("audio.aun"),
        r#"
pub mod sfx;
pub struct Tone { pitch: u8 }
"#,
    )
    .unwrap();
    std::fs::write(
        tmp.join("audio/sfx.aun"),
        r#"
pub fn blip() -> u8 { 7u8 }
"#,
    )
    .unwrap();
    std::fs::write(
        tmp.join("ui/mod.aun"),
        r#"
pub fn badge() -> u8 { 9u8 }
"#,
    )
    .unwrap();

    let (src, prog) =
        crate::compile_file(&tmp.join("main.aun")).expect("external mod tree should compile");
    assert!(src.contains("mod audio;"));
    assert!(prog.functions.iter().any(|f| f.name == "entry" && f.is_pub));
    assert!(
        prog.functions
            .iter()
            .any(|f| f.name == "audio__sfx__blip" && !f.is_pub)
    );
    assert!(
        prog.functions
            .iter()
            .any(|f| f.name == "ui__badge" && !f.is_pub)
    );

    // Now test multi-file compile_files(&[main_lto, sound]) with duplicate extern & private names
    std::fs::write(
        tmp.join("sound.aun"),
        r#"
static mut STATE: u8 = 3u8;
extern "asm" {
    fn _hal_ping(v: u8 in a) clobbers(A);
}
fn helper() -> u8 { STATE }
pub fn sound_step() -> u8 {
    _hal_ping(1u8);
    helper() +% 10u8
}
"#,
    )
    .unwrap();
    std::fs::write(
        tmp.join("main_unit.aun"),
        r#"
static mut STATE: u8 = 4u8;
extern "asm" {
    fn _hal_ping(v: u8 in a) clobbers(A);
}
fn helper() -> u8 { STATE }
pub fn run_all() -> u8 {
    helper() +% sound::sound_step()
}
"#,
    )
    .unwrap();

    let m_path = tmp.join("main_unit.aun");
    let s_path = tmp.join("sound.aun");
    let (_, lto_prog) = crate::compile_files(&[m_path.as_path(), s_path.as_path()])
        .expect("multi-file compile_files should succeed");
    assert_eq!(
        lto_prog
            .externs
            .iter()
            .filter(|e| e.name == "_hal_ping")
            .count(),
        1,
        "duplicate extern_asm declarations across units should be deduplicated"
    );
    assert!(
        lto_prog
            .functions
            .iter()
            .any(|f| f.name == "run_all" && f.is_pub)
    );
    assert!(
        lto_prog
            .functions
            .iter()
            .any(|f| f.name == "sound_step" && f.is_pub)
    );
    assert!(
        lto_prog
            .functions
            .iter()
            .any(|f| f.name == "main_unit__helper" && !f.is_pub)
    );
    assert!(
        lto_prog
            .functions
            .iter()
            .any(|f| f.name == "sound__helper" && !f.is_pub)
    );

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn cross_module_and_forward_scalar_consts_resolve_before_aggregates() {
    let tmp = std::env::temp_dir().join(format!("aun_issue16_consts_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();

    std::fs::write(
        tmp.join("game_types.aun"),
        r#"
pub const KP_1: u8 = 0x06u8;
pub const KP_2: u8 = 0x07u8;
pub const CHILD_ARR: [u8; 2] = [super::PARENT_CONST, KP_1];
"#,
    )
    .unwrap();
    std::fs::write(
        tmp.join("main.aun"),
        r#"
mod game_types;
use game_types::*;

const PARENT_CONST: u8 = 0x42u8;
const LD_NUM_PORT: [u8; 2] = [KP_1, KP_2];
const CHAIN_TOP: i8 = -CHAIN_MID;
const CHAIN_MID: i8 = CHAIN_BASE;
const CHAIN_BASE: i8 = 12i8;
static mut ST_PORT: [u8; 2] = [KP_2, KP_1];

pub fn read_vals() -> u8 {
    LD_NUM_PORT[0] +% ST_PORT[0] +% CHILD_ARR[0] +% (CHAIN_TOP as u8)
}
"#,
    )
    .unwrap();

    let (_, prog) = crate::compile_file(&tmp.join("main.aun"))
        .expect("parent aggregate referencing child mod const should compile");
    let ld = prog
        .globals
        .iter()
        .find(|g| g.name == "LD_NUM_PORT")
        .expect("LD_NUM_PORT global should exist");
    assert_eq!(ld.init, vec![0x06, 0x07]);

    let child_arr = prog
        .globals
        .iter()
        .find(|g| g.name == "game_types__CHILD_ARR")
        .expect("CHILD_ARR global should exist");
    assert_eq!(child_arr.init, vec![0x42, 0x06]);

    let st = prog
        .globals
        .iter()
        .find(|g| g.name == "ST_PORT")
        .expect("ST_PORT static should exist");
    assert_eq!(st.init, vec![0x07, 0x06]);

    let _ = std::fs::remove_dir_all(&tmp);

    let cyclic_src = r#"
const X: u8 = Y;
const Y: u8 = X;
pub fn f() -> u8 { X }
"#;
    let cyclic_file = Parser::parse_str(0, cyclic_src).unwrap();
    let errs = Checker::check_and_lower(&cyclic_file).unwrap_err();
    assert!(errs.iter().any(|d| {
        d.message
            .contains("const initializer must be a compile-time constant")
    }));
}

#[test]
fn ch559_mcs51_target_spaces_isr_using_extern_and_guards() {
    let good_src = r#"
            target ch559 : mcs51 {
                space Data  : data  @ 0x0000..0x007F;
                space XData : xdata @ 0x0000..0x17FF;
                space Sfr   : sfr   @ 0x0080..0x00FF;
                space Bit   : bit   @ 0x0080..0x00FF;
                stack IStack @ 0x0080..0x00FF;

                interrupt_controller Ch559Int {
                    disable => asm!("clr EA");
                    enable  => asm!("setb EA");
                    source Usb @ irq(8);
                }
            }

            volatile static mut EA: bool in Bit @ 0xAF;
            volatile static mut UEP0_CTRL: u8 in Sfr @ 0xDC;
            #[align(64)]
            static mut EP0_BUF: [u8; 64] in XData;
            static DESCRIPTOR: [u8; 4] = [0x12u8, 0x01u8, 0x00u8, 0x02u8];
            const TABLE_C: [u8; 2] = [1u8, 2u8];

            extern "asm" {
                static mut _USB_DMA: u16 in XData;
                fn _ch_delay(ms: u8 in dpl);
            }

            #[interrupt(Usb, using(1))]
            fn usb_isr() {
                EA = false;
                UEP0_CTRL = 0x02u8;
                EP0_BUF[0] = DESCRIPTOR[0] +% TABLE_C[0];
                _USB_DMA = 0u16;
                _ch_delay(1u8);
                EA = true;
            }
        "#;
    let file = Parser::parse_str(0, good_src).expect("CH559 target should parse");
    let prog = Checker::check_and_lower(&file).expect("CH559 target should lower cleanly");
    let target = prog.target.as_ref().unwrap();
    assert_eq!(target.arch, "mcs51");
    assert_eq!(target.spaces[0].kind, IrAddrSpace::Data);
    assert_eq!(target.spaces[1].kind, IrAddrSpace::XData);
    assert_eq!(target.spaces[2].kind, IrAddrSpace::Sfr);
    assert_eq!(target.spaces[3].kind, IrAddrSpace::Bit);
    assert_eq!(target.interrupt_controllers[0].sources[0].mode, "irq");

    let isr = prog.functions.iter().find(|f| f.name == "usb_isr").unwrap();
    assert_eq!(isr.interrupt_source.as_deref(), Some("Usb"));
    assert_eq!(isr.isr_using, Some(1));

    let ep0 = prog.globals.iter().find(|g| g.name == "EP0_BUF").unwrap();
    assert!(!ep0.in_rom);
    assert_eq!(ep0.align, 64);
    assert_eq!(ep0.space.as_deref(), Some("XData"));

    let usb_dma = prog.globals.iter().find(|g| g.name == "_USB_DMA").unwrap();
    assert!(usb_dma.is_extern);
    assert_eq!(usb_dma.space.as_deref(), Some("XData"));
    assert_eq!(prog.externs[0].clobbers, None);

    // Verify symbolic slice ops and MemFill are emitted without Z80 u32 packing or overlapping MemCopy
    let slice_src = r#"
            struct Pair { a: u8, b: u8 }
            fn sum_slice(s: &[u8]) -> u16 { (s[0] as u16) +% s.len() }
            pub fn test_ops() -> u16 {
                let a: [u16; 6] = [0x1234u16; 6];
                let p: [Pair; 4] = [Pair { a: 1u8, b: 2u8 }; 4];
                let bytes: [u8; 3] = [10u8, 20u8, 30u8];
                sum_slice(&bytes) +% (p[3].b as u16) +% a[5]
            }
        "#;
    let sfile = Parser::parse_str(0, slice_src).unwrap();
    let sprog = Checker::check_and_lower(&sfile).unwrap();
    let sum_insts: Vec<&IrInst> = sprog.functions[0].blocks[0].insts.iter().collect();
    assert!(
        sum_insts
            .iter()
            .any(|i| matches!(i, IrInst::SlicePtr { .. }))
    );
    assert!(
        sum_insts
            .iter()
            .any(|i| matches!(i, IrInst::SliceLen { .. }))
    );
    let test_insts: Vec<&IrInst> = sprog.functions[1].blocks[0].insts.iter().collect();
    assert!(
        test_insts
            .iter()
            .any(|i| matches!(i, IrInst::MakeSlice { .. }))
    );
    assert!(
        test_insts
            .iter()
            .filter(|i| matches!(i, IrInst::MemFill { .. }))
            .count()
            >= 2
    );
    assert!(
        !test_insts
            .iter()
            .any(|i| matches!(i, IrInst::MemCopy { .. })),
        "array repeat should use MemFill instead of overlapping MemCopy"
    );

    // Verify guards: &volatile -> non-volatile &T, &Sfr, &Bit, #[smc] on mcs51, io_out on mcs51, unknown space
    for (bad_src, expected_err) in [
        (
            "volatile static mut IO: u8 @ 0xF000; fn f() { let p: &u8 = &IO; }",
            "VolatileRef",
        ),
        (
            "target ch : mcs51 { space Sfr : sfr @ 0x80..0xFF; } volatile static mut P1: u8 in Sfr @ 0x90; fn f() { let p = &P1; }",
            "address-space static",
        ),
        (
            "target ch : mcs51 { space Sfr : sfr @ 0x80..0xFF; } static mut P1: u8 in Sfr @ 0x90; fn f() { let p = &P1; }",
            "address-space static",
        ),
        (
            "target ch : mcs51 { } #[dispatch(patchable)] machine M { state A; } fn f() {}",
            "#[dispatch(patchable)]",
        ),
        (
            "target ch : mcs51 { } fn f() { io_out(0x10u8, 1u8); }",
            "io_out",
        ),
        (
            "target ch : mcs51 { space XData : xdata @ 0..0xFF; } static mut V: u8 in Bogus; fn f() {}",
            "unknown target address space",
        ),
    ] {
        let f = Parser::parse_str(0, bad_src).unwrap();
        let errs = Checker::check_and_lower(&f).unwrap_err();
        assert!(
            errs.iter().any(|d| d.message.contains(expected_err)),
            "expected `{expected_err}` error for `{bad_src}`, got: {errs:?}"
        );
    }

    // #44: resident MCS-51 RAM spaces (Data, IData, XData) allow non-zero static mut initializers.
    let xdata_init_src = r#"
        target ch559 : mcs51 {
            space Data  : data  @ 0x08..0x7F;
            space IData : idata @ 0x80..0xFF;
            space XData : xdata @ 0x0000..0x17FF;
            stack IStack @ 0x80..0xFF;
        }
        static mut XBUF: [u8; 4] in XData = [0x11, 0x22, 0x33, 0x44];
        static mut XVAL: u16 in XData = 0xBEEFu16;
        pub fn main() {
            XBUF[0] = (XVAL & 0xFFu16) as u8;
        }
    "#;
    let f = Parser::parse_str(0, xdata_init_src).unwrap();
    let prog =
        Checker::check_and_lower(&f).expect("resident XData non-zero static mut should succeed");
    let xbuf = prog.globals.iter().find(|g| g.name == "XBUF").unwrap();
    assert_eq!(xbuf.init, vec![0x11, 0x22, 0x33, 0x44]);
    let xval = prog.globals.iter().find(|g| g.name == "XVAL").unwrap();
    assert_eq!(xval.init, vec![0xEF, 0xBE]);
}

#[test]
fn issue210_deref_assign_after_block_like_expr_stmt() {
    let src = r#"
        struct P { x: u8, y: u16 }
        const T: [P; 2] = [P { x: 1u8, y: 2u16 }, P { x: 3u8, y: 4u16 }];

        pub fn pos(idx: u8, x: &mut u8, y: &mut u16) {
            if idx >= 2u8 {
                return;
            }
            *x = T[idx as u16].x;
            *y = T[idx as u16].y;
        }

        pub fn block_variants(flag: bool, out: &mut u8) -> u8 {
            match flag {
                true => { *out = 1u8; }
                false => { *out = 2u8; }
            }
            *out = *out +% 10u8;
            {
                let _t: u8 = 0u8;
            }
            *out = *out +% 1u8;
            unsafe {
                let _u: u8 = 0u8;
            }
            *out = *out +% 2u8;
            if flag { *out } else { 0u8 }
        }
    "#;
    let f = Parser::parse_str(0, src).expect("parse #210");
    Checker::check_and_lower(&f).expect("check #210");
}

#[test]
fn issue191_explicit_specialize_attr_validation_and_lowering() {
    let ok_src = r#"
        enum Channel : u8 { Ch0 = 0, Ch1 = 1 }

        #[inline(never)]
        #[specialize(ch, shift)]
        fn write_ch(ch: Channel, val: u8, shift: u8) -> u8 {
            ((val << shift) +% (ch as u8))
        }

        pub fn main() -> u8 {
            write_ch(Channel::Ch0, 3u8, 2u8) +% write_ch(Channel::Ch1, 5u8, 1u8)
        }
    "#;
    let f = Parser::parse_str(0, ok_src).expect("parse #191");
    let mut prog = Checker::check_and_lower(&f).expect("check #191");
    let callee = prog
        .functions
        .iter()
        .find(|fn_| fn_.name == "write_ch")
        .unwrap();
    assert_eq!(
        prog.specialize_params.get(&callee.id).map(Vec::as_slice),
        Some(&[0usize, 2usize][..])
    );

    // Even under OptGoal::Size, explicit #[specialize] creates specialized clones with 1 remaining param (`val`).
    prog.opt_goal = OptGoal::Size;
    aun_ir::opt::optimize_program(&mut prog);
    let specs: Vec<_> = prog
        .functions
        .iter()
        .filter(|fn_| fn_.name.starts_with("write_ch__spec_"))
        .collect();
    assert_eq!(
        specs.len(),
        2,
        "expected 2 specialized clones under OptGoal::Size"
    );
    for s in specs {
        assert_eq!(
            s.param_count, 1,
            "specialized constant params should be dropped"
        );
    }

    // Reject invalid usages of #[specialize]
    for (bad_src, expected_err) in [
        (
            "#[specialize] fn f(x: u8) -> u8 { x }",
            "requires at least one parameter",
        ),
        (
            "#[specialize(nope)] fn f(x: u8) -> u8 { x }",
            "unknown parameter `nope`",
        ),
        (
            "#[specialize(x, x)] fn f(x: u8) -> u8 { x }",
            "duplicate parameter `x`",
        ),
        (
            "#[specialize(p)] fn f(p: &u8) -> u8 { *p }",
            "requires a scalar integer, bool, or enum",
        ),
        (
            "#[reentrant] #[specialize(x)] fn f(x: u8) -> u8 { x }",
            "cannot combine `#[specialize]` with `#[reentrant]`",
        ),
    ] {
        let f = Parser::parse_str(0, bad_src).unwrap();
        let errs = Checker::check_and_lower(&f).unwrap_err();
        assert!(
            errs.iter().any(|d| d.message.contains(expected_err)),
            "expected `{expected_err}` for `{bad_src}`, got: {errs:?}"
        );
    }
}

#[test]
fn issue189_cursor_and_cursor_mut_typecheck_and_lowering() {
    let ok_src = r#"
        const STREAM: [u8; 6] = [0x10u8, 0x20u8, 0x30u8, 0x40u8, 0x50u8, 0x60u8];
        static mut DST: [u8; 4] = [0u8; 4];

        pub fn decode(src: &const [u8], dst: &mut [u8]) -> u16 {
            let mut r: Cursor = Cursor::new(src);
            let mut w: CursorMut = CursorMut::new(dst);
            let first: u8 = r.peek_u8();
            let a: u8 = r.next_u8();
            r.skip(2u8);
            let b: u8 = r.next_u8();
            w.write_u8(first);
            w.write_u8(a);
            w.write_u8(b);
            if !r.is_empty() {
                w.write_u8(r.next_u8());
            }
            r.remaining()
        }

        pub fn main() -> u16 {
            decode(&STREAM[..], &mut DST[..])
        }
    "#;
    let f = Parser::parse_str(0, ok_src).expect("parse #189");
    let prog = Checker::check_and_lower(&f).expect("check #189");
    let dec = prog
        .functions
        .iter()
        .find(|fn_| fn_.name == "decode")
        .unwrap();
    assert!(
        dec.blocks.iter().any(|bb| bb
            .insts
            .iter()
            .any(|i| matches!(i, IrInst::FieldAddr { byte_offset: 1, .. }))),
        "expected Cursor stepping to lower to FieldAddr {{ byte_offset: 1 }}"
    );

    // Reject AD-3 escapes and mutability violations
    for (bad_src, expected_err) in [
        ("struct S { c: Cursor }", "second-class cursor"),
        (
            "fn f(s: &[u8]) { let c = Cursor::new(s); let _ = c.next_u8(); }",
            "immutable cursor",
        ),
        (
            "fn f(s: &[u8]) { let mut c = Cursor::new(s); c.write_u8(1u8); }",
            "read-only `Cursor`",
        ),
        (
            "fn f(s: &[u8]) { let mut c = CursorMut::new(s); c.write_u8(1u8); }",
            "requires a mutable",
        ),
    ] {
        let f = Parser::parse_str(0, bad_src).unwrap();
        let errs = Checker::check_and_lower(&f).unwrap_err();
        assert!(
            errs.iter().any(|d| d.message.contains(expected_err)),
            "expected `{expected_err}` for `{bad_src}`, got: {errs:?}"
        );
    }
}

#[test]
fn nested_hsm_tree_state_buffers_and_boundary_checks() {
    let ok_src = r#"
            target pc88sr : z80 {
                space MainRam @ 0x0100..0xBFFF;
                stack MainStack @ 0xBE00..0xBFFF;
                bank_group HighWindow @ 0xC000..0xFFFF {
                    bank HighMainRam @ 0xC000..0xEFFF;
                    default HighMainRam;
                    switch(to) {
                        HighMainRam => { io_out(0x35, 0x00); }
                    }
                }
                on_swap(ops: &const [LoadOp]) => app_swap(ops);
            }

            fn app_swap(ops: &const [LoadOp]) {}

            #[overlay(App::InGame)]
            extern "asm" {
                fn physics_step(v: u8 in A) clobbers(AF);
            }

            machine App {
                total_score: u16,

                #[swap_boundary]
                state Title { cursor: u8 };

                #[swap_boundary]
                state InGame {
                    lives: u8,
                    static mut ITEM_BUF: [u8; 64] in HighMainRam;

                    #[swap_boundary]
                    state Stage1 {
                        wave: u8,
                        static mut STAGE_BUF: [u8; 32] in HighMainRam;
                    };

                    #[swap_boundary]
                    state Stage2 {
                        boss_hp: u8,
                        static mut STAGE_BUF: [u8; 48] in HighMainRam;
                    };

                    initial Stage1;
                }

                transitions {
                    Title          -> InGame;
                    InGame::Stage1 -> InGame::Stage2;
                    InGame         -> Title;
                }

                on Title {
                    fn update(&mut self) {
                        goto InGame::Stage1 { lives: 3u8, wave: 1u8 };
                    }
                }

                on InGame {
                    fn shared_tick(&mut self) {
                        self.lives = self.lives +% 0u8;
                    }
                }

                on InGame::Stage1 {
                    fn update(&mut self) {
                        physics_step(self.lives);
                        ITEM_BUF[0] = self.wave;
                        STAGE_BUF[0] = self.lives;
                        goto InGame::Stage2 { boss_hp: 99u8 };
                    }
                }

                on InGame::Stage2 {
                    fn update(&mut self) {
                        STAGE_BUF[0] = self.boss_hp;
                        goto Title { cursor: 0u8 };
                    }
                }
            }

            pub fn check_state(a: &App) -> bool {
                is_state!(a, App::InGame) || is_state!(a, App::InGame::Stage1)
            }
        "#;
    let file = Parser::parse_str(0, ok_src).expect("nested HSM parse");
    let prog = Checker::check_and_lower(&file).expect("nested HSM check");
    let mdef = &prog.machines[0];
    // Title=0, InGame=1 (leaf_range 2..=3), Stage1=2, Stage2=3
    assert_eq!(mdef.states.len(), 4);
    assert_eq!(mdef.states[1].name, "InGame");
    assert!(!mdef.states[1].is_leaf);
    assert_eq!(mdef.states[1].leaf_range, (2, 3));
    assert_eq!(mdef.states[2].parent, Some(1));
    assert_eq!(mdef.states[3].parent, Some(1));
    assert!(prog.externs[0].owner_state == Some((0, 1)));
    assert!(mdef.states[2].methods.contains_key("shared_tick"));
    assert!(mdef.states[3].methods.contains_key("shared_tick"));

    // Accessing STAGE_BUF outside its owning state must fail!
    let bad_buf2 = r#"
            machine App {
                state Title { x: u8 }
                state InGame {
                    static mut BUF: [u8; 8];
                }
                on Title {
                    fn bad(&mut self) {
                        BUF[0] = 1u8;
                    }
                }
            }
        "#;
    let bf = Parser::parse_str(0, bad_buf2).unwrap();
    let berrs = Checker::check_and_lower(&bf).unwrap_err();
    assert!(
        berrs
            .iter()
            .any(|d| d.message.contains("state-scoped buffer")),
        "expected state-scoped buffer error, got: {berrs:?}"
    );
}

#[test]
fn cfg_test_filtering_and_mock_attr_across_all_item_kinds() {
    let src = r#"
            #[cfg(test)]
            const TEST_CONST: u8 = 7u8;

            #[cfg(test)]
            struct TestStruct { x: u8 }

            #[cfg(test)]
            enum TestEnum : u8 { A = 1 }

            #[cfg(test)]
            machine TestMach { state Idle; }

            #[cfg(test)]
            static mut TEST_STAT: u8 = 3u8;

            #[cfg(test)]
            extern "asm" {
                fn _test_only_ext(v: u8 in a) clobbers(A);
            }

            #[cfg(test)]
            mod test_mod {
                pub fn helper() -> u8 { 1u8 }
            }

            #[cfg(test)]
            #[mock("_prod_ext")]
            fn mock_prod_ext(v: u8) -> u8 {
                TEST_STAT = TEST_CONST;
                let _s = TestStruct { x: (TestEnum::A as u8) };
                let _m = TestMach::new();
                v +% test_mod::helper()
            }

            extern "asm" {
                fn _prod_ext(v: u8 in a) -> u8 in a;
            }

            pub fn prod_entry(x: u8) -> u8 {
                _prod_ext(x)
            }
        "#;

    // Production compile strips all #[cfg(test)] items cleanly.
    let prod =
        crate::compile_str(0, src).expect("production compile_str should strip #[cfg(test)]");
    assert_eq!(prod.functions.len(), 1);
    assert_eq!(prod.functions[0].name, "prod_entry");
    assert!(prod.structs.iter().all(|s| s.name != "TestStruct"));
    assert!(prod.machines.is_empty());
    assert!(prod.globals.is_empty());
    assert_eq!(prod.externs.len(), 1);
    assert_eq!(prod.externs[0].name, "_prod_ext");

    // Test compile preserves #[cfg(test)] items and lowers #[mock("_prod_ext")].
    let test_prog = crate::compile_str_for_test(0, src)
        .expect("compile_str_for_test should include #[cfg(test)]");
    let mock_fn = test_prog
        .functions
        .iter()
        .find(|f| f.name == "mock_prod_ext")
        .expect("mock_prod_ext should be present in test build");
    assert_eq!(mock_fn.mock_target.as_deref(), Some("_prod_ext"));
    assert!(test_prog.structs.iter().any(|s| s.name == "TestStruct"));
    assert!(test_prog.machines.iter().any(|m| m.name == "TestMach"));
    assert!(test_prog.globals.iter().any(|g| g.name == "TEST_STAT"));
    assert!(test_prog.externs.iter().any(|e| e.name == "_test_only_ext"));
}

#[test]
fn multi_file_test_allows_extern_asm_to_coexist_with_aun_impls_and_mocks() {
    let tmp = std::env::temp_dir().join(format!("aun_front_mock_coexist_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();

    std::fs::write(
        tmp.join("stage1.aun"),
        r#"
                extern "asm" {
                    static mut _g_tick: u8;
                    fn _hal_ping(v: u8 in a) -> u8 in a;
                    fn _hal_pong(v: u8 in a) -> u8 in a;
                    fn _hal_priv(v: u8 in a) -> u8 in a;
                }

                pub fn step(x: u8) -> u8 {
                    _g_tick = _g_tick +% 1u8;
                    _hal_ping(x) +% _hal_pong(x) +% _hal_priv(x)
                }
            "#,
    )
    .unwrap();
    std::fs::write(
        tmp.join("physics.aun"),
        r#"
                static mut _g_tick: u8 = 10u8;

                pub fn hal_pong(v: u8) -> u8 {
                    v +% 2u8
                }
            "#,
    )
    .unwrap();
    std::fs::write(
        tmp.join("harness.aun"),
        r#"
                #[cfg(test)]
                #[mock("_hal_ping")]
                fn mock_ping(v: u8) -> u8 {
                    v +% 1u8
                }

                #[cfg(test)]
                pub fn _hal_pong_unused() {}

                #[cfg(test)]
                fn _hal_priv(v: u8) -> u8 {
                    v +% 3u8
                }

                #[cfg(test)]
                #[test]
                fn test_all() {
                    assert!(stage1::step(1u8) == 9u8);
                }
            "#,
    )
    .unwrap();

    let s1 = tmp.join("stage1.aun");
    let ph = tmp.join("physics.aun");
    let ha = tmp.join("harness.aun");
    // Test both file orderings (stage1 first and harness first)
    let (_, prog1) = crate::compile_files_for_test(&[s1.as_path(), ph.as_path(), ha.as_path()])
        .expect("multi-file compile_files_for_test should succeed");
    let (_, prog2) = crate::compile_files_for_test(&[ha.as_path(), ph.as_path(), s1.as_path()])
        .expect("multi-file compile_files_for_test (harness first) should succeed");
    for prog in [&prog1, &prog2] {
        assert!(
            prog.functions
                .iter()
                .any(|f| f.mock_target.as_deref() == Some("_hal_ping"))
        );
        assert!(
            prog.functions
                .iter()
                .any(|f| f.is_pub && f.name == "hal_pong")
        );
        assert!(
            prog.functions
                .iter()
                .any(|f| f.name == "harness___hal_priv")
        );
        assert!(
            prog.globals
                .iter()
                .any(|g| g.is_extern && g.name == "_g_tick")
        );
        assert!(
            prog.globals
                .iter()
                .any(|g| !g.is_extern && g.name == "physics___g_tick")
        );
    }

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn critical_owned_by_and_spsc_queue_checks() {
    // 1. Valid usage: #[owned_by(Vrtc)], critical { ... } (including nested omission),
    //    #[requires(di)], with bank(...) requires di, and lock-free SPSC Queue<T, N>.
    let ok_src = r#"
            target pc88sr : z80 {
                space MainRam @ 0x0100..0xBFFF;
                bank_group G @ 0xC000..0xFFFF {
                    bank Normal @ 0xC000..0xFFFF;
                    bank CritBank @ 0xC000..0xFFFF requires di;
                    default Normal;
                    switch(to) {
                        Normal => { io_out(0x30, 0); }
                        CritBank => { io_out(0x30, 1); }
                    }
                }
                interrupt_controller Pic {
                    disable => asm!("di");
                    enable  => asm!("ei");
                    source Vrtc @ im2(0xF300);
                    source Timer @ im2(0xF302);
                }
            }

            struct Event {
                kind: u8,
                arg: u16,
            }

            #[owned_by(Vrtc)]
            static mut VRTC_TICKS: u16 = 0u16;

            #[owned_by(Vrtc)]
            static mut VRTC_ARR: [u8; 4] = [0u8; 4];

            static mut EV_Q: Queue<Event, 4>;
            static mut TX_Q: Queue<u8, 8>;

            #[interrupt(Vrtc)]
            fn vrtc_isr() {
                // Direct access to Vrtc-owned globals without `critical`
                VRTC_TICKS = VRTC_TICKS +% 1u16;
                VRTC_ARR[0] = (VRTC_TICKS as u8);
                // Nested `critical` inside ISR must NOT emit duplicate CriticalEnter/Exit
                critical {
                    VRTC_TICKS = VRTC_TICKS +% 1u16;
                }
                // ISR is sole producer for EV_Q and sole consumer for TX_Q (zero `critical`)
                EV_Q.push(Event { kind: 1u8, arg: VRTC_TICKS });
                let mut b: u8 = 0u8;
                let _ok: bool = TX_Q.pop(&mut b);
            }

            #[requires(di)]
            fn read_vrtc_with_di() -> u16 {
                VRTC_TICKS
            }

            pub fn main_step() -> u16 {
                let mut sum: u16 = 0u16;
                // Main reads Vrtc-owned global inside `critical { ... }`
                let snap: u16 = critical {
                    // Nested critical must omit inner CriticalEnter/Exit
                    let inner: u16 = critical { VRTC_TICKS };
                    inner +% (VRTC_ARR[0] as u16)
                };
                sum = sum +% snap;
                // `with bank(CritBank)` has `requires di`
                with bank(CritBank) {
                    sum = sum +% read_vrtc_with_di();
                }
                // `#[requires(di)]` function called inside `critical`
                critical {
                    sum = sum +% read_vrtc_with_di();
                }
                // Main is sole consumer for EV_Q and sole producer for TX_Q (zero `critical`)
                let mut ev: Event = Event { kind: 0u8, arg: 0u16 };
                if !EV_Q.is_empty() && EV_Q.len() > 0u8 {
                    if EV_Q.pop(&mut ev) {
                        sum = sum +% ev.arg;
                    }
                }
                TX_Q.push(7u8);
                sum
            }
        "#;
    let file = Parser::parse_str(0, ok_src).expect("valid owned_by/critical/queue should parse");
    let prog = Checker::check_and_lower(&file).expect("valid owned_by/critical/queue should pass");

    let g_ticks = prog
        .globals
        .iter()
        .find(|g| g.name == "VRTC_TICKS")
        .unwrap();
    assert_eq!(g_ticks.owned_by_irq.as_deref(), Some("Vrtc"));
    let g_evq = prog.globals.iter().find(|g| g.name == "EV_Q").unwrap();
    assert_eq!(prog.type_size(&g_evq.ty), 3 * 4 + 2);

    // Verify nested `critical` inside `#[interrupt]` emitted 0 CriticalEnter/Exit
    let isr = prog
        .functions
        .iter()
        .find(|f| f.name == "vrtc_isr")
        .unwrap();
    let isr_crit_enters: usize = isr
        .blocks
        .iter()
        .flat_map(|b| &b.insts)
        .filter(|i| matches!(i, IrInst::CriticalEnter | IrInst::CriticalExit))
        .count();
    assert_eq!(isr_crit_enters, 0, "ISR should not emit CriticalEnter/Exit");

    // Verify nested `critical` in main_step emitted exactly 2 CriticalEnter + 2 CriticalExit
    let main_fn = prog
        .functions
        .iter()
        .find(|f| f.name == "main_step")
        .unwrap();
    let main_enters: usize = main_fn
        .blocks
        .iter()
        .flat_map(|b| &b.insts)
        .filter(|i| matches!(i, IrInst::CriticalEnter))
        .count();
    let main_exits: usize = main_fn
        .blocks
        .iter()
        .flat_map(|b| &b.insts)
        .filter(|i| matches!(i, IrInst::CriticalExit))
        .count();
    assert_eq!(
        main_enters, 2,
        "nested critical must omit inner CriticalEnter"
    );
    assert_eq!(
        main_exits, 2,
        "nested critical must omit inner CriticalExit"
    );

    // 2. Negative tests
    for (bad_src, expected_err) in [
        // Unsynchronized read of #[owned_by(Vrtc)] in main
        (
            r#"
                #[owned_by(Vrtc)] static mut X: u8 = 0u8;
                fn main() -> u8 { X }
                "#,
            "#[owned_by(Vrtc)]",
        ),
        // Unsynchronized write to #[owned_by(Vrtc)]
        (
            r#"
                #[owned_by(Vrtc)] static mut X: u8 = 0u8;
                fn main() { X = 1u8; }
                "#,
            "#[owned_by(Vrtc)]",
        ),
        // Unsynchronized address-of #[owned_by(Vrtc)]
        (
            r#"
                #[owned_by(Vrtc)] static mut X: u8 = 0u8;
                fn main() -> u16 { addr_of(X) }
                "#,
            "#[owned_by(Vrtc)]",
        ),
        // Unsynchronized machine global #[owned_by(Vrtc)]
        (
            r#"
                machine Timer { state Idle { c: u8 }; initial Idle; }
                #[owned_by(Vrtc)] static mut M: Timer;
                fn main() { M.goto(Idle { c: 1u8 }); }
                "#,
            "#[owned_by(Vrtc)]",
        ),
        // Calling #[requires(di)] without `di`
        (
            r#"
                #[owned_by(Vrtc)] static mut X: u8 = 0u8;
                #[requires(di)] fn helper() -> u8 { X }
                fn main() -> u8 { helper() }
                "#,
            "requires `di`",
        ),
        // Unknown interrupt source in #[owned_by(Bogus)]
        (
            r#"
                target pc : z80 {
                    interrupt_controller Pic {
                        disable => asm!("di");
                        enable  => asm!("ei");
                        source Vrtc @ im2(0xF300);
                    }
                }
                #[owned_by(Bogus)] static mut X: u8 = 0u8;
                fn main() {}
                "#,
            "unknown interrupt source `Bogus`",
        ),
        // Non-power-of-two Queue<u8, 6>
        (
            "static mut Q: Queue<u8, 6>; fn main() {}",
            "power of two in 2..=128",
        ),
        // Out-of-range Queue<u8, 1> and Queue<u8, 256>
        (
            "static mut Q: Queue<u8, 1>; fn main() {}",
            "power of two in 2..=128",
        ),
        (
            "static mut Q: Queue<u8, 256>; fn main() {}",
            "power of two in 2..=128",
        ),
        // Multi-producer push from both main and ISR
        (
            r#"
                static mut Q: Queue<u8, 4>;
                #[interrupt(Vrtc)]
                fn isr() { let _ = Q.push(1u8); }
                fn main() { let _ = Q.push(2u8); }
                "#,
            "SPSC safety violation",
        ),
        // Multi-consumer pop from both main and ISR
        (
            r#"
                static mut Q: Queue<u8, 4>;
                #[interrupt(Vrtc)]
                fn isr() { let mut x: u8 = 0u8; let _ = Q.pop(&mut x); }
                fn main() { let mut y: u8 = 0u8; let _ = Q.pop(&mut y); }
                "#,
            "SPSC safety violation",
        ),
        // Multi-producer via helper called from ISR + main
        (
            r#"
                static mut Q: Queue<u8, 4>;
                fn enqueue(v: u8) { let _ = Q.push(v); }
                #[interrupt(Vrtc)]
                fn isr() { enqueue(1u8); }
                fn main() { enqueue(2u8); }
                "#,
            "SPSC safety violation",
        ),
    ] {
        let f = Parser::parse_str(0, bad_src).expect("negative test should parse");
        let errs = Checker::check_and_lower(&f).unwrap_err();
        assert!(
            errs.iter().any(|d| d.message.contains(expected_err)),
            "expected `{expected_err}` for:\n{bad_src}\ngot: {errs:?}"
        );
    }
}

#[test]
fn non_zero_static_mut_rejected_on_banked_and_state_scoped() {
    for bad_src in [
        r#"
            target pc : z80 {
                bank_group W @ 0x8000..0xBFFF {
                    bank B0 @ 0x8000..0x9FFF;
                    default B0;
                    switch(to) { B0 => {} }
                }
            }
            static mut X: u8 in B0 = 1u8;
            fn main() {}
            "#,
        r#"
            target pc : z80 {
                bank_group W @ 0x8000..0xBFFF {
                    bank B0 @ 0x8000..0x9FFF;
                    default B0;
                    switch(to) { B0 => {} }
                }
            }
            #[space(B0)]
            static mut X: [u8; 2] = [0u8, 1u8];
            fn main() {}
            "#,
        r#"
            machine Game {
                state Play {
                    static mut SCORE: u16 = 42u16;
                }
                initial Play;
            }
            fn main() {}
            "#,
    ] {
        let f = Parser::parse_str(0, bad_src).expect("should parse");
        let errs = Checker::check_and_lower(&f).unwrap_err();
        assert!(
            errs.iter().any(|d| d.message.contains("non-zero")),
            "expected non-zero initializer diagnostic for:\n{bad_src}\ngot: {errs:?}"
        );
    }

    // Zero-initialized banked and state-scoped `static mut` remain valid.
    let ok_src = r#"
            target pc : z80 {
                bank_group W @ 0x8000..0xBFFF {
                    bank B0 @ 0x8000..0x9FFF;
                    default B0;
                    switch(to) { B0 => {} }
                }
            }
            static mut B_ZERO: u8 in B0 = 0u8;
            #[space(B0)]
            static mut B_ARR: [u8; 4] = [0u8; 4];
            machine Game {
                state Play {
                    static mut BUF: [u8; 4] = [0u8; 4];
                }
                initial Play;
            }
            fn main() {}
        "#;
    let f = Parser::parse_str(0, ok_src).expect("should parse");
    Checker::check_and_lower(&f).expect("zero-initialized banked/state statics must succeed");
}

#[test]
fn export_name_attribute_eq_and_call_forms() {
    let ok_src = r#"
            #[export_name = "_custom_g"]
            pub static mut G: u16 = 0x1234u16;

            #[export_name("stage1_on_target_hit")]
            pub fn on_hit() -> u16 { G }

            fn main() {}
        "#;
    let f = Parser::parse_str(0, ok_src).expect("should parse");
    let prog = Checker::check_and_lower(&f).expect("should lower export_name");
    let g = prog.globals.iter().find(|g| g.name == "G").unwrap();
    assert_eq!(g.export_name.as_deref(), Some("_custom_g"));
    let func = prog.functions.iter().find(|f| f.name == "on_hit").unwrap();
    assert_eq!(func.export_name.as_deref(), Some("stage1_on_target_hit"));

    let bad_src = r#"
            #[export_name = ""]
            pub fn bad() {}
            fn main() {}
        "#;
    let f_bad = Parser::parse_str(0, bad_src).expect("should parse");
    let errs = Checker::check_and_lower(&f_bad).unwrap_err();
    assert!(!errs.is_empty());
}

#[test]
fn aggregate_return_sret_lowering_and_extern_rejection() {
    let ok_src = r#"
            struct Pair { a: u8, b: u16 }
            fn make_pair(x: u8, y: u16) -> Pair {
                Pair { a: x, b: y }
            }
            fn main() -> u16 {
                make_pair(3u8, 42u16).b
            }
        "#;
    let f_ok = Parser::parse_str(0, ok_src).expect("should parse");
    let prog = Checker::check_and_lower(&f_ok).expect("should lower aggregate return");
    aun_ir::verify::verify_program(&prog).expect("MIR should verify cleanly");
    let make_pair = prog
        .functions
        .iter()
        .find(|f| f.name == "make_pair")
        .unwrap();
    assert_eq!(make_pair.ret_ty, IrType::Unit);
    assert_eq!(make_pair.param_count, 3);
    assert_eq!(make_pair.locals[2].name, "__sret");
    assert!(matches!(
        make_pair.locals[2].ty,
        IrType::Ref { mutable: true, .. }
    ));

    let bad_extern = r#"
            struct Pair { a: u8, b: u16 }
            extern "asm" {
                fn _ext_pair() -> Pair in hl;
            }
            fn main() {}
        "#;
    let f_bad = Parser::parse_str(0, bad_extern).expect("should parse");
    let errs = Checker::check_and_lower(&f_bad).unwrap_err();
    assert!(
        errs.iter()
            .any(|d| d.message.contains("cannot return aggregate type")),
        "expected aggregate return rejection for extern asm, got: {errs:?}"
    );
}

#[test]
fn inline_and_cold_attributes_lower_and_validate() {
    let ok_src = r#"
            #[inline]
            fn always_short() -> u8 { 1u8 }

            #[inline(always)]
            pub fn always_pub() -> u8 { 2u8 }

            #[inline(never)]
            fn never_inline() -> u8 { 3u8 }

            #[cold]
            fn cold_helper() -> u8 { 4u8 }

            pub fn main() -> u8 {
                always_short() +% always_pub() +% never_inline() +% cold_helper()
            }
        "#;
    let file = Parser::parse_str(0, ok_src).expect("should parse");
    let prog = Checker::check_and_lower(&file).expect("should lower inline hints");
    let hint_of = |name: &str| {
        prog.functions
            .iter()
            .find(|f| f.name == name)
            .unwrap()
            .inline_hint
    };
    assert_eq!(hint_of("always_short"), InlineHint::Always);
    assert_eq!(hint_of("always_pub"), InlineHint::Always);
    assert_eq!(hint_of("never_inline"), InlineHint::Never);
    assert_eq!(hint_of("cold_helper"), InlineHint::Never);
    assert_eq!(hint_of("main"), InlineHint::Auto);

    let bad_conflict = r#"
            #[inline(always)]
            #[cold]
            fn bad() -> u8 { 0u8 }
            fn main() {}
        "#;
    let f_bad = Parser::parse_str(0, bad_conflict).expect("should parse");
    assert!(Checker::check_and_lower(&f_bad).is_err());

    let bad_arg = r#"
            #[inline(bogus)]
            fn bad() -> u8 { 0u8 }
            fn main() {}
        "#;
    let f_bad2 = Parser::parse_str(0, bad_arg).expect("should parse");
    assert!(Checker::check_and_lower(&f_bad2).is_err());
}

#[test]
fn extern_asm_wcet_and_max_iters_contracts_lower_and_validate() {
    let ok_src = r#"
            extern "asm" {
                #[wcet(1200T)]
                #[stack(24)]
                fn _s2_volt_pick_target(a: u8 in a) -> u8 in a;

                #[max_iters(16)]
                #[stack(16B)]
                fn _fast_loop(n: u8 in b);

                #[max_iters(_psp_loop = 8)]
                #[max_iters(_psp_inner = 4)]
                fn _physics_spawn_particles(n: u8 in a);
            }

            pub fn main() -> u8 {
                _fast_loop(3u8);
                _physics_spawn_particles(2u8);
                _s2_volt_pick_target(1u8)
            }
        "#;
    let file = Parser::parse_str(0, ok_src).expect("should parse");
    let prog = Checker::check_and_lower(&file).expect("should lower extern WCET contracts");
    assert_eq!(prog.externs[0].wcet_tstates, Some(1200));
    assert_eq!(prog.externs[0].stack_bytes, Some(24));
    assert_eq!(prog.externs[1].max_iters, Some(16));
    assert_eq!(prog.externs[1].stack_bytes, Some(16));
    assert_eq!(prog.externs[2].loop_bounds.get("_psp_loop"), Some(&8));
    assert_eq!(prog.externs[2].loop_bounds.get("_psp_inner"), Some(&4));

    for bad_src in [
        r#"extern "asm" { #[wcet(nope)] fn _bad(); } fn main() {}"#,
        r#"extern "asm" { #[stack(nope)] fn _bad(); } fn main() {}"#,
        r#"extern "asm" { #[stack(4)] #[stack(8)] fn _bad(); } fn main() {}"#,
        r#"extern "asm" { #[max_iters(abc)] fn _bad(); } fn main() {}"#,
        r#"extern "asm" { #[max_iters(= 4)] fn _bad(); } fn main() {}"#,
    ] {
        let bf = Parser::parse_str(0, bad_src).expect("should parse");
        assert!(
            Checker::check_and_lower(&bf).is_err(),
            "expected invalid contract error for:\n{bad_src}"
        );
    }
}

#[test]
fn state_buffer_zero_on_enter_and_export_asm_layout_validate() {
    let ok_src = r#"
            target pc88sr : z80 {
                space MainRam @ 0x0100..0xEBFF;
                space HighMainRam @ 0xED00..0xF0FF;
            }
            struct Stage2State {
                boss_hp: u8,
                timer: u16,
            }
            machine Game {
                initial Stage1;
                state Stage1 { x: u8 }
                state Stage2 {
                    #[zero_on_enter]
                    #[export_asm_layout]
                    static mut S2_STATE: Stage2State in HighMainRam;

                    #[export_asm_layout("CUSTOM")]
                    static mut S2_AUX: Stage2State in HighMainRam;
                }
                transitions {
                    Stage1 -> Stage2;
                    Stage2 -> Stage1;
                }
            }
            fn main() {}
        "#;
    let file = Parser::parse_str(0, ok_src).expect("should parse");
    let prog = Checker::check_and_lower(&file).expect("should lower state_buffers attrs");
    let s2 = prog
        .globals
        .iter()
        .find(|g| g.name == "Game__Stage2__S2_STATE")
        .expect("S2_STATE global");
    assert!(s2.zero_on_enter);
    assert_eq!(s2.export_asm_layout.as_deref(), Some(""));
    assert_eq!(s2.space.as_deref(), Some("HighMainRam"));
    assert_eq!(s2.owner_state, Some((0, 1)));

    let s2_aux = prog
        .globals
        .iter()
        .find(|g| g.name == "Game__Stage2__S2_AUX")
        .expect("S2_AUX global");
    assert!(!s2_aux.zero_on_enter);
    assert_eq!(s2_aux.export_asm_layout.as_deref(), Some("CUSTOM"));

    for bad_src in [
        r#"
                #[zero_on_enter]
                static mut X: u8 = 0u8;
                fn main() {}
            "#,
        r#"
                machine M {
                    initial A;
                    state A {
                        #[zero_on_enter]
                        static X: u8 = 0u8;
                    }
                }
                fn main() {}
            "#,
        r#"
                #[export_asm_layout("1BAD")]
                static mut X: u8 = 0u8;
                fn main() {}
            "#,
    ] {
        let bf = Parser::parse_str(0, bad_src).expect("should parse");
        assert!(
            Checker::check_and_lower(&bf).is_err(),
            "expected validation error for:\n{bad_src}"
        );
    }
}

#[test]
fn multi_space_swap_boundary_lowers_and_validates() {
    let ok_src = r#"
            target pc88 : z80 {
                space MainRam @ 0x0100..0x7FFF;
                space Stage3High @ 0xD600..0xDF7F;
                stack MainStack @ 0x7E00..0x7FFF;
            }
            machine Game {
                initial Boot;
                state Boot;
                #[swap_boundary(MainRam, Stage3High)]
                state Stage3 { hp: u8 }
                transitions {
                    Boot -> Stage3;
                    Stage3 -> Boot;
                }
            }
            fn main() {}
        "#;
    let file = Parser::parse_str(0, ok_src).expect("should parse multi-space swap_boundary");
    let prog = Checker::check_and_lower(&file).expect("should lower multi-space swap_boundary");
    let st = prog.machines[0]
        .states
        .iter()
        .find(|s| s.name == "Stage3")
        .expect("Stage3 state");
    assert!(st.swap_boundary);
    assert_eq!(st.code_space.as_deref(), Some("MainRam"));
    assert_eq!(st.extra_code_spaces, vec!["Stage3High".to_string()]);

    for bad_src in [
        r#"
                target pc88 : z80 {
                    space MainRam @ 0x0100..0x7FFF;
                    stack MainStack @ 0x7E00..0x7FFF;
                }
                machine Game {
                    initial Boot;
                    state Boot;
                    #[swap_boundary(MainRam, UnknownHigh)]
                    state Stage3;
                    transitions { Boot -> Stage3; }
                }
                fn main() {}
            "#,
        r#"
                target pc88 : z80 {
                    space MainRam @ 0x0100..0x7FFF;
                    stack MainStack @ 0x7E00..0x7FFF;
                }
                machine Game {
                    initial Boot;
                    state Boot;
                    #[swap_boundary(MainRam, MainRam)]
                    state Stage3;
                    transitions { Boot -> Stage3; }
                }
                fn main() {}
            "#,
    ] {
        let bf = Parser::parse_str(0, bad_src).expect("should parse");
        assert!(
            Checker::check_and_lower(&bf).is_err(),
            "expected multi-space swap_boundary validation error for:\n{bad_src}"
        );
    }
}

#[test]
fn issue86_enums_require_explicit_conversions_in_every_typed_context() {
    let prefix = r#"
            enum Sfx: u8 { None = 0, Flip = 1 }
            enum Evt: u8 { None = 0, Launch = 1 }
            static mut K: u8;
            fn take_u8(v: u8) { K = v; }
            fn take_sfx(v: Sfx) { K = v as u8; }
        "#;
    for body in [
        "fn bad() { take_u8(Sfx::Flip); }",
        "fn bad() { take_sfx(Evt::Launch); }",
        "fn bad() { let x: u8 = Sfx::Flip; }",
        "fn bad() { let x: Sfx = 1u8; }",
        "fn bad() { K = Sfx::Flip; }",
        "fn bad() -> Sfx { Evt::Launch }",
        "fn bad() -> Sfx { return 1u8; }",
        "fn bad() { let x: Sfx = Sfx::Flip; let y: Evt = x; }",
        "fn bad() { let a: [Sfx; 1] = [Evt::Launch]; }",
        "fn bad() { let x = Sfx::Flip == Evt::Launch; }",
        "fn bad() { let x = Sfx::Flip + Sfx::Flip; }",
        "fn bad() { let x = -Sfx::Flip; }",
        "fn bad() { let a = [Sfx::Flip, Evt::Launch]; }",
        "fn bad() { let a = if true { Sfx::Flip } else { Evt::Launch }; }",
        "fn bad() { let a: Sfx = 1Sfx; }",
        "static BAD: Sfx = 1Sfx;",
        "static BAD: Sfx = 1.5;",
        "static BAD: Sfx = true as Sfx;",
        "mod a { pub enum T: u8 { A = 0 } } mod b { pub enum T: u8 { A = 0 } } fn bad(x: a::T) -> b::T { x }",
        "const BAD: u8 = Sfx::Flip;",
        "const BAD: Sfx = Evt::Launch;",
        "static BAD: Sfx = 1u8;",
        "static BAD: Sfx = true;",
        "static BAD: u8 = Sfx::Flip;",
        "struct S { s: Sfx } static BAD: S = S { s: Evt::Launch };",
    ] {
        assert!(
            crate::compile_str(0, &format!("{prefix}\n{body}")).is_err(),
            "accepted {body}"
        );
    }
}

#[test]
fn issue86_enum_casts_constants_and_ffi_keep_backing_layout() {
    let src = r#"
            enum Sfx: u16 { None = 0, Flip = 257 }
            enum Evt: u16 { None = 0, Launch = 1 }
            const F: Sfx = LATER;
            const LATER: Sfx = Sfx::Flip;
            static START: Sfx = F;
            static CONVERTED: Sfx = 258u16 as Sfx;
            struct S { s: Sfx, n: u8 }
            static DATA: S = S { s: F, n: 7u8 };
            extern "asm" { fn ext(s: Sfx in HL) -> Sfx in HL; }
            fn identity(s: Sfx) -> Sfx { s }
            pub fn run() -> u16 {
                let s: Sfx = identity(F);
                let values: [Sfx; 2] = [s, 2u16 as Sfx];
                let other: Evt = s as Evt;
                ext(values[0]) as u16 +% (other as u16)
            }
        "#;
    let p = crate::compile_str(0, src).expect("explicit conversions");
    assert_eq!(
        p.globals.iter().find(|g| g.name == "START").unwrap().init,
        [1, 1]
    );
    assert_eq!(
        p.globals
            .iter()
            .find(|g| g.name == "CONVERTED")
            .unwrap()
            .init,
        [2, 1]
    );
    assert_eq!(p.structs.iter().find(|s| s.name == "S").unwrap().size, 3);
    assert_eq!(p.externs[0].params[0].1, IrType::Int(IntType::U16));
    assert_eq!(
        p.externs[0].ret.as_ref().unwrap().0,
        IrType::Int(IntType::U16)
    );
    aun_ir::verify::verify_program(&p).expect("erased MIR");
}

#[test]
fn issue77_match_checks_exhaustiveness_patterns_and_arm_types() {
    let prefix = "enum E: u8 { A = 0, B = 1 } enum F: u8 { A = 0 }";
    for body in [
        "fn bad(x: E) -> u8 { match x { E::A => 1u8 } }",
        "fn bad(x: u8) -> u8 { match x { 0u8 => 1u8 } }",
        "fn bad(x: bool) -> u8 { match x { true => 1u8 } }",
        "fn bad(x: E) -> u8 { match x { F::A => 1u8, _ => 2u8 } }",
        "fn bad(x: u8) -> u8 { match x { 0u16 => 1u8, _ => 2u8 } }",
        "fn bad(x: u8) -> u8 { match x { 0u8 => 1u8, 0u8 => 2u8, _ => 3u8 } }",
        "fn bad(x: u8) -> u8 { match x { _ => 1u8, 0u8 => 2u8 } }",
        "fn bad(x: u8) -> u8 { match x { _ => 1u16 } }",
        "fn bad(x: u8) { let a = match x { 0u8 => 1u8, _ => 2u16 }; }",
        "fn bad(x: u8, y: u8) -> u8 { match x { y => 1u8, _ => 2u8 } }",
        "fn bad(x: u8) -> u8 { match x { 256u16 => 1u8, _ => 2u8 } }",
        "fn bad(x: u8) -> u8 { match x {} }",
    ] {
        assert!(
            crate::compile_str(0, &format!("{prefix} {body}")).is_err(),
            "accepted {body}"
        );
    }
    let src = r#"
            mod inner { pub enum E: u8 { A = 0, B = 1 } }
            use inner::E;
            fn f(x: E) -> u8 { match x { E::A => 7u8, inner::E::B => 8u8 } }
            fn g(x: i8) -> u16 { match x { -128i8 => 1, 127i8 => 2, _ => 3 } }
            fn b(x: bool) -> u8 { match x { true => 1u8, false => 0u8 } }
            fn diverge(x: u8) -> u8 { match x { 0u8 => { return 5u8; }, _ => 6u8 } }
        "#;
    let p = crate::compile_str(0, src).expect("exhaustive matches");
    aun_ir::verify::verify_program(&p).expect("valid match CFG");
}

#[test]
fn issue77_machine_match_narrows_payload_and_static_transitions() {
    let prefix = r#"
            #[strict_transitions]
            machine M {
                state Idle { x: u8 }; state Active { y: u8 };
                transitions { Idle -> Active; Active -> Idle; }
            }
        "#;
    let valid = r#"
            fn step(m: &mut M) {
                match m {
                    Idle(s) => { let x: u8 = s.x; goto Active { y: x }; }
                    M::Active(s) => s.goto(Idle { x: s.y }),
                }
            }
        "#;
    let p = crate::compile_str(0, &format!("{prefix} {valid}")).expect("narrowed transitions");
    aun_ir::verify::verify_program(&p).expect("machine match CFG");
    for body in [
        "fn bad(m: &mut M) { match m { Idle(s) => { let x = s.y; }, _ => {} } }",
        "fn bad(m: &M) { match m { Idle(s) => { s.x = 1u8; }, _ => {} } }",
        "fn bad(mut m: &M) { match *m { Idle(s) => { s.x = 1u8; }, _ => {} } }",
        "fn bad(m: &M) { match m { Idle(s) => goto Active { y: 1u8 }, _ => {} } }",
        "fn bad(m: &mut M) { match m { Idle(s) => goto Idle { x: 1u8 }, _ => {} } }",
        "fn bad(m: &mut M) { match m { Idle(s) => {}, Active(s) => {} } let x = s.x; }",
        "fn bad(m: &mut M) { match m { Idle(s) => {} } }",
    ] {
        assert!(
            crate::compile_str(0, &format!("{prefix} {body}")).is_err(),
            "accepted {body}"
        );
    }
}

#[test]
fn issue90_pool_none_requires_a_handle_context_and_allocates_checked() {
    let prefix = "struct E { v: u8 } struct F { v: u8 } static mut P: Pool<E, 2>;";
    for body in [
        "fn bad() { let x = Handle::NONE; }",
        "const BAD: u8 = Handle::NONE;",
        "fn bad() { let x: u8 = Handle::NONE; }",
        "fn bad(h: Handle<F>) { P.free(h); }",
        "fn bad(p: &Pool<E, 2>) { p.alloc_or_panic(E { v: 1u8 }); }",
    ] {
        assert!(
            crate::compile_str(0, &format!("{prefix} {body}")).is_err(),
            "accepted {body}"
        );
    }
    let src = format!(
        r#"{prefix}
            const N: Handle<E> = Handle::NONE;
            static H: Handle<E> = Handle::NONE;
            fn go() -> Handle<E> {{
                let h = P.alloc_or_panic(E {{ v: 1u8 }});
                if Handle::NONE == h {{ return N; }}
                h
            }}
        "#
    );
    let p = crate::compile_str(0, &src).expect("typed NONE and checked alloc");
    assert_eq!(
        p.globals.iter().find(|g| g.name == "H").unwrap().init,
        [255]
    );
    aun_ir::verify::verify_program(&p).expect("valid checked allocation CFG");
}

#[test]
fn issue90_pool_iteration_rejects_misuse() {
    let prefix = "struct E { v: u8 } static mut P: Pool<E, 2>; static mut A: [u8; 2];";
    for body in [
        "fn bad() { for h in A.iter_handles() {} }",
        "fn bad() { for h in P.iter() {} }",
        "fn bad() { for h in P.iter_handles(1u8) {} }",
        "fn bad(p: &Pool<E, 2>) { for e in p.iter_mut() {} }",
        "fn bad() { for h in P.iter_handles() {} let x = h; }",
        "fn bad() { for h in P.iter_handles() { let x: u8 = h; } }",
        "fn bad() { for h in P.iter_handles() { h = Handle::NONE; } }",
        "fn bad() { for e in P.iter_mut() { e.v = true; } }",
    ] {
        assert!(
            crate::compile_str(0, &format!("{prefix} {body}")).is_err(),
            "accepted {body}"
        );
    }
    let src = format!(
        "{prefix} fn ok(p: &Pool<E, 2>) {{ #[max_iters(2)] for h in p.iter_handles() {{ let v = p.get(h).v; }} }}"
    );
    crate::compile_str(0, &src).expect("iteration over an immutable pool");
}

#[test]
fn methods_on_returned_references_keep_mutability() {
    let prefix = "machine M { state A { x: u8 }; state B { y: u8 }; initial A; transitions { A -> B; } } static mut P: Pool<M, 2>;";
    crate::compile_str(
        0,
        &format!("{prefix} fn ok(h: Handle<M>) {{ P.get_mut(h).goto(B {{ y: 1u8 }}); }}"),
    )
    .expect("method call on a returned mutable reference");
    let bad = format!("{prefix} fn bad(h: Handle<M>) {{ P.get(h).goto(B {{ y: 1u8 }}); }}");
    assert!(
        crate::compile_str(0, &bad).is_err(),
        "accepted a transition through `get`"
    );
}

#[test]
fn issue103_unimplemented_layout_arguments_are_rejected() {
    let prefix = "struct E { v: u8, w: u16 }";
    for body in [
        "#[layout(sao)] static mut P: Pool<E, 2>;",
        "#[layout(soa)] static mut X: E;",
        "machine M { initial A; state A { #[layout(soa)] static mut Q: Pool<u8, 2>; } transitions {} }",
    ] {
        let errors = crate::compile_str(0, &format!("{prefix} {body}")).expect_err(body);
        assert!(
            format!("{errors:?}").contains("layout"),
            "unrelated error for {body}: {errors:?}"
        );
    }
    // Valid SoA and align-only pools compile, and SoA synthesizes per-field arrays.
    for body in [
        "#[layout(soa)] static mut P: Pool<E, 2>;",
        "#[layout(soa, align(256))] static mut P: Pool<E, 2>;",
        "#[layout(align(256))] static mut P: Pool<E, 2>;",
        "machine M { initial A; state A { #[layout(align(256))] static mut Q: Pool<u8, 2>; } transitions {} }",
    ] {
        crate::compile_str(0, &format!("{prefix} {body}")).expect(body);
    }
    // Whole-struct reference to an SoA pool element must be rejected.
    let bad_ref = format!(
        "{prefix} #[layout(soa)] static mut P: Pool<E, 2>; fn take(e: &E) -> u8 {{ e.v }} pub fn f(h: Handle<E>) -> u8 {{ take(P.get(h)) }}"
    );
    let errs = crate::compile_str(0, &bad_ref).expect_err("whole-struct ref on SoA pool must fail");
    assert!(errs.iter().any(|e| e.message.contains("whole-struct")));
}

#[test]
fn issue109_enum_fallback_requires_a_value_proof() {
    for (decl, extra, expected_trap) in [
        ("static mut SC: E = E::A;", "", false),
        (
            "static mut SC: E = E::A;",
            "pub fn set(raw:u8) { SC = raw as E; }",
            true,
        ),
        ("volatile static mut SC: E = E::A;", "", true),
        ("static mut SC: E @ 0x9000;", "", true),
        (
            "static mut SC: E = E::A;",
            "volatile static mut ALIAS:u8 @ 0xC000; pub fn write_alias() { ALIAS=255u8; }",
            false,
        ),
        (
            "static mut SC: E = E::A;",
            "pub fn address()->u16 { addr_of(SC) }",
            true,
        ),
        (
            "static mut SC: E = E::A;",
            "pub fn raw_write(raw:u8) { unsafe { mem_write_u8(0x9000u16, raw) }; }",
            false,
        ),
        (
            "static mut SC: E = E::A;",
            "extern \"asm\" { fn opaque(); } pub fn run() { opaque(); }",
            false,
        ),
        (
            "static mut SC: E = E::A;",
            "pub fn run() { asm!(\"nop\"); }",
            false,
        ),
        (
            "static mut SC: E = E::A;",
            "pub fn run() { asm!(\"ld (_SC), a\"); }",
            true,
        ),
        (
            "static mut SC: E = E::A;",
            "pub fn run() { asm!(\"ld (__aun_ram), a\"); }",
            true,
        ),
        ("static mut SC: E = 255u8 as E;", "", true),
    ] {
        let src = format!(
            "enum E:u8 {{ A=0, B=2 }} {decl} {extra} pub fn dispatch()->u8 {{ match SC {{ E::A=>1u8, E::B=>2u8 }} }}"
        );
        let mut p = crate::compile_str(0, &src).unwrap_or_else(|e| panic!("{src}: {e:?}"));
        aun_ir::opt::optimize_program(&mut p);
        aun_ir::verify::verify_program(&p).unwrap();
        let f = p.functions.iter().find(|f| f.name == "dispatch").unwrap();
        let traps = f.blocks.iter().flat_map(|b| &b.insts).any(|i| {
            matches!(
                i,
                aun_ir::IrInst::Panic {
                    code: aun_ir::PanicCode::InvalidEnum,
                    ..
                }
            )
        });
        assert_eq!(traps, expected_trap, "{src}");
    }
}

#[test]
fn issue112_unrelated_writers_and_isr_preserve_private_byte_enum_proof() {
    let base = r#"
        enum Sc : u8 { A = 0, B = 1, C = 2, D = 3 }
        static mut SC: Sc = Sc::A;
        static mut K: u16 = 0u16;
        fn t0() { K = K +% 1u16; }
        fn t1() { K = K +% 3u16; SC = Sc::B; }
        fn t2() { K = K +% 5u16; }
        fn t3() { K = K +% 7u16; SC = Sc::D; }
        pub fn f() { match SC { Sc::A => t0(), Sc::B => t1(), Sc::C => t2(), Sc::D => t3() } }
    "#;
    for (label, extra) in [
        (
            "extern_asm",
            r#"extern "asm" { fn _ext(); } pub fn g() { _ext(); }"#,
        ),
        (
            "raw_write",
            "pub fn g() { unsafe { mem_write_u8(0xE000u16, 1u8) }; }",
        ),
        (
            "fixed_static",
            "static mut HW: u8 @ 0xE000; pub fn g() { HW = 1u8; }",
        ),
        (
            "mem_fill",
            "static mut BUF: [u8; 16] = [0u8; 16]; pub fn g() { BUF = [0u8; 16]; }",
        ),
        (
            "mut_ref_other_struct",
            "struct P { a: u8, b: u8 } static mut PP: P = P { a: 0u8, b: 0u8 }; fn w(p: &mut P) { p.b = 3u8; } pub fn g() { w(&mut PP); }",
        ),
        ("isr_u8", "#[isr_entry] pub fn tick() { SC = Sc::C; }"),
    ] {
        let src = format!("{base}\n{extra}");
        let mut p = crate::compile_str(0, &src).unwrap_or_else(|e| panic!("{label}: {e:?}"));
        aun_ir::opt::optimize_program(&mut p);
        aun_ir::verify::verify_program(&p).unwrap();
        let f = p.functions.iter().find(|f| f.name == "f").unwrap();
        let traps = f.blocks.iter().flat_map(|b| &b.insts).any(|i| {
            matches!(
                i,
                aun_ir::IrInst::Panic {
                    code: aun_ir::PanicCode::InvalidEnum,
                    ..
                }
            )
        });
        assert!(!traps, "{label}: unexpected InvalidEnum fallback kept");
    }

    // Multi-byte private global must still stay conservative when an ISR exists.
    let wide_isr = r#"
        enum Wide : u16 { A = 0, B = 2 }
        static mut W: Wide = Wide::A;
        #[isr_entry]
        pub fn tick() { W = Wide::B; }
        pub fn dispatch() -> u8 { match W { Wide::A => 1u8, Wide::B => 2u8 } }
    "#;
    let mut p = crate::compile_str(0, wide_isr).unwrap();
    aun_ir::opt::optimize_program(&mut p);
    let f = p.functions.iter().find(|f| f.name == "dispatch").unwrap();
    assert!(f.blocks.iter().flat_map(|b| &b.insts).any(|i| {
        matches!(
            i,
            aun_ir::IrInst::Panic {
                code: aun_ir::PanicCode::InvalidEnum,
                ..
            }
        )
    }));
}

#[test]
fn issue109_wide_raw_read_does_not_inherit_a_byte_global_value() {
    let src = r#"
        enum Wide:u16 { A=0, B=2 }
        static mut BYTE:u8=0u8;
        pub fn dispatch()->u8 {
            match (unsafe { mem_read_u16(addr_of(BYTE)) } as Wide) { Wide::A=>1u8, Wide::B=>2u8 }
        }
    "#;
    let mut p = crate::compile_str(0, src).unwrap();
    aun_ir::opt::optimize_program(&mut p);
    let f = p.functions.iter().find(|f| f.name == "dispatch").unwrap();
    assert!(f.blocks.iter().flat_map(|b| &b.insts).any(|i| {
        matches!(
            i,
            aun_ir::IrInst::Panic {
                code: aun_ir::PanicCode::InvalidEnum,
                ..
            }
        )
    }));
}

#[test]
fn bcd_rejects_unsupported_types_and_operations() {
    for src in [
        "fn f(){let x:bcd<0>=0;}",
        "fn f(){let x:bcd<17>=0;}",
        "fn f(){let x:bcd<257>=0;}",
        "fn f(){let x:bcd<3>=1000;}",
        "fn f(a:bcd<3>,b:bcd<4>){let c:bcd<3>=a+b;}",
        "fn f(a:bcd<3>){let b:bcd<3>=a*2;}",
        "fn f(a:bcd<3>){let b:bcd<3>=!a;}",
        "fn f(a:bcd<3>){let b:bcd<3>=a&1;}",
        "fn f(a:bcd<3>){let b:bcd<3>=a<<1u16;}",
        "fn f(){let x:bcd<3>=true as bcd<3>;}",
        "fn f(){let x:bcd<3>=1.0q8_8 as bcd<3>;}",
        "extern \"asm\"{fn f(x:bcd<8> in hl) clobbers();}",
        "fn f(a:bcd<3>){let mut out:[u8;4]=[0u8;4];a.to_ascii(&mut out);}",
    ] {
        assert!(crate::compile_str(0, src).is_err(), "accepted {src}");
    }
}

#[test]
fn bcd_iteration_rejects_invalid_receivers_and_bindings() {
    for src in [
        "fn f(){let value:u8=123;for d in value.digits_msd(){}}",
        "fn f(){let value:bcd<3>=123;for d in value.digits_msd(){d=0u8;}}",
        "fn f(){let value:bcd<3>=123;let iterator=value.digits_msd();}",
        "fn f(){let value:bcd<3>=123;for d in value.digits_lsd(1u8){}}",
    ] {
        assert!(crate::compile_str(0, src).is_err(), "accepted {src}");
    }
}

#[test]
fn bcd_from_requires_exact_packed_byte_reference() {
    for src in [
        "fn f(){let raw:[u8;1]=[1u8];let value:bcd<3>=bcd<3>::from(&raw);}",
        "fn f(){let value:bcd<3>=bcd<3>::from(123u16);}",
        "fn f(){let raw:[u8;2]=[0u8;2];let value:bcd<0>=bcd<0>::from(&raw);}",
        "fn f(){let value:bcd<3>=123;value.validate();}",
    ] {
        assert!(crate::compile_str(0, src).is_err(), "accepted {src}");
    }
}

#[test]
fn issue104_child_machine_exit_hooks_synthesize_and_verify() {
    let src = r#"
        static mut LOG: u32;
        machine NoExitChild {
            state Idle;
            state Run { x: u8 };
            initial Idle;
            transitions { Idle -> Run; Run -> Idle; }
        }
        machine WithExitChild {
            state A;
            state B { v: u8 };
            initial A;
            transitions { A -> B; B -> A; }
            on A {
                fn on_enter(&mut self) { LOG = LOG *% 10u32 +% 1u32; }
                fn on_exit(&mut self) { LOG = LOG *% 10u32 +% 2u32; }
            }
            on B { fn on_exit(&mut self) { LOG = LOG *% 10u32 +% (self.v as u32); } }
        }
        struct Wrap {
            child: WithExitChild,
            pair: [WithExitChild; 2],
        }
        machine Parent {
            state Quiet { c: NoExitChild };
            state Busy { w: Wrap };
            initial Quiet;
            transitions { Quiet -> Busy; Busy -> Quiet; }
            on Busy { fn on_exit(&mut self) { LOG = LOG *% 10u32 +% 9u32; } }
        }
        pub fn main() {
            let mut p: Parent = Parent::new();
            p.goto(Busy {
                w: Wrap {
                    child: WithExitChild::new(),
                    pair: [WithExitChild::new(), WithExitChild::new()],
                },
            });
            p.goto(Quiet { c: NoExitChild::new() });
        }
    "#;
    let mut prog = crate::compile_str(0, src).expect("front");
    aun_ir::verify::verify_program(&prog).expect("unopt ir");
    let parent = prog.machines.iter().find(|m| m.name == "Parent").unwrap();
    assert!(
        parent
            .states
            .iter()
            .find(|s| s.name == "Quiet")
            .unwrap()
            .on_exit
            .is_none(),
        "state holding child without on_exit must not synthesize a spurious on_exit wrapper"
    );
    assert!(
        parent
            .states
            .iter()
            .find(|s| s.name == "Busy")
            .unwrap()
            .on_exit
            .is_some(),
        "state holding child with on_exit must synthesize wrapper"
    );
    aun_ir::opt::optimize_program(&mut prog);
    aun_ir::verify::verify_program(&prog).expect("opt ir");

    let spsc_violation = r#"
        static mut Q: Queue<u8, 4>;
        #[interrupt(VBLANK)]
        fn isr() {
            let _ = Q.push(1u8);
        }
        machine Child {
            state Active;
            initial Active;
            on Active {
                fn on_exit(&mut self) { let _ = Q.push(1u8); }
            }
        }
        machine Parent {
            state Busy { ch: Child };
            state Idle;
            initial Idle;
            transitions { Idle -> Busy; Busy -> Idle; }
        }
        pub fn main() {
            let mut p: Parent = Parent::new();
            p.goto(Busy { ch: Child::new() });
            p.goto(Idle);
        }
    "#;
    let err = crate::compile_str(0, spsc_violation).unwrap_err();
    assert!(
        err.iter()
            .any(|d| d.message.contains("SPSC") || d.message.contains("Queue")),
        "expected SPSC/Queue error across parent->child on_exit, got: {err:?}"
    );
}

#[test]
fn phase3_range_annotations_type_alias_inference_and_rejections() {
    let ok_src = r#"
        extern "asm" {
            fn ext_reg(x: u8 in A) -> u8 in A clobbers(A, F);
        }
        type Vol = u8 in 0..=15;
        struct Ch {
            env_phase: u8 in 0..=4,
            vol: Vol,
        }
        fn ssg_scaled_vol(vol: u8 in 0..=15, env_lvl: u8 in 0..16) -> Vol {
            (vol *% env_lvl) / 15u8
        }
        pub fn use_ranges(raw: u8, wide: u16, s: i8) -> u8 {
            let masked: Vol = raw & 15u8;
            let shifted: Vol = raw >> 4u8;
            let modded: u8 in 0..=4 = raw % 5u8;
            let clamped: Vol = wide as| _;
            let wrapped: Vol = raw as% Vol;
            let checked: Vol = raw as! _;
            let signed_wrap: i8 in -3..=3 = s as% _;
            let mut ch: Ch = Ch { env_phase: modded, vol: masked };
            if raw <= 4u8 {
                ch.env_phase = raw;
            }
            let r: Vol = ssg_scaled_vol(shifted, clamped);
            ext_reg(r +% wrapped +% checked +% (signed_wrap as u8) +% ch.env_phase)
        }
    "#;
    let prog = crate::compile_str(0, ok_src).expect("ranged program should compile");
    aun_ir::verify::verify_program(&prog).expect("ranged IR must verify");

    // Unproven narrowing must be rejected with hint to use as|, as%, or as!
    let bad_narrow = r#"
        type Vol = u8 in 0..=15;
        pub fn bad(x: u8) -> Vol { x }
    "#;
    let err = crate::compile_str(0, bad_narrow).unwrap_err();
    assert!(
        err.iter()
            .any(|d| d.message.contains("not proven within required range")
                && d.message.contains("as|")),
        "expected range narrowing error, got: {err:?}"
    );

    // Out-of-bounds range annotation must be rejected
    let bad_bounds = "pub fn bad(x: u8 in 0..=300) -> u8 { x }";
    let err2 = crate::compile_str(0, bad_bounds).unwrap_err();
    assert!(
        err2.iter().any(|d| d.message.contains("does not fit")),
        "expected out-of-bounds range error, got: {err2:?}"
    );
}

#[test]
fn phase3_impl_receiver_methods_and_rejections() {
    let ok_src = r#"
        mod audio {
            pub enum Mode: u8 { Off = 0u8, On = 1u8 }
            impl Mode {
                pub fn is_on(self) -> bool { self == Self::On }
                pub fn toggle(&mut self) {
                    if *self == Self::Off { *self = Self::On; } else { *self = Self::Off; }
                }
            }

            pub struct Ch {
                vol: u8 in 0..=15,
                acc: u16,
                mode: Mode,
            }
            impl Ch {
                pub fn new(v: u8 in 0..=15) -> Self {
                    Self { vol: v, acc: 0u16, mode: Mode::On }
                }
                pub fn peek(&self) -> u16 {
                    self.acc +% (self.vol as u16)
                }
                fn bump(&mut self, d: u16) {
                    self.acc = self.acc +% d;
                }
            }
            impl Ch {
                pub fn step(&mut self, d: u16) -> u16 {
                    if self.mode.is_on() {
                        self.bump(d);
                    }
                    self.mode.toggle();
                    self.peek()
                }
            }
        }

        pub fn run(x: u8) -> u16 {
            let mut ch = audio::Ch::new(x & 15u8);
            let a = ch.step(10u16);
            let b = ch.step(20u16);
            a +% b
        }
    "#;
    let prog = crate::compile_str(0, ok_src).expect("impl methods should compile");
    aun_ir::verify::verify_program(&prog).expect("impl IR must verify");

    // Rejections:
    let base = r#"
        struct S { x: u8 }
        impl S {
            fn make(v: u8) -> Self { Self { x: v } }
            fn inc(&mut self) { self.x = self.x +% 1u8; }
        }
    "#;
    for bad in [
        "fn f(s: &S) { s.inc(); }",
        "fn f(s: &mut S) { s.make(1u8); }",
        "fn f() { S::make(1u8).inc(); }",
        "pub impl S { fn g(&self) {} }",
        "impl u8 { fn g(self) {} }",
        "impl S { fn inc(&mut self) {} }",
        "fn f(x: Self) {}",
    ] {
        assert!(
            crate::compile_str(0, &format!("{base}\n{bad}")).is_err(),
            "expected error for: {bad}"
        );
    }
}

#[test]
fn phase3_bits_packed_structs_and_rejections() {
    let ok_src = r#"
        enum EnvPhase: u8 { Off = 0u8, Attack = 1u8, Decay = 2u8, Hold = 3u8 }

        #[bits]
        struct ChFlags {
            active: bool,          // bit 0 (1b)
            key_on: bool,          // bit 1 (1b)
            muted: bool,           // bit 2 (1b)
            phase: EnvPhase,       // bits 3..4 (2b)
            vol: u8 in 0..=7,      // bits 5..7 (3b) -> total 8 bits = 1 byte!
        }

        const INIT_FLAGS: ChFlags = ChFlags {
            active: true,
            key_on: false,
            muted: true,
            phase: EnvPhase::Decay,
            vol: 5u8,
        };

        struct Ch {
            flags: ChFlags,
            note: u8,
        }

        impl ChFlags {
            fn is_audible(&self) -> bool {
                self.active && !self.muted
            }
        }

        pub fn use_bits(v: u8 in 0..=7) -> u8 {
            let mut ch = Ch { flags: INIT_FLAGS, note: 60u8 };
            ch.flags.muted = false;
            ch.flags.vol = v;
            if ch.flags.is_audible() && ch.flags.phase == EnvPhase::Decay {
                let out: u8 in 0..=7 = ch.flags.vol;
                out
            } else {
                0u8
            }
        }
    "#;
    let prog = crate::compile_str(0, ok_src).expect("#[bits] struct should compile");
    aun_ir::verify::verify_program(&prog).expect("#[bits] IR must verify");
    let flags_def = prog.structs.iter().find(|s| s.name == "ChFlags").unwrap();
    assert_eq!(flags_def.size, 1, "ChFlags should pack into 1 byte");
    let ch_def = prog.structs.iter().find(|s| s.name == "Ch").unwrap();
    assert_eq!(ch_def.size, 2, "Ch should be 2 bytes");

    for bad in [
        "#[bits] struct B { a: bool } fn f(b: &B) -> &bool { &b.a }",
        "#[bits] struct B { a: bool } fn f(b: &mut B) { let p = &mut b.a; }",
        "#[bits] struct B { x: i8 in -2..=2 }",
        "#[bits] struct B { x: u16 }",
        "#[bits(8)] struct B { a: bool }",
    ] {
        assert!(
            crate::compile_str(0, bad).is_err(),
            "expected error for: {bad}"
        );
    }
}

#[test]
fn phase3_struct_defaults_update_syntax_and_rejections() {
    let ok_src = r#"
        enum Mode: u8 { Normal = 2, Hard = 5 }

        #[bits]
        struct Flags {
            active: bool = true,
            lvl: u8 in 1..=7 = 3u8,
            mode: Mode,
        }

        struct Config {
            mode: Mode,
            hp: u8 = 10u8,
            flags: Flags,
            pad: [u8; 8],
        }

        const DEFAULT_CFG: Config = Config { .. };
        const HARD_CFG: Config = Config { mode: Mode::Hard, ..DEFAULT_CFG };
        static mut CUR: Config;

        pub fn reset(h: u8) -> u8 {
            CUR = Config { hp: h, .. };
            let next = Config { hp: CUR.hp +% 1u8, ..CUR };
            next.hp
        }
    "#;
    let prog =
        crate::compile_str(0, ok_src).expect("struct defaults and update syntax should compile");
    aun_ir::verify::verify_program(&prog).expect("IR must verify");

    // Verify DEFAULT_CFG and HARD_CFG evaluated bytes: mode=2, hp=10, flags=(1 | (3<<1) | (2<<4))=0x27
    let def_g = prog
        .globals
        .iter()
        .find(|g| g.name == "DEFAULT_CFG")
        .unwrap();
    assert_eq!(def_g.init[0], 2);
    assert_eq!(def_g.init[1], 10);
    assert_eq!(def_g.init[2], 1 | (3 << 1) | (2 << 4));
    let hard_g = prog.globals.iter().find(|g| g.name == "HARD_CFG").unwrap();
    assert_eq!(hard_g.init[0], 5);
    assert_eq!(hard_g.init[1], 10);
    // Uninitialized `static mut CUR: Config;` also receives non-zero defaults
    let cur_g = prog.globals.iter().find(|g| g.name == "CUR").unwrap();
    assert_eq!(cur_g.init[0], 2);
    assert_eq!(cur_g.init[1], 10);

    for bad in [
        // Out-of-range field default
        "struct S { x: u8 in 1..=5 = 9u8 }",
        // Non-constant field default
        "fn g() -> u8 { 1u8 } struct S { x: u8 = g() }",
        // Duplicate field in struct literal
        "struct S { a: u8, b: u8 } fn f() -> S { S { a: 1u8, a: 2u8, .. } }",
    ] {
        assert!(
            crate::compile_str(0, bad).is_err(),
            "expected error for: {bad}"
        );
    }
}

#[test]
fn issue131_unsafe_boundary_blocks_and_fn() {
    let ok_src = r#"
        struct Helper { base: u16 }
        impl Helper {
            unsafe fn read(&self) -> u8 {
                mem_read_u8(self.base)
            }
        }
        unsafe fn raw_poke(addr: u16, val: u8) {
            mem_write_u8(addr, val);
        }
        pub fn run(addr: u16, fp: u16) -> u8 {
            let h = Helper { base: addr };
            unsafe {
                raw_poke(addr, 7u8);
                call_u16(fp, 1u8);
                h.read() +% mem_read_u8(addr +% 1u16)
            }
        }
    "#;
    let prog = crate::compile_str(0, ok_src).expect("valid unsafe usage should compile");
    aun_ir::verify::verify_program(&prog).expect("IR must verify");

    for bad in [
        "pub fn f(a: u16) -> u8 { mem_read_u8(a) }",
        "pub fn f(a: u16) -> u16 { mem_read_u16(a) }",
        "pub fn f(a: u16) { mem_write_u8(a, 1u8); }",
        "pub fn f(a: u16) { mem_write_u16(a, 1u16); }",
        "pub fn f(fp: u16) { call_u16(fp); }",
        "unsafe fn g() {} pub fn f() { g(); }",
        "struct S { x: u8 } impl S { unsafe fn g(&self) {} } pub fn f(s: &S) { s.g(); }",
    ] {
        assert!(
            crate::compile_str(0, bad).is_err(),
            "expected unsafe boundary error for: {bad}"
        );
    }
}

#[test]
fn issue159_plain_extern_static_and_pub_static_lowering() {
    let src = r#"
        target Demo : z80 {
            space MainRam @ 0xC000..0xFFFF;
            space HighMainRam @ 0xC600..0xCFFF;
        }
        extern {
            static mut STAGE_TEXT_BUF: [u8; 16] in HighMainRam;
            const SHARED_LUT: [u8; 4];
        }
        pub static mut PUB_COUNTER: u8 = 0u8;
        static mut PRIV_COUNTER: u8 = 0u8;
        pub const PUB_LUT: [u8; 2] = [1u8, 2u8];

        pub fn touch(i: u8) -> u8 {
            if i < 16u8 {
                STAGE_TEXT_BUF[i as u16] = PUB_COUNTER +% PRIV_COUNTER;
            }
            SHARED_LUT[(i & 3u8) as u16] +% PUB_LUT[(i & 1u8) as u16]
        }
    "#;
    let prog = crate::compile_str(0, src).expect("plain extern static should compile");
    aun_ir::verify::verify_program(&prog).expect("IR must verify");

    let ext_buf = prog
        .globals
        .iter()
        .find(|g| g.name == "STAGE_TEXT_BUF")
        .unwrap();
    assert!(ext_buf.is_extern);
    assert_eq!(ext_buf.space.as_deref(), Some("HighMainRam"));

    let ext_lut = prog
        .globals
        .iter()
        .find(|g| g.name == "SHARED_LUT")
        .unwrap();
    assert!(ext_lut.is_extern);
    assert!(ext_lut.in_rom);

    let pub_ctr = prog
        .globals
        .iter()
        .find(|g| g.name == "PUB_COUNTER")
        .unwrap();
    assert!(pub_ctr.is_pub);
    let priv_ctr = prog
        .globals
        .iter()
        .find(|g| g.name == "PRIV_COUNTER")
        .unwrap();
    assert!(!priv_ctr.is_pub);
    let pub_lut = prog.globals.iter().find(|g| g.name == "PUB_LUT").unwrap();
    assert!(pub_lut.is_pub);

    // Register-bound `fn` still requires `extern "asm" { ... }`.
    let bad_fn = r#"
        extern {
            fn foo(a: u8 in A);
        }
    "#;
    let errs = crate::compile_str(0, bad_fn).unwrap_err();
    assert!(
        errs.iter().any(|d| d.message.contains("extern \"asm\"")),
        "expected diagnostic requiring `extern \"asm\"`, got: {errs:?}"
    );
}

#[test]
fn issue168_array_value_equality_and_non_scalar_rejection() {
    let ok_src = r#"
        static mut M: [u8; 4] = [0x42u8, 0x38u8, 0x38u8, 0x54u8];
        static mut BIG_A: [u8; 16];
        static mut BIG_B: [u8; 16];
        pub fn check_lit() -> bool {
            M == [0x42u8, 0x38u8, 0x38u8, 0x54u8]
        }
        pub fn check_cond() -> u8 {
            if M != [0x42u8, 0x38u8, 0x38u8, 0x54u8] { 0u8 } else { 1u8 }
        }
        pub fn check_big() -> bool {
            BIG_A == BIG_B
        }
    "#;
    let prog = crate::compile_str(0, ok_src).expect("array equality should compile");
    aun_ir::verify::verify_program(&prog).expect("IR must verify");

    for bad in [
        "struct S { a: u8 } static mut A: S; static mut B: S; pub fn f() -> bool { A == B }",
        "static mut A: [u8; 4]; static mut B: [u8; 4]; pub fn f() -> bool { A < B }",
        "struct S { a: u8 } static mut A: [S; 2]; static mut B: [S; 2]; pub fn f() -> bool { A == B }",
        "pub fn f(a: &const [u8], b: &const [u8]) -> bool { a == b }",
    ] {
        assert!(
            crate::compile_str(0, bad).is_err(),
            "expected binary-op rejection for: {bad}"
        );
    }
}

#[test]
fn issue115_subslice_syntax_bounds_and_mutability() {
    let ok_src = r#"
        const MSG: [u8; 8] = [72u8, 69u8, 76u8, 76u8, 79u8, 33u8, 33u8, 0u8];
        static mut BUF: [u8; 6];

        fn sum(s: &const [u8]) -> u16 {
            let mut acc: u16 = 0u16;
            let n: u16 = s.len();
            for i in 0u16..n { acc = acc +% (s[i] as u16); }
            acc
        }

        fn fill(s: &mut [u8], v: u8) {
            let n: u16 = s.len();
            for i in 0u16..n { s[i] = v; }
        }

        pub fn run(a: u8, b: u8) -> u16 {
            let s0: &const [u8] = &MSG[2..5];
            let s1: &const [u8] = &MSG[2u16..=4u16];
            let s2: &const [u8] = &MSG[2..];
            let s3: &const [u8] = &MSG[..5];
            let s4: &const [u8] = &MSG[..];
            let s5: &const [u8] = &s0[1..3];
            let s6: &const [u8] = &MSG[a..b];
            fill(&mut BUF[1..4], 7u8);
            sum(s0) +% sum(s1) +% sum(s2) +% sum(s3) +% sum(s4) +% sum(s5) +% sum(s6)
        }
    "#;
    let prog = crate::compile_str(0, ok_src).expect("valid sub-slices should compile");
    aun_ir::verify::verify_program(&prog).expect("IR must verify");

    for bad in [
        "const M: [u8; 4] = [1u8, 2u8, 3u8, 4u8]; pub fn f() -> &const [u8] { &M[3..2] }",
        "const M: [u8; 4] = [1u8, 2u8, 3u8, 4u8]; pub fn f() -> &const [u8] { &M[0..5] }",
        "const M: [u8; 4] = [1u8, 2u8, 3u8, 4u8]; pub fn f() -> &const [u8] { &M[0..=4] }",
        "const M: [u8; 4] = [1u8, 2u8, 3u8, 4u8]; pub fn f() { let _x = &mut M[0..2]; }",
        "const M: [u8; 4] = [1u8, 2u8, 3u8, 4u8]; pub fn f() { let _x = M[0..2]; }",
    ] {
        assert!(
            crate::compile_str(0, bad).is_err(),
            "expected sub-slice error for: {bad}"
        );
    }
}

#[test]
fn issue167_fixed_addr_accepts_const_expressions() {
    let ok_src = r#"
        pub const DISK_TOC_BUF_ADDR: u16 = 0xC000u16;
        const OFFSET: u16 = 0x0100u16;

        pub static mut DISK_TOC: [u8; 4] @ DISK_TOC_BUF_ADDR;
        pub static mut NEXT_BUF: [u8; 4] @ (DISK_TOC_BUF_ADDR + OFFSET);
        static mut INLINE_ADD: u8 @ DISK_TOC_BUF_ADDR + 0x200u16;

        extern "asm" {
            fn _scene_entry() @ DISK_TOC_BUF_ADDR;
        }

        pub fn touch() -> u8 {
            DISK_TOC[0] +% NEXT_BUF[0] +% INLINE_ADD
        }
    "#;
    let prog = crate::compile_str(0, ok_src).expect("const fixed_addr should compile");
    assert_eq!(prog.globals[0].fixed_addr, Some(0xC000));
    assert_eq!(prog.globals[1].fixed_addr, Some(0xC100));
    assert_eq!(prog.globals[2].fixed_addr, Some(0xC200));
    assert_eq!(prog.externs[0].fixed_addr, Some(0xC000));

    for bad in [
        "static mut X: u8 @ 0x10000;",
        "const BIG: u32 = 0x10000u32; static mut X: u8 @ BIG;",
        "static mut Y: u16 = 0xC000u16; static mut X: u8 @ Y;",
    ] {
        assert!(
            crate::compile_str(0, bad).is_err(),
            "expected fixed_addr error for: {bad}"
        );
    }
}

#[test]
fn issue174_pub_crate_separates_module_visibility_from_linker_export() {
    let src = r#"
        mod shared {
            #[inline]
            pub(crate) fn helper(x: u8) -> u8 {
                x +% 1u8
            }
            pub(crate) static mut SHARED_RAM: u8 = 0u8;
        }
        use shared::*;

        #[inline]
        pub(crate) fn root_internal_helper(x: u8) -> u8 {
            helper(x) +% SHARED_RAM
        }

        pub(crate) static mut ROOT_INTERNAL_RAM: u8 = 0u8;

        pub fn exported_entry(x: u8) -> u8 {
            ROOT_INTERNAL_RAM = root_internal_helper(x);
            ROOT_INTERNAL_RAM
        }
    "#;
    let prog = crate::compile_str(0, src).expect("pub(crate) should compile");
    let root_helper = prog
        .functions
        .iter()
        .find(|f| f.name == "root_internal_helper")
        .unwrap();
    assert!(
        !root_helper.is_pub,
        "pub(crate) fn at root must not be marked linker-exported"
    );
    let mod_helper = prog
        .functions
        .iter()
        .find(|f| f.name == "shared__helper")
        .unwrap();
    assert!(!mod_helper.is_pub);
    let exported = prog
        .functions
        .iter()
        .find(|f| f.name == "exported_entry")
        .unwrap();
    assert!(exported.is_pub);
    let root_ram = prog
        .globals
        .iter()
        .find(|g| g.name == "ROOT_INTERNAL_RAM")
        .unwrap();
    assert!(
        !root_ram.is_pub,
        "pub(crate) static at root must not be marked linker-exported"
    );
}

#[test]
fn issue169_typed_fn_ptr_and_volatile_ref_typecheck() {
    let src = r#"
        #[stack(16)]
        #[wcet(200T)]
        type SfxPlayFn = extern "asm" fn(id: u8 in A) clobbers(AF, BC, DE, HL);
        type ReadByteFn = extern "asm" fn(p: &u8 in HL) -> u8 in A clobbers(AF, BC, DE, HL);
        type VolatileU8Ptr = &volatile u8;
        type VolatileMutU8Ptr = &mut volatile u8;

        struct Api {
            sfx_play: SfxPlayFn,
            read_byte: ReadByteFn,
            vblank: VolatileU8Ptr,
            ctrl: VolatileMutU8Ptr,
        }

        static volatile mut VBLANK_FLAG: u8 = 0u8;
        static volatile mut CTRL_REG: u8 = 0u8;

        extern "asm" {
            fn rom_sfx(id: u8 in A) @ 0x8000 clobbers(AF, HL);
        }

        fn read_u8_impl(p: &u8) -> u8 {
            *p
        }

        pub fn use_api(api: &Api, b: &u8) -> u8 {
            api.sfx_play(3u8);
            let f: SfxPlayFn = api.sfx_play;
            f(4u8);
            let _a: u16 = f.addr();
            let _va: u16 = api.vblank.addr();
            api.ctrl.write(0x55u8);
            api.read_byte(b) +% api.vblank.read()
        }

        pub fn build_api() -> Api {
            let raw_fn: SfxPlayFn = unsafe { SfxPlayFn::from_raw(0x8000u16) };
            let _ = raw_fn;
            let raw_vp: VolatileU8Ptr = unsafe { VolatileU8Ptr::from_raw(0xF000u16) };
            let _ = raw_vp;
            Api {
                sfx_play: rom_sfx,
                read_byte: read_u8_impl,
                vblank: &VBLANK_FLAG,
                ctrl: &mut CTRL_REG,
            }
        }
    "#;
    let prog = crate::compile_str(0, src).expect("typed fn ptr & volatile ref should compile");
    let api_struct = prog.structs.iter().find(|s| s.name == "Api").unwrap();
    assert_eq!(
        api_struct.size, 8,
        "each FnPtr / VolatileRef field is 2 bytes"
    );
    assert!(
        prog.fn_ptr_sigs
            .iter()
            .any(|s| s.stack_bytes == Some(16) && s.wcet_tstates == Some(200)),
        "#[stack] and #[wcet] must attach to FnPtr signature"
    );

    // Reject from_raw outside unsafe.
    let err_from_raw = crate::compile_str(
        0,
        r#"
            type F = extern "asm" fn() clobbers(AF, BC, DE, HL);
            pub fn bad() -> F { F::from_raw(0x1000u16) }
        "#,
    )
    .expect_err("from_raw without unsafe must fail");
    assert!(err_from_raw.iter().any(|e| e.message.contains("unsafe")));

    // Reject writing through immutable &volatile u8.
    let err_imm_write = crate::compile_str(
        0,
        r#"
            static volatile mut V: u8 = 0u8;
            pub fn bad() {
                let p: &volatile u8 = &V;
                p.write(1u8);
            }
        "#,
    )
    .expect_err("immutable &volatile .write() must fail");
    assert!(
        err_imm_write
            .iter()
            .any(|e| e.message.contains("immutable"))
    );

    // Reject clobbers mismatch when coercing extern "asm" fn to narrower FnPtr.
    let err_clob = crate::compile_str(
        0,
        r#"
            type NarrowFn = extern "asm" fn(x: u8 in A) clobbers(AF);
            extern "asm" {
                fn wide_fn(x: u8 in A) @ 0x8000 clobbers(AF, BC, DE, HL);
            }
            pub fn bad() -> NarrowFn { wide_fn }
        "#,
    )
    .expect_err("wider clobbers must be rejected");
    assert!(err_clob.iter().any(|e| e.message.contains("clobbers")));
}

#[test]
fn issue114_fixed_mul_hook_and_rounding_attr_validation() {
    let src = r#"
        extern "asm" {
            #[fixed_mul(q8_8)]
            #[wcet(120T)]
            fn fmul_q88(a: q8_8 in HL, b: q8_8 in DE) -> q8_8 in HL clobbers(AF, BC, DE, HL);
        }

        pub fn use_hook(a: q8_8, b: q8_8) -> q8_8 {
            a *% b
        }

        #[fixed_rounding(trunc)]
        pub fn use_trunc(a: q10_6, b: q10_6) -> q10_6 {
            a *% b
        }
    "#;
    let prog = crate::compile_str(0, src).expect("fixed_mul and fixed_rounding should compile");
    let hook_fn = prog
        .functions
        .iter()
        .find(|f| f.name == "use_hook")
        .unwrap();
    assert!(
        hook_fn.blocks.iter().any(|b| b
            .insts
            .iter()
            .any(|i| matches!(i, aun_ir::IrInst::ExternCall { extern_fn: 0, .. }))),
        "q8_8 multiply must lower to ExternCall when #[fixed_mul(q8_8)] is bound"
    );
    let trunc_fn = prog
        .functions
        .iter()
        .find(|f| f.name == "use_trunc")
        .unwrap();
    assert!(
        trunc_fn
            .blocks
            .iter()
            .any(|b| b.insts.iter().any(|i| matches!(
                i,
                aun_ir::IrInst::BinOp {
                    op: aun_ir::IrBinOp::MulFixedTrunc,
                    ..
                }
            ))),
        "#[fixed_rounding(trunc)] must emit MulFixedTrunc"
    );

    // Reject mismatched signature on #[fixed_mul(q8_8)].
    let err_sig = crate::compile_str(
        0,
        r#"
            extern "asm" {
                #[fixed_mul(q8_8)]
                fn bad_mul(a: u16 in HL, b: u16 in DE) -> u16 in HL;
            }
        "#,
    )
    .expect_err("signature mismatch must be rejected");
    assert!(err_sig.iter().any(|e| e.message.contains("fixed_mul")));

    // Reject invalid rounding mode.
    let err_mode = crate::compile_str(
        0,
        r#"
            #[fixed_rounding(ceil)]
            pub fn bad(a: q8_8, b: q8_8) -> q8_8 { a *% b }
        "#,
    )
    .expect_err("unknown rounding mode must fail");
    assert!(
        err_mode
            .iter()
            .any(|e| e.message.contains("fixed_rounding"))
    );
}

#[test]
fn issue130_reentrant_max_depth_validation_and_enforcement() {
    let ok = crate::compile_str(
        0,
        r#"
            #[reentrant(max_depth = 4)]
            pub fn bounded(n: u8) -> u8 {
                if !recursion_budget_ok() {
                    return 0xFFu8;
                }
                if n == 0u8 {
                    return 0u8;
                }
                bounded(n -% 1u8)
            }

            #[reentrant(max_depth = 4)]
            pub fn unenforced(n: u8) -> u8 {
                if n == 0u8 {
                    return 0u8;
                }
                unenforced(n -% 1u8)
            }
        "#,
    )
    .expect("valid #[reentrant(max_depth = N)] should compile");
    let f_bounded = ok.functions.iter().find(|f| f.name == "bounded").unwrap();
    let b_bounded = ok.reentrant_budgets[&f_bounded.id];
    assert_eq!(b_bounded.max_depth, 4);
    assert!(b_bounded.enforced, "entry guard must mark budget enforced");

    let f_unenforced = ok
        .functions
        .iter()
        .find(|f| f.name == "unenforced")
        .unwrap();
    let b_unenforced = ok.reentrant_budgets[&f_unenforced.id];
    assert_eq!(b_unenforced.max_depth, 4);
    assert!(
        !b_unenforced.enforced,
        "missing entry guard must stay unenforced"
    );

    for bad in [
        "#[reentrant(max_depth = 0)] fn f() {}",
        "#[reentrant(max_depth = 300)] fn f() {}",
        "fn f() -> bool { recursion_budget_ok() }",
        "#[reentrant] fn f() -> bool { recursion_budget_ok() }",
    ] {
        assert!(
            crate::compile_str(0, bad).is_err(),
            "expected error for: {bad}"
        );
    }
}

#[test]
fn issue177_asm_operands_and_naked_fn_validation() {
    // Reject register ABI without #[naked], missing register on #[naked], mismatched operand width,
    // immutable out operand, unresolved interpolation, and #[naked] state method on non-#[smc] machine.
    for bad in [
        "fn f(x: u8 in A) {}",
        "#[naked] fn f(x: u8) { asm!(\"ret\"); }",
        "#[naked] fn f() -> u8 { asm!(\"ret\"); }",
        "#[naked] fn f(x: u8 in A) { let y: u8 = 1u8; asm!(\"ret\"); }",
        "fn f() { let x: u16 = 1u16; unsafe { asm!(\"nop\", in(\"a\") x); } }",
        "fn f() { let x: u8 = 0u8; unsafe { asm!(\"nop\", out(\"a\") x); } }",
        "fn f() { unsafe { asm!(\"ld a, ({NO_SUCH_SYM})\"); } }",
        "machine M { state S; on S { #[naked] fn go(x: u8 in A) { asm!(\"ret\"); } } }",
    ] {
        assert!(
            crate::compile_str(0, bad).is_err(),
            "expected error for: {bad}"
        );
    }
}

#[test]
fn issue107_unknown_target_arch_is_rejected() {
    let bad = r#"
        target custom : riscv {
            space Ram @ 0x0000..0xFFFF;
        }
        pub fn main() {}
    "#;
    let errs = crate::compile_str(0, bad).expect_err("unknown explicit ISA must be rejected");
    assert!(
        errs.iter()
            .any(|d| d.message.contains("unknown target architecture")),
        "unexpected diagnostics: {errs:?}"
    );
}

#[test]
fn issue190_hot_attribute_and_likely_unlikely_branch_hints() {
    let src = r#"
        #[hot]
        pub fn fast_entry(x: u8) -> u8 {
            let b: bool = likely(x > 0u8);
            if unlikely(x == 0u8) {
                return 99u8;
            }
            if likely(b) {
                return x +% 1u8;
            }
            0u8
        }
    "#;
    let prog = crate::compile_str(0, src).expect("front compile #190");
    let f = prog
        .functions
        .iter()
        .find(|f| f.name == "fast_entry")
        .unwrap();
    assert!(f.is_hot, "expected #[hot] to set IrFunction::is_hot");
    assert!(
        f.branch_hints.values().any(|&h| h == BranchHint::Unlikely),
        "expected Unlikely branch hint: {:?}",
        f.branch_hints
    );
    assert!(
        f.branch_hints.values().any(|&h| h == BranchHint::Likely),
        "expected Likely branch hint: {:?}",
        f.branch_hints
    );

    for bad in [
        "#[hot] #[cold] pub fn both() {}",
        "#[hot(1)] pub fn with_arg() {}",
        "pub fn bad_arg(x: u8) -> bool { likely(x) }",
        "pub fn bad_arity() -> bool { unlikely() }",
    ] {
        assert!(
            crate::compile_str(0, bad).is_err(),
            "expected error for invalid #190 syntax: {bad}"
        );
    }
}

#[test]
fn issue188_dispatch_patchable_and_obsolete_smc_diagnostic() {
    let ok = r#"
        #[dispatch(patchable)]
        machine M {
            state A;
            state B;
            transitions { A -> B; }
        }
        pub fn main() {}
    "#;
    let prog = crate::compile_str(0, ok).expect("#[dispatch(patchable)] must succeed");
    assert!(prog.machines[0].smc, "expected MachineDef::smc == true");

    for (bad, needle) in [
        ("#[smc] machine M { state A; } pub fn main() {}", "obsolete"),
        ("#[smc] pub fn f() {}", "obsolete"),
        (
            "#[dispatch] machine M { state A; } pub fn main() {}",
            "expects `patchable`",
        ),
        (
            "#[dispatch(unknown)] machine M { state A; } pub fn main() {}",
            "expects `patchable`",
        ),
    ] {
        let errs = crate::compile_str(0, bad).expect_err(&format!("expected error for: {bad}"));
        assert!(
            errs.iter().any(|d| d.message.contains(needle)),
            "expected `{needle}` in diagnostics for `{bad}`, got: {errs:?}"
        );
    }
}
