mod asm_and_registers;
mod concat;
mod enums_and_match;
mod items_and_attributes;
mod machine_blocks;
mod ranges_and_numbers;
mod references_and_generics;
mod struct_and_array_layout;
mod transit;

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
            fn read2(x: &u8, y: &u8) -> u8 { *x +% *y }
            fn ok() {
                let mut p: Pair = Pair { a: 1, b: 2 };
                swap(&mut p.a, &mut p.b);
                let r = &mut p.a;
                swap(r, &mut p.b);
                let mut v: u8 = 3;
                let s = &v;
                let _ = read2(s, &v);
            }
        "#;
    let file = Parser::parse_str(0, src).unwrap();
    Checker::check_and_lower(&file).expect("disjoint field & shared borrows should pass");

    for bad_src in [
        r#"
            fn swap(x: &mut u8, y: &mut u8) {}
            fn bad() {
                let mut a: u8 = 1;
                swap(&mut a, &mut a);
            }
        "#,
        // Local mutable reference alias passed alongside `&mut a`
        r#"
            fn f(x: &mut u8, y: &mut u8) { *x = 2; *y = 3; }
            fn bad() {
                let mut a: u8 = 1;
                let r = &mut a;
                f(r, &mut a);
            }
        "#,
        // Chained local reference alias (`let r2 = r;`)
        r#"
            fn f(x: &mut u8, y: &mut u8) { *x = 2; *y = 3; }
            fn bad() {
                let mut a: u8 = 1;
                let r = &mut a;
                let r2 = r;
                f(r2, &mut a);
            }
        "#,
        // Immutable local alias + mutable borrow of same root
        r#"
            fn f(x: &u8, y: &mut u8) { *y = *x; }
            fn bad() {
                let mut a: u8 = 1;
                let r = &a;
                f(r, &mut a);
            }
        "#,
        // Conflicting field alias (`let r = &mut p.a; swap(r, &mut p.a)`)
        r#"
            struct Pair { a: u8, b: u8 }
            fn swap(x: &mut u8, y: &mut u8) {}
            fn bad() {
                let mut p: Pair = Pair { a: 1, b: 2 };
                let r = &mut p.a;
                swap(r, &mut p.a);
            }
        "#,
        // Mutable reference parameter aliased across two call arguments
        r#"
            fn f(x: &mut u8, y: &mut u8) {}
            fn bad(x: &mut u8) {
                f(x, x);
            }
        "#,
    ] {
        let bad_file = Parser::parse_str(0, bad_src).unwrap();
        let errs = Checker::check_and_lower(&bad_file)
            .expect_err(&format!("expected aliasing error for:\n{bad_src}"));
        assert!(
            errs.iter()
                .any(|d| d.message.contains("aliasing violation")),
            "expected aliasing violation for:\n{bad_src}\ngot: {errs:?}"
        );
    }
}

#[test]
fn self_transition_initializes_the_fields_of_the_state_again() {
    let src = |init: &str| {
        format!(
            "machine M {{
                state P {{ kept: u8, state A {{ x: u8 }}; initial A; }}
                transitions {{ P::A -> P::A; }}
                on P::A {{ fn step(&mut self) {{ transit P::A{init}; }} }}
            }}"
        )
    };
    let check = |init: &str| {
        let file = Parser::parse_str(0, &src(init)).unwrap();
        Checker::check_and_lower(&file)
    };
    assert!(check(" { x: self.x +% 1u8 }").is_ok());
    let errs = check("").unwrap_err();
    assert!(
        errs.iter()
            .any(|d| d.message.contains("requires 1 field(s), got 0")),
        "{errs:?}"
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
                        transit MagnetHeld;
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
                d.transit(Open);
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
            #[space(HighMainRam)]
            static mut SCORE: u8;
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

    // #822: `#[requires(bank(VramAlu), di)]` initializes `active_banks` inside the function body
    // so banked statics and other `#[requires(bank(VramAlu), di)]` callees work without a nested
    // `with bank(VramAlu)` block, while shadowed default banks (like `SCORE` in `HighMainRam`)
    // are still rejected.
    let ok_req = format!(
        r#"{base_target}
        #[space(VramAlu)]
        volatile static mut GVRAM_ALU: [u8; 16] @ 0xC000;

        #[requires(bank(VramAlu), di)]
        fn xor_hbar(base: u16) {{
            GVRAM_ALU[base] = 0xFFu8;
            gfx_fill(1u8);
        }}

        pub fn draw_req() {{
            with bank(VramAlu) {{
                xor_hbar(0u16);
            }}
        }}
        "#
    );
    let ok_req_file = Parser::parse_str(0, &ok_req).unwrap();
    let ok_req_prog = Checker::check_and_lower(&ok_req_file)
        .expect("#822: #[requires(bank(VramAlu), di)] fn body must see VramAlu active");
    let xor_fid = ok_req_prog
        .functions
        .iter()
        .position(|f| f.name == "xor_hbar")
        .unwrap();
    assert!(
        !aun_ir::overlay::is_fn_spillable_to_secondary_space(&ok_req_prog, xor_fid),
        "#822: #[requires(bank(VramAlu), di)] fn must not be spillable into secondary high space"
    );

    let bad_req_shadow = format!(
        r#"{base_target}
        #[requires(bank(VramAlu), di)]
        fn bad_req() {{
            gfx_fill(SCORE);
        }}
        "#
    );
    let bad_req_file = Parser::parse_str(0, &bad_req_shadow).unwrap();
    let bad_req_errs = Checker::check_and_lower(&bad_req_file).unwrap_err();
    assert!(
        bad_req_errs
            .iter()
            .any(|d| d.message.contains("bank conflict")),
        "#822: shadowed default bank access inside #[requires(bank(VramAlu), di)] must still fail: {bad_req_errs:?}"
    );

    // Calling a `#[requires(bank(VramAlu), di)]` Aun fn outside `with bank(VramAlu)` must fail.
    let bad_req_call = format!(
        r#"{base_target}
        #[requires(bank(VramAlu), di)]
        fn xor_hbar_only() {{
            gfx_fill(1u8);
        }}
        pub fn bad_caller() {{
            xor_hbar_only();
        }}
        "#
    );
    let bad_req_call_file = Parser::parse_str(0, &bad_req_call).unwrap();
    let bad_req_call_errs = Checker::check_and_lower(&bad_req_call_file).unwrap_err();
    assert!(
        bad_req_call_errs
            .iter()
            .any(|d| d.message.contains("bank conflict"))
            && bad_req_call_errs
                .iter()
                .any(|d| d.message.contains("requires `di`")),
        "#822: calling #[requires(bank(VramAlu), di)] fn without bank+di must fail: {bad_req_call_errs:?}"
    );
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

            type VoidFn = fn();
            type U8Cb = extern "asm" fn(u8 in a);

            fn my_fn() {}

            pub fn entry(f: u8) -> u16 {
                let p0: VoidFn = my_fn;
                let p1: U8Cb = _ext_cb;
                let p2: u16 = addr_of(_bios_chput);
                _bios_chput(0x41u8);
                p0();
                p1(7u8);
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
                stack IStack @ 0x0080..0x00FF;

                interrupt_controller Ch559Int {
                    disable => asm!("clr EA");
                    enable  => asm!("setb EA");
                    source Usb @ irq(8);
                }
            }

            const IE: u8 = 0xA8u8;
            const UEP0_CTRL: u8 = 0xDCu8;
            #[align(64)]
            #[space(XData)]
            static mut EP0_BUF: [u8; 64];
            static DESCRIPTOR: [u8; 4] = [0x12u8, 0x01u8, 0x00u8, 0x02u8];
            const TABLE_C: [u8; 2] = [1u8, 2u8];

            extern "asm" {
                #[space(XData)]
                static mut _USB_DMA: u16;
                fn _ch_delay(ms: u8 in dpl);
            }

            #[interrupt(Usb, using(bank1))]
            fn usb_isr() {
                io_bit_out(IE, 7u8, false);
                io_out(UEP0_CTRL, 0x02u8);
                EP0_BUF[0] = DESCRIPTOR[0] +% TABLE_C[0];
                _USB_DMA = 0u16;
                _ch_delay(1u8);
                io_bit_out(IE, 7u8, true);
            }
        "#;
    let file = Parser::parse_str(0, good_src).expect("CH559 target should parse");
    let prog = Checker::check_and_lower(&file).expect("CH559 target should lower cleanly");
    let target = prog.target.as_ref().unwrap();
    assert_eq!(target.arch, "mcs51");
    assert_eq!(target.spaces[0].kind, IrAddrSpace::Data);
    assert_eq!(target.spaces[1].kind, IrAddrSpace::XData);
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

    // Verify guards: &volatile -> non-volatile &T, #[dispatch(patchable)] on mcs51,
    // out-of-range SFR io_out, non-bit-addressable io_bit_out, unknown space, numeric using(1),
    // and undeclared space without fallback.
    for (bad_src, expected_err) in [
        (
            "volatile static mut IO: u8 @ 0xF000; fn f() { let p: &u8 = &IO; }",
            "VolatileRef",
        ),
        (
            "target ch : mcs51 { } #[dispatch(patchable)] machine M { state A; } fn f() {}",
            "#[dispatch(patchable)]",
        ),
        (
            "target ch : mcs51 { } fn f() { io_out(0x10u8, 1u8); }",
            "0x80..=0xFF",
        ),
        (
            "target ch : mcs51 { } fn f() { io_bit_out(0x89u8, 0u8, true); }",
            "divisible by 8",
        ),
        (
            "target ch : z80 { } fn f() { io_bit_out(0x90u8, 0u8, true); }",
            "bit-addressable I/O",
        ),
        (
            "target ch : mcs51 { space XData : xdata @ 0..0xFF; } #[space(Bogus)] static mut V: u8; fn f() {}",
            "unknown target address space",
        ),
        (
            "target ch : z80 { space MainRam @ 0x0100..0x7FFF; } #[space(XData)] static mut V: u8; fn f() {}",
            "unknown target address space",
        ),
        (
            "target ch : mcs51 { interrupt_controller C { source T0 @ irq(1); } } #[interrupt(T0, using(1))] fn isr() {}",
            "bank1",
        ),
        (
            "target ch : z80 { space MainRam @ 0x0100..0x7FFF; } fn f() { #[space(MainRam)] let x: u8 = 0u8; }",
            "not supported on this target",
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
        #[space(XData)]
        static mut XBUF: [u8; 4] = [0x11, 0x22, 0x33, 0x44];
        #[space(XData)]
        static mut XVAL: u16 = 0xBEEFu16;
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
    assert_eq!(callee.specialize_params.as_slice(), &[0usize, 2usize][..]);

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

            machine App {
                total_score: u16,

                #[swap_boundary]
                state Title { cursor: u8 };

                #[swap_boundary]
                state InGame {
                    lives: u8,
                    #[space(HighMainRam)]
                    static mut ITEM_BUF: [u8; 64];

                    extern "asm" {
                        fn physics_step(v: u8 in A) clobbers(AF);
                    }

                    #[swap_boundary]
                    state Stage1 {
                        wave: u8,
                        #[space(HighMainRam)]
                        static mut STAGE_BUF: [u8; 32];
                    };

                    #[swap_boundary]
                    state Stage2 {
                        boss_hp: u8,
                        #[space(HighMainRam)]
                        static mut STAGE_BUF: [u8; 48];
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
                        transit InGame::Stage1 { lives: 3u8, wave: 1u8 };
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
                        transit InGame::Stage2 { boss_hp: 99u8 };
                    }
                }

                on InGame::Stage2 {
                    fn update(&mut self) {
                        STAGE_BUF[0] = self.boss_hp;
                        transit Title { cursor: 0u8 };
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
                fn main() { M.transit(Idle { c: 1u8 }); }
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
        // Multi-producer via indirect call (`extern "asm" fn`) from ISR + direct push in main
        (
            r#"
                type F = extern "asm" fn() clobbers(AF, BC, DE, HL);
                static mut Q: Queue<u8, 4>;
                fn send() { let _ = Q.push(1u8); }
                #[interrupt(Vrtc)]
                fn isr() { let cb: F = send; cb(); }
                fn main() { let _ = Q.push(2u8); }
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

    // Positive control: single producer via indirect call solely inside ISR, consumer in main
    let ok_indirect = r#"
        type F = extern "asm" fn() clobbers(AF, BC, DE, HL);
        static mut Q: Queue<u8, 4>;
        fn send() { let _ = Q.push(1u8); }
        #[interrupt(Vrtc)]
        fn isr() { let cb: F = send; cb(); }
        fn main() { let mut x: u8 = 0u8; let _ = Q.pop(&mut x); }
    "#;
    let ok_f = Parser::parse_str(0, ok_indirect).expect("positive indirect SPSC should parse");
    Checker::check_and_lower(&ok_f).expect("single-producer indirect ISR push should pass SPSC");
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
            #[space(B0)]
            static mut X: u8 = 1u8;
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
            #[space(B0)]
            static mut B_ZERO: u8 = 0u8;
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
fn export_attribute_bare_alias_modules_and_rejections() {
    let ok_src = r#"
            #[export("_custom_g")]
            pub static mut G: u16 = 0x1234u16;

            #[export]
            static mut RAW_FLAG: u8 = 1u8;

            #[export]
            const LUT: [u8; 2] = [10u8, 20u8];

            #[export("stage1_on_target_hit")]
            pub fn on_hit() -> u16 { G }

            #[export]
            fn private_entry() -> u8 { RAW_FLAG +% LUT[0] }

            mod sub {
                #[export]
                fn sub_exported() -> u8 { 7u8 }

                #[export("sub_alias")]
                pub fn sub_aliased() -> u8 { 8u8 }
            }

            fn main() {}
        "#;
    let prog = crate::compile_str(0, ok_src).expect("should compile #[export]");
    let g = prog.globals.iter().find(|g| g.name == "G").unwrap();
    assert_eq!(g.export_name.as_deref(), Some("_custom_g"));
    let rf = prog.globals.iter().find(|g| g.name == "RAW_FLAG").unwrap();
    assert_eq!(rf.export_name.as_deref(), Some("RAW_FLAG"));
    let lut = prog.globals.iter().find(|g| g.name == "LUT").unwrap();
    assert_eq!(lut.export_name.as_deref(), Some("LUT"));
    let on_hit = prog.functions.iter().find(|f| f.name == "on_hit").unwrap();
    assert_eq!(on_hit.export_name.as_deref(), Some("stage1_on_target_hit"));
    let priv_fn = prog
        .functions
        .iter()
        .find(|f| f.name == "private_entry")
        .unwrap();
    assert_eq!(priv_fn.export_name.as_deref(), Some("private_entry"));
    assert!(!priv_fn.is_pub);
    let sub_exp = prog
        .functions
        .iter()
        .find(|f| f.name == "sub__sub_exported")
        .unwrap();
    assert_eq!(
        sub_exp.export_name.as_deref(),
        Some("sub_exported"),
        "bare #[export] inside submodule must export unmangled item name"
    );
    let sub_alias = prog
        .functions
        .iter()
        .find(|f| f.name == "sub__sub_aliased")
        .unwrap();
    assert_eq!(sub_alias.export_name.as_deref(), Some("sub_alias"));

    // Multi-unit resolution also preserves unmangled names for bare #[export].
    let u0 = Parser::parse_str(0, "#[export] fn init() -> u8 { 1u8 }").expect("parse u0");
    let u1 = Parser::parse_str(1, "pub fn helper() -> u8 { 2u8 }").expect("parse u1");
    let merged = crate::resolve::resolve_units(vec![("wasm".into(), u0), ("lib".into(), u1)])
        .expect("resolve_units");
    let mprog = Checker::check_and_lower(&merged).expect("check multi-unit");
    let init_fn = mprog
        .functions
        .iter()
        .find(|f| f.export_name.as_deref() == Some("init"))
        .expect("bare #[export] in multi-unit must export `init`");
    assert_eq!(init_fn.name, "wasm__init");

    // Retired and malformed export forms must be rejected.
    for (label, bad_src) in [
        (
            "retired #[export_name = \"...\"]",
            "#[export_name = \"old\"] pub fn bad() {}",
        ),
        (
            "retired #[export_name(\"...\")]",
            "#[export_name(\"old_call\")] pub fn bad() {}",
        ),
        (
            "equals form #[export = \"...\"]",
            "#[export = \"bad\"] pub fn bad() {}",
        ),
        ("empty parens #[export()]", "#[export()] pub fn bad() {}"),
        (
            "empty string #[export(\"\")]",
            "#[export(\"\")] pub fn bad() {}",
        ),
        (
            "non-string #[export(foo)]",
            "#[export(foo)] pub fn bad() {}",
        ),
        (
            "multiple args #[export(\"a\", \"b\")]",
            "#[export(\"a\", \"b\")] pub fn bad() {}",
        ),
        (
            "invalid identifier #[export(\"1bad\")]",
            "#[export(\"1bad\")] pub fn bad() {}",
        ),
        (
            "duplicate exported symbol across functions",
            "#[export(\"dup\")] fn a() {} #[export(\"dup\")] fn b() {}",
        ),
        (
            "duplicate exported symbol bare vs alias",
            "#[export] fn foo() {} #[export(\"foo\")] fn bar() {}",
        ),
        (
            "#[export] combined with #[test]",
            "#[export] #[test] fn t() {}",
        ),
        (
            "#[export] on scalar const",
            "#[export] const X: u8 = 1u8; fn main() {}",
        ),
    ] {
        assert!(
            crate::compile_str(0, bad_src).is_err(),
            "expected compile error for `{label}`"
        );
    }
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
fn issue826_bank_family_loop_and_polymorphic_requires_checking() {
    let ok_src = r#"
target pc88sr : z80 {
    space MainRam @ 0x0100..0xBFFF;
    stack MainStack @ 0xBF80..0xBFFF;
    bank_group High64K @ 0xC000..0xFFFF {
        bank HighMainRam @ 0xC000..0xFFFF;
        bank VramB @ 0xC000..0xFFFF requires di;
        bank VramR @ 0xC000..0xFFFF requires di;
        bank VramG @ 0xC000..0xFFFF requires di;
        default HighMainRam;
        switch(to) {
            HighMainRam => { io_out(0x5F, 0x00); }
            VramB => { io_out(0x5C, 0x00); }
            VramR => { io_out(0x5D, 0x00); }
            VramG => { io_out(0x5E, 0x00); }
        }
    }
}

#[space(HighMainRam)]
static mut SHARED: u8 = 0u8;

#[requires(bank(VramB | VramR | VramG), di)]
fn draw_plane(out_acc: &mut u8) {
    let v = with bank(HighMainRam) { SHARED };
    *out_acc = *out_acc +% v;
}

pub fn main() -> u8 {
    let mut acc: u8 = 0u8;
    for plane in [VramB, VramR, VramG] {
        with bank(plane) {
            draw_plane(&mut acc);
        }
    }
    acc
}
"#;
    let f_ok = Parser::parse_str(0, ok_src).expect("should parse #826");
    let prog = Checker::check_and_lower(&f_ok).expect("should check #826");
    aun_ir::verify::verify_program(&prog).expect("MIR should verify cleanly");
    assert!(
        prog.globals
            .iter()
            .any(|g| g.name == "__aun_dyn_bank_High64K"),
        "expected hidden __aun_dyn_bank_High64K global for polymorphic bank function"
    );

    // Negative: calling a single-bank `VramB` function from a `VramB | VramR | VramG` loop must fail.
    let bad_narrow = r#"
target pc88sr : z80 {
    space MainRam @ 0x0100..0xBFFF;
    bank_group High64K @ 0xC000..0xFFFF {
        bank HighMainRam @ 0xC000..0xFFFF;
        bank VramB @ 0xC000..0xFFFF requires di;
        bank VramR @ 0xC000..0xFFFF requires di;
        default HighMainRam;
        switch(to) {
            HighMainRam => { io_out(0x5F, 0x00); }
            VramB => { io_out(0x5C, 0x00); }
            VramR => { io_out(0x5D, 0x00); }
        }
    }
}

#[requires(bank(VramB), di)]
fn only_blue() {}

pub fn main() {
    for plane in [VramB, VramR] {
        with bank(plane) {
            only_blue();
        }
    }
}
"#;
    let f_bad = Parser::parse_str(0, bad_narrow).expect("should parse");
    let errs = Checker::check_and_lower(&f_bad).unwrap_err();
    assert!(
        errs.iter().any(|d| d.message.contains("bank conflict")),
        "expected bank conflict when calling single-bank fn from dynamic bank loop, got: {errs:?}"
    );

    // Negative: calling polymorphic `VramB | VramR` from default `HighMainRam` must fail.
    let bad_caller = r#"
target pc88sr : z80 {
    space MainRam @ 0x0100..0xBFFF;
    bank_group High64K @ 0xC000..0xFFFF {
        bank HighMainRam @ 0xC000..0xFFFF;
        bank VramB @ 0xC000..0xFFFF requires di;
        bank VramR @ 0xC000..0xFFFF requires di;
        default HighMainRam;
        switch(to) {
            HighMainRam => { io_out(0x5F, 0x00); }
            VramB => { io_out(0x5C, 0x00); }
            VramR => { io_out(0x5D, 0x00); }
        }
    }
}

#[requires(bank(VramB | VramR), di)]
fn poly_vram() {}

pub fn main() {
    critical {
        poly_vram();
    }
}
"#;
    let f_bad2 = Parser::parse_str(0, bad_caller).expect("should parse");
    let errs2 = Checker::check_and_lower(&f_bad2).unwrap_err();
    assert!(
        errs2.iter().any(|d| d.message.contains("bank conflict")),
        "expected bank conflict when calling polymorphic fn from HighMainRam, got: {errs2:?}"
    );
}

#[test]
fn issue828_vector_table_and_controller_default_rearm_validation() {
    let ok_src = r#"
target pc88sr : z80 {
    space MainRam @ 0x0100..0xBFFF;
    interrupt_controller IrqCtrl {
        vector_table @ 0x0200, count = 8;
        rearm => { io_out(0xE4, G_IRQ_LEVEL); }
        source Timer @ im2(1);
        source Vrtc  @ im2(0x0204);
    }
}

static mut G_IRQ_LEVEL: u8 = 0x08u8;
static mut TICKS: u8 = 0u8;

#[interrupt(Vrtc)]
fn on_vrtc() {
    TICKS = TICKS +% 1u8;
}

pub fn main() {}
"#;
    let f_ok = Parser::parse_str(0, ok_src).expect("should parse #828");
    let prog = Checker::check_and_lower(&f_ok).expect("should check #828");
    let ic = &prog.target.as_ref().unwrap().interrupt_controllers[0];
    assert_eq!(ic.vector_table, Some((0x0200, 8)));
    assert_eq!(ic.default_rearm.len(), 1);
    assert_eq!(ic.default_rearm[0].port, 0xE4);
    assert_eq!(ic.default_rearm[0].val_expr, "G_IRQ_LEVEL");

    // Negative: unaligned Z80 vector_table base must fail.
    let bad_align = r#"
target pc88sr : z80 {
    interrupt_controller IrqCtrl {
        vector_table @ 0x0201, count = 8;
        source Vrtc @ im2(2);
    }
}
pub fn main() {}
"#;
    let f_ba = Parser::parse_str(0, bad_align).expect("should parse");
    let errs_ba = Checker::check_and_lower(&f_ba).unwrap_err();
    assert!(
        errs_ba
            .iter()
            .any(|d| d.message.contains("256-byte aligned")),
        "expected alignment diagnostic, got: {errs_ba:?}"
    );

    // Negative: out-of-range slot must fail.
    let bad_slot = r#"
target pc88sr : z80 {
    interrupt_controller IrqCtrl {
        vector_table @ 0x0200, count = 8;
        source Bad @ im2(9);
    }
}
pub fn main() {}
"#;
    let f_bs = Parser::parse_str(0, bad_slot).expect("should parse");
    let errs_bs = Checker::check_and_lower(&f_bs).unwrap_err();
    assert!(
        errs_bs.iter().any(|d| d.message.contains("does not fit")),
        "expected slot range diagnostic, got: {errs_bs:?}"
    );
}

#[test]
fn target_address_widths_and_inline_asm_regs_cover_all_arches() {
    // AArch64, pi32v2, wasm32 accept 32-bit space and fixed `@` addresses.
    for (arch, addr) in [
        ("aarch64", "0x4000_1000"),
        ("pi32v2", "0x0100_2000"),
        ("wasm32", "0x0010_0000"),
    ] {
        let src = format!(
            "target t : {arch} {{ space Ram @ 0x0001_0000..0x4FFF_FFFF; }}\n\
             volatile static mut REG: u32 @ {addr};\n\
             pub fn main() -> u32 {{ REG }}\n"
        );
        let f = Parser::parse_str(0, &src).expect("parse");
        let prog = Checker::check_and_lower(&f)
            .unwrap_or_else(|e| panic!("expected 32-bit addr ok on {arch}: {e:?}"));
        assert_eq!(
            prog.globals[0].fixed_addr,
            Some(u32::from_str_radix(&addr[2..].replace('_', ""), 16).unwrap())
        );
    }

    // WDC 65816 accepts 24-bit fixed addresses and rejects >24-bit.
    let ok_65816 = "target sfc : wdc65816 { space Work @ 0x7E0000..0x7FFFFF; }\n\
                    volatile static mut W: u8 @ 0x7E1234;\n\
                    pub fn main() -> u8 { W }\n";
    let f = Parser::parse_str(0, ok_65816).unwrap();
    let prog = Checker::check_and_lower(&f).expect("24-bit 65816 fixed addr");
    assert_eq!(prog.globals[0].fixed_addr, Some(0x7E_1234));

    let bad_65816 = "target sfc : wdc65816 { }\n\
                     volatile static mut W: u8 @ 0x0100_0000;\n\
                     pub fn main() -> u8 { W }\n";
    let f = Parser::parse_str(0, bad_65816).unwrap();
    let errs = Checker::check_and_lower(&f).unwrap_err();
    assert!(
        errs.iter().any(|d| d.message.contains("0xFFFFFF")),
        "expected 24-bit range error for wdc65816, got: {errs:?}"
    );

    // MCS-51 accepts its native inline asm registers (`dptr`, `r0`, `a`) and rejects Z80 `hl`.
    let ok_mcs51 = "target ch : mcs51 { }\n\
                    pub fn main(p: u16) { unsafe { asm!(\"nop\", in(\"dptr\") p); } }\n";
    let f = Parser::parse_str(0, ok_mcs51).unwrap();
    Checker::check_and_lower(&f).expect("mcs51 dptr inline asm should succeed");

    let bad_mcs51 = "target ch : mcs51 { }\n\
                     pub fn main(p: u16) { unsafe { asm!(\"nop\", in(\"hl\") p); } }\n";
    let f = Parser::parse_str(0, bad_mcs51).unwrap();
    let errs = Checker::check_and_lower(&f).unwrap_err();
    assert!(
        errs.iter().any(|d| d.message.contains("MCS-51")),
        "expected MCS-51 register error, got: {errs:?}"
    );

    // M68k accepts native `d0`..`d7` (1/2/4B) and `a0`..`a6` (2/4B), and rejects Z80 `hl` or 1B `a0`.
    let ok_m68k = "target x68k : m68k { }\n\
                   pub fn main(v: u8, w: u16, p: u32) -> i32 {\n\
                       let mut ret: i32 = 0;\n\
                       unsafe {\n\
                           asm!(\"trap #15\", in(\"d0\") v, in(\"d1\") w, in(\"a0\") p, out(\"d0\") ret, clobbers(d1, a0));\n\
                       }\n\
                       ret\n\
                   }\n";
    let f = Parser::parse_str(0, ok_m68k).unwrap();
    Checker::check_and_lower(&f).expect("m68k native inline asm registers should succeed");

    let bad_m68k_reg = "target x68k : m68k { }\n\
                        pub fn main(p: u16) { unsafe { asm!(\"nop\", in(\"hl\") p); } }\n";
    let f = Parser::parse_str(0, bad_m68k_reg).unwrap();
    let errs = Checker::check_and_lower(&f).unwrap_err();
    assert!(
        errs.iter().any(|d| d.message.contains("M68k")),
        "expected M68k register error, got: {errs:?}"
    );

    let bad_m68k_byte_an = "target x68k : m68k { }\n\
                            pub fn main(b: u8) { unsafe { asm!(\"nop\", in(\"a0\") b); } }\n";
    let f = Parser::parse_str(0, bad_m68k_byte_an).unwrap();
    let errs = Checker::check_and_lower(&f).unwrap_err();
    assert!(
        errs.iter().any(|d| d.message.contains("2- or 4-byte")),
        "expected 2/4B address register error, got: {errs:?}"
    );

    // Targets without register-bound inline asm (e.g. mos6502) must not fall back to Z80 regs.
    for arch in ["mos6502", "wdc65816", "spc700", "i8086"] {
        let src = format!(
            "target t : {arch} {{ }}\n\
             pub fn main(p: u16) {{ unsafe {{ asm!(\"nop\", in(\"hl\") p); }} }}\n"
        );
        let f = Parser::parse_str(0, &src).unwrap();
        let errs = Checker::check_and_lower(&f).unwrap_err();
        assert!(
            errs.iter().any(|d| d.message.contains("not yet supported")),
            "expected explicit unsupported asm! reg error on {arch}, got: {errs:?}"
        );
    }
}

#[test]
fn bare_interrupt_attr_marks_isr_root_without_controller_source() {
    let ok = r#"
        target x68000 : m68k { space Ram @ 0x000000..0x0FFFFF; }
        static mut TICKS: u32 = 0u32;

        #[interrupt]
        fn on_irq() {
            TICKS = TICKS +% 1u32;
        }

        pub fn main() -> u32 {
            let h: fn() = on_irq;
            h.addr()
        }
    "#;
    let prog = crate::compile_str(0, ok).expect("bare #[interrupt] should typecheck");
    let isr = prog
        .functions
        .iter()
        .find(|f| f.name == "on_irq")
        .expect("on_irq fn");
    assert_eq!(isr.interrupt_source.as_deref(), Some(""));
    assert!(prog.is_isr_root(isr));

    // Bare #[interrupt] must still have signature fn().
    let bad_sig = r#"
        target x68000 : m68k { }
        #[interrupt]
        fn bad_isr(x: u8) -> u8 { x }
    "#;
    let errs = crate::compile_str(0, bad_sig).unwrap_err();
    assert!(
        errs.iter()
            .any(|d| d.message.contains("must have signature `fn()`")),
        "expected fn() signature error, got: {errs:?}"
    );
}

#[test]
fn text_encoding_is_selected_before_rom_interning() {
    let src = r#"
 target demo : m68k { encoding sjis; }
 fn a() -> &const [u8] { "表ソ\xff\0" }
 fn b() -> &const [u8] { utf8"表" }
 fn c() -> &const [u8] { b"表" }
 fn d() -> &const [u8] { sjis"①" }
 static S: [u8; 2] = "表";
 "#;
    let file = Parser::parse_str(0, src).unwrap();
    let ir = Checker::check_and_lower(&file).unwrap();
    let data: Vec<_> = ir.globals.iter().map(|g| g.init.as_slice()).collect();
    assert!(data.contains(&&[0x95, 0x5c, 0x83, 0x5c, 255, 0][..]));
    assert!(data.contains(&"表".as_bytes()));
    assert!(data.contains(&&[0x87, 0x40][..]));
    assert!(data.contains(&&[0x95, 0x5c][..]));
}

#[test]
fn text_encoding_override_and_unrepresentable_character() {
    let file = Parser::parse_str(
        0,
        r#"fn f()->&const [u8] { sjis"表" } fn g()->&const [u8] { "\xff表" }"#,
    )
    .unwrap();
    let ir = Checker::check_and_lower(&file).unwrap();
    assert!(ir.globals.iter().any(|g| g.init == [0x95, 0x5c]));
    assert!(ir.globals.iter().any(|g| g.init == [255, 0xe8, 0xa1, 0xa8]));
    let file = Parser::parse_str(0, r#"fn f()->&const [u8] { sjis"🦀" }"#).unwrap();
    assert!(
        Checker::check_and_lower(&file)
            .unwrap_err()
            .iter()
            .any(|e| e.message.contains("sjis"))
    );
}
