use crate::cmd::{build::cmd_build, inspect::cmd_inspect, test::cmd_test};
use crate::config::{OptTomlConfig, apply_opt_config};
use crate::diag::{compile_file, compile_files};
use aun_interp::{Interpreter, TestOutcome};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::{env, fs};

#[test]
fn cli_build_bin_links_external_s_and_aun_toml() {
    let tmp = env::temp_dir().join(format!("aun_cli_ext_s_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).unwrap();

    fs::write(tmp.join("defs.inc"), "ADD_VAL .equ 7\n").unwrap();
    fs::write(
        tmp.join("ext.s"),
        r#"
            .include "defs.inc"
            .area _CODE
            .globl _ext_add
        _ext_add::
            add a, #ADD_VAL
            ret
        "#,
    )
    .unwrap();
    fs::write(
        tmp.join("helper.aun"),
        r#"
            pub fn extra(x: u8) -> u8 {
                x +% 1u8
            }
        "#,
    )
    .unwrap();
    fs::write(
        tmp.join("main.aun"),
        r#"
            extern "asm" {
                fn _ext_add(v: u8 in a) -> u8 in a clobbers(A, F);
            }
            pub fn entry(x: u8) -> u8 {
                _ext_add(x) +% helper::extra(x)
            }
        "#,
    )
    .unwrap();
    fs::write(
        tmp.join("aun.toml"),
        r#"
entry = "main.aun"
sources = ["helper.aun"]
asm_sources = ["ext.s"]
code_origin = 0x0200
ram_base = 0xD000
"#,
    )
    .unwrap();

    let out1 = tmp.join("out_direct");
    let args1: Vec<String> = [
        "--release",
        "--format",
        "bin",
        tmp.join("main.aun").to_str().unwrap(),
        tmp.join("helper.aun").to_str().unwrap(),
        tmp.join("ext.s").to_str().unwrap(),
        "-o",
        out1.to_str().unwrap(),
    ]
    .into_iter()
    .map(String::from)
    .collect();
    assert_eq!(cmd_build(&args1), ExitCode::SUCCESS);
    assert!(out1.join("main.bin").is_file());
    assert!(out1.join("main.asm").is_file());
    assert!(out1.join("main.sym").is_file());
    assert!(out1.join("main.manifest.json").is_file());
    let sym1 = fs::read_to_string(out1.join("main.sym")).unwrap();
    assert!(sym1.contains("_ext_add"));

    let out2 = tmp.join("out_toml");
    let args2: Vec<String> = [
        "--release",
        tmp.join("aun.toml").to_str().unwrap(),
        "-o",
        out2.to_str().unwrap(),
    ]
    .into_iter()
    .map(String::from)
    .collect();
    assert_eq!(cmd_build(&args2), ExitCode::SUCCESS);
    let manifest2 = fs::read_to_string(out2.join("main.manifest.json")).unwrap();
    assert!(manifest2.contains("\"code_origin\": \"0x0200\""));
    assert!(manifest2.contains("\"base\": \"0xD000\""));

    let sdas_err_args: Vec<String> = [
        "--format",
        "sdasz80",
        tmp.join("main.aun").to_str().unwrap(),
        tmp.join("ext.s").to_str().unwrap(),
    ]
    .into_iter()
    .map(String::from)
    .collect();
    assert_eq!(cmd_build(&sdas_err_args), ExitCode::FAILURE);

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn cli_inspect_loads_multi_file_projects_and_manifests() {
    let tmp = env::temp_dir().join(format!("aun_cli_inspect_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).unwrap();
    fs::write(
        tmp.join("helper.aun"),
        "pub fn extra(x: u8) -> u8 { x +% 1u8 }",
    )
    .unwrap();
    fs::write(
        tmp.join("main.aun"),
        "pub fn entry(x: u8) -> u8 { helper::extra(x) }",
    )
    .unwrap();
    fs::write(
        tmp.join("aun.toml"),
        "entry = \"main.aun\"\nsources = [\"helper.aun\"]\n",
    )
    .unwrap();
    let arg = |name: &str| tmp.join(name).to_string_lossy().into_owned();
    // The importing file comes first, so keeping only one input would fail.
    let files = [arg("main.aun"), arg("helper.aun")];
    assert_eq!(cmd_inspect(&files), ExitCode::SUCCESS);
    assert_eq!(cmd_inspect(&[arg("aun.toml")]), ExitCode::SUCCESS);
    assert_ne!(cmd_inspect(&[]), ExitCode::SUCCESS);
    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn cli_build_overlay_asm_and_full_manifest_json() {
    let tmp = env::temp_dir().join(format!("aun_cli_ovl_manifest_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).unwrap();

    fs::write(
        tmp.join("ingame.s"),
        r#"
            .area _CODE
        ext_ingame_step:
            add a, #3
            ret
        "#,
    )
    .unwrap();
    fs::write(
        tmp.join("app.aun"),
        r#"
            target pc88sr : z80 {
                space MainRam   @ 0x0100..0xBFFF;
                stack MainStack @ 0xBE00..0xBFFF;
                bank_group HighWindow @ 0xC000..0xFFFF {
                    bank HighMainRam @ 0xC000..0xEFFF;
                    default HighMainRam;
                }
                on_swap(ops: &const [LoadOp]) => app_swap(ops);
            }

            fn app_swap(_ops: &const [LoadOp]) {}

            extern "asm" {
                fn ext_ingame_step(v: u8 in A) -> u8 in A clobbers(A, F);
            }

            machine App {
                state Title { cursor: u8 };
                #[swap_boundary]
                state InGame {
                    #[space(HighMainRam)]
                    static mut BUF: [u8; 8];
                    #[swap_boundary]
                    state Stage1 { wave: u8 };
                    initial Stage1;
                }
                transitions {
                    Title -> InGame;
                }
                on InGame::Stage1 {
                    fn run(&mut self) -> u8 {
                        BUF[0] = self.wave;
                        ext_ingame_step(self.wave)
                    }
                }
            }

            pub fn main() -> u8 {
                let mut app: App = App::new();
                app.transit(InGame::Stage1 { wave: 4u8 });
                app.run()
            }
        "#,
    )
    .unwrap();
    fs::write(
        tmp.join("aun.toml"),
        r#"
entry = "app.aun"
code_origin = 0x0100
ram_base = 0x8000

[overlay_asm]
"App::InGame" = "ingame.s"
"#,
    )
    .unwrap();

    let out_toml = tmp.join("out_toml");
    let args_toml: Vec<String> = [
        tmp.join("aun.toml").to_str().unwrap(),
        "-o",
        out_toml.to_str().unwrap(),
    ]
    .into_iter()
    .map(String::from)
    .collect();
    assert_eq!(cmd_build(&args_toml), ExitCode::SUCCESS);
    assert!(out_toml.join("ovl_ingame.bin").is_file());
    assert!(out_toml.join("ovl_ingame__stage1.bin").is_file());
    let manifest = fs::read_to_string(out_toml.join("app.manifest.json")).unwrap();
    assert!(manifest.contains("\"spaces\": ["), "{manifest}");
    assert!(manifest.contains("\"name\": \"HighMainRam\""), "{manifest}");
    assert!(manifest.contains("\"blobs\": ["), "{manifest}");
    assert!(
        manifest.contains("\"file\": \"ovl_ingame.bin\""),
        "{manifest}"
    );
    assert!(
        manifest.contains("\"asm_files\": [\"ingame.s\"]"),
        "{manifest}"
    );
    assert!(
        manifest.contains("\"file\": \"ovl_ingame__stage1.bin\""),
        "{manifest}"
    );
    assert!(manifest.contains("\"states\": ["), "{manifest}");
    assert!(manifest.contains("\"state_buffers\": ["), "{manifest}");
    assert!(
        manifest.contains("\"owner_state\": \"App::InGame\""),
        "{manifest}"
    );

    // Also test `--asm StatePath=file.s` directly
    let out_cli = tmp.join("out_cli");
    let args_cli: Vec<String> = [
        tmp.join("app.aun").to_str().unwrap(),
        "--asm",
        &format!("App::InGame={}", tmp.join("ingame.s").display()),
        "--ram-base",
        "0x8000",
        "-o",
        out_cli.to_str().unwrap(),
    ]
    .into_iter()
    .map(String::from)
    .collect();
    assert_eq!(cmd_build(&args_cli), ExitCode::SUCCESS);
    assert!(out_cli.join("ovl_ingame.bin").is_file());
    assert!(out_cli.join("ovl_ingame__stage1.bin").is_file());

    // Verify Issue #54: aun.toml `ram_base = "auto"` + `sector_size = 256` packs RAM right below stack
    // and reports `aligned_size` / `aligned_end` in manifest.json.
    fs::write(
        tmp.join("aun_auto.toml"),
        r#"
entry = "app.aun"
code_origin = 0x0100
ram_base = "auto"
sector_size = 256

[overlay_asm]
"App::InGame" = "ingame.s"
"#,
    )
    .unwrap();
    let out_auto = tmp.join("out_auto");
    let args_auto: Vec<String> = [
        tmp.join("aun_auto.toml").to_str().unwrap(),
        "-o",
        out_auto.to_str().unwrap(),
    ]
    .into_iter()
    .map(String::from)
    .collect();
    assert_eq!(cmd_build(&args_auto), ExitCode::SUCCESS);
    let manifest_auto = fs::read_to_string(out_auto.join("app.manifest.json")).unwrap();
    assert!(
        manifest_auto.contains("\"end\": \"0xBE00\""),
        "auto ram_base should pack RAM flush below stack 0xBE00:\n{manifest_auto}"
    );
    assert!(
        manifest_auto.contains("\"aligned_size\": 256"),
        "manifest should report 256B-aligned overlay size:\n{manifest_auto}"
    );

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn cli_test_multi_file_aun_toml_test_sources_and_strict_externs() {
    let tmp = env::temp_dir().join(format!("aun_cli_test_multi_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).unwrap();

    fs::write(
        tmp.join("physics.aun"),
        r#"
            pub static mut _g_val: u8 = 10u8;
            pub fn accel(x: u8) -> u8 { x +% 2u8 }
        "#,
    )
    .unwrap();
    fs::write(
        tmp.join("stage1.aun"),
        r#"
            extern "asm" {
                static mut _g_val: u8;
                fn _accel(x: u8 in a) -> u8 in a;
                fn _sfx(id: u8 in a);
            }

            pub fn step(x: u8) -> u8 {
                _sfx(1u8);
                _g_val = _g_val +% _accel(x);
                _g_val
            }
        "#,
    )
    .unwrap();
    fs::write(
        tmp.join("harness.aun"),
        r#"
            #[cfg(test)]
            #[mock("_sfx")]
            fn mock_sfx(_id: u8) {}

            #[cfg(test)]
            #[test]
            fn test_multi_unit_step() {
                assert!(stage1::step(3u8) == 15u8);
                assert!(physics::_g_val == 15u8);
            }
        "#,
    )
    .unwrap();
    fs::write(
        tmp.join("harness_unmocked.aun"),
        r#"
            #[cfg(test)]
            #[test]
            fn test_without_sfx_mock() {
                assert!(stage1::step(3u8) == 15u8);
            }
        "#,
    )
    .unwrap();

    // 1. Direct multi-file `aun test` with `--strict-externs`
    assert_eq!(
        cmd_test(&[
            "--strict-externs".into(),
            tmp.join("harness.aun").to_string_lossy().into_owned(),
            tmp.join("physics.aun").to_string_lossy().into_owned(),
            tmp.join("stage1.aun").to_string_lossy().into_owned(),
        ]),
        ExitCode::SUCCESS
    );

    // 2. `--strict-externs` fails when `_sfx` is unmocked, while non-strict passes
    assert_eq!(
        cmd_test(&[
            "--strict-externs".into(),
            tmp.join("harness_unmocked.aun")
                .to_string_lossy()
                .into_owned(),
            tmp.join("physics.aun").to_string_lossy().into_owned(),
            tmp.join("stage1.aun").to_string_lossy().into_owned(),
        ]),
        ExitCode::FAILURE
    );
    assert_eq!(
        cmd_test(&[
            tmp.join("harness_unmocked.aun")
                .to_string_lossy()
                .into_owned(),
            tmp.join("physics.aun").to_string_lossy().into_owned(),
            tmp.join("stage1.aun").to_string_lossy().into_owned(),
        ]),
        ExitCode::SUCCESS
    );

    // 3. `aun.toml` with `test_sources = [...]`
    let toml_root = tmp.join("aun_root.toml");
    fs::write(
        &toml_root,
        r#"
entry = "stage1.aun"
sources = ["physics.aun"]
test_sources = ["harness.aun"]
"#,
    )
    .unwrap();
    assert_eq!(
        cmd_test(&[
            "--strict-externs".into(),
            toml_root.to_string_lossy().into_owned(),
        ]),
        ExitCode::SUCCESS
    );

    // 4. `aun.toml` with `[test]` section `sources = [...]`, and `aun build` ignores `[test]`
    let toml_section = tmp.join("aun_section.toml");
    fs::write(
        &toml_section,
        r#"
entry = "stage1.aun"
sources = ["physics.aun"]

[test]
sources = ["harness.aun"]
"#,
    )
    .unwrap();
    assert_eq!(
        cmd_test(&[
            "--strict-externs".into(),
            toml_section.to_string_lossy().into_owned(),
        ]),
        ExitCode::SUCCESS
    );
    // Verify `aun build` strips `#[cfg(test)]` and ignores `[test].sources`
    let sdas_out = tmp.join("out_sdas");
    assert_eq!(
        cmd_build(&[
            "--format".into(),
            "sdasz80".into(),
            toml_section.to_string_lossy().into_owned(),
            "-o".into(),
            sdas_out.to_string_lossy().into_owned(),
        ]),
        ExitCode::SUCCESS
    );
    let asm_txt = fs::read_to_string(sdas_out.join("stage1.s")).unwrap();
    assert!(!asm_txt.contains("mock_sfx"));
    assert!(!asm_txt.contains("test_multi_unit_step"));

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn examples_and_bench_suite_build_and_test_cleanly() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..");
    let tmp = env::temp_dir().join(format!("aun_cli_examples_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).unwrap();

    let run_host_tests = |path: &Path| {
        let p_str = path.to_string_lossy().into_owned();
        let (_, prog) = compile_file(&p_str)
            .unwrap_or_else(|_| panic!("failed to compile `{}`", path.display()));
        let mut interp = Interpreter::new();
        let results = interp.run_tests(&prog);
        assert!(
            !results.is_empty(),
            "expected #[test] cases in `{}`",
            path.display()
        );
        for (name, outcome) in results {
            assert!(
                matches!(outcome, TestOutcome::Passed),
                "host test `{name}` failed in `{}`: {outcome:?}",
                path.display()
            );
        }
    };

    // 1. examples/pc88_pinball_mvp.aun: host tests + Z80 bin build
    let pinball = root.join("examples/pc88_pinball_mvp.aun");
    run_host_tests(&pinball);
    let pinball_out = tmp.join("pinball");
    assert_eq!(
        cmd_build(&[
            pinball.to_string_lossy().into_owned(),
            "-o".into(),
            pinball_out.to_string_lossy().into_owned(),
        ]),
        ExitCode::SUCCESS
    );
    assert!(pinball_out.join("pc88_pinball_mvp.bin").is_file());

    // 2. examples/hsm_overlay_app/: host tests + TOML overlay build
    let hsm_dir = root.join("examples/hsm_overlay_app");
    run_host_tests(&hsm_dir.join("src/main.aun"));
    let hsm_out = tmp.join("hsm");
    assert_eq!(
        cmd_build(&[
            hsm_dir.join("aun.toml").to_string_lossy().into_owned(),
            "-o".into(),
            hsm_out.to_string_lossy().into_owned(),
        ]),
        ExitCode::SUCCESS
    );
    assert!(hsm_out.join("main.bin").is_file());
    assert!(hsm_out.join("ovl_ingame.bin").is_file());
    assert!(hsm_out.join("ovl_ingame__stage1.bin").is_file());
    assert!(hsm_out.join("ovl_ingame__stage2.bin").is_file());
    let hsm_manifest = fs::read_to_string(hsm_out.join("main.manifest.json")).unwrap();
    assert!(hsm_manifest.contains("\"blobs\": ["), "{hsm_manifest}");
    assert!(
        hsm_manifest.contains("\"state_buffers\": ["),
        "{hsm_manifest}"
    );

    // 3. bench/suite/entity_pool.aun: host tests + sdasz80 build
    let entity_pool = root.join("bench/suite/entity_pool.aun");
    run_host_tests(&entity_pool);
    for name in ["entity_pool.aun", "game_tally.aun", "sfx_dispatch.aun"] {
        let p = root.join("bench/suite").join(name);
        let out_dir = tmp.join(name);
        assert_eq!(
            cmd_build(&[
                "--release".into(),
                "--format".into(),
                "sdasz80".into(),
                p.to_string_lossy().into_owned(),
                "-o".into(),
                out_dir.to_string_lossy().into_owned(),
            ]),
            ExitCode::SUCCESS,
            "failed sdasz80 build for {name}"
        );
    }

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn cli_build_include_dirs_crt0_startup_and_bndry256_bin() {
    let tmp = env::temp_dir().join(format!("aun_cli_crt0_inc_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    let inc1 = tmp.join("inc_common");
    let inc2 = tmp.join("inc_hw");
    fs::create_dir_all(&inc1).unwrap();
    fs::create_dir_all(&inc2).unwrap();

    fs::write(inc1.join("consts.inc"), "VEC_PAGE .equ 0x0200\n").unwrap();
    fs::write(inc2.join("ports.inc"), "PORT_IRQ .equ 0xE4\n").unwrap();

    fs::write(
        tmp.join("crt0.s"),
        r#"
            .include "consts.inc"
            .include "ports.inc"
            .area _HEADER (ABS)
            .org 0x0100
        _crt0_entry::
            di
            ld sp, #0xF000
            ld hl, #s__DATA
            ld bc, #l__DATA
            ld a, #0x02
            ld i, a
            im 2
            call main
            halt
            .org VEC_PAGE
        _im2_vectors::
            .ds 258
        "#,
    )
    .unwrap();

    fs::write(
        tmp.join("lut256.s"),
        r#"
            .area _CODE
            .bndry 256
            .globl _lut256
        _lut256::
            .db 0x11, 0x22, 0x33, 0x44
        "#,
    )
    .unwrap();

    fs::write(
        tmp.join("main.aun"),
        r#"
            static mut COUNTER: u8 = 0u8;
            extern "asm" {
                static _lut256: [u8; 4];
            }
            pub fn main() -> u8 {
                COUNTER = COUNTER +% _lut256[1];
                COUNTER
            }
        "#,
    )
    .unwrap();

    fs::write(
        tmp.join("aun.toml"),
        r#"
entry = "main.aun"
crt0 = "crt0.s"
asm_sources = ["lut256.s"]
asm_include_dirs = ["inc_common", "inc_hw"]
code_origin = 0x0100
ram_base = 0xC000
"#,
    )
    .unwrap();

    // 1. Build via aun.toml (`crt0` + `asm_include_dirs` + `.bndry 256`)
    let out_toml = tmp.join("out_toml");
    let args_toml: Vec<String> = [
        "--release",
        "--format",
        "bin",
        tmp.join("aun.toml").to_str().unwrap(),
        "-o",
        out_toml.to_str().unwrap(),
    ]
    .into_iter()
    .map(String::from)
    .collect();
    assert_eq!(cmd_build(&args_toml), ExitCode::SUCCESS);
    let bin = fs::read(out_toml.join("main.bin")).unwrap();
    let sym = fs::read_to_string(out_toml.join("main.sym")).unwrap();
    let parse_sym = |name: &str| -> u16 {
        let line = sym
            .lines()
            .find(|l| l.split_whitespace().nth(1) == Some(name))
            .unwrap_or_else(|| panic!("missing symbol `{name}` in:\n{sym}"));
        let hex = line
            .split_whitespace()
            .next()
            .unwrap()
            .trim_start_matches("0x");
        u16::from_str_radix(hex, 16).unwrap()
    };
    let entry_addr = parse_sym("_crt0_entry");
    let vec_addr = parse_sym("_im2_vectors");
    let main_addr = parse_sym("main");
    let lut_addr = parse_sym("_lut256");
    let s_data = parse_sym("s__DATA");
    let l_data = parse_sym("l__DATA");
    assert_eq!(entry_addr, 0x0100);
    assert_eq!(vec_addr, 0x0200);
    assert!(
        main_addr >= 0x0302,
        "main must follow crt0 (got 0x{main_addr:04X})"
    );
    assert_eq!(
        lut_addr & 0x00FF,
        0,
        "_lut256 must be 256-byte aligned (0x{lut_addr:04X})"
    );
    assert_eq!(s_data, 0xC000);
    assert!(l_data >= 1);
    // First instruction at 0x0100 is `di` (0xF3)
    assert_eq!(bin[0], 0xF3);
    let lut_off = (lut_addr - 0x0100) as usize;
    assert_eq!(&bin[lut_off..lut_off + 4], &[0x11, 0x22, 0x33, 0x44]);

    // 2. Build via direct CLI flags (`-I <dir>`, `-I=<dir>`, `--startup-asm`)
    let out_cli = tmp.join("out_cli");
    let args_cli: Vec<String> = [
        "--release",
        "-I",
        inc1.to_str().unwrap(),
        &format!("-I={}", inc2.display()),
        "--startup-asm",
        tmp.join("crt0.s").to_str().unwrap(),
        "--asm",
        tmp.join("lut256.s").to_str().unwrap(),
        tmp.join("main.aun").to_str().unwrap(),
        "-o",
        out_cli.to_str().unwrap(),
    ]
    .into_iter()
    .map(String::from)
    .collect();
    assert_eq!(cmd_build(&args_cli), ExitCode::SUCCESS);
    assert_eq!(fs::read(out_cli.join("main.bin")).unwrap(), bin);

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn cli_build_symbol_prefix_export_name_and_toml_config() {
    let tmp = env::temp_dir().join(format!("aun_cli_sym_prefix_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).unwrap();
    fs::write(
        tmp.join("aun.toml"),
        r#"
entry = "main.aun"
crt0 = "crt0.s"
symbol_prefix = "_"
"#,
    )
    .unwrap();
    fs::write(
        tmp.join("crt0.s"),
        r#"
.area _CODE
_crt0_entry::
ld hl, #s__INITIALIZER
ld de, #s__INITIALIZED
ld bc, #l__INITIALIZER
ld a, b
or c
jr z, _skip_init
ldir
_skip_init:
call _main
call _stage1_on_target_hit
ret
"#,
    )
    .unwrap();
    fs::write(
        tmp.join("main.aun"),
        r#"
#[export("_custom_counter")]
pub static mut COUNTER: u16 = 0x1234u16;

pub static mut UNPREFIXED_OK: u8 = 0x5Au8;

#[export("_stage1_on_target_hit")]
pub fn hit_handler() -> u16 {
COUNTER
}

pub fn main() {
COUNTER = COUNTER + (UNPREFIXED_OK as u16);
}
"#,
    )
    .unwrap();

    let out_toml = tmp.join("out_toml");
    let args_toml: Vec<String> = [
        "--format",
        "bin",
        tmp.join("aun.toml").to_str().unwrap(),
        "-o",
        out_toml.to_str().unwrap(),
    ]
    .into_iter()
    .map(String::from)
    .collect();
    assert_eq!(cmd_build(&args_toml), ExitCode::SUCCESS);
    let sym_toml = fs::read_to_string(out_toml.join("main.sym")).unwrap();
    let has_sym = |sym: &str, name: &str| {
        sym.lines()
            .any(|l| l.split_whitespace().nth(1) == Some(name))
    };
    assert!(has_sym(&sym_toml, "_main"), "missing _main in:\n{sym_toml}");
    assert!(has_sym(&sym_toml, "main"), "missing main in:\n{sym_toml}");
    assert!(
        has_sym(&sym_toml, "_stage1_on_target_hit"),
        "missing _stage1_on_target_hit in:\n{sym_toml}"
    );
    assert!(
        has_sym(&sym_toml, "_custom_counter"),
        "missing _custom_counter in:\n{sym_toml}"
    );
    assert!(
        has_sym(&sym_toml, "_UNPREFIXED_OK"),
        "missing _UNPREFIXED_OK in:\n{sym_toml}"
    );

    // CLI `--symbol-prefix` flag overrides aun.toml
    let out_cli = tmp.join("out_cli");
    fs::write(
        tmp.join("crt0_sym.s"),
        r#"
.area _CODE
_crt0_entry::
call __aun_startup_init
call sym_main
ret
"#,
    )
    .unwrap();
    let args_cli: Vec<String> = [
        "--format",
        "bin",
        "--startup-asm",
        tmp.join("crt0_sym.s").to_str().unwrap(),
        "--symbol-prefix",
        "sym_",
        tmp.join("main.aun").to_str().unwrap(),
        "-o",
        out_cli.to_str().unwrap(),
    ]
    .into_iter()
    .map(String::from)
    .collect();
    assert_eq!(cmd_build(&args_cli), ExitCode::SUCCESS);
    let sym_cli = fs::read_to_string(out_cli.join("main.sym")).unwrap();
    assert!(
        has_sym(&sym_cli, "sym_main"),
        "missing sym_main in:\n{sym_cli}"
    );
    assert!(
        has_sym(&sym_cli, "sym_UNPREFIXED_OK"),
        "missing sym_UNPREFIXED_OK in:\n{sym_cli}"
    );
    assert!(
        has_sym(&sym_cli, "_stage1_on_target_hit"),
        "missing _stage1_on_target_hit in:\n{sym_cli}"
    );
    assert!(
        has_sym(&sym_cli, "_custom_counter"),
        "missing _custom_counter in:\n{sym_cli}"
    );

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn cli_build_emits_layout_inc_for_export_asm_layout() {
    let tmp = env::temp_dir().join(format!("aun_cli_layout_inc_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).unwrap();
    let src_path = tmp.join("game.aun");
    fs::write(
        &src_path,
        r#"
target pc88sr : z80 {
space MainRam @ 0x0100..0xEBFF;
space HighMainRam @ 0xED00..0xF0FF;
stack MainStack @ 0xEA00..0xEBFF;
}

struct Stage2State {
boss_hp: u8,
timer: u16,
flags: u8,
}

machine Game {
initial Stage1;
state Stage1 { dummy: u8 }
state Stage2 {
    #[zero_on_enter]
    #[export_asm_layout]
    #[space(HighMainRam)]
    static mut S2_STATE: Stage2State;
}
transitions {
    Stage1 -> Stage2;
    Stage2 -> Stage1;
}
on Stage2 {
    fn bump(&mut self) -> u8 {
        S2_STATE.boss_hp = S2_STATE.boss_hp +% 1u8;
        S2_STATE.boss_hp
    }
}
}

static mut G: Game = Game::new();

pub fn main() -> u8 {
G.transit(Stage2 {});
G.bump()
}
"#,
    )
    .unwrap();

    let out_bin = tmp.join("out_bin");
    let args_bin: Vec<String> = [
        "--release",
        src_path.to_str().unwrap(),
        "-o",
        out_bin.to_str().unwrap(),
    ]
    .into_iter()
    .map(String::from)
    .collect();
    assert_eq!(cmd_build(&args_bin), ExitCode::SUCCESS);
    let inc_bin = fs::read_to_string(out_bin.join("game.layout.inc"))
        .expect("game.layout.inc should be emitted for bin build");
    assert!(inc_bin.contains("S2_STATE = 0xED00"), "{inc_bin}");
    assert!(inc_bin.contains("S2_STATE_SIZE = 0x0004"), "{inc_bin}");
    assert!(inc_bin.contains("STAGE2STATE_SIZE = 0x0004"), "{inc_bin}");
    assert!(
        inc_bin.contains("STAGE2STATE_OFF_BOSS_HP = 0x0000"),
        "{inc_bin}"
    );
    assert!(
        inc_bin.contains("STAGE2STATE_OFF_TIMER = 0x0001"),
        "{inc_bin}"
    );
    assert!(
        inc_bin.contains("STAGE2STATE_OFF_FLAGS = 0x0003"),
        "{inc_bin}"
    );

    let out_sdas = tmp.join("out_sdas");
    let args_sdas: Vec<String> = [
        "--release",
        "--format",
        "sdasz80",
        src_path.to_str().unwrap(),
        "-o",
        out_sdas.to_str().unwrap(),
    ]
    .into_iter()
    .map(String::from)
    .collect();
    assert_eq!(cmd_build(&args_sdas), ExitCode::SUCCESS);
    let sdas_s = fs::read_to_string(out_sdas.join("game.s")).unwrap();
    let inc_sdas = fs::read_to_string(out_sdas.join("game.layout.inc")).unwrap();
    assert!(sdas_s.contains("S2_STATE = 0xED00"), "{sdas_s}");
    assert!(
        sdas_s.contains("STAGE2STATE_OFF_TIMER = 0x0001"),
        "{sdas_s}"
    );
    assert!(inc_sdas.contains("S2_STATE = 0xED00"), "{inc_sdas}");
    assert!(
        inc_sdas.contains("STAGE2STATE_OFF_FLAGS = 0x0003"),
        "{inc_sdas}"
    );

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn cli_opt_goal_toml_validation_and_propagation() {
    let tmp = std::env::temp_dir().join(format!("aun_opt_goal_test_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).unwrap();

    let main_aun = tmp.join("main.aun");
    let cold_aun = tmp.join("cold.aun");
    let extra_aun = tmp.join("extra.aun");
    fs::write(
        &main_aun,
        "mod cold;\npub fn main() -> u8 { cold::menu() }\n",
    )
    .unwrap();
    fs::write(&cold_aun, "pub fn menu() -> u8 { 7u8 }\n").unwrap();
    fs::write(&extra_aun, "pub fn unused() -> u8 { 1u8 }\n").unwrap();

    let (_, base_prog) = compile_files(&[main_aun.to_string_lossy().into_owned()]).unwrap();
    let main_id = base_prog
        .functions
        .iter()
        .find(|f| f.name == "main")
        .unwrap()
        .id;
    let menu_id = base_prog
        .functions
        .iter()
        .find(|f| f.name.ends_with("menu"))
        .unwrap()
        .id;

    // 1. Default goal = speed, per-file size = ["cold.aun"]
    let mut p1 = base_prog.clone();
    let cfg1 = OptTomlConfig {
        goal: None,
        size: Some(vec![cold_aun.clone()]),
        speed: None,
    };
    assert_eq!(apply_opt_config(&mut p1, &cfg1, None).unwrap(), None);
    assert_eq!(p1.fn_opt_goal(main_id), aun_ir::OptGoal::Speed);
    assert_eq!(p1.fn_opt_goal(menu_id), aun_ir::OptGoal::Size);

    // 2. CLI --opt=size forces whole build and returns a warning when per-file list exists
    let mut p2 = base_prog.clone();
    let warn = apply_opt_config(&mut p2, &cfg1, Some(aun_ir::OptGoal::Size)).unwrap();
    assert!(
        warn.is_some(),
        "expected warning when --opt ignores per-file list"
    );
    assert_eq!(p2.fn_opt_goal(main_id), aun_ir::OptGoal::Size);
    assert_eq!(p2.fn_opt_goal(menu_id), aun_ir::OptGoal::Size);

    // 3. Mutually exclusive size + speed -> error
    let mut p3 = base_prog.clone();
    let cfg_both = OptTomlConfig {
        goal: Some(aun_ir::OptGoal::Speed),
        size: Some(vec![cold_aun.clone()]),
        speed: Some(vec![main_aun.clone()]),
    };
    assert!(apply_opt_config(&mut p3, &cfg_both, None).is_err());

    // 4. Redundant speed under goal = speed -> error; redundant size under goal = size -> error
    let mut p4 = base_prog.clone();
    assert!(
        apply_opt_config(
            &mut p4,
            &OptTomlConfig {
                goal: Some(aun_ir::OptGoal::Speed),
                size: None,
                speed: Some(vec![main_aun.clone()]),
            },
            None
        )
        .is_err()
    );
    assert!(
        apply_opt_config(
            &mut p4,
            &OptTomlConfig {
                goal: Some(aun_ir::OptGoal::Size),
                size: Some(vec![cold_aun.clone()]),
                speed: None,
            },
            None
        )
        .is_err()
    );

    // 5. Missing file or file not part of build -> error
    assert!(
        apply_opt_config(
            &mut p4,
            &OptTomlConfig {
                goal: None,
                size: Some(vec![tmp.join("nonexistent.aun")]),
                speed: None,
            },
            None
        )
        .is_err()
    );
    assert!(
        apply_opt_config(
            &mut p4,
            &OptTomlConfig {
                goal: None,
                size: Some(vec![extra_aun.clone()]),
                speed: None,
            },
            None
        )
        .is_err()
    );

    // 6. Full aun.toml [opt] + cmd_build end-to-end
    let toml_path = tmp.join("aun.toml");
    fs::write(
        &toml_path,
        "entry = \"main.aun\"\n[opt]\ngoal = \"speed\"\nsize = [\"cold.aun\"]\n",
    )
    .unwrap();
    let out_dir = tmp.join("out");
    let build_args: Vec<String> = [
        "--release",
        toml_path.to_str().unwrap(),
        "-o",
        out_dir.to_str().unwrap(),
    ]
    .into_iter()
    .map(String::from)
    .collect();
    assert_eq!(cmd_build(&build_args), ExitCode::SUCCESS);

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn cli_issue133_stack_contracts_external_asm_and_manifest_assumptions() {
    let tmp = std::env::temp_dir().join(format!(
        "aun_cli_issue133_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir_all(&tmp).unwrap();
    let main_aun = tmp.join("main.aun");
    let crt0_s = tmp.join("crt0.s");
    let hal_s = tmp.join("hal.s");
    let toml_path = tmp.join("aun.toml");

    fs::write(
        &crt0_s,
        "\
        .area _HEADER (ABS)\n\
        .org 0x0100\n\
        __start::\n\
            ld sp, #0xF000\n\
            call main\n\
            halt\n\
        ",
    )
    .unwrap();
    fs::write(
        &hal_s,
        "\
        .area _CODE\n\
        .globl _hal_put\n\
        _hal_put::\n\
            push bc\n\
            out (0x40), a\n\
            pop bc\n\
            ret\n\
        .globl _ct_trampoline\n\
        _ct_trampoline::\n\
            jp 0xC000\n\
        ",
    )
    .unwrap();
    fs::write(
        &main_aun,
        r#"
        target Demo : z80 {
            space MainRam @ 0x0100..0x7FFF;
            stack MainStack @ 0xEF80..0xEFFF;
        }
        extern "asm" {
            fn _hal_put(v: u8 in a) clobbers(af, bc);
            fn _ct_trampoline(v: u8 in a) clobbers(af);
        }
        pub fn main() {
            _hal_put(1u8);
            _ct_trampoline(2u8);
        }
        "#,
    )
    .unwrap();
    fs::write(
        &toml_path,
        "\
        entry = \"main.aun\"\n\
        startup_asm = \"crt0.s\"\n\
        asm_sources = [\"hal.s\"]\n\
        code_origin = 0x0100\n\
        ram_base = 0x8000\n\
        [stack.externs]\n\
        \"<startup:crt0.s>\" = 0\n\
        \"0xC000\" = 24\n\
        ",
    )
    .unwrap();

    let out_dir = tmp.join("out");
    let build_args: Vec<String> = [
        "--release",
        "--memory-report",
        toml_path.to_str().unwrap(),
        "-o",
        out_dir.to_str().unwrap(),
    ]
    .into_iter()
    .map(String::from)
    .collect();
    assert_eq!(cmd_build(&build_args), ExitCode::SUCCESS);

    let manifest = fs::read_to_string(out_dir.join("main.manifest.json")).unwrap();
    assert!(
        manifest.contains("\"stack_unknowns\": [\n  ],"),
        "expected zero stack_unknowns:\n{manifest}"
    );
    assert!(
        manifest.contains("\"0xC000\"") && manifest.contains("\"<startup:crt0.s>\""),
        "expected stack_assumptions in manifest:\n{manifest}"
    );
    assert!(
        !manifest.contains("\"max_stack_bytes\": null"),
        "expected proven max_stack_bytes:\n{manifest}"
    );

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn cli_issue171_entry_fn_in_toml_pins_code_origin_and_rejects_missing() {
    let tmp = std::env::temp_dir().join(format!("aun_cli_issue171_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).unwrap();

    fs::write(
        tmp.join("scene.aun"),
        r#"
        #[inline(never)]
        fn helper_a(x: u8) -> u8 { x +% 1u8 }
        #[inline(never)]
        fn helper_b(x: u8) -> u8 { helper_a(x) +% 2u8 }
        pub fn clear_tally_run(x: u8) -> u8 { helper_b(x) }
        "#,
    )
    .unwrap();
    let toml_path = tmp.join("aun.toml");
    fs::write(
        &toml_path,
        "entry = \"scene.aun\"\nentry_fn = \"clear_tally_run\"\ncode_origin = 0xC000\nram_base = 0xD000\n",
    )
    .unwrap();
    let out_dir = tmp.join("out");
    let args: Vec<String> = [
        "--release",
        toml_path.to_str().unwrap(),
        "-o",
        out_dir.to_str().unwrap(),
    ]
    .into_iter()
    .map(String::from)
    .collect();
    assert_eq!(cmd_build(&args), ExitCode::SUCCESS);
    let sym_txt = fs::read_to_string(out_dir.join("scene.sym")).unwrap();
    assert!(
        sym_txt
            .lines()
            .any(|l| l.trim() == "0xC000 clear_tally_run"),
        "expected clear_tally_run pinned at 0xC000 in scene.sym:\n{sym_txt}"
    );

    // Missing entry_fn must fail the build.
    let bad_toml = tmp.join("bad.toml");
    fs::write(
        &bad_toml,
        "entry = \"scene.aun\"\nentry_fn = \"does_not_exist\"\ncode_origin = 0xC000\n",
    )
    .unwrap();
    let bad_args: Vec<String> = [
        "--release",
        bad_toml.to_str().unwrap(),
        "-o",
        out_dir.to_str().unwrap(),
    ]
    .into_iter()
    .map(String::from)
    .collect();
    assert_eq!(cmd_build(&bad_args), ExitCode::FAILURE);

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn cli_issue828_startup_none_in_toml_omits_aun_start_and_pins_entry() {
    let tmp = std::env::temp_dir().join(format!("aun_cli_issue828_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).unwrap();

    fs::write(
        tmp.join("ipl.aun"),
        r#"
        volatile static mut OUT_REG: u8 @ 0xD000;
        #[entry]
        pub fn boot_main() -> u8 {
            OUT_REG = 0x42u8;
            0x42u8
        }
        "#,
    )
    .unwrap();
    let toml_path = tmp.join("aun.toml");
    fs::write(
        &toml_path,
        "entry = \"ipl.aun\"\nstartup = \"none\"\ncode_origin = 0xC000\nram_base = 0xD000\n",
    )
    .unwrap();
    let out_dir = tmp.join("out");
    let args: Vec<String> = [
        "--release",
        toml_path.to_str().unwrap(),
        "-o",
        out_dir.to_str().unwrap(),
    ]
    .into_iter()
    .map(String::from)
    .collect();
    assert_eq!(cmd_build(&args), ExitCode::SUCCESS);
    let sym_txt = fs::read_to_string(out_dir.join("ipl.sym")).unwrap();
    assert!(
        sym_txt.lines().any(|l| l.trim() == "0xC000 boot_main"),
        "expected boot_main pinned at 0xC000:\n{sym_txt}"
    );
    assert!(
        !sym_txt.contains("__aun_start") && !sym_txt.contains("__aun_startup_init"),
        "startup = \"none\" must omit __aun_start / __aun_startup_init:\n{sym_txt}"
    );

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn cli_issue532_fn_ptr_stack_verified_against_linked_s() {
    let tmp = std::env::temp_dir().join(format!("aun_cli_issue532_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).unwrap();

    let ext_path = tmp.join("ext.s");
    fs::write(
        &ext_path,
        "\
        .module ext
        .area _CODE
        .globl _ext_tick, _ext_tick2
_ext_tick::
        push    af
        push    bc
        push    de
        pop     de
        pop     bc
        pop     af
        ret
_ext_tick2::
        push    bc
        pop     bc
        ret
",
    )
    .unwrap();

    let mk_aun = |limit: u16| {
        format!(
            r#"
static mut OUT: u8 = 0u8;
static mut FLAG: u8 = 0u8;

#[stack({limit})]
pub type TickFn = extern "asm" fn(v: u8 in A) clobbers(A, F);

extern "asm" {{
    fn _ext_tick(v: u8 in A) clobbers(A, F);
    fn _ext_tick2(v: u8 in A) clobbers(A, F);
}}

static mut CB: TickFn;

#[export("_main")]
pub fn main() {{
    if FLAG != 0u8 {{
        CB = _ext_tick;
    }} else {{
        CB = _ext_tick2;
    }}
    CB(3u8);
    OUT = 1u8;
}}
"#
        )
    };

    let bad_aun = tmp.join("bad.aun");
    fs::write(&bad_aun, mk_aun(4)).unwrap();
    let out_dir = tmp.join("out");
    let bad_args: Vec<String> = [
        bad_aun.to_str().unwrap(),
        ext_path.to_str().unwrap(),
        "-o",
        out_dir.to_str().unwrap(),
    ]
    .into_iter()
    .map(String::from)
    .collect();
    assert_eq!(cmd_build(&bad_args), ExitCode::FAILURE);

    let ok_aun = tmp.join("ok.aun");
    fs::write(&ok_aun, mk_aun(6)).unwrap();
    let ok_args: Vec<String> = [
        ok_aun.to_str().unwrap(),
        ext_path.to_str().unwrap(),
        "-o",
        out_dir.to_str().unwrap(),
    ]
    .into_iter()
    .map(String::from)
    .collect();
    assert_eq!(cmd_build(&ok_args), ExitCode::SUCCESS);
    let manifest = fs::read_to_string(out_dir.join("ok.manifest.json")).unwrap();
    assert!(
        manifest.contains("\"stack_assumptions\": [\n  ],"),
        "expected zero stack assumptions in manifest:\n{manifest}"
    );
    assert!(
        manifest.contains("\"sym\": \"_ext_tick\", \"limit\": 6")
            && manifest.contains("\"sym\": \"_ext_tick2\", \"limit\": 6"),
        "expected verified .s targets in manifest:\n{manifest}"
    );
    assert!(
        !manifest.contains("\"max_stack_bytes\": null"),
        "expected proven max_stack_bytes in manifest:\n{manifest}"
    );

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn level1_build_disk_cache_hit_invalidation_bisect_and_clean() {
    use crate::cmd::cache::cmd_cache;

    let tmp = std::env::temp_dir().join(format!(
        "aun_cli_l1_cache_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let cache_dir = tmp.join("cache");
    let out1 = tmp.join("out1");
    let out2 = tmp.join("out2");
    let out3 = tmp.join("out3");
    let out4 = tmp.join("out4");
    let out_nocache = tmp.join("out_nocache");
    fs::create_dir_all(&tmp).unwrap();

    let src_path = tmp.join("game.aun");
    let src_v1 = "pub fn main() -> u8 {\n    let mut a: u8 = 10;\n    a = a +| 5;\n    a\n}\n";
    let src_v2 = "pub fn main() -> u8 {\n    let mut a: u8 = 20;\n    a = a +| 7;\n    a\n}\n";
    fs::write(&src_path, src_v1).unwrap();

    let run = |out: &Path, extra: &[&str]| {
        let mut args: Vec<String> = vec![
            src_path.to_str().unwrap().to_string(),
            "-o".to_string(),
            out.to_str().unwrap().to_string(),
            "--cache-dir".to_string(),
            cache_dir.to_str().unwrap().to_string(),
        ];
        args.extend(extra.iter().map(|s| (*s).to_string()));
        cmd_build(&args)
    };

    // 1. Cold build (miss -> store)
    assert_eq!(run(&out1, &[]), ExitCode::SUCCESS);
    let stats1 = aun_ir::disk_cache::cache_stats(&cache_dir);
    assert_eq!(stats1.build_entries, 1);
    let bin1 = fs::read(out1.join("game.bin")).unwrap();
    let sym1 = fs::read(out1.join("game.sym")).unwrap();

    // 2. Warm rebuild to a fresh out_dir (HIT, bit-identical)
    assert_eq!(run(&out2, &[]), ExitCode::SUCCESS);
    let stats2 = aun_ir::disk_cache::cache_stats(&cache_dir);
    assert_eq!(stats2.build_entries, 1);
    assert_eq!(fs::read(out2.join("game.bin")).unwrap(), bin1);
    assert_eq!(fs::read(out2.join("game.sym")).unwrap(), sym1);

    // 3. Edit source -> miss -> second cache entry stored, different binary
    fs::write(&src_path, src_v2).unwrap();
    assert_eq!(run(&out3, &[]), ExitCode::SUCCESS);
    let stats3 = aun_ir::disk_cache::cache_stats(&cache_dir);
    assert_eq!(stats3.build_entries, 2);
    let bin3 = fs::read(out3.join("game.bin")).unwrap();
    assert_ne!(bin3, bin1);

    // 4. Git-bisect round-trip back to v1 -> HIT without creating a 3rd entry
    fs::write(&src_path, src_v1).unwrap();
    assert_eq!(run(&out4, &[]), ExitCode::SUCCESS);
    let stats4 = aun_ir::disk_cache::cache_stats(&cache_dir);
    assert_eq!(stats4.build_entries, 2);
    assert_eq!(fs::read(out4.join("game.bin")).unwrap(), bin1);

    // 5. `--no-cache` bypasses cache without touching entry count
    assert_eq!(run(&out_nocache, &["--no-cache"]), ExitCode::SUCCESS);
    assert_eq!(fs::read(out_nocache.join("game.bin")).unwrap(), bin1);
    assert_eq!(aun_ir::disk_cache::cache_stats(&cache_dir).build_entries, 2);

    // 6. `aun cache status` and `aun cache clean`
    let status_args = vec![
        "status".to_string(),
        "--cache-dir".to_string(),
        cache_dir.to_str().unwrap().to_string(),
    ];
    assert_eq!(cmd_cache(&status_args), ExitCode::SUCCESS);

    let clean_args = vec![
        "clean".to_string(),
        "--cache-dir".to_string(),
        cache_dir.to_str().unwrap().to_string(),
    ];
    assert_eq!(cmd_cache(&clean_args), ExitCode::SUCCESS);
    assert_eq!(aun_ir::disk_cache::cache_stats(&cache_dir).build_entries, 0);

    // 7. `--cluster-opt=on` and `--cluster-opt=off` must produce distinct Level 1 cache keys
    let out_cl_on = tmp.join("out_cl_on");
    let out_cl_off = tmp.join("out_cl_off");
    assert_eq!(run(&out_cl_on, &["--cluster-opt=on"]), ExitCode::SUCCESS);
    assert_eq!(aun_ir::disk_cache::cache_stats(&cache_dir).build_entries, 1);
    assert_eq!(run(&out_cl_off, &["--cluster-opt=off"]), ExitCode::SUCCESS);
    assert_eq!(aun_ir::disk_cache::cache_stats(&cache_dir).build_entries, 2);

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn cli_target_backend_dispatch_and_unsupported_flag_errors() {
    let tmp = std::env::temp_dir().join(format!(
        "aun_cli_target_flags_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir_all(&tmp).unwrap();

    let z80_src = tmp.join("z80_app.aun");
    fs::write(&z80_src, "pub fn main() -> u8 { 7u8 }\n").unwrap();

    let arm_src = tmp.join("arm_app.aun");
    fs::write(
        &arm_src,
        r#"
target pico2 : arm(cortex_m33) {
    space Flash @ 0x10000000..0x100FFFFF;
    space Sram  @ 0x20000000..0x2003FFFF;
    stack MainStack @ 0x2003F000..0x2003FFFF;
}
pub fn main() -> u32 { 42u32 }
"#,
    )
    .unwrap();

    let wasm_src = tmp.join("wasm_app.aun");
    fs::write(
        &wasm_src,
        r#"
target web : wasm32 {
    space Ram @ 0x0000..0xFFFF;
}
#[export]
pub fn add_one(x: u32) -> u32 { x +% 1u32 }
"#,
    )
    .unwrap();

    let pi_src = tmp.join("pi_app.aun");
    fs::write(
        &pi_src,
        r#"
target jie : pi32v2 {
    space Flash @ 0x1E000000..0x1E0FFFFF;
    space Sram  @ 0x00000000..0x0003FFFF;
}
pub fn add_two(x: u32) -> u32 { x +% 2u32 }
"#,
    )
    .unwrap();

    let x68k_src = tmp.join("x68k_app.aun");
    fs::write(
        &x68k_src,
        r#"
target x68000 : m68k {
    space Ram @ 0x000000..0x0FFFFF;
}
pub fn main() -> u16 { 0u16 }
"#,
    )
    .unwrap();

    let out_ok = tmp.join("out_ok");
    let out_bad = tmp.join("out_bad");

    // 1. Default format builds succeed across multiple non-Z80 targets via TargetBackend
    for (src, expected_file) in [
        (&arm_src, "arm_app.bin"),
        (&wasm_src, "wasm_app.wasm"),
        (&pi_src, "pi_app.s"),
    ] {
        let args: Vec<String> = [
            "--no-cache",
            src.to_str().unwrap(),
            "-o",
            out_ok.to_str().unwrap(),
        ]
        .into_iter()
        .map(String::from)
        .collect();
        assert_eq!(
            cmd_build(&args),
            ExitCode::SUCCESS,
            "default build failed for {}",
            src.display()
        );
        assert!(
            out_ok.join(expected_file).is_file(),
            "missing expected artifact `{expected_file}`"
        );
    }

    // 1b. Sharp X68000 / Human68k `--format x` emits a valid HU .x executable.
    assert_eq!(
        cmd_build(&[
            "--no-cache".into(),
            "--format".into(),
            "x".into(),
            x68k_src.to_str().unwrap().to_string(),
            "-o".into(),
            out_ok.to_str().unwrap().to_string(),
        ]),
        ExitCode::SUCCESS,
        "m68k --format x build failed"
    );
    let x_bytes = fs::read(out_ok.join("x68k_app.x")).expect("missing x68k_app.x");
    assert!(x_bytes.len() >= 64 && &x_bytes[0..2] == b"HU");

    // 2. Unsupported target-specific build flags must fail explicitly (no silent ignoring)
    let bad_cases: &[(&Path, &[&str])] = &[
        (&arm_src, &["--ram-base", "0xC000"]),
        (&arm_src, &["--code-origin", "0x1000"]),
        (&arm_src, &["--format", "sdasz80"]),
        (&arm_src, &["--asm", "nonexistent.s"]),
        (&arm_src, &["--sram-section", ".app_ram"]),
        (&arm_src, &["--memory-report"]),
        (&arm_src, &["--no-shadow-regs"]),
        (&arm_src, &["--vmir-only"]),
        (&z80_src, &["--context"]),
        (&z80_src, &["--sram-section", ".app_ram"]),
        (&z80_src, &["--format", "wasm"]),
        (&z80_src, &["--format", "x"]),
        (&z80_src, &["--format", "sdasz80", "--memory-report"]),
        (&wasm_src, &["--format", "bin"]),
        (&pi_src, &["--format", "darwin-s"]),
    ];
    for (src, flags) in bad_cases {
        let mut args: Vec<String> = vec!["--no-cache".into()];
        args.extend(flags.iter().map(|s| (*s).to_string()));
        args.push(src.to_str().unwrap().to_string());
        args.push("-o".into());
        args.push(out_bad.to_str().unwrap().to_string());
        assert_eq!(
            cmd_build(&args),
            ExitCode::FAILURE,
            "expected failure for {:?} on {}",
            flags,
            src.display()
        );
    }

    // 3. `aun inspect`: valid on ARM/Z80, `--tstates` rejected on ARM, accepted on Z80
    assert_eq!(
        cmd_inspect(&[arm_src.to_str().unwrap().to_string()]),
        ExitCode::SUCCESS
    );
    assert_eq!(
        cmd_inspect(&[
            "--tstates".into(),
            "main".into(),
            arm_src.to_str().unwrap().to_string(),
        ]),
        ExitCode::FAILURE
    );
    assert_eq!(
        cmd_inspect(&[
            "--tstates".into(),
            "main".into(),
            z80_src.to_str().unwrap().to_string(),
        ]),
        ExitCode::SUCCESS
    );

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn aun_toml_parses_no_shadow_regs_flag() {
    let tmp = std::env::temp_dir().join(format!("aun_cli_no_shadow_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).unwrap();

    let toml_path = tmp.join("aun.toml");
    fs::write(&toml_path, "entry = \"main.aun\"\nno_shadow_regs = true\n").unwrap();
    let mut sources = Vec::new();
    let mut asms = Vec::new();
    let mut inc = Vec::new();
    let mut origin = None;
    let mut ram = None;
    let mut align = None;
    let mut reserve = None;
    let mut prefix = None;
    let mut entry_fn = None;
    let mut no_startup = None;
    let mut no_shadow_regs = None;
    let mut opt = crate::config::OptTomlConfig::default();
    let mut stack = aun_ir::backend::StackContract::default();
    crate::config::parse_aun_toml(
        &toml_path,
        &mut sources,
        None,
        &mut asms,
        &mut inc,
        &mut origin,
        &mut ram,
        &mut align,
        &mut reserve,
        &mut prefix,
        &mut entry_fn,
        &mut no_startup,
        &mut no_shadow_regs,
        &mut opt,
        &mut stack,
    )
    .expect("valid no_shadow_regs = true");
    assert_eq!(no_shadow_regs, Some(true));

    let bad_toml = tmp.join("bad.toml");
    fs::write(&bad_toml, "no_shadow_regs = \"yes\"\n").unwrap();
    let err = crate::config::parse_aun_toml(
        &bad_toml,
        &mut sources,
        None,
        &mut asms,
        &mut inc,
        &mut origin,
        &mut ram,
        &mut align,
        &mut reserve,
        &mut prefix,
        &mut entry_fn,
        &mut no_startup,
        &mut no_shadow_regs,
        &mut opt,
        &mut stack,
    )
    .unwrap_err();
    assert!(err.contains("no_shadow_regs"), "{err}");

    let _ = fs::remove_dir_all(&tmp);
}
