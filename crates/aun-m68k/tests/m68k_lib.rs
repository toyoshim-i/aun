mod support;

use aun_m68k::{CompileOptions, compile_m68k};
use std::path::PathBuf;
use support::m68k_vm::{M68kVm, StopReason};

struct TempFile(PathBuf);

impl Drop for TempFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

fn lib_m68k_mod_path() -> String {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../lib/m68k/mod.aun")
        .canonicalize()
        .expect("canonicalize lib/m68k/mod.aun");
    p.to_string_lossy().replace('\\', "/")
}

#[test]
fn m68k_lib_mem_and_x68k_dos_iocs_e2e() {
    let lib_mod = lib_m68k_mod_path();
    let src = format!(
        r#"
target x68000 : m68k {{
    space Ram @ 0x000000..0x1FFFFF;
    stack UserStack @ 0x000000..0x003FFF;
}}

mod m68k {{
    include!("{lib_mod}");
}}

use m68k::mem;
use m68k::x68k::dos;
use m68k::x68k::iocs;

#[align(4)]
static mut BUF: [u8; 64];
const MSG: [u8; 3] = [b'O', b'K', 0u8];

#[interrupt]
fn dummy_isr() {{}}

pub fn main() -> u16 {{
    let base: u32 = addr_of(BUF[0u16]) as u32;

    // 1. Raw memory read/write across u8/i8/u16/i16/u32/i32 (including odd bytes & sign extension)
    mem::write_u8(base, 0xA5u8);
    mem::write_u8(base +% 1u32, 0x5Au8);
    if mem::read_u8(base) != 0xA5u8 || mem::read_u8(base +% 1u32) != 0x5Au8 {{
        return 10u16;
    }}

    mem::write_i8(base +% 2u32, -1i8);
    mem::write_i8(base +% 3u32, -127i8 -% 1i8);
    mem::write_i8(base +% 4u32, 127i8);
    if (mem::read_i8(base +% 2u32) as i32) != -1i32
        || (mem::read_i8(base +% 3u32) as i32) != -128i32
        || (mem::read_i8(base +% 4u32) as i32) != 127i32
    {{
        return 11u16;
    }}

    mem::write_u16(base +% 8u32, 0xBEEFu16);
    if mem::read_u16(base +% 8u32) != 0xBEEFu16
        || mem::read_u8(base +% 8u32) != 0xBEu8
        || mem::read_u8(base +% 9u32) != 0xEFu8
    {{
        return 12u16;
    }}

    mem::write_i16(base +% 10u32, -1234i16);
    mem::write_i16(base +% 12u32, -32767i16 -% 1i16);
    if (mem::read_i16(base +% 10u32) as i32) != -1234i32
        || (mem::read_i16(base +% 12u32) as i32) != -32768i32
    {{
        return 13u16;
    }}

    mem::write_u32(base +% 16u32, 0xDEAD_BEEFu32);
    if mem::read_u32(base +% 16u32) != 0xDEAD_BEEFu32
        || mem::read_u16(base +% 16u32) != 0xDEADu16
        || mem::read_u16(base +% 18u32) != 0xBEEFu16
    {{
        return 14u16;
    }}

    mem::write_i32(base +% 20u32, -0x1234_5678i32);
    if mem::read_i32(base +% 20u32) != -0x1234_5678i32 {{
        return 15u16;
    }}

    // 2. X68000 IOCS thin wrappers (TRAP #15)
    let _k0: u16 = iocs::b_keyinp();
    let _k1: u32 = iocs::b_keysns();
    let _b4: u8 = iocs::bitsns(5u8);
    let cm: i32 = iocs::crtmod(0x000Ci32);
    if cm != 0x0010_000Ci32 {{
        return 20u16;
    }}
    iocs::b_curon();
    iocs::b_curoff();
    let _j0: u8 = iocs::joyget(1u8);
    let h_isr: fn() = dummy_isr;
    let _vd: i32 = iocs::vdispst(h_isr.addr(), 0x0001u16);
    let _ot: u32 = iocs::ontime();
    iocs::g_clr_on();
    let _old_iocs_v: u32 = iocs::b_intvcs(0x0045u16, h_isr.addr());
    let _ssp_iocs = iocs::b_super(0x12345678u32);
    iocs::s_reset();
    let _s1: i32 = iocs::s_select(4u32);
    let _s3: i32 = iocs::s_cmdout(6u32, base);
    let _s4: i32 = iocs::s_datain(64u32, base);
    let _s5: i32 = iocs::s_dataout(64u32, base);
    let _s6: i32 = iocs::s_stsin(base);
    let _s7: i32 = iocs::s_msgin(base);
    let _s9: i32 = iocs::s_phase();
    let _s11: i32 = iocs::s_dataini(18u32, base);
    let _s32: i32 = iocs::s_inquiry(36u32, 4u32, base);

    // 3. Human68k DOS thin wrappers (F-Line $FFxx)
    let msg_ptr: u32 = addr_of(MSG[0u16]) as u32;
    let _pdb: u32 = dos::get_pdb();
    dos::putchar(b'A');
    dos::kflush(0u16);
    dos::kflush(10u16); // no buffer argument, so no second DOS call
    dos::print(msg_ptr);
    let _ssp: i32 = dos::super_mode(0u32);
    let _oldv: u32 = dos::intvcs(0x0046u16, h_isr.addr());
    let _curv: u32 = dos::intvcg(0x0046u16);
    let _cd: i32 = dos::chdir(msg_ptr);
    let _fd: i32 = dos::open(msg_ptr, 0u16);
    let _rd: i32 = dos::read(5u16, base, 16u32);
    let _wr: i32 = dos::write(5u16, base, 16u32);
    let _sk: i32 = dos::seek(5u16, 128i32, 0u16);
    let _cl: i32 = dos::close(5u16);
    let _gd: i32 = dos::curdir(0u16, base);
    let _fl: i32 = dos::files(base, msg_ptr, 0x30u16);
    let _nf: i32 = dos::nfiles(base);
    let _mf: i32 = dos::mfree(base);

    dos::exit2(42u16);
    0u16
}}
"#
    );

    let tmp_path =
        std::env::temp_dir().join(format!("aun_m68k_lib_test_{}.aun", std::process::id()));
    std::fs::write(&tmp_path, src).expect("write temp .aun file");
    let _cleanup = TempFile(tmp_path.clone());

    let (_src, prog) = aun_front::compile_file(&tmp_path).expect("front-end compile lib/m68k");
    let mut opts = CompileOptions::release();
    opts.x68k_exec = true;
    opts.code_origin = 0;
    let out = compile_m68k(&prog, opts).expect("compile lib/m68k to Human68k .X");
    let x = out.x68k_x.as_ref().expect("x68k_x output");

    for load_base in [0x0004_2000u32, 0x0009_4000u32] {
        let mut vm = M68kVm::new();
        vm.load_x68k_x(x, load_base)
            .expect("load & relocate Human68k .X");

        let stop = vm.run(2_000_000);
        assert_eq!(
            stop,
            StopReason::DosExit(42),
            "load_base=0x{load_base:08X} asm:\n{}",
            out.asm_listing
        );

        let iocs_fns: Vec<u32> = vm.x68k_iocs_calls.iter().map(|&(f, _)| f).collect();
        assert_eq!(
            iocs_fns,
            vec![
                0x00, 0x01, 0x04, 0x10, 0x1E, 0x1F, 0x3B, 0x6C, 0x7F, 0x90, 0x80, 0x81, 0xF5, 0xF5,
                0xF5, 0xF5, 0xF5, 0xF5, 0xF5, 0xF5, 0xF5, 0xF5,
            ]
        );
        assert_eq!(vm.x68k_iocs_calls[2], (0x04, 5));
        assert_eq!(vm.x68k_iocs_calls[3], (0x10, 0x000C));
        assert_eq!(vm.x68k_iocs_calls[6], (0x3B, 1));
        assert_eq!(vm.x68k_iocs_calls[7], (0x6C, 0x0001));
        assert_eq!(vm.x68k_iocs_calls[10], (0x80, 0x0045));
        assert_eq!(vm.x68k_iocs_calls[11], (0x81, 0x12345678));
        let scsi_subs: Vec<u32> = vm.x68k_iocs_calls[12..].iter().map(|&(_, s)| s).collect();
        assert_eq!(scsi_subs, vec![0, 1, 3, 4, 5, 6, 7, 9, 11, 32]);
        assert_eq!(vm.x68k_dos_calls[2].1, 0);
        let dos_ops: Vec<u16> = vm.x68k_dos_calls.iter().map(|&(op, _, _)| op).collect();
        assert_eq!(
            dos_ops,
            vec![
                0xFF51, 0xFF02, 0xFF0C, 0xFF09, 0xFF20, 0xFF25, 0xFF35, 0xFF3B, 0xFF3D, 0xFF3F,
                0xFF40, 0xFF42, 0xFF3E, 0xFF47, 0xFF4E, 0xFF4F, 0xFF49,
            ]
        );
        let expected_isr = load_base + out.symbols["__fn_dummy_isr"];
        assert_eq!(vm.x68k_vectors.get(&0x45), Some(&expected_isr));
        assert_eq!(vm.x68k_vectors.get(&0x46), Some(&expected_isr));
    }
}

#[test]
fn m68k_lib_dos_exit_zero() {
    let lib_mod = lib_m68k_mod_path();
    let src = format!(
        r#"
target x68000 : m68k {{
    space Ram @ 0x000000..0x1FFFFF;
    stack UserStack @ 0x000000..0x003FFF;
}}

mod m68k {{
    include!("{lib_mod}");
}}

pub fn main() {{
    m68k::x68k::dos::exit();
}}
"#
    );
    let tmp_path =
        std::env::temp_dir().join(format!("aun_m68k_lib_exit_{}.aun", std::process::id()));
    std::fs::write(&tmp_path, src).expect("write temp exit .aun file");
    let _cleanup = TempFile(tmp_path.clone());

    let (_src, prog) = aun_front::compile_file(&tmp_path).expect("front-end compile dos::exit");
    let mut opts = CompileOptions::release();
    opts.x68k_exec = true;
    opts.code_origin = 0;
    let out = compile_m68k(&prog, opts).expect("compile dos::exit");
    let x = out.x68k_x.as_ref().expect("x68k_x output");

    let mut vm = M68kVm::new();
    vm.load_x68k_x(x, 0x0004_2000).expect("load .X");
    assert_eq!(vm.run(100_000), StopReason::DosExit(0));
}

#[test]
fn m68k_lib_dos_keeppr() {
    let lib_mod = lib_m68k_mod_path();
    let src = format!(
        r#"
target x68000 : m68k {{
    space Ram @ 0x000000..0x1FFFFF;
    stack UserStack @ 0x000000..0x003FFF;
}}

mod m68k {{
    include!("{lib_mod}");
}}

pub fn main() {{
    m68k::x68k::dos::keeppr(0x0000_1234u32, 0u16);
}}
"#
    );
    let tmp_path =
        std::env::temp_dir().join(format!("aun_m68k_lib_keeppr_{}.aun", std::process::id()));
    std::fs::write(&tmp_path, src).expect("write temp keeppr .aun file");
    let _cleanup = TempFile(tmp_path.clone());

    let (_src, prog) = aun_front::compile_file(&tmp_path).expect("front-end compile dos::keeppr");
    let mut opts = CompileOptions::release();
    opts.x68k_exec = true;
    opts.code_origin = 0;
    let out = compile_m68k(&prog, opts).expect("compile dos::keeppr");
    let x = out.x68k_x.as_ref().expect("x68k_x output");

    let mut vm = M68kVm::new();
    vm.load_x68k_x(x, 0x0004_2000).expect("load .X");
    assert_eq!(vm.run(100_000), StopReason::DosKeeppr(0x1234, 0));
}
