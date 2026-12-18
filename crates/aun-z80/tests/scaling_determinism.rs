//! Scaling and bit-for-bit determinism verification for parallel compilation (Phase 3 / §6).

use aun_z80::{CompileOptions, compile_z80_with_options};

fn build_scaled_program(n_fns: usize) -> String {
    let mut src = String::from(
        r#"
static mut ACC: [u8; 64] = [0u8; 64];
"#,
    );
    for i in 0..n_fns {
        let slot = i % 64;
        let k1 = ((i * 7 + 3) & 0xFF) as u8;
        let k2 = ((i * 13 + 5) & 0xFF) as u8;
        src.push_str(&format!(
            r#"
#[inline(never)]
fn worker_{i}(x: u8) -> u8 {{
    let mut s: u8 = x +% {k1}u8;
    let mut k: u8 = 0u8;
    while k < 4u8 {{
        if (s & 1u8) != 0u8 {{
            s = (s ^ {k2}u8) +% k;
        }} else {{
            s = s +% 3u8;
        }}
        k = k +% 1u8;
    }}
    ACC[{slot}] = s;
    s
}}
"#
        ));
    }
    src.push_str("\npub fn main() -> u8 {\n    let mut v: u8 = 1u8;\n");
    for i in 0..n_fns {
        src.push_str(&format!("    v = worker_{i}(v);\n"));
    }
    src.push_str("    v\n}\n");
    src
}

#[test]
fn z80_parallel_determinism_and_near_linear_scaling() {
    let src_1x = build_scaled_program(16);
    let src_4x = build_scaled_program(64);
    let prog_1x = aun_front::compile_str(0, &src_1x).expect("1x front compile");
    let prog_4x = aun_front::compile_str(0, &src_4x).expect("4x front compile");

    let opts = CompileOptions::release();
    let prev_jobs = aun_ir::parallel::jobs();

    // Verify bit-for-bit determinism across `--jobs 1` and `--jobs 4` on the 4x program.
    aun_ir::parallel::set_jobs(1);
    let out_j1 = compile_z80_with_options(&prog_4x, &[], opts.clone()).expect("4x jobs=1");
    aun_ir::parallel::set_jobs(4);
    let t_4x_start = std::time::Instant::now();
    let out_j4 = compile_z80_with_options(&prog_4x, &[], opts.clone()).expect("4x jobs=4");
    let t_4x = t_4x_start.elapsed();

    let t_1x_start = std::time::Instant::now();
    let _out_1x = compile_z80_with_options(&prog_1x, &[], opts).expect("1x jobs=4");
    let t_1x = t_1x_start.elapsed();

    aun_ir::parallel::set_jobs(prev_jobs);

    assert_eq!(
        out_j1.resident_bin, out_j4.resident_bin,
        "resident_bin must be bit-identical between --jobs=1 and --jobs=4"
    );
    assert_eq!(
        out_j1.asm_listing, out_j4.asm_listing,
        "asm_listing must be identical between --jobs=1 and --jobs=4"
    );
    assert_eq!(
        out_j1.symbols, out_j4.symbols,
        "symbols must be identical between --jobs=1 and --jobs=4"
    );

    // Guard against quadratic/cubic blowup: 4x functions must not take > 12x time
    // (with a small floor to avoid noise on fast machines).
    let ratio = t_4x.as_secs_f64() / t_1x.as_secs_f64().max(0.05);
    assert!(
        ratio < 12.0,
        "4x function scaling ratio too high: 1x={:.3}s, 4x={:.3}s (ratio={:.2}x)",
        t_1x.as_secs_f64(),
        t_4x.as_secs_f64(),
        ratio
    );
}
