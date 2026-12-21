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

#[test]
fn z80_generic_containers_parallel_determinism_and_overhead_parity() {
    let generic_src = r#"
        enum Dir : u8 { N, E, S, W }

        fn clamp_val<T>(x: T, lo: T, hi: T) -> T {
            if x < lo { lo } else if x > hi { hi } else { x }
        }

        pub fn main() -> u8 {
            let mut v: Vec<u8, 8> = Vec::<u8, 8>::new();
            let _ = v.push(clamp_val(12u8, 0u8, 10u8));
            let _ = v.push(5u8);
            let mut sum: u8 = 0u8;
            for x in v {
                sum = sum +% *x;
            }
            let mut em: EnumMap<Dir, u8> = EnumMap::<Dir, u8>::new();
            em.set(Dir::E, 7u8);
            let mut es: EnumSet<Dir> = EnumSet::<Dir>::new();
            es.insert(Dir::E);
            for d in es {
                sum = sum +% *em.get(d);
            }
            let mut bs: BitSet<16> = BitSet::<16>::new();
            bs.set(3u8);
            bs.set(11u8);
            sum +% bs.count_ones()
        }
    "#;
    let prog = aun_front::compile_str(0, generic_src).expect("front generic determinism");
    let opts = CompileOptions::release();
    let prev_jobs = aun_ir::parallel::jobs();

    aun_ir::parallel::set_jobs(1);
    let out_j1 = compile_z80_with_options(&prog, &[], opts.clone()).expect("generic jobs=1");
    aun_ir::parallel::set_jobs(4);
    let out_j4 = compile_z80_with_options(&prog, &[], opts.clone()).expect("generic jobs=4");
    aun_ir::parallel::set_jobs(prev_jobs);

    assert_eq!(
        out_j1.resident_bin, out_j4.resident_bin,
        "generic container resident_bin must be bit-identical between --jobs=1 and --jobs=4"
    );
    assert_eq!(
        out_j1.asm_listing, out_j4.asm_listing,
        "generic container asm_listing must be identical between --jobs=1 and --jobs=4"
    );
    assert_eq!(
        out_j1.symbols, out_j4.symbols,
        "generic container symbols must be identical between --jobs=1 and --jobs=4"
    );

    // Concrete vs. Generic Z80 code-size parity check on Vec<u8, 8>.
    let concrete_vec_src = r#"
        struct ConcreteVec {
            buf: [u8; 8],
            len: u8 in 0..=8,
        }
        impl ConcreteVec {
            pub fn new() -> Self { Self { .. } }
            pub fn push(&mut self, val: u8) -> bool {
                if self.len < 8u8 {
                    self.buf[self.len] = val;
                    self.len = (self.len +% 1u8) as! u8 in 0..=8;
                    true
                } else {
                    false
                }
            }
            #[inline(always)]
            pub fn get(&self, i: u8) -> &u8 {
                assert!(i < self.len);
                &self.buf[i]
            }
        }
        pub fn main() -> u8 {
            let mut v: ConcreteVec = ConcreteVec::new();
            let _ = v.push(10u8);
            let _ = v.push(20u8);
            *v.get(0u8) +% *v.get(1u8)
        }
    "#;
    let generic_vec_src = r#"
        pub fn main() -> u8 {
            let mut v: Vec<u8, 8> = Vec::<u8, 8>::new();
            let _ = v.push(10u8);
            let _ = v.push(20u8);
            *v.get(0u8) +% *v.get(1u8)
        }
    "#;
    let c_prog = aun_front::compile_str(0, concrete_vec_src).expect("concrete front");
    let g_prog = aun_front::compile_str(0, generic_vec_src).expect("generic front");
    let c_out = compile_z80_with_options(&c_prog, &[], opts.clone()).expect("concrete z80");
    let g_out = compile_z80_with_options(&g_prog, &[], opts).expect("generic z80");
    assert_eq!(
        c_out.resident_bin.len(),
        g_out.resident_bin.len(),
        "generic Vec<u8, 8> should match concrete ConcreteVec Z80 binary size (concrete={}B, generic={}B)",
        c_out.resident_bin.len(),
        g_out.resident_bin.len()
    );
}

#[test]
fn z80_field_level_align256_container_places_global_on_256b_page() {
    let src = r#"
        struct PageVec<T, const N: u8> {
            #[align(256)]
            buf: [T; N],
            len: u8 in 0..=N,
        }

        impl<T, const N: u8> PageVec<T, N> {
            pub fn push(&mut self, v: T) {
                if self.len < N {
                    self.buf[self.len] = v;
                    self.len = (self.len +% 1u8) as! u8 in 0..=N;
                }
            }
            #[inline(always)]
            pub fn get(&self, i: u8) -> u8 {
                self.buf[i]
            }
        }

        static mut PAD: u8 = 1u8;
        static mut PV: PageVec<u8, 16>;

        pub fn lookup(i: u8) -> u8 {
            PV.get(i)
        }

        pub fn main() -> u8 {
            PAD = 3u8;
            PV.push(11u8);
            PV.push(22u8);
            lookup(1u8) +% PAD
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front align256 container");
    let out = compile_z80_with_options(&prog, &[], CompileOptions::release()).expect("z80 compile");
    let pv_addr = out
        .symbols
        .get("PV")
        .copied()
        .expect("PV symbol in Z80 output");
    assert_eq!(
        pv_addr & 0xFF,
        0,
        "PV must be placed on a 256-byte page boundary, got 0x{pv_addr:04X}"
    );
    // Zero-multiply page-aligned byte indexing: `lookup` uses `ld h, <page>` + `ld l, a` (no `add hl, de`).
    let lookup_start = out.asm_listing.find("lookup:").expect("lookup label");
    let lookup_asm = &out.asm_listing[lookup_start..];
    let lookup_end = lookup_asm[1..]
        .find("\nmain:")
        .map(|o| o + 1)
        .unwrap_or(lookup_asm.len());
    let lookup_body = &lookup_asm[..lookup_end];
    assert!(
        !lookup_body.contains("add hl,"),
        "256B-aligned PageVec::get should index without 16-bit add:\n{lookup_body}"
    );
}

#[test]
fn z80_generalized_soa_array_align256_places_field_arrays_on_pages() {
    let src = r#"
        struct Enemy { x: u8, y: u8, hp: u8 }

        static mut PAD: u8 = 1u8;

        #[layout(soa)] #[align(256)]
        static mut ENEMIES: [Enemy; 16];

        pub fn get_enemy_x(i: u8) -> u8 {
            ENEMIES[i].x
        }

        pub fn main() -> u8 {
            PAD = 2u8;
            ENEMIES[3].x = 40u8;
            ENEMIES[3].hp = 5u8;
            get_enemy_x(3u8) +% ENEMIES[3].hp +% PAD
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front soa array");
    let out = compile_z80_with_options(&prog, &[], CompileOptions::release()).expect("z80 compile");
    for sym in ["__soa_ENEMIES_x", "__soa_ENEMIES_y", "__soa_ENEMIES_hp"] {
        let addr = out
            .symbols
            .get(sym)
            .copied()
            .unwrap_or_else(|| panic!("missing SoA field symbol {sym}"));
        assert_eq!(
            addr & 0xFF,
            0,
            "SoA field array {sym} must be 256B-aligned, got 0x{addr:04X}"
        );
    }
    let fn_start = out.asm_listing.find("get_enemy_x:").expect("get_enemy_x");
    let fn_asm = &out.asm_listing[fn_start..];
    let fn_end = fn_asm[1..]
        .find("\nmain:")
        .map(|o| o + 1)
        .unwrap_or(fn_asm.len());
    let fn_body = &fn_asm[..fn_end];
    assert!(
        !fn_body.contains("add hl,"),
        "256B-aligned SoA array lookup should index without 16-bit add:\n{fn_body}"
    );
}
