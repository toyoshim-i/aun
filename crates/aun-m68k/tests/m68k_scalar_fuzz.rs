//! Compares generated integer programs with a reference evaluation, to cover register reuse
//! between slots, block-local temporaries and results stored straight into slot registers.

mod support;

use aun_m68k::{CompileOptions, compile_m68k};
use std::fmt::Write;
use support::m68k_vm::{M68kVm, StopReason};

struct Rng(u32);

impl Rng {
    fn below(&mut self, n: u32) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 17;
        self.0 ^= self.0 << 5;
        self.0 % n
    }
}

const WIDTHS: [u32; 6] = [8, 16, 32, 8, 16, 32];

fn mask(w: u32) -> u32 {
    u32::MAX >> (32 - w)
}

fn helper(x: u32, y: u32) -> u32 {
    (x ^ y.wrapping_add(0x1234_5678)).rotate_left(1) & 0x7FFF_FFFF
}

/// One operand of width `w`: a variable (cast if needed) or a constant.
fn operand(r: &mut Rng, vars: &[u32], w: u32) -> (String, u32) {
    if r.below(5) == 0 {
        let c = [0, 1, 3, 8, 0x7F, 0x80, 0xFF, r.0][r.below(8) as usize] & mask(w);
        return (format!("{c}u{w}"), c);
    }
    let i = r.below(vars.len() as u32) as usize;
    let text = if WIDTHS[i] == w {
        format!("v{i}")
    } else {
        format!("(v{i} as u{w})")
    };
    (text, vars[i] & mask(w))
}

fn expr(r: &mut Rng, vars: &[u32], w: u32, depth: u32) -> (String, u32) {
    if depth == 0 {
        return operand(r, vars, w);
    }
    let (a, x) = expr(r, vars, w, depth - 1);
    let sub = r.below(depth);
    let (b, y) = expr(r, vars, w, sub);
    let m = mask(w);
    let (text, v) = match r.below(11) {
        0 => (format!("({a} +% {b})"), x.wrapping_add(y)),
        1 => (format!("({a} -% {b})"), x.wrapping_sub(y)),
        2 => (format!("({a} & {b})"), x & y),
        3 => (format!("({a} | {b})"), x | y),
        4 => (format!("({a} ^ {b})"), x ^ y),
        5 => (format!("({a} *% {b})"), x.wrapping_mul(y)),
        6 => (format!("({a} / ({b} | 1u{w}))"), x / (y | 1)),
        7 => (format!("({a} % ({b} | 1u{w}))"), x % (y | 1)),
        8 => {
            let k = r.below(w);
            (format!("({a} << {k}u{w})"), x << k)
        }
        9 => {
            let k = y & 7;
            (format!("({a} >> ({b} & 7u{w}))"), x >> k)
        }
        _ => (
            format!("(if {a} < {b} {{ {b} }} else {{ {a} }})"),
            if x < y { y } else { x },
        ),
    };
    (text, v & m)
}

fn block(r: &mut Rng, src: &mut String, vars: &mut [u32], pad: &str) {
    for _ in 0..3 + r.below(4) {
        let d = r.below(vars.len() as u32) as usize;
        let w = WIDTHS[d];
        if r.below(6) == 0 {
            let ((a, x), (b, y)) = (operand(r, vars, 32), operand(r, vars, 32));
            let _ = writeln!(src, "{pad}v{d} = helper({a}, {b}) as u{w};");
            vars[d] = helper(x, y) & mask(w);
        } else {
            let depth = 1 + r.below(3);
            let (e, v) = expr(r, vars, w, depth);
            let _ = writeln!(src, "{pad}v{d} = {e};");
            vars[d] = v;
        }
    }
}

fn program(seed: u32) -> String {
    let mut r = Rng(seed.wrapping_mul(0x9E37_79B9) | 1);
    let init: Vec<u32> = WIDTHS
        .iter()
        .map(|&w| r.below(u32::MAX) & mask(w))
        .collect();
    let mut vars = init.clone();
    let mut body = String::new();
    for _ in 0..3 {
        block(&mut r, &mut body, &mut vars, "    ");
        let ((a, x), (b, y)) = (operand(&mut r, &vars, 16), operand(&mut r, &vars, 16));
        let (mut then_src, mut else_src) = (String::new(), String::new());
        let (mut then_vars, mut else_vars) = (vars.clone(), vars.clone());
        block(&mut r, &mut then_src, &mut then_vars, "        ");
        block(&mut r, &mut else_src, &mut else_vars, "        ");
        let _ = writeln!(
            body,
            "    if {a} < {b} {{\n{then_src}    }} else {{\n{else_src}    }}"
        );
        vars = if x < y { then_vars } else { else_vars };
    }
    let list = |f: &dyn Fn(usize) -> String| (0..WIDTHS.len()).map(f).collect::<Vec<_>>();
    let statics = list(&|i| format!("static mut G{i}: u{0} = {1}u{0};", WIDTHS[i], init[i]));
    let loads = list(&|i| format!("    let mut v{i}: u{} = G{i};", WIDTHS[i]));
    let stores = list(&|i| format!("    G{i} = v{i};"));
    let checks = list(&|i| {
        let w = WIDTHS[i];
        format!("    if G{i} != {}u{w} {{ return {}u16; }}", vars[i], i + 1)
    });
    format!(
        "target x68000 : m68k {{ space Ram @ 0x000000..0x1FFFFF; }}\n{}\n\
         #[inline(never)]\nfn helper(x: u32, y: u32) -> u32 {{\n\
         \x20   let t: u32 = x ^ (y +% 0x12345678u32);\n\
         \x20   ((t << 1u32) | (t >> 31u32)) & 0x7FFFFFFFu32\n}}\n\
         #[inline(never)]\nfn work() {{\n{}\n{body}{}\n}}\n\
         pub fn main() -> u16 {{\n    work();\n{}\n    0u16\n}}\n",
        statics.join("\n"),
        loads.join("\n"),
        stores.join("\n"),
        checks.join("\n"),
    )
}

fn run_seeds(seeds: std::ops::Range<u32>) {
    for seed in seeds {
        let src = program(seed);
        let prog = aun_front::compile_str(0, &src)
            .unwrap_or_else(|e| panic!("front-end seed {seed}: {e:?}\n{src}"));
        let mut opts = CompileOptions::release();
        opts.x68k_exec = true;
        opts.code_origin = 0;
        let out = compile_m68k(&prog, opts).unwrap_or_else(|e| panic!("seed {seed}: {e}\n{src}"));
        let mut vm = M68kVm::new();
        vm.load_x68k_x(out.x68k_x.as_ref().unwrap(), 0x10000)
            .expect("load");
        assert_eq!(
            vm.run(20_000_000),
            StopReason::DosExit(0),
            "seed {seed}\n{src}"
        );
    }
}

/// Every quarter runs four seeds; `AUN_FUZZ_BASE` selects other seeds.
fn run_quarter(q: u32) {
    let base = std::env::var("AUN_FUZZ_BASE").map_or(1, |s| s.parse().expect("AUN_FUZZ_BASE"));
    run_seeds(base + q * 4..base + q * 4 + 4);
}

#[test]
fn generated_scalar_programs_match_reference_0() {
    run_quarter(0);
}

#[test]
fn generated_scalar_programs_match_reference_1() {
    run_quarter(1);
}

#[test]
fn generated_scalar_programs_match_reference_2() {
    run_quarter(2);
}

#[test]
fn generated_scalar_programs_match_reference_3() {
    run_quarter(3);
}
