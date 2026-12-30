//! Compares generated loops over arrays and packed records with the MIR interpreter, to cover
//! stepped pointers, folded addresses, and values that live across calls.

mod support;

use aun_interp::Interpreter;
use aun_m68k::{CompileOptions, compile_m68k};
use std::fmt::Write;
use support::m68k_vm::{M68kVm, StopReason};

const PRELUDE: &str = "\
target x68000 : m68k { space Ram @ 0x000000..0x1FFFFF; }
struct Rec { a: u8, b: u16, c: u32 }
struct Even { x: u16, y: u16, z: u32 }
static mut A: [u8; 16];
static mut B: [u16; 16];
static mut C: [u32; 16];
static mut R: [Rec; 16];
static mut E: [Even; 16];
#[inline(never)]
fn touch(r: &mut Rec, v: u32) -> u32 {
    r.b = r.b +% (v as u16);
    r.c = r.c ^ v;
    (r.b as u32) +% (r.a as u32)
}
#[inline(never)]
fn mix(x: u32, y: u32) -> u32 { (x << 3u32) ^ (y +% 0x9E37u32) }
fn setup() {
    for i in 0u16..16u16 {
        A[i] = (i *% 7u16) as u8;
        B[i] = i *% 0x1235u16;
        C[i] = (i as u32) *% 0x01020305u32;
        R[i] = Rec { a: i as u8, b: i *% 0x0301u16, c: (i as u32) *% 0x00FF0101u32 };
        E[i] = Even { x: i *% 0x111u16, y: 0x8000u16 -% i, z: (i as u32) << 20u32 };
    }
}
#[inline(never)]
fn hash() -> u16 {
    let mut h: u32 = 1u32;
    for i in 0u16..16u16 {
        h = h *% 31u32 +% (A[i] as u32);
        h = h *% 31u32 +% (B[i] as u32);
        h = h *% 31u32 +% C[i];
        h = h *% 31u32 +% (R[i].a as u32) +% (R[i].b as u32) +% R[i].c;
        h = h *% 31u32 +% (E[i].x as u32) +% (E[i].y as u32) +% E[i].z;
    }
    ((h >> 16u32) ^ h) as u16
}
";

struct Gen {
    state: u32,
    /// Loop counters in scope.
    counters: Vec<String>,
    out: String,
}

impl Gen {
    fn below(&mut self, n: u32) -> u32 {
        self.state ^= self.state << 13;
        self.state ^= self.state >> 17;
        self.state ^= self.state << 5;
        self.state % n
    }

    fn pick<'a>(&mut self, items: &[&'a str]) -> &'a str {
        items[self.below(items.len() as u32) as usize]
    }

    fn index(&mut self) -> String {
        let n = self.counters.len() as u32;
        let i = self.below(n) as usize;
        let counter = self.counters[i].clone();
        match self.below(5) {
            0 => format!("(({counter} +% {}u16) & 15u16)", self.below(16)),
            1 => format!("(({counter} *% 3u16) & 15u16)"),
            _ => counter,
        }
    }

    /// A place and its type.
    fn place(&mut self) -> (String, &'static str) {
        let i = self.index();
        match self.below(11) {
            0 => (format!("A[{i}]"), "u8"),
            1 => (format!("B[{i}]"), "u16"),
            2 => (format!("C[{i}]"), "u32"),
            3 => (format!("R[{i}].a"), "u8"),
            4 => (format!("R[{i}].b"), "u16"),
            5 => (format!("R[{i}].c"), "u32"),
            6 => (format!("E[{i}].x"), "u16"),
            7 => (format!("E[{i}].y"), "u16"),
            8 => (format!("E[{i}].z"), "u32"),
            9 => ("s".into(), "u32"),
            _ => ("t".into(), "u16"),
        }
    }

    /// An expression of type `u32`.
    fn expr(&mut self, depth: u32) -> String {
        if depth == 0 {
            return if self.below(4) == 0 {
                format!("{}u32", self.below(300))
            } else {
                let (place, ty) = self.place();
                let cast = if ty == "u32" { "" } else { " as u32" };
                format!("({place}{cast})")
            };
        }
        let a = self.expr(depth - 1);
        let b = self.expr(0);
        if self.below(8) == 0 {
            return format!("mix({a}, {b})");
        }
        let op = self.pick(&["+%", "-%", "^", "&", "|", "+%"]);
        format!("({a} {op} {b})")
    }

    fn stmt(&mut self, depth: u32) {
        let pad = "    ".repeat(self.counters.len() + 1);
        match self.below(9) {
            0 if depth > 0 => {
                let cmp = self.pick(&["<", ">=", "==", "!="]);
                let (a, b) = (self.expr(0), self.expr(0));
                writeln!(self.out, "{pad}if {a} {cmp} {b} {{").unwrap();
                self.stmt(depth - 1);
                if self.below(2) == 0 {
                    writeln!(self.out, "{pad}}} else {{").unwrap();
                    self.stmt(depth - 1);
                }
                writeln!(self.out, "{pad}}}").unwrap();
            }
            1 if depth > 0 && self.counters.len() < 3 => self.looped(depth - 1),
            2 => {
                let (i, v) = (self.index(), self.expr(0));
                writeln!(self.out, "{pad}s = s +% touch(&mut R[{i}], {v});").unwrap();
            }
            _ => {
                let (place, ty) = self.place();
                let d = self.below(3);
                let value = self.expr(d);
                let update = self.below(2) == 0;
                let value = if update {
                    format!("{place} +% ({value} as {ty})")
                } else {
                    format!("{value} as {ty}")
                };
                writeln!(self.out, "{pad}{place} = {value};").unwrap();
            }
        }
    }

    fn looped(&mut self, depth: u32) {
        let pad = "    ".repeat(self.counters.len() + 1);
        let i = format!("i{}", self.out.len());
        let step = 1 + self.below(3);
        if step == 1 {
            let from = self.below(3);
            writeln!(self.out, "{pad}for {i} in {from}u16..16u16 {{").unwrap();
        } else {
            writeln!(self.out, "{pad}let mut {i}: u16 = 0u16;").unwrap();
            writeln!(self.out, "{pad}while {i} < 16u16 {{").unwrap();
        }
        self.counters.push(i.clone());
        for _ in 0..1 + self.below(4) {
            self.stmt(depth);
        }
        self.counters.pop();
        if step != 1 {
            writeln!(self.out, "{pad}    {i} = {i} + {step}u16;").unwrap();
        }
        writeln!(self.out, "{pad}}}").unwrap();
    }
}

fn program(seed: u32) -> String {
    let mut g = Gen {
        state: seed.wrapping_mul(0x9E37_79B9) | 1,
        counters: vec![],
        out: String::new(),
    };
    for _ in 0..3 {
        g.looped(2);
    }
    format!(
        "{PRELUDE}#[inline(never)]\nfn work() -> u32 {{\n    let mut s: u32 = 7u32;\n    \
         let mut t: u16 = 9u16;\n{}    s ^ (t as u32)\n}}\n\
         pub fn main() -> u16 {{ setup(); let r: u32 = work(); hash() ^ (r as u16) }}\n",
        g.out
    )
}

fn check(seed: u32) {
    let src = program(seed);
    let prog = aun_front::compile_str(0, &src)
        .unwrap_or_else(|e| panic!("front-end seed {seed}: {e:?}\n{src}"));
    let main = prog.functions.iter().find(|f| f.name == "main").unwrap();
    let want = Interpreter::new()
        .exec_function(&prog, main.id, &[])
        .unwrap_or_else(|e| panic!("interpreter seed {seed}: {e:?}\n{src}"))
        .unwrap() as u16;
    for release in [true, false] {
        let mut opts = if release {
            CompileOptions::release()
        } else {
            CompileOptions::debug()
        };
        opts.x68k_exec = true;
        opts.code_origin = 0;
        let out = compile_m68k(&prog, opts).unwrap_or_else(|e| panic!("seed {seed}: {e}\n{src}"));
        let mut vm = M68kVm::new();
        vm.load_x68k_x(out.x68k_x.as_ref().unwrap(), 0x10000)
            .expect("load");
        let got = vm.run(20_000_000);
        assert_eq!(
            got,
            StopReason::DosExit(want),
            "seed {seed}, release={release}\n{src}"
        );
    }
}

/// Every quarter runs six seeds; `AUN_FUZZ_BASE` selects other seeds.
fn run_quarter(q: u32) {
    let base = std::env::var("AUN_FUZZ_BASE").map_or(1, |s| s.parse().expect("AUN_FUZZ_BASE"));
    (base + q * 6..base + q * 6 + 6).for_each(check);
}

#[test]
fn generated_loops_match_interpreter_0() {
    run_quarter(0);
}

#[test]
fn generated_loops_match_interpreter_1() {
    run_quarter(1);
}

#[test]
fn generated_loops_match_interpreter_2() {
    run_quarter(2);
}

#[test]
fn generated_loops_match_interpreter_3() {
    run_quarter(3);
}
