use aun_arm::{CompileOptions, compile_arm};

#[test]
fn recursive_sram_entry_survives_inlining() {
    let src = r#"
target r : arm(cortex_m33) {
    space XipFlash : code        @ 0x10000000..0x103FFFFF;
    space SramCode : sram_code   @ 0x20000000..0x2000FFFF;
    space SramData : ram         @ 0x20010000..0x2007FFFF;
    space ScratchX : state_frame @ 0x20080000..0x200807FF;
    stack Msp                    @ 0x20080800..0x20080FFF;
}
static mut A: [u32; 64];
static mut N: u32 = 0u32;
fn work(i: u32) { A[i & 63u32] = A[(i +% 1u32) & 63u32] +% N; }
#[space(SramCode, recursive)]
fn audio_loop() { loop { N = N +% 1u32; work(N); } }
pub fn main() { N = 3u32; audio_loop(); }
"#;
    let prog = aun_front::compile_str(0, src).unwrap();
    let out = compile_arm(&prog, CompileOptions::release()).unwrap();
    assert!(
        out.symbols
            .iter()
            .any(|(name, &addr)| name.contains("__audio_loop_")
                && (0x20000000..0x20010000).contains(&addr))
    );
    assert!(out.asm_listing.contains("blx r12"));
}

#[test]
fn reject_unsupported_swaps() {
    let src = r#"
target r : arm(cortex_m33) {
    space XipFlash : code        @ 0x10000000..0x103FFFFF;
    space SramCode : sram_code   @ 0x20000000..0x2000FFFF;
    space SramData : ram         @ 0x20010000..0x2007FFFF;
    space ScratchX : state_frame @ 0x20080000..0x200807FF;
    stack Msp                    @ 0x20080800..0x20080FFF;
    on_swap(ops: &const [LoadOp]) => do_swap(ops);
}

static mut A: [u32; 64];
static mut N: u32 = 0u32;

fn do_swap(ops: &const [LoadOp]) {
    N = N +% (ops.len() as u32);
}

fn synth_work(i: u32) { A[i & 63u32] = A[(i +% 1u32) & 63u32] +% N; }
fn mapper_work(i: u32) { A[(i +% 7u32) & 63u32] = A[i & 63u32] ^ N; }

machine Fw {
    #[swap_boundary(SramCode)]
    state Synth { k: u32 };
    #[swap_boundary(SramCode)]
    state Game { k: u32 };
    transitions {
        Synth -> Game;
        Game -> Synth;
    }
    on Synth {
        fn step(&mut self) { self.k = self.k +% 1u32; synth_work(self.k); }
    }
    on Game {
        fn step(&mut self) { self.k = self.k +% 3u32; mapper_work(self.k); }
    }
}

pub fn main() {
    let mut fw: Fw = Fw::new();
    fw.goto(Synth { k: 0u32 });
    fw.step();
    fw.goto(Game { k: 0u32 });
    fw.step();
}
"#;
    let prog = aun_front::compile_str(0, src).unwrap();
    for opts in [CompileOptions::debug(), CompileOptions::release()] {
        let err = compile_arm(&prog, opts).expect_err("missing overlay diagnostic");
        assert!(err.contains("swap_boundary"), "{err}");
    }
}
