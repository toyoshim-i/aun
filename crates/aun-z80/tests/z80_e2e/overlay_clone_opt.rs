//! Regression tests for overlay helper cloning + post-clone optimization pipeline ordering (#972).

use super::*;

fn extract_label_body(asm: &str, label_prefix: &str) -> Vec<(String, String)> {
    let mut results = Vec::new();
    let mut cur_name: Option<String> = None;
    let mut cur_body = String::new();
    for line in asm.lines() {
        let trimmed = line.trim();
        let is_top_label = !trimmed.is_empty()
            && !line.starts_with(' ')
            && !line.starts_with('\t')
            && !trimmed.starts_with(';')
            && !trimmed.starts_with('.')
            && trimmed.ends_with(':');
        if is_top_label {
            let lbl = trimmed.trim_end_matches(':');
            if let Some(ref active) = cur_name
                && !lbl.starts_with(&format!("{active}_"))
            {
                results.push((active.clone(), std::mem::take(&mut cur_body)));
                cur_name = None;
            }
            if cur_name.is_none() && lbl.starts_with(label_prefix) && !lbl.contains("_bb") {
                cur_name = Some(lbl.to_string());
            }
        }
        if cur_name.is_some() {
            cur_body.push_str(line);
            cur_body.push('\n');
        }
    }
    if let Some(active) = cur_name {
        results.push((active, cur_body));
    }
    results
}

#[test]
fn issue972_overlay_clone_slice_byte_copy_and_volatile_copy_preserve_ldir() {
    let src = r#"
target ovl972 : z80 {
    space MainRam : flat @ 0x0100..0xBFFF;
    stack MainStack @ 0xBE00..0xBFFF;
    on_swap(ops: &const [LoadOp]) => app_swap(ops);
}

fn app_swap(ops: &const [LoadOp]) {
    let _ = ops.len();
}

static mut VRAM_B: [u8; 256];
static mut VRAM_R: [u8; 256];
static mut LINE_BUF: [u8; 44];
static mut LINE_BUF2: [u8; 44];

// Unowned multi-boundary `pub fn` taking a slice: whole-program internalization + slice split +
// overlay cloning + dead `src.len = 44` specialization must run BEFORE `loop_opt` so both planes
// retain canonical 1-block `ldir` loops (no split back-edge trampolines), whether `src.ptr`
// stays dynamic (multi-buffer) or specializes to a single static buffer.
#[inline(never)]
pub fn put_row(plane: u8, dst: u16, src: &[u8], w: u8) {
    let mut g: u16 = dst;
    if plane == 0u8 {
        for x in 0u8..w {
            VRAM_B[g] = src[x];
            g = g +% 1u16;
        }
    } else {
        for x in 0u8..w {
            VRAM_R[g] = src[x];
            g = g +% 1u16;
        }
    }
}

#[inline(never)]
pub fn put_row_single(plane: u8, dst: u16, src: &[u8], w: u8) {
    let mut g: u16 = dst;
    if plane == 0u8 {
        for x in 0u8..w {
            VRAM_B[g] = src[x];
            g = g +% 1u16;
        }
    } else {
        for x in 0u8..w {
            VRAM_R[g] = src[x];
            g = g +% 1u16;
        }
    }
}

// Cloned volatile byte-copy helper: must retain `ldir` from `lower_volatile_copies`.
#[inline(never)]
fn vcopy_span(dst: u16, src: u16, w: u8) {
    let mut s: u16 = src;
    let mut d: u16 = dst;
    for _x in 0u8..w {
        unsafe {
            let b: u8 = mem_read_u8_volatile(s);
            mem_write_u8_volatile(d, b);
        }
        s = s +% 1u16;
        d = d +% 1u16;
    }
}

#[dispatch(patchable)]
machine Game {
    state Boot;
    #[swap_boundary]
    state StageA;
    #[swap_boundary]
    state StageB;
    initial Boot;
    transitions {
        Boot -> StageA | StageB;
        StageA -> StageB;
    }
    on Boot {
        fn run(&mut self, w: u8) -> u8 { w }
    }
    on StageA {
        fn run(&mut self, w: u8) -> u8 {
            put_row(0u8, 0u16, &LINE_BUF, w);
            put_row(1u8, 80u16, &LINE_BUF2, w);
            put_row_single(0u8, 4u16, &LINE_BUF, w);
            put_row_single(1u8, 84u16, &LINE_BUF, w);
            vcopy_span(0xC000u16, 0xC100u16, w);
            vcopy_span(0xC040u16, 0xC140u16, w);
            VRAM_B[0] +% VRAM_R[80]
        }
    }
    on StageB {
        fn run(&mut self, w: u8) -> u8 {
            put_row(0u8, 16u16, &LINE_BUF, w);
            put_row(1u8, 96u16, &LINE_BUF2, w);
            put_row_single(0u8, 20u16, &LINE_BUF, w);
            put_row_single(1u8, 100u16, &LINE_BUF, w);
            vcopy_span(0xC020u16, 0xC120u16, w);
            vcopy_span(0xC060u16, 0xC160u16, w);
            VRAM_B[16] +% VRAM_R[96]
        }
    }
}

static mut G: Game = Game::Boot;

pub fn main() -> u8 {
    LINE_BUF[0] = 7u8;
    LINE_BUF2[0] = 9u8;
    G.transit(StageA);
    let a: u8 = G.run(12u8);
    G.transit(StageB);
    let b: u8 = G.run(12u8);
    a +% b
}
"#;
    let prog = aun_front::compile_str(0, src).expect("front #972 ldir");
    let out = aun_z80::compile_z80_with_options(
        &prog,
        &[],
        CompileOptions {
            code_origin: 0x0100,
            ram_base: 0x8000,
            ..CompileOptions::release()
        },
    )
    .expect("z80 #972 ldir");

    assert_eq!(out.overlays.len(), 2, "expected 2 sibling overlays");
    for ovl in &out.overlays {
        // Outliner may tail-share the identical `ldir; ret` tail across both clones into an
        // overlay-local `__aun_out_ovl*` tail; verify the overlay emits `ldir` and neither clone
        // regressed to an indexed `(ix + 0)` / `(iy + 0)` byte-copy loop.
        assert!(
            ovl.asm_listing.lines().any(|l| l.trim() == "ldir"),
            "issue #972: overlay {} must retain `ldir`:\n{}",
            ovl.state_name,
            ovl.asm_listing
        );
        for prefix in ["put_row__ovlclone_", "put_row_single__ovlclone_"] {
            let put_clones = extract_label_body(&ovl.asm_listing, prefix);
            assert_eq!(
                put_clones.len(),
                1,
                "overlay {} must own a {prefix} clone:\n{}",
                ovl.state_name,
                ovl.asm_listing
            );
            let (name, body) = &put_clones[0];
            assert!(
                body.lines().any(|l| l.trim() == "ldir")
                    || body.contains("jp __aun_out_")
                    || body.contains("_tail9500"),
                "issue #972: {name} must retain `ldir` (inline or shared tail):\n{body}"
            );
            assert!(
                !body.contains("ld a, (iy + 0)") && !body.contains("ld (ix + 0)"),
                "issue #972: {name} regressed to indexed byte-copy loop:\n{body}"
            );
        }

        let vcopy_clones = extract_label_body(&ovl.asm_listing, "vcopy_span__ovlclone_");
        assert_eq!(
            vcopy_clones.len(),
            1,
            "overlay {} must own a vcopy_span clone:\n{}",
            ovl.state_name,
            ovl.asm_listing
        );
        let (vname, vbody) = &vcopy_clones[0];
        assert!(
            vbody.lines().any(|l| l.trim() == "ldir")
                || vbody.contains("jp __aun_out_")
                || vbody.contains("_tail9500"),
            "issue #972: volatile copy clone {vname} must retain `ldir` (inline or shared tail):\n{vbody}"
        );
    }
}

#[test]
fn issue972_overlay_clone_const_trip_and_inlined_caller_preserve_djnz() {
    let src = r#"
target ovl972_djnz : z80 {
    space MainRam : flat @ 0x0100..0xBFFF;
    stack MainStack @ 0xBE00..0xBFFF;
    on_swap(ops: &const [LoadOp]) => app_swap(ops);
}

fn app_swap(ops: &const [LoadOp]) {
    let _ = ops.len();
}

struct Pin {
    x: u8,
    dx: u8,
}

static mut SRC_ROW: [u8; 44];
static mut DST_ROW: [u8; 44];
static mut PINS_A: [Pin; 4];
static mut PINS_B: [Pin; 4];

// Cloned helper whose trip count `cols` specializes to a constant per overlay boundary (36 vs 40):
// must keep `djnz` without post-loop_opt `destroy_ssa` splitting the back-edge.
#[inline(never)]
fn xor_cols(src: &[u8], cols: u8, mask: u8) -> u8 {
    let mut acc: u8 = 0u8;
    for i in 0u8..cols {
        let v: u8 = src[i] ^ mask;
        DST_ROW[i] = v;
        acc = acc +% v;
    }
    acc
}

// Single-caller-per-boundary small helper inlined into callers that have their own counted loops:
// inlining BEFORE `loop_opt` must keep the caller's loop in clean `djnz` form.
fn step_pin(p: &mut Pin, lim: u8) {
    let nx: u8 = p.x +% p.dx;
    p.x = if nx < lim { nx } else { 0u8 };
}

#[dispatch(patchable)]
machine Game {
    state Boot;
    #[swap_boundary]
    state StageA;
    #[swap_boundary]
    state StageB;
    initial Boot;
    transitions {
        Boot -> StageA | StageB;
        StageA -> StageB;
    }
    on Boot {
        fn run(&mut self, m: u8) -> u8 { m }
    }
    on StageA {
        fn run(&mut self, m: u8) -> u8 {
            let a: u8 = xor_cols(&SRC_ROW, 36u8, m);
            let b: u8 = xor_cols(&SRC_ROW, 36u8, m +% 1u8);
            for _ in 0u8..4u8 {
                step_pin(&mut PINS_A[0], 20u8);
            }
            a +% b +% PINS_A[0].x
        }
    }
    on StageB {
        fn run(&mut self, m: u8) -> u8 {
            let a: u8 = xor_cols(&SRC_ROW, 40u8, m);
            let b: u8 = xor_cols(&SRC_ROW, 40u8, m +% 1u8);
            for _ in 0u8..4u8 {
                step_pin(&mut PINS_B[0], 30u8);
            }
            a +% b +% PINS_B[0].x
        }
    }
}

static mut G: Game = Game::Boot;

pub fn main() -> u8 {
    SRC_ROW[0] = 3u8;
    G.transit(StageA);
    let a: u8 = G.run(0x55u8);
    G.transit(StageB);
    let b: u8 = G.run(0xAAu8);
    a +% b
}
"#;
    let prog = aun_front::compile_str(0, src).expect("front #972 djnz");
    let out = aun_z80::compile_z80_with_options(
        &prog,
        &[],
        CompileOptions {
            code_origin: 0x0100,
            ram_base: 0x8000,
            ..CompileOptions::release()
        },
    )
    .expect("z80 #972 djnz");

    assert_eq!(out.overlays.len(), 2, "expected 2 sibling overlays");
    for ovl in &out.overlays {
        let xor_clones = extract_label_body(&ovl.asm_listing, "xor_cols__ovlclone_");
        assert_eq!(
            xor_clones.len(),
            1,
            "overlay {} must own a xor_cols clone:\n{}",
            ovl.state_name,
            ovl.asm_listing
        );
        let (xname, xbody) = &xor_clones[0];
        assert!(
            xbody.contains("djnz "),
            "issue #972: constant-trip specialized clone {xname} must preserve `djnz`:\n{xbody}"
        );

        let callers = extract_label_body(&ovl.asm_listing, "Game__");
        assert!(
            !callers.is_empty(),
            "overlay {} missing state method:\n{}",
            ovl.state_name,
            ovl.asm_listing
        );
        for (cname, cbody) in &callers {
            assert!(
                !cbody.contains("step_pin__ovlclone_"),
                "issue #968/#972: single-caller step_pin clone should inline into {cname}:\n{cbody}"
            );
            assert!(
                cbody.contains("djnz "),
                "issue #972: caller {cname} with inlined overlay clone must preserve `djnz`:\n{cbody}"
            );
        }
    }
}
