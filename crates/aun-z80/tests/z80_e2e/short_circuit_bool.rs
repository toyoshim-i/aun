//! Boolean values and the branches made from them.

use super::*;

#[test]
fn z80_e2e_issue138_disjoint_if_else_bools_not_bitpacked_and_keep_u8_in_reg() {
    let src = r#"
        struct Capsule {
            active: u8,
            cat: u8,
            sub_id: u8,
        }
        static mut CAPS: [Capsule; 4];
        static mut HAND_ID: [u8; 4] = [0xFFu8; 4];
        static mut HAND_TIER: [u8; 4] = [0u8; 4];
        static mut SCORE: u16 = 0u16;
        static mut LOG: u8 = 0u8;

        #[inline(never)]
        fn fx_a(x: u8) { LOG = LOG +% x; }
        #[inline(never)]
        fn fx_b(x: u8) { LOG = LOG ^ x; }

        #[inline(never)]
        pub fn collect_capsule(slot: u8) {
            let cat: u8 = CAPS[slot as u16].cat;
            let sub_id: u8 = CAPS[slot as u16].sub_id;
            CAPS[slot as u16].active = 0u8;
            fx_a(1u8);
            fx_b(2u8);
            if cat == 0u8 {
                let mut applied: bool = false;
                if sub_id == 1u8 {
                    SCORE = SCORE +% 10u16;
                    applied = true;
                } else if sub_id == 2u8 {
                    SCORE = SCORE +% 20u16;
                    applied = true;
                }
                if !applied {
                    SCORE = SCORE +% 50u16;
                }
            } else {
                let mut done: bool = false;
                for k in 0u8..4u8 {
                    let ki: u16 = k as u16;
                    if HAND_ID[ki] == sub_id && HAND_TIER[ki] < 3u8 {
                        HAND_TIER[ki] = HAND_TIER[ki] +% 1u8;
                        done = true;
                        break;
                    }
                }
                if !done {
                    for k in 0u8..4u8 {
                        let ki: u16 = k as u16;
                        if HAND_ID[ki] == 0xFFu8 {
                            HAND_ID[ki] = sub_id;
                            HAND_TIER[ki] = 1u8;
                            done = true;
                            break;
                        }
                    }
                }
            }
        }

        pub fn main() -> u16 {
            CAPS[0] = Capsule { active: 1u8, cat: 0u8, sub_id: 2u8 };
            CAPS[1] = Capsule { active: 1u8, cat: 1u8, sub_id: 7u8 };
            CAPS[2] = Capsule { active: 1u8, cat: 1u8, sub_id: 7u8 };
            collect_capsule(0u8);
            collect_capsule(1u8);
            collect_capsule(2u8);
            // SCORE = 20, HAND_ID[0] = 7, HAND_TIER[0] = 2 -> 20 + 7 + 2 = 29 (0x001D)
            SCORE +% (HAND_ID[0] as u16) +% (HAND_TIER[0] as u16)
        }
    "#;
    let mut prog = aun_front::compile_str(0, src).expect("front");
    aun_ir::opt::optimize_program(&mut prog);
    let cc = prog
        .functions
        .iter()
        .find(|f| f.name == "collect_capsule")
        .unwrap();
    assert!(
        !cc.locals
            .iter()
            .any(|l| l.name.starts_with("__aun_bool_pack_")),
        "disjoint `applied` and `done` bools in `collect_capsule` must not be bit-packed"
    );

    let prog2 = aun_front::compile_str(0, src).expect("front");
    let out = aun_z80::compile_z80_with_options(
        &prog2,
        &[],
        CompileOptions {
            code_origin: 0x0100,
            ram_base: 0x9000,
            ..CompileOptions::release()
        },
    )
    .expect("z80");
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.sp = 0xBFFF;
    cpu.write8(0xFFFF, 0x76);
    cpu.push16(0xFFFF);
    cpu.pc = out.code_origin;
    cpu.halted = false;
    while !cpu.halted {
        assert!(
            cpu.steps < 50_000,
            "Z80 timeout on #138:\n{}",
            out.asm_listing
        );
        cpu.step(&mut hal);
    }
    assert_eq!(
        cpu.hl(),
        0x001D,
        "Z80 mismatch on #138:\n{}",
        out.asm_listing
    );
}

#[test]
fn issue663_named_bool_short_circuits_remove_dead_io() {
    let p = aun_front::compile_str(
        0,
        r#"
        const OFF: bool = false;
        const ON: bool = true;
        pub fn main() {
            if OFF { io_out(1u8, 2u8); }
            if OFF && io_in(3u8) != 0u8 { io_out(4u8, 5u8); }
            if ON || io_in(6u8) != 0u8 { io_out(7u8, 8u8); }
        }"#,
    )
    .unwrap();
    let out = aun_z80::compile_z80_with_options(&p, &[], CompileOptions::release()).unwrap();
    let asm = out.asm_listing;
    assert_eq!(asm.matches("out (").count(), 1, "{asm}");
    assert!(!asm.contains("in a, ("), "{asm}");
}

#[test]
fn issue676_retarget_trampoline_and_invert_branch() {
    let p = aun_front::compile_str(
        0,
        r#"
        static mut BROKEN_L: bool = false;
        static mut BROKEN_R: bool = false;
        static mut HP: [u8; 6] = [0u8; 6];

        #[inline(never)]
        pub fn hook(k: u8) {
            unsafe { asm!("nop"); }
        }

        #[inline(never)]
        pub fn check() -> u8 {
            let mut newly_l: bool = false;
            let mut newly_r: bool = false;
            if !BROKEN_L && HP[0u8] == 0u8 && HP[1u8] == 0u8 && HP[2u8] == 0u8 {
                BROKEN_L = true;
                hook(1u8);
                newly_l = true;
            }
            if !BROKEN_R && HP[3u8] == 0u8 && HP[4u8] == 0u8 && HP[5u8] == 0u8 {
                BROKEN_R = true;
                hook(2u8);
                newly_r = true;
            }
            (newly_l as u8) | ((newly_r as u8) << 1u8)
        }

        pub fn main() {
            hook(check());
        }
    "#,
    )
    .unwrap();
    let out = aun_z80::compile_z80_with_options(&p, &[], CompileOptions::release()).unwrap();
    let asm = &out.asm_listing;
    let start = asm.find("check:").expect("check");
    let end = asm[start..]
        .find("\n    ret\n")
        .map_or(asm.len(), |o| start + o + 9);
    let body = &asm[start..end];
    // Must not contain any jump-only `_bbN: jr check_tail...` trampoline!
    let lines: Vec<&str> = body.lines().map(str::trim).collect();
    for w in lines.windows(2) {
        if w[0].ends_with(':')
            && w[0].contains("_bb")
            && (w[1].starts_with("jr check_tail") || w[1].starts_with("jp check_tail"))
        {
            panic!(
                "issue #676: jump-only trampoline `{}` -> `{}` should be eliminated:\n{body}",
                w[0], w[1]
            );
        }
    }
}

#[test]
fn z80_e2e_issue572_elide_redundant_bool_normalization() {
    let src = r#"
        static mut G_FRAME: u16 = 0u16;
        static mut G_FLAG_BYTE: u8 = 0u8;
        static mut G_OUT: u8 = 0u8;

        #[inline(never)]
        fn bump(v: u8) {
            G_OUT = G_OUT +% v;
        }

        // Case 1: (x & 1u16) != 0u16 already yields 0/1 -> no `add a, 0xFF; ld a, 0x00; rla`
        // even when returned / cast to u8.
        #[inline(never)]
        pub fn bit0_is_odd() -> u8 {
            let odd: bool = (G_FRAME & 1u16) != 0u16;
            odd as u8
        }

        // Case 2: branch-only bool local `flag = G_FLAG_BYTE != 0u8` tested across calls
        // must not normalize with `add a, 0xFF; ld a, 0x00; rla`.
        #[inline(never)]
        pub fn branch_only_bool() -> u8 {
            let flag: bool = G_FLAG_BYTE != 0u8;
            if flag {
                bump(3u8);
            }
            if flag {
                bump(5u8);
                return 1u8;
            }
            0u8
        }

        // Negative case: `!flag` and `flag as u8` still require exact 0/1 normalization!
        #[inline(never)]
        pub fn normalized_bool_needed(v: u8) -> u8 {
            let f: bool = v != 0u8;
            let nf: bool = !f;
            (f as u8) +% ((nf as u8) << 1u8)
        }

        pub fn main() -> u8 {
            G_FRAME = 0x1234u16;
            if bit0_is_odd() != 0u8 { return 1; }
            G_FRAME = 0x1235u16;
            if bit0_is_odd() != 1u8 { return 2; }

            G_OUT = 0u8;
            G_FLAG_BYTE = 0u8;
            if branch_only_bool() != 0u8 { return 3; }
            if G_OUT != 0u8 { return 4; }
            G_FLAG_BYTE = 0x80u8; // non-zero high bit (not 1!)
            if branch_only_bool() != 1u8 { return 5; }
            if G_OUT != 8u8 { return 6; }

            // Negative case: v=0x42 -> f=true(1), nf=false(0) -> 1; v=0 -> f=false(0), nf=true(1) -> 2
            if normalized_bool_needed(0x42u8) != 1u8 { return 7; }
            if normalized_bool_needed(0u8) != 2u8 { return 8; }
            0u8
        }
    "#;
    let mut prog = aun_front::compile_str(0, src).expect("front #572");
    prog.opt_goal = aun_ir::OptGoal::Size;
    let out =
        aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::default()).expect("z80 #572");

    let extract = |name: &str| -> String {
        let lbl = format!("{name}:");
        let pfx = format!("{name}_");
        out.asm_listing
            .lines()
            .skip_while(|l| l.trim() != lbl)
            .skip(1)
            .take_while(|l| {
                let t = l.trim();
                !t.ends_with(':') || t.starts_with(&pfx)
            })
            .collect::<Vec<_>>()
            .join("\n")
    };
    let bit0_asm = extract("bit0_is_odd");
    assert!(
        !bit0_asm.contains("add a, 0xFF") && !bit0_asm.contains("rla"),
        "issue #572: bit0_is_odd should not emit 0/1 normalization after `and 0x01`:\n{bit0_asm}"
    );
    let br_asm = extract("branch_only_bool");
    assert!(
        !br_asm.contains("add a, 0xFF") && !br_asm.contains("rla"),
        "issue #572: branch_only_bool should not emit 0/1 normalization for branch-only bool:\n{br_asm}"
    );

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["main"], 0, 100_000);
    assert_eq!(cpu.a, 0, "issue #572 Z80 runtime failed at check {}", cpu.a);
}

#[test]
fn z80_e2e_issue573_fuses_adjacent_same_cond_diamonds_and_ladders() {
    let src = r#"
static mut G_FUMA_ACT: u8 = 0u8;
static mut G_OUT: [u8; 5] = [0u8; 5];

#[inline(never)]
pub fn s4_lnt_dims(is_sm: bool) {
    let w: u8 = if is_sm { 3u8 } else { 4u8 };
    let h: u8 = if is_sm { 20u8 } else { 28u8 };
    let stride: u8 = if is_sm { 60u8 } else { 112u8 };
    G_OUT[0] = w;
    G_OUT[1] = h;
    G_OUT[2] = stride;
}

#[inline(never)]
pub fn boss_slots(chest_purged: bool, seal_broken: bool) {
    let bslot: u8 = if chest_purged {
        1u8
    } else if seal_broken {
        2u8
    } else {
        3u8
    };
    let hslot: u8 = if chest_purged {
        10u8
    } else if seal_broken {
        20u8
    } else {
        30u8
    };
    G_OUT[3] = bslot;
    G_OUT[4] = hslot;
}

#[inline(never)]
pub fn vfx_fuma_pair() -> u8 {
    let start_c: u8 = if G_FUMA_ACT != 0u8 { 5u8 } else { 1u8 };
    let cnt: u8 = if G_FUMA_ACT != 0u8 { 9u8 } else { 2u8 };
    start_c +% cnt
}

pub fn main() -> u8 {
    s4_lnt_dims(true);
    if G_OUT[0] != 3u8 || G_OUT[1] != 20u8 || G_OUT[2] != 60u8 { return 1u8; }
    s4_lnt_dims(false);
    if G_OUT[0] != 4u8 || G_OUT[1] != 28u8 || G_OUT[2] != 112u8 { return 2u8; }

    boss_slots(true, false);
    if G_OUT[3] != 1u8 || G_OUT[4] != 10u8 { return 3u8; }
    boss_slots(false, true);
    if G_OUT[3] != 2u8 || G_OUT[4] != 20u8 { return 4u8; }
    boss_slots(false, false);
    if G_OUT[3] != 3u8 || G_OUT[4] != 30u8 { return 5u8; }

    G_FUMA_ACT = 0u8;
    if vfx_fuma_pair() != 3u8 { return 6u8; }
    G_FUMA_ACT = 1u8;
    if vfx_fuma_pair() != 14u8 { return 7u8; }
    0u8
}
"#;
    let mut prog = aun_front::compile_str(0, src).expect("front #573");
    prog.opt_goal = aun_ir::OptGoal::Size;
    let out =
        aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::default()).expect("z80 #573");

    let extract = |name: &str| -> String {
        let header = format!("{name}:");
        let prefix = format!("{name}_");
        out.asm_listing
            .lines()
            .skip_while(|l| l.trim() != header)
            .skip(1)
            .take_while(|l| {
                let t = l.trim();
                !t.ends_with(':') || t.starts_with(&prefix)
            })
            .collect::<Vec<_>>()
            .join("\n")
    };
    let count_cond_branches = |body: &str| -> usize {
        body.lines()
            .filter(|l| {
                let t = l.trim();
                (t.starts_with("jr ") || t.starts_with("jp ")) && t.contains(',')
            })
            .count()
    };

    let lnt_body = extract("s4_lnt_dims");
    assert_eq!(
        count_cond_branches(&lnt_body),
        1,
        "issue #573: 3 consecutive same-cond selects in s4_lnt_dims must fuse to 1 branch:\n{lnt_body}"
    );
    let boss_body = extract("boss_slots");
    assert!(
        count_cond_branches(&boss_body) <= 2,
        "issue #573: repeated if/else-if/else ladder in boss_slots must fuse to <=2 branches:\n{boss_body}"
    );
    let fuma_body = extract("vfx_fuma_pair");
    assert_eq!(
        count_cond_branches(&fuma_body),
        1,
        "issue #573: repeated G_FUMA_ACT != 0 selects must fuse to 1 branch:\n{fuma_body}"
    );

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["main"], 0, 100_000);
    assert_eq!(cpu.a, 0, "issue #573 Z80 runtime failed at check {}", cpu.a);
}

#[test]
fn z80_e2e_issue166_inlined_bool_and_chain_threads_to_short_circuit_branches() {
    let helper_src = r#"
        struct Toc { magic: [u8; 4], n: u8 }
        static mut TOC: Toc @ 0xC000;
        static mut OUT: u8;

        #[inline]
        fn valid() -> bool {
            TOC.magic[0] == 0x42u8
                && TOC.magic[1] == 0x38u8
                && TOC.magic[2] == 0x38u8
                && TOC.magic[3] == 0x54u8
        }

        pub fn main() {
            if valid() {
                OUT = TOC.n;
            }
        }
    "#;
    let inline_src = r#"
        struct Toc { magic: [u8; 4], n: u8 }
        static mut TOC: Toc @ 0xC000;
        static mut OUT: u8;

        pub fn main() {
            if TOC.magic[0] == 0x42u8
                && TOC.magic[1] == 0x38u8
                && TOC.magic[2] == 0x38u8
                && TOC.magic[3] == 0x54u8
            {
                OUT = TOC.n;
            }
        }
    "#;
    let mut helper_prog = aun_front::compile_str(0, helper_src).expect("helper front");
    helper_prog.opt_goal = aun_ir::OptGoal::Size;
    let mut inline_prog = aun_front::compile_str(0, inline_src).expect("inline front");
    inline_prog.opt_goal = aun_ir::OptGoal::Size;

    let helper_out = aun_z80::compile_z80_with_options(
        &helper_prog,
        &[],
        CompileOptions {
            code_origin: 0x0100,
            ram_base: 0x9000,
            ..CompileOptions::release()
        },
    )
    .expect("helper compile");
    let inline_out = aun_z80::compile_z80_with_options(
        &inline_prog,
        &[],
        CompileOptions {
            code_origin: 0x0100,
            ram_base: 0x9000,
            ..CompileOptions::release()
        },
    )
    .expect("inline compile");

    assert_eq!(
        helper_out.resident_bin.len(),
        inline_out.resident_bin.len(),
        "inlined bool && helper ({} B) should match inline condition ({} B):\n--- helper ---\n{}\n--- inline ---\n{}",
        helper_out.resident_bin.len(),
        inline_out.resident_bin.len(),
        helper_out.asm_listing,
        inline_out.asm_listing
    );
    let main_asm = helper_out
        .asm_listing
        .split("__aun_startup_init:")
        .next()
        .unwrap_or(&helper_out.asm_listing);
    assert!(
        !main_asm.contains("or a"),
        "inlined bool && helper must not materialize/re-test 0/1 flags:\n{}",
        helper_out.asm_listing
    );

    // Also verify `if !valid()` and array `==` inside `#[inline] fn valid() -> bool` (#166 + #168).
    let arr_helper_src = r#"
        struct Toc { magic: [u8; 4], n: u8 }
        static mut TOC: Toc @ 0xC000;
        static mut OUT: u8;

        #[inline]
        fn valid() -> bool {
            TOC.magic == [0x42u8, 0x38u8, 0x38u8, 0x54u8]
        }

        pub fn main() {
            if valid() {
                OUT = TOC.n;
            }
        }
    "#;
    let mut arr_prog = aun_front::compile_str(0, arr_helper_src).expect("arr helper front");
    arr_prog.opt_goal = aun_ir::OptGoal::Size;
    let arr_out = aun_z80::compile_z80_with_options(
        &arr_prog,
        &[],
        CompileOptions {
            code_origin: 0x0100,
            ram_base: 0x9000,
            ..CompileOptions::release()
        },
    )
    .expect("arr helper compile");
    assert_eq!(
        arr_out.resident_bin.len(),
        inline_out.resident_bin.len(),
        "inlined array == helper ({} B) should match inline condition ({} B):\n{}",
        arr_out.resident_bin.len(),
        inline_out.resident_bin.len(),
        arr_out.asm_listing
    );
}

#[test]
fn z80_e2e_issue197_bool_and_chain_head_fuses_branch() {
    let src = r#"
        pub struct St {
            armor_broken: u8,
            core_grace: u8,
            orbs: u8,
            unlocked: bool,
            elle: u8,
            noel: u8,
            last: u8,
        }
        static mut S: St = St {
            armor_broken: 0u8,
            core_grace: 0u8,
            orbs: 0u8,
            unlocked: false,
            elle: 0u8,
            noel: 0u8,
            last: 0u8,
        };

        #[inline(never)]
        fn orbs_alive() -> bool { S.orbs != 0u8 }

        #[inline(never)]
        pub fn sync_unlock() {
            S.unlocked = S.armor_broken != 0u8 && S.core_grace == 0u8 && !orbs_alive();
        }

        #[inline(never)]
        pub fn damage(force: u8, side: u8) -> u8 {
            let both: bool = S.elle == 0u8 && S.noel == 0u8;
            let synchro: bool = force == 0u8 && both && S.last != 0u8 && S.last != side;
            if force > 0u8 { force } else if synchro { 2u8 } else { 1u8 }
        }

        pub fn main() -> u8 {
            // Case 1: armor_broken = 0 -> unlocked = false
            sync_unlock();
            if S.unlocked { return 1u8; }
            // Case 2: armor_broken = 1, core_grace = 0, orbs = 0 -> unlocked = true
            S.armor_broken = 1u8;
            sync_unlock();
            if !S.unlocked { return 2u8; }
            // Case 3: orbs = 2 -> unlocked = false
            S.orbs = 2u8;
            sync_unlock();
            if S.unlocked { return 3u8; }
            // Case 4: damage with force=5 -> 5
            if damage(5u8, 1u8) != 5u8 { return 4u8; }
            // Case 5: damage with force=0, elle=0, noel=0, last=2, side=1 -> synchro=true -> 2
            S.last = 2u8;
            if damage(0u8, 1u8) != 2u8 { return 5u8; }
            // Case 6: damage with side == last -> synchro=false -> 1
            if damage(0u8, 2u8) != 1u8 { return 6u8; }
            0u8
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front #197");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("z80 release compile #197");

    let extract_fn = |name: &str| -> String {
        let mut body = Vec::new();
        let mut in_fn = false;
        let label = format!("{name}:");
        let prefix = format!("{name}_");
        for line in out.asm_listing.lines() {
            if line == label {
                in_fn = true;
                continue;
            }
            if in_fn {
                if !line.is_empty()
                    && !line.starts_with(' ')
                    && !line.starts_with(&prefix)
                    && line.ends_with(':')
                {
                    break;
                }
                body.push(line);
            }
        }
        body.join("\n")
    };

    let sync_asm = extract_fn("sync_unlock");
    assert!(
        !sync_asm.contains("_cmp_"),
        "issue #197: sync_unlock must not materialize 0/1 and re-test in && chain:\n{sync_asm}"
    );
    let dmg_asm = extract_fn("damage");
    assert!(
        !dmg_asm.contains("damage_cmp_0:\n    or a")
            && !dmg_asm.contains("damage_cmp_1:\n    or a")
            && !dmg_asm.contains("damage_cmp_2:\n    or a"),
        "issue #197: damage must not materialize 0/1 and immediately re-test in && chain:\n{dmg_asm}"
    );

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.pc = out.code_origin;
    cpu.sp = 0xBFFF;
    cpu.write8(0xFFFF, 0x76);
    cpu.push16(0xFFFF);
    cpu.halted = false;
    while !cpu.halted {
        assert!(cpu.steps < 50_000, "Z80 timeout on #197");
        cpu.step(&mut hal);
    }
    assert_eq!(cpu.a, 0, "issue #197 runtime failed at step {}", cpu.a);
}

#[test]
fn z80_e2e_issue649_merge_same_bool_branches_and_sink_push_pop_ix() {
    let src = r#"
struct S5aPersAnt {
    drawn: u8,
    x0: u8,
    y0: u8,
    x1: u8,
    y1: u8,
    clr: u8,
}

struct S5aElas {
    x: u8,
    y: u8,
    tx: u8,
    ty: u8,
    clr: u8,
}

struct S5aState {
    antl_pers: S5aPersAnt,
    ant_pers: S5aPersAnt,
    elas: [S5aElas; 2],
}

static mut S5A_STATE: S5aState = S5aState {
    antl_pers: S5aPersAnt { drawn: 0, x0: 0, y0: 0, x1: 0, y1: 0, clr: 0 },
    ant_pers: S5aPersAnt { drawn: 0, x0: 0, y0: 0, x1: 0, y1: 0, clr: 0 },
    elas: [
        S5aElas { x: 10, y: 20, tx: 30, ty: 40, clr: 1 },
        S5aElas { x: 11, y: 21, tx: 31, ty: 41, clr: 2 },
    ],
};

#[inline(never)]
fn s5a_erase_ant1(a: &mut S5aPersAnt) {
    a.drawn = 0;
    a.x0 = 0;
    a.y0 = 0;
    a.x1 = 0;
    a.y1 = 0;
    a.clr = 0;
}

#[inline(never)]
fn s5a_draw_ant1(a: &mut S5aPersAnt, x0: u8, y0: u8, x1: u8, y1: u8, clr: u8) {
    a.drawn = 1;
    a.x0 = x0;
    a.y0 = y0;
    a.x1 = x1;
    a.y1 = y1;
    a.clr = clr;
}

pub fn s5a_sync_ant_side(is_left: bool) {
    let a: &mut S5aPersAnt = if is_left { &mut S5A_STATE.antl_pers } else { &mut S5A_STATE.ant_pers };
    let e: &S5aElas = if is_left { &S5A_STATE.elas[1] } else { &S5A_STATE.elas[0] };
    let px: u8 = if is_left { 153u8 } else { 200u8 };
    let py: u8 = if is_left { 42u8 } else { 51u8 };
    let tx: u8 = e.tx;
    let ny0: u8 = py;
    let ny1: u8 = e.ty;
    let clr: u8 = e.clr;
    if a.drawn != 0u8 && a.x0 == px && a.y0 == ny0 && a.x1 == tx && a.y1 == ny1 && a.clr == clr {
        return;
    }
    s5a_erase_ant1(a);
    s5a_draw_ant1(a, px, ny0, tx, ny1, clr);
}

pub fn main() -> u8 {
    S5A_STATE.elas[0].tx = 30;
    S5A_STATE.elas[0].ty = 40;
    S5A_STATE.elas[0].clr = 1;
    S5A_STATE.elas[1].tx = 31;
    S5A_STATE.elas[1].ty = 41;
    S5A_STATE.elas[1].clr = 2;
    s5a_sync_ant_side(true);
    s5a_sync_ant_side(true);
    s5a_sync_ant_side(false);
    s5a_sync_ant_side(false);
    S5A_STATE.antl_pers.x0 +% S5A_STATE.ant_pers.x0 +% S5A_STATE.antl_pers.clr +% S5A_STATE.ant_pers.clr
}
"#;
    let prog = aun_front::compile_str(0, src).expect("front #649");
    let (asm, _, _) = aun_z80::compile_z80_sdasz80("issue649", &prog, CompileOptions::release())
        .expect("sdasz80 #649");

    // 1. All 4 consecutive `if is_left` selections (`a`, `e`, `px`, `py`) in `s5a_sync_ant_side`
    //    must merge into a single `or a; jr nz` branch before the join block.
    let fn_start = asm
        .find("s5a_sync_ant_side:\n")
        .expect("s5a_sync_ant_side label");
    let fn_rest = &asm[fn_start..];
    let fn_end = fn_rest.find("\n\n").unwrap_or(fn_rest.len());
    let fn_asm = &fn_rest[..fn_end];
    let join_pos = fn_asm
        .find("s5a_sync_ant_side_bb12:")
        .or_else(|| fn_asm.find("s5a_sync_ant_side_bb3:"))
        .unwrap_or_else(|| panic!("missing s5a_sync_ant_side join label:\n{fn_asm}"));
    let select_region = &fn_asm[..join_pos];
    let or_a_count =
        select_region.matches("\tor a\n").count() + select_region.matches("        or a\n").count();
    assert_eq!(
        or_a_count, 1,
        "issue #649: expected all 4 `if is_left` selects to share 1 `or a` branch:\n{select_region}"
    );

    // 2. Specialized `s5a_sync_ant_side__spec_0` does not touch IX on its fast early-return path,
    //    so `push ix` must be sunk into the cold block after the `ret z` early return.
    let spec_start = asm
        .find("s5a_sync_ant_side__spec_0:\n")
        .expect("s5a_sync_ant_side__spec_0 label");
    let spec_rest = &asm[spec_start..];
    let spec_end = spec_rest.find("\n\n").unwrap_or(spec_rest.len());
    let spec_asm = &spec_rest[..spec_end];
    let fast_ret_pos = spec_asm
        .find("ret z")
        .expect("expected shrink-wrapped fast `ret z` in spec_0");
    let push_ix_pos = spec_asm
        .find("push ix")
        .expect("expected sunk `push ix` in cold path of spec_0");
    assert!(
        push_ix_pos > fast_ret_pos,
        "issue #649: `push ix` must be sunk past fast-path `ret z`:\n{spec_asm}"
    );

    // 3. Execute on the Z80 VM verifying both slow-path draws, fast-path early returns,
    //    and IX preservation across the call.
    let out = aun_z80::compile_z80_with_options(
        &prog,
        &[],
        CompileOptions {
            code_origin: 0x0100,
            ram_base: 0xC000,
            ..CompileOptions::release()
        },
    )
    .expect("bin #649");
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.ix = 0x5A3C;
    cpu.call(&mut hal, out.symbols["main"], 0, 500_000);
    // 153 +% 200 +% 2 +% 1 = 356 & 0xFF = 100
    assert_eq!(cpu.a, 100u8);
    assert_eq!(cpu.ix, 0x5A3C, "caller IX must be preserved");
}

#[test]
fn issue807_hoisted_bool_in_bounded_loop_inverts_adjacent_jr() {
    let src = r#"
static mut TMR: u8 = 0u8;
static mut TICK: u8 = 0u8;
static mut MASK: u8 = 0u8;
static mut FLASH: [u8; 5] = [0u8; 5];
static mut COLOR: [u8; 5] = [0u8; 5];
static mut START: u8 = 0u8;
static mut OUT: u8 = 0u8;
const BIT: [u8; 5] = [1u8, 2u8, 4u8, 8u8, 16u8];

#[inline(never)]
fn emit(i: u8, c: u8) {
    OUT = (OUT +% i) ^ c;
}

#[inline(never)]
fn draw() {
    let mut i: u8 = START as| u8 in 0..=4;
    let mut budget: u8 = 2u8;
    let celebrate: bool = TMR != 0u8 && (TICK & 1u8) != 0u8;
    let bits: u8 = MASK;
    for _step in 0u8..5u8 {
        let c: u8 = if FLASH[i] != 0u8 || celebrate {
            7u8
        } else if (bits & BIT[i]) != 0u8 {
            5u8
        } else {
            6u8
        };
        if COLOR[i] != c {
            COLOR[i] = c;
            emit(i, c);
            budget = budget -% 1u8;
            if budget == 0u8 {
                return;
            }
        }
        i = if i < 4u8 { i +% 1u8 } else { 0u8 };
    }
}

pub fn main() {
    TMR = 1u8;
    TICK = 1u8;
    MASK = 0b00101u8;
    START = 1u8;
    draw();
}
"#;
    let mut prog = aun_front::compile_str(0, src).expect("front #807");
    prog.opt_goal = aun_ir::OptGoal::Size;
    let out = aun_z80::compile_z80_with_options(
        &prog,
        &[],
        CompileOptions {
            code_origin: 0x0100,
            ram_base: 0xC000,
            ..CompileOptions::release()
        },
    )
    .expect("z80 #807");
    assert!(
        !out.asm_listing
            .contains("jr nz, draw_bb4\n    jr draw_tail"),
        "issue #807: adjacent `jr nz, L; jr tail; L:` must invert to `jr z, tail`:\n{}",
        out.asm_listing
    );
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["__aun_start"], 0, 500_000);
    // celebrate = true -> c = 7 for i=1 and i=2 (budget=2):
    // emit(1, 7): OUT = (0 + 1) ^ 7 = 6
    // emit(2, 7): OUT = (6 + 2) ^ 7 = 15
    assert_eq!(cpu.ram[out.symbols["OUT"] as usize], 15);
    let col_addr = out.symbols["COLOR"] as usize;
    assert_eq!(&cpu.ram[col_addr..col_addr + 5], &[0, 7, 7, 0, 0]);
}

#[test]
fn issue856_post_loop_bitand_branch_diamonds_not_folded_to_constant() {
    let src = r#"
const S0: [u8; 4] = [1u8, 2u8, 3u8, 4u8];
const S1: [u8; 4] = [5u8, 6u8, 7u8, 8u8];

struct Pin { cnt: u8, sx: u8, sy: u8 }
struct St {
    anim_tick: u8,
    pin: [Pin; 2],
    cosmic_mode: u8,
    navel_mode: u8,
}
static mut ST: St = St {
    anim_tick: 0u8,
    pin: [Pin { cnt: 0u8, sx: 0u8, sy: 0u8 }; 2],
    cosmic_mode: 0u8,
    navel_mode: 0u8,
};
static mut OUT8: u8 = 0u8;
static mut OUT16: u16 = 0u16;

#[inline(never)]
fn draw_halo(x: u8, y: u8, c: u8) { OUT8 = x +% y +% c; }

#[inline(never)]
fn draw_spr(x: u8, y: u8, m: u16, c: u8) { OUT16 = m; OUT8 = x +% y +% c; }

#[inline(never)]
pub fn render_vfx() {
    let tick: u8 = ST.anim_tick;
    let pin_clr: u8 = if (tick & 1u8) == 0u8 { 5u8 } else { 7u8 };
    for s in 0u8..2u8 {
        let pn: &Pin = &ST.pin[s];
        if pn.cnt != 0u8 {
            draw_halo(pn.sx, pn.sy, pin_clr);
        }
    }
    if ST.cosmic_mode >= 3u8 {
        let smask: u16 = if (tick & 1u8) == 0u8 {
            addr_of(S0)
        } else {
            addr_of(S1)
        };
        draw_spr(1u8, 2u8, smask, 2u8);
    }
    let nm: u8 = ST.navel_mode;
    if nm == 1u8 {
        let nclr: u8 = if (tick & 1u8) == 0u8 { 4u8 } else { 2u8 };
        draw_halo(1u8, 2u8, nclr);
    } else if nm >= 2u8 && nm < 4u8 {
        let hclr: u8 = if (tick & 1u8) != 0u8 { 2u8 } else { 5u8 };
        draw_halo(1u8, 2u8, hclr);
    }
}

pub fn main() -> u8 {
    ST.cosmic_mode = 3u8;
    ST.navel_mode = 2u8;
    ST.anim_tick = 0u8;
    render_vfx();
    let even_out8: u8 = OUT8;
    let even_out16: u16 = OUT16;
    ST.anim_tick = 1u8;
    render_vfx();
    let odd_out8: u8 = OUT8;
    let odd_out16: u16 = OUT16;
    let mut ok: u8 = 0u8;
    if even_out8 == 8u8 { ok = ok | 1u8; }
    if odd_out8 == 5u8 { ok = ok | 2u8; }
    if even_out16 != odd_out16 { ok = ok | 4u8; }
    ok
}
"#;
    let prog = aun_front::compile_str(0, src).expect("front #856");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("compile #856");
    assert!(
        out.asm_listing.contains("S0") && out.asm_listing.contains("S1"),
        "issue #856: both S0 and S1 must be referenced:\n{}",
        out.asm_listing
    );
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["__aun_start"], 0, 100_000);
    assert_eq!(
        cpu.a, 7,
        "issue #856: even/odd tick branches must both work"
    );
}

#[test]
fn issue969_interprocedural_truthy_only_bool_elides_caller_canonicalization() {
    let src = r#"
static mut HP: [u8; 4] = [0u8, 1u8, 5u8, 0x80u8];
static mut OUT: [u8; 6] = [0u8; 6];

#[inline(never)]
fn leaf_truthy(slot: u8, show: bool) {
    if !show && OUT[slot] == 0u8 {
        return;
    }
    if show {
        OUT[slot] = OUT[slot] +% 10u8;
    } else {
        OUT[slot] = 0u8;
    }
}

#[inline(never)]
fn fwd_truthy(slot: u8, show: bool) {
    leaf_truthy(slot, show);
}

#[inline(never)]
fn needs_canonical(slot: u8, flag: bool) {
    // Cast to u8 observes canonical 0/1 -> NOT truthy-only!
    OUT[slot] = flag as u8;
}

#[inline(never)]
pub fn caller_truthy(i: u8) {
    leaf_truthy(0u8, HP[i] != 0u8);
    fwd_truthy(1u8, HP[i +% 1u8] != 0u8);
}

#[inline(never)]
pub fn caller_canonical(i: u8) {
    needs_canonical(2u8, HP[i] != 0u8);
}

pub fn main() -> u8 {
    OUT[0] = 0u8;
    OUT[1] = 0u8;
    caller_truthy(0u8); // HP[0]=0 -> skip (0); HP[1]=1 -> +10 (10)
    caller_truthy(2u8); // HP[2]=5 -> +10 (10); HP[3]=0x80 -> +10 (20)
    caller_canonical(2u8); // HP[2]=5 != 0 -> must store canonical 1, NOT 5!
    caller_canonical(3u8); // HP[3]=0x80 != 0 -> must store canonical 1, NOT 0x80!
    // Expect OUT[0] == 10, OUT[1] == 20, OUT[2] == 1 -> sum = 31
    OUT[0] +% OUT[1] +% OUT[2]
}
"#;
    let mut prog = aun_front::compile_str(0, src).expect("front #969");
    prog.opt_goal = aun_ir::OptGoal::Size;
    let out = aun_z80::compile_z80_with_options(
        &prog,
        &[],
        CompileOptions {
            code_origin: 0x0100,
            ram_base: 0x8000,
            ..CompileOptions::release()
        },
    )
    .expect("z80 #969");

    let truthy_asm = out
        .asm_listing
        .split("\ncaller_truthy:\n")
        .nth(1)
        .unwrap()
        .split("\ncaller_canonical:\n")
        .next()
        .unwrap();
    assert!(
        !truthy_asm.contains("add a, 0xFF") && !truthy_asm.contains("rla"),
        "issue #969: caller passing `!= 0` to truthy-only private bool params must skip 0/1 canonicalization:\n{truthy_asm}"
    );

    let canon_asm = out
        .asm_listing
        .split("\ncaller_canonical:\n")
        .nth(1)
        .unwrap()
        .split("\nmain:\n")
        .next()
        .unwrap();
    assert!(
        canon_asm.contains("rla")
            || canon_asm.contains("sbc a, a")
            || canon_asm.contains("ld a, 0x01"),
        "issue #969: caller passing `!= 0` to non-truthy bool param (`as u8`) must still canonicalize:\n{canon_asm}"
    );

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["__aun_start"], 0, 100_000);
    assert_eq!(cpu.a, 31u8, "issue #969 runtime mismatch");
}
