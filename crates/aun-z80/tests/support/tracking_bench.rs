//! Explicit benchmark entry point; shares the existing emulator without changing its tests.
use super::*;
use std::io::Write;

#[test]
#[ignore = "run with bench/run_bench.sh"]
fn track_workloads() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let output = std::env::var("AUN_BENCH_CSV").expect("set AUN_BENCH_CSV via bench/run_bench.sh");
    let opt_goal = match std::env::var("AUN_BENCH_OPT").as_deref() {
        Ok("size") => aun_ir::OptGoal::Size,
        _ => aun_ir::OptGoal::Speed,
    };
    let mut csv = fs::File::create(output).unwrap();
    writeln!(
        csv,
        "case,variant,input,code_bytes,ram_bytes,stack_bytes,tstates,result,wcet_tstates"
    )
    .unwrap();
    let vectors = fs::read_to_string(root.join("bench/kernels/vectors.tsv")).unwrap();
    for name in [
        "crc16",
        "sort",
        "matrix",
        "huffman",
        "parse",
        "physics",
        "score",
        "entity",
        "lifecycle",
        "scan",
        "cooldown",
        "walls",
        "range",
        "palette",
    ] {
        for variant in ["plain", "aun"] {
            let path = root.join(format!("bench/kernels/{name}_{variant}.aun"));
            let source = fs::read_to_string(&path).unwrap();
            let mut prog = aun_front::compile_str(0, &source)
                .unwrap_or_else(|e| panic!("{}: {e:?}", path.display()));
            prog.opt_goal = opt_goal;
            // Only setup and bench are exported. Private unused alternatives are removed.
            let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
                .unwrap_or_else(|e| panic!("{}: {e}", path.display()));
            let wcet =
                aun_z80::wcet::compute_wcet(&prog, &out.asm_listing, &out.symbols, &out.overlays);
            let wcet_csv = wcet
                .fn_wcet_tstates
                .get("bench")
                .map(|t| t.to_string())
                .unwrap_or_default();
            let bound = out.max_stack_bytes;
            let unresolved_dispatch = match (name, variant) {
                ("parse", "aun") => Some("Scanner_disp_feed"),
                ("entity", "aun") => Some("Actor_disp_step"),
                ("lifecycle", "aun") => Some("Channel_disp_on_exit"),
                _ => None,
            };
            if let Some(symbol) = unresolved_dispatch {
                assert!(bound.is_none());
                assert!(
                    out.stack_analysis
                        .unknowns
                        .iter()
                        .any(|u| u.symbol == symbol),
                    "expected {symbol} in {:?}",
                    out.stack_analysis.unknowns
                );
                assert!(out.stack_analysis.unknowns.iter().all(|u| {
                    u.reason
                        .contains("indirect target set has no proven contract")
                }));
            } else {
                assert!(
                    bound.is_some(),
                    "unexpected unresolved stack bound: {:?}",
                    out.stack_analysis.unknowns
                );
            }
            let stack_csv = bound.map(|n| n.to_string()).unwrap_or_default();
            for line in vectors
                .lines()
                .filter(|l| l.starts_with(&format!("{name}\t")))
            {
                let fields: Vec<_> = line.split('\t').collect();
                let seed: u16 = fields[1].parse().unwrap();
                let expected: u16 = fields[2].parse().unwrap();
                let mut cpu = Z80::new();
                let mut hal = MockHal::default();
                cpu.ram
                    [out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
                    .copy_from_slice(&out.resident_bin);
                // Internal whole-program ABI takes the first u16 in HL and returns it in HL.
                cpu.call(&mut hal, out.symbols["setup"], seed, 10_000_000);
                assert_stack_within_bound(
                    &cpu,
                    *out.stack_analysis
                        .function_bounds
                        .get("setup")
                        .expect("setup bound"),
                    &format!("{name}/{variant} setup"),
                );
                let cycles = cpu.call(&mut hal, out.symbols["bench"], 0, 10_000_000) - 4;
                if let Some(bound) = bound {
                    assert_stack_within_bound(&cpu, bound, &format!("{name}/{variant} bench"));
                }
                assert_eq!(cpu.sp, 0xF000, "{name}/{variant}: stack cleanup");
                assert_eq!(cpu.hl(), expected, "{name}/{variant} seed={seed}");
                writeln!(
                    csv,
                    "{name},{variant},{seed},{},{},{},{cycles},{},{wcet_csv}",
                    out.resident_bin.len(),
                    out.ram_bytes,
                    stack_csv,
                    cpu.hl()
                )
                .unwrap();
                eprintln!("{name}/{variant}/{seed}: {cycles} T");
            }
        }
    }
    // Preserve size tracking for the original exported-API samples as well.
    for name in ["sfx_dispatch", "game_tally", "entity_pool"] {
        let source = fs::read_to_string(root.join(format!("bench/suite/{name}.aun"))).unwrap();
        let mut prog = aun_front::compile_str(0, &source).unwrap();
        prog.opt_goal = opt_goal;
        let (asm, ram, stack) =
            compile_z80_sdasz80(name, &prog, CompileOptions::release()).unwrap();
        let tmp = TempDirGuard::new(name);
        let source_path = tmp.path.join("sample.s");
        let rel = tmp.path.join("sample.rel");
        fs::write(&source_path, asm).unwrap();
        assemble_sdasz80(&source_path, &rel);
        let code = code_area_size(&rel);
        let stack = stack
            .max_stack_bytes
            .map(|n| n.to_string())
            .unwrap_or_default();
        writeln!(csv, "{name},aun,code_only,{code},{ram},{stack},,,").unwrap();
    }
    track_mdxnt(&root, opt_goal, &mut csv);
}

/// The compiler's static stack bound is a guarantee, so the depth actually reached from the
/// `call` entry (return address included) must never exceed it.
fn assert_stack_within_bound(cpu: &Z80, bound: u16, what: &str) {
    let used = 0xF000 - cpu.min_sp;
    assert!(
        used <= bound,
        "{what}: used {used} B of stack, static bound is {bound} B"
    );
}

fn snapshot_hash(snapshot: &ScenarioSnapshot) -> u64 {
    // Stable FNV-1a over observable output, excluding cycle counts.
    let bytes = snapshot
        .regs_after_fm
        .iter()
        .copied()
        .chain(snapshot.writes_fm.iter().flat_map(|&(r, v)| [r, v]))
        .chain(
            snapshot
                .ticks_ssg_regs
                .iter()
                .flat_map(|r| r.iter().copied()),
        )
        .chain(snapshot.writes_ssg.iter().flat_map(|&(r, v)| [r, v]));
    bytes.fold(0xcbf29ce484222325u64, |h, b| {
        (h ^ u64::from(b)).wrapping_mul(0x100000001b3)
    })
}

fn track_mdxnt(root: &Path, opt_goal: aun_ir::OptGoal, csv: &mut fs::File) {
    let source = fs::read_to_string(root.join("bench/suite/mdxnt_drv.aun")).unwrap();
    let mut prog = aun_front::compile_str(0, &source).unwrap();
    prog.opt_goal = opt_goal;
    let (sdas, ram, stack) =
        compile_z80_sdasz80("mdxnt_tracking", &prog, CompileOptions::release()).unwrap();
    let tmp = TempDirGuard::new("tracking");
    let hal = tmp.path.join("hal.s");
    let hal_rel = tmp.path.join("hal.rel");
    fs::write(&hal, MOCK_HAL_ASM).unwrap();
    assemble_sdasz80(&hal, &hal_rel);
    let asm = tmp.path.join("driver.s");
    let rel = tmp.path.join("driver.rel");
    fs::write(&asm, sdas).unwrap();
    assemble_sdasz80(&asm, &rel);
    let code = code_area_size(&rel);
    let img = link_sdldz80(&tmp.path.join("driver"), &[&hal_rel, &rel]);
    let snapshot = run_both_scenarios(&mut DriverVm::from_image(img));
    let hash = snapshot_hash(&snapshot);
    // The fixed reference is checked in; never inspect a local external checkout here.
    let reference = fs::read_to_string(root.join("bench/mdxnt_reference.csv")).unwrap();
    let row: Vec<_> = reference.lines().nth(1).unwrap().split(',').collect();
    assert_eq!(
        hash,
        row[7].parse::<u64>().unwrap(),
        "MDXNT observable output changed"
    );
    let stack = stack
        .max_stack_bytes
        .map(|n| n.to_string())
        .unwrap_or_default();
    writeln!(
        csv,
        "mdxnt,aun,fm_ssg,{code},{ram},{stack},{},{hash},",
        snapshot.total_cycles
    )
    .unwrap();
    writeln!(csv, "{},", reference.lines().nth(1).unwrap()).unwrap();
}

fn code_area_size(rel: &Path) -> usize {
    let obj = fs::read_to_string(rel).unwrap();
    obj.lines()
        .find_map(|l| {
            let f: Vec<_> = l.split_whitespace().collect();
            (f.len() >= 4 && f[..3] == ["A", "_CODE", "size"])
                .then(|| usize::from_str_radix(f[3], 16).unwrap())
        })
        .unwrap()
}

/// #504: the second loop nest's outer countdown reuses the first loop's counter slot. Stepping
/// `ld hl, __aun_ram + N` to `dec hl` inside the fixed-point peephole loop hid that slot from
/// dead-store elimination, which then dropped the `ld (slot), 2` init (4 rounds instead of 2).
#[test]
fn issue504_lifecycle_kernel_keeps_outer_countdown_init() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let source = fs::read_to_string(root.join("bench/kernels/lifecycle_aun.aun")).unwrap();
    let prog = aun_front::compile_str(0, &source).unwrap();
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release()).unwrap();
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["setup"], 0, 10_000_000);
    cpu.call(&mut hal, out.symbols["bench"], 0, 10_000_000);
    assert_eq!(cpu.hl(), 56710);
}
