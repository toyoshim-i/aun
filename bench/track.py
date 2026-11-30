#!/usr/bin/env python3
"""Run deterministic Z80 workloads and save comparable, versioned measurements."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parent.parent
METRICS = ('code_bytes', 'ram_bytes', 'stack_bytes', 'tstates')

def command(*args):
    return subprocess.check_output(args, cwd=ROOT, text=True).strip()

def fingerprint(paths):
    h = hashlib.sha256()
    for path in sorted(paths):
        h.update(str(path.relative_to(ROOT)).encode()+b'\0'+path.read_bytes())
    return h.hexdigest()

def tool_version(tool):
    result = subprocess.run([tool], text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    return next((line.strip() for line in result.stdout.splitlines() if line.strip()), 'unknown')

def compiler_fingerprint():
    files = [p for p in (ROOT/'crates').rglob('*.rs') if 'tests' not in p.parts]
    return fingerprint(files+list((ROOT/'crates').glob('*/Cargo.toml'))+[ROOT/'Cargo.toml',ROOT/'Cargo.lock'])

def workload_fingerprint():
    workload_files = list((ROOT/'bench/kernels').glob('*.aun')) + [
        ROOT/'bench/kernels/vectors.tsv',*sorted((ROOT/'bench/suite').glob('*.aun')),
        ROOT/'bench/mdxnt_reference.csv',ROOT/'crates/aun-z80/tests/support/tracking_bench.rs',
        ROOT/'bench/track.py']
    # Only the emulator/HAL/scenario section affects measurement; unrelated tests do not.
    emulator_source = (ROOT/'crates/aun-z80/tests/z80_e2e.rs').read_text().split('fn z80_e2e_aun_mdxnt_driver_matches_mock_and_hand_asm')[0]
    return hashlib.sha256((fingerprint(workload_files)+emulator_source).encode()).hexdigest()

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT/'target/bench/latest.json')
    parser.add_argument('--baseline', type=Path, default=ROOT/'bench/baseline.json')
    parser.add_argument('--write-baseline', action='store_true', help='explicitly replace baseline with verified results')
    parser.add_argument('--max-regression', type=float, help='fail if any measured metric increases by more than this percent')
    args = parser.parse_args()
    if args.max_regression is not None:
        if not math.isfinite(args.max_regression) or args.max_regression < 0:
            parser.error('--max-regression must be finite and nonnegative')
        if not args.baseline.exists():
            parser.error('--max-regression requires an existing baseline')
    compiler_hash = compiler_fingerprint()
    workload_hash = workload_fingerprint()
    with tempfile.TemporaryDirectory(prefix='aun-bench-') as tmp:
        output = Path(tmp)/'results.csv'
        env = dict(os.environ, AUN_BENCH_CSV=str(output))
        subprocess.run(['cargo','test','--release','-p','aun-z80','--test','z80_e2e',
                        'tracking_bench::track_workloads','--','--ignored','--exact','--nocapture'],
                       cwd=ROOT, env=env, check=True)
        with output.open() as csv_file:
            rows = list(csv.DictReader(csv_file))
    if compiler_fingerprint() != compiler_hash:
        raise SystemExit('Compiler sources changed during measurement; rerun once edits are finished.')
    if workload_fingerprint() != workload_hash:
        raise SystemExit('Workloads or measurement code changed during measurement; rerun.')
    for row in rows:
        for key in (*METRICS, 'result'):
            row[key] = int(row[key]) if row[key] else None
    result = dict(schema=1, utc=datetime.now(timezone.utc).isoformat(),
                  revision=command('git','rev-parse','HEAD'),
                  dirty=bool(command('git','status','--porcelain')),
                  compiler_sha256=compiler_hash,
                  rustc=command('rustc','--version'),
                  sdasz80=tool_version('sdasz80'), sdldz80=tool_version('sdldz80'),
                  configuration='CompileOptions::release; origin=0x0100; RAM=0xC000; Z80 emulator; no wait states',
                  workload_sha256=workload_hash, rows=rows)
    baseline = None
    if args.baseline.exists():
        baseline = json.loads(args.baseline.read_text())
        if baseline.get('schema') != 1 or baseline.get('workload_sha256') != result['workload_sha256']:
            if not args.write_baseline:
                raise SystemExit('Workload/measurement definition changed; review and explicitly --write-baseline.')
            baseline = None
    old = {(r['case'],r['variant'],r['input']):r for r in baseline['rows']} if baseline else {}
    failed = False
    print('\ncase/variant/input                  CODE     RAM   STACK      T-states  changes from baseline')
    for row in rows:
        key = row['case'],row['variant'],row['input']
        prior = old.get(key)
        delta = ''
        if prior and row['variant'] != 'asm_reference':
            if prior['result'] != row['result']:
                raise SystemExit(f'Output mismatch against baseline: {key}')
            changes = []
            for metric in METRICS:
                now, before = row[metric], prior[metric]
                if now is None or before is None:
                    continue
                pct = (now-before)*100/before if before else (float('inf') if now else 0)
                if now != before:
                    changes.append(f'{metric} {now-before:+d} ({pct:+.2f}%)')
                if args.max_regression is not None and pct > args.max_regression:
                    failed = True
            delta = '; '.join(changes) or '='
        values = [str(row[m]) if row[m] is not None else '-' for m in METRICS]
        print(f"{'/'.join(key):35} {values[0]:>6} {values[1]:>7} {values[2]:>7} {values[3]:>13}  {delta}")
    if old and set(old) != {(r['case'],r['variant'],r['input']) for r in rows}:
        raise SystemExit('Baseline case set differs; review and explicitly --write-baseline.')
    # Long-term reference stays separate from ordinary per-case history.
    mdx = {r['variant']:r for r in rows if r['case']=='mdxnt'}
    print('\nMDXNT long-term target (Aun / fixed ASM):')
    for metric in ('code_bytes','ram_bytes','tstates'):
        a,b=mdx['aun'][metric],mdx['asm_reference'][metric]
        print(f'  {metric}: {a} / {b} ({100*a/b:.2f}%)')
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2)+'\n')
    if args.write_baseline and not failed:
        args.baseline.parent.mkdir(parents=True,exist_ok=True)
        args.baseline.write_text(json.dumps(result,indent=2)+'\n')
    print(f'\nSaved {args.output}')
    if failed:
        raise SystemExit('Regression threshold exceeded (see metric deltas above).')

if __name__ == '__main__':
    main()
