# Frozen MDXNT assembly reference

The regular benchmark never reads `bench/mdxnt/` or builds the assembly driver.
`mdxnt_reference.csv` stores a one-time local reference measurement for the
existing `run_both_scenarios` harness in `crates/aun-z80/tests/z80_e2e.rs`.
It is a long-term comparison target, separate from ordinary Aun history.

Captured 2026-12-01 from the existing local MDXNT checkout:

- Source revision: `25d82bd16d63f3fdcf05cc4f2a2d41804e7d040a`.
- Source: `src/mdxnt_drv_z80.s`, SHA-256
  `d659847f98ed077431369bb0af1ac7a801ad12a2aab60379f77ea108d26cd24e`.
- Existing object: `build/mdxnt_drv_z80.rel`, SHA-256
  `c8ebe2eea83686d4c5f7a5b86ca57a474cf1b410ced415c96398fdedc765bf07`.
- Local checkout origin was `/home/toyoshim/Work/bbb88/third_party/mdxnt`;
  no public upstream URL was established. This path is provenance only, never a
  runtime dependency. The checkout had an untracked Aun source file; the tracked
  assembly source was clean. The object was measured as found, not rebuilt, so
  its source-to-object correspondence is not independently established.
- Assembler: SDAS V02.00 + NoICE + SDCC mods.
- Linker: sdld V03.00/V05.40 + sdld.
- Existing mock HAL, linker and Z80 emulator from Aun revision
  `64c6ad001172dae4fb224ba3a1d641882494ef83` (compiler-side workspace edits do not
  affect execution of the prebuilt ASM object).

Measured reference: `_CODE` 4,028 B, RAM 439 B (`_DATA` 434 + `_INITIALIZED` 5),
FM+SSG scenario total 91,899 T-states. Stack is unknown and left blank, not zero.
The 5 B ROM initializer is outside `_CODE`, matching the existing code-area
convention. No assembled driver binary is vendored.

Observable output is represented by stable FNV-1a-64 (offset
0xcbf29ce484222325, multiplier 0x100000001b3), over these bytes in order:
final FM registers, FM register/value write pairs, per-tick SSG register arrays,
SSG register/value write pairs. The frozen hash is 8272128253492109308. Timing is
excluded from the hash. During capture, the existing E2E comparison also checked
full Aun/ASM snapshots for equality. Every tracking run checks Aun's hash against
the frozen value without accessing the external object.

Update this reference only as an explicit measurement change: identify source
and object, execute the same scenarios, check full output equivalence, record
sizes/timing/hash and provenance, then deliberately update the baseline. A new
reference must not silently replace the historical target.
