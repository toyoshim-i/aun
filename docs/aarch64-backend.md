---
id: aarch64-backend
title: AArch64 (aarch64) Linkable Module Backend Design
summary: 64-bit ARMv8-A codegen for macOS (Apple Silicon / Darwin) and Linux AArch64 linkable modules, x19-pinned Uchiguri state frames (StaticBss default and --context multi-instance mode), C99/C11 header generation, and built-in AArch64 VM.
category: guide
---
# Aun AArch64 Linkable Module Backend (`aun-aarch64`)

`aun-aarch64` targets **64-bit ARMv8-A (`target <name> : aarch64`)** to build zero-heap, linkable native modules callable from **C, C++, Rust, Objective-C, and Swift** on macOS (Apple Silicon) and Linux AArch64.

Following Aun's architecture/packaging separation, the target DSL declares only the CPU ISA (`aarch64` / `aarch64(armv8a)`), while the OS/object assembly dialect is selected via `--format`:

- **`--format darwin-s`** *(default for `aarch64`)*: Apple Silicon macOS Mach-O assembly (`_` symbol prefix, `__TEXT,__text`, `__TEXT,__const`, `__DATA,__data`, `.zerofill`, `adrp ...@PAGE` / `@PAGEOFF`).
- **`--format elf-s`**: Linux AArch64 ELF assembly (no `_` prefix, `.text`, `.rodata`, `.data`, `.bss`, `adrp` / `:lo12:`).

## 1. Memory Model: `x19`-Pinned *Uchiguri* State Frames

`aun-aarch64` preserves Aun's stack-frame-free, zero-heap *Uchiguri* layout on 64-bit platforms (`DataLayout { pointer_bytes: 8, slice_bytes: 16 }`):

- **Default (`StaticBss`)**: Places `__aun_ram` in `.data`/`.bss` (automatically zeroed/initialized by `dyld`/`ld.so` at load time). Exported `pub fn` AAPCS64 wrappers preserve `x19`/`x29`/`x30`, load `__aun_ram` via PIC `adrp` + `add` into `x19`, and keep the exact Aun C signature with no extra parameters.
- **Multi-Instance / Thread-Safe (`--context`)**: Emits no static `__aun_ram`. Each exported `pub fn` takes `void *ctx` in `x0` (`mov x19, x0`) and shifts user arguments to `x1..x7`/`w1..w7`. Also emits `void aun_state_init(void *ctx)` to zero the buffer and copy non-zero initializers from `.rodata`, allowing callers to allocate arbitrary independent instances on stack or heap with full thread safety.
- **Host Buffer Interop**: Host-allocated arrays and structs pass via `&T` / `&mut T` (64-bit pointers) for zero-copy reads/writes, while Aun's second-class reference rules statically forbid storing borrowed host pointers inside module state.

## 2. Building & Linking on macOS (Apple Silicon)

```bash
# Default static .bss mode -> emits target/aun/macos_aarch64_lib.{s,h}
aun build --release --format darwin-s examples/macos_aarch64_lib.aun
clang -arch arm64 -c target/aun/macos_aarch64_lib.s -o macos_aarch64_lib.o

# Multi-instance / thread-safe Context mode
aun build --release --format darwin-s --context examples/macos_aarch64_lib.aun
```

## 3. Verification

- Built-in AArch64 assembly VM (`crates/aun-aarch64/tests/support/aarch64_vm.rs`) places `.rodata`, `.data`/`.bss`, stack, and caller buffers above `0x0000_0001_0000_0000` (4 GiB) to catch any 32-bit pointer truncation, enforces 16-byte stack alignment and `x19` preservation, and verifies both Darwin and ELF outputs in both `StaticBss` and `Context` modes under `cargo test -p aun-aarch64`.
