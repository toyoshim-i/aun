# Aun Language Support for VS Code

Syntax highlighting and Language Server Protocol (LSP) integration for [Aun](../../README.md).

## Features

- **Syntax Highlighting**: TextMate grammar covering Aun keywords, fixed-width integers (`u8`–`i32`), fixed-point (`q8_8`, `q10_6`, `fixed<Base, Frac>`), `bcd<N>`, saturating/wrapping operators (`+|`, `+%`, `as|`, `as%`, `as!`), `machine`/`state`/`transitions`, `target` DSL, attributes (`#[...]`), and `asm!`.
- **Real-time Diagnostics & Guides**: Connects to `aun lsp` for live type/borrow/state-machine diagnostics with rule codes (`E001`–`E009`, `O001`, `W001`), inline hints, Quick Fix for obsolete `#[smc]`, and a Code Action to open the embedded rule guide in a side Markdown preview.
- **Navigation**: Hierarchical Document Symbols (Outline), Go to Definition across files / `mod` / `include!` / `aun.toml`, and Hover cards for user declarations and built-in types/intrinsics.

## Prerequisites

Build and install the `aun` binary so `aun` is on your `PATH` (or configure `aun.server.path` in VS Code settings):

```bash
cargo install --path crates/aun-cli
```

## Installation (VSIX)

Package the extension and install it into VS Code:

```bash
cd editors/vscode
npm install
npx --yes @vscode/vsce package
code --install-extension aun-lang-0.1.0.vsix
```

To install only for a specific VS Code profile:

```bash
code --profile "<ProfileName>" --install-extension aun-lang-0.1.0.vsix
```

To uninstall:

```bash
code --uninstall-extension aun-lang.aun-lang
# or for a specific profile:
code --profile "<ProfileName>" --uninstall-extension aun-lang.aun-lang
```

## Development

```bash
cd editors/vscode
npm install
npm run compile
```

Then open `editors/vscode` in VS Code and press `F5` to launch an Extension Development Host.
