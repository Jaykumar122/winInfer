# WinInfer IDE (`editor/`)

Pure Rust VS Code-inspired code editor frontend for **WinInfer** (`Qwen4-35B-A3B` Q4_K_M + MTP), built without Tauri or WebView2.

## Architecture

- **`crates/editor-core`**: UTF-8 text buffer, cursor/selection, grouped undo/redo, literal + regex find/replace (replace-all is 1 undo step).
- **`crates/syntax`**: Incremental line-state syntax highlighter (Rust, C/C++, Python, TOML, JSON, Markdown, plain fallback).
- **`crates/workspace`**: `.gitignore`-aware file tree scanner, UTF-8 safe I/O (refuses binary / >5 MiB), `git status --porcelain=v1 -z` parser, fuzzy finder.
- **`crates/wininfer-gguf`**: Read-only copy of WinInfer's zero-copy Win32 mmap GGUF parser (`rust_backend/` left untouched).
- **`crates/llm`**: Chat types, Qwen chat template formatter, SSE parser, HTTP/SSE `HostBackend` & `OpenAiCompatBackend`.
- **`crates/context`**: Deterministic prefix-cache-friendly repo context packer (`[system][repo map][pinned files][history][current file + question LAST]`, 12K token budget).
- **`crates/host` (`wininfer-host`)**: Local `127.0.0.1` HTTP/SSE daemon with bearer token auth supervising persistent `wininfer_cli serve` over stdin/stdout NDJSON.
- **`crates/app` (`wininfer-ide`)**: Pure Rust desktop UI (`eframe`/`egui` on `wgpu` `PowerPreference::LowPower`, isolated strictly inside `crates/app`).

> **UI stack note:** `eframe`/`egui` (`wgpu` low-power adapter) is used as the Campaign 069 fallback UI stack isolated inside `crates/app` so the editor builds reliably on Windows 11 x64 MSVC and stays off the GTX 1650 VRAM budget (`<= 50 MiB`).

## Local Agent Tools

The local model can request workspace file reads/searches, Git status/diffs, terminal commands, and Git stage/commit actions through explicit tool-call messages. File reads and edits are workspace-bounded; edits stay in the review queue. Terminal commands and Git writes require per-action approval. The **Auto tests** toggle opts into only these exact commands: `cargo test --workspace`, `cargo test -p llm`, `cargo check --workspace`, and `cargo clippy --workspace --all-targets -- -D warnings`. Tool calls are limited to eight per task, and tool output is capped before it is sent back to the model.

## Terminal & Extensions

The integrated terminal runs each submitted command from the workspace root using non-interactive PowerShell on Windows (or `sh` elsewhere); use **Open External Terminal** for an interactive shell. Each integrated command is a separate process, so shell variables and directory changes do not persist between commands.

Built-in WinInfer extensions and local manifest commands are supported. VSIX packages can be installed and their manifest contributions inspected, but extensions that require VS Code's JavaScript/TypeScript extension host are not executed by WinInfer yet.

## Quick Start (Mock Mode — no 30 GB model required)

```powershell
pwsh -File D:\WinInfer\editor\scripts\run-dev.ps1 -Mock
```

## Verification

```powershell
pwsh -File D:\WinInfer\editor\scripts\check.ps1
```

## Keyboard Shortcuts

- `Ctrl+S` — Save active tab
- `Ctrl+W` — Close active tab
- `Ctrl+P` — Quick Open fuzzy finder
- `Ctrl+F` / `Ctrl+H` — Find / Replace bar (supports regex + single-undo Replace All)
