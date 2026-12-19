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
