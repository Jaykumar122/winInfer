# WinInfer IDE UI & Syntax Highlighter Decision (Campaign 070 Part 5d/5e)

## UI Stack: Keep `eframe`/`egui` vs Migrate to `gpui`

| Criterion | `eframe`/`egui` 0.31 (`wgpu`) | `gpui` |
|---|---|---|
| Windows 11 MSVC build | Compiles cleanly in <1 min (verified) | Heavy/unstable external dep graph |
| Isolation | Strictly isolated in `crates/app` | Would also live in `crates/app` |
| Idle CPU | Reactive repaint (only requests repaint during active SSE stream) | Event-driven |
| Adapter pinning | Explicit `native_adapter_selector` (`vendor != 0x10de`) | Less straightforward on dual-GPU Windows |
| Large-file rendering | Needs line virtualization for 50K-line files (v0.2) | Built-in virtualized lists |
| IME / complex text | Basic `TextEdit` | Stronger native shaping |

**Decision for C070:** Keep `eframe`/`egui` isolated in `crates/app`. Re-evaluate `gpui` only after real-engine `serve` sessions, prefill progress/warm snapshots, and virtualized editor rendering are complete.

## Line-State Syntax Highlighter Limitations & Tree-sitter Plan (Part 5e)

Current `crates/syntax` is a fast zero-dependency line-state tokenizer (`LineState { in_block_comment: bool }`).

**Known limitations:**
1. **Multi-line raw strings** (Rust `r#"..."#`, Python `"""..."""`) are not tracked across lines yet.
2. **Nested block comments** in Rust (`/* outer /* inner */ still comment */`) close on the first `*/`.
3. **No AST/structural symbols** (cannot power outline view, go-to-definition, or scope-aware folding).
4. **Preprocessor & lifetimes** (`'a`, `#include <...>`) fall back to plain/partial highlighting.

**Plan for tree-sitter (post-C070):**
1. Keep the `highlight_document` / `HighlightSpan` trait boundary in `crates/syntax` unchanged.
2. Add an opt-in Cargo feature `tree-sitter` bundling `tree-sitter-rust`, `tree-sitter-cpp`, `tree-sitter-python`, `tree-sitter-toml`, `tree-sitter-json`.
3. Feed incremental `TextBuffer` edit byte ranges into `tree.edit(...)` so re-parse stays `< 1 ms` on 50K-line files.
