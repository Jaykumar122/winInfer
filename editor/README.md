# WinInfer IDE (`editor/`)

Pure Rust VS Code / Kiro-style IDE for **WinInfer** that runs the coding agent on a **local** model (`Qwen4-35B-A3B` Q4_K_M + MTP), built without Tauri or WebView2.

## Architecture

- **`crates/editor-core`**: UTF-8 text buffer, cursor/selection, grouped undo/redo, literal + regex find/replace (replace-all is 1 undo step).
- **`crates/syntax`**: Incremental line-state syntax highlighter driven by per-language specs: Rust, C/C++, Python, JavaScript/TypeScript, Java, C#, Go, Kotlin, Swift, PHP, Ruby, Lua, Dart, Shell, PowerShell, Batch, SQL, HTML/XML, CSS, YAML, TOML, JSON, Markdown. Also provides comment tokens and outline symbols.
- **`crates/workspace`**: `.gitignore`-aware file tree scanner, UTF-8 safe I/O (refuses binary / >5 MiB), `git status --porcelain=v1 -z` parser, fuzzy finder.
- **`crates/wininfer-gguf`**: Read-only copy of WinInfer's zero-copy Win32 mmap GGUF parser (`rust_backend/` left untouched).
- **`crates/llm`**: Chat types, Qwen chat template formatter, SSE parser, HTTP/SSE `HostBackend` & `OpenAiCompatBackend`.
- **`crates/context`**: Deterministic prefix-cache-friendly repo context packer (`[system][repo map][pinned files][history][current file + question LAST]`, 12K token budget).
- **`crates/host` (`wininfer-host`)**: Local `127.0.0.1` HTTP/SSE daemon with bearer token auth supervising persistent `wininfer_cli serve` over stdin/stdout NDJSON.
- **`crates/app` (`wininfer-ide`)**: Pure Rust desktop UI (`eframe`/`egui` on `wgpu` `PowerPreference::LowPower`, isolated strictly inside `crates/app`).

> **UI stack note:** `eframe`/`egui` (`wgpu` low-power adapter) is used as the Campaign 069 fallback UI stack isolated inside `crates/app` so the editor builds reliably on Windows 11 x64 MSVC and stays off the GTX 1650 VRAM budget (`<= 50 MiB`).

## Local model (load / unload)

The IDE starts the lightweight `wininfer-host` control daemon automatically (no model is loaded until you ask), so the model picker in the chat composer always lists local GGUF models from `D:\WinInfer\models`.

- **Load**: click **Load** next to the model picker (or pick a model in the picker, or `Models: Load Local Model` in the Command Palette).
- **Unload**: the same button turns into **Unload** once the model is ready (and **Loading…** cancels a load in progress). The status dot shows offline / loading / ready.
- **Manage / download**: picker → *Manage models* / *Browse Hugging Face…*.
- Chat: **Enter** sends, **Shift+Enter** inserts a newline.

## Local Agent Tools & steering

The local model can request workspace file reads/searches, Git status/diffs, terminal commands, and Git stage/commit actions through explicit tool-call messages. File operations are workspace-bounded. In **Act** mode with **Full access** enabled, file writes apply directly and terminal, delete, and Git write actions run without approval; otherwise generated file edits stay in the review queue and those higher-impact actions require approval. Folder creation and renames remain workspace-bounded. If a requested workspace change receives only narration or a malformed tool call, the IDE retries once; if a raw file write is cut off before its closing tag, the IDE asks the model to continue from the last generated character up to three times before reporting failure. After a tool runs, its result and continuation instruction are sent as one message. A repeated write or other mutation is skipped and the model is told so; after two such notices the task stops. The model edits existing files with `edit_file` or `<edit>` SEARCH/REPLACE blocks. `read_file` returns large files a page at a time (`start_line`), and tool output is sized to the context window. Earlier turns are sent unchanged so the engine can reuse its cache; bulky old messages are shortened only when the chat no longer fits. **Auto tests** permits only these exact commands: `cargo test --workspace`, `cargo test -p llm`, `cargo check --workspace`, and `cargo clippy --workspace --all-targets -- -D warnings`. Tool calls are limited to 32 per full-access task or eight otherwise.

**Steering (Kiro-compatible):** every Markdown file in `.kiro/steering/` (or `.wininfer/steering/`) plus `AGENTS.md` is added to the agent's system prompt. Files whose front matter says `inclusion: manual` are skipped. *Agent: Create Steering File* scaffolds `.kiro/steering/project.md`.

## Terminal

The **Terminal** panel is a real interactive terminal (Windows ConPTY via `portable-pty`, rendered from a `vt100` grid): shell state persists, ANSI/256/true colors, scrollback (mouse wheel), selection + copy (`Ctrl+Shift+C` / right-click), paste (`Ctrl+V`), resize, and multiple sessions. Profiles are detected automatically (PowerShell 7, Windows PowerShell, Command Prompt, Git Bash, WSL); set the default from the `▾` menu or *Terminal → Configure Default Profile*. IDE chords (`Ctrl+P`, `Ctrl+B`, `Ctrl+J`, `Ctrl+Shift+…`) keep working while the terminal has focus.

The **Tasks** tab keeps the captured, non-interactive runner used by agent tool calls (exit codes are fed back to the model).

## Run & tasks

- **F5 / Run button**: runs the project's Run task (detected), else the active file.
- **Ctrl+F5**: runs the active file in the terminal (Python, Node, TypeScript via `tsx`, Go, Java, Rust, C/C++, C#, Ruby, PHP, Lua, Dart, Shell, PowerShell, Batch, HTML in browser).
- **Ctrl+Shift+B**: build task. **Run Task…** lists tasks from `.vscode/tasks.json`, Cargo, npm/pnpm/yarn/bun scripts, Make, Go, .NET, Maven/Gradle, CMake and Python. *Configure Tasks* writes a `tasks.json` from the detected tasks.

## Extensions

Search and install from **Open VSX** (or install a local `.vsix`). What WinInfer applies natively:

| Contribution | Status |
|---|---|
| Color themes (`contributes.themes`) | Applied to the whole UI, syntax colors and terminal ANSI palette (*View → Color Theme*, *Preferences: Color Theme*, or **Set Color Theme** on the extension page). Persisted across restarts. |
| Snippets (`contributes.snippets`, `.vscode/*.code-snippets`) | Type the prefix + **Tab**, or *Edit → Insert Snippet…* (tab stops, placeholders, choices, variables). |
| Manifest / README / categories / icons | Shown on the extension page. |
| JavaScript/TypeScript extension code (`main`/`browser`: language servers, debuggers, webviews) | Installed but **not executed**: there is no Node.js extension host. |

Extensions are user-level (shared by all workspaces) under the IDE data directory (`WININFER_IDE_HOME`, the dev checkout, or `%APPDATA%\WinInfer IDE`).

## Menus & editing

Full menu bar: **File, Edit, Selection, View, Go, Run, Terminal, Help** (collapses into ☰ on narrow windows). The editor supports smart Enter auto-indent, auto-closing brackets/quotes with type-over, toggle line/block comment, move/copy/delete lines, indent/outdent, select next occurrence, go to bracket, go to symbol, back/forward navigation, next/previous problem, Save As, Auto Save, split editor and zoom. *Help → Keyboard Shortcuts Reference* lists every binding.

## Quick Start (Mock Mode — no 30 GB model required)

```powershell
pwsh -File D:\WinInfer\editor\scripts\run-dev.ps1 -Mock
```

## Verification

```powershell
pwsh -File D:\WinInfer\editor\scripts\check.ps1
```

`scripts\shot.ps1` / `scripts\ui.ps1` capture and drive the IDE window for visual QA.

## Keyboard Shortcuts (selection)

- `Ctrl+Shift+P` / `F1` — Command Palette · `Ctrl+P` — Go to File · `Ctrl+Shift+O` — Go to Symbol
- `Ctrl+S` / `Ctrl+Shift+S` / `Ctrl+Shift+Alt+S` — Save / Save All / Save As · `Ctrl+N` — New File · `Ctrl+W` — Close
- `Ctrl+/` — Toggle comment · `Alt+↑/↓` — Move line · `Shift+Alt+↑/↓` — Copy line · `Ctrl+Shift+K` — Delete line · `Ctrl+D` — Select next occurrence
- `Ctrl+F` / `Ctrl+H` — Find / Replace (regex + single-undo Replace All) · `Ctrl+Shift+F` — Find in Files
- `` Ctrl+` `` — Terminal · `` Ctrl+Shift+` `` — New Terminal · `F5` / `Ctrl+F5` / `Shift+F5` — Run project / Run file / Stop · `Ctrl+Shift+B` — Build
- `Ctrl+Shift+A` — Agent chat · `Ctrl+Shift+Space` — Agent Focus mode
