# WinInfer app (`editor/`)

A Windows desktop app for coding with a model that runs on your own PC. It is written in Rust (`eframe`/`egui` on `wgpu`), with no browser or WebView.

## Build and start

You need Rust 1.80 or newer, Git, and the built runtime (`wininfer_cli.exe`, see the [main README](../README.md)). Node.js and Python are optional and let the app syntax-check code. Run from the repository root:

```powershell
cargo build --release --manifest-path editor/Cargo.toml
.\editor\target\release\wininfer-ide.exe            # or add a folder path
```

The app starts the local host (`wininfer-host`) by itself. No model is loaded until you press **Load**.

## Using it

1. Choose a folder (**Change folder…** or `Ctrl+O`). The agent's file tools stay inside it.
2. Pick a model and press **Load**.
3. Type a request. **Build** mode changes files; **Plan** mode only reads.

`Enter` sends and `Shift+Enter` adds a line. **Ctx** sends the file open in the editor with your message, and **Think** lets the model reason before it answers.

## The agent

The model can read, create, edit, rename and delete files, create folders, search the folder, check Git status and diffs, run PowerShell commands, and stage and commit with Git.

**Full access is on by default.** All of the above runs without asking, and commands are not limited to your folder. When you turn **Full** off:

- new files and edits wait for you to **Accept** or **Reject** them;
- commands, deletes, and Git stage/commit ask first;
- new folders and renames still happen immediately.

In **Settings → Agent & Safety** you can also let these exact commands run without asking: `cargo test --workspace`, `cargo test -p llm`, `cargo check --workspace`, and `cargo clippy --workspace --all-targets -- -D warnings`.

With Full access there are two safety nets:

- JavaScript, HTML, Python and JSON files the model writes are checked for syntax errors, and the model is asked to fix them. The code is not run, so errors that appear only while running can still slip through.
- Before the model rewrites a whole file, a copy goes to the `backups` folder (the last 200 are kept). Small edits and deletes are not backed up.

One request can use up to 32 tool calls with Full access, or 8 without.

### Steering, skills and commands

- **Steering:** Markdown files in `.kiro/steering/` or `.wininfer/steering/`, plus `AGENTS.md`, are added to the model's instructions. Files marked `inclusion: manual` are skipped.
- **Skills:** built-in skills, plus your own from `.kiro/skills/` or `.wininfer/skills/`. Turn them on with the **Skills** button or type `/skill-name`.
- **Commands:** `/fix`, `/explain`, `/test`, `/commit`.

## Screens

- **Chat:** conversations are saved and listed in the left sidebar.
- **Editor** (top right): view and edit **Code**, review **Changes**, manage **Files**, and use a real terminal under **Console**.
- **Models:** search Hugging Face, download GGUF files, and load or delete local models.
- **Settings:** appearance, agent access, and model options such as GPU, threads and context size.

**Not connected yet:** the Image, Video, 3D, Voice and Notifications screens can be opened and set up, but they do nothing.

## Keyboard shortcuts

| Keys | Action |
| --- | --- |
| `Ctrl+K` | New chat |
| `Ctrl+O` | Open folder |
| `Ctrl+P` | Go to file |
| `Ctrl+S` / `Ctrl+Shift+S` | Save / save all |
| `Ctrl+B` | Show or hide the sidebar |
| `Ctrl+J` or `` Ctrl+` `` | Terminal |
| `Ctrl+,` | Settings |
| `Ctrl+1` … `Ctrl+5` | Chat, Image, Video, 3D, Models |
| `Ctrl` with `+`, `-`, `0` | Code font size |

## Your data

Settings, saved chats (`chats.json`), file backups and logs are kept in `D:\WinInfer\editor` when the repository is there, otherwise in `%APPDATA%\WinInfer IDE`. Set `WININFER_IDE_HOME` to use another folder. The log `logs/agent-replies.log` records the model's replies.

## Code layout

| Crate | Purpose |
| --- | --- |
| `crates/app` | Desktop UI and agent |
| `crates/host` | Local HTTP server that runs `wininfer_cli serve` |
| `crates/llm` | Chat types, prompt format and host client |
| `crates/context` | Builds the prompt within the model's context size |
| `crates/models` | Local model scan and Hugging Face client |
| `crates/workspace` | File tree, safe file access, Git status and search |
| `crates/editor-core` | Text buffer with undo |
| `crates/syntax` | Syntax highlighting |
| `crates/wininfer-gguf` | Read-only GGUF file parser |

## Development

```powershell
cargo test --manifest-path editor/Cargo.toml --workspace
cargo clippy --manifest-path editor/Cargo.toml --workspace --all-targets -- -D warnings
```

Helper scripts in `editor/scripts/` assume the repository is at `D:\WinInfer`: `check.ps1` runs both commands above, and `run-dev.ps1 -Mock` starts the app with a mock model so you can try it without model files. It also tells Windows to run the app on the integrated GPU.

```powershell
powershell -ExecutionPolicy Bypass -File editor\scripts\run-dev.ps1 -Mock
```
