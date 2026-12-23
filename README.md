<div align="center">
  <h1>WinInfer</h1>
  <p><strong>A Windows-native inference runtime and local AI IDE.</strong></p>
  <p>Run quantized Qwen4 GGUF models with a custom C++20 engine, optional CUDA acceleration, and a Rust desktop workspace.</p>
  <p>
    <img alt="Platform: Windows x64" src="https://img.shields.io/badge/platform-Windows%20x64-0078D4?style=for-the-badge&logo=windows&logoColor=white">
    <img alt="Runtime: C++20" src="https://img.shields.io/badge/runtime-C%2B%2B20-00599C?style=for-the-badge&logo=cplusplus&logoColor=white">
    <img alt="IDE: Rust" src="https://img.shields.io/badge/IDE-Rust-CE412B?style=for-the-badge&logo=rust&logoColor=white">
    <img alt="CUDA: optional" src="https://img.shields.io/badge/CUDA-optional-76B900?style=for-the-badge&logo=nvidia&logoColor=white">
  </p>
  <p><a href="#features">Features</a> · <a href="#quick-start">Quick start</a> · <a href="#architecture">Architecture</a> · <a href="#project-map">Project map</a></p>
</div>

---

> **Model weights are not included.** WinInfer loads GGUF files already available on your machine.

## Features

| Inference runtime | Local IDE |
| --- | --- |
| Custom GGUF loading and quantized kernels | Rust desktop app with a local model host |
| AVX2/FMA CPU execution | Agent workspace tools with approval controls |
| Optional CUDA and experimental backends | Model browser, syntax highlighting, and extensions |
| Qwen4 attention, DeltaNet, MoE, and KV cache paths | Integrated terminal, editor, and Focus mode |
| MTP speculative decoding | Mock mode for a quick start without model downloads |

## Quick start

### Build the inference runtime

**Requirements:** Windows x64, Visual Studio with the MSVC C++20 toolchain, CMake, Ninja, and optionally the CUDA Toolkit. Run these commands from a Developer PowerShell at the repository root:

```powershell
cmake -S source -B build/release -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build/release --parallel
ctest --test-dir build/release --output-on-failure
```

For a CPU-only build, add `-DWININFER_ENABLE_CUDA=OFF` to the configure command.

### Launch the IDE

Mock mode starts the editor without requiring a large local model:

```powershell
pwsh -File editor/scripts/run-dev.ps1 -Mock
```

See [`editor/README.md`](editor/README.md) for the IDE architecture, model setup, agent tools, terminal, and keyboard shortcuts.

### Run a model

Point the CLI at local GGUF shards. Add the matching MTP sidecar if you want speculative decoding:

```powershell
.\build\release\wininfer_cli.exe run `
  --model path\to\model-part-00001-of-00003.gguf `
  --model path\to\model-part-00002-of-00003.gguf `
  --model path\to\model-part-00003-of-00003.gguf `
  --mtp path\to\mtp-model.gguf `
  --mtp-drafts 2 `
  --no-cuda `
  --threads 6 `
  --prompt "Write a Python function to add two numbers." `
  --max-tokens 32
```

Use `wininfer_cli.exe --help` to see all commands. Runtime options include `--kv-cache-mode`, `--kv-compression`, `--moe-backend`, `--deltanet-backend`, `--indexer-backend`, and the `--*-stats` diagnostics.

## Architecture

```mermaid
graph TD
    User --> IDE[WinInfer IDE]
    IDE --> Host[wininfer-host]
    Host --> CLI[wininfer_cli]
    User --> CLI
    CLI --> Runtime[C++20 inference runtime]
    Runtime --> CPU[AVX2 and FMA CPU kernels]
    Runtime --> CUDA[Optional CUDA backend]
    Runtime --> KV[RAM and SSD-backed KV cache]
```

## Project map

| Path | Purpose |
| --- | --- |
| `source/` | C++20 runtime, CUDA kernels, CLI, headers, and CTest suite |
| `editor/` | Rust IDE, local host, and supporting workspace crates |
| `rust_backend/` | Rust GGUF, quantization, and KV-cache backend |
| `tools/` | Model inspection, download, and benchmark utilities |
| `benchmarks/` | Reproducible benchmark inputs and summaries |
| `artifacts/`, `reports/` | Experimental results and validation records |

## Verify

```powershell
ctest --test-dir build/release --output-on-failure
cargo test --manifest-path editor/Cargo.toml --workspace
cargo test --manifest-path rust_backend/Cargo.toml
```

## Local data

Build output, model weights, downloaded repositories, local IDE state, temporary experiments, and installed extension bundles are not part of the source release. See [`.gitignore`](.gitignore) for the exact exclusions.
