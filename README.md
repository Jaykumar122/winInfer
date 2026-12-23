# WinInfer

WinInfer is a Windows-native inference runtime for Qwen-family GGUF models, with an optional local Rust desktop IDE. The runtime is written in C++20 and uses custom GGUF loading and CPU kernels; CUDA is optional. Model weights are not included in this repository.

## Features

- Custom GGUF parsing and quantized inference kernels, including AVX2/FMA CPU paths.
- Qwen4 model execution with sparse attention, DeltaNet, Mixture-of-Experts routing, and configurable KV caching.
- Optional CUDA acceleration and experimental backends, selected through runtime options.
- MTP speculative decoding, with additional experimental draft paths.
- `editor/`: a Rust desktop IDE with a local model host, agent tools, model management, syntax highlighting, extensions, and an interactive terminal.

Performance depends on the model file, hardware, build configuration, and enabled backends. See the campaign reports under the project directories for measurements and test details.

## Repository layout

- `source/` — C++20/CUDA runtime, CLI, public headers, and CTest suite.
- `editor/` — Rust workspace containing the IDE application, local host, and supporting crates.
- `rust_backend/` — Rust backend components used by the project.
- `tools/` — model inspection, download, and benchmarking utilities.
- `tests/` — project-level test assets and scripts.

Downloaded weights, generated build trees, caches, and local IDE state are intentionally excluded by `.gitignore`.

## Build the inference runtime (Windows x64)

Requirements: Visual Studio with the MSVC C++20 toolchain, CMake, Ninja, and optionally the CUDA Toolkit. Run from the repository root in a Developer PowerShell/Command Prompt:

```powershell
cmake -S source -B build/release -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build/release --parallel
ctest --test-dir build/release --output-on-failure
```

For a CPU-only build, add `-DWININFER_ENABLE_CUDA=OFF` to the configure command.

## Run the CLI

Use `wininfer_cli.exe --help` for all available commands and options. A typical run uses local GGUF model files:

```powershell
.\build\release\wininfer_cli.exe run `
  --model path\to\model-part-00001-of-00003.gguf `
  --model path\to\model-part-00002-of-00003.gguf `
  --model path\to\model-part-00003-of-00003.gguf `
  --no-cuda `
  --threads 6 `
  --prompt "Write a Python function to add two numbers." `
  --max-tokens 32
```

Useful runtime options include `--kv-cache-mode`, `--kv-compression`, `--moe-backend`, `--deltanet-backend`, `--indexer-backend`, `--prefill-stats`, `--moe-stats`, and `--kv-stats`.

## Run the IDE

The editor quick-start uses mock mode and does not require downloading a large model:

```powershell
pwsh -File editor/scripts/run-dev.ps1 -Mock
```

The IDE-specific architecture, model setup, agent tools, terminal, and keyboard shortcuts are documented in [`editor/README.md`](editor/README.md).

## Verify

Run the runtime tests after building:

```powershell
ctest --test-dir build/release --output-on-failure
```

Run the editor checks with:

```powershell
pwsh -File editor/scripts/check.ps1
```

## Models and local data

Model weights and downloaded model repositories are not committed. Configure the runtime or IDE to use model files available on your machine. Build output, temporary experiments, local IDE settings, downloaded extension bundles, and generated UI captures are ignored; source code and intentional documentation remain trackable.
