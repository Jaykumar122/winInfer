<div align="center">
  <h1>WinInfer</h1>
  <p><strong>A Windows-native Qwen4 inference runtime and local AI coding app.</strong></p>
  <p>Custom C++20 inference · optional CUDA · Rust desktop app</p>
  <p>
    <img alt="Windows x64" src="https://img.shields.io/badge/platform-Windows%20x64-0078D4?style=for-the-badge&logo=windows&logoColor=white">
    <img alt="C++20" src="https://img.shields.io/badge/runtime-C%2B%2B20-00599C?style=for-the-badge&logo=cplusplus&logoColor=white">
    <img alt="Rust app" src="https://img.shields.io/badge/app-Rust-CE412B?style=for-the-badge&logo=rust&logoColor=white">
    <img alt="Optional CUDA" src="https://img.shields.io/badge/CUDA-optional-76B900?style=for-the-badge&logo=nvidia&logoColor=white">
  </p>
  <p>GGUF in → prompt tokens → model inference → streamed text out</p>
</div>

---

> Model weights are not included. Download GGUF files from the app's **Models** page, or use files you already have.

## What's included

| Runtime (`source/`) | Desktop app (`editor/`) |
| --- | --- |
| GGUF BPE tokenizer and Qwen4 execution | Chat with a local model that writes code in your folder |
| AVX2/FMA quantized CPU kernels | Agent tools for files, search, Git and terminal commands |
| Optional CUDA, KV cache tiers, and prefill batching | Code editor with syntax highlighting, file browser and terminal |
| Greedy, temperature, top-k, and top-p decoding | Model search, download, load and unload |
| Optional MTP/DFlash2 speculative decoding | Saved chats, and copies of files the model rewrites |

## Quick start

Requirements: Windows x64, Visual Studio with the MSVC C++20 toolchain, CMake, Ninja, Rust 1.80 or newer, Git, and optionally the CUDA Toolkit. Install Node.js and Python if you want the app to syntax-check the code it writes.

### 1. Build the inference runtime

Run from a Developer PowerShell at the repository root:

```powershell
cmake -S source -B build/release -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build/release --parallel
```

For a CPU-only build, add `-DWININFER_ENABLE_CUDA=OFF` to the configure command.

### 2. Build and start the app

```powershell
cargo build --release --manifest-path editor/Cargo.toml
.\editor\target\release\wininfer-ide.exe
```

Choose a folder, pick a model, press **Load**, and type what you want to build.

The app expects the repository at `D:\WinInfer`. If you cloned it somewhere else, set `WININFER_CLI` to the full path of your `wininfer_cli.exe`, and choose your model folder in **Settings → General**.

> **Full access is on by default.** The model can write and delete files and run PowerShell commands without asking. Commands run with your Windows permissions. Turn off **Full** in the chat box to review file changes and approve commands first.

See the [app guide](editor/README.md) for everything the app can do.

### Run a model from the command line

```powershell
.\build\release\wininfer_cli.exe run `
  --model path\to\model-part-00001-of-00003.gguf `
  --model path\to\model-part-00002-of-00003.gguf `
  --model path\to\model-part-00003-of-00003.gguf `
  --prompt "Explain how token generation works." `
  --max-tokens 128
```

Generation is greedy by default; add `--sample` to use the CLI sampling configuration. Use `wininfer_cli.exe --help` for model, KV-cache, prefill, and backend options.

## Prompt processing and token generation

The runtime turns a text request into model input, prefills that input into the context, then generates and decodes one token at a time. The app and CLI share the same GGUF tokenizer and inference engine.

```mermaid
graph TD
    Input[CLI prompt or app messages] --> Template[ChatML formatting or raw prompt]
    Template --> BPE[GGUF vocabulary and BPE merges]
    BPE --> IDs[Prompt token IDs]
    IDs --> Prefill[Chunked model prefill and KV context]
    Prefill --> Logits[Next-token logits]
    Logits --> Decode[Greedy or configured sampler]
    Decode --> Token[Generated token ID]
    Token --> Stop{EOS or token limit?}
    Stop -->|No| Logits
    Stop -->|Yes| Text[Decode token pieces and return text]
```

1. **Format the prompt.** The normal CLI path wraps a prompt in the Qwen ChatML user/assistant template. `--raw` skips this wrapper. The app's host serializes message roles into ChatML; when thinking is disabled it adds an empty think block, and marks the prompt raw so the runtime does not wrap it a second time.
2. **Tokenize from the model.** The BPE vocabulary, merge ranks, special-token IDs, and BOS/EOS IDs are loaded from GGUF metadata. Special strings such as `<|im_start|>` map directly to their token IDs; ordinary text is segmented and BPE-encoded. The runtime checks the prompt against the configured context length and limits generation to the remaining room.
3. **Prefill the context.** Prompt IDs are evaluated in chunks (or sequentially, depending on prefill settings) to populate the model's attention/KV state. Eligible requests can reuse an exact cached session prefix. The final prompt position produces the initial logits.
4. **Choose the next token.** Greedy decoding selects the highest logit. With CLI `--sample`, the current CLI config uses temperature `0.7`, top-k `20`, and top-p `0.8`; the sampler applies the configured repetition/presence penalties before selecting from the remaining distribution.
5. **Decode and continue.** The chosen ID is checked for EOS and the token limit, converted back to a text piece, and streamed to the caller. If generation continues, the model evaluates that token to produce the next logits.
6. **Optional speculative path.** When enabled for greedy generation, MTP or DFlash2 drafts candidate tokens. The target model verifies them; accepted tokens are committed and rejected state is rolled back.

## Benchmark device

The documented performance tests use this Windows 11 laptop configuration:

| Component | Specification |
| --- | --- |
| Laptop | Lenovo Legion 5 |
| CPU | AMD Ryzen 5 4600H, 6 cores / 12 threads (Zen 2) |
| System RAM | 32 GB DDR4-3200 |
| GPU | NVIDIA GTX 1650 Laptop, 4 GB GDDR6 (SM 7.5) |
| GPU memory bandwidth | `192.03 GB/s` peak |
| Graphics mode | Discrete-only in the Campaign 070 measurement; the AMD integrated GPU was not exposed to Windows |

A GPU design report recorded `3,296.75 MiB` of free VRAM for its test setup. Free VRAM is a point-in-time measurement and changes with Windows, display, and other applications; it is not a fixed device specification.

On a laptop with two GPUs, enable Hybrid (switchable) graphics so the integrated GPU draws the screen and the NVIDIA GPU keeps more memory free for the model.

## Performance and app memory

The supplied comparison reports faster prefill and decode for the newer verified tasks. The figures below describe inference performance, not editor rendering or typing latency.

| Workload | Metric | Previous baseline (`task-1052`) | New verified (`task-1408` / `1393` / `1351`) | Change |
| --- | --- | ---: | ---: | ---: |
| 1,508-token `top-5` (Fast, IDE default) | Prefill | `88.57 tok/s` (`17,026 ms`) | `123.54 tok/s` (`12,207 ms`) | `+39.5%` (`−4.82 s`) |
| 1,508-token `top-5` | Decode | `20.57 tok/s` (`99.6 ms` batch) | `19.45–22.01 tok/s` (`100.1 ms` batch, `39.2 ms` ITL) | `+7.0%` peak |
| 1,508-token `top-4` (Fastest) | Prefill | `96.50 tok/s` (`15,627 ms`) | `130.36 tok/s` (`11,568 ms`) | `+35.1%` (`−4.06 s`) |
| 1,508-token `top-4` | Decode | `13.97 tok/s` (incoherent) | `20.90 tok/s` (`62.5%` accept, coherent) | `+49.6%` |
| 1,508-token `top-8` (Exact) | Prefill | `73.41 tok/s` (`20,543 ms`) | `106.55–109.76 tok/s` (`13.7–14.2 s`) | `+45–50%` |
| 1,508-token `top-8` | Decode | `16.36 tok/s` (`119.1 ms` batch) | `17.65–17.96 tok/s` (`115.8 ms` batch) | `+9.8%` |
| Short (20-token) `top-4` | Decode | — (`26.20` at `71.8%` acceptance) | `24.50 tok/s` (`83.8 ms` batch, Run 2; `32.8 ms` ITL) | `ac = 0.044 ms` |
| 1,508-token MTP draft `ac` | Attention core | `1.754 ms/draft` | `0.418 ms/draft` | `4.20×` faster |
| 1,508-token `prefill_attn_ms` | Full-attention total | `1,954 ms` | `1,616–1,685 ms` | `−15%` |
| 1,508-token `verify_attn_ms` | Decode attention | `5.34 ms/token` | `4.82–4.99 ms/token` | `−9.7%` |

For long prompts, this means about **4.1–6.8 seconds less prefill time** before generation starts, depending on the sampling mode. Decode throughput improves by about `7–10%` for `top-5` / `top-8` and `49.6%` for the coherent `top-4` comparison (whose previous baseline was marked incoherent). These results do not measure editor typing, syntax highlighting, or UI drawing speed.

Campaign 070 measured `wininfer-ide.exe` at about **278.5 MB resident system RAM while idle**. Starting the app added about **75 MiB of dedicated GPU memory** on the measured GTX 1650 Vulkan setup. This is the app process alone; total RAM during inference also includes the model host and loaded model, and depends on the GGUF model, quantization, context/KV-cache size, and CPU/GPU offload settings.

See [verified performance and app footprint](docs/verified_performance.md) for measurement notes and provenance.

## Tests

```powershell
ctest --test-dir build/release --output-on-failure
cargo test --manifest-path editor/Cargo.toml --workspace
cargo clippy --manifest-path editor/Cargo.toml --workspace --all-targets -- -D warnings
cargo test --manifest-path rust_backend/Cargo.toml
```

## Project map

| Path | Purpose |
| --- | --- |
| `source/` | C++20 runtime, tokenizer, CUDA kernels, CLI, tests, and benchmarks |
| `editor/` | Desktop app, local model host, and supporting crates ([guide](editor/README.md)) |
| `rust_backend/` | Standalone Rust GGUF, quantization, and KV-cache code (not used by the app) |
| `tools/` | Generator for the tokenizer's Unicode tables |
| `docs/` | Performance notes |
