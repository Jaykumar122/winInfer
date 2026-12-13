# WinInfer

An independent, Windows-native **C++20** inference runtime built from scratch for **Qwen4-35B-A3B (Q4_K_M GGUF)**, engineered for consumer laptops with limited VRAM using **AVX2/FMA**, **optional CUDA**, **SSD-backed KV caching**, and **speculative decoding (MTP & experimental DFlash2)**.

No `llama.cpp` or `ggml` runtime dependency. Built with **MSVC + CMake + Ninja** (`/W4 /WX /permissive-`).

## Highlights

- **Independent GGUF Loader & Quantized Kernels:** Custom GGUF parser/validator, Q4_K × Q8_K AVX2/FMA matrix-vector and batched GEMM kernels (`b+0_HW` Zen 2 tuned), Q8_0 integer projections, and vectorized AVX2 SwiGLU.
- **Qwen4 Architecture Support:** Full 40-layer execution including Grouped Hyper-Connections (HC), Per-Layer Embeddings (PLE) with IQ4_NL lookup pager, Gated DeltaNet recurrence (sequential default + exact optional chunked WY/UT backend), Gated Sparse Attention with indexer, and Mixture-of-Experts (MoE) routing.
- **Deterministic Routed MoE:** Static round-robin LPT partitioning over sorted unique experts guarantees bit-consistent greedy output across runs on fixed thread counts.
- **Speculative Decoding:**
  - **MTP K=2 (Production Default):** Q4_0 Multi-Token Prediction sidecar running CPU-only (`0 MB` VRAM).
  - **DFlash2 (Experimental Opt-In):** 5-layer block-diffusion draft engine with live HC feature taps `{19, 23, 27, 31, 35}`, sliding-window context-KV cache, and causal EMA-adaptive block width.
- **3-Tier KV Cache Hierarchy:** Optional GPU VRAM / System RAM / NVMe SSD (Windows IOCP) paging with FP16/INT8 compression and pinned block views to protect against concurrent eviction.
- **Verified Reliability:** Full-generation `ThreadPool` barrier protocol and pinned `KvHierarchy` reads; **112/112** concurrent `ctest -j 4` passes across Release, Debug, and CPU-only Profile builds.

## Measured Performance (Reference Laptop)

Hardware: **Lenovo Legion 5 15ARH05** — AMD Ryzen 5 4600H (6C/12T Zen 2, AVX2/FMA/F16C), 32 GB DDR4-3200 dual-channel, NVIDIA GTX 1650 Laptop (4 GB GDDR6, SM 7.5), 2 TB NVMe SSD, Windows 11 x64.

| Workload (`--no-cuda --threads 6`) | Result | Notes |
|---|---:|---|
| Geography, MTP K=2 (peak) | **12.731 tok/s** | 100% draft acceptance, `p95_itl=92.96 ms`, `0 MB` VRAM |
| Python, MTP K=2 (peak) | **12.308 tok/s** | 100% draft acceptance, `median_itl=76.98 ms`, `0 MB` VRAM |
| Python, MTP K=2 (5-trial median, C031) | **11.455 tok/s** | 90.91% acceptance, `load ~490 ms`, `0 MB` VRAM |
| Python, MTP K=2 (5-trial median, C033) | **9.557 tok/s** | 100% deterministic (5/5 identical output), `p95_itl=135.12 ms` (-44.9%) |
| Python, Ordinary (peak) | **8.527 tok/s** | No speculative drafting, `0 MB` VRAM |
| Long-context Prefill (CPU-only, 534 tok) | **26.35 tok/s** | Tiled 4×8 AVX2 GEMM |

> Throughput varies with laptop thermal state and draft acceptance rate; all numbers above are measured end-to-end on the reference machine.

## Build (Windows x64)

Requirements: Visual Studio 2022/2026 (MSVC C++20), CMake, Ninja, and optionally the CUDA Toolkit.

```powershell
# Configure (from D:\WinInfer or your repo root, with vcvars64 active)
cmake -S source -B build/release -G Ninja -DCMAKE_BUILD_TYPE=Release

# Build
cmake --build build/release -j 8

# Run tests
ctest --test-dir build/release --output-on-failure -j 4
```

To build CPU-only without CUDA, pass `-DWININFER_ENABLE_CUDA=OFF` at configure time.

## Usage

Recommended production command (CPU-only MTP K=2, `0 MB` VRAM):

```powershell
.\build\release\wininfer_cli.exe run `
  --model path\to\Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf `
  --model path\to\Qwen4-35B-A3B-Q4_K_M-00002-of-00003.gguf `
  --model path\to\Qwen4-35B-A3B-Q4_K_M-00003-of-00003.gguf `
  --mtp path\to\mtp-Qwen4-35B-A3B-Q4_0.gguf `
  --mtp-drafts 2 `
  --no-cuda `
  --threads 6 `
  --prompt "Write a Python function to add two numbers." `
  --max-tokens 32
```

Other useful flags:
- `--kv-cache-mode ram-only|ssd-backed|hybrid|auto`
- `--kv-compression none|fp16|int8`
- `--moe-backend reference|cpu|cuda|auto`
- `--deltanet-backend sequential|chunked|auto`
- `--indexer-backend reference|avx2|cuda|auto`
- `--prefill-stats` / `--moe-stats` / `--kv-stats`

Run `wininfer_cli.exe --help` for the complete list of options.

## Repository Layout

- `source/` — C++20/CUDA inference engine, CLI, CMake configuration, and test suite
  - `include/wininfer/` & `src/` — core runtime, GGUF loader, AVX2/CUDA kernels, MoE, DeltaNet, sparse attention, KV hierarchy, MTP, DFlash2
  - `tests/` — unit, differential, concurrency, and architecture tests (16 CTest targets)
- `tools/` — helper scripts for model inspection, downloading, and thermal benchmarking

Model weights, build artifacts, caches, logs, and local benchmark reports are intentionally excluded via `.gitignore`.
