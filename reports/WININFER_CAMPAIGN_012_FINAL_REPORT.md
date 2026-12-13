# WININFER CAMPAIGN 012 — FINAL REPORT
## Q4_K Weight Prefetching, 4-Token Register-Blocked AVX2 GEMM & Projection Kernel Optimization

- **Project:** WinInfer (`D:\WinInfer\`)
- **Campaign:** 012 (Stages `012.00`–`012.24`)
- **Branch / Baseline Commit:** `master` @ `d2aaeaf2282c6f175b8ffbbd6020e33c36fa6622` (Campaign 011 final commit)
- **Model:** `ggml-org/Qwen4-35B-A3B-GGUF` (revision `a13293c9b6e09d4a3d767b3f5cad8e0b8491eb11`, Q4_K_M, 3 shards, `32,897,838,496` bytes)
- **MTP Sidecar:** `mtp-Qwen4-35B-A3B-Q4_0.gguf` (`1,087,188,640` bytes, SHA-256 `a0ffbc982c16e9a51d47a1cd71259ee1aef68bcf37f1435b1d6df23949e2ae57`)
- **Hardware:** Lenovo Legion 5 15ARH05 / 82B5 (AMD Ryzen 5 4600H 6C/12T AVX2/FMA/F16C, 32 GB DDR4-3200 dual-channel, NVIDIA GeForce GTX 1650 Laptop 4 GB GDDR6 SM 7.5 PCIe Gen 3 x8, driver `621.14`, CUDA `13.4`, 2 TB NVMe SSD, Windows 11 x64)
- **Build:** MSVC `19.51.36231` + CMake + Ninja, C++20 (`/W4 /WX /permissive-`)
- **Runtime Independence:** Zero `llama.cpp` or `ggml` runtime dependencies or copied code.

---

## 1. Executive Summary

Campaign 012 delivered a **major breakthrough in CPU prefill efficiency** on the Ryzen 5 4600H, setting **new all-time WinInfer prefill records at `2.2K`, `4.4K`, and `8.0K` contexts using zero GPU VRAM (`--no-cuda`)**:

1. **4-Token Register-Blocked AVX2 Microkernels (`ops_avx2.hpp/.cpp`):**
   - Implemented `gemm_quant_avx2_ex` with zero-spill `2x4` inner sub-tiles for `Q4_K` (`Tiled4x4`, `Tiled4x8`, `Tiled4x16`), `PrefetchPolicy` (`None`, `Conservative` `b+1` 2 CLs, `Moderate` `b+2` 3 CLs, `Aggressive` `b+4` L2 + `b+1` L1 3 CLs), and 16-float (`64B`) aligned row-group partitioning to eliminate `Y_batch` false sharing.
   - Because Phase I audits revealed that **`Qwen4-35B-A3B-Q4_K_M` uses `Q8_0` and `BF16` for HC & DeltaNet projections**, we also implemented **4-row register-blocked `Q8_0` and `BF16` microkernels** (`vec_dot_q8_0_4rows_m_tokens_avx2`, `vec_dot_bf16_4rows_m_tokens_reg_avx2`):
     - **`BF16 260x8192 M=32`**: `1,563.68 us` → **`564.96 us` (`2.77×`, `241.28 GFLOP/s`)**
     - **`BF16 8192x256 M=32`**: `2,805.31 us` → **`701.39 us` (`4.00×`, `191.36 GFLOP/s`)**
     - **`Q8_0 2048x4096 M=32`**: `9,841.37 us` → **`4,254.95 us` (`2.31×`)**
     - **`Q8_0 12288x2048 M=32`**: `10,833.91 us` → **`9,714.03 us` (`1.12×`)**
     - **`Q4_K 4096x2048 M=32`**: `4,191.15 us` (`Avx2`) → **`2,943.34 us` (`Tiled4x4`, `1.42×`)** / **`3,532.12 us` (`Tiled4x8`, `1.19×`)**
     - **`Q4_K 2048x2048 M=8` prefetch**: `2,013.70 us` (`None`) → **`397.66 us` (`Moderate`, `5.06×`)**
2. **Hyper-Connection & CUDA Batch GEMM Optimization (`qwen4_engine.cpp`, `cuda_backend.cpp`):**
   - Inlined `silu_token` inside `run_hc_mix_batch` (eliminating a full `ThreadPool` barrier per HC mix).
   - Refactored `CudaBackend::gemm_resident_batch_sync` to issue **1 H2D + async M-chunk launches + 1 D2H + 1 sync** (eliminating 3/4 of `cudaStreamSynchronize()` roundtrips when `batch_m=32`).
   - Added separate `dn_proj_ms` and `--- GEMM Kernel Stats ---` telemetry + CLI flags (`--gemm-backend`, `--gemm-prefetch`, `--gemm-stats`).
3. **Major Architectural Discovery — CPU-Only `Tiled4x8` Beats GTX 1650 Hybrid on Long Prefill:**
   - On `534` tokens (`--no-cuda` ablation), `Tiled4x8` dropped `prefill_hc_ms` from **`4,175.7 ms` (`Avx2`)** to **`2,496.6 ms` (`1.67×` faster)**, lifting cold prefill from **`20.33` to `23.43 tok/s` (`+15.2%`)**.
   - On `534` and `2.2K` warm runs, CPU-only `Tiled4x8` achieved **`25.71 tok/s`** (`hc = 2,223.7 ms`, **`2.31×` faster than C11 Hybrid `5,130.5 ms`**) and **`25.94 tok/s`** (`hc = 9,207.8 ms`, **`2.63×` faster than C11 Hybrid `24,186.8 ms`**) — beating the GTX 1650 Hybrid path (`14.40 tok/s` in C12 thermal state) because concurrent GPU load steals laptop TDP headroom from the CPU (`prefill_moe_ms` rose from `11,011 ms` to `15,544 ms` even though the GPU does not run MoE).

---

## 2. End-to-End Benchmark Matrix (`campaign_012/`)

| Workload | Mode / Backend | Prompt Tok | Prefill (Cold / Warm) | TTFT (Best) | Decode (tok/s) | HC (ms) | DeltaNet (ms) | MoE (ms) | Peak RAM / VRAM | Output |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `SHORT_P3_UNIFIED_HYBRID_MTP` | Hybrid + MTP | 17 | 9.70 / 14.07 | 1.21 s | 7.25 / 8.93 | 214.6 | 224.3 | 689.7 | 9,071 / 2,419 | `<think></think># Recursive Factorial Function in Python` |
| `CTX_534_HYBRID_AUTO` | Hybrid (`cuda`) | 534 | 15.28 / 14.40 | 34.96 s | 9.54 / 9.67 | 9,768.0 | 8,684.7 | 15,544.5 | 15,351 / 2,292 | `<think>The user asks 2+2. Answer: 4.</think>4` |
| `CTX_534_CPU_AVX2` | CPU `Avx2` (`--no-cuda`) | 534 | 20.33 | 26.26 s | 7.50 | 4,175.7 | 7,579.5 | 11,965.1 | 15,009 / 0 | `<think>The user asks 2+2` |
| `CTX_534_CPU_TILED4X8_ABLATION` | CPU `Tiled4x8` (`--no-cuda`) | 534 | 23.43 | 22.79 s | 8.42 | **2,496.6** | 7,003.5 | 11,011.1 | 14,992 / 0 | `<think>The user asks 2+2` |
| `CTX_534_CPU_TILED4X8` | CPU `Tiled4x8` (`--no-cuda`) | 534 | **25.04 / 25.71** | **20.77 s** | 9.05 / 8.46 | **2,223.7** | **6,313.5** | 10,170.6 | 15,216 / 0 | `<think>The user asks 2+2. Answer: 4.</think>4` |
| `CTX_2K2_CPU_TILED4X8` | CPU `Tiled4x8` (`--no-cuda`) | 2,236 | **25.93 / 25.94** | **86.21 s** | 5.40 / 5.68 | **9,207.8** | 26,566.4 | 37,966.5 | 16,040 / 0 | `<think>The user asks 2+2. Answer: 4.</think>4` |
| `CTX_4K4_CPU_TILED4X8` | CPU `Tiled4x8` (`--no-cuda`) | 4,444 | **25.67** (cold) | **173.12 s** | 5.50 | **18,359.7** | 52,354.2 | 72,676.1 | 16,178 / 0 | `<think></think>4` |
| `CTX_8K0_CPU_TILED4X8` | CPU `Tiled4x8` (`--no-cuda`) | 8,032 | **25.90** (cold) | **310.11 s** | 5.29 | **32,239.7** | 93,216.2 | 126,412.0 | 16,478 / 0 | `<think></think>4` |

### Comparison vs Campaign 011 Records
- **`2.2K` warm:** `25.05 tok/s` (C11 Hybrid) → **`25.94 tok/s` (C12 CPU-only, `+3.5%`, NEW RECORD)**
- **`4.4K` cold:** `23.95 tok/s` (C11 Hybrid) → **`25.67 tok/s` (C12 CPU-only, `+7.2%`, NEW RECORD)**
- **`8.0K` cold:** `23.48 tok/s` (C11 Hybrid) → **`25.90 tok/s` (C12 CPU-only, `+10.3%`, NEW RECORD)**

---

## 3. Correctness, Verification & Limitations
- **Unit & Parity Tests (`test_gemm_quant_q4k_tiled_parity`):** Passed across `Avx2`, `Tiled4x4`, `Tiled4x8`, `Tiled4x16`, `Reference`, all 4 prefetch policies, row sizes `{1,3,7,8,9,15,67,131}`, batch sizes `{1,2,3,4,5,7,8,9,17,32}`, plus `Q8_0`/`BF16` 4-row tiling (`max_abs < 1e-4f`, `cos_sim > 0.999999` vs `Avx2`).
- **Concurrent CTest (Final Run):** Release CUDA ON **`13/13`** (`2.58s`), Debug CUDA ON **`13/13`** (`7.30s`), Profile CPU-only **`13/13`** (`3.91s`). *(An earlier concurrent run hit one transient failure in Profile `wininfer_test_hypercache`; immediate rerun passed in `0.07s` and the final full concurrent run passed `13/13` on all 3 configs.)*
- **Model & Artifact Integrity:** All 4 GGUF/MTP SHA-256 digests verified unchanged. Zero `llama.cpp` or `ggml` runtime dependencies.
- **Honest Limitations:**
  1. The `30+ tok/s` stretch prefill goal was **not reached** (`25.67–25.94 tok/s` achieved across `534..8,032` tokens).
  2. Physical DRAM read/write counters are **unavailable** in user-mode Windows 11 without a privileged AMD Zen 2 UMC PMU driver; `GB/s` figures in `bench_cpu` are logical tensor bytes divided by wall time.
  3. `16.6K` and `32K` were not re-run in Campaign 012.
  4. Initial Phase I 7-agent audits ran in parallel; Phase II/IV edits were integrated directly by Coordinator after two parallel code-edit subagents hit HTTP `429` quota exhaustion.
- **Recommended Campaign 013:**
  1. Bring the Campaign 012 `4-row` register-blocking + `3-CL` prefetch design into **`moe_router.cpp`'s `run_moe_layer_batch`** (now **`40.8%–44.0%`** of prefill time) and **`Q8_0` integer `maddubs`/`dp4a`-style AVX2** for `attn_qkv_gate` & `ssm_out` (`dn_proj_ms` is **`26.5%`** of prefill time!).
  2. Make **CPU-only prefill** (or dynamic TDP-aware CUDA offloading) selectable in `Auto` when `batch_m >= 8` on laptop GPUs.
