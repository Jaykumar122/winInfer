# WININFER CAMPAIGN 009 — FINAL REPORT
## Parallel Prefill Engine, Q4_K_M GEMM Optimization & Long-Context Execution

- **Project:** WinInfer (`D:\WinInfer\`)
- **Campaign:** 009 (Stages `009.00`–`009.24`)
- **Branch / Baseline Commit:** `master` @ `a453e25b738e7eb8100ad606b22463e16f768f90` (Campaign 008 final commit)
- **Model:** `ggml-org/Qwen4-35B-A3B-GGUF` (revision `a13293c9b6e09d4a3d767b3f5cad8e0b8491eb11`, Q4_K_M, 3 shards, `32,897,838,496` bytes)
- **MTP Sidecar:** `mtp-Qwen4-35B-A3B-Q4_0.gguf` (`1,087,188,640` bytes, SHA-256 `a0ffbc982c16e9a51d47a1cd71259ee1aef68bcf37f1435b1d6df23949e2ae57`)
- **Hardware:** Lenovo Legion 5 15ARH05 / 82B5 (AMD Ryzen 5 4600H 6C/12T AVX2/FMA/F16C, 32 GB DDR4-3200 dual-channel, NVIDIA GeForce GTX 1650 Laptop 4 GB GDDR6 SM 7.5 PCIe Gen 3 x8, driver `621.14`, CUDA `13.4`, 2 TB NVMe SSD, Windows 11 x64)
- **Build:** MSVC `19.51.36260.0` + CMake `4.4.4` + Ninja `1.13.0`, C++20 (`/W4 /WX /permissive-`)
- **Runtime Independence:** Zero `llama.cpp` or `ggml` runtime dependencies or copied code.

---

## 1. Executive Summary

Campaign 009 eliminated the major sequential and thread-pool barrier bottlenecks in WinInfer's prompt-processing pipeline, cutting **4,627-token prefill duration from `632 seconds` (`7.32 tok/s`) down to `311 seconds` (`14.87 tok/s`, 2.03× faster)** while boosting **4.6K decode throughput from `4.42 tok/s` to `6.01 tok/s` (+35.8%)** via `int8` KV RAM residency, enabling **8,308-token (`8.3K`) prefill & decode (`13.30 tok/s` prefill, `5.42 tok/s` decode, `85.02 MB` KV RAM)**, and preserving short-context decode (`11.42–11.49 tok/s` on `unified-adaptive + hybrid + MTP K=2`).

### Key Engineering Improvements
1. **CPU AVX2 `gemm_quant_avx2` Barrier Reduction (`ops_avx2.cpp`):**
   - Hoisted `pool.parallel_for_range(0, rows, ...)` outside the `m0 += 4` tile loop for `F32`, `BF16`, `Q8_0`, `Q4_0`, and `Q4_K` (reducing thread-pool barriers from `ceil(batch_m / 4)` to **1** per projection and keeping weight rows hot in cache across `m0` strips), and parallelized `quantize_row_q8_k_avx2` across `batch_m >= 4`.
2. **CUDA Batched `Q4_K` GEMM & Chunked Batch GEMM (`cuda_kernels.cu`, `cuda_backend.cpp`):**
   - Added `kernel_gemm_q4k_f32` (warp-per-row, 8-token `m0` register tiling) so `Q4_K` resident weights run in 1 kernel launch instead of `batch_m` synchronous `gemv_resident_sync` calls.
   - Fixed `gemm_resident_batch_sync` so `batch_m > kMaxBatchGemmM` (`8`) for `Q8_0`/`BF16`/`Q4_0` executes in chunks of `<= 8` via the fast batched kernels instead of falling back to `batch_m` single-token GEMVs. On `533` tokens (`batch=32`), this cut `prefill_hc_ms` from `13,521.6 ms` to `5,559.98 ms` (`2.43×` faster) and lifted `533`-tok prefill from `12.46` to `18.71 tok/s` (`22.49 tok/s` warm with `int8` KV).
3. **Gated DeltaNet Batched Prefill (`gated_deltanet.hpp/.cpp`):**
   - Implemented `deltanet_batch_mt`, running sequential `conv1d` + L2-norm across `m = 0..batch_m-1` into preallocated scratch buffers followed by **1** `pool.parallel_for(0, num_value_heads, ...)` barrier where each head worker loops over `m = 0..batch_m-1` with its recurrent matrix `S` hot in L1/L2 cache (preserving exact sequential state transitions). Cut `prefill_deltanet_ms` on `533` tokens from `12,683.3 ms` to `6,592.6 ms` (`1.92×` faster).
4. **Parallel Sparse Attention & Batched KV Writes (`qwen_sparse_attn.hpp/.cpp`, `kv_hierarchy.hpp/.cpp`):**
   - Implemented `KvHierarchy::append_batch` (1 mutex acquisition per `batch_m` tokens) and `qwen_sparse_attention_batch` (parallel QK-Norm/RoPE across `batch_m`, parallel indexer scoring for `active_seq_len >= 256`, head-parallel GQA for `n_selected >= 128`, exact causal masking `<= start_pos + m`). Cut `prefill_attn_ms` on `533` tokens from `7,085.7 ms` to `2,924.6 ms` (`2.42×` faster).
5. **Prefill Profiling, `--prefill-*` CLI & `--prompt-file` (`qwen4_engine.hpp/.cpp`, `cli/main.cpp`):**
   - Parallelized `run_hc_mix_batch` / `run_hc_combine_batch`, wired `deltanet_batch_mt` and `qwen_sparse_attention_batch` (preserving per-token MTP checkpoint capture when `save_mtp_checkpoints=true`), added `--prefill-mode`, `--prefill-batch-size`, `--prefill-threads`, `--prefill-gpu-budget`, `--prefill-kv-precision`, `--prefill-stats`, and `--prompt-file`.

---

## 2. Seven-Agent Contributions & Stage Ledger (`009.00`–`009.24`)

- **Agent A (Profiling & Dependency Analysis):** Audited `forward_tokens_batch`, identified the `--profile` prefill instrumentation gap and the 5 primary bottlenecks (`ops_avx2`, `cuda_backend`, `gated_deltanet`, `PLE`, `qwen_sparse_attn`).
- **Agent B (Q4_K_M GEMM):** Hoisted `pool.parallel_for` in `gemm_quant_avx2`, added parallel Q8_K quantization, implemented `kernel_gemm_q4k_f32` + differential tests (`test_cpu.cpp`, `test_cuda.cpp`).
- **Agent C & Agent E (Parallel Attention & KV Batching):** Implemented `KvHierarchy::append_batch` (`test_kv_hierarchy.cpp`) and `qwen_sparse_attention_batch` (`qwen_sparse_attn.hpp/.cpp`).
- **Agent D (DeltaNet Optimization):** Implemented `deltanet_batch_mt` (`gated_deltanet.hpp/.cpp`) + `test_deltanet_batch_parity` (`test_qwen4_arch.cpp`).
- **Agent F (Runtime & Scheduler):** Integrated parallel HC, `deltanet_batch_mt`, `qwen_sparse_attention_batch`, prefill `--profile` breakdown, `--prefill-*` CLI flags, and `--prompt-file` (`cli/main.cpp`), plus chunked CUDA batch GEMM fix (`cuda_backend.cpp`).
- **Agent G (Independent Auditor):** Independently verified `a453e25b` baseline, 4 GGUF SHA-256 hashes, zero `llama.cpp`/`ggml` code, `13/13` CTest (Release/Debug/Profile), `"Hello"` parity, `533`-tok `1.96×` speedup (`10.32 -> 20.18 tok/s`), short-context `11.49 tok/s`, and `4.6K`/`8.3K` logs (**PASS**).

All 25 stages `009.00`–`009.24` are **`COMPLETE`** (`009.21` notes `16K` and `32K` were not executed because `O(N^2)` CPU sparse-indexer scoring already takes `291.9 s` at `8.3K`, projecting `~30+ min` at `16K` and `~100+ min` at `32K`).

---

## 3. Benchmark Matrix Summary (`campaign_009_matrix.txt` & `campaign_009_8k.txt`)

| Workload / Mode | Prompt Tok | Prefill (Run 1 / Warm) | TTFT (Warm) | Decode (Run 1 / Warm) | Peak RAM / VRAM (MB) | Output |
|---|---:|---:|---:|---:|---:|---|
| `SHORT_P3_UNIFIED_HYBRID_MTP` (`auto`) | 20 | 10.51 / **21.03** tok/s | 951.1 ms | 8.99 / **11.42** tok/s | 11620 / 2088 | Python fn |
| `SHORT_P3_RAM_INT8_PARALLEL` (`b=32`) | 20 | 11.98 / **22.21** tok/s | 900.6 ms | 9.27 / **11.07** tok/s | 10721 / 2292 | Python fn |
| `CTX_128_INT8_PARALLEL` (`b=32`) | 142 | 18.05 / **23.18** tok/s | 6.13 s | 9.10 / **12.08** tok/s | 13353 / 2292 | `<think></think>**4**` |
| `CTX_533_FP16_SEQUENTIAL` (`b=1`) | 533 | 10.37 tok/s | 51.39 s | 9.17 tok/s | 15075 / 2292 | `...Answer: 4.</think>4` |
| `CTX_533_INT8_PARALLEL32` (`b=32`) | 533 | 20.06 / **22.49** tok/s | 23.70 s | 10.06 / **10.86** tok/s | 15117 / 2292 | `...Answer: 4.</think>4` |
| `CTX_1K_INT8_PARALLEL32` (`b=32`) | 1,062 | 19.99 / **21.41** tok/s | 49.61 s | 8.24 / **9.05** tok/s | 15642 / 2292 | Coherent |
| `CTX_2K_INT8_PARALLEL32` (`b=32`) | 2,327 | 16.87 / **17.45** tok/s | 133.32 s | 5.83 / **6.29** tok/s | 16014 / 2292 | `...Answer: 4.</think>4` |
| `CTX_2K_HYBRID_FP16_32MB_P32` | 2,327 | 12.75 / **12.88** tok/s | 180.73 s | 4.15 / **4.30** tok/s | 16024 / 2292 | Coherent |
| `CTX_4K6_FP16_PARALLEL32` (`b=32`) | 4,627 | 9.71 / **9.80** tok/s | 471.97 s | 4.19 / **4.43** tok/s | 16291 / 2292 | Coherent |
| `CTX_4K6_INT8_PARALLEL32` (`b=32`) | 4,627 | **14.87 tok/s** (2.03× C08) | **311.07 s** | **6.01 tok/s** (+35.8% C08) | 16245 / 2292 | `...Answer: 4.</think>4` |
| `CTX_8K_INT8_PARALLEL32` (`b=32`) | 8,308 | **13.30 tok/s** | **624.54 s** | **5.42 tok/s** | 16745 / 2292 | `<think></think>**4**` |

---

## 4. Limitations & Recommended Campaign 010 Direction
- **Limitations:**
  1. At `8,308` tokens, `prefill_attn_ms` (`291.9 s`, `46.7%` of total `624.5 s` TTFT) is dominated by `O(N^2)` CPU sparse-indexer dot-product scoring (`indexer_k_cache`) and single-token-at-a-time causal loop inside `qwen_sparse_attention_batch`.
  2. `test_qwen4_arch.cpp:970` uses a fixed temp dir (`D:\WinInfer\temp\test_qwen4_attn_kv`), so concurrent `ctest` runs across multiple build trees can collide (passes `13/13` solo in Release `3.54s`, Profile `3.45s`, Debug `16.33s`).
- **Recommended Campaign 010:**
  1. Vectorized/GEMM-batched sparse indexer scoring (`Q_idx @ K_idx^T` as a single `gemm_f32` or CUDA kernel across `batch_m` tokens) to cut `8K–32K` `prefill_attn_ms` by 4–8× and unlock practical `16K–32K` prefill.
  2. Batched `PLE` I/O and projections across `batch_m`, plus per-PID/unique temp directory in `test_qwen4_arch.cpp`.
