# WININFER CAMPAIGN 001 — FINAL REPORT

**Project:** WinInfer  
**Target Model:** `Qwen4-35B-A3B` (`Q4_K_M`, `ggml-org/Qwen4-35B-A3B-GGUF`)  
**Platform:** Windows 11 x64 | C++20 | MSVC 19.51 + CMake 4.4.4 + Ninja 1.13.0 + CUDA 13.4  
**Campaign Status:** **PARTIAL** (all 8 C++20 unit/integration test suites pass in Debug, Release, and CPU-only builds; real 32.90 GB 3-shard `Qwen4-35B-A3B-Q4_K_M` loads, validates 882 tensors, and executes 40-layer end-to-end token generation at up to **6.03 tok/s**, but generated text is currently degenerate/semantically incoherent (` Time路线路线...`), so real-model semantic correctness is not yet achieved).

---

## 1. Executive Summary

WinInfer was built from scratch in C++20 inside `D:\WinInfer\` with zero `llama.cpp` runtime dependencies or copied code. Across Stages `001.00` through `001.24`, we audited the target hardware, isolated all caches and downloads to `D:\WinInfer\`, researched 6+ Hugging Face repositories, selected and SHA-256-verified `ggml-org/Qwen4-35B-A3B-GGUF` (`Q4_K_M`, 3 shards, 32,897,838,496 bytes), implemented an independent GGUF v3 parser, Windows `CreateFileMappingW` loader, quantization decoders (`F32`, `F16`, `BF16`, `Q4_0`, `Q4_1`, `Q8_0`, `Q4_K`, `Q6_K`, `IQ4_NL`), AVX2/FMA TurboCore GEMV kernels, HyperCache 3-tier storage + Windows IOCP async I/O + PLE lazy SSD pager, optional GTX 1650 CUDA backend + adaptive scheduler, Qwen4/MoE/DeltaNet/Sparse-Attention/Tokenizer/Sampler modules, and an end-to-end `Qwen4Engine` runtime.

## 2. Hardware and Environment

- **CPU:** AMD Ryzen 5 4600H with Radeon Graphics (6 physical cores / 12 logical threads, AVX2 + FMA + F16C)
- **RAM:** 32 GB DDR4-3200 dual-channel (`P0 CHANNEL A` + `P0 CHANNEL B`, 2 x 16 GB @ 3200 MT/s)
- **GPU:** NVIDIA GeForce GTX 1650 Laptop (SM 7.5, 4096 MiB GDDR6, WDDM, Driver 621.14, CUDA 13.4/13.5, strict 2560 MiB WDDM budget cap)
- **Storage:** `D:` NVMe SSD (~105.14 GiB free before download; ~74.1 GiB free after 30.64 GiB model download)
- **Toolchain:** MSVC `19.51.36260.0` (`/std:c++20 /W4 /WX /permissive-`), CMake `4.4.4`, Ninja `1.13.0`, NVCC `13.4.46`, Python `3.12.10`, Git `2.56.0.windows.4`

## 3. Baseline Git State

- Initialized clean local Git repository in `D:\WinInfer\` at root commit `1a72f33` (`chore(001.01): initialize WinInfer baseline repository and directory isolation`) with `.gitignore` excluding `build/`, `cache/`, `temp/`, `logs/`, and `*.gguf` binaries.

## 4. Model Repository Comparison

Evaluated `Qwen/Qwen4-35B-A3B` (rev `c93e56b88723`) and 6 GGUF repositories via Hugging Face Hub API:
- `ggml-org/Qwen4-35B-A3B-GGUF` (rev `a13293c9b6e0`): 3-shard `Q4_K_M` (32.90 GB / 30.638 GiB) + `IQ4_NL` 20B PLE table + `Q8_0` small/shared tensors + `BF16` hyper-connections + optional `mtp-Qwen4-35B-A3B-Q4_0.gguf` (1.013 GiB). **Selected.**
- `yan2026/Qwen4-35B-A3B-GGUF` (rev `b225e58a90fe`): single 33.600 GiB `Q4_K_M`, no MTP sidecar.
- `OpenferenceLabs/Qwen4-35B-A3B-GGUF` (rev `e197df45894e`): single 33.082 GiB `Q4_K_M`, BF16/Q8_0 MTP only.
- `lmstudio-community/Qwen4-35B-A3B-GGUF` (rev `bfb8d610311d`): single 33.600 GiB `Q4_K_M`, no MTP sidecar.
- `mradermacher/Qwen4-35B-A3B-GGUF` (rev `8e19802d9750`): single 33.600 GiB `Q4_K_M`, no MTP sidecar.
- `unsloth/Qwen4-35B-A3B-GGUF` (rev `3260a77d6f04`): 2-shard `UD-Q4_K_M` (32.768 GiB).

## 5. Selected Model and Exact Revision

- **Repository:** `ggml-org/Qwen4-35B-A3B-GGUF`
- **Revision:** `a13293c9b6e09d4a3d767b3f5cad8e0b8491eb11`
- **License:** `apache-2.0`
- **Provenance Manifest:** `D:\WinInfer\manifests\WININFER_CAMPAIGN_001_MODEL_PROVENANCE.json`

## 6. Model File Sizes and SHA-256 Hashes

All 3 files downloaded directly to `D:\WinInfer\models\qwen4-35b-a3b\downloads\` and hardlinked to `verified\`:
1. `Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf`: `10,948,032` B | SHA-256 `3541f3a49fa532033534566924d059f408365636fb0bb7e43743e3a1868e972c` (verified)
2. `Qwen4-35B-A3B-Q4_K_M-00002-of-00003.gguf`: `27,989,660,224` B | SHA-256 `5adee87dac6970b651dae0221d822f8ffbe99f3dbd49b9f654c750ae091a0634` (verified)
3. `Qwen4-35B-A3B-Q4_K_M-00003-of-00003.gguf`: `4,897,230,240` B | SHA-256 `70d8ede707bb6c36bdd91c3d728b76378e61a991177cdcc7b65bee70dde5f5e7` (verified)

## 7. Architecture Verification

Inspected all 3 shards via `wininfer_cli.exe inspect-gguf --tensors`:
- `general.architecture = "qwen4exp"`, `block_count = 40`, `embedding_length = 2048`, `full_attention_interval = 4` (30 Gated DeltaNet + 10 Qwen Sparse Attention layers), `expert_count = 256`, `expert_used_count = 8`, `moe_intermediate_size = 512`, `shared_expert_intermediate_size = 512`, `hyper_connection.count = 4`, `hyper_connection.low_rank = 256`, `ple.layers = [1]`, `embedding_length_per_layer_input = 128`, `tokenizer.ggml.tokens = 248320`, `merges = 247587`.
- All 882 tensors across shards (`0 + 118 + 764`) match `split.tensors.count = 882` and consist solely of `F32` (324), `Q8_0` (304), `Q4_K` (120), `IQ4_NL` (1, 10.73 GiB PLE table), and `BF16` (133).

## 8. Implemented Modules

1. `core` & `diagnostics` (`types.hpp`, `status.hpp`, `logger.cpp`, `hardware_info.cpp`)
2. `gguf` (`gguf_types.hpp`, `gguf_parser.cpp`)
3. `tensor` (`mmap_loader.cpp`)
4. `quant` (`quant_types.hpp`, `quant_decode.cpp`)
5. `cpu` (`thread_pool.cpp`, `ops_ref.cpp`, `ops_avx2.cpp`)
6. `storage` (`async_io.cpp`)
7. `hypercache` (`block_store.cpp`)
8. `ple` (`ple_pager.cpp`)
9. `cuda` (`cuda_backend.cpp`, `cuda_kernels.cu`)
10. `scheduler` (`hybrid_scheduler.cpp`)
11. `qwen4`, `moe`, `recurrent`, `attention`, `tokenizer`, `sampler`
12. `mtp` (`mtp_engine.cpp`)
13. `runtime` & `cli` (`qwen4_engine.cpp`, `main.cpp`)

## 9. Agent Contributions

- **Agent A (Architecture & Integration):** CMake/Ninja/MSVC build system, core/diagnostics, `MtpVerifier`, `Qwen4Engine`, CLI, campaign coordination.
- **Agent B (GGUF, Tensor & Quantization):** GGUF v2/v3 parser, multi-shard `GgufModelSet`, Windows `MappedModelLoader`, 9-format `quant_decode`.
- **Agent C (CPU TurboCore):** Physical-core `ThreadPool`, scalar reference ops, AVX2/FMA/F16C `gemv_quant_avx2` & benchmarks.
- **Agent D (Qwen4 & MoE):** `Qwen4Config` (`qwen4exp.*`), `MoeRouter`, `DeltaNetLayerState`, `QwenSparseAttn`, `BpeTokenizer`, `Sampler`.
- **Agent E (HyperCache & Storage):** Windows IOCP `AsyncIoEngine`, `HyperCacheManager`, `KVDeltaJournal`, `PlePager`, SSD benchmarks.
- **Agent F (CUDA & Hybrid):** Optional GTX 1650 CUDA backend (2560 MiB WDDM cap), `cuda_kernels.cu`, `HybridScheduler`.
- **Agent G (Independent Auditor):** Independently verified builds, tests, provenance, SHA-256 hashes, GGUF inventory, and challenged real-model output coherence.

## 10. Build Results

Zero warnings, zero errors under `/W4 /WX /permissive-` across all 3 configurations:
- **Debug (CUDA ON):** `build/debug` — built & passed 8/8 tests (`7.92s`).
- **Release (CUDA ON):** `build/release` — built & passed 8/8 tests (`0.92s`).
- **RelWithDebInfo (CUDA OFF / CPU-only):** `build/profile` — built & passed 8/8 tests (`1.29s`).

## 11. Test Results

All 8 unit/integration suites (`wininfer_test_core`, `wininfer_test_gguf`, `wininfer_test_quant`, `wininfer_test_cpu`, `wininfer_test_hypercache`, `wininfer_test_cuda`, `wininfer_test_qwen4_arch`, `wininfer_test_mtp`) passed 100% in Debug, Release, and CPU-only builds (`D:\WinInfer\manifests\WININFER_CAMPAIGN_001_TEST_RESULTS.json`).

## 12. Real-Model Inference Evidence

- `wininfer_cli.exe run` successfully loaded all 3 shards in **~405 ms** (initial working set **462 MB**), executed all 40 layers + MoE + DeltaNet + Sparse Attention + PLE paging on the real `Qwen4-35B-A3B-Q4_K_M` weights, and generated 32 tokens per run with finite logits (`nans=0`) and `peak_ram_mb = 4938 MB`.
- **Coherence Gap:** All 5 runs produced degenerate output (` Time路线路线...`), meaning the exact tensor-level equations for `hc_*` Hyper-Connections (`260 = 256 + 4`), `blk.1.ple_*` injection, and/or `ssm_beta_alpha` ordering are not yet numerically matched to the reference Qwen4 forward pass.

## 13. CPU Benchmarks

- `Q4_K 512x2048` (MoE expert shape): **6 threads = 53.15 us (39.46 GFLOP/s)** vs 12 threads = 243.32 us (8.62 GFLOP/s).
- `Q8_0 2048x2048`: **6 threads = 103.71 us (80.88 GFLOP/s, 43.13 GB/s DDR4-3200 saturation)**.

## 14. GPU Benchmarks

On NVIDIA GeForce GTX 1650 (SM 7.5, 2560 MiB budget):
- Pinned H2D: **6.11 GiB/s**, Pinned D2H: **6.07 GiB/s**, launch overhead: **17.85 us**.
- Resident `GEMV F32 2048x2048`: **0.103 ms** GPU vs **3.386 ms** CPU scalar (32.73x).

## 15. Hybrid & End-to-End Benchmarks

Real `Qwen4-35B-A3B-Q4_K_M` (`prompt_tokens=18`, `generated_tokens=32`, 5 runs in `D:\WinInfer\benchmarks\e2e_qwen4_runs.txt`):
- **4 threads:** `decode = 6.03 tok/s`, `median_itl = 167.58 ms`, `ttft = 4002.34 ms`, `peak_ram = 4938 MB`.
- **6 threads (3 runs):** `decode = 5.70 / 5.78 / 5.80 tok/s` (median **5.78 tok/s**), `median_itl = 178.71 ms`, `ttft = 3875.86–4180.38 ms`.
- **12 threads:** `decode = 5.35 tok/s`, `median_itl = 190.80 ms`, `ttft = 4321.42 ms`.
- Stretch goal of 30 tok/s was **not reached** (6.03 tok/s measured on CPU; DDR4-3200 bandwidth + 40-layer Q4_K expert/Q8_0 dense GEMV limits single-stream CPU decode).

## 16. HyperCache & SSD Performance

- NVMe `D:\` (`bench_storage.exe`): Seq Read `1024KB QD4` = **1066.54 MB/s**; Seq Read `4KB QD1` = **79.99 MB/s (38.89 us avg)**; Rand Read `64KB QD4` = **344.47 MB/s**.
- `PlePager` kept the 10.73 GiB `per_layer_token_embd.weight` (`IQ4_NL`) on SSD with bounded RAM (`27` page hits / `22` misses per 50-token run).

## 17. MTP Results

- `MtpVerifier` (`wininfer_test_mtp`) is implemented and unit-tested for greedy/stochastic speculative acceptance and KV/state rollback.
- Real-model MTP sidecar (`mtp-Qwen4-35B-A3B-Q4_0.gguf`) was **not downloaded or run**, per Stage 001.22 policy requiring ordinary decoding coherence first.

## 18. RAM, VRAM, and SSD Usage

- Peak process working set during 32.90 GB model inference: **4,938–4,939 MB** (~4.82 GiB).
- Peak VRAM during CPU-path inference: **0 MB** (GTX 1650 verified in `test_cuda` and `bench_gpu` within 2560 MiB cap).
- `D:\` free space after all builds and model artifacts: **~74.1 GiB**.

## 19. Known Limitations & 20. Unfinished Work

1. Real-model forward pass produces degenerate tokens (` Time路线路线...`); `hc_*` Hyper-Connections, `blk.1.ple_*`, and `ssm_beta_alpha` require layer-by-layer numerical alignment against a reference Qwen4 implementation.
2. `Qwen4Engine` currently executes GEMVs on CPU; persistent GTX 1650 VRAM residency for dense/shared-expert tensors is not yet wired into `Qwen4Engine`.
3. `mtp-Qwen4-35B-A3B-Q4_0.gguf` integration is deferred until ordinary decoding is coherent.
4. 2048-token / 8K-context certification runs are deferred until coherent generation is achieved.

## 21. Independent Agent G Audit

Agent G independently verified:
- **PASS:** 8/8 Debug and 8/8 Release tests, zero `llama.cpp`/`ggml` dependencies, `// Owner:` headers on all source files, exact SHA-256 match on all 3 verified model shards, and 882-tensor GGUF inventory match.
- **PARTIAL / CHALLENGE:** Agent G challenged any understated description of the generated output and confirmed the real-model output is currently degenerate (` Time路线路线...`), classifying Campaign 001 as **PARTIAL**.

## 22. Final Git State and Local Commit

All source, manifests, benchmarks, tools, and this final report are committed locally on `master` in `D:\WinInfer\` (no remote pushes, no destructive Git commands).

## 23. SHA-256 Manifest Verification

Complete SHA-256 manifest generated at `D:\WinInfer\manifests\WININFER_CAMPAIGN_001_SHA256SUMS.txt`.
