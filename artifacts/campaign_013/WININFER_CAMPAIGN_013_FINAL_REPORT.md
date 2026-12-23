# WININFER CAMPAIGN 013 — FINAL REPORT
## MoE Register-Blocked AVX2, Q8_0 Projection Acceleration, TDP-Aware CPU/GPU Scheduling & FlashLink SSD I/O Research

- **Project:** WinInfer (`D:\WinInfer\`)
- **Campaign:** 013 (Stages `013.00`–`013.24`)
- **Branch / Baseline Commit:** `master` @ `5423c58cad9f3c69ab36f599c87a2432ef63da76` (Campaign 012 final commit)
- **Model:** `ggml-org/Qwen4-35B-A3B-GGUF` (revision `a13293c9b6e09d4a3d767b3f5cad8e0b8491eb11`, Q4_K_M, 3 shards, `32,897,838,496` bytes)
- **MTP Sidecar:** `mtp-Qwen4-35B-A3B-Q4_0.gguf` (`1,087,188,640` bytes, SHA-256 `a0ffbc982c16e9a51d47a1cd71259ee1aef68bcf37f1435b1d6df23949e2ae57`)
- **Hardware:** Lenovo Legion 5 15ARH05 / 82B5 (AMD Ryzen 5 4600H 6C/12T AVX2/FMA/F16C, 32 GB DDR4-3200 dual-channel, NVIDIA GeForce GTX 1650 Laptop 4 GB GDDR6 SM 7.5 PCIe Gen 3 x8, 2 TB NVMe SSD, Windows 11 x64)
- **Build:** MSVC `19.51.36231` + CMake + Ninja, C++20 (`/W4 /WX /permissive-`)
- **Runtime Independence:** Zero `llama.cpp` or `ggml` runtime dependencies or copied code.

---

## 1. Executive Summary

Campaign 013 executed across all four workstreams:

1. **Workstream A — MoE Register-Blocked AVX2 (`moe_router.cpp`):**
   - Added zero-spill **`dot_q4k_q8k_2rows_m_tokens_avx2`** (`2` rows × `m_count <= 4` tokens, `<= 8` `__m256i` accumulators pinned in `ymm0..ymm7`, **3-CL prefetch `+0, +64, +128`** on both weight rows) for `cnt >= 2` routed experts in `run_moe_layer_batch`, and replaced scalar `silu_scalar` loops with **`cpu::swiglu_avx2`**.
2. **Workstream B — Q8_0 Projection Acceleration (`ops_avx2.cpp`):**
   - Hoisted token-1 `X` loads (`x1_0..x1_3`) outside the 4-row loop in `vec_dot_q8_0_4rows_m_tokens_avx2` (cutting `X` loads in half when `nt == 2`) and increased prefetch distance to `b + 4` (`+136 B`). Uses standard AVX2 FP32 FMA (no VNNI/dp4a claim).
   - On `534` tokens warm, **`dn_proj_ms` dropped `-4.7%` (`5,585.7 -> 5,323.7 ms`)**, **`prefill_hc_ms` dropped `-2.2%` (`2,223.7 -> 2,175.3 ms`)**, lifting CPU-only `534`-tok warm prefill to **`26.05 tok/s`** (**new CPU-only record**, up from C12 `25.71 tok/s`; cold **`25.47 tok/s`** vs C12 `25.04 tok/s`).
3. **Workstream C — TDP-Aware Adaptive CPU/GPU Scheduler (`hybrid_scheduler.hpp/.cpp`):**
   - Added `ExecutionPolicy::{CpuOnly, ForcedHybrid, Adaptive, Deterministic}`, parameterized `tdp_contention_penalty = 1.35`, `cpu_prefill_batch_threshold = 8`, `hysteresis_ops = 16`, and explicit decision reason telemetry (no fabricated hardware wattage telemetry).
4. **Workstream D — FlashLink Windows IOCP SSD Research (`flashlink_iocp_bench.txt`):**
   - Benchmarked Windows-native IOCP + `OVERLAPPED` on `D:\WinInfer\cache\hypercache` (no GPU-direct NVMe, no custom storage driver, no Hopper TMA):
     - **`4 KB` random read (`QD=1`):** `46.75 MB/s` (`71.16 us` avg / `131 us` p99)
     - **`64 KB` random read (`QD=1`):** `387.77 MB/s` (`128.02 us` avg)
     - **`256 KB` random read (`QD=1`):** `720.09 MB/s` (`226.38 us` avg)
     - **`1024 KB` random read (`QD=4`):** **`1,045.90 MB/s`** (`99.8%` of `1024 KB` sequential read **`1,047.74 MB/s`**, and **`22.4×` faster than `4 KB` random reads**).
   - Preserved as research evidence confirming request coalescing (`256 KB – 1 MB` IOCP batches at `QD = 1..4`) without destabilizing existing `KvBlockStore` or `PlePager`.

---

## 2. End-to-End Benchmark Matrix (`benchmarks/campaign_013/c13_matrix.txt`)

| Workload | Mode | Prompt Tok | Prefill (Cold / Warm) | Best TTFT | Decode (tok/s) | HC (ms) | DeltaNet (ms) | `dn_proj` (ms) | MoE (ms) | Peak RAM / VRAM |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `CTX_534_CPU_TILED4X8` | CPU-only | 534 | **25.47 / 26.05** | **20.50 s** | 8.71 / 9.15 | **2,175.3** | **6,025.8** | **5,323.7** | 10,321.9 | 15,189 / 0 |
| `CTX_2K2_CPU_TILED4X8` | CPU-only | 2,236 | 21.01 / 20.24* | 106.41 s | 4.44 / 5.07 | 12,581.4 | 33,079.4 | 28,915.3 | 45,900.2 | 16,139 / 0 |
| `CTX_4K4_CPU_TILED4X8` | CPU-only | 4,444 | 20.98* (cold) | 211.83 s | 5.27 | 24,748.8 | 64,070.7 | 55,607.8 | 88,408.3 | 16,182 / 0 |
| `CTX_8K0_CPU_TILED4X8` | CPU-only | 8,032 | 24.40 (cold) | 329.18 s | 5.62 | 35,028.8 | 96,460.2 | 84,653.6 | 137,469.0 | 16,482 / 0 |
| `SHORT_P3_UNIFIED_HYBRID_MTP` | Hybrid + MTP | 17 | **14.55 / 14.51** | **1.17 s** | **9.49 / 9.56** | 201.5 | 202.9 | 153.8 | 668.6 | 9,006 / 2,419 |

*\*Sustained laptop CPU thermal throttling occurred across all subsystems simultaneously (including untouched `hc_ms`) during the back-to-back 14-minute `2.2K–4.4K` CPU run; `8.0K` partially recovered to `24.40 tok/s`.*

---

## 3. Correctness, Audit & Limitations
- **Concurrent CTest:** Release CUDA ON **`13/13`** (`2.72s`), Debug CUDA ON **`13/13`** (`7.64s`), Profile CPU-only **`13/13`** (`4.36s`).
- **Semantic Parity:** `534`-tok (`<think>The user asks 2+2. Answer: 4.</think>4`), `4.4K` & `8.0K` (`<think></think>4`), `SHORT_P3_UNIFIED_HYBRID_MTP` (`<think></think># Recursive Factorial Function in Python`).
- **Limitations:** `30 tok/s` stretch target was not reached (`26.05 tok/s` achieved warm on `534` tokens CPU-only); `16K` was not re-run; physical DRAM counters and hardware TDP wattage APIs are unavailable in unprivileged Windows 11 user mode.
- **Recommended Campaign 014:** Investigate `Q8_0` integer quantization (`X -> Q8_0` per chunk) for `attn_qkv_gate` / `ssm_out` so DeltaNet projections use integer `maddubs`, and add a cooldown-paused thermal benchmark harness so multi-context runs compare identical boost clocks.
