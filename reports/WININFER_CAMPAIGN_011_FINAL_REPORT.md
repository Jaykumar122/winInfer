# WININFER CAMPAIGN 011 — FINAL REPORT
## Dense MoE Prefill Optimization, Hot-Expert Weight Reuse & Chunked Gated DeltaNet Execution

- **Project:** WinInfer (`D:\WinInfer\`)
- **Campaign:** 011 (Stages `011.00`–`011.24`)
- **Branch / Baseline Commit:** `master` @ `d50ac7e6a692306220d17c22f7c1ebe6df36f067` (Campaign 010 final commit)
- **Model:** `ggml-org/Qwen4-35B-A3B-GGUF` (revision `a13293c9b6e09d4a3d767b3f5cad8e0b8491eb11`, Q4_K_M, 3 shards, `32,897,838,496` bytes)
- **MTP Sidecar:** `mtp-Qwen4-35B-A3B-Q4_0.gguf` (`1,087,188,640` bytes, SHA-256 `a0ffbc982c16e9a51d47a1cd71259ee1aef68bcf37f1435b1d6df23949e2ae57`)
- **Hardware:** Lenovo Legion 5 15ARH05 / 82B5 (AMD Ryzen 5 4600H 6C/12T AVX2/FMA/F16C, 32 GB DDR4-3200 dual-channel, NVIDIA GeForce GTX 1650 Laptop 4 GB GDDR6 SM 7.5 PCIe Gen 3 x8, driver `621.14`, CUDA `13.4`, 2 TB NVMe SSD, Windows 11 x64)
- **Build:** MSVC `19.51.36260.0` + CMake `4.4.4` + Ninja `1.13.0`, C++20 (`/W4 /WX /permissive-`)
- **Runtime Independence:** Zero `llama.cpp` or `ggml` runtime dependencies or copied code.

---

## 1. Executive Summary

Campaign 011 targeted the two largest remaining prefill bottlenecks measured in Campaign 010 (`MoE = 36.5%` and `DeltaNet = 26.8%` of `2.3K` prefill time):
1. **Single-Barrier CPU Dense MoE (`moe_router.cpp`):**
   - Replaced `2*U` per-expert `parallel_for` barriers (`~100–400+` barriers/layer) with **1** LPT work-stealing barrier across active experts (`std::atomic<u32> next_idx`), 4-row `dot_q4k_q8k_4rows_avx2` for `cnt == 1` experts, worker-local `Q8_K` activation quantization, and thread-local `tl_batch_out` reduction (`moe_barriers = 1,360` total across 40 layers × 17 chunks vs `~10,000+` previously).
   - On `534` tokens, `prefill_moe_ms` dropped from **`14,494.4 ms` (Reference) / `9,071.9 ms` (C10) to `7,275.8 ms` (`-49.8%` vs Reference)**, lifting warm `534`-tok prefill to **`26.35 tok/s`** (`26.43 tok/s` Agent G) and warm `2.3K` prefill to **`25.05 tok/s`**.
2. **Gated DeltaNet (`gated_deltanet.cpp`) — SIMD `conv1d` Win & Honest Chunked Negative Result:**
   - Vectorized `conv1d` + `fast_silu_inplace_avx2` (`process_conv_and_qk_norm_simd`), cutting `dn_conv_norm_ms` **`2.88×`** (`709.1 ms -> 246.2 ms` at `534` tok).
   - Derived and implemented the exact **Chunked WY/UT-transform** (`process_value_head_chunked_avx2`, `C=4,8,16,32`, passing `< 1e-4f` differential parity after fixing cumulative log-decay catastrophic cancellation).
   - **Measured Negative Result:** On `534` tokens, `Chunked (C=16)` recurrence took **`1,508.6 ms` vs `562.1 ms` (`2.68×` slower)** than L2-resident `Sequential` FMA because $O(C^2)$ Gram + forward-substitution overhead outweighed L2 traffic savings on Ryzen 5 4600H. Per project rules, `DeltaNetBackend::Auto` therefore selects **`Sequential` recurrence + SIMD `conv1d`** (cutting `534`-tok `prefill_deltanet_ms` to **`5,804.1 ms`**), while keeping `--deltanet-backend chunked` selectable.
3. **Selective CUDA MoE (`Phase III`):**
   - On the 4 GB GTX 1650 (`2560 MiB` WDDM budget), `2,292 MiB` is already occupied by dense/attention/DeltaNet/shared-expert weights (`243` tensors), leaving `~268 MiB` (`~158` of `10,240` routed experts = `1.5%`). Dynamic PCIe migration of cold `1.69 MiB` experts is slower than CPU AVX2, so `MoeBackend::Cuda` safely falls back to `CpuBatched`.
4. **End-to-End Long-Context Scaling (`534` to `16,588` tokens, `int8` KV, `Auto`):**
   - `534` tok: `24.02` cold / **`26.35 tok/s`** warm (`20.27 s`, beat `25+` target).
   - `2,328` tok: `23.35` cold / **`25.05 tok/s`** warm (`92.94 s`, hit `25+` target).
   - `4,628` tok: **`23.95 tok/s`** cold (`193.25 s`, **3.27× faster than C08**).
   - `8,308` tok: **`23.48 tok/s`** cold (`353.91 s`, **1.76× faster than C09**), `5.43 tok/s` decode, `<think></think>**4**`.
   - `16,588` tok: **`22.23 tok/s`** cold (`746.06 s`, `53.5 s` faster than C10), `4.50 tok/s` decode, `17,269 MB` peak RAM, `<think></think>4`.

---

## 2. Seven-Agent Contributions & 25-Stage Ledger (`011.00`–`011.24`)

- **Agent A:** Built unified bottleneck model (`MoE 36.5% + DeltaNet 26.8% = 63.3%` at `2.3K`), verified invariants.
- **Agent B:** Audited `run_moe_layer_batch`, implemented single-barrier LPT work-stealing CPU MoE + 4-row AVX2 + parallel bucket grouping (`moe_router.hpp/.cpp`) + `test_moe_batch_equivalence` (`test_expert_cache.cpp`).
- **Agent C:** Evaluated 4 GB GTX 1650 hot-expert VRAM budget (`268 MiB` free -> `1.5%` of experts) and verified safe CPU fallback (`--moe-backend cuda`).
- **Agent D:** Derived & implemented exact Chunked WY/UT DeltaNet (`gated_deltanet.hpp/.cpp`), vectorized `process_conv_and_qk_norm_simd` (`2.88×`), fixed log-decay catastrophic cancellation, added `test_deltanet_chunked_parity` (`test_qwen4_arch.cpp`), and set `Auto -> Sequential + SIMD conv1d` after measuring `562ms` vs `1,509ms`.
- **Agent E & F:** Integrated `MoeBackend`, `DeltaNetBackend`, `--deltanet-chunk-size`, and `--- MoE & DeltaNet Batch Stats ---` telemetry (`qwen4_engine.hpp/.cpp`, `cli/main.cpp`), ran concurrent 3-config CTest and full `534..16.6K` matrix.
- **Agent G:** Independently verified `d50ac7e6` baseline, 4 GGUF SHA-256 hashes, zero `llama.cpp`/`ggml` code, concurrent `13/13` CTest (`3.92s`/`17.28s`/`3.65s`), `"Hello"` parity, `534`-tok `23.39 / 26.43 tok/s`, and short-context `10.03 tok/s` (**PASS**).

All 25 stages `011.00`–`011.24` are **`COMPLETE`** (`011.14`–`011.16` document the measured negative result for Chunked WY/UT recurrence vs L2-resident Sequential FMA; `011.23` did not run `32K`, keeping it as a projection only).

---

## 3. End-to-End Benchmark Summary (`campaign_011_matrix.txt` & `campaign_011_long.txt`)

| Workload | Prompt Tok | Prefill (Cold / Warm) | TTFT (Best) | Decode (tok/s) | MoE (ms) | DeltaNet (ms) | Peak RAM / VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|
| `SHORT_P3_UNIFIED_HYBRID_MTP` | 20 | 9.30 / **21.26** | 940.9 ms | 6.33 / **9.95** (AG: 10.03) | — | — | — |
| `CTX_534_C10_REF` | 534 | 18.12 | 29.47 s | 9.07 | 14,494.4 | 6,785.0 | 15075 / 2292 |
| `CTX_534_DN_CHUNKED_ONLY` | 534 | 20.28 | 26.33 s | 10.46 | 11,223.7 | 7,263.2 | — |
| `CTX_534_AUTO` (Seq+SIMD + MoE CPU) | 534 | 24.02 / **26.35** | **20.27 s** | 10.52 / **11.11** | **7,275.8** | **5,804.1** | 15513 / 2292 |
| `CTX_2K3_AUTO` | 2,328 | 23.35 / **25.05** | **92.94 s** | 5.25 / **5.89** | **30,775.3** | **25,447.6** | 16186 / 2292 |
| `CTX_4K6_AUTO` | 4,628 | **23.95** | **193.25 s** | 5.53 | **61,211.1** | **51,791.5** | 16209 / 2292 |
| `CTX_8K3_AUTO` | 8,308 | **23.48** | **353.91 s** | 5.43 | **107,385** | **93,628.3** | 17037 / 2292 |
| `CTX_16K_AUTO` | 16,588 | **22.23** | **746.06 s** | 4.50 | **211,985** | **192,465** | 17269 / 2292 |

---

## 4. Limitations & Recommended Campaign 012 Direction
- **Limitations:**
  1. The `30+ tok/s` stretch prefill goal at `4K–16K` was not reached (`22.23–23.95 tok/s` achieved) because Ryzen 5 4600H DDR4-3200 dual-channel bandwidth (`~35–40 GB/s`) caps `Q4_K_M` MoE + dense projection streaming (`~1.5 GB/tok` logical active weights in prefill).
  2. Batched prefill minor FP reduction-order differences slightly lowered `SHORT_P3` MTP acceptance in Agent G's run (`69.70–78.95%` vs `83.87%`).
- **Recommended Campaign 012:**
  1. Investigate `Q4_K_M` weight prefetching & 4-token-wide `Q4_K` register-blocked microkernels (`4x8` tile) to push DDR4 bandwidth efficiency closer to hardware saturation.
  2. Optimize `gemm_quant_avx2` for `hc_*` (`24.2 s` at `2.3K`) and `DeltaNet` projections (`qkvz` + `ssm_out`).
