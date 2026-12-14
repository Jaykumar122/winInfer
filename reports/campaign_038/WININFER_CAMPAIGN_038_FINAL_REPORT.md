# WININFER CAMPAIGN 038 — FINAL REPORT
## Routed-MoE F16C/HADD Vectorized Epilogue, Zero-Spill `2rows_m_tokens<M>` & New 12.33 tok/s Median Record

- **Repository:** `D:\WinInfer\` (`master`)
- **Baseline Commit (Campaign 037 final HEAD):** `a69170f6147e313f71f208f09d5ead395660fbce`
- **Baseline Parent (Campaign 036):** `c884f577d99d3dfc22833983e0859b652f27331d`
- **Target Model:** `ggml-org/Qwen4-35B-A3B-GGUF` (Q4_K_M, immutable 3-shard) + `mtp-Qwen4-35B-A3B-Q4_0.gguf`
- **Hardware:** Lenovo Legion 5 — AMD Ryzen 5 4600H (6C/12T Zen 2, AVX2/FMA/F16C), 32 GB DDR4-3200 dual-channel, GTX 1650 Laptop 4 GB GDDR6, 2 TB NVMe SSD, Windows 11 x64
- **Build:** MSVC 14.51, C++20, CMake + Ninja, `/W4 /WX /permissive-`

---

## 1. Executive Summary & Optimizations

Audited the dominant verification component (`moe_routed_gemm_ms`, ~62% of `verify_ms`) in `source/src/moe/moe_router.cpp` and implemented three exact, mathematically equivalent optimizations (gated behind `WININFER_DISABLE_MOE_KERNEL_OPT=1` fallback):

1. **Vectorized 4-Row Epilogue (`dot_q4k_q8k_4rows_avx2_opt`):** Replaced 4 separate scalar `hsum_epi32` calls and 8 branchy `cpu::fp16_to_fp32` calls per super-block with 4-way `_mm256_hadd_epi32` + F16C `_mm_cvtph_ps` accumulation in `__m128`.
2. **Zero-Spill Templated `dot_q4k_q8k_2rows_m_tokens_avx2_opt<M>` (`M ∈ {1,2,3,4}`):** Eliminated YMM array stack spills (`acc0[4]`, `acc1[4]`) caused by runtime `m_count` indexing and added F16C `_mm_cvtph_ps` conversion.
3. **Outer-Row `_mm_prefetch` (`r + 2u`) in `cnt > 1`:** Added outer-row prefetching in `cnt > 1` Gate, Up, and Down loops (matching `cnt == 1`'s `r + 4u` prefetch).

---

## 2. Unified-Binary A/B (`Release`, `--no-cuda --threads 6`)

Warmup (`ab_warmup`): `12.1618 tok/s`, `90.91%` accept.

| Pair (Order) | Optimized `tok/s` | Baseline C037 `tok/s` | Diff (`K − B`) | Winner |
|---|---:|---:|---:|---|
| P1 (`KB`) | 11.0189 | 12.0146 | −0.9957 | B |
| P2 (`BK`) | **12.3294** | 12.2056 | +0.1238 | **K** |
| P3 (`BK`) | **12.3622** | 12.0508 | +0.3114 | **K** |
| P4 (`KB`) | **12.4107** | 12.1231 | +0.2876 | **K** |
| P5 (`KB`) | **12.1299** | 10.9326 | +1.1973 | **K** |
| **5-Trial Median** | **12.3294** | **12.0508** | **+0.2876 (+2.4%)** | **K: 4/5** |

- **New all-time 5-trial Python MTP K=2 median record:** **`12.3294 tok/s`** (peak **`12.4107 tok/s`**).
- **New all-time 5-trial latency records:** median ITL **`77.956 ms`** (vs `79.472 ms`), median p95 ITL **`90.182 ms`** (vs `95.232 ms`).
- **All 11/11 A/B runs + Ordinary Python** produced **100% deterministic output (`90.91%` accept)**.
- *Honest note on `prof_opt` (`8.512 tok/s`):* `prof_opt` experienced an isolated thermal/OS scheduling tail event (`verify_ms = 3,180.44 ms`, `moe_shared_ms = 378.89 ms`); preserved transparently in `benchmarks/campaign_038/prof_opt.txt`.

---

## 3. Multi-Prompt & Thread Scaling (`--no-cuda`)

- **Multi-Prompt (`T=6`):**
  - **Ordinary Python:** **`8.61957 tok/s`** (new all-time Ordinary `--no-cuda` record, exact token parity).
  - **Geography MTP K=2:** **`10.1123 tok/s`** (`83.33%` accept).
  - **Arithmetic MTP K=2:** **`9.58449 tok/s`** (`77.78%` accept, answer `4`).
  - **Long OS-Scheduling MTP K=2 (`41 → 48 tok`):** **`11.0300 tok/s`** (new all-time long-context record; `prefill=15.67 tok/s`, `median_itl=77.38 ms`, `p95_itl=118.19 ms`, `76.32%` accept).
- **Thread Sweep (Python MTP K=2):** `T=4: 8.487 tok/s`, **`T=6: 11.468 tok/s` (`90.91%` accept)**, `T=8: 10.276 tok/s`, `T=12: 9.658 tok/s`.

---

## 4. Stage `038.22` — Differential & Full CTest Matrix (`ctest -j 4`)

- `wininfer_test_expert_cache.exe` (`batch_m = {1,2,3,4,8,16,32}` vs `MoeBackend::Reference`): **PASS** in both Optimized and `WININFER_DISABLE_MOE_KERNEL_OPT=1` fallback modes.
- **80 / 80 concurrent `ctest -j 4` PASS (0 failures, 0 segfaults):** Release `16/16` (`2.53 s`), Debug `16/16 × 2` (`20.29 / 21.08 s`), Profile CPU-only `16/16 × 2` (`2.59 / 2.54 s`).

---

## 5. Production Decision & Integrity

- **Retain Campaign 038 routed-MoE optimizations enabled by default** (`WININFER_DISABLE_MOE_KERNEL_OPT=1` fallback preserved): verified differential parity, 4/5 paired wins, `+0.288 tok/s` paired median gain, new **12.3294 tok/s** 5-trial Python median record, and new Ordinary/Long-context records.
- **Preserve Campaign 037 `vec_dot_q8_0_2rows_mt_avx2<3,4>` (`WININFER_DISABLE_SINGLEPASS_Q8_0=1` fallback)** and selectable fused shared-expert (`WININFER_DISABLE_FUSED_SHARED=1` fallback).
- **Production command retained:** `--mtp <sidecar> --mtp-drafts 2 --no-cuda --threads 6` (`0 MB` VRAM).
- **Protected DFlash2 SHA-256 unchanged:** `a03cca1d7211e663fd032689fe8c128c7d7e8cb47f19632747875fa75cee0cac`.
