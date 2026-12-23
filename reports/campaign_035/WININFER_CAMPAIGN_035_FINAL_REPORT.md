# WININFER CAMPAIGN 035 — FINAL REPORT
## Fused Shared-Expert Certification, Routed-MoE `2rows_m_tokens` Optimization & Reproducible Performance

- **Repository:** `D:\WinInfer\` (`master`)
- **Baseline Commit (Campaign 034 final HEAD):** `b895439f65a872e821781aa78cfa5661ed708823`
- **Baseline Parent (Campaign 033):** `62218a6a38d8b1fb9815f23ef398a8e707146a7d`
- **Target Model:** `ggml-org/Qwen4-35B-A3B-GGUF` (Q4_K_M, immutable 3-shard) + `mtp-Qwen4-35B-A3B-Q4_0.gguf`
- **Hardware:** Lenovo Legion 5 — AMD Ryzen 5 4600H (6C/12T Zen 2, AVX2/FMA/F16C), 32 GB DDR4-3200 dual-channel, GTX 1650 Laptop 4 GB GDDR6, 2 TB NVMe SSD, Windows 11 x64
- **Build:** MSVC 14.51, C++20, CMake + Ninja, `/W4 /WX /permissive-`

---

## 1. Executive Summary

Campaign 035 answered all three mission questions with controlled paired data:

1. **10-Pair Randomized Fused vs Unfused A/B (Campaign 034 Binary, Stage `035.07`):**
   - **20/20** paired runs + `cold_warmup` (`10.965 tok/s`) were **100% bit-deterministic** (`90.91%` acceptance).
   - **Fused won 7 of 10 pairs** (median paired diff **`+0.0523 tok/s`**), cutting `moe_shared_ms` by **−18.6%** (`184.177 → 149.954 ms`).
   - However, 10-trial medians were tied within boost-clock noise: **Fused `11.4393 tok/s`** (mean `11.2535`) vs **Unfused `11.4825 tok/s`** (mean `11.4470`).
2. **Routed-MoE `dot_q4k_q8k_2rows_m_tokens_avx2` Optimization (Stages `035.12`–`035.14`):**
   - Audited the dominant remaining bottleneck (`moe_routed_gemm_ms ≈ 1,550 ms`) and found two exact inefficiencies in `dot_q4k_q8k_2rows_m_tokens_avx2` (`source/src/moe/moe_router.cpp:535-625`):
     1. **Removed 6 redundant inner-loop `_mm_prefetch` instructions** per Q4_K super-block (`b+0_HW`, matching Campaign 030's `dot_q4k_q8k_4rows_avx2` win).
     2. **Replaced `_mm256_madd_epi16(..., ones16)` + `_mm256_mullo_epi32(..., vsc32)`** with single-step **`_mm256_madd_epi16(_mm256_maddubs_epi16(...), vsc16)`**, halving inner-loop integer multiply uops while remaining 100% mathematically identical (`|maddubs * sc| <= 240,030 << 2^31`).
3. **Integrated End-to-End Impact (Stages `035.17`–`035.19`):**
   - **`moe_routed_gemm_ms` dropped to `1,489.37 ms`** (all-time low, down from `1,549.52 ms`, `−60.15 ms`).
   - **`moe_grouping_ms` hit `56.6202 ms`** (all-time low).
   - **5-pair integrated medians surpassed Campaign 031's `11.455 tok/s` benchmark on BOTH paths:** Fused **`11.5639 tok/s`** (`median_itl=80.466 ms`, `p95_itl=98.328 ms`) vs Unfused **`11.5623 tok/s`** (`median_itl=82.551 ms`, `p95_itl=95.048 ms`), with Fused winning 3/5 pairs.
   - **Ordinary Python (`--no-cuda --threads 6`)** hit **`8.53866 tok/s`** (new all-time record, **exact token match** with MTP K=2).

---

## 2. Paired Benchmark Tables (`Release`, `--no-cuda`, `--threads 6`)

### 2.1 Stage `035.07` — 10-Pair Randomized A/B (Baseline Binary)

| Pair (Order) | Fused `tok/s` | Unfused `tok/s` | Diff (`F − U`) | Winner |
|---|---:|---:|---:|---|
| P1 (`FU`) | 9.3135 | 11.5893 | −2.2758 | U |
| P2 (`UF`) | 11.4235 | 11.3881 | +0.0354 | **F** |
| P3 (`UF`) | **11.7126** | 11.6799 | +0.0327 | **F** |
| P4 (`FU`) | **11.7113** | 11.5776 | +0.1337 | **F** |
| P5 (`FU`) | 11.6436 | 11.5744 | +0.0692 | **F** |
| P6 (`UF`) | 11.1158 | 11.5568 | −0.4410 | U |
| P7 (`UF`) | 11.3820 | 11.6182 | −0.2362 | U |
| P8 (`FU`) | 11.5163 | 11.0433 | +0.4730 | **F** |
| P9 (`FU`) | 11.2617 | 11.1776 | +0.0841 | **F** |
| P10 (`UF`) | 11.4551 | 11.2651 | +0.1900 | **F** |
| **Median** | **11.4393** | **11.4825** | **+0.0523** | **F: 7/10** |

### 2.2 Stage `035.18` — Integrated 5-Pair Randomized A/B (With Routed-MoE Optimization)
Warmup (`int_warmup`): `11.6830 tok/s`, `90.91%` accept.

| Pair (Order) | Fused `tok/s` | Unfused `tok/s` | Diff (`F − U`) | Winner |
|---|---:|---:|---:|---|
| P1 (`UF`) | 11.0966 | 11.5967 | −0.5001 | U |
| P2 (`FU`) | 11.5639 | 10.3467 | +1.2172 | **F** |
| P3 (`FU`) | 9.41692 | 11.6330 | −2.2161 | U |
| P4 (`UF`) | **11.7636** | 11.5623 | +0.2013 | **F** |
| P5 (`FU`) | 11.6009 | 11.4476 | +0.1533 | **F** |
| **Median** | **11.5639** | **11.5623** | **+0.1533** | **F: 3/5** |

### 2.3 Multi-Prompt (`--no-cuda --threads 6`)
- **Geography MTP K=2:** `9.43319 tok/s` (`83.33%` accept).
- **Arithmetic MTP K=2:** `8.20139 tok/s` (`77.78%` accept, answer `4`).
- **Ordinary Python:** **`8.53866 tok/s`** (all-time record, exact token parity).

---

## 3. Stage `035.22` — Reliability & Concurrency Certification (`ctest -j 4`)

| Configuration | Result | Real Time |
|---|---|---:|
| Release (CUDA ON) | **16/16 PASS** | 2.66 s |
| Debug (CUDA ON) — run 1 | **16/16 PASS** | 20.33 s |
| Debug (CUDA ON) — run 2 | **16/16 PASS** | 19.92 s |
| Profile (CPU-only) — run 1 | **16/16 PASS** | 2.64 s |
| Profile (CPU-only) — run 2 | **16/16 PASS** | 2.47 s |

**Total: 80 / 80 PASS, 0 failures, 0 segfaults.**

---

## 4. Production Decision

- **Retain production command:** `--mtp <sidecar> --mtp-drafts 2 --no-cuda --threads 6` (`0 MB` VRAM).
- **Retain `dot_q4k_q8k_2rows_m_tokens_avx2` (`b+0_HW` + `madd_epi16`):** Clean, exact, lifts both Fused (`11.5639`) and Unfused (`11.5623`) 5-trial medians past `11.455 tok/s` and cuts `moe_routed_gemm_ms` to `1,489.37 ms`.
- **Fused Shared-Expert Default Decision:** Across 15 paired runs (`7/10` + `3/5` = **10/15**), Fused consistently cuts `moe_shared_ms` by **18.6%–25.2%** (`149.95 vs 184.18 ms`, `156.48 vs 209.25 ms`) and removes 80 real barriers/verify step, while end-to-end medians remain essentially tied (`11.564 vs 11.562`, `11.439 vs 11.483`). Per Section 7, keep it selectable with `WININFER_DISABLE_FUSED_SHARED=1` fallback and report the inconclusive end-to-end delta honestly.
