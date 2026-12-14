# WININFER CAMPAIGN 039 — FINAL REPORT
## Routed-MoE Kernel/Assembly Audit, `2rows_m_tokens_c039` Negative-Result Rejection & Production Retention

- **Repository:** `D:\WinInfer\` (`master`)
- **Baseline Commit (Campaign 038 final HEAD):** `422e6f2cf63ce6d3d7efa390186eb710efa72181`
- **Baseline Parent (Campaign 037):** `a69170f6147e313f71f208f09d5ead395660fbce`
- **Target Model:** `ggml-org/Qwen4-35B-A3B-GGUF` (Q4_K_M, immutable 3-shard) + `mtp-Qwen4-35B-A3B-Q4_0.gguf`
- **Hardware:** Lenovo Legion 5 — AMD Ryzen 5 4600H (6C/12T Zen 2, AVX2/FMA/F16C), 32 GB DDR4-3200 dual-channel, GTX 1650 Laptop 4 GB GDDR6, 2 TB NVMe SSD, Windows 11 x64
- **Build:** MSVC 14.51, C++20, CMake + Ninja, `/W4 /WX /permissive-`

---

## 1. Executive Summary & Audit Findings

1. **Campaign 038 Kernel Correctness & Edge-Case Certification (Agents B–D):**
   - Verified `dot_q4k_q8k_4rows_avx2_opt` F16C `_mm_cvtph_ps` is bit-identical to `cpu::fp16_to_fp32` for normal, zero, signed zero, subnormal, and `±Inf` values (only differing on SNaN quiet bit; valid Q4_K scales are never NaN), and `v_sf` lanes `0..3` preserve exact per-row IEEE-754 summation order.
   - Confirmed `quantize_row_q8k` (`moe_router.cpp:336-396`) is already fully AVX2-vectorized.
   - Identified that `dot_q4k_q8k_2rows_m_tokens_avx2_opt<M>` held 17–19 live YMMs at `M=3,4` and still executed `2*M` scalar `hsum_epi32` calls per super-block.
2. **Candidate Experiment (`dot_q4k_q8k_2rows_m_tokens_avx2_c039<M>`) & Honest Negative Result:**
   - Implemented `dot_q4k_q8k_2rows_m_tokens_avx2_c039<M>` splitting row 0 and row 1 inside `g` (`<= 14` live YMMs) and vectorizing the epilogue via 4-way `_mm256_hadd_epi32` + `__m128` F16C accumulation.
   - Differential checks (`wininfer_test_expert_cache.exe`) passed, **however** in a 10-pair unified-binary randomized A/B (`C039` vs `C038`), **`C038` won 6 of 10 pairs** (median paired diff `C039 − C038 = -0.1682 tok/s`). Splitting `x0`/`x1` doubled the `ym.qs`/`bsums` inner loop iterations.
   - **Action taken:** Reverted `C039` to **opt-in (`WININFER_ENABLE_C039_OPT=1`)** and retained **Campaign 038 (`dot_q4k_q8k_4rows_avx2_opt` + `dot_q4k_q8k_2rows_m_tokens_avx2_opt<M>`) as the default-on production path**.

---

## 2. Unified-Binary 10-Pair Randomized A/B (`Release`, `--no-cuda --threads 6`)

Warmup (`ab_warmup`): `10.4002 tok/s`, `90.91%` accept.

| Pair (Order) | `C039` `tok/s` | `C038` `tok/s` | Diff (`C039 − C038`) | Winner |
|---|---:|---:|---:|---|
| P1 (`CB`) | **12.0936** | 11.7955 | +0.2981 | C039 |
| P2 (`BC`) | 11.6627 | **11.8649** | −0.2022 | **C038** |
| P3 (`BC`) | 11.9560 | **12.0902** | −0.1342 | **C038** |
| P4 (`CB`) | **12.0860** | 10.9028 | +1.1832 | C039 |
| P5 (`CB`) | **10.5432** | 9.02117 | +1.5220 | C039 |
| P6 (`BC`) | 8.31976 | **9.30571** | −0.9859 | **C038** |
| P7 (`CB`) | 7.72419 | **9.06700** | −1.3428 | **C038** |
| P8 (`BC`) | 8.90992 | **11.3436** | −2.4337 | **C038** |
| P9 (`BC`) | 7.39497 | **9.11503** | −1.7200 | **C038** |
| P10 (`CB`) | **10.0630** | 9.12008 | +0.9429 | C039 |
| **Median** | **10.3031** | **10.2090** | **−0.1682** | **C038: 6/10** |

*Note: Pairs 5–9 experienced sustained thermal throttling on both variants; all 21/21 runs were 100% deterministic (`90.91%` accept).*

---

## 3. Multi-Prompt, Thread Scaling & CTest Matrix

- **Multi-Prompt (`--no-cuda --threads 6`):**
  - Long OS-Scheduling MTP K=2 (`41 → 48 tok`): **`11.0161 tok/s`** (`prefill=15.75 tok/s`, `p95_itl=109.53 ms`, `76.32%` accept).
  - Geography MTP K=2: `9.5937 tok/s` (`83.33%` accept).
  - Arithmetic MTP K=2: `9.44533 tok/s` (`77.78%` accept, answer `4`).
  - Ordinary Python: `5.58674 tok/s` (thermally loaded post-20-trial burst, exact token parity).
- **Thread Sweep (`C038` Production Default):** `T=4: 8.314 tok/s`, **`T=6: 11.403 tok/s` (`90.91%` accept, `p95_itl = 89.999 ms`)**, `T=8: 10.600 tok/s`, `T=12: 9.118 tok/s`.
- **CTest Matrix (`ctest -j 4`):** **80 / 80 PASS (0 failures, 0 segfaults)** — Release `16/16` (`2.92 s`), Debug `16/16 × 2` (`20.19 / 20.50 s`), Profile CPU-only `16/16 × 2` (`2.59 / 2.53 s`), plus `wininfer_test_expert_cache.exe` passing with `WININFER_ENABLE_C039_OPT=1`.

---

## 4. Production Decision & Integrity

- **Production command retained:** `--mtp <sidecar> --mtp-drafts 2 --no-cuda --threads 6` (`0 MB` VRAM).
- **Default MoE path retained:** Campaign 038 (`dot_q4k_q8k_4rows_avx2_opt` + `dot_q4k_q8k_2rows_m_tokens_avx2_opt<M>` + outer-row prefetch), with `WININFER_ENABLE_C039_OPT=1` kept opt-in and `WININFER_DISABLE_MOE_KERNEL_OPT=1` fallback preserved.
- **Protected DFlash2 SHA-256 unchanged:** `a03cca1d7211e663fd032689fe8c128c7d7e8cb47f19632747875fa75cee0cac`.
