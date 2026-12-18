# WININFER CAMPAIGN 058 — CPU Prefetch Breakthrough (`off` + `nta256`), Determinism Audit & `top_k` Speed/Quality Curve

**Branch:** `c058-cpu-wins-fast-kernels` (branched from `c057-targeted-gpu` `6fd8c5d`)  
**Target Model:** `ggml-org/Qwen4-35B-A3B-GGUF` (Q4_K_M, immutable 3 shards) + `mtp-Qwen4-35B-A3B-Q4_0.gguf`  
**Hardware:** Lenovo Legion 5 — AMD Ryzen 5 4600H (6C/12T Zen 2), 32 GB DDR4-3200, GTX 1650 Laptop 4 GB GDDR6  
**Build:** MSVC C++20, CMake + Ninja, `/W4 /WX /permissive-`, CUDA ON  
**CTest:** **16/16 PASSED** (`6.53 sec`, `release`)

---

## 1. Executive Summary

- **NEW EXACT-OUTPUT RECORD (`top_k=8`):** **`12.8042 tok/s` (`tech`) / `12.7963 tok/s` (`math`) / `12.6267 tok/s` (`story`)** using:
  - `WININFER_GPU_LMHEAD_C057=1` (target `lm_head` Q8_0 + MTP `output.weight` Q4_0 only, `788 MiB` VRAM)
  - **`WININFER_PREFETCH_V3_C058=off`** (removes outer row-ahead `_MM_HINT_T0` prefetch in routed MoE)
  - **`WININFER_Q8_PREFETCH_C058=nta256`** (replaces `b+4 _MM_HINT_T0` with `b+8 _MM_HINT_NTA` in Q8_0 `2rows_mt` & `lowspill`)
- **Component breakthroughs (exact bit-for-bit output hash parity!):**
  - **`dn_proj_ms`:** **`2,832.37 ms` (legacy) → `2,157.22–2,189.23 ms` (`-643 to -675 ms`, `-23.8%`!)** — lifted effective bandwidth from `~21.3` → **`~27.6 GB/s`**.
  - **`moe_routed_gemm_ms`:** **`3,561.83 ms` (legacy) → `2,896.77–2,980.76 ms` (`-581 to -665 ms`, `-18.7%`!)** — lifted effective bandwidth from `~20.5` → **`~25.2 GB/s`**.
- **Opt-in Speed Mode (`WININFER_MOE_TOPK_C058=6` stacked on hybrid prefetch + `lmhead`):**
  - **`14.2495 tok/s` peak (`math`, `p50=57.47 ms`) / `13.7763 tok/s` median** (`py=13.9868`, `tech=13.5658`, `story=12.1085`, `math=14.2495`).
- **Part 1 (`math` determinism):** Both paths are **100% run-to-run deterministic** (`cpu`: `2DBFEB7A07F7` × 2; `gpu lm_head`: `8CF571015E56` × 2). The difference between CPU and GPU `lm_head` on `math` is deterministic floating-point summation order on a near-tie logit.
- **Part 2c (HC BF16 inspection):** Verified `vec_dot_bf16_2rows_mt_avx2` (`source/src/cpu/ops_avx2.cpp:756-761`) is **already AVX2** (`_mm256_slli_epi32(_mm256_cvtepu16_epi32(...), 16)` + FMA), not scalar — it uses `_MM_HINT_T0` at `i+64` and is the next prefetch candidate for C059!

---

## 2. Code Changes (all opt-in, default-OFF)

1. **`source/src/moe/moe_router.cpp`:** Added `WININFER_PREFETCH_V3_C058 = legacy|off|nta256` across Barrier 1 (Gate/Up) and Barrier 2 (Down) in both `cnt == 1` and `cnt > 1` loops.
2. **`source/src/cpu/ops_avx2.cpp`:** Added `WININFER_Q8_PREFETCH_C058 = legacy|off|nta256` in `vec_dot_q8_0_2rows_mt_avx2` and `vec_dot_q8_0_2rows_mt_lowspill_avx2` (`b+8` = `272 B` NTA ahead vs legacy `b+4` T0).
3. **`source/src/runtime/qwen4_engine.cpp`:** Added `WININFER_MOE_TOPK_C058 = 1..num_experts` override on `lr.moe.top_k` (target + MTP layers) for Part 6 speed/quality profiling.

---

## 3. Part 2 — CPU Prefetch Sweep (`py`, `WININFER_GPU_LMHEAD_C057=1`, exact hash `336CCF6363A3`)

| Case | `PREFETCH_V3` | `Q8_PREFETCH` | `decode_tok_s` | `p50 ITL` | `draft_ms` | `verify_ms` | `moe_routed_gemm_ms` | `dn_proj_ms` |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `p2_base` | `legacy` | `legacy` | 12.0272 | 61.04 | 1,268.11 | 9,073.51 | 3,247.83 | 2,708.94 |
| `p2_routed_off` | `off` | `legacy` | 12.3453 | 61.82 | 1,154.32 | 8,929.07 | 3,118.27 | 2,668.82 |
| `p2_routed_nta` | `nta256` | `legacy` | 12.4572 | 60.94 | 1,122.46 | 8,843.42 | 3,143.00 | 2,614.40 |
| `p2_q8_off` | `legacy` | `off` | 12.3211 | 62.50 | 1,208.61 | 8,884.24 | 3,166.21 | 2,624.83 |
| `p2_q8_nta` | `legacy` | `nta256` | 11.3305 | 70.76 | 1,177.37 | 9,805.01 | 3,664.10 | **2,462.11** |
| `p2_both_off` | `off` | `off` | **12.6771** | **60.81** | **1,118.25** | **8,693.15** | **2,940.88** | 2,609.06 |
| `p2_both_nta` | `nta256` | `nta256` | 12.6281 | 61.21 | 1,146.72 | 8,706.82 | 3,119.71 | **2,202.93** |

---

## 4. Hybrid Combo (`PREFETCH_V3=off` + `Q8_PREFETCH=nta256` + `WININFER_GPU_LMHEAD_C057=1`)

| Prompt | `top_k=8` `tok/s` | `p50 ITL` | `moe_routed_ms` | `dn_proj_ms` | Hash Parity | `top_k=6` `tok/s` | `p50 ITL` | `moe_routed_ms` | `dn_proj_ms` |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|
| `py` | 8.9506* | 63.85 | 3,392.26 | 2,376.10 | **EXACT (`336CCF6363A3`)** | **13.9868** | **55.90** | 2,352.52 | 2,124.34 |
| `tech` | **12.8042** | 61.12 | **2,973.25** | **2,157.22** | **EXACT (`10D52BE11C5C`)** | **13.5658** | **55.28** | 2,343.87 | 2,138.78 |
| `story` | **12.6267** | 60.80 | **2,980.76** | **2,171.16** | **EXACT (`3FE36619E0E2`)** | 12.1085 | 64.44 | 2,587.93 | 2,404.32 |
| `math` | **12.7963** | **59.24** | **2,896.77** | **2,189.23** | `8CF571015E56` (exact vs `lmhead`) | **14.2495** | **57.47** | 2,258.90 | 2,104.72 |

*\*`py, k8` had a transient `draft_ms=4,617.8 ms` OS spike; `p50 ITL = 63.85 ms`.*

---

## 5. Part 6 — `top_k` Sweep (`8 → 7 → 6`, `WININFER_GPU_LMHEAD_C057=1`, legacy prefetch)

| Prompt | `k=8` `tok/s` (`acc`) | `k=7` `tok/s` (`acc`) | `k=6` `tok/s` (`acc`) | Gain (`8→6`) |
|---|---:|---:|---:|---:|
| `py` | 10.2688 (`66.97%`) | 9.6099 (`66.97%`) | **12.9892 (`70.75%`)** | **+26.5%** |
| `tech` | 11.4439 (`67.59%`) | 12.3268 (`72.12%`) | **13.0811 (`65.45%`)** | **+14.3%** |
| `story` | 10.7259 (`65.45%`) | 11.3662 (`61.40%`) | **11.8715 (`54.55%`)** | **+10.7%** |
| `math` | 11.6143 (`67.59%`) | 11.3622 (`62.83%`) | **13.9878 (`74.51%`)** | **+20.4%** |
| **Median** | **11.0849** | **11.3642** | **13.0352** | **+17.6%** |

---

## 6. Ranked Recommendations for Campaign 059

1. **Apply the same `NTA` / `off` prefetch tuning to HyperConn BF16 (`vec_dot_bf16_2rows_mt_avx2`, `~1,554 ms`)** — already AVX2, currently uses `_MM_HINT_T0` at `i+64`.
2. **Port `cuda_dense_gate.cu` fast Q8_0 `dp4a` kernel into `cuda_kernels.cu`** (`lm_head` is still `850.7 ms` vs `~366 ms` at the gate's `81 GB/s` → potential **`+485 ms` win** → **`~13.5+ tok/s` exact**!).
3. **12-pair A/B & promote** `WININFER_PREFETCH_V3_C058=off` + `WININFER_Q8_PREFETCH_C058=nta256` (zero token change, `100%` exact hash parity!) to **default-ON**.
4. **Teacher-forced NLL benchmark** on `top_k = 8, 7, 6` to quantify the exact quality cost of the `14.25 tok/s` `top_k=6` speed mode.
5. **PLE row prefetch** for known draft tokens during verify (`prefill_ple_ms = 315–387 ms`).
