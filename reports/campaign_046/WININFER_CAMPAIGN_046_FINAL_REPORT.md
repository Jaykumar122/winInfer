# WININFER CAMPAIGN 046 — FINAL REPORT
## Bit-Exact MoE Split Certification, 7-Trial Sustained Baseline & Shared-Expert Dataflow Acceleration

---

## 1. Executive Summary

Campaign 046 certified Campaign 045's promoted `MOE_SPLIT_EXACT` implementation across 7-trial Ordinary and MTP K=2 runs and delivered a **bit-exact Shared-Expert acceleration** (`SHARED_C046_OPT`, default-on with `WININFER_DISABLE_SHARED_C046_OPT=1` fallback):

- **7-Trial Certification (`cert_ord_t1..7`, `cert_mtp_t1..7`, `T=6`, `--no-cuda`):**
  - **Ordinary Decode:** `8.3157 tok/s` median (`8.2308` mean, stdev `0.2259`, `120.68 ms` med ITL, `1/1` unique output).
  - **Promoted `MOE_SPLIT_EXACT` MTP K=2:** **`11.7571 tok/s`** median (`11.7665` mean, stdev **`0.2544`**, `76.59 ms` med ITL, `82.6087%` accept, `+41.4%` over Ordinary).
- **Shared-Expert Dataflow Optimization ([moe_router.cpp](file:///D:/WinInfer/source/src/moe/moe_router.cpp)):**
  - Barrier 1 (`sh_inter / 2`): switched to `pool.parallel_for_range` with outer row-pair `_mm_prefetch` (`g0/g1/u0/u1 + 2*sh_row_bytes`).
  - Barrier 2 (`hidden / 8`): switched to `pool.parallel_for_range`, hoisted `assign_ptrs` and `b_beg`/`b_end` offsets per worker, flipped `dv` to `alignas(32) f32 dv[4][8]` (`_mm256_load_ps`), and added outer `d0/d1` row-pair prefetch.
- **12-Pair Randomized Unified-Binary A/B (`ab_p1..12`, `T=6`, `--no-cuda`, MTP K=2):**
  - **Output & acceptance parity:** **`12/12` exact** (`82.6087%` accept).
  - **Throughput:** Candidate median **`11.7909 tok/s`** vs Base **`11.63825 tok/s`** (`+0.1527 tok/s` independent medians; **`+0.2697 tok/s` paired median, `9/12` wins**, mean `+0.2358 tok/s`, stdev `0.4182`).
  - **Verification & ITL:** Paired `verify_ms` median diff **`-58.62 ms`** (`2,270.82` vs `2,299.29 ms`); median ITL **`75.47 ms`** vs `77.10 ms`; `moe_shared_ms` **`134.036` vs `154.276 ms` (`-13.1%`)**.
- **Verification:** `4/4` multi-prompt output & acceptance parity, `T=6` confirmed best (`12.0605 tok/s`), **80 / 80 CTest PASS**, and **Agent G: PASS**.

---

## 2. Baseline, Lineage & Campaign 045 Raw-Results Audit (`046.00`–`046.02`)

- **Repository:** `D:\WinInfer\` (`master`)
- **Campaign 046 Baseline HEAD:** `b11b186462328c5deaeeb635f7d38aebff6aa363` (parent: `2f92e5ab1c22a00bc5968b1c97bb9669c674f44c`)
- **Protected Model & Sidecar SHA-256:** Unmodified (`mtp-Qwen4-35B-A3B-Q4_0.gguf` = `A0FFBC982C16E9A51D47A1CD71259EE1AEF68BCF37F1435B1D6DF23949E2AE57`; 3 GGUF shards + DFlash2 GGUF intact).
- **Campaign 045 Full-Precision Audit:**
  - `Exact` full-precision median = `11.23395` (`11.2340`), `Base` = `10.8091`, `Split` = `11.32875` (`11.3288`, `round()` half-to-even in C045 printed `11.3287`), `E - B` paired median = `0.34565` (`0.3457`).

---

## 3. Production Flag Audit (`046.01`)

| Flag | Default | Active Path | Fallback / Opt-in |
|---|---|---|---|
| **`WININFER_DISABLE_SHARED_C046_OPT`** | **Unset** | **C046 Shared-MoE `parallel_for_range` + hoisting + `dv[4][8]` + outer prefetch** | **`=1` C045 Shared** |
| `WININFER_DISABLE_MOE_SPLIT_EXACT` | Unset | C045 bit-exact 2-barrier `(m, tid)` split (`MOE_SPLIT_EXACT`) | `=1` C043 unsplit |
| `WININFER_ENABLE_MOE_SPLIT` | Unset | Disabled (C044 canonical `expert_idx` split opt-in) | `=1` opt-in |
| `WININFER_DISABLE_MOE_C043_SIMD` | Unset | C043 32-wide `quantize_row_q8k` + 8-wide reduction | `=1` C042 |
| `WININFER_DISABLE_DELTANET_MTP_BATCH` | Unset | C042 checkpoint-aware `deltanet_batch_mt` | `=1` C041 |
| `WININFER_DISABLE_SINGLEPASS_BF16` / `Q8_0` | Unset | Single-pass `2rows_mt<3,4>` active | `=1` 2× read |
| `WININFER_DISABLE_MOE_KERNEL_OPT` / `FUSED_SHARED` | Unset | C038 Q4_K + C034 fused shared active | `=1` fallback |

Production command: `--mtp <sidecar> --mtp-drafts 2 --no-cuda --threads 6`.

---

## 4. 12-Pair Randomized Unified-Binary A/B (`ab_p1..12`, `82.61%` accept, `12/12` parity)

| Pair (Order) | Cand (`tok/s`) | Base (`tok/s`) | Diff (`C - B`) | Cand `verify_ms` | Base `verify_ms` | Parity |
|---|---:|---:|---:|---:|---:|---|
| P01 (`CB`) | 11.6002 | **11.8389** | -0.2387 | 2323.7 | 2264.9 | True |
| P02 (`BC`) | **12.1394** | 11.9398 | +0.1996 | 2191.1 | 2236.1 | True |
| P03 (`CB`) | **11.2839** | 11.1985 | +0.0854 | 2372.7 | 2388.3 | True |
| P04 (`BC`) | **12.1138** | 11.5235 | +0.5903 | 2208.8 | 2337.7 | True |
| P05 (`BC`) | 11.2989 | **11.8483** | -0.5494 | 2388.2 | 2262.2 | True |
| P06 (`CB`) | **11.4103** | 10.3989 | +1.0114 | 2355.3 | 2585.4 | True |
| P07 (`BC`) | 11.8932 | **11.9903** | -0.0971 | 2254.6 | 2216.4 | True |
| P08 (`CB`) | **11.6886** | 11.6017 | +0.0869 | 2287.0 | 2301.9 | True |
| P09 (`CB`) | **12.0852** | 11.7454 | +0.3398 | 2206.7 | 2280.4 | True |
| P10 (`BC`) | **11.6500** | 11.1736 | +0.4764 | 2305.9 | 2414.1 | True |
| P11 (`BC`) | **11.9184** | 11.3402 | +0.5782 | 2250.6 | 2342.7 | True |
| P12 (`CB`) | **12.0216** | 11.6748 | +0.3468 | 2224.4 | 2296.7 | True |
| **Median** | **11.7909** | **11.63825** | **+0.2697 (`9/12`)** | **2270.82** | **2299.29** | **12/12** |

*(Means: Cand `11.7586`, Base `11.5228 tok/s`; paired mean `+0.2358`, stdev `0.4182`; paired `verify_ms` median diff `-58.62 ms`; median ITL `75.47` vs `77.10 ms`; `ab_prof_cand` vs `ab_prof_base`: `moe_shared_ms = 134.036` vs `154.276 ms` (`-13.1%`).)*

---

## 5. Multi-Prompt Parity, Thread Sweep, CTest & Verdict (`046.21`–`046.24`)

- **Multi-Prompt Parity (`mp_*`, `T=6`, `--no-cuda`, MTP K=2):** `4/4` exact output & acceptance parity (`py: 82.6087%`, `geo: 72.2222%`, `arith: 77.7778%`, `long: 83.3333%`).
- **Thread Sweep (`thread_t*`):** `T=4: 10.3188`, **`T=6: 12.0605` (retained default)**, `T=8: 11.7905`, `T=12: 10.5715 tok/s`.
- **CTest Matrix (`ctest --output-on-failure -j 4`):** **80 / 80 PASS** (`Release` `16/16`, `Debug` `16/16` × 2, `Profile` `16/16` × 2).
- **Promotion Decision:** **`SHARED_C046_OPT` promoted to `DEFAULT-ON`** (`WININFER_DISABLE_SHARED_C046_OPT=1` fallback preserved), alongside `MOE_SPLIT_EXACT` (`DEFAULT-ON`).
- **Agent G Independent Audit (`dd679b83`):** **PASS**.
- **Manifest:** [campaign_046_sha256_manifest.txt](file:///D:/WinInfer/artifacts/campaign_046/campaign_046_sha256_manifest.txt) & [campaign_046_results.json](file:///D:/WinInfer/artifacts/campaign_046/campaign_046_results.json).
