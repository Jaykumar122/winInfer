# WININFER CAMPAIGN 045 — FINAL REPORT
## Bit-Exact Parallel Expert Reduction, MTP Acceptance Recovery & Promotion of Deterministic MoE Splitting

---

## 1. Executive Summary

Campaign 045 solved Campaign 044's numerical compatibility issue under the principle **"Parallelize independent computation, not floating-point accumulation order"**:

- **Root Cause of C044 Divergence:** Campaign 044 (`WININFER_ENABLE_MOE_SPLIT=1`) produced bit-identical per-assignment `ws.batch_assign_out` outputs (`192 KiB`), **but** summed them in `expert_idx`-ascending order instead of Campaign 043's per-worker `(m, tid)` bucketed addition tree (`tl_batch_out[0..num_threads-1]`), causing a 1-ULP shift that lowered MTP acceptance on `geo` (`60.0%` vs `72.22%`) and `arith` (`54.55%` vs `77.78%`).
- **Bit-Exact Parallel Reduction (`MOE_SPLIT_EXACT`, [moe_router.hpp](file:///D:/WinInfer/source/include/wininfer/moe/moe_router.hpp), [moe_router.cpp](file:///D:/WinInfer/source/src/moe/moe_router.cpp)):**
  - Keeps Campaign 044's 2-barrier `(expert, 256-row block)` and `(expert, 512-row tile)` parallel execution across all 6 threads (`ws.batch_assign_out`), while `ws.batch_tid_offsets` (`196 B`) + `ws.batch_token_assign_pos` reconstructs Campaign 043's **exact `(m, tid)` addition parentheses** (`v_sum += v_t`) in Fused Shared-Down.
- **100% MTP Acceptance Recovery (`par_*`, `4/4` exact output & exact MTP acceptance):**
  - `py`: `82.6087%` (`19/23`) both | `geo`: **`72.2222%` (`13/18`)** both | `arith`: **`77.7778%` (`7/9`)** both | `long`: `83.3333%` (`20/24`) both.
- **3-Way 10-Pair Randomized Unified-Binary A/B (`ab_p1..10`, `T=6`, `--no-cuda`, MTP K=2):**
  - **Parity:** `10/10` exact output AND `10/10` exact `82.6087%` acceptance across all 30 runs.
  - **Throughput:** `Exact` median **`11.2340 tok/s`** vs `Base` **`10.8091 tok/s`** (`+0.4249 tok/s` independent medians; **`+0.3457 tok/s` paired median, `7/10` wins**, paired mean `+0.5216 tok/s`, lower stdev `1.3625` vs `1.6869`).
  - **Verification Latency:** `Exact` `verify_ms` median **`2,366.26 ms`** vs `Base` **`2,502.81 ms`** (**`-90.06 ms` paired median, `8/10` faster**); `moe_shared_ms` **`168.363` vs `212.569 ms` (`-20.8%`)**.
- **Promotion Decision (`Stage 045.23`):** All 5 promotion gates passed. **`MOE_SPLIT_EXACT` is promoted to `DEFAULT-ON`**, with `WININFER_DISABLE_MOE_SPLIT_EXACT=1` preserved as the fallback to Campaign 043 and `WININFER_ENABLE_MOE_SPLIT=1` retained as `OPT-IN EXPERIMENTAL`.
- **Verification:** **80 / 80 CTest PASS** on the promoted final build; **Agent G: PASS**.

---

## 2. Baseline, Lineage & Feature Flags (`045.00`–`045.01`)

- **Repository:** `D:\WinInfer\` (`master`)
- **Campaign 045 Baseline HEAD:** `2f92e5ab1c22a00bc5968b1c97bb9669c674f44c` (parent: `913bb5b5e1b57eadccef2b51268371e9d422a5d2`)
- **Protected Model & Sidecar SHA-256:** Unmodified (`mtp-Qwen4-35B-A3B-Q4_0.gguf` = `A0FFBC982C16E9A51D47A1CD71259EE1AEF68BCF37F1435B1D6DF23949E2AE57`; 3 GGUF shards + DFlash2 GGUF intact).
- **Feature Switches:**
  - `WININFER_DISABLE_MOE_SPLIT_EXACT`: Unset (**C045 bit-exact split DEFAULT-ON**); `=1` restores C043 unsplit `use_single_barrier`.
  - `WININFER_ENABLE_MOE_SPLIT`: Unset (**C044 canonical `expert_idx` split OPT-IN EXPERIMENTAL**); `=1` selects C044 reduction.
  - `WININFER_DISABLE_MOE_C043_SIMD`: Unset (32-wide `quantize_row_q8k` + 8-wide AVX2 reduction active); `=1` fallback.

---

## 3. 3-Way 10-Pair Randomized Unified-Binary A/B (`ab_p1..10`, `82.61%` accept, `10/10` parity)

| Pair (Order) | Base (`tok/s`) | Split (`tok/s`) | Exact (`tok/s`) | `E - B` (`tok/s`) | Base `verify_ms` | Exact `verify_ms` | Parity |
|---|---:|---:|---:|---:|---:|---:|---|
| P1 (`BSE`) | 10.7694 | **12.0904** | 11.9412 | +1.1718 | 2504.70 | 2237.46 | True |
| P2 (`SEB`) | 5.8111 | 11.1460 | **11.3038** | +5.4927 | 4580.06 | 2376.02 | True |
| P3 (`EBS`) | 10.7417 | **11.0107** | 9.7535 | -0.9882 | 2524.30 | 2555.47 | True |
| P4 (`BES`) | 11.7296 | **12.0228** | 12.0081 | +0.2785 | 2288.70 | 2227.66 | True |
| P5 (`SBE`) | 10.7946 | 11.1000 | **11.1550** | +0.3604 | 2502.78 | 2409.63 | True |
| P6 (`ESB`) | 10.7847 | 11.9815 | **12.1153** | +1.3306 | 2521.71 | 2209.06 | True |
| P7 (`BSE`) | **10.8351** | 6.3119 | 7.7219 | -3.1132 | 2502.83 | 3453.19 | True |
| P8 (`EBS`) | 10.8931 | **11.3330** | 10.8854 | -0.0077 | 2459.71 | 2414.55 | True |
| P9 (`SEB`) | 10.8236 | **11.3245** | 11.1641 | +0.3405 | 2483.86 | 2356.49 | True |
| P10 (`BES`) | 11.7015 | 11.5933 | **12.0523** | +0.3508 | 2294.72 | 2207.75 | True |
| **Median** | **10.8091** | **11.3287** | **11.2340** | **+0.3457 (`7/10`)** | **2502.81** | **2366.26** | **10/10** |

*(Means: Base `10.4884`, Split `10.9914`, Exact `11.0101 tok/s`; `E - B` `verify_ms` paired median `-90.06 ms`, `8/10` faster; median ITL `79.63` vs `84.36 ms`; median p95 ITL `160.99` vs `166.36 ms`.)*

---

## 4. Multi-Prompt Acceptance Recovery, Thread Sweep & CTest (`045.21`–`045.24`)

- **4-Prompt Recovery (`par_*`, `T=6`, `--no-cuda`, MTP K=2):**
  - `py`: `parity=True`, `acc=82.6087% (19/23)` both (`Exact=11.8346` vs `Base=11.4950 tok/s`)
  - `geo`: `parity=True`, `acc=72.2222% (13/18)` both (`Exact=9.3104` vs `Base=9.5121 tok/s`)
  - `arith`: `parity=True`, `acc=77.7778% (7/9)` both (`Exact=9.5319` vs `Base=9.8000 tok/s`)
  - `long`: `parity=True`, `acc=83.3333% (20/24)` both (`Exact=11.1440` vs `Base=11.5821 tok/s`)
- **Component Profile (`ab_prof_exact` vs `ab_prof_base`):** `moe_routed_gemm_ms` `1,536.98` vs `1,546.59 ms`, `moe_shared_ms` **`168.363` vs `212.569 ms` (`-20.8%`)**.
- **Thread Sweep (`WININFER_ENABLE_MOE_SPLIT_EXACT=1`):** `T=4: 9.6810`, `T=6: 11.0374`, `T=8: 10.8902`, `T=12: 11.1862 tok/s` (`T=6` retained as production default).
- **Final CTest Matrix (`ctest --output-on-failure -j 4`):** **80 / 80 PASS** (`Release` `16/16`, `Debug` `16/16` × 2, `Profile` `16/16` × 2).
- **Agent G Independent Audit (`a6a33224`):** **PASS**.
- **Manifest:** [campaign_045_sha256_manifest.txt](file:///D:/WinInfer/artifacts/campaign_045/campaign_045_sha256_manifest.txt) & [campaign_045_results.json](file:///D:/WinInfer/artifacts/campaign_045/campaign_045_results.json).
