# WININFER CAMPAIGN 044 — FINAL REPORT
## Deterministic Expert Splitting, Canonical `batch_assign_out` Reduction & Sustained MTP K=2 Evaluation

---

## 1. Executive Summary

Campaign 044 designed, implemented, and experimentally evaluated **deterministic fine-grained expert splitting** with a **canonical `expert_idx`-ascending reduction (`batch_assign_out`)** for WinInfer's routed `Q4_K` MoE verification path (`WININFER_ENABLE_MOE_SPLIT=1`):

- **Implementation ([moe_router.hpp](file:///D:/WinInfer/source/include/wininfer/moe/moe_router.hpp), [moe_router.cpp](file:///D:/WinInfer/source/src/moe/moe_router.cpp)):**
  - Replaced `144 KiB` of per-layer `memset(0)`'d `tl_batch_out[0..5]` with `ws.batch_assign_out` (`total_assign * hidden = 192 KiB`, L2-resident, overwritten directly) and `ws.batch_token_assign_pos` (`96 B`, strict `expert_idx` ascending `0..255` order).
  - Split Barrier 1 (Gate + Up + SwiGLU + `quantize_row_q8k`) into `2 * U` half-expert `(expert, 256-row block)` tasks, and Barrier 2 (Down projection) into `4 * U` `(expert, 512-row tile)` tasks, summed in Fused Shared-Down with zero extra reduction barriers.
- **10-Pair Randomized Unified-Binary A/B (`ab_p1..10`, Python, `T=6`, `--no-cuda`, MTP K=2):**
  - **Output & acceptance parity:** **`10/10` exact** (`82.61%` accept).
  - **Throughput:** Split median **`11.7405 tok/s`** vs Base **`11.5006 tok/s`** (`+0.2400 tok/s` independent medians; **`+0.2711 tok/s` paired median, `7/10` wins**, mean `+0.0766 tok/s`, stdev `0.8190`).
  - **Verification & MoE Components:** Split `verify_ms` median **`2,283.25 ms`** vs Base **`2,342.64 ms`** (**`-66.14 ms` paired median**); `moe_routed_gemm_ms` `1,456.26` vs `1,480.87 ms`, `moe_shared_ms` **`134.513` vs `175.042 ms` (`-23.2%`)**.
- **Prompt-Diverse Acceptance Findings (`par_*`, `4/4` exact greedy output parity):**
  - While `py` (`12.1438 vs 11.8830 tok/s`, `82.61%` both) and `long` (`11.7611 vs 11.1826 tok/s`, `83.33%` both) improved, canonical `expert_idx` reduction caused a 1-ULP shift on `geo` (`60.0%` vs `72.22%` accept, `7.12 vs 9.73 tok/s`) and `arith` (`54.55%` vs `77.78%` accept, `7.76 vs 9.38 tok/s`).
- **Production Classification (`Stage 044.23`):** **`WININFER_ENABLE_MOE_SPLIT=1` is classified as `OPT-IN EXPERIMENTAL`** (default OFF). Campaign 043's production path (`WININFER_DISABLE_MOE_C043_SIMD` unset) remains **DEFAULT-ON**.
- **Verification:** **80 / 80 CTest PASS**, **Agent G: PASS**.

---

## 2. Baseline, Lineage & Campaign 043 Statistical Reconciliation (`044.00`–`044.04`)

- **Repository:** `D:\WinInfer\` (`master`)
- **Campaign 044 Baseline HEAD:** `913bb5b5e1b57eadccef2b51268371e9d422a5d2` (parent: `635f4e5de27b1eb0083179faa975566aa9358973`)
- **Protected Model & Sidecar SHA-256:** Unmodified (`mtp-Qwen4-35B-A3B-Q4_0.gguf` = `A0FFBC982C16E9A51D47A1CD71259EE1AEF68BCF37F1435B1D6DF23949E2AE57`; 3 GGUF shards + DFlash2 GGUF intact).
- **Campaign 043 `ab2_p1..10` Statistical Reconciliation:**
  - `opt_median = 11.8010 tok/s`, `base_median = 11.4406 tok/s` (`diff_of_medians = +0.3604 tok/s`).
  - `paired_median_diff = +0.0935 tok/s` (`7/10` wins, `paired_mean_diff = +0.1807 tok/s`, `stdev = 0.7603`).
  - `opt_ver_med = 2,278.84 ms`, `base_ver_med = 2,329.03 ms` (`diff_of_ver_med = -50.19 ms`, **`paired_ver_med_diff = -13.55 ms`**, `paired_ver_mean_diff = -38.76 ms`).
- **Campaign 044 Baseline Reproduction (`base_t1..5`, `T=6`, `--no-cuda`, MTP K=2):**
  - `11.2422, 10.7635, 11.6789, 11.0560, 11.3960 tok/s` → **median `11.2422 tok/s`** (`base_profile.txt`: `11.7371 tok/s`, `verify_ms = 2,303.27 ms`, `moe_routed_gemm_ms = 1,483.98 ms`, `moe_shared_ms = 214.162 ms`, `moe_grouping_ms = 59.404 ms`, `moe_unique_experts = 10,396`, `moe_total_assignments = 16,320`).

---

## 3. Production Configuration Audit (`044.01`)

| Flag | Default | Active Path | Fallback / Opt-in |
|---|---|---|---|
| `WININFER_DISABLE_MOE_C043_SIMD` | Unset | **C043 32-wide `quantize_row_q8k` + 8-wide AVX2 reduction** | `=1` C042 scalar reduction |
| `WININFER_DISABLE_DELTANET_MTP_BATCH` | Unset | C042 checkpoint-aware `deltanet_batch_mt` | `=1` C041 sequential loop |
| `WININFER_DISABLE_SINGLEPASS_BF16` | Unset | C041 `vec_dot_bf16_2rows_mt_avx2<3,4>` | `=1` 2× read |
| `WININFER_DISABLE_SINGLEPASS_Q8_0` | Unset | C037 `vec_dot_q8_0_2rows_mt_avx2<3,4>` | `=1` 2× read |
| `WININFER_DISABLE_MOE_KERNEL_OPT` | Unset | C038 F16C/HADD + `2rows<M>` + outer prefetch | `=1` C037 |
| `WININFER_DISABLE_FUSED_SHARED` | Unset | C034 fused shared expert | `=1` unfused |
| **`WININFER_ENABLE_MOE_SPLIT`** | **Unset** | **Disabled (C043 unsplit LPT active)** | **`=1` C044 2-barrier split** |
| `WININFER_ENABLE_C039_OPT` / `SNAKE_LPT` / `Q8_0_LOWSPILL` | Unset | Disabled | `=1` opt-in |

---

## 4. Randomized Unified-Binary A/B (`ab_p1..10`, `82.61%` accept, `10/10` parity)

| Pair (Order) | Split (`tok/s`) | Base (`tok/s`) | Diff (`S - B`) | Split `verify_ms` | Base `verify_ms` | Parity |
|---|---:|---:|---:|---:|---:|---|
| P1 (`SB`) | 11.2337 | **11.8033** | -0.5696 | 2365.4 | 2283.0 | True |
| P2 (`BS`) | **11.8047** | 11.7362 | +0.0685 | 2270.6 | 2293.3 | True |
| P3 (`BS`) | **11.6763** | 11.2495 | +0.4268 | 2295.9 | 2405.7 | True |
| P4 (`SB`) | **11.4386** | 11.1744 | +0.2642 | 2313.7 | 2372.4 | True |
| P5 (`SB`) | **12.2132** | 11.7438 | +0.4694 | 2173.5 | 2292.3 | True |
| P6 (`BS`) | **12.0864** | 11.8084 | +0.2780 | 2188.5 | 2262.0 | True |
| P7 (`SB`) | 9.7048 | **11.3561** | -1.6513 | 2695.1 | 2382.5 | True |
| P8 (`BS`) | 11.0606 | **11.6450** | -0.5844 | 2415.6 | 2312.9 | True |
| P9 (`BS`) | **12.0782** | 10.9512 | +1.1270 | 2200.6 | 2439.0 | True |
| P10 (`SB`) | **12.1409** | 11.2039 | +0.9370 | 2207.7 | 2420.2 | True |
| **Median** | **11.7405** | **11.5006** | **+0.2711 (`7/10`)** | **2283.25** | **2342.64** | **10/10** |

*(Paired `verify_ms` median diff: `-66.14 ms`; median ITL `76.81` vs `79.09 ms`; median p95 ITL `156.14` vs `163.72 ms`.)*

---

## 5. Multi-Prompt Parity, Thread Sweep & CTest (`044.21`–`044.24`)

- **Multi-Prompt (`par_*`, `T=6`, `--no-cuda`, MTP K=2):**
  - `py`: `parity=True`, `Split = 12.1438` vs `Base = 11.8830 tok/s` (`82.61%` both)
  - `long`: `parity=True`, `Split = 11.7611` vs `Base = 11.1826 tok/s` (`83.33%` both)
  - `geo`: `parity=True`, `Split = 7.1236` vs `Base = 9.7309 tok/s` (`60.0%` vs `72.22%` accept)
  - `arith`: `parity=True`, `Split = 7.7585` vs `Base = 9.3780 tok/s` (`54.55%` vs `77.78%` accept)
- **Thread Sweep (`WININFER_ENABLE_MOE_SPLIT=1`):** `T=4: 10.2686`, **`T=6: 12.1458`**, `T=8: 11.0941`, `T=12: 11.0769 tok/s`.
- **CTest Matrix (`ctest --output-on-failure -j 4`):** **80 / 80 PASS** (`Release` `16/16`, `Debug` `16/16` × 2, `Profile` `16/16` × 2).
- **Agent G Independent Audit (`24ef1fbe`):** **PASS**.

---

## 6. Classification & Deliverables

- `WININFER_ENABLE_MOE_SPLIT=1`: **`OPT-IN EXPERIMENTAL`** (default OFF; delivers `+0.2711 tok/s` paired median on Python, `-66.14 ms` `verify_ms`, `-23.2%` `moe_shared_ms`, but reduces MTP acceptance on `geo` and `arith` and increases variance `0.7596 vs 0.3146`).
- **Campaign 043 Production Path:** Retained **DEFAULT-ON** (`--mtp <sidecar> --mtp-drafts 2 --no-cuda --threads 6`).
- **Manifest:** [campaign_044_sha256_manifest.txt](file:///D:/WinInfer/artifacts/campaign_044/campaign_044_sha256_manifest.txt) & [campaign_044_results.json](file:///D:/WinInfer/artifacts/campaign_044/campaign_044_results.json).
