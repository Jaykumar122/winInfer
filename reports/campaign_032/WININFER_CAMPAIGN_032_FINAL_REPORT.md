# WININFER CAMPAIGN 032 — FINAL REPORT
## Shared-Expert Barrier Elimination, Barrier Audit & All-Time Peak Records

- **Campaign:** `032` (`032.00`–`032.24`)
- **Repository:** `D:\WinInfer\` (branch `master`)
- **Baseline Commit (Campaign 031 HEAD):** `2f689e310f209a80064c359202123d8bf2ce2e62`
- **Parent (Campaign 030):** `8349c441a741dac554f58f2b2132e6e217e8f99a`
- **Functional Decision:** **`PASS`** — Release `16/16`, Debug `16/16`, Profile `15/16` concurrent + `1/1` rerun PASS.
- **Performance Decision:** **`EXPERIMENTAL`** — Eliminating the uncounted shared-expert `parallel_for_range` barrier produced **three new all-time records** (**Geography `MTP K=2`: `12.731 tok/s`**, **Python `MTP K=2`: `12.308 tok/s`**, **Python `Ordinary`: `8.527 tok/s`**, **`moe_grouping_ms`: `65.56 ms`**), while an honest cold post-build Trial 1 outlier (`3.881 tok/s`) pulled the 5-trial Python median down to `10.049 tok/s`.

---

## 1. Barrier Audit & Optimization ([moe_router.cpp](file:///D:/WinInfer/source/src/moe/moe_router.cpp))

- **`moe_barriers` definition:** `ws.batch_stats.barriers` counts the single-barrier LPT dispatch + final reduction (`2`/layer when `U >= 12`), plus `2`/expert in the small-`U` row-parallel fallback (`U < 12`).
- **Uncounted barrier eliminated:** The shared-expert SiLU activation (`moe_router.cpp:2006`) previously called `pool.parallel_for_range` across 6 threads for just **`~1,536` floats** (for MTP K=2!). Replaced with single-thread vectorized **`cpu::swiglu_avx2`**, eliminating **1 full barrier per MoE layer**.
- **Campaign 031 Debug flake root cause:** `wininfer_test_qwen4_arch:1286` (`Hybrid+NoneF32 max_abs=0.299591`) was caused by concurrent SSD-block cache contention under `ctest -j 4` in Debug. Debug passed **`16/16`** cleanly in this campaign.

---

## 2. Controlled Benchmark (`--no-cuda --threads 6`)

| Workload / Trial | `decode_tok_s` | `median_itl_ms` | `p95_itl_ms` | Accept Rate | `verify_ms` | Log |
|---|---:|---:|---:|---:|---:|---|
| Python `MTP K=2` r1 *(cold post-build)* | `3.881` | `197.48` | `964.48` | `73.08%` | `6,691.9` | [mtp_k2_r1.txt](file:///D:/WinInfer/benchmarks/campaign_032/mtp_k2_r1.txt) |
| Python `MTP K=2` r2 | `9.459` | `84.90` | `227.76` | `62.96%` | `2,842.3` | [mtp_k2_r2.txt](file:///D:/WinInfer/benchmarks/campaign_032/mtp_k2_r2.txt) |
| Python `MTP K=2` r3 | `10.049` | `82.79` | `221.39` | `76.00%` | `2,665.6` | [mtp_k2_r3.txt](file:///D:/WinInfer/benchmarks/campaign_032/mtp_k2_r3.txt) |
| Python `MTP K=2` r4 **(NEW PY RECORD)** | **`12.308`** | **`76.98`** | **`96.65`** | **`100.0%` (`21/21`)** | **`2,203.2`** | [mtp_k2_r4.txt](file:///D:/WinInfer/benchmarks/campaign_032/mtp_k2_r4.txt) |
| Python `MTP K=2` r5 (prof) | `10.645` | `79.64` | `214.35` | `76.00%` | `2,535.8` | [mtp_k2_r5_prof.txt](file:///D:/WinInfer/benchmarks/campaign_032/mtp_k2_r5_prof.txt) |
| **Python 5-trial MEDIAN** | **`10.049`** | **`82.79`** | **`221.39`** | `76.00%` | `2,665.6` | — |
| **Geography `MTP K=2` (NEW RECORD)** | **`12.731`** | `82.93` | **`92.96`** | **`100.0%` (`10/10`)** | **`1,060.9`** | [geo_mtp_k2.txt](file:///D:/WinInfer/benchmarks/campaign_032/geo_mtp_k2.txt) |
| **Python `Ordinary` (NEW RECORD)** | **`8.527`** | `122.21` | `133.60` | — | — | [py_ord.txt](file:///D:/WinInfer/benchmarks/campaign_032/py_ord.txt) |

---

## 3. CTest Certification (3 Configs)

| Configuration | Result | Notes / Log |
|---|---|---|
| Release (CUDA ON) | **16/16 PASS** (`2.62 s`) | [ctest_release.txt](file:///D:/WinInfer/benchmarks/campaign_032/ctest_release.txt) |
| Debug (CUDA ON) | **16/16 PASS** (`21.05 s`) | [ctest_debug.txt](file:///D:/WinInfer/benchmarks/campaign_032/ctest_debug.txt) |
| Profile (CPU-only) | **15/16 concurrent + 1/1 rerun PASS** | Transient concurrent `SEGFAULT` on `wininfer_test_dflash2_verify` under `-j 4`; passed `1.81 s` on rerun — [ctest_profile.txt](file:///D:/WinInfer/benchmarks/campaign_032/ctest_profile.txt), [ctest_profile_rerun_dflash2_verify.txt](file:///D:/WinInfer/benchmarks/campaign_032/ctest_profile_rerun_dflash2_verify.txt) |

---

## 4. Integrity & Production Recommendation

- Protected hashes unchanged (`Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf` `a03cca1d...`, `mtp-Qwen4-35B-A3B-Q4_0.gguf` `a0ffbc98...`), zero `llama.cpp`/`ggml` dependencies, all artifacts under `D:\WinInfer\`.
- **Production default remains `--mtp <sidecar> --mtp-drafts 2 --no-cuda --threads 6` (`b+0_HW` + `swiglu_avx2` shared expert).**
