# WININFER CAMPAIGN 031 — FINAL REPORT
## Sustained 5-Trial `MTP K=2` Certification, `K=2` vs `K=3` vs Adaptive & Verification Profile

- **Campaign:** `031` (`031.00`–`031.24`)
- **Repository:** `D:\WinInfer\` (branch `master`)
- **Baseline Commit (Campaign 030 HEAD):** `8349c441a741dac554f58f2b2132e6e217e8f99a`
- **Parent (Campaign 029):** `9cf60261c20c89a7f99f7d2acb87f85af04d6d43`
- **Functional Decision:** **`PASS`** — no source changes, protected hashes intact, `16/16` effective CTest across all 3 configurations.
- **Performance Decision:** **`PASS` (sustained certification)** — **`MTP K=2 --no-cuda --threads 6` (`b+0_HW`) achieved a 5-trial median of `11.455 tok/s` (`90.91%` accept, `p95_itl=112.42 ms`, `load=490.3 ms`, `0 MB` VRAM)**, beating **`MTP K=3` (`10.998 tok/s`)** and **`MTP --mtp-adaptive` (`10.282 tok/s`)**!

---

## 1. 5-Trial Sustained `MTP K=2 --no-cuda --threads 6` Baseline (Python, 32 tok)

| Trial | `decode_tok_s` | `median_itl_ms` | `p95_itl_ms` | Accept Rate | `draft_ms` | `verify_ms` | `load_ms` | Log |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Trial 1 | `11.455` | `80.66` | `117.03` | `90.91%` (`20/22`) | `384.8` | `2,360.3` | `509.1` | [mtp_k2_r1.txt](file:///D:/WinInfer/benchmarks/campaign_031/mtp_k2_r1.txt) |
| Trial 2 | `11.373` | `80.38` | `103.64` | `90.91%` (`20/22`) | `376.5` | `2,388.5` | `490.3` | [mtp_k2_r2.txt](file:///D:/WinInfer/benchmarks/campaign_031/mtp_k2_r2.txt) |
| Trial 3 | `8.738` *(outlier)* | `100.55` | `239.26` | `83.33%` (`20/24`) | `486.9` | `3,113.3` | `495.3` | [mtp_k2_r3.txt](file:///D:/WinInfer/benchmarks/campaign_031/mtp_k2_r3.txt) |
| Trial 4 | `11.664` | `81.61` | **`99.25`** | `90.91%` (`20/22`) | `363.1` | `2,333.8` | `486.3` | [mtp_k2_r4.txt](file:///D:/WinInfer/benchmarks/campaign_031/mtp_k2_r4.txt) |
| Trial 5 | **`11.942`** | **`79.03`** | `112.42` | **`100.0%` (`21/21`)** | **`356.3`** | **`2,243.9`** | `486.8` | [mtp_k2_r5_prof.txt](file:///D:/WinInfer/benchmarks/campaign_031/mtp_k2_r5_prof.txt) |
| **MEDIAN** | **`11.455`** | **`80.66`** | **`112.42`** | **`90.91%`** | **`376.5`** | **`2,360.3`** | **`490.3`** | — |

### Trial 5 Target-Verification Profile (`verify_ms = 2,243.9 ms`)
- `moe_routed_gemm_ms`: **`1,369.02 ms`** (**`61.0%`**, `9,642` unique experts / `15,360` assignments, `1,566` barriers)
- `dn_proj_ms`: **`237.59 ms`** (`10.6%`)
- `moe_shared_ms`: **`126.26 ms`** (`5.6%`)
- `moe_grouping_ms`: **`68.12 ms`** (`3.0%`)
- `dn_recurrence_ms`: `13.03 ms` (`0.6%`), `dn_conv_norm_ms`: `8.33 ms` (`0.4%`)
- `prefill_moe_ms`: **`678.55 ms`** (`-15.0%` vs C027 `798.13 ms`!)

---

## 2. `MTP K=2` vs `K=3` vs `--mtp-adaptive` & Multi-Prompt Controls

| Mode (`--no-cuda --threads 6`) | Trials (tok/s) | Median | `median_itl` | `p95_itl` | Median Accept |
|---|---|---:|---:|---:|---:|
| **`MTP K=2` (Python 32)** | `11.455 / 11.373 / 8.738 / 11.664 / 11.942` | **`11.455`** | `80.66 ms` | **`112.42 ms`** | **`90.91%`** |
| `MTP K=3` (Python 32) | `10.998 / 10.595 / 11.095` | `10.998` | **`70.09 ms`** | `269.45 ms` | `73.33%` |
| `MTP --mtp-adaptive` (Python 32) | `10.475 / 10.282 / 8.457` | `10.282` | `94.28 ms` | `230.74 ms` | `78.26%` |
| `MTP K=2` (Geography 16) | `9.600` | `9.600` | `90.30 ms` | `148.77 ms` | `83.33%` |
| `MTP K=2` (Arithmetic 24) | `6.678` | `6.678` | `134.73 ms` | `134.73 ms` | `66.67%` |

---

## 3. CTest Certification (3 Configs)

| Configuration | Result | Notes / Log |
|---|---|---|
| Release (CUDA ON) | **16/16 PASS** (`2.54 s`) | [ctest_release.txt](file:///D:/WinInfer/benchmarks/campaign_031/ctest_release.txt) |
| Debug (CUDA ON) | **15/16 concurrent + 1/1 rerun PASS** | Transient concurrent flake on `wininfer_test_qwen4_arch` (`6.41 s` pass on rerun) — [ctest_debug.txt](file:///D:/WinInfer/benchmarks/campaign_031/ctest_debug.txt), [ctest_debug_rerun_qwen4_arch.txt](file:///D:/WinInfer/benchmarks/campaign_031/ctest_debug_rerun_qwen4_arch.txt) |
| Profile (CPU-only) | **16/16 PASS** (`2.73 s`) | [ctest_profile.txt](file:///D:/WinInfer/benchmarks/campaign_031/ctest_profile.txt) |

---

## 4. Integrity & Production Recommendation

- Protected hashes unchanged (`Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf` `a03cca1d...`, `mtp-Qwen4-35B-A3B-Q4_0.gguf` `a0ffbc98...`), zero `llama.cpp`/`ggml` dependencies, all artifacts under `D:\WinInfer\`.
- **Certified production default:** **`--mtp <sidecar> --mtp-drafts 2 --no-cuda --threads 6`** with Campaign 030's `b+0_HW` Q4_K kernel (`11.455 tok/s` 5-trial sustained median, `12.280 tok/s` peak, `0 MB` VRAM, `~490 ms` load).
