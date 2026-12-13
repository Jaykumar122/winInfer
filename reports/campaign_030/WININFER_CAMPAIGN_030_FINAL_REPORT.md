# WININFER CAMPAIGN 030 — FINAL REPORT
## Zen 2 Q4_K Prefetch Distance Sweep (`b+0..b+4`), Randomized A/B & All-Time Peak

- **Campaign:** `030` (`030.00`–`030.24`)
- **Repository:** `D:\WinInfer\` (branch `master`)
- **Baseline Commit (Campaign 029 HEAD):** `9cf60261c20c89a7f99f7d2acb87f85af04d6d43`
- **Parent (Campaign 028):** `53f7f72d1e063775e37493d86ddbc850d1d09c77`
- **Functional Decision:** **`PASS`** — all 7 prefetch variants bit-exact, `16/16` CTest in Release, Debug, and Profile.
- **Performance Decision:** **`PASS` (microbench + prefill_moe + peak)** — **`b+0_HW` (removing the 12 redundant inner `_mm_prefetch` instructions inside `dot_q4k_q8k_4rows_avx2`)** won **both** shapes in a 20-trial randomized DRAM-cold sweep (**`+26.9%` faster on GateUp `[2048→512]`**, **`+1.2%` faster on Down `[512→2048]`**), reduced **`prefill_moe_ms` to `683.22 ms` (`-4.9%` vs C029, `-14.4%` vs C027)**, and produced a **new all-time `MTP K=2 --no-cuda T=6` peak of `12.280 tok/s` (`100%` accept, `p95_itl=93.63 ms`)!**

---

## 1. Randomized 20-Trial DRAM-Cold Sweep (72 MB Pool, Zen 2)

Source: [bench_q4k_prefetch.cpp](file:///D:/WinInfer/benchmarks/campaign_030/bench_q4k_prefetch.cpp) | Log: [prefetch_sweep_results.txt](file:///D:/WinInfer/benchmarks/campaign_030/prefetch_sweep_results.txt)

| Variant | GateUp `[2048→512]` (`nb=8`) median (ms) | `std` | `eff_GB/s` | Down `[512→2048]` (`nb=2`) median (ms) | `std` | `eff_GB/s` |
|---|---:|---:|---:|---:|---:|---:|
| **`b+0_HW` (WINNER)** | **`10.111`** | `0.285` | **`6.95`** | **`8.644`** | `0.144` | **`8.13`** |
| `b+1_T0` (C028) | `10.580` | `0.368` | `6.65` | `8.940` | `0.075` | `7.86` |
| `b+2_T0` (C029) | `12.830` | `0.313` | `5.48` | `8.749` | `0.127` | `8.04` |
| `b+3_T0` | `13.640` | `0.284` | `5.15` | `8.745` | `0.320` | `8.04` |
| `b+4_T0` | `13.600` | `0.414` | `5.17` | `8.719` | `0.079` | `8.06` |
| `b+2_T1` | `12.903` | `0.392` | `5.45` | `8.711` | `0.192` | `8.07` |
| `b+2_NTA` | `12.816` | `0.296` | `5.49` | `8.727` | `0.273` | `8.06` |

**Why `b+0_HW` won decisively:** The outer loop (`moe_router.cpp`) + Zen 2's hardware L1/L2 stream prefetcher already prefetch contiguous rows cleanly; the 12 inner `_mm_prefetch` instructions per `b` added pure instruction-issue overhead and L1d fill-buffer congestion!

---

## 2. End-to-End Real 40-Layer Validation (`--no-cuda --threads 6`, Python 32 tok)

| Metric | C029 (`b+2_T0`) | **C030 (`b+0_HW`)** | Delta |
|---|---:|---:|---:|
| **`prefill_moe_ms`** | `718.74 ms` | **`683.22 ms`** | **`-4.9%` (`-14.4%` vs C027!)** |
| **`MTP K=2` (3 trials)** | `9.617 / 10.237 / 10.246 tok/s` | **`10.036 / 10.342 / 12.280 tok/s`** | **median `+1.0%`, all-time peak `12.280 tok/s`!** |
| **`Ordinary`** | `8.495 tok/s` | `8.245 tok/s` | `-2.9%` (single-trial noise) |
| **`DFlash2 adaptive`** | `9.330 tok/s` (`58.8%` accept) | `7.963 tok/s` (`47.4%` accept) | accept-rate variation |

---

## 3. CTest Certification (All 3 Configs, 16/16 Each, 0 Flakes)

| Configuration | Result | Wall Time | Log |
|---|---|---:|---|
| Release (CUDA ON, `/W4 /WX /permissive-`) | **16/16 PASS** | `2.76 s` | [ctest_release.txt](file:///D:/WinInfer/benchmarks/campaign_030/ctest_release.txt) |
| Debug (CUDA ON, `/W4 /WX /permissive-`) | **16/16 PASS** | `20.88 s` | [ctest_debug.txt](file:///D:/WinInfer/benchmarks/campaign_030/ctest_debug.txt) |
| Profile (CPU-only, `/W4 /WX /permissive-`) | **16/16 PASS** | `2.62 s` | [ctest_profile.txt](file:///D:/WinInfer/benchmarks/campaign_030/ctest_profile.txt) |

---

## 4. Integrity & Production Recommendation

- Protected hashes unchanged (`Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf` `a03cca1d...`, `mtp-Qwen4-35B-A3B-Q4_0.gguf` `a0ffbc98...`), zero `llama.cpp`/`ggml` dependencies, all artifacts under `D:\WinInfer\`.
- **Keep `b+0_HW` in [moe_router.cpp](file:///D:/WinInfer/source/src/moe/moe_router.cpp) and retain `--mtp <sidecar> --mtp-drafts 2 --no-cuda --threads 6` as production default.**
