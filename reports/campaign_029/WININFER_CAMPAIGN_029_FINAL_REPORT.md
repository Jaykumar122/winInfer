# WININFER CAMPAIGN 029 — FINAL REPORT
## Q4_K Routed-GEMM Prefetch Tuning (`b+2`) & Multi-Trial Decode Validation

- **Campaign:** `029` (`029.00`–`029.24`)
- **Repository:** `D:\WinInfer\` (branch `master`)
- **Baseline Commit (Campaign 028 HEAD):** `53f7f72d1e063775e37493d86ddbc850d1d09c77`
- **Parent (Campaign 027):** `025c1c0cb77926fd8244a0d8c7b4b1f942550cf2`
- **Functional Decision:** **`PASS`** — bit-exact arithmetic, zero extra RAM, `16/16` CTest across all 3 configurations.
- **Performance Decision:** **`EXPERIMENTAL`** — small, consistent component-level wins (`prefill_moe_ms -2.1%`, `moe_routed_gemm_ms -0.8%`, `Ordinary +0.6%`, `DFlash2 p95 ITL -10.5%`). **Retain `--mtp <sidecar> --mtp-drafts 2 --no-cuda --threads 6` as production default.**

---

## 1. Change Implemented ([moe_router.cpp](file:///D:/WinInfer/source/src/moe/moe_router.cpp))

- Increased `dot_q4k_q8k_4rows_avx2` software prefetch distance from `b+1` (`144 B` ahead) to `b+2` (`288 B` ahead) across all 3 cache lines (`+0`, `+64`, `+128`) of all 4 weight rows to better hide Zen 2 DDR4-3200 DRAM miss latency on random routed experts.

---

## 2. Controlled Before vs After (`--no-cuda --threads 6`, Python 32 tok)

| Metric | C028 (`b+1`) | **C029 (`b+2`)** | Delta |
|---|---:|---:|---:|
| `moe_routed_gemm_ms` | `1,637.11 ms` | **`1,624.82 ms`** | **`-0.8%`** |
| `prefill_moe_ms` | `733.89 ms` | **`718.74 ms`** | **`-2.1%`** |
| `moe_grouping_ms` | `68.38 ms` | **`67.71 ms`** | **`-1.0%`** |
| `Ordinary` | `8.441 tok/s` | **`8.495 tok/s`** | **`+0.6%`** |
| `DFlash2 adaptive` | `9.368 tok/s` (`p95=303.8 ms`) | **`9.330 tok/s` (`p95=271.9 ms`)** | `-0.4%` tok/s, **`-10.5%` p95 ITL** |
| `MTP K=2` (3 trials) | `8.874–11.729 tok/s` | **`9.617 / 10.237 / 10.246 tok/s`** (median **`10.237`**) | Consistent (`p95=202–227 ms`) |

Raw logs: [b2_mtp_r1.txt](file:///D:/WinInfer/benchmarks/campaign_029/b2_mtp_r1.txt), [b2_mtp_r2.txt](file:///D:/WinInfer/benchmarks/campaign_029/b2_mtp_r2.txt), [b2_mtp_r3.txt](file:///D:/WinInfer/benchmarks/campaign_029/b2_mtp_r3.txt), [b2_ord.txt](file:///D:/WinInfer/benchmarks/campaign_029/b2_ord.txt), [b2_df_prof.txt](file:///D:/WinInfer/benchmarks/campaign_029/b2_df_prof.txt).

---

## 3. CTest Certification (All 3 Configs, 16/16 Each, 0 Flakes)

| Configuration | Result | Wall Time | Log |
|---|---|---:|---|
| Release (CUDA ON, `/W4 /WX /permissive-`) | **16/16 PASS** | `2.62 s` | [ctest_release.txt](file:///D:/WinInfer/benchmarks/campaign_029/ctest_release.txt) |
| Debug (CUDA ON, `/W4 /WX /permissive-`) | **16/16 PASS** | `21.05 s` | [ctest_debug.txt](file:///D:/WinInfer/benchmarks/campaign_029/ctest_debug.txt) |
| Profile (CPU-only, `/W4 /WX /permissive-`) | **16/16 PASS** | `2.57 s` | [ctest_profile.txt](file:///D:/WinInfer/benchmarks/campaign_029/ctest_profile.txt) |

---

## 4. Integrity & Production Recommendation

- Protected hashes unchanged (`Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf` `a03cca1d...`, `mtp-Qwen4-35B-A3B-Q4_0.gguf` `a0ffbc98...`), zero `llama.cpp`/`ggml` dependencies, all artifacts under `D:\WinInfer\`.
- **Production default remains `--mtp <sidecar> --mtp-drafts 2 --no-cuda --threads 6`.**
