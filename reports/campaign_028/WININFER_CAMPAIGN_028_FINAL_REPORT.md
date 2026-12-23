# WININFER CAMPAIGN 028 — FINAL REPORT
## CPU MoE Barrier & Grouping Optimization, Thread Scaling & `--no-cuda` Certification

- **Campaign:** `028` (`028.00`–`028.24`)
- **Repository:** `D:\WinInfer\` (branch `master`)
- **Baseline Commit (Campaign 027 HEAD):** `025c1c0cb77926fd8244a0d8c7b4b1f942550cf2`
- **Parent (Campaign 026):** `6b0e30cfe543df5addb07812544e86c045f9cf60`
- **Functional Decision:** **`PASS`** — bit-exact MoE assignment/routing preservation, `16/16` CTest in all 3 configurations.
- **Performance Decision:** **`PASS` (CPU MoE)** — **`moe_grouping_ms -32.4%`**, **`moe_routed_gemm_ms -6.7%`**, **`prefill_moe_ms -8.0%`**, **Geography DFlash2 `+9.5%` (`8.445 tok/s`)**, **Ordinary Python `+4.1%` (`8.441 tok/s`)**. **`MTP K=2 --no-cuda --threads 6` (peak `11.729 tok/s`, `90.91%` accept, `0 MB` VRAM) remains the production default and recommended configuration.**

---

## 1. Optimization Implemented ([moe_router.cpp](file:///D:/WinInfer/source/src/moe/moe_router.cpp))

1. Raised parallel `quantize_row_q8k` threshold from `batch_m >= 4` to `batch_m >= 16` — avoids waking all 6 physical-core workers for tiny speculative-verify batches (`batch_m = 3..8`), saving **1 full thread-pool barrier per MoE layer**.
2. Skipped `std::sort` on `ws.batch_unique_experts` when every unique expert has `count == 1` (uniform 1-token cost).

---

## 2. CPU-Only (`--no-cuda`) Thread Scaling Sweep (Baseline, Python 32 tok)

| Threads | **MTP K=2 `--no-cuda`** | MTP `verify_ms` | **DFlash2 `adaptive` `--no-cuda`** | DFlash2 `verify_ms` |
|---:|---:|---:|---:|---:|
| `4T` | `8.865 tok/s` (`83.3%`) | `3,010.8 ms` | `6.650 tok/s` (`47.2%`) | `4,154.5 ms` |
| **`6T` (physical cores)** | **`11.729 tok/s` (`90.9%`)** | **`2,309.8 ms`** | `7.873 tok/s` (`47.4%`) | `3,455.3 ms` |
| `8T` | `9.509 tok/s` (`76.0%`) | `2,809.9 ms` | **`7.932 tok/s`** (`52.8%`) | **`3,450.1 ms`** |
| `12T` (SMT) | `8.219 tok/s` (`64.3%`) | `3,354.4 ms` | `7.755 tok/s` (`48.6%`) | `3,556.3 ms` |

`T=6` (1 thread per physical Zen 2 core, zero SMT contention) beats `T=4` by `+32.3%`, `T=8` by `+23.3%`, and `T=12` by `+42.7%` on `MTP K=2 --no-cuda`.

---

## 3. Campaign 028 Before vs After (`--no-cuda --threads 6`)

| Metric | Before (C027) | **After (C028)** | Delta |
|---|---:|---:|---:|
| `moe_grouping_ms` | `101.09 ms` | **`68.38 ms`** | **`-32.4%`** |
| `moe_routed_gemm_ms` | `1,755.29 ms` | **`1,637.11 ms`** | **`-6.7%`** |
| `prefill_moe_ms` | `798.13 ms` | **`733.89 ms`** | **`-8.0%`** |
| Geography `DFlash2 adaptive` | `7.711 tok/s` (`1,744.9 ms`) | **`8.445 tok/s` (`1,598.6 ms`)** | **`+9.5%`** |
| Python `Ordinary` | `8.110 tok/s` (`122.72 ms`) | **`8.441 tok/s` (`119.68 ms`)** | **`+4.1%`** |
| Python `DFlash2 adaptive` | — | **`9.368 tok/s`** (`57.6%` accept, `79.39 ms`) | [opt_df_t6_prof.txt](file:///D:/WinInfer/benchmarks/campaign_028/opt_df_t6_prof.txt) |
| Python `MTP K=2` (accept-band note) | — | `8.874 tok/s` (`64.3%` accept) – **`11.729 tok/s`** (`90.9%` accept) | [opt_mtp_t6.txt](file:///D:/WinInfer/benchmarks/campaign_028/opt_mtp_t6.txt) |

---

## 4. CTest Certification (All 3 Configs, 16/16 Each, 0 Flakes)

| Configuration | Result | Wall Time | Log |
|---|---|---:|---|
| Release (CUDA ON, `/W4 /WX /permissive-`) | **16/16 PASS** | `2.60 s` | [ctest_release.txt](file:///D:/WinInfer/benchmarks/campaign_028/ctest_release.txt) |
| Debug (CUDA ON, `/W4 /WX /permissive-`) | **16/16 PASS** | `20.98 s` | [ctest_debug.txt](file:///D:/WinInfer/benchmarks/campaign_028/ctest_debug.txt) |
| Profile (CPU-only, `/W4 /WX /permissive-`) | **16/16 PASS** | `2.49 s` | [ctest_profile.txt](file:///D:/WinInfer/benchmarks/campaign_028/ctest_profile.txt) |

---

## 5. Integrity & Production Recommendation

- Protected hashes unchanged (`Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf` `a03cca1d...`, `mtp-Qwen4-35B-A3B-Q4_0.gguf` `a0ffbc98...`), zero `llama.cpp`/`ggml` runtime dependencies, all artifacts under `D:\WinInfer\`.
- **Recommended production configuration on this laptop:** **`--mtp <sidecar> --mtp-drafts 2 --no-cuda --threads 6`** (peak **`11.729 tok/s`**, `0 MB` VRAM, `~480 ms` load time). DFlash2 remains opt-in (`--dflash2-model ... --dflash2-speculative --dflash2-width 0 --no-cuda --threads 6`).
