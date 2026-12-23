# WININFER CAMPAIGN 027 — FINAL REPORT
## Target-Verification Profiling, `--no-cuda` Breakthrough & Multi-Prompt Validation

- **Campaign:** `027` (`027.00`–`027.24`)
- **Repository:** `D:\WinInfer\` (branch `master`)
- **Baseline Commit (Campaign 026 HEAD):** `6b0e30cfe543df5addb07812544e86c045f9cf60`
- **Parent (Campaign 025):** `c615dda20b4338bcfa7274c769d440d6b14fd038`
- **Functional Decision:** **`PASS`** — zero code regressions, `16/16` CTest in Release, Debug, and Profile.
- **Performance Decision:** **`EXPERIMENTAL` (opt-in)** — **Running `--no-cuda` slashed DFlash2 target verification time by `22.1%` (`3,583.6 → 2,792.2 ms`) and pushed DFlash2 `adaptive` to `9.759 tok/s` (`9.685` repeat, `58.8%–60.6%` accept, `0 MB` VRAM) — beating Ordinary `--no-cuda` (`8.110 tok/s`) by `+20.3%`!** **`MTP K=2 --no-cuda` leads overall at `11.192 tok/s` (`90.91%` accept, `478 ms` load, `0 MB` VRAM) and remains the production default and fallback.**

---

## 1. Key Discovery: `--no-cuda` Eliminates 40-Layer PCIe Launch/Sync Overhead

Profiling real 40-layer Qwen4-35B-A3B-Q4_K_M speculative verification ([py_adaptive_profile.txt](file:///D:/WinInfer/benchmarks/campaign_027/py_adaptive_profile.txt)) showed:
- `moe_routed_gemm_ms = 1,755.29 ms` (`12,487` unique experts / `20,800` assignments, `1,320` barriers)
- `moe_shared_ms = 184.83 ms`, `moe_grouping_ms = 101.09 ms`
- `dn_proj_ms = 190.41 ms`, `dn_recurrence_ms = 25.13 ms`, `dn_conv_norm_ms = 8.73 ms`
- `gpu_ops = 16,026` (across 40 layers, GTX 1650 PCIe Gen 3 x8 H2D/D2H transfers + sync dominate small batch widths `3..5`)

Switching to **CPU-only AVX2 (`--no-cuda`)** immediately beat CUDA across **both** MTP K=2 and DFlash2!

---

## 2. Controlled Multi-Prompt Benchmark (`threads=6`, `Release`)

### Python (`"Write a Python function to add two numbers."`, `max_tokens=32`)

| Mode | `decode_tok_s` | `median_itl_ms` | `p95_itl_ms` | Accept Rate | Verify (ms) | Load (ms) | Peak RAM / VRAM | Log |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **MTP K=2 + `--no-cuda`** | **`11.192`** | `80.50` | **`123.53`** | **`90.91%`** (`20/22`) | **`2,432.3`** | **`478.3`** | `9,954 / 0 MB` | [py_mtp_nocuda.txt](file:///D:/WinInfer/benchmarks/campaign_027/py_mtp_nocuda.txt) |
| **MTP K=2 + CUDA** | `11.070` | `78.39` | `249.20` | `79.17%` (`19/24`) | `2,582.1` | `1,547.5` | `10,177 / 2,088 MB` | [py_mtp_cuda.txt](file:///D:/WinInfer/benchmarks/campaign_027/py_mtp_cuda.txt) |
| **DFlash2 `adaptive` + `--no-cuda` (r1)** | **`9.759`** | **`74.53`** | `281.39` | `58.82%` (`20/34`) | **`2,792.2`** | — | `10,312 / 0 MB` | [py_adaptive_nocuda.txt](file:///D:/WinInfer/benchmarks/campaign_027/py_adaptive_nocuda.txt) |
| **DFlash2 `adaptive` + `--no-cuda` (r2)** | **`9.685`** | `83.38` | `294.30` | **`60.61%`** (`20/33`) | `2,818.1` | — | `10,273 / 0 MB` | [py_df_adapt_nocuda_r2.txt](file:///D:/WinInfer/benchmarks/campaign_027/py_df_adapt_nocuda_r2.txt) |
| **DFlash2 `w3` + `--no-cuda`** | `8.641` | **`69.81`** | `273.41` | `46.15%` (`18/39`) | `3,136.4` | — | `10,324 / 0 MB` | [py_df_w3_nocuda.txt](file:///D:/WinInfer/benchmarks/campaign_027/py_df_w3_nocuda.txt) |
| **Ordinary + `--no-cuda`** | `8.110` | `122.72` | `162.39` | — | — | — | `9,139 / 0 MB` | [py_ord_nocuda.txt](file:///D:/WinInfer/benchmarks/campaign_027/py_ord_nocuda.txt) |
| **DFlash2 `adaptive` + CUDA** | `7.915` | `94.11` | `333.22` | `52.78%` (`19/36`) | `3,583.6` | `1,887.4` | `10,414 / 2,292 MB` | [py_adaptive_profile.txt](file:///D:/WinInfer/benchmarks/campaign_027/py_adaptive_profile.txt) |
| **DFlash2 `adaptive` + `tiled4x16` + CUDA** | `7.791` | `86.43` | `381.50` | `52.78%` (`19/36`) | `3,642.9` | `1,733.7` | `10,380 / 2,292 MB` | [py_adaptive_tiled4x16.txt](file:///D:/WinInfer/benchmarks/campaign_027/py_adaptive_tiled4x16.txt) |

### Geography & Arithmetic (`DFlash2 adaptive + --no-cuda`)

| Prompt | C025 (`w7` CUDA) | **C027 (`adaptive` `--no-cuda`)** | Gain vs C025 | Log |
|---|---:|---:|---:|---|
| **Geography** (16 tok) | `4.551 tok/s` (`23.1%`) | **`7.711 tok/s` (`47.1%` accept)** | **`+69.4%`** | [geo_df_adapt_nocuda.txt](file:///D:/WinInfer/benchmarks/campaign_027/geo_df_adapt_nocuda.txt) |
| **Arithmetic** (11 tok) | `2.374 tok/s` (`5.4%`) | **`5.575 tok/s` (`18.8%` accept)** | **`2.35×`** | [arith_df_adapt_nocuda.txt](file:///D:/WinInfer/benchmarks/campaign_027/arith_df_adapt_nocuda.txt) |

---

## 3. Full DFlash2 Engineering Arc (C023 → C027)

| Campaign | Milestone | Python Accept | Python Decode tok/s | Speedup vs C024 |
|---|---|---:|---:|---:|
| C023 | Live verify/rollback (anchor reuse) | `0.0%–1.4%` *(arith/geo)* | `1.61–2.49` | — |
| C024 | 8-pos masked-input + shared `lm_head` | `5.80%` | `2.678` | `1.00×` |
| C025 | Full committed context-KV history (`w7`) | `34.38%` | `5.928` | `2.21×` |
| C026 | Causal EMA-adaptive width `{2, 3, 4}` | `54.29%` | `7.952` | `2.97×` |
| **C027** | **CPU-only `--no-cuda` verification** | **`58.8%–60.6%`** | **`9.685–9.759`** | **`3.64×`** |

---

## 4. CTest Certification (All 3 Configs, 16/16 Each, 0 Flakes)

| Configuration | Result | Wall Time | Log |
|---|---|---:|---|
| Release (CUDA ON, `/W4 /WX /permissive-`) | **16/16 PASS** | `2.77 s` | [ctest_release.txt](file:///D:/WinInfer/benchmarks/campaign_027/ctest_release.txt) |
| Debug (CUDA ON, `/W4 /WX /permissive-`) | **16/16 PASS** | `20.94 s` | [ctest_debug.txt](file:///D:/WinInfer/benchmarks/campaign_027/ctest_debug.txt) |
| Profile (CPU-only, `/W4 /WX /permissive-`) | **16/16 PASS** | `2.37 s` | [ctest_profile.txt](file:///D:/WinInfer/benchmarks/campaign_027/ctest_profile.txt) |

---

## 5. Integrity & Final Decision

- Protected hashes unchanged (`Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf` `a03cca1d...`, `mtp-Qwen4-35B-A3B-Q4_0.gguf` `a0ffbc98...`), zero `llama.cpp`/`ggml` runtime dependencies, all artifacts under `D:\WinInfer\`.
- **No source files modified in C027** — pure profiling, ablation, and measurement certification.
- **MTP K=2 (`11.192 tok/s` with `--no-cuda`) remains the production default and fallback.**
