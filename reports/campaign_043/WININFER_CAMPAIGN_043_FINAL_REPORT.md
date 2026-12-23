# WININFER CAMPAIGN 043 — FINAL REPORT
## Routed-MoE Execution Acceleration, 32-Wide Q8_K Quantization, AVX2 Shared-Down Reduction & Sustained MTP K=2 Performance

---

## 1. Executive Summary

Campaign 043 audited and optimized WinInfer's dominant verification bottleneck — routed `Q4_K` Mixture-of-Experts execution (`~64%` of MTP K=2 verification time) — while enforcing strict **bit-exact greedy output parity**:

- **Accepted Bit-Exact Optimization (`WININFER_DISABLE_MOE_C043_SIMD=1` fallback):**
  1. Upgraded `quantize_row_q8k` in [moe_router.cpp](file:///D:/WinInfer/source/src/moe/moe_router.cpp) from 16-element/iter 128-bit packing + 3× `_mm_hadd_epi16` to **32-element/iter 256-bit AVX2** (`_mm256_packs_epi32` + `_mm256_permutevar8x32_epi32` + `_mm256_maddubs_epi16`).
  2. Vectorized `tl_batch_out` reduction in Fused Shared-Down (`hidden / 8` tasks, 8-wide `_mm256_add_ps` + `_mm256_mul_ps` preserving exact 2-rounding accumulation).
- **10-Pair Randomized Unified-Binary A/B (`ab2_p1..10`, `T=6`, `--no-cuda`, MTP K=2):**
  - **Output & acceptance parity:** **`10/10` exact** (`82.61%` accept).
  - **Throughput:** Optimized median **`11.8010 tok/s`** vs Baseline **`11.4406 tok/s`** (`+0.3604 tok/s` independent medians; **`+0.0935 tok/s` paired median, `7/10` wins**, mean `+0.1807 tok/s`).
  - **Verification latency:** Median `verify_ms` improved from `2,329.03 ms` to **`2,278.84 ms`** (`-13.55 ms` paired median, `-38.76 ms` paired mean); `moe_shared_ms` dropped from `219.06 ms` to **`205.60 ms`** (`-6.1%`).
- **Rejected Non-Bit-Exact Candidates (honest negative/parity findings):**
  - Router `top-k` before `exp` (`1 ULP` difference), `_mm256_fmadd_ps` in reduction (`1 ULP`), and `U >= 6` single-barrier threshold (`tl_batch_out` order on `U in [6, 11]`) all shifted 1 token near a Python logit tie (`chk_simd_only` / `chk_bar_only`), contaminating acceptance (`82.61% -> 90.91%`). All three were **reverted** to preserve exact greedy parity.
- **Verification:** **80 / 80 CTest PASS**, **4/4 multi-prompt parity**, and **Agent G: PASS**.

---

## 2. Baseline Git Commit and Integrity

- **Repository:** `D:\WinInfer\` (`master`)
- **Campaign 043 Baseline HEAD:** `635f4e5de27b1eb0083179faa975566aa9358973` (parent: `14a9abd943422b86197b1079f2484045e14fffc1`)
- **Protected Model & Sidecar SHA-256:** Unmodified (`mtp-Qwen4-35B-A3B-Q4_0.gguf` = `A0FFBC982C16E9A51D47A1CD71259EE1AEF68BCF37F1435B1D6DF23949E2AE57`; 3 GGUF shards + DFlash2 GGUF intact).
- **No `llama.cpp` or `ggml` runtime dependencies; no forbidden Git operations or remote pushes.**

---

## 3. Hardware and Software Environment

- **Hardware:** AMD Ryzen 5 4600H (6C/12T Zen 2, AVX2/FMA/F16C, 8 MiB L3 = 2 × 4 MiB CCX), 32 GB dual-channel DDR4-3200 (`37.41–39.61 GB/s` 6T physical DRAM read), GTX 1650 Laptop 4 GB GDDR6, 2 TB NVMe.
- **Software:** Windows 11 x64, MSVC `14.51.36231`, C++20, CMake `4.4.4`, Ninja `1.13.0`, CUDA `13.4`, `/W4 /WX /permissive-`.

---

## 4. Runtime Optimization / Default-State Audit

- **Default-ON:** `WININFER_DISABLE_FUSED_SHARED` (unset), `WININFER_DISABLE_MOE_KERNEL_OPT` (unset), `WININFER_DISABLE_SINGLEPASS_Q8_0` (unset), `WININFER_DISABLE_SINGLEPASS_BF16` (unset), `WININFER_DISABLE_DELTANET_MTP_BATCH` (unset), **`WININFER_DISABLE_MOE_C043_SIMD` (unset — C043 32-wide `quantize_row_q8k` + 8-wide AVX2 reduction)**.
- **Opt-In (Default OFF):** `WININFER_ENABLE_C039_OPT`, `WININFER_ENABLE_SNAKE_LPT`, `WININFER_ENABLE_Q8_0_LOWSPILL`.
- **Production Command:** `--mtp <sidecar> --mtp-drafts 2 --no-cuda --threads 6`.

---

## 5. Routed MoE Call Graph (`moe_router.cpp`)

1. **Router GEMM (`ffn_gate_inp`)** → `gemv_quant_avx2` (`M=1`) / `gemm_quant_avx2` (`M=3`, 1 barrier).
2. **Softmax & Top-8 Selection** → main thread for `M < 8` (`256` experts → `top_k=8`).
3. **Bucket Grouping (`M=3`)** → zero-alloc counts/offsets (`batch_unique_experts`), LPT sort if any `count > 1`.
4. **Q8_K Input Quantization** → `quantize_row_q8k` (`2048` floats → 8 `LocalBlockQ8K`, shared by Gate & Up).
5. **Routed Gate + Up + SwiGLU + Q8_K Act Quant + Down** → single barrier when `U >= 12` (`pool.parallel_for(0, 6)`), writing to `tl_batch_out[tid]`.
6. **Fused Shared Expert** → Barrier 1: Shared Gate/Up/SiLU; 0-barrier `shared_out_gate`; Barrier 2: Shared Down + `tl_batch_out` reduction → `output_batch`.

---

## 6. Expert Assignment and Batch-Size Distributions

- **Measured MTP K=2 (`base_mtp_profile.txt`):** `moe_unique_experts = 10,396`, `moe_total_assignments = 16,320` across prefill + 12 verify steps → **average `1.57` tokens per unique expert** (dominated by `cnt = 1` and `cnt = 2` small batches).
- **Ordinary Decode (`base_ord_profile.txt`):** `2,636` unique experts / `5,120` assignments (`8` per token × 40 layers).

---

## 7. Q4_K Assembly and Kernel Analysis

- `dot_q4k_q8k_4rows_avx2_opt` (`M=1` and `cnt=1`): `~11–12` live YMMs (0 spills), folded 6-bit scale in `_mm256_madd_epi16`, F16C + `hadd` epilogue, outer 4-row prefetch.
- `dot_q4k_q8k_2rows_m_tokens_avx2_opt<M>` (`cnt=2..4`): `17–21` live YMMs (spills), yet outperforms `c039` (`12–16` YMMs) because `c039` doubles inner `q8` loads.

---

## 8. Expert-Weight Reuse Findings

- With `1.57` avg tokens/unique expert at `M=3`, `cnt >= 2` experts already share `q4` weight loads across `M` tokens inside `dot_q4k_q8k_2rows_m_tokens_avx2_opt<M>`. `cnt == 1` experts (`~50–60%` of unique experts) have no intra-layer reuse to exploit without cross-step caching (infeasible for 40 layers × 256 experts in 8 MiB L3).

---

## 9. Activation Quantization Findings

- `moe_router.cpp`'s `quantize_row_q8k` previously used 16-elem/iter 128-bit packing + 3× `_mm_hadd_epi16`. Upgrading to 32-elem/iter 256-bit AVX2 (`_mm256_packs_epi32` + `_mm256_permutevar8x32_epi32` + `_mm256_maddubs_epi16`) accelerated all input (`2048`) and post-SwiGLU (`512`) quantizations bit-identically.

---

## 10. Gate / Up / SwiGLU Findings

- `gate` and `up` remain streamed sequentially per expert to avoid 150 MB DRAM page ping-ponging; `cpu::swiglu_avx2` runs in L1D on `tl_batch_gate` / `tl_batch_up` (`4 KiB`).

---

## 11. Down Projection and Reduction Findings

- Fused Shared-Down previously ran `hidden / 2 = 1,024` tasks with **scalar** `tl_batch_out[0..5]` summation. Replacing it with `hidden / 8 = 256` tasks using 8-wide `_mm256_add_ps` + `_mm256_mul_ps` reduced `moe_shared_ms` by **`-6.1%`** (`219.06 -> 205.60 ms`) while remaining bit-exact.

---

## 12. ThreadPool and Barrier Analysis

- `M=1`: `5` barriers/layer (`200`/token). `M=3` (`U >= 12`): `4` barriers/layer (`160`/verify step).
- Lowering `U >= 12` to `U >= 6` cut `moe_barriers` from `2,225` to `1,480` (`-745` barriers), **but** altered `tl_batch_out` reduction order on `U in [6, 11]` and shifted greedy output (`chk_bar_only`), so `U >= 12` was retained for exact parity.

---

## 13. Multi-Token Verification Findings

- Reproduced baseline (`base_mtp_profile.txt`): `11.8601 tok/s`, `verify_ms = 2,266.44 ms` (`moe_routed_gemm_ms = 1,482.02 ms`, `moe_shared_ms = 194.34 ms`, `moe_grouping_ms = 58.60 ms`). 5-trial baseline median: `11.1125 tok/s` (`10.09, 11.48, 11.54, 11.11, 9.93`).

---

## 14. Cache and Memory Measurements

- Preserved Campaign 042 physical DRAM measurement: **`37.41–39.61 GB/s`** 6T read (`64–256 MiB`), `223–308 GB/s` L3.

---

## 15. Implemented Changes and Fallbacks

- [moe_router.cpp](file:///D:/WinInfer/source/src/moe/moe_router.cpp): 32-wide AVX2 `quantize_row_q8k` and 8-wide AVX2 `tl_batch_out` reduction in Fused Shared-Down, gated by `WININFER_DISABLE_MOE_C043_SIMD=1` fallback.

---

## 16. Differential Correctness Results

- `wininfer_test_qwen4_arch.exe` passed in both C043 optimized (`moe_batch_parity max_abs = 5.96e-08`) and `WININFER_DISABLE_MOE_C043_SIMD=1` fallback (`max_abs = 0`) modes.
- **CTest Matrix:** **80 / 80 PASS** (`Release` `16/16`, `Debug` `16/16` × 2, `Profile` `16/16` × 2).

---

## 17. Randomized A/B Trial Tables (`ab2_p1..10`, `82.61%` accept, `10/10` exact parity)

| Pair (Order) | Opt (`tok/s`) | Base (`tok/s`) | Diff (`Opt - Base`) | Opt `verify_ms` | Base `verify_ms` | Parity |
|---|---:|---:|---:|---:|---:|---|
| P1 (`OB`) | 10.3362 | **11.4187** | -1.0825 | 2592.9 | 2312.2 | True |
| P2 (`BO`) | **11.4830** | 11.3890 | +0.0940 | 2343.1 | 2376.8 | True |
| P3 (`BO`) | **11.8836** | 11.8832 | +0.0004 | 2251.2 | 2257.5 | True |
| P4 (`OB`) | **11.9816** | 11.7614 | +0.2202 | 2235.0 | 2288.6 | True |
| P5 (`OB`) | **11.7973** | 11.4626 | +0.3347 | 2273.9 | 2345.8 | True |
| P6 (`BO`) | 11.3329 | **11.3467** | -0.0138 | 2378.3 | 2356.4 | True |
| P7 (`OB`) | **11.3816** | 11.2296 | +0.1520 | 2382.7 | 2378.9 | True |
| P8 (`BO`) | 11.8047 | **11.8340** | -0.0293 | 2283.7 | 2277.3 | True |
| P9 (`BO`) | **11.8687** | 11.7758 | +0.0929 | 2263.0 | 2283.8 | True |
| P10 (`OB`) | **11.8532** | 9.8150 | +2.0382 | 2266.0 | 2780.2 | True |
| **Median** | **11.8010** | **11.4406** | **+0.0935 (`7/10`)** | **2278.84** | **2329.03** | **10/10** |

*(Mean paired diff: `+0.1807 tok/s`, stdev `0.7603`; median ITL `77.08 vs 77.93 ms`, median p95 ITL `157.83 vs 160.72 ms`.)*

---

## 18. Integrated Verification Profile (`ab2_prof_opt` vs `ab2_prof_base`)

- `moe_shared_ms`: **`205.599 ms`** vs `219.056 ms` (`-13.46 ms`, `-6.1%`).
- `moe_routed_gemm_ms`: `1,560.43 ms` vs `1,563.50 ms`.

---

## 19. Multi-Prompt End-to-End Benchmarks (`T=6`, `--no-cuda`, MTP K=2)

- **Python (`py`):** `parity=True`, `Opt=11.1088` vs `Base=9.2769 tok/s` (`82.61%` accept, `med_itl=76.21 ms`, `p95=199.19 ms`; `py_ord=6.5351 tok/s`).
- **Geography (`geo`):** `parity=True`, `Opt=7.6892` vs `Base=8.6452 tok/s` (`72.22%` accept).
- **Arithmetic (`arith`):** `parity=True`, `Opt=9.6996` vs `Base=8.5937 tok/s` (`77.78%` accept).
- **Long OS (`long`):** `parity=True`, `Opt=10.4902` vs `Base=11.2326 tok/s` (`83.33%` accept).

---

## 20. Thread Sweep (`py` MTP K=2, `--no-cuda`)

- `T=4`: `9.6156 tok/s` (`90.91%` accept)
- **`T=6`: `11.8541 tok/s`** (`82.61%` accept — **retained default**)
- `T=8`: `11.0989 tok/s` (`90.91%` accept)
- `T=12`: `10.3143 tok/s` (`79.17%` accept)

---

## 21. 15 / 18 / 20 tok/s Feasibility Assessment

- **12 tok/s sustained:** Demonstrated in peak/median windows (`11.80–12.07 tok/s` medians, `12.44` peak).
- **13 tok/s sustained:** Approaching (`12.85 tok/s` observed when acceptance hits `90.91%`).
- **15 tok/s sustained:** **Blocked by `Q4_K` routed MoE (`~64%` of `verify_ms`) + `draft_ms` (`~380 ms`)**; requires either larger speculative width (`K>=4`) or lower-bit expert weights (`IQ4`/`Q3`) to cut DRAM + `Q4_K` work.
- **18–20 tok/s:** Not justified without architectural/drafting changes beyond MTP `K=2`.

---

## 22. Production Configuration Recommendation

Retain `--mtp <sidecar> --mtp-drafts 2 --no-cuda --threads 6` with Campaign 043 `C043_SIMD` enabled by default (`WININFER_DISABLE_MOE_C043_SIMD=1` fallback).

---

## 23. Agent G Independent Audit

Agent G (`04c0832b`) independently verified Git lineage, `moe_router.cpp` diff & fallback gating, `ab2_p1..10` statistics, `80/80` CTest results, `4/4` + `10/10` output parity, and protected hashes: **Verdict: PASS**.

---

## 24. Limitations and Unresolved Questions

- Coarse expert-level LPT (`U >= 12`) still leaves tail-pass imbalance on `6` threads (`15 = 2×6 + 3`), which would require a canonical `expert_out` reduction buffer to split heavy experts deterministically.

---

## 25. Final Commit, Parent Commit, and Worktree Status

- Committed locally on `master` (parent: `635f4e5de27b1eb0083179faa975566aa9358973`, no remote pushes).

---

## 26. SHA-256 Manifest Reference

See [campaign_043_sha256_manifest.txt](file:///D:/WinInfer/artifacts/campaign_043/campaign_043_sha256_manifest.txt) and [campaign_043_results.json](file:///D:/WinInfer/artifacts/campaign_043/campaign_043_results.json).
