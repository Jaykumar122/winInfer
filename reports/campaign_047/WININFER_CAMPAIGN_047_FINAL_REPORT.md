# WININFER CAMPAIGN 047 — FINAL REPORT
## Routed Q4_K GEMM Acceleration, Expert-Weight Reuse & Sustained MTP K=2 Optimization

- **Repository:** `D:\WinInfer\` (branch `master`)
- **Baseline Commit (Campaign 046 final HEAD):** `f4d5898f106a8e6e861faaed656bdc564dfede0d`
- **Baseline Parent (Campaign 045 final HEAD):** `b11b186462328c5deaeeb635f7d38aebff6aa363`
- **Target Model:** `ggml-org/Qwen4-35B-A3B-GGUF` (Q4_K_M, immutable 3-shard) + `mtp-Qwen4-35B-A3B-Q4_0.gguf`
- **Hardware:** Lenovo Legion 5 — AMD Ryzen 5 4600H (6C/12T Zen 2, AVX2/FMA/F16C), 32 GB DDR4-3200 dual-channel, GTX 1650 Laptop 4 GB GDDR6, 2 TB NVMe SSD, Windows 11 x64
- **Production Baseline Command:** `--mtp <sidecar> --mtp-drafts 2 --no-cuda --threads 6`

---

## 1. Executive Summary & Decision

Campaign 047 investigated routed-MoE Q4_K GEMM acceleration while preserving Campaign 045's bit-exact parallel expert reduction (`MOE_SPLIT_EXACT`, default-on) and Campaign 046's shared-expert optimization (`SHARED_C046_OPT`, default-on).

1. **C046 Reconciliation & Fresh 7-Trial Baseline:**
   - Reconciled Campaign 046 `ab_p1..12`: Candidate median `11.7909 tok/s` vs Baseline median `11.63825 tok/s` (paired median `+0.2697 tok/s`, `9/12` wins; `verify_ms` `2270.815 ms` vs `2299.29 ms`, paired median `-58.62 ms`).
   - Fresh 7-trial baseline on `f4d5898f`:
     - Ordinary (`base_ord_t1..7`): median `8.42187 tok/s` (mean `8.24508`, stdev `0.51458`), median ITL `118.91 ms`, p95 ITL `151.82 ms`, `7/7` identical output.
     - MTP K=2 (`base_mtp_t1..7`): median `11.70400 tok/s` (mean `11.74514`, stdev `0.35554`), `verify_ms` median `2283.52 ms`, `accepted_tok_s` median `6.94926`, `accept_rate = 82.6087%`, median ITL `78.58 ms`, p95 ITL `161.96 ms`, `7/7` identical output.
   - Component profile (`base_mtp_profile.txt`): `decode_tok_s = 11.9765`, `verify_ms = 2223.28 ms`, `moe_routed_gemm_ms = 1474 ms` (66.3% of verify), `moe_shared_ms = 158.243 ms`, `moe_grouping_ms = 60.5132 ms`, `moe_unique_experts = 10396`, `moe_total_assignments = 16320`, `moe_barriers = 2672`, `dn_proj_ms = 240.963 ms`, `dn_conv_norm_ms = 31.2784 ms`, `dn_recurrence_ms = 83.9689 ms`.

2. **Q4_K Vectorized Epilogue (`WININFER_ENABLE_Q4K_VEC_EPILOGUE_C047=1`):**
   - Audited `dot_q4k_q8k_2rows_m_tokens_avx2_opt<M>` in `source/src/moe/moe_router.cpp` (`lines 754–843`): replaced the `dvals[4]` stack round-trip and `2*M` scalar `hsum_epi32` calls with `_mm_cvtph_ps` + `hadd4` in the epilogue after the `g` loop (zero extra registers in `g`, single `q8` load preserved).
   - **12-Pair Randomized Unified-Binary A/B (`ab_p1..12`, `T=6`, `--no-cuda`, MTP K=2):**
     - `12/12` exact output & acceptance parity (`82.6087%`).
     - Candidate median `11.876300 tok/s` (mean `11.776658`) vs Baseline median `11.596400 tok/s` (mean `11.647133`), paired median diff `+0.028850 tok/s`, paired mean diff `+0.129525 tok/s`, stdev `0.570007`, `6/12` wins.
     - `verify_ms` median `2245.73 ms` vs `2296.73 ms` (paired median diff `-10.6050 ms`, `7/12` faster); ITL median `74.94 ms` vs `77.07 ms`, p95 `156.06 ms` vs `158.75 ms`.
     - Profile comparison (`ab_prof_cand` vs `ab_prof_base`): `moe_routed_gemm_ms = 1466.31 ms` vs `1460.48 ms` (tied within noise).

3. **Promotion Decision:**
   - Because `6/12` wins with `+0.028850 tok/s` paired median diff is statistically inconclusive, `WININFER_ENABLE_Q4K_VEC_EPILOGUE_C047` is classified as **`OPT-IN EXPERIMENTAL`** (default **OFF**). Campaign 046 (`MOE_SPLIT_EXACT` + `SHARED_C046_OPT`) remains **`DEFAULT-ON`**.

---

## 2. Multi-Prompt Parity & Thread-Count Sweep

### 2.1 Multi-Prompt Parity (`4/4` Exact Output & Acceptance Parity)

| Prompt | Candidate (`tok/s`) | Baseline (`tok/s`) | Acceptance | Parity |
|---|---:|---:|---:|---|
| Python (`py`) | 11.9082 | 12.088 | 82.6087% | Exact |
| Geography (`geo`) | 8.98107 | 9.69226 | 72.2222% | Exact |
| Arithmetic (`arith`) | 9.79988 | 8.28005 | 77.7778% | Exact |
| Long (`long`) | 11.542 | 11.8539 | 83.3333% | Exact |

### 2.2 Thread-Count Sweep (MTP K=2, `--no-cuda`)

| Threads | Decode (`tok/s`) | Acceptance |
|---:|---:|---:|
| 4 (`thread_t4`) | 10.38600 | 90.9091% |
| 6 (`thread_t6`) | 11.82440 | 82.6087% |
| 8 (`thread_t8`) | 11.49330 | 90.9091% |
| 12 (`thread_t12`) | 10.38440 | 79.1667% |

`--threads 6` is retained as the production default.

---

## 3. Verification & Independent Audit

- **Final Build & CTest Matrix (post-flag-switch):**
  - `release` (CUDA ON): 16/16 PASS (`ctest_final_release`)
  - `debug` (CUDA ON, ×2): 32/32 PASS (`ctest_final_debug`)
  - `profile` (CPU-only, ×2): 32/32 PASS (`ctest_final_profile`)
  - **Total: 80/80 PASS.**
- **Agent G Independent Audit:** **PASS** (verified bit-exact parity, clean flag default-OFF behavior, and accurate metric reporting).
