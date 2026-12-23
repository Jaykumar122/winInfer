# WININFER CAMPAIGN 048 — FINAL REPORT
## Routed-MoE Dataflow Restructuring, Q4_K Weight Reuse & Sustained MTP K=2 Acceleration

- **Repository:** `D:\WinInfer\` (branch `master`)
- **Baseline Commit (Campaign 047 final HEAD):** `cad3ed198c3663a8b7395af1b0d2e7f2dff21906`
- **Campaign 046 Parent:** `f4d5898f106a8e6e861faaed656bdc564dfede0d`
- **Target Model:** `ggml-org/Qwen4-35B-A3B-GGUF` (Q4_K_M, immutable 3-shard) + `mtp-Qwen4-35B-A3B-Q4_0.gguf`
- **Hardware:** Lenovo Legion 5 — AMD Ryzen 5 4600H (6C/12T Zen 2, AVX2/FMA/F16C), 32 GB DDR4-3200 dual-channel, GTX 1650 Laptop 4 GB GDDR6, 2 TB NVMe SSD, Windows 11 x64
- **Build:** MSVC 14.51, C++20, CMake 4.4.4, Ninja 1.13.0, `/W4 /WX /permissive-`
- **Production Baseline Command:** `--mtp <sidecar> --mtp-drafts 2 --no-cuda --threads 6`

---

## 1. Executive Summary & Promotion Decision

Campaign 048 audited the routed-MoE verification dataflow (`moe_router.cpp` and `ops_avx2.cpp`) while preserving Campaign 045's bit-exact parallel expert reduction (`MOE_SPLIT_EXACT`, default-ON) and Campaign 046's shared-expert optimization (`SHARED_C046_OPT`, default-ON).

1. **C047 Raw Reconciliation (`048.02`):**
   - `base_ord_t1..7` median `8.42187 tok/s`; `base_mtp_t1..7` median `11.70400 tok/s`, `verify_ms` median `2283.52 ms`, acceptance `82.6087%`.
   - `ab_p1..12`: Cand median `11.876300` vs Base median `11.596400`, paired median `+0.028850 tok/s`, paired mean `+0.129525 tok/s`, `6/12` wins; `verify_ms` `2245.73` vs `2296.73 ms` (`-10.61 ms` paired median).

2. **Fresh 7-Trial Baseline (`048.03`):**
   - Ordinary (`base_ord_t1..7`): median `8.58320 tok/s` (mean `8.35397`, stdev `0.45245`), median ITL `120.40 ms`, p95 ITL `140.80 ms`, `7/7` identical output.
   - MTP K=2 (`base_mtp_t1..7`): median `11.80870 tok/s` (mean `11.79540`, stdev `0.29695`), `verify_ms` median `2263.14 ms`, acceptance `82.6087%` (`19/23`), median ITL `77.21 ms`, p95 ITL `167.55 ms`, `7/7` identical output (`ord == mtp`).
   - Profile (`base_mtp_profile.txt`): `decode_tok_s = 11.9058`, `verify_ms = 2214.37 ms`, `moe_routed_gemm_ms = 1438.54 ms` (65.0% of verification), `moe_shared_ms = 138.384 ms`, `moe_grouping_ms = 59.773 ms`, `moe_unique_experts = 10396`, `moe_total_assignments = 16320`, `moe_barriers = 2672`, `dn_proj_ms = 239.479 ms`.

3. **Dataflow Audit & Opt-In Candidates (`048.04`–`048.15`):**
   - **Barrier & Call-Graph Audit:** Each MoE verification layer executes 5 ThreadPool barriers (1 Router GEMM + 2 Routed + 2 Shared = 200 barriers per 40-layer step). Gate and Up already share `batch_q8k_inputs` and the `(idx, blk)` loop.
   - **`WININFER_ENABLE_MOE_DYNAMIC_SCHED_C048=1`:** Dynamic atomic work-stealing (`std::atomic<u32>`) in `MOE_SPLIT_EXACT` Barrier 1 and Barrier 2 to eliminate static `% 6` and variable-`cnt` (`1..3`) straggler imbalance while preserving exact `(m, tid)` reduction parentheses in Shared Barrier 2.
   - **`WININFER_ENABLE_SWIGLU_AMAX_C048=1`:** Fused `cpu::swiglu_amax_avx2` + `quantize_row_q8k_256_with_amax` in Barrier 1, eliminating the redundant Pass-1 `amax` read over `gate_buf` (`256` floats per assignment block).

4. **12-Pair Randomized Unified-Binary A/B (`048.19`–`048.20`):**
   - Tested `MOE_DYNAMIC_SCHED_C048=1` + `SWIGLU_AMAX_C048=1` vs Baseline (both OFF):
     - `12/12` exact output and acceptance parity (`82.6087%`).
     - Paired median diff: `+0.159450 tok/s` (`8/12` wins; paired mean `+0.072467 tok/s`, stdev `0.540503`).
     - Independent medians: Candidate `12.025000 tok/s` (mean `11.964292`) vs Baseline `12.064850 tok/s` (mean `11.891825`).
     - `verify_ms`: Candidate median `2207.20 ms` vs Baseline median `2213.07 ms` (paired median `-45.26 ms`, faster in `10/12` pairs).
     - `itl_ms`: Candidate `73.70 ms` vs Baseline `76.53 ms`; `p95_itl`: `158.38 ms` vs `156.40 ms`.
     - Matched profile (`ab_prof_cand` vs `ab_prof_base`): `moe_routed_gemm_ms = 1409.68 ms` vs `1499.47 ms`.

5. **Promotion Decision (`048.23`):**
   - Although the 12-pair A/B achieved `8/12` throughput wins (`+0.159450 tok/s` paired median) and `10/12` `verify_ms` wins (`-45.26 ms` paired median), independent medians were slightly negative (`12.02500` vs `12.06485 tok/s`) due to two negative outlier pairs (`pair_1`, `pair_12`), and 3 of 4 multi-prompt single-shot runs (`geo`, `arith`, `long`) were slower on the candidate.
   - Following the campaign's conservative promotion gates, **both `WININFER_ENABLE_MOE_DYNAMIC_SCHED_C048` and `WININFER_ENABLE_SWIGLU_AMAX_C048` are retained as `OPT-IN EXPERIMENTAL` (default OFF)**.
   - Campaign 045 `MOE_SPLIT_EXACT` and Campaign 046 `SHARED_C046_OPT` remain **`DEFAULT-ON`**, and Campaign 047 `WININFER_ENABLE_Q4K_VEC_EPILOGUE_C047` remains **`OPT-IN EXPERIMENTAL` (default OFF)**.

---

## 2. Multi-Prompt Parity & Thread-Count Sweep

### 2.1 Multi-Prompt Matrix (`4/4` Exact Output & Acceptance Parity)

| Prompt | Candidate (`tok/s`) | Baseline (`tok/s`) | Verify Cand / Base (`ms`) | Acceptance | Parity |
|---|---:|---:|---:|---:|---|
| Python (`py`) | 12.3196 | 12.2457 | 2154.16 / 2187.14 | 82.6087% | Exact |
| Geography (`geo`) | 9.9121 | 10.4426 | 1856.05 / 1772.01 | 72.2222% | Exact |
| Arithmetic (`arith`) | 9.8760 | 10.2397 | 932.08 / 898.74 | 77.7778% | Exact |
| Long (`long`) | 11.7513 | 13.5703 | 2308.41 / 1949.38 | 90.9091% | Exact |

### 2.2 Thread-Count Sweep (Candidate Opt-In, MTP K=2, `--no-cuda`)

| Threads | Decode (`tok/s`) | `verify_ms` (`ms`) | Acceptance |
|---:|---:|---:|---:|
| 4 (`thread_t4`) | 10.50590 | 2493.82 | 90.9091% |
| 6 (`thread_t6`) | 11.96780 | 2230.62 | 82.6087% |
| 8 (`thread_t8`) | 12.54140 | 2097.78 | 90.9091% |
| 12 (`thread_t12`) | 11.81550 | 2299.64 | 79.1667% |

`--threads 6` remains the production default (the `t8` peak reflects a `90.9091%` acceptance shift rather than pure per-step speedup).

---

## 3. Verification, Unit Tests & Independent Audit

- **Permanent Differential Test (`source/tests/test_cpu.cpp`):** Added `test_swiglu_amax_c048_parity` verifying bit-exact output and `amax` parity of `swiglu_amax_avx2` vs `swiglu_avx2` across aligned (`256`), unaligned (`7`, `15`, `263`), and zero-input cases.
- **Final CTest Matrix (5 runs, 16 tests each):**
  - `release` (CUDA ON): 16/16 PASS (`ctest_final_release.txt`)
  - `debug` (CUDA ON, ×2): 32/32 PASS (`ctest_final_debug_r1..2.txt`)
  - `profile` (CPU-only, ×2): 32/32 PASS (`ctest_final_profile_r1..2.txt`)
  - **Total: 80/80 PASS.**
- **Agent G Independent Audit:** **PASS** (verified clean diffs, default-ON preservation of C045/C046, default-OFF gating of C047/C048, exact `(m, tid)` reduction parentheses, raw benchmark arithmetic, `12/12` + `4/4` parity, and `80/80` CTest).
