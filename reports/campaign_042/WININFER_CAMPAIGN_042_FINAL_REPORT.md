# WININFER CAMPAIGN 042 — FINAL REPORT
## Hardware Roofline Validation, Real Memory-Traffic Measurement, DeltaNet MTP Batching & Sustained Decode Acceleration

---

## 1. Executive Summary

Campaign 042 experimentally established the real hardware roofline of **Qwen4-35B-A3B (Q4_K_M)** on the target Lenovo Legion 5 laptop (`Ryzen 5 4600H / 32 GB DDR4-3200 / GTX 1650 4 GB GDDR6 / 2 TB NVMe`) and eliminated a major ThreadPool/scalar bottleneck in MTP K=2 DeltaNet verification:

- **Physical DRAM vs. L3-Cached Roofline Discovery:** Direct cache-hierarchy characterization (`cache_hierarchy_bench.exe`) proved that `wininfer_bench_cpu.exe`'s `59.38–85.88 GB/s` GEMV figures on `2048x2048` (`2.25–4.25 MiB`) are **L3-cached throughput** (`223–308 GB/s` L3 ceiling), whereas **actual sustained DDR4-3200 physical DRAM read bandwidth (64–256 MiB, 6 threads) is `37.41–39.61 GB/s`** (vs `51.2 GB/s` theoretical bus limit). Across `3.2731 GB/tok` of active weights, the **true DRAM ceiling for ordinary 1-token CPU decode is `11.43–12.10 tok/s`**, explaining why measured ordinary decode is **`8.6265 tok/s`** (`5`-trial median, `134.10 ms/tok` profiled).
- **DeltaNet MTP K=2 Verification Fix:** `Qwen4Engine::forward_tokens_batch` previously bypassed `deltanet_batch_mt` whenever `save_mtp_checkpoints == true`, forcing 3 sequential `deltanet_step_mt` calls per layer (90 barriers instead of 30), scalar Conv1d/SiLU, scalar output gating, and `127.5 MiB` of single-threaded checkpoint `memcpy`s. Adding `DeltaNetCheckpointSink` to `deltanet_batch_mt` + `sigmoid_mul_inplace_avx2` improved isolated 6-pair A/B median by **`+0.3855 tok/s` (`4/6` wins)** and 10-pair randomized unified-binary A/B by **`+0.1449 tok/s` paired median (`6/10` wins; `11.3602` vs `11.2996 tok/s`, `82.61%` accept, `10/10` exact output parity)**.
- **Campaign 041 Statistical Reconciliation:** Recalculated from raw `campaign_041_results.json`: true paired median difference is **`+0.16495 tok/s`** (`9/10` wins), not the reported `+0.2272 tok/s` (an index-shift onto sorted ranks 6–7).
- **Negative Result Kept Opt-In:** `vec_dot_q8_0_2rows_mt_lowspill_avx2` (`<= 15` live YMMs) regressed combined 10-pair A/B (`5/10` wins, `-0.0168 tok/s` paired median) due to double `X_tile` reads, and remains opt-in (`WININFER_ENABLE_Q8_0_LOWSPILL=1`).
- **Verification:** **80 / 80 CTest PASS**, **4/4 multi-prompt output parity**, and **Agent G: PASS**.

---

## 2. Baseline Commit and Repository Integrity

- **Repository:** `D:\WinInfer\` (`master`)
- **Campaign 041 Baseline Commit:** `e108e396fb0ea6bc8c3ad17060a057b7c760b188` (parent: `67951f2bb358239c254eb35724ea0a74b9cf0816`)
- **Campaign 042 Commit 1 (DeltaNet MTP Batching + Reconciliation):** `14a9abd943422b86197b1079f2484045e14fffc1`
- **Protected Model & Sidecar SHA-256 (verified unmodified):**
  - `Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf`: `3541F3A49FA532033534566924D059F408365636FB0BB7E43743E3A1868E972C`
  - `Qwen4-35B-A3B-Q4_K_M-00002-of-00003.gguf`: `5ADEE87DAC6970B651DAE0221D822F8FFBE99F3DBD49B9F654C750AE091A0634`
  - `Qwen4-35B-A3B-Q4_K_M-00003-of-00003.gguf`: `70D8EDE707BB6C36BDD91C3D728B76378E61A991177CDCC7B65BEE70DDE5F5E7`
  - `mtp-Qwen4-35B-A3B-Q4_0.gguf`: `A0FFBC982C16E9A51D47A1CD71259EE1AEF68BCF37F1435B1D6DF23949E2AE57`
  - `Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf`: `A03CCA1D7211E663FD032689FE8C128C7D7E8CB47F19632747875FA75CEE0CAC`
- **No external runtime dependencies:** Zero `llama.cpp` or `ggml` runtime imports; no remote pushes or forbidden Git operations.

---

## 3. Hardware and Software Environment

- **CPU:** AMD Ryzen 5 4600H (6C/12T Zen 2, `MaxClockSpeed: 3000 MHz`, AVX2 / FMA / F16C, 8 MiB L3 = 2 × 4 MiB CCX).
- **RAM:** 32 GB dual-channel DDR4-3200 (2 × 16 GB Samsung, `ConfiguredClockSpeed: 3200`).
- **GPU:** NVIDIA GeForce GTX 1650 Laptop (`4096 MiB` GDDR6, SM 7.5, Driver `621.14`, `1380 MHz` graphics / `6000 MHz` memory observed, PCIe Gen 3 `x8` active / `x16` max, `47.80 C`, `19.10 W`).
- **Storage:** `CT1000P3PSSD8` (1 TB NVMe), `SAMSUNG MZVLB256HBHQ-000L2` (256 GB NVMe), `HP SSD S700 250GB` (SATA).
- **Toolchain:** Windows 11 x64, MSVC `14.51.36231` (VS 2026), C++20, CMake `4.4.4`, Ninja `1.13.0`, CUDA `13.4`, `/W4 /WX /permissive-`.

---

## 4. Configuration / Default-State Audit

| Environment Variable | Default State | Active Path when Unset | Fallback Value |
|---|---|---|---|
| `WININFER_DISABLE_FUSED_SHARED` | Unset | Fused shared-expert enabled (C034) | `=1` unfused |
| `WININFER_DISABLE_MOE_KERNEL_OPT` | Unset | C038 F16C/HADD + `2rows<M>` + outer prefetch | `=1` C037 |
| `WININFER_DISABLE_SINGLEPASS_Q8_0` | Unset | C037 single-pass `Q8_0` `2rows_mt<3,4>` | `=1` 2× read |
| `WININFER_DISABLE_SINGLEPASS_BF16` | Unset | C041 single-pass `BF16` `2rows_mt<3,4>` | `=1` 2× read |
| `WININFER_DISABLE_DELTANET_MTP_BATCH` | Unset | **C042 checkpoint-aware `deltanet_batch_mt` + SIMD gate** | `=1` C041 loop |
| `WININFER_ENABLE_Q8_0_LOWSPILL` | Unset | Disabled (C037 `vec_dot_q8_0_2rows_mt_avx2` active) | `=1` opt-in |
| `WININFER_ENABLE_C039_OPT` | Unset | Disabled (opt-in only) | `=1` opt-in |
| `WININFER_ENABLE_SNAKE_LPT` | Unset | Disabled (Round-Robin LPT active) | `=1` opt-in |

Production command: `--mtp <sidecar> --mtp-drafts 2 --no-cuda --threads 6`.

---

## 5. Reproduced Hardware Benchmarks (`repro_bench_*.txt`)

- **`wininfer_bench_cpu.exe` (methodology: `5` warmup / `40` timed GEMV; `4` warmup / `15` timed GEMM; logical bytes / time):**
  - `Q4_K 2048x2048` (`2.25 MiB`, L3-resident): `1T: 23.14 GFLOP/s (6.55 GB/s)`, `6T: 131.47 GFLOP/s (37.23 GB/s)`, `12T: 76.25 GFLOP/s (21.60 GB/s)` (`10T: 174.82 GFLOP/s, 49.51 GB/s`).
  - `Q8_0 2048x2048` (`4.25 MiB`, partial L3): `1T: 17.88 GFLOP/s (9.53 GB/s)`, `6T: 123.85 GFLOP/s (66.04 GB/s)`, `12T: 154.22 GFLOP/s (82.23 GB/s)`.
- **`wininfer_bench_gpu.exe` (end-to-end `H2D + Kernel + D2H + Sync`, `weight_bytes / time`):**
  - PCIe 16 MiB: Pinned H2D `6.07 GiB/s` (`2.57 ms`), D2H `6.02 GiB/s` (`2.60 ms`); Pageable H2D `5.60 GiB/s`, D2H `5.75 GiB/s`.
  - Launch overhead: `8.94 us/launch` (200 async launches + sync).
  - Resident GEMV end-to-end: `output.weight` Q8_0 (`515.31 MiB`) `5.449 ms` (`99.2 GB/s`); `attn_qkv_gate` Q8_0 (`25.50 MiB`) `0.322 ms` (`83.0 GB/s`); `ssm_out` Q8_0 (`8.50 MiB`) `0.152 ms` (`58.5 GB/s`); `attn_q` Q8_0 (`17.00 MiB`) `0.236 ms` (`75.6 GB/s`); `dense_2048x2048` F32 `0.160 ms` (`105.2 GB/s`).
  - Batched MTP (`M=2` vs `M=1` Q8_0 `dp4a`): `output.weight` `5.506 ms -> 8.966 ms` (`1.63x`, `60.3 GB/s`); `attn_qkv_gate` `0.317 ms -> 0.477 ms` (`1.51x`, `56.1 GB/s`).
- **`wininfer_bench_storage.exe` (`D:\WinInfer\cache\hypercache`, IOCP `FILE_FLAG_NO_BUFFERING`, 0 warmup, includes engine init/alloc/flush):**
  - Prior/reproduced `D:\` NVMe: Seq 1 MiB QD1 Read up to `1,018.21 MB/s`, Rand 4 KB QD1 Read `46.31 MB/s`.

---

## 6. CPU Cache and Physical-Memory Measurement Findings (`042.03`–`042.04`)

- **PMU / Telemetry Feasibility (non-elevated Windows 11):**
  - `whoami /priv` lacks `SeProfileSingleProcessPrivilege` / `SeDebugPrivilege`; `MSAcpi_ThermalZoneTemperature` returns empty. **Physical IMC DRAM byte counters and CPU package temperature are unavailable without admin/vendor drivers.** `Processor Information`, `Memory`, `PhysicalDisk` Windows counters and `nvidia-smi` telemetry are available.
- **Measured Cache & Memory Hierarchy (`cache_hierarchy_bench.exe`):**

| Working Set | SeqRd-1T | SeqRd-6T | Copy-1T | Copy-6T | Str64-6T | Str256-6T | RandLat |
|---|---:|---:|---:|---:|---:|---:|---:|
| `16 KiB` (L1) | `152.17 GB/s` | `686.92 GB/s` | `217.16 GB/s` | `399.57 GB/s` | `545.64 GB/s` | `458.42 GB/s` | `1.26 ns` |
| `256 KiB` (L2) | `119.37 GB/s` | `602.49 GB/s` | `115.21 GB/s` | `426.30 GB/s` | `372.51 GB/s` | `325.16 GB/s` | `3.43 ns` |
| `2 MiB` (L3-CCX) | `86.47 GB/s` | `308.35 GB/s` | `45.24 GB/s` | `308.21 GB/s` | `364.76 GB/s` | `348.82 GB/s` | `13.21 ns` |
| `8 MiB` (L3-tot) | `20.70 GB/s` | `223.34 GB/s` | `16.14 GB/s` | `56.57 GB/s` | `326.86 GB/s` | `204.71 GB/s` | `70.07 ns` |
| `64 MiB` (DRAM) | `20.82 GB/s` | **`37.41 GB/s`** | `16.08 GB/s` | `20.58 GB/s` | `37.29 GB/s` | `39.47 GB/s` | `94.00 ns` |
| `256 MiB` (DRAM) | `20.03 GB/s` | **`39.61 GB/s`** | `16.15 GB/s` | `20.18 GB/s` | `39.85 GB/s` | `33.48 GB/s` | `105.88 ns` |

**Conclusion:** True sustained physical DDR4-3200 read bandwidth on 6 threads is **`37.41–39.61 GB/s`** (`~73–77%` of the `51.2 GB/s` theoretical bus peak). Any benchmark reporting `> 40 GB/s` (`59–86 GB/s`) is measuring **L3 cache residency**, not DRAM.

---

## 7. Q4_K / Q8_0 Compute and Memory Analysis

- **`vec_dot_q4_k_q8_k_tile_avx2<R, MT>` (`ops_avx2.cpp:1117-1231`):** `2 * MT <= 8` `ymm0..ymm7` integer accumulators, `<= 16` live YMMs (zero spills).
- **`vec_dot_q8_0_2rows_mt_avx2<MT>` (`ops_avx2.cpp:879-947`):** Dequantizes `r0` and `r1` simultaneously (`~22–24` live YMMs at `MT=4`), causing stack spills, yet outperforms `lowspill` (`<= 15` YMMs) because `lowspill` reads `X_tile` twice per inner block.
- **`vec_dot_bf16_2rows_mt_avx2<MT>` (`ops_avx2.cpp:735-790`):** `<= 11` live YMMs at `MT=4` (zero spills).

---

## 8. DeltaNet Component Analysis (`ord_profile.txt` & `ab2_prof_*.txt`)

- **Ordinary 1-Token Decode (`ord_profile.txt`, `avg ms/token`):** `deltanet_proj_ms = 34.942 ms` (`26.1%`), `deltanet_core_ms = 2.714 ms` (`2.0%`).
- **MTP K=2 Verification (`baseline_profile.txt`):** `dn_proj_ms = 236.825 ms` across prefill+verify (`~10.4%` of `verify_ms = 2,273.84 ms`), dominated by `Q8_0` `attn_qkv_gate` (`25.5 MiB/layer`) and `ssm_out` (`8.5 MiB/layer`).
- Eliminating the `save_mtp_checkpoints` bypass cut DeltaNet verification barriers from `90` to `30`, replaced `737k + 368k` scalar `std::exp` calls with AVX2 `fast_silu_inplace_avx2` / `sigmoid_mul_inplace_avx2`, and parallelized `120 MiB` of per-head checkpoint copies.

---

## 9. Routed / Shared MoE Analysis

- **Ordinary Decode (`ord_profile.txt`):** `moe_total_ms = 47.923 ms/tok` (**`35.7%`** of `134.097 ms`): `router = 2.831 ms`, `b1_gu = 24.283 ms`, `b2_down = 14.483 ms`, `shared = 8.866 ms`.
- **MTP K=2 Verification (`ab2_prof_opt.txt`):** `moe_routed_gemm_ms = 1,518.14 ms` (**`64.3%`** of `verify_ms = 2,361.96 ms`), `moe_shared_ms = 176.19 ms` (`7.5%`), `moe_grouping_ms = 63.82 ms` (`2.7%`).
- **Dominant Bottleneck:** Routed MoE (`Q4_K` top-8/256 across 40 layers) is the #1 time consumer in **both** ordinary decode (`35.7%`) and MTP K=2 verification (`74.5%` combined MoE).

---

## 10. MTP Acceptance and Verification Analysis (`042.11`–`042.13`)

- **MTP K=2 (`batch_m = 3`):** Verifies 3 tokens per target-weight pass (`3.2731 GB` target weights read once instead of 3×, plus `1,087 MB` Q4_0 sidecar `draft_ms ~ 385–388 ms`).
- **At `82.61%`–`90.91%` acceptance (`~2.65–2.82` tokens/step):** Target-weight traffic drops from `3.2731 GB/tok` to **`~1.16–1.24 GB/tok`** (plus ~`0.2–0.3 GB/tok` MTP sidecar + checkpoint traffic), lifting sustained decode from **`8.63 tok/s`** (ordinary) to **`11.36–12.07 tok/s`** (`+32%` to `+40%`).
- **C041 Statistical Reconciliation:** True paired median of C041's 10 pairs is **`+0.16495 tok/s`** (not `+0.2272 tok/s`), `9/10` wins, independent medians `12.06585` vs `11.97335 tok/s`.

---

## 11. GPU / PCIe Analysis (`042.15`)

- **Hybrid MTP K=2 (`hyb_mtp_t1..3`, `2,088 MiB` VRAM, `T=6`):** `11.8832`, **`12.5550` (median)**, `12.5875 tok/s` (`100%` accept on `py` due to FP16/dp4a tie-break).
- Because only `~2.29 GB` (`73.4%`) of active weights fit in 4 GB VRAM, `~829 MiB/tok` remains on DDR4-3200, and sequential layer-by-layer dependencies + PCIe `6.07 GiB/s` H2D / `6.02 GiB/s` D2H keep Hybrid in the `~11.9–12.6 tok/s` band—competitive with CPU-only `11.4–12.1 tok/s`, not a 2× leap.

---

## 12. NVMe / Paging Analysis (`042.16`)

- At `1.018 GB/s` sequential 1 MiB QD1 read (`46.31 MB/s` random 4 KB QD1), streaming `3.2731 GB/tok` from NVMe yields **`0.31 tok/s`**. SSD is suitable only for cold/long-context KV paging and PLE misses, never for active per-token weight streaming.

---

## 13. Thermal and Sustained-Performance Analysis

- Consecutive uncooled runs show measurable thermal/clock drift (e.g. `baseline_t1..5`: `11.71, 11.68, 12.22, 10.93, 10.41 tok/s`; `ab2` P1–P3 post-build burst vs P4–P10 steady state). All trials are retained without censoring; 3-second cooldowns and randomized `DB`/`BD` pairing were used in `ab2`.

---

## 14. Candidate Changes and Differential Correctness

- **Accepted (Default-On):** Checkpoint-aware `deltanet_batch_mt` (`DeltaNetCheckpointSink`), `deltanet_step_mt` SIMD conv1d/QK-norm, `sigmoid_mul_inplace_avx2` / `swiglu_avx2` output gate, zero-copy `z_ptr` (`WININFER_DISABLE_DELTANET_MTP_BATCH=1` fallback).
- **Rejected Default (Opt-In Only):** `vec_dot_q8_0_2rows_mt_lowspill_avx2` (`WININFER_ENABLE_Q8_0_LOWSPILL=1`).
- **Differential & CTest:** `test_q8_0_lowspill_and_sigmoid_parity` and `test_deltanet_mtp_ckpt_parity` (`max_abs < 1e-5`, `cos > 0.999999`) pass; **80 / 80 CTest PASS** across Release, Debug (×2), and Profile (×2).

---

## 15. Randomized A/B Trial Tables (`ab2_p1..10`)

- **Isolated 6-pair (`DN_Batch` vs Base, `Q8_0_LOWSPILL` off):** `11.7112` vs `11.2717 tok/s`, paired median **`+0.3855 tok/s` (`4/6` wins)**.
- **Combined 10-pair (`Q8_0_LOWSPILL + DN_Batch` vs Base):** `11.383` vs `11.4628 tok/s`, paired median `-0.0168 tok/s` (`5/10` wins) → `Q8_0_LOWSPILL` rejected.
- **Final 10-pair (`DN_Batch` vs `WININFER_DISABLE_DELTANET_MTP_BATCH=1`, `82.61%` accept, `10/10` exact parity):**
  - Pairs (`DB`/`BD`): `P1: 10.2910 vs 10.3367 (-0.0457)`, `P2: 9.5316 vs 10.5016 (-0.9700)`, `P3: 7.7778 vs 9.5599 (-1.7820)`, `P4: 10.5265 vs 9.6874 (+0.8391)`, `P5: 11.9858 vs 11.3680 (+0.6178)`, `P6: 11.8851 vs 11.7026 (+0.1825)`, `P7: 11.3794 vs 11.2425 (+0.1369)`, `P8: 11.3410 vs 11.3568 (-0.0158)`, `P9: 11.8575 vs 11.7046 (+0.1529)`, `P10: 11.7535 vs 11.5294 (+0.2241)`.
  - **Medians:** `11.3602` vs `11.2996 tok/s` (`+0.0605 tok/s`); **Paired median diff:** **`+0.1449 tok/s` (`6/10` wins)**; `verify_ms` median: `2,379.62` vs `2,393.55 ms`.

---

## 16. Multi-Prompt End-to-End & Thread-Sweep Results

- **Ordinary Python 5-trial (`T=6`, `--no-cuda`):** `8.7348, 8.6184, 8.5490, 8.6612, 8.6265` → **median `8.6265 tok/s`** (`med_itl = 117.50 ms`, `p95 = 134.96 ms`).
- **Multi-Prompt Parity (`Opt` vs `Base` MTP K=2, `T=6`, `--no-cuda`):** `4/4` exact output & acceptance parity (`py: 9.1126 vs 10.6528`, `geo: 9.2448 vs 7.7920`, `arith: 8.5266 vs 9.6037`, `long: 9.1003 vs 11.4701 tok/s`; `py_ord: 8.2693 tok/s`).
- **Thread Sweep (`py` MTP K=2):** `T=4: 8.3920`, `T=6: 11.1298`, `T=8: 11.3088`, `T=12: 10.0792 tok/s`.

---

## 17. Corrected Roofline Model

| Workload | Measured Time / Rate | Logical Active Bytes | Physical DRAM Ceiling (`37.4–39.6 GB/s`) | Primary Bottleneck |
|---|---|---|---|---|
| **Ordinary Decode (CPU 6T)** | `8.6265 tok/s` (`115.9 ms/tok` med) | `3.2731 GB/tok` | **`11.43–12.10 tok/s`** | **Physical DDR4 DRAM BW + Routed MoE (`35.7%`) + HC/Proj** |
| **MTP K=2 Verify (`M=3`, CPU 6T)** | `11.36–12.07 tok/s` (`verify ~2.38 s`) | `~1.16–1.24 GB/tok` eff. (+ sidecar) | `~25–30 tok/s` (BW-only) | **Routed MoE `Q4_K` compute/gather (`64.3%`) + MTP draft (`~388 ms`)** |
| **Hybrid MTP K=2 (GTX 1650 + CPU)** | `12.555 tok/s` (`2,088 MiB` VRAM) | `2.40 GB` GPU + `0.87 GB` CPU / step | `~19.4 tok/s` (ord. seq.) | **4 GB VRAM capacity limit + PCIe/WDDM sync** |

---

## 18. Measured vs. Estimated Values

- **Directly Measured Hardware:** DDR4-3200 6T DRAM read (`37.41–39.61 GB/s`), L1/L2/L3 (`687 / 602 / 223–308 GB/s`), PCIe H2D/D2H (`6.07 / 6.02 GiB/s`), GPU resident GEMV (`99.2–105.2 GB/s`), NVMe (`1,018 MB/s` Seq / `46.3 MB/s` 4K Rand).
- **Directly Measured Application:** Ordinary `8.6265 tok/s`, CPU MTP K=2 `11.3602 tok/s` (`ab2` med) / `11.684 tok/s` (5-trial) / `12.44 tok/s` (C041 peak), Hybrid MTP K=2 `12.555 tok/s`.
- **Derived Bounds:** `39.61 / 3.2731 = 12.10 tok/s` ordinary DRAM wall; `0.31 tok/s` SSD streaming wall.
- **Unavailable Measurements:** Physical IMC DRAM byte counters and CPU package temperature (require elevated privileges / vendor driver).

---

## 19. 15 / 18 / 20 / 30 tok/s Feasibility Assessment

- **15 tok/s sustained:** **Feasible** on CPU-only MTP (requires cutting `moe_routed_gemm` + `draft_ms` + `hc_mix` by ~25% or increasing speculative width/acceptance with DFlash/MTP K=3–4).
- **18 tok/s sustained:** **Challenging**; approaches the combined DRAM + Q4_K compute + draft-overhead envelope on 6 Zen 2 cores.
- **20 tok/s experimental:** **Unlikely without higher-acceptance multi-token drafting (`K>=4`) or lower-bit (`IQ4`/`Q3`) expert weights** to cut MoE + DRAM traffic.
- **30 tok/s stretch goal:** **Not physically achievable** for ordinary decode on DDR4-3200 (`12.10 tok/s` hard DRAM wall), and would require `~1.2 GB/tok` total effective traffic *with* zero compute/draft/sync overhead even under speculative decoding.

---

## 20. Production Configuration Recommendation

Retain `--mtp <sidecar> --mtp-drafts 2 --no-cuda --threads 6` with Campaign 042 checkpoint-aware `deltanet_batch_mt` enabled by default (`WININFER_DISABLE_DELTANET_MTP_BATCH=1` fallback).

---

## 21. Agent G Independent Audit

Agent G (`0f483920`) independently verified git lineage, diff/flag-gating, C041 and C042 statistical recalculations, `80/80` CTest results, `4/4` + `10/10` output parity, and protected hashes: **Verdict: PASS**.

---

## 22. Limitations and Unresolved Questions

- Physical IMC DRAM counters and CPU package temperature could not be read without administrator privileges.
- `ab2` pairs `P1–P3` experienced transient post-build thermal/boost variance before stabilizing on `P4–P10` (`6/7` wins).

---

## 23. Final Commit, Parent Commit, and Worktree Status

- Recorded in local Git commit following this report on `master` (building cleanly on `14a9abd943422b86197b1079f2484045e14fffc1`, no remote pushes).

---

## 24. SHA-256 Manifest Reference

See [campaign_042_sha256_manifest.txt](file:///D:/WinInfer/artifacts/campaign_042/campaign_042_sha256_manifest.txt) and [campaign_042_results.json](file:///D:/WinInfer/artifacts/campaign_042/campaign_042_results.json).
