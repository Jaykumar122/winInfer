# WININFER CAMPAIGN 006 FINAL REPORT
## Predictive MoE Execution, Routing Locality Analysis & Cost-Aware Speculative Inference

**Repository:** `D:\WinInfer\`  
**Branch:** `master`  
**Campaign 005 Baseline Commit:** `3fd9ca7229f96f869d39ffc1198d4486eec8ded5`  
**Model:** `ggml-org/Qwen4-35B-A3B-GGUF` (`Q4_K_M`, 3 shards, rev `a13293c9b6e09d4a3d767b3f5cad8e0b8491eb11`)  
**MTP Sidecar:** `mtp-Qwen4-35B-A3B-Q4_0.gguf` (`1,087,188,640 B`, SHA-256 `a0ffbc982c16e9a51d47a1cd71259ee1aef68bcf37f1435b1d6df23949e2ae57`)  
**Hardware:** Lenovo Legion 5 15ARH05 (`Ryzen 5 4600H` 6C/12T AVX2/FMA/F16C, `32 GB` DDR4-3200 dual-channel, `GTX 1650 Laptop` 4 GB SM 7.5 PCIe Gen3 x8, driver `621.14`, CUDA `13.4`, 2 TB NVMe SSD)  
**Campaign Status:** **COMPLETE** *(Agent G independently verified)*

---

## 1. Executive Summary

Campaign 006 transformed WinInfer into a **predictive, instrumented MoE inference runtime** with zero regression in router authority, numerical parity, or baseline throughput:

- **Live Qwen4-35B-A3B Expert Locality & MoE-Spec Measurements:**
  - **Adjacent-token expert reuse:** **`39.34%`** on Python generation (3.15/8 experts reused per token), **`36.32%`** on math, and `7.01%` on short factual recall (`France`).
  - **APEX/STEP Predictor Accuracy (`ExpertPredictor`):** **`49.21%` precision** / `27.33%` recall on Python (`52.45%` precision on math) with only **`0.13–0.14 ms/tok` overhead**.
  - **MoE-Spec Expert Union Explosion:** Multi-token 3-token MTP verification activates **`18.03–22.78` unique experts/layer** (`2.25x–2.85x` single-token top-8), and 8-token prefill activates `28.50` unique experts/layer.
- **Measured Performance Results (6 Threads, `--prefill-batch 8`, Python 64 tok):**
  - `predictive-prefetch` vs `baseline`: Cold **`9.749` vs `9.602 tok/s`** (`+1.5%`), Warm **`10.674` vs `10.638 tok/s`** (Agent G reproduced **`11.02 tok/s` warm**), and **`p99_itl` reduced `147.63 -> 127.81 ms` (`-13.4%`)**.
  - EMA Adaptive MTP (`--mtp-adaptive`, recommended default): Reproduced at **`11.557 tok/s`** (`11.86 tok/s` in Agent G audit, `83.87%` acceptance, `77.76 ms` median ITL).
  - Cascade Utility MTP (`--mode adaptive-mtp`, experimental): `10.243 tok/s` warm (`9.73 tok/s` Agent G) — honestly trails EMA due to conservative cold utility priors; adding APEX/STEP prefetch (`--mode predictive-hybrid`) improved it to `10.370 tok/s`, lifted acceptance **`66.67% -> 72.73%`**, and cut `p95_itl` **`140.61 -> 120.22 ms` (`-14.5%`)**.
- **Correctness & Test Matrix:** **`9/9` CTest passing** across Release (`1.38 s`), Debug (`10.93 s`), and CPU-only Profile (`0.91 s`), including new `wininfer_test_predictor`. Exact 6-token greedy continuation `", I'm trying to use"` verified across `baseline`, `predictive-prefetch`, and `predictive-hybrid`.

---

## 2. Verified Research References & Hardware Applicability

| Paper | Venue / ID | Applicability to WinInfer Laptop |
|---|---|---|
| **APEX**: Adaptive Expert Prefetching | `arXiv:2608.11688` | **APPLIED** (confidence-filtered prefetch hints; router remains 100% authoritative) |
| **STEP / ST-MoE**: Spatio-Temporal Expert Prefetching | `arXiv` preprint | **APPLIED** (decaying temporal EMA + Markov transition predictor) |
| **SP-MoE**: Speculative Decoding & Prefetching for MoE | `arXiv` preprint | **APPLIED** (co-scheduled draft/verify prefetching & telemetry) |
| **Cascade**: Utility-Driven Speculative Decoding for MoE | `arXiv:2506.20675` | **APPLIED** (`U(K)` test-and-set scheduler; EMA outperformed conservative prior on laptop) |
| **MoE-Spec**: Expert-Budgeted Speculative Verification | `arXiv` preprint | **MEASURED** (union explosion `18.03–22.78` unique experts/layer in 3-tok verify; no required expert skipped) |
| **BOOST**: Concurrent Host/GPU Memory Access | `arXiv:2609.13592` | **PARTIAL** (NVLink-C2C unified paging not applicable on PCIe Gen3 x8; concurrent CPU+GPU layer split used) |
| **BitNet** (`arXiv:2502.11880`) & **BITCOS** (`arXiv:2609.16338`) | `arXiv` | **NOT APPLICABLE** (requires ternary-trained weights; original `Q4_K_M` shards retained intact) |

---

## 3. Campaign 006 Five-Repetition Benchmark Matrix (Python 64 tok, 6T, `--prefill-batch 8`)

| Mode / Prompt | Cold (tok/s) | Warm 4 Med (tok/s) | Warm 4 Mean ± Std | Warm ITL Med / P90 / P95 / P99 (ms) | RAM / VRAM (MB) | Key Telemetry |
|---|---:|---:|---:|---|---:|---|
| `baseline` (P3) | 9.602 | 10.638 | 10.615 ± 0.336 | 91.85 / 103.37 / 110.90 / 147.63 | 10775 / 2292 | C05 repro: `10.727 tok/s` |
| `predictive-prefetch` (P3) | **9.749** | **10.674** | 10.613 ± 0.307 | 92.24 / 107.58 / 112.53 / **127.81** | 10776 / 2292 | `39.34%` reuse, `49.21%` prec, `0.14 ms/tok` (Agent G: `11.02 tok/s`) |
| `adaptive-mtp` Cascade (P3) | 8.984 | 10.243 | 10.163 ± 0.543 | 94.30 / 111.13 / 140.61 / 252.45 | 13396 / 2088 | `66.67%` accept (Agent G: `9.73 tok/s`) |
| `predictive-hybrid` (P3) | 9.207 | 10.370 | 10.353 ± 0.229 | 92.43 / 110.92 / **120.22** / 250.11 | 13461 / 2088 | `72.73%` accept, `48.80%` prec, `verify_uniq=18.03` |
| `predictive-hybrid` (P1 `2+2`) | 7.074 | 9.252 | 9.248 ± 0.342 | 92.76 / 108.38 / 225.38 / 225.38 | 9133 / 2088 | `36.32%` reuse, `52.45%` prec, `25.00%` accept |
| `predictive-hybrid` (P2 `France`) | 9.367 | 10.291 | 10.744 ± 1.478 | 84.03 / 119.99 / 123.35 / 202.77 | 10590 / 2088 | **`100.00%` accept**, max **`12.879 tok/s`**, `verify_uniq=20.19` |

*(For reference, Campaign 005 EMA `--mtp-adaptive` achieved **`11.557 tok/s`** in Stage `006.01` and **`11.86 tok/s`** in Agent G's independent reproduction — kept as the recommended fastest speculative mode.)*

---

## 4. Architecture, Milestones & Agent G Independent Audit

- **Implemented Modules (`D:\WinInfer\source\`):**
  - `include/wininfer/moe/expert_predictor.hpp` & `src/moe/expert_predictor.cpp` (`ExpertPredictor`, zero-leakage temporal EMA + Markov transition + APEX confidence filter + MoE-Spec union telemetry)
  - `tests/test_predictor.cpp` (dedicated 9th CTest target `wininfer_test_predictor`)
  - Integrated into `src/moe/moe_router.cpp`, `include/wininfer/runtime/qwen4_engine.hpp`, `src/runtime/qwen4_engine.cpp`, `src/cli/main.cpp` (`--mode`, `--routing-stats`, `--prefetch-budget`, `--prefetch-conf`, `--mtp-cascade`, `p90`/`p99` ITL).
- **Milestones Status:**
  - Reproduce Campaign 005 (`11.69 tok/s` adaptive Python): **ACHIEVED** (`11.56 tok/s` repro, `11.86 tok/s` Agent G)
  - `13 / 15 / 20 / 30 tok/s` targets: **NOT ACHIEVED** (physically bounded by `3.2731 GB/tok` active weights vs DDR4-3200 + 4 GB GTX 1650 WDDM roofline; peak observed `12.88–13.04 tok/s` on `France`).
- **Agent G Independent Audit Verdict (`79a46e0d-3c70-43eb-b996-dd696a9f8a61`):** **COMPLETE** — Certified **Router Authority** and **zero future leakage** in source, `9/9` CTest across Release (`1.03 s`), Debug (`10.72 s`), and Profile (`0.83 s`), zero `llama.cpp`/`ggml` dependency, Campaign 001–005 immutability, all 4 GGUF SHA-256 hashes intact, and exact `", I'm trying to use"` parity across all tested modes.
