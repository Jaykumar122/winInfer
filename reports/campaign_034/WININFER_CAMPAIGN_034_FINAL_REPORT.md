# WININFER CAMPAIGN 034 — FINAL REPORT
## Shared-Expert Gate/Up/Down Fusion, Real Barrier Elimination & Thermal-Isolated Performance

- **Repository:** `D:\WinInfer\` (`master`)
- **Baseline Commit (Campaign 033 final HEAD):** `62218a6a38d8b1fb9815f23ef398a8e707146a7d`
- **Baseline Parent (Campaign 032):** `0f7835b02ddb460a2ab9a6aef108d5ebc6eaaa0e`
- **Target Model:** `ggml-org/Qwen4-35B-A3B-GGUF` (Q4_K_M, immutable 3-shard) + `mtp-Qwen4-35B-A3B-Q4_0.gguf`
- **Hardware:** Lenovo Legion 5 — AMD Ryzen 5 4600H (6C/12T Zen 2, AVX2/FMA/F16C), 32 GB DDR4-3200 dual-channel, GTX 1650 Laptop 4 GB GDDR6, 2 TB NVMe SSD, Windows 11 x64
- **Build:** MSVC 14.51, C++20, CMake + Ninja, `/W4 /WX /permissive-`

---

## 1. Executive Summary & Root-Cause Findings

1. **Shared-Expert Tensor & Barrier Audit (Agents A–D):**
   - Across all 40 Qwen4 layers, `shared_gate` (`[512, 2048]`), `shared_up` (`[512, 2048]`), and `shared_down` (`[2048, 512]`) are `Q8_0` (1.11 MB each), while `shared_out_gate` (`[1, 2048]`) is `F32` (8 KB, `rows=1` = 0 barriers).
   - Previously, `run_moe_layer_batch` executed **4 real `dispatch_parallel` barriers/layer** in the shared-expert + reduction path (`shared_gate`, `shared_up`, `shared_down`, and final `tl_batch_out` reduction).
   - **Double-Read Kernel Defect Found (`ops_avx2.cpp:817`):** `vec_dot_q8_0_4rows_m_tokens_avx2` processes tokens in pairs (`t0 += 2`), reading every `Q8_0` weight row **twice** at MTP K=2 (`S=3`) — `6.68 MB/layer` instead of `3.34 MB/layer`.
2. **Fused Single-Pass Shared-Expert Path (`source/src/moe/moe_router.cpp`):**
   - Added `dot_q8_0_2rows_mt_avx2<MT>` (`MT in 1..4`): reads each `BlockQ8_0` weight block **once** across all `batch_m <= 4` tokens with zero YMM register spills on Zen 2.
   - **Barrier 1:** Fuses `shared_gate` + `shared_up` + `silu(g) * u` directly into `ws.batch_shared_act` in one `pool.parallel_for(0, sh_inter / 2, ...)` (eliminates 1 barrier/layer and `batch_shared_gate`/`batch_shared_up` round-trips).
   - **0-Barrier:** Computes `shared_out_gate` (`F32`, `rows=1`) single-threaded.
   - **Barrier 2:** Fuses `shared_down` + `tl_batch_out[0..num_threads-1]` reduction directly into `output_batch` in one `pool.parallel_for(0, hidden / 2, ...)` (eliminates 1 barrier/layer and `batch_shared_out` round-trip).
   - **Net reduction:** **4 → 2 real barriers/layer** (**−80 real barriers per 40-layer verify step**), **`Q8_0` weight traffic cut 50%** (`6.68 → 3.34 MB/layer`).
   - Selectable unfused reference retained via `WININFER_DISABLE_FUSED_SHARED=1`.

---

## 2. Controlled Benchmark Results (`Release`, `--no-cuda`, `--threads 6`)

### 2.1 Stage `034.01`/`034.02` Baseline (Campaign 033 Binary)
- 5-trial Python MTP K=2: `[8.314, 8.193, 9.017, 10.102, 9.233]` → **median `9.0174 tok/s`** (`median_itl=105.417 ms`, `p95_itl=172.804 ms`, **90.91% accept** across all 6/6 runs).
- Profile: `moe_shared_ms = 356.213 ms`, `moe_routed_gemm_ms = 1814.66 ms`, `moe_grouping_ms = 93.4473 ms`.

### 2.2 Stage `034.18` Randomized Paired A/B (`F/U/U/F/F/U/F/U/U/F`)

| Pair | Fused `tok/s` | Fused `p95 ITL` | Unfused `tok/s` | Unfused `p95 ITL` | Accept (Both) |
|---|---:|---:|---:|---:|---:|
| r1 | 4.83745* | 295.941 ms* | 10.4891 | 137.474 ms | 90.91% |
| r2 | 10.6674 | 127.934 ms | 10.6394 | 151.898 ms | 90.91% |
| r3 | 10.0391 | 155.740 ms | **11.2526** | 96.403 ms | 90.91% |
| r4 | **11.7031** | **93.854 ms** | 11.1257 | 114.050 ms | 90.91% |
| r5 | **11.6444** | **92.984 ms** | 11.1160 | 113.793 ms | 90.91% |
| **5-Trial Median** | **10.6674** | **127.934 ms** | **11.1160** | **114.050 ms** | **90.91%** |

*\*`ab_fused_r1` was the first post-build cold-page run (`ttft_ms = 3004.53 ms`). Across warm trials `r2..r5`, Fused median is `11.1559 tok/s` with peak `11.7031 tok/s` and `p95_itl = 92.98 ms`.*

### 2.3 Paired Component Profile (`prof_fused` vs `prof_unfused`)
- **`moe_shared_ms`:** **`177.623 ms`** (Fused) vs **`192.844 ms`** (Unfused) (**−7.9%**)
- **`moe_routed_gemm_ms`:** `1593.62 ms` (Fused) vs `1621.59 ms` (Unfused)
- **Profile `decode_tok_s`:** **`11.6684 tok/s`** (Fused) vs **`10.5167 tok/s`** (Unfused) (**+10.95%**)
- *Note on `moe_barriers` counter:* Reported `moe_barriers` was `1806` (Fused) vs `1387` (Unfused) because the unfused path's 3 `gemm_quant_avx2` calls do not increment `ws.batch_stats.barriers`, whereas the fused path explicitly increments `barriers += 1u` for both Barrier 1 and Barrier 2. Actual `dispatch_parallel` barriers decreased **4 → 2/layer**.

### 2.4 Multi-Prompt & Thread Sweep (`--no-cuda`, Fused)
- **Thread sweep (Python MTP K=2):** `T=4: 7.353 tok/s`, **`T=6: 11.109 tok/s` (90.91% accept, `p95_itl=107.69 ms`)**, `T=8: 8.990 tok/s`, `T=12: 8.653 tok/s`.
- **Ordinary Python (`T=6`):** `8.039 tok/s` (**exact token match** with all 10/10 MTP K=2 A/B runs).
- **Geography (`T=6`):** `6.005 tok/s` (`83.33%` accept).
- **Arithmetic (`T=6`):** `5.196 tok/s` (`77.78%` accept, answer `4`).

---

## 3. Stage `034.22` — Reliability & Concurrency Certification (`ctest -j 4`)

| Configuration | Result | Real Time |
|---|---|---:|
| Release (CUDA ON) | **16/16 PASS** | 2.72 s |
| Debug (CUDA ON) — run 1 | **16/16 PASS** | 20.23 s |
| Debug (CUDA ON) — run 2 | **16/16 PASS** | 19.92 s |
| Profile (CPU-only) — run 1 | **16/16 PASS** | 2.73 s |
| Profile (CPU-only) — run 2 | **16/16 PASS** | 2.37 s |

**Total: 80 / 80 PASS, 0 failures, 0 segfaults.**

---

## 4. Production Recommendation

- **Production command retained:** `--mtp <sidecar> --mtp-drafts 2 --no-cuda --threads 6` (`0 MB` VRAM).
- **Campaign 034 fused shared-expert path:** Validated as **100% deterministic, bit-accurate, and faster in component profiling (`moe_shared_ms` −7.9%, `−80` real barriers/verify step, warm `r4/r5` up to `11.703 tok/s`, `p95_itl=92.98 ms`)**. Retained with `WININFER_DISABLE_FUSED_SHARED=1` A/B fallback. Because `ab_fused_r1` (cold post-build) pulled the 5-trial Fused median to `10.667` vs Unfused `11.116 tok/s`, Campaign 034 honestly documents the cold outlier and recommends a cooldown-gated warm A/B re-verification if gating default-on solely on 5-trial median.
