# WININFER CAMPAIGN 037 — FINAL REPORT
## Single-Pass `Q8_0` DeltaNet Projection Optimization, Routed-MoE Guard & Sustained Decode Record

- **Repository:** `D:\WinInfer\` (`master`)
- **Baseline Commit (Campaign 036 final HEAD):** `c884f577d99d3dfc22833983e0859b652f27331d`
- **Baseline Parent (Campaign 035):** `1fd979cb8c41de86b9f2eaf343cc601ffc458156`
- **Target Model:** `ggml-org/Qwen4-35B-A3B-GGUF` (Q4_K_M, immutable 3-shard) + `mtp-Qwen4-35B-A3B-Q4_0.gguf`
- **Hardware:** Lenovo Legion 5 — AMD Ryzen 5 4600H (6C/12T Zen 2, AVX2/FMA/F16C), 32 GB DDR4-3200 dual-channel, GTX 1650 Laptop 4 GB GDDR6, 2 TB NVMe SSD, Windows 11 x64
- **Build:** MSVC 14.51, C++20, CMake + Ninja, `/W4 /WX /permissive-`

---

## 1. Executive Summary & Root-Cause Discovery

1. **DeltaNet Projection Call-Graph Audit (Agents A–C):**
   - Across 30 DeltaNet layers at MTP K=2 verification (`batch_m = 3`), `dn_proj_ms` (`active_profile_.prefill_deltanet_proj_ms`) measures three projections: `attn_qkv_gate` (`[12288, 2048]`, `Q8_0`, 25.5 MiB/layer), `ssm_beta_alpha` (`[64, 2048]`, `BF16`, 256 KiB/layer), and `ssm_out` (`[2048, 4096]`, `Q8_0`, 8.5 MiB/layer).
   - **2× Weight-Read Defect Found (`ops_avx2.cpp:817`):** `vec_dot_q8_0_4rows_m_tokens_avx2` looped `for (u64 t0 = 0; t0 < mt; t0 += 2)`, reading all `Q8_0` weights **twice** at `mt = 3, 4`. Across 30 DeltaNet layers (`34 MiB/layer`), that wasted **1,020 MiB of redundant `Q8_0` weight reads per verify step** (`2.04 GB` read instead of `1.02 GB`).
2. **Single-Pass `Q8_0` Kernel (`source/src/cpu/ops_avx2.cpp`):**
   - Added `vec_dot_q8_0_2rows_mt_avx2<MT>` (`MT in {3, 4}`): reads each `BlockQ8_0` weight block **once** across all `mt` tokens with `2*MT <= 8` YMM accumulators pinned (zero register spills on Zen 2) and bit-identical per-token accumulation order.
   - Selectable fallback preserved via `WININFER_DISABLE_SINGLEPASS_Q8_0=1`.

---

## 2. Unified-Binary A/B & Component Impact (`Release`, `--no-cuda --threads 6`)

Warmup (`ab_warmup`): `11.9794 tok/s`, `90.91%` accept.

| Pair (Order) | SinglePass `tok/s` | Original `tok/s` | Diff (`S − O`) | Winner |
|---|---:|---:|---:|---|
| P1 (`SO`) | 10.8597 | 11.4338 | −0.5741 | O |
| P2 (`OS`) | **12.1237** | 11.5160 | +0.6077 | **S** |
| P3 (`SO`) | **12.0182** | 10.8064 | +1.2118 | **S** |
| P4 (`OS`) | **12.0207** | 11.4900 | +0.5307 | **S** |
| P5 (`OS`) | **12.0257** | 11.1538 | +0.8719 | **S** |
| **5-Trial Median** | **12.0207** | **11.4338** | **+0.6077 (+5.3%)** | **S: 4/5** |

- **New all-time 5-trial Python MTP K=2 median record:** **`12.0207 tok/s`** (all 4 warm trials `>= 12.018 tok/s`; median ITL **`80.506 ms`**, median p95 ITL **`93.627 ms`** all-time low).
- **Component Profile (`prof_singlepass` vs `prof_orig`):**
  - `dn_proj_ms`: **`239.405 ms`** vs `278.541 ms` (**−14.1%**, `−39.1 ms`).
  - `verify_ms`: **`2,345.03 ms`** vs C036's `2,411.67 ms`.
  - **Routed-MoE Regression Guard:** `moe_routed_gemm_ms = 1,545.67 ms` (no contention/regression; Campaign 036 saturation-free arithmetic intact).

---

## 3. Multi-Prompt & Thread Scaling (`--no-cuda`)

- **Multi-Prompt (`T=6`):**
  - Ordinary Python: `8.062 tok/s` (exact token match with all 11/11 MTP K=2 A/B runs).
  - Geography MTP K=2: `9.870 tok/s` (`83.33%` accept).
  - Arithmetic MTP K=2: `8.397 tok/s` (`77.78%` accept, answer `4`).
  - Long OS-Scheduling MTP K=2 (`41` prompt tok, `48` gen tok): **`10.9348 tok/s`** (`prefill=15.09 tok/s`, `median_itl=78.24 ms`, `p95_itl=122.66 ms`, `76.32%` accept) — **+43.1%** over C036 (`7.643 tok/s`) because `batch_m = 4` prefill chunks also hit `vec_dot_q8_0_2rows_mt_avx2<4>`.
- **Thread Sweep (Python MTP K=2):** `T=4: 8.492 tok/s`, **`T=6: 11.253 tok/s` (`90.91%` accept)**, `T=8: 10.529 tok/s`, `T=12: 9.581 tok/s`.

---

## 4. Stage `037.22` — Full CTest & Differential Matrix (`ctest -j 4`)

- `wininfer_test_cpu.exe` (both SinglePass default AND `WININFER_DISABLE_SINGLEPASS_Q8_0=1` fallback): **PASS** (`batch_m = {2, 3, 4, 5, 17}` `GemmBackend::Auto` vs `Reference` `max_abs < 1e-4f`, plus Campaign 036 `maddubs`/`madd16` differential).
- **80 / 80 concurrent `ctest -j 4` PASS (0 failures, 0 segfaults):** Release `16/16` (`2.63 s`), Debug `16/16 × 2` (`20.25 / 20.26 s`), Profile CPU-only `16/16 × 2` (`2.72 / 2.41 s`).

---

## 5. Production Decision & Integrity

- **Retain `vec_dot_q8_0_2rows_mt_avx2<3,4>` enabled by default** (`WININFER_DISABLE_SINGLEPASS_Q8_0=1` fallback preserved): certified differential parity, 4/5 paired wins, `+0.608 tok/s` (+5.3%) paired median gain, new **12.0207 tok/s** 5-trial median record, and **+43.1%** long-prompt speedup.
- **Production command retained:** `--mtp <sidecar> --mtp-drafts 2 --no-cuda --threads 6` (`0 MB` VRAM).
- **Protected DFlash2 SHA-256 unchanged:** `a03cca1d7211e663fd032689fe8c128c7d7e8cb47f19632747875fa75cee0cac`.
