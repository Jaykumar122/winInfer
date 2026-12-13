# WININFER CAMPAIGN 014 — FINAL REPORT
## Exact Q8_0 Integer Projection Kernels, Thermal-Stable Benchmarking & DFlash Block-Diffusion Speculative Decoding Research

- **Project:** WinInfer (`D:\WinInfer\`)
- **Campaign:** 014 (Stages `014.00`–`014.24`)
- **Branch / Baseline Commit:** `master` @ `3964eaeac923aafeb051128a63ca53875ff4a18c` (Campaign 013 final commit)
- **Model:** `ggml-org/Qwen4-35B-A3B-GGUF` (revision `a13293c9b6e09d4a3d767b3f5cad8e0b8491eb11`, Q4_K_M, 3 shards, `32,897,838,496` bytes)
- **MTP Sidecar:** `mtp-Qwen4-35B-A3B-Q4_0.gguf` (`1,087,188,640` bytes, SHA-256 `a0ffbc982c16e9a51d47a1cd71259ee1aef68bcf37f1435b1d6df23949e2ae57`)
- **Hardware:** Lenovo Legion 5 15ARH05 / 82B5 (AMD Ryzen 5 4600H 6C/12T AVX2/FMA/F16C, 32 GB DDR4-3200, GTX 1650 Laptop 4 GB GDDR6 SM 7.5, 2 TB NVMe SSD, Windows 11 x64)
- **Build:** MSVC `19.51.36231` + CMake + Ninja, C++20 (`/W4 /WX /permissive-`)

---

## 1. Executive Summary

1. **Workstream A — Exact Non-Saturating `Q8_0 × Q8_0` Integer AVX2 (`ops_avx2.hpp/.cpp`, `--gemm-backend q8int`):**
   - Implemented `quantize_row_q8_0_avx2`, `vec_dot_q8_0_q8_0_avx2`, and `vec_dot_q8_0_q8_0_4rows_m_tokens_avx2` using `_mm256_sign_epi8` + `_mm256_maddubs_epi16` + `_mm256_madd_epi16` (no AVX-VNNI `VPDPBUSD`, no `dp4a`).
   - **Mathematical Non-Saturation Proof:** `|w| ∈ [0, 128]`, `sign(x, w) ∈ [-127, 127]` → max pair sum `128×127×2 = 32,512 ≤ 32,767` (`INT16_MAX`). Verified by `test_q8_0_int_parity` (extreme `-128×127` everywhere + batched tail parity `rel_err < 1.5e-2f`, `cos_sim > 0.9999`).
   - **Measured Negative Result (Honest Engineering Verdict):** On Zen 2 (`Ryzen 5 4600H`), **`Tiled4x8` FP32 FMA beats `Q8_0Int` by `1.20×–1.93×`** in microbenchmarks and **`+18.3%` end-to-end (`25.72` vs `21.73 tok/s`)** because per-block `hsum_epi32` + `2× vpsignb` + activation quantization creates serial latency that FP32 FMA avoids by accumulating straight across 8 YMMs. Retained `--gemm-backend q8int` as a tested optional backend and kept `Tiled4x8` FP32 FMA as `Auto`.
2. **Workstream B — Thermal-Stable Benchmark Controller (`tools/thermal_bench.ps1`):**
   - Built automated cooldown, before/after telemetry (`nvidia-smi` temp/clocks/util/VRAM/power + `Win32_Processor` clock/load), eligibility flags, and JSON logging (`artifacts/campaign_014/thermal_matrix.json`).
   - Honestly reports `cpu_temp_c = "unavailable_user_mode"` (no fabricated CPU temperature sensors).
3. **Workstream C — DFlash Block-Diffusion Speculative Decoding Research (`dflash_compatibility.json`):**
   - Identified **`RadixArk/Qwen4-35B-A3B-Dflash2`** (~395M params BF16, ~790 MB; GGUF mirror **`gufo-org/Qwen4-35B-A3B-DFlash2-GGUF`**) — **5 causal GQA layers** tapping target layers **`[19, 23, 27, 31, 35]`** with **verification width 8** (1 anchor + 7 parallel draft proposals).
   - **Did NOT download** the checkpoint without explicit user approval per Campaign 014 rules. Documented exact hidden-state extraction footprint (`5 × 2048 f32 = 40 KiB/token`, bounded!) and VRAM budget implications (`2,419 MiB` currently used with MTP vs `2,560 MiB` WDDM cap).

---

## 2. Thermal-Controlled End-to-End Matrix (`artifacts/campaign_014/thermal_matrix.json`)

| Label | Backend | Prompt Tok | Prefill (tok/s) | TTFT (ms) | Decode (tok/s) | `hc` (ms) | `dn_proj` (ms) | `attn` (ms) | `moe` (ms) | Eligible / Clocks |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `C14_534_CPU_TILED4X8_COLD` | `tiled4x8` | 534 | **25.58** | 20,877.0 | 9.09 | 2,221.3 | 5,417.5 | 1,803.0 | 10,494.3 | `True` (`3000→3000 MHz`, `49.3→51.1°C`) |
| `C14_534_CPU_TILED4X8_WARM` | `tiled4x8` | 534 | **25.72** | 20,764.6 | 8.99 | **2,217.2** | **5,423.0** | **1,801.2** | 10,391.7 | `True` (`3000→3000 MHz`, `50.3→51.1°C`) |
| `C14_534_CPU_Q8INT_WARM` | `q8int` | 534 | 21.73 | 24,569.2 | 8.48 | 2,654.3 | 8,025.5 | 2,579.3 | 10,320.1 | `True` (`3000→3000 MHz`, `50.4→50.5°C`) |
| `C14_SHORT_MTP_WARM` | `auto` + MTP | 17 | 14.57 | 1,167.1 | **9.37** | 195.6 | 156.1 | 60.4 | 689.5 | `True` (`3000→3000 MHz`, `50.1→49.9°C`) |

### `Q8_0` & `BF16` Microbenchmarks (`M=32, T=6`, `q8_int_vs_fp32.txt`)
- **`Q8_0 260×8192`:** `Tiled4x8` **`539.27 us` (`252.78 GFLOP/s`)** vs `Q8_0Int` `920.21 us` (`1.71×` slower)
- **`Q8_0 8192×256`:** `Tiled4x8` **`593.02 us` (`226.33 GFLOP/s`)** vs `Q8_0Int` `1,145.77 us` (`1.93×` slower)
- **`Q8_0 12288×2048`:** `Avx2` **`6,516.93 us`** / `Tiled4x8` `6,897.72 us` vs `Q8_0Int` `10,844.71 us`
- **`Q8_0 2048×4096`:** `Tiled4x8` **`2,929.81 us` (`183.24 GFLOP/s`)** vs `Q8_0Int` `3,510.37 us` (`1.20×` slower)
- **`BF16 260×8192`:** `Tiled4x8` **`379.45 us` (`359.24 GFLOP/s`, `3.47×` vs `Avx2`)**
- **`BF16 8192×256`:** `Tiled4x8` **`383.21 us` (`350.25 GFLOP/s`, `3.73×` vs `Avx2`)**

---

## 3. Verification, Limitations & Campaign 015 Priorities
- **Concurrent CTest:** Release CUDA ON **`13/13`** (`2.63s`), Debug CUDA ON **`13/13`** (`7.79s`), Profile CPU-only **`13/13`** (`3.97s`).
- **Recommended Campaign 015:** With user approval, download and verify `gufo-org/Qwen4-35B-A3B-DFlash2-GGUF` (Q4/Q8, ~220–450 MB) and prototype the **5-layer causal GQA DFlash2 draft model** tapping target layers `[19, 23, 27, 31, 35]` to test whether 8-token block verification beats MTP (`9.37–11.11 tok/s`) on decode!
