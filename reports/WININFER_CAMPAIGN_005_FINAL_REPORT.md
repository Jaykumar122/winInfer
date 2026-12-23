# WININFER CAMPAIGN 005 FINAL REPORT
## Advanced Memory-Bandwidth Optimization, Adaptive Hybrid Execution, Fused GPU Hyper-Connections & Adaptive MTP Speculative Decoding

**Repository:** `D:\WinInfer\`  
**Branch:** `master`  
**Campaign 004 Baseline Commit:** `299f8b275905925bed792d9eb536df5720bfcde1`  
**Previous Baseline (Campaign 003):** `72b56ac634d1754a7970d0302cd6bb204b4b458e`  
**Model:** `ggml-org/Qwen4-35B-A3B-GGUF` (`Q4_K_M`, 3 shards, rev `a13293c9b6e09d4a3d767b3f5cad8e0b8491eb11`)  
**MTP Sidecar:** `mtp-Qwen4-35B-A3B-Q4_0.gguf` (`1,087,188,640 B`, SHA-256 `a0ffbc982c16e9a51d47a1cd71259ee1aef68bcf37f1435b1d6df23949e2ae57`)  
**Campaign Status:** **COMPLETE** *(Experimental 30 tok/s ambition honestly unreachable — physically limited by `3.2731 GB/tok` active weight traffic vs dual-channel DDR4-3200 + 4 GB GTX 1650 roofline)*  

---

## 1. Executive Summary

Campaign 005 replaced estimated memory traffic with **exact per-token GGUF byte accounting** (`3,121.44 MiB` / `3.2731 GB` active weights/token, excluding sparse PLE lookups), eliminated three verified bottlenecks, and delivered reproducible end-to-end gains across every configuration while preserving 100% Campaign 003 numerical parity (`", I'm trying to use"`) and `8/8` CTest pass status across Release, Debug, and CPU-only Profile builds.

| Configuration (6T, `--prefill-batch 8`, Python 64 tok) | Campaign 004 Warm Median | **Campaign 005 Warm Median** | **Campaign 005 P95 ITL** | **Agent G Independent Repro** | Gain vs C04 |
|---|---:|---:|---:|---:|---:|
| **CPU-only** (`--no-cuda`) | 8.964 tok/s (`111.51 ms`) | **9.304 tok/s** (`106.81 ms`) | 122.70 ms | **9.50–9.67 tok/s** | **+3.8%** (up to +7.9%) |
| **Hybrid Basic** (`1,790 MiB` VRAM) | 10.158 tok/s (`97.43 ms`) | **10.706 tok/s** (`92.90 ms`) | 108.15 ms | — | **+5.4%** |
| **Hybrid Auto / Fused-HC** (`2,292 MiB` VRAM) | *(new)* | **10.810 tok/s** (`91.86 ms`, max `11.03`) | 111.79 ms | **10.79–11.13 tok/s** | **+6.4%** |
| **Hybrid + MTP `K=2`** (`2,088 MiB` VRAM) | 10.563 tok/s (`74.17 ms`) | 10.722 tok/s (`74.33 ms`) | 215.93 ms | — | +1.5% |
| **Hybrid + Adaptive MTP** (`2,088 MiB` VRAM) | *(new)* | **11.691 tok/s** (`74.39 ms`, max `11.72`) | **109.00 ms** *(2x lower!)* | **12.01–12.07 tok/s** | **+10.7%** |
| **Prompt 1 (`2+2`) Hybrid Auto** | 9.811 tok/s | **11.209 tok/s** (`87.42 ms`, max `11.57`) | **102.66 ms** | verified `4` | **+14.2%** |
| **Prompt 2 (`France`) Adaptive MTP** | 12.619 tok/s | **12.791 tok/s** (`71.84 ms`, **max `13.039`**) | **84.43 ms** | verified `Paris` | **+1.4% (13+ peak)** |

Total measured speedup over the Campaign 003 baseline (`3.85–4.11 tok/s`): **`2.94x`–`3.14x`**!

---

## 2. Exact Per-Token Byte Accounting & Roofline (Stages 005.01–005.04)

Parsed directly from `wininfer_cli inspect-gguf --tensors` across all 3 verified shards:
- **Exact Active Weights/Token (excl. sparse PLE rows): `3,121.44 MiB` (`3.2731 GB`)**
  - `attn_qkv_gate` (`Q8_0`, 30 layers): `765.00 MiB` *(GPU resident)*
  - `ffn_gate/up/down_exps` (`Q4_K`, top-8/256, 40 layers): `540.00 MiB` *(CPU DDR4)*
  - `output.weight` (`Q8_0`, 248320×2048): `515.31 MiB` *(GPU resident)*
  - `hc_ffn_down_inject + hc_ffn_up` (`BF16`, 40 layers): `322.50 MiB` *(GPU resident in `auto` non-MTP)*
  - `ssm_out` (`Q8_0`, 30 layers): `255.00 MiB` *(GPU resident)*
  - `hc_attn_down_inject + hc_attn_up` (`Q8_0`, 40 layers): `171.33 MiB` *(GPU resident in `auto` non-MTP)*
  - `attn_q` (`Q8_0`, 10 layers): `170.00 MiB` *(GPU resident)*
  - `ffn_gate/up/down_shexp` (`Q8_0`, 40 layers): `127.50 MiB` *(CPU DDR4)*
  - `attn_output` (`Q8_0`, 10 layers): `85.00 MiB` *(GPU resident)*
  - `ffn_gate_inp` (`F32`, 40 layers): `80.00 MiB` *(CPU DDR4)*
  - Misc (`indexer`, `attn_k/v`, `ssm_beta_alpha`, norms, `ple_key/val`): `89.80 MiB`

**Roofline Reality Check:**
- Achieving `30 tok/s` across `3.2731 GB/tok` requires **`98.19 GB/s` sustained effective bandwidth**.
- Measured CPU DDR4 sustained bandwidth on `output.weight`/`attn_proj`/`router`: **`34.4–35.0 GB/s`**.
- Measured GTX 1650 `output.weight` (`Q8_0` GDDR6): **`98.2 GB/s`** (`5.504 ms`), Pinned H2D **`6.17 GiB/s`**, D2H **`6.08 GiB/s`**, NVMe 1MB Seq Read QD1 **`992.88 MB/s`**.
- Moving **`2,292 MiB/tok`** onto GTX 1650 VRAM (`73.4%` of active weights) leaves `829 MiB/tok` on DDR4-3200, lifting effective whole-model weight bandwidth to **`35.38–39.51 GB/s`** (`10.81–12.07 tok/s`).

---

## 3. Verified Campaign 005 Optimizations (Stages 005.05–005.22)

1. **MoE `Q4_K` 4-Row AVX2 Kernel (`src/moe/moe_router.cpp`):**
   - Replaced 32 `_mm256_mullo_epi32` ops per 4-row block with exact **`_mm256_madd_epi16`** (mathematically bit-exact since `maddubs` outputs `[-3810, 3810]` and 6-bit scale is `[0, 63]`).
   - Added 3-cache-line prefetch (`+0`, `+64`, `+128`) covering full 144-byte `BlockQ4_K` blocks and `+4`-row ahead prefetch in `b1_gu`.
   - Impact: `moe_total` dropped **`35.51 -> 29.40–30.76 ms`** (`-5.9 ms/tok`, CPU-only `8.73 -> 9.50 tok/s` `+8.8%`).
2. **Spin-First `cudaEventQuery` Synchronization (`src/cuda/cuda_backend.cpp`):**
   - Replaced blocking `cudaStreamSynchronize` WDDM OS-thread sleeps with `cudaEventDisableTiming` + `cudaEventQuery` spin-poll (falling back after 65,536 `_mm_pause()` spins).
3. **Fused GPU Hyper-Connection Mix (`hc_mix_fused_sync`, `src/cuda/cuda_kernels.cu`, `cuda_backend.cpp`):**
   - Executes `hc_down -> silu_scale_inject -> hc_up -> gated_sum` on GPU with **1 H2D (`32 KB`), 1 D2H (`8 KB`), and 1 sync** instead of 2 H2D, 2 D2H, 2 syncs + CPU SiLU.
   - Impact: Cut unfused `hc_mix_combine` from **`30.05 -> 20.62–21.62 ms`** while keeping the GPU stream warm (dropping `deltanet_proj` **`24.41 -> 20.54 ms`** and `attn_proj` **`7.12 -> 5.84 ms`**).
4. **Adaptive GPU Residency Policy (`--gpu-residency auto`, `src/runtime/qwen4_engine.cpp`):**
   - **MTP OFF:** Uploads `hc_all` (`243` tensors / **`2,292 MiB`** / `2,560 MiB` budget) with fused GPU HC mix -> **`10.810–11.13 tok/s` ordinary**.
   - **MTP ON:** Reserves VRAM headroom for `mtp_refs_.output_weight` (`Q4_0`) on GPU (`basic` + MTP = **`2,088 MiB`**) so draft latency stays `~540 ms` instead of falling back to CPU (`~850 ms`).
5. **EMA-Based Adaptive MTP Scheduling (`--mtp-adaptive`, `src/runtime/qwen4_engine.cpp`):**
   - Tracks EMA acceptance rate (`alpha=0.35`, initial `0.70`) and dynamically selects `K = 0 / 1 / 2` without altering target-model logits.
   - Impact on Python 64 tokens: acceptance jumped **`69.81% -> 83.87%`**, `p95_itl` dropped **`215.93 -> 109.00 ms` (`2.0x` better tail latency!)**, and warm decode jumped **`10.722 -> 11.691 tok/s`** (Agent G reproduced **`12.01–12.07 tok/s`**).
   - Caveat noted: On tiny 11-token `2+2`, Adaptive MTP recorded `25%` acceptance (`9.233 tok/s` warm vs `11.209 tok/s` non-MTP Hybrid auto) due to insufficient cycles to amortize draft+verify overhead.

---

## 4. Build, CTest Matrix & Independent Agent G Audit

- **CTest (8/8 Passing Across All 3 Configurations):**
  - Release (`CUDA ON`): **8/8 passed** (`1.05 s`; Agent G: `1.01 s`)
  - Debug (`CUDA ON`): **8/8 passed** (`10.82 s`; Agent G: `10.83 s`)
  - Profile (`CPU-only`): **8/8 passed** (`0.90 s`; Agent G: `0.96 s`)
- **Numerical Parity (`--raw --prompt "Hello" --max-tokens 6`):**
  - Campaign 003 Oracle: `", I'm trying to"`, `result_output[0..2]` = `[13.5173, 2.0362, 1.8034]`.
  - CPU-only (`13.6113`), Hybrid auto (`13.5200`), and Hybrid + MTP `K=2` (`13.5569`) all match the exact 6-token greedy continuation `", I'm trying to use"`.
- **Agent G Verdict (`79a46e0d-3c70-43eb-b996-dd696a9f8a61`):**
  - **COMPLETE (30 tok/s Ambition Honestly Unreachable — Hardware Roofline Verified)**.
  - Verified clean `llama.cpp`/`ggml`-free source tree, Campaign 001–004 immutability, all 4 verified GGUF SHA-256 digests, and independent reproduction of CTest, numerical parity, and `9.50–9.67 / 10.79–11.13 / 12.01–12.07 tok/s` warm throughput.
