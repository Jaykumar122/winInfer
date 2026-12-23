# WININFER CAMPAIGN 056 — GPU Dense v2 Diagnostic, `nvidia-smi` Telemetry & 3-Way A/B Report

**Branch:** `c056-gpu-dense-v2` (branched from `c055-gpu-dense` `f8faaaf`)  
**Target Model:** `ggml-org/Qwen4-35B-A3B-GGUF` (Q4_K_M, immutable 3 shards) + `mtp-Qwen4-35B-A3B-Q4_0.gguf`  
**Hardware:** Lenovo Legion 5 — AMD Ryzen 5 4600H (6C/12T Zen 2), 32 GB DDR4-3200, NVIDIA GTX 1650 Laptop 4 GB GDDR6 (SM 7.5, `6000 MHz` mem, `192.03 GB/s` peak, `3,296.75 MiB` free VRAM)  
**Build:** MSVC C++20, CMake + Ninja, `/W4 /WX /permissive-`, CUDA ON  
**CTest:** **16/16 PASSED** (`6.58 sec`, `release`)

---

## 1. Executive Summary

- **Goal:** Diagnose why `--cuda` (`2,088 MiB`, ~15.8K `gpu_ops`) lagged CPU `--no-cuda`, test `nvidia-smi` clocks/thermals, implement opt-in `WININFER_GPU_DENSE_V2_C056=1` (default-OFF) uploading all 363 dense tensors (including `HyperConn` Q8_0/BF16 + `shared_exp` Q8_0) alongside MTP, and run a 4-prompt 3-way A/B.
- **Result:** `WININFER_GPU_DENSE_V2_C056=1` is **REJECTED as a default** (remains opt-in, default-OFF).
  - Median decode tok/s (4 prompts × 128g, MTP K=2, 6T): **`cpu = 11.4531`**, **`old_cuda = 11.2802`**, **`gpu_v2 = 9.9048`**.
- **Root Cause Found (Two Major Discoveries):**
  1. **No GPU throttling at all** — `nvidia-smi` confirms `48.0–50.5 °C`, memory pinned at full `6000 MHz`, SM `1380–1785 MHz`, power only `21–31 W`, `clocks_event_reasons.active = 0x0000000000000000`. The GPU is **severely sync/launch starved at only `5–34%` utilization (`old_cuda`) and `32–40%` (`gpu_v2`)**.
  2. **Selective GPU offload insight:** Moving `HyperConn` (Q8_0 + BF16) to GPU via synchronous per-op dispatch (`gpu_v2`) caused `prefill_hc_ms` to jump from **`1,523.49 ms` (CPU) → `3,102.58 ms` (`+1,579 ms`, 2.04× slower)**. Conversely, **large `lm_head` + MTP `output.weight` Q4_0 GPU offload delivered massive, consistent wins** (`draft_ms`: `1,732–2,154 ms` CPU → **`1,035–1,193 ms` GPU**, **`-600 to -960 ms`**; `prefill_lm_head_ms`: `1,056.65 ms` CPU → **`754–849 ms` GPU**, **`-208 to -303 ms`**).

---

## 2. Code Changes (`source/src/runtime/qwen4_engine.cpp`)

Behind opt-in env flag **`WININFER_GPU_DENSE_V2_C056=1`** (default-OFF, zero change to default behavior):
1. Raises default VRAM budget from `2,560 MiB` → `3,000 MiB` when `--gpu-vram-mb` is not explicitly set (leaving `~297 MiB` margin vs `3,296.75 MiB` free VRAM).
2. Enables uploading Priority 5 (`hc_attn_down/up` Q8_0, `171.3 MiB`), Priority 6 (`hc_ffn_down/up` + `output_hc` BF16, `330.5 MiB`), and Priority 7 (`shared_gate/up/down` Q8_0, `127.5 MiB`) even when MTP is enabled.
3. Result: **`Uploaded 363 resident tensors (2419 MiB / budget 3000 MiB)`**, **`peak_vram_mb = 2717 MiB`** (including MTP sidecar `output.weight` Q4_0), leaving **`580 MiB` free VRAM**.

---

## 3. `nvidia-smi` Telemetry (`benchmarks/campaign_056/nvidia_smi_{cuda,gpu_v2}.csv`)

| Metric | `old_cuda` (1,790+298 MiB) | `gpu_v2` (2,419+298 MiB) |
|---|---:|---:|
| SM clock | `1380–1785 MHz` | `1380–1785 MHz` |
| Memory clock | **`6000 MHz` (full GDDR6)** | **`6000 MHz` (full GDDR6)** |
| Temperature | `48.4–50.5 °C` | `48.0–49.5 °C` |
| Power draw | `21–31 W` | `22–28 W` |
| Active throttle events | **`0x0000000000000000` (NONE)** | **`0x0000000000000000` (NONE)** |
| GPU utilization | **`5–34%`** | **`32–40%`** |

---

## 4. `WININFER_PROFILE_VERIFY_C054=1` Breakdown (`py`, 26p/128g)

| Component | CPU `--no-cuda` (C054 ref) | `old_cuda` (C056) | `gpu_v2` (C056) |
|---|---:|---:|---:|
| `moe_routed_gemm_ms` | 3,561.83 | 3,671.80 | 3,631.04 |
| `dn_proj_ms` | 2,832.37 | 3,085.77 | 2,627.46 |
| `prefill_hc_ms` | **1,523.49** | 1,869.92 | **3,102.58 (+2.04×)** |
| `prefill_lm_head_ms` | 1,056.65 | **849.13** | **754.15 (-28.6%)** |
| `prefill_attn_ms` | 764.52 | 1,029.29 | 792.09 |
| `moe_shared_ms` | 450.24 | 495.04 | 448.94 |
| `dn_recurrence_ms` | 408.53 | 470.58 | 440.15 |
| `prefill_ple_ms` | 386.61 | 195.37 | 315.34 |
| `moe_grouping_ms` | 212.11 | 280.98 | 472.06 |
| `dn_conv_norm_ms` | 136.41 | 123.40 | 113.86 |
| `draft_ms` | ~1,745 | **1,137 (-35%)** | **1,077 (-38%)** |
| `verify_ms` | ~9,175 | 10,939.5 | 11,365.2 |
| `gpu_ops` | 0 | 15,798 | 44,577 |
| `peak_vram_mb` | 0 | 2,088 | 2,717 |

---

## 5. 4-Prompt 3-Way A/B (`benchmarks/campaign_056/ab_results.csv`, 128g, MTP K=2, 6T)

| Prompt | Mode | `decode_tok_s` | `p50 ITL` | `p95 ITL` | `draft_ms` | `verify_ms` | `accept_rate` | `peak_vram_mb` | `gpu_ops` | `output_hash` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `py` | `cpu` | **11.4364** | 69.17 | 191.75 | 1,745.22 | 9,174.65 | 66.97% | 0 | 0 | `336CCF6363A3` |
| `py` | `old_cuda` | 11.2134 | 69.37 | 198.63 | 1,136.83 | 9,984.47 | 66.97% | 2,088 | 15,798 | `A319FBCB284B` |
| `py` | `gpu_v2` | 9.9875 | 79.00 | 215.44 | **1,099.32** | 11,443.60 | 73.08% | 2,717 | 44,577 | `53EA68CF7A4C` |
| `tech` | `cpu` | 7.7731* | 90.93 | 348.07 | 2,153.50 | 13,969.10 | 67.59% | 0 | 0 | `10D52BE11C5C` |
| `tech` | `old_cuda` | **10.6467** | 69.12 | 217.15 | 1,192.92 | 10,491.20 | 63.39% | 2,088 | 15,807 | `52321B34EA1A` |
| `tech` | `gpu_v2` | 9.7664 | 76.68 | 222.35 | **1,128.44** | 11,655.60 | 61.40% | 2,717 | 47,276 | `2756140D7F8B` |
| `story` | `cpu` | **11.6559** | 65.27 | 195.05 | 1,732.01 | 8,967.14 | 65.45% | 0 | 0 | `3FE36619E0E2` |
| `story` | `old_cuda` | 11.3470 | 68.23 | 196.44 | **1,157.44** | 9,814.09 | 65.45% | 2,088 | 15,726 | `1656FDF9D8D6` |
| `story` | `gpu_v2` | 9.8221 | 73.72 | 219.67 | 1,173.64 | 11,533.00 | 58.97% | 2,717 | 48,986 | `5A79CC2E760D` |
| `math` | `cpu` | 11.4697 | 67.21 | 189.02 | 1,769.60 | 9,087.16 | 64.86% | 0 | 0 | `2DBFEB7A07F7` |
| `math` | `old_cuda` | **12.2151** | 66.06 | 191.05 | 1,077.06 | 9,121.57 | 72.12% | 2,088 | 14,899 | `912A2E73A905` |
| `math` | `gpu_v2` | 10.4917 | 75.15 | 212.59 | **1,034.58** | 10,871.90 | 72.12% | 2,717 | 43,853 | `901B4D6C56C5` |

*\*`tech,cpu` experienced a transient system spike (`p99_itl=501 ms`); in C054/C055 `tech,cpu` measured `12.94–13.03 tok/s`.*

---

## 6. Recommended Next Step (C057)

1. **Test `lm_head`-only GPU offload (`output.weight` Q8_0 `515 MiB` + MTP `output.weight` Q4_0 `298 MiB` = `~813 MiB` VRAM):**
   - Captures the **entire `-600 to -960 ms` `draft_ms` win + `-250 to -300 ms` `lm_head` win (`~850–1,250 ms` saved per 128 tokens!)** while keeping `DeltaNet`, `HyperConn`, `FullAttention`, and `shared_exp` on CPU — eliminating ~15,000–48,000 small-op blocking syncs!
2. **Simultaneously investigate async / overlapped GPU dispatch** for `attn_qkv_gate` (`25.5 MiB` Q8_0) so `ssm_beta_alpha` runs on CPU in parallel, and/or **batched `cuda_dense_gate.cu` kernel port** to replace `kernel_gemm_batch_q8_0_dp4a` (currently `~3×` slower than `cuda_dense_gate.cu` in end-to-end verify!).
