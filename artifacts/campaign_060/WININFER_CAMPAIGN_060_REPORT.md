# WININFER CAMPAIGN 060 — Pre-Quantized `__dp4a` Kernel Breakthrough (`14.64 tok/s`, `lm_head = 365 ms`, `draft = 745 ms`)

**Branch:** `c060-validate-preq` (branched from `c059-gpu-kernels` `4a96005`)  
**Target Model:** `ggml-org/Qwen4-35B-A3B-GGUF` (Q4_K_M, immutable 3 shards) + `mtp-Qwen4-35B-A3B-Q4_0.gguf`  
**Hardware:** Lenovo Legion 5 — AMD Ryzen 5 4600H (6C/12T Zen 2), 32 GB DDR4-3200, GTX 1650 Laptop 4 GB GDDR6 (SM 7.5, `6000 MHz` mem)  
**Build:** MSVC C++20, CMake + Ninja, `/W4 /WX /permissive-`, CUDA ON  
**CTest:** **16/16 PASSED** (`6.33 sec`, `release`)

---

## 1. Executive Summary

- **Root Cause Fixed:** In C059, `kernel_gemm_batch_q8_0_dp4a` re-quantized `X` (`M × cols`) from FP32 → Q8_0 inside **every single thread block** (`31,040–62,080` redundant passes per `lm_head` call!).
- **Fix Implemented (`WININFER_GPU_KERNELS_C060=preq`, default-OFF):**
  1. `kernel_quantize_x_q8_0_preq`: quantizes `X[batch_m, cols]` **ONCE** per call (1 block, 256 threads) into lazily allocated device scratch (`d_q`, `d_d`).
  2. `kernel_gemm_batch_q8_0_dp4a_preq<2/3/4>`: `8` warps/block, **ZERO `__syncthreads()`**, **`__ldg`** read-only cache, pure streaming `__dp4a`.
  3. `kernel_vec_dot_q4_0_dp4a_preq`: same pre-quantized `__ldg` `__dp4a` design for MTP `output.weight` Q4_0 (`M=1`).
- **ALL-TIME NEW RECORDS (`top_k=8`, zero quality loss):**
  - **`lmhead + preq` (`788 MiB` VRAM, 4/4 EXACT hash parity vs `old`):**
    - **Median decode:** **`13.9787 tok/s`** vs `old` `12.6567 tok/s` (**`+1.3220 tok/s`, `+10.45%`!**)
    - **Peak:** **`14.3408 tok/s` (`tech`, `p50=54.91 ms`)**
    - **`lm_head_ms`:** **`844.86 ms` → `370.57 ms` (`2.28×` faster, hitting the `~366 ms` theoretical gate prediction!)**
    - **`draft_ms`:** **`1,184.57 ms` → `749.53 ms` (`-435 ms`, `-36.7%` faster!)**
  - **`dn_qkv + preq` (`1,723 MiB` VRAM):**
    - **Median decode:** **`14.2162 tok/s`** (**`+1.56 tok/s`, `+12.3%` vs `old`!**)
    - **Peak:** **`14.6429 tok/s` (`math`, `p50=51.82 ms`, `verify=7,667.85 ms`, `dn_proj=1,889.45 ms`, `lm_head=365.44 ms`)**

---

## 2. Part 2d — Interleaved `old` vs `preq` (`lmhead` + `off` + `q8_nta256` + `hc_nta256`, 128g, MTP K=2, 6T)

| Prompt | `old` `tok/s` | **`preq` `tok/s`** | Gain | `old` `lm_head` | **`preq` `lm_head`** | `old` `draft` | **`preq` `draft`** | `old` `verify` | **`preq` `verify`** | Parity |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `py` | 12.3199 | **13.7467** | **+11.58%** | 851.18 | **378.71** | 1,195.37 | **744.74** | 8,879.71 | **8,281.05** | **EXACT (`336CCF6363A3`)** |
| `tech` | 12.9325 | **14.3408** | **+10.89%** | 833.55 | **366.75** | 1,173.77 | **744.69** | 8,403.54 | **7,885.31** | **EXACT (`10D52BE11C5C`)** |
| `story` | 12.3808 | **13.9702** | **+12.84%** | 853.13 | **373.13** | 1,233.67 | **777.72** | 8,787.41 | **8,080.45** | **EXACT (`3FE36619E0E2`)** |
| `math` | 13.0069 | **13.9872** | **+7.54%** | 838.53 | **368.00** | 1,146.12 | **754.31** | 8,385.30 | **8,104.49** | **EXACT (`8CF571015E56`)** |
| **Median** | **12.6567** | **13.9787** | **+10.45%** | **844.86** | **370.57** | **1,184.57** | **749.53** | **8,595.48** | **8,092.47** | **4/4 EXACT** |

---

## 3. Part 3 — `dn_qkv + preq` (`1,723 MiB` VRAM, DeltaNet `attn_qkv_gate` + Attn `attn_q` + `lm_head` + MTP `output.weight` on GPU)

| Prompt | `decode_tok_s` | `p50 ITL` | `draft_ms` | `verify_ms` | `lm_head_ms` | `dn_proj_ms` | `prefill_hc_ms` | Hash |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `py` | **14.0456** | **53.32** | 780.15 | 8,021.31 | 379.80 | **1,970.73** | 1,300.77 | `E089BE642FC9` |
| `tech` | **14.3868** | **52.67** | 777.47 | 7,812.82 | 371.65 | **1,907.02** | 1,250.81 | `52321B34EA1A` |
| `story` | **13.9357** | **52.53** | 789.99 | 8,084.10 | 376.33 | **1,960.08** | 1,255.66 | `747CD304DE6B` |
| `math` | **14.6429** | **51.82** | 771.13 | **7,667.85** | **365.44** | **1,889.45** | 1,292.50 | `294BF9F48DA4` |
| **Median** | **14.2162** | **52.60** | **778.81** | **7,917.07** | **373.99** | **1,933.55** | **1,274.08** | — |

---

## 4. Note on Claude Relay

Claude's browser tab hit its free-tier limit (`"You are out of free messages until 6:00 AM"`) after returning the C060 prompt, so this report is saved locally and committed to `c060-validate-preq` ready to send after 6:00 AM.

---

## 5. Ranked Next Steps (C061)

1. **Test `old_cuda` + `preq`** (adds `ssm_out` 255 MiB + `attn_output` 255 MiB on GPU with `preq`!) — could push **past `15.0+ tok/s` exact** immediately with zero new kernel code!
2. **Pre-quantize `X` for BF16 HyperConn**? No, BF16 stays fast on CPU with `nta256` (`1,203–1,256 ms`).
3. **Overlap GPU `attn_qkv_gate` with CPU `ssm_beta_alpha`** + **test `preq` stacked with `WININFER_MOE_TOPK_C058=6`** (likely **`~16.0+ tok/s`** opt-in!).
4. **Add formal `tools/ab_paired.ps1` 12-pair cool-down A/B** and promote `WININFER_GPU_KERNELS_C060=preq`, `WININFER_GPU_LMHEAD_C057=1`, `WININFER_PREFETCH_V3_C058=off`, `WININFER_Q8_PREFETCH_C058=nta256`, `WININFER_HC_PREFETCH_C059=nta256` to default-ON.
