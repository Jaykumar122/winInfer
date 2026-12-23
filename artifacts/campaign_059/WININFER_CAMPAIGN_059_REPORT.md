# WININFER CAMPAIGN 059 — New Exact Record `13.19 tok/s` (`HC NTA256`), Fast `__dp4a` Kernel Post-Mortem & C060 Design Doc

**Branch:** `c059-gpu-kernels` (branched from `c058-cpu-wins-fast-kernels` `b3a2b72`)  
**Target Model:** `ggml-org/Qwen4-35B-A3B-GGUF` (Q4_K_M, immutable 3 shards) + `mtp-Qwen4-35B-A3B-Q4_0.gguf`  
**Hardware:** Lenovo Legion 5 — AMD Ryzen 5 4600H (6C/12T Zen 2), 32 GB DDR4-3200, GTX 1650 Laptop 4 GB GDDR6 (SM 7.5, `6000 MHz` mem)  
**Build:** MSVC C++20, CMake + Ninja, `/W4 /WX /permissive-`, CUDA ON  
**CTest:** **16/16 PASSED** (`6.71 sec`, `release`)

---

## 1. Executive Summary

- **NEW ALL-TIME EXACT-OUTPUT RECORD (`top_k=8`):** **`13.1895 tok/s` peak (`math`, `p50=58.05 ms`, `verify=8,265.44 ms`) / `12.9271 tok/s` 4-prompt median** (using clean `p2_hc_nta256` `py=12.9106`, `tech=12.7547`, `story=12.9436`, `math=13.1895`):
  - Flags: `WININFER_GPU_LMHEAD_C057=1` + `WININFER_GPU_KERNELS_C059=old` + `WININFER_PREFETCH_V3_C058=off` + `WININFER_Q8_PREFETCH_C058=nta256` + **`WININFER_HC_PREFETCH_C059=nta256`**.
  - **100% exact output hash parity** vs `lmhead` on all 4 prompts (`3/4` exact vs pure CPU).
- **Part 2 (`WININFER_HC_PREFETCH_C059=nta256`):** Dropped **`prefill_hc_ms` from `~1,593 ms` → `1,202.5–1,247.0 ms` (`-360 ms`, `-22.6%`!)** across all 4 prompts!
- **Part 3 (`WININFER_GPU_KERNELS_C059=fast`):** Implemented BOTH `kernel_gemm_batch_q8_0_dp4a_fast<2/3/4>` and `kernel_vec_dot_q4_0_dp4a_fast` in `source/src/cuda/cuda_kernels.cu` — **compiled zero-warning, 100% bit-exact parity vs `old` on all 4 prompts**, and **REJECTED** (`11.36–11.78 tok/s` vs `12.54–12.77 tok/s` old; `lm_head` went `845 → 1,604 ms`!).
  - **Exact root cause identified:** `__ldcs` (`ld.global.cs.u16`) bypassed L1 read-only cache (`__ldg`) AND dropping from `8` → `4` warps/block doubled block count (`31,040 → 62,080` for `248,320` rows), **doubling the redundant per-block FP32→Q8_0 activation re-quantization**!
- **Part 4 (`dn_qkv` with `fast` kernels):** **REJECTED** (`9.17–9.93 tok/s`, `dn_proj_ms = 3,579–3,909 ms`) due to the same `fast` kernel regression.
- **Part 5:** Wrote `docs/c060_gpu_layer_pipeline.md` (GPU-resident non-routed layer architecture, VRAM budget vs `3,296.75 MiB`, exact top-8 tie-break, state rollback, risks).

---

## 2. Part 2 — HyperConn BF16 Prefetch Sweep (`py`, `WININFER_GPU_LMHEAD_C057=1`, exact `336CCF6363A3`)

| Mode | `decode_tok_s` | `p50 ITL` | `prefill_hc_ms` | `verify_ms` | Parity |
|---|---:|---:|---:|---:|---|
| `p2_hc_legacy` (`i+64 T0`) | 11.3325 | 69.58 | 3,014.88* | 9,794.44 | EXACT |
| `p2_hc_off` | 12.6291 | 60.55 | 1,606.35 | 8,687.01 | EXACT |
| **`p2_hc_nta256` (`i+128 NTA`)** | **`12.9106`** | **`59.33`** | **`1,238.19`** | **`8,490.39`** | **EXACT** |
| `p2_hc_nta512` (`i+256 NTA`) | 12.8805 | **59.26** | 1,392.83 | 8,521.94 | EXACT |

---

## 3. Part 3d — Fast `__dp4a` Kernels vs Old (`lmhead` + `off` + `q8_nta256`)

| Prompt | `old` `tok/s` | `fast` `tok/s` | `old` `lm_head_ms` | `fast` `lm_head_ms` | `old` `draft_ms` | `fast` `draft_ms` | Hash Parity |
|---|---:|---:|---:|---:|---:|---:|---|
| `py` | **12.7540** | 11.3560 | **845.23** | 1,603.60 | **1,134.43** | 1,441.06 | **EXACT (`336CCF6363A3`)** |
| `tech` | **12.6383** | 11.7213 | **844.55** | 1,553.92 | **1,163.70** | 1,344.52 | **EXACT (`10D52BE11C5C`)** |
| `story` | **12.5405** | 11.4890 | **852.42** | 1,586.47 | **1,194.48** | 1,392.15 | **EXACT (`3FE36619E0E2`)** |
| `math` | **12.7667** | 11.7771 | **837.69** | 1,556.68 | **1,170.15** | 1,381.68 | **EXACT (`8CF571015E56`)** |

---

## 4. 4-Prompt Champion (`lmhead` + `old` + `off` + `q8_nta256` + `hc_nta256`)

| Prompt | `decode_tok_s` | `p50 ITL` | `draft_ms` | `verify_ms` | `prefill_hc_ms` | `dn_proj_ms` | `moe_routed_ms` | Hash |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `py` (`p2_hc_nta256`) | **12.9106** | **59.33** | 1,138.20 | 8,490.39 | **1,238.19** | 2,227.39 | 3,274.45 | `336CCF6363A3` |
| `tech` | **12.7547** | 61.08 | 1,150.52 | 8,599.06 | **1,246.98** | 2,261.09 | 3,219.07 | `10D52BE11C5C` |
| `story` | **12.9436** | **59.81** | 1,149.52 | 8,446.09 | **1,202.50** | 2,180.24 | 3,236.52 | `3FE36619E0E2` |
| `math` | **13.1895** | **58.05** | 1,131.79 | **8,265.44** | **1,220.36** | **2,147.92** | **3,100.06** | `8CF571015E56` |

---

## 5. Ranked Recommendations for Campaign 060

1. **Fix `kernel_gemm_batch_q8_0_dp4a` properly:** Pre-quantize `X` (`M × cols`, only `24 KB`) **ONCE in a tiny launcher kernel** instead of inside 31,040 thread blocks, keep `8 warps/block` + **`__ldg`** (NOT `__ldcs`!), and test `lm_head_ms` (`845 ms` → expected **`~370–420 ms`**, **`+450 ms` → `~13.8+ tok/s` exact**!).
2. **Promote the 3 proven exact-parity CPU prefetch wins** (`PREFETCH_V3=off`, `Q8_PREFETCH=nta256`, `HC_PREFETCH=nta256`) with a clean 12-pair cool-down A/B!
3. **Implement the C060 GPU layer pipeline prototype** per `docs/c060_gpu_layer_pipeline.md` (start with DeltaNet stage only: 2 sync boundaries/layer).
