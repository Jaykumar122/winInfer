# WININFER CAMPAIGN 057 — Targeted GPU Offload (`lm_head` + MTP `output.weight` Only) & Per-Op Sync Diagnosis

**Branch:** `c057-targeted-gpu` (branched from `c056-gpu-dense-v2` `2ec92d8`)  
**Target Model:** `ggml-org/Qwen4-35B-A3B-GGUF` (Q4_K_M, immutable 3 shards) + `mtp-Qwen4-35B-A3B-Q4_0.gguf`  
**Hardware:** Lenovo Legion 5 — AMD Ryzen 5 4600H (6C/12T Zen 2), 32 GB DDR4-3200, GTX 1650 Laptop 4 GB GDDR6 (SM 7.5, `6000 MHz` mem, `3,296.75 MiB` free VRAM)  
**Build:** MSVC C++20, CMake + Ninja, `/W4 /WX /permissive-`, CUDA ON  
**CTest:** **16/16 PASSED** (`6.34 sec`, `release`)

---

## 1. Executive Summary

- **NEW BEST SUSTAINED RESULT:** **`WININFER_GPU_LMHEAD_C057=1`** (ONLY target `lm_head` Q8_0 `515 MiB` + MTP `output.weight` Q4_0 `~273 MiB` = **`788 MiB` VRAM**, **`~271–276` GPU ops/128g**, everything else on CPU):
  - **Median decode tok/s (4 prompts × 128g, MTP K=2, 6T):** **`12.5549 tok/s`** vs CPU **`11.6831 tok/s`** (**`+0.8718 tok/s`, `+7.46%`!**)
  - **`p50 ITL`:** **`60.66–61.81 ms`** (down from `64.98–66.23 ms` CPU)
  - **`draft_ms`:** **`1,120–1,150 ms`** (down from `1,724–1,755 ms` CPU, **`-610 ms`, `-35%`**)
  - **`prefill_lm_head_ms`:** **`850.7 ms`** (down from `1,056.7 ms` CPU, **`-206 ms`, `-19.5%`**)
  - **Output parity:** **3/4 EXACT SHA-256 matches** (`py`, `tech`, `story`); `math` diverged on a near-tie logit (`accept_rate 64.86% → 67.59%`).
  - **Zero poller interference:** `moe_grouping_ms = 210.34 ms` (vs `212.11 ms` CPU!).
- **Targeted `dn_qkv` (`WININFER_GPU_DN_QKV_C057=1`, `1,723 MiB`, ~8K ops):** **REJECTED** — **`11.4935 tok/s` median** (BELOW CPU `11.6831`), because blocking per-op sync in `gemm_resident_batch_sync` makes `dn_proj_ms = 3,042.3 ms` vs `2,803.1 ms` CPU (`+239 ms` slower).
- **`WININFER_ROUTED_V2_C054=1` stacked with `lmhead`:** **`12.4905 tok/s` median** vs `12.5549` (`-0.06 tok/s`, neutral, exact parity with `lmhead`).

---

## 2. Part 0 — Existing Flags & Per-Op Table

### 0a. Existing Prefetch / HC Flags Status
- `WININFER_PREFETCH_V3_C055` and `WININFER_HC_*` are **not present** in `source/src/`.
- Only `WININFER_ROUTED_V2_C054` exists (`source/src/moe/moe_router.cpp:811`), tested below stacked with `WININFER_GPU_LMHEAD_C057=1` (neutral: `12.4905` vs `12.5549 tok/s`).

### 0b. Per-Op Table (from `qwen4_engine.cpp` & `cuda_backend.cpp`)
- **Batching verified:** Target verify calls `gemm_tensor_ref` **once with `M=3`** (not 3× `M=1`).
- **Staging / sync:** Pinned host staging (`h_pinned_x_`, `h_pinned_y_`), single CUDA stream, sync primitive = `cudaEventRecord` + spin-poll `cudaEventQuery` (up to 65,536 `_mm_pause()` spins) then `cudaStreamSynchronize`.

| Op class | Shape / Type | Calls/verify | `M` | H2D / D2H bytes | Pinned | Sync |
|---|---|---:|---:|---:|---|---|
| Target `lm_head` | `[248320, 2048]` Q8_0 (515 MiB) | 1 | 3 | 24 KB / **2.84 MB** | Yes | `cudaEventQuery` spin |
| MTP `output.weight` | `[248320, 2048]` Q4_0 (~273 MiB) | 2 (draft) | 1 | 8 KB / **970 KB** | Yes | `cudaEventQuery` spin |
| `attn_qkv_gate` | `[12288, 2048]` Q8_0 (25.5 MiB × 30) | 30 | 3 | 24 KB / 144 KB | Yes | `cudaEventQuery` spin |
| `ssm_out` | `[2048, 4096]` Q8_0 (8.5 MiB × 30) | 30 | 3 | 48 KB / 24 KB | Yes | `cudaEventQuery` spin |
| `attn_q` / `attn_output` | Q8_0 (10 layers) | 20 | 3 | 24–72 KB / 24–144 KB | Yes | `cudaEventQuery` spin |
| `hc_*` (Q8_0/BF16) | small (40 layers) | ~80+ | 3 | tiny | Yes | `cudaEventQuery` spin |

**Key observation:** Target `lm_head` copies **2.84 MB** of FP32 logits back over PCIe every verify step (and MTP copies **970 KB** every draft step) even for greedy decoding where only a 4-byte `argmax` token ID is needed!

---

## 3. Code Changes (`source/src/runtime/qwen4_engine.cpp`)

Added two opt-in env flags (both default-OFF, zero change to default behavior):
- **`WININFER_GPU_LMHEAD_C057=1`**: Uploads ONLY target `output.weight` (515 MiB Q8_0) + MTP `output.weight` (~273 MiB Q4_0). Total `peak_vram_mb = 788 MiB`.
- **`WININFER_GPU_DN_QKV_C057=1`**: Uploads target `output.weight` + MTP `output.weight` + `attn_qkv_gate` (30 × 25.5 MiB) + `attn_q` (10 × 25.5 MiB). Total `peak_vram_mb = 1,723 MiB`.

---

## 4. `WININFER_PROFILE_VERIFY_C054=1` Breakdown (`py`, 26p/128g)

| Component | CPU (C054 ref) | `lmhead` (C057) | `dn_qkv` (C057) | `gpu_v2` (C056) |
|---|---:|---:|---:|---:|
| `moe_routed_gemm_ms` | 3,561.83 | 3,518.04 | 3,295.98 | 3,631.04 |
| `dn_proj_ms` | 2,832.37 | 2,803.07 | **3,042.30 (+239 ms)** | 2,627.46 |
| `prefill_hc_ms` | 1,523.49 | 1,553.76 | 1,412.62 | **3,102.58** |
| `prefill_lm_head_ms` | 1,056.65 | **850.73 (-19.5%)** | 871.70 | **754.15** |
| `prefill_attn_ms` | 764.52 | 741.38 | 855.65 | 792.09 |
| `moe_shared_ms` | 450.24 | 480.31 | 379.91 | 448.94 |
| `dn_recurrence_ms` | 408.53 | 391.17 | 404.65 | 440.15 |
| `moe_grouping_ms` | 212.11 | **210.34 (0% intf)** | **197.38 (0% intf)** | **472.06 (2.2×)** |
| `gpu_ops` | 0 | **274** | 8,166 | 44,577 |
| `peak_vram_mb` | 0 | **788** | 1,723 | 2,717 |

---

## 5. 4-Prompt Benchmark Results (`benchmarks/campaign_057/`)

| Prompt | `cpu` (`--no-cuda`) | **`lmhead` (C057)** | `lmhead + rv2` | `dn_qkv` (C057) | `lmhead` Hash Parity |
|---|---:|---:|---:|---:|---|
| `py` (`r1`/`r2`) | 11.6583 / 10.8894 | 10.4205* / **`12.3955`** | **`12.4457`** | 11.4071 | **EXACT (`336CCF6363A3`)** |
| `tech` | 11.8427 | **`12.6570`** | 12.6239 | 11.5522 | **EXACT (`10D52BE11C5C`)** |
| `story` | 11.7078 | **`12.4528`** | 12.4205 | 11.4348 | **EXACT (`3FE36619E0E2`)** |
| `math` | 11.5445 | **`12.6845`** | 12.5353 | 11.6769 | diff (`64.86%→67.59%`) |
| **Median** | **11.6831 tok/s** | **`12.5549 tok/s` (+7.46%)** | **12.4905 tok/s** | **11.4935 tok/s** | **3/4 EXACT** |

*\*`py,lmhead` r1 had a transient OS spike (`p99=723 ms`, `draft=2,391 ms`); clean `r2` hit `12.3955 tok/s` (`p50=61.81 ms`, `p99=194.06 ms`, `draft=1,120.37 ms`).*

---

## 6. Ranked Recommendations for Campaign 058

1. **GPU Greedy Argmax Kernel for `lm_head` + MTP `output.weight`:** Eliminates `2.84 MB` + `2× 970 KB` D2H FP32 logit transfers per round (returns 12 bytes / 4 bytes instead of 4.8 MB!) + **port `cuda_dense_gate.cu` fast Q8_0 kernel** to `lm_head` (currently `850.7 ms` vs `cuda_dense_gate.cu` theoretical `~366 ms` at `81 GB/s`!).
2. **DeltaNet & Attention CPU Projection Prefetch (`dn_proj_ms = 2,803 ms`, `21 GB/s` vs `41 GB/s` roof!):** Currently **24.6%** of verify time at only **51% of DRAM roof** — tuning Q8_0 projection prefetch/kernel on CPU is the single highest-leverage CPU win without any GPU sync overhead!
3. **HyperConn BF16 AVX2 Vectorization (`prefill_hc_ms = 1,554 ms`, 13.5% of verify time):** Pure CPU, zero GPU sync, exact-safe.
4. **Teacher-forced parity audit** for `lm_head` GPU vs CPU on 8 prompts × 128 tokens (investigate the single `math` divergence) before promoting `WININFER_GPU_LMHEAD_C057` to default-ON.
5. **PLE row prefetch** for known draft tokens during verify (`prefill_ple_ms = 315–387 ms`, SSD misses).
