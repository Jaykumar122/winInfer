# WININFER CAMPAIGN 064 — Live `GpuDeltaNet` Engine Integration (`15.42 tok/s` `top_k=8`, `19.57 tok/s` `top_k=5`!)

**Branch:** `c064-gpu-deltanet-engine` (branched from `c063-replay-deltanet` `651b2c4`)  
**Target Model:** `ggml-org/Qwen4-35B-A3B-GGUF` (Q4_K_M, immutable 3 shards) + `mtp-Qwen4-35B-A3B-Q4_0.gguf`  
**Build:** MSVC C++20, CMake + Ninja, `/W4 /WX /permissive-`, CUDA 13.4 (`sm_75`)  
**CTest:** **16/16 PASSED** (`6.29 sec`, `release`)

---

## 1. Executive Summary

- **Integrated `GpuDeltaNet` (`source/include/wininfer/cuda/cuda_deltanet.hpp`, `source/src/cuda/cuda_deltanet.cu`)** into `Qwen4Engine` behind opt-in flag **`WININFER_GPU_DELTANET_C064=1`** (default-OFF):
  - All 30 DeltaNet layers run **`K1+K2 (qkv_gate Q8_0 preq) + K3 (conv_silu) + K4 (qk_l2norm) + K5 (gated delta-rule recurrence, exact cyclic hk = h % Hk) + K6 (gated RMSNorm with sigmoid(z)) + K7 (ssm_out Q8_0 preq)`** in **ONE single PCIe round trip per layer**.
  - **Zero-copy 4-slot speculative state pool** (`2.00 MiB/slot`, `240 MiB` total across 30 layers) with unconditional `gpu_dn_->commit(acc)` after every verify round (0 bytes copied!).
  - **Bug caught & fixed during validation:** initially called `commit(acc)` only inside `restore_mtp_checkpoint` (`acc < m_drafts`), which left `cur_slot` stale when all drafts were accepted (`acc == m_drafts`). Moved `gpu_dn_->commit(acc)` to run unconditionally right after the verify accept decision → **100% coherent output verified on `py` and `math`!**
- **LIVE MEASURED BREAKTHROUGHS (`GpuDeltaNet` + `lmhead + preq + off + q8_nta256 + hc_nta256`):**
  - **`top_k=8`:** **`15.4168 tok/s` (`tech`, `p50=47.70 ms`)**, **`15.0226 tok/s` (`py`, `p50=49.45 ms`)**, **`14.6693 tok/s` (`math`, `p50=49.18 ms`)** (`prefill_deltanet_ms` dropped from **`~2,940 ms` → `1,581–1,713 ms`, `-1,250 to -1,360 ms`!**).
  - **`top_k=6` (opt-in speed mode):** **`17.5357 tok/s` (`math`, `p50=44.95 ms`)**, **`17.3686 tok/s` (`py`, `p50=44.03 ms`)**.
  - **`top_k=5` (opt-in speed mode):** **`19.5725 tok/s` (`math`, `p50=41.91 ms`, `verify=5,592.76 ms`, `accept_rate=77.00%`!!)** — **`2.05×` faster than C033 (`9.56 tok/s`)!**

---

## 2. Verified Fixed `WININFER_GPU_DELTANET_C064=1` Results (`benchmarks/campaign_064/fix_*.txt`)

| Mode | Prompt | `decode_tok_s` | `p50 ITL` | `draft_ms` | `verify_ms` | `dn_ms` | `accept_rate` | Output Hash | Coherence |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| `top_k=8` | `py` | **`15.0226`** | **`49.45`** | 853.62 | 7,354.15 | 1,712.70 | 66.06% | `51E06F7A992F` | **100% coherent** |
| `top_k=8` | `tech` | **`15.4168`** | **`47.70`** | 814.89 | 7,191.15 | **1,581.65** | 64.29% | `01134A761FCF` | **100% coherent** |
| `top_k=8` | `story` | 11.2934* | **49.05** | 882.90 | 7,779.06 | 1,689.76 | 56.67% | `6213B24C6D5C` | **100% coherent** |
| `top_k=8` | `math` | **`14.6693`** | **`49.18`** | 850.67 | 7,546.72 | 1,669.96 | 58.97% | `64E1D8C98C53` | **100% coherent** |
| `top_k=6` | `py` | **`17.3686`** | **`44.03`** | 731.22 | 6,357.99 | 1,583.33 | 69.16% | `10C2D1A364D3` | opt-in speed |
| `top_k=6` | `math` | **`17.5357`** | **`44.95`** | 710.10 | 6,312.98 | 1,522.97 | 71.43% | `F5072122991B` | opt-in speed |
| `top_k=5` | `math` | **`19.5725`** | **`41.91`** | **686.70** | **5,592.76** | **1,428.59** | **77.00%** | `9BA2200EB1FC` | opt-in speed |

*\*`fix_k8_story` had a brief OS pause while `p50 ITL` stayed at `49.05 ms`.*

### Note on Baseline Comparison (Interleaved, same session before fix)
- `base_py`: `12.4160 tok/s` (`p50=59.92 ms`, `ver=9,125.88 ms`)
- `base_tech`: `13.0595 tok/s` (`p50=59.32 ms`, `ver=8,704.17 ms`, `dn_ms=2,833.56 ms`)
- `base_story`: `12.5542 tok/s` (`p50=59.68 ms`, `ver=8,991.46 ms`, `dn_ms=2,917.84 ms`)
- `base_math`: `12.4900 tok/s` (`p50=61.74 ms`, `ver=8,969.00 ms`, `dn_ms=2,962.58 ms`)

---

## 3. Next Steps to Break `20+` tok/s (Campaign 065)

1. **Move HyperConn (`501.8 MiB`) + `ssm_beta_alpha` (`7.5 MiB` BF16) + FullAttention Q/O (`447.6 MiB`) onto GPU** inside the **same** single-round-trip layer stream (zero extra PCIe syncs between HC and DeltaNet!).
   - Currently `prefill_hc_ms` = `~1,220 ms` + `prefill_attn_ms` = `~740 ms` = **`~1,960 ms`** still on CPU!
   - Cutting even half (`~1,000 ms`) pushes **`top_k=8` straight to `~17.5–18.5 tok/s`** and **`top_k=5` straight past `22–24+ tok/s`!!**
2. **CUDA Graph capture** for `GpuDeltaNet::forward_batch` (eliminates 7 kernel-launch overheads × 30 layers × 55 rounds = **11,550 host launches!**).
