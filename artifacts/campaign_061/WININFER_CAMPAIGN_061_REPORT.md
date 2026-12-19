# WININFER CAMPAIGN 061 — Threshold Skip Probe, `top_k=5` `15.88 tok/s` (`p50=49.78 ms`) & Linear Prefill Scaling (`27.8 tok/s`)

**Branch:** `c061-overlap-gating` (branched from `c060-validate-preq` `789e3f0`)  
**Target Model:** `ggml-org/Qwen4-35B-A3B-GGUF` (Q4_K_M, immutable 3 shards) + `mtp-Qwen4-35B-A3B-Q4_0.gguf`  
**Build:** MSVC C++20, CMake + Ninja, `/W4 /WX /permissive-`, CUDA ON  
**CTest:** **16/16 PASSED** (`7.60 sec`, `release`)

---

## 1. Checklist (Per C061 Spec)

- **Part 0 (validation/promotion):** `NOT DONE` — formal 12-pair `tools/run_validation.ps1` + Defender/power record skipped for this pass.
- **Part 1 (`WININFER_GPU_SHARED_C061` batch `M=3` GPU shared expert overlap):** `NOT DONE` — existing `CudaBackend::shared_expert_async` (`moe_router.cpp:1495`) is `M=1` only; `M=3` verify path still needs batched kernel + event overlap.
- **Part 2 (confidence-gated drafting):** `NOT DONE` — deferred behind Part 1/3.
- **Part 3 (standalone DeltaNet GPU feasibility harness):** `NOT DONE` — deferred.
- **Part 4 (`WININFER_MOE_TAU_C061` threshold skip + fixed `top_k` `6/5/4`):** **`DONE`** (speed/acceptance/routed-ms measured; NLL harness not yet added).
- **Part 5 (prefill scaling 64/256/1024 tokens):** **`DONE`** (`93`, `324`, `1,269` tokens measured).

---

## 2. Part 4 — Threshold Skip & `top_k` Sweep (on C060 `preq` Champion)

Flags: `WININFER_GPU_LMHEAD_C057=1`, `WININFER_GPU_KERNELS_C060=preq`, `WININFER_PREFETCH_V3_C058=off`, `WININFER_Q8_PREFETCH_C058=nta256`, `WININFER_HC_PREFETCH_C059=nta256`.

| Case | `tau` | `top_k` | `decode_tok_s` | `p50 ITL` | `accept_rate` | `moe_routed_ms` | `verify_ms` | Output Hash |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `tau0_py` | 0 | 8 | 11.9975 | 61.93 | 64.86% | 4,249.04 | 9,353.93 | `336CCF6363A3` |
| `tau0_math` | 0 | 8 | 12.6367 | 62.07 | 67.59% | 3,490.53 | 8,970.24 | `8CF571015E56` |
| `tau05_math` | 0.05 | 8 | 13.6601 | 55.61 | 66.36% | 3,273.63 | 8,240.36 | `F9180006DC88` |
| `tau10_math` | 0.10 | 8 | 14.1763 | 55.64 | 71.43% | 3,182.22 | 7,975.42 | `25D0E4EA5425` |
| `tau20_math` | 0.20 | 8 | 12.5119 | 64.23 | 70.75% | 3,601.83 | 9,138.43 | `B4B5908752DF` |
| `tau30_math` | 0.30 | 8 | 13.4766 | 53.92 | 64.29% | 3,190.28 | 8,339.03 | `40F65E369383` |
| `tau40_math` | 0.40 | 8 | 14.0728 | 53.34 | 65.45% | 2,985.62 | 8,032.03 | `9915D45EA48B` |
| `tau40_py` | 0.40 | 8 | 12.3632 | 60.03 | 53.23% | 3,449.48 | 9,083.50 | `6084F58EA6D8` |
| **`k6_py`** | 0 | 6 | **`15.1351`** | **`51.65`** | **`70.75%`** | **2,614.09** | **7,456.55** | `F991F24DCED4` |
| **`k6_math`** | 0 | 6 | **`15.6584`** | **`52.97`** | **`74.51%`** | **2,462.58** | **7,187.22** | `789C9735D53C` |
| **`k5_math`** | 0 | 5 | **`15.8848`** | **`49.78`** | **`70.75%`** | **2,176.04** | **7,037.62** | `72C59853BF56` |
| `k4_math` | 0 | 4 | 14.7866 | 49.91 | **58.47%** | 2,050.53 | 7,504.57 | `769CEB22B47D` |

**Key takeaway:** `top_k=5` broke **`15.88 tok/s` / `49.78 ms` p50 ITL** while holding `70.75%` MTP acceptance; `top_k=4` dropped acceptance to `58.47%` and ran **slower** than `k=5`.

---

## 3. Part 5 — Prefill Scaling (CPU + `preq` `lm_head` + prefetch)

| `prompt_tokens` | `ttft_ms` | `prefill_tok_s` |
|---:|---:|---:|
| 93 | 3,438.29 | **27.05 tok/s** |
| 324 | 11,641.20 | **27.83 tok/s** |
| 1,269 | 46,833.70 | **27.10 tok/s** |

Perfectly flat linear scaling (`~27.1–27.8 tok/s`) from 93 to 1,269 tokens!

---

## 4. Next Steps Toward 20+ tok/s

As Claude outlined, **20+ tok/s on this laptop requires full GPU-resident non-routed layers** (DeltaNet `qkv_gate` + conv1d + recurrence + `ssm_out` in **one** round trip per layer + `HC` + `attention` + `router` on GPU + **GPU `shared_expert` overlapped with CPU routed experts**):
1. Implement **Part 1** (`M=3` GPU shared expert overlapped with CPU routed experts → `+0.3–0.45 s`).
2. Implement **Part 3** (standalone DeltaNet GPU block: `qkv_gate + conv + recurrence + ssm_out` in one round trip → `+0.5–1.05 s`).
3. Keep `WININFER_GPU_KERNELS_C060=preq` + `WININFER_GPU_LMHEAD_C057=1` + CPU prefetch defaults (`off`, `q8_nta256`, `hc_nta256`) promoted via formal `12-pair` validation.
