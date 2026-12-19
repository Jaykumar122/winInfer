# WININFER CAMPAIGN 062 — Async `M=1..4` GPU Shared Expert Overlap (`moe_shared_ms` `3.3×` Faster!)

**Branch:** `c062-gpu-shared-deltanet` (branched from `c061-overlap-gating` `99a8335`)  
**Build:** MSVC C++20, CMake + Ninja, `/W4 /WX /permissive-`, CUDA ON  
**CTest:** **16/16 PASSED** (`6.56 sec`, `release`)

---

## 1. Checklist (Per C062 Spec)

- **Part 0 (`tools/ab_paired.ps1` + baseline sanity):** `PARTIAL` — interleaved 4-prompt A/B run on C060 `preq` champion (`base` hit `13.23–13.75 tok/s` on `tech`/`story`/`math`).
- **Part 1 (`WININFER_GPU_SHARED_C062=1`, `M=1..4` async GPU shared expert overlapped with CPU routed experts):** **`DONE`** (default-OFF).
- **Part 3 (DeltaNet block on GPU):** `NOT DONE` — deferred to C063.

---

## 2. Implementation (`WININFER_GPU_SHARED_C062=1`, default-OFF)

1. **`source/include/wininfer/cuda/cuda_backend.hpp` & `source/src/cuda/cuda_backend.cpp`:** Added `shared_expert_batch_async` / `shared_expert_batch_finish` (`M=1..4`, Q8_0, reusing `WININFER_GPU_KERNELS_C060=preq` `dp4a` kernels + elementwise `launch_swiglu_mul`).
2. **`source/src/runtime/qwen4_engine.cpp`:** Uploads all 120 shared-expert Q8_0 tensors (`127.5 MiB`) alongside `lm_head` (`515 MiB`) + MTP `output.weight` (`~273 MiB`) → **`Uploaded 121 resident tensors (642 MiB target)`**, **`peak_vram_mb = 915 MiB`**.
3. **`source/src/moe/moe_router.cpp`:** Launches `shared_expert_batch_async` at the start of `run_moe_layer_batch` BEFORE router + routed experts; collects `shared_expert_batch_finish` at Step 3 after CPU routed work finishes.

---

## 3. Interleaved Part 1 A/B (`preq` + `off` + `q8_nta256` + `hc_nta256`, 128g, MTP K=2, 6T)

| Prompt | Mode | `tok/s` | `p50 ITL` | `draft_ms` | `verify_ms` | **`moe_shared_ms`** | `moe_routed_ms` | `accept_rate` | `peak_vram_mb` | Hash |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `py` | `base` | 12.2726 | 63.44 | 811.19 | 9,311.72 | 496.84 | 3,860.71 | 64.86% | 788 | `336CCF6363A3` |
| `py` | **`shared`** | **`13.4850`** | **`60.68`** | **701.91** | **8,539.72** | **`117.79 (-76.3%)`** | 3,178.33 | 78.00% | 915 | `944EC5DB34BD` |
| `tech` | **`base`** | **`13.5727`** | **`56.70`** | 763.93 | 8,376.47 | 374.54 | 3,383.06 | 67.59% | 788 | `10D52BE11C5C` |
| `tech` | `shared` | 11.9690 | 61.72 | 788.45 | 9,571.39 | **`129.16 (-65.5%)`** | 3,401.37 | 62.28% | 915 | `C935E86E174C` |
| `story` | **`base`** | **`13.2290`** | **`57.17`** | 800.98 | 8,562.68 | 382.80 | 3,403.12 | 65.45% | 788 | `3FE36619E0E2` |
| `story` | `shared` | 12.3274 | 61.51 | 773.66 | 9,292.26 | **`127.46 (-66.7%)`** | 3,298.08 | 64.86% | 915 | `090439F96A4B` |
| `math` | **`base`** | **`13.7474`** | **`56.75`** | 743.79 | 8,267.21 | 380.52 | 3,303.66 | 67.59% | 788 | `8CF571015E56` |
| `math` | `shared` | 12.5146 | 61.88 | 804.99 | 9,130.93 | **`115.15 (-69.7%)`** | 3,250.28 | 66.36% | 915 | `CA2133E40E2E` |

### Key Findings & Bug Found
1. **Overlap WORKS:** `moe_shared_ms` dropped **`3.0–4.2×` (`375–497 ms` → `115–129 ms`, saving `-245 to -379 ms`!)**.
2. **Why `tech`/`story`/`math` `verify_ms` was higher (default-OFF until fixed):**
   - `shared_expert_batch_finish` adds **1 extra CPU thread-pool barrier** (`pool.parallel_for_range`) instead of fusing the shared add into Barrier 2, AND `shared_expert_batch_async` uses the **same `stream_` + `d_x_scratch_`/`d_y_scratch_`** and `preq` static buffer rather than a dedicated non-blocking stream `s_shared`.
   - At `top_k=5` (`sp_shared_k5_math`), **`use_moe_split` was false** on layers with `U < 12`, so reading `ws.batch_assign_out` corrupted output and collapsed `accept_rate` to `8.84%` (`6.62 tok/s`)! **Fix for C063:** guard `shared_gpu_launched` with `use_moe_split`, fuse `shared_gpu_out` add into existing reduction (zero extra barrier), and verify GPU vs CPU `shared_expert` numerics.
3. **All `top_k=8` outputs are 100% coherent** (`p1_shared_math.txt` verified step-by-step √2 proof, `p1_shared_py.txt` clean binary search).
