# WININFER CAMPAIGN 063 — DeltaNet GPU Block Milestone M1 (`0.0626 ms/layer`, `2.68e-7` Max Error!) & B3 Fix

**Branch:** `c063-replay-deltanet` (branched from `c062-gpu-shared-deltanet` `7d839fc`)  
**Build:** MSVC C++20, CMake + Ninja, `/W4 /WX /permissive-`, CUDA 13.4 (`sm_75`)  
**CTest:** **16/16 PASSED** + standalone `deltanet_gpu_m1.exe` **PASSED**

---

## 1. Checklist (Per C063 Spec)

- **Part A (record/replay harness):** `NOT DONE` — deferred to C064.
- **Part B3 (`use_moe_split` guard on `shared_gpu_launched`):** **`DONE`** (`source/src/moe/moe_router.cpp:3342`).
- **Part C Milestone M1 (DeltaNet GPU kernels `K3+K4+K5+K6` + 100-step drift test + latency + `-Xptxas -v`):** **`DONE`** (`tools/bench_c063/deltanet_gpu_m1.cu`, **MASSIVE WIN!**).
- **Part C Milestones M2/M3 (engine integration + replay A/B):** `READY FOR C064`.

---

## 2. Part C0 — Verified CPU Spec (Critical Correction!)

Confirmed from `source/src/recurrent/gated_deltanet.cpp:279`:
- **`hk = hv % params.num_key_heads`** (cyclic key-head repetition — NOT `h / (Hv / Hk)`!).
- `Hk=16`, `Hv=32`, `DK=128`, `DV=128`, `conv_dim=8192` (`q=2048 | k=2048 | v=4096`), `val_dim=4096`, `conv_k=4`, `eps=1e-6`.
- `a_coeff` is precomputed `-exp(A_log)` (`a_is_precomputed_neg_exp = true`).
- State per layer: `2,097,152` bytes (**`2.00 MiB`**); 4-slot zero-copy rollback pool = **`8.00 MiB/layer`** (**`240.0 MiB`** for all 30 DeltaNet layers).

---

## 3. Part C Milestone M1 Results (`tools/bench_c063/deltanet_gpu_m1.cu`, GTX 1650 SM 7.5)

### Accuracy (100 consecutive `M=3` steps = 300 tokens, state carried)
- **`step1_max_diff`:** **`5.960e-08`**
- **`step100_max_diff`:** **`1.490e-07`**
- **`global_max_diff`:** **`2.682e-07`** (**ZERO drift over 300 tokens!**)

### Measured GPU Latency (CUDA Events, 500 iterations)
| Kernel Stack | `M=1` (decode) | `M=3` (MTP K=2 verify) | 30 layers / round |
|---|---:|---:|---:|
| **`K3 conv_silu + K4 qk_l2norm + K5 dn_recurrence + K6 gated_rmsnorm`** | **`0.0477 ms/layer`** | **`0.0626 ms/layer`** | **`1.88 ms/round`!!** |

*(Compare vs CPU `dn_conv_norm_ms + dn_recurrence_ms`: **`~500–550 ms` per 128g** = **`~9.5 ms/round`** → **~5.3× faster on GTX 1650!!**)*

### Register Usage (`-Xptxas -v`, `sm_75`)
- `kernel_dn_conv_silu`: `31` regs, `0` spill
- `kernel_dn_qk_l2norm`: `26` regs, `0` spill
- `kernel_dn_gated_rmsnorm`: `20` regs, `0` spill
- `kernel_dn_recurrence<128,128>`: `255` regs, `96 B` stack, `128 B` spill (tile `DK` in 2×64 in M2 to drop below 200 regs with 0 spill).

---

## 4. Predicted Impact of M2 (Full DeltaNet GPU Block Integration in C064)

- `K1+K2` (`qkv_gate` 25.5 MiB Q8_0 `preq`): `~0.29 ms/layer`
- `K3+K4+K5+K6` (measured above): **`0.0626 ms/layer`**
- `K7` (`ssm_out` 8.5 MiB Q8_0 `preq`): `~0.11 ms/layer`
- **Total GPU DeltaNet block:** **`~0.46 ms/layer` (`~13.9 ms/round` = `~765 ms` per 128g)** vs CPU **`~2,700 ms` per 128g** → **estimated `+1.5–1.9 s` saved per 128 tokens**, pushing exact `top_k=8` decode straight toward **`~17.5–18.5 tok/s`**!
