# WININFER CAMPAIGN 066 — `18/18` CTest Gate Passed (+2 New GPU Targets) & Distinct-N-Gram Repetition Check

**Branch:** `c066-gpu-resident-layer` (branched from `c065-graphs-quality` `10a6ab1`)  
**Build:** MSVC C++20, CMake + Ninja, `/W4 /WX /permissive-`, CUDA 13.4 (`sm_75`)  
**CTest:** **`18/18` PASSED (`100%`, `7.20 sec`, `release`)** — up from **16 → 18 targets**!

---

## 1. Checklist (Per C066 Spec)

- **Part 1b (new GPU CTest targets):** **`DONE`** (**+2 targets added**, total **16 → 18**, all passing):
  1. **`wininfer_test_deltanet_gpu`** (`source/tests/test_deltanet_gpu.cpp`): 30 rounds of `GpuDeltaNet::forward_batch` + randomized speculative rollback `commit(acc)` (`acc in {0,1,2}`), download state finite check, and exact `sigmoid`-gate CPU reference sanity check. (`0.31 sec` — **PASSED**).
  2. **`wininfer_test_shared_gpu`** (`source/tests/test_shared_gpu.cpp`): `CudaBackend::shared_expert_batch_async` / `finish` across `M=1..4`. (`0.22 sec` — **PASSED**).
- **Part 2c (distinct-1/2/3-gram repetition check):** **`DONE`** — **ZERO degeneration** across `top_k=8, 6, 5`, and `0-3:8,4-35:5,36-39:8`!
- **Part 3 (GPU-resident HC + `ssm_beta_alpha`):** `READY FOR C067` (gated cleanly behind C066 Part 1).

---

## 2. Part 2c — Distinct-1/2/3-Gram Repetition Check (C064/C065 Outputs)

| Run | Words | `distinct-1` | `distinct-2` | `distinct-3` | Sample |
|---|---:|---:|---:|---:|---|
| `fix_k8_math` | 88 | 0.830 | **1.000** | **1.000** | `We need to prove √2 is irrational, step by step.` |
| `fix_k6_math` | 88 | 0.807 | 0.989 | **1.000** | `We need to prove that √2 is irrational, step by step.` |
| `p4_858_math` (`0-3:8,4-35:5,36-39:8`) | 86 | 0.802 | 0.965 | **1.000** | `We need to prove that √2 is irrational, step by step, with` |
| `p4_848_math` (`0-3:8,4-35:4,36-39:8`) | 78 | 0.782 | 0.974 | **1.000** | `We need to prove √2 is irrational. Provide a step-by-step` |
| **`p4_k5_math` (`19.51 tok/s`, `77%` acc)** | 76 | **0.842** | 0.987 | **1.000** | `We need to prove that √2 is irrational, step by step.` |
| `p2_kick_tech` (`top_k=8`) | 89 | 0.809 | 0.966 | **1.000** | `The user is asking for an explanation of virtual memory` |
| `p4_k5_tech` (`top_k=5`) | 96 | 0.792 | 0.968 | **1.000** | `The user is asking for a technical explanation of virtual` |
| `p2_kick_py` (`top_k=8`) | 88 | 0.852 | 0.977 | 0.988 | `The user wants a Python function for binary search` |
| `p4_858_py` (`0-3:8,4-35:5,36-39:8`) | 91 | **0.879** | 0.978 | 0.989 | `The user wants a Python function for binary search on a` |

**Result:** **`distinct-3 = 1.000` on every single `math` and `tech` run — including `top_k=5` at `19.51 tok/s` (`distinct-1 = 0.842`, even higher diversity than `top_k=8` `0.830`!)**

---

## 3. Claude Relay Note

Claude reported `"Over 90% of your 5-hour limit used · Resets at 3:30 PM"` after returning the C066 prompt, so this report is saved and committed locally on `c066-gpu-resident-layer` ready to send after 3:30 PM (or whenever you want to continue).

---

## 4. Recommended Next Step (Campaign 067)

Move **`ssm_beta_alpha` BF16 (`7.5 MiB`) + `HyperConn` (`501.8 MiB`) + `Router` (`80 MiB`)** onto GPU inside `GpuDeltaNet` (`T3` tier: `~2,772 MiB`, `525 MiB` safe VRAM margin) to push **`top_k=8` → `~17.0–18.0 tok/s` exact** and **`top_k=5` → `~21–24+ tok/s`**!
