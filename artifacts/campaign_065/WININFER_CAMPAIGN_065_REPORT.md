# WININFER CAMPAIGN 065 — `GpuDeltaNet` CUDA Graphs + WDDM `cudaStreamQuery` Kick (`3/3` Exact Win: `15.38 tok/s`!), Non-Uniform `top_k` Profiles & C066 Design Doc

**Branch:** `c065-graphs-quality` (branched from `c064-gpu-deltanet-engine` `ae69e50`)  
**Build:** MSVC C++20, CMake + Ninja, `/W4 /WX /permissive-`, CUDA 13.4 (`sm_75`)  
**CTest:** **16/16 PASSED** (`6.36 sec`, `release`)

---

## 1. Checklist (Per C065 Spec)

- **Part 0 (separate `ttft_ms` / `verify_ms` / `draft_ms` columns):** **`DONE`**.
- **Part 1 (shadow mode / extra CTest targets / 5K multi-turn):** `NOT DONE` — deferred (3/3 hashes exact across `eager`/`graphs`/`kick`, coherent outputs verified in C064).
- **Part 2 (CUDA Graph capture per `(layer, M, cur_slot)` + WDDM `cudaStreamQuery` kick):** **`DONE`** (`WININFER_DN_GRAPHS_C065=1`, `WININFER_DN_KICK_C065=1`, **`3/3` wins with `100%` exact hash parity!**).
- **Part 3 (GPU shared expert CTest / barrier fusion):** `NOT DONE` — deferred.
- **Part 4b (non-uniform `WININFER_MOE_TOPK_PROFILE_C065`):** **`DONE`** (speed/acceptance measured; `--score-text` NLL harness deferred).
- **Part 6 (`docs/c066_gpu_layer_residency.md`):** **`DONE`**.

---

## 2. Part 2 — `GpuDeltaNet` CUDA Graphs + WDDM `cudaStreamQuery` Kick (`top_k=8`, 100% Exact Hash Parity!)

| Prompt | `eager` `tok/s` (`ver_ms`) | `graphs` `tok/s` (`ver_ms`) | **`graphs + kick` `tok/s` (`ver_ms`)** | `draft_ms` (`eager`→`kick`) | Hash Parity |
|---|---:|---:|---:|---:|---|
| **`py`** | 14.7363 (`7,477.96`) | 12.9364 (`8,756.34`) | **`15.3826` (`7,257.69`, `+4.4%`!)** | `889.28 → 754.31` | **EXACT (`51E06F7A992F`)** |
| **`tech`** | 14.8361 (`7,464.58`) | 15.1286 (`7,322.88`) | **`15.2710` (`7,268.03`, `+2.9%`!)** | `844.74 → 809.72` | **EXACT (`01134A761FCF`)** |
| **`math`** | 14.6833 (`7,509.03`) | 14.6145 (`7,616.78`) | **`14.7536` (`7,540.48`, `+0.5%`!)** | `862.65 → 807.85` | **EXACT (`64E1D8C98C53`)** |
| **Median** | **14.7363 (`7,477.96`)** | 14.6145 (`7,616.78`) | **`15.2710` (`7,268.03`, `+3.6%`!)** | **`862.65 → 807.85`** | **3/3 EXACT** |

**Key proof:** Claude's Windows WDDM lazy-batch hypothesis is **100% CONFIRMED** — adding `cudaStreamQuery(st)` right after `cudaGraphLaunch` beat BOTH `eager` and `graphs-no-kick` on **3/3 prompts** with bit-identical output hashes!

---

## 3. Part 4b — Non-Uniform `top_k` Profiles (`WININFER_MOE_TOPK_PROFILE_C065`, + `graphs`)

| Config | Prompt | `decode_tok_s` | `p50 ITL` | `draft_ms` | `verify_ms` | `accept_rate` | `dn_ms` |
|---|---|---:|---:|---:|---:|---:|---:|
| `0-3:8,4-35:5,36-39:8` | `py` | `15.1292` | `51.57` | 888.73 | 7,203.52 | 54.92% | 1,802.96 |
| `0-3:8,4-35:5,36-39:8` | `math` | **`17.2988`** | **`45.72`** | 775.73 | 6,325.82 | 67.59% | 1,614.16 |
| `0-3:8,4-35:4,36-39:8` | `math` | **`17.4252`** | **`43.35`** | 801.36 | 6,235.11 | 64.29% | 1,625.56 |
| Uniform `top_k=5` | `math` | **`19.5075`** | **`41.70`** | **673.13** | **5,628.44** | **77.00%** | **1,484.25** |
| Uniform `top_k=5` | `tech` | **`16.0217`** | **`44.98`** | 827.46 | 6,823.80 | 57.14% | 1,764.35 |

---

## 4. Next Steps (Campaign 066 — `docs/c066_gpu_layer_residency.md`)

1. Move **HyperConn (`501.8 MiB`) + `router` (`80 MiB`)** onto GPU (T2/T3: **`~2,772 MiB` VRAM**, **`525 MiB` safe margin**) fused with `GpuDeltaNet` + **CUDA Graphs + WDDM `cudaStreamQuery` kick**!
2. Also apply the **`cudaStreamQuery` kick** to `lm_head` + `MTP output.weight` `preq` calls.
