# WININFER CAMPAIGN 040 — FINAL REPORT
## Routed-MoE Scheduling Audit, Snake LPT Negative-Result Rejection & Production Retention

- **Repository:** `D:\WinInfer\` (`master`)
- **Baseline Commit (Campaign 039 final HEAD):** `b3cab13b36be5a2cbfaba8e32f5569a96396d80e`
- **Baseline Parent (Campaign 038):** `422e6f2cf63ce6d3d7efa390186eb710efa72181`
- **Target Model:** `ggml-org/Qwen4-35B-A3B-GGUF` (Q4_K_M, immutable 3-shard) + `mtp-Qwen4-35B-A3B-Q4_0.gguf`
- **Hardware:** Lenovo Legion 5 — AMD Ryzen 5 4600H (6C/12T Zen 2, AVX2/FMA/F16C), 32 GB DDR4-3200 dual-channel, GTX 1650 Laptop 4 GB GDDR6, 2 TB NVMe SSD, Windows 11 x64
- **Build:** MSVC 14.51, C++20, CMake + Ninja, `/W4 /WX /permissive-`

---

## 1. Executive Summary & Audit Findings

1. **Kernel & Reuse Audit (Agents B–E):**
   - Confirmed `kGGMLTypeF32` (`router gate_inp`) calls single-pass `dot_f32_m_tokens_avx2` (no 2× read bug), while `kGGMLTypeBF16` (`ssm_beta_alpha`, 256 KB/layer) still uses `t0 += 2` in `vec_dot_bf16_4rows_m_tokens_reg_avx2`.
   - Confirmed `tl_out` (`24 KB`), `gate_buf` (`2 KB`), `up_buf` (`2 KB`), and `act_q8k` (`584 B`) all fit in L1D, and `dot_q4k_q8k_4rows_avx2_opt` / `dot_q4k_q8k_2rows_m_tokens_avx2_opt<M>` already reuse unpacked `y[b]` across rows.
2. **Snake / Reverse-Tail LPT Scheduling Experiment (`WININFER_ENABLE_SNAKE_LPT=1`) & Honest Negative Result:**
   - Implemented deterministic snake / reverse-tail LPT partitioning to avoid assigning both `idx=0` and tail `U % 6` experts to `tid=0`.
   - **10-Pair Unified-Binary A/B (`Snake` vs `Round-Robin`):** Even though `Snake` was 100% deterministic across all 10 runs, changing which `tid` accumulates each expert altered the non-associative `f32` summation order across 40 MoE layers, flipping a near-tie greedy token on Python and dropping MTP acceptance from **90.91% (11 steps)** to **83.33% (12 steps)**.
   - **`Round-Robin LPT` won 8 of 10 pairs** (10-trial median **`11.9597 tok/s`** vs Snake `11.2347 tok/s`, median paired diff `S − R = -0.7794 tok/s`).
   - **Action taken:** Reverted `Snake LPT` to **opt-in (`WININFER_ENABLE_SNAKE_LPT=1`)** and retained **Campaign 038's `Round-Robin LPT` as the default-on production path**.

---

## 2. Unified-Binary 10-Pair Randomized A/B (`Release`, `--no-cuda --threads 6`)

| Pair (Order) | `Snake LPT` `tok/s` | `Round-Robin` `tok/s` | Diff (`S − R`) | Winner |
|---|---:|---:|---:|---|
| P1 (`SR`) | 10.9628 | **11.5250** | −0.5622 | **R** |
| P2 (`RS`) | 10.8810 | **12.0319** | −1.1509 | **R** |
| P3 (`RS`) | 10.9791 | **11.8940** | −0.9149 | **R** |
| P4 (`SR`) | **11.4155** | 10.9744 | +0.4411 | S |
| P5 (`SR`) | 11.2667 | **11.7863** | −0.5196 | **R** |
| P6 (`RS`) | 11.2830 | **12.2981** | −1.0151 | **R** |
| P7 (`SR`) | 11.1697 | **12.2034** | −1.0337 | **R** |
| P8 (`RS`) | **11.3170** | 10.6329 | +0.6841 | S |
| P9 (`RS`) | 11.2026 | **12.2528** | −1.0502 | **R** |
| P10 (`SR`) | 11.3708 | **12.0535** | −0.6827 | **R** |
| **Median** | **11.2347** | **11.9597** | **−0.7794** | **R: 8/10** |

---

## 3. Thread Scaling, Multi-Prompt & CTest Matrix

- **Thread Sweep (`Round-Robin` C038 Default, `--no-cuda`):** `T=4: 8.373 tok/s`, **`T=6: 12.0793 tok/s` (`90.91%` accept, `median_itl=77.06 ms`, `p95_itl=88.88 ms`)**, `T=8: 10.714 tok/s`, `T=12: 8.291 tok/s`.
- **Multi-Prompt (`Snake` run):** Long OS-scheduling `11.0469 tok/s` (`76.32%` accept), Geography `10.308 tok/s` (`83.33%`), Ordinary Python `8.269 tok/s`, Arithmetic `5.880 tok/s` (`54.55%`, `"4"`).
- **CTest Matrix (`ctest -j 4`):** **80 / 80 PASS (0 failures, 0 segfaults)** — Release `16/16` (`2.45 s`), Debug `16/16 × 2` (`19.97 / 19.77 s`), Profile CPU-only `16/16 × 2` (`2.37 / 2.27 s`), plus `wininfer_test_expert_cache.exe` passing with `WININFER_ENABLE_SNAKE_LPT=1`.

---

## 4. Production Decision & Integrity

- **Production command retained:** `--mtp <sidecar> --mtp-drafts 2 --no-cuda --threads 6` (`0 MB` VRAM).
- **Production defaults retained:** Campaign 038 routed-MoE kernels + `Round-Robin LPT` + Campaign 037 single-pass `Q8_0` (`WININFER_ENABLE_SNAKE_LPT=1`, `WININFER_ENABLE_C039_OPT=1`, `WININFER_DISABLE_FUSED_SHARED=1`, `WININFER_DISABLE_SINGLEPASS_Q8_0=1`, `WININFER_DISABLE_MOE_KERNEL_OPT=1` all preserved).
- **Protected DFlash2 SHA-256 unchanged:** `a03cca1d7211e663fd032689fe8c128c7d7e8cb47f19632747875fa75cee0cac`.
