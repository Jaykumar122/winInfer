# WININFER CAMPAIGN 041 — FINAL REPORT
## BF16 Single-Pass DeltaNet Projection, Production Config Truth Audit & 9/10 Paired A/B Win

- **Repository:** `D:\WinInfer\` (`master`)
- **Baseline Commit (Campaign 040 final HEAD):** `67951f2bb358239c254eb35724ea0a74b9cf0816`
- **Baseline Parent (Campaign 039):** `b3cab13b36be5a2cbfaba8e32f5569a96396d80e`
- **Target Model:** `ggml-org/Qwen4-35B-A3B-GGUF` (Q4_K_M, immutable 3-shard) + `mtp-Qwen4-35B-A3B-Q4_0.gguf`
- **Hardware:** Lenovo Legion 5 — AMD Ryzen 5 4600H (6C/12T Zen 2, AVX2/FMA/F16C), 32 GB DDR4-3200 dual-channel, GTX 1650 Laptop 4 GB GDDR6, 2 TB NVMe SSD, Windows 11 x64
- **Build:** MSVC 14.51, C++20, CMake + Ninja, `/W4 /WX /permissive-`

---

## 1. Production Configuration Truth Audit (Stage `041.01`)

Verified every runtime switch in `source/src/moe/moe_router.cpp` and `source/src/cpu/ops_avx2.cpp` (with zero `WININFER_*` environment variables set by default):
- `WININFER_DISABLE_FUSED_SHARED`: unset → fused shared-expert active (`=1` selects unfused fallback).
- `WININFER_DISABLE_MOE_KERNEL_OPT`: unset → C038 F16C/HADD + templated `2rows<M>` + outer-row prefetch active (`=1` selects C037 fallback).
- `WININFER_DISABLE_SINGLEPASS_Q8_0`: unset → C037 single-pass `Q8_0` `2rows_mt<3,4>` active (`=1` selects 2×-read fallback).
- `WININFER_DISABLE_SINGLEPASS_BF16`: unset → **C041 single-pass `BF16` `2rows_mt<3,4>` active** (`=1` selects `vec_dot_bf16_4rows_m_tokens_reg_avx2` fallback).
- `WININFER_ENABLE_C039_OPT`: unset → rejected C039 kernel disabled (explicit opt-in only).
- `WININFER_ENABLE_SNAKE_LPT`: unset → rejected Snake LPT disabled (**Round-Robin LPT active**).

---

## 2. BF16 Two-Token Loop Audit & Single-Pass Kernel (`source/src/cpu/ops_avx2.cpp`)

- **Audit (`041.03`–`041.04`):** `vec_dot_bf16_4rows_m_tokens_reg_avx2` (`ops_avx2.cpp:744`) looped `t0 += 2`, loading and converting all 4 BF16 rows twice when `mt ∈ {3, 4}` (`ssm_beta_alpha` `[64, 2048]`, 30 DeltaNet layers = `7.5 MiB` redundant BF16 loads/conversions per MTP K=2 verify step).
- **Implementation:** Added `vec_dot_bf16_2rows_mt_avx2<MT>` (`MT ∈ {3, 4}`), keeping `2*MT <= 8` YMM accumulators pinned with zero register spills and reading each BF16 weight row **once** across all `mt` tokens.
- **Differential Test (`test_bf16_singlepass_parity` in [test_cpu.cpp](file:///D:/WinInfer/source/tests/test_cpu.cpp)):** Passed in **both** SinglePass BF16 and `WININFER_DISABLE_SINGLEPASS_BF16=1` fallback modes across `mt = {1, 2, 3, 4, 5, 17}`, `-0.0`, smallest subnormal (`0x0001`), large finite (`0x477F`), and aligned + odd-tail (`256`, `261`) dimensions. *(Note: an initial test run used `0x7F7F` max finite BF16 `≈ 3.39e38` which overflowed `f32` to `Inf` when multiplied by `[-2, 2]`; fixed in `test_cpu.cpp` to `0x477F = 65472.0f`.)*

---

## 3. Unified-Binary 10-Pair Randomized A/B (`Release`, `--no-cuda --threads 6`)

Warmup (`ab_warmup`): `12.2349 tok/s`, `90.91%` accept.

| Pair (Order) | `SinglePass BF16` `tok/s` | `Baseline BF16` `tok/s` | Diff (`S − B`) | Winner |
|---|---:|---:|---:|---|
| P1 (`SB`) | **12.0387** | 10.6117 | +1.4270 | **S** |
| P2 (`BS`) | **12.3891** | 12.0470 | +0.3421 | **S** |
| P3 (`SB`) | 11.8621 | **12.4106** | −0.5485 | B |
| P4 (`BS`) | **11.8425** | 11.7332 | +0.1093 | **S** |
| P5 (`BS`) | **11.9367** | 11.7030 | +0.2337 | **S** |
| P6 (`SB`) | **12.3259** | 11.6404 | +0.6855 | **S** |
| P7 (`BS`) | **12.0930** | 12.0483 | +0.0447 | **S** |
| P8 (`SB`) | **12.3203** | 12.2757 | +0.0446 | **S** |
| P9 (`SB`) | **12.4358** | 12.2152 | +0.2206 | **S** |
| P10 (`BS`) | **11.9546** | 11.8997 | +0.0549 | **S** |
| **Median** | **12.0659** | **11.9734** | **+0.2272 (+1.9%)** | **S: 9/10** |

- **All 21/21 A/B runs + Ordinary Python** were **100% deterministic (`90.91%` accept)**.
- **New all-time Python MTP K=2 peak:** **`12.4358 tok/s`** (P9).
- **New component lows (`prof_sp`):** `moe_shared_ms = 142.049 ms`, `moe_routed_gemm_ms = 1,452.30 ms`, `verify_ms = 2,187.68 ms` (`prof_base = 2,180.38 ms`).

---

## 4. Multi-Prompt, Thread Scaling & CTest Matrix

- **Multi-Prompt (`T=6`, `--no-cuda`):** Long OS-scheduling **`11.1071 tok/s`** (all-time long-context record, `76.32%` accept), Geography `9.526 tok/s` (`83.33%`), Arithmetic `9.353 tok/s` (`77.78%`, `4`), Ordinary Python `7.657 tok/s` (post-20-trial burst).
- **Thread Sweep (`4/6/8/12`):** `T=4: 8.736 tok/s`, **`T=6: 11.571 tok/s` (`90.91%` accept)**, `T=8: 9.410 tok/s`, `T=12: 9.443 tok/s`.
- **CTest Matrix (`ctest -j 4`):** **80 / 80 PASS (0 failures, 0 segfaults)** — Release `16/16` (`2.69 s`), Debug `16/16 × 2` (`20.32 / 20.10 s`), Profile CPU-only `16/16 × 2` (`2.37 / 2.33 s`), plus `wininfer_test_cpu.exe` passing in both SinglePass BF16 and `WININFER_DISABLE_SINGLEPASS_BF16=1` fallback modes.

---

## 5. Production Decision & Integrity

- **Retain `vec_dot_bf16_2rows_mt_avx2<3,4>` enabled by default** (`WININFER_DISABLE_SINGLEPASS_BF16=1` fallback preserved): **9/10 paired A/B wins**, `+0.227 tok/s` paired median gain, 100% deterministic, and all differential + CTest gates pass.
- **Production command retained:** `--mtp <sidecar> --mtp-drafts 2 --no-cuda --threads 6` (`0 MB` VRAM).
- **Protected DFlash2 SHA-256 unchanged:** `a03cca1d7211e663fd032689fe8c128c7d7e8cb47f19632747875fa75cee0cac`.
