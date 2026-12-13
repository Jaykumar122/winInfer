# WININFER CAMPAIGN 020 — FINAL REPORT
## Isolated DFlash2 5-Layer Draft Engine, Real-Weight Loading & Break-Even Analysis

- **Campaign:** `020` (`020.00`–`020.24`)
- **Repository:** `D:\WinInfer\` (branch `master`)
- **Baseline Commit:** `e7297c0c639dd4785368071c64146ad1d559bb40` (Campaign 019)
- **Reference Source:** `sgl-project/sglang@c19e9c7d19a873498c4fee1d789596c1a2b6e6f0`
- **Adapter Provenance:** `RadixArk/Qwen4-35B-A3B-Dflash2@162f0a55c9d0649a91eaf7d4514df15f6c5c95c8`
- **Draft Artifact:** `D:\WinInfer\models\dflash2\Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf` (`240,356,608` bytes, SHA-256 `A03CCA1D7211E663FD032689FE8C128C7D7E8CB47F19632747875FA75CEE0CAC`)
- **Decision:** **`EXPERIMENTAL`** — **MTP K=2 remains the production default and fallback.**

---

## 1. Executive Summary

Campaign 020 integrated the reference-faithful DFlash2 operators from Campaign 019 into an isolated five-layer C++20 draft engine (`wininfer::dflash2::DFlash2Engine`) backed by `GgufModelSet` and `MappedModelLoader` (zero-copy mmap), strictly validated all **81** tensors of the approved `Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf`, proved block-local grouped dynamic convolution isolation (zero cross-block `prev_x` leakage), verified the BF16 draft KV cache footprint (`5,120 B/token`), and measured real-weight 8-token draft-forward latency on the Ryzen 5 4600H (CPU-only, 6 threads).

Target-model speculative block verification and end-to-end exact greedy equivalence across prompts were **not** enabled in production routing. Per campaign rules, **MTP K=2 remains the default and fallback**.

---

## 2. Files Added / Modified

- [dflash2_engine.hpp](file:///D:/WinInfer/source/include/wininfer/dflash2/dflash2_engine.hpp) — `DFlash2Engine`, `DFlash2TensorRef`, `DFlash2LayerRefs`, `DFlash2DraftStats`.
- [dflash2_engine.cpp](file:///D:/WinInfer/source/src/dflash2/dflash2_engine.cpp) — Real-weight `GgufModelSet` + `MappedModelLoader` loader, strict shape checks across all 81 tensors, 5-layer draft forward pass with block-local two-sided dynamic convolution, Neox RoPE, GQA, SwiGLU FFN, and selector hidden projection.
- [test_dflash2_engine.cpp](file:///D:/WinInfer/source/tests/test_dflash2_engine.cpp) — CTest #15 verifying conv block isolation, real 81-tensor load, `5,120 B/tok` BF16 KV formula, and deterministic real-weight 8-token draft forward latency.
- [CMakeLists.txt](file:///D:/WinInfer/source/CMakeLists.txt) — Added `dflash2_engine.cpp` to `wininfer_dflash2`, linked `wininfer_cpu wininfer_gguf_quant`, registered `wininfer_test_dflash2_engine`.

---

## 3. Real-Weight Verification & Latency Breakdown

Output captured in [dflash2_engine_test.txt](file:///D:/WinInfer/benchmarks/campaign_020/dflash2_engine_test.txt):

| Check | Result |
|---|---|
| Conv block-isolation gate (zero cross-block `prev_x` leakage) | **PASS** |
| Real DFlash2 GGUF load (81 tensors, mmap) | **PASS** (`114.224 ms`) |
| Draft KV cache formula (BF16) | **PASS** (`5,120 B/token`) |
| Real-weight 8-token draft forward deterministic | **PASS** |
| Cold 8-token draft forward (CPU, 6T) | `48.3477 ms` |
| Warm 8-token draft forward (CPU, 6T) | **`33.3944 ms`** |

### Warm 8-Token Draft Forward Breakdown

| Stage | Latency (ms) | Share |
|---|---:|---:|
| `fc` (`10240 -> 2048`) | `2.6892` | `8.1%` |
| `conv` (two-sided grouped block-local) | `2.1978` | `6.6%` |
| `attn` (5 layers GQA + RoPE + KV) | `6.3158` | `18.9%` |
| `ffn` (5 layers SwiGLU `2048 -> 6144 -> 2048`) | `21.9113` | `65.6%` |
| `selector_hidden` (`2048 -> 256`) | `0.0495` | `0.1%` |
| **Total warm draft forward** | **`33.3944`** | **`100%`** |

### Break-Even Engineering Estimate (Non-Measured End-to-End Projection)

- Historical ordinary decode (Campaign 004/005 CPU-only): `~8.96 tok/s` (`~111.6 ms/tok`).
- Historical Hybrid + MTP K=2 (Campaign 006/007): `~11.5–11.8 tok/s` (`~85.0 ms/tok`).
- Estimated 8-token target verification pass at `~25.5 tok/s` prefill rate: `~313.7 ms`.
- Combined `draft + verify` estimate: `33.39 + 313.7 ≈ 347.1 ms/block` (excluding selector embedding/LM-head scoring and host orchestration overhead).
- Estimated minimum accepted tokens per block to beat ordinary decode: **`~3.11`**, to beat MTP K=2: **`~4.08`**.

---

## 4. CTest Certification (3 Configurations, 15/15 Each)

| Configuration | Result | Wall Time | Log |
|---|---|---:|---|
| Release (CUDA ON, `/W4 /WX /permissive-`) | **15/15 PASS** | `2.02 s` | [ctest_release.txt](file:///D:/WinInfer/benchmarks/campaign_020/ctest_release.txt) |
| Debug (CUDA ON, `/W4 /WX /permissive-`) | **15/15 PASS** | `7.00 s` | [ctest_debug.txt](file:///D:/WinInfer/benchmarks/campaign_020/ctest_debug.txt) |
| Profile (CPU-only, `/W4 /WX /permissive-`) | **15/15 PASS** | `1.92 s` | [ctest_profile.txt](file:///D:/WinInfer/benchmarks/campaign_020/ctest_profile.txt) |

No transient flakes occurred in any configuration.

---

## 5. Integrity, Independence & Storage

- `D:\WinInfer\models\dflash2\Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf` SHA-256 verified unchanged: `A03CCA1D7211E663FD032689FE8C128C7D7E8CB47F19632747875FA75CEE0CAC` (`240,356,608` bytes).
- Target Q4_K_M shards and MTP sidecar untouched.
- Zero `llama.cpp` or `ggml` runtime dependencies.
- All generated artifacts remain under `D:\WinInfer\`. `D:` free space: `68,950,441,984` bytes (~64.2 GiB).

---

## 6. Remaining Gaps for Next Campaign

1. Wire `DFlash2Engine` into target-model speculative block verification using live `layer_in_` / `layer_in_batch_` taps from layers `[19, 23, 27, 31, 35]`.
2. Add selector LM-head / embedding lookup and greedy walk wiring (`selector_predecessor`, `selector_successor`, `[PAD248077]` masking).
3. Run thermal-controlled three-way end-to-end benchmarks (`Ordinary` vs `MTP K=2` vs `DFlash2 width 8`) and certify exact greedy equivalence and KV/DeltaNet rollback correctness.
4. Profile whether FFN (`21.91 ms`, 65.6% of draft latency) can be accelerated further via GTX 1650 offload or quantized register-blocked GEMM.
