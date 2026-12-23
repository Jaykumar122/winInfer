# WININFER CAMPAIGN 017 — FINAL REPORT
## DFlash2 Operator Implementation (Dynamic Grouped Causal Conv + Pairwise Viterbi Selector) & Upstream Provenance

- **Project:** WinInfer (`D:\WinInfer\`)
- **Campaign:** 017 (Stages `017.00`–`017.24`)
- **Branch / Baseline Commit:** `master` @ `6a57034c7e64ca3bb912b847fcf017c1b2dce067` (Campaign 016 final commit)
- **Approved Draft GGUF:** `D:\WinInfer\models\dflash2\Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf` (`240,356,608` bytes, SHA-256 `a03cca1d7211e663fd032689fe8c128c7d7e8cb47f19632747875fa75cee0cac` — **reverified unchanged**)
- **Upstream Adapter Pinned:** `RadixArk/Qwen4-35B-A3B-Dflash2` @ **`162f0a55c9d0649a91eaf7d4514df15f6c5c95c8`** (**Apache-2.0**; `config.json` & `README.md` archived under `D:\WinInfer\research\campaign_017\`)
- **Build:** MSVC `19.51.36231` + CMake + Ninja, C++20 (`/W4 /WX /permissive-`)
- **Final Campaign Decision:** **`EXPERIMENTAL`** *(Isolated DFlash2 operator library `wininfer_dflash2` implemented, parity-tested, and benchmarked as CTest #14; production MTP default remains unchanged until end-to-end draft forward pass is wired and cross-checked against `radixark/sglang-day0-qwen4` @ `e5465283`.)*

---

## 1. Key Findings & Upstream Provenance (`017.00`–`017.03`)
- Retrieved `config.json` (`2,072 B`) and `README.md` (`3,950 B`) directly from `RadixArk/Qwen4-35B-A3B-Dflash2` (`162f0a55c9d0649a91eaf7d4514df15f6c5c95c8`, Apache-2.0). No `modeling_dflash2.py` exists in that repo (weights-only SGLang/SpecForge artifact referencing `radixark/sglang-day0-qwen4` @ `e5465283`).
- Verified upstream parameters match our local GGUF inventory: `395,158,784` params across `81` tensors, `5` causal GQA sliding-window (`2,048`) layers, `hidden_size = 2,048`, `intermediate_size = 6,144`, `16 Q / 2 KV`, `target_layer_ids = [19, 23, 27, 31, 35]`, `block_size = 8` (`1` anchor + `7` proposals), `mask_token_id = 248077`, `conv_kernel_size = 2`, `conv_group_size = 16`, `selector_rank = 256`, `selector_top_k = 16`, `draft_kv_bf16 = 5,120 B/tok`.
- Upstream SGLang reference average acceptance lengths (on **GB300 NVFP4** — external evidence only, *not* Ryzen 5 4600H measurements): pooled greedy **`AL = 4.664`**, GSM8K greedy **`5.800`**, HumanEval greedy **`4.933`**.

---

## 2. Isolated WinInfer Implementation (`source/include/wininfer/dflash2/dflash2_ops.hpp`, `source/src/dflash2/dflash2_ops.cpp`)
- **`dynamic_grouped_conv2_{scalar,avx2}`:** Two-tap (`k=2`, `g=16`, `128` groups) dynamic grouped causal depthwise convolution with persistent `DynamicConvState` (`prev_x` reset/history update).
- **`select_top_k_exact`:** Exact deterministic top-`k` candidate selection (lower token ID wins ties).
- **`selector_pair_score_{scalar,avx2}` & `selector_viterbi_dp`:** Low-rank (`rank = 256`) bilinear pairwise transition scoring and Viterbi dynamic programming across `7` proposals × `top_k = 16` without materializing full `[248320]` intermediate score buffers.

### Synthetic Unit Test & Microbenchmark Results (`benchmarks/campaign_017/dflash2_ops_bench.txt`)
*(Explicitly labeled as **synthetic** operator fixtures — not full model inference.)*
- **`dynamic_grouped_conv2` (`8×2048`, `g=16`):** `max_diff = 1.19209e-07`, **`scalar = 10.77 us` → `avx2 = 6.08 us` (`1.77×`)**, step-by-step == block (`< 1e-6f`).
- **`select_top_k_exact`:** deterministic lower-ID tie-breaking **PASS**.
- **`selector_viterbi_dp` (`7×16`, `rank=256`):** **`scalar == avx2`**, **`50.75 us`** per 8-token draft block.

---

## 3. Recommended Campaign 018 Next Steps
1. Wire WinInfer's `layer_in_` tap hook at `l ∈ {19, 23, 27, 31, 35}` (`40 KiB/tok`), load `Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf` into an isolated `DFlash2Engine`, verify exact `conv_proj` activation & `selector` temperature/weighting against `radixark/sglang-day0-qwen4` @ `e5465283`, and run exact greedy equivalence + head-to-head **Ordinary vs MTP K=2 vs DFlash2 (width 8)** decode benchmarks on the Ryzen 5 4600H.
