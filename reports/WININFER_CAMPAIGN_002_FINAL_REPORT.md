# WININFER CAMPAIGN 002 — FINAL REPORT

**Repository:** `D:\WinInfer\` | **Branch:** `master` | **Baseline Commit:** `72a6614`  
**Target Model:** `ggml-org/Qwen4-35B-A3B-GGUF` (`Q4_K_M`, rev `a13293c9b6e09d4a3d767b3f5cad8e0b8491eb11`)  
**Campaign Status:** **PARTIAL** (major numerical & architectural bugs identified and fixed, shifting output from ` Time路线路线...` to `<think>The user\nShort answer concisely. 2? Answer... 2. 2? Answer: `, and all 8/8 CTest suites pass across Debug, Release, and CPU-only builds; however, sustained multi-token semantic coherence is not yet achieved).

---

## 1. Baseline Integrity (Stage 002.00)

- Verified `D:\WinInfer` at commit `72a6614`, all 3 `Qwen4-35B-A3B-Q4_K_M` shards unaltered in `models\qwen4-35b-a3b\verified\`, Campaign 001 manifests/reports preserved untouched, and 8/8 CTest suites passing.

## 2. Reference Revision & Provenance (Stages 002.01–002.02)

- **External Mathematical Specification Oracle:** `D:\setupllm\llama.cpp\src\models\qwen4exp.cpp` at pinned commit `edc353842c1be9b4ebc27460a1da4526a026d3a9`.
- **Policy Compliance:** Zero `llama.cpp` or `ggml` headers, libraries, or source code were imported or copied into `D:\WinInfer\source\`.
- **Oracle Execution Blocker:** `D:\setupllm\llama.cpp\build-ninja\bin\llama-cli.exe` (`edc3538`) could not load the Dec-7 `ggml-org/Qwen4-35B-A3B-GGUF` shards because `edc3538` lacks `tokenizer.ggml.pre = "qwen4"` and expects unfused tensors (`hc_attn_down.weight`, `attn_qkv.weight`, `ssm_beta.weight`) rather than the Dec-7 fused tensors (`hc_attn_down_inject.weight`, `attn_qkv_gate.weight`, `ssm_beta_alpha.weight`).

## 3. Tokenizer & Tensor Mapping Findings (Stages 002.03–002.07)

- **Tokenizer:** Verified `BpeTokenizer` encodes `"What is 2 + 2? Answer concisely."` in ChatML format into the exact 22 token IDs (`248045` `<|im_start|>`, `248046` `<|im_end|>`, etc.).
- **Quantization Cross-Check:** Independently cross-checked Agent B's `vec_dot_ref_f32` against Agent C's `gemv_quant_avx2` across all 7 required formats (`F32`, `F16`, `BF16`, `Q8_0`, `Q4_K`, `Q6_K`, `IQ4_NL`) — all passed.

## 4. Hyper-Connection Equations & Correction (Stages 002.08–002.10)

Identified and fixed four critical discrepancies in `qwen4_engine.cpp`:
1. **Grouped RMSNorm:** `hc_*_norm.weight` (`[2048, 4]`) is a per-stream RMSNorm over each `2048`-dim stream, not a single `8192`-dim RMSNorm.
2. **Low-Rank Gating:** `lo = silu((W_down * xn) / hc)`, `gate = W_up * lo`, `mixed = (1 / hc) * sum_c (xn[c] * sigmoid(gate[c]))`.
3. **Residual Combine:** `w[c] = 2 * sigmoid(inject[c] / hc)`, `res_hc[c] += w[c] * block_out` (Campaign 001 erroneously added `up_out` to `streams_in`, causing residual norms to explode to `27,628`).
4. **Final Output Mixer:** `output_hc_*` uses `run_hyper_conn_mix(..., has_inject=false)`.

## 5. PLE Validation & Correction (Stages 002.11–002.13)

- Updated `Qwen4Config` to parse `qwen4exp.ple.layer_multipliers`, `ple.head_offsets`, `ple.head_vocab_sizes`, and `ple.eos_token_id` (`248044`).
- Implemented the full 16-head (`(ngram_size - 1) * heads_per_ngram`) n-gram hash lookup into `per_layer_token_embd.weight` (`IQ4_NL`, paged via `PlePager`), `ple_key`/`ple_value` projections, grouped RMSNorm (`ple_norm_key`, `ple_norm_query`), signed-sqrt sigmoid `ple_gate`, `ple_norm_conv`, dilated depthwise causal conv1d (`kern=4`, `dil=3`) with `ple_conv1d.weight` (`BF16`), and `silu` injection into `res_hc` prior to layer 1's DeltaNet block.
- **Ablation:** Bypassing PLE degraded output to `B 2B+ 2B+ 2 2 2 2 n=0 2 2`, confirming active PLE contribution.

## 6. DeltaNet, Sparse Attention & MoE Validation (Stages 002.14–002.18)

- **Gated DeltaNet (`gated_deltanet.cpp`):** Fixed two Qwen4-specific differences from Qwen3.5:
  1. Output gate uses `sigmoid(z_gate)` rather than `silu(z_gate)`.
  2. GGUF `ssm_a` pre-stores `-exp(A_log)` (`a_is_precomputed_neg_exp = true`).
- **Layout Isolation Tests:** Tested and rejected grouped-by-K-head deinterleaving for `attn_qkv_gate`/`ssm_beta_alpha` (`等处 encoded-bord...`), `[alpha, beta]` swap (`We VjwJlwm Ts:`), and NeoX half-split RoPE (`111111111`).

## 7. Before / After Evidence (Stages 002.19–002.21)

- **Before Campaign 002:** ` Time路线路线路线...`
- **After Campaign 002 (`e2e_qwen4_campaign002.txt`):**
  ```
  Prompt: What is 2 + 2? Answer concisely.
  Output: <think>The user
  Short answer concisely. 2? Answer... 2. 2? Answer: 
  ```
  (`prompt_tokens=22`, `generated_tokens=24`, `decode_tok_s=5.20`, `median_itl_ms=189.23 ms`, `ple_hits=153`, `ple_misses=568`, `peak_ram_mb=8497`).

## 8. Test Results (Stage 002.23)

All 8 CTest suites passed 100% across all 3 configurations:
- **Debug (CUDA ON):** `8/8` (`9.92s` in Agent G audit)
- **Release (CUDA ON):** `8/8` (`0.96s` in Agent G audit)
- **Profile (CPU-only, `WININFER_ENABLE_CUDA=OFF`):** `8/8` (`0.76s` in Agent G audit)

## 9. Remaining Blockers

1. **Sustained Multi-Token Coherence:** Output begins coherently (`<think>The user`) but loops on prompt fragments without answering `4`.
2. **External Reference Oracle:** A newer reference runtime supporting `tokenizer.ggml.pre = "qwen4"` and the Dec-7 fused tensors (`hc_*_down_inject`, `attn_qkv_gate`, `ssm_beta_alpha`) is needed to perform layer-by-layer logit/activation diffing.

## 10. Independent Agent G Audit (Stage 002.22)

Agent G independently verified `8/8` tests across Debug, Release, and Profile, zero `llama.cpp`/`ggml` dependencies, unaltered Campaign 001 manifests/model shards, and confirmed the **PARTIAL** verdict on `e2e_qwen4_campaign002.txt`.

## 11. Local Git Commit & SHA-256 Manifest (Stage 002.24)

Campaign 002 changes, `WININFER_CAMPAIGN_002_TEST_RESULTS.json`, `WININFER_CAMPAIGN_002_SHA256SUMS.txt`, and this report are committed locally on `master`.
