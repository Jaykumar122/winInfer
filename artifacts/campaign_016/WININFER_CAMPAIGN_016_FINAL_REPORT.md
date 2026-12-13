# WININFER CAMPAIGN 016 — FINAL REPORT
## Approved DFlash2 Acquisition, GGUF Forensic Inventory, HC Feature Contract & Operator Gate

- **Project:** WinInfer (`D:\WinInfer\`)
- **Campaign:** 016 (Stages `016.00`–`016.24`)
- **Branch / Baseline Commit:** `master` @ `6bd1725838023cc801b0dbca6dbe6293c3137764` (Campaign 015 final commit)
- **Approved Artifact:** `gufo-org/Qwen4-35B-A3B-DFlash2-GGUF` @ `66d7eb473e4a26ce6331e7cf78a2551b439e341a` → `D:\WinInfer\models\dflash2\Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf`
- **Local Size / SHA-256:** **`240,356,608` bytes** / **`a03cca1d7211e663fd032689fe8c128c7d7e8cb47f19632747875fa75cee0cac`** (**EXACT MATCH**)
- **Final Campaign Decision:** **`BLOCKED — IMPLEMENTATION`** *(Per Campaign 016 §5: required DFlash2-specific operators — dynamic grouped causal conv `k=2, g=16` and rank-256 predecessor/successor candidate selector head — are not yet implemented in WinInfer and must be matched against exact upstream `RadixArk/Qwen4-35B-A3B-Dflash2` modeling equations rather than guessed.)*

---

## 1. Executive Summary

1. **Approved Acquisition & Integrity (`016.01`–`016.03`):**
   - Downloaded **only** the approved `Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf` (`BF16` was **not** downloaded).
   - Verified immutable Hugging Face repo SHA `66d7eb473e4a26ce6331e7cf78a2551b439e341a`, exact byte count `240,356,608`, and exact SHA-256 match.
2. **Complete GGUF Metadata & Tensor Inventory (`016.04`, `dflash2_gguf_inventory.json`):**
   - **`GGUF v3`**, **`81` tensors**, **`37` KV entries**: **`32 F32`**, **`45 Q4_K`**, **`4 Q6_K`** — exact match with published inventory; **zero unsupported quantization types**.
   - `dflash.block_count = 5`, `embedding_length = 2048`, `feed_forward_length = 6144`, `head_count = 16`, `head_count_kv = 2`, `key/value_length = 128`, `rope.freq_base = 1e7`, `sliding_window = 2048`, `block_size = 8`.
   - `dflash.conv_kernel_size = 2`, `dflash.conv_group_size = 16`, `dflash.selector_rank = 256`, `dflash.selector_top_k = 16`.
3. **Tokenizer & Mask-Token Forensics (`016.05`, `provenance_and_tokenizer.json`):**
   - Vocab `248,320`, `pre = qwen4`, EOS `248046` (`<|im_end|>`), PAD `248044` (`<|endoftext|>`), `<think>`/`</think>` = `248068`/`248069`.
   - **Token `248077` is literally `[PAD248077]`** — the first unused PAD slot immediately following `<|audio_pad|>` (`248076`), repurposed by DFlash2 as `<|MASK|>`.
4. **Hyper-Connection Mixed Feature Contract Verified (`016.06`–`016.07`, `hc_feature_contract.json`):**
   - `dflash.target_feature = hc_mixed`, `dflash.target_layers = [20, 24, 28, 32, 36]` (1-indexed) = **WinInfer 0-indexed layers `[19, 23, 27, 31, 35]`**!
   - `fc.weight` is **`[10240, 2048] Q4_K`** (`10240 = 5 × 2048`), matching concatenation of WinInfer's `layer_in_` / `layer_in_batch_` (exact post-HC-mix, pre-attention `hc_mixed` vectors).
   - **Exact Memory Verified:** HC tap buffer = **`40,960 B / token`** (`320 KiB` / 8-token block); draft KV cache = `5 × 2 × 128 × 2 × 2 B` = **`5,120 B / token` (BF16)** — exact match!
5. **Why `BLOCKED — IMPLEMENTATION` (Two New Draft-Specific Operators Discovered):**
   - **`attn_conv_base`/`ffn_conv_base [2048, 2, 2] F32` + `*_conv_proj.weight [2048, 512] Q4_K`** (10 dynamic grouped causal conv instances across 5 layers).
   - **`selector_hidden.weight [2048, 256] Q4_K` + `selector_predecessor.weight [256, 248320] Q4_K` + `selector_successor.weight [256, 248320] Q4_K`** (rank-256 bigram/context candidate selector head, ~71.6 MB!).
   - No silent guessing or placeholder math was added to WinInfer; existing production runtime and MTP default remain completely clean and unchanged.

---

## 2. Recommended Campaign 017 Next Steps
1. Read the exact `modeling_dflash2.py` equations from `RadixArk/Qwen4-35B-A3B-Dflash2` (text/code only, ~15 KB — Apache-2.0!) for dynamic grouped causal conv (`conv_base` + `conv_proj`) and rank-256 `selector_{hidden,predecessor,successor}` head.
2. Implement those two isolated operators + `layer_in_` tap hook at `[19, 23, 27, 31, 35]` + 8-token block verification (`1` anchor + `7` proposals) in WinInfer C++20/AVX2.
3. Run exact greedy equivalence and thermal-controlled head-to-head decode benchmark: **Ordinary vs MTP K=2 vs DFlash2 (width 8)**.
