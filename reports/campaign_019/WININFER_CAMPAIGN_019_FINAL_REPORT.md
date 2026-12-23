# WININFER CAMPAIGN 019 — FINAL REPORT
## Pinned SGLang@`c19e9c7d` Reference Extraction, Exact DFlash2 Operators & Verification

- **Project:** WinInfer (`D:\WinInfer\`)
- **Campaign:** 019 (Stages `019.00`–`019.24`)
- **Branch / Baseline Commit:** `master` @ `5e980b62a4aed5850b3dcb42e40d6426da8b7dbf` *(Campaign 018 commit built atop Campaign 017 `459f4ed8`)*
- **Approved Public Reference:** `sgl-project/sglang` @ **`c19e9c7d19a873498c4fee1d789596c1a2b6e6f0`** (4 exact files archived in `research/campaign_019/`)
- **Draft GGUF:** `D:\WinInfer\models\dflash2\Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf` (`240,356,608 B`, SHA-256 `a03cca1d7211e663fd032689fe8c128c7d7e8cb47f19632747875fa75cee0cac`)
- **Final Campaign Decision:** **`EXPERIMENTAL`** *(Exact upstream DFlash2 convolution and selector equations are now extracted, proven, implemented in C++20/AVX2, and parity-tested; **MTP K=2 remains the production default** until the full `DFlash2Engine` draft forward + target block verification + 3-way decode benchmark completes in Campaign 020.)*

---

## 1. Critical Semantic Corrections Discovered in `sgl-project/sglang@c19e9c7d`

1. **Two-Sided Block-Local Grouped Dynamic Convolution (`dflash_grouped_conv.py`):**
   - One projection `C = x @ W_conv_proj^T` produces **`[M, 2 * TAPS * G]` (`[M, 512]`)** laid out **`[side(2), tap(2), group(128)]`**.
   - **No persistent cross-block `prev_x` history:** strictly masked to `pos = t % block_size >= j` inside each 8-token draft block.
   - **Side 0 (`conv_prepare`, pre-sublayer)** convolves the input and extracts `d1` deltas; **Side 1 (`conv_finish_add_rmsnorm`, post-sublayer)** convolves the sublayer output, adds the residual, and applies the next RMSNorm.
2. **Forward Greedy Argmax Walk Selector (`dflash.py:1729–1882`, NOT Viterbi DP):**
   - Exact transition score (**`pair_weight = 1.0`**, no temperature scaling for greedy):
     `score[e, p, c] = unary[e, c] + dot(A[pred(e, p)] * hidden_proj[e], B[cand[e, c]])`
   - Greedy path walks forward from verified anchor: `idx_0 = argmax_c score[0, 0, c]`, `idx_e = argmax_c score[e, idx_{e-1}, c]`.
   - **14.2× faster** than Campaign 017's Viterbi DP (`3.58 us` vs `50.95 us` per 8-token block!).

---

## 2. Implemented & Verified Reference-Faithful Operators (`wininfer_dflash2`)
Preserved all Campaign 017 functions unchanged and added side-by-side in `dflash2_ops.hpp/.cpp`:
- `conv_prepare_block_{scalar,avx2}` — **`max_diff = 1.19209e-07`**, `d1` bit-identical
- `conv_finish_add_rmsnorm_block` — block-boundary isolation **PASS**
- `selector_greedy_walk` — **`scalar == avx2`**, **`3.579 us`** (synthetic `7×16`, `rank=256`)

*(All synthetic unit tests are explicitly labeled as synthetic operator fixtures, not full model inference.)*

---

## 3. Recommended Campaign 020 Next Steps
1. Wire the verified `layer_in_` taps (`[19, 23, 27, 31, 35]`, `40 KiB/tok`) + `conv_prepare_block_avx2` + `conv_finish_add_rmsnorm_block` + `selector_greedy_walk` + 5-layer causal GQA draft into `DFlash2Engine`.
2. Add exact target-model 8-token block verification with KV/DeltaNet rollback and greedy equivalence certification.
3. Run the controlled 3-way thermal decode benchmark: **Ordinary vs MTP K=2 vs DFlash2 width 8**.
