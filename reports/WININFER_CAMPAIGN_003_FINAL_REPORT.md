# WININFER CAMPAIGN 003 — FINAL REPORT

**Repository:** `D:\WinInfer\` | **Branch:** `master` | **Baseline Commit:** `3db33153edb96be31b4126f34b49644fbc53347d`  
**Target Model:** `ggml-org/Qwen4-35B-A3B-GGUF` (`Q4_K_M`, rev `a13293c9b6e09d4a3d767b3f5cad8e0b8491eb11`)  
**Campaign Status:** **COMPLETE** (independently verified by Agent G; coherent multi-token generation certified across all 3 required prompts, final logits & 5-token greedy continuation match the isolated reference oracle, and all 8/8 CTest suites pass across Debug, Release, and CPU-only builds).

---

## 1. Baseline Commit & Worktree Status (Stage 003.00)

- Recorded Campaign 002 baseline SHA `3db33153edb96be31b4126f34b49644fbc53347d` on `master`, `D:` free space `74.06 GiB`, and `8/8` Release CTest passing.
- All 3 verified `Qwen4-35B-A3B-Q4_K_M` shards (`10,948,032` B, `27,989,660,224` B, `4,897,230,240` B) and Campaign 001/002 manifests & reports remain unaltered.

## 2. Oracle Revision & Provenance (Stages 003.01–003.05)

- **Reference Source:** `D:\tp_ref\llama.cpp` at pinned commit `b1b770d` (built into `D:\WinInfer\dependencies\oracle_build` with `-DGGML_CUDA=OFF`).
- **Compatibility Finding:** `b1b770d` natively supports all Dec-7 fused Qwen4 tensors (`hc_attn_down_inject`, `attn_qkv_gate`, `ssm_beta_alpha`) and loads the exact 3-shard `Qwen4-35B-A3B-Q4_K_M` artifact with `--override-kv tokenizer.ggml.pre=str:qwen35`.
- **Oracle Baseline Generation:** On `"What is 2 + 2? Answer concisely."`, the oracle generated `2 + 2 = 4. Concise answer.</think>4<|im_end|>` (`2.63 tok/s`).
- **Runtime Independence:** Zero `llama.cpp` or `ggml` headers, libraries, or source code were imported or copied into `D:\WinInfer\source\`.

## 3. Fused Tensor Layout Documentation (Stages 003.06–003.10)

All three fused tensor families in `ggml-org/Qwen4-35B-A3B-GGUF` were verified against `D:\tp_ref\llama.cpp\src\models\qwen4exp.cpp` and `llama-eval-callback.exe`:
1. **`blk.L.hc_*_down_inject.weight` (`[8192, 260]`, `Q8_0`/`BF16`):** Rows `0..255` = `hc_down`, rows `256..259` = `hc_inject`; both scaled by `1/hc` (`0.25`).
2. **`blk.L.attn_qkv_gate.weight` (`[2048, 12288]`, `Q8_0`):** Rows `0..8191` = `[Q(2048), K(2048), V(4096)]`, rows `8192..12287` = `z_gate(4096)`.
3. **`blk.L.ssm_beta_alpha.weight` (`[2048, 64]`, `BF16`):** Rows `0..31` = `beta(32)`, rows `32..63` = `alpha(32)`.

## 4. Numerical Comparison, First Divergence & Root Cause (Stages 003.11–003.19)

- **Methodology:** Added `--dump-trace` and `--raw` to `wininfer_cli.exe` and compared layer-by-layer activations against `llama-eval-callback.exe` (`D:\WinInfer\temp\oracle_eval.txt`) on raw `"Hello"` (`tok_id = 9419`).
- **First Divergence Location:** Layer 0 `GatedDeltaNet` (`linear_attn_out-0`):
  - `model.input_embed` matched (`[0.0126, -0.0035, 0.0184 ...]` vs `[0.0126, -0.0035, 0.0184 ...]`).
  - `L0 hc_mixed_attn` matched (`0.7076` vs `0.7073`).
  - `L0 ssm_val` matched at head `hv=0` and `hv=31`, **yet `L0 attn_out` diverged** (`[-0.4995, 0.4386, ... 0.0762]` vs oracle `[-0.5591, 0.2731, ... -0.2823]`).
- **Root Cause:** In `src/recurrent/gated_deltanet.cpp`, `num_key_heads = 16` and `num_value_heads = 32` were mapped using `hk = hv / head_group` (contiguous pairs `[0,0,1,1,...,15,15]`), whereas `qwen4exp` (`ggml_repeat_4d`) tiles the 16 key heads **cyclically** (`hk = hv % num_key_heads`, `[0..15, 0..15]`). That scrambled 30 of 32 heads in every one of the 30 DeltaNet layers.
- **Code Correction:** Updated `src/recurrent/gated_deltanet.cpp` (`hk = hv % params.num_key_heads`) and added a cyclic head-tiling regression test in `tests/test_qwen4_arch.cpp`.

## 5. Before / After Numerical & Logit Alignment (Stage 003.20)

| Tensor (`"Hello"`, `tok_id=9419`) | Oracle (`b1b770d`) | WinInfer (Before) | WinInfer (After) |
| :--- | :--- | :--- | :--- |
| `L0 attn_out` (first 3) | `-0.5591, 0.2731, -0.0656` | `-0.4995, 0.4386, 0.0309` | **`-0.5549, 0.2821, -0.0661`** |
| `L0 attn_out` (last 3) | `-0.3097, -0.2823, 0.0408` | `-0.3056, 0.0762, 0.0831` | **`-0.2965, -0.2751, 0.0450`** |
| `L4 l_last` (first 3) | `0.1451, -0.0585, -0.5205` | `0.0356, 0.0009, -0.3826` | **`0.1462, -0.0613, -0.5264`** |
| `result_norm` (first 3) | `2.1339, 1.7148, -3.8293` | `-1.4042, -0.4663, -2.2453` | **`2.0465, 1.5689, -3.6914`** |
| `result_output` logits (first 3) | `13.5173, 2.0362, 1.8034` | `2.1409, -4.7650, 4.7310` | **`13.5894, 2.2183, 1.9419`** |
| `result_output` logits (last 3) | `-1.8145, 0.5218, 2.1655` | `0.2863, -1.4503, 0.5344` | **`-1.8086, 0.5200, 2.1502`** |

- **5-token greedy continuation (`--raw --prompt "Hello"`):** Oracle `, I'm trying to` == WinInfer `, I'm trying to` (**exact match**).

## 6. Tokenizer & Real-Model Coherence Certification (Stages 003.21–003.22)

All three required prompts executed deterministically on `Qwen4-35B-A3B-Q4_K_M` (`--threads 6`):
1. **`"What is 2 + 2? Answer concisely."`** -> `<think>We need answer concise. 4.</think>4` (`11` tokens, `4.16 tok/s`, clean `<|im_end|>` stop).
2. **`"What is the capital of France? Answer with one city."`** -> `<think>The user asks a simple factual question: capital of France. Answer with one city: Paris.</think>Paris` (`22` tokens, `4.14 tok/s`, clean `<|im_end|>` stop).
3. **`"Write a Python function that returns the square of an integer."`** (`160` tokens) -> `<think>...</think>` followed by valid Python `def square(n): return n * n` with docstring, usage examples (`square(5) # 25`, `square(-3) # 9`, `square(0) # 0`), and notes (`4.23 tok/s`, `peak_ram_mb=13398`).

## 7. Build, CTest & Independent Agent G Audit (Stage 003.23)

- **Debug (CUDA ON):** `8/8` passed (`9.98s` in Agent G audit).
- **Release (CUDA ON):** `8/8` passed (`0.89s` in Agent G audit).
- **Profile (CPU-only, `WININFER_ENABLE_CUDA=OFF`):** `8/8` passed (`0.77s` in Agent G audit).
- **Agent G Verdict:** **COMPLETE** — independently verified all 3 build configs, zero `llama.cpp`/`ggml` dependencies, unaltered Campaign 001/002 evidence & model shards, oracle logit/continuation match on `"Hello"`, and coherent generation on the required prompts.

## 8. Final Commit & SHA-256 Verification (Stage 003.24)

All Campaign 003 source changes, manifests, benchmarks, and this report are committed locally on `master`, with SHA-256 sums recorded in `D:\WinInfer\manifests\WININFER_CAMPAIGN_003_SHA256SUMS.txt`.
