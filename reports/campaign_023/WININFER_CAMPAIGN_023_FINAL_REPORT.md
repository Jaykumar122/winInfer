# WININFER CAMPAIGN 023 — FINAL REPORT
## Live DFlash2 Speculative Verification, Transactional Rollback & Three-Way Certification

- **Campaign:** `023` (`023.00`–`023.24`)
- **Repository:** `D:\WinInfer\` (branch `master`)
- **Baseline Commit (Campaign 022 HEAD):** `aa48c899f2526dc8928bc353c89c327ad4242057`
- **Parent (Campaign 021):** `e2e085528d422518530b167cf5e15ba4fdfa19e5`
- **Grandparent (Campaign 020):** `ecbf99705621398fdd977f3a1166e54bdb9b46af`
- **Reference Source:** `sgl-project/sglang@c19e9c7d19a873498c4fee1d789596c1a2b6e6f0`
- **Adapter Provenance:** `RadixArk/Qwen4-35B-A3B-Dflash2@162f0a55c9d0649a91eaf7d4514df15f6c5c95c8`
- **Functional Decision:** **`EXPERIMENTAL`** — live transactional verify/commit/rollback works across 23 real 40-layer rollbacks with exact output parity on both prompts.
- **Performance Decision:** **MTP K=2 remains the production default and fallback.**

---

## 1. Executive Summary

Campaign 023 replaced diagnostic-only execution with an explicit opt-in **`--dflash2-speculative`** loop inside the live 40-layer **`Qwen4Engine::generate()`**, preserving `--dflash2-model` diagnostic mode, ordinary decoding, and **MTP K=2** default unchanged.

The existing `allocate_mtp_checkpoints()` / `restore_mtp_checkpoint()` mechanism (`qwen4_engine.cpp:921–970`) was audited and confirmed to cover **every mutable target state component**:
- Every DeltaNet layer's `conv_buffer`, `recurrent_state`, `conv_pos`, and `step_count`
- `ple_conv_buf_` and `ple_conv_pos_`
- Every full-attention layer's `kv_states_[l].truncate(rollback_seq_len)`
- `kv_hierarchy_.truncate(rollback_seq_len)`
- `token_history_.resize(rollback_hist_len)`

On the genuine 40-layer `Qwen4-35B-A3B-Q4_K_M` model, **`--dflash2-speculative` produced exact identical output to ordinary decoding on both prompts despite 23 total full-width rollbacks** (`10` rollbacks with `0/65` accepted on Arithmetic; `13` rollbacks with `1/70` accepted on Geography).

---

## 2. Files Modified

- [qwen4_engine.hpp](file:///D:/WinInfer/source/include/wininfer/runtime/qwen4_engine.hpp) — Added `dflash2_speculative` in `EngineConfig`, speculative telemetry in `GenerationStats`, and `dflash2_verify_logits_`.
- [qwen4_engine.cpp](file:///D:/WinInfer/source/src/runtime/qwen4_engine.cpp) — Allocated `block_size` (8) checkpoint slots when `dflash2_speculative` is enabled and implemented the live draft → `forward_tokens_batch` verify → `MtpVerifier` → commit / `restore_mtp_checkpoint` rollback loop.
- [main.cpp](file:///D:/WinInfer/source/src/cli/main.cpp) — Added `--dflash2-speculative` flag and speculative diagnostics output.

---

## 3. Live 40-Layer Three-Way Benchmark

### Arithmetic: `"What is 2 + 2? Answer concisely."` (`max_tokens=24`, `threads=6`)

| Mode | Output | Match | `decode_tok_s` | `median_itl_ms` | `peak_ram_mb` | `peak_vram_mb` | Accept / Rollback | Log |
|---|---|---:|---:|---:|---:|---:|---|---|
| **Ordinary** | `<think>We need answer concise. 4.</think>4` | Baseline | **`8.943`** | `109.49` | `8,436` | `2,292` | — | [arith_ordinary.txt](file:///D:/WinInfer/benchmarks/campaign_023/arith_ordinary.txt) |
| **MTP K=2** | `<think>We need answer concise. 4.</think>4` | **EXACT** | `7.634` | **`106.69`** | `9,293` | `2,088` | **`7/9` (`77.8%`)**, `draft=100.9 ms`, `verify=1,315.9 ms` | [arith_mtp_k2.txt](file:///D:/WinInfer/benchmarks/campaign_023/arith_mtp_k2.txt) |
| **DFlash2 spec** | `<think>We need answer concise. 4.</think>4` | **EXACT** | `1.613` | `674.50` | `10,457` | `2,292` | `0/65` (`0.0%`), **`10` rollbacks**, `draft=133.7 ms`, `verify=6,486.0 ms` (`648.6 ms/blk`) | [arith_dflash2_spec.txt](file:///D:/WinInfer/benchmarks/campaign_023/arith_dflash2_spec.txt) |

### Geography: `"What is the capital of France? Answer in one word."` (`max_tokens=16`, `threads=6`)

| Mode | Output | Match | `decode_tok_s` | `median_itl_ms` | `peak_ram_mb` | `peak_vram_mb` | Accept / Rollback | Log |
|---|---|---:|---:|---:|---:|---:|---|---|
| **Ordinary** | `<think>The user asks a simple factual question and wants a one-word answer.</think>` | Baseline | `5.261` | `189.24` | `8,851` | `2,292` | — | [geo_ordinary.txt](file:///D:/WinInfer/benchmarks/campaign_023/geo_ordinary.txt) |
| **MTP K=2** | `<think>The user asks a simple factual question and wants a one-word answer.</think>` | **EXACT** | **`9.532`** | **`89.27`** | `9,747` | `2,088` | **`10/12` (`83.3%`)**, `draft=122.9 ms`, `verify=1,526.4 ms` | [geo_mtp_k2.txt](file:///D:/WinInfer/benchmarks/campaign_023/geo_mtp_k2.txt) |
| **DFlash2 spec** | `<think>The user asks a simple factual question and wants a one-word answer.</think>` | **EXACT** | `2.485` | `467.27` | `10,881` | `2,292` | `1/70` (`1.4%`), **`13` rollbacks**, `draft=139.8 ms`, `verify=6,102.2 ms` (`469.4 ms/blk`) | [geo_dflash2_spec.txt](file:///D:/WinInfer/benchmarks/campaign_023/geo_dflash2_spec.txt) |

---

## 4. Measured Break-Even Analysis

- Measured 8-token target verification cost on the genuine 40-layer model: **`469.4–648.6 ms/block`** (substantially higher than Campaign 020's prefill-rate estimate of `313.7 ms/block`).
- Measured live draft cost: `10.8–13.4 ms/block`.
- Total measured block cost: **`480.2–662.0 ms/block`**.
- Required accepted tokens per block to match MTP K=2 (~`105 ms/tok`): **`4.57–6.30`**.
- Current prototype acceptance (`0.0%–1.4%`) is low because it reuses anchor-position logits across selector slots rather than projecting all 8 masked-input draft hidden states through the target shared `lm_head`.

---

## 5. CTest Certification (All 3 Configs, 16/16 Each, 0 Flakes)

| Configuration | Result | Wall Time | Log |
|---|---|---:|---|
| Release (CUDA ON, `/W4 /WX /permissive-`) | **16/16 PASS** | `2.91 s` | [ctest_release.txt](file:///D:/WinInfer/benchmarks/campaign_023/ctest_release.txt) |
| Debug (CUDA ON, `/W4 /WX /permissive-`) | **16/16 PASS** | `20.55 s` | [ctest_debug.txt](file:///D:/WinInfer/benchmarks/campaign_023/ctest_debug.txt) |
| Profile (CPU-only, `/W4 /WX /permissive-`) | **16/16 PASS** | `3.11 s` | [ctest_profile.txt](file:///D:/WinInfer/benchmarks/campaign_023/ctest_profile.txt) |

---

## 6. Integrity & Known Limitations

- Protected hashes unchanged (`Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf` `a03cca1d...`, `mtp-Qwen4-35B-A3B-Q4_0.gguf` `a0ffbc98...`), target shards untouched.
- Zero `llama.cpp` / `ggml` runtime dependencies. All artifacts under `D:\WinInfer\`.
- **Known limitations:** (1) Full 8-position masked-input parallel draft forward + shared target `lm_head` projection is not yet wired, which explains the `0%–1.4%` acceptance rate. (2) Automated byte-level live KV/DeltaNet state diffing harness remains deferred.
- **Production default remains MTP K=2.**
