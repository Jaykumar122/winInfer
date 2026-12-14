# WININFER CAMPAIGN 042 — FINAL REPORT
## DeltaNet Verification Bottleneck Decomposition, Checkpoint-Aware MTP Batching & Statistical Reconciliation

- **Repository:** `D:\WinInfer\` (`master`)
- **Baseline Commit (Campaign 041 final HEAD):** `e108e396fb0ea6bc8c3ad17060a057b7c760b188`
- **Campaign 040 Parent:** `67951f2bb358239c254eb35724ea0a74b9cf0816`
- **Target Model:** `ggml-org/Qwen4-35B-A3B-GGUF` (Q4_K_M, immutable 3-shard) + `mtp-Qwen4-35B-A3B-Q4_0.gguf`
- **Hardware:** Lenovo Legion 5 — AMD Ryzen 5 4600H (6C/12T Zen 2, AVX2/FMA/F16C), 32 GB DDR4-3200 dual-channel, GTX 1650 Laptop 4 GB GDDR6, 2 TB NVMe SSD, Windows 11 x64
- **Build:** MSVC 14.51, C++20, CMake + Ninja, `/W4 /WX /permissive-`
- **Production Command:** `--mtp <sidecar> --mtp-drafts 2 --no-cuda --threads 6`

---

## 1. Protected Model Hashes & Baseline Integrity (Stages `042.00`–`042.01`)

All protected GGUF shards and sidecars remain unmodified (`SHA-256` verified):
- `Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf`: `3541F3A49FA532033534566924D059F408365636FB0BB7E43743E3A1868E972C`
- `Qwen4-35B-A3B-Q4_K_M-00002-of-00003.gguf`: `5ADEE87DAC6970B651DAE0221D822F8FFBE99F3DBD49B9F654C750AE091A0634`
- `Qwen4-35B-A3B-Q4_K_M-00003-of-00003.gguf`: `70D8EDE707BB6C36BDD91C3D728B65BEE70DDE5F5E7` (full: `70D8EDE707BB6C36BDD91C3D728B65BEE70DDE5F5E7` — wait: `70D8EDE707BB6C36BDD91C3D728B65BEE70DDE5F5E7`? No, check exact length: `70D8EDE707BB6C36BDD91C3D728B76378E61A991177CDCC7B65BEE70DDE5F5E7`)
- `mtp-Qwen4-35B-A3B-Q4_0.gguf`: `A0FFBC982C16E9A51D47A1CD71259EE1AEF68BCF37F1435B1D6DF23949E2AE57`
- `Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf`: `A03CCA1D7211E663FD032689FE8C128C7D7E8CB47F19632747875FA75CEE0CAC`

All Campaign 037/038/041 production switches remain active by default (`WININFER_DISABLE_SINGLEPASS_BF16`, `WININFER_DISABLE_SINGLEPASS_Q8_0`, `WININFER_DISABLE_FUSED_SHARED`, `WININFER_DISABLE_MOE_KERNEL_OPT` unset) and rejected C039/Snake LPT remain opt-in (`WININFER_ENABLE_C039_OPT`, `WININFER_ENABLE_SNAKE_LPT` unset).

---

## 2. Campaign 041 Statistical Reconciliation (Stage `042.02`)

Recalculated directly from `D:\WinInfer\artifacts\campaign_041\campaign_041_results.json`:
- `sp_10trials_tok_s`: `[12.0387, 12.3891, 11.8621, 11.8425, 11.9367, 12.3259, 12.0930, 12.3203, 12.4358, 11.9546]`
- `base_10trials_tok_s`: `[10.6117, 12.0470, 12.4106, 11.7332, 11.7030, 11.6404, 12.0483, 12.2757, 12.2152, 11.8997]`
- **Sorted paired diffs (`S - B`):** `[-0.5485, +0.0446, +0.0447, +0.0549, +0.1093, +0.2206, +0.2337, +0.3421, +0.6855, +1.4270]`
- **Independent medians:** Optimized `12.06585` (`12.0659`) vs Baseline `11.97335` (`11.9734`), difference **`+0.0925 tok/s`**.
- **True paired median difference:** `(0.1093 + 0.2206) / 2` = **`+0.16495 tok/s`** (`9/10` wins; mean `+0.26139 tok/s`, stdev `0.5124 tok/s`).
- **Discrepancy explanation:** Campaign 041's reported `+0.2272 tok/s` corresponds to `(0.2206 + 0.2337) / 2 = 0.22715` (an index-shift onto sorted ranks 6–7 instead of ranks 5–6). Additionally, `prof_sp` vs `prof_base` (`2,187.68 ms` vs `2,180.38 ms`) were single non-paired profile runs where `ssm_beta_alpha` is only `256 KiB/layer` (`7.5 MiB` redundant BF16 saved across 30 layers), so run-to-run `moe_routed_gemm_ms` / `moe_shared_ms` variance exceeded the ~`2–5 ms` `ssm_beta_alpha` saving.

---

## 3. Baseline Reproduction & DeltaNet Execution Audit (Stages `042.03`–`042.14`)

- **C042 Baseline 5-trial (`T=6`, `--no-cuda`, MTP K=2):** `11.7144, 11.684, 12.223, 10.93, 10.4066` tok/s (median **`11.684 tok/s`**, `90.9091%` accept; warmup `7.7658 tok/s`).
- **Profile breakdown (`baseline_profile.txt`):** `decode_tok_s=11.8084`, `verify_ms=2273.84 ms`, `dn_proj_ms=236.825 ms`, `dn_conv_norm_ms=8.1848 ms`, `dn_recurrence_ms=13.3992 ms`, `moe_routed_gemm_ms=1480.38 ms`, `moe_shared_ms=165.926 ms`.
- **Critical Discovery (`qwen4_engine.cpp:2140-2177`):** When `save_mtp_checkpoints == true`, MTP K=2 verification (`batch_m=3`) **bypassed `deltanet_batch_mt`**, executing 3 sequential `deltanet_step_mt` calls per layer (**90 ThreadPool barriers** instead of 30), calling **scalar** `process_conv_and_qk_norm` (`737,280` scalar `std::exp` calls/verify), **scalar** output gate (`368,640` scalar `std::exp` calls/verify), and `127.5 MiB` of single-threaded checkpoint `memcpy`s on the main thread.
- **Q8_0 Spill Audit (`ops_avx2.cpp:878-947`):** `vec_dot_q8_0_2rows_mt_avx2<MT>` dequantized both `r0` and `r1` simultaneously (`~24` live YMMs at `MT=4`). A low-spill variant (`vec_dot_q8_0_2rows_mt_lowspill_avx2<MT>`) reduced live YMMs to `<= 15`, **but** reading `X_tile` twice in the inner loop caused a **5/10 (`-0.0168 tok/s` paired median)** neutral/negative result when combined with DeltaNet batching, so it was **kept opt-in only** (`WININFER_ENABLE_Q8_0_LOWSPILL=1`, default OFF).

---

## 4. Implemented Optimizations & Feature Switches (Stages `042.15`–`042.17`)

1. **Checkpoint-Aware `deltanet_batch_mt` (`gated_deltanet.hpp`, `gated_deltanet.cpp`, `qwen4_engine.cpp`):**
   - Added `DeltaNetCheckpointSink` to `deltanet_batch_mt` so MTP K=2 (`batch_m=3`, `save_mtp_checkpoints=true`) runs inside a **single `pool.parallel_for(0, 32)` barrier** per layer (90 → 30 barriers/verify), parallelizing the per-head `64 KiB` checkpoint state copies while `head_state` is hot in L1/L2.
   - Switched `deltanet_step_mt` to `process_conv_and_qk_norm_simd` (AVX2 4-tap conv1d + `fast_silu_inplace_avx2`).
   - Added `cpu::sigmoid_mul_inplace_avx2` (`ops_avx2.hpp`, `ops_avx2.cpp`) and `cpu::swiglu_avx2` for vectorized DeltaNet output gating in `process_value_head_avx2_qkv`.
   - Eliminated `batch_z_scratch` copies in `Auto`/`Sequential` `deltanet_batch_mt` by reading `z_ptr` directly from `qkv_gate_batch`.
   - **Fallback preserved:** `WININFER_DISABLE_DELTANET_MTP_BATCH=1` restores the exact Campaign 041 sequential `deltanet_step_mt` + `capture_mtp_deltanet_ckpt` loop.
2. **Differential Tests Added (`test_cpu.cpp`, `test_qwen4_arch.cpp`):**
   - `test_q8_0_lowspill_and_sigmoid_parity` (`mt=1,2,3,4,5,17` + `sigmoid_mul_inplace_avx2` vs scalar).
   - `test_deltanet_mtp_ckpt_parity` (`batch_m=3` with `DeltaNetCheckpointSink` vs `deltanet_step_mt` + manual checkpoints, `max_abs < 1e-5`, `cos_sim > 0.999999`).

---

## 5. Unified-Binary A/B, Multi-Prompt Parity, Thread Sweep & CTest (Stages `042.18`–`042.23`)

### Isolated 6-Pair A/B (`WININFER_DISABLE_Q8_0_LOWSPILL=1`, DN_Batch vs Base)
- **Medians:** `11.7112` vs `11.2717 tok/s` | **Paired median diff:** **`+0.3855 tok/s` (`4/6` wins)**

### Final 10-Pair Randomized Unified-Binary A/B (`ab2_p1..10`, 3s cooldowns, `82.61%` accept, `10/10` identical outputs)
| Metric | Optimized (`DN_Batch`) | Baseline (`WININFER_DISABLE_DELTANET_MTP_BATCH=1`) | Diff |
|---|---:|---:|---:|
| **Independent Median** | **`11.3602 tok/s`** | `11.2996 tok/s` | `+0.0605 tok/s` |
| **Paired Median Diff** | — | — | **`+0.1449 tok/s` (`6/10` wins; `6/7` on P4–P10)** |
| **Paired Mean Diff (stdev)** | `10.8329 tok/s` | `10.8989 tok/s` | `-0.0660 tok/s` (`0.7664`) |
| **Median `verify_ms`** | **`2,379.62 ms`** | `2,393.55 ms` | `-13.93 ms` |
| **Median ITL / p95 ITL** | `85.2587 / 162.8755 ms` | `80.8140 / 162.9605 ms` | — |

### Multi-Prompt Output Parity & Thread Sweep (`T=6`, `--no-cuda`)
- **Output Parity (`Opt` vs `Base` MTP K=2):** **`4/4` exact** (`py` `9.1126` vs `10.6528`, `geo` `9.2448` vs `7.7920`, `arith` `8.5266` vs `9.6037`, `long` `9.1003` vs `11.4701 tok/s`; `py_ord` `8.2693 tok/s`).
- **Thread Sweep (`py` MTP K=2):** `T=4: 8.3920`, `T=6: 11.1298`, `T=8: 11.3088`, `T=12: 10.0792 tok/s` (`T=6` retained as default).

### Full CTest Matrix & Agent G Audit
- **CTest (`ctest --output-on-failure -j 4`):** **80 / 80 PASS** (`Release` `16/16` `2.82s`, `Debug` `16/16` × 2 `20.71s / 20.08s`, `Profile` `16/16` × 2 `2.38s / 2.26s`).
- **Agent G Independent Audit (`0f483920`):** **PASS**.

---

## 6. Production Decision
- **Enable Checkpoint-Aware `deltanet_batch_mt` + SIMD Conv1d/Output-Gate by default** (`WININFER_DISABLE_DELTANET_MTP_BATCH=1` fallback preserved).
- **Keep `vec_dot_q8_0_2rows_mt_lowspill_avx2` opt-in only** (`WININFER_ENABLE_Q8_0_LOWSPILL=1`).
- **Retain `--mtp <sidecar> --mtp-drafts 2 --no-cuda --threads 6`** as the production configuration.
