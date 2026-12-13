# WININFER CAMPAIGN 022 — FINAL REPORT
## Live `Qwen4Engine` DFlash2 Integration, Opt-In CLI & Controlled 40-Layer Benchmark

- **Campaign:** `022` (`022.00`–`022.24`)
- **Repository:** `D:\WinInfer\` (branch `master`)
- **Baseline Commit (Campaign 021 HEAD):** `e2e085528d422518530b167cf5e15ba4fdfa19e5`
- **Parent Commit (Campaign 020):** `ecbf99705621398fdd977f3a1166e54bdb9b46af`
- **Reference Source:** `sgl-project/sglang@c19e9c7d19a873498c4fee1d789596c1a2b6e6f0`
- **Adapter Provenance:** `RadixArk/Qwen4-35B-A3B-Dflash2@162f0a55c9d0649a91eaf7d4514df15f6c5c95c8`
- **Draft Artifact:** `D:\WinInfer\models\dflash2\Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf` (`240,356,608` bytes, SHA-256 `a03cca1d7211e663fd032689fe8c128c7d7e8cb47f19632747875fa75cee0cac`)
- **Decision:** **`EXPERIMENTAL`** — **MTP K=2 remains the production default and fallback.**

---

## 1. Executive Summary

Campaign 022 wired the Campaign 021 `DFlash2Engine` and `DFlash2FeatureCapture` directly into the live 40-layer **`Qwen4Engine::generate()`** runtime behind explicit opt-in CLI flags (`--dflash2-model <path>` and `--dflash2-threads <N>`, default `6`). On the genuine `Qwen4-35B-A3B-Q4_K_M` three-shard model, live `hc_mixed_attn` feature capture completed at all five target layers `{19, 23, 27, 31, 35}` (`hc_capture_complete=true`), real-weight `DFlash2Engine::forward_block()` executed with **zero VRAM increase** (`2,292 MB`), and missing-model failure safety exited cleanly with code `1` and an explicit `IoError`.

**Critical 6T vs 12T live finding:** Although **12 threads** won the isolated Campaign 021 best-of-3 microbenchmark (`23.115 ms` vs `27.170 ms`), **6 threads beat 12 threads by `34.5%` on the live interleaved 40-layer target model** (`10.88 ms/block` vs `16.60 ms/block`). Retaining `--dflash2-threads 6` as the default is validated by real measurements.

**Important scope honesty:** The live `--dflash2-model` integration currently runs **live-tap diagnostic mode** (real target `hc_mixed_attn` capture + real-weight `DFlash2Engine::forward_block` interleaved with target-authoritative ordinary decoding). Full 8-token target speculative commit/rollback with live target KV + DeltaNet byte-level state diffing remains deferred; therefore, **MTP K=2 remains the production default and fallback**.

---

## 2. Files Modified

- [CMakeLists.txt](file:///D:/WinInfer/source/CMakeLists.txt) — Moved `wininfer_dflash2` above `wininfer_runtime` and linked it cleanly (zero circular dependencies).
- [qwen4_engine.hpp](file:///D:/WinInfer/source/include/wininfer/runtime/qwen4_engine.hpp) — Added opt-in `dflash2_model_path` / `dflash2_threads` in `EngineConfig`, `dflash2_*` telemetry in `GenerationStats`, and private `DFlash2Engine` / `DFlash2FeatureCapture` members.
- [qwen4_engine.cpp](file:///D:/WinInfer/source/src/runtime/qwen4_engine.cpp) — Loaded `DFlash2Engine` on opt-in, captured exact single-token `hc_mixed_attn` at `{19,23,27,31,35}` (`qwen4_engine.cpp:1610`), reset capture/KV per request, and executed live-tap `forward_block()` while preserving ordinary/MTP paths unchanged. (Removed 2 unintended lambda matches before building.)
- [main.cpp](file:///D:/WinInfer/source/src/cli/main.cpp) — Added `--dflash2-model <path>`, `--dflash2-threads <N>`, and DFlash2 diagnostics printout.

---

## 3. Live 40-Layer Qwen4-35B-A3B-Q4_K_M Measurements

Prompt: `"What is 2 + 2? Answer concisely."` (`prompt_tokens=22`, `--max-tokens 24`, `--threads 6`).

| Mode | Output | Match vs Ordinary | `decode_tok_s` | `median_itl_ms` | `peak_ram_mb` | `peak_vram_mb` | Live Draft / MTP Telemetry | Log |
|---|---|---:|---:|---:|---:|---:|---|---|
| **Ordinary (6T, cmd)** | `<think>We need answer concise. 4.</think>4` | Baseline | **`8.737`** | **`114.94`** | `8,423` | `2,292` | — | [live_ordinary_cmd.txt](file:///D:/WinInfer/benchmarks/campaign_022/live_ordinary_cmd.txt) |
| **DFlash2 live-tap (6T)** | `<think>We need answer concise. 2+2=4.</think>4` | *(earlier run)* | `6.336` | `139.23` | `8,832` | `2,292` | `hc_capture_complete=true`, `15 blk`, `163.14 ms` (**`10.88 ms/blk`**) | [live_dflash2_6t.txt](file:///D:/WinInfer/benchmarks/campaign_022/live_dflash2_6t.txt) |
| **DFlash2 live-tap (12T, cmd)** | `<think>We need answer concise. 4.</think>4` | **EXACT** | `7.297` | `136.30` | `8,635` | `2,292` | `hc_capture_complete=true`, `11 blk`, `182.57 ms` (**`16.60 ms/blk`**) | [live_dflash2_12t.txt](file:///D:/WinInfer/benchmarks/campaign_022/live_dflash2_12t.txt) |
| **MTP K=2 (6T, cmd)** | `<think>We need answer concise. 4.</think>4` | **EXACT** | `5.867` | `154.14` | `9,464` | `2,088` | `accept=54.5%` (`6/11`), `draft=121.36 ms`, `verify=1,722.2 ms` | [live_mtp_k2.txt](file:///D:/WinInfer/benchmarks/campaign_022/live_mtp_k2.txt) |
| **Missing `--dflash2-model`** | Clean exit code `1` | **PASS** | — | — | — | — | `IoError: DFlash2 load failed` | [live_dflash2_fail.txt](file:///D:/WinInfer/benchmarks/campaign_022/live_dflash2_fail.txt) |

---

## 4. CTest Certification (All 3 Configs, 16/16 Each, 0 Flakes)

| Configuration | Result | Wall Time | Log |
|---|---|---:|---|
| Release (CUDA ON, `/W4 /WX /permissive-`) | **16/16 PASS** | `2.88 s` | [ctest_release.txt](file:///D:/WinInfer/benchmarks/campaign_022/ctest_release.txt) |
| Debug (CUDA ON, `/W4 /WX /permissive-`) | **16/16 PASS** | `21.25 s` | [ctest_debug.txt](file:///D:/WinInfer/benchmarks/campaign_022/ctest_debug.txt) |
| Profile (CPU-only, `/W4 /WX /permissive-`) | **16/16 PASS** | `2.81 s` | [ctest_profile.txt](file:///D:/WinInfer/benchmarks/campaign_022/ctest_profile.txt) |

---

## 5. Integrity, Independence & Deferred Work

- Protected hashes unchanged (`Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf` `a03cca1d...`, `mtp-Qwen4-35B-A3B-Q4_0.gguf` `a0ffbc98...`), target shards untouched.
- Zero `llama.cpp` / `ggml` runtime dependencies. All artifacts under `D:\WinInfer\`.
- **Deferred work:** Replace live-tap diagnostic mode with full 8-token target speculative commit/rollback (reusing `allocate_mtp_checkpoints` / `restore_mtp_checkpoint`), add live target KV + DeltaNet byte-level state comparison harness across multi-prompt suites, and benchmark full speculative acceptance rates.
