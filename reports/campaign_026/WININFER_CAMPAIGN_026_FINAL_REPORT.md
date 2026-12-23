# WININFER CAMPAIGN 026 — FINAL REPORT
## Adaptive DFlash2 Block Width (`{2, 3, 4}` vs `7`), Verification Breakdown & Break-Even

- **Campaign:** `026` (`026.00`–`026.24`)
- **Repository:** `D:\WinInfer\` (branch `master`)
- **Baseline Commit (Campaign 025 HEAD):** `c615dda20b4338bcfa7274c769d440d6b14fd038`
- **Parent (Campaign 024):** `2fb98d50eeca51abf94fe886a1c8e733540685df`
- **Reference Source:** `sgl-project/sglang@c19e9c7d19a873498c4fee1d789596c1a2b6e6f0`
- **Functional Decision:** **`PASS` (opt-in)** — fixed widths `2, 3, 4, 7` and causal EMA-adaptive `{2, 3, 4}` implemented cleanly via `--dflash2-width <0|1..7>`, zero future-token leakage.
- **Performance Decision:** **`EXPERIMENTAL` (opt-in only)** — **`adaptive` (`7.952 tok/s`, `54.29%` accept) beat every fixed width (`w2..w7`)**, slashing `lm_head` cost by `60%` and `verify` cost by `17.3%` vs `w7`. **MTP K=2 (`10.643 tok/s`, `90.91%` accept) remains the production default and fallback.**

---

## 1. Changes Implemented

- [qwen4_engine.hpp](file:///D:/WinInfer/source/include/wininfer/runtime/qwen4_engine.hpp): Added `EngineConfig::dflash2_draft_width` (`7` default, `0` = causal EMA-adaptive `{2, 3, 4}`), `GenerationStats::dflash2_width_cfg`, and `dflash2_commit_rollback_ms`.
- [qwen4_engine.cpp](file:///D:/WinInfer/source/src/runtime/qwen4_engine.cpp): Implemented fixed width clamping (`1..7`) and causal EMA adaptive width selection (`ema >= 0.70 -> 4`, `ema >= 0.45 -> 3`, else `2`), plus `commit_rollback_ms` timing around `restore_mtp_checkpoint` + `append_context_kv`.
- [main.cpp](file:///D:/WinInfer/source/src/cli/main.cpp): Added `--dflash2-width <0|1..7>` and updated diagnostics printout.

---

## 2. Controlled 7-Way Python Benchmark (`max_tokens=32`, `threads=6`, `Release CUDA ON`)

| Mode | `decode_tok_s` | `median_itl_ms` | `p95_itl_ms` | Drafts / Accepted | Accept Rate | Blocks / Rollbacks | Draft / `lm_head` / Verify / Commit (ms) | Peak RAM | Log |
|---|---:|---:|---:|---:|---:|---:|---|---:|---|
| **MTP K=2 (default)** | **`10.643`** | **`86.11`** | **`104.69`** | `22 / 20` | **`90.91%`** | `11 / —` | `252.9 / — / 2,659.6 / —` | `10,045 MB` | [py_mtp_k2.txt](file:///D:/WinInfer/benchmarks/campaign_026/py_mtp_k2.txt) |
| **Ordinary** | `9.670` | `105.46` | `121.20` | — | — | — | — | `9,263 MB` | [py_ordinary.txt](file:///D:/WinInfer/benchmarks/campaign_026/py_ordinary.txt) |
| **DFlash2 `adaptive`** | **`7.952`** | `93.89` | `326.92` | `35 / 19` | **`54.29%`** | `13 / 8` | `213.8 / 168.5 / 3,527.9 / 98.0` | `10,435 MB` | [py_df_adaptive.txt](file:///D:/WinInfer/benchmarks/campaign_026/py_df_adaptive.txt) |
| **DFlash2 `w3`** | `7.607` | `98.85` | `313.97` | `37 / 19` | `51.35%` | `13 / 8` | `207.9 / 187.4 / 3,724.7 / 70.9` | `10,573 MB` | [py_df_w3.txt](file:///D:/WinInfer/benchmarks/campaign_026/py_df_w3.txt) |
| **DFlash2 `w2`** | `7.281` | `98.02` | `290.03` | `31 / 16` | `51.61%` | `16 / 8` | `208.5 / 175.1 / 3,919.0 / 76.5` | `10,458 MB` | [py_df_w2.txt](file:///D:/WinInfer/benchmarks/campaign_026/py_df_w2.txt) |
| **DFlash2 `w4`** | `6.947` | **`83.80`** | `388.79` | `43 / 21` | `48.84%` | `11 / 7` | `221.5 / 183.4 / 4,123.0 / 61.3` | `10,583 MB` | [py_df_w4.txt](file:///D:/WinInfer/benchmarks/campaign_026/py_df_w4.txt) |
| **DFlash2 `w7`** | `6.283` | `84.21` | `525.55` | `64 / 22` | `34.38%` | `10 / 9` | `309.8 / 421.9 / 4,266.5 / 75.4` | `10,891 MB` | [py_df_w7.txt](file:///D:/WinInfer/benchmarks/campaign_026/py_df_w7.txt) |

### Full DFlash2 Engineering Arc (C023 → C026, Python)

| Campaign | Change | Accept Rate | Decode tok/s | Speedup vs C024 |
|---|---|---:|---:|---:|
| C023 | Anchor-logit reuse (arith/geo) | `0.0%–1.4%` | `1.61–2.49` | — |
| C024 | 8-pos masked-input + shared `lm_head` | `5.80%` | `2.678` | `1.00×` |
| C025 | Full committed context-KV history (`w7`) | `34.38%` | `5.928` | `2.21×` |
| **C026** | **Causal EMA-adaptive width `{2, 3, 4}`** | **`54.29%`** | **`7.952`** | **`2.97×`** |

---

## 3. CTest Certification (All 3 Configs, 16/16 Each, 0 Flakes)

| Configuration | Result | Wall Time | Log |
|---|---|---:|---|
| Release (CUDA ON, `/W4 /WX /permissive-`) | **16/16 PASS** | `2.59 s` | [ctest_release.txt](file:///D:/WinInfer/benchmarks/campaign_026/ctest_release.txt) |
| Debug (CUDA ON, `/W4 /WX /permissive-`) | **16/16 PASS** | `20.73 s` | [ctest_debug.txt](file:///D:/WinInfer/benchmarks/campaign_026/ctest_debug.txt) |
| Profile (CPU-only, `/W4 /WX /permissive-`) | **16/16 PASS** | `2.77 s` | [ctest_profile.txt](file:///D:/WinInfer/benchmarks/campaign_026/ctest_profile.txt) |

---

## 4. Integrity & Production Decision

- Protected hashes unchanged (`Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf` `a03cca1d...`, `mtp-Qwen4-35B-A3B-Q4_0.gguf` `a0ffbc98...`), zero `llama.cpp`/`ggml` runtime dependencies, all artifacts under `D:\WinInfer\`.
- **Note on Python near-tie phrasing:** Across the 7 separate process runs, near-tie token 4/11/19 phrasing varied slightly (`"wants"`/`"is asking for"`, `"code"`/`"solution"`) due to non-deterministic FP/thread reduction order, while all 7 runs produced clean, coherent Python thinking text.
- **Production default remains MTP K=2 (`10.643 tok/s`, `90.91%` accept, `2,088 MB` VRAM).**
