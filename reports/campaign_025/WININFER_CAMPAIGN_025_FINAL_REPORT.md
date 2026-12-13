# WININFER CAMPAIGN 025 — FINAL REPORT
## Full Committed Context-KV History, Acceptance Recovery & Python Token-4 Resolution

- **Campaign:** `025` (`025.00`–`025.24`)
- **Repository:** `D:\WinInfer\` (branch `master`)
- **Baseline Commit (Campaign 024 HEAD):** `2fb98d50eeca51abf94fe886a1c8e733540685df`
- **Parent (Campaign 023):** `3c41019c29de9a5b4d24eca2c1f0edd3cd32737c`
- **Reference Source:** `sgl-project/sglang@c19e9c7d19a873498c4fee1d789596c1a2b6e6f0`
- **Adapter Provenance:** `RadixArk/Qwen4-35B-A3B-Dflash2@162f0a55c9d0649a91eaf7d4514df15f6c5c95c8`
- **Functional Decision:** **`PASS` (opt-in)** — full context-KV history works, 3/3 prompts match ordinary & MTP K=2 identically, 1 full 7-draft block accepted with zero rollback.
- **Performance Decision:** **`EXPERIMENTAL`** — **`2.21×` faster than Campaign 024 (`5.928 tok/s`, `34.38%` accept)**, but still behind **MTP K=2 (`9.374 tok/s`, `64.29%` accept)** and **Ordinary (`9.796 tok/s`)**. **MTP K=2 remains the production default and fallback.**

---

## 1. What Was Fixed

1. **Full committed sliding-window context KV (`kKvCap = 2048`):**
   - Added `DFlash2Engine::append_context_kv()`, `truncate_context_kv()`, and `committed_ctx_len()` in [dflash2_engine.hpp](file:///D:/WinInfer/source/include/wininfer/dflash2/dflash2_engine.hpp) / [dflash2_engine.cpp](file:///D:/WinInfer/source/src/dflash2/dflash2_engine.cpp).
   - Wired batched `hc_mixed_attn` capture (`layer_in_batch_` at `{19, 23, 27, 31, 35}`) in [qwen4_engine.cpp](file:///D:/WinInfer/source/src/runtime/qwen4_engine.cpp) for **all prompt prefill chunks** and **only the accepted prefix (`1 + acc`)** after each speculative verification block. Rejected suffixes are **never** committed.
   - Added clean request-start `reset_kv()` before prefill so requests never leak stale context.
2. **Python token-4 divergence resolved:**
   - All three fresh runs (`py_ordinary`, `py_mtp_k2`, `py_dflash2_v3`) produced the **exact same 32-token output** (`"<think>The user is asking for a simple Python function..."`). The Campaign 024 `"wants"` vs `"is"` difference was a near-tie floating-point/thread reduction flip across process runs, not a rollback defect.

---

## 2. Acceptance & Throughput Recovery (C023 → C024 → C025)

| Prompt | C023 (Anchor Reuse) | C024 (No History KV) | **C025 (Full Context-KV!)** | Gain vs C024 | Match |
|---|---:|---:|---:|---:|---:|
| **Arithmetic** (24) | `0/65` (`0.00%`) / `1.61 tok/s` | `1/62` (`1.61%`) / `1.69 tok/s` | **`3/56` (`5.36%`) / `2.374 tok/s`** | **`1.40×` speed, `3.3×` accept** | **EXACT** |
| **Geography** (16) | `1/70` (`1.43%`) / `2.49 tok/s` | `1/70` (`1.43%`) / `2.17 tok/s` | **`9/39` (`23.08%`) / `4.551 tok/s`** | **`2.10×` speed, `16.1×` accept** | **EXACT** |
| **Python** (32) | *(not run)* | `8/138` (`5.80%`) / `2.68 tok/s` | **`22/64` (`34.38%`) / `5.928 tok/s`** | **`2.21×` speed, `5.9×` accept** | **EXACT** |

### Fresh Python 3-Way Comparison (`threads=6`, `max_tokens=32`, `Release CUDA ON`)

| Mode | `decode_tok_s` | `median_itl_ms` | Accept Rate | Draft / `lm_head` / Verify (ms) | `peak_ram_mb` | `peak_vram_mb` | Log |
|---|---:|---:|---:|---|---:|---:|---|
| **Ordinary** | **`9.796`** | `102.21` | — | — | `9,252` | `2,292` | [py_ordinary.txt](file:///D:/WinInfer/benchmarks/campaign_025/py_ordinary.txt) |
| **MTP K=2** | `9.374` | **`79.17`** | **`18/28` (`64.29%`)** | `306.8 / — / 3,032.5` | `10,342` | `2,088` | [py_mtp_k2.txt](file:///D:/WinInfer/benchmarks/campaign_025/py_mtp_k2.txt) |
| **DFlash2 v3** | `5.928` | `91.13` | `22/64` (`34.38%`, **1 full block 0-rollback**) | `324.0 / 433.9 / 4,544.3` | `10,938` | `2,292` | [py_dflash2_v3.txt](file:///D:/WinInfer/benchmarks/campaign_025/py_dflash2_v3.txt) |

---

## 3. CTest Certification (All 3 Configs, 16/16 Each, 0 Flakes)

| Configuration | Result | Wall Time | Log |
|---|---|---:|---|
| Release (CUDA ON, `/W4 /WX /permissive-`) | **16/16 PASS** | `2.61 s` | [ctest_release.txt](file:///D:/WinInfer/benchmarks/campaign_025/ctest_release.txt) |
| Debug (CUDA ON, `/W4 /WX /permissive-`) | **16/16 PASS** | `21.16 s` | [ctest_debug.txt](file:///D:/WinInfer/benchmarks/campaign_025/ctest_debug.txt) |
| Profile (CPU-only, `/W4 /WX /permissive-`) | **16/16 PASS** | `2.40 s` | [ctest_profile.txt](file:///D:/WinInfer/benchmarks/campaign_025/ctest_profile.txt) |

---

## 4. Integrity & Next Steps

- Protected hashes unchanged (`Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf` `a03cca1d...`, `mtp-Qwen4-35B-A3B-Q4_0.gguf` `a0ffbc98...`), zero `llama.cpp`/`ggml` runtime dependencies, all artifacts under `D:\WinInfer\`.
- **Keep MTP K=2 as production default and fallback.** DFlash2 stays opt-in (`--dflash2-model ... --dflash2-speculative`).
- **Highest-leverage next optimization (if pursuing DFlash2 speed further):** adaptive block width (`K=2..4` instead of always `7` drafts) + batched `target_verify` acceleration (`454.4 ms/blk` currently dominates **86%** of total block time!).
