# WININFER CAMPAIGN 024 — FINAL REPORT
## Full 8-Position Masked-Input DFlash2, Shared Target `lm_head` & 3-Prompt Certification

- **Campaign:** `024` (`024.00`–`024.24`)
- **Repository:** `D:\WinInfer\` (branch `master`)
- **Baseline Commit (Campaign 023 HEAD):** `3c41019c29de9a5b4d24eca2c1f0edd3cd32737c`
- **Parent (Campaign 022):** `aa48c899f2526dc8928bc353c89c327ad4242057`
- **Reference Source:** `sgl-project/sglang@c19e9c7d19a873498c4fee1d789596c1a2b6e6f0`
- **Adapter Provenance:** `RadixArk/Qwen4-35B-A3B-Dflash2@162f0a55c9d0649a91eaf7d4514df15f6c5c95c8`
- **Decision:** **`EXPERIMENTAL` (opt-in only) — `REJECT` for production default.** **MTP K=2 wins every prompt decisively (`8.86–9.61 tok/s`, `76.0%–83.3%` acceptance, 3/3 exact match).**

---

## 1. Root Causes Confirmed from Pinned SGLang Reference

Inspecting `D:\WinInfer\research\campaign_019\dflash.py` confirmed **two** defects in Campaign 023:
1. **`dflash.py:1408–1460`:** Draft query residual stream must come from target `token_embd([anchor, MASK(248077)...])`, while `fc(hc_features)` + `enc.output_norm` conditions the draft layers' KV cache (`write_context_kv`).
2. **`dflash.py:1929–1951`:** `compute_candidates(hidden)` must project **each draft position's hidden state** through the target **shared `lm_head` (`output.weight`)** instead of reusing anchor-position logits.

Both were fixed in [dflash2_engine.hpp](file:///D:/WinInfer/source/include/wininfer/dflash2/dflash2_engine.hpp), [dflash2_engine.cpp](file:///D:/WinInfer/source/src/dflash2/dflash2_engine.cpp), [qwen4_engine.hpp](file:///D:/WinInfer/source/include/wininfer/runtime/qwen4_engine.hpp), [qwen4_engine.cpp](file:///D:/WinInfer/source/src/runtime/qwen4_engine.cpp), and [main.cpp](file:///D:/WinInfer/source/src/cli/main.cpp).

---

## 2. Controlled 3-Prompt 3-Way Benchmark (`threads=6`, `Release CUDA ON`)

| Prompt | Mode | Exact Match | `decode_tok_s` | `median_itl_ms` | Accept Rate | Draft / `lm_head` / Verify (ms) | Log |
|---|---|---:|---:|---:|---:|---|---|
| **Arithmetic** (24) | Ordinary | Baseline | `8.114` | `118.75` | — | — | [arith_ordinary.txt](file:///D:/WinInfer/benchmarks/campaign_024/arith_ordinary.txt) |
| **Arithmetic** (24) | **MTP K=2** | **EXACT** | **`8.860`** | **`88.50`** | **`7/9` (`77.8%`)** | `92.8 / — / 1,128.6` | [arith_mtp_k2.txt](file:///D:/WinInfer/benchmarks/campaign_024/arith_mtp_k2.txt) |
| **Arithmetic** (24) | DFlash2 v2 | **EXACT** | `1.693` | `686.11` | `1/62` (`1.61%`) | `274.9 / 423.3 / 5,622.2` | [arith_dflash2_v2.txt](file:///D:/WinInfer/benchmarks/campaign_024/arith_dflash2_v2.txt) |
| **Geography** (16) | Ordinary | Baseline | `8.485` | `133.29` | — | — | [geo_ordinary.txt](file:///D:/WinInfer/benchmarks/campaign_024/geo_ordinary.txt) |
| **Geography** (16) | **MTP K=2** | **EXACT** | **`9.473`** | **`87.08`** | **`10/12` (`83.3%`)** | `128.5 / — / 1,530.6` | [geo_mtp_k2.txt](file:///D:/WinInfer/benchmarks/campaign_024/geo_mtp_k2.txt) |
| **Geography** (16) | DFlash2 v2 | **EXACT** | `2.170` | `535.69` | `1/70` (`1.43%`) | `380.6 / 454.9 / 6,329.0` | [geo_dflash2_v2.txt](file:///D:/WinInfer/benchmarks/campaign_024/geo_dflash2_v2.txt) |
| **Python** (32) | Ordinary | Baseline | `7.967` | `121.70` | — | — | [py_ordinary.txt](file:///D:/WinInfer/benchmarks/campaign_024/py_ordinary.txt) |
| **Python** (32) | **MTP K=2** | **EXACT** | **`9.613`** | **`84.35`** | **`19/25` (`76.0%`)** | `264.4 / — / 2,999.9` | [py_mtp_k2.txt](file:///D:/WinInfer/benchmarks/campaign_024/py_mtp_k2.txt) |
| **Python** (32) | DFlash2 v2 | **DIFF** (`"is"` vs `"wants"` at tok 4) | `2.678` | `408.63` | `8/138` (`5.80%`) | `660.1 / 896.6 / 10,108.7` | [py_dflash2_v2.txt](file:///D:/WinInfer/benchmarks/campaign_024/py_dflash2_v2.txt) |

### Measured Per-Block Cost & Break-Even (Python, 22 Blocks, Width 8)

- `draft_ms`: **`30.01 ms/block`** (`660.14 / 22`)
- `lm_head_ms` (7 rows × `248,320` vocab): **`40.75 ms/block`** (`896.59 / 22`)
- `verify_ms` (8-tok 40-layer Qwen4 target): **`459.49 ms/block`** (`10,108.7 / 22`)
- **Total measured block cost:** **`530.25 ms/block`**
- **Break-even vs MTP K=2 (`9.61 tok/s`, `104.0 ms/tok`):** requires **`≥ 5.10` accepted tokens per 7-draft block (`72.8%` acceptance)** — vs **`5.80%`** observed!

### Remaining Root Causes (Honest Disclosure)

1. **Acceptance (`1.4%–5.8%`):** Only the single latest anchor `ctx_norm` row is written to the draft KV cache; the full committed prompt history's `ctx_norm` KV rows are not yet accumulated into the draft sliding window.
2. **Python token-4 divergence (`"is"` vs `"wants"`):** First divergence occurred between 8-token batched verification and 1-token ordinary decode on a near-tie logit (either FP reduction order difference or subtle post-rollback state mismatch). Reported as **FAIL** for Gate B on Python.

---

## 3. CTest Certification (All 3 Configs, 16/16 Each, 0 Flakes)

| Configuration | Result | Wall Time | Log |
|---|---|---:|---|
| Release (CUDA ON, `/W4 /WX /permissive-`) | **16/16 PASS** | `2.91 s` | [ctest_release.txt](file:///D:/WinInfer/benchmarks/campaign_024/ctest_release.txt) |
| Debug (CUDA ON, `/W4 /WX /permissive-`) | **16/16 PASS** | `21.42 s` | [ctest_debug.txt](file:///D:/WinInfer/benchmarks/campaign_024/ctest_debug.txt) |
| Profile (CPU-only, `/W4 /WX /permissive-`) | **16/16 PASS** | `2.69 s` | [ctest_profile.txt](file:///D:/WinInfer/benchmarks/campaign_024/ctest_profile.txt) |

---

## 4. Integrity & Final Decision

- Protected hashes unchanged (`Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf` `a03cca1d...`, `mtp-Qwen4-35B-A3B-Q4_0.gguf` `a0ffbc98...`), zero `llama.cpp`/`ggml` runtime dependencies, all artifacts under `D:\WinInfer\`.
- **Keep MTP K=2 as the unambiguous production default (`8.86–9.61 tok/s`, `76%–83%` accept, 3/3 exact match).**
