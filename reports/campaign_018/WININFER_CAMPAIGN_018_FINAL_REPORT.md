# WININFER CAMPAIGN 018 — FINAL REPORT
## Reference Pinning Audit (`e5465283`), Blocker Documentation & MTP Preservation

- **Project:** WinInfer (`D:\WinInfer\`)
- **Campaign:** 018 (Stages `018.00`–`018.24`)
- **Branch / Actual Baseline Commit:** `master` @ `459f4ed8b3c1b45ed32566bc038702d81e561f4e` *(Campaign 017 commit built directly atop `6a57034c7e64ca3bb912b847fcf017c1b2dce067`)*
- **Draft GGUF:** `D:\WinInfer\models\dflash2\Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf` (`240,356,608` bytes, SHA-256 `a03cca1d7211e663fd032689fe8c128c7d7e8cb47f19632747875fa75cee0cac` — **verified unchanged**)
- **Required Reference:** `radixark/sglang-day0-qwen4` @ `e5465283`
- **Final Campaign Decision:** **`REJECT`** *(Specifically: blocked at Stage `018.01` because the required exact reference revision `radixark/sglang-day0-qwen4@e5465283` returned HTTP `404` / unavailable. Per mandatory rule 18 and Stage `018.01`, semantic DFlash2 implementation was halted rather than substituting guessed equations or an unapproved revision. Existing Campaign 017 isolated operators and MTP K=2 production default are preserved unchanged.)*

---

## 1. Stage `018.01` Reference Probe Evidence (`artifacts/campaign_018/reference_probe.json`)

| Repository | Revision | HTTP Status | Result |
|---|---|---:|---|
| `radixark/sglang-day0-qwen4` | `e5465283` | **`404`** | Unavailable / private |
| `sgl-project/sglang` | `e5465283` | **`422`** | Commit not found in repo |
| `RadixArk/sglang` | `e5465283` | **`404`** | Unavailable |
| `sgl-project/sglang` | `c19e9c7d19a873498c4fee1d789596c1a2b6e6f0` | **`200`** (`2026-11-23T22:09:21Z`) | Public alternative (from `RadixArk config.json` `specforge_artifact.sglang_commit`; **NOT substituted**) |

---

## 2. Preserved State & Integrity
- **Protected Model Artifacts:** `Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf` re-hashed exact match (`240,356,608 B`, `a03cca1d...`). Target Qwen4 shards and MTP sidecar untouched.
- **Production Runtime:** Zero production source files modified; **MTP K=2 remains the default and fallback**.
- **Isolated Campaign 017 Operators:** `wininfer_dflash2` and `wininfer_test_dflash2_ops` remain intact and unmodified.
- **Dependencies:** Zero `llama.cpp` or `ggml` runtime dependencies.

---

## 3. Recommended Campaign 019 Decision
Please explicitly approve inspecting the **publicly reachable** `sgl-project/sglang` @ **`c19e9c7d19a873498c4fee1d789596c1a2b6e6f0`** (the exact `specforge_artifact.sglang_commit` pinned in `RadixArk/Qwen4-35B-A3B-Dflash2/config.json`) to extract the verified DFlash2 `conv` and `selector` reference equations and complete end-to-end draft integration + MTP K=2 head-to-head benchmarking.
