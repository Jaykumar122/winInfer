# WININFER CAMPAIGN 021 — FINAL REPORT
## Selector Completion, Live HC Capture, State-Equivalence Matrix & Real-Weight FFN Optimization

- **Campaign:** `021` (`021.00`–`021.24`)
- **Repository:** `D:\WinInfer\` (branch `master`)
- **Baseline Commit (Campaign 020 HEAD):** `ecbf99705621398fdd977f3a1166e54bdb9b46af`
- **Parent Commit (Campaign 019):** `e7297c0c639dd4785368071c64146ad1d559bb40`
- **Reference Source:** `sgl-project/sglang@c19e9c7d19a873498c4fee1d789596c1a2b6e6f0`
- **Adapter Provenance:** `RadixArk/Qwen4-35B-A3B-Dflash2@162f0a55c9d0649a91eaf7d4514df15f6c5c95c8`
- **Draft Artifact:** `D:\WinInfer\models\dflash2\Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf` (`240,356,608` bytes, SHA-256 `a03cca1d7211e663fd032689fe8c128c7d7e8cb47f19632747875fa75cee0cac`)
- **Decision:** **`EXPERIMENTAL`** — **MTP K=2 remains the production default and fallback.**

---

## 1. Executive Summary

Campaign 021 completed the **selector vocabulary projection and greedy-walk stage** on real Q4_K weights (`selector_predecessor.weight` / `selector_successor.weight`, `[256, 248320]`), implemented the **`DFlash2FeatureCapture`** collector for target layers `{19, 23, 27, 31, 35}` (verified against `qwen4_engine.cpp:1588–1595` where `layer_in_` is `hc_mixed_attn`), eliminated all per-call heap allocations and redundant `conv_base` unpacking in `DFlash2Engine::forward_block()`, proved **10/10 state-equivalence matrix cases** using WinInfer's real `mtp::MtpVerifier` and snapshot/rollback semantics, and ran real-weight **FFN backend and thread-count sweeps**.

**Key performance finding:** Using pre-allocated scratch buffers, pre-unpacked `conv_base`, and **12 threads** (`Backend=Auto`), warm 8-token real-weight DFlash2 draft forward dropped from **`33.394 ms` (Campaign 020, 6T)** to **`23.115 ms` (Campaign 021, 12T)** — a **`30.8%` reduction**. The complete real-weight selector stage (`248,320` vocab Q4_K gather + mask `248077` exclusion + greedy walk) takes only **`0.053 ms`** (`gather = 0.049 ms`, `walk = 0.0039 ms`).

Live 40-layer target-to-DFlash2 end-to-end routing and controlled three-way end-to-end benchmarks (`Ordinary` vs `MTP K=2` vs `DFlash2 width 8`) were **not** enabled in production runtime; therefore, per campaign adoption criteria, **MTP K=2 remains the production default and fallback**.

---

## 2. Files Added / Modified

- [dflash2_engine.hpp](file:///D:/WinInfer/source/include/wininfer/dflash2/dflash2_engine.hpp) — Added `DFlash2FeatureCapture`, pre-unpacked `conv_base` fields, pre-allocated workspace members, `gather_selector_predecessor/successor`, `run_selector_block`, and `ffn_cfg` override.
- [dflash2_engine.cpp](file:///D:/WinInfer/source/src/dflash2/dflash2_engine.cpp) — Implemented `DFlash2FeatureCapture`, zero-alloc `forward_block`, O(1) Q4_K selector row gather (`144 B/token`), `<|MASK|>` `248077` exclusion, and `run_selector_block`.
- [test_dflash2_verify.cpp](file:///D:/WinInfer/source/tests/test_dflash2_verify.cpp) — CTest #16 covering HC capture, 10-case state-equivalence matrix, real-weight selector parity, FFN backend sweep, and thread sweep.
- [CMakeLists.txt](file:///D:/WinInfer/source/CMakeLists.txt) — Registered `wininfer_test_dflash2_verify` (CTest #16).

---

## 3. Verification & Real-Weight Measurements

Raw log: [dflash2_verify_and_ffn_sweep.txt](file:///D:/WinInfer/benchmarks/campaign_021/dflash2_verify_and_ffn_sweep.txt).

| Gate | Result |
|---|---|
| Live HC feature capture (`{19,23,27,31,35}`) single/batch parity & reset | **PASS** |
| State-equivalence matrix (10/10 cases with `mtp::MtpVerifier` + mock KV/DeltaNet) | **PASS** |
| Real-weight Q4_K selector (`248,320` vocab, `248077` excluded, scalar == AVX2) | **PASS** (`gather=0.049 ms`, `walk=0.0039 ms`) |
| Conv block-isolation gate (zero cross-block `prev_x` leakage) | **PASS** |
| Pre-unpacked `conv_base` + pre-allocated workspace conv time | **`1.612 ms`** (down from `2.198 ms` in C020) |

### FFN Backend Sweep (6T, Real Weights, 8-Token Block, Best of 3 Warm Runs)

| Backend | FFN (ms) | Total Draft (ms) | Max Diff vs Ref |
|---|---:|---:|---:|
| `Avx2` | `16.913` | `26.264` | `0.00e+00` |
| `Tiled4x4` | `16.724` | `25.729` | `0.00e+00` |
| `Tiled4x8` | `17.959` | `27.235` | `0.00e+00` |
| `Tiled4x16` | `16.809` | `25.438` | `0.00e+00` |
| `Auto` | `17.780` | `26.311` | `0.00e+00` |

### Thread Sweep (`Backend=Auto`, Real Weights, Best of 3 Warm Runs)

| Threads | FFN (ms) | Total Draft (ms) |
|---:|---:|---:|
| `1T` | `100.311` | `138.911` |
| `6T` | `18.594` | `27.170` |
| **`12T`** | **`14.924`** | **`23.115`** |

---

## 4. CTest Certification (All 3 Configs, 16/16 Each, 0 Flakes)

| Configuration | Result | Wall Time | Log |
|---|---|---:|---|
| Release (CUDA ON, `/W4 /WX /permissive-`) | **16/16 PASS** | `3.17 s` | [ctest_release.txt](file:///D:/WinInfer/benchmarks/campaign_021/ctest_release.txt) |
| Debug (CUDA ON, `/W4 /WX /permissive-`) | **16/16 PASS** | `22.68 s` | [ctest_debug.txt](file:///D:/WinInfer/benchmarks/campaign_021/ctest_debug.txt) |
| Profile (CPU-only, `/W4 /WX /permissive-`) | **16/16 PASS** | `3.04 s` | [ctest_profile.txt](file:///D:/WinInfer/benchmarks/campaign_021/ctest_profile.txt) |

---

## 5. Integrity, Independence & Remaining Work

- Protected hashes verified unchanged:
  - `Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf`: `a03cca1d7211e663fd032689fe8c128c7d7e8cb47f19632747875fa75cee0cac` (`240,356,608` bytes)
  - `mtp-Qwen4-35B-A3B-Q4_0.gguf`: `a0ffbc982c16e9a51d47a1cd71259ee1aef68bcf37f1435b1d6df23949e2ae57` (`1,087,188,640` bytes)
- Target GGUF shards untouched (`10,948,032` / `27,989,660,224` / `4,897,230,240` bytes).
- Zero `llama.cpp` or `ggml` runtime dependencies. All generated artifacts under `D:\WinInfer\`.
- **Deferred work:** Wire `DFlash2Engine` + `DFlash2FeatureCapture` into `Qwen4Engine::generate()` behind an opt-in CLI flag (`--dflash2-model`), run controlled thermal-eligible three-way end-to-end benchmarks (`Ordinary` vs `MTP K=2` vs `DFlash2 width 8`), and certify exact greedy equivalence against the live 40-layer target model.
