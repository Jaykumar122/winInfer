# WININFER CAMPAIGN 015 — FINAL REPORT
## DFlash2 Compatibility Certification, Block-Speculative Decode Architecture & Download Approval Gate

- **Project:** WinInfer (`D:\WinInfer\`)
- **Campaign:** 015 (Stages `015.00`–`015.24`)
- **Branch / Baseline Commit:** `master` @ `66c16535bb3d00b2aad45261b039a4f3ed1c1181` (Campaign 014 final commit)
- **Target Model:** `ggml-org/Qwen4-35B-A3B-GGUF` (revision `a13293c9b6e09d4a3d767b3f5cad8e0b8491eb11`, Q4_K_M, 3 shards — **all 4 SHA-256 hashes verified unchanged**)
- **Candidate Draft:** `RadixArk/Qwen4-35B-A3B-Dflash2` (Apache-2.0) / mirror `gufo-org/Qwen4-35B-A3B-DFlash2-GGUF` (`Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf`)
- **Final Campaign Decision:** **`BLOCKED — APPROVAL`** *(No candidate weights downloaded; stopped cleanly at Stage `015.06` Download Approval Gate per Section 2 mandatory rules.)*

---

## 1. Executive Summary

Campaign 015 completed all metadata-only, compatibility, hidden-state tap design, memory modeling, verification design, and baseline-reproduction stages without downloading unapproved weights:

1. **Compatibility Verdict: `CONDITIONALLY_COMPATIBLE`**
   - **`RadixArk/Qwen4-35B-A3B-Dflash2`** (Apache-2.0, ~395M params BF16 / ~790 MB; Q4_K_M GGUF mirror ~220–260 MB) uses **`DFlash2DraftModel`**: **5 causal GQA layers**, `hidden_size = 2,048` (exact match), `16` Q heads / `2` KV heads, sliding window `2,048`, max context `1,048,576`.
   - **`target_layer_ids = [19, 23, 27, 31, 35]`** — matches the exact **5 upper full-attention layers** of Qwen4-35B-A3B (`full_attention_interval = 4`: layers `3, 7, 11, 15, [19, 23, 27, 31, 35], 39`).
   - **Verification Width:** `8` tokens per step (`1` anchor token + `7` parallel draft proposals).
2. **Hidden-State Tap & Bounded Memory Design (`015.09`–`015.10`):**
   - Extracting `[19, 23, 27, 31, 35]` requires **`5 × 2,048 × 4 B = 40,960 B (40 KiB) / token`**, or **`320 KiB` per 8-token verification block** — strictly bounded and negligible versus RAM.
3. **Campaign 014 Baseline Reproduction (`artifacts/campaign_015/baseline_repro.json`):**
   - **`C15_SHORT_MTP_WARM`:** **`9.42 tok/s` decode** (`13.87 tok/s` prefill, `ttft = 1,226.1 ms`, `eligible = True`, `49.5→49.3°C`) — **matches Campaign 014's `9.37 tok/s` (`+0.5%`)**.
   - **`C15_534_CPU_TILED4X8_COLD/WARM`:** `16.03 tok/s` cold (overlapped concurrent 34 GB `Get-FileHash` SHA-256 disk I/O — honestly recorded) / `22.90 tok/s` warm (`decode = 9.04 tok/s`, matching C14's `8.99 tok/s`).
4. **Protected Model Integrity:**
   - All 4 GGUF/MTP SHA-256 hashes verified unchanged (`A0FFBC98...`, `3541F3A4...`, `5ADEE87D...`, `70D8EDE7...`). Zero `llama.cpp` or `ggml` runtime dependencies.

---

## 2. 25-Stage Completion Ledger

| Stages | Status | Notes |
|---|---|---|
| `015.00`–`015.02` | **COMPLETE** | Baseline `66c16535`, 4 SHA-256 verified, C14 repro & thermal telemetry recorded |
| `015.03`–`015.05` | **COMPLETE** | Provenance (Apache-2.0), architecture (`5` GQA, taps `[19,23,27,31,35]`), `CONDITIONALLY_COMPATIBLE` |
| `015.06` | **GATE REACHED** | Exact download approval request issued; **no download performed** |
| `015.07`–`015.08`, `015.12`–`015.13`, `015.15`–`015.21` | **BLOCKED_PENDING_APPROVAL** | Weight-dependent acquisition, draft execution, verification & DFlash2 vs MTP benchmarks |
| `015.09`–`015.11`, `015.14` | **DESIGN COMPLETE** | Bounded `40 KiB/tok` tap design, operator support matrix, 8-token verification & rollback spec |
| `015.22`–`015.24` | **COMPLETE** | No production code modified; Agent G audit (`BLOCKED — APPROVAL`), SHA-256 manifest, local commit |

---

## 3. Download Approval Request (`015.06`)

To proceed with weight-dependent DFlash2 implementation and head-to-head MTP benchmarking in Campaign 016, please approve:
- **Upstream / Mirror:** `RadixArk/Qwen4-35B-A3B-Dflash2` (Apache-2.0) / `gufo-org/Qwen4-35B-A3B-DFlash2-GGUF`
- **Candidate File:** `Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf` (`~220–260 MB`, or `~790 MB` BF16)
- **Destination:** `D:\WinInfer\models\dflash2\` (`D:` free: `69,844,455,424` bytes ≈ `65.0 GiB`)
- **Expected Memory:** `+300–400 MB` RAM (CPU-only draft). GTX 1650 VRAM currently uses `2,419 MiB` with MTP under the `2,560 MiB` WDDM budget, so CPU-only draft execution or resident-tensor eviction would be tested first.
- **Remaining Uncertainties:** Exact immutable mirror revision SHA, file SHA-256, full tensor inventory, and vocabulary/mask-token parity will be verified immediately upon acquisition.
