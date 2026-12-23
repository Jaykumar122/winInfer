# WININFER CAMPAIGN 036 — FINAL REPORT
## Routed-MoE SIMD Arithmetic Certification, Unified-Binary A/B & Next-Bottleneck Profile

- **Repository:** `D:\WinInfer\` (`master`)
- **Baseline Commit (Campaign 035 final HEAD):** `1fd979cb8c41de86b9f2eaf343cc601ffc458156`
- **Baseline Parent (Campaign 034):** `b895439f65a872e821781aa78cfa5661ed708823`
- **Target Model:** `ggml-org/Qwen4-35B-A3B-GGUF` (Q4_K_M, immutable 3-shard) + `mtp-Qwen4-35B-A3B-Q4_0.gguf`
- **Hardware:** Lenovo Legion 5 — AMD Ryzen 5 4600H (6C/12T Zen 2, AVX2/FMA/F16C), 32 GB DDR4-3200 dual-channel, GTX 1650 Laptop 4 GB GDDR6, 2 TB NVMe SSD, Windows 11 x64
- **Build:** MSVC 14.51, C++20, CMake + Ninja, `/W4 /WX /permissive-`

---

## 1. SIMD Intermediate Saturation Proof & Differential Certification (Stages `036.01`–`036.05`)

### 1.1 Formal Proof (`dot_q4k_q8k_2rows_m_tokens_avx2`)
1. **`_mm256_maddubs_epi16(u8 q4, i8 q8)`:**
   - Q4_K nibble after `& 0x0F`: `q4 ∈ [0, 15]`.
   - Q8_K signed activation: `q8 ∈ [-128, 127]`.
   - Pairwise `int16` sum `q4[0]*q8[0] + q4[1]*q8[1]` has exact minimum `15 * (-128) * 2 = -3,840` and exact maximum `15 * 127 * 2 = +3,810`.
   - Because **`-32,768 < -3,840 <= val <= +3,810 < +32,767`**, signed 16-bit saturation **cannot occur** anywhere in the legal Q4_K × Q8_K domain (8.5× margin).
2. **`_mm256_madd_epi16(i16 p, i16 sc)`:**
   - 6-bit Q4_K sub-block scale `sc ∈ [0, 63]`.
   - Pairwise `int32` product `p[0]*sc + p[1]*sc ∈ [-483,840, +480,060]`.
   - Accumulated 8 times per super-block (reset every super-block `b`): **`|acc| <= 3,870,720 << 2,147,483,647 (INT32_MAX)`** (554× margin).

### 1.2 Automated Differential Tests Added
- [test_cpu.cpp](file:///D:/WinInfer/source/tests/test_cpu.cpp) (`test_q4k_2rows_saturation_and_diff`): Verified **bit-identical `int32` equality** across independent scalar reference, original `madd_epi16(ones16)+mullo_epi32(vsc32)`, and optimized `madd_epi16(maddubs, vsc16)` on all-zero, max-negative (`-128*15, sc=63`), max-positive (`+127*15, sc=63`), alternating extremes, and 500 randomized Q4_K × Q8_K super-blocks.
- [test_expert_cache.cpp](file:///D:/WinInfer/source/tests/test_expert_cache.cpp): Expanded `batch_m` sweep to `{1, 2, 3, 4, 8, 16, 32}` against `MoeBackend::Reference`; passed in **both** fused and `WININFER_DISABLE_FUSED_SHARED=1` unfused modes.

---

## 2. Unified-Binary Fused vs Unfused A/B & Decision (Stages `036.11`–`036.12`)

Warmup (`ab_warmup`): `9.90824 tok/s`, `90.91%` accept.

| Pair (Order) | Fused `tok/s` | Unfused `tok/s` | Diff (`F − U`) | Winner |
|---|---:|---:|---:|---|
| P1 (`FU`) | 11.2353 | 11.5041 | −0.2688 | U |
| P2 (`UF`) | 11.2567 | 11.3835 | −0.1268 | U |
| P3 (`FU`) | **11.4348** | 11.2383 | +0.1965 | **F** |
| P4 (`UF`) | 11.3291 | 11.0560 | +0.2731 | **F** |
| P5 (`UF`) | 11.0190 | 11.0562 | −0.0372 | U |
| **Median** | **11.2567** | **11.2383** | **−0.0372** | **F: 2/5** |

- **Fused median ITL / p95 ITL:** `83.134 ms` / `106.932 ms`.
- **Unfused median ITL / p95 ITL:** `83.375 ms` / `102.539 ms`.
- **Decision:** End-to-end results are **statistically tied / inconclusive** (`+0.018 tok/s` unpaired, `−0.037 tok/s` paired). Keep the fused shared-expert path **selectable** with `WININFER_DISABLE_FUSED_SHARED=1` fallback and retain the current production default.

---

## 3. Full Bottleneck Profile, Multi-Prompt & CUDA Comparison (Stages `036.13`, `036.17`, `036.19`)

- **Stage `036.13` Profile (`verify_ms = 2,411.67 ms`, `11.2629 tok/s`):**
  - `moe_routed_gemm_ms = 1,499.56 ms` (**62.2%**)
  - `dn_proj_ms = 245.135 ms` (**10.2%** — second largest component)
  - `moe_shared_ms = 154.231 ms` (**6.4%**)
  - `moe_grouping_ms = 56.8319 ms` (**2.4%**)
  - `dn_recurrence_ms = 13.6425 ms`, `dn_conv_norm_ms = 8.4143 ms` (<1%)
- **Stage `036.17` Multi-Prompt (`--no-cuda --threads 6`):**
  - Ordinary Python: `8.212 tok/s` (exact token match with MTP K=2)
  - Geography MTP K=2: `9.376 tok/s` (`83.33%` accept)
  - Arithmetic MTP K=2: `8.381 tok/s` (`77.78%` accept, answer `4`)
  - Long OS-Scheduling MTP K=2 (`41` prompt tok, `48` gen tok): `7.643 tok/s` (`76.32%` accept)
- **Stage `036.19` Limited CUDA vs CPU-Only:**
  - CUDA Python MTP K=2: `10.1151 tok/s`, `load = 1,577.77 ms`, `peak_vram_mb = 2,088 MB`, `verify_ms = 2,832.57 ms`, `accept_rate = 72%`. CPU-only `--no-cuda --threads 6` remains faster on decode, 3× faster on load, and uses `0 MB` VRAM.

---

## 4. Stage `036.22` — Full CTest Matrix (`ctest -j 4`)

| Configuration | Result | Real Time |
|---|---|---:|
| Release (CUDA ON) | **16/16 PASS** | 2.61 s |
| Debug (CUDA ON) — run 1 | **16/16 PASS** | 20.36 s |
| Debug (CUDA ON) — run 2 | **16/16 PASS** | 20.03 s |
| Profile (CPU-only) — run 1 | **16/16 PASS** | 2.31 s |
| Profile (CPU-only) — run 2 | **16/16 PASS** | 2.26 s |

**Total: 80 / 80 PASS, 0 failures, 0 segfaults.**

---

## 5. Production Decision & Integrity

- **Production command retained:** `--mtp <sidecar> --mtp-drafts 2 --no-cuda --threads 6` (`0 MB` VRAM).
- **Retain certified `dot_q4k_q8k_2rows_m_tokens_avx2` (`maddubs`/`madd16` + `b+0_HW`):** Formally proven saturation-free and exact-integer verified.
- **Keep fused shared-expert selectable (`WININFER_DISABLE_FUSED_SHARED=1` fallback):** Component-faster (`154.23 ms`) but end-to-end tied (`11.257` vs `11.238 tok/s`).
- **Protected DFlash2 SHA-256 unchanged:** `a03cca1d7211e663fd032689fe8c128c7d7e8cb47f19632747875fa75cee0cac`.
