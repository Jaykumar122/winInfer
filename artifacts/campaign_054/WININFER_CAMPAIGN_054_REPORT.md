# WININFER CAMPAIGN 054 — REPORT
- **Branch:** `c054-routed-kernel` (branched off `c053-faults-prefetch` `212fb35`)
- **Changes:**
  - **Part 0f:** `F1` (`WININFER_PREFAULT_C053`) made **DEFAULT-ON** (opt-out `WININFER_PREFAULT_C053=0`; skips with log if `ullAvailPhys < 12 GiB`).
  - **Part 0a:** Added opt-in `WININFER_PROFILE_VERIFY_C054=1` removing the `if (prof_prefill)` blind spot on verify passes.
  - **Part 1d:** Added opt-in `WININFER_ROUTED_V2_C054=1` (default-OFF) switching Barrier 1 & 2 row prefetches from `_MM_HINT_T0` to `_MM_HINT_NTA`.
- **CTest (`release`):** `16/16 PASS`.

## Part 0a — Full Verify Profile (`98.5%` Attributed! `WININFER_PROFILE_VERIFY_C054=1`, `py` 26p/128g, 55 rounds, F1 ON)
Total time: `ttft_ms=1,351.64 + verify_ms=10,153.3 = 11,504.9 ms` (`accept_rate=66.97%`, `page_faults=101,901`, `os_read_mb=38.19 MB`, `peak_ram_mb=21,374 MB`, `ITL p50/p95/p99 = 77.4 / 204.8 / 220.3 ms`).

| Bucket | Total (`ms`) | Share | Per Round (`÷ 55`) | Implied BW / Note |
|---|---:|---:|---:|---|
| **`moe_routed_gemm_ms`** | **`3,561.83`** | **31.0%** | **64.76 ms** | `73.19 GB / 3.562s` = **`20.55 GB/s` (49.7% of 41.3 roof!)** |
| **`dn_proj_ms`** *(was missing!)* | **`2,832.37`** | **24.6%** | **51.50 ms** | `56 × 1.077 GB / 2.832s` = **`21.30 GB/s` (51.5% of roof!)** |
| **`prefill_hc_ms`** | **`1,523.49`** | **13.2%** | **27.70 ms** | Hyper-Connections dense ops |
| **`prefill_lm_head_ms`** | **`1,056.65`** | **9.2%** | **19.21 ms** | Shared vocab head |
| **`prefill_attn_ms`** | **`764.52`** | **6.6%** | **13.90 ms** | 10 full-attention layers |
| **`moe_shared_ms`** | **`450.24`** | **3.9%** | **8.19 ms** | Shared expert dense Q8_0 |
| **`dn_recurrence_ms`** | **`408.53`** | **3.6%** | **7.43 ms** | DeltaNet recurrence |
| **`prefill_ple_ms`** | **`386.61`** | **3.4%** | **7.03 ms** | 2,862 misses → 38.19 MB SSD |
| **`moe_grouping_ms`** | **`212.11`** | **1.8%** | **3.86 ms** | Routing bucket pass |
| **`dn_conv_norm_ms`** | **`136.41`** | **1.2%** | **2.48 ms** | Conv + norm |
| **TOTAL ATTRIBUTED** | **`11,332.75`** | **`98.5%`** | **206.05 ms** | Blind spot CLOSED! |

## Part 1 — Routed-Expert Replay (`routed_replay.exe`, 432 MiB Layer, 6T Phys `0,2,4,6,8,10`)
| Variant | Throughput | % of 41.34 Roof | `ms/layer-round` |
|---|---:|---:|---:|
| `4K_scattered_noPF` | **24.53 GB/s** | 59.33% | 17.32 |
| `4K_scattered_rowPFT0` | 19.62 GB/s | 47.47% | 21.64 |
| `4K_scattered_256B_T0` | 21.44 GB/s | 51.86% | 19.81 |
| `4K_scattered_1KB_T0` | 20.57 GB/s | 49.76% | 20.64 |
| `4K_scattered_2KB_T0` | 19.93 GB/s | 48.20% | 21.31 |
| **`4K_scattered_256B_NTA`** | **26.94 GB/s** | **65.17%** | **15.76** |
| `4K_scattered_1KB_NTA` | 25.78 GB/s | 62.37% | 16.47 |
| **`4K_contiguous_noPF`** | **27.10 GB/s** | **65.56%** | **15.67** |
| `4K_contiguous_rowPFT0` | 23.61 GB/s | 57.12% | 17.99 |
| `2M_scattered_noPF` | 22.90 GB/s | 55.40% | 18.54 |
| `2M_scattered_rowPFT0` | 20.11 GB/s | 48.63% | 21.12 |
| `2M_contiguous_noPF` | 21.27 GB/s | 51.45% | 19.97 |

## Part 1d — Engine 12-Pair Interleaved A/B (`WININFER_ROUTED_V2_C054=1`, 4 prompts × 128g, F1 ON)
- **Parity:** `12/12` exact output!
- **Wins / Losses:** `6 / 6`
- **`decode_tok_s` median:** Cand **`11.5577`** vs Base **`11.5494`** (paired median **`-0.0134 tok/s`**)
- **`verify_ms` paired median:** `+12.2 ms`
- **`ITL p50/p95/p99` median:** Cand `68.5 / 170.1 / 205.0 ms` vs Base **`67.4 / 189.6 / 202.2 ms`**
- **Strong new baseline with F1 default-ON:** `tech` hit **`13.031 tok/s`** (`12.935 / 12.961 / 13.031`), `story` `11.564`, `py` `11.535`, `math` `11.443` — all at 128 generated tokens!
- **Decision:** Keep `WININFER_ROUTED_V2_C054` **OPT-IN (default-OFF)**; keep `F1` **DEFAULT-ON**.

## Part 2a — CUDA SM 7.5 `__dp4a` + Coalesced `u32` + Shared-Memory Q8_K Microbench
- **GPU:** `NVIDIA GeForce GTX 1650` (SM 7.5), `bus = 128-bit`, `memClk = 6,001,000 kHz`, **`theoretical_peak = 192.03 GB/s`**
- `M=1`: **`0.0740 ms/expert`** (`23.92 GB/s`, 12.5% of peak — down from `0.0909 ms` in C053)
- `M=2`: **`0.1153 ms/expert`** (`15.34 GB/s`, 8.0% of peak)
- `M=3`: **`0.1586 ms/expert`** (`11.16 GB/s`, 5.8% of peak)

## Ranked Recommendation for C055
**THE #1 REALIZATION OF CAMPAIGN 054:**
`moe_routed_gemm_ms` is **ONLY `31.0%`** of total runtime (`3,562 ms`, already running at `20.55 GB/s` with F1 default-ON!), whereas **dense projections read on EVERY SINGLE TOKEN (100% hit rate!) are `57.6%` (`6,627 ms` / `120.5 ms/round`!)**:
- `dn_proj_ms`: `2,832 ms` (24.6%, **~1.08 GB of Q8_0/BF16 weights**)
- `prefill_hc_ms`: `1,523 ms` (13.2%)
- `prefill_lm_head_ms`: `1,057 ms` (9.2%)
- `prefill_attn_ms`: `765 ms` (6.6%)
- `moe_shared_ms`: `450 ms` (3.9%)

**Putting the dense set (~1.5–2.2 GB, 100% hit rate on EVERY prompt!) in GTX 1650 GDDR6 (`192 GB/s` peak, ~110–140 GB/s practical)** eliminates **~50–55% of CPU DRAM traffic completely** (far more reliable than a 41% out-of-sample static expert cache!) and moves **`11.55 tok/s` → `~17–21+ tok/s`**!
