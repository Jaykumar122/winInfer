# WININFER CAMPAIGN 053 — REPORT
- **Branch:** `c053-faults-prefetch` (branched off `c052-roofline` `f671248`)
- **Zero default behavior changes.** `WININFER_PREFAULT_C053` is opt-in (default-OFF).
- **CTest (`release`):** `16/16 PASS`.

## Part 0 — Blind Spots & Page Faults
- **0a (`dn_proj_ms` mystery solved):** In `source/src/runtime/qwen4_engine.cpp:2124, 2198`, `active_profile_.prefill_deltanet_proj_ms` is guarded by `if (prof_prefill)`, so `dn_proj_ms` (`349.9–402.6 ms` in C052) only counted the **prefill** batch and missed **all MTP verify DeltaNet projections** — explaining the 26–46% unattributed time in `verify_ms`. Meanwhile `moe_routed_gemm_ms` (`qwen4_engine.cpp:2220`) has no `if (prof_prefill)` guard and sums all batches.
- **0b (Page faults — massive finding!):** Using `--memory-stats` (`GetProcessMemoryInfo` `PageFaultCount` delta) across 6 diverse prompts × 128g (`heldout_*.txt`):
  - `code`: **`1,347,888` faults** (`os_read_ops=1,950`, `30.5 MB`), `6.6025 tok/s`, `p99=418.5 ms`
  - `math`: **`943,782` faults** (`os_read_ops=1,665`, `26.0 MB`), `10.0684 tok/s`, `p99=193.6 ms`
  - `chat`: **`1,199,351` faults** (`os_read_ops=2,681`, `41.9 MB`), `6.4792 tok/s`, `p99=496.4 ms`
  - `long`: **`1,335,038` faults**, `9.9760 tok/s`, `p99=305.1 ms`
  - `nonen`: **`1,455,504` faults**, `9.6909 tok/s`, `p99=283.0 ms`
  - `json`: **`1,125,361` faults**, `10.9369 tok/s`, `p99=227.6 ms`
- **Commit headroom check before F2:** Free physical RAM was `16.2 GiB` (`16,980,012 KB`), free virtual commit was **`11.9 GiB` (`12,516,088 KB`)** — smaller than the **`16.88 GiB` (`18.12 GB`)** of all routed experts. F2 (`VirtualAlloc` 18 GB private weights) was therefore NOT allocated to avoid pushing Windows into pagefile/OOM.

## Part 1 — F1 (`WININFER_PREFAULT_C053=1`) 12-Pair Interleaved A/B (4 prompts × 128g)
Prefaults routed-expert + dense tensors at load via `PrefetchVirtualMemory` + 4 KiB page touch (skips PLE n-gram tables). Zero extra virtual commit.

| Metric | F1 ON (Cand) | F1 OFF (Base) | Delta |
|---|---:|---:|---:|
| Parity | **12/12** exact | — | — |
| Wins / Losses | **8 / 4** (8/9 after `p1–p3` warmup!) | — | — |
| `decode_tok_s` median | **11.4508** | 11.0796 | **+0.3712** (paired med **+0.3404**) |
| `verify_ms` paired median | — | — | **-347.6 ms** |
| `page_faults` median | **106,074** | **1,166,955** | **-90.9% (`11.0×` fewer!)** |
| `p99_itl_ms` median | 212.3 ms | 208.8 ms | +3.5 ms |
| `load_ms` median | 6,747.5 ms | 518.7 ms | +6,228.8 ms one-time |

- **Peak F1 runs:** `tech` = **`12.900 tok/s`**, `story` = **`11.699 tok/s`**, `py` = **`11.504 tok/s`**, `math` = **`11.481 tok/s`** (all 128 generated tokens!).
- **Recommendation:** Promote **`F1` (`WININFER_PREFAULT_C053`)** to **DEFAULT-ON** (optional `--no-prefault` for fast CLI tests), since it cuts page faults by **11×** and saves **348 ms** per 128-token verify with zero extra RAM commit.

## Part 2 — GPU Hot-Expert Feasibility (GTX 1650, SM 7.5)
### 2a. Out-of-Sample Held-Out Expert Coverage (Rank on C052 Set A -> Score on NEW C053 Set B: 6 prompts, 349,760 activations)
| VRAM Budget | Top-N Experts | In-Sample (C052) | **Out-of-Sample (C053)** | Top-N Jaccard(A,B) |
|---:|---:|---:|---:|---:|
| 1.5 GB | 848 | 43.74% | **25.24%** (88,284/349,760) | 34.28% |
| 2.5 GB | 1,413 | 58.70% | **36.07%** (126,170/349,760) | 38.53% |
| 3.0 GB | 1,695 | 64.62% | **40.77%** (142,589/349,760) | 41.72% |

### 2b. CUDA Microbench (GTX 1650, SM 7.5, `113 MiB` ring)
- **Free VRAM (Optimus idle):** **`3,296.75 MiB / 4,095.69 MiB`** (~3.22 GiB available).
- **Coalesced warp-per-row Q4_K × Q8_K kernel (1-byte loads, no `dp4a`/`uint4` yet):**
  - `M=1`: **`0.0909 ms/expert`** (`19.46 GB/s` — 4.4× faster than initial naive 4-SM kernel)
  - `M=2`: `0.1308 ms/expert` (`13.52 GB/s`)
  - `M=3`: `0.1814 ms/expert` (`9.76 GB/s`)
  - *(Note: `uint4` 16-byte loads + SM 7.5 `__dp4a` should push this much closer to the 192 GB/s GDDR6 ceiling.)*

### 2c. Per-Layer Pinned H2D + Kernel + D2H Round-Trip Overlapped with CPU
| Transfer | CPU Busy | Total/Layer | Overhead/Layer | ×40 Layers |
|---:|---:|---:|---:|---:|
| 8 KB | 0.50 ms | 0.562 ms | **0.062 ms** | **2.49 ms** |
| 8 KB | 1.00 ms | 1.154 ms | **0.154 ms** | **6.15 ms** |
| 24 KB | 1.00 ms | 1.131 ms | **0.131 ms** | **5.24 ms** |
| 24 KB | 2.00 ms | 2.144 ms | **0.144 ms** | **5.78 ms** |

**Key takeaway:** Per-layer CPU/GPU sync overhead is only **`~5–6 ms` across all 40 layers**!

## Ranked Recommendation for C054
1. **Fix the unattributed verify timer (`dn_proj_ms` during MTP verify)** + add F1 (`WININFER_PREFAULT_C053`) as **default-ON** with `--no-prefault` opt-out.
2. **Optimize CUDA Q4_K × Q8_K kernel (`uint4` + SM 7.5 `__dp4a`)** in `cuda_hot_bench.cu` to verify actual GDDR6 GB/s (target >100 GB/s).
3. **Move DeltaNet Dense Projections (`1.08 GB/pass`) & Shared Experts onto GTX 1650 FIRST** (100% hit rate on *every* prompt, unlike static hot-expert cache which only hits **40.8% out-of-sample** at 3.0 GB!) — OR build a **dynamic LFU/adaptive GPU hot-expert cache** that adapts to the active prompt!
