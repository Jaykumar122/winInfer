# WININFER CAMPAIGN 052 — ROOFLINE & BOTTLENECK DIAGNOSIS REPORT

- **Branch:** `c052-roofline` (branched off local `master` `87b68ffc0d2b05417dc29847af80d191c3ad0654`)
- **Zero default behavior changes.** Only new files: `tools/bench_c052/bench_c052.cpp` and opt-in `WININFER_LOG_EXPERT_HIST` in `source/src/moe/moe_router.cpp`.
- **Hardware:** AMD Ryzen 5 4600H (6C/12T Zen 2, AVX2/FMA/F16C, L2=3,072 KiB, L3=8,192 KiB), 32 GB DDR4-3200 dual-channel, GTX 1650 Laptop 4 GB GDDR6.
- **CTest (`release`):** `16/16` (`100% tests passed`).

## 1. DRAM Streaming Read Roof (`4 GiB`, 256-bit AVX2 loads, GB/s)
`large_pages_privilege=1`, `large_pages_active=1`!

| T | Large PhysNoPF | Large PhysPFT0 | Large PhysPFNTA | Large SMTNoPF | Default4K PhysNoPF | Default4K PhysPFT0 | Default4K SMTNoPF |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 19.27 | 20.47 | 20.30 | 19.89 | 20.10 | 19.96 | 20.36 |
| 2 | 35.44 | 35.83 | 34.04 | 28.24 | 35.73 | 34.48 | 28.09 |
| 4 | 39.95 | 39.12 | 37.63 | 36.72 | 39.77 | 38.97 | 38.08 |
| 6 | 39.17 | **41.34** | 40.12 | 38.47 | 39.26 | 39.76 | **31.78** |
| 8 | — | — | — | 38.83 | — | — | 38.75 |
| 10 | — | — | — | 39.55 | — | — | **40.59** |
| 12 | — | — | — | 40.36 | — | — | 40.11 |

- **Key finding:** On sequential 4 GiB reads, peak DRAM roof is **`40–41.3 GB/s`**. `6T SMT` (`0..5`) drops to **`31.78 GB/s`** on default 4 KiB pages (`-20%` vs `6T Phys`!).

## 2. Q4_K × Q8_K Compute Roof (cache-resident expert matrix)
| Slice | 1T | 6T_phys | 12T_SMT |
|---|---:|---:|---:|
| `rows=224` (`252 KiB`, L2-resident) | 10.32 GB/s | **57.71 GB/s** | 63.84 GB/s |
| `rows=512` (`576 KiB`, L3-resident) | 9.81 GB/s | **45.70 GB/s** | **64.52 GB/s** |

- **Compute roof (`57.7–64.5 GB/s`) is `1.45–1.6×` ABOVE the DRAM roof (`40–41.3 GB/s`).**

## 3. Real Effective Routed-GEMM Bandwidth (4 prompts × 128g, MTP K=2, 6T)
(`1 expert = 3 × 589,824 B = 1,769,472 B` Q4_K; roof = `41.34 GB/s`)

| Run | Decode (`tok/s`) | Verify (`ms`) | Acc (`%`) | Routed (`ms`) | Weight Read | Eff. BW | % of Roof | Sh (`ms`) | DN (`ms`) | ITL p50/p95/p99 (`ms`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `prof_mtp_py` | 9.712 | 10,951.6 | 67.0 | 5,101.0 | 73.19 GB | **14.35 GB/s** | **34.7%** | 452.9 | 349.9 | 79.6 / 226.3 / 279.0 |
| `prof_mtp_tech` | 10.012 | 10,845.0 | 80.6 | 7,034.1 | 67.11 GB | **9.54 GB/s** | **23.1%** | 543.8 | 402.6 | 88.5 / 136.7 / 221.7 |
| `prof_mtp_story` | 9.367 | 11,508.9 | 67.0 | 6,786.0 | 70.02 GB | **10.32 GB/s** | **25.0%** | 515.9 | 369.6 | 91.1 / 212.3 / 247.2 |
| `prof_mtp_math` | 9.538 | 11,216.5 | 66.1 | 6,288.7 | 72.21 GB | **11.48 GB/s** | **27.8%** | 560.4 | 388.2 | 91.3 / 171.9 / 271.1 |

- **Note on `prof_ord_py`:** Ordinary decode (`6.321 tok/s`, `158.2 ms/tok`, ITL `146.6/241.1/305.7 ms`). Its `moe_routed_gemm_ms = 3,610.6 ms` only counts the prefill batch (`batch_m > 1`), not single-token decode.
- **GGUF Mapping:** Confirmed **memory-mapped (`mmap`)** via `mmap_loader_` (`qwen4_engine.cpp:179, 479`) and `mtp_mmap_loader_` (`qwen4_engine.cpp:798, 803`).

## 4. Tensor Class Sizing (Qwen4-35B-A3B, 40 layers)
- `num_hidden_layers=40` (30 DeltaNet + 10 Sparse Attention), `hidden=2048`, `num_experts=256`, `top_k=8`, `moe_inter=512`, `shared_inter=512`, `vocab=248,320`, **`ngram_vocab_size_base=10,000,000`, `ple_embed_dim=128`** (explains why GGUF is 32.9 GB without streaming 32.9 GB per token!).
- Active routed experts per single token: `40 × 8 = 320` experts × `1.769 MB` = **`566.2 MB/token`** (for `M=3` verify: `~866–990` unique experts ≈ `1.53–1.75 GB/round`).
- DeltaNet projections: `34.25 MiB/layer × 30` = **`1,077 MB/pass`** (read once per verify round!).

## 5. Thread & Physical-vs-SMT Affinity Sweep (`py`, 64g, 3 trials each)
| Config | Trials (`tok/s`) | Median (`tok/s`) | Verify Med (`ms`) | ITL p50/p95 (`ms`) | Acc (`%`) | Uniq Out |
|---|---|---:|---:|---|---:|---:|
| `mtp_6phys` (`0x555`) | 9.545, 10.837, 10.871 | **10.837** | **4,880.5** | 72.4 / 204.8 | 66.67 | 1 |
| `mtp_6def` | 9.992, 10.890, 10.692 | 10.692 | 4,973.0 | 72.7 / 214.7 | 66.67 | 1 |
| `mtp_8def` | 9.942, 10.093, 10.173 | 10.093 | 5,142.6 | 76.9 / 224.4 | 66.67 | 1 |
| `mtp_10def` | 9.918, 10.140, 10.324 | 10.140 | 5,286.1 | 79.9 / 212.2 | 63.64 | 1 |
| `mtp_12def` | 10.199, 10.434, 10.517 | 10.434 | 5,159.7 | 78.3 / 211.3 | 72.55 | 1 |
| `ord_6phys` | 8.492, 8.608, 8.698 | 8.608 | — | 115.0 / 144.4 | — | 1 |
| `ord_6def` | 8.677, 8.702, 8.337 | 8.677 | — | 113.9 / 135.3 | — | 1 |

## 6. Expert Popularity Histogram (4 prompts × 128g = 241,280 total activations)
Unique `(layer, expert)` pairs observed: **`8,016 / 10,240`**.
- **1.5 GB GPU budget (`Top-848` experts):** covers **`105,528 / 241,280` = `43.74%`** of ALL activations!
- **2.5 GB GPU budget (`Top-1,413` experts):** covers **`141,627 / 241,280` = `58.70%`** of ALL activations!
- **3.0 GB GPU budget (`Top-1,695` experts):** covers **`155,912 / 241,280` = `64.62%`** of ALL activations!

## 7. One-Page Verdict & Recommendation for C053
- **Routed GEMM is MEMORY/BANDWIDTH-AND-LAYOUT-BOUND**, NOT compute-bound: compute roof (`45.7–64.5 GB/s`) is `1.45–1.6×` above DRAM roof (`40–41.3 GB/s`), yet real routed-GEMM achieves only **`9.54–14.35 GB/s` (`23.1–34.7%` of DRAM roof)**!
- **Ranked C053 Recommendations:**
  1. **GPU Hot-Expert Cache on GTX 1650 (4 GB GDDR6, ~128 GB/s):** A 2.5–3.0 GB static/LFU cache holds only 14–17% of experts (`1,413–1,695 / 10,240`) yet serves **58.7–64.6% of ALL routed activations** at GDDR6 speed, overlapped with CPU serving the remaining 35–41% cold experts!
  2. **Fix CPU Routed-GEMM Effective Bandwidth (`12 -> 25–30 GB/s`):** Move `mmap`'d experts (or hot active slabs) into **2 MiB Large Pages** (`SeLockMemoryPrivilege` is active!) + pin worker threads to **physical cores only (`0,2,4,6,8,10` = `0x555`)** + eliminate per-row random jumps.
  3. **Move DeltaNet Dense Projections (`1.08 GB/pass`) or Shared Experts to GPU** if VRAM remains after the hot-expert cache.
