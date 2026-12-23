# WININFER CAMPAIGN 008 — FINAL REPORT
## SSD-Backed KV Cache, Long-Context Execution & Storage-Aware Memory Hierarchy

- **Project:** WinInfer (`D:\WinInfer\`)
- **Campaign:** 008 (Stages `008.00`–`008.24`)
- **Branch / Baseline Commit:** `master` @ `384cd964fc28b4e5f94462da8d3b49c52dc2e972` (Campaign 007 final commit)
- **Model:** `ggml-org/Qwen4-35B-A3B-GGUF` (revision `a13293c9b6e09d4a3d767b3f5cad8e0b8491eb11`, Q4_K_M, 3 shards, `32,897,838,496` bytes)
- **MTP Sidecar:** `mtp-Qwen4-35B-A3B-Q4_0.gguf` (`1,087,188,640` bytes, SHA-256 `a0ffbc982c16e9a51d47a1cd71259ee1aef68bcf37f1435b1d6df23949e2ae57`)
- **Hardware:** Lenovo Legion 5 15ARH05 / 82B5 (AMD Ryzen 5 4600H 6C/12T AVX2/FMA/F16C, 32 GB DDR4-3200 dual-channel, NVIDIA GeForce GTX 1650 Laptop 4 GB GDDR6 SM 7.5 PCIe Gen 3 x8, driver `621.14`, CUDA `13.4`, 2 TB NVMe SSD, Windows 11 x64)
- **Build:** MSVC `19.51.36260.0` + CMake `4.4.4` + Ninja `1.13.0`, C++20 (`/W4 /WX /permissive-`)
- **Runtime Independence:** Zero `llama.cpp` or `ggml` runtime dependencies or copied code.

---

## 1. Executive Summary

Campaign 008 designed, implemented, and independently audited an SSD-backed KV-cache hierarchy (`GPU VRAM -> System RAM -> NVMe SSD`) for Qwen4-35B-A3B, separating **capacity/memory bounds** from **decode throughput**.

### Central Findings
1. **Qwen4 KV Architecture (`008.02`):**
   - Only **10 of 40 layers** (`3, 7, 11, 15, 19, 23, 27, 31, 35, 39`, plus optional `blk.40` for MTP) use `KvCacheLayer`; the remaining **30 layers** use Gated DeltaNet recurrent state.
   - Each base KV layer stores `num_kv_heads = 2`, `head_dim = 256` (`K` + `V` = `4,096 B/token`) plus `indexer_k` (`1 * 128 * 4 = 512 B/token`), totaling **`4,608 B/token/layer`** = **`46,080 B/token` (`45.0 KiB/token`)** across all 10 base KV layers (`180 MiB` at 4K, `1.41 GiB` at 32K, `5.63 GiB` at 128K, `11.25 GiB` at 256K).
   - Because `indexer_budget = 2048` selects at most 2,048 tokens per step, keeping `indexer_k` (`512 B/token`, 1/9th of KV) in RAM allows fast sparse scoring while paging cold `(K, V)` blocks (`4,096 B/token`, 8/9ths of KV) to NVMe SSD.
2. **SSD-Backed Block Store (`KvBlockStore`, `008.05`–`008.07`):**
   - Replaced per-block `.bin` files with a single bounded, pre-sized 4 KB-aligned container file (`kv_blocks_v1.bin`) driven by Win32 IOCP (`AsyncIoEngine`), 128-byte `KvDiskBlockHeader` (`"WIKV"` magic, `model_rev_hash`, `kv_layout_hash`, CRC32C+FNV-1a checksums), bounded LRU slot eviction, cancellation, and recovery/corruption detection.
3. **KV Compression (`KvQuant`, `008.10`–`008.11`):**
   - On `[64, 2, 256]` Qwen4 KV blocks: **`Fp16`** achieves `2.00x` compression (`max_abs=0.003855`, `cos_sim=1.000000`, `715.68 MB/s` enc / `2426.42 MB/s` dec); **`Int8`** achieves `3.94x` compression (`max_abs=0.053078`, `cos_sim=0.999883`, `1563.05 MB/s` enc / `25821.11 MB/s` dec).
   - End-to-end differential attention parity over 192 tokens (spilling to SSD at 128 KB RAM budget): `Hybrid + NoneF32` `max_abs=0`, `Hybrid + Fp16` `max_abs=2.98e-5`, `SsdBacked + Int8` `max_abs=4.89e-4`.
4. **Short-, Medium- (2.3K), and Long-Context (4.6K) Performance (`008.21`):**
   - **Short context (20+64 tok, Prompt 3):** `ram-only none` `10.19 tok/s`, `ram-only fp16` `10.72 tok/s`, `ram-only int8` `10.78 tok/s`, `hybrid (1 MB RAM)` `9.80 tok/s` (`99.6%` prefetch hit rate), **`unified-adaptive + hybrid (2 MB RAM) + MTP K=2`** **`11.09 tok/s`** (Agent G reproduced `11.51 tok/s`, `83.871%` accept rate).
   - **Medium context (`2,327` tok, >`2048` sparse indexer):** `ram-only none` `6.00 tok/s` (`92.5 MB` RAM); `hybrid (32 MB RAM, NoneF32)` `2.79 tok/s` (`32 MB` RAM + `67.5 MB` SSD); **`hybrid + fp16 (32 MB RAM)`** **`4.23 tok/s`** (+51% vs `NoneF32` hybrid, cutting SSD reads ~10x from `55.7 GB` to `5.5 GB`). Both produce `<think></think>4`.
   - **Long context (`4,627` tok, `--max-seq 8192`):** `ram-only fp16` **`4.42 tok/s`** (`92.5 MB` RAM); `hybrid (64 MB RAM)` **`1.73 tok/s`** (`64 MB` RAM + `127.5 MB` SSD); `auto (64 MB RAM)` **`1.69 tok/s`** (auto-transitioned to `hybrid`). All produce `<think>The user asks 2+2. Answer: 4.</think>4`.
   - **Honest Assessment:** SSD-backed KV caching works reliably and strictly bounds KV RAM usage (`32–64 MB` instead of `92.5–182.5 MB`), but when active KV exceeds the RAM budget (`>2048` selected tokens), SSD paging introduces real read/eviction overhead (`4.42 -> 1.73 tok/s`). Pairing `hybrid` with `fp16` compression recovers substantial bandwidth (`2.79 -> 4.23 tok/s` at 2.3K).

---

## 2. Seven-Agent Contributions

| Agent | Role | Campaign 008 Deliverables |
|---|---|---|
| **Agent A** | KV Architecture & Semantics | Audited 40-layer Qwen4 schedule (10 KV layers, 30 DeltaNet layers, `46,080 B/tok`), `KvMemoryEstimate` (`kv_types.hpp`), and telemetry schema. |
| **Agent B** | SSD KV Storage | Researched `AsyncIoEngine`/`HyperCacheManager`, designed & implemented `KvBlockStore` (`kv_block_store.hpp/.cpp`) with 4 KB-aligned slab file, `"WIKV"` headers, CRC32C+FNV-1a checksums, bounded LRU, async IOCP, and `test_kv_block_store`. |
| **Agent C** | KV Compression | Implemented `kv_quant.hpp/.cpp` (`NoneF32`, `Fp16`, `Int8`) and `test_kv_quant` (`cos_sim=1.000000` FP16, `0.999883` INT8). |
| **Agent D** | Memory Hierarchy | Implemented `KvHierarchy` (`kv_hierarchy.hpp/.cpp`: RAM staging pool, optional CUDA VRAM staging, bounded async SSD prefetch, `Auto` mode transition, MTP `truncate()`) and `test_kv_hierarchy`. |
| **Agent E** | Attention & Parity | Integrated `KvHierarchy` into `qwen_sparse_attn.hpp/.cpp` (preserving `hierarchy == nullptr` reference path) and added `test_sparse_attn_kv_hierarchy_parity` in `test_qwen4_arch.cpp`. |
| **Agent F** | Runtime & CLI | Wired `kv_config` / `kv_hierarchy_` into `Qwen4Engine` (`qwen4_engine.hpp/.cpp`), MTP rollback `truncate()`, `--kv-*` CLI flags, and `D:\WinInfer\` path validation (`cli/main.cpp`). |
| **Agent G** | Independent Auditor | Independently verified baseline `384cd964`, 4 GGUF SHA-256 hashes, zero `llama.cpp`/`ggml` code, `13/13` CTest (Release/Debug/Profile), `--kv-cache-directory` rejection, `"Hello"` parity, and live short/long-context runs (**PASS**). |

---

## 3. All 25 Campaign Stages (`008.00`–`008.24`)

| Stage | Description | Status |
|---|---|---|
| `008.00` | Repository discovery & Campaign 007 closeout (`HEAD=384cd964`) | `COMPLETE` |
| `008.01` | Reproduce Campaign 007 baseline (`9.83` baseline, `11.18 tok/s` unified-adaptive) | `COMPLETE` |
| `008.02` | Qwen4 KV architecture audit (`10` KV layers, `46,080 B/tok`) | `COMPLETE` |
| `008.03` | KV memory estimator (`estimate_kv_memory`) | `COMPLETE` |
| `008.04` | KV-cache instrumentation (`KvCacheTelemetry`, `--kv-stats`) | `COMPLETE` |
| `008.05` | SSD storage architecture research (`AsyncIoEngine` IOCP + slab analysis) | `COMPLETE` |
| `008.06` | SSD-backed KV block format (`KvDiskBlockHeader`, `"WIKV"`, 4 KB-aligned) | `COMPLETE` |
| `008.07` | SSD-backed KV storage implementation (`KvBlockStore` + `test_kv_block_store`) | `COMPLETE` |
| `008.08` | RAM staging & block residency (`KvHierarchy` hybrid LRU+freq eviction) | `COMPLETE` |
| `008.09` | Asynchronous SSD prefetch (`prefetch_blocks`, `99.6%` hit rate on short ctx) | `COMPLETE` |
| `008.10` | KV-cache compression research (`NoneF32`, `Fp16`, `Int8`) | `COMPLETE` |
| `008.11` | KV quantization implementation (`kv_quant.hpp/.cpp` + `test_kv_quant`) | `COMPLETE` |
| `008.12` | GPU KV staging (`vram_budget_bytes` CUDA staging path in `KvHierarchy`) | `COMPLETE` |
| `008.13` | Attention integration (`qwen_sparse_attn.hpp/.cpp`, zero-overhead ref preserved) | `COMPLETE` |
| `008.14` | Long-context correctness (`test_qwen4_arch` + 2.3K & 4.6K real-model `4` parity) | `COMPLETE` |
| `008.15` | Cache eviction & memory-pressure controller (`Auto` transition + backpressure) | `COMPLETE` |
| `008.16` | SSD writeback & persistence (`recover_from_disk`, model/layout mismatch guard) | `COMPLETE` |
| `008.17` | Long-context attention performance (2.3K & 4.6K across `ram-only`, `hybrid`, `auto`) | `COMPLETE` |
| `008.18` | MoE & KV-cache coordination (`unified-adaptive` + `hybrid` coexistence) | `COMPLETE` |
| `008.19` | MTP & KV-cache coordination (`restore_mtp_checkpoint` `truncate()` rollback) | `COMPLETE` |
| `008.20` | Unified adaptive memory controller (`ram-only`, `ssd-backed`, `hybrid`, `auto` + CLI) | `COMPLETE` |
| `008.21` | Full benchmark matrix (`benchmarks/campaign_008_matrix.txt`) | `COMPLETE` |
| `008.22` | Regression & full test suite (`13/13` Release, Debug, Profile CPU-only) | `COMPLETE` |
| `008.23` | Independent Agent G audit (**PASS**) | `COMPLETE` |
| `008.24` | Final certification report, 12 artifacts, SHA-256 manifest & local commit | `COMPLETE` |

---

## 4. Benchmark Matrix Summary (`benchmarks/campaign_008_matrix.txt`)

### Short Context (Prompt 3: Python function, `20+64` tokens, `threads=6`, `prefill_batch=8`, 3 reps)

| Mode | Cold (Run 1) | Warm (Runs 2–3) | Med ITL (Run 2/3) | KV RAM / SSD (MB) | Prefetch Hit Rate |
|---|---:|---:|---:|---:|---:|
| `ram-only none` | 9.35 | 10.19 / 10.19 | 93.2 / 94.0 ms | 5.0 / 0 | N/A |
| `ram-only fp16` | 9.22 | 10.48 / 10.72 | 93.5 / 93.1 ms | 3.75 / 0 | N/A |
| `ram-only int8` | 9.56 | **10.78** / 10.68 | 92.8 / 93.8 ms | 3.13 / 0 | N/A |
| `hybrid (1 MB)` | 8.97 | 9.42 / 9.80 | 104.9 / 99.3 ms | 1.0 / 3.13 | 99.6% |
| `ssd-backed (1 MB)` | 8.96 | 10.08 / 9.79 | 100.3 / 99.8 ms | 1.0 / 3.13 | 99.6% |
| `auto (2 MB)` | 8.13 | 10.41 / 9.53 | 96.0 / 97.9 ms | 2.0 / 2.50 | 95.9% |
| `unified-adaptive + hybrid (2 MB) + MTP` | 9.76 | **11.09 / 11.07** | **86.5 / 81.9 ms** | 2.0 / 2.50 | 95.2% |

### Medium & Long Context (`threads=6`, `prefill_batch=8`, 2 reps)

| Workload & Mode | Prompt Tok | Prefill (Run 2) | Decode (Run 1 / Run 2) | Med ITL (Run 2) | KV RAM / SSD (MB) | Output |
|---|---:|---:|---:|---:|---:|---|
| `MED_2K_RAM_ONLY_NONE` | 2,327 | 11.65 tok/s | 5.09 / **6.00** tok/s | 167.3 ms | 92.5 / 0 | `<think></think>4` |
| `MED_2K_HYBRID_32MB` | 2,327 | 6.31 tok/s | 2.65 / 2.79 tok/s | 360.9 ms | 32.0 / 67.5 | `<think></think>4` |
| `MED_2K_HYBRID_FP16_32MB` | 2,327 | 9.26 tok/s | 3.92 / **4.23** tok/s | 248.9 ms | 32.0 / 18.75 | `<think>...` |
| `LONG_4K6_RAM_ONLY_FP16` | 4,627 | 7.32 tok/s | 4.20 / **4.42** tok/s | 241.4 ms | 92.5 / 0 | `...Answer: 4.</think>4` |
| `LONG_4K6_HYBRID_64MB` | 4,627 | 3.98 tok/s | 1.70 / 1.73 tok/s | 617.1 ms | 64.0 / 127.5 | `...Answer: 4.</think>4` |
| `LONG_4K6_AUTO_64MB` | 4,627 | 3.89 tok/s | 1.68 / 1.69 tok/s | 635.5 ms | 64.0 / 127.5 | `...Answer: 4.</think>4` |

---

## 5. Limitations & Recommended Campaign 009 Direction
- **Limitations:**
  1. When `ram_budget_bytes` is smaller than the `2,048`-token sparse attention working set (`~80 MB` in `F32`, `~40 MB` in `FP16`), every token decode re-reads evicted blocks from SSD (`1.73 tok/s` at 4.6K). Setting `ram_budget_bytes >= 128 MB` (or using `fp16`/`int8` compression) keeps the `2,048`-token sparse working set in RAM while paging older cold blocks to SSD.
  2. Prefill at `4,627` tokens takes `~632 s` (`7.32 tok/s`) on CPU/hybrid due to token-by-token sparse attention & DeltaNet recurrence.
- **Recommended Campaign 009:** Batched/parallel prefill kernels (GEMM for Q4_K_M projections + parallel attention prefill) to cut 4K–32K TTFT by 5–10x, plus selective `int8` KV RAM-residency default for `16K–64K` contexts on 32 GB RAM.
