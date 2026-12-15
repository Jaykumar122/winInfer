# WININFER CAMPAIGN 050 — FINAL REPORT
## SSD-Backed KV-Cache Hierarchy, Long-Context Memory Management & Asynchronous Prefetch Optimization

- **Repository:** `D:\WinInfer\` (branch `master`)
- **Baseline Commit (Campaign 049 final HEAD):** `7a17c7592bcc1f7256381b9d270f63c8111d94b1`
- **Campaign 048 Parent:** `f7ede042ce458b35619d69edf2ba71018b8a6480`
- **Target Model:** `ggml-org/Qwen4-35B-A3B-GGUF` (Q4_K_M, immutable 3-shard) + `mtp-Qwen4-35B-A3B-Q4_0.gguf`
- **Hardware:** Lenovo Legion 5 — AMD Ryzen 5 4600H (6C/12T Zen 2, AVX2/FMA/F16C), 32 GB DDR4-3200 dual-channel, GTX 1650 Laptop 4 GB GDDR6, NVMe SSD (`D:` NTFS, 80.86 GB free at start), Windows 11 x64
- **Build:** MSVC 14.51, C++20, CMake 4.4.4, Ninja 1.13.0, `/W4 /WX /permissive-`
- **Production Baseline Command:** `--mtp <sidecar> --mtp-drafts 2 --no-cuda --threads 6`

---

## 1. Executive Summary & Architecture Decisions

Campaign 050 evaluated WinInfer's tiered RAM/SSD `KvHierarchy` and `KvBlockStore` for long-context KV-cache overflow, audited IOCP prefetch and KV compression, fixed two storage/telemetry bugs, and verified short-context non-regression.

1. **Qwen4 KV Sizing & Architecture (`050.03`–`050.04`):**
   - Qwen4-35B-A3B has **10 full-attention layers** (`num_key_value_heads = 2`, `head_dim = 256`, default `block_size_tokens = 64`):
     - **FP32 (`none`)**: `40,960 B/tok` (40 KiB/tok; `256 KiB` per 64-token layer-block; `~97.4 MB` at 2.4K tokens, `~198 MB` at 4.95K tokens).
     - **FP16 (`fp16`)**: `20,480 B/tok` (20 KiB/tok).
     - **INT8 (`int8`)**: `10,400 B/tok`.
   - `KvCacheMode::RamOnly` (default) and `KvCacheMode::Auto` (when within `--kv-ram-budget`) issue **zero SSD I/O**.

2. **KV Block-Size I/O Sweep (`050.07`, 512 MiB unbuffered IOCP, QD=4):**
   - `16 KiB`: Rand Read `179.77 MB/s` (`p50 = 336.1 us`), Rand Write `332.45 MB/s`.
   - `64 KiB`: Rand Read `433.20 MB/s` (`p50 = 569.9 us`), Rand Write `1,023.01 MB/s`.
   - `256 KiB` (default 64-token FP32 block): Rand Read `1,077.20 MB/s` (`p50 = 908.6 us`), Rand Write `2,063.66 MB/s` (`p50 = 476.3 us`).
   - `576 KiB`: Rand Read `1,459.50 MB/s` (`p50 = 1,507.6 us`), Rand Write `2,226.06 MB/s`.

3. **2.3K-Token (`2,435` prompt + `32` gen) Comparison (`050.05`, `050.13`, `050.18`):**
   - **`ram-only` (FP32):** `prefill = 22.1922 tok/s`, `decode = 6.97516 tok/s`, `verify_ms = 3,578.49 ms`, `accept_rate = 69.2308%` (`18/26`), `peak_ram_mb = 17,645 MB`.
   - **`hybrid` 64 MB + prefetch:** **Exact output & acceptance parity (`69.2308%`), `0` checksum errors**, `decode = 6.04086 tok/s`, `verify_ms = 4,575.87 ms`, `ssd_reads = 8,095` (`2,055.37 MB`), `ssd_writes = 180` (`45.70 MB`), **`prefetch_hits = 4,214 / 4,612` (`91.37%`)**.
   - **`hybrid` 64 MB + no-prefetch:** **Exact parity**, `decode = 5.76534 tok/s`, `verify_ms = 4,821.55 ms` — async IOCP prefetch improved hybrid decode by **`+4.8%`**.
   - **`fp16` / `int8` (RAM-only):** `7.35837 tok/s` (`70.8333%` acc) and `8.1533 tok/s` (`56.6667%` acc) — faster than FP32, but **changed greedy output** relative to FP32.

4. **4.6K-Token (`4,955` prompt + `32` gen) Comparison (`050.21`):**
   - **`ram-only`:** `prefill = 24.0136 tok/s`, `decode = 10.8105 tok/s`, `verify_ms = 2,319.76 ms`, `accept_rate = 83.3333%` (`20/24`), `peak_ram_mb = 18,302 MB`.
   - **`hybrid` 64 MB + prefetch (thrashing):** **Exact parity (`83.3333%`), `0` checksum errors**, `prefill = 4.77254 tok/s`, `decode = 3.29644 tok/s`, `ssd_reads = 73,547` (`18,674 MB`, `ssd_read_ms = 90,692.5 ms`), `prefetch_hits = 16,636 / 17,094` (`97.32%`).
   - **`hybrid` 128 MB + prefetch:** **Exact parity (`83.3333%`), `0` checksum errors**, `prefill = 21.8058 tok/s` (`-9.2%` vs RAM), `decode = 4.77487 tok/s` (`+44.8%` vs 64 MB), `ssd_reads = 24,943` (`6,333.18 MB`, `ssd_read_ms = 34,721.5 ms`), **`prefetch_hits = 9,055 / 9,055` (`100.00%`, `0` wasted)**.

5. **Code Fixes Implemented (`050.09`–`050.15`):**
   - **`KvBlockStore::erase_from` (`source/src/kv/kv_block_store.cpp`):** Invalidates erased slot headers on disk (writes 4 KiB zeroed header + drains IOCP) so `recover_from_disk()` cannot resurrect truncated/reset blocks; verified with new `test_erase_from_truncation` re-open check in `source/tests/test_kv_block_store.cpp`.
   - **SSD Timing Telemetry (`source/include/wininfer/kv/kv_hierarchy.hpp`, `source/src/kv/kv_hierarchy.cpp`):** Populated `ssd_read_us_` and `ssd_write_us_` so `--kv-stats` reports real SSD I/O latency.

6. **Promotion & Architecture Decisions (`050.23`):**
   - **RAM-only (`KvCacheMode::RamOnly`):** **`DEFAULT-ON`** (production fallback; optimal whenever KV fits in 32 GB RAM).
   - **Hybrid RAM/SSD Overflow (`--kv-cache-mode hybrid` / `auto`):** **`OPT-IN EXPERIMENTAL`** (bit-exact parity and 91–100% prefetch hit rate, but slower than RAM-resident execution when RAM is available; intended for RAM-constrained long contexts).
   - **KV Compression (`fp16` / `int8`):** **`OPT-IN EXPERIMENTAL`** (faster, but alters greedy output relative to FP32).
   - **Active SSD Expert Paging:** **`REJECTED`** (unchanged from Campaign 049).
   - **C045 `MOE_SPLIT_EXACT` & C046 `SHARED_C046_OPT`:** **`DEFAULT-ON`**; C047/C048 flags remain **`OPT-IN EXPERIMENTAL`** / default-OFF.

---

## 2. Short-Context Non-Regression, Multi-Prompt & Thread Sweep

- **Short-Context `auto` (`--kv-ram-budget 512`) vs `ram-only` (`050.20`):** `0` SSD reads, `0` SSD writes, `0` prefetches, exact output and `82.6087%` acceptance parity (`11.6122` vs `8.80617 tok/s`).
- **Multi-Prompt Parity (`050.19`, `auto` vs `ram-only`, `4/4` exact output & acceptance parity, `0` SSD I/O):**
  - `py`: `10.8158` vs `12.1934 tok/s` (`82.6087%`)
  - `geo`: `9.9912` vs `9.4202 tok/s` (`72.2222%`)
  - `arith`: `9.2672` vs `10.1271 tok/s` (`77.7778%`)
  - `long`: `13.1278` vs `13.6925 tok/s` (`90.9091%`)
- **Thread Sweep (`050.22`, `auto 512 MB`):** `t4=10.48820` (`90.91%`), `t6=12.41270` (`82.61%`), `t8=11.96490` (`90.91%`), `t12=10.62050` (`79.17%`). `--threads 6` retained.

---

## 3. Verification & Independent Audit (`050.24`)

- **Final CTest Matrix (5 runs, 16 tests each):** `release` (16/16), `debug` (32/32), `profile` (32/32) = **`80/80 PASS`**.
- **Cleanup:** Temporary `D:\WinInfer\cache\kv_c050` and `D:\WinInfer\artifacts\campaign_050\kv_io_test.bin` removed; model shards untouched.
- **Agent G Independent Audit:** **`PASS`**.
