# WININFER CAMPAIGN 007 — FINAL REPORT
## Expert Cache Intelligence, Physical Memory Traffic & Adaptive Execution

- **Project:** WinInfer (`D:\WinInfer\`)
- **Campaign:** 007 (Stages `007.00`–`007.24`)
- **Branch / Baseline Commit:** `master` @ `7fd85a35da658e31403ba60e95bb7cf6064ef39c` (Campaign 006 final commit)
- **Model:** `ggml-org/Qwen4-35B-A3B-GGUF` (revision `a13293c9b6e09d4a3d767b3f5cad8e0b8491eb11`, Q4_K_M, 3 shards)
- **MTP Sidecar:** `mtp-Qwen4-35B-A3B-Q4_0.gguf` (`1,087,188,640` bytes, SHA-256 `a0ffbc982c16e9a51d47a1cd71259ee1aef68bcf37f1435b1d6df23949e2ae57`)
- **Hardware:** Lenovo Legion 5 15ARH05 (AMD Ryzen 5 4600H 6C/12T AVX2/FMA/F16C, 32 GB DDR4-3200 dual-channel, NVIDIA GeForce GTX 1650 Laptop 4 GB GDDR6 SM 7.5 PCIe Gen 3 x8, driver `621.14`, CUDA `13.4`, 2 TB NVMe SSD, Windows 11 x64)
- **Build:** MSVC + CMake + Ninja, C++20 (`/W4 /WX /permissive-`)
- **Runtime Independence:** Zero `llama.cpp` or `ggml` runtime dependencies or copied code.

---

## 1. Executive Summary

Campaign 007 instrumented WinInfer with OS-level physical memory/I/O telemetry (`--memory-stats`), implemented a 4-policy `ExpertCache` subsystem (`lru`, `lfu`, `slru`, `cost_aware`) with generation-ID staleness guards and speculative-pollution protection, and implemented concurrent GPU shared-expert execution (`--mode adaptive-execution` / `--shared-gpu`) that overlaps the `127.5 MiB` Q8_0 shared expert on the GTX 1650 behind CPU routed-expert computation.

### Key Verified Findings
1. **Physical vs. Logical Memory Traffic (`--memory-stats`):**
   - Logical active tensor reads during a 64-token Python decode are `199,773 MB` (~`3.12 GB/tok`).
   - On **cold Run 1** (mmap unpopulated), Win32 `GetProcessIoCounters` and `GetProcessMemoryInfo` measured `865` OS read operations (`13.52 MB` = exact PLE SSD pager bytes `ple_ssd_mb`), `893,378` page faults, and `10,775 MB` working set.
   - On **warm Runs 2–5**, OS page faults drop to **`0`** (`0–17`), OS read ops drop to **`0`**, and `ple_ssd_mb` drops to **`0`** because model weights and PLE pages remain resident in the Windows standby/working set.
   - **PCIe Traffic:** Baseline moves `219.023 MB` H2D and `227.591 MB` D2H per 64-token decode (`~6.98 MB/tok` total PCIe). `adaptive-execution` increases PCIe traffic to `238.711 MB` H2D / `247.278 MB` D2H (`+19.69 MB` each direction). `unified-adaptive` (with MTP `K=2`, `2088 MiB` VRAM) reduces H2D to `65.531 MB` while D2H is `233.584 MB`.
   - **Hardware DRAM Controller Counters:** User-mode Win32 cannot read AMD Ryzen 5 4600H UMC hardware DRAM counters without a kernel driver (`UNAVAILABLE_USERMODE`).
2. **ExpertCache Policy Comparison (`128`-token Python, `2048 MB` vs `4096 MB`):**
   - At `512 MB` (`227` slots across 40 layers = `5.67 < top_k=8`), all policies thrash to **`0.00%` hit rate**.
   - At `2048 MB`: `slru` `47.91%`, `lfu` `58.91%`, `lru` `61.68%`, **`cost_aware` `62.08%`**.
   - At `4096 MB`: `slru` `72.43%`, `lru` `77.50%`, `lfu` `77.84%`, **`cost_aware` `78.37%`** (lowest evictions: `6,969`).
   - **Negative Result (`--expert-cache-copy`):** Copying experts into a contiguous RAM staging arena copied `34,020 MB` and degraded decode from `10.17 tok/s` to `5.454 tok/s`. Zero-copy residency tracking (`staging_copy_mb=0`) avoids this penalty.
3. **Concurrent GPU Shared-Expert Overlap (`adaptive-execution`):**
   - Profiling (`--profile`) confirmed `moe_shared` CPU time dropped from **`5.37 ms/tok` to `0.70 ms/tok` (`7.67x` hidden)** and `fwd` dropped from `99.62 ms` to `94.80 ms` in single-run comparison (`10.680 tok/s`).
   - However, in the 5-repetition matrix and Agent G's independent reproduction, `adaptive-execution` (`10.5721 tok/s` warm median with `--profile`; `10.29–10.34 tok/s` Agent G) did **not** beat `baseline` (`10.7137 tok/s` warm median; `10.21–10.60 tok/s` Agent G) because `shared_expert_async` trades CPU shared-expert time for `+19.69 MB` H2D/D2H PCIe transfers and WDDM GPU contention.
4. **End-to-End Best Throughput & Correctness:**
   - **`unified-adaptive`** (`4096 MB` `cost_aware` `ExpertCache` + `EMA adaptive MTP K=2`) achieved **`11.5225 tok/s` warm median** (`mean=11.5026`, `std=0.0825`, `median_itl=77.28 ms`, `accept_rate=83.871%`) on Prompt 3 (Python 64 tok) and **`12.5787 tok/s` warm median** (`run2=12.8731`, `median_itl=72.01 ms`, `accept_rate=100%`) on Prompt 2 (France).
   - Greedy parity (`"Hello"` -> `", I'm trying to use"`) and semantic correctness (`"What is 2 + 2?"` -> `4`, `"capital of France"` -> `Paris`) are 100% preserved, and **10/10 CTest** pass across Release, Debug, and Profile (CPU-only).

---

## 2. Seven-Agent Ownership & Contributions

| Agent | Role | Campaign 007 Contributions |
|---|---|---|
| **Agent A** | Physical Memory Traffic & Coordinator | Stage orchestration, `PhysicalMemoryStats` (`GetProcessMemoryInfo`, `GetProcessIoCounters`, `PlePager::bytes_paged_in`, PCIe H2D/D2H counters), `--memory-stats` CLI integration, roofline accounting, final report & manifests. |
| **Agent B** | Expert Cache Intelligence | Designed and implemented `ExpertCache` (`LRU`, `LFU`, `SLRU`, `CostAware`) in `expert_cache.hpp/.cpp`, generation-ID staleness guard, speculative pollution guard, zero-copy vs staging-copy ablation, `wininfer_test_expert_cache`. |
| **Agent C** | Predictive Prefetch & Routing Intelligence | Preserved `ExpertPredictor` (`49.21%` precision / `27.33%` recall on Python), verified router-authority invariant (`_mm_prefetch` hints only), integrated predictor telemetry with `ExpertCache`. |
| **Agent D** | SSD/RAM/VRAM Placement | Audited PLE SSD pager (`13.52–14.75 MB` cold -> `0 MB` warm), NVMe SSD benchmark (`wininfer_bench_storage.exe`: `985.80 MB/s` seq 1MB QD8, `46.59 MB/s` rand 4KB QD1), zero-copy mmap vs staging copy analysis. |
| **Agent E** | Quantization & Kernel Optimization | Verified Q4_K_M / Q8_0 / IQ4_NL kernels (`10/10` CTest), `kernel_swiglu_mul` CUDA kernel for GPU shared-expert fusion, documented that original Q4_K_M weights remain unmodified. |
| **Agent F** | Adaptive Execution & Benchmarking | Implemented `shared_expert_async` / `shared_expert_finish` concurrent GPU overlap (`adaptive-execution` / `--shared-gpu`), unified `--mode unified-adaptive` / `cache-aware-mtp`, ran 5-rep certification matrix. |
| **Agent G** | Independent Auditor | Independently verified baseline SHA `7fd85a35da658e31403ba60e95bb7cf6064ef39c`, zero `llama.cpp`/`ggml` dependencies, all 4 GGUF SHA-256 hashes, `10/10` CTest (Release/Debug/Profile), router authority, `"Hello"` parity, and live 3-rep reproduction. |

---

## 3. Campaign Stage Ledger (`007.00`–`007.24`)

| Stage | Description | Status | Evidence |
|---|---|---|---|
| `007.00` | Baseline & Hardware Integrity (`HEAD=7fd85a35`, `D:` `72.77 GiB` free, 4 GGUF SHA-256 verified) | **Done** | Verified locally & by Agent G |
| `007.01` | Campaign 006 Reproduction (`10.497` baseline, `10.164` pred-prefetch, `11.292` EMA MTP, `"Hello"` parity) | **Done** | `benchmarks/campaign_007_c06_repro.txt` |
| `007.02` | Physical Memory & I/O Telemetry (`--memory-stats` Win32 + PCIe + PLE SSD counters) | **Done** | `qwen4_engine.cpp`, `cuda_backend.cpp` |
| `007.03` | NVMe Storage Microbenchmark (`wininfer_bench_storage.exe`) | **Done** | `benchmarks/campaign_007_storage_bench.txt` |
| `007.04` | Roofline & Bandwidth Accounting (Logical `199.8 GB` vs OS/PCIe/SSD) | **Done** | `benchmarks/campaign_007_cache_and_exec.txt` |
| `007.05`–`007.09` | `ExpertCache` Design, `LRU`/`LFU`/`SLRU`/`CostAware`, Generation Guard, `wininfer_test_expert_cache` | **Done** | `expert_cache.hpp/.cpp`, `test_expert_cache.cpp` |
| `007.10` | `512 MB` & Staging-Copy (`--expert-cache-copy`) Negative Result Experiments | **Done** | `benchmarks/campaign_007_cache_and_exec.txt` |
| `007.11` | `2048 MB` & `4096 MB` Policy Sweep (`cost_aware` `78.37%` hit rate) | **Done** | `benchmarks/campaign_007_cache_policies.txt` |
| `007.12`–`007.13` | `ExpertPredictor` + `ExpertCache` Integration & Router-Authority Verification | **Done** | `moe_router.cpp` |
| `007.14`–`007.18` | `kernel_swiglu_mul` + `shared_expert_async` Concurrent GPU Overlap (`adaptive-execution`) | **Done** | `cuda_kernels.cu`, `cuda_backend.cpp`, `moe_router.cpp` |
| `007.19`–`007.20` | Unified Controller (`cache-aware-mtp`, `unified-adaptive`) & CLI Wiring | **Done** | `cli/main.cpp`, `qwen4_engine.cpp` |
| `007.21` | 5-Repetition Certification Benchmark Matrix (P1, P2, P3, `"Hello"`) | **Done** | `benchmarks/campaign_007_matrix.txt` |
| `007.22` | Full Build & CTest Matrix (`10/10` Release, Debug, Profile CPU-only) | **Done** | CTest across 3 configurations |
| `007.23` | Independent Agent G Audit | **Done** | **PASS** (with honest caveats) |
| `007.24` | Final Report, 14 Manifests, SHA-256 Sums & Local Commit | **Done** | This report & `manifests/WININFER_CAMPAIGN_007_*` |

---

## 4. Certification Benchmark Matrix (`benchmarks/campaign_007_matrix.txt`)

Prompt 3 (`Write a Python function that returns the square of an integer.`, `threads=6`, `prefill_batch=8`, `max_tokens=64`, `repeat=5`, warm summary = Runs 2–5):

| Mode | Cold (Run 1) | Warm Median | Warm Mean ± Std | Med ITL | p95 ITL | RAM / VRAM (MB) |
|---|---:|---:|---:|---:|---:|---:|
| `baseline` | 9.6383 | 10.7137 | 10.6815 ± 0.1717 | 91.56 ms | 122.99 ms | 10775 / 2292 |
| `adaptive-execution` (`--profile`) | 9.5482 | 10.5721 | 10.4859 ± 0.3168 | 93.83 ms | 117.17 ms | 10877 / 2419 |
| `adaptive-cache` (`4096 MB`, `cost_aware`) | 9.7735 | 10.5765 | 10.5721 ± 0.0499 | 94.30 ms | 116.08 ms | 10775 / 2292 |
| `cache-aware-mtp` (`4096 MB`, `K=2`) | 10.2887 | 11.5004 | 11.4663 ± 0.1575 | 78.53 ms | 109.72 ms | 11679 / 2088 |
| `unified-adaptive` (`4096 MB`, `K=2`) | 10.2798 | **11.5225** | **11.5026 ± 0.0825** | **77.28 ms** | 139.22 ms | 11679 / 2088 |

Additional Prompt Verification (`repeat=3`, warm = Runs 2–3):
- **Prompt 1 (`What is 2 + 2? Answer concisely.`, `adaptive-execution`):** Cold `8.1315`, Warm Median **`10.9459 tok/s`**, Output: `<think>We need answer concise. "4".</think>4`
- **Prompt 2 (`What is the capital of France? Answer with one city.`, `unified-adaptive`):** Cold `9.2862`, Warm Median **`12.5787 tok/s`** (`run2=12.8731`, `accept_rate=100%`), Output: `<think>The user asks a simple factual question: capital of France. Answer with one city: Paris.</think>Paris`
- **Raw `"Hello"` (`--raw --max-tokens 6 --mode adaptive-execution`):** Output: `, I'm trying to use` (exact Campaign 003–006 greedy parity).

---

## 5. Independent Agent G Audit Summary

Agent G (`79a46e0d-3c70-43eb-b996-dd696a9f8a61`) independently verified:
- **PASS:** Git baseline `7fd85a35da658e31403ba60e95bb7cf6064ef39c`, zero `llama.cpp`/`ggml` dependencies, Campaign 001–006 artifacts untouched, all 4 GGUF SHA-256 hashes intact.
- **PASS:** `10/10` CTest in Release (`1.33s`), Debug (`10.94s`), and Profile CPU-only (`0.93s`).
- **PASS:** Router authority invariant and `shared_expert_async` mathematical equivalence verified in source.
- **PASS with Honest Caveats:** Independently reproduced `"Hello"` parity, `2 + 2 = 4`, `baseline` (`10.21–10.60 tok/s`), `adaptive-execution` (`10.29–10.34 tok/s`), `adaptive-cache` (`10.50–10.66 tok/s`, `77.7431%` hit rate), and `unified-adaptive` (`11.00–11.45 tok/s`, `83.871%` MTP accept). Concluded that `adaptive-execution` and zero-copy `adaptive-cache` do not materially outperform `baseline` on warm OS-cached runs, while `unified-adaptive` delivers the highest sustained throughput via EMA adaptive MTP.
