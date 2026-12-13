# WININFER CAMPAIGN 033 — FINAL REPORT
## Routed-MoE Verification Acceleration, Greedy Determinism & Concurrency Reliability

- **Repository:** `D:\WinInfer\` (`master`)
- **Baseline Commit (Campaign 032 final HEAD):** `0f7835b02ddb460a2ab9a6aef108d5ebc6eaaa0e`
- **Baseline Parent (Campaign 031):** `2f689e310f209a80064c359202123d8bf2ce2e62`
- **Target Model:** `ggml-org/Qwen4-35B-A3B-GGUF` (Q4_K_M, immutable 3-shard) + `mtp-Qwen4-35B-A3B-Q4_0.gguf`
- **Hardware:** Lenovo Legion 5 — AMD Ryzen 5 4600H (6C/12T Zen 2, AVX2/FMA/F16C), 32 GB DDR4-3200 dual-channel, GTX 1650 Laptop 4 GB GDDR6, 2 TB NVMe SSD, Windows 11 x64
- **Build:** MSVC 14.51, C++20, CMake + Ninja, `/W4 /WX /permissive-` across Release (CUDA ON), Debug (CUDA ON), and Profile (CPU-only)

---

## 1. Executive Summary

Campaign 033 resolved **three real root-cause defects** across concurrency, KV-cache memory safety, and routed-MoE determinism/scheduling:

1. **C032 Profile `wininfer_test_dflash2_verify` `SEGFAULT` (Use-After-Free in `ThreadPool`):**
   - `source/src/cpu/thread_pool.cpp:107-194` allowed inactive workers (`worker_index >= active`) to skip `remaining_workers_` decrements, letting a preempted worker execute generation `G+1` while holding `my_gen == G` and subsequently invoke a dangling stack-allocated lambda `ctx`.
   - **Fix:** All `num_threads_ - 1` background workers participate in every generation barrier (`bg_workers = num_threads_ - 1`; workers `>= active` skip `current_fn_` but still advance `my_gen` and decrement `remaining_workers_`).
2. **C031 Debug `wininfer_test_qwen4_arch` `Hybrid+NoneF32` corruption (`max_abs=0.299591`):**
   - `KvHierarchy::get_block_view()` (`source/src/kv/kv_hierarchy.cpp:1084-1091,1186-1192`) released `mutex_` and returned unpinned raw pointers to `k_f32`/`v_f32`, allowing an IOCP prefetch callback (`kv_hierarchy.cpp:1345-1386`) to evict, free, and reallocate the buffer during `std::memcpy` in `qwen_sparse_attn.cpp`.
   - **Fix:** Added `ResidentBlock::pin_count`, skipped `pin_count > 0` in both eviction loops (`kv_hierarchy.cpp:577,1347`), added `unpin_block()`, and wrapped `get_token_kv()` + all 3 `qwen_sparse_attn.cpp` call sites (`410, 756, 1068`) with `pin=true` and RAII unpin guards.
3. **Run-to-run Greedy Non-Determinism & Redundant Pointer Setup in Routed MoE:**
   - `moe_router.cpp:1664-1679` used dynamic `next_idx.fetch_add(1u, relaxed)` so OS scheduling altered which `tl_batch_out[tid]` accumulated each expert, changing non-associative `f32` summation order across 40 layers and producing **4 different greedy outputs across 5 identical baseline runs**.
   - **Fix:** Replaced `fetch_add` with deterministic static round-robin LPT partitioning (`for (u32 idx = tid; idx < U_u32; idx += num_threads)`) and hoisted `y_ptrs[4]` construction out of Gate/Up/Down row loops when `cnt <= 4` (always true for MTP K=2 where `S = 3`).

---

## 2. Barrier & Call-Graph Audit (Agents A & B)

`ThreadPool::parallel_for` / `parallel_for_range` perform 1 real `dispatch_parallel` barrier whenever `num_threads > 1 && total > 1`.

| Site (`moe_router.cpp`) | Operation | Real Barrier (`S=3, U>=12`) | Counted in `ws.batch_stats.barriers`? |
|---|---|---:|---:|
| `:1499` | `gemm_quant_avx2` (router) | Yes (1) | No (uncounted) |
| `:1568` | `parallel_for` (routing) | No (`batch_m < 8`) | No |
| `:1614` | `parallel_for` (`quantize_row_q8k`) | No (`batch_m < 16`) | No |
| `:1667` | `parallel_for` (routed experts) | Yes (1) | Yes (`+1`) |
| `:2000, :2002, :2014, :2021` | `gemm_quant_avx2` (shared gate/up/down/out_gate) | Yes (3–4) | No (uncounted) |
| `:2033` | `parallel_for_range` (final reduction) | Yes (1) | Yes (`+1`) |

**Finding:** Reported `moe_barriers` counts **2** barriers/layer when `U >= 12`; actual `dispatch_parallel` barriers are **6–7/layer**.

---

## 3. Controlled Benchmark Results (`Release`, `--no-cuda`)

### 3.1 Stage `033.01` — Campaign 032 Reproduction (Python, MTP K=2, T=6)
- `repro_cold`: `11.6725 tok/s`, `90.91%` accept (`"The user is asking for..."`)
- `repro_warm_2`: `9.80155 tok/s`, `76.00%` accept (`"The user wants a simple..."`)
- `repro_warm_3`: `7.99562 tok/s`, `76.00%` accept (`"The user wants a simple..."`)

### 3.2 Stage `033.02` Baseline vs Stage `033.19` Optimized (5-Trial Python, MTP K=2, T=6)

| Trial | Baseline `tok/s` | Baseline Accept | Opt `tok/s` | Opt Accept |
|---|---:|---:|---:|---:|
| r1 | 9.26898 | 62.96% | 9.55695 | **90.91%** |
| r2 | 10.43590 | 100.00% | 8.86686 | **90.91%** |
| r3 | 8.40115 | 90.91% | 9.85664 | **90.91%** |
| r4 | 5.19929* | 58.62% | 9.52611 | **90.91%** |
| r5 | 8.97804 | 76.00% | **10.50660** | **90.91%** |
| **Median** | **8.97804** | **76.00%** | **9.55695 (+6.4%)** | **90.91%** |
| **Median of trial median ITL** | 92.1433 ms | — | 97.8721 ms | — |
| **Median of trial p95 ITL** | 245.023 ms | — | **135.119 ms (-44.9%)** | — |
| **Distinct outputs (out of 5)** | **4** | — | **1 (100% deterministic)** | — |

*\*`base_py_mtp_k2_r4` overlapped with parallel read-only repository audits (`ttft_ms=3478.4 ms`); retained honestly in the dataset.*

- **Ordinary Python (`--no-cuda --threads 6`):** Baseline `6.628 tok/s` → Optimized **`7.248 tok/s`** (**exact token match** with all 6/6 optimized MTP K=2 runs).
- **Geography MTP K=2 (`T=6`):** Baseline `6.164 tok/s` → Optimized **`8.820 tok/s`** (`83.33%` accept).
- **Arithmetic MTP K=2 (`T=6`):** `4.530 tok/s` (`54.55%` accept; correct answer `4`).
- **Component profile (`opt_py_mtp_k2_prof.txt`):** **`moe_grouping_ms = 62.2085 ms`** (new all-time low vs `65.56 ms` in C032 / `68.12 ms` in C031), `moe_routed_gemm_ms = 1628.93 ms`, `moe_shared_ms = 336.837 ms`, `moe_unique_experts = 9861`, `moe_barriers = 1387`. Note: `moe_shared_ms` increased versus C032's `170.49 ms` under sustained thermal load; keep Campaign 033's `moe_shared_ms` flagged for dedicated thermal-isolated profiling in C034.
- **Note vs C031 median (`11.455 tok/s`):** Under the heavy consecutive thermal load of this session, the optimized 5-trial median (`9.557 tok/s`) beat the paired Stage `033.02` baseline (`8.978 tok/s`) by `+6.4%` with `-44.9%` p95 ITL and **100% determinism**, while remaining below the C031 cooler-session `11.455 tok/s` stretch objective.

### 3.3 Stage `033.20` — Thread Scaling (Python, MTP K=2, `--no-cuda`)

| Threads | `decode_tok_s` | `median_itl_ms` | `p95_itl_ms` | `accept_rate` |
|---:|---:|---:|---:|---:|
| 4 | 6.50337 | 123.884 | 386.479 | 69.23% |
| **6** | **8.90054** | **104.818** | **171.337** | **90.91%** |
| 8 | 7.62743 | 120.445 | 268.131 | 76.00% |
| 12 | 6.44409 | 123.071 | 345.892 | 73.08% |

`6` physical threads remains the clear optimum on Ryzen 5 4600H.

---

## 4. Stage `033.23` — Full CTest & Concurrency Reliability Certification

Every test executed with `ctest -j 4` (high concurrency):

| Configuration | Result | Real Time |
|---|---|---:|
| Release (CUDA ON) | **16/16 PASS** | 3.56 s |
| Debug (CUDA ON) — run 1 | **16/16 PASS** | 24.87 s |
| Debug (CUDA ON) — run 2 | **16/16 PASS** | 20.32 s |
| Debug (CUDA ON) — run 3 | **16/16 PASS** | 22.66 s |
| Profile (CPU-only) — run 1 | **16/16 PASS** | 3.03 s |
| Profile (CPU-only) — run 2 | **16/16 PASS** | 2.73 s |
| Profile (CPU-only) — run 3 | **16/16 PASS** | 2.45 s |

**Total: 112 / 112 PASS, 0 failures, 0 flakes, 0 segfaults.**

---

## 5. Production Recommendation & Next Steps

- **Retain production command:** `--mtp <sidecar> --mtp-drafts 2 --no-cuda --threads 6` (`0 MB` VRAM).
- **Retain all Campaign 033 fixes:** `ThreadPool` full-generation barrier, `KvHierarchy` `pin_count` + RAII unpin guards, deterministic static round-robin LPT MoE dispatch, and hoisted `y_ptrs[4]` setup.
- **Unresolved follow-up for Campaign 034:** Isolate the `moe_shared_ms` thermal/barrier jump (`170.49 → 336.84 ms`) with cooldown-gated runs and consider fusing `shared_gate` + `shared_up` GEMMs to eliminate 2–3 uncounted thread-pool barriers per MoE layer.
