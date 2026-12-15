# WININFER CAMPAIGN 049 — FINAL REPORT
## SSD Performance Characterization, Asynchronous Expert Paging & MoE Optimization Certification

- **Repository:** `D:\WinInfer\` (branch `master`)
- **Baseline Commit (Campaign 048 final HEAD):** `f7ede042ce458b35619d69edf2ba71018b8a6480`
- **Campaign 047 Parent:** `cad3ed198c3663a8b7395af1b0d2e7f2dff21906`
- **Target Model:** `ggml-org/Qwen4-35B-A3B-GGUF` (Q4_K_M, immutable 3-shard) + `mtp-Qwen4-35B-A3B-Q4_0.gguf`
- **Hardware:** Lenovo Legion 5 — AMD Ryzen 5 4600H (6C/12T Zen 2, AVX2/FMA/F16C), 32 GB DDR4-3200 dual-channel, GTX 1650 Laptop 4 GB GDDR6, NVMe SSDs (`D:` NTFS, 255.1 GB total, 81.20 GB free), Windows 11 x64
- **Build:** MSVC 14.51, C++20, CMake 4.4.4, Ninja 1.13.0, `/W4 /WX /permissive-`
- **Production Baseline Command:** `--mtp <sidecar> --mtp-drafts 2 --no-cuda --threads 6`

---

## 1. Executive Summary & Decisions

Campaign 049 investigated two questions: (A) whether the user's reported 3.2–3.7 GB/s (3.4–3.8 GB/s) SSD throughput reflects sustained physical NVMe bandwidth and can accelerate WinInfer via expert paging, and (B) whether Campaign 048's `MOE_DYNAMIC_SCHED_C048` and `SWIGLU_AMAX_C048` provide a repeatable end-to-end gain in a 2×2 factorial experiment.

1. **SSD Characterization (`049.02`–`049.07`, 1 GiB temporary file `ssd_test.bin`, cleaned up after run):**
   - **Sustained Unbuffered Physical NVMe (10s, 1 MiB, QD=8, 2 readers):** **`3,271.54 MB/s` (~3.27 GB/s)** (`p50 = 4888.2 us`, `p99 = 5311.7 us`).
   - **Buffered Warm-Cache Sequential:** **`3,426.65 MB/s`** (1 MiB QD8) and **`4,265.60 MB/s`** (4 MiB QD8).
   - **Classification:** The user's `3.2–3.7 GB/s` (`3.4–3.8 GB/s`) observation (original tool/method unclassified) is consistent with **large-block, multi-reader / high-QD sequential NVMe reads (`~3.27 GB/s` sustained unbuffered)**, amplified up to `3.4–4.3 GB/s` when Windows filesystem caching is active.
   - **576 KiB Expert-Tensor Random Read (`589,824 B` = exact Q4_K expert tensor size):** Saturates at **`3,009.52 MB/s`** by QD=4 (`5,350.3 IOPS`, `p50 = 738.1 us`, `p99 = 872.7 us`).
   - **Why Active SSD Expert Paging Is Rejected:** An MTP K=2 verification run accesses `10,396` unique experts (`1.69 MiB` each = `17.55 GB`). Even at saturated `3,009.52 MB/s`, pure SSD I/O would take **`5.83 s`** — **2.6× slower** than the entire RAM-resident `verify_ms` (`2.21 s`) and **4.0× slower** than `moe_routed_gemm_ms` (`1.44 s`), while the 35B Q4_K_M model already fits in 32 GB RAM (`peak_ram_mb ≈ 9,995 MB`).

2. **Campaign 048 2×2 Factorial & Clean 12-Pair `DynSched` A/B (`049.15`–`049.22`):**
   - **48-Trial 2×2 Factorial (`fact_r1..12_{A,B,C,D}`, `48/48` exact output & `82.6087%` acceptance parity):**
     - `A (OFF/OFF)`: median `11.13175`, mean `9.92228`, sd `2.30675`
     - `B (DynSched/OFF)`: median `11.00125`, mean `11.16163`, sd `0.98303` (`B-A` paired median `+0.68471`, `8/12` wins, `verify_ms` `-172.96 ms`)
     - `C (OFF/SwiGLU_Amax)`: median `10.79615`, mean `10.19648`, sd `2.00676` (`C-A` paired median `-0.29890`, `5/12` wins, `verify_ms` `+59.64 ms`)
     - `D (ON/ON)`: median `10.84845`, mean `10.29678`, sd `1.89054` (`D-A` paired median `+0.25831`, `8/12` wins)
     - Main effects: `DynSched` median `+0.48847` (`mean +0.66982`); `SwiGLU_Amax` median `-0.17805` (`mean -0.29532`); Interaction `(D-C)-(B-A)` median `-0.73199` (`mean -1.13905`).
   - **Clean, Thermally Rested 12-Pair `DynSched` A/B (`dyn_p1..12`, `12/12` exact parity):**
     - `B` (`DynSched` alone) **lost `9/12` pairs**: `cand_med = 10.54925` vs `base_med = 11.16480 tok/s`, **paired median `-0.81145 tok/s`**, `verify_ms` `+167.61 ms` (`3/12` faster).
     - On the multi-prompt matrix (`4/4` exact parity), `DynSched=1` was slower on **all 4 prompts** (`py`, `geo`, `arith`, `long`).
     - This confirms `B`'s apparent advantage in the 48-trial factorial was a thermal-outlier artifact in `A`, not a real speedup.

3. **Promotion & Architecture Decisions (`049.23`):**
   - **Campaign 045 `MOE_SPLIT_EXACT`:** **`DEFAULT-ON`** (preserved).
   - **Campaign 046 `SHARED_C046_OPT`:** **`DEFAULT-ON`** (preserved).
   - **Campaign 047 `WININFER_ENABLE_Q4K_VEC_EPILOGUE_C047`:** **`OPT-IN EXPERIMENTAL`** (default-OFF).
   - **Campaign 048 `WININFER_ENABLE_MOE_DYNAMIC_SCHED_C048` & `WININFER_ENABLE_SWIGLU_AMAX_C048`:** **`REJECTED` as defaults** (kept `OPT-IN EXPERIMENTAL` / default-OFF in code for reproducibility).
   - **SSD-Backed Active Expert Paging:** **`REJECTED`** for 32 GB RAM systems; `KvBlockStore` / `KvHierarchy` remain available for long-context RAM-overflow.

---

## 2. SSD Characterization Measurements (`ssd_characterization.txt`)

All tests used a 1 GiB (`1,073,741,824 B`) temporary file on `D:` (`NTFS`, `81.20 GB` free) with IOCP (`OVERLAPPED`), deleted immediately after completion.

| Test | Mode | Cache | Block Size | QD | Readers | Throughput (`MB/s`) | IOPS | p50 (`us`) | p95 (`us`) | p99 (`us`) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `seq_1M_unbuf_qd1` | Seq | Unbuffered | 1 MiB | 1 | 1 | 1538.97 | 1539.0 | 429.3 | 578.7 | 732.2 |
| `seq_1M_unbuf_qd8` | Seq | Unbuffered | 1 MiB | 8 | 1 | 2311.58 | 2311.6 | 3361.4 | 3972.2 | 4271.7 |
| `seq_4M_unbuf_qd8` | Seq | Unbuffered | 4 MiB | 8 | 1 | 3085.94 | 771.5 | 9322.0 | 11881.9 | 24914.3 |
| `seq_1M_buff_warm_qd8` | Seq | Buffered | 1 MiB | 8 | 1 | 3426.65 | 3426.7 | 2306.0 | 2623.9 | 2996.7 |
| `seq_4M_buff_warm_qd8` | Seq | Buffered | 4 MiB | 8 | 1 | 4265.60 | 1066.4 | 7293.5 | 7786.5 | 10303.5 |
| `rand_4K_unbuf_qd8` | Rand | Unbuffered | 4 KiB | 8 | 1 | 49.57 | 12689.1 | 631.8 | 681.6 | 828.4 |
| `rand_16K_unbuf_qd8` | Rand | Unbuffered | 16 KiB | 8 | 1 | 799.69 | 51180.4 | 152.2 | 219.1 | 275.0 |
| `rand_64K_unbuf_qd8` | Rand | Unbuffered | 64 KiB | 8 | 1 | 1735.78 | 27772.5 | 284.9 | 380.7 | 416.8 |
| `rand_256K_unbuf_qd8` | Rand | Unbuffered | 256 KiB | 8 | 1 | 2203.48 | 8813.9 | 901.7 | 951.8 | 997.3 |
| `rand_1M_unbuf_qd8` | Rand | Unbuffered | 1 MiB | 8 | 1 | 3034.62 | 3034.6 | 2613.2 | 2732.4 | 2910.0 |
| `rand_576K_qd1_r1` | Rand | Unbuffered | 576 KiB | 1 | 1 | 1652.14 | 2937.1 | 321.9 | 417.9 | 545.0 |
| `rand_576K_qd4_r1` | Rand | Unbuffered | 576 KiB | 4 | 1 | 3009.52 | 5350.3 | 738.1 | 828.9 | 872.7 |
| `rand_576K_qd4_r4` | Rand | Unbuffered | 576 KiB | 4 | 4 | 3023.69 | 5375.4 | 2951.8 | 3121.8 | 3202.0 |
| `sustained_10s_1M_qd8_r2` | Seq | Unbuffered | 1 MiB | 8 | 2 | 3271.54 | 3271.5 | 4888.2 | 5169.8 | 5311.7 |

---

## 3. Multi-Prompt Parity, Thread Sweep & Verification

- **Multi-Prompt (`4/4` exact output & acceptance parity, `DynSched=1` vs Baseline):**
  - `py`: `10.5794` vs `11.5961 tok/s` (`82.6087%`)
  - `geo`: `6.7253` vs `8.6879 tok/s` (`72.2222%`)
  - `arith`: `6.9996` vs `8.1544 tok/s` (`77.7778%`)
  - `long`: `10.4255` vs `13.1935 tok/s` (`90.9091%`)
- **Thread Sweep (`DynSched=1`):** `t4=10.0778` (`90.91%`), `t6=11.4118` (`82.61%`), `t8=3.7125` (`90.91%` thrashing outlier), `t12=9.8907` (`79.17%`). `--threads 6` retained.
- **KV & Storage Tests:** `test_kv_block_store PASSED`, `test_kv_hierarchy PASSED`, `test_hypercache PASSED`.
- **Final CTest Matrix (5 runs, 16 tests each):** `release` (16/16), `debug` (32/32), `profile` (32/32) = **`80/80 PASS`**.
- **Agent G Independent Audit:** **`PASS`**.
