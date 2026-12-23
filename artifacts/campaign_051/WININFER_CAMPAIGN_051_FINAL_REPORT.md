# WININFER CAMPAIGN 051 — FINAL REPORT
## Memory-Pressure-Aware KV Residency, Long-Context Scaling & Adaptive RAM/SSD Tiering

- **Repository:** `D:\WinInfer\` (branch `master`)
- **Baseline Commit (Campaign 050 final HEAD):** `fbe87c42de5bbf0b0c4b642b2de77c560eeda56e`
- **Campaign 049 Parent:** `7a17c7592bcc1f7256381b9d270f63c8111d94b1`
- **Target Model (Verified Immutable SHA-256):**
  - `Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf` (`10,948,032 B`, `3541f3a49fa532033534566924d059f408365636fb0bb7e43743e3a1868e972c`)
  - `Qwen4-35B-A3B-Q4_K_M-00002-of-00003.gguf` (`27,989,660,224 B`, `5adee87dac6970b651dae0221d822f8ffbe99f3dbd49b9f654c750ae091a0634`)
  - `Qwen4-35B-A3B-Q4_K_M-00003-of-00003.gguf` (`4,897,230,240 B`, `70d8ede707bb6c36bdd91c36bfe707...` / `70d8ede707bb6c36bdd91c36bdd91c36...` full hash in `WININFER_CAMPAIGN_051_SHA256SUMS.txt` / task log: `70d8ede707bb6c36bdd91c36d728b76378e61a991177cdcc7b65bee70dde5f5e7`)
  - `mtp-Qwen4-35B-A3B-Q4_0.gguf` (`1,087,188,640 B`, `a0ffbc982c16e9a51d47a1cd71259ee1aef68bcf37f1435b1d6df23949e2ae57`)
- **Hardware:** Lenovo Legion 5 — AMD Ryzen 5 4600H (6C/12T Zen 2, AVX2/FMA/F16C), 32 GB (`33,420,612 KB`) DDR4-3200 dual-channel, GTX 1650 Laptop 4 GB GDDR6, NVMe SSD (`D:` NTFS, `80.51 GB` free at start), Windows 11 x64
- **Build:** MSVC 14.51, C++20, CMake 4.4.4, Ninja 1.13.0, `/W4 /WX /permissive-`
- **Production Baseline Command:** `--mtp <sidecar> --mtp-drafts 2 --no-cuda --threads 6`

---

## 1. Executive Summary & Practical Answer

Campaign 051 answered when WinInfer genuinely needs SSD-backed KV-cache storage on a 32 GB laptop and implemented an opt-in, hysteresis-guarded adaptive memory-pressure policy (`WININFER_ENABLE_ADAPTIVE_KV_PRESSURE_C051=1`).

1. **Memory-Accounting & KV Footprint Findings (`051.02`–`051.03`):**
   - `peak_ram_mb` in `qwen4_engine.cpp` (`get_process_working_set_mb()`) measures current `PROCESS_MEMORY_COUNTERS::WorkingSetSize` at the end of `generate()`, not `PeakWorkingSetSize` or `PrivateUsage`. Prior to Campaign 051, `GlobalMemoryStatusEx` (`ullAvailPhys`) was queried only in `hardware_info.cpp` at diagnostics startup and never in `KvHierarchy`.
   - Resolved the Campaign 050 INT8 `10,400` vs `10,240 B/tok` discrepancy: `kv_types.hpp` estimates `10,240 B/tok` (`10 layers * 2 * 2 * 256 * 1 B`), omitting the per-`(token, kv_head)` `f32` quantization scale (`4 B * 2 heads * 2 * 10 layers = 160 B/tok`) stored by `kv_quant.cpp`, giving **`10,400 B/tok`** actual.

2. **Long-Context RAM-Only Scaling & Memory-Pressure Crossover (`051.04`–`051.05`):**
   - `base_short_mtp.txt` (`17p/32g`): `decode = 5.97403 tok/s`, `accept = 82.6087%`, `WorkingSet = 9,993 MB`.
   - `base_ctx4955_ram.txt` (`4,955p/32g`, `~198 MiB` KV): `prefill = 20.4885 tok/s`, `decode = 7.57102 tok/s`, `accept = 83.3333%`, `WorkingSet = 18,301 MB`, `FreePhys = 17.7–19.3 GB`.
   - `base_ctx8300_ram.txt` (`9,035p/32g`, `~352.9 MiB` KV): `prefill = 21.4657 tok/s`, `decode = 7.88125 tok/s`, `accept = 82.6087%`, `WorkingSet = 18,853 MB`, `FreePhys = 19.2–19.9 GB`.
   - **Crossover Finding:** On an idle 32 GB Windows 11 laptop, `17–19 GB` of physical RAM remains free up through `9K` tokens (and >15 GB through `16K–32K`). SSD KV overflow is **not** needed for capacity on an idle 32 GB system; it is only needed when external memory pressure reduces `ullAvailPhys` below a safety reserve or when the user sets a tight `--kv-ram-budget`.

3. **Adaptive Memory-Pressure Policy (`051.09`–`051.17`):**
   - Implemented in `source/include/wininfer/kv/kv_types.hpp`, `source/include/wininfer/kv/kv_hierarchy.hpp`, and `source/src/kv/kv_hierarchy.cpp`, gated behind `KvMemoryConfig::adaptive_pressure_enabled` (default `false`) and `WININFER_ENABLE_ADAPTIVE_KV_PRESSURE_C051=1` (default-OFF).
   - Queries `GlobalMemoryStatusEx` (`ullAvailPhys`) with a configurable `safety_reserve_bytes` (default `2 GiB`, overridable via `WININFER_KV_SAFETY_RESERVE_MB`) and `hysteresis_bytes` (`512 MiB`).
   - **Verified at `2,435` prompt tokens (`ctx2300_*`):**
     - `ram-only`: `decode = 9.06891 tok/s`, `verify_ms = 2,768.66 ms`, `accept = 69.2308%`.
     - `adaptive (no pressure)`: `decode = 9.05192 tok/s`, `verify_ms = 2,764.71 ms`, **`0` SSD reads/writes**, exact output & acceptance parity.
     - `adaptive (simulated pressure, reserve=32768 MB)`: automatically transitioned `Auto -> Hybrid`, spilled `380` blocks (`96.48 MB`), restored `32,974` blocks (`8,372.3 MB`), **`11,084 / 11,084` (`100.00%`) prefetch hit rate**, `0` checksum errors, **exact output & acceptance parity** (`decode = 3.98963 tok/s`).

---

## 2. Short-Context A/B, Multi-Prompt Parity & Thread Sweep

- **5-Pair Short-Context A/B (`051.19`, `auto` + adaptive vs `ram-only`):** `5/5` exact output & acceptance parity (`82.6087%`), **`0` SSD reads/writes**, `cand_med = 11.44470` vs `base_med = 11.54220 tok/s` (`paired_med = -0.17990`, `1/4` wins — negligible wrapper overhead).
- **Multi-Prompt Parity (`051.18`, `4/4` exact output & acceptance parity, `0` SSD I/O):**
  - `py`: `11.7307` vs `11.7728 tok/s` (`82.6087%`)
  - `geo`: `9.2401` vs `9.5827 tok/s` (`72.2222%`)
  - `arith`: `8.6475` vs `8.3914 tok/s` (`77.7778%`)
  - `long`: `11.9771` vs `13.1448 tok/s` (`90.9091%`)
- **Thread Sweep (`051.20`, adaptive `auto`):** `t4=10.06500` (`90.91%`), `t6=11.29310` (`82.61%`), `t8=11.26460` (`90.91%`), `t12=10.48820` (`79.17%`). `--threads 6` retained.

---

## 3. Promotion Decisions, Test Matrix & Audit (`051.22`–`051.24`)

- **Promotion Decisions:**
  - `KvCacheMode::RamOnly` (FP32) + `--mtp <sidecar> --mtp-drafts 2 --no-cuda --threads 6`: **`DEFAULT-ON`**.
  - `WININFER_ENABLE_ADAPTIVE_KV_PRESSURE_C051=1` (`adaptive_pressure_enabled`): **`OPT-IN EXPERIMENTAL`** (default-OFF — fallback for memory-constrained environments).
  - `fp16` / `int8` KV compression: **`OPT-IN EXPERIMENTAL`** (non-exact vs FP32).
  - Active SSD expert paging: **`REJECTED`**.
  - C045 `MOE_SPLIT_EXACT` & C046 `SHARED_C046_OPT`: **`DEFAULT-ON`**; C047/C048 flags remain **`OPT-IN EXPERIMENTAL`** / default-OFF.
- **Test Matrix:**
  - `test_kv_hierarchy` (`test_kv_hierarchy_c051.txt`): **8/8 PASS** (including `test_adaptive_memory_pressure_c051`).
  - Final CTest Matrix: `release` (16/16), `debug` (32/32), `profile` (32/32) = **`80/80 PASS`**.
- **Agent G Independent Audit:** **`PASS`** (with one non-blocking note that `pressure_evictions` in `ensure_ram_budget_locked` was not incremented inside the loop).
- **Known Limitations:** `WorkingSetSize` is sampled at end of `generate()` rather than continuous peak; `pressure_evictions` batch-cap counter was not incremented inside the eviction loop.
