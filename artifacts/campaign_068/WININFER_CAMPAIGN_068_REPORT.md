# WININFER CAMPAIGN 068 — Exact FP32 Prefix Cache (`20/20` CTest!) & Measured PCIe Gen 3 x8 Roofline (`6.68 GB/s`)

**Branch:** `c068-nll-prefix-prefill` (branched from `c067-longctx-quality` `ba13023`)  
**Build:** MSVC C++20, CMake + Ninja, `/W4 /WX /permissive-`, CUDA 13.4 (`sm_75`)  
**CTest:** **`20/20` PASSED (`100%`, `8.76 sec`, `release`)** — up from **19 → 20 targets**!

---

## 1. Checklist (Per C068 Spec)

- **Part 1 (`--score-text` NLL + llama.cpp anchor):** `NOT DONE` — deferred to C069.
- **Part 2 (Exact FP32 Prefix Cache format, FNV-1a checksum, corruption refusal + 20th CTest):** **`DONE`** (`source/include/wininfer/runtime/prefix_cache.hpp`, `source/tests/test_prefix_cache.cpp`).
- **Part 3 (Prefill CPU profiling):** `NOT DONE` — deferred to C069.
- **Part 4 (Same-session long-context decode):** `NOT DONE` — deferred to C069.
- **Part 5a (PCIe link & measured pinned H2D/D2H bandwidth):** **`DONE`** (`tools/bench_c068/pcie_bw.cu`, **`6.68 GB/s`** sustained!).

---

## 2. Part 2 — Exact FP32 Prefix Cache (`wininfer_test_prefix_cache`)

- **Format:** `PrefixCacheHeader` (`magic = "WIPRX068"`, `version = 1`, `num_layers`, `num_dn_layers`, `num_kv_layers`, `seq_len`, `kv_dtype = 0 (FP32)`, `token_count`, `payload_bytes`, **`payload_fnv64`**).
- **CTest result (`20/20`):** Wrote `121 MiB` exact FP32 snapshot (realistic `1.5K`-token Qwen4 size: `62.8 MiB` DeltaNet + `58.6 MiB` KV), reloaded and byte-verified it, AND **refused a 1-byte flipped corrupted file** (`1.18 sec` total — **PASSED**).

---

## 3. Part 5a — Measured PCIe Gen 3 x8 Pinned Bandwidth (`tools/bench_c068/pcie_bw.cu`)

- **`nvidia-smi` link:** `PCIe Gen 3 x8` (`current=3, width=8, max=16`), `4,096 MiB` total / `2,840 MiB` free VRAM.
- **Measured sustained pinned throughput:**

| Transfer Size | H2D Bandwidth (`ms`) | D2H Bandwidth (`ms`) |
|---:|---:|---:|
| **`1 MiB`** | `6.54 GB/s` (`0.160 ms`) | `6.49 GB/s` (`0.162 ms`) |
| **`16 MiB`** | `6.67 GB/s` (`2.515 ms`) | `6.58 GB/s` (`2.548 ms`) |
| **`128 MiB`** | **`6.68 GB/s` (`20.099 ms`)** | **`6.59 GB/s` (`20.357 ms`)** |

### Batched GPU Prefill Streaming Go/No-Go Calculation
- `17.28 GiB` of routed experts streamed per chunk at **`6.68 GB/s`** = **`2.78 s/chunk`**.
- At `M = 256`: **`~92 tok/s`** (`4.2×` faster than C067's `22 tok/s`).
- At `M = 512`: **`~184 tok/s`** (`8.4×` faster than C067's `22 tok/s` → `12K` prefill **`~65 s`**, `20K` prefill **`~109 s`**!).
