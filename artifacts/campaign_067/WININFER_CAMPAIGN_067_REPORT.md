# WININFER CAMPAIGN 067 — Long-Context Scaling (`1.5K → 5.9K` Real Tokens!), `19/19` CTest Gate Passed & C068 Prefill/Prefix-Cache Design

**Branch:** `c067-longctx-quality` (branched from `c066-gpu-resident-layer` `e40556d`)  
**Target Model:** `ggml-org/Qwen4-35B-A3B-GGUF` (Q4_K_M, immutable 3 shards) + `mtp-Qwen4-35B-A3B-Q4_0.gguf`  
**Build:** MSVC C++20, CMake + Ninja, `/W4 /WX /permissive-`, CUDA 13.4 (`sm_75`)  
**CTest:** **`19/19` PASSED (`100%`, `7.51 sec`, `release`)** — up from **18 → 19 targets**!

---

## 1. Checklist (Per C067 Spec)

- **Architectural decision:** Stay on **C++20 + CUDA** (source of truth); keep `wininfer_rs` (`D:\WinInfer\rust_backend`) as a zero-dependency tooling/model-inspector crate.
- **New CTest target (`18 → 19`):** **`DONE`** — `wininfer_test_longctx_kv` (`source/tests/test_longctx_kv.cpp`, `0.29 sec`) allocates all 10 full-attention layers at **`20,480` tokens (`800.0 MiB` FP32)**, verifies sentinel read/write at 12K & 20K boundaries, and verifies `O(1)` `truncate(12288)`.
- **Part 1 (`--score-text` NLL + llama.cpp anchor):** `NOT DONE` — deferred to C068.
- **Part 2 (real long-context `1.5K` & `5.9K` benchmarks, exact `top_k=8` + `GpuDeltaNet` + `graphs + kick` + `preq` `lm_head`):** **`DONE`**.
- **Part 3 (lower-bit `Q2_K` experts):** `STOPPED (GATE)` — no genuine `Q2_K` GGUF exists on disk; did **not** requantize from `Q4_K_M` per rule.
- **Part 4 (`docs/c068_prefill_and_prefix_cache.md`):** **`DONE`** — batched GPU prefill streaming + DeltaNet/KV prefix cache design (`62–89 ms` SSD restore vs `7.4–12.3 min` re-prefill!).

---

## 2. Part 2 — Real Long-Context Scaling (`exact top_k=8`, `GpuDeltaNet` + `graphs + kick` + `preq` `lm_head`)

| Run | `prompt_tokens` | `ttft_ms` | `prefill_tok_s` | **`decode_tok_s`** | `p50 ITL` | `accept_rate` | `peak_ram_mb` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`ctx_1k`** | **`1,501`** | `71,333.9` (`71.3 s`) | `21.04 tok/s` | **`12.10 tok/s`** | `68.96 ms` | **`83.33%`** | `20,784 MB` |
| **`ctx_4k`** | **`5,869`** | `267,096.0` (`267.1 s`) | `21.97 tok/s` | **`12.83 tok/s`** | **`60.46 ms`** | **`78.00%`** | `21,975 MB` |

### Key Takeaways
1. **Zero decode collapse from 1.5K → 5.9K context** (`12.10 → 12.83 tok/s`, `p50 = 60.46 ms`!), because 30/40 layers are constant-state DeltaNet.
2. **RAM fits comfortably:** `21,975 MB` peak RSS at `5,869` tokens with **10 GB+ free** on 32 GB RAM — plenty of room for `20K` context (`+800 MiB` FP32 / `+203 MiB` INT8).
3. **Prefill (`TTFT`) is the true long-context bottleneck:** **`267.1 s` (4.45 min) for 5,869 tokens**. Implementing **`docs/c068_prefill_and_prefix_cache.md`** (Prefix Cache first: **`62.8 MiB` DeltaNet + `122–203 MiB` INT8 KV → `62–89 ms` SSD restore!**) eliminates re-prefill completely on follow-up queries.
