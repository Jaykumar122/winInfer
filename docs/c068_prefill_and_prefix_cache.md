# C068 Design Doc — Batched GPU Prefill Streaming & DeltaNet/KV Prefix Cache

**Target Hardware:** Lenovo Legion 5 — Ryzen 5 4600H (6C/12T Zen 2, 32 GB DDR4-3200), GTX 1650 Laptop 4 GB GDDR6 (SM 7.5, PCIe Gen 3 x8 `~6.8 GB/s` effective H2D, `192 GB/s` GDDR6), 2 TB NVMe SSD.  
**Model:** `ggml-org/Qwen4-35B-A3B-GGUF` (Q4_K_M, 40 layers: 30 Gated DeltaNet + 10 Full Sparse Attention).

---

## 1. Current Prefill Bottleneck (Measured)

- **Current CPU+`preq` `lm_head` prefill:** flat **`27.1–27.8 tok/s`** from `93` to `1,269` tokens (`C061` Part 5):
  - `1K` tokens: **`~37 s`**
  - `4K` tokens: **`~148 s`** (`2.5 min`)
  - `12K` tokens: **`~444 s`** (`7.4 min`)
  - `20K` tokens: **`~740 s`** (`12.3 min`)
- For a code editor / long-context workflow, **TTFT at 12K–20K dominates user-perceived latency** far more than decode tok/s.

---

## 2. Part 4a — Batched GPU Prefill Streaming (`M = 128..512`)

At large chunk size `M = 256..512`, **almost all 256 routed experts per layer are activated**. Streaming each layer's dense + routed expert weights once per chunk through double-buffered pinned H2D staging amortizes PCIe transfer over `256–512` tokens:

- **Weight bytes per layer (all 256 experts + dense):**
  - Routed experts (Q4_K): `3 × 144 MiB = 432 MiB/layer` (`17.28 GiB` total across 40 layers)
  - Dense weights (`Q8_0` / `BF16`): `~50 MiB/layer` (already resident in VRAM for `DeltaNet` `1,020 MiB`!)
- **PCIe Gen 3 x8 H2D transfer time (`~6.5 GB/s` sustained):**
  - `17.28 GiB / 6.5 GB/s` = **`~2.66 s` per chunk** (independent of `M`!)
- **Predicted prefill throughput:**
  - `M = 256`: `256 / 2.66 s` ≈ **`~96 tok/s`** (`3.5×` faster than CPU!)
  - `M = 512`: `512 / 2.66 s` ≈ **`~192 tok/s`** (`7.0×` faster than CPU → **12K prefill drops `7.4 min → ~63 s`, 20K drops `12.3 min → ~104 s`!**)
- **VRAM budget (double-buffered streaming):**
  - 2 × `432 MiB` staging buffers = `864 MiB` (drop `MTP` sidecar during prefill, re-load after prefill if needed)
  - Fits inside `3,297 MiB` free VRAM alongside `DeltaNet` (`1,020 MiB`) + `lm_head` (`515 MiB`) = **`~2,400 MiB` total** (`~897 MiB` headroom!).
- **Largest risk:** GTX 1650 compute at `M = 512` (`Q4_K` dequant + GEMM in FP16/FP32 — SM 7.5 has no Tensor Cores on GTX 1650 TU117!) must be benchmarked against `2.66 s` PCIe transfer.

---

## 3. Part 4b — DeltaNet + KV Prefix Cache (Instant Follow-Up TTFT!)

**Exact snapshot size per cached prefix:**
- **30 DeltaNet layers** (constant size, independent of context length!): `30 × (2.00 MiB + 96 KiB)` = **`62.8 MiB`**.
- **10 Full-Attention layers KV cache:**
  - `12K` tokens: `480 MiB` (`FP32`) / `240 MiB` (`FP16`) / **`121.9 MiB` (`INT8`)**
  - `20K` tokens: `800 MiB` (`FP32`) / `400 MiB` (`FP16`) / **`203.1 MiB` (`INT8`)**
- **Total prefix snapshot (12K / 20K, INT8 KV):** **`184.7 MiB` / `265.9 MiB`**!
- **NVMe SSD save/restore time (`~3.0 GB/s` sequential unbuffered, measured C049):**
  - **12K restore:** **`~62 ms`** (vs **`444,000 ms`** re-prefill → **`7,160×` faster TTFT!!**)
  - **20K restore:** **`~89 ms`** (vs **`740,000 ms`** re-prefill → **`8,315×` faster TTFT!!**)
- **Cache key:** `SHA-256(model_sha || tokenizer_sha || prefix_token_ids[0..N])`.
- **Invalidation:** Automatic on any byte change in system prompt, repo context file, or model revision.
- **Memory budget:** Keep 1–2 hot prefixes in RAM (`~530 MiB`), evict older prefixes to `D:\WinInfer\cache\prefix\`.

---

## 4. Recommended Implementation Order

1. **Prefix cache first (highest ROI, lowest risk):** ~1–2 days, saves **7–12 minutes of TTFT** on repeated 12K–20K editor queries!
2. **Batched GPU prefill streaming (`M = 256..512`):** microbenchmark 1 layer (`432 MiB` H2D + Q4_K GEMM on GTX 1650 TU117) first to confirm compute doesn't exceed the `66 ms/layer` PCIe budget.
