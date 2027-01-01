# C060 Design Doc — GPU-Resident Non-Routed Layer Pipeline

**Target Hardware:** Lenovo Legion 5 — Ryzen 5 4600H (6C/12T Zen 2, 32 GB DDR4-3200), GTX 1650 Laptop 4 GB GDDR6 (SM 7.5, `6000 MHz`, `192.03 GB/s` peak, `3,296.75 MiB` free VRAM).  
**Model:** `ggml-org/Qwen4-35B-A3B-GGUF` (Q4_K_M, 40 layers: 30 Gated DeltaNet + 10 Full Sparse Attention).

---

## 1. Per-Layer Stage Graph (DeltaNet Layer, 30×)

1. **GPU:** `hc_attn_norm` → `hc_attn_down_inject` (Q8_0) → SiLU + inject → `hc_attn_up` (Q8_0) → gated sum.
2. **GPU:** `attn_qkv_gate` (`[12288, 2048]` Q8_0, `25.5 MiB`) + `ssm_beta_alpha` (`[64, 2048]` BF16, `0.25 MiB`).
3. **GPU:** Causal depthwise conv1d + DeltaNet recurrence (state stays in VRAM!).
4. **GPU:** `ssm_out` (`[2048, 4096]` Q8_0, `8.5 MiB`) + HC residual inject.
5. **GPU:** `hc_ffn_norm` → `hc_ffn_down_inject` (BF16) → `hc_ffn_up` (BF16) → gated sum.
6. **GPU:** Router GEMM (`[256, 2048]` F32, `2.0 MiB`) → exact top-8 selection (reproducing CPU tie-break: strictly greater `>` with ascending `expert_idx`).
7. **Boundary (1 D2H per layer):** Copy `top-8` expert IDs/weights + normalized FFN input `M × 2048 × 4 B` (`24 KB` at `M=3`) to pinned host memory.
8. **Overlap:**
   - **CPU (6 physical cores):** Execute routed MoE Q4_K experts (`~432 MiB/layer` across active experts, `~1.35 ms/layer` at `25 GB/s`).
   - **GPU (concurrent):** Execute `shared_gate` + `shared_up` + SwiGLU + `shared_down` (Q8_0, `3.19 MiB/layer`).
9. **Boundary (1 H2D per layer):** Copy CPU routed output `M × 2048 × 4 B` (`24 KB` at `M=3`) to GPU, combine with `shared_out` + HC residual.

**Total sync boundaries per layer:** **2** (down from ~80–120 in C056!).  
**Total syncs per verify round (40 layers):** **~80** (down from ~1,000+ in C057 `dn_qkv`).

---

## 2. Full Sparse-Attention Layer (10×)

- Same HC → `attn_q`/`k`/`v` + indexer Q/K → GQA + KV cache (optionally resident in VRAM for short/medium context `≤ 4K`) → `attn_output` → HC → router → CPU routed experts overlapped with GPU shared expert.

---

## 3. VRAM Budget vs `3,296.75 MiB` Free

| Item | Size (MiB) | Notes |
|---|---:|---|
| Target `lm_head` (Q8_0) | 515.3 | `[248320, 2048]` |
| DeltaNet `attn_qkv_gate` + `ssm_out` (Q8_0) | 1,020.0 | 30 × (25.5 + 8.5) MiB |
| FullAttention Q/K/V/O (Q8_0) | 447.6 | 10 layers |
| HyperConn `attn` (Q8_0) + `ffn` (BF16) | 501.8 | 40 layers |
| Shared expert (Q8_0) | 127.5 | 40 × 3.19 MiB |
| Router (F32) | 80.0 | 40 × 2.0 MiB |
| DeltaNet states (30 layers, FP32) | ~120.0 | Snapshot/rollback for `K=2` drafts |
| MTP sidecar `output.weight` (Q4_0) | 273.0 | Optional (fits tight) |
| Staging / scratch / KV (`≤ 2K` ctx) | ~150.0 | Double-buffered pinned + device |
| **Total** | **`~3,235.2 MiB`** | **Tight (`~61 MiB` margin) — fits only without MTP or with smaller KV** |

---

## 4. Exact Top-8 Tie-Breaking & State Rollback

- GPU top-8 kernel scans 256 router logits in warp registers, keeping `(val, idx)` pairs ordered by `(val > best_val) || (val == best_val && idx < best_idx)` so tie-breaking is bit-identical to CPU `std::partial_sort`.
- DeltaNet state rollback uses a `30 × state_bytes` device-to-device `cudaMemcpyAsync` snapshot before verify and selective restore on rejected draft tokens (0 PCIe traffic).

---

## 5. Predicted Round Latency (`M=3`, `2.33` accepted tokens/round)

- GPU dense (`2.56 GiB` at `~65–80 GB/s`): **`~35–42 ms`**
- CPU routed MoE (`2.9 s / 55 rounds`, `off` prefetch): **`~52–54 ms`** (partially overlapped with GPU shared expert)
- Boundary syncs (`80 × ~0.08 ms`): **`~6–8 ms`**
- Draft passes (GPU `lm_head` + MTP): **`~18–20 ms`**
- **Predicted round total:** **`~115–125 ms`** → **`~18.5–20.0 tok/s`** (exact output, zero quality loss!).

---

## 6. Largest Risks

1. **VRAM headroom:** With MTP `output.weight` Q4_0 (`273 MiB`), total is `~3,235 MiB` vs `3,297 MiB` free — Windows WDDM may page VRAM if pushed over `~3.0 GiB`.
2. **DeltaNet recurrence kernel latency:** Must be fused in a single warp-per-head CUDA kernel; naive per-token launches would reintroduce sync overhead.
3. **FP summation parity:** `dp4a` Q8_0 vs AVX2 F32 produces occasional near-tie flips (as seen on `math` in C057/C058).
