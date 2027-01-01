# C066 Design Doc — Full GPU-Resident Non-Routed Layer Pipeline

**Hardware:** Lenovo Legion 5 — Ryzen 5 4600H (6C/12T Zen 2, 32 GB DDR4-3200), GTX 1650 Laptop 4 GB GDDR6 (SM 7.5, `6000 MHz`, `3,296.75 MiB` free VRAM).  
**Baseline (C064 `GpuDeltaNet`):** `top_k=8` `14.7–15.4 tok/s` (`p50=47.7–49.5 ms`), `top_k=5` `19.57 tok/s` (`p50=41.91 ms`).

---

## 1. Per-Layer Residency Architecture

Currently on GPU (C064):
- Target `lm_head` Q8_0 (`515.3 MiB`) + MTP `output.weight` Q4_0 (`~273 MiB`)
- 30 DeltaNet layers (`1,020 MiB` Q8_0 weights + `240 MiB` 4-slot state pool)
- Total: **`~2,063 MiB`** (`~1,234 MiB` free VRAM headroom!)

Remaining CPU non-routed work per 128-token run:
- `prefill_hc_ms`: **`~1,220 ms`** (40 layers × HC attn Q8_0 `171.3 MiB` + HC ffn BF16 `330.5 MiB`)
- `prefill_attn_ms`: **`~740 ms`** (10 layers × Q/K/V/O Q8_0 `447.6 MiB`)
- `moe_shared_ms`: **`~380 ms`** (40 layers × shared Q8_0 `127.5 MiB`)
- Router (`[256, 2048]` F32 × 40 layers = `80.0 MiB`)

---

## 2. VRAM Tier Table (vs `3,296.75 MiB` Free)

| Tier | Resident Set | Cumulative VRAM | Margin | Fallback Policy |
|---|---|---:|---:|---|
| **T0 (C064)** | `lm_head` + MTP + DeltaNet + 4-slot states | `2,063 MiB` | `1,234 MiB` | Proven safe |
| **T1** | T0 + `shared_exp` Q8_0 (`127.5 MiB`) | `2,191 MiB` | `1,106 MiB` | Safe |
| **T2** | T1 + `router` F32 (`80.0 MiB`) + `HC attn` Q8_0 (`171.3 MiB`) | `2,442 MiB` | `855 MiB` | Safe |
| **T3** | T2 + `HC ffn` BF16 (`330.5 MiB`) | `2,772 MiB` | `525 MiB` | Safe |
| **T4 (Full)** | T3 + `FullAttention` Q/K/V/O (`447.6 MiB`) | `3,220 MiB` | **`77 MiB`** | Drop `FullAttention` or MTP Q4_0 first if `< 250 MiB` free |

---

## 3. Target Per-Round Boundary Graph (T3)

1. **GPU (stream `s_main`):** `HC_attn` → `DeltaNet` (or `Attention`) → `HC_ffn` → `Router [256]` → exact `top-8` warp selection (`val > best || (val == best && idx < best_idx)`).
2. **1 D2H (`~24 KB`):** Copy `x_norm` + `top-8` IDs/weights to pinned host.
3. **Overlap:** CPU executes routed Q4_K experts (`~42–54 ms/round`) **while GPU executes `shared_exp` (`~0.18 ms/layer`)**.
4. **1 H2D (`~24 KB`):** Copy routed output back, combine on GPU with `shared_out` + HC residual.

**Predicted round latency (`M=3`, `2.33` tok/round):**
- GPU dense + DeltaNet (`graphs`): `~30–36 ms`
- CPU routed MoE (`top_k=8` / `top_k=5`): `~50–54 ms` / `~38–40 ms`
- Boundary syncs (`80 × ~0.06 ms`): `~5 ms`
- Draft (`preq` Q4_0): `~14 ms`
- **Predicted `top_k=8`:** **`~105–110 ms/round` → `~18.5–21.0 tok/s` exact**
- **Predicted `top_k=5`:** **`~90–95 ms/round` → `~22.0–25.0 tok/s` opt-in speed mode**
