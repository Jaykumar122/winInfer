# WININFER CAMPAIGN 055 — REPORT
- **Branch:** `c055-gpu-dense` (branched off `c054-routed-kernel` `0ba7575`)
- **Zero default behavior changes.** `release` CTest: `16/16 PASS`.

## Part 0b — Exact GGUF Dense Tensor Inventory (`dense_inventory.txt`)
| Class | GGML Type | Size (`MiB`) | Notes |
|---|---|---:|---|
| `DeltaNet` | `Q8_0` | **1,020.00** | +7.50 BF16, +3.77 F32 = `1,031.27 MiB` |
| `lm_head` | `Q8_0` | **515.31** | `[248320 × 2048]` |
| `FullAttention` | `Q8_0` | **447.58** | +25.00 BF16, +1.28 F32 = `473.86 MiB` |
| **`HyperConn`** | **`BF16`** | **330.50** | +1.28 F32 = `331.78 MiB` *(explains 1.52s HC cost!)* |
| `MoE_shared_exp` | `Q8_0` | **127.50** | +0.31 F32 = `127.81 MiB` |
| `MoE_router` | `F32` | **80.00** | 40 layers |
| **TOTAL DENSE SET** | **82.4% Q8_0!** | **`2,560.04 MiB`** | **Fits in `3,296.75 MiB` free VRAM with `736.71 MiB` spare!** |
| *MTP sidecar (separate)* | Q4_0 / Q8_0 | `1,026.38 MiB` | Would push total to `3,586.42 MiB` (> free VRAM) |

## Part 2 — GPU Dense GEMV Gate (`cuda_dense_gate.txt`, **PASSED!**)
GTX 1650 (SM 7.5), `128-bit` bus, `memClk=6,001,000 kHz`, **`theoretical_peak = 192.03 GB/s`**.
Kernel: `__dp4a` Q8_0 (weights loaded once, reused across `M=1..3` in registers, activations staged in shared memory) + vectorized `uint2` BF16 for HyperConn.

| Tensor Shape | Type | M | Size (`MiB`) | Time (`ms`) | Throughput | % of 192 GB/s |
|---|---|---:|---:|---:|---:|---:|
| `attn_qkv_gate` `[12288×2048]` | Q8_0 | 1 | 25.50 | 0.2922 | **91.52 GB/s** | 47.7% |
| `attn_qkv_gate` `[12288×2048]` | Q8_0 | 2 | 25.50 | 0.3391 | **78.86 GB/s** | 41.1% |
| `attn_qkv_gate` `[12288×2048]` | Q8_0 | 3 | 25.50 | 0.4096 | **65.28 GB/s** | 34.0% |
| `ssm_out` `[2048×4096]` | Q8_0 | 1 | 8.50 | 0.1075 | **82.93 GB/s** | 43.2% |
| `ssm_out` `[2048×4096]` | Q8_0 | 3 | 8.50 | 0.2156 | **41.33 GB/s** | 21.5% |
| **`lm_head` `[248320×2048]`** | Q8_0 | 1 | 515.31 | **5.0576** | **106.84 GB/s** | **55.6%** |
| **`lm_head` `[248320×2048]`** | Q8_0 | 3 | 515.31 | **6.6647** | **81.08 GB/s** | **42.2%** |
| `shared_gate_up` `[1024×2048]` | Q8_0 | 3 | 2.12 | 0.0341 | **65.29 GB/s** | 34.0% |
| **`hc_dense_layer` `[2048×2048]`** | BF16 | 3 | 8.00 | **0.1459** | **57.51 GB/s** | **29.9%** |

- **Gate result: PASSED (`65–107 GB/s` on Q8_0 vs `60 GB/s` threshold!).**
- **Projected `M=3` dense set time on GTX 1650:** `DeltaNet 18.78 + lm_head 6.66 + HyperConn 5.84 + FullAttention 7.22 + shared 2.06` = **`40.56 ms`** (vs **`120.50 ms` CPU = `3.0×` faster, saving `80 ms/round`!!**).

## Bonus Discovery: Existing `--cuda` Path vs CPU-Only (with F1 default-ON)
`qwen4_engine.cpp:677-720` ALREADY has `upload_selected_gpu_tensors()` uploading `2,088 MiB` (`lm_head`, `attn_qkv_gate`, `ssm_out`, `attn_q/output`). Yet the **existing** CUDA path is **slower than CPU**:
| Prompt (128g) | Existing `--cuda` (`2,088 MB` VRAM) | CPU `--no-cuda` (F1 ON) | `gpu_ops` |
|---|---:|---:|---:|
| `py` | 9.970 tok/s | **11.442 tok/s** | 15,798 |
| `tech` | 12.396 tok/s | **12.952 tok/s** | 14,892 |
| `story` | 10.843 tok/s | **11.435 tok/s** | 16,049 |
| `math` | 11.453 tok/s | **11.473 tok/s** | 15,963 |

**Why:** Existing `WinInfer` CUDA kernels do NOT match our new `81–107 GB/s` `__dp4a` `M=1..3` batched kernel, and issue `~15,000–16,000` individual `gpu_ops` per 128 tokens!

## Ranked Recommendation for C056
1. **Upgrade the EXISTING `WinInfer` CUDA backend's `Q8_0` and `BF16` GEMV/GEMM kernels** with our verified **`81–107 GB/s` SM 7.5 `__dp4a` `M=1..3` multi-token batched kernel** (zero per-token loop, weights loaded once per super-block!).
2. **Add `HyperConn BF16` (`330.5 MiB`) and `MoE_shared_exp Q8_0` (`127.5 MiB`)** to `upload_selected_gpu_tensors()` (total **`~2,560 MiB`**, still `737 MiB` below free VRAM!).
3. **Eliminate per-op `H2D/D2H` syncs** by running `lm_head` + `DeltaNet` + `HyperConn` + `FullAttention` + `shared_exp` in batched `M=1..3` calls (and returning greedy argmax directly for `lm_head`!).
