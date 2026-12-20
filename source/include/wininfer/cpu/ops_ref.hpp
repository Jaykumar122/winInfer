#pragma once
// Owner: Agent C (CPU TurboCore)

#include "wininfer/core/types.hpp"

namespace wininfer::cpu {

// RMSNorm: y[i] = (x[i] / sqrt(mean(x^2) + eps)) * (weight ? weight[i] : 1.0f)
void rmsnorm_f32(const f32* x, const f32* weight, f32* y, u64 n, f32 eps = 1e-6f);

// Numerically stable Softmax: y[i] = exp(x[i] - max(x)) / sum_j exp(x[j] - max(x))
void softmax_f32(const f32* x, f32* y, u64 n);

// SiLU: y[i] = x[i] / (1 + exp(-x[i]))
void silu_f32(const f32* x, f32* y, u64 n);

// SwiGLU: y[i] = silu(gate[i]) * up[i]
void swiglu_f32(const f32* gate, const f32* up, f32* y, u64 n);

// Partial Rotary Position Embedding in-place on [num_heads, head_dim].
// Rotates dims [0, rot_dim), leaving [rot_dim, head_dim) unchanged.
// interleaved == false: NeoX half-split (i, i + rot_dim/2).
// interleaved == true:  adjacent pairs (2*i, 2*i + 1).
void rope_partial_f32(
    f32* data,
    u64 num_heads,
    u64 head_dim,
    u64 rot_dim,
    u64 pos,
    f32 theta_base = 10000.0f,
    bool interleaved = false
);

// Row-major GEMV: y = W * x, where W is [rows, cols], x is [cols], y is [rows].
void gemv_f32(const f32* W, const f32* x, f32* y, u64 rows, u64 cols);

// Row-major GEMM: C = A * B, where A is [M, K], B is [K, N], C is [M, N].
void gemm_f32(const f32* A, const f32* B, f32* C, u64 M, u64 N, u64 K);

// Scalar reference quantized dot products for verification against AVX2 kernels.
f32 vec_dot_q8_0_f32_ref(const void* vx, const f32* y, u64 n);
f32 vec_dot_q2_k_f32_ref(const void* vx, const f32* y, u64 n);
f32 vec_dot_q3_k_f32_ref(const void* vx, const f32* y, u64 n);
f32 vec_dot_q4_k_f32_ref(const void* vx, const f32* y, u64 n);
f32 vec_dot_q6_k_f32_ref(const void* vx, const f32* y, u64 n);
f32 vec_dot_iq4_nl_f32_ref(const void* vx, const f32* y, u64 n);

}  // namespace wininfer::cpu
