#pragma once
// Owner: Agent C (CPU TurboCore)

#include "wininfer/core/status.hpp"
#include "wininfer/core/types.hpp"
#include "wininfer/cpu/quant_types.hpp"
#include "wininfer/cpu/thread_pool.hpp"

namespace wininfer::cpu {

// Pre-quantized 256-element activation block for fast integer Q4_K x Q8_K dot products.
struct QuantizedQ8KBlock {
    f32 d;
    i8 qs[kQK_K];
    i16 bsums[kQK_K / 16];
};
static_assert(sizeof(QuantizedQ8KBlock) == 292, "QuantizedQ8KBlock must be 292 bytes");

inline u64 q8_k_buffer_bytes(u64 cols) noexcept {
    return ((cols + kQK_K - 1) / kQK_K) * sizeof(QuantizedQ8KBlock);
}

// Quantize f32 activation vector x[0..n-1] into Q8_K blocks (n must be a multiple of 256).
void quantize_row_q8_k_avx2(const f32* x, void* vx_q8k, u64 n);

// Fast integer dot product between Q4_K weight row and pre-quantized Q8_K activation row.
f32 vec_dot_q4_k_q8_k_avx2(const void* vx_q4k, const void* vy_q8k, u64 n);

// AVX2 + FMA RMSNorm
void rmsnorm_avx2(const f32* x, const f32* weight, f32* y, u64 n, f32 eps = 1e-6f);

// AVX2 fast SiLU in-place and SwiGLU
void fast_silu_inplace_avx2(f32* x, u64 n);
void swiglu_avx2(const f32* gate, const f32* up, f32* y, u64 n);

// Single-threaded AVX2 + FMA row-major GEMV: y = W * x
void gemv_f32_avx2(const f32* W, const f32* x, f32* y, u64 rows, u64 cols);

// AVX2 + FMA + F16C quantized vector dot products
f32 vec_dot_q4_0_f32_avx2(const void* vx, const f32* y, u64 n);
f32 vec_dot_q8_0_f32_avx2(const void* vx, const f32* y, u64 n);
f32 vec_dot_q4_k_f32_avx2(const void* vx, const f32* y, u64 n);
f32 vec_dot_q6_k_f32_avx2(const void* vx, const f32* y, u64 n);
f32 vec_dot_iq4_nl_f32_avx2(const void* vx, const f32* y, u64 n);

// Multi-threaded quantized/dense GEMV dispatched via ThreadPool.
// ggml_type_id matches GGMLType: 0=F32, 1=F16, 2=Q4_0, 8=Q8_0, 12=Q4_K, 14=Q6_K, 20=IQ4_NL, 30=BF16.
Status gemv_quant_avx2(
    ThreadPool& pool,
    u32 ggml_type_id,
    const u8* W,
    const f32* x,
    f32* y,
    u64 rows,
    u64 cols
);

// Batched multi-token quantized/dense GEMM: Y_batch[m, r] = dot(W[r], X_batch[m])
// X_batch is [batch_m, cols] row-major; Y_batch is [batch_m, rows] row-major.
// Reads each weight row once per M-tile (up to 4 tokens) for Q4_0, Q8_0, Q4_K, BF16, F32.
Status gemm_quant_avx2(
    ThreadPool& pool,
    u32 ggml_type_id,
    const u8* W,
    const f32* X_batch,
    f32* Y_batch,
    u64 batch_m,
    u64 rows,
    u64 cols
);

}  // namespace wininfer::cpu
