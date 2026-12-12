#pragma once
// Owner: Agent C (CPU TurboCore)

#include "wininfer/core/status.hpp"
#include "wininfer/core/types.hpp"
#include "wininfer/cpu/thread_pool.hpp"

namespace wininfer::cpu {

// AVX2 + FMA RMSNorm
void rmsnorm_avx2(const f32* x, const f32* weight, f32* y, u64 n, f32 eps = 1e-6f);

// Single-threaded AVX2 + FMA row-major GEMV: y = W * x
void gemv_f32_avx2(const f32* W, const f32* x, f32* y, u64 rows, u64 cols);

// AVX2 + FMA + F16C quantized vector dot products
f32 vec_dot_q8_0_f32_avx2(const void* vx, const f32* y, u64 n);
f32 vec_dot_q4_k_f32_avx2(const void* vx, const f32* y, u64 n);
f32 vec_dot_q6_k_f32_avx2(const void* vx, const f32* y, u64 n);
f32 vec_dot_iq4_nl_f32_avx2(const void* vx, const f32* y, u64 n);

// Multi-threaded quantized/dense GEMV dispatched via ThreadPool.
// ggml_type_id matches GGMLType: 0=F32, 1=F16, 8=Q8_0, 12=Q4_K, 14=Q6_K, 20=IQ4_NL, 30=BF16.
Status gemv_quant_avx2(
    ThreadPool& pool,
    u32 ggml_type_id,
    const u8* W,
    const f32* x,
    f32* y,
    u64 rows,
    u64 cols
);

}  // namespace wininfer::cpu
