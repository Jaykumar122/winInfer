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

// Campaign 014: Exact non-saturating Q8_0 activation quantization (qs in [-127, 127])
// and integer AVX2 dot product (maddubs + madd; no VNNI/dp4a).
void quantize_row_q8_0_avx2(const f32* x, void* vx_q80, u64 n);
f32 vec_dot_q8_0_q8_0_avx2(const void* vx_q80, const void* vy_q80, u64 n);

// Fast integer dot products between Q2_K/Q3_K/Q4_K weight row and pre-quantized Q8_K activation row.
f32 vec_dot_q2_k_q8_k_avx2(const void* vx_q2k, const void* vy_q8k, u64 n);
f32 vec_dot_q3_k_q8_k_avx2(const void* vx_q3k, const void* vy_q8k, u64 n);
f32 vec_dot_q4_k_q8_k_avx2(const void* vx_q4k, const void* vy_q8k, u64 n);

// AVX2 + FMA RMSNorm
void rmsnorm_avx2(const f32* x, const f32* weight, f32* y, u64 n, f32 eps = 1e-6f);

// AVX2 fast SiLU in-place, sigmoid-mul in-place, and SwiGLU
void fast_silu_inplace_avx2(f32* x, u64 n);
void sigmoid_mul_inplace_avx2(f32* out, const f32* z, u64 n);
void swiglu_avx2(const f32* gate, const f32* up, f32* y, u64 n);
f32 swiglu_amax_avx2(const f32* gate, const f32* up, f32* y, u64 n);

// Single-threaded AVX2 + FMA row-major GEMV: y = W * x
void gemv_f32_avx2(const f32* W, const f32* x, f32* y, u64 rows, u64 cols);

// AVX2 + FMA + F16C quantized vector dot products
f32 vec_dot_q4_0_f32_avx2(const void* vx, const f32* y, u64 n);
f32 vec_dot_q8_0_f32_avx2(const void* vx, const f32* y, u64 n);
f32 vec_dot_q2_k_f32_avx2(const void* vx, const f32* y, u64 n);
f32 vec_dot_q3_k_f32_avx2(const void* vx, const f32* y, u64 n);
f32 vec_dot_q4_k_f32_avx2(const void* vx, const f32* y, u64 n);
f32 vec_dot_q6_k_f32_avx2(const void* vx, const f32* y, u64 n);
f32 vec_dot_iq4_nl_f32_avx2(const void* vx, const f32* y, u64 n);
f32 vec_dot_iq4_xs_f32_avx2(const void* vx, const f32* y, u64 n);
// Generic decode-then-dot for formats without a dedicated SIMD kernel (Q5_0/Q5_1/Q5_K).
f32 vec_dot_dequant_f32_avx2(u32 ggml_type_id, const void* vx, const f32* y, u64 n);
bool is_generic_dequant_type(u32 ggml_type_id) noexcept;

// Multi-threaded quantized/dense GEMV dispatched via ThreadPool.
// ggml_type_id matches GGMLType: 0=F32, 1=F16, 2=Q4_0, 8=Q8_0, 10=Q2_K, 11=Q3_K, 12=Q4_K, 14=Q6_K, 20=IQ4_NL, 30=BF16.
Status gemv_quant_avx2(
    ThreadPool& pool,
    u32 ggml_type_id,
    const u8* W,
    const f32* x,
    f32* y,
    u64 rows,
    u64 cols
);

// Campaign 012: Quantized GEMM backend & software prefetch configuration.
enum class GemmBackend : u8 {
    Reference = 0,
    Avx2 = 1,       // Baseline 1-row x 4-token kernel
    Tiled4x4 = 2,   // 4-token x 4-row register-blocked microkernel
    Tiled4x8 = 3,   // 4-token x 8-row register-blocked microkernel
    Tiled4x16 = 4,  // 4-token x 16-row register-blocked microkernel
    Auto = 5,
    Q8_0Int = 6     // Campaign 014: exact non-saturating Q8_0 x Q8_0 integer AVX2 kernel
};

enum class PrefetchPolicy : u8 {
    None = 0,          // Pure hardware prefetcher
    Conservative = 1,  // b+1, 2 cache lines (+0, +64), T0
    Moderate = 2,      // b+2, 3 cache lines (+0, +64, +128), T0
    Aggressive = 3,    // b+4 (T1, 3 CLs) + b+1 (T0, 3 CLs)
    Auto = 4
};

struct GemmConfig {
    GemmBackend backend = GemmBackend::Auto;
    PrefetchPolicy prefetch = PrefetchPolicy::Auto;
    bool stats_enabled = false;
};

struct GemmStats {
    u64 q4k_calls = 0;
    u64 tiled_calls = 0;
    u64 q8k_quant_ns = 0;
    u64 q4k_kernel_ns = 0;
    u64 q4k_weight_bytes = 0;
    u64 q8k_bytes = 0;
};

// Batched multi-token quantized/dense GEMM: Y_batch[m, r] = dot(W[r], X_batch[m])
// X_batch is [batch_m, cols] row-major; Y_batch is [batch_m, rows] row-major.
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

// Extended batched GEMM supporting explicit kernel backend, prefetch policy, and telemetry.
Status gemm_quant_avx2_ex(
    ThreadPool& pool,
    u32 ggml_type_id,
    const u8* W,
    const f32* X_batch,
    f32* Y_batch,
    u64 batch_m,
    u64 rows,
    u64 cols,
    const GemmConfig& cfg,
    GemmStats* stats = nullptr
);

}  // namespace wininfer::cpu
