#include "wininfer/cuda/cuda_deltanet.hpp"
#include "wininfer/cuda/cuda_backend.hpp"

#ifdef WININFER_ENABLE_CUDA

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <intrin.h>

namespace wininfer::cuda {

namespace kernels {
cudaError_t launch_gemm_batch_q8_0(const BlockQ8_0* weight,
                                   const f32* X,
                                   f32* Y,
                                   u32 batch_m,
                                   u32 rows,
                                   u32 cols,
                                   cudaStream_t stream);
cudaError_t launch_vec_dot_q8_0(const BlockQ8_0* weight,
                                const f32* x,
                                f32* y,
                                u32 rows,
                                u32 cols,
                                cudaStream_t stream);
cudaError_t launch_vec_dot_bf16(const u16* weight,
                                const f32* x,
                                f32* y,
                                u32 rows,
                                u32 cols,
                                cudaStream_t stream);
cudaError_t launch_gemm_batch_bf16(const u16* weight,
                                   const f32* X,
                                   f32* Y,
                                   u32 batch_m,
                                   u32 rows,
                                   u32 cols,
                                   cudaStream_t stream);
cudaError_t launch_hc_rmsnorm_batch(const f32* streams_batch,
                                    const f32* norm_w,
                                    f32* xn_batch,
                                    u32 batch_m,
                                    u32 hs,
                                    u32 hc,
                                    f32 eps,
                                    cudaStream_t stream);
cudaError_t launch_hc_silu_scale_inject_batch(const f32* down_batch,
                                              f32* lo_batch,
                                              f32* inject_batch,
                                              u32 batch_m,
                                              u32 down_rows,
                                              u32 lr,
                                              u32 hc,
                                              f32 inv_hc,
                                              bool has_inject,
                                              cudaStream_t stream);
cudaError_t launch_hc_gated_sum_batch(const f32* xn_batch,
                                      const f32* gate_batch,
                                      f32* out_batch,
                                      u32 batch_m,
                                      u32 hs,
                                      u32 hc,
                                      f32 inv_hc,
                                      cudaStream_t stream);
cudaError_t launch_hc_combine_batch(const f32* block_out,
                                    const f32* inject,
                                    f32* streams_io,
                                    u32 batch_m,
                                    u32 hs,
                                    u32 hc,
                                    f32 inv_hc,
                                    cudaStream_t stream);
} // namespace kernels

namespace {

constexpr int kBlockThreads = 256;
constexpr f32 kEpsDefault = 1e-6f;

inline bool dn_graphs_c065_enabled() noexcept {
    static const bool on = []() {
        const char* v = std::getenv("WININFER_DN_GRAPHS_C065");
        return v != nullptr && v[0] == '1';
    }();
    return on;
}

inline bool dn_kick_c065_enabled() noexcept {
    static const bool on = []() {
        const char* v = std::getenv("WININFER_DN_KICK_C065");
        return v != nullptr && v[0] == '1';
    }();
    return on;
}

__device__ __forceinline__ f32 d_silu(f32 x) { return x / (1.0f + expf(-x)); }
__device__ __forceinline__ f32 d_sigmoid(f32 x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ f32 d_softplus(f32 x) {
    if (x > 20.0f) return x;
    if (x < -20.0f) return expf(x);
    return log1pf(expf(x));
}

// K3: Causal depthwise conv1d (width 4) + SiLU, writing speculative state versions into pool slots.
__global__ void dn_conv_silu_pool_kernel(
    const f32* __restrict__ qkv_gate_in, // [M, conv_dim + val_dim]
    u32 qkv_stride,
    const f32* __restrict__ conv_w,      // [conv_dim, 4]
    const f32* __restrict__ state_in,    // [3, conv_dim]
    f32* __restrict__ state_v0,
    f32* __restrict__ state_v1,
    f32* __restrict__ state_v2,
    f32* __restrict__ state_v3,
    f32* __restrict__ conv_out,          // [M, conv_dim]
    u32 conv_dim,
    u32 M) {
    const u32 c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= conv_dim) return;

    f32 h0 = state_in[0u * conv_dim + c];
    f32 h1 = state_in[1u * conv_dim + c];
    f32 h2 = state_in[2u * conv_dim + c];
    const f32 w0 = __ldg(&conv_w[c * 4u + 0u]);
    const f32 w1 = __ldg(&conv_w[c * 4u + 1u]);
    const f32 w2 = __ldg(&conv_w[c * 4u + 2u]);
    const f32 w3 = __ldg(&conv_w[c * 4u + 3u]);

    for (u32 t = 0; t < M; ++t) {
        const f32 cur = qkv_gate_in[static_cast<u64>(t) * qkv_stride + c];
        const f32 acc = h0 * w0 + h1 * w1 + h2 * w2 + cur * w3;
        conv_out[static_cast<u64>(t) * conv_dim + c] = d_silu(acc);
        h0 = h1;
        h1 = h2;
        h2 = cur;
        f32* dst = (t == 0u) ? state_v0 : ((t == 1u) ? state_v1 : ((t == 2u) ? state_v2 : state_v3));
        if (dst != nullptr) {
            dst[0u * conv_dim + c] = h0;
            dst[1u * conv_dim + c] = h1;
            dst[2u * conv_dim + c] = h2;
        }
    }
}

// K3 (prefill): Causal depthwise conv1d (width 4) + SiLU, updating state_io once at end of chunk.
__global__ void dn_conv_silu_prefill_kernel(
    const f32* __restrict__ qkv_gate_in, // [M, conv_dim + val_dim]
    u32 qkv_stride,
    const f32* __restrict__ conv_w,      // [conv_dim, 4]
    f32* __restrict__ state_io,          // [3, conv_dim]
    f32* __restrict__ conv_out,          // [M, conv_dim]
    u32 conv_dim,
    u32 M) {
    const u32 c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= conv_dim) return;

    f32 h0 = state_io[0u * conv_dim + c];
    f32 h1 = state_io[1u * conv_dim + c];
    f32 h2 = state_io[2u * conv_dim + c];
    const f32 w0 = __ldg(&conv_w[c * 4u + 0u]);
    const f32 w1 = __ldg(&conv_w[c * 4u + 1u]);
    const f32 w2 = __ldg(&conv_w[c * 4u + 2u]);
    const f32 w3 = __ldg(&conv_w[c * 4u + 3u]);

    for (u32 t = 0; t < M; ++t) {
        const f32 cur = qkv_gate_in[static_cast<u64>(t) * qkv_stride + c];
        const f32 acc = h0 * w0 + h1 * w1 + h2 * w2 + cur * w3;
        conv_out[static_cast<u64>(t) * conv_dim + c] = d_silu(acc);
        h0 = h1;
        h1 = h2;
        h2 = cur;
    }
    state_io[0u * conv_dim + c] = h0;
    state_io[1u * conv_dim + c] = h1;
    state_io[2u * conv_dim + c] = h2;
}

// K4: Q/K L2 normalization (q scaled by 1/sqrt(DK), k scaled by 1.0)
__global__ void dn_qk_l2norm_kernel(
    f32* __restrict__ conv_out,
    u32 conv_dim,
    u32 key_dim,
    u32 hk_count,
    u32 dk,
    f32 eps) {
    const u32 hk = blockIdx.x;
    const u32 t = blockIdx.y;
    const u32 j = threadIdx.x;
    if (hk >= hk_count || j >= dk) return;

    f32* q_ptr = conv_out + static_cast<u64>(t) * conv_dim + hk * dk;
    f32* k_ptr = conv_out + static_cast<u64>(t) * conv_dim + key_dim + hk * dk;

    const f32 qv = q_ptr[j];
    const f32 kv = k_ptr[j];
    f32 q2 = qv * qv;
    f32 k2 = kv * kv;

    __shared__ f32 sq_sum[4];
    __shared__ f32 sk_sum[4];
    const u32 warp = j >> 5;
    const u32 lane = j & 31u;
    for (int off = 16; off > 0; off >>= 1) {
        q2 += __shfl_down_sync(0xFFFFFFFFu, q2, off);
        k2 += __shfl_down_sync(0xFFFFFFFFu, k2, off);
    }
    if (lane == 0u) { sq_sum[warp] = q2; sk_sum[warp] = k2; }
    __syncthreads();

    const f32 tot_q = sq_sum[0] + sq_sum[1] + sq_sum[2] + sq_sum[3];
    const f32 tot_k = sk_sum[0] + sk_sum[1] + sk_sum[2] + sk_sum[3];
    const f32 q_scale = rsqrtf(tot_q + eps) * (1.0f / sqrtf(static_cast<f32>(dk)));
    const f32 k_scale = rsqrtf(tot_k + eps);
    q_ptr[j] = qv * q_scale;
    k_ptr[j] = kv * k_scale;
}

// K5: Spill-free 2D tiled Gated DeltaNet recurrence for DK=128, DV=128.
// Grid:  (hv_count, 4) = 128 blocks across 16 SMs (4x more blocks than before).
// Block: (32, 4) = 128 threads; each warp has constant k_slice in [0,3] and 32 contiguous j columns
//        (exact 128B coalesced cache lines on S[i, j]).
// Each thread holds ONLY 32 state floats (zero register spills, zero stack frame!).
template <int DK, int DV>
__global__ __launch_bounds__(128, 4)
void dn_recurrence_pool_kernel(
    const f32* __restrict__ conv_out,    // [M, conv_dim]
    const f32* __restrict__ ba_in,       // [M, 2*Hv]
    const f32* __restrict__ a_coeff,     // [Hv] precomputed -exp(A_log)
    const f32* __restrict__ dt_bias,     // [Hv]
    const f32* __restrict__ S_in,
    f32* __restrict__ S_v0,
    f32* __restrict__ S_v1,
    f32* __restrict__ S_v2,
    f32* __restrict__ S_v3,
    f32* __restrict__ o_out,             // [M, val_dim]
    u32 conv_dim,
    u32 key_dim,
    u32 val_dim,
    u32 hk_count,
    u32 hv_count,
    u32 M) {
    constexpr int kChunks = 4;
    constexpr int kChunkRows = DK / kChunks;  // 32 rows per thread
    constexpr int kColsPerBlock = DV / kChunks; // 32 cols per block

    const u32 h = blockIdx.x;
    const u32 j_blk = blockIdx.y;
    const u32 tx = threadIdx.x;      // 0..31 (coalesced along DV)
    const u32 ks = threadIdx.y;      // 0..3  (DK slice)
    const u32 tid = ks * 32u + tx;   // 0..127
    const u32 j = j_blk * kColsPerBlock + tx;
    const u32 i0 = ks * kChunkRows;
    const u32 hk = h % hk_count;

    const u64 h_off = static_cast<u64>(h) * DK * DV + static_cast<u64>(i0) * DV + j;
    f32 s[kChunkRows];
#pragma unroll
    for (int i = 0; i < kChunkRows; ++i) {
        s[i] = __ldg(&S_in[h_off + i * DV]);
    }

    __shared__ f32 sk[DK];
    __shared__ f32 sq[DK];
    __shared__ f32 red_kv[kChunks][kColsPerBlock];
    __shared__ f32 red_out[kChunks][kColsPerBlock];

    const f32 ac = __ldg(&a_coeff[h]);
    const f32 db = __ldg(&dt_bias[h]);

    for (u32 t = 0; t < M; ++t) {
        const f32* base = conv_out + static_cast<u64>(t) * conv_dim;
        if (t > 0u) __syncthreads();
        sq[tid] = __ldg(&base[hk * DK + tid]);
        sk[tid] = __ldg(&base[key_dim + hk * DK + tid]);
        __syncthreads();

        f32 kv_part = 0.0f;
#pragma unroll
        for (int i = 0; i < kChunkRows; ++i) {
            kv_part = fmaf(s[i], sk[i0 + i], kv_part);
        }
        red_kv[ks][tx] = kv_part;
        const f32* bam = ba_in + static_cast<u64>(t) * (2u * hv_count);
        const f32 lr = d_sigmoid(__ldg(&bam[h]));
        const f32 decay = expf(ac * d_softplus(__ldg(&bam[hv_count + h]) + db));
        __syncthreads();
        const f32 kv_raw = red_kv[0][tx] + red_kv[1][tx] + red_kv[2][tx] + red_kv[3][tx];
        const f32 vh = __ldg(&base[2u * key_dim + h * DV + j]);
        const f32 delta = (vh - decay * kv_raw) * lr;

        f32 out_part = 0.0f;
#pragma unroll
        for (int i = 0; i < kChunkRows; ++i) {
            s[i] = fmaf(s[i], decay, sk[i0 + i] * delta);
            out_part = fmaf(s[i], sq[i0 + i], out_part);
        }
        red_out[ks][tx] = out_part;
        __syncthreads();
        if (ks == 0u) {
            o_out[static_cast<u64>(t) * val_dim + h * DV + j] =
                red_out[0][tx] + red_out[1][tx] + red_out[2][tx] + red_out[3][tx];
        }

        f32* dst = (t == 0u) ? S_v0 : ((t == 1u) ? S_v1 : ((t == 2u) ? S_v2 : S_v3));
        if (dst != nullptr) {
#pragma unroll
            for (int i = 0; i < kChunkRows; ++i) {
                __stcs(dst + h_off + i * DV, s[i]);
            }
        }
    }
}

// K5 (prefill): Same spill-free 2D tiled recurrence as dn_recurrence_pool_kernel,
// keeping the entire 128x128 head state in registers across all M tokens and writing S_io ONCE.
template <int DK, int DV>
__global__ __launch_bounds__(128, 4)
void dn_recurrence_prefill_kernel(
    const f32* __restrict__ conv_out,    // [M, conv_dim]
    const f32* __restrict__ ba_in,       // [M, 2*Hv]
    const f32* __restrict__ a_coeff,     // [Hv] precomputed -exp(A_log)
    const f32* __restrict__ dt_bias,     // [Hv]
    f32* __restrict__ S_io,              // [Hv, DK, DV]
    f32* __restrict__ o_out,             // [M, val_dim]
    u32 conv_dim,
    u32 key_dim,
    u32 val_dim,
    u32 hk_count,
    u32 hv_count,
    u32 M) {
    constexpr int kChunks = 4;
    constexpr int kChunkRows = DK / kChunks;
    constexpr int kColsPerBlock = DV / kChunks;

    const u32 h = blockIdx.x;
    const u32 j_blk = blockIdx.y;
    const u32 tx = threadIdx.x;
    const u32 ks = threadIdx.y;
    const u32 tid = ks * 32u + tx;
    const u32 j = j_blk * kColsPerBlock + tx;
    const u32 i0 = ks * kChunkRows;
    const u32 hk = h % hk_count;

    const u64 h_off = static_cast<u64>(h) * DK * DV + static_cast<u64>(i0) * DV + j;
    f32 s[kChunkRows];
#pragma unroll
    for (int i = 0; i < kChunkRows; ++i) {
        s[i] = S_io[h_off + i * DV];
    }

    __shared__ f32 sk[DK];
    __shared__ f32 sq[DK];
    __shared__ f32 red_kv[kChunks][kColsPerBlock];
    __shared__ f32 red_out[kChunks][kColsPerBlock];

    const f32 ac = __ldg(&a_coeff[h]);
    const f32 db = __ldg(&dt_bias[h]);

    for (u32 t = 0; t < M; ++t) {
        const f32* base = conv_out + static_cast<u64>(t) * conv_dim;
        if (t > 0u) __syncthreads();
        sq[tid] = __ldg(&base[hk * DK + tid]);
        sk[tid] = __ldg(&base[key_dim + hk * DK + tid]);
        __syncthreads();

        f32 kv_part = 0.0f;
#pragma unroll
        for (int i = 0; i < kChunkRows; ++i) {
            kv_part = fmaf(s[i], sk[i0 + i], kv_part);
        }
        red_kv[ks][tx] = kv_part;
        const f32* bam = ba_in + static_cast<u64>(t) * (2u * hv_count);
        const f32 lr = d_sigmoid(__ldg(&bam[h]));
        const f32 decay = expf(ac * d_softplus(__ldg(&bam[hv_count + h]) + db));
        __syncthreads();
        const f32 kv_raw = red_kv[0][tx] + red_kv[1][tx] + red_kv[2][tx] + red_kv[3][tx];
        const f32 vh = __ldg(&base[2u * key_dim + h * DV + j]);
        const f32 delta = (vh - decay * kv_raw) * lr;

        f32 out_part = 0.0f;
#pragma unroll
        for (int i = 0; i < kChunkRows; ++i) {
            s[i] = fmaf(s[i], decay, sk[i0 + i] * delta);
            out_part = fmaf(s[i], sq[i0 + i], out_part);
        }
        red_out[ks][tx] = out_part;
        __syncthreads();
        if (ks == 0u) {
            o_out[static_cast<u64>(t) * val_dim + h * DV + j] =
                red_out[0][tx] + red_out[1][tx] + red_out[2][tx] + red_out[3][tx];
        }
    }

#pragma unroll
    for (int i = 0; i < kChunkRows; ++i) {
        __stcs(S_io + h_off + i * DV, s[i]);
    }
}

// K6: Gated RMSNorm (per head) * weight * sigmoid(z) (CPU spec: gate_is_sigmoid = true!)
__global__ void dn_gated_rmsnorm_sigmoid_kernel(
    const f32* __restrict__ o_in,        // [M, val_dim]
    const f32* __restrict__ qkv_gate_in, // [M, conv_dim + val_dim]
    u32 qkv_stride,
    u32 conv_dim,
    const f32* __restrict__ norm_w,      // [dv]
    f32* __restrict__ y_out,             // [M, val_dim]
    u32 val_dim,
    u32 hv_count,
    u32 dv,
    f32 eps) {
    const u32 h = blockIdx.x;
    const u32 t = blockIdx.y;
    const u32 j = threadIdx.x;
    if (h >= hv_count || j >= dv) return;

    const u64 o_idx = static_cast<u64>(t) * val_dim + h * dv + j;
    const u64 z_idx = static_cast<u64>(t) * qkv_stride + conv_dim + h * dv + j;
    const f32 ov = o_in[o_idx];
    f32 sq = ov * ov;

    __shared__ f32 ss[4];
    const u32 warp = j >> 5;
    const u32 lane = j & 31u;
    for (int off = 16; off > 0; off >>= 1) {
        sq += __shfl_down_sync(0xFFFFFFFFu, sq, off);
    }
    if (lane == 0u) ss[warp] = sq;
    __syncthreads();
    const f32 rms = rsqrtf((ss[0] + ss[1] + ss[2] + ss[3]) * (1.0f / static_cast<f32>(dv)) + eps);
    y_out[o_idx] = ov * rms * __ldg(&norm_w[j]) * d_sigmoid(qkv_gate_in[z_idx]);
}

} // namespace

GpuDeltaNet::~GpuDeltaNet() {
    shutdown();
}

bool GpuDeltaNet::init(u32 num_dn_layers,
                       u32 hidden_size,
                       u32 num_key_heads,
                       u32 num_value_heads,
                       u32 key_head_dim,
                       u32 value_head_dim,
                       u32 conv_kernel_dim,
                       f32 rms_norm_eps) {
    shutdown();
    if (num_dn_layers == 0u || key_head_dim != 128u || value_head_dim != 128u || conv_kernel_dim != 4u) {
        return false;
    }

    num_layers_ = num_dn_layers;
    hs_ = hidden_size;
    hk_ = num_key_heads;
    hv_ = num_value_heads;
    dk_ = key_head_dim;
    dv_ = value_head_dim;
    conv_k_ = conv_kernel_dim;
    key_dim_ = hk_ * dk_;
    val_dim_ = hv_ * dv_;
    conv_dim_ = 2u * key_dim_ + val_dim_;
    eps_ = (rms_norm_eps > 0.0f) ? rms_norm_eps : kEpsDefault;

    cudaStream_t st = nullptr;
    if (cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking) != cudaSuccess) {
        return false;
    }
    stream_ = st;

    cudaEvent_t ev = nullptr;
    if (cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) != cudaSuccess) {
        shutdown();
        return false;
    }
    ev_done_ = ev;

    const u64 s_bytes = static_cast<u64>(hv_) * dk_ * dv_ * sizeof(f32);
    const u64 c_bytes = static_cast<u64>(3u) * conv_dim_ * sizeof(f32);
    const u64 x_bytes = static_cast<u64>(kMaxBatchM) * hs_ * sizeof(f32);
    const u64 ba_bytes = static_cast<u64>(kMaxBatchM) * 2u * hv_ * sizeof(f32);
    const u64 qg_bytes = static_cast<u64>(kMaxBatchM) * (conv_dim_ + val_dim_) * sizeof(f32);
    const u64 co_bytes = static_cast<u64>(kMaxBatchM) * conv_dim_ * sizeof(f32);
    const u64 v_bytes = static_cast<u64>(kMaxBatchM) * val_dim_ * sizeof(f32);

    auto align256 = [](u64 n) -> u64 { return (n + 255ULL) & ~255ULL; };
    const u64 state_arena_bytes =
        align256(x_bytes) + align256(ba_bytes) + align256(qg_bytes) + align256(co_bytes) +
        align256(v_bytes) + align256(v_bytes) + align256(x_bytes) +
        static_cast<u64>(num_layers_) * kPoolSlots * (align256(s_bytes) + align256(c_bytes));

    bool ok = true;
    ok = ok && (cudaMalloc(&d_state_arena_, static_cast<size_t>(state_arena_bytes)) == cudaSuccess);
    ok = ok && (cudaMallocHost(&h_x_pinned_, x_bytes) == cudaSuccess);
    ok = ok && (cudaMallocHost(&h_ba_pinned_, ba_bytes) == cudaSuccess);
    ok = ok && (cudaMallocHost(&h_y_pinned_, x_bytes) == cudaSuccess);
    if (!ok) {
        shutdown();
        return false;
    }
    u8* cursor = static_cast<u8*>(d_state_arena_);
    auto take = [&](u64 bytes) -> f32* {
        f32* p = reinterpret_cast<f32*>(cursor);
        cursor += align256(bytes);
        return p;
    };
    d_x_ = take(x_bytes);
    d_ba_ = take(ba_bytes);
    d_qkv_gate_out_ = take(qg_bytes);
    d_conv_out_ = take(co_bytes);
    d_o_ = take(v_bytes);
    d_ssm_in_ = take(v_bytes);
    d_y_ = take(x_bytes);
    allocated_bytes_ = state_arena_bytes;

    layers_.resize(num_layers_);
    for (u32 i = 0; i < num_layers_; ++i) {
        for (u32 s = 0; s < kPoolSlots; ++s) {
            layers_[i].d_S_pool[s] = take(s_bytes);
            layers_[i].d_conv_pool[s] = take(c_bytes);
            cudaMemsetAsync(layers_[i].d_S_pool[s], 0, s_bytes, st);
            cudaMemsetAsync(layers_[i].d_conv_pool[s], 0, c_bytes, st);
        }
    }
    cudaStreamSynchronize(st);
    initialized_ = true;
    return true;
}

bool GpuDeltaNet::init_weight_arena(u64 total_bytes) {
    if (!initialized_ || d_weights_arena_ != nullptr || total_bytes == 0u) {
        return false;
    }
    const u64 aligned = (total_bytes + 255ULL) & ~255ULL;
    if (cudaMalloc(&d_weights_arena_, static_cast<size_t>(aligned)) != cudaSuccess) {
        d_weights_arena_ = nullptr;
        return false;
    }
    weight_arena_bytes_ = aligned;
    weight_arena_off_ = 0u;
    allocated_bytes_ += aligned;
    return true;
}

void* GpuDeltaNet::alloc_weight_slice(u64 bytes) {
    const u64 aligned = (bytes + 255ULL) & ~255ULL;
    if (d_weights_arena_ != nullptr && weight_arena_off_ + aligned <= weight_arena_bytes_) {
        void* p = static_cast<u8*>(d_weights_arena_) + weight_arena_off_;
        weight_arena_off_ += aligned;
        return p;
    }
    void* p = nullptr;
    if (cudaMalloc(&p, static_cast<size_t>(bytes)) != cudaSuccess) {
        return nullptr;
    }
    allocated_bytes_ += bytes;
    return p;
}

void GpuDeltaNet::shutdown() {
    const bool w_arena = (d_weights_arena_ != nullptr);
    const bool s_arena = (d_state_arena_ != nullptr);
    for (auto& l : layers_) {
        if (!w_arena) {
            if (l.d_qkv_gate) cudaFree(l.d_qkv_gate);
            if (l.d_ssm_out) cudaFree(l.d_ssm_out);
            if (l.d_beta_alpha_bf16) cudaFree(l.d_beta_alpha_bf16);
            if (l.d_conv_w) cudaFree(l.d_conv_w);
            if (l.d_a_coeff) cudaFree(l.d_a_coeff);
            if (l.d_dt_bias) cudaFree(l.d_dt_bias);
            if (l.d_norm_w) cudaFree(l.d_norm_w);
            if (l.d_hc_norm) cudaFree(l.d_hc_norm);
        }
        for (u32 s = 0; s < kPoolSlots; ++s) {
            if (!s_arena) {
                if (l.d_S_pool[s]) cudaFree(l.d_S_pool[s]);
                if (l.d_conv_pool[s]) cudaFree(l.d_conv_pool[s]);
            }
            for (u32 m = 0; m < kMaxBatchM; ++m) {
                if (l.graphs[m][s]) {
                    cudaGraphExecDestroy(static_cast<cudaGraphExec_t>(l.graphs[m][s]));
                    l.graphs[m][s] = nullptr;
                }
                if (l.fused_graphs[m][s]) {
                    cudaGraphExecDestroy(static_cast<cudaGraphExec_t>(l.fused_graphs[m][s]));
                    l.fused_graphs[m][s] = nullptr;
                }
                if (l.fused_ffn_graphs[m][s]) {
                    cudaGraphExecDestroy(static_cast<cudaGraphExec_t>(l.fused_ffn_graphs[m][s]));
                    l.fused_ffn_graphs[m][s] = nullptr;
                }
            }
        }
    }
    layers_.clear();
    if (d_state_arena_) {
        cudaFree(d_state_arena_);
        d_state_arena_ = nullptr;
    } else {
        if (d_x_) cudaFree(d_x_);
        if (d_ba_) cudaFree(d_ba_);
        if (d_qkv_gate_out_) cudaFree(d_qkv_gate_out_);
        if (d_conv_out_) cudaFree(d_conv_out_);
        if (d_o_) cudaFree(d_o_);
        if (d_ssm_in_) cudaFree(d_ssm_in_);
        if (d_y_) cudaFree(d_y_);
    }
    if (d_weights_arena_) {
        cudaFree(d_weights_arena_);
        d_weights_arena_ = nullptr;
    }
    weight_arena_bytes_ = 0u;
    weight_arena_off_ = 0u;
    if (h_x_pinned_) cudaFreeHost(h_x_pinned_);
    if (h_ba_pinned_) cudaFreeHost(h_ba_pinned_);
    if (h_y_pinned_) cudaFreeHost(h_y_pinned_);
    if (d_pf_arena_) {
        cudaFree(d_pf_arena_);
        d_pf_arena_ = nullptr;
    } else {
        if (d_pf_x_) cudaFree(d_pf_x_);
        if (d_pf_ba_) cudaFree(d_pf_ba_);
        if (d_pf_qkv_gate_) cudaFree(d_pf_qkv_gate_);
        if (d_pf_conv_out_) cudaFree(d_pf_conv_out_);
        if (d_pf_o_) cudaFree(d_pf_o_);
    }
    if (h_pf_x_pinned_) cudaFreeHost(h_pf_x_pinned_);
    if (h_pf_ba_pinned_) cudaFreeHost(h_pf_ba_pinned_);
    if (h_pf_y_pinned_) cudaFreeHost(h_pf_y_pinned_);
    if (h_pf_streams_pinned_) {
        cudaFreeHost(h_pf_streams_pinned_);
        h_pf_streams_pinned_ = nullptr;
        h_pf_streams_bytes_ = 0u;
    }
    if (h_pf_inj_pinned_) {
        cudaFreeHost(h_pf_inj_pinned_);
        h_pf_inj_pinned_ = nullptr;
        h_pf_inj_bytes_ = 0u;
    }
    if (d_pf_streams_arena_) {
        cudaFree(d_pf_streams_arena_);
        d_pf_streams_arena_ = nullptr;
        d_pf_streams_ = nullptr;
        d_pf_attn_inj_ = nullptr;
        pf_streams_arena_bytes_ = 0u;
    }
    if (d_hc_arena_) {
        cudaFree(d_hc_arena_);
        d_hc_arena_ = nullptr;
    } else {
        if (d_hc_streams_) cudaFree(d_hc_streams_);
        if (d_hc_xn_) cudaFree(d_hc_xn_);
        if (d_hc_down_out_) cudaFree(d_hc_down_out_);
        if (d_hc_lo_) cudaFree(d_hc_lo_);
        if (d_hc_inj_) cudaFree(d_hc_inj_);
        if (d_hc_gate_) cudaFree(d_hc_gate_);
    }
    if (h_hc_streams_pinned_) cudaFreeHost(h_hc_streams_pinned_);
    if (h_hc_inj_pinned_) cudaFreeHost(h_hc_inj_pinned_);
    if (ev_done_) cudaEventDestroy(static_cast<cudaEvent_t>(ev_done_));
    if (stream_) cudaStreamDestroy(static_cast<cudaStream_t>(stream_));
    d_x_ = d_ba_ = d_qkv_gate_out_ = d_conv_out_ = d_o_ = d_ssm_in_ = d_y_ = nullptr;
    h_x_pinned_ = h_ba_pinned_ = h_y_pinned_ = nullptr;
    d_pf_x_ = d_pf_ba_ = d_pf_qkv_gate_ = d_pf_conv_out_ = d_pf_o_ = nullptr;
    h_pf_x_pinned_ = h_pf_ba_pinned_ = h_pf_y_pinned_ = nullptr;
    d_hc_streams_ = d_hc_xn_ = d_hc_down_out_ = d_hc_lo_ = d_hc_inj_ = d_hc_gate_ = nullptr;
    h_hc_streams_pinned_ = h_hc_inj_pinned_ = nullptr;
    hc_count_ = hc_lr_ = 0u;
    ev_done_ = stream_ = nullptr;
    allocated_bytes_ = 0u;
    initialized_ = false;
    all_uploaded_ = false;
}

bool GpuDeltaNet::upload_layer(u32 dn_idx,
                               const void* qkv_gate_q80,
                               u64 qkv_gate_bytes,
                               const void* ssm_out_q80,
                               u64 ssm_out_bytes,
                               const f32* conv_weight_f32,
                               const f32* a_coeff_f32,
                               const f32* dt_bias_f32,
                               const f32* norm_weight_f32,
                               const void* beta_alpha_bf16,
                               u64 beta_alpha_bytes) {
    if (!initialized_ || dn_idx >= num_layers_) return false;
    auto& l = layers_[dn_idx];
    cudaStream_t st = static_cast<cudaStream_t>(stream_);

    const u64 cw_bytes = static_cast<u64>(conv_dim_) * 4u * sizeof(f32);
    const u64 hv_bytes = static_cast<u64>(hv_) * sizeof(f32);
    const u64 nw_bytes = static_cast<u64>(dv_) * sizeof(f32);

    l.d_qkv_gate = alloc_weight_slice(qkv_gate_bytes);
    l.d_ssm_out = alloc_weight_slice(ssm_out_bytes);
    l.d_conv_w = static_cast<f32*>(alloc_weight_slice(cw_bytes));
    l.d_a_coeff = static_cast<f32*>(alloc_weight_slice(hv_bytes));
    l.d_dt_bias = static_cast<f32*>(alloc_weight_slice(hv_bytes));
    l.d_norm_w = static_cast<f32*>(alloc_weight_slice(nw_bytes));
    bool ok = (l.d_qkv_gate && l.d_ssm_out && l.d_conv_w && l.d_a_coeff && l.d_dt_bias && l.d_norm_w);
    if (!ok) return false;
    l.qkv_gate_bytes = qkv_gate_bytes;
    l.ssm_out_bytes = ssm_out_bytes;

    ok = ok && (cudaMemcpyAsync(l.d_qkv_gate, qkv_gate_q80, qkv_gate_bytes, cudaMemcpyHostToDevice, st) == cudaSuccess);
    ok = ok && (cudaMemcpyAsync(l.d_ssm_out, ssm_out_q80, ssm_out_bytes, cudaMemcpyHostToDevice, st) == cudaSuccess);
    ok = ok && (cudaMemcpyAsync(l.d_conv_w, conv_weight_f32, cw_bytes, cudaMemcpyHostToDevice, st) == cudaSuccess);
    ok = ok && (cudaMemcpyAsync(l.d_a_coeff, a_coeff_f32, hv_bytes, cudaMemcpyHostToDevice, st) == cudaSuccess);
    ok = ok && (cudaMemcpyAsync(l.d_dt_bias, dt_bias_f32, hv_bytes, cudaMemcpyHostToDevice, st) == cudaSuccess);
    ok = ok && (cudaMemcpyAsync(l.d_norm_w, norm_weight_f32, nw_bytes, cudaMemcpyHostToDevice, st) == cudaSuccess);

    if (beta_alpha_bf16 != nullptr && beta_alpha_bytes > 0u) {
        u16* p_ba = static_cast<u16*>(alloc_weight_slice(beta_alpha_bytes));
        if (p_ba != nullptr) {
            if (cudaMemcpyAsync(p_ba, beta_alpha_bf16, beta_alpha_bytes,
                                cudaMemcpyHostToDevice, st) == cudaSuccess) {
                l.d_beta_alpha_bf16 = p_ba;
            } else if (d_weights_arena_ == nullptr) {
                cudaFree(p_ba);
            }
        }
    }
    return ok;
}

bool GpuDeltaNet::finish_uploads() const {
    if (!initialized_) return false;
    cudaStream_t st = static_cast<cudaStream_t>(stream_);
    return cudaStreamSynchronize(st) == cudaSuccess;
}

bool GpuDeltaNet::upload_state(u32 dn_idx,
                               const f32* cpu_S,
                               const f32* cpu_conv_buf,
                               u32 cpu_conv_pos) {
    if (!initialized_ || dn_idx >= num_layers_) return false;
    auto& l = layers_[dn_idx];
    cudaStream_t st = static_cast<cudaStream_t>(stream_);
    l.cur_slot = 0u;

    const u64 s_bytes = static_cast<u64>(hv_) * dk_ * dv_ * sizeof(f32);
    cudaMemcpyAsync(l.d_S_pool[0], cpu_S, s_bytes, cudaMemcpyHostToDevice, st);

    // Unroll circular ring buffer [conv_pos+1..conv_pos+3] -> oldest..newest [0, 1, 2]
    for (u32 k = 0; k < 3u; ++k) {
        const u32 ring_idx = (cpu_conv_pos + 1u + k) & 3u;
        cudaMemcpyAsync(l.d_conv_pool[0] + static_cast<u64>(k) * conv_dim_,
                        cpu_conv_buf + static_cast<u64>(ring_idx) * conv_dim_,
                        static_cast<u64>(conv_dim_) * sizeof(f32),
                        cudaMemcpyHostToDevice, st);
    }
    return true;
}

bool GpuDeltaNet::download_state(u32 dn_idx,
                                 f32* cpu_S,
                                 f32* cpu_conv_buf,
                                 u32& cpu_conv_pos) const {
    if (!initialized_ || dn_idx >= num_layers_) return false;
    const auto& l = layers_[dn_idx];
    cudaStream_t st = static_cast<cudaStream_t>(stream_);

    const u64 s_bytes = static_cast<u64>(hv_) * dk_ * dv_ * sizeof(f32);
    cudaMemcpyAsync(cpu_S, l.d_S_pool[l.cur_slot], s_bytes, cudaMemcpyDeviceToHost, st);
    std::memset(cpu_conv_buf, 0, static_cast<u64>(4u) * conv_dim_ * sizeof(f32));
    for (u32 k = 0; k < 3u; ++k) {
        cudaMemcpyAsync(cpu_conv_buf + static_cast<u64>(k) * conv_dim_,
                        l.d_conv_pool[l.cur_slot] + static_cast<u64>(k) * conv_dim_,
                        static_cast<u64>(conv_dim_) * sizeof(f32),
                        cudaMemcpyDeviceToHost, st);
    }
    cpu_conv_pos = 3u;
    cudaStreamSynchronize(st);
    return true;
}

bool GpuDeltaNet::forward_batch(u32 dn_idx,
                                u32 batch_m,
                                const f32* host_x_norm,
                                const f32* host_beta_alpha,
                                f32* host_y_out) {
    if (!is_ready() || dn_idx >= num_layers_ || batch_m == 0u || batch_m > kMaxBatchM) {
        return false;
    }
    static const bool kProfC069 = []() {
        const char* v = std::getenv("WININFER_PROFILE_DN_C069");
        return v != nullptr && v[0] == '1';
    }();
    struct DnProf { u64 calls = 0, g_hits = 0, g_builds = 0; f64 in_us = 0, gl_us = 0, er_us = 0, wait_us = 0, out_us = 0; };
    static DnProf dprof;
    const auto tp0 = kProfC069 ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    auto prof_add = [&](f64& acc, const std::chrono::steady_clock::time_point& a) {
        if (kProfC069) {
            acc += std::chrono::duration<f64, std::micro>(std::chrono::steady_clock::now() - a).count();
        }
    };
    auto& l = layers_[dn_idx];
    cudaStream_t st = static_cast<cudaStream_t>(stream_);
    cudaEvent_t ev = static_cast<cudaEvent_t>(ev_done_);

    const u64 x_bytes = static_cast<u64>(batch_m) * hs_ * sizeof(f32);
    const u64 ba_bytes = static_cast<u64>(batch_m) * 2u * hv_ * sizeof(f32);
    const bool use_gpu_ba = (host_beta_alpha == nullptr && l.d_beta_alpha_bf16 != nullptr);
    std::memcpy(h_x_pinned_, host_x_norm, static_cast<size_t>(x_bytes));
    if (!use_gpu_ba) {
        if (host_beta_alpha == nullptr) return false;
        std::memcpy(h_ba_pinned_, host_beta_alpha, static_cast<size_t>(ba_bytes));
    }
    if (kProfC069) prof_add(dprof.in_us, tp0);
    const auto tp1 = kProfC069 ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};

    const u32 cur = l.cur_slot;
    const u32 qkv_stride = conv_dim_ + val_dim_;
    cudaError_t err = cudaSuccess;

    auto enqueue_body = [&]() -> bool {
        cudaMemcpyAsync(d_x_, h_x_pinned_, x_bytes, cudaMemcpyHostToDevice, st);
        if (use_gpu_ba) {
            if (batch_m == 1u) {
                err = kernels::launch_vec_dot_bf16(l.d_beta_alpha_bf16, d_x_, d_ba_, 2u * hv_, hs_, st);
            } else {
                err = kernels::launch_gemm_batch_bf16(l.d_beta_alpha_bf16, d_x_, d_ba_, batch_m, 2u * hv_, hs_, st);
            }
            if (err != cudaSuccess) return false;
        } else {
            cudaMemcpyAsync(d_ba_, h_ba_pinned_, ba_bytes, cudaMemcpyHostToDevice, st);
        }

        // K1 + K2: qkv_gate [12288, 2048] Q8_0 (reuses pre-quantized dp4a kernel when WININFER_GPU_KERNELS_C060=preq!)
        if (batch_m == 1u) {
            err = kernels::launch_vec_dot_q8_0(
                static_cast<const BlockQ8_0*>(l.d_qkv_gate), d_x_, d_qkv_gate_out_, qkv_stride, hs_, st);
        } else {
            err = kernels::launch_gemm_batch_q8_0(
                static_cast<const BlockQ8_0*>(l.d_qkv_gate), d_x_, d_qkv_gate_out_, batch_m, qkv_stride, hs_, st);
        }
        if (err != cudaSuccess) return false;

        f32* c_v[4] = {nullptr, nullptr, nullptr, nullptr};
        f32* s_v[4] = {nullptr, nullptr, nullptr, nullptr};
        for (u32 t = 0; t < batch_m; ++t) {
            const u32 dst = (cur + 1u + t) & (kPoolSlots - 1u);
            c_v[t] = l.d_conv_pool[dst];
            s_v[t] = l.d_S_pool[dst];
        }

        // K3: Causal conv1d + SiLU
        dn_conv_silu_pool_kernel<<<(conv_dim_ + kBlockThreads - 1u) / kBlockThreads, kBlockThreads, 0, st>>>(
            d_qkv_gate_out_, qkv_stride, l.d_conv_w, l.d_conv_pool[cur],
            c_v[0], c_v[1], c_v[2], c_v[3], d_conv_out_, conv_dim_, batch_m);

        // K4: Q/K L2 normalization
        dn_qk_l2norm_kernel<<<dim3(hk_, batch_m), dk_, 0, st>>>(
            d_conv_out_, conv_dim_, key_dim_, hk_, dk_, eps_);

        // K5: Spill-free 2D tiled Gated DeltaNet recurrence (128 blocks x 128 threads, 32 regs state/thread)
        dn_recurrence_pool_kernel<128, 128><<<dim3(hv_, 4u), dim3(32u, 4u), 0, st>>>(
            d_conv_out_, d_ba_, l.d_a_coeff, l.d_dt_bias, l.d_S_pool[cur],
            s_v[0], s_v[1], s_v[2], s_v[3], d_o_, conv_dim_, key_dim_, val_dim_, hk_, hv_, batch_m);

        // K6: Gated RMSNorm * weight * sigmoid(z)
        dn_gated_rmsnorm_sigmoid_kernel<<<dim3(hv_, batch_m), dv_, 0, st>>>(
            d_o_, d_qkv_gate_out_, qkv_stride, conv_dim_, l.d_norm_w, d_ssm_in_, val_dim_, hv_, dv_, eps_);

        // K7: ssm_out [2048, 4096] Q8_0
        if (batch_m == 1u) {
            err = kernels::launch_vec_dot_q8_0(
                static_cast<const BlockQ8_0*>(l.d_ssm_out), d_ssm_in_, d_y_, hs_, val_dim_, st);
        } else {
            err = kernels::launch_gemm_batch_q8_0(
                static_cast<const BlockQ8_0*>(l.d_ssm_out), d_ssm_in_, d_y_, batch_m, hs_, val_dim_, st);
        }
        if (err != cudaSuccess) return false;

        cudaMemcpyAsync(h_y_pinned_, d_y_, x_bytes, cudaMemcpyDeviceToHost, st);
        return true;
    };

    if (dn_graphs_c065_enabled()) {
        void*& g_slot = l.graphs[batch_m - 1u][cur];
        if (g_slot == nullptr) {
            if (kProfC069) ++dprof.g_builds;
            // Ensure preq lazy buffers exist BEFORE stream capture
            if (batch_m == 1u) {
                kernels::launch_vec_dot_q8_0(static_cast<const BlockQ8_0*>(l.d_qkv_gate), d_x_, d_qkv_gate_out_, qkv_stride, hs_, st);
            } else {
                kernels::launch_gemm_batch_q8_0(static_cast<const BlockQ8_0*>(l.d_qkv_gate), d_x_, d_qkv_gate_out_, batch_m, qkv_stride, hs_, st);
            }
            cudaStreamSynchronize(st);

            cudaGraph_t graph = nullptr;
            if (cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
                const bool cap_ok = enqueue_body();
                if (cudaStreamEndCapture(st, &graph) == cudaSuccess && cap_ok && graph != nullptr) {
                    cudaGraphExec_t exec = nullptr;
                    if (cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0) == cudaSuccess && exec != nullptr) {
                        g_slot = exec;
                    }
                    cudaGraphDestroy(graph);
                }
            }
        }
        if (g_slot != nullptr) {
            if (kProfC069) ++dprof.g_hits;
            if (cudaGraphLaunch(static_cast<cudaGraphExec_t>(g_slot), st) != cudaSuccess) {
                return false;
            }
        } else {
            if (!enqueue_body()) return false;
        }
    } else {
        if (!enqueue_body()) return false;
    }
    if (kProfC069) prof_add(dprof.gl_us, tp1);

    auto prof_report = [&]() {
        if (!kProfC069) return;
        ++dprof.calls;
        if (dprof.calls % 510u == 0u) {
            std::fprintf(stderr,
                "[DNPROF] calls=%llu hit=%llu build=%llu avg_us: in=%.2f gl=%.2f er=%.2f wait=%.2f out=%.2f total=%.2f\n",
                (unsigned long long)dprof.calls, (unsigned long long)dprof.g_hits, (unsigned long long)dprof.g_builds,
                dprof.in_us / 510.0, dprof.gl_us / 510.0, dprof.er_us / 510.0, dprof.wait_us / 510.0, dprof.out_us / 510.0,
                (dprof.in_us + dprof.gl_us + dprof.er_us + dprof.wait_us + dprof.out_us) / 510.0);
            dprof.in_us = dprof.gl_us = dprof.er_us = dprof.wait_us = dprof.out_us = 0;
        }
    };
    auto prof_out = [&](const std::chrono::steady_clock::time_point& a) {
        std::memcpy(host_y_out, h_y_pinned_, static_cast<size_t>(x_bytes));
        if (kProfC069) {
            prof_add(dprof.out_us, a);
            prof_report();
        }
    };

    static const bool dn_sync_direct_c069 = []() {
        const char* v = std::getenv("WININFER_DN_SYNC_C069");
        return v != nullptr && v[0] == '1';
    }();
    if (dn_sync_direct_c069) {
        const auto tp_s0 = kProfC069 ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        if (cudaStreamSynchronize(st) != cudaSuccess) {
            return false;
        }
        if (kProfC069) prof_add(dprof.wait_us, tp_s0);
        const auto tp_o0 = kProfC069 ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        prof_out(tp_o0);
        return true;
    }

    const auto tp_e0 = kProfC069 ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    if (dn_kick_c065_enabled()) {
        (void)cudaStreamQuery(st);
    }
    cudaEventRecord(ev, st);
    if (kProfC069) prof_add(dprof.er_us, tp_e0);

    // Low-latency spin-poll with fallback
    const auto tp_poll0 = kProfC069 ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    for (int spin = 0; spin < 65536; ++spin) {
        err = cudaEventQuery(ev);
        if (err == cudaSuccess) {
            if (kProfC069) prof_add(dprof.wait_us, tp_poll0);
            const auto tp_o0 = kProfC069 ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            prof_out(tp_o0);
            return true;
        }
        if (err != cudaErrorNotReady) {
            return false;
        }
        _mm_pause();
    }
    if (cudaEventSynchronize(ev) != cudaSuccess) {
        return false;
    }
    if (kProfC069) prof_add(dprof.wait_us, tp_poll0);
    const auto tp_o0 = kProfC069 ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    prof_out(tp_o0);
    return true;
}

bool GpuDeltaNet::ensure_hc_scratch(u32 hc, u32 lr) {
    if (d_hc_streams_ != nullptr) {
        return (hc == hc_count_ && lr == hc_lr_);
    }
    const u32 hc_dim = hc * hs_;
    const u32 down_rows = lr + hc;
    const u64 s_bytes = static_cast<u64>(kMaxBatchM) * hc_dim * sizeof(f32);
    const u64 d_bytes = static_cast<u64>(kMaxBatchM) * down_rows * sizeof(f32);
    const u64 lo_bytes = static_cast<u64>(kMaxBatchM) * lr * sizeof(f32);
    const u64 inj_bytes = static_cast<u64>(kMaxBatchM) * hc * sizeof(f32);
    auto align256 = [](u64 n) -> u64 { return (n + 255ULL) & ~255ULL; };
    const u64 hc_arena_bytes = align256(s_bytes) * 3u + align256(d_bytes) + align256(lo_bytes) + align256(inj_bytes);
    bool ok = true;
    ok = ok && (cudaMalloc(&d_hc_arena_, static_cast<size_t>(hc_arena_bytes)) == cudaSuccess);
    ok = ok && (cudaMallocHost(&h_hc_streams_pinned_, s_bytes) == cudaSuccess);
    ok = ok && (cudaMallocHost(&h_hc_inj_pinned_, inj_bytes) == cudaSuccess);
    if (!ok) {
        if (d_hc_arena_) cudaFree(d_hc_arena_);
        if (h_hc_streams_pinned_) cudaFreeHost(h_hc_streams_pinned_);
        if (h_hc_inj_pinned_) cudaFreeHost(h_hc_inj_pinned_);
        d_hc_arena_ = nullptr;
        h_hc_streams_pinned_ = h_hc_inj_pinned_ = nullptr;
        return false;
    }
    u8* hc_cur = static_cast<u8*>(d_hc_arena_);
    auto take_hc = [&](u64 bytes) -> f32* {
        f32* p = reinterpret_cast<f32*>(hc_cur);
        hc_cur += align256(bytes);
        return p;
    };
    d_hc_streams_ = take_hc(s_bytes);
    d_hc_xn_ = take_hc(s_bytes);
    d_hc_down_out_ = take_hc(d_bytes);
    d_hc_lo_ = take_hc(lo_bytes);
    d_hc_inj_ = take_hc(inj_bytes);
    d_hc_gate_ = take_hc(s_bytes);
    hc_count_ = hc;
    hc_lr_ = lr;
    allocated_bytes_ += hc_arena_bytes;
    return true;
}

bool GpuDeltaNet::bind_hc_attn(u32 dn_idx,
                               const f32* host_hc_norm,
                               const void* d_hc_down,
                               u32 down_type_id,
                               const void* d_hc_up,
                               u32 up_type_id,
                               u32 hc,
                               u32 lr) {
    if (!initialized_ || dn_idx >= num_layers_ || host_hc_norm == nullptr ||
        d_hc_down == nullptr || d_hc_up == nullptr || hc == 0u || lr == 0u) {
        return false;
    }
    if ((down_type_id != kGgmlTypeQ8_0 && down_type_id != kGgmlTypeBF16) ||
        (up_type_id != kGgmlTypeQ8_0 && up_type_id != kGgmlTypeBF16)) {
        return false;
    }
    if (!ensure_hc_scratch(hc, lr)) {
        return false;
    }
    auto& l = layers_[dn_idx];
    cudaStream_t st = static_cast<cudaStream_t>(stream_);
    const u64 norm_bytes = static_cast<u64>(hc) * hs_ * sizeof(f32);
    if (l.d_hc_norm != nullptr && d_weights_arena_ == nullptr) {
        cudaFree(l.d_hc_norm);
        l.d_hc_norm = nullptr;
    }
    l.d_hc_norm = static_cast<f32*>(alloc_weight_slice(norm_bytes));
    if (l.d_hc_norm == nullptr) {
        return false;
    }
    if (cudaMemcpyAsync(l.d_hc_norm, host_hc_norm, static_cast<size_t>(norm_bytes),
                        cudaMemcpyHostToDevice, st) != cudaSuccess) {
        if (d_weights_arena_ == nullptr) {
            cudaFree(l.d_hc_norm);
            l.d_hc_norm = nullptr;
        }
        return false;
    }
    l.d_hc_down = d_hc_down;
    l.hc_down_type = down_type_id;
    l.d_hc_up = d_hc_up;
    l.hc_up_type = up_type_id;
    return true;
}

bool GpuDeltaNet::bind_hc_ffn(u32 dn_idx,
                              const f32* d_hc_ffn_norm,
                              const void* d_hc_ffn_down,
                              u32 down_type_id,
                              const void* d_hc_ffn_up,
                              u32 up_type_id) {
    if (!initialized_ || dn_idx >= num_layers_ || d_hc_ffn_norm == nullptr ||
        d_hc_ffn_down == nullptr || d_hc_ffn_up == nullptr) {
        return false;
    }
    if ((down_type_id != kGgmlTypeQ8_0 && down_type_id != kGgmlTypeBF16) ||
        (up_type_id != kGgmlTypeQ8_0 && up_type_id != kGgmlTypeBF16)) {
        return false;
    }
    auto& l = layers_[dn_idx];
    l.d_hc_ffn_norm = d_hc_ffn_norm;
    l.d_hc_ffn_down = d_hc_ffn_down;
    l.hc_ffn_down_type = down_type_id;
    l.d_hc_ffn_up = d_hc_ffn_up;
    l.hc_ffn_up_type = up_type_id;
    return true;
}

bool GpuDeltaNet::forward_hc_attn_ffn_batch(u32 dn_idx,
                                            u32 batch_m,
                                            const f32* host_streams_in,
                                            f32* host_streams_out,
                                            f32* host_ffn_inject_out,
                                            f32* host_ffn_layer_in_out) {
    if (!is_ready() || dn_idx >= num_layers_ || batch_m == 0u || batch_m > kMaxBatchM ||
        host_streams_in == nullptr || host_streams_out == nullptr ||
        host_ffn_inject_out == nullptr || host_ffn_layer_in_out == nullptr) {
        return false;
    }
    auto& l = layers_[dn_idx];
    if (!has_hc_ffn(dn_idx) || l.d_beta_alpha_bf16 == nullptr || d_hc_streams_ == nullptr) {
        return false;
    }

    cudaStream_t st = static_cast<cudaStream_t>(stream_);
    cudaEvent_t ev = static_cast<cudaEvent_t>(ev_done_);
    const u32 hc = hc_count_;
    const u32 lr = hc_lr_;
    const u32 hc_dim = hc * hs_;
    const u32 down_rows = lr + hc;
    const f32 inv_hc = 1.0f / static_cast<f32>(hc);
    const u64 s_bytes = static_cast<u64>(batch_m) * hc_dim * sizeof(f32);
    const u64 x_bytes = static_cast<u64>(batch_m) * hs_ * sizeof(f32);
    const u64 inj_bytes = static_cast<u64>(batch_m) * hc * sizeof(f32);
    const u32 cur = l.cur_slot;
    const u32 qkv_stride = conv_dim_ + val_dim_;

    std::memcpy(h_hc_streams_pinned_, host_streams_in, static_cast<size_t>(s_bytes));

    auto launch_hc_proj = [&](const void* w, u32 tid, const f32* x, f32* y, u32 r, u32 c) -> cudaError_t {
        if (batch_m == 1u) {
            if (tid == kGgmlTypeQ8_0) return kernels::launch_vec_dot_q8_0(static_cast<const BlockQ8_0*>(w), x, y, r, c, st);
            return kernels::launch_vec_dot_bf16(static_cast<const u16*>(w), x, y, r, c, st);
        }
        if (tid == kGgmlTypeQ8_0) return kernels::launch_gemm_batch_q8_0(static_cast<const BlockQ8_0*>(w), x, y, batch_m, r, c, st);
        return kernels::launch_gemm_batch_bf16(static_cast<const u16*>(w), x, y, batch_m, r, c, st);
    };

    auto enqueue_body = [&]() -> bool {
        if (cudaMemcpyAsync(d_hc_streams_, h_hc_streams_pinned_, static_cast<size_t>(s_bytes),
                            cudaMemcpyHostToDevice, st) != cudaSuccess) {
            return false;
        }
        // 1) HC_attn mix -> d_x_ (layer_in) + d_hc_inj_ (attn inject)
        if (kernels::launch_hc_rmsnorm_batch(
                d_hc_streams_, l.d_hc_norm, d_hc_xn_, batch_m, hs_, hc, eps_, st) != cudaSuccess) return false;
        if (launch_hc_proj(l.d_hc_down, l.hc_down_type, d_hc_xn_, d_hc_down_out_, down_rows, hc_dim) != cudaSuccess) return false;
        if (kernels::launch_hc_silu_scale_inject_batch(
                d_hc_down_out_, d_hc_lo_, d_hc_inj_, batch_m, down_rows, lr, hc, inv_hc, true, st) != cudaSuccess) return false;
        if (launch_hc_proj(l.d_hc_up, l.hc_up_type, d_hc_lo_, d_hc_gate_, hc_dim, lr) != cudaSuccess) return false;
        if (kernels::launch_hc_gated_sum_batch(
                d_hc_xn_, d_hc_gate_, d_x_, batch_m, hs_, hc, inv_hc, st) != cudaSuccess) return false;

        // 2) DeltaNet K1..K7 -> d_y_ (attn_out)
        cudaError_t err = cudaSuccess;
        if (batch_m == 1u) {
            err = kernels::launch_vec_dot_bf16(l.d_beta_alpha_bf16, d_x_, d_ba_, 2u * hv_, hs_, st);
            if (err == cudaSuccess) {
                err = kernels::launch_vec_dot_q8_0(
                    static_cast<const BlockQ8_0*>(l.d_qkv_gate), d_x_, d_qkv_gate_out_, qkv_stride, hs_, st);
            }
        } else {
            err = kernels::launch_gemm_batch_bf16(l.d_beta_alpha_bf16, d_x_, d_ba_, batch_m, 2u * hv_, hs_, st);
            if (err == cudaSuccess) {
                err = kernels::launch_gemm_batch_q8_0(
                    static_cast<const BlockQ8_0*>(l.d_qkv_gate), d_x_, d_qkv_gate_out_, batch_m, qkv_stride, hs_, st);
            }
        }
        if (err != cudaSuccess) return false;

        f32* c_v[4] = {nullptr, nullptr, nullptr, nullptr};
        f32* s_v[4] = {nullptr, nullptr, nullptr, nullptr};
        for (u32 t = 0; t < batch_m; ++t) {
            const u32 dst = (cur + 1u + t) & (kPoolSlots - 1u);
            c_v[t] = l.d_conv_pool[dst];
            s_v[t] = l.d_S_pool[dst];
        }
        dn_conv_silu_pool_kernel<<<(conv_dim_ + kBlockThreads - 1u) / kBlockThreads, kBlockThreads, 0, st>>>(
            d_qkv_gate_out_, qkv_stride, l.d_conv_w, l.d_conv_pool[cur],
            c_v[0], c_v[1], c_v[2], c_v[3], d_conv_out_, conv_dim_, batch_m);
        dn_qk_l2norm_kernel<<<dim3(hk_, batch_m), dk_, 0, st>>>(
            d_conv_out_, conv_dim_, key_dim_, hk_, dk_, eps_);
        dn_recurrence_pool_kernel<128, 128><<<dim3(hv_, 4u), dim3(32u, 4u), 0, st>>>(
            d_conv_out_, d_ba_, l.d_a_coeff, l.d_dt_bias, l.d_S_pool[cur],
            s_v[0], s_v[1], s_v[2], s_v[3], d_o_, conv_dim_, key_dim_, val_dim_, hk_, hv_, batch_m);
        dn_gated_rmsnorm_sigmoid_kernel<<<dim3(hv_, batch_m), dv_, 0, st>>>(
            d_o_, d_qkv_gate_out_, qkv_stride, conv_dim_, l.d_norm_w, d_ssm_in_, val_dim_, hv_, dv_, eps_);

        if (batch_m == 1u) {
            err = kernels::launch_vec_dot_q8_0(
                static_cast<const BlockQ8_0*>(l.d_ssm_out), d_ssm_in_, d_y_, hs_, val_dim_, st);
        } else {
            err = kernels::launch_gemm_batch_q8_0(
                static_cast<const BlockQ8_0*>(l.d_ssm_out), d_ssm_in_, d_y_, batch_m, hs_, val_dim_, st);
        }
        if (err != cudaSuccess) return false;

        // 3) Residual combine on GPU: d_hc_streams_ += 2*sigmoid(d_hc_inj_/hc) * d_y_
        if (kernels::launch_hc_combine_batch(
                d_y_, d_hc_inj_, d_hc_streams_, batch_m, hs_, hc, inv_hc, st) != cudaSuccess) return false;

        // 4) HC_ffn mix -> d_y_ (ffn layer_in) + d_hc_inj_ (ffn inject)
        if (kernels::launch_hc_rmsnorm_batch(
                d_hc_streams_, l.d_hc_ffn_norm, d_hc_xn_, batch_m, hs_, hc, eps_, st) != cudaSuccess) return false;
        if (launch_hc_proj(l.d_hc_ffn_down, l.hc_ffn_down_type, d_hc_xn_, d_hc_down_out_, down_rows, hc_dim) != cudaSuccess) return false;
        if (kernels::launch_hc_silu_scale_inject_batch(
                d_hc_down_out_, d_hc_lo_, d_hc_inj_, batch_m, down_rows, lr, hc, inv_hc, true, st) != cudaSuccess) return false;
        if (launch_hc_proj(l.d_hc_ffn_up, l.hc_ffn_up_type, d_hc_lo_, d_hc_gate_, hc_dim, lr) != cudaSuccess) return false;
        if (kernels::launch_hc_gated_sum_batch(
                d_hc_xn_, d_hc_gate_, d_y_, batch_m, hs_, hc, inv_hc, st) != cudaSuccess) return false;

        // 5) Single-sync D2H of updated streams, ffn layer_in, and ffn inject weights
        if (cudaMemcpyAsync(h_hc_streams_pinned_, d_hc_streams_, static_cast<size_t>(s_bytes),
                            cudaMemcpyDeviceToHost, st) != cudaSuccess) return false;
        if (cudaMemcpyAsync(h_y_pinned_, d_y_, static_cast<size_t>(x_bytes),
                            cudaMemcpyDeviceToHost, st) != cudaSuccess) return false;
        if (cudaMemcpyAsync(h_hc_inj_pinned_, d_hc_inj_, static_cast<size_t>(inj_bytes),
                            cudaMemcpyDeviceToHost, st) != cudaSuccess) return false;
        return true;
    };

    if (dn_graphs_c065_enabled()) {
        void*& g_slot = l.fused_ffn_graphs[batch_m - 1u][cur];
        if (g_slot == nullptr) {
            // Warm up ONLY lazy Q8_0 preq scratch buffers (never run enqueue_body() before capture!).
            if (l.hc_down_type == kGgmlTypeQ8_0) {
                (void)launch_hc_proj(l.d_hc_down, l.hc_down_type, d_hc_xn_, d_hc_down_out_, down_rows, hc_dim);
            } else if (l.hc_ffn_down_type == kGgmlTypeQ8_0) {
                (void)launch_hc_proj(l.d_hc_ffn_down, l.hc_ffn_down_type, d_hc_xn_, d_hc_down_out_, down_rows, hc_dim);
            }
            if (batch_m == 1u) {
                (void)kernels::launch_vec_dot_q8_0(
                    static_cast<const BlockQ8_0*>(l.d_qkv_gate), d_x_, d_qkv_gate_out_, qkv_stride, hs_, st);
            } else {
                (void)kernels::launch_gemm_batch_q8_0(
                    static_cast<const BlockQ8_0*>(l.d_qkv_gate), d_x_, d_qkv_gate_out_, batch_m, qkv_stride, hs_, st);
            }
            if (cudaStreamSynchronize(st) != cudaSuccess) return false;
            cudaGraph_t graph = nullptr;
            if (cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
                const bool cap_ok = enqueue_body();
                if (cudaStreamEndCapture(st, &graph) == cudaSuccess && cap_ok && graph != nullptr) {
                    cudaGraphExec_t exec = nullptr;
                    if (cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0) == cudaSuccess && exec != nullptr) {
                        g_slot = exec;
                    }
                    cudaGraphDestroy(graph);
                } else {
                    if (graph != nullptr) cudaGraphDestroy(graph);
                    (void)cudaGetLastError();
                }
            }
        }
        if (g_slot != nullptr) {
            if (cudaGraphLaunch(static_cast<cudaGraphExec_t>(g_slot), st) != cudaSuccess) return false;
        } else {
            if (!enqueue_body()) return false;
        }
    } else {
        if (!enqueue_body()) return false;
    }

    if (dn_kick_c065_enabled()) {
        (void)cudaStreamQuery(st);
    }
    if (cudaEventRecord(ev, st) != cudaSuccess) return false;
    for (int spin = 0; spin < 65536; ++spin) {
        const cudaError_t err = cudaEventQuery(ev);
        if (err == cudaSuccess) {
            std::memcpy(host_streams_out, h_hc_streams_pinned_, static_cast<size_t>(s_bytes));
            std::memcpy(host_ffn_layer_in_out, h_y_pinned_, static_cast<size_t>(x_bytes));
            std::memcpy(host_ffn_inject_out, h_hc_inj_pinned_, static_cast<size_t>(inj_bytes));
            return true;
        }
        if (err != cudaErrorNotReady) return false;
        _mm_pause();
    }
    if (cudaEventSynchronize(ev) != cudaSuccess) return false;
    std::memcpy(host_streams_out, h_hc_streams_pinned_, static_cast<size_t>(s_bytes));
    std::memcpy(host_ffn_layer_in_out, h_y_pinned_, static_cast<size_t>(x_bytes));
    std::memcpy(host_ffn_inject_out, h_hc_inj_pinned_, static_cast<size_t>(inj_bytes));
    return true;
}

bool GpuDeltaNet::forward_hc_attn_batch(u32 dn_idx,
                                        u32 batch_m,
                                        const f32* host_streams_batch,
                                        f32* host_inject_out,
                                        f32* host_attn_out) {
    if (!is_ready() || dn_idx >= num_layers_ || batch_m == 0u || batch_m > kMaxBatchM ||
        host_streams_batch == nullptr || host_inject_out == nullptr || host_attn_out == nullptr) {
        return false;
    }
    auto& l = layers_[dn_idx];
    if (l.d_hc_norm == nullptr || l.d_hc_down == nullptr || l.d_hc_up == nullptr ||
        l.d_beta_alpha_bf16 == nullptr || d_hc_streams_ == nullptr) {
        return false;
    }

    cudaStream_t st = static_cast<cudaStream_t>(stream_);
    cudaEvent_t ev = static_cast<cudaEvent_t>(ev_done_);
    const u32 hc = hc_count_;
    const u32 lr = hc_lr_;
    const u32 hc_dim = hc * hs_;
    const u32 down_rows = lr + hc;
    const f32 inv_hc = 1.0f / static_cast<f32>(hc);
    const u64 s_bytes = static_cast<u64>(batch_m) * hc_dim * sizeof(f32);
    const u64 x_bytes = static_cast<u64>(batch_m) * hs_ * sizeof(f32);
    const u64 inj_bytes = static_cast<u64>(batch_m) * hc * sizeof(f32);
    const u32 cur = l.cur_slot;
    const u32 qkv_stride = conv_dim_ + val_dim_;

    std::memcpy(h_hc_streams_pinned_, host_streams_batch, static_cast<size_t>(s_bytes));

    auto launch_hc_proj = [&](const void* w, u32 tid, const f32* x, f32* y, u32 r, u32 c) -> cudaError_t {
        if (batch_m == 1u) {
            if (tid == kGgmlTypeQ8_0) return kernels::launch_vec_dot_q8_0(static_cast<const BlockQ8_0*>(w), x, y, r, c, st);
            return kernels::launch_vec_dot_bf16(static_cast<const u16*>(w), x, y, r, c, st);
        }
        if (tid == kGgmlTypeQ8_0) return kernels::launch_gemm_batch_q8_0(static_cast<const BlockQ8_0*>(w), x, y, batch_m, r, c, st);
        return kernels::launch_gemm_batch_bf16(static_cast<const u16*>(w), x, y, batch_m, r, c, st);
    };

    auto enqueue_body = [&]() -> bool {
        if (cudaMemcpyAsync(d_hc_streams_, h_hc_streams_pinned_, static_cast<size_t>(s_bytes),
                            cudaMemcpyHostToDevice, st) != cudaSuccess) {
            return false;
        }
        if (kernels::launch_hc_rmsnorm_batch(
                d_hc_streams_, l.d_hc_norm, d_hc_xn_, batch_m, hs_, hc, eps_, st) != cudaSuccess) {
            return false;
        }
        if (launch_hc_proj(l.d_hc_down, l.hc_down_type, d_hc_xn_, d_hc_down_out_, down_rows, hc_dim) != cudaSuccess) {
            return false;
        }
        if (kernels::launch_hc_silu_scale_inject_batch(
                d_hc_down_out_, d_hc_lo_, d_hc_inj_, batch_m, down_rows, lr, hc, inv_hc, true, st) != cudaSuccess) {
            return false;
        }
        if (launch_hc_proj(l.d_hc_up, l.hc_up_type, d_hc_lo_, d_hc_gate_, hc_dim, lr) != cudaSuccess) {
            return false;
        }
        // Output layer_in directly into GpuDeltaNet's d_x_ (zero CPU bounce!)
        if (kernels::launch_hc_gated_sum_batch(
                d_hc_xn_, d_hc_gate_, d_x_, batch_m, hs_, hc, inv_hc, st) != cudaSuccess) {
            return false;
        }

        cudaError_t err = cudaSuccess;
        if (batch_m == 1u) {
            err = kernels::launch_vec_dot_bf16(l.d_beta_alpha_bf16, d_x_, d_ba_, 2u * hv_, hs_, st);
            if (err == cudaSuccess) {
                err = kernels::launch_vec_dot_q8_0(
                    static_cast<const BlockQ8_0*>(l.d_qkv_gate), d_x_, d_qkv_gate_out_, qkv_stride, hs_, st);
            }
        } else {
            err = kernels::launch_gemm_batch_bf16(l.d_beta_alpha_bf16, d_x_, d_ba_, batch_m, 2u * hv_, hs_, st);
            if (err == cudaSuccess) {
                err = kernels::launch_gemm_batch_q8_0(
                    static_cast<const BlockQ8_0*>(l.d_qkv_gate), d_x_, d_qkv_gate_out_, batch_m, qkv_stride, hs_, st);
            }
        }
        if (err != cudaSuccess) return false;

        f32* c_v[4] = {nullptr, nullptr, nullptr, nullptr};
        f32* s_v[4] = {nullptr, nullptr, nullptr, nullptr};
        for (u32 t = 0; t < batch_m; ++t) {
            const u32 dst = (cur + 1u + t) & (kPoolSlots - 1u);
            c_v[t] = l.d_conv_pool[dst];
            s_v[t] = l.d_S_pool[dst];
        }
        dn_conv_silu_pool_kernel<<<(conv_dim_ + kBlockThreads - 1u) / kBlockThreads, kBlockThreads, 0, st>>>(
            d_qkv_gate_out_, qkv_stride, l.d_conv_w, l.d_conv_pool[cur],
            c_v[0], c_v[1], c_v[2], c_v[3], d_conv_out_, conv_dim_, batch_m);
        dn_qk_l2norm_kernel<<<dim3(hk_, batch_m), dk_, 0, st>>>(
            d_conv_out_, conv_dim_, key_dim_, hk_, dk_, eps_);
        dn_recurrence_pool_kernel<128, 128><<<dim3(hv_, 4u), dim3(32u, 4u), 0, st>>>(
            d_conv_out_, d_ba_, l.d_a_coeff, l.d_dt_bias, l.d_S_pool[cur],
            s_v[0], s_v[1], s_v[2], s_v[3], d_o_, conv_dim_, key_dim_, val_dim_, hk_, hv_, batch_m);
        dn_gated_rmsnorm_sigmoid_kernel<<<dim3(hv_, batch_m), dv_, 0, st>>>(
            d_o_, d_qkv_gate_out_, qkv_stride, conv_dim_, l.d_norm_w, d_ssm_in_, val_dim_, hv_, dv_, eps_);

        if (batch_m == 1u) {
            err = kernels::launch_vec_dot_q8_0(
                static_cast<const BlockQ8_0*>(l.d_ssm_out), d_ssm_in_, d_y_, hs_, val_dim_, st);
        } else {
            err = kernels::launch_gemm_batch_q8_0(
                static_cast<const BlockQ8_0*>(l.d_ssm_out), d_ssm_in_, d_y_, batch_m, hs_, val_dim_, st);
        }
        if (err != cudaSuccess) return false;

        if (cudaMemcpyAsync(h_y_pinned_, d_y_, static_cast<size_t>(x_bytes),
                            cudaMemcpyDeviceToHost, st) != cudaSuccess) {
            return false;
        }
        if (cudaMemcpyAsync(h_hc_inj_pinned_, d_hc_inj_, static_cast<size_t>(inj_bytes),
                            cudaMemcpyDeviceToHost, st) != cudaSuccess) {
            return false;
        }
        return true;
    };

    if (dn_graphs_c065_enabled()) {
        void*& g_slot = l.fused_graphs[batch_m - 1u][cur];
        if (g_slot == nullptr) {
            // Warm up ONLY lazy Q8_0 preq scratch buffers (never run enqueue_body() here!):
            // when batch_m == kPoolSlots == 4, t=3 writes (cur+4)&3 == cur, so a warmup
            // enqueue_body() followed by cudaGraphLaunch double-advances/corrupts pool state!
            if (l.hc_down_type == kGgmlTypeQ8_0) {
                (void)launch_hc_proj(l.d_hc_down, l.hc_down_type, d_hc_xn_, d_hc_down_out_, down_rows, hc_dim);
            }
            if (batch_m == 1u) {
                (void)kernels::launch_vec_dot_q8_0(
                    static_cast<const BlockQ8_0*>(l.d_qkv_gate), d_x_, d_qkv_gate_out_, qkv_stride, hs_, st);
            } else {
                (void)kernels::launch_gemm_batch_q8_0(
                    static_cast<const BlockQ8_0*>(l.d_qkv_gate), d_x_, d_qkv_gate_out_, batch_m, qkv_stride, hs_, st);
            }
            if (cudaStreamSynchronize(st) != cudaSuccess) return false;
            cudaGraph_t graph = nullptr;
            if (cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
                const bool cap_ok = enqueue_body();
                if (cudaStreamEndCapture(st, &graph) == cudaSuccess && cap_ok && graph != nullptr) {
                    cudaGraphExec_t exec = nullptr;
                    if (cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0) == cudaSuccess && exec != nullptr) {
                        g_slot = exec;
                    }
                    cudaGraphDestroy(graph);
                } else {
                    if (graph != nullptr) cudaGraphDestroy(graph);
                    (void)cudaGetLastError();
                }
            }
        }
        if (g_slot != nullptr) {
            if (cudaGraphLaunch(static_cast<cudaGraphExec_t>(g_slot), st) != cudaSuccess) {
                return false;
            }
        } else {
            if (!enqueue_body()) return false;
        }
    } else {
        if (!enqueue_body()) return false;
    }

    if (dn_kick_c065_enabled()) {
        (void)cudaStreamQuery(st);
    }
    if (cudaEventRecord(ev, st) != cudaSuccess) return false;
    for (int spin = 0; spin < 65536; ++spin) {
        const cudaError_t err = cudaEventQuery(ev);
        if (err == cudaSuccess) {
            std::memcpy(host_attn_out, h_y_pinned_, static_cast<size_t>(x_bytes));
            std::memcpy(host_inject_out, h_hc_inj_pinned_, static_cast<size_t>(inj_bytes));
            return true;
        }
        if (err != cudaErrorNotReady) return false;
        _mm_pause();
    }
    if (cudaEventSynchronize(ev) != cudaSuccess) return false;
    std::memcpy(host_attn_out, h_y_pinned_, static_cast<size_t>(x_bytes));
    std::memcpy(host_inject_out, h_hc_inj_pinned_, static_cast<size_t>(inj_bytes));
    return true;
}

bool GpuDeltaNet::ensure_prefill_scratch() {
    if (d_pf_x_ != nullptr) return true;
    const u64 x_bytes = static_cast<u64>(kMaxPrefillM) * hs_ * sizeof(f32);
    const u64 ba_bytes = static_cast<u64>(kMaxPrefillM) * 2u * hv_ * sizeof(f32);
    const u64 qg_bytes = static_cast<u64>(kMaxPrefillM) * (conv_dim_ + val_dim_) * sizeof(f32);
    const u64 co_bytes = static_cast<u64>(kMaxPrefillM) * conv_dim_ * sizeof(f32);
    const u64 v_bytes = static_cast<u64>(kMaxPrefillM) * val_dim_ * sizeof(f32);
    auto align256 = [](u64 n) -> u64 { return (n + 255ULL) & ~255ULL; };
    const u64 pf_arena_bytes =
        align256(x_bytes) + align256(ba_bytes) + align256(qg_bytes) + align256(co_bytes) + align256(v_bytes);
    bool ok = true;
    ok = ok && (cudaMalloc(&d_pf_arena_, static_cast<size_t>(pf_arena_bytes)) == cudaSuccess);
    ok = ok && (cudaMallocHost(&h_pf_x_pinned_, x_bytes) == cudaSuccess);
    ok = ok && (cudaMallocHost(&h_pf_ba_pinned_, ba_bytes) == cudaSuccess);
    ok = ok && (cudaMallocHost(&h_pf_y_pinned_, x_bytes) == cudaSuccess);
    if (!ok) {
        if (d_pf_arena_) cudaFree(d_pf_arena_);
        if (h_pf_x_pinned_) cudaFreeHost(h_pf_x_pinned_);
        if (h_pf_ba_pinned_) cudaFreeHost(h_pf_ba_pinned_);
        if (h_pf_y_pinned_) cudaFreeHost(h_pf_y_pinned_);
        d_pf_arena_ = nullptr;
        h_pf_x_pinned_ = h_pf_ba_pinned_ = h_pf_y_pinned_ = nullptr;
        return false;
    }
    u8* pf_cur = static_cast<u8*>(d_pf_arena_);
    auto take_pf = [&](u64 bytes) -> f32* {
        f32* p = reinterpret_cast<f32*>(pf_cur);
        pf_cur += align256(bytes);
        return p;
    };
    d_pf_x_ = take_pf(x_bytes);
    d_pf_ba_ = take_pf(ba_bytes);
    d_pf_qkv_gate_ = take_pf(qg_bytes);
    d_pf_conv_out_ = take_pf(co_bytes);
    d_pf_o_ = take_pf(v_bytes);
    allocated_bytes_ += pf_arena_bytes;
    return true;
}

bool GpuDeltaNet::forward_prefill_chunk(u32 dn_idx,
                                        u32 batch_m,
                                        const f32* host_x_norm,
                                        const f32* host_beta_alpha,
                                        f32* host_y_out) {
    if (!is_ready() || dn_idx >= num_layers_ || batch_m == 0u || batch_m > kMaxPrefillM ||
        host_x_norm == nullptr || host_y_out == nullptr) {
        return false;
    }
    auto& l = layers_[dn_idx];
    const bool use_gpu_ba = (host_beta_alpha == nullptr && l.d_beta_alpha_bf16 != nullptr);
    if (!use_gpu_ba && host_beta_alpha == nullptr) {
        return false;
    }
    if (!ensure_prefill_scratch()) {
        return false;
    }

    cudaStream_t st = static_cast<cudaStream_t>(stream_);
    cudaEvent_t ev = static_cast<cudaEvent_t>(ev_done_);
    const u64 x_bytes = static_cast<u64>(batch_m) * hs_ * sizeof(f32);
    const u64 ba_bytes = static_cast<u64>(batch_m) * 2u * hv_ * sizeof(f32);
    const u32 cur = l.cur_slot;
    const u32 qkv_stride = conv_dim_ + val_dim_;

    std::memcpy(h_pf_x_pinned_, host_x_norm, static_cast<size_t>(x_bytes));
    if (cudaMemcpyAsync(d_pf_x_, h_pf_x_pinned_, static_cast<size_t>(x_bytes),
                        cudaMemcpyHostToDevice, st) != cudaSuccess) {
        return false;
    }
    cudaError_t err = cudaSuccess;
    if (use_gpu_ba) {
        if (batch_m == 1u) {
            err = kernels::launch_vec_dot_bf16(l.d_beta_alpha_bf16, d_pf_x_, d_pf_ba_, 2u * hv_, hs_, st);
        } else {
            err = kernels::launch_gemm_batch_bf16(l.d_beta_alpha_bf16, d_pf_x_, d_pf_ba_, batch_m, 2u * hv_, hs_, st);
        }
        if (err != cudaSuccess) return false;
    } else {
        std::memcpy(h_pf_ba_pinned_, host_beta_alpha, static_cast<size_t>(ba_bytes));
        if (cudaMemcpyAsync(d_pf_ba_, h_pf_ba_pinned_, static_cast<size_t>(ba_bytes),
                            cudaMemcpyHostToDevice, st) != cudaSuccess) {
            return false;
        }
    }

    if (batch_m == 1u) {
        err = kernels::launch_vec_dot_q8_0(
            static_cast<const BlockQ8_0*>(l.d_qkv_gate), d_pf_x_, d_pf_qkv_gate_, qkv_stride, hs_, st);
    } else {
        err = kernels::launch_gemm_batch_q8_0(
            static_cast<const BlockQ8_0*>(l.d_qkv_gate), d_pf_x_, d_pf_qkv_gate_, batch_m, qkv_stride, hs_, st);
    }
    if (err != cudaSuccess) return false;

    dn_conv_silu_prefill_kernel<<<(conv_dim_ + kBlockThreads - 1u) / kBlockThreads, kBlockThreads, 0, st>>>(
        d_pf_qkv_gate_, qkv_stride, l.d_conv_w, l.d_conv_pool[cur], d_pf_conv_out_, conv_dim_, batch_m);

    dn_qk_l2norm_kernel<<<dim3(hk_, batch_m), dk_, 0, st>>>(
        d_pf_conv_out_, conv_dim_, key_dim_, hk_, dk_, eps_);

    dn_recurrence_prefill_kernel<128, 128><<<dim3(hv_, 4u), dim3(32u, 4u), 0, st>>>(
        d_pf_conv_out_, d_pf_ba_, l.d_a_coeff, l.d_dt_bias, l.d_S_pool[cur],
        d_pf_o_, conv_dim_, key_dim_, val_dim_, hk_, hv_, batch_m);

    // Safe in-place: each thread (h, t, j) reads and writes only its own o_idx.
    dn_gated_rmsnorm_sigmoid_kernel<<<dim3(hv_, batch_m), dv_, 0, st>>>(
        d_pf_o_, d_pf_qkv_gate_, qkv_stride, conv_dim_, l.d_norm_w, d_pf_o_, val_dim_, hv_, dv_, eps_);

    // Reuse d_pf_x_ as output buffer: beta_alpha and qkv_gate already completed on stream st.
    if (batch_m == 1u) {
        err = kernels::launch_vec_dot_q8_0(
            static_cast<const BlockQ8_0*>(l.d_ssm_out), d_pf_o_, d_pf_x_, hs_, val_dim_, st);
    } else {
        err = kernels::launch_gemm_batch_q8_0(
            static_cast<const BlockQ8_0*>(l.d_ssm_out), d_pf_o_, d_pf_x_, batch_m, hs_, val_dim_, st);
    }
    if (err != cudaSuccess) return false;

    if (cudaMemcpyAsync(h_pf_y_pinned_, d_pf_x_, static_cast<size_t>(x_bytes),
                        cudaMemcpyDeviceToHost, st) != cudaSuccess) {
        return false;
    }
    if (dn_kick_c065_enabled()) {
        (void)cudaStreamQuery(st);
    }
    if (cudaEventRecord(ev, st) != cudaSuccess || cudaEventSynchronize(ev) != cudaSuccess) {
        return false;
    }
    std::memcpy(host_y_out, h_pf_y_pinned_, static_cast<size_t>(x_bytes));
    return true;
}

bool GpuDeltaNet::forward_hc_attn_prefill_chunk(u32 dn_idx,
                                                u32 batch_m,
                                                const f32* host_streams_batch,
                                                f32* host_inject_out,
                                                f32* host_attn_out) {
    if (!is_ready() || dn_idx >= num_layers_ || batch_m == 0u || batch_m > kMaxPrefillM ||
        host_streams_batch == nullptr || host_inject_out == nullptr || host_attn_out == nullptr) {
        return false;
    }
    auto& l = layers_[dn_idx];
    if (l.d_hc_norm == nullptr || l.d_hc_down == nullptr || l.d_hc_up == nullptr ||
        l.d_beta_alpha_bf16 == nullptr) {
        return false;
    }
    const u32 hc = hc_count_;
    const u32 lr = hc_lr_;
    const u32 hc_dim = hc * hs_;
    const u32 down_rows = lr + hc;
    const u32 qkv_stride = conv_dim_ + val_dim_;
    if (hc == 0u || lr == 0u || hc_dim > qkv_stride || hc_dim > conv_dim_ ||
        static_cast<u64>(batch_m) * (down_rows + lr + hc) > static_cast<u64>(kMaxPrefillM) * val_dim_) {
        return false;
    }
    if (!ensure_prefill_scratch()) {
        return false;
    }

    const u64 max_s_bytes = static_cast<u64>(kMaxPrefillM) * hc_dim * sizeof(f32);
    const u64 max_inj_bytes = static_cast<u64>(kMaxPrefillM) * hc * sizeof(f32);
    if (h_pf_streams_pinned_ == nullptr || h_pf_streams_bytes_ < max_s_bytes) {
        if (h_pf_streams_pinned_) cudaFreeHost(h_pf_streams_pinned_);
        h_pf_streams_pinned_ = nullptr;
        h_pf_streams_bytes_ = 0u;
        if (cudaMallocHost(&h_pf_streams_pinned_, static_cast<size_t>(max_s_bytes)) != cudaSuccess) {
            return false;
        }
        h_pf_streams_bytes_ = max_s_bytes;
    }
    if (h_pf_inj_pinned_ == nullptr || h_pf_inj_bytes_ < max_inj_bytes) {
        if (h_pf_inj_pinned_) cudaFreeHost(h_pf_inj_pinned_);
        h_pf_inj_pinned_ = nullptr;
        h_pf_inj_bytes_ = 0u;
        if (cudaMallocHost(&h_pf_inj_pinned_, static_cast<size_t>(max_inj_bytes)) != cudaSuccess) {
            return false;
        }
        h_pf_inj_bytes_ = max_inj_bytes;
    }

    cudaStream_t st = static_cast<cudaStream_t>(stream_);
    cudaEvent_t ev = static_cast<cudaEvent_t>(ev_done_);
    const f32 inv_hc = 1.0f / static_cast<f32>(hc);
    const u64 s_bytes = static_cast<u64>(batch_m) * hc_dim * sizeof(f32);
    const u64 x_bytes = static_cast<u64>(batch_m) * hs_ * sizeof(f32);
    const u64 inj_bytes = static_cast<u64>(batch_m) * hc * sizeof(f32);
    const u32 cur = l.cur_slot;

    // Zero extra VRAM scratch aliasing inside prefill arena:
    //   1) H2D streams -> d_pf_qkv_gate_ (12 MiB >= 8 MiB)
    //   2) RMSNorm -> d_pf_conv_out_ (8 MiB)
    //   3) hc_down/lo/inj -> d_pf_o_ (4 MiB >= ~520 KiB)
    //   4) hc_up -> d_pf_qkv_gate_ (inputs already consumed by step 2)
    //   5) hc_gated_sum -> d_pf_x_ (2 MiB)
    //   6) D2H d_inj -> h_pf_inj_pinned_ before DeltaNet overwrites d_pf_o_
    //   7) Full DeltaNet prefill pipeline reads d_pf_x_ and writes output back to d_pf_x_
    f32* d_streams = d_pf_qkv_gate_;
    f32* d_xn = d_pf_conv_out_;
    f32* d_down = d_pf_o_;
    f32* d_lo = d_down + static_cast<u64>(batch_m) * down_rows;
    f32* d_inj = d_lo + static_cast<u64>(batch_m) * lr;
    f32* d_gate = d_pf_qkv_gate_;

    std::memcpy(h_pf_streams_pinned_, host_streams_batch, static_cast<size_t>(s_bytes));
    if (cudaMemcpyAsync(d_streams, h_pf_streams_pinned_, static_cast<size_t>(s_bytes),
                        cudaMemcpyHostToDevice, st) != cudaSuccess) {
        return false;
    }

    if (kernels::launch_hc_rmsnorm_batch(
            d_streams, l.d_hc_norm, d_xn, batch_m, hs_, hc, eps_, st) != cudaSuccess) {
        return false;
    }

    auto launch_hc_proj = [&](const void* w, u32 tid, const f32* x, f32* y, u32 r, u32 c) -> cudaError_t {
        if (batch_m == 1u) {
            if (tid == kGgmlTypeQ8_0) return kernels::launch_vec_dot_q8_0(static_cast<const BlockQ8_0*>(w), x, y, r, c, st);
            return kernels::launch_vec_dot_bf16(static_cast<const u16*>(w), x, y, r, c, st);
        }
        if (tid == kGgmlTypeQ8_0) return kernels::launch_gemm_batch_q8_0(static_cast<const BlockQ8_0*>(w), x, y, batch_m, r, c, st);
        return kernels::launch_gemm_batch_bf16(static_cast<const u16*>(w), x, y, batch_m, r, c, st);
    };

    if (launch_hc_proj(l.d_hc_down, l.hc_down_type, d_xn, d_down, down_rows, hc_dim) != cudaSuccess) return false;
    if (kernels::launch_hc_silu_scale_inject_batch(
            d_down, d_lo, d_inj, batch_m, down_rows, lr, hc, inv_hc, true, st) != cudaSuccess) {
        return false;
    }
    if (launch_hc_proj(l.d_hc_up, l.hc_up_type, d_lo, d_gate, hc_dim, lr) != cudaSuccess) return false;
    if (kernels::launch_hc_gated_sum_batch(d_xn, d_gate, d_pf_x_, batch_m, hs_, hc, inv_hc, st) != cudaSuccess) {
        return false;
    }
    if (cudaMemcpyAsync(h_pf_inj_pinned_, d_inj, static_cast<size_t>(inj_bytes),
                        cudaMemcpyDeviceToHost, st) != cudaSuccess) {
        return false;
    }

    cudaError_t err = cudaSuccess;
    if (batch_m == 1u) {
        err = kernels::launch_vec_dot_bf16(l.d_beta_alpha_bf16, d_pf_x_, d_pf_ba_, 2u * hv_, hs_, st);
        if (err == cudaSuccess) {
            err = kernels::launch_vec_dot_q8_0(
                static_cast<const BlockQ8_0*>(l.d_qkv_gate), d_pf_x_, d_pf_qkv_gate_, qkv_stride, hs_, st);
        }
    } else {
        err = kernels::launch_gemm_batch_bf16(l.d_beta_alpha_bf16, d_pf_x_, d_pf_ba_, batch_m, 2u * hv_, hs_, st);
        if (err == cudaSuccess) {
            err = kernels::launch_gemm_batch_q8_0(
                static_cast<const BlockQ8_0*>(l.d_qkv_gate), d_pf_x_, d_pf_qkv_gate_, batch_m, qkv_stride, hs_, st);
        }
    }
    if (err != cudaSuccess) return false;

    dn_conv_silu_prefill_kernel<<<(conv_dim_ + kBlockThreads - 1u) / kBlockThreads, kBlockThreads, 0, st>>>(
        d_pf_qkv_gate_, qkv_stride, l.d_conv_w, l.d_conv_pool[cur], d_pf_conv_out_, conv_dim_, batch_m);
    dn_qk_l2norm_kernel<<<dim3(hk_, batch_m), dk_, 0, st>>>(
        d_pf_conv_out_, conv_dim_, key_dim_, hk_, dk_, eps_);
    dn_recurrence_prefill_kernel<128, 128><<<dim3(hv_, 4u), dim3(32u, 4u), 0, st>>>(
        d_pf_conv_out_, d_pf_ba_, l.d_a_coeff, l.d_dt_bias, l.d_S_pool[cur],
        d_pf_o_, conv_dim_, key_dim_, val_dim_, hk_, hv_, batch_m);
    dn_gated_rmsnorm_sigmoid_kernel<<<dim3(hv_, batch_m), dv_, 0, st>>>(
        d_pf_o_, d_pf_qkv_gate_, qkv_stride, conv_dim_, l.d_norm_w, d_pf_o_, val_dim_, hv_, dv_, eps_);

    if (batch_m == 1u) {
        err = kernels::launch_vec_dot_q8_0(
            static_cast<const BlockQ8_0*>(l.d_ssm_out), d_pf_o_, d_pf_x_, hs_, val_dim_, st);
    } else {
        err = kernels::launch_gemm_batch_q8_0(
            static_cast<const BlockQ8_0*>(l.d_ssm_out), d_pf_o_, d_pf_x_, batch_m, hs_, val_dim_, st);
    }
    if (err != cudaSuccess) return false;

    if (cudaMemcpyAsync(h_pf_y_pinned_, d_pf_x_, static_cast<size_t>(x_bytes),
                        cudaMemcpyDeviceToHost, st) != cudaSuccess) {
        return false;
    }
    if (dn_kick_c065_enabled()) {
        (void)cudaStreamQuery(st);
    }
    if (cudaEventRecord(ev, st) != cudaSuccess || cudaEventSynchronize(ev) != cudaSuccess) {
        return false;
    }
    std::memcpy(host_attn_out, h_pf_y_pinned_, static_cast<size_t>(x_bytes));
    std::memcpy(host_inject_out, h_pf_inj_pinned_, static_cast<size_t>(inj_bytes));
    return true;
}

bool GpuDeltaNet::ensure_prefill_hc_ffn_scratch(u32 hc) {
    const u64 s_bytes = static_cast<u64>(kMaxPrefillM) * hc * hs_ * sizeof(f32);
    const u64 inj_bytes = static_cast<u64>(kMaxPrefillM) * hc * sizeof(f32);
    auto align256 = [](u64 n) -> u64 { return (n + 255ULL) & ~255ULL; };
    const u64 need = align256(s_bytes) + align256(inj_bytes);
    if (d_pf_streams_arena_ != nullptr && pf_streams_arena_bytes_ >= need) {
        return true;
    }
    if (d_pf_streams_arena_ != nullptr) {
        cudaFree(d_pf_streams_arena_);
        d_pf_streams_arena_ = nullptr;
        d_pf_streams_ = nullptr;
        d_pf_attn_inj_ = nullptr;
        allocated_bytes_ -= pf_streams_arena_bytes_;
        pf_streams_arena_bytes_ = 0u;
    }
    if (cudaMalloc(&d_pf_streams_arena_, static_cast<size_t>(need)) != cudaSuccess) {
        d_pf_streams_arena_ = nullptr;
        return false;
    }
    d_pf_streams_ = static_cast<f32*>(d_pf_streams_arena_);
    d_pf_attn_inj_ = reinterpret_cast<f32*>(static_cast<u8*>(d_pf_streams_arena_) + align256(s_bytes));
    pf_streams_arena_bytes_ = need;
    allocated_bytes_ += need;
    return true;
}

bool GpuDeltaNet::forward_hc_attn_ffn_prefill_chunk(u32 dn_idx,
                                                    u32 batch_m,
                                                    const f32* host_streams_in,
                                                    f32* host_streams_out,
                                                    f32* host_ffn_inject_out,
                                                    f32* host_ffn_layer_in_out) {
    if (!is_ready() || dn_idx >= num_layers_ || batch_m == 0u || batch_m > kMaxPrefillM ||
        host_streams_in == nullptr || host_streams_out == nullptr ||
        host_ffn_inject_out == nullptr || host_ffn_layer_in_out == nullptr) {
        return false;
    }
    auto& l = layers_[dn_idx];
    if (!has_hc_ffn(dn_idx) || l.d_beta_alpha_bf16 == nullptr) {
        return false;
    }
    const u32 hc = hc_count_;
    const u32 lr = hc_lr_;
    const u32 hc_dim = hc * hs_;
    const u32 down_rows = lr + hc;
    const u32 qkv_stride = conv_dim_ + val_dim_;
    if (hc == 0u || lr == 0u || hc_dim > qkv_stride || hc_dim > conv_dim_ ||
        static_cast<u64>(batch_m) * (down_rows + lr + hc) > static_cast<u64>(kMaxPrefillM) * val_dim_) {
        return false;
    }
    if (!ensure_prefill_scratch() || !ensure_prefill_hc_ffn_scratch(hc)) {
        return false;
    }

    const u64 max_s_bytes = static_cast<u64>(kMaxPrefillM) * hc_dim * sizeof(f32);
    const u64 max_inj_bytes = static_cast<u64>(kMaxPrefillM) * hc * sizeof(f32);
    if (h_pf_streams_pinned_ == nullptr || h_pf_streams_bytes_ < max_s_bytes) {
        if (h_pf_streams_pinned_) cudaFreeHost(h_pf_streams_pinned_);
        h_pf_streams_pinned_ = nullptr;
        h_pf_streams_bytes_ = 0u;
        if (cudaMallocHost(&h_pf_streams_pinned_, static_cast<size_t>(max_s_bytes)) != cudaSuccess) {
            return false;
        }
        h_pf_streams_bytes_ = max_s_bytes;
    }
    if (h_pf_inj_pinned_ == nullptr || h_pf_inj_bytes_ < max_inj_bytes) {
        if (h_pf_inj_pinned_) cudaFreeHost(h_pf_inj_pinned_);
        h_pf_inj_pinned_ = nullptr;
        h_pf_inj_bytes_ = 0u;
        if (cudaMallocHost(&h_pf_inj_pinned_, static_cast<size_t>(max_inj_bytes)) != cudaSuccess) {
            return false;
        }
        h_pf_inj_bytes_ = max_inj_bytes;
    }

    cudaStream_t st = static_cast<cudaStream_t>(stream_);
    cudaEvent_t ev = static_cast<cudaEvent_t>(ev_done_);
    const f32 inv_hc = 1.0f / static_cast<f32>(hc);
    const u64 s_bytes = static_cast<u64>(batch_m) * hc_dim * sizeof(f32);
    const u64 x_bytes = static_cast<u64>(batch_m) * hs_ * sizeof(f32);
    const u64 inj_bytes = static_cast<u64>(batch_m) * hc * sizeof(f32);
    const u32 cur = l.cur_slot;

    f32* d_xn = d_pf_conv_out_;
    f32* d_down = d_pf_o_;
    f32* d_lo = d_down + static_cast<u64>(batch_m) * down_rows;
    f32* d_inj = d_lo + static_cast<u64>(batch_m) * lr;
    f32* d_gate = d_pf_qkv_gate_;

    auto launch_hc_proj = [&](const void* w, u32 tid, const f32* x, f32* y, u32 r, u32 c) -> cudaError_t {
        if (batch_m == 1u) {
            if (tid == kGgmlTypeQ8_0) return kernels::launch_vec_dot_q8_0(static_cast<const BlockQ8_0*>(w), x, y, r, c, st);
            return kernels::launch_vec_dot_bf16(static_cast<const u16*>(w), x, y, r, c, st);
        }
        if (tid == kGgmlTypeQ8_0) return kernels::launch_gemm_batch_q8_0(static_cast<const BlockQ8_0*>(w), x, y, batch_m, r, c, st);
        return kernels::launch_gemm_batch_bf16(static_cast<const u16*>(w), x, y, batch_m, r, c, st);
    };

    std::memcpy(h_pf_streams_pinned_, host_streams_in, static_cast<size_t>(s_bytes));
    if (cudaMemcpyAsync(d_pf_streams_, h_pf_streams_pinned_, static_cast<size_t>(s_bytes),
                        cudaMemcpyHostToDevice, st) != cudaSuccess) {
        return false;
    }

    // 1) HC_attn mix -> d_pf_x_ (layer_in) + d_pf_attn_inj_
    if (kernels::launch_hc_rmsnorm_batch(
            d_pf_streams_, l.d_hc_norm, d_xn, batch_m, hs_, hc, eps_, st) != cudaSuccess) return false;
    if (launch_hc_proj(l.d_hc_down, l.hc_down_type, d_xn, d_down, down_rows, hc_dim) != cudaSuccess) return false;
    if (kernels::launch_hc_silu_scale_inject_batch(
            d_down, d_lo, d_pf_attn_inj_, batch_m, down_rows, lr, hc, inv_hc, true, st) != cudaSuccess) return false;
    if (launch_hc_proj(l.d_hc_up, l.hc_up_type, d_lo, d_gate, hc_dim, lr) != cudaSuccess) return false;
    if (kernels::launch_hc_gated_sum_batch(d_xn, d_gate, d_pf_x_, batch_m, hs_, hc, inv_hc, st) != cudaSuccess) return false;

    // 2) DeltaNet K1..K7 -> d_pf_x_ (attn_out)
    cudaError_t err = cudaSuccess;
    if (batch_m == 1u) {
        err = kernels::launch_vec_dot_bf16(l.d_beta_alpha_bf16, d_pf_x_, d_pf_ba_, 2u * hv_, hs_, st);
        if (err == cudaSuccess) {
            err = kernels::launch_vec_dot_q8_0(
                static_cast<const BlockQ8_0*>(l.d_qkv_gate), d_pf_x_, d_pf_qkv_gate_, qkv_stride, hs_, st);
        }
    } else {
        err = kernels::launch_gemm_batch_bf16(l.d_beta_alpha_bf16, d_pf_x_, d_pf_ba_, batch_m, 2u * hv_, hs_, st);
        if (err == cudaSuccess) {
            err = kernels::launch_gemm_batch_q8_0(
                static_cast<const BlockQ8_0*>(l.d_qkv_gate), d_pf_x_, d_pf_qkv_gate_, batch_m, qkv_stride, hs_, st);
        }
    }
    if (err != cudaSuccess) return false;

    dn_conv_silu_prefill_kernel<<<(conv_dim_ + kBlockThreads - 1u) / kBlockThreads, kBlockThreads, 0, st>>>(
        d_pf_qkv_gate_, qkv_stride, l.d_conv_w, l.d_conv_pool[cur], d_pf_conv_out_, conv_dim_, batch_m);
    dn_qk_l2norm_kernel<<<dim3(hk_, batch_m), dk_, 0, st>>>(
        d_pf_conv_out_, conv_dim_, key_dim_, hk_, dk_, eps_);
    dn_recurrence_prefill_kernel<128, 128><<<dim3(hv_, 4u), dim3(32u, 4u), 0, st>>>(
        d_pf_conv_out_, d_pf_ba_, l.d_a_coeff, l.d_dt_bias, l.d_S_pool[cur],
        d_pf_o_, conv_dim_, key_dim_, val_dim_, hk_, hv_, batch_m);
    dn_gated_rmsnorm_sigmoid_kernel<<<dim3(hv_, batch_m), dv_, 0, st>>>(
        d_pf_o_, d_pf_qkv_gate_, qkv_stride, conv_dim_, l.d_norm_w, d_pf_o_, val_dim_, hv_, dv_, eps_);

    if (batch_m == 1u) {
        err = kernels::launch_vec_dot_q8_0(
            static_cast<const BlockQ8_0*>(l.d_ssm_out), d_pf_o_, d_pf_x_, hs_, val_dim_, st);
    } else {
        err = kernels::launch_gemm_batch_q8_0(
            static_cast<const BlockQ8_0*>(l.d_ssm_out), d_pf_o_, d_pf_x_, batch_m, hs_, val_dim_, st);
    }
    if (err != cudaSuccess) return false;

    // 3) Residual combine on GPU: d_pf_streams_ += 2*sigmoid(d_pf_attn_inj_/hc) * d_pf_x_
    if (kernels::launch_hc_combine_batch(
            d_pf_x_, d_pf_attn_inj_, d_pf_streams_, batch_m, hs_, hc, inv_hc, st) != cudaSuccess) return false;

    // 4) HC_ffn mix -> d_pf_x_ (ffn layer_in) + d_inj (ffn inject)
    if (kernels::launch_hc_rmsnorm_batch(
            d_pf_streams_, l.d_hc_ffn_norm, d_xn, batch_m, hs_, hc, eps_, st) != cudaSuccess) return false;
    if (launch_hc_proj(l.d_hc_ffn_down, l.hc_ffn_down_type, d_xn, d_down, down_rows, hc_dim) != cudaSuccess) return false;
    if (kernels::launch_hc_silu_scale_inject_batch(
            d_down, d_lo, d_inj, batch_m, down_rows, lr, hc, inv_hc, true, st) != cudaSuccess) return false;
    if (launch_hc_proj(l.d_hc_ffn_up, l.hc_ffn_up_type, d_lo, d_gate, hc_dim, lr) != cudaSuccess) return false;
    if (kernels::launch_hc_gated_sum_batch(d_xn, d_gate, d_pf_x_, batch_m, hs_, hc, inv_hc, st) != cudaSuccess) return false;

    // 5) Single-sync D2H of updated streams, ffn layer_in, and ffn inject weights
    if (cudaMemcpyAsync(h_pf_streams_pinned_, d_pf_streams_, static_cast<size_t>(s_bytes),
                        cudaMemcpyDeviceToHost, st) != cudaSuccess) return false;
    if (cudaMemcpyAsync(h_pf_y_pinned_, d_pf_x_, static_cast<size_t>(x_bytes),
                        cudaMemcpyDeviceToHost, st) != cudaSuccess) return false;
    if (cudaMemcpyAsync(h_pf_inj_pinned_, d_inj, static_cast<size_t>(inj_bytes),
                        cudaMemcpyDeviceToHost, st) != cudaSuccess) return false;
    if (dn_kick_c065_enabled()) {
        (void)cudaStreamQuery(st);
    }
    if (cudaEventRecord(ev, st) != cudaSuccess || cudaEventSynchronize(ev) != cudaSuccess) {
        return false;
    }
    std::memcpy(host_streams_out, h_pf_streams_pinned_, static_cast<size_t>(s_bytes));
    std::memcpy(host_ffn_layer_in_out, h_pf_y_pinned_, static_cast<size_t>(x_bytes));
    std::memcpy(host_ffn_inject_out, h_pf_inj_pinned_, static_cast<size_t>(inj_bytes));
    return true;
}

void GpuDeltaNet::commit(u32 accepted_drafts) {
    for (auto& l : layers_) {
        l.cur_slot = (l.cur_slot + 1u + accepted_drafts) & (kPoolSlots - 1u);
    }
}

} // namespace wininfer::cuda

#endif // WININFER_ENABLE_CUDA
