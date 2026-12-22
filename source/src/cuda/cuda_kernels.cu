// Owner: Agent F (CUDA and Hybrid Scheduling)
// High-Speed SM 7.5+ CUDA Kernels for WinInfer (GTX 1650 GDDR6)

#include "wininfer/cuda/cuda_backend.hpp"

#ifdef WININFER_ENABLE_CUDA

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <math.h>

namespace wininfer::cuda::kernels {

namespace {

constexpr int kWarpSize = 32;
constexpr int kBlockThreads = 256;
constexpr int kWarpsPerBlock = kBlockThreads / kWarpSize;
constexpr int kFastWarpsPerBlock = 4;
constexpr int kFastBlockThreads = kFastWarpsPerBlock * kWarpSize;
constexpr u32 kSharedXMax = 4096;
constexpr u32 kMultiWarpRowThreshold = 512;

inline bool use_fast_gpu_kernels_c059() noexcept {
    static const bool fast = []() {
        const char* v = std::getenv("WININFER_GPU_KERNELS_C059");
        return v != nullptr && std::strcmp(v, "fast") == 0;
    }();
    return fast;
}

inline bool use_preq_gpu_kernels_c060() noexcept {
    static const bool preq = []() {
        const char* v = std::getenv("WININFER_GPU_KERNELS_C060");
        return v != nullptr && std::strcmp(v, "preq") == 0;
    }();
    return preq;
}

// Lazily allocated tiny global scratch for pre-quantized Q8_0 activations (M<=4, cols<=4096)
inline bool ensure_preq_buffers(int32_t** out_q, f32** out_d) noexcept {
    static int32_t* d_q = nullptr;
    static f32* d_d = nullptr;
    if (d_q == nullptr || d_d == nullptr) {
        if (d_q == nullptr) {
            if (cudaMalloc(&d_q, static_cast<size_t>(4u * (kSharedXMax / 4u)) * sizeof(int32_t)) != cudaSuccess) {
                d_q = nullptr;
                return false;
            }
        }
        if (d_d == nullptr) {
            if (cudaMalloc(&d_d, static_cast<size_t>(4u * (kSharedXMax / kQ8_0BlockSize)) * sizeof(f32)) != cudaSuccess) {
                d_d = nullptr;
                return false;
            }
        }
    }
    *out_q = d_q;
    *out_d = d_d;
    return true;
}

__device__ __forceinline__ f32 warp_reduce_sum(f32 val) {
    for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xFFFFFFFFu, val, offset);
    }
    return val;
}

__device__ __forceinline__ f32 block_reduce_sum(f32 val, f32* shared_warp_sums) {
    const u32 tid = threadIdx.x;
    const u32 warp_id = tid / kWarpSize;
    const u32 lane_id = tid % kWarpSize;

    val = warp_reduce_sum(val);
    if (lane_id == 0) {
        shared_warp_sums[warp_id] = val;
    }
    __syncthreads();

    if (warp_id == 0) {
        f32 block_sum = (lane_id < kWarpsPerBlock) ? shared_warp_sums[lane_id] : 0.0f;
        block_sum = warp_reduce_sum(block_sum);
        if (lane_id == 0) {
            shared_warp_sums[0] = block_sum;
        }
    }
    __syncthreads();
    return shared_warp_sums[0];
}

__device__ __forceinline__ f32 fp16_bits_to_f32(u16 bits) {
    __half h;
    *reinterpret_cast<u16*>(&h) = bits;
    return __half2float(h);
}

__device__ __forceinline__ f32 bf16_bits_to_f32(u16 bits) {
    return __uint_as_float(static_cast<u32>(bits) << 16);
}

__device__ __forceinline__ void get_scale_min_k4(int j, const u8* q, u8& sc, u8& m) {
    if (j < 4) {
        sc = q[j] & 63u;
        m = q[j + 4] & 63u;
    } else {
        sc = static_cast<u8>((q[j + 4] & 0x0Fu) | ((q[j - 4] >> 6) << 4));
        m = static_cast<u8>((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

__device__ __forceinline__ void load_shared_x(const f32* __restrict__ x,
                                              f32* __restrict__ sx,
                                              u32 cols) {
    for (u32 c = threadIdx.x; c < cols; c += blockDim.x) {
        sx[c] = __ldg(&x[c]);
    }
    __syncthreads();
}

// Cooperatively quantize x[0..cols-1] into per-32-element Q8_0 in shared memory for SM 7.5 __dp4a.
__device__ __forceinline__ void quantize_shared_x_q8(const f32* __restrict__ x,
                                                     int32_t* __restrict__ sx_q,
                                                     f32* __restrict__ sx_d,
                                                     u32 cols) {
    const u32 warp_id = threadIdx.x / kWarpSize;
    const u32 lane_id = threadIdx.x % kWarpSize;
    const u32 num_blocks = cols / kQ8_0BlockSize;

    for (u32 b = warp_id; b < num_blocks; b += kWarpsPerBlock) {
        const f32 xv = __ldg(&x[b * kQ8_0BlockSize + lane_id]);
        f32 amax = fabsf(xv);
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, offset));
        }

        const f32 d_x = amax * (1.0f / 127.0f);
        const f32 id_x = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        const i32 qi = __float2int_rn(xv * id_x);
        const u32 q_u8 = static_cast<u32>(static_cast<u8>(static_cast<i8>(qi)));

        const u32 group = lane_id >> 2;
        const u32 sub = lane_id & 3u;
        const u32 base_lane = group << 2;
        const u32 b0 = __shfl_sync(0xFFFFFFFFu, q_u8, static_cast<int>(base_lane + 0));
        const u32 b1 = __shfl_sync(0xFFFFFFFFu, q_u8, static_cast<int>(base_lane + 1));
        const u32 b2 = __shfl_sync(0xFFFFFFFFu, q_u8, static_cast<int>(base_lane + 2));
        const u32 b3 = __shfl_sync(0xFFFFFFFFu, q_u8, static_cast<int>(base_lane + 3));

        if (sub == 0u) {
            sx_q[b * 8 + group] =
                static_cast<int32_t>(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
        }
        if (lane_id == 0u) {
            sx_d[b] = d_x;
        }
    }
    __syncthreads();
}

__device__ __forceinline__ int32_t load_i8x4_aligned2(const i8* ptr) {
    const u16* p16 = reinterpret_cast<const u16*>(ptr);
    const u32 lo16 = static_cast<u32>(__ldg(&p16[0]));
    const u32 hi16 = static_cast<u32>(__ldg(&p16[1]));
    return static_cast<int32_t>(lo16 | (hi16 << 16));
}

// ---------------------------------------------------------------------------
// F32 GEMV
// ---------------------------------------------------------------------------
__global__ void kernel_gemv_f32_warp(const f32* __restrict__ weight,
                                     const f32* __restrict__ x,
                                     f32* __restrict__ y,
                                     u32 rows,
                                     u32 cols) {
    __shared__ f32 sx[kSharedXMax];
    const bool use_shared_x = (cols <= kSharedXMax);
    if (use_shared_x) {
        load_shared_x(x, sx, cols);
    }

    const u32 warp_id = threadIdx.x / kWarpSize;
    const u32 lane_id = threadIdx.x % kWarpSize;
    const u32 row = blockIdx.x * kWarpsPerBlock + warp_id;
    if (row >= rows) {
        return;
    }

    const f32* w_row = weight + static_cast<u64>(row) * cols;
    const f32* x_ptr = use_shared_x ? sx : x;
    f32 sum = 0.0f;

    if ((cols & 3u) == 0u &&
        (reinterpret_cast<std::uintptr_t>(w_row) & 15u) == 0u &&
        (reinterpret_cast<std::uintptr_t>(x_ptr) & 15u) == 0u) {
        const u32 cols4 = cols >> 2;
        const float4* w4 = reinterpret_cast<const float4*>(w_row);
        const float4* x4 = reinterpret_cast<const float4*>(x_ptr);
        for (u32 c = lane_id; c < cols4; c += kWarpSize) {
            const float4 wv = __ldg(&w4[c]);
            const float4 xv = x4[c];
            sum += wv.x * xv.x + wv.y * xv.y + wv.z * xv.z + wv.w * xv.w;
        }
    } else {
        for (u32 c = lane_id; c < cols; c += kWarpSize) {
            sum += __ldg(&w_row[c]) * x_ptr[c];
        }
    }

    sum = warp_reduce_sum(sum);
    if (lane_id == 0) {
        y[row] = sum;
    }
}

__global__ void kernel_gemv_f32_block(const f32* __restrict__ weight,
                                      const f32* __restrict__ x,
                                      f32* __restrict__ y,
                                      u32 rows,
                                      u32 cols) {
    __shared__ f32 shared_warp_sums[kWarpsPerBlock];
    const u32 row = blockIdx.x;
    if (row >= rows) {
        return;
    }

    const f32* w_row = weight + static_cast<u64>(row) * cols;
    f32 sum = 0.0f;

    if ((cols & 3u) == 0u &&
        (reinterpret_cast<std::uintptr_t>(w_row) & 15u) == 0u &&
        (reinterpret_cast<std::uintptr_t>(x) & 15u) == 0u) {
        const u32 cols4 = cols >> 2;
        const float4* w4 = reinterpret_cast<const float4*>(w_row);
        const float4* x4 = reinterpret_cast<const float4*>(x);
        for (u32 c = threadIdx.x; c < cols4; c += blockDim.x) {
            const float4 wv = __ldg(&w4[c]);
            const float4 xv = __ldg(&x4[c]);
            sum += wv.x * xv.x + wv.y * xv.y + wv.z * xv.z + wv.w * xv.w;
        }
    } else {
        for (u32 c = threadIdx.x; c < cols; c += blockDim.x) {
            sum += __ldg(&w_row[c]) * __ldg(&x[c]);
        }
    }

    const f32 total = block_reduce_sum(sum, shared_warp_sums);
    if (threadIdx.x == 0) {
        y[row] = total;
    }
}

// ---------------------------------------------------------------------------
// F16 GEMV (GGML type_id = 1)
// ---------------------------------------------------------------------------
__global__ void kernel_vec_dot_f16_warp(const u16* __restrict__ weight,
                                        const f32* __restrict__ x,
                                        f32* __restrict__ y,
                                        u32 rows,
                                        u32 cols) {
    __shared__ f32 sx[kSharedXMax];
    const bool use_shared_x = (cols <= kSharedXMax);
    if (use_shared_x) {
        load_shared_x(x, sx, cols);
    }

    const u32 warp_id = threadIdx.x / kWarpSize;
    const u32 lane_id = threadIdx.x % kWarpSize;
    const u32 row = blockIdx.x * kWarpsPerBlock + warp_id;
    if (row >= rows) {
        return;
    }

    const u16* w_row = weight + static_cast<u64>(row) * cols;
    const f32* x_ptr = use_shared_x ? sx : x;
    f32 sum = 0.0f;

    if ((cols & 1u) == 0u && (reinterpret_cast<std::uintptr_t>(w_row) & 3u) == 0u) {
        const u32 cols2 = cols >> 1;
        const __half2* w2 = reinterpret_cast<const __half2*>(w_row);
        for (u32 c = lane_id; c < cols2; c += kWarpSize) {
            const __half2 hw = __ldg(&w2[c]);
            const float2 fw = __half22float2(hw);
            const u32 c2 = c << 1;
            sum += fw.x * x_ptr[c2] + fw.y * x_ptr[c2 + 1];
        }
    } else {
        for (u32 c = lane_id; c < cols; c += kWarpSize) {
            sum += fp16_bits_to_f32(__ldg(&w_row[c])) * x_ptr[c];
        }
    }

    sum = warp_reduce_sum(sum);
    if (lane_id == 0) {
        y[row] = sum;
    }
}

__global__ void kernel_vec_dot_f16_block(const u16* __restrict__ weight,
                                         const f32* __restrict__ x,
                                         f32* __restrict__ y,
                                         u32 rows,
                                         u32 cols) {
    __shared__ f32 shared_warp_sums[kWarpsPerBlock];
    const u32 row = blockIdx.x;
    if (row >= rows) {
        return;
    }

    const u16* w_row = weight + static_cast<u64>(row) * cols;
    f32 sum = 0.0f;

    if ((cols & 1u) == 0u && (reinterpret_cast<std::uintptr_t>(w_row) & 3u) == 0u) {
        const u32 cols2 = cols >> 1;
        const __half2* w2 = reinterpret_cast<const __half2*>(w_row);
        for (u32 c = threadIdx.x; c < cols2; c += blockDim.x) {
            const __half2 hw = __ldg(&w2[c]);
            const float2 fw = __half22float2(hw);
            const u32 c2 = c << 1;
            sum += fw.x * __ldg(&x[c2]) + fw.y * __ldg(&x[c2 + 1]);
        }
    } else {
        for (u32 c = threadIdx.x; c < cols; c += blockDim.x) {
            sum += fp16_bits_to_f32(__ldg(&w_row[c])) * __ldg(&x[c]);
        }
    }

    const f32 total = block_reduce_sum(sum, shared_warp_sums);
    if (threadIdx.x == 0) {
        y[row] = total;
    }
}

// ---------------------------------------------------------------------------
// BF16 GEMV (GGML type_id = 30)
// ---------------------------------------------------------------------------
__global__ void kernel_vec_dot_bf16_warp(const u16* __restrict__ weight,
                                         const f32* __restrict__ x,
                                         f32* __restrict__ y,
                                         u32 rows,
                                         u32 cols) {
    __shared__ f32 sx[kSharedXMax];
    const bool use_shared_x = (cols <= kSharedXMax);
    if (use_shared_x) {
        load_shared_x(x, sx, cols);
    }

    const u32 warp_id = threadIdx.x / kWarpSize;
    const u32 lane_id = threadIdx.x % kWarpSize;
    const u32 row = blockIdx.x * kWarpsPerBlock + warp_id;
    if (row >= rows) {
        return;
    }

    const u16* w_row = weight + static_cast<u64>(row) * cols;
    const f32* x_ptr = use_shared_x ? sx : x;
    f32 sum = 0.0f;

    if ((cols & 3u) == 0u && (reinterpret_cast<std::uintptr_t>(w_row) & 7u) == 0u) {
        const u32 cols4 = cols >> 2;
        const uint2* w4 = reinterpret_cast<const uint2*>(w_row);
        for (u32 c = lane_id; c < cols4; c += kWarpSize) {
            const uint2 packed = __ldg(&w4[c]);
            const f32 w0 = __uint_as_float((packed.x & 0xFFFFu) << 16);
            const f32 w1 = __uint_as_float(packed.x & 0xFFFF0000u);
            const f32 w2 = __uint_as_float((packed.y & 0xFFFFu) << 16);
            const f32 w3 = __uint_as_float(packed.y & 0xFFFF0000u);
            const u32 c4 = c << 2;
            sum += w0 * x_ptr[c4] + w1 * x_ptr[c4 + 1] +
                   w2 * x_ptr[c4 + 2] + w3 * x_ptr[c4 + 3];
        }
    } else if ((cols & 1u) == 0u && (reinterpret_cast<std::uintptr_t>(w_row) & 3u) == 0u) {
        const u32 cols2 = cols >> 1;
        const u32* w2 = reinterpret_cast<const u32*>(w_row);
        for (u32 c = lane_id; c < cols2; c += kWarpSize) {
            const u32 packed = __ldg(&w2[c]);
            const f32 w0 = __uint_as_float((packed & 0xFFFFu) << 16);
            const f32 w1 = __uint_as_float(packed & 0xFFFF0000u);
            const u32 c2 = c << 1;
            sum += w0 * x_ptr[c2] + w1 * x_ptr[c2 + 1];
        }
    } else {
        for (u32 c = lane_id; c < cols; c += kWarpSize) {
            sum += bf16_bits_to_f32(__ldg(&w_row[c])) * x_ptr[c];
        }
    }

    sum = warp_reduce_sum(sum);
    if (lane_id == 0) {
        y[row] = sum;
    }
}

__global__ void kernel_vec_dot_bf16_block(const u16* __restrict__ weight,
                                          const f32* __restrict__ x,
                                          f32* __restrict__ y,
                                          u32 rows,
                                          u32 cols) {
    __shared__ f32 shared_warp_sums[kWarpsPerBlock];
    const u32 row = blockIdx.x;
    if (row >= rows) {
        return;
    }

    const u16* w_row = weight + static_cast<u64>(row) * cols;
    f32 sum = 0.0f;

    if ((cols & 3u) == 0u && (reinterpret_cast<std::uintptr_t>(w_row) & 7u) == 0u) {
        const u32 cols4 = cols >> 2;
        const uint2* w4 = reinterpret_cast<const uint2*>(w_row);
        for (u32 c = threadIdx.x; c < cols4; c += blockDim.x) {
            const uint2 packed = __ldg(&w4[c]);
            const f32 w0 = __uint_as_float((packed.x & 0xFFFFu) << 16);
            const f32 w1 = __uint_as_float(packed.x & 0xFFFF0000u);
            const f32 w2 = __uint_as_float((packed.y & 0xFFFFu) << 16);
            const f32 w3 = __uint_as_float(packed.y & 0xFFFF0000u);
            const u32 c4 = c << 2;
            sum += w0 * __ldg(&x[c4]) + w1 * __ldg(&x[c4 + 1]) +
                   w2 * __ldg(&x[c4 + 2]) + w3 * __ldg(&x[c4 + 3]);
        }
    } else if ((cols & 1u) == 0u && (reinterpret_cast<std::uintptr_t>(w_row) & 3u) == 0u) {
        const u32 cols2 = cols >> 1;
        const u32* w2 = reinterpret_cast<const u32*>(w_row);
        for (u32 c = threadIdx.x; c < cols2; c += blockDim.x) {
            const u32 packed = __ldg(&w2[c]);
            const f32 w0 = __uint_as_float((packed & 0xFFFFu) << 16);
            const f32 w1 = __uint_as_float(packed & 0xFFFF0000u);
            const u32 c2 = c << 1;
            sum += w0 * __ldg(&x[c2]) + w1 * __ldg(&x[c2 + 1]);
        }
    } else {
        for (u32 c = threadIdx.x; c < cols; c += blockDim.x) {
            sum += bf16_bits_to_f32(__ldg(&w_row[c])) * __ldg(&x[c]);
        }
    }

    const f32 total = block_reduce_sum(sum, shared_warp_sums);
    if (threadIdx.x == 0) {
        y[row] = total;
    }
}

// ---------------------------------------------------------------------------
// Q4_0 GEMV (GGML type_id = 2, 18 bytes/block -> 2-byte aligned)
// Elements 0..15 = (qs[j] & 0x0F) - 8, elements 16..31 = (qs[j] >> 4) - 8
// ---------------------------------------------------------------------------
__global__ void kernel_vec_dot_q4_0_warp(const BlockQ4_0* __restrict__ weight,
                                         const f32* __restrict__ x,
                                         f32* __restrict__ y,
                                         u32 rows,
                                         u32 cols) {
    __shared__ f32 sx[kSharedXMax];
    const bool use_shared_x = (cols <= kSharedXMax);
    if (use_shared_x) {
        load_shared_x(x, sx, cols);
    }

    const u32 warp_id = threadIdx.x / kWarpSize;
    const u32 lane_id = threadIdx.x % kWarpSize;
    const u32 row = blockIdx.x * kWarpsPerBlock + warp_id;
    if (row >= rows) {
        return;
    }

    const u32 num_blocks = cols / kQ4_0BlockSize;
    const BlockQ4_0* row_blocks = weight + static_cast<u64>(row) * num_blocks;
    const f32* x_ptr = use_shared_x ? sx : x;

    // 16 threads per BlockQ4_0 -> 2 blocks per warp iteration
    const u32 blk_in_warp = lane_id >> 4;
    const u32 j = lane_id & 15u;

    f32 sum = 0.0f;
#pragma unroll 4
    for (u32 b = blk_in_warp; b < num_blocks; b += 2u) {
        const BlockQ4_0* blk = row_blocks + b;
        const f32 d = fp16_bits_to_f32(__ldg(&blk->d));
        const u8 q_byte = __ldg(&blk->qs[j]);
        const f32 q0 = static_cast<f32>(static_cast<i32>(q_byte & 0x0Fu) - 8);
        const f32 q1 = static_cast<f32>(static_cast<i32>((q_byte >> 4) & 0x0Fu) - 8);
        const u32 x_base = b * kQ4_0BlockSize + j;
        sum += d * (q0 * x_ptr[x_base] + q1 * x_ptr[x_base + 16u]);
    }

    sum = warp_reduce_sum(sum);
    if (lane_id == 0) {
        y[row] = sum;
    }
}

__global__ void kernel_vec_dot_q4_0_block(const BlockQ4_0* __restrict__ weight,
                                          const f32* __restrict__ x,
                                          f32* __restrict__ y,
                                          u32 rows,
                                          u32 cols) {
    __shared__ f32 shared_warp_sums[kWarpsPerBlock];
    const u32 row = blockIdx.x;
    if (row >= rows) {
        return;
    }

    const u32 warp_id = threadIdx.x / kWarpSize;
    const u32 lane_id = threadIdx.x % kWarpSize;
    const u32 num_blocks = cols / kQ4_0BlockSize;
    const BlockQ4_0* row_blocks = weight + static_cast<u64>(row) * num_blocks;

    const u32 blk_in_warp = lane_id >> 4;
    const u32 j = lane_id & 15u;
    const u32 start_b = warp_id * 2u + blk_in_warp;
    const u32 stride_b = kWarpsPerBlock * 2u;

    f32 sum = 0.0f;
    for (u32 b = start_b; b < num_blocks; b += stride_b) {
        const BlockQ4_0* blk = row_blocks + b;
        const f32 d = fp16_bits_to_f32(__ldg(&blk->d));
        const u8 q_byte = __ldg(&blk->qs[j]);
        const f32 q0 = static_cast<f32>(static_cast<i32>(q_byte & 0x0Fu) - 8);
        const f32 q1 = static_cast<f32>(static_cast<i32>((q_byte >> 4) & 0x0Fu) - 8);
        const u32 x_base = b * kQ4_0BlockSize + j;
        sum += d * (q0 * __ldg(&x[x_base]) + q1 * __ldg(&x[x_base + 16u]));
    }

    const f32 total = block_reduce_sum(sum, shared_warp_sums);
    if (threadIdx.x == 0) {
        y[row] = total;
    }
}

// ---------------------------------------------------------------------------
// Batched Multi-Token GEMM (M = 2..8): loads each weight row ONCE per warp
// X is [batch_m, cols] row-major, Y is [batch_m, rows] row-major
// ---------------------------------------------------------------------------
// Campaign 060 Part 2a: Quantize X[batch_m, cols] FP32 -> Q8_0 ONCE per call (1 block, 256 threads).
__global__ void kernel_quantize_x_q8_0_preq(const f32* __restrict__ X,
                                            int32_t* __restrict__ q_out,
                                            f32* __restrict__ d_out,
                                            u32 batch_m,
                                            u32 cols) {
    const u32 warp_id = threadIdx.x / kWarpSize;
    const u32 lane_id = threadIdx.x % kWarpSize;
    const u32 num_blocks = cols / kQ8_0BlockSize;
    const u32 q_stride = num_blocks * 8u;

    for (u32 m = 0; m < batch_m; ++m) {
        const f32* xm = X + static_cast<u64>(m) * cols;
        int32_t* qm = q_out + static_cast<u64>(m) * q_stride;
        f32* dm = d_out + static_cast<u64>(m) * num_blocks;
        for (u32 b = warp_id; b < num_blocks; b += kWarpsPerBlock) {
            const f32 xv = __ldg(&xm[b * kQ8_0BlockSize + lane_id]);
            f32 amax = fabsf(xv);
#pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, offset));
            }
            const f32 d_x = amax * (1.0f / 127.0f);
            const f32 id_x = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            const i32 qi = __float2int_rn(xv * id_x);
            const u32 q_u8 = static_cast<u32>(static_cast<u8>(static_cast<i8>(qi)));
            const u32 group = lane_id >> 2;
            const u32 sub = lane_id & 3u;
            const u32 base_lane = group << 2;
            const u32 b0 = __shfl_sync(0xFFFFFFFFu, q_u8, static_cast<int>(base_lane + 0));
            const u32 b1 = __shfl_sync(0xFFFFFFFFu, q_u8, static_cast<int>(base_lane + 1));
            const u32 b2 = __shfl_sync(0xFFFFFFFFu, q_u8, static_cast<int>(base_lane + 2));
            const u32 b3 = __shfl_sync(0xFFFFFFFFu, q_u8, static_cast<int>(base_lane + 3));
            if (sub == 0u) {
                qm[b * 8u + group] = static_cast<int32_t>(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
            }
            if (lane_id == 0u) {
                dm[b] = d_x;
            }
        }
    }
}

// Campaign 060 Part 2c: Pre-quantized Q8_0 dp4a GEMM (8 warps/block, ZERO __syncthreads, __ldg)
template <u32 kBatchM>
__global__ void kernel_gemm_batch_q8_0_dp4a_preq(const BlockQ8_0* __restrict__ weight,
                                                 const int32_t* __restrict__ x_q,
                                                 const f32* __restrict__ x_d,
                                                 f32* __restrict__ Y,
                                                 u32 rows,
                                                 u32 cols) {
    const u32 warp_id = threadIdx.x / kWarpSize;
    const u32 lane_id = threadIdx.x % kWarpSize;
    const u32 row = blockIdx.x * kWarpsPerBlock + warp_id;
    if (row >= rows) {
        return;
    }

    const u32 num_blocks = cols / kQ8_0BlockSize;
    const u32 q_stride = num_blocks * 8u;
    const BlockQ8_0* row_blocks = weight + static_cast<u64>(row) * num_blocks;

    const u32 blk_in_warp = lane_id >> 3;
    const u32 t_in_blk = lane_id & 7u;
    const u32 q_off = t_in_blk << 2;

    f32 acc[kBatchM];
#pragma unroll
    for (u32 m = 0; m < kBatchM; ++m) {
        acc[m] = 0.0f;
    }

#pragma unroll 4
    for (u32 b = blk_in_warp; b < num_blocks; b += 4u) {
        const BlockQ8_0* blk = row_blocks + b;
        const f32 d_w = fp16_bits_to_f32(__ldg(&blk->d));
        const u16* p16 = reinterpret_cast<const u16*>(blk->qs + q_off);
        const int32_t w_i32 = static_cast<int32_t>(
            static_cast<u32>(__ldg(&p16[0])) | (static_cast<u32>(__ldg(&p16[1])) << 16));
        const u32 x_idx = b * 8u + t_in_blk;

#pragma unroll
        for (u32 m = 0; m < kBatchM; ++m) {
            const int32_t xq_v = __ldg(&x_q[m * q_stride + x_idx]);
            const f32 xd_v = __ldg(&x_d[m * num_blocks + b]);
            const int32_t dot = __dp4a(w_i32, xq_v, 0);
            acc[m] += (d_w * xd_v) * static_cast<f32>(dot);
        }
    }

#pragma unroll
    for (u32 m = 0; m < kBatchM; ++m) {
        const f32 val = warp_reduce_sum(acc[m]);
        if (lane_id == 0u) {
            Y[static_cast<u64>(m) * rows + row] = val;
        }
    }
}

// Campaign 060 Part 2c: Pre-quantized Q4_0 dp4a GEMV for MTP output.weight (8 warps/block, ZERO __syncthreads, __ldg)
__global__ void kernel_vec_dot_q4_0_dp4a_preq(const BlockQ4_0* __restrict__ weight,
                                              const int32_t* __restrict__ x_q,
                                              const f32* __restrict__ x_d,
                                              f32* __restrict__ y,
                                              u32 rows,
                                              u32 cols) {
    const u32 warp_id = threadIdx.x / kWarpSize;
    const u32 lane_id = threadIdx.x % kWarpSize;
    const u32 row = blockIdx.x * kWarpsPerBlock + warp_id;
    if (row >= rows) {
        return;
    }

    const u32 num_blocks = cols / kQ4_0BlockSize;
    const BlockQ4_0* row_blocks = weight + static_cast<u64>(row) * num_blocks;
    const u32 blk_in_warp = lane_id >> 2;
    const u32 sub = lane_id & 3u;
    const u32 q_off = sub << 2;

    f32 acc = 0.0f;
#pragma unroll 4
    for (u32 b = blk_in_warp; b < num_blocks; b += 8u) {
        const BlockQ4_0* blk = row_blocks + b;
        const f32 d_w = fp16_bits_to_f32(__ldg(&blk->d));
        const u16* p16 = reinterpret_cast<const u16*>(blk->qs + q_off);
        const u32 q_packed = static_cast<u32>(__ldg(&p16[0])) | (static_cast<u32>(__ldg(&p16[1])) << 16);
        const i32 lo_s = __vsub4(static_cast<i32>(q_packed & 0x0F0F0F0Fu), 0x08080808);
        const i32 hi_s = __vsub4(static_cast<i32>((q_packed >> 4) & 0x0F0F0F0Fu), 0x08080808);
        const i32 dot0 = __dp4a(lo_s, __ldg(&x_q[b * 8u + sub]), 0);
        const i32 dot1 = __dp4a(hi_s, __ldg(&x_q[b * 8u + sub + 4u]), 0);
        acc += (d_w * __ldg(&x_d[b])) * static_cast<f32>(dot0 + dot1);
    }

    acc = warp_reduce_sum(acc);
    if (lane_id == 0u) {
        y[row] = acc;
    }
}

// Campaign 059 Part 3a: Fast SM 7.5 __dp4a Q4_0 GEMV for MTP output.weight (M=1).
// 4 warps/block, streaming __ldcs loads on weight blocks, Q8_0 activations in shared memory.
__global__ void kernel_vec_dot_q4_0_dp4a_fast(const BlockQ4_0* __restrict__ weight,
                                              const f32* __restrict__ x,
                                              f32* __restrict__ y,
                                              u32 rows,
                                              u32 cols) {
    __shared__ int32_t sx_q[kSharedXMax / 4];
    __shared__ f32 sx_d[kSharedXMax / kQ4_0BlockSize];

    const u32 warp_id = threadIdx.x / kWarpSize;
    const u32 lane_id = threadIdx.x % kWarpSize;
    const u32 num_blocks = cols / kQ4_0BlockSize;

    // Cooperative Q8_0 quantization of x using 4 warps
    for (u32 b = warp_id; b < num_blocks; b += kFastWarpsPerBlock) {
        const f32 xv = __ldg(&x[b * kQ4_0BlockSize + lane_id]);
        f32 amax = fabsf(xv);
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, offset));
        }
        const f32 d_x = amax * (1.0f / 127.0f);
        const f32 id_x = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        const i32 qi = __float2int_rn(xv * id_x);
        const u32 q_u8 = static_cast<u32>(static_cast<u8>(static_cast<i8>(qi)));
        const u32 group = lane_id >> 2;
        const u32 sub = lane_id & 3u;
        const u32 base_lane = group << 2;
        const u32 b0 = __shfl_sync(0xFFFFFFFFu, q_u8, static_cast<int>(base_lane + 0));
        const u32 b1 = __shfl_sync(0xFFFFFFFFu, q_u8, static_cast<int>(base_lane + 1));
        const u32 b2 = __shfl_sync(0xFFFFFFFFu, q_u8, static_cast<int>(base_lane + 2));
        const u32 b3 = __shfl_sync(0xFFFFFFFFu, q_u8, static_cast<int>(base_lane + 3));
        if (sub == 0u) {
            sx_q[b * 8u + group] = static_cast<int32_t>(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
        }
        if (lane_id == 0u) {
            sx_d[b] = d_x;
        }
    }
    __syncthreads();

    const u32 row = blockIdx.x * kFastWarpsPerBlock + warp_id;
    if (row >= rows) {
        return;
    }

    const BlockQ4_0* row_blocks = weight + static_cast<u64>(row) * num_blocks;
    // 4 lanes per BlockQ4_0 (each handles 4 packed bytes = 4 low + 4 high nibbles) -> 8 blocks/warp iter
    const u32 blk_in_warp = lane_id >> 2;
    const u32 sub = lane_id & 3u;
    const u32 q_off = sub << 2;

    f32 acc = 0.0f;
#pragma unroll 4
    for (u32 b = blk_in_warp; b < num_blocks; b += 8u) {
        const BlockQ4_0* blk = row_blocks + b;
        const f32 d_w = fp16_bits_to_f32(__ldcs(&blk->d));
        const u16* p16 = reinterpret_cast<const u16*>(blk->qs + q_off);
        const u32 q_packed = static_cast<u32>(__ldcs(&p16[0])) | (static_cast<u32>(__ldcs(&p16[1])) << 16);
        const i32 lo = static_cast<i32>(q_packed & 0x0F0F0F0Fu);
        const i32 hi = static_cast<i32>((q_packed >> 4) & 0x0F0F0F0Fu);
        // Subtract 8 per byte safely (each nibble is in 0..15, so result is in -8..7)
        const i32 lo_s = __vsub4(lo, 0x08080808);
        const i32 hi_s = __vsub4(hi, 0x08080808);
        const i32 dot0 = __dp4a(lo_s, sx_q[b * 8u + sub], 0);
        const i32 dot1 = __dp4a(hi_s, sx_q[b * 8u + sub + 4u], 0);
        acc += (d_w * sx_d[b]) * static_cast<f32>(dot0 + dot1);
    }

    acc = warp_reduce_sum(acc);
    if (lane_id == 0u) {
        y[row] = acc;
    }
}

// Campaign 059 Part 3a: Fast SM 7.5 __dp4a batched Q8_0 GEMM (4 warps/block, __ldcs streaming loads)
template <u32 kBatchM>
__global__ void kernel_gemm_batch_q8_0_dp4a_fast(const BlockQ8_0* __restrict__ weight,
                                                 const f32* __restrict__ X,
                                                 f32* __restrict__ Y,
                                                 u32 rows,
                                                 u32 cols) {
    __shared__ int32_t sx_q[kBatchM][kSharedXMax / 4];
    __shared__ f32 sx_d[kBatchM][kSharedXMax / kQ8_0BlockSize];

    const u32 warp_id = threadIdx.x / kWarpSize;
    const u32 lane_id = threadIdx.x % kWarpSize;
    const u32 num_blocks = cols / kQ8_0BlockSize;

#pragma unroll
    for (u32 m = 0; m < kBatchM; ++m) {
        const f32* xm = X + static_cast<u64>(m) * cols;
        for (u32 b = warp_id; b < num_blocks; b += kFastWarpsPerBlock) {
            const f32 xv = __ldg(&xm[b * kQ8_0BlockSize + lane_id]);
            f32 amax = fabsf(xv);
#pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, offset));
            }
            const f32 d_x = amax * (1.0f / 127.0f);
            const f32 id_x = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            const i32 qi = __float2int_rn(xv * id_x);
            const u32 q_u8 = static_cast<u32>(static_cast<u8>(static_cast<i8>(qi)));
            const u32 group = lane_id >> 2;
            const u32 sub = lane_id & 3u;
            const u32 base_lane = group << 2;
            const u32 b0 = __shfl_sync(0xFFFFFFFFu, q_u8, static_cast<int>(base_lane + 0));
            const u32 b1 = __shfl_sync(0xFFFFFFFFu, q_u8, static_cast<int>(base_lane + 1));
            const u32 b2 = __shfl_sync(0xFFFFFFFFu, q_u8, static_cast<int>(base_lane + 2));
            const u32 b3 = __shfl_sync(0xFFFFFFFFu, q_u8, static_cast<int>(base_lane + 3));
            if (sub == 0u) {
                sx_q[m][b * 8u + group] = static_cast<int32_t>(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
            }
            if (lane_id == 0u) {
                sx_d[m][b] = d_x;
            }
        }
    }
    __syncthreads();

    const u32 row = blockIdx.x * kFastWarpsPerBlock + warp_id;
    if (row >= rows) {
        return;
    }

    const BlockQ8_0* row_blocks = weight + static_cast<u64>(row) * num_blocks;
    const u32 blk_in_warp = lane_id >> 3;
    const u32 t_in_blk = lane_id & 7u;
    const u32 q_off = t_in_blk << 2;

    f32 acc[kBatchM];
#pragma unroll
    for (u32 m = 0; m < kBatchM; ++m) {
        acc[m] = 0.0f;
    }

#pragma unroll 4
    for (u32 b = blk_in_warp; b < num_blocks; b += 4u) {
        const BlockQ8_0* blk = row_blocks + b;
        const f32 d_w = fp16_bits_to_f32(__ldcs(&blk->d));
        const u16* p16 = reinterpret_cast<const u16*>(blk->qs + q_off);
        const int32_t w_i32 = static_cast<int32_t>(
            static_cast<u32>(__ldcs(&p16[0])) | (static_cast<u32>(__ldcs(&p16[1])) << 16));
        const u32 x_idx = b * 8u + t_in_blk;

#pragma unroll
        for (u32 m = 0; m < kBatchM; ++m) {
            const int32_t dot = __dp4a(w_i32, sx_q[m][x_idx], 0);
            acc[m] += (d_w * sx_d[m][b]) * static_cast<f32>(dot);
        }
    }

#pragma unroll
    for (u32 m = 0; m < kBatchM; ++m) {
        const f32 val = warp_reduce_sum(acc[m]);
        if (lane_id == 0u) {
            Y[static_cast<u64>(m) * rows + row] = val;
        }
    }
}

template <u32 kBatchM>
__global__ void kernel_gemm_batch_q8_0_dp4a(const BlockQ8_0* __restrict__ weight,
                                            const f32* __restrict__ X,
                                            f32* __restrict__ Y,
                                            u32 rows,
                                            u32 cols) {
    __shared__ int32_t sx_q[kBatchM][kSharedXMax / 4];
    __shared__ f32 sx_d[kBatchM][kSharedXMax / kQ8_0BlockSize];

#pragma unroll
    for (u32 m = 0; m < kBatchM; ++m) {
        quantize_shared_x_q8(X + static_cast<u64>(m) * cols, sx_q[m], sx_d[m], cols);
    }

    const u32 warp_id = threadIdx.x / kWarpSize;
    const u32 lane_id = threadIdx.x % kWarpSize;
    const u32 row = blockIdx.x * kWarpsPerBlock + warp_id;
    if (row >= rows) {
        return;
    }

    const u32 num_blocks = cols / kQ8_0BlockSize;
    const BlockQ8_0* row_blocks = weight + static_cast<u64>(row) * num_blocks;

    const u32 blk_in_warp = lane_id >> 3;
    const u32 t_in_blk = lane_id & 7u;
    const u32 q_off = t_in_blk << 2;

    f32 acc[kBatchM];
#pragma unroll
    for (u32 m = 0; m < kBatchM; ++m) {
        acc[m] = 0.0f;
    }

#pragma unroll 4
    for (u32 b = blk_in_warp; b < num_blocks; b += 4u) {
        const BlockQ8_0* blk = row_blocks + b;
        const f32 d_w = fp16_bits_to_f32(__ldg(&blk->d));
        const int32_t w_i32 = load_i8x4_aligned2(blk->qs + q_off);
        const u32 x_idx = b * 8u + t_in_blk;

#pragma unroll
        for (u32 m = 0; m < kBatchM; ++m) {
            const int32_t dot = __dp4a(w_i32, sx_q[m][x_idx], 0);
            acc[m] += (d_w * sx_d[m][b]) * static_cast<f32>(dot);
        }
    }

#pragma unroll
    for (u32 m = 0; m < kBatchM; ++m) {
        const f32 val = warp_reduce_sum(acc[m]);
        if (lane_id == 0) {
            Y[static_cast<u64>(m) * rows + row] = val;
        }
    }
}

__global__ void kernel_gemm_batch_q8_0_warp(const BlockQ8_0* __restrict__ weight,
                                            const f32* __restrict__ X,
                                            f32* __restrict__ Y,
                                            u32 batch_m,
                                            u32 rows,
                                            u32 cols) {
    const u32 warp_id = threadIdx.x / kWarpSize;
    const u32 lane_id = threadIdx.x % kWarpSize;
    const u32 row = blockIdx.x * kWarpsPerBlock + warp_id;
    if (row >= rows) {
        return;
    }

    const u32 num_blocks = cols / kQ8_0BlockSize;
    const BlockQ8_0* row_blocks = weight + static_cast<u64>(row) * num_blocks;

    f32 acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (u32 b = 0; b < num_blocks; ++b) {
        const BlockQ8_0* blk = row_blocks + b;
        const f32 dw =
            fp16_bits_to_f32(__ldg(&blk->d)) * static_cast<f32>(__ldg(&blk->qs[lane_id]));
        const u32 c = b * kQ8_0BlockSize + lane_id;
        for (u32 m = 0; m < batch_m; ++m) {
            acc[m] += dw * __ldg(&X[static_cast<u64>(m) * cols + c]);
        }
    }

    for (u32 m = 0; m < batch_m; ++m) {
        const f32 val = warp_reduce_sum(acc[m]);
        if (lane_id == 0) {
            Y[static_cast<u64>(m) * rows + row] = val;
        }
    }
}

__global__ void kernel_gemm_batch_bf16_warp(const u16* __restrict__ weight,
                                            const f32* __restrict__ X,
                                            f32* __restrict__ Y,
                                            u32 batch_m,
                                            u32 rows,
                                            u32 cols) {
    __shared__ f32 sx_bf[kSharedXMax];
    const bool use_shared_x = (static_cast<u64>(batch_m) * cols <= kSharedXMax);
    if (use_shared_x) {
        load_shared_x(X, sx_bf, batch_m * cols);
    }

    const u32 warp_id = threadIdx.x / kWarpSize;
    const u32 lane_id = threadIdx.x % kWarpSize;
    const u32 row = blockIdx.x * kWarpsPerBlock + warp_id;
    if (row >= rows) {
        return;
    }

    const u16* w_row = weight + static_cast<u64>(row) * cols;
    const f32* x_ptr = use_shared_x ? sx_bf : X;
    f32 acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    if ((cols & 3u) == 0u && (reinterpret_cast<std::uintptr_t>(w_row) & 7u) == 0u) {
        const u32 cols4 = cols >> 2;
        const uint2* w4 = reinterpret_cast<const uint2*>(w_row);
        for (u32 c = lane_id; c < cols4; c += kWarpSize) {
            const uint2 packed = __ldg(&w4[c]);
            const f32 w0 = __uint_as_float((packed.x & 0xFFFFu) << 16);
            const f32 w1 = __uint_as_float(packed.x & 0xFFFF0000u);
            const f32 w2 = __uint_as_float((packed.y & 0xFFFFu) << 16);
            const f32 w3 = __uint_as_float(packed.y & 0xFFFF0000u);
            const u32 c4 = c << 2;
            for (u32 m = 0; m < batch_m; ++m) {
                const u64 x_idx = static_cast<u64>(m) * cols + c4;
                acc[m] += w0 * x_ptr[x_idx] + w1 * x_ptr[x_idx + 1] +
                          w2 * x_ptr[x_idx + 2] + w3 * x_ptr[x_idx + 3];
            }
        }
    } else if ((cols & 1u) == 0u && (reinterpret_cast<std::uintptr_t>(w_row) & 3u) == 0u) {
        const u32 cols2 = cols >> 1;
        const u32* w2 = reinterpret_cast<const u32*>(w_row);
        for (u32 c = lane_id; c < cols2; c += kWarpSize) {
            const u32 packed = __ldg(&w2[c]);
            const f32 w0 = __uint_as_float((packed & 0xFFFFu) << 16);
            const f32 w1 = __uint_as_float(packed & 0xFFFF0000u);
            const u32 c2 = c << 1;
            for (u32 m = 0; m < batch_m; ++m) {
                const u64 x_idx = static_cast<u64>(m) * cols + c2;
                acc[m] += w0 * x_ptr[x_idx] + w1 * x_ptr[x_idx + 1];
            }
        }
    } else {
        for (u32 c = lane_id; c < cols; c += kWarpSize) {
            const f32 wv = bf16_bits_to_f32(__ldg(&w_row[c]));
            for (u32 m = 0; m < batch_m; ++m) {
                acc[m] += wv * x_ptr[static_cast<u64>(m) * cols + c];
            }
        }
    }

    for (u32 m = 0; m < batch_m; ++m) {
        const f32 val = warp_reduce_sum(acc[m]);
        if (lane_id == 0) {
            Y[static_cast<u64>(m) * rows + row] = val;
        }
    }
}

__global__ void kernel_gemm_batch_q4_0_warp(const BlockQ4_0* __restrict__ weight,
                                            const f32* __restrict__ X,
                                            f32* __restrict__ Y,
                                            u32 batch_m,
                                            u32 rows,
                                            u32 cols) {
    const u32 warp_id = threadIdx.x / kWarpSize;
    const u32 lane_id = threadIdx.x % kWarpSize;
    const u32 row = blockIdx.x * kWarpsPerBlock + warp_id;
    if (row >= rows) {
        return;
    }

    const u32 num_blocks = cols / kQ4_0BlockSize;
    const BlockQ4_0* row_blocks = weight + static_cast<u64>(row) * num_blocks;
    const u32 blk_in_warp = lane_id >> 4;
    const u32 j = lane_id & 15u;

    f32 acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (u32 b = blk_in_warp; b < num_blocks; b += 2u) {
        const BlockQ4_0* blk = row_blocks + b;
        const f32 d = fp16_bits_to_f32(__ldg(&blk->d));
        const u8 q_byte = __ldg(&blk->qs[j]);
        const f32 w0 = d * static_cast<f32>(static_cast<i32>(q_byte & 0x0Fu) - 8);
        const f32 w1 = d * static_cast<f32>(static_cast<i32>((q_byte >> 4) & 0x0Fu) - 8);
        const u32 x_base = b * kQ4_0BlockSize + j;
        for (u32 m = 0; m < batch_m; ++m) {
            const u64 x_idx = static_cast<u64>(m) * cols + x_base;
            acc[m] += w0 * __ldg(&X[x_idx]) + w1 * __ldg(&X[x_idx + 16u]);
        }
    }

    for (u32 m = 0; m < batch_m; ++m) {
        const f32 val = warp_reduce_sum(acc[m]);
        if (lane_id == 0) {
            Y[static_cast<u64>(m) * rows + row] = val;
        }
    }
}

__global__ void kernel_gemm_q4k_f32(const BlockQ4_K* __restrict__ weight,
                                    const f32* __restrict__ X,
                                    f32* __restrict__ Y,
                                    u32 batch_m,
                                    u32 rows,
                                    u32 cols) {
    const u32 warp_id = threadIdx.x / kWarpSize;
    const u32 lane_id = threadIdx.x % kWarpSize;
    const u32 row = blockIdx.x * kWarpsPerBlock + warp_id;
    if (row >= rows) {
        return;
    }

    const u32 num_blocks = cols / kQ4_KBlockSize;
    const BlockQ4_K* row_blocks = weight + static_cast<u64>(row) * num_blocks;

    for (u32 m0 = 0; m0 < batch_m; m0 += 8u) {
        const u32 mt = (batch_m - m0 < 8u) ? (batch_m - m0) : 8u;
        f32 acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

        for (u32 b = 0; b < num_blocks; ++b) {
            const BlockQ4_K& blk = row_blocks[b];
            const f32 d = fp16_bits_to_f32(__ldg(&blk.d));
            const f32 dmin = fp16_bits_to_f32(__ldg(&blk.dmin));
            const u32 col_base = b * kQ4_KBlockSize;

#pragma unroll
            for (int c = 0; c < 4; ++c) {
                u8 sc0 = 0, m0_sc = 0;
                u8 sc1 = 0, m1_sc = 0;
                get_scale_min_k4(2 * c, blk.scales, sc0, m0_sc);
                get_scale_min_k4(2 * c + 1, blk.scales, sc1, m1_sc);

                const f32 d0 = d * static_cast<f32>(sc0);
                const f32 min0 = dmin * static_cast<f32>(m0_sc);
                const f32 d1 = d * static_cast<f32>(sc1);
                const f32 min1 = dmin * static_cast<f32>(m1_sc);

                const u8 q_byte = __ldg(&blk.qs[32 * c + lane_id]);
                const f32 w0 = d0 * static_cast<f32>(q_byte & 0x0Fu) - min0;
                const f32 w1 = d1 * static_cast<f32>((q_byte >> 4) & 0x0Fu) - min1;

                const u32 x_off = col_base + static_cast<u32>(64 * c) + lane_id;
                for (u32 t = 0; t < mt; ++t) {
                    const u64 x_idx = static_cast<u64>(m0 + t) * cols + x_off;
                    const f32 x0 = __ldg(&X[x_idx]);
                    const f32 x1 = __ldg(&X[x_idx + 32u]);
                    acc[t] += w0 * x0 + w1 * x1;
                }
            }
        }

        for (u32 t = 0; t < mt; ++t) {
            const f32 val = warp_reduce_sum(acc[t]);
            if (lane_id == 0) {
                Y[static_cast<u64>(m0 + t) * rows + row] = val;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Q8_0 GEMV (GGML type_id = 8, 34 bytes/block -> 2-byte aligned, SM 7.5 __dp4a)
// ---------------------------------------------------------------------------
__global__ void kernel_vec_dot_q8_0_warp(const BlockQ8_0* __restrict__ weight,
                                         const f32* __restrict__ x,
                                         f32* __restrict__ y,
                                         u32 rows,
                                         u32 cols) {
    __shared__ int32_t sx_q[kSharedXMax / 4];
    __shared__ f32 sx_d[kSharedXMax / kQ8_0BlockSize];

    const bool use_dp4a = (cols <= kSharedXMax);
    if (use_dp4a) {
        quantize_shared_x_q8(x, sx_q, sx_d, cols);
    }

    const u32 warp_id = threadIdx.x / kWarpSize;
    const u32 lane_id = threadIdx.x % kWarpSize;
    const u32 row = blockIdx.x * kWarpsPerBlock + warp_id;
    if (row >= rows) {
        return;
    }

    const u32 num_blocks = cols / kQ8_0BlockSize;
    const BlockQ8_0* row_blocks = weight + static_cast<u64>(row) * num_blocks;

    f32 sum = 0.0f;
    if (use_dp4a) {
        // 8 threads per BlockQ8_0 (each handles 4 int8s via safe 2-byte-aligned loads + __dp4a);
        // 1 warp of 32 threads processes 4 BlockQ8_0 blocks concurrently per iteration.
        const u32 blk_in_warp = lane_id >> 3;
        const u32 t_in_blk = lane_id & 7u;
        const u32 q_off = t_in_blk << 2;

#pragma unroll 4
        for (u32 b = blk_in_warp; b < num_blocks; b += 4u) {
            const BlockQ8_0* blk = row_blocks + b;
            const f32 d_w = fp16_bits_to_f32(__ldg(&blk->d));
            const int32_t w_i32 = load_i8x4_aligned2(blk->qs + q_off);
            const int32_t x_i32 = sx_q[b * 8u + t_in_blk];
            const int32_t dot = __dp4a(w_i32, x_i32, 0);
            sum += (d_w * sx_d[b]) * static_cast<f32>(dot);
        }
    } else {
        for (u32 b = 0; b < num_blocks; ++b) {
            const BlockQ8_0* blk = row_blocks + b;
            const f32 d = fp16_bits_to_f32(__ldg(&blk->d));
            const f32 xv = __ldg(&x[b * kQ8_0BlockSize + lane_id]);
            const f32 qv = static_cast<f32>(__ldg(&blk->qs[lane_id]));
            sum += d * qv * xv;
        }
    }

    sum = warp_reduce_sum(sum);
    if (lane_id == 0) {
        y[row] = sum;
    }
}

__global__ void kernel_vec_dot_q8_0_block(const BlockQ8_0* __restrict__ weight,
                                          const f32* __restrict__ x,
                                          f32* __restrict__ y,
                                          u32 rows,
                                          u32 cols) {
    __shared__ int32_t sx_q[kSharedXMax / 4];
    __shared__ f32 sx_d[kSharedXMax / kQ8_0BlockSize];
    __shared__ f32 shared_warp_sums[kWarpsPerBlock];

    const bool use_dp4a = (cols <= kSharedXMax);
    if (use_dp4a) {
        quantize_shared_x_q8(x, sx_q, sx_d, cols);
    }

    const u32 row = blockIdx.x;
    if (row >= rows) {
        return;
    }

    const u32 warp_id = threadIdx.x / kWarpSize;
    const u32 lane_id = threadIdx.x % kWarpSize;
    const u32 num_blocks = cols / kQ8_0BlockSize;
    const BlockQ8_0* row_blocks = weight + static_cast<u64>(row) * num_blocks;

    f32 sum = 0.0f;
    if (use_dp4a) {
        const u32 blk_in_warp = lane_id >> 3;
        const u32 t_in_blk = lane_id & 7u;
        const u32 q_off = t_in_blk << 2;
        const u32 start_b = warp_id * 4u + blk_in_warp;
        const u32 stride_b = kWarpsPerBlock * 4u;

        for (u32 b = start_b; b < num_blocks; b += stride_b) {
            const BlockQ8_0* blk = row_blocks + b;
            const f32 d_w = fp16_bits_to_f32(__ldg(&blk->d));
            const int32_t w_i32 = load_i8x4_aligned2(blk->qs + q_off);
            const int32_t x_i32 = sx_q[b * 8u + t_in_blk];
            const int32_t dot = __dp4a(w_i32, x_i32, 0);
            sum += (d_w * sx_d[b]) * static_cast<f32>(dot);
        }
    } else {
        for (u32 b = warp_id; b < num_blocks; b += kWarpsPerBlock) {
            const BlockQ8_0* blk = row_blocks + b;
            const f32 d = fp16_bits_to_f32(__ldg(&blk->d));
            const f32 xv = __ldg(&x[b * kQ8_0BlockSize + lane_id]);
            const f32 qv = static_cast<f32>(__ldg(&blk->qs[lane_id]));
            sum += d * qv * xv;
        }
    }

    const f32 total = block_reduce_sum(sum, shared_warp_sums);
    if (threadIdx.x == 0) {
        y[row] = total;
    }
}

// ---------------------------------------------------------------------------
// Q4_K GEMV (GGML type_id = 12)
// ---------------------------------------------------------------------------
__global__ void kernel_vec_dot_q4_k_warp(const BlockQ4_K* __restrict__ weight,
                                         const f32* __restrict__ x,
                                         f32* __restrict__ y,
                                         u32 rows,
                                         u32 cols) {
    __shared__ f32 sx[kSharedXMax];
    const bool use_shared_x = (cols <= kSharedXMax);
    if (use_shared_x) {
        load_shared_x(x, sx, cols);
    }

    const u32 warp_id = threadIdx.x / kWarpSize;
    const u32 lane_id = threadIdx.x % kWarpSize;
    const u32 row = blockIdx.x * kWarpsPerBlock + warp_id;
    if (row >= rows) {
        return;
    }

    const u32 num_blocks = cols / kQ4_KBlockSize;
    const BlockQ4_K* row_blocks = weight + static_cast<u64>(row) * num_blocks;
    const f32* x_ptr = use_shared_x ? sx : x;

    f32 sum = 0.0f;
    for (u32 b = 0; b < num_blocks; ++b) {
        const BlockQ4_K& blk = row_blocks[b];
        const f32 d = fp16_bits_to_f32(__ldg(&blk.d));
        const f32 dmin = fp16_bits_to_f32(__ldg(&blk.dmin));
        const f32* xb = x_ptr + static_cast<u64>(b) * kQ4_KBlockSize;

#pragma unroll
        for (int c = 0; c < 4; ++c) {
            u8 sc0 = 0, m0 = 0;
            u8 sc1 = 0, m1 = 0;
            get_scale_min_k4(2 * c, blk.scales, sc0, m0);
            get_scale_min_k4(2 * c + 1, blk.scales, sc1, m1);

            const f32 d0 = d * static_cast<f32>(sc0);
            const f32 min0 = dmin * static_cast<f32>(m0);
            const f32 d1 = d * static_cast<f32>(sc1);
            const f32 min1 = dmin * static_cast<f32>(m1);

            const u8 q_byte = __ldg(&blk.qs[32 * c + lane_id]);
            const f32 q0 = static_cast<f32>(q_byte & 0x0Fu);
            const f32 q1 = static_cast<f32>((q_byte >> 4) & 0x0Fu);

            const f32 x0 = xb[64 * c + lane_id];
            const f32 x1 = xb[64 * c + 32 + lane_id];

            sum += (d0 * q0 - min0) * x0 + (d1 * q1 - min1) * x1;
        }
    }

    sum = warp_reduce_sum(sum);
    if (lane_id == 0) {
        y[row] = sum;
    }
}

__global__ void kernel_vec_dot_q4_k_block(const BlockQ4_K* __restrict__ weight,
                                          const f32* __restrict__ x,
                                          f32* __restrict__ y,
                                          u32 rows,
                                          u32 cols) {
    __shared__ f32 shared_warp_sums[kWarpsPerBlock];
    const u32 row = blockIdx.x;
    if (row >= rows) {
        return;
    }

    const u32 warp_id = threadIdx.x / kWarpSize;
    const u32 lane_id = threadIdx.x % kWarpSize;
    const u32 num_blocks = cols / kQ4_KBlockSize;
    const BlockQ4_K* row_blocks = weight + static_cast<u64>(row) * num_blocks;

    f32 sum = 0.0f;
    for (u32 b = warp_id; b < num_blocks; b += kWarpsPerBlock) {
        const BlockQ4_K& blk = row_blocks[b];
        const f32 d = fp16_bits_to_f32(__ldg(&blk.d));
        const f32 dmin = fp16_bits_to_f32(__ldg(&blk.dmin));
        const f32* xb = x + static_cast<u64>(b) * kQ4_KBlockSize;

#pragma unroll
        for (int c = 0; c < 4; ++c) {
            u8 sc0 = 0, m0 = 0;
            u8 sc1 = 0, m1 = 0;
            get_scale_min_k4(2 * c, blk.scales, sc0, m0);
            get_scale_min_k4(2 * c + 1, blk.scales, sc1, m1);

            const f32 d0 = d * static_cast<f32>(sc0);
            const f32 min0 = dmin * static_cast<f32>(m0);
            const f32 d1 = d * static_cast<f32>(sc1);
            const f32 min1 = dmin * static_cast<f32>(m1);

            const u8 q_byte = __ldg(&blk.qs[32 * c + lane_id]);
            const f32 q0 = static_cast<f32>(q_byte & 0x0Fu);
            const f32 q1 = static_cast<f32>((q_byte >> 4) & 0x0Fu);

            const f32 x0 = __ldg(&xb[64 * c + lane_id]);
            const f32 x1 = __ldg(&xb[64 * c + 32 + lane_id]);

            sum += (d0 * q0 - min0) * x0 + (d1 * q1 - min1) * x1;
        }
    }

    const f32 total = block_reduce_sum(sum, shared_warp_sums);
    if (threadIdx.x == 0) {
        y[row] = total;
    }
}

// ---------------------------------------------------------------------------
// RMSNorm F32
// ---------------------------------------------------------------------------
__global__ void kernel_rmsnorm_f32(const f32* __restrict__ x,
                                   const f32* __restrict__ weight,
                                   f32* __restrict__ out,
                                   u32 n,
                                   f32 eps) {
    __shared__ f32 shared_warp_sums[kWarpsPerBlock];

    const u32 tid = threadIdx.x;
    const u32 warp_id = tid / kWarpSize;
    const u32 lane_id = tid % kWarpSize;

    f32 local_sum_sq = 0.0f;
    for (u32 i = tid; i < n; i += blockDim.x) {
        const f32 v = x[i];
        local_sum_sq += v * v;
    }

    local_sum_sq = warp_reduce_sum(local_sum_sq);
    if (lane_id == 0) {
        shared_warp_sums[warp_id] = local_sum_sq;
    }
    __syncthreads();

    if (warp_id == 0) {
        f32 block_sum = (lane_id < kWarpsPerBlock) ? shared_warp_sums[lane_id] : 0.0f;
        block_sum = warp_reduce_sum(block_sum);
        if (lane_id == 0) {
            const f32 mean_sq = block_sum / static_cast<f32>(n);
            shared_warp_sums[0] = rsqrtf(mean_sq + eps);
        }
    }
    __syncthreads();

    const f32 inv_rms = shared_warp_sums[0];
    for (u32 i = tid; i < n; i += blockDim.x) {
        out[i] = x[i] * inv_rms * weight[i];
    }
}

}  // namespace

cudaError_t launch_gemv_f32(const f32* weight,
                            const f32* x,
                            f32* y,
                            u32 rows,
                            u32 cols,
                            cudaStream_t stream) {
    if (rows <= kMultiWarpRowThreshold && cols >= 128) {
        kernel_gemv_f32_block<<<rows, kBlockThreads, 0, stream>>>(weight, x, y, rows, cols);
    } else {
        const u32 grid_x = (rows + kWarpsPerBlock - 1) / kWarpsPerBlock;
        kernel_gemv_f32_warp<<<grid_x, kBlockThreads, 0, stream>>>(weight, x, y, rows, cols);
    }
    return cudaGetLastError();
}

cudaError_t launch_vec_dot_f16(const u16* weight,
                               const f32* x,
                               f32* y,
                               u32 rows,
                               u32 cols,
                               cudaStream_t stream) {
    if (rows <= kMultiWarpRowThreshold && cols >= 128) {
        kernel_vec_dot_f16_block<<<rows, kBlockThreads, 0, stream>>>(weight, x, y, rows, cols);
    } else {
        const u32 grid_x = (rows + kWarpsPerBlock - 1) / kWarpsPerBlock;
        kernel_vec_dot_f16_warp<<<grid_x, kBlockThreads, 0, stream>>>(weight, x, y, rows, cols);
    }
    return cudaGetLastError();
}

cudaError_t launch_vec_dot_bf16(const u16* weight,
                                const f32* x,
                                f32* y,
                                u32 rows,
                                u32 cols,
                                cudaStream_t stream) {
    if (rows <= kMultiWarpRowThreshold && cols >= 128) {
        kernel_vec_dot_bf16_block<<<rows, kBlockThreads, 0, stream>>>(weight, x, y, rows, cols);
    } else {
        const u32 grid_x = (rows + kWarpsPerBlock - 1) / kWarpsPerBlock;
        kernel_vec_dot_bf16_warp<<<grid_x, kBlockThreads, 0, stream>>>(weight, x, y, rows, cols);
    }
    return cudaGetLastError();
}

cudaError_t launch_vec_dot_q4_0(const BlockQ4_0* weight,
                                const f32* x,
                                f32* y,
                                u32 rows,
                                u32 cols,
                                cudaStream_t stream) {
    if (use_preq_gpu_kernels_c060() && cols <= kSharedXMax && (cols % kQ4_0BlockSize) == 0 && rows > kMultiWarpRowThreshold) {
        int32_t* d_q = nullptr;
        f32* d_d = nullptr;
        if (ensure_preq_buffers(&d_q, &d_d)) {
            kernel_quantize_x_q8_0_preq<<<1, kBlockThreads, 0, stream>>>(x, d_q, d_d, 1u, cols);
            const u32 grid_x = (rows + kWarpsPerBlock - 1) / kWarpsPerBlock;
            kernel_vec_dot_q4_0_dp4a_preq<<<grid_x, kBlockThreads, 0, stream>>>(weight, d_q, d_d, y, rows, cols);
            return cudaGetLastError();
        }
    }
    if (use_fast_gpu_kernels_c059() && cols <= kSharedXMax && (cols % kQ4_0BlockSize) == 0 && rows > kMultiWarpRowThreshold) {
        const u32 grid_x = (rows + kFastWarpsPerBlock - 1) / kFastWarpsPerBlock;
        kernel_vec_dot_q4_0_dp4a_fast<<<grid_x, kFastBlockThreads, 0, stream>>>(weight, x, y, rows, cols);
        return cudaGetLastError();
    }
    if (rows <= kMultiWarpRowThreshold && cols >= 256) {
        kernel_vec_dot_q4_0_block<<<rows, kBlockThreads, 0, stream>>>(weight, x, y, rows, cols);
    } else {
        const u32 grid_x = (rows + kWarpsPerBlock - 1) / kWarpsPerBlock;
        kernel_vec_dot_q4_0_warp<<<grid_x, kBlockThreads, 0, stream>>>(weight, x, y, rows, cols);
    }
    return cudaGetLastError();
}

cudaError_t launch_gemm_batch_q8_0(const BlockQ8_0* weight,
                                   const f32* X,
                                   f32* Y,
                                   u32 batch_m,
                                   u32 rows,
                                   u32 cols,
                                   cudaStream_t stream) {
    const u32 grid_x = (rows + kWarpsPerBlock - 1) / kWarpsPerBlock;
    if (use_preq_gpu_kernels_c060() && cols <= kSharedXMax && (cols % kQ8_0BlockSize) == 0 &&
        batch_m >= 2u && batch_m <= 4u) {
        int32_t* d_q = nullptr;
        f32* d_d = nullptr;
        if (ensure_preq_buffers(&d_q, &d_d)) {
            kernel_quantize_x_q8_0_preq<<<1, kBlockThreads, 0, stream>>>(X, d_q, d_d, batch_m, cols);
            switch (batch_m) {
                case 2:
                    kernel_gemm_batch_q8_0_dp4a_preq<2><<<grid_x, kBlockThreads, 0, stream>>>(
                        weight, d_q, d_d, Y, rows, cols);
                    return cudaGetLastError();
                case 3:
                    kernel_gemm_batch_q8_0_dp4a_preq<3><<<grid_x, kBlockThreads, 0, stream>>>(
                        weight, d_q, d_d, Y, rows, cols);
                    return cudaGetLastError();
                case 4:
                    kernel_gemm_batch_q8_0_dp4a_preq<4><<<grid_x, kBlockThreads, 0, stream>>>(
                        weight, d_q, d_d, Y, rows, cols);
                    return cudaGetLastError();
                default:
                    break;
            }
        }
    }
    if (use_fast_gpu_kernels_c059() && cols <= kSharedXMax && (cols % kQ8_0BlockSize) == 0) {
        const u32 fgrid = (rows + kFastWarpsPerBlock - 1) / kFastWarpsPerBlock;
        switch (batch_m) {
            case 2:
                kernel_gemm_batch_q8_0_dp4a_fast<2><<<fgrid, kFastBlockThreads, 0, stream>>>(
                    weight, X, Y, rows, cols);
                return cudaGetLastError();
            case 3:
                kernel_gemm_batch_q8_0_dp4a_fast<3><<<fgrid, kFastBlockThreads, 0, stream>>>(
                    weight, X, Y, rows, cols);
                return cudaGetLastError();
            case 4:
                kernel_gemm_batch_q8_0_dp4a_fast<4><<<fgrid, kFastBlockThreads, 0, stream>>>(
                    weight, X, Y, rows, cols);
                return cudaGetLastError();
            default:
                break;
        }
    }
    if (cols <= kSharedXMax) {
        switch (batch_m) {
            case 2:
                kernel_gemm_batch_q8_0_dp4a<2><<<grid_x, kBlockThreads, 0, stream>>>(
                    weight, X, Y, rows, cols);
                return cudaGetLastError();
            case 3:
                kernel_gemm_batch_q8_0_dp4a<3><<<grid_x, kBlockThreads, 0, stream>>>(
                    weight, X, Y, rows, cols);
                return cudaGetLastError();
            case 4:
                kernel_gemm_batch_q8_0_dp4a<4><<<grid_x, kBlockThreads, 0, stream>>>(
                    weight, X, Y, rows, cols);
                return cudaGetLastError();
            default:
                break;
        }
    }
    kernel_gemm_batch_q8_0_warp<<<grid_x, kBlockThreads, 0, stream>>>(
        weight, X, Y, batch_m, rows, cols);
    return cudaGetLastError();
}

cudaError_t launch_gemm_batch_bf16(const u16* weight,
                                   const f32* X,
                                   f32* Y,
                                   u32 batch_m,
                                   u32 rows,
                                   u32 cols,
                                   cudaStream_t stream) {
    const u32 grid_x = (rows + kWarpsPerBlock - 1) / kWarpsPerBlock;
    kernel_gemm_batch_bf16_warp<<<grid_x, kBlockThreads, 0, stream>>>(
        weight, X, Y, batch_m, rows, cols);
    return cudaGetLastError();
}

cudaError_t launch_gemm_batch_q4_0(const BlockQ4_0* weight,
                                   const f32* X,
                                   f32* Y,
                                   u32 batch_m,
                                   u32 rows,
                                   u32 cols,
                                   cudaStream_t stream) {
    const u32 grid_x = (rows + kWarpsPerBlock - 1) / kWarpsPerBlock;
    kernel_gemm_batch_q4_0_warp<<<grid_x, kBlockThreads, 0, stream>>>(
        weight, X, Y, batch_m, rows, cols);
    return cudaGetLastError();
}

cudaError_t launch_gemm_q4k_f32(const BlockQ4_K* weight,
                                const f32* X,
                                f32* Y,
                                u32 batch_m,
                                u32 rows,
                                u32 cols,
                                cudaStream_t stream) {
    const u32 grid_x = (rows + kWarpsPerBlock - 1) / kWarpsPerBlock;
    kernel_gemm_q4k_f32<<<grid_x, kBlockThreads, 0, stream>>>(
        weight, X, Y, batch_m, rows, cols);
    return cudaGetLastError();
}

cudaError_t launch_vec_dot_q8_0(const BlockQ8_0* weight,
                                const f32* x,
                                f32* y,
                                u32 rows,
                                u32 cols,
                                cudaStream_t stream) {
    if (rows <= kMultiWarpRowThreshold && cols >= 256) {
        kernel_vec_dot_q8_0_block<<<rows, kBlockThreads, 0, stream>>>(weight, x, y, rows, cols);
    } else {
        const u32 grid_x = (rows + kWarpsPerBlock - 1) / kWarpsPerBlock;
        kernel_vec_dot_q8_0_warp<<<grid_x, kBlockThreads, 0, stream>>>(weight, x, y, rows, cols);
    }
    return cudaGetLastError();
}

cudaError_t launch_vec_dot_q4_k(const BlockQ4_K* weight,
                                const f32* x,
                                f32* y,
                                u32 rows,
                                u32 cols,
                                cudaStream_t stream) {
    if (rows <= kMultiWarpRowThreshold && cols >= 1024) {
        kernel_vec_dot_q4_k_block<<<rows, kBlockThreads, 0, stream>>>(weight, x, y, rows, cols);
    } else {
        const u32 grid_x = (rows + kWarpsPerBlock - 1) / kWarpsPerBlock;
        kernel_vec_dot_q4_k_warp<<<grid_x, kBlockThreads, 0, stream>>>(weight, x, y, rows, cols);
    }
    return cudaGetLastError();
}

cudaError_t launch_rmsnorm_f32(const f32* x,
                               const f32* weight,
                               f32* out,
                               u32 n,
                               f32 eps,
                               cudaStream_t stream) {
    kernel_rmsnorm_f32<<<1, kBlockThreads, 0, stream>>>(x, weight, out, n, eps);
    return cudaGetLastError();
}

__global__ void kernel_hc_silu_scale_inject(f32* __restrict__ down_buf,
                                            f32* __restrict__ inject_out,
                                            u32 lr,
                                            u32 hc,
                                            f32 inv_hc,
                                            bool has_inject) {
    const u32 idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < lr) {
        const f32 v = down_buf[idx] * inv_hc;
        down_buf[idx] = v / (1.0f + expf(-v));
    }
    if (has_inject && idx < hc) {
        inject_out[idx] = down_buf[lr + idx];
    }
}

__global__ void kernel_hc_gated_sum(const f32* __restrict__ xn,
                                    const f32* __restrict__ gate,
                                    f32* __restrict__ out,
                                    u32 hs,
                                    u32 hc,
                                    f32 inv_hc) {
    const u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= hs) return;
    f32 sum = 0.0f;
    for (u32 c = 0; c < hc; ++c) {
        const u32 off = c * hs + i;
        const f32 g = 1.0f / (1.0f + expf(-gate[off]));
        sum += xn[off] * g;
    }
    out[i] = sum * inv_hc;
}

cudaError_t launch_hc_silu_scale_inject(f32* down_buf,
                                        f32* inject_out,
                                        u32 lr,
                                        u32 hc,
                                        f32 inv_hc,
                                        bool has_inject,
                                        cudaStream_t stream) {
    const u32 threads = 256;
    const u32 blocks = (lr + threads - 1) / threads;
    kernel_hc_silu_scale_inject<<<blocks, threads, 0, stream>>>(
        down_buf, inject_out, lr, hc, inv_hc, has_inject);
    return cudaGetLastError();
}

cudaError_t launch_hc_gated_sum(const f32* xn,
                                const f32* gate,
                                f32* out,
                                u32 hs,
                                u32 hc,
                                f32 inv_hc,
                                cudaStream_t stream) {
    const u32 threads = 256;
    const u32 blocks = (hs + threads - 1) / threads;
    kernel_hc_gated_sum<<<blocks, threads, 0, stream>>>(xn, gate, out, hs, hc, inv_hc);
    return cudaGetLastError();
}

__global__ void kernel_hc_silu_scale_inject_batch(const f32* __restrict__ down_batch,
                                                  f32* __restrict__ lo_batch,
                                                  f32* __restrict__ inject_batch,
                                                  u32 batch_m,
                                                  u32 down_rows,
                                                  u32 lr,
                                                  u32 hc,
                                                  f32 inv_hc,
                                                  bool has_inject) {
    const u32 idx = blockIdx.x * blockDim.x + threadIdx.x;
    const u32 m = blockIdx.y;
    if (m >= batch_m) return;
    const f32* dm = down_batch + static_cast<size_t>(m) * down_rows;
    if (idx < lr) {
        const f32 v = dm[idx] * inv_hc;
        lo_batch[static_cast<size_t>(m) * lr + idx] = v / (1.0f + expf(-v));
    }
    if (has_inject && idx < hc) {
        inject_batch[static_cast<size_t>(m) * hc + idx] = dm[lr + idx];
    }
}

__global__ void kernel_hc_gated_sum_batch(const f32* __restrict__ xn_batch,
                                          const f32* __restrict__ gate_batch,
                                          f32* __restrict__ out_batch,
                                          u32 batch_m,
                                          u32 hs,
                                          u32 hc,
                                          f32 inv_hc) {
    const u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    const u32 m = blockIdx.y;
    if (m >= batch_m || i >= hs) return;
    const u32 hc_dim = hc * hs;
    const f32* xm = xn_batch + static_cast<size_t>(m) * hc_dim;
    const f32* gm = gate_batch + static_cast<size_t>(m) * hc_dim;
    f32 sum = 0.0f;
    for (u32 c = 0; c < hc; ++c) {
        const u32 off = c * hs + i;
        const f32 g = 1.0f / (1.0f + expf(-gm[off]));
        sum += xm[off] * g;
    }
    out_batch[static_cast<size_t>(m) * hs + i] = sum * inv_hc;
}

cudaError_t launch_hc_silu_scale_inject_batch(const f32* down_batch,
                                              f32* lo_batch,
                                              f32* inject_batch,
                                              u32 batch_m,
                                              u32 down_rows,
                                              u32 lr,
                                              u32 hc,
                                              f32 inv_hc,
                                              bool has_inject,
                                              cudaStream_t stream) {
    const u32 threads = 256;
    const dim3 grid((lr + threads - 1) / threads, batch_m);
    kernel_hc_silu_scale_inject_batch<<<grid, threads, 0, stream>>>(
        down_batch, lo_batch, inject_batch, batch_m, down_rows, lr, hc, inv_hc, has_inject);
    return cudaGetLastError();
}

cudaError_t launch_hc_gated_sum_batch(const f32* xn_batch,
                                      const f32* gate_batch,
                                      f32* out_batch,
                                      u32 batch_m,
                                      u32 hs,
                                      u32 hc,
                                      f32 inv_hc,
                                      cudaStream_t stream) {
    const u32 threads = 256;
    const dim3 grid((hs + threads - 1) / threads, batch_m);
    kernel_hc_gated_sum_batch<<<grid, threads, 0, stream>>>(
        xn_batch, gate_batch, out_batch, batch_m, hs, hc, inv_hc);
    return cudaGetLastError();
}

__global__ void kernel_swiglu_mul(const f32* __restrict__ gate,
                                  const f32* __restrict__ up,
                                  f32* __restrict__ out,
                                  u32 n) {
    const u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const f32 g = gate[i];
        const f32 silu = g / (1.0f + expf(-g));
        out[i] = silu * up[i];
    }
}

cudaError_t launch_swiglu_mul(const f32* gate,
                              const f32* up,
                              f32* out,
                              u32 n,
                              cudaStream_t stream) {
    const u32 threads = 256;
    const u32 blocks = (n + threads - 1) / threads;
    kernel_swiglu_mul<<<blocks, threads, 0, stream>>>(gate, up, out, n);
    return cudaGetLastError();
}

// ---------------------------------------------------------------------------
// Sparse-Indexer F32 GEMM: S_out[m * seq_len + t] = dot(Q_sum[m], K_idx[t])
// Fast path for head_dim == 128: tiles M in chunks of 16 in shared memory,
// 8 warps per block each processing 1 token t, coalesced K_idx loads,
// zero shared-memory bank conflicts.
// ---------------------------------------------------------------------------
constexpr u32 kIdxMTile = 16;

__global__ void kernel_indexer_score_f32(const f32* __restrict__ Q_sum,
                                         const f32* __restrict__ K_idx,
                                         f32* __restrict__ S_out,
                                         u32 batch_m,
                                         u32 seq_len,
                                         u32 head_dim) {
    const u32 warp_id = threadIdx.x / kWarpSize;
    const u32 lane_id = threadIdx.x % kWarpSize;
    const u32 t = blockIdx.x * kWarpsPerBlock + warp_id;
    const u32 m_base = blockIdx.y * kIdxMTile;
    const u32 m_count = (batch_m > m_base)
        ? ((batch_m - m_base < kIdxMTile) ? (batch_m - m_base) : kIdxMTile)
        : 0u;

    if (head_dim == 128u) {
        __shared__ f32 s_q[kIdxMTile][128];
        const u32 total_q = m_count * 128u;
        for (u32 idx = threadIdx.x; idx < total_q; idx += blockDim.x) {
            const u32 mi = idx >> 7;
            const u32 d = idx & 127u;
            s_q[mi][d] = __ldg(&Q_sum[static_cast<u64>(m_base + mi) * 128u + d]);
        }
        __syncthreads();

        if (t >= seq_len) {
            return;
        }

        const f32* k_row = K_idx + static_cast<u64>(t) * 128u;
        const f32 k0 = __ldg(&k_row[lane_id + 0u]);
        const f32 k1 = __ldg(&k_row[lane_id + 32u]);
        const f32 k2 = __ldg(&k_row[lane_id + 64u]);
        const f32 k3 = __ldg(&k_row[lane_id + 96u]);

        f32 acc[kIdxMTile];
#pragma unroll
        for (u32 mi = 0; mi < kIdxMTile; ++mi) {
            acc[mi] = 0.0f;
        }
        for (u32 mi = 0; mi < m_count; ++mi) {
            acc[mi] = s_q[mi][lane_id + 0u] * k0 +
                      s_q[mi][lane_id + 32u] * k1 +
                      s_q[mi][lane_id + 64u] * k2 +
                      s_q[mi][lane_id + 96u] * k3;
        }
        for (u32 mi = 0; mi < m_count; ++mi) {
            const f32 sum = warp_reduce_sum(acc[mi]);
            if (lane_id == 0u) {
                S_out[static_cast<u64>(m_base + mi) * seq_len + t] = sum;
            }
        }
        return;
    }

    if (t >= seq_len) {
        return;
    }
    const f32* k_row = K_idx + static_cast<u64>(t) * head_dim;
    for (u32 mi = 0; mi < m_count; ++mi) {
        const f32* q_row = Q_sum + static_cast<u64>(m_base + mi) * head_dim;
        f32 sum = 0.0f;
        for (u32 c = lane_id; c < head_dim; c += kWarpSize) {
            sum += __ldg(&q_row[c]) * __ldg(&k_row[c]);
        }
        sum = warp_reduce_sum(sum);
        if (lane_id == 0u) {
            S_out[static_cast<u64>(m_base + mi) * seq_len + t] = sum;
        }
    }
}

cudaError_t launch_indexer_score_f32(const f32* Q_sum,
                                     const f32* K_idx,
                                     f32* S_out,
                                     u32 batch_m,
                                     u32 seq_len,
                                     u32 head_dim,
                                     cudaStream_t stream) {
    if (batch_m == 0 || seq_len == 0 || head_dim == 0) {
        return cudaSuccess;
    }
    const dim3 grid((seq_len + kWarpsPerBlock - 1u) / kWarpsPerBlock,
                    (batch_m + kIdxMTile - 1u) / kIdxMTile,
                    1u);
    kernel_indexer_score_f32<<<grid, kBlockThreads, 0, stream>>>(
        Q_sum, K_idx, S_out, batch_m, seq_len, head_dim);
    return cudaGetLastError();
}

}  // namespace wininfer::cuda::kernels

#endif  // WININFER_ENABLE_CUDA
