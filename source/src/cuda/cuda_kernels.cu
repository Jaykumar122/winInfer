// Owner: Agent F (CUDA and Hybrid Scheduling)
// CUDA Kernels for WinInfer (GTX 1650 / SM 7.5+)

#include "wininfer/cuda/cuda_backend.hpp"

#ifdef WININFER_ENABLE_CUDA

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>

namespace wininfer::cuda::kernels {

namespace {

constexpr int kWarpSize = 32;
constexpr int kBlockThreads = 256;
constexpr int kWarpsPerBlock = kBlockThreads / kWarpSize;

__device__ __forceinline__ f32 warp_reduce_sum(f32 val) {
    for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xFFFFFFFFu, val, offset);
    }
    return val;
}

__device__ __forceinline__ f32 fp16_bits_to_f32(u16 bits) {
    __half h;
    *reinterpret_cast<u16*>(&h) = bits;
    return __half2float(h);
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

__global__ void kernel_gemv_f32(const f32* __restrict__ weight,
                                const f32* __restrict__ x,
                                f32* __restrict__ y,
                                u32 rows,
                                u32 cols) {
    const u32 warp_id = threadIdx.x / kWarpSize;
    const u32 lane_id = threadIdx.x % kWarpSize;
    const u32 row = blockIdx.x * kWarpsPerBlock + warp_id;

    if (row >= rows) {
        return;
    }

    const f32* w_row = weight + static_cast<u64>(row) * cols;
    f32 sum = 0.0f;

    for (u32 c = lane_id; c < cols; c += kWarpSize) {
        sum += w_row[c] * x[c];
    }

    sum = warp_reduce_sum(sum);
    if (lane_id == 0) {
        y[row] = sum;
    }
}

__global__ void kernel_vec_dot_q8_0(const BlockQ8_0* __restrict__ weight,
                                    const f32* __restrict__ x,
                                    f32* __restrict__ y,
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

    f32 sum = 0.0f;
    for (u32 b = 0; b < num_blocks; ++b) {
        const BlockQ8_0& blk = row_blocks[b];
        const f32 d = fp16_bits_to_f32(blk.d);
        const f32 xv = x[b * kQ8_0BlockSize + lane_id];
        const f32 qv = static_cast<f32>(blk.qs[lane_id]);
        sum += d * qv * xv;
    }

    sum = warp_reduce_sum(sum);
    if (lane_id == 0) {
        y[row] = sum;
    }
}

__global__ void kernel_vec_dot_q4_k(const BlockQ4_K* __restrict__ weight,
                                    const f32* __restrict__ x,
                                    f32* __restrict__ y,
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

    f32 sum = 0.0f;
    for (u32 b = 0; b < num_blocks; ++b) {
        const BlockQ4_K& blk = row_blocks[b];
        const f32 d = fp16_bits_to_f32(blk.d);
        const f32 dmin = fp16_bits_to_f32(blk.dmin);
        const f32* xb = x + static_cast<u64>(b) * kQ4_KBlockSize;

        for (int c = 0; c < 4; ++c) {
            u8 sc0 = 0, m0 = 0;
            u8 sc1 = 0, m1 = 0;
            get_scale_min_k4(2 * c, blk.scales, sc0, m0);
            get_scale_min_k4(2 * c + 1, blk.scales, sc1, m1);

            const f32 d0 = d * static_cast<f32>(sc0);
            const f32 min0 = dmin * static_cast<f32>(m0);
            const f32 d1 = d * static_cast<f32>(sc1);
            const f32 min1 = dmin * static_cast<f32>(m1);

            const u8 q_byte = blk.qs[32 * c + lane_id];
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
    const u32 grid_x = (rows + kWarpsPerBlock - 1) / kWarpsPerBlock;
    kernel_gemv_f32<<<grid_x, kBlockThreads, 0, stream>>>(weight, x, y, rows, cols);
    return cudaGetLastError();
}

cudaError_t launch_vec_dot_q8_0(const BlockQ8_0* weight,
                                const f32* x,
                                f32* y,
                                u32 rows,
                                u32 cols,
                                cudaStream_t stream) {
    const u32 grid_x = (rows + kWarpsPerBlock - 1) / kWarpsPerBlock;
    kernel_vec_dot_q8_0<<<grid_x, kBlockThreads, 0, stream>>>(weight, x, y, rows, cols);
    return cudaGetLastError();
}

cudaError_t launch_vec_dot_q4_k(const BlockQ4_K* weight,
                                const f32* x,
                                f32* y,
                                u32 rows,
                                u32 cols,
                                cudaStream_t stream) {
    const u32 grid_x = (rows + kWarpsPerBlock - 1) / kWarpsPerBlock;
    kernel_vec_dot_q4_k<<<grid_x, kBlockThreads, 0, stream>>>(weight, x, y, rows, cols);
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

}  // namespace wininfer::cuda::kernels

#endif  // WININFER_ENABLE_CUDA
