#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <cstdio>
#include <cstring>

using u8 = uint8_t;
using u16 = uint16_t;
using u32 = uint32_t;
using u64 = uint64_t;
using i8 = int8_t;
using i32 = int32_t;
using f32 = float;
using f64 = double;

namespace {

inline constexpr u32 kQ8_0_BlockBytes = 34; // 2B fp16 scale + 32B int8 qs

struct alignas(16) BlockQ8_1_Act {
    f32 d;
    f32 pad[3];
    i8 qs[32];
};

// Fast SM 7.5 __dp4a Q8_0 GEMV kernel:
// - 1 warp (32 lanes) per output row (or 1 warp per 2 rows)
// - 4 warps (128 threads) per block -> high occupancy on 14 SMs
// - Weights loaded ONCE per super-block and reused across M = 1..3 tokens in registers!
// - Activations staged in shared memory!
template <int M>
__global__ void gemv_q8_0_dp4a_kernel(
    const u8* __restrict__ W,
    const BlockQ8_1_Act* __restrict__ X,
    f32* __restrict__ Y,
    u32 rows,
    u32 nb) {
    extern __shared__ u8 smem[];
    auto* sX = reinterpret_cast<BlockQ8_1_Act*>(smem);
    const u32 total_u32 = static_cast<u32>((M * nb * sizeof(BlockQ8_1_Act)) / 4);
    const u32* src = reinterpret_cast<const u32*>(X);
    u32* dst = reinterpret_cast<u32*>(sX);
    for (u32 i = threadIdx.x; i < total_u32; i += blockDim.x) {
        dst[i] = src[i];
    }
    __syncthreads();

    const u32 warp_id = threadIdx.x >> 5;
    const u32 lane = threadIdx.x & 31u;
    const u32 row = blockIdx.x * (blockDim.x >> 5) + warp_id;
    if (row >= rows) return;

    const u64 row_bytes = static_cast<u64>(nb) * kQ8_0_BlockBytes;
    const u8* row_ptr = W + static_cast<u64>(row) * row_bytes;

    f32 acc[M];
    #pragma unroll
    for (int m = 0; m < M; ++m) acc[m] = 0.0f;

    // 4 blocks processed per warp iteration? Simpler & super fast:
    // Each lane handles a strided block b = lane, lane+32, ... -> wait, within ONE block 32 lanes reading 1B = 34B stride!
    // Even better: 8 lanes per 32-elem Q8_0 block (each lane loads 4 int8s -> __dp4a!). 4 blocks/warp in parallel!
    const u32 blk_in_group = lane >> 3;     // 0..3
    const u32 q_off = (lane & 7u) * 4u;     // 0,4,8,12,16,20,24,28

    for (u32 b0 = 0; b0 < nb; b0 += 4u) {
        const u32 b = b0 + blk_in_group;
        if (b < nb) {
            const u8* blk = row_ptr + b * kQ8_0_BlockBytes;
            const __half dh = __ldcs(reinterpret_cast<const __half*>(blk));
            const f32 d = __half2float(dh);
            int w4 = 0;
            // Read 4 weight bytes (aligned to 2B since 34B block; byte offset 2 + q_off is even!)
            const u16 lo16 = *reinterpret_cast<const u16*>(blk + 2 + q_off);
            const u16 hi16 = *reinterpret_cast<const u16*>(blk + 4 + q_off);
            w4 = static_cast<int>(static_cast<u32>(lo16) | (static_cast<u32>(hi16) << 16));

            #pragma unroll
            for (int m = 0; m < M; ++m) {
                const BlockQ8_1_Act& xb = sX[m * nb + b];
                const int x4 = *reinterpret_cast<const int*>(xb.qs + q_off);
                const int dot = __dp4a(w4, x4, 0);
                acc[m] += d * xb.d * static_cast<f32>(dot);
            }
        }
    }

    // Warp reduction across 32 lanes
    #pragma unroll
    for (int m = 0; m < M; ++m) {
        f32 v = acc[m];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            v += __shfl_down_sync(0xFFFFFFFFu, v, off);
        }
        if (lane == 0) Y[m * rows + row] = v;
    }
}

// BF16 GEMV kernel for Hyper-Connections (330.5 MiB BF16):
// 1 warp per row, float2/uint4 vectorized reads (8 BF16 elements = 16 bytes per lane? 4 BF16 = 8 bytes!).
template <int M>
__global__ void gemv_bf16_kernel(
    const __nv_bfloat16* __restrict__ W,
    const f32* __restrict__ X,
    f32* __restrict__ Y,
    u32 rows,
    u32 cols) {
    const u32 warp_id = threadIdx.x >> 5;
    const u32 lane = threadIdx.x & 31u;
    const u32 row = blockIdx.x * (blockDim.x >> 5) + warp_id;
    if (row >= rows) return;

    const __nv_bfloat16* row_ptr = W + static_cast<u64>(row) * cols;
    f32 acc[M];
    #pragma unroll
    for (int m = 0; m < M; ++m) acc[m] = 0.0f;

    const u32 vec_cols = cols >> 2; // 4 BF16 = 8 bytes per load
    const auto* w_vec = reinterpret_cast<const uint2*>(row_ptr);
    for (u32 c = lane; c < vec_cols; c += 32u) {
        const uint2 v = __ldcs(&w_vec[c]);
        const __nv_bfloat162 b0 = *reinterpret_cast<const __nv_bfloat162*>(&v.x);
        const __nv_bfloat162 b1 = *reinterpret_cast<const __nv_bfloat162*>(&v.y);
        const f32 w0 = __bfloat162float(b0.x);
        const f32 w1 = __bfloat162float(b0.y);
        const f32 w2 = __bfloat162float(b1.x);
        const f32 w3 = __bfloat162float(b1.y);
        const u32 base = c << 2;
        #pragma unroll
        for (int m = 0; m < M; ++m) {
            const f32* xm = X + m * cols + base;
            acc[m] += w0 * xm[0] + w1 * xm[1] + w2 * xm[2] + w3 * xm[3];
        }
    }

    #pragma unroll
    for (int m = 0; m < M; ++m) {
        f32 v = acc[m];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            v += __shfl_down_sync(0xFFFFFFFFu, v, off);
        }
        if (lane == 0) Y[m * rows + row] = v;
    }
}

template <int M>
void bench_q8_0(const char* name, u32 rows, u32 cols, f64 peak_gbs, int iters) {
    const u32 nb = cols / 32u;
    const u64 w_bytes = static_cast<u64>(rows) * nb * kQ8_0_BlockBytes;
    u8* d_w = nullptr;
    BlockQ8_1_Act* d_x = nullptr;
    f32* d_y = nullptr;
    cudaMalloc(&d_w, w_bytes);
    cudaMalloc(&d_x, M * nb * sizeof(BlockQ8_1_Act));
    cudaMalloc(&d_y, M * rows * sizeof(f32));
    cudaMemset(d_w, 0x22, w_bytes);
    cudaMemset(d_x, 0x03, M * nb * sizeof(BlockQ8_1_Act));

    const u32 warps_per_block = 4;
    const dim3 block(warps_per_block * 32);
    const dim3 grid((rows + warps_per_block - 1) / warps_per_block);
    const size_t smem = M * nb * sizeof(BlockQ8_1_Act);

    gemv_q8_0_dp4a_kernel<M><<<grid, block, smem>>>(d_w, d_x, d_y, rows, nb);
    cudaDeviceSynchronize();

    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    cudaEventRecord(e0);
    for (int i = 0; i < iters; ++i) {
        gemv_q8_0_dp4a_kernel<M><<<grid, block, smem>>>(d_w, d_x, d_y, rows, nb);
    }
    cudaEventRecord(e1);
    cudaEventSynchronize(e1);
    f32 ms = 0.0f;
    cudaEventElapsedTime(&ms, e0, e1);
    const f64 per_ms = static_cast<f64>(ms) / iters;
    const f64 gbs = (static_cast<f64>(w_bytes) / 1e9) / (per_ms / 1000.0);
    std::printf("%-22s | Q8_0 | M=%d | %6.2f MiB | %.4f ms | %6.2f GB/s (%5.1f%% peak)\n",
                name, M, static_cast<f64>(w_bytes) / (1024.0 * 1024.0), per_ms, gbs, (gbs / peak_gbs) * 100.0);

    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    cudaFree(d_w); cudaFree(d_x); cudaFree(d_y);
}

template <int M>
void bench_bf16(const char* name, u32 rows, u32 cols, f64 peak_gbs, int iters) {
    const u64 w_bytes = static_cast<u64>(rows) * cols * 2ULL;
    __nv_bfloat16* d_w = nullptr;
    f32* d_x = nullptr;
    f32* d_y = nullptr;
    cudaMalloc(&d_w, w_bytes);
    cudaMalloc(&d_x, M * cols * sizeof(f32));
    cudaMalloc(&d_y, M * rows * sizeof(f32));
    cudaMemset(d_w, 0x3C, w_bytes);
    cudaMemset(d_x, 0x3F, M * cols * sizeof(f32));

    const u32 warps_per_block = 4;
    const dim3 block(warps_per_block * 32);
    const dim3 grid((rows + warps_per_block - 1) / warps_per_block);
    gemv_bf16_kernel<M><<<grid, block>>>(d_w, d_x, d_y, rows, cols);
    cudaDeviceSynchronize();

    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    cudaEventRecord(e0);
    for (int i = 0; i < iters; ++i) {
        gemv_bf16_kernel<M><<<grid, block>>>(d_w, d_x, d_y, rows, cols);
    }
    cudaEventRecord(e1);
    cudaEventSynchronize(e1);
    f32 ms = 0.0f;
    cudaEventElapsedTime(&ms, e0, e1);
    const f64 per_ms = static_cast<f64>(ms) / iters;
    const f64 gbs = (static_cast<f64>(w_bytes) / 1e9) / (per_ms / 1000.0);
    std::printf("%-22s | BF16 | M=%d | %6.2f MiB | %.4f ms | %6.2f GB/s (%5.1f%% peak)\n",
                name, M, static_cast<f64>(w_bytes) / (1024.0 * 1024.0), per_ms, gbs, (gbs / peak_gbs) * 100.0);

    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    cudaFree(d_w); cudaFree(d_x); cudaFree(d_y);
}

}  // namespace

int main() {
    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, 0);
    int mem_clk_khz = 0;
    cudaDeviceGetAttribute(&mem_clk_khz, cudaDevAttrMemoryClockRate, 0);
    const f64 peak_gbs = (2.0 * static_cast<f64>(mem_clk_khz) * 1000.0 * (prop.memoryBusWidth / 8.0)) / 1e9;
    std::printf("=== Campaign 055 GPU Dense GEMV Gate (SM %d.%d, peak=%.2f GB/s) ===\n",
                prop.major, prop.minor, peak_gbs);

    bench_q8_0<1>("attn_qkv_gate", 12288, 2048, peak_gbs, 200);
    bench_q8_0<2>("attn_qkv_gate", 12288, 2048, peak_gbs, 200);
    bench_q8_0<3>("attn_qkv_gate", 12288, 2048, peak_gbs, 200);

    bench_q8_0<1>("ssm_out", 2048, 4096, peak_gbs, 300);
    bench_q8_0<3>("ssm_out", 2048, 4096, peak_gbs, 300);

    bench_q8_0<1>("lm_head", 248320, 2048, peak_gbs, 30);
    bench_q8_0<3>("lm_head", 248320, 2048, peak_gbs, 30);

    bench_q8_0<3>("shared_gate_up", 1024, 2048, peak_gbs, 500);
    bench_bf16<3>("hc_dense_layer", 2048, 2048, peak_gbs, 300);

    return 0;
}
