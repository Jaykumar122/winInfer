#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using u8 = uint8_t;
using u16 = uint16_t;
using u32 = uint32_t;
using u64 = uint64_t;
using i8 = int8_t;
using i16 = int16_t;
using i32 = int32_t;
using f32 = float;
using f64 = double;

namespace {

inline constexpr u64 kQK_K = 256;
inline constexpr u64 kQ4K_BlockBytes = 144;
inline constexpr u64 kExpertMatBytes = 512ULL * (2048ULL / kQK_K) * kQ4K_BlockBytes; // 589,824 B
inline constexpr u64 kFullExpertBytes = 3ULL * kExpertMatBytes; // 1,769,472 B

struct BlockQ8K {
    f32 d;
    i8 qs[256];
    i16 bsums[16];
};

__device__ __forceinline__ void decode_scales_dev(const u8* sc, u8* s, u8* m) {
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        s[j] = sc[j] & 63u;
        m[j] = sc[j + 4] & 63u;
    }
    #pragma unroll
    for (int j = 4; j < 8; ++j) {
        s[j] = static_cast<u8>((sc[j + 4] & 0x0Fu) | ((sc[j - 4] >> 6) << 4));
        m[j] = static_cast<u8>((sc[j + 4] >> 4) | ((sc[j] >> 6) << 4));
    }
}

// Coalesced warp-per-row Q4_K x Q8_K kernel: 1 warp (32 lanes) per output row,
// 4 warps (128 threads) per block -> 128 blocks for 512 rows (saturates all 14 SMs on GTX 1650!).
template <int M>
__global__ void q4k_q8k_expert_kernel(
    const u8* __restrict__ W,
    const BlockQ8K* __restrict__ X,
    f32* __restrict__ Y,
    u32 rows,
    u32 nb) {
    const u32 warp_in_block = threadIdx.x >> 5;
    const u32 lane = threadIdx.x & 31u;
    const u32 row = blockIdx.x * 4u + warp_in_block;
    if (row >= rows) return;

    const u8* row_ptr = W + static_cast<u64>(row) * nb * kQ4K_BlockBytes;
    f32 acc[M];
    #pragma unroll
    for (int m = 0; m < M; ++m) acc[m] = 0.0f;

    for (u32 b = 0; b < nb; ++b) {
        const u8* blk = row_ptr + b * kQ4K_BlockBytes;
        const f32 d = __half2float(*reinterpret_cast<const __half*>(blk));
        const f32 dmin = __half2float(*reinterpret_cast<const __half*>(blk + 2));
        u8 sc[8], mn[8];
        decode_scales_dev(blk + 4, sc, mn);
        const u8* qs = blk + 16;

        #pragma unroll
        for (int m = 0; m < M; ++m) {
            const BlockQ8K& xb = X[m * nb + b];
            i32 sumi = 0;
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                const u8 qbyte = __ldg(&qs[g * 32 + lane]);
                const i32 lo = static_cast<i32>(qbyte & 0x0Fu);
                const i32 hi = static_cast<i32>(qbyte >> 4);
                const i32 xlo = static_cast<i32>(__ldg(&xb.qs[g * 64 + lane]));
                const i32 xhi = static_cast<i32>(__ldg(&xb.qs[g * 64 + 32 + lane]));
                sumi += static_cast<i32>(sc[g * 2]) * (lo * xlo) + static_cast<i32>(sc[g * 2 + 1]) * (hi * xhi);
            }
            // Warp reduction
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                sumi += __shfl_down_sync(0xFFFFFFFFu, sumi, off);
            }
            if (lane == 0) {
                i32 sum_min = 0;
                #pragma unroll
                for (int g = 0; g < 4; ++g) {
                    const i32 b0 = static_cast<i32>(xb.bsums[g * 4]) + static_cast<i32>(xb.bsums[g * 4 + 1]);
                    const i32 b1 = static_cast<i32>(xb.bsums[g * 4 + 2]) + static_cast<i32>(xb.bsums[g * 4 + 3]);
                    sum_min += static_cast<i32>(mn[g * 2]) * b0 + static_cast<i32>(mn[g * 2 + 1]) * b1;
                }
                acc[m] += d * xb.d * static_cast<f32>(sumi) - dmin * xb.d * static_cast<f32>(sum_min);
            }
        }
    }
    if (lane == 0) {
        #pragma unroll
        for (int m = 0; m < M; ++m) {
            Y[m * rows + row] = acc[m];
        }
    }
}

template <int M>
void bench_expert(const u8* d_w, const BlockQ8K* d_x, f32* d_y, u32 n_experts) {
    const u32 rows = 512;
    const u32 nb = 2048 / 256; // 8
    const dim3 block(128);     // 4 warps/block
    const dim3 grid(rows / 4); // 128 blocks -> 512 warps!
    cudaStream_t stream;
    cudaStreamCreate(&stream);

    // Warmup
    for (u32 e = 0; e < 3 * n_experts; ++e) {
        q4k_q8k_expert_kernel<M><<<grid, block, 0, stream>>>(
            d_w + (e % n_experts) * kFullExpertBytes, d_x, d_y, rows, nb);
    }
    cudaStreamSynchronize(stream);

    const int iters = 200;
    cudaEvent_t ev0, ev1;
    cudaEventCreate(&ev0);
    cudaEventCreate(&ev1);
    cudaEventRecord(ev0, stream);
    for (int it = 0; it < iters; ++it) {
        const u8* exp_base = d_w + static_cast<u64>(it % n_experts) * kFullExpertBytes;
        q4k_q8k_expert_kernel<M><<<grid, block, 0, stream>>>(exp_base, d_x, d_y, rows, nb);
        q4k_q8k_expert_kernel<M><<<grid, block, 0, stream>>>(exp_base + kExpertMatBytes, d_x, d_y, rows, nb);
        q4k_q8k_expert_kernel<M><<<grid, block, 0, stream>>>(exp_base + 2 * kExpertMatBytes, d_x, d_y, rows, nb);
    }
    cudaEventRecord(ev1, stream);
    cudaEventSynchronize(ev1);
    f32 ms = 0.0f;
    cudaEventElapsedTime(&ms, ev0, ev1);
    const f64 ms_per_exp = static_cast<f64>(ms) / iters;
    const f64 gbs = (static_cast<f64>(kFullExpertBytes) / 1e9) / (ms_per_exp / 1000.0);
    std::printf("M=%d | ms/expert=%.4f ms | eff_BW=%6.2f GB/s (Gate+Up+Down = 1.769 MB)\n", M, ms_per_exp, gbs);

    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    cudaStreamDestroy(stream);
}

void bench_round_trip(const u8* d_w, const BlockQ8K* d_x, f32* d_y, size_t xfer_bytes, f64 cpu_work_ms) {
    u8* h_in = nullptr;
    u8* h_out = nullptr;
    u8* d_in = nullptr;
    u8* d_out = nullptr;
    cudaHostAlloc(&h_in, xfer_bytes, cudaHostAllocDefault);
    cudaHostAlloc(&h_out, xfer_bytes, cudaHostAllocDefault);
    cudaMalloc(&d_in, xfer_bytes);
    cudaMalloc(&d_out, xfer_bytes);
    std::memset(h_in, 1, xfer_bytes);

    cudaStream_t stream;
    cudaStreamCreate(&stream);
    const int iters = 100;
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) {
        cudaMemcpyAsync(d_in, h_in, xfer_bytes, cudaMemcpyHostToDevice, stream);
        q4k_q8k_expert_kernel<3><<<128, 128, 0, stream>>>(d_w, d_x, d_y, 512, 8);
        cudaMemcpyAsync(h_out, d_out, xfer_bytes, cudaMemcpyDeviceToHost, stream);
        if (cpu_work_ms > 0.0) {
            auto c0 = std::chrono::steady_clock::now();
            while (std::chrono::duration<f64, std::milli>(std::chrono::steady_clock::now() - c0).count() < cpu_work_ms) {}
        }
        cudaStreamSynchronize(stream);
    }
    const f64 total_ms = std::chrono::duration<f64, std::milli>(std::chrono::steady_clock::now() - t0).count();
    const f64 per_layer_ms = total_ms / iters;
    const f64 overhead_ms = per_layer_ms - cpu_work_ms;
    std::printf("xfer=%5zuB | cpu_busy=%.2f ms | total/layer=%.3f ms | overhead/layer=%.3f ms | x40=%.2f ms\n",
                xfer_bytes, cpu_work_ms, per_layer_ms, overhead_ms, overhead_ms * 40.0);

    cudaStreamDestroy(stream);
    cudaFree(d_in);
    cudaFree(d_out);
    cudaFreeHost(h_in);
    cudaFreeHost(h_out);
}

}  // namespace

int main() {
    size_t free_b = 0, total_b = 0;
    cudaMemGetInfo(&free_b, &total_b);
    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, 0);
    std::printf("=== Campaign 053 CUDA Hot-Expert Microbench ===\n");
    std::printf("GPU: %s (SM %d.%d), VRAM free=%.2f MiB / total=%.2f MiB\n",
                prop.name, prop.major, prop.minor,
                static_cast<f64>(free_b) / (1024.0 * 1024.0),
                static_cast<f64>(total_b) / (1024.0 * 1024.0));

    const u32 n_experts = 64; // 113 MiB ring so we defeat L2 cache (1 MB on TU117)
    u8* d_w = nullptr;
    BlockQ8K* d_x = nullptr;
    f32* d_y = nullptr;
    cudaMalloc(&d_w, static_cast<size_t>(n_experts) * kFullExpertBytes);
    cudaMalloc(&d_x, 4 * 8 * sizeof(BlockQ8K));
    cudaMalloc(&d_y, 4 * 512 * sizeof(f32));
    cudaMemset(d_w, 0x35, static_cast<size_t>(n_experts) * kFullExpertBytes);
    cudaMemset(d_x, 0x02, 4 * 8 * sizeof(BlockQ8K));

    std::printf("\n--- (2b) Q4_K x Q8_K Expert Throughput (113 MiB ring, GDDR6) ---\n");
    bench_expert<1>(d_w, d_x, d_y, n_experts);
    bench_expert<2>(d_w, d_x, d_y, n_experts);
    bench_expert<3>(d_w, d_x, d_y, n_experts);

    std::printf("\n--- (2c) Per-Layer Pinned H2D+Kernel+D2H Round Trip Overlapped w/ CPU ---\n");
    for (size_t sz : {8192ULL, 24576ULL}) {
        for (f64 busy : {0.0, 0.5, 1.0, 2.0}) {
            bench_round_trip(d_w, d_x, d_y, sz, busy);
        }
    }

    cudaFree(d_w);
    cudaFree(d_x);
    cudaFree(d_y);
    return 0;
}
