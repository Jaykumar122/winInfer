#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <cstdio>
#include <cstring>

using u8 = uint8_t;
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
inline constexpr u64 kRows = 512;
inline constexpr u64 kNb = 2048 / 256; // 8 super-blocks per row
inline constexpr u64 kMatBytes = kRows * kNb * kQ4K_BlockBytes; // 589,824 B
inline constexpr u64 kFullExpertBytes = 3ULL * kMatBytes;        // 1,769,472 B

struct BlockQ8K {
    f32 d;
    i8 qs[256];
    i16 bsums[16];
};

__device__ __forceinline__ int unpack_q4_lo_4(u32 v) {
    return static_cast<int>(v & 0x0F0F0F0Fu);
}
__device__ __forceinline__ int unpack_q4_hi_4(u32 v) {
    return static_cast<int>((v >> 4) & 0x0F0F0F0Fu);
}

// SM 7.5 __dp4a + uint4 (16-byte) coalesced weight loads + shared-memory Q8_K staging
// 1 warp (32 lanes) handles 1 output row; 8 warps/block -> 64 blocks for 512 rows.
// Within each 144B Q4_K block, 128B of nibbles = 8 uint4s (4 bytes per lane!).
template <int M>
__global__ void q4k_q8k_dp4a_kernel(
    const u8* __restrict__ W,
    const BlockQ8K* __restrict__ X,
    f32* __restrict__ Y,
    u32 rows,
    u32 nb) {
    __shared__ BlockQ8K sX[M * 8];
    const u32 total_x_u32 = static_cast<u32>((M * nb * sizeof(BlockQ8K)) / 4);
    const u32* x_src = reinterpret_cast<const u32*>(X);
    u32* x_dst = reinterpret_cast<u32*>(sX);
    for (u32 idx = threadIdx.x; idx < total_x_u32; idx += blockDim.x) {
        x_dst[idx] = x_src[idx];
    }
    __syncthreads();

    const u32 warp_id = threadIdx.x >> 5;
    const u32 lane = threadIdx.x & 31u;
    const u32 row = blockIdx.x * 8u + warp_id;
    if (row >= rows) return;

    const u8* row_ptr = W + static_cast<u64>(row) * nb * kQ4K_BlockBytes;
    f32 acc[M];
    #pragma unroll
    for (int m = 0; m < M; ++m) acc[m] = 0.0f;

    // 32 lanes cover 128 bytes of qs -> 4 bytes (1 u32) per lane!
    // Group g = lane >> 3 (0..3), offset within group = (lane & 7) * 4 (0..28)
    const u32 g = lane >> 3;
    const u32 off_in_g = (lane & 7u) * 4u;

    for (u32 b = 0; b < nb; ++b) {
        const u8* blk = row_ptr + b * kQ4K_BlockBytes;
        const f32 d = __half2float(*reinterpret_cast<const __half*>(blk));
        const f32 dmin = __half2float(*reinterpret_cast<const __half*>(blk + 2));

        // Decode 8 scales and 8 mins (broadcast cleanly from blk+4)
        const u8* sc_raw = blk + 4;
        const u8 sc0 = (g < 2) ? (sc_raw[g * 2] & 63u)
                               : static_cast<u8>((sc_raw[g * 2 + 4] & 0x0Fu) | ((sc_raw[g * 2 - 4] >> 6) << 4));
        const u8 sc1 = (g < 2) ? (sc_raw[g * 2 + 1] & 63u)
                               : static_cast<u8>((sc_raw[g * 2 + 5] & 0x0Fu) | ((sc_raw[g * 2 - 3] >> 6) << 4));
        const u8 mn0 = (g < 2) ? (sc_raw[g * 2 + 4] & 63u)
                               : static_cast<u8>((sc_raw[g * 2 + 4] >> 4) | ((sc_raw[g * 2] >> 6) << 4));
        const u8 mn1 = (g < 2) ? (sc_raw[g * 2 + 5] & 63u)
                               : static_cast<u8>((sc_raw[g * 2 + 5] >> 4) | ((sc_raw[g * 2 + 1] >> 6) << 4));

        // Single 4-byte coalesced load per lane (128 bytes coalesced across the warp!)
        u32 q4_u32 = 0;
        std::memcpy(&q4_u32, blk + 16 + lane * 4u, 4);
        const int q4_lo = unpack_q4_lo_4(q4_u32);
        const int q4_hi = unpack_q4_hi_4(q4_u32);

        #pragma unroll
        for (int m = 0; m < M; ++m) {
            const BlockQ8K& xb = sX[m * nb + b];
            int xlo = 0, xhi = 0;
            std::memcpy(&xlo, xb.qs + g * 64 + off_in_g, 4);
            std::memcpy(&xhi, xb.qs + g * 64 + 32 + off_in_g, 4);

            int p0 = __dp4a(q4_lo, xlo, 0);
            int p1 = __dp4a(q4_hi, xhi, 0);
            int sumi = static_cast<int>(sc0) * p0 + static_cast<int>(sc1) * p1;

            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                sumi += __shfl_down_sync(0xFFFFFFFFu, sumi, off);
            }
            if (lane == 0) {
                int smin = 0;
                #pragma unroll
                for (int gg = 0; gg < 4; ++gg) {
                    const int b0 = static_cast<int>(xb.bsums[gg * 4]) + static_cast<int>(xb.bsums[gg * 4 + 1]);
                    const int b1 = static_cast<int>(xb.bsums[gg * 4 + 2]) + static_cast<int>(xb.bsums[gg * 4 + 3]);
                    const u8 m0 = (gg < 2) ? (sc_raw[gg * 2 + 4] & 63u)
                                           : static_cast<u8>((sc_raw[gg * 2 + 4] >> 4) | ((sc_raw[gg * 2] >> 6) << 4));
                    const u8 m1 = (gg < 2) ? (sc_raw[gg * 2 + 5] & 63u)
                                           : static_cast<u8>((sc_raw[gg * 2 + 5] >> 4) | ((sc_raw[gg * 2 + 1] >> 6) << 4));
                    smin += static_cast<int>(m0) * b0 + static_cast<int>(m1) * b1;
                }
                acc[m] += d * xb.d * static_cast<f32>(sumi) - dmin * xb.d * static_cast<f32>(smin);
            }
        }
        (void)mn0; (void)mn1;
    }
    if (lane == 0) {
        #pragma unroll
        for (int m = 0; m < M; ++m) Y[m * rows + row] = acc[m];
    }
}

template <int M>
void bench(const u8* d_w, const BlockQ8K* d_x, f32* d_y, u32 n_experts, f64 peak_gbs) {
    const dim3 block(256); // 8 warps/block
    const dim3 grid(kRows / 8); // 64 blocks
    cudaStream_t stream;
    cudaStreamCreate(&stream);

    for (u32 e = 0; e < n_experts; ++e) {
        q4k_q8k_dp4a_kernel<M><<<grid, block, 0, stream>>>(d_w + e * kFullExpertBytes, d_x, d_y, kRows, kNb);
    }
    cudaStreamSynchronize(stream);

    const int iters = 400;
    cudaEvent_t ev0, ev1;
    cudaEventCreate(&ev0);
    cudaEventCreate(&ev1);
    cudaEventRecord(ev0, stream);
    for (int it = 0; it < iters; ++it) {
        const u8* exp_base = d_w + static_cast<u64>(it % n_experts) * kFullExpertBytes;
        q4k_q8k_dp4a_kernel<M><<<grid, block, 0, stream>>>(exp_base, d_x, d_y, kRows, kNb);
        q4k_q8k_dp4a_kernel<M><<<grid, block, 0, stream>>>(exp_base + kMatBytes, d_x, d_y, kRows, kNb);
        q4k_q8k_dp4a_kernel<M><<<grid, block, 0, stream>>>(exp_base + 2 * kMatBytes, d_x, d_y, kRows, kNb);
    }
    cudaEventRecord(ev1, stream);
    cudaEventSynchronize(ev1);
    f32 ms = 0.0f;
    cudaEventElapsedTime(&ms, ev0, ev1);
    const f64 ms_per_exp = static_cast<f64>(ms) / iters;
    const f64 gbs = (static_cast<f64>(kFullExpertBytes) / 1e9) / (ms_per_exp / 1000.0);
    std::printf("M=%d | ms/expert=%.4f ms | eff_BW=%6.2f GB/s (%.1f%% of %.1f GB/s peak)\n",
                M, ms_per_exp, gbs, (gbs / peak_gbs) * 100.0, peak_gbs);

    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    cudaStreamDestroy(stream);
}

}  // namespace

int main() {
    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, 0);
    int mem_clk_khz = 0;
    cudaDeviceGetAttribute(&mem_clk_khz, cudaDevAttrMemoryClockRate, 0);
    const f64 peak_gbs = (2.0 * static_cast<f64>(mem_clk_khz) * 1000.0 * (prop.memoryBusWidth / 8.0)) / 1e9;
    std::printf("=== Campaign 054 CUDA SM75 __dp4a + Coalesced uint32/smem Q4_K Microbench ===\n");
    std::printf("GPU: %s (SM %d.%d), bus=%d-bit, memClk=%d kHz, theoretical_peak=%.2f GB/s\n",
                prop.name, prop.major, prop.minor, prop.memoryBusWidth, mem_clk_khz, peak_gbs);

    const u32 n_experts = 64; // 113 MiB ring > 1 MB L2
    u8* d_w = nullptr;
    BlockQ8K* d_x = nullptr;
    f32* d_y = nullptr;
    cudaMalloc(&d_w, static_cast<size_t>(n_experts) * kFullExpertBytes);
    cudaMalloc(&d_x, 4 * kNb * sizeof(BlockQ8K));
    cudaMalloc(&d_y, 4 * kRows * sizeof(f32));
    cudaMemset(d_w, 0x35, static_cast<size_t>(n_experts) * kFullExpertBytes);
    cudaMemset(d_x, 0x02, 4 * kNb * sizeof(BlockQ8K));

    bench<1>(d_w, d_x, d_y, n_experts, peak_gbs);
    bench<2>(d_w, d_x, d_y, n_experts, peak_gbs);
    bench<3>(d_w, d_x, d_y, n_experts, peak_gbs);

    cudaFree(d_w);
    cudaFree(d_x);
    cudaFree(d_y);
    return 0;
}
