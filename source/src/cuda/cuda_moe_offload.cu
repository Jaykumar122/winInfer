#ifdef WININFER_ENABLE_CUDA

#include "wininfer/cuda/cuda_moe_offload.hpp"
#include "wininfer/cuda/cuda_backend.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#ifdef __AVX2__
#include <immintrin.h>
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace wininfer::cuda {

namespace {

static void nt_stage_copy(void* dst, const void* src, size_t bytes) noexcept {
#ifdef __AVX2__
    if ((reinterpret_cast<std::uintptr_t>(dst) & 31u) == 0u) {
        u8* d = static_cast<u8*>(dst);
        const u8* s = static_cast<const u8*>(src);
        size_t i = 0;
        for (; i + 128u <= bytes; i += 128u) {
            if (i + 640u < bytes) {
                _mm_prefetch(reinterpret_cast<const char*>(s + i + 512u), _MM_HINT_NTA);
                _mm_prefetch(reinterpret_cast<const char*>(s + i + 576u), _MM_HINT_NTA);
            }
            const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s + i + 0u));
            const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s + i + 32u));
            const __m256i v2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s + i + 64u));
            const __m256i v3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s + i + 96u));
            _mm256_stream_si256(reinterpret_cast<__m256i*>(d + i + 0u), v0);
            _mm256_stream_si256(reinterpret_cast<__m256i*>(d + i + 32u), v1);
            _mm256_stream_si256(reinterpret_cast<__m256i*>(d + i + 64u), v2);
            _mm256_stream_si256(reinterpret_cast<__m256i*>(d + i + 96u), v3);
        }
        for (; i + 32u <= bytes; i += 32u) {
            _mm256_stream_si256(reinterpret_cast<__m256i*>(d + i),
                                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s + i)));
        }
        if (i < bytes) {
            std::memcpy(d + i, s + i, bytes - i);
        }
        return;
    }
#endif
    std::memcpy(dst, src, bytes);
}

static void nt_stage_fence() noexcept {
#ifdef __AVX2__
    _mm_sfence();
#endif
}

static __device__ __forceinline__ f32 q4k_h2f(u16 h) {
    return __half2float(*reinterpret_cast<const __half*>(&h));
}

static __device__ __forceinline__ void q4k_unpack_pair(const u8* sc, u32 g, u32& sc0, u32& sc1, u32& m0, u32& m1) {
    const u32 j0 = g * 2u;
    const u32 j1 = j0 + 1u;
    if (j0 < 4u) {
        sc0 = sc[j0] & 63u;
        m0 = sc[j0 + 4u] & 63u;
        sc1 = sc[j1] & 63u;
        m1 = sc[j1 + 4u] & 63u;
    } else {
        sc0 = (sc[j0 + 4u] & 0xFu) | ((sc[j0 - 4u] >> 6) << 4);
        m0 = (sc[j0 + 4u] >> 4) | ((sc[j0] >> 6) << 4);
        sc1 = (sc[j1 + 4u] & 0xFu) | ((sc[j1 - 4u] >> 6) << 4);
        m1 = (sc[j1 + 4u] >> 4) | ((sc[j1] >> 6) << 4);
    }
}

static __device__ __forceinline__ f32 moe_warp_reduce_sum(f32 v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

// Shared-memory Q8_K fused Gate + Up + SiLU Q4_K x Q8_K kernel (4 warps/block, 1 warp/row).
// Caches active tile's Q8_K inputs in SMEM and splits tokens across blockIdx.y to keep
// occupancy high and eliminate the register-spill cliff at large token counts.
template <u32 kTileM>
__global__ __launch_bounds__(128, 4)
void moe_q4k_gate_up_swiglu_kernel(
    const BlockQ4_K* __restrict__ w_gate,
    const BlockQ4_K* __restrict__ w_up,
    const MoeOffloadQ8K* __restrict__ q8k_inputs,
    const u32* __restrict__ tok_indices,
    u32 cnt,
    u32 rows,
    u32 cols,
    f32* __restrict__ act_out) {
    const u32 m_base = blockIdx.y * kTileM;
    const u32 mc = (cnt > m_base) ? min(kTileM, cnt - m_base) : 0u;
    if (mc == 0u) return;

    __shared__ i32 sx_q[kTileM][64];
    __shared__ f32 sx_d[kTileM];
    __shared__ i32 sx_bs[kTileM][8];

    const u32 warp = threadIdx.x >> 5;
    const u32 lane = threadIdx.x & 31u;
    const u32 row = blockIdx.x * 4u + warp;

    const u32 nb = cols >> 8;
    const u32 g = lane >> 3;
    const u32 sub = lane & 7u;
    const BlockQ4_K* wg = w_gate + static_cast<u64>(row) * nb;
    const BlockQ4_K* wu = w_up + static_cast<u64>(row) * nb;
    const u32 xoff_lo = g * 16u + sub;
    const u32 xoff_hi = xoff_lo + 8u;

    f32 acc_g[kTileM];
    f32 acc_u[kTileM];
#pragma unroll
    for (u32 m = 0; m < kTileM; ++m) {
        acc_g[m] = 0.0f;
        acc_u[m] = 0.0f;
    }

    for (u32 b = 0; b < nb; ++b) {
        for (u32 m = warp; m < mc; m += 4u) {
            const u32 tidx = __ldg(&tok_indices[m_base + m]);
            const MoeOffloadQ8K& ym = q8k_inputs[static_cast<u64>(tidx) * nb + b];
            const i32* yq32 = reinterpret_cast<const i32*>(ym.qs);
            sx_q[m][lane] = __ldg(&yq32[lane]);
            sx_q[m][lane + 32u] = __ldg(&yq32[lane + 32u]);
            if (lane == 0u) sx_d[m] = __ldg(&ym.d);
            if (lane < 8u) {
                sx_bs[m][lane] = static_cast<i32>(__ldg(&ym.bsums[lane * 2u])) +
                                 static_cast<i32>(__ldg(&ym.bsums[lane * 2u + 1u]));
            }
        }
        __syncthreads();

        if (row < rows) {
            const f32 dg = q4k_h2f(__ldg(&wg[b].d));
            const f32 dming = q4k_h2f(__ldg(&wg[b].dmin));
            u32 scg0, scg1, mg0, mg1;
            q4k_unpack_pair(wg[b].scales, g, scg0, scg1, mg0, mg1);
            const u32 qg32 = __ldg(reinterpret_cast<const u32*>(wg[b].qs + g * 32u + sub * 4u));
            const i32 qg_lo = static_cast<i32>(qg32 & 0x0F0F0F0Fu);
            const i32 qg_hi = static_cast<i32>((qg32 >> 4) & 0x0F0F0F0Fu);
            const f32 sg0 = dg * static_cast<f32>(scg0);
            const f32 sg1 = dg * static_cast<f32>(scg1);

            const f32 du = q4k_h2f(__ldg(&wu[b].d));
            const f32 dminu = q4k_h2f(__ldg(&wu[b].dmin));
            u32 scu0, scu1, mu0, mu1;
            q4k_unpack_pair(wu[b].scales, g, scu0, scu1, mu0, mu1);
            const u32 qu32 = __ldg(reinterpret_cast<const u32*>(wu[b].qs + g * 32u + sub * 4u));
            const i32 qu_lo = static_cast<i32>(qu32 & 0x0F0F0F0Fu);
            const i32 qu_hi = static_cast<i32>((qu32 >> 4) & 0x0F0F0F0Fu);
            const f32 su0 = du * static_cast<f32>(scu0);
            const f32 su1 = du * static_cast<f32>(scu1);

#pragma unroll
            for (u32 m = 0; m < kTileM; ++m) {
                if (m >= mc) break;
                const i32 xl = sx_q[m][xoff_lo];
                const i32 xh = sx_q[m][xoff_hi];
                const f32 yd = sx_d[m];

                const i32 dlg = __dp4a(qg_lo, xl, 0);
                const i32 dhg = __dp4a(qg_hi, xh, 0);
                const i32 dlu = __dp4a(qu_lo, xl, 0);
                const i32 dhu = __dp4a(qu_hi, xh, 0);

                f32 mg_term = 0.0f;
                f32 mu_term = 0.0f;
                if (sub == 0u) {
                    const i32 bl = sx_bs[m][g * 2u];
                    const i32 bh = sx_bs[m][g * 2u + 1u];
                    mg_term = dming * static_cast<f32>(static_cast<i32>(mg0) * bl + static_cast<i32>(mg1) * bh);
                    mu_term = dminu * static_cast<f32>(static_cast<i32>(mu0) * bl + static_cast<i32>(mu1) * bh);
                }
                acc_g[m] = fmaf(yd, fmaf(sg0, static_cast<f32>(dlg), fmaf(sg1, static_cast<f32>(dhg), -mg_term)), acc_g[m]);
                acc_u[m] = fmaf(yd, fmaf(su0, static_cast<f32>(dlu), fmaf(su1, static_cast<f32>(dhu), -mu_term)), acc_u[m]);
            }
        }
        __syncthreads();
    }

    if (row < rows) {
        for (u32 m = 0; m < mc; ++m) {
            const f32 gv = moe_warp_reduce_sum(acc_g[m]);
            const f32 uv = moe_warp_reduce_sum(acc_u[m]);
            if (lane == 0u) {
                act_out[static_cast<u64>(m_base + m) * rows + row] = (gv / (1.0f + __expf(-gv))) * uv;
            }
        }
    }
}

// Quantizes F32 [cnt, cols] into MoeOffloadQ8K [cnt, cols/256] matching CPU LocalBlockQ8K math.
// grid = (cols / 256, cnt), block = 256.
__global__ void moe_quant_q8k_kernel(
    const f32* __restrict__ act_in,
    MoeOffloadQ8K* __restrict__ q8k_out,
    u32 cols) {
    const u32 blk = blockIdx.x;
    const u32 m = blockIdx.y;
    const u32 tid = threadIdx.x;
    const u32 nb = cols >> 8;

    const f32 v = act_in[static_cast<u64>(m) * cols + blk * 256u + tid];
    f32 amax = fabsf(v);
    const u32 warp = tid >> 5;
    const u32 lane = tid & 31u;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    }
    __shared__ f32 sh_max[8];
    if (lane == 0u) sh_max[warp] = amax;
    __syncthreads();
    f32 bmax = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        bmax = fmaxf(bmax, sh_max[w]);
    }
    __shared__ i8 sh_q[256];
    const f32 d = (bmax > 0.0f) ? (bmax / 127.0f) : 0.0f;
    const f32 inv_d = (bmax > 0.0f) ? (127.0f / bmax) : 0.0f;
    i32 qi = __float2int_rn(v * inv_d);
    qi = max(-127, min(127, qi));
    sh_q[tid] = static_cast<i8>(qi);
    __syncthreads();

    MoeOffloadQ8K& dst = q8k_out[static_cast<u64>(m) * nb + blk];
    if (tid == 0u) dst.d = d;
    dst.qs[tid] = sh_q[tid];
    if (tid < 16u) {
        i32 s = 0;
        const u32 base = tid * 16u;
#pragma unroll
        for (u32 k = 0; k < 16u; ++k) {
            s += static_cast<i32>(sh_q[base + k]);
        }
        dst.bsums[tid] = static_cast<i16>(s);
    }
}

// Down Q4_K x Q8_K GEMM with SMEM Q8_K cache + weighted atomicAdd directly into d_gpu_out.
template <u32 kTileM>
__global__ __launch_bounds__(128, 4)
void moe_q4k_down_accum_kernel(
    const BlockQ4_K* __restrict__ w_down,
    const MoeOffloadQ8K* __restrict__ act_q8k,
    const u32* __restrict__ tok_indices,
    const f32* __restrict__ tok_weights,
    u32 cnt,
    u32 rows,
    u32 cols,
    f32* __restrict__ gpu_out) {
    const u32 m_base = blockIdx.y * kTileM;
    const u32 mc = (cnt > m_base) ? min(kTileM, cnt - m_base) : 0u;
    if (mc == 0u) return;

    __shared__ i32 sx_q[kTileM][64];
    __shared__ f32 sx_d[kTileM];
    __shared__ i32 sx_bs[kTileM][8];

    const u32 warp = threadIdx.x >> 5;
    const u32 lane = threadIdx.x & 31u;
    const u32 row = blockIdx.x * 4u + warp;

    const u32 nb = cols >> 8;
    const u32 g = lane >> 3;
    const u32 sub = lane & 7u;
    const BlockQ4_K* wd = w_down + static_cast<u64>(row) * nb;
    const u32 xoff_lo = g * 16u + sub;
    const u32 xoff_hi = xoff_lo + 8u;

    f32 acc[kTileM];
#pragma unroll
    for (u32 m = 0; m < kTileM; ++m) acc[m] = 0.0f;

    for (u32 b = 0; b < nb; ++b) {
        for (u32 m = warp; m < mc; m += 4u) {
            const MoeOffloadQ8K& ym = act_q8k[static_cast<u64>(m_base + m) * nb + b];
            const i32* yq32 = reinterpret_cast<const i32*>(ym.qs);
            sx_q[m][lane] = __ldg(&yq32[lane]);
            sx_q[m][lane + 32u] = __ldg(&yq32[lane + 32u]);
            if (lane == 0u) sx_d[m] = __ldg(&ym.d);
            if (lane < 8u) {
                sx_bs[m][lane] = static_cast<i32>(__ldg(&ym.bsums[lane * 2u])) +
                                 static_cast<i32>(__ldg(&ym.bsums[lane * 2u + 1u]));
            }
        }
        __syncthreads();

        if (row < rows) {
            const f32 dd = q4k_h2f(__ldg(&wd[b].d));
            const f32 dmind = q4k_h2f(__ldg(&wd[b].dmin));
            u32 sc0, sc1, m0, m1;
            q4k_unpack_pair(wd[b].scales, g, sc0, sc1, m0, m1);
            const u32 q32 = __ldg(reinterpret_cast<const u32*>(wd[b].qs + g * 32u + sub * 4u));
            const i32 q_lo = static_cast<i32>(q32 & 0x0F0F0F0Fu);
            const i32 q_hi = static_cast<i32>((q32 >> 4) & 0x0F0F0F0Fu);
            const f32 s0 = dd * static_cast<f32>(sc0);
            const f32 s1 = dd * static_cast<f32>(sc1);

#pragma unroll
            for (u32 m = 0; m < kTileM; ++m) {
                if (m >= mc) break;
                const i32 xl = sx_q[m][xoff_lo];
                const i32 xh = sx_q[m][xoff_hi];
                const f32 yd = sx_d[m];
                const i32 dl = __dp4a(q_lo, xl, 0);
                const i32 dh = __dp4a(q_hi, xh, 0);
                f32 m_term = 0.0f;
                if (sub == 0u) {
                    const i32 bl = sx_bs[m][g * 2u];
                    const i32 bh = sx_bs[m][g * 2u + 1u];
                    m_term = dmind * static_cast<f32>(static_cast<i32>(m0) * bl + static_cast<i32>(m1) * bh);
                }
                acc[m] = fmaf(yd, fmaf(s0, static_cast<f32>(dl), fmaf(s1, static_cast<f32>(dh), -m_term)), acc[m]);
            }
        }
        __syncthreads();
    }

    if (row < rows) {
        for (u32 m = 0; m < mc; ++m) {
            const f32 dv = moe_warp_reduce_sum(acc[m]);
            if (lane == 0u) {
                const u32 tidx = __ldg(&tok_indices[m_base + m]);
                const f32 w = __ldg(&tok_weights[m_base + m]);
                atomicAdd(&gpu_out[static_cast<u64>(tidx) * rows + row], w * dv);
            }
        }
    }
}

void launch_expert_tile(cudaStream_t s_comp,
                        const BlockQ4_K* wg,
                        const BlockQ4_K* wu,
                        const BlockQ4_K* wd,
                        const MoeOffloadQ8K* d_q8k_in,
                        const u32* d_tok_idx,
                        const f32* d_tok_w,
                        f32* d_act_f32,
                        MoeOffloadQ8K* d_act_q8k,
                        f32* d_gpu_out,
                        u32 cnt,
                        u32 hidden,
                        u32 moe_inter) {
    const u32 gu_blocks = (moe_inter + 3u) / 4u;
    const u32 dn_blocks = (hidden + 3u) / 4u;
    if (cnt <= 8u) {
        moe_q4k_gate_up_swiglu_kernel<8u><<<dim3(gu_blocks, 1u), 128u, 0, s_comp>>>(
            wg, wu, d_q8k_in, d_tok_idx, cnt, moe_inter, hidden, d_act_f32);
        moe_quant_q8k_kernel<<<dim3(moe_inter / 256u, cnt), 256u, 0, s_comp>>>(
            d_act_f32, d_act_q8k, moe_inter);
        moe_q4k_down_accum_kernel<8u><<<dim3(dn_blocks, 1u), 128u, 0, s_comp>>>(
            wd, d_act_q8k, d_tok_idx, d_tok_w, cnt, hidden, moe_inter, d_gpu_out);
    } else {
        const u32 y_tiles = (cnt + 15u) / 16u;
        moe_q4k_gate_up_swiglu_kernel<16u><<<dim3(gu_blocks, y_tiles), 128u, 0, s_comp>>>(
            wg, wu, d_q8k_in, d_tok_idx, cnt, moe_inter, hidden, d_act_f32);
        moe_quant_q8k_kernel<<<dim3(moe_inter / 256u, cnt), 256u, 0, s_comp>>>(
            d_act_f32, d_act_q8k, moe_inter);
        moe_q4k_down_accum_kernel<16u><<<dim3(dn_blocks, y_tiles), 128u, 0, s_comp>>>(
            wd, d_act_q8k, d_tok_idx, d_tok_w, cnt, hidden, moe_inter, d_gpu_out);
    }
}

} // namespace

GpuMoeOffload::~GpuMoeOffload() {
    shutdown();
}

bool GpuMoeOffload::ensure_init(u32 hidden_size, u32 moe_inter, u64 max_expert_bytes) {
    if (initialized_) {
        return hidden_size <= max_hidden_ && moe_inter <= max_moe_inter_ && max_expert_bytes <= max_exp_bytes_;
    }
    if (hidden_size == 0u || moe_inter == 0u || max_expert_bytes == 0u ||
        (hidden_size % 256u) != 0u || (moe_inter % 256u) != 0u) {
        return false;
    }
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess || free_b < 96ULL * 1024ULL * 1024ULL) {
        return false;
    }

    auto align256 = [](u64 n) -> u64 { return (n + 255ULL) & ~255ULL; };
    const u64 q8k_in_bytes = static_cast<u64>(kMaxBatchM) * (hidden_size / 256u) * sizeof(MoeOffloadQ8K);
    const u64 act_f32_bytes = static_cast<u64>(kMaxTokensPerExpertTile) * moe_inter * sizeof(f32);
    const u64 act_q8k_bytes = static_cast<u64>(kMaxTokensPerExpertTile) * (moe_inter / 256u) * sizeof(MoeOffloadQ8K);
    const u64 meta_bytes = static_cast<u64>(kMaxTokensPerExpertTile) * sizeof(u32);
    const u64 out_bytes = static_cast<u64>(kMaxBatchM) * hidden_size * sizeof(f32);

    const u64 arena_bytes =
        align256(max_expert_bytes) * kSlots +
        align256(q8k_in_bytes) +
        align256(act_f32_bytes) * kSlots +
        align256(act_q8k_bytes) * kSlots +
        align256(meta_bytes) * 2u * kSlots +
        align256(out_bytes);

    cudaStream_t sc = nullptr, sp = nullptr;
    if (cudaStreamCreateWithFlags(&sc, cudaStreamNonBlocking) != cudaSuccess ||
        cudaStreamCreateWithFlags(&sp, cudaStreamNonBlocking) != cudaSuccess) {
        if (sc) cudaStreamDestroy(sc);
        return false;
    }
    if (cudaMalloc(&d_arena_, static_cast<size_t>(arena_bytes)) != cudaSuccess) {
        cudaStreamDestroy(sc);
        cudaStreamDestroy(sp);
        return false;
    }

    bool ok = true;
    for (u32 i = 0; i < kSlots; ++i) {
        cudaEvent_t ec = nullptr, ed = nullptr;
        ok = ok && (cudaEventCreateWithFlags(&ec, cudaEventDisableTiming) == cudaSuccess);
        ok = ok && (cudaEventCreateWithFlags(&ed, cudaEventDisableTiming) == cudaSuccess);
        ev_copy_[i] = ec;
        ev_done_[i] = ed;
        ok = ok && (cudaMallocHost(&h_exp_pin_[i], static_cast<size_t>(max_expert_bytes)) == cudaSuccess);
        ok = ok && (cudaMallocHost(&h_tok_idx_pin_[i], static_cast<size_t>(meta_bytes)) == cudaSuccess);
        ok = ok && (cudaMallocHost(&h_tok_w_pin_[i], static_cast<size_t>(meta_bytes)) == cudaSuccess);
    }
    cudaEvent_t ea = nullptr;
    ok = ok && (cudaEventCreateWithFlags(&ea, cudaEventDisableTiming) == cudaSuccess);
    ev_all_ = ea;
    ok = ok && (cudaMallocHost(&h_q8k_in_pin_, static_cast<size_t>(q8k_in_bytes)) == cudaSuccess);
    ok = ok && (cudaMallocHost(&h_out_pin_, static_cast<size_t>(out_bytes)) == cudaSuccess);
    if (!ok) {
        s_copy_ = sc;
        s_comp_ = sp;
        shutdown();
        return false;
    }

    u8* cur = static_cast<u8*>(d_arena_);
    auto take = [&](u64 bytes) -> u8* {
        u8* p = cur;
        cur += align256(bytes);
        return p;
    };
    for (u32 i = 0; i < kSlots; ++i) d_exp_[i] = take(max_expert_bytes);
    d_q8k_in_ = reinterpret_cast<MoeOffloadQ8K*>(take(q8k_in_bytes));
    for (u32 i = 0; i < kSlots; ++i) d_act_f32_[i] = reinterpret_cast<f32*>(take(act_f32_bytes));
    for (u32 i = 0; i < kSlots; ++i) d_act_q8k_[i] = reinterpret_cast<MoeOffloadQ8K*>(take(act_q8k_bytes));
    for (u32 i = 0; i < kSlots; ++i) d_tok_idx_[i] = reinterpret_cast<u32*>(take(meta_bytes));
    for (u32 i = 0; i < kSlots; ++i) d_tok_w_[i] = reinterpret_cast<f32*>(take(meta_bytes));
    d_gpu_out_ = reinterpret_cast<f32*>(take(out_bytes));

    s_copy_ = sc;
    s_comp_ = sp;
    max_hidden_ = hidden_size;
    max_moe_inter_ = moe_inter;
    max_exp_bytes_ = max_expert_bytes;

    stop_ = false;
    stage_stop_ = false;
    stop_atomic_.store(false, std::memory_order_release);
    work_ready_.store(false, std::memory_order_release);
    stage_sleeping_.store(false, std::memory_order_release);
    stage_gen_.store(0u, std::memory_order_release);
    stage_done_gen_.store(0u, std::memory_order_release);
    has_work_ = false;
    in_flight_ = false;
    last_ok_ = true;
    stager_ = std::thread(&GpuMoeOffload::stager_loop, this);
    worker_ = std::thread(&GpuMoeOffload::worker_loop, this);
    initialized_ = true;
    return true;
}

void GpuMoeOffload::shutdown() {
    if (worker_.joinable()) {
        {
            std::lock_guard<std::mutex> lk(mtx_);
            stop_ = true;
            stop_atomic_.store(true, std::memory_order_release);
        }
        cv_work_.notify_all();
        worker_.join();
    }
    if (stager_.joinable()) {
        {
            std::lock_guard<std::mutex> lk(stage_mtx_);
            stage_stop_ = true;
        }
        cv_stage_.notify_all();
        stager_.join();
    }
    if (d_arena_) {
        cudaFree(d_arena_);
        d_arena_ = nullptr;
    }
    for (u32 i = 0; i < kSlots; ++i) {
        if (ev_copy_[i]) { cudaEventDestroy(static_cast<cudaEvent_t>(ev_copy_[i])); ev_copy_[i] = nullptr; }
        if (ev_done_[i]) { cudaEventDestroy(static_cast<cudaEvent_t>(ev_done_[i])); ev_done_[i] = nullptr; }
        if (h_exp_pin_[i]) { cudaFreeHost(h_exp_pin_[i]); h_exp_pin_[i] = nullptr; }
        if (h_tok_idx_pin_[i]) { cudaFreeHost(h_tok_idx_pin_[i]); h_tok_idx_pin_[i] = nullptr; }
        if (h_tok_w_pin_[i]) { cudaFreeHost(h_tok_w_pin_[i]); h_tok_w_pin_[i] = nullptr; }
        d_exp_[i] = nullptr;
        d_act_f32_[i] = nullptr;
        d_act_q8k_[i] = nullptr;
        d_tok_idx_[i] = nullptr;
        d_tok_w_[i] = nullptr;
    }
    if (ev_all_) { cudaEventDestroy(static_cast<cudaEvent_t>(ev_all_)); ev_all_ = nullptr; }
    if (h_q8k_in_pin_) { cudaFreeHost(h_q8k_in_pin_); h_q8k_in_pin_ = nullptr; }
    if (h_out_pin_) { cudaFreeHost(h_out_pin_); h_out_pin_ = nullptr; }
    if (s_copy_) { cudaStreamDestroy(static_cast<cudaStream_t>(s_copy_)); s_copy_ = nullptr; }
    if (s_comp_) { cudaStreamDestroy(static_cast<cudaStream_t>(s_comp_)); s_comp_ = nullptr; }
    d_q8k_in_ = nullptr;
    d_gpu_out_ = nullptr;
    initialized_ = false;
}

bool GpuMoeOffload::launch_async(const u8* gate_exps, u64 gate_stride,
                                 const u8* up_exps, u64 up_stride,
                                 const u8* down_exps, u64 down_stride,
                                 const MoeOffloadQ8K* q8k_inputs,
                                 const MoeOffloadJob* jobs, u32 num_jobs,
                                 const MoeOffloadAssign* assigns, u32 total_assigns,
                                 u32 batch_m, u32 hidden, u32 moe_inter,
                                 f32* host_out_batch,
                                 void* shared_wait_event) {
    if (!initialized_ || num_jobs == 0u || batch_m == 0u || batch_m > kMaxBatchM ||
        hidden > max_hidden_ || moe_inter > max_moe_inter_ ||
        gate_stride + up_stride + down_stride > max_exp_bytes_ ||
        !gate_exps || !up_exps || !down_exps || !q8k_inputs || !jobs || !assigns || !host_out_batch) {
        return false;
    }
    (void)total_assigns;
    {
        std::lock_guard<std::mutex> lk(mtx_);
        if (in_flight_) return false;
        pending_.gate_exps = gate_exps;
        pending_.gate_stride = gate_stride;
        pending_.up_exps = up_exps;
        pending_.up_stride = up_stride;
        pending_.down_exps = down_exps;
        pending_.down_stride = down_stride;
        pending_.q8k_inputs = q8k_inputs;
        pending_.jobs = jobs;
        pending_.num_jobs = num_jobs;
        pending_.assigns = assigns;
        pending_.total_assigns = total_assigns;
        pending_.batch_m = batch_m;
        pending_.hidden = hidden;
        pending_.moe_inter = moe_inter;
        pending_.host_out_batch = host_out_batch;
        pending_.shared_wait_event = shared_wait_event;
        has_work_ = true;
        in_flight_ = true;
        last_ok_ = true;
        work_ready_.store(true, std::memory_order_release);
    }
    cv_work_.notify_one();
    return true;
}

bool GpuMoeOffload::finish() {
    std::unique_lock<std::mutex> lk(mtx_);
    cv_done_.wait(lk, [&]() { return !in_flight_; });
    return last_ok_;
}

void GpuMoeOffload::worker_loop() {
    for (;;) {
        // Short spin bridges layer-to-layer gaps (~1-3 ms) without Windows condvar wake jitter.
        bool woke_fast = false;
        for (u32 spin = 0u; spin < 16384u; ++spin) {
            if (work_ready_.load(std::memory_order_acquire) ||
                stop_atomic_.load(std::memory_order_acquire)) {
                woke_fast = true;
                break;
            }
#ifdef __AVX2__
            _mm_pause();
#endif
        }
        {
            std::unique_lock<std::mutex> lk(mtx_);
            if (!woke_fast || (!has_work_ && !stop_)) {
                cv_work_.wait(lk, [&]() { return stop_ || has_work_; });
            }
            if (stop_ && !has_work_) {
                break;
            }
            has_work_ = false;
            work_ready_.store(false, std::memory_order_release);
        }
        const bool ok = execute_pending();
        {
            std::lock_guard<std::mutex> lk(mtx_);
            last_ok_ = ok;
            in_flight_ = false;
        }
        cv_done_.notify_all();
    }
}

void GpuMoeOffload::stager_loop() {
    u64 my_gen = 0u;
    for (;;) {
        bool has_job = false;
        for (u32 spin = 0u; spin < 65536u; ++spin) {
            if (stage_gen_.load(std::memory_order_acquire) != my_gen) {
                has_job = true;
                break;
            }
            if (stop_atomic_.load(std::memory_order_acquire)) {
                break;
            }
#ifdef __AVX2__
            _mm_pause();
#endif
        }
        if (!has_job) {
            std::unique_lock<std::mutex> lk(stage_mtx_);
            stage_sleeping_.store(true, std::memory_order_seq_cst);
            cv_stage_.wait(lk, [&]() {
                return stage_stop_ || stage_gen_.load(std::memory_order_seq_cst) != my_gen;
            });
            stage_sleeping_.store(false, std::memory_order_relaxed);
            if (stage_stop_ && stage_gen_.load(std::memory_order_acquire) == my_gen) {
                break;
            }
        }
        const u64 target = stage_gen_.load(std::memory_order_acquire);
        const StageDesc sd = stage_desc_;
        if (sd.bytes_a > 0u) {
            nt_stage_copy(sd.dst_a, sd.src_a, sd.bytes_a);
        }
        if (sd.bytes_b > 0u) {
            nt_stage_copy(sd.dst_b, sd.src_b, sd.bytes_b);
        }
        nt_stage_fence();
        my_gen = target;
        stage_done_gen_.store(my_gen, std::memory_order_release);
    }
}

bool GpuMoeOffload::execute_pending() {
    const WorkDesc w = pending_;
    cudaStream_t sc = static_cast<cudaStream_t>(s_copy_);
    cudaStream_t sp = static_cast<cudaStream_t>(s_comp_);

    const u64 q8k_in_bytes = static_cast<u64>(w.batch_m) * (w.hidden / 256u) * sizeof(MoeOffloadQ8K);
    const u64 out_bytes = static_cast<u64>(w.batch_m) * w.hidden * sizeof(f32);
    const u64 exp_bytes = w.gate_stride + w.up_stride + w.down_stride;

    static const bool prof_on = []() {
        const char* v = std::getenv("WININFER_MOE_OFFLOAD_PROF");
        return v != nullptr && v[0] == '1';
    }();
    struct Prof { u64 calls = 0, jobs = 0, assigns = 0, max_cnt = 0; double prep = 0, sync_slot = 0, mc = 0, d2h = 0, tot = 0; };
    static Prof pr;
    const auto pt0 = prof_on ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    double p_sync = 0, p_mc = 0;

    // Upload Q8_K inputs on copy stream while zeroing GPU output accumulator on compute stream
    // (after waiting for GPU shared_expert if provided so we never contend with its SMs).
    if (w.shared_wait_event != nullptr) {
        if (cudaStreamWaitEvent(sp, static_cast<cudaEvent_t>(w.shared_wait_event), 0) != cudaSuccess) {
            return false;
        }
    }
    if (cudaMemsetAsync(d_gpu_out_, 0, static_cast<size_t>(out_bytes), sp) != cudaSuccess) {
        return false;
    }
    std::memcpy(h_q8k_in_pin_, w.q8k_inputs, static_cast<size_t>(q8k_in_bytes));
    if (cudaMemcpyAsync(d_q8k_in_, h_q8k_in_pin_, static_cast<size_t>(q8k_in_bytes),
                        cudaMemcpyHostToDevice, sc) != cudaSuccess) {
        return false;
    }
    const auto pt1 = prof_on ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};

    u32 launched_tiles = 0u;
    u32 local_assigns = 0u, local_max_cnt = 0u;
    for (u32 j = 0; j < w.num_jobs; ++j) {
        const MoeOffloadJob& job = w.jobs[j];
        local_assigns += job.count;
        if (job.count > local_max_cnt) local_max_cnt = job.count;
        const u32 slot = launched_tiles % kSlots;
        // Wait only for ev_copy_[slot] (DMA done reading host pinned h_exp_pin_[slot]) before
        // staging the next expert so CPU nt_stage_copy overlaps with GPU compute on d_exp_[slot].
        if (launched_tiles >= kSlots) {
            const auto ts0 = prof_on ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            if (cudaEventSynchronize(static_cast<cudaEvent_t>(ev_copy_[slot])) != cudaSuccess) {
                return false;
            }
            if (prof_on) p_sync += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts0).count();
        }

        // Stage gate + up + down contiguously into pinned buffer using 2-thread NT streaming stores
        // (splits gate+up/2 vs up/2+down evenly across worker_ and stager_ without polluting L3).
        const auto tm0 = prof_on ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        u8* hp = h_exp_pin_[slot];
        const u8* src_g = w.gate_exps + static_cast<u64>(job.expert_idx) * w.gate_stride;
        const u8* src_u = w.up_exps + static_cast<u64>(job.expert_idx) * w.up_stride;
        const u8* src_d = w.down_exps + static_cast<u64>(job.expert_idx) * w.down_stride;
        const size_t up_half = static_cast<size_t>((w.up_stride / 2u) & ~31ULL);
        const size_t up_rem = static_cast<size_t>(w.up_stride) - up_half;
        if (stager_.joinable() && exp_bytes >= (256u * 1024u)) {
            stage_desc_.dst_a = hp + w.gate_stride + up_half;
            stage_desc_.src_a = src_u + up_half;
            stage_desc_.bytes_a = up_rem;
            stage_desc_.dst_b = hp + w.gate_stride + w.up_stride;
            stage_desc_.src_b = src_d;
            stage_desc_.bytes_b = static_cast<size_t>(w.down_stride);
            const u64 next_g = stage_gen_.load(std::memory_order_relaxed) + 1u;
            stage_gen_.store(next_g, std::memory_order_seq_cst);
            // seq_cst handshake with stage_sleeping_ prevents lost wakeups with zero hot-path mutex.
            if (stage_sleeping_.load(std::memory_order_seq_cst)) {
                {
                    std::lock_guard<std::mutex> lk(stage_mtx_);
                }
                cv_stage_.notify_one();
            }
            nt_stage_copy(hp, src_g, static_cast<size_t>(w.gate_stride));
            nt_stage_copy(hp + w.gate_stride, src_u, up_half);
            nt_stage_fence();
            while (stage_done_gen_.load(std::memory_order_acquire) != next_g) {
#ifdef __AVX2__
                _mm_pause();
#endif
            }
        } else {
            nt_stage_copy(hp, src_g, static_cast<size_t>(w.gate_stride));
            nt_stage_copy(hp + w.gate_stride, src_u, static_cast<size_t>(w.up_stride));
            nt_stage_copy(hp + w.gate_stride + w.up_stride, src_d, static_cast<size_t>(w.down_stride));
            nt_stage_fence();
        }
        if (prof_on) p_mc += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tm0).count();

        // Now wait for GPU compute on d_exp_[slot] / h_tok_*_pin_[slot] before overwriting them.
        if (launched_tiles >= kSlots) {
            const auto ts1 = prof_on ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            if (cudaEventSynchronize(static_cast<cudaEvent_t>(ev_done_[slot])) != cudaSuccess) {
                return false;
            }
            if (prof_on) p_sync += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts1).count();
        }

        if (cudaMemcpyAsync(d_exp_[slot], hp, static_cast<size_t>(exp_bytes),
                            cudaMemcpyHostToDevice, sc) != cudaSuccess) {
            return false;
        }
        if (cudaEventRecord(static_cast<cudaEvent_t>(ev_copy_[slot]), sc) != cudaSuccess) {
            return false;
        }
        if (cudaStreamWaitEvent(sp, static_cast<cudaEvent_t>(ev_copy_[slot]), 0) != cudaSuccess) {
            return false;
        }

        const auto* wg = reinterpret_cast<const BlockQ4_K*>(d_exp_[slot]);
        const auto* wu = reinterpret_cast<const BlockQ4_K*>(d_exp_[slot] + w.gate_stride);
        const auto* wd = reinterpret_cast<const BlockQ4_K*>(d_exp_[slot] + w.gate_stride + w.up_stride);

        // Tile if cnt > kMaxTokensPerExpertTile (rare on M=256).
        for (u32 t0 = 0; t0 < job.count; t0 += kMaxTokensPerExpertTile) {
            const u32 tc = (std::min)(kMaxTokensPerExpertTile, job.count - t0);
            if (t0 > 0u) {
                if (cudaEventSynchronize(static_cast<cudaEvent_t>(ev_done_[slot])) != cudaSuccess) {
                    return false;
                }
            }
            for (u32 t = 0; t < tc; ++t) {
                const MoeOffloadAssign& a = w.assigns[job.offset + t0 + t];
                h_tok_idx_pin_[slot][t] = a.token_idx;
                h_tok_w_pin_[slot][t] = a.weight;
            }
            const u64 mbytes = static_cast<u64>(tc) * sizeof(u32);
            if (cudaMemcpyAsync(d_tok_idx_[slot], h_tok_idx_pin_[slot], static_cast<size_t>(mbytes),
                                cudaMemcpyHostToDevice, sp) != cudaSuccess ||
                cudaMemcpyAsync(d_tok_w_[slot], h_tok_w_pin_[slot], static_cast<size_t>(mbytes),
                                cudaMemcpyHostToDevice, sp) != cudaSuccess) {
                return false;
            }
            launch_expert_tile(sp, wg, wu, wd, d_q8k_in_,
                               d_tok_idx_[slot], d_tok_w_[slot],
                               d_act_f32_[slot], d_act_q8k_[slot],
                               d_gpu_out_, tc, w.hidden, w.moe_inter);
            if (cudaEventRecord(static_cast<cudaEvent_t>(ev_done_[slot]), sp) != cudaSuccess) {
                return false;
            }
        }
        ++launched_tiles;
    }

    const auto pd0 = prof_on ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    if (cudaMemcpyAsync(h_out_pin_, d_gpu_out_, static_cast<size_t>(out_bytes),
                        cudaMemcpyDeviceToHost, sp) != cudaSuccess) {
        return false;
    }
    if (cudaEventRecord(static_cast<cudaEvent_t>(ev_all_), sp) != cudaSuccess ||
        cudaEventSynchronize(static_cast<cudaEvent_t>(ev_all_)) != cudaSuccess) {
        return false;
    }
    std::memcpy(w.host_out_batch, h_out_pin_, static_cast<size_t>(out_bytes));
    if (prof_on) {
        const auto now = std::chrono::steady_clock::now();
        ++pr.calls;
        pr.jobs += w.num_jobs;
        pr.assigns += local_assigns;
        if (local_max_cnt > pr.max_cnt) pr.max_cnt = local_max_cnt;
        pr.prep += std::chrono::duration<double, std::milli>(pt1 - pt0).count();
        pr.sync_slot += p_sync;
        pr.mc += p_mc;
        pr.d2h += std::chrono::duration<double, std::milli>(now - pd0).count();
        pr.tot += std::chrono::duration<double, std::milli>(now - pt0).count();
        if (pr.calls % 80u == 0u) {
            std::fprintf(stderr,
                "[MOE_OFF_PROF] n=%llu avg_jobs=%.1f avg_asg=%.1f max_cnt=%llu | prep=%.2f sync_slot=%.2f memcpy=%.2f d2h=%.2f total=%.2f ms/chunk\n",
                (unsigned long long)pr.calls, (double)pr.jobs / 80.0, (double)pr.assigns / 80.0,
                (unsigned long long)pr.max_cnt, pr.prep / 80.0, pr.sync_slot / 80.0, pr.mc / 80.0, pr.d2h / 80.0, pr.tot / 80.0);
            pr = Prof{};
        }
    }
    return true;
}

} // namespace wininfer::cuda

#endif // WININFER_ENABLE_CUDA
