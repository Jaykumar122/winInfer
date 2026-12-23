// WinInfer Campaign 063 Milestone M1: Standalone DeltaNet GPU Block Harness
// Verifies exact formulas from source/src/recurrent/gated_deltanet.cpp (incl. hk = h % Hk!),
// measures M=1 / M=3 latency per layer on GTX 1650 (SM 7.5), and checks 100-step drift.

#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using u32 = uint32_t;
using u64 = uint64_t;
using f32 = float;

static constexpr int kHk = 16;
static constexpr int kHv = 32;
static constexpr int kDK = 128;
static constexpr int kDV = 128;
static constexpr int kKeyDim = kHk * kDK;       // 2048
static constexpr int kValDim = kHv * kDV;       // 4096
static constexpr int kConvDim = 2 * kKeyDim + kValDim; // 8192
static constexpr int kConvK = 4;
static constexpr f32 kEps = 1e-6f;

__device__ __forceinline__ f32 d_silu(f32 x) { return x / (1.0f + expf(-x)); }
__device__ __forceinline__ f32 d_sigmoid(f32 x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ f32 d_softplus(f32 x) {
    if (x > 20.0f) return x;
    if (x < -20.0f) return expf(x);
    return log1pf(expf(x));
}

// K3: Causal depthwise conv1d (width 4) + SiLU, zero-copy versioned state
__global__ void kernel_dn_conv_silu(
    const f32* __restrict__ qkv_in,      // [M, kConvDim]
    const f32* __restrict__ conv_w,      // [kConvDim, 4]
    const f32* __restrict__ state_in,    // [3, kConvDim] oldest..newest
    f32* __restrict__ state_out,         // [3, kConvDim] after M tokens
    f32* __restrict__ conv_out,          // [M, kConvDim]
    int M) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= kConvDim) return;

    f32 h0 = state_in[0 * kConvDim + c];
    f32 h1 = state_in[1 * kConvDim + c];
    f32 h2 = state_in[2 * kConvDim + c];
    const f32 w0 = conv_w[c * 4 + 0];
    const f32 w1 = conv_w[c * 4 + 1];
    const f32 w2 = conv_w[c * 4 + 2];
    const f32 w3 = conv_w[c * 4 + 3];

    for (int t = 0; t < M; ++t) {
        const f32 cur = qkv_in[t * kConvDim + c];
        const f32 acc = h0 * w0 + h1 * w1 + h2 * w2 + cur * w3;
        conv_out[t * kConvDim + c] = d_silu(acc);
        h0 = h1;
        h1 = h2;
        h2 = cur;
    }
    state_out[0 * kConvDim + c] = h0;
    state_out[1 * kConvDim + c] = h1;
    state_out[2 * kConvDim + c] = h2;
}

// K4: Q/K L2 normalization (q scaled by 1/sqrt(DK), k scaled by 1.0)
__global__ void kernel_dn_qk_l2norm(f32* __restrict__ conv_out, int M) {
    const int hk = blockIdx.x;
    const int t = blockIdx.y;
    const int j = threadIdx.x; // 0..127
    if (t >= M || hk >= kHk || j >= kDK) return;

    f32* q_ptr = conv_out + t * kConvDim + hk * kDK;
    f32* k_ptr = conv_out + t * kConvDim + kKeyDim + hk * kDK;

    f32 qv = q_ptr[j];
    f32 kv = k_ptr[j];
    f32 q2 = qv * qv;
    f32 k2 = kv * kv;

    // Warp reduce + shared across 4 warps
    __shared__ f32 sq_sum[4], sk_sum[4];
    const int warp = j >> 5;
    const int lane = j & 31;
    for (int off = 16; off > 0; off >>= 1) {
        q2 += __shfl_down_sync(0xFFFFFFFFu, q2, off);
        k2 += __shfl_down_sync(0xFFFFFFFFu, k2, off);
    }
    if (lane == 0) { sq_sum[warp] = q2; sk_sum[warp] = k2; }
    __syncthreads();

    const f32 tot_q = sq_sum[0] + sq_sum[1] + sq_sum[2] + sq_sum[3];
    const f32 tot_k = sk_sum[0] + sk_sum[1] + sk_sum[2] + sk_sum[3];
    const f32 q_scale = rsqrtf(tot_q + kEps) * (1.0f / sqrtf(static_cast<f32>(kDK)));
    const f32 k_scale = rsqrtf(tot_k + kEps);
    q_ptr[j] = qv * q_scale;
    k_ptr[j] = kv * k_scale;
}

// K5: Gated DeltaNet recurrence — EXACT CPU spec: hk = h % kHk (cyclic!)
template <int DK, int DV>
__global__ __launch_bounds__(DV)
void kernel_dn_recurrence(
    const f32* __restrict__ conv_out,   // [M, kConvDim]
    const f32* __restrict__ a_raw,      // [M, kHv]
    const f32* __restrict__ b_raw,      // [M, kHv]
    const f32* __restrict__ a_coeff,    // [kHv] (precomputed neg exp)
    const f32* __restrict__ dt_bias,    // [kHv]
    const f32* __restrict__ S_in,       // [kHv, DK, DV]
    f32* __restrict__ S_out,            // [kHv, DK, DV] (or versioned pool)
    f32* __restrict__ o_out,            // [M, kValDim]
    int M) {
    const int h = blockIdx.x;
    const int j = threadIdx.x;
    const int hk = h % kHk; // Exact C003/CPU spec!

    const u64 h_off = static_cast<u64>(h) * DK * DV;
    f32 s[DK];
#pragma unroll
    for (int i = 0; i < DK; ++i) {
        s[i] = S_in[h_off + i * DV + j];
    }

    __shared__ f32 sk[DK];
    __shared__ f32 sq[DK];

    const f32 ac = a_coeff[h];
    const f32 db = dt_bias[h];

    for (int t = 0; t < M; ++t) {
        const f32* base = conv_out + t * kConvDim;
        __syncthreads();
        sq[j] = base[hk * DK + j];
        sk[j] = base[kKeyDim + hk * DK + j];
        __syncthreads();

        const f32 decay = expf(ac * d_softplus(a_raw[t * kHv + h] + db));
        const f32 lr = d_sigmoid(b_raw[t * kHv + h]);

        f32 kv = 0.0f;
#pragma unroll
        for (int i = 0; i < DK; ++i) {
            s[i] *= decay;
            kv = fmaf(s[i], sk[i], kv);
        }
        const f32 vh = base[2 * kKeyDim + h * DV + j];
        const f32 delta = (vh - kv) * lr;
        f32 out = 0.0f;
#pragma unroll
        for (int i = 0; i < DK; ++i) {
            s[i] = fmaf(sk[i], delta, s[i]);
            out = fmaf(s[i], sq[i], out);
        }
        o_out[t * kValDim + h * DV + j] = out;
    }

#pragma unroll
    for (int i = 0; i < DK; ++i) {
        S_out[h_off + i * DV + j] = s[i];
    }
}

// K6: Gated RMSNorm (per head) * weight * silu(z)
__global__ void kernel_dn_gated_rmsnorm(
    const f32* __restrict__ o_in,       // [M, kValDim]
    const f32* __restrict__ z_in,       // [M, kValDim]
    const f32* __restrict__ norm_w,     // [kDV]
    f32* __restrict__ y_out,            // [M, kValDim]
    int M) {
    const int h = blockIdx.x;
    const int t = blockIdx.y;
    const int j = threadIdx.x;
    if (t >= M || h >= kHv || j >= kDV) return;

    const u64 idx = static_cast<u64>(t) * kValDim + h * kDV + j;
    const f32 ov = o_in[idx];
    f32 sq = ov * ov;

    __shared__ f32 ss[4];
    const int warp = j >> 5;
    const int lane = j & 31;
    for (int off = 16; off > 0; off >>= 1) {
        sq += __shfl_down_sync(0xFFFFFFFFu, sq, off);
    }
    if (lane == 0) ss[warp] = sq;
    __syncthreads();
    const f32 rms = rsqrtf((ss[0] + ss[1] + ss[2] + ss[3]) * (1.0f / static_cast<f32>(kDV)) + kEps);
    y_out[idx] = ov * rms * norm_w[j] * d_silu(z_in[idx]);
}

// CPU reference matching source/src/recurrent/gated_deltanet.cpp
static f32 h_silu(f32 x) { return x / (1.0f + std::exp(-x)); }
static f32 h_sig(f32 x) { return 1.0f / (1.0f + std::exp(-x)); }
static f32 h_sp(f32 x) { return (x > 20.0f) ? x : ((x < -20.0f) ? std::exp(x) : std::log1p(std::exp(x))); }

static void cpu_dn_step(
    const std::vector<f32>& qkv,
    const std::vector<f32>& conv_w,
    const std::vector<f32>& a_raw,
    const std::vector<f32>& b_raw,
    const std::vector<f32>& a_coeff,
    const std::vector<f32>& dt_bias,
    const std::vector<f32>& z_in,
    const std::vector<f32>& norm_w,
    std::vector<f32>& conv_state,
    std::vector<f32>& S,
    std::vector<f32>& y_out,
    int M) {
    std::vector<f32> cout(static_cast<size_t>(M) * kConvDim);
    for (int c = 0; c < kConvDim; ++c) {
        f32 h0 = conv_state[0 * kConvDim + c];
        f32 h1 = conv_state[1 * kConvDim + c];
        f32 h2 = conv_state[2 * kConvDim + c];
        for (int t = 0; t < M; ++t) {
            f32 cur = qkv[t * kConvDim + c];
            f32 acc = h0 * conv_w[c * 4 + 0] + h1 * conv_w[c * 4 + 1] + h2 * conv_w[c * 4 + 2] + cur * conv_w[c * 4 + 3];
            cout[t * kConvDim + c] = h_silu(acc);
            h0 = h1; h1 = h2; h2 = cur;
        }
        conv_state[0 * kConvDim + c] = h0;
        conv_state[1 * kConvDim + c] = h1;
        conv_state[2 * kConvDim + c] = h2;
    }
    for (int t = 0; t < M; ++t) {
        for (int hk = 0; hk < kHk; ++hk) {
            f32* q = cout.data() + t * kConvDim + hk * kDK;
            f32* k = cout.data() + t * kConvDim + kKeyDim + hk * kDK;
            f32 q2 = 0.0f, k2 = 0.0f;
            for (int j = 0; j < kDK; ++j) { q2 += q[j] * q[j]; k2 += k[j] * k[j]; }
            f32 qs = (1.0f / std::sqrt(static_cast<f32>(kDK))) / std::sqrt(q2 + kEps);
            f32 ks = 1.0f / std::sqrt(k2 + kEps);
            for (int j = 0; j < kDK; ++j) { q[j] *= qs; k[j] *= ks; }
        }
        for (int h = 0; h < kHv; ++h) {
            int hk = h % kHk;
            const f32* q = cout.data() + t * kConvDim + hk * kDK;
            const f32* k = cout.data() + t * kConvDim + kKeyDim + hk * kDK;
            const f32* v = cout.data() + t * kConvDim + 2 * kKeyDim + h * kDV;
            f32* Sh = S.data() + static_cast<size_t>(h) * kDK * kDV;
            f32 decay = std::exp(a_coeff[h] * h_sp(a_raw[t * kHv + h] + dt_bias[h]));
            f32 lr = h_sig(b_raw[t * kHv + h]);
            std::vector<f32> sk(kDV, 0.0f), o(kDV, 0.0f);
            for (int i = 0; i < kDK; ++i) {
                for (int j = 0; j < kDV; ++j) {
                    Sh[i * kDV + j] *= decay;
                    sk[j] += Sh[i * kDV + j] * k[i];
                }
            }
            for (int i = 0; i < kDK; ++i) {
                for (int j = 0; j < kDV; ++j) {
                    f32 delta = (v[j] - sk[j]) * lr;
                    Sh[i * kDV + j] += k[i] * delta;
                    o[j] += Sh[i * kDV + j] * q[i];
                }
            }
            f32 o2 = 0.0f;
            for (int j = 0; j < kDV; ++j) o2 += o[j] * o[j];
            f32 rms = 1.0f / std::sqrt(o2 / static_cast<f32>(kDV) + kEps);
            for (int j = 0; j < kDV; ++j) {
                size_t idx = static_cast<size_t>(t) * kValDim + h * kDV + j;
                y_out[idx] = o[j] * rms * norm_w[j] * h_silu(z_in[idx]);
            }
        }
    }
}

static f32 randf(uint64_t& seed) {
    seed = seed * 6364136223846793005ULL + 1442695040888963407ULL;
    return (static_cast<f32>((seed >> 33) & 0xFFFFFFu) / static_cast<f32>(0xFFFFFFu)) * 2.0f - 1.0f;
}

int main() {
    uint64_t rng = 0xC063ULL;
    const size_t s_elems = static_cast<size_t>(kHv) * kDK * kDV; // 524,288 floats = 2 MiB
    std::vector<f32> conv_w(kConvDim * 4), a_coeff(kHv), dt_bias(kHv), norm_w(kDV);
    for (auto& x : conv_w) x = randf(rng) * 0.2f;
    for (auto& x : a_coeff) x = -0.1f - 0.1f * std::fabs(randf(rng));
    for (auto& x : dt_bias) x = randf(rng) * 0.2f;
    for (auto& x : norm_w) x = 0.8f + 0.4f * std::fabs(randf(rng));

    std::vector<f32> h_cs(3 * kConvDim, 0.0f), h_S(s_elems, 0.0f);
    std::vector<f32> h_y_cpu(3 * kValDim), h_y_gpu(3 * kValDim);

    f32 *d_qkv, *d_cw, *d_cs0, *d_cs1, *d_co, *d_ar, *d_br, *d_ac, *d_db, *d_S0, *d_S1, *d_o, *d_z, *d_nw, *d_y;
    cudaMalloc(&d_qkv, 3 * kConvDim * 4);
    cudaMalloc(&d_cw, conv_w.size() * 4);
    cudaMalloc(&d_cs0, 3 * kConvDim * 4);
    cudaMalloc(&d_cs1, 3 * kConvDim * 4);
    cudaMalloc(&d_co, 3 * kConvDim * 4);
    cudaMalloc(&d_ar, 3 * kHv * 4);
    cudaMalloc(&d_br, 3 * kHv * 4);
    cudaMalloc(&d_ac, kHv * 4);
    cudaMalloc(&d_db, kHv * 4);
    cudaMalloc(&d_S0, s_elems * 4);
    cudaMalloc(&d_S1, s_elems * 4);
    cudaMalloc(&d_o, 3 * kValDim * 4);
    cudaMalloc(&d_z, 3 * kValDim * 4);
    cudaMalloc(&d_nw, kDV * 4);
    cudaMalloc(&d_y, 3 * kValDim * 4);

    cudaMemcpy(d_cw, conv_w.data(), conv_w.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_ac, a_coeff.data(), kHv * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_db, dt_bias.data(), kHv * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_nw, norm_w.data(), kDV * 4, cudaMemcpyHostToDevice);
    cudaMemset(d_cs0, 0, 3 * kConvDim * 4);
    cudaMemset(d_S0, 0, s_elems * 4);

    printf("DeltaNet C0 Verified: Hk=%d Hv=%d DK=%d DV=%d conv_dim=%d val_dim=%d state_bytes=%zu (%.2f MiB)\n",
           kHk, kHv, kDK, kDV, kConvDim, kValDim, s_elems * 4, (s_elems * 4.0) / (1024.0 * 1024.0));
    printf("Rollback 4-slot VRAM per layer: %.2f MiB (30 layers = %.1f MiB)\n",
           4.0 * (s_elems * 4.0) / (1024.0 * 1024.0), 30.0 * 4.0 * (s_elems * 4.0) / (1024.0 * 1024.0));

    // 100-step drift test (M=3 -> 300 tokens)
    f32 global_max_diff = 0.0f;
    f32 step1_diff = 0.0f, step100_diff = 0.0f;
    std::vector<f32> qkv(3 * kConvDim), ar(3 * kHv), br(3 * kHv), z(3 * kValDim);
    for (int step = 0; step < 100; ++step) {
        for (auto& x : qkv) x = randf(rng) * 0.5f;
        for (auto& x : ar) x = randf(rng) * 0.5f;
        for (auto& x : br) x = randf(rng) * 0.5f;
        for (auto& x : z) x = randf(rng) * 0.5f;

        cpu_dn_step(qkv, conv_w, ar, br, a_coeff, dt_bias, z, norm_w, h_cs, h_S, h_y_cpu, 3);

        cudaMemcpy(d_qkv, qkv.data(), qkv.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_ar, ar.data(), ar.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_br, br.data(), br.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_z, z.data(), z.size() * 4, cudaMemcpyHostToDevice);

        kernel_dn_conv_silu<<<kConvDim / 256, 256>>>(d_qkv, d_cw, d_cs0, d_cs1, d_co, 3);
        kernel_dn_qk_l2norm<<<dim3(kHk, 3), kDK>>>(d_co, 3);
        kernel_dn_recurrence<kDK, kDV><<<kHv, kDV>>>(d_co, d_ar, d_br, d_ac, d_db, d_S0, d_S1, d_o, 3);
        kernel_dn_gated_rmsnorm<<<dim3(kHv, 3), kDV>>>(d_o, d_z, d_nw, d_y, 3);
        std::swap(d_cs0, d_cs1);
        std::swap(d_S0, d_S1);

        cudaMemcpy(h_y_gpu.data(), d_y, h_y_gpu.size() * 4, cudaMemcpyDeviceToHost);
        f32 md = 0.0f;
        for (size_t i = 0; i < h_y_gpu.size(); ++i) {
            f32 d = std::fabs(h_y_gpu[i] - h_y_cpu[i]);
            if (d > md) md = d;
        }
        if (md > global_max_diff) global_max_diff = md;
        if (step == 0) step1_diff = md;
        if (step == 99) step100_diff = md;
    }
    printf("100-Step Drift Test (M=3, 300 tokens): step1_max_diff=%.3e step100_max_diff=%.3e global_max_diff=%.3e\n",
           step1_diff, step100_diff, global_max_diff);

    // Timing M=1 and M=3 (1000 iterations, CUDA events)
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    for (int M : {1, 3}) {
        // Warmup
        for (int i = 0; i < 20; ++i) {
            kernel_dn_conv_silu<<<kConvDim / 256, 256>>>(d_qkv, d_cw, d_cs0, d_cs1, d_co, M);
            kernel_dn_qk_l2norm<<<dim3(kHk, M), kDK>>>(d_co, M);
            kernel_dn_recurrence<kDK, kDV><<<kHv, kDV>>>(d_co, d_ar, d_br, d_ac, d_db, d_S0, d_S1, d_o, M);
            kernel_dn_gated_rmsnorm<<<dim3(kHv, M), kDV>>>(d_o, d_z, d_nw, d_y, M);
        }
        cudaDeviceSynchronize();
        cudaEventRecord(e0);
        for (int i = 0; i < 500; ++i) {
            kernel_dn_conv_silu<<<kConvDim / 256, 256>>>(d_qkv, d_cw, d_cs0, d_cs1, d_co, M);
            kernel_dn_qk_l2norm<<<dim3(kHk, M), kDK>>>(d_co, M);
            kernel_dn_recurrence<kDK, kDV><<<kHv, kDV>>>(d_co, d_ar, d_br, d_ac, d_db, d_S0, d_S1, d_o, M);
            kernel_dn_gated_rmsnorm<<<dim3(kHv, M), kDV>>>(d_o, d_z, d_nw, d_y, M);
        }
        cudaEventRecord(e1);
        cudaEventSynchronize(e1);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, e0, e1);
        printf("GPU DeltaNet K3+K4+K5+K6 (M=%d): %.4f ms/layer (30 layers = %.2f ms/round)\n",
               M, ms / 500.0f, (ms / 500.0f) * 30.0f);
    }

    return (global_max_diff < 1e-4f) ? 0 : 1;
}
