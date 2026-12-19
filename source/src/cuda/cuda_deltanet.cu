#include "wininfer/cuda/cuda_deltanet.hpp"
#include "wininfer/cuda/cuda_backend.hpp"

#ifdef WININFER_ENABLE_CUDA

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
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

    f32* sv[4] = {state_v0, state_v1, state_v2, state_v3};
    for (u32 t = 0; t < M; ++t) {
        const f32 cur = qkv_gate_in[static_cast<u64>(t) * qkv_stride + c];
        const f32 acc = h0 * w0 + h1 * w1 + h2 * w2 + cur * w3;
        conv_out[static_cast<u64>(t) * conv_dim + c] = d_silu(acc);
        h0 = h1;
        h1 = h2;
        h2 = cur;
        if (sv[t] != nullptr) {
            sv[t][0u * conv_dim + c] = h0;
            sv[t][1u * conv_dim + c] = h1;
            sv[t][2u * conv_dim + c] = h2;
        }
    }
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

// K5: Gated DeltaNet recurrence — EXACT CPU spec: hk = h % Hk, ba = [beta[0..Hv], alpha[Hv..2*Hv]]
template <int DK, int DV>
__global__ __launch_bounds__(DV)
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
    const u32 h = blockIdx.x;
    const u32 j = threadIdx.x;
    const u32 hk = h % hk_count; // Exact C003/CPU cyclic head-repeat rule!

    const u64 h_off = static_cast<u64>(h) * DK * DV;
    f32 s[DK];
#pragma unroll
    for (int i = 0; i < DK; ++i) {
        s[i] = S_in[h_off + i * DV + j];
    }

    __shared__ f32 sk[DK];
    __shared__ f32 sq[DK];

    const f32 ac = __ldg(&a_coeff[h]);
    const f32 db = __ldg(&dt_bias[h]);
    f32* sv[4] = {S_v0, S_v1, S_v2, S_v3};

    for (u32 t = 0; t < M; ++t) {
        const f32* base = conv_out + static_cast<u64>(t) * conv_dim;
        __syncthreads();
        sq[j] = base[hk * DK + j];
        sk[j] = base[key_dim + hk * DK + j];
        __syncthreads();

        const f32* bam = ba_in + static_cast<u64>(t) * (2u * hv_count);
        const f32 lr = d_sigmoid(bam[h]);
        const f32 decay = expf(ac * d_softplus(bam[hv_count + h] + db));

        f32 kv = 0.0f;
#pragma unroll
        for (int i = 0; i < DK; ++i) {
            s[i] *= decay;
            kv = fmaf(s[i], sk[i], kv);
        }
        const f32 vh = base[2u * key_dim + h * DV + j];
        const f32 delta = (vh - kv) * lr;
        f32 out = 0.0f;
#pragma unroll
        for (int i = 0; i < DK; ++i) {
            s[i] = fmaf(sk[i], delta, s[i]);
            out = fmaf(s[i], sq[i], out);
        }
        o_out[static_cast<u64>(t) * val_dim + h * DV + j] = out;
        if (sv[t] != nullptr) {
#pragma unroll
            for (int i = 0; i < DK; ++i) {
                sv[t][h_off + i * DV + j] = s[i];
            }
        }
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

    bool ok = true;
    ok = ok && (cudaMalloc(&d_x_, x_bytes) == cudaSuccess);
    ok = ok && (cudaMalloc(&d_ba_, ba_bytes) == cudaSuccess);
    ok = ok && (cudaMalloc(&d_qkv_gate_out_, qg_bytes) == cudaSuccess);
    ok = ok && (cudaMalloc(&d_conv_out_, co_bytes) == cudaSuccess);
    ok = ok && (cudaMalloc(&d_o_, v_bytes) == cudaSuccess);
    ok = ok && (cudaMalloc(&d_ssm_in_, v_bytes) == cudaSuccess);
    ok = ok && (cudaMalloc(&d_y_, x_bytes) == cudaSuccess);
    ok = ok && (cudaMallocHost(&h_x_pinned_, x_bytes) == cudaSuccess);
    ok = ok && (cudaMallocHost(&h_ba_pinned_, ba_bytes) == cudaSuccess);
    ok = ok && (cudaMallocHost(&h_y_pinned_, x_bytes) == cudaSuccess);
    if (!ok) {
        shutdown();
        return false;
    }
    allocated_bytes_ = x_bytes * 2u + ba_bytes + qg_bytes + co_bytes + v_bytes * 2u;

    layers_.resize(num_layers_);
    for (u32 i = 0; i < num_layers_; ++i) {
        for (u32 s = 0; s < kPoolSlots; ++s) {
            if (cudaMalloc(&layers_[i].d_S_pool[s], s_bytes) != cudaSuccess ||
                cudaMalloc(&layers_[i].d_conv_pool[s], c_bytes) != cudaSuccess) {
                shutdown();
                return false;
            }
            cudaMemsetAsync(layers_[i].d_S_pool[s], 0, s_bytes, st);
            cudaMemsetAsync(layers_[i].d_conv_pool[s], 0, c_bytes, st);
            allocated_bytes_ += s_bytes + c_bytes;
        }
    }
    cudaStreamSynchronize(st);
    initialized_ = true;
    return true;
}

void GpuDeltaNet::shutdown() {
    for (auto& l : layers_) {
        if (l.d_qkv_gate) cudaFree(l.d_qkv_gate);
        if (l.d_ssm_out) cudaFree(l.d_ssm_out);
        if (l.d_conv_w) cudaFree(l.d_conv_w);
        if (l.d_a_coeff) cudaFree(l.d_a_coeff);
        if (l.d_dt_bias) cudaFree(l.d_dt_bias);
        if (l.d_norm_w) cudaFree(l.d_norm_w);
        for (u32 s = 0; s < kPoolSlots; ++s) {
            if (l.d_S_pool[s]) cudaFree(l.d_S_pool[s]);
            if (l.d_conv_pool[s]) cudaFree(l.d_conv_pool[s]);
            for (u32 m = 0; m < kMaxBatchM; ++m) {
                if (l.graphs[m][s]) {
                    cudaGraphExecDestroy(static_cast<cudaGraphExec_t>(l.graphs[m][s]));
                    l.graphs[m][s] = nullptr;
                }
            }
        }
    }
    layers_.clear();
    if (d_x_) cudaFree(d_x_);
    if (d_ba_) cudaFree(d_ba_);
    if (d_qkv_gate_out_) cudaFree(d_qkv_gate_out_);
    if (d_conv_out_) cudaFree(d_conv_out_);
    if (d_o_) cudaFree(d_o_);
    if (d_ssm_in_) cudaFree(d_ssm_in_);
    if (d_y_) cudaFree(d_y_);
    if (h_x_pinned_) cudaFreeHost(h_x_pinned_);
    if (h_ba_pinned_) cudaFreeHost(h_ba_pinned_);
    if (h_y_pinned_) cudaFreeHost(h_y_pinned_);
    if (ev_done_) cudaEventDestroy(static_cast<cudaEvent_t>(ev_done_));
    if (stream_) cudaStreamDestroy(static_cast<cudaStream_t>(stream_));
    d_x_ = d_ba_ = d_qkv_gate_out_ = d_conv_out_ = d_o_ = d_ssm_in_ = d_y_ = nullptr;
    h_x_pinned_ = h_ba_pinned_ = h_y_pinned_ = nullptr;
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
                               const f32* norm_weight_f32) {
    if (!initialized_ || dn_idx >= num_layers_) return false;
    auto& l = layers_[dn_idx];
    cudaStream_t st = static_cast<cudaStream_t>(stream_);

    const u64 cw_bytes = static_cast<u64>(conv_dim_) * 4u * sizeof(f32);
    const u64 hv_bytes = static_cast<u64>(hv_) * sizeof(f32);
    const u64 nw_bytes = static_cast<u64>(dv_) * sizeof(f32);

    bool ok = true;
    ok = ok && (cudaMalloc(&l.d_qkv_gate, qkv_gate_bytes) == cudaSuccess);
    ok = ok && (cudaMalloc(&l.d_ssm_out, ssm_out_bytes) == cudaSuccess);
    ok = ok && (cudaMalloc(&l.d_conv_w, cw_bytes) == cudaSuccess);
    ok = ok && (cudaMalloc(&l.d_a_coeff, hv_bytes) == cudaSuccess);
    ok = ok && (cudaMalloc(&l.d_dt_bias, hv_bytes) == cudaSuccess);
    ok = ok && (cudaMalloc(&l.d_norm_w, nw_bytes) == cudaSuccess);
    if (!ok) return false;

    ok = ok && (cudaMemcpyAsync(l.d_qkv_gate, qkv_gate_q80, qkv_gate_bytes, cudaMemcpyHostToDevice, st) == cudaSuccess);
    ok = ok && (cudaMemcpyAsync(l.d_ssm_out, ssm_out_q80, ssm_out_bytes, cudaMemcpyHostToDevice, st) == cudaSuccess);
    ok = ok && (cudaMemcpyAsync(l.d_conv_w, conv_weight_f32, cw_bytes, cudaMemcpyHostToDevice, st) == cudaSuccess);
    ok = ok && (cudaMemcpyAsync(l.d_a_coeff, a_coeff_f32, hv_bytes, cudaMemcpyHostToDevice, st) == cudaSuccess);
    ok = ok && (cudaMemcpyAsync(l.d_dt_bias, dt_bias_f32, hv_bytes, cudaMemcpyHostToDevice, st) == cudaSuccess);
    ok = ok && (cudaMemcpyAsync(l.d_norm_w, norm_weight_f32, nw_bytes, cudaMemcpyHostToDevice, st) == cudaSuccess);
    cudaStreamSynchronize(st);
    allocated_bytes_ += qkv_gate_bytes + ssm_out_bytes + cw_bytes + hv_bytes * 2u + nw_bytes;
    return ok;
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
    auto& l = layers_[dn_idx];
    cudaStream_t st = static_cast<cudaStream_t>(stream_);
    cudaEvent_t ev = static_cast<cudaEvent_t>(ev_done_);

    const u64 x_bytes = static_cast<u64>(batch_m) * hs_ * sizeof(f32);
    const u64 ba_bytes = static_cast<u64>(batch_m) * 2u * hv_ * sizeof(f32);
    std::memcpy(h_x_pinned_, host_x_norm, static_cast<size_t>(x_bytes));
    std::memcpy(h_ba_pinned_, host_beta_alpha, static_cast<size_t>(ba_bytes));

    const u32 cur = l.cur_slot;
    const u32 qkv_stride = conv_dim_ + val_dim_;
    cudaError_t err = cudaSuccess;

    auto enqueue_body = [&]() -> bool {
        cudaMemcpyAsync(d_x_, h_x_pinned_, x_bytes, cudaMemcpyHostToDevice, st);
        cudaMemcpyAsync(d_ba_, h_ba_pinned_, ba_bytes, cudaMemcpyHostToDevice, st);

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

        // K5: Gated DeltaNet recurrence (exact cyclic hk = h % Hk)
        dn_recurrence_pool_kernel<128, 128><<<hv_, dv_, 0, st>>>(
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
    cudaEventRecord(ev, st);

    // Low-latency spin-poll with fallback
    for (int spin = 0; spin < 65536; ++spin) {
        err = cudaEventQuery(ev);
        if (err == cudaSuccess) {
            std::memcpy(host_y_out, h_y_pinned_, static_cast<size_t>(x_bytes));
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
    std::memcpy(host_y_out, h_y_pinned_, static_cast<size_t>(x_bytes));
    return true;
}

void GpuDeltaNet::commit(u32 accepted_drafts) {
    for (auto& l : layers_) {
        l.cur_slot = (l.cur_slot + 1u + accepted_drafts) & (kPoolSlots - 1u);
    }
}

} // namespace wininfer::cuda

#endif // WININFER_ENABLE_CUDA
