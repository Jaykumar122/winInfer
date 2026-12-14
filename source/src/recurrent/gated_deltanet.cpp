// Owner: Agent D (Qwen4 Architecture and MoE)

#include "wininfer/recurrent/gated_deltanet.hpp"

#include "wininfer/cpu/ops_avx2.hpp"
#include "wininfer/cpu/ops_ref.hpp"

#include <immintrin.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>

namespace wininfer::recurrent {

namespace {

inline f32 silu_scalar(f32 x) noexcept {
    return x / (1.0f + std::exp(-x));
}

inline f32 sigmoid_scalar(f32 x) noexcept {
    return 1.0f / (1.0f + std::exp(-x));
}

inline f32 softplus_scalar(f32 x) noexcept {
    if (x > 20.0f) {
        return x;
    }
    if (x < -20.0f) {
        return std::exp(x);
    }
    return std::log1p(std::exp(x));
}

inline f32 hsum_ps(__m256 v) noexcept {
    const __m128 lo = _mm256_castps256_ps128(v);
    const __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 sum = _mm_add_ps(lo, hi);
    sum = _mm_hadd_ps(sum, sum);
    sum = _mm_hadd_ps(sum, sum);
    return _mm_cvtss_f32(sum);
}

void l2_normalize_avx2(f32* vec, u32 dim, f32 eps, f32 scale) noexcept {
    __m256 acc = _mm256_setzero_ps();
    u32 i = 0;
    for (; i + 8 <= dim; i += 8) {
        const __m256 v = _mm256_loadu_ps(vec + i);
        acc = _mm256_fmadd_ps(v, v, acc);
    }
    f32 sum_sq = hsum_ps(acc);
    for (; i < dim; ++i) {
        sum_sq += vec[i] * vec[i];
    }

    const f32 inv_norm = scale / std::sqrt(sum_sq + eps);
    const __m256 v_inv = _mm256_set1_ps(inv_norm);
    i = 0;
    for (; i + 8 <= dim; i += 8) {
        const __m256 v = _mm256_loadu_ps(vec + i);
        _mm256_storeu_ps(vec + i, _mm256_mul_ps(v, v_inv));
    }
    for (; i < dim; ++i) {
        vec[i] *= inv_norm;
    }
}

inline f32 dot_f32_avx2(const f32* a, const f32* b, u32 dim) noexcept {
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    u32 i = 0;
    for (; i + 16u <= dim; i += 16u) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8u), _mm256_loadu_ps(b + i + 8u), acc1);
    }
    acc0 = _mm256_add_ps(acc0, acc1);
    for (; i + 8u <= dim; i += 8u) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
    }
    f32 sum = hsum_ps(acc0);
    for (; i < dim; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

void process_conv_and_qk_norm_simd(
    DeltaNetLayerState& state,
    const DeltaNetParams& params,
    const f32* qkv_in) noexcept {
    const u32 conv_dim = params.conv_dim();
    const u32 kernel_dim = params.conv_kernel_dim;
    const u32 key_dim = params.key_dim();

    f32* write_slot = state.conv_buffer.data() + static_cast<u64>(state.conv_pos) * conv_dim;
    std::memcpy(write_slot, qkv_in, static_cast<u64>(conv_dim) * sizeof(f32));

    f32* conv_out = state.conv_out_scratch.data();

    if (kernel_dim == 4u) {
        const f32* slot0 = state.conv_buffer.data() + static_cast<u64>((state.conv_pos + 1u) & 3u) * conv_dim;
        const f32* slot1 = state.conv_buffer.data() + static_cast<u64>((state.conv_pos + 2u) & 3u) * conv_dim;
        const f32* slot2 = state.conv_buffer.data() + static_cast<u64>((state.conv_pos + 3u) & 3u) * conv_dim;
        const f32* slot3 = write_slot;
        const f32* w = params.conv1d_weight;
        const f32* bias = params.conv1d_bias;

        u32 c = 0;
        for (; c + 8u <= conv_dim; c += 8u) {
            const __m128 lo0 = _mm_loadu_ps(w + static_cast<u64>(c + 0u) * 4u);
            const __m128 lo1 = _mm_loadu_ps(w + static_cast<u64>(c + 1u) * 4u);
            const __m128 lo2 = _mm_loadu_ps(w + static_cast<u64>(c + 2u) * 4u);
            const __m128 lo3 = _mm_loadu_ps(w + static_cast<u64>(c + 3u) * 4u);
            const __m128 hi0 = _mm_loadu_ps(w + static_cast<u64>(c + 4u) * 4u);
            const __m128 hi1 = _mm_loadu_ps(w + static_cast<u64>(c + 5u) * 4u);
            const __m128 hi2 = _mm_loadu_ps(w + static_cast<u64>(c + 6u) * 4u);
            const __m128 hi3 = _mm_loadu_ps(w + static_cast<u64>(c + 7u) * 4u);

            const __m256 a0 = _mm256_insertf128_ps(_mm256_castps128_ps256(lo0), hi0, 1);
            const __m256 a1 = _mm256_insertf128_ps(_mm256_castps128_ps256(lo1), hi1, 1);
            const __m256 a2 = _mm256_insertf128_ps(_mm256_castps128_ps256(lo2), hi2, 1);
            const __m256 a3 = _mm256_insertf128_ps(_mm256_castps128_ps256(lo3), hi3, 1);

            const __m256 t0 = _mm256_unpacklo_ps(a0, a1);
            const __m256 t1 = _mm256_unpackhi_ps(a0, a1);
            const __m256 t2 = _mm256_unpacklo_ps(a2, a3);
            const __m256 t3 = _mm256_unpackhi_ps(a2, a3);

            const __m256 w_tap0 = _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(1, 0, 1, 0));
            const __m256 w_tap1 = _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(3, 2, 3, 2));
            const __m256 w_tap2 = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(1, 0, 1, 0));
            const __m256 w_tap3 = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(3, 2, 3, 2));

            __m256 acc = (bias != nullptr) ? _mm256_loadu_ps(bias + c) : _mm256_setzero_ps();
            acc = _mm256_fmadd_ps(_mm256_loadu_ps(slot0 + c), w_tap0, acc);
            acc = _mm256_fmadd_ps(_mm256_loadu_ps(slot1 + c), w_tap1, acc);
            acc = _mm256_fmadd_ps(_mm256_loadu_ps(slot2 + c), w_tap2, acc);
            acc = _mm256_fmadd_ps(_mm256_loadu_ps(slot3 + c), w_tap3, acc);
            _mm256_storeu_ps(conv_out + c, acc);
        }
        for (; c < conv_dim; ++c) {
            const f32* wc = w + static_cast<u64>(c) * 4u;
            f32 acc = (bias != nullptr) ? bias[c] : 0.0f;
            acc += slot0[c] * wc[0] + slot1[c] * wc[1] + slot2[c] * wc[2] + slot3[c] * wc[3];
            conv_out[c] = acc;
        }
    } else {
        for (u32 c = 0; c < conv_dim; ++c) {
            f32 acc = (params.conv1d_bias != nullptr) ? params.conv1d_bias[c] : 0.0f;
            const f32* w_c = params.conv1d_weight + static_cast<u64>(c) * kernel_dim;
            for (u32 k = 0; k < kernel_dim; ++k) {
                const u32 slot_idx = (state.conv_pos + 1u + k) % kernel_dim;
                acc += state.conv_buffer[static_cast<u64>(slot_idx) * conv_dim + c] * w_c[k];
            }
            conv_out[c] = acc;
        }
    }

    cpu::fast_silu_inplace_avx2(conv_out, conv_dim);

    state.conv_pos = (state.conv_pos + 1u) % kernel_dim;

    f32* q_ptr = conv_out;
    f32* k_ptr = conv_out + key_dim;
    const f32 q_scale = 1.0f / std::sqrt(static_cast<f32>(params.key_head_dim));
    for (u32 hk = 0; hk < params.num_key_heads; ++hk) {
        l2_normalize_avx2(
            q_ptr + static_cast<u64>(hk) * params.key_head_dim,
            params.key_head_dim,
            params.rms_norm_eps,
            q_scale);
        l2_normalize_avx2(
            k_ptr + static_cast<u64>(hk) * params.key_head_dim,
            params.key_head_dim,
            params.rms_norm_eps,
            1.0f);
    }
}

void process_conv_and_qk_norm(
    DeltaNetLayerState& state,
    const DeltaNetParams& params,
    const f32* qkv_in) noexcept {
    const u32 conv_dim = params.conv_dim();
    const u32 kernel_dim = params.conv_kernel_dim;
    const u32 key_dim = params.key_dim();

    f32* write_slot = state.conv_buffer.data() + static_cast<u64>(state.conv_pos) * conv_dim;
    std::memcpy(write_slot, qkv_in, static_cast<u64>(conv_dim) * sizeof(f32));

    f32* conv_out = state.conv_out_scratch.data();

    if (kernel_dim == 4) {
        const f32* slot0 = state.conv_buffer.data() + static_cast<u64>((state.conv_pos + 1u) & 3u) * conv_dim;
        const f32* slot1 = state.conv_buffer.data() + static_cast<u64>((state.conv_pos + 2u) & 3u) * conv_dim;
        const f32* slot2 = state.conv_buffer.data() + static_cast<u64>((state.conv_pos + 3u) & 3u) * conv_dim;
        const f32* slot3 = write_slot;
        const f32* w = params.conv1d_weight;
        const f32* bias = params.conv1d_bias;

        u32 c = 0;
        for (; c + 4u <= conv_dim; c += 4u) {
            if (c + 32u < conv_dim) {
                _mm_prefetch(reinterpret_cast<const char*>(w + static_cast<u64>(c + 32u) * 4u), _MM_HINT_T0);
            }
            const f32* w0 = w + static_cast<u64>(c + 0u) * 4u;
            const f32* w1 = w + static_cast<u64>(c + 1u) * 4u;
            const f32* w2 = w + static_cast<u64>(c + 2u) * 4u;
            const f32* w3 = w + static_cast<u64>(c + 3u) * 4u;

            const f32 b0 = (bias != nullptr) ? bias[c + 0u] : 0.0f;
            const f32 b1 = (bias != nullptr) ? bias[c + 1u] : 0.0f;
            const f32 b2 = (bias != nullptr) ? bias[c + 2u] : 0.0f;
            const f32 b3 = (bias != nullptr) ? bias[c + 3u] : 0.0f;

            const f32 acc0 = b0 + slot0[c + 0u] * w0[0] + slot1[c + 0u] * w0[1] + slot2[c + 0u] * w0[2] + slot3[c + 0u] * w0[3];
            const f32 acc1 = b1 + slot0[c + 1u] * w1[0] + slot1[c + 1u] * w1[1] + slot2[c + 1u] * w1[2] + slot3[c + 1u] * w1[3];
            const f32 acc2 = b2 + slot0[c + 2u] * w2[0] + slot1[c + 2u] * w2[1] + slot2[c + 2u] * w2[2] + slot3[c + 2u] * w2[3];
            const f32 acc3 = b3 + slot0[c + 3u] * w3[0] + slot1[c + 3u] * w3[1] + slot2[c + 3u] * w3[2] + slot3[c + 3u] * w3[3];

            conv_out[c + 0u] = silu_scalar(acc0);
            conv_out[c + 1u] = silu_scalar(acc1);
            conv_out[c + 2u] = silu_scalar(acc2);
            conv_out[c + 3u] = silu_scalar(acc3);
        }
        for (; c < conv_dim; ++c) {
            const f32* wc = w + static_cast<u64>(c) * 4u;
            f32 acc = (bias != nullptr) ? bias[c] : 0.0f;
            acc += slot0[c] * wc[0] + slot1[c] * wc[1] + slot2[c] * wc[2] + slot3[c] * wc[3];
            conv_out[c] = silu_scalar(acc);
        }
    } else {
        for (u32 c = 0; c < conv_dim; ++c) {
            f32 acc = (params.conv1d_bias != nullptr) ? params.conv1d_bias[c] : 0.0f;
            const f32* w_c = params.conv1d_weight + static_cast<u64>(c) * kernel_dim;
            for (u32 k = 0; k < kernel_dim; ++k) {
                const u32 slot_idx = (state.conv_pos + 1u + k) % kernel_dim;
                acc += state.conv_buffer[static_cast<u64>(slot_idx) * conv_dim + c] * w_c[k];
            }
            conv_out[c] = silu_scalar(acc);
        }
    }

    state.conv_pos = (state.conv_pos + 1u) % kernel_dim;

    f32* q_ptr = conv_out;
    f32* k_ptr = conv_out + key_dim;
    const f32 q_scale = 1.0f / std::sqrt(static_cast<f32>(params.key_head_dim));
    for (u32 hk = 0; hk < params.num_key_heads; ++hk) {
        l2_normalize_avx2(
            q_ptr + static_cast<u64>(hk) * params.key_head_dim,
            params.key_head_dim,
            params.rms_norm_eps,
            q_scale);
        l2_normalize_avx2(
            k_ptr + static_cast<u64>(hk) * params.key_head_dim,
            params.key_head_dim,
            params.rms_norm_eps,
            1.0f);
    }
}

void process_value_head_avx2_qkv(
    DeltaNetLayerState& state,
    const DeltaNetParams& params,
    u32 hv,
    const f32* q_ptr,
    const f32* k_ptr,
    const f32* v_ptr,
    const f32* alpha_in,
    const f32* beta_in,
    const f32* z_gate,
    f32* out_val) noexcept {
    const u32 k_dim = params.key_head_dim;
    const u32 v_dim = params.value_head_dim;

    const u32 hk = hv % params.num_key_heads;
    const f32* q_h = q_ptr + static_cast<u64>(hk) * k_dim;
    const f32* k_h = k_ptr + static_cast<u64>(hk) * k_dim;
    const f32* v_h = v_ptr + static_cast<u64>(hv) * v_dim;
    f32* s_mat = state.head_state(hv);

    f32* sk_buf = state.sk_scratch.data() + static_cast<u64>(hv) * v_dim;
    f32* delta_buf = state.delta_scratch.data() + static_cast<u64>(hv) * v_dim;
    f32* o_buf = state.o_scratch.data() + static_cast<u64>(hv) * v_dim;

    const f32 a_coeff = params.a_is_precomputed_neg_exp
        ? params.a_log[hv]
        : -std::exp(params.a_log[hv]);
    const f32 g = a_coeff * softplus_scalar(alpha_in[hv] + params.dt_bias[hv]);
    const f32 decay = std::exp(g);
    const f32 lr = sigmoid_scalar(beta_in[hv]);

    std::memset(sk_buf, 0, static_cast<u64>(v_dim) * sizeof(f32));
    std::memset(o_buf, 0, static_cast<u64>(v_dim) * sizeof(f32));

    const __m256 v_decay = _mm256_set1_ps(decay);
    const __m256 v_lr = _mm256_set1_ps(lr);

    // Pass 1: S = decay * S, sk = S^T * k
    for (u32 i = 0; i < k_dim; ++i) {
        f32* s_row = s_mat + static_cast<u64>(i) * v_dim;
        const f32 ki = k_h[i];
        const __m256 v_ki = _mm256_set1_ps(ki);

        u32 j = 0;
        for (; j + 8 <= v_dim; j += 8) {
            const __m256 s_vec = _mm256_loadu_ps(s_row + j);
            const __m256 decayed = _mm256_mul_ps(s_vec, v_decay);
            _mm256_storeu_ps(s_row + j, decayed);
            const __m256 sk_vec = _mm256_loadu_ps(sk_buf + j);
            _mm256_storeu_ps(sk_buf + j, _mm256_fmadd_ps(decayed, v_ki, sk_vec));
        }
        for (; j < v_dim; ++j) {
            const f32 decayed = s_row[j] * decay;
            s_row[j] = decayed;
            sk_buf[j] += decayed * ki;
        }
    }

    // delta = lr * (v - sk)
    {
        u32 j = 0;
        for (; j + 8 <= v_dim; j += 8) {
            const __m256 vv = _mm256_loadu_ps(v_h + j);
            const __m256 vsk = _mm256_loadu_ps(sk_buf + j);
            _mm256_storeu_ps(delta_buf + j, _mm256_mul_ps(v_lr, _mm256_sub_ps(vv, vsk)));
        }
        for (; j < v_dim; ++j) {
            delta_buf[j] = lr * (v_h[j] - sk_buf[j]);
        }
    }

    // Pass 2: S += k * delta^T, o = S^T * q
    for (u32 i = 0; i < k_dim; ++i) {
        f32* s_row = s_mat + static_cast<u64>(i) * v_dim;
        const f32 ki = k_h[i];
        const f32 qi = q_h[i];
        const __m256 v_ki = _mm256_set1_ps(ki);
        const __m256 v_qi = _mm256_set1_ps(qi);

        u32 j = 0;
        for (; j + 8 <= v_dim; j += 8) {
            const __m256 s_vec = _mm256_loadu_ps(s_row + j);
            const __m256 d_vec = _mm256_loadu_ps(delta_buf + j);
            const __m256 updated = _mm256_fmadd_ps(v_ki, d_vec, s_vec);
            _mm256_storeu_ps(s_row + j, updated);
            const __m256 o_vec = _mm256_loadu_ps(o_buf + j);
            _mm256_storeu_ps(o_buf + j, _mm256_fmadd_ps(updated, v_qi, o_vec));
        }
        for (; j < v_dim; ++j) {
            const f32 updated = s_row[j] + ki * delta_buf[j];
            s_row[j] = updated;
            o_buf[j] += updated * qi;
        }
    }

    // Per-head RMSNorm + optional output gate
    f32* out_h = out_val + static_cast<u64>(hv) * v_dim;
    cpu::rmsnorm_avx2(o_buf, params.norm_weight, out_h, v_dim, params.rms_norm_eps);

    if (z_gate != nullptr) {
        const f32* z_h = z_gate + static_cast<u64>(hv) * v_dim;
        if (params.gate_is_sigmoid) {
            cpu::sigmoid_mul_inplace_avx2(out_h, z_h, v_dim);
        } else {
            cpu::swiglu_avx2(z_h, out_h, out_h, v_dim);
        }
    }
}

void process_value_head_avx2(
    DeltaNetLayerState& state,
    const DeltaNetParams& params,
    u32 hv,
    const f32* alpha_in,
    const f32* beta_in,
    const f32* z_gate,
    f32* out_val) noexcept {
    const u32 key_dim = params.key_dim();
    const f32* q_ptr = state.conv_out_scratch.data();
    const f32* k_ptr = q_ptr + key_dim;
    const f32* v_ptr = q_ptr + 2u * key_dim;
    process_value_head_avx2_qkv(
        state,
        params,
        hv,
        q_ptr,
        k_ptr,
        v_ptr,
        alpha_in,
        beta_in,
        z_gate,
        out_val);
}

constexpr u32 kMaxChunkSize = 32u;
constexpr u32 kStackHeadDim = 128u;

void process_value_head_chunked_avx2(
    DeltaNetLayerState& state,
    const DeltaNetParams& params,
    u32 hv,
    u32 batch_m,
    u32 eff_chunk,
    const f32* beta_alpha_batch,
    f32* out_batch) noexcept {
    const u32 d_k = params.key_head_dim;
    const u32 d_v = params.value_head_dim;
    const u32 hk = hv % params.num_key_heads;
    const u32 n_v_heads = params.num_value_heads;
    const u32 k_stride = params.key_dim();
    const u32 v_stride = params.value_dim();
    const u32 ba_stride = 2u * n_v_heads;

    const f32 a_coeff = params.a_is_precomputed_neg_exp
        ? params.a_log[hv]
        : -std::exp(params.a_log[hv]);
    const f32 dt_b = params.dt_bias[hv];
    f32* s_mat = state.head_state(hv);

    // Local L1/L2 chunk buffers: <= 42 KB when d_v <= 128 and eff_chunk <= 32.
    f32 g_step[kMaxChunkSize];
    f32 Gamma[kMaxChunkSize];
    f32 beta[kMaxChunkSize];
    f32 M[kMaxChunkSize * kMaxChunkSize];
    f32 A[kMaxChunkSize * kMaxChunkSize];
    f32 pk_stack[kMaxChunkSize * kStackHeadDim];
    f32 pq_stack[kMaxChunkSize * kStackHeadDim];

    std::vector<f32> pk_heap;
    std::vector<f32> pq_heap;
    f32* pk_buf = pk_stack;
    f32* pq_buf = pq_stack;
    if (d_v > kStackHeadDim) {
        const std::size_t need = static_cast<std::size_t>(eff_chunk) * d_v;
        pk_heap.resize(need);
        pq_heap.resize(need);
        pk_buf = pk_heap.data();
        pq_buf = pq_heap.data();
    }

    for (u32 c0 = 0; c0 < batch_m; c0 += eff_chunk) {
        const u32 cur_c = std::min(eff_chunk, batch_m - c0);

        const f32* q_base = state.batch_q_scratch.data() + static_cast<u64>(c0) * k_stride + static_cast<u64>(hk) * d_k;
        const f32* k_base = state.batch_k_scratch.data() + static_cast<u64>(c0) * k_stride + static_cast<u64>(hk) * d_k;
        const f32* v_base = state.batch_v_scratch.data() + static_cast<u64>(c0) * v_stride + static_cast<u64>(hv) * d_v;
        const f32* z_base = state.batch_z_scratch.data() + static_cast<u64>(c0) * v_stride + static_cast<u64>(hv) * d_v;
        f32* out_base = out_batch + static_cast<u64>(c0) * v_stride + static_cast<u64>(hv) * d_v;

        // 1. Compute g_t, gamma_t, beta_t and cumulative decay Gamma_t
        f32 g_sum = 0.0f;
        for (u32 t = 0; t < cur_c; ++t) {
            const f32* bam = beta_alpha_batch + static_cast<u64>(c0 + t) * ba_stride;
            const f32 g_t = a_coeff * softplus_scalar(bam[n_v_heads + hv] + dt_b);
            g_step[t] = g_t;
            g_sum += g_t;
            Gamma[t] = std::exp(g_sum);
            beta[t] = sigmoid_scalar(bam[hv]);
        }

        // 2. Lower-triangular M and A using incremental log-decay sum_{j=i+1}^t g_j (no cancellation)
        for (u32 t = 0; t < cur_c; ++t) {
            const f32* kt = k_base + static_cast<u64>(t) * k_stride;
            const f32* qt = q_base + static_cast<u64>(t) * k_stride;
            const f32 bt = beta[t];
            f32 log_decay = 0.0f;
            for (u32 i = t; i-- > 0;) {
                log_decay += g_step[i + 1u];
                const f32 gamma_ti = std::exp(log_decay);
                const f32* ki = k_base + static_cast<u64>(i) * k_stride;
                M[t * cur_c + i] = bt * gamma_ti * dot_f32_avx2(kt, ki, d_k);
                A[t * cur_c + i] = gamma_ti * dot_f32_avx2(qt, ki, d_k);
            }
            M[t * cur_c + t] = 1.0f;
            A[t * cur_c + t] = dot_f32_avx2(qt, kt, d_k);
        }

        // 3. P_K = K * S_0 and P_Q = Q * S_0 in ONE single read pass over S_0
        const std::size_t chunk_v_elems = static_cast<std::size_t>(cur_c) * d_v;
        std::memset(pk_buf, 0, chunk_v_elems * sizeof(f32));
        std::memset(pq_buf, 0, chunk_v_elems * sizeof(f32));

        for (u32 r = 0; r < d_k; ++r) {
            const f32* s_row = s_mat + static_cast<u64>(r) * d_v;
            u32 j = 0;
            for (; j + 8u <= d_v; j += 8u) {
                const __m256 s_vec = _mm256_loadu_ps(s_row + j);
                for (u32 t = 0; t < cur_c; ++t) {
                    const __m256 vk = _mm256_set1_ps(k_base[static_cast<u64>(t) * k_stride + r]);
                    const __m256 vq = _mm256_set1_ps(q_base[static_cast<u64>(t) * k_stride + r]);
                    f32* pk_ptr = pk_buf + static_cast<u64>(t) * d_v + j;
                    f32* pq_ptr = pq_buf + static_cast<u64>(t) * d_v + j;
                    _mm256_storeu_ps(pk_ptr, _mm256_fmadd_ps(vk, s_vec, _mm256_loadu_ps(pk_ptr)));
                    _mm256_storeu_ps(pq_ptr, _mm256_fmadd_ps(vq, s_vec, _mm256_loadu_ps(pq_ptr)));
                }
            }
            for (; j < d_v; ++j) {
                const f32 s_val = s_row[j];
                for (u32 t = 0; t < cur_c; ++t) {
                    pk_buf[static_cast<u64>(t) * d_v + j] += k_base[static_cast<u64>(t) * k_stride + r] * s_val;
                    pq_buf[static_cast<u64>(t) * d_v + j] += q_base[static_cast<u64>(t) * k_stride + r] * s_val;
                }
            }
        }

        // 4. Forward substitution: M * Delta = diag(beta)*V - diag(beta * Gamma)*P_K
        // Reuse pk_buf in-place as delta_buf.
        f32* delta_buf = pk_buf;
        for (u32 t = 0; t < cur_c; ++t) {
            const f32 bt = beta[t];
            const f32 gt = Gamma[t];
            const __m256 v_bt = _mm256_set1_ps(bt);
            const __m256 v_gt = _mm256_set1_ps(gt);
            const f32* vt = v_base + static_cast<u64>(t) * v_stride;
            f32* dt = delta_buf + static_cast<u64>(t) * d_v;

            u32 j = 0;
            for (; j + 8u <= d_v; j += 8u) {
                const __m256 vv = _mm256_loadu_ps(vt + j);
                const __m256 vpk = _mm256_loadu_ps(dt + j);
                const __m256 diff = _mm256_fnmadd_ps(v_gt, vpk, vv);
                _mm256_storeu_ps(dt + j, _mm256_mul_ps(v_bt, diff));
            }
            for (; j < d_v; ++j) {
                dt[j] = bt * (vt[j] - gt * dt[j]);
            }

            for (u32 i = 0; i < t; ++i) {
                const f32 m_ti = M[t * cur_c + i];
                const __m256 v_m = _mm256_set1_ps(m_ti);
                const f32* di = delta_buf + static_cast<u64>(i) * d_v;
                j = 0;
                for (; j + 8u <= d_v; j += 8u) {
                    const __m256 v_dt = _mm256_loadu_ps(dt + j);
                    const __m256 v_di = _mm256_loadu_ps(di + j);
                    _mm256_storeu_ps(dt + j, _mm256_fnmadd_ps(v_m, v_di, v_dt));
                }
                for (; j < d_v; ++j) {
                    dt[j] -= m_ti * di[j];
                }
            }
        }

        // 5. Chunk outputs: O = diag(Gamma) * P_Q + A * Delta, then rmsnorm + gate
        // Reuse pq_buf in-place as o_buf.
        f32* o_buf = pq_buf;
        for (u32 t = 0; t < cur_c; ++t) {
            const f32 gt = Gamma[t];
            const __m256 v_gt = _mm256_set1_ps(gt);
            f32* ot = o_buf + static_cast<u64>(t) * d_v;

            u32 j = 0;
            for (; j + 8u <= d_v; j += 8u) {
                _mm256_storeu_ps(ot + j, _mm256_mul_ps(v_gt, _mm256_loadu_ps(ot + j)));
            }
            for (; j < d_v; ++j) {
                ot[j] *= gt;
            }

            for (u32 i = 0; i <= t; ++i) {
                const f32 a_ti = A[t * cur_c + i];
                const __m256 v_a = _mm256_set1_ps(a_ti);
                const f32* di = delta_buf + static_cast<u64>(i) * d_v;
                j = 0;
                for (; j + 8u <= d_v; j += 8u) {
                    const __m256 v_ot = _mm256_loadu_ps(ot + j);
                    const __m256 v_di = _mm256_loadu_ps(di + j);
                    _mm256_storeu_ps(ot + j, _mm256_fmadd_ps(v_a, v_di, v_ot));
                }
                for (; j < d_v; ++j) {
                    ot[j] += a_ti * di[j];
                }
            }

            f32* out_t = out_base + static_cast<u64>(t) * v_stride;
            cpu::rmsnorm_avx2(ot, params.norm_weight, out_t, d_v, params.rms_norm_eps);

            const f32* zt = z_base + static_cast<u64>(t) * v_stride;
            for (u32 j2 = 0; j2 < d_v; ++j2) {
                out_t[j2] *= params.gate_is_sigmoid ? sigmoid_scalar(zt[j2]) : silu_scalar(zt[j2]);
            }
        }

        // 6. End-of-chunk state update: S_C = Gamma_C * S_0 + K^T * Delta_tilde
        // where Delta_tilde[i] = Gamma_{C,i} * delta[i], in ONE single read+write pass over S.
        const f32 gamma_end = Gamma[cur_c - 1u];
        f32 log_decay_end = 0.0f;
        for (u32 i = cur_c - 1u; i-- > 0;) {
            log_decay_end += g_step[i + 1u];
            const f32 g_ci = std::exp(log_decay_end);
            const __m256 v_gci = _mm256_set1_ps(g_ci);
            f32* di = delta_buf + static_cast<u64>(i) * d_v;
            u32 j = 0;
            for (; j + 8u <= d_v; j += 8u) {
                _mm256_storeu_ps(di + j, _mm256_mul_ps(v_gci, _mm256_loadu_ps(di + j)));
            }
            for (; j < d_v; ++j) {
                di[j] *= g_ci;
            }
        }

        const __m256 v_gamma_end = _mm256_set1_ps(gamma_end);
        for (u32 r = 0; r < d_k; ++r) {
            f32* s_row = s_mat + static_cast<u64>(r) * d_v;
            u32 j = 0;
            for (; j + 8u <= d_v; j += 8u) {
                __m256 s_vec = _mm256_mul_ps(v_gamma_end, _mm256_loadu_ps(s_row + j));
                for (u32 i = 0; i < cur_c; ++i) {
                    const __m256 v_ki = _mm256_set1_ps(k_base[static_cast<u64>(i) * k_stride + r]);
                    const __m256 v_di = _mm256_loadu_ps(delta_buf + static_cast<u64>(i) * d_v + j);
                    s_vec = _mm256_fmadd_ps(v_ki, v_di, s_vec);
                }
                _mm256_storeu_ps(s_row + j, s_vec);
            }
            for (; j < d_v; ++j) {
                f32 s_val = gamma_end * s_row[j];
                for (u32 i = 0; i < cur_c; ++i) {
                    s_val += k_base[static_cast<u64>(i) * k_stride + r] *
                             delta_buf[static_cast<u64>(i) * d_v + j];
                }
                s_row[j] = s_val;
            }
        }
    }
}

Status validate_deltanet_inputs(
    const DeltaNetLayerState& state,
    const DeltaNetParams& params,
    const f32* qkv_in,
    const f32* alpha_in,
    const f32* beta_in,
    const f32* out_val) {
    if (qkv_in == nullptr || alpha_in == nullptr || beta_in == nullptr || out_val == nullptr) {
        return Status::error(StatusCode::InvalidArgument, "deltanet_step: null input/output pointer");
    }
    if (params.conv1d_weight == nullptr || params.a_log == nullptr || params.dt_bias == nullptr) {
        return Status::error(StatusCode::InvalidArgument, "deltanet_step: null parameter pointer");
    }
    if (state.num_key_heads != params.num_key_heads ||
        state.num_value_heads != params.num_value_heads ||
        state.key_head_dim != params.key_head_dim ||
        state.value_head_dim != params.value_head_dim ||
        state.conv_kernel_dim != params.conv_kernel_dim) {
        return Status::error(StatusCode::InvalidArgument, "deltanet_step: state dimensions do not match params");
    }
    return Status::ok();
}

}  // namespace

Status DeltaNetLayerState::init(
    u32 in_num_key_heads,
    u32 in_num_value_heads,
    u32 in_key_head_dim,
    u32 in_value_head_dim,
    u32 in_conv_kernel_dim) {
    if (in_num_key_heads == 0 || in_num_value_heads == 0 ||
        in_key_head_dim == 0 || in_value_head_dim == 0 ||
        in_conv_kernel_dim == 0) {
        return Status::error(StatusCode::InvalidArgument, "DeltaNetLayerState::init: dimensions must be non-zero");
    }
    if ((in_num_value_heads % in_num_key_heads) != 0) {
        return Status::error(StatusCode::InvalidArgument, "DeltaNetLayerState::init: num_value_heads must be divisible by num_key_heads");
    }

    num_key_heads = in_num_key_heads;
    num_value_heads = in_num_value_heads;
    key_head_dim = in_key_head_dim;
    value_head_dim = in_value_head_dim;
    conv_kernel_dim = in_conv_kernel_dim;
    conv_dim = 2u * num_key_heads * key_head_dim + num_value_heads * value_head_dim;

    const u64 conv_elems = static_cast<u64>(conv_kernel_dim) * conv_dim;
    const u64 state_elems = static_cast<u64>(num_value_heads) * key_head_dim * value_head_dim;
    const u64 val_elems = static_cast<u64>(num_value_heads) * value_head_dim;

    conv_buffer.assign(conv_elems, 0.0f);
    recurrent_state.assign(state_elems, 0.0f);
    conv_out_scratch.assign(conv_dim, 0.0f);
    sk_scratch.assign(val_elems, 0.0f);
    delta_scratch.assign(val_elems, 0.0f);
    o_scratch.assign(val_elems, 0.0f);

    constexpr u32 kDefaultBatchScratch = 64u;
    const u64 key_elems = static_cast<u64>(num_key_heads) * key_head_dim;
    batch_q_scratch.assign(static_cast<u64>(kDefaultBatchScratch) * key_elems, 0.0f);
    batch_k_scratch.assign(static_cast<u64>(kDefaultBatchScratch) * key_elems, 0.0f);
    batch_v_scratch.assign(static_cast<u64>(kDefaultBatchScratch) * val_elems, 0.0f);
    batch_z_scratch.assign(static_cast<u64>(kDefaultBatchScratch) * val_elems, 0.0f);

    conv_pos = 0;
    step_count = 0;

    return Status::ok();
}

void DeltaNetLayerState::reset() noexcept {
    std::fill(conv_buffer.begin(), conv_buffer.end(), 0.0f);
    std::fill(recurrent_state.begin(), recurrent_state.end(), 0.0f);
    conv_pos = 0;
    step_count = 0;
}

Status deltanet_step(
    DeltaNetLayerState& state,
    const DeltaNetParams& params,
    const f32* qkv_in,
    const f32* alpha_in,
    const f32* beta_in,
    const f32* z_gate,
    f32* out_val) {
    Status st = validate_deltanet_inputs(state, params, qkv_in, alpha_in, beta_in, out_val);
    if (!st.is_ok()) {
        return st;
    }

    process_conv_and_qk_norm_simd(state, params, qkv_in);

    for (u32 hv = 0; hv < params.num_value_heads; ++hv) {
        process_value_head_avx2(state, params, hv, alpha_in, beta_in, z_gate, out_val);
    }

    ++state.step_count;
    return Status::ok();
}

Status deltanet_step_mt(
    cpu::ThreadPool& pool,
    DeltaNetLayerState& state,
    const DeltaNetParams& params,
    const f32* qkv_in,
    const f32* alpha_in,
    const f32* beta_in,
    const f32* z_gate,
    f32* out_val) {
    Status st = validate_deltanet_inputs(state, params, qkv_in, alpha_in, beta_in, out_val);
    if (!st.is_ok()) {
        return st;
    }

    process_conv_and_qk_norm_simd(state, params, qkv_in);

    pool.parallel_for(0, params.num_value_heads, [&](u64 hv) {
        process_value_head_avx2(
            state,
            params,
            static_cast<u32>(hv),
            alpha_in,
            beta_in,
            z_gate,
            out_val);
    });

    ++state.step_count;
    return Status::ok();
}

Status deltanet_batch_mt(
    cpu::ThreadPool& pool,
    const DeltaNetParams& params,
    DeltaNetLayerState& state,
    const f32* qkv_gate_batch,
    const f32* beta_alpha_batch,
    u32 batch_m,
    f32* out_batch,
    DeltaNetBackend backend,
    u32 chunk_size,
    DeltaNetBatchStats* stats,
    const DeltaNetCheckpointSink* ckpt_sinks) {
    if (batch_m == 0u) {
        if (stats != nullptr) {
            *stats = DeltaNetBatchStats{};
        }
        return Status::ok();
    }
    if (qkv_gate_batch == nullptr || beta_alpha_batch == nullptr || out_batch == nullptr) {
        return Status::error(StatusCode::InvalidArgument, "deltanet_batch_mt: null input/output pointer");
    }
    if (params.conv1d_weight == nullptr || params.a_log == nullptr || params.dt_bias == nullptr) {
        return Status::error(StatusCode::InvalidArgument, "deltanet_batch_mt: null parameter pointer");
    }
    if (state.num_key_heads != params.num_key_heads ||
        state.num_value_heads != params.num_value_heads ||
        state.key_head_dim != params.key_head_dim ||
        state.value_head_dim != params.value_head_dim ||
        state.conv_kernel_dim != params.conv_kernel_dim) {
        return Status::error(StatusCode::InvalidArgument, "deltanet_batch_mt: state dimensions do not match params");
    }

    const u32 key_dim = params.key_dim();
    const u32 val_dim = params.value_dim();
    const u32 conv_dim = params.conv_dim();
    const u32 qkvz_stride = conv_dim + val_dim;
    const u32 ba_stride = 2u * params.num_value_heads;

    const std::size_t req_q = static_cast<std::size_t>(batch_m) * key_dim;
    const std::size_t req_v = static_cast<std::size_t>(batch_m) * val_dim;
    if (state.batch_q_scratch.size() < req_q) {
        state.batch_q_scratch.resize(req_q);
    }
    if (state.batch_k_scratch.size() < req_q) {
        state.batch_k_scratch.resize(req_q);
    }
    if (state.batch_v_scratch.size() < req_v) {
        state.batch_v_scratch.resize(req_v);
    }

    // Empirically, L2-resident sequential FMA outperforms Chunked WY/UT on Ryzen 5 4600H (562ms vs 1508ms at 534 tok);
    // Auto therefore selects Sequential recurrence + SIMD conv1d, while Chunked remains selectable via --deltanet-backend chunked.
    const bool use_chunked = (backend == DeltaNetBackend::Chunked) && (ckpt_sinks == nullptr);
    if (use_chunked && state.batch_z_scratch.size() < req_v) {
        state.batch_z_scratch.resize(req_v);
    }
    const bool use_simd_conv = (backend != DeltaNetBackend::Sequential);
    const u32 eff_chunk = (chunk_size == 0u) ? 16u : std::min(chunk_size, kMaxChunkSize);
    const u64 initial_step_count = state.step_count;
    const std::size_t conv_bytes = state.conv_buffer.size() * sizeof(f32);
    const std::size_t head_state_elems = static_cast<std::size_t>(params.key_head_dim) * params.value_head_dim;

    using Clock = std::chrono::steady_clock;
    const auto t0 = (stats != nullptr) ? Clock::now() : Clock::time_point{};

    // Step 1: Sequential causal conv1d + QK L2-norm across m = 0..batch_m-1
    for (u32 m = 0; m < batch_m; ++m) {
        const f32* qkvm = qkv_gate_batch + static_cast<u64>(m) * qkvz_stride;
        if (use_simd_conv) {
            process_conv_and_qk_norm_simd(state, params, qkvm);
        } else {
            process_conv_and_qk_norm(state, params, qkvm);
        }

        const f32* conv_out = state.conv_out_scratch.data();
        std::memcpy(
            state.batch_q_scratch.data() + static_cast<u64>(m) * key_dim,
            conv_out,
            static_cast<u64>(key_dim) * sizeof(f32));
        std::memcpy(
            state.batch_k_scratch.data() + static_cast<u64>(m) * key_dim,
            conv_out + key_dim,
            static_cast<u64>(key_dim) * sizeof(f32));
        std::memcpy(
            state.batch_v_scratch.data() + static_cast<u64>(m) * val_dim,
            conv_out + 2u * key_dim,
            static_cast<u64>(val_dim) * sizeof(f32));
        if (use_chunked) {
            std::memcpy(
                state.batch_z_scratch.data() + static_cast<u64>(m) * val_dim,
                qkvm + conv_dim,
                static_cast<u64>(val_dim) * sizeof(f32));
        }

        if (ckpt_sinks != nullptr && (m + 1u < batch_m)) {
            const auto& sink = ckpt_sinks[m];
            std::memcpy(sink.conv_buf, state.conv_buffer.data(), conv_bytes);
            *sink.conv_pos = state.conv_pos;
            *sink.step_count = initial_step_count + static_cast<u64>(m + 1u);
        }
    }

    const auto t1 = (stats != nullptr) ? Clock::now() : Clock::time_point{};

    // Step 2: Single parallel_for barrier across value heads
    if (use_chunked) {
        pool.parallel_for(0, params.num_value_heads, [&](u64 hv_idx) {
            process_value_head_chunked_avx2(
                state,
                params,
                static_cast<u32>(hv_idx),
                batch_m,
                eff_chunk,
                beta_alpha_batch,
                out_batch);
        });
    } else {
        pool.parallel_for(0, params.num_value_heads, [&](u64 hv_idx) {
            const u32 hv = static_cast<u32>(hv_idx);
            const f32* head_s = state.head_state(hv);
            for (u32 m = 0; m < batch_m; ++m) {
                const f32* q_ptr = state.batch_q_scratch.data() + static_cast<u64>(m) * key_dim;
                const f32* k_ptr = state.batch_k_scratch.data() + static_cast<u64>(m) * key_dim;
                const f32* v_ptr = state.batch_v_scratch.data() + static_cast<u64>(m) * val_dim;
                const f32* z_ptr = qkv_gate_batch + static_cast<u64>(m) * qkvz_stride + conv_dim;
                const f32* bam = beta_alpha_batch + static_cast<u64>(m) * ba_stride;
                const f32* beta_in = bam;
                const f32* alpha_in = bam + params.num_value_heads;
                f32* out_m = out_batch + static_cast<u64>(m) * val_dim;

                process_value_head_avx2_qkv(
                    state,
                    params,
                    hv,
                    q_ptr,
                    k_ptr,
                    v_ptr,
                    alpha_in,
                    beta_in,
                    z_ptr,
                    out_m);

                if (ckpt_sinks != nullptr && (m + 1u < batch_m)) {
                    std::memcpy(
                        ckpt_sinks[m].state + static_cast<std::size_t>(hv) * head_state_elems,
                        head_s,
                        head_state_elems * sizeof(f32));
                }
            }
        });
    }

    if (stats != nullptr) {
        const auto t2 = Clock::now();
        stats->conv_norm_ms = std::chrono::duration<f64, std::milli>(t1 - t0).count();
        stats->recurrence_ms = std::chrono::duration<f64, std::milli>(t2 - t1).count();
        stats->effective_chunk_size = use_chunked ? eff_chunk : 1u;
    }

    state.step_count += batch_m;
    return Status::ok();
}

}  // namespace wininfer::recurrent
