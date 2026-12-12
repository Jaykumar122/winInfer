// Owner: Agent D (Qwen4 Architecture and MoE)

#include "wininfer/recurrent/gated_deltanet.hpp"

#include "wininfer/cpu/ops_ref.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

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

void l2_normalize_inplace(f32* vec, u32 dim, f32 eps, f32 scale) noexcept {
    f32 sum_sq = 0.0f;
    for (u32 i = 0; i < dim; ++i) {
        sum_sq += vec[i] * vec[i];
    }
    const f32 inv_norm = scale / std::sqrt(sum_sq + eps);
    for (u32 i = 0; i < dim; ++i) {
        vec[i] *= inv_norm;
    }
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

    conv_buffer.assign(conv_elems, 0.0f);
    recurrent_state.assign(state_elems, 0.0f);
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

    const u32 conv_dim = params.conv_dim();
    const u32 kernel_dim = params.conv_kernel_dim;
    const u32 key_dim = params.key_dim();
    const u32 val_dim = params.value_dim();
    const u32 head_group = params.num_value_heads / params.num_key_heads;

    // 1. Insert new token into conv1d ring buffer and compute causal depthwise conv1d + SiLU.
    f32* write_slot = state.conv_buffer.data() + static_cast<u64>(state.conv_pos) * conv_dim;
    std::copy(qkv_in, qkv_in + conv_dim, write_slot);

    std::vector<f32> conv_out(conv_dim);
    for (u32 c = 0; c < conv_dim; ++c) {
        f32 acc = (params.conv1d_bias != nullptr) ? params.conv1d_bias[c] : 0.0f;
        const f32* w_c = params.conv1d_weight + static_cast<u64>(c) * kernel_dim;
        for (u32 k = 0; k < kernel_dim; ++k) {
            // k=0 is oldest, k=kernel_dim-1 is state.conv_pos (newest)
            const u32 slot_idx = (state.conv_pos + 1u + k) % kernel_dim;
            acc += state.conv_buffer[static_cast<u64>(slot_idx) * conv_dim + c] * w_c[k];
        }
        conv_out[c] = silu_scalar(acc);
    }

    state.conv_pos = (state.conv_pos + 1u) % kernel_dim;

    // 2. Q/K/V split and L2 normalization on Q and K.
    f32* q_ptr = conv_out.data();
    f32* k_ptr = conv_out.data() + key_dim;
    const f32* v_ptr = conv_out.data() + 2u * key_dim;

    const f32 q_scale = 1.0f / std::sqrt(static_cast<f32>(params.key_head_dim));
    for (u32 hk = 0; hk < params.num_key_heads; ++hk) {
        l2_normalize_inplace(
            q_ptr + static_cast<u64>(hk) * params.key_head_dim,
            params.key_head_dim,
            params.rms_norm_eps,
            q_scale);
        l2_normalize_inplace(
            k_ptr + static_cast<u64>(hk) * params.key_head_dim,
            params.key_head_dim,
            params.rms_norm_eps,
            1.0f);
    }

    // 3 & 4. Per-V-head decay, delta-rule state update, output, and RMSNorm + gate.
    std::vector<f32> sk_buf(params.value_head_dim);
    std::vector<f32> delta_buf(params.value_head_dim);
    std::vector<f32> o_buf(params.value_head_dim);

    for (u32 hv = 0; hv < params.num_value_heads; ++hv) {
        const u32 hk = hv / head_group;
        const f32* q_h = q_ptr + static_cast<u64>(hk) * params.key_head_dim;
        const f32* k_h = k_ptr + static_cast<u64>(hk) * params.key_head_dim;
        const f32* v_h = v_ptr + static_cast<u64>(hv) * params.value_head_dim;
        f32* s_mat = state.head_state(hv);  // [key_head_dim, value_head_dim]

        const f32 a_coeff = params.a_is_precomputed_neg_exp
            ? params.a_log[hv]
            : -std::exp(params.a_log[hv]);
        const f32 g = a_coeff * softplus_scalar(alpha_in[hv] + params.dt_bias[hv]);
        const f32 decay = std::exp(g);
        const f32 lr = sigmoid_scalar(beta_in[hv]);

        std::fill(sk_buf.begin(), sk_buf.end(), 0.0f);

        // Apply decay and compute sk = (decay * S)^T * k
        for (u32 i = 0; i < params.key_head_dim; ++i) {
            f32* s_row = s_mat + static_cast<u64>(i) * params.value_head_dim;
            const f32 ki = k_h[i];
            for (u32 j = 0; j < params.value_head_dim; ++j) {
                const f32 decayed = s_row[j] * decay;
                s_row[j] = decayed;
                sk_buf[j] += decayed * ki;
            }
        }

        // delta = beta * (v - sk)
        for (u32 j = 0; j < params.value_head_dim; ++j) {
            delta_buf[j] = lr * (v_h[j] - sk_buf[j]);
        }

        // S += k * delta^T, and o = S^T * q
        std::fill(o_buf.begin(), o_buf.end(), 0.0f);
        for (u32 i = 0; i < params.key_head_dim; ++i) {
            f32* s_row = s_mat + static_cast<u64>(i) * params.value_head_dim;
            const f32 ki = k_h[i];
            const f32 qi = q_h[i];
            for (u32 j = 0; j < params.value_head_dim; ++j) {
                const f32 updated = s_row[j] + ki * delta_buf[j];
                s_row[j] = updated;
                o_buf[j] += updated * qi;
            }
        }

        // 5. Per-head RMSNorm + optional SiLU(z_gate)
        f32* out_h = out_val + static_cast<u64>(hv) * params.value_head_dim;
        cpu::rmsnorm_f32(
            o_buf.data(),
            params.norm_weight,
            out_h,
            params.value_head_dim,
            params.rms_norm_eps);

        if (z_gate != nullptr) {
            const f32* z_h = z_gate + static_cast<u64>(hv) * params.value_head_dim;
            for (u32 j = 0; j < params.value_head_dim; ++j) {
                out_h[j] *= params.gate_is_sigmoid ? sigmoid_scalar(z_h[j]) : silu_scalar(z_h[j]);
            }
        }
    }

    (void)val_dim;
    ++state.step_count;
    return Status::ok();
}

}  // namespace wininfer::recurrent
