#pragma once
// Owner: Agent D (Qwen4 Architecture and MoE)

#include "wininfer/core/status.hpp"
#include "wininfer/core/types.hpp"

#include <vector>

namespace wininfer::recurrent {

struct DeltaNetLayerState {
    u32 num_key_heads = 0;
    u32 num_value_heads = 0;
    u32 key_head_dim = 0;
    u32 value_head_dim = 0;
    u32 conv_kernel_dim = 0;
    u32 conv_dim = 0;

    // Ring buffer [conv_kernel_dim, conv_dim]
    std::vector<f32> conv_buffer;
    u32 conv_pos = 0;

    // Recurrent state matrix S per V head: [num_value_heads, key_head_dim, value_head_dim]
    std::vector<f32> recurrent_state;
    u64 step_count = 0;

    Status init(
        u32 in_num_key_heads = 16,
        u32 in_num_value_heads = 32,
        u32 in_key_head_dim = 128,
        u32 in_value_head_dim = 128,
        u32 in_conv_kernel_dim = 4);

    void reset() noexcept;

    f32* head_state(u32 v_head_idx) noexcept {
        return recurrent_state.data() +
               static_cast<u64>(v_head_idx) * key_head_dim * value_head_dim;
    }

    const f32* head_state(u32 v_head_idx) const noexcept {
        return recurrent_state.data() +
               static_cast<u64>(v_head_idx) * key_head_dim * value_head_dim;
    }
};

struct DeltaNetParams {
    u32 num_key_heads = 16;
    u32 num_value_heads = 32;
    u32 key_head_dim = 128;
    u32 value_head_dim = 128;
    u32 conv_kernel_dim = 4;
    f32 rms_norm_eps = 1e-6f;

    // Depthwise conv1d weights [conv_dim, conv_kernel_dim] and optional bias [conv_dim]
    const f32* conv1d_weight = nullptr;
    const f32* conv1d_bias = nullptr;

    // Decay and learning-rate parameters per V head [num_value_heads]
    const f32* a_log = nullptr;
    const f32* dt_bias = nullptr;
    bool a_is_precomputed_neg_exp = false;  // true when GGUF ssm_a already stores -exp(A_log)
    bool gate_is_sigmoid = true;            // Qwen4 uses sigmoid(z_gate), Qwen3.5 used silu(z_gate)

    // Per-head RMSNorm weight [value_head_dim] (optional)
    const f32* norm_weight = nullptr;

    u32 key_dim() const noexcept { return num_key_heads * key_head_dim; }
    u32 value_dim() const noexcept { return num_value_heads * value_head_dim; }
    u32 conv_dim() const noexcept { return 2u * key_dim() + value_dim(); }
};

// Executes one autoregressive Gated DeltaNet step:
// 1. Causal depthwise conv1d + SiLU on qkv_in[0..conv_dim)
// 2. Q/K/V split + L2 normalization on Q/K
// 3. Decay alpha (g = -exp(A_log) * softplus(alpha_in + dt_bias)) + beta = sigmoid(beta_in)
// 4. Delta-rule update: S = exp(g)*S + beta * k^T (v - S^T k), o = S^T q
// 5. Per-head RMSNorm + optional SiLU(z_gate) output gate -> out_val[0..value_dim)
Status deltanet_step(
    DeltaNetLayerState& state,
    const DeltaNetParams& params,
    const f32* qkv_in,
    const f32* alpha_in,
    const f32* beta_in,
    const f32* z_gate,
    f32* out_val);

}  // namespace wininfer::recurrent
