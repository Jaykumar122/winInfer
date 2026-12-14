#pragma once
// Owner: Agent D (Qwen4 Architecture and MoE)

#include "wininfer/core/status.hpp"
#include "wininfer/core/types.hpp"
#include "wininfer/cpu/thread_pool.hpp"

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

    // Preallocated per-step scratch buffers (zero heap allocations during decode)
    std::vector<f32> conv_out_scratch;  // [conv_dim]
    std::vector<f32> sk_scratch;        // [num_value_heads * value_head_dim]
    std::vector<f32> delta_scratch;     // [num_value_heads * value_head_dim]
    std::vector<f32> o_scratch;         // [num_value_heads * value_head_dim]

    // Preallocated batched prefill scratch buffers (zero heap allocations during prefill)
    std::vector<f32> batch_q_scratch;   // [max_batch * num_key_heads * key_head_dim]
    std::vector<f32> batch_k_scratch;   // [max_batch * num_key_heads * key_head_dim]
    std::vector<f32> batch_v_scratch;   // [max_batch * num_value_heads * value_head_dim]
    std::vector<f32> batch_z_scratch;   // [max_batch * num_value_heads * value_head_dim]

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

using DeltaNetState = DeltaNetLayerState;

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

// Executes one autoregressive Gated DeltaNet step (single-threaded AVX2+FMA, zero heap allocs).
Status deltanet_step(
    DeltaNetLayerState& state,
    const DeltaNetParams& params,
    const f32* qkv_in,
    const f32* alpha_in,
    const f32* beta_in,
    const f32* z_gate,
    f32* out_val);

// Multi-threaded AVX2+FMA Gated DeltaNet step parallelized across value heads.
Status deltanet_step_mt(
    cpu::ThreadPool& pool,
    DeltaNetLayerState& state,
    const DeltaNetParams& params,
    const f32* qkv_in,
    const f32* alpha_in,
    const f32* beta_in,
    const f32* z_gate,
    f32* out_val);

enum class DeltaNetBackend : u8 {
    Sequential = 0,
    Chunked = 1,
    Auto = 2,
};

struct DeltaNetBatchStats {
    f64 conv_norm_ms = 0.0;
    f64 recurrence_ms = 0.0;
    u32 effective_chunk_size = 0;
};

struct DeltaNetCheckpointSink {
    f32* conv_buf = nullptr;
    f32* state = nullptr;
    u32* conv_pos = nullptr;
    u64* step_count = nullptr;
};

// Multi-threaded AVX2+FMA batched Gated DeltaNet prefill with a single ThreadPool barrier.
// When ckpt_sinks is non-null, it must point to (batch_m - 1) sinks capturing post-token-m state.
Status deltanet_batch_mt(
    cpu::ThreadPool& pool,
    const DeltaNetParams& params,
    DeltaNetLayerState& state,
    const f32* qkv_gate_batch,
    const f32* beta_alpha_batch,
    u32 batch_m,
    f32* out_batch,
    DeltaNetBackend backend = DeltaNetBackend::Auto,
    u32 chunk_size = 16,
    DeltaNetBatchStats* stats = nullptr,
    const DeltaNetCheckpointSink* ckpt_sinks = nullptr);

}  // namespace wininfer::recurrent
