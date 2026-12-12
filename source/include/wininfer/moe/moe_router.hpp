#pragma once
// Owner: Agent D (Qwen4 Architecture and MoE)

#include "wininfer/core/status.hpp"
#include "wininfer/core/types.hpp"
#include "wininfer/cpu/thread_pool.hpp"

#include <vector>

namespace wininfer::moe {

struct MoeLayerWeights {
    u32 num_experts = 256;
    u32 top_k = 8;
    u32 hidden_size = 2048;
    u32 moe_intermediate_size = 512;
    u32 shared_intermediate_size = 512;
    bool norm_topk_prob = true;

    // Router: [num_experts, hidden_size]
    const u8* router_weight = nullptr;
    u32 router_ggml_type = 0;

    // Routed experts packed [num_experts, out_dim, in_dim]
    // If *_stride_bytes == 0, it is computed from ggml_row_bytes(type, in_dim) * out_dim.
    const u8* gate_exps_data = nullptr;
    u32 gate_exps_type = 0;
    u64 gate_expert_stride_bytes = 0;

    const u8* up_exps_data = nullptr;
    u32 up_exps_type = 0;
    u64 up_expert_stride_bytes = 0;

    const u8* down_exps_data = nullptr;
    u32 down_exps_type = 0;
    u64 down_expert_stride_bytes = 0;

    // Optional shared expert
    const u8* shared_gate_data = nullptr;
    u32 shared_gate_type = 0;
    const u8* shared_up_data = nullptr;
    u32 shared_up_type = 0;
    const u8* shared_down_data = nullptr;
    u32 shared_down_type = 0;

    // Optional sigmoid output gate for shared expert: [1, hidden_size]
    const u8* shared_out_gate_data = nullptr;
    u32 shared_out_gate_type = 0;
};

struct MoeWorkspace {
    std::vector<f32> router_logits;
    std::vector<u32> selected_indices;
    std::vector<f32> selected_weights;
    std::vector<f32> gate_buf;
    std::vector<f32> up_buf;
    std::vector<f32> act_buf;
    std::vector<f32> expert_out;
    std::vector<f32> shared_gate_buf;
    std::vector<f32> shared_up_buf;
    std::vector<f32> shared_act_buf;

    void ensure(u32 num_experts, u32 top_k, u32 hidden_size, u32 moe_inter, u32 shared_inter) {
        if (router_logits.size() < num_experts) router_logits.resize(num_experts);
        if (selected_indices.size() < top_k) selected_indices.resize(top_k);
        if (selected_weights.size() < top_k) selected_weights.resize(top_k);
        if (gate_buf.size() < moe_inter) gate_buf.resize(moe_inter);
        if (up_buf.size() < moe_inter) up_buf.resize(moe_inter);
        if (act_buf.size() < moe_inter) act_buf.resize(moe_inter);
        if (expert_out.size() < hidden_size) expert_out.resize(hidden_size);
        if (shared_gate_buf.size() < shared_inter) shared_gate_buf.resize(shared_inter);
        if (shared_up_buf.size() < shared_inter) shared_up_buf.resize(shared_inter);
        if (shared_act_buf.size() < shared_inter) shared_act_buf.resize(shared_inter);
    }
};

// Computes softmax over logits[0..num_experts), selects top_k experts via partial_sort,
// and optionally renormalizes the top_k probabilities to sum to 1.0f.
Status select_top_k_experts(
    const f32* logits,
    u32 num_experts,
    u32 top_k,
    bool norm_topk_prob,
    u32* out_indices,
    f32* out_weights);

// Executes MoE routing, top-k routed experts (SwiGLU), optional gated shared expert,
// and weighted aggregation into output[0..hidden_size).
Status run_moe_layer(
    cpu::ThreadPool& pool,
    const MoeLayerWeights& weights,
    const f32* input,
    f32* output,
    MoeWorkspace* workspace = nullptr);

}  // namespace wininfer::moe
