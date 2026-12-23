#pragma once
// Owner: Agent D (Qwen4 Architecture and MoE)

#include "wininfer/core/status.hpp"
#include "wininfer/core/types.hpp"
#include "wininfer/cpu/thread_pool.hpp"
#include "wininfer/cuda/cuda_backend.hpp"
#include "wininfer/cuda/cuda_moe_offload.hpp"
#include "wininfer/moe/expert_cache.hpp"
#include "wininfer/moe/expert_predictor.hpp"

#include <array>
#include <vector>

namespace wininfer::moe {

enum class MoeBackend : u8 {
    Reference = 0,
    CpuBatched = 1,
    Cuda = 2,
    Auto = 3,
};

struct MoeBatchStats {
    f64 grouping_ms = 0.0;
    f64 routed_gemm_ms = 0.0;
    f64 shared_ms = 0.0;
    u64 unique_experts = 0;
    u64 total_assignments = 0;
    u64 barriers = 0;
};

struct LocalBlockQ8K {
    f32 d = 0.0f;
    std::array<i8, 256> qs{};
    std::array<i16, 16> bsums{};
};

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

    // Optional VRAM-resident shared expert weights for concurrent GPU overlap
    cuda::VramAllocation shared_gate_vram{};
    cuda::VramAllocation shared_up_vram{};
    cuda::VramAllocation shared_down_vram{};
};

struct MoeWorkspace {
    std::vector<f32> router_logits;
    std::vector<u32> selected_indices;
    std::vector<f32> selected_weights;

    // Fused routed intermediate activations: [top_k * moe_intermediate_size]
    std::vector<f32> routed_act_buf;
    std::vector<f32> routed_acc;

    // Legacy single-expert scratch (kept for compatibility)
    std::vector<f32> gate_buf;
    std::vector<f32> up_buf;
    std::vector<f32> act_buf;
    std::vector<f32> expert_out;

    // Shared expert scratch
    std::vector<f32> shared_gate_buf;
    std::vector<f32> shared_up_buf;
    std::vector<f32> shared_act_buf;

    // Q8_K activation scratch for fast Q4_K routed GEMVs
    std::vector<LocalBlockQ8K> q8k_input_blocks;
    std::vector<LocalBlockQ8K> q8k_act_blocks;

    // Batched MoE scratch (used by run_moe_layer_batch)
    struct ExpertTokenAssignment {
        u32 expert_idx = 0;
        u32 token_idx = 0;
        f32 weight = 0.0f;
    };
    struct UniqueExpertGroup {
        u32 expert_idx = 0;
        u32 offset = 0;
        u32 count = 0;
    };
    std::vector<f32> batch_router_logits;
    std::vector<u32> batch_selected_indices;
    std::vector<f32> batch_selected_weights;
    std::vector<f32> batch_shared_gate;
    std::vector<f32> batch_shared_up;
    std::vector<f32> batch_shared_act;
    std::vector<f32> batch_shared_out;
    std::vector<f32> batch_shared_scale;
    std::vector<LocalBlockQ8K> batch_q8k_inputs;
    std::vector<f32> batch_routed_act;
    std::vector<LocalBlockQ8K> batch_q8k_acts;
    std::vector<f32> batch_assign_out;
    std::vector<u32> batch_token_assign_pos;
    std::vector<u32> batch_tid_offsets;
    std::vector<ExpertTokenAssignment> batch_assignments;
    std::vector<UniqueExpertGroup> batch_unique_experts;
    std::vector<u32> batch_expert_counts;
    std::vector<u32> batch_expert_offsets;

    // Preallocated per-thread scratch buffers for single-barrier batched MoE
    std::vector<std::vector<f32>> tl_batch_out;
    std::vector<std::vector<f32>> tl_batch_gate;
    std::vector<std::vector<f32>> tl_batch_up;
    std::vector<std::vector<LocalBlockQ8K>> tl_batch_act_q8k;

    MoeBackend backend = MoeBackend::Auto;
    MoeBatchStats batch_stats{};

    // Lightweight telemetry counters
    u64 total_dispatches = 0;
    u64 q4k_fast_dispatches = 0;
    bool profile_timing = false;
    f64 router_ms = 0.0;
    f64 routed_b1_ms = 0.0;
    f64 routed_b2_ms = 0.0;
    f64 shared_ms = 0.0;
    ExpertPredictor* predictor = nullptr;
    ExpertCache* expert_cache = nullptr;
    cuda::CudaBackend* cuda_backend = nullptr;
    cuda::GpuMoeOffload* gpu_moe_offload = nullptr;
    u32 layer_idx = 0;
    bool is_speculative = false;
    std::array<CachedExpertView, 16> cached_experts{};
    std::vector<f32> shared_gpu_out;
    std::vector<f32> moe_gpu_out;
    std::vector<cuda::MoeOffloadJob> gpu_offload_jobs;
    std::vector<cuda::MoeOffloadAssign> gpu_offload_assigns;

    void init(u32 num_threads) {
        const u32 nt = (num_threads > 0u) ? num_threads : 1u;
        if (tl_batch_out.size() < nt) tl_batch_out.resize(nt);
        if (tl_batch_gate.size() < nt) tl_batch_gate.resize(nt);
        if (tl_batch_up.size() < nt) tl_batch_up.resize(nt);
        if (tl_batch_act_q8k.size() < nt) tl_batch_act_q8k.resize(nt);
    }

    void reset_profile_timers() noexcept {
        router_ms = 0.0;
        routed_b1_ms = 0.0;
        routed_b2_ms = 0.0;
        shared_ms = 0.0;
    }

    void ensure(u32 num_experts, u32 top_k, u32 hidden_size, u32 moe_inter, u32 shared_inter) {
        if (router_logits.size() < num_experts) router_logits.resize(num_experts);
        if (selected_indices.size() < top_k) selected_indices.resize(top_k);
        if (selected_weights.size() < top_k) selected_weights.resize(top_k);

        const u64 routed_act_elems = static_cast<u64>(top_k) * moe_inter;
        if (routed_act_buf.size() < routed_act_elems) routed_act_buf.resize(routed_act_elems);
        if (routed_acc.size() < hidden_size) routed_acc.resize(hidden_size);

        if (shared_act_buf.size() < shared_inter) shared_act_buf.resize(shared_inter);

        const u64 in_blocks = (hidden_size + 255u) / 256u;
        if (q8k_input_blocks.size() < in_blocks) q8k_input_blocks.resize(in_blocks);
        const u64 act_blocks = static_cast<u64>(top_k) * ((moe_inter + 255u) / 256u);
        if (q8k_act_blocks.size() < act_blocks) q8k_act_blocks.resize(act_blocks);
    }

    void ensure_batch(u32 batch_m, u32 num_experts, u32 top_k, u32 hidden_size, u32 moe_inter, u32 shared_inter, u32 num_threads = 1) {
        ensure(num_experts, top_k, hidden_size, moe_inter, shared_inter);
        const u64 bm = batch_m;
        const u64 total_assign = bm * top_k;
        const u64 in_blocks = (hidden_size + 255u) / 256u;
        const u64 act_blocks = (moe_inter + 255u) / 256u;

        if (batch_router_logits.size() < bm * num_experts) batch_router_logits.resize(bm * num_experts);
        if (batch_selected_indices.size() < total_assign) batch_selected_indices.resize(total_assign);
        if (batch_selected_weights.size() < total_assign) batch_selected_weights.resize(total_assign);

        if (shared_inter > 0) {
            if (batch_shared_gate.size() < bm * shared_inter) batch_shared_gate.resize(bm * shared_inter);
            if (batch_shared_up.size() < bm * shared_inter) batch_shared_up.resize(bm * shared_inter);
            if (batch_shared_act.size() < bm * shared_inter) batch_shared_act.resize(bm * shared_inter);
            if (batch_shared_out.size() < bm * hidden_size) batch_shared_out.resize(bm * hidden_size);
            if (batch_shared_scale.size() < bm) batch_shared_scale.resize(bm);
        }

        if (batch_q8k_inputs.size() < bm * in_blocks) batch_q8k_inputs.resize(bm * in_blocks);
        if (batch_routed_act.size() < total_assign * moe_inter) batch_routed_act.resize(total_assign * moe_inter);
        if (batch_q8k_acts.size() < total_assign * act_blocks) batch_q8k_acts.resize(total_assign * act_blocks);
        if (batch_assign_out.size() < total_assign * hidden_size) batch_assign_out.resize(total_assign * hidden_size);
        if (batch_token_assign_pos.size() < total_assign) batch_token_assign_pos.resize(total_assign);
        if (batch_tid_offsets.size() < bm * num_threads + 1u) batch_tid_offsets.resize(bm * num_threads + 1u);
        if (batch_expert_counts.size() < num_experts) batch_expert_counts.resize(num_experts);
        if (batch_expert_offsets.size() < num_experts) batch_expert_offsets.resize(num_experts);
        batch_assignments.reserve(total_assign);
        batch_unique_experts.reserve(total_assign);

        init(num_threads);
        const u32 nt = (num_threads > 0u) ? num_threads : 1u;
        for (u32 t = 0; t < nt; ++t) {
            if (tl_batch_out[t].size() < bm * hidden_size) tl_batch_out[t].resize(bm * hidden_size);
            if (tl_batch_gate[t].size() < bm * moe_inter) tl_batch_gate[t].resize(bm * moe_inter);
            if (tl_batch_up[t].size() < bm * moe_inter) tl_batch_up[t].resize(bm * moe_inter);
            if (tl_batch_act_q8k[t].size() < bm * act_blocks) tl_batch_act_q8k[t].resize(bm * act_blocks);
        }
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
// and weighted aggregation into output[0..hidden_size) using a preallocated workspace.
Status run_moe_layer(
    cpu::ThreadPool& pool,
    const MoeLayerWeights& weights,
    const f32* input,
    f32* output,
    MoeWorkspace& workspace);

// Convenience overload (uses thread_local MoeWorkspace when workspace == nullptr).
Status run_moe_layer(
    cpu::ThreadPool& pool,
    const MoeLayerWeights& weights,
    const f32* input,
    f32* output,
    MoeWorkspace* workspace = nullptr);

// Batched MoE execution across batch_m tokens (input_batch / output_batch: [batch_m, hidden_size]).
// Executes Router and Shared Expert once per batch and deduplicates routed experts across tokens.
Status run_moe_layer_batch(
    cpu::ThreadPool& pool,
    const MoeLayerWeights& weights,
    const f32* input_batch,
    f32* output_batch,
    u32 batch_m,
    MoeWorkspace& ws);

}  // namespace wininfer::moe
