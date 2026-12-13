#pragma once
// WinInfer Predictive MoE Expert Predictor & Routing Locality Telemetry
// Owner: Agent A (MoE Research and Prediction) / Agent C (Speculative Expert Prefetch)
//
// Research basis:
//   - APEX (arXiv:2608.11688): confidence-driven predictive prefetching, router remains authoritative.
//   - STEP / ST-MoE: temporal & per-layer locality with decaying history and adaptive prefetch budget.
//   - SP-MoE / MoE-Spec: speculative prefetch & verification-aware unique-expert budgeting.
//
// Hard correctness invariant: ExpertPredictor NEVER modifies router logits, selected_indices,
// or selected_weights. Predictions only drive prefetch hints and telemetry.

#include "wininfer/core/types.hpp"

#include <array>
#include <vector>

namespace wininfer::moe {

struct PredictorConfig {
    bool enabled = false;
    bool track_stats = false;
    bool speculative_prefetch = false;
    u32 num_layers = 40;
    u32 num_experts = 256;
    u32 top_k = 8;
    u32 prefetch_budget = 8;       // Max candidates predicted per layer per step
    f32 confidence_threshold = 0.08f; // Normalized confidence threshold [0..1]
    f32 temporal_decay = 0.72f;    // Exponential decay applied per token step
    f32 transition_weight = 0.45f; // Weight of Markov transition boost from previous step's top-2
    u64 bytes_per_expert = 2359296ULL; // 2.25 MiB Q4_K (gate+up+down) for Qwen4-35B-A3B
};

struct PredictorStats {
    u64 total_steps = 0;
    u64 total_router_selections = 0;
    u64 adjacent_token_hits = 0;
    u64 unique_expert_layer_sum = 0;
    u64 total_predictions_issued = 0;
    u64 prediction_hits = 0;
    u64 verify_steps = 0;
    u64 verify_union_experts_sum = 0;
    u64 verify_token_expert_slots = 0;
    f64 predictor_time_us = 0.0;
    u64 bytes_useful = 0;
    u64 bytes_wasted = 0;

    f64 adjacent_reuse_rate() const noexcept {
        return total_router_selections > 0
            ? static_cast<f64>(adjacent_token_hits) / static_cast<f64>(total_router_selections)
            : 0.0;
    }
    f64 precision() const noexcept {
        return total_predictions_issued > 0
            ? static_cast<f64>(prediction_hits) / static_cast<f64>(total_predictions_issued)
            : 0.0;
    }
    f64 recall() const noexcept {
        return total_router_selections > 0
            ? static_cast<f64>(prediction_hits) / static_cast<f64>(total_router_selections)
            : 0.0;
    }
    f64 avg_unique_experts_per_layer() const noexcept {
        return num_layers_seen > 0
            ? static_cast<f64>(unique_expert_layer_sum) / static_cast<f64>(num_layers_seen)
            : 0.0;
    }
    f64 avg_verify_union_per_layer() const noexcept {
        return verify_steps > 0
            ? static_cast<f64>(verify_union_experts_sum) / static_cast<f64>(verify_steps)
            : 0.0;
    }
    u64 num_layers_seen = 0;
};

class ExpertPredictor {
public:
    static constexpr u32 kMaxTopK = 16;

    void init(const PredictorConfig& cfg);
    void reset();

    const PredictorConfig& config() const noexcept { return cfg_; }
    const PredictorStats& stats() const noexcept { return stats_; }
    bool active() const noexcept { return initialized_ && (cfg_.enabled || cfg_.track_stats); }

    // Predict top-B candidate experts for `layer` using ONLY past observed decisions (zero leakage).
    // Returns number of predicted experts written into `out_candidates` (<= budget).
    u32 predict(u32 layer, u32* out_candidates, u32 max_candidates);

    // Record authoritative router decisions for `layer` after routing completes.
    // Evaluates the pending prediction for `layer` (if any) and updates temporal/transition state.
    void observe(u32 layer, const u32* selected_indices, const f32* selected_weights, u32 top_k);

    // Record multi-token verification expert union stats (MoE-Spec analysis).
    void observe_verify_union(u32 layer, u32 unique_count, u32 total_slots);

    // Issue non-blocking CPU prefetch hints for predicted experts (first 2 cache lines of gate/up/down).
    void prefetch_experts(u32 layer,
                          const u8* gate_base, u64 gate_stride,
                          const u8* up_base, u64 up_stride,
                          const u8* down_base, u64 down_stride,
                          u32 max_candidates);

private:
    struct LayerState {
        std::vector<f32> ema_scores;         // [num_experts] decaying temporal score
        std::vector<u8> seen_mask;           // [num_experts] unique expert mask per sequence
        std::array<u32, kMaxTopK> prev_sel{};
        u32 prev_k = 0;
        // Bounded Markov transition counts: top-1 previous expert -> top-4 next experts
        // Stored compactly per previous expert [num_experts * 4]
        std::vector<u16> trans_id;
        std::vector<u16> trans_cnt;
        std::array<u32, 32> pending_preds{};
        u32 pending_count = 0;
        u32 unique_count = 0;
        bool has_pending = false;
    };

    PredictorConfig cfg_{};
    PredictorStats stats_{};
    std::vector<LayerState> layers_;
    bool initialized_ = false;
};

}  // namespace wininfer::moe
