// WinInfer Predictive MoE Expert Predictor & Routing Locality Telemetry
// Owner: Agent A (MoE Research and Prediction) / Agent C (Speculative Expert Prefetch)

#include "wininfer/moe/expert_predictor.hpp"

#include <algorithm>
#include <chrono>
#include <cstring>

#if defined(_MSC_VER)
#include <immintrin.h>
#endif

namespace wininfer::moe {

namespace {
constexpr u32 kTransSlots = 4;
}  // namespace

void ExpertPredictor::init(const PredictorConfig& cfg) {
    cfg_ = cfg;
    stats_ = PredictorStats{};
    layers_.resize(cfg_.num_layers);
    for (auto& ls : layers_) {
        ls.ema_scores.assign(cfg_.num_experts, 0.0f);
        ls.seen_mask.assign(cfg_.num_experts, 0u);
        ls.trans_id.assign(static_cast<size_t>(cfg_.num_experts) * kTransSlots, 0xFFFFu);
        ls.trans_cnt.assign(static_cast<size_t>(cfg_.num_experts) * kTransSlots, 0u);
        ls.prev_sel.fill(0u);
        ls.prev_k = 0u;
        ls.pending_count = 0u;
        ls.unique_count = 0u;
        ls.has_pending = false;
    }
    initialized_ = true;
}

void ExpertPredictor::reset() {
    stats_ = PredictorStats{};
    if (!initialized_) {
        return;
    }
    for (auto& ls : layers_) {
        std::fill(ls.ema_scores.begin(), ls.ema_scores.end(), 0.0f);
        std::fill(ls.seen_mask.begin(), ls.seen_mask.end(), static_cast<u8>(0));
        std::fill(ls.trans_id.begin(), ls.trans_id.end(), static_cast<u16>(0xFFFFu));
        std::fill(ls.trans_cnt.begin(), ls.trans_cnt.end(), static_cast<u16>(0));
        ls.prev_k = 0u;
        ls.pending_count = 0u;
        ls.unique_count = 0u;
        ls.has_pending = false;
    }
}

u32 ExpertPredictor::predict(u32 layer, u32* out_candidates, u32 max_candidates) {
    if (!initialized_ || !cfg_.enabled || layer >= layers_.size() || out_candidates == nullptr || max_candidates == 0u) {
        return 0u;
    }
    const auto t0 = cfg_.track_stats ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    LayerState& ls = layers_[layer];
    const u32 budget = (std::min<u32>)((std::min<u32>)(max_candidates, cfg_.prefetch_budget), 32u);
    if (ls.prev_k == 0u) {
        ls.has_pending = false;
        ls.pending_count = 0u;
        return 0u;
    }

    // Lightweight fixed-size top-B selection using EMA temporal score + Markov boost from prev top-2.
    std::array<f32, 32> best_score{};
    std::array<u32, 32> best_idx{};
    u32 count = 0u;
    f32 total_score = 0.0f;

    auto push_candidate = [&](u32 eid, f32 sc) {
        if (sc <= 0.0f) return;
        if (count < budget) {
            best_score[count] = sc;
            best_idx[count] = eid;
            ++count;
        } else {
            u32 min_pos = 0u;
            for (u32 i = 1u; i < budget; ++i) {
                if (best_score[i] < best_score[min_pos]) min_pos = i;
            }
            if (sc > best_score[min_pos]) {
                best_score[min_pos] = sc;
                best_idx[min_pos] = eid;
            }
        }
    };

    const u32 prev_top = (std::min<u32>)(ls.prev_k, 2u);
    for (u32 e = 0; e < cfg_.num_experts; ++e) {
        f32 sc = ls.ema_scores[e];
        total_score += sc;
        for (u32 p = 0; p < prev_top; ++p) {
            const u32 pe = ls.prev_sel[p];
            if (pe < cfg_.num_experts) {
                const size_t base = static_cast<size_t>(pe) * kTransSlots;
                for (u32 s = 0; s < kTransSlots; ++s) {
                    if (ls.trans_id[base + s] == e) {
                        sc += cfg_.transition_weight * (static_cast<f32>(ls.trans_cnt[base + s]) / (4.0f + static_cast<f32>(ls.trans_cnt[base + s])));
                    }
                }
            }
        }
        push_candidate(e, sc);
    }

    // APEX-style confidence filter: normalize score vs total decayed mass and drop low-confidence tail.
    const f32 norm_denom = (total_score > 1e-6f) ? total_score : 1.0f;
    u32 emitted = 0u;
    for (u32 i = 0u; i < count; ++i) {
        const f32 conf = best_score[i] / norm_denom;
        if (conf >= cfg_.confidence_threshold || emitted < (std::min<u32>)(2u, budget)) {
            out_candidates[emitted] = best_idx[i];
            ls.pending_preds[emitted] = best_idx[i];
            ++emitted;
        }
    }
    ls.pending_count = emitted;
    ls.has_pending = (emitted > 0u);
    if (cfg_.track_stats) {
        stats_.predictor_time_us += std::chrono::duration<f64, std::micro>(
            std::chrono::steady_clock::now() - t0).count();
    }
    return emitted;
}

void ExpertPredictor::observe(u32 layer, const u32* selected_indices, const f32* selected_weights, u32 top_k) {
    if (!initialized_ || layer >= layers_.size() || selected_indices == nullptr || top_k == 0u) {
        return;
    }
    LayerState& ls = layers_[layer];
    const u32 k_clamped = (std::min<u32>)(top_k, kMaxTopK);

    // 1. Evaluate pending prediction accuracy against authoritative router output
    if (ls.has_pending) {
        u32 hits = 0u;
        for (u32 p = 0u; p < ls.pending_count; ++p) {
            const u32 pe = ls.pending_preds[p];
            for (u32 k = 0u; k < k_clamped; ++k) {
                if (selected_indices[k] == pe) {
                    ++hits;
                    break;
                }
            }
        }
        const u32 wasted = ls.pending_count - hits;
        stats_.total_predictions_issued += ls.pending_count;
        stats_.prediction_hits += hits;
        stats_.bytes_useful += static_cast<u64>(hits) * cfg_.bytes_per_expert;
        stats_.bytes_wasted += static_cast<u64>(wasted) * cfg_.bytes_per_expert;
        ls.has_pending = false;
        ls.pending_count = 0u;
    }

    // 2. Adjacent-token locality & unique working set stats
    if (cfg_.track_stats) {
        stats_.total_steps += 1;
        stats_.total_router_selections += k_clamped;
        if (ls.prev_k > 0u) {
            for (u32 k = 0u; k < k_clamped; ++k) {
                const u32 eid = selected_indices[k];
                for (u32 pk = 0u; pk < ls.prev_k; ++pk) {
                    if (ls.prev_sel[pk] == eid) {
                        stats_.adjacent_token_hits += 1;
                        break;
                    }
                }
            }
        }
        for (u32 k = 0u; k < k_clamped; ++k) {
            const u32 eid = selected_indices[k];
            if (eid < cfg_.num_experts && ls.seen_mask[eid] == 0u) {
                ls.seen_mask[eid] = 1u;
                ls.unique_count += 1u;
            }
        }
        // Refresh layer-sum counters cleanly on observe
        if (stats_.total_steps > 0) {
            u64 sum_u = 0;
            u64 n_l = 0;
            for (const auto& st : layers_) {
                if (st.unique_count > 0u) {
                    sum_u += st.unique_count;
                    n_l += 1u;
                }
            }
            stats_.unique_expert_layer_sum = sum_u;
            stats_.num_layers_seen = n_l;
        }
    }

    // 3. Update decaying EMA temporal scores
    const f32 decay = cfg_.temporal_decay;
    for (u32 e = 0u; e < cfg_.num_experts; ++e) {
        ls.ema_scores[e] *= decay;
    }
    for (u32 k = 0u; k < k_clamped; ++k) {
        const u32 eid = selected_indices[k];
        if (eid < cfg_.num_experts) {
            const f32 w = (selected_weights != nullptr && selected_weights[k] > 0.0f)
                ? selected_weights[k]
                : (1.0f / static_cast<f32>(k_clamped));
            ls.ema_scores[eid] += w;
        }
    }

    // 4. Update bounded Markov transition table (prev top-1 -> current top-2)
    if (ls.prev_k > 0u && ls.prev_sel[0] < cfg_.num_experts) {
        const size_t base = static_cast<size_t>(ls.prev_sel[0]) * kTransSlots;
        const u32 upd_k = (std::min<u32>)(k_clamped, 2u);
        for (u32 k = 0u; k < upd_k; ++k) {
            const u16 nxt = static_cast<u16>(selected_indices[k]);
            bool found = false;
            u32 min_slot = 0u;
            for (u32 s = 0u; s < kTransSlots; ++s) {
                if (ls.trans_id[base + s] == nxt) {
                    if (ls.trans_cnt[base + s] < 65000u) ls.trans_cnt[base + s] += 1u;
                    found = true;
                    break;
                }
                if (ls.trans_cnt[base + s] < ls.trans_cnt[base + min_slot]) min_slot = s;
            }
            if (!found) {
                ls.trans_id[base + min_slot] = nxt;
                ls.trans_cnt[base + min_slot] = 1u;
            }
        }
    }

    // 5. Save current authoritative selection as previous
    for (u32 k = 0u; k < k_clamped; ++k) {
        ls.prev_sel[k] = selected_indices[k];
    }
    ls.prev_k = k_clamped;
}

void ExpertPredictor::observe_verify_union(u32 layer, u32 unique_count, u32 total_slots) {
    if (!initialized_ || !cfg_.track_stats || layer >= layers_.size()) {
        return;
    }
    stats_.verify_steps += 1;
    stats_.verify_union_experts_sum += unique_count;
    stats_.verify_token_expert_slots += total_slots;
}

void ExpertPredictor::prefetch_experts(u32 layer,
                                       const u8* gate_base, u64 gate_stride,
                                       const u8* up_base, u64 up_stride,
                                       const u8* down_base, u64 down_stride,
                                       u32 max_candidates) {
    if (!initialized_ || !cfg_.enabled || !gate_base || !up_base || !down_base) {
        return;
    }
    std::array<u32, 32> cands{};
    const u32 n = predict(layer, cands.data(), max_candidates);
#if defined(_MSC_VER)
    for (u32 i = 0u; i < n; ++i) {
        const u32 eid = cands[i];
        if (eid < cfg_.num_experts) {
            const char* g = reinterpret_cast<const char*>(gate_base + static_cast<u64>(eid) * gate_stride);
            const char* u = reinterpret_cast<const char*>(up_base + static_cast<u64>(eid) * up_stride);
            const char* d = reinterpret_cast<const char*>(down_base + static_cast<u64>(eid) * down_stride);
            _mm_prefetch(g, _MM_HINT_T1);
            _mm_prefetch(u, _MM_HINT_T1);
            _mm_prefetch(d, _MM_HINT_T1);
        }
    }
#else
    (void)n; (void)gate_stride; (void)up_stride; (void)down_stride;
#endif
}

}  // namespace wininfer::moe
