// WinInfer ExpertPredictor Unit Tests
// Owner: Agent A (MoE Research and Prediction) / Agent G (Independent Auditor)

#include "test_assert.hpp"
#include "wininfer/moe/expert_predictor.hpp"

#include <iostream>
#include <vector>

using namespace wininfer;
using namespace wininfer::moe;

int main() {
    // 1. Zero-leakage: no predictions before any observation
    {
        ExpertPredictor pred;
        PredictorConfig cfg;
        cfg.enabled = true;
        cfg.track_stats = true;
        cfg.num_layers = 4;
        cfg.num_experts = 64;
        cfg.top_k = 4;
        cfg.prefetch_budget = 4;
        cfg.confidence_threshold = 0.05f;
        cfg.temporal_decay = 0.7f;
        cfg.transition_weight = 0.5f;
        pred.init(cfg);

        u32 cands[8] = {};
        WININFER_CHECK(pred.predict(0, cands, 4) == 0u);
    }

    // 2. Router authority & adjacent-token reuse tracking
    {
        ExpertPredictor pred;
        PredictorConfig cfg;
        cfg.enabled = true;
        cfg.track_stats = true;
        cfg.num_layers = 2;
        cfg.num_experts = 32;
        cfg.top_k = 4;
        cfg.prefetch_budget = 4;
        cfg.confidence_threshold = 0.01f;
        cfg.bytes_per_expert = 1024ULL;
        pred.init(cfg);

        const std::vector<u32> sel1 = {3, 7, 11, 15};
        const std::vector<f32> w1 = {0.4f, 0.3f, 0.2f, 0.1f};
        std::vector<u32> sel_copy = sel1;
        pred.observe(0, sel_copy.data(), w1.data(), 4);
        WININFER_CHECK(sel_copy == sel1);

        u32 cands[8] = {};
        const u32 n_pred = pred.predict(0, cands, 4);
        WININFER_CHECK(n_pred > 0u && n_pred <= 4u);

        // Next token reuses {3, 7, 11, 15} -> 100% adjacent reuse and high prediction hits
        pred.observe(0, sel1.data(), w1.data(), 4);
        WININFER_CHECK(pred.stats().adjacent_token_hits == 4u);
        WININFER_CHECK(pred.stats().prediction_hits == n_pred);
        WININFER_CHECK(pred.stats().bytes_useful == static_cast<u64>(n_pred) * 1024ULL);
        WININFER_CHECK(pred.stats().bytes_wasted == 0ULL);
        WININFER_CHECK(pred.stats().precision() > 0.99);
    }

    // 3. Markov transition boost & MoE-Spec verify union stats
    {
        ExpertPredictor pred;
        PredictorConfig cfg;
        cfg.enabled = true;
        cfg.track_stats = true;
        cfg.num_layers = 1;
        cfg.num_experts = 64;
        cfg.top_k = 2;
        cfg.prefetch_budget = 2;
        cfg.confidence_threshold = 0.01f;
        cfg.temporal_decay = 0.5f;
        cfg.transition_weight = 1.0f;
        pred.init(cfg);

        const u32 a[2] = {10, 1};
        const u32 b[2] = {20, 2};
        const f32 w[2] = {0.6f, 0.4f};
        for (int i = 0; i < 6; ++i) {
            pred.observe(0, a, w, 2);
            pred.observe(0, b, w, 2);
        }
        pred.observe(0, a, w, 2);
        u32 cands[4] = {};
        const u32 n = pred.predict(0, cands, 2);
        bool found_20 = false;
        for (u32 i = 0; i < n; ++i) {
            if (cands[i] == 20u) found_20 = true;
        }
        WININFER_CHECK(found_20);

        pred.observe_verify_union(0, 14u, 24u);
        WININFER_CHECK(pred.stats().verify_steps == 1u);
        WININFER_CHECK(pred.stats().avg_verify_union_per_layer() == 14.0);

        pred.reset();
        WININFER_CHECK(pred.stats().total_steps == 0u);
        WININFER_CHECK(pred.predict(0, cands, 2) == 0u);
    }

    std::cout << "[PASS] wininfer_test_predictor\n";
    return 0;
}
