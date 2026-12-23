// Owner: Agent D (Qwen4 Architecture and MoE)

#include "wininfer/sampler/sampler.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <unordered_set>
#include <utility>

namespace wininfer::sampler {

Sampler::Sampler(SamplerConfig config)
    : config_(config), rng_(config.seed) {}

void Sampler::set_config(const SamplerConfig& config) {
    const bool seed_changed = (config_.seed != config.seed);
    config_ = config;
    if (seed_changed) {
        rng_.seed(config_.seed);
    }
}

void Sampler::reset(u32 seed) {
    config_.seed = seed;
    rng_.seed(seed);
}

void Sampler::apply_penalties(
    f32* logits,
    u32 vocab_size,
    const std::vector<u32>& recent_tokens) const {
    if (logits == nullptr || vocab_size == 0 || recent_tokens.empty()) {
        return;
    }
    if (config_.repeat_penalty == 1.0f && config_.presence_penalty == 0.0f) {
        return;
    }
    const std::size_t window = (config_.repeat_last_n == 0 ||
                                config_.repeat_last_n >= recent_tokens.size())
                                   ? recent_tokens.size()
                                   : static_cast<std::size_t>(config_.repeat_last_n);
    const std::size_t start_idx = recent_tokens.size() - window;

    std::unordered_set<u32> seen;
    seen.reserve(window);
    for (std::size_t i = start_idx; i < recent_tokens.size(); ++i) {
        seen.insert(recent_tokens[i]);
    }

    for (u32 tok : seen) {
        if (tok >= vocab_size) {
            continue;
        }
        f32& val = logits[tok];
        if (config_.repeat_penalty != 1.0f) {
            val = (val > 0.0f) ? (val / config_.repeat_penalty)
                               : (val * config_.repeat_penalty);
        }
        if (config_.presence_penalty != 0.0f) {
            val -= config_.presence_penalty;
        }
    }
}

u32 Sampler::sample(
    const f32* logits,
    u32 vocab_size,
    const std::vector<u32>& recent_tokens) {
    if (logits == nullptr || vocab_size == 0) {
        return 0;
    }

    work_logits_.assign(logits, logits + vocab_size);

    // 1. Repetition and presence penalties on recent tokens
    apply_penalties(work_logits_.data(), vocab_size, recent_tokens);

    // 2. Greedy argmax path
    if (config_.temperature <= 0.0f || config_.top_k == 1) {
        u32 best_idx = 0;
        f32 best_val = work_logits_[0];
        for (u32 i = 1; i < vocab_size; ++i) {
            if (work_logits_[i] > best_val) {
                best_val = work_logits_[i];
                best_idx = i;
            }
        }
        return best_idx;
    }

    // 3. Temperature scaling + top-k candidate selection
    const f32 inv_temp = 1.0f / config_.temperature;
    const u32 k = (config_.top_k == 0 || config_.top_k > vocab_size) ? vocab_size : config_.top_k;

    std::vector<std::pair<f32, u32>> candidates(vocab_size);
    for (u32 i = 0; i < vocab_size; ++i) {
        candidates[i] = {work_logits_[i] * inv_temp, i};
    }

    if (k < vocab_size) {
        std::partial_sort(
            candidates.begin(),
            candidates.begin() + static_cast<std::ptrdiff_t>(k),
            candidates.end(),
            [](const std::pair<f32, u32>& a, const std::pair<f32, u32>& b) {
                if (a.first != b.first) return a.first > b.first;
                return a.second < b.second;
            });
        candidates.resize(k);
    } else {
        std::sort(
            candidates.begin(),
            candidates.end(),
            [](const std::pair<f32, u32>& a, const std::pair<f32, u32>& b) {
                if (a.first != b.first) return a.first > b.first;
                return a.second < b.second;
            });
    }

    // 4. Softmax over top-k candidates
    const f32 max_logit = candidates[0].first;
    f32 sum_exp = 0.0f;
    for (auto& c : candidates) {
        c.first = std::exp(c.first - max_logit);
        sum_exp += c.first;
    }
    if (sum_exp <= 0.0f) {
        return candidates[0].second;
    }
    const f32 inv_sum = 1.0f / sum_exp;
    for (auto& c : candidates) {
        c.first *= inv_sum;
    }

    // 5. Top-p (nucleus) truncation
    std::size_t active_count = candidates.size();
    if (config_.top_p > 0.0f && config_.top_p < 1.0f) {
        f32 cum_prob = 0.0f;
        active_count = 0;
        for (std::size_t i = 0; i < candidates.size(); ++i) {
            cum_prob += candidates[i].first;
            ++active_count;
            if (cum_prob >= config_.top_p) {
                break;
            }
        }
    }

    // Renormalize retained nucleus and sample
    f32 nucleus_sum = 0.0f;
    for (std::size_t i = 0; i < active_count; ++i) {
        nucleus_sum += candidates[i].first;
    }

    std::uniform_real_distribution<f32> dist(0.0f, nucleus_sum);
    const f32 target = dist(rng_);
    f32 accum = 0.0f;
    for (std::size_t i = 0; i < active_count; ++i) {
        accum += candidates[i].first;
        if (target <= accum) {
            return candidates[i].second;
        }
    }

    return candidates[active_count - 1].second;
}

}  // namespace wininfer::sampler
