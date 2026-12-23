#pragma once
// Owner: Agent D (Qwen4 Architecture and MoE)

#include "wininfer/core/types.hpp"

#include <random>
#include <vector>

namespace wininfer::sampler {

struct SamplerConfig {
    f32 temperature = 1.0f;
    u32 top_k = 40;
    f32 top_p = 0.95f;
    f32 repeat_penalty = 1.0f;
    f32 presence_penalty = 0.0f;
    u32 repeat_last_n = 64;
    u32 seed = 42;
};

class Sampler {
public:
    explicit Sampler(SamplerConfig config = {});

    void set_config(const SamplerConfig& config);
    const SamplerConfig& config() const noexcept { return config_; }

    void reset(u32 seed);

    void apply_penalties(
        f32* logits,
        u32 vocab_size,
        const std::vector<u32>& recent_tokens) const;

    u32 sample(
        const f32* logits,
        u32 vocab_size,
        const std::vector<u32>& recent_tokens = {});

private:
    SamplerConfig config_;
    std::mt19937 rng_;
    std::vector<f32> work_logits_;
};

}  // namespace wininfer::sampler
