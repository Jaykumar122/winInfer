#pragma once
// WinInfer MTP Speculative Decoding & Rollback Engine
// Owner: Agent A (Architecture and Integration)

#include "wininfer/core/status.hpp"
#include "wininfer/core/types.hpp"

#include <random>
#include <vector>

namespace wininfer::mtp {

struct MtpVerificationStats {
    u64 draft_steps = 0;
    u64 total_draft_tokens = 0;
    u64 accepted_draft_tokens = 0;
    u64 bonus_tokens = 0;
    f64 draft_time_ms = 0.0;
    f64 verify_time_ms = 0.0;

    f64 acceptance_rate() const noexcept {
        return total_draft_tokens > 0
            ? static_cast<f64>(accepted_draft_tokens) / static_cast<f64>(total_draft_tokens)
            : 0.0;
    }
};

struct MtpVerifyResult {
    std::vector<u32> accepted_tokens;  // 0..K accepted draft tokens + 1 target/bonus token
    u32 num_draft_accepted = 0;
    bool requires_rollback = false;
    u32 rollback_to_seq_len = 0;
};

// Exact speculative verification (greedy or rejection-sampling) with rollback metadata.
// target_probs_seq: [K + 1, vocab_size] normalized probabilities from target model
// draft_probs_seq:  [K, vocab_size] normalized probabilities from draft/MTP head (may be empty for greedy)
// draft_tokens:     [K] proposed draft token IDs
// base_seq_len:     sequence length BEFORE the K draft tokens were appended
class MtpVerifier {
public:
    explicit MtpVerifier(u32 seed = 42) : rng_(seed) {}

    Result<MtpVerifyResult> verify_step(
        const std::vector<u32>& draft_tokens,
        const std::vector<f32>& target_probs_seq,
        const std::vector<f32>& draft_probs_seq,
        u32 vocab_size,
        u32 base_seq_len,
        bool greedy);

private:
    std::mt19937 rng_;
};

}  // namespace wininfer::mtp
