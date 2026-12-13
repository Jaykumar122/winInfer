// WinInfer MTP Speculative Decoding & Rollback Implementation
// Owner: Agent A (Architecture and Integration)

#include "wininfer/mtp/mtp_engine.hpp"

#include <algorithm>
#include <cmath>

namespace wininfer::mtp {

namespace {

u32 argmax_prob(const f32* probs, u32 n) {
    u32 best_idx = 0;
    f32 best_val = probs[0];
    for (u32 i = 1; i < n; ++i) {
        if (probs[i] > best_val) {
            best_val = probs[i];
            best_idx = i;
        }
    }
    return best_idx;
}

u32 sample_categorical(const f32* probs, u32 n, std::mt19937& rng) {
    std::uniform_real_distribution<f32> dist(0.0f, 1.0f);
    const f32 r = dist(rng);
    f32 cdf = 0.0f;
    for (u32 i = 0; i < n; ++i) {
        cdf += (probs[i] > 0.0f) ? probs[i] : 0.0f;
        if (r <= cdf) {
            return i;
        }
    }
    return n > 0 ? (n - 1) : 0;
}

}  // namespace

Result<MtpVerifyResult> MtpVerifier::verify_step(
    const std::vector<u32>& draft_tokens,
    const std::vector<f32>& target_probs_seq,
    const std::vector<f32>& draft_probs_seq,
    u32 vocab_size,
    u32 base_seq_len,
    bool greedy) {

    if (vocab_size == 0) {
        return Status::error(StatusCode::InvalidArgument, "vocab_size must be > 0");
    }
    const u32 K = static_cast<u32>(draft_tokens.size());
    if (target_probs_seq.size() != static_cast<size_t>(K + 1) * vocab_size) {
        return Status::error(StatusCode::InvalidArgument, "target_probs_seq size mismatch");
    }
    if (!greedy && draft_probs_seq.size() != static_cast<size_t>(K) * vocab_size) {
        return Status::error(StatusCode::InvalidArgument, "draft_probs_seq size mismatch");
    }

    MtpVerifyResult res;
    std::uniform_real_distribution<f32> uni(0.0f, 1.0f);

    for (u32 i = 0; i < K; ++i) {
        const u32 tok = draft_tokens[i];
        if (tok >= vocab_size) {
            return Status::error(StatusCode::BoundsError, "draft token out of vocabulary range");
        }
        const f32* p_target = target_probs_seq.data() + static_cast<size_t>(i) * vocab_size;

        if (greedy) {
            const u32 t_best = argmax_prob(p_target, vocab_size);
            if (t_best == tok) {
                res.accepted_tokens.push_back(tok);
                res.num_draft_accepted += 1;
            } else {
                res.accepted_tokens.push_back(t_best);
                res.requires_rollback = true;
                res.rollback_to_seq_len = base_seq_len + res.num_draft_accepted + 1;
                return res;
            }
        } else {
            const f32* p_draft = draft_probs_seq.data() + static_cast<size_t>(i) * vocab_size;
            const f32 pt = p_target[tok];
            const f32 pd = p_draft[tok];
            const f32 accept_prob = (pd > 0.0f) ? (std::min)(1.0f, pt / pd) : (pt > 0.0f ? 1.0f : 0.0f);
            if (uni(rng_) <= accept_prob) {
                res.accepted_tokens.push_back(tok);
                res.num_draft_accepted += 1;
            } else {
                // Sample from normalized residual distribution max(0, p_target - p_draft)
                std::vector<f32> residual(vocab_size, 0.0f);
                f32 sum = 0.0f;
                for (u32 v = 0; v < vocab_size; ++v) {
                    const f32 d = p_target[v] - p_draft[v];
                    if (d > 0.0f) {
                        residual[v] = d;
                        sum += d;
                    }
                }
                u32 corrected = 0;
                if (sum > 1e-8f) {
                    for (u32 v = 0; v < vocab_size; ++v) {
                        residual[v] /= sum;
                    }
                    corrected = sample_categorical(residual.data(), vocab_size, rng_);
                } else {
                    corrected = argmax_prob(p_target, vocab_size);
                }
                res.accepted_tokens.push_back(corrected);
                res.requires_rollback = true;
                res.rollback_to_seq_len = base_seq_len + res.num_draft_accepted + 1;
                return res;
            }
        }
    }

    // All K draft tokens accepted; emit bonus token from step K
    const f32* p_bonus = target_probs_seq.data() + static_cast<size_t>(K) * vocab_size;
    const u32 bonus = greedy ? argmax_prob(p_bonus, vocab_size) : sample_categorical(p_bonus, vocab_size, rng_);
    res.accepted_tokens.push_back(bonus);
    res.requires_rollback = false;
    res.rollback_to_seq_len = base_seq_len + K + 1;
    return res;
}

}  // namespace wininfer::mtp
