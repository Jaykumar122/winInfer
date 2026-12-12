// WinInfer MTP Speculative Verification Unit Tests
// Owner: Agent A (Architecture and Integration)

#include "test_assert.hpp"
#include "wininfer/mtp/mtp_engine.hpp"

#include <iostream>
#include <vector>

int main() {
    using namespace wininfer;
    using namespace wininfer::mtp;

    MtpVerifier verifier(12345);
    const u32 vocab = 4;
    const u32 base_seq = 10;

    // Case 1: Greedy all-accept (K=2) -> 2 draft + 1 bonus = 3 tokens, no rollback
    {
        std::vector<u32> draft = {1, 2};
        std::vector<f32> target = {
            0.05f, 0.85f, 0.05f, 0.05f,  // step 0 -> 1
            0.05f, 0.05f, 0.85f, 0.05f,  // step 1 -> 2
            0.05f, 0.05f, 0.05f, 0.85f   // bonus  -> 3
        };
        auto r = verifier.verify_step(draft, target, {}, vocab, base_seq, true);
        WININFER_CHECK(r.is_ok());
        WININFER_CHECK(r.value().num_draft_accepted == 2);
        WININFER_CHECK(!r.value().requires_rollback);
        WININFER_CHECK(r.value().rollback_to_seq_len == 13);
        WININFER_CHECK(r.value().accepted_tokens == (std::vector<u32>{1, 2, 3}));
    }

    // Case 2: Greedy reject at step 1 -> 1 draft + 1 corrected = 2 tokens, rollback to 12
    {
        std::vector<u32> draft = {1, 2};
        std::vector<f32> target = {
            0.05f, 0.85f, 0.05f, 0.05f,  // step 0 -> 1 (accept)
            0.90f, 0.05f, 0.02f, 0.03f,  // step 1 -> 0 (reject 2, emit 0)
            0.05f, 0.05f, 0.05f, 0.85f
        };
        auto r = verifier.verify_step(draft, target, {}, vocab, base_seq, true);
        WININFER_CHECK(r.is_ok());
        WININFER_CHECK(r.value().num_draft_accepted == 1);
        WININFER_CHECK(r.value().requires_rollback);
        WININFER_CHECK(r.value().rollback_to_seq_len == 12);
        WININFER_CHECK(r.value().accepted_tokens == (std::vector<u32>{1, 0}));
    }

    // Case 3: Stochastic exactness when target == draft (always accepts)
    {
        std::vector<u32> draft = {2, 0};
        std::vector<f32> probs = {
            0.25f, 0.25f, 0.25f, 0.25f,
            0.10f, 0.20f, 0.30f, 0.40f
        };
        std::vector<f32> target = probs;
        target.insert(target.end(), {0.0f, 1.0f, 0.0f, 0.0f});
        auto r = verifier.verify_step(draft, target, probs, vocab, base_seq, false);
        WININFER_CHECK(r.is_ok());
        WININFER_CHECK(r.value().num_draft_accepted == 2);
        WININFER_CHECK(!r.value().requires_rollback);
        WININFER_CHECK(r.value().accepted_tokens == (std::vector<u32>{2, 0, 1}));
    }

    std::cout << "[PASS] wininfer_test_mtp\n";
    return 0;
}
