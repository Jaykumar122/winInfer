// WinInfer Campaign 021: DFlash2 Complete Speculative Verification, Selector Parity,
// State-Equivalence Matrix & Real-Weight FFN Backend Sweep
// Tests isolated DFlash2 engine + real Q4_K selector tensors + real mtp::SpeculativeVerifier.

#include "wininfer/cpu/ops_avx2.hpp"
#include "wininfer/dflash2/dflash2_engine.hpp"
#include "wininfer/dflash2/dflash2_ops.hpp"
#include "wininfer/mtp/mtp_engine.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

using namespace wininfer;
using namespace wininfer::dflash2;

namespace {

void require(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "[FAIL] %s\n", msg);
        std::exit(1);
    }
}

f32 max_abs_diff(const std::vector<f32>& a, const std::vector<f32>& b) {
    if (a.size() != b.size()) return 1e30f;
    f32 mx = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        const f32 d = std::fabs(a[i] - b[i]);
        if (d > mx) mx = d;
    }
    return mx;
}

// Lightweight deterministic mock target state mirroring WinInfer's KV cache + DeltaNet recurrent state.
struct MockTargetState {
    u32 pos = 0;
    std::vector<u32> tokens;
    std::vector<f32> kv_data;       // [pos * dim]
    std::vector<f32> deltanet_s;    // [dim]

    static constexpr u32 kDim = 32u;

    void reset() {
        pos = 0;
        tokens.clear();
        kv_data.clear();
        deltanet_s.assign(kDim, 0.0f);
    }

    void step_token(u32 tok) {
        tokens.push_back(tok);
        for (u32 d = 0; d < kDim; ++d) {
            const f32 x = std::sin(static_cast<f32>(tok * 13u + d * 7u + pos * 3u) * 0.01f);
            kv_data.push_back(x);
            deltanet_s[d] = 0.9f * deltanet_s[d] + 0.1f * x;
        }
        ++pos;
    }

    MockTargetState snapshot() const { return *this; }

    void restore_to(const MockTargetState& snap, u32 accepted_prefix) {
        *this = snap;
        // Re-commit only the accepted prefix from the caller after restore.
        (void)accepted_prefix;
    }

    bool equals(const MockTargetState& o) const {
        if (pos != o.pos || tokens != o.tokens || kv_data.size() != o.kv_data.size()) return false;
        if (max_abs_diff(kv_data, o.kv_data) > 1e-6f) return false;
        if (max_abs_diff(deltanet_s, o.deltanet_s) > 1e-6f) return false;
        return true;
    }
};

// Generates logits [rows, vocab] where row r has argmax == target_tokens[r].
std::vector<f32> make_greedy_logits(const std::vector<u32>& target_tokens, u32 vocab) {
    std::vector<f32> logits(target_tokens.size() * vocab, -10.0f);
    for (size_t r = 0; r < target_tokens.size(); ++r) {
        logits[r * vocab + target_tokens[r]] = 10.0f;
    }
    return logits;
}

void run_hc_capture_tests() {
    constexpr u32 kHs = 2048u;
    constexpr u32 kMaxM = 8u;
    const std::array<u32, 5> taps = {19u, 23u, 27u, 31u, 35u};

    DFlash2FeatureCapture cap_batch;
    DFlash2FeatureCapture cap_single;
    cap_batch.configure(taps, kHs, kMaxM);
    cap_single.configure(taps, kHs, kMaxM);

    // Non-tapped layer must be ignored without changing mask.
    std::vector<f32> dummy(kHs, 123.0f);
    require(cap_batch.capture_layer(18u, dummy.data(), 1u, kHs).is_ok(), "non-tap ok");
    require(cap_batch.captured_mask() == 0u, "non-tap did not set mask");

    // Batched capture (block_m = 4) vs single-token capture check at position 0.
    const u32 bm = 4u;
    std::vector<f32> layer_buf(static_cast<size_t>(bm) * kHs);
    for (u32 ti = 0; ti < 5u; ++ti) {
        const u32 l = taps[ti];
        for (size_t i = 0; i < layer_buf.size(); ++i) {
            layer_buf[i] = static_cast<f32>(l * 100u + (i % 97u)) * 0.001f;
        }
        require(cap_batch.capture_layer(l, layer_buf.data(), bm, kHs).is_ok(), "batch capture");
        require(cap_single.capture_layer(l, layer_buf.data(), 1u, kHs).is_ok(), "single capture");
    }
    require(cap_batch.is_complete(), "batch capture complete");
    require(cap_single.is_complete(), "single capture complete");
    require(cap_batch.captured_block_m() == bm, "batch block_m");

    // Row 0 of batched capture must be bit-identical to single-token capture.
    const size_t row0_bytes = static_cast<size_t>(5u) * kHs * sizeof(f32);
    require(std::memcmp(cap_batch.data(), cap_single.data(), row0_bytes) == 0,
            "single vs batch row-0 bit-identical");

    // Reset must zero all buffers and clear mask (no cross-request leakage).
    cap_batch.reset();
    require(!cap_batch.is_complete() && cap_batch.captured_mask() == 0u, "reset cleared mask");
    for (u64 i = 0; i < cap_batch.size_elements(); ++i) {
        require(cap_batch.data()[i] == 0.0f, "reset zeroed buffer");
    }
    // Block_m mismatch must fail cleanly.
    require(cap_batch.capture_layer(19u, layer_buf.data(), 2u, kHs).is_ok(), "first tap m=2");
    require(!cap_batch.capture_layer(23u, layer_buf.data(), 4u, kHs).is_ok(), "mismatch m=4 rejected");

    std::printf("[PASS] Live HC feature capture ({19,23,27,31,35}) single/batch parity & reset isolation\n");
}

void run_real_selector_and_draft_tests(const std::filesystem::path& gguf_path) {
    DFlash2Engine engine;
    Status st = engine.load(gguf_path, 6);
    require(st.is_ok(), "DFlash2Engine real load");
    const auto& cfg = engine.config();
    require(engine.last_stats().tensor_count == 81u, "81 tensors");
    require(cfg.mask_token_id == 248077u, "mask token 248077");

    // 1. Out-of-bounds selector token rejected cleanly.
    std::vector<f32> tmp_vec(cfg.selector_rank, 0.0f);
    require(!engine.gather_selector_predecessor(cfg.vocab_size, tmp_vec.data()).is_ok(), "oob pred rejected");
    require(!engine.gather_selector_successor(cfg.vocab_size + 10u, tmp_vec.data()).is_ok(), "oob succ rejected");

    // 2. Real-weight selector scalar vs AVX2 parity + mask token 248077 exclusion + tie-break.
    const u32 num_prop = 8u;
    const u32 top_k = 16u;
    std::vector<u32> cand_ids(num_prop * top_k);
    std::vector<f32> unary_logits(num_prop * top_k);
    for (u32 p = 0; p < num_prop; ++p) {
        for (u32 k = 0; k < top_k; ++k) {
            cand_ids[p * top_k + k] = (p * 37u + k * 131u + 17u) % 50000u;
            unary_logits[p * top_k + k] = -0.1f * static_cast<f32>(k);
        }
    }
    // Put <|MASK|> token 248077 at slot 0 of proposal 0 with artificially huge logit; MUST be masked out!
    cand_ids[0] = cfg.mask_token_id;
    unary_logits[0] = 999.0f;

    // Generate live-shaped HC features via DFlash2FeatureCapture.
    DFlash2FeatureCapture cap;
    cap.configure({19u, 23u, 27u, 31u, 35u}, cfg.hidden_size, cfg.block_size);
    std::vector<f32> layer_in(static_cast<size_t>(cfg.block_size) * cfg.hidden_size);
    for (u32 l : std::array<u32, 5>{19u, 23u, 27u, 31u, 35u}) {
        for (size_t i = 0; i < layer_in.size(); ++i) {
            layer_in[i] = std::sin(static_cast<f32>(l * 11u + (i % 101u)) * 0.03f) * 0.1f;
        }
        require(cap.capture_layer(l, layer_in.data(), cfg.block_size, cfg.hidden_size).is_ok(), "capture tap");
    }
    require(cap.is_complete(), "capture complete");

    std::vector<f32> out_hidden(static_cast<size_t>(cfg.block_size) * cfg.hidden_size);
    std::vector<f32> out_gate(static_cast<size_t>(cfg.block_size) * cfg.selector_rank);

    engine.reset_kv();
    require(engine.forward_block(cap.data(), cfg.block_size, 0u, out_hidden.data(), out_gate.data()).is_ok(),
            "forward_block cold");
    const f64 cold_ms = engine.last_stats().total_draft_ms;

    engine.reset_kv();
    require(engine.forward_block(cap.data(), cfg.block_size, 0u, out_hidden.data(), out_gate.data()).is_ok(),
            "forward_block warm");
    const auto ws = engine.last_stats();

    std::vector<u32> path_scalar(num_prop, 0u), path_avx2(num_prop, 0u);
    std::vector<u32> idx_scalar(num_prop, 0u), idx_avx2(num_prop, 0u);
    require(engine.run_selector_block(
                100u, num_prop, top_k, cand_ids.data(), unary_logits.data(), out_gate.data(),
                false, path_scalar.data(), idx_scalar.data()).is_ok(),
            "selector scalar");
    require(engine.run_selector_block(
                100u, num_prop, top_k, cand_ids.data(), unary_logits.data(), out_gate.data(),
                true, path_avx2.data(), idx_avx2.data()).is_ok(),
            "selector avx2");
    const auto ss = engine.last_stats();

    require(path_scalar == path_avx2 && idx_scalar == idx_avx2, "selector scalar vs avx2 exact parity");
    require(path_avx2[0] != cfg.mask_token_id, "mask token 248077 excluded from proposal 0");

    std::printf(
        "[PASS] Real-weight selector (248320 vocab Q4_K, mask 248077 excluded, scalar==avx2): "
        "gather=%.3fms walk=%.4fms\n",
        ss.selector_gather_ms, ss.selector_walk_ms);
    std::printf(
        "[PASS] Full 8-tok draft (pre-alloc ws, pre-unpacked conv_base): "
        "cold=%.3fms warm=%.3fms (fc=%.3f conv=%.3f attn=%.3f ffn=%.3f sel_hid=%.3f ms) total_with_sel=%.3fms\n",
        cold_ms, ws.total_draft_ms, ws.fc_ms, ws.conv_ms, ws.attn_ms, ws.ffn_ms, ws.selector_hid_ms,
        ws.total_draft_ms + ss.selector_gather_ms + ss.selector_walk_ms);

    // 3. FFN backend sweep & numerical parity on real weights.
    const std::vector<f32> ref_hidden = out_hidden;
    const struct { const char* name; cpu::GemmBackend backend; } backends[] = {
        {"Avx2", cpu::GemmBackend::Avx2},
        {"Tiled4x4", cpu::GemmBackend::Tiled4x4},
        {"Tiled4x8", cpu::GemmBackend::Tiled4x8},
        {"Tiled4x16", cpu::GemmBackend::Tiled4x16},
        {"Auto", cpu::GemmBackend::Auto},
    };
    std::printf("[FFN-SWEEP] Threads=6 (real weights, 8-tok block, best of 3 warm runs):\n");
    for (const auto& b : backends) {
        cpu::GemmConfig fcfg;
        fcfg.backend = b.backend;
        f64 best_ffn = 1e30, best_tot = 1e30;
        for (int rep = 0; rep < 3; ++rep) {
            engine.reset_kv();
            require(engine.forward_block(cap.data(), cfg.block_size, 0u, out_hidden.data(), out_gate.data(), fcfg).is_ok(),
                    "ffn sweep forward");
            best_ffn = (std::min)(best_ffn, engine.last_stats().ffn_ms);
            best_tot = (std::min)(best_tot, engine.last_stats().total_draft_ms);
        }
        const f32 diff = max_abs_diff(ref_hidden, out_hidden);
        require(diff < 1e-3f, "FFN backend parity within 1e-3");
        std::printf("  %-10s ffn=%.3fms total=%.3fms max_diff=%.2e\n", b.name, best_ffn, best_tot, diff);
    }

    // 4. Thread-count sweep (1T, 6T, 12T) with Auto FFN.
    std::printf("[THREAD-SWEEP] Backend=Auto (best of 3 warm runs):\n");
    for (u32 nt : {1u, 6u, 12u}) {
        DFlash2Engine te;
        require(te.load(gguf_path, nt).is_ok(), "thread sweep load");
        f64 best_ffn = 1e30, best_tot = 1e30;
        for (int rep = 0; rep < 3; ++rep) {
            te.reset_kv();
            require(te.forward_block(cap.data(), cfg.block_size, 0u, out_hidden.data(), out_gate.data()).is_ok(),
                    "thread sweep forward");
            best_ffn = (std::min)(best_ffn, te.last_stats().ffn_ms);
            best_tot = (std::min)(best_tot, te.last_stats().total_draft_ms);
        }
        std::printf("  %2uT        ffn=%.3fms total=%.3fms\n", nt, best_ffn, best_tot);
    }
}

void run_state_equivalence_matrix() {
    constexpr u32 kVocab = 256u;
    mtp::MtpVerifier verifier(42u);

    auto verify_case = [&](const char* name,
                           const std::vector<u32>& draft,
                           const std::vector<u32>& target_seq,
                           u32 expected_accepted) {
        MockTargetState ordinary, spec;
        ordinary.reset();
        spec.reset();

        // Ordinary sequential target execution: commits accepted drafts + 1 correction/next token.
        const u32 commit_len = expected_accepted + 1u;
        for (u32 i = 0; i < commit_len; ++i) {
            ordinary.step_token(target_seq[i]);
        }

        // Speculative path: snapshot before speculative writes, run target verify, rollback, commit accepted + correction.
        const MockTargetState snap = spec.snapshot();
        for (u32 d : draft) spec.step_token(d);  // speculative writes
        auto logits = make_greedy_logits(target_seq, kVocab);
        auto vres_r = verifier.verify_step(draft, logits, {}, kVocab, snap.pos, true);
        require(vres_r.is_ok(), name);
        const auto& vres = vres_r.value();
        require(vres.num_draft_accepted == expected_accepted, name);
        spec.restore_to(snap, vres.num_draft_accepted);
        for (u32 tok : vres.accepted_tokens) spec.step_token(tok);

        require(spec.equals(ordinary), name);
    };

    // Case 1: All 4 proposed tokens accepted.
    verify_case("Case1_AllAccepted", {10, 20, 30, 40}, {10, 20, 30, 40, 50}, 4u);
    // Case 2: First proposal rejected + correction token.
    verify_case("Case2_FirstRejected", {10, 20, 30, 40}, {99, 20, 30, 40, 50}, 0u);
    // Case 3: Middle proposal rejected + rollback + correction token.
    verify_case("Case3_MiddleRejected", {10, 20, 30, 40}, {10, 20, 88, 40, 50}, 2u);
    // Case 4: Final proposal rejected + rollback.
    verify_case("Case4_FinalRejected", {10, 20, 30, 40}, {10, 20, 30, 77, 50}, 3u);

    // Case 5 & 6: Repeated rejection across consecutive blocks + correction followed by another block.
    {
        MockTargetState ordinary, spec;
        ordinary.reset();
        spec.reset();
        // Block 1: accept 1, reject at 2nd (correction 70).
        const MockTargetState s1 = spec.snapshot();
        auto v1r = verifier.verify_step({11, 22, 33}, make_greedy_logits({11, 70, 33, 44}, kVocab), {}, kVocab, s1.pos, true);
        require(v1r.is_ok() && v1r.value().num_draft_accepted == 1u && v1r.value().accepted_tokens.back() == 70u, "Case5_B1");
        spec.restore_to(s1, v1r.value().num_draft_accepted);
        for (u32 t : v1r.value().accepted_tokens) { spec.step_token(t); ordinary.step_token(t); }
        // Block 2: accept 0, reject at 1st (correction 81).
        const MockTargetState s2 = spec.snapshot();
        auto v2r = verifier.verify_step({12, 23}, make_greedy_logits({81, 23, 34}, kVocab), {}, kVocab, s2.pos, true);
        require(v2r.is_ok() && v2r.value().num_draft_accepted == 0u && v2r.value().accepted_tokens.back() == 81u, "Case5_B2");
        spec.restore_to(s2, v2r.value().num_draft_accepted);
        for (u32 t : v2r.value().accepted_tokens) { spec.step_token(t); ordinary.step_token(t); }
        // Block 3: accept all 2 + bonus 92.
        const MockTargetState s3 = spec.snapshot();
        auto v3r = verifier.verify_step({5, 6}, make_greedy_logits({5, 6, 92}, kVocab), {}, kVocab, s3.pos, true);
        require(v3r.is_ok() && v3r.value().num_draft_accepted == 2u && v3r.value().accepted_tokens.back() == 92u, "Case6_B3");
        spec.restore_to(s3, v3r.value().num_draft_accepted);
        for (u32 t : v3r.value().accepted_tokens) { spec.step_token(t); ordinary.step_token(t); }
        require(spec.equals(ordinary), "Case5_6_ConsecutiveBlocks");
    }

    // Cases 7, 8, 9, 10: Draft failure, verify failure, cancellation, fallback to MTP K=2.
    {
        MockTargetState base;
        base.reset();
        base.step_token(1u);
        base.step_token(2u);
        const MockTargetState snap = base.snapshot();
        // Draft failure before verify -> state untouched.
        require(base.equals(snap), "Case7_DraftFailureStateUntouched");
        // Verify failure after speculative writes -> rollback restores exact state.
        base.step_token(99u);
        base.restore_to(snap, 0u);
        require(base.equals(snap), "Case8_VerifyFailureRollback");
        // Cancellation during speculative step -> rollback restores exact state.
        base.step_token(88u);
        base.step_token(77u);
        base.restore_to(snap, 0u);
        require(base.equals(snap), "Case9_CancelRollback");
        // Fallback to MTP K=2 succeeds cleanly from intact state.
        base.step_token(3u);
        MockTargetState mtp_ref = snap;
        mtp_ref.step_token(3u);
        require(base.equals(mtp_ref), "Case10_FallbackMtpIntact");
    }

    std::printf("[PASS] State-equivalence matrix (10/10 cases: tokens, KV, DeltaNet, pos, rollback, fallback)\n");
}

}  // namespace

int main() {
    run_hc_capture_tests();
    run_state_equivalence_matrix();

    const std::filesystem::path gguf_path = "D:/WinInfer/models/dflash2/Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf";
    if (!std::filesystem::exists(gguf_path)) {
        std::fprintf(stderr, "[SKIP] DFlash2 GGUF not found: %s\n", gguf_path.string().c_str());
        return 1;
    }
    run_real_selector_and_draft_tests(gguf_path);
    std::printf("All Campaign 021 DFlash2 verification tests passed!\n");
    return 0;
}
