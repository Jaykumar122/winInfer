// WinInfer Campaign 020: Real-Weight DFlash2Engine Tests
// Verifies real 81-tensor GGUF loading, conv block-isolation (zero prev_x leakage),
// BF16 draft KV accounting (5,120 B/token), and deterministic real-weight 5-layer draft forward.

#include "test_assert.hpp"
#include "wininfer/dflash2/dflash2_engine.hpp"

#include <cmath>
#include <iostream>
#include <random>
#include <vector>

using namespace wininfer;
using namespace wininfer::dflash2;

int main() {
    const std::filesystem::path gguf_path = R"(D:\WinInfer\models\dflash2\Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf)";

    // Test 1: Hard block-isolation gate (Stage 020.08) — block 2 MUST be identical regardless of block 1.
    {
        constexpr u32 block_size = 8;
        constexpr u32 seq_len = 16;  // 2 blocks of 8
        constexpr u32 hidden = 2048;
        constexpr u32 num_groups = 128;
        constexpr u32 taps = 2;
        std::mt19937 rng(2026020);
        std::uniform_real_distribution<f32> dist(-1.0f, 1.0f);

        std::vector<f32> coeffs(seq_len * 2u * taps * num_groups);
        std::vector<f32> x_a(seq_len * hidden, 0.0f);
        std::vector<f32> x_b(seq_len * hidden, 0.0f);
        std::vector<f32> b0(taps * hidden);
        for (auto& v : coeffs) v = dist(rng) * 0.25f;
        for (auto& v : b0) v = dist(rng);
        // Make block 1 wildly different (0.0 vs 100.0 * rand), block 2 identical.
        for (u32 i = 0; i < block_size * hidden; ++i) {
            x_a[i] = 0.0f;
            x_b[i] = 100.0f * dist(rng);
        }
        for (u32 i = block_size * hidden; i < seq_len * hidden; ++i) {
            const f32 v = dist(rng);
            x_a[i] = v;
            x_b[i] = v;
        }
        std::vector<f32> ya(seq_len * hidden), yb(seq_len * hidden);
        std::vector<f32> da(seq_len * taps * num_groups), db(seq_len * taps * num_groups);
        WININFER_CHECK(conv_prepare_block_avx2(coeffs.data(), x_a.data(), b0.data(), ya.data(), da.data(),
                                               seq_len, block_size, hidden, num_groups, taps).is_ok());
        WININFER_CHECK(conv_prepare_block_avx2(coeffs.data(), x_b.data(), b0.data(), yb.data(), db.data(),
                                               seq_len, block_size, hidden, num_groups, taps).is_ok());
        for (u32 i = block_size * hidden; i < seq_len * hidden; ++i) {
            WININFER_CHECK(ya[i] == yb[i]);  // Bit-identical: zero cross-block history leakage!
        }
        std::cout << "[PASS] DFlash2 conv block-isolation gate (zero cross-block prev_x leakage)\n";
    }

    // Test 2: Real approved 81-tensor DFlash2 GGUF load + deterministic 5-layer forward pass.
    if (std::filesystem::exists(gguf_path)) {
        DFlash2Engine engine;
        const Status st = engine.load(gguf_path, 6);
        WININFER_CHECK(st.is_ok());
        WININFER_CHECK(engine.last_stats().tensor_count == 81u);
        WININFER_CHECK(engine.kv_bytes_per_token_bf16() == 5120ULL);

        constexpr u32 bm = 8;
        const u32 hs = engine.config().hidden_size;
        const u32 rk = engine.config().selector_rank;
        std::vector<f32> hc(bm * 5u * hs, 0.05f);
        std::vector<f32> out1(bm * hs, 0.0f), out2(bm * hs, 0.0f);
        std::vector<f32> gate1(bm * rk, 0.0f), gate2(bm * rk, 0.0f);

        // Warmup + deterministic replay check
        WININFER_CHECK(engine.forward_block(hc.data(), bm, 0u, out1.data(), gate1.data()).is_ok());
        const auto s1 = engine.last_stats();
        engine.reset_kv();
        WININFER_CHECK(engine.forward_block(hc.data(), bm, 0u, out2.data(), gate2.data()).is_ok());
        const auto s2 = engine.last_stats();

        for (size_t i = 0; i < out1.size(); ++i) {
            WININFER_CHECK(std::isfinite(out1[i]));
            WININFER_CHECK(out1[i] == out2[i]);
        }
        for (size_t i = 0; i < gate1.size(); ++i) {
            WININFER_CHECK(std::isfinite(gate1[i]));
            WININFER_CHECK(gate1[i] == gate2[i]);
        }
        std::cout << "[PASS] Real DFlash2 GGUF load (81 tensors, load=" << s1.load_ms
                  << "ms, kv_bf16=" << s1.kv_bytes_per_token_bf16 << " B/tok)\n";
        std::cout << "[PASS] Real-weight 8-tok draft forward deterministic: "
                  << "cold=" << s1.total_draft_ms << "ms warm=" << s2.total_draft_ms
                  << "ms (fc=" << s2.fc_ms << " conv=" << s2.conv_ms
                  << " attn=" << s2.attn_ms << " ffn=" << s2.ffn_ms
                  << " sel_hid=" << s2.selector_hid_ms << " ms)\n";
    } else {
        std::cout << "[SKIP] Real DFlash2 GGUF not found at " << gguf_path.string() << "\n";
    }

    std::cout << "All DFlash2Engine tests passed!\n";
    return 0;
}
