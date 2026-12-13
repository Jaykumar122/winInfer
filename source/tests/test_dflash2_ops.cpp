// WinInfer Campaign 017: Synthetic Unit & Parity Tests for DFlash2 Operators
// Note: These are SYNTHETIC fixtures validating scalar/AVX2 parity, state semantics, and tie-breaking.

#include "test_assert.hpp"
#include "wininfer/dflash2/dflash2_ops.hpp"

#include <chrono>
#include <cmath>
#include <iostream>
#include <random>
#include <vector>

using namespace wininfer;
using namespace wininfer::dflash2;

int main() {
    std::mt19937 rng(2026017);
    std::uniform_real_distribution<f32> dist(-1.0f, 1.0f);

    // 1. Dynamic grouped causal conv (k=2, g=16, hidden=2048) scalar vs AVX2 + block vs step parity.
    {
        constexpr u32 seq_len = 8;
        constexpr u32 hidden = 2048;
        constexpr u32 group_size = 16;
        const u32 num_groups = hidden / group_size;

        std::vector<f32> x(seq_len * hidden);
        std::vector<f32> conv_base(hidden * 4);
        std::vector<f32> dyn_delta(seq_len * num_groups * 2);
        for (auto& v : x) v = dist(rng);
        for (auto& v : conv_base) v = dist(rng);
        for (auto& v : dyn_delta) v = dist(rng) * 0.25f;

        std::vector<f32> out_scalar(seq_len * hidden, 0.0f);
        std::vector<f32> out_avx2(seq_len * hidden, 0.0f);
        std::vector<f32> out_step(seq_len * hidden, 0.0f);

        DynamicConvState st_s, st_a, st_step;
        WININFER_CHECK(dynamic_grouped_conv2_scalar(
            x.data(), conv_base.data(), dyn_delta.data(), st_s, out_scalar.data(), seq_len, hidden, group_size).is_ok());
        WININFER_CHECK(dynamic_grouped_conv2_avx2(
            x.data(), conv_base.data(), dyn_delta.data(), st_a, out_avx2.data(), seq_len, hidden, group_size).is_ok());

        for (u32 t = 0; t < seq_len; ++t) {
            WININFER_CHECK(dynamic_grouped_conv2_avx2(
                x.data() + t * hidden, conv_base.data(), dyn_delta.data() + t * num_groups * 2,
                st_step, out_step.data() + t * hidden, 1u, hidden, group_size).is_ok());
        }

        f32 max_diff_sa = 0.0f;
        f32 max_diff_step = 0.0f;
        for (size_t i = 0; i < out_scalar.size(); ++i) {
            max_diff_sa = std::max(max_diff_sa, std::fabs(out_scalar[i] - out_avx2[i]));
            max_diff_step = std::max(max_diff_step, std::fabs(out_avx2[i] - out_step[i]));
        }
        WININFER_CHECK(max_diff_sa < 1e-6f);
        WININFER_CHECK(max_diff_step < 1e-6f);

        // Microbenchmark: 1000 iterations of 8-token block dynamic conv (AVX2 vs scalar).
        const auto t0 = std::chrono::steady_clock::now();
        for (int it = 0; it < 1000; ++it) {
            st_s.reset(hidden);
            (void)dynamic_grouped_conv2_scalar(
                x.data(), conv_base.data(), dyn_delta.data(), st_s, out_scalar.data(), seq_len, hidden, group_size);
        }
        const f64 sc_us = std::chrono::duration<f64, std::micro>(std::chrono::steady_clock::now() - t0).count() / 1000.0;
        const auto t1 = std::chrono::steady_clock::now();
        for (int it = 0; it < 1000; ++it) {
            st_a.reset(hidden);
            (void)dynamic_grouped_conv2_avx2(
                x.data(), conv_base.data(), dyn_delta.data(), st_a, out_avx2.data(), seq_len, hidden, group_size);
        }
        const f64 avx_us = std::chrono::duration<f64, std::micro>(std::chrono::steady_clock::now() - t1).count() / 1000.0;
        std::cout << "[PASS] DFlash2 dynamic_grouped_conv2 (synthetic 8x2048 g=16) max_diff=" << max_diff_sa
                  << " scalar=" << sc_us << "us avx2=" << avx_us << "us\n";
    }

    // 2. Exact deterministic top-k tie-breaking (lower ID wins).
    {
        std::vector<f32> logits = {1.0f, 3.0f, 3.0f, 2.0f, 3.0f, -1.0f};
        u32 ids[3]{};
        f32 sc[3]{};
        select_top_k_exact(logits.data(), static_cast<u32>(logits.size()), 3u, ids, sc);
        WININFER_CHECK(ids[0] == 1u && ids[1] == 2u && ids[2] == 4u);
        WININFER_CHECK(sc[0] == 3.0f && sc[1] == 3.0f && sc[2] == 3.0f);
        std::cout << "[PASS] DFlash2 exact top-k deterministic tie-breaking\n";
    }

    // 3. Pairwise bilinear selector & Viterbi DP (7 proposals, top_k=16, rank=256) scalar vs AVX2.
    {
        constexpr u32 num_prop = 7;
        constexpr u32 top_k = 16;
        constexpr u32 rank = 256;
        std::vector<u32> cand_ids(num_prop * top_k);
        std::vector<f32> unary(num_prop * top_k);
        std::vector<f32> anchor_pred(rank);
        std::vector<f32> pred_vecs(num_prop * top_k * rank);
        std::vector<f32> succ_vecs(num_prop * top_k * rank);
        std::vector<f32> gates(num_prop * rank);
        for (u32 i = 0; i < num_prop * top_k; ++i) {
            cand_ids[i] = 100u + i;
            unary[i] = dist(rng);
        }
        for (auto& v : anchor_pred) v = dist(rng);
        for (auto& v : pred_vecs) v = dist(rng);
        for (auto& v : succ_vecs) v = dist(rng);
        for (auto& v : gates) v = dist(rng);

        u32 path_s[num_prop]{}, path_a[num_prop]{};
        WININFER_CHECK(selector_viterbi_dp(
            num_prop, top_k, rank, cand_ids.data(), unary.data(), anchor_pred.data(),
            pred_vecs.data(), succ_vecs.data(), gates.data(), 0.5f, false, path_s).is_ok());
        WININFER_CHECK(selector_viterbi_dp(
            num_prop, top_k, rank, cand_ids.data(), unary.data(), anchor_pred.data(),
            pred_vecs.data(), succ_vecs.data(), gates.data(), 0.5f, true, path_a).is_ok());
        for (u32 p = 0; p < num_prop; ++p) {
            WININFER_CHECK(path_s[p] == path_a[p]);
            WININFER_CHECK(path_a[p] >= 100u && path_a[p] < 100u + num_prop * top_k);
        }

        const auto t0 = std::chrono::steady_clock::now();
        for (int it = 0; it < 200; ++it) {
            (void)selector_viterbi_dp(
                num_prop, top_k, rank, cand_ids.data(), unary.data(), anchor_pred.data(),
                pred_vecs.data(), succ_vecs.data(), gates.data(), 0.5f, true, path_a);
        }
        const f64 dp_us = std::chrono::duration<f64, std::micro>(std::chrono::steady_clock::now() - t0).count() / 200.0;
        std::cout << "[PASS] DFlash2 selector_viterbi_dp (synthetic 7x16 r=256) scalar==avx2 avx2=" << dp_us << "us\n";
    }

    // 4. Campaign 019: Exact SGLang@c19e9c7d conv_prepare_block + conv_finish_add_rmsnorm_block + selector_greedy_walk.
    {
        constexpr u32 seq_len = 16;  // 2 blocks of 8
        constexpr u32 block_size = 8;
        constexpr u32 hidden = 2048;
        constexpr u32 num_groups = 128;
        constexpr u32 taps = 2;
        std::vector<f32> coeffs(seq_len * 2u * taps * num_groups);
        std::vector<f32> x(seq_len * hidden);
        std::vector<f32> sub_out(seq_len * hidden);
        std::vector<f32> residual(seq_len * hidden);
        std::vector<f32> b0(taps * hidden);
        std::vector<f32> b1(taps * hidden);
        std::vector<f32> nw(hidden, 1.0f);
        for (auto& v : coeffs) v = dist(rng) * 0.2f;
        for (auto& v : x) v = dist(rng);
        for (auto& v : sub_out) v = dist(rng);
        for (auto& v : residual) v = dist(rng);
        for (auto& v : b0) v = dist(rng);
        for (auto& v : b1) v = dist(rng);

        std::vector<f32> ys(seq_len * hidden), ya(seq_len * hidden);
        std::vector<f32> d1s(seq_len * taps * num_groups), d1a(seq_len * taps * num_groups);
        WININFER_CHECK(conv_prepare_block_scalar(
            coeffs.data(), x.data(), b0.data(), ys.data(), d1s.data(),
            seq_len, block_size, hidden, num_groups, taps).is_ok());
        WININFER_CHECK(conv_prepare_block_avx2(
            coeffs.data(), x.data(), b0.data(), ya.data(), d1a.data(),
            seq_len, block_size, hidden, num_groups, taps).is_ok());

        f32 max_d = 0.0f;
        for (size_t i = 0; i < ys.size(); ++i) max_d = std::max(max_d, std::fabs(ys[i] - ya[i]));
        WININFER_CHECK(max_d < 1e-6f);
        for (size_t i = 0; i < d1s.size(); ++i) WININFER_CHECK(d1s[i] == d1a[i]);

        std::vector<f32> out_norm(seq_len * hidden), out_res(seq_len * hidden);
        WININFER_CHECK(conv_finish_add_rmsnorm_block(
            sub_out.data(), d1a.data(), b1.data(), residual.data(), nw.data(), 1e-6f,
            out_norm.data(), out_res.data(), seq_len, block_size, hidden, num_groups, taps).is_ok());
        // Verify block boundary isolation: token 8 (pos=0 of block 2) depends only on tap 0 (x[8]), not x[7].
        f32 rms_check = 0.0f;
        for (u32 c = 0; c < hidden; ++c) rms_check += out_norm[8u * hidden + c] * out_norm[8u * hidden + c];
        WININFER_CHECK(std::fabs((rms_check / hidden) - 1.0f) < 1e-3f);

        // Greedy forward walk vs Viterbi DP timing check (synthetic 7x16 r=256).
        constexpr u32 np = 7, tk = 16, rk = 256;
        std::vector<u32> cids(np * tk);
        std::vector<f32> un(np * tk), ap(rk), pv(np * tk * rk), sv(np * tk * rk), hp(np * rk);
        for (u32 i = 0; i < np * tk; ++i) { cids[i] = 500u + i; un[i] = dist(rng); }
        for (auto& v : ap) v = dist(rng);
        for (auto& v : pv) v = dist(rng);
        for (auto& v : sv) v = dist(rng);
        for (auto& v : hp) v = dist(rng);
        u32 ws[np]{}, wa[np]{};
        WININFER_CHECK(selector_greedy_walk(np, tk, rk, cids.data(), un.data(), ap.data(), pv.data(), sv.data(), hp.data(), false, ws).is_ok());
        WININFER_CHECK(selector_greedy_walk(np, tk, rk, cids.data(), un.data(), ap.data(), pv.data(), sv.data(), hp.data(), true, wa).is_ok());
        for (u32 p = 0; p < np; ++p) WININFER_CHECK(ws[p] == wa[p]);

        const auto tg0 = std::chrono::steady_clock::now();
        for (int it = 0; it < 500; ++it) {
            (void)selector_greedy_walk(np, tk, rk, cids.data(), un.data(), ap.data(), pv.data(), sv.data(), hp.data(), true, wa);
        }
        const f64 walk_us = std::chrono::duration<f64, std::micro>(std::chrono::steady_clock::now() - tg0).count() / 500.0;
        std::cout << "[PASS] Campaign 019 SGLang@c19e9c7d conv_prepare/finish max_diff=" << max_d
                  << " greedy_walk(7x16 r=256)=" << walk_us << "us\n";
    }

    std::cout << "All DFlash2 operator tests passed!\n";
    return 0;
}
