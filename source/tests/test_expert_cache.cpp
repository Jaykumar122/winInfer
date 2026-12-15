// WinInfer ExpertCache Unit Tests
// Owner: Agent B (Expert Cache Intelligence) / Agent G (Independent Auditor)

#include "test_assert.hpp"
#include "wininfer/cpu/quant_types.hpp"
#include "wininfer/cpu/thread_pool.hpp"
#include "wininfer/moe/expert_cache.hpp"
#include "wininfer/moe/moe_router.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <vector>

using namespace wininfer;
using namespace wininfer::moe;

int main() {
    // 1. LRU, LFU, SLRU, CostAware hit/miss + speculative pollution guard
    for (CachePolicy pol : {CachePolicy::LRU, CachePolicy::LFU, CachePolicy::SLRU, CachePolicy::CostAware}) {
        ExpertCache cache;
        ExpertCacheConfig cfg;
        cfg.enabled = true;
        cfg.copy_weights = true;
        cfg.policy = pol;
        cfg.slot_bytes = 64ULL * 3ULL;
        cfg.capacity_bytes = cfg.slot_bytes * 4ULL; // 4 slots
        cache.init(cfg);

        std::vector<u8> g(64, 0x11), u(64, 0x22), d(64, 0x33);
        const u64 gen = cache.generation_id();

        // Warm 4 active experts twice so they become frequent/protected
        for (int round = 0; round < 3; ++round) {
            for (u32 e = 0; e < 4; ++e) {
                g[0] = static_cast<u8>(e + 1);
                auto v = cache.lookup_or_admit(0, e, g.data(), 64, u.data(), 64, d.data(), 64, false, gen);
                WININFER_CHECK(v.gate_ptr != nullptr && v.gate_ptr[0] == static_cast<u8>(e + 1));
                WININFER_CHECK(v.up_ptr[0] == 0x22 && v.down_ptr[0] == 0x33);
                if (round > 0) WININFER_CHECK(v.hit);
            }
        }

        // Speculative scan of 4 different experts: CostAware blocks polluting protected active slots
        for (u32 e = 10; e < 14; ++e) {
            g[0] = static_cast<u8>(e + 1);
            auto v = cache.lookup_or_admit(0, e, g.data(), 64, u.data(), 64, d.data(), 64, true, gen);
            WININFER_CHECK(v.gate_ptr[0] == static_cast<u8>(e + 1));
        }

        const auto st = cache.stats();
        WININFER_CHECK(st.lookups == 16ULL);
        WININFER_CHECK(st.hits == 8ULL);
        if (pol == CachePolicy::CostAware) {
            WININFER_CHECK(st.speculative_blocks == 4ULL);
            WININFER_CHECK(cache.contains(0, 0) && cache.contains(0, 3));
        }
    }

    // 2. Generation-ID stale completion guard
    {
        ExpertCache cache;
        ExpertCacheConfig cfg;
        cfg.enabled = true;
        cfg.copy_weights = false;
        cfg.slot_bytes = 192ULL;
        cfg.capacity_bytes = 384ULL;
        cache.init(cfg);
        const u64 old_gen = cache.generation_id();
        cache.reset();
        WININFER_CHECK(cache.generation_id() > old_gen);
        u8 buf[64] = {};
        auto v = cache.lookup_or_admit(0, 5, buf, 64, buf, 64, buf, 64, false, old_gen);
        WININFER_CHECK(!v.hit);
        WININFER_CHECK(cache.stats().lookups == 0ULL);
    }

    // 3. Differential test: MoeBackend::CpuBatched vs MoeBackend::Reference
    auto test_moe_batch_equivalence = []() {
        constexpr u32 kNumExperts = 32;
        constexpr u32 kTopK = 8;
        constexpr u32 kHidden = 256;
        constexpr u32 kMoeInter = 256;
        constexpr u32 kSharedInter = 256;

        u32 rng = 0x12345678u;
        auto next_u32 = [&rng]() -> u32 {
            rng = rng * 1664525u + 1013904223u;
            return rng;
        };
        auto next_f32 = [&next_u32](f32 scale) -> f32 {
            const f32 u = static_cast<f32>(next_u32() & 0xFFFFu) / 65535.0f;
            return (u * 2.0f - 1.0f) * scale;
        };

        auto fill_q4k_blocks = [&](std::vector<u8>& buf, u64 total_rows, u64 cols) {
            const u64 nb_per_row = cols / cpu::kQK_K;
            buf.resize(total_rows * nb_per_row * sizeof(cpu::BlockQ4_K));
            auto* blocks = reinterpret_cast<cpu::BlockQ4_K*>(buf.data());
            for (u64 i = 0; i < total_rows * nb_per_row; ++i) {
                blocks[i].d = cpu::fp32_to_fp16(0.015f);
                blocks[i].dmin = cpu::fp32_to_fp16(0.004f);
                for (u32 s = 0; s < 12u; ++s) {
                    blocks[i].scales[s] = static_cast<u8>((next_u32() & 0x0Fu) | 0x10u);
                }
                for (u32 q = 0; q < cpu::kQK_K / 2u; ++q) {
                    blocks[i].qs[q] = static_cast<u8>(next_u32() & 0xFFu);
                }
            }
        };

        auto fill_q8_0_blocks = [&](std::vector<u8>& buf, u64 total_rows, u64 cols) {
            const u64 nb_per_row = cols / cpu::kQK8_0;
            buf.resize(total_rows * nb_per_row * sizeof(cpu::BlockQ8_0));
            auto* blocks = reinterpret_cast<cpu::BlockQ8_0*>(buf.data());
            for (u64 i = 0; i < total_rows * nb_per_row; ++i) {
                blocks[i].d = cpu::fp32_to_fp16(0.02f);
                for (u32 q = 0; q < cpu::kQK8_0; ++q) {
                    blocks[i].qs[q] = static_cast<i8>(static_cast<i32>(next_u32() % 63u) - 31);
                }
            }
        };

        std::vector<f32> router_w(static_cast<u64>(kNumExperts) * kHidden);
        for (f32& v : router_w) {
            v = next_f32(0.25f);
        }

        std::vector<u8> gate_exps;
        std::vector<u8> up_exps;
        std::vector<u8> down_exps;
        fill_q4k_blocks(gate_exps, static_cast<u64>(kNumExperts) * kMoeInter, kHidden);
        fill_q4k_blocks(up_exps, static_cast<u64>(kNumExperts) * kMoeInter, kHidden);
        fill_q4k_blocks(down_exps, static_cast<u64>(kNumExperts) * kHidden, kMoeInter);

        std::vector<u8> shared_gate;
        std::vector<u8> shared_up;
        std::vector<u8> shared_down;
        fill_q8_0_blocks(shared_gate, kSharedInter, kHidden);
        fill_q8_0_blocks(shared_up, kSharedInter, kHidden);
        fill_q8_0_blocks(shared_down, kHidden, kSharedInter);

        std::vector<f32> shared_out_gate(kHidden);
        for (f32& v : shared_out_gate) {
            v = next_f32(0.2f);
        }

        MoeLayerWeights weights{};
        weights.num_experts = kNumExperts;
        weights.top_k = kTopK;
        weights.hidden_size = kHidden;
        weights.moe_intermediate_size = kMoeInter;
        weights.shared_intermediate_size = kSharedInter;
        weights.norm_topk_prob = true;

        weights.router_weight = reinterpret_cast<const u8*>(router_w.data());
        weights.router_ggml_type = cpu::kGGMLTypeF32;

        weights.gate_exps_data = gate_exps.data();
        weights.gate_exps_type = cpu::kGGMLTypeQ4_K;
        weights.up_exps_data = up_exps.data();
        weights.up_exps_type = cpu::kGGMLTypeQ4_K;
        weights.down_exps_data = down_exps.data();
        weights.down_exps_type = cpu::kGGMLTypeQ4_K;

        weights.shared_gate_data = shared_gate.data();
        weights.shared_gate_type = cpu::kGGMLTypeQ8_0;
        weights.shared_up_data = shared_up.data();
        weights.shared_up_type = cpu::kGGMLTypeQ8_0;
        weights.shared_down_data = shared_down.data();
        weights.shared_down_type = cpu::kGGMLTypeQ8_0;
        weights.shared_out_gate_data = reinterpret_cast<const u8*>(shared_out_gate.data());
        weights.shared_out_gate_type = cpu::kGGMLTypeF32;

        cpu::ThreadPool pool(4);
        MoeWorkspace ws_ref;
        ws_ref.backend = MoeBackend::Reference;

        MoeWorkspace ws_batched;
        ws_batched.backend = MoeBackend::CpuBatched;
        ws_batched.init(pool.num_threads());

        for (u32 batch_m : {1u, 2u, 3u, 4u, 8u, 16u, 32u}) {
            std::vector<f32> input_batch(static_cast<u64>(batch_m) * kHidden);
            for (f32& v : input_batch) {
                v = next_f32(0.5f);
            }

            std::vector<f32> out_ref(static_cast<u64>(batch_m) * kHidden, 0.0f);
            std::vector<f32> out_batched(static_cast<u64>(batch_m) * kHidden, 0.0f);

            const Status st_ref = run_moe_layer_batch(pool, weights, input_batch.data(), out_ref.data(), batch_m, ws_ref);
            WININFER_CHECK(st_ref.is_ok());

            const Status st_batched = run_moe_layer_batch(pool, weights, input_batch.data(), out_batched.data(), batch_m, ws_batched);
            WININFER_CHECK(st_batched.is_ok());

            f32 max_abs = 0.0f;
            f32 max_ref = 0.0f;
            f64 dot = 0.0;
            f64 norm_ref = 0.0;
            f64 norm_batched = 0.0;
            for (u64 i = 0; i < out_ref.size(); ++i) {
                const f32 ar = std::abs(out_ref[i]);
                if (ar > max_ref) max_ref = ar;
                const f32 diff = std::abs(out_ref[i] - out_batched[i]);
                if (diff > max_abs) {
                    max_abs = diff;
                }
                dot += static_cast<f64>(out_ref[i]) * static_cast<f64>(out_batched[i]);
                norm_ref += static_cast<f64>(out_ref[i]) * static_cast<f64>(out_ref[i]);
                norm_batched += static_cast<f64>(out_batched[i]) * static_cast<f64>(out_batched[i]);
            }
            const f64 denom = std::sqrt(norm_ref) * std::sqrt(norm_batched);
            const f64 cos_sim = (denom > 0.0) ? (dot / denom) : 1.0;
            const f32 rel_err = max_abs / std::max(1.0f, max_ref);

            if (!(rel_err < 1e-4f)) {
                std::cerr << "[DIAG] moe batch_m=" << batch_m << " max_abs=" << max_abs << " max_ref=" << max_ref << " rel=" << rel_err << " cos_sim=" << cos_sim << "\n";
            }
            WININFER_CHECK(rel_err < 1e-4f);
            WININFER_CHECK(cos_sim > 0.999999);

            if (batch_m >= 8u) {
                WININFER_CHECK(ws_batched.batch_stats.unique_experts > 0u);
                WININFER_CHECK(ws_batched.batch_stats.total_assignments == static_cast<u64>(batch_m) * kTopK);
                WININFER_CHECK(ws_batched.batch_stats.barriers > 0u);
            }
        }
    };
    test_moe_batch_equivalence();

    std::cout << "[PASS] wininfer_test_expert_cache\n";
    return 0;
}
