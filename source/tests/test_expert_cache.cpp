// WinInfer ExpertCache Unit Tests
// Owner: Agent B (Expert Cache Intelligence) / Agent G (Independent Auditor)

#include "test_assert.hpp"
#include "wininfer/moe/expert_cache.hpp"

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

    std::cout << "[PASS] wininfer_test_expert_cache\n";
    return 0;
}
