#pragma once
// WinInfer Expert Cache Intelligence (LRU, LFU, SLRU, Cost-Aware)
// Owner: Agent B (Expert Cache Intelligence)
//
// Correctness rules:
// - Target router remains 100% authoritative; cache never substitutes a different expert.
// - Missing required experts are always served/fetched safely.
// - Generation IDs prevent stale asynchronous completions from publishing invalid entries.
// - Speculative admissions are isolated from evicting protected active experts under SLRU/CostAware.

#include "wininfer/core/types.hpp"

#include <atomic>
#include <cstdint>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace wininfer::moe {

enum class CachePolicy : u8 {
    LRU = 0,
    LFU = 1,
    SLRU = 2,
    CostAware = 3
};

inline const char* cache_policy_name(CachePolicy p) noexcept {
    switch (p) {
        case CachePolicy::LRU:       return "lru";
        case CachePolicy::LFU:       return "lfu";
        case CachePolicy::SLRU:      return "slru";
        case CachePolicy::CostAware: return "cost_aware";
        default:                     return "unknown";
    }
}

struct ExpertCacheConfig {
    bool enabled = false;
    bool copy_weights = false;  // true = copy gate/up/down into contiguous aligned RAM arena; false = zero-copy residency tracking
    CachePolicy policy = CachePolicy::CostAware;
    u64 capacity_bytes = 512ULL * 1024ULL * 1024ULL;
    u64 slot_bytes = 2359296ULL; // 2.25 MiB per Q4_K expert (gate+up+down)
    u32 num_layers = 40;
    u32 num_experts = 256;
};

struct ExpertCacheStats {
    u64 lookups = 0;
    u64 hits = 0;
    u64 misses = 0;
    u64 evictions = 0;
    u64 speculative_admissions = 0;
    u64 speculative_blocks = 0;
    u64 bytes_served_from_cache = 0;
    u64 bytes_fetched_on_miss = 0;
    u64 staging_copy_bytes = 0;
    u64 active_slots = 0;
    u64 capacity_slots = 0;

    f64 hit_rate() const noexcept {
        return lookups > 0 ? static_cast<f64>(hits) / static_cast<f64>(lookups) : 0.0;
    }
};

struct CachedExpertView {
    const u8* gate_ptr = nullptr;
    const u8* up_ptr = nullptr;
    const u8* down_ptr = nullptr;
    bool hit = false;
};

class ExpertCache {
public:
    void init(const ExpertCacheConfig& cfg);
    void reset();

    bool enabled() const noexcept { return initialized_ && cfg_.enabled && capacity_slots_ > 0; }
    const ExpertCacheConfig& config() const noexcept { return cfg_; }
    ExpertCacheStats stats() const noexcept;
    u64 generation_id() const noexcept { return generation_id_.load(std::memory_order_acquire); }

    // Look up (layer, expert_id); on miss, admits (and optionally copies) using configured policy.
    // Returns pointers to use (either contiguous arena if copy_weights=true, or original mmap pointers).
    CachedExpertView lookup_or_admit(
        u32 layer,
        u32 expert_id,
        const u8* mmap_gate, u64 gate_bytes,
        const u8* mmap_up, u64 up_bytes,
        const u8* mmap_down, u64 down_bytes,
        bool is_speculative = false,
        u64 expected_gen = 0);

    // Lightweight residency query without mutating cache or counters.
    bool contains(u32 layer, u32 expert_id) const noexcept;

private:
    struct SlotEntry {
        u64 key = 0;
        u64 last_tick = 0;
        u32 freq = 0;
        u32 slot_idx = 0;
        bool in_protected = false;
        bool is_speculative = false;
        bool valid = false;
    };

    static u64 make_key(u32 layer, u32 expert_id) noexcept {
        return (static_cast<u64>(layer) << 32) | static_cast<u64>(expert_id);
    }

    u32 select_victim_locked(bool incoming_speculative) noexcept;

    ExpertCacheConfig cfg_{};
    ExpertCacheStats stats_{};
    u64 capacity_slots_ = 0;
    u64 tick_ = 0;
    std::atomic<u64> generation_id_{1};
    bool initialized_ = false;

    mutable std::mutex mutex_;
    std::vector<SlotEntry> slots_;
    std::unordered_map<u64, u32> index_; // key -> slot_idx
    std::vector<u8> arena_;              // contiguous 64-byte-aligned backing buffer if copy_weights=true
    u64 aligned_slot_stride_ = 0;
};

}  // namespace wininfer::moe
