// WinInfer Expert Cache Intelligence (LRU, LFU, SLRU, Cost-Aware)
// Owner: Agent B (Expert Cache Intelligence)

#include "wininfer/moe/expert_cache.hpp"

#include <algorithm>
#include <cstring>

namespace wininfer::moe {

void ExpertCache::init(const ExpertCacheConfig& cfg) {
    std::lock_guard<std::mutex> lk(mutex_);
    cfg_ = cfg;
    stats_ = ExpertCacheStats{};
    tick_ = 0;
    generation_id_.fetch_add(1, std::memory_order_acq_rel);
    index_.clear();

    if (!cfg_.enabled || cfg_.capacity_bytes < cfg_.slot_bytes || cfg_.slot_bytes == 0) {
        capacity_slots_ = 0;
        slots_.clear();
        arena_.clear();
        initialized_ = true;
        return;
    }

    capacity_slots_ = cfg_.capacity_bytes / cfg_.slot_bytes;
    slots_.assign(static_cast<size_t>(capacity_slots_), SlotEntry{});
    for (u32 i = 0; i < static_cast<u32>(capacity_slots_); ++i) {
        slots_[i].slot_idx = i;
    }
    stats_.capacity_slots = capacity_slots_;

    aligned_slot_stride_ = (cfg_.slot_bytes + 63ULL) & ~63ULL;
    if (cfg_.copy_weights) {
        arena_.resize(static_cast<size_t>(capacity_slots_ * aligned_slot_stride_ + 64ULL));
    } else {
        arena_.clear();
    }
    initialized_ = true;
}

void ExpertCache::reset() {
    std::lock_guard<std::mutex> lk(mutex_);
    stats_ = ExpertCacheStats{};
    stats_.capacity_slots = capacity_slots_;
    tick_ = 0;
    generation_id_.fetch_add(1, std::memory_order_acq_rel);
    index_.clear();
    for (auto& s : slots_) {
        s.key = 0;
        s.last_tick = 0;
        s.freq = 0;
        s.in_protected = false;
        s.is_speculative = false;
        s.valid = false;
    }
}

ExpertCacheStats ExpertCache::stats() const noexcept {
    std::lock_guard<std::mutex> lk(mutex_);
    return stats_;
}

bool ExpertCache::contains(u32 layer, u32 expert_id) const noexcept {
    if (!enabled()) return false;
    std::lock_guard<std::mutex> lk(mutex_);
    return index_.find(make_key(layer, expert_id)) != index_.end();
}

u32 ExpertCache::select_victim_locked(bool incoming_speculative) noexcept {
    // 1. Free slot first
    for (u32 i = 0; i < static_cast<u32>(capacity_slots_); ++i) {
        if (!slots_[i].valid) {
            return i;
        }
    }

    u32 victim = 0u;
    switch (cfg_.policy) {
        case CachePolicy::LRU: {
            u64 best_tick = UINT64_MAX;
            for (u32 i = 0; i < static_cast<u32>(capacity_slots_); ++i) {
                if (slots_[i].last_tick < best_tick) {
                    best_tick = slots_[i].last_tick;
                    victim = i;
                }
            }
            break;
        }
        case CachePolicy::LFU: {
            u32 best_freq = UINT32_MAX;
            u64 best_tick = UINT64_MAX;
            for (u32 i = 0; i < static_cast<u32>(capacity_slots_); ++i) {
                if (slots_[i].freq < best_freq ||
                    (slots_[i].freq == best_freq && slots_[i].last_tick < best_tick)) {
                    best_freq = slots_[i].freq;
                    best_tick = slots_[i].last_tick;
                    victim = i;
                }
            }
            break;
        }
        case CachePolicy::SLRU: {
            // Prefer evicting from probation (!in_protected) first
            u64 best_prob_tick = UINT64_MAX;
            bool found_prob = false;
            u64 best_prot_tick = UINT64_MAX;
            u32 prot_victim = 0u;
            for (u32 i = 0; i < static_cast<u32>(capacity_slots_); ++i) {
                if (!slots_[i].in_protected) {
                    if (!found_prob || slots_[i].last_tick < best_prob_tick) {
                        found_prob = true;
                        best_prob_tick = slots_[i].last_tick;
                        victim = i;
                    }
                } else if (slots_[i].last_tick < best_prot_tick) {
                    best_prot_tick = slots_[i].last_tick;
                    prot_victim = i;
                }
            }
            if (!found_prob) {
                victim = prot_victim;
            }
            break;
        }
        case CachePolicy::CostAware:
        default: {
            // Score combines frequency + recency; speculative entries cannot evict protected high-freq slots.
            f64 worst_score = 1e30;
            bool found = false;
            for (u32 i = 0; i < static_cast<u32>(capacity_slots_); ++i) {
                const auto& s = slots_[i];
                if (incoming_speculative && s.in_protected && s.freq >= 3u) {
                    continue;
                }
                const f64 age = static_cast<f64>((tick_ > s.last_tick) ? (tick_ - s.last_tick) : 1ULL);
                f64 score = (static_cast<f64>(s.freq) + 1.0) / (1.0 + 0.02 * age);
                if (s.in_protected) score *= 2.0;
                if (s.is_speculative) score *= 0.5;
                if (!found || score < worst_score) {
                    found = true;
                    worst_score = score;
                    victim = i;
                }
            }
            if (!found) {
                // Fallback to oldest slot if all slots are protected high-freq
                u64 best_tick = UINT64_MAX;
                for (u32 i = 0; i < static_cast<u32>(capacity_slots_); ++i) {
                    if (slots_[i].last_tick < best_tick) {
                        best_tick = slots_[i].last_tick;
                        victim = i;
                    }
                }
            }
            break;
        }
    }
    return victim;
}

CachedExpertView ExpertCache::lookup_or_admit(
    u32 layer,
    u32 expert_id,
    const u8* mmap_gate, u64 gate_bytes,
    const u8* mmap_up, u64 up_bytes,
    const u8* mmap_down, u64 down_bytes,
    bool is_speculative,
    u64 expected_gen) {

    CachedExpertView view{mmap_gate, mmap_up, mmap_down, false};
    if (!enabled()) {
        return view;
    }

    const u64 cur_gen = generation_id_.load(std::memory_order_acquire);
    if (expected_gen != 0 && expected_gen != cur_gen) {
        return view;
    }

    std::lock_guard<std::mutex> lk(mutex_);
    ++tick_;
    ++stats_.lookups;

    // Periodic frequency aging (TinyLFU style) every 4096 lookups
    if ((tick_ & 4095ULL) == 0ULL) {
        for (auto& s : slots_) {
            if (s.valid && s.freq > 1u) s.freq >>= 1;
        }
    }

    const u64 key = make_key(layer, expert_id);
    const u64 entry_bytes = gate_bytes + up_bytes + down_bytes;
    auto it = index_.find(key);
    if (it != index_.end()) {
        SlotEntry& s = slots_[it->second];
        s.last_tick = tick_;
        if (s.freq < 65000u) ++s.freq;
        if (!is_speculative) {
            s.is_speculative = false;
            // Promote to protected on 2nd active hit (capped at 75% capacity)
            if (s.freq >= 2u) {
                s.in_protected = true;
            }
        }
        ++stats_.hits;
        stats_.bytes_served_from_cache += entry_bytes;
        view.hit = true;
        if (cfg_.copy_weights && entry_bytes <= aligned_slot_stride_) {
            const u8* base = arena_.data() + static_cast<size_t>(s.slot_idx * aligned_slot_stride_);
            const uintptr_t addr = reinterpret_cast<uintptr_t>(base);
            const u8* abase = reinterpret_cast<const u8*>((addr + 63ULL) & ~63ULL);
            view.gate_ptr = abase;
            view.up_ptr   = abase + gate_bytes;
            view.down_ptr = abase + gate_bytes + up_bytes;
        }
        return view;
    }

    // Miss
    ++stats_.misses;
    stats_.bytes_fetched_on_miss += entry_bytes;
    if (is_speculative) {
        ++stats_.speculative_admissions;
    }

    // Cost-aware speculative admission guard: if cache is full and incoming is speculative
    // and all slots are protected active experts, skip polluting the cache.
    if (is_speculative && cfg_.policy == CachePolicy::CostAware && stats_.active_slots >= capacity_slots_) {
        bool any_evictable = false;
        for (const auto& s : slots_) {
            if (!s.valid || !s.in_protected || s.freq < 3u) {
                any_evictable = true;
                break;
            }
        }
        if (!any_evictable) {
            ++stats_.speculative_blocks;
            return view;
        }
    }

    const u32 victim = select_victim_locked(is_speculative);
    SlotEntry& vs = slots_[victim];
    if (vs.valid) {
        index_.erase(vs.key);
        ++stats_.evictions;
    } else {
        ++stats_.active_slots;
    }

    vs.key = key;
    vs.last_tick = tick_;
    vs.freq = 1u;
    vs.in_protected = false;
    vs.is_speculative = is_speculative;
    vs.valid = true;
    index_[key] = victim;

    if (cfg_.copy_weights && entry_bytes <= aligned_slot_stride_ && mmap_gate && mmap_up && mmap_down) {
        u8* raw_base = arena_.data() + static_cast<size_t>(victim * aligned_slot_stride_);
        const uintptr_t addr = reinterpret_cast<uintptr_t>(raw_base);
        u8* abase = reinterpret_cast<u8*>((addr + 63ULL) & ~63ULL);
        std::memcpy(abase, mmap_gate, static_cast<size_t>(gate_bytes));
        std::memcpy(abase + gate_bytes, mmap_up, static_cast<size_t>(up_bytes));
        std::memcpy(abase + gate_bytes + up_bytes, mmap_down, static_cast<size_t>(down_bytes));
        stats_.staging_copy_bytes += entry_bytes;
        view.gate_ptr = abase;
        view.up_ptr   = abase + gate_bytes;
        view.down_ptr = abase + gate_bytes + up_bytes;
    }
    return view;
}

}  // namespace wininfer::moe
