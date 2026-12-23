#pragma once
// Owner: Agent D (WinInfer Campaign 008)
// 3-Tier KV Cache Hierarchy: GPU VRAM Staging -> System RAM Staging Pool -> SSD KvBlockStore

#include "wininfer/core/status.hpp"
#include "wininfer/core/types.hpp"
#include "wininfer/kv/kv_block_store.hpp"
#include "wininfer/kv/kv_quant.hpp"
#include "wininfer/kv/kv_types.hpp"

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <mutex>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace wininfer::kv {

class KvHierarchy {
public:
    KvHierarchy() = default;
    ~KvHierarchy();

    KvHierarchy(const KvHierarchy&) = delete;
    KvHierarchy& operator=(const KvHierarchy&) = delete;

    Status init(const KvMemoryConfig& config,
                u32 num_kv_layers,
                u32 num_kv_heads,
                u32 head_dim,
                u64 model_rev_hash = 0,
                u64 kv_layout_hash = 0,
                u32 sequence_id = 0);

    Status shutdown();

    Status append_token(u32 layer_id, u32 pos, const f32* k, const f32* v);

    Status append_batch(u32 layer_id, u32 start_pos, u32 count, const f32* k_batch, const f32* v_batch);

    Status get_token_kv(u32 layer_id, u32 pos, f32* out_k, f32* out_v);

    Status get_block_view(u32 layer_id,
                          u32 block_idx,
                          const f32*& out_k,
                          const f32*& out_v,
                          u32& out_token_count,
                          bool pin = false);

    void unpin_block(u32 layer_id, u32 block_idx);

    Status prefetch_blocks(u32 layer_id, const std::vector<u32>& block_indices);

    Status truncate(u32 new_seq_len);

    Status drain();

    KvCacheTelemetry telemetry() const;
    KvCacheMode effective_mode() const;
    u32 seq_len() const;
    u32 block_size_tokens() const noexcept { return config_.block_size_tokens; }
    bool is_initialized() const noexcept { return initialized_.load(std::memory_order_acquire); }

private:
    enum class Tier : u8 {
        Ram = 0,
        Ssd = 1
    };

    struct BlockKey {
        u32 layer_id = 0;
        u32 block_idx = 0;

        bool operator==(const BlockKey& other) const noexcept = default;
    };

    struct BlockKeyHash {
        size_t operator()(const BlockKey& k) const noexcept {
            const u64 combined = (static_cast<u64>(k.layer_id) << 32) | static_cast<u64>(k.block_idx);
            u64 h = combined ^ (combined >> 30);
            h *= 0xbf58476d1ce4e5b9ULL;
            h ^= h >> 27;
            h *= 0x94d049bb133111ebULL;
            h ^= h >> 31;
            return static_cast<size_t>(h);
        }
    };

    struct ResidentBlock {
        BlockKey key{};
        Tier tier = Tier::Ram;
        u32 token_count = 0;
        bool is_active = false;
        bool dirty = false;
        bool on_ssd = false;
        bool compressed_in_ram = false;
        bool in_flight_write = false;
        bool in_flight_prefetch = false;
        bool evict_after_write = false;
        bool prefetched_unused = false;
        u32 pin_count = 0;

        u64 last_access_tick = 0;
        u64 access_count = 0;
        u64 generation = 0;
        u64 ram_bytes = 0;
        u64 vram_bytes = 0;
        u64 logical_bytes = 0;

        // Active or uncompressed RAM storage
        std::vector<f32> k_f32;
        std::vector<f32> v_f32;

        // Compressed RAM storage (when compression != NoneF32 and block is sealed)
        std::vector<u8> k_comp;
        std::vector<u8> v_comp;

        // Optional GPU VRAM staging pointers
        void* k_vram = nullptr;
        void* v_vram = nullptr;
    };

    struct LayerScratch {
        bool valid = false;
        u32 block_idx = 0;
        u32 token_count = 0;
        u64 generation = 0;
        std::vector<f32> k;
        std::vector<f32> v;
    };

    struct PendingWrite {
        BlockKey key{};
        u32 token_count = 0;
        std::vector<u8> payload;
    };

    Status ensure_block_store_locked();
    Status seal_block_locked(ResidentBlock& blk, std::vector<PendingWrite>& out_writes);
    Status ensure_ram_budget_locked(std::unique_lock<std::mutex>& lock,
                                    u64 required_bytes,
                                    const BlockKey* exclude_key,
                                    std::vector<PendingWrite>& out_writes);
    void dispatch_writes(std::vector<PendingWrite>& writes);
    void wait_async_ops_locked(std::unique_lock<std::mutex>& lock);
    Status encode_block_payload(const ResidentBlock& blk, std::vector<u8>& out_payload);
    Status decode_block_to_scratch_locked(u32 layer_id, const ResidentBlock& blk);
    Status materialize_f32_locked(ResidentBlock& blk);
    void release_ram_buffers_locked(ResidentBlock& blk);
    void release_vram_buffers_locked(ResidentBlock& blk);
    void stage_block_to_vram_locked(ResidentBlock& blk);
    void recover_existing_blocks_locked();

    KvMemoryConfig config_{};
    KvCacheMode effective_mode_ = KvCacheMode::RamOnly;
    u32 num_kv_layers_ = 0;
    u32 num_kv_heads_ = 0;
    u32 head_dim_ = 0;
    u32 tokens_stride_ = 0;
    u64 model_rev_hash_ = 0;
    u64 kv_layout_hash_ = 0;
    u32 sequence_id_ = 0;
    u32 max_payload_bytes_ = 0;
    u64 f32_block_bytes_ = 0;

    std::atomic<bool> initialized_{false};
    std::atomic<bool> shutting_down_{false};
    bool block_store_initialized_ = false;
    KvBlockStore block_store_;

    mutable std::mutex mutex_;
    std::condition_variable async_cv_;
    u64 pending_writes_ = 0;
    u64 pending_prefetches_ = 0;

    std::unordered_map<BlockKey, ResidentBlock, BlockKeyHash> blocks_;
    std::vector<u32> active_block_per_layer_;
    std::vector<bool> has_active_block_per_layer_;
    std::vector<LayerScratch> scratch_;

    u32 seq_len_ = 0;
    u64 tick_counter_ = 0;
    u64 resident_ram_bytes_ = 0;
    u64 resident_vram_bytes_ = 0;
    u64 allocated_bytes_ = 0;
    bool pressure_active_ = false;
    u64 pressure_check_counter_ = 0;
    u64 cached_avail_phys_bytes_ = 0;

    // Telemetry counters
    u64 hits_ = 0;
    u64 misses_ = 0;
    u64 evictions_ = 0;
    u64 prefetch_issued_ = 0;
    u64 prefetch_hits_ = 0;
    u64 prefetch_wasted_ = 0;
    u64 encode_us_ = 0;
    u64 decode_us_ = 0;
    std::atomic<u64> ssd_read_us_{0};
    std::atomic<u64> ssd_write_us_{0};
    u64 vram_hits_ = 0;
    u64 h2d_bytes_ = 0;
    u64 d2h_bytes_ = 0;
};

}  // namespace wininfer::kv
