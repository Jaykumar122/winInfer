#pragma once
// Owner: Agent B (SSD-Backed KV Storage, WinInfer Campaign 008)
// Bounded SSD KV Block Store backed by WinInfer AsyncIoEngine (IOCP)

#include "wininfer/core/status.hpp"
#include "wininfer/core/types.hpp"
#include "wininfer/kv/kv_types.hpp"
#include "wininfer/storage/async_io.hpp"

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <filesystem>
#include <functional>
#include <list>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace wininfer::kv {

struct KvBlockKey {
    u32 layer_id = 0;
    u32 sequence_id = 0;
    u32 block_idx = 0;

    bool operator==(const KvBlockKey& other) const noexcept = default;
};

struct KvBlockKeyHash {
    size_t operator()(const KvBlockKey& k) const noexcept {
        u64 h = 14695981039346656037ULL;
        auto mix = [&h](u32 v) noexcept {
            h ^= static_cast<u64>(v);
            h *= 1099511628211ULL;
            h ^= (h >> 33);
        };
        mix(k.layer_id);
        mix(k.sequence_id);
        mix(k.block_idx);
        return static_cast<size_t>(h);
    }
};

constexpr u32 kKvDiskBlockMagic = 0x57494B56U;  // "WIKV"
constexpr u32 kKvDiskBlockVersion = 1U;
constexpr u32 kKvSlotAlignment = 4096U;

#pragma pack(push, 1)
struct alignas(64) KvDiskBlockHeader {
    u32 magic = kKvDiskBlockMagic;
    u32 version = kKvDiskBlockVersion;
    u64 model_rev_hash = 0;
    u64 kv_layout_hash = 0;
    u32 layer_id = 0;
    u32 sequence_id = 0;
    u32 block_idx = 0;
    u32 token_count = 0;
    u32 compression = 0;
    u32 payload_bytes = 0;
    u64 payload_checksum = 0;
    u64 header_checksum = 0;
    u64 write_seq = 0;
    u8 reserved[56]{};
};
#pragma pack(pop)

static_assert(sizeof(KvDiskBlockHeader) == 128, "KvDiskBlockHeader must be 128 bytes");
static_assert(alignof(KvDiskBlockHeader) == 64, "KvDiskBlockHeader must be 64-byte aligned");

class KvBlockStore {
public:
    KvBlockStore() = default;
    ~KvBlockStore();

    KvBlockStore(const KvBlockStore&) = delete;
    KvBlockStore& operator=(const KvBlockStore&) = delete;

    Status init(const std::string& cache_dir,
                u64 ssd_budget_bytes,
                u32 max_payload_bytes,
                u64 model_rev_hash,
                u64 kv_layout_hash,
                bool unbuffered_direct = false);

    Status shutdown();

    Status write_block(const KvBlockKey& key,
                       u32 token_count,
                       KvCompression comp,
                       const u8* payload,
                       u32 payload_bytes);

    Status write_block_async(const KvBlockKey& key,
                             u32 token_count,
                             KvCompression comp,
                             const u8* payload,
                             u32 payload_bytes,
                             std::function<void(Status)> cb,
                             u64* out_req_id = nullptr);

    Status read_block(const KvBlockKey& key,
                      std::vector<u8>& out_payload,
                      u32& out_token_count,
                      KvCompression& out_comp);

    Status read_block_async(const KvBlockKey& key,
                            std::function<void(Status, std::vector<u8>, u32, KvCompression)> cb,
                            u64* out_req_id = nullptr);

    Status cancel_request(u64 req_id);
    Status drain();

    bool contains(const KvBlockKey& key) const;
    void erase_from(u32 sequence_id, u32 min_block_idx);
    Status recover_from_disk();

    u64 ssd_reads() const noexcept { return ssd_reads_.load(std::memory_order_relaxed); }
    u64 ssd_writes() const noexcept { return ssd_writes_.load(std::memory_order_relaxed); }
    u64 ssd_read_bytes() const noexcept { return ssd_read_bytes_.load(std::memory_order_relaxed); }
    u64 ssd_write_bytes() const noexcept { return ssd_write_bytes_.load(std::memory_order_relaxed); }
    u64 evictions() const noexcept { return evictions_.load(std::memory_order_relaxed); }
    u64 checksum_errors() const noexcept { return checksum_errors_.load(std::memory_order_relaxed); }
    u64 model_mismatches() const noexcept { return model_mismatches_.load(std::memory_order_relaxed); }
    u64 resident_ssd_bytes() const noexcept { return resident_ssd_bytes_.load(std::memory_order_relaxed); }

    u32 max_slots() const noexcept { return max_slots_; }
    u32 slot_stride_bytes() const noexcept { return slot_stride_bytes_; }
    bool is_initialized() const noexcept { return initialized_.load(std::memory_order_acquire); }

private:
    struct SlotEntry {
        bool occupied = false;
        bool detached = false;
        u32 in_flight_ops = 0;
        KvBlockKey key{};
        u32 token_count = 0;
        KvCompression compression = KvCompression::NoneF32;
        u32 payload_bytes = 0;
        u64 write_seq = 0;
        std::list<u32>::iterator lru_iter;
    };

    void touch_lru_locked(u32 slot_idx);
    Status allocate_slot_locked(const KvBlockKey& key, u32& out_slot_idx);
    void release_detached_slot_locked(u32 slot_idx);
    void wait_pending_callbacks();

    std::filesystem::path slab_path_;
    u64 ssd_budget_bytes_ = 0;
    u32 max_payload_bytes_ = 0;
    u32 slot_stride_bytes_ = 0;
    u32 max_slots_ = 0;
    u64 model_rev_hash_ = 0;
    u64 kv_layout_hash_ = 0;
    bool unbuffered_direct_ = false;

    storage::AsyncIoEngine io_engine_;
    storage::FileHandleId file_handle_ = 0;

    std::atomic<bool> initialized_{false};
    std::atomic<bool> shutting_down_{false};

    mutable std::mutex mutex_;
    std::vector<SlotEntry> slots_;
    std::vector<u32> free_slots_;
    std::list<u32> lru_list_;
    std::unordered_map<KvBlockKey, u32, KvBlockKeyHash> key_to_slot_;
    u64 next_write_seq_ = 0;

    std::mutex callback_mutex_;
    std::condition_variable callbacks_cv_;
    u64 pending_callbacks_ = 0;

    std::atomic<u64> ssd_reads_{0};
    std::atomic<u64> ssd_writes_{0};
    std::atomic<u64> ssd_read_bytes_{0};
    std::atomic<u64> ssd_write_bytes_{0};
    std::atomic<u64> evictions_{0};
    std::atomic<u64> checksum_errors_{0};
    std::atomic<u64> model_mismatches_{0};
    std::atomic<u64> resident_ssd_bytes_{0};
};

}  // namespace wininfer::kv

namespace std {
template <>
struct hash<wininfer::kv::KvBlockKey> {
    size_t operator()(const wininfer::kv::KvBlockKey& k) const noexcept {
        return wininfer::kv::KvBlockKeyHash{}(k);
    }
};
}  // namespace std
