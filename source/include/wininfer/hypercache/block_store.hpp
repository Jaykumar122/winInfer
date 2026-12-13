#pragma once
// Owner: Agent E (HyperCache and Storage)
// HyperCache Block Storage, Integrity, Crash-Safe Journal & Scheduling Policies

#include "wininfer/core/status.hpp"
#include "wininfer/core/types.hpp"
#include "wininfer/storage/async_io.hpp"

#include <atomic>
#include <cstddef>
#include <filesystem>
#include <list>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace wininfer::hypercache {

enum class CacheStateKind : u8 {
    AttentionKV = 0,
    DeltaNetRecurrent = 1,
    ConvState = 2,
    PlePage = 3,
    ExpertWeight = 4,
    PrefixSnapshot = 5,
    Checkpoint = 6,
    MtpBranch = 7
};

enum class StorageTier : u8 {
    VRAM = 0,
    RAM = 1,
    SSD = 2
};

enum class CacheDType : u16 {
    F32 = 0,
    F16 = 1,
    BF16 = 2,
    I8 = 3,
    I4 = 4,
    U8 = 5
};

struct QuantMeta {
    u16 scheme = 0;       // 0 = none, 1 = symmetric, 2 = asymmetric, 3 = blockwise
    u16 bits = 16;
    u32 group_size = 0;
    f32 scale = 1.0f;
    f32 zero_point = 0.0f;
};

struct CacheBlockMeta {
    u64 block_id = 0;
    CacheStateKind kind = CacheStateKind::AttentionKV;
    StorageTier tier = StorageTier::RAM;
    CacheDType dtype = CacheDType::F16;
    u64 model_rev_hash = 0;
    u32 layer_id = 0;
    u64 sequence_id = 0;
    u32 token_start = 0;
    u32 token_count = 0;
    QuantMeta quant{};
    u64 checksum = 0;
    u32 version = 1;
    u64 size_bytes = 0;
    u32 pin_count = 0;
    bool committed = false;
    bool dirty = false;
    u64 last_access_tick = 0;
    u64 access_count = 0;
};

// Integrity checksum utilities (CRC32C + FNV-1a 64-bit).
u32 compute_crc32c(const void* data, size_t size) noexcept;
u64 compute_fnv1a_64(const void* data, size_t size) noexcept;
// Combines CRC32C (upper 32 bits) and FNV-1a (lower 32 bits folded) into a 64-bit checksum.
u64 compute_block_checksum(const void* data, size_t size) noexcept;

enum class JournalOp : u8 {
    PutBegin = 1,
    PutCommit = 2,
    SpillToSsd = 3,
    Evict = 4,
    Delete = 5,
    Checkpoint = 6
};

class KVDeltaJournal {
public:
    KVDeltaJournal() = default;
    ~KVDeltaJournal();

    KVDeltaJournal(const KVDeltaJournal&) = delete;
    KVDeltaJournal& operator=(const KVDeltaJournal&) = delete;

    Status open(const std::filesystem::path& journal_path);
    void close();

    Status append(JournalOp op, const CacheBlockMeta& meta, bool sync_flush = true);
    Result<std::vector<CacheBlockMeta>> recover();
    Status truncate_and_checkpoint(const std::vector<CacheBlockMeta>& active_blocks);

    u64 sequence_number() const noexcept { return next_seq_; }

private:
    std::filesystem::path path_;
    void* file_handle_ = nullptr;  // HANDLE
    u64 next_seq_ = 1;
    mutable std::mutex mutex_;
};

struct HyperCacheConfig {
    u64 ram_budget_bytes = 256ULL * 1024ULL * 1024ULL;
    std::filesystem::path ssd_dir = R"(D:\WinInfer\cache\hypercache)";
    bool enable_journal = true;
    bool use_async_io = true;
    f64 frequency_weight = 0.25;  // Hybrid LRU + frequency eviction weight
};

struct HyperCacheStats {
    u64 ram_used_bytes = 0;
    u64 ram_budget_bytes = 0;
    u64 ssd_used_bytes = 0;
    u64 ram_block_count = 0;
    u64 ssd_block_count = 0;
    u64 pinned_block_count = 0;
    u64 hits = 0;
    u64 misses = 0;
    u64 evictions = 0;
    u64 ssd_spills = 0;
    u64 ssd_reloads = 0;
    u64 integrity_failures = 0;
};

class HyperCacheManager {
public:
    HyperCacheManager() = default;
    ~HyperCacheManager();

    HyperCacheManager(const HyperCacheManager&) = delete;
    HyperCacheManager& operator=(const HyperCacheManager&) = delete;

    Status initialize(const HyperCacheConfig& config = {});
    void shutdown();

    // Stores a block in RAM (evicting unpinned blocks to SSD if RAM budget is exceeded).
    Status put_block(CacheBlockMeta meta, const void* data, size_t size);

    // Reads a block from RAM or SSD, verifying checksum. Promotes SSD blocks to RAM if budget permits.
    Result<CacheBlockMeta> get_block(u64 block_id, std::vector<u8>& out_data);

    Status pin_block(u64 block_id);
    Status unpin_block(u64 block_id);

    // Explicitly spills a RAM block to SSD (fails if pinned).
    Status spill_to_ssd(u64 block_id);

    // Removes a block from RAM, SSD, and journal (fails if pinned).
    Status remove_block(u64 block_id);

    bool contains(u64 block_id) const;
    Result<CacheBlockMeta> get_meta(u64 block_id) const;

    HyperCacheStats stats() const;
    const HyperCacheConfig& config() const noexcept { return config_; }

private:
    struct BlockRecord {
        CacheBlockMeta meta;
        std::vector<u8> ram_data;
        std::filesystem::path ssd_path;
        std::atomic<u32> pin_count{0};
        std::atomic<bool> committed{false};
        std::atomic<bool> dirty{false};
    };

    Status ensure_ram_budget_locked(u64 needed_bytes, u64 exclude_block_id);
    Status write_ssd_file(const std::filesystem::path& path, const void* data, size_t size);
    Status read_ssd_file(const std::filesystem::path& path, u64 expected_size, std::vector<u8>& out);
    std::filesystem::path make_ssd_path(u64 block_id) const;
    u64 select_eviction_victim_locked(u64 exclude_block_id) const;

    HyperCacheConfig config_{};
    bool initialized_ = false;
    mutable std::mutex mutex_;
    std::unordered_map<u64, std::unique_ptr<BlockRecord>> blocks_;
    u64 ram_used_bytes_ = 0;
    u64 ssd_used_bytes_ = 0;
    u64 access_clock_ = 1;
    HyperCacheStats stats_{};

    KVDeltaJournal journal_;
    storage::AsyncIoEngine async_io_;
};

// --- Stage 001.18: Advanced HyperCache Policies ---

enum class RecomputeDecision : u8 {
    ReadFromSsd = 0,
    Recompute = 1
};

struct RecomputeOrReadInput {
    u32 token_count = 0;
    u32 layer_count = 1;
    u64 bytes_to_read = 0;
    f64 compute_us_per_token_layer = 25.0;
    f64 ssd_bandwidth_mb_s = 3000.0;
    f64 ssd_seek_us = 80.0;
};

struct RecomputeOrReadResult {
    RecomputeDecision decision = RecomputeDecision::ReadFromSsd;
    f64 predicted_recompute_us = 0.0;
    f64 predicted_ssd_read_us = 0.0;
};

class RecomputeOrReadPolicy {
public:
    RecomputeOrReadResult evaluate(const RecomputeOrReadInput& input) const noexcept;
    void update_observed_ssd_bandwidth(f64 mb_s) noexcept;
    void update_observed_compute_rate(f64 us_per_token_layer) noexcept;

    f64 calibrated_ssd_bandwidth_mb_s() const noexcept { return ewma_ssd_mb_s_; }
    f64 calibrated_compute_us_per_token_layer() const noexcept { return ewma_compute_us_; }

private:
    f64 ewma_ssd_mb_s_ = 3000.0;
    f64 ewma_compute_us_ = 25.0;
};

class PredictiveExpertPrefetch {
public:
    void record_activation(u32 layer_id, const std::vector<u32>& active_experts);
    std::vector<u32> predict_next_layer(u32 current_layer_id,
                                        const std::vector<u32>& current_experts,
                                        u32 top_k) const;
    void decay_history(f64 factor = 0.9);
    void clear();

private:
    // Key: (layer_id << 32) | src_expert_id -> map<next_layer_expert_id, weight>
    std::unordered_map<u64, std::unordered_map<u32, f64>> transitions_;
    mutable std::mutex mutex_;
};

struct PrefixKey {
    u64 model_rev_hash = 0;
    u64 tokenizer_hash = 0;
    u64 token_prefix_hash = 0;

    bool operator==(const PrefixKey& other) const noexcept {
        return model_rev_hash == other.model_rev_hash &&
               tokenizer_hash == other.tokenizer_hash &&
               token_prefix_hash == other.token_prefix_hash;
    }
};

struct PrefixKeyHash {
    size_t operator()(const PrefixKey& k) const noexcept {
        u64 h = k.model_rev_hash * 0x9E3779B97F4A7C15ULL;
        h ^= k.tokenizer_hash + 0x9E3779B97F4A7C15ULL + (h << 6) + (h >> 2);
        h ^= k.token_prefix_hash + 0x9E3779B97F4A7C15ULL + (h << 6) + (h >> 2);
        return static_cast<size_t>(h);
    }
};

struct PrefixMatch {
    bool found = false;
    u64 block_id = 0;
    u32 matched_tokens = 0;
};

class ContentAddressedPrefixCache {
public:
    explicit ContentAddressedPrefixCache(HyperCacheManager* manager = nullptr)
        : manager_(manager) {}

    void bind_manager(HyperCacheManager* manager) noexcept { manager_ = manager; }

    static u64 hash_tokens(const u32* tokens, size_t count) noexcept;

    Status put_prefix(const PrefixKey& key, u32 token_count, const void* state_data, size_t size);
    Result<bool> lookup_prefix(const PrefixKey& key, std::vector<u8>& out_state);
    PrefixMatch find_longest_prefix(u64 model_rev_hash, u64 tokenizer_hash,
                                    const u32* tokens, size_t count) const;

private:
    struct Entry {
        u64 block_id = 0;
        u32 token_count = 0;
    };

    HyperCacheManager* manager_ = nullptr;
    std::unordered_map<PrefixKey, Entry, PrefixKeyHash> index_;
    u64 next_block_id_ = 0x5052454600000001ULL;  // "PREF..."
    mutable std::mutex mutex_;
};

struct CoScheduleBudget {
    u64 expert_ram_bytes = 0;
    u64 kv_ram_bytes = 0;
};

class ExpertKvCoScheduler {
public:
    ExpertKvCoScheduler(u64 total_ram_bytes, f64 min_expert_share = 0.2, f64 max_expert_share = 0.8);

    CoScheduleBudget rebalance(u32 active_sequences,
                               f64 recent_expert_hit_rate,
                               f64 recent_kv_pressure);

    CoScheduleBudget current_budget() const noexcept { return current_; }

private:
    u64 total_ram_bytes_ = 0;
    f64 min_expert_share_ = 0.2;
    f64 max_expert_share_ = 0.8;
    CoScheduleBudget current_{};
};

}  // namespace wininfer::hypercache
