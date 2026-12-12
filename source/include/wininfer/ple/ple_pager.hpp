#pragma once
// Owner: Agent E (HyperCache and Storage)
// Bounded RAM Page Cache for Qwen4 PLE (Per-Layer Embeddings) N-Gram Table

#include "wininfer/core/status.hpp"
#include "wininfer/core/types.hpp"
#include "wininfer/storage/async_io.hpp"

#include <cstddef>
#include <filesystem>
#include <list>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace wininfer::ple {

struct PlePagerConfig {
    std::filesystem::path file_path;
    u64 table_offset = 0;       // Byte offset inside GGUF / backing file
    u64 table_size = 0;         // Total bytes of the PLE table
    u64 page_size = 65536;      // Page size in bytes (e.g. 4096, 8192, 16384, 65536)
    u64 ram_budget_bytes = 64ULL * 1024ULL * 1024ULL;
};

struct PlePagerStats {
    u64 page_hits = 0;
    u64 page_misses = 0;
    u64 evictions = 0;
    u64 bytes_paged_in = 0;
    u64 current_ram_bytes = 0;
    u64 cached_page_count = 0;
    u64 max_cached_pages = 0;
};

class PlePager {
public:
    PlePager() = default;
    ~PlePager();

    PlePager(const PlePager&) = delete;
    PlePager& operator=(const PlePager&) = delete;

    Status open(const PlePagerConfig& config, storage::AsyncIoEngine* async_io = nullptr);
    void close();
    bool is_open() const noexcept { return open_; }

    Result<std::shared_ptr<const std::vector<u8>>> get_page(u64 page_index);
    Status read_bytes(u64 table_relative_offset, void* dst, size_t size);

    // Batched row read: copies `count` rows of `row_bytes` from `table_byte_offsets` into
    // `out_flat_buf` ([count, row_bytes]). Batches all distinct cache-miss pages via
    // AsyncIoEngine when available before copying row slices from the preallocated arena.
    Status read_rows_batch(const u64* table_byte_offsets, u32 count, u64 row_bytes, u8* out_flat_buf);

    Status prefetch_pages(const std::vector<u64>& page_indices);

    u64 total_pages() const noexcept { return total_pages_; }
    u64 page_size() const noexcept { return config_.page_size; }
    u64 ram_budget_bytes() const noexcept { return config_.ram_budget_bytes; }
    PlePagerStats stats() const;

private:
    struct CachedPage {
        u32 slot_index = 0;
        u32 valid_bytes = 0;
        std::list<u64>::iterator lru_it;
    };

    u8* slot_ptr(u32 slot_index) noexcept {
        return arena_.data() + static_cast<size_t>(slot_index) * static_cast<size_t>(config_.page_size);
    }

    const u8* slot_ptr(u32 slot_index) const noexcept {
        return arena_.data() + static_cast<size_t>(slot_index) * static_cast<size_t>(config_.page_size);
    }

    u32 acquire_slot_locked();
    Status read_page_into_slot(u64 page_index, u8* dst, u32 to_read);
    Result<CachedPage> ensure_page_locked(u64 page_index);
    Status read_bytes_locked(u64 table_relative_offset, u8* dst, size_t size);

    PlePagerConfig config_{};
    storage::AsyncIoEngine* async_io_ = nullptr;
    storage::FileHandleId async_fh_ = 0;
    void* win_handle_ = nullptr;  // HANDLE fallback when async_io_ is null
    bool open_ = false;
    u64 total_pages_ = 0;
    u64 max_pages_ = 0;

    mutable std::mutex mutex_;
    std::vector<u8> arena_;          // Preallocated contiguous page pool (max_pages_ * page_size)
    std::vector<u32> free_slots_;    // Free slot indices in arena_
    std::list<u64> lru_order_;       // Front = most recently used, Back = least recently used
    std::unordered_map<u64, CachedPage> cache_;
    PlePagerStats stats_{};

    // Reusable scratch buffers for read_rows_batch to avoid per-call heap allocations.
    std::vector<u64> batch_needed_pages_;
    std::vector<u64> batch_missing_pages_;
    std::vector<u32> batch_missing_slots_;
    std::vector<u32> batch_missing_sizes_;
    std::vector<u64> batch_async_reqs_;
};

}  // namespace wininfer::ple
