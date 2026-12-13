// Owner: Agent E (HyperCache and Storage)
// Bounded RAM Page Cache for Qwen4 PLE (Per-Layer Embeddings) N-Gram Table

#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

#include "wininfer/ple/ple_pager.hpp"

#include <algorithm>
#include <cstring>

namespace wininfer::ple {

PlePager::~PlePager() {
    close();
}

Status PlePager::open(const PlePagerConfig& config, storage::AsyncIoEngine* async_io) {
    close();

    if (config.file_path.empty() || config.page_size == 0 || config.table_size == 0) {
        return Status::error(StatusCode::InvalidArgument,
                             "PlePager requires non-empty file_path, page_size > 0, and table_size > 0");
    }
    if (config.ram_budget_bytes < config.page_size) {
        return Status::error(StatusCode::InvalidArgument,
                             "PlePager ram_budget_bytes must be >= page_size");
    }

    u64 end_offset = 0;
    if (!checked_add_u64(config.table_offset, config.table_size, end_offset)) {
        return Status::error(StatusCode::BoundsError, "PLE table offset + size overflows u64");
    }

    const u64 max_pages = std::max<u64>(1, config.ram_budget_bytes / config.page_size);
    u64 arena_bytes = 0;
    if (!checked_mul_u64(max_pages, config.page_size, arena_bytes) ||
        arena_bytes > static_cast<u64>(std::numeric_limits<size_t>::max())) {
        return Status::error(StatusCode::OutOfMemory, "PLE arena size overflows size_t");
    }

    if (async_io != nullptr && async_io->is_initialized()) {
        auto fh = async_io->open_file(config.file_path, false, false, false);
        if (!fh) {
            return fh.status();
        }
        auto fsz = async_io->file_size(fh.value());
        if (!fsz) {
            async_io->close_file(fh.value());
            return fsz.status();
        }
        if (fsz.value() < end_offset) {
            async_io->close_file(fh.value());
            return Status::error(StatusCode::BoundsError,
                                 "PLE backing file is smaller than table_offset + table_size");
        }
        async_io_ = async_io;
        async_fh_ = fh.value();
    } else {
        HANDLE h = CreateFileW(config.file_path.c_str(), GENERIC_READ, FILE_SHARE_READ,
                               nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (h == INVALID_HANDLE_VALUE) {
            return Status::error(StatusCode::IoError,
                                 "PlePager failed to open file: " + config.file_path.string());
        }
        LARGE_INTEGER fsz{};
        if (!GetFileSizeEx(h, &fsz) || static_cast<u64>(fsz.QuadPart) < end_offset) {
            CloseHandle(h);
            return Status::error(StatusCode::BoundsError,
                                 "PLE backing file is smaller than table_offset + table_size");
        }
        win_handle_ = h;
    }

    config_ = config;
    total_pages_ = (config_.table_size + config_.page_size - 1) / config_.page_size;
    max_pages_ = max_pages;

    arena_.resize(static_cast<size_t>(arena_bytes));
    free_slots_.resize(static_cast<size_t>(max_pages_));
    for (u64 i = 0; i < max_pages_; ++i) {
        free_slots_[static_cast<size_t>(i)] = static_cast<u32>(max_pages_ - 1 - i);
    }
    cache_.reserve(static_cast<size_t>(max_pages_));

    stats_ = {};
    stats_.max_cached_pages = max_pages_;
    open_ = true;
    return Status::ok();
}

void PlePager::close() {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!open_) {
        return;
    }
    if (async_io_ != nullptr && async_fh_ != 0) {
        async_io_->close_file(async_fh_);
    }
    async_io_ = nullptr;
    async_fh_ = 0;

    if (win_handle_ != nullptr) {
        CloseHandle(static_cast<HANDLE>(win_handle_));
        win_handle_ = nullptr;
    }

    cache_.clear();
    lru_order_.clear();
    free_slots_.clear();
    arena_.clear();
    arena_.shrink_to_fit();
    stats_.current_ram_bytes = 0;
    stats_.cached_page_count = 0;
    open_ = false;
}

u32 PlePager::acquire_slot_locked() {
    if (!free_slots_.empty()) {
        const u32 slot = free_slots_.back();
        free_slots_.pop_back();
        return slot;
    }
    const u64 victim_idx = lru_order_.back();
    lru_order_.pop_back();
    auto it = cache_.find(victim_idx);
    const u32 slot = it->second.slot_index;
    stats_.current_ram_bytes -= it->second.valid_bytes;
    cache_.erase(it);
    ++stats_.evictions;
    stats_.cached_page_count = cache_.size();
    return slot;
}

Status PlePager::read_page_into_slot(u64 page_index, u8* dst, u32 to_read) {
    const u64 file_offset = config_.table_offset + page_index * config_.page_size;

    if (async_io_ != nullptr && async_fh_ != 0) {
        auto req = async_io_->submit_read(async_fh_, file_offset, dst, to_read);
        if (!req) {
            return req.status();
        }
        auto comp = async_io_->wait(req.value());
        if (!comp) {
            return comp.status();
        }
        if (!comp.value().status) {
            return comp.value().status;
        }
        if (comp.value().bytes_transferred != to_read) {
            return Status::error(StatusCode::IoError, "Incomplete async PLE page read");
        }
        return Status::ok();
    }

    HANDLE h = static_cast<HANDLE>(win_handle_);
    LARGE_INTEGER li{};
    li.QuadPart = static_cast<LONGLONG>(file_offset);
    if (!SetFilePointerEx(h, li, nullptr, FILE_BEGIN)) {
        return Status::error(StatusCode::IoError, "PlePager SetFilePointerEx failed");
    }
    DWORD bytes_read = 0;
    if (!ReadFile(h, dst, to_read, &bytes_read, nullptr) || bytes_read != to_read) {
        return Status::error(StatusCode::IoError, "PlePager ReadFile failed");
    }
    return Status::ok();
}

Result<PlePager::CachedPage> PlePager::ensure_page_locked(u64 page_index) {
    auto it = cache_.find(page_index);
    if (it != cache_.end()) {
        lru_order_.splice(lru_order_.begin(), lru_order_, it->second.lru_it);
        ++stats_.page_hits;
        return it->second;
    }

    const u64 rel_offset = page_index * config_.page_size;
    const u64 remaining = config_.table_size - rel_offset;
    const u32 to_read = static_cast<u32>(std::min<u64>(config_.page_size, remaining));

    const u32 slot = acquire_slot_locked();
    Status rst = read_page_into_slot(page_index, slot_ptr(slot), to_read);
    if (!rst) {
        free_slots_.push_back(slot);
        return rst;
    }

    ++stats_.page_misses;
    stats_.bytes_paged_in += to_read;

    lru_order_.push_front(page_index);
    CachedPage entry;
    entry.slot_index = slot;
    entry.valid_bytes = to_read;
    entry.lru_it = lru_order_.begin();
    stats_.current_ram_bytes += to_read;
    cache_.emplace(page_index, entry);
    stats_.cached_page_count = cache_.size();

    return entry;
}

Result<std::shared_ptr<const std::vector<u8>>> PlePager::get_page(u64 page_index) {
    if (!open_) {
        return Status::error(StatusCode::InternalError, "PlePager is not open");
    }
    if (page_index >= total_pages_) {
        return Status::error(StatusCode::BoundsError, "PLE page_index out of range");
    }

    std::lock_guard<std::mutex> lock(mutex_);
    auto res = ensure_page_locked(page_index);
    if (!res) {
        return res.status();
    }
    const CachedPage& entry = res.value();
    const u8* ptr = slot_ptr(entry.slot_index);
    return std::shared_ptr<const std::vector<u8>>(
        std::make_shared<std::vector<u8>>(ptr, ptr + entry.valid_bytes));
}

Status PlePager::read_bytes_locked(u64 table_relative_offset, u8* dst, size_t size) {
    size_t remaining = size;
    u64 cursor = table_relative_offset;
    u8* out = dst;

    while (remaining > 0) {
        const u64 page_idx = cursor / config_.page_size;
        const u64 in_page_off = cursor % config_.page_size;
        auto page_res = ensure_page_locked(page_idx);
        if (!page_res) {
            return page_res.status();
        }
        const CachedPage& entry = page_res.value();
        const size_t avail = entry.valid_bytes - static_cast<size_t>(in_page_off);
        const size_t chunk = std::min(remaining, avail);
        std::memcpy(out, slot_ptr(entry.slot_index) + in_page_off, chunk);

        out += chunk;
        cursor += chunk;
        remaining -= chunk;
    }
    return Status::ok();
}

Status PlePager::read_bytes(u64 table_relative_offset, void* dst, size_t size) {
    if (!open_) {
        return Status::error(StatusCode::InternalError, "PlePager is not open");
    }
    if (size == 0) {
        return Status::ok();
    }
    if (dst == nullptr) {
        return Status::error(StatusCode::InvalidArgument, "Null destination buffer");
    }

    u64 end_rel = 0;
    if (!checked_add_u64(table_relative_offset, static_cast<u64>(size), end_rel) ||
        end_rel > config_.table_size) {
        return Status::error(StatusCode::BoundsError, "PLE read_bytes out of table bounds");
    }

    std::lock_guard<std::mutex> lock(mutex_);
    return read_bytes_locked(table_relative_offset, static_cast<u8*>(dst), size);
}

Status PlePager::read_rows_batch(
    const u64* table_byte_offsets, u32 count, u64 row_bytes, u8* out_flat_buf) {
    if (!open_) {
        return Status::error(StatusCode::InternalError, "PlePager is not open");
    }
    if (count == 0 || row_bytes == 0) {
        return Status::ok();
    }
    if (table_byte_offsets == nullptr || out_flat_buf == nullptr) {
        return Status::error(StatusCode::InvalidArgument, "Null pointer passed to read_rows_batch");
    }

    for (u32 i = 0; i < count; ++i) {
        u64 end_rel = 0;
        if (!checked_add_u64(table_byte_offsets[i], row_bytes, end_rel) ||
            end_rel > config_.table_size) {
            return Status::error(StatusCode::BoundsError, "PLE read_rows_batch row out of table bounds");
        }
    }

    std::lock_guard<std::mutex> lock(mutex_);

    batch_needed_pages_.clear();
    for (u32 i = 0; i < count; ++i) {
        const u64 start_off = table_byte_offsets[i];
        const u64 end_off = start_off + row_bytes - 1;
        const u64 first_page = start_off / config_.page_size;
        const u64 last_page = end_off / config_.page_size;
        for (u64 p = first_page; p <= last_page; ++p) {
            batch_needed_pages_.push_back(p);
        }
    }

    std::sort(batch_needed_pages_.begin(), batch_needed_pages_.end());
    batch_needed_pages_.erase(
        std::unique(batch_needed_pages_.begin(), batch_needed_pages_.end()),
        batch_needed_pages_.end());

    batch_missing_pages_.clear();
    for (u64 p : batch_needed_pages_) {
        auto it = cache_.find(p);
        if (it != cache_.end()) {
            lru_order_.splice(lru_order_.begin(), lru_order_, it->second.lru_it);
            ++stats_.page_hits;
        } else {
            batch_missing_pages_.push_back(p);
        }
    }

    if (batch_missing_pages_.size() > max_pages_) {
        // Fallback when a single batch spans more distinct pages than the entire RAM budget.
        for (u32 i = 0; i < count; ++i) {
            Status st = read_bytes_locked(
                table_byte_offsets[i],
                out_flat_buf + static_cast<size_t>(i) * static_cast<size_t>(row_bytes),
                static_cast<size_t>(row_bytes));
            if (!st) {
                return st;
            }
        }
        return Status::ok();
    }

    const size_t miss_count = batch_missing_pages_.size();
    if (miss_count > 0) {
        batch_missing_slots_.resize(miss_count);
        batch_missing_sizes_.resize(miss_count);

        for (size_t j = 0; j < miss_count; ++j) {
            const u64 page_idx = batch_missing_pages_[j];
            const u64 rel_offset = page_idx * config_.page_size;
            const u64 remaining = config_.table_size - rel_offset;
            batch_missing_sizes_[j] = static_cast<u32>(std::min<u64>(config_.page_size, remaining));
            batch_missing_slots_[j] = acquire_slot_locked();
        }

        if (async_io_ != nullptr && async_fh_ != 0) {
            batch_async_reqs_.clear();
            batch_async_reqs_.reserve(miss_count);
            Status first_err = Status::ok();

            for (size_t j = 0; j < miss_count; ++j) {
                const u64 file_offset = config_.table_offset + batch_missing_pages_[j] * config_.page_size;
                auto req = async_io_->submit_read(
                    async_fh_, file_offset, slot_ptr(batch_missing_slots_[j]), batch_missing_sizes_[j]);
                if (!req) {
                    first_err = req.status();
                    break;
                }
                batch_async_reqs_.push_back(req.value());
            }

            for (size_t j = 0; j < batch_async_reqs_.size(); ++j) {
                auto comp = async_io_->wait(batch_async_reqs_[j]);
                if (first_err.is_ok()) {
                    if (!comp) {
                        first_err = comp.status();
                    } else if (!comp.value().status) {
                        first_err = comp.value().status;
                    } else if (comp.value().bytes_transferred != batch_missing_sizes_[j]) {
                        first_err = Status::error(StatusCode::IoError, "Incomplete batched async PLE read");
                    }
                }
            }

            if (!first_err) {
                for (u32 slot : batch_missing_slots_) {
                    free_slots_.push_back(slot);
                }
                return first_err;
            }
        } else {
            for (size_t j = 0; j < miss_count; ++j) {
                Status rst = read_page_into_slot(
                    batch_missing_pages_[j], slot_ptr(batch_missing_slots_[j]), batch_missing_sizes_[j]);
                if (!rst) {
                    for (size_t k = j; k < miss_count; ++k) {
                        free_slots_.push_back(batch_missing_slots_[k]);
                    }
                    // Pages [0..j-1] were read; commit them to cache so no slots leak.
                    for (size_t k = 0; k < j; ++k) {
                        const u64 p = batch_missing_pages_[k];
                        lru_order_.push_front(p);
                        CachedPage entry{batch_missing_slots_[k], batch_missing_sizes_[k], lru_order_.begin()};
                        stats_.current_ram_bytes += entry.valid_bytes;
                        cache_.emplace(p, entry);
                    }
                    stats_.cached_page_count = cache_.size();
                    return rst;
                }
            }
        }

        for (size_t j = 0; j < miss_count; ++j) {
            const u64 p = batch_missing_pages_[j];
            const u32 sz = batch_missing_sizes_[j];
            lru_order_.push_front(p);
            CachedPage entry{batch_missing_slots_[j], sz, lru_order_.begin()};
            stats_.current_ram_bytes += sz;
            stats_.bytes_paged_in += sz;
            cache_.emplace(p, entry);
        }
        stats_.page_misses += miss_count;
        stats_.cached_page_count = cache_.size();
    }

    // All required pages are now in cache_; copy each row slice into out_flat_buf.
    for (u32 i = 0; i < count; ++i) {
        size_t remaining = static_cast<size_t>(row_bytes);
        u64 cursor = table_byte_offsets[i];
        u8* out = out_flat_buf + static_cast<size_t>(i) * static_cast<size_t>(row_bytes);

        while (remaining > 0) {
            const u64 page_idx = cursor / config_.page_size;
            const u64 in_page_off = cursor % config_.page_size;
            const CachedPage& entry = cache_.at(page_idx);
            const size_t avail = entry.valid_bytes - static_cast<size_t>(in_page_off);
            const size_t chunk = std::min(remaining, avail);
            std::memcpy(out, slot_ptr(entry.slot_index) + in_page_off, chunk);
            out += chunk;
            cursor += chunk;
            remaining -= chunk;
        }
    }

    return Status::ok();
}

Status PlePager::prefetch_pages(const std::vector<u64>& page_indices) {
    if (!open_) {
        return Status::error(StatusCode::InternalError, "PlePager is not open");
    }
    std::lock_guard<std::mutex> lock(mutex_);
    for (u64 idx : page_indices) {
        if (idx >= total_pages_) {
            continue;
        }
        auto res = ensure_page_locked(idx);
        if (!res) {
            return res.status();
        }
    }
    return Status::ok();
}

PlePagerStats PlePager::stats() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return stats_;
}

}  // namespace wininfer::ple
