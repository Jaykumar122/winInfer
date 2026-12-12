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
    max_pages_ = std::max<u64>(1, config_.ram_budget_bytes / config_.page_size);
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
    stats_.current_ram_bytes = 0;
    stats_.cached_page_count = 0;
    open_ = false;
}

void PlePager::evict_if_needed_locked() {
    while (cache_.size() >= max_pages_ && !lru_order_.empty()) {
        const u64 victim_idx = lru_order_.back();
        lru_order_.pop_back();
        auto it = cache_.find(victim_idx);
        if (it != cache_.end()) {
            stats_.current_ram_bytes -= it->second.data->size();
            cache_.erase(it);
            ++stats_.evictions;
        }
    }
    stats_.cached_page_count = cache_.size();
}

Result<std::shared_ptr<std::vector<u8>>> PlePager::load_page_from_disk(u64 page_index) {
    const u64 rel_offset = page_index * config_.page_size;
    const u64 remaining = config_.table_size - rel_offset;
    const u32 to_read = static_cast<u32>(std::min<u64>(config_.page_size, remaining));
    const u64 file_offset = config_.table_offset + rel_offset;

    auto buf = std::make_shared<std::vector<u8>>(to_read);

    if (async_io_ != nullptr && async_fh_ != 0) {
        auto req = async_io_->submit_read(async_fh_, file_offset, buf->data(), to_read);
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
    } else {
        HANDLE h = static_cast<HANDLE>(win_handle_);
        LARGE_INTEGER li{};
        li.QuadPart = static_cast<LONGLONG>(file_offset);
        if (!SetFilePointerEx(h, li, nullptr, FILE_BEGIN)) {
            return Status::error(StatusCode::IoError, "PlePager SetFilePointerEx failed");
        }
        DWORD bytes_read = 0;
        if (!ReadFile(h, buf->data(), to_read, &bytes_read, nullptr) || bytes_read != to_read) {
            return Status::error(StatusCode::IoError, "PlePager ReadFile failed");
        }
    }

    return buf;
}

Result<std::shared_ptr<const std::vector<u8>>> PlePager::get_page(u64 page_index) {
    if (!open_) {
        return Status::error(StatusCode::InternalError, "PlePager is not open");
    }
    if (page_index >= total_pages_) {
        return Status::error(StatusCode::BoundsError, "PLE page_index out of range");
    }

    {
        std::lock_guard<std::mutex> lock(mutex_);
        auto it = cache_.find(page_index);
        if (it != cache_.end()) {
            lru_order_.splice(lru_order_.begin(), lru_order_, it->second.lru_it);
            ++stats_.page_hits;
            return std::shared_ptr<const std::vector<u8>>(it->second.data);
        }
    }

    auto loaded = load_page_from_disk(page_index);
    if (!loaded) {
        return loaded.status();
    }

    auto loaded_buf = loaded.value();

    std::lock_guard<std::mutex> lock(mutex_);
    // Re-check in case another thread populated it concurrently.
    auto it = cache_.find(page_index);
    if (it != cache_.end()) {
        lru_order_.splice(lru_order_.begin(), lru_order_, it->second.lru_it);
        ++stats_.page_hits;
        return std::shared_ptr<const std::vector<u8>>(it->second.data);
    }

    ++stats_.page_misses;
    stats_.bytes_paged_in += loaded_buf->size();

    evict_if_needed_locked();

    lru_order_.push_front(page_index);
    CachedPage entry;
    entry.data = loaded_buf;
    entry.lru_it = lru_order_.begin();
    stats_.current_ram_bytes += loaded_buf->size();
    cache_.emplace(page_index, std::move(entry));
    stats_.cached_page_count = cache_.size();

    return std::shared_ptr<const std::vector<u8>>(loaded_buf);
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

    auto* out = static_cast<u8*>(dst);
    size_t remaining = size;
    u64 cursor = table_relative_offset;

    while (remaining > 0) {
        const u64 page_idx = cursor / config_.page_size;
        const u64 in_page_off = cursor % config_.page_size;
        auto page_res = get_page(page_idx);
        if (!page_res) {
            return page_res.status();
        }
        const auto& page = *page_res.value();
        const size_t avail = page.size() - static_cast<size_t>(in_page_off);
        const size_t chunk = std::min(remaining, avail);
        std::memcpy(out, page.data() + in_page_off, chunk);

        out += chunk;
        cursor += chunk;
        remaining -= chunk;
    }
    return Status::ok();
}

Status PlePager::prefetch_pages(const std::vector<u64>& page_indices) {
    if (!open_) {
        return Status::error(StatusCode::InternalError, "PlePager is not open");
    }
    for (u64 idx : page_indices) {
        if (idx >= total_pages_) {
            continue;
        }
        auto res = get_page(idx);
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
