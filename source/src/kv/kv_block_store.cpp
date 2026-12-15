// Owner: Agent B (SSD-Backed KV Storage, WinInfer Campaign 008)
// Bounded SSD KV Block Store backed by WinInfer AsyncIoEngine (IOCP)

#include "wininfer/kv/kv_block_store.hpp"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <cstring>
#include <future>
#include <malloc.h>
#include <memory>

namespace wininfer::kv {

namespace {

constexpr std::array<u32, 256> make_crc32c_table() noexcept {
    std::array<u32, 256> table{};
    for (u32 i = 0; i < 256; ++i) {
        u32 crc = i;
        for (int j = 0; j < 8; ++j) {
            crc = (crc & 1U) ? ((crc >> 1) ^ 0x82F63B78U) : (crc >> 1);
        }
        table[i] = crc;
    }
    return table;
}

constexpr auto kCrc32cTable = make_crc32c_table();

u32 compute_crc32c(const void* data, size_t size) noexcept {
    if (data == nullptr || size == 0) {
        return 0U;
    }
    const auto* bytes = static_cast<const u8*>(data);
    u32 crc = 0xFFFFFFFFU;
    for (size_t i = 0; i < size; ++i) {
        crc = kCrc32cTable[(crc ^ bytes[i]) & 0xFFU] ^ (crc >> 8);
    }
    return crc ^ 0xFFFFFFFFU;
}

u64 compute_fnv1a_64(const void* data, size_t size) noexcept {
    if (data == nullptr || size == 0) {
        return 0ULL;
    }
    const auto* bytes = static_cast<const u8*>(data);
    u64 hash = 14695981039346656037ULL;
    for (size_t i = 0; i < size; ++i) {
        hash ^= static_cast<u64>(bytes[i]);
        hash *= 1099511628211ULL;
    }
    return hash;
}

u64 compute_checksum_64(const void* data, size_t size) noexcept {
    const u32 crc = compute_crc32c(data, size);
    const u64 fnv = compute_fnv1a_64(data, size);
    const u32 fnv_folded = static_cast<u32>((fnv ^ (fnv >> 32)) & 0xFFFFFFFFULL);
    return (static_cast<u64>(crc) << 32) | static_cast<u64>(fnv_folded);
}

u64 compute_header_checksum(const KvDiskBlockHeader& hdr) noexcept {
    KvDiskBlockHeader copy = hdr;
    copy.header_checksum = 0;
    return compute_checksum_64(&copy, sizeof(KvDiskBlockHeader));
}

u32 align_up_u32(u32 value, u32 alignment) noexcept {
    return ((value + alignment - 1U) / alignment) * alignment;
}

class AlignedIoBuffer {
public:
    explicit AlignedIoBuffer(size_t size_bytes, size_t alignment = kKvSlotAlignment)
        : size_(size_bytes) {
        if (size_ > 0) {
            ptr_ = static_cast<u8*>(_aligned_malloc(size_, alignment));
            if (ptr_ != nullptr) {
                std::memset(ptr_, 0, size_);
            }
        }
    }

    ~AlignedIoBuffer() {
        if (ptr_ != nullptr) {
            _aligned_free(ptr_);
            ptr_ = nullptr;
        }
    }

    AlignedIoBuffer(const AlignedIoBuffer&) = delete;
    AlignedIoBuffer& operator=(const AlignedIoBuffer&) = delete;

    u8* data() noexcept { return ptr_; }
    const u8* data() const noexcept { return ptr_; }
    size_t size() const noexcept { return size_; }
    bool valid() const noexcept { return size_ == 0 || ptr_ != nullptr; }

private:
    u8* ptr_ = nullptr;
    size_t size_ = 0;
};

}  // namespace

KvBlockStore::~KvBlockStore() {
    shutdown();
}

Status KvBlockStore::init(const std::string& cache_dir,
                          u64 ssd_budget_bytes,
                          u32 max_payload_bytes,
                          u64 model_rev_hash,
                          u64 kv_layout_hash,
                          bool unbuffered_direct) {
    if (initialized_.load(std::memory_order_acquire)) {
        Status s = shutdown();
        if (!s.is_ok()) {
            return s;
        }
    }

    if (cache_dir.empty()) {
        return Status::error(StatusCode::InvalidArgument, "cache_dir must not be empty");
    }
    if (max_payload_bytes == 0) {
        return Status::error(StatusCode::InvalidArgument, "max_payload_bytes must be > 0");
    }

    const u64 raw_slot_bytes = sizeof(KvDiskBlockHeader) + static_cast<u64>(max_payload_bytes);
    if (raw_slot_bytes > (std::numeric_limits<u32>::max)() - kKvSlotAlignment) {
        return Status::error(StatusCode::InvalidArgument, "max_payload_bytes is too large");
    }
    const u32 stride = align_up_u32(static_cast<u32>(raw_slot_bytes), kKvSlotAlignment);
    const u64 computed_slots = ssd_budget_bytes / static_cast<u64>(stride);
    if (computed_slots == 0) {
        return Status::error(StatusCode::InvalidArgument,
                             "ssd_budget_bytes is smaller than one 4KB-aligned KV slot");
    }
    if (computed_slots > (std::numeric_limits<u32>::max)()) {
        return Status::error(StatusCode::InvalidArgument, "max_slots exceeds u32 range");
    }

    std::error_code ec;
    std::filesystem::path dir_path(cache_dir);
    std::filesystem::create_directories(dir_path, ec);
    if (ec) {
        return Status::error(StatusCode::IoError,
                             "Failed to create KV cache directory: " + ec.message());
    }

    slab_path_ = dir_path / "kv_blocks_v1.bin";
    ssd_budget_bytes_ = ssd_budget_bytes;
    max_payload_bytes_ = max_payload_bytes;
    slot_stride_bytes_ = stride;
    max_slots_ = static_cast<u32>(computed_slots);
    model_rev_hash_ = model_rev_hash;
    kv_layout_hash_ = kv_layout_hash;
    unbuffered_direct_ = unbuffered_direct;

    const u64 required_file_bytes = static_cast<u64>(max_slots_) * static_cast<u64>(slot_stride_bytes_);
    if (!std::filesystem::exists(slab_path_, ec)) {
        // Create empty file and pre-size to bounded slab capacity.
        storage::AsyncIoEngine temp_init;
        Status s = temp_init.initialize({1, 1});
        if (!s.is_ok()) {
            return s;
        }
        auto h_res = temp_init.open_file(slab_path_, true, true, false);
        if (!h_res.is_ok()) {
            return h_res.status();
        }
        temp_init.close_file(h_res.value());
        temp_init.shutdown();
    }

    const u64 existing_size = std::filesystem::file_size(slab_path_, ec);
    if (!ec && existing_size < required_file_bytes) {
        std::filesystem::resize_file(slab_path_, required_file_bytes, ec);
        if (ec) {
            return Status::error(StatusCode::IoError,
                                 "Failed to pre-size KV slab file: " + ec.message());
        }
    }

    storage::AsyncIoConfig io_cfg{};
    io_cfg.max_queue_depth = 64;
    io_cfg.worker_threads = 2;
    Status io_status = io_engine_.initialize(io_cfg);
    if (!io_status.is_ok()) {
        return io_status;
    }

    auto open_res = io_engine_.open_file(slab_path_, true, true, unbuffered_direct_);
    if (!open_res.is_ok()) {
        io_engine_.shutdown();
        return open_res.status();
    }
    file_handle_ = open_res.value();

    ssd_reads_.store(0, std::memory_order_relaxed);
    ssd_writes_.store(0, std::memory_order_relaxed);
    ssd_read_bytes_.store(0, std::memory_order_relaxed);
    ssd_write_bytes_.store(0, std::memory_order_relaxed);
    evictions_.store(0, std::memory_order_relaxed);
    checksum_errors_.store(0, std::memory_order_relaxed);
    model_mismatches_.store(0, std::memory_order_relaxed);
    resident_ssd_bytes_.store(0, std::memory_order_relaxed);

    shutting_down_.store(false, std::memory_order_release);
    initialized_.store(true, std::memory_order_release);

    Status rec_status = recover_from_disk();
    if (!rec_status.is_ok()) {
        shutdown();
        return rec_status;
    }

    return Status::ok();
}

Status KvBlockStore::shutdown() {
    if (!initialized_.load(std::memory_order_acquire)) {
        return Status::ok();
    }

    shutting_down_.store(true, std::memory_order_release);

    io_engine_.cancel_all();
    io_engine_.drain();
    wait_pending_callbacks();

    if (file_handle_ != 0) {
        io_engine_.close_file(file_handle_);
        file_handle_ = 0;
    }
    io_engine_.shutdown();

    {
        std::lock_guard<std::mutex> lock(mutex_);
        slots_.clear();
        free_slots_.clear();
        lru_list_.clear();
        key_to_slot_.clear();
        next_write_seq_ = 0;
        resident_ssd_bytes_.store(0, std::memory_order_relaxed);
    }

    initialized_.store(false, std::memory_order_release);
    return Status::ok();
}

void KvBlockStore::wait_pending_callbacks() {
    std::unique_lock<std::mutex> lock(callback_mutex_);
    callbacks_cv_.wait(lock, [this]() { return pending_callbacks_ == 0; });
}

void KvBlockStore::touch_lru_locked(u32 slot_idx) {
    lru_list_.splice(lru_list_.begin(), lru_list_, slots_[slot_idx].lru_iter);
}

void KvBlockStore::release_detached_slot_locked(u32 slot_idx) {
    auto& s = slots_[slot_idx];
    if (s.detached && s.in_flight_ops == 0) {
        s.occupied = false;
        s.detached = false;
        s.key = KvBlockKey{};
        s.payload_bytes = 0;
        s.token_count = 0;
        s.write_seq = 0;
        free_slots_.push_back(slot_idx);
    }
}

Status KvBlockStore::allocate_slot_locked(const KvBlockKey& key, u32& out_slot_idx) {
    auto existing_it = key_to_slot_.find(key);
    if (existing_it != key_to_slot_.end()) {
        const u32 existing_slot = existing_it->second;
        auto& existing = slots_[existing_slot];
        if (existing.in_flight_ops == 0) {
            resident_ssd_bytes_.fetch_sub(existing.payload_bytes, std::memory_order_relaxed);
            touch_lru_locked(existing_slot);
            out_slot_idx = existing_slot;
            return Status::ok();
        }
        // Detach old slot while its async op finishes, and allocate a fresh slot.
        resident_ssd_bytes_.fetch_sub(existing.payload_bytes, std::memory_order_relaxed);
        lru_list_.erase(existing.lru_iter);
        existing.detached = true;
        key_to_slot_.erase(existing_it);
    }

    if (!free_slots_.empty()) {
        const u32 slot_idx = free_slots_.back();
        free_slots_.pop_back();
        lru_list_.push_front(slot_idx);
        slots_[slot_idx].lru_iter = lru_list_.begin();
        out_slot_idx = slot_idx;
        return Status::ok();
    }

    // Evict least-recently-used non-pinned (in_flight_ops == 0) slot.
    for (auto rit = lru_list_.rbegin(); rit != lru_list_.rend(); ++rit) {
        const u32 victim_idx = *rit;
        auto& victim = slots_[victim_idx];
        if (victim.in_flight_ops == 0) {
            key_to_slot_.erase(victim.key);
            resident_ssd_bytes_.fetch_sub(victim.payload_bytes, std::memory_order_relaxed);
            lru_list_.erase(victim.lru_iter);
            victim.occupied = false;
            victim.detached = false;
            victim.payload_bytes = 0;
            evictions_.fetch_add(1, std::memory_order_relaxed);

            lru_list_.push_front(victim_idx);
            victim.lru_iter = lru_list_.begin();
            out_slot_idx = victim_idx;
            return Status::ok();
        }
    }

    return Status::error(StatusCode::OutOfMemory,
                         "All SSD KV slots are currently pinned by in-flight I/O");
}

Status KvBlockStore::write_block(const KvBlockKey& key,
                                 u32 token_count,
                                 KvCompression comp,
                                 const u8* payload,
                                 u32 payload_bytes) {
    auto promise = std::make_shared<std::promise<Status>>();
    std::future<Status> future = promise->get_future();

    Status submit_status = write_block_async(
        key,
        token_count,
        comp,
        payload,
        payload_bytes,
        [promise](Status s) { promise->set_value(std::move(s)); });

    if (!submit_status.is_ok()) {
        return submit_status;
    }

    return future.get();
}

Status KvBlockStore::write_block_async(const KvBlockKey& key,
                                       u32 token_count,
                                       KvCompression comp,
                                       const u8* payload,
                                       u32 payload_bytes,
                                       std::function<void(Status)> cb,
                                       u64* out_req_id) {
    if (!initialized_.load(std::memory_order_acquire) ||
        shutting_down_.load(std::memory_order_acquire)) {
        return Status::error(StatusCode::InternalError, "KvBlockStore is not initialized");
    }
    if (payload_bytes > max_payload_bytes_) {
        return Status::error(StatusCode::InvalidArgument,
                             "payload_bytes exceeds max_payload_bytes");
    }
    if (payload_bytes > 0 && payload == nullptr) {
        return Status::error(StatusCode::InvalidArgument, "payload is null");
    }

    auto io_buf = std::make_shared<AlignedIoBuffer>(slot_stride_bytes_);
    if (!io_buf->valid()) {
        return Status::error(StatusCode::OutOfMemory, "Failed to allocate 4KB-aligned I/O buffer");
    }

    KvDiskBlockHeader hdr{};
    hdr.magic = kKvDiskBlockMagic;
    hdr.version = kKvDiskBlockVersion;
    hdr.model_rev_hash = model_rev_hash_;
    hdr.kv_layout_hash = kv_layout_hash_;
    hdr.layer_id = key.layer_id;
    hdr.sequence_id = key.sequence_id;
    hdr.block_idx = key.block_idx;
    hdr.token_count = token_count;
    hdr.compression = static_cast<u32>(comp);
    hdr.payload_bytes = payload_bytes;
    hdr.payload_checksum = (payload_bytes > 0) ? compute_checksum_64(payload, payload_bytes) : 0ULL;

    if (payload_bytes > 0) {
        std::memcpy(io_buf->data() + sizeof(KvDiskBlockHeader), payload, payload_bytes);
    }

    u32 slot_idx = 0;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        Status alloc_status = allocate_slot_locked(key, slot_idx);
        if (!alloc_status.is_ok()) {
            return alloc_status;
        }

        auto& slot = slots_[slot_idx];
        slot.occupied = true;
        slot.detached = false;
        slot.key = key;
        slot.token_count = token_count;
        slot.compression = comp;
        slot.payload_bytes = payload_bytes;
        slot.write_seq = ++next_write_seq_;
        ++slot.in_flight_ops;
        key_to_slot_[key] = slot_idx;
        resident_ssd_bytes_.fetch_add(payload_bytes, std::memory_order_relaxed);

        hdr.write_seq = slot.write_seq;
    }

    hdr.header_checksum = compute_header_checksum(hdr);
    std::memcpy(io_buf->data(), &hdr, sizeof(KvDiskBlockHeader));

    {
        std::lock_guard<std::mutex> cb_lock(callback_mutex_);
        ++pending_callbacks_;
    }

    const u64 offset = static_cast<u64>(slot_idx) * static_cast<u64>(slot_stride_bytes_);
    auto req_res = io_engine_.submit_write(
        file_handle_,
        offset,
        io_buf->data(),
        slot_stride_bytes_,
        [this, slot_idx, io_buf, cb = std::move(cb)](const storage::IoCompletion& comp_info) {
            Status final_status = comp_info.status;
            if (final_status.is_ok() && comp_info.bytes_transferred != slot_stride_bytes_) {
                final_status = Status::error(StatusCode::IoError, "Short write on KV slab");
            }

            {
                std::lock_guard<std::mutex> lock(mutex_);
                auto& s = slots_[slot_idx];
                if (s.in_flight_ops > 0) {
                    --s.in_flight_ops;
                }
                if (final_status.is_ok()) {
                    ssd_writes_.fetch_add(1, std::memory_order_relaxed);
                    ssd_write_bytes_.fetch_add(comp_info.bytes_transferred, std::memory_order_relaxed);
                }
                release_detached_slot_locked(slot_idx);
            }

            if (cb) {
                cb(final_status);
            }

            {
                std::lock_guard<std::mutex> cb_lock(callback_mutex_);
                if (pending_callbacks_ > 0) {
                    --pending_callbacks_;
                }
            }
            callbacks_cv_.notify_all();
        });

    if (!req_res.is_ok()) {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            auto& s = slots_[slot_idx];
            if (s.in_flight_ops > 0) {
                --s.in_flight_ops;
            }
            if (!s.detached) {
                auto it = key_to_slot_.find(key);
                if (it != key_to_slot_.end() && it->second == slot_idx) {
                    key_to_slot_.erase(it);
                    resident_ssd_bytes_.fetch_sub(s.payload_bytes, std::memory_order_relaxed);
                    lru_list_.erase(s.lru_iter);
                    s.occupied = false;
                    s.payload_bytes = 0;
                    free_slots_.push_back(slot_idx);
                }
            } else {
                release_detached_slot_locked(slot_idx);
            }
        }
        {
            std::lock_guard<std::mutex> cb_lock(callback_mutex_);
            if (pending_callbacks_ > 0) {
                --pending_callbacks_;
            }
        }
        callbacks_cv_.notify_all();
        return req_res.status();
    }

    if (out_req_id != nullptr) {
        *out_req_id = req_res.value();
    }
    return Status::ok();
}

Status KvBlockStore::read_block(const KvBlockKey& key,
                                std::vector<u8>& out_payload,
                                u32& out_token_count,
                                KvCompression& out_comp) {
    struct ReadResult {
        Status status;
        std::vector<u8> payload;
        u32 token_count = 0;
        KvCompression comp = KvCompression::NoneF32;
    };

    auto promise = std::make_shared<std::promise<ReadResult>>();
    std::future<ReadResult> future = promise->get_future();

    Status submit_status = read_block_async(
        key,
        [promise](Status s, std::vector<u8> data, u32 tokens, KvCompression comp) {
            promise->set_value(ReadResult{std::move(s), std::move(data), tokens, comp});
        });

    if (!submit_status.is_ok()) {
        return submit_status;
    }

    ReadResult res = future.get();
    if (!res.status.is_ok()) {
        return res.status;
    }
    out_payload = std::move(res.payload);
    out_token_count = res.token_count;
    out_comp = res.comp;
    return Status::ok();
}

Status KvBlockStore::read_block_async(
    const KvBlockKey& key,
    std::function<void(Status, std::vector<u8>, u32, KvCompression)> cb,
    u64* out_req_id) {
    if (!initialized_.load(std::memory_order_acquire) ||
        shutting_down_.load(std::memory_order_acquire)) {
        return Status::error(StatusCode::InternalError, "KvBlockStore is not initialized");
    }

    u32 slot_idx = 0;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        auto it = key_to_slot_.find(key);
        if (it == key_to_slot_.end()) {
            return Status::error(StatusCode::BoundsError, "KV block not found in SSD store");
        }
        slot_idx = it->second;
        ++slots_[slot_idx].in_flight_ops;
        touch_lru_locked(slot_idx);
    }

    auto io_buf = std::make_shared<AlignedIoBuffer>(slot_stride_bytes_);
    if (!io_buf->valid()) {
        std::lock_guard<std::mutex> lock(mutex_);
        auto& s = slots_[slot_idx];
        if (s.in_flight_ops > 0) {
            --s.in_flight_ops;
        }
        release_detached_slot_locked(slot_idx);
        return Status::error(StatusCode::OutOfMemory, "Failed to allocate 4KB-aligned I/O buffer");
    }

    {
        std::lock_guard<std::mutex> cb_lock(callback_mutex_);
        ++pending_callbacks_;
    }

    const u64 offset = static_cast<u64>(slot_idx) * static_cast<u64>(slot_stride_bytes_);
    auto req_res = io_engine_.submit_read(
        file_handle_,
        offset,
        io_buf->data(),
        slot_stride_bytes_,
        [this, slot_idx, key, io_buf, cb = std::move(cb)](const storage::IoCompletion& comp_info) {
            Status final_status = comp_info.status;
            std::vector<u8> out_payload;
            u32 out_tokens = 0;
            KvCompression out_comp = KvCompression::NoneF32;

            {
                std::lock_guard<std::mutex> lock(mutex_);
                auto& s = slots_[slot_idx];
                if (s.in_flight_ops > 0) {
                    --s.in_flight_ops;
                }
                release_detached_slot_locked(slot_idx);
            }

            if (final_status.is_ok()) {
                if (comp_info.bytes_transferred < sizeof(KvDiskBlockHeader)) {
                    checksum_errors_.fetch_add(1, std::memory_order_relaxed);
                    final_status = Status::error(StatusCode::IoError, "Short read on KV block header");
                } else {
                    KvDiskBlockHeader hdr{};
                    std::memcpy(&hdr, io_buf->data(), sizeof(KvDiskBlockHeader));

                    if (hdr.magic != kKvDiskBlockMagic || hdr.version != kKvDiskBlockVersion ||
                        hdr.header_checksum != compute_header_checksum(hdr)) {
                        checksum_errors_.fetch_add(1, std::memory_order_relaxed);
                        final_status =
                            Status::error(StatusCode::IoError, "KV disk block header checksum mismatch");
                    } else if (hdr.model_rev_hash != model_rev_hash_ ||
                               hdr.kv_layout_hash != kv_layout_hash_) {
                        model_mismatches_.fetch_add(1, std::memory_order_relaxed);
                        final_status =
                            Status::error(StatusCode::IntegrityError, "KV block model/layout mismatch");
                    } else if (hdr.layer_id != key.layer_id || hdr.sequence_id != key.sequence_id ||
                               hdr.block_idx != key.block_idx ||
                               hdr.payload_bytes > max_payload_bytes_ ||
                               sizeof(KvDiskBlockHeader) + hdr.payload_bytes >
                                   comp_info.bytes_transferred) {
                        checksum_errors_.fetch_add(1, std::memory_order_relaxed);
                        final_status =
                            Status::error(StatusCode::IoError, "KV disk block metadata mismatch");
                    } else {
                        const u8* payload_ptr = io_buf->data() + sizeof(KvDiskBlockHeader);
                        const u64 computed_payload_csum =
                            (hdr.payload_bytes > 0)
                                ? compute_checksum_64(payload_ptr, hdr.payload_bytes)
                                : 0ULL;
                        if (computed_payload_csum != hdr.payload_checksum) {
                            checksum_errors_.fetch_add(1, std::memory_order_relaxed);
                            final_status = Status::error(StatusCode::IoError,
                                                         "KV disk block payload checksum mismatch");
                        } else {
                            out_payload.resize(hdr.payload_bytes);
                            if (hdr.payload_bytes > 0) {
                                std::memcpy(out_payload.data(), payload_ptr, hdr.payload_bytes);
                            }
                            out_tokens = hdr.token_count;
                            out_comp = static_cast<KvCompression>(hdr.compression);
                            ssd_reads_.fetch_add(1, std::memory_order_relaxed);
                            ssd_read_bytes_.fetch_add(comp_info.bytes_transferred,
                                                      std::memory_order_relaxed);
                        }
                    }
                }
            }

            if (cb) {
                cb(final_status, std::move(out_payload), out_tokens, out_comp);
            }

            {
                std::lock_guard<std::mutex> cb_lock(callback_mutex_);
                if (pending_callbacks_ > 0) {
                    --pending_callbacks_;
                }
            }
            callbacks_cv_.notify_all();
        });

    if (!req_res.is_ok()) {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            auto& s = slots_[slot_idx];
            if (s.in_flight_ops > 0) {
                --s.in_flight_ops;
            }
            release_detached_slot_locked(slot_idx);
        }
        {
            std::lock_guard<std::mutex> cb_lock(callback_mutex_);
            if (pending_callbacks_ > 0) {
                --pending_callbacks_;
            }
        }
        callbacks_cv_.notify_all();
        return req_res.status();
    }

    if (out_req_id != nullptr) {
        *out_req_id = req_res.value();
    }
    return Status::ok();
}

Status KvBlockStore::cancel_request(u64 req_id) {
    if (!initialized_.load(std::memory_order_acquire)) {
        return Status::error(StatusCode::InternalError, "KvBlockStore is not initialized");
    }
    return io_engine_.cancel(req_id);
}

Status KvBlockStore::drain() {
    if (!initialized_.load(std::memory_order_acquire)) {
        return Status::ok();
    }
    io_engine_.drain();
    wait_pending_callbacks();
    return Status::ok();
}

bool KvBlockStore::contains(const KvBlockKey& key) const {
    std::lock_guard<std::mutex> lock(mutex_);
    return key_to_slot_.find(key) != key_to_slot_.end();
}

void KvBlockStore::erase_from(u32 sequence_id, u32 min_block_idx) {
    std::vector<u32> slots_to_invalidate;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        for (auto it = key_to_slot_.begin(); it != key_to_slot_.end();) {
            if (it->first.sequence_id == sequence_id && it->first.block_idx >= min_block_idx) {
                const u32 slot_idx = it->second;
                auto& s = slots_[slot_idx];
                resident_ssd_bytes_.fetch_sub(s.payload_bytes, std::memory_order_relaxed);
                lru_list_.erase(s.lru_iter);
                it = key_to_slot_.erase(it);
                if (s.in_flight_ops == 0) {
                    s.occupied = false;
                    s.detached = false;
                    s.key = KvBlockKey{};
                    s.payload_bytes = 0;
                    s.token_count = 0;
                    s.write_seq = 0;
                    free_slots_.push_back(slot_idx);
                    slots_to_invalidate.push_back(slot_idx);
                } else {
                    s.detached = true;
                }
            } else {
                ++it;
            }
        }
    }
    if (!slots_to_invalidate.empty() && initialized_.load(std::memory_order_acquire) &&
        !shutting_down_.load(std::memory_order_acquire)) {
        auto zero_buf = std::make_shared<AlignedIoBuffer>(kKvSlotAlignment);
        if (zero_buf->data() != nullptr) {
            for (u32 slot_idx : slots_to_invalidate) {
                const u64 offset = static_cast<u64>(slot_idx) * static_cast<u64>(slot_stride_bytes_);
                (void)io_engine_.submit_write(
                    file_handle_,
                    offset,
                    zero_buf->data(),
                    kKvSlotAlignment,
                    [zero_buf](const storage::IoCompletion&) {});
            }
            (void)io_engine_.drain();
        }
    }
}

Status KvBlockStore::recover_from_disk() {
    if (!initialized_.load(std::memory_order_acquire)) {
        return Status::error(StatusCode::InternalError, "KvBlockStore is not initialized");
    }

    drain();

    {
        std::lock_guard<std::mutex> lock(mutex_);
        slots_.assign(max_slots_, SlotEntry{});
        free_slots_.clear();
        free_slots_.reserve(max_slots_);
        lru_list_.clear();
        key_to_slot_.clear();
        next_write_seq_ = 0;
        resident_ssd_bytes_.store(0, std::memory_order_relaxed);
    }

    AlignedIoBuffer io_buf(slot_stride_bytes_);
    if (!io_buf.valid()) {
        return Status::error(StatusCode::OutOfMemory, "Failed to allocate 4KB-aligned scan buffer");
    }

    const u32 read_bytes = unbuffered_direct_ ? slot_stride_bytes_ : kKvSlotAlignment;
    std::vector<u32> recovered_slots;
    u64 max_seq_seen = 0;

    for (u32 slot_idx = 0; slot_idx < max_slots_; ++slot_idx) {
        const u64 offset = static_cast<u64>(slot_idx) * static_cast<u64>(slot_stride_bytes_);
        auto req_res = io_engine_.submit_read(file_handle_, offset, io_buf.data(), read_bytes);
        if (!req_res.is_ok()) {
            return req_res.status();
        }
        auto comp_res = io_engine_.wait(req_res.value());
        if (!comp_res.is_ok()) {
            return comp_res.status();
        }
        const auto& comp = comp_res.value();
        if (!comp.status.is_ok() || comp.bytes_transferred < sizeof(KvDiskBlockHeader)) {
            continue;
        }

        KvDiskBlockHeader hdr{};
        std::memcpy(&hdr, io_buf.data(), sizeof(KvDiskBlockHeader));

        // Empty / never-written slot
        if (hdr.magic == 0U && hdr.version == 0U) {
            continue;
        }

        if (hdr.magic != kKvDiskBlockMagic || hdr.version != kKvDiskBlockVersion ||
            hdr.header_checksum != compute_header_checksum(hdr)) {
            checksum_errors_.fetch_add(1, std::memory_order_relaxed);
            continue;
        }

        if (hdr.model_rev_hash != model_rev_hash_ || hdr.kv_layout_hash != kv_layout_hash_) {
            model_mismatches_.fetch_add(1, std::memory_order_relaxed);
            continue;
        }

        if (hdr.payload_bytes > max_payload_bytes_ ||
            sizeof(KvDiskBlockHeader) + hdr.payload_bytes > slot_stride_bytes_) {
            checksum_errors_.fetch_add(1, std::memory_order_relaxed);
            continue;
        }

        const KvBlockKey key{hdr.layer_id, hdr.sequence_id, hdr.block_idx};
        if (hdr.write_seq > max_seq_seen) {
            max_seq_seen = hdr.write_seq;
        }

        std::lock_guard<std::mutex> lock(mutex_);
        auto existing_it = key_to_slot_.find(key);
        if (existing_it != key_to_slot_.end()) {
            const u32 prev_slot = existing_it->second;
            if (slots_[prev_slot].write_seq >= hdr.write_seq) {
                continue;
            }
            resident_ssd_bytes_.fetch_sub(slots_[prev_slot].payload_bytes, std::memory_order_relaxed);
            slots_[prev_slot].occupied = false;
            slots_[prev_slot].payload_bytes = 0;
        }

        auto& slot = slots_[slot_idx];
        slot.occupied = true;
        slot.detached = false;
        slot.key = key;
        slot.token_count = hdr.token_count;
        slot.compression = static_cast<KvCompression>(hdr.compression);
        slot.payload_bytes = hdr.payload_bytes;
        slot.write_seq = hdr.write_seq;
        key_to_slot_[key] = slot_idx;
        resident_ssd_bytes_.fetch_add(hdr.payload_bytes, std::memory_order_relaxed);
        recovered_slots.push_back(slot_idx);
    }

    std::lock_guard<std::mutex> lock(mutex_);
    // Sort recovered slots by write_seq ascending so most recent is pushed to front of lru_list_
    std::sort(recovered_slots.begin(), recovered_slots.end(), [this](u32 a, u32 b) {
        return slots_[a].write_seq < slots_[b].write_seq;
    });
    for (u32 slot_idx : recovered_slots) {
        if (slots_[slot_idx].occupied) {
            lru_list_.push_front(slot_idx);
            slots_[slot_idx].lru_iter = lru_list_.begin();
        }
    }

    for (u32 slot_idx = max_slots_; slot_idx > 0; --slot_idx) {
        const u32 idx = slot_idx - 1;
        if (!slots_[idx].occupied) {
            free_slots_.push_back(idx);
        }
    }

    next_write_seq_ = max_seq_seen;
    return Status::ok();
}

}  // namespace wininfer::kv
