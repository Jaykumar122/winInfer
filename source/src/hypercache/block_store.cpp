// Owner: Agent E (HyperCache and Storage)
// HyperCache Block Storage, Integrity, Crash-Safe Journal & Scheduling Policies

#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

#include "wininfer/hypercache/block_store.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>

namespace wininfer::hypercache {

namespace {

constexpr u32 kJournalMagic = 0x57494A4EU;  // "WIJN"
constexpr u32 kJournalVersion = 1;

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

#pragma pack(push, 1)
struct SerializedJournalRecord {
    u32 magic = kJournalMagic;
    u32 version = kJournalVersion;
    u64 seq = 0;
    u8 op = 0;
    u8 kind = 0;
    u8 tier = 0;
    u8 reserved0 = 0;
    u16 dtype = 0;
    u16 quant_scheme = 0;
    u16 quant_bits = 16;
    u16 reserved1 = 0;
    u32 quant_group_size = 0;
    f32 quant_scale = 1.0f;
    f32 quant_zero_point = 0.0f;
    u64 block_id = 0;
    u64 model_rev_hash = 0;
    u32 layer_id = 0;
    u32 token_start = 0;
    u64 sequence_id = 0;
    u32 token_count = 0;
    u32 meta_version = 1;
    u64 block_checksum = 0;
    u64 size_bytes = 0;
    u64 record_checksum = 0;
};
#pragma pack(pop)

SerializedJournalRecord serialize_record(u64 seq, JournalOp op, const CacheBlockMeta& m) noexcept {
    SerializedJournalRecord r{};
    r.magic = kJournalMagic;
    r.version = kJournalVersion;
    r.seq = seq;
    r.op = static_cast<u8>(op);
    r.kind = static_cast<u8>(m.kind);
    r.tier = static_cast<u8>(m.tier);
    r.dtype = static_cast<u16>(m.dtype);
    r.quant_scheme = m.quant.scheme;
    r.quant_bits = m.quant.bits;
    r.quant_group_size = m.quant.group_size;
    r.quant_scale = m.quant.scale;
    r.quant_zero_point = m.quant.zero_point;
    r.block_id = m.block_id;
    r.model_rev_hash = m.model_rev_hash;
    r.layer_id = m.layer_id;
    r.token_start = m.token_start;
    r.sequence_id = m.sequence_id;
    r.token_count = m.token_count;
    r.meta_version = m.version;
    r.block_checksum = m.checksum;
    r.size_bytes = m.size_bytes;
    r.record_checksum = compute_block_checksum(
        &r, sizeof(SerializedJournalRecord) - sizeof(r.record_checksum));
    return r;
}

CacheBlockMeta deserialize_meta(const SerializedJournalRecord& r) noexcept {
    CacheBlockMeta m{};
    m.block_id = r.block_id;
    m.kind = static_cast<CacheStateKind>(r.kind);
    m.tier = static_cast<StorageTier>(r.tier);
    m.dtype = static_cast<CacheDType>(r.dtype);
    m.model_rev_hash = r.model_rev_hash;
    m.layer_id = r.layer_id;
    m.sequence_id = r.sequence_id;
    m.token_start = r.token_start;
    m.token_count = r.token_count;
    m.quant.scheme = r.quant_scheme;
    m.quant.bits = r.quant_bits;
    m.quant.group_size = r.quant_group_size;
    m.quant.scale = r.quant_scale;
    m.quant.zero_point = r.quant_zero_point;
    m.checksum = r.block_checksum;
    m.version = r.meta_version;
    m.size_bytes = r.size_bytes;
    m.committed = true;
    return m;
}

bool verify_record(const SerializedJournalRecord& r) noexcept {
    if (r.magic != kJournalMagic || r.version != kJournalVersion) {
        return false;
    }
    const u64 expected = compute_block_checksum(
        &r, sizeof(SerializedJournalRecord) - sizeof(r.record_checksum));
    return expected == r.record_checksum;
}

}  // namespace

u32 compute_crc32c(const void* data, size_t size) noexcept {
    if (data == nullptr || size == 0) {
        return 0;
    }
    const auto* bytes = static_cast<const u8*>(data);
    u32 crc = 0xFFFFFFFFU;
    for (size_t i = 0; i < size; ++i) {
        crc = (crc >> 8) ^ kCrc32cTable[(crc ^ bytes[i]) & 0xFFU];
    }
    return crc ^ 0xFFFFFFFFU;
}

u64 compute_fnv1a_64(const void* data, size_t size) noexcept {
    constexpr u64 kOffsetBasis = 14695981039346656037ULL;
    constexpr u64 kPrime = 1099511628211ULL;
    u64 hash = kOffsetBasis;
    if (data == nullptr || size == 0) {
        return hash;
    }
    const auto* bytes = static_cast<const u8*>(data);
    for (size_t i = 0; i < size; ++i) {
        hash ^= bytes[i];
        hash *= kPrime;
    }
    return hash;
}

u64 compute_block_checksum(const void* data, size_t size) noexcept {
    const u32 crc = compute_crc32c(data, size);
    const u64 fnv = compute_fnv1a_64(data, size);
    const u32 fnv_folded = static_cast<u32>((fnv >> 32) ^ (fnv & 0xFFFFFFFFULL));
    return (static_cast<u64>(crc) << 32) | static_cast<u64>(fnv_folded);
}

// --- KVDeltaJournal ---

KVDeltaJournal::~KVDeltaJournal() {
    close();
}

Status KVDeltaJournal::open(const std::filesystem::path& journal_path) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (file_handle_ != nullptr) {
        CloseHandle(static_cast<HANDLE>(file_handle_));
        file_handle_ = nullptr;
    }

    if (journal_path.has_parent_path()) {
        std::error_code ec;
        std::filesystem::create_directories(journal_path.parent_path(), ec);
    }

    HANDLE h = CreateFileW(journal_path.c_str(), GENERIC_READ | GENERIC_WRITE,
                           FILE_SHARE_READ, nullptr, OPEN_ALWAYS,
                           FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h == INVALID_HANDLE_VALUE) {
        return Status::error(StatusCode::IoError,
                             "Failed to open journal file: " + journal_path.string());
    }

    path_ = journal_path;
    file_handle_ = h;
    return Status::ok();
}

void KVDeltaJournal::close() {
    std::lock_guard<std::mutex> lock(mutex_);
    if (file_handle_ != nullptr) {
        CloseHandle(static_cast<HANDLE>(file_handle_));
        file_handle_ = nullptr;
    }
}

Status KVDeltaJournal::append(JournalOp op, const CacheBlockMeta& meta, bool sync_flush) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (file_handle_ == nullptr) {
        return Status::error(StatusCode::InternalError, "Journal is not open");
    }

    HANDLE h = static_cast<HANDLE>(file_handle_);
    LARGE_INTEGER zero{};
    if (!SetFilePointerEx(h, zero, nullptr, FILE_END)) {
        return Status::error(StatusCode::IoError, "Failed to seek journal to end");
    }

    const SerializedJournalRecord rec = serialize_record(next_seq_++, op, meta);
    DWORD written = 0;
    if (!WriteFile(h, &rec, static_cast<DWORD>(sizeof(rec)), &written, nullptr) ||
        written != sizeof(rec)) {
        return Status::error(StatusCode::IoError, "Failed to write journal record");
    }

    if (sync_flush) {
        FlushFileBuffers(h);
    }
    return Status::ok();
}

Result<std::vector<CacheBlockMeta>> KVDeltaJournal::recover() {
    std::lock_guard<std::mutex> lock(mutex_);
    if (file_handle_ == nullptr) {
        return Status::error(StatusCode::InternalError, "Journal is not open");
    }

    HANDLE h = static_cast<HANDLE>(file_handle_);
    LARGE_INTEGER zero{};
    if (!SetFilePointerEx(h, zero, nullptr, FILE_BEGIN)) {
        return Status::error(StatusCode::IoError, "Failed to seek journal to start");
    }

    std::unordered_map<u64, CacheBlockMeta> pending_begins;
    std::unordered_map<u64, CacheBlockMeta> committed_blocks;
    u64 max_seq = 0;

    SerializedJournalRecord rec{};
    for (;;) {
        DWORD bytes_read = 0;
        if (!ReadFile(h, &rec, static_cast<DWORD>(sizeof(rec)), &bytes_read, nullptr)) {
            return Status::error(StatusCode::IoError, "Failed reading journal during recovery");
        }
        if (bytes_read == 0) {
            break;
        }
        if (bytes_read < sizeof(rec) || !verify_record(rec)) {
            // Crash-safe tail: stop at first partial or corrupted record.
            break;
        }

        if (rec.seq > max_seq) {
            max_seq = rec.seq;
        }

        const auto op = static_cast<JournalOp>(rec.op);
        CacheBlockMeta meta = deserialize_meta(rec);

        switch (op) {
            case JournalOp::PutBegin:
                pending_begins[meta.block_id] = meta;
                break;
            case JournalOp::PutCommit:
                pending_begins.erase(meta.block_id);
                meta.committed = true;
                committed_blocks[meta.block_id] = meta;
                break;
            case JournalOp::SpillToSsd:
                if (auto it = committed_blocks.find(meta.block_id); it != committed_blocks.end()) {
                    it->second.tier = StorageTier::SSD;
                    it->second.dirty = false;
                } else {
                    meta.tier = StorageTier::SSD;
                    committed_blocks[meta.block_id] = meta;
                }
                break;
            case JournalOp::Evict:
            case JournalOp::Delete:
                pending_begins.erase(meta.block_id);
                committed_blocks.erase(meta.block_id);
                break;
            case JournalOp::Checkpoint:
                meta.committed = true;
                committed_blocks[meta.block_id] = meta;
                break;
        }
    }

    next_seq_ = max_seq + 1;

    std::vector<CacheBlockMeta> result;
    result.reserve(committed_blocks.size());
    for (const auto& [id, m] : committed_blocks) {
        result.push_back(m);
    }
    return result;
}

Status KVDeltaJournal::truncate_and_checkpoint(const std::vector<CacheBlockMeta>& active_blocks) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (file_handle_ == nullptr) {
        return Status::error(StatusCode::InternalError, "Journal is not open");
    }

    HANDLE h = static_cast<HANDLE>(file_handle_);
    LARGE_INTEGER zero{};
    if (!SetFilePointerEx(h, zero, nullptr, FILE_BEGIN) || !SetEndOfFile(h)) {
        return Status::error(StatusCode::IoError, "Failed to truncate journal");
    }

    for (const auto& m : active_blocks) {
        const SerializedJournalRecord rec = serialize_record(next_seq_++, JournalOp::Checkpoint, m);
        DWORD written = 0;
        if (!WriteFile(h, &rec, static_cast<DWORD>(sizeof(rec)), &written, nullptr) ||
            written != sizeof(rec)) {
            return Status::error(StatusCode::IoError, "Failed to write checkpoint record");
        }
    }
    FlushFileBuffers(h);
    return Status::ok();
}

// --- HyperCacheManager ---

HyperCacheManager::~HyperCacheManager() {
    shutdown();
}

Status HyperCacheManager::initialize(const HyperCacheConfig& config) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (initialized_) {
        return Status::ok();
    }

    config_ = config;
    stats_ = {};
    stats_.ram_budget_bytes = config_.ram_budget_bytes;
    ram_used_bytes_ = 0;
    ssd_used_bytes_ = 0;

    std::error_code ec;
    std::filesystem::create_directories(config_.ssd_dir, ec);
    if (ec) {
        return Status::error(StatusCode::IoError,
                             "Failed to create SSD dir: " + ec.message());
    }

    if (config_.use_async_io) {
        storage::AsyncIoConfig io_cfg;
        io_cfg.max_queue_depth = 32;
        io_cfg.worker_threads = 1;
        Status st = async_io_.initialize(io_cfg);
        if (!st) {
            return st;
        }
    }

    if (config_.enable_journal) {
        Status jst = journal_.open(config_.ssd_dir / "hypercache_journal.wal");
        if (!jst) {
            async_io_.shutdown();
            return jst;
        }

        auto rec_res = journal_.recover();
        if (rec_res) {
            for (const auto& m : rec_res.value()) {
                const std::filesystem::path ssd_p = make_ssd_path(m.block_id);
                if (std::filesystem::exists(ssd_p, ec)) {
                    auto record = std::make_unique<BlockRecord>();
                    record->meta = m;
                    record->meta.tier = StorageTier::SSD;
                    record->meta.pin_count = 0;
                    record->meta.committed = true;
                    record->meta.dirty = false;
                    record->ssd_path = ssd_p;
                    record->committed.store(true, std::memory_order_relaxed);
                    record->dirty.store(false, std::memory_order_relaxed);
                    ssd_used_bytes_ += m.size_bytes;
                    blocks_.emplace(m.block_id, std::move(record));
                }
            }
        }
    }

    initialized_ = true;
    return Status::ok();
}

void HyperCacheManager::shutdown() {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!initialized_) {
        return;
    }
    journal_.close();
    async_io_.shutdown();
    blocks_.clear();
    ram_used_bytes_ = 0;
    ssd_used_bytes_ = 0;
    initialized_ = false;
}

std::filesystem::path HyperCacheManager::make_ssd_path(u64 block_id) const {
    return config_.ssd_dir / ("block_" + std::to_string(block_id) + ".bin");
}

Status HyperCacheManager::write_ssd_file(const std::filesystem::path& path, const void* data, size_t size) {
    if (config_.use_async_io && async_io_.is_initialized()) {
        auto fh = async_io_.open_file(path, true, true, false);
        if (!fh) {
            return fh.status();
        }
        const u32 chunk = static_cast<u32>(size);
        auto req = async_io_.submit_write(fh.value(), 0, data, chunk);
        if (!req) {
            async_io_.close_file(fh.value());
            return req.status();
        }
        auto comp = async_io_.wait(req.value());
        async_io_.flush_file(fh.value());
        async_io_.close_file(fh.value());
        if (!comp) {
            return comp.status();
        }
        if (!comp.value().status) {
            return comp.value().status;
        }
        if (comp.value().bytes_transferred != chunk) {
            return Status::error(StatusCode::IoError, "Incomplete SSD async write");
        }
        return Status::ok();
    }

    HANDLE h = CreateFileW(path.c_str(), GENERIC_WRITE, 0, nullptr,
                           CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h == INVALID_HANDLE_VALUE) {
        return Status::error(StatusCode::IoError, "Failed to open SSD block file for write");
    }
    DWORD written = 0;
    BOOL ok = WriteFile(h, data, static_cast<DWORD>(size), &written, nullptr);
    FlushFileBuffers(h);
    CloseHandle(h);
    if (!ok || written != static_cast<DWORD>(size)) {
        return Status::error(StatusCode::IoError, "Failed to write SSD block file");
    }
    return Status::ok();
}

Status HyperCacheManager::read_ssd_file(const std::filesystem::path& path, u64 expected_size, std::vector<u8>& out) {
    out.resize(static_cast<size_t>(expected_size));
    if (expected_size == 0) {
        return Status::ok();
    }

    if (config_.use_async_io && async_io_.is_initialized()) {
        auto fh = async_io_.open_file(path, false, false, false);
        if (!fh) {
            return fh.status();
        }
        auto sz = async_io_.file_size(fh.value());
        if (!sz || sz.value() != expected_size) {
            async_io_.close_file(fh.value());
            return Status::error(StatusCode::IntegrityError, "SSD block file size mismatch");
        }
        const u32 chunk = static_cast<u32>(expected_size);
        auto req = async_io_.submit_read(fh.value(), 0, out.data(), chunk);
        if (!req) {
            async_io_.close_file(fh.value());
            return req.status();
        }
        auto comp = async_io_.wait(req.value());
        async_io_.close_file(fh.value());
        if (!comp) {
            return comp.status();
        }
        if (!comp.value().status) {
            return comp.value().status;
        }
        if (comp.value().bytes_transferred != chunk) {
            return Status::error(StatusCode::IntegrityError, "Incomplete SSD async read");
        }
        return Status::ok();
    }

    HANDLE h = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                           OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h == INVALID_HANDLE_VALUE) {
        return Status::error(StatusCode::IoError, "Failed to open SSD block file for read");
    }
    LARGE_INTEGER fsz{};
    if (!GetFileSizeEx(h, &fsz) || static_cast<u64>(fsz.QuadPart) != expected_size) {
        CloseHandle(h);
        return Status::error(StatusCode::IntegrityError, "SSD block file size mismatch");
    }
    DWORD bytes_read = 0;
    BOOL ok = ReadFile(h, out.data(), static_cast<DWORD>(expected_size), &bytes_read, nullptr);
    CloseHandle(h);
    if (!ok || bytes_read != static_cast<DWORD>(expected_size)) {
        return Status::error(StatusCode::IoError, "Failed to read SSD block file");
    }
    return Status::ok();
}

u64 HyperCacheManager::select_eviction_victim_locked(u64 exclude_block_id) const {
    u64 best_id = 0;
    f64 best_score = (std::numeric_limits<f64>::max)();

    for (const auto& [id, rec] : blocks_) {
        if (id == exclude_block_id) {
            continue;
        }
        if (rec->meta.tier != StorageTier::RAM) {
            continue;
        }
        if (rec->pin_count.load(std::memory_order_relaxed) > 0) {
            continue;
        }
        const f64 score = static_cast<f64>(rec->meta.last_access_tick) +
                          config_.frequency_weight * static_cast<f64>(rec->meta.access_count) * 16.0;
        if (score < best_score) {
            best_score = score;
            best_id = id;
        }
    }
    return best_id;
}

Status HyperCacheManager::ensure_ram_budget_locked(u64 needed_bytes, u64 exclude_block_id) {
    while (ram_used_bytes_ + needed_bytes > config_.ram_budget_bytes) {
        const u64 victim_id = select_eviction_victim_locked(exclude_block_id);
        if (victim_id == 0) {
            return Status::error(StatusCode::OutOfMemory,
                                 "RAM budget exhausted and no unpinned blocks available to evict");
        }

        auto& victim = blocks_.at(victim_id);
        const std::filesystem::path ssd_p = make_ssd_path(victim_id);
        Status wst = write_ssd_file(ssd_p, victim->ram_data.data(), victim->ram_data.size());
        if (!wst) {
            return wst;
        }

        ram_used_bytes_ -= victim->ram_data.size();
        if (victim->ssd_path.empty()) {
            ssd_used_bytes_ += victim->meta.size_bytes;
        }
        victim->ssd_path = ssd_p;
        victim->ram_data.clear();
        victim->ram_data.shrink_to_fit();
        victim->meta.tier = StorageTier::SSD;
        victim->meta.dirty = false;
        victim->dirty.store(false, std::memory_order_relaxed);

        ++stats_.evictions;
        ++stats_.ssd_spills;

        if (config_.enable_journal) {
            journal_.append(JournalOp::SpillToSsd, victim->meta, false);
        }
    }
    return Status::ok();
}

Status HyperCacheManager::put_block(CacheBlockMeta meta, const void* data, size_t size) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!initialized_) {
        return Status::error(StatusCode::InternalError, "HyperCacheManager not initialized");
    }
    if (meta.block_id == 0) {
        return Status::error(StatusCode::InvalidArgument, "block_id must be non-zero");
    }
    if (data == nullptr && size > 0) {
        return Status::error(StatusCode::InvalidArgument, "Null data pointer with non-zero size");
    }

    auto existing = blocks_.find(meta.block_id);
    if (existing != blocks_.end() && existing->second->pin_count.load(std::memory_order_relaxed) > 0) {
        return Status::error(StatusCode::BoundsError, "Cannot overwrite pinned block");
    }

    meta.size_bytes = static_cast<u64>(size);
    meta.checksum = compute_block_checksum(data, size);
    meta.last_access_tick = access_clock_++;
    meta.access_count = 1;
    meta.committed = false;
    meta.dirty = true;

    if (config_.enable_journal) {
        Status jst = journal_.append(JournalOp::PutBegin, meta, false);
        if (!jst) {
            return jst;
        }
    }

    // If replacing an existing block, reclaim its old RAM/SSD accounting.
    if (existing != blocks_.end()) {
        if (existing->second->meta.tier == StorageTier::RAM) {
            ram_used_bytes_ -= existing->second->ram_data.size();
        }
        if (!existing->second->ssd_path.empty()) {
            std::error_code ec;
            std::filesystem::remove(existing->second->ssd_path, ec);
            ssd_used_bytes_ -= existing->second->meta.size_bytes;
        }
        blocks_.erase(existing);
    }

    auto rec = std::make_unique<BlockRecord>();
    rec->meta = meta;
    rec->dirty.store(true, std::memory_order_relaxed);
    rec->committed.store(false, std::memory_order_relaxed);

    if (size <= config_.ram_budget_bytes) {
        Status bst = ensure_ram_budget_locked(size, meta.block_id);
        if (!bst) {
            return bst;
        }
        rec->meta.tier = StorageTier::RAM;
        rec->ram_data.resize(size);
        if (size > 0) {
            std::memcpy(rec->ram_data.data(), data, size);
        }
        ram_used_bytes_ += size;
    } else {
        // Block exceeds total RAM budget: spill directly to SSD.
        const std::filesystem::path ssd_p = make_ssd_path(meta.block_id);
        Status wst = write_ssd_file(ssd_p, data, size);
        if (!wst) {
            return wst;
        }
        rec->ssd_path = ssd_p;
        rec->meta.tier = StorageTier::SSD;
        rec->meta.dirty = false;
        rec->dirty.store(false, std::memory_order_relaxed);
        ssd_used_bytes_ += size;
        ++stats_.ssd_spills;
    }

    rec->meta.committed = true;
    rec->committed.store(true, std::memory_order_release);

    if (config_.enable_journal) {
        Status jst = journal_.append(JournalOp::PutCommit, rec->meta, true);
        if (!jst) {
            return jst;
        }
    }

    blocks_.emplace(meta.block_id, std::move(rec));
    return Status::ok();
}

Result<CacheBlockMeta> HyperCacheManager::get_block(u64 block_id, std::vector<u8>& out_data) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!initialized_) {
        return Status::error(StatusCode::InternalError, "HyperCacheManager not initialized");
    }

    auto it = blocks_.find(block_id);
    if (it == blocks_.end()) {
        ++stats_.misses;
        return Status::error(StatusCode::BoundsError, "Block not found");
    }

    BlockRecord& rec = *it->second;
    rec.meta.last_access_tick = access_clock_++;
    ++rec.meta.access_count;

    if (rec.meta.tier == StorageTier::RAM) {
        const u64 actual = compute_block_checksum(rec.ram_data.data(), rec.ram_data.size());
        if (actual != rec.meta.checksum) {
            ++stats_.integrity_failures;
            return Status::error(StatusCode::IntegrityError, "RAM block checksum mismatch");
        }
        out_data = rec.ram_data;
        ++stats_.hits;
        return rec.meta;
    }

    // SSD tier reload
    std::vector<u8> loaded;
    Status rst = read_ssd_file(rec.ssd_path, rec.meta.size_bytes, loaded);
    if (!rst) {
        if (rst.code() == StatusCode::IntegrityError) {
            ++stats_.integrity_failures;
        }
        return rst;
    }

    const u64 actual = compute_block_checksum(loaded.data(), loaded.size());
    if (actual != rec.meta.checksum) {
        ++stats_.integrity_failures;
        return Status::error(StatusCode::IntegrityError, "SSD block checksum mismatch");
    }

    ++stats_.hits;
    ++stats_.ssd_reloads;

    // Promote back to RAM if it fits in RAM budget.
    if (rec.meta.size_bytes <= config_.ram_budget_bytes) {
        if (ensure_ram_budget_locked(rec.meta.size_bytes, block_id).is_ok()) {
            rec.ram_data = loaded;
            rec.meta.tier = StorageTier::RAM;
            ram_used_bytes_ += rec.meta.size_bytes;
        }
    }

    out_data = std::move(loaded);
    return rec.meta;
}

Status HyperCacheManager::pin_block(u64 block_id) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = blocks_.find(block_id);
    if (it == blocks_.end()) {
        return Status::error(StatusCode::BoundsError, "Block not found");
    }
    const u32 count = it->second->pin_count.fetch_add(1, std::memory_order_relaxed) + 1;
    it->second->meta.pin_count = count;
    return Status::ok();
}

Status HyperCacheManager::unpin_block(u64 block_id) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = blocks_.find(block_id);
    if (it == blocks_.end()) {
        return Status::error(StatusCode::BoundsError, "Block not found");
    }
    const u32 prev = it->second->pin_count.load(std::memory_order_relaxed);
    if (prev == 0) {
        return Status::error(StatusCode::InvalidArgument, "Block pin_count is already 0");
    }
    it->second->pin_count.store(prev - 1, std::memory_order_relaxed);
    it->second->meta.pin_count = prev - 1;
    return Status::ok();
}

Status HyperCacheManager::spill_to_ssd(u64 block_id) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = blocks_.find(block_id);
    if (it == blocks_.end()) {
        return Status::error(StatusCode::BoundsError, "Block not found");
    }
    BlockRecord& rec = *it->second;
    if (rec.pin_count.load(std::memory_order_relaxed) > 0) {
        return Status::error(StatusCode::InvalidArgument, "Cannot spill pinned block");
    }
    if (rec.meta.tier == StorageTier::SSD) {
        return Status::ok();
    }

    const std::filesystem::path ssd_p = make_ssd_path(block_id);
    Status wst = write_ssd_file(ssd_p, rec.ram_data.data(), rec.ram_data.size());
    if (!wst) {
        return wst;
    }

    ram_used_bytes_ -= rec.ram_data.size();
    if (rec.ssd_path.empty()) {
        ssd_used_bytes_ += rec.meta.size_bytes;
    }
    rec.ssd_path = ssd_p;
    rec.ram_data.clear();
    rec.ram_data.shrink_to_fit();
    rec.meta.tier = StorageTier::SSD;
    rec.meta.dirty = false;
    rec.dirty.store(false, std::memory_order_relaxed);

    ++stats_.ssd_spills;
    if (config_.enable_journal) {
        journal_.append(JournalOp::SpillToSsd, rec.meta, true);
    }
    return Status::ok();
}

Status HyperCacheManager::remove_block(u64 block_id) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = blocks_.find(block_id);
    if (it == blocks_.end()) {
        return Status::error(StatusCode::BoundsError, "Block not found");
    }
    if (it->second->pin_count.load(std::memory_order_relaxed) > 0) {
        return Status::error(StatusCode::InvalidArgument, "Cannot remove pinned block");
    }

    if (it->second->meta.tier == StorageTier::RAM) {
        ram_used_bytes_ -= it->second->ram_data.size();
    }
    if (!it->second->ssd_path.empty()) {
        std::error_code ec;
        std::filesystem::remove(it->second->ssd_path, ec);
        ssd_used_bytes_ -= it->second->meta.size_bytes;
    }

    CacheBlockMeta meta_copy = it->second->meta;
    blocks_.erase(it);

    if (config_.enable_journal) {
        journal_.append(JournalOp::Delete, meta_copy, true);
    }
    return Status::ok();
}

bool HyperCacheManager::contains(u64 block_id) const {
    std::lock_guard<std::mutex> lock(mutex_);
    return blocks_.find(block_id) != blocks_.end();
}

Result<CacheBlockMeta> HyperCacheManager::get_meta(u64 block_id) const {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = blocks_.find(block_id);
    if (it == blocks_.end()) {
        return Status::error(StatusCode::BoundsError, "Block not found");
    }
    return it->second->meta;
}

HyperCacheStats HyperCacheManager::stats() const {
    std::lock_guard<std::mutex> lock(mutex_);
    HyperCacheStats s = stats_;
    s.ram_used_bytes = ram_used_bytes_;
    s.ssd_used_bytes = ssd_used_bytes_;
    s.ram_block_count = 0;
    s.ssd_block_count = 0;
    s.pinned_block_count = 0;
    for (const auto& [id, rec] : blocks_) {
        if (rec->meta.tier == StorageTier::RAM) {
            ++s.ram_block_count;
        } else if (rec->meta.tier == StorageTier::SSD) {
            ++s.ssd_block_count;
        }
        if (rec->pin_count.load(std::memory_order_relaxed) > 0) {
            ++s.pinned_block_count;
        }
    }
    return s;
}

// --- Stage 001.18 Policies ---

RecomputeOrReadResult RecomputeOrReadPolicy::evaluate(const RecomputeOrReadInput& input) const noexcept {
    const f64 compute_rate = input.compute_us_per_token_layer > 0.0
                                 ? input.compute_us_per_token_layer
                                 : ewma_compute_us_;
    const f64 ssd_bw = input.ssd_bandwidth_mb_s > 0.0 ? input.ssd_bandwidth_mb_s : ewma_ssd_mb_s_;

    const f64 recompute_us = static_cast<f64>(input.token_count) *
                             static_cast<f64>(input.layer_count) * compute_rate;

    const f64 mb = static_cast<f64>(input.bytes_to_read) / (1024.0 * 1024.0);
    const f64 transfer_us = (mb / std::max(ssd_bw, 1.0)) * 1'000'000.0;
    const f64 ssd_read_us = input.ssd_seek_us + transfer_us;

    RecomputeOrReadResult res;
    res.predicted_recompute_us = recompute_us;
    res.predicted_ssd_read_us = ssd_read_us;
    res.decision = (ssd_read_us <= recompute_us)
                       ? RecomputeDecision::ReadFromSsd
                       : RecomputeDecision::Recompute;
    return res;
}

void RecomputeOrReadPolicy::update_observed_ssd_bandwidth(f64 mb_s) noexcept {
    if (mb_s > 0.0) {
        ewma_ssd_mb_s_ = 0.8 * ewma_ssd_mb_s_ + 0.2 * mb_s;
    }
}

void RecomputeOrReadPolicy::update_observed_compute_rate(f64 us_per_token_layer) noexcept {
    if (us_per_token_layer > 0.0) {
        ewma_compute_us_ = 0.8 * ewma_compute_us_ + 0.2 * us_per_token_layer;
    }
}

void PredictiveExpertPrefetch::record_activation(u32 layer_id, const std::vector<u32>& active_experts) {
    // Expects caller to record layer_id and active_experts; transitions from layer_id to layer_id+1
    // are inferred when consecutive layers are recorded, or self-transitions if layer_id > 0.
    std::lock_guard<std::mutex> lock(mutex_);
    for (size_t i = 0; i < active_experts.size(); ++i) {
        const u64 key = (static_cast<u64>(layer_id) << 32) | static_cast<u64>(active_experts[i]);
        auto& targets = transitions_[key];
        for (size_t j = 0; j < active_experts.size(); ++j) {
            targets[active_experts[j]] += 1.0;
        }
    }
}

std::vector<u32> PredictiveExpertPrefetch::predict_next_layer(
    u32 current_layer_id, const std::vector<u32>& current_experts, u32 top_k) const {
    std::lock_guard<std::mutex> lock(mutex_);
    std::unordered_map<u32, f64> scores;

    for (u32 exp : current_experts) {
        const u64 key = (static_cast<u64>(current_layer_id) << 32) | static_cast<u64>(exp);
        auto it = transitions_.find(key);
        if (it != transitions_.end()) {
            for (const auto& [next_exp, weight] : it->second) {
                scores[next_exp] += weight;
            }
        }
    }

    std::vector<std::pair<u32, f64>> ranked(scores.begin(), scores.end());
    std::sort(ranked.begin(), ranked.end(), [](const auto& a, const auto& b) {
        if (a.second != b.second) {
            return a.second > b.second;
        }
        return a.first < b.first;
    });

    std::vector<u32> result;
    const size_t limit = std::min<size_t>(top_k, ranked.size());
    result.reserve(limit);
    for (size_t i = 0; i < limit; ++i) {
        result.push_back(ranked[i].first);
    }
    return result;
}

void PredictiveExpertPrefetch::decay_history(f64 factor) {
    std::lock_guard<std::mutex> lock(mutex_);
    for (auto& [key, targets] : transitions_) {
        for (auto& [exp, weight] : targets) {
            weight *= factor;
        }
    }
}

void PredictiveExpertPrefetch::clear() {
    std::lock_guard<std::mutex> lock(mutex_);
    transitions_.clear();
}

u64 ContentAddressedPrefixCache::hash_tokens(const u32* tokens, size_t count) noexcept {
    if (tokens == nullptr || count == 0) {
        return 0;
    }
    return compute_fnv1a_64(tokens, count * sizeof(u32));
}

Status ContentAddressedPrefixCache::put_prefix(
    const PrefixKey& key, u32 token_count, const void* state_data, size_t size) {
    if (manager_ == nullptr) {
        return Status::error(StatusCode::InternalError, "HyperCacheManager is not bound");
    }

    u64 block_id = 0;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        auto it = index_.find(key);
        if (it != index_.end()) {
            block_id = it->second.block_id;
            it->second.token_count = token_count;
        } else {
            block_id = next_block_id_++;
            index_.emplace(key, Entry{block_id, token_count});
        }
    }

    CacheBlockMeta meta;
    meta.block_id = block_id;
    meta.kind = CacheStateKind::PrefixSnapshot;
    meta.model_rev_hash = key.model_rev_hash;
    meta.token_start = 0;
    meta.token_count = token_count;
    return manager_->put_block(meta, state_data, size);
}

Result<bool> ContentAddressedPrefixCache::lookup_prefix(
    const PrefixKey& key, std::vector<u8>& out_state) {
    if (manager_ == nullptr) {
        return Status::error(StatusCode::InternalError, "HyperCacheManager is not bound");
    }

    u64 block_id = 0;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        auto it = index_.find(key);
        if (it == index_.end()) {
            return false;
        }
        block_id = it->second.block_id;
    }

    auto res = manager_->get_block(block_id, out_state);
    if (!res) {
        if (res.status().code() == StatusCode::BoundsError) {
            return false;
        }
        return res.status();
    }
    return true;
}

PrefixMatch ContentAddressedPrefixCache::find_longest_prefix(
    u64 model_rev_hash, u64 tokenizer_hash, const u32* tokens, size_t count) const {
    PrefixMatch best{};
    if (tokens == nullptr || count == 0) {
        return best;
    }

    std::lock_guard<std::mutex> lock(mutex_);
    // Incrementally compute FNV-1a over prefixes so lookup is O(count)
    constexpr u64 kOffsetBasis = 14695981039346656037ULL;
    constexpr u64 kPrime = 1099511628211ULL;
    u64 hash = kOffsetBasis;

    for (size_t i = 0; i < count; ++i) {
        const auto* bytes = reinterpret_cast<const u8*>(&tokens[i]);
        for (size_t b = 0; b < sizeof(u32); ++b) {
            hash ^= bytes[b];
            hash *= kPrime;
        }
        PrefixKey key{model_rev_hash, tokenizer_hash, hash};
        auto it = index_.find(key);
        if (it != index_.end()) {
            best.found = true;
            best.block_id = it->second.block_id;
            best.matched_tokens = static_cast<u32>(i + 1);
        }
    }
    return best;
}

ExpertKvCoScheduler::ExpertKvCoScheduler(u64 total_ram_bytes, f64 min_expert_share, f64 max_expert_share)
    : total_ram_bytes_(total_ram_bytes),
      min_expert_share_(std::clamp(min_expert_share, 0.05, 0.95)),
      max_expert_share_(std::clamp(max_expert_share, min_expert_share_, 0.95)) {
    const f64 init_share = 0.5 * (min_expert_share_ + max_expert_share_);
    current_.expert_ram_bytes = static_cast<u64>(static_cast<f64>(total_ram_bytes_) * init_share);
    current_.kv_ram_bytes = total_ram_bytes_ - current_.expert_ram_bytes;
}

CoScheduleBudget ExpertKvCoScheduler::rebalance(
    u32 active_sequences, f64 recent_expert_hit_rate, f64 recent_kv_pressure) {
    const f64 kv_demand = std::clamp(
        recent_kv_pressure + 0.05 * static_cast<f64>(active_sequences), 0.0, 1.0);
    const f64 expert_miss = std::clamp(1.0 - recent_expert_hit_rate, 0.0, 1.0);

    f64 share = 0.5 + 0.3 * (expert_miss - kv_demand);
    share = std::clamp(share, min_expert_share_, max_expert_share_);

    current_.expert_ram_bytes = static_cast<u64>(static_cast<f64>(total_ram_bytes_) * share);
    current_.kv_ram_bytes = total_ram_bytes_ - current_.expert_ram_bytes;
    return current_;
}

}  // namespace wininfer::hypercache
