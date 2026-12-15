// Owner: Agent D (WinInfer Campaign 008)
// 3-Tier KV Cache Hierarchy: GPU VRAM Staging -> System RAM Staging Pool -> SSD KvBlockStore

#include "wininfer/kv/kv_hierarchy.hpp"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

#ifdef WININFER_HAS_CUDA
#include <cuda_runtime.h>
#endif

namespace wininfer::kv {

namespace {

constexpr u64 kMaxAsyncQueueDepth = 32ULL;

u64 elapsed_us(std::chrono::steady_clock::time_point start) noexcept {
    const auto end = std::chrono::steady_clock::now();
    return static_cast<u64>(
        std::chrono::duration_cast<std::chrono::microseconds>(end - start).count());
}

bool query_avail_phys_bytes(u64& out_avail) noexcept {
#ifdef _WIN32
    MEMORYSTATUSEX mem{};
    mem.dwLength = sizeof(mem);
    if (GlobalMemoryStatusEx(&mem)) {
        out_avail = static_cast<u64>(mem.ullAvailPhys);
        return true;
    }
#endif
    return false;
}

u64 resolve_safety_reserve_bytes(u64 default_bytes) noexcept {
    const char* v = std::getenv("WININFER_KV_SAFETY_RESERVE_MB");
    if (v != nullptr && v[0] != '\0') {
        const u64 mb = std::strtoull(v, nullptr, 10);
        if (mb > 0ULL) {
            return mb * 1024ULL * 1024ULL;
        }
    }
    return default_bytes;
}

bool is_adaptive_pressure_env_enabled() noexcept {
    const char* v = std::getenv("WININFER_ENABLE_ADAPTIVE_KV_PRESSURE_C051");
    return v != nullptr && v[0] == '1';
}

}  // namespace

KvHierarchy::~KvHierarchy() {
    shutdown();
}

Status KvHierarchy::init(const KvMemoryConfig& config,
                         u32 num_kv_layers,
                         u32 num_kv_heads,
                         u32 head_dim,
                         u64 model_rev_hash,
                         u64 kv_layout_hash,
                         u32 sequence_id) {
    if (initialized_.load(std::memory_order_acquire)) {
        Status s = shutdown();
        if (!s.is_ok()) {
            return s;
        }
    }

    if (num_kv_layers == 0 || num_kv_heads == 0 || head_dim == 0 || config.block_size_tokens == 0) {
        return Status::error(StatusCode::InvalidArgument,
                             "KvHierarchy::init requires non-zero layers, heads, head_dim, and block_size_tokens");
    }

    u64 stride_u64 = 0;
    if (!checked_mul_u64(static_cast<u64>(num_kv_heads), static_cast<u64>(head_dim), stride_u64) ||
        stride_u64 > (std::numeric_limits<u32>::max)()) {
        return Status::error(StatusCode::BoundsError, "KV token stride overflow");
    }

    u64 block_elems_u64 = 0;
    if (!checked_mul_u64(static_cast<u64>(config.block_size_tokens), stride_u64, block_elems_u64)) {
        return Status::error(StatusCode::BoundsError, "KV block element count overflow");
    }

    u64 f32_half_bytes = 0;
    if (!checked_mul_u64(block_elems_u64, sizeof(f32), f32_half_bytes) ||
        !checked_mul_u64(f32_half_bytes, 2ULL, f32_block_bytes_)) {
        return Status::error(StatusCode::BoundsError, "KV block byte size overflow");
    }

    const u32 half_comp_bytes = kv_compressed_bytes(
        config.block_size_tokens, num_kv_heads, head_dim, static_cast<int>(config.compression));
    if (half_comp_bytes == 0 ||
        half_comp_bytes > (std::numeric_limits<u32>::max)() / 2U) {
        return Status::error(StatusCode::InvalidArgument, "Invalid KV compression parameters");
    }

    std::lock_guard<std::mutex> lock(mutex_);

    config_ = config;
    num_kv_layers_ = num_kv_layers;
    num_kv_heads_ = num_kv_heads;
    head_dim_ = head_dim;
    tokens_stride_ = static_cast<u32>(stride_u64);
    model_rev_hash_ = model_rev_hash;
    kv_layout_hash_ = kv_layout_hash;
    sequence_id_ = sequence_id;
    max_payload_bytes_ = half_comp_bytes * 2U;

    effective_mode_ = (config_.mode == KvCacheMode::Auto) ? KvCacheMode::RamOnly : config_.mode;
    shutting_down_.store(false, std::memory_order_release);

    blocks_.clear();
    active_block_per_layer_.assign(num_kv_layers_, 0U);
    has_active_block_per_layer_.assign(num_kv_layers_, false);
    scratch_.clear();
    scratch_.resize(num_kv_layers_);

    seq_len_ = 0;
    tick_counter_ = 0;
    resident_ram_bytes_ = 0;
    resident_vram_bytes_ = 0;
    allocated_bytes_ = 0;
    pending_writes_ = 0;
    pending_prefetches_ = 0;

    hits_ = 0;
    misses_ = 0;
    evictions_ = 0;
    prefetch_issued_ = 0;
    prefetch_hits_ = 0;
    prefetch_wasted_ = 0;
    encode_us_ = 0;
    decode_us_ = 0;
    vram_hits_ = 0;
    h2d_bytes_ = 0;
    d2h_bytes_ = 0;

    if (effective_mode_ == KvCacheMode::SsdBacked || effective_mode_ == KvCacheMode::Hybrid) {
        Status bs = ensure_block_store_locked();
        if (!bs.is_ok()) {
            return bs;
        }
        recover_existing_blocks_locked();
    }

    initialized_.store(true, std::memory_order_release);
    return Status::ok();
}

Status KvHierarchy::shutdown() {
    if (!initialized_.load(std::memory_order_acquire)) {
        return Status::ok();
    }

    shutting_down_.store(true, std::memory_order_release);

    {
        std::unique_lock<std::mutex> lock(mutex_);
        wait_async_ops_locked(lock);
    }

    if (block_store_initialized_) {
        block_store_.drain();
        block_store_.shutdown();
        block_store_initialized_ = false;
    }

    {
        std::lock_guard<std::mutex> lock(mutex_);
        for (auto& kv : blocks_) {
            release_vram_buffers_locked(kv.second);
            release_ram_buffers_locked(kv.second);
        }
        blocks_.clear();
        active_block_per_layer_.clear();
        has_active_block_per_layer_.clear();
        scratch_.clear();
        resident_ram_bytes_ = 0;
        resident_vram_bytes_ = 0;
        allocated_bytes_ = 0;
        seq_len_ = 0;
    }

    initialized_.store(false, std::memory_order_release);
    return Status::ok();
}

Status KvHierarchy::ensure_block_store_locked() {
    if (block_store_initialized_) {
        return Status::ok();
    }
    Status s = block_store_.init(config_.cache_dir,
                                 config_.ssd_budget_bytes,
                                 max_payload_bytes_,
                                 model_rev_hash_,
                                 kv_layout_hash_,
                                 config_.unbuffered_direct);
    if (!s.is_ok()) {
        return s;
    }
    block_store_initialized_ = true;
    return Status::ok();
}

void KvHierarchy::recover_existing_blocks_locked() {
    if (!block_store_initialized_) {
        return;
    }
    u32 max_pos = 0;
    for (u32 layer = 0; layer < num_kv_layers_; ++layer) {
        for (u32 bidx = 0;; ++bidx) {
            const KvBlockKey store_key{layer, sequence_id_, bidx};
            if (!block_store_.contains(store_key)) {
                break;
            }
            const BlockKey key{layer, bidx};
            ResidentBlock blk{};
            blk.key = key;
            blk.tier = Tier::Ssd;
            blk.token_count = config_.block_size_tokens;
            blk.on_ssd = true;
            blk.dirty = false;
            blk.logical_bytes = max_payload_bytes_;
            blocks_.emplace(key, std::move(blk));
            allocated_bytes_ += max_payload_bytes_;
            const u32 end_pos = (bidx + 1U) * config_.block_size_tokens;
            if (end_pos > max_pos) {
                max_pos = end_pos;
            }
        }
    }
    if (max_pos > seq_len_) {
        seq_len_ = max_pos;
    }
}

void KvHierarchy::release_ram_buffers_locked(ResidentBlock& blk) {
    if (blk.ram_bytes > 0) {
        resident_ram_bytes_ = (resident_ram_bytes_ >= blk.ram_bytes)
                                  ? (resident_ram_bytes_ - blk.ram_bytes)
                                  : 0ULL;
        blk.ram_bytes = 0;
    }
    std::vector<f32>().swap(blk.k_f32);
    std::vector<f32>().swap(blk.v_f32);
    std::vector<u8>().swap(blk.k_comp);
    std::vector<u8>().swap(blk.v_comp);
    blk.compressed_in_ram = false;
}

void KvHierarchy::release_vram_buffers_locked(ResidentBlock& blk) {
#ifdef WININFER_HAS_CUDA
    if (blk.k_vram != nullptr) {
        cudaFree(blk.k_vram);
        blk.k_vram = nullptr;
    }
    if (blk.v_vram != nullptr) {
        cudaFree(blk.v_vram);
        blk.v_vram = nullptr;
    }
#else
    blk.k_vram = nullptr;
    blk.v_vram = nullptr;
#endif
    if (blk.vram_bytes > 0) {
        resident_vram_bytes_ = (resident_vram_bytes_ >= blk.vram_bytes)
                                   ? (resident_vram_bytes_ - blk.vram_bytes)
                                   : 0ULL;
        blk.vram_bytes = 0;
    }
}

void KvHierarchy::stage_block_to_vram_locked(ResidentBlock& blk) {
#ifdef WININFER_HAS_CUDA
    if (config_.vram_budget_bytes == 0 || blk.k_f32.empty() || blk.v_f32.empty()) {
        return;
    }
    const u64 half_bytes = static_cast<u64>(blk.k_f32.size()) * sizeof(f32);
    const u64 total_bytes = half_bytes * 2ULL;
    if (blk.vram_bytes == 0 && resident_vram_bytes_ + total_bytes > config_.vram_budget_bytes) {
        return;
    }
    if (blk.k_vram == nullptr) {
        if (cudaMalloc(&blk.k_vram, static_cast<size_t>(half_bytes)) != cudaSuccess) {
            blk.k_vram = nullptr;
            return;
        }
        if (cudaMalloc(&blk.v_vram, static_cast<size_t>(half_bytes)) != cudaSuccess) {
            cudaFree(blk.k_vram);
            blk.k_vram = nullptr;
            blk.v_vram = nullptr;
            return;
        }
        blk.vram_bytes = total_bytes;
        resident_vram_bytes_ += total_bytes;
    }
    if (cudaMemcpyAsync(blk.k_vram, blk.k_f32.data(), static_cast<size_t>(half_bytes),
                        cudaMemcpyHostToDevice, nullptr) == cudaSuccess &&
        cudaMemcpyAsync(blk.v_vram, blk.v_f32.data(), static_cast<size_t>(half_bytes),
                        cudaMemcpyHostToDevice, nullptr) == cudaSuccess) {
        h2d_bytes_ += total_bytes;
    }
#else
    (void)blk;
#endif
}

Status KvHierarchy::encode_block_payload(const ResidentBlock& blk, std::vector<u8>& out_payload) {
    if (blk.token_count == 0) {
        out_payload.clear();
        return Status::ok();
    }
    if (blk.compressed_in_ram && !blk.k_comp.empty() && !blk.v_comp.empty()) {
        out_payload.resize(blk.k_comp.size() + blk.v_comp.size());
        std::memcpy(out_payload.data(), blk.k_comp.data(), blk.k_comp.size());
        std::memcpy(out_payload.data() + blk.k_comp.size(), blk.v_comp.data(), blk.v_comp.size());
        return Status::ok();
    }
    if (blk.k_f32.empty() || blk.v_f32.empty()) {
        return Status::error(StatusCode::InternalError, "Cannot encode empty f32 block");
    }

    const auto start = std::chrono::steady_clock::now();
    std::vector<u8> k_enc;
    std::vector<u8> v_enc;
    const int comp_mode = static_cast<int>(config_.compression);
    Status sk = encode_kv_tensor(blk.k_f32.data(), blk.token_count, num_kv_heads_, head_dim_, comp_mode, k_enc);
    if (!sk.is_ok()) {
        return sk;
    }
    Status sv = encode_kv_tensor(blk.v_f32.data(), blk.token_count, num_kv_heads_, head_dim_, comp_mode, v_enc);
    if (!sv.is_ok()) {
        return sv;
    }
    encode_us_ += elapsed_us(start);

    out_payload.resize(k_enc.size() + v_enc.size());
    std::memcpy(out_payload.data(), k_enc.data(), k_enc.size());
    std::memcpy(out_payload.data() + k_enc.size(), v_enc.data(), v_enc.size());
    return Status::ok();
}

Status KvHierarchy::materialize_f32_locked(ResidentBlock& blk) {
    if (!blk.k_f32.empty() && !blk.v_f32.empty()) {
        return Status::ok();
    }
    const size_t full_elems = static_cast<size_t>(config_.block_size_tokens) * tokens_stride_;
    std::vector<f32> k_buf(full_elems, 0.0f);
    std::vector<f32> v_buf(full_elems, 0.0f);

    if (blk.compressed_in_ram && blk.token_count > 0) {
        const auto start = std::chrono::steady_clock::now();
        const int comp_mode = static_cast<int>(config_.compression);
        Status sk = decode_kv_tensor(blk.k_comp.data(),
                                     static_cast<u32>(blk.k_comp.size()),
                                     blk.token_count,
                                     num_kv_heads_,
                                     head_dim_,
                                     comp_mode,
                                     k_buf.data());
        if (!sk.is_ok()) {
            return sk;
        }
        Status sv = decode_kv_tensor(blk.v_comp.data(),
                                     static_cast<u32>(blk.v_comp.size()),
                                     blk.token_count,
                                     num_kv_heads_,
                                     head_dim_,
                                     comp_mode,
                                     v_buf.data());
        if (!sv.is_ok()) {
            return sv;
        }
        decode_us_ += elapsed_us(start);
    }

    const u64 new_ram_bytes = static_cast<u64>(full_elems) * sizeof(f32) * 2ULL;
    resident_ram_bytes_ = (resident_ram_bytes_ >= blk.ram_bytes)
                              ? (resident_ram_bytes_ - blk.ram_bytes + new_ram_bytes)
                              : new_ram_bytes;
    blk.ram_bytes = new_ram_bytes;
    blk.k_f32 = std::move(k_buf);
    blk.v_f32 = std::move(v_buf);
    std::vector<u8>().swap(blk.k_comp);
    std::vector<u8>().swap(blk.v_comp);
    blk.compressed_in_ram = false;
    return Status::ok();
}

Status KvHierarchy::decode_block_to_scratch_locked(u32 layer_id, const ResidentBlock& blk) {
    LayerScratch& sc = scratch_[layer_id];
    if (sc.valid && sc.block_idx == blk.key.block_idx && sc.generation == blk.generation &&
        sc.token_count == blk.token_count) {
        return Status::ok();
    }

    const size_t full_elems = static_cast<size_t>(config_.block_size_tokens) * tokens_stride_;
    if (sc.k.size() != full_elems) {
        sc.k.resize(full_elems);
    }
    if (sc.v.size() != full_elems) {
        sc.v.resize(full_elems);
    }

    if (blk.token_count > 0) {
        const auto start = std::chrono::steady_clock::now();
        const int comp_mode = static_cast<int>(config_.compression);
        Status sk = decode_kv_tensor(blk.k_comp.data(),
                                     static_cast<u32>(blk.k_comp.size()),
                                     blk.token_count,
                                     num_kv_heads_,
                                     head_dim_,
                                     comp_mode,
                                     sc.k.data());
        if (!sk.is_ok()) {
            sc.valid = false;
            return sk;
        }
        Status sv = decode_kv_tensor(blk.v_comp.data(),
                                     static_cast<u32>(blk.v_comp.size()),
                                     blk.token_count,
                                     num_kv_heads_,
                                     head_dim_,
                                     comp_mode,
                                     sc.v.data());
        if (!sv.is_ok()) {
            sc.valid = false;
            return sv;
        }
        decode_us_ += elapsed_us(start);
    }

    sc.valid = true;
    sc.block_idx = blk.key.block_idx;
    sc.token_count = blk.token_count;
    sc.generation = blk.generation;
    return Status::ok();
}

Status KvHierarchy::seal_block_locked(ResidentBlock& blk, std::vector<PendingWrite>& out_writes) {
    blk.is_active = false;

    if (blk.tier != Tier::Ram) {
        return Status::ok();
    }

    if (config_.compression != KvCompression::NoneF32 && !blk.compressed_in_ram && blk.token_count > 0) {
        const auto start = std::chrono::steady_clock::now();
        std::vector<u8> k_enc;
        std::vector<u8> v_enc;
        const int comp_mode = static_cast<int>(config_.compression);
        Status sk = encode_kv_tensor(blk.k_f32.data(), blk.token_count, num_kv_heads_, head_dim_, comp_mode, k_enc);
        if (!sk.is_ok()) {
            return sk;
        }
        Status sv = encode_kv_tensor(blk.v_f32.data(), blk.token_count, num_kv_heads_, head_dim_, comp_mode, v_enc);
        if (!sv.is_ok()) {
            return sv;
        }
        encode_us_ += elapsed_us(start);

        const u64 new_ram_bytes = static_cast<u64>(k_enc.size() + v_enc.size());
        resident_ram_bytes_ = (resident_ram_bytes_ >= blk.ram_bytes)
                                  ? (resident_ram_bytes_ - blk.ram_bytes + new_ram_bytes)
                                  : new_ram_bytes;
        blk.ram_bytes = new_ram_bytes;
        blk.k_comp = std::move(k_enc);
        blk.v_comp = std::move(v_enc);
        std::vector<f32>().swap(blk.k_f32);
        std::vector<f32>().swap(blk.v_f32);
        blk.compressed_in_ram = true;
    }

    if (effective_mode_ == KvCacheMode::SsdBacked && blk.dirty && !blk.in_flight_write && blk.token_count > 0) {
        PendingWrite pw;
        pw.key = blk.key;
        pw.token_count = blk.token_count;
        Status es = encode_block_payload(blk, pw.payload);
        if (!es.is_ok()) {
            return es;
        }
        blk.in_flight_write = true;
        blk.evict_after_write = true;
        ++pending_writes_;
        ++evictions_;
        out_writes.push_back(std::move(pw));
    }

    return Status::ok();
}

void KvHierarchy::dispatch_writes(std::vector<PendingWrite>& writes) {
    for (auto& pw : writes) {
        const KvBlockKey store_key{pw.key.layer_id, sequence_id_, pw.key.block_idx};
        const BlockKey map_key = pw.key;
        const u32 tc = pw.token_count;
        const u32 payload_bytes = static_cast<u32>(pw.payload.size());
        const u8* payload_ptr = pw.payload.data();

        const auto io_start = std::chrono::steady_clock::now();
        Status ws = block_store_.write_block_async(
            store_key,
            tc,
            config_.compression,
            payload_ptr,
            payload_bytes,
            [this, map_key, io_start](Status st) {
                ssd_write_us_.fetch_add(elapsed_us(io_start), std::memory_order_relaxed);
                std::lock_guard<std::mutex> lk(mutex_);
                auto it = blocks_.find(map_key);
                if (it != blocks_.end()) {
                    ResidentBlock& blk = it->second;
                    blk.in_flight_write = false;
                    if (st.is_ok()) {
                        blk.dirty = false;
                        blk.on_ssd = true;
                        if (blk.evict_after_write) {
                            blk.evict_after_write = false;
                            if (blk.prefetched_unused) {
                                ++prefetch_wasted_;
                                blk.prefetched_unused = false;
                            }
                            release_ram_buffers_locked(blk);
                            blk.tier = Tier::Ssd;
                        }
                    } else {
                        blk.evict_after_write = false;
                    }
                }
                if (pending_writes_ > 0) {
                    --pending_writes_;
                }
                async_cv_.notify_all();
            });

        if (!ws.is_ok()) {
            std::lock_guard<std::mutex> lk(mutex_);
            auto it = blocks_.find(map_key);
            if (it != blocks_.end()) {
                it->second.in_flight_write = false;
                it->second.evict_after_write = false;
            }
            if (pending_writes_ > 0) {
                --pending_writes_;
            }
            async_cv_.notify_all();
        }
    }
    writes.clear();
}

void KvHierarchy::wait_async_ops_locked(std::unique_lock<std::mutex>& lock) {
    async_cv_.wait(lock, [this]() {
        return pending_writes_ == 0 && pending_prefetches_ == 0;
    });
}

Status KvHierarchy::ensure_ram_budget_locked(std::unique_lock<std::mutex>& lock,
                                             u64 required_bytes,
                                             const BlockKey* exclude_key,
                                             std::vector<PendingWrite>& out_writes) {
    const bool adaptive = config_.adaptive_pressure_enabled || is_adaptive_pressure_env_enabled();
    if (config_.ram_budget_bytes == 0 && !adaptive) {
        return Status::ok();
    }

    const u64 safety_reserve = adaptive ? resolve_safety_reserve_bytes(config_.safety_reserve_bytes) : 0ULL;
    auto needs_eviction = [&]() -> bool {
        if (config_.ram_budget_bytes > 0 && resident_ram_bytes_ + required_bytes > config_.ram_budget_bytes) {
            return true;
        }
        if (adaptive) {
            if (pressure_active_ || (pressure_check_counter_++ % 16ULL) == 0ULL || cached_avail_phys_bytes_ == 0ULL) {
                u64 avail = 0ULL;
                if (query_avail_phys_bytes(avail)) {
                    cached_avail_phys_bytes_ = avail;
                }
            }
            if (cached_avail_phys_bytes_ > 0ULL) {
                const u64 threshold = safety_reserve + required_bytes + (pressure_active_ ? config_.hysteresis_bytes : 0ULL);
                if (cached_avail_phys_bytes_ < threshold) {
                    pressure_active_ = true;
                    return true;
                }
                pressure_active_ = false;
            }
        }
        return false;
    };

    u32 pressure_evictions = 0;
    while (needs_eviction()) {
        if (effective_mode_ == KvCacheMode::RamOnly) {
            if (config_.mode == KvCacheMode::Auto) {
                effective_mode_ = KvCacheMode::Hybrid;
                Status bs = ensure_block_store_locked();
                if (!bs.is_ok()) {
                    return bs;
                }
            } else {
                return Status::error(StatusCode::BoundsError,
                                     "RAM budget exceeded in RamOnly mode");
            }
        }
        if (pressure_active_ && config_.ram_budget_bytes == 0 && pressure_evictions >= 8U) {
            // Bounded per-call eviction batch under external OS memory pressure
            break;
        }

        // Backpressure if async SSD write queue is full
        if (pending_writes_ >= kMaxAsyncQueueDepth) {
            if (!out_writes.empty()) {
                lock.unlock();
                dispatch_writes(out_writes);
                lock.lock();
            }
            async_cv_.wait(lock, [this]() {
                return pending_writes_ < kMaxAsyncQueueDepth || shutting_down_.load(std::memory_order_acquire);
            });
            continue;
        }

        // Find coldest non-active, non-pinned block in RAM using hybrid recency + frequency
        auto victim_it = blocks_.end();
        u64 best_score = (std::numeric_limits<u64>::max)();

        for (auto it = blocks_.begin(); it != blocks_.end(); ++it) {
            const ResidentBlock& blk = it->second;
            if (blk.tier != Tier::Ram || blk.is_active || blk.in_flight_write ||
                blk.in_flight_prefetch || blk.pin_count > 0 || blk.ram_bytes == 0) {
                continue;
            }
            if (exclude_key != nullptr && blk.key == *exclude_key) {
                continue;
            }
            const u64 score = blk.last_access_tick + blk.access_count * 16ULL;
            if (score < best_score) {
                best_score = score;
                victim_it = it;
            }
        }

        if (victim_it == blocks_.end()) {
            // No evictable block right now; if writes are in flight, dispatch and wait for them
            if (!out_writes.empty()) {
                lock.unlock();
                dispatch_writes(out_writes);
                lock.lock();
                continue;
            }
            if (pending_writes_ > 0) {
                async_cv_.wait(lock, [this]() {
                    return pending_writes_ == 0 || shutting_down_.load(std::memory_order_acquire);
                });
                continue;
            }
            // Nothing left to evict (all blocks are active/pinned)
            break;
        }

        ResidentBlock& victim = victim_it->second;
        if (!victim.dirty && victim.on_ssd) {
            if (victim.prefetched_unused) {
                ++prefetch_wasted_;
                victim.prefetched_unused = false;
            }
            release_ram_buffers_locked(victim);
            victim.tier = Tier::Ssd;
            ++evictions_;
        } else {
            PendingWrite pw;
            pw.key = victim.key;
            pw.token_count = victim.token_count;
            Status es = encode_block_payload(victim, pw.payload);
            if (!es.is_ok()) {
                return es;
            }
            victim.in_flight_write = true;
            victim.evict_after_write = true;
            ++pending_writes_;
            ++evictions_;
            out_writes.push_back(std::move(pw));

            // Dispatch immediately and wait if we still need RAM
            lock.unlock();
            dispatch_writes(out_writes);
            lock.lock();
            if (resident_ram_bytes_ + required_bytes > config_.ram_budget_bytes && pending_writes_ > 0) {
                async_cv_.wait(lock, [this]() {
                    return pending_writes_ == 0 || shutting_down_.load(std::memory_order_acquire);
                });
            }
        }
    }

    return Status::ok();
}

Status KvHierarchy::append_token(u32 layer_id, u32 pos, const f32* k, const f32* v) {
    if (!initialized_.load(std::memory_order_acquire)) {
        return Status::error(StatusCode::InvalidArgument, "KvHierarchy is not initialized");
    }
    if (layer_id >= num_kv_layers_ || k == nullptr || v == nullptr) {
        return Status::error(StatusCode::InvalidArgument, "Invalid layer_id or null KV pointer");
    }

    const u32 block_idx = pos / config_.block_size_tokens;
    const u32 offset = pos % config_.block_size_tokens;
    const BlockKey key{layer_id, block_idx};

    std::vector<PendingWrite> pending_writes;
    std::unique_lock<std::mutex> lock(mutex_);

    // Seal previous active block on this layer if moving to a different block
    if (has_active_block_per_layer_[layer_id] && active_block_per_layer_[layer_id] != block_idx) {
        const BlockKey prev_key{layer_id, active_block_per_layer_[layer_id]};
        auto prev_it = blocks_.find(prev_key);
        if (prev_it != blocks_.end()) {
            Status ss = seal_block_locked(prev_it->second, pending_writes);
            if (!ss.is_ok()) {
                return ss;
            }
        }
        has_active_block_per_layer_[layer_id] = false;
    }

    auto it = blocks_.find(key);
    if (it == blocks_.end()) {
        Status bs = ensure_ram_budget_locked(lock, f32_block_bytes_, nullptr, pending_writes);
        if (!bs.is_ok()) {
            return bs;
        }

        const size_t full_elems = static_cast<size_t>(config_.block_size_tokens) * tokens_stride_;
        ResidentBlock blk{};
        blk.key = key;
        blk.tier = Tier::Ram;
        blk.is_active = true;
        blk.dirty = true;
        blk.ram_bytes = f32_block_bytes_;
        blk.logical_bytes = max_payload_bytes_;
        blk.last_access_tick = ++tick_counter_;
        blk.access_count = 1;
        blk.k_f32.assign(full_elems, 0.0f);
        blk.v_f32.assign(full_elems, 0.0f);

        resident_ram_bytes_ += f32_block_bytes_;
        allocated_bytes_ += max_payload_bytes_;
        it = blocks_.emplace(key, std::move(blk)).first;
    } else {
        // Wait if this specific block is currently in-flight for write or prefetch
        if (it->second.in_flight_write || it->second.in_flight_prefetch) {
            if (!pending_writes.empty()) {
                lock.unlock();
                dispatch_writes(pending_writes);
                lock.lock();
            }
            async_cv_.wait(lock, [this, key]() {
                auto fit = blocks_.find(key);
                return fit == blocks_.end() ||
                       (!fit->second.in_flight_write && !fit->second.in_flight_prefetch);
            });
            it = blocks_.find(key);
            if (it == blocks_.end()) {
                return Status::error(StatusCode::InternalError, "Block disappeared during wait");
            }
        }

        if (it->second.tier == Tier::Ssd) {
            // Load cold block back from SSD into RAM
            Status bs = ensure_ram_budget_locked(lock, f32_block_bytes_, &key, pending_writes);
            if (!bs.is_ok()) {
                return bs;
            }
            const KvBlockKey store_key{layer_id, sequence_id_, block_idx};
            std::vector<u8> payload;
            u32 tc = 0;
            KvCompression comp = config_.compression;

            lock.unlock();
            if (!pending_writes.empty()) {
                dispatch_writes(pending_writes);
            }
            Status rs = block_store_.read_block(store_key, payload, tc, comp);
            lock.lock();
            if (!rs.is_ok()) {
                return rs;
            }

            it = blocks_.find(key);
            if (it == blocks_.end()) {
                return Status::error(StatusCode::InternalError, "Block removed during SSD read");
            }
            const size_t full_elems = static_cast<size_t>(config_.block_size_tokens) * tokens_stride_;
            it->second.k_f32.assign(full_elems, 0.0f);
            it->second.v_f32.assign(full_elems, 0.0f);
            if (tc > 0 && !payload.empty()) {
                const size_t half = payload.size() / 2;
                Status dk = decode_kv_tensor(payload.data(), static_cast<u32>(half), tc,
                                             num_kv_heads_, head_dim_, static_cast<int>(comp),
                                             it->second.k_f32.data());
                if (!dk.is_ok()) {
                    return dk;
                }
                Status dv = decode_kv_tensor(payload.data() + half, static_cast<u32>(payload.size() - half), tc,
                                             num_kv_heads_, head_dim_, static_cast<int>(comp),
                                             it->second.v_f32.data());
                if (!dv.is_ok()) {
                    return dv;
                }
            }
            it->second.token_count = tc;
            it->second.tier = Tier::Ram;
            it->second.compressed_in_ram = false;
            it->second.ram_bytes = f32_block_bytes_;
            resident_ram_bytes_ += f32_block_bytes_;
        } else if (it->second.compressed_in_ram) {
            const u64 extra = (f32_block_bytes_ > it->second.ram_bytes)
                                  ? (f32_block_bytes_ - it->second.ram_bytes)
                                  : 0ULL;
            if (extra > 0) {
                Status bs = ensure_ram_budget_locked(lock, extra, &key, pending_writes);
                if (!bs.is_ok()) {
                    return bs;
                }
            }
            Status ms = materialize_f32_locked(it->second);
            if (!ms.is_ok()) {
                return ms;
            }
        }
    }

    ResidentBlock& blk = it->second;
    blk.is_active = true;
    blk.dirty = true;
    blk.last_access_tick = ++tick_counter_;
    ++blk.access_count;
    ++blk.generation;

    const size_t elem_offset = static_cast<size_t>(offset) * tokens_stride_;
    std::memcpy(blk.k_f32.data() + elem_offset, k, static_cast<size_t>(tokens_stride_) * sizeof(f32));
    std::memcpy(blk.v_f32.data() + elem_offset, v, static_cast<size_t>(tokens_stride_) * sizeof(f32));

    if (offset + 1U > blk.token_count) {
        blk.token_count = offset + 1U;
    }
    if (pos + 1U > seq_len_) {
        seq_len_ = pos + 1U;
    }

    active_block_per_layer_[layer_id] = block_idx;
    has_active_block_per_layer_[layer_id] = true;

    if (scratch_[layer_id].valid && scratch_[layer_id].block_idx == block_idx) {
        scratch_[layer_id].valid = false;
    }

    if (config_.vram_budget_bytes > 0) {
        stage_block_to_vram_locked(blk);
    }

    // Seal immediately when block reaches full capacity
    if (blk.token_count == config_.block_size_tokens) {
        Status ss = seal_block_locked(blk, pending_writes);
        if (!ss.is_ok()) {
            return ss;
        }
        has_active_block_per_layer_[layer_id] = false;
    }

    if (!pending_writes.empty()) {
        lock.unlock();
        dispatch_writes(pending_writes);
    }

    return Status::ok();
}

Status KvHierarchy::append_batch(u32 layer_id,
                                 u32 start_pos,
                                 u32 count,
                                 const f32* k_batch,
                                 const f32* v_batch) {
    if (!initialized_.load(std::memory_order_acquire)) {
        return Status::error(StatusCode::InvalidArgument, "KvHierarchy is not initialized");
    }
    if (count == 0) {
        return Status::ok();
    }
    if (layer_id >= num_kv_layers_ || k_batch == nullptr || v_batch == nullptr) {
        return Status::error(StatusCode::InvalidArgument, "Invalid layer_id or null KV batch pointer");
    }
    if (static_cast<u64>(start_pos) + static_cast<u64>(count) >
        static_cast<u64>((std::numeric_limits<u32>::max)())) {
        return Status::error(StatusCode::BoundsError, "KvHierarchy::append_batch position overflow");
    }

    std::vector<PendingWrite> pending_writes;
    std::unique_lock<std::mutex> lock(mutex_);

    auto finish_with_status = [&](Status st) -> Status {
        if (!pending_writes.empty()) {
            lock.unlock();
            dispatch_writes(pending_writes);
        }
        return st;
    };

    u32 remaining = count;
    u32 cur_pos = start_pos;
    u32 batch_offset = 0;

    while (remaining > 0) {
        const u32 block_idx = cur_pos / config_.block_size_tokens;
        const u32 offset = cur_pos % config_.block_size_tokens;
        const u32 chunk = (std::min)(remaining, config_.block_size_tokens - offset);
        const BlockKey key{layer_id, block_idx};

        // Seal previous active block on this layer if moving to a different block
        if (has_active_block_per_layer_[layer_id] && active_block_per_layer_[layer_id] != block_idx) {
            const BlockKey prev_key{layer_id, active_block_per_layer_[layer_id]};
            auto prev_it = blocks_.find(prev_key);
            if (prev_it != blocks_.end()) {
                Status ss = seal_block_locked(prev_it->second, pending_writes);
                if (!ss.is_ok()) {
                    return finish_with_status(ss);
                }
            }
            has_active_block_per_layer_[layer_id] = false;
        }

        auto it = blocks_.find(key);
        if (it == blocks_.end()) {
            Status bs = ensure_ram_budget_locked(lock, f32_block_bytes_, nullptr, pending_writes);
            if (!bs.is_ok()) {
                return finish_with_status(bs);
            }

            const size_t full_elems = static_cast<size_t>(config_.block_size_tokens) * tokens_stride_;
            ResidentBlock blk{};
            blk.key = key;
            blk.tier = Tier::Ram;
            blk.is_active = true;
            blk.dirty = true;
            blk.ram_bytes = f32_block_bytes_;
            blk.logical_bytes = max_payload_bytes_;
            blk.last_access_tick = ++tick_counter_;
            blk.access_count = 1;
            blk.k_f32.assign(full_elems, 0.0f);
            blk.v_f32.assign(full_elems, 0.0f);

            resident_ram_bytes_ += f32_block_bytes_;
            allocated_bytes_ += max_payload_bytes_;
            it = blocks_.emplace(key, std::move(blk)).first;
        } else {
            if (it->second.in_flight_write || it->second.in_flight_prefetch) {
                if (!pending_writes.empty()) {
                    lock.unlock();
                    dispatch_writes(pending_writes);
                    lock.lock();
                }
                async_cv_.wait(lock, [this, key]() {
                    auto fit = blocks_.find(key);
                    return fit == blocks_.end() ||
                           (!fit->second.in_flight_write && !fit->second.in_flight_prefetch);
                });
                it = blocks_.find(key);
                if (it == blocks_.end()) {
                    return finish_with_status(
                        Status::error(StatusCode::InternalError, "Block disappeared during wait"));
                }
            }

            if (it->second.tier == Tier::Ssd) {
                Status bs = ensure_ram_budget_locked(lock, f32_block_bytes_, &key, pending_writes);
                if (!bs.is_ok()) {
                    return finish_with_status(bs);
                }
                const KvBlockKey store_key{layer_id, sequence_id_, block_idx};
                std::vector<u8> payload;
                u32 tc = 0;
                KvCompression comp = config_.compression;

                lock.unlock();
                if (!pending_writes.empty()) {
                    dispatch_writes(pending_writes);
                }
                Status rs = block_store_.read_block(store_key, payload, tc, comp);
                lock.lock();
                if (!rs.is_ok()) {
                    return finish_with_status(rs);
                }

                it = blocks_.find(key);
                if (it == blocks_.end()) {
                    return finish_with_status(
                        Status::error(StatusCode::InternalError, "Block removed during SSD read"));
                }
                const size_t full_elems = static_cast<size_t>(config_.block_size_tokens) * tokens_stride_;
                it->second.k_f32.assign(full_elems, 0.0f);
                it->second.v_f32.assign(full_elems, 0.0f);
                if (tc > 0 && !payload.empty()) {
                    const size_t half = payload.size() / 2;
                    Status dk = decode_kv_tensor(payload.data(), static_cast<u32>(half), tc,
                                                 num_kv_heads_, head_dim_, static_cast<int>(comp),
                                                 it->second.k_f32.data());
                    if (!dk.is_ok()) {
                        return finish_with_status(dk);
                    }
                    Status dv = decode_kv_tensor(payload.data() + half, static_cast<u32>(payload.size() - half), tc,
                                                 num_kv_heads_, head_dim_, static_cast<int>(comp),
                                                 it->second.v_f32.data());
                    if (!dv.is_ok()) {
                        return finish_with_status(dv);
                    }
                }
                it->second.token_count = tc;
                it->second.tier = Tier::Ram;
                it->second.compressed_in_ram = false;
                it->second.ram_bytes = f32_block_bytes_;
                resident_ram_bytes_ += f32_block_bytes_;
            } else if (it->second.compressed_in_ram) {
                const u64 extra = (f32_block_bytes_ > it->second.ram_bytes)
                                      ? (f32_block_bytes_ - it->second.ram_bytes)
                                      : 0ULL;
                if (extra > 0) {
                    Status bs = ensure_ram_budget_locked(lock, extra, &key, pending_writes);
                    if (!bs.is_ok()) {
                        return finish_with_status(bs);
                    }
                }
                Status ms = materialize_f32_locked(it->second);
                if (!ms.is_ok()) {
                    return finish_with_status(ms);
                }
            }
        }

        ResidentBlock& blk = it->second;
        blk.is_active = true;
        blk.dirty = true;
        blk.last_access_tick = ++tick_counter_;
        ++blk.access_count;
        ++blk.generation;

        const size_t elem_offset = static_cast<size_t>(offset) * tokens_stride_;
        const size_t src_elem_offset = static_cast<size_t>(batch_offset) * tokens_stride_;
        const size_t copy_bytes = static_cast<size_t>(chunk) * tokens_stride_ * sizeof(f32);
        std::memcpy(blk.k_f32.data() + elem_offset, k_batch + src_elem_offset, copy_bytes);
        std::memcpy(blk.v_f32.data() + elem_offset, v_batch + src_elem_offset, copy_bytes);

        if (offset + chunk > blk.token_count) {
            blk.token_count = offset + chunk;
        }
        if (cur_pos + chunk > seq_len_) {
            seq_len_ = cur_pos + chunk;
        }

        active_block_per_layer_[layer_id] = block_idx;
        has_active_block_per_layer_[layer_id] = true;

        if (scratch_[layer_id].valid && scratch_[layer_id].block_idx == block_idx) {
            scratch_[layer_id].valid = false;
        }

        if (config_.vram_budget_bytes > 0) {
            stage_block_to_vram_locked(blk);
        }

        // Seal immediately when block reaches full capacity
        if (blk.token_count == config_.block_size_tokens) {
            Status ss = seal_block_locked(blk, pending_writes);
            if (!ss.is_ok()) {
                return finish_with_status(ss);
            }
            has_active_block_per_layer_[layer_id] = false;
        }

        cur_pos += chunk;
        batch_offset += chunk;
        remaining -= chunk;
    }

    return finish_with_status(Status::ok());
}

Status KvHierarchy::get_block_view(u32 layer_id,
                                   u32 block_idx,
                                   const f32*& out_k,
                                   const f32*& out_v,
                                   u32& out_token_count,
                                   bool pin) {
    out_k = nullptr;
    out_v = nullptr;
    out_token_count = 0;

    if (!initialized_.load(std::memory_order_acquire)) {
        return Status::error(StatusCode::InvalidArgument, "KvHierarchy is not initialized");
    }
    if (layer_id >= num_kv_layers_) {
        return Status::error(StatusCode::InvalidArgument, "Invalid layer_id");
    }

    const BlockKey key{layer_id, block_idx};
    std::vector<PendingWrite> pending_writes;
    std::unique_lock<std::mutex> lock(mutex_);

    auto it = blocks_.find(key);
    if (it == blocks_.end()) {
        return Status::error(StatusCode::BoundsError, "KV block not found");
    }

    if (it->second.in_flight_prefetch) {
        async_cv_.wait(lock, [this, key]() {
            auto fit = blocks_.find(key);
            return fit == blocks_.end() || !fit->second.in_flight_prefetch;
        });
        it = blocks_.find(key);
        if (it == blocks_.end()) {
            return Status::error(StatusCode::BoundsError, "KV block not found after prefetch");
        }
    }

    ResidentBlock& blk = it->second;
    blk.last_access_tick = ++tick_counter_;
    ++blk.access_count;
    if (blk.prefetched_unused) {
        ++prefetch_hits_;
        blk.prefetched_unused = false;
    }

    if (blk.vram_bytes > 0) {
        ++vram_hits_;
    }

    if (blk.tier == Tier::Ram) {
        ++hits_;
        if (!blk.compressed_in_ram && !blk.k_f32.empty()) {
            if (pin) {
                ++blk.pin_count;
            }
            out_k = blk.k_f32.data();
            out_v = blk.v_f32.data();
            out_token_count = blk.token_count;
            return Status::ok();
        }
        Status ds = decode_block_to_scratch_locked(layer_id, blk);
        if (!ds.is_ok()) {
            return ds;
        }
        out_k = scratch_[layer_id].k.data();
        out_v = scratch_[layer_id].v.data();
        out_token_count = blk.token_count;
        return Status::ok();
    }

    // SSD miss: load from KvBlockStore
    ++misses_;
    if (!block_store_initialized_) {
        return Status::error(StatusCode::InternalError, "Block on SSD but KvBlockStore not initialized");
    }

    const KvBlockKey store_key{layer_id, sequence_id_, block_idx};
    std::vector<u8> payload;
    u32 tc = 0;
    KvCompression comp = config_.compression;

    lock.unlock();
    const auto io_start = std::chrono::steady_clock::now();
    Status rs = block_store_.read_block(store_key, payload, tc, comp);
    ssd_read_us_.fetch_add(elapsed_us(io_start), std::memory_order_relaxed);
    lock.lock();
    if (!rs.is_ok()) {
        return rs;
    }

    it = blocks_.find(key);
    if (it == blocks_.end()) {
        return Status::error(StatusCode::BoundsError, "KV block removed during SSD read");
    }

    const bool store_compressed_in_ram = (config_.compression != KvCompression::NoneF32);
    const u64 needed_ram = store_compressed_in_ram ? static_cast<u64>(payload.size()) : f32_block_bytes_;

    Status bs = ensure_ram_budget_locked(lock, needed_ram, &key, pending_writes);
    if (!bs.is_ok()) {
        // Fallback: if budget cannot be satisfied (e.g. tight SsdBacked), decode directly to scratch
        if (!pending_writes.empty()) {
            lock.unlock();
            dispatch_writes(pending_writes);
            lock.lock();
        }
    }

    it = blocks_.find(key);
    if (it == blocks_.end()) {
        return Status::error(StatusCode::BoundsError, "KV block removed during budget check");
    }
    ResidentBlock& reloaded = it->second;
    reloaded.token_count = tc;
    reloaded.dirty = false;
    reloaded.on_ssd = true;
    ++reloaded.generation;

    const size_t half = payload.size() / 2;
    if (store_compressed_in_ram && resident_ram_bytes_ + needed_ram <=
        (config_.ram_budget_bytes > 0 ? config_.ram_budget_bytes : (std::numeric_limits<u64>::max)())) {
        reloaded.k_comp.assign(payload.begin(), payload.begin() + static_cast<std::ptrdiff_t>(half));
        reloaded.v_comp.assign(payload.begin() + static_cast<std::ptrdiff_t>(half), payload.end());
        reloaded.compressed_in_ram = true;
        reloaded.tier = Tier::Ram;
        reloaded.ram_bytes = needed_ram;
        resident_ram_bytes_ += needed_ram;

        Status ds = decode_block_to_scratch_locked(layer_id, reloaded);
        if (!ds.is_ok()) {
            return ds;
        }
        out_k = scratch_[layer_id].k.data();
        out_v = scratch_[layer_id].v.data();
        out_token_count = reloaded.token_count;
    } else if (!store_compressed_in_ram && resident_ram_bytes_ + f32_block_bytes_ <=
               (config_.ram_budget_bytes > 0 ? config_.ram_budget_bytes : (std::numeric_limits<u64>::max)())) {
        const size_t full_elems = static_cast<size_t>(config_.block_size_tokens) * tokens_stride_;
        reloaded.k_f32.assign(full_elems, 0.0f);
        reloaded.v_f32.assign(full_elems, 0.0f);
        if (tc > 0 && !payload.empty()) {
            const auto start = std::chrono::steady_clock::now();
            Status dk = decode_kv_tensor(payload.data(), static_cast<u32>(half), tc,
                                         num_kv_heads_, head_dim_, static_cast<int>(comp),
                                         reloaded.k_f32.data());
            if (!dk.is_ok()) {
                return dk;
            }
            Status dv = decode_kv_tensor(payload.data() + half, static_cast<u32>(payload.size() - half), tc,
                                         num_kv_heads_, head_dim_, static_cast<int>(comp),
                                         reloaded.v_f32.data());
            if (!dv.is_ok()) {
                return dv;
            }
            decode_us_ += elapsed_us(start);
        }
        reloaded.compressed_in_ram = false;
        reloaded.tier = Tier::Ram;
        reloaded.ram_bytes = f32_block_bytes_;
        resident_ram_bytes_ += f32_block_bytes_;
        if (pin) {
            ++reloaded.pin_count;
        }
        out_k = reloaded.k_f32.data();
        out_v = reloaded.v_f32.data();
        out_token_count = reloaded.token_count;
    } else {
        // Decode directly into per-layer scratch without occupying RAM pool
        LayerScratch& sc = scratch_[layer_id];
        const size_t full_elems = static_cast<size_t>(config_.block_size_tokens) * tokens_stride_;
        if (sc.k.size() != full_elems) {
            sc.k.resize(full_elems);
        }
        if (sc.v.size() != full_elems) {
            sc.v.resize(full_elems);
        }
        if (tc > 0 && !payload.empty()) {
            const auto start = std::chrono::steady_clock::now();
            Status dk = decode_kv_tensor(payload.data(), static_cast<u32>(half), tc,
                                         num_kv_heads_, head_dim_, static_cast<int>(comp),
                                         sc.k.data());
            if (!dk.is_ok()) {
                sc.valid = false;
                return dk;
            }
            Status dv = decode_kv_tensor(payload.data() + half, static_cast<u32>(payload.size() - half), tc,
                                         num_kv_heads_, head_dim_, static_cast<int>(comp),
                                         sc.v.data());
            if (!dv.is_ok()) {
                sc.valid = false;
                return dv;
            }
            decode_us_ += elapsed_us(start);
        }
        sc.valid = true;
        sc.block_idx = block_idx;
        sc.token_count = tc;
        sc.generation = reloaded.generation;
        out_k = sc.k.data();
        out_v = sc.v.data();
        out_token_count = tc;
    }

    if (!pending_writes.empty()) {
        lock.unlock();
        dispatch_writes(pending_writes);
    }

    return Status::ok();
}

Status KvHierarchy::get_token_kv(u32 layer_id, u32 pos, f32* out_k, f32* out_v) {
    if (out_k == nullptr || out_v == nullptr) {
        return Status::error(StatusCode::InvalidArgument, "Null output buffer in get_token_kv");
    }

    const u32 block_idx = pos / config_.block_size_tokens;
    const u32 offset = pos % config_.block_size_tokens;

    const f32* k_view = nullptr;
    const f32* v_view = nullptr;
    u32 token_count = 0;

    // Campaign 033: Pin block while copying so concurrent IOCP prefetch callbacks
    // cannot evict/free k_f32/v_f32 during memcpy.
    Status s = get_block_view(layer_id, block_idx, k_view, v_view, token_count, /*pin=*/true);
    if (!s.is_ok()) {
        return s;
    }
    struct PinGuard {
        KvHierarchy* self;
        u32 layer;
        u32 block;
        ~PinGuard() { self->unpin_block(layer, block); }
    } guard{this, layer_id, block_idx};
    if (offset >= token_count || k_view == nullptr || v_view == nullptr) {
        return Status::error(StatusCode::BoundsError, "Token offset out of bounds in KV block");
    }

    const size_t elem_offset = static_cast<size_t>(offset) * tokens_stride_;
    const size_t copy_bytes = static_cast<size_t>(tokens_stride_) * sizeof(f32);
    std::memcpy(out_k, k_view + elem_offset, copy_bytes);
    std::memcpy(out_v, v_view + elem_offset, copy_bytes);
    return Status::ok();
}

void KvHierarchy::unpin_block(u32 layer_id, u32 block_idx) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = blocks_.find(BlockKey{layer_id, block_idx});
    if (it != blocks_.end() && it->second.pin_count > 0) {
        --it->second.pin_count;
    }
}

Status KvHierarchy::prefetch_blocks(u32 layer_id, const std::vector<u32>& block_indices) {
    if (!initialized_.load(std::memory_order_acquire)) {
        return Status::error(StatusCode::InvalidArgument, "KvHierarchy is not initialized");
    }
    if (!config_.prefetch_enabled || !block_store_initialized_ || config_.prefetch_budget_blocks == 0) {
        return Status::ok();
    }
    if (layer_id >= num_kv_layers_) {
        return Status::error(StatusCode::InvalidArgument, "Invalid layer_id in prefetch_blocks");
    }

    std::vector<BlockKey> to_prefetch;
    std::vector<PendingWrite> prep_writes;
    {
        std::unique_lock<std::mutex> lock(mutex_);
        u32 remaining = (pending_prefetches_ < config_.prefetch_budget_blocks)
                            ? static_cast<u32>(config_.prefetch_budget_blocks - pending_prefetches_)
                            : 0U;
        for (u32 bidx : block_indices) {
            if (remaining == 0) {
                break;
            }
            const BlockKey key{layer_id, bidx};
            auto it = blocks_.find(key);
            if (it == blocks_.end()) {
                continue;
            }
            ResidentBlock& blk = it->second;
            if (blk.tier == Tier::Ssd && blk.on_ssd && !blk.in_flight_prefetch && !blk.in_flight_write) {
                const u64 est_bytes = (config_.compression != KvCompression::NoneF32)
                                          ? (static_cast<u64>(kv_compressed_bytes(
                                                 blk.token_count > 0 ? blk.token_count : config_.block_size_tokens,
                                                 num_kv_heads_, head_dim_, static_cast<int>(config_.compression))) * 2ULL)
                                          : f32_block_bytes_;
                const u64 needed_total = est_bytes * (static_cast<u64>(pending_prefetches_) + 1ULL);
                if (config_.ram_budget_bytes > 0 &&
                    resident_ram_bytes_ + needed_total > config_.ram_budget_bytes) {
                    ensure_ram_budget_locked(lock, needed_total, &key, prep_writes);
                }
                auto it2 = blocks_.find(key);
                if (it2 == blocks_.end() || it2->second.tier != Tier::Ssd ||
                    !it2->second.on_ssd || it2->second.in_flight_prefetch || it2->second.in_flight_write) {
                    continue;
                }
                it2->second.in_flight_prefetch = true;
                ++pending_prefetches_;
                ++prefetch_issued_;
                to_prefetch.push_back(key);
                --remaining;
            }
        }
    }
    if (!prep_writes.empty()) {
        dispatch_writes(prep_writes);
        block_store_.drain();
    }

    for (const BlockKey& key : to_prefetch) {
        const KvBlockKey store_key{key.layer_id, sequence_id_, key.block_idx};
        const auto io_start = std::chrono::steady_clock::now();
        Status rs = block_store_.read_block_async(
            store_key,
            [this, key, io_start](Status st, std::vector<u8> payload, u32 tc, KvCompression comp) {
                ssd_read_us_.fetch_add(elapsed_us(io_start), std::memory_order_relaxed);
                std::vector<PendingWrite> writes;
                std::unique_lock<std::mutex> lock(mutex_);
                auto it = blocks_.find(key);
                if (it != blocks_.end()) {
                    ResidentBlock& blk = it->second;
                    blk.in_flight_prefetch = false;

                    if (st.is_ok() && !shutting_down_.load(std::memory_order_acquire) &&
                        blk.tier == Tier::Ssd) {
                        const bool store_comp = (config_.compression != KvCompression::NoneF32);
                        const u64 needed = store_comp ? static_cast<u64>(payload.size()) : f32_block_bytes_;

                        // Evict only clean, SSD-backed RAM blocks inside IOCP callback (never block IOCP thread on writes)
                        while (config_.ram_budget_bytes > 0 &&
                               resident_ram_bytes_ + needed > config_.ram_budget_bytes) {
                            auto vic_it = blocks_.end();
                            u64 best_score = (std::numeric_limits<u64>::max)();
                            for (auto bit = blocks_.begin(); bit != blocks_.end(); ++bit) {
                                const ResidentBlock& b = bit->second;
                                if (b.key == key || b.tier != Tier::Ram || b.is_active ||
                                    b.in_flight_write || b.in_flight_prefetch || b.pin_count > 0 ||
                                    b.ram_bytes == 0 || b.dirty || !b.on_ssd) {
                                    continue;
                                }
                                const u64 sc = b.last_access_tick + b.access_count * 16ULL;
                                if (sc < best_score) {
                                    best_score = sc;
                                    vic_it = bit;
                                }
                            }
                            if (vic_it == blocks_.end()) {
                                break;
                            }
                            if (vic_it->second.prefetched_unused) {
                                ++prefetch_wasted_;
                                vic_it->second.prefetched_unused = false;
                            }
                            release_ram_buffers_locked(vic_it->second);
                            vic_it->second.tier = Tier::Ssd;
                            ++evictions_;
                        }

                        ResidentBlock& target = it->second;
                        // Only admit into RAM if budget allows
                        if (config_.ram_budget_bytes == 0 ||
                            resident_ram_bytes_ + needed <= config_.ram_budget_bytes) {
                            const size_t half = payload.size() / 2;
                            if (store_comp) {
                                target.k_comp.assign(payload.begin(),
                                                     payload.begin() + static_cast<std::ptrdiff_t>(half));
                                target.v_comp.assign(payload.begin() + static_cast<std::ptrdiff_t>(half),
                                                     payload.end());
                                target.compressed_in_ram = true;
                                target.ram_bytes = needed;
                                resident_ram_bytes_ += needed;
                            } else {
                                const size_t full_elems =
                                    static_cast<size_t>(config_.block_size_tokens) * tokens_stride_;
                                target.k_f32.assign(full_elems, 0.0f);
                                target.v_f32.assign(full_elems, 0.0f);
                                if (tc > 0 && !payload.empty()) {
                                    decode_kv_tensor(payload.data(), static_cast<u32>(half), tc,
                                                     num_kv_heads_, head_dim_, static_cast<int>(comp),
                                                     target.k_f32.data());
                                    decode_kv_tensor(payload.data() + half,
                                                     static_cast<u32>(payload.size() - half), tc,
                                                     num_kv_heads_, head_dim_, static_cast<int>(comp),
                                                     target.v_f32.data());
                                }
                                target.compressed_in_ram = false;
                                target.ram_bytes = f32_block_bytes_;
                                resident_ram_bytes_ += f32_block_bytes_;
                            }
                            target.tier = Tier::Ram;
                            target.token_count = tc;
                            target.dirty = false;
                            target.on_ssd = true;
                            target.prefetched_unused = true;
                            target.last_access_tick = ++tick_counter_;
                            ++target.generation;
                        } else {
                            ++prefetch_wasted_;
                        }
                    }
                }
                if (pending_prefetches_ > 0) {
                    --pending_prefetches_;
                }
                async_cv_.notify_all();
            });

        if (!rs.is_ok()) {
            std::lock_guard<std::mutex> lock(mutex_);
            auto it = blocks_.find(key);
            if (it != blocks_.end()) {
                it->second.in_flight_prefetch = false;
            }
            if (pending_prefetches_ > 0) {
                --pending_prefetches_;
            }
            async_cv_.notify_all();
        }
    }

    return Status::ok();
}

Status KvHierarchy::truncate(u32 new_seq_len) {
    if (!initialized_.load(std::memory_order_acquire)) {
        return Status::error(StatusCode::InvalidArgument, "KvHierarchy is not initialized");
    }

    {
        std::unique_lock<std::mutex> lock(mutex_);
        wait_async_ops_locked(lock);
    }

    if (block_store_initialized_) {
        block_store_.drain();
    }

    const u32 min_drop_block_idx =
        (new_seq_len == 0) ? 0U : ((new_seq_len + config_.block_size_tokens - 1U) / config_.block_size_tokens);

    {
        std::lock_guard<std::mutex> lock(mutex_);

        for (auto it = blocks_.begin(); it != blocks_.end();) {
            if (it->first.block_idx >= min_drop_block_idx) {
                if (allocated_bytes_ >= it->second.logical_bytes) {
                    allocated_bytes_ -= it->second.logical_bytes;
                } else {
                    allocated_bytes_ = 0;
                }
                release_vram_buffers_locked(it->second);
                release_ram_buffers_locked(it->second);
                it = blocks_.erase(it);
            } else {
                ++it;
            }
        }

        if (new_seq_len > 0) {
            const u32 tail_block_idx = (new_seq_len - 1U) / config_.block_size_tokens;
            const u32 tail_tokens = new_seq_len - tail_block_idx * config_.block_size_tokens;
            for (u32 layer = 0; layer < num_kv_layers_; ++layer) {
                const BlockKey tail_key{layer, tail_block_idx};
                auto it = blocks_.find(tail_key);
                if (it != blocks_.end()) {
                    ResidentBlock& blk = it->second;
                    if (blk.token_count > tail_tokens) {
                        if (blk.tier == Tier::Ssd && block_store_initialized_) {
                            const KvBlockKey store_key{layer, sequence_id_, tail_block_idx};
                            std::vector<u8> payload;
                            u32 tc = 0;
                            KvCompression comp = config_.compression;
                            if (block_store_.read_block(store_key, payload, tc, comp).is_ok()) {
                                const size_t full_elems =
                                    static_cast<size_t>(config_.block_size_tokens) * tokens_stride_;
                                blk.k_f32.assign(full_elems, 0.0f);
                                blk.v_f32.assign(full_elems, 0.0f);
                                const u32 decode_tc = (std::min)(tc, tail_tokens);
                                if (decode_tc > 0 && !payload.empty()) {
                                    const size_t half = payload.size() / 2;
                                    decode_kv_tensor(payload.data(), static_cast<u32>(half), tc,
                                                     num_kv_heads_, head_dim_, static_cast<int>(comp),
                                                     blk.k_f32.data());
                                    decode_kv_tensor(payload.data() + half,
                                                     static_cast<u32>(payload.size() - half), tc,
                                                     num_kv_heads_, head_dim_, static_cast<int>(comp),
                                                     blk.v_f32.data());
                                }
                                blk.tier = Tier::Ram;
                                blk.compressed_in_ram = false;
                                blk.ram_bytes = f32_block_bytes_;
                                resident_ram_bytes_ += f32_block_bytes_;
                            }
                        } else if (blk.tier == Tier::Ram && blk.compressed_in_ram) {
                            materialize_f32_locked(blk);
                        }
                        blk.token_count = tail_tokens;
                        blk.dirty = true;
                        blk.is_active = true;
                        ++blk.generation;
                    }
                }
                if (has_active_block_per_layer_[layer] &&
                    active_block_per_layer_[layer] >= min_drop_block_idx) {
                    has_active_block_per_layer_[layer] = false;
                }
                if (scratch_[layer].valid && scratch_[layer].block_idx >= tail_block_idx) {
                    scratch_[layer].valid = false;
                }
            }
        } else {
            std::fill(has_active_block_per_layer_.begin(), has_active_block_per_layer_.end(), false);
            for (auto& sc : scratch_) {
                sc.valid = false;
            }
        }

        seq_len_ = new_seq_len;
    }

    if (block_store_initialized_) {
        block_store_.erase_from(sequence_id_, min_drop_block_idx);
    }

    return Status::ok();
}

Status KvHierarchy::drain() {
    {
        std::unique_lock<std::mutex> lock(mutex_);
        wait_async_ops_locked(lock);
    }
    if (block_store_initialized_) {
        return block_store_.drain();
    }
    return Status::ok();
}

KvCacheTelemetry KvHierarchy::telemetry() const {
    KvCacheTelemetry t{};
    std::lock_guard<std::mutex> lock(mutex_);

    t.allocated_bytes = allocated_bytes_;
    t.resident_ram_bytes = resident_ram_bytes_;
    t.resident_vram_bytes = resident_vram_bytes_;
    t.active_blocks = static_cast<u64>(blocks_.size());
    t.hits = hits_;
    t.misses = misses_;
    t.evictions = evictions_;
    t.ssd_queue_depth = pending_writes_ + pending_prefetches_;
    t.prefetch_issued = prefetch_issued_;
    t.prefetch_hits = prefetch_hits_;
    t.prefetch_wasted = prefetch_wasted_;
    t.encode_us = encode_us_;
    t.decode_us = decode_us_;
    t.ssd_read_us = ssd_read_us_.load(std::memory_order_relaxed);
    t.ssd_write_us = ssd_write_us_.load(std::memory_order_relaxed);

    u64 dirty = 0;
    for (const auto& kv : blocks_) {
        if (kv.second.dirty) {
            ++dirty;
        }
    }
    t.dirty_blocks = dirty;

    if (block_store_initialized_) {
        t.resident_ssd_bytes = block_store_.resident_ssd_bytes();
        t.ssd_reads = block_store_.ssd_reads();
        t.ssd_writes = block_store_.ssd_writes();
        t.ssd_read_bytes = block_store_.ssd_read_bytes();
        t.ssd_write_bytes = block_store_.ssd_write_bytes();
        t.checksum_errors = block_store_.checksum_errors();
        t.model_mismatches = block_store_.model_mismatches();
        t.evictions += block_store_.evictions();
    }

    return t;
}

KvCacheMode KvHierarchy::effective_mode() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return effective_mode_;
}

u32 KvHierarchy::seq_len() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return seq_len_;
}

}  // namespace wininfer::kv
