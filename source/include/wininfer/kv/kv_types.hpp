#pragma once
// Owner: Agent A & Agent B (WinInfer Campaign 008)
// KV Cache Types, Memory Config, Memory Estimation & Telemetry

#include "wininfer/core/types.hpp"

#include <algorithm>
#include <string>

namespace wininfer::kv {

enum class KvCacheMode : u8 {
    RamOnly = 0,
    SsdBacked = 1,
    Hybrid = 2,
    Auto = 3
};

enum class KvCompression : u8 {
    NoneF32 = 0,
    Fp16 = 1,
    Int8 = 2
};

struct KvMemoryConfig {
    KvCacheMode mode = KvCacheMode::RamOnly;
    KvCompression compression = KvCompression::NoneF32;
    u64 ram_budget_bytes = 512ULL * 1024 * 1024;
    u64 vram_budget_bytes = 0;
    u64 ssd_budget_bytes = 4ULL * 1024 * 1024 * 1024;
    u32 block_size_tokens = 64;
    bool prefetch_enabled = true;
    u32 prefetch_budget_blocks = 8;
    bool stats_enabled = false;
    bool unbuffered_direct = false;
    bool adaptive_pressure_enabled = false;
    u64 safety_reserve_bytes = 2ULL * 1024 * 1024 * 1024;
    u64 hysteresis_bytes = 512ULL * 1024 * 1024;
    std::string cache_dir = "D:\\WinInfer\\cache\\kv";
};

struct KvMemoryEstimate {
    u32 num_kv_layers = 10;
    u32 num_kv_heads = 2;
    u32 head_dim = 256;
    u32 indexer_kv_heads = 1;
    u32 indexer_head_dim = 128;
    u64 bytes_per_token_per_layer_f32 = 4608;
    u64 bytes_per_token_all_layers_f32 = 46080;
    u64 kv_bytes_per_token_compressed = 4096;  // K+V only, per layer
    u64 indexer_bytes_per_token_per_layer = 512;
    u64 total_kv_bytes_for_seq = 0;
    u64 total_indexer_bytes_for_seq = 0;
    u64 metadata_overhead_bytes = 0;
    u64 recommended_ram_bytes = 0;
    u64 recommended_ssd_bytes = 0;
};

inline u64 compression_element_bytes(KvCompression comp) noexcept {
    switch (comp) {
        case KvCompression::NoneF32:
            return 4;
        case KvCompression::Fp16:
            return 2;
        case KvCompression::Int8:
            return 1;
    }
    return 4;
}

inline KvMemoryEstimate estimate_kv_memory(
    u32 seq_len,
    u32 num_kv_layers,
    u32 num_kv_heads,
    u32 head_dim,
    u32 indexer_kv_heads,
    u32 indexer_head_dim,
    KvCompression comp,
    u32 block_size_tokens = 64) noexcept {
    KvMemoryEstimate est{};
    est.num_kv_layers = num_kv_layers;
    est.num_kv_heads = num_kv_heads;
    est.head_dim = head_dim;
    est.indexer_kv_heads = indexer_kv_heads;
    est.indexer_head_dim = indexer_head_dim;

    const u64 kv_f32_per_layer =
        2ULL * static_cast<u64>(num_kv_heads) * static_cast<u64>(head_dim) * sizeof(f32);
    const u64 indexer_per_layer =
        static_cast<u64>(indexer_kv_heads) * static_cast<u64>(indexer_head_dim) * sizeof(f32);

    est.bytes_per_token_per_layer_f32 = kv_f32_per_layer + indexer_per_layer;
    est.bytes_per_token_all_layers_f32 =
        est.bytes_per_token_per_layer_f32 * static_cast<u64>(num_kv_layers);

    const u64 elem_bytes = compression_element_bytes(comp);
    est.kv_bytes_per_token_compressed =
        2ULL * static_cast<u64>(num_kv_heads) * static_cast<u64>(head_dim) * elem_bytes;
    est.indexer_bytes_per_token_per_layer = indexer_per_layer;

    est.total_kv_bytes_for_seq =
        static_cast<u64>(seq_len) * static_cast<u64>(num_kv_layers) * est.kv_bytes_per_token_compressed;
    est.total_indexer_bytes_for_seq =
        static_cast<u64>(seq_len) * static_cast<u64>(num_kv_layers) * est.indexer_bytes_per_token_per_layer;

    if (seq_len > 0 && block_size_tokens > 0 && num_kv_layers > 0) {
        const u64 blocks_per_layer =
            (static_cast<u64>(seq_len) + static_cast<u64>(block_size_tokens) - 1ULL) /
            static_cast<u64>(block_size_tokens);
        const u64 total_blocks = blocks_per_layer * static_cast<u64>(num_kv_layers);
        // 128-byte disk header + 64-byte in-memory index entry per block
        est.metadata_overhead_bytes = total_blocks * 192ULL;
    }

    const u64 total_bytes =
        est.total_kv_bytes_for_seq + est.total_indexer_bytes_for_seq + est.metadata_overhead_bytes;
    if (total_bytes > 0) {
        constexpr u64 kMaxRecommendedRam = 512ULL * 1024ULL * 1024ULL;
        constexpr u64 kMinWorkingSetRam = 64ULL * 1024ULL * 1024ULL;
        est.recommended_ram_bytes =
            (std::min)(kMaxRecommendedRam, (std::max)(kMinWorkingSetRam, total_bytes));
        // Add 10% headroom for 4 KB slot alignment and eviction slack
        est.recommended_ssd_bytes = total_bytes + (total_bytes / 10ULL);
    }

    return est;
}

struct KvCacheTelemetry {
    u64 allocated_bytes = 0;
    u64 resident_ram_bytes = 0;
    u64 resident_vram_bytes = 0;
    u64 resident_ssd_bytes = 0;
    u64 active_blocks = 0;
    u64 hits = 0;
    u64 misses = 0;
    u64 evictions = 0;
    u64 dirty_blocks = 0;
    u64 ssd_reads = 0;
    u64 ssd_writes = 0;
    u64 ssd_read_bytes = 0;
    u64 ssd_write_bytes = 0;
    u64 ssd_queue_depth = 0;
    u64 ssd_read_us = 0;
    u64 ssd_write_us = 0;
    u64 prefetch_issued = 0;
    u64 prefetch_hits = 0;
    u64 prefetch_wasted = 0;
    u64 encode_us = 0;
    u64 decode_us = 0;
    u64 checksum_errors = 0;
    u64 model_mismatches = 0;
};

}  // namespace wininfer::kv
