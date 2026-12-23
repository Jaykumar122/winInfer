#pragma once

#include "wininfer/core/types.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

namespace wininfer::runtime {

// Campaign 068 Part 2: Exact FP32 Prefix Cache Snapshot Format.
// Stores DeltaNet recurrent + conv states, full-attention KV caches, PLE conv buffer,
// and token history with an FNV-1a 64-bit checksum for corruption/mismatch refusal.
struct PrefixCacheHeader {
    u64 magic = 0x3836305852504957ULL; // "WIPRX068" LE
    u32 version = 1u;
    u32 num_layers = 0u;
    u32 num_dn_layers = 0u;
    u32 num_kv_layers = 0u;
    u32 seq_len = 0u;
    u32 kv_dtype = 0u; // 0 = FP32 exact
    u64 token_count = 0u;
    u64 payload_bytes = 0u;
    u64 payload_fnv64 = 0u;
};

inline u64 fnv1a_64(const void* data, size_t len, u64 seed = 14695981039346656037ULL) noexcept {
    const auto* p = static_cast<const u8*>(data);
    u64 h = seed;
    for (size_t i = 0; i < len; ++i) {
        h ^= static_cast<u64>(p[i]);
        h *= 1099511628211ULL;
    }
    return h;
}

inline bool save_prefix_snapshot(const std::filesystem::path& path,
                                 const PrefixCacheHeader& hdr_in,
                                 const std::vector<u8>& payload) {
    PrefixCacheHeader hdr = hdr_in;
    hdr.magic = 0x3836305852504957ULL;
    hdr.version = 1u;
    hdr.payload_bytes = static_cast<u64>(payload.size());
    hdr.payload_fnv64 = fnv1a_64(payload.data(), payload.size());

    std::FILE* f = std::fopen(path.string().c_str(), "wb");
    if (!f) return false;
    const bool ok_hdr = (std::fwrite(&hdr, 1, sizeof(hdr), f) == sizeof(hdr));
    const bool ok_pay = payload.empty() || (std::fwrite(payload.data(), 1, payload.size(), f) == payload.size());
    std::fclose(f);
    return ok_hdr && ok_pay;
}

inline bool load_prefix_snapshot(const std::filesystem::path& path,
                                 u32 expected_layers,
                                 u32 expected_kv_dtype,
                                 PrefixCacheHeader& hdr_out,
                                 std::vector<u8>& payload_out,
                                 std::string* err_out = nullptr) {
    std::FILE* f = std::fopen(path.string().c_str(), "rb");
    if (!f) {
        if (err_out) *err_out = "failed to open prefix snapshot";
        return false;
    }
    PrefixCacheHeader hdr{};
    if (std::fread(&hdr, 1, sizeof(hdr), f) != sizeof(hdr)) {
        std::fclose(f);
        if (err_out) *err_out = "truncated prefix snapshot header";
        return false;
    }
    if (hdr.magic != 0x3836305852504957ULL || hdr.version != 1u) {
        std::fclose(f);
        if (err_out) *err_out = "invalid prefix snapshot magic/version";
        return false;
    }
    if (hdr.num_layers != expected_layers || hdr.kv_dtype != expected_kv_dtype) {
        std::fclose(f);
        if (err_out) *err_out = "prefix snapshot layer/dtype mismatch";
        return false;
    }
    payload_out.resize(static_cast<size_t>(hdr.payload_bytes));
    if (hdr.payload_bytes > 0u &&
        std::fread(payload_out.data(), 1, static_cast<size_t>(hdr.payload_bytes), f) != static_cast<size_t>(hdr.payload_bytes)) {
        std::fclose(f);
        if (err_out) *err_out = "truncated prefix snapshot payload";
        return false;
    }
    std::fclose(f);

    const u64 got_hash = fnv1a_64(payload_out.data(), payload_out.size());
    if (got_hash != hdr.payload_fnv64) {
        if (err_out) *err_out = "prefix snapshot checksum mismatch (corrupted file)";
        return false;
    }
    hdr_out = hdr;
    return true;
}

} // namespace wininfer::runtime
