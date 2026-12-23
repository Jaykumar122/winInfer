#include "wininfer/attention/qwen_sparse_attn.hpp"

#include <cmath>
#include <cstdio>
#include <vector>

using namespace wininfer;

int main() {
    constexpr u32 kLayers = 10u;
    constexpr u32 kMaxSeq = 20480u;
    constexpr u32 kKvHeads = 2u;
    constexpr u32 kHeadDim = 256u;
    constexpr u32 kKvDim = kKvHeads * kHeadDim;

    std::vector<attention::KvCacheLayer> layers(kLayers);
    u64 total_bytes = 0u;
    for (u32 l = 0; l < kLayers; ++l) {
        Status st = layers[l].init(kMaxSeq, kKvHeads, kHeadDim, 0u, 0u, nullptr, l);
        if (!st.is_ok()) {
            std::fprintf(stderr, "FAIL: KvCacheLayer::init layer %u failed: %s\n", l, st.to_string().c_str());
            return 1;
        }
        total_bytes += static_cast<u64>(layers[l].k_cache.size() + layers[l].v_cache.size()) * sizeof(f32);
    }

    const u64 expected_bytes = static_cast<u64>(kLayers) * kMaxSeq * 2ULL * kKvDim * sizeof(f32);
    if (total_bytes != expected_bytes) {
        std::fprintf(stderr, "FAIL: expected %llu bytes, got %llu bytes\n",
                     static_cast<unsigned long long>(expected_bytes),
                     static_cast<unsigned long long>(total_bytes));
        return 1;
    }

    // Write sentinel values at 12K and 20K boundaries across all 10 layers
    for (u32 l = 0; l < kLayers; ++l) {
        f32* k12 = layers[l].k_at(12287u);
        f32* v12 = layers[l].v_at(12287u);
        f32* k20 = layers[l].k_at(20479u);
        f32* v20 = layers[l].v_at(20479u);
        k12[0] = static_cast<f32>(l) + 0.125f;
        v12[kKvDim - 1u] = static_cast<f32>(l) - 0.25f;
        k20[0] = static_cast<f32>(l) + 0.5f;
        v20[kKvDim - 1u] = static_cast<f32>(l) - 0.75f;
        layers[l].seq_len = kMaxSeq;
    }

    // Verify readback at 12K and 20K and O(1) rollback to 12K
    for (u32 l = 0; l < kLayers; ++l) {
        if (std::fabs(layers[l].k_at(12287u)[0] - (static_cast<f32>(l) + 0.125f)) > 1e-6f ||
            std::fabs(layers[l].v_at(20479u)[kKvDim - 1u] - (static_cast<f32>(l) - 0.75f)) > 1e-6f) {
            std::fprintf(stderr, "FAIL: sentinel mismatch on layer %u\n", l);
            return 1;
        }
        layers[l].truncate(12288u);
        if (layers[l].seq_len != 12288u) {
            std::fprintf(stderr, "FAIL: truncate failed on layer %u\n", l);
            return 1;
        }
        if (std::fabs(layers[l].v_at(12287u)[kKvDim - 1u] - (static_cast<f32>(l) - 0.25f)) > 1e-6f) {
            std::fprintf(stderr, "FAIL: post-truncate sentinel mismatch on layer %u\n", l);
            return 1;
        }
    }

    std::printf("PASS: wininfer_test_longctx_kv (10 layers, 20,480 tokens = %.1f MiB FP32, O(1) truncate to 12,288)\n",
                static_cast<double>(total_bytes) / (1024.0 * 1024.0));
    return 0;
}
