#include "wininfer/runtime/prefix_cache.hpp"

#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <vector>

using namespace wininfer;

int main() {
    // Realistic 1.5K-token Qwen4 snapshot size:
    // 30 DeltaNet layers (62.8 MiB) + 10 full-attn FP32 KV @ 1,500 tokens (~58.6 MiB) = ~121.4 MiB
    constexpr size_t kPayloadBytes = 121ULL * 1024ULL * 1024ULL;
    std::vector<u8> payload(kPayloadBytes, 0xA5);
    for (size_t i = 0; i < 4096; ++i) {
        payload[i * 4096] = static_cast<u8>(i & 0xFFu);
    }

    runtime::PrefixCacheHeader hdr{};
    hdr.num_layers = 40u;
    hdr.num_dn_layers = 30u;
    hdr.num_kv_layers = 10u;
    hdr.seq_len = 1500u;
    hdr.kv_dtype = 0u;
    hdr.token_count = 1500u;

    const std::filesystem::path p = "D:/WinInfer/cache/prefix/test_c068.bin";
    std::filesystem::create_directories(p.parent_path());

    const auto ts0 = std::chrono::steady_clock::now();
    if (!runtime::save_prefix_snapshot(p, hdr, payload)) {
        std::fprintf(stderr, "FAIL: save_prefix_snapshot failed\n");
        return 1;
    }
    const double save_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts0).count();

    runtime::PrefixCacheHeader got_hdr{};
    std::vector<u8> got_payload;
    std::string err;
    const auto tl0 = std::chrono::steady_clock::now();
    if (!runtime::load_prefix_snapshot(p, 40u, 0u, got_hdr, got_payload, &err)) {
        std::fprintf(stderr, "FAIL: load_prefix_snapshot failed: %s\n", err.c_str());
        return 1;
    }
    const double load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tl0).count();

    if (got_hdr.seq_len != 1500u || got_payload != payload) {
        std::fprintf(stderr, "FAIL: restored payload mismatch\n");
        return 1;
    }

    // Corruption test: flip 1 byte and verify refusal!
    std::FILE* f = std::fopen(p.string().c_str(), "r+b");
    if (!f) {
        std::fprintf(stderr, "FAIL: could not open snapshot for corruption test\n");
        return 1;
    }
    std::fseek(f, static_cast<long>(sizeof(runtime::PrefixCacheHeader) + 12345), SEEK_SET);
    const u8 bad = 0x5A;
    std::fwrite(&bad, 1, 1, f);
    std::fclose(f);

    if (runtime::load_prefix_snapshot(p, 40u, 0u, got_hdr, got_payload, &err)) {
        std::fprintf(stderr, "FAIL: corrupted snapshot was accepted!\n");
        return 1;
    }

    // Cleanup test file
    std::error_code ec;
    std::filesystem::remove(p, ec);

    std::printf("PASS: wininfer_test_prefix_cache (121 MiB exact FP32 save=%.1f ms load=%.1f ms, 1-byte corruption refused: '%s')\n",
                save_ms, load_ms, err.c_str());
    return 0;
}
