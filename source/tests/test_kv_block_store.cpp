// Owner: Agent B (SSD-Backed KV Storage, WinInfer Campaign 008)
// Unit tests for KvMemoryEstimate and KvBlockStore

#include "wininfer/kv/kv_block_store.hpp"
#include "wininfer/kv/kv_types.hpp"

#include "test_assert.hpp"

#include <atomic>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

namespace {

using namespace wininfer;
using namespace wininfer::kv;

std::vector<u8> make_pattern(u32 size, u8 seed) {
    std::vector<u8> data(size);
    for (u32 i = 0; i < size; ++i) {
        data[i] = static_cast<u8>((i * 31U + seed * 17U) & 0xFFU);
    }
    return data;
}

void test_estimate_kv_memory_qwen4() {
    // Qwen4 defaults: 10 KV layers, 2 KV heads, 256 head_dim, 1 indexer head, 128 indexer dim
    const auto est_4k_f32 = estimate_kv_memory(4096, 10, 2, 256, 1, 128, KvCompression::NoneF32, 64);
    WININFER_CHECK(est_4k_f32.bytes_per_token_per_layer_f32 == 4608ULL);
    WININFER_CHECK(est_4k_f32.bytes_per_token_all_layers_f32 == 46080ULL);
    WININFER_CHECK(est_4k_f32.kv_bytes_per_token_compressed == 4096ULL);
    WININFER_CHECK(est_4k_f32.indexer_bytes_per_token_per_layer == 512ULL);
    WININFER_CHECK(est_4k_f32.total_kv_bytes_for_seq == 4096ULL * 10ULL * 4096ULL);
    WININFER_CHECK(est_4k_f32.total_indexer_bytes_for_seq == 4096ULL * 10ULL * 512ULL);
    WININFER_CHECK(est_4k_f32.total_kv_bytes_for_seq + est_4k_f32.total_indexer_bytes_for_seq ==
                   4096ULL * 46080ULL);
    WININFER_CHECK(est_4k_f32.metadata_overhead_bytes > 0ULL);
    WININFER_CHECK(est_4k_f32.recommended_ssd_bytes >=
                   est_4k_f32.total_kv_bytes_for_seq + est_4k_f32.total_indexer_bytes_for_seq);

    const auto est_32k_fp16 = estimate_kv_memory(32768, 10, 2, 256, 1, 128, KvCompression::Fp16, 64);
    WININFER_CHECK(est_32k_fp16.bytes_per_token_all_layers_f32 == 46080ULL);
    WININFER_CHECK(est_32k_fp16.kv_bytes_per_token_compressed == 2048ULL);
    WININFER_CHECK(est_32k_fp16.total_kv_bytes_for_seq == 32768ULL * 10ULL * 2048ULL);
    WININFER_CHECK(est_32k_fp16.total_indexer_bytes_for_seq == 32768ULL * 10ULL * 512ULL);

    const auto est_131k_int8 =
        estimate_kv_memory(131072, 10, 2, 256, 1, 128, KvCompression::Int8, 64);
    WININFER_CHECK(est_131k_int8.bytes_per_token_all_layers_f32 == 46080ULL);
    WININFER_CHECK(est_131k_int8.kv_bytes_per_token_compressed == 1024ULL);
    WININFER_CHECK(est_131k_int8.total_kv_bytes_for_seq == 131072ULL * 10ULL * 1024ULL);
    WININFER_CHECK(est_131k_int8.total_indexer_bytes_for_seq == 131072ULL * 10ULL * 512ULL);
}

void test_sync_roundtrip(const std::filesystem::path& dir) {
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);

    KvBlockStore store;
    const u32 max_payload = 4096;
    const u64 budget = 8ULL * 8192ULL;  // 8 slots (stride = 8192)
    WININFER_CHECK(store.init(dir.string(), budget, max_payload, 0x1111ULL, 0x2222ULL).is_ok());
    WININFER_CHECK(store.slot_stride_bytes() == 8192U);
    WININFER_CHECK(store.max_slots() == 8U);

    const KvBlockKey key{3, 1, 7};
    const auto payload = make_pattern(3500, 42);
    WININFER_CHECK(store.write_block(key, 64, KvCompression::Fp16, payload.data(),
                                     static_cast<u32>(payload.size()))
                       .is_ok());
    WININFER_CHECK(store.contains(key));
    WININFER_CHECK(store.ssd_writes() == 1ULL);
    WININFER_CHECK(store.resident_ssd_bytes() == 3500ULL);

    std::vector<u8> read_back;
    u32 out_tokens = 0;
    KvCompression out_comp = KvCompression::NoneF32;
    WININFER_CHECK(store.read_block(key, read_back, out_tokens, out_comp).is_ok());
    WININFER_CHECK(out_tokens == 64U);
    WININFER_CHECK(out_comp == KvCompression::Fp16);
    WININFER_CHECK(read_back == payload);
    WININFER_CHECK(store.ssd_reads() == 1ULL);
    WININFER_CHECK(store.checksum_errors() == 0ULL);

    WININFER_CHECK(store.shutdown().is_ok());
}

void test_async_roundtrip_and_drain(const std::filesystem::path& dir) {
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);

    KvBlockStore store;
    const u32 max_payload = 2048;
    const u64 budget = 16ULL * 4096ULL;
    WININFER_CHECK(store.init(dir.string(), budget, max_payload, 0xABCDULL, 0xEF01ULL).is_ok());

    constexpr u32 kNumBlocks = 6;
    std::atomic<u32> write_ok_count{0};
    for (u32 i = 0; i < kNumBlocks; ++i) {
        const auto payload = make_pattern(1500 + i * 10, static_cast<u8>(i + 1));
        u64 req_id = 0;
        Status s = store.write_block_async(
            KvBlockKey{0, 1, i},
            32 + i,
            KvCompression::Int8,
            payload.data(),
            static_cast<u32>(payload.size()),
            [&write_ok_count](Status st) {
                if (st.is_ok()) {
                    write_ok_count.fetch_add(1, std::memory_order_relaxed);
                }
            },
            &req_id);
        WININFER_CHECK(s.is_ok());
        WININFER_CHECK(req_id != 0ULL);
    }

    WININFER_CHECK(store.drain().is_ok());
    WININFER_CHECK(write_ok_count.load() == kNumBlocks);
    WININFER_CHECK(store.ssd_writes() == kNumBlocks);

    std::atomic<u32> read_ok_count{0};
    for (u32 i = 0; i < kNumBlocks; ++i) {
        const auto expected = make_pattern(1500 + i * 10, static_cast<u8>(i + 1));
        Status s = store.read_block_async(
            KvBlockKey{0, 1, i},
            [&read_ok_count, expected, i](Status st, std::vector<u8> data, u32 tokens,
                                          KvCompression comp) {
                if (st.is_ok() && data == expected && tokens == 32 + i &&
                    comp == KvCompression::Int8) {
                    read_ok_count.fetch_add(1, std::memory_order_relaxed);
                }
            });
        WININFER_CHECK(s.is_ok());
    }

    WININFER_CHECK(store.drain().is_ok());
    WININFER_CHECK(read_ok_count.load() == kNumBlocks);
    WININFER_CHECK(store.ssd_reads() == kNumBlocks);

    WININFER_CHECK(store.shutdown().is_ok());
}

void test_bounded_eviction(const std::filesystem::path& dir) {
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);

    KvBlockStore store;
    const u32 max_payload = 2048;
    // Stride = 4096, budget = 16384 => max 4 slots
    const u64 budget = 4ULL * 4096ULL;
    WININFER_CHECK(store.init(dir.string(), budget, max_payload, 100ULL, 200ULL).is_ok());
    WININFER_CHECK(store.max_slots() == 4U);

    for (u32 i = 0; i < 6; ++i) {
        const auto payload = make_pattern(1024, static_cast<u8>(i));
        WININFER_CHECK(store.write_block(KvBlockKey{0, 1, i}, 64, KvCompression::NoneF32,
                                         payload.data(), static_cast<u32>(payload.size()))
                           .is_ok());
    }

    WININFER_CHECK(store.evictions() >= 2ULL);
    WININFER_CHECK(store.resident_ssd_bytes() <= budget);
    WININFER_CHECK(!store.contains(KvBlockKey{0, 1, 0}));
    WININFER_CHECK(!store.contains(KvBlockKey{0, 1, 1}));
    WININFER_CHECK(store.contains(KvBlockKey{0, 1, 4}));
    WININFER_CHECK(store.contains(KvBlockKey{0, 1, 5}));

    WININFER_CHECK(store.shutdown().is_ok());
}

void test_corruption_detection(const std::filesystem::path& dir) {
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);

    const std::filesystem::path slab_file = dir / "kv_blocks_v1.bin";
    const KvBlockKey key{1, 2, 0};
    const auto payload = make_pattern(1024, 99);

    {
        KvBlockStore store;
        WININFER_CHECK(store.init(dir.string(), 4ULL * 4096ULL, 2048, 11ULL, 22ULL).is_ok());
        WININFER_CHECK(store.write_block(key, 64, KvCompression::NoneF32, payload.data(),
                                         static_cast<u32>(payload.size()))
                           .is_ok());
        WININFER_CHECK(store.shutdown().is_ok());
    }

    // Flip a byte in the payload area of slot 0 (offset = sizeof(KvDiskBlockHeader) + 16)
    {
        std::fstream fs(slab_file, std::ios::in | std::ios::out | std::ios::binary);
        WININFER_CHECK(fs.is_open());
        const std::streamoff corrupt_offset = static_cast<std::streamoff>(sizeof(KvDiskBlockHeader) + 16);
        fs.seekg(corrupt_offset);
        char byte = 0;
        fs.read(&byte, 1);
        WININFER_CHECK(fs.good());
        byte ^= static_cast<char>(0xFF);
        fs.seekp(corrupt_offset);
        fs.write(&byte, 1);
        fs.flush();
        WININFER_CHECK(fs.good());
    }

    {
        KvBlockStore store;
        WININFER_CHECK(store.init(dir.string(), 4ULL * 4096ULL, 2048, 11ULL, 22ULL).is_ok());
        WININFER_CHECK(store.contains(key));

        std::vector<u8> read_back;
        u32 tokens = 0;
        KvCompression comp = KvCompression::NoneF32;
        Status s = store.read_block(key, read_back, tokens, comp);
        WININFER_CHECK(!s.is_ok());
        WININFER_CHECK(s.code() == StatusCode::IoError);
        WININFER_CHECK(store.checksum_errors() >= 1ULL);
        WININFER_CHECK(store.shutdown().is_ok());
    }
}

void test_recovery_and_mismatch_rejection(const std::filesystem::path& dir) {
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);

    const KvBlockKey key{2, 5, 3};
    const auto payload = make_pattern(1800, 7);

    {
        KvBlockStore store;
        WININFER_CHECK(store.init(dir.string(), 4ULL * 4096ULL, 2048, 0xAAAAULL, 0xBBBBULL).is_ok());
        WININFER_CHECK(store.write_block(key, 48, KvCompression::Fp16, payload.data(),
                                         static_cast<u32>(payload.size()))
                           .is_ok());
        WININFER_CHECK(store.shutdown().is_ok());
    }

    // Reopen with mismatched model_rev_hash -> must reject
    {
        KvBlockStore store;
        WININFER_CHECK(store.init(dir.string(), 4ULL * 4096ULL, 2048, 0xCCCCULL, 0xBBBBULL).is_ok());
        WININFER_CHECK(!store.contains(key));
        WININFER_CHECK(store.model_mismatches() >= 1ULL);
        WININFER_CHECK(store.resident_ssd_bytes() == 0ULL);
        WININFER_CHECK(store.shutdown().is_ok());
    }

    // Reopen with matching hashes -> must recover
    {
        KvBlockStore store;
        WININFER_CHECK(store.init(dir.string(), 4ULL * 4096ULL, 2048, 0xAAAAULL, 0xBBBBULL).is_ok());
        WININFER_CHECK(store.contains(key));
        WININFER_CHECK(store.model_mismatches() == 0ULL);

        std::vector<u8> read_back;
        u32 tokens = 0;
        KvCompression comp = KvCompression::NoneF32;
        WININFER_CHECK(store.read_block(key, read_back, tokens, comp).is_ok());
        WININFER_CHECK(read_back == payload);
        WININFER_CHECK(tokens == 48U);
        WININFER_CHECK(comp == KvCompression::Fp16);
        WININFER_CHECK(store.shutdown().is_ok());
    }
}

void test_erase_from_truncation(const std::filesystem::path& dir) {
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);

    KvBlockStore store;
    WININFER_CHECK(store.init(dir.string(), 16ULL * 4096ULL, 2048, 1ULL, 1ULL).is_ok());

    const auto payload = make_pattern(512, 11);
    for (u32 b = 0; b < 4; ++b) {
        WININFER_CHECK(store.write_block(KvBlockKey{0, 1, b}, 64, KvCompression::NoneF32,
                                         payload.data(), static_cast<u32>(payload.size()))
                           .is_ok());
        WININFER_CHECK(store.write_block(KvBlockKey{0, 2, b}, 64, KvCompression::NoneF32,
                                         payload.data(), static_cast<u32>(payload.size()))
                           .is_ok());
    }

    // Rollback sequence 1 from block_idx >= 2
    store.erase_from(1, 2);

    WININFER_CHECK(store.contains(KvBlockKey{0, 1, 0}));
    WININFER_CHECK(store.contains(KvBlockKey{0, 1, 1}));
    WININFER_CHECK(!store.contains(KvBlockKey{0, 1, 2}));
    WININFER_CHECK(!store.contains(KvBlockKey{0, 1, 3}));

    // Sequence 2 untouched
    for (u32 b = 0; b < 4; ++b) {
        WININFER_CHECK(store.contains(KvBlockKey{0, 2, b}));
    }

    WININFER_CHECK(store.shutdown().is_ok());

    // Re-open and verify erased blocks are NOT resurrected from disk
    KvBlockStore reopened;
    WININFER_CHECK(reopened.init(dir.string(), 16ULL * 4096ULL, 2048, 1ULL, 1ULL).is_ok());
    WININFER_CHECK(reopened.contains(KvBlockKey{0, 1, 0}));
    WININFER_CHECK(reopened.contains(KvBlockKey{0, 1, 1}));
    WININFER_CHECK(!reopened.contains(KvBlockKey{0, 1, 2}));
    WININFER_CHECK(!reopened.contains(KvBlockKey{0, 1, 3}));
    for (u32 b = 0; b < 4; ++b) {
        WININFER_CHECK(reopened.contains(KvBlockKey{0, 2, b}));
    }
    WININFER_CHECK(reopened.shutdown().is_ok());
}

}  // namespace

int main() {
    const std::filesystem::path base_tmp = R"(D:\WinInfer\temp\test_kv_block_store)";
    std::error_code ec;
    std::filesystem::remove_all(base_tmp, ec);

    test_estimate_kv_memory_qwen4();
    test_sync_roundtrip(base_tmp / "roundtrip");
    test_async_roundtrip_and_drain(base_tmp / "async");
    test_bounded_eviction(base_tmp / "eviction");
    test_corruption_detection(base_tmp / "corruption");
    test_recovery_and_mismatch_rejection(base_tmp / "recovery");
    test_erase_from_truncation(base_tmp / "erase_from");

    std::filesystem::remove_all(base_tmp, ec);
    std::cout << "test_kv_block_store PASSED\n";
    return 0;
}
