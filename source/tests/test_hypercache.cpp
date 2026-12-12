// Owner: Agent E (HyperCache and Storage)
// Unit Tests for AsyncIoEngine, HyperCacheManager, KVDeltaJournal, Policies, and PlePager

#include "test_assert.hpp"
#include "wininfer/hypercache/block_store.hpp"
#include "wininfer/ple/ple_pager.hpp"
#include "wininfer/storage/async_io.hpp"

#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <vector>

using namespace wininfer;
using namespace wininfer::storage;
using namespace wininfer::hypercache;
using namespace wininfer::ple;

namespace {

std::filesystem::path make_test_dir(const char* name) {
    std::filesystem::path dir = std::filesystem::path(R"(D:\WinInfer\cache\hypercache)") / name;
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    std::filesystem::create_directories(dir, ec);
    return dir;
}

void cleanup_test_dir(const std::filesystem::path& dir) {
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
}

void test_async_io_engine() {
    std::cout << "[Test] AsyncIoEngine write/read/verify/cancel...\n";
    const auto dir = make_test_dir("test_async_io");
    const auto file_path = dir / "iocp_test.bin";

    AsyncIoEngine engine;
    AsyncIoConfig cfg;
    cfg.max_queue_depth = 4;
    cfg.worker_threads = 1;
    WININFER_CHECK(engine.initialize(cfg).is_ok());

    auto fh_res = engine.open_file(file_path, true, true, false);
    WININFER_CHECK(fh_res.is_ok());
    const FileHandleId fh = fh_res.value();

    constexpr u32 kChunkSize = 16384;
    std::vector<u8> write_buf(kChunkSize);
    for (u32 i = 0; i < kChunkSize; ++i) {
        write_buf[i] = static_cast<u8>((i * 13 + 7) & 0xFF);
    }

    auto wreq = engine.submit_write(fh, 0, write_buf.data(), kChunkSize);
    WININFER_CHECK(wreq.is_ok());
    auto wcomp = engine.wait(wreq.value());
    WININFER_CHECK(wcomp.is_ok());
    WININFER_CHECK(wcomp.value().status.is_ok());
    WININFER_CHECK(wcomp.value().bytes_transferred == kChunkSize);
    WININFER_CHECK(engine.flush_file(fh).is_ok());

    std::vector<u8> read_buf(kChunkSize, 0);
    auto rreq = engine.submit_read(fh, 0, read_buf.data(), kChunkSize);
    WININFER_CHECK(rreq.is_ok());
    auto rcomp = engine.wait(rreq.value());
    WININFER_CHECK(rcomp.is_ok());
    WININFER_CHECK(rcomp.value().status.is_ok());
    WININFER_CHECK(rcomp.value().bytes_transferred == kChunkSize);
    WININFER_CHECK(std::memcmp(write_buf.data(), read_buf.data(), kChunkSize) == 0);

    // Test bounded queue depth with try_submit and cancel_all
    std::vector<u64> reqs;
    for (u32 i = 0; i < 4; ++i) {
        auto res = engine.try_submit_read(fh, 0, read_buf.data(), kChunkSize);
        if (res.is_ok()) {
            reqs.push_back(res.value());
        }
    }
    WININFER_CHECK(engine.cancel_all().is_ok());
    engine.drain();

    for (u64 id : reqs) {
        auto c = engine.wait(id);
        WININFER_CHECK(c.is_ok());
    }

    const AsyncIoStats st = engine.stats();
    WININFER_CHECK(st.submitted >= 2);
    WININFER_CHECK(st.bytes_written >= kChunkSize);
    WININFER_CHECK(st.bytes_read >= kChunkSize);

    WININFER_CHECK(engine.close_file(fh).is_ok());
    engine.shutdown();
    cleanup_test_dir(dir);
}

void test_hypercache_pinning_eviction_and_integrity() {
    std::cout << "[Test] HyperCacheManager pinning, eviction, SSD spill/reload & integrity...\n";
    const auto dir = make_test_dir("test_hypercache_mgr");

    HyperCacheConfig cfg;
    cfg.ram_budget_bytes = 2048;  // Fits two 1024-byte blocks
    cfg.ssd_dir = dir;
    cfg.enable_journal = true;
    cfg.use_async_io = true;

    HyperCacheManager mgr;
    WININFER_CHECK(mgr.initialize(cfg).is_ok());

    std::vector<u8> data1(1024, 0x11);
    std::vector<u8> data2(1024, 0x22);
    std::vector<u8> data3(1024, 0x33);

    CacheBlockMeta m1;
    m1.block_id = 101;
    m1.kind = CacheStateKind::AttentionKV;
    m1.layer_id = 1;
    WININFER_CHECK(mgr.put_block(m1, data1.data(), data1.size()).is_ok());
    WININFER_CHECK(mgr.pin_block(101).is_ok());

    CacheBlockMeta m2;
    m2.block_id = 102;
    m2.kind = CacheStateKind::DeltaNetRecurrent;
    m2.layer_id = 2;
    WININFER_CHECK(mgr.put_block(m2, data2.data(), data2.size()).is_ok());

    // Inserting block 103 exceeds 2048 RAM budget -> block 102 must spill to SSD, 101 stays pinned in RAM!
    CacheBlockMeta m3;
    m3.block_id = 103;
    m3.kind = CacheStateKind::ConvState;
    m3.layer_id = 3;
    WININFER_CHECK(mgr.put_block(m3, data3.data(), data3.size()).is_ok());

    auto meta101 = mgr.get_meta(101);
    WININFER_CHECK(meta101.is_ok());
    WININFER_CHECK(meta101.value().tier == StorageTier::RAM);
    WININFER_CHECK(meta101.value().pin_count == 1);

    auto meta102 = mgr.get_meta(102);
    WININFER_CHECK(meta102.is_ok());
    WININFER_CHECK(meta102.value().tier == StorageTier::SSD);

    // Reload block 102 from SSD and verify contents
    std::vector<u8> reloaded;
    auto get102 = mgr.get_block(102, reloaded);
    WININFER_CHECK(get102.is_ok());
    WININFER_CHECK(reloaded == data2);

    // Unpin 101 and spill 101 to SSD, then corrupt its SSD file and verify IntegrityError
    WININFER_CHECK(mgr.unpin_block(101).is_ok());
    WININFER_CHECK(mgr.spill_to_ssd(101).is_ok());

    const auto ssd_file_101 = dir / "block_101.bin";
    WININFER_CHECK(std::filesystem::exists(ssd_file_101));
    {
        std::fstream fs(ssd_file_101, std::ios::binary | std::ios::in | std::ios::out);
        WININFER_CHECK(fs.good());
        fs.seekp(16);
        char bad_byte = static_cast<char>(0xFF);
        fs.write(&bad_byte, 1);
    }

    std::vector<u8> corrupted;
    auto bad_res = mgr.get_block(101, corrupted);
    WININFER_CHECK(!bad_res.is_ok());
    WININFER_CHECK(bad_res.status().code() == StatusCode::IntegrityError);
    WININFER_CHECK(mgr.stats().integrity_failures >= 1);

    mgr.shutdown();
    cleanup_test_dir(dir);
}

void test_journal_crash_recovery() {
    std::cout << "[Test] KVDeltaJournal crash recovery...\n";
    const auto dir = make_test_dir("test_journal_recovery");

    // 1. Create a manager, put block 201 and spill it to SSD (committed).
    {
        HyperCacheConfig cfg;
        cfg.ram_budget_bytes = 4096;
        cfg.ssd_dir = dir;
        cfg.enable_journal = true;
        cfg.use_async_io = false;

        HyperCacheManager mgr;
        WININFER_CHECK(mgr.initialize(cfg).is_ok());

        std::vector<u8> d201(512, 0x7A);
        CacheBlockMeta m201;
        m201.block_id = 201;
        m201.kind = CacheStateKind::Checkpoint;
        WININFER_CHECK(mgr.put_block(m201, d201.data(), d201.size()).is_ok());
        WININFER_CHECK(mgr.spill_to_ssd(201).is_ok());
        mgr.shutdown();
    }

    // 2. Append an uncommitted PutBegin for block 999 directly to the journal (simulating crash mid-write).
    {
        KVDeltaJournal journal;
        WININFER_CHECK(journal.open(dir / "hypercache_journal.wal").is_ok());
        CacheBlockMeta m999;
        m999.block_id = 999;
        m999.size_bytes = 512;
        WININFER_CHECK(journal.append(JournalOp::PutBegin, m999, true).is_ok());
        journal.close();
    }

    // 3. Re-open HyperCacheManager: block 201 must recover, block 999 must NOT exist.
    {
        HyperCacheConfig cfg;
        cfg.ram_budget_bytes = 4096;
        cfg.ssd_dir = dir;
        cfg.enable_journal = true;
        cfg.use_async_io = false;

        HyperCacheManager mgr;
        WININFER_CHECK(mgr.initialize(cfg).is_ok());
        WININFER_CHECK(mgr.contains(201));
        WININFER_CHECK(!mgr.contains(999));

        std::vector<u8> loaded;
        auto res = mgr.get_block(201, loaded);
        WININFER_CHECK(res.is_ok());
        WININFER_CHECK(loaded.size() == 512);
        WININFER_CHECK(loaded[0] == 0x7A);
        mgr.shutdown();
    }

    cleanup_test_dir(dir);
}

void test_policies_and_prefix_cache() {
    std::cout << "[Test] ContentAddressedPrefixCache, RecomputeOrReadPolicy, Prefetch & CoScheduler...\n";
    const auto dir = make_test_dir("test_policies");

    HyperCacheConfig cfg;
    cfg.ram_budget_bytes = 1024 * 1024;
    cfg.ssd_dir = dir;
    cfg.enable_journal = false;
    cfg.use_async_io = false;

    HyperCacheManager mgr;
    WININFER_CHECK(mgr.initialize(cfg).is_ok());

    ContentAddressedPrefixCache prefix_cache(&mgr);
    const std::vector<u32> tokens = {10, 20, 30, 40, 50};
    const u64 h3 = ContentAddressedPrefixCache::hash_tokens(tokens.data(), 3);
    const u64 h5 = ContentAddressedPrefixCache::hash_tokens(tokens.data(), 5);

    std::vector<u8> snap3(128, 0x33);
    std::vector<u8> snap5(128, 0x55);
    PrefixKey k3{0xABCD, 0x1234, h3};
    PrefixKey k5{0xABCD, 0x1234, h5};
    PrefixKey k_miss{0xABCD, 0x9999, h5};

    WININFER_CHECK(prefix_cache.put_prefix(k3, 3, snap3.data(), snap3.size()).is_ok());
    WININFER_CHECK(prefix_cache.put_prefix(k5, 5, snap5.data(), snap5.size()).is_ok());

    std::vector<u8> out;
    auto hit = prefix_cache.lookup_prefix(k5, out);
    WININFER_CHECK(hit.is_ok() && hit.value());
    WININFER_CHECK(out == snap5);

    auto miss = prefix_cache.lookup_prefix(k_miss, out);
    WININFER_CHECK(miss.is_ok() && !miss.value());

    auto longest = prefix_cache.find_longest_prefix(0xABCD, 0x1234, tokens.data(), tokens.size());
    WININFER_CHECK(longest.found);
    WININFER_CHECK(longest.matched_tokens == 5);

    // RecomputeOrReadPolicy
    RecomputeOrReadPolicy policy;
    RecomputeOrReadInput large_ctx;
    large_ctx.token_count = 4096;
    large_ctx.layer_count = 32;
    large_ctx.bytes_to_read = 16ULL * 1024ULL * 1024ULL;
    large_ctx.compute_us_per_token_layer = 20.0;
    large_ctx.ssd_bandwidth_mb_s = 3000.0;
    auto dec1 = policy.evaluate(large_ctx);
    WININFER_CHECK(dec1.decision == RecomputeDecision::ReadFromSsd);

    RecomputeOrReadInput tiny_ctx;
    tiny_ctx.token_count = 2;
    tiny_ctx.layer_count = 1;
    tiny_ctx.bytes_to_read = 4ULL * 1024ULL * 1024ULL;
    tiny_ctx.compute_us_per_token_layer = 5.0;
    tiny_ctx.ssd_bandwidth_mb_s = 2000.0;
    auto dec2 = policy.evaluate(tiny_ctx);
    WININFER_CHECK(dec2.decision == RecomputeDecision::Recompute);

    // PredictiveExpertPrefetch
    PredictiveExpertPrefetch prefetcher;
    prefetcher.record_activation(0, {3, 7});
    prefetcher.record_activation(0, {3, 7});
    auto pred = prefetcher.predict_next_layer(0, {3}, 2);
    WININFER_CHECK(pred.size() == 2);

    // ExpertKvCoScheduler
    ExpertKvCoScheduler cosched(1000ULL * 1024ULL * 1024ULL, 0.2, 0.8);
    auto b1 = cosched.rebalance(16, 0.95, 0.8);
    WININFER_CHECK(b1.expert_ram_bytes + b1.kv_ram_bytes == 1000ULL * 1024ULL * 1024ULL);
    WININFER_CHECK(b1.kv_ram_bytes > b1.expert_ram_bytes);

    mgr.shutdown();
    cleanup_test_dir(dir);
}

void test_ple_pager() {
    std::cout << "[Test] PlePager bounded RAM paging from GGUF offset...\n";
    const auto dir = make_test_dir("test_ple_pager");
    const auto gguf_path = dir / "mock_qwen4.gguf";

    constexpr u64 kHeaderOffset = 512;
    constexpr u64 kPageSize = 4096;
    constexpr u64 kNumPages = 8;
    constexpr u64 kTableSize = kPageSize * kNumPages;

    {
        std::ofstream ofs(gguf_path, std::ios::binary | std::ios::trunc);
        WININFER_CHECK(ofs.good());
        std::vector<u8> header(kHeaderOffset, 0xEE);
        ofs.write(reinterpret_cast<const char*>(header.data()), header.size());

        std::vector<u8> page(kPageSize);
        for (u64 p = 0; p < kNumPages; ++p) {
            std::fill(page.begin(), page.end(), static_cast<u8>(p + 1));
            ofs.write(reinterpret_cast<const char*>(page.data()), page.size());
        }
    }

    AsyncIoEngine aio;
    WININFER_CHECK(aio.initialize({8, 1}).is_ok());

    PlePager pager;
    PlePagerConfig cfg;
    cfg.file_path = gguf_path;
    cfg.table_offset = kHeaderOffset;
    cfg.table_size = kTableSize;
    cfg.page_size = kPageSize;
    cfg.ram_budget_bytes = kPageSize * 2;  // Bounded to 2 pages in RAM!

    WININFER_CHECK(pager.open(cfg, &aio).is_ok());
    WININFER_CHECK(pager.total_pages() == kNumPages);

    // Read across page 0 -> page 1 boundary
    std::vector<u8> cross_buf(512, 0);
    WININFER_CHECK(pager.read_bytes(kPageSize - 256, cross_buf.data(), cross_buf.size()).is_ok());
    for (size_t i = 0; i < 256; ++i) {
        WININFER_CHECK(cross_buf[i] == 1);
    }
    for (size_t i = 256; i < 512; ++i) {
        WININFER_CHECK(cross_buf[i] == 2);
    }

    // Access all pages -> cache must remain bounded to 2 pages (8192 bytes)
    for (u64 p = 0; p < kNumPages; ++p) {
        auto pg = pager.get_page(p);
        WININFER_CHECK(pg.is_ok());
        WININFER_CHECK((*pg.value())[0] == static_cast<u8>(p + 1));
    }

    // Hit on most recently used page (page 7)
    auto hit_pg = pager.get_page(kNumPages - 1);
    WININFER_CHECK(hit_pg.is_ok());

    const PlePagerStats st = pager.stats();
    WININFER_CHECK(st.cached_page_count <= 2);
    WININFER_CHECK(st.current_ram_bytes <= cfg.ram_budget_bytes);
    WININFER_CHECK(st.evictions >= 6);
    WININFER_CHECK(st.page_hits >= 1);

    pager.close();
    aio.shutdown();
    cleanup_test_dir(dir);
}

void test_ple_pager_read_rows_batch() {
    std::cout << "[Test] PlePager read_rows_batch parity, multi-miss & ReadFile fallback...\n";
    const auto dir = make_test_dir("test_ple_batch");
    const auto gguf_path = dir / "mock_ple_batch.gguf";

    constexpr u64 kHeaderOffset = 1024;
    constexpr u64 kPageSize = 4096;
    constexpr u64 kNumPages = 16;
    constexpr u64 kTableSize = kPageSize * kNumPages;
    constexpr u64 kRowBytes = 256;

    std::vector<u8> raw_table(kTableSize);
    for (u64 i = 0; i < kTableSize; ++i) {
        raw_table[static_cast<size_t>(i)] = static_cast<u8>((i * 31 + (i >> 8) * 17) & 0xFF);
    }

    {
        std::ofstream ofs(gguf_path, std::ios::binary | std::ios::trunc);
        WININFER_CHECK(ofs.good());
        std::vector<u8> header(kHeaderOffset, 0xAB);
        ofs.write(reinterpret_cast<const char*>(header.data()), header.size());
        ofs.write(reinterpret_cast<const char*>(raw_table.data()), raw_table.size());
    }

    // Mix of distinct pages, duplicate page hits, and cross-page boundary offsets
    const std::vector<u64> offsets = {
        0,
        kPageSize - 128,        // Crosses page 0 -> 1
        kPageSize * 3 + 512,
        kPageSize * 3 + 1024,   // Same page 3
        kPageSize * 7 + 64,
        kPageSize * 11 - 64,    // Crosses page 10 -> 11
        kPageSize * 15 + 3840   // Tail of last page
    };
    const u32 count = static_cast<u32>(offsets.size());

    // 1. AsyncIoEngine-backed PlePager with enough budget for all distinct miss pages
    {
        AsyncIoEngine aio;
        WININFER_CHECK(aio.initialize({32, 1}).is_ok());

        PlePager pager;
        PlePagerConfig cfg;
        cfg.file_path = gguf_path;
        cfg.table_offset = kHeaderOffset;
        cfg.table_size = kTableSize;
        cfg.page_size = kPageSize;
        cfg.ram_budget_bytes = kPageSize * 12;

        WININFER_CHECK(pager.open(cfg, &aio).is_ok());
        WININFER_CHECK(pager.page_size() == kPageSize);

        std::vector<u8> batch_buf(count * kRowBytes, 0);
        WININFER_CHECK(pager.read_rows_batch(offsets.data(), count, kRowBytes, batch_buf.data()).is_ok());

        for (u32 i = 0; i < count; ++i) {
            std::vector<u8> single_buf(kRowBytes, 0);
            WININFER_CHECK(pager.read_bytes(offsets[i], single_buf.data(), kRowBytes).is_ok());
            WININFER_CHECK(std::memcmp(
                batch_buf.data() + i * kRowBytes, single_buf.data(), kRowBytes) == 0);
            WININFER_CHECK(std::memcmp(
                batch_buf.data() + i * kRowBytes, raw_table.data() + offsets[i], kRowBytes) == 0);
        }

        // Second call should be 100% cache hits
        const u64 misses_before = pager.stats().page_misses;
        WININFER_CHECK(pager.read_rows_batch(offsets.data(), count, kRowBytes, batch_buf.data()).is_ok());
        WININFER_CHECK(pager.stats().page_misses == misses_before);

        pager.close();
        aio.shutdown();
    }

    // 2. ReadFile fallback (async_io == nullptr) + tiny RAM budget (3 pages < 8 distinct pages)
    {
        PlePager pager;
        PlePagerConfig cfg;
        cfg.file_path = gguf_path;
        cfg.table_offset = kHeaderOffset;
        cfg.table_size = kTableSize;
        cfg.page_size = kPageSize;
        cfg.ram_budget_bytes = kPageSize * 3;

        WININFER_CHECK(pager.open(cfg, nullptr).is_ok());

        std::vector<u8> batch_buf(count * kRowBytes, 0);
        WININFER_CHECK(pager.read_rows_batch(offsets.data(), count, kRowBytes, batch_buf.data()).is_ok());

        for (u32 i = 0; i < count; ++i) {
            WININFER_CHECK(std::memcmp(
                batch_buf.data() + i * kRowBytes, raw_table.data() + offsets[i], kRowBytes) == 0);
        }
        WININFER_CHECK(pager.stats().current_ram_bytes <= cfg.ram_budget_bytes);

        pager.close();
    }

    cleanup_test_dir(dir);
}

}  // namespace

int main() {
    test_async_io_engine();
    test_hypercache_pinning_eviction_and_integrity();
    test_journal_crash_recovery();
    test_policies_and_prefix_cache();
    test_ple_pager();
    test_ple_pager_read_rows_batch();
    std::cout << "All HyperCache, Storage, and PLE Pager tests PASSED.\n";
    return 0;
}
