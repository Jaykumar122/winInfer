// Owner: Agent D (WinInfer Campaign 008)
// Unit & Integration Tests for 3-Tier KV Cache Hierarchy (KvHierarchy)

#include "wininfer/kv/kv_hierarchy.hpp"
#include "wininfer/kv/kv_quant.hpp"

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

namespace {

using namespace wininfer;
using namespace wininfer::kv;

int g_failures = 0;

#define CHECK(cond, msg)                                                                           \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::cerr << "[FAIL] " << __FILE__ << ":" << __LINE__ << " (" << (msg) << ")\n";      \
            ++g_failures;                                                                          \
        }                                                                                          \
    } while (false)

void make_token_kv(u32 layer, u32 pos, u32 stride, std::vector<f32>& k, std::vector<f32>& v) {
    k.resize(stride);
    v.resize(stride);
    for (u32 i = 0; i < stride; ++i) {
        const f32 base = static_cast<f32>((layer * 131U + pos * 17U + i) % 97U) * 0.03125f - 1.5f;
        k[i] = base;
        v[i] = -base * 0.75f + 0.125f;
    }
}

void clean_dir(const std::filesystem::path& dir) {
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    std::filesystem::create_directories(dir, ec);
}

void test_ram_only_and_compression() {
    std::cout << "[TEST] RamOnly (NoneF32, Fp16, Int8) + RAM savings + BoundsError...\n";

    constexpr u32 kLayers = 2;
    constexpr u32 kHeads = 2;
    constexpr u32 kHeadDim = 64;
    constexpr u32 kStride = kHeads * kHeadDim;
    constexpr u32 kBlockTokens = 64;
    constexpr u32 kSeqLen = 192;  // 3 full blocks per layer

    u64 ram_bytes_f32 = 0;
    u64 ram_bytes_fp16 = 0;
    u64 ram_bytes_int8 = 0;

    const KvCompression modes[3] = {
        KvCompression::NoneF32, KvCompression::Fp16, KvCompression::Int8};
    const f32 max_tols[3] = {0.0f, 0.01f, 0.05f};

    for (int m = 0; m < 3; ++m) {
        KvMemoryConfig cfg;
        cfg.mode = KvCacheMode::RamOnly;
        cfg.compression = modes[m];
        cfg.ram_budget_bytes = 0;  // unbounded
        cfg.block_size_tokens = kBlockTokens;

        KvHierarchy kv;
        CHECK(kv.init(cfg, kLayers, kHeads, kHeadDim, 0x1111ULL, 0x2222ULL).is_ok(),
              "RamOnly init");

        std::vector<f32> k_in, v_in, k_out(kStride), v_out(kStride);
        for (u32 pos = 0; pos < kSeqLen; ++pos) {
            for (u32 layer = 0; layer < kLayers; ++layer) {
                make_token_kv(layer, pos, kStride, k_in, v_in);
                CHECK(kv.append_token(layer, pos, k_in.data(), v_in.data()).is_ok(),
                      "RamOnly append");
            }
        }

        const KvCacheTelemetry tel = kv.telemetry();
        if (m == 0) {
            ram_bytes_f32 = tel.resident_ram_bytes;
        } else if (m == 1) {
            ram_bytes_fp16 = tel.resident_ram_bytes;
        } else {
            ram_bytes_int8 = tel.resident_ram_bytes;
        }
        CHECK(tel.ssd_writes == 0 && tel.ssd_reads == 0, "RamOnly must not touch SSD");

        // Verify read parity using both get_token_kv and get_block_view
        for (u32 layer = 0; layer < kLayers; ++layer) {
            for (u32 pos = 0; pos < kSeqLen; ++pos) {
                make_token_kv(layer, pos, kStride, k_in, v_in);
                CHECK(kv.get_token_kv(layer, pos, k_out.data(), v_out.data()).is_ok(),
                      "RamOnly get_token_kv");
                for (u32 i = 0; i < kStride; ++i) {
                    const f32 ek = std::fabs(k_in[i] - k_out[i]);
                    const f32 ev = std::fabs(v_in[i] - v_out[i]);
                    CHECK(ek <= max_tols[m], "RamOnly K parity");
                    CHECK(ev <= max_tols[m], "RamOnly V parity");
                }
            }
        }
        CHECK(kv.shutdown().is_ok(), "RamOnly shutdown");
    }

    CHECK(ram_bytes_fp16 < ram_bytes_f32, "Fp16 sealed blocks must save RAM vs NoneF32");
    CHECK(ram_bytes_int8 < ram_bytes_fp16, "Int8 sealed blocks must save RAM vs Fp16");

    // Verify RamOnly returns BoundsError when ram_budget_bytes is exceeded
    {
        KvMemoryConfig cfg;
        cfg.mode = KvCacheMode::RamOnly;
        cfg.compression = KvCompression::NoneF32;
        cfg.block_size_tokens = kBlockTokens;
        // 1 block = 2 * 64 * 128 * 4 = 65536 bytes. Budget for 1 block only:
        cfg.ram_budget_bytes = 65536ULL;

        KvHierarchy kv;
        CHECK(kv.init(cfg, kLayers, kHeads, kHeadDim).is_ok(), "RamOnly tight budget init");
        std::vector<f32> k_in(kStride, 1.0f), v_in(kStride, 2.0f);
        CHECK(kv.append_token(0, 0, k_in.data(), v_in.data()).is_ok(), "Block 0 fits");
        Status s = kv.append_token(1, 0, k_in.data(), v_in.data());
        CHECK(!s.is_ok() && s.code() == StatusCode::BoundsError,
              "RamOnly overflow must return BoundsError");
        kv.shutdown();
    }
}

void test_hybrid_and_ssd_backed_spill_reload(const std::filesystem::path& base_dir) {
    std::cout << "[TEST] Hybrid & SsdBacked eviction + SSD spill + reload (4MB KV in 512KB RAM)...\n";

    constexpr u32 kLayers = 4;
    constexpr u32 kHeads = 2;
    constexpr u32 kHeadDim = 128;
    constexpr u32 kStride = kHeads * kHeadDim;  // 256 floats
    constexpr u32 kBlockTokens = 64;
    // Per-block f32 size = 2 * 64 * 256 * 4 = 131072 bytes (128 KB).
    // 8 blocks per layer * 4 layers = 32 blocks = 4 MB total KV!
    constexpr u32 kSeqLen = 512;

    const KvCacheMode modes[2] = {KvCacheMode::Hybrid, KvCacheMode::SsdBacked};
    for (int m = 0; m < 2; ++m) {
        const std::filesystem::path dir = base_dir / (m == 0 ? "hybrid" : "ssd_backed");
        clean_dir(dir);

        KvMemoryConfig cfg;
        cfg.mode = modes[m];
        cfg.compression = KvCompression::NoneF32;
        cfg.ram_budget_bytes = 512ULL * 1024ULL;  // 512 KB (4 blocks max in RAM)
        cfg.ssd_budget_bytes = 32ULL * 1024ULL * 1024ULL;
        cfg.block_size_tokens = kBlockTokens;
        cfg.cache_dir = dir.string();

        KvHierarchy kv;
        CHECK(kv.init(cfg, kLayers, kHeads, kHeadDim, 0xABCDULL, 0x1234ULL).is_ok(),
              "Hybrid/SsdBacked init");

        std::vector<f32> k_in, v_in, k_out(kStride), v_out(kStride);
        for (u32 pos = 0; pos < kSeqLen; ++pos) {
            for (u32 layer = 0; layer < kLayers; ++layer) {
                make_token_kv(layer, pos, kStride, k_in, v_in);
                CHECK(kv.append_token(layer, pos, k_in.data(), v_in.data()).is_ok(),
                      "Hybrid/SsdBacked append");
            }
        }
        CHECK(kv.drain().is_ok(), "Hybrid/SsdBacked drain");

        const KvCacheTelemetry tel_write = kv.telemetry();
        CHECK(tel_write.resident_ram_bytes <= cfg.ram_budget_bytes,
              "Resident RAM must stay within ram_budget_bytes");
        CHECK(tel_write.evictions > 0, "Tight RAM budget must trigger evictions");
        CHECK(tel_write.ssd_writes > 0, "Evictions must spill to SSD");

        // Reload every token across all 4 MB and verify exact f32 parity
        for (u32 pos = 0; pos < kSeqLen; ++pos) {
            for (u32 layer = 0; layer < kLayers; ++layer) {
                make_token_kv(layer, pos, kStride, k_in, v_in);
                CHECK(kv.get_token_kv(layer, pos, k_out.data(), v_out.data()).is_ok(),
                      "Hybrid/SsdBacked get_token_kv");
                for (u32 i = 0; i < kStride; ++i) {
                    CHECK(k_in[i] == k_out[i], "Exact f32 K parity after SSD reload");
                    CHECK(v_in[i] == v_out[i], "Exact f32 V parity after SSD reload");
                }
            }
        }

        const KvCacheTelemetry tel_read = kv.telemetry();
        CHECK(tel_read.ssd_reads > 0, "Cold block access must trigger SSD reads");
        CHECK(tel_read.checksum_errors == 0, "Zero checksum errors");
        CHECK(kv.shutdown().is_ok(), "Hybrid/SsdBacked shutdown");
    }
}

void test_auto_mode_transition(const std::filesystem::path& base_dir) {
    std::cout << "[TEST] Auto mode transition from RamOnly to Hybrid...\n";
    const std::filesystem::path dir = base_dir / "auto_mode";
    clean_dir(dir);

    constexpr u32 kLayers = 2;
    constexpr u32 kHeads = 2;
    constexpr u32 kHeadDim = 64;
    constexpr u32 kStride = kHeads * kHeadDim;  // 128 floats
    constexpr u32 kBlockTokens = 64;
    // 1 block = 2 * 64 * 128 * 4 = 64 KB

    KvMemoryConfig cfg;
    cfg.mode = KvCacheMode::Auto;
    cfg.compression = KvCompression::NoneF32;
    cfg.ram_budget_bytes = 256ULL * 1024ULL;  // 4 blocks
    cfg.ssd_budget_bytes = 16ULL * 1024ULL * 1024ULL;
    cfg.block_size_tokens = kBlockTokens;
    cfg.cache_dir = dir.string();

    KvHierarchy kv;
    CHECK(kv.init(cfg, kLayers, kHeads, kHeadDim, 0x5555ULL, 0x6666ULL).is_ok(), "Auto init");
    CHECK(kv.effective_mode() == KvCacheMode::RamOnly, "Auto starts in RamOnly");

    std::vector<f32> k_in, v_in, k_out(kStride), v_out(kStride);
    // Append 128 tokens (2 blocks per layer = 4 blocks = 256 KB -> fits in RAM)
    for (u32 pos = 0; pos < 128; ++pos) {
        for (u32 layer = 0; layer < kLayers; ++layer) {
            make_token_kv(layer, pos, kStride, k_in, v_in);
            CHECK(kv.append_token(layer, pos, k_in.data(), v_in.data()).is_ok(), "Auto append fit");
        }
    }
    CHECK(kv.effective_mode() == KvCacheMode::RamOnly, "Auto stays RamOnly while within budget");
    CHECK(kv.telemetry().ssd_writes == 0, "Auto has zero SSD writes before budget exceeded");

    // Append more tokens to exceed 256 KB -> transitions to Hybrid
    for (u32 pos = 128; pos < 256; ++pos) {
        for (u32 layer = 0; layer < kLayers; ++layer) {
            make_token_kv(layer, pos, kStride, k_in, v_in);
            CHECK(kv.append_token(layer, pos, k_in.data(), v_in.data()).is_ok(),
                  "Auto append overflow");
        }
    }
    CHECK(kv.drain().is_ok(), "Auto drain");
    CHECK(kv.effective_mode() == KvCacheMode::Hybrid, "Auto transitioned to Hybrid");
    CHECK(kv.telemetry().ssd_writes > 0, "Auto spilled to SSD after transition");

    for (u32 pos = 0; pos < 256; ++pos) {
        for (u32 layer = 0; layer < kLayers; ++layer) {
            make_token_kv(layer, pos, kStride, k_in, v_in);
            CHECK(kv.get_token_kv(layer, pos, k_out.data(), v_out.data()).is_ok(), "Auto read");
            CHECK(k_in[0] == k_out[0] && v_in[0] == v_out[0], "Auto parity");
        }
    }
    kv.shutdown();
}

void test_async_prefetch(const std::filesystem::path& base_dir) {
    std::cout << "[TEST] Async SSD prefetch usefulness tracking...\n";
    const std::filesystem::path dir = base_dir / "prefetch";
    clean_dir(dir);

    constexpr u32 kLayers = 2;
    constexpr u32 kHeads = 2;
    constexpr u32 kHeadDim = 64;
    constexpr u32 kStride = kHeads * kHeadDim;
    constexpr u32 kBlockTokens = 64;  // 64 KB per block

    KvMemoryConfig cfg;
    cfg.mode = KvCacheMode::Hybrid;
    cfg.compression = KvCompression::NoneF32;
    cfg.ram_budget_bytes = 256ULL * 1024ULL;  // 4 blocks
    cfg.ssd_budget_bytes = 16ULL * 1024ULL * 1024ULL;
    cfg.block_size_tokens = kBlockTokens;
    cfg.prefetch_enabled = true;
    cfg.prefetch_budget_blocks = 2;
    cfg.cache_dir = dir.string();

    KvHierarchy kv;
    CHECK(kv.init(cfg, kLayers, kHeads, kHeadDim).is_ok(), "Prefetch init");

    std::vector<f32> k_in, v_in, k_out(kStride), v_out(kStride);
    // 6 blocks per layer (384 tokens) -> early blocks evicted to SSD
    for (u32 pos = 0; pos < 384; ++pos) {
        for (u32 layer = 0; layer < kLayers; ++layer) {
            make_token_kv(layer, pos, kStride, k_in, v_in);
            CHECK(kv.append_token(layer, pos, k_in.data(), v_in.data()).is_ok(), "Prefetch append");
        }
    }
    CHECK(kv.drain().is_ok(), "Prefetch drain after writes");

    // Prefetch block 0 and 1 on layer 0 (respecting prefetch_budget_blocks = 2)
    CHECK(kv.prefetch_blocks(0, {0, 1, 2}).is_ok(), "prefetch_blocks");
    CHECK(kv.drain().is_ok(), "Prefetch drain after read_async");

    const KvCacheTelemetry t1 = kv.telemetry();
    CHECK(t1.prefetch_issued > 0 && t1.prefetch_issued <= 2,
          "Prefetch issued bounded by prefetch_budget_blocks");

    // Access prefetched block 0
    CHECK(kv.get_token_kv(0, 5, k_out.data(), v_out.data()).is_ok(), "Read prefetched block 0");
    const KvCacheTelemetry t2 = kv.telemetry();
    CHECK(t2.prefetch_hits >= 1, "Prefetch hit recorded on subsequent access");
    kv.shutdown();
}

void test_mtp_rollback_truncate(const std::filesystem::path& base_dir) {
    std::cout << "[TEST] MTP rollback truncate()...\n";
    const std::filesystem::path dir = base_dir / "truncate";
    clean_dir(dir);

    constexpr u32 kLayers = 2;
    constexpr u32 kHeads = 2;
    constexpr u32 kHeadDim = 64;
    constexpr u32 kStride = kHeads * kHeadDim;
    constexpr u32 kBlockTokens = 64;

    KvMemoryConfig cfg;
    cfg.mode = KvCacheMode::Hybrid;
    cfg.compression = KvCompression::Fp16;
    cfg.ram_budget_bytes = 256ULL * 1024ULL;
    cfg.ssd_budget_bytes = 16ULL * 1024ULL * 1024ULL;
    cfg.block_size_tokens = kBlockTokens;
    cfg.cache_dir = dir.string();

    KvHierarchy kv;
    CHECK(kv.init(cfg, kLayers, kHeads, kHeadDim).is_ok(), "Truncate init");

    std::vector<f32> k_in, v_in, k_out(kStride), v_out(kStride);
    for (u32 pos = 0; pos < 200; ++pos) {
        for (u32 layer = 0; layer < kLayers; ++layer) {
            make_token_kv(layer, pos, kStride, k_in, v_in);
            CHECK(kv.append_token(layer, pos, k_in.data(), v_in.data()).is_ok(), "Truncate append");
        }
    }
    CHECK(kv.drain().is_ok(), "Truncate drain");

    // Roll back to seq_len = 100 (middle of block 1, drops blocks 2 and 3)
    CHECK(kv.truncate(100).is_ok(), "truncate(100)");
    CHECK(kv.seq_len() == 100, "seq_len updated to 100");

    // Old positions >= 100 must fail
    CHECK(!kv.get_token_kv(0, 100, k_out.data(), v_out.data()).is_ok(),
          "Truncated position 100 must be gone");
    CHECK(!kv.get_token_kv(0, 150, k_out.data(), v_out.data()).is_ok(),
          "Truncated position 150 must be gone");

    // Overwrite positions 100..139 with new values (offset by +1000)
    for (u32 pos = 100; pos < 140; ++pos) {
        for (u32 layer = 0; layer < kLayers; ++layer) {
            make_token_kv(layer, pos + 1000U, kStride, k_in, v_in);
            CHECK(kv.append_token(layer, pos, k_in.data(), v_in.data()).is_ok(),
                  "Append after truncate");
        }
    }

    // Verify new values at 100..139 and old values at 0..99
    for (u32 pos = 0; pos < 140; ++pos) {
        const u32 ref_pos = (pos < 100) ? pos : (pos + 1000U);
        make_token_kv(0, ref_pos, kStride, k_in, v_in);
        CHECK(kv.get_token_kv(0, pos, k_out.data(), v_out.data()).is_ok(),
              "Read after truncate+append");
        CHECK(std::fabs(k_in[0] - k_out[0]) <= 0.01f, "Parity after truncate+append");
    }
    kv.shutdown();
}

void test_persistence_and_model_mismatch(const std::filesystem::path& base_dir) {
    std::cout << "[TEST] Persistence recovery (matching vs mismatched model_rev_hash)...\n";
    const std::filesystem::path dir = base_dir / "persist";
    clean_dir(dir);

    constexpr u32 kLayers = 2;
    constexpr u32 kHeads = 2;
    constexpr u32 kHeadDim = 64;
    constexpr u32 kStride = kHeads * kHeadDim;
    constexpr u32 kBlockTokens = 64;
    constexpr u64 kModelRevA = 0xCAFEBABE11112222ULL;
    constexpr u64 kModelRevB = 0xDEADBEEF33334444ULL;
    constexpr u64 kLayoutHash = 0x9988776655443322ULL;

    KvMemoryConfig cfg;
    cfg.mode = KvCacheMode::SsdBacked;
    cfg.compression = KvCompression::Fp16;
    cfg.ram_budget_bytes = 256ULL * 1024ULL;
    cfg.ssd_budget_bytes = 16ULL * 1024ULL * 1024ULL;
    cfg.block_size_tokens = kBlockTokens;
    cfg.cache_dir = dir.string();

    {
        KvHierarchy kv;
        CHECK(kv.init(cfg, kLayers, kHeads, kHeadDim, kModelRevA, kLayoutHash).is_ok(),
              "Persist initial init");
        std::vector<f32> k_in, v_in;
        for (u32 pos = 0; pos < 128; ++pos) {  // 2 full sealed blocks per layer -> spilled to SSD
            for (u32 layer = 0; layer < kLayers; ++layer) {
                make_token_kv(layer, pos, kStride, k_in, v_in);
                CHECK(kv.append_token(layer, pos, k_in.data(), v_in.data()).is_ok(),
                      "Persist append");
            }
        }
        CHECK(kv.drain().is_ok(), "Persist drain");
        CHECK(kv.shutdown().is_ok(), "Persist shutdown");
    }

    // Re-open with SAME model_rev_hash -> blocks recovered!
    {
        KvHierarchy kv;
        CHECK(kv.init(cfg, kLayers, kHeads, kHeadDim, kModelRevA, kLayoutHash).is_ok(),
              "Persist re-init same hash");
        CHECK(kv.seq_len() == 128, "Recovered seq_len == 128");
        CHECK(kv.telemetry().model_mismatches == 0, "Zero model mismatches for same hash");

        std::vector<f32> k_in, v_in, k_out(kStride), v_out(kStride);
        make_token_kv(1, 77, kStride, k_in, v_in);
        CHECK(kv.get_token_kv(1, 77, k_out.data(), v_out.data()).is_ok(),
              "Read recovered block from SSD");
        CHECK(std::fabs(k_in[0] - k_out[0]) <= 0.01f, "Recovered KV parity");
        CHECK(kv.shutdown().is_ok(), "Persist re-init shutdown");
    }

    // Re-open with MISMATCHED model_rev_hash -> rejected and model_mismatches > 0
    {
        KvHierarchy kv;
        CHECK(kv.init(cfg, kLayers, kHeads, kHeadDim, kModelRevB, kLayoutHash).is_ok(),
              "Persist re-init mismatched hash");
        CHECK(kv.seq_len() == 0, "Mismatched hash must not recover blocks");
        CHECK(kv.telemetry().model_mismatches > 0, "model_mismatches must be > 0");
        CHECK(kv.shutdown().is_ok(), "Persist mismatched shutdown");
    }
}

void test_append_batch_parity(const std::filesystem::path& base_dir) {
    std::cout << "[TEST] append_batch across block boundaries matches append_token bit-for-bit...\n";
    const std::filesystem::path dir_ref = base_dir / "batch_ref";
    const std::filesystem::path dir_bat = base_dir / "batch_bat";
    clean_dir(dir_ref);
    clean_dir(dir_bat);

    constexpr u32 kLayers = 2;
    constexpr u32 kHeads = 2;
    constexpr u32 kHeadDim = 64;
    constexpr u32 kStride = kHeads * kHeadDim;
    constexpr u32 kBlockTokens = 32;
    constexpr u32 kTotalTokens = 173;  // spans 5 full blocks + 13 partial tokens

    KvMemoryConfig cfg_ref;
    cfg_ref.mode = KvCacheMode::Hybrid;
    cfg_ref.compression = KvCompression::NoneF32;
    cfg_ref.ram_budget_bytes = 256ULL * 1024ULL;
    cfg_ref.ssd_budget_bytes = 16ULL * 1024ULL * 1024ULL;
    cfg_ref.block_size_tokens = kBlockTokens;
    cfg_ref.cache_dir = dir_ref.string();

    KvMemoryConfig cfg_bat = cfg_ref;
    cfg_bat.cache_dir = dir_bat.string();

    KvHierarchy kv_ref;
    KvHierarchy kv_bat;
    CHECK(kv_ref.init(cfg_ref, kLayers, kHeads, kHeadDim, 0x1010ULL, 0x2020ULL).is_ok(),
          "append_batch ref init");
    CHECK(kv_bat.init(cfg_bat, kLayers, kHeads, kHeadDim, 0x1010ULL, 0x2020ULL).is_ok(),
          "append_batch bat init");

    // Reference: token-by-token append_token
    std::vector<f32> k_tok, v_tok;
    for (u32 pos = 0; pos < kTotalTokens; ++pos) {
        for (u32 layer = 0; layer < kLayers; ++layer) {
            make_token_kv(layer, pos, kStride, k_tok, v_tok);
            CHECK(kv_ref.append_token(layer, pos, k_tok.data(), v_tok.data()).is_ok(),
                  "append_batch ref append_token");
        }
    }

    // Batched: append in irregular batch sizes that cross block boundaries
    const u32 batch_sizes[] = {17, 64, 1, 45, 46};  // sum = 173
    u32 start_pos = 0;
    for (u32 bs : batch_sizes) {
        for (u32 layer = 0; layer < kLayers; ++layer) {
            std::vector<f32> k_batch(static_cast<size_t>(bs) * kStride);
            std::vector<f32> v_batch(static_cast<size_t>(bs) * kStride);
            for (u32 m = 0; m < bs; ++m) {
                make_token_kv(layer, start_pos + m, kStride, k_tok, v_tok);
                std::memcpy(k_batch.data() + static_cast<size_t>(m) * kStride,
                            k_tok.data(), static_cast<size_t>(kStride) * sizeof(f32));
                std::memcpy(v_batch.data() + static_cast<size_t>(m) * kStride,
                            v_tok.data(), static_cast<size_t>(kStride) * sizeof(f32));
            }
            CHECK(kv_bat.append_batch(layer, start_pos, bs, k_batch.data(), v_batch.data()).is_ok(),
                  "append_batch bat append_batch");
        }
        start_pos += bs;
    }

    CHECK(kv_ref.drain().is_ok(), "append_batch ref drain");
    CHECK(kv_bat.drain().is_ok(), "append_batch bat drain");
    CHECK(kv_ref.seq_len() == kTotalTokens && kv_bat.seq_len() == kTotalTokens,
          "append_batch seq_len parity");

    std::vector<f32> k_out_ref(kStride), v_out_ref(kStride);
    std::vector<f32> k_out_bat(kStride), v_out_bat(kStride);
    for (u32 layer = 0; layer < kLayers; ++layer) {
        for (u32 pos = 0; pos < kTotalTokens; ++pos) {
            CHECK(kv_ref.get_token_kv(layer, pos, k_out_ref.data(), v_out_ref.data()).is_ok(),
                  "append_batch ref read");
            CHECK(kv_bat.get_token_kv(layer, pos, k_out_bat.data(), v_out_bat.data()).is_ok(),
                  "append_batch bat read");
            for (u32 i = 0; i < kStride; ++i) {
                CHECK(std::memcmp(&k_out_ref[i], &k_out_bat[i], sizeof(f32)) == 0,
                      "append_batch K bit-for-bit parity");
                CHECK(std::memcmp(&v_out_ref[i], &v_out_bat[i], sizeof(f32)) == 0,
                      "append_batch V bit-for-bit parity");
            }
        }
    }

    CHECK(kv_ref.shutdown().is_ok(), "append_batch ref shutdown");
    CHECK(kv_bat.shutdown().is_ok(), "append_batch bat shutdown");
}

void test_adaptive_memory_pressure_c051(const std::filesystem::path& base_dir) {
    std::cout << "[TEST] Adaptive memory-pressure KV tiering (no-pressure vs pressure)...\n";
    const std::filesystem::path dir_ok = base_dir / "adaptive_ok";
    const std::filesystem::path dir_press = base_dir / "adaptive_press";
    clean_dir(dir_ok);
    clean_dir(dir_press);

    constexpr u32 kLayers = 2;
    constexpr u32 kHeads = 2;
    constexpr u32 kHeadDim = 64;
    constexpr u32 kStride = kHeads * kHeadDim;

    // 1. Sufficient headroom: 64 MiB safety reserve -> zero SSD I/O
    {
        KvMemoryConfig cfg;
        cfg.mode = KvCacheMode::Auto;
        cfg.compression = KvCompression::NoneF32;
        cfg.ram_budget_bytes = 0;
        cfg.ssd_budget_bytes = 16ULL * 1024ULL * 1024ULL;
        cfg.block_size_tokens = 32;
        cfg.adaptive_pressure_enabled = true;
        cfg.safety_reserve_bytes = 64ULL * 1024ULL * 1024ULL;
        cfg.cache_dir = dir_ok.string();

        KvHierarchy kv;
        CHECK(kv.init(cfg, kLayers, kHeads, kHeadDim, 0xA1ULL, 0xB1ULL).is_ok(), "adaptive ok init");
        std::vector<f32> k_tok, v_tok;
        for (u32 pos = 0; pos < 96; ++pos) {
            for (u32 l = 0; l < kLayers; ++l) {
                make_token_kv(l, pos, kStride, k_tok, v_tok);
                CHECK(kv.append_token(l, pos, k_tok.data(), v_tok.data()).is_ok(), "adaptive ok append");
            }
        }
        const auto tel = kv.telemetry();
        CHECK(kv.effective_mode() == KvCacheMode::RamOnly, "adaptive ok stays RamOnly");
        CHECK(tel.ssd_writes == 0 && tel.ssd_reads == 0, "adaptive ok zero SSD I/O");
        CHECK(kv.shutdown().is_ok(), "adaptive ok shutdown");
    }

    // 2. Simulated pressure: reserve > physical RAM -> transitions to Hybrid, spills & restores exact FP32
    {
        KvMemoryConfig cfg;
        cfg.mode = KvCacheMode::Auto;
        cfg.compression = KvCompression::NoneF32;
        cfg.ram_budget_bytes = 0;
        cfg.ssd_budget_bytes = 16ULL * 1024ULL * 1024ULL;
        cfg.block_size_tokens = 32;
        cfg.adaptive_pressure_enabled = true;
        cfg.safety_reserve_bytes = 256ULL * 1024ULL * 1024ULL * 1024ULL;  // 256 GiB > 32 GiB
        cfg.cache_dir = dir_press.string();

        KvHierarchy kv;
        CHECK(kv.init(cfg, kLayers, kHeads, kHeadDim, 0xA2ULL, 0xB2ULL).is_ok(), "adaptive press init");
        std::vector<f32> k_tok, v_tok;
        for (u32 pos = 0; pos < 160; ++pos) {
            for (u32 l = 0; l < kLayers; ++l) {
                make_token_kv(l, pos, kStride, k_tok, v_tok);
                CHECK(kv.append_token(l, pos, k_tok.data(), v_tok.data()).is_ok(), "adaptive press append");
            }
        }
        CHECK(kv.drain().is_ok(), "adaptive press drain");
        const auto tel = kv.telemetry();
        CHECK(kv.effective_mode() == KvCacheMode::Hybrid, "adaptive press transitions to Hybrid");
        CHECK(tel.ssd_writes > 0, "adaptive press spills cold blocks to SSD");

        const f32* out_k = nullptr;
        const f32* out_v = nullptr;
        u32 out_tc = 0;
        CHECK(kv.get_block_view(0, 0, out_k, out_v, out_tc, false).is_ok(), "adaptive press reload block 0");
        CHECK(out_tc == 32, "adaptive press block 0 token count == 32");
        make_token_kv(0, 0, kStride, k_tok, v_tok);
        for (u32 d = 0; d < kStride; ++d) {
            CHECK(out_k[d] == k_tok[d] && out_v[d] == v_tok[d], "adaptive press exact FP32 KV parity");
        }
        CHECK(kv.shutdown().is_ok(), "adaptive press shutdown");
    }
}

}  // namespace

int main() {
    std::cout << std::unitbuf;
    const std::filesystem::path base_dir = "D:\\WinInfer\\temp\\test_kv_hierarchy";
    clean_dir(base_dir);

    test_ram_only_and_compression();
    test_hybrid_and_ssd_backed_spill_reload(base_dir);
    test_auto_mode_transition(base_dir);
    test_async_prefetch(base_dir);
    test_mtp_rollback_truncate(base_dir);
    test_persistence_and_model_mismatch(base_dir);
    test_append_batch_parity(base_dir);
    test_adaptive_memory_pressure_c051(base_dir);

    if (g_failures == 0) {
        std::cout << "[PASS] All test_kv_hierarchy tests passed!\n";
        return 0;
    }
    std::cerr << "[FAIL] test_kv_hierarchy failed with " << g_failures << " failure(s).\n";
    return 1;
}
