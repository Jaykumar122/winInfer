// WinInfer CLI Entrypoint
// Owner: Agent A (Architecture and Integration)

#include "serve_cmd.hpp"
#include "wininfer/core/status.hpp"
#include "wininfer/diagnostics/hardware_info.hpp"
#include "wininfer/diagnostics/logger.hpp"
#include "wininfer/gguf/gguf_parser.hpp"
#include "wininfer/quant/quant_types.hpp"
#include "wininfer/runtime/qwen4_engine.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <string>
#include <string_view>
#include <vector>

namespace {

void print_usage() {
    std::cout << "WinInfer v0.1.0 - Independent Windows-Native Qwen4 Inference Runtime\n"
              << "Usage:\n"
              << "  wininfer_cli sysinfo\n"
              << "  wininfer_cli caps\n"
              << "  wininfer_cli inspect-gguf [--tensors] <path> [shard2 ...]\n"
              << "  wininfer_cli run --model <shard1> [--model <shard2> ...] --prompt <text> [options]\n\n"
              << "Run options:\n"
              << "  --max-tokens <N>                 Maximum tokens to generate (default: 32)\n"
              << "  --max-seq <tokens>               Maximum context sequence length (default: 4096)\n"
              << "  --threads <T>                    CPU worker threads (default: 6)\n"
              << "  --repeat <N>                     Repeat generation N times\n"
              << "  --sample                         Enable sampling (default: greedy)\n"
              << "  --kv-cache-mode <mode>           KV mode: ram-only | ssd-backed | hybrid | auto\n"
              << "  --kv-cache-budget <MB>           Default KV RAM budget in MB (if --kv-ram-budget unset)\n"
              << "  --kv-ram-budget <MB>             KV RAM tier budget in MB\n"
              << "  --kv-vram-budget <MB>            KV VRAM staging budget in MB\n"
              << "  --kv-ssd-budget <MB>             KV SSD tier budget in MB\n"
              << "  --kv-block-size <tokens>         KV block size in tokens (16..1024, default: 64)\n"
              << "  --kv-prefetch / --no-kv-prefetch Enable/disable KV block prefetching\n"
              << "  --kv-prefetch-budget <blocks>    Max KV blocks per prefetch batch (default: 8)\n"
              << "  --kv-compression <type>          KV compression: none | fp16 | int8\n"
              << "  --kv-stats                       Print KV Cache Hierarchy telemetry\n"
              << "  --kv-cache-directory <path>      KV SSD cache directory (must be under D:\\WinInfer\\)\n"
              << "  --prefill-mode <mode>            Prefill mode: sequential | batched | parallel | hybrid | auto\n"
              << "  --prefill-batch-size <N>         Prefill chunk batch size (alias: --prefill-batch)\n"
              << "  --prefill-threads <N>            Worker threads during prefill (0 = use --threads)\n"
              << "  --prefill-gpu-budget <MB>        GPU VRAM budget in MB (if > 0)\n"
              << "  --prefill-kv-precision <type>    Prefill KV precision: none | fp16 | int8\n"
              << "  --prefill-stats                  Print prefill stage breakdown timings\n"
              << "  --indexer-backend <mode>         Indexer backend: reference | avx2 | cuda | auto\n"
              << "  --indexer-tile-size <N>          Indexer tile size (default: 64)\n"
              << "  --indexer-batch-size <N>         Indexer batch size (default: 32)\n"
              << "  --indexer-gpu-budget <MB>        Indexer GPU VRAM budget in MB (default: 64)\n"
              << "  --indexer-threads <N>            Indexer worker threads (0 = use --threads)\n"
              << "  --indexer-stats                  Print indexer & PLE telemetry\n"
              << "  --ple-prefetch / --no-ple-prefetch Enable/disable PLE prefetch\n"
              << "  --ple-ram-budget <MB>            PLE RAM cache budget in MB (default: 256)\n"
              << "  --ple-batch-size <N>             PLE batch size (default: 32)\n"
              << "  --moe-backend <mode>             MoE backend: reference | cpu | cuda | auto\n"
              << "  --moe-stats                      Print MoE batch telemetry\n"
              << "  --deltanet-backend <mode>        DeltaNet backend: sequential | chunked | auto\n"
              << "  --deltanet-chunk-size <N>        DeltaNet chunk size (1..32, default: 16)\n"
              << "  --deltanet-stats                 Print DeltaNet batch telemetry\n";
}

bool validate_kv_cache_dir(const std::string& raw_path, std::string& out_normalized) {
    if (raw_path.empty()) {
        return false;
    }
    std::error_code ec;
    std::filesystem::path abs_p = std::filesystem::absolute(std::filesystem::path(raw_path), ec).lexically_normal();
    if (ec) {
        return false;
    }
    std::filesystem::path canon = std::filesystem::weakly_canonical(abs_p, ec);
    if (!ec) {
        abs_p = canon.lexically_normal();
    }
    std::string lower = abs_p.generic_string();
    for (char& c : lower) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    constexpr std::string_view kAllowedPrefix = "d:/wininfer/";
    constexpr std::string_view kAllowedRoot = "d:/wininfer";
    if (lower != kAllowedRoot &&
        (lower.size() < kAllowedPrefix.size() || lower.compare(0, kAllowedPrefix.size(), kAllowedPrefix) != 0)) {
        return false;
    }
    out_normalized = abs_p.string();
    return true;
}

const char* kv_mode_name(wininfer::kv::KvCacheMode mode) {
    switch (mode) {
        case wininfer::kv::KvCacheMode::RamOnly: return "ram-only";
        case wininfer::kv::KvCacheMode::SsdBacked: return "ssd-backed";
        case wininfer::kv::KvCacheMode::Hybrid: return "hybrid";
        case wininfer::kv::KvCacheMode::Auto: return "auto";
    }
    return "unknown";
}

int cmd_inspect_gguf(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "Usage: wininfer_cli inspect-gguf [--tensors] <shard1.gguf> [shard2.gguf ...]\n";
        return 1;
    }
    std::vector<std::filesystem::path> paths;
    bool list_tensors = false;
    for (int i = 2; i < argc; ++i) {
        if (std::string_view(argv[i]) == "--tensors") {
            list_tensors = true;
        } else {
            paths.emplace_back(argv[i]);
        }
    }
    auto res = wininfer::GgufModelSet::open(paths);
    if (!res.is_ok()) {
        std::cerr << "Error opening GGUF: " << res.status().to_string() << "\n";
        return 1;
    }
    const auto& ms = res.value();
    std::cout << "Shards: " << ms.shards().size()
              << " | Total tensors: " << ms.tensors().size() << "\n";
    for (size_t i = 0; i < ms.shards().size(); ++i) {
        const auto& sh = ms.shards()[i];
        std::cout << "  Shard[" << i << "]: version=" << sh.version()
                  << " kv=" << sh.metadata().size()
                  << " tensors=" << sh.tensors().size()
                  << " align=" << sh.alignment()
                  << " size=" << sh.file_size() << " B\n";
    }
    std::cout << "\n--- Metadata Keys (Shard 0, sorted) ---\n";
    if (!ms.shards().empty()) {
        std::vector<std::string> keys;
        keys.reserve(ms.shards()[0].metadata().size());
        for (const auto& [k, _] : ms.shards()[0].metadata()) {
            keys.push_back(k);
        }
        std::sort(keys.begin(), keys.end());
        for (const auto& k : keys) {
            const auto& v = ms.shards()[0].metadata().at(k);
            std::cout << "  " << k;
            if (const auto* arr = v.as_array()) {
                std::cout << " = [array len=" << arr->elements.size() << "]";
            } else if (const auto* s = v.as_string()) {
                std::cout << " = \"" << (s->size() > 80 ? s->substr(0, 80) + "..." : *s) << "\"";
            } else if (auto u = v.as_uint()) {
                std::cout << " = " << *u;
            } else if (auto iv = v.as_int()) {
                std::cout << " = " << *iv;
            } else if (auto f = v.as_float()) {
                std::cout << " = " << *f;
            } else if (auto b = v.as_bool()) {
                std::cout << " = " << (*b ? "true" : "false");
            }
            std::cout << "\n";
        }
    }

    if (!ms.tensors().empty()) {
        std::map<wininfer::u32, wininfer::u64> type_counts;
        std::map<wininfer::u32, wininfer::u64> type_bytes;
        for (const auto& info : ms.tensors()) {
            const auto t = static_cast<wininfer::u32>(info.type);
            type_counts[t] += 1;
            type_bytes[t] += info.byte_size;
        }
        std::cout << "\n--- Tensor Type Summary ---\n";
        for (const auto& [t, cnt] : type_counts) {
            std::cout << "  type_id=" << t
                      << ": count=" << cnt
                      << " bytes=" << type_bytes[t] << "\n";
        }
        if (list_tensors) {
            std::cout << "\n--- Tensors (all) ---\n";
            for (const auto& info : ms.tensors()) {
                std::cout << "  [s" << info.shard_index << "] " << info.name
                          << " type=" << static_cast<wininfer::u32>(info.type)
                          << " dims=[";
                for (wininfer::u32 d = 0; d < info.n_dims; ++d) {
                    std::cout << (d ? "," : "") << info.dims[d];
                }
                std::cout << "] bytes=" << info.byte_size
                          << " off=" << info.absolute_offset << "\n";
            }
        }
    }
    return 0;
}

int cmd_run(int argc, char** argv) {
    std::vector<std::filesystem::path> shards;
    std::string prompt = "What is 2 + 2? Answer concisely.";
    wininfer::u32 max_tokens = 32;
    wininfer::u32 threads = 6;
    wininfer::u32 repeats = 1;
    bool greedy = true;
    wininfer::runtime::EngineConfig cfg;
    bool kv_ram_budget_explicit = false;
    bool has_kv_cache_budget = false;
    wininfer::u64 kv_cache_budget_mb = 0;
    bool arg_error = false;

    auto match_val = [&](int& idx, std::string_view flag, std::string_view& out_val) -> bool {
        const std::string_view cur(argv[idx]);
        if (cur == flag) {
            if (idx + 1 >= argc) {
                std::cerr << "Error: missing value for " << flag << "\n";
                arg_error = true;
                return false;
            }
            out_val = argv[++idx];
            return true;
        }
        if (cur.size() > flag.size() && cur.substr(0, flag.size()) == flag && cur[flag.size()] == '=') {
            out_val = cur.substr(flag.size() + 1);
            return true;
        }
        return false;
    };

    for (int i = 2; i < argc; ++i) {
        std::string_view arg(argv[i]);
        std::string_view val;
        if (arg == "--help" || arg == "-h") {
            print_usage();
            return 0;
        } else if (arg == "--model" && i + 1 < argc) {
            shards.emplace_back(argv[++i]);
        } else if (arg == "--prompt" && i + 1 < argc) {
            prompt = argv[++i];
        } else if (match_val(i, "--prompt-file", val)) {
            std::ifstream pf(std::string(val), std::ios::binary);
            if (!pf) {
                std::cerr << "Error: cannot open --prompt-file '" << val << "'\n";
                return 1;
            }
            prompt.assign((std::istreambuf_iterator<char>(pf)), std::istreambuf_iterator<char>());
        } else if (arg == "--max-tokens" && i + 1 < argc) {
            max_tokens = static_cast<wininfer::u32>(std::stoul(argv[++i]));
        } else if (arg == "--threads" && i + 1 < argc) {
            threads = static_cast<wininfer::u32>(std::stoul(argv[++i]));
        } else if (arg == "--repeat" && i + 1 < argc) {
            repeats = static_cast<wininfer::u32>(std::stoul(argv[++i]));
        } else if (arg == "--sample") {
            greedy = false;
        } else if (match_val(i, "--kv-cache-mode", val)) {
            if (val == "ram-only") cfg.kv_config.mode = wininfer::kv::KvCacheMode::RamOnly;
            else if (val == "ssd-backed") cfg.kv_config.mode = wininfer::kv::KvCacheMode::SsdBacked;
            else if (val == "hybrid") cfg.kv_config.mode = wininfer::kv::KvCacheMode::Hybrid;
            else if (val == "auto") cfg.kv_config.mode = wininfer::kv::KvCacheMode::Auto;
            else {
                std::cerr << "Error: invalid --kv-cache-mode '" << val
                          << "' (expected ram-only|ssd-backed|hybrid|auto)\n";
                return 1;
            }
        } else if (match_val(i, "--kv-cache-budget", val)) {
            kv_cache_budget_mb = static_cast<wininfer::u64>(std::stoull(std::string(val)));
            has_kv_cache_budget = true;
        } else if (match_val(i, "--kv-ram-budget", val)) {
            cfg.kv_config.ram_budget_bytes = static_cast<wininfer::u64>(std::stoull(std::string(val))) * 1024ULL * 1024ULL;
            kv_ram_budget_explicit = true;
        } else if (match_val(i, "--kv-vram-budget", val)) {
            cfg.kv_config.vram_budget_bytes = static_cast<wininfer::u64>(std::stoull(std::string(val))) * 1024ULL * 1024ULL;
        } else if (match_val(i, "--kv-ssd-budget", val)) {
            cfg.kv_config.ssd_budget_bytes = static_cast<wininfer::u64>(std::stoull(std::string(val))) * 1024ULL * 1024ULL;
        } else if (match_val(i, "--kv-block-size", val)) {
            const wininfer::u64 bs = static_cast<wininfer::u64>(std::stoull(std::string(val)));
            if (bs < 16ULL || bs > 1024ULL) {
                std::cerr << "Error: --kv-block-size must be between 16 and 1024 (got " << bs << ")\n";
                return 1;
            }
            cfg.kv_config.block_size_tokens = static_cast<wininfer::u32>(bs);
        } else if (arg == "--kv-prefetch") {
            cfg.kv_config.prefetch_enabled = true;
        } else if (arg == "--no-kv-prefetch") {
            cfg.kv_config.prefetch_enabled = false;
        } else if (match_val(i, "--kv-prefetch-budget", val)) {
            cfg.kv_config.prefetch_budget_blocks = static_cast<wininfer::u32>(std::stoul(std::string(val)));
        } else if (match_val(i, "--kv-compression", val)) {
            if (val == "none") cfg.kv_config.compression = wininfer::kv::KvCompression::NoneF32;
            else if (val == "fp16") cfg.kv_config.compression = wininfer::kv::KvCompression::Fp16;
            else if (val == "int8") cfg.kv_config.compression = wininfer::kv::KvCompression::Int8;
            else {
                std::cerr << "Error: invalid --kv-compression '" << val << "' (expected none|fp16|int8)\n";
                return 1;
            }
        } else if (arg == "--kv-stats") {
            cfg.kv_config.stats_enabled = true;
        } else if (match_val(i, "--kv-cache-directory", val)) {
            std::string normalized;
            if (!validate_kv_cache_dir(std::string(val), normalized)) {
                std::cerr << "Error: --kv-cache-directory must be under D:\\WinInfer\\ (rejected: " << val << ")\n";
                return 1;
            }
            cfg.kv_config.cache_dir = normalized;
        } else if (match_val(i, "--max-seq", val)) {
            cfg.max_seq_len = static_cast<wininfer::u32>(std::stoul(std::string(val)));
        } else if (match_val(i, "--prefill-mode", val)) {
            if (val == "sequential") cfg.prefill_mode = wininfer::runtime::PrefillMode::Sequential;
            else if (val == "batched") cfg.prefill_mode = wininfer::runtime::PrefillMode::Batched;
            else if (val == "parallel") cfg.prefill_mode = wininfer::runtime::PrefillMode::Parallel;
            else if (val == "hybrid") cfg.prefill_mode = wininfer::runtime::PrefillMode::Hybrid;
            else if (val == "auto") cfg.prefill_mode = wininfer::runtime::PrefillMode::Auto;
            else {
                std::cerr << "Error: invalid --prefill-mode '" << val
                          << "' (expected sequential|batched|parallel|hybrid|auto)\n";
                return 1;
            }
        } else if (match_val(i, "--prefill-batch-size", val) || match_val(i, "--prefill-batch", val)) {
            cfg.prefill_batch_size = static_cast<wininfer::u32>(std::stoul(std::string(val)));
            cfg.prefill_batch_explicit = true;
        } else if (match_val(i, "--prefill-threads", val)) {
            cfg.prefill_threads = static_cast<wininfer::u32>(std::stoul(std::string(val)));
        } else if (match_val(i, "--prefill-gpu-budget", val)) {
            const wininfer::u64 budget_mb = static_cast<wininfer::u64>(std::stoull(std::string(val)));
            if (budget_mb > 0) {
                cfg.gpu_vram_budget_mb = budget_mb;
            }
        } else if (match_val(i, "--prefill-kv-precision", val)) {
            if (val == "none") cfg.kv_config.compression = wininfer::kv::KvCompression::NoneF32;
            else if (val == "fp16") cfg.kv_config.compression = wininfer::kv::KvCompression::Fp16;
            else if (val == "int8") cfg.kv_config.compression = wininfer::kv::KvCompression::Int8;
            else {
                std::cerr << "Error: invalid --prefill-kv-precision '" << val
                          << "' (expected none|fp16|int8)\n";
                return 1;
            }
        } else if (arg == "--prefill-stats") {
            cfg.prefill_stats = true;
        } else if (match_val(i, "--indexer-backend", val)) {
            if (val == "reference") cfg.indexer_config.backend = wininfer::attention::IndexerBackend::Reference;
            else if (val == "avx2") cfg.indexer_config.backend = wininfer::attention::IndexerBackend::Avx2;
            else if (val == "cuda") cfg.indexer_config.backend = wininfer::attention::IndexerBackend::Cuda;
            else if (val == "auto") cfg.indexer_config.backend = wininfer::attention::IndexerBackend::Auto;
            else {
                std::cerr << "Error: invalid --indexer-backend '" << val
                          << "' (expected reference|avx2|cuda|auto)\n";
                return 1;
            }
        } else if (match_val(i, "--indexer-tile-size", val)) {
            cfg.indexer_config.tile_size = static_cast<wininfer::u32>(std::stoul(std::string(val)));
        } else if (match_val(i, "--indexer-batch-size", val)) {
            cfg.indexer_config.batch_size = static_cast<wininfer::u32>(std::stoul(std::string(val)));
        } else if (match_val(i, "--indexer-gpu-budget", val)) {
            cfg.indexer_config.gpu_budget_mb = static_cast<wininfer::u64>(std::stoull(std::string(val)));
        } else if (match_val(i, "--indexer-threads", val)) {
            cfg.indexer_config.threads = static_cast<wininfer::u32>(std::stoul(std::string(val)));
        } else if (arg == "--indexer-stats") {
            cfg.indexer_config.stats_enabled = true;
        } else if (arg == "--ple-prefetch") {
            cfg.ple_prefetch = true;
        } else if (arg == "--no-ple-prefetch") {
            cfg.ple_prefetch = false;
        } else if (match_val(i, "--ple-ram-budget", val)) {
            cfg.ple_cache_bytes = static_cast<wininfer::u64>(std::stoull(std::string(val))) * 1024ULL * 1024ULL;
        } else if (match_val(i, "--ple-batch-size", val)) {
            cfg.ple_batch_size = static_cast<wininfer::u32>(std::stoul(std::string(val)));
        } else if (match_val(i, "--moe-backend", val)) {
            if (val == "reference") cfg.moe_backend = wininfer::moe::MoeBackend::Reference;
            else if (val == "cpu") cfg.moe_backend = wininfer::moe::MoeBackend::CpuBatched;
            else if (val == "cuda") cfg.moe_backend = wininfer::moe::MoeBackend::Cuda;
            else if (val == "auto") cfg.moe_backend = wininfer::moe::MoeBackend::Auto;
            else {
                std::cerr << "Error: invalid --moe-backend '" << val
                          << "' (expected reference|cpu|cuda|auto)\n";
                return 1;
            }
        } else if (arg == "--moe-stats") {
            cfg.moe_stats = true;
        } else if (match_val(i, "--deltanet-backend", val)) {
            if (val == "sequential") cfg.deltanet_backend = wininfer::recurrent::DeltaNetBackend::Sequential;
            else if (val == "chunked") cfg.deltanet_backend = wininfer::recurrent::DeltaNetBackend::Chunked;
            else if (val == "auto") cfg.deltanet_backend = wininfer::recurrent::DeltaNetBackend::Auto;
            else {
                std::cerr << "Error: invalid --deltanet-backend '" << val
                          << "' (expected sequential|chunked|auto)\n";
                return 1;
            }
        } else if (match_val(i, "--deltanet-chunk-size", val)) {
            const wininfer::u32 cs = static_cast<wininfer::u32>(std::stoul(std::string(val)));
            if (cs < 1u || cs > 32u) {
                std::cerr << "Error: --deltanet-chunk-size must be between 1 and 32 (got " << cs << ")\n";
                return 1;
            }
            cfg.deltanet_chunk_size = cs;
        } else if (arg == "--deltanet-stats") {
            cfg.deltanet_stats = true;
        } else if (match_val(i, "--gemm-backend", val)) {
            if (val == "reference") cfg.gemm_config.backend = wininfer::cpu::GemmBackend::Reference;
            else if (val == "avx2") cfg.gemm_config.backend = wininfer::cpu::GemmBackend::Avx2;
            else if (val == "tiled4x4") cfg.gemm_config.backend = wininfer::cpu::GemmBackend::Tiled4x4;
            else if (val == "tiled4x8") cfg.gemm_config.backend = wininfer::cpu::GemmBackend::Tiled4x8;
            else if (val == "tiled4x16") cfg.gemm_config.backend = wininfer::cpu::GemmBackend::Tiled4x16;
            else if (val == "q8int") cfg.gemm_config.backend = wininfer::cpu::GemmBackend::Q8_0Int;
            else if (val == "auto") cfg.gemm_config.backend = wininfer::cpu::GemmBackend::Auto;
            else {
                std::cerr << "Error: invalid --gemm-backend '" << val
                          << "' (expected reference|avx2|tiled4x4|tiled4x8|tiled4x16|auto)\n";
                return 1;
            }
        } else if (match_val(i, "--gemm-prefetch", val)) {
            if (val == "none") cfg.gemm_config.prefetch = wininfer::cpu::PrefetchPolicy::None;
            else if (val == "conservative") cfg.gemm_config.prefetch = wininfer::cpu::PrefetchPolicy::Conservative;
            else if (val == "moderate") cfg.gemm_config.prefetch = wininfer::cpu::PrefetchPolicy::Moderate;
            else if (val == "aggressive") cfg.gemm_config.prefetch = wininfer::cpu::PrefetchPolicy::Aggressive;
            else if (val == "auto") cfg.gemm_config.prefetch = wininfer::cpu::PrefetchPolicy::Auto;
            else {
                std::cerr << "Error: invalid --gemm-prefetch '" << val
                          << "' (expected none|conservative|moderate|aggressive|auto)\n";
                return 1;
            }
        } else if (arg == "--gemm-stats") {
            cfg.gemm_config.stats_enabled = true;
        }
        if (arg_error) {
            return 1;
        }
    }
    if (has_kv_cache_budget && !kv_ram_budget_explicit) {
        cfg.kv_config.ram_budget_bytes = kv_cache_budget_mb * 1024ULL * 1024ULL;
    }
    if (shards.empty()) {
        std::cerr << "Usage: wininfer_cli run --model <shard1> [--model <shard2> ...] --prompt <text> [--max-tokens N] [--threads T]\n";
        return 1;
    }

    cfg.num_threads = threads;
    for (int i = 2; i < argc; ++i) {
        const std::string_view a(argv[i]);
        if (a == "--dump-trace") cfg.dump_trace = true;
        if (a == "--raw") cfg.raw_prompt = true;
        if (a == "--profile") cfg.enable_profile = true;
        if (a == "--no-cuda") cfg.enable_cuda = false;
        if (a == "--gpu-vram-mb" && i + 1 < argc) {
            cfg.gpu_vram_budget_mb = static_cast<wininfer::u64>(std::stoull(argv[++i]));
        }
        if (a == "--gpu-residency" && i + 1 < argc) {
            cfg.gpu_residency_policy = argv[++i];
        }
        if (a == "--no-hypercache") cfg.enable_hypercache = false;
        if (a == "--no-pin") cfg.pin_physical_cores = false;
        if (a == "--ple-cache-mb" && i + 1 < argc) {
            cfg.ple_cache_bytes = static_cast<wininfer::u64>(std::stoull(argv[++i])) * 1024ULL * 1024ULL;
        }
        if (a == "--ple-page-kb" && i + 1 < argc) {
            cfg.ple_page_size = static_cast<wininfer::u64>(std::stoull(argv[++i])) * 1024ULL;
        }
        if (a == "--max-seq" && i + 1 < argc) {
            cfg.max_seq_len = static_cast<wininfer::u32>(std::stoul(argv[++i]));
        }
        if (a == "--mtp" && i + 1 < argc) {
            cfg.mtp_model_path = argv[++i];
        }
        if (a == "--mtp-drafts" && i + 1 < argc) {
            cfg.mtp_draft_steps = static_cast<wininfer::u32>(std::stoul(argv[++i]));
        }
        if (a == "--mtp-adaptive") {
            cfg.mtp_adaptive = true;
        }
        if (a == "--mtp-cascade") {
            cfg.mtp_cascade_utility = true;
        }
        if (a == "--dflash2-model" && i + 1 < argc) {
            cfg.dflash2_model_path = argv[++i];
        }
        if (a == "--dflash2-threads" && i + 1 < argc) {
            cfg.dflash2_threads = static_cast<wininfer::u32>(std::stoul(argv[++i]));
        }
        if (a == "--dflash2-speculative") {
            cfg.dflash2_speculative = true;
        }
        if (a == "--dflash2-width" && i + 1 < argc) {
            cfg.dflash2_draft_width = static_cast<wininfer::u32>(std::stoul(argv[++i]));
        }
        if (a == "--routing-stats") {
            cfg.enable_routing_stats = true;
        }
        if (a == "--prefetch-budget" && i + 1 < argc) {
            cfg.predictor_budget = static_cast<wininfer::u32>(std::stoul(argv[++i]));
        }
        if (a == "--prefetch-conf" && i + 1 < argc) {
            cfg.predictor_confidence = std::stof(argv[++i]);
        }
        if (a == "--expert-cache-mb" && i + 1 < argc) {
            cfg.enable_expert_cache = true;
            cfg.expert_cache_mb = static_cast<wininfer::u64>(std::stoull(argv[++i]));
        }
        if (a == "--expert-cache-copy") {
            cfg.expert_cache_copy = true;
        }
        if (a == "--expert-cache-policy" && i + 1 < argc) {
            const std::string_view pol(argv[++i]);
            if (pol == "lru") cfg.expert_cache_policy = wininfer::moe::CachePolicy::LRU;
            else if (pol == "lfu") cfg.expert_cache_policy = wininfer::moe::CachePolicy::LFU;
            else if (pol == "slru") cfg.expert_cache_policy = wininfer::moe::CachePolicy::SLRU;
            else cfg.expert_cache_policy = wininfer::moe::CachePolicy::CostAware;
        }
        if (a == "--memory-stats") {
            cfg.enable_memory_stats = true;
        }
        if (a == "--shared-gpu") {
            cfg.enable_shared_gpu_overlap = true;
        }
        if (a == "--mode" && i + 1 < argc) {
            cfg.runtime_mode = argv[++i];
            if (cfg.runtime_mode == "predictive-prefetch") {
                cfg.enable_expert_predictor = true;
                cfg.enable_routing_stats = true;
            } else if (cfg.runtime_mode == "adaptive-cache") {
                cfg.enable_expert_cache = true;
            } else if (cfg.runtime_mode == "cache-predictive") {
                cfg.enable_expert_cache = true;
                cfg.enable_expert_predictor = true;
                cfg.enable_routing_stats = true;
            } else if (cfg.runtime_mode == "adaptive-execution") {
                cfg.enable_shared_gpu_overlap = true;
            } else if (cfg.runtime_mode == "adaptive-mtp") {
                cfg.mtp_cascade_utility = true;
            } else if (cfg.runtime_mode == "cache-aware-mtp") {
                cfg.enable_expert_cache = true;
                cfg.mtp_adaptive = true;
            } else if (cfg.runtime_mode == "speculative-prefetch") {
                cfg.enable_expert_predictor = true;
                cfg.enable_speculative_prefetch = true;
                cfg.enable_routing_stats = true;
                cfg.mtp_cascade_utility = true;
            } else if (cfg.runtime_mode == "predictive-hybrid") {
                cfg.enable_expert_predictor = true;
                cfg.enable_speculative_prefetch = true;
                cfg.enable_routing_stats = true;
                cfg.mtp_cascade_utility = true;
            } else if (cfg.runtime_mode == "unified-adaptive") {
                cfg.enable_shared_gpu_overlap = true;
                cfg.enable_expert_cache = true;
                cfg.enable_expert_predictor = true;
                cfg.enable_routing_stats = true;
                cfg.mtp_adaptive = true;
            }
        }
    }
    wininfer::runtime::Qwen4Engine engine;

    const auto t0 = std::chrono::steady_clock::now();
    wininfer::Status st = engine.load(shards, cfg);
    const double load_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t0).count();
    if (!st.is_ok()) {
        std::cerr << "Load failed: " << st.to_string() << "\n";
        return 1;
    }
    std::cout << "Loaded Qwen4 model in " << load_ms << " ms\n";

    wininfer::sampler::SamplerConfig sp;
    sp.temperature = greedy ? 0.0f : 0.7f;
    sp.top_k = 20;
    sp.top_p = 0.8f;
    sp.seed = 42;

    wininfer::runtime::GenerationStats stats;
    for (wininfer::u32 rep = 0; rep < repeats; ++rep) {
        if (repeats > 1) {
            std::cout << "=== Run " << (rep + 1) << "/" << repeats << " ===\n";
        }
        std::cout << "Prompt: " << prompt << "\nOutput: " << std::flush;
        auto gen = engine.generate(prompt, max_tokens, sp, stats, [](const std::string& tok) {
            std::cout << tok << std::flush;
        });
        std::cout << "\n\n";
        if (!gen.is_ok()) {
            std::cerr << "Generation failed: " << gen.status().to_string() << "\n";
            return 1;
        }
        std::cout << "--- Stats ---\n"
                  << "  prompt_tokens=" << stats.prompt_tokens
                  << " generated_tokens=" << stats.generated_tokens << "\n"
                  << "  ttft_ms=" << stats.ttft_ms
                  << " prefill_tok_s=" << stats.prefill_tok_per_s
                  << " decode_tok_s=" << stats.decode_tok_per_s << "\n"
                  << "  median_itl_ms=" << stats.median_itl_ms
                  << " p90_itl_ms=" << stats.p90_itl_ms
                  << " p95_itl_ms=" << stats.p95_itl_ms
                  << " p99_itl_ms=" << stats.p99_itl_ms << "\n"
                  << "  ple_hits=" << stats.ple_cache_hits
                  << " ple_misses=" << stats.ple_cache_misses << "\n"
                  << "  peak_ram_mb=" << stats.peak_ram_mb
                  << " peak_vram_mb=" << stats.peak_vram_mb
                  << " cpu_ops=" << stats.cpu_ops
                  << " gpu_ops=" << stats.gpu_ops << "\n";
        if (stats.mtp_enabled) {
            std::cout << "--- MTP Speculative Decoding ---\n"
                      << "  draft_steps=" << stats.mtp_draft_steps
                      << " total_drafts=" << stats.mtp_total_drafts
                      << " accepted_drafts=" << stats.mtp_accepted_drafts
                      << " accept_rate=" << (stats.mtp_accept_rate * 100.0) << "%\n"
                      << "  draft_ms=" << stats.mtp_draft_ms
                      << " verify_ms=" << stats.mtp_verify_ms
                      << " accepted_tok_s=" << stats.mtp_accept_tok_per_s << "\n";
        }
        if (stats.dflash2_enabled) {
            std::cout << "--- DFlash2 Live Integration (EXPERIMENTAL opt-in) ---\n"
                      << "  mode=" << (stats.dflash2_speculative_active ? "speculative" : "diagnostic_live_tap")
                      << " hc_capture_complete=" << (stats.dflash2_hc_capture_complete ? "true" : "false")
                      << " load_ms=" << stats.dflash2_load_ms
                      << " draft_blocks=" << stats.dflash2_draft_blocks
                      << " draft_ms=" << stats.dflash2_draft_ms << "\n";
            if (stats.dflash2_speculative_active) {
                const double ar = (stats.dflash2_total_drafts > 0)
                    ? (100.0 * static_cast<double>(stats.dflash2_accepted_drafts) / static_cast<double>(stats.dflash2_total_drafts))
                    : 0.0;
                std::cout << "  width=" << (stats.dflash2_width_cfg == 0u ? std::string("adaptive") : std::to_string(stats.dflash2_width_cfg))
                          << " total_drafts=" << stats.dflash2_total_drafts
                          << " accepted_drafts=" << stats.dflash2_accepted_drafts
                          << " accept_rate=" << ar << "%"
                          << " rollbacks=" << stats.dflash2_rollbacks
                          << " lm_head_ms=" << stats.dflash2_lm_head_ms
                          << " verify_ms=" << stats.dflash2_verify_ms
                          << " commit_rollback_ms=" << stats.dflash2_commit_rollback_ms << "\n";
            }
        }
        if (cfg.enable_routing_stats && stats.routing_stats.total_steps > 0) {
            const auto& rs = stats.routing_stats;
            std::cout << "--- Routing & Predictor Stats ---\n"
                      << "  total_selections=" << rs.total_router_selections
                      << " adjacent_reuse=" << (rs.adjacent_reuse_rate() * 100.0) << "%"
                      << " avg_unique_per_layer=" << rs.avg_unique_experts_per_layer() << "\n"
                      << "  pred_issued=" << rs.total_predictions_issued
                      << " pred_hits=" << rs.prediction_hits
                      << " precision=" << (rs.precision() * 100.0) << "%"
                      << " recall=" << (rs.recall() * 100.0) << "%\n"
                      << "  bytes_useful_mb=" << (static_cast<double>(rs.bytes_useful) / (1024.0 * 1024.0))
                      << " bytes_wasted_mb=" << (static_cast<double>(rs.bytes_wasted) / (1024.0 * 1024.0))
                      << " predictor_ms=" << (rs.predictor_time_us / 1000.0) << "\n";
            if (rs.verify_steps > 0) {
                std::cout << "  verify_avg_unique=" << rs.avg_verify_union_per_layer()
                          << " verify_steps=" << rs.verify_steps << "\n";
            }
        }
        if (cfg.enable_expert_cache && stats.expert_cache_stats.lookups > 0) {
            const auto& cs = stats.expert_cache_stats;
            std::cout << "--- Expert Cache (" << wininfer::moe::cache_policy_name(cfg.expert_cache_policy) << ") ---\n"
                      << "  lookups=" << cs.lookups
                      << " hits=" << cs.hits
                      << " misses=" << cs.misses
                      << " hit_rate=" << (cs.hit_rate() * 100.0) << "%\n"
                      << "  evictions=" << cs.evictions
                      << " spec_blocks=" << cs.speculative_blocks
                      << " staging_copy_mb=" << (static_cast<double>(cs.staging_copy_bytes) / (1024.0 * 1024.0)) << "\n";
        }
        if (cfg.enable_memory_stats) {
            const auto& ms = stats.mem_stats;
            std::cout << "--- Physical Memory & I/O Stats (Decode Phase) ---\n"
                      << "  logical_active_mb=" << (static_cast<double>(ms.logical_active_bytes) / (1024.0 * 1024.0))
                      << " os_read_ops=" << ms.os_read_ops_decode
                      << " os_read_mb=" << (static_cast<double>(ms.os_read_bytes_decode) / (1024.0 * 1024.0))
                      << " page_faults=" << ms.os_page_faults_decode << "\n"
                      << "  pcie_h2d_mb=" << (static_cast<double>(ms.pcie_h2d_bytes_decode) / (1024.0 * 1024.0))
                      << " pcie_d2h_mb=" << (static_cast<double>(ms.pcie_d2h_bytes_decode) / (1024.0 * 1024.0))
                      << " ple_ssd_mb=" << (static_cast<double>(ms.ple_ssd_bytes_decode) / (1024.0 * 1024.0))
                      << " ws_mb=" << ms.decode_working_set_mb << "\n";
        }
        if (cfg.kv_config.stats_enabled) {
            const auto kt = engine.kv_telemetry();
            std::cout << "--- KV Cache Hierarchy Stats ---\n"
                      << "  mode=" << kv_mode_name(engine.kv_effective_mode())
                      << " allocated_mb=" << (static_cast<double>(kt.allocated_bytes) / (1024.0 * 1024.0))
                      << " ram_mb=" << (static_cast<double>(kt.resident_ram_bytes) / (1024.0 * 1024.0))
                      << " vram_mb=" << (static_cast<double>(kt.resident_vram_bytes) / (1024.0 * 1024.0))
                      << " ssd_mb=" << (static_cast<double>(kt.resident_ssd_bytes) / (1024.0 * 1024.0)) << "\n"
                      << "  active_blocks=" << kt.active_blocks
                      << " dirty_blocks=" << kt.dirty_blocks
                      << " hits=" << kt.hits
                      << " misses=" << kt.misses
                      << " evictions=" << kt.evictions << "\n"
                      << "  ssd_reads=" << kt.ssd_reads
                      << " ssd_writes=" << kt.ssd_writes
                      << " ssd_read_mb=" << (static_cast<double>(kt.ssd_read_bytes) / (1024.0 * 1024.0))
                      << " ssd_write_mb=" << (static_cast<double>(kt.ssd_write_bytes) / (1024.0 * 1024.0))
                      << " ssd_queue_depth=" << kt.ssd_queue_depth << "\n"
                      << "  prefetch_issued=" << kt.prefetch_issued
                      << " prefetch_hits=" << kt.prefetch_hits
                      << " prefetch_wasted=" << kt.prefetch_wasted << "\n"
                      << "  encode_ms=" << (static_cast<double>(kt.encode_us) / 1000.0)
                      << " decode_ms=" << (static_cast<double>(kt.decode_us) / 1000.0)
                      << " ssd_read_ms=" << (static_cast<double>(kt.ssd_read_us) / 1000.0)
                      << " ssd_write_ms=" << (static_cast<double>(kt.ssd_write_us) / 1000.0) << "\n"
                      << "  checksum_errors=" << kt.checksum_errors
                      << " model_mismatches=" << kt.model_mismatches << "\n";
        }
        if ((cfg.prefill_stats || cfg.enable_profile) && stats.profile.prefill_tokens > 0) {
            const auto& p = stats.profile;
            std::cout << "--- Prefill Breakdown (total over " << p.prefill_tokens << " prompt tokens) ---\n"
                      << "  prefill_ple_ms=" << p.prefill_ple_ms << "\n"
                      << "  prefill_hc_ms=" << p.prefill_hc_ms << "\n"
                      << "  prefill_attn_ms=" << p.prefill_attn_ms << "\n"
                      << "  prefill_deltanet_ms=" << p.prefill_deltanet_ms << "\n"
                      << "  prefill_moe_ms=" << p.prefill_moe_ms << "\n"
                      << "  prefill_lm_head_ms=" << p.prefill_lm_head_ms << "\n"
                      << "  prefill_total_ms=" << p.prefill_total_ms << "\n";
        }
        if (cfg.indexer_config.stats_enabled || cfg.prefill_stats || cfg.enable_profile) {
            const auto& p = stats.profile;
            std::cout << "--- Indexer & PLE Stats ---\n"
                      << "  indexer_score_ms=" << p.indexer_score_ms
                      << " indexer_topk_ms=" << p.indexer_topk_ms
                      << " indexer_gqa_ms=" << p.indexer_gqa_ms << "\n"
                      << "  indexer_scored_pairs=" << p.indexer_scored_pairs
                      << " indexer_avx2_calls=" << p.indexer_avx2_calls
                      << " indexer_cuda_calls=" << p.indexer_cuda_calls << "\n"
                      << "  ple_hits=" << stats.ple_cache_hits
                      << " ple_misses=" << stats.ple_cache_misses
                      << " prefill_ple_ms=" << p.prefill_ple_ms << "\n";
        }
        if (cfg.moe_stats || cfg.deltanet_stats || cfg.prefill_stats || cfg.enable_profile) {
            const auto& p = stats.profile;
            std::cout << "--- MoE & DeltaNet Batch Stats ---\n"
                      << "  moe_grouping_ms=" << p.moe_grouping_ms
                      << " moe_routed_gemm_ms=" << p.moe_routed_gemm_ms
                      << " moe_shared_ms=" << p.moe_shared_ms << "\n"
                      << "  moe_unique_experts=" << p.moe_unique_experts
                      << " moe_total_assignments=" << p.moe_total_assignments
                      << " moe_barriers=" << p.moe_barriers << "\n"
                      << "  dn_proj_ms=" << p.prefill_deltanet_proj_ms
                      << " dn_conv_norm_ms=" << p.dn_conv_norm_ms
                      << " dn_recurrence_ms=" << p.dn_recurrence_ms
                      << " dn_chunk_size=" << p.dn_chunk_size << "\n";
        }
        if (cfg.gemm_config.stats_enabled || cfg.prefill_stats || cfg.enable_profile) {
            const auto& p = stats.profile;
            const double q4k_bw_gbs = (p.gemm_q4k_kernel_ms > 0.0)
                ? (static_cast<double>(p.gemm_q4k_weight_bytes + p.gemm_q8k_bytes) / (p.gemm_q4k_kernel_ms * 1.0e6))
                : 0.0;
            std::cout << "--- GEMM Kernel Stats ---\n"
                      << "  gemm_q4k_calls=" << p.gemm_q4k_calls
                      << " gemm_tiled_calls=" << p.gemm_tiled_calls
                      << " gemm_q8k_quant_ms=" << p.gemm_q8k_quant_ms
                      << " gemm_q4k_kernel_ms=" << p.gemm_q4k_kernel_ms
                      << " gemm_q4k_logical_gbs=" << q4k_bw_gbs << "\n";
        }
        if (cfg.enable_profile && stats.profile.decode_tokens > 0) {
            const double inv_tok = 1.0 / static_cast<double>(stats.profile.decode_tokens);
            const auto& p = stats.profile;
            std::cout << "--- Decode Profile (avg ms/token over " << p.decode_tokens << " forward_token steps) ---\n"
                      << "  embd_ms=" << (p.embd_ms * inv_tok) << "\n"
                      << "  ple_io_ms=" << (p.ple_io_ms * inv_tok)
                      << " ple_compute_ms=" << (p.ple_compute_ms * inv_tok) << "\n"
                      << "  hc_mix_combine_ms=" << (p.hc_mix_combine_ms * inv_tok) << "\n"
                      << "  deltanet_proj_ms=" << (p.deltanet_proj_ms * inv_tok)
                      << " deltanet_core_ms=" << (p.deltanet_core_ms * inv_tok) << "\n"
                      << "  attn_proj_ms=" << (p.attn_proj_ms * inv_tok)
                      << " attn_core_ms=" << (p.attn_core_ms * inv_tok) << "\n"
                      << "  moe_total_ms=" << (p.moe_total_ms * inv_tok)
                      << " (router=" << (p.moe_router_ms * inv_tok)
                      << " b1_gu=" << (p.moe_routed_b1_ms * inv_tok)
                      << " b2_down=" << (p.moe_routed_b2_ms * inv_tok)
                      << " shared=" << (p.moe_shared_ms * inv_tok) << ")\n"
                      << "  output_hc_ms=" << (p.output_hc_ms * inv_tok)
                      << " lm_head_ms=" << (p.lm_head_ms * inv_tok) << "\n"
                      << "  sampler_ms=" << (p.sampler_ms / static_cast<double>((std::max<wininfer::u32>)(1, stats.generated_tokens))) << "\n"
                      << "  total_forward_ms=" << (p.decode_forward_ms * inv_tok) << "\n";
        }
        if (stats.profile.verify_batches > 0) {
            const auto& p = stats.profile;
            const double inv_tok = 1.0 / static_cast<double>((std::max<wininfer::u64>)(1, stats.profile.verify_tokens));
            const double inv_batch = 1.0 / static_cast<double>(p.verify_batches);
            std::cout << "--- Batch Verify Breakdown (avg ms/token over " << p.verify_tokens
                      << " tokens, " << p.verify_batches << " batches) ---\n"
                      << "  verify_hc_ms=" << (p.verify_hc_ms * inv_tok)
                      << " verify_attn_ms=" << (p.verify_attn_ms * inv_tok)
                      << " verify_deltanet_ms=" << (p.verify_deltanet_ms * inv_tok) << "\n"
                      << "  verify_moe_ms=" << (p.verify_moe_ms * inv_tok)
                      << " (grouping=" << (p.verify_moe_grouping_ms * inv_tok)
                      << " routed=" << (p.verify_moe_routed_ms * inv_tok) << ")"
                      << " verify_ple_ms=" << (p.verify_ple_ms * inv_tok) << "\n"
                      << "  verify_lm_head_ms=" << (p.verify_lm_head_ms * inv_tok) << "\n"
                      << "  verify_batch_ms=" << ((p.verify_hc_ms + p.verify_attn_ms + p.verify_deltanet_ms +
                                                   p.verify_moe_ms + p.verify_ple_ms + p.verify_lm_head_ms) * inv_batch) << "\n";
        }
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    using namespace wininfer;

    if (argc < 2) {
        print_usage();
        return 0;
    }

    const std::string_view cmd = argv[1];
    if (cmd == "--help" || cmd == "-h") {
        print_usage();
        return 0;
    }
    if (cmd == "sysinfo") {
        auto hw = diag::query_hardware_info();
        std::cout << diag::format_hardware_info(hw);
        return 0;
    }
    if (cmd == "inspect-gguf") {
        return cmd_inspect_gguf(argc, argv);
    }
    if (cmd == "run") {
        return cmd_run(argc, argv);
    }
    if (cmd == "serve") {
        return wininfer::cli::cmd_serve(argc, argv);
    }
    if (cmd == "caps") {
        return wininfer::cli::cmd_caps(argc, argv);
    }

    diag::Logger::instance().log(diag::LogLevel::Error, "CLI",
        std::string("Command not yet implemented: ") + std::string(cmd));
    return 1;
}
