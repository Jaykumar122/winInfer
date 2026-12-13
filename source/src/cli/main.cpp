// WinInfer CLI Entrypoint
// Owner: Agent A (Architecture and Integration)

#include "wininfer/core/status.hpp"
#include "wininfer/diagnostics/hardware_info.hpp"
#include "wininfer/diagnostics/logger.hpp"
#include "wininfer/gguf/gguf_parser.hpp"
#include "wininfer/quant/quant_types.hpp"
#include "wininfer/runtime/qwen4_engine.hpp"

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <iostream>
#include <map>
#include <string>
#include <string_view>
#include <vector>

namespace {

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

    for (int i = 2; i < argc; ++i) {
        std::string_view arg(argv[i]);
        if (arg == "--model" && i + 1 < argc) {
            shards.emplace_back(argv[++i]);
        } else if (arg == "--prompt" && i + 1 < argc) {
            prompt = argv[++i];
        } else if (arg == "--max-tokens" && i + 1 < argc) {
            max_tokens = static_cast<wininfer::u32>(std::stoul(argv[++i]));
        } else if (arg == "--threads" && i + 1 < argc) {
            threads = static_cast<wininfer::u32>(std::stoul(argv[++i]));
        } else if (arg == "--repeat" && i + 1 < argc) {
            repeats = static_cast<wininfer::u32>(std::stoul(argv[++i]));
        } else if (arg == "--sample") {
            greedy = false;
        } else if (arg == "--dump-trace") {
            // handled below
        } else if (arg == "--raw") {
            // handled below
        }
    }
    if (shards.empty()) {
        std::cerr << "Usage: wininfer_cli run --model <shard1> [--model <shard2> ...] --prompt <text> [--max-tokens N] [--threads T]\n";
        return 1;
    }

    wininfer::runtime::EngineConfig cfg;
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
        if (a == "--prefill-batch" && i + 1 < argc) {
            cfg.prefill_batch_size = static_cast<wininfer::u32>(std::stoul(argv[++i]));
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
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    using namespace wininfer;

    if (argc < 2) {
        std::cout << "WinInfer v0.1.0 - Independent Windows-Native Qwen4 Inference Runtime\n"
                  << "Usage:\n"
                  << "  wininfer_cli sysinfo\n"
                  << "  wininfer_cli inspect-gguf [--tensors] <path> [shard2 ...]\n"
                  << "  wininfer_cli run --model <shard1> [--model <shard2> ...] --prompt <text>\n";
        return 0;
    }

    const std::string_view cmd = argv[1];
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

    diag::Logger::instance().log(diag::LogLevel::Error, "CLI",
        std::string("Command not yet implemented: ") + std::string(cmd));
    return 1;
}
