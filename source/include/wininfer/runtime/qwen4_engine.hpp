#pragma once
// WinInfer Qwen4-35B-A3B End-to-End Inference Engine
// Owner: Agent A (Architecture and Integration)

#include "wininfer/attention/qwen_sparse_attn.hpp"
#include "wininfer/core/status.hpp"
#include "wininfer/core/types.hpp"
#include "wininfer/cpu/thread_pool.hpp"
#include "wininfer/cuda/cuda_backend.hpp"
#include "wininfer/gguf/gguf_parser.hpp"
#include "wininfer/hypercache/block_store.hpp"
#include "wininfer/ple/ple_pager.hpp"
#include "wininfer/qwen4/qwen4_config.hpp"
#include "wininfer/recurrent/gated_deltanet.hpp"
#include "wininfer/sampler/sampler.hpp"
#include "wininfer/scheduler/hybrid_scheduler.hpp"
#include "wininfer/tensor/mmap_loader.hpp"
#include "wininfer/tokenizer/bpe_tokenizer.hpp"

#include <filesystem>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace wininfer::runtime {

struct EngineConfig {
    u32 num_threads = 6;              // Optimal for Ryzen 5 4600H (6 physical cores)
    bool pin_physical_cores = true;
    u32 max_seq_len = 4096;
    u64 ple_cache_bytes = 256ULL * 1024ULL * 1024ULL;
    u64 hypercache_ram_bytes = 512ULL * 1024ULL * 1024ULL;
    std::filesystem::path hypercache_dir = "D:/WinInfer/cache/hypercache";
    bool enable_cuda = true;
    bool enable_hypercache = true;
    bool dump_trace = false;
    bool raw_prompt = false;
};

struct GenerationStats {
    u32 prompt_tokens = 0;
    u32 generated_tokens = 0;
    f64 model_load_ms = 0.0;
    f64 ttft_ms = 0.0;
    f64 prefill_ms = 0.0;
    f64 decode_ms = 0.0;
    f64 prefill_tok_per_s = 0.0;
    f64 decode_tok_per_s = 0.0;
    f64 median_itl_ms = 0.0;
    f64 p95_itl_ms = 0.0;
    u64 ple_cache_hits = 0;
    u64 ple_cache_misses = 0;
    u64 cpu_ops = 0;
    u64 gpu_ops = 0;
    u64 peak_ram_mb = 0;
    u64 peak_vram_mb = 0;
};

class Qwen4Engine {
public:
    Qwen4Engine() = default;
    ~Qwen4Engine() = default;

    Qwen4Engine(const Qwen4Engine&) = delete;
    Qwen4Engine& operator=(const Qwen4Engine&) = delete;

    Status load(const std::vector<std::filesystem::path>& shard_paths,
                const EngineConfig& cfg);

    Result<std::string> generate(
        const std::string& prompt,
        u32 max_new_tokens,
        const sampler::SamplerConfig& sampling,
        GenerationStats& out_stats,
        const std::function<void(const std::string&)>& on_token = nullptr);

    // Run a single forward step for token_id at position pos, populating logits_[vocab_size]
    Status forward_token(u32 token_id, u32 pos);

    const qwen4::Qwen4Config& config() const noexcept { return qwen_cfg_; }
    const tokenizer::BpeTokenizer& tokenizer() const noexcept { return tokenizer_; }
    const std::vector<f32>& logits() const noexcept { return logits_; }
    void reset_state();

private:
    Status resolve_and_validate_tensors();
    Status run_hyper_conn_mix(
        const std::string& norm_name,
        const std::string& down_name,
        const std::string& up_name,
        bool has_inject,
        const std::vector<f32>& streams_in,
        std::vector<f32>& layer_in,
        std::vector<f32>& inject_out);
    void run_hyper_conn_combine(
        const std::vector<f32>& block_out,
        const std::vector<f32>& inject,
        std::vector<f32>& streams_inout);
    Status run_ple_layer(u32 layer_idx, std::vector<f32>& streams_inout);
    Status gemv_tensor(const std::string& name, const f32* x, f32* y, u64 rows, u64 cols);

    EngineConfig cfg_;
    qwen4::Qwen4Config qwen_cfg_;
    GgufModelSet model_set_;
    MappedModelLoader mmap_loader_;
    tokenizer::BpeTokenizer tokenizer_;
    std::unique_ptr<cpu::ThreadPool> pool_;
    std::unique_ptr<ple::PlePager> ple_pager_;
    std::unique_ptr<hypercache::HyperCacheManager> hypercache_;
    std::unique_ptr<cuda::CudaBackend> cuda_;
    std::unique_ptr<scheduler::HybridScheduler> scheduler_;

    std::vector<recurrent::DeltaNetLayerState> deltanet_states_;
    std::vector<attention::KvCacheLayer> kv_states_;
    std::vector<u32> token_history_;
    std::vector<f32> logits_;

    // Reusable scratch buffers
    std::vector<f32> streams_;
    std::vector<f32> streams_next_;
    std::vector<f32> layer_in_;
    std::vector<f32> attn_out_;
    std::vector<f32> moe_out_;
    std::vector<f32> router_logits_;
    std::vector<f32> ple_conv_buf_;
    u32 ple_conv_pos_ = 0;

    u64 cpu_ops_ = 0;
    u64 gpu_ops_ = 0;
};

}  // namespace wininfer::runtime
