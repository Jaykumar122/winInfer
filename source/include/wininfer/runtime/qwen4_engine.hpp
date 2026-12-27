#pragma once
// WinInfer Qwen4-35B-A3B End-to-End Inference Engine
// Owner: Agent A (Architecture and Integration)

#include "wininfer/attention/qwen_sparse_attn.hpp"
#include "wininfer/core/status.hpp"
#include "wininfer/core/types.hpp"
#include "wininfer/cpu/ops_avx2.hpp"
#include "wininfer/cpu/thread_pool.hpp"
#include "wininfer/cuda/cuda_backend.hpp"
#include "wininfer/cuda/cuda_deltanet.hpp"
#include "wininfer/cuda/cuda_moe_offload.hpp"
#include "wininfer/dflash2/dflash2_engine.hpp"
#include "wininfer/gguf/gguf_parser.hpp"
#include "wininfer/hypercache/block_store.hpp"
#include "wininfer/kv/kv_hierarchy.hpp"
#include "wininfer/moe/expert_cache.hpp"
#include "wininfer/moe/expert_predictor.hpp"
#include "wininfer/moe/moe_router.hpp"
#include "wininfer/mtp/mtp_engine.hpp"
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

enum class PrefillMode : u8 {
    Sequential = 0,
    Batched = 1,
    Parallel = 2,
    Hybrid = 3,
    Auto = 4,
};

struct EngineConfig {
    u32 num_threads = 6;              // Optimal for Ryzen 5 4600H (6 physical cores)
    bool pin_physical_cores = true;
    u32 max_seq_len = 4096;
    u64 ple_cache_bytes = 256ULL * 1024ULL * 1024ULL;
    u64 hypercache_ram_bytes = 512ULL * 1024ULL * 1024ULL;
    std::filesystem::path hypercache_dir = "D:/WinInfer/cache/hypercache";
    bool enable_cuda = true;
    u64 gpu_vram_budget_mb = 0;       // 0 = auto (use CudaBackend WDDM-safe budget)
    std::string gpu_residency_policy = "auto"; // "basic", "hc_q8", "hc_all", "auto"
    bool enable_hypercache = true;
    bool enable_async_ple = true;
    u64 ple_page_size = 16384;
    u32 prefill_batch_size = 8;
    bool prefill_batch_explicit = false;
    PrefillMode prefill_mode = PrefillMode::Auto;
    u32 prefill_threads = 0;          // 0 = use num_threads
    bool prefill_stats = false;
    std::filesystem::path mtp_model_path;
    u32 mtp_draft_steps = 1;
    bool mtp_adaptive = false;
    bool mtp_cascade_utility = false;
    std::filesystem::path dflash2_model_path;  // Campaign 022: opt-in only; empty = disabled (MTP K=2 default)
    u32 dflash2_threads = 6;
    bool dflash2_speculative = false;          // Campaign 023: opt-in actual speculative verify/commit/rollback
    u32 dflash2_draft_width = 7;               // Campaign 026: 1..7 fixed width, 0 = causal EMA adaptive {2,3,4}
    bool enable_expert_predictor = false;
    bool enable_routing_stats = false;
    bool enable_speculative_prefetch = false;
    u32 predictor_budget = 8;
    f32 predictor_confidence = 0.08f;
    bool enable_expert_cache = false;
    bool expert_cache_copy = false;
    u64 expert_cache_mb = 512;
    moe::CachePolicy expert_cache_policy = moe::CachePolicy::CostAware;
    bool enable_memory_stats = false;
    bool enable_shared_gpu_overlap = false;
    std::string runtime_mode = "baseline";
    bool dump_trace = false;
    bool raw_prompt = false;
    bool enable_profile = false;
    kv::KvMemoryConfig kv_config{};
    attention::IndexerConfig indexer_config{};
    bool ple_prefetch = true;
    u32 ple_batch_size = 32;
    moe::MoeBackend moe_backend = moe::MoeBackend::Auto;
    bool moe_stats = false;
    recurrent::DeltaNetBackend deltanet_backend = recurrent::DeltaNetBackend::Auto;
    u32 deltanet_chunk_size = 16;
    bool deltanet_stats = false;
    cpu::GemmConfig gemm_config{};
};

struct RuntimeProfile {
    f64 embd_ms = 0.0;
    f64 ple_io_ms = 0.0;
    f64 ple_compute_ms = 0.0;
    f64 hc_mix_combine_ms = 0.0;
    f64 deltanet_proj_ms = 0.0;
    f64 deltanet_core_ms = 0.0;
    f64 attn_proj_ms = 0.0;
    f64 attn_core_ms = 0.0;
    f64 moe_total_ms = 0.0;
    f64 moe_router_ms = 0.0;
    f64 moe_routed_b1_ms = 0.0;
    f64 moe_routed_b2_ms = 0.0;
    f64 moe_shared_ms = 0.0;
    f64 output_hc_ms = 0.0;
    f64 lm_head_ms = 0.0;
    f64 sampler_ms = 0.0;
    u64 prefill_tokens = 0;
    u64 decode_tokens = 0;
    f64 prefill_total_ms = 0.0;
    f64 prefill_ple_ms = 0.0;
    f64 prefill_hc_ms = 0.0;
    f64 prefill_attn_ms = 0.0;
    f64 prefill_deltanet_ms = 0.0;
    f64 prefill_moe_ms = 0.0;
    f64 prefill_lm_head_ms = 0.0;
    f64 decode_forward_ms = 0.0;
    f64 indexer_score_ms = 0.0;
    f64 indexer_topk_ms = 0.0;
    f64 indexer_gqa_ms = 0.0;
    u64 indexer_scored_pairs = 0;
    u64 indexer_avx2_calls = 0;
    u64 indexer_cuda_calls = 0;
    f64 moe_grouping_ms = 0.0;
    f64 moe_routed_gemm_ms = 0.0;
    u64 moe_unique_experts = 0;
    u64 moe_total_assignments = 0;
    u64 moe_barriers = 0;
    f64 dn_conv_norm_ms = 0.0;
    f64 dn_recurrence_ms = 0.0;
    u32 dn_chunk_size = 0;
    f64 prefill_deltanet_proj_ms = 0.0;
    f64 gemm_q8k_quant_ms = 0.0;
    f64 gemm_q4k_kernel_ms = 0.0;
    u64 gemm_q4k_calls = 0;
    u64 gemm_tiled_calls = 0;
    u64 gemm_q4k_weight_bytes = 0;
    u64 gemm_q8k_bytes = 0;
    // Batched decode verification (MTP / speculative) stage timings.
    u64 verify_batches = 0;
    u64 verify_tokens = 0;
    f64 verify_ple_ms = 0.0;
    f64 verify_hc_ms = 0.0;
    f64 verify_attn_ms = 0.0;
    f64 verify_deltanet_ms = 0.0;
    f64 verify_moe_ms = 0.0;
    f64 verify_moe_grouping_ms = 0.0;
    f64 verify_moe_routed_ms = 0.0;
    f64 verify_lm_head_ms = 0.0;
};

struct GenerationStats {
    u32 prompt_tokens = 0;
    u32 generated_tokens = 0;
    u32 reused_tokens = 0;
    u32 prefill_tokens = 0;
    std::string finish_reason = "stop";
    bool cancelled = false;
    bool truncated_by_context = false;
    f64 model_load_ms = 0.0;
    f64 ttft_ms = 0.0;
    f64 prefill_ms = 0.0;
    f64 decode_ms = 0.0;
    f64 prefill_tok_per_s = 0.0;
    f64 decode_tok_per_s = 0.0;
    f64 median_itl_ms = 0.0;
    f64 p90_itl_ms = 0.0;
    f64 p95_itl_ms = 0.0;
    f64 p99_itl_ms = 0.0;
    u64 ple_cache_hits = 0;
    u64 ple_cache_misses = 0;
    u64 cpu_ops = 0;
    u64 gpu_ops = 0;
    u64 peak_ram_mb = 0;
    u64 peak_vram_mb = 0;
    bool mtp_enabled = false;
    u64 mtp_draft_steps = 0;
    u64 mtp_total_drafts = 0;
    u64 mtp_accepted_drafts = 0;
    f64 mtp_draft_ms = 0.0;
    f64 mtp_verify_ms = 0.0;
    f64 mtp_accept_rate = 0.0;
    f64 mtp_accept_tok_per_s = 0.0;
    bool dflash2_enabled = false;
    bool dflash2_speculative_active = false;
    bool dflash2_hc_capture_complete = false;
    f64 dflash2_load_ms = 0.0;
    f64 dflash2_draft_ms = 0.0;
    f64 dflash2_lm_head_ms = 0.0;
    f64 dflash2_verify_ms = 0.0;
    f64 dflash2_commit_rollback_ms = 0.0;
    u32 dflash2_width_cfg = 7;
    u64 dflash2_draft_blocks = 0;
    u64 dflash2_total_drafts = 0;
    u64 dflash2_accepted_drafts = 0;
    u64 dflash2_rollbacks = 0;
    moe::PredictorStats routing_stats{};
    moe::ExpertCacheStats expert_cache_stats{};
    struct PhysicalMemoryStats {
        u64 logical_active_bytes = 0;
        u64 os_page_faults_decode = 0;
        u64 os_read_ops_decode = 0;
        u64 os_read_bytes_decode = 0;
        u64 pcie_h2d_bytes_decode = 0;
        u64 pcie_d2h_bytes_decode = 0;
        u64 ple_ssd_bytes_decode = 0;
        u64 decode_working_set_mb = 0;
    } mem_stats{};
    RuntimeProfile profile;
};

class Qwen4Engine {
public:
    Qwen4Engine() = default;
    ~Qwen4Engine();

    Qwen4Engine(const Qwen4Engine&) = delete;
    Qwen4Engine& operator=(const Qwen4Engine&) = delete;

    Status load(const std::vector<std::filesystem::path>& shard_paths,
                const EngineConfig& cfg);

    Result<std::string> generate(
        const std::string& prompt,
        u32 max_new_tokens,
        const sampler::SamplerConfig& sampling,
        GenerationStats& out_stats,
        const std::function<void(const std::string&)>& on_token = nullptr,
        const std::string& session_key = std::string(),
        const std::function<void(u32 prompt_tokens, u32 reused_tokens, u32 prefill_tokens)>& on_started = nullptr,
        const std::function<void(u32 done, u32 total)>& on_prefill_progress = nullptr,
        const std::function<bool()>& should_cancel = nullptr,
        bool prefill_only = false);

    // Run a single forward step for token_id at position pos, optionally computing logits_[vocab_size]
    Status forward_token(u32 token_id, u32 pos, bool compute_logits = true);

    // Run a batched forward pass for batch_m tokens [start_pos .. start_pos + batch_m - 1].
    // If out_all_logits != nullptr, populates [batch_m, vocab_size]; otherwise if
    // compute_last_logits is true, populates logits_[vocab_size] for the last token only.
    Status forward_tokens_batch(
        const u32* token_ids,
        u32 batch_m,
        u32 start_pos,
        bool compute_last_logits,
        f32* out_all_logits = nullptr,
        bool save_mtp_checkpoints = false);

    bool is_mtp_loaded() const noexcept { return mtp_loaded_; }

    const qwen4::Qwen4Config& config() const noexcept { return qwen_cfg_; }
    const tokenizer::BpeTokenizer& tokenizer() const noexcept { return tokenizer_; }
    const std::vector<f32>& logits() const noexcept { return logits_; }
    kv::KvCacheTelemetry kv_telemetry() const;
    kv::KvCacheMode kv_effective_mode() const;
    void reset_state();

private:
    struct TensorViewRef {
        const GgufTensorInfo* info = nullptr;
        const u8* data = nullptr;
        u64 byte_size = 0;
        u32 type_id = 0;
        u32 vram_type_id = 0xFFFFFFFFu;  // Overrides type_id when transcoded for GPU VRAM (e.g. BF16 -> Q8_0)
        bool vram_is_slice = false;
        cuda::VramAllocation vram{};

        u32 gpu_type_id() const noexcept {
            return (vram_type_id != 0xFFFFFFFFu) ? vram_type_id : type_id;
        }
    };

    struct LayerTensorRefs {
        const f32* hc_attn_norm = nullptr;
        cuda::VramAllocation hc_attn_norm_vram{};
        TensorViewRef hc_attn_down{};
        TensorViewRef hc_attn_up{};
        const f32* hc_ffn_norm = nullptr;
        cuda::VramAllocation hc_ffn_norm_vram{};
        TensorViewRef hc_ffn_down{};
        TensorViewRef hc_ffn_up{};

        // Full attention tensors
        TensorViewRef attn_q{};
        TensorViewRef attn_k{};
        TensorViewRef attn_v{};
        TensorViewRef indexer_q{};
        TensorViewRef indexer_k{};
        TensorViewRef attn_output{};
        const f32* attn_q_norm = nullptr;
        const f32* attn_k_norm = nullptr;

        // Gated DeltaNet tensors
        TensorViewRef attn_qkv_gate{};
        TensorViewRef ssm_beta_alpha{};
        TensorViewRef ssm_out{};
        const f32* ssm_conv1d = nullptr;
        const f32* ssm_a = nullptr;
        const f32* ssm_dt_bias = nullptr;
        const f32* ssm_norm = nullptr;

        // MoE weights (resolved once at load time)
        moe::MoeLayerWeights moe{};
        TensorViewRef shared_gate_ref{};
        TensorViewRef shared_up_ref{};
        TensorViewRef shared_down_ref{};

        // PLE weights (layer 1 only)
        bool has_ple = false;
        TensorViewRef ple_key{};
        TensorViewRef ple_value{};
        const f32* ple_nk = nullptr;
        const f32* ple_nq = nullptr;
        const f32* ple_nc = nullptr;
    };

    struct MtpTensorRefs {
        const f32* enorm = nullptr;
        const f32* hnorm = nullptr;
        TensorViewRef eh_proj{};
        const f32* hc_head_norm = nullptr;
        TensorViewRef hc_head_down{};
        TensorViewRef hc_head_up{};
        TensorViewRef output_weight{};
        TensorViewRef token_embd{};
        u64 token_embd_row_bytes = 0;
        LayerTensorRefs layer{};
    };

    struct DeltaNetCheckpoint {
        std::vector<f32> conv_buf;
        std::vector<f32> state;
        u32 conv_pos = 0;
        u64 step_count = 0;
    };

    // In-memory per-session prefix state snapshot for the common ChatML prefix.
    struct DeltaNetSnapshot {
        std::vector<f32> conv_buffer;
        std::vector<f32> recurrent_state;
        u32 conv_pos = 0;
        u64 step_count = 0;
    };
    // State at one prompt position that cannot be rebuilt by truncating the append-only KV rows.
    struct PrefixCheckpoint {
        u32 boundary = 0;
        std::vector<DeltaNetSnapshot> deltanet;
        std::vector<u32> token_history;
        std::vector<f32> ple_conv_buf;
        u32 ple_conv_pos = 0;
        std::vector<f32> streams;
    };
    // The last prompt's KV rows stay where they are; a checkpoint rewinds to one of its positions.
    struct SessionPrefixCache {
        std::string session_key;
        std::vector<u32> prompt_ids;
        bool mtp_valid = false;
        std::vector<PrefixCheckpoint> checkpoints;  // ascending boundary
    };
    static constexpr size_t kMaxPrefixCheckpoints = 5;  // ~63 MiB each on Qwen4-35B
    void clear_prefix_snapshot();
    // Furthest checkpoint inside the prefix shared with prompt_ids, or null.
    const PrefixCheckpoint* find_prefix_checkpoint(const std::string& session_key,
                                                   const std::vector<u32>& prompt_ids,
                                                   bool track_mtp_prefill) const;
    void restore_prefix_checkpoint(const PrefixCheckpoint& checkpoint);
    bool capture_prefix_checkpoint(PrefixCheckpoint& checkpoint, u32 boundary);
    // Prompt positions worth checkpointing after `reused`, ascending.
    std::vector<u32> plan_prefix_checkpoints(const std::vector<u32>& prompt_ids, u32 reused) const;
    void commit_prefix_checkpoints(std::vector<PrefixCheckpoint>&& pending);

    SessionPrefixCache prefix_cache_;
    u32 im_start_token_id_ = 0;
    bool im_start_resolved_ = false;
    bool im_start_found_ = false;

    Status load_mtp(const std::filesystem::path& mtp_path);
    void allocate_mtp_checkpoints(u32 num_slots);
    void capture_mtp_deltanet_ckpt(u32 slot, u32 dn_idx, const recurrent::DeltaNetLayerState& st);
    void capture_mtp_ple_ckpt(u32 slot);
    void restore_mtp_checkpoint(u32 slot, u32 rollback_seq_len, u64 rollback_hist_len);
    Status step_mtp_draft(
        u32 tok_id,
        u32 pos,
        const f32* h_state_hc,
        f32* out_h_nextn,
        f32* out_logits,
        bool compute_logits);
    Status prefill_mtp_kv_batch(
        const u32* token_ids,
        const f32* h_states_hc,
        u32 batch_m,
        u32 start_pos);

    Status resolve_and_validate_tensors();
    void upload_selected_gpu_tensors();
    Status gemv_tensor_ref(const TensorViewRef& ref, const f32* x, f32* y, u64 rows, u64 cols);
    Status gemm_tensor_ref(const TensorViewRef& ref, const f32* x_batch, f32* y_batch, u64 batch_m, u64 rows, u64 cols);
    void ensure_batch_buffers(u32 batch_m);
    Status run_hyper_conn_mix_ref(
        const f32* norm_w,
        const TensorViewRef& down_ref,
        const TensorViewRef& up_ref,
        bool has_inject,
        const std::vector<f32>& streams_in,
        std::vector<f32>& layer_in,
        std::vector<f32>& inject_out);
    void run_hyper_conn_combine(
        const std::vector<f32>& block_out,
        const std::vector<f32>& inject,
        std::vector<f32>& streams_inout);
    Status run_ple_layer(u32 layer_idx, std::vector<f32>& streams_inout);
    Status run_ple_layer_batch(u32 layer_idx, const u32* token_ids, u32 batch_m, f32* streams_batch);

    EngineConfig cfg_;
    qwen4::Qwen4Config qwen_cfg_;
    GgufModelSet model_set_;
    MappedModelLoader mmap_loader_;
    tokenizer::BpeTokenizer tokenizer_;
    std::unique_ptr<cpu::ThreadPool> pool_;
    std::unique_ptr<cpu::ThreadPool> prefill_pool_;
    std::unique_ptr<storage::AsyncIoEngine> ple_async_io_;
    u32 ple_type_id_ = 20;  // GGML type of per_layer_token_embd (default IQ4_NL)
    std::unique_ptr<ple::PlePager> ple_pager_;
    std::unique_ptr<hypercache::HyperCacheManager> hypercache_;
    std::unique_ptr<cuda::CudaBackend> cuda_;
    cuda::VramAllocation resident_arena_{};
    std::unique_ptr<cuda::GpuDeltaNet> gpu_dn_;
    std::unique_ptr<cuda::GpuMoeOffload> gpu_moe_offload_;
    bool gpu_dn_states_synced_ = false;
    std::unique_ptr<scheduler::HybridScheduler> scheduler_;

    // Pre-resolved tensor views (zero per-token string/map lookups)
    TensorViewRef token_embd_ref_{};
    u64 token_embd_row_bytes_ = 0;
    const f32* output_hc_norm_ptr_ = nullptr;
    cuda::VramAllocation output_hc_norm_vram_{};
    TensorViewRef output_hc_down_ref_{};
    TensorViewRef output_hc_up_ref_{};
    TensorViewRef output_weight_ref_{};
    std::vector<LayerTensorRefs> layer_refs_;
    std::vector<f32> ple_conv1d_f32_;

    std::vector<recurrent::DeltaNetLayerState> deltanet_states_;
    std::vector<attention::KvCacheLayer> kv_states_;
    kv::KvHierarchy kv_hierarchy_;
    std::vector<u32> token_history_;
    std::vector<f32> logits_;

    // Reusable scratch buffers (zero per-token heap allocations)
    std::vector<f32> streams_;
    std::vector<f32> streams_next_;
    std::vector<f32> layer_in_;
    std::vector<f32> attn_out_;
    std::vector<f32> moe_out_;
    std::vector<f32> router_logits_;
    std::vector<f32> ple_conv_buf_;
    u32 ple_conv_pos_ = 0;

    std::vector<f32> tok_emb_buf_;
    std::vector<f32> inject_w_buf_;
    std::vector<f32> hc_xn_buf_;
    std::vector<f32> hc_down_buf_;
    std::vector<f32> hc_gate_buf_;

    std::vector<u32> ple_ctx_buf_;
    std::vector<u64> ple_offsets_buf_;
    std::vector<u8> ple_raw_rows_buf_;
    std::vector<f32> ple_emb_buf_;
    std::vector<f32> ple_key_buf_;
    std::vector<f32> ple_value_buf_;
    std::vector<f32> ple_key_norm_buf_;
    std::vector<f32> ple_qry_norm_buf_;
    std::vector<f32> ple_gated_buf_;
    std::vector<f32> ple_norm_conv_buf_;
    std::vector<f32> ple_conv_out_buf_;

    std::vector<f32> q_and_gate_buf_;
    std::vector<f32> q_buf_;
    std::vector<f32> gate_buf_;
    std::vector<f32> k_buf_;
    std::vector<f32> v_buf_;
    std::vector<f32> idx_q_buf_;
    std::vector<f32> idx_k_buf_;
    std::vector<f32> attn_val_buf_;

    std::vector<f32> qkv_gate_buf_;
    std::vector<f32> beta_alpha_buf_;
    std::vector<f32> ssm_val_buf_;
    moe::MoeWorkspace moe_ws_;

    // Batched prefill / verification scratch buffers
    u32 allocated_batch_m_ = 0;
    std::vector<f32> streams_batch_;
    std::vector<f32> layer_in_batch_;
    std::vector<f32> attn_out_batch_;
    std::vector<f32> moe_out_batch_;
    std::vector<f32> inject_w_batch_;
    std::vector<f32> hc_xn_batch_;
    std::vector<f32> hc_down_batch_;
    std::vector<f32> hc_gate_batch_;
    std::vector<f32> q_and_gate_batch_;
    std::vector<f32> k_batch_;
    std::vector<f32> v_batch_;
    std::vector<f32> idx_q_batch_;
    std::vector<f32> idx_k_batch_;
    std::vector<f32> attn_val_batch_;
    std::vector<f32> qkv_gate_batch_;
    std::vector<f32> beta_alpha_batch_;
    std::vector<f32> ssm_val_batch_;
    std::vector<u64> ple_offsets_batch_;
    std::vector<u8> ple_raw_rows_batch_;
    std::vector<f32> ple_emb_batch_;
    std::vector<f32> ple_key_batch_;
    std::vector<f32> ple_value_batch_;
    std::vector<f32> ple_key_norm_batch_;
    std::vector<f32> ple_qry_norm_batch_;
    std::vector<f32> ple_gated_batch_;
    std::vector<f32> ple_norm_conv_batch_;
    std::vector<f32> ple_conv_out_batch_;

    // Optional MTP sidecar state & verification scratch
    bool mtp_loaded_ = false;
    GgufModelSet mtp_model_set_;
    MappedModelLoader mtp_mmap_loader_;
    MtpTensorRefs mtp_refs_{};
    attention::KvCacheLayer mtp_kv_state_{};
    std::vector<f32> mtp_streams_;
    std::vector<f32> mtp_h_cur_;
    std::vector<f32> mtp_h_tmp_;
    std::vector<f32> mtp_h_next_;
    std::vector<f32> mtp_enorm_buf_;
    std::vector<f32> mtp_eh_in_buf_;
    std::vector<f32> mtp_eh_batch_buf_;
    std::vector<f32> mtp_eh_e_out_buf_;
    cuda::VramAllocation mtp_eh_arena_{};
    cuda::VramAllocation mtp_eh_we_vram_{};
    cuda::VramAllocation mtp_eh_wh_vram_{};
    std::vector<f32> mtp_logits_;
    std::vector<f32> mtp_verify_logits_;
    std::vector<f32> mtp_prefill_h_hist_;
    u32 num_dn_layers_ = 0;
    std::vector<u32> layer_to_dn_idx_;
    u32 allocated_ckpt_slots_ = 0;
    std::vector<std::vector<DeltaNetCheckpoint>> mtp_dn_ckpts_;
    std::vector<std::vector<f32>> mtp_ple_conv_ckpts_;
    std::vector<u32> mtp_ple_pos_ckpts_;

    u64 cpu_ops_ = 0;
    u64 gpu_ops_ = 0;
    moe::ExpertPredictor expert_predictor_;
    moe::ExpertCache expert_cache_;
    RuntimeProfile active_profile_{};
    bool profiling_decode_phase_ = false;

    // Campaign 022: Opt-in DFlash2 live feature capture & draft engine
    bool dflash2_loaded_ = false;
    dflash2::DFlash2Engine dflash2_engine_;
    dflash2::DFlash2FeatureCapture dflash2_capture_;
    std::vector<f32> dflash2_hidden_ws_;
    std::vector<f32> dflash2_gate_ws_;
    std::vector<f32> dflash2_embeds_ws_;
    std::vector<f32> dflash2_draft_logits_;
    std::vector<f32> dflash2_verify_logits_;
};

}  // namespace wininfer::runtime
