#pragma once
// WinInfer Campaign 020/021: DFlash2 5-Layer Draft Engine
// Reference: sgl-project/sglang@c19e9c7d19a873498c4fee1d789596c1a2b6e6f0
// Adapter:   RadixArk/Qwen4-35B-A3B-Dflash2@162f0a55c9d0649a91eaf7d4514df15f6c5c95c8
// Does NOT modify ordinary target decode or MTP K=2 default path.

#include "wininfer/core/status.hpp"
#include "wininfer/core/types.hpp"
#include "wininfer/cpu/ops_avx2.hpp"
#include "wininfer/cpu/thread_pool.hpp"
#include "wininfer/dflash2/dflash2_ops.hpp"
#include "wininfer/gguf/gguf_parser.hpp"
#include "wininfer/tensor/mmap_loader.hpp"

#include <array>
#include <filesystem>
#include <memory>
#include <vector>

namespace wininfer::dflash2 {

struct DFlash2TensorRef {
    const u8* data = nullptr;
    u32 type_id = 0;
    u64 bytes = 0;
    std::vector<u64> dims;
};

struct DFlash2LayerRefs {
    DFlash2TensorRef attn_norm;
    DFlash2TensorRef attn_conv_base;
    DFlash2TensorRef attn_conv_proj;
    DFlash2TensorRef attn_q;
    DFlash2TensorRef attn_k;
    DFlash2TensorRef attn_v;
    DFlash2TensorRef attn_q_norm;
    DFlash2TensorRef attn_k_norm;
    DFlash2TensorRef attn_output;
    DFlash2TensorRef ffn_norm;
    DFlash2TensorRef ffn_conv_base;
    DFlash2TensorRef ffn_conv_proj;
    DFlash2TensorRef ffn_gate;
    DFlash2TensorRef ffn_up;
    DFlash2TensorRef ffn_down;

    // Campaign 021: Pre-unpacked conv_base [taps * hidden_size] to avoid per-call unpack loops.
    std::vector<f32> attn_base_s0;
    std::vector<f32> attn_base_s1;
    std::vector<f32> ffn_base_s0;
    std::vector<f32> ffn_base_s1;
};

// Campaign 021: Live target hc_mixed feature tap collector for layers {19, 23, 27, 31, 35}.
// Captures post-HC-mix layer_in_ (single token) or layer_in_batch_ (batched) into contiguous
// [block_m, 5 * hidden_size] layout ready for DFlash2Engine::forward_block().
class DFlash2FeatureCapture {
public:
    static constexpr u32 kNumTaps = 5u;

    void configure(const std::array<u32, kNumTaps>& target_layers, u32 hidden_size, u32 max_block_m = 8u);
    void reset();

    // Returns tap index [0..4] if layer_idx is one of the configured target layers, else -1.
    int tap_index(u32 layer_idx) const noexcept;

    // Copies [block_m, hidden_size] post-HC-mix features for `layer_idx` into the tap buffer.
    // Returns Status::ok() immediately if layer_idx is not a tapped layer.
    Status capture_layer(u32 layer_idx, const f32* src, u32 block_m, u32 hidden_size);

    bool is_complete() const noexcept { return captured_mask_ == ((1u << kNumTaps) - 1u); }
    u32 captured_mask() const noexcept { return captured_mask_; }
    u32 captured_block_m() const noexcept { return captured_block_m_; }
    const f32* data() const noexcept { return buffer_.data(); }
    u64 size_elements() const noexcept { return static_cast<u64>(buffer_.size()); }

private:
    std::array<u32, kNumTaps> target_layers_{19u, 23u, 27u, 31u, 35u};
    u32 hidden_size_ = 2048u;
    u32 max_block_m_ = 8u;
    u32 captured_mask_ = 0u;
    u32 captured_block_m_ = 0u;
    std::vector<f32> buffer_;
};

struct DFlash2DraftStats {
    f64 load_ms = 0.0;
    f64 fc_ms = 0.0;
    f64 conv_ms = 0.0;
    f64 attn_ms = 0.0;
    f64 ffn_ms = 0.0;
    f64 selector_hid_ms = 0.0;
    f64 selector_gather_ms = 0.0;
    f64 selector_walk_ms = 0.0;
    f64 total_draft_ms = 0.0;
    u32 tensor_count = 0;
    u64 kv_bytes_per_token_bf16 = 0;
};

class DFlash2Engine {
public:
    DFlash2Engine() = default;

    // Loads and strictly validates all 81 tensors of Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf.
    // Pre-unpacks conv_base tensors and pre-allocates scratch buffers (zero per-call heap allocs).
    Status load(const std::filesystem::path& gguf_path, u32 num_threads = 6);

    bool is_loaded() const noexcept { return loaded_; }
    const DFlash2Config& config() const noexcept { return cfg_; }
    const DFlash2DraftStats& last_stats() const noexcept { return stats_; }

    // Resets draft KV cache to position 0 (no cross-request leakage).
    void reset_kv();

    // Campaign 025: Full sliding-window committed context-KV accumulation matching SGLang write_context_kv.
    // Projects `num_tokens` target hc_mixed_attn rows [num_tokens, 5*hs] via fc + enc.output_norm and
    // writes their rotated K/V into the draft ring buffer at positions [start_pos .. start_pos+num_tokens-1].
    Status append_context_kv(const f32* hc_features, u32 num_tokens, u32 start_pos);
    void truncate_context_kv(u32 new_len) noexcept;
    u32 committed_ctx_len() const noexcept { return committed_ctx_len_; }
    static constexpr u32 sliding_window_cap() noexcept { return kKvCap; }

    // Runs one 8-token (or block_m <= 8) reference-faithful draft forward pass.
    // hc_features: [block_m, 5 * hidden_size] (when input_embeds == nullptr) or [1, 5 * hidden_size] target context (when input_embeds != nullptr).
    // out_hidden: [block_m, hidden_size] normalized draft hidden states.
    // out_selector_gate: [block_m, selector_rank] projected hidden states for selector_greedy_walk.
    // input_embeds: optional [block_m, hidden_size] target token embeddings for [anchor, MASK, ..., MASK].
    Status forward_block(
        const f32* hc_features,
        u32 block_m,
        u32 start_pos,
        f32* out_hidden,
        f32* out_selector_gate,
        const cpu::GemmConfig& ffn_cfg = cpu::GemmConfig{},
        const f32* input_embeds = nullptr);

    // Campaign 021: Exact real-weight Q4_K row gather from selector_predecessor/successor [256, 248320].
    Status gather_selector_predecessor(u32 token_id, f32* out_vec) const;
    Status gather_selector_successor(u32 token_id, f32* out_vec) const;

    // Campaign 021: Complete real-weight selector stage matching SGLang@c19e9c7d CandidateSelector:
    //   - gathers anchor predecessor vec + per-position candidate pred/succ vecs from Q4_K tensors
    //   - masks out mask_token_id (248077) from candidate choices (effective logit = -1e30f)
    //   - executes forward greedy argmax walk (NOT Viterbi DP), tie-break lower index
    Status run_selector_block(
        u32 anchor_id,
        u32 num_proposals,
        u32 top_k,
        const u32* cand_ids,
        const f32* unary_logits,
        const f32* hidden_proj,
        bool use_avx2,
        u32* out_path,
        u32* out_indices = nullptr);

    u64 kv_cache_bytes_fp32() const noexcept {
        return static_cast<u64>(kKvCap) * cfg_.num_layers * cfg_.num_kv_heads * cfg_.head_dim * 2ULL * sizeof(f32);
    }

    // Exact BF16 draft KV cache bytes per token: 5 * 2 * 128 * 2 * 2 = 5,120 B/token.
    u64 kv_bytes_per_token_bf16() const noexcept {
        return static_cast<u64>(cfg_.num_layers) * cfg_.num_kv_heads * cfg_.head_dim * 2ULL * 2ULL;
    }

private:
    static constexpr u32 kKvCap = 2048u;  // Sliding window = 2048 tokens

    Status resolve_tensor(const std::string& name, DFlash2TensorRef& out, u64 expected_d0, u64 expected_d1 = 0);
    Status gather_selector_row(const DFlash2TensorRef& ref, u32 token_id, f32* out_vec) const;

    bool loaded_ = false;
    DFlash2Config cfg_{};
    DFlash2DraftStats stats_{};
    std::unique_ptr<GgufModelSet> model_set_;
    std::unique_ptr<MappedModelLoader> mapped_loader_;
    std::unique_ptr<cpu::ThreadPool> pool_;

    DFlash2TensorRef enc_output_norm_;
    DFlash2TensorRef fc_weight_;
    DFlash2TensorRef output_norm_;
    DFlash2TensorRef selector_hidden_;
    DFlash2TensorRef selector_predecessor_;
    DFlash2TensorRef selector_successor_;
    std::vector<DFlash2LayerRefs> layers_;

    // Draft KV ring buffers [num_layers][kKvCap][num_kv_heads * head_dim]
    u32 committed_ctx_len_ = 0u;
    std::vector<f32> k_cache_;
    std::vector<f32> v_cache_;

    // Pre-allocated forward scratch buffers (zero per-call heap allocations in forward_block).
    std::vector<f32> residual_ws_;
    std::vector<f32> x_norm_ws_;
    std::vector<f32> x_conv_ws_;
    std::vector<f32> conv_c_ws_;
    std::vector<f32> d1_ws_;
    std::vector<f32> q_ws_;
    std::vector<f32> k_ws_;
    std::vector<f32> v_ws_;
    std::vector<f32> attn_ctx_ws_;
    std::vector<f32> attn_scores_ws_;
    std::vector<f32> sub_out_ws_;
    std::vector<f32> gate_ws_;
    std::vector<f32> up_ws_;
};

}  // namespace wininfer::dflash2
