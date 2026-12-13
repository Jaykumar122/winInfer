#pragma once
// WinInfer Campaign 020: Isolated DFlash2 5-Layer Draft Engine
// Reference: sgl-project/sglang@c19e9c7d19a873498c4fee1d789596c1a2b6e6f0
// Does NOT modify ordinary target decode or MTP K=2 default path.

#include "wininfer/core/status.hpp"
#include "wininfer/core/types.hpp"
#include "wininfer/cpu/thread_pool.hpp"
#include "wininfer/dflash2/dflash2_ops.hpp"
#include "wininfer/gguf/gguf_parser.hpp"
#include "wininfer/tensor/mmap_loader.hpp"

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
};

struct DFlash2DraftStats {
    f64 load_ms = 0.0;
    f64 fc_ms = 0.0;
    f64 conv_ms = 0.0;
    f64 attn_ms = 0.0;
    f64 ffn_ms = 0.0;
    f64 selector_hid_ms = 0.0;
    f64 total_draft_ms = 0.0;
    u32 tensor_count = 0;
    u64 kv_bytes_per_token_bf16 = 0;
};

class DFlash2Engine {
public:
    DFlash2Engine() = default;

    // Loads and strictly validates all 81 tensors of Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf.
    Status load(const std::filesystem::path& gguf_path, u32 num_threads = 6);

    bool is_loaded() const noexcept { return loaded_; }
    const DFlash2Config& config() const noexcept { return cfg_; }
    const DFlash2DraftStats& last_stats() const noexcept { return stats_; }

    // Resets draft KV cache to position 0 (no cross-request leakage).
    void reset_kv();

    // Runs one 8-token (or block_m <= 8) reference-faithful draft forward pass.
    // hc_features: [block_m, 5 * hidden_size] (concatenated layer_in_ from target layers [19,23,27,31,35]).
    // out_hidden: [block_m, hidden_size] normalized draft hidden states.
    // out_selector_gate: [block_m, selector_rank] projected hidden states for selector_greedy_walk.
    Status forward_block(
        const f32* hc_features,
        u32 block_m,
        u32 start_pos,
        f32* out_hidden,
        f32* out_selector_gate);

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
    std::vector<f32> k_cache_;
    std::vector<f32> v_cache_;
};

}  // namespace wininfer::dflash2
