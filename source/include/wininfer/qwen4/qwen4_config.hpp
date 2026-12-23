#pragma once
// Owner: Agent D (Qwen4 Architecture and MoE)

#include "wininfer/core/status.hpp"
#include "wininfer/core/types.hpp"
#include "wininfer/gguf/gguf_parser.hpp"

#include <array>
#include <string>
#include <string_view>
#include <vector>

namespace wininfer::qwen4 {

enum class LayerType : u8 {
    LinearAttention = 0,
    FullAttention   = 1
};

enum class LayerRole : u16 {
    // Global tensors
    TokenEmbd = 0,
    OutputNorm,
    Output,

    // Layer norms & Gated Hyper-Connections (HC)
    AttnNorm,
    PostAttnNorm,
    HcPre,
    HcPost,
    HcRes,

    // Full Attention (Qwen Sparse Attention)
    AttnQ,
    AttnK,
    AttnV,
    AttnOutput,
    AttnQNorm,
    AttnKNorm,
    AttnOutputGate,
    IndexerQ,
    IndexerK,
    IndexerScore,

    // Linear Attention (Gated DeltaNet)
    LinearQkv,
    LinearConv1d,
    LinearAlpha,
    LinearBeta,
    LinearNorm,
    LinearOut,
    LinearGate,

    // Mixture-of-Experts (MoE)
    FfnGateInp,
    FfnGateExps,
    FfnUpExps,
    FfnDownExps,
    FfnGateShexp,
    FfnUpShexp,
    FfnDownShexp,
    FfnGateShexpGate,

    // Per-Layer Embeddings (PLE / N-gram)
    PleEmbd,
    PleProj,
    PleConv
};

struct Qwen4Config {
    // Core dimensions
    u32 hidden_size = 2048;
    u32 num_hidden_layers = 40;
    // MTP (nextn) layers stored inside the main GGUF after the decoder blocks (0 = none).
    u32 embedded_mtp_layers = 0;
    u32 full_attention_interval = 4;
    u32 vocab_size = 248320;
    f32 rms_norm_eps = 1e-6f;
    u32 max_position_embeddings = 1048576;
    u32 bos_token_id = 248044;
    u32 eos_token_id = 248044;
    bool tie_word_embeddings = false;

    // Full Attention (GQA + Partial RoPE + Sparse Indexer)
    u32 num_attention_heads = 16;
    u32 num_key_value_heads = 2;
    u32 head_dim = 256;
    f32 partial_rotary_factor = 0.25f;
    f32 rope_theta = 10000000.0f;
    bool mrope_interleaved = true;
    std::array<u32, 3> mrope_section{11, 11, 10};

    u32 indexer_n_heads = 4;
    u32 indexer_kv_heads = 1;
    u32 indexer_head_dim = 128;
    u32 indexer_budget = 2048;
    u32 indexer_compress_ratio = 4;

    // Linear Attention (Gated DeltaNet)
    u32 linear_num_key_heads = 16;
    u32 linear_num_value_heads = 32;
    u32 linear_key_head_dim = 128;
    u32 linear_value_head_dim = 128;
    u32 linear_conv_kernel_dim = 4;

    // Mixture-of-Experts (MoE)
    u32 num_experts = 256;
    u32 num_experts_per_tok = 8;
    u32 moe_intermediate_size = 512;
    u32 shared_expert_intermediate_size = 512;
    bool norm_topk_prob = true;

    // Gated Hyper-Connections (HC)
    u32 hc_count = 4;
    u32 hc_lowrank = 256;

    // Per-Layer Embeddings (PLE / N-gram)
    u32 ple_embed_dim = 128;
    std::vector<u32> ple_layer_ids{1};
    u32 ple_conv_kernel_size = 4;
    u32 ngram_size = 3;
    u64 ngram_vocab_size_base = 10000000ULL;
    u32 heads_per_ngram = 8;
    u32 ple_eos_token_id = 248044;
    std::vector<u64> ple_layer_multipliers;
    std::vector<u64> ple_head_offsets;
    std::vector<u64> ple_head_vocab_sizes;
    u32 split_ngram_parts = 128;
    u32 make_ngram_vocab_size_divisible_by = 512;

    // Explicit per-layer schedule (populated by default_35b_a3b or GGUF metadata)
    std::vector<LayerType> layer_types;

    u32 rot_dim() const noexcept {
        return static_cast<u32>(static_cast<f32>(head_dim) * partial_rotary_factor);
    }

    u32 gqa_group_size() const noexcept {
        return (num_key_value_heads > 0) ? (num_attention_heads / num_key_value_heads) : 0;
    }

    u32 linear_key_dim() const noexcept {
        return linear_num_key_heads * linear_key_head_dim;
    }

    u32 linear_value_dim() const noexcept {
        return linear_num_value_heads * linear_value_head_dim;
    }

    u32 linear_conv_dim() const noexcept {
        return 2u * linear_key_dim() + linear_value_dim();
    }

    bool is_full_attention_layer(u32 layer_idx) const noexcept;
    bool has_ple_layer(u32 layer_idx) const noexcept;
    u32 count_full_attention_layers() const noexcept;
    u32 count_linear_attention_layers() const noexcept;

    Status validate() const;

    static Qwen4Config default_35b_a3b();
    static Result<Qwen4Config> from_gguf(const GgufFile& gguf);
    static Result<Qwen4Config> from_gguf_model_set(const GgufModelSet& model_set);
};

class Qwen4TensorResolver {
public:
    static std::string tensor_name(u32 layer_idx, LayerRole role);
    static std::vector<std::string> candidate_names(u32 layer_idx, LayerRole role);

    static const GgufTensorInfo* resolve(
        const GgufFile& gguf,
        u32 layer_idx,
        LayerRole role);

    static const GgufTensorInfo* resolve(
        const GgufModelSet& model_set,
        u32 layer_idx,
        LayerRole role);
};

}  // namespace wininfer::qwen4
