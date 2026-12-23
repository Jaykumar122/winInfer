// Owner: Agent D (Qwen4 Architecture and MoE)

#include "wininfer/qwen4/qwen4_config.hpp"

#include <algorithm>
#include <array>
#include <string>

namespace wininfer::qwen4 {

namespace {

template <typename LookupFn>
std::vector<std::string> build_arch_prefixes(LookupFn&& lookup) {
    std::vector<std::string> prefixes;
    if (const GgufValue* arch_val = lookup("general.architecture")) {
        if (const std::string* arch = arch_val->as_string(); arch != nullptr && !arch->empty()) {
            prefixes.push_back(*arch + ".");
        }
    }
    for (const char* fallback : {"qwen4exp.", "qwen4_moe.", "qwen4.", "qwen35moe."}) {
        if (std::find(prefixes.begin(), prefixes.end(), fallback) == prefixes.end()) {
            prefixes.emplace_back(fallback);
        }
    }
    return prefixes;
}

template <typename LookupFn>
std::optional<u64> lookup_arch_uint(
    LookupFn&& lookup,
    const std::vector<std::string>& prefixes,
    std::initializer_list<const char*> suffixes) {
    for (const std::string& prefix : prefixes) {
        for (const char* suffix : suffixes) {
            if (const GgufValue* v = lookup(prefix + suffix)) {
                if (auto u = v->as_uint()) {
                    return u;
                }
                if (auto i = v->as_int(); i && *i >= 0) {
                    return static_cast<u64>(*i);
                }
            }
        }
    }
    return std::nullopt;
}

template <typename LookupFn>
std::optional<f64> lookup_arch_float(
    LookupFn&& lookup,
    const std::vector<std::string>& prefixes,
    std::initializer_list<const char*> suffixes) {
    for (const std::string& prefix : prefixes) {
        for (const char* suffix : suffixes) {
            if (const GgufValue* v = lookup(prefix + suffix)) {
                if (auto f = v->as_float()) {
                    return f;
                }
            }
        }
    }
    return std::nullopt;
}

template <typename LookupFn>
std::optional<bool> lookup_arch_bool(
    LookupFn&& lookup,
    const std::vector<std::string>& prefixes,
    std::initializer_list<const char*> suffixes) {
    for (const std::string& prefix : prefixes) {
        for (const char* suffix : suffixes) {
            if (const GgufValue* v = lookup(prefix + suffix)) {
                if (auto b = v->as_bool()) {
                    return b;
                }
            }
        }
    }
    return std::nullopt;
}

template <typename LookupFn>
std::optional<u64> lookup_uint_any(LookupFn&& lookup, std::initializer_list<const char*> keys) {
    for (const char* key : keys) {
        if (const GgufValue* v = lookup(key)) {
            if (auto u = v->as_uint()) {
                return u;
            }
            if (auto i = v->as_int(); i && *i >= 0) {
                return static_cast<u64>(*i);
            }
        }
    }
    return std::nullopt;
}

template <typename LookupFn>
Qwen4Config parse_config_from_lookup(LookupFn&& lookup) {
    Qwen4Config cfg = Qwen4Config::default_35b_a3b();
    const std::vector<std::string> prefixes = build_arch_prefixes(lookup);

    if (auto v = lookup_arch_uint(lookup, prefixes, {"embedding_length"})) {
        cfg.hidden_size = static_cast<u32>(*v);
    }
    if (auto v = lookup_arch_uint(lookup, prefixes, {"embedding_length_per_layer_input"})) {
        cfg.ple_embed_dim = static_cast<u32>(*v);
    }
    if (auto v = lookup_arch_uint(lookup, prefixes, {"block_count"})) {
        cfg.num_hidden_layers = static_cast<u32>(*v);
    }
    // llama.cpp-style GGUFs that embed the MTP layer count it in block_count
    // (`nextn_predict_layers` trailing blocks). Those are draft layers, not decoder layers.
    if (auto v = lookup_arch_uint(lookup, prefixes, {"nextn_predict_layers"})) {
        const u32 nextn = static_cast<u32>(*v);
        if (nextn > 0 && nextn < cfg.num_hidden_layers) {
            cfg.num_hidden_layers -= nextn;
            cfg.embedded_mtp_layers = nextn;
        }
    }
    if (auto v = lookup_arch_uint(lookup, prefixes, {"full_attention_interval"})) {
        cfg.full_attention_interval = static_cast<u32>(*v);
    }
    if (auto v = lookup_arch_uint(lookup, prefixes, {"context_length"})) {
        cfg.max_position_embeddings = static_cast<u32>(*v);
    }
    if (auto v = lookup_arch_uint(lookup, prefixes, {"vocab_size"})) {
        cfg.vocab_size = static_cast<u32>(*v);
    } else if (const GgufValue* tok_val = lookup("tokenizer.ggml.tokens")) {
        if (const GgufArray* arr = tok_val->as_array(); arr != nullptr && !arr->elements.empty()) {
            cfg.vocab_size = static_cast<u32>(arr->elements.size());
        }
    }
    if (auto v = lookup_arch_float(lookup, prefixes, {"attention.layer_norm_rms_epsilon"})) {
        cfg.rms_norm_eps = static_cast<f32>(*v);
    }
    if (auto v = lookup_arch_uint(lookup, prefixes, {"attention.head_count"})) {
        cfg.num_attention_heads = static_cast<u32>(*v);
    }
    if (auto v = lookup_arch_uint(lookup, prefixes, {"attention.head_count_kv"})) {
        cfg.num_key_value_heads = static_cast<u32>(*v);
    }
    if (auto v = lookup_arch_uint(lookup, prefixes, {"attention.key_length", "attention.value_length"})) {
        cfg.head_dim = static_cast<u32>(*v);
    }
    if (auto v = lookup_arch_float(lookup, prefixes, {"rope.freq_base"})) {
        cfg.rope_theta = static_cast<f32>(*v);
    }
    if (auto v = lookup_arch_uint(lookup, prefixes, {"rope.dimension_count"})) {
        if (cfg.head_dim > 0) {
            cfg.partial_rotary_factor = static_cast<f32>(*v) / static_cast<f32>(cfg.head_dim);
        }
    }
    if (auto v = lookup_arch_uint(lookup, prefixes, {"expert_count"})) {
        cfg.num_experts = static_cast<u32>(*v);
    }
    if (auto v = lookup_arch_uint(lookup, prefixes, {"expert_used_count"})) {
        cfg.num_experts_per_tok = static_cast<u32>(*v);
    }
    if (auto v = lookup_arch_uint(lookup, prefixes, {"expert_feed_forward_length"})) {
        cfg.moe_intermediate_size = static_cast<u32>(*v);
    }
    if (auto v = lookup_arch_uint(lookup, prefixes, {"expert_shared_feed_forward_length"})) {
        cfg.shared_expert_intermediate_size = static_cast<u32>(*v);
    }
    if (auto v = lookup_arch_uint(lookup, prefixes, {"ssm.conv_kernel"})) {
        cfg.linear_conv_kernel_dim = static_cast<u32>(*v);
    }
    if (auto v = lookup_arch_uint(lookup, prefixes, {"ssm.state_size"})) {
        cfg.linear_key_head_dim = static_cast<u32>(*v);
        cfg.linear_value_head_dim = static_cast<u32>(*v);
    }
    if (auto v = lookup_arch_uint(lookup, prefixes, {"ssm.group_count"})) {
        cfg.linear_num_key_heads = static_cast<u32>(*v);
    }
    if (auto v = lookup_arch_uint(lookup, prefixes, {"ssm.time_step_rank"})) {
        cfg.linear_num_value_heads = static_cast<u32>(*v);
    }
    if (auto v = lookup_arch_uint(lookup, prefixes, {"attention.indexer.head_count", "indexer_n_heads"})) {
        cfg.indexer_n_heads = static_cast<u32>(*v);
    }
    if (auto v = lookup_arch_uint(lookup, prefixes, {"attention.indexer.head_count_kv", "indexer_kv_heads"})) {
        cfg.indexer_kv_heads = static_cast<u32>(*v);
    }
    if (auto v = lookup_arch_uint(lookup, prefixes, {"attention.indexer.key_length", "indexer_head_dim"})) {
        cfg.indexer_head_dim = static_cast<u32>(*v);
    }
    if (auto v = lookup_arch_uint(lookup, prefixes, {"attention.indexer.top_k", "indexer_budget"})) {
        cfg.indexer_budget = static_cast<u32>(*v);
    }
    if (auto v = lookup_arch_uint(lookup, prefixes, {"hyper_connection.count", "hc_count"})) {
        cfg.hc_count = static_cast<u32>(*v);
    }
    if (auto v = lookup_arch_uint(lookup, prefixes, {"hyper_connection.low_rank", "hc_lowrank"})) {
        cfg.hc_lowrank = static_cast<u32>(*v);
    }
    if (auto v = lookup_arch_uint(lookup, prefixes, {"ple.conv_kernel"})) {
        cfg.ple_conv_kernel_size = static_cast<u32>(*v);
    }
    if (auto v = lookup_arch_uint(lookup, prefixes, {"ple.heads_per_ngram"})) {
        cfg.heads_per_ngram = static_cast<u32>(*v);
    }
    if (auto v = lookup_arch_uint(lookup, prefixes, {"ple.ngram_size"})) {
        cfg.ngram_size = static_cast<u32>(*v);
    }
    if (auto v = lookup_arch_uint(lookup, prefixes, {"ple.eos_token_id"})) {
        cfg.ple_eos_token_id = static_cast<u32>(*v);
    }
    auto load_u64_arr = [&](const char* suffix, std::vector<u64>& out) {
        for (const std::string& prefix : prefixes) {
            if (const GgufValue* val = lookup(prefix + suffix)) {
                if (const GgufArray* arr = val->as_array()) {
                    out.clear();
                    for (const auto& elem : arr->elements) {
                        if (auto u = elem.as_uint()) {
                            out.push_back(*u);
                        } else if (auto i = elem.as_int(); i && *i >= 0) {
                            out.push_back(static_cast<u64>(*i));
                        }
                    }
                    break;
                }
            }
        }
    };
    load_u64_arr("ple.layer_multipliers", cfg.ple_layer_multipliers);
    load_u64_arr("ple.head_offsets", cfg.ple_head_offsets);
    load_u64_arr("ple.head_vocab_sizes", cfg.ple_head_vocab_sizes);
    for (const std::string& prefix : prefixes) {
        if (const GgufValue* ple_layers = lookup(prefix + "ple.layers")) {
            if (const GgufArray* arr = ple_layers->as_array()) {
                cfg.ple_layer_ids.clear();
                for (u32 idx = 0; idx < static_cast<u32>(arr->elements.size()); ++idx) {
                    const auto& elem = arr->elements[idx];
                    if (auto b = elem.as_bool()) {
                        if (*b) {
                            cfg.ple_layer_ids.push_back(idx);
                        }
                    } else if (auto u = elem.as_uint()) {
                        cfg.ple_layer_ids.push_back(static_cast<u32>(*u));
                    } else if (auto i = elem.as_int(); i && *i >= 0) {
                        cfg.ple_layer_ids.push_back(static_cast<u32>(*i));
                    }
                }
                break;
            }
        }
    }
    if (auto v = lookup_uint_any(lookup, {"tokenizer.ggml.bos_token_id"})) {
        cfg.bos_token_id = static_cast<u32>(*v);
    }
    if (auto v = lookup_uint_any(lookup, {"tokenizer.ggml.eos_token_id"})) {
        cfg.eos_token_id = static_cast<u32>(*v);
    }
    if (auto b = lookup_arch_bool(lookup, prefixes, {"tie_word_embeddings"})) {
        cfg.tie_word_embeddings = *b;
    }

    // Rebuild layer_types schedule if block_count or interval changed.
    cfg.layer_types.resize(cfg.num_hidden_layers);
    for (u32 i = 0; i < cfg.num_hidden_layers; ++i) {
        const bool is_full = (cfg.full_attention_interval > 0) &&
                             (((i + 1u) % cfg.full_attention_interval) == 0u);
        cfg.layer_types[i] = is_full ? LayerType::FullAttention : LayerType::LinearAttention;
    }

    return cfg;
}

}  // namespace

bool Qwen4Config::is_full_attention_layer(u32 layer_idx) const noexcept {
    if (layer_idx < layer_types.size()) {
        return layer_types[layer_idx] == LayerType::FullAttention;
    }
    if (full_attention_interval == 0) {
        return true;
    }
    return ((layer_idx + 1u) % full_attention_interval) == 0u;
}

bool Qwen4Config::has_ple_layer(u32 layer_idx) const noexcept {
    return std::find(ple_layer_ids.begin(), ple_layer_ids.end(), layer_idx) != ple_layer_ids.end();
}

u32 Qwen4Config::count_full_attention_layers() const noexcept {
    u32 count = 0;
    for (u32 i = 0; i < num_hidden_layers; ++i) {
        if (is_full_attention_layer(i)) {
            ++count;
        }
    }
    return count;
}

u32 Qwen4Config::count_linear_attention_layers() const noexcept {
    return num_hidden_layers - count_full_attention_layers();
}

Status Qwen4Config::validate() const {
    if (hidden_size == 0 || num_hidden_layers == 0 || vocab_size == 0) {
        return Status::error(StatusCode::InvalidArgument, "Qwen4Config: core dimensions must be non-zero");
    }
    if (num_attention_heads == 0 || num_key_value_heads == 0 ||
        (num_attention_heads % num_key_value_heads) != 0) {
        return Status::error(StatusCode::InvalidArgument, "Qwen4Config: invalid GQA head configuration");
    }
    if (head_dim == 0 || rot_dim() == 0 || rot_dim() > head_dim || (rot_dim() % 2) != 0) {
        return Status::error(StatusCode::InvalidArgument, "Qwen4Config: invalid partial RoPE dimensions");
    }
    if (linear_num_key_heads == 0 || linear_num_value_heads == 0 ||
        (linear_num_value_heads % linear_num_key_heads) != 0) {
        return Status::error(StatusCode::InvalidArgument, "Qwen4Config: invalid DeltaNet head configuration");
    }
    if (linear_conv_kernel_dim == 0) {
        return Status::error(StatusCode::InvalidArgument, "Qwen4Config: conv kernel dim must be non-zero");
    }
    if (num_experts == 0 || num_experts_per_tok == 0 || num_experts_per_tok > num_experts) {
        return Status::error(StatusCode::InvalidArgument, "Qwen4Config: invalid MoE expert configuration");
    }
    return Status::ok();
}

Qwen4Config Qwen4Config::default_35b_a3b() {
    Qwen4Config cfg;
    cfg.layer_types.resize(cfg.num_hidden_layers);
    for (u32 i = 0; i < cfg.num_hidden_layers; ++i) {
        const bool is_full = ((i + 1u) % cfg.full_attention_interval) == 0u;
        cfg.layer_types[i] = is_full ? LayerType::FullAttention : LayerType::LinearAttention;
    }
    return cfg;
}

Result<Qwen4Config> Qwen4Config::from_gguf(const GgufFile& gguf) {
    Qwen4Config cfg = parse_config_from_lookup([&](std::string_view key) {
        return gguf.get_metadata(key);
    });
    Status st = cfg.validate();
    if (!st.is_ok()) {
        return st;
    }
    return cfg;
}

Result<Qwen4Config> Qwen4Config::from_gguf_model_set(const GgufModelSet& model_set) {
    Qwen4Config cfg = parse_config_from_lookup([&](std::string_view key) {
        return model_set.get_metadata(key);
    });
    Status st = cfg.validate();
    if (!st.is_ok()) {
        return st;
    }
    return cfg;
}

std::string Qwen4TensorResolver::tensor_name(u32 layer_idx, LayerRole role) {
    const std::string prefix = "blk." + std::to_string(layer_idx) + ".";
    switch (role) {
        case LayerRole::TokenEmbd:        return "token_embd.weight";
        case LayerRole::OutputNorm:       return "output_norm.weight";
        case LayerRole::Output:           return "output.weight";

        case LayerRole::AttnNorm:         return prefix + "attn_norm.weight";
        case LayerRole::PostAttnNorm:     return prefix + "post_attention_norm.weight";
        case LayerRole::HcPre:            return prefix + "hc_pre.weight";
        case LayerRole::HcPost:           return prefix + "hc_post.weight";
        case LayerRole::HcRes:            return prefix + "hc_res.weight";

        case LayerRole::AttnQ:            return prefix + "attn_q.weight";
        case LayerRole::AttnK:            return prefix + "attn_k.weight";
        case LayerRole::AttnV:            return prefix + "attn_v.weight";
        case LayerRole::AttnOutput:       return prefix + "attn_output.weight";
        case LayerRole::AttnQNorm:        return prefix + "attn_q_norm.weight";
        case LayerRole::AttnKNorm:        return prefix + "attn_k_norm.weight";
        case LayerRole::AttnOutputGate:   return prefix + "attn_gate.weight";
        case LayerRole::IndexerQ:         return prefix + "attn_indexer_q.weight";
        case LayerRole::IndexerK:         return prefix + "attn_indexer_k.weight";
        case LayerRole::IndexerScore:     return prefix + "attn_indexer_score.weight";

        case LayerRole::LinearQkv:        return prefix + "attn_qkv.weight";
        case LayerRole::LinearConv1d:     return prefix + "ssm_conv1d.weight";
        case LayerRole::LinearAlpha:      return prefix + "ssm_alpha.weight";
        case LayerRole::LinearBeta:       return prefix + "ssm_beta.weight";
        case LayerRole::LinearNorm:       return prefix + "ssm_norm.weight";
        case LayerRole::LinearOut:        return prefix + "ssm_out.weight";
        case LayerRole::LinearGate:       return prefix + "ssm_gate.weight";

        case LayerRole::FfnGateInp:       return prefix + "ffn_gate_inp.weight";
        case LayerRole::FfnGateExps:      return prefix + "ffn_gate_exps.weight";
        case LayerRole::FfnUpExps:        return prefix + "ffn_up_exps.weight";
        case LayerRole::FfnDownExps:      return prefix + "ffn_down_exps.weight";
        case LayerRole::FfnGateShexp:     return prefix + "ffn_gate_shexp.weight";
        case LayerRole::FfnUpShexp:       return prefix + "ffn_up_shexp.weight";
        case LayerRole::FfnDownShexp:     return prefix + "ffn_down_shexp.weight";
        case LayerRole::FfnGateShexpGate: return prefix + "ffn_gate_inp_shexp.weight";

        case LayerRole::PleEmbd:          return prefix + "ple_embd.weight";
        case LayerRole::PleProj:          return prefix + "ple_proj.weight";
        case LayerRole::PleConv:          return prefix + "ple_conv.weight";
    }
    return {};
}

std::vector<std::string> Qwen4TensorResolver::candidate_names(u32 layer_idx, LayerRole role) {
    std::vector<std::string> names;
    names.push_back(tensor_name(layer_idx, role));

    const std::string blk = "blk." + std::to_string(layer_idx) + ".";
    const std::string hf = "model.language_model.layers." + std::to_string(layer_idx) + ".";

    switch (role) {
        case LayerRole::TokenEmbd:
            names.emplace_back("model.language_model.embed_tokens.weight");
            break;
        case LayerRole::OutputNorm:
            names.emplace_back("model.language_model.norm.weight");
            break;
        case LayerRole::Output:
            names.emplace_back("lm_head.weight");
            break;
        case LayerRole::AttnNorm:
            names.push_back(hf + "input_layernorm.weight");
            break;
        case LayerRole::PostAttnNorm:
            names.push_back(blk + "ffn_norm.weight");
            names.push_back(hf + "post_attention_layernorm.weight");
            break;
        case LayerRole::LinearQkv:
            names.push_back(blk + "ssm_in.weight");
            names.push_back(hf + "linear_attn.in_proj_qkv.weight");
            break;
        case LayerRole::LinearAlpha:
            names.push_back(blk + "ssm_a");
            names.push_back(hf + "linear_attn.in_proj_a.weight");
            break;
        case LayerRole::LinearBeta:
            names.push_back(blk + "ssm_dt.bias");
            names.push_back(hf + "linear_attn.in_proj_b.weight");
            break;
        case LayerRole::LinearGate:
            names.push_back(hf + "linear_attn.in_proj_z.weight");
            break;
        case LayerRole::FfnGateInp:
            names.push_back(hf + "mlp.gate.weight");
            break;
        case LayerRole::FfnGateShexpGate:
            names.push_back(blk + "ffn_gate_shexp_gate.weight");
            names.push_back(hf + "mlp.shared_expert_gate.weight");
            break;
        default:
            break;
    }
    return names;
}

const GgufTensorInfo* Qwen4TensorResolver::resolve(
    const GgufFile& gguf,
    u32 layer_idx,
    LayerRole role) {
    for (const auto& name : candidate_names(layer_idx, role)) {
        if (const GgufTensorInfo* info = gguf.find_tensor(name)) {
            return info;
        }
    }
    return nullptr;
}

const GgufTensorInfo* Qwen4TensorResolver::resolve(
    const GgufModelSet& model_set,
    u32 layer_idx,
    LayerRole role) {
    for (const auto& name : candidate_names(layer_idx, role)) {
        if (const GgufTensorInfo* info = model_set.find_tensor(name)) {
            return info;
        }
    }
    return nullptr;
}

}  // namespace wininfer::qwen4
