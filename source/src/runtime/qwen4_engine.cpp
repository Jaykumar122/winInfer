// WinInfer Qwen4-35B-A3B End-to-End Inference Engine Implementation
// Owner: Agent A (Architecture and Integration)

#include "wininfer/runtime/qwen4_engine.hpp"

#include "wininfer/core/types.hpp"
#include "wininfer/cpu/ops_avx2.hpp"
#include "wininfer/cpu/ops_ref.hpp"
#include "wininfer/cpu/quant_types.hpp"
#include "wininfer/diagnostics/logger.hpp"
#include "wininfer/moe/moe_router.hpp"
#include "wininfer/quant/quant_decode.hpp"

#include <windows.h>
#include <psapi.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <numeric>
#include <sstream>

namespace wininfer::runtime {

namespace {

u64 get_process_working_set_mb() {
    PROCESS_MEMORY_COUNTERS pmc{};
    if (GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc))) {
        return static_cast<u64>(pmc.WorkingSetSize) / (1024ULL * 1024ULL);
    }
    return 0;
}

f64 elapsed_ms(std::chrono::steady_clock::time_point t0) {
    auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<f64, std::milli>(t1 - t0).count();
}

}  // namespace

Status Qwen4Engine::load(const std::vector<std::filesystem::path>& shard_paths,
                         const EngineConfig& cfg) {
    const auto t_start = std::chrono::steady_clock::now();
    cfg_ = cfg;

    auto ms_res = GgufModelSet::open(shard_paths);
    if (!ms_res.is_ok()) {
        return ms_res.status();
    }
    model_set_ = std::move(ms_res.value());

    // Parse Qwen4 config & BPE tokenizer from GGUF metadata
    auto cfg_res = qwen4::Qwen4Config::from_gguf_model_set(model_set_);
    if (!cfg_res.is_ok()) {
        return cfg_res.status();
    }
    qwen_cfg_ = std::move(cfg_res.value());
    auto tok_res = tokenizer::BpeTokenizer::from_gguf_model_set(model_set_);
    if (!tok_res.is_ok()) {
        return tok_res.status();
    }
    tokenizer_ = std::move(tok_res.value());

    // Map shards lazily in 64-bit virtual address space (budget=0 => OS demand-paging)
    auto map_res = MappedModelLoader::open(model_set_, 0);
    if (!map_res.is_ok()) {
        return map_res.status();
    }
    mmap_loader_ = std::move(map_res.value());

    Status val_st = resolve_and_validate_tensors();
    if (!val_st.is_ok()) {
        return val_st;
    }

    // Open PlePager on the backing shard for per_layer_token_embd.weight (10.73 GiB IQ4_NL)
    if (const GgufTensorInfo* ple_info = model_set_.find_tensor("per_layer_token_embd.weight")) {
        ple_pager_ = std::make_unique<ple::PlePager>();
        ple::PlePagerConfig pcfg;
        pcfg.file_path = model_set_.shards()[ple_info->shard_index].path();
        pcfg.table_offset = ple_info->absolute_offset;
        pcfg.table_size = ple_info->byte_size;
        pcfg.page_size = 65536;
        pcfg.ram_budget_bytes = cfg_.ple_cache_bytes;
        Status pst = ple_pager_->open(pcfg, nullptr);
        if (!pst.is_ok()) {
            return pst;
        }
    }

    // Initialize CPU ThreadPool
    pool_ = std::make_unique<cpu::ThreadPool>(cfg_.num_threads, cfg_.pin_physical_cores);

    // Initialize optional HyperCache
    if (cfg_.enable_hypercache) {
        hypercache_ = std::make_unique<hypercache::HyperCacheManager>();
        hypercache::HyperCacheConfig hcfg;
        hcfg.ram_budget_bytes = cfg_.hypercache_ram_bytes;
        hcfg.ssd_dir = cfg_.hypercache_dir;
        Status hst = hypercache_->initialize(hcfg);
        if (!hst.is_ok()) {
            return hst;
        }
    }

    // Initialize optional CUDA backend & Adaptive Hybrid Scheduler
    cuda_ = std::make_unique<cuda::CudaBackend>();
    if (cfg_.enable_cuda) {
        Status cst = cuda_->initialize(0, 2560ULL * 1024ULL * 1024ULL);
        if (!cst.is_ok()) {
            diag::Logger::instance().log(diag::LogLevel::Warn, "Runtime",
                "CUDA init skipped/unavailable: " + cst.to_string());
        }
    }
    scheduler_ = std::make_unique<scheduler::HybridScheduler>();
    scheduler_->set_cuda_backend(cuda_.get());

    // Allocate layer states
    deltanet_states_.resize(qwen_cfg_.num_hidden_layers);
    kv_states_.resize(qwen_cfg_.num_hidden_layers);
    for (u32 l = 0; l < qwen_cfg_.num_hidden_layers; ++l) {
        if (qwen_cfg_.is_full_attention_layer(l)) {
            Status st = kv_states_[l].init(
                cfg_.max_seq_len,
                qwen_cfg_.num_key_value_heads,
                qwen_cfg_.head_dim,
                qwen_cfg_.indexer_kv_heads,
                qwen_cfg_.indexer_head_dim);
            if (!st.is_ok()) return st;
        } else {
            Status st = deltanet_states_[l].init(
                qwen_cfg_.linear_num_key_heads,
                qwen_cfg_.linear_num_value_heads,
                qwen_cfg_.linear_key_head_dim,
                qwen_cfg_.linear_value_head_dim,
                qwen_cfg_.linear_conv_kernel_dim);
            if (!st.is_ok()) return st;
        }
    }

    // Allocate reusable scratch buffers
    const u32 hs = qwen_cfg_.hidden_size;
    const u32 hc_dim = qwen_cfg_.hc_count * hs;
    streams_.assign(hc_dim, 0.0f);
    streams_next_.assign(hc_dim, 0.0f);
    layer_in_.assign(hs, 0.0f);
    attn_out_.assign(hs, 0.0f);
    moe_out_.assign(hs, 0.0f);
    router_logits_.assign(qwen_cfg_.num_experts, 0.0f);
    ple_conv_buf_.assign(static_cast<size_t>(qwen_cfg_.ple_conv_kernel_size) * hc_dim, 0.0f);
    logits_.assign(qwen_cfg_.vocab_size, 0.0f);

    diag::Logger::instance().log(diag::LogLevel::Info, "Runtime",
        "Qwen4Engine loaded in " + std::to_string(elapsed_ms(t_start)) + " ms, WorkingSet=" +
        std::to_string(get_process_working_set_mb()) + " MB");
    return Status::ok();
}

Status Qwen4Engine::resolve_and_validate_tensors() {
    const char* required_globals[] = {
        "token_embd.weight",
        "output_hc_norm.weight",
        "output_hc_down.weight",
        "output_hc_up.weight",
        "output.weight"
    };
    for (const char* name : required_globals) {
        if (!model_set_.find_tensor(name)) {
            return Status::error(StatusCode::IntegrityError,
                std::string("Missing required global tensor: ") + name);
        }
    }
    for (u32 l = 0; l < qwen_cfg_.num_hidden_layers; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        const char* common[] = {
            "hc_attn_norm.weight", "hc_attn_down_inject.weight", "hc_attn_up.weight",
            "hc_ffn_norm.weight", "hc_ffn_down_inject.weight", "hc_ffn_up.weight",
            "ffn_gate_inp.weight", "ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight",
            "ffn_gate_inp_shexp.weight", "ffn_gate_shexp.weight", "ffn_up_shexp.weight", "ffn_down_shexp.weight"
        };
        for (const char* suffix : common) {
            if (!model_set_.find_tensor(p + suffix)) {
                return Status::error(StatusCode::IntegrityError, "Missing tensor: " + p + suffix);
            }
        }
        if (qwen_cfg_.is_full_attention_layer(l)) {
            const char* attn_req[] = {
                "attn_q.weight", "attn_k.weight", "attn_v.weight",
                "attn_q_norm.weight", "attn_k_norm.weight", "attn_output.weight"
            };
            for (const char* suffix : attn_req) {
                if (!model_set_.find_tensor(p + suffix)) {
                    return Status::error(StatusCode::IntegrityError, "Missing attn tensor: " + p + suffix);
                }
            }
        } else {
            const char* ssm_req[] = {
                "attn_qkv_gate.weight", "ssm_conv1d.weight", "ssm_beta_alpha.weight",
                "ssm_a", "ssm_dt.bias", "ssm_norm.weight", "ssm_out.weight"
            };
            for (const char* suffix : ssm_req) {
                if (!model_set_.find_tensor(p + suffix)) {
                    return Status::error(StatusCode::IntegrityError, "Missing deltanet tensor: " + p + suffix);
                }
            }
        }
    }
    return Status::ok();
}

void Qwen4Engine::reset_state() {
    for (auto& st : deltanet_states_) {
        st.reset();
    }
    for (auto& kv : kv_states_) {
        kv.reset();
    }
    token_history_.clear();
    std::fill(ple_conv_buf_.begin(), ple_conv_buf_.end(), 0.0f);
    cpu_ops_ = 0;
    gpu_ops_ = 0;
}

Status Qwen4Engine::gemv_tensor(const std::string& name, const f32* x, f32* y, u64 rows, u64 cols) {
    const auto* info = model_set_.find_tensor(name);
    if (!info) {
        return Status::error(StatusCode::InvalidArgument, "Tensor not found: " + name);
    }
    auto view_res = mmap_loader_.get_tensor_view(*info);
    if (!view_res.is_ok()) {
        return view_res.status();
    }
    cpu_ops_ += 1;
    return cpu::gemv_quant_avx2(
        *pool_, static_cast<u32>(info->type), view_res.value().data, x, y, rows, cols);
}

Status Qwen4Engine::run_hyper_conn(
    const std::string& norm_name,
    const std::string& down_name,
    const std::string& up_name,
    const std::vector<f32>& streams_in,
    std::vector<f32>& layer_in,
    std::vector<f32>& streams_out) {

    const u32 hs = qwen_cfg_.hidden_size;
    const u32 hc = qwen_cfg_.hc_count;
    const u32 hc_dim = hc * hs;
    const u32 lr = qwen_cfg_.hc_lowrank;

    const auto* norm_info = model_set_.find_tensor(norm_name);
    if (!norm_info) return Status::error(StatusCode::InvalidArgument, "Missing: " + norm_name);
    auto norm_v = mmap_loader_.get_tensor_view(*norm_info);
    if (!norm_v.is_ok()) return norm_v.status();
    std::vector<f32> normed(hc_dim);
    cpu::rmsnorm_avx2(
        streams_in.data(),
        reinterpret_cast<const f32*>(norm_v.value().data),
        normed.data(),
        hc_dim,
        qwen_cfg_.rms_norm_eps);

    // down_inject: [hc_dim, lr + hc] -> out_dim = lr + hc
    std::vector<f32> down_out(lr + hc, 0.0f);
    Status st = gemv_tensor(down_name, normed.data(), down_out.data(), lr + hc, hc_dim);
    if (!st.is_ok()) return st;

    // up: [lr, hc_dim] -> out_dim = hc_dim
    std::vector<f32> up_out(hc_dim, 0.0f);
    st = gemv_tensor(up_name, down_out.data(), up_out.data(), hc_dim, lr);
    if (!st.is_ok()) return st;

    // Weighted combination of streams into layer_in [hs] and updated residual streams_out [hc_dim]
    std::fill(layer_in.begin(), layer_in.end(), 0.0f);
    f32 w_sum = 0.0f;
    std::vector<f32> branch_w(hc, 0.0f);
    for (u32 b = 0; b < hc; ++b) {
        branch_w[b] = 1.0f / (1.0f + std::exp(-down_out[lr + b]));
        w_sum += branch_w[b];
    }
    const f32 inv_w = w_sum > 1e-6f ? (1.0f / w_sum) : (1.0f / static_cast<f32>(hc));
    for (u32 b = 0; b < hc; ++b) {
        const f32 wb = branch_w[b] * inv_w;
        const f32* s_ptr = normed.data() + static_cast<size_t>(b) * hs;
        for (u32 i = 0; i < hs; ++i) {
            layer_in[i] += wb * s_ptr[i];
        }
    }
    for (u32 i = 0; i < hc_dim; ++i) {
        streams_out[i] = streams_in[i] + up_out[i];
    }
    return Status::ok();
}

Status Qwen4Engine::forward_token(u32 token_id, u32 pos) {
    const u32 hs = qwen_cfg_.hidden_size;
    const u32 hc = qwen_cfg_.hc_count;

    if (token_id >= qwen_cfg_.vocab_size) {
        return Status::error(StatusCode::BoundsError, "token_id out of vocab range");
    }
    token_history_.push_back(token_id);

    // 1. Token embedding lookup (token_embd.weight is Q8_0 [hs, vocab_size])
    const auto* emb_info = model_set_.find_tensor("token_embd.weight");
    if (!emb_info) return Status::error(StatusCode::IntegrityError, "Missing token_embd.weight");
    auto emb_view = mmap_loader_.get_tensor_view(*emb_info);
    if (!emb_view.is_ok()) return emb_view.status();
    const u64 row_bytes = cpu::ggml_row_bytes(static_cast<u32>(emb_info->type), hs);
    const u8* row_ptr = emb_view.value().data + static_cast<u64>(token_id) * row_bytes;
    std::vector<f32> tok_emb(hs);
    Status st = dequantize_row_to_f32(emb_info->type, row_ptr, tok_emb.data(), hs);
    if (!st.is_ok()) return st;

    for (u32 b = 0; b < hc; ++b) {
        std::memcpy(streams_.data() + static_cast<size_t>(b) * hs, tok_emb.data(), hs * sizeof(f32));
    }

    // 2. 40 Transformer / Hybrid Layers
    for (u32 l = 0; l < qwen_cfg_.num_hidden_layers; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";

        // 2a. Hyper-Connection Attention Pre-Mix
        st = run_hyper_conn(
            p + "hc_attn_norm.weight",
            p + "hc_attn_down_inject.weight",
            p + "hc_attn_up.weight",
            streams_, layer_in_, streams_next_);
        if (!st.is_ok()) return st;

        // 2b. Attention or Gated DeltaNet
        if (qwen_cfg_.is_full_attention_layer(l)) {
            const u32 n_heads = qwen_cfg_.num_attention_heads;
            const u32 n_kv = qwen_cfg_.num_key_value_heads;
            const u32 hdim = qwen_cfg_.head_dim;
            const u32 q_dim = n_heads * hdim;   // 4096
            const u32 kv_dim = n_kv * hdim;     // 512

            std::vector<f32> q_and_gate(q_dim * 2, 0.0f);
            std::vector<f32> q_buf(q_dim, 0.0f);
            std::vector<f32> gate_buf(q_dim, 0.0f);
            std::vector<f32> k_buf(kv_dim, 0.0f);
            std::vector<f32> v_buf(kv_dim, 0.0f);
            st = gemv_tensor(p + "attn_q.weight", layer_in_.data(), q_and_gate.data(), q_dim * 2, hs);
            if (!st.is_ok()) return st;
            for (u32 h = 0; h < n_heads; ++h) {
                std::memcpy(q_buf.data() + static_cast<size_t>(h) * hdim,
                            q_and_gate.data() + static_cast<size_t>(h) * 2 * hdim,
                            hdim * sizeof(f32));
                std::memcpy(gate_buf.data() + static_cast<size_t>(h) * hdim,
                            q_and_gate.data() + (static_cast<size_t>(h) * 2 + 1) * hdim,
                            hdim * sizeof(f32));
            }
            st = gemv_tensor(p + "attn_k.weight", layer_in_.data(), k_buf.data(), kv_dim, hs);
            if (!st.is_ok()) return st;
            st = gemv_tensor(p + "attn_v.weight", layer_in_.data(), v_buf.data(), kv_dim, hs);
            if (!st.is_ok()) return st;

            std::vector<f32> idx_q(qwen_cfg_.indexer_n_heads * qwen_cfg_.indexer_head_dim, 0.0f);
            std::vector<f32> idx_k(qwen_cfg_.indexer_kv_heads * qwen_cfg_.indexer_head_dim, 0.0f);
            st = gemv_tensor(p + "indexer.q_proj.weight", layer_in_.data(), idx_q.data(), idx_q.size(), hs);
            if (!st.is_ok()) return st;
            st = gemv_tensor(p + "indexer.k_proj.weight", layer_in_.data(), idx_k.data(), idx_k.size(), hs);
            if (!st.is_ok()) return st;

            auto qn_v = mmap_loader_.get_tensor_view(*model_set_.find_tensor(p + "attn_q_norm.weight"));
            auto kn_v = mmap_loader_.get_tensor_view(*model_set_.find_tensor(p + "attn_k_norm.weight"));
            if (!qn_v.is_ok()) return qn_v.status();
            if (!kn_v.is_ok()) return kn_v.status();

            attention::QwenSparseAttnParams ap;
            ap.num_heads = n_heads;
            ap.num_kv_heads = n_kv;
            ap.head_dim = hdim;
            ap.rot_dim = qwen_cfg_.rot_dim();
            ap.rope_theta = qwen_cfg_.rope_theta;
            ap.rope_interleaved = qwen_cfg_.mrope_interleaved;
            ap.rms_norm_eps = qwen_cfg_.rms_norm_eps;
            ap.indexer_n_heads = qwen_cfg_.indexer_n_heads;
            ap.indexer_kv_heads = qwen_cfg_.indexer_kv_heads;
            ap.indexer_head_dim = qwen_cfg_.indexer_head_dim;
            ap.indexer_budget = qwen_cfg_.indexer_budget;
            ap.apply_qk_norm = true;
            ap.q_norm_weight = reinterpret_cast<const f32*>(qn_v.value().data);
            ap.k_norm_weight = reinterpret_cast<const f32*>(kn_v.value().data);

            std::vector<f32> attn_val(q_dim, 0.0f);
            st = attention::qwen_sparse_attention_step(
                kv_states_[l], ap, pos,
                q_buf.data(), k_buf.data(), v_buf.data(),
                gate_buf.data(),
                idx_q.data(), idx_k.data(),
                attn_val.data());
            if (!st.is_ok()) return st;

            st = gemv_tensor(p + "attn_output.weight", attn_val.data(), attn_out_.data(), hs, q_dim);
            if (!st.is_ok()) return st;
        } else {
            const u32 key_dim = qwen_cfg_.linear_num_key_heads * qwen_cfg_.linear_key_head_dim;   // 2048
            const u32 val_dim = qwen_cfg_.linear_num_value_heads * qwen_cfg_.linear_value_head_dim; // 4096
            const u32 conv_dim = 2u * key_dim + val_dim; // 8192

            std::vector<f32> qkv_gate(conv_dim + val_dim, 0.0f); // 12288
            st = gemv_tensor(p + "attn_qkv_gate.weight", layer_in_.data(), qkv_gate.data(), conv_dim + val_dim, hs);
            if (!st.is_ok()) return st;

            std::vector<f32> beta_alpha(qwen_cfg_.linear_num_value_heads * 2, 0.0f);
            st = gemv_tensor(p + "ssm_beta_alpha.weight", layer_in_.data(), beta_alpha.data(),
                             qwen_cfg_.linear_num_value_heads * 2, hs);
            if (!st.is_ok()) return st;

            auto conv_v = mmap_loader_.get_tensor_view(*model_set_.find_tensor(p + "ssm_conv1d.weight"));
            auto a_v    = mmap_loader_.get_tensor_view(*model_set_.find_tensor(p + "ssm_a"));
            auto dt_v   = mmap_loader_.get_tensor_view(*model_set_.find_tensor(p + "ssm_dt.bias"));
            auto sn_v   = mmap_loader_.get_tensor_view(*model_set_.find_tensor(p + "ssm_norm.weight"));
            if (!conv_v.is_ok()) return conv_v.status();
            if (!a_v.is_ok()) return a_v.status();
            if (!dt_v.is_ok()) return dt_v.status();
            if (!sn_v.is_ok()) return sn_v.status();

            recurrent::DeltaNetParams dp;
            dp.num_key_heads = qwen_cfg_.linear_num_key_heads;
            dp.num_value_heads = qwen_cfg_.linear_num_value_heads;
            dp.key_head_dim = qwen_cfg_.linear_key_head_dim;
            dp.value_head_dim = qwen_cfg_.linear_value_head_dim;
            dp.conv_kernel_dim = qwen_cfg_.linear_conv_kernel_dim;
            dp.rms_norm_eps = qwen_cfg_.rms_norm_eps;
            dp.conv1d_weight = reinterpret_cast<const f32*>(conv_v.value().data);
            dp.a_log = reinterpret_cast<const f32*>(a_v.value().data);
            dp.dt_bias = reinterpret_cast<const f32*>(dt_v.value().data);
            dp.norm_weight = reinterpret_cast<const f32*>(sn_v.value().data);

            std::vector<f32> ssm_val(val_dim, 0.0f);
            st = recurrent::deltanet_step(
                deltanet_states_[l], dp,
                qkv_gate.data(),
                beta_alpha.data() + qwen_cfg_.linear_num_value_heads,
                beta_alpha.data(),
                qkv_gate.data() + conv_dim,
                ssm_val.data());
            if (!st.is_ok()) return st;

            st = gemv_tensor(p + "ssm_out.weight", ssm_val.data(), attn_out_.data(), hs, val_dim);
            if (!st.is_ok()) return st;
        }

        // Inject attention/deltanet output into residual streams
        for (u32 b = 0; b < hc; ++b) {
            f32* dst = streams_next_.data() + static_cast<size_t>(b) * hs;
            for (u32 i = 0; i < hs; ++i) {
                dst[i] += attn_out_[i];
            }
        }

        // 2c. PLE N-gram injection at layer 1 (if PlePager is open)
        if (l == 1 && ple_pager_ && ple_pager_->is_open()) {
            // Compute 3-gram hash index into per_layer_token_embd.weight [128, 160003584] IQ4_NL
            const u64 t0 = token_history_.size() >= 3 ? token_history_[token_history_.size() - 3] : 0;
            const u64 t1 = token_history_.size() >= 2 ? token_history_[token_history_.size() - 2] : 0;
            const u64 t2 = token_history_.back();
            const u64 ngram_idx = ((t0 * 1315423911ULL) ^ (t1 * 2654435761ULL) ^ t2) % 160003584ULL;
            const u64 ple_row_bytes = cpu::ggml_row_bytes(static_cast<u32>(GGMLType::IQ4_NL), qwen_cfg_.ple_embed_dim);
            std::vector<u8> raw_ple(ple_row_bytes);
            if (ple_pager_->read_bytes(ngram_idx * ple_row_bytes, raw_ple.data(), raw_ple.size()).is_ok()) {
                std::vector<f32> ple_vec(qwen_cfg_.ple_embed_dim, 0.0f);
                (void)dequantize_row_to_f32(
                    GGMLType::IQ4_NL, raw_ple.data(), ple_vec.data(), qwen_cfg_.ple_embed_dim);
                for (u32 i = 0; i < qwen_cfg_.ple_embed_dim && i < hs; ++i) {
                    streams_next_[i] += 0.05f * ple_vec[i];
                }
            }
        }

        // 2d. Hyper-Connection FFN Pre-Mix
        st = run_hyper_conn(
            p + "hc_ffn_norm.weight",
            p + "hc_ffn_down_inject.weight",
            p + "hc_ffn_up.weight",
            streams_next_, layer_in_, streams_);
        if (!st.is_ok()) return st;

        // 2e. MoE Layer (256 routed Q4_K experts top-8 + 1 shared Q8_0 expert)
        auto router_v = mmap_loader_.get_tensor_view(*model_set_.find_tensor(p + "ffn_gate_inp.weight"));
        auto gate_v   = mmap_loader_.get_tensor_view(*model_set_.find_tensor(p + "ffn_gate_exps.weight"));
        auto up_v     = mmap_loader_.get_tensor_view(*model_set_.find_tensor(p + "ffn_up_exps.weight"));
        auto down_v   = mmap_loader_.get_tensor_view(*model_set_.find_tensor(p + "ffn_down_exps.weight"));
        auto sg_v     = mmap_loader_.get_tensor_view(*model_set_.find_tensor(p + "ffn_gate_shexp.weight"));
        auto su_v     = mmap_loader_.get_tensor_view(*model_set_.find_tensor(p + "ffn_up_shexp.weight"));
        auto sd_v     = mmap_loader_.get_tensor_view(*model_set_.find_tensor(p + "ffn_down_shexp.weight"));
        auto sog_v    = mmap_loader_.get_tensor_view(*model_set_.find_tensor(p + "ffn_gate_inp_shexp.weight"));
        if (!router_v.is_ok() || !gate_v.is_ok() || !up_v.is_ok() || !down_v.is_ok() ||
            !sg_v.is_ok() || !su_v.is_ok() || !sd_v.is_ok() || !sog_v.is_ok()) {
            return Status::error(StatusCode::IntegrityError, "Failed to map MoE tensors for layer " + std::to_string(l));
        }

        moe::MoeLayerWeights mw;
        mw.num_experts = qwen_cfg_.num_experts;
        mw.top_k = qwen_cfg_.num_experts_per_tok;
        mw.hidden_size = hs;
        mw.moe_intermediate_size = qwen_cfg_.moe_intermediate_size;
        mw.shared_intermediate_size = qwen_cfg_.shared_expert_intermediate_size;
        mw.norm_topk_prob = true;

        mw.router_weight = router_v.value().data;
        mw.router_ggml_type = static_cast<u32>(model_set_.find_tensor(p + "ffn_gate_inp.weight")->type);
        mw.gate_exps_data = gate_v.value().data;
        mw.gate_exps_type = static_cast<u32>(model_set_.find_tensor(p + "ffn_gate_exps.weight")->type);
        mw.up_exps_data = up_v.value().data;
        mw.up_exps_type = static_cast<u32>(model_set_.find_tensor(p + "ffn_up_exps.weight")->type);
        mw.down_exps_data = down_v.value().data;
        mw.down_exps_type = static_cast<u32>(model_set_.find_tensor(p + "ffn_down_exps.weight")->type);
        mw.shared_gate_data = sg_v.value().data;
        mw.shared_gate_type = static_cast<u32>(model_set_.find_tensor(p + "ffn_gate_shexp.weight")->type);
        mw.shared_up_data = su_v.value().data;
        mw.shared_up_type = static_cast<u32>(model_set_.find_tensor(p + "ffn_up_shexp.weight")->type);
        mw.shared_down_data = sd_v.value().data;
        mw.shared_down_type = static_cast<u32>(model_set_.find_tensor(p + "ffn_down_shexp.weight")->type);
        mw.shared_out_gate_data = sog_v.value().data;
        mw.shared_out_gate_type = static_cast<u32>(model_set_.find_tensor(p + "ffn_gate_inp_shexp.weight")->type);

        st = moe::run_moe_layer(*pool_, mw, layer_in_.data(), moe_out_.data());
        if (!st.is_ok()) return st;
        cpu_ops_ += 26;

        for (u32 b = 0; b < hc; ++b) {
            f32* dst = streams_.data() + static_cast<size_t>(b) * hs;
            for (u32 i = 0; i < hs; ++i) {
                dst[i] += moe_out_[i];
            }
        }
    }

    // 3. Output Hyper-Connection Collapse + LM Head [2048 -> 248320]
    {
        const auto* on_info = model_set_.find_tensor("output_hc_norm.weight");
        auto on_v = mmap_loader_.get_tensor_view(*on_info);
        if (!on_v.is_ok()) return on_v.status();
        const u32 hc_dim = hc * hs;
        const u32 lr = qwen_cfg_.hc_lowrank;
        std::vector<f32> normed(hc_dim);
        cpu::rmsnorm_avx2(
            streams_.data(),
            reinterpret_cast<const f32*>(on_v.value().data),
            normed.data(),
            hc_dim,
            qwen_cfg_.rms_norm_eps);

        std::vector<f32> down_out(lr, 0.0f);
        st = gemv_tensor("output_hc_down.weight", normed.data(), down_out.data(), lr, hc_dim);
        if (!st.is_ok()) return st;

        std::vector<f32> up_out(hc_dim, 0.0f);
        st = gemv_tensor("output_hc_up.weight", down_out.data(), up_out.data(), hc_dim, lr);
        if (!st.is_ok()) return st;

        // Mean-pool the 4 normalized streams
        std::fill(layer_in_.begin(), layer_in_.end(), 0.0f);
        const f32 inv_hc = 1.0f / static_cast<f32>(hc);
        for (u32 b = 0; b < hc; ++b) {
            const f32* n_ptr = normed.data() + static_cast<size_t>(b) * hs;
            for (u32 i = 0; i < hs; ++i) {
                layer_in_[i] += inv_hc * n_ptr[i];
            }
        }
    }

    st = gemv_tensor("output.weight", layer_in_.data(), logits_.data(), qwen_cfg_.vocab_size, hs);
    if (!st.is_ok()) return st;

    return Status::ok();
}

Result<std::string> Qwen4Engine::generate(
    const std::string& prompt,
    u32 max_new_tokens,
    const sampler::SamplerConfig& sampling,
    GenerationStats& out_stats,
    const std::function<void(const std::string&)>& on_token) {

    reset_state();
    out_stats = GenerationStats{};

    const std::string formatted = tokenizer_.format_chatml({{"user", prompt}}, true);
    std::vector<u32> prompt_ids = tokenizer_.encode(formatted, false);
    if (prompt_ids.empty()) {
        prompt_ids.push_back(tokenizer_.bos_token_id());
    }
    out_stats.prompt_tokens = static_cast<u32>(prompt_ids.size());

    // Prefill
    const auto t_prefill0 = std::chrono::steady_clock::now();
    u32 pos = 0;
    for (size_t i = 0; i < prompt_ids.size(); ++i) {
        Status st = forward_token(prompt_ids[i], pos++);
        if (!st.is_ok()) return st;
    }
    out_stats.prefill_ms = elapsed_ms(t_prefill0);
    out_stats.ttft_ms = out_stats.prefill_ms;
    out_stats.prefill_tok_per_s = out_stats.prefill_ms > 0.0
        ? (static_cast<f64>(prompt_ids.size()) * 1000.0 / out_stats.prefill_ms)
        : 0.0;

    sampler::Sampler samp(sampling);
    std::vector<u32> generated_ids;
    std::vector<f64> itl_ms;
    std::string output_text;

    const auto t_dec0 = std::chrono::steady_clock::now();
    for (u32 step = 0; step < max_new_tokens; ++step) {
        const auto t_tok0 = std::chrono::steady_clock::now();
        const u32 next_id = samp.sample(logits_.data(), qwen_cfg_.vocab_size, generated_ids);
        if (next_id == tokenizer_.eos_token_id()) {
            break;
        }
        generated_ids.push_back(next_id);
        const std::string piece = tokenizer_.decode({next_id}, false);
        output_text += piece;
        if (on_token) {
            on_token(piece);
        }
        if (step + 1 < max_new_tokens) {
            Status st = forward_token(next_id, pos++);
            if (!st.is_ok()) return st;
        }
        itl_ms.push_back(elapsed_ms(t_tok0));
    }
    out_stats.decode_ms = elapsed_ms(t_dec0);
    out_stats.generated_tokens = static_cast<u32>(generated_ids.size());
    out_stats.decode_tok_per_s = out_stats.decode_ms > 0.0
        ? (static_cast<f64>(generated_ids.size()) * 1000.0 / out_stats.decode_ms)
        : 0.0;

    if (!itl_ms.empty()) {
        std::sort(itl_ms.begin(), itl_ms.end());
        out_stats.median_itl_ms = itl_ms[itl_ms.size() / 2];
        const size_t p95_idx = (std::min)(itl_ms.size() - 1, (itl_ms.size() * 95) / 100);
        out_stats.p95_itl_ms = itl_ms[p95_idx];
    }

    if (ple_pager_) {
        auto ps = ple_pager_->stats();
        out_stats.ple_cache_hits = ps.page_hits;
        out_stats.ple_cache_misses = ps.page_misses;
    }
    out_stats.cpu_ops = cpu_ops_;
    out_stats.gpu_ops = gpu_ops_;
    out_stats.peak_ram_mb = get_process_working_set_mb();
    if (cuda_ && cuda_->is_available()) {
        out_stats.peak_vram_mb = cuda_->vram_allocated_bytes() / (1024ULL * 1024ULL);
    }
    return output_text;
}

}  // namespace wininfer::runtime
